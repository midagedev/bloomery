//! The prompt batch: a prompt fed in units of at most [`T_MAX`] positions ([`prefill`]), which leaves what
//! as many steps leave in everything a later step reads: the delta layers' states, the cache rows, the
//! index keys and the last position's logits.
//!
//! The unit walk is the common one ([`bloomery_gpu_deepseek41::prompt_walk`]): every unit of a group in turn at each
//! layer, so a layer's rows pass its mixer in position order whatever the group, and a recurrent state
//! follows them. A unit's mixer runs [`MIX_ROWS`] rows at a time by the step's own path ([`crate::mix`]);
//! its routed block takes the unit whole. What a unit keeps between layers is its rows, the walk's, and
//! the lengths of its rows' lists.

use bloomery_gpu::arch::hybrid::Site;
use bloomery_gpu::arch::site_rows::UnitForms;
use bloomery_gpu::head::Head;
use bloomery_gpu::linear::kda_book::kda_stage;
use bloomery_gpu::model::refuse_reserve_past;
use bloomery_gpu::qsa::pools_for;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel, KvStage, Window, WindowMut};
use bloomery_gpu_deepseek41::prompt_walk::{self, Batch, BatchAttention, UnitRows};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::ling33::batch::{IDX_ROWS, MIX_ROWS, PROMPT_ROWS};
use model::arch::ling33::hparams::Hparams;
use runtime::layer::{FfnKind, Layer as LayerKind};

pub use bloomery_gpu_deepseek41::prompt_body::{prompt, prompt_call};

use crate::body::Body;
use crate::draft::features::{FeatureRows, FeatureTap};
use crate::draft::pass::Pass;
use crate::index::At;
use crate::mix::{Copied, Cx, Dims, RunRows, Scratch, Sites, Store};
use crate::points::Points;
use crate::seq::NOWHERE;
use crate::taps::Taps;
use crate::tensors::Mixer;

pub(crate) const WHAT: &str = "ling33 prefill";

/// The most positions a unit holds: the plan's prompt rows, one host union call's columns.
pub const T_MAX: usize = PROMPT_ROWS;
const _: () = assert!(T_MAX <= model::moe::UNION_MAX_COLS);
/// A 32-bit word of a window's offset.
const WORD: usize = size_of::<u32>();

/// The units' buffers beside the walk's own.
pub(crate) struct Prefill {
    /// A run's rows between its launches, its projections' forms, a delta layer's stage and its update.
    s: Scratch,
    forms: UnitForms,
    stage: [DeviceBuffer<f32>; 3],
    mixed: DeviceBuffer<f32>,
    /// Every pool's score of an index launch's rows.
    scores: DeviceBuffer<f32>,
    /// Per unit of a walk: its rows' list lengths and its first position.
    units: Vec<(DeviceBuffer<u32>, u32)>,
    host: Vec<u32>,
}

impl Prefill {
    /// The buffers of a walk of one unit over the mixers' `sites`. Load-time only.
    pub(crate) fn new(gpu: &Gpu, d: &Dims, sites: Vec<&Site>) -> Result<Prefill, GpuError> {
        let stream = gpu.stream();
        Ok(Prefill {
            s: Scratch::new(stream, d, MIX_ROWS)?,
            forms: UnitForms::new(gpu, sites.into_iter(), MIX_ROWS)?,
            stage: kda_stage(stream, &d.kda, MIX_ROWS)?,
            mixed: DeviceBuffer::zeroed(stream, MIX_ROWS * d.roped.hidden)?,
            scores: DeviceBuffer::zeroed(stream, IDX_ROWS * pools_for(d.index.ctx))?,
            units: vec![(DeviceBuffer::zeroed(stream, T_MAX)?, 0)],
            host: Vec::with_capacity(T_MAX),
        })
    }

    /// The units a walk of `group` lacks made here, between calls; whether any was.
    fn set_group(&mut self, stream: &CudaStream, group: usize) -> Result<bool, GpuError> {
        let (have, sets) = (self.units.len(), prompt_walk::group_sets(group));
        for _ in have..sets {
            self.units.push((DeviceBuffer::zeroed(stream, T_MAX)?, 0));
        }
        Ok(sets > have)
    }

    /// The device bytes the plan's prompt reserve holds.
    fn bytes(&self) -> usize {
        self.s.bytes()
            + self.forms.bytes()
            + self
                .stage
                .iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + self.mixed.num_bytes()
            + self.units.iter().map(|u| u.0.num_bytes()).sum::<usize>()
    }

    /// Those of the scores, which the context sizes: the plan's position rows hold them.
    pub(crate) fn scratch_bytes(&self) -> usize {
        self.scores.num_bytes()
    }
}

impl<R: RouterEntry> Body<R> {
    /// The prompt batch's device bytes: the mixers' with the latent layers' raw index rows, the walk's
    /// units and the routed block's.
    #[must_use]
    pub fn prompt_bytes(&self) -> usize {
        let rings: usize = self.stores.iter().map(Store::ring_bytes).sum();
        let units = self.units.bytes() + self.units.share_bytes();
        self.prefill.bytes() + rings + units + self.ffn.batch_bytes()
    }

    /// Refused by name when they pass the plan's reserve.
    pub(crate) fn check_prompt_reserve(&self, reserve: u64) -> Result<(), GpuError> {
        refuse_reserve_past(
            WHAT,
            "prompt batch buffers",
            reserve,
            (self.prompt_bytes() + self.verify_buffers()) as u64,
            "the mixers' rows, each unit's rows and list lengths, and the routed block's batch, for the \
             group `batch::configure_group` prices before the plan, and a verify's buffers",
        )
    }

    /// The verify's device bytes, 0 on a load without one.
    pub(crate) fn verify_buffers(&self) -> usize {
        self.pass.as_deref().map_or(0, Pass::bytes) + self.ffn.cols_bytes()
    }
}

/// Set the units a prompt walk runs to groups of `g`, between calls: the units it lacks are made here.
/// Returns whether it made any.
///
/// # Errors
/// By name: a group past [`WALK_UNITS`](model::arch::ling33::batch::WALK_UNITS), and units past the plan's
/// prompt reserve.
pub fn set_prefill_group<R: RouterEntry>(
    m: &mut GpuModel<Body<R>>,
    g: usize,
) -> Result<bool, GpuError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let walk = body.units.set_group(gpu, body.hp.n_embd, g)?;
    let own = body.prefill.set_group(gpu.stream(), g)?;
    body.check_prompt_reserve(body.prompt_reserve)?;
    // The tap's bytes are the draft's, outside the prompt reserve.
    if let Some(f) = body.feat.as_mut() {
        f.set_group(gpu, g)?;
    }
    Ok(walk || own)
}

/// Feed `ids` from position `at` in units of up to [`T_MAX`] positions, a group of them a walk, and
/// enqueue the head after the last: the pass `GpuModel::run_rows` runs, returning whether the head was
/// enqueued (always, on success). Refused by name before anything runs: no id, ids past the context, a media
/// placeholder among them, and stores that stand at another position. A group waits for its launches and reads the fault word at its
/// end, so a fault ends the call before the next; the stores then stand at no position.
pub fn prefill<R: RouterEntry>(
    on: (&Gpu, &Weights),
    body: &mut Body<R>,
    head: &mut Head,
    ids: &[u32],
    at: u32,
) -> Result<bool, GpuError> {
    prefill_with(on, body, head, (ids, at), None)
}

/// [`prefill`] with the rows a draft reads of the call's last positions handed to `features`' sink after each
/// group of units that holds any of them: the plain call's launches and the tap's copies. Refused by name
/// before anything runs without a tap ([`attach_features`](crate::draft::features::attach_features)). A read
/// of the step's rows after it is refused by name.
pub fn prefill_with<R: RouterEntry>(
    (gpu, w): (&Gpu, &Weights),
    body: &mut Body<R>,
    head: &mut Head,
    (ids, at): (&[u32], u32),
    features: Option<FeatureRows<'_, '_>>,
) -> Result<bool, GpuError> {
    let to = runtime::prompt::call_end(at, ids.len(), body.ctx)
        .map_err(|r| GpuError::shape(WHAT, r.to_string()))?;
    body.text(ids)?;
    body.stands_at(at)?;
    let missing = |what| GpuError::state(WHAT, what);
    if features.is_some() && body.feat.is_none() {
        return Err(missing("a feature tap (attach_features)"));
    }
    body.apply_cut(gpu.stream())?;
    body.settle(gpu.stream())?;
    body.fence(to)?;
    // A session's call is fitted already ([`prompt_call`]). Ahead of the batch, which borrows experts'
    // slots the residency machine then frees no page of.
    body.fit(at as usize, ids.len())?;
    if let Some(stage) = &mut body.stage {
        stage.close();
    }
    body.held = NOWHERE;
    if let Some(f) = body.feat.as_mut() {
        f.step.plan(0);
    }
    let mut reader = match (features, body.feat.as_mut()) {
        (Some(call), Some(FeatureTap { batch, .. })) => {
            let taps = batch
                .as_mut()
                .ok_or_else(|| missing("the feature tap's prompt buffer"))?;
            Some(call.reader(taps, (at, ids.len()))?)
        }
        _ => None,
    };
    let mut attention = Attention {
        cx: Cx {
            gpu,
            w,
            k: &body.k,
            d: &body.d,
            lane: &body.lane,
            table: &body.rope.table,
        },
        hp: &body.hp,
        kinds: &body.kinds,
        mixers: &body.mixers,
        stores: &mut body.stores,
        copy: body.stage.as_mut(),
        p: &mut body.prefill,
        taps: body.unit_taps.as_mut(),
        points: Points::new(&mut body.ckpt, (&body.turns, body.tail), (at, to)),
    };
    let mut batch = Batch {
        gpu,
        w,
        bufs: &mut body.units,
        attention: &mut attention,
        ffn: &mut body.ffn,
        hybrid: &mut body.shell.hybrid,
        embed: &body.embed,
        head,
        taps: None,
        embd: body.d.roped.hidden,
        ctx: body.ctx,
        layers: body.mixers.len(),
    };
    let mut end = at;
    let ran = match reader.as_mut() {
        Some(rows) => batch.prompt_entering(ids, &mut end, rows),
        None => batch.prompt(ids, &mut end),
    };
    if ran.is_err() {
        // The call's failure is the one returned; a card that cannot give the takes back failed it.
        let _ = attention.points.abandon(gpu.stream());
    }
    let headed = ran?;
    body.held = end;
    Ok(headed)
}

/// The mixers over a unit's rows.
struct Attention<'a> {
    cx: Cx<'a>,
    hp: &'a Hparams,
    kinds: &'a [LayerKind],
    mixers: &'a [Mixer],
    stores: &'a mut [Store],
    /// The card copy the units read a layer's rows from where pages of them lie on the host.
    copy: Option<&'a mut KvStage<u16>>,
    p: &'a mut Prefill,
    taps: Option<&'a mut Taps>,
    /// The points taken inside the walk.
    points: Points<'a>,
}

impl BatchAttention for Attention<'_> {
    fn starts(&self) -> &[u32] {
        self.points.starts()
    }

    fn walked(&mut self) -> Result<(), GpuError> {
        self.points.seal(self.cx.gpu.stream())
    }

    fn ffn(&self, l: usize) -> FfnKind {
        self.kinds[l].ffn
    }

    /// The unit's list lengths, and the take of a point it starts at.
    fn stage(&mut self, u: usize, at: u32, m: usize) -> Result<(), GpuError> {
        let units = self.p.units.len();
        let Some((counts, first)) = self.p.units.get_mut(u).filter(|_| (1..=T_MAX).contains(&m))
        else {
            return Err(GpuError::shape(
                WHAT,
                format!("unit {u} of {m} rows: {units} units a walk, of 1 to {T_MAX} rows"),
            ));
        };
        *first = at;
        let keys = (at as usize + 1..).take(m);
        self.p.host.clear();
        self.p
            .host
            .extend(keys.map(|k| self.hp.listed_at(k) as u32));
        let stream = self.cx.gpu.stream();
        WindowMut::of_mut(counts, 0, m)?.copy_from_host(stream, &self.p.host)?;
        self.points.open(stream, self.stores, (u, at))
    }

    fn attend(&mut self, l: usize, u: usize, m: usize, io: UnitRows<'_>) -> Result<(), GpuError> {
        self.points
            .copy(self.cx.gpu.stream(), self.stores, (l, u))?;
        let Prefill {
            s,
            forms,
            stage,
            mixed,
            scores,
            units,
            ..
        } = &mut *self.p;
        let (counts, first) = &units[u];
        let (cx, first) = (self.cx, *first as usize);
        let (hidden, rope) = (cx.d.roped.hidden, cx.d.roped.rope);
        let stream = cx.gpu.stream();
        for t in (0..m).step_by(MIX_ROWS) {
            let n = MIX_ROWS.min(m - t);
            let (at, cells) = (t * hidden * WORD, n * hidden);
            let x = Window::of(io.x, at, cells)?;
            let pos = Window::of(io.pos, t * WORD, n)?;
            let n_keys = Window::of(io.n_keys, t * WORD, n)?;
            let run = RunRows {
                x: &x,
                at: At {
                    pos: &pos,
                    n_keys: &n_keys,
                    keys: first + t + n,
                    m: n,
                },
                counts: &*Window::of(counts, t * WORD, n)?,
                cs: &*Window::of(cx.table, (first + t) * rope * WORD, n * rope)?,
            };
            let sites = Sites::Unit {
                forms: &mut *forms,
                stage: &mut *stage,
                scores: &mut *scores,
            };
            let copied = self.copy.as_deref_mut().map(|stage| Copied {
                stage,
                unit: (first, m),
            });
            let layer = (&self.mixers[l], &mut self.stores[l], l);
            cx.run(layer, run, (sites, copied), s, mixed)?;
            if let Some(taps) = self.taps.as_deref_mut() {
                taps.mixed(stream, (l, t, n), mixed)?;
                if matches!(self.mixers[l], Mixer::Csa(_)) {
                    taps.lists(stream, (l, t, n), &s.index.lists)?;
                }
            }
            let mut x1 = WindowMut::of_mut(&mut *io.x1, at, cells)?;
            cx.gpu
                .elem()
                .enqueue_add(stream, &x, mixed, cells, &mut x1)?;
        }
        Ok(())
    }

    fn left(
        &mut self,
        l: usize,
        _u: usize,
        m: usize,
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        match self.taps.as_deref_mut() {
            Some(taps) => taps.out(self.cx.gpu.stream(), (l, m), x, None),
            None => Ok(()),
        }
    }

    fn routed(&mut self, l: usize, m: usize, ids: &DeviceBuffer<u32>) -> Result<(), GpuError> {
        match self.taps.as_deref_mut() {
            Some(taps) => taps.picks(self.cx.gpu.stream(), (l, m), ids),
            None => Ok(()),
        }
    }
}
