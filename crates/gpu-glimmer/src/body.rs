//! Checked placed load and the common model seam of the Glimmer body: the plan's card weights, each
//! layer's head-128 GQA binding, store and two sandwich joins, the dense block's three sites by
//! name and the card's embedding lookup. Weights, kernels and scratch belong to the load; the
//! stores and their high-water mark to the sequence.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::attention_h128::{ArmSites, Binding, Cache, Kernels, Scratch as AttnScratch};
use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::draft_taps::DraftTaps;
use bloomery_gpu::elem::GatedJoin;
use bloomery_gpu::folder::Model;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::{
    ChainBody, NoHost, Rollback, Slots, StepMode, refuse_scratch_past, stage_run,
};
use bloomery_gpu::pass_call::CallStores;
use bloomery_gpu::q38::Q38Kernels;
use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::site::{ByName, ByNameKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel};

use bloomery_levers::{HostCfg, PassWeights};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::glimmer::names;
use model::arch::glimmer::place::PlanInputs;
use model::arch::kv_quant::KvPair;
use model::placement::Plan;
use models::{Ffn, LayerSpec, Mixer, ModelSpec, RopeMode};

use crate::host::HostRows;
use crate::pass::fused_unset;
use crate::seq::RingMark;
use crate::wide::{DenseArm, FfnWide};
use bloomery_gpu::dspark::ring::CUT_REACH;

pub(crate) const WHAT: &str = "glimmer Body";

/// The rows a step holds in flight: the one token's.
pub const STEP_ROWS: usize = 1;

/// The head width every Glimmer attention layer runs at (`attention_h128`).
pub(crate) const HEAD: usize = 128;

/// The per-replay position and token. The token and position words are written by [`refresh`]
/// ([`ChainBody::refresh`]) ahead of the step's launches; the embedding lookup is the step's own
/// first launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepInput {
    pub token: u32,
    pub pos: u32,
}

/// A unit's running rows and position words: the layer's input, the attention join's output (the
/// block's input and residual), a normed row, the ids the embedding lookup reads, its position
/// word and the rows' positions and key counts. The step holds one row of each, the pass its
/// unit's.
pub(crate) struct Rows {
    pub x: DeviceBuffer<f32>,
    pub x1: DeviceBuffer<f32>,
    pub xn: DeviceBuffer<f32>,
    pub ids: DeviceBuffer<u32>,
    pub pos0: DeviceBuffer<u32>,
    pub pos: DeviceBuffer<u32>,
    pub n_keys: DeviceBuffer<u32>,
}

impl Rows {
    pub(crate) fn new(stream: &CudaStream, rows: usize, hidden: usize) -> Result<Self, GpuError> {
        let f = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n);
        let u = |n: usize| DeviceBuffer::<u32>::zeroed(stream, n);
        Ok(Self {
            x: f(rows * hidden)?,
            x1: f(rows * hidden)?,
            xn: f(rows * hidden)?,
            ids: u(rows)?,
            pos0: u(1)?,
            pos: u(rows)?,
            n_keys: u(rows)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        [&self.x, &self.x1, &self.xn]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + [&self.ids, &self.pos0, &self.pos, &self.n_keys]
                .into_iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
    }
}

/// The dense block's rows: the gate and up outputs, the SwiGLU's rows and the down's, which may hold more rows than the
/// other three.
pub(crate) struct FfnRows {
    pub g: DeviceBuffer<f32>,
    pub u: DeviceBuffer<f32>,
    pub glu: DeviceBuffer<f32>,
    pub d: DeviceBuffer<f32>,
}

impl FfnRows {
    pub(crate) fn new(
        stream: &CudaStream,
        (rows, ff_rows): (usize, usize),
        (hidden, ff): (usize, usize),
    ) -> Result<Self, GpuError> {
        let f = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n);
        Ok(Self {
            g: f(ff_rows * ff)?,
            u: f(ff_rows * ff)?,
            glu: f(ff_rows * ff)?,
            d: f(rows * hidden)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        [&self.g, &self.u, &self.glu, &self.d]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum()
    }
}

/// The buffers one walk of up to `rows` rows runs over: the running rows, the dense block's rows
/// and the attention's scratch. The step holds one row's, the pass its unit's.
pub(crate) struct Bufs {
    pub s: Rows,
    pub f: FfnRows,
    pub attention: AttnScratch,
}

impl Bufs {
    pub(crate) fn new(
        gpu: &Gpu,
        bindings: &[Binding],
        rows: usize,
        widths: (usize, usize),
    ) -> Result<Self, GpuError> {
        Self::shaped(gpu, bindings, (rows, rows, rows), widths, None)
    }

    /// Buffers of `rows` rows whose gate, up and SwiGLU rows hold `ff_rows` and whose attention's partial segments
    /// `part_rows` ([`AttnScratch::new_prompt`]).
    pub(crate) fn shaped(
        gpu: &Gpu,
        bindings: &[Binding],
        (rows, ff_rows, part_rows): (usize, usize, usize),
        (hidden, ff): (usize, usize),
        twins: Option<&Weights>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            s: Rows::new(gpu.stream(), rows, hidden)?,
            f: FfnRows::new(gpu.stream(), (rows, ff_rows), (hidden, ff))?,
            attention: match twins.filter(|_| bindings.iter().any(Binding::has_twin)) {
                Some(w) => AttnScratch::new_prompt_twin(gpu, w, bindings, (rows, part_rows))?,
                None => AttnScratch::new_prompt(gpu, bindings, (rows, part_rows))?,
            },
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.s.bytes() + self.f.bytes() + self.attention.bytes()
    }
}

/// One layer's own parts beside its binding and store: the two sandwich joins and the dense
/// block's tensor names, made once at the load and checked there (the step builds none).
pub(crate) struct Layer {
    pub attn_join: GatedJoin,
    pub ffn_join: GatedJoin,
    pub ffn_norm: String,
    /// The gate, up and down sites.
    pub sites: [String; 3],
}

impl Layer {
    /// Layer `l`'s own parts of description `s` from the resident weights `w`, and its dense block's
    /// width. Refused by name: a block that is not the plain SwiGLU, a norm of another width or with
    /// a value that is not finite.
    pub(crate) fn load(
        gpu: &Gpu,
        w: &Weights,
        (l, s): (usize, &LayerSpec),
        hidden: usize,
    ) -> Result<(Layer, usize), GpuError> {
        let Ffn::Dense { ff, act } = &s.ffn else {
            return Err(shape(format!("layer {l}: {:?}, not a dense block", s.ffn)));
        };
        if !matches!(act, models::Act::SwiGlu { limit: None }) {
            return Err(shape(format!(
                "layer {l}: a dense {act:?} block; the body runs the plain SwiGLU"
            )));
        }
        let join = |sublayer: usize, stem: &str| -> Result<GatedJoin, GpuError> {
            GatedJoin::of_sandwich(
                gpu.stream(),
                &s.residual,
                sublayer,
                &checked_row(gpu, w, &names::blk(l, stem), hidden)?,
            )
        };
        for (stem, n) in [
            (names::ATTN_NORM, hidden),
            (names::ATTN_Q_NORM, HEAD),
            (names::ATTN_K_NORM, HEAD),
            (names::FFN_NORM, hidden),
        ] {
            checked_row(gpu, w, &names::blk(l, stem), n)?;
        }
        let layer = Layer {
            attn_join: join(0, names::POST_ATTN_NORM)?,
            ffn_join: join(1, names::POST_FFW_NORM)?,
            ffn_norm: names::blk(l, names::FFN_NORM),
            sites: [names::FFN_GATE, names::FFN_UP, names::FFN_DOWN].map(|n| names::blk(l, n)),
        };
        Ok((layer, *ff as usize))
    }
}

/// What a tap reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TapKind {
    /// The embedding's weightless norm: the rows layer 0 reads.
    EmbdNorm,
    /// The layer's attention pre-norm rows.
    AttnNorm,
    /// The attention's output projection, before the post-norm and the join.
    AttnOProj,
    /// The attention join's output: the block's input.
    FfnInp,
    /// The block's pre-norm rows.
    FfnNorm,
    /// The block's down rows, before the post-norm and the join.
    FfnOut,
    /// The layer's output: the next layer's input.
    LOut,
}

impl TapKind {
    /// Whether the tap is at the layers a gate names ([`set_taps`]) and not every layer's.
    fn optional(self) -> bool {
        !matches!(self, TapKind::EmbdNorm | TapKind::LOut)
    }
}

/// One tap's rows: `rows` rows of the tap `kind` of layer `layer` from position `pos`
/// (`layer` 0 for [`TapKind::EmbdNorm`]), row-major.
#[derive(Clone, Debug)]
pub struct Tap {
    pub kind: TapKind,
    pub layer: usize,
    pub pos: u32,
    pub rows: usize,
    pub values: Vec<f32>,
}

/// The armed taps ([`set_taps`]): the layers the optional taps are kept at, the first position
/// kept, and the rows read so far.
pub(crate) struct Taps {
    optional: Vec<usize>,
    from: u32,
    log: Vec<Tap>,
}

impl Taps {
    /// Record `rows` rows of `width` values of `buf` as tap `kind` of layer `layer`, the first at
    /// position `at`: a tap the gate does not ask for at this layer, and rows before the first
    /// position kept, are left. Waits for the stream.
    pub(crate) fn record(
        &mut self,
        stream: &CudaStream,
        (kind, layer): (TapKind, usize),
        buf: &DeviceBuffer<f32>,
        (at, rows, width): (u32, usize, usize),
    ) -> Result<(), GpuError> {
        if kind.optional() && !self.optional.contains(&layer) {
            return Ok(());
        }
        let skip = (self.from.saturating_sub(at) as usize).min(rows);
        if skip == rows {
            return Ok(());
        }
        let mut values = buf.to_host_vec(stream)?;
        values.truncate(rows * width);
        values.drain(..skip * width);
        self.log.push(Tap {
            kind,
            layer,
            pos: at + skip as u32,
            rows: rows - skip,
            values,
        });
        Ok(())
    }
}

/// The Glimmer body. Weights, kernels and scratch belong to the load; the stores and their
/// high-water mark to the one resident sequence.
pub struct GlimmerBody {
    pub(crate) who: Identity,
    pub(crate) bindings: Vec<Binding>,
    pub(crate) stores: Vec<Cache>,
    pub(crate) k: Kernels,
    pub(crate) step: Bufs,
    pub(crate) rope: RopeRows,
    pub(crate) by: ByName,
    pub(crate) by_k: ByNameKernels,
    pub(crate) g32: Gemm32Kernels,
    pub(crate) q38: Q38Kernels,
    pub(crate) layers: Vec<Layer>,
    /// The embedding's weightless norm's gain: ones.
    pub(crate) ones: DeviceBuffer<f32>,
    /// The embedding lookup's table.
    pub(crate) embed: String,
    /// The position the stores stand at: the next call's start, `u32::MAX` while a call writes
    /// them.
    pub(crate) held: u32,
    /// The greatest written end: every position below it was written, whatever a rollback took
    /// back.
    pub(crate) at: u32,
    /// The window layers' rings where the last prompt ended ([`crate::seq::seq_mark`]), which a cut too
    /// deep for the rings themselves goes back to.
    pub(crate) mark: Option<Arc<RingMark>>,
    /// Where the last prompt ended, until its mark is taken ([`crate::seq::seq_mark`]).
    pub(crate) due: Option<u32>,
    pub(crate) ctx: usize,
    pub(crate) vocab: usize,
    pub(crate) hidden: usize,
    pub(crate) ff: usize,
    /// The norms' epsilon: the pre-norms', the head's and the embedding norm's.
    pub(crate) eps: f32,
    /// The head's logit epilogue: the scale, then the tanh softcap's bound.
    pub(crate) epilogue: (f32, f32),
    pub(crate) taps: Option<Taps>,
    /// The rows a block draft reads ([`crate::rows::set_draft_taps`]), laid in by every walk.
    pub(crate) draft: Option<DraftTaps>,
    /// The prompt pass's buffers once made ([`crate::pass::attach_shaped`]); `None` steps a prompt.
    pub(crate) pass: Option<crate::pass::Pass>,
    /// The trunk's layers before the body's, on the host ([`crate::host::attach`]); `None` where
    /// the body is the whole trunk.
    pub(crate) host: Option<crate::host::HostPart>,
    /// Whether the attention projections of a walk of up to the gemv arm's rows take it ([`set_attention_narrow`]).
    pub(crate) attn_narrow: bool,
    /// Whether a walk of more than one row runs the step's arms ([`set_rows_exact`]).
    pub(crate) rows_exact: bool,
    /// Whether a pass of several slots' rows alone runs the step's arms ([`set_slots_exact`]).
    pub(crate) slots_exact: bool,
    /// Whether a pass unit's NVFP4 attention projections read FP4 rows ([`set_attention_fp4`]).
    pub(crate) attn_fp4: bool,
    /// Whether a pass unit's attention walks its keys on the tensor cores ([`set_attention_tiles`]).
    pub(crate) attn_tiles: bool,
    /// How a prompt unit's dense block runs its gate, up and SwiGLU ([`set_pass_dense`]).
    pub(crate) dense: DenseArm,
    /// Whether a prompt unit's joins, norms and FP4 roundings are one launch ([`set_pass_join`]).
    pub(crate) join_fused: bool,
    /// Resident sequences the load's plan counts ([`open_placed_slots`]).
    pub(crate) slots_planned: usize,
    /// Resident sequences allocated so far (1 for the live sequence at load).
    slots_made: usize,
    /// Full-attention KV cache format (`KvPair::F16` by default; sliding-window rings stay FP16).
    full_kv: KvPair,
}

pub type GlimmerModel = GpuModel<GlimmerBody>;

/// Layer `l`'s attention, or a named refusal.
fn gqa(spec: &ModelSpec, l: usize) -> Result<&models::Gqa, GpuError> {
    match &spec.layers.get(l).map(|s| &s.mixer) {
        Some(Mixer::Gqa(g)) => Ok(g),
        other => Err(shape(format!("layer {l}: {other:?}, not GQA"))),
    }
}

/// The base of a table no layer of the load reads ([`rope_base`]).
const UNREAD_BASE: f32 = 10_000.0;

/// The rope base of the description's roped layers, held to one over them: the table every
/// windowed layer reads. A NoPE layer reads none, so a card that holds only such layers, the last
/// one behind a host that runs the rest, has a table of [`UNREAD_BASE`].
fn rope_base(spec: &ModelSpec) -> Result<f32, GpuError> {
    let mut base = None;
    for l in 0..spec.layers.len() {
        let g = gqa(spec, l)?;
        if g.rope.mode == RopeMode::None {
            continue;
        }
        if g.rope.dims as usize != HEAD {
            return Err(shape(format!(
                "layer {l}: rope over {} dims; the body turns all {HEAD}",
                g.rope.dims
            )));
        }
        match base {
            None => base = Some(g.rope.base),
            Some(b) if b == g.rope.base => {}
            Some(b) => {
                return Err(shape(format!(
                    "layer {l}: rope base {} beside {b}; the body holds one table",
                    g.rope.base
                )));
            }
        }
    }
    Ok(base.unwrap_or(UNREAD_BASE))
}

/// The row `name` of the resident weights `w` as the host's: a norm gain the joins hold in their
/// own buffers. Load-time only.
fn host_row(gpu: &Gpu, w: &Weights, name: &str, n: usize) -> Result<Vec<f32>, GpuError> {
    let row = w.f32_buf(WHAT, name)?.to_host_vec(gpu.stream())?;
    if row.len() != n {
        return Err(shape(format!(
            "{name}: {} values, the width is {n}",
            row.len()
        )));
    }
    Ok(row)
}

/// `row`, the resident values of the tensor `name`, refused by name at its first value that is not
/// finite.
fn finite_or_named(name: &str, row: &[f32]) -> Result<(), GpuError> {
    match row.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(shape(format!("{name}[{i}] is not finite"))),
        None => Ok(()),
    }
}

/// [`host_row`], with a value that is not finite refused by name. A checkpoint folder's map makes
/// these rows (a gain stored as a delta and read plus one, a constant the folder does not store), so
/// the file's bytes never held them and the shared binding's check of stored values
/// (`attention_h128`'s `vector`) does not see them: the check runs here, on the values the load
/// made resident. The folder's own `+1` step refuses a non-finite stored value before it.
fn checked_row(gpu: &Gpu, w: &Weights, name: &str, n: usize) -> Result<Vec<f32>, GpuError> {
    let row = host_row(gpu, w, name, n)?;
    finite_or_named(name, &row)?;
    Ok(row)
}

impl GlimmerBody {
    #[allow(
        clippy::too_many_arguments,
        reason = "the checked placed load's disjoint common loader parts"
    )]
    fn load(
        gpu: &Gpu,
        file: &Split,
        w: &Weights,
        (plan, inputs, card, slots): (&Plan<'_>, &PlanInputs, usize, NonZeroUsize),
    ) -> Result<Self, GpuError> {
        gpu.context().bind_to_thread()?;
        let spec = &inputs.spec;
        let (layers, ctx) = stage_run(WHAT, plan, card, spec.layers.len())?;
        if layers != (0..spec.layers.len()) {
            return Err(shape(format!(
                "card {card} carries layers {layers:?} of {}; the body runs the whole trunk on one card",
                spec.layers.len()
            )));
        }
        let who = Identity::of_load(Arch::MuseGlimmer.name(), file, gpu, ctx)?;
        let hidden = spec.hidden as usize;
        let bindings = spec
            .layers
            .iter()
            .enumerate()
            .map(|(l, s)| Binding::load(file, w, l, s, hidden, spec.rms_eps, ctx))
            .collect::<Result<Vec<_>, _>>()?;
        for (l, b) in bindings.iter().enumerate() {
            if !b.has_gate() {
                return Err(shape(format!(
                    "layer {l}: no output gate; the body's layers gate"
                )));
            }
        }
        let full_kv = inputs.kv.full_kv();
        let stores = bindings
            .iter()
            .map(|b| Cache::new_with(gpu, b, full_kv))
            .collect::<Result<Vec<_>, _>>()?;
        let held: usize = stores.iter().map(Cache::bytes).sum();
        let planned = inputs.kv.bytes(layers, plan.ctx_max);
        if held as u64 != planned {
            return Err(shape(format!(
                "stores hold {held} bytes; the plan counts {planned}"
            )));
        }
        for (l, b) in bindings.iter().enumerate() {
            let counted = inputs.kv.rows_at(l, plan.ctx_max);
            if b.capacity() as u64 != counted {
                return Err(shape(format!(
                    "layer {l}: {} physical rows; the plan counts {counted}",
                    b.capacity()
                )));
            }
        }
        let table = RopeTable::new(&RopeSpec::window(rope_base(spec)?, HEAD))?;
        let rope = RopeRows::new(gpu.stream(), &table, HEAD, ctx)?;
        let mut glimmer_layers = Vec::with_capacity(spec.layers.len());
        let mut sites = Vec::new();
        let mut ff_width = None;
        for (l, s) in spec.layers.iter().enumerate() {
            let (layer, ff) = Layer::load(gpu, w, (l, s), hidden)?;
            if *ff_width.get_or_insert(ff) != ff {
                return Err(shape(format!(
                    "layer {l}: a block of {ff} values beside {ff_width:?}; the rows hold one width"
                )));
            }
            sites.extend(layer.sites.iter().cloned());
            glimmer_layers.push(layer);
        }
        checked_row(gpu, w, &names::output_norm(), hidden)?;
        let ff = ff_width.ok_or_else(|| shape("a description of no layer"))?;
        let by = ByName::for_sites(gpu, w, sites.iter().map(String::as_str), STEP_ROWS)?;
        let epilogue = spec
            .logit_epilogue
            .map(|e| (e.scale, e.softcap))
            .ok_or_else(|| shape("a head with no logit epilogue"))?;
        let body = Self {
            who,
            k: Kernels::load(gpu)?,
            step: Bufs::new(gpu, &bindings, STEP_ROWS, (hidden, ff))?,
            by,
            by_k: ByNameKernels::load(gpu)?,
            g32: Gemm32Kernels::load(gpu.context())?,
            q38: Q38Kernels::load(gpu.context())?,
            layers: glimmer_layers,
            ones: DeviceBuffer::from_host(gpu.stream(), &vec![1.0f32; hidden])?,
            embed: names::token_embd(),
            bindings,
            stores,
            rope,
            held: 0,
            at: 0,
            mark: None,
            due: None,
            ctx,
            vocab: spec.vocab as usize,
            hidden,
            ff,
            eps: spec.rms_eps,
            epilogue,
            taps: None,
            draft: None,
            pass: None,
            host: None,
            attn_narrow: true,
            rows_exact: false,
            slots_exact: false,
            attn_fp4: false,
            attn_tiles: false,
            dense: DenseArm::Split,
            join_fused: false,
            slots_planned: slots.get(),
            slots_made: 1,
            full_kv,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes(),
            "step rows, attention, joins, by-name sites, rope and the norm's ones",
        )?;
        Ok(body)
    }

    /// A single-sequence placed load: `file` a GGUF split or a checkpoint folder
    /// ([`Model`]), the whole trunk on one card of `plan`. Refused by name: a plan of other than
    /// one stage card, a store the plan counts other than the load made, scratch past the plan's
    /// term for it.
    pub fn open_placed(
        file: impl Into<Model>,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
    ) -> Result<GlimmerModel, GpuError> {
        Self::open_placed_slots(file, plan, inputs, card, host, NonZeroUsize::MIN)
    }

    /// A placed load planned for `slots` resident sequences ([`Slots`],
    /// `PlanInputs::plan_with_slots`): sequence 0 is allocated at load, and the caller adds up to
    /// `slots - 1` parked sequences via [`GpuModel::add_slots`].
    pub fn open_placed_slots(
        file: impl Into<Model>,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
        slots: NonZeroUsize,
    ) -> Result<GlimmerModel, GpuError> {
        let (file, origin) = file.into().into_origin(Residency::Off, plan)?;
        GpuModel::load_placed_bytes(
            file,
            origin.bytes(),
            plan,
            card,
            host,
            |_, _, _, _| Ok(()),
            |gpu, file, w, _set| Self::load(gpu, &file, w, (plan, inputs, card, slots)),
        )
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }
    /// The width of a trunk row.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    /// Full-attention KV cache format held by this body's stores.
    #[must_use]
    pub fn full_kv(&self) -> KvPair {
        self.full_kv
    }
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(Cache::bytes).sum()
    }
    pub fn scratch_bytes(&self) -> usize {
        self.step.bytes()
            + self.by.bytes()
            + self
                .layers
                .iter()
                .map(|l| l.attn_join.bytes() + l.ffn_join.bytes())
                .sum::<usize>()
            + self.k.bytes()
            + self.rope.table.num_bytes()
            + self.ones.num_bytes()
    }
    /// The prompt pass's buffers once made ([`crate::pass::attach_shaped`]); `None` steps a prompt.
    pub fn pass(&self) -> Option<&crate::pass::Pass> {
        self.pass.as_ref()
    }
    /// Whether a cut to `n` positions keeps what a prompt at `n` reads: a full layer's plane holds
    /// every position, and a windowed layer's ring holds `[end - rows, end)`, of which the prompt
    /// at `n` reads down to `n - window + 1` ([`runtime::stores::cut_depth_keeps`]). The depth is
    /// measured from the greatest written end (`at`), not the position the model stands at: a
    /// rollback never restores a ring, and rows written past a cut stay there until written over.
    /// Every layer must keep its keys; a layer that does not refuses the cut for the body, unless the
    /// last prompt's mark ([`crate::seq::seq_mark`]) still has them.
    pub fn cut_keeps(&self, pos: u32, n: u32) -> bool {
        self.rings_keep(pos, n) || self.mark.as_ref().is_some_and(|m| m.keeps(n, self.ctx))
    }

    /// The position of the mark a deep cut goes back to, where there is one.
    #[must_use]
    pub fn mark_at(&self) -> Option<u32> {
        self.mark.as_ref().map(|m| m.at())
    }

    /// Whether a walk of `rows` more rows from `pos` leaves the rings, or a draft beside them
    /// ([`CUT_REACH`]), short of a cut to [`MARK_ROOM`] positions below where the last prompt ended,
    /// whose mark is not taken.
    #[must_use]
    pub fn mark_due(&self, pos: u32, rows: usize) -> bool {
        self.due
            .is_some_and(|due| outruns((self.at.max(pos) - due) as usize, rows))
    }

    /// [`GlimmerBody::cut_keeps`] by the rings as they stand.
    fn rings_keep(&self, pos: u32, n: u32) -> bool {
        let end = self.at.max(pos);
        n <= end
            && self.bindings.iter().all(|b| {
                runtime::stores::cut_depth_keeps(
                    u64::from(end - n),
                    b.capacity() as u64,
                    self.ctx as u64,
                    b.window() as u64,
                )
            })
    }

    /// Zero every layer's K and V stores on `gpu`'s stream before restoring a saved sequence.
    pub(crate) fn clear_stores(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let stream = gpu.stream();
        for s in &mut self.stores {
            s.zero_raw(stream)?;
        }
        Ok(())
    }

    /// Record the live position `pos` and greatest written end `written_end` after a saved
    /// sequence prefix has been restored onto `self`.
    pub(crate) fn stand_at(&mut self, pos: u32, written_end: u32) {
        self.held = pos;
        self.at = written_end;
    }
}

impl ChainBody for GlimmerBody {
    type Input = StepInput;
    type Host = NoHost;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn card_taps(
        m: &mut GpuModel<Self>,
        rows: usize,
    ) -> Result<Option<bloomery_gpu::draft_taps::CardTaps<'_>>, GpuError> {
        let (gpu, _, body) = m.body_parts("card_taps")?;
        // Layers the host runs hand their rows over there.
        if body.host.is_some() {
            return Ok(None);
        }
        match body.draft.as_mut() {
            Some(t) => t.on_card(gpu.stream(), rows).map(Some),
            None => Ok(None),
        }
    }

    fn prompt_on_card(
        m: &mut GpuModel<Self>,
        ids: &[u32],
        window: usize,
        sink: &mut bloomery_gpu::draft_taps::CardTapsSink<'_>,
    ) -> Result<Option<u32>, GpuError> {
        crate::pass::prompt_on_card(m, ids, window, sink)
    }

    fn arch() -> Arch {
        Arch::MuseGlimmer
    }
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepInput, GpuError> {
        if pos as usize >= self.ctx {
            return Err(shape(format!("position {pos} past context {}", self.ctx)));
        }
        Ok(StepInput { token, pos })
    }
    /// The token and position words the step's embedding lookup reads, after the stores are
    /// checked to stand at `pos`: the launches advance them to `pos + 1`, which a failure past the
    /// enqueue leaves held for the next call to refuse.
    fn refresh(&mut self, stream: &CudaStream, input: &StepInput) -> Result<(), GpuError> {
        if self.held != input.pos {
            return Err(shape(format!(
                "a step at position {}; the stores stand at {} (reset after a call that failed \
                 part-way)",
                input.pos, self.held
            )));
        }
        self.run_host(stream, &[input.token], input.pos, HostRows::Step)?;
        bloomery_gpu::write_u32_async(stream, &mut self.step.s.ids, input.token)?;
        bloomery_gpu::write_u32_async(stream, &mut self.step.s.pos0, input.pos)?;
        if let Some(d) = self.draft.as_mut() {
            d.plan(1);
        }
        self.held = input.pos + 1;
        self.at = self.at.max(input.pos + 1);
        Ok(())
    }
    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        crate::step::enqueue(gpu, w, self, head)
    }
    fn reset(&mut self, _gpu: &Gpu) -> Result<(), GpuError> {
        self.held = 0;
        self.at = 0;
        self.mark = None;
        self.due = None;
        Ok(())
    }
    fn head_eps(&self) -> f32 {
        self.eps
    }
    fn resident_bytes(&self) -> usize {
        self.store_bytes()
            + self.scratch_bytes()
            + self
                .pass
                .as_ref()
                .map_or(0, |p| p.bytes() + p.slot_words_bytes())
            + self.draft.as_ref().map_or(0, DraftTaps::bytes)
    }
    fn layers(&self) -> Range<usize> {
        0..self.bindings.len()
    }
    fn host(&mut self) -> Option<&mut NoHost> {
        None
    }
}

impl CallStores for GlimmerBody {
    fn held_mut(&mut self) -> &mut u32 {
        &mut self.held
    }
    /// The body carries no waiting cut: a cut is a rollback, taken at once.
    fn apply_cut(&mut self, _stream: &CudaStream) -> Result<(), GpuError> {
        Ok(())
    }
}

/// Take back the positions from `pos` on, so the next step runs at `pos`: the ring's rows are
/// addressed by position, so the prompt at `pos` writes over the rows it took back and reads the
/// keys below `pos` where every layer still holds them ([`GlimmerBody::cut_keeps`]). Refused by
/// name, the body standing where it did and nothing enqueued: a cut a window layer's ring cannot
/// serve, and a cut of stores a call left part-way ([`held_after_rollback`]).
impl Rollback for GlimmerBody {
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        let held = held_after_rollback(self.held, pos).map_err(shape)?;
        if !self.rings_keep(pos, pos) {
            return Err(shape(format!(
                "rollback to {pos} from the written end {} loses ring keys; reset and refeed",
                self.at
            )));
        }
        self.held = held;
        // Rows from here on are another sequence's: the mark's past them are no more.
        self.mark.take_if(|m| pos < m.at());
        self.due.take_if(|at| pos < *at);
        Ok(())
    }

    /// [`Rollback::rollback`], the rings put back from the mark first where the cut is too deep for
    /// them.
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        if self.held != u32::MAX
            && !self.rings_keep(pos, pos)
            && let Some(mark) = self.mark.clone().filter(|m| m.keeps(pos, self.ctx))
        {
            self.put_rings(gpu, &mark)?;
        }
        self.rollback(pos)
    }
}

/// The positions below a prompt's end its mark still reaches. A schema's reply opens with ids the
/// prompt's own call carries, so the chat's next prompt can leave the sequence a little before the end
/// the body saw.
pub(crate) const MARK_ROOM: usize = 128;

/// Whether `rows` more rows, `past` positions after a prompt's end, leave a cut to [`MARK_ROOM`] below
/// that end out of [`CUT_REACH`].
pub(crate) fn outruns(past: usize, rows: usize) -> bool {
    past + rows + MARK_ROOM > CUT_REACH
}

/// One resident sequence of the load ([`Slots`], what a select exchanges): its layers' attention
/// stores, the position those stores stand at, and the greatest written end those stores hold.
/// Switching slots exchanges buffer handles and counters without device work; each slot's captured
/// step graphs travel beside it inside [`GpuModel`].
pub struct Seq {
    pub(crate) stores: Vec<Cache>,
    held: u32,
    at: u32,
    mark: Option<Arc<RingMark>>,
    due: Option<u32>,
    host: Option<crate::host::HostSeq>,
}

impl GlimmerBody {
    /// The live sequence exchanged with `seq`: pointers and counters alone.
    pub(crate) fn exchange(&mut self, seq: &mut Seq) {
        std::mem::swap(&mut self.stores, &mut seq.stores);
        std::mem::swap(&mut self.held, &mut seq.held);
        std::mem::swap(&mut self.at, &mut seq.at);
        std::mem::swap(&mut self.mark, &mut seq.mark);
        std::mem::swap(&mut self.due, &mut seq.due);
        if let (Some(host), Some(seq)) = (self.host.as_mut(), seq.host.as_mut()) {
            host.head_mut().swap(seq);
        }
    }
}

impl Slots for GlimmerBody {
    type Seq = Seq;

    /// A sequence of the load's shape in the state the load leaves ([`ChainBody::reset`]'s
    /// contract): zeroed K/V caches for every layer. Refused by name past the sequences the load's
    /// plan counts ([`GlimmerBody::open_placed_slots`]) or when the card has fewer free bytes than
    /// the stores take. Load-time allocation.
    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        if self.slots_made >= self.slots_planned {
            return Err(shape(format!(
                "sequence {} of a plan that counts {} resident sequences; plan the load for as \
                 many as it serves (PlanInputs::plan_with_slots, GlimmerBody::open_placed_slots)",
                self.slots_made + 1,
                self.slots_planned
            )));
        }
        let need = self.store_bytes();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(shape(format!(
                "a sequence of {need} B of stores, and the card has {free} B free"
            )));
        }
        let stores = self
            .bindings
            .iter()
            .map(|b| Cache::new_with(gpu, b, self.full_kv))
            .collect::<Result<Vec<_>, _>>()?;
        // Count only after allocation succeeds.
        self.slots_made += 1;
        Ok(Seq {
            stores,
            held: 0,
            at: 0,
            mark: None,
            due: None,
            host: self.host.as_ref().map(|h| h.head().empty_seq()),
        })
    }

    /// Exchange the live sequence's stores and counters with `seq`'s: pointer moves, no device work.
    fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        self.exchange(seq);
        Ok(())
    }

    /// Device bytes one sequence holds: its stores.
    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }
}

/// The position the stores stand at after a rollback to `pos` from `held`: `pos`. Stores a call
/// left part-way (`held` is `u32::MAX`, [`CallStores::held_mut`]) are refused by name and keep
/// that guard: how much of the failed unit's rows reached the planes and rings is not known, so
/// only a reset clears it.
fn held_after_rollback(held: u32, pos: u32) -> Result<u32, String> {
    if held == u32::MAX {
        return Err(format!(
            "rollback to {pos}: a call failed part-way and left the stores written to an unknown \
             depth; reset and refeed"
        ));
    }
    Ok(pos)
}

/// Whether the attention projections of the step and of a pass unit or verify of up to eight rows run the gemv (the
/// default) or the wide arm a longer unit runs ([`bloomery_gpu::attention_h128::Scratch::set_narrow`]): off, every walk
/// is the exact twin a gate holds the pass's rows to bit for bit. Eager mode only: a graph captured under one setting
/// keeps it.
pub fn set_attention_narrow(m: &mut GlimmerModel, on: bool) -> Result<(), GpuError> {
    m.set_mode(StepMode::Eager);
    let (_, _, body) = m.body_parts(WHAT)?;
    body.step.attention.set_narrow(on);
    body.attn_narrow = on;
    Ok(())
}

/// Whether a pass unit or a verify of more than one row runs the step's arms, each of its rows then the step's row bit for
/// bit under one [`set_attention_narrow`] setting (the twin a gate holds a drafted run's ids to), or the load's default:
/// the dense block's wide arm where [`rows_wide`] takes it, which reads each weight once for all the rows. The captures
/// are dropped and the mode kept, so the next graph walk records the setting.
pub fn set_rows_exact(m: &mut GlimmerModel, exact: bool) -> Result<(), GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    if body.rows_exact == exact {
        return Ok(());
    }
    body.rows_exact = exact;
    drop_captures(m);
    Ok(())
}

/// Whether a pass of several slots' rows ([`crate::slots`]) runs the step's arms, each row then its step's bit for bit, as
/// [`set_rows_exact`] sets it for every walk; a prompt unit and a verify keep their own arms. `BLOOMERY_SLOT_ROWS=exact`.
/// The captures are dropped and the mode kept.
pub fn set_slots_exact(m: &mut GlimmerModel, exact: bool) -> Result<(), GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    if body.slots_exact == exact {
        return Ok(());
    }
    body.slots_exact = exact;
    drop_captures(m);
    Ok(())
}

/// Whether the NVFP4 attention projections of a pass unit past the gemv's rows read their rows as FP4 on the card's FP4
/// tensor cores (W4A4, `true`) or as 8-bit blocks on the integer product (W4A8, `false`, how a load starts):
/// `BLOOMERY_PROJ_ACT`'s two words. Never while [`set_rows_exact`] holds the rows to the step's. `true` is refused by name on
/// a load that cannot run it ([`attention_fp4_missing`]), the setting as it was. Changeable between calls: the captures are
/// dropped and the mode kept, so the next graph walk records the setting.
pub fn set_attention_fp4(m: &mut GlimmerModel, on: bool) -> Result<(), GpuError> {
    let missing = attention_fp4_missing(m)?;
    let (_, _, body) = m.body_parts(WHAT)?;
    if let (true, Some((_, why))) = (on, missing) {
        return Err(shape(format!(
            "FP4 rows for the prompt pass's attention projections (BLOOMERY_PROJ_ACT=fp4): {why}; q8 runs here"
        )));
    }
    if body.attn_fp4 == on {
        return Ok(());
    }
    body.attn_fp4 = on;
    drop_captures(m);
    Ok(())
}

/// Whether the attention of a pass unit of 48 rows or more walks its keys on the tensor cores, staging a key once for 64 query
/// rows (`true`), or a row at a time as the step does (`false`, how a load starts): `BLOOMERY_PASS_ATTN`'s two words. Its
/// own switch beside [`set_rows_exact`]: with both on, a unit's rows are the step's but for this walk's f16 rounding of
/// the query rows and the weights. `true` is refused by name on a load that cannot run it ([`attention_tiles_missing`]), the
/// setting as it was. Changeable between calls, as [`set_attention_fp4`].
pub fn set_attention_tiles(m: &mut GlimmerModel, on: bool) -> Result<(), GpuError> {
    let missing = attention_tiles_missing(m)?;
    let (_, _, body) = m.body_parts(WHAT)?;
    if let (true, Some((_, why))) = (on, missing) {
        return Err(shape(format!(
            "the prompt pass's attention on the tensor cores (BLOOMERY_PASS_ATTN=tiles): {why}; rows runs here"
        )));
    }
    if body.attn_tiles == on {
        return Ok(());
    }
    body.attn_tiles = on;
    drop_captures(m);
    Ok(())
}

/// How the dense block of a pass unit past a verify's rows runs its gate, up and SwiGLU: `BLOOMERY_PASS_MLP`'s words, a load
/// starting at [`DenseArm::Split`]. Never while [`set_rows_exact`] holds the rows to the step's. A fused arm is refused by
/// name on a load that cannot run it, the setting as it was. Changeable between calls, as [`set_attention_fp4`].
pub fn set_pass_dense(m: &mut GlimmerModel, arm: DenseArm) -> Result<(), GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    if let Some(p) = body.pass.as_ref().filter(|p| p.ff_rows < p.rows)
        && arm == DenseArm::Split
    {
        return Err(shape(format!(
            "BLOOMERY_PASS_MLP=split on a prompt pass of {} rows a unit made for the fused launch: its gate and up rows hold \
             {}",
            p.rows, p.ff_rows
        )));
    }
    if arm != DenseArm::Split && !body.pass.as_ref().is_some_and(|p| p.long().holds(arm)) {
        return Err(shape(format!(
            "the prompt pass's gate and up in one launch (BLOOMERY_PASS_MLP={}): it takes a prompt pass, a build with the \
             native FP4 product, NVFP4 at every dense site and a width of whole 256-row steps; split runs here",
            arm.word()
        )));
    }
    if body.dense == arm {
        return Ok(());
    }
    body.dense = arm;
    drop_captures(m);
    Ok(())
}

/// Whether a pass unit past a verify's rows runs each sub-layer's residual join, the next sub-layer's norm and its FP4
/// rounding as one launch, where the next sub-layer's products read the FP4 columns (`BLOOMERY_PASS_JOIN`); a body starts
/// with it off, a served load where [`set_prompt_arms`] leaves it. The rows are the three launches' bit for bit. An attention on 8-bit rows ([`set_attention_fp4`] off) keeps
/// its three, a walk with the taps armed all of them. Refused by name on a load that holds no FP4 columns for its dense
/// blocks. Changeable between calls, as [`set_attention_fp4`].
pub fn set_pass_join(m: &mut GlimmerModel, on: bool) -> Result<(), GpuError> {
    let missing = pass_join_missing(m)?;
    let (_, _, body) = m.body_parts(WHAT)?;
    if let Some((_, why)) = missing.filter(|_| on) {
        return Err(shape(format!(
            "the prompt pass's joins, norms and FP4 roundings in one launch (BLOOMERY_PASS_JOIN=fused): {why}; split runs here"
        )));
    }
    if body.join_fused == on {
        return Ok(());
    }
    body.join_fused = on;
    drop_captures(m);
    Ok(())
}

/// What the load lacks for [`set_pass_join`]'s launch, as one word and in words; `None` where it runs.
fn pass_join_missing(m: &GlimmerModel) -> Result<Option<(&'static str, &'static str)>, GpuError> {
    let body = m.body(WHAT)?;
    Ok(match body.pass.as_ref() {
        None => Some((
            "no-prompt-pass",
            "no prompt pass is attached (a step's rows are joined and normed one launch each)",
        )),
        Some(p) if !p.long().joins() => Some((
            "no-fp4-rows",
            "it takes a build with the native FP4 product and NVFP4 at every dense site",
        )),
        Some(_) => None,
    })
}

/// The prompt pass's three switches as a load serves them: a named word (`Some`) through its setter, refused by name where the load
/// cannot run it; an unset one (`None`) the faster arm where the load can run it, else the other, the joins' unset word on an
/// integrated card staying `split` ([`fused_unset`]). The arms as they stand.
pub fn set_prompt_arms(
    m: &mut GlimmerModel,
    fp4: Option<bool>,
    tiles: Option<bool>,
    join: Option<bool>,
) -> Result<PromptArms, GpuError> {
    let (no_fp4, no_tiles) = (attention_fp4_missing(m)?, attention_tiles_missing(m)?);
    let integrated = bloomery_gpu::device_integrated(m.gpu().context().ordinal())?;
    let no_join = pass_join_missing(m)?.or_else(|| {
        (!fused_unset(integrated)).then_some((
            "integrated-card",
            "an integrated card keeps the joins split",
        ))
    });
    let arms = PromptArms {
        fp4: fp4.unwrap_or(no_fp4.is_none()),
        tiles: tiles.unwrap_or(no_tiles.is_none()),
        fp4_fallback: no_fp4.filter(|_| fp4.is_none()).map(|(word, _)| word),
        tiles_fallback: no_tiles.filter(|_| tiles.is_none()).map(|(word, _)| word),
        join: join.unwrap_or(no_join.is_none()),
        join_fallback: no_join.filter(|_| join.is_none()).map(|(word, _)| word),
    };
    set_attention_fp4(m, arms.fp4)?;
    set_attention_tiles(m, arms.tiles)?;
    set_pass_join(m, arms.join)?;
    Ok(arms)
}

/// [`set_prompt_arms`]'s outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptArms {
    /// The projections read FP4 rows ([`set_attention_fp4`]).
    pub fp4: bool,
    /// The attention walks its keys on the tensor cores ([`set_attention_tiles`]).
    pub tiles: bool,
    /// Why an unset `BLOOMERY_PROJ_ACT` runs `q8`, one word; `None` where it runs `fp4` or a word was named.
    pub fp4_fallback: Option<&'static str>,
    /// Why an unset `BLOOMERY_PASS_ATTN` runs `rows`, likewise.
    pub tiles_fallback: Option<&'static str>,
    /// The joins, norms and FP4 roundings are one launch ([`set_pass_join`]).
    pub join: bool,
    /// Why an unset `BLOOMERY_PASS_JOIN` runs `split`, likewise.
    pub join_fallback: Option<&'static str>,
}

impl PromptArms {
    /// `BLOOMERY_PROJ_ACT`'s word for the projections' arm.
    #[must_use]
    pub fn proj_act(&self) -> &'static str {
        if self.fp4 { "fp4" } else { "q8" }
    }

    /// `BLOOMERY_PASS_ATTN`'s word for the attention's.
    #[must_use]
    pub fn pass_attn(&self) -> &'static str {
        if self.tiles { "tiles" } else { "rows" }
    }

    /// `BLOOMERY_PASS_JOIN`'s word for the joins'.
    #[must_use]
    pub fn pass_join(&self) -> &'static str {
        if self.join { "fused" } else { "split" }
    }
}

/// What the load lacks for [`set_attention_tiles`]'s walk, as one word and in words; `None` where it runs: a prompt pass is
/// attached and a layer admits it ([`bloomery_gpu::attention_h128::Binding::serves_tiles`]).
fn attention_tiles_missing(
    m: &GlimmerModel,
) -> Result<Option<(&'static str, &'static str)>, GpuError> {
    let body = m.body(WHAT)?;
    Ok(if body.pass.is_none() {
        Some((
            "no-prompt-pass",
            "no prompt pass is attached (a prompt fed by steps attends a row at a time)",
        ))
    } else if !body.bindings.iter().any(Binding::serves_tiles) {
        Some((
            "heads-not-served",
            "no layer's heads and key store are ones the walk serves",
        ))
    } else {
        None
    })
}

/// Drop the captured graphs and keep the mode, so the next graph walk records the switches as they stand.
fn drop_captures(m: &mut GlimmerModel) {
    let mode = m.mode();
    m.set_mode(match mode {
        StepMode::Graph => StepMode::Eager,
        StepMode::Eager => StepMode::Graph,
    });
    m.set_mode(mode);
}

/// What the load lacks for [`set_attention_fp4`]'s FP4 rows, as one word and in words; `None` where it runs: a prompt pass is
/// attached and its scratch holds the native FP4 columns ([`bloomery_gpu::attention_h128::Scratch::holds_wide_fp4`]).
fn attention_fp4_missing(
    m: &GlimmerModel,
) -> Result<Option<(&'static str, &'static str)>, GpuError> {
    let body = m.body(WHAT)?;
    Ok(match body.pass.as_ref() {
        None => Some((
            "no-prompt-pass",
            "no prompt pass is attached (a prompt fed by steps runs the step's projections)",
        )),
        Some(p) if p.shape().weights == PassWeights::Fp4Weights => Some((
            "eight-bit-rows",
            "BLOOMERY_PASS_WEIGHTS=fp4-weights reads its NVFP4 with 8-bit rows",
        )),
        Some(p) if p.b.attention.holds_wide_fp4() => None,
        Some(_) if !bloomery_gpu::NATIVE_FP4 => {
            Some(("no-fp4-product", "this build has no native FP4 product"))
        }
        Some(_) => Some((
            "projections-not-nvfp4",
            "the pass holds no FP4 columns (no layer's attention projections are NVFP4)",
        )),
    })
}

/// Whether a pass unit or a verify of `rows` rows takes the dense block's wide arm ([`crate::wide`]): never while
/// [`set_rows_exact`] holds the rows to the step's or with no prompt pass attached; else past
/// [`BY_NAME_COLS`](bloomery_gpu::site::BY_NAME_COLS) rows, and below them where every site has an entry that reads BF16
/// rows or its GEMM is the native FP4 product.
pub fn rows_wide(m: &GlimmerModel, rows: usize) -> Result<bool, GpuError> {
    let body = m.body(WHAT)?;
    Ok(!body.rows_exact && body.pass.as_ref().is_some_and(|p| p.wide.takes(rows)))
}

/// Whether the loaded step's scratch holds the gemv arm ([`bloomery_gpu::attention_h128::Scratch::narrow_held`]): `false`
/// means every attention projection of a step runs the wide arm, [`set_attention_narrow`] or not.
pub fn attention_narrow_held(m: &GlimmerModel) -> Result<bool, GpuError> {
    Ok(m.body(WHAT)?.step.attention.narrow_held())
}

/// The attention projection launches the loaded step's scratch enqueued since the last call, by arm, and zero them
/// ([`bloomery_gpu::attention_h128::Scratch::take_arm_sites`]): a gate's proof that a walk ran one arm at every site.
pub fn attention_take_arm_sites(m: &mut GlimmerModel) -> Result<ArmSites, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body.step.attention.take_arm_sites())
}

/// The attention projection launches the load's prompt pass enqueued since the last call (its units and the verifies,
/// which walk the pass's scratch), by arm, and zero them: all zero on a load without the pass.
pub fn pass_take_arm_sites(m: &mut GlimmerModel) -> Result<ArmSites, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body
        .pass
        .as_mut()
        .map_or_else(ArmSites::default, |p| p.b.attention.take_arm_sites()))
}

/// The dense block's W4A16 layer runs ([`crate::wide`]: a served unit or verify of 2 to 16 rows on a load
/// whose dense sites all have an entry that reads BF16 rows) the load's prompt pass enqueued since the last
/// call, and zero them: zero on a load without the pass.
pub fn pass_take_ffn_w4a16(m: &mut GlimmerModel) -> Result<u64, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body.pass.as_mut().map_or(0, |p| p.wide.take_runs_w4a16()))
}

/// The dense blocks the load's prompt pass ran through the fused gate and up launch ([`set_pass_dense`]) since the last
/// call, and zero them: zero on a load without the pass.
pub fn pass_take_ffn_fused(m: &mut GlimmerModel) -> Result<u64, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body
        .pass
        .as_mut()
        .map_or(0, |p| p.arms_mut().map(FfnWide::take_runs_fused).sum()))
}

/// The joined norm launches of the load's prompt pass ([`set_pass_join`]) since the last call, and zero them: zero on a load
/// without the pass.
pub fn pass_take_joins(m: &mut GlimmerModel) -> Result<u64, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body
        .pass
        .as_mut()
        .map_or(0, |p| p.arms_mut().map(FfnWide::take_runs_joined).sum()))
}

/// Arm or disarm the taps of a loaded body, under eager steps (a capture then carries them): the
/// embedding norm's and each layer's output rows, and the attention's, the block's and the join's
/// at the layers `optional` names, from position `from` on. Each tap waits for the stream, so
/// the walks that take them are the gates'.
pub fn set_taps(
    m: &mut GlimmerModel,
    on: bool,
    (optional, from): (&[usize], u32),
) -> Result<(), GpuError> {
    m.set_mode(StepMode::Eager);
    let (_, _, body) = m.body_parts(WHAT)?;
    body.taps = on.then(|| Taps {
        optional: optional.to_vec(),
        from,
        log: Vec::new(),
    });
    Ok(())
}

/// The taps the armed walks recorded since the last take, in the order they were read; empty
/// while the taps are not armed.
pub fn take_taps(m: &mut GlimmerModel) -> Result<Vec<Tap>, GpuError> {
    let (_, _, body) = m.body_parts(WHAT)?;
    Ok(body
        .taps
        .as_mut()
        .map(|t| std::mem::take(&mut t.log))
        .unwrap_or_default())
}

pub(crate) fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}

#[cfg(test)]
mod tests {
    use super::{finite_or_named, held_after_rollback};

    /// A rollback moves the stores' position to its target, and stores a call left part-way
    /// (`held` at `u32::MAX`) refuse it by name whatever the target, so the guard a failed call
    /// set is never cleared by a cut. Mutant: the `u32::MAX` test removed (the cut then stands at its
    /// target).
    #[test]
    fn a_rollback_does_not_clear_the_part_way_guard() {
        assert_eq!(held_after_rollback(3000, 2487), Ok(2487));
        assert_eq!(held_after_rollback(0, 0), Ok(0));
        for pos in [0, 5, u32::MAX - 1] {
            let e = held_after_rollback(u32::MAX, pos).unwrap_err();
            assert!(e.contains("failed part-way"), "{e}");
            assert!(e.contains(&format!("rollback to {pos}")), "{e}");
        }
    }

    /// A value that is not finite in a made norm row is refused by the tensor's name and the
    /// value's index; a finite row passes. Mutants: the test `is_finite` removed; the index of the
    /// first replaced by the last; the tensor's name dropped from the refusal.
    #[test]
    fn a_made_norm_row_with_a_value_that_is_not_finite_is_refused_by_name() {
        let name = "blk.0.post_attention_norm.weight";
        assert!(finite_or_named(name, &[1.0, 2.0, 3.0]).is_ok());
        assert!(finite_or_named(name, &[]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = finite_or_named(name, &[1.0, bad, bad])
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("blk.0.post_attention_norm.weight[1] is not finite"),
                "{e}"
            );
        }
    }
}
