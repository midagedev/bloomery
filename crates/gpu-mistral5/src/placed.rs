//! A Mistral 5 load by a placement plan ([`Body::open_placed`]): the stage card holds the trunk
//! (every mixer, the wide residual's boundaries, the dense and shared blocks, the routers and the
//! latent projections), the head and the mixers' state, and each `E` block's card share of its
//! routed experts (the plan's id prefix, in the common relu² leg's MXFP4 form); the common host tier
//! ([`bloomery_gpu::host::placed`]) serves the rest of each block's picks over the latent's width,
//! the routed experts' input. The token embedding stays where the plan keeps it: on the host, a
//! row a step looked up and uploaded ([`HostEmbed`]).
//!
//! An `E` block with a host share runs in three parts around the host tier's step port:
//!
//! - **front**: the block's front (the readers, the shortcut row, the router and the latent
//!   down-projection), the latent row copied into the boundary's activation, the handoff of the
//!   ids and the weights with each slot's place in the card's stacks, and the go. The routed
//!   branch reads the block-start shortcut row, so the host starts before the mixer.
//! - **shadow**, under the host's work: the card's slots at their places, then the mixer.
//! - **back**: the mixer's write and the shared expert, then the wait, the card's slots and the
//!   host's weighted sum joined before the routed norm (the sum is linear in the slots' rows), the
//!   latent up-projection.
//!
//! Every other block runs whole in the front. A placed load walks its prompt as steps
//! ([`Body::prompt`]).

use std::sync::Arc;

use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::StepLeg;
use bloomery_gpu::host::placed::{PlacedHost, PlacedSide, SideShape};
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencySpec, hosted_stacks_named};
use bloomery_gpu::hybrid::{Hybrid, SlotMap};
use bloomery_gpu::model::{HostServed, hosted_hybrid_at, refuse_reserve_past, stage_run};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel, PinnedStage, Pitched, dtod_2d};
use bloomery_levers::HostCfg;
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::mistral5::place::PlanInputs;
use model::arch::mistral5::spec::Ffn;
use model::arch::mistral5::{host as host_layer, names};
use model::embed::EmbedTable;
use model::placement::Plan;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

use super::{Body, Update, join_parts};
use crate::block::Program;
use crate::mixer::MixerCall;
use crate::moe::{N_EXPERT, N_USED};

/// What the placed load's refusals name.
const PLACED: &str = "mistral5 placed load";

/// The step's walk: one row through the host tier's step port.
const STEP_WALK: Overlap = Overlap {
    units: 1,
    cols: 1,
    port: PortKind::Step,
};

/// The rows in flight the host boundary holds: the step's one.
const LOAD_ROWS: usize = 1;

/// The rows a placed load's block program and mixers take at once: the step's one (the prompt
/// walks as steps).
const PLACED_ROWS: usize = 1;

/// The card bytes a placed load makes beside the plan's terms and the mixers' state: the block
/// program's rows at [`PLACED_ROWS`], the embedding row, the placed side and the boundary. The
/// plan reserves them (`model::arch::mistral5::place::PLACED_RESERVE`); the load refuses by
/// name past it.
fn beside_bytes(body: &Body, placed: Option<&PlacedHost>) -> u64 {
    (body.prog.bytes()
        + body.emb.num_bytes()
        + body.emb_pos.num_bytes()
        + body.emb_nk.num_bytes()
        + placed.map_or(0, PlacedHost::device_bytes)) as u64
}

/// The token embedding on the host and the pinned row a step uploads.
pub struct HostEmbed {
    table: EmbedTable,
    row: PinnedStage<f32>,
    width: usize,
}

impl HostEmbed {
    /// Token `token`'s row looked up on the host and uploaded into the first row of `emb`.
    /// Refused by name: a token past the table.
    pub(super) fn upload(
        &mut self,
        stream: &CudaStream,
        token: u32,
        emb: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let width = self.width;
        self.table
            .row_into(token, self.row.host_mut()?)
            .map_err(|e| GpuError::shape(PLACED, format!("token {token}'s row: {e}")))?;
        self.row.upload_into(stream, emb, width)
    }
}

/// The names of block `b`'s routed stacks as the host tier's residency reads them: `[up, up,
/// down]` (no gate: relu²).
fn stack_names(b: usize) -> [String; 3] {
    let up = names::block_tensor(b, names::FFN_UP_EXPS);
    [up.clone(), up, names::block_tensor(b, names::FFN_DOWN_EXPS)]
}

impl Body {
    /// Card `card` of `plan`, which `inputs` made from `model`'s header, resident: the trunk, the
    /// head, the mixers' state at `ctx` positions and each `E` block's card share of its stacks;
    /// the host tier over the blocks the plan hosts experts of; the embedding where the plan keeps
    /// it. A folder's card tensors are read through its part source. Refused by name: a plan of
    /// another block count or of more than one stage card, an expert tier card, a context past the
    /// plan's, a block whose card stacks are not its card count's, buffers beside the plan's terms
    /// past its reserve.
    pub fn open_placed(
        model: impl Into<Model>,
        (plan, inputs): (&Plan<'_>, &PlanInputs),
        card: usize,
        host: HostCfg,
        ctx: usize,
    ) -> Result<GpuModel<Body>, GpuError> {
        let hp = &inputs.hp;
        let blocks = hp.layout.blocks();
        let n = blocks.len();
        let (model_file, origin) = model.into().into_origin(Residency::Off, plan)?;
        let (_, plan_ctx) = stage_run(PLACED, plan, card, n)?;
        if ctx == 0 || ctx > plan_ctx {
            return Err(GpuError::shape(
                PLACED,
                format!("a context of {ctx} positions; the plan holds {plan_ctx}"),
            ));
        }
        if let Some(tier) = plan.machine.expert_tiers().next() {
            return Err(GpuError::shape(
                PLACED,
                format!(
                    "card {} is an expert tier card: the body serves its host share from the host \
                     tier alone",
                    tier.name
                ),
            ));
        }
        let routed: Vec<bool> = blocks.iter().map(|b| b.ffn == Ffn::Moe).collect();
        let first = routed.iter().position(|&r| r);
        let last = routed.iter().rposition(|&r| r);
        let (Some(first), Some(last)) = (first, last) else {
            return Err(GpuError::shape(PLACED, "a trunk with no E block"));
        };
        let run = first..last + 1;
        let spec = ResidencySpec::hosted(
            Residency::Off,
            N_USED,
            LOAD_ROWS,
            Arc::new(hosted_stacks_named(
                &inputs.model,
                PLACED,
                (n, true),
                stack_names,
            )?),
        );
        let reserve = inputs.prompt_reserve;
        GpuModel::load_placed_from(
            model_file,
            origin.bytes(),
            plan,
            card,
            host,
            spec,
            (&[], 0),
            |stream, _file, _layers, w| join_parts(stream, w, hp),
            |gpu, file, w, set, glue| {
                let map = SlotMap::of_plan(plan, card, None, run.clone(), N_EXPERT)?;
                let mut n_card = vec![0; n];
                for b in run.clone().filter(|&b| routed[b]) {
                    n_card[b] = map.on_card(b)?;
                }
                let mut body = Body::load(gpu, w, hp, (ctx, PLACED_ROWS), &n_card)?;
                if w.get(&names::token_embd()).is_none() {
                    let table = EmbedTable::new(Arc::clone(file), &names::token_embd(), hp.n_embd)
                        .map_err(|e| GpuError::shape(PLACED, format!("the embedding: {e}")))?;
                    if table.n_vocab() != hp.n_vocab {
                        return Err(GpuError::shape(
                            PLACED,
                            format!(
                                "an embedding of {} rows; the file's vocabulary is {}",
                                table.n_vocab(),
                                hp.n_vocab
                            ),
                        ));
                    }
                    body.embed = Some(HostEmbed {
                        table,
                        row: PinnedStage::new(gpu.context(), hp.n_embd)?,
                        width: hp.n_embd,
                    });
                }
                let shape = SideShape {
                    n_expert: N_EXPERT,
                    n_used: N_USED,
                    width: hp.moe.latent,
                };
                let side = PlacedSide::new_routed(
                    gpu,
                    &map,
                    (n, shape),
                    PLACED,
                    |b| routed[b],
                    |b, on_card| {
                        let held = body.prog.n_card(b);
                        if held == on_card {
                            Ok(())
                        } else {
                            Err(GpuError::shape(
                                PLACED,
                                format!(
                                    "block {b}: the slot map puts {on_card} experts on the card, \
                                     its stacks hold {held}"
                                ),
                            ))
                        }
                    },
                )?;
                let hosted_set = side.hosted_set();
                if !hosted_set.is_empty() {
                    let hybrid = hosted_hybrid_at(
                        (gpu, file, plan),
                        (&hosted_set, n, map),
                        (host, set, &glue),
                        (
                            HostWidths {
                                embd: hp.moe.latent,
                                ff: hp.moe.ff,
                                n_used: N_USED,
                            },
                            LOAD_ROWS,
                        ),
                        None,
                        |src| {
                            hosted_set
                                .iter()
                                .map(|&b| host_layer::layer(src, hp, b))
                                .collect::<Result<Vec<_>, _>>()
                        },
                    )?;
                    let mut placed = PlacedHost::new(
                        gpu,
                        TierShell::new(hybrid, glue, hp.n_embd, PLACED),
                        side,
                    )?;
                    placed.prepare_step_union()?;
                    placed.start_residency(gpu)?;
                    body.placed = Some(placed);
                }
                refuse_reserve_past(
                    PLACED,
                    "step buffers",
                    reserve,
                    beside_bytes(&body, body.placed.as_ref()),
                    "the block program's rows, the embedding row, the placed side and the \
                     boundary",
                )?;
                Ok(body)
            },
        )
    }

    /// The card's experts of each block (0 on a block without an `E` sublayer).
    #[must_use]
    pub fn card_experts(&self) -> Vec<usize> {
        (0..self.walk.len()).map(|b| self.prog.n_card(b)).collect()
    }

    /// The blocks the host tier serves a share of, in order (none on a whole-card load).
    #[must_use]
    pub fn hosted_blocks(&self) -> Vec<usize> {
        self.placed
            .as_ref()
            .map_or_else(Vec::new, |p| p.side.hosted_set())
    }

    /// Whether the embedding is the host's.
    #[must_use]
    pub fn host_embedding(&self) -> bool {
        self.embed.is_some()
    }

    /// The host tier, for an instrument (`None` on a load with no host share).
    #[must_use]
    pub fn host_tier(&self) -> Option<&Hybrid<HostRun>> {
        self.placed.as_ref().map(PlacedHost::hybrid)
    }

    /// A timing probe's cut of the host tier's routed slots (`Hybrid::set_route_cut`): `Some(0)`
    /// leaves every host slot unrun, so a step's wall is the card's and the hand-offs' alone. The
    /// card still weighs the host slots, so the logits are not the model's. Refused by name on a
    /// load with no host share.
    pub fn cut_host_slots(&mut self, cut: Option<usize>) -> Result<(), GpuError> {
        let placed = self.placed.as_mut().ok_or_else(|| {
            GpuError::shape(
                PLACED,
                "a cut of the host's slots on a load with no host share",
            )
        })?;
        placed.shell.hybrid.set_route_cut(cut);
        Ok(())
    }
}

/// A placed load's taps, a gate's instrument ([`Body::arm_taps`]): device rows the step walk
/// writes by copies, so the captured graph holds them and every replay refreshes them. They hold
/// the last step's row: the streams after each sublayer's write, what it wrote, the final hidden
/// row, and each `E` block's routes as its experts read them. Armed forced, the walk first copies
/// the rows [`PlacedTaps::force`] wrote over the router's, so the host and the card experts take
/// them (teacher-forced routes).
pub struct PlacedTaps {
    streams: DeviceBuffer<f32>,
    update: DeviceBuffer<f32>,
    extra: DeviceBuffer<f32>,
    hidden: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    forced_ids: DeviceBuffer<u32>,
    forced_weights: DeviceBuffer<f32>,
    forced: bool,
    sublayers: usize,
    blocks: usize,
    streams_n: usize,
    dim: usize,
}

/// What the taps held after a step, read back ([`Body::read_taps`]).
#[derive(Clone, Debug, Default)]
pub struct TapRead {
    /// `[sublayers][streams · dim]`.
    pub streams: Vec<f32>,
    /// `[sublayers][dim]`: a mixer's output, the dense output, or an `E` sublayer's routed and
    /// shared sum.
    pub update: Vec<f32>,
    pub hidden: Vec<f32>,
    /// `[blocks][N_USED]`; the rows of a block with no experts are not written.
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
}

fn row(width: usize) -> Pitched {
    Pitched {
        width: width * 4,
        rows: 1,
        dev_pitch: width * 4,
        host_pitch: width * 4,
    }
}

impl PlacedTaps {
    /// Write the routes the next steps force, `[blocks][N_USED]` ids and weights (a block with no
    /// experts any value). Refused by name on taps armed free, or rows of another length.
    pub fn force(
        &mut self,
        stream: &CudaStream,
        ids: &[u32],
        weights: &[f32],
    ) -> Result<(), GpuError> {
        let n = self.blocks * N_USED;
        if !self.forced || ids.len() != n || weights.len() != n {
            return Err(GpuError::shape(
                PLACED,
                format!(
                    "forced routes of {} ids and {} weights on taps armed {}; they hold {n}",
                    ids.len(),
                    weights.len(),
                    if self.forced { "forced" } else { "free" }
                ),
            ));
        }
        bloomery_gpu::WindowMut::<u32>::of_mut(&mut self.forced_ids, 0, n)?
            .copy_from_host(stream, ids)?;
        bloomery_gpu::WindowMut::<f32>::of_mut(&mut self.forced_weights, 0, n)?
            .copy_from_host(stream, weights)?;
        Ok(())
    }

    fn written(
        &mut self,
        stream: &CudaStream,
        prog: &Program,
        sub: usize,
        upd: Update,
    ) -> Result<(), GpuError> {
        let (d, w) = (self.dim, self.streams_n * self.dim);
        if sub >= self.sublayers {
            return Err(GpuError::shape(
                PLACED,
                format!("a tap of sublayer {sub} of {}", self.sublayers),
            ));
        }
        let t = prog.taps();
        dtod_2d(
            stream,
            (t.streams, 0),
            (&mut self.streams, sub * w * 4),
            row(w),
        )?;
        let src = match upd {
            Update::Mixer => t.mixer_out,
            Update::Dense | Update::Moe => t.upd,
        };
        dtod_2d(stream, (src, 0), (&mut self.update, sub * d * 4), row(d))?;
        if upd == Update::Moe {
            dtod_2d(stream, (t.extra, 0), (&mut self.extra, sub * d * 4), row(d))?;
        }
        Ok(())
    }

    fn routed(
        &mut self,
        stream: &CudaStream,
        prog: &mut Program,
        b: usize,
    ) -> Result<(), GpuError> {
        let (ids, weights) = prog.routes_mut(b)?;
        let at = b * N_USED * 4;
        if self.forced {
            dtod_2d(stream, (&self.forced_ids, at), (ids, 0), row(N_USED))?;
            dtod_2d(
                stream,
                (&self.forced_weights, at),
                (weights, 0),
                row(N_USED),
            )?;
        }
        dtod_2d(stream, (&*ids, 0), (&mut self.ids, at), row(N_USED))?;
        dtod_2d(stream, (&*weights, 0), (&mut self.weights, at), row(N_USED))
    }

    fn readout(&mut self, stream: &CudaStream, prog: &Program) -> Result<(), GpuError> {
        let d = self.dim;
        dtod_2d(
            stream,
            (prog.taps().readout, 0),
            (&mut self.hidden, 0),
            row(d),
        )
    }
}

impl Body {
    /// Arm the taps of a placed load for `sublayers` sublayers of `streams` streams; `forced`, the
    /// routes [`PlacedTaps::force`] writes replace the router's. Changes the step's launches: the
    /// step graph is captured again after it. Refused by name on a whole-card load.
    pub fn arm_taps(
        &mut self,
        gpu: &Gpu,
        (sublayers, streams): (usize, usize),
        forced: bool,
    ) -> Result<(), GpuError> {
        if self.placed.is_none() && self.embed.is_none() {
            return Err(GpuError::shape(
                PLACED,
                "taps of a whole-card load: its passes take a probe",
            ));
        }
        let (s, d, n) = (gpu.stream(), self.dim, self.walk.len());
        self.taps = Some(PlacedTaps {
            streams: DeviceBuffer::zeroed(s, sublayers * streams * d)?,
            update: DeviceBuffer::zeroed(s, sublayers * d)?,
            extra: DeviceBuffer::zeroed(s, sublayers * d)?,
            hidden: DeviceBuffer::zeroed(s, d)?,
            ids: DeviceBuffer::zeroed(s, n * N_USED)?,
            weights: DeviceBuffer::zeroed(s, n * N_USED)?,
            forced_ids: DeviceBuffer::zeroed(s, n * N_USED)?,
            forced_weights: DeviceBuffer::zeroed(s, n * N_USED)?,
            forced,
            sublayers,
            blocks: n,
            streams_n: streams,
            dim: d,
        });
        Ok(())
    }

    /// The armed taps, for [`PlacedTaps::force`].
    pub fn taps_mut(&mut self) -> Result<&mut PlacedTaps, GpuError> {
        self.taps.as_mut().ok_or(GpuError::State {
            what: PLACED,
            missing: "armed taps",
        })
    }

    /// What the armed taps hold now (synchronizes the stream).
    pub fn read_taps(&self, stream: &CudaStream) -> Result<TapRead, GpuError> {
        let t = self.taps.as_ref().ok_or(GpuError::State {
            what: PLACED,
            missing: "armed taps",
        })?;
        let update = t.update.to_host_vec(stream)?;
        let extra = t.extra.to_host_vec(stream)?;
        let moe: Vec<bool> = {
            let mut m = vec![false; t.sublayers];
            for wk in &self.walk {
                if let (true, Some(at)) = (wk.moe, wk.ffn_at) {
                    m[at] = true;
                }
            }
            m
        };
        let d = t.dim;
        let update = update
            .chunks(d)
            .zip(extra.chunks(d))
            .zip(&moe)
            .flat_map(|((u, e), &m)| {
                u.iter()
                    .zip(e)
                    .map(move |(a, b)| if m { a + b } else { *a })
            })
            .collect();
        Ok(TapRead {
            streams: t.streams.to_host_vec(stream)?,
            update,
            hidden: t.hidden.to_host_vec(stream)?,
            ids: t.ids.to_host_vec(stream)?,
            weights: t.weights.to_host_vec(stream)?,
        })
    }
}

/// The captured decode step of a placed load: the walk `(1, 1, Step)` through the host tier's
/// step port, then the readout and the head.
pub(super) fn step(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    placed: &mut PlacedHost,
    head: &mut Head,
) -> Result<(), GpuError> {
    if body.embed.is_none() {
        return Err(GpuError::shape(
            PLACED,
            "a placed step whose embedding is on the card: the plan keeps it on the host",
        ));
    }
    body.prog.begin(gpu, 1)?;
    {
        let PlacedHost { shell, side, .. } = placed;
        let mut leg = StepLeg::new(gpu.stream(), &mut shell.hybrid);
        let n = body.walk.len();
        let mut walk = StepWalk {
            gpu,
            w,
            body: &mut *body,
            side,
            pending: None,
        };
        sched::walk(STEP_WALK, n, &mut leg, &mut walk)?;
        if let Some((sub, upd)) = walk.pending.take() {
            walk.body.prog.enqueue_readout(gpu)?;
            walk.tap_written(sub, upd)?;
        } else {
            walk.body.prog.enqueue_readout(gpu)?;
        }
    }
    {
        let Body { prog, taps, .. } = &mut *body;
        if let Some(t) = taps.as_mut() {
            t.readout(gpu.stream(), prog)?;
        }
    }
    let d = body.dim;
    dtod_2d(
        gpu.stream(),
        (body.prog.taps().readout, 0),
        (head.input_mut(), 0),
        Pitched {
            width: d * 4,
            rows: 1,
            dev_pitch: d * 4,
            host_pitch: d * 4,
        },
    )?;
    head.enqueue(gpu, w)
}

/// The step's walk over the blocks.
struct StepWalk<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    body: &'a mut Body,
    side: &'a mut PlacedSide,
    /// The sublayer whose write the next boundary carries, and where its update stands (the
    /// taps' order, as `Body::enqueue_pass` probes).
    pending: Option<(usize, Update)>,
}

impl StepWalk<'_> {
    /// The armed taps' copy of sublayer `sub`'s write.
    fn tap_written(&mut self, sub: usize, upd: Update) -> Result<(), GpuError> {
        let Body { prog, taps, .. } = &mut *self.body;
        match taps.as_mut() {
            Some(t) => t.written(self.gpu.stream(), prog, sub, upd),
            None => Ok(()),
        }
    }

    /// The armed taps' routes of `E` block `b` (forced first, when armed so).
    fn tap_routed(&mut self, b: usize) -> Result<(), GpuError> {
        let Body { prog, taps, .. } = &mut *self.body;
        match taps.as_mut() {
            Some(t) => t.routed(self.gpu.stream(), prog, b),
            None => Ok(()),
        }
    }

    /// After block `b`'s mixer write (and, with an FFN, its back): the taps of the mixer, and the
    /// sublayer the next boundary carries.
    fn tap_block_end(&mut self, b: usize) -> Result<(), GpuError> {
        let wk = self.body.walk[b];
        if wk.ffn {
            self.tap_written(wk.mixer_at, Update::Mixer)?;
            let sub = wk
                .ffn_at
                .ok_or_else(|| GpuError::shape(PLACED, "an FFN's index"))?;
            self.pending = Some((sub, if wk.moe { Update::Moe } else { Update::Dense }));
        } else {
            self.pending = Some((wk.mixer_at, Update::Mixer));
        }
        Ok(())
    }

    /// Block `b`'s mixer.
    fn mixer(&mut self, b: usize) -> Result<(), GpuError> {
        let Body { prog, mixers, .. } = &mut *self.body;
        prog.enqueue_mixer(self.gpu, b, &mut MixerCall { mixers, w: self.w })
    }

    /// Block `b` whole: every expert of an `E` block on the card.
    fn whole(&mut self, b: usize) -> Result<(), GpuError> {
        let wk = self.body.walk[b];
        if wk.moe {
            self.body
                .prog
                .enqueue_card_experts(self.gpu, self.w, b, N_EXPERT)?;
        }
        self.mixer(b)?;
        if wk.ffn {
            self.body.prog.enqueue_back(self.gpu, self.w, b)?;
            self.tap_block_end(b)?;
            if wk.moe {
                self.body
                    .prog
                    .enqueue_join(self.gpu, self.w, b, None, N_EXPERT)?;
            }
        } else {
            self.tap_block_end(b)?;
        }
        Ok(())
    }
}

impl<'a> LayerProgram for StepWalk<'a> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.side.hosted(at.layer)
    }

    /// A block with no host share whole; a hosted one up to its go.
    fn front(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        let (gpu, w) = (self.gpu, self.w);
        {
            let Body { prog, emb, .. } = &mut *self.body;
            prog.enqueue_front(gpu, w, b, (b == 0).then_some(&*emb))?;
        }
        if let Some((sub, upd)) = self.pending.take() {
            self.tap_written(sub, upd)?;
        }
        if self.body.walk[b].moe {
            self.tap_routed(b)?;
        }
        if !self.side.hosted(b) {
            return self.whole(b);
        }
        let hy: &mut Hybrid<HostRun> = leg.hybrid();
        let latent = self.body.prog.latent();
        dtod_2d(
            gpu.stream(),
            (self.body.prog.latent_rows(), 0),
            (hy.boundary_mut().normed_mut(), 0),
            Pitched {
                width: latent * 4,
                rows: 1,
                dev_pitch: latent * 4,
                host_pitch: latent * 4,
            },
        )?;
        self.side.go(gpu, self.body.prog.route_one(), hy, b)
    }

    /// The card's slots at their places, then the mixer, under the host's work.
    fn shadow(&mut self, _leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        if !self.side.hosted(b) {
            return Ok(());
        }
        self.body
            .prog
            .enqueue_card_experts_at(self.gpu, self.w, b, self.side.sel())?;
        self.mixer(b)
    }

    /// The mixer's write and the shared expert, the wait, the join with the host's sum and the
    /// latent up-projection.
    fn back(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        if !self.side.hosted(b) {
            return Ok(());
        }
        let (gpu, w) = (self.gpu, self.w);
        self.body.prog.enqueue_back(gpu, w, b)?;
        self.tap_block_end(b)?;
        let hy: &mut Hybrid<HostRun> = leg.hybrid();
        hy.boundary().enqueue_back_of(gpu.stream(), 0, b)?;
        let hsum = hy.boundary().hsum_of(0)?;
        self.body
            .prog
            .enqueue_join_hosted(gpu, w, b, (self.side.sel(), hsum))?;
        hy.row_enqueued(b, 0)
    }
}
