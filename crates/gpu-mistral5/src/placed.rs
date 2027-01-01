//! A Mistral 5 load by a placement plan ([`Body::open_placed`]): the stage card holds the trunk
//! (every mixer, the wide residual's boundaries, the dense and shared blocks, the routers and the
//! latent projections), the head and the mixers' state, and each `E` block's card share of its
//! routed experts (the plan's id prefix, in the common relu² leg's form of their type); the common host tier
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
//! Every other block runs whole in the front.
//!
//! A prompt runs as units of up to the load's pass rows ([`Body::prompt`]), each unit through
//! every block at once ([`walk_pass`], the walk `(1, m, Batch)`): a hosted block's front ends with
//! the download of the unit's latent rows, ids and weights to the host tier's batch set; its
//! shadow places the unit's slots over the slot map ([`PlacedSide::places_rows`]), runs the
//! card's slots at those places and the mixer while the calling thread serves the host's union
//! (each distinct host expert read once for every row of the unit that picked it); its back joins
//! the card's slots with the host's sums the serve uploaded. A load opened with passes of one row
//! walks its prompt as steps.

use std::cell::Cell;
use std::sync::Arc;

use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::folder::Model;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::page::HandoffLayout;
use bloomery_gpu::host::placed::{PlacedHost, PlacedSide, SideShape};
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::step::HandoffTarget;
use bloomery_gpu::host::swap::{PassReport, Residency};
use bloomery_gpu::host::swap_source::{Convert, FileStacks, PlanStacks, ResidencySpec, StackFacts};
use bloomery_gpu::host::{BatchLeg, PassKind, StepLeg};
use bloomery_gpu::hybrid::{Hybrid, SlotMap};
use bloomery_gpu::joined::Joins;
use bloomery_gpu::model::{HostServed, hosted_hybrid_cols, refuse_reserve_past, stage_run};
use bloomery_gpu::prompt_timing::{Mark, PromptStats, PromptTiming};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel, PinnedStage, Pitched, Window, WindowMut, dtod_2d};
use bloomery_levers::HostCfg;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use gguf::GgmlType;
use model::arch::mistral5::place::PlanInputs;
use model::arch::mistral5::spec::Ffn;
use model::arch::mistral5::{host as host_layer, names};
use model::embed::EmbedTable;
use model::placement::{ModelTensors, Plan};
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};

pub use super::stream::{RESIDENCY_SERVING, residency_at, xstream_word};
use super::{Body, Update, join_parts};
use crate::block::Program;
use crate::mixer::MixerCall;
use crate::moe::{N_EXPERT, N_USED};

/// What the placed load's refusals name.
const PLACED: &str = "mistral5 placed load";

/// The walk of a captured pass of `m` consecutive positions through the host tier's step port, one
/// go a hosted block: the step at one, a draft's verify past it.
const fn step_walk(m: usize) -> Overlap {
    Overlap {
        units: 1,
        cols: m,
        port: PortKind::Step,
    }
}

/// What the pass's walk's refusals name.
const PASS: &str = "mistral5 placed pass";

/// The rows in flight the host boundary holds: the step's one.
const LOAD_ROWS: usize = 1;

/// The columns the host boundary's row holds on a load with passes of `rows` rows: the most rows a
/// draft's verify takes ([`super::VERIFY_ROWS`]), one where the load walks no pass.
const fn page_cols(rows: usize) -> usize {
    if rows > 1 { super::VERIFY_ROWS } else { 1 }
}

/// The card bytes a placed load makes beside the plan's terms: the block program's and the mixers'
/// rows at the load's pass rows, the embedding rows, the placed side and the boundary, and the
/// hosted pass's buffers. The plan reserves them (`model::arch::mistral5::place::placed_reserve`);
/// the load refuses by name past it. The indexer's scores over the context's positions are the
/// plan's position scratch, counted at the context (`plan_inputs`), so they are not these bytes:
/// counted here too, a load past ctx ~70k was refused (883,365,112 bytes against 669,515,776 at
/// ctx 262,144 and 384 rows, 2026-12-18) where the plan held them.
fn beside_bytes(body: &Body, placed: Option<&PlacedHost>) -> u64 {
    (body.prog.bytes()
        + (body.mixers.scratch_bytes() - body.mixers.score_bytes())
        + body.emb.num_bytes()
        + body.emb_pos.num_bytes()
        + body.emb_nk.num_bytes()
        + body.hosted.as_ref().map_or(0, HostedPass::bytes)
        + placed.map_or(0, PlacedHost::device_bytes)) as u64
}

/// The token embedding on the host and the pinned rows a pass uploads.
pub struct HostEmbed {
    table: EmbedTable,
    rows: PinnedStage<f32>,
    width: usize,
}

impl HostEmbed {
    /// The rows of `ids` looked up on the host and uploaded into the first rows of `emb` (one
    /// copy). Refused by name: a token past the table, more ids than the pinned rows hold.
    pub(super) fn upload(
        &mut self,
        stream: &CudaStream,
        ids: &[u32],
        emb: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        // The lookup borrows the table beside the pinned rows it fills.
        let HostEmbed { table, rows, width } = self;
        Self::look_up(table, *width, stream, rows, ids, emb)
    }

    /// [`HostEmbed::upload`] through the caller's own pinned `rows` (the bulk prompt's chunks,
    /// whose lookups go on while the card reads the chunk before).
    pub(super) fn upload_from(
        &self,
        stream: &CudaStream,
        rows: &mut PinnedStage<f32>,
        ids: &[u32],
        emb: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        Self::look_up(&self.table, self.width, stream, rows, ids, emb)
    }

    fn look_up(
        table: &EmbedTable,
        width: usize,
        stream: &CudaStream,
        rows: &mut PinnedStage<f32>,
        ids: &[u32],
        emb: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let host = rows.host_mut()?;
        if ids.len() * width > host.len() {
            return Err(GpuError::shape(
                PLACED,
                format!(
                    "{} embedding rows; the pinned rows hold {}",
                    ids.len(),
                    host.len() / width
                ),
            ));
        }
        table
            .rows_into(ids, &mut host[..ids.len() * width])
            .map_err(|e| GpuError::shape(PLACED, format!("{} embedding rows: {e}", ids.len())))?;
        rows.upload_into(stream, emb, ids.len() * width)
    }
}

/// The hosted prompt pass's buffers beside the placed side: the host's sums of a unit's rows (the
/// latent's width a row, where the batch leg's upload lands them) and the places of a unit's
/// routed slots in the card's stacks, or the host mark. The plan's reserve counts them
/// (`model::arch::mistral5::place::placed_reserve`).
pub(crate) struct HostedPass {
    hsum: DeviceBuffer<f32>,
    pub(super) sel: DeviceBuffer<u32>,
}

impl HostedPass {
    /// The buffers for units of up to `rows` rows of `latent` values routing [`N_USED`] slots a
    /// row. Load-time only.
    fn new(stream: &CudaStream, (rows, latent): (usize, usize)) -> Result<HostedPass, GpuError> {
        Ok(HostedPass {
            hsum: DeviceBuffer::zeroed(stream, rows * latent)?,
            sel: DeviceBuffer::zeroed(stream, rows * N_USED)?,
        })
    }

    /// The device bytes the buffers hold.
    fn bytes(&self) -> usize {
        self.hsum.num_bytes() + self.sel.num_bytes()
    }
}

/// The names of block `b`'s routed stacks in the plan's three-stack read ([`PlanStacks`]): `[up,
/// up, down]` (no gate: relu², the up in the gate's place).
fn stack_names(b: usize) -> [String; 3] {
    let up = names::block_tensor(b, names::FFN_UP_EXPS);
    [up.clone(), up, names::block_tensor(b, names::FFN_DOWN_EXPS)]
}

/// The types of each of the first `n` blocks' routed stacks as the card holds them, up and down: a
/// checkpoint folder's MXFP4 rows are blocks there.
fn expert_tys(model: &ModelTensors, n: usize) -> Vec<Option<[GgmlType; 2]>> {
    let of = |b: usize, stem: &str| {
        let name = names::block_tensor(b, stem);
        let ty = model.tensors.iter().find(|t| t.name == name)?.ty;
        Some(if ty == GgmlType::MXFP4_ROWS {
            GgmlType::MXFP4
        } else {
            ty
        })
    };
    (0..n)
        .map(|b| Some([of(b, names::FFN_UP_EXPS)?, of(b, names::FFN_DOWN_EXPS)?]))
        .collect()
}

/// The routed stacks as the residency machine's source reads them: an expert's up and down, the
/// plan's three-stack read ([`stack_names`]) less the up it lists in the gate's place, so an admit
/// copies the two matrices once each (3,342,336 bytes an expert, not 5,013,504).
struct RoutedPair(PlanStacks);

impl FileStacks for RoutedPair {
    fn names(&self, layer: usize) -> Vec<String> {
        self.0.names(layer).split_off(1)
    }

    fn types(&self, layer: usize) -> &[GgmlType] {
        let types = self.0.types(layer);
        types.get(1..).unwrap_or(types)
    }

    fn map_layers(&self) -> Option<usize> {
        self.0.map_layers()
    }

    fn capacity(&self, layer: usize) -> Option<usize> {
        self.0.capacity(layer)
    }

    fn unrouted(&self) -> Vec<usize> {
        self.0.unrouted()
    }

    fn part_rooms(&self) -> bool {
        true
    }

    fn open(
        &self,
        dims: &[u64],
        parts: &[usize],
        sidecar: bool,
        ctx: &Arc<CudaContext>,
    ) -> Result<Option<Arc<dyn Convert>>, GpuError> {
        self.0.open(dims, parts, sidecar, ctx)
    }
}

impl Body {
    /// Card `card` of `plan`, which `inputs` made from `model`'s header, resident: the trunk, the
    /// head, the mixers' state at `ctx` positions and each `E` block's card share of its stacks;
    /// the host tier over the blocks the plan hosts experts of; the embedding where the plan keeps
    /// it; prompt passes of up to `rows` rows (one walks a prompt as steps), which the plan's
    /// reserve must hold ([`PlanInputs`] made at the same rows). A folder's card tensors are read
    /// through its part source. Refused by name: a plan of another block count or of more than one
    /// stage card, an expert tier card, a context past the plan's, passes of no row, a block whose
    /// card stacks are not its card count's, buffers beside the plan's terms past its reserve.
    pub fn open_placed(
        model: impl Into<Model>,
        (plan, inputs): (&Plan<'_>, &PlanInputs),
        card: usize,
        host: HostCfg,
        (ctx, rows): (usize, usize),
    ) -> Result<GpuModel<Body>, GpuError> {
        Body::open_placed_with(
            model,
            (plan, inputs),
            card,
            host,
            (ctx, rows, Residency::Off),
        )
    }

    /// [`Body::open_placed`] with the common residency machine over the card's routed stacks under
    /// `residency` (`BLOOMERY_RESIDENCY`), the machine the prompt stream's `admit` moves experts
    /// with ([`stream`](super::stream)). Its source stages each host expert into the card's
    /// blocks: a `.gguf`'s, of any type, as the file holds them, a checkpoint folder's MXFP4 rows from
    /// their code and scale planes (`Transform::Mxfp4Blocks`, the bytes the upload makes). Refused
    /// by name: a machine over a plan whose card holds every expert.
    pub fn open_placed_with(
        model: impl Into<Model>,
        (plan, inputs): (&Plan<'_>, &PlanInputs),
        card: usize,
        host: HostCfg,
        (ctx, rows, residency): (usize, usize, Residency),
    ) -> Result<GpuModel<Body>, GpuError> {
        let hp = &inputs.hp;
        let blocks = hp.layout.blocks();
        let n = blocks.len();
        let (model_file, origin) = model.into().into_origin(residency, plan)?;
        let (_, plan_ctx) = stage_run(PLACED, plan, card, n)?;
        if ctx == 0 || ctx > plan_ctx || rows == 0 {
            return Err(GpuError::shape(
                PLACED,
                format!(
                    "a context of {ctx} positions and passes of {rows} rows; the plan holds \
                     {plan_ctx} positions"
                ),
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
        let cols = page_cols(rows);
        let spec = ResidencySpec::hosted(
            residency,
            N_USED,
            cols,
            Arc::new(RoutedPair(PlanStacks::of(
                &inputs.model,
                StackFacts {
                    what: PLACED,
                    names: stack_names,
                    check: None,
                    empty: true,
                    map_layers: Some(run.len()),
                    // The dense blocks inside the run hold no expert: no pass routes them.
                    unrouted: run.clone().filter(|&b| !routed[b]).collect(),
                },
            )?)),
        );
        let reserve = inputs.prompt_reserve;
        // The joins the weights' load leaves in several weights, for the body made over them.
        let joins = Cell::new(Joins::default());
        GpuModel::load_placed_from(
            model_file,
            origin.bytes(),
            plan,
            card,
            host,
            spec,
            (&[], 0),
            |stream, _file, _layers, w| {
                joins.set(join_parts(stream, w, hp)?);
                Ok(())
            },
            |gpu, file, w, set, glue| {
                let map = SlotMap::of_plan(plan, card, None, run.clone(), N_EXPERT)?;
                let mut n_card = vec![0; n];
                for b in run.clone().filter(|&b| routed[b]) {
                    n_card[b] = map.on_card(b)?;
                }
                let mut body = Body::load(gpu, (w, joins.take()), hp, (ctx, rows), &n_card)?;
                body.who = Identity::of_load(model::arch::mistral5::ARCH, file, gpu, ctx).ok();
                body.expert_tys = expert_tys(&inputs.model, n);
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
                        rows: PinnedStage::new(gpu.context(), rows * hp.n_embd)?,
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
                    let hybrid = hosted_hybrid_cols(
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
                            cols,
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
                    if rows > 1 {
                        // The batch sets and union slabs of a unit's rows also serve the step.
                        placed.prepare_pass_rows(gpu, rows)?;
                        body.hosted = Some(HostedPass::new(gpu.stream(), (rows, hp.moe.latent))?);
                    } else {
                        placed.prepare_step_union()?;
                    }
                    placed.start_residency(gpu)?;
                    body.placed = Some(placed);
                } else if residency != Residency::Off {
                    return Err(GpuError::shape(
                        PLACED,
                        "a residency machine over a plan whose card holds every expert: the \
                         machine moves host experts, and the plan hosts none",
                    ));
                }
                refuse_reserve_past(
                    PLACED,
                    "step buffers",
                    reserve,
                    beside_bytes(&body, body.placed.as_ref()),
                    "the block program's and the mixers' rows, the embedding rows, the placed \
                     side, the boundary and the hosted pass",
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

    /// The card bytes the load made beside the plan's terms, which the plan's reserve holds
    /// (`model::arch::mistral5::place::placed_reserve`).
    #[must_use]
    pub fn beside_bytes(&self) -> u64 {
        beside_bytes(self, self.placed.as_ref())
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

    /// Keep every residency boundary's report from now on, at most `passes` between two takes
    /// ([`Body::take_residency_passes`]); nothing on a whole-card load.
    pub fn log_residency(&mut self, passes: usize) {
        if let Some(p) = self.placed.as_mut() {
            p.shell.log_residency(passes);
        }
    }

    /// The residency boundaries' reports since the last take, in order; empty on a load without a
    /// machine.
    pub fn take_residency_passes(&mut self) -> Vec<(PassKind, PassReport)> {
        self.placed
            .as_mut()
            .map(|p| p.shell.take_residency_passes())
            .unwrap_or_default()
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
    /// Whether the taps are armed forced. Only the step walk reads the forced rows: a prompt pass
    /// ([`walk_pass`]) takes the router's routes.
    pub(crate) fn is_forced(&self) -> bool {
        self.forced
    }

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

/// The captured pass of `m` consecutive positions of a placed load, the decode step at one and a
/// draft's verify past it: the walk [`step_walk`] through the host tier's step port, then the
/// readout and the head over every row. Refused by name past one row: armed taps (they hold one
/// row), a load opened with no pass (its boundary and places hold one).
pub(super) fn step(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    placed: &mut PlacedHost,
    (head, m): (&mut Head, usize),
) -> Result<(), GpuError> {
    if m > 1 && body.taps.is_some() {
        return Err(GpuError::shape(
            PLACED,
            format!("a step of {m} rows with taps armed: they hold one row"),
        ));
    }
    let mut hosted = body.hosted.take();
    let walked = step_with(gpu, w, body, placed, (head, m), hosted.as_mut());
    body.hosted = hosted;
    walked
}

/// [`step`] with the hosted pass's buffers out of `body`: past one row the slots' places go there.
fn step_with(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    placed: &mut PlacedHost,
    (head, m): (&mut Head, usize),
    hosted: Option<&mut HostedPass>,
) -> Result<(), GpuError> {
    let rows_sel = match (m, hosted) {
        (1, _) => None,
        (_, Some(h)) => Some(&mut h.sel),
        (_, None) => {
            return Err(GpuError::State {
                what: PLACED,
                missing: "the pass's places (a load opened with passes of more than one row)",
            });
        }
    };
    if body.embed.is_none() {
        return Err(GpuError::shape(
            PLACED,
            "a placed step whose embedding is on the card: the plan keeps it on the host",
        ));
    }
    body.prog.begin(gpu, m)?;
    {
        let PlacedHost { shell, side, .. } = placed;
        let mut leg = StepLeg::new(gpu.stream(), &mut shell.hybrid);
        let n = body.walk.len();
        let mut walk = StepWalk {
            gpu,
            w,
            body: &mut *body,
            side,
            rows_sel,
            m,
            pending: None,
        };
        sched::walk(step_walk(m), n, &mut leg, &mut walk)?;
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
            rows: m,
            dev_pitch: d * 4,
            host_pitch: d * 4,
        },
    )?;
    head.enqueue(gpu, w)
}

/// The walk of a captured pass over the blocks.
struct StepWalk<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    body: &'a mut Body,
    side: &'a mut PlacedSide,
    /// The places of the pass's slots past one row (the side's own hold one row).
    rows_sel: Option<&'a mut DeviceBuffer<u32>>,
    m: usize,
    /// The sublayer whose write the next boundary carries, and where its update stands (the
    /// taps' order, as `Body::enqueue_pass` probes).
    pending: Option<(usize, Update)>,
}

/// Block `b`'s routed inputs of the pass's `m` rows to the host tier: the latent rows into the
/// boundary, a handoff a row into that row's column of the image, then one go. Past one row the
/// slots' places go to `sel`, `[m][N_USED]`; the one row's go to the side's own.
fn hand_off(
    gpu: &Gpu,
    prog: &Program,
    side: &mut PlacedSide,
    hy: &mut Hybrid<HostRun>,
    (b, m, sel): (usize, usize, Option<&mut DeviceBuffer<u32>>),
) -> Result<(), GpuError> {
    let latent = prog.latent();
    dtod_2d(
        gpu.stream(),
        (prog.latent_rows(), 0),
        (hy.boundary_mut().normed_mut(), 0),
        Pitched {
            width: latent * 4,
            rows: m,
            dev_pitch: latent * 4,
            host_pitch: latent * 4,
        },
    )?;
    let sel = match sel {
        None if m == 1 => return side.go(gpu, prog.route(), hy, b),
        Some(sel) if sel.len() >= m * N_USED => sel,
        _ => {
            return Err(GpuError::shape(
                PLACED,
                format!("block {b}: a hand-off of {m} rows without their places"),
            ));
        }
    };
    let page = hy.boundary().layout();
    let (base, cols) = (page.handoff(), page.cols());
    if m > cols || base.n_used != N_USED || base.hidden != latent {
        return Err(GpuError::shape(
            PLACED,
            format!(
                "block {b}: a hand-off of {m} rows of {N_USED} slots and {latent} values on a page \
                 of {cols} columns of {} and {}",
                base.n_used, base.hidden
            ),
        ));
    }
    let fault = gpu.layer_sink(b)?;
    let word = size_of::<u32>();
    let (ids, weights) = prog.route();
    let HandoffTarget { x, seq, image, .. } = hy.boundary_mut().handoff_target_of(0)?;
    for r in 0..m {
        let ids_r = Window::<u32>::of(ids, r * N_USED * word, N_USED)?;
        let weights_r = Window::<f32>::of(weights, r * N_USED * word, N_USED)?;
        let x_r = Window::<f32>::of(x, r * latent * word, latent)?;
        let mut sel_r = WindowMut::<u32>::of_mut(sel, r * N_USED * word, N_USED)?;
        let target = HandoffTarget {
            x: &x_r,
            seq,
            image: &mut *image,
            layout: HandoffLayout {
                seq: base.seq,
                ids: base.ids + r * N_USED,
                weights: base.weights + r * N_USED,
                x: base.x + r * latent,
                n_used: base.n_used,
                hidden: base.hidden,
            },
        };
        side.with_handoff(b, (&ids_r, &weights_r), |k, h, _| {
            k.enqueue_handoff(gpu.stream(), h, target, fault, &mut sel_r)
        })?;
    }
    hy.boundary().enqueue_go_of(gpu.stream(), b, 0)
}

/// The places of a pass's slots in the card's stacks: the rows' own past one row, the side's.
fn places<'s>(
    side: &'s PlacedSide,
    rows: &'s Option<&mut DeviceBuffer<u32>>,
) -> &'s DeviceBuffer<u32> {
    match rows {
        Some(sel) => sel,
        None => side.sel(),
    }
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

    /// Whether block `b` runs its mixer beside its routed branch ([`StepWalk::split`]): an `E`
    /// block of a step with no taps armed, whose copies are ordered on the card's stream alone.
    fn splits(&self, b: usize) -> bool {
        self.body.walk[b].moe && self.body.taps.is_none()
    }

    /// `E` block `b` up to its join, on two streams: after the boundary, the router, the latent
    /// down-projection, the hand-off to the host tier, the card's experts and the wait for the
    /// host's sum on the card's stream; the mixer, its boundary and the shared expert on the
    /// branch, joined at the end. The two share no row ([`Program::enqueue_mixer_on`]). The wait
    /// stands before the join because it takes a host word back over the link, 4 us of the step's
    /// clock after the branch and none beside it.
    fn split(&mut self, leg: &mut StepLeg<'_, HostRun>, b: usize) -> Result<(), GpuError> {
        let (gpu, w, hosted) = (self.gpu, self.w, self.side.hosted(b));
        let Body {
            prog,
            mixers,
            emb,
            branch,
            ..
        } = &mut *self.body;
        prog.enqueue_boundary(gpu, b, (b == 0).then_some(&*emb))?;
        let fork = branch.fork()?;
        prog.enqueue_route(gpu, w, b)?;
        if hosted {
            let sel = self.rows_sel.as_deref_mut();
            hand_off(gpu, prog, self.side, leg.hybrid(), (b, self.m, sel))?;
            prog.enqueue_card_experts_at(gpu, w, b, places(self.side, &self.rows_sel))?;
            leg.hybrid()
                .boundary()
                .enqueue_back_of(gpu.stream(), 0, b)?;
        } else {
            prog.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
        }
        let side = (gpu, fork.stream());
        prog.enqueue_mixer_on(side, b, &mut MixerCall { mixers, w })?;
        prog.enqueue_back_on(side, w, b)?;
        fork.join()?;
        self.tap_block_end(b)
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
        if self.splits(b) {
            self.split(leg, b)?;
            return if self.side.hosted(b) {
                Ok(())
            } else {
                self.body.prog.enqueue_join(gpu, w, b, None, N_EXPERT)
            };
        }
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
        let sel = self.rows_sel.as_deref_mut();
        hand_off(
            gpu,
            &self.body.prog,
            self.side,
            leg.hybrid(),
            (b, self.m, sel),
        )
    }

    /// The card's slots at their places, then the mixer, under the host's work.
    fn shadow(&mut self, _leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        if !self.side.hosted(b) || self.splits(b) {
            return Ok(());
        }
        self.body.prog.enqueue_card_experts_at(
            self.gpu,
            self.w,
            b,
            places(self.side, &self.rows_sel),
        )?;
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
        let hy: &mut Hybrid<HostRun> = leg.hybrid();
        if !self.splits(b) {
            self.body.prog.enqueue_back(gpu, w, b)?;
            self.tap_block_end(b)?;
            hy.boundary().enqueue_back_of(gpu.stream(), 0, b)?;
        }
        let hsum = hy.boundary().hsum_of(0)?;
        self.body
            .prog
            .enqueue_join_hosted(gpu, w, b, (places(self.side, &self.rows_sel), hsum))?;
        hy.row_enqueued(b, 0)
    }
}

/// One unit of a prompt pass of a placed load over every block, its `m` rows at positions `at ..`
/// (the words staged and the embedding rows uploaded, [`Body::stage_pass`]), through `placed`'s
/// batch port, then the readout and, given `head`, the head on the unit's last row. Under host
/// streaming the walk's end returns the last returned block and refuses by name a pick still held
/// or a join still waiting ([`PromptStream::end_walk`]). The hosted pass's buffers leave `body`
/// for the walk and return whatever it returned. Refused by name: a load opened with no pass (one
/// row), a hosted pass's buffers missing.
///
/// [`PromptStream::end_walk`]: bloomery_gpu::host::prompt_stream::PromptStream::end_walk
pub(super) fn walk_pass(
    (gpu, w): (&Gpu, &Weights),
    body: &mut Body,
    placed: &mut PlacedHost,
    (m, at, head): (usize, u32, Option<&mut Head>),
) -> Result<(), GpuError> {
    let rows = body.cap();
    if rows == 1 {
        return Err(GpuError::State {
            what: PASS,
            missing: "a load opened with passes of more than one row",
        });
    }
    if body.embed.is_none() {
        return Err(GpuError::shape(
            PASS,
            "a placed pass whose embedding is on the card: the plan keeps it on the host, whose \
             rows the staged pass uploads",
        ));
    }
    let mut hosted = body.hosted.take().ok_or(GpuError::State {
        what: PASS,
        missing: "the hosted pass's buffers (a load opened with passes over a plan that hosts \
                  experts)",
    })?;
    let mut timing = body.timing.take();
    let walked = (|| {
        body.prog.begin(gpu, m)?;
        let PlacedHost { shell, side, .. } = placed;
        let mut leg = BatchLeg::new(gpu.stream(), &mut shell.hybrid, &mut hosted.hsum, rows);
        leg.set_timer(timing.as_mut());
        leg.begin_walk(1)?;
        let n = body.walk.len();
        let mut prog = PassWalk {
            gpu,
            w,
            body: &mut *body,
            side,
            sel: &mut hosted.sel,
            m,
            walk_end: at as usize + m,
        };
        sched::walk(
            Overlap {
                units: 1,
                cols: m,
                port: PortKind::Batch,
            },
            n,
            &mut leg,
            &mut prog,
        )?;
        leg.end_walk()?;
        prog.body.xs.stream.end_walk(leg.hybrid(), gpu.stream())?;
        prog.body.xs.stream.walk_done();
        body.prog.enqueue_readout(gpu)?;
        if let Some(head) = head {
            let d = body.dim;
            dtod_2d(
                gpu.stream(),
                (body.prog.taps().readout, (m - 1) * d * 4),
                (head.input_mut(), 0),
                Pitched {
                    width: d * 4,
                    rows: 1,
                    dev_pitch: d * 4,
                    host_pitch: d * 4,
                },
            )?;
            head.enqueue(gpu, w)?;
        }
        Ok(())
    })();
    body.hosted = Some(hosted);
    body.timing = timing;
    walked
}

impl Body {
    /// Arm (`on`) or drop the prompt pass's timing ([`PromptTiming`]: each hosted block's card
    /// parts by event marks and the host's serve times, a row a block of a unit), read by
    /// [`Body::take_prompt_stats`]. Armed, the hosted blocks' parts record events. Refused by name
    /// on a load with no hosted pass.
    pub fn set_prompt_stats(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        if on && self.hosted.is_none() {
            return Err(GpuError::State {
                what: PASS,
                missing: "a placed load with a hosted pass to time",
            });
        }
        self.timing = if on {
            Some(PromptTiming::new(gpu.context(), self.walk.len(), 1)?)
        } else {
            None
        };
        Ok(())
    }

    /// The timed passes' records since the last read, `None` unarmed or with none run.
    pub fn take_prompt_stats(&mut self) -> Option<PromptStats> {
        self.timing.as_mut().and_then(PromptTiming::take)
    }
}

/// A prompt unit's walk `(1, m, Batch)`: its `m` rows through every block, a hosted block's three
/// parts around the host tier's batch port.
struct PassWalk<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    body: &'a mut Body,
    side: &'a PlacedSide,
    /// The places of the unit's routed slots ([`PlacedSide::places_rows`]).
    sel: &'a mut DeviceBuffer<u32>,
    m: usize,
    /// The walk's last position: the unit's first plus its rows.
    walk_end: usize,
}

/// Whether the stream's pick covers block `b`: a hosted block whose card holds experts.
fn pick_covers(side: &PlacedSide, b: usize) -> bool {
    side.hosted(b) && side.n_card(b) > 0
}

impl PassWalk<'_> {
    /// Block `b`'s mixer over the unit's rows.
    fn mixer(&mut self, b: usize) -> Result<(), GpuError> {
        let Body { prog, mixers, .. } = &mut *self.body;
        prog.enqueue_mixer(self.gpu, b, &mut MixerCall { mixers, w: self.w })
    }
}

impl<'a> LayerProgram for PassWalk<'a> {
    type Port = BatchLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.side.hosted(at.layer)
    }

    /// A block with no host share whole over the unit's rows; a hosted one up to the download of
    /// its latent rows, ids and weights.
    fn front(&mut self, port: &mut BatchLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let (b, gpu, w) = (at.layer, self.gpu, self.w);
        let hosted = self.side.hosted(b);
        let enq = if hosted { port.part_start() } else { None };
        if hosted {
            port.mark(at, Mark::Front as usize)?;
        }
        {
            let Body { prog, emb, .. } = &mut *self.body;
            prog.enqueue_front(gpu, w, b, (b == 0).then_some(&*emb))?;
        }
        let wk = self.body.walk[b];
        if !hosted {
            if wk.moe {
                self.body.prog.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
            }
            self.mixer(b)?;
            if wk.ffn {
                self.body.prog.enqueue_back(gpu, w, b)?;
                if wk.moe {
                    self.body.prog.enqueue_join(gpu, w, b, None, N_EXPERT)?;
                }
            }
            return Ok(());
        }
        port.mark(at, Mark::FrontEnd as usize)?;
        let prog = &self.body.prog;
        let (ids, weights) = prog.route();
        self.side
            .download_rows(port, at, (prog.latent_rows(), weights, ids), &[])?;
        port.mark(at, Mark::Down as usize)?;
        port.part_end(at, enq);
        Ok(())
    }

    /// Under host streaming the block's pick ([`PromptStream::unit_pick`]), which moves host
    /// experts into the card's stacks; the places of the unit's slots over the map the pick left,
    /// the card's slots at them behind every landing batch's event, the unit's read of the block
    /// ([`PromptStream::unit_read`]), then the mixer, under the host's union. The pick sits before
    /// the places because the places name the slots it moved. Refused by name: a ring the stream
    /// gave the block, which the body never starts.
    ///
    /// [`PromptStream::unit_pick`]: bloomery_gpu::host::prompt_stream::PromptStream::unit_pick
    /// [`PromptStream::unit_read`]: bloomery_gpu::host::prompt_stream::PromptStream::unit_read
    fn shadow(&mut self, port: &mut BatchLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        if !self.side.hosted(b) {
            return Ok(());
        }
        let enq = port.part_start();
        port.mark(at, Mark::ShadowStart as usize)?;
        let side = self.side;
        let covers = |k: usize| pick_covers(side, k);
        let (ring, land) =
            self.body
                .xs
                .stream
                .unit_pick(port, at, (self.m, 1), self.walk_end, covers)?;
        if ring.is_some() {
            return Err(GpuError::shape(
                PASS,
                format!("block {b}: the stream gave a ring to a body that starts none"),
            ));
        }
        let (ids, _) = self.body.prog.route();
        self.side
            .places_rows(self.gpu, b, (ids, self.m), self.sel)?;
        // The pick's admits copy into the slots the map now names: the card's slots read them
        // behind every landing batch's event.
        for event in land.iter().filter_map(|l| l.event.as_deref()) {
            self.gpu.stream().wait(event)?;
        }
        self.body
            .prog
            .enqueue_card_experts_at(self.gpu, self.w, b, &*self.sel)?;
        self.body
            .xs
            .stream
            .unit_read(port, (at, 1), (land, None), covers)?;
        self.mixer(b)?;
        port.mark(at, Mark::Shadow as usize)?;
        port.part_end(at, enq);
        Ok(())
    }

    /// The mixer's write and the shared expert, then the card's slots and the host's sums the
    /// serve uploaded joined, normed and projected up.
    fn back(&mut self, port: &mut BatchLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let b = at.layer;
        if !self.side.hosted(b) {
            return Ok(());
        }
        let (gpu, w) = (self.gpu, self.w);
        let enq = port.part_start();
        self.body.prog.enqueue_back(gpu, w, b)?;
        self.body
            .prog
            .enqueue_join_hosted(gpu, w, b, (&*self.sel, port.hsum()))?;
        port.mark(at, Mark::Back as usize)?;
        port.part_end(at, enq);
        // A returning call's last walk owes the block's return once its host service ran
        // ([`PromptStream::unit_back`]).
        let covers = pick_covers(self.side, b);
        self.body
            .xs
            .stream
            .unit_back((at, 1), self.walk_end, covers);
        Ok(())
    }
}
