//! A nemotron_h_moe load whose routed experts the card does not all hold: the plan's card
//! segment of each layer's stacks resident, the rest served by the common
//! host tier ([`crate::host`]) in relu². A layer the plan holds whole runs the
//! whole-card ops ([`super::program::Program`], the trunk's walk); a layer with a host share
//! runs this module's three parts around the tier's step port, the module doc
//! of [`super::moe`] in the host leg's order:
//!
//! - **front**: the norm and its q8_1, the router, the latent down into the
//!   boundary's activation (the host reads the latent, whose width is the
//!   boundary's), the handoff of the ids, weights and latent into the page
//!   with each slot's place in the card's stacks, and the go;
//! - **shadow**, under the host's work: the shared expert's up, then the
//!   card's slots (the latent's q8_1, up, squared ReLU, down over the places
//!   the handoff wrote, in the layer's form, [`super::moe::card_slots`]; a
//!   [`HOST`](crate::hybrid::HOST) slot's warps return before their first
//!   load), then the shared expert's down;
//! - **back**: the wait, the card's slots' weighted sum (the
//!   [`CardSlots`](crate::card_slots::CardSlots) kernel of the file's kept count: `ds41_ffn_card_acc_9`,
//!   or `_22` for Super VL; the places below the layer's card count) plus the host's sum in the latent,
//!   the latent up, then the output add (the delta and the shared expert's down, then the
//!   residual).
//!
//! The prompt runs as passes of up to [`PLACED_ROWS`] rows through the host
//! tier's batch port ([`super::prefill`]): the same three parts over a pass,
//! the host serving each hosted layer's slots of all the pass's rows as one
//! union call under the card's own slots, which read their places from the
//! slot map ([`PlacedSide::enqueue_places`]) and, past eight rows, through
//! each layer's map to the card's stacks ([`PlacedSide::map_of`]).
//!
//! The card's share of a layer and the host's sum to the whole-card layer's
//! weighted sum up to rounding: the host quantizes the latent with its own
//! kernel and sums its slots in its own order. Bolt's own parts are what its
//! architecture forces: ungated experts (one up and one down stack, relu²),
//! the latent the experts run in, and the interleaved MoE layers (the slot
//! map's rows cover every layer, only the MoE layers' hold experts).

use super::body::Layer;
use super::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeShape, Shared, card_down, card_slots, layer_out,
    one_expert,
};
use super::program::Program;
use crate::arch::hybrid::{self, Acts, Cx, rails};
use crate::card_slots::{CardAcc, CardSlotKernels, ColPlaces};
use crate::fault::FaultSink;
use crate::host::StepLeg;
use crate::host::handoff::{Handoff, HandoffKernels, TierSink};
use crate::host::run::{HostRun, HostWidths};
use crate::host::served::{ResidencyParts, TierBody};
use crate::hybrid::{Boundary, BoundaryShape, Chain, HostResidency, Hybrid, SlotMap};
use crate::routed_block::handoff_go_sunk;
use crate::tensor::DeviceTensor;
use crate::{Gpu, GpuError};
use bloomery_levers::HostCfg;
use chain::arch::nemotron_h_moe::plan::MoePlan;
use chain::hybrid::ops::HybridOps;
use chain::hybrid::plan::LayerPlan;
use chain::hybrid::walk;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::nemotron_h_moe::host::routed_layers;
use model::arch::nemotron_h_moe::hparams::Hparams;
use model::moe::UNION_MAX_COLS;
use model::placement::Plan;
use runtime::sched::{self, At, LayerProgram, Overlap, PortKind};
use std::sync::Arc;

const WHAT: &str = "nemotron_h_moe placed load";

/// The most rows a placed prompt pass takes: the host union's most columns,
/// so each host expert is read once a pass.
pub(super) const PLACED_ROWS: usize = UNION_MAX_COLS;

/// The slot map the plan makes over every layer of the chain, one row of
/// `stride` places a layer (the widest layer's expert count; a narrower
/// layer's row ends in places no id reaches). A plan of other than one card
/// holding every layer, or with an expert tier, is refused by name.
pub(super) fn plan_map(plan: &Plan<'_>, hp: &Hparams) -> Result<(SlotMap, usize), GpuError> {
    let n = hp.n_trunk;
    let spec = plan
        .machine
        .cards
        .first()
        .ok_or(GpuError::shape(WHAT, "a plan of no card"))?;
    let n_tiers = plan.machine.expert_tiers().count();
    if plan.machine.cards.len() != 1 || n_tiers != 0 || spec.layers != (0..n) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "a plan of {} cards and {n_tiers} expert tiers, card 0 running layers {:?}; the \
                 body runs every layer (0..{n}) on one card with no expert tier",
                plan.machine.cards.len(),
                spec.layers
            ),
        ));
    }
    let stride = hp
        .experts
        .iter()
        .flatten()
        .map(|x| x.n_expert)
        .max()
        .ok_or(GpuError::shape(WHAT, "a file with no routed layer"))?;
    Ok((SlotMap::of_plan(plan, 0, None, 0..n, stride)?, stride))
}

/// The card's side of a placed load: which layers the host serves a share
/// of, the slot map's card copy, the handoff and sum launches and the
/// buffers of one layer's host leg.
pub(super) struct PlacedSide {
    hosted: Vec<bool>,
    /// Each hosted layer's expert to place in the card's stacks, a layer's own
    /// `n_expert` words: the map the prompt pass's GEMM route is built from
    /// (`None` where the layer is not hosted or holds no expert).
    maps: Vec<Option<DeviceBuffer<u32>>>,
    slots: DeviceTensor<u32>,
    /// The places of a row of the card copy: the widest layer's expert count.
    stride: usize,
    handoff: HandoffKernels,
    /// The any-count tier sink of a kept count no handoff entry is built for (Super VL's 22);
    /// `None` for a count with its own entry.
    sink: Option<TierSink>,
    acc_k: CardSlotKernels,
    /// The routed slots' places in the card's stacks, or `HOST`.
    sel: DeviceBuffer<u32>,
    /// The card slots' weighted sum, then that and the host's sum, `latent`.
    acc: DeviceBuffer<f32>,
    sum: DeviceBuffer<f32>,
}

impl PlacedSide {
    /// Whether the host serves a share of layer `l`.
    pub(super) fn hosted(&self, l: usize) -> bool {
        self.hosted[l]
    }

    /// The card's slot sums ([`CardSlotKernels`]).
    pub(super) fn acc(&self) -> &CardSlotKernels {
        &self.acc_k
    }

    /// Layer `l`'s map of the experts to their places in the card's stacks, for
    /// a layer that holds an expert on the card; refused by name for any other.
    pub(super) fn map_of(&self, l: usize) -> Result<&DeviceBuffer<u32>, GpuError> {
        self.maps
            .get(l)
            .and_then(Option::as_ref)
            .ok_or(GpuError::state(
                WHAT,
                "a map of the card's experts for a hosted layer that holds some",
            ))
    }

    /// Layer `l`'s places for the `m` routed rows `ids` (`TOP_K` slots a
    /// row, `n_expert` experts in the layer) into `sel`: each slot's place in
    /// the card's stacks, or [`HOST`](crate::hybrid::HOST) for the host's.
    pub(super) fn enqueue_places(
        &self,
        stream: &CudaStream,
        (l, n_expert, used): (usize, usize, usize),
        (ids, sel, m): (&DeviceBuffer<u32>, &mut DeviceBuffer<u32>, usize),
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.acc_k.enqueue_places_cols(
            stream,
            &ColPlaces {
                ids,
                ids_pitch: used,
                used,
                sel_pitch: used,
                m,
                map: self.slots.buf(),
                row_off: l * self.stride,
                n_expert,
            },
            fault,
            sel,
        )
    }
}

/// The placed side of a load: the host tier over the layers with a host
/// share, and what the walk reads beside it.
pub struct Placed {
    pub(super) hybrid: Hybrid<HostRun>,
    pub(super) side: PlacedSide,
}

impl Placed {
    /// The placed side over `layers` (the chain as loaded) of a plan whose
    /// slot map is `map` at `stride` places a row: the host run over the
    /// layers whose card count is under their experts, the boundary at the
    /// latent's width, the tier watching the fault word and holding the host
    /// set `set`, its batch port and union slabs for prompt passes of up to
    /// `rows` rows. Refused by name: a layer whose card count the map and the
    /// layer disagree on. Load-time only.
    pub(super) fn new(
        gpu: &Gpu,
        hp: &Hparams,
        layers: &[Layer],
        (map, stride): (SlotMap, usize),
        (open, rows): (PlacedOpen<'_>, usize),
    ) -> Result<Placed, GpuError> {
        let n = layers.len();
        let mut hosted = vec![false; n];
        for (l, layer) in layers.iter().enumerate() {
            let Layer::Moe(m) = layer else { continue };
            let on_card = map.on_card(l)?;
            if on_card != m.n_card {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {l}: the slot map puts {on_card} experts on the card, the layer \
                         loaded {}",
                        m.n_card
                    ),
                ));
            }
            let experts = hp.experts[l]
                .ok_or(GpuError::state(WHAT, "experts read for a MoE layer"))?
                .n_expert;
            hosted[l] = on_card < experts;
        }
        let set: Vec<usize> = (0..n).filter(|&l| hosted[l]).collect();
        let stream = gpu.stream();
        let stage = map.stage_view();
        let slots = DeviceTensor::upload(stream, &stage, n, stride)?;
        // A hosted layer that holds an expert on the card: its row of the
        // card copy, the layer's own `n_expert` places.
        let maps = layers
            .iter()
            .enumerate()
            .map(|(l, layer)| match layer {
                Layer::Moe(m) if hosted[l] && m.n_card > 0 => {
                    let n_expert = hp.experts[l].map_or(0, |x| x.n_expert);
                    let row = stage
                        .get(l * stride..l * stride + n_expert)
                        .ok_or(GpuError::state(WHAT, "a row of the slot map per layer"))?;
                    Ok(Some(DeviceBuffer::from_host(stream, row)?))
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let width = hp.experts_width() as usize;
        let top_k = hp.top_k_max();
        let boundary = Boundary::new(
            gpu.context(),
            stream,
            BoundaryShape {
                hidden: width,
                n_used: top_k,
            },
        )?;
        let mut experts = crate::model::host_run(
            gpu.context(),
            open.plan,
            &open.file,
            set.iter().copied(),
            open.host.r8,
            open.set.arena(),
            HostWidths {
                embd: width,
                ff: hp.experts.iter().flatten().map(|x| x.ff).max().unwrap_or(0),
                n_used: top_k,
            },
            |src| routed_layers(src, hp, &set),
        )?;
        experts.prepare_union(rows)?;
        let mut hybrid = Hybrid::new(boundary, map, experts, n)?;
        hybrid.watch_fault(gpu.fault_word())?;
        hybrid.keep_residency(open.set);
        hybrid.prepare_batch(gpu.context(), rows)?;
        let z = |len: usize| DeviceBuffer::zeroed(stream, len.max(1));
        Ok(Placed {
            hybrid,
            side: PlacedSide {
                hosted,
                maps,
                slots,
                stride,
                handoff: HandoffKernels::load(gpu.context())?,
                sink: TierSink::unless_built(stream, top_k, width)?,
                acc_k: CardSlotKernels::load(gpu.context())?,
                sel: DeviceBuffer::zeroed(stream, top_k)?,
                acc: z(width)?,
                sum: z(width)?,
            },
        })
    }

    /// Device bytes the placed side holds: the slot map's card copy and the
    /// layers' maps of it, the places, the sums and the handoff's sink, and the boundary.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        let s = &self.side;
        s.slots.buf().num_bytes()
            + s.maps
                .iter()
                .flatten()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + s.sel.num_bytes()
            + s.sink.as_ref().map_or(0, TierSink::bytes)
            + s.acc.num_bytes()
            + s.sum.num_bytes()
            + self.hybrid.boundary().device_bytes()
    }

    /// The host tier's settling ([`crate::host::HostTier::settle`]).
    pub(super) fn reset(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.hybrid.settle(stream)
    }
}

/// What [`Placed::new`] builds a load's placed side from.
pub(super) struct PlacedOpen<'a> {
    /// The plan the load's weights were uploaded by.
    pub(super) plan: &'a Plan<'a>,
    /// The file, shared with the host tier.
    pub(super) file: Arc<Split>,
    pub(super) host: HostCfg,
    /// The plan's host set as the load left it.
    pub(super) set: HostResidency,
}

impl TierBody for Placed {
    type Experts = HostRun;

    fn hybrid(&self) -> &Hybrid<HostRun> {
        &self.hybrid
    }

    fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        &mut self.hybrid
    }

    /// The load runs no residency machine: the plan's slot map stays.
    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        None
    }

    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        self.hybrid.serve_captured_of(chain)
    }
}

/// Layer `l`'s front on a hosted layer: the module doc's first part.
fn front(
    cx: &Cx<'_>,
    (k, sh): (&MoeKernels, MoeShape),
    side: &mut PlacedSide,
    (l, m): (usize, &mut MoeLayer),
    (t, acts): (&mut hybrid::Scratch, &mut Acts),
    (src, leg): (&DeviceBuffer<f32>, &mut StepLeg<'_, HostRun>),
) -> Result<(), GpuError> {
    let (gpu, what) = (cx.gpu, cx.what);
    let stream = gpu.stream();
    let fault = gpu.layer_sink(l)?;
    // The normed row the router and the host's experts read. A K-quant site
    // reads the row as the q8_1 form the fused launch writes beside it; a
    // file whose shared expert is a dense site has no such form, and the
    // plain norm writes the row alone.
    match &m.shared {
        Shared::Sel { .. } => {
            gpu.fused().enqueue_norm_quant(
                stream,
                src,
                cx.f32(&m.norm)?,
                cx.sh.eps,
                acts.q8_1_at(what, cx.sh.hidden, 1)?,
                &mut t.buf.xn,
                fault,
            )?;
        }
        Shared::Site { .. } => {
            hybrid::norm(cx, &m.norm, src, &mut t.buf.xn)?;
        }
    }
    k.routers.enqueue(
        stream,
        cx.w.f32_tensor(what, &m.router)?,
        &t.buf.xn,
        cx.f32(&m.bias)?,
        sh.scale,
        &mut m.route,
        fault,
    )?;
    let hy = leg.hybrid();
    // The row the host's experts read: the latent the file's down projection
    // makes, or the normed row itself where the file has no latent.
    match &m.latent_down {
        Some(site) => site.project(
            &cx.gqa(),
            acts,
            l,
            &t.buf.xn,
            hy.boundary_mut().normed_mut(),
        )?,
        None => {
            let width = sh.width;
            crate::tensor::dtod_2d(
                stream,
                (&t.buf.xn, 0),
                (hy.boundary_mut().normed_mut(), 0),
                crate::tensor::Pitched {
                    width: width * size_of::<f32>(),
                    rows: 1,
                    dev_pitch: width * size_of::<f32>(),
                    host_pitch: width * size_of::<f32>(),
                },
            )?;
        }
    }
    let h = Handoff {
        ids: m.route.ids(),
        weights: m.route.weights(),
        map: side.slots.buf(),
        row_off: l * side.stride,
        n_expert: m.route.n_expert(),
    };
    handoff_go_sunk(
        gpu,
        &side.handoff,
        &h,
        hy,
        (l, 0),
        &mut side.sel,
        side.sink.as_mut(),
    )
}

/// Layer `l`'s shadow on a hosted layer: the module doc's second part.
fn shadow(
    cx: &Cx<'_>,
    (k, sh): (&MoeKernels, MoeShape),
    side: &PlacedSide,
    (l, m): (usize, &MoeLayer),
    (t, s, acts): (&mut hybrid::Scratch, &mut MoeScratch, &mut Acts),
    leg: &mut StepLeg<'_, HostRun>,
) -> Result<(), GpuError> {
    let (gpu, what) = (cx.gpu, cx.what);
    let stream = gpu.stream();
    {
        // The shared expert's up reads the norm's (hidden, 1) q8_1 form
        // before the experts' quantize may overwrite it (`moe`'s module doc);
        // the Q8_0 site reads the normed row itself.
        match &m.shared {
            Shared::Sel { up, .. } => {
                let act = acts.q8_1_at(what, cx.sh.hidden, 1)?;
                one_expert(
                    cx,
                    k,
                    stream,
                    l,
                    up,
                    sh.shared_ff,
                    act,
                    &s.zero_id,
                    &mut s.sh_up,
                )?;
            }
            Shared::Site { up, .. } => {
                up.project(&cx.gqa(), acts, l, &t.buf.xn, &mut s.sh_up)?;
            }
        }
    }
    if m.n_card > 0 {
        let input = leg.hybrid().boundary().normed();
        card_slots(
            cx,
            (k, sh),
            (l, m),
            (input, &side.sel),
            (s.slots(), acts),
            super::moe::CardInput::Quantize,
        )?;
    }
    match &m.shared {
        Shared::Sel { down, .. } => {
            let act = acts.q8_1_at(what, sh.shared_ff, 1)?;
            gpu.enqueue_quantize_q8_1_layer_relu_sqr(&s.sh_up, act, l)?;
            one_expert(
                cx,
                k,
                stream,
                l,
                down,
                cx.sh.hidden,
                act,
                &s.zero_id,
                &mut s.sh,
            )
        }
        Shared::Site { down, .. } => {
            gpu.elem()
                .enqueue_relu_sqr(stream, &s.sh_up, sh.shared_ff, &mut s.sh_relu)?;
            down.project(&cx.gqa(), acts, l, &s.sh_relu, &mut s.sh)
        }
    }
}

/// Layer `l`'s back on a hosted layer: the module doc's third part.
fn back(
    cx: &Cx<'_>,
    sh: MoeShape,
    side: &mut PlacedSide,
    (l, m): (usize, &MoeLayer),
    (t, s, acts): (&mut hybrid::Scratch, &mut MoeScratch, &mut Acts),
    (src, dst): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    leg: &mut StepLeg<'_, HostRun>,
) -> Result<(), GpuError> {
    let gpu = cx.gpu;
    let stream = gpu.stream();
    let hy = leg.hybrid();
    hy.boundary().enqueue_back_of(stream, 0, l)?;
    {
        let width = sh.width;
        let hsum = hy.boundary().hsum_of(0)?;
        let merged: &DeviceBuffer<f32> = if m.n_card > 0 {
            side.acc_k.enqueue_card_acc(
                stream,
                &CardAcc {
                    down: card_down(m, s)?,
                    w: m.route.weights(),
                    sel: &side.sel,
                    n: width,
                    m: 1,
                    n_card: m.n_card,
                    n_used: sh.top_k,
                    w_pitch: sh.top_k,
                    fault: gpu.layer_sink(l)?,
                },
                &mut side.acc,
            )?;
            gpu.elem()
                .enqueue_add(stream, &side.acc, hsum, width, &mut side.sum)?;
            &side.sum
        } else {
            hsum
        };
        // The layer's delta: the latent up's projection, or the experts' sum
        // itself where the file has no latent.
        let delta: &DeviceBuffer<f32> = match &m.latent_up {
            Some(site) => {
                site.project(&cx.gqa(), acts, l, merged, &mut t.buf.delta)?;
                &t.buf.delta
            }
            None => merged,
        };
        layer_out(cx, (delta, &s.sh), src, dst)?;
    }
    hy.row_enqueued(l, 0)
}

/// The captured decode step's walk `(1, 1, Step)` through the host tier's step port: each layer's
/// front, shadow and back. A layer without a host share runs the trunk's walk
/// (`chain::hybrid::walk::layer`) over [`Program`]'s ops in its front, the unit's embedding ahead
/// of layer 0; a hosted MoE layer runs this module's three parts around the leg instead.
pub(super) struct StepWalk<'a> {
    /// The step's ops, the trunk's walk runs per layer ([`chain::hybrid::walk::layer`]).
    pub(super) ops: &'a mut Program<'a>,
    pub(super) plans: &'a [LayerPlan<MoePlan>],
    pub(super) side: &'a mut PlacedSide,
}

impl<'a> StepWalk<'a> {
    /// Walk every layer through `leg`.
    pub(super) fn walk(mut self, leg: &mut StepLeg<'a, HostRun>) -> Result<(), GpuError> {
        let o = Overlap {
            units: 1,
            cols: 1,
            port: PortKind::Step,
        };
        let n = self.ops.layers.len();
        sched::walk(o, n, leg, &mut self)
    }
}

impl<'a> LayerProgram for StepWalk<'a> {
    type Port = StepLeg<'a, HostRun>;

    fn host_leg(&self, at: At) -> bool {
        self.side.hosted[at.layer]
    }

    /// A layer with no host share whole, the unit's front once ahead of layer 0; a hosted one up
    /// to its go.
    fn front(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if l == 0 {
            self.ops.embed(1)?;
        }
        if !self.side.hosted[l] {
            let (step, plan) = walk::at(self.plans, l, 1)?;
            return walk::layer(&mut *self.ops, step, plan);
        }
        let Layer::Moe(m) = &mut self.ops.layers[l] else {
            return Err(GpuError::state(WHAT, "a hosted layer is a MoE layer"));
        };
        let (src, _) = rails(
            self.ops.t.in_head,
            &mut *self.ops.t.head,
            &mut *self.ops.t.r,
        );
        front(
            &self.ops.t.cx,
            (self.ops.mk, self.ops.moe),
            self.side,
            (l, m),
            (&mut *self.ops.t.s, &mut *self.ops.t.acts),
            (src, leg),
        )
    }

    fn shadow(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.side.hosted[l] {
            return Ok(());
        }
        let Layer::Moe(m) = &self.ops.layers[l] else {
            return Err(GpuError::state(WHAT, "a hosted layer is a MoE layer"));
        };
        shadow(
            &self.ops.t.cx,
            (self.ops.mk, self.ops.moe),
            self.side,
            (l, m),
            (&mut *self.ops.t.s, &mut *self.ops.ms, &mut *self.ops.t.acts),
            leg,
        )
    }

    fn back(&mut self, leg: &mut StepLeg<'a, HostRun>, at: At) -> Result<(), GpuError> {
        let l = at.layer;
        if !self.side.hosted[l] {
            return Ok(());
        }
        let Layer::Moe(m) = &mut self.ops.layers[l] else {
            return Err(GpuError::state(WHAT, "a hosted layer is a MoE layer"));
        };
        let (src, dst) = rails(
            self.ops.t.in_head,
            &mut *self.ops.t.head,
            &mut *self.ops.t.r,
        );
        back(
            &self.ops.t.cx,
            self.ops.moe,
            self.side,
            (l, m),
            (&mut *self.ops.t.s, &mut *self.ops.ms, &mut *self.ops.t.acts),
            (src, dst),
            leg,
        )?;
        self.ops.t.flip();
        Ok(())
    }
}
