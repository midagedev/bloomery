//! The routed block around the host leg, common to every program whose
//! routed layers run a router that scores the experts (sigmoid with a
//! selection bias, or softmax; [`RouterEntry::SCORE`]), pick the top ones with
//! the weights from the kept scores normalized, hand the picks to
//! the host tier and compute the experts the slot map puts on the card in the
//! host leg's shadow. A family's file keeps what its architecture forces (the
//! shared expert, the base the card sum is added to, the layer program that
//! calls these parts) and takes the rest from here.
//!
//! A routed layer runs three parts around the host leg:
//! - the front, [`RouteBlock::front`]: `ffn_norm` RMS of the residual into the
//!   boundary's handoff region, the router, the handoff into the host-mapped
//!   image (each slot's place in the card's stacks, or the host mark, from the
//!   layer's slot-map row) and the go ([`handoff_go`]). Three kernels and the
//!   go. On a layer the expert tier card holds experts of
//!   ([`RouteBlock::front_tiered`]) the handoff also writes the tier's image
//!   and each slot's tier place, and the go is the host's and the tier's
//!   ([`handoff_go_tier`]);
//! - the shadow, [`RouteBlock::shadow`]: the card experts of the layer
//!   ([`crate::card_experts`]) over the normed row, with the base the card
//!   sum is added to; none on a layer with no card experts;
//! - the back, [`RouteBlock::back`]: the wait, then the add of the host's
//!   routed sum and the shadow's rows ([`wait_add`]).
//!
//! A prompt batch runs the front over a unit's rows ([`RouteBlock::route_rows`]:
//! the norm over the rows and the router's two launches, what that many
//! one-row fronts write) and the shadow over them
//! ([`RouteBlock::card_rows`]).
//!
//! **The resident bonus** ([`RouteBlock::set_bonus`]) is an amount added to the
//! selection value of every expert the stage card holds, on a decode's rows
//! alone ([`RowsOf`]). The values are written once a pass, before its first
//! routed layer's router, over the whole slot map ([`ResidentBonus`]).
//! - *A draft's output stays the model's own.* With the map standing still, a
//!   row's picks are a function of its hidden state, the file's bias, the bonus
//!   and the map. A verify row reads the same four as the step at its position
//!   would, so its logits are the step's, and what acceptance keeps, greedy or
//!   sampled, is what the steps alone would have written: the model under the
//!   bonus, whatever the draft proposed. Were the verify rows to pick by the
//!   file's bias, the text would come from two models by turns, and which one
//!   wrote a token would hang on the draft's length.
//! - *The map moves between passes only*, so the rows of one pass read one map
//!   whatever their count. A drafted run and a plain one make different passes
//!   and so may move experts at different positions: each is the model under the
//!   bonus and its own moves, as two plain runs from different maps are. With
//!   the residency off the two write the same ids.
//!
//! What differs between families is data: the router instance
//! ([`RouterEntry`], one per router instance), each layer's tensor
//! names and slot-map row ([`RouteLayer`]), the dims ([`RouteDims`]), and the
//! base a family adds the card sum to.

use std::sync::Arc;

use bloomery_levers::BonusPick;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};

use crate::card_experts::{CardBatch, CardExperts, Io};
use crate::card_slots::Places;
use crate::gemm::Gemm32Kernels;
use crate::host::handoff::{Handoff, HandoffKernels, TierSink};
use crate::host::leg_tier::{STAGE_TIER, TierSide};
use crate::host::run::HostRun;
use crate::host::xstream::RingLayer;
use crate::hybrid::{Boundary, Hybrid};
use crate::kquant::Act;
use crate::route_dial::{BonusRow, ResidentBonus};
use crate::weights::Weights;
use crate::{DeviceBufferRaw, DeviceTensor, FaultSink, Gpu, GpuError};

/// The name a plant's refusals carry.
const PLANT_WHAT: &str = "routed_block::RouteBufs::plant";

/// What a router launch reads besides its activations: the layer's router
/// weight and optional selection bias, the file's `expert_weights_scale`
/// and the layer's fault sink.
pub struct RouteIn<'a> {
    pub w: &'a DeviceTensor<f32>,
    pub bias: Option<&'a DeviceBuffer<f32>>,
    pub scale: f32,
    pub fault: FaultSink,
}

impl<'a> RouteIn<'a> {
    /// These inputs with `pick` the one selection bias.
    fn taking(&self, pick: &'a DeviceBuffer<f32>) -> RouteIn<'a> {
        RouteIn {
            w: self.w,
            bias: Some(pick),
            scale: self.scale,
            fault: self.fault,
        }
    }
}

/// Which rows [`RouteBlock::route_rows`] routes, which says whether the load's
/// resident bonus ([`RouteBlock::set_bonus`]) steers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsOf {
    /// A prompt's: the file's bias alone, as every family's prompt pass picks.
    Prompt,
    /// A decode step's: several sequences' rows, or a draft's to verify. Each
    /// picks as [`RouteBlock::front`] picks for it, the bonus with it.
    Decode,
}

/// Where the router leaves a unit's rows: the scores ([`RouterEntry::N_EXPERT`]
/// a row), the picks' ids and their weights ([`RouterEntry::N_USED`] a row).
pub struct RoutedRows<'a> {
    pub probs: &'a mut DeviceBuffer<f32>,
    /// The rows' logits ([`RouterEntry::N_EXPERT`] a row), for a router with
    /// [`RouterEntry::ROW_LOGITS`]: its scores are not the logits' scalar
    /// over themselves, so they need a buffer beside `probs`. `None` for a
    /// router that scores the logits in place in `probs`; a router with
    /// `ROW_LOGITS` refuses `None` by name.
    pub logits: Option<&'a mut DeviceBuffer<f32>>,
    pub ids: &'a mut DeviceBuffer<u32>,
    pub weights: &'a mut DeviceBuffer<f32>,
}

/// One instance of a router (`sigmoid_router_instance!`, the softmax
/// instance of `route_softmax`): its counts, its kernels and the launches the
/// routed block makes of them.
pub trait RouterEntry: Sized {
    /// Experts the router scores.
    const N_EXPERT: usize;
    /// Experts each token routes to.
    const N_USED: usize;
    /// Whether an absent selection bias is a native binding, not a zero buffer.
    const OPTIONAL_BIAS: bool = false;
    /// The score function this compiled binding applies to the router's logits.
    const SCORE: model::arch::models::Score = model::arch::models::Score::Sigmoid;
    /// The selected-score normalization implemented by this compiled binding.
    const NORM: model::arch::models::RouterNorm = model::arch::models::RouterNorm::SelectedSum;
    /// Whether the rows launch reads its logits from a buffer of their own,
    /// [`RoutedRows::logits`], and writes the scores to `probs`; false: the
    /// logits are scored in place in `probs`.
    const ROW_LOGITS: bool = false;
    /// Where one token's launch leaves its results.
    type Out;

    /// Load the instance's kernels into `ctx`. Load-time only.
    fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError>;
    /// The buffers of one token's results. Load-time only.
    fn new_out(stream: &CudaStream) -> Result<Self::Out, GpuError>;
    /// The picks' expert ids in `out`.
    fn out_ids(out: &Self::Out) -> &DeviceBuffer<u32>;
    /// The picks' weights in `out`.
    fn out_weights(out: &Self::Out) -> &DeviceBuffer<f32>;
    /// The picks' expert ids in `out`, for a gate's plant written over them
    /// ([`RouteBufs::plant`]).
    fn out_ids_mut(out: &mut Self::Out) -> &mut DeviceBuffer<u32>;
    /// The picks' weights in `out`, for a gate's plant written over them.
    fn out_weights_mut(out: &mut Self::Out) -> &mut DeviceBuffer<f32>;
    /// Device bytes of `out`.
    fn out_bytes(out: &Self::Out) -> usize;
    /// The router for the one token `x` into `out`.
    fn route(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        r: &RouteIn<'_>,
        out: &mut Self::Out,
    ) -> Result<(), GpuError>;
    /// The router for `t` tokens of `x` in two launches, into `rows`: what
    /// `t` calls of [`RouterEntry::route`] write.
    fn route_rows(
        &self,
        launch: (&CudaStream, &Gpu, &Gemm32Kernels),
        x: &DeviceBuffer<f32>,
        r: &RouteIn<'_>,
        t: usize,
        rows: RoutedRows<'_>,
    ) -> Result<(), GpuError>;

    /// [`RouterEntry::route`] whose experts are taken by score plus `pick` in
    /// place of `r.bias`, the picks' weights the unbiased scores' still. A
    /// router that chooses groups of experts first chooses them by `r.bias` and
    /// overrides this; for any other the two are one bias, the default.
    fn route_steered(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        r: &RouteIn<'_>,
        pick: &DeviceBuffer<f32>,
        out: &mut Self::Out,
    ) -> Result<(), GpuError> {
        self.route(stream, x, &r.taking(pick), out)
    }

    /// [`RouterEntry::route_rows`] under [`RouterEntry::route_steered`]'s rule.
    fn route_rows_steered(
        &self,
        launch: (&CudaStream, &Gpu, &Gemm32Kernels),
        x: &DeviceBuffer<f32>,
        r: &RouteIn<'_>,
        pick: &DeviceBuffer<f32>,
        t: usize,
        rows: RoutedRows<'_>,
    ) -> Result<(), GpuError> {
        self.route_rows(launch, x, &r.taking(pick), t, rows)
    }
}

/// One routed layer's tensors and place in the slot map.
pub struct RouteLayer {
    /// `ffn_norm`'s gain.
    pub norm: String,
    /// The router weight.
    pub router: String,
    /// The selection bias; `None` routes without a correction bias.
    pub bias: Option<String>,
    /// The layer's row in the slot map's card copy, as a word offset
    /// (`SlotMap::row_offset`).
    pub row_off: usize,
}

/// What the file gives the launches of the routed block.
#[derive(Clone, Copy, Debug)]
pub struct RouteDims {
    /// The model's width.
    pub embd: usize,
    pub rms_eps: f32,
    /// `expert_weights_scale`.
    pub scale: f32,
}

/// The routed block of a program: the router instance's kernels, the
/// handoff's, the layers' names and the slot map's card copy. Read-only
/// after the load but for the resident bonus's values, which a pass writes
/// before it reads them; the buffers a step writes are a [`RouteBufs`].
pub struct RouteBlock<R: RouterEntry> {
    what: &'static str,
    dims: RouteDims,
    /// Per layer of the description, `None` on a layer with no routed block.
    layers: Vec<Option<RouteLayer>>,
    slots: Arc<DeviceTensor<u32>>,
    router: R,
    handoff: HandoffKernels,
    /// The wide F32 tile GEMM the rows router's scores run on.
    g32: Gemm32Kernels,
    /// Legacy bindings' zero selection bias for a layer the file gives none.
    no_bias: Option<DeviceBuffer<f32>>,
    /// The decode rows' resident bonus ([`RouteBlock::set_bonus`]); `None` off.
    bonus: Option<ResidentBonus>,
}

/// The step's buffers of a [`RouteBlock`]: the router's results for the
/// token in flight and the places of the slots, `rows` tokens' worth.
pub struct RouteBufs<R: RouterEntry> {
    out: R::Out,
    sel: DeviceBuffer<u32>,
    /// Per layer, the routes a gate planted ([`RouteBufs::plant`]); empty unless one did.
    plant: Vec<Option<Plant>>,
}

/// One layer's planted route: one token's picks and their weights, [`RouterEntry::N_USED`] each.
struct Plant {
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
}

impl<R: RouterEntry> RouteBufs<R> {
    /// The buffers for passes of up to `rows` tokens (one for a step). Load-time
    /// only.
    pub fn new(stream: &CudaStream, rows: usize) -> Result<Self, GpuError> {
        Ok(RouteBufs {
            out: R::new_out(stream)?,
            sel: DeviceBuffer::zeroed(stream, rows * R::N_USED)?,
            plant: Vec::new(),
        })
    }

    /// Plant layer `l`'s route for the steps that follow: from the next step on, each front of
    /// layer `l` ([`RouteBlock::front_tiered_of`]) writes `ids` and `weights` over the router's
    /// own picks and weights after its launch, so the handoff, the host tier and the card's
    /// experts take them (the router's logits and scores stay its own). A gate's forced arm: the
    /// oracle's routes taken, so no exchange of picks at a near tie can part the chain. The plant
    /// stands until replaced or [`RouteBufs::unplant`]; a prompt batch's rows
    /// ([`RouteBlock::route_rows`]) do not read it. A graph capture does not carry a plant (its
    /// replays would read buffers a later plant or unplant frees, or ignore a later plant): a
    /// front refuses by name while capturing with its layer planted, and a caller plants under
    /// eager steps. Refused by name: other than [`RouterEntry::N_USED`] picks or weights, an id
    /// past [`RouterEntry::N_EXPERT`] or one twice, a weight that is not finite. A gate's call,
    /// between steps (it allocates on a layer's first plant).
    pub fn plant(
        &mut self,
        stream: &CudaStream,
        l: usize,
        (ids, weights): (&[u32], &[f32]),
    ) -> Result<(), GpuError> {
        let what = PLANT_WHAT;
        if ids.len() != R::N_USED || weights.len() != R::N_USED {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {l}: {} picks and {} weights planted, the router keeps {}",
                    ids.len(),
                    weights.len(),
                    R::N_USED
                ),
            ));
        }
        if let Some(e) = ids.iter().find(|&&e| e as usize >= R::N_EXPERT) {
            return Err(GpuError::shape(
                what,
                format!("layer {l}: expert {e} planted of {}", R::N_EXPERT),
            ));
        }
        if let Some((i, e)) = ids.iter().enumerate().find(|&(i, e)| ids[..i].contains(e)) {
            return Err(GpuError::shape(
                what,
                format!("layer {l}: expert {e} planted twice (picks {i} and another)"),
            ));
        }
        if let Some(w) = weights.iter().find(|w| !w.is_finite()) {
            return Err(GpuError::shape(
                what,
                format!("layer {l}: a planted weight {w} that is not finite"),
            ));
        }
        if self.plant.len() <= l {
            self.plant.resize_with(l + 1, || None);
        }
        match &mut self.plant[l] {
            Some(p) => {
                p.ids.copy_from_host(stream, ids)?;
                p.weights.copy_from_host(stream, weights)?;
            }
            slot @ None => {
                *slot = Some(Plant {
                    ids: DeviceBuffer::from_host(stream, ids)?,
                    weights: DeviceBuffer::from_host(stream, weights)?,
                });
            }
        }
        Ok(())
    }

    /// Take every planted route back ([`RouteBufs::plant`]): the router's own picks from the
    /// next step on.
    pub fn unplant(&mut self) {
        self.plant.clear();
    }

    /// Take layer `l`'s planted route back ([`RouteBufs::plant`]): its router's own picks from
    /// the next step on; nothing when it has none.
    pub fn unplant_layer(&mut self, l: usize) {
        if let Some(slot) = self.plant.get_mut(l) {
            *slot = None;
        }
    }

    /// Each slot's place in the card's stacks, or the host mark, as the last
    /// handoff wrote them: [`RouterEntry::N_USED`] a token.
    #[must_use]
    pub fn sel(&self) -> &DeviceBuffer<u32> {
        &self.sel
    }

    /// [`RouteBufs::sel`], for a handoff that writes a token's slots at an
    /// offset.
    pub fn sel_mut(&mut self) -> &mut DeviceBuffer<u32> {
        &mut self.sel
    }

    /// The picks' expert ids in router rank order.
    #[must_use]
    pub fn ids(&self) -> &DeviceBuffer<u32> {
        R::out_ids(&self.out)
    }

    /// The weights of the last token routed.
    #[must_use]
    pub fn weights(&self) -> &DeviceBuffer<f32> {
        R::out_weights(&self.out)
    }

    /// Everything the router's launch left for the last token routed (the instance's
    /// [`RouterEntry::Out`]: a sigmoid instance's logits and scores beside the picks), for a
    /// gate's probe of the router against an oracle's.
    #[must_use]
    pub fn out(&self) -> &R::Out {
        &self.out
    }

    /// Device bytes of the buffers.
    #[must_use]
    pub fn bytes(&self) -> usize {
        R::out_bytes(&self.out) + self.sel.num_bytes()
    }
}

/// The handoff of one layer's picks `h` into row `row`'s host image with
/// each slot's place into `sel`, then the go that releases the host leg. One
/// kernel and the go.
pub fn handoff_go(
    gpu: &Gpu,
    kernels: &HandoffKernels,
    h: &Handoff<'_>,
    hybrid: &mut Hybrid<HostRun>,
    (l, row): (usize, usize),
    sel: &mut DeviceBuffer<u32>,
) -> Result<(), GpuError> {
    handoff_go_sunk(gpu, kernels, h, hybrid, (l, row), sel, None)
}

/// [`handoff_go`] at a slot count the caller has a sink for: with `sink` the any-count tier entry
/// ([`HandoffKernels::enqueue_handoff_sunk`], which hands over a count no per-count entry is built
/// for), else the per-count entry. The caller builds the sink for exactly the counts with no entry.
pub fn handoff_go_sunk(
    gpu: &Gpu,
    kernels: &HandoffKernels,
    h: &Handoff<'_>,
    hybrid: &mut Hybrid<HostRun>,
    (l, row): (usize, usize),
    sel: &mut DeviceBuffer<u32>,
    sink: Option<&mut TierSink>,
) -> Result<(), GpuError> {
    let stream = gpu.stream();
    let target = hybrid.boundary_mut().handoff_target_of(row)?;
    let fault = gpu.layer_sink(l)?;
    match sink {
        Some(sink) => kernels.enqueue_handoff_sunk(stream, h, target, sink, fault, sel)?,
        None => kernels.enqueue_handoff(stream, h, target, fault, sel)?,
    }
    hybrid.boundary().enqueue_go_of(stream, l, row)
}

/// [`handoff_go`] of a tier layer: the handoff of one layer's picks `h` into
/// row `row`'s host image and the tier's image, each slot's stage place into
/// `sel` and its tier place (from `tmap`, the map's tier view) into `tsel`,
/// then the go that releases the host leg and the tier. One kernel and the
/// go.
#[allow(
    clippy::too_many_arguments,
    reason = "one launch's routing, maps, hybrid, layer and row and places (rust-quality R8)"
)]
pub fn handoff_go_tier(
    gpu: &Gpu,
    kernels: &HandoffKernels,
    h: &Handoff<'_>,
    tmap: &DeviceBuffer<u32>,
    hybrid: &mut Hybrid<HostRun>,
    (l, row): (usize, usize),
    (sel, tsel): (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
) -> Result<(), GpuError> {
    let stream = gpu.stream();
    let targets = hybrid.tier_handoff(row, STAGE_TIER)?;
    kernels.enqueue_handoff_tier(stream, h, tmap, targets, gpu.layer_sink(l)?, (sel, tsel))?;
    hybrid.enqueue_tier_go(stream, l, row)
}

/// The wait for row `row`'s host leg of layer `l`, then the add of the
/// host's routed sum and `shadowed`, `n` values, into `dest`.
pub fn wait_add(
    gpu: &Gpu,
    hybrid: &Hybrid<HostRun>,
    (l, row): (usize, usize),
    (shadowed, n): (&DeviceBuffer<f32>, usize),
    dest: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let stream = gpu.stream();
    let boundary = hybrid.boundary();
    boundary.enqueue_back_of(stream, row, l)?;
    gpu.elem()
        .enqueue_add(stream, boundary.hsum_of(row)?, shadowed, n, dest)
}

impl<R: RouterEntry> RouteBlock<R> {
    /// The routed block of `layers` (`None`: no routed block), refusing by
    /// name (`what`) a layer whose tensors the weights do not hold. `slots`
    /// is the slot map's card copy. Load-time only.
    pub fn new(
        gpu: &Gpu,
        w: &Weights,
        what: &'static str,
        (layers, slots): (Vec<Option<RouteLayer>>, &Arc<DeviceTensor<u32>>),
        dims: RouteDims,
    ) -> Result<Self, GpuError> {
        let mut zero_bias = false;
        for layer in layers.iter().flatten() {
            w.f32_buf(what, &layer.norm)?;
            w.f32_tensor(what, &layer.router)?;
            match &layer.bias {
                Some(name) => {
                    w.f32_buf(what, name)?;
                }
                None => zero_bias |= !R::OPTIONAL_BIAS,
            }
        }
        let ctx = gpu.context();
        Ok(RouteBlock {
            what,
            dims,
            layers,
            slots: Arc::clone(slots),
            router: R::load(ctx)?,
            handoff: HandoffKernels::load(ctx)?,
            g32: Gemm32Kernels::load(ctx)?,
            no_bias: zero_bias
                .then(|| DeviceBuffer::zeroed(gpu.stream(), R::N_EXPERT))
                .transpose()?,
            bonus: None,
        })
    }

    /// Steer the decode rows' picks from now on toward the experts the stage
    /// card holds, by `pick`'s bonus a routed layer (module doc); a `pick` with
    /// none leaves the block as it was made, its launches and its bits. Refused
    /// by name on a router that selects by probability alone, which has no
    /// selection bias to carry it. Load-time only, before any capture.
    pub fn set_bonus(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        pick: BonusPick,
    ) -> Result<(), GpuError> {
        self.bonus = None;
        if pick.lambda.is_none() {
            return Ok(());
        }
        if R::OPTIONAL_BIAS && R::SCORE == model::arch::models::Score::Softmax {
            return Err(GpuError::shape(
                self.what,
                "a resident bonus on a router that selects by probability alone: it has no \
                 selection bias to carry the bonus",
            ));
        }
        let routed: Vec<(usize, usize)> = (self.layers.iter().enumerate())
            .filter_map(|(l, r)| r.as_ref().map(|r| (l, r.row_off)))
            .collect();
        let rows = routed
            .iter()
            .enumerate()
            .map(|(i, &(l, row_off))| {
                let bias = if self.layers[l].as_ref().is_some_and(|r| r.bias.is_some()) {
                    self.bias_of(w, l)?.to_host_vec(gpu.stream())?
                } else {
                    vec![0.0; R::N_EXPERT]
                };
                let lambda = pick.at_layer(i, routed.len()).unwrap_or(0.0);
                Ok(BonusRow {
                    row_off,
                    bias,
                    lambda,
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        self.bonus = Some(ResidentBonus::new(gpu, self.slots.buf().len(), &rows)?);
        Ok(())
    }

    /// The first layer of a pass that routes.
    fn first_routed(&self) -> Option<usize> {
        self.layers.iter().position(Option::is_some)
    }

    /// Device bytes of the block's own buffers.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.no_bias.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.bonus.as_ref().map_or(0, ResidentBonus::bytes)
    }

    /// Device bytes a bonus would add to [`RouteBlock::bytes`]: 0 once one is made. The dials are set
    /// after the load, whose check of its scratch counts these too.
    #[must_use]
    pub fn bonus_room(&self) -> usize {
        match self.bonus {
            Some(_) => 0,
            None => ResidentBonus::bytes_of(self.slots.buf().len()),
        }
    }

    /// Layer `l`'s routed block, or a named refusal.
    fn layer(&self, l: usize) -> Result<&RouteLayer, GpuError> {
        self.layers.get(l).and_then(Option::as_ref).ok_or_else(|| {
            GpuError::shape(
                self.what,
                format!(
                    "layer {l}: no routed block (a program of {} layers)",
                    self.layers.len()
                ),
            )
        })
    }

    /// Layer `l`'s selection bias, the file's own or the zeros of a layer it
    /// gives none: the values the router adds to the scores before it ranks
    /// them.
    pub fn bias_of<'a>(
        &'a self,
        w: &'a Weights,
        l: usize,
    ) -> Result<&'a DeviceBuffer<f32>, GpuError> {
        let layer = self.layer(l)?;
        match (&layer.bias, &self.no_bias) {
            (Some(name), _) => w.f32_buf(self.what, name),
            (None, Some(zero)) => Ok(zero),
            (None, None) => Err(GpuError::State {
                what: self.what,
                missing: "the zero selection bias of a layer with no bias",
            }),
        }
    }

    /// Layer `l`'s router weight and bias, the router's `scale` and the layer's
    /// fault sink.
    fn route_in<'a>(
        &'a self,
        w: &'a Weights,
        l: usize,
        gpu: &Gpu,
    ) -> Result<RouteIn<'a>, GpuError> {
        let layer = self.layer(l)?;
        let bias = if layer.bias.is_none() && R::OPTIONAL_BIAS {
            None
        } else {
            Some(self.bias_of(w, l)?)
        };
        Ok(RouteIn {
            w: w.f32_tensor(self.what, &layer.router)?,
            bias,
            scale: self.dims.scale,
            fault: gpu.layer_sink(l)?,
        })
    }

    /// Enqueue layer `l`'s front of the step (module doc): the norm of `x1`
    /// into the boundary's handoff region, the router, the handoff and the
    /// go, for row 0 of the boundary.
    pub fn front(
        &self,
        gw: (&Gpu, &Weights),
        bufs: &mut RouteBufs<R>,
        x1: &DeviceBuffer<f32>,
        hl: (&mut Hybrid<HostRun>, usize),
    ) -> Result<(), GpuError> {
        self.front_tiered(gw, bufs, x1, hl, None)
    }

    /// [`RouteBlock::front`] for a load that hangs an expert tier card: on a
    /// layer `tier` holds experts of, the handoff is the tier's
    /// ([`handoff_go_tier`]), writing the places of the row's slots on the
    /// tier beside the stage card's; any other layer's front is
    /// [`RouteBlock::front`]'s. Refused by name past the tier side's row.
    pub fn front_tiered(
        &self,
        (gpu, w): (&Gpu, &Weights),
        bufs: &mut RouteBufs<R>,
        x1: &DeviceBuffer<f32>,
        (hybrid, l): (&mut Hybrid<HostRun>, usize),
        tier: Option<&mut TierSide>,
    ) -> Result<(), GpuError> {
        self.front_tiered_of((gpu, w), bufs, x1, (hybrid, l, 0), tier)
    }

    /// [`RouteBlock::front_tiered`] of row `row` of a pass whose rows run
    /// one layer apart: the handoff into the boundary's row `row` (and the
    /// tier side's), the go on that row's words, the row's own `bufs`.
    /// Refused by name past the boundary's rows or the tier side's.
    pub fn front_tiered_of(
        &self,
        (gpu, w): (&Gpu, &Weights),
        bufs: &mut RouteBufs<R>,
        x1: &DeviceBuffer<f32>,
        (hybrid, l, row): (&mut Hybrid<HostRun>, usize, usize),
        tier: Option<&mut TierSide>,
    ) -> Result<(), GpuError> {
        let layer = self.layer(l)?;
        let r = self.route_in(w, l, gpu)?;
        let stream = gpu.stream();
        gpu.elem().enqueue_rms_norm(
            stream,
            x1,
            w.f32_buf(self.what, &layer.norm)?,
            self.dims.rms_eps,
            self.dims.embd,
            1,
            hybrid.boundary_mut().normed_mut(),
        )?;
        let normed = hybrid.boundary().normed();
        match &self.bonus {
            Some(b) => {
                if self.first_routed() == Some(l) {
                    b.enqueue(stream, self.slots.buf())?;
                }
                b.steer(layer.row_off, R::N_EXPERT, |pick| {
                    self.router
                        .route_steered(stream, normed, &r, pick, &mut bufs.out)
                })?;
            }
            None => self.router.route(stream, normed, &r, &mut bufs.out)?,
        }
        if let Some(p) = bufs.plant.get(l).and_then(Option::as_ref) {
            // The stream is asked only while a plant stands: a capture would record the plant's
            // buffers, which a later plant or unplant frees.
            if crate::capturing(stream)? {
                return Err(GpuError::state(
                    PLANT_WHAT,
                    "a graph capture of a layer with a planted route: plant under eager steps, or unplant first",
                ));
            }
            R::out_ids_mut(&mut bufs.out).copy_from_device_raw(&p.ids, stream)?;
            R::out_weights_mut(&mut bufs.out).copy_from_device_raw(&p.weights, stream)?;
        }
        let h = Handoff {
            ids: R::out_ids(&bufs.out),
            weights: R::out_weights(&bufs.out),
            map: self.slots.buf(),
            row_off: layer.row_off,
            n_expert: R::N_EXPERT,
        };
        match tier.filter(|t| t.k(l) > 0) {
            Some(side) => {
                let (places, tsel) = side.handoff_parts(row)?;
                let sels = (&mut bufs.sel, tsel);
                handoff_go_tier(gpu, &self.handoff, &h, places, hybrid, (l, row), sels)
            }
            None => handoff_go(gpu, &self.handoff, &h, hybrid, (l, row), &mut bufs.sel),
        }
    }

    /// Layer `l`'s tier places of a prompt batch's `m` rows: for each of the
    /// `m · R::N_USED` picks `ids`, its place in the tier's stacks from
    /// `tmap` (the map's tier view, [`TierSide::places`]) into `tsel`, or the
    /// host mark. One launch.
    pub fn tier_places_rows(
        &self,
        gpu: &Gpu,
        (l, m): (usize, usize),
        ids: &DeviceBuffer<u32>,
        (tmap, tsel): (&DeviceBuffer<u32>, &mut DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        let places = Places {
            ids,
            n: m * R::N_USED,
            map: tmap,
            row_off: self.layer(l)?.row_off,
            n_expert: R::N_EXPERT,
        };
        self.handoff
            .places()
            .enqueue_places(gpu.stream(), &places, gpu.layer_sink(l)?, tsel)
    }

    /// Layer `l`'s `ffn_norm` of the `m` rows of `x1` into `normed` and the
    /// router over them into `rows`, picking as rows of `of` pick.
    pub fn route_rows(
        &self,
        (gpu, w): (&Gpu, &Weights),
        (l, m, of): (usize, usize, RowsOf),
        x1: &DeviceBuffer<f32>,
        (normed, rows): (&mut DeviceBuffer<f32>, RoutedRows<'_>),
    ) -> Result<(), GpuError> {
        let layer = self.layer(l)?;
        let r = self.route_in(w, l, gpu)?;
        let stream = gpu.stream();
        gpu.elem().enqueue_rms_norm(
            stream,
            x1,
            w.f32_buf(self.what, &layer.norm)?,
            self.dims.rms_eps,
            self.dims.embd,
            m,
            normed,
        )?;
        if let Some(c) = crate::imatrix::collector() {
            c.feed_dense(gpu, &layer.router, normed, (m, self.dims.embd))?;
        }
        let launch = (stream, gpu, &self.g32);
        match self.bonus.as_ref().filter(|_| of == RowsOf::Decode) {
            Some(b) => {
                if self.first_routed() == Some(l) {
                    b.enqueue(stream, self.slots.buf())?;
                }
                b.steer(layer.row_off, R::N_EXPERT, |pick| {
                    self.router
                        .route_rows_steered(launch, normed, &r, pick, m, rows)
                })
            }
            None => self.router.route_rows(launch, normed, &r, m, rows),
        }
    }

    /// Layer `l`'s slot map: the card copy, the layer's row in it and the
    /// handoff's kernels, for a program that hands the routing of several
    /// columns over one at a time.
    pub fn handoff_of(&self, l: usize) -> Result<HandoffSide<'_>, GpuError> {
        Ok(HandoffSide {
            kernels: &self.handoff,
            map: self.slots.buf(),
            row_off: self.layer(l)?.row_off,
            n_expert: R::N_EXPERT,
        })
    }

    /// Enqueue layer `l`'s card experts of the step in its host leg's shadow,
    /// after its [`RouteBlock::front`]: the card sum plus `base` goes to the
    /// card experts' `pre`. None on a layer with no card experts.
    pub fn shadow(
        &self,
        (gpu, w): (&Gpu, &Weights),
        card: &mut CardExperts,
        bufs: &RouteBufs<R>,
        (boundary, l): (&Boundary, usize),
        (base, rule): (&DeviceBuffer<f32>, Act),
    ) -> Result<(), GpuError> {
        self.shadow_of((gpu, w), card, bufs, (boundary, l, 0), (base, rule))
    }

    /// [`RouteBlock::shadow`] of row `row` of a pass whose rows run one layer
    /// apart, after that row's [`RouteBlock::front_tiered_of`]: its `bufs`,
    /// the card sum into the card experts' row `row`
    /// ([`CardExperts::pre_of`]).
    pub fn shadow_of(
        &self,
        (gpu, w): (&Gpu, &Weights),
        card: &mut CardExperts,
        bufs: &RouteBufs<R>,
        (boundary, l, row): (&Boundary, usize, usize),
        (base, rule): (&DeviceBuffer<f32>, Act),
    ) -> Result<(), GpuError> {
        if !card.has(l) {
            return Ok(());
        }
        let io = Io {
            normed: boundary.normed(),
            weights: bufs.weights(),
            x1: base,
            m: 1,
        };
        card.enqueue_step_of(gpu, w, (l, row), rule, &io, &bufs.sel)
    }

    /// Enqueue layer `l`'s card experts over a prompt batch of `m` rows in the
    /// host leg's shadow: `normed`, `weights` and `ids` as
    /// [`RouteBlock::route_rows`] wrote them, the card sum plus `base` into
    /// `cb`'s `pre`. None on a layer with no card experts; a layer with them
    /// and no `cb` is refused by name.
    pub fn card_rows(
        &self,
        (gpu, w): (&Gpu, &Weights),
        (card, cb): (&CardExperts, Option<&mut CardBatch>),
        (l, m): (usize, usize),
        (base, rule): (&DeviceBuffer<f32>, Act),
        (normed, weights, ids): (&DeviceBuffer<f32>, &DeviceBuffer<f32>, &DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        if !card.has(l) {
            return Ok(());
        }
        let cb = cb.ok_or(GpuError::State {
            what: self.what,
            missing: "the batch's card experts' buffers",
        })?;
        let io = Io {
            normed,
            weights,
            x1: base,
            m,
        };
        let row_off = self.layer(l)?.row_off;
        card.enqueue_rows(gpu, w, cb, l, rule, &io, (ids, &self.slots, row_off))
    }

    /// [`RouteBlock::card_rows`] with the expert stream's ring `ring` of
    /// layer `l` beside the card's stacks ([`CardExperts::enqueue_rows_ring`]):
    /// the card sum over the card's and the streamed experts' slots plus
    /// `base` into `cb`'s `pre` (on a tier layer the union's places for the
    /// layer's join instead), the streamed slots' GEMMs (`g32`) one batch a
    /// landing batch of the ring, each behind its own batch's copies. A layer
    /// with no card experts or no `cb` is refused by name: the stream rides a
    /// layer the card route runs.
    pub fn card_rows_ring(
        &self,
        (gpu, w, g32): (&Gpu, &Weights, &Gemm32Kernels),
        (card, cb): (&CardExperts, Option<&mut CardBatch>),
        (l, m): (usize, usize),
        (base, rule): (&DeviceBuffer<f32>, Act),
        (normed, weights, ids): (&DeviceBuffer<f32>, &DeviceBuffer<f32>, &DeviceBuffer<u32>),
        ring: &RingLayer,
    ) -> Result<(), GpuError> {
        let cb = cb.ok_or(GpuError::State {
            what: self.what,
            missing: "the batch's card experts' buffers",
        })?;
        let io = Io {
            normed,
            weights,
            x1: base,
            m,
        };
        let row_off = self.layer(l)?.row_off;
        card.enqueue_rows_ring(
            (gpu, w, g32),
            cb,
            (l, rule),
            &io,
            (ids, &self.slots, row_off),
            ring,
        )
    }

    /// Enqueue layer `l`'s back of the step: the wait, then the add of the
    /// host's routed sum and the shadow's rows into `dest` — the card sum
    /// plus the base on a layer with card experts, `base` alone on one
    /// without.
    pub fn back(
        &self,
        gpu: &Gpu,
        hybrid: &Hybrid<HostRun>,
        card: &CardExperts,
        l: usize,
        (base, dest): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        self.back_of(gpu, hybrid, card, (l, 0), (base, dest))
    }

    /// [`RouteBlock::back`] of row `row` of a pass whose rows run one layer
    /// apart: the wait on the boundary's row `row`, then the add of that
    /// row's host sum and the card experts' row `row`.
    pub fn back_of(
        &self,
        gpu: &Gpu,
        hybrid: &Hybrid<HostRun>,
        card: &CardExperts,
        (l, row): (usize, usize),
        (base, dest): (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        let shadowed = if card.has(l) { card.pre_of(row)? } else { base };
        wait_add(gpu, hybrid, (l, row), (shadowed, self.dims.embd), dest)
    }
}

/// One layer's side of the handoff ([`RouteBlock::handoff_of`]).
pub struct HandoffSide<'a> {
    pub kernels: &'a HandoffKernels,
    /// The slot map's card copy.
    pub map: &'a DeviceBuffer<u32>,
    pub row_off: usize,
    pub n_expert: usize,
}
