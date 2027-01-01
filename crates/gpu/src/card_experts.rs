//! The routed block's card experts, common to every program whose card runs
//! the experts the slot map puts on it by the kernel table: the experts of a
//! layer computed by the common card leg ([`crate::card_leg`]: the per-slot
//! pair of the kernel table, launched by the entries the table names for a
//! stack's type) in the host leg's shadow, and summed here.
//!
//! One run is six launches, over `m` tokens of a layer's normed rows:
//! - the card leg's four (`card_leg`): the normed rows in q8_1, the gate·up
//!   `_sel` with the routed SwiGLU (slot `s` against column `s / n_used`), the
//!   card slots' `h` columns in the form the layer's down reads (q8_1 blocks of
//!   128 or q8 blocks of 32; the host's slots are left alone) and the down
//!   `_sel`;
//! - the card slots' weighted sum, a token's slots in slot order (the leg's
//!   sum stage, `card_slots`);
//! - the sum plus the base the layer's back adds the host's sum to
//!   ([`Io::x1`]): the residual after the attention, with a shared expert's
//!   output summed into it by the caller where the family has one.
//!
//! The one-token step is the run at `m = 1`, its places written by the
//! handoff; a prompt batch is the run at `m = t`, one launch each over the
//! batch's `t · n_used` slots, its places written by one launch
//! ([`CardSlotKernels::enqueue_places`]). Each slot's rows are what the step's
//! launches write for it, whatever `m`, so the two feeds leave the same bits.
//!
//! What a family fixes is a [`CardFamily`]: the slot map's row width, the
//! slots a token picks, the stacks' names and what the errors name. A load
//! whose map names an expert tier card builds them with [`CardExperts::tiered`]:
//! a layer the tier holds experts of runs the card leg without its sum, the
//! stage card's slots' downs stay in the leg's rows ([`TierJoin`]) and the
//! layer's join sums them with the tier's rows in one slot order. [`CardExperts::new`]
//! refuses a map that names a tier by name: those experts hang none.
//!
//! Under the expert stream ([`CardExperts::enqueue_rows_ring`]) the streamed
//! experts' slots of a prompt batch run as route GEMMs over the ring's half
//! (`card_leg::RouteBlock`, the route GEMMs of the stacks' types over the
//! half's planes), one GEMM batch a landing batch of the stream behind that
//! batch's copies, each expert's weights read once a tile of up to 64 of its
//! slots. The card's own slots run as the same block over the card's stacks,
//! first, behind no copy: the route table over the layer's `n_card` experts
//! ([`RouteSet`], one table a distinct count) from the slot map's row through
//! [`crate::gemm::Gemm32Kernels::enqueue_route_remap`] (a slot the card does
//! not hold gets no tile), through the buffers of the ring's pass, so a
//! resident expert's weights are read once a tile and not once a slot. Their
//! rows are then the GEMM's sum order, as the streamed slots' are, not the
//! step's; a batch with no ring, and one under the imatrix collector (which
//! reads the leg's f32 activation rows the block fuses into its quantization),
//! keeps the card's slots on the leg's `_sel` launches, whose rows are the
//! step's. On a tier layer the run sums nothing: the card's and the streamed
//! slots' downs stay in the leg's rows under the stream's union places, which
//! the layer's join reads beside the tier's rows.

use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::models::{Ffn, LayerSpec};
use model::arch::place_hybrid::RingForms;
use model::placement::accepts::{self, LegArms, Program};
use model::placement::kernels::{self, DownAct, DownForms};

use crate::card_leg::ExpertInput;
use crate::card_leg::{self, CardLeg, LegBufs, LegRun, LegShape, LegStacks, LegSum, STACK_ROLES};
use crate::card_slots::{CardSlotKernels, Places};
use crate::gemm::{Gemm32Kernels, GemmKernels, RouteSet};
use crate::host::slots::BatchSlots;
use crate::host::xstream::{self, RingLayer};
use crate::hybrid::SlotMap;
use crate::kquant::Act;
use crate::ring_gemm::RingGemm;
use crate::tensor::Window;
use crate::weights::Weights;
use crate::{DeviceTensor, Gpu, GpuError};

/// What a family fixes of its card experts.
#[derive(Clone, Copy)]
pub struct CardFamily {
    /// What the card experts' errors name.
    pub what: &'static str,
    /// The routed experts of a layer: the slot map's row width.
    pub n_expert: usize,
    /// The routed experts a token picks.
    pub n_used: usize,
    /// Layer `l`'s gate, up and down stacks' names.
    pub stacks: fn(usize) -> [String; 3],
    /// The program whose selected gate·up and down launches run the stacks.
    pub program: Program,
}

/// The kernels a run launches: the card leg's (its sum stage included), and
/// the places' of a prompt batch.
struct CardKernels {
    leg: CardLeg,
    places: CardSlotKernels,
    arms: LegArms,
    add_base: bool,
}

impl CardFamily {
    /// The card leg's shape for runs of up to `cap` tokens of `n` values
    /// through experts of `ff` rows.
    fn shape(&self, n: usize, ff: usize, cap: usize) -> LegShape {
        LegShape {
            cap,
            slots_per_col: self.n_used,
            n,
            ff,
        }
    }
}

/// One run's buffers for up to `cap` tokens: the card leg's, the card sum and
/// the sum plus the base.
struct CardBufs {
    leg: LegBufs,
    acc: DeviceBuffer<f32>,
    pre: DeviceBuffer<f32>,
}

impl CardBufs {
    /// The buffers for runs of up to `cap` tokens of `n` values through
    /// experts of `ff` rows, the slots' columns held in each form of `downs`.
    /// Load-time or first-prompt only.
    fn new(
        stream: &CudaStream,
        family: &CardFamily,
        (n, ff, cap): (usize, usize, usize),
        downs: DownForms,
    ) -> Result<CardBufs, GpuError> {
        Ok(CardBufs {
            leg: LegBufs::for_downs(stream, family.shape(n, ff, cap), downs)?,
            acc: DeviceBuffer::zeroed(stream, cap * n)?,
            pre: DeviceBuffer::zeroed(stream, cap * n)?,
        })
    }

    /// Tokens the buffers hold.
    fn cap(&self) -> usize {
        self.leg.shape().cap
    }

    /// The buffers a tier layer's join reads and writes, the slots' places
    /// `sel` as the run read them.
    fn join<'a>(&'a mut self, sel: &'a DeviceBuffer<u32>) -> TierJoin<'a> {
        TierJoin {
            down: self.leg.down(),
            sel,
            acc: &mut self.acc,
            pre: &mut self.pre,
        }
    }

    /// Device bytes of the buffers.
    fn bytes(&self) -> usize {
        self.leg.bytes() + self.acc.num_bytes() + self.pre.num_bytes()
    }
}

/// A prompt batch's card buffers: one run's buffers for the batch's tokens
/// and the places its slots resolve to.
pub struct CardBatch {
    bufs: CardBufs,
    sel: DeviceBuffer<u32>,
    /// The ring pass's GEMM buffers in the forms the resident stacks read,
    /// once the expert stream armed them ([`CardExperts::arm_ring`]).
    ring: Option<RingGemm>,
    /// The grouped GEMM's kernels, armed with the ring where a form is the
    /// grouped GEMM's q8_1 blocks of 128.
    gemm: Option<GemmKernels>,
    /// The route tables of the resident stacks' own slots under the ring pass,
    /// one a distinct count of card experts a layer holds, armed with the
    /// ring.
    card_routes: Option<RouteSet>,
}

impl CardBatch {
    /// Device bytes of the buffers: what [`CardExperts::batch`] allocates,
    /// counted before it does by [`CardExperts::batch_bytes`], and the ring
    /// pass's and the card's route tables' once armed.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bufs.bytes()
            + self.sel.num_bytes()
            + self.ring.as_ref().map_or(0, RingGemm::bytes)
            + self.card_routes.as_ref().map_or(0, RouteSet::bytes)
    }

    /// The sum plus the base of the last run over the batch, `t` rows.
    #[must_use]
    pub fn pre(&self) -> &DeviceBuffer<f32> {
        &self.bufs.pre
    }

    /// The raw routed sum, before shared experts and residuals.
    #[must_use]
    pub fn acc(&self) -> &DeviceBuffer<f32> {
        &self.bufs.acc
    }

    /// The buffers a tier layer's join reads and writes over the batch.
    pub fn join(&mut self) -> TierJoin<'_> {
        self.bufs.join(&self.sel)
    }
}

/// A tier layer's join over one run's buffers: the stage card's slots' down
/// rows (slot-major, `n` values a slot, left by the run that did not sum
/// them) and each slot's place in the card's stacks, the card sum the join
/// writes and the sum plus the base it then writes
/// ([`CardExperts::step_join`], [`CardBatch::join`]).
pub struct TierJoin<'a> {
    pub down: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub acc: &'a mut DeviceBuffer<f32>,
    pub pre: &'a mut DeviceBuffer<f32>,
}

/// What [`CardExperts::enqueue_step`], [`CardExperts::enqueue_pass`] and
/// [`CardExperts::enqueue_rows`] read: `m` tokens' normed rows, their slots'
/// routing weights, and the base the card sum is added to.
pub struct Io<'a> {
    pub normed: &'a DeviceBuffer<f32>,
    pub weights: &'a DeviceBuffer<f32>,
    /// The residual after the attention, with a shared expert's output
    /// summed into it by the caller where the family has one.
    pub x1: &'a DeviceBuffer<f32>,
    pub m: usize,
}

/// A layer's card experts: how many its stacks hold, and the stacks' names
/// (gate, up, down), made once at load.
struct CardLayer {
    n_card: usize,
    names: [String; 3],
}

impl CardLayer {
    /// The stacks' names, as the card leg reads them.
    fn names(&self) -> [&str; 3] {
        self.names.each_ref().map(String::as_str)
    }
}

/// The forms a load's leg buffers hold: the forms `downs` the card layers'
/// downs read, or the 128-value [`DownAct::Q8Act`] on a load with no card
/// layer (a tier card's join reads only the buffers' down rows).
fn card_downs(downs: DownForms) -> DownForms {
    if downs == DownForms::NONE {
        DownForms::of(DownAct::Q8Act)
    } else {
        downs
    }
}

/// Layer `l`'s card experts of `layers`, refused by name (`what`) on a layer
/// with none.
/// The refusal of step row `row` past the `armed` rows
/// ([`CardExperts::arm_step_rows`]).
fn past_step_rows(what: &'static str, row: usize, armed: usize) -> GpuError {
    GpuError::Shape {
        what,
        detail: format!("step row {row} of {armed} armed (CardExperts::arm_step_rows)"),
    }
}

fn layer_of<'a>(
    what: &'static str,
    layers: &'a [Option<CardLayer>],
    l: usize,
) -> Result<&'a CardLayer, GpuError> {
    layers
        .get(l)
        .and_then(Option::as_ref)
        .ok_or_else(|| GpuError::Shape {
            what,
            detail: format!("layer {l}: no card experts to run"),
        })
}

impl CardExperts {
    /// The importance collector's hooks over one card route of layer `layer` (`crate::imatrix`'s
    /// module doc holds the contract): the gate and up of every pick — the router's normed rows
    /// sit on the card whatever tier runs the expert — and the down of the picks whose place in
    /// `sel` is a card slot, the leg's own activation rows; the caller passes `sel` while it
    /// still holds the card map's places. The widths and counts are the family's own. Nothing
    /// when no collector is attached.
    fn collect_route(
        &self,
        gpu: &Gpu,
        layer: &CardLayer,
        io: &Io<'_>,
        ids: &DeviceBuffer<u32>,
        sel: &DeviceBuffer<u32>,
        leg: &LegBufs,
    ) -> Result<(), GpuError> {
        let Some(c) = crate::imatrix::collector() else {
            return Ok(());
        };
        let (n, ff) = (self.n, self.ff);
        let (n_expert, n_used) = (self.family.n_expert, self.family.n_used);
        let [gate, up, down] = layer.names();
        let dims = (io.m, n_used, n, n_expert);
        c.feed_routed(gpu, gate, (io.normed, ids), dims, false)?;
        c.feed_routed(gpu, up, (io.normed, ids), dims, false)?;
        c.feed_routed_carded(
            gpu,
            down,
            (leg.act_rows(), ids, sel),
            (io.m, n_used, ff, n_expert),
        )
    }
}

/// The card's routed experts of the step: the kernels, each layer's count
/// from the slot map, and the step's buffers. Made at load, after the
/// weights, from the stacks they hold; a layer the map puts experts on holds
/// its three stacks in a type the card leg runs, at `n_card` experts each, and
/// a layer it puts none on holds none — anything else is refused by name.
pub struct CardExperts {
    family: CardFamily,
    k: CardKernels,
    /// Per layer of the description, its card experts; `None` without.
    layers: Vec<Option<CardLayer>>,
    /// Per layer of the description, the experts the expert tier holds: 0
    /// off the tier, and on every layer of a load with no tier.
    tier: Vec<usize>,
    /// Per layer of the description, the experts the expert tier holds for a
    /// prompt batch: `tier`, but 0 where the tier is on a node that runs no
    /// batch leg, whose experts the batch's host serves
    /// ([`CardExperts::read_batch_tiers`]).
    batch_tier: Vec<usize>,
    /// Routed expert width: a gate·up slot's rows.
    ff: usize,
    /// The model's width.
    n: usize,
    /// The union of the resident layers' selected down activation forms.
    downs: DownForms,
    /// The one pair of forms every resident layer's stacks read a ring pass
    /// in ([`RingForms::shared`]); `None` when the layers' forms differ or a type
    /// has no route GEMM.
    ring_forms: Option<RingForms>,
    expert_input: ExpertInput,
    /// The one-token step's buffers: row 0's of a step whose rows run one
    /// layer apart.
    step: CardBufs,
    /// The step's buffers of rows 1.. of a pass whose rows run one layer
    /// apart, each row a one-token run of its own ([`CardExperts::arm_step_rows`]);
    /// none on a load that runs one row.
    rows: Vec<CardBufs>,
    /// The buffers of a pass of several rows, on a load that runs one.
    pass: Option<CardBufs>,
}

impl CardExperts {
    /// The card experts of `layers` (the description) as `map` places them and
    /// `w` holds them, `n` wide with routed experts `ff` wide, with buffers
    /// for a pass of `rows` rows when `rows` is more than one. A map that names
    /// an expert tier is refused by name ([`CardExperts::tiered`]). Load-time
    /// only.
    pub fn new(
        gpu: &Gpu,
        w: &Weights,
        family: CardFamily,
        layers: &[LayerSpec],
        map: &SlotMap,
        dims: (usize, usize),
        rows: usize,
    ) -> Result<CardExperts, GpuError> {
        Self::build(gpu, w, family, layers, map, dims, rows, false)
    }

    /// [`CardExperts::new`] for a load that hangs the map's expert tier card:
    /// a layer the tier holds experts of runs as a tier layer (module doc).
    pub fn tiered(
        gpu: &Gpu,
        w: &Weights,
        family: CardFamily,
        layers: &[LayerSpec],
        map: &SlotMap,
        dims: (usize, usize),
        rows: usize,
    ) -> Result<CardExperts, GpuError> {
        Self::build(gpu, w, family, layers, map, dims, rows, true)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the constructors' arguments and whether a tier hangs (rust-quality R8)"
    )]
    fn build(
        gpu: &Gpu,
        w: &Weights,
        family: CardFamily,
        layers: &[LayerSpec],
        map: &SlotMap,
        (n, ff): (usize, usize),
        rows: usize,
        tiers: bool,
    ) -> Result<CardExperts, GpuError> {
        let what = family.what;
        let arms = accepts::leg_arms(family.program).ok_or(GpuError::state(
            what,
            "the selected program's card leg arms",
        ))?;
        let mut per = Vec::with_capacity(layers.len());
        let mut tier_k = Vec::with_capacity(layers.len());
        let mut downs = DownForms::NONE;
        let mut types = Vec::new();
        let mut mixed = false;
        for (l, spec) in layers.iter().enumerate() {
            // A dense block is outside the host run and has no row: no card
            // experts, which the resident-rows check below holds it to. A
            // routed layer the map has no row for is refused by name.
            let (n_card, on_tier) = match spec.ffn {
                Ffn::Dense { .. } => (0, 0),
                Ffn::Moe(_) => {
                    let (card, tier) = (map.on_card(l)?, map.on_tier(l)?);
                    if tier > 0 && !tiers {
                        return Err(GpuError::Shape {
                            what,
                            detail: format!(
                                "layer {l}: the plan puts {tier} routed experts on an expert \
                                     tier; these card experts hang no tier"
                            ),
                        });
                    }
                    (card, tier)
                }
            };
            tier_k.push(on_tier);
            let layer = CardLayer {
                n_card,
                names: (family.stacks)(l),
            };
            if n_card == 0 {
                if let Some(name) = layer.names.iter().find(|name| w.get(name).is_some()) {
                    return Err(GpuError::Tensor {
                        what,
                        name: name.clone(),
                        need: "no resident rows: the slot map puts no expert of its layer on the \
                                   card",
                    });
                }
                per.push(None);
                continue;
            }
            let stacks = LegStacks::of_arms(w, layer.names(), arms, STACK_ROLES)?;
            stacks.check(n_card, family.shape(n, ff, 1))?;
            let act = stacks.down_act().ok_or(GpuError::state(
                what,
                "the selected card down's activation form",
            ))?;
            downs = downs.with(act);
            mixed |= stacks.mixed();
            types.push(stacks.types());
            per.push(Some(layer));
        }
        let downs = card_downs(downs);
        Ok(CardExperts {
            family,
            k: CardKernels {
                leg: CardLeg::load_pairs(gpu, mixed)?,
                places: CardSlotKernels::load(gpu.context())?,
                arms,
                add_base: true,
            },
            layers: per,
            batch_tier: tier_k.clone(),
            tier: tier_k,
            ff,
            n,
            downs,
            ring_forms: RingForms::shared(&types),
            expert_input: ExpertInput::Direct,
            step: CardBufs::new(gpu.stream(), &family, (n, ff, 1), downs)?,
            rows: Vec::new(),
            pass: (rows > 1)
                .then(|| CardBufs::new(gpu.stream(), &family, (n, ff, rows), downs))
                .transpose()?,
        })
    }

    /// Select the loaded down-input policy before making prompt batches or captures.
    pub fn set_expert_input(&mut self, gpu: &Gpu, policy: ExpertInput) -> Result<(), GpuError> {
        self.step.leg.set_expert_input(gpu, policy)?;
        for row in &mut self.rows {
            row.leg.set_expert_input(gpu, policy)?;
        }
        if let Some(pass) = &mut self.pass {
            pass.leg.set_expert_input(gpu, policy)?;
        }
        self.expert_input = policy;
        Ok(())
    }

    /// Leave only the raw routed sum when the caller owns residual association.
    pub fn set_add_base(&mut self, add_base: bool) {
        self.k.add_base = add_base;
    }

    /// Layer `l` computes experts on the card.
    #[must_use]
    pub fn has(&self, l: usize) -> bool {
        layer_of(self.family.what, &self.layers, l).is_ok()
    }

    /// Some layer computes experts on the card.
    #[must_use]
    pub fn any(&self) -> bool {
        self.layers.iter().any(Option::is_some)
    }

    /// The experts of layer `l` the expert tier holds: 0 off the tier, and on
    /// every layer of a load with none.
    #[must_use]
    pub fn tier_k(&self, l: usize) -> usize {
        self.tier.get(l).copied().unwrap_or(0)
    }

    /// Layer `l` has a card sum: card experts on the stage card or the tier.
    #[must_use]
    pub fn sums(&self, l: usize) -> bool {
        self.has(l) || self.tier_k(l) > 0
    }

    /// Some layer holds experts on the expert tier.
    #[must_use]
    pub fn any_tier(&self) -> bool {
        self.tier.iter().any(|&k| k > 0)
    }

    /// The experts of layer `l` the expert tier holds for a prompt batch:
    /// [`CardExperts::tier_k`] unless the tier is on a node that runs no batch
    /// leg, whose experts the batch's host serves, so 0
    /// ([`CardExperts::read_batch_tiers`]).
    #[must_use]
    pub fn batch_tier_k(&self, l: usize) -> usize {
        self.batch_tier.get(l).copied().unwrap_or(0)
    }

    /// Layer `l` has a card sum in a prompt batch: card experts on the stage
    /// card, or experts on a tier the batch routes to.
    #[must_use]
    pub fn batch_sums(&self, l: usize) -> bool {
        self.has(l) || self.batch_tier_k(l) > 0
    }

    /// Read the prompt batch's view of the expert tier from `view`
    /// ([`HostTier::batch_slots`](crate::host::HostTier::batch_slots)): each
    /// layer the tier holds experts of keeps the count the view gives it, 0
    /// for a tier on a node with no batch leg. The decode step and the verify
    /// pass keep [`CardExperts::tier_k`]. Without a tier, or with every tier in
    /// this process, it leaves the batch's counts the step's. No allocation.
    pub fn read_batch_tiers(&mut self, view: &BatchSlots<'_>) -> Result<(), GpuError> {
        for (l, (batch, &held)) in self.batch_tier.iter_mut().zip(&self.tier).enumerate() {
            *batch = if held > 0 { view.on_tier(l)? } else { 0 };
        }
        Ok(())
    }

    /// The one pair of forms every resident layer's stacks read a ring pass in ([`RingForms::shared`]):
    /// what [`Self::arm_ring`] needs.
    #[must_use]
    pub fn ring_forms(&self) -> Option<RingForms> {
        self.ring_forms
    }

    /// The stage card's experts of layer `l`: 0 off the card.
    #[must_use]
    pub fn n_card(&self, l: usize) -> usize {
        layer_of(self.family.what, &self.layers, l).map_or(0, |c| c.n_card)
    }

    /// The layers that compute experts on the card.
    #[must_use]
    pub fn card_layers(&self) -> Vec<bool> {
        self.layers.iter().map(Option::is_some).collect()
    }

    /// The routed experts' width: a gate·up slot's rows.
    #[must_use]
    pub fn ff(&self) -> usize {
        self.ff
    }

    /// The step's sum plus the base of the last card layer enqueued.
    #[must_use]
    pub fn pre(&self) -> &DeviceBuffer<f32> {
        &self.step.pre
    }

    /// The raw routed sum, before shared experts and residuals.
    #[must_use]
    pub fn acc(&self) -> &DeviceBuffer<f32> {
        &self.step.acc
    }

    /// The buffers a tier layer's join reads and writes over the step's row,
    /// the slots' places `sel` as the handoff wrote them.
    pub fn step_join<'a>(&'a mut self, sel: &'a DeviceBuffer<u32>) -> TierJoin<'a> {
        self.step.join(sel)
    }

    /// Buffers for `rows` rows of the step in flight at once: a pass whose
    /// rows run one layer apart, each row a one-token run of its own. Row 0's
    /// are the step's; the others are made here, in the loaded down-input
    /// policy. A second call of the same rows is nothing; another count, or
    /// none, is refused by name. Load-time only, before any capture.
    pub fn arm_step_rows(&mut self, gpu: &Gpu, rows: usize) -> Result<(), GpuError> {
        let what = self.family.what;
        let made = self.rows.len() + 1;
        if rows == 0 || (made > 1 && made != rows) {
            return Err(GpuError::Shape {
                what,
                detail: format!("the step's rows armed at {made}, asked for {rows}"),
            });
        }
        for _ in made..rows {
            let mut bufs =
                CardBufs::new(gpu.stream(), &self.family, (self.n, self.ff, 1), self.downs)?;
            bufs.leg.set_expert_input(gpu, self.expert_input)?;
            self.rows.push(bufs);
        }
        Ok(())
    }

    /// Row `row`'s step buffers: row 0's the step's own, a row past the
    /// armed ones refused by name ([`CardExperts::arm_step_rows`]).
    fn step_row(&self, row: usize) -> Result<&CardBufs, GpuError> {
        let (what, armed) = (self.family.what, self.rows.len() + 1);
        match row {
            0 => Ok(&self.step),
            r => self
                .rows
                .get(r - 1)
                .ok_or_else(|| past_step_rows(what, row, armed)),
        }
    }

    /// [`CardExperts::step_row`], to write.
    fn step_row_mut(&mut self, row: usize) -> Result<&mut CardBufs, GpuError> {
        let (what, armed) = (self.family.what, self.rows.len() + 1);
        match row {
            0 => Ok(&mut self.step),
            r => self
                .rows
                .get_mut(r - 1)
                .ok_or_else(|| past_step_rows(what, row, armed)),
        }
    }

    /// [`CardExperts::pre`] of step row `row`.
    pub fn pre_of(&self, row: usize) -> Result<&DeviceBuffer<f32>, GpuError> {
        Ok(&self.step_row(row)?.pre)
    }

    /// [`CardExperts::acc`] of step row `row`.
    pub fn acc_of(&self, row: usize) -> Result<&DeviceBuffer<f32>, GpuError> {
        Ok(&self.step_row(row)?.acc)
    }

    /// [`CardExperts::step_join`] over step row `row`'s buffers.
    pub fn step_join_of<'a>(
        &'a mut self,
        row: usize,
        sel: &'a DeviceBuffer<u32>,
    ) -> Result<TierJoin<'a>, GpuError> {
        Ok(self.step_row_mut(row)?.join(sel))
    }

    /// The sum plus the base of the last card layer a pass enqueued, one row
    /// a token of the pass.
    pub fn pass_pre(&self) -> Result<&DeviceBuffer<f32>, GpuError> {
        self.pass.as_ref().map(|p| &p.pre).ok_or(GpuError::State {
            what: self.family.what,
            missing: "the buffers of a pass of several rows",
        })
    }

    /// Device bytes of the step's buffers and a pass's.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.step.bytes()
            + self.rows.iter().map(CardBufs::bytes).sum::<usize>()
            + self.pass.as_ref().map_or(0, CardBufs::bytes)
    }

    /// The buffers for prompt batches of up to `cap` tokens. Load-time or
    /// first-prompt only.
    pub fn batch(&self, gpu: &Gpu, cap: usize) -> Result<CardBatch, GpuError> {
        let stream = gpu.stream();
        let mut bufs = CardBufs::new(stream, &self.family, (self.n, self.ff, cap), self.downs)?;
        bufs.leg.set_expert_input(gpu, self.expert_input)?;
        Ok(CardBatch {
            bufs,
            sel: DeviceBuffer::zeroed(stream, cap * self.family.n_used)?,
            ring: None,
            gemm: None,
            card_routes: None,
        })
    }

    /// The ring pass's GEMM buffers in `cb` for a half of `half_slots` slots
    /// of the expert stream's ring ([`RingGemm`], in the forms the resident
    /// stacks' route GEMMs read, with the grouped GEMM's kernels where one is
    /// its q8_1 blocks of 128): made when the stream starts; a second arming
    /// at a half the buffers take is nothing ([`RingGemm::over`]), and one at
    /// a larger half makes them anew, so the larger is best armed first.
    /// Refused by name: resident layers whose stacks read different forms, and
    /// buffers whose made bytes are not `place_hybrid::ring_pass_bytes_in` of
    /// their widths and forms. The resident stacks' own slots run through the
    /// same buffers ([`CardExperts::enqueue_rows_ring`]), over a route table a
    /// distinct count of the layers' card experts made here
    /// ([`RouteSet::bytes_at`] counts them: beside the ring pass's bytes, not in
    /// them). Load-time or first-prompt only.
    pub fn arm_ring(
        &self,
        gpu: &Gpu,
        cb: &mut CardBatch,
        half_slots: usize,
    ) -> Result<(), GpuError> {
        let what = self.family.what;
        if cb.ring.as_ref().is_some_and(|r| r.takes(half_slots)) {
            return Ok(());
        }
        let forms = self.ring_forms.ok_or_else(|| {
            GpuError::shape(
                what,
                "the resident layers' stacks read a ring pass in different forms, or in none",
            )
        })?;
        let shape = (cb.bufs.cap(), self.family.n_used, self.n, self.ff);
        let mut ring = RingGemm::new(gpu, shape, half_slots, forms)?;
        ring.set_expert_input(gpu, self.expert_input)?;
        let counts = self.layers.iter().flatten().map(|l| l.n_card);
        let card_routes = RouteSet::new(gpu.stream(), shape.0 * shape.1, counts)?;
        if !(forms.gate_up32 && forms.down32) {
            cb.gemm = Some(GemmKernels::load(gpu.context())?);
        }
        cb.ring = Some(ring);
        cb.card_routes = Some(card_routes);
        Ok(())
    }

    /// The common pure descriptor of a prompt batch's leg and selected input protection.
    #[must_use]
    pub fn batch_layout(&self, cap: usize) -> model::placement::workstation::TierLegScratch {
        model::placement::workstation::TierLegScratch {
            n_embd: self.n as u64,
            ff: self.ff as u64,
            n_used: self.family.n_used as u64,
            chunk: cap as u64,
            downs: self.downs,
            input_scales: self.expert_input == ExpertInput::AmaxF16,
        }
    }

    /// Device bytes of [`CardExperts::batch`] before an expert stream arms its ring.
    #[must_use]
    pub fn batch_bytes(&self, cap: usize) -> usize {
        let bytes = kernels::ffn::card_batch_bytes(self.batch_layout(cap))
            .expect("the card batch's dimensions have representable bytes");
        usize::try_from(bytes).expect("the card batch's bytes fit a usize")
    }

    /// Layer `l`'s card slots of the step (module doc, `m = 1`), the slots'
    /// places `sel` as the handoff wrote them, into [`CardExperts::pre`].
    pub fn enqueue_step(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        l: usize,
        rule: Act,
        io: &Io<'_>,
        sel: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.enqueue_step_of(gpu, w, (l, 0), rule, io, sel)
    }

    /// [`CardExperts::enqueue_step`] into step row `row`'s buffers
    /// ([`CardExperts::pre_of`]): the same launches over the row's own
    /// buffers, so each row of a pass whose rows run one layer apart is its
    /// one-token step's bits.
    pub fn enqueue_step_of(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (l, row): (usize, usize),
        rule: Act,
        io: &Io<'_>,
        sel: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let (what, armed) = (self.family.what, self.rows.len() + 1);
        let layer = layer_of(what, &self.layers, l)?;
        let tiered = self.tier_k(l) > 0;
        let bufs = match row {
            0 => &mut self.step,
            r => self
                .rows
                .get_mut(r - 1)
                .ok_or_else(|| past_step_rows(what, row, armed))?,
        };
        self.k
            .enqueue(gpu, w, bufs, (l, layer, self.n), (rule, tiered), io, sel)
    }

    /// Layer `l`'s card slots of a pass of `io.m` rows (module doc), the
    /// slots' places `sel` as the handoffs wrote them, column after column,
    /// into [`CardExperts::pass_pre`]. A pass of more rows than the load's
    /// buffers hold is refused by name.
    pub fn enqueue_pass(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        l: usize,
        rule: Act,
        io: &Io<'_>,
        sel: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let what = self.family.what;
        let layer = layer_of(what, &self.layers, l)?;
        let bufs = self.pass.as_mut().ok_or(GpuError::State {
            what,
            missing: "the buffers of a pass of several rows",
        })?;
        if io.m == 0 || io.m > bufs.cap() {
            return Err(GpuError::Shape {
                what,
                detail: format!("a pass of {} rows in buffers of {}", io.m, bufs.cap()),
            });
        }
        let tiered = self.tier.get(l).is_some_and(|&k| k > 0);
        self.k
            .enqueue(gpu, w, bufs, (l, layer, self.n), (rule, tiered), io, sel)
    }

    /// Layer `l`'s card slots over a prompt batch of `io.m` tokens (module
    /// doc): every slot's place from the slot map `map` in one launch, `ids`
    /// the router's picks, then the run, into [`CardBatch::pre`]. The batch's
    /// buffers hold at least `io.m` tokens.
    #[allow(
        clippy::too_many_arguments,
        reason = "one batch's inputs: the layer and its rule, the batch's rows and routing, the \
                      slot map and its row"
    )]
    pub fn enqueue_rows(
        &self,
        gpu: &Gpu,
        w: &Weights,
        cb: &mut CardBatch,
        l: usize,
        rule: Act,
        io: &Io<'_>,
        (ids, map, row_off): (&DeviceBuffer<u32>, &DeviceTensor<u32>, usize),
    ) -> Result<(), GpuError> {
        let layer = layer_of(self.family.what, &self.layers, l)?;
        if io.m == 0 || io.m > cb.bufs.cap() {
            return Err(GpuError::Shape {
                what: self.family.what,
                detail: format!("a batch of {} tokens in buffers of {}", io.m, cb.bufs.cap()),
            });
        }
        self.k.places.enqueue_places(
            gpu.stream(),
            &Places {
                ids,
                n: io.m * self.family.n_used,
                map: map.buf(),
                row_off,
                n_expert: self.family.n_expert,
            },
            gpu.layer_sink(l)?,
            &mut cb.sel,
        )?;
        let tiered = self.batch_tier_k(l) > 0;
        self.k.enqueue(
            gpu,
            w,
            &mut cb.bufs,
            (l, layer, self.n),
            (rule, tiered),
            io,
            &cb.sel,
        )?;
        self.collect_route(gpu, layer, io, ids, &cb.sel, &cb.bufs.leg)
    }

    /// [`CardExperts::enqueue_rows`] with the expert stream's ring `r` of
    /// layer `l` beside the card's stacks (a walk under `split`): the batch's
    /// normed rows in the GEMMs' form once; the card's slots, as the same
    /// route block over the card's stacks (the route table over the layer's
    /// `n_card` experts from the slot map's row at `row_off`, a slot the card
    /// does not hold in no tile; module doc), or under the imatrix collector
    /// the leg's `_sel` launches under the slot map's places; then the
    /// streamed experts' slots, one GEMM batch a landing batch of `r`
    /// ([`RingLayer::batches`]): the route table of the batch's map row (its
    /// experts at their ring slots, every other [`crate::hybrid::HOST`]), the
    /// engine stream's wait on the batch's copies, and the gate, up, SwiGLU
    /// under `rule` and down GEMMs over the half's stacks
    /// ([`card_leg::with_ring`], `RouteBlock`), each slot's down rows into the
    /// leg's rows beside the card's; then the card sum over the
    /// union row's places — the layer's `n_card` and the `r.n` streamed
    /// experts, a token's slots in slot order — plus the base into `cb`'s
    /// `pre`. A batch's GEMMs run while the copies of the batches after it
    /// land. The places share `cb`'s, each written after the run before it on
    /// the one stream. On a layer an expert tier holds experts of for the batch
    /// ([`CardExperts::batch_tier_k`]) the run ends
    /// at the union row's places: the slots' downs stay in the leg's rows for
    /// the layer's join ([`CardBatch::join`]), which sums them with the tier's
    /// rows over `n_card + r.n` places. Refused by name: a half holding more
    /// experts than its slots, a batch whose ring pass buffers were not armed
    /// ([`CardExperts::arm_ring`]) or were armed for a smaller half.
    pub fn enqueue_rows_ring(
        &self,
        (gpu, w, g32): (&Gpu, &Weights, &Gemm32Kernels),
        cb: &mut CardBatch,
        (l, rule): (usize, Act),
        io: &Io<'_>,
        (ids, map, row_off): (&DeviceBuffer<u32>, &DeviceTensor<u32>, usize),
        r: &RingLayer,
    ) -> Result<(), GpuError> {
        let what = self.family.what;
        let layer = layer_of(what, &self.layers, l)?;
        if io.m == 0 || io.m > cb.bufs.cap() {
            return Err(GpuError::Shape {
                what,
                detail: format!("a batch of {} tokens in buffers of {}", io.m, cb.bufs.cap()),
            });
        }
        let tiered = self.batch_tier_k(l) > 0;
        if r.n > r.half_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "layer {l}: a ring of {} experts in a half of {} slots",
                    r.n, r.half_slots
                ),
            ));
        }
        // Both read the slot map's row, where a slot the call borrowed still has its expert.
        if r.card_map.is_some() && (tiered || crate::imatrix::collector().is_some()) {
            return Err(GpuError::state(
                what,
                "a load with no expert tier and no importance collector, for a call that borrows slots",
            ));
        }
        let CardBatch {
            bufs,
            sel,
            ring,
            gemm,
            card_routes,
        } = cb;
        let rg = ring.as_mut().ok_or(GpuError::State {
            what,
            missing: "the ring pass's GEMM buffers (CardExperts::arm_ring at the stream's start)",
        })?;
        let routes = card_routes.as_mut().ok_or(GpuError::State {
            what,
            missing: "the card's route tables (CardExperts::arm_ring at the stream's start)",
        })?;
        rg.over(r.half_slots)?;
        let (stream, ctx) = (gpu.stream(), gpu.context());
        let fault = gpu.layer_sink(l)?;
        let (n_expert, n_used) = (self.family.n_expert, self.family.n_used);
        let n_slots = io.m * n_used;
        let places = |map: &DeviceBuffer<u32>, row_off: usize, sel: &mut DeviceBuffer<u32>| {
            self.k.places.enqueue_places(
                stream,
                &Places {
                    ids,
                    n: n_slots,
                    map,
                    row_off,
                    n_expert,
                },
                fault,
                sel,
            )
        };
        let stacks = LegStacks::of_arms(w, layer.names(), self.k.arms, STACK_ROLES)?;
        rg.enqueue_rows(gpu, g32, io.normed, io.m, fault)?;
        if crate::imatrix::collector().is_some() {
            places(map.buf(), row_off, &mut *sel)?;
            let card = LegRun {
                layer: l,
                stacks: &stacks,
                normed: io.normed,
                m: io.m,
                sel: &*sel,
                n_card: layer.n_card,
                rule,
            };
            self.k.leg.enqueue(gpu, &mut bufs.leg, &card, None)?;
            // The route's collector hooks read the card map's places, so they run before the
            // union rewrite below replaces them with the ring's.
            self.collect_route(gpu, layer, io, ids, sel, &bufs.leg)?;
        } else {
            self.enqueue_card_gemm(
                (gpu, g32),
                (&mut *rg, &mut *routes, gemm.as_ref(), bufs.leg.down_mut()),
                &stacks,
                (l, layer.n_card, rule),
                io,
                (ids, PlacesRow::of(r, map, row_off)),
            )?;
        }
        card_leg::with_ring(&stacks, layer.n_card, r, ctx, (self.ff, self.n), |blk| {
            for b in &r.batches {
                rg.enqueue_batch(
                    gpu,
                    (gemm.as_ref(), g32),
                    blk,
                    b,
                    (ids, n_slots, n_used, n_expert),
                    (bufs.leg.down_mut(), rule),
                    fault,
                )?;
            }
            Ok(())
        })?;
        r.with_union(ctx, n_expert, |union_map| places(union_map, 0, &mut *sel))?;
        if tiered {
            return Ok(());
        }
        let CardBufs { leg, acc, pre } = &mut *bufs;
        let sum = LegSum {
            w: io.weights,
            acc: &mut *acc,
        };
        let n_card = layer.n_card + r.n;
        self.k
            .leg
            .sum_rows(gpu, leg, &*sel, (l, io.m, n_card), sum)?;
        if !self.k.add_base {
            return Ok(());
        }
        gpu.elem()
            .enqueue_add(stream, acc, io.x1, io.m * self.n, pre)
    }
}

/// Where a batch reads the card's own places of a layer's experts.
#[derive(Clone, Copy)]
enum PlacesRow<'a> {
    /// The slot map from this word on.
    Map(&'a DeviceTensor<u32>, usize),
    /// The call's own row ([`RingLayer::card_map`]).
    Call(cuda_core::sys::CUdeviceptr),
}

impl<'a> PlacesRow<'a> {
    fn of(r: &RingLayer, map: &'a DeviceTensor<u32>, row_off: usize) -> PlacesRow<'a> {
        r.card_map
            .map_or(PlacesRow::Map(map, row_off), PlacesRow::Call)
    }
}

impl CardExperts {
    /// Layer `l`'s card slots over `io.m` tokens as one route block over the card's stacks
    /// `stacks` (`n_card` experts each): the route table of the layer's count from `routes`,
    /// filled from the router's picks `ids` through the row `places` (`n_expert` experts: a slot
    /// the card does not hold gets no tile and its rows stay as they were), then the gate, up, SwiGLU under `rule` and down GEMMs through `rg`'s buffers,
    /// whose rows [`RingGemm::enqueue_rows`] quantized from the batch's normed rows first, each
    /// slot's down row into its row of `down`. The leg's `_sel` launches write the same rows by
    /// the step's sum order; these are the GEMM's. Refused by name: a layer whose count `routes`
    /// holds no table of, a block the buffers' forms do not match, more slots than the buffers hold.
    fn enqueue_card_gemm(
        &self,
        (gpu, g32): (&Gpu, &Gemm32Kernels),
        (rg, routes, gemm, down): (
            &mut RingGemm,
            &mut RouteSet,
            Option<&GemmKernels>,
            &mut DeviceBuffer<f32>,
        ),
        stacks: &LegStacks<'_>,
        (l, n_card, rule): (usize, usize, Act),
        io: &Io<'_>,
        (ids, places): (&DeviceBuffer<u32>, PlacesRow<'_>),
    ) -> Result<(), GpuError> {
        let (n_used, n_expert) = (self.family.n_used, self.family.n_expert);
        let n_slots = io.m * n_used;
        let fault = gpu.layer_sink(l)?;
        let table = routes.of_mut(self.family.what, l, n_card)?;
        match places {
            PlacesRow::Call(row) => xstream::with_row(row, gpu.context(), n_expert, |row| {
                g32.enqueue_route_remap(gpu.stream(), ids, row, n_slots, &mut *table, fault)
            })?,
            PlacesRow::Map(map, row_off) => {
                let row = Window::<u32>::of(map.buf(), row_off * size_of::<u32>(), n_expert)?;
                g32.enqueue_route_remap(gpu.stream(), ids, &row, n_slots, &mut *table, fault)?;
            }
        }
        let blk = stacks.block(self.ff, self.n)?;
        rg.enqueue_over(
            gpu,
            (gemm, g32),
            &blk,
            (&*table, n_slots, n_used),
            (down, rule),
            fault,
        )
    }
}

impl CardKernels {
    /// The six launches (module doc) of layer `l` over `io.m` tokens, `layer`
    /// its card experts and `n` the model's width. On a `tiered` layer the
    /// card leg's four and no more: the slots' downs stay in the buffers for
    /// the layer's join, which sums them with the tier's rows.
    #[allow(
        clippy::too_many_arguments,
        reason = "one run's inputs: the weights, the buffers, the layer's shape and rule, the \
                      rows and their places"
    )]
    fn enqueue(
        &self,
        gpu: &Gpu,
        w: &Weights,
        bufs: &mut CardBufs,
        (l, layer, n): (usize, &CardLayer, usize),
        (rule, tiered): (Act, bool),
        io: &Io<'_>,
        sel: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let stacks = LegStacks::of_arms(w, layer.names(), self.arms, STACK_ROLES)?;
        let run = LegRun {
            layer: l,
            stacks: &stacks,
            normed: io.normed,
            m: io.m,
            sel,
            n_card: layer.n_card,
            rule,
        };
        let sum = (!tiered).then_some(LegSum {
            w: io.weights,
            acc: &mut bufs.acc,
        });
        self.leg.enqueue(gpu, &mut bufs.leg, &run, sum)?;
        if tiered || !self.add_base {
            return Ok(());
        }
        let stream = gpu.stream();
        gpu.elem()
            .enqueue_add(stream, &bufs.acc, io.x1, io.m * n, &mut bufs.pre)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::GgmlType;
    use gguf::write::{Layout, TensorDecl, Writer};
    use model::arch::models::{self, Mixer, Moe, Residual, Router, RouterNorm, Score};
    use model::placement::{
        Device, ExpertList, ExpertPart, Format, ModelTensor, ModelTensors, Role, RoutedRule, Row,
        Segment,
    };

    use crate::card_leg::tests::stack_bytes;
    use crate::host::leg_tier::LegTier;
    use crate::host::tier::{TierBlock, TierExperts, TierInput, TierIo, TierSet};
    use crate::hybrid::HOST;

    const N: usize = 256;
    const FF: usize = 256;
    const USED: usize = 8;
    const EXPERTS: usize = 16;
    const CARD: usize = 4;
    const CAP: usize = 3;
    const FAMILY: CardFamily = CardFamily {
        what: "mixed card wrapper",
        n_expert: EXPERTS,
        n_used: USED,
        stacks: model::arch::names::routed_stacks,
        program: Program::Qwen35Body,
    };

    fn layers(n: usize) -> Vec<LayerSpec> {
        vec![
            LayerSpec {
                mixer: Mixer::None,
                ffn: Ffn::Moe(Moe {
                    experts: EXPERTS as u32,
                    top_k: USED as u32,
                    expert_ff: FF as u32,
                    latent: None,
                    pre_exp_norm: false,
                    post_exp_norm: None,
                    sum_norm: false,
                    act: models::Act::SwiGlu { limit: None },
                    router: Router {
                        score: Score::Sigmoid,
                        bias: false,
                        norm: RouterNorm::SelectedSum,
                        scale: 1.0,
                        hash: false,
                        groups: None,
                    },
                    shared: None,
                }),
                residual: Residual::Plain,
                extras: Vec::new(),
            };
            n
        ]
    }

    fn tier_act(moe: &Moe) -> Result<Act, GpuError> {
        Ok(Act::SwigluClamp {
            limit: moe.act.swiglu_limit(),
        })
    }

    fn weights(gpu: &Gpu, triples: &[[GgmlType; 3]]) -> Weights {
        let mut decls = Vec::new();
        let mut data = Vec::new();
        let mut tensors = Vec::new();
        for (l, triple) in triples.iter().enumerate() {
            for (part, (name, &ty)) in (FAMILY.stacks)(l).into_iter().zip(triple).enumerate() {
                let (rows, k) = if part == 2 { (N, FF) } else { (FF, N) };
                let bytes = stack_bytes(ty, CARD * rows, k, 7 + (3 * l + part) as u64);
                tensors.push(ModelTensor {
                    name: name.clone(),
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty,
                    dims: vec![k as u64, rows as u64, CARD as u64],
                    file_bytes: bytes.len() as u64,
                    gathered_rows: None,
                });
                decls.push(TensorDecl {
                    name,
                    dims: vec![k as u64, rows as u64, CARD as u64],
                    type_id: ty.as_u32(),
                    nbytes: bytes.len() as u64,
                });
                data.push(bytes);
            }
        }
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "bloomery-mixed-wrappers-{}-{call}.gguf",
            std::process::id()
        ));
        let layout = Layout::new(&[], decls.clone()).expect("a layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("a file"));
        let mut writer = Writer::new(file, layout).expect("a writer");
        for (decl, bytes) in decls.iter().zip(data) {
            writer.tensor(&decl.name, &bytes).expect("a tensor");
        }
        writer.finish().expect("a finished file");
        let file = gguf::Split::open(&path).expect("the file");
        // IQ3_S has a selected expert row arm, not a generic device format.
        // Use the selected program's formats, not the generic type/role table.
        let model = ModelTensors {
            tensors,
            layers: triples.len(),
            experts: EXPERTS as u64,
            experts_used: USED as u64,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let RoutedRule::Leg { gate_up, down, .. } = accepts::routed_rule(FAMILY.program) else {
            panic!("the fixture family must select a card leg");
        };
        let rows = model
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let format = match ExpertPart::of_name(&t.name).expect("a routed part") {
                    ExpertPart::Gate | ExpertPart::Up => gate_up(t.ty),
                    ExpertPart::Down => down(t.ty),
                }
                .expect("the selected arm's format");
                let mut segment = Segment {
                    device: Device::Card(0),
                    format: Format::Card(format),
                    experts: Some(ExpertList::prefix(CARD as u64).expect("the card prefix")),
                    resident_bytes: 0,
                };
                segment.resident_bytes = segment
                    .buffer_bytes(t, model.experts_of(t))
                    .expect("the selected format's buffers")
                    .into_iter()
                    .sum();
                Row {
                    tensor: i,
                    segments: vec![segment],
                    read_bytes: t.file_bytes,
                    stage: 0,
                }
            })
            .collect::<Vec<_>>();
        let weights = Weights::load_rows(gpu.stream(), &file, &model, &rows, 0)
            .expect("resident expert stacks");
        std::fs::remove_file(path).expect("remove the fixture");
        weights
    }

    fn assert_bits(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite() && w.is_finite(), "lane {i}: {g} vs {w}");
            assert_eq!(g.to_bits(), w.to_bits(), "lane {i}: {g} vs {w}");
        }
    }

    /// Each real wrapper uses its resident layers' union, not a model-wide
    /// quant: both one-form loads and mixed loads conserve bytes and execute
    /// step, pass, batch and tier chunks as the same common leg. Host slots
    /// stay untouched on the tier, including a chunk's short final run.
    #[test]
    fn the_leg_buffers_hold_the_card_downs_forms() {
        let q8 = DownForms::of(DownAct::Q8Act);
        let b32 = DownForms::of(DownAct::Q8Blocks32);
        assert_eq!(card_downs(DownForms::NONE), q8);
        assert_eq!(card_downs(q8), q8);
        assert_eq!(card_downs(b32), b32);
        assert!(!card_downs(b32).holds(DownAct::Q8Act));
        let both = q8.with(DownAct::Q8Blocks32);
        assert_eq!(card_downs(both), both);
    }

    /// The ring pass's card slots run as the route block over the card's stacks
    /// ([`CardExperts::enqueue_card_gemm`], the table over the layer's `n_card` experts through
    /// the slot map's row): each card slot's down row within the GEMM's band of the row the leg's
    /// `_sel` launches write for it, a slot the card does not hold left as it was, and the armed
    /// buffers the ring pass's bytes plus the card's route tables'. The band is 2 % of the slot's
    /// largest down value: the GEMM sums in another order, and a SwiGLU value that lands on the
    /// other side of a q8_1 rounding boundary moves one code of 127.
    /// FAIL-first: filling the table with the raw ids (`GemmKernels::enqueue_route`) instead of
    /// through the map refuses the host slots' expert 15 past the card's four and writes NaN rows.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_ring_passes_card_slots_run_as_route_gemms() {
        use GgmlType::{IQ2_XXS, Q3_K, Q5_K, Q6_K, Q8_0};
        use model::arch::place_hybrid::ring_pass_bytes_in;
        const HALF: usize = 8;
        const SENTINEL: f32 = 1.0e30;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let g32 = Gemm32Kernels::load(gpu.context()).expect("the 32-value GEMM kernels");
        for triples in [
            vec![[Q5_K, Q5_K, Q6_K]; 2],
            vec![[Q5_K, Q5_K, Q8_0]; 2],
            vec![[IQ2_XXS, IQ2_XXS, Q3_K]; 2],
        ] {
            let w = weights(&gpu, &triples);
            let specs = layers(triples.len());
            let map = SlotMap::prefix(0..triples.len(), EXPERTS, CARD).expect("a map");
            let card = CardExperts::new(&gpu, &w, FAMILY, &specs, &map, (N, FF), CAP)
                .expect("the card wrapper");
            let mut batch = card.batch(&gpu, CAP).expect("the batch");
            let before = batch.bytes();
            card.arm_ring(&gpu, &mut batch, HALF)
                .expect("the ring pass's buffers");
            let forms = RingForms::of(triples[0][0], triples[0][2]).expect("route GEMM forms");
            assert_eq!(
                batch.bytes() - before,
                ring_pass_bytes_in(CAP, USED, N, FF, HALF, forms)
                    + RouteSet::bytes_at(CAP * USED, [CARD]),
            );
            let host_x: Vec<f32> = (0..CAP * N).map(|i| (i % 71) as f32 / 71.0 - 0.5).collect();
            let x = DeviceBuffer::from_host(stream, &host_x).expect("the rows");
            let x1 = DeviceBuffer::from_host(stream, &vec![0.0f32; CAP * N]).expect("the base");
            let route = DeviceBuffer::from_host(stream, &[0.125f32; CAP * USED]).expect("weights");
            let held = |i: usize| i % USED == USED - 1;
            let ids: Vec<u32> = (0..CAP * USED)
                .map(|i| {
                    if held(i) {
                        (EXPERTS - 1) as u32
                    } else {
                        (i % CARD) as u32
                    }
                })
                .collect();
            let ids = DeviceBuffer::from_host(stream, &ids).expect("the ids");
            let places = DeviceTensor::upload(stream, &map.stage_view(), triples.len(), EXPERTS)
                .expect("the map's card view");
            let rule = Act::SwigluClamp { limit: 0.0 };
            for (l, tys) in triples.iter().enumerate() {
                let names = (FAMILY.stacks)(l);
                let stacks = LegStacks::of_arms(
                    &w,
                    names.each_ref().map(String::as_str),
                    accepts::leg_arms(FAMILY.program).expect("the selected arms"),
                    STACK_ROLES,
                )
                .expect("the stacks");
                for m in [1, CAP] {
                    let io = Io {
                        normed: &x,
                        weights: &route,
                        x1: &x1,
                        m,
                    };
                    card.enqueue_rows(
                        &gpu,
                        &w,
                        &mut batch,
                        l,
                        rule,
                        &io,
                        (&ids, &places, l * EXPERTS),
                    )
                    .expect("the leg's rows");
                    let want = batch
                        .bufs
                        .leg
                        .down()
                        .to_host_vec(stream)
                        .expect("the leg's rows");
                    let mut down = DeviceBuffer::from_host(stream, &vec![SENTINEL; CAP * USED * N])
                        .expect("the output rows");
                    let CardBatch {
                        ring,
                        card_routes,
                        gemm,
                        ..
                    } = &mut batch;
                    let rg = ring.as_mut().expect("the armed ring pass");
                    rg.enqueue_rows(&gpu, &g32, &x, m, gpu.layer_sink(l).expect("a sink"))
                        .expect("the rows' form");
                    card.enqueue_card_gemm(
                        (&gpu, &g32),
                        (
                            rg,
                            card_routes.as_mut().expect("the card's tables"),
                            gemm.as_ref(),
                            &mut down,
                        ),
                        &stacks,
                        (l, CARD, rule),
                        &io,
                        (&ids, PlacesRow::Map(&places, l * EXPERTS)),
                    )
                    .expect("the card slots as route GEMMs");
                    let got = down.to_host_vec(stream).expect("the GEMM's rows");
                    for s in 0..m * USED {
                        let (g, r) = (&got[s * N..(s + 1) * N], &want[s * N..(s + 1) * N]);
                        if held(s) {
                            assert!(
                                g.iter().all(|&v| v == SENTINEL),
                                "{tys:?} slot {s}: host slot written"
                            );
                            continue;
                        }
                        let band = 0.02 * r.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                        assert!(band > 0.0, "{tys:?} slot {s}: a zero reference row");
                        for (i, (&gv, &wv)) in g.iter().zip(r).enumerate() {
                            assert!(
                                gv.is_finite() && (gv - wv).abs() <= band,
                                "{tys:?} layer {l} m {m} slot {s} lane {i}: {gv} vs {wv} (band {band})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_mixed_card_and_tier_wrappers_conserve_forms_and_rows() {
        use GgmlType::{IQ2_XXS, IQ3_S, IQ4_XS, Q3_K, Q5_K, Q6_K, Q8_0};
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let leg = CardLeg::load(&gpu).expect("the reference leg");
        for triples in [
            vec![[IQ3_S, IQ3_S, Q5_K], [IQ4_XS; 3]],
            vec![[Q5_K, Q5_K, Q8_0]],
            vec![[Q5_K, Q5_K, Q6_K]],
            vec![[IQ2_XXS, IQ2_XXS, Q3_K]],
            vec![
                [IQ3_S, IQ3_S, Q5_K],
                [Q5_K, Q5_K, Q8_0],
                [Q5_K, Q5_K, Q6_K],
                [IQ4_XS; 3],
            ],
        ] {
            let w = weights(&gpu, &triples);
            let specs = layers(triples.len());
            let map = SlotMap::prefix(0..triples.len(), EXPERTS, CARD).expect("a map");
            let mut card = CardExperts::new(&gpu, &w, FAMILY, &specs, &map, (N, FF), CAP)
                .expect("the card wrapper");
            let mut batch = card.batch(&gpu, CAP).expect("the batch");
            assert_eq!(card.batch_bytes(CAP), batch.bytes());
            let forms = triples.iter().fold(DownForms::NONE, |forms, tys| {
                forms.with(kernels::down(tys[2]).expect("a down").1)
            });
            let counted = |cap| {
                kernels::leg_bytes(cap as u64, USED as u64, N as u64, FF as u64, forms) as usize
            };
            assert_eq!(
                card.bytes(),
                counted(1) + counted(CAP) + 2 * size_of::<f32>() * (1 + CAP) * N,
            );
            assert_eq!(
                batch.bytes(),
                counted(CAP) + 2 * size_of::<f32>() * CAP * N + size_of::<u32>() * CAP * USED,
            );
            let shape = FAMILY.shape(N, FF, 2);
            let set = TierSet::new(
                0..triples.len(),
                EXPERTS,
                vec![(0..CARD as u32).collect(); triples.len()],
            )
            .expect("the tier set");
            let mut tier = LegTier::new(&gpu, &specs, &set, &w, shape, FAMILY.program, |moe| {
                Ok(Act::SwigluClamp {
                    limit: moe.act.swiglu_limit(),
                })
            })
            .expect("the tier wrapper");
            assert_eq!(tier.block_bytes(), counted(shape.cap));
            let host_x: Vec<f32> = (0..CAP * N).map(|i| (i % 71) as f32 / 71.0 - 0.5).collect();
            let x = DeviceBuffer::from_host(stream, &host_x).expect("the rows");
            let base: Vec<f32> = (0..CAP * N).map(|i| (i % 13) as f32 * 0.125).collect();
            let x1 = DeviceBuffer::from_host(stream, &base).expect("the base");
            let route = DeviceBuffer::from_host(stream, &[0.125f32; CAP * USED]).expect("weights");
            let host_sel: Vec<u32> = (0..CAP * USED)
                .map(|i| {
                    if i % USED == USED - 1 {
                        HOST
                    } else {
                        (i % CARD) as u32
                    }
                })
                .collect();
            let sel = DeviceBuffer::from_host(stream, &host_sel).expect("the places");
            let ids = DeviceBuffer::from_host(
                stream,
                &host_sel
                    .iter()
                    .map(|&s| if s == HOST { (EXPERTS - 1) as u32 } else { s })
                    .collect::<Vec<_>>(),
            )
            .expect("the ids");
            let places = DeviceTensor::upload(stream, &map.stage_view(), triples.len(), EXPERTS)
                .expect("the map's card view");
            let act = crate::Q8Act::with_tier_cols(stream, CAP, N).expect("the tier block's form");
            for (l, tys) in triples.iter().enumerate() {
                let names = (FAMILY.stacks)(l);
                let stacks = LegStacks::of_arms(
                    &w,
                    names.each_ref().map(String::as_str),
                    accepts::leg_arms(FAMILY.program).expect("the selected arms"),
                    STACK_ROLES,
                )
                .expect("the reference stacks");
                let mut reference = LegBufs::for_down(
                    stream,
                    FAMILY.shape(N, FF, CAP),
                    kernels::down(tys[2]).expect("a down").1,
                )
                .expect("the reference buffers");
                let mut acc = DeviceBuffer::zeroed(stream, CAP * N).expect("the reference sum");
                for m in [1, CAP] {
                    let io = Io {
                        normed: &x,
                        weights: &route,
                        x1: &x1,
                        m,
                    };
                    let rule = Act::SwigluClamp { limit: 0.0 };
                    leg.enqueue(
                        &gpu,
                        &mut reference,
                        &LegRun {
                            layer: l,
                            stacks: &stacks,
                            normed: &x,
                            m,
                            sel: &sel,
                            n_card: CARD,
                            rule,
                        },
                        Some(LegSum {
                            w: &route,
                            acc: &mut acc,
                        }),
                    )
                    .expect("the reference");
                    let sums = acc.to_host_vec(stream).expect("the reference sums");
                    let want: Vec<f32> = sums[..m * N]
                        .iter()
                        .zip(&base)
                        .map(|(&a, &b)| a + b)
                        .collect();
                    let got = if m == 1 {
                        card.enqueue_step(&gpu, &w, l, rule, &io, &sel)
                            .expect("step");
                        card.pre()
                    } else {
                        card.enqueue_pass(&gpu, &w, l, rule, &io, &sel)
                            .expect("pass");
                        card.pass_pre().expect("pass output")
                    };
                    assert_bits(&got.to_host_vec(stream).expect("output")[..m * N], &want);
                    card.enqueue_rows(
                        &gpu,
                        &w,
                        &mut batch,
                        l,
                        rule,
                        &io,
                        (&ids, &places, l * EXPERTS),
                    )
                    .expect("batch");
                    assert_bits(
                        &batch.pre().to_host_vec(stream).expect("batch output")[..m * N],
                        &want,
                    );
                    let mut down =
                        DeviceBuffer::from_host(stream, &vec![1.0e30f32; CAP * USED * N])
                            .expect("the tier output");
                    if m == 1 {
                        tier.enqueue_layer(
                            &gpu,
                            &w,
                            l,
                            TierIo {
                                act: TierInput::F32(&x),
                                sel: &sel,
                                rows: &mut down,
                                cols: m,
                            },
                        )
                        .expect("tier step");
                    } else {
                        tier.enqueue_block(
                            &gpu,
                            &w,
                            l,
                            TierBlock {
                                x: &x,
                                act: &act,
                                sel: &sel,
                                cols: m,
                                down: &mut down,
                            },
                        )
                        .expect("tier chunks");
                    }
                    let got = down.to_host_vec(stream).expect("tier output");
                    let want = reference
                        .down()
                        .to_host_vec(stream)
                        .expect("reference rows");
                    for (s, &place) in host_sel[..m * USED].iter().enumerate() {
                        if place == HOST {
                            assert!(got[s * N..(s + 1) * N].iter().all(|&v| v == 1.0e30));
                        } else {
                            assert_bits(&got[s * N..(s + 1) * N], &want[s * N..(s + 1) * N]);
                        }
                    }
                }
            }
            assert!(gpu.take_fault().expect("the fault word").is_none());
        }
        let set = TierSet::new(0..1, EXPERTS, vec![Vec::new()]).expect("an empty tier");
        let shape = FAMILY.shape(N, FF, 2);
        let idle = LegTier::new(
            &gpu,
            &layers(1),
            &set,
            &Weights::default(),
            shape,
            FAMILY.program,
            tier_act,
        )
        .expect("a configured tier need not hold an expert");
        assert_eq!(
            idle.block_bytes(),
            kernels::leg_bytes(
                shape.cap as u64,
                USED as u64,
                N as u64,
                FF as u64,
                DownForms::NONE,
            ) as usize,
            "an empty tier has no down-activation allocation",
        );
        let triple = [IQ3_S, Q5_K, Q8_0];
        let program = Program::Qwen35Body;
        let w = weights(&gpu, &[triple]);
        let specs = layers(1);
        let map = SlotMap::prefix(0..1, EXPERTS, CARD).expect("a map");
        let family = CardFamily { program, ..FAMILY };
        assert!(
            matches!(
                CardExperts::new(&gpu, &w, family, &specs, &map, (N, FF), CAP),
                Err(GpuError::Tensor { .. }),
            ),
            "{program:?}: {triple:?}"
        );
        let set =
            TierSet::new(0..1, EXPERTS, vec![(0..CARD as u32).collect()]).expect("a tier set");
        assert!(
            matches!(
                LegTier::new(
                    &gpu,
                    &specs,
                    &set,
                    &w,
                    family.shape(N, FF, 2),
                    program,
                    |moe| Ok(Act::SwigluClamp {
                        limit: moe.act.swiglu_limit()
                    }),
                ),
                Err(GpuError::Tensor { .. }),
            ),
            "{program:?}: {triple:?}"
        );
    }
}
