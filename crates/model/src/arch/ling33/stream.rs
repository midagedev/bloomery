//! The card bytes a Ling 3.3 load keeps for its prompt calls' expert stream (`BLOOMERY_XSTREAM=split`):
//! the common rule ([`place_hybrid::plan_ring_last`]) over the file's routed stacks from
//! [`STREAM_HALF_SLOTS`] slots a half, beside the ring pass's route GEMM buffers at [`PROMPT_ROWS`] rows
//! in the forms the stacks read. A plan that streams reserves them ([`PlanInputs::with_stream`]).

use super::batch::PROMPT_ROWS;
use super::hparams::Hparams;
use super::place::PlanInputs;
use crate::arch::names::routed_stacks;
use crate::arch::place_hybrid::{
    self, RingPass, StreamRing, ring_forms_planned, stream_slot_bytes,
};
use crate::moe::{UNION_TAIL_MAX_COLS, UnionScratch};
use crate::placement::{PlacementError, Plan};

/// The slots of each half of the expert stream's ring a streaming plan keeps room for: 64 of 512
/// experts, 128 card experts' room for the two halves.
pub const STREAM_HALF_SLOTS: u64 = 64;

/// The facts the one ring rule takes ([`StreamRing`]): the floor [`STREAM_HALF_SLOTS`], a slot the
/// widest layer's three stacks per expert ([`stream_slot_bytes`]) and the ring pass's route GEMM
/// buffers at [`PROMPT_ROWS`] rows in the forms [`ring_forms_planned`] reads off the routed stacks.
/// Refused by name as the rule refuses.
pub fn stream_ring(inputs: &PlanInputs) -> Result<StreamRing, PlacementError> {
    let hp = &inputs.hp;
    Ok(StreamRing {
        floor: STREAM_HALF_SLOTS,
        slot: stream_slot_bytes(&inputs.model, routed_stacks, hp.experts.n_expert as u64)?,
        pass: RingPass {
            rows: PROMPT_ROWS,
            n_used: hp.experts.n_used,
            n: hp.n_embd,
            ff: hp.experts.ff,
            forms: ring_forms_planned(&inputs.model, routed_stacks),
        },
    })
}

/// The route GEMM buffers of a prompt pass that reads every expert of a layer from one copy of it: the
/// ring's pass over a half of the whole layer.
pub fn bulk_pass_bytes(inputs: &PlanInputs) -> Result<u64, PlacementError> {
    Ok(stream_ring(inputs)?.pass_bytes(inputs.hp.experts.n_expert as u64))
}

/// The lane that copies whole layers stages them in pinned host memory, [`BULK_STAGE_GROUPS`] groups of
/// this many experts.
pub const BULK_STAGE_GROUP: usize = 8;
/// The groups the lane's staging holds at once.
pub const BULK_STAGE_GROUPS: usize = 6;

/// The host bytes that lane pins for the load's life, by the widest layer's experts.
pub fn bulk_host_bytes(inputs: &PlanInputs) -> Result<u64, PlacementError> {
    let expert = stream_slot_bytes(
        &inputs.model,
        routed_stacks,
        inputs.hp.experts.n_expert as u64,
    )?;
    Ok(expert.saturating_mul((BULK_STAGE_GROUP * BULK_STAGE_GROUPS) as u64))
}

/// The most ids of a walk of whole layers that shares each layer's experts with the host, where a walk
/// that copies them all takes the same time [derived: 6.7 s each at 200 us an expert on the lane; the
/// sitting of `BLOOMERY_BULK_SHARE` sets it].
pub const BULK_SHARE_MOST: usize = 6_144;
/// The rows of such a walk one union of the host sums: the widest union, which reads an expert's weights
/// once for all of them.
pub const BULK_SHARE_ROWS: usize = UNION_TAIL_MAX_COLS;
/// The host experts a row the union's slabs have room for, of the 8 it picks: a walk of
/// [`BULK_SHARE_ROWS`] leaves the host one a row [derived], and a union past its room is cut.
pub const BULK_SHARE_SLOTS: usize = 2;

/// What sharing takes for walks of up to `units` units: the card bytes of each unit's picks and weights
/// and of the split's places, and the host's pinned rows and union slabs.
#[must_use]
pub fn bulk_share_bytes(hp: &Hparams, units: usize) -> (u64, u64) {
    let (n, ff, used) = (hp.n_embd, hp.experts.ff, hp.experts.n_used);
    let picks = units * PROMPT_ROWS * 2 * used * size_of::<u32>();
    let places = 3 * hp.experts.n_expert * size_of::<u32>();
    let unions = BULK_SHARE_MOST.div_ceil(BULK_SHARE_ROWS);
    // Each row's activation, its sum, and its picks with their weights.
    let rows = unions * BULK_SHARE_ROWS * size_of::<f32>() * (2 * n + 2 * used);
    let slots = UnionScratch::tail_slots(BULK_SHARE_ROWS, BULK_SHARE_SLOTS, used);
    let slabs = UnionScratch::slab_bytes(n, ff, BULK_SHARE_ROWS, slots);
    ((picks + places) as u64, (rows + slabs) as u64)
}

/// The card bytes the stream's ring buffers may take on `plan`'s stage card
/// ([`place_hybrid::planned_room_cap`]), the cap the body gives the ring: 0 for a plan that counts no
/// ring term.
#[must_use]
pub fn stream_room_cap(plan: &Plan<'_>, inputs: &PlanInputs) -> u64 {
    place_hybrid::planned_room_cap(plan, inputs)
}

impl PlanInputs {
    /// `self` for a load whose prompt calls stream their host experts (`BLOOMERY_XSTREAM=split`): the
    /// prompt reserve grows by the ring at its floor and its pass's buffers ([`PlanInputs::streaming`]),
    /// so the ring finds its room on a card the plan otherwise fills with experts. Refused by name as
    /// [`stream_ring`] refuses.
    pub fn with_stream(self) -> Result<PlanInputs, PlacementError> {
        let ring = stream_ring(&self)?;
        Ok(self.streaming(ring))
    }
}
