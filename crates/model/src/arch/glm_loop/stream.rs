//! The card bytes a GLM-5.4 load keeps for its prompt calls' expert stream (`BLOOMERY_XSTREAM=split`):
//! the common rule ([`place_hybrid::plan_ring_last`]) over the file's routed stacks from
//! [`STREAM_HALF_SLOTS`] slots a half, beside the ring pass's route GEMM buffers at [`PROMPT_ROWS`] rows
//! in the forms the stacks read. A plan that streams reserves them ([`PlanInputs::with_stream`]).

use super::place::{PROMPT_ROWS, PlanInputs};
use crate::arch::names::routed_stacks;
use crate::arch::place_hybrid::{
    self, RingPass, StreamRing, ring_forms_planned, stream_slot_bytes,
};
use crate::placement::{PlacementError, Plan};

/// The slots of each half of the expert stream's ring a streaming plan keeps room for. The two halves
/// take 128 card experts' room, 4.6 % of a step's rate (`docs/cards/glm54-bulk-cross.card`); a half of 128
/// shortens a prompt of 4,126 ids further and takes 128 more (`docs/cards/glm54-prompt-ring.card`).
pub const STREAM_HALF_SLOTS: u64 = 64;

/// The facts the one ring rule takes ([`StreamRing`]): the floor [`STREAM_HALF_SLOTS`], a slot the
/// widest layer's three stacks per expert ([`stream_slot_bytes`]) and the ring pass's route GEMM
/// buffers at [`PROMPT_ROWS`] rows in the forms [`ring_forms_planned`] reads off the routed stacks.
/// Refused by name as the rule refuses.
pub fn stream_ring(inputs: &PlanInputs) -> Result<StreamRing, PlacementError> {
    let hp = &inputs.hp;
    Ok(StreamRing {
        floor: STREAM_HALF_SLOTS,
        slot: stream_slot_bytes(&inputs.model, routed_stacks, hp.n_expert as u64)?,
        pass: RingPass {
            rows: PROMPT_ROWS,
            n_used: hp.n_used,
            n: hp.n_embd,
            ff: hp.expert_ff,
            forms: ring_forms_planned(&inputs.model, routed_stacks),
        },
    })
}

/// The route GEMM buffers of a prompt pass that reads every expert of a layer from one copy of it: the
/// ring's pass over a half of the whole layer.
pub fn bulk_pass_bytes(inputs: &PlanInputs) -> Result<u64, PlacementError> {
    Ok(stream_ring(inputs)?.pass_bytes(inputs.hp.n_expert as u64))
}

/// The lane that copies whole layers stages them in pinned host memory, [`BULK_STAGE_GROUPS`] groups of
/// this many experts, 95 MB of this family's each.
pub const BULK_STAGE_GROUP: usize = 8;
/// The groups the lane's staging holds at once.
pub const BULK_STAGE_GROUPS: usize = 6;

/// The host bytes that lane pins for the load's life, by the widest layer's experts.
pub fn bulk_host_bytes(inputs: &PlanInputs) -> Result<u64, PlacementError> {
    let expert = stream_slot_bytes(&inputs.model, routed_stacks, inputs.hp.n_expert as u64)?;
    Ok(expert.saturating_mul((BULK_STAGE_GROUP * BULK_STAGE_GROUPS) as u64))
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
