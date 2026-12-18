//! A Mistral 5 file's placement inputs: the family's half of the path from the file's header to
//! a plan. The description and the tensors' roles are [`super::spec::read`]'s; the plan is the
//! common hybrid plan over them (`place_hybrid::PlanInputs`) for the Mistral 5 body
//! (`crates/gpu-mistral5`, `Program::Mistral5Body`): the trunk, the head and the stores on the
//! stage card, each `E` block's routed stacks split between the card (an id prefix as far as the
//! budget holds them, in the common relu² leg's MXFP4 form) and the host tier, the token embedding
//! on the host (a row a token, gathered). The body walks a prompt by its step, so the inputs state
//! no prompt reserve; it serves no NVMe tier and hangs no expert tier card.

use gguf::Split;

use super::hparams::Hparams;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::PlacementError;

/// The body's plan inputs: the common hybrid plan over the description, carrying the file's
/// hyperparameters for the body.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The card bytes a placed load makes beside the plan's terms and the mixers' state, which the plan
/// reserves (`PlanInputs::prompt_reserve`) and the body refuses a load past: the block program's
/// rows at one row a pass (the prompt walks as steps), the embedding row, the placed side's slot map
/// and places, and the host boundary. [derived] an upper bound: the program's one-row buffers and
/// the leg's ten slots of 4096 are well under 16 MiB, the slot map 40 x 512 words; a load past it is
/// refused with the bytes it made (`bloomery_gpu::model::refuse_reserve_past`).
pub const PLACED_RESERVE: u64 = 64 << 20;

/// The plan inputs of `split` (a checkpoint folder's located header or a GGUF): the description,
/// the roles and the host's room as [`place_hybrid::PlanInputs::new`] reads it.
pub fn plan_inputs(split: &Split) -> Result<PlanInputs, PlacementError> {
    let read = super::spec::read(split)?;
    let hp = Hparams::read(split)?;
    Ok(PlanInputs::new("mistral5", hp, read.tensors, read.spec)?
        .with_prompt_reserve(PLACED_RESERVE))
}
