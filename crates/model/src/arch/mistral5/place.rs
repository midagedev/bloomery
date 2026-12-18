//! A Mistral 5 file's placement inputs: the family's half of the path from the file's header to
//! a plan. The description and the tensors' roles are [`super::spec::read`]'s; the plan is the
//! common hybrid plan over them (`place_hybrid::PlanInputs`) for the Mistral 5 body
//! (`crates/gpu-mistral5`, `Program::Mistral5Body`): the trunk, the head and the stores on the
//! stage card, each `E` block's routed stacks split between the card (an id prefix as far as the
//! budget holds them, in the common relu² leg's MXFP4 form) and the host tier, the token embedding
//! on the host (a row a token, gathered). The body runs a prompt as passes of up to its pass rows
//! (one row walks it as steps), so the inputs reserve the pass's rows ([`placed_reserve`]) and the
//! indexer's score rows a position ([`PASS_SCORE_ROW`]); it serves no NVMe tier and hangs no expert
//! tier card.

use gguf::Split;

use super::hparams::Hparams;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::PlacementError;

/// The body's plan inputs: the common hybrid plan over the description, carrying the file's
/// hyperparameters for the body.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The card bytes a placed load makes beside the plan's terms and the mixers' state at one row a
/// pass (the step's): the block program's one-row buffers, the embedding row, the placed side's
/// slot map and places, and the host boundary. [derived] an upper bound: the program's one-row
/// buffers and the leg's ten slots of 4096 are well under 16 MiB, the slot map 40 x 512 words; a
/// load past it is refused with the bytes it made (`bloomery_gpu::model::refuse_reserve_past`).
pub const PLACED_RESERVE: u64 = 64 << 20;

/// The card bytes a pass row makes beside the context's score row ([`PASS_SCORE_ROW`]), summed over
/// the body's buffers that grow with the pass's rows, in bytes a row [derived from
/// `crates/gpu-mistral5` at 2026-12-18]: the block program's rows 232.5 KiB (streams 3 x 3,072,
/// seven 3,072-wide rows, the dense FFN's hidden and activation 2 x 12,288, three latent rows, the
/// router's 512 logits, ten ids and weights; f32), the card leg's ten slots ~246 KiB (`h` 10 x
/// 4,096 f32, its q8 and the down rows) and its route-GEMM form's ~52 KiB (the ten slots' 4,096
/// values in the GEMM's q8 form, the row's 768 in it, the route's ids and slot lists), the
/// mixers' rows 175.5 KiB (the GDP projection 18,528, its
/// channels 7,680 and gates, the attention's q, k, v, lists and output), the listed flash partials
/// 516 KiB (16 heads x 32 segments x 256 f32, and their max/sum pairs), the indexer's codes and
/// histogram ~9 KiB, the hosted pass's sums and places 3.1 KiB and the embedding row 12 KiB:
/// ~1.22 MiB; rounded up to 1.5 MiB. A load past the reserve is refused with the bytes it made.
pub const PASS_ROW_BYTES: u64 = 3 << 19;

/// The indexer's score row of a pass's rows, bytes a position of the context a pass row: one f32
/// (`IndexerFp8Scratch`'s scores, `[rows][positions]`).
pub const PASS_SCORE_ROW: u64 = 4;

/// The reserve of a load with passes of up to `rows` rows ([`PLACED_RESERVE`] at one row, plus
/// [`PASS_ROW_BYTES`] a row past it); the context's score rows are the plan's position scratch
/// ([`plan_inputs`]).
#[must_use]
pub fn placed_reserve(rows: usize) -> u64 {
    PLACED_RESERVE + PASS_ROW_BYTES * (rows.max(1) as u64 - 1)
}

/// The plan inputs of `split` (a checkpoint folder's located header or a GGUF) for a load with
/// passes of up to `rows` rows: the description, the roles and the host's room as
/// [`place_hybrid::PlanInputs::new`] reads it, the pass's reserve and its score rows.
pub fn plan_inputs(split: &Split, rows: usize) -> Result<PlanInputs, PlacementError> {
    let read = super::spec::read(split)?;
    let hp = Hparams::read(split)?;
    Ok(PlanInputs::new("mistral5", hp, read.tensors, read.spec)?
        .with_prompt_reserve(placed_reserve(rows))
        .with_position_scratch(PASS_SCORE_ROW * rows.max(1) as u64))
}
