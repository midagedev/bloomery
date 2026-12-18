//! A Mistral 5 file's placement inputs: the family's half of the path from the file's header to
//! a plan. The description and the tensors' roles are [`super::spec::read`]'s; the plan is the
//! common hybrid plan over them (`place_hybrid::PlanInputs`) for the Mistral 5 body
//! (`crates/gpu-mistral5`, `Program::Mistral5Body`): the trunk, the head and the stores on the
//! stage card, each `E` block's routed stacks split between the card (an id prefix as far as the
//! budget holds them, in the common relu² leg's MXFP4 form) and the host tier, the token embedding
//! on the host (a row a token, gathered). The body runs a prompt as passes of up to its pass rows
//! (one row walks it as steps), so the inputs reserve the pass's rows ([`placed_reserve`]) and the
//! indexer's score rows a position ([`PASS_SCORE_ROW`]). The body's host run is the common one, so
//! the plan pages the host experts a short room cannot hold through the NVMe tier
//! ([`place_hybrid::PlanInputs::with_nvme_tier`]); it hangs no expert tier card.
//!
//! The family ships the Nano's router rank ([`shipped_rank`]): where no rank is named, a load of
//! the Nano keeps each block's hottest experts on the card instead of the id prefix.

use std::collections::BTreeSet;

use gguf::Split;

use super::hparams::Hparams;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::{ExpertRank, ModelTensors, PlacementError, Role};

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
/// 4,096 f32, its q8 and the down rows), the mixers' rows 175.5 KiB (the GDP projection 18,528, its
/// channels 7,680 and gates, the attention's q, k, v, lists and output), the listed flash partials
/// 516 KiB (16 heads x 32 segments x 256 f32, and their max/sum pairs), the indexer's codes and
/// histogram ~9 KiB, the hosted pass's sums and places 3.1 KiB and the embedding row 12 KiB:
/// ~1.17 MiB; rounded up to 1.5 MiB. A load past the reserve is refused with the bytes it made.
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
        .with_position_scratch(PASS_SCORE_ROW * rows.max(1) as u64)
        .with_nvme_tier())
}

/// The Nano's router rank as shipped: each of its 28 routed blocks' 512 experts, hottest first, by
/// the router picks of 29 prompts (17,606 positions; `tools/ref/router-rank.py`'s file form). On the
/// bench text, a prompt its 28-prompt sibling had not seen, the sibling took the RTX 5090's placed
/// decode from 96.2 to 110.3 tok/s @ n=128, p32, ctx 4608 (the m5mtp-rank sitting, 2026-12-18: 3
/// and 4 clean arms, pairs +11.0, +19.0 and +15.3 %).
pub const NANO_RANK: &str = include_str!("nano-router-rank.tsv");

/// The name the shipped rank carries in a plan's record (`expert_rank`).
pub const NANO_RANK_NAME: &str = "shipped:mistral5/nano-router-rank.tsv";

/// The shipped rank ([`NANO_RANK`]) when it orders exactly `model`'s routed layers over their
/// experts (the Nano); `None` for another model of the family, whose order stays the id prefix. A
/// shipped file that is not a rank is refused by name.
pub fn shipped_rank(model: &ModelTensors) -> Result<Option<ExpertRank>, PlacementError> {
    let rank = ExpertRank::parse(NANO_RANK_NAME, NANO_RANK)?;
    let routed: BTreeSet<usize> = model
        .tensors
        .iter()
        .filter(|t| t.role == Role::RoutedExperts)
        .filter_map(|t| t.layer)
        .collect();
    let fits = rank.layers().eq(routed.iter().copied())
        && routed.iter().all(|&l| {
            rank.ranked(l)
                .is_some_and(|ids| ids.len() as u64 == model.layer_experts(l))
        });
    Ok(fits.then_some(rank))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped rank parses: 28 routed blocks of 512 ids, the blocks the Nano's pattern routes.
    #[test]
    fn the_shipped_rank_orders_the_nanos_routed_blocks() {
        let rank = ExpertRank::parse(NANO_RANK_NAME, NANO_RANK).unwrap();
        let layers: Vec<usize> = rank.layers().collect();
        assert_eq!(layers.len(), 28, "{layers:?}");
        for l in layers {
            assert_eq!(rank.ranked(l).unwrap().len(), 512, "block {l}");
        }
        assert_eq!(rank.positions(), 17_606);
    }

    /// A model of `layers` routed blocks of `experts` experts each, one stack a block.
    fn routed(layers: &[usize], experts: u64) -> ModelTensors {
        ModelTensors {
            tensors: layers
                .iter()
                .map(|&l| crate::placement::ModelTensor {
                    name: format!("blk.{l}.ffn_up_exps.weight"),
                    shard: 0,
                    layer: Some(l),
                    role: Role::RoutedExperts,
                    ty: gguf::GgmlType::MXFP4,
                    dims: vec![3072, 2560, experts],
                    file_bytes: 0,
                    gathered_rows: None,
                })
                .collect(),
            layers: 41,
            experts,
            experts_used: 10,
            bf16_words: |_| false,
        }
    }

    /// The Nano's routed blocks take the shipped rank; a block set or an expert count of another
    /// model takes none (its order stays the id prefix). Mutant: `fits` always true hands the rank
    /// to the one-block model.
    #[test]
    fn the_shipped_rank_goes_to_the_nano_alone() {
        let rank = ExpertRank::parse(NANO_RANK_NAME, NANO_RANK).unwrap();
        let nano: Vec<usize> = rank.layers().collect();
        let got = shipped_rank(&routed(&nano, 512)).unwrap();
        assert_eq!(got.as_ref().map(ExpertRank::path), Some(NANO_RANK_NAME));
        assert!(shipped_rank(&routed(&nano[..27], 512)).unwrap().is_none());
        assert!(shipped_rank(&routed(&[3], 512)).unwrap().is_none());
        assert!(shipped_rank(&routed(&nano, 256)).unwrap().is_none());
    }
}
