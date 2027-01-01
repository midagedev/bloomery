//! A Mistral 5 file's placement inputs: the family's half of the path from the file's header to
//! a plan. The description and the tensors' roles are [`super::spec::read`]'s; the plan is the
//! common hybrid plan over them (`place_hybrid::PlanInputs`) for the Mistral 5 body
//! (`crates/gpu-mistral5`, `Program::Mistral5Body`): the trunk, the head and the stores on the
//! stage card, each `E` block's routed stacks split between the card (an id prefix as far as the
//! budget holds them, in the common relu² leg's form of their type) and the host tier, the token embedding
//! on the host (a row a token, gathered). The body runs a prompt as passes of up to its pass rows
//! (one row walks it as steps), so the inputs reserve the pass's rows ([`placed_reserve`]) and the
//! indexer's score rows a position ([`PASS_SCORE_ROW`]). The body's host run is the common one, so
//! the plan pages the host experts a short room cannot hold through the NVMe tier
//! ([`place_hybrid::PlanInputs::with_nvme_tier`]); it hangs no expert tier card.
//!
//! The family ships the Nano's router rank and card slots by block ([`ship`]): where the levers name
//! neither, a load of the Nano keeps each block's hottest experts on the card instead of the id
//! prefix, and more of them in the blocks whose picks change more.

use std::collections::BTreeSet;
use std::sync::Arc;

use gguf::{GgmlType, Split};

use super::hparams::Hparams;
use crate::arch::place_hybrid;
pub use crate::arch::place_hybrid::PlaceError;
use crate::placement::{ExpertRank, ModelTensors, PlacementError, PlanLevers, Role};

/// The body's plan inputs: the common hybrid plan over the description, carrying the file's
/// hyperparameters for the body.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The card bytes a placed load makes beside the plan's terms and the mixers' state at one row a
/// pass (the step's): the block program's one-row buffers, the embedding row, the placed side's
/// slot map and places, and the host boundary. [derived] an upper bound: the program's one-row
/// buffers and the leg's ten slots are well under 16 MiB ([`pass_row_bytes`]), the slot map a word
/// an expert of every block; a
/// load past it is refused with the bytes it made (`bloomery_gpu::model::refuse_reserve_past`).
pub const PLACED_RESERVE: u64 = 64 << 20;

/// The steps [`pass_row_bytes`] and [`draft_buffers`] round to.
const ROW_STEP: u64 = 512 << 10;
const DRAFT_STEP: u64 = 16 << 20;

/// The card bytes a pass row makes beside the context's score row ([`PASS_SCORE_ROW`]): the body's
/// buffers that grow with the pass's rows, summed over `hp`'s widths, an eighth on top, in steps of
/// 512 KiB [derived from `crates/gpu-mistral5`]. In f32 words a row:
///
/// - the block program: the streams, seven hidden rows, the hidden and the activation of the wider
///   feed-forward block, three latent rows, the router's logits, the picks and their weights;
/// - the card leg's slots: each its hidden values, those and the latent row in the route-GEMM's q8
///   form (5/16 of a word a value with its scales and sums), its down row;
/// - the mixers: the wider of the GDP and the attention projection, the GDP channels and gates, two
///   output rows, the attention's q, k, v and output, the indexer's rows, codes, histogram and
///   list, and the listed flash's partials (32 segments a head of 256 values and a max/sum pair),
///   the largest term;
/// - the embedding row and the hosted pass's latent sum.
///
/// The Nano's widths give 1.5 MiB, the Flash's 3 MiB. The rounding and the eighth also hold the
/// quantized rows of a file whose sites read them, of the 274 KiB they leave at the Nano's widths: its
/// dense sites' at most 107 KiB a row (`bloomery_gpu::joined`: the q8 forms of 28,928 values and one
/// joined run of 18,432 rows), its i-quant experts' 27 KiB (`Relu2Gemm`'s 128-value forms beside the
/// 32-value ones counted above). Their forms for the few rows of a verify, a set each for the card's
/// stream and the row stream, are at most 4.2 MiB of [`PLACED_RESERVE`] in the published files
/// (`crates/model/tests/gsq_forms.rs`). A load past the reserve is refused with the bytes it made.
#[must_use]
pub fn pass_row_bytes(hp: &Hparams) -> u64 {
    let (d, m, g, a) = (hp.n_embd, &hp.moe, &hp.gdp, &hp.attn);
    let ix = &a.indexer;
    let ff = hp.dense_ff.max(m.shared_ff);
    let block = (hp.wide.streams + 7) * d + 2 * ff + 3 * m.latent + m.n_expert + 2 * m.top_k;
    let q8 = |n: usize| n * 5 / 16;
    let leg = m.top_k * (m.ff + 2 * q8(m.ff) + m.latent) + 2 * q8(m.latent);
    let keys = g.n_qk_heads * g.qk_dim * (1 + g.steps);
    let values = g.n_v_heads * g.v_dim;
    let gates = g.n_v_heads * (1 + g.steps);
    let channels = keys + values * g.steps;
    let att = a.n_head * a.head_dim;
    let proj = (channels + values + gates).max(att + 2 * a.head_dim);
    let index = d + 2 * ix.dim + ix.n_head * (3 + ix.dim + ix.dim / 4) + 1024 + ix.top_k;
    let partials = a.n_head * 32 * (a.head_dim + 2);
    let mixers = proj + channels + gates + 2 * values + 2 * att + 2 * a.head_dim + index + partials;
    let words = block + leg + mixers + d + m.latent;
    (words as u64 * 4 * 9 / 8).next_multiple_of(ROW_STEP)
}

/// The indexer's score row of a pass's rows, bytes a position of the context a pass row: one f32
/// (`IndexerFp8Scratch`'s scores, `[rows][positions]`).
pub const PASS_SCORE_ROW: u64 = 4;

/// The reserve of a load of `hp` with passes of up to `rows` rows ([`PLACED_RESERVE`] at one row,
/// plus [`pass_row_bytes`] a row past it); the context's score rows are the plan's position scratch
/// ([`plan_inputs`]).
#[must_use]
pub fn placed_reserve(hp: &Hparams, rows: usize) -> u64 {
    PLACED_RESERVE + pass_row_bytes(hp) * (rows.max(1) as u64 - 1)
}

/// The plan inputs of `split` (a checkpoint folder's located header or a GGUF) for a load with
/// passes of up to `rows` rows: the description, the roles and the host's room as
/// [`place_hybrid::PlanInputs::new`] reads it, the pass's reserve and its score rows.
pub fn plan_inputs(split: &Split, rows: usize) -> Result<PlanInputs, PlacementError> {
    let read = super::spec::read(split)?;
    let hp = Hparams::read(split)?;
    let reserve = placed_reserve(&hp, rows);
    Ok(PlanInputs::new("mistral5", hp, read.tensors, read.spec)?
        .with_prompt_reserve(reserve)
        .with_position_scratch(PASS_SCORE_ROW * rows.max(1) as u64)
        .with_nvme_tier())
}

/// Rows a pass of the next-token draft takes at most: the prompt's draft rows run in chunks of it,
/// a window's refresh and steps at most a verify's rows.
pub const DRAFT_ROWS: usize = 64;

/// The draft's card bytes a position of the context: its attention's q8_0 K and V planes (2 x
/// (256 codes + 8 f16 scales) = 544 B), its index key (33 words, 132 B) and its indexer's score
/// row at [`DRAFT_ROWS`] rows (64 x 4 B = 256 B): 932 B [derived from `crates/gpu-mistral5`'s
/// mixer at 2026-12-18], rounded up.
pub const DRAFT_POS_BYTES: u64 = 1024;

/// The draft's card bytes beside its weights and its position terms, upper bound [derived]: its
/// block program's and mixer's rows at [`DRAFT_ROWS`] rows ([`pass_row_bytes`] a row), its input
/// rows (embedding, hidden, the eh_proj pack and output: five hidden rows a row) and its one-row
/// head (a vocabulary of f32 logits), in steps of 16 MiB: 112 MiB at the Nano's widths. A load past
/// it is refused with the bytes it made.
#[must_use]
pub fn draft_buffers(hp: &Hparams) -> u64 {
    let inputs = 5 * DRAFT_ROWS * hp.n_embd * 4;
    let head = hp.n_vocab * 4;
    (DRAFT_ROWS as u64 * pass_row_bytes(hp) + (inputs + head) as u64).next_multiple_of(DRAFT_STEP)
}

/// The card bytes a verify head of one row holds beside the vocabulary's f32 logits: its input and
/// output rows and the argmax words, under 64 KiB [derived].
const HEAD_ROW_EXTRA: u64 = 64 << 10;

/// The plan inputs of `split` for a load with passes of up to `rows` rows that drafts with the
/// file's next-token block and verifies up to `verify_rows` rows: [`plan_inputs`] and the draft's
/// terms ([`add_draft`]).
pub fn plan_inputs_drafted(
    split: &Split,
    rows: usize,
    verify_rows: usize,
) -> Result<PlanInputs, PlacementError> {
    let mut inputs = plan_inputs(split, rows)?;
    add_draft(&mut inputs, rows, verify_rows)?;
    Ok(inputs)
}

/// The draft's terms added to `inputs` ([`plan_inputs`] at passes of `rows` rows) for a load that
/// drafts with the file's next-token block and verifies up to `verify_rows` rows: the reserve grows
/// by the block's tensors as the card holds them (the file's bytes, a BF16 router gate's twice: the
/// card widens it to f32), [`draft_buffers`], each GDP block's row states for `verify_rows - 1`
/// rows and the verify heads of 2 ..= `verify_rows` rows; the position scratch by
/// [`DRAFT_POS_BYTES`]. Refused by name: a file with no next-token block, a verify of under two
/// rows.
pub fn add_draft(
    inputs: &mut PlanInputs,
    rows: usize,
    verify_rows: usize,
) -> Result<(), PlacementError> {
    let hp = &inputs.hp;
    let refuse = |detail: String| PlacementError::Tensor {
        name: "mistral5 draft".to_owned(),
        detail,
    };
    if hp.n_nextn != 1 || verify_rows < 2 {
        return Err(refuse(format!(
            "a draft over {} next-token blocks verifying {verify_rows} rows: the draft is the \
             file's one next-token block, a verify two rows or more",
            hp.n_nextn
        )));
    }
    let prefix = format!("blk.{}.", hp.n_trunk);
    let gate = super::names::block_tensor(hp.n_trunk, super::names::FFN_GATE_INP);
    let weights: u64 = inputs
        .model
        .tensors
        .iter()
        .filter(|t| t.name.starts_with(&prefix))
        .map(|t| {
            if t.name == gate && t.ty == GgmlType::BF16 {
                2 * t.file_bytes
            } else {
                t.file_bytes
            }
        })
        .sum();
    if weights == 0 {
        return Err(refuse(format!(
            "no tensor of the next-token block {prefix}* in the file's table"
        )));
    }
    let gdp_blocks = hp
        .layout
        .blocks()
        .iter()
        .filter(|b| b.mixer == super::spec::Mixer::Gdp)
        .count() as u64;
    let g = &hp.gdp;
    let row_state = (g.n_v_heads * g.v_dim * g.qk_dim * 4) as u64;
    let row_states = gdp_blocks * row_state * (verify_rows as u64 - 1);
    let head_rows: u64 = (2..=verify_rows as u64).sum();
    let heads = head_rows * (hp.n_vocab as u64 * 4 + HEAD_ROW_EXTRA);
    let reserve = placed_reserve(hp, rows) + weights + draft_buffers(hp) + row_states + heads;
    let scratch = PASS_SCORE_ROW * rows.max(1) as u64 + DRAFT_POS_BYTES;
    *inputs = inputs
        .clone()
        .with_prompt_reserve(reserve)
        .with_position_scratch(scratch);
    Ok(())
}

/// The most drafts a window takes when nothing names a depth; the walk's stop ends most windows before it
/// (`gpu-mistral5`'s `walk::SURE`). PIN(2026-12-23): 3 (`docs/cards/m5dec-depth.card`, the RTX 5090). It was 2
/// (2026-12-18, `docs/cards/m5mtp2-*.card`) while every window took all its drafts and a third cost more than it kept.
pub const DEFAULT_DRAFT_DEPTH: usize = 3;

/// The most drafts a window takes: a verify of eight rows, the most `Body::verify` takes.
pub const MAX_DRAFT_DEPTH: usize = 7;

/// What a run's draft words refuse ([`draft_depth`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftRefusal {
    /// A depth outside `1 ..= MAX_DRAFT_DEPTH`.
    Depth(usize),
    /// A depth asked beside `BLOOMERY_DRAFT=off`.
    DepthBesideOff(usize),
    /// Drafts asked (`BLOOMERY_DRAFT=mtp` or a depth) and no draft file found.
    NoFile,
}

impl std::fmt::Display for DraftRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DraftRefusal::Depth(k) => {
                write!(f, "{k} drafts a window: 1 ..= {MAX_DRAFT_DEPTH}")
            }
            DraftRefusal::DepthBesideOff(k) => {
                write!(
                    f,
                    "{k} drafts a window beside BLOOMERY_DRAFT=off, which drafts none"
                )
            }
            DraftRefusal::NoFile => f.write_str(
                "drafts asked, and the next-token block's draft file is not there (write it with \
                 --write-draft)",
            ),
        }
    }
}

impl std::error::Error for DraftRefusal {}

/// The drafts a window takes for `BLOOMERY_DRAFT` (`word`, `mtp` or `off`; the caller refuses
/// the other words by name) and a depth the run asked for (`asked`): `None` is the plain path.
/// `off` is plain. `mtp` or a depth drafts, `asked` or [`DEFAULT_DRAFT_DEPTH`] a window, and is
/// refused with no draft file (`file_found`). Neither drafts at the default depth where the file
/// is found and runs plain steps where it is not.
///
/// # Errors
///
/// [`DraftRefusal`] naming the depth or the missing file.
pub fn draft_depth(
    word: Option<bloomery_levers::DraftWord>,
    asked: Option<usize>,
    file_found: bool,
) -> Result<Option<usize>, DraftRefusal> {
    use bloomery_levers::DraftWord;
    if let Some(k) = asked {
        if !(1..=MAX_DRAFT_DEPTH).contains(&k) {
            return Err(DraftRefusal::Depth(k));
        }
        if word == Some(DraftWord::Off) {
            return Err(DraftRefusal::DepthBesideOff(k));
        }
    }
    if word == Some(DraftWord::Off) {
        return Ok(None);
    }
    if word == Some(DraftWord::Mtp) || asked.is_some() {
        if !file_found {
            return Err(DraftRefusal::NoFile);
        }
        return Ok(Some(asked.unwrap_or(DEFAULT_DRAFT_DEPTH)));
    }
    Ok(file_found.then_some(DEFAULT_DRAFT_DEPTH))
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

/// The Nano's card slots by routed block, in block order, as shares of the even one. Its first six
/// routed blocks spread their picks over more experts than the rest, so an even share misses there
/// and idles elsewhere. Fitted on the router picks of 32 texts (Korean, Japanese, French, English,
/// code, JSON, math, chat; none of them a bench text) by `tools/ref/router-rank.py slots`: each
/// block's misses at every slot count under a least-recently-used replay from the shipped rank, the
/// slots dealt one by one to the block that saves most. [derived] Fitted on one half of the texts and
/// read on the other, a step's misses at 261 slots a block fall from 16.8 to 9.3 (the halves the other
/// way: 15.5 to 9.1), where the read half's own best fit gives 9.2 (9.0): the shares are the model's,
/// not a text's.
pub const NANO_SLOTS: [f64; 28] = [
    1.877, 1.912, 1.881, 1.724, 1.824, 1.602, 1.100, 0.847, 1.215, 0.667, 0.697, 0.628, 0.847,
    0.728, 0.966, 0.467, 0.831, 0.602, 1.019, 0.789, 0.778, 0.548, 0.663, 0.605, 0.686, 0.736,
    0.785, 0.977,
];

/// Give `levers` what the family ships for the Nano where they name nothing: the router rank
/// ([`shipped_rank`]) and the card slots by block ([`NANO_SLOTS`]). Another model of the family keeps
/// `levers` as they are; `BLOOMERY_NL_WEIGHTS` goes before the slots, as before any layer weights.
pub fn ship(model: &ModelTensors, levers: &mut PlanLevers) -> Result<(), PlacementError> {
    let Some(rank) = shipped_rank(model)? else {
        return Ok(());
    };
    if levers.layer_weights.is_none() {
        let mut of = vec![0.0; model.layers];
        for (l, share) in rank.layers().zip(NANO_SLOTS) {
            of[l] = share;
        }
        levers.layer_weights = Some(of.into());
    }
    if levers.expert_rank.is_none() {
        levers.expert_rank = Some(Arc::new(rank));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::hparams::{Attn, Gdp, Indexer, Moe, Wide};
    use super::super::moe::BiasSpace;
    use super::super::spec::Layout;
    use super::*;

    /// The two releases' widths: hidden, attention heads, indexer heads, GDP heads, expert width, latent width.
    fn widths(d: usize, heads: [usize; 3], ff: usize, latent: usize) -> Hparams {
        Hparams {
            n_layer: 1,
            n_trunk: 1,
            n_nextn: 0,
            n_embd: d,
            n_ctx: 1 << 20,
            n_vocab: 262_144,
            rms_eps: 1e-5,
            layout: Layout::parse("M").unwrap(),
            gdp: Gdp {
                n_qk_heads: heads[2],
                n_v_heads: heads[2],
                qk_dim: 128,
                v_dim: 64,
                conv_kernel: 4,
                steps: 3,
                decay_floor: None,
            },
            attn: Attn {
                n_head: heads[0],
                n_kv: 1,
                head_dim: 256,
                fp8_kv_cache: true,
                indexer: Indexer {
                    n_head: heads[1],
                    dim: 128,
                    top_k: 2048,
                    eps: 1e-6,
                    fp8: true,
                },
            },
            dense_ff: 4 * d,
            clamp_scale: 16.0,
            moe: Moe {
                n_expert: 512,
                top_k: 10,
                ff,
                latent,
                shared_ff: ff,
                routed_scale: 3.16,
                bias_space: BiasSpace::Score,
            },
            wide: Wide {
                streams: 3,
                fp32: false,
            },
            logits_fp32: true,
            mtp: None,
        }
    }

    /// The reserves at the two releases' widths: the Nano's 1.5 MiB a pass row and 112 MiB of draft rows, the Flash's 3 MiB
    /// and 208 MiB. Mutant: the partials at 16 heads whatever the header names leaves the Flash at 2.5 MiB.
    #[test]
    fn the_reserves_follow_the_widths() {
        let nano = widths(3072, [16, 4, 24], 4096, 768);
        let flash = widths(5632, [32, 8, 40], 7168, 1536);
        assert_eq!(pass_row_bytes(&nano), 3 << 19);
        assert_eq!(draft_buffers(&nano), 112 << 20);
        assert_eq!(pass_row_bytes(&flash), 3 << 20);
        assert_eq!(draft_buffers(&flash), 208 << 20);
        assert_eq!(placed_reserve(&nano, 1), PLACED_RESERVE);
        assert_eq!(placed_reserve(&flash, 3), PLACED_RESERVE + (6 << 20));
    }

    /// `draft_depth`: off is plain, a depth or `mtp` drafts and needs the file, neither drafts at the default depth where
    /// the file is found, a depth is in `1 ..= MAX_DRAFT_DEPTH`.
    #[test]
    fn the_draft_words_resolve_to_a_depth_or_the_plain_path() {
        use bloomery_levers::DraftWord::{Mtp, Off};
        let d = DEFAULT_DRAFT_DEPTH;
        assert!((1..=MAX_DRAFT_DEPTH).contains(&d));
        assert_eq!(
            draft_depth(None, None, true),
            Ok(Some(d)),
            "unset, file found"
        );
        assert_eq!(
            draft_depth(None, None, false),
            Ok(None),
            "unset, no file: plain"
        );
        assert_eq!(
            draft_depth(Some(Off), None, true),
            Ok(None),
            "off with the file there"
        );
        assert_eq!(draft_depth(Some(Off), None, false), Ok(None));
        assert_eq!(draft_depth(Some(Mtp), None, true), Ok(Some(d)));
        assert_eq!(
            draft_depth(Some(Mtp), None, false),
            Err(DraftRefusal::NoFile)
        );
        assert_eq!(draft_depth(Some(Mtp), Some(3), true), Ok(Some(3)));
        assert_eq!(draft_depth(None, Some(1), true), Ok(Some(1)));
        assert_eq!(draft_depth(None, Some(1), false), Err(DraftRefusal::NoFile));
        assert_eq!(
            draft_depth(Some(Off), Some(2), true),
            Err(DraftRefusal::DepthBesideOff(2))
        );
        for bad in [0, MAX_DRAFT_DEPTH + 1] {
            assert_eq!(
                draft_depth(None, Some(bad), true),
                Err(DraftRefusal::Depth(bad))
            );
        }
        assert_eq!(
            draft_depth(Some(Off), Some(0), true),
            Err(DraftRefusal::Depth(0))
        );
    }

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
            dense_slab: None,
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

    /// The shipped slots sit on the Nano's routed blocks and average the even share; levers that
    /// name a rank or weights keep them, and another model takes neither. Mutant: the shares dealt
    /// to blocks 0 to 27 instead of the routed ones leaves block 37 at none.
    #[test]
    fn the_shipped_slots_go_to_the_nanos_routed_blocks() {
        let rank = ExpertRank::parse(NANO_RANK_NAME, NANO_RANK).unwrap();
        let nano: Vec<usize> = rank.layers().collect();
        let model = routed(&nano, 512);
        let mut levers = PlanLevers::default();
        ship(&model, &mut levers).unwrap();
        let w = levers.layer_weights.clone().unwrap();
        assert_eq!(w.len(), model.layers);
        for (l, w) in w.iter().enumerate() {
            assert_eq!(*w > 0.0, nano.contains(&l), "block {l}");
        }
        assert_eq!((w[nano[0]], w[nano[27]]), (NANO_SLOTS[0], NANO_SLOTS[27]));
        let mean = NANO_SLOTS.iter().sum::<f64>() / 28.0;
        assert!((mean - 1.0).abs() < 1e-3, "mean share {mean}");
        assert!(levers.expert_rank.is_some());

        let mut named = PlanLevers {
            layer_weights: Some(vec![1.0; model.layers].into()),
            ..PlanLevers::default()
        };
        ship(&model, &mut named).unwrap();
        assert_eq!(
            named.layer_weights.as_deref(),
            Some(&vec![1.0; model.layers][..])
        );
        let mut other = PlanLevers::default();
        ship(&routed(&[3], 512), &mut other).unwrap();
        assert!(other.layer_weights.is_none() && other.expert_rank.is_none());
    }
}
