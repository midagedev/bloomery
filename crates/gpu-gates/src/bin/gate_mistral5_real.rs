//! GPU gate for the whole Mistral 5 Nano placed on one card and the host (`crates/gpu-mistral5`, [`Body::open_placed`])
//! against the reference's served-path taps of the real model (`/models/NemoChonk-Nano-95B-A7B-Preview`, bf16 streams, MXFP8
//! activations), frozen as the refset set `ref_mistral5_fit_real` of the family `taps-mistral5-real`: a load holds the
//! delta-product matrices as MXFP8, and the reference multiplies by the values it rounded so itself. No live tree
//! is read. The
//! real tier only: the recipe passes the folder, which opens through the front door as `generate_mistral5 --placed` opens
//! it: its header holds each routed stack in place as the folder stores it (MXFP4_ROWS planes, split between the card and
//! the host without a copy of the folder) and its part source makes the card's bytes. A `.gguf` path (a folder written as
//! one file) opens as a split.
//!
//! The plan is the workstation's at [`CTX`] positions (the card's id prefix of each routed block, the rest on the host). The
//! taps a placed load arms ([`Body::arm_taps`]) are copies inside the captured step, so every pass below is the serving
//! path's step. Each prompt (p8, p64, p300) runs as steps and four steps feed the reference's ids, in two arms:
//!
//! - `free`: the card's router picks. The streams after each of the 72 sublayers and what each wrote, the final hidden row,
//!   the logits (cosine, max |delta|, top-1 where the reference's gap allows, top-20 overlap), and each `E` block's routes on
//!   the pass's last row where the reference's margin is above the noise. The greedy ids are the reference's, all 15.
//! - `forced`: the reference's picks and weights written over the router's at every row (teacher-forced routes), so each
//!   `E` update is the two tiers' arithmetic alone.
//!
//! Taps put the step on one stream (their copies are ordered there), so the serving step is read first, with none armed:
//! p64's walk on two streams against the tapped walk's logits, bit for bit, and its graph: the nodes beside the longest
//! path are each `E` block's shorter side, and one node ends it (`split_graph`). Mutant: the branch forgotten in place of
//! its join in the GDP blocks, whose shorter side it is, so that the span stands and the ends do not.
//!
//! Then the graph against the eager step (p8, bit for bit); p8's prompt against the acts-off taps (the arithmetic with the
//! reference's activation rounding out); and split invariance: the same prompts at two smaller card shares
//! (`card_experts_cap` 28 x 128, 25 %, and 0) and at the plan's share ordered by the family's shipped router rank
//! (`model::arch::mistral5::place::ship`, the order and the slots by block generate_mistral5 takes by default) give the plan's greedy ids
//! and its logits within a band, free and (the two shares) with p8's routes forced so that each `E` block's first two slots
//! name its last card expert and its first host expert. The ranked plan has no such boundary: its arm runs the forced arm
//! against the reference's taps instead (the forced bands, whichever tier holds each expert). Its boundary arm, run once
//! (2026-12-18, chonk-mtp's report), read 0.316 / 0.320 / 0.254 / 0.212 / 0.209 against the shares' 0.25 band.
//!
//! The prompt pass: each prompt as the load's pass (units of [`PASS_ROWS`] through the host tier's batch port,
//! [`Body::prompt`]) and four steps after it against the prompt as steps (the first GDP blocks' recurrent states within a band,
//! greedy ids equal, p8's logits bit for bit, the others' distance printed), and p300's pass at the two smaller card shares (at 0
//! every routed slot is the host union's) against the plan's steps. Its FAIL-first: the GDP state zeroed inside p300, at the first unit's boundary
//! and at three quarters, turns the state clause red.
//!
//! The shipped default (`admit`): a load of the plan as `generate_mistral5 --placed` opens it with its levers unset
//! (`shared/mistral5_levers.rs`: the residency machine at the family's serving word, `quick-p0-s2`, and the prompt stream's `admit`,
//! which moves the host experts a unit's rows route to at least 16 times into the card's stacks for the call). Each
//! prompt as the load's pass and four steps after it, against the plan's steps (the pass arm's clauses) and against the
//! reference's logits in the free arm's criteria (cosine, max |delta|, top-1, top 20, the greedy ids); the plain pass's
//! distance to the reference prints beside it as information. Its premise: the calls admitted experts. A moved expert's
//! slots run in the card's rounding where the plain pass ran them in the host's, so the ids may part from the plain
//! load's after many steps (card rounding, not damage): these clauses say whether the logits stay in the bands.
//!
//! The bulk prompt ([`Body::arm_bulk`] at `on`, which a serving load takes for a prompt of [`BULK_LIMITS`]' least length):
//! each prompt as one bulk pass of one chunk and of chunks of 64 rows ([`BULK_ARMS`]), a pass of any length, on a load of the
//! other levers unset with the next-token draft armed. The pass and four steps after it against the plan's steps (the pass
//! arm's clauses) and against the reference's logits in the free arm's criteria, the max |delta| in a band of its own (its
//! FAIL-first: the reference's planted defects), and the draft's depths off its last row against the reference's in the draft
//! arm's bands. Its premise: the passes left experts on the host, copied some and skipped some.
//! Then the lengths `on` takes ([`LONG_IDS`], the taps' ids run on), under the family's own limits, against the small
//! passes of the same load: the KL divergence of the last row, and its greedy id where the small passes' top-1 gap is over
//! [`LONG_GAP`]; the [`LONG_STEPS`] steps after it, fed the small passes' ids, by the same KL; and the longest once more as
//! two passes and a rest of small ones ([`REST_LIMITS`]). Over the 24
//! lengths of [`spread_ids`] also the median of that KL and the count of equal greedy ids; over [`EDGE_IDS`], every one
//! of two chunks or three, the largest KL, with the median of every length that holds a chunk's edge printed. Every one of
//! these prompts starts from the load's card set (`from_seed`).
//!
//! The next-token draft after them ([`judge_drafts`]): the median KL of its rows at depths 1 to [`MTP_K`] over every length
//! ([`DRAFT_KL`]), and the value rows of its cache against the small passes', the median row of each length and the median
//! of the rows that end a chunk ([`DRAFT_ROW`]). One row's KL is printed and not judged: the small passes alone, on another
//! card set, move it by 2.7. FAIL-first: every row of the draft paired with its own id turns the seven red; the chunk's last
//! row alone paired with its own id turns only the rows that end a chunk red.
//!
//! `bulk_unset_is_on`, on that load: the lever unset arms the bulk prompt and says so with the bytes it holds and borrows; a
//! prompt one id under [`BULK_LIMITS`]' least length copies nothing and reads the row it reads under `off`, bit for bit, and
//! one of that length copies. Last, the slots every loan gave back, a way back a stack may not cut short, a copy that fails behind its block's last one, and a loan
//! that stops part-way at its second lender (`shared/mistral5_loan.rs`).
//!
//! [`BULK_LIMITS`]: bloomery_gpu_mistral5::body::bulk::BULK_LIMITS
//!
//! `gate_mistral5_real <file>.gguf gguf` runs that arm alone on a published quantized file with its next-token file beside
//! it: the taps' ids, none of their values, since the file's weights are not the reference's. Its small passes read an
//! expert by the route GEMM's `_sel` pair, its bulk passes by strips of the grouped GEMM. The bands are the folder's: they
//! were read on its weights, and no run on a published file has set or confirmed them.
//!
//! Drafts: p64's greedy walk of 32 ids as verifies of 2, 4 and 8 rows ([`Body::verify`]: the last id and `k` drafts, the
//! walk's own next ids with some made wrong on a fixed pattern), each taken back to the rows it earned
//! ([`GpuModel::rollback`]), against the walk as steps: the ids equal and the step after them bit for bit (a verify of at
//! most eight rows is the steps' arithmetic, as p8's pass) (`mistral5_taps::drafted_clauses`). Its FAIL-first: the
//! take-back's row-state copy skipped turns that step red. Those run on a load with taps armed, which walks a verify
//! eagerly; the same clauses run first on the load before its taps (`draft_captured_p64_…`), as the captured verifies of 2
//! and 4 to 8 rows that serving runs. A second arming of the verifies is refused by name.
//!
//! The next-token draft (`Body::arm_draft`, `Body::draft`, the file's `blk.40`): a load of its own whose plan reserves the
//! block (`model::arch::mistral5::place::plan_inputs_drafted`), the block read in place from the folder's own files
//! (`draft::draft_source`). Each prompt as the load's pass, then the draft's depths 1..=3 off its last row and the
//! trunk's first id against the reference's (`ref_mistral5_fit_mtp`, `tools/ref/mistral5/dump_mtp.py`): the output row's cosine,
//! the logits' max |delta|, the drafted id where the reference's gap allows. p300's greedy walk of [`MTP_WALK`] ids as the
//! draft's windows of k = 1, 2, 3 drafts against the walk as steps: the ids equal, the step after them bit for bit, and the k = 3
//! walk's drafts kept at depths 1 and 2 above floors. Its FAIL-first (`draft::Mutant`): each draft row reading the readout row
//! of the position before, the input pack's norms dropped (depth 1 red), a step past the first reading the trunk's row again
//! (depth 2 red).
//!
//! The draft where experts move (`resident_windows`): a drafted load with the levers unset walks the same ids as the draft's
//! windows. Each verify ends as one residency boundary of exactly the rows its take-back kept, made ahead under the next
//! window's first draft; experts moved over the walk; the step after it is the unmoved load's within the split band.
//!
//! The twin: a further drafted load whose block is read from the draft file the recipe's `tools/ref/mistral5/draft-file.sh`
//! gives (`generate_mistral5 --write-draft`, the same tensors made once and written), against the folder's in place: p300's
//! draft output rows and logits at depths 1..=3 and the k = 2 window walk's ids, windows kept, acceptance and next step, each
//! bit for bit equal. Its FAIL-first: the twin with the input pack's norms dropped must read unequal.
//!
//! The words: the load's dense matrices are the ones a user's load holds, six-bit where the build's card reads them
//! (`model_file::ask`) against the taps over the same (`ref_mistral5_fit6_*`), else eight-bit (`ref_mistral5_fit_*`); the
//! third argument, `six` or `eight`, names them. Under six-bit ones a further load holds the eight-bit words, `BLOOMERY_MXFP6=off`'s,
//! to p8's taps over them (`ref_mistral5_fit_real`), free and forced, its clauses named `eight_…`. That a load holds the words it
//! asked for is its distance to each words' taps (`…words_nearer_…`): the bands take either words against the other's taps.
//!
//! The stored arm: a load of the folder with every BF16 matrix in its own words (`model_hf::arch::mistral5::Stored`) against
//! the taps over them (`ref_mistral5_real`): p8's prompt and steps, free and forced, in the bands above, its clauses named
//! `stored_…`. What no fit touches is held there to the checkpoint itself.
//!
//! FAIL-first: the reference with one defect each (`ref_mistral5_fit_mut_*`: the MXFP4 nibbles swapped, the shortcut read after
//! the mixer, one Householder step, no retention) must turn a clause red, and so must a host tier that returns zeros (the
//! host's slots unrun, [`Body::cut_host_slots`]). A route sent to the wrong tier (the join reading the card's row for the
//! first host expert, `n_card` taken inclusive in `latent_sum_norm_hsum`) turns the boundary split clauses red; it was run
//! once as a source mutant (2026-12-18, the round's report), not here.

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_taps.rs"]
mod mistral5_taps;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_drafts.rs"]
mod mistral5_drafts;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_mtp.rs"]
mod mistral5_mtp;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_loan.rs"]
mod mistral5_loan;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_levers.rs"]
mod mistral5_levers;

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("gate_mistral5_real needs the mistral5 and hf features");
    std::process::exit(2);
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
mod gate {
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::draft::DraftHead;
    use bloomery_gpu::flash_gqa::HEAD_256;
    use bloomery_gpu::folder::{Folder, Model};
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::{GateError, checks_failed};
    use bloomery_gpu_mistral5::body::Body;
    use bloomery_gpu_mistral5::body::bulk::BULK_LIMITS;
    use bloomery_gpu_mistral5::body::placed::TapRead;
    use bloomery_gpu_mistral5::lin::GEMV_COLS;
    use bloomery_gpu_mistral5::moe::N_USED;
    use model::arch::mistral5::hparams::Hparams;
    use model::arch::mistral5::spec::{Ffn, Mixer};
    use model::placement::{PlanLevers, workstation};
    use model_hf::arch::mistral5::{Checkpoint, Stored};
    use model_hf::folder::{self, Ask};
    use refset::arch::mistral5::{self as taps, Prompt, TapSet};
    use refset::family::Family;
    use runtime::bulk::BulkLimits;
    use std::collections::BTreeSet;
    use std::path::Path;
    use std::time::Instant;

    use super::gate_card;
    use super::mistral5_drafts::{Greedy, greedy_steps};
    use super::mistral5_levers;
    use super::mistral5_loan::{from_seed, loan_clauses, seed_experts};
    use super::mistral5_mtp::{Acceptance, greedy_mtp};
    use super::mistral5_taps::{
        Checks, bits, cosine, drafted_clauses, judge_drafted, max_abs, pick_weights, rel, top20,
    };
    use bloomery_gpu_mistral5::body::draft::{
        DraftSource, Mutant, draft_source, draft_source_file,
    };
    use bloomery_gpu_mistral5::body::seq::{clear_draft_last, seq_resume, seq_save, skip_draft};
    use bloomery_gpu_mistral5::body::walk::{MtpWalk, SURE};

    pub const NAME: &str = "gate_mistral5_real";

    /// Positions the plan holds: p300 and its four steps.
    const CTX: usize = 512;
    const DIM: usize = 3072;
    const STREAMS: usize = 3;
    /// The passes a prompt runs: its prompt and four steps.
    const PASSES: usize = 5;
    /// The load's prompt pass rows: p300 runs as units of 128, 128 and 44, so the pass arm crosses two unit boundaries
    /// (the GDP and attention state carried across them), p64 is one unit past the gemv's eight columns, p8 one inside.
    const PASS_ROWS: usize = 128;

    /// One arm's bands, the body gate's definitions over all 72 sublayers.
    struct Arm {
        resid_l2: f64,
        update_moe_l2: f64,
        update_other_l2: f64,
        hidden_l2: f64,
        cosine_min: f64,
        logit_max_abs: f64,
    }

    /// The free arm's bands, each 1.5 times the maximum over p8, p64 and p300, every pass and every sublayer, the gate's
    /// first two runs (the gate prints the maxima by class). Its routes flip where the reference's margin is small (67-79 % of
    /// the last rows pick the reference's set) and every flip moves what follows, so these sit near the oracle's own variant
    /// spread on the real model (activation quantization off against on: residual `l2` 0.202, update 0.283, logit max |delta|
    /// 0.997, cosine 0.99764) and far below every defect the gate turns red (residual `l2` 0.81..1.27, `E` update 0.91..1.76).
    /// PIN(2026-12-18): measured on the RTX 5090, the plan at ctx 512 (269-270 card experts a block): resid 2.280e-1, E
    /// update 2.902e-1, other updates 2.258e-1, hidden 7.750e-2, 1 - cosine 3.169e-3, logit max |delta| 1.053.
    const FREE: Arm = Arm {
        resid_l2: 0.342,
        update_moe_l2: 0.435,
        update_other_l2: 0.339,
        hidden_l2: 0.117,
        cosine_min: 0.99524,
        logit_max_abs: 1.58,
    };

    /// The forced arm's bands, each 1.5 times its maximum as [`FREE`]'s: the two tiers' arithmetic (the card's f32
    /// activations, the host's MXFP4 legs) against the reference's MXFP8 activations; against the acts-off taps the same walk
    /// is at residual `l2` 1.98e-2 ([`ACTS_OFF_RESID`]), so most of this distance is the reference's activation rounding.
    /// PIN(2026-12-18): measured on the RTX 5090 as [`FREE`]: resid 9.119e-2, E update 1.263e-1, other updates 1.295e-1,
    /// hidden 5.077e-2, 1 - cosine 1.771e-3, logit max |delta| 7.851e-1.
    const FORCED: Arm = Arm {
        resid_l2: 0.137,
        update_moe_l2: 0.19,
        update_other_l2: 0.195,
        hidden_l2: 0.077,
        cosine_min: 0.99734,
        logit_max_abs: 1.18,
    };

    /// The criteria the body gate's are (not maxima): a top-1 judged where the reference's gap is above `TOP1_GAP`, at least
    /// `TOP20_MIN` of the reference's top 20.
    const TOP1_GAP: f64 = 0.36;
    const TOP20_MIN: usize = 17;

    /// A free route row is judged (its pick set must be the reference's) where the reference's margin is above this.
    /// PIN(2026-12-18): 1.5 times the largest margin of a row whose set flipped, 3.872e-2 (RTX 5090, the plan); the body
    /// gate's 0.01 is the cut's, whose seven sublayers drift less before its one `E` block.
    const ROUTER_MARGIN: f32 = 0.058;

    /// The free arm's route weights on rows that pick the reference's set, max |delta|.
    /// PIN(2026-12-18): 1.5 times the measured 7.900e-2 (RTX 5090, the plan).
    const WEIGHT_MAX_ABS: f64 = 0.119;

    /// The logits of a smaller card share against the plan's, the routes free, max |delta| (the greedy ids are equal besides).
    /// Moving experts between the card's f32 legs and the host's MXFP4 legs moves the router's near-tie rows, which moves
    /// what follows, as in [`FREE`].
    /// PIN(2026-12-18): 1.5 times the measured 9.266e-1 (RTX 5090, card shares 25 % and 0 % against the plan's).
    const SPLIT_LOGIT_MAX_ABS: f64 = 1.39;

    /// The logits of a smaller card share against the plan's with the same routes forced (p8's, each `E` block's last card
    /// expert and first host expert in its first two slots): the two tiers' arithmetic alone, and the clause that turns red
    /// when a route reaches the wrong tier.
    /// PIN(2026-12-22): 1.5 times the measured 2.707e-1 (RTX 5090, card share 0 %, p8's pass 3). MXFP8 words do not widen it:
    /// both arms hold the same words, and BF16 words over the new reference's routes read up to 3.118e-1 (the 0.25 of
    /// 2026-12-18 was 1.5 times 1.665e-1). It is the far tail of 262,144 logits, 5 to 8 times their spread: 40 readings over
    /// both words and both route sets end at 3.690e-1. A route one expert off reads 2.665 at the nearest
    /// (`failfirst_split*_boundary_one_off`).
    const SPLIT_BOUNDARY_LOGIT_MAX_ABS: f64 = 0.41;

    /// The recurrent state the prompt as the load's pass leaves against the prompt as steps: the largest relative distance over
    /// the first [`STATE_STORES`] GDP blocks. The two run the same words through two products, the pass's with the activations
    /// rounded to MXFP8 and the step's without, and each block adds to the distance of the ones before it. A state dropped inside
    /// the prompt is a fault of the state, and the logits after it hide it: the state forgets, and they stay as near as another
    /// text's. So the state is judged, and the logits' distance is printed.
    ///
    /// PIN(2026-12-24): 1.5 times the largest of 66 walks at each word (RTX 5090: 11 prompts of 8 to 380 ids, in units of 128 and
    /// as bulk passes of chunks of 16 to 512 rows): 7.9e-2 with six-bit words, 8.5e-2 with eight-bit ones. This gate's own three
    /// prompts read at most 6.3e-2 at either. The state zeroed in p300 reads 0.454 at position 128 and 0.641 at 225, 3.6 and 5.0
    /// times the band, at both words (`failfirst_pass_p300_state_dropped_at*`).
    ///
    /// It takes the place of a band of 1.41 on the logits' largest difference, 1.5 times 0.940 on this gate's prompts: over the 55
    /// bulk walks of the 66 that difference has a median of 0.89 and a maximum of 3.44 with six-bit words (0.78 and 4.41 with
    /// eight-bit ones), past 1.41 in 52 and 42 of 275 passes, while the state dropped at 128 reads 1.97 on p300. Neither the
    /// logits' cosine nor their KL divergence parts the two either (a walk's mean 1 - cosine: healthy to 7.3e-3, dropped 5.4e-3).
    const GDP_STATE_REL: f64 = 0.128;

    /// The GDP blocks [`GDP_STATE_REL`] is judged over, from the first: blocks 0 to 16, the longest run in which the state of any
    /// one block dropped alone reads over twice the band (2.26 at the least).
    ///
    /// What the clause does not see: a fault of the 18 deeper blocks' states alone. Their healthy distances run to 0.218 (block
    /// 31) and 0.373 (block 39), and the state dropped at 128 reads 0.298 and 0.284 there. Their median over a walk does not part
    /// the two by enough either: 1.5 times its healthy maximum is 0.170, over half of the 0.318 the drop at 128 reads. So their
    /// largest distance is printed.
    const STATE_STORES: usize = 14;

    /// Where the FAIL-first zeroes p300's state: the first unit's boundary, and three quarters into the prompt.
    const STATE_DROPS: [usize; 2] = [PASS_ROWS, 225];

    /// The residual `l2` of p8's prompt (routes forced) against the whole model's acts-off taps: the two tiers' arithmetic
    /// with the reference's activation rounding out of the comparison.
    /// PIN(2026-12-18): 1.5 times the measured 1.984e-2 (RTX 5090, the plan).
    const ACTS_OFF_RESID: f64 = 0.030;

    /// What one pass left at its last row.
    struct Seen {
        taps: TapRead,
        logits: Vec<f32>,
        argmax: u32,
    }

    /// A prompt walked, as steps or as the load's pass, and the steps after it.
    struct Walked {
        /// Each pass's logits and argmax, the prompt's first.
        passes: Vec<(Vec<f32>, u32)>,
        /// The GDP blocks' recurrent states after the prompt, in block order.
        states: Vec<Vec<f32>>,
    }

    /// The bulk arm's logits against the reference's, max |delta|: the bulk pass rounds every product's activations, the first
    /// block's on, where the free arm's steps do not, so its band is its own; the cosine, the top-1, the top 20 and the greedy
    /// ids stay judged as the free arm's.
    /// PIN(2026-12-24): 1.5 times the largest of 30 readings at each word (RTX 5090, p300's fourth pass in chunks of 64): 1.655
    /// with six-bit words, 1.504 with eight-bit ones; the next largest are 1.380 and 1.256. The reference's planted defects are
    /// red under it at either word: p8's bulk logits read 7.3 to 18.1 from theirs (`failfirst_bulk_*`).
    fn bulk_ref_logit_max_abs(six: bool) -> f64 {
        if six { 2.48 } else { 2.26 }
    }

    /// The model's `E` blocks: `(block, sublayer)`.
    struct Layout {
        blocks: usize,
        moe: Vec<(usize, usize)>,
        sublayers: usize,
    }

    /// The routes a walk forces: the reference `p`'s; with `boundary` (the plan's card experts a block), each `E` block's
    /// first two slots name the last card expert and the first host expert of that block, where the row holds neither.
    #[derive(Clone, Copy)]
    struct Forced<'a> {
        p: &'a Prompt,
        boundary: Option<&'a [u64]>,
    }

    fn only(p: &Prompt) -> Option<Forced<'_>> {
        Some(Forced { p, boundary: None })
    }

    fn at_boundary<'a>(p: &'a Prompt, n_l: &'a [u64]) -> Option<Forced<'a>> {
        Some(Forced {
            p,
            boundary: Some(n_l),
        })
    }

    /// The forced routes of pass `k` at row `t`, written as the taps' forced rows (`[blocks][N_USED]`).
    fn forced_row(
        lay: &Layout,
        f: Forced<'_>,
        k: usize,
        t: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let p = f.p;
        let (mut ids, mut w) = (
            vec![0u32; lay.blocks * N_USED],
            vec![0f32; lay.blocks * N_USED],
        );
        for &(b, sub) in &lay.moe {
            let want_ids = p.ids(&format!("pass{k}.router_ids.{sub}"))?;
            let want_w = p.f32s(&format!("pass{k}.router_w.{sub}"))?;
            let span = t * N_USED..(t + 1) * N_USED;
            if want_ids.len() < span.end || want_w.len() < span.end {
                return Err(format!("pass{k} sublayer {sub}: no route row {t}").into());
            }
            let row = &mut ids[b * N_USED..(b + 1) * N_USED];
            row.copy_from_slice(&want_ids[span.clone()]);
            w[b * N_USED..(b + 1) * N_USED].copy_from_slice(&want_w[span]);
            if let Some(n_l) = f.boundary {
                let n = u32::try_from(n_l[b])?;
                if n > 0 && !row.contains(&(n - 1)) && !row.contains(&n) {
                    (row[0], row[1]) = (n - 1, n);
                }
            }
        }
        Ok((ids, w))
    }

    fn force(
        model: &mut GpuModel<Body>,
        lay: &Layout,
        f: Forced<'_>,
        (k, t): (usize, usize),
    ) -> Result<(), GateError> {
        let (ids, w) = forced_row(lay, f, k, t)?;
        let (gpu, _, body) = model.body_parts(NAME)?;
        body.taps_mut()?.force(gpu.stream(), &ids, &w)?;
        Ok(())
    }

    fn seen(model: &GpuModel<Body>, argmax: u32, tapped: bool) -> Result<Seen, GateError> {
        let taps = if tapped {
            model.body(NAME)?.read_taps(model.gpu().stream())?
        } else {
            TapRead::default()
        };
        Ok(Seen {
            taps,
            logits: model.logits()?,
            argmax,
        })
    }

    /// The GDP blocks' recurrent states, in block order ([`Mixers::copied`] lists each block's ring before its state).
    fn gdp_states(model: &mut GpuModel<Body>) -> Result<Vec<Vec<f32>>, GateError> {
        let (gpu, _, body) = model.body_parts(NAME)?;
        let stores = body.mixers_mut().copied();
        let states = stores.into_iter().skip(1).step_by(2);
        Ok(states
            .map(|s| s.to_host_vec(gpu.stream()))
            .collect::<Result<_, _>>()?)
    }

    /// The prompt `ids` as steps and a step a `fed` id from a reset model, the reference `p`'s routes forced when `forced`
    /// (taps armed so). Each pass's [`Seen`]; `tapped` reads the taps.
    fn walk(
        model: &mut GpuModel<Body>,
        lay: &Layout,
        (ids, fed): (&[u32], &[u32]),
        forced: Option<Forced<'_>>,
        tapped: bool,
    ) -> Result<Vec<Seen>, GateError> {
        Ok(walk_states(model, lay, (ids, fed), forced, tapped)?.0)
    }

    /// [`walk`] and the GDP blocks' recurrent states after its prompt.
    fn walk_states(
        model: &mut GpuModel<Body>,
        lay: &Layout,
        (ids, fed): (&[u32], &[u32]),
        forced: Option<Forced<'_>>,
        tapped: bool,
    ) -> Result<(Vec<Seen>, Vec<Vec<f32>>), GateError> {
        model.reset()?;
        let mut out = Vec::new();
        let argmax = match forced {
            None => model.step(ids)?,
            Some(f) => {
                let mut last = 0;
                for (t, &id) in ids.iter().enumerate() {
                    force(model, lay, f, (0, t))?;
                    last = model.step(&[id])?;
                }
                last
            }
        };
        out.push(seen(model, argmax, tapped)?);
        let states = gdp_states(model)?;
        for k in 1..PASSES.min(fed.len() + 1) {
            if let Some(f) = forced {
                force(model, lay, f, (k, 0))?;
            }
            let argmax = model.step(&[fed[k - 1]])?;
            out.push(seen(model, argmax, tapped)?);
        }
        Ok((out, states))
    }

    /// The prompt `ids` as the load's pass ([`Body::prompt`]) from a reset model, then a step a `fed` id. With `drop_at`, the
    /// prompt runs as two calls cut at that position with the GDP state zeroed between them (the FAIL-first of a state dropped
    /// inside the prompt).
    fn walk_pass(
        model: &mut GpuModel<Body>,
        (ids, fed): (&[u32], &[u32]),
        drop_at: Option<usize>,
    ) -> Result<Walked, GateError> {
        model.reset()?;
        let first = match drop_at {
            None => Body::prompt(model, ids)?,
            Some(cut) => {
                Body::prompt(model, &ids[..cut])?;
                let (gpu, _, body) = model.body_parts(NAME)?;
                body.mixers_mut().reset(gpu)?;
                Body::prompt(model, &ids[cut..])?
            }
        };
        let mut passes = vec![(model.logits()?, first)];
        let states = gdp_states(model)?;
        for k in 1..PASSES.min(fed.len() + 1) {
            let argmax = model.step(&[fed[k - 1]])?;
            passes.push((model.logits()?, argmax));
        }
        Ok(Walked { passes, states })
    }

    /// The greedy ids a drafted walk is judged on (the prompt's argmax first).
    const DRAFT_IDS: usize = 32;
    /// The drafts a window carries in the drafted walks: verifies of 2, 4 and 8 rows (the most [`Body::verify`] takes).
    const DRAFT_KS: [usize; 3] = [1, 3, 7];
    /// The drafts a window of the captured walks: with the block gate's verifies of 2, 3 and 4 rows, every row count
    /// [`Body::verify`] takes runs as the captured pass.
    const CAPTURED_KS: [usize; 6] = [1, 3, 4, 5, 6, 7];

    /// The largest relative distance of the GDP states `got` from `want`: over the first [`STATE_STORES`], and over the rest.
    fn state_dist(got: &Walked, want: &Walked) -> Result<(f64, f64), GateError> {
        if got.states.len() != want.states.len() || got.states.len() <= STATE_STORES {
            return Err(format!(
                "{} GDP states against {}; the state clause reads more than {STATE_STORES}",
                got.states.len(),
                want.states.len()
            )
            .into());
        }
        let far: Vec<f64> = (got.states.iter().zip(&want.states))
            .map(|(g, w)| rel(g, w).1)
            .collect();
        let most = |d: &[f64]| d.iter().copied().fold(0.0, f64::max);
        let (judged, deep) = far.split_at(STATE_STORES);
        Ok((most(judged), most(deep)))
    }

    /// The pass arm's clauses: `got` (the prompt as the pass and its steps) against `want` (the prompt as steps): the GDP states
    /// after the prompt within [`GDP_STATE_REL`] and each pass's greedy id equal. The logits are bit for bit under `exact`, a
    /// prompt that is one unit inside the gemv's eight columns; else their largest difference is printed.
    fn judge_pass(
        ck: &mut Checks,
        (at, exact): (&str, bool),
        got: &Walked,
        want: &Walked,
    ) -> Result<(), GateError> {
        let (state, deep) = state_dist(got, want)?;
        ck.band(
            &format!("{at}_gdp_state_rel"),
            "gdp_state_rel",
            state,
            GDP_STATE_REL,
        );
        println!("{at} (information): the deeper GDP states' largest distance {deep:.3e}");
        for (k, ((gl, ga), (wl, wa))) in got.passes.iter().zip(&want.passes).enumerate() {
            ck.line(
                &format!("{at}_pass{k}_greedy"),
                ga == wa,
                &format!("pass {ga} steps {wa}"),
            );
            let (same, d) = bits(gl, wl);
            if exact {
                ck.line(
                    &format!("{at}_pass{k}_bits"),
                    same,
                    &format!("logits bit for bit the steps' (max |delta| {d:.3e})"),
                );
            } else {
                println!(
                    "{at}_pass{k} (information): logits bit for bit {same} (max |delta| {d:.3e})"
                );
            }
        }
        Ok(())
    }

    /// The worst residual and update distances of a pass against tap `k` of `p`: `(resid, at, E update, other update)`.
    fn layer_dist(
        lay: &Layout,
        s: &Seen,
        p: &Prompt,
        k: usize,
    ) -> Result<(f64, usize, f64, f64), GateError> {
        let resid = p.f32s(&format!("pass{k}.resid"))?;
        let update = p.f32s(&format!("pass{k}.update"))?;
        let row = STREAMS * DIM;
        let (mut worst, mut at, mut moe, mut other) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        for i in 0..lay.sublayers {
            let mine = s.taps.streams.get(i * row..(i + 1) * row).unwrap_or(&[]);
            let (_, l2) = rel(mine, &resid[i * row..(i + 1) * row]);
            if l2 > worst {
                (worst, at) = (l2, i);
            }
            let mine = s.taps.update.get(i * DIM..(i + 1) * DIM).unwrap_or(&[]);
            let (_, u) = rel(mine, &update[i * DIM..(i + 1) * DIM]);
            if lay.moe.iter().any(|&(_, sub)| sub == i) {
                moe = moe.max(u);
            } else {
                other = other.max(u);
            }
        }
        Ok((worst, at, moe, other))
    }

    /// How far the passes `seen` lie from `p`'s: the relative distance of what a sublayer wrote, the mean over the passes and every
    /// sublayer but the `E` ones, whose experts are the file's own words under any load.
    fn update_mean(lay: &Layout, seen: &[Seen], p: &Prompt) -> Result<f64, GateError> {
        let (mut sum, mut n) = (0.0f64, 0usize);
        for (k, s) in seen.iter().enumerate() {
            let update = p.f32s(&format!("pass{k}.update"))?;
            for i in (0..lay.sublayers).filter(|i| lay.moe.iter().all(|(_, sub)| sub != i)) {
                let mine = s.taps.update.get(i * DIM..(i + 1) * DIM).unwrap_or(&[]);
                sum += rel(mine, &update[i * DIM..(i + 1) * DIM]).1;
                n += 1;
            }
        }
        Ok(sum / n.max(1) as f64)
    }

    /// A tap family and its served set: the reference over one kind of words.
    type Served = (&'static Family, &'static str);

    /// Which words `model` holds: p8 lies nearer the taps over its own, `own`, than the taps over each of `others`
    /// ([`update_mean`]), every walk at the routes of the taps it is held to. The bands of [`judge`] do not say it: two kinds of
    /// words part by less than the activations' rounding they leave room for, and a load of either passes them against the other's
    /// taps. The model's taps are armed with forced routes.
    ///
    /// Read on the RTX 5090, to the stored, the eight-bit and the six-bit taps: a load of the stored words 0.0466, 0.0595, 0.0655,
    /// of the eight-bit ones 0.0596, 0.0451, 0.0528, of the six-bit ones 0.0638, 0.0503, 0.0472. Half the plan's experts moved to
    /// the host change none of them by more than 1.1 %.
    fn nearest_own(
        ck: &mut Checks,
        model: &mut GpuModel<Body>,
        lay: &Layout,
        (own, others): (Served, &[Served]),
    ) -> Result<(), GateError> {
        let mut to = |(family, set): Served| -> Result<f64, GateError> {
            let p = TapSet::named(family, set)?.prompt(taps::PROMPTS[0])?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let seen = walk(model, lay, (&ids, &fed), only(&p), true)?;
            update_mean(lay, &seen, &p)
        };
        let mine = to(own)?;
        for &other in others {
            let theirs = to(other)?;
            ck.line(
                &format!("p8_words_nearer_{}_than_{}", own.1, other.1),
                mine < theirs,
                &format!("mean update distance {mine:.4e} against {theirs:.4e}"),
            );
        }
        Ok(())
    }

    /// Every clause of one arm's passes against the reference `p`.
    fn judge(
        ck: &mut Checks,
        lay: &Layout,
        (prompt, forced): (&str, bool),
        p: &Prompt,
        seen: &[Seen],
    ) -> Result<(), GateError> {
        let (arm, b) = if forced {
            ("forced", &FORCED)
        } else {
            ("free", &FREE)
        };
        let class = |c: &str| format!("{arm}_{c}");
        let greedy = p.ids("gen_ids")?;
        let (mut judged, mut agree, mut rows) = (0usize, 0usize, 0usize);
        for (k, s) in seen.iter().enumerate() {
            let at = format!("{prompt}_{arm}_pass{k}");
            let (resid, sub, moe, other) = layer_dist(lay, s, p, k)?;
            ck.band(
                &format!("{at}_resid_l2@{sub}"),
                &class("resid_l2"),
                resid,
                b.resid_l2,
            );
            ck.band(
                &format!("{at}_update_moe_l2"),
                &class("update_moe_l2"),
                moe,
                b.update_moe_l2,
            );
            ck.band(
                &format!("{at}_update_other_l2"),
                &class("update_other_l2"),
                other,
                b.update_other_l2,
            );
            let hidden = rel(&s.taps.hidden, &p.f32s(&format!("pass{k}.final_hidden"))?).1;
            ck.band(
                &format!("{at}_hidden_l2"),
                &class("hidden_l2"),
                hidden,
                b.hidden_l2,
            );
            let want = p.f32s(&format!("pass{k}.logits"))?;
            let cos = cosine(&s.logits, &want);
            ck.max(&class("1-cosine"), 1.0 - cos);
            ck.line(
                &format!("{at}_logit_cosine"),
                cos >= b.cosine_min,
                &format!("{cos:.6} (at least {})", b.cosine_min),
            );
            ck.band(
                &format!("{at}_logit_max_abs"),
                &class("logit_max_abs"),
                max_abs(&s.logits, &want),
                b.logit_max_abs,
            );
            let (mine, theirs) = (top20(&s.logits), p.i32s(&format!("pass{k}.top20_ids"))?);
            let tv = p.f32s(&format!("pass{k}.top20_val"))?;
            let gap = f64::from(tv[0] - tv[1]);
            ck.line(
                &format!("{at}_top1"),
                mine[0] == theirs[0] || gap <= TOP1_GAP,
                &format!(
                    "own {} reference {} (reference gap {gap:.3}; judged above {TOP1_GAP})",
                    mine[0], theirs[0]
                ),
            );
            let overlap = mine.iter().filter(|i| theirs.contains(i)).count();
            ck.line(
                &format!("{at}_top20"),
                overlap >= TOP20_MIN,
                &format!("{overlap} of 20 (at least {TOP20_MIN})"),
            );
            if !forced {
                ck.line(
                    &format!("{at}_greedy"),
                    greedy.get(k) == Some(&s.argmax),
                    &format!("own {} reference {:?}", s.argmax, greedy.get(k)),
                );
            }
            // Each E block's routes on the pass's last row.
            let (mut wmax, mut bad) = (0.0f64, Vec::new());
            for &(blk, sub) in &lay.moe {
                let want_ids = p.ids(&format!("pass{k}.router_ids.{sub}"))?;
                let want_w = p.f32s(&format!("pass{k}.router_w.{sub}"))?;
                let margin = p.f32s(&format!("pass{k}.router_margin.{sub}"))?;
                let last = margin
                    .len()
                    .checked_sub(1)
                    .ok_or("a pass with no route rows")?;
                let theirs = last * N_USED..(last + 1) * N_USED;
                let own = blk * N_USED..(blk + 1) * N_USED;
                let (oi, ow) = (&s.taps.ids[own.clone()], &s.taps.weights[own]);
                let gap = pick_weights((oi, ow), (&want_ids[theirs.clone()], &want_w[theirs]));
                rows += 1;
                let judged_row = margin[last] > ROUTER_MARGIN;
                judged += usize::from(judged_row);
                if let Some(gap) = gap {
                    agree += 1;
                    wmax = wmax.max(gap);
                } else if !forced {
                    ck.max("free_flipped_margin", f64::from(margin[last]));
                    if judged_row {
                        bad.push((sub, margin[last]));
                    }
                }
            }
            if !forced {
                ck.line(
                    &format!("{at}_picks_judged"),
                    bad.is_empty(),
                    &format!(
                        "(E sublayer, margin) whose row of margin above {ROUTER_MARGIN} picks another set: {bad:?}"
                    ),
                );
                ck.band(
                    &format!("{at}_route_weights"),
                    "free_weight_max_abs",
                    wmax,
                    WEIGHT_MAX_ABS,
                );
            } else {
                ck.line(
                    &format!("{at}_routes_forced"),
                    agree == rows && wmax == 0.0,
                    &format!(
                        "the experts read the forced rows bit for bit ({agree} of {rows} sets so far, weights max |delta| {wmax:.1e})"
                    ),
                );
            }
        }
        println!(
            "{prompt}_{arm}: pick agreement {agree} of {rows} last rows, {judged} judged (information)"
        );
        Ok(())
    }

    /// The nodes of one hosted `E` block between its boundary and its join: on the card's stream the router, the latent
    /// down-projection, the copy and the hand-off with its go, the experts' two quantizers and two gemvs, the host's wait; on the branch the
    /// GDP mixer's four launches or the attention's eleven, then the boundary, the shared expert's two gemvs and its clamp.
    const ROUTED_NODES: usize = 10;
    /// The go and the wait of those: beside the experts' four where the load runs them so ([`HostTier::goes_beside`]).
    const GO_NODES: usize = 2;
    const GDP_NODES: usize = 8;
    const ATTENTION_NODES: usize = 15;

    /// The serving step's graph: each `E` block's mixer runs beside its routed branch, so the longest path misses each block's
    /// shorter side. That both are waited for is the driver's to hold: it refuses a capture whose branch nothing joins, or
    /// one joined before its last launch, by name (904, both shown 2026-12-23).
    fn split_graph(ck: &mut Checks, model: &GpuModel<Body>, hp: &Hparams) -> Result<(), GateError> {
        let (nodes, span) = (model.step_graph_nodes()?.len(), model.step_graph_span()?);
        // PIN(2027-01-01): was each block's shorter side alone; a go beside the experts leaves the routed side's own path
        // two nodes shorter, and the two are beside the longest path whichever side that is.
        let tier = model.body(NAME)?.host_tier();
        let go = match tier.is_some_and(|t| t.goes_beside()) {
            true => GO_NODES,
            false => 0,
        };
        let beside: usize = hp
            .layout
            .blocks()
            .iter()
            .filter(|b| b.ffn == Ffn::Moe)
            .map(|b| {
                let mixer = match b.mixer {
                    Mixer::Gdp => GDP_NODES,
                    Mixer::Dsa => ATTENTION_NODES,
                };
                go + mixer.min(ROUTED_NODES - go)
            })
            .sum();
        ck.line(
            "step_graph_runs_the_mixers_beside",
            nodes - span == beside,
            &format!("{nodes} nodes, {span} on the longest path: {beside} beside it"),
        );
        Ok(())
    }

    /// Arm the taps (free or forced) and capture the step again over their buffers.
    fn arm(model: &mut GpuModel<Body>, lay: &Layout, forced: bool) -> Result<(), GateError> {
        let (gpu, _, body) = model.body_parts(NAME)?;
        body.arm_taps(gpu, (lay.sublayers, STREAMS), forced)?;
        model.capture_step()?;
        Ok(())
    }

    /// A header and, for a checkpoint folder, its part source.
    type Header = (gguf::Split, Option<model_hf::part::Checkpoint>);

    /// The words a load holds its dense matrices in, and the reference's sets over the same words.
    struct Words {
        six: bool,
        real: &'static Family,
        served: &'static str,
        acts_off: &'static str,
        /// Each mutant set with the measure it must turn red.
        mutants: [(&'static str, &'static str); 4],
        mtp: (&'static Family, &'static str),
    }

    const SIX: Words = Words {
        six: true,
        real: &taps::SIX_REAL,
        served: taps::SIX_REAL_SERVED,
        acts_off: taps::SIX_ACTS_OFF,
        mutants: [
            (taps::SIX_MUT_NIBBLE, "update_moe_l2"),
            (taps::SIX_MUT_SHORTCUT_POST, "update_moe_l2"),
            (taps::SIX_MUT_GDP_STEPS1, "resid_l2"),
            (taps::SIX_MUT_NO_RETENTION, "resid_l2"),
        ],
        mtp: (&taps::SIX_MTP, taps::SIX_MTP_SERVED),
    };

    const EIGHT: Words = Words {
        six: false,
        real: &taps::REAL,
        served: taps::REAL_SERVED,
        acts_off: taps::ACTS_OFF,
        mutants: [
            (taps::MUT_NIBBLE, "update_moe_l2"),
            (taps::MUT_SHORTCUT_POST, "update_moe_l2"),
            (taps::MUT_GDP_STEPS1, "resid_l2"),
            (taps::MUT_NO_RETENTION, "resid_l2"),
        ],
        mtp: (&taps::MTP, taps::MTP_SERVED),
    };

    const SIX_SERVED: Served = (SIX.real, SIX.served);
    const EIGHT_SERVED: Served = (EIGHT.real, EIGHT.served);
    const STORED_SERVED: Served = (&taps::STORED_REAL, taps::STORED_REAL_SERVED);

    /// The model's path and whether a folder's dense matrices load as six-bit words.
    #[derive(Clone, Copy)]
    struct At<'a> {
        path: &'a str,
        six: bool,
    }

    impl At<'_> {
        fn ask(self) -> Ask {
            bloomery_gpu_gates::model_file::ask(Some(self.six))
        }
    }

    impl std::fmt::Display for At<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let words = if self.six { "six" } else { "eight" };
            write!(f, "{} ({words}-bit words)", self.path)
        }
    }

    /// The header at `file` and, for a checkpoint folder, its part source: a `.gguf` is a split of the family's header names,
    /// anything else the folder, opened through the front door.
    fn header_at(file: At<'_>) -> Result<Header, GateError> {
        let path = file.path;
        if path.ends_with(".gguf") {
            let split = gguf::Split::open(path).map_err(|e| format!("open {path}: {e}"))?;
            return Ok((split, None));
        }
        let opened = folder::open_untokenized::<Checkpoint>(Path::new(path), file.ask())
            .map_err(|e| format!("open {path}: {e}"))?;
        Ok((opened.header, Some(opened.source)))
    }

    /// The card's room for a load, behind the frees of the model dropped before it: a drop gives its card bytes back on
    /// another thread, and a load that does not wait meets them still held.
    fn settled_room() -> Result<workstation::CardSpec, GateError> {
        bloomery_gpu::Gpu::new()?.settle_frees()?;
        gate_card::room()
    }

    /// The placed load of `file` at the workstation's plan, its experts capped at `cap` a load, ordered by the shipped
    /// rank when `ranked` (refused by name when the rank does not fit the file); the plan's card experts a block.
    fn open(
        file: At<'_>,
        (cap, ranked): (Option<u64>, bool),
    ) -> Result<(GpuModel<Body>, Vec<u64>), GateError> {
        open_header(header_at(file)?, (cap, ranked))
    }

    /// [`open`] of a header already read.
    fn open_header(
        (header, source): Header,
        (cap, ranked): (Option<u64>, bool),
    ) -> Result<(GpuModel<Body>, Vec<u64>), GateError> {
        let mut inputs = model::arch::mistral5::place::plan_inputs(&header, PASS_ROWS)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(settled_room()?, inputs.model.layers);
        let mut place = PlanLevers {
            card_experts_cap: cap,
            ..PlanLevers::default()
        };
        if ranked {
            model::arch::mistral5::place::ship(&inputs.model, &mut place)?;
            if place.expert_rank.is_none() {
                return Err(
                    "the shipped router rank does not fit this file's routed blocks".into(),
                );
            }
        }
        let plan = inputs.plan(&machine, CTX as u64, &place)?;
        let n_l = plan.n_l.clone();
        let host = bloomery_levers::at_main(&[])?.host();
        let load: Model = match source {
            Some(source) => Folder::new(header, source).into(),
            None => header.into(),
        };
        let model = Body::open_placed(load, (&plan, &inputs), 0, host, (CTX, PASS_ROWS))?;
        Ok((model, n_l))
    }

    /// The pass logits `got` (a prompt's pass and the steps after it) against the reference `p`'s, the free arm's
    /// criteria over the logits alone ([`judge`]'s: the cosine in [`FREE`]'s band, top-1 where the reference's gap is above
    /// [`TOP1_GAP`], the top 20, the greedy ids) and their max |delta| in the class and band `judged`; `None` prints the worst
    /// of them as information.
    fn judge_ref_logits(
        ck: &mut Checks,
        at: &str,
        p: &Prompt,
        got: &[(Vec<f32>, u32)],
        judged: Option<(&str, f64)>,
    ) -> Result<(), GateError> {
        let greedy = p.ids("gen_ids")?;
        let (mut worst_cos, mut worst_abs, mut fails) = (1.0f64, 0.0f64, Vec::new());
        for (k, (logits, argmax)) in got.iter().enumerate() {
            let want = p.f32s(&format!("pass{k}.logits"))?;
            let (cos, d) = (cosine(logits, &want), max_abs(logits, &want));
            let (mine, theirs) = (top20(logits), p.i32s(&format!("pass{k}.top20_ids"))?);
            let tv = p.f32s(&format!("pass{k}.top20_val"))?;
            let gap = f64::from(tv[0] - tv[1]);
            let overlap = mine.iter().filter(|i| theirs.contains(i)).count();
            let lines = [
                (
                    format!("{at}_pass{k}_ref_logit_cosine"),
                    cos >= FREE.cosine_min,
                    format!("{cos:.6} (at least {})", FREE.cosine_min),
                ),
                (
                    format!("{at}_pass{k}_ref_top1"),
                    mine[0] == theirs[0] || gap <= TOP1_GAP,
                    format!(
                        "own {} reference {} (reference gap {gap:.3}; judged above {TOP1_GAP})",
                        mine[0], theirs[0]
                    ),
                ),
                (
                    format!("{at}_pass{k}_ref_top20"),
                    overlap >= TOP20_MIN,
                    format!("{overlap} of 20 (at least {TOP20_MIN})"),
                ),
                (
                    format!("{at}_pass{k}_ref_greedy"),
                    greedy.get(k) == Some(argmax),
                    format!("own {argmax} reference {:?}", greedy.get(k)),
                ),
            ];
            worst_cos = worst_cos.min(cos);
            worst_abs = worst_abs.max(d);
            if let Some((class, band)) = judged {
                ck.band(&format!("{at}_pass{k}_ref_logit_max_abs"), class, d, band);
                for (name, ok, detail) in &lines {
                    ck.line(name, *ok, detail);
                }
            } else {
                fails.extend(lines.iter().filter(|l| !l.1).map(|l| l.0.clone()));
            }
        }
        if judged.is_none() {
            println!(
                "{at} (information): against the reference, worst cosine {worst_cos:.6}, logit max |delta| \
                 {worst_abs:.3e}, outside the free arm's criteria: {fails:?}"
            );
        }
        Ok(())
    }

    /// The shipped default's arm (module doc): the plan the levers unset open by (`shared/mistral5_levers.rs`, no lever
    /// read: the residency machine at the serving word and the prompt stream's `admit`), each prompt as the load's pass
    /// and four steps after it, against the plan's steps `plan_walks` ([`judge_pass`]) and the reference's logits in
    /// the free arm's bands ([`judge_ref_logits`]). The premise that keeps it from proving nothing: the calls admitted
    /// experts.
    fn admit_arm(
        ck: &mut Checks,
        file: At<'_>,
        prompts: &[(&str, Prompt)],
        plan_walks: &[Walked],
    ) -> Result<(), GateError> {
        let t = Instant::now();
        let (header, source) = header_at(file)?;
        let mut inputs = model::arch::mistral5::place::plan_inputs(&header, PASS_ROWS)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(settled_room()?, inputs.model.layers);
        let plan = inputs.plan(&machine, CTX as u64, &PlanLevers::default())?;
        let picked = mistral5_levers::pick((None, None), &plan, PASS_ROWS, false)?;
        ck.line(
            "admit_levers_unset_run_the_machine_and_admit",
            picked.residency.word == bloomery_gpu_mistral5::body::placed::RESIDENCY_SERVING
                && picked.xstream == "admit",
            &picked.line(),
        );
        let host = bloomery_levers::at_main(&[])?.host();
        let load: Model = match source {
            Some(source) => Folder::new(header, source).into(),
            None => header.into(),
        };
        let mut m = mistral5_levers::open(
            load,
            (&plan, &inputs),
            host,
            (CTX, PASS_ROWS),
            &picked,
            Some(false),
        )?;
        // The rows of [`verify_rows_count`]'s verify, before the first capture.
        {
            let (gpu, _, body) = m.body_parts(NAME)?;
            body.arm_verify(gpu, COUNTED.0)?;
        }
        println!(
            "admit: {} (opened in {:.1} s)",
            picked.line(),
            t.elapsed().as_secs_f64()
        );
        let mut admitted = 0;
        for ((name, p), want) in prompts.iter().zip(plan_walks) {
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let got = walk_pass(&mut m, (&ids, &fed), None)?;
            let (records, _) = m.body_parts(NAME)?.2.take_stream_records();
            let n: usize = records.iter().map(|(_, r)| r.admitted).sum();
            let bytes: u64 = records.iter().map(|(_, r)| r.bytes).sum();
            println!(
                "admit_{name}: {n} experts admitted ({bytes} bytes) in {} picks",
                records.len()
            );
            admitted += n;
            judge_pass(ck, (&format!("admit_{name}"), false), &got, want)?;
            let band = Some(("admit_ref_logit_max_abs", FREE.logit_max_abs));
            judge_ref_logits(ck, &format!("admit_{name}"), p, &got.passes, band)?;
        }
        ck.line(
            "admit_premise_admitted",
            admitted > 0,
            &format!("{admitted} experts admitted over the prompts' calls"),
        );
        verify_rows_count(ck, &mut m)
    }

    /// Rows of the verify of [`verify_rows_count`], and those its rollback keeps.
    const COUNTED: (usize, u32) = (3, 2);

    /// A drafted window's rows reach the residency rule: after a step, a verify of [`COUNTED`]`.0` rows taken back to
    /// `.1` of them ends as one pass of the pair kind with exactly those rows kept, so a drafted walk's picks move the
    /// card's set as steps' do. (A verify that ran inside the prompt's pass kept 0 rows, and the set never learned.) The
    /// load is armed for verifies of [`COUNTED`]`.0` rows.
    fn verify_rows_count(ck: &mut Checks, m: &mut GpuModel<Body>) -> Result<(), GateError> {
        use bloomery_gpu::host::PassKind;
        let (rows, kept) = COUNTED;
        Body::capture_verifies(m)?;
        let mut ids = vec![m.step(&[COUNT_FROM])?];
        ids.resize(rows, COUNT_FROM);
        m.body_parts(NAME)?.2.log_residency(8);
        let at = m.pos();
        Body::verify(m, &ids)?;
        m.rollback(at + kept)?;
        m.step(&ids[..1])?;
        let passes = m.body_parts(NAME)?.2.take_residency_passes();
        let pairs: Vec<(usize, u64)> = passes
            .iter()
            .filter(|(kind, _)| *kind == PassKind::Pair)
            .map(|(_, r)| (r.kept, r.rows))
            .collect();
        ck.line(
            "verify_kept_rows_reach_the_residency_rule",
            pairs == [(kept as usize, (1 << kept) - 1)],
            &format!(
                "(kept, rows) of the pair passes {pairs:?} among {} boundaries",
                passes.len()
            ),
        );
        Ok(())
    }

    /// The id [`verify_rows_count`] steps and drafts by: any id of the vocabulary, its verify's answers unread.
    const COUNT_FROM: u32 = 1000;

    /// The bulk prompt's arms, rows a chunk at most: every prompt as one chunk, and p300 as five and p64 as one.
    const BULK_ARMS: [(&str, usize); 2] = [("whole", CTX), ("c64", 64)];
    /// The bulk prompt's own lengths: a chunk part full, two even chunks, a row more and three chunks.
    const LONG_IDS: [usize; 4] = [1024, 4096, 4097, 8500];
    /// Rows of the small passes those are read against: a serving load's.
    const LONG_ROWS: usize = 384;
    /// KL(small passes || bulk passes) of a long prompt's last row. PIN(2026-12-22): four times 0.0777, the largest KL over
    /// 24 lengths of 1000 to 4200 ids that the one-step walk moves its last row by when its GDP projections go from BF16
    /// to MXFP8 activations, the format every wide product of a bulk pass reads.
    ///
    /// Each of the three clauses over [`spread_ids`] holds a defect the others pass (24 lengths, 2026-12-22): one expert a
    /// stack scaled by two passes the median (1.69e-3) and reads 0.578 here and 21 equal ids; the host's sums dropped pass
    /// here (0.186) and in the ids (24) and read a median of 5.28e-3. The bulk prompt itself reads 1.66e-3, 6.86e-2 and 23.
    const LONG_KL: f64 = 0.311;
    /// The small passes' top-1 gap over which a long prompt's greedy id is judged. PIN(2026-12-22): twice 1.367, the most
    /// the same one-step pair moves any logit over its 24 lengths, so no two logits it moves change places.
    const LONG_GAP: f64 = 2.73;
    /// Steps after a long prompt.
    const LONG_STEPS: usize = 4;
    /// The limits that make two passes of one chunk and a rest of small ones of the longest [`LONG_IDS`].
    const REST_LIMITS: BulkLimits = BulkLimits {
        pass_rows: BULK_LIMITS.chunk_rows,
        ..BULK_LIMITS
    };
    /// Lengths past [`spread_ids`]', their last rows 268 to 3,936 rows past the last edge.
    const EDGE_IDS: [usize; 8] = [4300, 5400, 6500, 7600, 8700, 9800, 10_900, 12_000];
    /// The median of that KL over [`spread_ids`]. PIN(2026-12-22): four times 5.55e-4, the median of the same one-step
    /// pair over the same lengths. A single row near a tie sets the largest KL, so [`LONG_KL`] alone passes a defect that
    /// moves every row a little.
    const SPREAD_KL: f64 = 2.22e-3;
    /// Rows of [`spread_ids`] whose greedy id is the small passes', at least: the one-step pair's own count of 24. No slack is
    /// needed for the run: two runs of either way wrote the same logits, byte for byte (24 rows, 2026-12-22, RTX 5090).
    const SPREAD_TOP1: usize = 23;
    /// The median KL(small passes || bulk passes) of the draft's row at each depth over the long arm's lengths, a row whose
    /// drafts before it part counted as infinite. PIN(2026-12-22): four times the medians the small passes alone move those
    /// rows by when the card holds other experts (the seed's rank reversed: 2.29e-4, 2.69e-3, 2.78e-2 over the same 36
    /// prompts, RTX 5090). The largest of that pair are 0.363, 1.70 and 2.71 (9 of 108 rows over [`LONG_KL`], a band of the
    /// trunk's row), so no band on one row of the draft holds. 2026-12-23: seven clauses ([`judge_drafts`]: these three medians,
    /// and the cache's rows and chunk ends of the long and of the rest arm) stand where fourteen held one draft row each in
    /// [`LONG_KL`], because a healthy pair, the small passes on another card set, breaks that band; a draft fed another row's
    /// ids, whole or at a chunk's end alone, turns these red.
    const DRAFT_KL: [f64; MTP_K] = [9.2e-4, 1.08e-2, 0.111];
    /// The relative error of the draft cache's value rows, bulk against small passes: the median row. PIN(2026-12-22): four
    /// times 5.31e-2, the largest median of the same pair at 1024, 4097 and 8500 ids. A row paired with another id reads
    /// 0.71 or more in 99 of 100 (4096 ids).
    const DRAFT_ROW: f64 = 0.212;
    /// What a long prompt leaves: its last row's logits and greedy id, the experts the bulk passes copied and left on the
    /// host, the draft's id and logits at each depth off its last row, and the value rows of the draft's cache.
    struct Long {
        logits: Vec<f32>,
        next: u32,
        split: Option<(u64, u64)>,
        depths: Vec<(u32, Vec<f32>)>,
        values: Vec<f32>,
    }
    /// Greedy ids and logits rows.
    type Steps = Vec<(u32, Vec<f32>)>;
    /// Drafts a window of the next-token draft's arm, at most (its verifies of `MTP_K + 1` rows).
    const MTP_K: usize = 3;
    /// Ids of the draft's greedy walks after p300.
    const MTP_WALK: usize = 48;
    /// The ids of the drafted walk [`state_under_draft`] takes a state after, at least: half of [`MTP_WALK`].
    const STATE_AT: usize = 24;
    /// A draft's output row against the reference's (depths 1..=3 off p8's, p64's and p300's last rows, each judged while
    /// the drafted ids before it are the reference's): cosine at least, 1 - 1.5 times the largest measured loss. The
    /// draft's inputs with one defect each read 0.647..0.853 (the arm's FAIL-first).
    /// PIN(2026-12-23): 1 - cosine 1.189e-2 is the largest of 147 judged depths, bulk and small passes over ten sets of
    /// card experts (the seed's, then forty steps of spread ids between two): medians 2.5e-3 to 5.7e-3 at depths 1 and 2,
    /// 8.6e-3 to 9.3e-3 at depth 3 off p64 and p300, and 15 of the 147 past the pin before it, which was one card set's
    /// (2026-12-18: 5.546e-3, 0.99168). The seed's own set, where no expert has moved, reads 1.122e-2 (bulk, p64 d1), and
    /// small passes 1.027e-2 (p300 d3): which tier an expert ran on moves the last bits of its sum, and three chained
    /// drafts carry them.
    const MTP_OUT_COS: f64 = 0.98216;
    /// A draft's logits against the reference's: max |delta| at most, 1.5 times the largest measured. The defects read
    /// 9.25..10.96.
    /// PIN(2026-12-18): measured as [`MTP_OUT_COS`]: 1.588 (p64 d1; the six judged depths 0.916..1.588), above the trunk's
    /// own 1.053 ([`FREE`]): the draft reads the trunk's hidden row and adds its own block (q8_0 K/V planes against the
    /// reference's bf16 rows). The ten card sets of [`MTP_OUT_COS`]'s pin read up to 2.332.
    const MTP_LOGIT_MAX_ABS: f64 = 2.38;
    /// The same over six-bit words, the trunk's and the draft block's.
    /// PIN(2026-12-24): 1.5 times 2.644, the largest of 55 judged depths (RTX 5090): this gate's 22 (p64 d1 in one bulk chunk)
    /// and 33 more over p8, p64 and p300 as small passes and in chunks of 16 to 192 rows (at most 2.603). Every matrix of the
    /// draft block holds the reference's own six-bit values, so the distance is what the two sides' rounding moves a block of
    /// coarser words by: the median of depth 1 is 1.72 over six-bit words and 1.53 over eight-bit ones, whose largest is 2.316.
    /// The defects read 9.54 to 11.26 over six-bit words.
    const SIX_MTP_LOGIT_MAX_ABS: f64 = 3.96;

    /// The band of the draft's logits for a load's words.
    fn mtp_logit_max_abs(six: bool) -> f64 {
        if six {
            SIX_MTP_LOGIT_MAX_ABS
        } else {
            MTP_LOGIT_MAX_ABS
        }
    }
    /// The k = 3 walk's drafts kept at depth 1 and 2 (p300's walk of [`MTP_WALK`] ids), at least: a coarse guard against a
    /// draft that lost its inputs (the taps are the fine one), each the midpoint of the measured walk and the walk with the
    /// input pack's norms dropped, which the arm's FAIL-first turns red.
    /// PIN(2026-12-18): measured as [`MTP_OUT_COS`]: kept 0.433 / 0.167 (13 and 5 of 30 windows); norms dropped 0.175 /
    /// 0.000 (40 windows); the hidden row of the position before 0.324 / 0.091, a step reading the trunk's row 0.433 / 0.133
    /// (both red on the taps).
    const MTP_ACCEPT: [f64; 2] = [0.30, 0.08];

    /// The listed head's probability against the softmax of the whole head's logits over the same ids: both are sums of
    /// 67,584 f32 terms at most 1, so 1e-3 is far above their rounding and far under a draft's stop at [`SURE`].
    const LISTED_P: f64 = 1e-3;

    /// One depth of the draft off a prompt's last row against the reference's: the output row's cosine and the logits' max
    /// |delta|, the drafted id and the reference's, and the reference's top-1 gap.
    struct Depth {
        out_cos: f64,
        logit_max: f64,
        id: u32,
        want: u32,
        gap: f64,
        /// The listed head's answer to the same rows; `None` past a depth where its own id parted from the whole head's.
        listed: Option<Listed>,
    }

    /// The listed head's id and its probability against the whole head's logits over the same ids.
    struct Listed {
        id: u32,
        p: f32,
        /// The argmax of the whole head's logits over the list, and its probability among them.
        want: u32,
        want_p: f64,
    }

    /// The whole head's logits `full` over the ids `list`: the argmax (the lowest id of a tie) and its softmax there.
    fn over_list(full: &[f32], list: &[u32]) -> (u32, f64) {
        let ids: BTreeSet<u32> = list.iter().copied().collect();
        let at = |id: u32| f64::from(full[id as usize]);
        let best = ids
            .iter()
            .copied()
            .fold(0u32, |b, id| if at(id) > at(b) { id } else { b });
        let mass: f64 = list.iter().map(|&id| (at(id) - at(best)).exp()).sum();
        (best, 1.0 / mass)
    }

    /// The draft's depths 1 ..= [`MTP_K`] after `p`'s prompt ran as the load's pass and the trunk picked `first`, each
    /// against the reference's (`mtp.out.d<j>`, `mtp.logits.d<j>`, `mtp.draft_ids`).
    fn mtp_depths(
        model: &mut GpuModel<Body>,
        p: &Prompt,
        first: u32,
    ) -> Result<Vec<Depth>, GateError> {
        let n = p.ids("prompt_ids")?.len();
        let want = p.ids("mtp.draft_ids")?;
        let mut out = Vec::with_capacity(MTP_K);
        for j in 1..=MTP_K {
            draft_head(model, DraftHead::Rows)?;
            let (own, sure) = Body::draft_while(model, (n - 1) as u32, &[first], j, |_| true)?;
            draft_head(model, DraftHead::Full)?;
            let drafts = Body::draft(model, (n - 1) as u32, &[first], j)?;
            let (gpu, _, body) = model.body_parts(NAME)?;
            let (row, logits) = body.draft_mut()?.read_last(gpu)?;
            let list = body.draft_mut()?.row_head().ok_or("no listed head")?.ids();
            let listed = (own[..j - 1] == drafts[..j - 1]).then(|| {
                let (want, want_p) = over_list(&logits, &list);
                Listed {
                    id: own[j - 1],
                    p: sure[j - 1].unwrap_or(f32::NAN),
                    want,
                    want_p,
                }
            });
            draft_head(model, DraftHead::Rows)?;
            let wl = p.f32s(&format!("mtp.logits.d{j}"))?;
            let top = top20(&wl);
            out.push(Depth {
                out_cos: cosine(&row, &p.f32s(&format!("mtp.out.d{j}"))?),
                logit_max: max_abs(&logits, &wl),
                id: drafts[j - 1],
                want: want[j - 1],
                gap: f64::from(wl[top[0] as usize] - wl[top[1] as usize]),
                listed,
            });
        }
        Ok(out)
    }

    /// The head the armed draft's ids come from (`Draft::set_head`).
    fn draft_head(model: &mut GpuModel<Body>, head: DraftHead) -> Result<(), GateError> {
        Ok(model.body_parts(NAME)?.2.draft_mut()?.set_head(head)?)
    }

    /// The clauses of a draft's `depths` against the reference's in the bands of `six`'s words, each judged while the ids before it, the trunk's own
    /// `first` among them, are the reference's.
    fn judge_depths(
        ck: &mut Checks,
        (tag, six): (&str, bool),
        (first, want): (u32, u32),
        depths: &[Depth],
    ) {
        let logit_band = mtp_logit_max_abs(six);
        let mut same = first == want;
        for (i, d) in depths.iter().enumerate() {
            let at = format!("{tag}_d{}", i + 1);
            if let Some(l) = &d.listed {
                ck.line(
                    &format!("{at}_listed_head"),
                    l.id == l.want && (f64::from(l.p) - l.want_p).abs() <= LISTED_P,
                    &format!(
                        "own {} p {:.6}, the whole head's logits over the list {} p {:.6} (band {LISTED_P:e})",
                        l.id, l.p, l.want, l.want_p
                    ),
                );
            }
            if !same {
                println!("{at}: not judged (an earlier id is not the reference's)");
                continue;
            }
            ck.line(
                &format!("{at}_out_cos"),
                d.out_cos >= MTP_OUT_COS,
                &format!("{:.6} (band {MTP_OUT_COS})", d.out_cos),
            );
            ck.max("mtp_out_cos_loss", 1.0 - d.out_cos);
            ck.band(
                &format!("{at}_logit_max_abs"),
                "mtp_logit_max_abs",
                d.logit_max,
                logit_band,
            );
            // Each logit moves at most the band, so the id is judged where the reference's gap is above twice it.
            let judged = d.gap > 2.0 * logit_band;
            ck.line(
                &format!("{at}_id"),
                d.id == d.want || !judged,
                &format!(
                    "own {} reference {} (top-1 gap {:.3}, judged {judged})",
                    d.id, d.want, d.gap
                ),
            );
            same = d.id == d.want;
        }
    }

    /// The placed load of `file` whose plan reserves the next-token draft (verifies of up to [`MTP_K`] + 1 rows), the draft
    /// read from `draft` and armed; `resident` opens it with the levers unset (the residency machine at the serving word),
    /// else the experts stay where the plan puts them.
    fn open_drafted(
        file: At<'_>,
        draft: &DraftSource,
        resident: bool,
    ) -> Result<GpuModel<Body>, GateError> {
        let (header, source) = header_at(file)?;
        let hp = Hparams::read(&header).map_err(|e| format!("{NAME}: header: {e}"))?;
        let mut inputs =
            model::arch::mistral5::place::plan_inputs_drafted(&header, PASS_ROWS, MTP_K + 1)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(settled_room()?, inputs.model.layers);
        let plan = inputs.plan(&machine, CTX as u64, &PlanLevers::default())?;
        let host = bloomery_levers::at_main(&[])?.host();
        let load: Model = match source {
            Some(source) => Folder::new(header, source).into(),
            None => header.into(),
        };
        let mut model = if resident {
            let picked = mistral5_levers::pick((None, None), &plan, PASS_ROWS, false)?;
            println!("drafted, resident: {}", picked.line());
            mistral5_levers::open(
                load,
                (&plan, &inputs),
                host,
                (CTX, PASS_ROWS),
                &picked,
                Some(false),
            )?
        } else {
            Body::open_placed(load, (&plan, &inputs), 0, host, (CTX, PASS_ROWS))?
        };
        {
            let (gpu, w, body) = model.body_parts(NAME)?;
            body.arm_verify(gpu, MTP_K + 1)?;
            body.arm_verify_heads(gpu, w, MTP_K + 1)?;
        }
        Body::arm_draft(&mut model, (&hp, draft), (CTX, inputs.prompt_reserve))?;
        Ok(model)
    }

    /// Drafts a window of [`resident_windows`].
    const RESIDENT_K: usize = 2;

    /// The draft's windows on a load whose experts move: `plain`'s ids walked as windows of [`RESIDENT_K`] drafts of the
    /// next-token block (each verify taken back to the drafts that are `plain`'s next ids, so the text is `plain`'s
    /// whatever tier an expert ran on). Every verify ends as one boundary of the pair kind with exactly the rows its
    /// take-back kept; the boundary after a take-back is made ahead, under the next window's first draft
    /// (`Body::draft`), and the last one at the step after the walk. The premise: the boundaries moved experts. The step
    /// after the walk is `plain`'s within the split band (the same routes free, other experts on the card).
    fn resident_windows(
        ck: &mut Checks,
        model: &mut GpuModel<Body>,
        ids: &[u32],
        plain: &Greedy,
    ) -> Result<(), GateError> {
        use bloomery_gpu::host::PassKind;
        model.reset()?;
        Body::prompt(model, ids)?;
        let text = &plain.ids;
        let mut refresh = (model.pos() - 1, vec![text[0]]);
        model.body_parts(NAME)?.2.log_residency(4 * MTP_WALK);
        let (mut at, mut takes) = (0, Vec::new());
        while at + 1 < text.len() {
            let room = text.len() - 1 - at;
            let mut rows = vec![text[at]];
            rows.extend(Body::draft(
                model,
                refresh.0,
                &refresh.1,
                RESIDENT_K.min(room),
            )?);
            let p0 = model.pos();
            Body::verify(model, &rows)?;
            let right = rows[1..]
                .iter()
                .zip(&text[at + 1..])
                .take_while(|(a, b)| a == b)
                .count();
            let take = (1 + right).min(room);
            model.rollback(p0 + u32::try_from(take)?)?;
            refresh = (p0, text[at + 1..=at + take].to_vec());
            at += take;
            takes.push(take);
        }
        model.step(&text[at..=at])?;
        let logits = model.logits()?;
        let passes = model.body_parts(NAME)?.2.take_residency_passes();
        let pairs: Vec<(usize, u64, bool)> = passes
            .iter()
            .filter(|(kind, _)| *kind == PassKind::Pair)
            .map(|(_, r)| (r.kept, r.rows, r.ahead))
            .collect();
        let want: Vec<(usize, u64, bool)> = takes
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, (1 << t) - 1, i + 1 < takes.len()))
            .collect();
        ck.line(
            "mtp_resident_boundaries",
            takes.len() >= 2 && pairs == want,
            &format!(
                "{} windows; first (kept, rows, ahead) off at {:?}; {} pair boundaries, {} of them ahead",
                takes.len(),
                pairs.iter().zip(&want).position(|(a, b)| a != b),
                pairs.len(),
                pairs.iter().filter(|p| p.2).count()
            ),
        );
        let made: usize = passes.iter().map(|(_, r)| r.made).sum();
        let landed: usize = passes.iter().map(|(_, r)| r.landed).sum();
        ck.line(
            "mtp_resident_premise_experts_moved",
            landed > 0,
            &format!("{made} flips made and {landed} landed over the walk's boundaries"),
        );
        ck.band(
            "mtp_resident_next_step_logit_max_abs",
            "split_logit_max_abs",
            max_abs(&logits, &plain.logits),
            SPLIT_LOGIT_MAX_ABS,
        );
        Ok(())
    }

    /// What the twin compares: p300's draft output rows and logits at depths 1..=[`MTP_K`] (with the ids), and the k = 2
    /// window walk.
    struct DraftReads {
        depths: Vec<(u32, Vec<f32>, Vec<f32>)>,
        walk: (Greedy, Acceptance),
    }

    /// The reads of the armed `model` ([`DraftReads`]) after p300's prompt `ids`.
    fn draft_reads(model: &mut GpuModel<Body>, ids: &[u32]) -> Result<DraftReads, GateError> {
        let mut start = |m: &mut GpuModel<Body>| {
            m.reset()?;
            Body::prompt(m, ids)
        };
        let first = start(model)?;
        // The whole head, whose logits the twin compares; the walk drafts by the listed one, as serving does.
        draft_head(model, DraftHead::Full)?;
        let mut depths = Vec::with_capacity(MTP_K);
        for j in 1..=MTP_K {
            let drafts = Body::draft(model, (ids.len() - 1) as u32, &[first], j)?;
            let (gpu, _, body) = model.body_parts(NAME)?;
            let (row, logits) = body.draft_mut()?.read_last(gpu)?;
            depths.push((drafts[j - 1], row, logits));
        }
        draft_head(model, DraftHead::Rows)?;
        let walk = greedy_mtp(model, &mut start, MTP_WALK, (2, None))?;
        Ok(DraftReads { depths, walk })
    }

    /// The drafting load's sequence state (`body::seq`), taken after [`STATE_AT`] ids of a drafted walk (it ends on a verify)
    /// and put back on the reset model: the walk goes on from it with the ids and, bit for bit, the draft probabilities of
    /// the walk that was never stopped. Both go on as a resume does, from a step with no row to refresh and the last
    /// position's draft row zeroed. FAIL-first: the draft's rows left out of the put-back move the probabilities, and no id.
    fn state_under_draft(
        ck: &mut Checks,
        model: &mut GpuModel<Body>,
        start: &mut impl FnMut(&mut GpuModel<Body>) -> Result<u32, bloomery_gpu::GpuError>,
        plain: &[u32],
    ) -> Result<(), GateError> {
        let first = start(model)?;
        let mut walk = MtpWalk::after_prompt(model, first, MTP_K);
        walk.sure = None;
        let mut ids = vec![first];
        while ids.len() < STATE_AT {
            let got = walk.window(model, ids[ids.len() - 1], (MTP_K, usize::MAX))?;
            ids.extend(got);
        }
        let (at, last) = (ids.len(), ids[ids.len() - 1]);
        let state = seq_save(model)?;
        let go_on = |model: &mut GpuModel<Body>| -> Result<(Vec<u32>, Vec<u32>), GateError> {
            let mut walk = MtpWalk::new(MTP_K);
            walk.sure = None;
            walk.trace = Some(Vec::new());
            let pos = model.pos();
            let next = model.step(&[last])?;
            walk.stepped(pos, next);
            let mut out = vec![next];
            while at + out.len() < plain.len() {
                let owed = plain.len() - at - out.len();
                out.extend(walk.window(model, out[out.len() - 1], (MTP_K, owed))?);
            }
            let p = walk.trace.iter().flatten().flat_map(|(p, _)| p);
            Ok((out, p.map(|p| p.map_or(0, f32::to_bits)).collect()))
        };
        clear_draft_last(model)?;
        let live = go_on(model)?;
        model.reset()?;
        seq_resume(model, &state)?;
        let back = go_on(model)?;
        model.reset()?;
        skip_draft(model, true)?;
        let put = seq_resume(model, &state);
        skip_draft(model, false)?;
        put?;
        let cut = go_on(model)?;
        let off = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        ck.line(
            "mtp_state_resume_ids",
            back.0 == live.0 && live.0 == plain[at..],
            &format!(
                "{} ids after a state of {} positions, {} apart from the live walk's, {} from the steps'",
                back.0.len(),
                state.positions(),
                off(&back.0, &live.0),
                off(&live.0, &plain[at..])
            ),
        );
        ck.line(
            "mtp_state_resume_drafts",
            !live.1.is_empty() && back.1 == live.1,
            &format!(
                "{} draft probabilities, {} apart in a bit",
                live.1.len(),
                off(&back.1, &live.1)
            ),
        );
        ck.line(
            "failfirst_mtp_state_rows_left_out",
            cut.0 == live.0 && cut.1 != live.1,
            &format!(
                "{} of {} draft probabilities apart, {} ids",
                off(&cut.1, &live.1),
                live.1.len(),
                off(&cut.0, &live.0)
            ),
        );
        Ok(())
    }

    /// The twin's clauses: `a` and `b` equal, each depth's id, output row and logits and the walk's ids, next step and
    /// counts bit for bit (name, whether equal, the detail).
    fn twin_clauses(a: &DraftReads, b: &DraftReads) -> Vec<(String, bool, String)> {
        let mut out = Vec::new();
        for (j, (x, y)) in a.depths.iter().zip(&b.depths).enumerate() {
            let (rows, dr) = bits(&x.1, &y.1);
            let (logits, dl) = bits(&x.2, &y.2);
            out.push((
                format!("d{}", j + 1),
                x.0 == y.0 && rows && logits,
                format!(
                    "ids {} / {}, output rows max |delta| {dr:.2e}, logits max |delta| {dl:.2e}",
                    x.0, y.0
                ),
            ));
        }
        let ((g, ga), (h, ha)) = (&a.walk, &b.walk);
        let (next, d) = bits(&g.logits, &h.logits);
        out.push((
            "walk_k2".to_string(),
            g.ids == h.ids
                && next
                && g.kept == h.kept
                && ga.proposed == ha.proposed
                && ga.kept == ha.kept,
            format!(
                "{} ids, windows {} / {}, kept {:?} / {:?}, accept {} / {}, next step max |delta| {d:.2e}",
                g.ids.len(),
                g.windows,
                h.windows,
                g.kept,
                h.kept,
                ga.line(),
                ha.line()
            ),
        ));
        out
    }

    /// The twin arm (module doc): the block read from `draft`, a file of the same tensors, against `folder`'s reads.
    fn twin_arm(
        ck: &mut Checks,
        (file, draft): (At<'_>, &str),
        folder: &DraftReads,
        ids: &[u32],
    ) -> Result<(), GateError> {
        let t = Instant::now();
        let source = draft_source_file(Path::new(draft))?;
        let mut model = open_drafted(file, &source, false)?;
        println!(
            "{NAME}: twin load of {file} with {draft} in {:.1} s, resident {} bytes",
            t.elapsed().as_secs_f64(),
            model.resident_bytes()
        );
        let twin = draft_reads(&mut model, ids)?;
        for (name, same, detail) in twin_clauses(folder, &twin) {
            ck.line(&format!("mtp_folder_is_file_{name}"), same, &detail);
        }
        // FAIL-first: the twin with a defect in the draft must read unequal.
        model
            .body_parts(NAME)?
            .2
            .draft_mut()?
            .set_mutant(Some(Mutant::NoInputNorms));
        let mutated = draft_reads(&mut model, ids);
        model.body_parts(NAME)?.2.draft_mut()?.set_mutant(None);
        let equal = twin_clauses(folder, &mutated?).iter().all(|c| c.1);
        ck.line(
            "failfirst_mtp_twin_mutant_reads_unequal",
            !equal,
            "the twin with the input pack's norms dropped differs from the folder's reads",
        );
        Ok(())
    }

    /// A load with the bulk prompt armed, at `ctx` positions and small passes of `rows` rows: the machine the levers unset
    /// name, the plan drafted from the block of `file`, the draft armed.
    fn bulk_load(file: At<'_>, (ctx, rows): (usize, usize)) -> Result<GpuModel<Body>, GateError> {
        let t = Instant::now();
        let block = draft_source(Path::new(file.path), file.ask())?
            .ok_or_else(|| format!("{NAME}: {file} holds no next-token block"))?;
        let (header, source) = header_at(file)?;
        let hp = Hparams::read(&header).map_err(|e| format!("{NAME}: header: {e}"))?;
        let mut inputs =
            model::arch::mistral5::place::plan_inputs_drafted(&header, rows, MTP_K + 1)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(settled_room()?, inputs.model.layers);
        let plan = inputs.plan(&machine, ctx as u64, &PlanLevers::default())?;
        let picked = mistral5_levers::pick((None, None), &plan, rows, false)?;
        let host = bloomery_levers::at_main(&[])?.host();
        let load: Model = match source {
            Some(source) => Folder::new(header, source).into(),
            None => header.into(),
        };
        let at = (ctx, rows);
        let mut m = mistral5_levers::open(load, (&plan, &inputs), host, at, &picked, Some(true))?;
        Body::arm_draft(&mut m, (&hp, &block), (ctx, inputs.prompt_reserve))?;
        println!(
            "bulk: {} (opened in {:.1} s)",
            picked.line(),
            t.elapsed().as_secs_f64()
        );
        Ok(m)
    }

    /// The bulk prompt's arm (module doc): a load of its own, each prompt as bulk passes under each of [`BULK_ARMS`].
    fn bulk_arm(
        ck: &mut Checks,
        file: At<'_>,
        (prompts, drafts): (&[(&str, Prompt)], &TapSet),
        plan_walks: &[Walked],
    ) -> Result<(), GateError> {
        let mut m = bulk_load(file, (CTX, PASS_ROWS))?;
        for (arm, chunk_rows) in BULK_ARMS {
            {
                let (gpu, w, body) = m.body_parts(NAME)?;
                let limits = BulkLimits {
                    chunk_rows,
                    pass_rows: CTX,
                    grain: 1,
                    least: 1,
                };
                body.set_bulk(gpu, w, Some(limits))?
                    .map_err(|why| format!("the bulk prompt's buffers: {why}"))?;
            }
            let (mut hosted, mut copied, mut idle) = (0, 0, 0);
            for ((name, p), want) in prompts.iter().zip(plan_walks) {
                let tag = format!("bulk_{arm}_{name}");
                let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
                let got = walk_pass(&mut m, (&ids, &fed), None)?;
                judge_pass(ck, (&tag, false), &got, want)?;
                let most = bulk_ref_logit_max_abs(file.six);
                let band = Some(("bulk_ref_logit_max_abs", most));
                judge_ref_logits(ck, &tag, p, &got.passes, band)?;
                // FAIL-first: the reference's planted defects, whose sets hold p8's prompt alone.
                let words = if file.six { &SIX } else { &EIGHT };
                for (set, _) in words.mutants.iter().filter(|_| *name == "p8") {
                    let mutant = TapSet::named(words.real, set)?.prompt("p8")?;
                    let d = max_abs(&got.passes[0].0, &mutant.f32s("pass0.logits")?);
                    ck.line(
                        &format!("failfirst_bulk_{arm}_{set}"),
                        d > most,
                        &format!("logit max |delta| {d:.3e} over {most} red"),
                    );
                }
                m.reset()?;
                let first = Body::prompt(&mut m, &ids)?;
                let d = drafts.prompt(name)?;
                let depths = mtp_depths(&mut m, &d, first)?;
                judge_depths(
                    ck,
                    (&tag, file.six),
                    (first, d.ids("trunk.first")?[0]),
                    &depths,
                );
                let (_, share) = m
                    .body_parts(NAME)?
                    .2
                    .take_bulk_stats()
                    .ok_or("the bulk prompt kept no record")?;
                println!("{tag}: {share:?}");
                hosted += share.hosted;
                copied += share.copied;
                idle += share.idle;
            }
            ck.line(
                &format!("bulk_{arm}_premise"),
                hosted > 0 && copied > 0 && idle > 0,
                &format!(
                    "the prompts' passes left {hosted} experts on the host, copied {copied}, skipped {idle}"
                ),
            );
        }
        Ok(())
    }

    /// The lengths [`SPREAD_KL`] is a median over: every 200 ids up to one chunk, and the ids around its end and around 4096.
    fn spread_ids() -> Vec<usize> {
        (1000..=4000)
            .step_by(200)
            .chain([4032])
            .chain(4094..=4098)
            .chain([4110, 4200])
            .collect()
    }

    /// The bulk prompt at the lengths `on` takes (module doc): the taps' ids run on to each of [`LONG_IDS`], as the load's
    /// small passes and as bulk passes under the family's own limits, on one load.
    fn bulk_long_arm(
        ck: &mut Checks,
        file: At<'_>,
        prompts: &[(&str, Prompt)],
    ) -> Result<(), GateError> {
        let longest = EDGE_IDS[EDGE_IDS.len() - 1];
        let spread = spread_ids();
        let lengths: Vec<usize> = (LONG_IDS.into_iter().chain(spread.iter().copied()))
            .chain(EDGE_IDS)
            .collect();
        let mut m = bulk_load(file, (longest.next_multiple_of(256), LONG_ROWS))?;
        let loaded = seed_experts(&mut m)?;
        let mut text = Vec::new();
        for (_, p) in prompts {
            text.extend(p.ids("prompt_ids")?);
            text.extend(p.ids("gen_ids")?);
        }
        let ids: Vec<u32> = text.iter().copied().cycle().take(longest).collect();
        let mut read = |limits, fed: Option<&[Long]>| -> Result<Vec<Long>, GateError> {
            set_limits(&mut m, limits)?;
            (lengths.iter().enumerate())
                .map(|(i, &n)| read_long(&mut m, &ids[..n], fed.map(|f| f[i].next)))
                .collect()
        };
        let small = read(None, None)?;
        let bulk = read(Some(BULK_LIMITS), Some(&small))?;
        judge_drafts(ck, "bulk_long", (&lengths, &BULK_LIMITS), &bulk, &small);
        set_limits(&mut m, None)?;
        let mut small_after = Vec::with_capacity(LONG_IDS.len());
        for n in LONG_IDS {
            small_after.push(after_long(&mut m, &ids[..n], None)?);
        }
        set_limits(&mut m, Some(BULK_LIMITS))?;
        for (n, want) in LONG_IDS.into_iter().zip(&small_after) {
            let got = after_long(&mut m, &ids[..n], Some(want))?;
            judge_after(ck, &format!("bulk_long_{n}"), &got, want);
        }
        let at = LONG_IDS.len() - 1;
        let n = LONG_IDS[at];
        let cut = runtime::bulk::passes(n, &REST_LIMITS);
        let rest = n - cut.iter().map(|p| p.rows).sum::<usize>();
        set_limits(&mut m, Some(REST_LIMITS))?;
        ck.line(
            &format!("bulk_rest_{n}_premise"),
            cut.len() == 2 && rest > 0,
            &format!("{} bulk passes and a rest of {rest} ids", cut.len()),
        );
        let got = after_long(&mut m, &ids[..n], small_after.last())?;
        judge_after(ck, &format!("bulk_rest_{n}"), &got, &small_after[at]);
        let got = [read_long(&mut m, &ids[..n], Some(small[at].next))?];
        let want = &small[at..=at];
        judge_drafts(ck, "bulk_rest", (&[n], &REST_LIMITS), &got, want);
        let mut judged = 0;
        for (&n, (got, want)) in LONG_IDS.iter().zip(bulk.iter().zip(&small)) {
            let (a, b) = (&got.logits, &want.logits);
            let chunks = runtime::bulk::passes(n, &BULK_LIMITS)
                .first()
                .map_or(0, runtime::bulk::BulkPass::chunks);
            ck.line(
                &format!("bulk_long_{n}_premise"),
                matches!(got.split, Some((copied, hosted)) if copied > 0 && hosted > 0),
                &format!(
                    "{chunks} chunks; experts copied and left on the host: {:?}",
                    got.split
                ),
            );
            ck.band(
                &format!("bulk_long_{n}_kl"),
                "KL(small passes || bulk) of the last row",
                kl(b, a),
                LONG_KL,
            );
            let top = top20(b);
            let gap = f64::from(b[top[0] as usize] - b[top[1] as usize]);
            let far = max_abs(a, b);
            judged += usize::from(gap > LONG_GAP);
            ck.line(
                &format!("bulk_long_{n}_greedy"),
                got.next == want.next || gap <= LONG_GAP,
                &format!(
                    "bulk {} small {} (the small passes' top-1 gap {gap:.3}, judged over {LONG_GAP}; max |delta| {far:.3})",
                    got.next, want.next
                ),
            );
        }
        ck.line(
            "bulk_long_greedy_premise",
            judged > 0,
            &format!("{judged} of {} greedy ids judged", LONG_IDS.len()),
        );
        let mut rows: Vec<(f64, usize, bool)> = (lengths.iter().zip(bulk.iter().zip(&small)))
            .skip(LONG_IDS.len())
            .map(|(&n, (a, b))| (kl(&b.logits, &a.logits), n, a.next == b.next))
            .collect();
        let edges = rows.split_off(spread.len());
        for (kl, n, same) in &edges {
            println!("bulk_edge_{n}: KL {kl:.3e}, greedy id equal {same}");
        }
        let (worst, at, _) = edges
            .iter()
            .fold((0.0, 0, true), |w, r| if r.0 > w.0 { *r } else { w });
        ck.band(
            &format!("bulk_edge_max_kl_at_{at}"),
            "KL(small passes || bulk) of the last row",
            worst,
            LONG_KL,
        );
        let mut held: Vec<f64> = (rows.iter().chain(&edges))
            .filter(|r| r.1 > BULK_LIMITS.chunk_rows)
            .map(|r| r.0)
            .collect();
        held.sort_by(f64::total_cmp);
        println!(
            "bulk_edge_median_kl: {:.3e} over {} lengths that hold a chunk's edge (no band: the one-step pair is not read there)",
            held[held.len() / 2],
            held.len()
        );
        let mut spread = rows;
        spread.sort_by(|a, b| a.0.total_cmp(&b.0));
        ck.band(
            "bulk_spread_median_kl",
            "median KL(small passes || bulk) over the spread of lengths",
            spread[spread.len() / 2].0,
            SPREAD_KL,
        );
        let (worst, at, _) = spread[spread.len() - 1];
        ck.band(
            &format!("bulk_spread_max_kl_at_{at}"),
            "KL(small passes || bulk) of the last row",
            worst,
            LONG_KL,
        );
        let same = spread.iter().filter(|r| r.2).count();
        let parted: Vec<usize> = spread.iter().filter(|r| !r.2).map(|r| r.1).collect();
        ck.line(
            "bulk_spread_top1",
            same >= SPREAD_TOP1,
            &format!(
                "{same} of {} greedy ids equal, parted at {parted:?} (floor {SPREAD_TOP1})",
                spread.len()
            ),
        );
        bulk_lever(ck, &mut m, &ids)?;
        loan_clauses(
            ck,
            &mut m,
            &loaded,
            (&ids[..LONG_IDS[0]], LONG_IDS[0], 64),
            1,
        )
    }

    /// Clause `bulk_unset_is_on` (module doc) on `m`, its bulk prompt armed as a load's with the lever unset after.
    fn bulk_lever(ck: &mut Checks, m: &mut GpuModel<Body>, ids: &[u32]) -> Result<(), GateError> {
        let mut read = |set, n: usize| -> Result<_, GateError> {
            let line = {
                let (gpu, w, body) = m.body_parts(NAME)?;
                body.arm_bulk(gpu, w, set)?
            };
            from_seed(m)?;
            let row = (Body::prompt(m, &ids[..n])?, m.logits()?);
            let body = m.body_parts(NAME)?.2;
            let copied = body.take_bulk_stats().map(|(lane, _)| lane.experts);
            Ok((line, body.bulk_bytes(), row, copied))
        };
        let least = BULK_LIMITS.least;
        let off = read(Some(false), least - 1)?;
        let under = read(None, least - 1)?;
        let at = read(None, least)?;
        let on = format!("bulk_prompt=on (default) least={least} ");
        ck.line(
            "bulk_unset_is_on",
            off.0 == "bulk_prompt=off (set)"
                && (off.1, off.3) == ((0, 0), None)
                && under.0.starts_with(&on)
                && under.1.1 > 0
                && (under.3, at.3.is_some_and(|n| n > 0)) == (Some(0), true)
                && under.2 == off.2,
            &format!(
                "off {:?}, unset {:?}; {} ids: experts copied {:?}, the row of `off` {}; {least} ids: {:?}",
                off.0,
                under.0,
                least - 1,
                under.3,
                under.2 == off.2,
                at.3
            ),
        );
        Ok(())
    }

    /// The load's bulk prompt under `limits`, or off.
    fn set_limits(m: &mut GpuModel<Body>, limits: Option<BulkLimits>) -> Result<(), GateError> {
        let (gpu, w, body) = m.body_parts(NAME)?;
        match (limits, body.set_bulk(gpu, w, limits)?) {
            (Some(_), Err(why)) => Err(format!("the bulk prompt's buffers: {why}").into()),
            _ => Ok(()),
        }
    }

    /// [`Long`] of the prompt `ids` from the seed, its first draft row paired with `first`, or with its own greedy id.
    fn read_long(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        first: Option<u32>,
    ) -> Result<Long, GateError> {
        from_seed(m)?;
        let next = Body::prompt(m, ids)?;
        let first = first.unwrap_or(next);
        let logits = m.logits()?;
        let (gpu, _, body) = m.body_parts(NAME)?;
        let split = body.take_bulk_stats().map(|(_, s)| (s.copied, s.hosted));
        // The last id's row waits for the first draft.
        let values = body.draft_mut()?.value_rows(gpu, ids.len() - 1)?;
        let mut depths = Vec::with_capacity(MTP_K);
        for j in 1..=MTP_K {
            let drafts = Body::draft(m, (ids.len() - 1) as u32, &[first], j)?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let (_, logits) = body.draft_mut()?.read_last(gpu)?;
            depths.push((drafts[j - 1], logits));
        }
        Ok(Long {
            logits,
            next,
            split,
            depths,
            values,
        })
    }

    /// The greedy id and the logits of the prompt `ids`' last row and of each of [`LONG_STEPS`] steps after it, from the
    /// seed, fed `fed`'s ids or its own.
    fn after_long(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        fed: Option<&Steps>,
    ) -> Result<Steps, GateError> {
        from_seed(m)?;
        let mut steps = vec![(Body::prompt(m, ids)?, m.logits()?)];
        while steps.len() <= LONG_STEPS {
            let at = steps.len() - 1;
            let id = fed.map_or(steps[at].0, |f| f[at].0);
            steps.push((m.step(&[id])?, m.logits()?));
        }
        Ok(steps)
    }

    /// The clauses of the draft after the prompts of `lengths`, run in bulk under `limits`, against the small passes' `want`
    /// (module doc). One length has no median KL to judge: its rows' are printed.
    fn judge_drafts(
        ck: &mut Checks,
        tag: &str,
        (lengths, limits): (&[usize], &BulkLimits),
        got: &[Long],
        want: &[Long],
    ) {
        let mut depths = [const { Vec::new() }; MTP_K];
        let (mut rows, mut ends) = (Vec::new(), Vec::new());
        for (&n, (a, b)) in lengths.iter().zip(got.iter().zip(want)) {
            let mut same = true;
            for (d, (x, y)) in a.depths.iter().zip(&b.depths).enumerate() {
                depths[d].push(if same { kl(&y.1, &x.1) } else { f64::INFINITY });
                same &= x.0 == y.0;
            }
            let last = depths.each_ref().map(|v| format!("{:.3e}", v[v.len() - 1]));
            println!("{tag}_{n}: KL of the draft's rows {}", last.join(" "));
            let error: Vec<f64> = (a.values.chunks(HEAD_256).zip(b.values.chunks(HEAD_256)))
                .map(|(a, b)| rel(a, b).1)
                .collect();
            let mut end = 0;
            for pass in runtime::bulk::passes(n, limits) {
                let from = end;
                end += pass.rows;
                let chunks = (from + pass.chunk..end).step_by(pass.chunk).chain([end]);
                ends.extend(chunks.filter_map(|e| error.get(e - 1)));
            }
            rows.push(median(error));
        }
        if lengths.len() > 1 {
            for (d, (v, band)) in depths.into_iter().zip(DRAFT_KL).enumerate() {
                ck.band(
                    &format!("{tag}_draft_d{}_median_kl", d + 1),
                    "median KL(small passes || bulk) of the draft's row over the lengths",
                    median(v),
                    band,
                );
            }
        }
        let class = "relative error of the draft cache's value rows";
        let worst = rows.into_iter().max_by(f64::total_cmp).unwrap_or(f64::NAN);
        ck.band(&format!("{tag}_draft_rows"), class, worst, DRAFT_ROW);
        println!("{tag}: {} rows end a chunk: {ends:.3?}", ends.len());
        ck.band(
            &format!("{tag}_draft_chunk_ends"),
            class,
            median(ends),
            DRAFT_ROW,
        );
    }

    /// The upper median; not a number of none, which no band passes.
    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    }

    /// The clauses of the steps after a long prompt against the small passes' `want`.
    fn judge_after(ck: &mut Checks, tag: &str, got: &Steps, want: &Steps) {
        for (i, (a, b)) in got.iter().zip(want).enumerate().skip(1) {
            ck.band(
                &format!("{tag}_step{i}_kl"),
                "KL(small passes || bulk) of a step after the prompt",
                kl(&b.1, &a.1),
                LONG_KL,
            );
        }
    }

    /// KL divergence of two rows of logits, nats.
    fn kl(p: &[f32], q: &[f32]) -> f64 {
        let log_sum = |x: &[f32]| {
            let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = x.iter().map(|&v| f64::from(v - m).exp()).sum();
            s.ln() + f64::from(m)
        };
        let (zp, zq) = (log_sum(p), log_sum(q));
        p.iter()
            .zip(q)
            .map(|(&a, &b)| {
                let (la, lb) = (f64::from(a) - zp, f64::from(b) - zq);
                la.exp() * (la - lb)
            })
            .sum()
    }

    /// The next-token draft's arm (module doc): its own load; each prompt's depths against the reference's taps; p300's
    /// greedy walks as the draft's windows against the walk as steps; the FAIL-first of the draft's inputs.
    fn mtp_arm(
        ck: &mut Checks,
        (file, draft): (At<'_>, &str),
        set: &TapSet,
    ) -> Result<(), GateError> {
        let t = Instant::now();
        let found = Instant::now();
        let source = draft_source(Path::new(file.path), file.ask())?
            .ok_or_else(|| format!("{NAME}: {file} holds no next-token block"))?;
        println!(
            "{NAME}: the next-token block is in {} (found in {:.2} s)",
            source.describe(),
            found.elapsed().as_secs_f64()
        );
        ck.line(
            "mtp_block_read_in_place",
            source.in_place() == !file.path.ends_with(".gguf"),
            &source.describe(),
        );
        let mut model = open_drafted(file, &source, false)?;
        println!(
            "{NAME}: drafted load of {file} with {} in {:.1} s, resident {} bytes",
            source.describe(),
            t.elapsed().as_secs_f64(),
            model.resident_bytes()
        );
        for name in taps::PROMPTS {
            let p = set.prompt(name)?;
            model.reset()?;
            let first = Body::prompt(&mut model, &p.ids("prompt_ids")?)?;
            let want = p.ids("trunk.first")?[0];
            ck.line(
                &format!("mtp_{name}_first"),
                first == want,
                &format!("the trunk's {first}, the reference's {want}"),
            );
            let depths = mtp_depths(&mut model, &p, first)?;
            judge_depths(
                ck,
                (&format!("mtp_{name}"), file.six),
                (first, want),
                &depths,
            );
        }
        let p300 = set.prompt("p300")?;
        let ids = p300.ids("prompt_ids")?;
        let mut start = |m: &mut GpuModel<Body>| {
            m.reset()?;
            Body::prompt(m, &ids)
        };
        let plain = greedy_steps(&mut model, &mut start, MTP_WALK)?;
        for k in 1..=MTP_K {
            let t = Instant::now();
            let (got, acc) = greedy_mtp(&mut model, &mut start, MTP_WALK, (k, None))?;
            println!(
                "p300: draft walk k={k} in {:.2} s: windows {} kept {:?} accept {}",
                t.elapsed().as_secs_f64(),
                got.windows,
                got.kept,
                acc.line()
            );
            judge_drafted(
                ck,
                &format!("mtp_walk_k{k}"),
                (&got.ids, &got.logits, &got.kept),
                (&plain.ids, &plain.logits),
            );
            if k == MTP_K {
                for (j, floor) in MTP_ACCEPT.iter().enumerate() {
                    ck.line(
                        &format!("mtp_walk_k{k}_accept_d{}", j + 1),
                        acc.rate(j) >= *floor,
                        &format!(
                            "{:.3} of {} kept (floor {floor})",
                            acc.rate(j),
                            acc.proposed[j]
                        ),
                    );
                }
            }
        }
        // The serving walk: up to [`MTP_K`] drafts that stop on their probability, some windows none at all.
        let (got, acc) = greedy_mtp(&mut model, &mut start, MTP_WALK, (MTP_K, Some(SURE)))?;
        println!(
            "p300: draft walk k<={MTP_K} at {SURE:?}: windows {} kept {:?} accept {}",
            got.windows,
            got.kept,
            acc.line()
        );
        judge_drafted(
            ck,
            "mtp_walk_sure",
            (&got.ids, &got.logits, &got.kept),
            (&plain.ids, &plain.logits),
        );
        // The last window alone may be short of a second draft for want of ids owed.
        ck.line(
            "mtp_walk_sure_stops_windows",
            acc.proposed[0] < got.windows || acc.proposed[1] + 1 < acc.proposed[0],
            &format!(
                "{:?} drafts verified by depth in {} windows",
                acc.proposed, got.windows
            ),
        );
        state_under_draft(ck, &mut model, &mut start, &plain.ids)?;
        // The defects' walks: the ids stay the steps' whatever the drafts (the verify keeps them).
        for (mutant, tag) in [
            (Mutant::HiddenRow, "hidden_row_before"),
            (Mutant::NoInputNorms, "no_input_norms"),
            (Mutant::TrunkDepth, "trunk_row_at_depth2"),
        ] {
            model
                .body_parts(NAME)?
                .2
                .draft_mut()?
                .set_mutant(Some(mutant));
            let got = greedy_mtp(&mut model, &mut start, MTP_WALK, (MTP_K, None));
            model.body_parts(NAME)?.2.draft_mut()?.set_mutant(None);
            let (got, acc) = got?;
            println!(
                "p300: draft walk k={MTP_K}, {tag}: windows {} kept {:?} accept {}",
                got.windows,
                got.kept,
                acc.line()
            );
            let diff = got.ids.iter().zip(&plain.ids).position(|(a, b)| a != b);
            ck.line(
                &format!("mtp_walk_{tag}_greedy"),
                diff.is_none() && got.ids.len() == plain.ids.len(),
                &format!(
                    "{} ids against {}, first off at {diff:?}",
                    got.ids.len(),
                    plain.ids.len()
                ),
            );
            if mutant == Mutant::NoInputNorms {
                let below = (0..2).any(|j| acc.rate(j) < MTP_ACCEPT[j]);
                ck.line(
                    &format!("failfirst_mtp_{tag}_accept"),
                    below,
                    &format!(
                        "kept {:.3} / {:.3} against the floors {:?} red",
                        acc.rate(0),
                        acc.rate(1),
                        MTP_ACCEPT
                    ),
                );
            }
        }
        // FAIL-first: each defect of the draft's inputs turns its depth's taps red on p300.
        let mutants = [
            (Mutant::HiddenRow, 1, "hidden_row_before"),
            (Mutant::NoInputNorms, 1, "no_input_norms"),
            (Mutant::TrunkDepth, 2, "trunk_row_at_depth2"),
        ];
        for (mutant, depth, tag) in mutants {
            model
                .body_parts(NAME)?
                .2
                .draft_mut()?
                .set_mutant(Some(mutant));
            let depths = start(&mut model)
                .map_err(GateError::from)
                .and_then(|first| mtp_depths(&mut model, &p300, first));
            model.body_parts(NAME)?.2.draft_mut()?.set_mutant(None);
            let d = &depths?[depth - 1];
            let logit_band = mtp_logit_max_abs(file.six);
            let red = d.out_cos < MTP_OUT_COS && d.logit_max > logit_band;
            ck.line(
                &format!("failfirst_mtp_{tag}"),
                red,
                &format!(
                    "depth {depth}: out cosine {:.6} (band {MTP_OUT_COS}) and logits max |delta| {:.3} (band \
                     {logit_band}) red",
                    d.out_cos, d.logit_max
                ),
            );
        }
        let mut reads = draft_reads(&mut model, &ids)?;
        drop(model);
        // The twin's file holds eight-bit words: its folder is read under the same.
        let eight = At { six: false, ..file };
        if file.six {
            let source = draft_source(Path::new(eight.path), eight.ask())?
                .ok_or_else(|| format!("{NAME}: {eight} holds no next-token block"))?;
            reads = draft_reads(&mut open_drafted(eight, &source, false)?, &ids)?;
        }
        let mut moving = open_drafted(file, &source, true)?;
        resident_windows(ck, &mut moving, &ids, &plain)?;
        drop(moving);
        twin_arm(ck, (eight, draft), &reads, &ids)
    }

    /// The stored arm (module doc): p8 over the folder's own BF16 words; how many clauses failed.
    fn stored_arm(lay: &Layout) -> Result<usize, GateError> {
        let opened =
            folder::open_untokenized::<Stored>(Path::new(taps::REAL_MODEL), Ask::default())?;
        let sets = (STORED_SERVED, &[EIGHT_SERVED][..]);
        p8_arm(lay, ("stored_", sets), (opened.header, Some(opened.source)))
    }

    /// p8 over the load of `opened`, free and forced, against the served set `own` of its words, and nearer it than `others`
    /// ([`nearest_own`]), every clause named with `arm` before it; how many failed.
    fn p8_arm(
        lay: &Layout,
        (arm_name, (own, others)): (&'static str, (Served, &[Served])),
        opened: Header,
    ) -> Result<usize, GateError> {
        let t0 = Instant::now();
        let p8 = TapSet::named(own.0, own.1)?.prompt(taps::PROMPTS[0])?;
        let (mut model, _) = open_header(opened, (None, false))?;
        let mut ck = Checks {
            arm: arm_name,
            ..Checks::default()
        };
        let (ids, fed) = (p8.ids("prompt_ids")?, p8.ids("gen_ids")?);
        for forced in [false, true] {
            arm(&mut model, lay, forced)?;
            let routes = forced.then_some(Forced {
                p: &p8,
                boundary: None,
            });
            let seen = walk(&mut model, lay, (&ids, &fed), routes, true)?;
            judge(&mut ck, lay, (taps::PROMPTS[0], forced), &p8, &seen)?;
        }
        nearest_own(&mut ck, &mut model, lay, (own, others))?;
        ck.summary(t0.elapsed().as_secs_f64());
        Ok(ck.failed)
    }

    /// The published quantized file at `path` alone (module doc): the bulk prompt's long arm, its small passes the
    /// reference.
    fn file_arm(path: &str, t0: Instant) -> Result<(), GateError> {
        if !path.ends_with(".gguf") {
            return Err(format!("{NAME}: {path}: the `gguf` arm reads a .gguf").into());
        }
        let set = TapSet::named(EIGHT.real, EIGHT.served)?;
        let prompts: Vec<(&str, Prompt)> = taps::PROMPTS
            .iter()
            .map(|&n| Ok((n, set.prompt(n)?)))
            .collect::<Result<_, GateError>>()?;
        let mut ck = Checks::default();
        bulk_long_arm(&mut ck, At { path, six: false }, &prompts)?;
        ck.summary(t0.elapsed().as_secs_f64());
        if ck.failed > 0 {
            return Err(checks_failed());
        }
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let t0 = Instant::now();
        bloomery_gpu_gates::pin_step_thread(NAME)?;
        if let (Some(path), Some("gguf")) =
            (std::env::args().nth(1), std::env::args().nth(2).as_deref())
        {
            return file_arm(&path, t0);
        }
        let path = std::env::args()
            .nth(1)
            .ok_or("usage: gate_mistral5_real <the real checkpoint folder, or a .gguf of it> <the twin arm's draft file>")?;
        let draft_file = std::env::args().nth(2).ok_or(
            "usage: gate_mistral5_real <the real checkpoint folder, or a .gguf of it> <a GGUF of its next-token \
             block (generate_mistral5 --write-draft), the twin arm's source>",
        )?;
        // The words a load of this build takes unset, unless the third argument names them.
        let words = match std::env::args().nth(3).as_deref() {
            None if bloomery_gpu_gates::model_file::ask(None).six => &SIX,
            None | Some("eight") => &EIGHT,
            Some("six") => &SIX,
            Some(other) => {
                return Err(
                    format!("{NAME}: `{other}`: the third argument is `six` or `eight`").into(),
                );
            }
        };
        let file = At {
            path: &path,
            six: words.six,
        };
        let set = TapSet::named(words.real, words.served)?;
        let hp = Hparams::read(&header_at(file)?.0).map_err(|e| format!("{NAME}: header: {e}"))?;
        let blocks = hp.layout.blocks();
        let lay = Layout {
            blocks: blocks.len(),
            moe: blocks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.ffn == Ffn::Moe)
                .map(|(i, b)| {
                    b.ffn_at
                        .map(|s| (i, s))
                        .ok_or("an E block with no FFN index")
                })
                .collect::<Result<_, _>>()?,
            sublayers: hp.layout.sublayers(),
        };
        let (mut model, n_l) = open(file, (None, false))?;
        // The drafted walks' row states, before the first capture (the step's delta names the buffer it holds).
        {
            let (gpu, _, body) = model.body_parts(NAME)?;
            body.arm_verify(gpu, DRAFT_KS[DRAFT_KS.len() - 1] + 1)?;
        }
        println!(
            "{NAME}: {file} placed in {:.1} s: card experts a block {n_l:?}, resident {} bytes, ctx {CTX}",
            t0.elapsed().as_secs_f64(),
            model.resident_bytes()
        );
        let mut ck = Checks::default();
        let prompts: Vec<(&str, Prompt)> = taps::PROMPTS
            .iter()
            .map(|&n| Ok((n, set.prompt(n)?)))
            .collect::<Result<_, GateError>>()?;
        {
            let (gpu, _, body) = model.body_parts(NAME)?;
            let again = body.arm_verify(gpu, 2);
            ck.line(
                "verify_armed_twice_is_refused",
                again.is_err(),
                &format!("{:?}", again.err().map(|e| e.to_string())),
            );
        }
        // Drafts as the captured verifies serving runs, before the taps are armed (a tapped load walks a verify eagerly).
        Body::capture_verifies(&mut model)?;
        drafted_clauses(
            &mut ck,
            &mut model,
            ("captured_p64", &prompts[1].1.ids("prompt_ids")?),
            (DRAFT_IDS, &CAPTURED_KS),
            NAME,
        )?;
        let mut plan_walks = Vec::new();
        // The serving step, before the taps put it on one stream.
        let split = {
            let p = &prompts[1].1;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            walk(&mut model, &lay, (&ids, &fed), None, false)?
        };
        split_graph(&mut ck, &model, &hp)?;
        arm(&mut model, &lay, false)?;
        for (name, p) in &prompts {
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let t = Instant::now();
            let (free, states) = walk_states(&mut model, &lay, (&ids, &fed), None, true)?;
            println!("{name}: free walk in {:.2} s", t.elapsed().as_secs_f64());
            judge(&mut ck, &lay, (name, false), p, &free)?;
            let passes = free.into_iter().map(|s| (s.logits, s.argmax)).collect();
            plan_walks.push(Walked { passes, states });
        }
        for (k, (s, (g, _))) in split.iter().zip(&plan_walks[1].passes).enumerate() {
            let (same, d) = bits(&s.logits, g);
            ck.line(
                &format!("{}_two_streams_are_one_pass{k}", prompts[1].0),
                same,
                &format!("bit for bit (max |delta| {d:.2e})"),
            );
        }
        drop(split);
        // The prompt as the load's pass against the prompt as steps (the free walks above).
        for ((name, p), want) in prompts.iter().zip(&plan_walks) {
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let t = Instant::now();
            let got = walk_pass(&mut model, (&ids, &fed), None)?;
            println!("{name}: pass walk in {:.2} s", t.elapsed().as_secs_f64());
            // p8 alone is a unit the gemv's columns hold, whose arithmetic is the steps' own.
            let exact = ids.len() <= GEMV_COLS;
            judge_pass(&mut ck, (&format!("pass_{name}"), exact), &got, want)?;
            judge_ref_logits(&mut ck, &format!("pass_{name}"), p, &got.passes, None)?;
        }
        // FAIL-first: the GDP state dropped inside p300 must turn the pass's state clause red, wherever it is dropped.
        {
            let (name, p) = &prompts[prompts.len() - 1];
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let want = &plan_walks[prompts.len() - 1];
            for cut in STATE_DROPS {
                let got = walk_pass(&mut model, (&ids, &fed[..0]), Some(cut))?;
                let d = max_abs(&got.passes[0].0, &want.passes[0].0);
                let (state, _) = state_dist(&got, want)?;
                ck.line(
                    &format!("failfirst_pass_{name}_state_dropped_at{cut}"),
                    state > GDP_STATE_REL,
                    &format!(
                        "the GDP state zeroed at position {cut}: {state:.3e} over {GDP_STATE_REL} red (logit max |delta| {d:.3e})"
                    ),
                );
            }
        }
        // Drafts: p64's greedy walk as verifies, against the walk as steps, and the take-back's FAIL-first.
        {
            let (name, p) = &prompts[1];
            let ids = p.ids("prompt_ids")?;
            drafted_clauses(
                &mut ck,
                &mut model,
                (name, &ids),
                (DRAFT_IDS, &DRAFT_KS),
                NAME,
            )?;
        }
        // The captured step against the eager one.
        {
            let p = &prompts[0].1;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            model.set_mode(StepMode::Eager);
            let eager = walk(&mut model, &lay, (&ids, &fed), None, false)?;
            model.set_mode(StepMode::Graph);
            for (k, (e, (g, _))) in eager.iter().zip(&plan_walks[0].passes).enumerate() {
                let (same, d) = bits(&e.logits, g);
                ck.line(
                    &format!("p8_graph_is_eager_pass{k}"),
                    same,
                    &format!("bit for bit (max |delta| {d:.2e})"),
                );
            }
        }
        arm(&mut model, &lay, true)?;
        for (name, p) in &prompts {
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            let forced = Forced { p, boundary: None };
            let seen = walk(&mut model, &lay, (&ids, &fed), Some(forced), true)?;
            judge(&mut ck, &lay, (name, true), p, &seen)?;
        }
        let others: &[Served] = if words.six {
            &[EIGHT_SERVED, STORED_SERVED]
        } else {
            &[STORED_SERVED]
        };
        let own = (words.real, words.served);
        nearest_own(&mut ck, &mut model, &lay, (own, others))?;
        let p8 = &prompts[0].1;
        let (ids8, fed8) = (p8.ids("prompt_ids")?, p8.ids("gen_ids")?);
        // The two tiers' arithmetic against the acts-off taps (their routes forced).
        let off = TapSet::named(words.real, words.acts_off)?.prompt("p8")?;
        let s = walk(&mut model, &lay, (&ids8, &fed8[..0]), only(&off), true)?;
        let (resid, sub, moe, other) = layer_dist(&lay, &s[0], &off, 0)?;
        println!(
            "activation path (information): p8 prompt against acts off, routes forced: E update {moe:.3e} other {other:.3e}"
        );
        ck.band(
            &format!("p8_acts_off_resid_l2@{sub}"),
            "acts_off_resid_l2",
            resid,
            ACTS_OFF_RESID,
        );
        // Routes at the tiers' boundary: each E block's last card expert and first host expert forced into its first two
        // slots, against the same routes at the smaller card shares below (where both are the host's).
        let at_plan = walk(
            &mut model,
            &lay,
            (&ids8, &fed8),
            at_boundary(p8, &n_l),
            false,
        )?;
        // FAIL-first: each defect turns a clause red (p8's prompt, routes forced).
        for (set_name, clause) in words.mutants {
            let mutant = TapSet::named(words.real, set_name)?.prompt("p8")?;
            let s = walk(&mut model, &lay, (&ids8, &fed8[..0]), only(&mutant), true)?;
            let (resid, sub, moe, _) = layer_dist(&lay, &s[0], &mutant, 0)?;
            let red = match clause {
                "resid_l2" => resid > FORCED.resid_l2,
                _ => moe > FORCED.update_moe_l2,
            };
            ck.line(
                &format!("failfirst_{set_name}"),
                red,
                &format!("{clause} red against the defect: resid_l2 {resid:.3e}@{sub}, E update {moe:.3e}"),
            );
        }
        model.body_parts(NAME)?.2.cut_host_slots(Some(0))?;
        let s = walk(&mut model, &lay, (&ids8, &fed8[..0]), only(p8), true)?;
        model.body_parts(NAME)?.2.cut_host_slots(None)?;
        let (_, _, moe, _) = layer_dist(&lay, &s[0], p8, 0)?;
        ck.line(
            "failfirst_host_returns_zeros",
            moe > FORCED.update_moe_l2,
            &format!("the host tier's slots unrun: E update l2 {moe:.3e} red"),
        );
        ck.line(
            "launches_as_served",
            bloomery_gpu_gates::launches_as_served(model.gpu()),
            "the counts are on the line above",
        );
        drop(model);
        // Split invariance: smaller card shares, and the plan's share ordered by the shipped rank, give the plan's ids and
        // its logits within the band, free and with the boundary routes forced.
        let routed = lay.moe.len() as u64;
        for (tag, cap, ranked) in [
            (format!("split{}", routed * 128), Some(routed * 128), false),
            ("split0".to_owned(), Some(0), false),
            ("rank".to_owned(), None, true),
        ] {
            let t = Instant::now();
            let (mut m, n_cap) = open(file, (cap, ranked))?;
            println!(
                "{tag}: card experts a block {:?} (opened in {:.1} s)",
                n_cap.iter().filter(|&&n| n > 0).collect::<Vec<_>>(),
                t.elapsed().as_secs_f64()
            );
            let mut pairs = Vec::new();
            for ((name, p), want) in prompts.iter().zip(&plan_walks) {
                let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
                let got = walk(&mut m, &lay, (&ids, &fed), None, false)?;
                pairs.push((format!("{tag}_{name}"), got, want.passes.clone()));
            }
            // The pass at this card share (at 0 every routed slot is the host union's) against the plan's steps.
            {
                let (name, p) = &prompts[prompts.len() - 1];
                let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
                let got = walk_pass(&mut m, (&ids, &fed), None)?;
                for (k, ((gl, ga), (wl, wa))) in got
                    .passes
                    .iter()
                    .zip(&plan_walks[prompts.len() - 1].passes)
                    .enumerate()
                {
                    ck.band(
                        &format!("{tag}_pass_{name}_pass{k}_logit_max_abs"),
                        "split_pass_logit_max_abs",
                        max_abs(gl, wl),
                        SPLIT_LOGIT_MAX_ABS,
                    );
                    ck.line(
                        &format!("{tag}_pass_{name}_pass{k}_greedy"),
                        ga == wa,
                        &format!("pass {ga} plan's steps {wa}"),
                    );
                }
            }
            arm(&mut m, &lay, true)?;
            if ranked {
                // The boundary routes name the id prefix's last card and first host expert, a boundary the ranked plan
                // does not have (it moves each block's hottest experts, the ones the routes pick, between the tiers):
                // its arithmetic is judged instead against the reference's taps, the reference's routes forced, in the
                // forced arm's bands (the two tiers' arithmetic alone, whichever tier holds each expert).
                for (name, p) in &prompts {
                    let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
                    let forced = Forced { p, boundary: None };
                    let seen = walk(&mut m, &lay, (&ids, &fed), Some(forced), true)?;
                    judge(&mut ck, &lay, (&format!("{tag}_{name}"), true), p, &seen)?;
                }
            } else {
                let got = walk(&mut m, &lay, (&ids8, &fed8), at_boundary(p8, &n_l), false)?;
                let want = at_plan
                    .iter()
                    .map(|s| (s.logits.clone(), s.argmax))
                    .collect();
                pairs.push((format!("{tag}_p8_boundary"), got, want));
                // FAIL-first: the two slots one expert past the boundary, what a share reads that maps a route to its
                // neighbour's slot.
                let past: Vec<u64> = n_l.iter().map(|&n| n + u64::from(n > 0)).collect();
                let off = walk(&mut m, &lay, (&ids8, &fed8), at_boundary(p8, &past), false)?;
                let near = off
                    .iter()
                    .zip(&at_plan)
                    .map(|(g, w)| max_abs(&g.logits, &w.logits))
                    .fold(f64::INFINITY, f64::min);
                ck.line(
                    &format!("failfirst_{tag}_boundary_one_off"),
                    near > SPLIT_BOUNDARY_LOGIT_MAX_ABS,
                    &format!("each forced slot one expert off: every pass's logits red, the nearest {near:.3e}"),
                );
            }
            for (at, got, want) in pairs {
                let (class, band) = if at.ends_with("_boundary") {
                    ("split_boundary_logit_max_abs", SPLIT_BOUNDARY_LOGIT_MAX_ABS)
                } else {
                    ("split_logit_max_abs", SPLIT_LOGIT_MAX_ABS)
                };
                for (k, (g, (wl, wa))) in got.iter().zip(&want).enumerate() {
                    ck.band(
                        &format!("{at}_pass{k}_logit_max_abs"),
                        class,
                        max_abs(&g.logits, wl),
                        band,
                    );
                    // The boundary routes are not the model's, so its top two can sit close: the greedy id is judged
                    // where the plan's gap is above twice the band (each logit moves at most the band); the free arms'
                    // ids are judged everywhere.
                    let top = top20(wl);
                    let gap = f64::from(wl[top[0] as usize] - wl[top[1] as usize]);
                    let judged = !at.ends_with("_boundary") || gap > 2.0 * band;
                    ck.line(
                        &format!("{at}_pass{k}_greedy"),
                        g.argmax == *wa || !judged,
                        &format!(
                            "own {} plan {wa} (plan's top-1 gap {gap:.3}, judged {judged})",
                            g.argmax
                        ),
                    );
                }
            }
        }
        // The shipped default: the residency machine and the prompt stream's `admit`, the levers unset.
        admit_arm(&mut ck, file, &prompts, &plan_walks)?;
        let mtp_set = TapSet::named(words.mtp.0, words.mtp.1)?;
        bulk_arm(&mut ck, file, (&prompts, &mtp_set), &plan_walks)?;
        bulk_long_arm(&mut ck, file, &prompts)?;
        mtp_arm(&mut ck, (file, &draft_file), &mtp_set)?;
        ck.summary(t0.elapsed().as_secs_f64());
        let mut failed = ck.failed + stored_arm(&lay)?;
        if words.six {
            let eight = At { six: false, ..file };
            failed += p8_arm(
                &lay,
                ("eight_", (EIGHT_SERVED, &[SIX_SERVED, STORED_SERVED])),
                header_at(eight)?,
            )?;
        }
        if failed > 0 {
            return Err(checks_failed());
        }
        println!("{NAME}: PASS");
        Ok(())
    }
}
