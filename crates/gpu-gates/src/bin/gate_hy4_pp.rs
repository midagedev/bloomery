//! The Hy4-flash prompt-batch gate: a prompt walked as one batch (`bloomery_gpu_hy4::prompt`: one
//! pass per layer over every row, the projections and the routed experts as grouped int8 GEMMs, the
//! sparse layers' selector and the window layers' staged ring over the call's rows) against the
//! decode chain over the same ids (one id a step, the `Body` of the e2e gate) on the fixture file
//! (five layers, the cut [0, 1, 6, 11, 41]: sparse + dense, sparse + engram + routed, window,
//! window + engram, sparse; window 64, top-k 64).
//!
//! What the two walks differ by, and so how they are held. A Q8_0 projection reads its input in f32
//! in the decode chain's gemv and in int8 blocks of 32 in the batch's GEMM, a rounding of about
//! 0.7 % of each block's largest value: about 1e-2 relative L2 a sub-layer, the size of the gap
//! between the decode chain and the vendor's CPU path (`gate-gpu-hy4-e2e` pins its attention at
//! 1.41e-2 and its feed-forward at 2.12e-2), and the batch's is the vendor's rounding. The free
//! chains then part by the discrete choices that rounding turns (the router's 16 of 512, the
//! selector's kept pools: the fixture's random weights leave both near ties), so a free-chain
//! logits row differs by 0.19 to 0.33 relative L2 (the e2e gate's `σ̂` is 0.16 to 0.42) and stands as a
//! printed measure. The gate holds what a bug moves:
//!
//! - `forced_attention_is_decode`: on each of the five fixture sets (set `e`: 93 ids, past the
//!   64-row window and the selector's kept pools, so the ring's truncation and the indexer's
//!   selection run inside the batch), each layer's attention run alone by the decode chain over the
//!   batch's own normed rows of every position (`attn_norm`), reading the batch's selected rows on a
//!   sparse layer, gives the batch's output at the last row within [`ATTN_BAND`]; the decode chain's
//!   own selection of the same rows is the batch's as a set unless the cut is a tie at the two
//!   scorings' deviation, and the pool scores themselves are within [`SCORE_BAND`].
//! - `forced_ffn_is_decode`: each layer's feed-forward block run alone by the decode chain on the
//!   batch's own normed row (`ffn_norm`) of every position gives the batch's output within
//!   [`FFN_BAND`], and a routed layer's picks are the batch's for every row.
//! - `forced_engram_is_decode`: the decode chain steps the same ids, then runs each engram site
//!   alone, over the rows its last step gathered, on the batch's own input streams of the last row:
//!   the batch's output within [`ENGRAM_BAND`]. A site given another site's or another row's table
//!   rows moves it; no other clause reads what the batch gathered.
//! - `stores_are_read_by_decode`: after the batch walks a prompt, each layer's attention at the next
//!   position run by the decode chain over the stores the batch left (the window ring, the cache,
//!   the index ring, the pooled keys) against the same attention over stores the decode chain
//!   built from the batch's own normed rows, within [`STORE_BAND`], the selection the same or a tie
//!   and its scores within [`SCORE_BAND`]; on the five sets and on the long prompt, so the window
//!   ring and the index ring wrap.
//! - `batch_is_single`: the batch of a prompt against the same batch rule one id a call (`cap` 1:
//!   the same kernels over one row, so no rounding differs and no choice turns): every stage of
//!   every layer of every row, the head's fold and the logits row within [`SINGLE_BAND`], and the
//!   stores read through [`CONT_STEPS`] decode steps fed the same ids, each logits row within the
//!   band. This reads every store the batch writes (the cache rows, the index ring, the pooled
//!   keys, the window ring, the engram history, the position). It runs on the five sets and on a
//!   prompt of [`LONG`] ids (the index ring of 1,027 rows and the window ring wrap, a call of several
//!   walks).
//! - `turns_are_the_chain`: a walk without taps ends each sub-layer in one launch with the next
//!   one's start; its logits after the prompt and after the ids decoded from its stores are the
//!   separate launches' bit for bit, and it counts the turns the layers' kinds give.
//! - `chunking_is_invariant`: the same prompt through a batch whose walks, attention chunks and
//!   feed-forward units are a few rows each gives the large geometry's logits and continuation
//!   within [`CHUNK_BAND`]: on set `e`, on the long prompt and on a prompt of [`BIG`] ids at the
//!   released geometry (4,096 rows a walk and a feed-forward unit).
//!
//! These run twice, a chunk's attention as the decode step's segment launches and as whole rows
//! ([`ATTENTIONS`], `BLOOMERY_PROMPT_ATTENTION`'s words).
//!
//! - `refusals_are_named`: a geometry the kernels cannot hold, a prompt of no id and a prompt past
//!   the context end by name, and the model keeps decoding after the last one.
//!
//! The placed pass (`bloomery_gpu_hy4::prompt_placed`: a placed load's prompt as passes of up to 512
//! rows over the host tier's batch port) is held on the same file with the gate card's budget
//! planned to half the experts, so every routed layer has a host share (`placed_load::levers`), each
//! clause in both of [`ATTENTIONS`], a load a word:
//!
//! - `placed_attention_is_decode`, `placed_ffn_is_decode` and `placed_engram_is_decode`: the five sets
//!   through the placed pass, each layer's attention, feed-forward block and engram site run alone by the whole-card decode chain on
//!   the pass's own rows, within [`ATTN_BAND`] and [`FFN_BAND`] with the router's picks the pass's:
//!   a hosted layer's block is the card's slots and the host's sum added, so a back that leaves the
//!   host's sum out moves every hosted layer's output far past the band.
//! - `placed_pass_is_census`: a prompt of [`PLACED_IDS`] ids through the pass serves each hosted
//!   layer once a walk (`batch_served` = hosted layers x ceil(ids / 512)) over every column
//!   (`batch_cols`), its picks the card's and the host file's (`picks` = `card` + `file`, none
//!   streamed), and the same ids stepped leave the batch counters where they were.
//! - `placed_refusal_leaves_no_rows`: a prompt of other ids refused in its second walk, by an id
//!   past the vocabulary, after that walk's engram rows were named, and a reset: the refusal leaves
//!   reads held ahead on a load whose card holds every expert and none on a load with experts on
//!   the host, which reads no site early, the reset leaves none on either, and the next prompt and
//!   its [`CONT_STEPS`] steps are those of the same prompt before the refusal within
//!   [`SINGLE_BAND`]. Run on both loads. The count is read before the next prompt, which drops the
//!   held reads itself: FAIL-first, a reset that leaves the reader as it stands answers the same
//!   rows and is red by the count alone, and so is a load that reads early beside host experts.
//! - `closing_row_is_the_step`: a closing call (`runtime::prompt::CallEnd::Close`: the prompt's last
//!   id the pass's last row) on the five sets and on [`LONG`] ids, which cross the index ring. The
//!   row it hands over is the row of the same id walked alone after the ids before it, within
//!   [`SINGLE_BAND`]. The checkpoint it leaves stands one id before its end: a cut there and the
//!   last id again, as a closing call of its own and as a step, give the rows a call of the ids
//!   before it and that id give, within [`SINGLE_BAND`]. Against the step's own row it is held as
//!   every pass row is: each block of the closing walk run alone by the decode chain at the last row
//!   within [`ATTN_BAND`], [`FFN_BAND`] and [`ENGRAM_BAND`] (clauses `closing_attention_is_decode`,
//!   `closing_ffn_is_decode`, `closing_engram_is_decode`), and the free chain's distance is printed.
//! - `placed_pass_is_reserved`: the load's resident bytes stand inside the plan's terms with the
//!   pass's bytes as the prompt reserve, the page-locked bytes its stages made are the ones the plan
//!   counts, and a plan that reserves none refuses the load by name.
//! - `placed_residency_follows_the_map`: the same plan loaded under a `mid` word
//!   (`residency_clauses::mid_of` over the plan's card counts, the host set read in: the machine's
//!   source stages its parts from it) runs the common machine, each
//!   machine layer reseeded host experts first (`residency_clauses::host_first_orders`), so host
//!   experts go live in card slots the plan's experts held; the reseed copies experts onto the card
//!   and leaves no entry off its seed, and set `e` through the pass, then fed the `off` load's ids
//!   [`CONT_STEPS`] steps, reads the `off` load's logits rows within [`RESIDENCY_BAND`]. The card's
//!   slots are the live map's only when the side's map copy is the machine's view: FAIL-first
//!   (box), `PlacedHost::residency_parts` handing the machine a fresh upload of the map
//!   (`.mutants/hy4res-map-copy-fresh.patch`), so the handoff and the pass read the load's places
//!   while the slots hold the reseeded experts, moves every hosted layer's sum and the rows far
//!   past the band.
//! - `placed_pass_streams`: the plan with the stream's ring at its floor
//!   (`hy4_pass::streaming_for`) loaded under a `mid` word with walks of [`STREAM_SHAPE`] (several
//!   units in the fronts order), `BLOOMERY_XSTREAM=split` set and the rule driven to stream
//!   ([`SPLIT_COSTS`]); set `e` repeated to [`STREAM_IDS`] ids, one walk: the call streams experts
//!   (`streamed` > 0 in its records), the end counts the layers' sum, every streamed layer's ring
//!   pass joins its streamed experts once a unit and no other layer's joins, the host leaves out
//!   exactly the streamed columns (the census's `streamed`, `picks` = `card` + `file`), each unit
//!   is served once a hosted layer, and each layer's attention and feed-forward block run alone by
//!   the whole-card decode chain on the walk's own rows stand within [`ATTN_BAND`] and
//!   [`FFN_BAND`] (clauses `streamed_attention_is_decode`, `streamed_ffn_is_decode`): a streamed
//!   expert's rows the card's sum leaves out move every streamed layer far past the band.
//!   FAIL-first (box), the call's stream never opened (`.mutants/hy4r5s-stream-begin-skipped.patch`):
//!   `streamed` 0, red.
//! - `placed_pass_beside_bare_layers`: a card budget under which the plan leaves some routed layers
//!   with card experts and some with none (a small card, a long context): the load makes its pass,
//!   and set `e`'s walk passes the two forced halves, then [`CONT_STEPS`] steps. FAIL-first: without
//!   the survey's skip of a layer with no stack on the card, the load is refused.
//! - `placed_pass_attends_by_its_word`: the two words' loads make different bytes of rows, since only
//!   the segment launches keep partials. Without it a word that never reached the pass would walk one
//!   attention twice and pass every clause above.
//! - `whole_pass_is_the_narrow_one`: a load whose card holds every routed expert walks the ids of
//!   each of [`WHOLES`] in units of its shape, and its logits and [`CONT_STEPS`] fed steps are
//!   those of the same load in units of the host union's columns within [`CHUNK_BAND`], in both of
//!   [`ATTENTIONS`], the narrow load's shape under `BLOOMERY_PROMPT_LAST`'s `step`, which closes no
//!   call, and the wide one's under `pass`, which closes them; [`WIDE_SHAPE`]'s are [`WHOLE_SHAPE`]'s bit for bit, in both; each pass's row buffers the bytes the plan counts for its word; a plan and
//!   a load that leave experts on the host refuse the wide unit by name.
//! - `wide_unit_yields_to_the_experts`: plans only, no load. The seat's pick (`hy4_pass::pick`)
//!   takes [`WIDE_SHAPE`] on a machine whose card shares the host's memory and [`WHOLE_SHAPE`] on
//!   one whose card has its own. At the least pool that holds the wide unit, and at the least part
//!   of a roomy pool the card may use, no routed expert is on the host; a byte under either it takes
//!   a narrower unit and still leaves none there. FAIL-first: a pick that does not ask for the whole
//!   card (`card_whole`) keeps the wide unit on a smaller part of the pool and hosts every expert.
//! - `last_word_reaches_the_pick`: plans only. The shape the pick returns runs a prompt's last id by the
//!   word it was given, `pass` or `step`, on a card that holds every routed expert and on one that
//!   leaves some on the host. FAIL-first: a pick whose narrower shapes keep their own word answers
//!   `pass` to `step` on the second.
//!
//! The prompt sets only supply ids: the vendor's dumps are not read as an oracle here. The fixture
//! tier only: the released file (124 GB) does not fit one card and this gate opens the whole-card
//! body, so the real tier ends by name before anything loads.

#[cfg(feature = "hy4")]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = match args.first().map(String::as_str) {
        Some("--lab") => gate::lab(&args[1..]),
        _ => gate::run(),
    };
    bloomery_gpu_gates::exit_with("gate_hy4_pp", run)
}

#[cfg(feature = "hy4")]
#[allow(
    dead_code,
    reason = "the card the gate plans on; the placed clauses read its spec"
)]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "hy4")]
#[allow(
    dead_code,
    reason = "the shared placed-load body; this gate reads the plan's levers, the context, the host \
              configuration, the load line and the resident clause"
)]
#[path = "shared/placed_load.rs"]
mod placed_load;

#[cfg(feature = "hy4")]
#[allow(
    dead_code,
    reason = "the residency clauses serve several gates; this one reads the mid word and the \
              reseed orders"
)]
#[path = "shared/residency_clauses.rs"]
mod residency_clauses;

#[cfg(feature = "hy4")]
mod gate {
    use crate::gate_card;
    use crate::placed_load::{self, CTX as PLACED_CTX, HOST_CFG};
    use crate::residency_clauses;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::host::xstream::{Costs, XLayer, XMode, XReport, XStreamBody};
    use bloomery_gpu::latent::POOL;
    use bloomery_gpu::{Gpu, GpuModel};
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, RefManifest, checks_failed, open_split, verdict};
    use bloomery_gpu_gates::{hy4_pass, hy4_rows};
    use bloomery_gpu_hy4::batch::{
        Cfg, HeldAttention, KeyRows, Prompt, Q_MAX, WalkTaps, stage_width,
    };
    use bloomery_gpu_hy4::{
        Body, PASS_ROWS, PassShape, SHAPES, TAP_STAGES, WHOLE_SHAPE, WIDE_SHAPE, pass_terms,
        prompt, prompt_placed,
    };
    use bloomery_levers::{PromptAttention, PromptLast};
    use model::arch::Arch;
    use model::arch::hy4::place::PlanInputs;
    use model::placement::{UnifiedPool, workstation};
    use refset::arch::hy4::fixture::{self, A, B, C, D, E};
    use refset::arch::prompt_tables;
    use runtime::prompt::CallEnd;

    /// The gate's name: the recipe's and the refusals'.
    const NAME: &str = "gate_hy4_pp";
    /// The recipe that runs it.
    const RECIPE: &str = "gate-gpu-hy4-pp";

    /// The sets whose ids the gate walks, in the order they run.
    const SETS: &[&str] = &[A, B, C, D, E];

    /// The cut's layers and their kinds, (sparse, engram site), in layer order.
    const KINDS: [(bool, bool); 5] = [
        (true, false),
        (true, true),
        (false, false),
        (false, true),
        (true, false),
    ];

    /// The pools the fixture's selector keeps beside the open one: top-k 64 rows over pools of 4.
    const KEPT: usize = 15;

    /// The ids of the long prompt: set `e` repeated, past the index ring (1,027 rows) and many
    /// windows of 64.
    const LONG: usize = 1_100;
    /// The ids of the big prompt: two walks of the released geometry (4,096 rows, then 104), the
    /// first's experts over a full route table.
    const BIG: usize = 4200;
    /// The ids of the placed pass's census prompt: three walks of the pass's rows (512, 512, 76).
    const PLACED_IDS: usize = 1_100;
    /// The card-whole passes, each with its ids and its load's positions: one walk of
    /// [`WHOLE_SHAPE`], short of its unit; and a full walk of [`WIDE_SHAPE`], whose slots fill a
    /// route table, with a short one after it.
    const WHOLES: [(PassShape, usize, u64); 2] = [
        (WHOLE_SHAPE, 3_000, PLACED_CTX),
        (WIDE_SHAPE, WIDE_SHAPE.rows + 904, 3 * PLACED_CTX),
    ];
    /// The streaming clause's walks: four units of a quarter of the pass's rows, so a walk of the
    /// fronts order holds four units in flight and its last is short.
    const STREAM_SHAPE: PassShape = PassShape::walk(PASS_ROWS / 4, 4);
    /// The streaming clause's ids: one walk of [`STREAM_SHAPE`] whose last unit is short.
    const STREAM_IDS: usize = STREAM_SHAPE.walk_rows() - 12;
    /// The streaming clause's fixed rule input: a host column of a tenth of a second, so the
    /// stream's floor sits under one column and every host expert a unit routes streams until the
    /// ring's half or the balance cuts it.
    const SPLIT_COSTS: Costs = Costs {
        host_us_per_col: 1.0e5,
        host_us_fixed: 240.0,
        card_us_fixed: 90.0,
        card_us_per_col: 2.0,
    };
    /// The decode steps after a prompt that read its stores.
    const CONT_STEPS: usize = 8;
    /// Positions of every store: the big prompt and the continuation.
    const CTX: usize = BIG + 64;

    /// Both ways a chunk attends, the lever's words in its order.
    const ATTENTIONS: [PromptAttention; 2] = [PromptAttention::Segments, PromptAttention::Rows];

    /// The rows the tapped batch holds: the long prompt in one walk.
    const TAP_ROWS: usize = LONG;

    /// One id a call: the same kernels over one row.
    const ONE: Cfg = Cfg {
        cap: 1,
        q_rows: 1,
        ffn_rows: 1,
        attention: PromptAttention::Segments,
    };

    /// The geometry of `turns_are_the_chain`: [`LONG`] rows in one feed-forward unit and nine
    /// attention chunks, the last of them short.
    const TURNS: Cfg = Cfg {
        cap: TAP_ROWS,
        q_rows: 128,
        ffn_rows: Cfg::PROMPT.ffn_rows,
        attention: PromptAttention::Segments,
    };

    /// The small geometry of `chunking_is_invariant`: walks of 40 rows, attention chunks of 16 and
    /// feed-forward units of 24, so set `e` crosses three walks, six chunks and four units a walk.
    const SMALL: Cfg = Cfg {
        cap: 40,
        q_rows: 16,
        ffn_rows: 24,
        attention: PromptAttention::Segments,
    };

    /// A layer's attention run alone by the decode chain over the batch's rows, against the batch's
    /// output at the last row, relative L2: the e2e gate's own distance to the vendor (1.41e-2) is
    /// the same rounding.
    /// PIN(2026-11-19): 1.5 x the worst measured, 1.18e-2 over five sets and five layers.
    const ATTN_BAND: f64 = 1.8e-2;

    /// An engram site run alone by the decode chain on the batch's streams, against the batch's
    /// output, relative L2 of a row's four streams: one projection's activation rounding.
    /// PIN(2026-12-24): 1.5 x the worst measured, 2.67e-3 over two sites, five sets and the
    /// forced, placed, streamed and bare walks.
    const ENGRAM_BAND: f64 = 4.0e-3;

    /// A layer's attention at the position after the prompt, over the batch's stores, against the
    /// decode chain's over stores it built from the same rows, relative L2: the cache rows carry
    /// the batch's GEMM rounding of the key projection.
    /// PIN(2026-11-19): 1.5 x the worst measured, 5.97e-3 over six prompts and five layers.
    const STORE_BAND: f64 = 9.0e-3;

    /// A sparse layer's pool scores of the last row, the batch's against the decode chain's on the
    /// batch's own rows, relative L2: rounding of the key and query projections, which the pooled
    /// keys and the dot carry.
    /// PIN(2026-11-19): 1.5 x the worst measured, 1.04e-2 over sets `e` and the long prompt.
    const SCORE_BAND: f64 = 1.6e-2;

    /// A layer's feed-forward block run alone by the decode chain on the batch's rows, against the
    /// batch's output over the rows, relative L2 (the e2e gate pins the vendor's at 2.12e-2).
    /// PIN(2026-11-19): 1.5 x the worst measured, 1.75e-2 over five sets and five layers.
    const FFN_BAND: f64 = 2.6e-2;

    /// A stage or a logits row of the batch against the same rule one id a call, relative L2: the
    /// same kernels over one row, bit-identical in every run (0 over six prompts, every stage of
    /// every row); the band leaves room for a reduction-order tie and nothing more.
    /// PIN(2026-11-19): measured 0.000e0.
    const SINGLE_BAND: f64 = 1.0e-6;

    /// A logits row of the small geometry against the large one, relative L2: the same kernels over
    /// other row sets, bit-identical in every run (0 on three prompts, 4,200 ids the largest).
    /// PIN(2026-11-19): measured 0.000e0.
    const CHUNK_BAND: f64 = 1.0e-6;

    /// A logits row of the placed load under a reseeded residency machine against the same plan's
    /// load with none, fed the same ids, relative L2: the two differ only in which of a hosted
    /// layer's experts the card's slots sum and which the host's, the card's rule against the
    /// host's, each layer's share inside [`FFN_BAND`] of the whole-card block; a slot the map
    /// misroutes is another expert's rows, of the order of the row itself.
    /// PIN(2026-11-19): 1.5 x the first box run's worst row, 1.654e-1 with the reseeded load's ids
    /// equal to the `off` load's; a map copy the machine does not write (the stale-map mutant) reads
    /// 5.339e-1 and its ids leave the `off` load's at the third id.
    const RESIDENCY_BAND: f64 = 2.5e-1;

    /// The host tier's configuration of the residency clause's load: [`HOST_CFG`] with the host set
    /// read in, which the machine's source stages its parts from (the load refuses a machine over a
    /// set it did not populate, by name). The other loads read no lever and leave the set to fault in.
    const HOST_RESIDENCY: bloomery_levers::HostCfg = bloomery_levers::HostCfg {
        populate: true,
        ..HOST_CFG
    };

    /// `ids` from a reset model as one closing call: its argmax. Refused by name where the call does
    /// not fold.
    fn closed(pm: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GateError> {
        pm.reset()?;
        if !<Body as app::Prompt>::closes(pm, ids.len())? {
            return Err(format!("{NAME}: a call of {} ids does not close", ids.len()).into());
        }
        <Body as app::Prompt>::prompt_call(pm, ids, CallEnd::Close)?
            .ok_or_else(|| "the closing call left no argmax".into())
    }

    /// Clause `closing_row_is_the_step` (the module header) of the prompt `name`: `pm` a placed load.
    fn closing_row_is_the_step(
        pm: &mut GpuModel<Body>,
        name: &str,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "closing_row_is_the_step";
        if !tier::run_clause(&format!("{CLAUSE} set={name}"), Tag::SelfConsistency)? {
            return Ok(true);
        }
        let (&last, before) = ids.split_last().ok_or("a set of no id")?;
        let end = u32::try_from(before.len())?;
        let token = closed(pm, ids)?;
        let row = pm.logits()?;
        // The ids before the last as a call, then the last: walked alone, and as a step.
        let mut after = |step: bool| -> Result<(u32, Vec<f32>), GateError> {
            pm.reset()?;
            prompt_placed(pm, before)?;
            let token = if step {
                pm.step(&[last])?
            } else {
                prompt_placed(pm, &[last])?
            };
            Ok((token, pm.logits()?))
        };
        let (walked, stepped) = (after(false)?, after(true)?);
        // The same from the checkpoint a closing call leaves.
        let mut resumed = |step: bool| -> Result<(u32, Vec<f32>), GateError> {
            closed(pm, ids)?;
            let kept = <Body as app::Keep>::kept(pm, end).at;
            if kept != end {
                return Err(format!("{CLAUSE}: a cut to {end} keeps {kept}").into());
            }
            <Body as app::Keep>::cut(pm, end)?;
            let token = if step {
                pm.step(&[last])?
            } else {
                <Body as app::Prompt>::prompt_call(pm, &[last], CallEnd::Close)?
                    .ok_or("the last id's closing call left no argmax")?
            };
            Ok((token, pm.logits()?))
        };
        let (rewalked, restepped) = (resumed(false)?, resumed(true)?);
        let single = rel(&row, &walked.1);
        let kept = [rel(&rewalked.1, &walked.1), rel(&restepped.1, &stepped.1)];
        let tokens = token == walked.0 && rewalked.0 == walked.0 && restepped.0 == stepped.0;
        let held = tokens && single <= SINGLE_BAND && kept.iter().all(|&r| r <= SINGLE_BAND);
        println!(
            "{CLAUSE} set={name} ids={} closing vs the id walked alone={single:.3e} resumed \
             walk={:.3e} resumed step={:.3e} band={SINGLE_BAND:.1e} tokens_equal={tokens} | free \
             chain vs the step: logits_rel={:.3e} top1 closing={token} step={} {}",
            ids.len(),
            kept[0],
            kept[1],
            rel(&row, &stepped.1),
            stepped.0,
            verdict(held)
        );
        Ok(held)
    }

    /// Clause `placed_refusal_leaves_no_rows` (the module header): `pm` a placed load, `e` set `e`'s
    /// ids.
    fn placed_refusal_leaves_no_rows(
        pm: &mut GpuModel<Body>,
        e: &[u32],
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "placed_refusal_leaves_no_rows";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ids = repeated(e, PLACED_IDS);
        pm.reset()?;
        let first = prompt_placed(pm, &ids)?;
        let (feed, before) = continuation(pm, first, None)?;
        let mut other: Vec<u32> = ids.iter().rev().copied().collect();
        other[PASS_ROWS + 1] = u32::MAX;
        pm.reset()?;
        let refusal = prompt_placed(pm, &other)
            .err()
            .map_or_else(|| "accepted".to_string(), |e| e.to_string());
        let named = refusal.contains("past the embedding's rows");
        let (hosted, left) = {
            let body = pm.body(NAME)?;
            (body.hosted_layers(), body.rows_read_ahead())
        };
        pm.reset()?;
        let kept = pm.body(NAME)?.rows_read_ahead();
        let first = prompt_placed(pm, &ids)?;
        let (got, after) = continuation(pm, first, Some(&feed))?;
        let (w, at) = worst(&after, &before);
        let early = (left > 0) == (hosted == 0);
        let held = named && early && kept == 0 && got == feed && w <= SINGLE_BAND;
        println!(
            "{CLAUSE} ids={PLACED_IDS} hosted_layers={hosted} refusal=\"{refusal}\" reads_held={left} \
             after_reset={kept} ids_equal={} \
             worst_logits_rel={w:.3e} (step {at}) band={SINGLE_BAND:.1e} {}",
            got == feed,
            verdict(held)
        );
        Ok(held)
    }

    /// The ids of set `name`.
    fn set_ids(name: &'static str) -> Result<Vec<u32>, GateError> {
        let path = tier::fixture_set("the prompt batch", &fixture::LCPP, name)?;
        let man = RefManifest::open(&path, &fixture::LCPP)?;
        Ok(prompt_tables::tokens(&man)?.to_vec())
    }

    /// `ids` repeated to `n` ids.
    fn repeated(ids: &[u32], n: usize) -> Vec<u32> {
        ids.iter().copied().cycle().take(n).collect()
    }

    /// The worst relative L2 of the logits rows `a` against `b`, and which row.
    fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f64, usize) {
        a.iter()
            .zip(b)
            .map(|(x, y)| rel(x, y))
            .enumerate()
            .fold(
                (0.0, 0),
                |(w, wi), (i, r)| {
                    if r > w { (r, i) } else { (w, wi) }
                },
            )
    }

    /// Whether the logits rows `a` are `b`'s, bit for bit.
    fn bits_equal(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
        let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
            rows.iter()
                .map(|r| r.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        bits(a) == bits(b)
    }

    /// From the model's current position: [`CONT_STEPS`] decode steps, fed `feed` where given and
    /// its own argmax otherwise; the ids and logits rows after the prompt's own (`first`).
    fn continuation(
        m: &mut GpuModel<Body>,
        first: u32,
        feed: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
        let mut ids = vec![first];
        let mut logits = vec![m.logits()?];
        for j in 0..CONT_STEPS {
            let input = feed.map_or(ids[ids.len() - 1], |f| f[j]);
            ids.push(m.step(&[input])?);
            logits.push(m.logits()?);
        }
        Ok((ids, logits))
    }

    /// `ids` through the batch `p` from a reset model: its argmax.
    fn batch_prompt(m: &mut GpuModel<Body>, p: &mut Prompt, ids: &[u32]) -> Result<u32, GateError> {
        m.reset()?;
        Ok(prompt(m, p, ids)?)
    }

    /// `ids` through the decode chain from a reset model, one id a step: its argmax.
    fn decode_prompt(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GateError> {
        m.reset()?;
        let mut token = 0;
        for &id in ids {
            token = m.step(&[id])?;
        }
        Ok(token)
    }

    /// Row `t` of `stage` of layer `l` in `taps`.
    fn row(taps: &WalkTaps, (l, stage): (usize, usize), t: usize, hidden: usize) -> &[f32] {
        let w = stage_width(stage, hidden);
        &taps.stages[l * TAP_STAGES.len() + stage][t * w..(t + 1) * w]
    }

    /// The tap slot of the stage named `name`.
    fn slot(name: &str) -> usize {
        TAP_STAGES
            .iter()
            .position(|s| *s == name)
            .unwrap_or(usize::MAX)
    }

    /// Two runs' selections of a sparse layer at the position whose live key count is `count`: they
    /// agree when the rows are the same as sets, or differ only where the cut is a tie at the two
    /// scorings' widest deviation, and the pool scores are within [`SCORE_BAND`]. The verdict and
    /// the line that shows it.
    fn selection_agrees(
        count: usize,
        (rows_a, scores_a): (&[u32], &[f32]),
        (rows_b, scores_b): (&[u32], &[f32]),
    ) -> (bool, String) {
        let (mut a, mut b) = (rows_a.to_vec(), rows_b.to_vec());
        a.sort_unstable();
        b.sort_unstable();
        // The pools a row scores: `(c - 1) / 4` of its count `c`, scored when more than the kept.
        let scored = (count - 1) / POOL;
        let (mut dev, mut margin, mut score_rel) = (0.0f32, f32::INFINITY, 0.0f64);
        if scored > KEPT {
            let (x, y) = (&scores_a[..scored], &scores_b[..scored]);
            score_rel = rel(x, y);
            dev = x
                .iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f32::max);
            let mut sorted = y.to_vec();
            sorted.sort_unstable_by(|p, q| q.total_cmp(p));
            margin = sorted[KEPT - 1] - sorted[KEPT];
        }
        let same = a == b;
        let tie = !same && margin <= 2.0 * dev;
        let agree = (same || tie) && score_rel <= SCORE_BAND;
        (
            agree,
            format!(
                "rows {} vs {} same={same} tie={tie} scored_pools={scored} scores_rel={score_rel:.3e} \
                 widest={dev:.3e} cut_margin={margin:.3e}",
                a.len(),
                b.len()
            ),
        )
    }

    /// A walk of `ids` whose taps a clause reads: the whole-card batch's, or the placed pass's. The
    /// model it is given is the whole-card one, whose decode chain the clause runs each block on.
    type TapSource<'a> = dyn FnMut(&mut GpuModel<Body>, &[u32]) -> Result<WalkTaps, GateError> + 'a;

    /// Clause `{kind}_engram_is_decode` of set `name`: the whole-card model decodes `ids`, then runs
    /// every engram site alone, over the rows its last step gathered from the table, on the walk's
    /// input streams of the last row.
    fn engram_is_decode(
        m: &mut GpuModel<Body>,
        name: &str,
        ids: &[u32],
        (kind, taps): (&str, &WalkTaps),
    ) -> Result<bool, GateError> {
        let sites: Vec<usize> = (0..KINDS.len()).filter(|&l| KINDS[l].1).collect();
        let (input, out) = (slot("l_out"), slot("engram_out"));
        let hidden = m.body(NAME)?.hidden();
        m.reset()?;
        for &id in ids {
            m.step(&[id])?;
        }
        let last = ids.len() - 1;
        let (gpu, w, body) = m.body_parts(NAME)?;
        let worst = sites
            .iter()
            .map(|&l| {
                let got = body.engram_alone(gpu, w, l, row(taps, (l - 1, input), last, hidden))?;
                Ok(rel(&got, row(taps, (l, out), last, hidden)))
            })
            .collect::<Result<Vec<f64>, GateError>>()?;
        let pass = !sites.is_empty() && worst.iter().all(|&r| r <= ENGRAM_BAND);
        let cells: Vec<String> = sites
            .iter()
            .zip(&worst)
            .map(|(l, r)| format!("{l}={r:.2e}"))
            .collect();
        println!(
            "{kind}_engram_is_decode set={name} rows={} engram_out_rel=[{}] band={ENGRAM_BAND:.1e} {}",
            ids.len(),
            cells.join(" "),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clauses `{kind}_attention_is_decode`, `{kind}_ffn_is_decode` and
    /// `{kind}_engram_is_decode` of set `name`: a walk (`source`: the whole-card batch for `forced`,
    /// the placed pass for `placed`) runs `ids`, then the whole-card model's decode chain runs each
    /// block alone on the walk's inputs.
    fn forced_is_decode(
        m: &mut GpuModel<Body>,
        name: &str,
        ids: &[u32],
        (kind, source): (&str, &mut TapSource<'_>),
    ) -> Result<bool, GateError> {
        let attn = tier::run_clause(
            &format!("{kind}_attention_is_decode set={name}"),
            Tag::SelfConsistency,
        )?;
        let ffn = tier::run_clause(
            &format!("{kind}_ffn_is_decode set={name}"),
            Tag::SelfConsistency,
        )?;
        let engram = tier::run_clause(
            &format!("{kind}_engram_is_decode set={name}"),
            Tag::SelfConsistency,
        )?;
        if !attn && !ffn && !engram {
            return Ok(true);
        }
        let t = ids.len();
        let taps = source(m, ids)?;
        let sites_ok = !engram || engram_is_decode(m, name, ids, (kind, &taps))?;
        let hidden = m.body(NAME)?.hidden();
        let (gpu, w, body) = m.body_parts(NAME)?;
        let mut ok = true;
        if attn {
            let (norm, out) = (slot("attn_norm"), slot("attn_out"));
            let (mut worst_out, mut cells) = (0.0f64, Vec::new());
            for l in 0..KINDS.len() {
                let rows: Vec<Vec<f32>> = (0..t)
                    .map(|i| row(&taps, (l, norm), i, hidden).to_vec())
                    .collect();
                let theirs = taps.sel[l].as_ref();
                let read = theirs.map(|s| s.0.as_slice());
                let (got, ours) = body.attention_alone(gpu, w, l, &rows, read)?;
                let r = rel(&got, row(&taps, (l, out), t - 1, hidden));
                worst_out = worst_out.max(r);
                cells.push(format!("{l}={r:.2e}"));
                let (Some((rows, scores)), Some((picked, our_scores))) = (theirs, ours) else {
                    continue;
                };
                let (agree, line) = selection_agrees(t, (rows, scores), (&picked, &our_scores));
                ok &= agree;
                println!("  selection set={name} layer={l} {line}");
            }
            let pass = ok && worst_out <= ATTN_BAND;
            println!(
                "{kind}_attention_is_decode set={name} attn_out_rel=[{}] worst={worst_out:.3e} \
                 band={ATTN_BAND:.1e} {}",
                cells.join(" "),
                verdict(pass)
            );
            ok = pass;
        }
        if ffn {
            let (norm, out) = (slot("ffn_norm"), slot("ffn_out"));
            let (mut worst_out, mut cells, mut flips) = (0.0f64, Vec::new(), 0usize);
            for l in 0..KINDS.len() {
                let (mut got, mut want) = (Vec::new(), Vec::new());
                for i in 0..t {
                    let (y, picks) = body.ffn_alone(gpu, w, l, row(&taps, (l, norm), i, hidden))?;
                    got.extend_from_slice(&y);
                    want.extend_from_slice(row(&taps, (l, out), i, hidden));
                    if let Some((mut ours, _)) = picks {
                        ours.sort_unstable();
                        let n = ours.len();
                        let mut theirs = taps.picks[l][i * n..(i + 1) * n].to_vec();
                        theirs.sort_unstable();
                        flips += usize::from(ours != theirs);
                    }
                }
                let r = rel(&got, &want);
                worst_out = worst_out.max(r);
                cells.push(format!("{l}={r:.2e}"));
            }
            let pass = flips == 0 && worst_out <= FFN_BAND;
            println!(
                "{kind}_ffn_is_decode set={name} ffn_out_rel=[{}] worst={worst_out:.3e} \
                 band={FFN_BAND:.1e} pick_mismatches={flips} {}",
                cells.join(" "),
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok && sites_ok)
    }

    /// Clause `stores_are_read_by_decode` of the prompt `name`: after the batch walks `ids`, each
    /// layer's attention at the next position, run by the decode chain over the stores the batch
    /// left, against the same attention over stores the decode chain built from the batch's own
    /// normed rows (the position's input the last row's, any row standing in), reading the cache
    /// rows the first run selected.
    fn stores_are_read_by_decode(
        m: &mut GpuModel<Body>,
        p: &mut Prompt,
        name: &str,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause(
            &format!("stores_are_read_by_decode set={name}"),
            Tag::SelfConsistency,
        )? {
            return Ok(true);
        }
        batch_prompt(m, p, ids)?;
        let t = ids.len();
        let taps = p.taps(m.gpu().stream(), t)?;
        let hidden = m.body(NAME)?.hidden();
        let (gpu, w, body) = m.body_parts(NAME)?;
        let norm = slot("attn_norm");
        let at = u32::try_from(t).map_err(|_| format!("{NAME}: a prompt past u32"))?;
        let (mut ok, mut worst_out, mut cells) = (true, 0.0f64, Vec::new());
        for l in 0..KINDS.len() {
            let mut rows: Vec<Vec<f32>> = (0..t)
                .map(|i| row(&taps, (l, norm), i, hidden).to_vec())
                .collect();
            rows.push(rows[t - 1].clone());
            let (read, sel_b) = body.attention_at(gpu, w, l, (&rows[t], at))?;
            let list = sel_b.as_ref().map(|s| s.0.as_slice());
            let (want, sel_d) = body.attention_alone(gpu, w, l, &rows, list)?;
            let r = rel(&read, &want);
            worst_out = worst_out.max(r);
            cells.push(format!("{l}={r:.2e}"));
            if let (Some(b), Some(d)) = (&sel_b, &sel_d) {
                let (agree, line) = selection_agrees(t + 1, (&b.0, &b.1), (&d.0, &d.1));
                ok &= agree;
                println!("  selection set={name} layer={l} at the next position {line}");
            }
        }
        let pass = ok && worst_out <= STORE_BAND;
        println!(
            "stores_are_read_by_decode set={name} ids={t} attn_rel=[{}] worst={worst_out:.3e} \
             band={STORE_BAND:.1e} {}",
            cells.join(" "),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause `batch_is_single` of the prompt `name`: the batch `p` against the single-id batch
    /// `one` (both tapped), stages, logits and the stores through the
    /// continuation; the free chains' distance from the decode chain prints beside it.
    fn batch_is_single(
        m: &mut GpuModel<Body>,
        (p, one): (&mut Prompt, &mut Prompt),
        name: &str,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause(&format!("batch_is_single set={name}"), Tag::SelfConsistency)? {
            return Ok(true);
        }
        let layers = KINDS.len();
        let stages = layers * TAP_STAGES.len();
        // 1. The single-id arm: one call an id, its stages gathered row by row.
        m.reset()?;
        let mut first = 0;
        let mut single: Vec<Vec<f32>> = vec![Vec::new(); stages];
        let mut single_head = Vec::new();
        let mut single_last = None;
        for &id in ids {
            first = prompt(m, one, &[id])?;
            let t = one.taps(m.gpu().stream(), 1)?;
            for (acc, rows) in single.iter_mut().zip(&t.stages) {
                acc.extend_from_slice(rows);
            }
            single_head = t.head.clone();
            single_last = Some(t);
        }
        let (feed, single_logits) = continuation(m, first, None)?;
        // 2. The batch arm.
        let got = batch_prompt(m, p, ids)?;
        let batch_taps = Some(p.taps(m.gpu().stream(), ids.len())?);
        let (_, batch_logits) = continuation(m, got, Some(&feed))?;
        let (mut stage_worst, mut at) = (0.0f64, String::new());
        let mut head_rel = 0.0;
        if let Some(bt) = &batch_taps {
            for (i, (have, want)) in bt.stages.iter().zip(&single).enumerate() {
                let r = rel(have, want);
                if r > stage_worst {
                    let stage = TAP_STAGES[i % TAP_STAGES.len()];
                    (stage_worst, at) = (r, format!("layer {} {stage}", i / TAP_STAGES.len()));
                }
            }
            head_rel = rel(&bt.head, &single_head);
            // The first stage, in the chain's order, and the first row where the two differ at all.
            let hidden = m.body(NAME)?.hidden();
            let first_diff =
                bt.stages
                    .iter()
                    .zip(&single)
                    .enumerate()
                    .find_map(|(i, (have, want))| {
                        let w = stage_width(i % TAP_STAGES.len(), hidden);
                        let r = (0..ids.len())
                            .find(|&r| have[r * w..(r + 1) * w] != want[r * w..(r + 1) * w])?;
                        Some((i / TAP_STAGES.len(), TAP_STAGES[i % TAP_STAGES.len()], r))
                    });
            if let Some((l, stage, r)) = first_diff {
                println!("  first difference set={name}: layer {l} {stage} at row {r}");
            }
            if let Some(last) = &single_last {
                for (l, (a, b)) in bt.sel.iter().zip(&last.sel).enumerate() {
                    let (Some((ra, sa)), Some((rb, sb))) = (a, b) else {
                        continue;
                    };
                    let scored = ids.len() / POOL;
                    let dev = sa[..scored]
                        .iter()
                        .zip(&sb[..scored])
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    println!(
                        "  selection at the last row set={name} layer={l}: lists_same={} rows={} widest_score={dev:.3e}",
                        ra == rb,
                        ra.len()
                    );
                }
            }
        }
        let (logits_worst, step) = worst(&batch_logits, &single_logits);
        let pass =
            stage_worst <= SINGLE_BAND && head_rel <= SINGLE_BAND && logits_worst <= SINGLE_BAND;
        // 3. The free chains' distance from the decode chain, a measure.
        let decode = decode_prompt(m, ids)?;
        let decode_logits = m.logits()?;
        println!(
            "batch_is_single set={name} ids={} stages_worst={stage_worst:.3e} ({at}) \
             hc_head={head_rel:.3e} logits_worst={logits_worst:.3e} (step {step}) \
             band={SINGLE_BAND:.1e} top1 batch={got} single={first} | free chain vs decode: \
             logits_rel={:.3e} top1 decode={decode} {}",
            ids.len(),
            rel(&batch_logits[0], &decode_logits),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause `chunking_is_invariant` of the prompt `name`.
    fn chunking_is_invariant(
        m: &mut GpuModel<Body>,
        (large, small): (&mut Prompt, &mut Prompt),
        name: &str,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause(
            &format!("chunking_is_invariant set={name}"),
            Tag::SelfConsistency,
        )? {
            return Ok(true);
        }
        let first = batch_prompt(m, large, ids)?;
        let (feed, a) = continuation(m, first, None)?;
        let got = batch_prompt(m, small, ids)?;
        let (_, b) = continuation(m, got, Some(&feed))?;
        let (w, at) = worst(&b, &a);
        let pass = w <= CHUNK_BAND;
        println!(
            "chunking_is_invariant set={name} ids={} worst_logits_rel={w:.3e} (step {at}) \
             band={CHUNK_BAND:.1e} top1 large={first} small={got} {}",
            ids.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// A walk's first id, the ids decoded after it, and the logits after each as bits.
    type Walked = (u32, Vec<u32>, Vec<Vec<u32>>);

    /// `ids` through `p`, then the ids `feed`, or the greedy ones.
    fn walked_bits(
        m: &mut GpuModel<Body>,
        p: &mut Prompt,
        ids: &[u32],
        feed: Option<&[u32]>,
    ) -> Result<Walked, GateError> {
        let first = batch_prompt(m, p, ids)?;
        let (feed, logits) = continuation(m, first, feed)?;
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect();
        Ok((first, feed, logits.iter().map(bits).collect()))
    }

    /// Clause `turns_are_the_chain` of the prompt `name`: a walk whose sub-layers end in one launch
    /// with the next one's start gives the walk of separate launches (`chain`, read under taps) bit
    /// for bit, in the logits after the prompt and in those the stores give after it.
    fn turns_are_the_chain(
        m: &mut GpuModel<Body>,
        p: &mut Prompt,
        (name, ids): (&str, &[u32]),
        chain: &Walked,
    ) -> Result<bool, GateError> {
        if !tier::run_clause(
            &format!("turns_are_the_chain set={name}"),
            Tag::SelfConsistency,
        )? {
            return Ok(true);
        }
        let got = walked_bits(m, p, ids, Some(&chain.1))?;
        // Each chunk of a layer's attention into the feed-forward block, and each block into the
        // next layer's attention but where an engram site stands between.
        let want = KINDS.len() * ids.len().div_ceil(TURNS.q_rows)
            + (1..KINDS.len()).filter(|&l| !KINDS[l].1).count();
        let equal = got.0 == chain.0 && got.2 == chain.2;
        let pass = equal && p.turns() == want;
        println!(
            "turns_are_the_chain set={name} ids={} turns={} want={want} logits={} bits_equal={equal} {}",
            ids.len(),
            p.turns(),
            got.2.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause `refusals_are_named`: the geometries and calls the batch refuses, each by its own
    /// name, and the model decoding after a refused call.
    fn refusals_are_named(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("refusals_are_named", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let mut ok = true;
        let mut check = |what: &str, got: Result<(), String>, want: &str| {
            let (hit, text) = match got {
                Ok(()) => (false, "accepted".to_string()),
                Err(e) => (e.contains(want), e),
            };
            println!("  refusal {what}: {text}");
            ok &= hit;
        };
        let (gpu, w, body) = m.body_parts(NAME)?;
        let try_cfg = |cfg: Cfg| {
            Prompt::new(gpu, w, body, cfg)
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        check(
            "an attention chunk past the index ring",
            try_cfg(Cfg {
                q_rows: Q_MAX + 1,
                ..SMALL
            }),
            "index ring",
        );
        check(
            "a feed-forward unit past the GEMM's slots",
            try_cfg(Cfg {
                ffn_rows: WIDE_SHAPE.rows + 1,
                ..SMALL
            }),
            "slots",
        );
        check(
            "a walk of no row",
            try_cfg(Cfg { cap: 0, ..SMALL }),
            "needs rows",
        );
        let mut p = Prompt::new(gpu, w, body, SMALL)?;
        m.reset()?;
        check(
            "a prompt of no id",
            prompt(m, &mut p, &[])
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "no id",
        );
        let past = vec![ids[0]; CTX + 1];
        check(
            "a prompt past the context end",
            prompt(m, &mut p, &past)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "exceeds the resident cache",
        );
        m.reset()?;
        let first = prompt(m, &mut p, &ids[..8])?;
        let next = m.step(&[first])?;
        println!("  the model decodes after the refusals: {first} then {next}");
        println!("refusals_are_named {}", verdict(ok));
        Ok(ok)
    }

    /// The placed pass's clauses on the fixture: a load with a host share in each of [`ATTENTIONS`],
    /// then the card-whole one. `m` is the whole-card model whose decode chain the forced clauses run
    /// on, `sets` the prompt sets, `e` set `e`'s ids.
    fn placed_pass_clauses(
        m: &mut GpuModel<Body>,
        sets: &[(&str, Vec<u32>)],
        e: &[u32],
    ) -> Result<bool, GateError> {
        let split = open_split(Arch::Hy4, RECIPE)?;
        let inputs = PlanInputs::read(&split)?;
        let machine =
            workstation::placed_on(gate_card::card()?, inputs.hp.n_layer, workstation::SCRATCH);
        let mut ok = true;
        let mut made = [0usize; ATTENTIONS.len()];
        for (attention, bytes) in ATTENTIONS.into_iter().zip(&mut made) {
            println!("the placed pass with attention {}", attention.word());
            let held;
            (held, *bytes) = placed_pass_attending(m, sets, (&inputs, &machine), (e, attention))?;
            ok &= held;
        }
        let told = made[0] != made[1];
        println!(
            "placed_pass_attends_by_its_word row_bytes {}={} {}={} {}",
            ATTENTIONS[0].word(),
            made[0],
            ATTENTIONS[1].word(),
            made[1],
            verdict(told)
        );
        ok &= told;
        ok &= whole_pass_is_the_narrow_one((&inputs, &machine), e)?;
        ok &= wide_unit_yields_to_the_experts((&inputs, &machine))?;
        Ok(ok)
    }

    /// The clauses of the placed pass whose chunks attend by `attention` on loads with a host share, and
    /// the bytes of rows the first load's pass makes: `m` and `sets` as [`placed_pass_clauses`]' own,
    /// `inputs` and `machine` the fixture's, `e` set `e`'s ids.
    fn placed_pass_attending(
        m: &mut GpuModel<Body>,
        sets: &[(&str, Vec<u32>)],
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
        (e, attention): (&[u32], PromptAttention),
    ) -> Result<(bool, usize), GateError> {
        let shape = PassShape::of(PASS_ROWS).attending(attention);
        let ctx = usize::try_from(PLACED_CTX)?;
        let pass_inputs = hy4_pass::inputs_for(inputs, ctx, shape)?;
        let levers = placed_load::levers(&pass_inputs, machine, Tier::Fixture)?;
        let plan = pass_inputs.plan(machine, PLACED_CTX, &levers)?;
        let t = std::time::Instant::now();
        let mut pm = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (&plan, &pass_inputs),
            0,
            HOST_CFG,
            (Some(shape), Residency::Off),
        )?;
        placed_load::load_line(pm.resident_bytes(), inputs.hp.n_layer, t.elapsed());
        let hosted = pm.body(NAME)?.hosted_layers();
        if hosted == 0 {
            return Err(format!(
                "{NAME}: the placed plan holds every expert on the card, so no layer has a host \
                 share to walk the pass over"
            )
            .into());
        }
        let mut ok = true;
        {
            let (gpu, _w, body) = pm.body_parts(NAME)?;
            body.pass_mut()
                .ok_or("the placed load carries its pass")?
                .arm_taps(gpu)?;
        }
        for (name, ids) in sets {
            ok &= forced_is_decode(
                m,
                name,
                ids,
                ("placed", &mut |_m, ids| {
                    pm.reset()?;
                    prompt_placed(&mut pm, ids)?;
                    let pass = pm
                        .body(NAME)?
                        .pass()
                        .ok_or("the placed load carries its pass")?;
                    Ok(pass.taps(pm.gpu().stream(), ids.len())?)
                }),
            )?;
        }
        for (name, ids) in sets {
            ok &= forced_is_decode(
                m,
                name,
                ids,
                ("closing", &mut |_m, ids| {
                    closed(&mut pm, ids)?;
                    let pass = pm
                        .body(NAME)?
                        .pass()
                        .ok_or("the placed load carries its pass")?;
                    Ok(pass.taps(pm.gpu().stream(), ids.len())?)
                }),
            )?;
            ok &= closing_row_is_the_step(&mut pm, name, ids)?;
        }
        ok &= closing_row_is_the_step(&mut pm, "long", &repeated(e, LONG))?;
        ok &= placed_pass_is_census(&mut pm, e, hosted)?;
        ok &= placed_refusal_leaves_no_rows(&mut pm, e)?;
        ok &= placed_pass_is_reserved(&pm, (&plan, &pass_inputs), (inputs, machine, &levers))?;
        let made = pm
            .body(NAME)?
            .pass()
            .ok_or("the placed load carries its pass")?
            .row_bytes();
        if tier::run_clause("placed_residency_follows_the_map", Tag::SelfConsistency)? {
            pm.reset()?;
            let first = prompt_placed(&mut pm, e)?;
            let off = continuation(&mut pm, first, None)?;
            drop(pm);
            ok &= placed_residency_follows_the_map((&plan, &pass_inputs), shape, e, &off)?;
        }
        ok &= placed_pass_streams(m, (inputs, machine), (e, attention))?;
        ok &= placed_pass_beside_bare_layers(m, (inputs, machine), (e, attention))?;
        Ok((ok, made))
    }

    /// Clause `placed_pass_beside_bare_layers` (the module header): `m` the whole-card model whose
    /// decode chain the forced halves run on, `inputs` and `machine` the fixture's, `e` set `e`'s
    /// ids, `attention` the pass's word.
    fn placed_pass_beside_bare_layers(
        m: &mut GpuModel<Body>,
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
        (e, attention): (&[u32], PromptAttention),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "placed_pass_beside_bare_layers";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let shape = PassShape::of(PASS_ROWS).attending(attention);
        let pass_inputs = hy4_pass::inputs_for(inputs, usize::try_from(PLACED_CTX)?, shape)?;
        // The routed layers are those the whole card holds experts of: the dense lead holds none
        // under any plan, so it is never a bare one.
        let whole = pass_inputs.plan(
            machine,
            PLACED_CTX,
            &model::placement::PlanLevers::default(),
        )?;
        let routed: Vec<usize> = (0..whole.n_l.len()).filter(|&l| whole.n_l[l] > 0).collect();
        // The planner fills the layer with the fewest experts first, so between the budgets that
        // leave every routed layer bare and none of them lies one that leaves some.
        let (mut lo, mut hi) = (0u64, machine.cards[0].usable_bytes);
        let (plan, bare) = loop {
            if hi - lo <= 1 {
                return Err(format!(
                    "{CLAUSE}: no card budget under {hi} B leaves some of the routed layers \
                     {routed:?} bare and some not"
                )
                .into());
            }
            let mid = lo + (hi - lo) / 2;
            let levers = model::placement::PlanLevers {
                card_budget_bytes: Some(mid).into(),
                ..model::placement::PlanLevers::default()
            };
            match pass_inputs.plan(machine, PLACED_CTX, &levers) {
                Err(_) => lo = mid,
                Ok(plan) => {
                    let bare: Vec<usize> = routed
                        .iter()
                        .copied()
                        .filter(|&l| plan.n_l[l] == 0)
                        .collect();
                    match bare.len() {
                        0 => hi = mid,
                        n if n == routed.len() => lo = mid,
                        _ => break (plan, bare),
                    }
                }
            }
        };
        println!(
            "  {CLAUSE}: card experts a layer {:?}, bare {bare:?} of the routed {routed:?} at a \
             card budget of {} B",
            plan.n_l,
            lo + (hi - lo) / 2
        );
        let opened = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (&plan, &pass_inputs),
            0,
            HOST_CFG,
            (Some(shape), Residency::Off),
        );
        let mut pm = match opened {
            Ok(pm) => pm,
            Err(e) => {
                println!("{CLAUSE} the load is refused: {e} {}", verdict(false));
                return Ok(false);
            }
        };
        {
            let (gpu, _w, body) = pm.body_parts(NAME)?;
            body.pass_mut()
                .ok_or("the placed load carries its pass")?
                .arm_taps(gpu)?;
        }
        let mut first = 0;
        let halves = forced_is_decode(
            m,
            "e",
            e,
            ("bare", &mut |_m, ids| {
                pm.reset()?;
                first = prompt_placed(&mut pm, ids)?;
                let pass = pm
                    .body(NAME)?
                    .pass()
                    .ok_or("the placed load carries its pass")?;
                Ok(pass.taps(pm.gpu().stream(), ids.len())?)
            }),
        )?;
        let steps = continuation(&mut pm, first, None)?.0.len() - 1;
        println!("{CLAUSE} ids={} steps={steps} {}", e.len(), verdict(halves));
        Ok(halves)
    }

    /// Clause `whole_pass_is_the_narrow_one` (the module header): `inputs` and `machine` the
    /// fixture's, `e` set `e`'s ids.
    fn whole_pass_is_the_narrow_one(
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
        e: &[u32],
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "whole_pass_is_the_narrow_one";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ctx = usize::try_from(PLACED_CTX)?;
        let whole = hy4_pass::inputs_for(inputs, ctx, WHOLE_SHAPE)?.card_whole();
        let half = placed_load::levers(&whole, machine, Tier::Fixture)?;
        let refused = |what: &str, want: &str, got: Result<(), String>| {
            let text = got.err().unwrap_or_else(|| "accepted".to_string());
            println!("  {CLAUSE}: {what}: {text}");
            text.contains(want)
        };
        let mut ok = refused(
            "a plan with a host share",
            "routed experts on the host",
            whole
                .plan(machine, PLACED_CTX, &half)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        );
        // The same split without the pass's word: the load itself refuses the wide unit.
        let plain = hy4_pass::inputs_for(inputs, ctx, WHOLE_SHAPE)?;
        let hosted = plain.plan(machine, PLACED_CTX, &half)?;
        ok &= refused(
            "a load with a host share",
            "on a load with host experts",
            Body::open_placed_with(
                open_split(Arch::Hy4, RECIPE)?,
                (&hosted, &plain),
                0,
                HOST_CFG,
                (Some(WHOLE_SHAPE), Residency::Off),
            )
            .map(|_| ())
            .map_err(|e| e.to_string()),
        );
        let open = |(inputs, ctx): (&PlanInputs, usize),
                    shape: PassShape|
         -> Result<GpuModel<Body>, GateError> {
            let plan = inputs.plan(
                machine,
                u64::try_from(ctx)?,
                &model::placement::PlanLevers::default(),
            )?;
            let m = Body::open_placed_with(
                open_split(Arch::Hy4, RECIPE)?,
                (&plan, inputs),
                0,
                HOST_CFG,
                (Some(shape), Residency::Off),
            )?;
            let body = m.body(NAME)?;
            let hosted = body.hosted_layers();
            if hosted != 0 {
                return Err(format!("{CLAUSE}: {hosted} layers of a whole plan are hosted").into());
            }
            let pass = body.pass().ok_or("the placed load carries its pass")?;
            let (rows, [counted, _]) =
                (pass.row_bytes() as u64, pass_terms(&inputs.hp, ctx, shape)?);
            if rows != counted {
                return Err(format!(
                    "{CLAUSE}: the pass of {shape:?} makes {rows} bytes of rows, the plan counts {counted}"
                )
                .into());
            }
            Ok(m)
        };
        let walk = |load: (&PlanInputs, usize),
                    shape: PassShape,
                    (ids, feed): (&[u32], Option<&[u32]>)|
         -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
            let mut m = open(load, shape)?;
            let closes = <Body as app::Prompt>::closes(&m, ids.len())?;
            if closes != (shape.last == PromptLast::Pass) {
                return Err(format!(
                    "{CLAUSE}: a pass whose last id runs by the word {} closes a call: {closes}",
                    shape.last.word()
                )
                .into());
            }
            m.reset()?;
            let first = prompt_placed(&mut m, ids)?;
            continuation(&mut m, first, feed)
        };
        for (wide, n, ctx) in WHOLES {
            let (ids, ctx) = (repeated(e, n), usize::try_from(ctx)?);
            for attention in ATTENTIONS {
                // The narrow walk runs the same word: the two words' logits differ by their rounding.
                let narrow_shape = SHAPES[0].attending(attention).ending(PromptLast::Step);
                let narrow = hy4_pass::inputs_for(inputs, ctx, narrow_shape)?;
                let (feed, a) = walk((&narrow, ctx), narrow_shape, (&ids, None))?;
                let shape = wide.attending(attention);
                let whole = hy4_pass::inputs_for(inputs, ctx, shape)?.card_whole();
                let (got, b) = walk((&whole, ctx), shape, (&ids, Some(&feed)))?;
                let (w, at) = worst(&b, &a);
                let mut held = w <= CHUNK_BAND && got == feed;
                if wide.rows == WIDE_SHAPE.rows {
                    let half = WHOLE_SHAPE.attending(attention);
                    let inputs = hy4_pass::inputs_for(inputs, ctx, half)?.card_whole();
                    let (ids_half, c) = walk((&inputs, ctx), half, (&ids, Some(&feed)))?;
                    let same = ids_half == got && bits_equal(&b, &c);
                    println!(
                        "{CLAUSE} ids={n} attention={} wide={}x{} against {}x{} bits_equal={same} {}",
                        attention.word(),
                        shape.units,
                        shape.rows,
                        half.units,
                        half.rows,
                        verdict(same)
                    );
                    held &= same;
                }
                ok &= held;
                println!(
                    "{CLAUSE} ids={n} attention={} wide={}x{} narrow={}x{} ids_equal={} \
                     worst_logits_rel={w:.3e} (step {at}) band={CHUNK_BAND:.1e} {}",
                    attention.word(),
                    shape.units,
                    shape.rows,
                    narrow_shape.units,
                    narrow_shape.rows,
                    got == feed,
                    verdict(held)
                );
            }
        }
        let mut m = open((&whole, ctx), WHOLE_SHAPE)?;
        ok &= placed_refusal_leaves_no_rows(&mut m, e)?;
        Ok(ok)
    }

    /// Clause `wide_unit_yields_to_the_experts` (the module header): `inputs` and `machine` the
    /// fixture's.
    fn wide_unit_yields_to_the_experts(
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "wide_unit_yields_to_the_experts";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ctx = usize::try_from(PLACED_CTX)?;
        let levers = model::placement::PlanLevers::default();
        // The pick on a pool of `bytes` (the card's own memory where `None`) of which the card may use
        // `usable`, and the experts its plan leaves on the host.
        let pick = |bytes: Option<u64>, usable: u64| -> Result<(PassShape, u64), GateError> {
            let mut machine = machine.clone();
            *machine.unified_mut() = bytes.map(|bytes| UnifiedPool { bytes });
            machine.cards[0].usable_bytes = usable;
            let picked = hy4_pass::pick(inputs, ctx, &machine, &|i, m| {
                i.plan(m, PLACED_CTX, &levers).map(|_| ())
            })?
            .map_err(|no| no.to_string())?;
            let held = hy4_pass::inputs_for(inputs, ctx, picked.shape)?;
            let plan = held.plan(&machine, PLACED_CTX, &levers)?;
            Ok((picked.shape, plan.host.experts))
        };
        // The least of `0..=hi` bytes at which `at` picks the wide unit, that pick, and the one a byte
        // under it.
        let edge = |mut hi: u64, at: &dyn Fn(u64) -> Result<(PassShape, u64), GateError>| {
            let mut lo = 0u64;
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                match at(mid) {
                    Ok((shape, _)) if shape.rows == WIDE_SHAPE.rows => hi = mid,
                    _ => lo = mid,
                }
            }
            Ok::<_, GateError>((hi, at(hi)?, at(lo)?))
        };
        let card = machine.cards[0].usable_bytes;
        let pool = 2 * card;
        let own = pick(None, card)?;
        let roomy = pick(Some(pool), card)?;
        let (pool_least, pool_held, pool_short) = edge(pool, &|bytes| pick(Some(bytes), card))?;
        let (card_least, card_held, card_short) = edge(card, &|usable| pick(Some(pool), usable))?;
        let wide = (WIDE_SHAPE.attending(own.0.attention), 0);
        let yields =
            |(shape, hosted): (PassShape, u64)| shape.rows < WIDE_SHAPE.rows && hosted == 0;
        let ok = own.0.rows == WHOLE_SHAPE.rows
            && [roomy, pool_held, card_held]
                .iter()
                .all(|held| *held == wide)
            && yields(pool_short)
            && yields(card_short);
        println!(
            "{CLAUSE} own_memory={} (host experts {}) shared={} least_pool={pool_least}B (host experts {}), a byte less={} \
             (host experts {}) least_card={card_least}B (host experts {}), a byte less={} (host experts {}) {}",
            hy4_pass::shape_name(own.0),
            own.1,
            hy4_pass::shape_name(roomy.0),
            pool_held.1,
            hy4_pass::shape_name(pool_short.0),
            pool_short.1,
            card_held.1,
            hy4_pass::shape_name(card_short.0),
            card_short.1,
            verdict(ok)
        );
        let words = last_word_reaches_the_pick((inputs, machine))?;
        Ok(ok && words)
    }

    /// Clause `last_word_reaches_the_pick` (the module header): `inputs` and `machine` the fixture's.
    fn last_word_reaches_the_pick(
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "last_word_reaches_the_pick";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ctx = usize::try_from(PLACED_CTX)?;
        let levers = model::placement::PlanLevers::default();
        // The pick under `last` on a card with memory of its own that may use `usable` bytes of it, and
        // the experts its plan leaves on the host.
        let pick = |last: PromptLast, usable: u64| -> Result<(PassShape, u64), GateError> {
            let mut machine = machine.clone();
            *machine.unified_mut() = None;
            machine.cards[0].usable_bytes = usable;
            let words = (PromptAttention::Segments, last);
            let picked = hy4_pass::pick_worded(words, inputs, ctx, &machine, &|i, m| {
                i.plan(m, PLACED_CTX, &levers).map(|_| ())
            })?
            .map_err(|no| no.to_string())?;
            let held = hy4_pass::inputs_for(inputs, ctx, picked.shape)?;
            let plan = held.plan(&machine, PLACED_CTX, &levers)?;
            Ok((picked.shape, plan.host.experts))
        };
        let whole = machine.cards[0].usable_bytes;
        // The most bytes at which the pick leaves an expert on the host.
        let (mut under, mut hi) = (0u64, whole);
        while hi - under > 1 {
            let mid = under + (hi - under) / 2;
            match pick(PromptLast::Pass, mid) {
                Ok((_, 0)) => hi = mid,
                _ => under = mid,
            }
        }
        let mut ok = true;
        for last in [PromptLast::Pass, PromptLast::Step] {
            for (load, usable, hosts) in [("whole", whole, false), ("hosted", under, true)] {
                let (shape, hosted) = pick(last, usable)?;
                let held = shape.last == last && (hosted > 0) == hosts;
                ok &= held;
                println!(
                    "{CLAUSE} word={} load={load} card={usable}B host_experts={hosted} shape=({}) {}",
                    last.word(),
                    hy4_pass::shape_name(shape),
                    verdict(held)
                );
            }
        }
        Ok(ok)
    }

    /// Clause `placed_pass_streams` (the module header): `m` the whole-card model whose decode chain
    /// the forced halves run on, `inputs` and `machine` the fixture's, `e` set `e`'s ids, `attention`
    /// the pass's word.
    fn placed_pass_streams(
        m: &mut GpuModel<Body>,
        (inputs, machine): (&PlanInputs, &model::placement::Machine),
        (e, attention): (&[u32], PromptAttention),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "placed_pass_streams";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ctx = usize::try_from(PLACED_CTX)?;
        let shape = STREAM_SHAPE.attending(attention);
        let pass_inputs = hy4_pass::streaming_for(inputs, ctx, shape)?;
        let levers = placed_load::levers(&pass_inputs, machine, Tier::Fixture)?;
        let plan = pass_inputs.plan(machine, PLACED_CTX, &levers)?;
        let residency = residency_clauses::mid_of(&plan.n_l).ok_or_else(|| {
            format!("{CLAUSE}: no routed layer holds a pinned expert, a spare and a moving slot")
        })?;
        let mut sm = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (&plan, &pass_inputs),
            0,
            HOST_RESIDENCY,
            (Some(shape), residency),
        )?;
        let hosted = sm.body(NAME)?.hosted_layers();
        {
            let (gpu, _w, body) = sm.body_parts(NAME)?;
            body.set_xstream(gpu, XMode::Split)?;
            body.set_xstream_costs(SPLIT_COSTS)?;
            println!(
                "{CLAUSE} load shape={shape:?} hosted_layers={hosted} xstream={}",
                body.xstream_word()
            );
            body.pass_mut()
                .ok_or("the placed load carries its pass")?
                .arm_taps(gpu)?;
        }
        let ids = repeated(e, STREAM_IDS);
        sm.reset()?;
        let (s0, c0) = census_of(&sm)?;
        prompt_placed(&mut sm, &ids)?;
        let (s1, c1) = census_of(&sm)?;
        let (xlayers, xend, joined) = {
            let body = sm.body_parts(NAME)?.2;
            let (xlayers, xend) = body.take_xstream_records();
            (xlayers, xend, body.take_stream_joined())
        };
        // The walk's own rows, which the forced halves run the decode chain on.
        let decode_ok = forced_is_decode(
            m,
            "e",
            &ids,
            ("streamed", &mut |_m, ids| {
                let pass = sm
                    .body(NAME)?
                    .pass()
                    .ok_or("the placed load carries its pass")?;
                Ok(pass.taps(sm.gpu().stream(), ids.len())?)
            }),
        )?;
        let units = STREAM_IDS.div_ceil(STREAM_SHAPE.rows);
        let records_ok = stream_records_add_up(&xlayers, xend.as_ref(), &joined, units);
        let streamed: usize = xlayers.iter().map(|(_, x)| x.streamed).sum();
        let columns: u64 = xlayers.iter().map(|(_, x)| x.streamed_columns).sum();
        let served = s1.batch_served - s0.batch_served;
        let left_out = c1.streamed - c0.streamed;
        let (picks, card, file) = (c1.picks - c0.picks, c1.card - c0.card, c1.file - c0.file);
        let want_served = (hosted * units) as u64;
        let census_ok = streamed > 0
            && left_out == columns
            && left_out <= card
            && picks == card + file
            && served == want_served;
        println!(
            "{CLAUSE} ids={STREAM_IDS} units={units} streamed={streamed} streamed_columns={columns}              left_out={left_out} picks={picks} card={card} file={file} batch_served={served} (want              {want_served}) records={} {}",
            verdict(records_ok),
            verdict(census_ok)
        );
        let ok = decode_ok && records_ok && census_ok;
        println!("{CLAUSE} {}", verdict(ok));
        Ok(ok)
    }

    /// The host tier's service counters and census of `m` since its load.
    fn census_of(
        m: &GpuModel<Body>,
    ) -> Result<
        (
            bloomery_gpu::host::HybridStats,
            bloomery_gpu::host::census::TierCensus,
        ),
        GateError,
    > {
        let b = m.body(NAME)?;
        let stats = b
            .host_stats()
            .ok_or("a placed load carries the host tier")?;
        let census = b
            .host_census()
            .ok_or("the host tier counts no reads, so the stream's census has no picks to hold")?;
        Ok((stats, census))
    }

    /// One streaming call's records `xlayers` and `xend` and its ring passes `joined` (walk, layer,
    /// experts joined) over walks of `units` units: every streamed layer's ring pass joined its
    /// streamed experts once a unit, no other layer's did, and the end counts the layers' sum. Each
    /// disagreement is printed by name.
    fn stream_records_add_up(
        xlayers: &[(usize, XLayer)],
        xend: Option<&XReport>,
        joined: &[(usize, usize, usize)],
        units: usize,
    ) -> bool {
        let mut want: Vec<(usize, usize, usize)> = xlayers
            .iter()
            .filter(|(_, x)| x.streamed > 0)
            .flat_map(|(w, x)| std::iter::repeat_n((*w, x.layer, x.streamed), units))
            .collect();
        let mut got = joined.to_vec();
        want.sort_unstable();
        got.sort_unstable();
        let mut bad = Vec::new();
        if got != want {
            bad.push(format!(
                "joins {got:?}, the streamed layers' a unit {want:?}"
            ));
        }
        let streamed: usize = xlayers.iter().map(|(_, x)| x.streamed).sum();
        let layers = xlayers.iter().filter(|(_, x)| x.streamed > 0).count();
        match xend {
            Some(r) if r.streamed == streamed && r.layers == layers => {}
            Some(r) => bad.push(format!(
                "the end counts {} experts over {} layers, the layers {streamed} over {layers}",
                r.streamed, r.layers
            )),
            None => bad.push("no stream end recorded".to_string()),
        }
        for b in &bad {
            println!("  placed_pass_streams records: {b}");
        }
        bad.is_empty()
    }

    /// Clause `placed_residency_follows_the_map` (the module header): `off` the history of the
    /// plan's load with no machine, set `e` (`prompt`) through its pass of `shape` and its own greedy
    /// ids.
    fn placed_residency_follows_the_map(
        (plan, pass_inputs): (&model::placement::Plan<'_>, &PlanInputs),
        shape: PassShape,
        prompt: &[u32],
        off: &(Vec<u32>, Vec<Vec<f32>>),
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "placed_residency_follows_the_map";
        let residency = residency_clauses::mid_of(&plan.n_l).ok_or_else(|| {
            format!("{CLAUSE}: no routed layer holds a pinned expert, a spare and a moving slot")
        })?;
        let mut mm = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (plan, pass_inputs),
            0,
            HOST_RESIDENCY,
            (Some(shape), residency),
        )?;
        let layers = {
            let b = mm.body(NAME)?;
            TierBody::hybrid(b).slots().layers()
        };
        let orders =
            residency_clauses::host_first_orders(plan, layers, pass_inputs.hp.experts.n_expert);
        let order: Vec<&[u32]> = orders.iter().map(Vec::as_slice).collect();
        let reseed = mm
            .residency_reseed(&order)?
            .ok_or_else(|| format!("{CLAUSE}: the {residency:?} load runs no machine"))?;
        mm.reset()?;
        let first = prompt_placed(&mut mm, prompt)?;
        let (ids, rows) = continuation(&mut mm, first, Some(&off.0))?;
        let (worst, at) = worst(&rows, &off.1);
        let flipped = reseed.copies > 0 && reseed.diff == 0;
        let ok = flipped && rows.len() == off.1.len() && worst <= RESIDENCY_BAND;
        println!(
            "{CLAUSE} {residency:?}: the reseed copied {} experts onto the card, {} entries off \
             its seed; fed the off ids {:?} (its own {ids:?}), worst logits row relative L2 \
             {worst:.3e} at row {at}, band {RESIDENCY_BAND:.1e} {}",
            reseed.copies,
            reseed.diff,
            off.0,
            verdict(ok)
        );
        Ok(ok)
    }

    /// Clause `placed_pass_is_census`: `PLACED_IDS` ids through the pass serve every hosted layer
    /// once a walk over every column, the picks being the card's and the file's, and the same ids
    /// stepped leave the batch counters alone.
    fn placed_pass_is_census(
        pm: &mut GpuModel<Body>,
        e: &[u32],
        hosted: usize,
    ) -> Result<bool, GateError> {
        if !tier::run_clause("placed_pass_is_census", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ids = repeated(e, PLACED_IDS);
        let read = |pm: &GpuModel<Body>| -> Result<_, GateError> {
            let b = pm.body(NAME)?;
            let stats = b
                .host_stats()
                .ok_or("a placed load carries the host tier")?;
            let census = b.host_census().ok_or(
                "the host tier counts no reads, so the prompt census has no picks to hold",
            )?;
            Ok((stats, census))
        };
        pm.reset()?;
        let (s0, c0) = read(pm)?;
        prompt_placed(pm, &ids)?;
        let (s1, c1) = read(pm)?;
        let hosted = hosted as u64;
        let walks = PLACED_IDS.div_ceil(PASS_ROWS) as u64;
        let served = s1.batch_served - s0.batch_served;
        let cols = s1.batch_cols - s0.batch_cols;
        let (picks, card, file, streamed) = (
            c1.picks - c0.picks,
            c1.card - c0.card,
            c1.file - c0.file,
            c1.streamed - c0.streamed,
        );
        let pass_ok = served == hosted * walks
            && cols == hosted * PLACED_IDS as u64
            && picks > 0
            && picks == card + file
            && streamed == 0;
        println!(
            "placed_pass_is_census phase=prompt ids={PLACED_IDS} walks={walks} hosted_layers={hosted} \
             batch_served={served} (want {}) batch_cols={cols} (want {}) picks={picks} card={card} \
             file={file} streamed={streamed} {}",
            hosted * walks,
            hosted * PLACED_IDS as u64,
            verdict(pass_ok)
        );
        // The same ids one a step: the batch port stays idle and the step port serves.
        pm.reset()?;
        let (t0, _) = read(pm)?;
        for &id in &ids[..e.len()] {
            pm.step(&[id])?;
        }
        let (t1, _) = read(pm)?;
        let batch_idle = t1.batch_served == t0.batch_served && t1.batch_cols == t0.batch_cols;
        let step_served = t1.served - t0.served;
        let steps_ok = batch_idle && step_served > 0;
        println!(
            "placed_pass_is_census phase=steps ids={} batch_idle={batch_idle} step_served={step_served} {}",
            e.len(),
            verdict(steps_ok)
        );
        Ok(pass_ok && steps_ok)
    }

    /// Clause `placed_pass_is_reserved`: the load's resident bytes stand inside the plan's terms with
    /// the pass's bytes the prompt reserve, and a plan that reserves none refuses the load by name.
    fn placed_pass_is_reserved(
        pm: &GpuModel<Body>,
        (plan, pass_inputs): (&model::placement::Plan<'_>, &PlanInputs),
        (inputs, machine, levers): (
            &PlanInputs,
            &model::placement::Machine,
            &model::placement::PlanLevers,
        ),
    ) -> Result<bool, GateError> {
        if !tier::run_clause("placed_pass_is_reserved", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let held = placed_load::resident_inside_the_plan(
            pm.resident_bytes() as u64,
            plan,
            pass_inputs.prompt_reserve,
        )?;
        let pass = pm
            .body(NAME)?
            .pass()
            .ok_or("the placed load carries its pass")?
            .bytes();
        let within = pass as u64 <= pass_inputs.prompt_reserve;
        // The buffers the widths alone decide are counted to the byte: one the pass no longer makes
        // is one the plan no longer reserves.
        let body = pm.body(NAME)?;
        let made = body.pass().ok_or("the placed load carries its pass")?;
        let rows = made.row_bytes() as u64;
        let [counted, forms] = pass_terms(&inputs.hp, usize::try_from(PLACED_CTX)?, made.shape())?;
        println!(
            "placed_pass_is_reserved pass_bytes={pass} reserve={} row_bytes={rows} counted={counted} \
             forms_at_most={forms} {}",
            pass_inputs.prompt_reserve,
            verdict(within && rows == counted)
        );
        let (staged, planned) = (made.host_bytes() as u64, pass_inputs.prompt_host);
        let host = staged == planned && plan.host.prompt_bytes == planned;
        println!(
            "placed_pass_is_reserved page_locked={staged} counted={planned} in_the_plan={} {}",
            plan.host.prompt_bytes,
            verdict(host)
        );
        let within = within && rows == counted && host;
        // A plan with no reserve for the pass: the load refuses, naming the pass's buffers.
        let none = inputs.clone().with_prompt_reserve(0);
        let plan0 = none.plan(machine, PLACED_CTX, levers)?;
        let refused = Body::open_placed_with(
            open_split(Arch::Hy4, RECIPE)?,
            (&plan0, &none),
            0,
            HOST_CFG,
            (Some(made.shape()), Residency::Off),
        );
        let named = match refused {
            Ok(_) => false,
            Err(e) => {
                let text = e.to_string();
                println!("  a plan with no reserve: {text}");
                text.contains("placed pass buffers")
            }
        };
        println!(
            "placed_pass_is_reserved no_reserve_refused_by_name={named} {}",
            verdict(named)
        );
        Ok(held && within && named)
    }

    /// `v` as the little-endian file `path`.
    fn write<const N: usize, T: Copy>(
        path: &std::path::Path,
        v: &[T],
        le: impl Fn(T) -> [u8; N],
    ) -> Result<(), GateError> {
        let bytes: Vec<u8> = v.iter().flat_map(|&x| le(x)).collect();
        Ok(std::fs::write(path, bytes)?)
    }

    /// The outputs of a held launch with no card kernel's arithmetic in them.
    fn exact_attention(h: &HeldAttention) -> Vec<f32> {
        let keys = match &h.keys {
            KeyRows::Window { ring, stage, base } => hy4_rows::Keys::Window {
                ring,
                stage,
                base: *base as usize,
            },
            KeyRows::Listed {
                cache,
                list,
                counts,
            } => hy4_rows::Keys::Listed {
                cache,
                list,
                counts,
            },
        };
        let q = hy4_rows::Queries {
            heads: h.heads,
            scale: h.kq_scale,
            rope: &h.rope,
            cs: &h.cs,
            latent: &h.latent,
            sinks: &h.sinks,
        };
        hy4_rows::exact(&q, &keys.rows(), &|t| keys.of(t))
    }

    /// The lab mode, off the gate's clauses: the whole-card body of any Hy4 file whose card holds it,
    /// over prompts of a file of ids, each from one of the first ids named
    /// (`<ids file>:<first id>[,<first id>...]`; `rows` reads the first alone).
    ///
    /// - `rows <model> <ids> <dir> <n> <l>:<c>...`: the prompt batch over `n` ids, the attention launch
    ///   of layer `l`'s chunk `c` written under `<dir>/l<l>c<c>.*`, which `gate_hy4_attn --rows`
    ///   reads.
    /// - `pass <model> <ids> <out> <n>...`: the logits row after the prompt batch over each `n` ids, one
    ///   after another in `<out>`, a prompt's counts together.
    /// - `step <model> <ids> <out> <n>...`: the same rows from the batch over the ids before the last and
    ///   a decode step of it.
    /// - `exact <model> <ids> <out> <n>...`: the same rows with every attention launch answered by the
    ///   host's f32 products ([`hy4_rows::exact`]).
    /// - `chain <model> <ids> <out> <n>...`: the same rows from the decode chain, one id a step, the
    ///   counts ascending.
    pub fn lab(args: &[String]) -> Result<(), GateError> {
        const USAGE: &str =
            "--lab rows|pass|step|exact|chain <model> <ids>:<first>[,<first>...] <out> <n>...";
        let [mode, model, ids, out, rest @ ..] = args else {
            return Err(USAGE.into());
        };
        let (path, first) = ids.rsplit_once(':').ok_or(USAGE)?;
        let text: Vec<u32> = std::fs::read_to_string(path)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let out = std::path::Path::new(out);
        let split = gguf::Split::open(std::path::Path::new(model))?;
        bloomery_gpu_gates::expect_arch(&split, Arch::Hy4, RECIPE)?;
        let most: usize = if mode == "rows" { &rest[..1] } else { rest }
            .iter()
            .map(|n| n.parse::<usize>())
            .try_fold(0, |a, n| n.map(|n| a.max(n)))?;
        let prompts = first
            .split(',')
            .map(|f| {
                let ids = text.get(f.parse()?..).and_then(|t| t.get(..most));
                Ok(ids.ok_or("fewer ids than the prompt")?)
            })
            .collect::<Result<Vec<&[u32]>, GateError>>()?;
        let ids = prompts[0];
        let mut m = Body::open(Gpu::new()?, split, most.next_multiple_of(1024) + 1024)?;
        println!("lab: open, resident_bytes={}", m.resident_bytes());
        let batch = |m: &mut GpuModel<Body>| -> Result<Prompt, GateError> {
            let (gpu, w, body) = m.body_parts(NAME)?;
            Ok(Prompt::new(
                gpu,
                w,
                body,
                Cfg {
                    attention: PromptAttention::Rows,
                    ..Cfg::PROMPT
                },
            )?)
        };
        match mode.as_str() {
            "rows" => {
                let asked = rest[1..]
                    .iter()
                    .map(|a| {
                        let (l, c) = a.split_once(':').ok_or(USAGE)?;
                        Ok((l.parse()?, c.parse()?))
                    })
                    .collect::<Result<Vec<(usize, usize)>, GateError>>()?;
                let mut p = batch(&mut m)?;
                p.hold_attention(asked);
                let token = batch_prompt(&mut m, &mut p, ids)?;
                std::fs::create_dir_all(out)?;
                for h in p.take_held() {
                    let name = format!("l{}c{}", h.layer, h.chunk);
                    let at = |part: &str| out.join(format!("{name}.{part}"));
                    for (part, v) in [
                        ("rope", &h.rope),
                        ("cs", &h.cs),
                        ("latent", &h.latent),
                        ("sinks", &h.sinks),
                        ("y", &h.y),
                    ] {
                        write(&at(part), v, f32::to_le_bytes)?;
                    }
                    let kind = match &h.keys {
                        KeyRows::Window { ring, stage, base } => {
                            write(&at("ring"), ring, u16::to_le_bytes)?;
                            write(&at("stage"), stage, u16::to_le_bytes)?;
                            format!("window {base}")
                        }
                        KeyRows::Listed {
                            cache,
                            list,
                            counts,
                        } => {
                            write(&at("cache"), cache, u16::to_le_bytes)?;
                            write(&at("list"), list, u32::to_le_bytes)?;
                            write(&at("counts"), counts, u32::to_le_bytes)?;
                            "listed 0".to_string()
                        }
                    };
                    let meta = format!("{} {} {} {kind}\n", h.tokens, h.heads, h.kq_scale);
                    print!("lab: {name}: {meta}");
                    std::fs::write(at("meta"), meta)?;
                }
                println!("lab: greedy id after {} ids: {token}", ids.len());
            }
            "pass" | "step" | "exact" | "chain" => {
                let mut rows = Vec::new();
                let mut p = (mode != "chain").then(|| batch(&mut m)).transpose()?;
                if let (Some(p), "exact") = (p.as_mut(), mode.as_str()) {
                    p.attend_by(Box::new(exact_attention));
                }
                for (first, ids) in first.split(',').zip(prompts) {
                    let (t, mut done) = (std::time::Instant::now(), 0);
                    m.reset()?;
                    for n in rest {
                        let n: usize = n.parse()?;
                        let token = match p.as_mut() {
                            Some(p) if mode == "step" => {
                                let (last, before) =
                                    ids[..n].split_last().ok_or("a row of no id")?;
                                batch_prompt(&mut m, p, before)?;
                                m.step(&[*last])?
                            }
                            Some(p) => batch_prompt(&mut m, p, &ids[..n])?,
                            None => {
                                let mut token = 0;
                                for &id in ids.get(done..n).ok_or("the counts do not ascend")? {
                                    token = m.step(&[id])?;
                                }
                                done = n;
                                token
                            }
                        };
                        println!(
                            "lab: {mode} {n} ids from {first}: greedy {token}, {:.0} s",
                            t.elapsed().as_secs_f64()
                        );
                        rows.extend(m.logits()?);
                    }
                    write(out, &rows, f32::to_le_bytes)?;
                }
            }
            _ => return Err(USAGE.into()),
        }
        Ok(())
    }

    /// The clauses of the whole-card batch whose chunks attend by `attention`: `m` the fixture's whole-card
    /// body, `sets` the ids by name, the last of them set `e`.
    fn batch_clauses(
        m: &mut GpuModel<Body>,
        sets: &[(&str, Vec<u32>)],
        attention: PromptAttention,
    ) -> Result<bool, GateError> {
        let e = &sets[sets.len() - 1].1;
        let tapped = Cfg {
            cap: TAP_ROWS,
            q_rows: Q_MAX,
            ffn_rows: Cfg::PROMPT.ffn_rows,
            attention,
        };
        let (mut p, mut one) = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            (
                Prompt::new(gpu, w, body, tapped)?,
                Prompt::new(gpu, w, body, Cfg { attention, ..ONE })?,
            )
        };
        p.arm_taps(m.gpu())?;
        one.arm_taps(m.gpu())?;
        let mut ok = true;
        for (name, ids) in sets {
            ok &= forced_is_decode(
                m,
                name,
                ids,
                ("forced", &mut |m, ids| {
                    batch_prompt(m, &mut p, ids)?;
                    Ok(p.taps(m.gpu().stream(), ids.len())?)
                }),
            )?;
        }
        let long = repeated(e, LONG);
        for (name, ids) in sets.iter().map(|(n, i)| (*n, i)).chain([("long", &long)]) {
            ok &= stores_are_read_by_decode(m, &mut p, name, ids)?;
        }
        for (name, ids) in sets.iter().map(|(n, i)| (*n, i)).chain([("long", &long)]) {
            ok &= batch_is_single(m, (&mut p, &mut one), name, ids)?;
        }
        drop(one);
        p.disarm_taps();
        {
            let mut p = {
                let (gpu, w, body) = m.body_parts(NAME)?;
                Prompt::new(gpu, w, body, Cfg { attention, ..TURNS })?
            };
            p.arm_taps(m.gpu())?;
            let chains = [
                walked_bits(m, &mut p, e, None)?,
                walked_bits(m, &mut p, &long, None)?,
            ];
            p.disarm_taps();
            ok &= turns_are_the_chain(m, &mut p, ("e", e), &chains[0])?;
            ok &= turns_are_the_chain(m, &mut p, ("long", &long), &chains[1])?;
        }
        let mut small = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            Prompt::new(gpu, w, body, Cfg { attention, ..SMALL })?
        };
        ok &= chunking_is_invariant(m, (&mut p, &mut small), "e", e)?;
        ok &= chunking_is_invariant(m, (&mut p, &mut small), "long", &long)?;
        drop(p);
        let mut big_p = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            Prompt::new(
                gpu,
                w,
                body,
                Cfg {
                    attention,
                    ..Cfg::PROMPT
                },
            )?
        };
        println!("batch bytes at the released geometry: {}", big_p.bytes());
        let big = repeated(e, BIG);
        ok &= chunking_is_invariant(m, (&mut big_p, &mut small), "big", &big)?;
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!(
                "{NAME}: the released file (124 GB) does not fit one card and this gate opens the \
                 whole-card body, so the gate runs the fixture tier: BLOOMERY_TIER=fixture just \
                 {RECIPE}"
            )
            .into());
        }
        let sets: Vec<(&str, Vec<u32>)> = SETS
            .iter()
            .map(|&n| Ok((n, set_ids(n)?)))
            .collect::<Result<_, GateError>>()?;
        let e = &sets[SETS.len() - 1].1;
        if e.len() != 93 || e.len() > TAP_ROWS {
            return Err(format!("{NAME}: set e is {} ids, the gate holds 93", e.len()).into());
        }
        let file = open_split(Arch::Hy4, RECIPE)?;
        let t = std::time::Instant::now();
        let mut m = Body::open(Gpu::new()?, file, CTX)?;
        let kinds = m.body(NAME)?.kinds();
        if kinds != KINDS {
            return Err(
                format!("{NAME}: the fixture's layers are {kinds:?}, not {KINDS:?}").into(),
            );
        }
        println!(
            "opened the fixture: resident_bytes={} store_bytes={} ctx={CTX} in {:.1} s",
            m.resident_bytes(),
            m.body(NAME)?.store_bytes(),
            t.elapsed().as_secs_f64()
        );
        let mut ok = true;
        for attention in ATTENTIONS {
            println!("the prompt batch with attention {}", attention.word());
            ok &= batch_clauses(&mut m, &sets, attention)?;
        }
        ok &= refusals_are_named(&mut m, e)?;
        ok &= placed_pass_clauses(&mut m, &sets, e)?;
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: {NAME}: every attention within {ATTN_BAND:.1e} and every feed-forward block \
             within {FFN_BAND:.1e} of the decode chain's on the batch's own inputs with its picks \
             and selection, the stores the batch left read by the decode chain within \
             {STORE_BAND:.1e}, the batch the single-id batch within {SINGLE_BAND:.1e} in every stage \
             and store on the sets and {LONG} ids, the geometry invariant within {CHUNK_BAND:.1e} \
             up to {BIG} ids, the refusals named, and the placed pass within the same bands with \
             its serves and picks counted and its bytes reserved"
        );
        Ok(())
    }
}
