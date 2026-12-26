//! `gate_nemotron_serve` — the nemotron seat of `bloomery-serve` against the model it serves,
//! on the nemotron file of the profile (`BLOOMERY_REF_MODEL`): a `nemotron_h` file (Nemotron 3
//! Nano 4B Q4_K_M) or a `nemotron_h_moe` file (Nemotron 3.5 Bolt, the fixture under the fixture
//! tier). The file's `general.architecture` picks the body once, at `run` ([`Body`], the gate's
//! one dispatch point); any other architecture is refused by name, and every clause below is one
//! path over both bodies.
//!
//!     gate_nemotron_serve --dir <dir>
//!
//! The seat serves its resident sequences in turns on one card (`--parallel N`), feeds a
//! prompt through the body's batched prompt call, and keeps a prefix a request shares with the
//! slot where it is the whole held sequence or a checkpoint of the Mamba-2 state stands at or
//! below it (the state cannot step back; a prompt call takes a checkpoint at its end, at its
//! marks and every 16384 positions). Every server is `bloomery-serve
//! --model nemotron -m <file> …` beside this binary, `BLOOMERY_REF_MODEL` removed from its
//! environment. Logs per server in `<dir>/<name>/` (`server.err`, the responses).
//!
//! Without a load:
//!
//! - `plan_only_names_its_default`: `--plan` with no `--place`, `--ctx` or `--parallel` exits 0 and
//!   prints `place unset` (the word `a`), the plan record and the `parallel` line, in that order,
//!   and no `load` or `listening` record. The `parallel` line is the default's one slot:
//!   `slots=1 slot_ctx=<ctx_max> total=<ctx_max> from=default pass=one`. The one `ctx` line holds
//!   its word (`ctx_ladder::default_line_held`: `target` or `fitted`, the trained context or a
//!   step of 1024 under it down to 4096, the limit the trained context) and names the plan's
//!   `ctx_max`; the plan at it stands (`--ctx <ctx_max> --plan` exits 0 with the same `ctx_max`);
//!   and above a default that fitted, the plan's own largest context — read from its refusal of
//!   the trained context (`ctx_ladder::above_default`) — bounds the default: the default is that
//!   largest or its coarse cell, the plan at the largest stands, and the step above it does not
//!   (`--ctx <largest + 1024> --plan` is refused naming the largest).
//!   FAIL-first: a seat that defaults to 4096 regardless, or to any other step that is neither
//!   its plan's largest nor that largest's cell, is red; a seat whose refusal names no largest,
//!   whose largest does not plan, or whose plan stands above the largest its refusal names, is
//!   red on that ask.
//! - `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the shared slot clauses
//!   (`shared/serve_gate.rs`'s `second_slot_is_served`; the last two load the file at two slots of
//!   4,096 positions): two sequences switched in turns answer as each does alone. FAIL-first: a swap that
//!   leaves the Mamba-2 stores where they stand is red.
//!
//! One server as a user starts it, `--port 0` and no other flag:
//!
//! - `load_and_listen`: it listens; the `load` record comes before the `listening` record; the load
//!   names the file's `arch` word, `slots=1` and the layers the load runs (Bolt's trunk: `block_count`
//!   less the next-token block the file carries and does not load; Nano's `n_layer`), and
//!   its `ctx` and the `listening` record's are the `ctx` line's: the context the plan chose is the
//!   context the load made. FAIL-first: a seat whose load takes a context other than the plan's (a
//!   fixed one, or the slot context halved) is red.
//! - `completion_ids`: `/completion` at temperature 0, [`N`] tokens, of [`PROSE`] (`/tokenize`)
//!   and of the chat turn the server's own template renders (`/apply-template`, `/tokenize`),
//!   each from an empty cache (`cache_prompt: false`), answers the ids the file's body gives
//!   directly on the same split the server feeds the seat — a several-id head through the body's
//!   batched prompt call and the last id as a step — then each answer fed back, or a prefix of them ending at an end-of-generation id.
//!   A `nemotron_h_moe` file whose whole-card plan fails at the seat's least context opens placed,
//!   as the seat does, and the session opens that same way at [`SESSION_CTX`].
//!   FAIL-first: a prefill that skips the first id moves the ids and the clause is red. A session
//!   that opens a placed file whole asks for IQ2_XXS stacks the file does not hold, and the clause
//!   is red.
//! - `chat_is_200`: `/v1/chat/completions` of the same turn at temperature 0 and `max_tokens`
//!   [`N`] is a 200 whose `usage` counts the prompt's ids and the completion's tokens, and whose
//!   message text is inside the text of the chat run's ids.
//! - `edit_resend_is_a_fresh_run`: the prose prompt answered with `cache_prompt: true`, then
//!   resent with its second half changed, answers the ids of the same request at `cache_prompt:
//!   false` and keeps nothing (`cache_n` 0): the shared prefix is shorter than the held sequence
//!   and no checkpoint stands at or below it (the prompt call's only one is at its end), so the
//!   slot is reset. FAIL-first: a `keep` that grants the shared prefix reaches a rollback to a
//!   position no checkpoint holds, which the body refuses by name, the request fails and the
//!   clause is red.
//! - `shared_prompt_keeps_its_checkpoint`: a second request that shares part of the first's prompt
//!   and not its generated tail (the first answer's first token is not the id the second goes on
//!   with, so the held sequence is longer than the shared prefix) keeps the standing checkpoint
//!   at or below the shared prefix (`cache_n` is that position). Five pairs: the first prompt
//!   and a tail of [`RESUME_TAIL`] ids, for a chunk-aligned first prompt ([`RESUME_ALIGNED`] ids)
//!   and an off-grid one ([`RESUME_OFF_GRID`]), the checkpoint the first call's end, the prompt
//!   but its last id; and three pairs of a prompt of five runs with a message start between each
//!   ([`MARKED_RUNS`], 62 ids), which the seat cuts into calls at the first three starts (the
//!   fourth, 5 ids from the end, stands where a generation header does and is no cut), so its
//!   checkpoints stand at 14, 28, 42 and 61: a second that extends it restarts at 61 with three
//!   points below, one that parts from it 3 ids past the third start restarts at 42, and one 3
//!   past the second at 28. FAIL-first, on the tree before the checkpoints: the state cannot step
//!   back, the slot is reset and `cache_n` is 0 (red, every pair); with the seat handed a call's
//!   first and last message start only (the rule before round hybcachefix, which ignored the
//!   two messages before the generation header), the last two pairs restart at 14 (red).
//! - `extension_keeps_the_held_sequence`: the prose prompt resent with its answer appended keeps
//!   the held positions (`cache_n` above 0): the shared prefix is the whole held sequence.
//! - `extension_is_the_held_run`: that resent answer is the body's run of the same split, the
//!   server stopped: the prose prompt and its answer held, then the answer's last id and [`N`]
//!   more. The held split (the body's batched prompt call, then steps) differs from a fresh one
//!   pass over the longer prompt by the q8 rounding of the activations at the Q8_0 sites, so the
//!   split is the reference.
//! - `resumed_answer_is_the_same_split_run`: for each pair, (1) the server's answer from the
//!   checkpoint is the ids of the session's run of the same split — the first prompt (its calls
//!   cut where the seat cuts them) and its answer, the model cut back to the checkpoint the
//!   server restarted from (`GpuModel::rollback`), the second prompt's ids from there as one
//!   prompt call and the last id a step — which pins the server's marks, keep, rollback and call
//!   split to the body (the session opens at [`RESUME_CTX`] positions, so its ledger holds the
//!   four points of a marked pair, which the clauses' [`SESSION_CTX`] load of 2 would not); (2) that session run is, bit for bit in the ids and the first token's
//!   logits, the run of the same split with no restore: the first prompt's calls below the
//!   restart fed as they were, then the second prompt's call, with no answer, no checkpoint
//!   copy and no rollback in between (the server and the session both restore through
//!   `hybrid::restore`, so only a run that does not restore says what the restore must give
//!   back); and (3) where the restart's arithmetic is the whole prompt's — a Nano, whose prompt
//!   pass runs the scan step by step and has no chunk grid (`enqueue_steps`), and a Bolt's
//!   chunk-aligned pair, whose restart sits on the scan's 32-id chunk grid with both calls
//!   keeping more than `COLS` rows — the second prompt fed whole from an empty cache (cut at
//!   its message starts as the server cuts it) is the same run in the session (ids and logits
//!   bit for bit) and in the server (ids and the logprobs it prints at `n_probs` 1, equal text,
//!   of its cache-on and cache-off runs). Measured 2026-12-19 on the Nano 4B file (both
//!   first pairs) and the Bolt fixture's chunk-aligned pair: the logits of the first token are
//!   apart by 0 (the bound is 0, not a tolerance). The Bolt's off-grid pairs part from the whole
//!   prompt's arithmetic by the scan's chunk grid alone (6.6e-2 on the first token, 2026-12-19):
//!   the clause prints how far and the first id that parts (information) and holds them to (1)
//!   and (2); no tolerance is invented for the resumed run against the whole prompt.
//!   FAIL-first, three restore mutants of the tree (each red on the Nano 4B file and on the Bolt
//!   fixture, 2026-12-19, round hybcachefix; the server and the session restore through the same
//!   code, so (1) reads true under each and (2) is the red): the conv ring zeroed after a
//!   restore's copy (every pair, the first token's logits apart by 1.8e0 to 4.0e0 on the Nano),
//!   the model's cut-back standing one position past the checkpoint (`GpuModel::rollback`
//!   standing at `pos + 1`: every pair, 5.1e-1 to 2.3e0), and a restore from the point below the
//!   one asked (the three marked pairs, the only ones with a point below the restart: 1.2e0 to
//!   3.0e0).
//! - `load_holds_the_plan`: the server's `load` record's `resident_bytes` is inside its plan's
//!   card terms at the context it loaded (`plan_hold::judge`): at least the plan's four formulas
//!   (dense, experts, kv, stage_rows) and at most the plan's card bytes, which the `need` record
//!   prints and this gate's own plan at that context reproduces (`plan_hold::same_plan`: the
//!   family's `place::read`, the census's whole-card machine [`Place::machine_whole`: the
//!   stage card counts the token table the load uploads], `Experts::Card`). A file the seat loads
//!   placed (a Bolt file whose whole-card plan refuses at the least context a seat asks) is
//!   skipped by name: its card holds a share of the experts. Measured on the box's RTX 5090
//!   (2026-12-06, round tokplan, the `nemotron_h` fixture, `ctx` 40,960): the load holds
//!   1,507,602,680 B, the plan 2,129,420,404 B, 1,269,484,544 B of them the formulas (dense
//!   929,580,032, kv 339,904,512) and 859,935,860 B set aside (rounding 20,429,824, scratch
//!   67,108,864, context 536,870,912, prompt 235,526,260). The load holds 238,118,136 B beside
//!   the formulas, the same at 1,024 positions, and the parts of it were read off the load's tally
//!   (2026-12-06): the prompt pass 235,526,260 B (`gpu::arch::nemotron_h::prefill::Prompt`,
//!   `PASS_ROWS` 512), which the plan counts as `prompt` (`place::pass_reserve_bytes`; the load
//!   holds its own allocation to that formula at its rows and refuses a pass of other bytes by
//!   name), and 2,591,876 B of step scratch, activations and the heads' rows [derived: 238,118,136
//!   less the pass]. The token table, 282,591,232 B, is in the plan's dense formula: the
//!   whole-card load uploads it, and the seat plans over `Place::machine_whole`, whose stage card
//!   counts it, so the plan's dense bytes are the load's dense weights (929,580,032) and the
//!   band's upper edge, the plan's card bytes less the context term, stands 84,946,812 B over the
//!   load. Until round tokplan (2026-12-06) the plan left the table on the host (`plan_on`), its
//!   dense formula 646,988,800 B, the fitted default 73,728 positions and the largest 76,800 on
//!   the fixture's 3 GiB budget, and the load held 1,776,038,136 B at it: the 536,870,912 B
//!   context term, which no tally holds, covered the table, and the clause read the load inside
//!   the plan while it stood 198,168,708 B past the plan's card bytes less that term (the
//!   band's edge, `plan_hold`). A/B that priced the host table (`docs/cards/tokplan-embed-host.card`,
//!   the 5090, `bloomery-serve` at the serving defaults, D=512, 8 rounds, same binary, the probe
//!   lever since removed): its gather cost prefill -1.71 % ± 0.16 % (10,682.7 to 10,499.6 tok/s,
//!   +0.84 ms a 512-row pass) and decode -0.86 % ± 0.46 % (380.30 to 377.02 tok/s, +23 us a step),
//!   both clear of 0, so the plan counts the table on the card and the load keeps it there. Until
//!   2026-12-06 (planfix) the plan counted `prompt` 0, the fitted default was 98,304 positions on
//!   the fixture's 3 GiB budget, and the load held 1,977,364,728 B against 2,080,540,672 B. The
//!   real file (`BLOOMERY_TIER` unset, `ctx` 262,144, 2026-12-06, after round tokplan): the load
//!   holds 7,453,893,112 B, the plan 8,130,592,884 B (dense 2,829,243,648 [derived: 2,546,652,416
//!   and the table], kv 4,386,531,328, prompt 235,526,260: the pass is the same, the widths being
//!   the fixture's), the same 238,118,136 B beside the formulas, 139,828,860 B of the plan's count
//!   under the context term unspent (the default stays the trained 262,144 on a 32 GB card; a
//!   card whose room binds below it takes the table's 17,248 positions [derived: 282,591,232 B at
//!   the real file's 16,384 B a position] off its default). Before round tokplan the plan was
//!   7,847,477,364 B and before the pass was counted 7,611,951,104 B.
//!   FAIL-first: a plan that counts half the attention planes (`nemotron_h/place.rs`'s
//!   `kv_heads / 2`) fits a larger default whose load holds more than the plan counts, and the
//!   clause is red (702,130,424 B past the plan, 2026-12-06, before the plan counted the pass);
//!   the default, the largest and the refusal all read that one plan function, so no other
//!   clause here sees it.
//!   The Bolt's whole-card pass is the card's room's, not the plan's reserve: the largest of at
//!   most `pass_rows_max` of its picks (4,096 at 9) rows whose buffers fit, so the load holds
//!   more than the plan's `prompt` term (355,661,420 B, the 512-row reserve) and by a figure that moves with the
//!   context. The clause replaces that term by the pass it computes from the kernels' widths
//!   (`plan_hold::with_pass`: 4,096 rows, 2,741,608,364 B [derived: `place::pass_bytes`, whole-card
//!   dims]) before it judges; the gate prints both. Measured on the box's RTX 5090 (2026-12-06,
//!   round tokplan, the `nemotron_h_moe` fixture, `ctx` 81,920): the load holds 4,963,289,580 B,
//!   the plan with its pass 5,602,574,252 B (dense 1,293,300,112 with the table, experts
//!   865,075,200, kv 88,530,944), 102,413,760 B of the count under the context term unspent.
//!   Measured at 262,144 before the table was counted (2026-12-06, planfix): the load held
//!   5,147,838,956 B, the plan with its pass 5,216,698,284 B, 68,859,328 B unspent. FAIL-first of
//!   the cache term, measured then and not re-run at the new default: the plan's attention planes
//!   halved in `nemotron_h_moe/place.rs` read 65,358,400 B past the plan [the 134,217,728 B
//!   halved less the 68,859,328 B unspent], red; the clause's slope twin below holds the cache
//!   term at the new default.
//! - `load_grows_as_the_plan_counts`: the server's load and the session's own open at
//!   [`SESSION_CTX`] positions differ in `resident_bytes` by exactly what the plan's formulas at
//!   the two contexts differ by (`plan_hold::grows`), the constants the load holds beside the
//!   formulas cancelling: 327,155,712 B from 1,024 to 40,960 positions, 8,192 B a position
//!   [derived: 39,936 positions × 8,192 B], in both; on the real file 4,278,190,080 B from 1,024
//!   to 262,144 [derived: 261,120 × 16,384 B], in both. No slack. FAIL-first: the halved planes above read as a slope
//!   off by half the cache, however far inside the plan's card bytes the load is. The Bolt's
//!   lesser load is at `pass_rows_max` (4,096) positions, not [`SESSION_CTX`]: its pass takes
//!   `min(4,096, ctx)` rows, so only from 4,096 up does the pass have the server's rows and
//!   cancel. Measured
//!   (2026-12-06, round tokplan, the `nemotron_h_moe` fixture): 79,691,776 B from 4,096 to 81,920
//!   positions [derived: 77,824 × 1,024 B], in both (264,241,152 B from 4,096 to 262,144 before
//!   the default moved [derived: 258,048 × 1,024 B], where the halved planes read 132,120,576 B
//!   apart, red; at the new default the same halving reads 39,845,888 B apart [derived], not run).
//!
//! PIN(2026-12-06): `plan_only_names_its_default`'s one ask above a default was `--ctx
//! <default + 1024>`, the plan the chooser's fit stops over. Since e1babd764 (2026-12-05, round
//! ctxfit) a fitted default is its plan's largest context rounded down to a coarse cell
//! (`placement::ctx_ask::coarse_step`: a power of two of at most an eighth of the largest), so
//! that plan holds wherever the default is a cell. Re-measured after the plan counted the token
//! table on the card (round tokplan, 2026-12-06, the box's RTX 5090, the `nemotron_h` fixture
//! under its 3 GiB budget [3,221,225,472 B]): the default prints `ctx rule=fitted ctx=40960 …
//! from=262144 card-short need=3228328052 room=3221225472`, 5 × 8,192 [derived]; its plan holds
//! at most 43,008 positions (the refusal of `--ctx 1048576`), the cell of 43,008 is 4,096
//! [derived: the power of two under an eighth of it, 5,376]; `--ctx 40960` plans (the default
//! itself), `--ctx 43008` plans, and `--ctx 44032` is refused naming 43,008 with the card's
//! 3,221,225,472 of the 3,228,328,052 B it takes. Before the table was counted: default 73,728,
//! largest 76,800, refusal at 77,824 (the step above it); before the pass was counted: default
//! 98,304, largest 105,472, refusal at 106,496. The largest fell by 33,792 positions [derived:
//! 76,800 less 43,008], 276,824,064 B at the plan's 8,192 B a position, for a table of
//! 282,591,232 B [derived: within the 1,024-position step of the search, 8,388,608 B]. The
//! earlier fall, 28,672 positions, was the prompt term of 235,526,260 B within the same step.
//! The `nemotron_h_moe` fixture under its 4 GiB budget [4,294,967,296 B] moves the same way: its
//! table, 570,425,344 B (Q8_0, 131,072 × 4,096 [derived]), is in the plan's dense formula
//! (1,293,300,112 B, 722,874,768 B before), the whole-card plan no longer holds every expert at
//! the trained 262,144 (a plan sweep on the box: 34 experts remain on the host at 131,072, 133 at
//! 262,144), `hybrid::PlanInputs::plan_with` reads that spill as a short card, and the fitted
//! default prints `ctx rule=fitted ctx=81920 … from=262144 card-short need=865075200
//! room=861020160`; its load held 4,963,289,580 B against a plan of 5,602,574,252 B at it, 102,413,760
//! B of the count under the context term unspent. Before, the default was the trained 262,144 and
//! the load held 5,147,838,956 B with 68,859,328 B unspent.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_nemotron_serve", gate::run())
}

#[cfg(feature = "deepseek41")]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(feature = "deepseek41")]
mod gate {
    use std::path::Path;
    use std::time::Duration;

    use bloomery_gpu::arch::nemotron_h_moe::pass_rows_max;
    use bloomery_gpu::checkpoint::{Marked, prompt_marked};
    use bloomery_gpu::model::{ChainBody, Rollback};
    use bloomery_gpu::{Gpu, GpuError, GpuModel, NemotronHModel, NemotronHMoeModel};
    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::ctx_ladder::{
        Asked, above_default, ctx_line, default_line_held, field,
    };
    use bloomery_gpu_gates::generate::{Place, SEAT_STEPS};
    use bloomery_gpu_gates::plan_hold;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        Answer, SeatGate, Served, agree, chat_is_those_ids, check, curl, greedy, ids_of, json_of,
        rendered, server_log, stop_of, tokenized,
    };
    use bloomery_gpu_gates::{GateError, checks_failed, generate, gpu_census, ref_model_path};
    use gguf::Split;
    use model::arch::Arch;
    use model::arch::nemotron_h::hparams::Hparams as NanoHparams;
    use model::arch::nemotron_h::place as nano_place;
    use model::arch::nemotron_h_moe::hparams::Hparams as BoltHparams;
    use model::arch::nemotron_h_moe::place::{self as moe_place, Experts, PassDims};
    use model::placement::{CardTotals, PlanLevers};
    use serde_json::json;

    use crate::serve_gate;

    const USAGE: &str = "usage: gate_nemotron_serve --dir <dir>";

    /// The tokens a completion asks for.
    const N: usize = 16;

    /// Polls of a second that bound the wait for a server to listen.
    const LISTEN_POLLS: usize = 900;

    /// The cache rows of the session the ids are read from: past every prompt here and its
    /// answer.
    const SESSION_CTX: usize = 1024;

    /// The cache rows of the session the checkpoint clauses run on: a load keeps as many
    /// checkpoints as `seqstate::marks` of its context counts, and one more, and the marked
    /// pairs stand four points (three cuts and the call's end). 1,024 positions keep 2 [derived:
    /// 1 mark + 1]; 65,536 keep 5 [derived: marks at 16,384, 32,768, 49,152 and 65,536 + 1], the
    /// server's seventeen at 262,144 less what a pair does not stand.
    const RESUME_CTX: usize = 65_536;

    /// The default is one slot.
    const DEFAULT_SLOTS: u64 = 1;

    /// The prompt the completion and prefix clauses run.
    const PROSE: &str = "The lighthouse keeper counted the steps as he climbed: one hundred and twelve, the same as every night, until the hundred and thirteenth";

    /// The chat turn the file answers.
    const TURN: &str = "Name three primary colours.";

    /// The text the checkpoint clauses' prompts are the ids of, twice over ([`resume_pairs`]): it
    /// opens with a word no other prompt here does, so no checkpoint the clauses before it left
    /// stands at or below the prefix it shares with the slot, and a first prompt is one call from
    /// an empty model (the session's run of the pair feeds it so).
    const RESUME_TEXT: &str = "Quartz gears turned slowly inside the observatory clock, counting minutes that nobody watched, while below the tower the harbour lamps went out one by one";

    /// The checkpoint clauses' two first prompts, in ids of [`RESUME_TEXT`] doubled
    /// ([`resume_pairs`]): a call's checkpoint stands one id short of its prompt (the server steps
    /// the last), so the cut is at 32, the Bolt's SSD chunk of 32 ids from a pass's start
    /// (`PassScan::Ssd`) — the second call's chunks are the uncut call's — and at 37, which moves
    /// the chunk grid of the rows after it by 5.
    const RESUME_ALIGNED: usize = 33;
    const RESUME_OFF_GRID: usize = 38;

    /// The ids the second prompt of a pair adds: its second call keeps at least `COLS` + 1 = 9 rows,
    /// so a Bolt's projections run their GEMM there as in the uncut call (and not the multi-column
    /// gemv of at most 8 rows).
    const RESUME_TAIL: usize = 12;

    /// The message start every Nemotron chat template opens a message with, one id in the file's
    /// vocabulary: the marker the server hands the seat as the marks of a prompt call.
    const MESSAGE_START: &str = "<|im_start|>";

    /// The ids a cut's two runs each keep at least: `COLS` + 1, so the projections of a run run
    /// the GEMM of the uncut call and not the multi-column gemv of at most `COLS` rows
    /// (`CUT_RUN` of the seat).
    const CUT_RUN: usize = 9;

    /// The runs of ids the marked pairs' first prompt is made of, a [`MESSAGE_START`] between
    /// each (62 ids): the starts stand at 14, 28, 42 and 56, the last of them a generation
    /// header's place, 5 ids short of the call's end, so the seat cuts at the first three
    /// (runs of 14, 13 and 13 ids) and not the fourth. The seat hands a call's first start and
    /// its last three to the cut rule: all four here.
    const MARKED_RUNS: [usize; 5] = [14, 13, 13, 13, 5];

    /// The context of one slot in the shared slot clauses: past every prompt and answer they send.
    const SLOT_CTX: u64 = 4096;

    /// This gate's seat: the one server's model word and the kinds it prints.
    const SEAT: SeatGate = SeatGate {
        model: "nemotron",
        kinds: record::BLOOMERY_SERVE_NEMOTRON,
    };

    /// The levers the nemotron seat acts on (`serve_seats/nemotron.rs`
    /// `ACTS_ON`). The session's plan reads the same list.
    const SEAT_ACTS: &[&str] = &[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::SCREEN,
        bloomery_levers::SCHEMAJUMP,
        bloomery_levers::PIN_MAIN,
        bloomery_levers::HOST_POPULATE,
        bloomery_levers::HOST_LOCK,
        bloomery_levers::CARD_DONTNEED,
    ];

    /// The file's trained context.
    fn trained_ctx(file: &Path) -> Result<u64, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let n = generate::trained_ctx(&split)
            .ok_or_else(|| format!("{}: no context_length", file.display()))?;
        Ok(u64::try_from(n)?)
    }

    /// `plan_only_names_its_default` (the module header); the context the default named.
    fn plan_only_names_its_default(
        dir: &Path,
        file: &Path,
    ) -> Result<(Option<u64>, bool), GateError> {
        let mut ok = true;
        let limit = trained_ctx(file)?;
        let (status, log, text) = SEAT.plan(dir, "plan", file, &[])?;
        let place = log.first(&record::PLACE_UNSET)?;
        let planned = log.first(&record::PLAN)?;
        let parallel_at = text
            .lines()
            .position(|l| l.starts_with("parallel "))
            .map(|i| i + 1);
        let parallel_line = text.lines().find(|l| l.starts_with("parallel "));
        let in_order = matches!(
            (&place, &planned, parallel_at),
            (Some(a), Some(b), Some(c)) if a.at() < b.at() && b.at() < c
        );
        let word_a = match &place {
            Some(p) => p.word("place")? == "a",
            None => false,
        };
        let no_load = log.first(&record::LOAD_NEMOTRON)?.is_none()
            && log.first(&record::LISTENING_NEMOTRON)?.is_none();
        let exits = status.success();
        println!(
            "plan only: exit 0 {exits}; place unset, plan, parallel in order {in_order}; place \
             word a {word_a}; no load or listening record {no_load}"
        );
        let ctx_max = match &planned {
            Some(p) => Some(p.u64("ctx_max")?),
            None => None,
        };
        let mut default_ok = false;
        if let Some(c) = ctx_max {
            let want = format!(
                "parallel rule=slots slots={DEFAULT_SLOTS} slot_ctx={c} total={c} from=default \
                 pass=one"
            );
            let line_ok = parallel_line == Some(want.as_str());
            println!("plan only: the parallel line {parallel_line:?} is {want:?} {line_ok}");
            let line = ctx_line(&text);
            let held = line.is_some_and(|l| {
                default_line_held(l, DEFAULT_SLOTS, (limit, "trained")) == Some(true)
                    && field(l, "ctx") == Some(c)
            });
            println!("plan only: the ctx line {line:?} holds its word at {c} {held}");
            let c_arg = c.to_string();
            let (st, at_log, _) = SEAT.plan(dir, "plan-at-default", file, &["--ctx", &c_arg])?;
            let stands = st.success()
                && match at_log.first(&record::PLAN)? {
                    Some(p) => p.u64("ctx_max")? == c,
                    None => false,
                };
            println!("plan only: --ctx {c} stands {stands}");
            // Above the default: the plan's own largest context, read from its refusal of the
            // trained context. The default is that largest or its coarse cell, the plan at the
            // largest stands, and the step above the largest is refused naming it (the PIN at
            // the module header).
            let ask = |name: &'static str, ctx: u64| -> Result<Asked, GateError> {
                let arg = ctx.to_string();
                let (st, log, text) = SEAT.plan(dir, name, file, &["--ctx", &arg])?;
                let planned = match log.first(&record::PLAN)? {
                    Some(p) => Some(p.u64("ctx_max")?),
                    None => None,
                };
                Ok(Asked {
                    exits: st.success(),
                    planned,
                    text,
                })
            };
            let above = above_default(limit, c, ask)?;
            println!("plan only: {}", above.say(c));
            let above_short = above.held();
            default_ok = line_ok && held && stands && above_short;
        }
        check(
            &mut ok,
            "plan_only_names_its_default",
            exits && in_order && word_a && no_load && default_ok,
        );
        Ok((ctx_line(&text).and_then(|l| field(l, "ctx")), ok))
    }

    /// The shared slot clauses (`shared/serve_gate.rs`, the module header) at [`SLOT_CTX`]
    /// positions a slot: a switch carries the Mamba-2 stores with the K/V planes.
    fn second_slot_is_served(dir: &Path, file: &Path) -> Result<bool, GateError> {
        serve_gate::second_slot_is_served(
            &serve_gate::SecondSlot {
                gate: "gate_nemotron_serve",
                model: SEAT.model,
                kinds: SEAT.kinds,
                load: &record::LOAD_NEMOTRON,
                listening: &record::LISTENING_NEMOTRON,
                file,
                ctx: SLOT_CTX,
                pass: Pass::Turns,
            },
            dir,
        )
    }

    /// `n` greedy ids from where `m` stands after `first`, each answer fed back.
    fn continue_from<B: ChainBody>(
        m: &mut GpuModel<B>,
        first: u32,
        n: usize,
    ) -> Result<Vec<u32>, GateError> {
        let mut answer = vec![first];
        while answer.len() < n {
            let last = *answer.last().ok_or("an empty answer")?;
            answer.push(m.step(&[last])?);
        }
        Ok(answer)
    }

    /// The prompt `ids` as the server feeds the seat, from where `m` stands: every id but the
    /// last through the body's prompt call (`feed_head`: the body's batched prefill), the last as the first `next` step; then [`N`] greedy ids.
    fn seat_answer<B: ChainBody>(
        m: &mut GpuModel<B>,
        ids: &[u32],
        feed_head: fn(&mut GpuModel<B>, &[u32]) -> Result<(), GpuError>,
    ) -> Result<Vec<u32>, GateError> {
        let (&last, head) = ids.split_last().ok_or("an empty prompt")?;
        feed_head(m, head)?;
        let first = m.step(&[last])?;
        continue_from(m, first, N)
    }

    /// The Nano's head feed: the seat's prompt call — one id a step, several the batched
    /// [`GpuModel::prefill`].
    fn nano_head(m: &mut NemotronHModel, head: &[u32]) -> Result<(), GpuError> {
        match head.len() {
            0 => Ok(()),
            1 => m.step(head).map(|_| ()),
            _ => m.prefill(head).map(|_| ()),
        }
    }

    /// The Bolt's head feed: the seat's prompt call — one id a step, several the batched
    /// [`GpuModel::prefill`].
    fn bolt_head(m: &mut NemotronHMoeModel, head: &[u32]) -> Result<(), GpuError> {
        match head.len() {
            0 => Ok(()),
            1 => m.step(head).map(|_| ()),
            _ => m.prefill(head).map(|_| ()),
        }
    }

    /// What the body's model gives directly, the server stopped: for each prompt from an empty
    /// cache, its [`N`] answer ids (the prompt through `feed_head`, the way the seat feeds that
    /// body, then each answer fed back); and the extension's run, the prose prompt and its answer
    /// held then that answer's last id fed and [`N`] more ids, the split the server's kept slot
    /// runs.
    fn session_ids<B: ChainBody>(
        file: &Path,
        prompts: &[&[u32]],
        prose: &[u32],
        open: fn(Gpu, Split, usize) -> Result<GpuModel<B>, GpuError>,
        feed_head: fn(&mut GpuModel<B>, &[u32]) -> Result<(), GpuError>,
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut m = open(Gpu::new()?, split, SESSION_CTX)?;
        answers(&mut m, prompts, prose, feed_head)
    }

    /// The ids `m` gives, from an empty cache each time: each prompt, then the
    /// extension's held split (the prose prompt and its answer, the answer's
    /// last id, [`N`] more).
    fn answers<B: ChainBody>(
        m: &mut GpuModel<B>,
        prompts: &[&[u32]],
        prose: &[u32],
        feed_head: fn(&mut GpuModel<B>, &[u32]) -> Result<(), GpuError>,
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
        let mut out = Vec::new();
        for ids in prompts {
            m.reset()?;
            out.push(seat_answer(m, ids, feed_head)?);
        }
        m.reset()?;
        let held = seat_answer(m, prose, feed_head)?;
        let last = *held.last().ok_or("an empty held answer")?;
        let first = m.step(&[last])?;
        Ok((out, continue_from(m, first, N)?))
    }

    /// The Bolt session. A file the whole-card plan holds opens whole, as
    /// before. A file that plan refuses at the seat's least context opens
    /// placed: the seat's rule (`serve_seats/nemotron.rs`), and the open the
    /// server just ran. The placed plan is made again at the session's context.
    /// FAIL-first: the whole-card open of a file whose routed stacks are not
    /// IQ2_XXS, which names the stack and stops before any id.
    fn bolt_session(
        file: &Path,
        prompts: &[&[u32]],
        prose: &[u32],
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
        let mut m = bolt_model(file, SESSION_CTX)?;
        answers(&mut m, prompts, prose, bolt_head)
    }

    /// The Bolt session's model at `ctx` positions, opened as the seat opens the file
    /// ([`bolt_session`]).
    fn bolt_model(file: &Path, ctx: usize) -> Result<NemotronHMoeModel, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let inputs = moe_place::read(&split).map_err(|e| format!("{}: {e}", file.display()))?;
        let levers = bloomery_levers::at_main(SEAT_ACTS)?;
        let plan_levers = PlanLevers::from_levers(&levers)?;
        let census = gpu_census::census()?;
        let place = Place::choose_untiered(None, &census, "nemotron")?.place;
        let n_layers = inputs.model.layers;
        let whole = (place.machine_whole()?)(n_layers);
        if let Err(e) = inputs.plan(&whole, SEAT_STEPS.floor, &plan_levers) {
            println!(
                "session: the whole plan at {} positions refuses ({e}); placed at {ctx}",
                SEAT_STEPS.floor
            );
        } else {
            println!("session: whole at {ctx} positions");
            return Ok(NemotronHMoeModel::open(Gpu::new()?, split, ctx)?);
        }
        let machine = (place.machine_placed()?)(n_layers);
        let plan =
            inputs.plan_with(&machine, u64::try_from(ctx)?, &plan_levers, Experts::Placed)?;
        Ok(NemotronHMoeModel::open_placed(
            split,
            &plan,
            0,
            levers.host(),
        )?)
    }

    /// The Nano's prompt call as the seat feeds it: the batched [`GpuModel::prefill`] for several
    /// ids, a step for one.
    fn nano_feed(m: &mut NemotronHModel, ids: &[u32]) -> Result<u32, GpuError> {
        if ids.len() > 1 {
            m.prefill(ids)
        } else {
            m.step(ids)
        }
    }

    /// The Bolt's prompt call as the seat feeds it: the batched [`GpuModel::prefill`] for several
    /// ids, a step for one.
    fn bolt_feed(m: &mut NemotronHMoeModel, ids: &[u32]) -> Result<u32, GpuError> {
        if ids.len() > 1 {
            m.prefill(ids)
        } else {
            m.step(ids)
        }
    }

    /// What the session's model gives for a pair, each the answer's ids and the logits that chose
    /// its first token: the second prompt resumed from the first's checkpoint ([`resumed`]), the
    /// same prompt from an empty cache, and the same split run with no checkpoint, no answer and no
    /// rollback in between (the reference a restore is held to).
    struct Resumed {
        warm: (Vec<u32>, Vec<f32>),
        cold: (Vec<u32>, Vec<f32>),
        split: (Vec<u32>, Vec<f32>),
    }

    /// `ids` fed as prompt calls ended at `cuts` (positions in `ids`, ascending, inside it), each
    /// taking its checkpoints at its marks ([`prompt_marked`]).
    fn feed_calls<B: Marked + Rollback>(
        m: &mut GpuModel<B>,
        ids: &[u32],
        cuts: &[usize],
        feed: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
    ) -> Result<(), GateError> {
        let mut from = 0;
        for end in cuts.iter().copied().chain([ids.len()]) {
            if end > from {
                prompt_marked(m, &ids[from..end], feed)?;
            }
            from = end;
        }
        Ok(())
    }

    /// `m`'s answer to `ids` from where it stands, as the server runs a prompt's last call: every
    /// id but the last through the body's prompt calls, cut at `cuts` (the server's message-start
    /// cuts) and taking their checkpoints at their marks, the last as a step, then [`N`] greedy
    /// ids; and the logits of that step.
    fn marked_answer<B: Marked + Rollback>(
        m: &mut GpuModel<B>,
        ids: &[u32],
        cuts: &[usize],
        feed: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
    ) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let (&last, head) = ids.split_last().ok_or("an empty prompt")?;
        feed_calls(m, head, cuts, feed)?;
        let first = m.step(&[last])?;
        let mut row = vec![0f32; m.n_vocab()?];
        m.logits_into(&mut row)?;
        Ok((continue_from(m, first, N)?, row))
    }

    /// The pair's session run, the server's split exactly: the first prompt and its answer, the
    /// model cut back to the checkpoint the server restarts from (`pair.kept`), the second
    /// prompt's ids from there; the second prompt from an empty cache; and the second prompt's
    /// split with no restore: the first prompt's calls below `pair.kept` fed as they were, the
    /// second prompt's ids from there.
    fn resumed<B: Marked + Rollback>(
        m: &mut GpuModel<B>,
        pair: &Resume,
        feed: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
    ) -> Result<Resumed, GateError> {
        let at = pair.kept;
        let from_at = |cuts: &[usize]| cuts.iter().map(|c| c - at).collect::<Vec<_>>();
        let lead: Vec<usize> = pair
            .first_cuts
            .iter()
            .copied()
            .filter(|&c| c < at)
            .collect();
        m.reset()?;
        marked_answer(m, &pair.first, &pair.first_cuts, feed)?;
        m.rollback(u32::try_from(at)?)?;
        let warm = marked_answer(m, &pair.second[at..], &from_at(&pair.warm_cuts), feed)?;
        m.reset()?;
        let cold = marked_answer(m, &pair.second, &pair.cold_cuts, feed)?;
        m.reset()?;
        feed_calls(m, &pair.second[..at], &lead, feed)?;
        let split = marked_answer(m, &pair.second[at..], &from_at(&pair.warm_cuts), feed)?;
        Ok(Resumed { warm, cold, split })
    }

    /// The file's body, read once from its `general.architecture` at `run` — the gate's one
    /// dispatch point. Every clause is one path over both; what the body picks is the session's
    /// model, the way the seat feeds it a prompt, and the hparams the layer count reads.
    #[derive(Clone, Copy)]
    enum Body {
        /// `nemotron_h`, a Nemotron 3 Nano file: the seat's prefill one `GpuModel::step` over the
        /// ids.
        Nano,
        /// `nemotron_h_moe`. A file the whole-card plan holds opens whole; a
        /// file that plan refuses opens placed, the seat's rule. The seat's
        /// prefill is the body's batched `GpuModel::prefill`.
        Bolt,
    }

    impl Body {
        /// The body `file` declares, any other architecture refused by name.
        fn of(file: &Path, split: &Split) -> Result<Body, GateError> {
            let first = split
                .shard(0)
                .ok_or_else(|| format!("{} opened with no shard", file.display()))?;
            match Arch::detect(first).map_err(|e| format!("{}: {e}", file.display()))? {
                Arch::NemotronH => Ok(Body::Nano),
                Arch::NemotronHMoe => Ok(Body::Bolt),
                arch => Err(format!(
                    "{} is a {} file; the nemotron seat serves nemotron_h and nemotron_h_moe \
                     files",
                    file.display(),
                    arch.name(),
                )
                .into()),
            }
        }

        /// The architecture's name, the `load` record's `arch` word.
        fn name(&self) -> &'static str {
            match self {
                Body::Nano => "nemotron_h",
                Body::Bolt => "nemotron_h_moe",
            }
        }

        /// The layers the load runs. Bolt's `n_layer` counts the next-token
        /// block the file carries and does not load; the load record is the
        /// trunk. Nano has no such block.
        /// FAIL-first: a Bolt load whose record counts `block_count`.
        fn layers(&self, file: &Path, split: &Split) -> Result<u64, GateError> {
            let in_file = |e| format!("{}: {e}", file.display());
            let n = match self {
                Body::Nano => NanoHparams::read(split).map_err(in_file)?.n_layer,
                Body::Bolt => BoltHparams::read(split).map_err(in_file)?.n_trunk,
            };
            Ok(u64::try_from(n)?)
        }

        /// What the body's model gives for each pair of the checkpoint clauses ([`resumed`]).
        fn resume_session(&self, file: &Path, pairs: &[Resume]) -> Result<Vec<Resumed>, GateError> {
            match self {
                Body::Nano => {
                    let split =
                        Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
                    let mut m = NemotronHModel::open(Gpu::new()?, split, RESUME_CTX)?;
                    pairs
                        .iter()
                        .map(|p| resumed(&mut m, p, nano_feed))
                        .collect()
                }
                Body::Bolt => {
                    let mut m = bolt_model(file, RESUME_CTX)?;
                    pairs
                        .iter()
                        .map(|p| resumed(&mut m, p, bolt_feed))
                        .collect()
                }
            }
        }

        /// The ids the body's model gives directly ([`session_ids`]), the prompt fed the way the
        /// seat feeds that body, and the extension's run of the held split.
        fn session_ids(
            &self,
            file: &Path,
            prompts: &[&[u32]],
            prose: &[u32],
        ) -> Result<(Vec<Vec<u32>>, Vec<u32>), GateError> {
            match self {
                Body::Nano => session_ids(file, prompts, prose, NemotronHModel::open, nano_head),
                Body::Bolt => bolt_session(file, prompts, prose),
            }
        }
    }

    /// What the server answered, held until it is stopped and the session has the card.
    struct Answers {
        /// The server's `load` record: its context and `resident_bytes`.
        loaded: (u64, u64),
        prose: Vec<u32>,
        turn: Vec<u32>,
        prose_answer: Answer,
        turn_answer: Answer,
        /// The extension's resent answer, held to the session's run of the same split.
        resent: Option<Answer>,
        /// The checkpoint clauses' pairs ([`resume_pairs`]), their answers held to the session's
        /// runs.
        resumes: Vec<Resume>,
    }

    /// One pair of the checkpoint clauses: a first prompt, a second request that shares part of
    /// it and not the first's answer, and what the server answered the second with the cache on
    /// (from the checkpoint at or below what it shares) and off (from an empty slot).
    struct Resume {
        name: &'static str,
        /// Whether the restart sits on the Bolt's scan chunk grid (32 ids from a pass's start).
        aligned: bool,
        first: Vec<u32>,
        second: Vec<u32>,
        /// The positions the seat cuts the first prompt's call at (its message starts, where both
        /// runs keep [`CUT_RUN`] ids): the gate's own statement of the rule ([`message_cuts`]).
        first_cuts: Vec<usize>,
        /// Where the second request restarts: the standing checkpoint at or below what the
        /// second shares with the held sequence, which are the first call's cuts and its end
        /// (one id short of the prompt, the server steps the last).
        kept: usize,
        /// The cuts of the second prompt's call from `kept`, and of the whole prompt from 0.
        warm_cuts: Vec<usize>,
        cold_cuts: Vec<usize>,
        warm: Answer,
        cold: Answer,
        /// Each answer's tokens with the logprob the server printed for them (`n_probs`).
        warm_probs: Vec<(u32, String)>,
        cold_probs: Vec<(u32, String)>,
    }

    /// Where the seat cuts the prompt call `ids[from..ids.len() - 1]`: at each position holding
    /// `marker` strictly inside it where both runs keep [`CUT_RUN`] ids.
    fn message_cuts(ids: &[u32], marker: u32, from: usize) -> Vec<usize> {
        let to = ids.len() - 1;
        let mut cuts = Vec::new();
        let mut last = from;
        for (u, &id) in ids.iter().enumerate().take(to).skip(from + 1) {
            if id == marker && u >= last + CUT_RUN && u + CUT_RUN <= to {
                cuts.push(u);
                last = u;
            }
        }
        cuts
    }

    /// The prose prompt with its second half replaced by ids the file's vocabulary holds.
    fn edited(prose: &[u32]) -> Vec<u32> {
        let half = prose.len() / 2;
        let mut ids = prose[..half].to_vec();
        ids.extend(prose[half..].iter().map(|&id| id + 1));
        ids
    }

    /// The plan card the seat's whole-card load is held to at `ctx` positions: the seat's own
    /// plan (`serve_seats/nemotron.rs` `run`: the family's `place::read`, the census's `a` card
    /// untiered, `Experts::Card`), made again here so its terms can be read. `None` for a file the
    /// seat loads placed (a Bolt file whose whole-card plan refuses at the least context a seat
    /// asks): its card holds a share of the experts and the load's tally is of that share, which
    /// is not this clause's.
    fn whole_card_totals(
        file: &Path,
        body: Body,
        ctx: u64,
    ) -> Result<Option<CardTotals>, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let inputs = match body {
            Body::Nano => nano_place::read(&split),
            Body::Bolt => moe_place::read(&split),
        }
        .map_err(|e| format!("{}: {e}", file.display()))?;
        let levers = bloomery_levers::at_main(SEAT_ACTS)?;
        let plan_levers = PlanLevers::from_levers(&levers)?;
        let census = gpu_census::census()?;
        let place = Place::choose_untiered(None, &census, "nemotron")?.place;
        let whole = (place.machine_whole()?)(inputs.model.layers);
        if matches!(body, Body::Bolt)
            && inputs.plan(&whole, SEAT_STEPS.floor, &plan_levers).is_err()
        {
            return Ok(None);
        }
        let plan = inputs.plan_with(&whole, ctx, &plan_levers, Experts::Card)?;
        Ok(Some(plan.cards[0].clone()))
    }

    /// `load_holds_the_plan` (the module header): the server's `load` record's `resident_bytes`
    /// at its context `ctx`, against the plan's terms for the card at that context
    /// ([`plan_hold::judge`]), the plan made here being the server's (its card bytes are the
    /// `need` record's, `cards`).
    fn load_holds_the_plan(
        file: &Path,
        body: Body,
        (ctx, resident): (u64, u64),
        cards: &[&str],
    ) -> Result<bool, GateError> {
        let Some(totals) = whole_card_totals(file, body, ctx)? else {
            println!(
                "load_holds_the_plan: skipped by name, the seat loads this file placed (its \
                 whole-card plan refuses at {} positions)",
                SEAT_STEPS.floor
            );
            return Ok(true);
        };
        let (same, line) = plan_hold::same_plan(&totals, plan_hold::need_card_bytes(cards, 0)?);
        println!("load_holds_the_plan: ctx {ctx}: {line}: the same plan {same}");
        let held = match whole_pass_bytes(file, body, ctx)? {
            Some((rows, made)) => {
                println!(
                    "load_holds_the_plan: ctx {ctx}: the load's pass takes the card's room: {rows} \
                     rows, {made} B [derived: `pass_bytes`], where the plan's prompt term is {} B",
                    totals.prompt_bytes
                );
                plan_hold::with_pass(&totals, made)
            }
            None => totals,
        };
        let judged = plan_hold::judge(resident, &held);
        println!("load_holds_the_plan: ctx {ctx}: {}", judged.line());
        Ok(same && judged.holds())
    }

    /// The rows and bytes of the prompt pass a whole-card load of `file` at `ctx` positions makes
    /// when that pass is the card's room's (the Bolt's: [`pass_rows_max`] rows at most and `ctx`,
    /// a multiple of 64 from 64 on, the room permitting, which the fixture's few GiB leave
    /// whole); `None` for the body whose pass is the plan's fixed rows (the Nano's `PASS_ROWS`
    /// rows at every context past them, a constant the slope clause cancels). The bytes are
    /// `place::pass_bytes` of the whole-card widths (`PassDims::placed` false: no host sums), the
    /// figure `Prompt::new` holds the allocated buffers to.
    fn whole_pass_bytes(
        file: &Path,
        body: Body,
        ctx: u64,
    ) -> Result<Option<(usize, u64)>, GateError> {
        if matches!(body, Body::Nano) {
            return Ok(None);
        }
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let hp = BoltHparams::read(&split).map_err(|e| format!("{}: {e}", file.display()))?;
        let dims = PassDims {
            placed: false,
            ..moe_place::pass_dims(&hp, moe_place::forms_of(&split, &hp))
        };
        let rows = pass_rows(ctx, pass_rows_max(hp.top_k_max()))?;
        Ok(Some((
            rows,
            u64::try_from(moe_place::pass_bytes(&dims, rows))?,
        )))
    }

    /// The rows a Bolt whole-card pass takes at `ctx` positions with the room to spare:
    /// `choose_pass_rows`' largest multiple of 64 in `64..=min(cap, ctx)`, `ctx` itself below 64;
    /// `cap` is the model's [`pass_rows_max`].
    fn pass_rows(ctx: u64, cap: usize) -> Result<usize, GateError> {
        let hi = cap.min(usize::try_from(ctx)?);
        Ok(if hi < 64 { hi } else { hi / 64 * 64 })
    }

    /// The clauses on one server: `load_and_listen` through the prefix clauses; `None` when the
    /// server never listened.
    fn served(
        dir: &Path,
        file: &Path,
        default_ctx: Option<u64>,
        body: Body,
        layers: u64,
    ) -> Result<(Option<Answers>, bool), GateError> {
        let mut ok = true;
        let d = dir.join("serve");
        std::fs::create_dir_all(&d)?;
        let (cmd, mut all) = SEAT.command(file)?;
        all.extend(["--port".to_owned(), "0".to_owned()]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the server never listened: {e}");
                check(&mut ok, "load_and_listen", false);
                return Ok((None, ok));
            }
        };
        let text = std::fs::read_to_string(&err_log).unwrap_or_default();
        let records = server_log(&err_log, record::BLOOMERY_SERVE_NEMOTRON)?;
        let load = records.one(&record::LOAD_NEMOTRON)?;
        let listen = records.one(&record::LISTENING_NEMOTRON)?;
        let named = ctx_line(&text).and_then(|l| field(l, "ctx"));
        let same_ctx = default_ctx.is_none_or(|c| named == Some(c));
        let loaded = load.word("arch")? == body.name()
            && load.u64("slots")? == 1
            && load.u64("layers")? == layers
            && listen.u64("slots")? == 1;
        let ctx_is_plans =
            named.is_some() && named == Some(load.u64("ctx")?) && named == Some(listen.u64("ctx")?);
        let in_order = load.at() < listen.at();
        println!(
            "serve at {addr}: ctx line {:?} (the plan run's {same_ctx}); load {:?}; listening \
             {:?}; load names arch={}, one slot and {layers} layers {loaded}; ctx is the line's \
             {ctx_is_plans}; load before listening {in_order}",
            ctx_line(&text),
            load.line(),
            listen.line(),
            body.name()
        );
        check(
            &mut ok,
            "load_and_listen",
            same_ctx && loaded && ctx_is_plans && in_order,
        );
        let need = records.one(&record::NEED)?;
        let loaded_at = (load.u64("ctx")?, load.u64("resident_bytes")?);
        let held = load_holds_the_plan(file, body, loaded_at, &need.csv("cards")?);
        check(
            &mut ok,
            "load_holds_the_plan",
            held.unwrap_or_else(|e| {
                println!("load_holds_the_plan: {e}");
                false
            }),
        );
        let url = |p: &str| format!("http://{addr}{p}");
        let prose = tokenized(&url, PROSE)?;
        let messages = json!([{ "role": "user", "content": TURN }]);
        let turn = rendered(&url, messages.clone())?;
        // The clauses that compare with the session (`completion_ids`) read these two, each from
        // an empty cache.
        let (prose_answer, _) = greedy(&url, prose.clone(), N, &d, "prose", false)?;
        let (turn_answer, turn_body) = greedy(&url, turn.clone(), N, &d, "turn", false)?;
        // A clause whose requests fail is that clause's FAIL, printed; the gate goes on.
        for (name, run) in [
            (
                "chat_is_200",
                chat_is_those_ids(&url, &d, messages, N, (&turn_answer, &turn_body)),
            ),
            ("edit_resend_is_a_fresh_run", edit_resend(&url, &d, &prose)),
        ] {
            let pass = run.unwrap_or_else(|e| {
                println!("{name}: {e}");
                false
            });
            check(&mut ok, name, pass);
        }
        let resent = match extension(&url, &d, &prose, &prose_answer) {
            Ok(r) => Some(r),
            Err(e) => {
                println!("extension_keeps_the_held_sequence: {e}");
                None
            }
        };
        check(
            &mut ok,
            "extension_keeps_the_held_sequence",
            resent.as_ref().is_some_and(|r| r.cache_n > 0),
        );
        let resumes = match resume_pairs(&url, &d) {
            Ok(r) => r,
            Err(e) => {
                println!("shared_prompt_keeps_its_checkpoint: {e}");
                Vec::new()
            }
        };
        let kept = !resumes.is_empty() && resumes.iter().all(|r| r.warm.cache_n == r.kept as u64);
        check(&mut ok, "shared_prompt_keeps_its_checkpoint", kept);
        println!("server stopped: {}", s.stop()?);
        Ok((
            Some(Answers {
                loaded: loaded_at,
                prose,
                turn,
                prose_answer,
                turn_answer,
                resent,
                resumes,
            }),
            ok,
        ))
    }

    /// How a pair's second prompt goes on from its first.
    enum Goes {
        /// The first and [`RESUME_TAIL`] ids of the text from this position.
        Text(usize),
        /// The first's ids to this position, then ids it does not hold.
        Parts(usize),
    }

    /// [`greedy`] with `n_probs: 1`: the answer, and each token with the logprob the server printed
    /// for it as the server's JSON text (equal logits give equal text).
    fn greedy_probs(
        url: &dyn Fn(&str) -> String,
        prompt: Vec<u32>,
        dir: &Path,
        name: &str,
        cache: bool,
    ) -> Result<(Answer, Vec<(u32, String)>), GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": N, "temperature": 0, "return_tokens": true,
            "cache_prompt": cache, "n_probs": 1,
        });
        let (st, text) = curl(&url("/completion"), Some(&body), false)?;
        std::fs::write(dir.join(format!("{name}.json")), &text)?;
        let v = json_of("/completion", st, &text)?;
        let tokens = ids_of(&v["tokens"])?;
        let stop = stop_of(&v)?.to_owned();
        let cache_n = v["timings"]["cache_n"]
            .as_u64()
            .ok_or("/completion: missing or invalid timings.cache_n")?;
        let probs = v["completion_probabilities"]
            .as_array()
            .ok_or("/completion: no completion_probabilities at n_probs 1")?
            .iter()
            .map(|e| {
                let id = e["id"].as_u64().ok_or("a probabilities entry with no id")?;
                Ok((u32::try_from(id)?, e["logprob"].to_string()))
            })
            .collect::<Result<Vec<_>, GateError>>()?;
        println!("{name} completion tokens {tokens:?} stop {stop} cache_n {cache_n}");
        Ok((
            Answer {
                prompt,
                tokens,
                stop,
                cache_n,
            },
            probs,
        ))
    }

    /// `shared_prompt_keeps_its_checkpoint` (the module header), the server's half: for each
    /// pair, the first prompt answered with the cache on, then a second that shares part of it
    /// and not the answer, with the cache on (the second shares the first's prompt and not its
    /// generated tail, so the slot's held sequence is longer than the shared prefix) and with it
    /// off. The ids come from [`RESUME_TEXT`] doubled. The first two pairs are one call each
    /// (the second extends the first by [`RESUME_TAIL`] ids); the marked pairs' first prompt
    /// carries message starts ([`MARKED_RUNS`]), so the seat cuts it into calls and a second that
    /// parts from it between two cuts restarts at the nearer one below.
    fn resume_pairs(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<Vec<Resume>, GateError> {
        let base = tokenized(url, &format!("{RESUME_TEXT} {RESUME_TEXT}"))?;
        let marker = match tokenized(url, MESSAGE_START)?.as_slice() {
            &[id] => id,
            other => {
                return Err(format!(
                    "{MESSAGE_START} tokenizes to {other:?}, not one id: no message start to mark"
                )
                .into());
            }
        };
        let short = |end: usize| {
            format!(
                "the doubled text tokenizes to {} ids, short of {end}",
                base.len()
            )
        };
        // A marked prompt: the runs of ids of the text, a start between each; its first id moved
        // by `salt` so no pair's prompt shares a prefix with another's held sequence.
        let runs: usize = MARKED_RUNS.iter().sum();
        let marked = |salt: u32| -> Result<Vec<u32>, GateError> {
            let words = base.get(..runs).ok_or_else(|| short(runs))?;
            let mut ids = Vec::new();
            let mut taken = 0;
            for (i, run) in MARKED_RUNS.iter().enumerate() {
                if i > 0 {
                    ids.push(marker);
                }
                ids.extend_from_slice(&words[taken..taken + run]);
                taken += run;
            }
            ids[0] += salt;
            Ok(ids)
        };
        // (name, restart grid-aligned, first prompt, how the second goes on from it)
        let mut specs: Vec<(&'static str, bool, Vec<u32>, Goes)> = Vec::new();
        for (name, aligned, at) in [
            ("aligned", true, RESUME_ALIGNED),
            ("off_grid", false, RESUME_OFF_GRID),
        ] {
            let ids = base.get(..at).ok_or_else(|| short(at))?;
            specs.push((name, aligned, ids.to_vec(), Goes::Text(at)));
        }
        // The first prompt's starts stand at 14, 28, 42 (cut) and 56 (header-like, not cut); its
        // call ends at 61. The pairs resume at the end (more than one point stands below it), at
        // the last cut (the last message's turn, 3 ids short of the divergence) and at the one
        // before it.
        specs.push(("marked_end", false, marked(1)?, Goes::Text(20)));
        specs.push(("marked_last", false, marked(2)?, Goes::Parts(45)));
        specs.push(("marked_before", false, marked(3)?, Goes::Parts(31)));
        let mut out = Vec::new();
        for (name, aligned, first, goes) in specs {
            let first_cuts = message_cuts(&first, marker, 0);
            let end = first.len() - 1;
            let (answer, _) = greedy(
                url,
                first.clone(),
                N,
                dir,
                &format!("resume-{name}-first"),
                true,
            )?;
            let second = match goes {
                // The first and a tail: the text's ids from `from`, the first of them not the
                // answer's first token, so the held sequence is longer than the shared prefix.
                Goes::Text(from) => {
                    let mut ids = first.clone();
                    ids.extend_from_slice(
                        base.get(from..from + RESUME_TAIL)
                            .ok_or_else(|| short(from + RESUME_TAIL))?,
                    );
                    if answer.tokens.first() == Some(&ids[first.len()]) {
                        ids[first.len()] += 1;
                    }
                    ids
                }
                // The first's ids to `at` and 8 other ids, so the call from the checkpoint below
                // `at` is a GEMM's: ids the vocabulary holds, none the first's.
                Goes::Parts(at) => {
                    let mut ids = first[..at].to_vec();
                    ids.extend(first[at..at + 8].iter().map(|&id| id + 1));
                    ids
                }
            };
            let shared = first
                .iter()
                .zip(&second)
                .take_while(|(a, b)| a == b)
                .count();
            let kept = first_cuts
                .iter()
                .copied()
                .chain([end])
                .filter(|&p| p <= shared)
                .max()
                .unwrap_or(0);
            let (warm, warm_probs) = greedy_probs(
                url,
                second.clone(),
                dir,
                &format!("resume-{name}-warm"),
                true,
            )?;
            let (cold, cold_probs) = greedy_probs(
                url,
                second.clone(),
                dir,
                &format!("resume-{name}-cold"),
                false,
            )?;
            println!(
                "resume {name}: the first prompt {} ids cut at {first_cuts:?}, the second {} ids                  shares {shared}; the second kept {} (the standing checkpoint below it is {kept})                  and its answer equals the cache-off run's {}",
                first.len(),
                second.len(),
                warm.cache_n,
                warm.tokens == cold.tokens
            );
            out.push(Resume {
                name,
                aligned,
                warm_cuts: message_cuts(&second, marker, kept),
                cold_cuts: message_cuts(&second, marker, 0),
                first,
                second,
                first_cuts,
                kept,
                warm,
                cold,
                warm_probs,
                cold_probs,
            });
        }
        Ok(out)
    }

    /// `edit_resend_is_a_fresh_run` (the module header): the slot holds the prose prompt and its
    /// answer, and the same prompt with its second half changed is sent.
    fn edit_resend(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        prose: &[u32],
    ) -> Result<bool, GateError> {
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "prose-held", true)?;
        let changed = edited(prose);
        let (fresh, _) = greedy(url, changed.clone(), N, dir, "edit-fresh", false)?;
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "prose-held-again", true)?;
        let (resent, _) = greedy(url, changed, N, dir, "edit-resent", true)?;
        println!(
            "edit resend: ids equal the fresh run's {}; cache_n {} is 0",
            resent.tokens == fresh.tokens,
            resent.cache_n
        );
        Ok(resent.tokens == fresh.tokens && resent.cache_n == 0)
    }

    // PIN(2026-10-16): the kept slot's answer is held to the run of its held split
    // (`extension_is_the_held_run`), no longer to a fresh run of the longer prompt: since the
    // prompt path runs passes, a fresh run is one pass over all of it, and the held split's steps
    // differ from it by the q8 rounding of the activations at the Q8_0 sites (the prose prompt's
    // resent and fresh answers part on the batched path).
    /// `extension_keeps_the_held_sequence` (the module header): the slot holds the prose prompt
    /// and its answer (`held`'s tokens, from an empty cache), and the prompt with that answer
    /// appended is sent. Its answer, kept for `extension_is_the_held_run`.
    fn extension(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        prose: &[u32],
        held: &Answer,
    ) -> Result<Answer, GateError> {
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "extension-held", true)?;
        let mut longer = prose.to_vec();
        longer.extend(&held.tokens);
        let (resent, _) = greedy(url, longer, N, dir, "extension-resent", true)?;
        println!("extension: cache_n {} is above 0", resent.cache_n);
        Ok(resent)
    }

    /// The `resident_bytes` of a model `open` opens whole on the card at `ctx` positions,
    /// dropped again before the caller opens the next.
    fn resident_at<B: ChainBody>(
        file: &Path,
        open: fn(Gpu, Split, usize) -> Result<GpuModel<B>, GpuError>,
        ctx: usize,
    ) -> Result<u64, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let m = open(Gpu::new()?, split, ctx)?;
        Ok(u64::try_from(m.resident_bytes())?)
    }

    /// `load_grows_as_the_plan_counts` (the module header): the server's load at its context
    /// `loaded` and an open of the seat's own whole-card kind at the body's lesser context
    /// (read before the step is captured, which allocates no tallied buffer) differ by what the
    /// plan's formulas at the two contexts differ by ([`plan_hold::grows`]). The lesser context
    /// is [`SESSION_CTX`] for the Nano, whose pass is `PASS_ROWS` (512)
    /// rows at both; for the Bolt it is
    /// [`pass_rows_max`] of its picks, the least at which its whole-card pass takes the rows it
    /// takes at the
    /// server's context, so the pass (the card's room's, beside the plan's formulas) cancels.
    fn load_grows_as_the_plan_counts(
        file: &Path,
        body: Body,
        (hi_ctx, hi_resident): (u64, u64),
    ) -> Result<bool, GateError> {
        let lo_open = match body {
            Body::Nano => SESSION_CTX,
            Body::Bolt => {
                let split =
                    Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
                let hp =
                    BoltHparams::read(&split).map_err(|e| format!("{}: {e}", file.display()))?;
                pass_rows_max(hp.top_k_max())
            }
        };
        let lo_ctx = u64::try_from(lo_open)?;
        let (Some(lo), Some(hi)) = (
            whole_card_totals(file, body, lo_ctx)?,
            whole_card_totals(file, body, hi_ctx)?,
        ) else {
            println!(
                "load_grows_as_the_plan_counts: skipped by name, the seat loads this file placed"
            );
            return Ok(true);
        };
        if hi_ctx <= lo_ctx {
            return Err(format!(
                "the server loaded {hi_ctx} positions, not over the {lo_ctx} the slope's lesser \
                 load takes: no slope between them (a card budget that holds less)"
            )
            .into());
        }
        let lo_resident = match body {
            Body::Nano => resident_at(file, NemotronHModel::open, lo_open)?,
            Body::Bolt => resident_at(file, NemotronHMoeModel::open, lo_open)?,
        };
        let slope = plan_hold::grows((lo_ctx, lo_resident, &lo), (hi_ctx, hi_resident, &hi));
        println!("load_grows_as_the_plan_counts: {}", slope.line());
        Ok(slope.holds())
    }

    /// `completion_ids` (the module header), the server stopped and the session on the card.
    fn completion_ids(file: &Path, body: Body, a: &Answers) -> Result<bool, GateError> {
        let mut ok = true;
        let (ids, extended) =
            body.session_ids(file, &[a.prose.as_slice(), a.turn.as_slice()], &a.prose)?;
        let prose = agree(&a.prose_answer.tokens, &a.prose_answer.stop, &ids[0]);
        let turn = agree(&a.turn_answer.tokens, &a.turn_answer.stop, &ids[1]);
        println!(
            "completion ids: the prose prompt's {} tokens are the session's {prose}; the chat \
             turn's {} tokens are the session's {turn}",
            a.prose_answer.tokens.len(),
            a.turn_answer.tokens.len()
        );
        check(&mut ok, "completion_ids", prose && turn);
        let slope = load_grows_as_the_plan_counts(file, body, a.loaded).unwrap_or_else(|e| {
            println!("load_grows_as_the_plan_counts: {e}");
            false
        });
        check(&mut ok, "load_grows_as_the_plan_counts", slope);
        let held = a
            .resent
            .as_ref()
            .is_some_and(|r| agree(&r.tokens, &r.stop, &extended));
        println!(
            "extension: the resent answer is the session's run of the held split (the prose \
             prompt and its answer, the answer's last id, {N} more) {held}"
        );
        check(&mut ok, "extension_is_the_held_run", held);
        let resumed = body
            .resume_session(file, &a.resumes)
            .and_then(|runs| resumed_answers(body, &a.resumes, &runs))
            .unwrap_or_else(|e| {
                println!("resumed_answer_is_the_same_split_run: {e}");
                false
            });
        check(&mut ok, "resumed_answer_is_the_same_split_run", resumed);
        Ok(ok)
    }

    /// The server's answer is the session's [`N`] ids when it ran to its limit, and their head
    /// when it stopped on the end token (the session runs on past it and the server's list stops
    /// before it).
    fn answered(served: &Answer, session: &[u32]) -> bool {
        if served.stop == "eos" {
            session.len() > served.tokens.len() && session.starts_with(&served.tokens)
        } else {
            served.tokens == session
        }
    }

    /// Two session runs' ids and first-token logits, bit for bit.
    fn same_run(a: &(Vec<u32>, Vec<f32>), b: &(Vec<u32>, Vec<f32>)) -> bool {
        a.0 == b.0
            && a.1.len() == b.1.len()
            && a.1
                .iter()
                .zip(&b.1)
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The largest absolute difference of two runs' first-token logits.
    fn drift(a: &(Vec<u32>, Vec<f32>), b: &(Vec<u32>, Vec<f32>)) -> f32 {
        a.1.iter()
            .zip(&b.1)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    /// `resumed_answer_is_the_same_split_run` (the module header), the comparison: for each pair
    /// the server's answer from the checkpoint is the session's run of the same split (ids); the
    /// session's resumed run is the same split run with no restore (ids and the first token's
    /// logits, bit for bit): the checkpoint gives back what the first call left, whichever the
    /// restart; and where the restart's arithmetic is the whole prompt's (a Nano's, whose
    /// prompt pass is the step scan with no chunk grid, and a Bolt's chunk-aligned pair) the
    /// whole prompt fed from an empty cache is the same bit for bit in the session, and in the
    /// server by ids and the printed logprobs of its cache-on and cache-off runs. A Bolt's
    /// off-grid pair parts from the whole prompt's arithmetic by the scan's chunk grid alone: the
    /// clause prints how far (information; no tolerance is invented for it).
    fn resumed_answers(body: Body, pairs: &[Resume], runs: &[Resumed]) -> Result<bool, GateError> {
        if pairs.is_empty() {
            return Err("no pair of the checkpoint clauses ran".into());
        }
        let mut holds = true;
        for (pair, run) in pairs.iter().zip(runs) {
            let served = answered(&pair.warm, &run.warm.0);
            let restored = same_run(&run.warm, &run.split);
            let whole_arithmetic = pair.aligned || matches!(body, Body::Nano);
            let whole_session = same_run(&run.warm, &run.cold);
            let whole_server = answered(&pair.cold, &run.cold.0)
                && pair.warm.tokens == pair.cold.tokens
                && pair.warm_probs == pair.cold_probs;
            let first_apart = run.warm.0.iter().zip(&run.cold.0).position(|(a, b)| a != b);
            println!(
                "resume {}: the server's resumed answer is the session's run of the same split \
                 {served}; the session's resumed run is the split run with no restore {restored} \
                 (logits apart by at most {:e}); the whole prompt's run in the session {whole_session} \
                 (logits apart by at most {:e}, first id apart {first_apart:?}) and in the server {whole_server} \
                 (held to it: {whole_arithmetic})",
                pair.name,
                drift(&run.warm, &run.split),
                drift(&run.warm, &run.cold),
            );
            holds &= served && restored && (!whole_arithmetic || (whole_session && whole_server));
        }
        Ok(holds)
    }

    pub fn run() -> Result<(), GateError> {
        let dir = SEAT.dir(USAGE)?;
        std::fs::create_dir_all(&dir)?;
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let body = Body::of(&file, &split)?;
        let layers = body.layers(&file, &split)?;
        drop(split);
        let mut ok = true;
        let (default_ctx, pass) = plan_only_names_its_default(&dir, &file)?;
        ok &= pass;
        ok &= second_slot_is_served(&dir, &file)?;
        let (answers, pass) = served(&dir, &file, default_ctx, body, layers)?;
        ok &= pass;
        if let Some(a) = answers {
            ok &= completion_ids(&file, body, &a)?;
        }
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_nemotron_serve the seat plans its default and says so, serves two slots \
             that answer as each does alone, loads at the context it named, answers the session's \
             ids, serves the chat turn, and keeps a prefix where the sequence stands or a \
             checkpoint of it"
        );
        Ok(())
    }
}
