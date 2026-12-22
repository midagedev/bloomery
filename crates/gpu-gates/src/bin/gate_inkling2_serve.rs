//! `gate_inkling2_serve` — the Inkling 2 seat of `bloomery-serve` against the model it serves, on
//! the inkling2 file of the profile (`BLOOMERY_REF_MODEL`; the fixture under the fixture tier):
//! the family's serve gate. The seat holds the whole model on one card, one sequence a slot, feeds a
//! prompt by the body's prompt rule (`app::Prompt`), keeps a prefix a request shares with the
//! slot down to the body's floor (the end it has written to less the conv ring's reach, every
//! store being positional) or at the checkpoint of a user message's opening (the conv rings'
//! copy), and takes a rollback within that reach: a deeper one is refused by name. A draft's
//! commit is the path that asks a body for one.
//!
//!     gate_inkling2_serve --dir <dir>
//!
//! Every server is `bloomery-serve --model inkling2 -m <file> …` beside this binary,
//! `BLOOMERY_REF_MODEL` removed from its environment. Logs per server in `<dir>/<name>/`
//! (`server.err`, the responses).
//!
//! Without a load:
//!
//! - `plan_only_names_its_default`: `--plan` with no `--place`, `--ctx` or `--parallel` exits 0 and
//!   prints `place unset`, the plan record and the `parallel` line, in that order, and no `load`
//!   or `listening` record; the `parallel` line is the default's one slot. The one `ctx` line
//!   holds its word (`ctx_ladder::default_line_held`) and names the plan's `ctx_max`; that
//!   context stands (`--ctx <ctx_max> --plan` exits 0) on the default's window, its `draft rule`
//!   naming the 32 rows and no yield. Above the default: every step (`ctx_ladder::STEP`) up to the
//!   32-row plan's largest context plans on the 32 rows, every step above that up to the 8-row
//!   plan's largest on the 8-row window, its `draft rule` naming the yield (two largest contexts
//!   that are one is a named FAIL: the yield would not be exercised), and the step above the
//!   8-row largest is refused, its text naming the context and that largest. The two largest
//!   contexts are the plans' own (`window_maxima`; the PIN of 2026-12-06).
//! - `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the shared slot clauses
//!   (`shared/serve_gate.rs`'s `second_slot_is_served`; the last two load the file at two slots of
//!   4,096 positions): two sequences switched in turns answer as each does alone. FAIL-first: a swap that
//!   leaves the visits' stores where they stand is red.
//! - `kv_giveback_reset_is_refused_off_a_floor`: `--kv-giveback reset --plan` on the fixture (whole on
//!   the card, no K/V floor, so nothing to give back) exits non-zero, its stderr names the flag and the
//!   load's shape, and no `plan` record is printed (the seat's early refusal, before the plan). A seat
//!   that took the flag and gave nothing back would print the plan and exit 0.
//! - `give_back_is_read_off_the_seat` (the first served clause, before any request): the seat attaches the K/V
//!   give-back whatever the flag says, so `GET /cache` carries `gave_back` 0 (the engine's running total, read
//!   from the seat through its engine thread; `null` is a seat with none) and a `POST /cache/clear` of the empty slot
//!   answers `gave_back` 0 too. A handle that did not ask the seat for its total (`SeatEngine::gave_back_bytes`
//!   answering `None`) reads `null` in both.
//! - `recall_window_yields_to_the_context` (plans, then two servers): the recall draft's default
//!   window (32 rows) is held at the floor context when the seat decides it, so a `--ctx` the 8-row
//!   plan holds and the 32-row plan does not is a start, not a refusal. The gate reads the two
//!   largest contexts, each from its plan's own refusal of a `--ctx` at the trained context
//!   (`window_maxima`: the 32-row plan's under a set `BLOOMERY_RECALL_WIDE=32`, the 8-row plan's
//!   under `off`; the card budget of the tier puts both under the trained limit, the 8-row one
//!   above the other), and then: at the 8-row maximum, `BLOOMERY_DRAFT=recall` and the unset word
//!   plan (exit 0, a plan record at that context) and their `draft rule` record names 8 rows with
//!   the reason and no 32; at the 32-row maximum the record names 32 rows; a set
//!   `BLOOMERY_RECALL_WIDE=32` at the 8-row maximum is refused, its message naming the lever and
//!   the context; a context past both is refused with no plan record; and a server started at the
//!   8-row maximum listens, loads that context and holds the resident bytes of one under
//!   `BLOOMERY_RECALL_WIDE=off` (the window's conv rings are not built). Those servers, and a third
//!   under `off` at [`LOW_CTX`], are also held to their plan (the two clauses below).
//! - `load_holds_the_plan`: each of those servers' `load` record's `resident_bytes` is inside its
//!   plan's card terms at the context it loaded (`plan_hold::judge`): at least the plan's four
//!   formulas (dense, experts, kv, stage_rows) and at most the plan's card bytes. The plan's card
//!   bytes are the `need` record's, and this gate's own plan at the context reproduces them
//!   (`plan_hold::same_plan`; `Inputs::read` with no verify window, the census's whole-card
//!   machine [`Place::machine_whole`], the body's `plan`). The plan counts the prompt pass's
//!   buffers as the card's prompt term (`place::Inputs::plan`); until 2026-12-06 it kept them out
//!   of the expert budget and counted them in no term, and the load stood 12,954,788 B past the
//!   plan's card bytes at every context. The whole-card load also holds the token table on the
//!   card (492,106,752 B on the fixture, measured 2026-12-06 from the resident weights), and
//!   since round tokplan (2026-12-06) the plan counts it there (the seat plans a whole-card shape
//!   over `Place::machine_whole`, whose stage card holds the table; a placed shape plans over the
//!   untiered machine, its rows gathered on the host): the plan's dense formula is the load's
//!   dense weights (1,434,128,384 B on the fixture). Measured on the box's RTX 5090 after it
//!   (`ctx` 88,064, the edge): the load holds 6,795,044,004 B, the plan 7,501,674,076 B,
//!   6,550,042,624 B of them the formulas (dense 1,434,128,384, experts 3,538,956,288, kv
//!   1,576,957,952) and 951,631,452 B set aside (rounding 120,897,536, scratch 67,108,864, context
//!   536,870,912, prompt 226,754,140); the load holds 245,001,380 B beside the formulas, 169,759,160
//!   B of the plan's count under the context term unspent, the same at [`LOW_CTX`]. Before it the
//!   context term, which no tally holds, covered the table and the clause did not see it: the
//!   band's edge (the plan's card bytes less the context term) read the load 323,071,560 B past
//!   the plan on the fixture. FAIL-first: the plan counting half a position's cost puts its card
//!   bytes under what the load holds, and the clause is red; the prompt term not grown
//!   (2026-12-06) puts the load 12,954,788 B past the plan at all three contexts; the table left
//!   on the host (the seat's plan over `machine_untiered`, as on the main of 2026-12-06) puts the
//!   load 323,071,560 B past the band's edge [measured]; a gate plan and a seat plan over different
//!   machines differ in card bytes, so `plan_hold::same_plan` is red too [derived, not run]; a
//!   default, a largest context and a refusal read from one plan function stay consistent under
//!   any of them, which is why no other clause here saw it.
//! - `load_grows_as_the_plan_counts`: the `off` servers at the edge and at [`LOW_CTX`] differ in
//!   `resident_bytes` by exactly what the plan's formulas differ by (`plan_hold::grows`), the
//!   constants the load holds beside them (the step and pass buffers) cancelling. FAIL-first: a
//!   plan formula that counts half of a position's bytes reads as a slope off by that half, however
//!   far inside the plan's card bytes the load still is.
//!
//! One server as a user starts it, `--port 0` and no other flag:
//!
//! - `load_and_listen`: it listens; the `load` record comes before the `listening` record; the load
//!   names the body's arch word, one slot and a captured step graph, and its `ctx` and the
//!   `listening` record's are the `ctx` line's: the context the plan chose is the context the load
//!   made.
//! - `engine_thread_is_pinned`: the `load` record says `pin_main=on pinned=true`. The seat opens on
//!   an `engine` thread of its own, the thread its step and pass call the pool from, and pins it
//!   to the pool's dispatcher cpu slot under `BLOOMERY_PIN_MAIN`'s default (`serve_seats/pin.rs`): `pinned` is
//!   the pin call's own answer on that thread. Then a second server under `BLOOMERY_PIN_MAIN=0`
//!   loads and listens, and its `load` record says `pin_main=off pinned=false`: the seat acts on
//!   the lever (a set `0` is not refused by name) and leaves the thread floating.
//! - `tokenize_is_the_oracles` (b): `/tokenize` of the text of each oracle prompt
//!   (`tools/ref/data/inkling2/{a..e}.txt`) at `add_special` false answers the ids the family's
//!   reference tokenizer made of it (`{a..e}.ids`).
//! - `chat_renders_through_the_template` (c): `/apply-template` of one user turn is the Inkling
//!   template's render of it byte for byte (system block with the default thinking effort, then
//!   the user block), the render the reference tree's jinja engine gave.
//! - `chat_is_200` (c): `/v1/chat/completions` of a turn at temperature 0 is a 200 whose `usage`
//!   counts the template's ids and the completion's tokens, and whose message text is inside the
//!   text of the ids the same turn gives through `/completion`.
//! - `tool_call_parses_into_tool_calls` (c): a chat request that lists a function and forces it
//!   by name answers one `tool_calls` entry of that function with its arguments as a JSON object
//!   inside the declared schema (a string drawn from the enum) and `finish_reason` `tool_calls`.
//!   The random fixture weights never write a call block of their own, so the call is the server's
//!   forced program over the model's logits, parsed by the block scan.
//! - `tool_choice_none_reads_no_call` (c): the same request with `tool_choice` `"none"` answers
//!   no `tool_calls` and a `finish_reason` other than `tool_calls`. On the fixture's random
//!   weights the reply holds no call block either way, so this half carries the served route's
//!   outcome only; the scan's refusal to read a call at `none` is held by the host test
//!   `hw_inkling2_tool_choice_none_reads_no_call` (`gate-serve`).
//! - `json_reply_starts_in_the_answer_block` (c): a chat request with a `json_schema`
//!   `response_format` renders to the ids the template renders for the same messages with the
//!   answer block's opener (`<|message_model|><|content_text|>`, two special ids) appended: the
//!   prompt the engine is fed (`/apply-template` with `return_prompt_ids`, and the answer's
//!   `usage.prompt_tokens`) ends with the opener's ids and the template's own render is whole
//!   before them. The reply is a 200 whose `content` parses as the schema's document (one `city`
//!   drawn from the enum), with no `reasoning_content` and the finish `stop`. The document is
//!   written where a no-thinking answer is: with no block open the model's first id is the
//!   program's, and the document is a reply the model was not asked in. FAIL-first: a server that
//!   starts a document at the template's end (the opener left to the thinking request alone)
//!   renders the free prompt and the clause is red by name.
//! - `edit_resend_is_a_fresh_run`: a prompt answered with the prompt cache, then resent with all
//!   but its first quarter changed, answers the ids of the same request run from an empty cache
//!   and keeps nothing (`cache_n` 0). Its premise is checked first, under its own name: after the
//!   held request the context stands more than the verify window's rows (the 32 of the widest
//!   window the default builds; [`PASS_ROWS`] where the server's `draft rule` names no window)
//!   above the kept quarter, so the shared prefix lies below the conv rings' reach and the slot
//!   is reset. A `keep` that grants the shared prefix reaches the body's refused rollback, the
//!   request fails and the clause is red.
//! - `extension_keeps_the_held_sequence`: the prompt resent with its answer appended keeps the
//!   held positions (`cache_n` above 0): the shared prefix is the whole held sequence.
//! - `shared_prefix_restarts_at_its_mark`: a conversation's system-and-tools prefix (the oracle
//!   prompt `e`, 1,038 ids, past the windowed visits' 1,024 keys) followed by a user message's
//!   opening (`<|message_user|>`, the server's mark) and a long turn, answered with the prompt
//!   cache; two more long turns after the same prefix each keep exactly the mark (`cache_n` =
//!   the prefix's length, the conv rings' checkpoint restored) and answer the ids a request with
//!   no prompt cache gives the same prompt. Its premise first, under its own name: each turn
//!   leaves the written end past the conv ring's widest reach of the mark (a position would keep
//!   more, so only the point can keep the mark) and within the window rings' slack. The clause
//!   pins the wiring (marks, points, keep, cut), not the rings' content: the fixture's ids and
//!   logits do not move whether the rings are restored, zeroed or left, and the copy's round trip
//!   is `gate-gpu-lib`'s checkpoint tests.
//! - `mark_survives_a_long_answer`: after a turn answered at length (the written end more than
//!   the window rings' slack past the mark: the ring rows of the first keys the mark's pass reads
//!   now hold later positions), the first turn again keeps the mark (`cache_n` the prefix's
//!   length), its `cache reuse` record says `checkpoint` with `kept` the mark and none says
//!   `overrun`, and its ids are the fresh run's: the checkpoint holds the window rows of the keys
//!   the mark's pass reads, and the restore puts them back. The premise (the written end past the
//!   slack) first, under its own name. The ids pin the wiring, not the rows' content (the
//!   fixture's ids do not move whether the rings are restored or left): the copy's round trip
//!   is `gate-gpu-lib`'s `hw_a_window_point_restores_the_rows_a_later_write_took`.
//!
//! The server stopped, the file's own body on the card, opened as the seat opens it and fed as
//! the seat feeds it (the body's prompt rule, then a step an id):
//!
//! - `completion_ids` (a): `/completion` at temperature 0, [`N`] tokens, of each oracle prompt
//!   that is short and of the longest (set `e`, 1,038 ids, past the windowed visits' 1,024), and
//!   of the chat turn the server's own template renders, each from an empty cache, answers the
//!   ids the body gives directly for the same ids, and the load record names the body's layers
//!   and visits.
//! - `extension_is_the_held_run`: the resent answer of `extension_keeps_the_held_sequence` is
//!   the body's run of the held split: the prose prompt and its answer, the answer's last id by
//!   the body's prompt rule, [`N`] more.
//! - `rollback_is_refused_past_the_reach`: the body asked to take back one position from where it
//!   stands does, and one asked for more than the conv ring's reach (`PASS_ROWS`) returns an error
//!   naming `inkling2::Body::rollback` and the conv ring and stands where it did. The rollbacks'
//!   rows are `gate_inkling2_e2e`'s `rollback_is_a_fresh_run`.
//! - `draft_on_is_the_plain_ids`: a second server under `BLOOMERY_DRAFT=lookup`, and a third under
//!   `recall`, answer the plain server's ids to the gate's prompts (the four oracle and chat
//!   prompts, the prose one), each from an empty cache, and print the width chooser's `mtp width`
//!   record, and the recall word's plan names the recall draft in its `draft rule` record. These
//!   servers run the 8-row window (`BLOOMERY_RECALL_WIDE=off`): the plain-ids contract is the
//!   captured verify's, and the wide window, a different greedy path, is `gate_inkling2_recall`'s.
//!   The rule records name the window the draft opens: 32 rows for the recall word and for the unset
//!   word that resolves to recall, with `BLOOMERY_RECALL_WIDE` unset, and 24 or 8 rows where the
//!   lever says `24` or `off`. `BLOOMERY_DRAFT=dspark`
//!   with no draft folder named is refused by name before any plan (the variable, and
//!   `BLOOMERY_DSPARK_MODEL`), and the word unset with none plans the recall draft, its `draft rule`
//!   record naming `recall` and the missing folder; a server under it answers the plain ids and
//!   its `draft rule` record names `recall` too. In the real tier, where the environment names the
//!   official checkpoint folder (`BLOOMERY_INK2_OFFICIAL`, which states the draft): a server under
//!   `BLOOMERY_DRAFT=dspark` with that folder as `BLOOMERY_DSPARK_MODEL` answers the plain ids
//!   too, its `load draft=dspark` record printed; on the folder, the unset word plans the folder's
//!   draft and `off` the plain path (the `draft rule` record), and a plain server, a lookup server,
//!   a recall server and an unset one, which loads the folder's draft, answer the same ids. Each DSpark server's
//!   `mtp width` records count a verified window and one that took back every row past row 0, so
//!   a verify and its rollback ran; a lookup or recall server's are printed (the fixture's answers
//!   repeat no id, so its drafts verify nothing: not proven there, and the recall draft's proposals
//!   are proven on the qwen3 seat's `gate_qwen3_dspark`). A draft changes which rows a pass
//!   runs, never a token: every kept token is the target's argmax, and a commit's rollback lands
//!   inside the conv ring's reach or is refused by name. The gate refuses to start with
//!   `BLOOMERY_DSPARK_MODEL` set, which would turn the plan and serve clauses' servers drafted.
//! - `sampled_request_follows_the_window` (two servers, one prompt of the gate's, `temperature` 0.8,
//!   `cache_prompt` off): on the default whole-card load (the draft word and `BLOOMERY_RECALL_WIDE`
//!   unset, the `draft rule` record naming the recall draft on 32 rows) the request is a 200 with
//!   tokens whose `timings.draft_off` says `sampling`: the seat declares no sampled drafting on the
//!   wide window (`Seat::drafts_sampled`), whose widest verify keeps no row's logits, so the request
//!   takes plain steps. On the 8-row window (`BLOOMERY_RECALL_WIDE=off`, its rule naming 8 rows) the
//!   same request is a 200 with no `draft_off`: the captured verify keeps its rows' logits, and the
//!   request takes the draft's passes. The two arms hold the seat's declaration both ways.
//!
//! PIN(2026-11-23): `rollback_is_refused_by_name` is `rollback_is_refused_past_the_reach`: the
//! body takes positions back down to its written end less the reach, so the old refusal of every
//! rollback no longer holds.
//! PIN(2026-11-25): `draft_is_refused_until_wired` is `draft_on_is_the_plain_ids`: the seat serves
//! the lookup and the DSpark draft, so the refusal of every draft word no longer holds.
//! PIN(2026-11-30): `plan_only_names_its_default` reads the steps above the default as planned on
//! the 8-row window up to the 8-row plan's largest context, then refused, where it read the step
//! above as refused: the default is fitted under the 32-row plan, so the steps above it up to the
//! 8-row maximum now start on 8 rows (`recall_window_yields_to_the_context`).
//! PIN(2026-12-06): `overrun_mark_is_a_named_miss` is `mark_survives_a_long_answer`: a checkpoint
//! copies the windowed visits' last 1,023 keys beside the conv rings (`Body::checkpoint`), so a
//! turn that wrote the rings more than 513 positions past the mark no longer takes its restore
//! (`reason=overrun`, the whole conversation read again: 40.1 s for a 4,119-id prompt where its
//! 2,483 new ids take ~14 s [measured, 0.4.4 on the Small, RTX 5090, the lead's tool loop]); the
//! clause now asserts the miss's opposite, the restore.
//! PIN(2026-12-06): the two windows' plans' largest contexts are read from the plans' own
//! refusals (`a slot holds at most N here`, the answer to a `--ctx` at the trained context), where
//! they were the default `--plan`'s `ctx_max` under `BLOOMERY_RECALL_WIDE` `off` and unset. Since
//! e1babd764 (2026-12-05, round ctxfit) an unset `--ctx` that fits below the bar is rounded down
//! to a coarse cell (`placement::ctx_ask::coarse_step`: a power of two, an eighth of the context
//! at most), so a default is the cell under the largest context its plan holds, not that largest
//! context. On the fixture's 8 GiB card budget the 32-row plan holds at most 116,736 positions
//! and the 8-row plan 118,784 (the box's RTX 5090, 2026-12-06; the 32-row plan counts a visit's
//! conv ring at 35 rows against the reach's 3, 25 visits × 6,656 channels × 32 rows × 4 B =
//! 21,299,200 B [derived], and the two refusals' needs at the trained context differ by it), and
//! both fits round down to 114,688 (the cell of 8,192 [derived: the power of two under an eighth
//! of 116,736]): the two defaults named one context, no step lay between them, and the step above
//! it planned.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2_serve", gate::run())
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
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use app::Prompt;
    use bloomery_gpu::arch::inkling2::Body;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::{Gpu, GpuModel};
    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::ctx_ladder::{
        STEP, ctx_line, default_line_held, field, holds_most, largest_ask, largest_of, step_above,
    };
    use bloomery_gpu_gates::generate;
    use bloomery_gpu_gates::plan_hold;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        Answer, SeatGate, Served, agree, chat_is_those_ids, check, curl, greedy, ids_of, json_of,
        rendered, server_log, tokenized,
    };
    use bloomery_gpu_gates::tier::Tier;
    use bloomery_gpu_gates::{GateError, checks_failed, gpu_census, ref_model_path};
    use bloomery_record::Log;
    use gguf::Split;
    use model::arch::inkling2::place::Inputs;
    use model::placement::{CardTotals, PlanLevers};
    use runtime::stores::PASS_ROWS;
    use serde_json::{Value, json};

    use crate::serve_gate;

    const USAGE: &str = "usage: gate_inkling2_serve --dir <dir>";

    /// The tokens a completion asks for.
    const N: usize = 16;

    /// The low context of the slope clause's second server (`load_grows_as_the_plan_counts`): a
    /// context the plan holds on the 8-row window, far under the edge's.
    const LOW_CTX: u64 = 8192;

    /// Polls of a second that bound the wait for a server to listen.
    const LISTEN_POLLS: usize = 900;

    /// The cache rows of the session the ids are read from: past every prompt here and its answer.
    const SESSION_CTX: usize = 2048;

    /// The gate's prompts in the order the draft clause sends them: the oracle prompts `a`, `d`
    /// and `e`, the chat turn, the prose prompt.
    const PROMPT_LABELS: [&str; 5] = ["a", "d", "e", "turn", "prose"];

    /// The default is one slot.
    const DEFAULT_SLOTS: u64 = 1;

    /// The context of one slot in the shared slot clauses: past every prompt and answer they send.
    const SLOT_CTX: u64 = 4096;

    /// The lever naming the DSpark draft's folder.
    const DSPARK_MODEL: &str = "BLOOMERY_DSPARK_MODEL";

    /// The lever naming the recall draft's verify window.
    const RECALL_WIDE: &str = bloomery_levers::RECALL_WIDE;

    /// What the `draft rule` record's why says where the recall draft's default window is not the
    /// window the plan at the context asked can hold.
    const WINDOW_YIELDED: &str =
        "verify window 8 rows (the plan at this context does not hold the window's rings)";

    /// What it says where the recall draft opens the default's window, the lever unset.
    const WINDOW_DEFAULT: &str = "verify window 32 rows (BLOOMERY_RECALL_WIDE unset)";

    /// The recall draft on the captured verify's 8-row window (`BLOOMERY_RECALL_WIDE=off`), and
    /// on the window the default takes (unset): the levers of the plans and the servers that read
    /// each window, the draft's folder removed so the word resolves to recall alone.
    const NARROW: [(&str, Option<&str>); 3] = [
        (bloomery_levers::DRAFT, Some("recall")),
        (DSPARK_MODEL, None),
        (RECALL_WIDE, Some("off")),
    ];
    const WIDE: [(&str, Option<&str>); 3] = [
        (bloomery_levers::DRAFT, Some("recall")),
        (DSPARK_MODEL, None),
        (RECALL_WIDE, None),
    ];

    /// The recall draft on the widest window by name (`BLOOMERY_RECALL_WIDE=32`): a set window,
    /// whose plan's refusal the seat keeps where the default's yields. The levers of the `--plan`
    /// that reads the 32-row plan's largest context.
    const WIDE_SET: [(&str, Option<&str>); 3] = [
        (bloomery_levers::DRAFT, Some("recall")),
        (DSPARK_MODEL, None),
        (RECALL_WIDE, Some("32")),
    ];

    /// The environment variable naming the official checkpoint folder.
    const INK2_OFFICIAL: &str = "BLOOMERY_INK2_OFFICIAL";

    /// What the unset draft word serves on the official checkpoint folder, which holds its
    /// draft: the seat's serving default (`UNSET_SERVES_DSPARK` in its seat).
    const UNSET_FOLDER_DRAFTS: &str = "dspark";

    /// This gate's seat: the one server's model word and the kinds it prints.
    const SEAT: SeatGate = SeatGate {
        model: "inkling2",
        kinds: record::BLOOMERY_SERVE_INKLING2,
    };

    /// The model's body name in a load record.
    const ARCH: &str = "inkling2";

    /// The prompt the prefix clauses run.
    const PROSE: &str = "The lighthouse keeper counted the steps as he climbed: one hundred and \
                         twelve, the same as every night, until the hundred and thirteenth";

    /// The chat turn the file answers.
    const TURN: &str = "Name three primary colours.";

    /// The question the tool clauses ask.
    const TOOL_ASK: &str = "What is the weather in Seoul right now?";

    /// The one user turn the template clause renders, and its render by the reference tree's jinja
    /// engine (`crates/serve/tests/fixtures/inkling2-renders.json`, the Mini's template, case "a
    /// user turn").
    const HELLO: &str = "Hello";
    const HELLO_RENDER: &str = "<|message_system|><|content_text|>Thinking effort level: \
                                0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>";

    /// The text the model's answer block opens with, which the template does not write: the two
    /// special tokens `<|message_model|>` and `<|content_text|>`.
    const ANSWER_OPEN: &str = "<|message_model|><|content_text|>";

    /// The oracle prompts: the text of each and the reference tokenizer's ids of it, one decimal id
    /// a line (`tools/ref/data/inkling2`).
    const ORACLE: [(&str, &str, &str); 5] = [
        (
            "a",
            include_str!("../../../../tools/ref/data/inkling2/a.txt"),
            include_str!("../../../../tools/ref/data/inkling2/a.ids"),
        ),
        (
            "b",
            include_str!("../../../../tools/ref/data/inkling2/b.txt"),
            include_str!("../../../../tools/ref/data/inkling2/b.ids"),
        ),
        (
            "c",
            include_str!("../../../../tools/ref/data/inkling2/c.txt"),
            include_str!("../../../../tools/ref/data/inkling2/c.ids"),
        ),
        (
            "d",
            include_str!("../../../../tools/ref/data/inkling2/d.txt"),
            include_str!("../../../../tools/ref/data/inkling2/d.ids"),
        ),
        (
            "e",
            include_str!("../../../../tools/ref/data/inkling2/e.txt"),
            include_str!("../../../../tools/ref/data/inkling2/e.ids"),
        ),
    ];

    /// The ids of an oracle file, one decimal id a line.
    fn oracle_ids(text: &str) -> Result<Vec<u32>, GateError> {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| {
                l.parse::<u32>()
                    .map_err(|e| format!("oracle id {l:?}: {e}").into())
            })
            .collect()
    }

    /// The oracle prompt `label`'s ids.
    fn oracle(label: &str) -> Result<Vec<u32>, GateError> {
        let (_, _, ids) = ORACLE
            .iter()
            .find(|(l, _, _)| *l == label)
            .ok_or_else(|| format!("no oracle prompt {label:?}"))?;
        oracle_ids(ids)
    }

    /// What the server answered that the session clauses compare with.
    struct Answers {
        /// The prompts and what the server answered of each, from an empty cache.
        runs: Vec<Answer>,
        /// The extension's resent answer.
        resent: Option<Answer>,
        /// The prose prompt (the extension's first request) and its answer.
        prose: Answer,
        /// The server's `load` record: layers, visits.
        load: (u64, u64),
    }

    /// The tool the clauses list: a function with one string drawn from an enum, so the forced
    /// call's program ends in a bounded number of ids whatever the model's logits are.
    fn tools() -> Value {
        json!([{ "type": "function", "function": {
            "name": "get_weather",
            "description": "The current weather of a city.",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string", "enum": ["Seoul", "Busan"] } },
                "required": ["city"],
            },
        } }])
    }

    /// A chat request of [`TOOL_ASK`] that lists [`tools`] and asks `choice`, at temperature 0.
    fn tool_request(choice: Value) -> Value {
        json!({
            "messages": [{ "role": "user", "content": TOOL_ASK }],
            "tools": tools(),
            "tool_choice": choice,
            "temperature": 0,
            "max_tokens": 96,
            "stream": false,
        })
    }

    /// A chat request of [`TOOL_ASK`] whose reply is a JSON document of one `city` drawn from an
    /// enum, at temperature 0: the document ends in a bounded number of ids whatever the model's
    /// logits are.
    fn json_request() -> Value {
        json!({
            "messages": [{ "role": "user", "content": TOOL_ASK }],
            "response_format": { "type": "json_schema", "json_schema": {
                "name": "weather",
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string", "enum": ["Seoul", "Busan"] } },
                    "required": ["city"],
                    "additionalProperties": false,
                },
            } },
            "temperature": 0,
            "max_tokens": 96,
            "stream": false,
        })
    }

    /// The file's trained context.
    fn trained_ctx(file: &Path) -> Result<u64, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let n = generate::trained_ctx(&split)
            .ok_or_else(|| format!("{}: no context_length", file.display()))?;
        Ok(u64::try_from(n)?)
    }

    /// `plan_only_names_its_default` (the module header): the file's trained context `limit`, and
    /// the two windows' plans' largest contexts ([`window_maxima`]).
    fn plan_only_names_its_default(
        dir: &Path,
        file: &Path,
        limit: u64,
        maxima: Option<(u64, u64)>,
    ) -> Result<(Option<u64>, bool), GateError> {
        let mut ok = true;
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
        let no_load = log.first(&record::LOAD_INKLING2)?.is_none()
            && log.first(&record::LISTENING_INKLING2)?.is_none();
        let exits = status.success();
        println!(
            "plan only: exit 0 {exits}; place unset, plan, parallel in order {in_order}; no load \
             or listening record {no_load}"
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
            // The default's own context stands on the default's window: the draft rule of the
            // default's plan and of the plan asked there names the 32 rows and no yield.
            let c_arg = c.to_string();
            let (st, at_log, _) = SEAT.plan(dir, "plan-at-default", file, &["--ctx", &c_arg])?;
            let stands = st.success()
                && match at_log.first(&record::PLAN)? {
                    Some(p) => p.u64("ctx_max")? == c,
                    None => false,
                };
            let on_default = |rule: &Option<(String, String)>| {
                rule.as_ref().is_some_and(|(_, why)| {
                    why.contains(WINDOW_DEFAULT) && !why.contains(WINDOW_YIELDED)
                })
            };
            let (rule, asked) = (rule_of(&log)?, rule_of(&at_log)?);
            let window = on_default(&rule) && on_default(&asked);
            println!(
                "plan only: --ctx {c} stands {stands}; the draft rule of the default's plan \
                 {rule:?} and of the plan asked there {asked:?} name the default's window and no \
                 yield {window}"
            );
            check(&mut ok, "plan_only_names_its_default window", window);
            // Above the default: every step up to the 32-row plan's largest context plans on the 32
            // rows, every step above that up to the 8-row plan's largest on the 8 rows, and the
            // step past that is refused.
            let (some, yielded, refused) = match step_above(limit, c) {
                None => {
                    println!("plan only: the default {c} is the target, none above it");
                    (true, true, true)
                }
                Some(_) => {
                    println!(
                        "plan only: above the default {c}: the 32-row plan holds at most {:?} \
                         positions, the 8-row plan {:?}",
                        maxima.map(|m| m.0),
                        maxima.map(|m| m.1)
                    );
                    match maxima {
                        Some((m32, m8)) => steps_above_the_default(dir, (c, m32, m8), file)?,
                        None => {
                            println!(
                                "plan only: a window's plan holds the trained context, or its refusal \
                                 names no largest context: nothing for the yield to hold"
                            );
                            (false, false, false)
                        }
                    }
                }
            };
            check(
                &mut ok,
                "plan_only_names_its_default steps",
                some && yielded,
            );
            check(&mut ok, "plan_only_names_its_default refused", refused);
            default_ok = line_ok && held && stands;
        }
        check(
            &mut ok,
            "plan_only_names_its_default",
            exits && in_order && no_load && default_ok,
        );
        Ok((ctx_line(&text).and_then(|l| field(l, "ctx")), ok))
    }

    /// The steps of [`STEP`] from the one above the default `c` to the 8-row plan's largest
    /// context `m8`, each planned as the server's default: whether there is one, whether each
    /// plans at that context on the window its context's plan holds — the default's 32 rows up to
    /// the 32-row plan's largest `m32`, its `draft rule` naming no yield, the 8 rows above it, the
    /// `draft rule` naming the yield and no 32 — and whether the step above them is refused, its
    /// text naming the context (the slots' ask) and `m8`. Part of `plan_only_names_its_default`.
    fn steps_above_the_default(
        dir: &Path,
        (c, m32, m8): (u64, u64, u64),
        file: &Path,
    ) -> Result<(bool, bool, bool), GateError> {
        let step = STEP;
        let first = c + step;
        let mut yielded = true;
        let mut yields = 0;
        let mut at = first;
        while at <= m8 {
            let got = plan_at_ctx(dir, (&format!("plan-step-{at}"), file), at, &[])?;
            // The window the plan at this context holds: the 32 rows where the 32-row plan holds
            // (no yield), the 8 rows above its largest (the yield).
            let narrow = at > m32;
            let names = got.rule.as_ref().is_some_and(|(_, why)| {
                if narrow {
                    why.contains(WINDOW_YIELDED) && !why.contains("32 rows")
                } else {
                    why.contains(WINDOW_DEFAULT) && !why.contains(WINDOW_YIELDED)
                }
            });
            let holds = got.exits && got.planned == Some(at) && names;
            println!(
                "plan only: --ctx {at} plans (exit 0) {} at that context {} on the {} {}, the \
                 draft rule naming it {names}; the draft rule {:?}",
                got.exits,
                got.planned == Some(at),
                if narrow { "8 rows" } else { "32 rows" },
                if narrow { "(the yield)" } else { "(no yield)" },
                got.rule
            );
            yielded &= holds;
            yields += usize::from(narrow);
            at += step;
        }
        let some = yields > 0;
        if !some {
            println!(
                "plan only: no step above the default {c} and up to the 8-row plan's largest {m8} \
                 plans on the 8 rows (the 32-row plan's largest {m32}): the yield would not be \
                 exercised"
            );
        }
        let above = m8 + step;
        let got = plan_at_ctx(dir, ("plan-past-8", file), above, &[])?;
        let ask =
            format!("--ctx {above} over {DEFAULT_SLOTS} slot(s) asks {above} positions a slot");
        // The refusal's own largest (`ctx_ladder::holds_most`) is the 8-row maximum.
        let most = holds_most(&got.text);
        let refused =
            !got.exits && got.planned.is_none() && got.text.contains(&ask) && most == Some(m8);
        println!(
            "plan only: --ctx {above}, the step above the 8-row maximum, exits non-zero {} with \
             no plan record {} and names {ask:?} and the largest {most:?}: {refused}",
            !got.exits,
            got.planned.is_none()
        );
        Ok((some, yielded, refused))
    }

    /// The shared slot clauses (`shared/serve_gate.rs`, the module header) at [`SLOT_CTX`]
    /// positions a slot: a switch carries each visit's K/V planes and conv ring.
    fn second_slot_is_served(dir: &Path, file: &Path) -> Result<bool, GateError> {
        serve_gate::second_slot_is_served(
            &serve_gate::SecondSlot {
                gate: "gate_inkling2_serve",
                model: SEAT.model,
                kinds: SEAT.kinds,
                load: &record::LOAD_INKLING2,
                listening: &record::LISTENING_INKLING2,
                file,
                ctx: SLOT_CTX,
                pass: Pass::Turns,
            },
            dir,
        )
    }

    /// `kv_giveback_reset_is_refused_off_a_floor` (the module header).
    fn kv_giveback_reset_is_refused_off_a_floor(
        dir: &Path,
        file: &Path,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let (status, log, text) =
            SEAT.plan(dir, "refuse-giveback", file, &["--kv-giveback", "reset"])?;
        let ask = "--kv-giveback reset: the inkling2 seat gives card experts back only";
        let named = text.contains(ask) && text.contains("whole on the card");
        let no_plan = log.first(&record::PLAN)?.is_none();
        println!(
            "refuse-giveback: exit non-zero {}; names the flag and the load's shape {named}; no plan \
             record {no_plan}",
            !status.success()
        );
        if !named {
            println!("refuse-giveback stderr:\n{text}");
        }
        check(
            &mut ok,
            "kv_giveback_reset_is_refused_off_a_floor",
            !status.success() && named && no_plan,
        );
        Ok(ok)
    }

    /// `n` greedy ids after `first`, each answer fed back one step at a time.
    fn continue_from(m: &mut GpuModel<Body>, first: u32, n: usize) -> Result<Vec<u32>, GateError> {
        let mut answer = vec![first];
        while answer.len() < n {
            let last = *answer.last().ok_or("an empty answer")?;
            answer.push(m.step(&[last])?);
        }
        Ok(answer)
    }

    /// The ids `m` gives for the prompt `ids` from an empty cache: the body's prompt rule
    /// ([`Prompt::prompt`]) as the seat feeds it, then [`N`] greedy ids, each answer fed back.
    fn seat_answer(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<Vec<u32>, GateError> {
        m.reset()?;
        let first = <Body as Prompt>::prompt(m, ids)?;
        continue_from(m, first, N)
    }

    /// The body as the seat opens it: the whole model on the card at [`SESSION_CTX`] positions, in
    /// graph mode with its step captured.
    fn open_body(file: &Path) -> Result<GpuModel<Body>, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut m = GpuModel::<Body>::open(Gpu::new()?, split, SESSION_CTX)?;
        m.set_mode(StepMode::Graph);
        m.capture_step()?;
        Ok(m)
    }

    /// The prompt `ids` with all but the first quarter's ids moved by one: the same length and the
    /// same first quarter, so the prefix a resend shares lies below the held sequence's end by
    /// more than the widest conv ring's reach.
    fn edited(prose: &[u32]) -> Vec<u32> {
        let kept = prose.len() / 4;
        let mut ids = prose[..kept].to_vec();
        ids.extend(prose[kept..].iter().map(|&id| id + 1));
        ids
    }

    /// `tokenize_is_the_oracles` (the module header).
    fn tokenize_is_the_oracles(url: &dyn Fn(&str) -> String) -> Result<bool, GateError> {
        let mut all = true;
        for (label, text, ids) in ORACLE {
            let want = oracle_ids(ids)?;
            let got = tokenized(url, text)?;
            let same = got == want;
            println!(
                "tokenize {label}: {} ids, the reference's {} {same}",
                got.len(),
                want.len()
            );
            all &= same;
        }
        Ok(all)
    }

    /// `chat_renders_through_the_template` (the module header).
    fn chat_renders_through_the_template(url: &dyn Fn(&str) -> String) -> Result<bool, GateError> {
        let (st, body) = curl(
            &url("/apply-template"),
            Some(&json!({ "messages": [{ "role": "user", "content": HELLO }] })),
            false,
        )?;
        let prompt = json_of("/apply-template", st, &body)?["prompt"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        let same = prompt == HELLO_RENDER;
        println!("apply-template: {prompt:?} is the reference's render {same}");
        Ok(same)
    }

    /// The `tool_calls` of a chat answer's first choice and its finish reason.
    fn calls_of(v: &Value) -> (Vec<Value>, String) {
        let choice = &v["choices"][0];
        (
            choice["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
            choice["finish_reason"].as_str().unwrap_or("").to_owned(),
        )
    }

    /// `give_back_is_read_off_the_seat` (the module header): the running total in the listing and a
    /// clear's own, both 0 on a seat that attaches the give-back with the flag off.
    fn give_back_is_read_off_the_seat(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let (st, text) = curl(&url("/cache"), None, false)?;
        std::fs::write(dir.join("cache-gave-back.json"), &text)?;
        let listing = json_of("/cache", st, &text)?;
        let body = json!({ "kind": "slot", "slot": 0 });
        let (st, text) = curl(&url("/cache/clear"), Some(&body), false)?;
        std::fs::write(dir.join("clear-gave-back.json"), &text)?;
        let cleared = json_of("/cache/clear", st, &text)?;
        println!(
            "gave_back: GET /cache {}; POST /cache/clear {}",
            listing["gave_back"], cleared["gave_back"]
        );
        Ok(listing["gave_back"] == json!(0) && cleared["gave_back"] == json!(0))
    }

    /// `tool_call_parses_into_tool_calls` (the module header).
    fn tool_call_parses_into_tool_calls(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let body =
            tool_request(json!({ "type": "function", "function": { "name": "get_weather" } }));
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join("tool-forced.json"), &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let (calls, finish) = calls_of(&v);
        let one = calls.len() == 1;
        let function = calls.first().map(|c| &c["function"]);
        let named = function.is_some_and(|f| f["name"] == "get_weather");
        let args: Option<Value> = function
            .and_then(|f| f["arguments"].as_str())
            .and_then(|a| serde_json::from_str(a).ok());
        let in_schema = args.as_ref().is_some_and(|a| {
            a.as_object().is_some_and(|o| o.len() == 1)
                && matches!(a["city"].as_str(), Some("Seoul" | "Busan"))
        });
        println!(
            "forced call: {} call(s); function {:?}; arguments {args:?}; finish {finish:?}; \
             named {named}, in schema {in_schema}",
            calls.len(),
            function.map(|f| &f["name"]),
        );
        Ok(one && named && in_schema && finish == "tool_calls")
    }

    /// `tool_choice_none_reads_no_call` (the module header).
    fn tool_choice_none_reads_no_call(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let (st, text) = curl(
            &url("/v1/chat/completions"),
            Some(&tool_request(json!("none"))),
            false,
        )?;
        std::fs::write(dir.join("tool-none.json"), &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let (calls, finish) = calls_of(&v);
        println!(
            "tool_choice none: {} call(s); finish {finish:?}",
            calls.len()
        );
        Ok(calls.is_empty() && finish != "tool_calls")
    }

    /// `json_reply_starts_in_the_answer_block` (the module header).
    fn json_reply_starts_in_the_answer_block(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let opener = tokenized(url, ANSWER_OPEN)?;
        let free = rendered(url, json!([{ "role": "user", "content": TOOL_ASK }]))?;
        let mut ask = json_request();
        ask["return_prompt_ids"] = json!(true);
        let (st, text) = curl(&url("/apply-template"), Some(&ask), false)?;
        std::fs::write(dir.join("json-apply-template.json"), &text)?;
        let applied = json_of("/apply-template", st, &text)?;
        let ids = ids_of(&applied["prompt_ids"])?;
        let ends = ids.ends_with(&opener);
        let whole = ids.len() == free.len() + opener.len() && ids.starts_with(&free);
        println!(
            "json prompt: {} ids, the opener's {} ids at the end {ends}; the template's own {} ids \
             before them {whole}",
            ids.len(),
            opener.len(),
            free.len()
        );
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&json_request()), false)?;
        std::fs::write(dir.join("json-reply.json"), &text)?;
        let v = json_of("/v1/chat/completions", st, &text)?;
        let choice = &v["choices"][0];
        let content = choice["message"]["content"].as_str().unwrap_or("");
        let document: Option<Value> = serde_json::from_str(content).ok();
        let in_schema = document.as_ref().is_some_and(|d| {
            d.as_object().is_some_and(|o| o.len() == 1)
                && matches!(d["city"].as_str(), Some("Seoul" | "Busan"))
        });
        let reasoning = choice["message"]["reasoning_content"]
            .as_str()
            .unwrap_or_default();
        let fed = v["usage"]["prompt_tokens"].as_u64() == Some(ids.len() as u64);
        let finish = choice["finish_reason"].as_str().unwrap_or("");
        println!(
            "json reply: content {content:?} is the schema's document {in_schema}; reasoning {:?}; \
             finish {finish:?}; the engine was fed the {} ids rendered {fed}",
            reasoning,
            ids.len()
        );
        Ok(ends && whole && in_schema && reasoning.is_empty() && finish == "stop" && fed)
    }

    /// The most the server's conv rings take back, in positions: the rows of the verify window
    /// its `draft rule` record names (`verify window <rows> rows`), the captured verify's
    /// ([`PASS_ROWS`]) where the server plans no draft or its rule names no window.
    fn reach_of(log: &Log) -> Result<u64, GateError> {
        let Some(why) = log
            .first(&record::DRAFT_RULE)?
            .map(|r| r.text("why").map(str::to_owned))
            .transpose()?
        else {
            return Ok(u64::try_from(PASS_ROWS)?);
        };
        match why.split_once("verify window ") {
            None => Ok(u64::try_from(PASS_ROWS)?),
            Some((_, after)) => after
                .split_once(" rows")
                .and_then(|(rows, _)| rows.parse::<u64>().ok())
                .ok_or_else(|| {
                    format!("the draft rule's why {why:?} names no window's rows").into()
                }),
        }
    }

    /// `edit_resend_is_a_fresh_run` (the module header): the slot holds the prose prompt and its
    /// answer, and the same prompt with all but its first quarter changed is sent. The clause's
    /// premise first: after the held request the context stands more than `reach` above the kept
    /// quarter, so the shared prefix lies below the conv rings' reach; then the fresh run.
    fn edit_resend(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        prose: &[u32],
        reach: u64,
    ) -> Result<(bool, bool), GateError> {
        let (_, held) = greedy(url, prose.to_vec(), N, dir, "prose-held", true)?;
        let end = held["timings"]["n_past"]
            .as_u64()
            .ok_or("/completion: missing or invalid timings.n_past")?;
        let quarter = u64::try_from(prose.len() / 4)?;
        let above = end.saturating_sub(quarter);
        let premise = above > reach;
        println!(
            "edit resend: after the held request the context stands at {end}, {above} above the \
             kept quarter's end {quarter} (the rings take back at most {reach}): {premise}"
        );
        let changed = edited(prose);
        let (fresh, _) = greedy(url, changed.clone(), N, dir, "edit-fresh", false)?;
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "prose-held-again", true)?;
        let (resent, _) = greedy(url, changed, N, dir, "edit-resent", true)?;
        println!(
            "edit resend: ids equal the fresh run's {}; cache_n {} is 0",
            resent.tokens == fresh.tokens,
            resent.cache_n
        );
        Ok((
            premise,
            resent.tokens == fresh.tokens && resent.cache_n == 0,
        ))
    }

    /// `extension_keeps_the_held_sequence` (the module header): the slot holds the prose prompt
    /// and its answer, and the prompt with that answer appended is sent. Its answer, kept for
    /// `extension_is_the_held_run`.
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

    /// The user message's opening of the Inkling template, the marker the server cuts a prompt
    /// call at.
    const USER_START: &str = "<|message_user|>";

    /// The keys a windowed visit's attention reads, the file's `sliding_window_size`.
    const WINDOW: u64 = 1024;

    /// The tokens of the long answer that moves the written end past the window rings' slack.
    const LONG: usize = 700;

    /// The widest verify window a load takes (the `window-max-32` clause): the most positions the
    /// conv ring takes back by position, so a mark further below the written end is kept only by
    /// its checkpoint.
    const CONV_REACH_MAX: u64 = 32;

    /// The ids of a conversation: the shared prefix, the user message's opening and `turn`.
    fn conversation(prefix: &[u32], user: u32, turn: &[u32]) -> Vec<u32> {
        let mut ids = prefix.to_vec();
        ids.push(user);
        ids.extend_from_slice(turn);
        ids
    }

    /// What a mark clause's requests gave: the premises, then the verdicts.
    struct MarkRuns {
        /// The written end after the first answer stood past the conv ring's widest reach and
        /// within the window rings' slack of the mark, and the mark lies past the window.
        within_slack: bool,
        /// The two later turns each kept the mark and answered the fresh run's ids.
        restarts: bool,
        /// The long answer moved the written end past the window rings' slack.
        past_slack: bool,
        /// The first turn again kept the mark, named `checkpoint`, with no record saying
        /// `overrun`, and answered the fresh run's ids.
        survives: bool,
    }

    /// `shared_prefix_restarts_at_its_mark` and `mark_survives_a_long_answer` (the module
    /// header) on the server at `err_log`, whose load holds `ctx` positions.
    fn mark_restart(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        err_log: &Path,
        ctx: u64,
    ) -> Result<MarkRuns, GateError> {
        let user = tokenized(url, USER_START)?;
        let [user] = user[..] else {
            return Err(format!("{USER_START:?} tokenizes to {user:?}, not one id").into());
        };
        let prefix = oracle("e")?;
        let mark = u64::try_from(prefix.len())?;
        let mut turns = Vec::new();
        for text in [
            " Name three primary colours, then say which one of them is the warmest, and explain \
             in one short sentence why a painter who wants a calm picture would use it sparingly \
             beside the other two, and finally name one colour that two of them make together.",
            " List four prime numbers, then say which of them is the largest, and explain in \
             one short sentence why none of them can be split into two smaller whole factors.",
            " Spell a short word, then say how many letters it has, and explain in one short \
             sentence why a reader who sees only its first two letters could still guess the rest.",
        ] {
            turns.push(conversation(&prefix, user, &tokenized(url, text)?));
        }
        let [a, b, c] = &turns[..] else {
            return Err("three turns".into());
        };
        let n_past = |reply: &Value| -> Result<u64, GateError> {
            Ok(reply["timings"]["n_past"]
                .as_u64()
                .ok_or("/completion: missing or invalid timings.n_past")?)
        };
        let (_, first) = greedy(url, a.clone(), N, dir, "mark-a", true)?;
        let (kept_b, reply_b) = greedy(url, b.clone(), N, dir, "mark-b", true)?;
        let (kept_c, reply_c) = greedy(url, c.clone(), N, dir, "mark-c", true)?;
        let rows = runtime::stores::ring_rows(WINDOW, ctx);
        let slack = runtime::stores::ring_cut_reach(rows, WINDOW);
        let tail_a = n_past(&first)?.saturating_sub(mark);
        let tail_b = n_past(&reply_b)?.saturating_sub(mark);
        let tail_c = n_past(&reply_c)?.saturating_sub(mark);
        let within_slack = mark > WINDOW
            && rows < ctx
            && [tail_a, tail_b, tail_c]
                .iter()
                .all(|t| (CONV_REACH_MAX + 1..=slack).contains(t));
        println!(
            "mark: the prefix holds {mark} ids, the three turns end {tail_a}, {tail_b} and {tail_c} past \
             the mark: each more than the conv ring's {CONV_REACH_MAX} and within the {slack} the window \
             rings of {rows} rows over {WINDOW} keys take: {within_slack}"
        );
        let (fresh_b, _) = greedy(url, b.clone(), N, dir, "mark-b-fresh", false)?;
        let (fresh_c, _) = greedy(url, c.clone(), N, dir, "mark-c-fresh", false)?;
        let restarts = kept_b.cache_n == mark
            && kept_c.cache_n == mark
            && kept_b.tokens == fresh_b.tokens
            && kept_c.tokens == fresh_c.tokens;
        println!(
            "mark: the second turn kept {} and the third {} of the mark {mark}; their ids equal the \
             fresh runs' {} and {}: {restarts}",
            kept_b.cache_n,
            kept_c.cache_n,
            kept_b.tokens == fresh_b.tokens,
            kept_c.tokens == fresh_c.tokens
        );
        // The long answer, then the second turn again: the written end is past the mark's slack.
        let (_, long) = greedy(url, a.clone(), LONG, dir, "mark-long", true)?;
        let end = long["timings"]["n_past"]
            .as_u64()
            .ok_or("/completion: missing or invalid timings.n_past")?;
        let past_slack = end.saturating_sub(mark) > slack;
        println!(
            "mark: the long answer ends at {end} ({} past the mark, the slack {slack}): {past_slack}",
            end.saturating_sub(mark)
        );
        let (again, _) = greedy(url, b.clone(), N, dir, "mark-after-long", true)?;
        let records = server_log(err_log, record::BLOOMERY_SERVE_INKLING2)?;
        let reuse = records.all(&record::CACHE_REUSE)?;
        let word = |r: &bloomery_record::Fields| r.text("reason").ok().map(str::to_owned);
        let overrun = reuse
            .iter()
            .filter_map(word)
            .filter(|why| why.starts_with("overrun"))
            .count();
        // The request's own record is the server's last: nothing was asked after it.
        let last = reuse.last();
        let named = last
            .and_then(word)
            .filter(|why| why.starts_with("checkpoint"));
        let kept = last.and_then(|r| r.u64("kept").ok());
        // How far past the point the window rings were written: the written end less the mark,
        // which the long answer put past the slack (`past_slack`) and the server's own count of
        // the answer's end ([`MarkRuns`]) bounds from above.
        let past = last.and_then(|r| r.opt_u64("past").ok().flatten());
        let past_said = past.is_some_and(|p| p > slack && p <= end.saturating_sub(mark) + 1);
        let survives = again.cache_n == mark
            && again.tokens == fresh_b.tokens
            && named.is_some()
            && kept == Some(mark)
            && past_said
            && overrun == 0;
        println!(
            "mark: the second turn after the long answer kept {} of the mark {mark}, its ids equal the \
             fresh run's {}, its cache reuse record says {:?} with kept {kept:?} and past {past:?} (the \
             answer ended {} past the mark, the slack {slack}: {past_said}), {overrun} record(s) say \
             overrun: {survives}",
            again.cache_n,
            again.tokens == fresh_b.tokens,
            named.as_deref().map(|w| w.split(':').next().unwrap_or(w)),
            end.saturating_sub(mark),
        );
        Ok(MarkRuns {
            within_slack,
            restarts,
            past_slack,
            survives,
        })
    }

    /// The clauses on one server: `load_and_listen` through the prefix clauses; `None` when the
    /// server never listened.
    fn served(
        dir: &Path,
        file: &Path,
        default_ctx: Option<u64>,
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
        let records = server_log(&err_log, record::BLOOMERY_SERVE_INKLING2)?;
        let load = records.one(&record::LOAD_INKLING2)?;
        let listen = records.one(&record::LISTENING_INKLING2)?;
        let named = ctx_line(&text).and_then(|l| field(l, "ctx"));
        let same_ctx = default_ctx.is_none_or(|c| named == Some(c));
        let loaded = load.word("arch")? == ARCH
            && load.u64("slots")? == 1
            && load.u64("graph_nodes")? > 0
            && listen.u64("slots")? == 1;
        let ctx_is_plans =
            named.is_some() && named == Some(load.u64("ctx")?) && named == Some(listen.u64("ctx")?);
        let in_order = load.at() < listen.at();
        println!(
            "serve at {addr}: ctx line {:?} (the plan run's {same_ctx}); load {:?}; listening \
             {:?}; load names arch={ARCH}, one slot and a captured graph {loaded}; ctx is the \
             line's {ctx_is_plans}; load before listening {in_order}",
            ctx_line(&text),
            load.line(),
            listen.line(),
        );
        check(
            &mut ok,
            "load_and_listen",
            same_ctx && loaded && ctx_is_plans && in_order,
        );
        let counts = (load.u64("layers")?, load.u64("visits")?);
        // The engine thread's pin under the lever's default: the record names the ask and the
        // outcome ([`engine_thread_floats_under_pin_main_off`] reads the lever's other arm).
        let (ask, took) = (
            load.word("pin_main").map(str::to_owned),
            load.bool("pinned"),
        );
        let pinned = ask.as_deref() == Ok("on") && took == Ok(true);
        println!(
            "serve at {addr}: the load record says pin_main={ask:?} pinned={took:?}: the engine \
             thread is pinned under the lever's default {pinned}"
        );
        check(&mut ok, "engine_thread_is_pinned", pinned);
        let reach = reach_of(&records)?;
        println!(
            "serve at {addr}: the conv rings take back at most {reach} positions (the load's draft rule)"
        );
        let url = |p: &str| format!("http://{addr}{p}");
        // A clause whose requests fail is that clause's FAIL, printed; the gate goes on.
        let mut run = |name: &str, r: Result<bool, GateError>| {
            let pass = r.unwrap_or_else(|e| {
                println!("{name}: {e}");
                false
            });
            check(&mut ok, name, pass);
        };
        run(
            "give_back_is_read_off_the_seat",
            give_back_is_read_off_the_seat(&url, &d),
        );
        run("tokenize_is_the_oracles", tokenize_is_the_oracles(&url));
        run(
            "chat_renders_through_the_template",
            chat_renders_through_the_template(&url),
        );
        let prose = tokenized(&url, PROSE)?;
        let messages = json!([{ "role": "user", "content": TURN }]);
        let turn = rendered(&url, messages.clone())?;
        // The prompts the clauses that compare with the body read, each from an empty cache.
        let mut runs = Vec::new();
        for (name, ids) in [
            ("a", oracle("a")?),
            ("d", oracle("d")?),
            ("e", oracle("e")?),
            ("turn", turn.clone()),
        ] {
            runs.push(greedy(&url, ids, N, &d, name, false)?.0);
        }
        let (prose_answer, _) = greedy(&url, prose.clone(), N, &d, "prose", false)?;
        let (turn_answer, turn_body) = greedy(&url, turn, N, &d, "turn-chat", false)?;
        run(
            "chat_is_200",
            chat_is_those_ids(&url, &d, messages, N, (&turn_answer, &turn_body)),
        );
        run(
            "tool_call_parses_into_tool_calls",
            tool_call_parses_into_tool_calls(&url, &d),
        );
        run(
            "tool_choice_none_reads_no_call",
            tool_choice_none_reads_no_call(&url, &d),
        );
        run(
            "json_reply_starts_in_the_answer_block",
            json_reply_starts_in_the_answer_block(&url, &d),
        );
        // The edit clause's premise under its own name, then the clause: a prompt too short for the
        // premise fails with that name, not with the clause's own message.
        let (premise, fresh) = edit_resend(&url, &d, &prose, reach).unwrap_or_else(|e| {
            println!("edit_resend_is_a_fresh_run: {e}");
            (false, false)
        });
        check(&mut ok, "edit_resend_is_a_fresh_run premise", premise);
        check(&mut ok, "edit_resend_is_a_fresh_run", fresh);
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
        let marks = mark_restart(&url, &d, &err_log, load.u64("ctx")?).unwrap_or_else(|e| {
            println!("shared_prefix_restarts_at_its_mark: {e}");
            MarkRuns {
                within_slack: false,
                restarts: false,
                past_slack: false,
                survives: false,
            }
        });
        check(
            &mut ok,
            "shared_prefix_restarts_at_its_mark premise",
            marks.within_slack,
        );
        check(
            &mut ok,
            "shared_prefix_restarts_at_its_mark",
            marks.restarts,
        );
        check(
            &mut ok,
            "mark_survives_a_long_answer premise",
            marks.past_slack,
        );
        check(&mut ok, "mark_survives_a_long_answer", marks.survives);
        println!("server stopped: {}", s.stop()?);
        runs.push(turn_answer);
        Ok((
            Some(Answers {
                runs,
                resent,
                prose: prose_answer,
                load: counts,
            }),
            ok,
        ))
    }

    /// `completion_ids` and `extension_is_the_held_run` (the module header): the server stopped
    /// and the body on the card.
    fn body_clauses(m: &mut GpuModel<Body>, a: &Answers) -> Result<bool, GateError> {
        let mut ok = true;
        let mut same = true;
        for (name, run) in ["a", "d", "e", "turn"].iter().zip(&a.runs) {
            let ids = seat_answer(m, &run.prompt)?;
            let agrees = agree(&run.tokens, &run.stop, &ids);
            println!(
                "completion ids {name}: the server's {} tokens are the body's {agrees}",
                run.tokens.len()
            );
            same &= agrees;
        }
        let counts = (
            m.layers().len() as u64,
            m.body("inkling2")?.visit_table().len() as u64,
        );
        let named = counts == a.load;
        println!(
            "completion ids: the load record's layers and visits {:?} are the body's {counts:?} \
             {named}",
            a.load
        );
        check(&mut ok, "completion_ids", same && named);
        // The extension's held split: the prose prompt and its answer, the answer's last id fed
        // as the seat feeds a resent prompt's new ids (the body's prompt rule), then N more.
        let held = seat_answer(m, &a.prose.prompt)?;
        let last = *held.last().ok_or("an empty held answer")?;
        let first = <Body as Prompt>::prompt(m, &[last])?;
        let extended = continue_from(m, first, N)?;
        let held_run = a
            .resent
            .as_ref()
            .is_some_and(|r| agree(&r.tokens, &r.stop, &extended));
        println!(
            "extension: the resent answer is the body's run of the held split (the prose prompt \
             and its answer, the answer's last id, {N} more) {held_run}"
        );
        check(&mut ok, "extension_is_the_held_run", held_run);
        Ok(ok)
    }

    /// `rollback_is_refused_past_the_reach` (the module header): the body on a model that has run
    /// a prompt.
    fn rollback_is_refused_past_the_reach(m: &mut GpuModel<Body>) -> Result<bool, GateError> {
        let mut ok = true;
        seat_answer(m, &oracle("a")?)?;
        let at = m.pos();
        let reach = u32::try_from(PASS_ROWS)?;
        let refused = m.rollback(at - reach - 1);
        let text = refused.as_ref().err().map(ToString::to_string);
        let by_name = text
            .as_deref()
            .is_some_and(|t| t.contains("inkling2::Body::rollback") && t.contains("conv ring"));
        let stands = m.pos() == at;
        let within = m.rollback(at - 1).is_ok() && m.pos() == at - 1;
        println!(
            "rollback to {} from {at}: {text:?}; names the body and the conv ring {by_name}; the \
             model stands at {at} {stands}; a rollback of one is taken {within}",
            at - reach - 1
        );
        check(
            &mut ok,
            "rollback_is_refused_past_the_reach",
            by_name && stands && within,
        );
        Ok(ok)
    }

    /// The gate's prompts ([`PROMPT_LABELS`]) as the plain server answered them: the oracle prompts
    /// `a`, `d` and `e` and the chat turn ([`Answers::runs`]'s first four: its fifth is the turn
    /// again, for the chat clause), then the prose prompt.
    fn plain_of(a: &Answers) -> Result<Vec<(&'static str, &Answer)>, GateError> {
        let runs: Vec<&Answer> = a
            .runs
            .iter()
            .take(PROMPT_LABELS.len() - 1)
            .chain(std::iter::once(&a.prose))
            .collect();
        if runs.len() != PROMPT_LABELS.len() {
            return Err(format!(
                "the plain server answered {} of the gate's {} prompts",
                runs.len() - 1,
                PROMPT_LABELS.len()
            )
            .into());
        }
        Ok(PROMPT_LABELS
            .iter()
            .zip(runs)
            .map(|(name, run)| (*name, run))
            .collect())
    }

    /// A server's answers and records ([`server_under`]).
    struct ServedOnce {
        /// The answers, in the prompts' order; `None` when the server never listened.
        answers: Option<Vec<Answer>>,
        /// The records the server printed; `None` when none.
        log: Option<Log>,
    }

    /// A server on `file` under the levers `env` (each set to its value, or removed from the
    /// server's environment where the value is `None`), answering the gate's `prompts` each from
    /// an empty cache: its answers in `prompts`' order (`None` when it never listened or a request
    /// failed, the failure printed) and its log of records (`None` when none printed).
    fn server_under(
        dir: &Path,
        file: &Path,
        env: &[(&str, Option<&str>)],
        name: &str,
        prompts: &[(&str, Vec<u32>)],
    ) -> Result<ServedOnce, GateError> {
        server_with(dir, file, &[], env, name, prompts)
    }

    /// [`server_under`] with the seat's own flags `flags` before `--port 0`.
    fn server_with(
        dir: &Path,
        file: &Path,
        flags: &[&str],
        env: &[(&str, Option<&str>)],
        name: &str,
        prompts: &[(&str, Vec<u32>)],
    ) -> Result<ServedOnce, GateError> {
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        let (mut cmd, mut all) = SEAT.command(file)?;
        for &(k, v) in env {
            match v {
                Some(v) => cmd.env(k, v),
                None => cmd.env_remove(k),
            };
        }
        all.extend(flags.iter().map(|f| (*f).to_owned()));
        all.extend(["--port".to_owned(), "0".to_owned()]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let answers = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => {
                let url = |p: &str| format!("http://{addr}{p}");
                let mut answers = Vec::with_capacity(prompts.len());
                let mut failed = false;
                for (label, ids) in prompts {
                    match greedy(&url, ids.clone(), N, &d, label, false) {
                        Ok((answer, _)) => answers.push(answer),
                        Err(e) => {
                            // A request that fails is this server's clause's FAIL; the server stops.
                            println!("{name} {label}: {e}");
                            failed = true;
                            break;
                        }
                    }
                }
                (!failed).then_some(answers)
            }
            Err(e) => {
                println!("{name}: the server never listened: {e}");
                None
            }
        };
        println!("{name}: server stopped: {}", s.stop()?);
        let log = server_log(&err_log, record::BLOOMERY_SERVE_INKLING2).ok();
        Ok(ServedOnce { answers, log })
    }

    /// `engine_thread_is_pinned`'s second server (the module header): one under
    /// `BLOOMERY_PIN_MAIN=0` loads and listens (no request is sent), and its `load` record says
    /// `pin_main=off pinned=false`. The seat reads the lever, so the set `0` is not refused by
    /// name, and leaves its engine thread floating.
    fn engine_thread_floats_under_pin_main_off(dir: &Path, file: &Path) -> Result<bool, GateError> {
        let pin = bloomery_levers::PIN_MAIN;
        let ServedOnce { answers, log } =
            server_with(dir, file, &[], &[(pin, Some("0"))], "serve-pin-off", &[])?;
        let record = log
            .as_ref()
            .and_then(|l| l.one(&record::LOAD_INKLING2).ok());
        let (ask, took) = record.as_ref().map_or((None, None), |r| {
            (r.word("pin_main").ok(), r.bool("pinned").ok())
        });
        let floats = answers.is_some() && ask == Some("off") && took == Some(false);
        println!(
            "pin off: the server under {pin}=0 listened {}; its load record says \
             pin_main={ask:?} pinned={took:?}: the engine thread floats {floats}",
            answers.is_some()
        );
        Ok(floats)
    }

    /// The drafted windows a server's `mtp width` records count over its requests, and of them
    /// the windows that kept row 0 alone: each took back every row past it.
    fn windows_of(log: Option<&Log>) -> Result<(u64, u64), GateError> {
        let mut seen = (0, 0);
        for r in log
            .map(|l| l.all(&record::MTP_WIDTH))
            .transpose()?
            .unwrap_or_default()
        {
            seen.0 += r.u64("windows")?;
            seen.1 += r
                .csv("kept")?
                .first()
                .map(|k| k.parse::<u64>())
                .transpose()
                .map_err(|e| format!("mtp width kept: {e}"))?
                .unwrap_or(0);
        }
        Ok(seen)
    }

    /// Whether `answers` are the plain `runs`' ids, each stopped as its plain run did, and the
    /// chooser's `mtp width` record printed; a miss names the first prompt that differs. Where
    /// `drafted`, the server also verified a drafted window and took rows back after one
    /// ([`windows_of`]); elsewhere the windows are printed, and none is "not proven here".
    fn same_ids(
        name: &str,
        runs: &[(&'static str, &Answer)],
        answers: &[Answer],
        log: Option<&Log>,
        drafted: bool,
    ) -> Result<bool, GateError> {
        let mut same = true;
        for ((label, plain), served) in runs.iter().zip(answers) {
            let agree = agree(&plain.tokens, &plain.stop, &served.tokens);
            println!(
                "draft {name} {label}: {} tokens are the plain run's {agree}",
                served.tokens.len()
            );
            same &= agree;
        }
        let width = log.is_some_and(|l| l.first(&record::MTP_WIDTH).is_ok_and(|r| r.is_some()));
        let (windows, cut) = windows_of(log)?;
        let ran = windows > 0 && cut > 0;
        println!(
            "draft {name}: the width chooser's mtp width record printed {width}; {windows} drafted \
             windows verified, {cut} of them took back every row past row 0{}",
            match (drafted, ran) {
                (true, _) => format!(": a verify and its rollback ran {ran}"),
                (false, true) => String::new(),
                (false, false) => {
                    ": not proven here (no drafted window and its rollback ran)".to_owned()
                }
            }
        );
        Ok(same && width && (ran || !drafted))
    }

    /// A plan run's `draft rule` record: the drafts it names and its why; `None` where none
    /// printed.
    fn rule_of(log: &Log) -> Result<Option<(String, String)>, GateError> {
        Ok(match log.first(&record::DRAFT_RULE)? {
            Some(r) => Some((r.word("drafts")?.to_owned(), r.text("why")?.to_owned())),
            None => None,
        })
    }

    /// The `draft rule` record of a `--plan` of `file` under `env` names `drafts`, its why holding
    /// `why`, and the plan record follows: a part of `draft_on_is_the_plain_ids`.
    fn rule_is(
        dir: &Path,
        (name, file): (&str, &Path),
        env: &[(&str, Option<&str>)],
        (drafts, why): (&str, &str),
    ) -> Result<bool, GateError> {
        let (status, log, _) = SEAT.plan_under((dir, name), file, &[], env)?;
        let got = rule_of(&log)?;
        let planned = log.first(&record::PLAN)?.is_some();
        let held = status.success()
            && planned
            && got
                .as_ref()
                .is_some_and(|(d, w)| d == drafts && w.contains(why));
        println!(
            "draft rule {name}: plans (exit 0) {} with a plan record {planned}; the draft rule \
             record {got:?}, want drafts={drafts} with {why:?}: {held}",
            status.success()
        );
        Ok(held)
    }

    /// One `--plan` of `file` at `--ctx ctx` under `env`: whether it exits 0, the context its plan
    /// record holds, its `draft rule` record's drafts and why, and its stderr.
    struct PlanAt {
        exits: bool,
        planned: Option<u64>,
        rule: Option<(String, String)>,
        text: String,
    }

    fn plan_at_ctx(
        dir: &Path,
        (name, file): (&str, &Path),
        ctx: u64,
        env: &[(&str, Option<&str>)],
    ) -> Result<PlanAt, GateError> {
        let arg = ctx.to_string();
        let (status, log, text) = SEAT.plan_under((dir, name), file, &["--ctx", &arg], env)?;
        let planned = match log.first(&record::PLAN)? {
            Some(p) => Some(p.u64("ctx_max")?),
            None => None,
        };
        let rule = rule_of(&log)?;
        Ok(PlanAt {
            exits: status.success(),
            planned,
            rule,
            text,
        })
    }

    /// The largest context a slot's plan holds under `env`, read from the plan's own refusal
    /// (`ctx_ladder::largest_of`): a `--plan` asked for `ask` positions, above whatever the card
    /// holds, is refused by name with that largest (`ctx_ladder::holds_most`). `None` where the
    /// plan holds at `ask` (nothing above it to ask) or its refusal names no largest.
    fn held_most(
        dir: &Path,
        (name, file): (&str, &Path),
        ask: u64,
        env: &[(&str, Option<&str>)],
    ) -> Result<Option<u64>, GateError> {
        let got = plan_at_ctx(dir, (name, file), ask, env)?;
        let most = largest_of(got.exits, got.planned.is_some(), &got.text);
        println!(
            "window maxima {name}: --ctx {ask} exits 0 {}; its refusal names the largest context a \
             slot holds {most:?}",
            got.exits
        );
        Ok(most)
    }

    /// The largest context each window's plan holds, the 32-row window's and the 8-row window's:
    /// each read from the refusal of a `--ctx` at the trained context `limit` down to a [`STEP`]
    /// ([`largest_ask`], [`held_most`]), the 32-row plan's under a set `BLOOMERY_RECALL_WIDE=32`
    /// (a set window keeps its refusal), the 8-row plan's under `off`. `None` where either plan
    /// holds there or names no largest.
    fn window_maxima(dir: &Path, file: &Path, limit: u64) -> Result<Option<(u64, u64)>, GateError> {
        let ask = largest_ask(limit);
        let wide = held_most(dir, ("window-max-32", file), ask, &WIDE_SET)?;
        let narrow = held_most(dir, ("window-max-8", file), ask, &NARROW)?;
        println!(
            "window maxima: the 32-row plan holds at most {wide:?} positions, the 8-row plan \
             {narrow:?}, each its refusal's own"
        );
        Ok(wide.zip(narrow))
    }

    /// `recall_window_yields_to_the_context` (the module header), on the two windows' plans'
    /// largest contexts ([`window_maxima`]).
    fn recall_window_yields_to_the_context(
        dir: &Path,
        file: &Path,
        maxima: Option<(u64, u64)>,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let draft = bloomery_levers::DRAFT;
        let name = "recall_window_yields_to_the_context";
        let (c8, c32) = (maxima.map(|m| m.1), maxima.map(|m| m.0));
        println!(
            "window maxima: the 8-row plan holds {c8:?} positions, the 32-row plan {c32:?} (each \
             read above, from its plan's refusal)"
        );
        let (Some(c8), Some(c32)) = (c8, c32) else {
            check(&mut ok, name, false);
            return Ok(ok);
        };
        if c32 >= c8 {
            println!(
                "window maxima: the window's rings move no context here ({c32} is not under                  {c8}): there is no context between the two to ask"
            );
            check(&mut ok, name, false);
            return Ok(ok);
        }
        // The 8-row maximum: the recall word and the unset word that resolves to recall plan the
        // captured verify's 8 rows, and say why.
        let mut at_edge = true;
        for (label, word) in [("recall", Some("recall")), ("unset", None)] {
            let got = plan_at_ctx(
                dir,
                (&format!("window-edge-{label}"), file),
                c8,
                &[(draft, word), (DSPARK_MODEL, None), (RECALL_WIDE, None)],
            )?;
            let held = got.exits
                && got.planned == Some(c8)
                && got.rule.as_ref().is_some_and(|(drafts, why)| {
                    drafts == "recall" && why.contains(WINDOW_YIELDED) && !why.contains("32 rows")
                });
            println!(
                "window edge {label}: --ctx {c8} plans (exit 0) {} at that context {}; the draft \
                 rule {:?}, want recall with {WINDOW_YIELDED:?} and no 32 rows: {held}",
                got.exits,
                got.planned == Some(c8),
                got.rule
            );
            at_edge &= held;
        }
        check(&mut ok, "recall_window_yields_to_the_context edge", at_edge);
        // The 32-row maximum: the window the default takes stays.
        let got = plan_at_ctx(
            dir,
            ("window-below-edge", file),
            c32,
            &[
                (draft, Some("recall")),
                (DSPARK_MODEL, None),
                (RECALL_WIDE, None),
            ],
        )?;
        let kept = got.exits
            && got.planned == Some(c32)
            && got
                .rule
                .as_ref()
                .is_some_and(|(_, why)| why.contains(WINDOW_DEFAULT));
        println!(
            "window below the edge: --ctx {c32} plans {} and its draft rule {:?} names 32 rows: \
             {kept}",
            got.exits, got.rule
        );
        check(&mut ok, "recall_window_yields_to_the_context kept", kept);
        // A set window keeps its refusal, and names the lever and the context.
        let got = plan_at_ctx(
            dir,
            ("window-set-refused", file),
            c8,
            &[
                (draft, Some("recall")),
                (DSPARK_MODEL, None),
                (RECALL_WIDE, Some("32")),
            ],
        )?;
        let named = got.text.contains("BLOOMERY_RECALL_WIDE=32")
            && got.text.contains(&format!("--ctx {c8} "));
        let refused = !got.exits && got.planned.is_none() && named;
        println!(
            "window set: BLOOMERY_RECALL_WIDE=32 at --ctx {c8} exits non-zero {} with no plan \
             record {} and names the lever and the context {named}",
            !got.exits,
            got.planned.is_none()
        );
        check(&mut ok, "recall_window_yields_to_the_context set", refused);
        // A context neither window holds is a refusal, whatever the draft word falls back to.
        let past = c8 + u64::try_from(generate::CTX_GRAN)?;
        let got = plan_at_ctx(
            dir,
            ("window-past-both", file),
            past,
            &[(draft, None), (DSPARK_MODEL, None), (RECALL_WIDE, None)],
        )?;
        let refused =
            !got.exits && got.planned.is_none() && got.text.contains(&format!("--ctx {past} "));
        println!(
            "window past both: --ctx {past} exits non-zero {} with no plan record {} and names the \
             context {refused}",
            !got.exits,
            got.planned.is_none()
        );
        check(&mut ok, "recall_window_yields_to_the_context past", refused);
        // A server at the 8-row maximum listens and loads that context with the rings of the 8-row
        // window, the bytes of a server that asks for it.
        let totals_edge = window_off_totals(file, c8)?;
        let totals_low = window_off_totals(file, LOW_CTX)?;
        // The server at `ask` positions: (ctx, resident bytes, whether the load holds the plan's
        // card terms at that context).
        let loaded = |name: &str,
                      env: &[(&str, Option<&str>)],
                      (ask, totals): (u64, &CardTotals)|
         -> Result<Option<(u64, u64, bool)>, GateError> {
            let arg = ask.to_string();
            let served = server_with(dir, file, &["--ctx", arg.as_str()], env, name, &[])?;
            let Some(log) = served.log.filter(|_| served.answers.is_some()) else {
                return Ok(None);
            };
            let Some(load) = log.first(&record::LOAD_INKLING2)? else {
                return Ok(None);
            };
            let (ctx, resident) = (load.u64("ctx")?, load.u64("resident_bytes")?);
            let held = match log.first(&record::NEED)? {
                Some(need) if ctx == ask => {
                    load_holds_the_plan(name, (ctx, resident), totals, &need.csv("cards")?)
                        .unwrap_or_else(|e| {
                            println!("{name}: load_holds_the_plan: {e}");
                            false
                        })
                }
                Some(_) => {
                    println!("{name}: load_holds_the_plan: asked {ask} positions, loaded {ctx}");
                    false
                }
                None => {
                    println!("{name}: load_holds_the_plan: the server printed no need record");
                    false
                }
            };
            Ok(Some((ctx, resident, held)))
        };
        let by_default = loaded("serve-window-edge", &WIDE, (c8, &totals_edge))?;
        let by_ask = loaded("serve-window-8-at-edge", &NARROW, (c8, &totals_edge))?;
        // The same server at a low context: the slope between the two loads is the plan's
        // formulas' ([`plan_hold::grows`]), the constants the load holds beside them cancelling.
        let at_low = loaded("serve-window-8-at-low", &NARROW, (LOW_CTX, &totals_low))?;
        let pair = |o: Option<(u64, u64, bool)>| o.map(|(ctx, resident, _)| (ctx, resident));
        let held_all = [by_default, by_ask, at_low]
            .iter()
            .all(|o| o.is_some_and(|h| h.2));
        check(&mut ok, "load_holds_the_plan", held_all);
        let slope = match (at_low, by_ask) {
            (Some((lo, lo_resident, _)), Some((hi, hi_resident, _))) if lo < hi => {
                let slope = plan_hold::grows(
                    (lo, lo_resident, &totals_low),
                    (hi, hi_resident, &totals_edge),
                );
                println!("load_grows_as_the_plan_counts: {}", slope.line());
                slope.holds()
            }
            other => {
                println!(
                    "load_grows_as_the_plan_counts: no two loads to compare ({other:?}: the low \
                     server must load under the edge's context)"
                );
                false
            }
        };
        check(&mut ok, "load_grows_as_the_plan_counts", slope);
        let (by_default, by_ask) = (pair(by_default), pair(by_ask));
        let same = by_default.is_some()
            && by_default == by_ask
            && by_default.is_some_and(|(ctx, _)| ctx == c8);
        println!(
            "window served at --ctx {c8}: (ctx, resident bytes) {by_default:?} under the unset \
             window, {by_ask:?} under off: listened and equal {same}"
        );
        check(&mut ok, "recall_window_yields_to_the_context served", same);
        Ok(ok)
    }

    /// The plan card the seat's load at `ctx` positions is held to when the load builds no
    /// verify window's rings (the 8-row captured verify's, `BLOOMERY_RECALL_WIDE=off`, or an unset
    /// window the plan at `ctx` cannot hold): the seat's own plan (`serve_seats/inkling2.rs` `run`:
    /// `Inputs::read` with no window, the census's `a` card untiered, the body's `plan`), made
    /// again here so its terms can be read. Its card bytes are the server's `need` record's
    /// ([`plan_hold::same_plan`]).
    fn window_off_totals(file: &Path, ctx: u64) -> Result<CardTotals, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let inputs = Inputs::read(&split).map_err(|e| format!("{}: {e}", file.display()))?;
        let census = gpu_census::census()?;
        let place = generate::Place::choose_untiered(None, &census, "inkling2")?.place;
        let machine = (place.machine_whole()?)(inputs.model.layers);
        let plan = inputs.plan(
            &machine,
            ctx,
            &PlanLevers::default(),
            bloomery_gpu::NATIVE_FP4,
        )?;
        Ok(plan.cards[0].clone())
    }

    /// `load_holds_the_plan` (the module header) on the server `name`: its `load` record's
    /// `(ctx, resident_bytes)` against the plan's card terms at that context ([`plan_hold::judge`]),
    /// the plan made here being the server's (`cards`, the `need` record's list).
    fn load_holds_the_plan(
        name: &str,
        (ctx, resident): (u64, u64),
        totals: &CardTotals,
        cards: &[&str],
    ) -> Result<bool, GateError> {
        let (same, line) = plan_hold::same_plan(totals, plan_hold::need_card_bytes(cards, 0)?);
        println!("{name}: load_holds_the_plan: ctx {ctx}: {line}: the same plan {same}");
        let judged = plan_hold::judge(resident, totals);
        println!("{name}: load_holds_the_plan: ctx {ctx}: {}", judged.line());
        Ok(same && judged.holds())
    }

    /// `sampled_request_follows_the_window` (the module header).
    fn sampled_request_follows_the_window(
        dir: &Path,
        file: &Path,
        a: &Answers,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let ids = plain_of(a)?
            .first()
            .map(|(_, run)| run.prompt.clone())
            .ok_or("the plain server answered no prompt")?;
        let draft = bloomery_levers::DRAFT;
        // Each arm: the server's name, its levers, the window its `draft rule` names, and the
        // `timings.draft_off` its sampled request carries (`None`: the key is absent).
        /// One arm: the server's name, its levers, the window and the sampled request's `draft_off`.
        type Arm<'a> = (
            &'a str,
            &'a [(&'a str, Option<&'a str>)],
            &'a str,
            Option<&'a str>,
        );
        let arms: [Arm<'_>; 2] = [
            (
                "serve-sampled-wide",
                &[(draft, None), (DSPARK_MODEL, None), (RECALL_WIDE, None)],
                WINDOW_DEFAULT,
                Some("sampling"),
            ),
            (
                "serve-sampled-captured",
                &[
                    (draft, Some("recall")),
                    (DSPARK_MODEL, None),
                    (RECALL_WIDE, Some("off")),
                ],
                "verify window 8 rows (BLOOMERY_RECALL_WIDE=off)",
                None,
            ),
        ];
        for (name, env, window, off) in arms {
            let d = dir.join(name);
            std::fs::create_dir_all(&d)?;
            let (mut cmd, mut all) = SEAT.command(file)?;
            for &(k, v) in env {
                match v {
                    Some(v) => cmd.env(k, v),
                    None => cmd.env_remove(k),
                };
            }
            all.extend(["--port".to_owned(), "0".to_owned()]);
            let all: Vec<&str> = all.iter().map(String::as_str).collect();
            let mut s = Served::spawn_cmd(cmd, &all, &d)?;
            let err_log = d.join("server.err");
            let reply = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
                Ok(addr) => {
                    let body = json!({
                        "prompt": ids, "n_predict": N, "temperature": 0.8, "seed": 7,
                        "return_tokens": true, "cache_prompt": false,
                    });
                    Some(curl(
                        &format!("http://{addr}/completion"),
                        Some(&body),
                        false,
                    )?)
                }
                Err(e) => {
                    println!("{name}: the server never listened: {e}");
                    None
                }
            };
            println!("{name}: server stopped: {}", s.stop()?);
            let log = server_log(&err_log, record::BLOOMERY_SERVE_INKLING2).ok();
            let Some((status, text)) = reply else {
                check(
                    &mut ok,
                    &format!("sampled_request_follows_the_window {name}"),
                    false,
                );
                continue;
            };
            std::fs::write(d.join("sampled.json"), &text)?;
            let reply: Option<Value> = serde_json::from_str(&text).ok();
            let tokens = reply
                .as_ref()
                .and_then(|v| ids_of(&v["tokens"]).ok())
                .map_or(0, |t| t.len());
            let said = reply
                .as_ref()
                .and_then(|v| v["timings"]["draft_off"].as_str());
            let rule = log.as_ref().and_then(|l| rule_of(l).ok().flatten());
            let on_window = rule
                .as_ref()
                .is_some_and(|(word, why)| word == "recall" && why.contains(window));
            println!(
                "sampled {name}: HTTP {status}{}, {tokens} tokens, timings.draft_off {said:?} (want \
                 {off:?}), the draft rule {rule:?} names {window:?} {on_window}",
                if status == 200 {
                    String::new()
                } else {
                    format!(" {text}")
                }
            );
            check(
                &mut ok,
                &format!("sampled_request_follows_the_window {name}"),
                status == 200 && tokens > 0 && said == off && on_window,
            );
        }
        Ok(ok)
    }

    /// `draft_on_is_the_plain_ids` (the module header).
    fn draft_on_is_the_plain_ids(dir: &Path, file: &Path, a: &Answers) -> Result<bool, GateError> {
        let mut ok = true;
        let plain = plain_of(a)?;
        let prompts: Vec<(&str, Vec<u32>)> = plain
            .iter()
            .map(|(name, run)| (*name, run.prompt.clone()))
            .collect();
        let draft = bloomery_levers::DRAFT;
        // The lookup draft, on the gate's file.
        let ServedOnce { answers, log } = server_under(
            dir,
            file,
            &[(draft, Some("lookup"))],
            "serve-lookup",
            &prompts,
        )?;
        let lookup = match answers {
            Some(answers) => same_ids("lookup", &plain, &answers, log.as_ref(), false)?,
            None => false,
        };
        check(&mut ok, "draft_on_is_the_plain_ids lookup", lookup);
        // The recall draft, on the gate's file: a window of the body's whole pass of rows.
        let ServedOnce { answers, log } = server_under(
            dir,
            file,
            &[(draft, Some("recall")), (RECALL_WIDE, Some("off"))],
            "serve-recall",
            &prompts,
        )?;
        let recall = match answers {
            Some(answers) => same_ids("recall", &plain, &answers, log.as_ref(), false)?,
            None => false,
        };
        check(&mut ok, "draft_on_is_the_plain_ids recall", recall);
        // The word's plan: the `draft rule` record names the draft this seat serves for it.
        let recall_rule = rule_is(
            dir,
            ("draft-recall-plan", file),
            &[(draft, Some("recall"))],
            ("recall", "BLOOMERY_DRAFT=recall"),
        )?;
        check(
            &mut ok,
            "draft_on_is_the_plain_ids recall rule",
            recall_rule,
        );
        // The window the recall draft opens: 32 rows unset (the default), the word's own where set,
        // for the recall word and for the unset word that resolves to recall.
        let windows = [
            (
                "draft-recall-window-unset",
                &[(draft, Some("recall")), (RECALL_WIDE, None)][..],
                WINDOW_DEFAULT,
            ),
            (
                "draft-recall-window-24",
                &[(draft, Some("recall")), (RECALL_WIDE, Some("24"))][..],
                "verify window 24 rows (BLOOMERY_RECALL_WIDE=24)",
            ),
            (
                "draft-recall-window-off",
                &[(draft, Some("recall")), (RECALL_WIDE, Some("off"))][..],
                "verify window 8 rows (BLOOMERY_RECALL_WIDE=off)",
            ),
            (
                "draft-unset-window-unset",
                &[(draft, None), (DSPARK_MODEL, None), (RECALL_WIDE, None)][..],
                WINDOW_DEFAULT,
            ),
        ];
        let mut window_rules = true;
        for (name, env, why) in windows {
            window_rules &= rule_is(dir, (name, file), env, ("recall", why))?;
        }
        check(
            &mut ok,
            "draft_on_is_the_plain_ids recall window",
            window_rules,
        );
        // `dspark` with no draft folder: refused by name before any plan, naming the lever.
        let (status, planned, text) = SEAT.plan_under(
            (dir, "draft-dspark-nofolder"),
            file,
            &[],
            &[(draft, Some("dspark")), (DSPARK_MODEL, None)],
        )?;
        let named = text.contains("BLOOMERY_DRAFT=dspark") && text.contains(DSPARK_MODEL);
        let no_plan = planned.first(&record::PLAN)?.is_none();
        println!(
            "draft dspark with no folder: exit non-zero {}; names the draft word and {DSPARK_MODEL} \
             {named}; no plan record {no_plan}",
            !status.success()
        );
        check(
            &mut ok,
            "draft_on_is_the_plain_ids dspark refused",
            !status.success() && named && no_plan,
        );
        // Unset with no draft folder: the recall draft, and the record says why.
        let unset_rule = rule_is(
            dir,
            ("draft-unset-nofolder", file),
            &[(draft, None), (DSPARK_MODEL, None)],
            ("recall", "no DSpark draft folder"),
        )?;
        check(&mut ok, "draft_on_is_the_plain_ids unset rule", unset_rule);
        // A server under the unset word answers the plain ids, and says it serves the recall draft.
        let ServedOnce { answers, log } = server_under(
            dir,
            file,
            &[
                (draft, None),
                (DSPARK_MODEL, None),
                (RECALL_WIDE, Some("off")),
            ],
            "serve-unset",
            &prompts,
        )?;
        let says_recall = log
            .as_ref()
            .and_then(|l| l.first(&record::DRAFT_RULE).ok().flatten())
            .is_some_and(|r| r.word("drafts").is_ok_and(|w| w == "recall"));
        println!("draft unset: the server's draft rule record names recall {says_recall}");
        let unset = says_recall
            && match answers {
                Some(answers) => same_ids("unset", &plain, &answers, log.as_ref(), false)?,
                None => false,
            };
        check(&mut ok, "draft_on_is_the_plain_ids unset recall", unset);
        // The real tier, on the official checkpoint folder, which states the draft the Mini's
        // visits feed.
        let official = std::env::var_os(INK2_OFFICIAL).filter(|v| !v.is_empty());
        let folder = match (Tier::from_env(), official) {
            (Ok(Tier::Real), Some(folder)) => PathBuf::from(folder),
            (tier, official) => {
                println!(
                    "draft dspark served and on the official folder: not run here (the tier \
                     {tier:?}, {INK2_OFFICIAL} {})",
                    if official.is_some() { "set" } else { "unset" }
                );
                return Ok(ok);
            }
        };
        let at = folder.to_string_lossy().into_owned();
        // `dspark` on the gate's file, the draft's folder named.
        let ServedOnce { answers, log } = server_under(
            dir,
            file,
            &[(draft, Some("dspark")), (DSPARK_MODEL, Some(&at))],
            "serve-dspark",
            &prompts,
        )?;
        let loaded = loaded_dspark(log.as_ref());
        println!("draft dspark: the load draft=dspark record printed {loaded}");
        let served = loaded
            && match answers {
                Some(answers) => same_ids("dspark", &plain, &answers, log.as_ref(), true)?,
                None => false,
            };
        check(&mut ok, "draft_on_is_the_plain_ids dspark served", served);
        // The folder's own draft: unset serves it ([`UNSET_FOLDER_DRAFTS`]), `off` the plain path.
        let unset_folder = rule_is(
            dir,
            ("draft-unset-folder", &folder),
            &[(draft, None), (DSPARK_MODEL, None)],
            (UNSET_FOLDER_DRAFTS, "the target's folder"),
        )?;
        let off_folder = rule_is(
            dir,
            ("draft-off-folder", &folder),
            &[(draft, Some("off")), (DSPARK_MODEL, None)],
            ("off", "BLOOMERY_DRAFT=off"),
        )?;
        check(
            &mut ok,
            "draft_on_is_the_plain_ids unset and off on the folder",
            unset_folder && off_folder,
        );
        // A plain server, a lookup server and an unset one (the folder's draft) on the folder.
        let ServedOnce {
            answers: plain_folder,
            ..
        } = server_under(
            dir,
            &folder,
            &[(draft, Some("off")), (DSPARK_MODEL, None)],
            "folder-plain",
            &prompts,
        )?;
        let Some(plain_folder) = plain_folder else {
            check(&mut ok, "draft_on_is_the_plain_ids folder", false);
            return Ok(ok);
        };
        let plain_folder: Vec<(&'static str, &Answer)> = PROMPT_LABELS
            .iter()
            .zip(&plain_folder)
            .map(|(name, run)| (*name, run))
            .collect();
        let ServedOnce { answers, log } = server_under(
            dir,
            &folder,
            &[(draft, Some("lookup")), (DSPARK_MODEL, None)],
            "folder-lookup",
            &prompts,
        )?;
        let lookup = match answers {
            Some(answers) => same_ids(
                "folder lookup",
                &plain_folder,
                &answers,
                log.as_ref(),
                false,
            )?,
            None => false,
        };
        let ServedOnce { answers, log } = server_under(
            dir,
            &folder,
            &[
                (draft, Some("recall")),
                (DSPARK_MODEL, None),
                (RECALL_WIDE, Some("off")),
            ],
            "folder-recall",
            &prompts,
        )?;
        let recall = match answers {
            Some(answers) => same_ids(
                "folder recall",
                &plain_folder,
                &answers,
                log.as_ref(),
                false,
            )?,
            None => false,
        };
        check(&mut ok, "draft_on_is_the_plain_ids folder recall", recall);
        let ServedOnce { answers, log } = server_under(
            dir,
            &folder,
            &[(draft, None), (DSPARK_MODEL, None)],
            "folder-unset",
            &prompts,
        )?;
        let loaded = loaded_dspark(log.as_ref());
        println!("draft folder unset: the load draft=dspark record printed {loaded}");
        let unset = loaded
            && match answers {
                Some(answers) => {
                    same_ids("folder unset", &plain_folder, &answers, log.as_ref(), true)?
                }
                None => false,
            };
        check(&mut ok, "draft_on_is_the_plain_ids folder", lookup && unset);
        Ok(ok)
    }

    /// Whether a server's log holds the `load draft=dspark` record.
    fn loaded_dspark(log: Option<&Log>) -> bool {
        log.and_then(|l| l.one(&record::LOAD_DRAFT).ok())
            .is_some_and(|r| r.word("draft").is_ok_and(|w| w == "dspark"))
    }

    pub fn run() -> Result<(), GateError> {
        let dir = SEAT.dir(USAGE)?;
        // Every server here names the draft's folder or removes it, but the plan clauses' servers
        // inherit the environment: a folder named there would serve the unset word's draft.
        if std::env::var_os(DSPARK_MODEL).is_some_and(|v| !v.is_empty()) {
            return Err(format!(
                "{DSPARK_MODEL} is set: the plan and serve clauses' servers would serve the DSpark \
                 draft by default; unset it (the draft clause names the official folder, \
                 {INK2_OFFICIAL}, on the servers that draft)"
            )
            .into());
        }
        std::fs::create_dir_all(&dir)?;
        let file = ref_model_path()?;
        let mut ok = true;
        // The two windows' plans' largest contexts, read once: the plan clause walks the steps
        // between them, the recall clause asks each.
        let limit = trained_ctx(&file)?;
        let maxima = window_maxima(&dir, &file, limit)?;
        let (default_ctx, pass) = plan_only_names_its_default(&dir, &file, limit, maxima)?;
        ok &= pass;
        ok &= second_slot_is_served(&dir, &file)?;
        ok &= kv_giveback_reset_is_refused_off_a_floor(&dir, &file)?;
        ok &= recall_window_yields_to_the_context(&dir, &file, maxima)?;
        let (answers, pass) = served(&dir, &file, default_ctx)?;
        ok &= pass;
        // The lever's other arm, on a server of its own now the first has stopped.
        ok &= engine_thread_floats_under_pin_main_off(&dir, &file)?;
        // The server stopped, the body on the card: the one in-process load both clauses read.
        let mut m = open_body(&file)?;
        if let Some(a) = &answers {
            ok &= body_clauses(&mut m, a)?;
        }
        ok &= rollback_is_refused_past_the_reach(&mut m)?;
        // The body leaves the card before the clause's servers load theirs.
        drop(m);
        if let Some(a) = &answers {
            ok &= draft_on_is_the_plain_ids(&dir, &file, a)?;
            ok &= sampled_request_follows_the_window(&dir, &file, a)?;
        }
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_inkling2_serve the seat plans its default and says so, serves two slots \
             that answer as each does alone, loads at the context it named, tokenizes the oracle \
             prompts to the reference's ids, renders the chat template, parses a forced call and \
             reads none at none, answers the body's ids, keeps a prefix down to the body's floor, \
             restarts a shared conversation at its user message's mark and names a mark the \
             window rings cannot serve, takes a rollback within the conv ring's reach and refuses \
             a deeper one by name, pins its engine thread under the pin lever's default and \
             leaves it floating under 0, answers the plain run's ids under the lookup, the recall \
             and the DSpark drafts, names what the draft word resolved to, and leaves a sampled \
             request to plain steps on the wide window and to the draft's passes on the captured \
             one"
        );
        Ok(())
    }
}
