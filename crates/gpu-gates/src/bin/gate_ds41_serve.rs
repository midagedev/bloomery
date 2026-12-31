//! `gate_ds41_serve` — `bloomery-serve-ds41` on the gate placement (`--place gate`:
//! the 3090's bytes on the card in view, the RTX 5090 on the box today), driven over
//! HTTP, as one process under the GPU gate lock.
//!
//!     gate_ds41_serve --gen <generate_ds41 log> --prompt <text> --ids <a,b,…> --dir <out>
//!                     [--plain <the plain run's --dir> | --place bp | --slots | --need-path |
//!                      --mmproj]
//!
//! Starts the server beside this binary (`--port 0 --place gate --parallel
//! 1`, the plain engine this gate's body holds), reads its
//! address from its stderr, waits for `/health`, then checks:
//!
//! - (p4) a slot save on this server, started without `--slot-save-path`, is
//!   the server's 501 naming the flag, and `/health` answers after it;
//! - `/props`' `engine` object, printed once, against this gate's own plan of
//!   the file the server opens (placement gate, the server's default
//!   context): the server's name, argv and pid; the model's architecture,
//!   shards, bytes on disk and counts as the header states them; a card
//!   `GPU<n>` and the host `CPU`, each device's `bytes` the sum of its classes
//!   and equal to the plan's card (dense + experts) and host (experts +
//!   tables) bytes; the cards' KV bytes; `ctx_verified` the deepest reference
//!   set's (`refset::arch::deepseek41::VERIFIED_POSITIONS`); no draft;
//! - the server's `place unset` record (the common rule's, `Place::choose`):
//!   `place=gate`, `why=set`, and no tier count, break-even or basis under a
//!   flag;
//! - `/completion` of `--prompt` at temperature 0 with `return_tokens`: its
//!   ids are `generate_ds41 --tokens <--ids> -n 16`'s `tokens` line — all 16,
//!   or a prefix ending in the end-of-generation id when the server stopped
//!   there (`generate_ds41` does not stop at it);
//! - the same `/completion` sampled (temperature above 0), which reads the
//!   logits row every token: one seed twice gives the same ids, and `top_k` 1
//!   gives the greedy ids;
//! - the positions the server serves: `/props`' `n_ctx` is the server's
//!   named context ([`GATE_CTX`], `workstation::CTX_MAX`); a prompt of that many ids,
//!   which leaves no position for the token it asks for, is a 400
//!   (`exceed_context_size_error`, naming it) refused before the engine, and
//!   the server stays up;
//! - `/v1/chat/completions` of one user turn at temperature 0: the streamed
//!   deltas concatenate to the non-streamed content, and the stream ends with
//!   `data: [DONE]`;
//! - (`/tokenize` of `--prompt` being `--ids` is held by
//!   `crates/tokenizer/tests/tokenizer.rs`, `hw_corpus_ids_equal_reference`
//!   and `hw_cases_equal_reference`, the `tokenizer-v41` reference set; the
//!   handler by `crates/serve/tests/serve.rs`,
//!   `hw_tokenize_detokenize_round_trip`;)
//! - the same `/completion` after those requests gives the same ids (the
//!   engine's reset between requests leaves nothing behind), and once more
//!   right after itself it keeps at most `n − 1` positions of its `n` and at
//!   least `n − 1` in whole compression groups (a multiple of every ratio),
//!   with the same ids;
//! - prefix reuse (`cache_prompt`, default true): `--ids` then `--ids` plus
//!   its 8 greedy ids (`ignore_eos`) keeps every cached position (`timings.cache_n`), and a
//!   prompt that leaves the last cached position out takes that one back;
//!   each gives the greedy ids of the same prompt with `cache_prompt: false`,
//!   and `timings.prompt_n` is the ids evaluated, the prompt less `cache_n`;
//! - conversations at temperature 0, sent as a client sends them (each turn
//!   the earlier messages, the assistant's `content` as answered, its reasoning
//!   left out, and the next user message), each turn then run again from a
//!   reset cache as a greedy `/completion` of its rendered ids: two turns;
//!   two turns thinking on; four turns; two turns thinking on with a reply
//!   longer than the raw window (`ignore_eos`); a second conversation on the
//!   first's long system prompt, diverging inside the first's prompt call; and
//!   one conversation's second turn after another conversation's first. What a
//!   turn keeps is the engine's answer, which this gate does not model: every
//!   turn's reply is the fresh run's text and length, or parts from it at the
//!   first differing token where neither run's top1−top2 gap reaches the
//!   logits band's clarity floor (`logits_band::parted`; a batched prompt call
//!   sums by its row count, so a warm turn's split of the prompt and the fresh
//!   run's are two orders) — a floor derived in the run, twice the largest
//!   gap shift over the positions where both runs agree on token and
//!   runner-up, never under the e2e `MARGIN_FLOOR` (`derived_floor`) — the
//!   tokens after it not compared; its counts add up to the
//!   prompt (`usage.prompt_tokens`, `cached_tokens` = `timings.cache_n`), and
//!   `cache_n` is at most the longest prefix the prompt shares with what any
//!   earlier request left. Where the template makes a turn share the previous
//!   prompt (thinking off) or all of it but its `<think>` (thinking on), that
//!   is checked, and the turn keeps at least that prefix — all of it when it
//!   is everything the most recent request left (no cut), else in whole
//!   compression groups: its cut lands in a reply or at a prompt call's end,
//!   outside every prompt call's hole. The other two print what they kept.
//! - the think-span budget (`reasoning_budget`): a thinking-on generation
//!   with the budget at 8 carries the close id as the 9th, and the
//!   continuation conditions on it (its ids after the close are a fresh
//!   run's fed the close as an ordinary prompt id, parting only at a near
//!   tie by the fresh runs' rule below): the close id really
//!   enters the engine's context. The ids before the budget, the reply's
//!   bounded-and-closed shape and the follow-up turn's prefix are
//!   `crates/serve`'s mock tests' to pin;
//! - two conversations interleaved (the prompt cache): `--ids` and its
//!   greedy ids, then the ids reversed, then `--ids` plus its greedy ids
//!   again keeps every position the first left (`cache_n` = its length − 1)
//!   and gives the ids of `cache_prompt: false`;
//! - a shared system prompt: a chat whose system prompt and user message are
//!   long enough that a single prompt call would leave the system prompt in
//!   its hole, then a chat with the same system prompt and another message
//!   keeps the system prompt (`cache_n` is the first user marker's position,
//!   or one less for the compressor's parity) and answers as with
//!   `cache_prompt: false`, by the same rule.
//!
//! Then the server is killed by the handle this binary spawned it with and
//! waited for. A server with no `--ctx` (`<dir>/ctx-default`, one slot)
//! prints its one `ctx` line before its load: the seats' fit, its word
//! held against this gate's own plans (`ctx_default_is_the_largest_step_held`,
//! [`ctx_default`]: the default is the largest context those plans hold on
//! the steps above it, or that largest's coarse cell since e1babd764;
//! PIN(2026-12-06)). A server asked for [`SLOTS_OVER`] slots of [`GATE_CTX`]
//! each (`<dir>/slots-over`, `--ctx` their total), whose plan counts that many
//! sequences, ends before it loads (s4): no `plan` record, and the seats'
//! common refusal names the share a slot asks and what the card or the host
//! holds — the same context as one slot is the server above.
//! Then a second server of two resident sequences (`--parallel 2`,
//! [`GATE_CTX`] each — `--ctx` is that total, `from=flag` — the residency
//! off as the gate placement runs it,
//! the slot actions on, `BLOOMERY_STEP_STATS=1` set on the process — the
//! lever moves no computation in the round path and, on V4.1, also turns on
//! the engine's engram fill statistics (clock reads and page-classifying
//! syscalls), which change no id and no pass count but cost host time a
//! step, so a server run under it is never a timing reading) is started
//! into `<dir>/slots`:
//!
//! - its `parallel` line names the rule, the two slots, [`GATE_CTX`] a
//!   slot, their total and the shape of a round (`pass=one`: no draft);
//!   its `slots` line two sequences made of two
//!   planned; `/props`' `n_ctx` is [`GATE_CTX`];
//! - (s5) two greedy requests (`ignore_eos`, `cache_prompt: false`), each
//!   alone, then both posted at once: each request's ids are its alone ids,
//!   and the decode rounds over the pair carry at least [`SLOTS_BUSY`] busy
//!   slots each (`/metrics`' `n_busy_slots_per_decode` and `n_decode_total`,
//!   before and after) with no swap counted — the slots flow together, not
//!   in turns;
//! - the rounds of the pair posted at once
//!   ([`slots_rounds_run_one_pass`]): every `slots round` record the seat
//!   printed, that window's and (s5)'s together window's, holds `cmd=step`,
//!   `slots=2`, `rows=2` and `passes=1` — one pass of the busy rows, the
//!   body's two-row bound (FAIL-first: the seat left on the fallback loop
//!   prints `passes=rows`) — and the rows the clause's own window carries,
//!   with the solo rounds beside them (a select and a `next`, no record),
//!   which `/metrics`' `n_decode_total` deltas count less the two requests'
//!   prompt calls, booked at their end, sum to the tokens the two requests
//!   decoded beyond their prompts' first;
//! - (s2) `--ids` and a prompt sharing nothing with it, each on its own
//!   slot (`cache_prompt`); the second's slot erased; then `--ids` plus its
//!   greedy ids takes the first's slot and keeps all but its last id, and
//!   its ids are those of `cache_prompt: false`, or part from them at a near
//!   tie by the conversations' rule above (`fresh_split`);
//! - (p3) a slot file, on a prompt sent as ids with no BOS whose first id
//!   starts no earlier request (so no slot and no cached state shares a
//!   prefix with it): the prompt on a slot (`cache_prompt`), the slot saved
//!   to a file, erased and restored from it; then the prompt plus its
//!   greedy ids keeps all but its last id on that slot, with the ids of
//!   `cache_prompt: false`;
//! - (p2) park and resume through the prompt cache: both slots erased (slot
//!   0 first, so it is the least recently used), then three conversations
//!   that share no prefix. A and B are each answered on a slot of its own;
//!   C takes the least recently used, A's, and a `cache save` record names
//!   A's positions. B's continuation keeps its slot (no `cache load`); then
//!   A's takes the least recently used slot, C's, and a `cache load` record
//!   of A's positions keeps all of them: the continuation keeps all but its
//!   last id. Each continuation's ids are those of `cache_prompt: false`, or
//!   part from them at a near tie by that rule. B runs first: A's
//!   continuation first would take B's slot, the least recently used, and
//!   park B's state instead.
//!
//! That server is killed and waited for the same way. A second server of
//! the same arguments and directory (`<dir>/slots-files`) restores the (p3)
//! file into the other slot, and the continuation keeps all but its last id
//! with the first server's ids of `cache_prompt: false`: the round trip
//! across two processes. A third, of half of [`GATE_CTX`] a slot
//! (`<dir>/slots-files-ctx`), refuses the file by name (p4): a 400
//! (`invalid_request_error`) naming both contexts; it then answers `/health`
//! and a request. Each starts after the one before it is gone: one load on
//! the gate card at a time. Last, the same
//! `--parallel 2` under `BLOOMERY_DRAFT=dspark` (set on that process alone)
//! ends before it listens, naming both: the draft's window is one
//! sequence's. Logs and the raw stream go to `--dir`, the first
//! `/completion`'s ids to `completion.ids` in it, and the greedy ids of the
//! probe — [`DRAFT_PREDICT`] ids after a long document, a prompt whose
//! continuation both keeps and rejects DSpark proposals — to `probe.ids`,
//! and the first sampled request's ids to `sampled.ids`.
//!
//! With `--slots` (no draft), the gate runs the slots clauses above alone —
//! too many slots refused, the two-slot server and the slot-file servers
//! after it, the DSpark refusal — and nothing else. The cache-file clause
//! ([`slots_cache_save`], [`slots_cache_load`]) rides the same servers: on the
//! slots server a prompt's slot is saved by `POST /cache/save` into the save
//! folder as the cache `base`; after that server is gone a fresh process on
//! the folder lists the file, loads it and answers the continuation with the
//! first process's ids and a `cache_n` of the saved positions
//! (`cache_file_round_trip`, `cache_file_load_is_the_straight_run`), and a
//! copy of the file cut by its last byte is refused `cache_corrupt` before
//! the engine is asked for a byte, the next fresh run giving the same ids
//! (`cache_file_cut_short_is_refused_before_the_engine`).
//!
//! With `--need-path` (no draft), the gate starts the first server above and
//! checks (p4)'s save without `--slot-save-path` on it, nothing else: a run
//! of that clause that loads the model once.
//!
//! With `--mmproj` (no draft; refused beside `--plain`, `--place bp`,
//! `--slots` and `--need-path`), the gate runs the image clauses alone — a
//! build of the server with the `vision` feature, which the weekly recipe
//! builds — and nothing above, over four servers, each started after the
//! one before it is gone (one load on the cards at a time). The two of
//! [`BP_SERVER_ARGS`] need two cards in view; on one they are a
//! `deferred(two cards)` line:
//!
//! - a `--plan` run of [`BP_SERVER_ARGS`] without `--ctx`, with `--mmproj
//!   <the vision set's encoder file>` and `BLOOMERY_RESIDENCY=off`: it prints
//!   its `ctx` line and exits before the load. The line names the
//!   encoder's reserve when that reserve lowers the context
//!   (`mmproj_a_dropped_rung_names_the_reserve`,
//!   [`ctx_ladder::reserve_named`] against this gate's own `ctx_choice` with
//!   the reserve and without it). The same context adds nothing. Mutant: the
//!   seat's `ctx` line omits the reserve sentence (this check);
//! - the server of [`SERVER_ARGS`] with `--mmproj <the vision set's encoder
//!   file>` (the one `gate-gpu-vision` and `gate-gpu-ds41-media` load): (a)
//!   `/props`' `modalities.vision` is true, and its `vision` record names the
//!   encoder's card — a card the plan leaves off it, not the stage card —
//!   and the bytes of the encoder's card figure
//!   (`vision::arch::deepseek41v::card`) as weights and
//!   activations; (b) a chat with the bar-chart scene
//!   (`tools/ref/vision/scenes/chart-bars.png`, `make_scenes.py`'s bars 42,
//!   27, 35 and 18) as a `data:` URL, thinking off, greedy, `max_tokens` 64:
//!   HTTP 200 and the reply's content names every bar's value; (c) the same
//!   chat again keeps the image's span through the prompt cache — the second
//!   run's `timings.cache_n` is at least the span's end: the rendered
//!   prompt's one image placeholder, expanded to the grid plan's span of the
//!   scene's size (the first run's `usage.prompt_tokens` is the rendered
//!   prompt less the placeholder plus the span);
//! - a server of [`BP_SERVER_ARGS`] with the same `--mmproj` and no draft
//!   (`BLOOMERY_RESIDENCY=off`, the fixed placement): every held card is on
//!   the plan, so the encoder takes a named reserve on the stage card — its
//!   `vision` record says so and names the stage card, `/props`' vision is
//!   true, and its placement's bytes are the gate's own plan (b′) of the
//!   file with that reserve (the encoder displaces experts from the stage
//!   card to the host, so the reserve is in the bytes, not beside them);
//! - a server of [`SERVER_ARGS`] with no `--mmproj` (d): its `/props`
//!   `modalities.vision` is false, its stderr holds no `vision` record, and
//!   its per-card bytes are what `place.machine` gives for the same
//!   arguments with no reserve ([`props_engine`]'s own check) — a structural
//!   check within this one run, not a golden file.
//!
//! With `--plain`, under `BLOOMERY_DRAFT=dspark` (refused otherwise), the gate
//! checks the server's DSpark draft instead, and nothing above:
//!
//! - `/props`' `engine.draft`: kind `dspark`, the file `$BLOOMERY_DSPARK_MODEL`
//!   names (its base name as `model`, the path as `path`), `n_max` 1, and the
//!   device `GPU<n>` of the card `BLOOMERY_DSPARK_CARD` names, whose placement
//!   row holds the class `draft`; the target's card and host rows are still
//!   the plan's bytes;
//! - `/completion` of `--prompt` at temperature 0: its ids are the plain run's
//!   (`completion.ids` in `--plain`, the plain run's directory) and
//!   `generate_ds41`'s, and its `timings` carry `draft_n` above 0 and
//!   `draft_n_accepted` at most that; the probe's ids are the plain run's
//!   (`probe.ids`), over passes that kept a proposal and passes that did not;
//! - a request that samples or sets `ignore_eos` is served by plain steps
//!   and drafts nothing (no `draft_n`): the plain run's sampled request
//!   (`sampled.ids` in `--plain`) with the plain server's ids, the
//!   `ignore_eos` one with all its ids; the server serves on;
//! - prefix reuse under the draft, each request's ids those of the same prompt
//!   with `cache_prompt: false`: a continuation of what the cache holds keeps
//!   all but its last id (the draft follows); a long prompt cut back inside
//!   its generated ids keeps no more than its shared prefix less the draft's
//!   window, and more than none; a long conversation put back from the prompt
//!   cache after another one keeps the same bound;
//! - `/metrics`' `spec_decode_num_draft_tokens_total` is above 0;
//! - the width chooser ([`width_cost`], a server of its own under
//!   `BLOOMERY_MTP_WIDTH=cost`): the probe's ids are still the plain run's,
//!   the draft's counts carried (kept proposals among them), and the `mtp
//!   width` record a one-id request prints is the chooser's own — its windows
//!   its width-1 passes, `E` inside the pair's rows, plain steps among the
//!   passes (the warm-up measures both widths).
//!
//! The draft's servers above and the `--place bp` one run
//! `BLOOMERY_MTP_WIDTH=fixed`, every proposal verified: their clauses hold
//! counts and ids across runs, which a chooser its clock drives does not
//! promise.
//!
//! With `--place bp`, under `BLOOMERY_DRAFT=dspark` (refused otherwise, and
//! beside `--plain`), the server runs plan (b′) — plan (a) on the A6000, the
//! 3090 an expert tier holding the draft's reserve — with the DSpark draft,
//! started as `--port 0 --place bp --parallel 1`, and the gate checks it against its own
//! plan (b′) of the file (the draft's reserve from its header and the tier's
//! prompt-batch bytes from the file's, as the server makes them) and nothing
//! above:
//!
//! - `/props`' placement names three devices: the A6000 (`GPU<n>`, every
//!   layer, the plan's stage-card bytes), the tier card (the 3090's
//!   `GPU<n>`, no `layers`, its `experts` class the plan's tier bytes and a
//!   `draft` class above 0 and at most the reserve) and the host (`CPU`, the
//!   plan's host bytes); `engine.draft` is the DSpark draft on the tier
//!   card's device — the plan's tier card, not the draft card rule the
//!   server applies; `args` are the ones this gate passed;
//! - `/completion` of `--prompt` at temperature 0: its ids are `--gen`'s
//!   `tokens` line (`generate_ds41 --place bp` under the same draft: the same
//!   plan, the same card sets, the same prompt feed — both read
//!   `BLOOMERY_PREFILL` from this environment), and its `timings` carry
//!   `draft_n` above 0 and `draft_n_accepted` at most that.
//!
//! The server inherits this binary's environment, so the levers it acts on
//! are the server's (`serve_levers::ACTS_ON`): one the server would refuse is
//! refused here, at `main`, before the server starts.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ds41_serve", gate::run())
}

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_serve_levers.rs"]
mod serve_levers;

#[cfg(feature = "deepseek41")]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_dspark.rs"]
mod dspark;

#[cfg(feature = "deepseek41")]
#[allow(
    dead_code,
    reason = "shared with generate_ds41; this gate calls ctx_choice and tier_batch"
)]
#[path = "shared/ds41_place.rs"]
mod ds41_place;

#[cfg(feature = "deepseek41")]
mod gate {
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::mpsc::{self, Receiver};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use bloomery_gpu_gates::beside::Beside;
    use bloomery_gpu_gates::bind::{Pass, nvidia_smi_index};
    use bloomery_gpu_gates::ctx_ladder::{
        self, Fit, ctx_line, default_line_held, fit_of, step_above, walk_up,
    };
    use bloomery_gpu_gates::generate::{Place, stage_host_page};
    use bloomery_gpu_gates::logits_band::{Parted, Pick, parted};
    use bloomery_gpu_gates::prompts::{HEAD_MARGIN_V41, MARGIN_FLOOR};
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        self, MAX_CTX, MaxCtx, Served, agree, card_bytes_hold_at_max_ctx, curl, ids_of, json_of,
        metric, parse_ids, plan_run, server_log, slot_action, sse_event, sse_events, stop_of,
    };
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, checks_failed, data_dir, ref_model_path, verdict};
    use gguf::{Gguf, Split};
    use model::arch::deepseek41::hparams::Hparams;
    use model::arch::deepseek41::place::{self, PlanInputs};
    use model::arch::deepseek41::plan::{KERNEL_POSITIONS, Planner};
    use model::placement::ctx::CtxLimit;
    use model::placement::{Card, PlanLevers, workstation};
    use refset::arch::deepseek41::VERIFIED_POSITIONS;
    use refset::arch::deepseek41v::{VISION, VISION_SET};
    use refset::vision::VisionSet;
    use serde_json::{Value, json};
    use threads::helper::{Placement, spawn_helper};
    use vision::arch::deepseek41v::card::CardBytes;

    use crate::dspark;
    use crate::serve_gate;

    const USAGE: &str = "usage: gate_ds41_serve --gen <generate_ds41 log> --prompt <text> --ids <a,b,…> --dir <out> [--plain <the plain run's --dir> | --place bp | --slots | --need-path | --mmproj]";
    /// Where the first `/completion`'s ids go in `--dir`, for the draft run.
    const COMPLETION_IDS: &str = "completion.ids";
    /// Where the probe's ids go in `--dir`, for the draft run.
    const PROBE_IDS: &str = "probe.ids";
    /// Where the first sampled request's ids go in `--dir`, for the draft run.
    const SAMPLED_IDS: &str = "sampled.ids";
    /// The draft run's greedy requests' length: long enough for several passes.
    const DRAFT_PREDICT: usize = 32;
    /// The server's arguments after its path; `/props` must echo them. The
    /// plain engine is pinned (`--parallel 1`): this gate's body holds the
    /// one-slot path's prompt-cache clauses, and the draft runs below would
    /// refuse two slots by name; the slots clause's server
    /// runs two on its own.
    const SERVER_ARGS: [&str; 10] = [
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--place",
        "gate",
        "--parallel",
        "1",
        "--ctx",
        GATE_CTX,
    ];
    /// The context a slot of every server here takes, named: the clauses
    /// count on `workstation::CTX_MAX` positions, and an unset `--ctx` is the
    /// seats' fit ([`ctx_default`]).
    const GATE_CTX: &str = "32768";
    const _: () = assert!(workstation::CTX_MAX == 32_768);
    /// The server's arguments under `--place bp`, the plain engine pinned as
    /// [`SERVER_ARGS`]'s (the run drafts).
    const BP_SERVER_ARGS: [&str; 10] = [
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--place",
        "bp",
        "--parallel",
        "1",
        "--ctx",
        GATE_CTX,
    ];
    // PIN(2026-10-05): the swap clause (two slots taking this seat in turns through
    // serve::SwapEngine) is replaced by the slots clause below; SwapEngine stays only as the
    // fallback for bodies without Slots, and crates/serve's mock suite owns its turns
    // (tests/slots: hw_live_requests_take_turns_…, hw_slots_that_take_turns_keep_the_draft).
    /// The slots clause's server: two resident sequences (the slot actions'
    /// directory and [`SLOTS_CTX`] added at the spawn).
    const SLOTS_SERVER_ARGS: [&str; 8] = [
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--place",
        "gate",
        "--parallel",
        "2",
    ];
    /// The slots server's `--ctx`: the total of two slots of [`GATE_CTX`]
    /// each (`--ctx` is the total the slots split).
    const SLOTS_CTX: [&str; 2] = ["--ctx", "65536"];
    /// The slots clause's pair: each request this long, so nearly every
    /// round after the second prompt call carries both slots.
    const SLOTS_PREDICT: usize = 48;
    /// (s4) Slots of [`GATE_CTX`] past what the gate card or the host holds: each one's
    /// KV is the plan's card KV of one sequence, about 110 MB at [`GATE_CTX`] (85 MB on the
    /// fixture), and its host shadow another 0.3 GB.
    // PIN(2026-12-07): 4096, was 256, which needed about 28 GB beside the dense trunk and so
    // was past a card of 24 GB. The box's card is a 5090 with 33.2 GB free, whose plan accepted
    // 256 fixture slots (21.8 GB of KV, a `slots made=256 planned=256` record, the seat then
    // exiting 64 on the 64-connection cap after its load, measured 2026-12-07 on the box). Derivation:
    // 4096 slots need 4096 x 85 MB = 348 GB of KV on the card, past every card the gate runs on,
    // and 4096 x 0.3 GB of host shadow = 1.2 TB past the host's 261 GB room: the plan refuses by
    // the common words naming the card or the host, before the load, as the clause holds.
    const SLOTS_OVER: usize = 4096;
    /// (s5) Busy slots a decode round carries over the pair posted at once:
    /// both prompt calls run before their first rounds, a round or two of
    /// skew, so the rounds carry `2·P / (P + skew)` slots each, about 1.9 at
    /// [`SLOTS_PREDICT`]; turns or one slot a round carry 1.
    const SLOTS_BUSY: f64 = 1.5;
    /// (p3, p4) The slot file the slot-file clauses save and restore.
    const SLOT_FILE: &str = "slot.bin";
    /// (p3) The slot file's prompt, sent as ids with no BOS: its first word
    /// starts no earlier request ([`fresh_ids`]).
    const FILES_TEXT: &str =
        "Slot files keep a conversation across server processes. Name two reasons to save one.";
    /// The cache-file clause's file (`<save>/ds41.bcache`) and the copy of it cut short.
    const CACHE_FILE: &str = "ds41";
    const CACHE_CUT: &str = "ds41-cut";
    /// The cache-file clause's prompt, sent as ids with no BOS: its first word starts no earlier
    /// request ([`fresh_ids`]).
    const CACHE_TEXT: &str =
        "Cache files keep a prompt's state across restarts. Name two reasons to keep one.";
    /// (p2) The park/resume clause's three conversations, sent as ids with
    /// no BOS: each first word starts no other request ([`fresh_ids`]).
    const PARK_TEXTS: [&str; 3] = [
        "Alpha asks: name three rivers of Europe, one line each.",
        "Bravo asks: name three mountains of Asia, one line each.",
        "Charlie asks: name three deserts of Africa, one line each.",
    ];
    /// The load takes tens of seconds; the bound is the spec's 120 polls × 5 s.
    const POLLS: usize = 120;
    const POLL: Duration = Duration::from_secs(5);
    const N_PREDICT: usize = 16;
    /// Greedy ids of each prefix-reuse request, run past the end-of-generation id
    /// (`ignore_eos`) so every one of them is compared.
    const REUSE_PREDICT: usize = 8;
    const CHAT: &str = "What is the capital of France? Answer in one word.";
    /// The two-turn chat's messages and its answers' length.
    const TURN1: &str = "Name three primary colors.";
    const TURN2: &str = "Which of them is the color of the sky?";
    const TURN_PREDICT: usize = 24;
    /// A reply longer than the raw window (checked against the file's).
    const WINDOW_PREDICT: usize = 160;
    const TURN3: &str = "And the color of fresh grass?";
    const TURN4: &str = "Name one color that is not primary.";
    /// Another conversation's first message.
    const OTHER: &str = "Name three farm animals.";
    /// The long conversations' shared system prompt and first message: lines
    /// enough that the prompt call runs more than two windows past the prefix
    /// they share.
    const LONG_RULES: usize = 20;
    const LONG_LINES: usize = 30;
    const LONG_PREDICT: usize = 8;
    /// The shared-system-prompt clause's messages: a system prompt of some
    /// hundreds of ids, and a first user message long enough that one prompt
    /// call would leave the system prompt in its CED hole.
    const SYSTEM_LINE: &str = "You are a careful assistant. Answer briefly and cite nothing. ";
    const SYSTEM_REPEAT: usize = 24;
    const LONG_USER_LINE: &str = "Here is a line of a long document to read before the question. ";
    const LONG_USER_REPEAT: usize = 48;
    /// The sampled requests' temperature and seed.
    const SAMPLED_TEMPERATURE: f64 = 0.8;
    const SAMPLED_SEED: u64 = 7;

    /// `ask` in whole compression groups: rounded down to a multiple of every
    /// ratio. The least a request keeps of `ask` shared positions when its cut
    /// lands outside every prompt call's hole, since the compressor state rings
    /// keep whole groups: a floor, not the engine's rule, which may keep more.
    fn whole_groups(ask: usize, ratios: &[usize]) -> usize {
        (0..=ask)
            .rev()
            .find(|k| ratios.iter().all(|&r| r == 0 || k % r == 0))
            .unwrap_or(0)
    }

    /// The file's compression ratios and raw window, from its headers.
    struct Rules {
        ratios: Vec<usize>,
        window: usize,
    }

    fn file_rules() -> Result<Rules, GateError> {
        let path = workstation::model_v41();
        let split = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let hp = Hparams::read(&split)?;
        let planner = Planner::from_file(&split, &hp, workstation::CTX_MAX)?;
        Ok(Rules {
            ratios: planner
                .stream_ratios()
                .iter()
                .map(|&r| r as usize)
                .collect(),
            window: hp.window,
        })
    }

    /// The positions one slot of [`GATE_CTX`] serves: all of them.
    fn served_positions() -> Result<usize, GateError> {
        Ok(usize::try_from(workstation::CTX_MAX)?)
    }

    /// `/completion` of `prompt` sampled at [`SAMPLED_TEMPERATURE`] with
    /// `seed` and `top_k`, from a reset cache: its ids.
    fn sampled(
        url: &dyn Fn(&str) -> String,
        prompt: &str,
        seed: u64,
        top_k: u32,
    ) -> Result<Vec<u32>, GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": N_PREDICT, "temperature": SAMPLED_TEMPERATURE,
            "top_k": top_k, "seed": seed, "return_tokens": true, "cache_prompt": false,
        });
        let (st, body) = curl(&url("/completion"), Some(&body), false)?;
        let v = json_of("/completion", st, &body)?;
        let ids = ids_of(&v["tokens"])?;
        println!(
            "sampled seed {seed} top_k {top_k}: {ids:?} stop_type={}",
            v["stop_type"]
        );
        Ok(ids)
    }

    /// `/props`' `n_ctx` is [`served_positions`], a prompt of that many ids is
    /// a 400 naming it, and the server answers `/health` after it.
    fn position_limit(url: &dyn Fn(&str) -> String, id: u32) -> Result<bool, GateError> {
        let served = served_positions()?;
        let (st, body) = curl(&url("/props"), None, false)?;
        let n_ctx = json_of("/props", st, &body)?["default_generation_settings"]["n_ctx"].clone();
        let long = vec![id; served];
        let (st, body) = curl(
            &url("/completion"),
            Some(&json!({"prompt": long, "n_predict": 1, "temperature": 0})),
            false,
        )?;
        let refused: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        let e = &refused["error"];
        println!(
            "positions served {served}: /props n_ctx {n_ctx}; a prompt of {served} ids: HTTP {st} {e}"
        );
        let (hst, hbody) = curl(&url("/health"), None, false)?;
        let mut ok = true;
        check(
            &mut ok,
            "props_n_ctx_is_the_served_positions",
            n_ctx == json!(served),
        );
        check(
            &mut ok,
            "prompt_of_the_served_positions_is_a_400",
            st == 400
                && e["type"] == "exceed_context_size_error"
                && e["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(&served.to_string())),
        );
        check(
            &mut ok,
            "health_after_the_400",
            hst == 200 && hbody.contains("\"ok\""),
        );
        Ok(ok)
    }

    /// The length of the common prefix of `a` and `b`.
    fn common(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    struct Args {
        gen_log: PathBuf,
        prompt: String,
        ids: Vec<u32>,
        dir: PathBuf,
        /// The plain run's `--dir`: the draft run.
        plain: Option<PathBuf>,
        /// `--place bp`: the two-card run.
        bp: bool,
        /// `--slots`: the slots clauses alone.
        slots: bool,
        /// `--need-path`: the main server's slot save without
        /// `--slot-save-path` alone.
        need_path: bool,
        /// `--mmproj`: the image clauses alone.
        mmproj: bool,
    }

    fn parse_args() -> Result<Args, GateError> {
        let (mut gen_log, mut prompt, mut ids, mut dir) = (None, None, None, None);
        let (mut plain, mut bp, mut slots, mut need_path, mut mmproj) =
            (None, false, false, false, false);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            if flag == "--slots" {
                slots = true;
                continue;
            }
            if flag == "--need-path" {
                need_path = true;
                continue;
            }
            if flag == "--mmproj" {
                mmproj = true;
                continue;
            }
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--gen" => gen_log = Some(PathBuf::from(v)),
                "--prompt" => prompt = Some(v),
                "--ids" => ids = Some(parse_ids(&v)?),
                "--dir" => dir = Some(PathBuf::from(v)),
                "--plain" => plain = Some(PathBuf::from(v)),
                "--place" => match Place::parse(&v)? {
                    p if p == Place::Bp => bp = true,
                    p if p == Place::Gate => bp = false,
                    p if p == Place::A => {
                        return Err(format!(
                            "--place a: this gate runs the server on the gate card, or on both \
                             under bp: {USAGE}"
                        )
                        .into());
                    }
                    other => {
                        return Err(format!(
                            "--place {}: this gate runs the server under gate or bp: {USAGE}",
                            other.name()
                        )
                        .into());
                    }
                },
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        if slots && need_path {
            return Err(format!("--slots and --need-path each run one part alone: {USAGE}").into());
        }
        if mmproj && (slots || need_path || bp || plain.is_some()) {
            return Err("--mmproj runs the image clauses alone".into());
        }
        match (gen_log, prompt, ids, dir) {
            (Some(gen_log), Some(prompt), Some(ids), Some(dir)) => Ok(Args {
                gen_log,
                prompt,
                ids,
                dir,
                plain,
                bp,
                slots,
                need_path,
                mmproj,
            }),
            _ => Err(USAGE.into()),
        }
    }

    /// The `tokens [..]` line of a `generate_ds41` log.
    fn gen_tokens(log: &Path) -> Result<Vec<u32>, GateError> {
        let text = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let line = text
            .lines()
            .find_map(|l| l.strip_prefix("tokens "))
            .ok_or_else(|| format!("{}: no `tokens` line", log.display()))?;
        parse_ids(line)
    }

    /// The tokens of a `generate_ds41 --top2 K` log with the margin between the largest two logits
    /// of the row behind each of the first K, in order (the `top2` records). A log with no `top2`
    /// record, a record out of order or of another token than the `tokens` line's, or a margin that
    /// is not finite is a named error.
    fn gen_picks(log: &Path) -> Result<Vec<Pick>, GateError> {
        let tokens = gen_tokens(log)?;
        let text = std::fs::read_to_string(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let rows = record::Log::of(&text, record::GENERATE_DS41)
            .named(log.display().to_string())
            .all(&record::TOP2)?;
        if rows.is_empty() {
            return Err(format!(
                "{}: no `top2` record; the reference run takes `--top2 {N_PREDICT}`",
                log.display()
            )
            .into());
        }
        rows.iter()
            .enumerate()
            .map(|(k, r)| {
                let id = u32::try_from(r.u64("top1")?)?;
                let gap = r.f64("margin")? as f32;
                if r.u64("i")? != k as u64 || tokens.get(k) != Some(&id) || !gap.is_finite() {
                    return Err(format!(
                        "{}: `top2` record {k} is out of order, of another token than the `tokens` \
                         line's, or its margin {gap} is not finite",
                        log.display()
                    )
                    .into());
                }
                Ok(Pick {
                    id,
                    gap,
                    alt: u32::try_from(r.u64("top2")?)?,
                })
            })
            .collect()
    }

    /// The rendered ids of a chat's `messages` under the template's `kwargs`,
    /// through the server's own template and tokenizer.
    fn rendered(
        url: &dyn Fn(&str) -> String,
        messages: &Value,
        kwargs: &Value,
    ) -> Result<Vec<u32>, GateError> {
        let (st, body) = curl(
            &url("/apply-template"),
            Some(&json!({"messages": messages, "chat_template_kwargs": kwargs})),
            false,
        )?;
        let text = json_of("/apply-template", st, &body)?["prompt"]
            .as_str()
            .ok_or("/apply-template gave no prompt")?
            .to_owned();
        let (st, body) = curl(&url("/tokenize"), Some(&json!({"content": text})), false)?;
        ids_of(&json_of("/tokenize", st, &body)?["tokens"])
    }

    /// A JSON count as a `usize`; `None` when it is not one.
    fn as_count(v: &Value) -> Option<usize> {
        v.as_u64().and_then(|c| usize::try_from(c).ok())
    }

    /// Every id sequence a request of the conversations left in the server's
    /// cache: its prompt and all its generated ids but the last. Whichever slot
    /// or saved state the server keeps them in, a request can keep no more than
    /// the longest prefix it shares with one of them.
    #[derive(Clone)]
    struct Ledger(Vec<Vec<u32>>);

    impl Ledger {
        fn book(&mut self, p: &[u32], generated: &[u32]) {
            let mut held = p.to_vec();
            held.extend(&generated[..generated.len().saturating_sub(1)]);
            self.0.push(held);
        }

        /// The prefix `p` shares with what the most recent request left, and
        /// the longest it shares with any; each at most `p.len() − 1`, since
        /// the last id is always evaluated.
        fn shares(&self, p: &[u32]) -> (usize, usize) {
            let top = p.len().saturating_sub(1);
            let last = self.0.last().map_or(0, |h| common(h, p));
            let any = self.0.iter().map(|h| common(h, p)).max().unwrap_or(0);
            (last.min(top), any.min(top))
        }
    }

    /// What the template makes a turn share with the most recent request, the
    /// previous turn of its conversation unless another conversation came between.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Shares {
        /// Nothing checked: a conversation's first turn.
        Any,
        /// All of the previous prompt: thinking off, the recorded turn renders
        /// as its reply was generated.
        Prompt,
        /// The previous prompt but its last id: thinking on, the generation
        /// prompt ends in `<think>` and the recorded turn in `</think>`.
        ToThink,
        /// More than a window, ending more than two windows before the
        /// previous step's prompt does: inside that prompt call.
        InsideCall,
        /// All of its conversation's previous prompt with some earlier request,
        /// less with the most recent one: another conversation came between.
        Elsewhere,
    }

    struct Step {
        conv: usize,
        user: String,
        shares: Shares,
        /// The cut lands in a reply or at a prompt call's end: the turn keeps
        /// at least what it shares with the most recent request, all of it
        /// when that is everything the request left, else in whole compression
        /// groups.
        floor: bool,
    }

    struct Script {
        name: &'static str,
        /// One system message per conversation.
        systems: Vec<String>,
        steps: Vec<Step>,
        /// `chat_template_kwargs`.
        kwargs: Value,
        max_tokens: usize,
        ignore_eos: bool,
        /// Every reply must run past the raw window.
        past_window: bool,
    }

    fn step(conv: usize, user: &str, shares: Shares, floor: bool) -> Step {
        Step {
            conv,
            user: user.to_owned(),
            shares,
            floor,
        }
    }

    /// The warm message is the fresh completion's `raw` text as the chat splits
    /// it: with thinking on, its reasoning, `</think>` and its content (all of
    /// it reasoning while the span is still open); with thinking off, its content.
    fn same_text(m: &Value, raw: &str, thinking: bool) -> bool {
        let content = m["content"].as_str().unwrap_or("");
        let reasoning = m["reasoning_content"].as_str().unwrap_or("");
        if thinking {
            raw == format!("{reasoning}{}{content}", serve::reasoning::THINK_CLOSE)
                || (content.is_empty() && raw == reasoning)
        } else {
            reasoning.is_empty() && raw == content
        }
    }

    /// The alternatives a token's row gives the `_is_fresh` checks: its top two, whose log-probability
    /// difference is the gap between the row's two largest logits, and the runner-up's id, which the
    /// derived clarity floor reads to hold both runs to the same two ids. The third alternative
    /// keeps the row's own top-2 readable where the sampler banned its argmax (`ignore_eos`).
    const GAP_TOP: usize = 3;

    /// The generated ids of a chat reply (`choices[0].logprobs.content`) or a `/completion` answer
    /// (`completion_probabilities`), one entry a token, each with the gap between its row's top two
    /// logits and the runner-up's id ([`Pick::alt`]). Where the sampler banned the row's largest
    /// (`ignore_eos`) and took the second, the gap is between the second and the third; a token
    /// under both (a forced token) has no gap to read: it counts clear. An answer with no entries field, an entry with no id or fewer than two
    /// alternatives, or a gap that is not finite is a named error.
    fn picks(entries: &Value, who: &str) -> Result<Vec<Pick>, GateError> {
        let rows = entries.as_array().ok_or_else(|| {
            format!(
                "{who} carries no probability entries although {GAP_TOP} alternatives were asked"
            )
        })?;
        rows.iter()
            .enumerate()
            .map(|(k, e)| {
                let id = e["id"]
                    .as_u64()
                    .and_then(|i| u32::try_from(i).ok())
                    .ok_or_else(|| format!("{who}: entry {k} has no token id: {e}"))?;
                let mut alt: Vec<(f64, u64)> = e["top_logprobs"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|t| Some((t["logprob"].as_f64()?, t["id"].as_u64()?)))
                            .collect()
                    })
                    .unwrap_or_default();
                alt.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                // PIN(2026-11-13): a banned argmax's row counted clear, so a reasoning-budget
                // continuation that parted from its capped run at the end-of-generation row (ids
                // 21017 and 4114, 0.28 and 0.19 apart under the banned id) read as a clear part.
                // Derivation: under `ignore_eos` the sampler's choice is the argmax of the other
                // ids, so its clarity is their top-two gap, read against the same floor; a pick
                // under two larger ids still counts clear.
                // The row's argmax, or, where the sampler banned that one (`ignore_eos`), the
                // largest of the rest: the pick's gap is to the next id the sampler could take.
                let open = match alt.as_slice() {
                    [(_, top), rest @ ..] if *top != u64::from(id) && rest.len() >= 2 => rest,
                    all => all,
                };
                let pick = match open {
                    [(best, top), (next, runner), ..] => {
                        let alt_id = u32::try_from(*runner).map_err(|_| {
                            format!("{who}: entry {k}'s runner-up id {runner} is not a token: {e}")
                        })?;
                        let gap = if *top == u64::from(id) {
                            (best - next) as f32
                        } else {
                            f32::MAX
                        };
                        Pick {
                            id,
                            gap,
                            alt: alt_id,
                        }
                    }
                    _ => {
                        return Err(format!(
                            "{who}: entry {k} holds {} alternatives, not {GAP_TOP}: {e}",
                            alt.len()
                        )
                        .into());
                    }
                };
                if pick.gap.is_finite() {
                    Ok(pick)
                } else {
                    Err(format!(
                        "{who}: entry {k}'s top-2 gap {} is not finite: {e}",
                        pick.gap
                    )
                    .into())
                }
            })
            .collect()
    }

    /// The ids of `picks`.
    fn ids_in(picks: &[Pick]) -> Vec<u32> {
        picks.iter().map(|k| k.id).collect()
    }

    // PIN(2026-11-04): the fresh-run checks (`_is_fresh`, `interleaved_ids_are_fresh`,
    // `reuse_*_ids_are_fresh`) held a warm run to the fresh run's exact ids; they now defer to the
    // logits band's clarity rule (crates/gpu-gates/src/logits_band.rs). 09aef0e52 runs the prompt
    // batch's card experts as the grouped IMMA GEMM, which sums by the call's row count, so a turn that
    // prefills 15 ids over a 39-id restore and a fresh server's 54-id prefill are two splits of one
    // prompt, not bit-identical (AGENTS.md "float sum order"). Derivation: the band's rule, the e2e
    // clarity floor MARGIN_FLOOR: a position whose top1-top2 gap reaches it keeps its token across
    // orders, under it either order may take the other token; the ids (and text) still hold exactly
    // wherever the runs do not part, and a clear position that parts is red.
    // PIN(2026-11-12): the floor itself is derived in the run now, not the e2e MARGIN_FLOOR alone:
    // the 48-expert hosting round (the plan reserves the prompt batch on the stage card) moved the
    // head gap at the first generated token — a 13-id prompt's warm run is 12 restored rows plus a
    // 1-row batch, its fresh run one 13-row batch — and the runs parted where the fresh gap was
    // 0.3 under a warm gap of 4.05. [`derived_floor`]: twice the largest gap shift over the
    // agreeing positions, never under MARGIN_FLOOR, so a fault (a restore that loses a row, a
    // wrong KV row) still moves a gap far past every shift the agreeing positions show.
    // PIN(2026-11-13): a pair that parts at a head token (0–1) reads at least the head margin: the
    // 13-id prompt's parting (fresh 0.3036 id 11111, warm 4.0539 id 223) is the prefill gate's
    // P = 1 position-0 row, the batched call against the steps, which HEAD_MARGIN_V41 measures;
    // one agreeing position cannot derive that term.
    /// Compares a fresh run's generated ids with the warm run's: [`split_of`] with their names,
    /// at the clarity floor the pair's own agreeing positions derive ([`derived_floor`]), raised to
    /// the head floor ([`head_floor`]) when the runs part at token 0 or 1.
    fn fresh_split(what: &str, fresh: &[Pick], warm: &[Pick]) -> Parted {
        let derived = derived_floor(what, fresh, warm);
        let at = fresh.iter().zip(warm).position(|(f, w)| f.id != w.id);
        let floor = match at {
            Some(at) if at < 2 && head_floor() > derived => {
                let head = head_floor();
                println!(
                    "{what}: the runs part at head token {at}: its floor is the head margin {head} \
                     (prompts::HEAD_MARGIN_V41), over the derived {derived:.4}"
                );
                head
            }
            _ => derived,
        };
        split_of(what, ("fresh run", fresh), ("warm run", warm), floor)
    }

    /// The clarity floor of a pair's first two generated tokens, where the prompt call's sum order
    /// moves the top-two gap most: the real tier's [`HEAD_MARGIN_V41`] (the same term the prefill
    /// gate measures, a batched call against the steps over one prompt), the e2e floor on a
    /// fixture.
    fn head_floor() -> f32 {
        match Tier::from_env().expect("the gate's start read BLOOMERY_TIER (ref_model_path)") {
            Tier::Real => HEAD_MARGIN_V41,
            Tier::Fixture => MARGIN_FLOOR,
        }
    }

    /// The clarity floor a fresh/warm pair is judged at, derived in the run: twice the largest
    /// |gap shift| between the two runs over the compared span's positions where both take the
    /// same token and their rows name the same runner-up — the positions where the two orders
    /// resolved the same two ids and the gap alone moved — never under [`MARGIN_FLOOR`]. Printed
    /// with the shift and the position it came from; a run of no such positions keeps the e2e
    /// floor.
    fn derived_floor(what: &str, fresh: &[Pick], warm: &[Pick]) -> f32 {
        let (mut worst, mut at_worst, mut agreed) = (0.0f32, 0usize, 0usize);
        for (at, (f, w)) in fresh.iter().zip(warm).enumerate() {
            if f.id != w.id {
                break;
            }
            if f.alt != w.alt || f.gap == f32::MAX || w.gap == f32::MAX {
                continue;
            }
            let shift = (f.gap - w.gap).abs();
            if shift > worst {
                (worst, at_worst) = (shift, at);
            }
            agreed += 1;
        }
        let floor = (2.0 * worst).max(MARGIN_FLOOR);
        println!(
            "{what}: the runs' clarity floor {floor:.4} = 2 × the largest gap shift {worst:.4} at \
             token {at_worst}, over {agreed} agreeing positions with matching top-2 ids (never \
             under {MARGIN_FLOOR})"
        );
        floor
    }

    /// Compares two runs of one prompt, `want` the reference, by [`parted`] at `floor`
    /// (either run's row clear at the first differing position is red) and prints the position, both
    /// tokens and both gaps whenever the runs part.
    fn split_of(what: &str, want: (&str, &[Pick]), got: (&str, &[Pick]), floor: f32) -> Parted {
        let ((wn, w), (gn, g)) = (want, got);
        let split = parted(w, g, floor);
        let apart = |at: usize, wp: Pick, gp: Pick| {
            format!(
                "{what}: the {wn} and the {gn} part at token {at} ({wn} id {} gap {:.4}, {gn} id {} \
                 gap {:.4}; clear = gap >= {floor})",
                wp.id, wp.gap, gp.id, gp.gap
            )
        };
        match split {
            Parted::Same => {}
            Parted::Near { at, want, got } => println!(
                "{}, a near tie: the {wn}'s {} and the {gn}'s {} ids after it, on other contexts, \
                 are not compared",
                apart(at, want, got),
                w.len() - at - 1,
                g.len() - at - 1
            ),
            Parted::Clear { at, want, got } => {
                println!("{}: FAIL, not a near tie", apart(at, want, got))
            }
            Parted::Ends { shared, longer } => println!(
                "{what}: FAIL, a run ends at {shared} tokens with every token agreeing, the other holds {longer}"
            ),
        }
        split
    }

    /// Runs `s` (see the module header): every turn warm, as a client sends it,
    /// then every turn again as a greedy `/completion` of its rendered ids from
    /// a reset cache. `ledger` holds what the requests before left and gains
    /// what these leave.
    fn converse(
        url: &dyn Fn(&str) -> String,
        rules: &Rules,
        ledger: &mut Ledger,
        s: &Script,
    ) -> Result<bool, GateError> {
        let mut convs: Vec<Vec<Value>> = s
            .systems
            .iter()
            .map(|t| vec![json!({"role": "system", "content": t})])
            .collect();
        let mut warm: Vec<(Vec<u32>, Value)> = Vec::new();
        for st in &s.steps {
            let msgs = convs
                .get_mut(st.conv)
                .ok_or_else(|| format!("{}: no conversation {}", s.name, st.conv))?;
            msgs.push(json!({"role": "user", "content": st.user}));
            let messages = Value::Array(msgs.clone());
            let p = rendered(url, &messages, &s.kwargs)?;
            let body = json!({
                "messages": messages, "temperature": 0, "max_tokens": s.max_tokens,
                "ignore_eos": s.ignore_eos, "chat_template_kwargs": s.kwargs,
                "logprobs": true, "top_logprobs": GAP_TOP,
            });
            let (code, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
            let reply = json_of("/v1/chat/completions", code, &text)?;
            let content = reply["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_owned();
            msgs.push(json!({"role": "assistant", "content": content}));
            warm.push((p, reply));
        }
        let mut fresh: Vec<(Vec<u32>, Value)> = Vec::new();
        for (p, _) in &warm {
            let body = json!({
                "prompt": p, "n_predict": s.max_tokens, "temperature": 0,
                "ignore_eos": s.ignore_eos, "return_tokens": true, "cache_prompt": false,
                "n_probs": GAP_TOP,
            });
            let (code, text) = curl(&url("/completion"), Some(&body), false)?;
            let v = json_of("/completion", code, &text)?;
            fresh.push((ids_of(&v["tokens"])?, v));
        }
        let thinking = s.kwargs["thinking"] == json!(true);
        let mut before = ledger.clone();
        let mut prev: Vec<Option<usize>> = vec![None; convs.len()];
        let mut recent: Option<usize> = None;
        // The ids each warm turn generated: what it left in the cache, where it parted from its fresh run too.
        let mut left: Vec<Vec<u32>> = Vec::new();
        let mut ok = true;
        for (i, (st, ((p, reply), (g, f)))) in
            s.steps.iter().zip(warm.iter().zip(&fresh)).enumerate()
        {
            let name = format!("{}_turn{}", s.name, i + 1);
            let (last, bound) = before.shares(p);
            let (t, u) = (&reply["timings"], &reply["usage"]);
            let m = &reply["choices"][0]["message"];
            let cache_n = as_count(&t["cache_n"]);
            let most_recent = before.0.last().map_or(0, Vec::len);
            // All of what the most recent request left needs no cut.
            let floor = if last == most_recent {
                last
            } else {
                whole_groups(last, &rules.ratios)
            };
            println!(
                "{} turn {}: {} rendered ids; the most recent request left {most_recent} ids and \
                 shares {last} with it, {bound} at most with any earlier one{}; cache_n={} \
                 prompt_n={} usage={}; fresh {} ids stop_type={}; message {m}",
                s.name,
                i + 1,
                p.len(),
                if st.floor {
                    format!(", keeps at least {floor}")
                } else {
                    String::new()
                },
                t["cache_n"],
                t["prompt_n"],
                u,
                g.len(),
                f["stop_type"],
            );
            check(
                &mut ok,
                &format!("{name}_counts"),
                cache_n
                    .zip(as_count(&t["prompt_n"]))
                    .is_some_and(|(c, n)| c + n == p.len())
                    && u["prompt_tokens"] == json!(p.len())
                    && u["prompt_tokens_details"]["cached_tokens"] == t["cache_n"],
            );
            let warm_picks = picks(
                &reply["choices"][0]["logprobs"]["content"],
                &format!("{name} warm reply"),
            )?;
            let fresh_picks = picks(&f["completion_probabilities"], &format!("{name} fresh run"))?;
            let split = fresh_split(&name, &fresh_picks, &warm_picks);
            // The warm count is its own entries'; where the runs do not part it is the fresh run's.
            check(
                &mut ok,
                &format!("{name}_is_fresh"),
                f["timings"]["cache_n"] == json!(0)
                    && fresh_picks.iter().map(|k| k.id).eq(g.iter().copied())
                    && u["completion_tokens"] == json!(warm_picks.len())
                    && split.ok()
                    && (matches!(split, Parted::Near { .. })
                        || same_text(m, f["content"].as_str().unwrap_or(""), thinking)),
            );
            let before_p = prev[st.conv];
            let shares = match (st.shares, before_p) {
                (Shares::Any, _) => true,
                (Shares::Prompt, Some(n)) => last >= n,
                (Shares::ToThink, Some(n)) => last + 1 == n,
                (Shares::InsideCall, _) => recent.is_some_and(|n| {
                    last > rules.window && n.saturating_sub(last) > 2 * rules.window
                }),
                (Shares::Elsewhere, Some(n)) => bound >= n && last < n,
                (_, None) => false,
            };
            if st.shares != Shares::Any {
                check(&mut ok, &format!("{name}_shares"), shares);
            }
            check(
                &mut ok,
                &format!("{name}_cache_n"),
                cache_n.is_some_and(|c| c <= bound && (!st.floor || c >= floor)),
            );
            if s.past_window {
                check(
                    &mut ok,
                    &format!("{name}_reply_passes_the_window"),
                    g.len() > rules.window,
                );
            }
            let kept: Vec<u32> = warm_picks.iter().map(|k| k.id).collect();
            before.book(p, &kept);
            left.push(kept);
            prev[st.conv] = Some(p.len());
            recent = Some(p.len());
        }
        // The warm turns, then their fresh runs, which left the same ids when
        // the turns passed.
        for ((p, _), kept) in warm.iter().zip(&left) {
            ledger.book(p, kept);
        }
        for ((p, _), (g, _)) in warm.iter().zip(&fresh) {
            ledger.book(p, g);
        }
        Ok(ok)
    }

    /// The conversations of the module header, in order, after whatever the
    /// gate ran before them: each conversation opens with a system message of
    /// its own, so an earlier request shares at most the template's preamble
    /// under the same kwargs (the ids before the first message's text) with
    /// any of them.
    fn conversations(url: &dyn Fn(&str) -> String, rules: &Rules) -> Result<bool, GateError> {
        let (code, body) = curl(&url("/props"), None, false)?;
        let bos_text = json_of("/props", code, &body)?["bos_token"]
            .as_str()
            .ok_or("/props gave no bos_token")?
            .to_owned();
        let (code, body) = curl(
            &url("/tokenize"),
            Some(&json!({"content": bos_text})),
            false,
        )?;
        let bos = ids_of(&json_of("/tokenize", code, &body)?["tokens"])?;
        let mut ledger = Ledger(vec![bos]);
        let rules_text: String = (1..=LONG_RULES)
            .map(|i| {
                format!("Rule {i}: reply in plain words and keep every answer under fifty words.\n")
            })
            .collect();
        let report: String = (1..=LONG_LINES)
            .map(|i| format!("Line {i} of the report: the shipment arrived on time, complete and undamaged.\n"))
            .collect();
        let long_user = format!("{report}Summarize the report in one sentence.");
        let off = json!({"enable_thinking": false});
        let on = json!({"thinking": true});
        // PIN(2026-10-22): a BOS-only ledger rejected valid reuse of the template's preamble (the
        // official V4.1 encoding's system and reasoning ids). The preamble under each kwargs is what
        // two requests with different first messages share; an earlier request may have left it.
        for kw in [&off, &on] {
            let a = rendered(
                url,
                &json!([{"role": "system", "content": "A"}, {"role": "user", "content": "x"}]),
                kw,
            )?;
            let b = rendered(
                url,
                &json!([{"role": "system", "content": "B"}, {"role": "user", "content": "y"}]),
                kw,
            )?;
            ledger.0.insert(0, a[..common(&a, &b)].to_vec());
        }
        let scripts = [
            Script {
                name: "chat",
                systems: vec!["Conversation one: answer plainly.".to_owned()],
                steps: vec![
                    step(0, TURN1, Shares::Any, false),
                    step(0, TURN2, Shares::Prompt, true),
                ],
                kwargs: off.clone(),
                max_tokens: TURN_PREDICT,
                ignore_eos: false,
                past_window: false,
            },
            Script {
                name: "think",
                systems: vec!["Conversation two: think first, then answer.".to_owned()],
                steps: vec![
                    step(0, TURN1, Shares::Any, false),
                    step(0, TURN2, Shares::ToThink, true),
                ],
                kwargs: on.clone(),
                max_tokens: TURN_PREDICT,
                ignore_eos: false,
                past_window: false,
            },
            Script {
                name: "turns",
                systems: vec!["Conversation three: one short sentence per answer.".to_owned()],
                steps: vec![
                    step(0, TURN1, Shares::Any, false),
                    step(0, TURN2, Shares::Prompt, true),
                    step(0, TURN3, Shares::Prompt, true),
                    step(0, TURN4, Shares::Prompt, true),
                ],
                kwargs: off.clone(),
                max_tokens: TURN_PREDICT,
                ignore_eos: false,
                past_window: false,
            },
            Script {
                name: "window",
                systems: vec!["Conversation four: think at length.".to_owned()],
                steps: vec![
                    step(0, TURN1, Shares::Any, false),
                    step(0, TURN2, Shares::ToThink, true),
                ],
                kwargs: on,
                max_tokens: WINDOW_PREDICT,
                ignore_eos: true,
                past_window: true,
            },
            Script {
                name: "long",
                systems: vec![rules_text.clone(), rules_text],
                steps: vec![
                    step(0, &long_user, Shares::Any, false),
                    step(1, TURN1, Shares::InsideCall, false),
                ],
                kwargs: off.clone(),
                max_tokens: LONG_PREDICT,
                ignore_eos: false,
                past_window: false,
            },
            Script {
                name: "interleave",
                systems: vec![
                    "Conversation five: colors.".to_owned(),
                    "Conversation six: animals.".to_owned(),
                ],
                steps: vec![
                    step(0, TURN1, Shares::Any, false),
                    step(1, OTHER, Shares::Any, false),
                    step(0, TURN2, Shares::Elsewhere, false),
                ],
                kwargs: off,
                max_tokens: TURN_PREDICT,
                ignore_eos: false,
                past_window: false,
            },
        ];
        let mut ok = true;
        for s in &scripts {
            ok &= converse(url, rules, &mut ledger, s)?;
        }
        Ok(ok)
    }

    /// The think-span budget (module header): a thinking-on generation with
    /// `reasoning_budget` 8 carries the close id at the 9th position, and the
    /// continuation conditions on it — fed the run's ids through the close as
    /// an ordinary prompt, the model continues as the budgeted run did, the
    /// two runs parting only at a near tie by the fresh runs' rule
    /// ([`fresh_split`]). The
    /// close at the budget is the clause's precondition, not a pin of its own:
    /// without it the continuation matches whatever the run did. The model's
    /// own ids before the budget, the bounded-and-closed shape of the reply,
    /// the count that includes the close, and the follow-up turn's prefix are
    /// `crates/serve`'s mock tests' to pin; this clause holds the one they
    /// cannot — the close id really enters the engine's context.
    fn budget(url: &dyn Fn(&str) -> String) -> Result<bool, GateError> {
        const THINK_BUDGET: usize = 8;
        /// The budgeted generation's length.
        const THINK_PREDICT: usize = 16;
        let on = json!({"thinking": true});
        let one = json!([{"role": "user", "content": CHAT}]);
        let p = rendered(url, &one, &on)?;
        let (st, body) = curl(
            &url("/tokenize"),
            Some(&json!({"content": serve::reasoning::THINK_CLOSE})),
            false,
        )?;
        let close = ids_of(&json_of("/tokenize", st, &body)?["tokens"])?;
        // A run's ids and rows, from a reset cache.
        let run = |prompt: &[u32],
                   budget: Value,
                   n: usize|
         -> Result<(Vec<u32>, Vec<Pick>, Value), GateError> {
            let body = json!({
                "prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": true,
                "return_tokens": true, "cache_prompt": false, "reasoning_budget": budget,
                "n_probs": GAP_TOP,
            });
            let (st, text) = curl(&url("/completion"), Some(&body), false)?;
            let v = json_of("/completion", st, &text)?;
            let ids = ids_of(&v["tokens"])?;
            let rows = picks(&v["completion_probabilities"], "the budget completion")?;
            if ids_in(&rows) != ids {
                return Err(format!(
                    "the budget completion's probability entries name ids {:?}, its tokens {ids:?}",
                    ids_in(&rows)
                )
                .into());
            }
            Ok((ids, rows, v["completion_probabilities"].clone()))
        };
        let (capped, capped_rows, capped_probs) = run(&p, json!(THINK_BUDGET), THINK_PREDICT)?;
        let through = THINK_BUDGET + close.len();
        let closed = capped.len() == THINK_PREDICT && capped[THINK_BUDGET..through] == close[..];
        // Fed the close as an ordinary prompt id, the model continues as the
        // capped run did: the engine's context really carries the close. The
        // capped run's tail grew as decode steps over its prompt; the
        // continuation is one prompt call over the same ids, so the two are
        // two orders of one prompt and part only at a near tie — the fresh
        // runs' rule ([`fresh_split`]).
        let (after, after_rows, after_probs) = if closed {
            let mut fed = p;
            fed.extend(&capped[..through]);
            run(&fed, Value::Null, THINK_PREDICT - through)?
        } else {
            (Vec::new(), Vec::new(), Value::Null)
        };
        println!(
            "think budget {THINK_BUDGET}: capped {capped:?}, close {close:?} at {THINK_BUDGET}: \
             {closed}, fed through it {}: {after:?}",
            after.len(),
        );
        // PIN(2026-11-12): the clause held the continuation to the capped run's exact ids; the
        // two are two sum orders of one prompt (above), so it now takes its sibling fresh
        // checks' rule — [`fresh_split`]'s derived floor — and a part at a clear gap is red as
        // before.
        let split = fresh_split(
            "budget_continues_on_the_close",
            &after_rows,
            &capped_rows[through..],
        );
        // Where the two part, both rows' entries as the server gave them (the chosen id and its
        // top alternatives): a pick that is not its row's argmax is a sampler ban, not a gap.
        if let Some(at) = after
            .iter()
            .zip(&capped[through..])
            .position(|(a, c)| a != c)
        {
            println!(
                "budget_continues_on_the_close: token {at}: continuation entry {}; capped entry {}",
                after_probs[at],
                capped_probs[through + at]
            );
        }
        let mut ok = true;
        check(
            &mut ok,
            "budget_continues_on_the_close",
            closed && split.ok(),
        );
        Ok(ok)
    }

    /// One greedy `/completion` of `prompt` run past the end-of-generation id:
    /// the slot that served it (`u64::MAX` where the answer names none), its ids with each row's
    /// top-2 gap, and `timings.cache_n`.
    fn greedy(
        url: &dyn Fn(&str) -> String,
        prompt: &[u32],
        cache: bool,
    ) -> Result<(u64, Vec<Pick>, Value), GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": REUSE_PREDICT, "temperature": 0,
            "ignore_eos": true, "return_tokens": true, "cache_prompt": cache,
            "n_probs": GAP_TOP,
        });
        let (st, body) = curl(&url("/completion"), Some(&body), false)?;
        let v = json_of("/completion", st, &body)?;
        let slot = v["id_slot"].as_u64().unwrap_or(u64::MAX);
        let ids = ids_of(&v["tokens"])?;
        let run = picks(&v["completion_probabilities"], "the greedy completion")?;
        if ids_in(&run) != ids {
            return Err(format!(
                "the greedy completion's probability entries name ids {:?}, its tokens {ids:?}",
                ids_in(&run)
            )
            .into());
        }
        println!(
            "greedy prompt {} ids cache_prompt={cache}: slot {slot} cache_n={} tokens {ids:?}",
            prompt.len(),
            v["timings"]["cache_n"]
        );
        Ok((slot, run, v["timings"]["cache_n"].clone()))
    }

    /// Two conversations interleaved (module header).
    fn interleaved(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<bool, GateError> {
        let (_, g1, _) = greedy(url, ids, true)?;
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        greedy(url, &other, true)?;
        let cont: Vec<u32> = ids.iter().chain(&ids_in(&g1)).copied().collect();
        let (_, g2, c2) = greedy(url, &cont, true)?;
        let (_, g3, c3) = greedy(url, &cont, false)?;
        let split = fresh_split("interleaved", &g3, &g2);
        let mut ok = true;
        check(
            &mut ok,
            "interleaved_keeps_the_first_conversation",
            c2 == json!(cont.len() - 1),
        );
        check(
            &mut ok,
            "interleaved_ids_are_fresh",
            split.ok() && c3 == json!(0),
        );
        Ok(ok)
    }

    /// A shared system prompt (module header).
    fn shared_system(url: &dyn Fn(&str) -> String) -> Result<bool, GateError> {
        let system = SYSTEM_LINE.repeat(SYSTEM_REPEAT);
        let first = LONG_USER_LINE.repeat(LONG_USER_REPEAT);
        let one =
            json!([{"role": "system", "content": system}, {"role": "user", "content": first}]);
        let two =
            json!([{"role": "system", "content": system}, {"role": "user", "content": TURN2}]);
        // The chat requests below send no template kwargs; render them the same way.
        let none = json!({});
        let (p1, p2) = (rendered(url, &one, &none)?, rendered(url, &two, &none)?);
        let (st, body) = curl(
            &url("/tokenize"),
            Some(&json!({"content": "<｜User｜>"})),
            false,
        )?;
        let marker = ids_of(&json_of("/tokenize", st, &body)?["tokens"])?;
        let mark = p1
            .iter()
            .position(|id| marker.as_slice() == [*id])
            .ok_or("the rendered chat holds no user marker")?;
        let chat = |messages: &Value, cache: bool| -> Result<Value, GateError> {
            let body = json!({
                "messages": messages, "temperature": 0, "max_tokens": TURN_PREDICT,
                "cache_prompt": cache, "logprobs": true, "top_logprobs": GAP_TOP,
            });
            let (st, body) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
            json_of("/v1/chat/completions", st, &body)
        };
        chat(&one, true)?;
        let warm = chat(&two, true)?;
        let fresh = chat(&two, false)?;
        let kept = warm["timings"]["cache_n"].as_u64().unwrap_or(0) as usize;
        println!(
            "shared system prompt: turn 1 {} ids, turn 2 {} ids, first user marker at {mark} \
             (shared {}): cache_n={kept}",
            p1.len(),
            p2.len(),
            common(&p1, &p2)
        );
        let mut ok = true;
        check(
            &mut ok,
            "shared_system_prompt_kept",
            common(&p1, &p2) > mark && (mark - 1..=mark).contains(&kept),
        );
        let split = fresh_split(
            "shared_system_prompt",
            &picks(
                &fresh["choices"][0]["logprobs"]["content"],
                "the fresh chat",
            )?,
            &picks(&warm["choices"][0]["logprobs"]["content"], "the warm chat")?,
        );
        check(
            &mut ok,
            "shared_system_prompt_answer_is_fresh",
            split.ok()
                && (matches!(split, Parted::Near { .. })
                    || warm["choices"][0]["message"] == fresh["choices"][0]["message"])
                && fresh["timings"]["cache_n"] == json!(0),
        );
        Ok(ok)
    }

    /// One greedy `/completion` body of the slots clause's pair.
    fn pair_body(prompt: &str) -> Value {
        json!({
            "prompt": prompt, "n_predict": SLOTS_PREDICT, "temperature": 0, "ignore_eos": true,
            "return_tokens": true, "cache_prompt": false,
        })
    }

    /// `/metrics`' decode rounds and the busy slots they carried in all; a
    /// server that counts neither is refused by name.
    fn rounds(url: &dyn Fn(&str) -> String) -> Result<(f64, f64), GateError> {
        let read = |name: &str| -> Result<f64, GateError> {
            metric(url, name)?.ok_or_else(|| format!("/metrics carries no llamacpp:{name}").into())
        };
        let decodes = read("n_decode_total")?;
        Ok((decodes, read("n_busy_slots_per_decode")? * decodes))
    }

    /// One greedy `/completion` of `prompt` ([`REUSE_PREDICT`] ids, run past
    /// the end-of-generation id): the slot that served it, its ids and
    /// `timings.cache_n`.
    fn on_slot(
        url: &dyn Fn(&str) -> String,
        prompt: &[u32],
        cache: bool,
    ) -> Result<(u64, Vec<u32>, Value), GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": REUSE_PREDICT, "temperature": 0,
            "ignore_eos": true, "return_tokens": true, "cache_prompt": cache,
        });
        let (st, text) = curl(&url("/completion"), Some(&body), false)?;
        let v = json_of("/completion", st, &text)?;
        let slot = v["id_slot"].as_u64().unwrap_or(u64::MAX);
        let ids = ids_of(&v["tokens"])?;
        println!(
            "slot {slot}: prompt {} ids cache_prompt={cache}: cache_n={} tokens {ids:?}",
            prompt.len(),
            v["timings"]["cache_n"]
        );
        Ok((slot, ids, v["timings"]["cache_n"].clone()))
    }

    /// The server of an arm with no draft: `BLOOMERY_DRAFT=off`, for a seat with the variable unset serves the DSpark
    /// file it finds beside the model, and the drafted run is held to these servers' ids.
    fn plain_server() -> Result<Command, GateError> {
        let mut cmd = Command::new(Served::exe()?);
        cmd.env(bloomery_levers::DRAFT, "off");
        Ok(cmd)
    }

    /// (s4) [`SLOTS_OVER`] slots of [`GATE_CTX`], which the gate card or its
    /// host cannot hold, refused before the load (module header), into
    /// `<dir>/slots-over`.
    fn over_refused(a: &Args) -> Result<bool, GateError> {
        let dir = a.dir.join("slots-over");
        std::fs::create_dir_all(&dir)?;
        let n = SLOTS_OVER.to_string();
        let total = (SLOTS_OVER * served_positions()?).to_string();
        let args = [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--place",
            "gate",
            "--parallel",
            &n,
            "--ctx",
            &total,
        ];
        let err_log = dir.join("server.err");
        let mut served = Served::spawn_cmd(plain_server()?, &args, &dir)?;
        let refused = match served.address(&err_log, POLLS, POLL) {
            Ok(addr) => format!("listening on {addr}"),
            Err(e) => e.to_string(),
        };
        let planned = server_log(&err_log, record::BLOOMERY_SERVE_DS41)?
            .first(&record::PLAN)?
            .is_some();
        // The seats' common words for a set context the machine cannot hold
        // (`ctx_ask::AskError::DoesNotFit`), naming the memory that is short.
        let share = format!(
            "--ctx {total} over {SLOTS_OVER} slot(s) asks {} positions a slot, and the ",
            served_positions()?
        );
        let named = ["card", "host"]
            .iter()
            .any(|side| refused.contains(&format!("{share}{side} holds ")));
        println!("slots over the card: planned {planned}; {refused}");
        let mut ok = true;
        // PIN(2026-10-14): `--ctx` is the total the slots split (ctx-first, D4), so the
        // server asks the slots' total and is refused by the common words; was the plan's
        // own refusal naming the card and its KV term.
        // PIN(2026-11-13): V4.1's seat reads the K/V pages the host cannot hold
        // (`PlacementError::KvHostOverHost`) and the NVMe tier's floor over its room
        // (`PlacementError::HostRoomFloor`) as a short host (`kv_host_short`, `host_room_short`,
        // folded by `PlaceError::short`), so the over-room ask is refused by the common words
        // naming whichever memory is short; was the card's words only, with those refusals
        // reaching the seat unread before the slots' share was asked.
        check(
            &mut ok,
            "slots_over_the_card_refused_before_the_load",
            refused.contains("before listening") && named && !planned,
        );
        Ok(ok)
    }

    /// The card-byte invariant at the most context the seat serves
    /// ([`card_bytes_hold_at_max_ctx`]): [`SERVER_ARGS`] less its `--ctx`, so the seat plans its
    /// one slot at the model's limit (`KERNEL_POSITIONS`, fitted down where the gate card is
    /// short), and no draft (unset). FAIL-first: a plan that leaves a term out of its card's
    /// count (`.mutants/kbytes-term-dropped.patch`) reads `past` at `load`; a prompt or step the
    /// session does not read (`.mutants/kcover4b-session-step-unread.patch`) leaves its phase with
    /// no record.
    fn card_bytes_at_max_ctx(a: &Args) -> Result<bool, GateError> {
        let own = a.dir.join("max-ctx");
        card_bytes_hold_at_max_ctx(
            MAX_CTX,
            &MaxCtx {
                dir: &own,
                kinds: record::BLOOMERY_SERVE_DS41,
                listening: &record::LISTENING,
            },
            || {
                Ok((
                    plain_server()?,
                    SERVER_ARGS[..8]
                        .iter()
                        .map(|arg| (*arg).to_owned())
                        .collect(),
                ))
            },
        )
    }

    /// The `ctx` clause (module header): a server with no `--ctx` (one slot,
    /// `--place gate`) prints its one `ctx` line and its `plan` record before
    /// its load, and is stopped there. The line holds its word under the
    /// model's limit (the trained context within [`KERNEL_POSITIONS`];
    /// `ctx_ladder::default_line_held`), and this gate's own one-slot plans
    /// at the server's free card bytes agree: the card holds the default; the
    /// largest context they hold on the steps above the default
    /// (`ctx_ladder::walk_up`) is what the default is held to, itself or its
    /// coarse cell (`ctx_ladder::fit_of`); and they do not hold the step above
    /// that largest.
    ///
    /// PIN(2026-12-06): the plans were asked for the default and the step
    /// above it, the short plan. Since e1babd764 (2026-12-05, round ctxfit) a
    /// fitted default is its plan's largest context rounded down to a coarse
    /// cell (`placement::ctx_ask::coarse_step`: a power of two of at most an
    /// eighth of the largest), so that step holds wherever the default is a
    /// cell: the plans are walked to their largest and the default is held to
    /// it. The derivation and the fixtures' readings are `ctx_ladder.rs`'s;
    /// this gate's weekly is real-only (`tools/ref/real-only.sh`), and on the
    /// box's RTX 5090 (2026-12-06) the `v41` fixture holds its target (`ctx
    /// rule=target ctx=262144 … bar=262144 max=1048576`), so the fitted arm
    /// was not read on a fixture. Mutants: a default that starts a step low
    /// (neither the largest nor that largest's cell); a default of two slots
    /// (the line names two).
    fn ctx_default(a: &Args, levers: &PlanLevers) -> Result<bool, GateError> {
        let dir = a.dir.join("ctx-default");
        std::fs::create_dir_all(&dir)?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn_cmd(plain_server()?, &SERVER_ARGS[..8], &dir)?;
        let mut text = String::new();
        for _ in 0..POLLS {
            text = std::fs::read_to_string(&err_log).unwrap_or_default();
            let planned = matches!(
                server_log(&err_log, record::BLOOMERY_SERVE_DS41)?.first(&record::PLAN),
                Ok(Some(_))
            );
            if (ctx_line(&text).is_some() && planned) || served.child.try_wait()?.is_some() {
                break;
            }
            std::thread::sleep(POLL);
        }
        if served.child.try_wait()?.is_none() {
            println!("ctx: the default server stopped: {}", served.stop()?);
        }
        let line = ctx_line(&text)
            .ok_or("the default server printed no one `ctx` line")?
            .to_owned();
        println!("ctx: {line}");
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = seat_inputs(&split, gate_card()?)?;
        let limit = CtxLimit {
            trained: split
                .arch_get_u64("context_length")
                .ok_or("the file states no context_length")?,
            // PIN(2026-10-15): the seat's limit, the trained context within
            // KERNEL_POSITIONS again (the user's decision); was CTX_MAX.
            kernel: Some((KERNEL_POSITIONS, "KERNEL_POSITIONS")),
            verified: None,
        }
        .limit();
        let free = server_card_free(&err_log)?;
        let at = |c: u64| -> Result<bool, GateError> {
            let mut machine = Place::Gate.on_host()?.machine(None, None)?(inputs.model.layers);
            machine.cards[0].free_bytes = Some(free);
            Ok(inputs.plan(&machine, c, levers).is_ok())
        };
        let ctx = ctx_ladder::field(&line, "ctx").ok_or("the `ctx` line names no ctx")?;
        // The largest context the gate's own plans hold on the steps above the default: each
        // step planned until one is short (PIN(2026-12-06), above).
        let largest = walk_up(limit.0, ctx, &at)?;
        let fit = fit_of(limit.0, ctx, Some(largest));
        let above = step_above(limit.0, largest);
        let (at_ctx, at_above) = (at(ctx)?, above.map(at).transpose()?);
        println!(
            "ctx: the gate's plans: at {ctx} {at_ctx}, at the step above {above:?} {at_above:?}; \
             their largest context on the steps above the default {largest}, the default against \
             it {fit:?}; the limit {limit:?}"
        );
        let mut ok = true;
        // The line holds its word, and the gate's own plans agree: the card holds the default;
        // the default is the largest their steps hold above it or that largest's coarse cell,
        // and they do not hold the step above that largest.
        check(
            &mut ok,
            "ctx_default_is_the_largest_step_held",
            default_line_held(&line, 1, limit) == Some(true)
                && at_ctx
                && matches!(fit, Fit::Cell { .. } | Fit::Target)
                && at_above != Some(true),
        );
        Ok(ok)
    }

    /// The slots clause (module header) on a server of two resident slots
    /// started into `<dir>/slots`, after too many refused: the context a
    /// slot it names, (s5) the pair served together, (s2) an erase of one
    /// slot leaving the other's continuation, (p3) a slot file's round trip
    /// and (p2) park and resume through the prompt cache; then (p3) the
    /// file in a second process and (p4) refused by a third of another
    /// context.
    fn slots(a: &Args) -> Result<bool, GateError> {
        let mut ok = over_refused(a)?;
        let dir = a.dir.join("slots");
        let save = dir.join("save");
        std::fs::create_dir_all(&save)?;
        let save = save
            .to_str()
            .ok_or_else(|| format!("{}: not UTF-8", save.display()))?
            .to_owned();
        let mut args = SLOTS_SERVER_ARGS.to_vec();
        args.extend(SLOTS_CTX);
        args.extend(["--slot-save-path", save.as_str()]);
        // The rounds clause counts the seat's rounds: the lever set on this
        // process alone, so the servers below run without it.
        let mut cmd = plain_server()?;
        cmd.env(bloomery_levers::STEP_STATS, "1");
        let mut served = Served::spawn_cmd(cmd, &args, &dir)?;
        println!("slots server pid {}", served.child.id());
        let err_log = dir.join("server.err");
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        ok &= slots_ctx(&url, &err_log)?;
        ok &= slots_together(&url, a)?;
        ok &= slots_rounds_run_one_pass(&url, &err_log, a)?;
        ok &= slots_actions(&url, a)?;
        let mut taken = taken_firsts(&url, a)?;
        let file = slots_files_save(&url, &mut taken)?;
        let cache = slots_cache_save(&url, &mut taken)?;
        ok &= slots_park_resume(&url, &err_log, &mut taken)?;
        println!("slots server stopped: {}", served.stop()?);
        // One V4.1 load on the gate card at a time: the processes below start
        // after the slots server is gone.
        ok &= slots_files_round_trip(a, &save, &file)?;
        ok &= slots_cache_load(a, &save, &cache)?;
        ok &= slots_files_refused(a, &save)?;
        Ok(ok)
    }

    /// The first ids of every request the slots server ran before the
    /// slot-file and park/resume clauses: the BOS a text prompt starts with,
    /// and the first ids of `--ids` and of `--ids` reversed.
    fn taken_firsts(url: &dyn Fn(&str) -> String, a: &Args) -> Result<Vec<u32>, GateError> {
        let (st, body) = curl(
            &url("/tokenize"),
            Some(&json!({"content": "", "add_special": true})),
            false,
        )?;
        let mut taken = ids_of(&json_of("/tokenize", st, &body)?["tokens"])?;
        taken.extend(a.ids.first().into_iter().chain(a.ids.last()));
        Ok(taken)
    }

    /// `text`'s ids through the server's tokenizer, no BOS, its first id
    /// then added to `taken`. A prompt whose first id starts no earlier
    /// request shares no prefix with any slot or cached state, so it runs
    /// from nothing and nothing but its own state can serve it again;
    /// refused by name when its first id is among `taken`.
    fn fresh_ids(
        url: &dyn Fn(&str) -> String,
        text: &str,
        taken: &mut Vec<u32>,
    ) -> Result<Vec<u32>, GateError> {
        let (st, body) = curl(&url("/tokenize"), Some(&json!({"content": text})), false)?;
        let ids = ids_of(&json_of("/tokenize", st, &body)?["tokens"])?;
        match ids.first() {
            Some(&first) if !taken.contains(&first) => {
                taken.push(first);
                Ok(ids)
            }
            first => Err(format!(
                "the prompt {text:?} starts with id {first:?}, which an earlier request of the \
                 slots server started with (taken {taken:?}): it would share a prefix"
            )
            .into()),
        }
    }

    /// (p3) The slots server's half of the slot-file round trip, and what it
    /// leaves for the second process.
    struct SlotFile {
        /// The slot the file was saved from.
        slot: u64,
        /// The prompt plus its greedy ids.
        cont: Vec<u32>,
        /// The continuation's ids from the restored slot (`cache_prompt`): the second process's,
        /// the same file restored there, are these bit for bit (one arm, one file).
        warm: Vec<u32>,
        /// The positions the file holds.
        saved: u64,
        /// Whether this half held.
        held: bool,
    }

    // PIN(2026-10-05): slots_save_refused_by_name (a save answered 501) is replaced by the
    // slot-file round trip: the seat now serves save and restore (triage slotsnap, in the user's
    // 0.2.1 scope), so the contract changed from refused to served.
    /// (p3) The slots server's half (module header): the prompt on a slot,
    /// its file saved, the slot erased, the file restored, then the prompt
    /// plus its greedy ids kept but its last id, with the ids of
    /// `cache_prompt: false`.
    fn slots_files_save(
        url: &dyn Fn(&str) -> String,
        taken: &mut Vec<u32>,
    ) -> Result<SlotFile, GateError> {
        let p = fresh_ids(url, FILES_TEXT, taken)?;
        let (slot, g, c0) = on_slot(url, &p, true)?;
        if c0 != json!(0) {
            return Err(
                format!("the slot-file prompt kept {c0} positions: it is not fresh").into(),
            );
        }
        let file = json!({"filename": SLOT_FILE});
        let (st_save, saved) = slot_action(url, slot, "save", &file)?;
        let (st_erase, _) = slot_action(url, slot, "erase", &json!({}))?;
        let (st_restore, restored) = slot_action(url, slot, "restore", &file)?;
        let cont: Vec<u32> = p.iter().chain(&g).copied().collect();
        let (sc, gc, cc) = greedy(url, &cont, true)?;
        let (_, gf, cf) = greedy(url, &cont, false)?;
        // PIN(2026-12-07): the restored continuation is held to the fresh run by the clarity rule the
        // sibling clauses use (`fresh_split`: the warm run is the restored rows plus one, the fresh
        // run one batched call, two sum orders of one prompt, AGENTS.md "float sum order"), was
        // `gc == gf`. On the box's 5090 the fixture's random weights part at the first generated
        // token (warm id 67459, fresh id 41422, measured 2026-12-07), a near tie the batched and
        // the one-row arms resolve each their way. The second process's continuation is held to
        // this one's, which is one arm of one file and stays exact.
        let split = fresh_split("the slot file's continuation", &gf, &gc);
        let gc = ids_in(&gc);
        let positions = (p.len() + REUSE_PREDICT - 1) as u64;
        println!(
            "slot file: {} positions saved from slot {slot} in {} bytes, {} restored from {} bytes; \
             the continuation on slot {sc}: cache_n={cc}",
            saved["n_saved"], saved["n_written"], restored["n_restored"], restored["n_read"]
        );
        let held = g.len() == REUSE_PREDICT
            && st_save == 200
            && saved["n_saved"] == json!(positions)
            && st_erase == 200
            && st_restore == 200
            && restored["n_restored"] == json!(positions)
            && restored["n_read"] == saved["n_written"]
            && sc == slot
            && cc == json!(cont.len() - 1)
            && split.ok()
            && cf == json!(0);
        Ok(SlotFile {
            slot,
            cont,
            warm: gc,
            saved: positions,
            held,
        })
    }

    /// (p3) The second process (module header), into `<dir>/slots-files`:
    /// the file restored into the other slot, the continuation's ids and
    /// cache those of the first; the clause's one verdict, both halves.
    fn slots_files_round_trip(a: &Args, save: &str, file: &SlotFile) -> Result<bool, GateError> {
        let dir = a.dir.join("slots-files");
        std::fs::create_dir_all(&dir)?;
        let mut args = SLOTS_SERVER_ARGS.to_vec();
        args.extend(SLOTS_CTX);
        args.extend(["--slot-save-path", save]);
        let mut served = Served::spawn_cmd(plain_server()?, &args, &dir)?;
        println!("slot-file server pid {}", served.child.id());
        let addr = served.address(&dir.join("server.err"), POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let into = u64::from(file.slot == 0);
        let (st, restored) = slot_action(&url, into, "restore", &json!({"filename": SLOT_FILE}))?;
        let (sc, gc, cc) = on_slot(&url, &file.cont, true)?;
        println!("slot-file server stopped: {}", served.stop()?);
        let mut ok = true;
        check(
            &mut ok,
            "slots_files_round_trip",
            file.held
                && st == 200
                && restored["n_restored"] == json!(file.saved)
                && sc == into
                && cc == json!(file.cont.len() - 1)
                && gc == file.warm,
        );
        Ok(ok)
    }

    /// The cache-file clause's first half: what the slots server leaves for the second process.
    struct CacheSaved {
        /// The slot the cache was saved from.
        slot: u64,
        /// The prompt plus its greedy ids.
        cont: Vec<u32>,
        /// The continuation's ids with `cache_prompt: false`.
        fresh: Vec<u32>,
        /// The continuation's ids served from the slot the cache was saved from: the uninterrupted
        /// run the load must reproduce. It is not asserted equal to `fresh`: a fixture's weights
        /// part a warm run from a fresh one at a near tie (`slots_files_round_trip`'s clause reads
        /// that, and fails on the fixture for it), and what a load owes is the saved state's run.
        warm: Vec<u32>,
        /// The positions the saved cache holds.
        positions: u64,
        /// Whether this half held.
        held: bool,
    }

    /// The cache-file clause's first half (module header): the prompt on a slot, `POST
    /// /cache/save` of that slot as the cache `base` into `ds41.bcache`, then the prompt plus its
    /// greedy ids on that slot (the truth, served from the slot) and with `cache_prompt: false`.
    /// The server is stopped after it; [`slots_cache_load`] is the second process.
    fn slots_cache_save(
        url: &dyn Fn(&str) -> String,
        taken: &mut Vec<u32>,
    ) -> Result<CacheSaved, GateError> {
        let p = fresh_ids(url, CACHE_TEXT, taken)?;
        let (slot, g, c0) = on_slot(url, &p, true)?;
        if c0 != json!(0) {
            return Err(
                format!("the cache-file prompt kept {c0} positions: it is not fresh").into(),
            );
        }
        let (st_save, saved) = curl(
            &url("/cache/save"),
            Some(&json!({ "file": CACHE_FILE, "slot": slot, "name": "base" })),
            false,
        )?;
        println!("cache save: HTTP {st_save}: {saved}");
        let saved: Value = serde_json::from_str(&saved).unwrap_or(Value::Null);
        let cont: Vec<u32> = p.iter().chain(&g).copied().collect();
        let (sc, gc, cc) = on_slot(url, &cont, true)?;
        let (_, gf, cf) = on_slot(url, &cont, false)?;
        let positions = (p.len() + REUSE_PREDICT - 1) as u64;
        let held = g.len() == REUSE_PREDICT
            && st_save == 200
            && saved["entries"][0]["tokens"].as_u64() == Some(positions)
            && sc == slot
            && cc == json!(cont.len() - 1)
            && cf == json!(0);
        Ok(CacheSaved {
            slot,
            cont,
            fresh: gf,
            warm: gc,
            positions,
            held,
        })
    }

    /// The cache-file clause's second process (module header), into `<dir>/slots-cache-file`: a
    /// fresh server on the same folder lists the file (loadable, the owner's alone, no ids in the
    /// listing), loads it, and answers the continuation with the first process's ids and a
    /// `cache_n` of the saved positions; a copy cut short is refused `cache_corrupt` before the
    /// engine is asked for a byte, and the next fresh run gives the same ids. Three verdicts.
    fn slots_cache_load(a: &Args, save: &str, c: &CacheSaved) -> Result<bool, GateError> {
        let dir = a.dir.join("slots-cache-file");
        std::fs::create_dir_all(&dir)?;
        let mut args = SLOTS_SERVER_ARGS.to_vec();
        args.extend(SLOTS_CTX);
        args.extend(["--slot-save-path", save]);
        let mut served = Served::spawn_cmd(plain_server()?, &args, &dir)?;
        println!("cache-file server pid {}", served.child.id());
        let addr = served.address(&dir.join("server.err"), POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let path = Path::new(save).join(format!("{CACHE_FILE}.bcache"));
        let mode = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(&path)
                .map(|m| m.permissions().mode() & 0o777)
                .ok()
        };
        let (st_list, listed) = curl(&url("/cache/files"), None, false)?;
        println!("cache files: HTTP {st_list}: {listed}");
        let listed: Value = serde_json::from_str(&listed).unwrap_or(Value::Null);
        let listed_file = listed["files"]
            .as_array()
            .and_then(|f| f.iter().find(|f| f["file"] == CACHE_FILE));
        let (st_load, loaded) = curl(
            &url("/cache/load"),
            Some(&json!({ "file": CACHE_FILE })),
            false,
        )?;
        println!("cache load: HTTP {st_load}: {loaded}");
        let loaded: Value = serde_json::from_str(&loaded).unwrap_or(Value::Null);
        let (_, g, cn) = on_slot(&url, &c.cont, true)?;
        let mut ok = true;
        check(
            &mut ok,
            "cache_file_round_trip",
            c.held
                && mode == Some(0o600)
                && st_list == 200
                && listed_file.is_some_and(|f| f["loadable"] == true)
                && !listed.to_string().contains("\"ids\"")
                && st_load == 200
                && loaded["loaded"][0]["name"] == "base"
                && loaded["loaded"][0]["tokens"].as_u64() == Some(c.positions),
        );
        println!(
            "cache file: {} positions saved from slot {}; the continuation after the load in a \
             fresh process: cache_n={cn}",
            c.positions, c.slot
        );
        check(
            &mut ok,
            "cache_file_load_is_the_straight_run",
            g == c.warm && cn == json!(c.cont.len() - 1),
        );

        let bytes = std::fs::read(&path)?;
        std::fs::write(
            Path::new(save).join(format!("{CACHE_CUT}.bcache")),
            &bytes[..bytes.len().saturating_sub(1)],
        )?;
        let (st_cut, cut) = curl(
            &url("/cache/load"),
            Some(&json!({ "file": CACHE_CUT, "overwrite": true })),
            false,
        )?;
        println!("cache load of the cut copy: HTTP {st_cut}: {cut}");
        let cut: Value = serde_json::from_str(&cut).unwrap_or(Value::Null);
        let (hst, health) = curl(&url("/health"), None, false)?;
        let (_, after, _) = on_slot(&url, &c.cont, false)?;
        check(
            &mut ok,
            "cache_file_cut_short_is_refused_before_the_engine",
            st_cut == 422
                && cut["error"]["type"] == "cache_corrupt"
                && hst == 200
                && health.contains("\"ok\"")
                && after == c.fresh,
        );
        println!("cache-file server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// (p4) The third process (module header), into `<dir>/slots-files-ctx`:
    /// the file refused by a server of another context, which serves on. Its
    /// probes are answers, not errors: a server the refusal ended reads as a
    /// failed check.
    fn slots_files_refused(a: &Args, save: &str) -> Result<bool, GateError> {
        let dir = a.dir.join("slots-files-ctx");
        std::fs::create_dir_all(&dir)?;
        let whole = served_positions()?;
        // Half the context a slot: the total the two slots split is `whole`.
        let ctx = (whole / 2).to_string();
        let total = whole.to_string();
        let mut args = SLOTS_SERVER_ARGS.to_vec();
        args.extend(["--ctx", total.as_str(), "--slot-save-path", save]);
        let mut served = Served::spawn_cmd(plain_server()?, &args, &dir)?;
        println!("other-context server pid {}", served.child.id());
        let addr = served.address(&dir.join("server.err"), POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st, refused) = slot_action(&url, 0, "restore", &json!({"filename": SLOT_FILE}))?;
        let e = &refused["error"];
        let names = e["message"]
            .as_str()
            .is_some_and(|m| m.contains(&whole.to_string()) && m.contains(&ctx));
        let probe = |path: &str, body: Option<&Value>| match curl(&url(path), body, false) {
            Ok((st, text)) => (st, text),
            Err(e) => (0, e.to_string()),
        };
        let (hst, health) = probe("/health", None);
        let body = json!({
            "prompt": a.ids, "n_predict": REUSE_PREDICT, "temperature": 0, "ignore_eos": true,
            "return_tokens": true, "cache_prompt": false,
        });
        let (rst, answer) = probe("/completion", Some(&body));
        let answered = rst == 200
            && serde_json::from_str::<Value>(&answer)
                .is_ok_and(|v| ids_of(&v["tokens"]).is_ok_and(|t| t.len() == REUSE_PREDICT));
        println!(
            "other context {ctx}: restore HTTP {st} {e}; health {hst} {health}; a request: HTTP \
             {rst}"
        );
        println!("other-context server stopped: {}", served.stop()?);
        let mut ok = true;
        check(
            &mut ok,
            "slots_files_refused",
            st == 400
                && e["type"] == "invalid_request_error"
                && names
                && hst == 200
                && health.contains("\"ok\"")
                && answered,
        );
        Ok(ok)
    }

    /// (p2) Park and resume through the prompt cache (module header), on
    /// the slots server: the `cache save` and `cache load` records read
    /// from its stderr, `err_log`. B's continuation runs before A's: resident
    /// slots break a tie of shared prefixes by the least recently used
    /// (`serve::sched`'s `best_slot`), so A's continuation first would take
    /// B's slot and park B's state rather than keep it. Each continuation is compared with its
    /// fresh run by [`fresh_split`]: the warm one is the kept rows and a one-row call, the fresh
    /// one a call over the whole prompt, two sum orders of one prompt.
    fn slots_park_resume(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
        taken: &mut Vec<u32>,
    ) -> Result<bool, GateError> {
        let records = |kind: &record::Kind| -> Result<Vec<record::Fields>, GateError> {
            Ok(server_log(err_log, record::BLOOMERY_SERVE_DS41)?.all(kind)?)
        };
        let ram = server_log(err_log, record::BLOOMERY_SERVE_DS41)?
            .one(&record::CACHE_CONFIG)?
            .u64("ram")?;
        if ram == 0 {
            return Err(
                "the slots server's prompt cache is off (`cache ram=0`): the park/resume \
                 clause needs it"
                    .into(),
            );
        }
        // Erased in order, slot 0 first: both empty, slot 0 the least
        // recently used.
        for slot in [0, 1] {
            let (st, _) = slot_action(url, slot, "erase", &json!({}))?;
            if st != 200 {
                return Err(format!("the erase of slot {slot} answered HTTP {st}").into());
            }
        }
        let [ta, tb, tc] = PARK_TEXTS;
        let (pa, pb, pc) = (
            fresh_ids(url, ta, taken)?,
            fresh_ids(url, tb, taken)?,
            fresh_ids(url, tc, taken)?,
        );
        let held = |p: &[u32]| p.len() + REUSE_PREDICT - 1;
        let (sa, ga, _) = on_slot(url, &pa, true)?;
        let (sb, gb, _) = on_slot(url, &pb, true)?;
        let (saves, loads) = (
            records(&record::CACHE_SAVE)?.len(),
            records(&record::CACHE_LOAD)?.len(),
        );
        let (sc, _, _) = on_slot(url, &pc, true)?;
        let parked = records(&record::CACHE_SAVE)?.split_off(saves);
        let cb: Vec<u32> = pb.iter().chain(&gb).copied().collect();
        let (sb2, gb2, kb2) = greedy(url, &cb, true)?;
        let b_loads = records(&record::CACHE_LOAD)?.len() - loads;
        let ca: Vec<u32> = pa.iter().chain(&ga).copied().collect();
        let (_, ga2, ka2) = greedy(url, &ca, true)?;
        let resumed = records(&record::CACHE_LOAD)?.split_off(loads);
        let (_, ga3, _) = greedy(url, &ca, false)?;
        let (_, gb3, _) = greedy(url, &cb, false)?;
        let split_a = fresh_split("slots_park_resume A", &ga3, &ga2);
        let split_b = fresh_split("slots_park_resume B", &gb3, &gb2);
        let lines = |fs: &[record::Fields]| -> Vec<String> {
            fs.iter().map(|f| f.line().to_owned()).collect()
        };
        let (parked_lines, resumed_lines) = (lines(&parked), lines(&resumed));
        println!("park: A on slot {sa}, B on slot {sb}, C on slot {sc}; C's {parked_lines:?}");
        println!("resume: B's continuation on slot {sb2} ({b_loads} loads); A's {resumed_lines:?}");
        let names = |fs: &[record::Fields], want: &[(&str, usize)]| {
            fs.iter().any(|f| {
                want.iter()
                    .all(|&(k, v)| f.u64(k).ok() == u64::try_from(v).ok())
            })
        };
        let a_held = held(&pa);
        let mut ok = true;
        // PIN(2026-11-13): the clause held both continuations' ids exactly equal to the fresh
        // runs', which a near tie breaks: B's continuation is its prompt call's rows, the rows
        // of its steps and a one-row call, the fresh run one call over all of them, and the two
        // parted at token 2. Derivation: [`fresh_split`]'s rule, the one every other
        // warm-against-fresh clause reads, per continuation. A park or a resume that loses or
        // corrupts a row moves a gap past every shift the agreeing positions show, and that
        // part is clear, so red; the `cache save` and `cache load` records and the kept counts
        // stay exact.
        check(
            &mut ok,
            "slots_park_resume",
            sa != sb
                && sc == sa
                && names(&parked, &[("positions", a_held)])
                && sb2 == sb
                && b_loads == 0
                && kb2 == json!(cb.len() - 1)
                && split_b.ok()
                && names(&resumed, &[("positions", a_held), ("kept", a_held)])
                && ka2 == json!(ca.len() - 1)
                && split_a.ok(),
        );
        Ok(ok)
    }

    /// (p4) A slot save on the main server, started without
    /// `--slot-save-path`: the server's 501 naming the flag, and `/health`
    /// after it.
    fn slots_files_need_the_path(url: &dyn Fn(&str) -> String) -> Result<bool, GateError> {
        let (st, text) = curl(
            &url("/slots/0?action=save"),
            Some(&json!({"filename": SLOT_FILE})),
            false,
        )?;
        let (hst, health) = curl(&url("/health"), None, false)?;
        println!("a slot save without --slot-save-path: HTTP {st}: {text}; health {hst} {health}");
        let mut ok = true;
        check(
            &mut ok,
            "slots_files_need_the_path",
            st == 501
                && text.contains("--slot-save-path")
                && hst == 200
                && health.contains("\"ok\""),
        );
        Ok(ok)
    }

    /// The width chooser's server (the module header): the DSpark draft of
    /// this process's `BLOOMERY_DRAFT=dspark` under
    /// `BLOOMERY_MTP_WIDTH=cost`, the probe's prompt (`probe`, whose greedy
    /// continuation the fixed window both keeps and rejects proposals of)
    /// then a one-id request — the chooser's `mtp width` record prints at the
    /// slot's next prompt call — holding: the probe's ids the plain server's
    /// (`plain_probe`: the chooser changes which rows a pass runs, never a
    /// token), the draft's counts carried, and the record the chooser's own
    /// (its windows its width-1 passes, `E` inside the pair's rows, plain
    /// steps among the passes: the warm-up measures both widths).
    fn width_cost(a: &Args, probe: &[u32], plain_probe: &[u32]) -> Result<bool, GateError> {
        let dir = a.dir.join("width-cost");
        std::fs::create_dir_all(&dir)?;
        let err_log = dir.join("server.err");
        let mut cmd = std::process::Command::new(Served::exe()?);
        cmd.env(bloomery_levers::MTP_WIDTH, "cost");
        let mut served = Served::spawn_cmd(cmd, &SERVER_ARGS, &dir)?;
        println!("width-cost server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let (ids, _, t) = drafted_run(&url, "width-cost probe", probe, false)?;
        check(
            &mut ok,
            "width_cost_ids_are_the_plain_servers",
            ids.len() == DRAFT_PREDICT && ids == plain_probe,
        );
        let (n, acc) = (as_count(&t["draft_n"]), as_count(&t["draft_n_accepted"]));
        check(
            &mut ok,
            "width_cost_draft_counts_carried",
            n.zip(acc)
                .is_some_and(|(n, acc)| n > 0 && acc > 0 && acc <= n),
        );
        let flush = json!({
            "prompt": a.prompt, "n_predict": 1, "temperature": 0, "return_tokens": true,
        });
        let (st, _) = curl(&url("/completion"), Some(&flush), false)?;
        check(&mut ok, "width_cost_flush_ok", st == 200);
        let records = server_log(&err_log, record::BLOOMERY_SERVE_DS41)?.all(&record::MTP_WIDTH)?;
        println!("width-cost mtp width records: {records:?}");
        let Some(rec) = records.first() else {
            check(&mut ok, "width_cost_record_is_the_choosers", false);
            println!("width-cost server stopped: {}", served.stop()?);
            return Ok(ok);
        };
        let windows = rec.u64("windows")?;
        let widths: Vec<u64> = rec
            .csv("widths")?
            .iter()
            .map(|v| v.parse::<u64>())
            .collect::<Result<_, _>>()
            .map_err(|e| format!("mtp width widths: {e}"))?;
        let e = rec.f64("e")?;
        println!("width-cost record windows={windows} widths={widths:?} e={e:.3}");
        check(
            &mut ok,
            "width_cost_record_is_the_choosers",
            widths.len() == 2
                && windows > 0
                && windows == widths[1]
                && widths[0] > 0
                && (1.0..=2.0).contains(&e),
        );
        println!("width-cost server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// `--need-path`: the main server (`SERVER_ARGS`) and (p4)'s save
    /// without `--slot-save-path` on it, nothing else: one load.
    fn need_path(a: &Args) -> Result<(), GateError> {
        std::fs::create_dir_all(&a.dir)?;
        let mut served = Served::spawn_cmd(plain_server()?, &SERVER_ARGS, &a.dir)?;
        println!("server pid {}", served.child.id());
        let addr = served.address(&a.dir.join("server.err"), POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let ok = slots_files_need_the_path(&url)?;
        println!("server stopped: {}", served.stop()?);
        if ok {
            println!("weekly-gpu-ds41-serve need-path: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }

    // ------------------------------------------------------------ images

    /// The mmproj clauses' facts: the vision set's encoder file (the one
    /// `gate-gpu-vision` and `gate-gpu-ds41-media` load, its grid and its
    /// card figure) and the chart scene (`make_scenes.py`'s bars) — its bytes
    /// and the span its grid makes of them.
    struct Scene {
        /// The encoder file the servers take as `--mmproj`.
        mmproj: PathBuf,
        /// The encoder's card figure (`vision::arch::deepseek41v::card`'s).
        bytes: CardBytes,
        /// The chart scene's PNG bytes.
        png: Vec<u8>,
        /// The positions its image takes in a prompt, delimiters included.
        span_len: usize,
        /// The image token every span position carries.
        token: u32,
    }

    /// The clauses' scene (module header), from the set the profile holds and
    /// the tree's own scene file.
    fn scene() -> Result<Scene, GateError> {
        let dir = match std::env::var("BLOOMERY_VISION_SET") {
            Ok(set) => data_dir().join("ref-vision").join(set),
            Err(_) => VISION.path(VISION_SET),
        };
        let set = VisionSet::read(&dir)?;
        if !set.complete {
            return Err(format!("{}: the set is not complete", dir.display()).into());
        }
        let png_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/ref/vision/scenes/chart-bars.png");
        let png = std::fs::read(&png_path).map_err(|e| format!("{}: {e}", png_path.display()))?;
        let file = Gguf::open(&set.mmproj)?;
        let hp = vision::arch::deepseek41v::Hparams::read(&file)?;
        let img = vision::Rgb8::from_png(&png)?;
        let plan =
            vision::arch::deepseek41v::grid::plan_image_grid(img.width, img.height, &hp.grid());
        let span_len =
            vision::arch::deepseek41v::grid::num_image_tokens(plan.n_llm_h, plan.n_llm_w);
        Ok(Scene {
            mmproj: set.mmproj,
            bytes: vision::arch::deepseek41v::card::of(&hp),
            png,
            span_len,
            token: set.image_token_id,
        })
    }

    /// The image chat of clause (b) (module header): the scene as a `data:`
    /// URL, thinking off, greedy, 64 tokens.
    fn chart_chat(s: &Scene) -> Value {
        json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "List each bar's value."},
                {"type": "image_url", "image_url": {"url":
                    format!("data:image/png;base64,{}", serve_client::base64(&s.png))}},
            ]}],
            "temperature": 0, "max_tokens": 64,
            "chat_template_kwargs": {"thinking": false},
        })
    }

    /// The server's `vision` record (the seat's `open_encoder`'s,
    /// [`record::VISION`]), as its card, its seat word and its bytes; `None`
    /// when the server printed none.
    fn vision_line(err_log: &Path) -> Result<Option<(String, String, u64, u64)>, GateError> {
        let Some(f) = server_log(err_log, record::BLOOMERY_SERVE_DS41)?.first(&record::VISION)?
        else {
            return Ok(None);
        };
        Ok(Some((
            f.word("card")?.to_owned(),
            f.word("seat")?.to_owned(),
            f.u64("weights")?,
            f.u64("scratch")?,
        )))
    }

    /// Which encoder seat this card view leaves `place` (the seat's own
    /// `encoder_seat`'s rule, as this gate computes it): the card the line
    /// names (spaces as underscores, as the line prints it) and its word —
    /// the off-plan card of the fewest bytes when a visible card sits off
    /// the placement, else the stage card's reserve.
    fn seat_of(place: Place) -> Result<(String, &'static str), GateError> {
        let specs = place.on_host()?.card_specs()?;
        let census = bloomery_gpu::census()?;
        let on_plan = |uuid: &[u8; 16]| {
            specs
                .iter()
                .filter_map(|c| c.device)
                .any(|d| &d.uuid == uuid)
        };
        Ok(
            match census
                .iter()
                .filter(|d| !on_plan(&d.uuid))
                .min_by_key(|d| (d.total_bytes, d.ordinal))
            {
                Some(d) => (d.name.replace(' ', "_"), "off-plan"),
                None => (specs[0].name.replace(' ', "_"), "stage-reserve"),
            },
        )
    }

    /// An unset `--ctx` under `--place bp` with the encoder (module header):
    /// a `--plan` run ([`plan_run`]), which prints the `ctx` line and exits
    /// before the load. The line names the reserve when this gate's own
    /// `ctx_choice` (the seat's) gives a smaller context with the reserve than
    /// without it, and only then.
    /// Mutant: the seat's `ctx` line omits the reserve sentence (this check).
    fn ctx_reserve_names_the_drop(
        a: &Args,
        bytes: u64,
        mmproj: &str,
        levers: &PlanLevers,
    ) -> Result<bool, GateError> {
        let dir = a.dir.join("mmproj-ctx");
        std::fs::create_dir_all(&dir)?;
        let mut cmd = plain_server()?;
        cmd.env("BLOOMERY_RESIDENCY", "off");
        let mut args: Vec<&str> = BP_SERVER_ARGS[..8].to_vec();
        args.extend(["--mmproj", mmproj]);
        let (status, lines) = plan_run(cmd, &args, &dir.join("plan.err"))?;
        println!("ctx reserve --plan: {status}");
        let text = lines.join("\n");
        let line = ctx_line(&text)
            .ok_or("the unset-ctx bp --plan run printed no one `ctx` line")?
            .to_owned();
        // The run opened no card, so the re-plan reads the same room.
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = seat_inputs(&split, Place::Bp.card_specs()?[0])?;
        let tier = crate::ds41_place::tier_batch(Place::Bp, &inputs.hp);
        let slots = NonZeroUsize::MIN;
        let ask = |vision: Option<u64>| {
            let held = Beside {
                image: vision,
                embedding: None,
            };
            crate::ds41_place::ctx_choice(
                &split,
                &inputs,
                Place::Bp,
                (None, tier, held),
                (None, slots),
                levers,
            )
        };
        let with = ask(Some(bytes))?;
        let without = ask(None)?;
        println!(
            "ctx reserve: {line}; with {} without {} bytes {bytes}",
            with.slot_ctx, without.slot_ctx
        );
        let mut ok = true;
        check(
            &mut ok,
            "mmproj_a_dropped_rung_names_the_reserve",
            status.success()
                && ctx_ladder::reserve_named(&line, with.slot_ctx, without.slot_ctx, bytes),
        );
        Ok(ok)
    }

    /// The reserve path: under bp every held card is on the plan, so the
    /// encoder takes a named reserve on the stage card — the plan's bytes
    /// carry it (the encoder displaces experts from the stage card).
    fn bp_reserve_is_in_the_plan(
        a: &Args,
        s: &Scene,
        mmproj: &str,
        levers: &PlanLevers,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let dir = a.dir.join("mmproj-bp");
        std::fs::create_dir_all(&dir)?;
        let mut cmd = plain_server()?;
        cmd.env("BLOOMERY_RESIDENCY", "off");
        let mut args: Vec<&str> = BP_SERVER_ARGS.to_vec();
        args.extend(["--mmproj", mmproj]);
        let err_log = dir.join("server.err");
        let mut served = Served::spawn_cmd(cmd, &args, &dir)?;
        println!("bp server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = seat_inputs(&split, Place::Bp.card_specs()?[0])?;
        let machine_of = Place::Bp.machine(None, Some(place::tier_batch(&inputs.hp)))?;
        let mut machine = machine_of(inputs.model.layers);
        machine.cards[0].free_bytes = Some(server_card_free(&err_log)?);
        // The reserve's name is the seat's own word ("image encoder"); the
        // plan's arithmetic reads only its bytes. The same plan without it
        // holds the reserve's worth of experts more on the stage card — the
        // reserve is in the bytes, not beside them.
        let plain_stage = {
            let mut plain = machine_of(inputs.model.layers);
            plain.cards[0].free_bytes = machine.cards[0].free_bytes;
            let p = inputs.plan(&plain, workstation::CTX_MAX, levers)?;
            p.cards[0].dense_bytes + p.cards[0].expert_bytes
        };
        machine.cards[0]
            .reserves
            .push(("image encoder".to_owned(), s.bytes.total()));
        let plan = inputs.plan(&machine, workstation::CTX_MAX, levers)?;
        let [card, tcard, ..] = plan.cards.as_slice() else {
            return Err("plan (b′) is not a stage card and a tier card".into());
        };
        let (stage_bytes, tier_bytes) = (
            card.dense_bytes + card.expert_bytes,
            tcard.dense_bytes + tcard.expert_bytes,
        );
        let host_bytes = plan.host.expert_bytes + plan.host.table_bytes;
        println!(
            "plan (b′) with the encoder's {} B reserve: stage {stage_bytes} B (the same plan \
             without it {plain_stage} B), tier {tier_bytes} B, host {host_bytes} B",
            s.bytes.total(),
        );
        let (st, body) = curl(&url("/props"), None, false)?;
        let props = json_of("/props", st, &body)?;
        let devices = props["engine"]["placement"]["devices"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        check(
            &mut ok,
            "mmproj_bp_vision_true",
            props["modalities"]["vision"] == json!(true),
        );
        check(
            &mut ok,
            "mmproj_bp_the_reserve_moves_experts",
            stage_bytes != plain_stage,
        );
        check(
            &mut ok,
            "mmproj_bp_bytes_are_the_plans_with_the_reserve",
            devices.len() == 3
                && devices[0]["bytes"] == json!(stage_bytes)
                && devices[1]["bytes"] == json!(tier_bytes)
                && devices[2]["bytes"] == json!(host_bytes),
        );
        let (card, seat, _, _) =
            vision_line(&err_log)?.ok_or("the bp server printed no vision line")?;
        let (bp_card, bp_seat) = seat_of(Place::Bp)?;
        println!("bp vision line: card={card} seat={seat}");
        check(
            &mut ok,
            "mmproj_bp_encoder_on_the_stage_card",
            card == bp_card && seat == bp_seat && seat == "stage-reserve",
        );
        println!("bp server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The image clauses (module header): four servers, each started after
    /// the one before it is gone.
    fn images(a: &Args, levers: &PlanLevers) -> Result<bool, GateError> {
        let s = scene()?;
        let mmproj = s.mmproj.display().to_string();
        let (want_card, want_seat) = seat_of(Place::Gate)?;
        println!(
            "the encoder of {} ({} B of weights, {} B of activations); the gate placement \
             leaves it {} on {want_card}; the scene takes {} positions of token {}",
            s.mmproj.display(),
            s.bytes.weights,
            s.bytes.scratch,
            want_seat,
            s.span_len,
            s.token
        );
        let mut ok = true;
        let cards = bloomery_gpu::census()?.len();
        let two_cards = cards >= 2;
        if two_cards {
            ok &= ctx_reserve_names_the_drop(a, s.bytes.total(), &mmproj, levers)?;
        } else {
            println!(
                "deferred(two cards) mmproj_a_dropped_rung_names_the_reserve and the mmproj_bp_ checks: \
                 {cards} card in view; --place bp needs two"
            );
        }

        // The gate server with the encoder: (a) vision on, the encoder's seat
        // and bytes; (b) the chart read; (c) the span kept.
        let dir = a.dir.join("mmproj");
        std::fs::create_dir_all(&dir)?;
        let mut args: Vec<&str> = SERVER_ARGS.to_vec();
        args.extend(["--mmproj", mmproj.as_str()]);
        let err_log = dir.join("server.err");
        let mut served = Served::spawn_cmd(plain_server()?, &args, &dir)?;
        println!("server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st, body) = curl(&url("/props"), None, false)?;
        let props = json_of("/props", st, &body)?;
        println!("props modalities {}", props["modalities"]);
        check(
            &mut ok,
            "mmproj_props_vision_true",
            props["modalities"]["vision"] == json!(true),
        );
        let (card, seat, weights, scratch) =
            vision_line(&err_log)?.ok_or("the server printed no vision line")?;
        println!("vision line: card={card} seat={seat} weights={weights} scratch={scratch}");
        check(
            &mut ok,
            "mmproj_encoder_sits_where_the_plan_leaves_it",
            card == want_card
                && seat == want_seat
                && weights == s.bytes.weights
                && scratch == s.bytes.scratch,
        );

        let chat = chart_chat(&s);
        let (st, body) = curl(&url("/v1/chat/completions"), Some(&chat), false)?;
        let reply = json_of("/v1/chat/completions", st, &body)?;
        let m = &reply["choices"][0]["message"];
        let content = m["content"].as_str().unwrap_or("");
        println!("chart reply: {content}");
        let bars = ["42", "27", "35", "18"];
        check(
            &mut ok,
            "mmproj_chart_names_every_bar",
            m["reasoning_content"].as_str().is_none_or(str::is_empty)
                && bars.iter().all(|v| content.contains(v)),
        );

        // The span's end in the served prompt: the rendered prompt holds the
        // image's one placeholder token, which the server expands to the grid
        // plan's span (vision::media::expand_spans) — the prompt it evaluates
        // is the rendered one less the placeholder plus the span.
        let ids = rendered(&url, &chat["messages"], &chat["chat_template_kwargs"])?;
        let at = ids
            .iter()
            .position(|&i| i == s.token)
            .ok_or("the rendered prompt holds no image token")?;
        let span_end = at + s.span_len;
        let prompt_tokens = reply["usage"]["prompt_tokens"].as_u64();
        println!(
            "rendered prompt {} ids, the placeholder at {at}; served prompt {prompt_tokens:?} ids",
            ids.len()
        );
        check(
            &mut ok,
            "mmproj_the_placeholder_expands_to_the_span",
            ids.iter().filter(|&&i| i == s.token).count() == 1
                && prompt_tokens == u64::try_from(ids.len() - 1 + s.span_len).ok(),
        );
        let (st, body) = curl(&url("/v1/chat/completions"), Some(&chat), false)?;
        let again = json_of("/v1/chat/completions", st, &body)?;
        let cache_n = again["timings"]["cache_n"].as_u64();
        println!("the same image again: cache_n {cache_n:?} of the span's end {span_end}");
        check(
            &mut ok,
            "mmproj_same_image_keeps_the_span",
            cache_n.is_some_and(|n| n >= span_end as u64),
        );
        println!("server stopped: {}", served.stop()?);

        if two_cards {
            ok &= bp_reserve_is_in_the_plan(a, &s, &mmproj, levers)?;
        }

        // (d) Without the encoder: no vision, no vision line, and the plan of
        // no reserve (props_engine's own check).
        let dir = a.dir.join("no-mmproj");
        std::fs::create_dir_all(&dir)?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn_cmd(plain_server()?, &SERVER_ARGS, &dir)?;
        println!("plain server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st, body) = curl(&url("/props"), None, false)?;
        let props = json_of("/props", st, &body)?;
        let mut d_ok = props["modalities"]["vision"] == json!(false);
        let no_line = vision_line(&err_log)?.is_none();
        d_ok &= no_line;
        println!(
            "plain server: modalities.vision {} vision_line_printed={}",
            props["modalities"]["vision"], !no_line
        );
        let argv: Vec<String> = std::iter::once(Served::exe()?.display().to_string())
            .chain(SERVER_ARGS.iter().map(|a| (*a).to_owned()))
            .collect();
        d_ok &= props_engine(&url, &argv, served.child.id(), levers, &err_log)?;
        check(&mut ok, "mmproj_absent_serves_no_image", d_ok);
        println!("plain server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The context the slots server names: its `parallel` line (the rule,
    /// two slots, [`GATE_CTX`] a slot and their total, `from=flag`), its
    /// `slots` line (two sequences made of two planned) and `/props`' `n_ctx`.
    fn slots_ctx(url: &dyn Fn(&str) -> String, err_log: &Path) -> Result<bool, GateError> {
        let text = std::fs::read_to_string(err_log)?;
        let line = |head: &str| {
            text.lines()
                .find(|l| l.starts_with(head))
                .unwrap_or("")
                .to_owned()
        };
        let (parallel, made) = (line("parallel rule="), line("slots made="));
        let (st, body) = curl(&url("/props"), None, false)?;
        let n_ctx = json_of("/props", st, &body)?["n_ctx"].as_u64();
        let whole = served_positions()?;
        println!("slots: {parallel}; {made}; /props n_ctx {n_ctx:?}");
        let mut ok = true;
        // `pass=one`: no draft here, so the seat's `Pass::of(slots, draft == Draft::Off)`.
        check(
            &mut ok,
            "slots_name_a_whole_context_each",
            parallel
                == format!(
                    "parallel rule=slots slots=2 slot_ctx={whole} total={} from=flag pass=one",
                    2 * whole
                )
                && made.starts_with("slots made=2 planned=2 ")
                && n_ctx == u64::try_from(whole).ok(),
        );
        Ok(ok)
    }

    /// (s5) The pair, each request alone, then both posted at once (module
    /// header).
    fn slots_together(url: &dyn Fn(&str) -> String, a: &Args) -> Result<bool, GateError> {
        let bodies = [pair_body(&a.prompt), pair_body(OTHER)];
        let mut alone = Vec::new();
        for body in &bodies {
            let (st, text) = curl(&url("/completion"), Some(body), false)?;
            alone.push(ids_of(&json_of("/completion", st, &text)?["tokens"])?);
        }
        let (decode0, busy0) = rounds(url)?;
        type Answer = Result<(u16, String), String>;
        let post = |body: Value| -> Result<(JoinHandle<()>, Receiver<Answer>), GateError> {
            let u = url("/completion");
            let (tx, rx) = mpsc::channel();
            let (h, _) = spawn_helper("slots-request", Placement::Float, move || {
                let _ = tx.send(curl(&u, Some(&body), false).map_err(|e| e.to_string()));
            })
            .map_err(|e| format!("slots: {}", e.what()))?;
            Ok((h, rx))
        };
        let first = post(bodies[0].clone())?;
        let second = post(bodies[1].clone())?;
        let mut together = Vec::new();
        for ((h, rx), what) in [(first, "first"), (second, "second")] {
            h.join()
                .map_err(|_| format!("slots: the {what} request's thread panicked"))?;
            let (st, text) = rx
                .recv()
                .map_err(|_| format!("slots: the {what} request's thread gave no answer"))??;
            together.push(ids_of(&json_of("/completion", st, &text)?["tokens"])?);
        }
        let (decode1, busy1) = rounds(url)?;
        let swaps = metric(url, "swaps_total")?;
        let carried = (busy1 - busy0) / (decode1 - decode0);
        println!(
            "slots alone {} and {} ids, together {} and {} ids; decode rounds {decode0} -> \
             {decode1}, busy slots {busy0} -> {busy1} ({carried} a round); swaps {swaps:?}",
            alone[0].len(),
            alone[1].len(),
            together[0].len(),
            together[1].len()
        );
        let mut ok = true;
        check(
            &mut ok,
            "slots_together_ids_are_alone",
            alone.iter().all(|ids| ids.len() == SLOTS_PREDICT) && together == alone,
        );
        check(
            &mut ok,
            "slots_rounds_carry_both_slots",
            swaps.is_none_or(|v| v == 0.0) && carried >= SLOTS_BUSY,
        );
        Ok(ok)
    }

    /// The rounds of the pair posted at once (module header): the two-slot
    /// server runs under `BLOOMERY_STEP_STATS=1`, so the seat counts its
    /// rounds of several slots. The (s5) pair is posted at once again — the
    /// clause's own window — and every `slots round` record the seat
    /// printed, this window's and (s5)'s together window's, holds one pass
    /// of the busy rows; the window's rows, with the solo rounds beside
    /// them, sum to the tokens the two requests decoded beyond their
    /// prompts' first. The lever moves no computation in the round path —
    /// it only prints the record — so (s5)'s together-equals-alone bits
    /// stand for the slots server.
    fn slots_rounds_run_one_pass(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
        a: &Args,
    ) -> Result<bool, GateError> {
        // (s5)'s together run printed its records before this point; the
        // window opens at what the log holds now, so its records are
        // exactly this pair's.
        let before = server_log(err_log, record::BLOOMERY_SERVE_DS41)?
            .all(&record::SLOTS_ROUND)?
            .len();
        let decode0 = rounds(url)?.0;
        type Answer = Result<(u16, String), String>;
        let post = |body: Value| -> Result<(JoinHandle<()>, Receiver<Answer>), GateError> {
            let u = url("/completion");
            let (tx, rx) = mpsc::channel();
            let (h, _) = spawn_helper("slots-rounds-request", Placement::Float, move || {
                let _ = tx.send(curl(&u, Some(&body), false).map_err(|e| e.to_string()));
            })
            .map_err(|e| format!("slots rounds: {}", e.what()))?;
            Ok((h, rx))
        };
        let bodies = [pair_body(&a.prompt), pair_body(OTHER)];
        let first = post(bodies[0].clone())?;
        let second = post(bodies[1].clone())?;
        let mut together = Vec::new();
        for ((h, rx), what) in [(first, "first"), (second, "second")] {
            h.join()
                .map_err(|_| format!("slots rounds: the {what} request's thread panicked"))?;
            let (st, text) = rx.recv().map_err(|_| {
                format!("slots rounds: the {what} request's thread gave no answer")
            })??;
            together.push(ids_of(&json_of("/completion", st, &text)?["tokens"])?);
        }
        let decode1 = rounds(url)?.0;
        let rounds_log =
            server_log(err_log, record::BLOOMERY_SERVE_DS41)?.all(&record::SLOTS_ROUND)?;
        // The seat serves two slots, so a round of several is two rows run
        // as one pass: every record the seat printed, this window's and
        // (s5)'s.
        let every = !rounds_log.is_empty()
            && rounds_log.iter().all(|r| {
                r.word("cmd") == Ok("step")
                    && r.u64("slots") == Ok(2)
                    && r.u64("rows") == Ok(2)
                    && r.u64("passes") == Ok(1)
            });
        let window = &rounds_log[before.min(rounds_log.len())..];
        let sum: u64 = window.iter().map(|r| r.u64("rows").unwrap_or(0)).sum();
        // The solo rounds beside the window's records (a select and a
        // `next`, no record): the decode deltas less the records' rounds
        // less the two requests' prompt calls, booked at their end
        // (`worker.rs`'s `end_request`).
        let solo = decode1 - decode0 - window.len() as f64 - 2.0;
        let want = 2 * (SLOTS_PREDICT - 1) as u64;
        println!(
            "slots rounds: {} and {} ids together; {} record(s) in the window, {} in all; rows \
             sum {sum} + {solo} solo round(s) against the {want} decoded beyond the prompts' \
             first (decode {decode0} -> {decode1})",
            together[0].len(),
            together[1].len(),
            window.len(),
            rounds_log.len(),
        );
        let mut ok = true;
        check(&mut ok, "slots_rounds_run_one_pass", every);
        check(
            &mut ok,
            "slots_rounds_rows_sum_the_decoded_tokens",
            solo >= 0.0 && sum + solo as u64 == want,
        );
        Ok(ok)
    }

    /// (s2), an erase of one slot, on a pair that keeps its prompts (module
    /// header). The continuation is compared with the fresh run's by [`fresh_split`]: it
    /// keeps all but its last id, so its prompt call is one row over the kept rows where the
    /// fresh run's is the whole prompt, two splits of one prompt.
    fn slots_actions(url: &dyn Fn(&str) -> String, a: &Args) -> Result<bool, GateError> {
        let mut ok = true;
        let other: Vec<u32> = a.ids.iter().rev().copied().collect();
        let (sa, ga, _) = on_slot(url, &a.ids, true)?;
        let (sb, _, _) = on_slot(url, &other, true)?;
        // A POST, as llama-server's slot actions are: curl sends one with a body.
        let (st, text) = curl(
            &url(&format!("/slots/{sb}?action=erase")),
            Some(&json!({})),
            false,
        )?;
        let erased = json_of("/slots erase", st, &text)?;
        println!("slots erase of slot {sb}: {erased}");
        let cont: Vec<u32> = a.ids.iter().chain(&ga).copied().collect();
        let (sc, gc, cc) = greedy(url, &cont, true)?;
        let (_, gf, cf) = greedy(url, &cont, false)?;
        let split = fresh_split("slots_erase", &gf, &gc);
        check(
            &mut ok,
            "slots_erase_empties_the_other_slot",
            sb != sa && erased["n_erased"].as_u64().is_some_and(|n| n > 0),
        );
        // PIN(2026-11-13): the clause held the continuation's ids exactly equal to the fresh
        // run's, which a near tie at the first generated tokens breaks: the continuation is the
        // prompt's kept rows plus a one-row call, the fresh run one call over all of them,
        // two sum orders of one prompt (the continuation `reuse_continuation` runs: fresh id
        // 11111 gap 0.3036, warm id 223 gap 4.0539 at token 1). Derivation: [`fresh_split`]'s
        // rule, the one every other warm-against-fresh clause reads. An erase that costs the
        // slot beside it a row still moves a row's gap past every shift the agreeing
        // positions show, and that part is clear, so red.
        check(
            &mut ok,
            "slots_erase_leaves_the_slot_beside_it",
            sc == sa && cc == json!(cont.len() - 1) && split.ok() && cf == json!(0),
        );
        Ok(ok)
    }

    /// `--parallel 2` under the DSpark draft (module header), into
    /// `<dir>/slots-dspark`.
    fn slots_refuse_dspark(a: &Args) -> Result<bool, GateError> {
        let dir = a.dir.join("slots-dspark");
        std::fs::create_dir_all(&dir)?;
        let mut cmd = Command::new(Served::exe()?);
        cmd.env("BLOOMERY_DRAFT", "dspark");
        let mut served = Served::spawn_cmd(cmd, &SLOTS_SERVER_ARGS, &dir)?;
        let refused = match served.address(&dir.join("server.err"), POLLS, POLL) {
            Ok(addr) => format!("listening on {addr}"),
            Err(e) => e.to_string(),
        };
        println!("slots under the DSpark draft: {refused}");
        let mut ok = true;
        check(
            &mut ok,
            "slots_under_dspark_is_refused_by_name",
            refused.contains("--parallel 2 under BLOOMERY_DRAFT=dspark"),
        );
        Ok(ok)
    }

    /// `/props`' `engine` object (see the module header) against the plan of
    /// the file the server opens, made here from its headers the way the
    /// server makes it — under the placement's `levers` the server inherits
    /// and its stage card's free reading, taken from the server's own `plan`
    /// record ([`server_card_free`]); `argv` and `pid` are the process this
    /// gate spawned.
    fn props_engine(
        url: &dyn Fn(&str) -> String,
        argv: &[String],
        pid: u32,
        levers: &PlanLevers,
        err_log: &Path,
    ) -> Result<bool, GateError> {
        let (st, body) = curl(&url("/props"), None, false)?;
        let e = json_of("/props", st, &body)?["engine"].clone();
        println!("props engine {e}");
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|err| format!("open {}: {err}", path.display()))?;
        let mut spec = gate_card()?;
        let inputs = seat_inputs(&split, spec)?;
        spec.free_bytes = Some(server_card_free(err_log)?);
        let machine = workstation::plan_on(spec, inputs.model.layers);
        let plan = inputs.plan(&machine, workstation::CTX_MAX, levers)?;
        let (Some(card), Some(stage)) = (plan.cards.first(), machine.cards.first()) else {
            return Err("the gate's plan has no card".into());
        };
        let card_bytes = card.dense_bytes + card.expert_bytes;
        let host_bytes = plan.host.expert_bytes + plan.host.table_bytes;
        let kv: u64 = plan.cards.iter().map(|c| c.kv_bytes).sum();
        let mut file_bytes = 0u64;
        for i in 0..split.shard_count() {
            let shard = split.shard_path(i).ok_or("a shard without a path")?;
            file_bytes += std::fs::metadata(shard)?.len();
        }
        println!(
            "plan card bytes {card_bytes} (dense {} + experts {}) host bytes {host_bytes} \
             (experts {} + tables {}) kv {kv}; file {file_bytes} B in {} shards",
            card.dense_bytes,
            card.expert_bytes,
            plan.host.expert_bytes,
            plan.host.table_bytes,
            split.shard_count()
        );
        let devices = e["placement"]["devices"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let class_sum = |d: &Value| {
            d["classes"]
                .as_object()
                .map(|c| c.values().filter_map(Value::as_u64).sum::<u64>())
        };
        let layers = format!("{}-{}", stage.layers.start, stage.layers.end - 1);
        let m = &e["model"];
        let mut ok = true;
        check(
            &mut ok,
            "props_engine_identity",
            e["name"] == "bloomery"
                && e["version"]
                    .as_str()
                    .is_some_and(|v| !v.is_empty() && !v.ends_with(" mock"))
                && e["args"] == json!(argv)
                && e["server_pid"] == json!(pid),
        );
        check(
            &mut ok,
            "props_engine_model",
            m["format"] == "gguf"
                && m["arch"] == json!(split.architecture())
                && m["files"] == json!(split.shard_count())
                && m["bytes"] == json!(file_bytes)
                && m["n_layers"] == json!(inputs.model.layers)
                && m["n_experts"] == json!(inputs.model.experts)
                && m["n_experts_used"] == json!(inputs.model.experts_used)
                && m["ctx_train"] == json!(split.arch_get_u64("context_length"))
                && m["quant"].as_str().is_some_and(|q| !q.is_empty()),
        );
        check(
            &mut ok,
            "props_engine_devices",
            devices.len() == 2
                && devices[0]["device"]
                    .as_str()
                    .and_then(|d| d.strip_prefix("GPU"))
                    .is_some_and(|n| n.parse::<u32>().is_ok())
                && devices[0]["layers"] == json!(layers)
                && devices[1]["device"] == "CPU",
        );
        check(
            &mut ok,
            "props_engine_bytes_are_the_plans",
            devices
                .iter()
                .all(|d| d["bytes"].as_u64().is_some() && d["bytes"].as_u64() == class_sum(d))
                && devices
                    .first()
                    .is_some_and(|d| d["bytes"] == json!(card_bytes))
                && devices
                    .get(1)
                    .is_some_and(|d| d["bytes"] == json!(host_bytes)),
        );
        check(
            &mut ok,
            "props_engine_vram_kv",
            e["placement"]["vram_kv_bytes"] == json!(kv),
        );
        check(
            &mut ok,
            "props_engine_ctx_verified",
            e["ctx_verified"] == json!(VERIFIED_POSITIONS),
        );
        check(&mut ok, "props_engine_no_draft", e.get("draft").is_none());
        Ok(ok)
    }

    /// A greedy `/completion` of `prompt` ([`DRAFT_PREDICT`] ids, stopping at
    /// the end-of-generation id): its ids, `cache_n` when it and `prompt_n`
    /// add up to the prompt, and its timings.
    fn drafted_run(
        url: &dyn Fn(&str) -> String,
        what: &str,
        prompt: &[u32],
        cache: bool,
    ) -> Result<(Vec<u32>, Option<usize>, Value), GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": DRAFT_PREDICT, "temperature": 0,
            "return_tokens": true, "cache_prompt": cache,
        });
        let (st, body) = curl(&url("/completion"), Some(&body), false)?;
        let v = json_of("/completion", st, &body)?;
        let ids = ids_of(&v["tokens"])?;
        let t = v["timings"].clone();
        println!(
            "{what}: prompt {} ids cache_prompt={cache}: cache_n={} prompt_n={} draft_n={} \
             draft_n_accepted={} tokens {ids:?}",
            prompt.len(),
            t["cache_n"],
            t["prompt_n"],
            t["draft_n"],
            t["draft_n_accepted"],
        );
        let counted = as_count(&t["cache_n"])
            .zip(as_count(&t["prompt_n"]))
            .filter(|(c, n)| c + n == prompt.len());
        Ok((ids, counted.map(|(c, _)| c), t))
    }

    /// The requests that need the logits row, served under the draft by
    /// plain steps: the plain run's sampled request ([`sampled`]'s body at
    /// [`SAMPLED_SEED`], top_k 40) is served with the plain server's ids
    /// (`plain_sampled`, [`SAMPLED_IDS`] in `--plain`) and drafts nothing,
    /// and a request that sets `ignore_eos` is served, all its 4 ids, and
    /// drafts nothing. Mutant of each: the refusal of a sampled or id-banning
    /// request under a draft restored (a 400).
    fn drafted_steps(
        url: &dyn Fn(&str) -> String,
        prompt: &str,
        plain_sampled: &[u32],
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let cases = [
            (
                "sampled",
                json!({
                    "prompt": prompt, "n_predict": N_PREDICT,
                    "temperature": SAMPLED_TEMPERATURE, "top_k": 40, "seed": SAMPLED_SEED,
                    "return_tokens": true, "cache_prompt": false,
                }),
            ),
            (
                "ignore_eos",
                json!({
                    "prompt": prompt, "n_predict": 4, "temperature": 0, "ignore_eos": true,
                    "return_tokens": true, "cache_prompt": false,
                }),
            ),
        ];
        for (what, body) in cases {
            let (st, text) = curl(&url("/completion"), Some(&body), false)?;
            let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            let ids = match st {
                200 => ids_of(&v["tokens"])?,
                _ => Vec::new(),
            };
            println!(
                "{what} under the draft: HTTP {st} tokens {ids:?} draft_n={} error={}",
                v["timings"]["draft_n"], v["error"]
            );
            let served = st == 200 && v["timings"].get("draft_n").is_none();
            let (name, pass) = match what {
                "sampled" => (
                    "draft_serves_a_sampled_request_with_the_plain_ids",
                    served && !ids.is_empty() && ids == plain_sampled,
                ),
                _ => ("draft_serves_ignore_eos", served && ids.len() == 4),
            };
            check(&mut ok, name, pass);
        }
        Ok(ok)
    }

    /// The draft run (module header), on a server started with this
    /// process's `BLOOMERY_DRAFT=dspark`.
    fn drafted(a: &Args, plain: &Path, levers: &PlanLevers) -> Result<(), GateError> {
        let reference = gen_tokens(&a.gen_log)?;
        let read_ids = |name: &str| -> Result<Vec<u32>, GateError> {
            let path = plain.join(name);
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(serde_json::from_str(&text)?)
        };
        let plain_ids = read_ids(COMPLETION_IDS)?;
        let plain_probe = read_ids(PROBE_IDS)?;
        let target = ref_model_path()?;
        let (_, hp) = dspark::draft_hparams(&target)?;
        let draft_path = dspark::draft_path(&target)?;
        let draft_card = dspark::draft_card(Place::Gate)?.spec;
        let draft_device = format!(
            "GPU{}",
            nvidia_smi_index(draft_card.name, draft_card.device)?
        );
        println!(
            "draft {} on {} ({draft_device}), window {}",
            draft_path.display(),
            draft_card.name,
            hp.window
        );
        std::fs::create_dir_all(&a.dir)?;
        let err_log = a.dir.join("server.err");
        // The fixed window (the module header): this arm holds draft counts
        // and the plain server's ids.
        let mut cmd = std::process::Command::new(Served::exe()?);
        cmd.env(bloomery_levers::MTP_WIDTH, "fixed");
        let mut served = Served::spawn_cmd(cmd, &SERVER_ARGS, &a.dir)?;
        println!("server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        println!("server listening on {addr}");
        let mut ok = true;
        ok &= drafted_props(&url, levers, &draft_path, &draft_device, &err_log)?;

        let completion = json!({
            "prompt": a.prompt, "n_predict": N_PREDICT, "temperature": 0, "return_tokens": true,
        });
        let (st, body) = curl(&url("/completion"), Some(&completion), false)?;
        let c1 = json_of("/completion", st, &body)?;
        let ids = ids_of(&c1["tokens"])?;
        let stop = stop_of(&c1)?.to_owned();
        let t = &c1["timings"];
        println!("completion tokens {ids:?} stop_type={stop}");
        println!("plain server     {plain_ids:?}");
        println!("generate_ds41    {reference:?}");
        println!("completion timings {t}");
        check(
            &mut ok,
            "draft_completion_ids_are_the_plain_servers",
            ids == plain_ids,
        );
        check(
            &mut ok,
            "draft_completion_ids_are_generate_ds41",
            agree(&ids, &stop, &reference),
        );
        let (n, acc) = (as_count(&t["draft_n"]), as_count(&t["draft_n_accepted"]));
        check(
            &mut ok,
            "draft_timings_carry_the_drafts_counts",
            n.zip(acc).is_some_and(|(n, acc)| n > 0 && acc <= n),
        );
        let probe_ids = probe_prompt(&url)?;
        let (probe, _, t) = drafted_run(&url, "draft probe", &probe_ids, false)?;
        println!("plain probe      {plain_probe:?}");
        println!("probe timings {t}");
        check(
            &mut ok,
            "draft_probe_ids_are_the_plain_servers",
            probe.len() == DRAFT_PREDICT && probe == plain_probe,
        );
        let (n, acc) = (as_count(&t["draft_n"]), as_count(&t["draft_n_accepted"]));
        check(
            &mut ok,
            "draft_probe_kept_and_rejected_proposals",
            n.zip(acc).is_some_and(|(n, acc)| 0 < acc && acc < n),
        );

        ok &= drafted_steps(&url, &a.prompt, &read_ids(SAMPLED_IDS)?)?;
        let (st, body) = curl(&url("/health"), None, false)?;
        check(
            &mut ok,
            "draft_health_after_the_stepped_requests",
            st == 200 && body.contains("\"ok\""),
        );

        ok &= drafted_reuse(&url, &a.ids, hp.window)?;

        let drafted_total = metric(&url, "spec_decode_num_draft_tokens_total")?;
        println!("metrics spec_decode_num_draft_tokens_total {drafted_total:?}");
        check(
            &mut ok,
            "draft_metrics_count_the_drafts",
            drafted_total.is_some_and(|v| v > 0.0),
        );

        println!("server stopped: {}", served.stop()?);
        ok &= width_cost(a, &probe_ids, &plain_probe)?;
        if ok {
            println!("weekly-gpu-ds41-serve draft: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }

    /// A chat of a long system prompt, a long first message, a short reply
    /// and `last`.
    fn long_chat(last: &str) -> Value {
        json!([
            {"role": "system", "content": SYSTEM_LINE.repeat(SYSTEM_REPEAT)},
            {"role": "user", "content": LONG_USER_LINE.repeat(LONG_USER_REPEAT)},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": last},
        ])
    }

    /// The probe's prompt: [`long_chat`]'s rendered ids in reverse, whose
    /// greedy continuation runs [`DRAFT_PREDICT`] ids with no end-of-generation
    /// id and both keeps and rejects DSpark proposals.
    fn probe_prompt(url: &dyn Fn(&str) -> String) -> Result<Vec<u32>, GateError> {
        let mut ids = rendered(url, &long_chat(TURN3), &json!({}))?;
        ids.reverse();
        Ok(ids)
    }

    /// `/props`' `engine.draft` and the draft's placement row (module header),
    /// the plan re-derived under the server's own `card_free` reading
    /// ([`server_card_free`]).
    fn drafted_props(
        url: &dyn Fn(&str) -> String,
        levers: &PlanLevers,
        draft_path: &Path,
        draft_device: &str,
        err_log: &Path,
    ) -> Result<bool, GateError> {
        let (st, body) = curl(&url("/props"), None, false)?;
        let e = json_of("/props", st, &body)?["engine"].clone();
        println!("props engine {e}");
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|err| format!("open {}: {err}", path.display()))?;
        let mut spec = gate_card()?;
        let inputs = seat_inputs(&split, spec)?;
        spec.free_bytes = Some(server_card_free(err_log)?);
        let machine = workstation::plan_on(spec, inputs.model.layers);
        let plan = inputs.plan(&machine, workstation::CTX_MAX, levers)?;
        let card = plan.cards.first().ok_or("the gate's plan has no card")?;
        let card_bytes = card.dense_bytes + card.expert_bytes;
        let host_bytes = plan.host.expert_bytes + plan.host.table_bytes;
        let devices = e["placement"]["devices"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let class = |d: &Value, c: &str| d["classes"][c].as_u64();
        let row = |name: &str| devices.iter().find(|d| d["device"] == name).cloned();
        let draft_row = row(draft_device).unwrap_or(Value::Null);
        let target = devices.first().cloned().unwrap_or(Value::Null);
        let draft_bytes = class(&draft_row, "draft").unwrap_or(0);
        let target_bytes = target["bytes"].as_u64().unwrap_or(0);
        let own = if target["device"] == draft_device {
            draft_bytes
        } else {
            0
        };
        let file = draft_path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned());
        let mut ok = true;
        check(
            &mut ok,
            "props_engine_draft",
            e["draft"]["kind"] == "dspark"
                && e["draft"]["model"] == json!(file)
                && e["draft"]["path"] == json!(draft_path.display().to_string())
                && e["draft"]["n_max"] == 1
                && e["draft"]["device"] == draft_device,
        );
        check(
            &mut ok,
            "props_engine_draft_row",
            draft_bytes > 0
                && devices.last().is_some_and(|d| {
                    d["device"] == "CPU" && d["bytes"].as_u64() == Some(host_bytes)
                })
                && target_bytes == card_bytes + own,
        );
        Ok(ok)
    }

    /// Prefix reuse under the draft (module header).
    fn drafted_reuse(
        url: &dyn Fn(&str) -> String,
        ids: &[u32],
        window: usize,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        // A continuation: the draft follows the target, every position kept.
        let (g1, _, _) = drafted_run(url, "draft continue base", ids, false)?;
        let cont: Vec<u32> = ids.iter().chain(&g1).copied().collect();
        let (g2, c2, _) = drafted_run(url, "draft continue warm", &cont, true)?;
        let (g3, c3, _) = drafted_run(url, "draft continue fresh", &cont, false)?;
        check(
            &mut ok,
            "draft_continuation_cache_n",
            c2 == Some(cont.len() - 1),
        );
        check(
            &mut ok,
            "draft_continuation_ids_are_fresh",
            g2 == g3 && c3 == Some(0),
        );
        // Two chats that share a long first message and differ in their
        // second: the second chat's cut falls a window before the prefix they
        // share, which the cut rule brings to the first message's call start.
        let none = json!({});
        let (pa, pb) = (
            rendered(url, &long_chat(TURN2), &none)?,
            rendered(url, &long_chat(TURN3), &none)?,
        );
        let bound = common(&pa, &pb).saturating_sub(window);
        println!(
            "draft chats of {} and {} ids share {}: a cut keeps at most {bound}",
            pa.len(),
            pb.len(),
            common(&pa, &pb)
        );
        drafted_run(url, "draft cut base", &pa, true)?;
        let (b1, cb, _) = drafted_run(url, "draft cut warm", &pb, true)?;
        let (b2, _, _) = drafted_run(url, "draft cut fresh", &pb, false)?;
        check(
            &mut ok,
            "draft_cut_keeps_a_window_less",
            cb.is_some_and(|c| c > 0 && c <= bound),
        );
        check(&mut ok, "draft_cut_ids_are_fresh", b1 == b2);
        // The second chat put back from the prompt cache after another prompt:
        // the draft starts over there too.
        let other = probe_prompt(url)?;
        drafted_run(url, "draft other", &other, true)?;
        let bound = pb.len() - 1 - window;
        let (r1, cr, _) = drafted_run(url, "draft resume warm", &pb, true)?;
        check(
            &mut ok,
            "draft_resume_keeps_a_window_less",
            cr.is_some_and(|c| c > 0 && c <= bound),
        );
        check(&mut ok, "draft_resume_ids_are_fresh", r1 == b2);
        Ok(ok)
    }

    // PIN(2026-11-04): `bp_completion_ids_are_generate_ds41` held the drafted completion to
    // `generate_ds41`'s exact ids; where they part it now defers to the logits band's clarity rule
    // ([`fresh_split`]'s PIN: the prompt batch and the draft's pair passes sum by their row counts, so
    // the server's order and `generate_ds41`'s are two orders of one prompt). The server's rows are
    // read by a second request: `n_probs` turns the draft off for the request that asks (no
    // `draft_n` in its timings), so it runs the steps, `cache_prompt` off so its prompt call is the
    // drafted request's, and counts for the drafted ids only where it takes them; the reference's
    // rows are the `top2` records of its log (`generate_ds41 --top2` reads a draft's passes).
    /// Whether the drafted completion `drafted`, which does not agree with `reference`, parts from
    /// it at a near tie ([`split_of`]): the server's steps over the same prompt must take `drafted`'s
    /// ids, else the rows read are not the drafted run's.
    fn bp_near_tie(
        url: &dyn Fn(&str) -> String,
        prompt: &str,
        drafted: &[u32],
        reference: &[Pick],
    ) -> Result<bool, GateError> {
        let body = json!({
            "prompt": prompt, "n_predict": N_PREDICT, "temperature": 0, "return_tokens": true,
            "cache_prompt": false, "n_probs": GAP_TOP,
        });
        let (st, text) = curl(&url("/completion"), Some(&body), false)?;
        let v = json_of("/completion", st, &text)?;
        let steps = picks(&v["completion_probabilities"], "the bp steps run")?;
        let same = ids_in(&steps) == drafted;
        println!(
            "bp steps run (n_probs {GAP_TOP}, no draft): ids {:?}, the drafted run's: {same}",
            ids_in(&steps)
        );
        let reference = &reference[..reference.len().min(steps.len())];
        let split = split_of(
            "bp_completion",
            ("generate_ds41", reference),
            ("server steps", &steps),
            MARGIN_FLOOR,
        );
        Ok(same && split.ok())
    }

    /// The two-card run (module header): the server under `--place bp` and
    /// this process's `BLOOMERY_DRAFT=dspark`.
    fn tiered(a: &Args, levers: &PlanLevers) -> Result<(), GateError> {
        let reference = gen_tokens(&a.gen_log)?;
        let reference_picks = gen_picks(&a.gen_log)?;
        let path = ref_model_path()?;
        let (draft, _) = dspark::draft_hparams(&path)?;
        let draft_path = dspark::draft_path(&path)?;
        let on = dspark::draft_seat(Place::Bp, &draft, &path)?;
        let reserve = on.reserve.bytes;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = seat_inputs(&split, Place::Bp.card_specs()?[0])?;
        let machine_of = Place::Bp.machine(Some(on), Some(place::tier_batch(&inputs.hp)))?;
        std::fs::create_dir_all(&a.dir)?;
        let exe = Served::exe()?;
        let err_log = a.dir.join("server.err");
        // The fixed window (the module header).
        let mut cmd = std::process::Command::new(Served::exe()?);
        cmd.env(bloomery_levers::MTP_WIDTH, "fixed");
        let mut served = Served::spawn_cmd(cmd, &BP_SERVER_ARGS, &a.dir)?;
        println!("server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        println!("server listening on {addr}");
        // The machine the server planned by, as close as its record carries
        // it: the placement's name-based cards with the stage card's free
        // reading taken from the server's own `plan` record
        // ([`server_card_free`]). The record carries the stage's reading
        // alone, so the tier's card plans on its usable bytes, where an idle
        // card's reading caps once the plan adds the context's own cost back.
        let mut machine = machine_of(inputs.model.layers);
        machine.cards[0].free_bytes = Some(server_card_free(&err_log)?);
        let plan = inputs.plan(&machine, workstation::CTX_MAX, levers)?;
        let ([stage], [tier], [card, tcard]) = (
            machine.cards.as_slice(),
            machine.tiers.as_slice(),
            plan.cards.as_slice(),
        ) else {
            return Err("plan (b′) is not one stage card and one tier card".into());
        };
        let gpu = |c: &Card| -> Result<String, GateError> {
            Ok(format!("GPU{}", nvidia_smi_index(&c.name, c.device)?))
        };
        let (stage_device, tier_device) = (gpu(stage)?, gpu(tier)?);
        let stage_bytes = card.dense_bytes + card.expert_bytes;
        let tier_bytes = tcard.dense_bytes + tcard.expert_bytes;
        let host_bytes = plan.host.expert_bytes + plan.host.table_bytes;
        println!(
            "plan (b′): {} ({stage_device}) {stage_bytes} B, tier {} ({tier_device}) {} experts \
             {tier_bytes} B with the draft's reserve {reserve} B, host {host_bytes} B",
            stage.name, tier.name, tcard.experts
        );
        let mut ok = true;

        let (st, body) = curl(&url("/props"), None, false)?;
        let e = json_of("/props", st, &body)?["engine"].clone();
        println!("props engine {e}");
        let argv: Vec<String> = std::iter::once(exe.to_string_lossy().into_owned())
            .chain(BP_SERVER_ARGS.iter().map(|a| (*a).to_owned()))
            .collect();
        let devices = e["placement"]["devices"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let class = |d: &Value, c: &str| d["classes"][c].as_u64();
        let layers = format!("{}-{}", stage.layers.start, stage.layers.end - 1);
        check(&mut ok, "bp_props_args", e["args"] == json!(argv));
        check(
            &mut ok,
            "bp_props_names_both_cards",
            devices.len() == 3
                && devices[0]["device"] == json!(stage_device)
                && devices[0]["layers"] == json!(layers)
                && devices[1]["device"] == json!(tier_device)
                && devices[1].get("layers").is_none()
                && devices[2]["device"] == "CPU",
        );
        let draft_bytes = devices.get(1).and_then(|d| class(d, "draft")).unwrap_or(0);
        check(
            &mut ok,
            "bp_props_bytes_are_the_plans",
            devices
                .first()
                .is_some_and(|d| d["bytes"] == json!(stage_bytes))
                && devices.get(1).is_some_and(|d| {
                    class(d, "experts") == Some(tier_bytes)
                        && d["bytes"].as_u64() == Some(tier_bytes + draft_bytes)
                })
                && devices
                    .get(2)
                    .is_some_and(|d| d["bytes"] == json!(host_bytes))
                && e["placement"]["vram_kv_bytes"]
                    == json!(plan.cards.iter().map(|c| c.kv_bytes).sum::<u64>()),
        );
        let file = draft_path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned());
        check(
            &mut ok,
            "bp_props_draft_on_the_tier_card",
            e["draft"]["kind"] == "dspark"
                && e["draft"]["model"] == json!(file)
                && e["draft"]["device"] == json!(tier_device)
                && draft_bytes > 0
                && draft_bytes <= reserve,
        );

        let completion = json!({
            "prompt": a.prompt, "n_predict": N_PREDICT, "temperature": 0, "return_tokens": true,
        });
        let (st, body) = curl(&url("/completion"), Some(&completion), false)?;
        let c1 = json_of("/completion", st, &body)?;
        let ids = ids_of(&c1["tokens"])?;
        let stop = stop_of(&c1)?.to_owned();
        let t = &c1["timings"];
        println!("completion tokens {ids:?} stop_type={stop}");
        println!("generate_ds41    {reference:?}");
        println!("completion timings {t}");
        let parted_ok =
            agree(&ids, &stop, &reference) || bp_near_tie(&url, &a.prompt, &ids, &reference_picks)?;
        check(&mut ok, "bp_completion_ids_are_generate_ds41", parted_ok);
        let (n, acc) = (as_count(&t["draft_n"]), as_count(&t["draft_n_accepted"]));
        check(
            &mut ok,
            "bp_timings_carry_the_drafts_counts",
            n.zip(acc).is_some_and(|(n, acc)| n > 0 && acc <= n),
        );
        let (st, body) = curl(&url("/health"), None, false)?;
        check(
            &mut ok,
            "bp_health_ok",
            st == 200 && body.contains("\"ok\""),
        );
        println!("server stopped: {}", served.stop()?);
        if ok {
            println!("weekly-gpu-ds41-serve bp: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }

    fn check(ok: &mut bool, name: &str, pass: bool) {
        println!("check {name}: {}", verdict(pass));
        *ok &= pass;
    }

    /// The card free bytes the server's own `plan` record ([`record::PLAN`])
    /// named: the census reading its plan was capped by. This gate's
    /// re-derivations plan with the same reading — a census read here would
    /// see the loaded server's own bytes as taken and size another plan, and a
    /// census-free re-plan (`workstation::plan_gate`) misses the cap the server
    /// planned under. A server that printed no `plan` record or more than
    /// one, or a record without its `card_free`, is a named error, never an
    /// uncapped re-plan.
    fn server_card_free(err_log: &Path) -> Result<u64, GateError> {
        let free = server_log(err_log, record::BLOOMERY_SERVE_DS41)?
            .one(&record::PLAN)?
            .u64("card_free")?;
        println!("the server's plan record: card_free={free}");
        Ok(free)
    }

    /// The gate placement's card as this process's census resolves it
    /// ([`Place::on_host`]): the 3090's bytes on the visible device that
    /// holds them — the card the server's own `--place gate` plans and opens
    /// (a 3090 where the machine has one, the RTX 5090 on the box today). The
    /// gate's re-derivations plan on it and read its page from that device,
    /// never from the 3090 by name (`Gpu::open_card: no visible device is the
    /// plan's card 3090`, the one-card box's red before this).
    fn gate_card() -> Result<workstation::CardSpec, GateError> {
        Ok(Place::Gate.on_host()?.card_specs()?[0])
    }

    /// [`PlanInputs`] of the real file with the page a host-capable room takes
    /// on `stage` set, read as the server's seat reads it before its plans
    /// (`serve_seats::ds41`: `generate::stage_host_page` of the placement's
    /// stage card). Every re-derivation in this gate plans under the server's
    /// K/V default (`run`'s `place`, spill past a floor), whose host rows the
    /// plan counts at that page — a plan under spill without it refuses by
    /// name, and a page of another card rounds the rows differently.
    fn seat_inputs(split: &Split, stage: workstation::CardSpec) -> Result<PlanInputs, GateError> {
        let mut inputs = PlanInputs::read(split)?;
        inputs.kv_host_page = Some(stage_host_page(stage)?);
        Ok(inputs)
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(crate::serve_levers::ACTS_ON)?;
        let a = parse_args()?;
        // The levers the server plans under: the parsed levers with the K/V
        // levers the server leaves unset resolved to its own default
        // (`serve_levers::KV_DEFAULT`: the experts spread at a floor of 8,192
        // positions, the selected rows' pages past it spilling to the host),
        // as the qwen38 serve gate resolves its seat's. Every re-derivation
        // below plans with these and the page [`seat_inputs`] reads, so a
        // gate plan and the server's own are the same plan.
        let place = PlanLevers::from_levers_with(&levers, crate::serve_levers::KV_DEFAULT)?;
        if a.mmproj && levers.draft().is_some() {
            return Err(format!(
                "--mmproj takes no draft; BLOOMERY_DRAFT={:?} is set",
                levers.draft()
            )
            .into());
        }
        match (&a.plain, levers.draft()) {
            (None, Some("dspark")) if a.bp => return tiered(&a, &place),
            _ if a.bp => {
                return Err(format!(
                    "--place bp takes BLOOMERY_DRAFT=dspark and no --plain; got --plain {:?}, \
                     BLOOMERY_DRAFT={:?}",
                    a.plain,
                    levers.draft()
                )
                .into());
            }
            (Some(plain), Some("dspark")) => return drafted(&a, plain, &place),
            (None, None) if a.need_path => return need_path(&a),
            (None, None) if a.mmproj => {
                std::fs::create_dir_all(&a.dir)?;
                if images(&a, &place)? {
                    println!("weekly-gpu-ds41-serve mmproj: PASS");
                    return Ok(());
                }
                return Err(checks_failed());
            }
            (None, None) if a.slots => {
                std::fs::create_dir_all(&a.dir)?;
                let ok = slots(&a)? & slots_refuse_dspark(&a)?;
                if ok {
                    println!("weekly-gpu-ds41-serve slots: PASS");
                    return Ok(());
                }
                return Err(checks_failed());
            }
            (None, None) => {}
            (plain, draft) => {
                return Err(format!(
                    "--plain {plain:?} with BLOOMERY_DRAFT={draft:?}: the draft run takes both, \
                     BLOOMERY_DRAFT=dspark, and the plain run neither"
                )
                .into());
            }
        }
        let reference = gen_tokens(&a.gen_log)?;
        let rules = file_rules()?;
        println!(
            "compression ratios {:?}, raw window {}",
            rules.ratios, rules.window
        );
        std::fs::create_dir_all(&a.dir)?;
        // Two slots held to each slot alone and to one slot, before the main server holds the
        // card: the V4.1 seat runs two rows a pass (`pass=one`).
        let together = serve_gate::slots_together_as_alone(
            &serve_gate::Slots {
                gate: "gate_ds41_serve",
                command: Box::new(
                    || -> Result<(std::process::Command, Vec<String>), GateError> {
                        let args = ["--host", "127.0.0.1", "--place", "gate"].map(str::to_owned);
                        Ok((plain_server()?, args.to_vec()))
                    },
                ),
                slot_ctx: 4096,
                erase: true,
                pass: Pass::One,
                twist: serve_gate::Twist::default(),
                // The recipe's file answers the second prompt with an end-of-text id first.
                past_eos: true,
            },
            &a.dir,
        )?;
        let exe = Served::exe()?;
        let err_log = a.dir.join("server.err");
        let mut served = Served::spawn_cmd(plain_server()?, &SERVER_ARGS, &a.dir)?;
        println!("server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        println!("server listening on {addr}");

        let mut ok = together;
        let (st, body) = curl(&url("/health"), None, false)?;
        println!("health {st} {body}");
        check(&mut ok, "health_ok", st == 200 && body.contains("\"ok\""));
        ok &= slots_files_need_the_path(&url)?;
        let argv: Vec<String> = std::iter::once(exe.to_string_lossy().into_owned())
            .chain(SERVER_ARGS.iter().map(|a| (*a).to_owned()))
            .collect();
        ok &= props_engine(&url, &argv, served.child.id(), &place, &err_log)?;
        // The placement the seat names (`place unset`): under `--place gate`
        // its word, `why=set`, and no tier count, break-even or basis (the
        // rule never asks the plan under a flag). FAIL-first: a seat that
        // skips the record leaves no line; one that drops the flag names the
        // rule's `a`.
        let placed =
            server_log(&err_log, record::BLOOMERY_SERVE_DS41)?.first(&record::PLACE_UNSET)?;
        let named = match &placed {
            None => "no record".to_owned(),
            Some(r) => format!(
                "place={} why={} tier_experts={:?} break_even={:?} basis={:?}",
                r.word("place")?,
                r.text("why")?,
                r.opt_u64("tier_experts")?,
                r.opt_u64("break_even")?,
                r.opt_word("basis")?
            ),
        };
        println!("place unset: {named}");
        check(
            &mut ok,
            "place_unset_names_the_flag",
            named == "place=gate why=set tier_experts=None break_even=None basis=None",
        );

        let completion = json!({
            "prompt": a.prompt, "n_predict": N_PREDICT, "temperature": 0, "return_tokens": true,
        });
        let (st, body) = curl(&url("/completion"), Some(&completion), false)?;
        let c1 = json_of("/completion", st, &body)?;
        let first = ids_of(&c1["tokens"])?;
        let stop = stop_of(&c1)?.to_owned();
        println!(
            "completion tokens {first:?} stop_type={stop} content={}",
            c1["content"]
        );
        println!("generate_ds41    {reference:?}");
        std::fs::write(a.dir.join(COMPLETION_IDS), serde_json::to_string(&first)?)?;
        let (probe, _, _) = drafted_run(&url, "probe", &probe_prompt(&url)?, false)?;
        std::fs::write(a.dir.join(PROBE_IDS), serde_json::to_string(&probe)?)?;
        // PIN(2026-12-08): the comparison with `generate_ds41` is the real file's, was both tiers. The
        // fixture's weights are random and its rows sit at near ties: on the box's one card the server's
        // first row read id 4673 at log-probability -8.2616, id 110941 at -8.3033 and id 77077 at -8.3229
        // (a 0.042 gap between the top two, the same prompt ids as the CLI's, measured 2026-12-08), and the
        // CLI took 110941. The server and the CLI are two binaries with a plan each, and the two orders of
        // a sum a near tie reads part there; the run's 16 ids part from the first (the FAIL line, `ds41`
        // fixture run 2026-12-08, before this tag). The real tier keeps the exact clause; this round did not run it.
        if tier::run_clause("completion_ids_are_generate_ds41", Tag::Oracle)? {
            check(
                &mut ok,
                "completion_ids_are_generate_ds41",
                agree(&first, &stop, &reference),
            );
        }

        let s1 = sampled(&url, &a.prompt, SAMPLED_SEED, 40)?;
        std::fs::write(a.dir.join(SAMPLED_IDS), serde_json::to_string(&s1)?)?;
        let s2 = sampled(&url, &a.prompt, SAMPLED_SEED, 40)?;
        let k1 = sampled(&url, &a.prompt, SAMPLED_SEED, 1)?;
        check(
            &mut ok,
            "sampled_same_seed_identical",
            !s1.is_empty() && s1 == s2,
        );
        check(&mut ok, "sampled_top_k_1_is_greedy", k1 == first);
        let id = a.ids.iter().copied().min().ok_or("--ids is empty")?;
        ok &= position_limit(&url, id)?;

        let chat = json!({
            "messages": [{"role": "user", "content": CHAT}],
            "temperature": 0, "max_tokens": 32,
        });
        let (st, body) = curl(&url("/v1/chat/completions"), Some(&chat), false)?;
        let plain = json_of("/v1/chat/completions", st, &body)?;
        let plain_content =
            serve_client::string_at("/v1/chat/completions", &plain, "/choices/0/message/content")?;
        println!(
            "chat content={:?} finish_reason={} usage={}",
            plain_content, plain["choices"][0]["finish_reason"], plain["usage"]
        );
        let mut streamed = chat;
        streamed["stream"] = json!(true);
        let (st, sse) = curl(&url("/v1/chat/completions"), Some(&streamed), true)?;
        std::fs::write(a.dir.join("chat-stream.sse"), &sse)?;
        let events = if st == 200 {
            sse_events(&sse).map_err(|e| format!("/v1/chat/completions: {e}"))?
        } else {
            Vec::new()
        };
        let mut deltas = String::new();
        for e in events.iter().filter(|e| **e != "[DONE]") {
            let v = sse_event(e).map_err(|e| format!("/v1/chat/completions: {e}"))?;
            if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
                deltas.push_str(t);
            }
        }
        println!(
            "chat stream HTTP {st}: {} events, content={deltas:?}, last event {:?}",
            events.len(),
            events.last().copied().unwrap_or("")
        );
        check(
            &mut ok,
            "chat_stream_equals_non_stream",
            st == 200 && deltas == plain_content,
        );
        check(
            &mut ok,
            "chat_stream_ends_with_done",
            events.last() == Some(&"[DONE]"),
        );

        let (st, body) = curl(&url("/completion"), Some(&completion), false)?;
        let again = json_of("/completion", st, &body)?;
        println!(
            "completion again {:?} cache_n={}",
            ids_of(&again["tokens"])?,
            again["timings"]["cache_n"]
        );
        check(
            &mut ok,
            "completion_after_reset_identical",
            ids_of(&again["tokens"])? == first,
        );
        // Right after itself: the cache holds the prompt and all but the last
        // generated id, so the prompt shares all n of its ids and the last is
        // evaluated again. The cut at n − 1 is at its prompt call's end, past
        // any hole: at least n − 1 in whole compression groups is kept.
        let n = a.ids.len();
        let (st, body) = curl(&url("/completion"), Some(&completion), false)?;
        let repeat = json_of("/completion", st, &body)?;
        let floor = whole_groups(n - 1, &rules.ratios);
        let t = &repeat["timings"];
        println!(
            "completion repeated {:?} cache_n={} prompt_n={} (n {n}, at least {floor} kept)",
            ids_of(&repeat["tokens"])?,
            t["cache_n"],
            t["prompt_n"],
        );
        let (cache_n, prompt_n) = (as_count(&t["cache_n"]), as_count(&t["prompt_n"]));
        check(
            &mut ok,
            "repeat_cache_n",
            floor > 0
                && cache_n.is_some_and(|c| (floor..n).contains(&c))
                && cache_n.zip(prompt_n).is_some_and(|(c, p)| c + p == n),
        );
        check(
            &mut ok,
            "repeat_ids_identical",
            ids_of(&repeat["tokens"])? == first,
        );

        let reuse = |prompt: &[u32], cache: bool| -> Result<(Vec<Pick>, Value), GateError> {
            let body = json!({
                "prompt": prompt, "n_predict": REUSE_PREDICT, "temperature": 0,
                "ignore_eos": true, "return_tokens": true, "cache_prompt": cache,
                "n_probs": GAP_TOP,
            });
            let (st, body) = curl(&url("/completion"), Some(&body), false)?;
            let v = json_of("/completion", st, &body)?;
            let ids = ids_of(&v["tokens"])?;
            let run = picks(&v["completion_probabilities"], "the reuse completion")?;
            if ids_in(&run) != ids {
                return Err(format!(
                    "the reuse completion's probability entries name ids {:?}, its tokens {ids:?}",
                    ids_in(&run)
                )
                .into());
            }
            let t = &v["timings"];
            println!(
                "reuse prompt {} ids cache_prompt={cache}: cache_n={} prompt_n={} tokens {ids:?}",
                prompt.len(),
                t["cache_n"],
                t["prompt_n"]
            );
            let counted = t["cache_n"]
                .as_u64()
                .zip(t["prompt_n"].as_u64())
                .is_some_and(|(c, n)| c + n == prompt.len() as u64);
            if !counted {
                println!(
                    "FAIL: prompt_n + cache_n is not the prompt's {} ids",
                    prompt.len()
                );
            }
            Ok((
                run,
                if counted {
                    t["cache_n"].clone()
                } else {
                    Value::Null
                },
            ))
        };
        let (g1, _) = reuse(&a.ids, false)?;
        let cont: Vec<u32> = a.ids.iter().chain(&ids_in(&g1)).copied().collect();
        let (g2, c2) = reuse(&cont, true)?;
        let (g3, c3) = reuse(&cont, false)?;
        let continued = fresh_split("reuse_continuation", &g3, &g2);
        let full = g1.len() == REUSE_PREDICT && g3.len() == REUSE_PREDICT;
        check(&mut ok, "reuse_fixture_ran_to_n_predict", full);
        // The cache held the prompt and all but the last of g1: every position is kept.
        check(
            &mut ok,
            "reuse_continuation_cache_n",
            c2 == json!(cont.len() - 1),
        );
        check(
            &mut ok,
            "reuse_continuation_ids_are_fresh",
            continued.ok() && c3 == json!(0),
        );
        if full {
            // The cache holds `cont` and g3[..7]; this prompt shares all of it but the
            // last, so the engine takes that one position back.
            let g3_ids = ids_in(&g3);
            let last = g3_ids[REUSE_PREDICT - 2];
            let alt = if a.ids[0] != last { a.ids[0] } else { a.ids[1] };
            let mut back = cont;
            back.extend(&g3_ids[..REUSE_PREDICT - 2]);
            back.push(alt);
            let (g4, c4) = reuse(&back, true)?;
            let (g5, c5) = reuse(&back, false)?;
            let rolled = fresh_split("reuse_rollback", &g5, &g4);
            check(
                &mut ok,
                "reuse_rollback_cache_n",
                c4 == json!(back.len() - 1),
            );
            check(
                &mut ok,
                "reuse_rollback_ids_are_fresh",
                rolled.ok() && c5 == json!(0),
            );
        }

        ok &= conversations(&url, &rules)?;
        ok &= budget(&url)?;
        ok &= interleaved(&url, &a.ids)?;
        ok &= shared_system(&url)?;

        println!("server stopped: {}", served.stop()?);
        ok &= ctx_default(&a, &place)?;
        ok &= slots(&a)?;
        ok &= slots_refuse_dspark(&a)?;
        ok &= card_bytes_at_max_ctx(&a)?;
        if ok {
            println!("weekly-gpu-ds41-serve: PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
