//! `gate_glm5next_serve` — the GLM seat of `bloomery-serve` (`--model glm`)
//! on the 3090 (placement gate), driven over HTTP, against
//! `generate_glm5next` on the same card, as one process under the GPU gate
//! lock.
//!
//!     gate_glm5next_serve --arm plain|plain-slots|drafted|slots|unset|prefix --dir <out>
//!     gate_glm5next_serve --arm media --dir <out> --mmproj <file>
//!
//! Each arm starts the server beside this binary (`--model glm --host
//! 127.0.0.1 --port 0 --place gate --ctx 2048 --slot-save-path /tmp
//! --parallel 1`, the one-slot server its clauses hold; the levers are set
//! here), reads
//! its address from its stderr, waits for `/health`, takes the prompt of one
//! chat turn ([`CHAT`]) as the server renders it (`/apply-template`, then
//! `/tokenize` of that text without BOS: the ids `/v1/chat/completions`
//! encodes), checks the server, kills it by the handle this binary spawned it
//! with and waits for it, then runs `generate_glm5next --place gate --ctx
//! 2048 --tokens <those ids> -n 16` beside this binary under the same levers
//! and holds the ids the server served against it. The loads run one after
//! the other (five in `plain`, two in `drafted`); the recipe runs the arms
//! as two processes, each under its own bound. `slots` runs the drafted
//! arm's (s5) alone — its server and clauses, nothing else — for a run of
//! those clauses by name; the recipe runs them inside `drafted`. `unset`
//! runs the plain arm's last server alone the same way, `prefix` the plain
//! arm's first server with the shared-prefix clause alone and `second-slot`
//! the plain arm's `--plan` runs on the default's second slot alone. `media` is the weekly
//! recipe's (`weekly-gpu-glm5next-media-serve`, not part of `gate-gpu-glm5next-serve`): the
//! GLM seat's image input beside its draft, on two slots (below).
//!
//! `plain` (`BLOOMERY_DRAFT=off BLOOMERY_RESIDENCY=off`), after four runs of
//! the seat with both levers unset and `--plan`, which print the unset rule's
//! records and the plan and exit 0 before any card is opened: under `--place
//! a` and under `--place bp` (plan (b′), the 3090 an expert tier) a `draft
//! unset draft=mtp` and a `residency unset residency=mid-p0-s1` record and
//! the `residency host` record of the word — its pinned count 0 and the
//! headroom past the churn pool non-negative, the pool inside the plan's
//! host terms — every placement's `ctx` line naming a default context at or
//! past the floor; under `--place gate` both `off`, no `residency host`;
//! each of the three a `place unset` record of its word and `why=set` (no
//! `tier_experts`: the rule never asked the plan under the flag); and
//! with no `--place`, on this box's two cards, `place unset place=bp`
//! (why `two cards, tier at or past the break-even`, its `tier_experts`
//! within [`TIER_DRIFT`] of this gate's own plan of the same question
//! ([`tier_experts_here`]) and at least [`BREAK_EVEN`], its `break_even` that
//! count and its `basis` the rule's card file), the unset rule's
//! `mtp` and `mid-p0-s1`, and a plan on the cards `--place bp` plans:
//!
//! - the seat's `--ctx` choice ([`ctx`], on the gate card, one slot): the
//!   default's one `ctx` line holds its word (`ctx_ladder::default_line_held`:
//!   the trained context verified to `place::ORACLE_POSITIONS`, or a step
//!   under it, `target` or `fitted`) and this gate's own plans agree: the
//!   card holds the default; the largest context they hold on the steps above
//!   it (`ctx_ladder::walk_up`) is what the default is held to — that largest
//!   or its coarse cell (`ctx_ladder::fit_of`) — and the card does not hold
//!   the step above that largest (`ctx_default_is_the_largest_step_held`;
//!   PIN(2026-12-06): since e1babd764 (2026-12-05) a fitted default is rounded
//!   to that cell, so the step above the default holds; [`ctx`]); the flag
//!   winning below the floor; and a context past `place::ORACLE_POSITIONS`
//!   refused by name before it listens. FAIL-first: a default that starts a
//!   step low, or lands on any step that is neither the largest the gate's
//!   plans hold nor that largest's cell, is red; a card that holds the step
//!   above that largest is red;
//!
//! - the load prints `load draft=off (BLOOMERY_DRAFT=off)` and the word as a
//!   `residency lever` record (`why=set`), no `residency host` and no verify
//!   capture; `/props`' `engine` carries no `draft` and no card `draft` class;
//! - the chat turn at temperature 0 is a 200;
//! - `/completion` of the prompt's ids at temperature 0 with `return_tokens`:
//!   its ids are the CLI's `tokens` line — all 16, or a prefix ending in the
//!   end-of-generation id when the server stopped there (the CLI does not
//!   stop at it). Exact: the server feeds the prompt less its last id, then
//!   one step, and so does the CLI (`--last-step`) — the same batches, so
//!   the same bits (a batch past a chunk runs the GEMM, not the steps'
//!   gemvs);
//! - the server's `load` record and the CLI's, both under
//!   `BLOOMERY_PREFILL_GROUP` unset, print `group=` the group the plan
//!   reserves the prompt units for (`place::PROMPT_GROUP`);
//! - `POST /residency/reset` is the server's 501 (no machine);
//! - `cache` ([`cache`]): two sessions through the prompt cache, every
//!   request's end state sealed on the card's lane when it ends (an erase
//!   drops the slot, never the cache) and put back when a request takes it —
//!   the resend with no switch keeps every position A held, the resend after
//!   B takes the state the first resend sealed and keeps every id but its
//!   last, and a resend that shares only A's turn keeps the turn's end with
//!   no switch and, after B, every id of the strip but its last (the state
//!   the strip sealed), each with the ids of the same requests with no
//!   switch;
//! - `round_trip` ([`round_trip`]): a session's second turn sent as the chat
//!   messages a client sends back — the reply's content, no
//!   `reasoning_content`, the template rendering the think span empty —
//!   keeps the first turn's prompt call's end (`cache_n` its prompt less
//!   one) and takes no save on the request path (no `cache save` line with
//!   `off_path=false`: the end states are sealed off it);
//! - `prefix` ([`prefix`]): a prompt answered and another taking the slot, then a
//!   request that shares only the prompt's first ids restores from the host
//!   cache at the nearest checkpoint the saved state carries at or below them
//!   (the doubling multiples of the spacing), its ids a fresh run's;
//! - then a third load, the server under `BLOOMERY_DRAFT=mtp
//!   BLOOMERY_RESIDENCY=off`: it prints `load draft=mtp` and no `residency
//!   host`, the same `/completion` carries the draft's counts, and its ids
//!   are the plain CLI's, all of them; a sampled `/completion` cut to
//!   `top_k` 1 (temperature 0.8, a fixed seed) drafts — its passes' rows
//!   each drawn by the request's sampler (`Engine::advance_sampled`), so it
//!   carries the draft's counts — and its ids are the plain CLI's too: the
//!   clause holds the sampled path's ids end to end; and `cache` again under the draft, where the
//!   no-switch resend's draft rejoins and the resend after B, a prefix of a
//!   sealed state, forgets the draft by name (its waiting rows end at the
//!   state's end, not where the prompt call starts).
//!   Exact: with no residency nothing
//!   moves between the host and the card, every kept token is the target's
//!   own argmax, and a verify's rows are its steps' bits — the window's
//!   wiring end to end, which the drafted arm's clause holds only up to the
//!   first landing.
//! - a fourth load, a plain server of `--parallel 4` under
//!   `BLOOMERY_STEP_STATS=1` ([`slots_one_pass`]; no draft, no residency —
//!   the bits need no expert moving): its `parallel` line names `pass=one`,
//!   and four requests of two rendered turns ([`TURN_A`], [`TURN_C`]), each
//!   run alone for [`SLOTS_PREDICT`] greedy ids (`cache_prompt` off), then all posted at
//!   once, answer each one's alone ids, every `slots round` record of the
//!   together window reading `cmd=step`, `slots=4`, `rows` from 2 to 4 and
//!   `passes=ceil(rows/2)` — the body's two-sequence bound (FAIL-first: the seat
//!   left on the fallback loop prints `passes=rows`); then a prompt of
//!   [`YIELD_IDS`] ids sent while [`TURN_A`] generates is read in
//!   [`YIELD_PARTS`] parts, one a round, and both answer as alone
//!   ([`long_prompt_yields`], which names its FAIL-first);
//! - a fifth load, the seat as a user starts it ([`unset_load`]: no
//!   `--place`, `--ctx` or `--parallel`, no lever set; both cards in view,
//!   so `bp`): the unset rules' words chosen at the load — `draft unset
//!   draft=mtp` with its `load draft=mtp` record, `residency unset
//!   residency=mid-p0-s1` with no `residency lever` record and its `residency
//!   host` record pinned 0 — and the chat turn a 200 with completion tokens
//!   and text in `content` or `reasoning_content`, with `residency pass`
//!   records after it (FAIL-first: `glm_unset` picking another word);
//!
//! `drafted` (`BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=mid-p0-s1`, the clip's
//! levers; the word set explicitly, one the gate plan's card slots take):
//!
//! - the load prints `load draft=mtp`, the verify's capture
//!   (`pair_graph_nodes`), the word as a `residency lever` record (`why=set`)
//!   and a `residency host` record of it; `/props`' `engine.draft` is `mtp`
//!   of width 1 naming the target file, and the card's `draft` class is the
//!   bytes this gate's own NextN plan of the file reserves for the layer
//!   (its card terms and arena);
//! - `/completion` of the prompt's ids from the seed (`cache_prompt` off)
//!   carries the draft's counts (`draft_n` and `draft_n_accepted` above 0)
//!   and ends, in its `residency pass` records, a prompt pass, a step pass
//!   (the prompt's last id) and at least one `pair` pass (a window that
//!   proposed) (mutants: the seat drives plain steps on the NextN load — no
//!   counts, no `pair` pass, no `engine.draft`; the seat opens the load
//!   without the word — no `residency pass` record, and the reset below is a
//!   501);
//! - `POST /residency/reset` is a 200 whose `diff` is 0, and the server
//!   prints its `residency reset` record with the same counts; the same
//!   `/completion` after it gives the first one's ids (from the seed, one
//!   history lands the same flips at the same passes, so two runs of it are
//!   bit for bit);
//! - the chat turn at temperature 0 drafts (`draft_n` above 0);
//! - a state put back runs on the slot map as it stands
//!   ([`resume_under_residency`]): kept whole, its passes logged, the draft
//!   rejoining;
//! - (s4) the context split ([`split_refused`]), each a `--plan` run under
//!   `BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off` that ends, refused by name,
//!   before its `ctx` line and its plan: `--ctx 4 --parallel 2` (two
//!   positions a slot, under the draft's three) and `--parallel 0`;
//! - (s5) resident slots ([`slots_flow_together`]), on a server of
//!   `--parallel 2` under `BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off` (bits
//!   hold only with no expert moving) and `BLOOMERY_STEP_STATS=1`: its
//!   `parallel` line names `pass=one` — the open runs a drafted round as one
//!   pass where the body's pass of several slots (`SlotRows::MAX_ROWS`)
//!   holds two windows of the seat's depth (one proposal, two rows a
//!   window); a body of fewer rows keeps the turns, which this clause reads
//!   red; `/props`' `total_slots` is 2, its
//!   `n_ctx` and the listening record's `ctx` a slot's half of the `--ctx`,
//!   and its `vram_kv_bytes` the stage card's KV term a plan of two
//!   sequences counts at that context (`PlanInputs::kv_term`: the trunk's
//!   stores for each, the bytes beside them for the second; the next-token
//!   layer's store is the card's `draft` class); two rendered turns
//!   ([`TURN_A`], [`TURN_C`]), each run alone for [`SLOTS_PREDICT`] greedy ids
//!   (`cache_prompt` off), every one of them, the draft proposing; then both
//!   posted at once: each one's ids, `draft_n` and `draft_n_accepted` its
//!   alone run's (a slot's sequence and its draft's side are its own across
//!   every select), `swaps_total` absent or 0, and over the together run the
//!   busy slots booked a call (the deltas of `n_busy_slots_per_decode` ×
//!   `n_decode_total` over `n_decode_total`) at least [`SLOTS_RATIO`]: the
//!   worker books one call a round carrying every running slot, and each
//!   request's prompt (its prompt call and its last id's step, which gives
//!   the first id) one call of one. After it a request runs a pass a round,
//!   each keeping one or two of the 63 ids left — 32 to 63 rounds; with the
//!   two requests' rounds `p₁ ≤ p₂` and the later one's first pass at most
//!   `s` rounds after the earlier's, the calls are at most `p₂ + s + 2` and
//!   the busy `p₁ + p₂ + 2`, so the ratio is at least (32 + 63 + 2)/(63 + s +
//!   2) = 97/(65 + s) — 1.45 at `s` = 2, 1.41 at 4 [derived] — where a server
//!   whose slots take the model in turns books one slot a call, 1.0. Every
//!   `slots round` record of the together window that reads `cmd=pass` (the
//!   alone runs print none, a round of one busy slot being a select and a
//!   pass) reads `slots=2` and `passes=1`, one of them `rows=2`: a two-slot
//!   round's windows, two rows each, fit one pass of such a body.
//!   Mutants: the seat wrapping its engine in `serve::SwapEngine` again (the
//!   turn rules: one busy a call, ratio 1.0, red on the ratio check); a split
//!   that returns the total (`n_ctx`, the listening `ctx` and
//!   `vram_kv_bytes` the total's, red on the first two checks, and (s4)'s
//!   split planned, red there); the open deciding turns (the fallback loop's
//!   `passes=rows`, so `passes=2` on a round of two rows, and `pass=turns`).
//!   Then on the same server, sampled requests (temperature 0.8, top-k 40,
//!   a fixed seed a turn, `cache_prompt` off), which the server drafts alone
//!   and beside another busy slot, each window drawing from its own
//!   verified rows: each turn alone (its draft counts present), then both
//!   at once — each one's ids its alone run's, its draft counts present,
//!   and every `cmd=pass` record of the window `slots=2` and `passes=1`
//!   (one with `rows=2`); then the greedy [`TURN_A`] beside the sampled
//!   [`TURN_C`] — the greedy one's ids and draft counts its alone run's,
//!   the sampled one's ids its alone run's, and the window's `cmd=pass`
//!   records the same one pass of both slots.
//! - then on the same server the drafted round's skip path
//!   ([`slots_skipping`]): a slot whose draft skips steps alone beside a
//!   drafting one. The first turn greedy leaves its slot holding the turn
//!   and its reply, the draft's waiting rows at the reply's end; a request
//!   that carries the turn with [`STRIPPED_A`] in place of the reply (greedy,
//!   `cache_prompt` on) keeps the checkpoint the turn's prompt call took at
//!   its end and its prompt call starts there, where the waiting rows do not
//!   end — the draft skips, its `mtp prompt` record naming why, and the
//!   request steps plainly (no draft counts); its end is sealed with the
//!   draft's side a parked skip. Run alone first; then both slots dropped (an
//!   erase keeps the cache), the history built again and the second turn run
//!   alone (`cache_prompt` off — a resend of it with the cache on would cut
//!   its own held end the same way and skip too), and the two posted at
//!   once: both answer, each request's ids — the drafting one's counts too —
//!   its alone run's, the strip taking the state its alone run sealed (its
//!   `cache_n` its prompt less one, plain: the parked skip needs no join, so
//!   its `mtp prompt` record naming the join is none), and the seat turns the
//!   skipping slot off before each one-pass round (its own `mtp prompt`
//!   record naming why), every `cmd=pass` record of the together window
//!   reading `slots=2`, `rows=2` and `passes=2` — the off slot's plain pass
//!   beside the drafting slot's window, where a round of two drafting slots
//!   runs one pass. Mutants: the seat not turning a skipping slot off — the
//!   slot joins the pass as its one plain row, which the body's NextN pass of
//!   several slots refuses by name, the server dies and the clause goes red;
//!   the seat's lane off (`snapshots_async` false) — the together strip cuts
//!   to the turn's end, its prompt call starts there and the join's skip
//!   record returns. Last, the plain slots server's prompt that yields
//!   ([`long_prompt_yields`]), here with the draft on: its counts too are
//!   the one call's.
//! - against the CLI under the same levers: the ids agree, all of them or a
//!   prefix ending in the end-of-generation id — the CLI takes the server's
//!   cut (`--last-step`), so both run the same batches, count the rule's
//!   steps the same and land their flips at the same passes; through which
//!   pass the first landing sits is printed, not held (the reset clause
//!   above holds the seed's determinism);
//! - the width chooser ([`width_cost`], a load of its own under
//!   `BLOOMERY_MTP_WIDTH=cost`, the arm's levers otherwise): the prompt's
//!   greedy ids are the fixed window's, the draft's counts carried, and the
//!   `mtp width` record a one-id request prints is the chooser's own — its
//!   windows its width-1 passes, `E` inside the pair's rows, plain steps
//!   among the passes (the warm-up measures both widths). Every other
//!   drafted load this gate starts pins `BLOOMERY_MTP_WIDTH=fixed`: their
//!   clauses hold counts and passes equal across two runs, which a chooser
//!   its clock drives does not promise.
//!
//! `media` (`--mmproj FILE`, the GLM-5.3 projector the recipe names): one server of `--parallel 2`
//! under the draft-only levers (`BLOOMERY_DRAFT=mtp BLOOMERY_RESIDENCY=off`, the rounds counted)
//! with `--mmproj`, then one chat request that holds [`MEDIA_PNG`] as a `data:` URL and, after it,
//! one text-only chat request, [`MEDIA_TEXT`], long enough that its shared head with the first
//! prompt is under the slot rule's similarity floor, so it takes the other slot:
//!
//! - (m1) the `vision` record after the load names a card other than the plan's stage card, with
//!   `seat=off-plan` (under `--place gate` the plan is the 3090 and the tower sits on the A6000);
//! - (m2) the image chat is a 200 with completion tokens and text (`content` or
//!   `reasoning_content`: the template opens the reply with the think span, so a short reply is
//!   all reasoning, as in the unset load's chat clause), its timings carry draft counts
//!   (`draft_n` above 0), and the seat prints no `mtp prompt` record naming a skipped why for
//!   it: a request that holds an image keeps its slot's draft (the draft's media prompt call,
//!   `app::mtp::prompt_media`); `draft_n_accepted / draft_n` prints;
//! - (m3) the text chat is a 200 whose timings carry draft counts (`draft_n` above 0) on a slot
//!   the image chat's `slot call` records do not name: a text slot beside an image slot drafts;
//!   `draft_n_accepted / draft_n` prints;
//! - (m4) no `mtp prompt` record in the scenario names a skipped why.
//!
//! Mutant: the seat's media call turning the slot's draft off again: (m2) red.
//!
//! A request that extends the held sequence (the prompt and the ids it
//! generated) is printed with its `cache_n` and the draft's `mtp prompt`
//! records, not held: the checkpoint rule keeps every fed position only for
//! a request that extends all of them.
//!
//! `plain` and `drafted` each end with one more server, the card-byte invariant's arm
//! (`serve_client::card_bytes_hold_at_max_ctx`): `--place gate` with no `--ctx`, under the arm's
//! levers, one prompt and one step, exactly one `card bytes` record at `load`, `first-prompt`
//! and `first-step`, each within the plan (the drafted server's prompt and verify calls run past
//! the session's own prompt and step calls, so each arm reads its own).
//!
//! Logs and the CLI's output go to `--dir`. The server and the CLI inherit
//! this binary's environment, so the levers they act on are the seat's
//! (`ACTS_ON`, the same list): one the seat would refuse is refused here, at
//! `main`, before anything starts; `BLOOMERY_DRAFT`, `BLOOMERY_RESIDENCY`
//! and `BLOOMERY_MTP_WIDTH` set in this binary's environment are refused by
//! name (the arms set them, and the unset server leaves them to the seat).

#[cfg(feature = "glm5next")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glm5next_serve", gate::run())
}

#[cfg(feature = "glm5next")]
#[allow(
    dead_code,
    reason = "shared with generate_glm5next and bloomery-serve; this gate calls tier_batch"
)]
#[path = "shared/glm5next_place.rs"]
mod glm_place;

#[cfg(feature = "glm5next")]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(feature = "glm5next")]
mod gate {
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::thread::JoinHandle;
    use std::time::Duration;

    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::ctx_ladder::{
        self, Fit, ctx_line, default_line_held, fit_of, step_above, walk_up,
    };
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::gpu_census;
    use bloomery_gpu_gates::record::{self, Log};
    use bloomery_gpu_gates::residency38::{Seqs, glm_machine, reserve_checkpoints};
    use bloomery_gpu_gates::serve_client::{
        self, MAX_CTX, MaxCtx, PREFIX_TEXT, PrefixRestore, agree, base64, beside,
        card_bytes_hold_at_max_ctx, check, completion, curl, draft_counts, ids_of, json_of,
        long_prompt_yields, metric, parse_ids, plan_run, prefix_restore, rendered, repeated_ids,
        server_log, stop_of, tokenized,
    };
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path};
    use bloomery_gpu_glm5next::{CHECKPOINT_EVERY, checkpoint_price};
    use gguf::Split;
    use model::arch::glm5next::place::{
        KdaLanes, NextnInputs, ORACLE_POSITIONS, PROMPT_GROUP, PlanInputs,
    };
    use model::placement::ctx_ask::DEFAULT_SLOTS;
    use model::placement::{PlanLevers, workstation};
    use serde_json::{Value, json};
    use threads::helper::{Placement, spawn_helper};

    /// The levers the seat acts on — the same list `serve_seats::glm`
    /// parses, kept one with it: this gate starts the server with its own
    /// environment, so a lever the server would refuse is refused here first.
    const ACTS_ON: &[&str] = &[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::HOST_POPULATE,
        bloomery_levers::HOST_LOCK,
        bloomery_levers::CARD_DONTNEED,
        bloomery_levers::R8,
        bloomery_levers::PIN_MAIN,
        bloomery_levers::HOST_LANES,
        bloomery_levers::DRAFT,
        bloomery_levers::MTP_WIDTH,
        bloomery_levers::RESIDENCY,
        bloomery_levers::STEP_STATS,
        bloomery_levers::SCREEN,
        bloomery_levers::SCHEMAJUMP,
        bloomery_levers::PROMPT_YIELD,
    ];

    const USAGE: &str = "usage: gate_glm5next_serve --arm plain|plain-slots|drafted|slots|unset|prefix \
                         --dir <out> | --arm media --dir <out> --mmproj <file>";

    /// The stores both engines size, the seat's floor and the CLI's default.
    const CTX: usize = 2048;
    /// `--ctx` of the servers of several slots ([`slots_flow_together`]'s two,
    /// [`slots_one_pass`]' four): a slot holds [`YIELD_IDS`] and its answer.
    const SLOTS_CTX: usize = 8192;
    /// The ids of the prompt that yields to a busy stream, and its parts: one
    /// of the seat's 1,024 positions (two units of 512) and the rest, which
    /// holds the 512 ids a part keeps behind a cut.
    const YIELD_IDS: usize = 1_600;
    const YIELD_PARTS: usize = 2;
    /// The flag arm's context, below the default's floor: a flag seen to
    /// win, not to coincide with a default context.
    const FLAG_CTX: usize = 1536;
    /// A context past `ORACLE_POSITIONS`, the refusal the clause asks for.
    // PIN(2026-11-08): past the raised bound of 262,144 (was 99,999, past the
    // old 16,384); any value over `ORACLE_POSITIONS` and under the trained
    // context answers the clause.
    const OVER_CTX: usize = 300_000;
    /// The `ctx` clause's polls for the seat's pre-load lines, 1 s apart:
    /// the lines print at plan time, before the load's first-start JIT.
    const LINE_POLLS: usize = 90;
    const LINE_POLL: Duration = Duration::from_secs(1);
    /// The server's arguments after its path. The slot actions need a save
    /// directory; the gate asks only for `erase`, which writes nothing. One
    /// slot is pinned (`--parallel 1`): this gate's clauses hold the
    /// one-slot path's prompt cache, and the slots clause's server takes two
    /// on its own.
    const SERVER_ARGS: [&str; 14] = [
        "--model",
        "glm",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--place",
        "gate",
        "--ctx",
        "2048",
        "--slot-save-path",
        "/tmp",
        "--parallel",
        "1",
    ];
    /// The unset server's arguments: the seat as a user starts it, no
    /// `--place`, `--ctx` or `--parallel`, so each is the seat's rule's.
    const UNSET_ARGS: [&str; 6] = ["--model", "glm", "--host", "127.0.0.1", "--port", "0"];
    /// The load takes a minute or two; the bound is 120 polls × 5 s.
    const POLLS: usize = 120;
    const POLL: Duration = Duration::from_secs(5);
    /// The greedy requests' length, the CLI's `-n`.
    const N_PREDICT: usize = 16;
    /// The shared-prefix clause's prompt A in ids, the ids C shares with it,
    /// and the `cache_n` C keeps: the doubling multiple of the checkpoints'
    /// spacing nearest at or below the shared ids. A and its answer fit
    /// [`CTX`]; C shares more than the last multiple but not the next.
    const PREFIX_A: usize = 1_700;
    const PREFIX_SHARED: usize = 1_100;
    const PREFIX_KEPT: u64 = 2 * CHECKPOINT_EVERY as u64;
    const _: () = assert!(
        PREFIX_A + N_PREDICT < CTX
            && PREFIX_KEPT as usize <= PREFIX_SHARED
            && PREFIX_SHARED < 4 * CHECKPOINT_EVERY as usize
            && PREFIX_SHARED < PREFIX_A
    );
    /// The slots clause's requests' length, and the least busy slots a call
    /// its together run books (the module header's derivation).
    const SLOTS_PREDICT: usize = 64;
    const SLOTS_RATIO: f64 = 1.4;
    /// The slots clause's sampled requests' seeds, one a turn ([`TURN_A`],
    /// [`TURN_C`]).
    const SEEDS: [u64; 2] = [7, 11];
    /// The one chat turn.
    const CHAT: &str = "What is the capital of France? Answer in one word.";
    /// The `cache` clause's sessions: A's first turn, B's turn, the text A
    /// sends after its reply, and the text A resends in place of its reply
    /// (its first id is not the reply's).
    const TURN_A: &str = "Name three rivers that flow through Germany and say in one sentence \
                          which of them is the longest.";
    const TURN_B: &str = "Write a haiku about a lighthouse in winter.";
    const LATER_A: &str = " And which of them reaches the sea first?";
    const STRIPPED_A: &str = "Rhine, Danube and Elbe; the Danube is the longest. And which of \
                              them reaches the sea first?";
    /// The `round_trip` clause's session: its first turn and its second,
    /// sharing nothing past the template's head with the `cache` clause's.
    const TURN_C: &str = "List the planets of the solar system in order from the Sun and say \
                          which of them is the largest.";
    const LATER_C: &str = "And which of them has the most moons?";
    /// The skipping clause's halves of the `mtp prompt` records that name a
    /// skip: why the draft skips at a prompt call that cut the held sequence
    /// (the join's reason, `app::mtp`'s), and why the seat turns such a slot
    /// off before a round of one pass (`serve_seats::glm`'s turn-off why).
    const SKIP_AT_JOIN: &str = "do not end at the call's first position";
    const SKIP_TURNED_OFF: &str = "a NextN pass of several slots takes each slot's whole verify";
    /// The `media` arm's image, one of the clef images: 448 × 448, a multiple of the GLM tower's
    /// 28-pixel align, so the tower takes it whole as 16 × 16 merged tokens, well inside a slot's
    /// half of [`CTX`]. Its digest is `sha256sum` of the checked-in file.
    const MEDIA_PNG: &str = "free-448x448.png";
    const MEDIA_PNG_SHA256: &str =
        "4646fb28084e9f52640ae7ab2ca1bbd48409aaeeb35c916299edb56196f2c4c2";
    /// The images' directory from this crate's root.
    const IMAGE_DIR: &str = "../../tools/ref/clefvis/images";
    /// The image request's question.
    const MEDIA_ASK: &str = "Describe this image in one short sentence.";
    /// The text-only request beside it: well over ten times the ids the two prompts can share
    /// (the template's head), so the slot rule (`serve::sched`'s similarity floor, 0.1 of the
    /// request's ids) gives it the empty slot, not the one that holds the image.
    const MEDIA_TEXT: &str = "Explain in plain words, step by step, how a lighthouse works. Say \
        how the lamp makes its light, how the lens gathers that light into one narrow beam, how the \
        beam sweeps across the sea as the lens turns, how a sailor tells one lighthouse from \
        another by the pattern of its flashes, and why such a tower stands on a rocky headland or \
        a reef instead of in the harbour. Then say what changed when electric lamps replaced oil \
        lamps, and why most lighthouses now run without a keeper. Finally, compare a lighthouse \
        with a buoy and a radio beacon, and say when each one is the better aid to a ship that is \
        crossing a wide strait at night in heavy fog.";
    /// The drafted arm's residency word: no seed expert pinned, one spare a
    /// layer.
    const RESIDENCY_WORD: &str = "mid-p0-s1";
    /// How far the seat's `place unset` tier count may sit from this gate's
    /// own plan of the same question ([`tier_experts_here`]): two census
    /// readings of the same locked card seconds apart, in experts the plan
    /// spread within.
    // PIN(2026-11-12): ±13 experts, the width the literal band carried
    // (about 15,335,000 B an expert, ~190 MB of census drift each way)
    // before the count moved to the gate's own plan as the band's centre:
    // the prompt reserve grew to the whole first prompt pass (front,
    // attention, shared buffers, tiles and every unit), which the planner
    // keeps off every card's expert budget — the tier's too — and the seat's
    // 1,435 fell 22 experts under the band. The centre moves with the code
    // now, so the width covers only the drift, and stays the conservative
    // bound it was. Was 1,445..=1,470, and 1,490..=1,515 at the 16,384
    // default before that.
    const TIER_DRIFT: u64 = 13;
    /// The GLM family's rule as the seat names it: the tier count the unset
    /// rule keeps the tier card at (glm_place::TIER_RULE's, the card file
    /// its `basis`).
    const BREAK_EVEN: u64 = 526;

    /// The arms, one a process: `slots` is the drafted arm's (s5) alone,
    /// its server and clauses, which `drafted` runs too; `unset` is the plain
    /// arm's last server alone ([`unset_load`]), which `plain` runs too.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Arm {
        Plain,
        PlainSlots,
        Drafted,
        Slots,
        Unset,
        Prefix,
        Media,
    }

    impl Arm {
        fn parse(v: &str) -> Result<Arm, GateError> {
            match v {
                "plain" => Ok(Arm::Plain),
                "plain-slots" => Ok(Arm::PlainSlots),
                "drafted" => Ok(Arm::Drafted),
                "slots" => Ok(Arm::Slots),
                "unset" => Ok(Arm::Unset),
                "prefix" => Ok(Arm::Prefix),
                "media" => Ok(Arm::Media),
                other => Err(format!(
                    "--arm is plain, plain-slots, drafted, slots, unset, prefix or media, not {other}"
                )
                .into()),
            }
        }

        /// The recipe whose gate this arm is, as its PASS line names it.
        fn recipe(self) -> &'static str {
            match self {
                Arm::Media => "weekly-gpu-glm5next-media-serve",
                _ => "gate-gpu-glm5next-serve",
            }
        }
    }

    /// The levers a process runs under: `BLOOMERY_DRAFT` and
    /// `BLOOMERY_RESIDENCY` set (both, on the server and the CLI alike), or
    /// both unset ([`UNSET`]); a drafted load also names its width,
    /// `BLOOMERY_MTP_WIDTH=fixed` (the module header).
    type Levers = &'static [(&'static str, &'static str)];
    /// The plain arm's server and CLI.
    const PLAIN: Levers = &[
        (bloomery_levers::DRAFT, "off"),
        (bloomery_levers::RESIDENCY, "off"),
    ];
    /// The plain arm's drafted server: the draft with no residency.
    const DRAFT_ONLY: Levers = &[
        (bloomery_levers::DRAFT, "mtp"),
        (bloomery_levers::RESIDENCY, "off"),
        (bloomery_levers::MTP_WIDTH, "fixed"),
    ];
    /// The drafted arm's slots server: the draft with no residency (the bits
    /// need no expert moving) and the seat's rounds counted, each a `slots
    /// round` record.
    const DRAFT_ONLY_STATS: Levers = &[
        (bloomery_levers::DRAFT, "mtp"),
        (bloomery_levers::RESIDENCY, "off"),
        (bloomery_levers::STEP_STATS, "1"),
        (bloomery_levers::MTP_WIDTH, "fixed"),
    ];
    /// The drafted arm's server and CLI.
    const DRAFTED: Levers = &[
        (bloomery_levers::DRAFT, "mtp"),
        (bloomery_levers::RESIDENCY, RESIDENCY_WORD),
        (bloomery_levers::MTP_WIDTH, "fixed"),
    ];
    /// Both levers unset: the seat's own rule.
    const UNSET: Levers = &[];
    /// The plain arm's slots server: no draft, no residency (the bits need
    /// no expert moving) and the seat's rounds counted, each a `slots round`
    /// record.
    const PLAIN_STATS: Levers = &[
        (bloomery_levers::DRAFT, "off"),
        (bloomery_levers::RESIDENCY, "off"),
        (bloomery_levers::STEP_STATS, "1"),
    ];

    /// `bloomery-serve -m <the gate's file>` beside this binary under the arm's levers: the draft
    /// and the residency are the arm's, never this binary's environment's, and the model is named
    /// by the flag (the server reads no `BLOOMERY_REF_MODEL`).
    fn server_command(levers: Levers) -> Result<Command, GateError> {
        let mut cmd = Command::new(beside("bloomery-serve")?);
        cmd.arg("-m")
            .arg(ref_model_path()?)
            .env_remove(bloomery_levers::DRAFT)
            .env_remove(bloomery_levers::RESIDENCY)
            .envs(levers.iter().copied());
        Ok(cmd)
    }

    /// The server this binary started: `serve_client::Served` under the
    /// arm's levers.
    struct Served(serve_client::Served);

    impl Served {
        /// `bloomery-serve` beside this binary with `args` and the arm's
        /// levers, stdout to `<dir>/server.out` and stderr to
        /// `<dir>/server.err`.
        fn spawn(args: &[&str], dir: &Path, levers: Levers) -> Result<Served, GateError> {
            let cmd = server_command(levers)?;
            Ok(Served(serve_client::Served::spawn_cmd(cmd, args, dir)?))
        }
    }

    impl std::ops::Deref for Served {
        type Target = serve_client::Served;

        fn deref(&self) -> &serve_client::Served {
            &self.0
        }
    }

    impl std::ops::DerefMut for Served {
        fn deref_mut(&mut self) -> &mut serve_client::Served {
            &mut self.0
        }
    }

    struct Args {
        arm: Arm,
        dir: PathBuf,
        /// The projector file, the `media` arm's alone.
        mmproj: Option<PathBuf>,
    }

    fn parse_args() -> Result<Args, GateError> {
        let (mut arm, mut dir, mut mmproj) = (None, None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--arm" => arm = Some(Arm::parse(&v)?),
                "--dir" => dir = Some(PathBuf::from(v)),
                "--mmproj" => mmproj = Some(PathBuf::from(v)),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        match (arm, dir, mmproj) {
            (Some(Arm::Media), Some(_), None) => {
                Err(format!("--arm media needs --mmproj FILE: {USAGE}").into())
            }
            (Some(arm), Some(_), Some(_)) if arm != Arm::Media => {
                Err(format!("--mmproj is the media arm's: {USAGE}").into())
            }
            (Some(arm), Some(dir), mmproj) => Ok(Args { arm, dir, mmproj }),
            _ => Err(USAGE.into()),
        }
    }

    /// The lines of the server's stderr from line `from` on.
    fn lines_from(err_log: &Path, from: usize) -> Result<Vec<String>, GateError> {
        Ok(std::fs::read_to_string(err_log)?
            .lines()
            .skip(from)
            .map(str::to_owned)
            .collect())
    }

    /// `lines` of the server's stderr, read by the seat's record kinds.
    fn seat_log(lines: &[String]) -> Log {
        Log::of(&lines.join("\n"), record::BLOOMERY_SERVE_GLM)
    }

    /// The `group` of the one `load` record in `log`.
    fn load_group(log: &Log) -> Result<Option<u64>, GateError> {
        Ok(log.one(&record::LOAD_GENERATOR)?.opt_u64("group")?)
    }

    /// The value of `key=` in a seat's line that no record kind reads.
    fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(key)?.strip_prefix('='))
    }

    /// The `residency pass` records of `log`: each pass's kind, the rows it
    /// kept and the flips that went live at its boundary.
    fn passes(log: &Log) -> Result<Vec<(String, u64, u64)>, GateError> {
        let mut out = Vec::new();
        for f in log.all(&record::RESIDENCY_PASS)? {
            out.push((f.word("pass")?.to_owned(), f.u64("kept")?, f.u64("landed")?));
        }
        Ok(out)
    }

    /// The tokens a run produced through the first pass whose boundary
    /// landed a flip (every token, when none did): `first` the tokens before
    /// the first pass's rows count — with the server's cut both runs' prompt
    /// calls give no token, their step token 0 — then each pass's kept rows,
    /// that pass's included — it ran before its flips went live.
    fn before_landing(passes: &[(String, u64, u64)], first: u64) -> u64 {
        let mut n = first;
        for (_, kept, landed) in passes {
            n += kept;
            if *landed > 0 {
                return n;
            }
        }
        u64::MAX
    }

    /// The prompt of the chat turn as the server renders and encodes it.
    fn chat_ids(url: &dyn Fn(&str) -> String) -> Result<Vec<u32>, GateError> {
        let messages = json!({"messages": [{"role": "user", "content": CHAT}]});
        let (st, body) = curl(&url("/apply-template"), Some(&messages), false)?;
        let text = json_of("/apply-template", st, &body)?["prompt"]
            .as_str()
            .ok_or("/apply-template: no prompt")?
            .to_owned();
        let (st, body) = curl(
            &url("/tokenize"),
            Some(&json!({"content": text, "add_special": false})),
            false,
        )?;
        let ids = ids_of(&json_of("/tokenize", st, &body)?["tokens"])?;
        println!("chat prompt {text:?} ids {ids:?}");
        if ids.is_empty() {
            return Err("the chat prompt tokenizes to no id".into());
        }
        Ok(ids)
    }

    /// One greedy `/completion` of `ids`, `n` tokens: the response.
    fn greedy(
        url: &dyn Fn(&str) -> String,
        ids: &[u32],
        n: usize,
        cache: bool,
    ) -> Result<Value, GateError> {
        completion(url, ids, n, cache)
    }

    /// The chat turn at temperature 0, from a reset (`cache_prompt` off: a
    /// prefix kept at a checkpoint below the held sequence's end leaves the
    /// draft nothing to join, and the request would step plainly): its status
    /// and the response.
    fn chat(url: &dyn Fn(&str) -> String) -> Result<(u16, Value), GateError> {
        let body = json!({
            "messages": [{"role": "user", "content": CHAT}],
            "temperature": 0, "max_tokens": N_PREDICT, "cache_prompt": false,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        println!(
            "chat HTTP {st}: message {} finish_reason {} usage {} timings {}",
            v["choices"][0]["message"], v["choices"][0]["finish_reason"], v["usage"], v["timings"]
        );
        Ok((st, v))
    }

    /// `generate_glm5next --place gate --ctx 2048 --tokens <ids> -n 16`,
    /// with `--last-step` when `last_step` (the server's cut: the prompt less
    /// its last id, then a step), beside this binary under the arm's levers,
    /// stdout to `<dir>/gen.log` and stderr to `<dir>/gen.err`: its `tokens`
    /// line and its stdout read by its record kinds.
    fn cli(
        dir: &Path,
        levers: Levers,
        ids: &[u32],
        last_step: bool,
    ) -> Result<(Vec<u32>, Log), GateError> {
        let exe = beside("generate_glm5next")?;
        let tokens = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        let out = dir.join("gen.log");
        let mut args = vec![
            "--place", "gate", "--ctx", "2048", "--tokens", &tokens, "-n", "16",
        ];
        if last_step {
            args.push("--last-step");
        }
        let status = Command::new(&exe)
            .args(&args)
            .envs(levers.iter().copied())
            .stdin(Stdio::null())
            .stdout(File::create(&out)?)
            .stderr(File::create(dir.join("gen.err"))?)
            .status()
            .map_err(|e| format!("spawn {}: {e}", exe.display()))?;
        if !status.success() {
            return Err(format!(
                "{} exited {status}; see {}",
                exe.display(),
                dir.join("gen.err").display()
            )
            .into());
        }
        let lines: Vec<String> = std::fs::read_to_string(&out)?
            .lines()
            .map(str::to_owned)
            .collect();
        let line = lines
            .iter()
            .find_map(|l| l.strip_prefix("tokens "))
            .ok_or_else(|| format!("{}: no `tokens` line", out.display()))?;
        let got = parse_ids(line)?;
        let log =
            Log::of(&lines.join("\n"), record::GENERATE_GLM5NEXT).named(out.display().to_string());
        if let Some(s) = log.first(&record::MTP_SUMMARY)? {
            println!("generate_glm5next {}", s.line());
        }
        Ok((got, log))
    }

    /// `/props`' `engine` object: the draft it names, and the card's `draft`
    /// class, against `bytes`, this gate's NextN plan's bytes for the layer
    /// (`None`: no draft).
    fn props_draft(url: &dyn Fn(&str) -> String, bytes: Option<u64>) -> Result<bool, GateError> {
        let (st, body) = curl(&url("/props"), None, false)?;
        let e = json_of("/props", st, &body)?["engine"].clone();
        println!(
            "props engine draft {} placement {}",
            e["draft"], e["placement"]
        );
        let classes: Vec<Option<u64>> = e["placement"]["devices"]
            .as_array()
            .map(|d| {
                d.iter()
                    .filter(|d| d["device"].as_str().is_some_and(|n| n.starts_with("GPU")))
                    .map(|d| d["classes"]["draft"].as_u64())
                    .collect()
            })
            .unwrap_or_default();
        let path = ref_model_path()?.display().to_string();
        let mut ok = true;
        match bytes {
            None => check(
                &mut ok,
                "plain_props_carry_no_draft",
                e.get("draft").is_none()
                    && !classes.is_empty()
                    && classes.iter().all(Option::is_none),
            ),
            Some(b) => check(
                &mut ok,
                "drafted_props_name_the_nextn_draft",
                e["draft"]["kind"] == "mtp"
                    && e["draft"]["n_max"] == json!(1)
                    && e["draft"]["path"].as_str() == Some(path.as_str())
                    && classes == [Some(b)],
            ),
        }
        Ok(ok)
    }

    /// The bytes this gate's NextN plan of the file reserves for the layer
    /// on the gate card at [`CTX`]: its card terms and its arena.
    fn nextn_plan_bytes(levers: &bloomery_levers::Levers) -> Result<u64, GateError> {
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = PlanInputs::read(&split)?;
        let nextn = NextnInputs::read(&inputs)?;
        let mut machine = workstation::plan_gate(inputs.model.layers);
        reserve_checkpoints(
            &mut machine,
            Seqs::priced(1, checkpoint_price(&inputs)?),
            u64::try_from(CTX)?,
        )?;
        let plan = inputs.plan_nextn(
            &machine,
            u64::try_from(CTX)?,
            &PlanLevers::from_levers(levers)?,
            &nextn,
        )?;
        Ok(plan.card_reserve_bytes())
    }

    /// `bloomery-serve --model glm [--place <place>] --plan` with both
    /// levers unset and no `--ctx`, so the default context rule runs (and,
    /// with no `--place`, the cards' rule): its exit status and stderr. It
    /// plans and exits before the load, so it opens no card.
    fn plan_only(dir: &Path, place: Option<&str>) -> Result<(bool, Vec<String>), GateError> {
        let name = place.unwrap_or("unset");
        let err = dir.join(format!("plan-{name}.err"));
        let cmd = server_command(UNSET)?;
        let mut args = vec!["--model", "glm"];
        if let Some(p) = place {
            args.extend(["--place", p]);
        }
        let (status, lines) = plan_run(cmd, &args, &err)?;
        println!("--place {name} --plan with the levers unset: {status}");
        for l in &lines {
            println!("  {l}");
        }
        Ok((status.success(), lines))
    }

    /// The unset rule's lines (the module header): `--place a` and `bp` draft
    /// and run the residency's default word, `--place gate` neither; each
    /// names its word `set`, and a run with no `--place` takes the cards'
    /// rule.
    fn unset_rule(dir: &Path, levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let mut ok = true;
        let picks = |lines: &[String], draft: &str, residency: &str| -> Result<bool, GateError> {
            let log = seat_log(lines);
            let d = log.one(&record::DRAFT_UNSET_GLM)?;
            let r = log.one(&record::RESIDENCY_UNSET_GLM)?;
            let listening = log.first(&record::LISTENING_GLM)?;
            let host = log.first(&record::RESIDENCY_HOST)?;
            println!(
                "  read: draft unset {}, residency unset {}, residency host {}, listening {}",
                d.word("draft")?,
                r.word("residency")?,
                host.is_some(),
                listening.is_some()
            );
            Ok(d.word("draft")? == draft
                && r.word("residency")? == residency
                && listening.is_none()
                && host.is_some() == (residency != "off"))
        };
        let (a_ok, a) = plan_only(dir, Some("a"))?;
        check(
            &mut ok,
            "unset_place_a_drafts_and_runs_mid_p0_s1",
            a_ok && picks(&a, "mtp", RESIDENCY_WORD)?,
        );
        // `--place bp` plans a stage card and an expert tier card: the clauses that read its plan
        // (or the no-`--place` rule's choice of it) need two cards in view. On one card each is
        // left by name, none relaxed: the placements `a` and `gate` keep theirs.
        let lack = tier::two_cards_lack_in(gpu_census::census()?.len());
        let (bp_ok, bp) = match &lack {
            None => plan_only(dir, Some("bp"))?,
            Some(why) => {
                println!(
                    "deferred(two cards) unset_place_bp_drafts_and_runs_mid_p0_s1, \
                     set_place_is_named_set (its `bp` word), unset_place_follows_the_census, \
                     unset_plans_take_the_ctx_default (its `bp` plan), \
                     unset_default_pool_is_p0_inside_the_headroom (its `bp` plan), \
                     plan_names_the_cards_free_bytes (its `bp` plan): {why}"
                );
                (true, Vec::new())
            }
        };
        if lack.is_none() {
            check(
                &mut ok,
                "unset_place_bp_drafts_and_runs_mid_p0_s1",
                bp_ok && picks(&bp, "mtp", RESIDENCY_WORD)?,
            );
        }
        let (g_ok, g) = plan_only(dir, Some("gate"))?;
        check(
            &mut ok,
            "unset_place_gate_runs_neither",
            g_ok && picks(&g, "off", "off")?,
        );
        // The plans each clause below reads, `bp`'s only where two cards are in view.
        let plans: Vec<(&str, &Vec<String>)> = [("a", &a), ("bp", &bp), ("gate", &g)]
            .into_iter()
            .filter(|(word, _)| *word != "bp" || lack.is_none())
            .collect();
        // The placement every run names (`place unset`): under the flag its
        // word, `why=set` and no tier count (the rule never asked the plan);
        // with none, on this box's two cards, the plan of `bp` kept — its
        // tier at or past the break-even, the experts within [`TIER_DRIFT`]
        // of this gate's own plan of the same question
        // ([`tier_experts_here`], the census the only difference) — the
        // unset rules of a serving placement, and
        // its plan on the cards `--place bp` plans (the `devices` list holds
        // each card's usable bytes, not its free ones). FAIL-first: a seat
        // that keeps `a` unset, or drops the tier it should keep, prints
        // `place=a` and a plan of one card; a seat that drops the flag names
        // the cards' rule under `--place a` and `gate`; a rule with no
        // break-even leaves the fields out.
        /// The `place unset` record's fields as the clauses read them.
        struct Placed {
            place: String,
            why: String,
            tier_experts: Option<u64>,
            break_even: Option<u64>,
            basis: String,
        }
        let placed = |lines: &[String]| -> Result<Placed, GateError> {
            let r = seat_log(lines).one(&record::PLACE_UNSET)?;
            Ok(Placed {
                place: r.word("place")?.to_owned(),
                why: r.text("why")?.to_owned(),
                tier_experts: r.opt_u64("tier_experts")?,
                break_even: r.opt_u64("break_even")?,
                basis: r.opt_word("basis")?.unwrap_or("").to_owned(),
            })
        };
        let devices = |lines: &[String]| -> Result<(String, Vec<String>), GateError> {
            let plan = seat_log(lines).one(&record::PLAN)?;
            let cards = plan
                .csv("devices")?
                .into_iter()
                .map(str::to_owned)
                .collect();
            Ok((plan.word("place")?.to_owned(), cards))
        };
        let mut named = true;
        for &(word, lines) in &plans {
            let p = placed(lines)?;
            println!(
                "--place {word}: place unset place={} why={} tier_experts={:?} \
                 break_even={:?} basis={}",
                p.place, p.why, p.tier_experts, p.break_even, p.basis
            );
            named &= p.place == word
                && p.why == "set"
                && p.tier_experts.is_none()
                && p.break_even == Some(BREAK_EVEN)
                && p.basis == "docs/cards/glmbp-ab.card";
        }
        check(&mut ok, "set_place_is_named_set", named);
        if lack.is_none() {
            let (u_ok, unset) = plan_only(dir, None)?;
            let follows = u_ok && {
                let p = placed(&unset)?;
                let (plan_place, cards) = devices(&unset)?;
                let (_, bp_cards) = devices(&bp)?;
                let ctx = seat_log(&unset).one(&record::PLAN)?.u64("ctx_max")?;
                let (here, terms) = tier_experts_here(levers, ctx)?;
                println!(
                    "no --place: place unset place={} why={} tier_experts={:?} \
                 break_even={:?} basis={}; plan place={plan_place} devices \
                 {cards:?} (--place bp: {bp_cards:?}); this gate's plan at the \
                 seat's ctx {ctx} holds {here} ±{TIER_DRIFT} on its own census, \
                 the tier card's terms {terms}",
                    p.place, p.why, p.tier_experts, p.break_even, p.basis
                );
                p.place == "bp"
                    && p.why == "two cards, tier at or past the break-even"
                    && p.tier_experts.is_some_and(|t| {
                        (here.saturating_sub(TIER_DRIFT)..=here + TIER_DRIFT).contains(&t)
                            && t >= BREAK_EVEN
                    })
                    && p.break_even == Some(BREAK_EVEN)
                    && p.basis == "docs/cards/glmbp-ab.card"
                    && picks(&unset, "mtp", RESIDENCY_WORD)?
                    && plan_place == "bp"
                    && cards.len() == 2
                    && cards == bp_cards
            };
            check(&mut ok, "unset_place_follows_the_census", follows);
        }
        // Every placement's `ctx` line: a rule word of the default rule's,
        // its context at or past the floor while the card holds it (a card
        // that holds less plans fewer, `card`, as qwen38 does). FAIL-first:
        // a seat that keeps the floor silently, or prints no line, turns
        // this red.
        let limit = {
            let path = ref_model_path()?;
            let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            glm_limit(&PlanInputs::read(&split)?)?
        };
        for &(place, lines) in &plans {
            let named = ctx_line(&lines.join("\n"))
                .is_some_and(|l| default_line_held(l, 1, limit) == Some(true));
            println!("--place {place}: a default ctx line holding its word {named}");
            check(&mut ok, "unset_plans_take_the_ctx_default", named);
        }
        // The default word's churn pool inside the plan's host terms: the
        // `residency host` record of a default load carries the word's
        // pinned count (0: no seed expert pinned, the pool every card expert
        // lands in) and the headroom left past it. FAIL-first: a default that
        // pins seed experts, or a pool past the headroom, turns this red.
        let mut pools = Vec::new();
        for &(_, lines) in plans.iter().filter(|(word, _)| *word != "gate") {
            let host = seat_log(lines).one(&record::RESIDENCY_HOST)?;
            pools.push((host.u64("pinned")?, host.i64("headroom_after")?));
        }
        println!("--place a and bp: residency host (pinned, headroom_after) {pools:?}");
        check(
            &mut ok,
            "unset_default_pool_is_p0_inside_the_headroom",
            pools
                .iter()
                .all(|&(pinned, after)| pinned == 0 && after >= 0),
        );
        // PIN(2026-10-14): the bound is the stage device's, not the bytes its
        // card plans: under `--place gate` on a larger device the card plans
        // fewer bytes than the device's, and `card_free` is still the
        // device's reading. Every plan line names its stage card's free bytes
        // at plan time, at most its device's usable bytes and under its
        // total: the census term the expert rule filled within (memguard).
        // FAIL-first: a plan line that drops it, or names it past that bound,
        // turns this red.
        let census = bloomery_gpu::census()?;
        for &(place, lines) in &plans {
            let plan = seat_log(lines).one(&record::PLAN)?;
            let free = plan.opt_u64("card_free")?;
            let limit = record::stage_device_free_limit(&plan, &census)?;
            let named = free.is_some_and(|f| f <= limit);
            println!(
                "--place {place}: card_free named and within usable {named}: card_free={free:?}, \
                 usable {limit}"
            );
            check(&mut ok, "plan_names_the_cards_free_bytes", named);
        }
        Ok(ok)
    }

    /// The unset rule's question asked by this gate on its own census, through
    /// the same shared pieces the seat's rule runs (`glm_place::tier_experts`,
    /// the call the seat's `Placed::of` makes with no encoder or side model):
    /// the offer's machine, its checkpoints reserved at the seat's chosen
    /// context `ctx` — read from the child's own `plan` record, so no context
    /// rule is restated here — the seat's plan levers, the NextN layer its
    /// unset draft runs (`mtp`, the word the `unset_place_bp_drafts…` clause
    /// reads from the same records, so a seat that stops drafting is caught
    /// there first) at [`DEFAULT_SLOTS`] slots, the count a `--plan` run with
    /// no `--parallel` asks at (the nextn plan carries its own two KDA lanes).
    /// The tier card's term list the plan charged returns beside the count,
    /// so a re-pin reads from the log what moved it.
    fn tier_experts_here(
        levers: &bloomery_levers::Levers,
        ctx: u64,
    ) -> Result<(u64, String), GateError> {
        let offer = Place::by_cards(&gpu_census::census()?)?;
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = PlanInputs::read(&split)?;
        let nextn = NextnInputs::read(&inputs)?;
        let plan_levers = PlanLevers::from_levers(levers)?;
        let machine = glm_machine(
            offer,
            crate::glm_place::tier_batch(offer, &inputs)?,
            DEFAULT_SLOTS,
            checkpoint_price(&inputs)?,
            ctx,
        )?(inputs.model.layers);
        let plan = inputs
            .plan_nextn_slots(&machine, ctx, &plan_levers, &nextn, DEFAULT_SLOTS)?
            .plan;
        let tier = plan.tier_n_l.iter().flatten().sum::<u64>();
        let terms = plan
            .cards
            .get(1)
            .map(|t| {
                format!(
                    "[{}]",
                    t.terms()
                        .iter()
                        .map(|(n, b)| format!("{n}={b}"))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .unwrap_or_else(|| "no tier card".to_owned());
        Ok((tier, terms))
    }

    /// The stage card's free bytes as a server's own `plan` record read
    /// them (the census reading its rule searched against). A server that
    /// printed no `plan` record or more than one, or a record without its
    /// `card_free`, is a named error, never an uncapped re-plan.
    fn server_card_free(err_log: &Path) -> Result<u64, GateError> {
        let free = server_log(err_log, record::BLOOMERY_SERVE_GLM)?
            .one(&record::PLAN)?
            .u64("card_free")?;
        println!("the server's plan record: card_free={free}");
        Ok(free)
    }

    /// The model's limit the seat holds a context to
    /// (`generate::choose_ctx_of`): the file's trained context, verified up
    /// to `ORACLE_POSITIONS`, the lesser, with its name.
    fn glm_limit(inputs: &PlanInputs) -> Result<(u64, &'static str), GateError> {
        Ok(model::placement::ctx::CtxLimit {
            trained: u64::try_from(inputs.hp.n_ctx_train)?,
            kernel: None,
            verified: Some((ORACLE_POSITIONS, "ORACLE_POSITIONS")),
        }
        .limit())
    }

    /// The plan's stage-card expert bytes, NVMe expert bytes and NVMe arena
    /// on the gate card at `ctx`, plain, as the server makes it; `None` when
    /// no plan takes the context.
    fn card_at(
        inputs: &PlanInputs,
        levers: &PlanLevers,
        ctx: usize,
        free: Option<u64>,
    ) -> Result<Option<(u64, u64, u64)>, GateError> {
        // The seat's ctx rule probes a machine per context, its checkpoints reserved at that probe's.
        let mut machine = workstation::plan_gate(inputs.model.layers);
        reserve_checkpoints(
            &mut machine,
            Seqs::priced(1, checkpoint_price(inputs)?),
            u64::try_from(ctx)?,
        )?;
        machine.cards[0].free_bytes = free;
        Ok(inputs
            .plan(&machine, u64::try_from(ctx)?, levers)
            .ok()
            .and_then(|p| {
                p.cards.first().map(|c| {
                    (
                        c.expert_bytes,
                        p.host.nvme_expert_bytes,
                        p.host.nvme_arena_bytes,
                    )
                })
            }))
    }

    /// The `ctx` clause (the module header): a plain server with no `--ctx`
    /// prints its `ctx` and `plan` lines before any load and is stopped
    /// there. Its one `ctx` line holds its word under the model's limit
    /// ([`glm_limit`], `ctx_ladder::default_line_held`), and this gate's own
    /// plans of the file at the card's free bytes agree: the default holds;
    /// the largest context they hold on the steps above the default
    /// ([`walk_up`]) is what the default is held to, itself or its coarse cell
    /// ([`fit_of`]); and the step above that largest does not hold.
    ///
    /// PIN(2026-12-06): the plans were asked for the default and the step
    /// above it, the short plan. Since e1babd764 (2026-12-05, round ctxfit) a
    /// fitted default is its plan's largest context rounded down to a coarse
    /// cell (`placement::ctx_ask::coarse_step`: a power of two of at most an
    /// eighth of the largest), so that step holds wherever the default is a
    /// cell: the plans are walked to their largest and the default is held to
    /// it. The derivation and the fixtures' readings are `ctx_ladder.rs`'s;
    /// this gate is real-only (`tools/ref/real-only.sh`), and on the box's RTX
    /// 5090 (2026-12-06) its fixture cannot plan (`disk-short`, exit 82), so
    /// the fitted arm was not read here.
    ///
    /// A server asked for [`FLAG_CTX`] takes it (below the floor, a value no
    /// default context can coincide with); one asked past the oracle is
    /// refused by name before it listens. Mutants: a default that starts a
    /// step low (neither the largest nor that largest's cell); a default that
    /// keeps the target whatever the card (the server's own plan refuses it by
    /// name before any line).
    fn ctx(dir: &Path, levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let own = dir.join("ctx");
        std::fs::create_dir_all(&own)?;
        let mut args: Vec<&str> = SERVER_ARGS.to_vec();
        let ctx_at = args
            .iter()
            .position(|&f| f == "--ctx")
            .ok_or("SERVER_ARGS names no --ctx")?;
        args.drain(ctx_at..ctx_at + 2);
        let wait_for = |served: &mut Served,
                        err_log: &Path,
                        want: &[&str]|
         -> Result<Vec<String>, GateError> {
            for _ in 0..LINE_POLLS {
                let text = std::fs::read_to_string(err_log).unwrap_or_default();
                if want.iter().all(|w| text.lines().any(|l| l.starts_with(w))) {
                    return Ok(text.lines().map(str::to_owned).collect());
                }
                if let Some(status) = served.child.try_wait()? {
                    return Err(format!(
                        "the server exited ({status}) before its lines; {}:\n{text}",
                        err_log.display()
                    )
                    .into());
                }
                std::thread::sleep(LINE_POLL);
            }
            Err(format!(
                "the server printed no {want:?} within {LINE_POLLS} polls; {}",
                err_log.display()
            )
            .into())
        };

        // The default arm: the rule's own line, the server stopped before
        // its load. Each arm's server takes its own directory — `spawn`
        // writes `server.err` inside the one it is given.
        let default = own.join("default");
        std::fs::create_dir_all(&default)?;
        let err_log = default.join("server.err");
        let mut served = Served::spawn(&args, &default, PLAIN)?;
        println!("ctx server pid {}", served.child.id());
        let lines = wait_for(&mut served, &err_log, &["ctx rule=", "plan "])?;
        println!("ctx: the default server stopped: {}", served.stop()?);
        let line = ctx_line(&lines.join("\n"))
            .ok_or("the default server printed no one `ctx` line")?
            .to_owned();
        println!("ctx: {line}");
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = PlanInputs::read(&split)?;
        let limit = glm_limit(&inputs)?;
        let plan_levers = PlanLevers::from_levers(levers)?;
        let free = Some(server_card_free(&err_log)?);
        let at = |c: u64| card_at(&inputs, &plan_levers, usize::try_from(c)?, free);
        let ctx = ctx_ladder::field(&line, "ctx").ok_or("the `ctx` line names no ctx")?;
        // The largest context the gate's own plans hold on the steps above the default: each
        // step planned until one is short (PIN(2026-12-06), the module header).
        let largest = walk_up(limit.0, ctx, |c| -> Result<bool, GateError> {
            Ok(at(c)?.is_some())
        })?;
        let fit = fit_of(limit.0, ctx, Some(largest));
        let above = step_above(limit.0, largest);
        let (at_ctx, at_above) = (at(ctx)?, above.map(at).transpose()?);
        println!(
            "ctx: the gate's plans: at {ctx} {at_ctx:?}, at the step above {above:?} {at_above:?}; \
             their largest context on the steps above the default {largest}, the default against \
             it {fit:?}; the limit {limit:?}"
        );
        let mut ok = true;
        // The line holds its word, and the gate's own plans agree: the card
        // holds the default; the default is the largest their steps hold above it or that
        // largest's coarse cell, and they do not hold the step above that largest.
        check(
            &mut ok,
            "ctx_default_is_the_largest_step_held",
            default_line_held(&line, 1, limit) == Some(true)
                && at_ctx.is_some()
                && matches!(fit, Fit::Cell { .. } | Fit::Target)
                && at_above.is_none_or(|a| a.is_none()),
        );

        let flag_ctx = FLAG_CTX.to_string();
        let mut flag = args.clone();
        flag.extend_from_slice(&["--ctx", flag_ctx.as_str()]);
        let flagdir = own.join("flag");
        std::fs::create_dir_all(&flagdir)?;
        let err_log = flagdir.join("server.err");
        let mut served = Served::spawn(&flag, &flagdir, PLAIN)?;
        let lines = wait_for(&mut served, &err_log, &["ctx rule="])?;
        println!("ctx: the flag server stopped: {}", served.stop()?);
        let line = lines
            .iter()
            .find(|l| l.starts_with("ctx rule="))
            .map(String::as_str)
            .ok_or("the flag server printed no `ctx` line")?
            .to_owned();
        println!("ctx: {line}");
        check(
            &mut ok,
            "ctx_flag_wins",
            field(&line, "rule") == Some("set")
                && field(&line, "ctx").and_then(|v| v.parse::<usize>().ok()) == Some(FLAG_CTX),
        );

        // A context past the oracle: refused by name before it listens.
        let over_ctx = OVER_CTX.to_string();
        let err = own.join("oracle.err");
        let cmd = server_command(UNSET)?;
        let args = [
            "--model",
            "glm",
            "--place",
            "gate",
            "--ctx",
            over_ctx.as_str(),
            "--parallel",
            "1",
        ];
        let (status, lines) = plan_run(cmd, &args, &err)?;
        let text = lines.join("\n");
        // PIN(2026-10-14): the shared check refuses before planning; the
        // clause pins its named slot limit instead of the planner's
        // `ctx_max` wording.
        let refused = format!(
            "--ctx asks {OVER_CTX} positions a slot, past this model's limit of {ORACLE_POSITIONS} \
             (ORACLE_POSITIONS; the file was trained at {}): the load stops; ask \
             {ORACLE_POSITIONS} or fewer a slot",
            inputs.hp.n_ctx_train
        );
        println!(
            "ctx: --ctx {OVER_CTX} --plan: {status}; named {}",
            text.contains(&refused)
        );
        check(
            &mut ok,
            "ctx_past_the_oracle_is_refused_by_name",
            !status.success() && text.contains(&refused),
        );

        // PIN(2026-10-14): the one-slot context ladder replaces the paged-growth
        // and default-second-slot-fallback clauses; those searches no longer run.
        Ok(ok)
    }

    /// The plain arm's drafted server, `BLOOMERY_DRAFT=mtp` with no
    /// residency (the module header): the prompt's greedy ids and the
    /// draft's counts.
    fn draft_only(dir: &Path, ids: &[u32], reference: &[u32]) -> Result<bool, GateError> {
        let dir = dir.join("mtp");
        std::fs::create_dir_all(&dir)?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&SERVER_ARGS, &dir, DRAFT_ONLY)?;
        println!("draft-only server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let load = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?;
        let draft = load.first(&record::LOAD_DRAFT_GLM)?;
        let lever = load.one(&record::RESIDENCY_LEVER)?;
        let (word, why) = (lever.word("residency")?, lever.word("why")?);
        let host = load.first(&record::RESIDENCY_HOST)?;
        println!(
            "draft-only records: load draft {:?}, residency lever {word} why={why}, residency \
             host {:?}",
            draft.as_ref().map(record::Fields::line),
            host.as_ref().map(record::Fields::line)
        );
        check(
            &mut ok,
            "draft_only_loads_the_draft_and_no_residency",
            draft.is_some() && word == "off" && why == "set" && host.is_none(),
        );
        let c = greedy(&url, ids, N_PREDICT, false)?;
        let got = ids_of(&c["tokens"])?;
        let stop = stop_of(&c)?.to_owned();
        let t = &c["timings"];
        println!(
            "draft-only completion tokens {got:?} stop_type={stop} draft_n={} draft_n_accepted={}",
            t["draft_n"], t["draft_n_accepted"]
        );
        check(
            &mut ok,
            "draft_only_carries_the_draft_counts",
            t["draft_n"].as_u64().is_some_and(|n| n > 0)
                && t["draft_n_accepted"].as_u64().is_some_and(|n| n > 0),
        );
        check(
            &mut ok,
            "draft_only_ids_are_the_plain_generate_glm5next",
            agree(&got, &stop, reference),
        );
        let top1 = json!({
            "prompt": ids, "n_predict": N_PREDICT, "temperature": 0.8, "top_k": 1, "seed": 42,
            "return_tokens": true, "cache_prompt": false,
        });
        let (st, text) = curl(&url("/completion"), Some(&top1), false)?;
        let k1 = json_of("/completion", st, &text)?;
        let sampled = ids_of(&k1["tokens"])?;
        let k1_stop = stop_of(&k1)?.to_owned();
        println!(
            "draft-only top_k 1 sample tokens {sampled:?} stop_type={k1_stop} draft_n={}",
            k1["timings"]["draft_n"]
        );
        check(
            &mut ok,
            "draft_only_top1_sample_drafts_the_plain_generate_glm5next",
            k1["timings"]["draft_n"].as_u64().is_some_and(|n| n > 0)
                && agree(&sampled, &k1_stop, reference),
        );
        ok &= cache(&url, &err_log, true)?;
        println!("draft-only server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The slot `slot` dropped and not saved (`POST
    /// /slots/<slot>?action=erase`): the prompt cache keeps what it held, and
    /// nothing more.
    fn erase(url: &dyn Fn(&str) -> String, slot: usize) -> Result<(), GateError> {
        let at = format!("/slots/{slot}?action=erase");
        let (st, body) = curl(&url(&at), Some(&json!({})), false)?;
        json_of(&at, st, &body)?;
        Ok(())
    }

    /// One greedy request of the `cache` clause as the clause reads it: its
    /// ids, `cache_n`, the draft's counts and stop, and the server's lines it
    /// printed (`cache` notes, `mtp prompt` records, `residency pass`
    /// records).
    struct Turn {
        tokens: Vec<u32>,
        cache_n: u64,
        draft_n: u64,
        accepted: u64,
        stop: String,
        lines: Vec<String>,
    }

    impl Turn {
        fn run(
            url: &dyn Fn(&str) -> String,
            err_log: &Path,
            ids: &[u32],
            cache: bool,
        ) -> Result<Turn, GateError> {
            let from = lines_from(err_log, 0)?.len();
            let c = greedy(url, ids, N_PREDICT, cache)?;
            let (draft_n, accepted) = draft_counts(&c)?;
            Ok(Turn {
                tokens: ids_of(&c["tokens"])?,
                cache_n: c["timings"]["cache_n"]
                    .as_u64()
                    .ok_or("/completion: missing or invalid timings.cache_n")?,
                draft_n,
                accepted,
                stop: stop_of(&c)?.to_owned(),
                lines: lines_from(err_log, from)?,
            })
        }

        fn show(&self, what: &str) {
            let picked: Vec<&String> = self
                .lines
                .iter()
                .filter(|l| l.contains(" cache ") || l.starts_with("mtp prompt "))
                .collect();
            println!(
                "{what}: tokens {:?} stop={} cache_n={} draft_n={} accepted={} lines {picked:?}",
                self.tokens, self.stop, self.cache_n, self.draft_n, self.accepted
            );
        }

        /// The `cache load` note this request printed: a state put back.
        fn loaded(&self) -> Option<&str> {
            self.lines
                .iter()
                .find(|l| l.contains(": cache load "))
                .map(String::as_str)
        }

        /// The `mtp prompt` records this request printed that say the draft
        /// skips, their `skipped` texts.
        fn skip_whys(&self) -> Result<Vec<String>, GateError> {
            skip_whys(&seat_log(&self.lines))
        }

        /// How many of them.
        fn skips(&self) -> Result<usize, GateError> {
            Ok(self.skip_whys()?.len())
        }
    }

    /// The `cache` clause on one server (`drafted`: its MTP draft runs; the
    /// residency off, so a sequence's bits are its own): session A's first
    /// turn fed fresh, B's turn, then A again against the same requests with
    /// no switch between, run first. Every request's end is sealed when it
    /// ends (its state copied on the card's lane under the next request,
    /// `glm5next::seq_save_async`) and an erase drops the slot, never the
    /// cache, so the run after B puts back (`seq_resume`) the state the
    /// no-switch run sealed:
    /// - (a) A's turn, its reply and a later text: with no switch it keeps
    ///   every position A held; after B it takes the state the no-switch
    ///   resend sealed (a `cache load` note), which carries a checkpoint at
    ///   that resend's prompt call's end, and keeps every id of the resend
    ///   but its last, its ids the no-switch run's; under the draft the
    ///   no-switch resend drafts and accepts, and the one after B forgets the
    ///   draft by name: it restores a prefix of the state, the parked rows
    ///   end at the state's end and not at the empty prompt call's, so one
    ///   `mtp prompt` record says it skips and it steps plainly (no counts);
    /// - (b) A's turn with another text in place of its reply, so the shared
    ///   prefix ends at the turn: with no switch it keeps the checkpoint at
    ///   the turn's prompt call's end; after B it takes the state the strip
    ///   sealed and keeps every id of the strip but its last, and its ids
    ///   are the run with no switch's.
    ///
    /// Mutants: the state carrying no point ((a) and (b) after B keep
    /// nothing); the KDA stores zeroed after the put-back ((a)'s ids move);
    /// the latent rows zeroed after it ((a)'s and (b)'s ids move); the seat's
    /// rule granting nothing of a saved state (no `cache load`: (a) and (b)
    /// keep nothing); the seat's lane off (`snapshots_async` false): the
    /// state is saved on the request path when B takes the slot, so (a) keeps
    /// the positions A held, (b) the turn's end, and under the draft the
    /// resend rejoins. The draft's side put back whole is held by
    /// [`resume_under_residency`], not here.
    fn cache(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
        drafted: bool,
    ) -> Result<bool, GateError> {
        let label = if drafted { "drafted" } else { "plain" };
        let p1 = rendered(url, json!([{ "role": "user", "content": TURN_A }]))?;
        let pb = rendered(url, json!([{ "role": "user", "content": TURN_B }]))?;
        let later = tokenized(url, LATER_A)?;
        let stripped = tokenized(url, STRIPPED_A)?;
        let with = |a: &[u32], b: &[u32], c: &[u32]| -> Vec<u32> {
            a.iter().chain(b).chain(c).copied().collect()
        };
        let mut ok = true;

        // (a) with no switch, then the slot dropped; the cache keeps the
        // state the resend sealed, which the switched run asks for.
        let r1 = Turn::run(url, err_log, &p1, false)?;
        r1.show(&format!("cache {label}: A's turn fresh"));
        if r1.stop != "limit" || r1.tokens.len() != N_PREDICT {
            return Err(format!(
                "the cache clause's A turn stopped at {} tokens ({}): the clause needs {N_PREDICT}",
                r1.tokens.len(),
                r1.stop
            )
            .into());
        }
        let resend = with(&p1, &r1.tokens, &later);
        let r2 = Turn::run(url, err_log, &resend, true)?;
        r2.show(&format!("cache {label}: A resent, no switch"));
        erase(url, 0)?;
        let a1 = Turn::run(url, err_log, &p1, false)?;
        a1.show(&format!("cache {label}: A's turn fresh again"));
        let b1 = Turn::run(url, err_log, &pb, true)?;
        b1.show(&format!("cache {label}: B's turn"));
        let a2 = Turn::run(url, err_log, &resend, true)?;
        a2.show(&format!("cache {label}: A resent after B"));
        let least = (p1.len() + N_PREDICT - 1) as u64;
        // PIN(2026-10-11): the resend after B keeps every id of the resend but its last, not the
        // no-switch run's `cache_n`; the no-switch resend's end was sealed (A's turn and its reply
        // are in it) and the erase kept it, so the resend after B takes it back at the checkpoint
        // its own prompt call ended at, while the no-switch resend still keeps A's held positions
        // (the state sealed after A's turn, which carries no point past them: its draft side may
        // hold one position more than the plain arm's, hence `>=`).
        let all_but_last = resend.len() as u64 - 1;
        check(
            &mut ok,
            &format!("cache_{label}_a_keeps_every_held_position_after_the_switch"),
            a1.tokens == r1.tokens
                && !b1.tokens.is_empty()
                && a2.loaded().is_some()
                && r2.loaded().is_none()
                && r2.cache_n >= least
                && a2.cache_n == all_but_last
                && a2.cache_n >= least,
        );
        check(
            &mut ok,
            &format!("cache_{label}_a_ids_are_the_run_with_no_switch"),
            !a2.tokens.is_empty() && a2.tokens == r2.tokens,
        );
        if drafted {
            let (a2_whys, r2_whys) = (a2.skip_whys()?, r2.skip_whys()?);
            println!(
                "cache {label}: draft skips A resent after B {a2_whys:?}, no switch {r2_whys:?}"
            );
            // PIN(2026-10-11): the resend after B forgets the draft by name and the no-switch
            // resend still rejoins; was both rejoined with equal counts. The resend after B takes
            // the state its no-switch twin sealed at a checkpoint below the state's end (a prefix
            // restore): the parked rows end at the state's end, its prompt call is empty and
            // starts where they do not, so the draft skips once (`SKIP_AT_JOIN`) and the request
            // steps plainly. The draft's side put back whole is held by `resume_under_residency`.
            check(
                &mut ok,
                "cache_drafted_a_draft_rejoins_where_a_left_it",
                r2_whys.is_empty()
                    && r2.draft_n > 0
                    && r2.accepted > 0
                    && a2_whys.len() == 1
                    && a2_whys[0].contains(SKIP_AT_JOIN)
                    && (a2.draft_n, a2.accepted) == (0, 0),
            );
        }

        // (b): the shared prefix ends at the turn, a checkpoint the prompt
        // call took at its end (the turn less its last id, which the first
        // step feeds).
        if stripped.first() == r1.tokens.first() {
            return Err(format!(
                "the replacement text's first id {:?} is the reply's: the shared prefix would not \
                 end at the turn",
                stripped.first()
            )
            .into());
        }
        let strip = with(&p1, &stripped, &[]);
        erase(url, 0)?;
        let c1 = Turn::run(url, err_log, &p1, false)?;
        let s1 = Turn::run(url, err_log, &strip, true)?;
        s1.show(&format!("cache {label}: A's turn replaced, no switch"));
        erase(url, 0)?;
        let c2 = Turn::run(url, err_log, &p1, false)?;
        let b2 = Turn::run(url, err_log, &pb, true)?;
        let s2 = Turn::run(url, err_log, &strip, true)?;
        s2.show(&format!("cache {label}: A's turn replaced after B"));
        let turn_end = p1.len() as u64 - 1;
        // PIN(2026-10-11): the strip after B keeps every id of the strip but its last, the
        // no-switch strip still the turn's end; the no-switch strip's end was sealed with a
        // checkpoint at its own prompt call's end, which the erase kept and the strip after B
        // takes back (it extends the turn's end, the checkpoint the first state carried).
        let strip_end = strip.len() as u64 - 1;
        check(
            &mut ok,
            &format!("cache_{label}_b_keeps_the_turns_end"),
            c1.tokens == r1.tokens
                && c2.tokens == r1.tokens
                && !b2.tokens.is_empty()
                && s2.loaded().is_some()
                && s1.cache_n == turn_end
                && s2.cache_n == strip_end,
        );
        check(
            &mut ok,
            &format!("cache_{label}_b_ids_are_the_run_with_no_switch"),
            !s2.tokens.is_empty() && s2.tokens == s1.tokens,
        );
        Ok(ok)
    }

    /// The `round_trip` clause on the plain server: a session as a chat
    /// client runs it. Its first turn is a chat request whose reply, the
    /// think span open past its prompt's length, is longer than its prompt;
    /// its second turn is the chat messages the client sends back — the
    /// reply's `content` and no `reasoning_content` — which the template
    /// renders with the think span empty, so the second turn's prompt parts
    /// from what the slot holds at the reply's first id. It keeps the first
    /// turn's prompt call's end (the checkpoint there: `cache_n` the first
    /// prompt less its last id), less than half of what the slot holds, and
    /// the slot's state is not saved on the request path (no `cache save`
    /// line with `off_path=false`): the second turn carries the slot's last
    /// prompt whole and drops only that prompt's reply, which the client
    /// never sends back. The first turn's end was sealed off the request
    /// path, and that copy lands under this request (a `cache landed` note of
    /// the slot's positions). Mutants: the seat's lane off (`snapshots_async`
    /// false) — no seal, no landing; with it the cache's half rule alone
    /// (llama-server's `f_keep < 0.5`), which saves the state here on the
    /// request path. The half rule alone saves nothing under the seal: the
    /// slot's state is already a cached one's.
    fn round_trip(url: &dyn Fn(&str) -> String, err_log: &Path) -> Result<bool, GateError> {
        erase(url, 0)?;
        let first = json!([{ "role": "user", "content": TURN_C }]);
        let p1 = rendered(url, first.clone())?;
        // Past the prompt less one, so the slot then holds more than twice
        // what the second turn keeps.
        let reply = p1.len() + 8;
        let body = json!({ "messages": first, "temperature": 0, "max_tokens": reply });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        let r1 = json_of("/v1/chat/completions", st, &text)?;
        let m1 = &r1["choices"][0]["message"];
        let finish = r1["choices"][0]["finish_reason"].as_str().unwrap_or("");
        let reasoning = m1["reasoning_content"].as_str().unwrap_or("");
        let content = m1["content"].as_str().unwrap_or("").to_owned();
        println!(
            "round trip: a first turn of {} ids, a reply of {reply} ({finish}): reasoning \
             {reasoning:?} content {content:?} timings {}",
            p1.len(),
            r1["timings"]
        );
        if finish != "length" || reasoning.is_empty() {
            return Err(format!(
                "the round trip's first reply ended {finish:?} with reasoning {reasoning:?}: the \
                 clause needs {reply} ids that open with the think span"
            )
            .into());
        }
        let mut messages = vec![first[0].clone()];
        messages.push(json!({ "role": "assistant", "content": content }));
        messages.push(json!({ "role": "user", "content": LATER_C }));
        let messages = Value::Array(messages);
        let p2 = rendered(url, messages.clone())?;
        if !p2.starts_with(&p1) {
            return Err(format!(
                "the second turn's {} ids do not carry the first turn's {} whole",
                p2.len(),
                p1.len()
            )
            .into());
        }
        let from = lines_from(err_log, 0)?.len();
        let body = json!({ "messages": messages, "temperature": 0, "max_tokens": 4 });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        let t = json_of("/v1/chat/completions", st, &text)?["timings"].clone();
        let window = lines_from(err_log, from)?;
        // PIN(2026-10-11): the saves read are the request path's (`off_path=false`) and the first
        // turn's sealed copy must land in the window; was every `cache save` line. Every request's
        // end is sealed off the path, and the second turn's own end prints its `cache save` (with
        // `off_path=true`) into this window once its response is out; the half rule alone saves
        // nothing here, the slot's state being a cached one's already (`PromptCache::covers`).
        let saves: Vec<&String> = window
            .iter()
            .filter(|l| l.contains(": cache save ") && l.contains("off_path=false"))
            .collect();
        let held = p1.len() + reply - 1;
        let landed = window
            .iter()
            .any(|l| l.contains(": cache landed ") && l.contains(&format!("positions={held} ")));
        let want = p1.len() as u64 - 1;
        println!(
            "round trip: a second turn of {} ids, the slot holding {held}: cache_n={} (want {want}) \
             cache_ms={} request-path saves {saves:?}, the first turn's copy landed {landed}",
            p2.len(),
            t["cache_n"],
            t["cache_ms"]
        );
        let mut ok = true;
        check(
            &mut ok,
            "round_trip_keeps_the_prompt_calls_end_and_saves_nothing",
            t["cache_n"].as_u64() == Some(want) && saves.is_empty() && landed,
        );
        Ok(ok)
    }

    /// The shared-prefix clause ([`prefix_restore`]) on the server at `url`:
    /// prompt A of [`PREFIX_A`] ids from the gate's turn, B another turn, and
    /// C sharing [`PREFIX_SHARED`] of A's ids keeps [`PREFIX_KEPT`] of them
    /// from the host cache (the checkpoint at twice the spacing, which the
    /// saved state carries beside its last one), its ids a fresh run's.
    ///
    /// Mutant: a save that carries its last checkpoint alone (C keeps 0).
    fn prefix(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let t = PrefixRestore {
            a: TURN_A,
            b: TURN_B,
            tail: LATER_A,
            a_len: PREFIX_A,
            shared: PREFIX_SHARED,
            kept: PREFIX_KEPT,
            n: N_PREDICT,
        };
        prefix_restore(url, dir, &mut ok, &t, &|| erase(url, 0))?;
        Ok(ok)
    }

    /// The `prefix` arm: the plain arm's server and [`prefix`] alone.
    fn prefix_alone(dir: &Path) -> Result<bool, GateError> {
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&SERVER_ARGS, dir, PLAIN)?;
        println!("prefix server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let ok = prefix(&url, dir)?;
        println!("prefix server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// Under the residency, a state put back runs on the slot map as it
    /// stands (the state carries none): A's turn, B's, A resent — put back (a
    /// `cache load` note), every held position kept, its passes printing
    /// their `residency pass` records, and the draft rejoining (no `mtp
    /// prompt` record says it skips, and it drafts). Its ids are printed, not
    /// held: B's passes land flips, and a flip moves an expert between the
    /// host and the card, whose sums round another way. Mutant: the draft's
    /// side not put back (the draft skips by name).
    fn resume_under_residency(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
    ) -> Result<bool, GateError> {
        let p1 = rendered(url, json!([{ "role": "user", "content": TURN_A }]))?;
        let pb = rendered(url, json!([{ "role": "user", "content": TURN_B }]))?;
        let later = tokenized(url, LATER_A)?;
        let a1 = Turn::run(url, err_log, &p1, false)?;
        a1.show("residency resume: A's turn fresh");
        let b1 = Turn::run(url, err_log, &pb, true)?;
        b1.show("residency resume: B's turn");
        let resend: Vec<u32> = p1.iter().chain(&a1.tokens).chain(&later).copied().collect();
        let a2 = Turn::run(url, err_log, &resend, true)?;
        a2.show("residency resume: A resent after B");
        let a2_passes = passes(&seat_log(&a2.lines))?;
        let a2_skips = a2.skips()?;
        println!(
            "residency resume: A resent's passes (kind, kept, landed) {a2_passes:?}, draft skips \
             {a2_skips}"
        );
        let mut ok = true;
        check(
            &mut ok,
            "drafted_resume_runs_on_the_map_as_it_stands",
            a1.tokens.len() == N_PREDICT
                && !b1.tokens.is_empty()
                && a2.loaded().is_some()
                && a2.cache_n >= (p1.len() + N_PREDICT - 1) as u64
                && !a2.tokens.is_empty()
                && !a2_passes.is_empty()
                && a2_skips == 0
                && a2.draft_n > 0,
        );
        Ok(ok)
    }

    /// The `mtp prompt` records of `log` that say the draft skips (their
    /// `skipped` not `none`), their `skipped` texts.
    fn skip_whys(log: &Log) -> Result<Vec<String>, GateError> {
        let mut whys = Vec::new();
        for f in log.all(&record::MTP_PROMPT)? {
            let why = f.text("skipped")?;
            if why != "none" {
                whys.push(why.to_owned());
            }
        }
        Ok(whys)
    }

    /// (s4) the context split's refusals (module header), each a `--plan` run
    /// under the draft-only levers that must end before the plan: a `--ctx`
    /// whose split leaves a slot fewer positions than the draft's window, and
    /// `--parallel 0`.
    fn split_refused(dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        for (name, flags, want) in [
            (
                "split_under_the_window_is_refused_by_name",
                &["--ctx", "4", "--parallel", "2"][..],
                "--ctx 4: --parallel 2 splits it to 2 positions a slot, under the 3 a slot needs",
            ),
            (
                "parallel_0_is_refused_by_name",
                &["--parallel", "0"][..],
                "--parallel 0: the server serves no slot",
            ),
        ] {
            let err = dir.join(format!("{name}.err"));
            let cmd = server_command(DRAFT_ONLY)?;
            let args: Vec<&str> = ["--model", "glm", "--place", "gate"]
                .into_iter()
                .chain(flags.iter().copied())
                .collect();
            let (status, lines) = plan_run(cmd, &args, &err)?;
            let named = lines.iter().any(|l| l.contains(want));
            // The `ctx` line no record kind reads; the plan through its own.
            let planned = lines.iter().any(|l| l.starts_with("ctx rule="))
                || seat_log(&lines).first(&record::PLAN)?.is_some();
            println!(
                "slots: {} --plan: {status}; named {named}, planned {planned}",
                flags.join(" ")
            );
            check(&mut ok, name, !status.success() && named && !planned);
        }
        Ok(ok)
    }

    /// [`SERVER_ARGS`] with `slots` slots in a total context of `ctx`.
    fn slots_args<'a>(ctx: &'a str, slots: &'a str) -> Result<Vec<&'a str>, GateError> {
        let mut args: Vec<&str> = SERVER_ARGS.to_vec();
        for (flag, value) in [("--ctx", ctx), ("--parallel", slots)] {
            let at = (args.iter().position(|&a| a == flag))
                .ok_or_else(|| format!("SERVER_ARGS names no {flag}"))?;
            args[at + 1] = value;
        }
        Ok(args)
    }

    /// (s5) the slots clause (module header) on a server of two resident
    /// slots started into `<dir>/slots`, the draft on, no residency and the
    /// rounds counted: two prompts alone, then both at once.
    fn slots_flow_together(dir: &Path) -> Result<bool, GateError> {
        let dir = dir.join("slots");
        std::fs::create_dir_all(&dir)?;
        let ctx = SLOTS_CTX.to_string();
        let args = slots_args(&ctx, "2")?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&args, &dir, DRAFT_ONLY_STATS)?;
        println!("slots server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let listening = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?
            .one(&record::LISTENING_GLM)?
            .u64("ctx")?;
        let (st, text) = curl(&url("/props"), None, false)?;
        let props = json_of("/props", st, &text)?;
        let (n_ctx, slots) = (props["n_ctx"].as_u64(), props["total_slots"].as_u64());
        // The stage card's KV term a plan of one and of two sequences counts
        // at a slot's context (`PlanInputs::kv_term`, the next-token layer's
        // store in its own plan, `/props`' `draft` class): the trunk's stores
        // for each, the bytes beside them for the second.
        let path = ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let inputs = PlanInputs::read(&split)?;
        let nextn = NextnInputs::read(&inputs)?;
        let half = u64::try_from(SLOTS_CTX / 2)?;
        let trunk = 0..inputs.hp.n_trunk;
        let kv = |n| inputs.kv_term(trunk.clone(), half, KdaLanes::Two, Some(&nextn), n);
        let (one, two) = (kv(1)?, kv(2)?);
        let vram = props["engine"]["placement"]["vram_kv_bytes"].as_u64();
        println!(
            "slots: listening ctx {listening}; /props total_slots {slots:?}, n_ctx {n_ctx:?}, \
             vram_kv_bytes {vram:?} (the plan's KV term of two sequences {two}, of one {one})"
        );
        check(
            &mut ok,
            "slots_split_the_context",
            slots == Some(2) && listening == half && n_ctx == Some(half),
        );
        check(
            &mut ok,
            "slots_props_count_every_sequence",
            vram == Some(two),
        );
        // The `parallel` line printed before the load names the round's
        // shape the open chose: one pass, the body's pass of several slots
        // holding both slots' drafted windows.
        let parallel_line = std::fs::read_to_string(&err_log)?
            .lines()
            .find(|l| l.starts_with("parallel "))
            .ok_or("the slots server printed no parallel line")?
            .to_owned();
        println!("slots: {parallel_line}");
        check(
            &mut ok,
            "slots_parallel_line_names_one_pass",
            field(&parallel_line, "pass") == Some("one"),
        );
        // A request's ids and the draft's counts.
        let run = |v: &Value| -> Result<(Vec<u32>, u64, u64), GateError> {
            let (drafts, accepted) = draft_counts(v)?;
            Ok((ids_of(&v["tokens"])?, drafts, accepted))
        };
        let a_ids = rendered(&url, json!([{ "role": "user", "content": TURN_A }]))?;
        let c_ids = rendered(&url, json!([{ "role": "user", "content": TURN_C }]))?;
        let (mut alone, mut stops) = (Vec::new(), Vec::new());
        for ids in [&a_ids, &c_ids] {
            let v = greedy(&url, ids, SLOTS_PREDICT, false)?;
            stops.push(stop_of(&v)?.to_owned());
            alone.push(run(&v)?);
        }
        let busy = |decodes: f64| -> Result<f64, GateError> {
            Ok(metric(&url, "n_busy_slots_per_decode")?.unwrap_or(f64::NAN) * decodes)
        };
        let decode0 = metric(&url, "n_decode_total")?.unwrap_or(f64::NAN);
        let busy0 = busy(decode0)?;
        // The alone runs print no record (a round of one busy slot is a
        // select and a pass), so the window opens empty; taken anyway, so the
        // together run's records are exactly the ones after this point.
        let before = round_count(&err_log)?;
        let together: Vec<Option<(Vec<u32>, u64, u64)>> = both_at_once(
            &url,
            [greedy_body(&a_ids), greedy_body(&c_ids)],
            ["slots A", "slots C"],
        )?
        .iter()
        .map(|v| v.as_ref().map(run).transpose())
        .collect::<Result<_, _>>()?;
        let decode1 = metric(&url, "n_decode_total")?.unwrap_or(f64::NAN);
        let busy1 = busy(decode1)?;
        let swaps = metric(&url, "swaps_total")?;
        let ratio = (busy1 - busy0) / (decode1 - decode0);
        let count = |r: &(Vec<u32>, u64, u64)| (r.0.len(), r.1, r.2);
        println!(
            "slots alone (ids, drafts, accepted) {:?} and {:?}, stop types {stops:?}; together \
             {:?} and {:?}; decode {decode0} -> {decode1}, busy {busy0} -> {busy1}, busy a call \
             {ratio:.3}, swaps {swaps:?}",
            count(&alone[0]),
            count(&alone[1]),
            together[0].as_ref().map(count),
            together[1].as_ref().map(count),
        );
        check(
            &mut ok,
            "slots_alone_runs_are_whole_and_draft",
            alone.iter().all(|a| a.0.len() == SLOTS_PREDICT && a.1 > 0),
        );
        check(
            &mut ok,
            "slots_together_ids_and_draft_counts_are_alone",
            together[0].as_ref() == Some(&alone[0]) && together[1].as_ref() == Some(&alone[1]),
        );
        check(
            &mut ok,
            "slots_rounds_carry_both_slots",
            swaps.is_none_or(|v| v == 0.0) && ratio >= SLOTS_RATIO,
        );
        // The together window's drafted rounds (`cmd=pass`): a step round of
        // two rows (both slots at their prompt's last id) keeps the fallback
        // loop on a NextN load, the one-pass step round being the plain
        // load's, and a pass round of one row (the other slot stepping) is
        // one pass in either shape, so the clause reads the pass rounds and
        // needs one of two rows among them.
        let window = rounds_from(&err_log, before)?;
        let pass_rounds = of_cmd(&window, "pass");
        let one_pass = pass_rounds.iter().any(|r| r.u64("rows") == Ok(2))
            && pass_rounds
                .iter()
                .all(|r| r.u64("slots") == Ok(2) && r.u64("passes") == Ok(1));
        print_rounds("slots", &window, &pass_rounds);
        check(&mut ok, "slots_pass_rounds_run_one_pass", one_pass);
        ok &= slots_sampled(&url, &err_log, [&a_ids, &c_ids], &alone[0])?;
        ok &= slots_skipping(&url, &err_log, [&a_ids, &c_ids])?;
        let long = repeated_ids(&url, PREFIX_TEXT, YIELD_IDS)?;
        long_prompt_yields(&url, &mut ok, (&a_ids, &long), YIELD_PARTS)?;
        println!("slots server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The (s5) server's sampled clauses (the module header): two sampled
    /// requests ([`sampled_body`], [`SEEDS`]) alone, then both at once, then
    /// the greedy `ids[0]` beside the sampled `ids[1]`, `greedy_alone` the
    /// greedy request's alone run (its ids, draft count and accepted).
    ///
    /// A sampled request drafts alone (`Engine::advance_sampled`, its
    /// sampler drawing each kept id from the verified rows) and beside
    /// another busy slot: its pass is a row of the round's one
    /// `Engine::advance_slots` with its draw, the seat's one pass of the
    /// busy slots' windows (`serve_seats::rounds::pass_rows_one_pass`), each
    /// window's ids drawn from its own verified rows, so its ids are its
    /// alone run's. So the clauses pin one shape: a round of two sampled
    /// slots, and a round of a greedy and a sampled slot, is one `cmd=pass`
    /// record of `rows=2`, `slots=2` and `passes=1`, and each request's ids
    /// (and the greedy one's draft counts) its alone run's.
    fn slots_sampled(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
        ids: [&[u32]; 2],
        greedy_alone: &(Vec<u32>, u64, u64),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let mut alone = Vec::new();
        for (ids, seed) in ids.iter().zip(SEEDS) {
            let (st, text) = curl(&url("/completion"), Some(&sampled_body(ids, seed)), false)?;
            alone.push(json_of("/completion", st, &text)?);
        }
        // PIN(2026-10-29): sampled windows now share the verify pass; retire the step-only and run-apart clauses.
        // Each round of two rows among `window`'s pass rounds, and every pass
        // round one pass of both slots.
        let one_pass = |window: &[record::Fields]| {
            let passes = of_cmd(window, "pass");
            print_rounds("slots sampled", window, &passes);
            passes.iter().any(|r| r.u64("rows") == Ok(2))
                && passes
                    .iter()
                    .all(|r| r.u64("slots") == Ok(2) && r.u64("passes") == Ok(1))
        };
        let before = round_count(err_log)?;
        let together = both_at_once(
            url,
            [
                sampled_body(ids[0], SEEDS[0]),
                sampled_body(ids[1], SEEDS[1]),
            ],
            ["sampled A", "sampled C"],
        )?;
        let window = rounds_from(err_log, before)?;
        let ids_of_v = |v: &Value| ids_of(&v["tokens"]);
        let drafted = |v: &Value| v["timings"]["draft_n"].as_u64().is_some_and(|n| n > 0);
        let alone_ids = alone.iter().map(ids_of_v).collect::<Result<Vec<_>, _>>()?;
        let together_ids = together
            .iter()
            .map(|v| v.as_ref().map(ids_of_v).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        println!(
            "slots sampled alone {:?} and {:?} ids, together {:?} and {:?}",
            alone_ids[0].len(),
            alone_ids[1].len(),
            together_ids[0].as_ref().map(Vec::len),
            together_ids[1].as_ref().map(Vec::len),
        );
        check(
            &mut ok,
            "slots_sampled_together_ids_are_alone",
            alone
                .iter()
                .zip(&alone_ids)
                .all(|(v, a)| !a.is_empty() && drafted(v))
                && together
                    .iter()
                    .zip(&together_ids)
                    .zip(&alone_ids)
                    .all(|((t, ti), a)| t.as_ref().is_some_and(drafted) && ti.as_ref() == Some(a)),
        );
        check(
            &mut ok,
            "slots_sampled_rounds_run_one_pass",
            one_pass(&window),
        );

        let before = round_count(err_log)?;
        let mixed = both_at_once(
            url,
            [greedy_body(ids[0]), sampled_body(ids[1], SEEDS[1])],
            ["mixed greedy A", "mixed sampled C"],
        )?;
        let window = rounds_from(err_log, before)?;
        let counts = |v: &Value| -> Result<(Vec<u32>, u64, u64), GateError> {
            let (drafts, accepted) = draft_counts(v)?;
            Ok((ids_of_v(v)?, drafts, accepted))
        };
        let greedy_mixed = mixed[0].as_ref().map(counts).transpose()?;
        let sampled_mixed = mixed[1].as_ref().map(ids_of_v).transpose()?;
        println!(
            "slots mixed greedy (ids, drafts, accepted) {:?} against alone {:?}; sampled {:?} ids",
            greedy_mixed.as_ref().map(|c| (c.0.len(), c.1, c.2)),
            (greedy_alone.0.len(), greedy_alone.1, greedy_alone.2),
            sampled_mixed.as_ref().map(Vec::len),
        );
        check(
            &mut ok,
            "slots_mixed_together_ids_are_alone",
            greedy_mixed.as_ref() == Some(greedy_alone)
                && sampled_mixed.as_ref() == Some(&alone_ids[1]),
        );
        check(
            &mut ok,
            "slots_mixed_rounds_run_one_pass",
            one_pass(&window),
        );
        Ok(ok)
    }

    /// The (s5) skipping clause (the module header): a slot whose draft skips
    /// steps alone beside a drafting one. `ids[0]` greedy leaves its slot
    /// holding the turn and its reply, the draft's waiting rows at the
    /// reply's end; the strip — that prompt with [`STRIPPED_A`] in place of
    /// the reply, `cache_prompt` on — keeps the checkpoint the turn's prompt
    /// call took at its end and its prompt call starts there, where the
    /// waiting rows do not end, so the draft skips and the request steps
    /// plainly. The strip alone first, its end sealed (the draft's side a
    /// parked skip); then both slots dropped (an erase keeps the cache), the
    /// history built again, the second turn `ids[1]` run alone on the other
    /// slot (`cache_prompt` off: a resend of it with the cache on would cut
    /// its own held end the same way and skip too), and the strip beside that
    /// turn posted at once: the together strip takes the state its alone run
    /// sealed back in place of the cut, so it keeps all of its ids but the
    /// last, its prompt call is empty and its parked skip prints no join
    /// record; the seat turns the skipping slot off before each one-pass
    /// round, the round running its plain pass beside the drafting slot's
    /// window, and each request's ids — the drafting one's counts too — are
    /// its alone run's. Mutants: the seat not turning a skipping slot off —
    /// the slot joins the pass as its one plain row, which the body's NextN
    /// pass of several slots refuses by name, the server dies and this clause
    /// goes red; the seat's lane off (`snapshots_async` false) — the strip
    /// keeps the turn's end, its prompt call starts there and the join's skip
    /// record returns.
    fn slots_skipping(
        url: &dyn Fn(&str) -> String,
        err_log: &Path,
        ids: [&[u32]; 2],
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let stripped = tokenized(url, STRIPPED_A)?;
        let strip: Vec<u32> = ids[0].iter().chain(&stripped).copied().collect();
        // The fixture: the first turn's reply greedy to the limit, and the
        // replacement text parting at the reply, so the strip shares exactly
        // the turn and cuts to its prompt call's end.
        let first = greedy(url, ids[0], SLOTS_PREDICT, false)?;
        let reply = ids_of(&first["tokens"])?;
        let stopped = stop_of(&first)?;
        if stopped != "limit" || reply.len() != SLOTS_PREDICT {
            return Err(format!(
                "the skipping clause's first turn stopped at {} tokens ({stopped}): the clause \
                 needs {SLOTS_PREDICT}",
                reply.len()
            )
            .into());
        }
        if stripped.first() == reply.first() {
            return Err(format!(
                "the replacement text's first id {:?} is the reply's: the strip would carry the \
                 reply's start, not part at the turn",
                stripped.first()
            )
            .into());
        }
        let turn_end = ids[0].len() as u64 - 1;
        let plain = |v: &Value| v["timings"].get("draft_n").is_none();
        let cache_n = |v: &Value| v["timings"]["cache_n"].as_u64();
        let run_of = |v: &Value| -> Result<(Vec<u32>, u64, u64), GateError> {
            let (drafts, accepted) = draft_counts(v)?;
            Ok((ids_of(&v["tokens"])?, drafts, accepted))
        };
        // The `mtp prompt` records of `lines` that say the draft skips, their
        // `skipped` texts.
        let skips_of = |lines: &[String]| skip_whys(&seat_log(lines));
        // The strip alone on that history: the checkpoint the turn's prompt
        // call took at its end kept, the draft skipping from its prompt call
        // (its rounds one request's, a select and a plain pass, printing no
        // round record and no turn-off record).
        let from = lines_from(err_log, 0)?.len();
        let alone = greedy(url, &strip, SLOTS_PREDICT, true)?;
        let alone_ids = ids_of(&alone["tokens"])?;
        let alone_skips = skips_of(&lines_from(err_log, from)?)?;
        println!(
            "slots skipping: the strip alone {} ids ({}) cache_n {:?} (the turn's end \
             {turn_end}) draft_n {}, skips {alone_skips:?}",
            alone_ids.len(),
            stop_of(&alone)?,
            cache_n(&alone),
            alone["timings"]["draft_n"],
        );
        // The history again and the fresh drafting turn alone; then both at
        // once, the strip's slot the one holding the history (the prefix it
        // shares) and the turn's the other; the strip's cache holds the state
        // its alone run sealed.
        erase(url, 0)?;
        erase(url, 1)?;
        greedy(url, ids[0], SLOTS_PREDICT, false)?;
        let turn_alone = run_of(&greedy(url, ids[1], SLOTS_PREDICT, false)?)?;
        let before = round_count(err_log)?;
        let from = lines_from(err_log, 0)?.len();
        let together = both_at_once(
            url,
            [strip_body(&strip), greedy_body(ids[1])],
            ["slots strip", "slots drafting turn"],
        )?;
        let window = rounds_from(err_log, before)?;
        let passes = of_cmd(&window, "pass");
        let skips = skips_of(&lines_from(err_log, from)?)?;
        let strip_at = together[0].as_ref();
        let turn_at = together[1].as_ref();
        let strip_ids = strip_at.map(|v| ids_of(&v["tokens"])).transpose()?;
        let strip_drafts = strip_at.map(draft_counts).transpose()?.map(|(d, _)| d);
        let turn_together = turn_at.map(run_of).transpose()?;
        println!(
            "slots skipping: together the strip {:?} ids cache_n {:?} draft_n {strip_drafts:?}, \
             the turn (ids, drafts, accepted) {turn_together:?} of alone {turn_alone:?}; skips \
             {skips:?}",
            strip_ids.as_ref().map(Vec::len),
            strip_at.and_then(cache_n),
        );
        print_rounds("slots skipping", &window, &passes);
        // PIN(2026-10-11): the together strip keeps every id of the strip but its last, the alone
        // strip still the turn's end; the alone strip's end was sealed, its draft side a parked
        // skip, the erase kept it, and the together strip takes it back (its kept points include
        // the strip's last id's checkpoint, which its prompt call ended at), so it steps plainly
        // from an empty prompt call.
        let strip_end = strip.len() as u64 - 1;
        check(
            &mut ok,
            "slots_skipping_slot_steps_alone_beside_a_drafting_one",
            !alone_ids.is_empty()
                && alone_skips.iter().any(|s| s.contains(SKIP_AT_JOIN))
                && plain(&alone)
                && cache_n(&alone) == Some(turn_end)
                && strip_ids.as_deref() == Some(alone_ids.as_slice())
                && strip_at.is_some_and(plain)
                && strip_at.and_then(cache_n) == Some(strip_end)
                && turn_together.as_ref() == Some(&turn_alone)
                && turn_alone.1 > 0,
        );
        check(
            &mut ok,
            "slots_skipping_rounds_step_the_off_slot_alone",
            !passes.is_empty()
                && passes.iter().all(|r| {
                    r.u64("rows") == Ok(2) && r.u64("slots") == Ok(2) && r.u64("passes") == Ok(2)
                }),
        );
        // PIN(2026-10-11): the together window holds the turn-off record and no join record; was
        // both. The together strip takes its alone run's sealed state back whole to its last id:
        // its prompt call is empty, the parked skip prints no join, and the seat's turn-off before
        // each one-pass round is the only record naming the skip.
        check(
            &mut ok,
            "slots_skipping_records_name_the_skip_and_the_turn_off",
            !skips.iter().any(|s| s.contains(SKIP_AT_JOIN))
                && skips.iter().any(|s| s.contains(SKIP_TURNED_OFF)),
        );
        Ok(ok)
    }

    /// A greedy `/completion` body of `ids`: [`SLOTS_PREDICT`] tokens at
    /// temperature 0, `cache_prompt` off.
    fn greedy_body(ids: &[u32]) -> Value {
        json!({
            "prompt": ids, "n_predict": SLOTS_PREDICT, "temperature": 0,
            "return_tokens": true, "cache_prompt": false,
        })
    }

    /// A sampled `/completion` body of `ids`: [`SLOTS_PREDICT`] tokens at
    /// temperature 0.8 among the top 40 with `seed`, `cache_prompt` off —
    /// the server steps it, a `next` a token, and never drafts it.
    fn sampled_body(ids: &[u32], seed: u64) -> Value {
        json!({
            "prompt": ids, "n_predict": SLOTS_PREDICT, "temperature": 0.8, "top_k": 40,
            "seed": seed, "return_tokens": true, "cache_prompt": false,
        })
    }

    /// The skipping clause's request of `ids` (the first turn's prompt with
    /// [`STRIPPED_A`] in place of its reply): greedy, `cache_prompt` on — the
    /// request that keeps the turn's prompt call's end, where the draft's
    /// waiting rows do not end, and so skips.
    fn strip_body(ids: &[u32]) -> Value {
        json!({
            "prompt": ids, "n_predict": SLOTS_PREDICT, "temperature": 0,
            "return_tokens": true, "cache_prompt": true,
        })
    }

    /// The `/completion` requests of `bodies` posted at once, each on a
    /// helper thread of its own: each one's response, in order, or `None`
    /// (printed under its name) when it failed.
    fn both_at_once<const N: usize>(
        url: &dyn Fn(&str) -> String,
        bodies: [Value; N],
        names: [&str; N],
    ) -> Result<Vec<Option<Value>>, GateError> {
        type Answer = Result<(u16, String), String>;
        let mut posted: Vec<(JoinHandle<()>, mpsc::Receiver<Answer>)> = Vec::new();
        for (b, name) in bodies.into_iter().zip(names) {
            let u = url("/completion");
            let (tx, rx) = mpsc::channel();
            let (h, _) = spawn_helper("slots-request", Placement::Float, move || {
                let _ = tx.send(curl(&u, Some(&b), false).map_err(|e| e.to_string()));
            })
            .map_err(|e| format!("{name}: {}", e.what()))?;
            posted.push((h, rx));
        }
        let mut out = Vec::new();
        for ((h, rx), name) in posted.into_iter().zip(names) {
            h.join()
                .map_err(|_| format!("{name}: the request's thread panicked"))?;
            let answer = rx
                .recv()
                .map_err(|_| format!("{name}: the request's thread gave no answer"))?;
            match answer
                .map_err(GateError::from)
                .and_then(|(st, text)| json_of("/completion", st, &text))
            {
                Ok(v) => out.push(Some(v)),
                Err(e) => {
                    println!("{name}: the request failed: {e}");
                    out.push(None);
                }
            }
        }
        Ok(out)
    }

    /// The `slots round` records the server has printed so far.
    fn round_count(err_log: &Path) -> Result<usize, GateError> {
        Ok(seat_log(&lines_from(err_log, 0)?)
            .all(&record::SLOTS_ROUND)?
            .len())
    }

    /// The `slots round` records after the first `before`.
    fn rounds_from(err_log: &Path, before: usize) -> Result<Vec<record::Fields>, GateError> {
        let mut rounds = seat_log(&lines_from(err_log, 0)?).all(&record::SLOTS_ROUND)?;
        Ok(rounds.split_off(before.min(rounds.len())))
    }

    /// The `slots round` and `slot call` records past line `after` of the
    /// server's stderr, in the order the engine thread printed them.
    fn records_past(err_log: &Path, after: usize) -> Result<Vec<record::Fields>, GateError> {
        let log = seat_log(&lines_from(err_log, 0)?);
        let mut past: Vec<record::Fields> = log
            .all(&record::SLOTS_ROUND)?
            .into_iter()
            .chain(log.all(&record::SLOT_CALL)?)
            .filter(|r| r.at() > after)
            .collect();
        past.sort_by_key(record::Fields::at);
        Ok(past)
    }

    /// The records of `window` whose command is `cmd`.
    fn of_cmd<'a>(window: &'a [record::Fields], cmd: &str) -> Vec<&'a record::Fields> {
        window.iter().filter(|r| r.word("cmd") == Ok(cmd)).collect()
    }

    /// A window's record count and the lines of the records a clause reads.
    fn print_rounds(what: &str, window: &[record::Fields], read: &[&record::Fields]) {
        println!(
            "{what}: {} round record(s) in the window, {} read: {}",
            window.len(),
            read.len(),
            read.iter()
                .map(|r| r.line().to_owned())
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }

    /// Four concurrent plain requests complete with their independently generated
    /// greedy ids. Every recorded round fits the body's row and sequence limits.
    fn slots_one_pass(dir: &Path) -> Result<bool, GateError> {
        let dir = dir.join("slots-plain");
        std::fs::create_dir_all(&dir)?;
        let ctx = SLOTS_CTX.to_string();
        let args = slots_args(&ctx, "4")?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&args, &dir, PLAIN_STATS)?;
        println!("plain slots server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        // The `parallel` line printed before the load names the round's
        // shape the open chose.
        let parallel_line = std::fs::read_to_string(&err_log)?
            .lines()
            .find(|l| l.starts_with("parallel "))
            .ok_or("the plain slots server printed no parallel line")?
            .to_owned();
        println!("plain slots: {parallel_line}");
        check(
            &mut ok,
            "plain_slots_parallel_line_names_one_pass",
            field(&parallel_line, "pass") == Some("one"),
        );
        let a_ids = rendered(&url, json!([{ "role": "user", "content": TURN_A }]))?;
        let c_ids = rendered(&url, json!([{ "role": "user", "content": TURN_C }]))?;
        let mut alone = Vec::new();
        for ids in [&a_ids, &c_ids, &a_ids, &c_ids] {
            alone.push(ids_of(&greedy(&url, ids, SLOTS_PREDICT, false)?["tokens"])?);
        }
        check(
            &mut ok,
            "plain_slots_alone_runs_are_whole",
            alone.iter().all(|a| a.len() == SLOTS_PREDICT),
        );
        // The alone runs print no record (a round of one row is a select
        // and a `next`), so the window opens empty; taken anyway, so the
        // together run's records are exactly the ones after this point.
        let before = round_count(&err_log)?;
        let together: Vec<Option<Vec<u32>>> = both_at_once(
            &url,
            [
                greedy_body(&a_ids),
                greedy_body(&c_ids),
                greedy_body(&a_ids),
                greedy_body(&c_ids),
            ],
            [
                "plain slots A0",
                "plain slots C1",
                "plain slots A2",
                "plain slots C3",
            ],
        )?
        .iter()
        .map(|v| v.as_ref().map(|v| ids_of(&v["tokens"])).transpose())
        .collect::<Result<_, _>>()?;
        let window = rounds_from(&err_log, before)?;
        let every = !window.is_empty()
            && window.iter().all(|r| {
                let rows = r.u64("rows");
                r.word("cmd") == Ok("step")
                    && r.u64("slots") == Ok(4)
                    && rows.as_ref().is_ok_and(|n| (2..=4).contains(n))
                    && r.u64("passes") == rows.map(|n| n.div_ceil(2))
            });
        println!(
            "plain slots alone {:?} ids, together {:?}",
            alone.iter().map(Vec::len).collect::<Vec<_>>(),
            together
                .iter()
                .map(|ids| ids.as_ref().map(Vec::len))
                .collect::<Vec<_>>(),
        );
        print_rounds("plain slots", &window, &window.iter().collect::<Vec<_>>());
        check(
            &mut ok,
            "plain_slots_together_ids_are_alone",
            together
                .iter()
                .zip(&alone)
                .all(|(got, want)| got.as_ref() == Some(want)),
        );
        // PIN(2026-10-23): the two-slot one-pass clause now covers four slots at the sequence bound.
        check(&mut ok, "plain_slots_rounds_respect_pass_capacity", every);
        check(
            &mut ok,
            "plain_slots_four_requests_overlap",
            window.iter().any(|r| r.u64("rows") == Ok(4)),
        );
        let long = repeated_ids(&url, PREFIX_TEXT, YIELD_IDS)?;
        long_prompt_yields(&url, &mut ok, (&a_ids, &long), YIELD_PARTS)?;
        println!("plain slots server stopped: {}", served.stop()?);
        // Two slots held to each slot alone: the plain slots server's levers (draft and residency
        // off), the seat's body one pass of two rows (`pass=one`), a slot's context half of CTX.
        ok &= crate::serve_gate::slots_together_as_alone(
            &crate::serve_gate::Slots {
                gate: "gate_glm5next_serve",
                command: Box::new(|| -> Result<(Command, Vec<String>), GateError> {
                    let args = ["--model", "glm", "--host", "127.0.0.1", "--place", "gate"]
                        .map(str::to_owned);
                    Ok((server_command(PLAIN_STATS)?, args.to_vec()))
                }),
                slot_ctx: (CTX / 2) as u64,
                erase: true,
                pass: Pass::One,
                twist: crate::serve_gate::Twist::default(),
                past_eos: false,
            },
            &dir,
        )?;
        Ok(ok)
    }

    /// The plain arm's last server ([`Arm::Unset`] runs it alone): the seat
    /// as a user starts it ([`UNSET_ARGS`], every lever unset) with both
    /// cards in view, so the unset rules choose at the load — the words
    /// [`unset_rule`]'s run with no `--place` prints, `bp` on this box's two
    /// cards. Holds: the `draft unset` word `mtp` and the load's `load
    /// draft=mtp` record, no `load draft=off`; the `residency unset` word
    /// [`RESIDENCY_WORD`], no `residency lever` record (nothing was set) and
    /// the load's `residency host` record of that word, pinned 0; the chat
    /// turn at temperature 0, as a default user sends it (thinking on), a 200
    /// with `usage.completion_tokens` above 0 and text in `content` or
    /// `reasoning_content`, whichever the seat fills (at [`N_PREDICT`] ids
    /// the reply can still be inside the think span, `content` empty), with
    /// the seat's `residency pass` records after it. The words are the gate's own, not the records' agreement: a
    /// `glm_unset` that picks another word loads that word and agrees with
    /// itself (FAIL-first). File-bound: the plan of this file on these cards
    /// is what leaves the word room.
    fn unset_load(dir: &Path) -> Result<bool, GateError> {
        if !tier::run_clause(
            "unset: the seat as a user starts it loads the unset rules' words and serves",
            Tag::FileBound,
        )? {
            return Ok(true);
        }
        let own = dir.join("unset");
        std::fs::create_dir_all(&own)?;
        let err_log = own.join("server.err");
        let mut served = Served::spawn(&UNSET_ARGS, &own, UNSET)?;
        println!("unset server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let load = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?;
        let place = load.one(&record::PLACE_UNSET)?;
        let draft = load.one(&record::DRAFT_UNSET_GLM)?;
        let residency = load.one(&record::RESIDENCY_UNSET_GLM)?;
        let lever = load.first(&record::RESIDENCY_LEVER)?;
        let host = match load.first(&record::RESIDENCY_HOST)? {
            Some(h) => Some((h.word("residency")?.to_owned(), h.u64("pinned")?)),
            None => None,
        };
        let drafts = load.first(&record::LOAD_DRAFT_GLM)?;
        let plain = load.first(&record::LOAD_DRAFT_OFF_GLM)?;
        println!(
            "unset records: place unset place={} why={}, draft unset {} ({}), residency unset {} \
             ({}), residency lever {:?}, residency host (word, pinned) {host:?}, load draft=mtp \
             {:?}, load draft=off {:?}",
            place.word("place")?,
            place.text("why")?,
            draft.word("draft")?,
            draft.text("why")?,
            residency.word("residency")?,
            residency.text("why")?,
            lever.as_ref().map(record::Fields::line),
            drafts.as_ref().map(record::Fields::line),
            plain.as_ref().map(record::Fields::line)
        );
        check(
            &mut ok,
            "unset_load_drafts_mtp",
            draft.word("draft")? == "mtp" && drafts.is_some() && plain.is_none(),
        );
        check(
            &mut ok,
            "unset_load_runs_mid_p0_s1",
            residency.word("residency")? == RESIDENCY_WORD
                && lever.is_none()
                && host == Some((RESIDENCY_WORD.to_owned(), 0)),
        );
        let before = lines_from(&err_log, 0)?.len();
        let (st, reply) = chat(&url)?;
        let message = &reply["choices"][0]["message"];
        let text: String = ["content", "reasoning_content"]
            .iter()
            .filter_map(|k| message[*k].as_str())
            .collect();
        let completion = reply["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        let served_passes = passes(&seat_log(&lines_from(&err_log, before)?))?;
        println!(
            "unset chat: HTTP {st}, {completion} completion tokens, {} chars of content and \
             reasoning_content, draft_n={}, passes (kind, kept, landed) {served_passes:?}",
            text.chars().count(),
            reply["timings"]["draft_n"]
        );
        check(
            &mut ok,
            "unset_chat_turn_served_under_the_residency",
            st == 200 && completion > 0 && !text.is_empty() && !served_passes.is_empty(),
        );
        println!("unset server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The card-byte invariant at the most context the seat serves
    /// ([`card_bytes_hold_at_max_ctx`]) on a server under `levers`: [`SERVER_ARGS`] less its
    /// `--ctx`, so the seat plans its one slot at the model's limit (`ORACLE_POSITIONS`, fitted
    /// down where the gate card is short). `label` is the arm's (`plain`, `drafted`): the
    /// drafted prompt and verify calls run past the session's own prompt and step calls, so
    /// each is held to its three readings on its own server. FAIL-first: a plan that leaves a
    /// prompt chunk's attention buffers (`place::prompt_attn_bytes`) out of its reserve
    /// (`.mutants/glm256fix-reserve-without-attn.patch`) reads `past` at `first-prompt` whenever
    /// the base run's slack there is under those bytes.
    fn card_bytes_at_max_ctx(dir: &Path, levers: Levers, label: &str) -> Result<bool, GateError> {
        let own = dir.join(format!("max-ctx-{label}"));
        card_bytes_hold_at_max_ctx(
            &format!("{MAX_CTX}_{label}"),
            &MaxCtx {
                dir: &own,
                kinds: record::BLOOMERY_SERVE_GLM,
                listening: &record::LISTENING_GLM,
            },
            || {
                let mut args = SERVER_ARGS.to_vec();
                let at = args
                    .iter()
                    .position(|a| *a == "--ctx")
                    .ok_or("SERVER_ARGS names no --ctx")?;
                args.remove(at);
                args.remove(at);
                Ok((
                    server_command(levers)?,
                    args.into_iter().map(str::to_owned).collect(),
                ))
            },
        )
    }

    /// The plain arm (the module header).
    fn plain(dir: &Path, levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let mut ok = unset_rule(dir, levers)?;
        ok &= ctx(dir, levers)?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&SERVER_ARGS, dir, PLAIN)?;
        println!("plain server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (st, body) = curl(&url("/health"), None, false)?;
        check(
            &mut ok,
            "plain_health_ok",
            st == 200 && body.contains("\"ok\""),
        );
        let load = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?;
        let off = load.one(&record::LOAD_DRAFT_OFF_GLM)?;
        let lever = load.one(&record::RESIDENCY_LEVER)?;
        let (word, why) = (lever.word("residency")?, lever.word("why")?);
        let host = load.first(&record::RESIDENCY_HOST)?;
        let pair = load.first(&record::CAPTURE_PAIR)?;
        println!(
            "plain records: load draft=off ({}), residency lever {word} why={why}, residency host \
             {:?}, pair capture {:?}",
            off.text("why")?,
            host.as_ref().map(record::Fields::line),
            pair.as_ref().map(record::Fields::line)
        );
        check(
            &mut ok,
            "plain_loads_no_draft_and_no_residency",
            off.text("why")? == "BLOOMERY_DRAFT=off"
                && word == "off"
                && why == "set"
                && host.is_none()
                && pair.is_none(),
        );
        ok &= props_draft(&url, None)?;
        let ids = chat_ids(&url)?;
        let (st, _) = chat(&url)?;
        check(&mut ok, "plain_chat_turn_served", st == 200);
        let c = greedy(&url, &ids, N_PREDICT, false)?;
        let got = ids_of(&c["tokens"])?;
        let stop = stop_of(&c)?.to_owned();
        println!("plain completion tokens {got:?} stop_type={stop}");
        let (st, body) = curl(&url("/residency/reset"), Some(&json!({})), false)?;
        println!("plain residency reset: HTTP {st} {body}");
        check(&mut ok, "plain_residency_reset_is_501", st == 501);
        ok &= cache(&url, &err_log, false)?;
        ok &= round_trip(&url, &err_log)?;
        ok &= prefix(&url, dir)?;
        println!("plain server stopped: {}", served.stop()?);
        let (reference, cli_log) = cli(dir, PLAIN, &ids, true)?;
        println!("generate_glm5next tokens {reference:?}");
        check(
            &mut ok,
            "plain_ids_are_generate_glm5next",
            agree(&got, &stop, &reference),
        );
        let (seat, cli_group) = (load_group(&load)?, load_group(&cli_log)?);
        println!("plain load groups: the seat's {seat:?}, generate_glm5next's {cli_group:?}");
        let want = Some(u64::try_from(PROMPT_GROUP)?);
        check(
            &mut ok,
            "plain_loads_run_the_reserved_group",
            seat == want && cli_group == want,
        );
        ok &= draft_only(dir, &ids, &reference)?;
        ok &= slots_one_pass(dir)?;
        ok &= unset_load(dir)?;
        ok &= card_bytes_at_max_ctx(dir, PLAIN, "plain")?;
        Ok(ok)
    }

    /// The width chooser's server (the module header): the drafted arm's
    /// own load with `BLOOMERY_MTP_WIDTH=cost`, one greedy request of the
    /// arm's ids then a one-id flush — the chooser's `mtp width` record
    /// prints at the slot's next prompt call — holding: the ids the fixed
    /// window's (the chooser changes which rows a pass runs, never a
    /// token), the draft counts carried, and the record the chooser's own
    /// (its windows the widths above 0 it names, E inside the pair's rows,
    /// the plain step's width among the passes: the warm-up rotation
    /// measured both widths of the one-id draft).
    fn width_cost(dir: &Path, ids: &[u32], fixed: &[u32]) -> Result<bool, GateError> {
        let own = dir.join("width-cost");
        std::fs::create_dir_all(&own)?;
        let err_log = own.join("server.err");
        let levers: Levers = &[
            (bloomery_levers::DRAFT, "mtp"),
            (bloomery_levers::RESIDENCY, RESIDENCY_WORD),
            (bloomery_levers::MTP_WIDTH, "cost"),
        ];
        let mut served = Served::spawn(&SERVER_ARGS, &own, levers)?;
        println!("width-cost server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let c = greedy(&url, ids, N_PREDICT, false)?;
        let got = ids_of(&c["tokens"])?;
        let stop = stop_of(&c)?.to_owned();
        let t = &c["timings"];
        println!(
            "width-cost tokens {got:?} stop_type={stop} draft_n={} draft_n_accepted={}",
            t["draft_n"], t["draft_n_accepted"]
        );
        check(
            &mut ok,
            "width_cost_ids_are_the_fixed_windows",
            !got.is_empty() && agree(&got, &stop, fixed),
        );
        check(
            &mut ok,
            "width_cost_draft_counts_carried",
            t["draft_n"].as_u64().is_some_and(|n| n > 0)
                && t["draft_n_accepted"].as_u64().is_some_and(|n| n > 0),
        );
        let _ = greedy(&url, ids, 1, false)?;
        let records = seat_log(&lines_from(&err_log, 0)?).all(&record::MTP_WIDTH)?;
        println!("width-cost mtp width records: {records:?}");
        let Some(rec) = records.first() else {
            check(&mut ok, "width_cost_record_is_the_choosers", false);
            check(&mut ok, "width_cost_stepped_plainly", false);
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
            windows > 0 && windows == widths[1] && (1.0..=2.0).contains(&e),
        );
        check(
            &mut ok,
            "width_cost_stepped_plainly",
            widths.first().is_some_and(|&n| n > 0),
        );
        println!("width-cost server stopped: {}", served.stop()?);
        Ok(ok)
    }

    /// The drafted arm (the module header).
    fn drafted(dir: &Path, levers: &bloomery_levers::Levers) -> Result<bool, GateError> {
        let bytes = nextn_plan_bytes(levers)?;
        let err_log = dir.join("server.err");
        let mut served = Served::spawn(&SERVER_ARGS, dir, DRAFTED)?;
        println!("drafted server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;
        let (st, body) = curl(&url("/health"), None, false)?;
        check(
            &mut ok,
            "drafted_health_ok",
            st == 200 && body.contains("\"ok\""),
        );
        let load = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?;
        let draft = load.first(&record::LOAD_DRAFT_GLM)?;
        let pair = load.first(&record::CAPTURE_PAIR)?;
        let lever = load.one(&record::RESIDENCY_LEVER)?;
        let host = load.one(&record::RESIDENCY_HOST)?;
        let (word, why, host_word) = (
            lever.word("residency")?,
            lever.word("why")?,
            host.word("residency")?,
        );
        println!(
            "drafted records: load draft {:?}, pair capture {:?}, residency lever {word} \
             why={why}, residency host {host_word}",
            draft.as_ref().map(record::Fields::line),
            pair.as_ref().map(record::Fields::line)
        );
        check(
            &mut ok,
            "drafted_loads_the_draft_and_the_word",
            draft.is_some()
                && pair.is_some()
                && word == RESIDENCY_WORD
                && why == "set"
                && host_word == RESIDENCY_WORD,
        );
        ok &= props_draft(&url, Some(bytes))?;
        let ids = chat_ids(&url)?;

        let before = lines_from(&err_log, 0)?.len();
        let c = greedy(&url, &ids, N_PREDICT, false)?;
        let first = ids_of(&c["tokens"])?;
        let stop = stop_of(&c)?.to_owned();
        let t = &c["timings"];
        println!(
            "drafted completion tokens {first:?} stop_type={stop} draft_n={} draft_n_accepted={}",
            t["draft_n"], t["draft_n_accepted"]
        );
        let served_passes = passes(&seat_log(&lines_from(&err_log, before)?))?;
        println!("drafted completion passes (kind, kept, landed) {served_passes:?}");
        check(
            &mut ok,
            "drafted_completion_carries_the_draft_counts",
            t["draft_n"].as_u64().is_some_and(|n| n > 0)
                && t["draft_n_accepted"].as_u64().is_some_and(|n| n > 0),
        );
        let kind = |k: &str| served_passes.iter().any(|p| p.0 == k);
        check(
            &mut ok,
            "drafted_completion_ends_prompt_step_and_pair_passes",
            kind("prompt") && kind("step") && kind("pair"),
        );

        let (st, body) = curl(&url("/residency/reset"), Some(&json!({})), false)?;
        let reset: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        let names = ["cancelled", "copies", "diff"];
        let counts = match server_log(&err_log, record::BLOOMERY_SERVE_GLM)?
            .first(&record::RESIDENCY_RESET)?
        {
            Some(r) => Some(
                names
                    .iter()
                    .map(|k| r.u64(k))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            None => None,
        };
        println!("drafted residency reset: HTTP {st} {reset}; record {names:?} {counts:?}");
        check(
            &mut ok,
            "drafted_reset_is_a_200_with_its_record",
            st == 200
                && reset["diff"] == json!(0)
                && counts.is_some_and(|c| {
                    names
                        .iter()
                        .zip(&c)
                        .all(|(k, v)| reset[*k].as_u64() == Some(*v))
                }),
        );
        let again = ids_of(&greedy(&url, &ids, N_PREDICT, false)?["tokens"])?;
        println!("drafted completion after the reset tokens {again:?}");
        check(
            &mut ok,
            "drafted_ids_after_the_reset_are_the_first_requests",
            !first.is_empty() && again == first,
        );

        let (st, reply) = chat(&url)?;
        check(
            &mut ok,
            "drafted_chat_turn_drafts",
            st == 200 && reply["timings"]["draft_n"].as_u64().is_some_and(|n| n > 0),
        );
        let mut extended = ids.clone();
        extended.extend_from_slice(&first);
        let joins_from = lines_from(&err_log, 0)?.len();
        let x = greedy(&url, &extended, 8, true)?;
        let joins: Vec<String> = seat_log(&lines_from(&err_log, joins_from)?)
            .all(&record::MTP_PROMPT)?
            .iter()
            .map(|f| f.line().to_owned())
            .collect();
        println!(
            "drafted continuation (not held): cache_n={} draft_n={} tokens {:?} joins {joins:?}",
            x["timings"]["cache_n"],
            x["timings"]["draft_n"],
            ids_of(&x["tokens"])?
        );
        ok &= resume_under_residency(&url, &err_log)?;

        println!("drafted server stopped: {}", served.stop()?);
        ok &= width_cost(dir, &ids, &first)?;
        ok &= split_refused(dir)?;
        ok &= slots_flow_together(dir)?;
        ok &= card_bytes_at_max_ctx(dir, DRAFTED, "drafted")?;

        let (reference, cli_log) = cli(dir, DRAFTED, &ids, true)?;
        let cli_passes = passes(&cli_log)?;
        println!("generate_glm5next tokens {reference:?}");
        println!("generate_glm5next passes (kind, kept, landed) {cli_passes:?}");
        let landing = before_landing(&served_passes, 0).min(before_landing(&cli_passes, 0));
        let same_passes = served_passes == cli_passes;
        println!(
            "drafted ids: the whole run agrees {}; the first landing sits through pass {} of \
             {}, the passes the same lists {same_passes}",
            agree(&first, &stop, &reference),
            landing,
            first.len()
        );
        check(
            &mut ok,
            "drafted_ids_are_generate_glm5next",
            agree(&first, &stop, &reference),
        );
        Ok(ok)
    }

    /// [`MEDIA_PNG`] as a `data:` URL, held to its digest: a file that is not the one the clauses
    /// were written against is refused by name.
    fn png_url() -> Result<String, GateError> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(IMAGE_DIR)
            .join(MEDIA_PNG);
        let got = gguf::digest::sha256_file(&path)?;
        if got != MEDIA_PNG_SHA256 {
            return Err(format!(
                "{} is {got}, not the image the media arm was written against ({MEDIA_PNG_SHA256})",
                path.display()
            )
            .into());
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(format!("data:image/png;base64,{}", base64(&bytes)))
    }

    /// The `skipped` texts of the `mtp prompt` records past line `after` of the server's stderr
    /// that say the draft skips (their `skipped` not `none`).
    fn skips_past(err_log: &Path, after: usize) -> Result<Vec<String>, GateError> {
        let log = seat_log(&lines_from(err_log, 0)?);
        let mut whys = Vec::new();
        for f in log.all(&record::MTP_PROMPT)? {
            let why = f.text("skipped")?;
            if f.at() > after && why != "none" {
                whys.push(why.to_owned());
            }
        }
        Ok(whys)
    }

    /// The slots the `slot call` records past line `after` name, once each, ascending.
    fn called_slots(err_log: &Path, after: usize) -> Result<Vec<u64>, GateError> {
        let mut slots = records_past(err_log, after)?
            .iter()
            .filter(|r| std::ptr::eq(r.kind(), &record::SLOT_CALL))
            .map(|r| r.u64("slot"))
            .collect::<Result<Vec<_>, _>>()?;
        slots.sort_unstable();
        slots.dedup();
        Ok(slots)
    }

    /// One chat request: its status and answer. A request the server did not answer (it died under
    /// it) is status 0 with the error printed, so the clause that sent it ends FAIL by name.
    fn media_post(url: &dyn Fn(&str) -> String, what: &str, body: &Value) -> (u16, Value) {
        match curl(&url("/v1/chat/completions"), Some(body), false) {
            Ok((st, text)) => {
                let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                if st != 200 {
                    println!("{what}: HTTP {st}: {text}");
                }
                (st, v)
            }
            Err(e) => {
                println!("{what}: no answer: {e}");
                (0, Value::Null)
            }
        }
    }

    /// The media arm (the module header): one server of two slots with the projector, an image chat
    /// and then a text chat.
    fn media(dir: &Path, mmproj: &Path) -> Result<bool, GateError> {
        let image = png_url()?;
        let mmproj = mmproj
            .to_str()
            .ok_or_else(|| format!("--mmproj {}: not UTF-8", mmproj.display()))?;
        let own = dir.join("media");
        std::fs::create_dir_all(&own)?;
        // SERVER_ARGS ends in the one-slot `--parallel 1`; this server takes two slots of the same
        // total context, one for each request.
        let mut args: Vec<&str> = SERVER_ARGS.to_vec();
        let parallel = args.len() - 1;
        args[parallel] = "2";
        args.extend(["--mmproj", mmproj]);
        let err_log = own.join("server.err");
        let mut served = Served::spawn(&args, &own, DRAFT_ONLY_STATS)?;
        println!("media server pid {}", served.child.id());
        let addr = served.address(&err_log, POLLS, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = true;

        // (m1) the tower's seat, from the records after the load.
        let log = server_log(&err_log, record::BLOOMERY_SERVE_GLM)?;
        let plan = log
            .first(&record::PLAN)?
            .ok_or("the media server printed no `plan` record")?;
        let stage = plan
            .csv("devices")?
            .first()
            .and_then(|d| d.split(':').nth(1))
            .map(str::to_owned)
            .ok_or_else(|| format!("the `plan` record names no stage card: {}", plan.line()))?;
        let seen = match log.first(&record::VISION)? {
            Some(f) => Some((f.word("card")?.to_owned(), f.word("seat")?.to_owned())),
            None => None,
        };
        println!("media vision record (card, seat) {seen:?}; the plan's stage card {stage}");
        check(
            &mut ok,
            "media_tower_sits_off_the_plan",
            seen.as_ref().is_some_and(|(card, seat)| {
                seat == "off-plan" && !card.to_lowercase().contains(&stage.to_lowercase())
            }),
        );

        // (m2) the image chat on one slot.
        let after_load = lines_from(&err_log, 0)?.len();
        let body = json!({
            "messages": [{ "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": image } },
                { "type": "text", "text": MEDIA_ASK },
            ] }],
            "temperature": 0, "max_tokens": N_PREDICT, "cache_prompt": false,
        });
        let (st, reply) = media_post(&url, "media chat", &body);
        let message = &reply["choices"][0]["message"];
        let text: String = ["content", "reasoning_content"]
            .iter()
            .filter_map(|k| message[*k].as_str())
            .collect();
        let completion = reply["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        let skipped = skips_past(&err_log, after_load)?;
        let image_slots = called_slots(&err_log, after_load)?;
        let image_drafted = draft_counts(&reply)?.0;
        println!(
            "media chat: HTTP {st}, {completion} completion tokens, {} chars of content and \
             reasoning_content, prompt tokens {}, draft_n={image_drafted} \
             draft_n_accepted={} (accepted / proposed {}/{image_drafted}); `mtp prompt` records \
             naming a skipped why: {skipped:?}; slots called {image_slots:?}",
            text.chars().count(),
            reply["usage"]["prompt_tokens"],
            reply["timings"]["draft_n_accepted"],
            reply["timings"]["draft_n_accepted"].as_u64().unwrap_or(0),
        );
        check(
            &mut ok,
            "media_chat_is_served_and_drafts",
            st == 200
                && completion > 0
                && !text.is_empty()
                && image_drafted > 0
                && skipped.is_empty(),
        );

        // (m3) the text chat on the other slot, while the image slot is off.
        let text_ids = rendered(&url, json!([{ "role": "user", "content": MEDIA_TEXT }]))?;
        let after_media = lines_from(&err_log, 0)?.len();
        let body = json!({
            "messages": [{ "role": "user", "content": MEDIA_TEXT }],
            "temperature": 0, "max_tokens": N_PREDICT, "cache_prompt": false,
        });
        let (st, reply) = media_post(&url, "text chat", &body);
        let drafted = draft_counts(&reply)?.0;
        let text_slots = called_slots(&err_log, after_media)?;
        println!(
            "text chat: a prompt of {} ids, HTTP {st}, draft_n={drafted} draft_n_accepted={} \
             (accepted / proposed {}/{drafted}); slots called {text_slots:?}",
            text_ids.len(),
            reply["timings"]["draft_n_accepted"],
            reply["timings"]["draft_n_accepted"].as_u64().unwrap_or(0),
        );
        // The scheduler seats a request that clears no slot's prefix floor on a slot that holds no
        // ids, so the text chat takes the slot the image chat left empty.
        let other_slot = !image_slots.is_empty()
            && !text_slots.is_empty()
            && text_slots.iter().all(|s| !image_slots.contains(s));
        check(
            &mut ok,
            "media_text_slot_keeps_drafting",
            st == 200 && drafted > 0 && other_slot,
        );

        // (m4) no `mtp prompt` record of the scenario names a skipped why.
        let skipped = skips_past(&err_log, 0)?;
        println!("media scenario: `mtp prompt` records naming a skipped why: {skipped:?}");
        check(&mut ok, "media_scenario_skips_no_draft", skipped.is_empty());
        println!("media server stopped: {}", served.stop()?);
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(ACTS_ON)?;
        for (name, set) in [
            (bloomery_levers::DRAFT, levers.draft()),
            (bloomery_levers::RESIDENCY, levers.residency()),
            (bloomery_levers::MTP_WIDTH, levers.mtp_width()),
        ] {
            if let Some(word) = set {
                return Err(format!(
                    "{name}={word}: the gate sets it on every process it starts (the plain arm \
                     off, the drafted arm mtp, {RESIDENCY_WORD} and the fixed width), and the \
                     unset server leaves it to the seat's rule"
                )
                .into());
            }
        }
        let a = parse_args()?;
        std::fs::create_dir_all(&a.dir)?;
        let ok = match a.arm {
            Arm::Plain => plain(&a.dir, &levers)?,
            Arm::PlainSlots => slots_one_pass(&a.dir)?,
            Arm::Drafted => drafted(&a.dir, &levers)?,
            Arm::Slots => slots_flow_together(&a.dir)?,
            Arm::Unset => unset_load(&a.dir)?,
            Arm::Prefix => prefix_alone(&a.dir)?,
            Arm::Media => media(
                &a.dir,
                a.mmproj
                    .as_deref()
                    .ok_or("--arm media needs --mmproj FILE")?,
            )?,
        };
        if ok {
            println!("{}: PASS", a.arm.recipe());
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
