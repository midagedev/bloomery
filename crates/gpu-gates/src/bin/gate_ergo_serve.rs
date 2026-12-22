//! `gate_ergo_serve` — the ergo seat of `bloomery-serve` on the fixture's GGUF twin (the cut of
//! Amazon Ergo the refset family `lcpp-ergo` was dumped from: `tools/ref/ref-paths.sh`'s
//! `gguf_model` under the fixture tier; four layers, a 512-key window on its windowed layers).
//!
//!     gate_ergo_serve --gguf PATH --dir <dir>
//!
//! The seat serves its resident sequences in turns on one card (`--parallel N`), feeds a
//! prompt through the body's batched pass under `BLOOMERY_PREFILL` as `generate_ergo` reads it, and
//! keeps a prefix a request shares with the slot down to the window rings' reach below the greatest
//! written end. Every server is `bloomery-serve --model ergo -m <file> …` beside this binary. Logs
//! per server in `<dir>/<name>/` (`server.err`, the responses).
//!
//! Without a load (each a `--plan` start, headers only):
//!
//! - `plan_only_names_its_default`: `--plan` with no `--place`, `--ctx` or `--parallel` exits 0 and
//!   prints `place unset` (the word `a`), the `ctx` line, the plan record, the `prompt_pass`
//!   record and the `parallel` line, in that order, and no `load` or `listening` record. The
//!   `parallel` line is the default's one slot: `parallel rule=slots slots=1 slot_ctx=<ctx_max>
//!   total=<ctx_max> from=default pass=one`. The `prompt_pass` record names the rows the load's
//!   units hold (`bloomery_gpu_ergo::unit_rows`: [`PASS_ROWS`], or the less a window layer's ring
//!   keeps) and a reserve above 0. The one `ctx` line holds its word
//!   (`ctx_ladder::default_line_held`) and names the plan's `ctx_max`; the plan at it stands
//!   (`--ctx <ctx_max> --plan` exits 0 with the same `ctx_max`); and the step above it, when there
//!   is one, does not. On the fixture the ring keeps a 512-row chunk, so the record's rows are
//!   [`PASS_ROWS`]: a seat spelling [`PASS_ROWS`] whatever its rings keep is not told apart on
//!   this file (that mutant ran green, 2026-12-06), and a seat that reserves nothing was not run.
//! - `steps_feed_plans_no_pass`: under `BLOOMERY_PREFILL=steps` `--plan` prints the line `prompt
//!   steps: BLOOMERY_PREFILL=steps` after the plan, no `prompt_pass` record, and a `ctx_max` at
//!   least the pass's (no reserve to hold). The lever left out of the seat's `ACTS_ON` changes
//!   nothing here (the seat reads the word itself; that mutant ran green, 2026-12-06).
//! - `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the shared slot clauses
//!   (`shared/serve_gate.rs`'s `second_slot_is_served`; the last two load the file at two slots of
//!   4,096 positions): two sequences switched in turns answer as each does alone. FAIL-first: a swap that
//!   leaves the K/V stores where they stand is red.
//!
//! One server as a user starts it, `--port 0` and no other flag:
//!
//! - `load_and_listen`: it listens; the `load` record comes before the `listening` record; the load
//!   names the file's arch word (`ergo`), one slot, the file's layer count, a captured step graph,
//!   the file's routed experts whole between the host and the card, and `pass_rows`, the rows the
//!   plan's `prompt_pass` record named; its `ctx` and the `listening` record's are the `ctx`
//!   line's; the `listening` record says `prompt=pass`.
//! - `engine_thread_is_pinned`: the `load` record says `pin_main=on pinned=true` (the lever unset:
//!   `serve_seats/pin.rs`'s default). FAIL-first: the seat's pin call dropped prints
//!   `pinned=false` (red here) and reddens the seats' census test by name.
//! - `tokenize_is_the_files`: `/tokenize` of an English and a Korean sentence answers the ids the
//!   file's own vocabulary gives.
//! - `chat_renders_through_the_template`: `/apply-template` of one user turn, of a system and a
//!   user turn and of a two-turn history is the file's template's render, spelled out here from
//!   the template (the fixture's `tokenizer.chat_template`, 2026-12-06): a turn `Label<ctrl0>`,
//!   its content and `<ctrl100>`, joined by newlines; the default system prompt where no system
//!   message is sent; an assistant turn `<ctrl1>`, its reasoning, `<ctrl2>`, its content; the
//!   generation prompt `\nAssistant<ctrl0><ctrl1>`.
//! - `chat_is_200`: `/v1/chat/completions` of a turn at temperature 0 is a 200 whose `usage`
//!   counts the template's ids and the completion's tokens, and whose message text is inside the
//!   text of the ids the same turn gives through `/completion`.
//! - `chat_ids_are_the_completions`: the chat's ids (its `logprobs`) are the completion's.
//! - `chat_reasoning_is_split`: the chat's message carries its reasoning in `reasoning_content`
//!   and its answer in `content` (the seat's think tags, the template's `<ctrl1>` and `<ctrl2>`):
//!   each part is the text of the reply's ids on its side of the span's close (`<ctrl2>`), with
//!   no `<ctrl` marker in it. FAIL-first: a seat that names no think tags reads the whole reply
//!   as the answer (no `reasoning_content`), and the clause is red.
//! - `chat_thinking_off_answers_in_the_content`: a chat whose `chat_template_kwargs` turn thinking
//!   off (`enable_thinking` false: the template closes the span its generation prompt opens)
//!   answers in `content` and not in `reasoning_content`: the prompt ends with the close tag.
//! - `tool_call_parses_into_tool_calls`: a chat request that lists a function (its `city` an enum)
//!   and forces it by name, thinking off (the span closed in the prompt, so the program starts at
//!   once), answers one `tool_calls` entry of that function with its arguments a JSON object
//!   inside the declared schema and `finish_reason` `tool_calls`: a 200, where the server refused
//!   every request that carried tools (501) before it parsed the template's markup
//!   (`serve::ergocall`: `<ctrl3>{"name":…,"arguments":{…}}<ctrl4>`). The fixture's weights never
//!   write a call of their own, so the call is the server's forced program over the model's
//!   logits, parsed by the markup's scan, with the real vocabulary's `<ctrl3>` and `<ctrl4>`.
//! - `tool_choice_auto_is_served`: the same tools under `tool_choice` `"auto"` answer a 200 (the
//!   watch for `<ctrl3>` armed, the reply free until the model opens a call): not the 501.
//! - `tool_choice_none_reads_no_call`: the same request with `tool_choice` `"none"` answers no
//!   `tool_calls` and a `finish_reason` other than `tool_calls`. On the fixture's weights the
//!   reply holds no call either way, so this half carries the served route's outcome only; the
//!   scan's refusal to read a call at `none` is held by the host test
//!   `hw_ergo_tool_choice_none_reads_no_call` (`gate-serve`).
//! - `messages_is_200`: `/v1/messages` of the turn is a 200 whose `usage.input_tokens` and
//!   `cache_read_input_tokens` sum to the
//!   template's id count and whose text is inside the completion's.
//! - `extension_keeps_the_held_sequence`: the prose prompt resent with its answer appended keeps
//!   the held positions: `cache_n` is the prompt's ids and the answer's less its last.
//! - `cut_within_the_reach_keeps_the_prefix`: the slot holds the prose prompt and its answer, and
//!   the prompt's first half with its second half changed is sent with the cache: it keeps exactly
//!   the first half (`cache_n`), answers what the same request answers from an empty cache, and
//!   the log holds no `cache reuse` record of it (a record is of a request that kept less).
//! - `cut_past_the_reach_is_a_fresh_run`: a prompt of about 730 ids answered, the same prompt's
//!   first 100 ids with the rest changed is sent with the cache: it keeps nothing (`cache_n` 0),
//!   answers the fresh run's ids, and the log's record of it says `kept` 0 for the window rings'
//!   reach. Its premise first, from that record: the cut asked lies below the reach
//!   (`runtime::stores::cut_depth_keeps` refuses it). FAIL-first (2026-12-06): a `keep` that
//!   grants the shared prefix reaches the body's refused rollback, and the request fails with
//!   HTTP 500 naming it; a body that grants the deeper rollback (its depth halved) is red here and
//!   at `rollback_is_refused_past_the_reach`.
//!
//! The server stopped, `generate_ergo` beside this binary on the card, at the server's context:
//!
//! - `completion_is_generate_ergo`: the prose prompt and the chat turn, the ids the server
//!   answered, each fed to `generate_ergo --ids` at temperature 0 (`-n` [`N`]) answer the server's
//!   ids, on the plan the server loaded (its host expert count).
//!
//! The body on the card, opened as the seat opens it and fed as the seat feeds it:
//!
//! - `completion_ids`: the prose prompt and the chat turn answer the body's ids; the pass the
//!   load made holds the rows the load record named.
//! - `extension_is_the_held_run`: the resent answer is the body's run of the held split.
//! - `cut_is_the_held_run`: the kept answer is the body's: the prose prompt and its answer held,
//!   the positions from the first half taken back, the rest fed; and that run is the fresh one's.
//! - `rollback_is_refused_past_the_reach`: the body asked to take back one position does, and one
//!   asked for more than the ring's reach returns an error naming the body and the ring keys and
//!   stands where it did.
//!
//! Two more servers, each after the one before stopped:
//!
//! - `engine_thread_floats_under_pin_main_off`: one under `BLOOMERY_PIN_MAIN=0` loads and listens,
//!   and its `load` record says `pin_main=off pinned=false`.
//! - `steps_feed_serves_the_same_ids`: one under `BLOOMERY_PREFILL=steps` says `prompt=steps`,
//!   loads no pass (no `pass_rows`) and answers the pass server's ids to the prose prompt and the
//!   chat turn.

#[cfg(feature = "ergo")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ergo_serve", gate::run())
}

#[cfg(not(feature = "ergo"))]
fn main() {
    eprintln!("gate_ergo_serve needs --features ergo");
    std::process::exit(2);
}

#[cfg(feature = "ergo")]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(feature = "ergo")]
mod gate {
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_ergo::pass::Pass;
    use bloomery_gpu_ergo::{
        ErgoBody, ErgoModel, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prompt, unit_rows,
    };
    use bloomery_gpu_gates::ctx_ladder::{ctx_line, default_line_held, field, step_above};
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        Answer, SeatGate, Served, agree, answered, chat_is_those_ids, check, curl, greedy, json_of,
        parse_ids, rendered, server_log, tokenized,
    };
    use bloomery_gpu_gates::{GateError, beside, checks_failed, generate, gpu_census};
    use bloomery_levers::Levers;
    use bloomery_record::Fields;
    use gguf::Split;
    use model::arch::ergo::place;
    use model::arch::models::{Ffn, Mixer};
    use model::placement::PlanLevers;
    use runtime::stores;
    use serde_json::{Value, json};
    use tokenizer::Tokenizer;

    use crate::serve_gate;

    const USAGE: &str = "usage: gate_ergo_serve --gguf PATH --dir <dir>";

    /// The tokens a completion asks for.
    const N: usize = 16;

    /// Polls of a second that bound the wait for a server to listen.
    const LISTEN_POLLS: usize = 900;

    /// The default is one slot.
    const DEFAULT_SLOTS: u64 = 1;

    /// The prompt the completion and prefix clauses run.
    const PROSE: &str = "The lighthouse keeper counted the steps as he climbed: one hundred and \
                         twelve, the same as every night, until the hundred and thirteenth";

    /// How many times the long prompt repeats the prose: about 730 ids (the prose is 26 on the
    /// fixture's vocabulary), so that a cut at its hundredth id lies past the reach of a 512-key
    /// window's ring (1,024 rows: the window plus a prompt batch less one, 513 positions).
    const LONG_REPEATS: usize = 28;

    /// The ids of the long prompt the past-the-reach resend keeps whole.
    const HEAD: usize = 100;

    /// The chat turn the file answers.
    const TURN: &str = "Name three primary colours.";

    /// The turn that asks for a call.
    const TOOL_ASK: &str = "What is the weather in Seoul?";

    /// A Korean sentence the tokenizer clause runs.
    const KOREAN: &str = "오늘 서울의 날씨는 맑고 선선합니다. 한강을 따라 걷기 좋은 날입니다.";

    /// The context of one slot in the shared slot clauses: past every prompt and answer they send.
    const SLOT_CTX: u64 = 4096;

    /// The line the run prints under `BLOOMERY_PREFILL=steps`.
    const STEPS_LINE: &str = "prompt steps: BLOOMERY_PREFILL=steps";

    /// Why the seat keeps no prefix below the rings' reach (`serve_seats/ergo.rs`).
    const NO_STEP_BACK: &str =
        "the window rings take back at most their reach below the written end; reset and refeed";

    /// The file's default system prompt, the template's own (the fixture's template, 2026-12-06).
    const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent \
        that is good at everything. Do not present yourself as a real human being; act as a helpful \
        assistant.";

    /// This gate's seat: the one server's model word and the kinds it prints.
    const SEAT: SeatGate = SeatGate {
        model: "ergo",
        kinds: record::BLOOMERY_SERVE_HYBRID,
    };

    /// The model's body name in a load record (`ErgoBody`'s).
    const ARCH: &str = "ergo";

    /// The levers the ergo seat acts on (`serve_seats/ergo.rs` `ACTS_ON`). The session's plan
    /// reads the same list.
    const SEAT_ACTS: &[&str] = &[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::PREFILL,
        bloomery_levers::HOST_POPULATE,
        bloomery_levers::HOST_LOCK,
        bloomery_levers::CARD_DONTNEED,
        bloomery_levers::R8,
        bloomery_levers::PIN_MAIN,
        bloomery_levers::HOST_LANES,
        bloomery_levers::SCREEN,
        bloomery_levers::SCHEMAJUMP,
    ];

    /// What the file states that the clauses read.
    struct Facts {
        /// `ergo.context_length`.
        trained: u64,
        /// `ergo.block_count`.
        layers: u64,
        /// The routed experts of its routed layers, summed.
        experts: u64,
        /// The widest window of its layers (`ergo.attention.sliding_window`), 0 where no layer is
        /// windowed.
        window: u64,
        /// The vocabulary's id of `<ctrl2>`, the close of the reasoning span the template opens
        /// with `<ctrl1>`.
        close: u32,
    }

    /// `tag`'s id, when `tag` encodes to that one special id: the rule `SpecialTags::of`
    /// (`crates/serve/src/reasoning.rs`) reads a tag by. A tag that does not (several ids, or one
    /// ordinary id) is read by its text, and the guard that keeps the characters of `<ctrl3>`
    /// written in ordinary tokens from standing for a call goes off with no sign.
    fn one_special(tok: &Tokenizer, tag: &str) -> Result<u32, String> {
        use tokenizer::attr::{CONTROL, USER_DEFINED};
        let ids = tok.encode(tag, false, true);
        match ids[..] {
            [id] if tok
                .attr(id)
                .is_some_and(|a| a & (CONTROL | USER_DEFINED) != 0) =>
            {
                Ok(id)
            }
            _ => Err(format!(
                "the vocabulary encodes {tag} to {ids:?}, not to one special id: the server \
                 would read it by its text, and {tag} spelled in ordinary tokens would count as \
                 the tag"
            )),
        }
    }

    impl Facts {
        fn of(file: &Path) -> Result<Self, GateError> {
            let in_file = |e: String| format!("{}: {e}", file.display());
            let split = Split::open(file).map_err(|e| in_file(format!("open: {e}")))?;
            let trained = generate::trained_ctx(&split)
                .ok_or_else(|| in_file("no context_length".to_owned()))?;
            let inputs = place::plan_inputs(&split).map_err(|e| in_file(e.to_string()))?;
            let (mut experts, mut window) = (0u64, 0u32);
            for s in &inputs.spec.layers {
                if let Ffn::Moe(moe) = &s.ffn {
                    experts += u64::from(moe.experts);
                }
                if let Mixer::Gqa(g) = &s.mixer {
                    window = window.max(g.window.unwrap_or(0));
                }
            }
            let shard = split
                .shard_path(0)
                .ok_or_else(|| in_file("names no first shard".to_owned()))?
                .to_path_buf();
            let tok =
                Tokenizer::from_gguf(&shard).map_err(|e| in_file(format!("the tokenizer: {e}")))?;
            let close = tok
                .special_tokens()
                .iter()
                .copied()
                .find(|&id| tok.text(id) == Some("<ctrl2>"))
                .ok_or_else(|| in_file("the vocabulary holds no <ctrl2>".to_owned()))?;
            // The reasoning opener and the call tags the parsers read only where their special ids wrote them.
            for tag in ["<ctrl1>", "<ctrl3>", "<ctrl4>"] {
                one_special(&tok, tag).map_err(in_file)?;
            }
            Ok(Self {
                trained: u64::try_from(trained)?,
                layers: u64::try_from(inputs.model.layers)?,
                experts,
                window: u64::from(window),
                close,
            })
        }

        /// The positions a window ring of the file's window at `ctx` positions takes back below its
        /// written end (`runtime::stores::ring_cut_reach`), where its layers hold rings; `None`
        /// where the context is short enough that the ring holds every position.
        fn reach(&self, ctx: u64) -> Option<u64> {
            let rows = stores::ring_rows(self.window, ctx);
            (self.window > 0 && rows < ctx).then(|| stores::ring_cut_reach(rows, self.window))
        }

        /// Whether a cut of `depth` positions keeps the keys the prompt reads, by the stores'
        /// common rule.
        fn cut_keeps(&self, depth: u64, ctx: u64) -> bool {
            stores::cut_depth_keeps(depth, stores::ring_rows(self.window, ctx), ctx, self.window)
        }
    }

    /// The `--gguf PATH --dir <dir>` every run of this gate takes.
    fn args() -> Result<(PathBuf, PathBuf), GateError> {
        let mut it = std::env::args().skip(1);
        let (mut file, mut dir) = (None, None);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--gguf" => file = Some(PathBuf::from(v)),
                "--dir" => dir = Some(PathBuf::from(v)),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        match (file, dir) {
            (Some(f), Some(d)) => Ok((f, d)),
            _ => Err(USAGE.into()),
        }
    }

    /// One clause whose requests may fail: the failure is the clause's FAIL, printed; the gate
    /// goes on.
    fn runs(ok: &mut bool, name: &str, run: Result<bool, GateError>) {
        let pass = run.unwrap_or_else(|e| {
            println!("{name}: {e}");
            false
        });
        check(ok, name, pass);
    }

    /// The long prompt of the past-the-reach clause: the prose, repeated.
    fn long_text() -> String {
        PROSE.repeat(LONG_REPEATS)
    }

    /// `ids` with every id from `head` on the next id.
    fn edited(ids: &[u32], head: usize) -> Vec<u32> {
        let mut out = ids[..head].to_vec();
        out.extend(ids[head..].iter().map(|&id| id + 1));
        out
    }

    // ------------------------------------------------------------ without a load

    /// `plan_only_names_its_default` (the module header): the context the default named, and the
    /// rows its `prompt_pass` record says the load's units hold (0 where it printed none).
    fn plan_only_names_its_default(
        dir: &Path,
        file: &Path,
        facts: &Facts,
    ) -> Result<(Option<u64>, u64, bool), GateError> {
        let mut ok = true;
        let (status, log, text) = SEAT.plan(dir, "plan", file, &[])?;
        let place = log.first(&record::PLACE_UNSET)?;
        let planned = log.first(&record::PLAN)?;
        let pass = log.first(&record::PROMPT_PASS)?;
        let parallel_line = text.lines().find(|l| l.starts_with("parallel "));
        let parallel_at = text
            .lines()
            .position(|l| l.starts_with("parallel "))
            .map(|i| i + 1);
        let in_order = matches!(
            (&place, &planned, &pass, parallel_at),
            (Some(a), Some(b), Some(c), Some(d)) if a.at() < b.at() && b.at() < c.at() && c.at() < d
        );
        let word_a = place.as_ref().is_some_and(|p| p.word("place") == Ok("a"));
        let no_load = log.first(&record::LOAD_HYBRID)?.is_none()
            && log.first(&record::LISTENING_HYBRID)?.is_none();
        let exits = status.success();
        println!(
            "plan only: exit 0 {exits}; place unset, plan, prompt_pass, parallel in order \
             {in_order}; place word a {word_a}; no load or listening record {no_load}"
        );
        let ctx_max = match &planned {
            Some(p) => Some(p.u64("ctx_max")?),
            None => None,
        };
        let mut default_ok = false;
        let mut rows = 0;
        if let (Some(c), Some(pass)) = (ctx_max, &pass) {
            let want = format!(
                "parallel rule=slots slots={DEFAULT_SLOTS} slot_ctx={c} total={c} from=default \
                 pass=one"
            );
            let line_ok = parallel_line == Some(want.as_str());
            println!("plan only: the parallel line {parallel_line:?} is {want:?} {line_ok}");
            let line = ctx_line(&text);
            let held = line.is_some_and(|l| {
                default_line_held(l, DEFAULT_SLOTS, (facts.trained, "trained")) == Some(true)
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
            let above_short = match step_above(facts.trained, c) {
                None => {
                    println!("plan only: the default {c} is the target, none above it");
                    true
                }
                Some(above) => {
                    let above_arg = above.to_string();
                    let (st, _, _) =
                        SEAT.plan(dir, "plan-past-default", file, &["--ctx", &above_arg])?;
                    println!(
                        "plan only: --ctx {above}, the step above, is refused {}",
                        !st.success()
                    );
                    !st.success()
                }
            };
            // The pass the load will make: units of the rows its rule reads off the description at
            // this context, and the reserve the plan priced for them.
            let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
            let inputs =
                place::plan_inputs(&split).map_err(|e| format!("{}: {e}", file.display()))?;
            let (named, mla, reserve) = (
                pass.u64("rows")?,
                pass.u64("mla_rows")?,
                pass.u64("reserve")?,
            );
            rows = named;
            let expected = unit_rows(&inputs, usize::try_from(c)?) as u64;
            let priced = named > 0
                && named <= PASS_ROWS as u64
                && named == expected
                && mla == named
                && reserve > 0;
            println!(
                "plan only: the prompt_pass record names rows={named} (the pass's rule at this \
                 context: {expected}) mla_rows={mla} reserve={reserve} B: the pass is priced {priced}"
            );
            default_ok = line_ok && held && stands && above_short && priced;
        }
        check(
            &mut ok,
            "plan_only_names_its_default",
            exits && in_order && word_a && no_load && default_ok,
        );
        Ok((ctx_line(&text).and_then(|l| field(l, "ctx")), rows, ok))
    }

    /// `steps_feed_plans_no_pass` (the module header); `batch_ctx` the default the pass's plan
    /// named.
    fn steps_feed_plans_no_pass(
        dir: &Path,
        file: &Path,
        batch_ctx: Option<u64>,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let (status, log, text) = SEAT.plan_under(
            (dir, "plan-steps"),
            file,
            &[],
            &[(bloomery_levers::PREFILL, Some("steps"))],
        )?;
        let planned = log.first(&record::PLAN)?;
        let no_pass = log.first(&record::PROMPT_PASS)?.is_none();
        let line = text.lines().any(|l| l == STEPS_LINE);
        let ctx = match &planned {
            Some(p) => Some(p.u64("ctx_max")?),
            None => None,
        };
        let as_much = matches!((ctx, batch_ctx), (Some(a), Some(b)) if a >= b);
        println!(
            "plan steps: exit 0 {}; the line {STEPS_LINE:?} {line}; no prompt_pass record {no_pass}; \
             its ctx_max {ctx:?} is at least the pass's {batch_ctx:?} {as_much}",
            status.success()
        );
        check(
            &mut ok,
            "steps_feed_plans_no_pass",
            status.success() && no_pass && line && as_much,
        );
        Ok(ok)
    }

    /// The shared slot clauses (`shared/serve_gate.rs`, the module header) at [`SLOT_CTX`]
    /// positions a slot: a switch carries the K/V stores and their written end.
    fn second_slot_is_served(dir: &Path, file: &Path) -> Result<bool, GateError> {
        serve_gate::second_slot_is_served(
            &serve_gate::SecondSlot {
                gate: "gate_ergo_serve",
                model: SEAT.model,
                kinds: SEAT.kinds,
                load: &record::LOAD_HYBRID,
                listening: &record::LISTENING_HYBRID,
                file,
                ctx: SLOT_CTX,
                pass: bloomery_gpu_gates::bind::Pass::Turns,
            },
            dir,
        )
    }

    // ------------------------------------------------------------ one server

    /// What the one server answered and printed, held until it is stopped and `generate_ergo`
    /// and the body have the card.
    struct Answers {
        /// The context the load made.
        ctx: u64,
        /// The rows the load's pass holds (`pass_rows`).
        pass_rows: u64,
        /// The plan's host expert count.
        host_experts: u64,
        prose: Vec<u32>,
        prose_answer: Answer,
        turn: Vec<u32>,
        turn_answer: Answer,
        /// The extension's resent answer.
        resent: Answer,
        /// The cut inside the reach: the ids sent, the answer kept and the same request's from an
        /// empty cache.
        cut: (Vec<u32>, Answer, Answer),
        /// The long prompt's ids.
        long: Vec<u32>,
    }

    /// One server of this seat, `--port 0`, under `env` (each lever set to its value, or removed
    /// from the server's environment where the value is `None`); its handle and address.
    fn spawn(
        dir: &Path,
        file: &Path,
        env: &[(&str, Option<&str>)],
    ) -> Result<(Served, String), GateError> {
        std::fs::create_dir_all(dir)?;
        let (mut cmd, mut all) = SEAT.command(file)?;
        for &(k, v) in env {
            match v {
                Some(v) => {
                    cmd.env(k, v);
                }
                None => {
                    cmd.env_remove(k);
                }
            }
        }
        all.extend(["--port".to_owned(), "0".to_owned()]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, dir)?;
        let err_log = dir.join("server.err");
        let addr = s
            .address(&err_log, LISTEN_POLLS, Duration::from_secs(1))
            .map_err(|e| {
                format!(
                    "{e}\n{}",
                    std::fs::read_to_string(&err_log).unwrap_or_default()
                )
            })?;
        Ok((s, addr))
    }

    /// `load_and_listen` and `engine_thread_is_pinned` (the module header) on the records the
    /// server at `d` printed; the load record, for what the later clauses read.
    fn load_and_listen(
        d: &Path,
        default_ctx: Option<u64>,
        plan_rows: u64,
        facts: &Facts,
        ok: &mut bool,
    ) -> Result<Fields, GateError> {
        let err_log = d.join("server.err");
        let text = std::fs::read_to_string(&err_log)?;
        let records = server_log(&err_log, record::BLOOMERY_SERVE_HYBRID)?;
        let load = records.one(&record::LOAD_HYBRID)?;
        let listen = records.one(&record::LISTENING_HYBRID)?;
        let named = ctx_line(&text).and_then(|l| field(l, "ctx"));
        let ctx = load.u64("ctx")?;
        let same_ctx = default_ctx.is_none_or(|c| named == Some(c));
        let ctx_is_plans =
            named.is_some() && named == Some(ctx) && named == Some(listen.u64("ctx")?);
        let in_order = load.at() < listen.at();
        let walked = listen.opt_word("prompt")? == Some("pass");
        let (host, card) = (load.u64("host_experts")?, load.u64("card_experts")?);
        let loaded = load.word("arch")? == ARCH
            && load.u64("slots")? == 1
            && listen.u64("slots")? == 1
            && load.u64("layers")? == facts.layers
            && load.u64("resident_bytes")? > 0
            && load.u64("graph_nodes")? > 0
            && host + card == facts.experts;
        let pass_rows = load.opt_u64("pass_rows")?;
        let rows_named = pass_rows.is_some_and(|r| r > 0 && r <= PASS_ROWS as u64)
            && (plan_rows == 0 || pass_rows == Some(plan_rows));
        println!(
            "serve: ctx line {named:?} (the plan run's {same_ctx}); load {:?}; listening {:?}; \
             arch {ARCH}, one slot, {} layers, a step graph, host + card experts {} = the file's \
             {} {loaded}; pass_rows {pass_rows:?} (the plan's {plan_rows}) {rows_named}; ctx is the \
             line's {ctx_is_plans}; load before listening {in_order}; prompt=pass {walked}",
            load.line(),
            listen.line(),
            facts.layers,
            host + card,
            facts.experts,
        );
        check(
            ok,
            "load_and_listen",
            same_ctx && loaded && rows_named && ctx_is_plans && in_order && walked,
        );
        let (ask, took) = (load.word("pin_main")?, load.bool("pinned")?);
        println!("serve: the load record says pin_main={ask} pinned={took}");
        check(ok, "engine_thread_is_pinned", ask == "on" && took);
        Ok(load)
    }

    /// `tokenize_is_the_files` (the module header).
    fn tokenize_is_the_files(url: &dyn Fn(&str) -> String, file: &Path) -> Result<bool, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let shard = split
            .shard_path(0)
            .ok_or_else(|| format!("{} names no first shard", file.display()))?
            .to_path_buf();
        let tok = Tokenizer::from_gguf(&shard)
            .map_err(|e| format!("{}: the tokenizer: {e}", shard.display()))?;
        let mut ok = true;
        for (name, text) in [("prose", PROSE), ("korean", KOREAN)] {
            let served = tokenized(url, text)?;
            let own = tok.encode(text, false, true);
            println!(
                "tokenize {name}: {} ids are the file tokenizer's {}",
                served.len(),
                served == own
            );
            ok &= !own.is_empty() && served == own;
        }
        Ok(ok)
    }

    /// The text `/apply-template` renders `messages` to, the generation prompt added.
    fn rendered_text(url: &dyn Fn(&str) -> String, messages: &Value) -> Result<String, GateError> {
        let (st, body) = curl(
            &url("/apply-template"),
            Some(&json!({ "messages": messages, "add_generation_prompt": true })),
            false,
        )?;
        json_of("/apply-template", st, &body)?["prompt"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| "/apply-template: no prompt".into())
    }

    /// `chat_renders_through_the_template` (the module header).
    fn chat_renders_through_the_template(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let cases = [
            (
                "one-turn",
                json!([{ "role": "user", "content": TURN }]),
                format!(
                    "System<ctrl0>{DEFAULT_SYSTEM}<ctrl100>\nUser<ctrl0>{TURN}<ctrl100>\n\
                     Assistant<ctrl0><ctrl1>"
                ),
            ),
            (
                "system-turn",
                json!([
                    { "role": "system", "content": "You are brief." },
                    { "role": "user", "content": "Hi" },
                ]),
                "System<ctrl0>You are brief.<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>"
                    .to_owned(),
            ),
            (
                "history",
                json!([
                    { "role": "user", "content": "First question" },
                    {
                        "role": "assistant",
                        "reasoning_content": "The user asks for two numbers.",
                        "content": "Two and two make four.",
                    },
                    { "role": "user", "content": TURN },
                ]),
                format!(
                    "System<ctrl0>{DEFAULT_SYSTEM}<ctrl100>\nUser<ctrl0>First question<ctrl100>\n\
                     Assistant<ctrl0><ctrl1>The user asks for two numbers.<ctrl2>Two and two make \
                     four.<ctrl100>\nUser<ctrl0>{TURN}<ctrl100>\nAssistant<ctrl0><ctrl1>"
                ),
            ),
        ];
        let mut ok = true;
        for (name, messages, want) in cases {
            let got = rendered_text(url, &messages)?;
            std::fs::write(dir.join(format!("render-{name}.txt")), &got)?;
            println!("chat render {name}: {got:?} is {want:?}: {}", got == want);
            ok &= got == want;
        }
        Ok(ok)
    }

    /// `chat_ids_are_the_completions` (the module header): the chat's ids (its `logprobs`)
    /// against the completion's of the same turn.
    fn chat_ids_are_the_completions(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        messages: &Value,
        turn: &Answer,
    ) -> Result<bool, GateError> {
        let body = json!({
            "messages": messages,
            "max_tokens": N,
            "temperature": 0,
            "stream": false,
            "logprobs": true,
            "top_logprobs": 2,
            "cache_prompt": false,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join("chat-ids.json"), &text)?;
        let ids = answered(st, &text)?.ids;
        println!(
            "chat ids: {ids:?} are the completion's {} tokens {}",
            turn.tokens.len(),
            ids == turn.tokens
        );
        Ok(ids == turn.tokens)
    }

    /// The text of `ids` as the server detokenizes them.
    fn text_of(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<String, GateError> {
        let (st, text) = curl(&url("/detokenize"), Some(&json!({ "tokens": ids })), false)?;
        Ok(json_of("/detokenize", st, &text)?["content"]
            .as_str()
            .unwrap_or_default()
            .to_owned())
    }

    /// `chat_reasoning_is_split` (the module header); `close` the vocabulary's id of `<ctrl2>`,
    /// which parts the reply's ids: before its first one the reasoning, after it the answer.
    fn chat_reasoning_is_split(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        close: u32,
    ) -> Result<bool, GateError> {
        let body = json!({
            "messages": [{ "role": "user", "content": TURN }],
            "max_tokens": N,
            "temperature": 0,
            "stream": false,
            "logprobs": true,
            "top_logprobs": 2,
            "cache_prompt": false,
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join("chat-split.json"), &text)?;
        let msg = json_of("/v1/chat/completions", st, &text)?["choices"][0]["message"].clone();
        let ids = answered(st, &text)?.ids;
        let at = ids.iter().position(|&id| id == close);
        let (before, after) = match at {
            Some(k) => (&ids[..k], &ids[k + 1..]),
            None => (ids.as_slice(), &ids[ids.len()..]),
        };
        let (want_reasoning, want_content) = (text_of(url, before)?, text_of(url, after)?);
        let (reasoning, content) = (msg["reasoning_content"].as_str(), msg["content"].as_str());
        let markers = |t: &str| {
            ["<ctrl1>", "<ctrl2>", "<ctrl100>"]
                .iter()
                .any(|m| t.contains(m))
        };
        let inside = |said: &str, want: &str| said.trim().is_empty() || want.contains(said.trim());
        let split = reasoning.is_some_and(|r| !markers(r) && inside(r, &want_reasoning))
            && content.is_some_and(|c| !markers(c) && inside(c, &want_content));
        println!(
            "chat split: the reply's {} ids {} the span's close; reasoning {reasoning:?} against \
             {want_reasoning:?}, content {content:?} against {want_content:?}: split {split}",
            ids.len(),
            if at.is_some() { "hold" } else { "do not hold" },
        );
        Ok(split)
    }

    /// `chat_thinking_off_answers_in_the_content` (the module header).
    fn chat_thinking_off_answers_in_the_content(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let body = json!({
            "messages": [{ "role": "user", "content": TURN }],
            "max_tokens": N,
            "temperature": 0,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": false },
        });
        let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
        std::fs::write(dir.join("chat-thinking-off.json"), &text)?;
        let msg = json_of("/v1/chat/completions", st, &text)?["choices"][0]["message"].clone();
        let (reasoning, content) = (msg["reasoning_content"].as_str(), msg["content"].as_str());
        let in_content = content.is_some_and(|c| !c.trim().is_empty())
            && reasoning.is_none_or(|r| r.trim().is_empty());
        println!(
            "chat thinking off: reasoning {reasoning:?}, content {content:?}: the reply is the \
             answer {in_content}"
        );
        Ok(in_content)
    }

    /// The one function the tool clauses list: `get_weather`, its `city` an enum of two.
    fn tools() -> Value {
        json!([{ "type": "function", "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string", "enum": ["Seoul", "Busan"] } },
                "required": ["city"],
            },
        } }])
    }

    /// A chat request of [`TOOL_ASK`] that lists [`tools`] and asks `choice`, at temperature 0,
    /// thinking off (the prompt closes the span, so a forced call starts at once).
    fn tool_request(choice: Value) -> Value {
        json!({
            "messages": [{ "role": "user", "content": TOOL_ASK }],
            "tools": tools(),
            "tool_choice": choice,
            "temperature": 0,
            "max_tokens": 96,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": false },
        })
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

    /// `tool_choice_auto_is_served` (the module header).
    fn tool_choice_auto_is_served(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let (st, text) = curl(
            &url("/v1/chat/completions"),
            Some(&tool_request(json!("auto"))),
            false,
        )?;
        std::fs::write(dir.join("tool-auto.json"), &text)?;
        // `json_of` refuses any status but 200: a 501 here is the server naming no parser.
        let v = json_of("/v1/chat/completions", st, &text)?;
        let (calls, finish) = calls_of(&v);
        println!(
            "tool_choice auto: HTTP {st}; {} call(s); finish {finish:?}",
            calls.len()
        );
        Ok(v["choices"][0]["message"].is_object())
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

    /// `messages_is_200` (the module header): `/v1/messages` of the turn against the completion's.
    fn messages_is_200(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        turn: &[u32],
        turn_answer: &Answer,
    ) -> Result<bool, GateError> {
        let body = json!({
            "max_tokens": N,
            "temperature": 0,
            "messages": [{ "role": "user", "content": TURN }],
        });
        let (st, text) = curl(&url("/v1/messages"), Some(&body), false)?;
        std::fs::write(dir.join("messages.json"), &text)?;
        let v = json_of("/v1/messages", st, &text)?;
        let blocks = v["content"].as_array().cloned().unwrap_or_default();
        let part = |field: &str| -> String {
            blocks
                .iter()
                .map(|b| b[field].as_str().unwrap_or_default())
                .collect()
        };
        let (thinking, answer) = (part("thinking"), part("text"));
        let detok = text_of(url, &turn_answer.tokens)?;
        // The prompt's ids the request evaluated and the ones it kept of the slot's, as llama-server
        // counts them on this route: their sum is the turn's.
        let input = v["usage"]["input_tokens"]
            .as_u64()
            .zip(v["usage"]["cache_read_input_tokens"].as_u64())
            .map(|(evaluated, kept)| evaluated + kept);
        // Each block on its own is inside the completion's text, as the chat's parts are.
        let inside = |said: &str| said.trim().is_empty() || detok.contains(said.trim());
        let good = input == Some(turn.len() as u64)
            && !(thinking.trim().is_empty() && answer.trim().is_empty())
            && inside(&thinking)
            && inside(&answer);
        println!(
            "messages: usage.input_tokens {input:?} (the turn's {}); {} chars of thinking and {} \
             of text, each inside the completion's text {good}",
            turn.len(),
            thinking.len(),
            answer.len()
        );
        Ok(good)
    }

    /// The cut inside the reach (the module header): the ids sent, the answer kept and the same
    /// request's from an empty cache.
    fn cut_within(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        prose: &[u32],
    ) -> Result<(Vec<u32>, Answer, Answer), GateError> {
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "cut-held", true)?;
        let ids = edited(prose, prose.len() / 2);
        let (fresh, _) = greedy(url, ids.clone(), N, dir, "cut-fresh", false)?;
        let (_, _) = greedy(url, prose.to_vec(), N, dir, "cut-held-again", true)?;
        let (resent, _) = greedy(url, ids.clone(), N, dir, "cut-resent", true)?;
        Ok((ids, resent, fresh))
    }

    /// The cut past the reach (the module header).
    struct Past {
        /// The resent answer; a request that fails is the clause's, its error printed.
        resent: Result<Answer, String>,
        /// The same request's answer from an empty cache.
        fresh: Answer,
        /// The long prompt's ids.
        long: Vec<u32>,
    }

    fn cut_past(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<Past, GateError> {
        let long = tokenized(url, &long_text())?;
        let ids = edited(&long, HEAD);
        let (_, _) = greedy(url, long.clone(), N, dir, "past-held", false)?;
        let (fresh, _) = greedy(url, ids.clone(), N, dir, "past-fresh", false)?;
        let (_, _) = greedy(url, long.clone(), N, dir, "past-held-again", true)?;
        // The resend, kept apart from the requests after it: a keep that grants what the rings
        // cannot serve ends this request by the body's refusal, and the clause is red by it.
        let resent = match greedy(url, ids, N, dir, "past-resent", true) {
            Ok((answer, _)) => Ok(answer),
            Err(e) => Err(e.to_string()),
        };
        Ok(Past {
            resent,
            fresh,
            long,
        })
    }

    /// `load_and_listen` through `cut_past_the_reach_is_a_fresh_run` (the module header) on one
    /// server.
    fn serve(
        dir: &Path,
        file: &Path,
        default_ctx: Option<u64>,
        plan_rows: u64,
        facts: &Facts,
    ) -> Result<(Answers, bool), GateError> {
        let mut ok = true;
        let d = dir.join("serve");
        // The pin's default is the lever unset: a `BLOOMERY_PIN_MAIN` of this binary's environment
        // is not the clause's.
        let (mut s, addr) = spawn(&d, file, &[(bloomery_levers::PIN_MAIN, None)])?;
        let url = |p: &str| format!("http://{addr}{p}");
        let load = load_and_listen(&d, default_ctx, plan_rows, facts, &mut ok)?;
        runs(
            &mut ok,
            "tokenize_is_the_files",
            tokenize_is_the_files(&url, file),
        );
        runs(
            &mut ok,
            "chat_renders_through_the_template",
            chat_renders_through_the_template(&url, &d),
        );
        let prose = tokenized(&url, PROSE)?;
        let messages = json!([{ "role": "user", "content": TURN }]);
        let turn = rendered(&url, messages.clone())?;
        let (prose_answer, _) = greedy(&url, prose.clone(), N, &d, "prose", false)?;
        let (turn_answer, turn_body) = greedy(&url, turn.clone(), N, &d, "turn", false)?;
        runs(
            &mut ok,
            "chat_is_200",
            chat_is_those_ids(&url, &d, messages.clone(), N, (&turn_answer, &turn_body)),
        );
        runs(
            &mut ok,
            "chat_ids_are_the_completions",
            chat_ids_are_the_completions(&url, &d, &messages, &turn_answer),
        );
        runs(
            &mut ok,
            "chat_reasoning_is_split",
            chat_reasoning_is_split(&url, &d, facts.close),
        );
        runs(
            &mut ok,
            "chat_thinking_off_answers_in_the_content",
            chat_thinking_off_answers_in_the_content(&url, &d),
        );
        runs(
            &mut ok,
            "tool_call_parses_into_tool_calls",
            tool_call_parses_into_tool_calls(&url, &d),
        );
        runs(
            &mut ok,
            "tool_choice_auto_is_served",
            tool_choice_auto_is_served(&url, &d),
        );
        runs(
            &mut ok,
            "tool_choice_none_reads_no_call",
            tool_choice_none_reads_no_call(&url, &d),
        );
        runs(
            &mut ok,
            "messages_is_200",
            messages_is_200(&url, &d, &turn, &turn_answer),
        );
        // The extension: the slot holds the prose prompt and its answer, and the prompt with that
        // answer appended is sent. It keeps every position it shares: the prompt's ids and the
        // answer's less its last, the one the next call feeds.
        let (_, _) = greedy(&url, prose.clone(), N, &d, "extension-held", true)?;
        let mut longer = prose.clone();
        longer.extend(&prose_answer.tokens);
        let (resent, _) = greedy(&url, longer, N, &d, "extension-resent", true)?;
        let kept = u64::try_from(prose.len() + prose_answer.tokens.len() - 1)?;
        println!(
            "extension: cache_n {} is the held sequence's {kept} positions {}",
            resent.cache_n,
            resent.cache_n == kept
        );
        check(
            &mut ok,
            "extension_keeps_the_held_sequence",
            resent.cache_n == kept,
        );
        let (cut_ids, cut_kept, cut_fresh) = cut_within(&url, &d, &prose)?;
        let past = cut_past(&url, &d)?;
        println!("server stopped: {}", s.stop()?);
        // The log, the server stopped: what the seat noted of the two resends.
        let err_log = d.join("server.err");
        let records = server_log(&err_log, record::BLOOMERY_SERVE_HYBRID)?;
        let notes = records.all(&record::CACHE_REUSE)?;
        let asked = u64::try_from(HEAD)?;
        // The record of the past-the-reach resend: the one that asked for the kept head.
        let mut note = None;
        for r in &notes {
            if r.u64("ask")? == asked {
                note = Some(r);
                break;
            }
        }
        let ctx = load.u64("ctx")?;
        let below = match note {
            Some(r) => {
                let (held, common, kept_n) = (r.u64("held")?, r.u64("common")?, r.u64("kept")?);
                kept_n == 0
                    && common == asked
                    && held > asked
                    && !facts.cut_keeps(held - asked, ctx)
            }
            None => false,
        };
        let reason = match note {
            Some(r) => r.text("reason")?,
            None => "",
        };
        let named = reason == NO_STEP_BACK;
        let fresh = past.resent.as_ref().is_ok_and(|p| {
            println!(
                "cut past the reach: cache_n {} is 0 {}; ids equal the fresh run's {}",
                p.cache_n,
                p.cache_n == 0,
                p.tokens == past.fresh.tokens
            );
            p.cache_n == 0 && p.tokens == past.fresh.tokens
        });
        if let Err(e) = &past.resent {
            println!("cut past the reach: the resend failed: {e}");
        }
        println!(
            "cut past the reach: the log's record of it {note:?} says kept 0 of {asked} below the \
             reach {below} for {reason:?} {named}"
        );
        check(
            &mut ok,
            "cut_past_the_reach_is_a_fresh_run",
            past.long.len() > HEAD && fresh && below && named,
        );
        // The cut inside the reach asked the first half and kept it all, so the seat printed no
        // record of it (a record is of a request that kept less than it asked).
        let half = u64::try_from(prose.len() / 2)?;
        let mut unnoted = true;
        for r in &notes {
            unnoted &= r.u64("ask")? != half;
        }
        println!(
            "cut within the reach: cache_n {} is the first half's {half} {}; ids equal the fresh \
             run's {}; no record of it {unnoted}",
            cut_kept.cache_n,
            cut_kept.cache_n == half,
            cut_kept.tokens == cut_fresh.tokens
        );
        check(
            &mut ok,
            "cut_within_the_reach_keeps_the_prefix",
            cut_kept.cache_n == half && cut_kept.tokens == cut_fresh.tokens && unnoted,
        );
        Ok((
            Answers {
                ctx,
                pass_rows: load.opt_u64("pass_rows")?.unwrap_or(0),
                host_experts: load.u64("host_experts")?,
                prose,
                prose_answer,
                turn,
                turn_answer,
                resent,
                cut: (cut_ids, cut_kept, cut_fresh),
                long: past.long,
            },
            ok,
        ))
    }

    // ------------------------------------------------------------ generate_ergo

    /// `generate_ergo` beside this binary on `ids` at `ctx` positions, [`N`] greedy tokens: the
    /// ids of its `tokens` line, and the host expert count of the plan it printed.
    fn generate_ergo(
        file: &Path,
        ids: &[u32],
        ctx: u64,
        dir: &Path,
        name: &str,
    ) -> Result<(Vec<u32>, u64), GateError> {
        let ids_file = dir.join(format!("{name}.ids"));
        std::fs::write(
            &ids_file,
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
        )?;
        let (n, ctx) = (N.to_string(), ctx.to_string());
        let out = Command::new(beside("generate_ergo")?)
            .arg("--gguf")
            .arg(file)
            .arg("--ids")
            .arg(&ids_file)
            .arg("-n")
            .arg(n)
            .arg("--ctx")
            .arg(ctx)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("generate_ergo {name}: {e}"))?;
        std::fs::write(dir.join(format!("{name}.out")), &out.stdout)?;
        std::fs::write(dir.join(format!("{name}.err")), &out.stderr)?;
        if !out.status.success() {
            return Err(format!(
                "generate_ergo {name}: {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        let stdout = String::from_utf8(out.stdout)?;
        let tokens = stdout
            .lines()
            .find_map(|l| l.strip_prefix("tokens "))
            .ok_or("generate_ergo printed no tokens line")?;
        let stderr = String::from_utf8(out.stderr)?;
        let host = stderr
            .lines()
            .find_map(|l| l.split_once("host_experts="))
            .and_then(|(_, r)| r.split_whitespace().next())
            .ok_or("generate_ergo printed no plan host_experts")?
            .parse()?;
        Ok((parse_ids(tokens)?, host))
    }

    /// `completion_is_generate_ergo` (the module header), the server stopped.
    fn completion_is_generate_ergo(
        dir: &Path,
        file: &Path,
        a: &Answers,
    ) -> Result<bool, GateError> {
        let d = dir.join("generate");
        std::fs::create_dir_all(&d)?;
        let (prose, prose_host) = generate_ergo(file, &a.prose, a.ctx, &d, "prose")?;
        let (turn, turn_host) = generate_ergo(file, &a.turn, a.ctx, &d, "turn")?;
        let p = agree(&a.prose_answer.tokens, &a.prose_answer.stop, &prose);
        let t = agree(&a.turn_answer.tokens, &a.turn_answer.stop, &turn);
        let same_plan = prose_host == a.host_experts && turn_host == a.host_experts;
        println!(
            "generate_ergo: the prose prompt's {} tokens are the server's {p}; the chat turn's {} \
             are {t}; its plans' host experts {prose_host} and {turn_host} are the server's {} \
             {same_plan}",
            prose.len(),
            turn.len(),
            a.host_experts
        );
        Ok(p && t && same_plan)
    }

    // ------------------------------------------------------------ the body

    /// The body on the card as the seat opens it at `ctx` positions: the file's inputs with the
    /// pass's reserve priced, planned on the placement's card as the run plans, the pass made and
    /// the step captured.
    fn open_body(file: &Path, ctx: u64, levers: &Levers) -> Result<ErgoModel, GateError> {
        let split = Split::open(file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut inputs =
            place::plan_inputs(&split).map_err(|e| format!("{}: {e}", file.display()))?;
        inputs = prefill_inputs(inputs, PrefillMode::Batch, PASS_ROWS)?;
        let census = gpu_census::census()?;
        let place = Place::choose_untiered(None, &census, "ergo")?.place;
        let machine = (place.machine(None, None)?)(inputs.model.layers);
        let plan = inputs.plan_with_slots(
            &machine,
            ctx,
            &PlanLevers::from_levers(levers)?,
            std::num::NonZeroUsize::MIN,
        )?;
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        attach_pass(&mut m, &inputs)?;
        m.set_mode(StepMode::Graph);
        m.capture_step()?;
        Ok(m)
    }

    /// The prompt `ids` as the seat feeds the body (its closing call: the pass, the row read after
    /// it), then [`N`] greedy ids, each but the last fed back: where the body then stands is where
    /// the server's slot holds a completed request (its prompt and the answer less its last id).
    fn seat_answer(m: &mut ErgoModel, ids: &[u32]) -> Result<Vec<u32>, GateError> {
        let mut next = prompt(m, ids)?;
        let mut out = Vec::with_capacity(N);
        while out.len() < N - 1 {
            out.push(next);
            next = m.step(&[next])?;
        }
        out.push(next);
        Ok(out)
    }

    /// [`N`] ids from the first one `next` the body gave, each fed back.
    fn continue_from(m: &mut ErgoModel, next: u32) -> Result<Vec<u32>, GateError> {
        let mut out = vec![next];
        while out.len() < N {
            let last = *out.last().ok_or("an empty answer")?;
            out.push(m.step(&[last])?);
        }
        Ok(out)
    }

    /// The body's clauses (the module header), each on the body as the seat opens it; a clause
    /// whose call fails is that clause's FAIL, printed, and the gate goes on.
    const BODY: [&str; 4] = [
        "completion_ids",
        "extension_is_the_held_run",
        "cut_is_the_held_run",
        "rollback_is_refused_past_the_reach",
    ];

    /// `completion_ids` (the module header).
    fn completion_ids(m: &mut ErgoModel, a: &Answers, ok: &mut bool) -> Result<(), GateError> {
        let rows = m.body(ARCH)?.pass().map(Pass::rows);
        let prose = seat_answer(m, &a.prose)?;
        m.reset()?;
        let turn = seat_answer(m, &a.turn)?;
        let p = agree(&a.prose_answer.tokens, &a.prose_answer.stop, &prose);
        let t = agree(&a.turn_answer.tokens, &a.turn_answer.stop, &turn);
        let rows_same = rows == Some(usize::try_from(a.pass_rows)?);
        println!(
            "completion ids: the prose prompt's {} tokens are the body's {p}; the chat turn's {} \
             are {t}; the body's pass holds {rows:?} rows, the load record's {} {rows_same}",
            prose.len(),
            turn.len(),
            a.pass_rows
        );
        check(ok, "completion_ids", p && t && rows_same);
        Ok(())
    }

    /// `extension_is_the_held_run` (the module header): the prose prompt and its answer held, the
    /// answer's last id fed, [`N`] more.
    fn extension_is_the_held_run(
        m: &mut ErgoModel,
        a: &Answers,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        m.reset()?;
        let held = seat_answer(m, &a.prose)?;
        let last = *held.last().ok_or("an empty held answer")?;
        let first = prompt(m, &[last])?;
        let extended = continue_from(m, first)?;
        let held_run = agree(&a.resent.tokens, &a.resent.stop, &extended);
        println!("extension: the resent answer is the body's run of the held split {held_run}");
        check(ok, "extension_is_the_held_run", held_run);
        Ok(())
    }

    /// `cut_is_the_held_run` (the module header): the prose prompt and its answer held, the
    /// positions from its first half taken back, the rest fed; then the same ids from an empty
    /// model.
    fn cut_is_the_held_run(m: &mut ErgoModel, a: &Answers, ok: &mut bool) -> Result<(), GateError> {
        m.reset()?;
        seat_answer(m, &a.prose)?;
        let (ids, kept, _) = &a.cut;
        let half = a.prose.len() / 2;
        m.rollback(u32::try_from(half)?)?;
        let first = prompt(m, &ids[half..])?;
        let cut = continue_from(m, first)?;
        let cut_run = agree(&kept.tokens, &kept.stop, &cut);
        m.reset()?;
        let fresh = seat_answer(m, ids)?;
        println!(
            "cut: the kept answer is the body's run of the held split {cut_run}; that run is the \
             fresh one's {} (the positions below the cut read the same keys)",
            cut == fresh
        );
        check(ok, "cut_is_the_held_run", cut_run && cut == fresh);
        Ok(())
    }

    /// `rollback_is_refused_past_the_reach` (the module header): the long prompt fed, one position
    /// back, then more than the reach.
    fn rollback_is_refused_past_the_reach(
        m: &mut ErgoModel,
        a: &Answers,
        facts: &Facts,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        m.reset()?;
        seat_answer(m, &a.long)?;
        let at = m.pos();
        let reach =
            u32::try_from(facts.reach(a.ctx).ok_or(
                "the rings hold every position at this context: no reach to refuse past",
            )?)?;
        let refused = m.rollback(at - reach - 1);
        let text = refused.as_ref().err().map(ToString::to_string);
        let by_name = text
            .as_deref()
            .is_some_and(|t| t.contains("ergo Body") && t.contains("ring keys"));
        let stands = m.pos() == at;
        let within = m.rollback(at - 1).is_ok() && m.pos() == at - 1;
        println!(
            "rollback to {} from {at}: {text:?}; names the body and the ring keys {by_name}; the \
             model stands at {at} {stands}; a rollback of one is taken {within}",
            at - reach - 1
        );
        check(
            ok,
            "rollback_is_refused_past_the_reach",
            by_name && stands && within,
        );
        Ok(())
    }

    /// The body's four clauses (the module header), the servers stopped: on the body as the seat
    /// opens it; a body that does not open is red for every one of them.
    fn body_clauses(
        file: &Path,
        a: &Answers,
        facts: &Facts,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(SEAT_ACTS)?;
        let mut m = open_body(file, a.ctx, &levers)?;
        for (name, run) in std::iter::zip(
            BODY,
            [
                completion_ids(&mut m, a, ok),
                extension_is_the_held_run(&mut m, a, ok),
                cut_is_the_held_run(&mut m, a, ok),
                rollback_is_refused_past_the_reach(&mut m, a, facts, ok),
            ],
        ) {
            if let Err(e) = run {
                println!("the body, {name}: {e}");
                check(ok, name, false);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ the other servers

    /// `engine_thread_floats_under_pin_main_off` (the module header).
    fn engine_thread_floats_under_pin_main_off(dir: &Path, file: &Path) -> Result<bool, GateError> {
        let d = dir.join("serve-pin-off");
        let (mut s, _) = spawn(&d, file, &[(bloomery_levers::PIN_MAIN, Some("0"))])?;
        let records = server_log(&d.join("server.err"), record::BLOOMERY_SERVE_HYBRID)?;
        let load = records.one(&record::LOAD_HYBRID)?;
        let (ask, took) = (load.word("pin_main")?, load.bool("pinned")?);
        println!(
            "pin off: the server under BLOOMERY_PIN_MAIN=0 listened; its load record says \
             pin_main={ask} pinned={took}"
        );
        println!("server stopped: {}", s.stop()?);
        Ok(ask == "off" && !took)
    }

    /// `steps_feed_serves_the_same_ids` (the module header).
    fn steps_feed_serves_the_same_ids(
        dir: &Path,
        file: &Path,
        a: &Answers,
    ) -> Result<bool, GateError> {
        let d = dir.join("serve-steps");
        let (mut s, addr) = spawn(
            &d,
            file,
            &[
                (bloomery_levers::PREFILL, Some("steps")),
                (bloomery_levers::PIN_MAIN, None),
            ],
        )?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (prose, _) = greedy(&url, a.prose.clone(), N, &d, "prose", false)?;
        let (turn, _) = greedy(&url, a.turn.clone(), N, &d, "turn", false)?;
        println!("server stopped: {}", s.stop()?);
        let err_log = d.join("server.err");
        let records = server_log(&err_log, record::BLOOMERY_SERVE_HYBRID)?;
        let load = records.one(&record::LOAD_HYBRID)?;
        let listen = records.one(&record::LISTENING_HYBRID)?;
        let line = std::fs::read_to_string(&err_log)?
            .lines()
            .any(|l| l == STEPS_LINE);
        let walked = listen.opt_word("prompt")? == Some("steps");
        let no_pass = load.opt_u64("pass_rows")?.is_none();
        let p = prose.tokens == a.prose_answer.tokens;
        let t = turn.tokens == a.turn_answer.tokens;
        println!(
            "steps feed: prompt=steps {walked}; no pass_rows {no_pass}; the line {line}; the \
             prose prompt's ids are the pass server's {p}; the chat turn's {t}"
        );
        Ok(walked && no_pass && line && p && t)
    }

    pub fn run() -> Result<(), GateError> {
        let (file, dir) = args()?;
        std::fs::create_dir_all(&dir)?;
        let facts = Facts::of(&file)?;
        println!(
            "facts: trained context {}, {} layers, {} routed experts, window {}",
            facts.trained, facts.layers, facts.experts, facts.window
        );
        let mut ok = true;
        let (default_ctx, plan_rows, pass) = plan_only_names_its_default(&dir, &file, &facts)?;
        ok &= pass;
        ok &= steps_feed_plans_no_pass(&dir, &file, default_ctx)?;
        ok &= second_slot_is_served(&dir, &file)?;
        let (answers, pass) = serve(&dir, &file, default_ctx, plan_rows, &facts)?;
        ok &= pass;
        runs(
            &mut ok,
            "completion_is_generate_ergo",
            completion_is_generate_ergo(&dir, &file, &answers),
        );
        if let Err(e) = body_clauses(&file, &answers, &facts, &mut ok) {
            println!("the body: {e}");
            for name in BODY {
                check(&mut ok, name, false);
            }
        }
        runs(
            &mut ok,
            "engine_thread_floats_under_pin_main_off",
            engine_thread_floats_under_pin_main_off(&dir, &file),
        );
        runs(
            &mut ok,
            "steps_feed_serves_the_same_ids",
            steps_feed_serves_the_same_ids(&dir, &file, &answers),
        );
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_ergo_serve the seat plans its default and prices its pass, serves two \
             slots that answer as each does alone, loads pinned at the context it named, \
             tokenizes and chats through the file's template, answers generate_ergo's ids, keeps \
             a prefix only within the window rings' reach and refuses a rollback past it"
        );
        Ok(())
    }
}
