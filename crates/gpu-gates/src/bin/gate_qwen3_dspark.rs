//! GPU gate for the qwen3 seat's served drafts: the target `BLOOMERY_REF_MODEL` names (the
//! qwen35moe fixture in the fixture tier, whose `dspark/` directory holds the synthetic drafts
//! `fixture dspark` writes) held whole on the card with a DSpark draft beside it, for the
//! reduced-vocabulary synthetic draft (its own head and table, the speculator's shape), the
//! same draft beside the renamed copy of the target (`renamed/`, a file whose `general.name`
//! differs: a draft fits a target by its shapes, not by its name), and the full-vocabulary
//! synthetic draft (borrowing the target's Q6_K `output.weight` in place and its
//! `token_embd.weight` rows), and the n-gram lookup draft and the recall draft on the same target.
//!
//!     gate_qwen3_dspark --dir <dir>
//!
//! For each DSpark case, one server with no draft and one with it, both greedy
//! from the same prompt, hold:
//!
//! - `draft_is_loaded`: the drafted server printed its `load_draft` record. A seat whose
//!   `open_dspark` returns no draft refuses the drafted server before listening, so a
//!   missing record cannot pass as a plain run;
//! - `draft_proposes`: the drafted answer's `timings.draft_n` is above 0. A draft that
//!   loaded and then proposed nothing (a plain step wearing the draft's name) is not a
//!   draft, and its ids would be the plain run's for the wrong reason;
//! - `ids_are_the_plain_ids`: the drafted run's first [`N`] ids are the plain run's. The
//!   target verifies every kept token, so this holds only when the draft's taps, mask and
//!   borrowed head leave the target's own path alone; a fault there moves the first kept
//!   id;
//! - `chat_is_the_draft_ids`: `/v1/chat/completions` at temperature 0 answers the chat
//!   template's rendered ids with the same completion the drafted server's `/completion`
//!   gives, its usage counts and its text inside the ids' text;
//! - the long chats ([`Long`]), on a drafted server of their own started after the others, at
//!   `BLOOMERY_MTP_WIDTH=fixed` so every pass proposes, `cache_prompt` on (the slot keeps what
//!   the rule lets it, which for a share under a window is nothing): two chats of the same
//!   system message and a user message longer than the reduced draft's window, the second
//!   sharing only the system message with the first. The server cuts each prompt call at the
//!   user message's mark, so the draft is fed the rows before the mark and then the last
//!   window of the longer rest, a gap after appended rows the draft starts its context over at
//!   (`DsparkBody::skip`; a dense ring that kept the rows before it refuses the next row by
//!   name, and the server stops). `long_prompts_pass_the_window` holds the precondition, read
//!   off both chats' rendered ids before either is answered (each past the window, sharing
//!   fewer than a window), `long_prompt_is_split` that the server cut a call at a mark for each
//!   chat it answered, `long_prompts_answer` that both answer 200 and `long_draft_proposes`
//!   that the draft proposed for each (a draft skipped for the request does not pass). Their
//!   ids are not compared with the plain server's: the fixture target answers the second chat
//!   with other ids on the two servers, in either order, and on the plain server with or without
//!   a kept prefix (the drafted server keeps none). The cause is not measured (issue #1334). One
//!   candidate is that a seat whose draft takes the prompt call never folds a prompt's last id
//!   into its last ubatch, where the plain seat does when the body says so (the seats'
//!   `prefill_next`). When the two servers agree, the comparison belongs here as a clause;
//!
//! - `odd_n_is_the_plain_ids`: the repeating prompt at [`N_ODD`] tokens, a length that is not a
//!   whole number of passes of the body's eight rows, answers the plain run's ids and exactly
//!   that many, on every drafted arm. The engine runs only the passes the request's budget
//!   still holds and ends the request on the rest. The fixture's random-weight target repeats no
//!   id and its drafts propose nothing, so there the clause holds the length and the ids; a file
//!   whose weights repeat the phrase runs the passes up to the end (`gate_inkling2_recall` holds
//!   that case);
//!
//! then the lookup draft on the target: one server with the lookup and one without,
//! the lookup's ids are the plain run's (`ids_are_the_plain_ids`) and `/props` names the
//! lookup as the draft the seat serves (`lookup_is_served`), and a prompt that repeats
//! a phrase gets proposals from it (`lookup_proposes`: `timings.draft_n` above 0, so a
//! seat that names the lookup and steps plain does not pass; file-bound: a fixture's
//! random-weight target repeats no n-gram of its own, so the real tier runs it, and the
//! headline seat's `lookup_{i}_verifies_proposals` in `gate_qwen38_serve` pins the same
//! path); then the recall draft on the target, one server with it against the plain one: its ids
//! are the plain run's on both prompts (`ids_are_the_plain_ids`, and
//! `recall_repeats_are_the_plain_ids` on the repeating one), `/props` names it as the draft the
//! seat serves with the width of the body's whole pass (`recall_is_served`), and the prompt that
//! repeats a phrase gets proposals (`recall_proposes`: `timings.draft_n` above 0, file-bound as the
//! lookup's is); then the refusals,
//! each named on the server's stderr:
//!
//! - `cross_target_is_refused`: the mismatched synthetic draft (`dspark/mismatched`, whose
//!   stated vocabulary falls one id short of the target's) exits before listening, its line
//!   naming the draft's ids beside the target's — the same refusal a draft trained for
//!   another target meets, on files the box still holds;
//! - `placed_load_is_refused`: `--place a` at [`PLACED_CTX`] under the smallest card budget
//!   the planner keeps half the routed experts on the card at (the other half on the host)
//!   exits before listening with the whole-card sentence;
//! - `parallel_two_is_refused`: `--parallel 2` exits before listening with the one-slot
//!   sentence;
//! - `qwen3moe_lookup_is_refused` and `qwen3moe_recall_is_refused`: a qwen3moe file (the family's
//!   fixture) with the lookup draft, and with the recall draft, exits before listening, naming the
//!   body's own reason;
//! - `qwen3moe_dspark_is_refused`: a qwen3moe file with the DSpark draft exits before
//!   listening, naming the family the DSpark draft serves.
//!
//! The gate reads no oracle set: the plain server is the reference.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_qwen3_dspark", gate::run())
}

#[cfg(feature = "deepseek41")]
#[path = "shared/dspark_hf.rs"]
#[allow(
    dead_code,
    reason = "the serve seat and every draft gate share this reader; this gate reads the draft directory only"
)]
mod dspark_hf;

#[cfg(feature = "deepseek41")]
#[path = "shared/qwen3moe_place.rs"]
#[allow(
    dead_code,
    reason = "the placed refusal reads the planner's expert budget only"
)]
mod q3place;

#[cfg(feature = "deepseek41")]
mod gate {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use bloomery_gpu::arch::qwen3moe::Open35;
    use bloomery_gpu::arch::qwen3moe::ubatch::ubatch_size;
    use bloomery_gpu::kv_format::KvQ8;
    use bloomery_gpu_gates::generate::Place;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        Served, chat_is_those_ids, check, completion, completion_raw, curl, greedy, ids_of,
        json_of, rendered, serve_cmd, server_log, tokenized, utf8,
    };
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, checks_failed, model_arch, ref_model_path};
    use gguf::Split;
    use serde_json::json;

    /// The prompt every arm is fed.
    const PROMPT: &str = "The capital of France is";
    /// A prompt whose phrase repeats, so the lookup's n-grams match from its first step.
    const REPEATS: &str =
        "one two three four five one two three four five one two three four five one two";
    /// The ids compared and the tokens the any-draft arms decode.
    const N: usize = 16;
    /// The tokens of a request that does not end on a pass: the first comes from the prompt's
    /// pass, and the 12 more are not a multiple of the eight rows of a pass.
    const N_ODD: usize = 13;

    /// The most ids the recall draft proposes a pass: the qwen35moe body's pass of eight rows
    /// less the token at the position.
    const RECALL_PROPOSES: u64 = 7;

    /// The context the placed refusal's load is planned at.
    const PLACED_CTX: usize = 4096;

    /// What the system message both long chats open with says, [`SYSTEM_TIMES`] over: long enough
    /// that the cut at the user message keeps the fewest ids the seat asks of one
    /// (`Body3::LEAST_RUN`), so the server cuts the prompt call there.
    const LONG_SYSTEM: &str = "You read long lists of words. Answer every question about a list \
         with one word from it, and never explain the answer.";
    /// How often the long chats' system message says [`LONG_SYSTEM`], some 25 ids: about 450, past
    /// the seat's 400.
    const SYSTEM_TIMES: usize = 18;
    /// The words the long chats' user messages cycle through: the first in this order, the
    /// second in the reverse, so the two share nothing after the system message.
    const LONG_WORDS: [&str; 16] = [
        "alpha", "river", "stone", "light", "green", "house", "water", "music", "bread", "cloud",
        "night", "table", "paper", "field", "chair", "smile",
    ];
    /// The words a long user message holds past the draft's window: one id each, about, so
    /// each chat's ids pass the window by about this many.
    const LONG_PAST: usize = 512;

    /// The two long chats every DSpark case's servers answer, sized past the reduced draft's
    /// window ([`long_chats`]).
    struct Long {
        chats: [serde_json::Value; 2],
        window: usize,
    }

    /// The long chats for a draft of `window` positions: [`LONG_SYSTEM`] repeated, then `window` +
    /// [`LONG_PAST`] words of [`LONG_WORDS`], forwards for the first and backwards for the
    /// second.
    fn long_chats(window: usize) -> Long {
        let words = |rev: bool| {
            (0..window + LONG_PAST)
                .map(|i| {
                    let k = i % LONG_WORDS.len();
                    LONG_WORDS[if rev { LONG_WORDS.len() - 1 - k } else { k }]
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let chat = |rev: bool| {
            json!([
                {"role": "system", "content": LONG_SYSTEM.repeat(SYSTEM_TIMES)},
                {"role": "user", "content": format!("{} Which word came first?", words(rev))},
            ])
        };
        Long {
            chats: [chat(false), chat(true)],
            window,
        }
    }

    /// The window of the reduced draft in `dir`, as its config states it; a draft with none is
    /// refused by name, since the long chats need one to pass.
    fn draft_window(dir: &Path) -> Result<usize, GateError> {
        let file = crate::dspark_hf::HfFile::open(dir)?;
        crate::dspark_hf::shape(dir, &file)?.window.ok_or_else(|| {
            format!(
                "the reduced draft {} states no window: the long chats pass the window it keeps",
                dir.display()
            )
            .into()
        })
    }

    /// The long chats on a server of the DSpark draft `draft` of their own under `run`, at
    /// `BLOOMERY_MTP_WIDTH=fixed` (every pass proposes, so a request's `draft_n` says whether
    /// the draft ran for it, not what the width chooser's clock chose) and `cache_prompt` on
    /// (the slot keeps what the rule lets it: the second chat shares fewer than a window, so
    /// its call starts at 0 and is cut at the mark again). Both are rendered before either is
    /// answered, then answered in order while they answer 200; the first that does not ends
    /// the run, its status and body printed: a server whose engine failed stops, and the
    /// requests after it say nothing more. The long clauses are held here.
    fn long_run(
        case: &Case,
        (run, tag): (&Path, &str),
        long: &Long,
        draft: &Arm,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let env = [("BLOOMERY_MTP_WIDTH", "fixed")];
        let (mut served, err) = spawn(case, Some(draft), run, &[], &env)?;
        let addr = served.address(&err, 3000, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let rendered_ids = long
            .chats
            .iter()
            .map(|chat| rendered(&url, chat.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        // Each answered chat's proposals.
        let mut proposed = Vec::new();
        for (i, ids) in rendered_ids.iter().enumerate() {
            let (st, text) = completion_raw(&url, ids, N, true)?;
            if st != 200 {
                println!("{tag} long {i}: HTTP {st}: {text}");
                break;
            }
            let v = json_of("/completion", st, &text)?;
            let tokens = ids_of(&v["tokens"])?;
            let n = v["timings"]["draft_n"].as_u64().unwrap_or(0);
            println!(
                "{tag} long {i}: {} ids, draft_n {n}, tokens {tokens:?}",
                ids.len()
            );
            proposed.push(n);
        }
        drop(served);
        let shared = match rendered_ids.as_slice() {
            [a, b] => a.iter().zip(b).take_while(|(x, y)| x == y).count(),
            _ => 0,
        };
        println!(
            "{tag} long: ids {:?} past a window of {}; the two share {shared}",
            rendered_ids.iter().map(Vec::len).collect::<Vec<_>>(),
            long.window
        );
        check(
            ok,
            "long_prompts_pass_the_window",
            rendered_ids.len() == 2
                && rendered_ids.iter().all(|ids| ids.len() > long.window)
                && shared > 0
                && shared < long.window,
        );
        let log = std::fs::read_to_string(&err).unwrap_or_default();
        let splits = log.lines().filter(|l| l.contains("prefill split")).count();
        println!("{tag} long: the server's log carries {splits} prefill split lines");
        // One cut call a chat that the server answered.
        check(
            ok,
            "long_prompt_is_split",
            splits > 0 && splits >= proposed.len(),
        );
        check(ok, "long_prompts_answer", proposed.len() == 2);
        check(
            ok,
            "long_draft_proposes",
            proposed.len() == 2 && proposed.iter().all(|&n| n > 0),
        );
        Ok(())
    }

    /// The smallest card budget the placed planner keeps half of `model`'s routed experts on the
    /// card at, [`PLACED_CTX`] positions in one slot: a split load, the other half on the host,
    /// where the draft's verifying load cannot follow.
    fn half_placed_budget(model: &Path) -> Result<u64, GateError> {
        let split = Split::open(model).map_err(|e| format!("open {}: {e}", model.display()))?;
        let read = |suffix: &str| {
            split
                .arch_get_u64(suffix)
                .ok_or_else(|| format!("{}: no {}", model.display(), split.arch_key(suffix)))
        };
        let want = read("block_count")? * read("expert_count")? / 2;
        let o = Open35 {
            ctx: PLACED_CTX,
            mma: true,
            ubatch: ubatch_size()?,
            kv: KvQ8::F16,
            media: false,
            weights: bloomery_levers::PassWeights::File,
        };
        let q = crate::q3place::PlaceQ3::qwen35(&split, Place::parse("cuda0")?, o)?;
        let ceiling = 2 * std::fs::metadata(model)?.len();
        let budget = q.budget_for_card_experts(PLACED_CTX, want, ceiling)?;
        println!(
            "placed budget on {}: {budget} B keeps {want} routed experts on the card",
            model.display()
        );
        Ok(budget)
    }

    /// How long a server gets to listen or to refuse, and the poll's gap.
    const WAIT: Duration = Duration::from_secs(300);
    const POLL: Duration = Duration::from_millis(100);

    /// The draft a case's second server serves.
    enum Arm {
        /// The DSpark draft in this directory, handed to the server as
        /// `BLOOMERY_DSPARK_MODEL`.
        Dspark(PathBuf),
        /// The n-gram lookup draft: no file, no weights.
        Lookup,
        /// The recall draft: no file, no weights.
        Recall,
    }

    /// A target and the DSpark draft beside it.
    struct Case {
        name: &'static str,
        model: PathBuf,
        draft: PathBuf,
    }

    /// The gate's files: the target `BLOOMERY_REF_MODEL` names, the drafts of its `dspark/`
    /// directory (the one `$BLOOMERY_DSPARK_MODEL` names, else the reduced one) and the
    /// renamed copy beside it, and the qwen3moe fixture. Under the fixture tier the target is
    /// held to a whole fixture by [`ref_model_path`], the renamed copy by [`model_arch`], and
    /// each draft and the copy is refused by name when `fixture dspark` has not written it.
    fn files() -> Result<(Vec<Case>, PathBuf, PathBuf, PathBuf), GateError> {
        let target = ref_model_path()?;
        let beside = |name: &str| target.parent().unwrap_or(Path::new(".")).join(name);
        // The reduced draft honors a caller's BLOOMERY_DSPARK_MODEL; its siblings and the
        // renamed copy are the fixture's own, beside the target's shards.
        let reduced = crate::dspark_hf::dir_or(|| Ok(beside(model::fixture::dspark::REDUCED_DIR)))?;
        let full = beside(model::fixture::dspark::FULL_DIR);
        let mismatched = beside(model::fixture::dspark::MISMATCHED_DIR);
        let renamed = beside(model::fixture::dspark::RENAMED_DIR).join(
            target
                .file_name()
                .ok_or_else(|| format!("{} names no file", target.display()))?,
        );
        for (what, dir) in [("reduced draft", &reduced), ("full draft", &full)] {
            for name in ["config.json", "model.safetensors"] {
                if !dir.join(name).is_file() {
                    return Err(format!(
                        "the {what} {} holds no {name}: `fixture dspark <fixture first shard>` \
                         writes it beside the fixture's shards",
                        dir.display()
                    )
                    .into());
                }
            }
        }
        if !mismatched.join("config.json").is_file()
            || !mismatched.join("model.safetensors").is_file()
        {
            return Err(format!(
                "the mismatched draft {} holds no HF draft; `fixture dspark <fixture first \
                 shard>` writes it beside the fixture's shards",
                mismatched.display()
            )
            .into());
        }
        if !renamed.is_file() {
            return Err(format!(
                "the renamed target copy {} is not there; `fixture dspark <fixture first shard>` \
                 writes it beside the fixture's shards",
                renamed.display()
            )
            .into());
        }
        if Tier::from_env()? == Tier::Fixture {
            model_arch(Tier::Fixture, &renamed)?;
        }
        let qwen3moe = PathBuf::from(refset::fixture::first_shard("qwen3moe")?);
        let cases = vec![
            Case {
                name: "target",
                model: target.clone(),
                draft: reduced.clone(),
            },
            Case {
                name: "renamed",
                model: renamed,
                draft: reduced.clone(),
            },
            Case {
                name: "full",
                model: target,
                draft: full,
            },
        ];
        Ok((cases, mismatched, qwen3moe, reduced))
    }

    /// The server of one arm: the seat's model and the draft the arm serves,
    /// the run's own directory, the extra arguments and the extra environment.
    /// The one setup every arm of this gate uses, so the plain and the drafted
    /// server differ by the draft alone. The whole-card seat refuses a card
    /// budget, which the fixture tier's box command exports for the gates that
    /// plan a fixture, so no arm inherits one; the placed arm sets its own. Every arm keeps its
    /// verifies on the gemvs (`BLOOMERY_QWEN35_TILE=off`), whose rows are the steps' bit for bit:
    /// the clauses hold a drafted text to the plain one's.
    fn spawn(
        case: &Case,
        arm: Option<&Arm>,
        run: &Path,
        extra: &[&str],
        env: &[(&str, &str)],
    ) -> Result<(Served, PathBuf), GateError> {
        std::fs::create_dir_all(run)?;
        let mut cmd = serve_cmd()?;
        cmd.env_remove("BLOOMERY_DRAFT")
            .env_remove("BLOOMERY_DSPARK_MODEL")
            .env_remove(bloomery_levers::CARD_BUDGET)
            .env(bloomery_levers::QWEN35_TILE, "off");
        match arm {
            Some(Arm::Dspark(dir)) => {
                cmd.env("BLOOMERY_DRAFT", "dspark");
                cmd.env("BLOOMERY_DSPARK_MODEL", dir);
            }
            Some(Arm::Lookup) => {
                cmd.env("BLOOMERY_DRAFT", "lookup");
            }
            Some(Arm::Recall) => {
                cmd.env("BLOOMERY_DRAFT", "recall");
            }
            None => {}
        }
        cmd.envs(env.iter().copied());
        let mut args = vec![
            "--model",
            "qwen3",
            "-m",
            &utf8(&case.model)?,
            "--port",
            "0",
            "--parallel",
            "1",
        ];
        args.extend_from_slice(extra);
        Ok((Served::spawn_cmd(cmd, &args, run)?, run.join("server.err")))
    }

    /// The server's stderr once it exited, or an error naming that it was still up.
    fn refusal(
        case: &Case,
        arm: Option<&Arm>,
        run: &Path,
        extra: &[&str],
        env: &[(&str, &str)],
    ) -> Result<String, GateError> {
        let (mut served, err) = spawn(case, arm, run, extra, env)?;
        let started = Instant::now();
        while started.elapsed() < WAIT {
            if let Some(_status) = served.child.try_wait()? {
                return Ok(std::fs::read_to_string(&err).unwrap_or_default());
            }
            std::thread::sleep(POLL);
        }
        let _ = served.child.kill();
        Err(format!(
            "{}: the server neither listened nor exited within {WAIT:?}; {}",
            case.name,
            std::fs::read_to_string(&err).unwrap_or_default()
        )
        .into())
    }

    fn hint(text: &str, want: &str) -> bool {
        text.contains(want)
    }

    /// What one arm answered: the ids of [`PROMPT`] and of [`REPEATS`], and of [`REPEATS`] again
    /// at [`N_ODD`] tokens.
    struct Ids {
        prompt: Vec<u32>,
        repeats: Vec<u32>,
        odd: Vec<u32>,
    }

    /// One arm's ids: the plain arm's, the drafted arm's, and the drafted arm's
    /// own evidence (its load record, its proposals and its chat answers); then,
    /// given `long` and the DSpark draft, the long chats' ([`long_run`]) on a
    /// drafted server of their own, started after the first is stopped.
    fn one(
        case: &Case,
        root: &Path,
        arm: Option<&Arm>,
        tag: &str,
        long: Option<&Long>,
        ok: &mut bool,
    ) -> Result<Ids, GateError> {
        let run = root.join(format!("{}-{tag}", case.name));
        let (mut served, err) = spawn(case, arm, &run, &[], &[])?;
        let addr = served.address(&err, 3000, POLL)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let ids = tokenized(&url, PROMPT)?;
        let answer = completion(&url, &ids, N, false)?;
        let tokens = ids_of(&answer["tokens"])?;
        println!("{tag} {} tokens {tokens:?}", case.name);
        // The prompt that repeats a phrase: the ids it answers, and the proposals the draft made
        // for it where the arm has one.
        let repeats = completion(&url, &tokenized(&url, REPEATS)?, N, false)?;
        let proposed = repeats["timings"]["draft_n"]
            .as_u64()
            .is_some_and(|n| n > 0);
        let repeat_ids = ids_of(&repeats["tokens"])?;
        println!("{tag} {} repeats {repeat_ids:?}", case.name);
        let odd = ids_of(&completion(&url, &tokenized(&url, REPEATS)?, N_ODD, false)?["tokens"])?;
        println!("{tag} {} repeats at {N_ODD} {odd:?}", case.name);
        match arm {
            Some(Arm::Dspark(_)) => {
                let log = server_log(&err, &[&record::LOAD_DRAFT])?;
                check(ok, "draft_is_loaded", log.one(&record::LOAD_DRAFT).is_ok());
                check(
                    ok,
                    "draft_proposes",
                    answer["timings"]["draft_n"].as_u64().is_some_and(|n| n > 0),
                );
                let messages = json!([{"role": "user", "content": "Name the capital of France."}]);
                let chat_ids = rendered(&url, messages.clone())?;
                let (ids_answer, v) = greedy(&url, chat_ids, N, &run, "chat-greedy", false)?;
                check(
                    ok,
                    "chat_is_the_draft_ids",
                    chat_is_those_ids(&url, &run, messages, N, (&ids_answer, &v))?,
                );
            }
            Some(Arm::Lookup) => {
                // The seat's own word for the draft it serves: the lookup's
                // row in `/props`, the one the seat that serves it names.
                let (st, body) = curl(&url("/props"), None, false)?;
                let props = json_of("/props", st, &body)?;
                check(
                    ok,
                    "lookup_is_served",
                    props["engine"]["draft"]["kind"].as_str() == Some("lookup"),
                );
                // The lookup proposes only where the text repeats an n-gram of its own: a
                // fixture's random-weight target writes none, so the file answers it.
                if tier::run_clause("lookup_proposes", Tag::FileBound)? {
                    check(ok, "lookup_proposes", proposed);
                }
            }
            Some(Arm::Recall) => {
                // The seat's own word for the draft it serves, and the most ids it proposes:
                // the body's pass of rows less the token at the position.
                let (st, body) = curl(&url("/props"), None, false)?;
                let props = json_of("/props", st, &body)?;
                let draft = &props["engine"]["draft"];
                check(
                    ok,
                    "recall_is_served",
                    draft["kind"].as_str() == Some("recall")
                        && draft["n_max"].as_u64() == Some(RECALL_PROPOSES),
                );
                // The recall draft proposes only where a tail of the text recurs: a fixture's
                // random-weight target writes none, so the file answers it.
                if tier::run_clause("recall_proposes", Tag::FileBound)? {
                    check(ok, "recall_proposes", proposed);
                }
            }
            None => {}
        }
        drop(served);
        if let (Some(l), Some(draft @ Arm::Dspark(_))) = (long, arm) {
            long_run(
                case,
                (&run.join("long"), &format!("{tag} {}", case.name)),
                l,
                draft,
                ok,
            )?;
        }
        Ok(Ids {
            prompt: tokens,
            repeats: repeat_ids,
            odd,
        })
    }

    /// A drafted arm's [`N_ODD`] ids are the plain arm's, and exactly that many.
    fn odd_is_plain(drafted: &Ids, plain: &Ids) -> bool {
        drafted.odd == plain.odd && drafted.odd.len() == N_ODD
    }

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[bloomery_gpu::arch::qwen3moe::ubatch::UBATCH_ENV])?;
        let mut args = std::env::args().skip(1);
        let mut root = None;
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--dir" => {
                    root = Some(args.next().map(PathBuf::from).ok_or("--dir needs a path")?);
                }
                other => return Err(format!("unknown argument {other:?}").into()),
            }
        }
        let root = root.ok_or("usage: gate_qwen3_dspark --dir <dir>")?;
        std::fs::create_dir_all(&root)?;
        let (cases, mismatched, qwen3moe_file, reduced) = files()?;
        let long = long_chats(draft_window(&reduced)?);
        let mut ok = true;
        let mut plains = Vec::new();
        for case in &cases {
            let plain = one(case, &root, None, "plain", None, &mut ok)?;
            let drafted = one(
                case,
                &root,
                Some(&Arm::Dspark(case.draft.clone())),
                "draft",
                Some(&long),
                &mut ok,
            )?;
            check(
                &mut ok,
                "ids_are_the_plain_ids",
                drafted.prompt == plain.prompt,
            );
            check(
                &mut ok,
                "odd_n_is_the_plain_ids",
                odd_is_plain(&drafted, &plain),
            );
            plains.push(plain);
        }
        // The lookup draft on the target: the same target, the other draft.
        let qwen = &cases[0];
        let lookup = one(qwen, &root, Some(&Arm::Lookup), "lookup", None, &mut ok)?;
        check(
            &mut ok,
            "ids_are_the_plain_ids",
            lookup.prompt == plains[0].prompt,
        );
        check(
            &mut ok,
            "odd_n_is_the_plain_ids",
            odd_is_plain(&lookup, &plains[0]),
        );
        // The recall draft on the same target: a window of the body's whole pass of rows, its
        // ids the plain run's on both prompts.
        let recall = one(qwen, &root, Some(&Arm::Recall), "recall", None, &mut ok)?;
        check(
            &mut ok,
            "ids_are_the_plain_ids",
            recall.prompt == plains[0].prompt,
        );
        check(
            &mut ok,
            "recall_repeats_are_the_plain_ids",
            recall.repeats == plains[0].repeats,
        );
        check(
            &mut ok,
            "odd_n_is_the_plain_ids",
            odd_is_plain(&recall, &plains[0]),
        );
        // The mismatched draft beside the target: the ids line of a draft written for another
        // vocabulary, refused before any weight is read.
        let wrong = Case {
            name: "mismatched",
            model: qwen.model.clone(),
            draft: mismatched,
        };
        let text = refusal(
            &wrong,
            Some(&Arm::Dspark(wrong.draft.clone())),
            &root.join("mismatched"),
            &[],
            &[],
        )?;
        check(
            &mut ok,
            "cross_target_is_refused",
            hint(&text, "ids; the target holds"),
        );
        let budget = half_placed_budget(&qwen.model)?.to_string();
        let placed_ctx = PLACED_CTX.to_string();
        let placed = refusal(
            qwen,
            Some(&Arm::Dspark(reduced.clone())),
            &root.join("placed"),
            &["--place", "a", "--ctx", &placed_ctx],
            &[(bloomery_levers::CARD_BUDGET, &budget)],
        )?;
        check(
            &mut ok,
            "placed_load_is_refused",
            hint(&placed, "BLOOMERY_DRAFT=dspark needs the whole-card load"),
        );
        let parallel = refusal(
            qwen,
            Some(&Arm::Dspark(reduced.clone())),
            &root.join("parallel"),
            &["--parallel", "2"],
            &[],
        )?;
        check(
            &mut ok,
            "parallel_two_is_refused",
            hint(&parallel, "--parallel 2 under BLOOMERY_DRAFT=dspark"),
        );
        // The qwen3moe body runs no pass of several rows: the lookup draft needs
        // one, and the DSpark draft serves a qwen35moe file.
        let qwen3moe = Case {
            name: "qwen3moe",
            model: qwen3moe_file,
            draft: PathBuf::new(),
        };
        let lookup_refused = refusal(
            &qwen3moe,
            Some(&Arm::Lookup),
            &root.join("qwen3moe-lookup"),
            &[],
            &[],
        )?;
        check(
            &mut ok,
            "qwen3moe_lookup_is_refused",
            hint(&lookup_refused, "BLOOMERY_DRAFT=lookup on a qwen3moe file"),
        );
        let recall_refused = refusal(
            &qwen3moe,
            Some(&Arm::Recall),
            &root.join("qwen3moe-recall"),
            &[],
            &[],
        )?;
        check(
            &mut ok,
            "qwen3moe_recall_is_refused",
            hint(&recall_refused, "BLOOMERY_DRAFT=recall on a qwen3moe file"),
        );
        let dspark_refused = refusal(
            &qwen3moe,
            Some(&Arm::Dspark(reduced)),
            &root.join("qwen3moe-dspark"),
            &[],
            &[],
        )?;
        check(
            &mut ok,
            "qwen3moe_dspark_is_refused",
            hint(
                &dspark_refused,
                "BLOOMERY_DRAFT=dspark: the DSpark draft serves a qwen35moe",
            ),
        );
        if ok {
            println!("PASS");
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
