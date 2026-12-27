//! `gate_hy4_serve` — the Hy4-flash seat of `bloomery-serve` against the model it serves, on the
//! hy-v4-flash file of the profile (`BLOOMERY_REF_MODEL`; the fixture under the fixture tier): the
//! seat plans and serves resident sequences, loads the file on the placed body, answers a chat
//! turn with its reasoning split at the model's tags, keeps each slot's rows apart, and reads a
//! tool call in the template's own markup.
//!
//!     gate_hy4_serve --dir <dir> [--mmproj <file>]
//!
//! `--mmproj` is the `hy_v4_flash` projector of the file's repo; without it the image clause is
//! skipped by name.
//!
//! Every server is `bloomery-serve --model hy4 -m <file> …` beside this binary,
//! `BLOOMERY_REF_MODEL` removed from its environment. Logs per server in `<dir>/<name>/`
//! (`server.err`, the answers).
//!
//! The shared clauses (`shared/serve_gate.rs`) take the seat's facts: the common hybrid seat's
//! records, the think span the description names (`hy4::spec::REASONING`), the turn end
//! as the vocabulary spells it, and the body's cut: the body takes a checkpoint of what its positions
//! write over (`bloomery_gpu_hy4::seq`) at each prompt call's start and one id before its end, so a
//! request that extends the last prompt keeps all of
//! it and answers as the same request on an empty slot does ([`serve_gate::Cut::Checkpoint`];
//! the first reply is long enough to wrap the fixture's window ring, so a restore that leaves a
//! ring or the history out answers differently or is refused by name).
//!
//! - `plan_names_the_slots`: the shared clause. The body's sequences are resident
//!   (`bloomery_gpu_hy4::Seq`), so `--parallel 2` plans two slots a slot's context wide.
//! - `load_and_listen`, `chat_answers_a_turn`, `chat_splits_the_reasoning_at_the_models_tags`,
//!   `chat_ends_at_the_turn_end`, `live_slot_keeps_the_prefix`: the shared clauses
//!   ([`serve_gate::served_with`], a think-span request: the budget closes the span).
//! - `two_slots_load`: a server at `--ctx` 2·[`CTX`] `--parallel 2` prints its `load` and
//!   `listening` records with two slots of [`CTX`] each.
//! - `slots_keep_their_own_rows`: on that server, P on a slot, then P and its answer there (every
//!   held position kept), Q on the other slot, then the whole of P's history (P, both answers)
//!   back on P's slot: it keeps every position the slot holds (the request holds the slot's
//!   whole history, so the cut keeps all of it) and answers the ids the same request answers
//!   uncached, from an empty model (the server walks its prompts as steps, `--prefill steps`, so a kept
//!   row and a re-fed one are the same bits, and both tiers judge it; a pass's batch sums differ
//!   from a step's in rounding). FAIL-first: a sequence exchange that leaves the stores in
//!   place (`Slots::swap_seq` moving the position alone) runs P's return over Q's rows and the ids
//!   differ.
//! - `a_slot_file_answers_on_the_other_slot`: on that server, the conversation of `a_conversation_comes_back`
//!   saved from its slot by the slot action and read into the other one, another prompt then on the slot it came
//!   from: a second turn and another text after its prompt each run on the slot that read the file, keep the
//!   positions the slot that wrote it kept, and answer its ids. A slot that read nothing keeps none. The
//!   logprobs' equality is printed and not held: the load's residency may move an expert between two answers.
//!   FAIL-first: `Body::swap_seq` of `crates/gpu-hy4/src/body.rs` without the exchange of `ckpt`, whose slot
//!   goes back to the other one's checkpoint or to none.
//! - `tools_request_is_answered`: on that server, a chat request that carries `tools` is a 200
//!   with a choice: the server reads the template's markup (`serve::glmxml::KvSpelling::Hy4`, or
//!   `Hy41` where the file's tag is `:opensource`), never a refusal of tool calls. FAIL-first: a
//!   server that reads no markup for the template refuses the request and the clause is red.
//! - `tool_calls_follow_the_template` (`Tag::FileBound`: the file's template teaches the markup and
//!   its model writes it): the same request answers `finish_reason` `tool_calls` with one
//!   `get_weather` call whose `city` argument is a string.
//! - `tool_call_is_parsed`: a server over a scripted engine whose every reply is the template's own
//!   call markup (`SCRIPTED_CALL`, the span closed first, as the generation prompt leaves it open)
//!   with the file's chat template, asked one tool turn, answers `finish_reason` `tool_calls` and
//!   one call `get_weather` with the arguments `{"city":"Seoul"}` (`serve_client::scripted_call`);
//!   it reads nothing a model chose to reply, so both tiers judge it. FAIL-first: a scripted engine
//!   that replies the Qwen XML call in place of the reply it is given answers no call, and the
//!   clause is red.
//! - `host_share_serves_a_turn`: at a card budget of the plan's floor (the bytes a budget of
//!   1 MiB is refused for) plus half the all-card plan's expert bytes, the plan holds experts on
//!   both the card and the host; a server at that budget loads that split (its `load` record's
//!   counts) and answers [`N`] greedy ids, so a token's routed experts run on the host leg and the
//!   card leg both and join (`bloomery_gpu_hy4::Placed`). FAIL-first: a placed load that refuses a
//!   layer with host experts never listens, and the clause is red.
//! - `the_cache_line_names_the_checkpoints_of_the_plan`: the `cache` line of the two-slot server names the host
//!   bytes the plan counts for both sequences' checkpoints. FAIL-first: a seat that takes its budget from
//!   `tiered::cache_budget`, which knows the machine's reserves alone and names 0.
//! - `lookup_serves_the_plain_ids`: a server of one slot under `BLOOMERY_DRAFT=lookup` answers
//!   [`DRAFTED_N`] greedy ids after a prompt of a repeated line, and [`SAMPLED_N`] ids of a seeded
//!   draw among [`RAISED`] after the same prompt (their `logit_bias` lifts them over every other), the
//!   ids the same server answers with the lever unset, with ids proposed for each (`timings.draft_n`),
//!   ids of the draw kept (`draft_n_accepted`) and `/props` naming the draft. A greedy turn over the
//!   draw's answer then answers the plain server's ids, as many positions of it kept: the windows'
//!   kept rows are the rows steps leave. Every proposal is verified
//!   whole (`BLOOMERY_MTP_WIDTH=fixed`), so no clock decides what runs. An expert's side of the
//!   split decides the last bits of its sum, so the servers hold one split: each at its own floor (a
//!   drafted one's holds the verify's reserve and the draft's bytes) plus the same expert bytes, their
//!   plans' `n_l` equal, with `BLOOMERY_RESIDENCY=off`. FAIL-first: a take-back that leaves the engram
//!   history or a window ring with a refused row parts the ids.
//! - `block_draft_serves_the_plain_ids`: the same under `--draft-model`, a DFly2.1 folder of seeded
//!   weights over the fixture's last sparse layer (`shared/hy4_seeded_draft.rs`), whose blocks
//!   propose one of [`RAISED`] and then the vocabulary's end id: the greedy request keeps almost none
//!   of them, the draw a share.
//! - `a_turn_after_an_accepted_end`: on the same two servers, a draw between that id and the end id
//!   whose end falls on a proposal of the block, then a greedy turn over the answer: the ids and the
//!   kept positions of the plain server, whose steps never feed an end id. FAIL-first: a seat that
//!   tells its session no end ids (`Seat::answer_ends`) keeps rows past the end, and the turn parts.
//! - `a_draft_reads_logprobs_and_a_schema`: on the same two servers the draw asked with `n_probs`, whose
//!   ids and probabilities are the plain server's with proposals kept, and a greedy answer held to a
//!   JSON schema, whose text is the plain server's with ids proposed.
//! - `a_conversation_comes_back`: on each of the drafts' servers, a prompt of a repeated line and its answer,
//!   then a second turn after them, and another text after the prompt alone. Asked while the slot holds the
//!   conversation, and again after another prompt took the slot, when the prompt cache puts it back: the second turn
//!   keeps every held position both times and the other text the prompt but its last id, the checkpoint in the middle
//!   of what the slot held, and the ids and their logprobs are the same value for value. Every drafted server
//!   answers as the undrafted one; the block draft proposes again behind the put-back. FAIL-first: the seat's
//!   `CACHE_FORMAT` as `None` keeps 0 positions; `Body::stand` of `crates/gpu-hy4/src/seq.rs` with
//!   `stands_at(n, None)` goes on with the other prompt's engram history.
//! - `a_new_conversation_keeps_the_system_prompt`: on the undrafted server, a chat under a system prompt longer
//!   than the pass's 512 rows, then another under the same one: it keeps the positions before its user's message,
//!   while the slot holds the first and again after another prompt took the slot, with the same ids and logprobs.
//!   FAIL-first: `serve::vocab::SUFFIXED_OPENINGS` empty, whose server tells the body no message and keeps 0.
//! - `a_file_answers_as_the_slot_it_saved`: on the same servers, the slot saved after the first answer by the
//!   slot action and as a cache file, each read back once another prompt wrote over the stores: the same two
//!   requests, the same kept positions and values. The server under the lookup reads the undrafted server's files too, another
//!   process, and refuses a copy of the cache file with its last byte cut off (422 `cache_corrupt`).
//!   FAIL-first: `Body::lend` without its `Spans::by_pool`, whose files hold no pooled key.
//! - `a_file_of_another_context_is_refused`: a server of half the context refuses the undrafted server's cache
//!   file by its identity, naming the context alone (409 `cache_identity_mismatch`), and its slot file by the state's
//!   own (400, both loads named), and answers after them. FAIL-first: `Body::load` naming its state by
//!   `ctx.max(4_096)` positions takes the slot file.
//! - `a_draft_with_no_expert_on_the_card`: both servers again, each at its plan's floor, where layers with
//!   no expert on the card stand (counted; every layer, unless an expert is smaller than what the floor's
//!   rounding leaves) and both servers hold one split: the plain server's greedy and drawn ids, proposals
//!   kept.
//! - `a_draft_beside_the_model_is_found`: the same with nothing named, the seeded folder under a
//!   `-DFly2.1` name beside the model's, behind the width chooser, which may turn the draft off before
//!   the draw.
//! - `a draft the seat does not run is refused by name`: two slots under either draft, the word `mtp`,
//!   `--draft-model` beside `BLOOMERY_DRAFT=lookup`, a draft whose file holds zeros, by the flag and by
//!   the word `dspark`, the word with no draft beside the model, with the draft of Hy4.1-flash beside a
//!   file whose name is Hy4-flash's, and on a card with room for the model alone. The last four with
//!   nothing named listen, run plain and say why; the pair of the names drafts under a warning where the
//!   flag names it. So do two slots with a width set for the draft, and a card where the draft leaves
//!   the step its room and the prompt pass none, `--prefill pass` or not; there a draft asked for stays and
//!   the prompt is stepped.
//! - `image_request_is_served` (with `--mmproj`): a server of one slot at [`CTX`] with the
//!   projector, undrafted and under each draft, prints the `vision_seat` and `vision` records, and a
//!   greedy chat request holding a 448 × 448 image, then one that samples, answer 200 with [`IMAGE_N`]
//!   completion tokens; the block draft proposes after the image, the lookup nothing. The prompt counts
//!   at least the image's
//!   [`IMAGE_ROWS`] rows (14 × 14 tokens and a newline row after each of the 14 grid rows). The
//!   span's rows stand in place of the pad positions' embeddings in the placed pass. Both tiers
//!   judge it: the fixture keeps the real file's width and vocabulary, so the real projector
//!   seats against it, and the clause reads no id the model chose. FAIL-first: a pass that
//!   stages one row fewer than the span holds, or a load without the pass, refuses the call by
//!   name and the clause is red; so does a stream ring the plan does not count (the tower's
//!   reserve leaves the fixture plan no ring term, and a ring sized from the card's free bytes
//!   is past the plan at the first prompt, `refuse_card_past_plan`).
//! - `a_load_with_images_holds_the_pass` (with `--mmproj`): on a card where the draft leaves the step its
//!   room and the pass none, a found draft goes and the images are answered, and one asked for is refused
//!   at start by name. FAIL-first: a load that steps its prompt under a projector listens, answers 500 to
//!   its first image and stops.
//! - `a_projector_nobody_named_leaves_the_text` (with `--mmproj`): the projector in the model's own folder
//!   and no flag that names it, on a load that steps its prompt, by `--prefill steps` and by the least card
//!   of the plain load: the server listens, refuses an image as a server of text alone does and answers the
//!   text after it. FAIL-first: a start refused for a projector its user never gave.

#[cfg(all(feature = "deepseek41", feature = "hy4"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_hy4_serve", gate::run())
}

#[cfg(not(all(feature = "deepseek41", feature = "hy4")))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_hy4_serve: build with --features deepseek41,hy4");
    std::process::ExitCode::from(64)
}

#[cfg(all(feature = "deepseek41", feature = "hy4"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "hy4"))]
#[path = "shared/hy4_seeded_draft.rs"]
mod hy4_seeded_draft;

#[cfg(all(feature = "deepseek41", feature = "hy4"))]
mod gate {
    use std::num::NonZeroUsize;
    use std::path::Path;
    use std::time::Duration;

    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        SeatGate, Served, base64, chatted, check, curl, file_template, greedy, json_of, rendered,
        scripted_call, server_log, slot_action, tokenized, tool_chat,
    };
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{GateError, ref_model_path};
    use gguf::Split;
    use model::arch::hy4::place::PlanInputs;
    use refset::arch::hy4::dfly::BESIDE;
    use serde_json::{Value, json};
    use std::path::PathBuf;

    use crate::{hy4_seeded_draft, serve_gate};

    /// A slot's positions the server is asked for.
    const CTX: u64 = 4096;
    /// The sequences of the two-slot server.
    const SLOTS: NonZeroUsize = NonZeroUsize::new(2).unwrap();

    /// A file's special tokens as its vocabulary spells them.
    struct Marks {
        /// The tag its chat template writes in every one (`gguf::arch::hy_v4_flash::TAGS`).
        tag: &'static str,
        think: [&'static str; 2],
        /// The token that closes the model's turn.
        turn_end: &'static str,
    }

    /// The marks of Tencent's files and of one converted from the Hy4.1-flash checkpoint.
    const MARKS: [Marks; 2] = [
        Marks {
            tag: ":6124c78e",
            think: ["<think:6124c78e>", "</think:6124c78e>"],
            turn_end: "<｜hy_end:6124c78e｜>",
        },
        Marks {
            tag: ":opensource",
            think: ["<think:opensource>", "</think:opensource>"],
            turn_end: "<｜hy_end:opensource｜>",
        },
    ];

    /// The call `tool_call_is_parsed` scripts, `get_weather` of Seoul in the template's markup,
    /// after the close of the span the generation prompt opens; under another file's tag, that tag
    /// stands for this one.
    const SCRIPTED_CALL: &str = "</think:6124c78e><tool_calls:6124c78e><tool_call:6124c78e>\
        get_weather<arg_key:6124c78e>city</arg_key:6124c78e><arg_value:6124c78e>Seoul\
        </arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>";

    /// Polls of a second that bound the wait for a server to listen: a cold load of the host set.
    const LISTEN_POLLS: usize = 1000;

    /// The tokens each slot clause's request answers, and the tool request's.
    const N: usize = 8;
    const TOOL_TOKENS: u64 = 192;

    /// The checked-in 448 × 448 image of the image clause, from this crate's root, and the rows
    /// its span holds: 14 × 14 tokens and a newline row after each of the 14 grid rows.
    const IMAGE: &str = "../../tools/ref/clefvis/images/free-448x448.png";
    const IMAGE_ROWS: u64 = 14 * 14 + 14;
    /// The image server's `--image-max-tokens`: above [`IMAGE_ROWS`], below the tower's default.
    const IMAGE_MAX_TOKENS: u64 = 1024;
    const _: () = assert!(IMAGE_ROWS <= IMAGE_MAX_TOKENS);
    const IMAGE_ASK: &str = "Describe this image in one short sentence.";
    /// The ids an image request is answered with, more than the widest window keeps.
    const IMAGE_N: usize = 16;
    /// How a load that takes images and has no room for the prompt pass is refused.
    const IMAGE_NEEDS_THE_PASS: &str = "--mmproj: an image needs the prompt pass";

    /// The greedy ids of the drafts' clauses, the ids of their seeded draw, and how often their prompt
    /// repeats [`P_TEXT`].
    const DRAFTED_N: usize = 256;
    const SAMPLED_N: usize = 64;
    /// The most likely ids a row of logprobs names.
    const PROBS_N: usize = 3;
    const LOOKUP_REPEATS: usize = 8;
    /// The ids the drafted draw is among, ordinary ones of the vocabulary.
    const RAISED: [u32; 4] = [1000, 1001, 1002, 1003];
    /// The ids of a greedy turn over a drafted answer.
    const TURN_N: usize = 16;
    /// The ids of each answer of `a_conversation_comes_back`: past the prompt's end by more than a window
    /// draft's rows and a pool of the sparse layers.
    const TALK_N: usize = 24;
    /// How often [`P_TEXT`] stands in the system prompt of `a_new_conversation_keeps_the_system_prompt`, and the
    /// least ids it must hold: a point stands 512 or more from the call's start.
    const SYSTEM_REPEATS: usize = 64;
    const SYSTEM_IDS: usize = 512;
    /// The undrafted server of the drafts' clauses, whose files other servers read, and the copy of its cache file
    /// with the last byte cut off.
    const UNDRAFTED: &str = "draft-off";
    const SHORT: &str = "cut-short";
    /// What a request adds to the logits of the ids it raises.
    const RAISE: f32 = 100.0;
    /// The ids of a seeded block before its end ids, and the seeds asked for an answer whose end
    /// falls on the first of those: ends at even odds fall there about once in 30.
    const BEFORE_END: usize = 3;
    const END_SEEDS: u64 = 600;

    /// The slot clause's two prompts, which share no first id.
    const P_TEXT: &str = "The capital of France is Paris, and the capital of Italy is";
    const Q_TEXT: &str = "Zebras run across the open plain while the lions watch from the";

    /// The bytes a `--plan` refusal names as the load's floor ("… of the N bytes that takes").
    fn floor_of(text: &str) -> Result<u64, GateError> {
        text.split(" bytes that takes")
            .next()
            .and_then(|head| head.rsplit(" of the ").next())
            .and_then(|n| n.trim().parse().ok())
            .ok_or_else(|| format!("the refusal names no floor: {text}").into())
    }

    /// A card budget that leaves experts on both sides, and the plan at it: its card and host
    /// experts, and the card's of each layer.
    struct Share {
        floor: u64,
        budget: u64,
        card: u64,
        host: u64,
        n_l: String,
    }

    /// The [`Share`] of a server under `beside`: its floor plus half the all-card plan's expert bytes
    /// with no draft.
    fn host_share_plan(
        c: &serve_gate::Clauses,
        dir: &Path,
        beside: Beside<'_>,
    ) -> Result<Share, GateError> {
        let (file, word, flags) = beside.parts()?;
        let word = (bloomery_levers::DRAFT, word);
        let ctx = c.ctx.to_string();
        let whole = ["--ctx", ctx.as_str()];
        let args: Vec<&str> = whole
            .into_iter()
            .chain(flags.iter().map(String::as_str))
            .collect();
        let lever = bloomery_levers::CARD_BUDGET;
        let (status, _, text) = seat(c).plan_under(
            (dir, "plan-floor"),
            &file,
            &args,
            &[(lever, Some("1M")), word],
        )?;
        if status.success() {
            return Err("a card budget of 1 MiB planned a load: the floor is not read".into());
        }
        let floor = floor_of(&text)?;
        let (status, log, text) =
            seat(c).plan_under((dir, "plan-all"), &file, &whole, &[(lever, None)])?;
        if !status.success() {
            return Err(format!("the all-card plan: {text}").into());
        }
        let all = log
            .first(&record::PLAN)?
            .ok_or("--plan printed no plan line")?;
        let budget = floor + all.u64("card_expert_bytes")? / 2;
        let budget_text = budget.to_string();
        let (status, log, text) = seat(c).plan_under(
            (dir, "plan-share"),
            &file,
            &args,
            &[(lever, Some(budget_text.as_str())), word],
        )?;
        if !status.success() {
            return Err(format!("the plan at a card budget of {budget} B: {text}").into());
        }
        let share = log
            .first(&record::PLAN)?
            .ok_or("--plan printed no plan line")?;
        println!(
            "host share (draft {:?} {flags:?}): floor {floor} B, all-card experts {} ({} B), budget {budget} B: card \
             {} host {}",
            word.1,
            all.u64("card_experts")?,
            all.u64("card_expert_bytes")?,
            share.u64("card_experts")?,
            share.u64("host_experts")?
        );
        Ok(Share {
            floor,
            budget,
            card: share.u64("card_experts")?,
            host: share.u64("host_experts")?,
            n_l: share.word("n_l")?.to_owned(),
        })
    }

    /// `host_share_serves_a_turn` (the module header).
    fn host_share_serves_a_turn(c: &serve_gate::Clauses, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let Share {
            budget, card, host, ..
        } = host_share_plan(c, dir, Beside::Nothing)?;
        let planned = card > 0 && host > 0;
        let d = dir.join("host-share");
        std::fs::create_dir_all(&d)?;
        let file = ref_model_path()?;
        let (mut cmd, mut all) = seat(c).command(&file)?;
        cmd.env(bloomery_levers::CARD_BUDGET, budget.to_string());
        let ctx = c.ctx.to_string();
        for a in ["--port", "0", "--ctx", &ctx] {
            all.push(a.to_owned());
        }
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let served = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => {
                let url = |p: &str| format!("http://{addr}{p}");
                let load = server_log(&err_log, c.kinds)?.one(c.load)?;
                let split = load.u64("card_experts")? == card && load.u64("host_experts")? == host;
                let (a, _) = greedy(&url, tokenized(&url, P_TEXT)?, N, &d, "host_share", false)?;
                println!(
                    "host share: load {:?} the plan's split {split}; answered {} ids {:?}",
                    load.line(),
                    a.tokens.len(),
                    a.tokens
                );
                split && a.tokens.len() == N
            }
            Err(e) => {
                println!("host share: the server never listened: {e}");
                false
            }
        };
        println!("host-share server stopped: {}", s.stop()?);
        check(&mut ok, "host_share_serves_a_turn", planned && served);
        Ok(ok)
    }

    /// The drafts' servers' answers (the module header): `lookup_serves_the_plain_ids` and
    /// `block_draft_serves_the_plain_ids`, with the refusals of each.
    fn drafts_serve_the_plain_ids(
        c: &serve_gate::Clauses,
        dir: &Path,
        (named, folder, end): (&Path, &Path, u32),
        tag: &str,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let block = Beside::Block(named, folder);
        let ask = Some("dspark");
        let found = beside_model(dir, folder, "Hy4.1-flash")?;
        let mut plain: Option<Answers> = None;
        let mut floors = Vec::new();
        let fixed: &[_] = &[(bloomery_levers::MTP_WIDTH, "fixed")];
        let save = dir.join("saved");
        std::fs::create_dir_all(&save)?;
        // A server keeps nothing across its stop here: what it holds is what its requests left.
        let files = [
            "--slot-save-path",
            save.to_str().ok_or("the gate's directory is not UTF-8")?,
            "--no-keep-cache",
            "--cache-ram",
            "1024",
        ];
        for (name, clause, beside, width) in [
            (UNDRAFTED, None, Beside::Nothing, &[][..]),
            (
                "lookup-on",
                Some("lookup_serves_the_plain_ids"),
                Beside::Lookup,
                fixed,
            ),
            (
                "block-on",
                Some("block_draft_serves_the_plain_ids"),
                block,
                fixed,
            ),
            (
                "block-found",
                Some("a_draft_beside_the_model_is_found"),
                Beside::Folder(&found, None),
                &[],
            ),
        ] {
            let share = host_share_plan(c, dir, beside)?;
            floors.push(share.floor);
            let (mut s, d) = start(
                c,
                (dir, name),
                beside,
                ("1", Some(share.budget)),
                (width, &files),
            )?;
            let err_log = d.join("server.err");
            let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
            let load = server_log(&err_log, c.kinds)?.one(c.load)?;
            let split = (load.u64("card_experts")?, load.u64("host_experts")?);
            let url = |p: &str| format!("http://{addr}{p}");
            let ids = tokenized(&url, &P_TEXT.repeat(LOOKUP_REPEATS))?;
            let (greedy, v) = greedy(&url, ids.clone(), DRAFTED_N, &d, name, false)?;
            let complete = |body: &Value| -> Result<Value, GateError> {
                let (st, text) = curl(&url("/completion"), Some(body), false)?;
                if st != 200 {
                    return Err(format!("{name}: /completion answered {st}: {text}").into());
                }
                Ok(serde_json::from_str(&text)?)
            };
            let sampled = complete(&draw(&ids, &RAISED, 41))?;
            let over = turn_over(&complete, &ids, &sampled, None)?;
            let short = tokenized(&url, P_TEXT)?;
            let drawn = |seed| complete(&draw(&short, &[RAISED[0], end], seed));
            let seed = match &plain {
                Some(p) => p.seed,
                None => {
                    let mut at = None;
                    for seed in 0..END_SEEDS {
                        let v = drawn(seed)?;
                        let n = tokens_of(&v)?.len();
                        let ended = v["stop_type"] == "eos";
                        if ended && n > 0 && n % (BEFORE_END + 1) == 0 {
                            at = Some(seed);
                            break;
                        }
                    }
                    at.ok_or("no seed's answer ends on a proposal of the block")?
                }
            };
            let ended = drawn(seed)?;
            let mut ask = draw(&ids, &RAISED, 41);
            ask["n_probs"] = json!(PROBS_N);
            let probs = complete(&ask)?;
            let schema = complete(&held_to_a_schema(&ids))?;
            let after_end = turn_over(&complete, &short, &ended, Some(end))?;
            let (talk, came_back, mut filed) = conversation(&url, name)?;
            let came_back = match beside {
                // The lookup waits for a prompt that starts its slot over; the block reads the prompt's tail.
                Beside::Block(..) => came_back.is_some_and(|drafted| drafted > 0),
                _ => came_back.is_some(),
            };
            if let (Beside::Lookup, Some(plain)) = (beside, &plain) {
                filed &= files_answer(&url, UNDRAFTED, &plain.talk)?;
                filed &= a_short_file_is_refused(&url, &save)?;
            }
            if clause.is_none() {
                let kept = system_prompt_is_kept(&url, tag)?;
                check(&mut ok, "a_new_conversation_keeps_the_system_prompt", kept);
            }
            let (_, props) = curl(&url("/props"), None, false)?;
            let props: Value = serde_json::from_str(&props)?;
            println!("{name} server stopped: {}", s.stop()?);
            let proposed = |v: &Value| v["timings"]["draft_n"].as_u64().unwrap_or(0);
            let got = Answers {
                split: (split, share.n_l),
                greedy: greedy.tokens,
                sampled: sampled["tokens"].clone(),
                over,
                seed,
                ended: ended["tokens"].clone(),
                after_end,
                probs: probs["completion_probabilities"].clone(),
                schema: schema["content"].clone(),
                talk,
            };
            let same_talk = plain.as_ref().is_none_or(|p| p.talk == got.talk);
            println!("{name}: the conversation is the undrafted server's {same_talk}");
            check(&mut ok, "a_conversation_comes_back", came_back && same_talk);
            check(&mut ok, "a_file_answers_as_the_slot_it_saved", filed);
            let (n, n_sampled) = (proposed(&v), proposed(&sampled));
            let draft = props["engine"]["draft"].to_string();
            println!(
                "{name}: {:?} card and host experts, a layer {}; {} greedy ids (draft_n {n}, kept {}); \
                 sampled draft_n {n_sampled}, kept {}; /props engine.draft {draft}",
                got.split.0,
                got.split.1,
                got.greedy.len(),
                v["timings"]["draft_n_accepted"],
                sampled["timings"]["draft_n_accepted"],
            );
            let whole = got.greedy.len() == DRAFTED_N
                && got.sampled.as_array().is_some_and(|a| a.len() == SAMPLED_N);
            let Some(clause) = clause else {
                let (card, host) = split;
                check(
                    &mut ok,
                    "an undrafted server proposes nothing, its experts on both sides",
                    whole && n + n_sampled == 0 && card > 0 && host > 0,
                );
                plain = Some(got);
                continue;
            };
            let plain = plain.as_ref().ok_or("the undrafted server answers first")?;
            let same = (plain.greedy == got.greedy, plain.sampled == got.sampled);
            let held = plain.split == got.split;
            println!(
                "{name}: one split of both servers {held}, the plain server's greedy and sampled ids \
                 {same:?}; the turn over the draw {:?}, plain {:?}",
                got.over, plain.over
            );
            let named = draft.contains(match beside {
                Beside::Block(..) | Beside::Folder(..) => "\"dfly\"",
                _ => "lookup",
            });
            // The chooser may close on a draft that keeps nothing before the sampled request comes.
            let kept = sampled["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
            let drafted = n > 0 && ((n_sampled > 0 && kept > 0) || width.is_empty());
            let turns = plain.over == got.over;
            check(
                &mut ok,
                clause,
                whole && held && same == (true, true) && drafted && named && turns,
            );
            if matches!(beside, Beside::Block(..)) {
                let kept = ended["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
                println!(
                    "{name}: seed {seed} ends after {:?}, {kept} proposals kept; the turn over it \
                     {:?}, plain {:?}",
                    got.ended, got.after_end, plain.after_end
                );
                check(
                    &mut ok,
                    "a_turn_after_an_accepted_end",
                    kept > 0 && plain.ended == got.ended && plain.after_end == got.after_end,
                );
                let kept = probs["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
                let rows = got.probs.as_array().map_or(0, Vec::len);
                println!(
                    "{name}: {rows} rows of logprobs, {kept} proposals kept, the plain server's {}; under the \
                     schema {} of {} proposals kept, {:?}, plain {:?}",
                    plain.probs == got.probs,
                    schema["timings"]["draft_n_accepted"],
                    proposed(&schema),
                    got.schema,
                    plain.schema
                );
                // The answer as its schema reads it: a string that holds something between its quotes.
                let held = got.schema.as_str().map(serde_json::from_str::<String>);
                let text = matches!(held, Some(Ok(t)) if !t.is_empty());
                check(
                    &mut ok,
                    "a_draft_reads_logprobs_and_a_schema",
                    rows == SAMPLED_N
                        && kept > 0
                        && plain.probs == got.probs
                        && proposed(&schema) > 0
                        && text
                        && plain.schema == got.schema,
                );
            }
        }
        let (Some(&alone), Some(&beside)) = (floors.first(), floors.get(2)) else {
            return Err("no server's floor was read".into());
        };
        let foreign = a_file_of_another_context_is_refused(c, dir, &files)?;
        check(&mut ok, "a_file_of_another_context_is_refused", foreign);
        let bare = no_expert_on_the_card(c, dir, (Beside::Nothing, alone), (block, beside))?;
        check(&mut ok, "a_draft_with_no_expert_on_the_card", bare);
        let refused =
            |name: &str, beside: Beside<'_>, slots: &str, env: &[(&str, &str)], text: &str| {
                let (mut s, d) = start(c, (dir, name), beside, (slots, None), (env, &[]))?;
                let err_log = d.join("server.err");
                let listened = s
                    .address(&err_log, LISTEN_POLLS, Duration::from_secs(1))
                    .is_ok();
                let said = std::fs::read_to_string(&err_log)?.contains(text);
                println!("{name}: listened {listened}, refused with {text:?} {said}");
                Ok::<_, GateError>(!listened && said)
            };
        let (draft, off) = (bloomery_levers::DRAFT, "draft unset draft=off");
        let mut good = refused(
            "lookup-two-slots",
            Beside::Lookup,
            "2",
            &[],
            "drafts one slot",
        )?;
        good &= refused("block-two-slots", block, "2", &[], "drafts one slot")?;
        good &= refused(
            "lookup-mtp",
            Beside::Nothing,
            "1",
            &[(draft, "mtp")],
            "BLOOMERY_DRAFT is lookup or dspark or off",
        )?;
        good &= refused(
            "block-lookup",
            block,
            "1",
            &[(draft, "lookup")],
            "a load serves one draft",
        )?;
        // The file under a name of Hy4-flash's, whose header states no release of its own.
        let of_hy4 = dir.join("Hy4-flash-00001-of-00001.gguf");
        linked(&of_hy4)?;
        if Split::open(&of_hy4)?
            .value("general.name")
            .and_then(gguf::Value::as_str)
            == Some("Hy4.1-flash")
        {
            println!("block-hy4: skipped, the header names Hy4.1-flash");
        } else {
            // A name can be wrong: named by the flag the pair drafts under a warning, and one the seat
            // comes by itself is refused where it was asked for, and else runs plain and says why.
            good &= names_its_draft(
                c,
                (dir, "block-hy4"),
                (Beside::Block(&of_hy4, folder), ("1", None)),
                ("warning: --draft-model:", "state Hy4,"),
                true,
            )?;
            let near = beside_model(dir, folder, "Hy4-flash")?;
            good &= refused(
                "asked-hy4",
                Beside::Folder(&near, ask),
                "1",
                &[],
                "state Hy4,",
            )?;
            good &= names_its_draft(
                c,
                (dir, "found-hy4"),
                (Beside::Folder(&near, None), ("1", None)),
                (off, "state Hy4,"),
                false,
            )?;
        }
        good &= refused(
            "found-nothing",
            Beside::Nothing,
            "1",
            &[(draft, "dspark")],
            "no draft lies beside the model",
        )?;
        good &= names_its_draft(
            c,
            (dir, "unset-nothing"),
            (Beside::Nothing, ("1", None)),
            (off, "Hy4.1-flash-DFly2.1 beside the model file"),
            false,
        )?;
        let unfilled = unfilled(dir, folder)?;
        good &= refused(
            "block-unfilled",
            Beside::Block(named, &unfilled),
            "1",
            &[],
            "holds a run of zeros",
        )?;
        let zeros = unfilled.join("Hy4.1-flash-00001-of-00001.gguf");
        good &= refused(
            "asked-unfilled",
            Beside::Folder(&zeros, ask),
            "1",
            &[],
            "holds a run of zeros",
        )?;
        good &= names_its_draft(
            c,
            (dir, "found-unfilled"),
            (Beside::Folder(&zeros, None), ("1", None)),
            (off, "holds a run of zeros"),
            false,
        )?;
        // A card with room for the plain load and none for the draft beside it.
        let (Some(&alone), Some(&drafted)) = (floors.first(), floors.last()) else {
            return Err("no server's floor was read".into());
        };
        let half = (alone + drafted) / 2;
        let tight = half.to_string();
        good &= drafted > alone
            && refused(
                "asked-tight",
                Beside::Folder(&found, ask),
                "1",
                &[(bloomery_levers::CARD_BUDGET, &tight)],
                "this load fits without the block draft",
            )?
            && names_its_draft(
                c,
                (dir, "found-tight"),
                (Beside::Folder(&found, None), ("1", Some(half))),
                (off, "reserve is refused"),
                false,
            )?;
        good &= names_its_draft(
            c,
            (dir, "found-two-slots"),
            (Beside::Folder(&found, None), ("2", None)),
            (off, "--parallel 2"),
            false,
        )?;
        // At the drafted plan's floor the step fits and the prompt pass does not: a found draft gives its room to the pass,
        // and one asked for keeps it.
        let at_floor = ("1", Some(drafted));
        good &= names_its_draft(
            c,
            (dir, "found-pass"),
            (Beside::Folder(&found, None), at_floor),
            (off, "holds no prompt pass"),
            false,
        )?;
        // `--prefill pass` refuses a plan with no pass, and a found draft is no reason for one.
        good &= names_its_draft(
            c,
            (dir, "found-asked-pass"),
            (Beside::Folder(&found, None), at_floor),
            (off, "--prefill pass"),
            false,
        )?;
        good &= names_its_draft(
            c,
            (dir, "asked-pass"),
            (Beside::Folder(&found, ask), at_floor),
            ("prompt steps:", ""),
            true,
        )?;
        check(
            &mut ok,
            "a draft the seat does not run is refused by name",
            good,
        );
        Ok(ok)
    }

    /// Whether a server with `beside`, at its `--parallel` and a card budget where one is given, listens, prints a line that starts as `line.0` and holds
    /// `line.1`, and names the block draft in `/props` exactly where it `drafts`.
    fn names_its_draft(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        (beside, size): (Beside<'_>, (&str, Option<u64>)),
        line: (&str, &str),
        drafts: bool,
    ) -> Result<bool, GateError> {
        // A width no draft is left to use stops a found draft's server no more than the draft does.
        let width: &[_] = &[(bloomery_levers::MTP_WIDTH, "fixed")];
        let (env, args): (&[(&str, &str)], &[&str]) = match name {
            "found-two-slots" => (width, &[]),
            "found-asked-pass" => (&[], &["--prefill", "pass"]),
            _ => (&[], &[]),
        };
        let (mut s, d) = start(c, (dir, name), beside, size, (env, args))?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("{name}: the server never listened: {e}");
                return Ok(false);
            }
        };
        let (_, props) = curl(&format!("http://{addr}/props"), None, false)?;
        let props: Value = serde_json::from_str(&props)?;
        let log = std::fs::read_to_string(&err_log)?;
        let why = log.lines().find(|l| l.starts_with(line.0));
        let draft = props["engine"]["draft"].to_string();
        println!(
            "{name} server stopped: {}; {why:?}; /props engine.draft {draft}",
            s.stop()?
        );
        Ok(why.is_some_and(|l| l.contains(line.1)) && draft.contains("dfly") == drafts)
    }

    /// The draft of `folder` in a folder of its own beside a link to the gate's file, its tensors'
    /// bytes all zero, as a download that made the file whole first leaves them.
    fn unfilled(dir: &Path, folder: &Path) -> Result<PathBuf, GateError> {
        let to = dir.join("unfilled");
        std::fs::create_dir_all(&to)?;
        std::fs::copy(folder.join("config.json"), to.join("config.json"))?;
        let mut bytes = std::fs::read(folder.join("model.safetensors"))?;
        let header = bytes.first_chunk::<8>().ok_or("a file with no header")?;
        let data = 8 + usize::try_from(u64::from_le_bytes(*header))?;
        bytes
            .get_mut(data..)
            .ok_or("a header past its file")?
            .fill(0);
        // The released checkpoint's file name, by which the search knows a folder.
        std::fs::write(to.join(BESIDE.file), bytes)?;
        linked(&to.join("Hy4.1-flash-00001-of-00001.gguf"))?;
        Ok(to)
    }

    /// What a server answered, and the split its load held.
    struct Answers {
        split: ((u64, u64), String),
        greedy: Vec<u32>,
        sampled: Value,
        /// The greedy turn over the draw's answer.
        over: Turn,
        /// The draw that ends on a proposal of the block, by its seed, and the turn over it.
        seed: u64,
        ended: Value,
        after_end: Turn,
        /// The draw's rows of logprobs, and the text held to a schema.
        probs: Value,
        schema: Value,
        /// The conversation of `a_conversation_comes_back`.
        talk: Talk,
    }

    /// A greedy answer of [`TALK_N`] ids, the longest held prefix kept: the slot it ran on, the positions kept,
    /// the ids, each with its [`PROBS_N`] best logprobs, and the ids a draft proposed.
    struct Said {
        slot: u64,
        kept: u64,
        ids: Vec<u32>,
        probs: Value,
        drafted: u64,
    }

    fn say(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<Said, GateError> {
        let ask = json!({
            "prompt": ids, "n_predict": TALK_N, "temperature": 0.0, "return_tokens": true,
            "cache_prompt": true, "n_probs": PROBS_N,
        });
        let (status, text) = curl(&url("/completion"), Some(&ask), false)?;
        let v = json_of("/completion", status, &text)?;
        Ok(Said {
            slot: serve_gate::slot_of(&v)?,
            kept: v["timings"]["cache_n"]
                .as_u64()
                .ok_or("no `timings.cache_n`")?,
            ids: tokens_of(&v)?,
            probs: v["completion_probabilities"].clone(),
            drafted: v["timings"]["draft_n"].as_u64().unwrap_or(0),
        })
    }

    /// The two requests that go on from one conversation's first answer, a second turn after it and another
    /// text after its prompt, the prompt that takes the slot between, and what the slot that made the
    /// conversation answered: the positions kept and the logprobs.
    #[derive(PartialEq)]
    struct Talk {
        asks: [Vec<u32>; 2],
        between: Vec<u32>,
        live: [(u64, Value); 2],
    }

    impl Talk {
        /// Whether `said`, the answers to both requests after the state was put back by `way`, are the live
        /// slot's.
        fn is(&self, way: &str, said: [&Said; 2]) -> bool {
            let mut all = true;
            for (what, live, said) in [
                ("the second turn", &self.live[0], said[0]),
                ("another text after the prompt", &self.live[1], said[1]),
            ] {
                let same =
                    live.1.as_array().is_some_and(|rows| !rows.is_empty()) && live.1 == said.probs;
                println!(
                    "{way}: {what} kept {} positions, {} on the live slot; the same ids and logprobs {same}; \
                     draft_n {}",
                    said.kept, live.0, said.drafted
                );
                all &= same && said.kept == live.0;
            }
            all
        }
    }

    /// A POST of the cache routes, printed: its status and its JSON.
    fn cache_route(
        url: &dyn Fn(&str) -> String,
        route: &str,
        body: &Value,
    ) -> Result<(u16, Value), GateError> {
        let (status, text) = curl(&url(route), Some(body), false)?;
        println!("{route} {body}: HTTP {status}: {text}");
        Ok((status, serde_json::from_str(&text).unwrap_or(Value::Null)))
    }

    /// The server at `url` holding no sequence, in its slot or its prompt cache.
    fn emptied(url: &dyn Fn(&str) -> String) -> Result<(), GateError> {
        let (status, said) =
            cache_route(url, "/cache/clear", &json!({ "all": true, "pinned": true }))?;
        if status != 200 {
            return Err(format!("the server was not emptied: HTTP {status}: {said}").into());
        }
        Ok(())
    }

    /// A conversation on the slot that made it: the prompt `first`, the two requests that go on from its answer,
    /// `other`, a prompt that shares no first id with it, the positions the slot holds after the first answer,
    /// and what the slot said to both requests.
    struct Live {
        first: Vec<u32>,
        other: Vec<u32>,
        asks: [Vec<u32>; 2],
        held: u64,
        said: [Said; 2],
    }

    /// The conversation of `a_conversation_comes_back` on the server at `url`, emptied first, and whether its
    /// slot kept what it held. The slot holds the second request's answer at the end.
    fn live(url: &dyn Fn(&str) -> String, name: &str) -> Result<(Live, bool), GateError> {
        let first = tokenized(url, &P_TEXT.repeat(LOOKUP_REPEATS))?;
        let other = tokenized(url, &Q_TEXT.repeat(LOOKUP_REPEATS))?;
        emptied(url)?;
        let opened = say(url, &first)?;
        let on = [&first[..], &opened.ids[..], &first[..]].concat();
        let another = [&first[..], &other[..]].concat();
        // The last id of an answer is the next request's to feed.
        let fed = opened.ids.len().checked_sub(1);
        let held = (first.len() + fed.ok_or("the first answer holds no id")?) as u64;
        let live_on = say(url, &on)?;
        emptied(url)?;
        say(url, &first)?;
        let live_another = say(url, &another)?;
        let kept = (opened.kept, live_on.kept, live_another.kept);
        let want = (0, held, first.len() as u64 - 1);
        println!(
            "{name}: a prompt of {} ids and an answer of {}; the live slot kept {kept:?} of the prompt, of a \
             second turn and of another text after the prompt, want {want:?}",
            first.len(),
            opened.ids.len()
        );
        let good = opened.ids.len() == TALK_N && kept == want;
        let live = Live {
            first,
            other,
            asks: [on, another],
            held,
            said: [live_on, live_another],
        };
        Ok((live, good))
    }

    /// `a_conversation_comes_back` and `a_file_answers_as_the_slot_it_saved` (the module header) on the
    /// server at `url`, whose files take the name `name`: the conversation, the ids a draft proposed for the
    /// second turn behind the put-back where the first clause holds, and whether the second does.
    fn conversation(
        url: &dyn Fn(&str) -> String,
        name: &str,
    ) -> Result<(Talk, Option<u64>, bool), GateError> {
        let (made, live) = live(url, name)?;
        let Live {
            first,
            other,
            asks,
            held,
            said,
        } = made;
        let talk = Talk {
            asks,
            between: other,
            live: said.map(|said| (said.kept, said.probs)),
        };

        let mut back = Vec::new();
        for ask in &talk.asks {
            emptied(url)?;
            say(url, &first)?;
            let between = say(url, &talk.between)?;
            if between.kept != 0 {
                return Err(format!("the prompt between kept {} positions", between.kept).into());
            }
            back.push(say(url, ask)?);
        }
        let way = format!("{name}: after another prompt");
        let came_back = live && talk.is(&way, [&back[0], &back[1]]);

        emptied(url)?;
        say(url, &first)?;
        let file = json!({ "filename": format!("{name}.bin") });
        let (slot, saved) = slot_action(url, 0, "save", &file)?;
        let body = json!({ "file": name, "slot": 0, "name": name, "overwrite": true });
        let (cache, _) = cache_route(url, "/cache/save", &body)?;
        let filed = (slot, cache) == (200, 200)
            && saved["n_saved"].as_u64() == Some(held)
            && files_answer(url, name, &talk)?;
        Ok((talk, came_back.then_some(back[0].drafted), filed))
    }

    /// Whether the slot file and the cache file `name`, each read into the server at `url` once another prompt
    /// wrote over its stores, go on as the slot they were saved from.
    fn files_answer(
        url: &dyn Fn(&str) -> String,
        name: &str,
        talk: &Talk,
    ) -> Result<bool, GateError> {
        let mut all = true;
        for way in ["the slot file", "the cache file"] {
            let mut said = Vec::new();
            for ask in &talk.asks {
                emptied(url)?;
                say(url, &talk.between)?;
                let (status, _) = if way == "the slot file" {
                    let file = json!({ "filename": format!("{name}.bin") });
                    slot_action(url, 0, "restore", &file)?
                } else {
                    cache_route(url, "/cache/load", &json!({ "file": name }))?
                };
                all &= status == 200;
                said.push(say(url, ask)?);
            }
            all &= talk.is(&format!("{way} {name}"), [&said[0], &said[1]]);
        }
        Ok(all)
    }

    /// `a_new_conversation_keeps_the_system_prompt` (the module header) on the server at `url`, `tag` what the
    /// template writes into every special token.
    fn system_prompt_is_kept(url: &dyn Fn(&str) -> String, tag: &str) -> Result<bool, GateError> {
        let opening = tokenized(url, &format!("<｜hy_start{tag}｜>user<｜hy_middle{tag}｜>"))?;
        let system = P_TEXT.repeat(SYSTEM_REPEATS);
        let chat = |user: &str| -> Result<(Vec<u32>, usize), GateError> {
            let messages = json!([
                { "role": "system", "content": system },
                { "role": "user", "content": user },
            ]);
            let ids = rendered(url, messages)?;
            let at = ids
                .windows(opening.len().max(1))
                .position(|w| w == opening)
                .ok_or("the template opens no user's message so")?;
            Ok((ids, at))
        };
        let ((first, at), (second, same)) = (chat(P_TEXT)?, chat(Q_TEXT)?);
        emptied(url)?;
        say(url, &first)?;
        let live = say(url, &second)?;
        emptied(url)?;
        say(url, &first)?;
        say(url, &tokenized(url, &Q_TEXT.repeat(LOOKUP_REPEATS))?)?;
        let back = say(url, &second)?;
        let rows = live.probs.as_array().map_or(0, Vec::len);
        println!(
            "a system prompt of {at} ids: another conversation under it kept {} positions, {} after another \
             prompt; {rows} rows of logprobs, the same {}",
            live.kept,
            back.kept,
            live.probs == back.probs
        );
        Ok(at == same
            && at >= SYSTEM_IDS
            && (live.kept, back.kept) == (at as u64, at as u64)
            && rows > 0
            && live.probs == back.probs)
    }

    /// Whether the server at `url` refuses the undrafted server's cache file in `save` with its last byte cut
    /// off, by name.
    fn a_short_file_is_refused(
        url: &dyn Fn(&str) -> String,
        save: &Path,
    ) -> Result<bool, GateError> {
        let whole = std::fs::read(save.join(format!("{UNDRAFTED}.bcache")))?;
        let (_, short) = whole.split_last().ok_or("a cache file of no byte")?;
        std::fs::write(save.join(format!("{SHORT}.bcache")), short)?;
        let (status, said) = cache_route(url, "/cache/load", &json!({ "file": SHORT }))?;
        Ok(status == 422 && said["error"]["type"] == "cache_corrupt")
    }

    /// `a_file_of_another_context_is_refused` (the module header): a server of half the context over the
    /// folder that `files` names.
    fn a_file_of_another_context_is_refused(
        c: &serve_gate::Clauses,
        dir: &Path,
        files: &[&str],
    ) -> Result<bool, GateError> {
        let half = serve_gate::Clauses {
            ctx: c.ctx / 2,
            cut: serve_gate::Cut::Checkpoint,
            ..*c
        };
        let name = "half-context";
        let (mut s, d) = start(
            &half,
            (dir, name),
            Beside::Nothing,
            ("1", None),
            (&[], files),
        )?;
        let err_log = d.join("server.err");
        let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
        let url = |p: &str| format!("http://{addr}{p}");
        let (cache, said) = cache_route(&url, "/cache/load", &json!({ "file": UNDRAFTED }))?;
        let error = &said["error"];
        let fields: Vec<&str> = error["differs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|d| d["field"].as_str())
            .collect();
        let by_identity =
            cache == 409 && error["type"] == "cache_identity_mismatch" && fields == ["ctx"];
        let file = json!({ "filename": format!("{UNDRAFTED}.bin") });
        let (slot, said) = slot_action(&url, 0, "restore", &file)?;
        let why = said["error"]["message"].as_str().unwrap_or_default();
        let by_state = slot == 400 && why.contains("positions put back on");
        let after = say(&url, &tokenized(&url, P_TEXT)?)?;
        println!(
            "{name} server stopped: {}; the cache file refused by {fields:?} {by_identity}, the slot file by its \
             state {by_state}; then {} ids, {} positions kept",
            s.stop()?,
            after.ids.len(),
            after.kept
        );
        Ok(by_identity && by_state && after.ids.len() == TALK_N && after.kept == 0)
    }

    /// `a_draft_with_no_expert_on_the_card` (the module header): each server at its own floor. The plan
    /// hands what the floor's rounding leaves to the experts one at a time, each to the layer that holds
    /// the fewest, so a file of small experts holds a few there and the other layers none.
    fn no_expert_on_the_card(
        c: &serve_gate::Clauses,
        dir: &Path,
        plain: (Beside<'_>, u64),
        block: (Beside<'_>, u64),
    ) -> Result<bool, GateError> {
        let fixed: &[_] = &[(bloomery_levers::MTP_WIDTH, "fixed")];
        let mut answers = Vec::new();
        let a_layer = Split::open(ref_model_path()?)?
            .arch_get_u64("expert_count")
            .filter(|&n| n > 0)
            .ok_or("the file names no expert_count")?;
        // The width is a draft's: a server with none refuses the word.
        for (name, (beside, floor), env) in
            [("bare-off", plain, &[][..]), ("bare-block", block, fixed)]
        {
            let (mut s, d) = start(c, (dir, name), beside, ("1", Some(floor)), (env, &[]))?;
            let err_log = d.join("server.err");
            let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
            let log = server_log(&err_log, c.kinds)?;
            let plan = log
                .first(&record::PLAN)?
                .ok_or("the load printed no plan line")?;
            let load = log.one(c.load)?;
            let (card, host) = (load.u64("card_experts")?, load.u64("host_experts")?);
            // The plan line counts the layers that hold an expert on the card, none on a load with no card expert.
            let (n_l, holding) = (plan.word("n_l")?.to_owned(), plan.u64("n_l_layers")?);
            let layers = (card + host) / a_layer;
            let bare = layers.saturating_sub(holding);
            let url = |p: &str| format!("http://{addr}{p}");
            let ids = tokenized(&url, &P_TEXT.repeat(LOOKUP_REPEATS))?;
            let (greedy, v) = greedy(&url, ids.clone(), DRAFTED_N, &d, name, false)?;
            let (st, text) = curl(&url("/completion"), Some(&draw(&ids, &RAISED, 41)), false)?;
            let sampled: Value = serde_json::from_str(&text)?;
            println!("{name} server stopped: {}", s.stop()?);
            let kept = sampled["timings"]["draft_n_accepted"].as_u64().unwrap_or(0);
            println!(
                "{name}: {card} card experts, a layer {n_l}: {bare} of {layers} layers hold none; HTTP {st}; draft_n \
                 {} and {}, kept {kept} of the draw",
                v["timings"]["draft_n"], sampled["timings"]["draft_n"]
            );
            answers.push((
                greedy.tokens,
                sampled["tokens"].clone(),
                (card, n_l, bare),
                kept,
            ));
        }
        let [off, on] = answers.as_slice() else {
            return Ok(false);
        };
        let whole =
            off.0.len() == DRAFTED_N && off.1.as_array().is_some_and(|a| a.len() == SAMPLED_N);
        println!(
            "bare-block: one split of both servers {}, the plain server's ids {:?}",
            off.2 == on.2,
            (off.0 == on.0, off.1 == on.1)
        );
        Ok(whole && (&off.0, &off.1, &off.2) == (&on.0, &on.1, &on.2) && on.2.2 > 0 && on.3 > 0)
    }

    /// A greedy answer after `ids` that is a JSON string of at most 40 characters.
    fn held_to_a_schema(ids: &[u32]) -> Value {
        json!({
            "prompt": ids, "n_predict": SAMPLED_N, "temperature": 0.0, "cache_prompt": false,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "held", "schema": {"type": "string", "maxLength": 40},
            }},
        })
    }

    /// A turn's greedy ids and the positions of its prompt the slot kept.
    type Turn = (Vec<u32>, u64);

    /// A seeded draw among `raised` after `ids`, from an empty slot: `top_k` leaves nothing else,
    /// and the temperature flattens what the model holds between them.
    fn draw(ids: &[u32], raised: &[u32], seed: u64) -> Value {
        let bias: serde_json::Map<String, Value> = raised
            .iter()
            .map(|id| (id.to_string(), json!(RAISE)))
            .collect();
        json!({
            "prompt": ids, "n_predict": SAMPLED_N, "temperature": 10.0, "top_k": raised.len(),
            "logit_bias": bias, "seed": seed, "return_tokens": true, "cache_prompt": false,
        })
    }

    /// The ids of a `/completion` answer.
    fn tokens_of(v: &Value) -> Result<Vec<u32>, GateError> {
        let all = v["tokens"].as_array().ok_or("the answer has no `tokens`")?;
        let id = |t: &Value| t.as_u64().and_then(|t| u32::try_from(t).ok());
        Ok(all
            .iter()
            .map(|t| id(t).ok_or("an answer's id is no u32"))
            .collect::<Result<_, _>>()?)
    }

    /// The greedy turn whose prompt is `ids`, the `answer`, `end` where it stopped on one, and a
    /// line of its own, on the slot that answered.
    fn turn_over(
        complete: &dyn Fn(&Value) -> Result<Value, GateError>,
        ids: &[u32],
        answer: &Value,
        end: Option<u32>,
    ) -> Result<Turn, GateError> {
        let mut prompt = ids.to_vec();
        prompt.extend(tokens_of(answer)?);
        prompt.extend(end);
        prompt.extend(ids);
        let v = complete(&json!({
            "prompt": prompt, "n_predict": TURN_N, "temperature": 0.0, "return_tokens": true,
            "cache_prompt": true,
        }))?;
        let kept = v["timings"]["cache_n"]
            .as_u64()
            .ok_or("no `timings.cache_n`")?;
        Ok((tokens_of(&v)?, kept))
    }

    /// The draft beside a server's target.
    #[derive(Clone, Copy)]
    enum Beside<'a> {
        Nothing,
        Lookup,
        /// A DFly2.1 folder beside the target under a name that states the draft's release.
        Block(&'a Path, &'a Path),
        /// The target by a path whose neighbours hold a DFly2.1 folder, `BLOOMERY_DRAFT`'s word and
        /// no flag.
        Folder(&'a Path, Option<&'static str>),
    }

    impl Beside<'_> {
        /// The file, `BLOOMERY_DRAFT`'s word and the flags.
        fn parts(self) -> Result<(PathBuf, Option<&'static str>, Vec<String>), GateError> {
            Ok(match self {
                Beside::Nothing => (ref_model_path()?, None, Vec::new()),
                Beside::Lookup => (ref_model_path()?, Some("lookup"), Vec::new()),
                Beside::Folder(file, word) => (file.to_path_buf(), word, Vec::new()),
                Beside::Block(file, folder) => {
                    let folder = folder.to_str().ok_or("the draft's folder is not UTF-8")?;
                    let flags = vec!["--draft-model".to_owned(), folder.to_owned()];
                    (file.to_path_buf(), None, flags)
                }
            })
        }
    }

    /// The gate's file under a name of `model`'s, in a folder whose neighbour is the draft of `folder`.
    fn beside_model(dir: &Path, folder: &Path, model: &str) -> Result<PathBuf, GateError> {
        let near = dir.join("near");
        let at = near.join(format!("{model}-GGUF"));
        std::fs::create_dir_all(&at)?;
        let draft = near.join(format!("Hy4.1-flash{}", BESIDE.end));
        if draft.symlink_metadata().is_err() {
            std::os::unix::fs::symlink(std::fs::canonicalize(folder)?, draft)?;
        }
        let file = at.join(format!("{model}-00001-of-00001.gguf"));
        linked(&file)?;
        Ok(file)
    }

    /// The gate's file by another name.
    fn linked(to: &Path) -> Result<(), GateError> {
        if to.symlink_metadata().is_ok() {
            std::fs::remove_file(to)?;
        }
        Ok(std::os::unix::fs::symlink(
            std::fs::canonicalize(ref_model_path()?)?,
            to,
        )?)
    }

    /// A server of `slots` slots under `beside`, no expert moving, at a card budget, the environment
    /// `env` and the flags `args` over that, its logs in `<dir>/<name>/`.
    fn start(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        beside: Beside<'_>,
        (slots, budget): (&str, Option<u64>),
        (env, args): (&[(&str, &str)], &[&str]),
    ) -> Result<(Served, PathBuf), GateError> {
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        let (file, word, flags) = beside.parts()?;
        let (mut cmd, mut all) = seat(c).command(&file)?;
        cmd.env(bloomery_levers::RESIDENCY, "off");
        if let Some(budget) = budget {
            cmd.env(bloomery_levers::CARD_BUDGET, budget.to_string());
        }
        if let Some(word) = word {
            cmd.env(bloomery_levers::DRAFT, word);
        }
        for &(k, v) in env {
            cmd.env(k, v);
        }
        all.extend(flags);
        let ctx = c.ctx.to_string();
        let own = ["--port", "0", "--ctx", &ctx, "--parallel", slots];
        all.extend(own.iter().chain(args).map(|&a| a.to_owned()));
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        Ok((Served::spawn_cmd(cmd, &all, &d)?, d))
    }

    /// `image_request_is_served` (the module header): a server with `mmproj` under each draft, one
    /// greedy image request and one that samples; then the card where the draft leaves the pass no
    /// room.
    fn image_request_is_served(
        c: &serve_gate::Clauses,
        dir: &Path,
        mmproj: &Path,
        (named, folder): (&Path, &Path),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let m = mmproj.to_str().ok_or("the --mmproj path is not UTF-8")?;
        // The tower's scratch at its 4,096-token default passes the fixture seat's card budget; the clause's
        // image is [`IMAGE_ROWS`] rows, so the cap that still holds it keeps the plan inside the budget.
        let cap = IMAGE_MAX_TOKENS.to_string();
        let args = ["--mmproj", m, "--image-max-tokens", &cap];
        let block = Beside::Block(named, folder);
        // The least card the draft, the projector and the step take: there the pass has no room.
        let (file, _, flags) = block.parts()?;
        let ctx = c.ctx.to_string();
        let mut all = vec!["--ctx", ctx.as_str()];
        all.extend(flags.iter().map(String::as_str));
        all.extend(args);
        let least = [(bloomery_levers::CARD_BUDGET, Some("1M"))];
        let (status, _, text) = seat(c).plan_under((dir, "plan-image"), &file, &all, &least)?;
        if status.success() {
            return Err("a card budget of 1 MiB planned a load: the floor is not read".into());
        }
        let floor = floor_of(&text)?;
        let (alone, pass) = image_answers(c, (dir, "image"), (Beside::Nothing, None), &args)?;
        let mut served = alone;
        served &= image_answers(c, (dir, "image-lookup"), (Beside::Lookup, None), &args)?.0;
        // Room for the draft and, beside it, the pass the undrafted server ran.
        let both = floor + pass.ok_or("the undrafted server printed no prompt pass")?;
        served &= image_answers(c, (dir, "image-block"), (block, Some(both)), &args)?.0;
        check(&mut ok, "image_request_is_served", served);
        let found = Beside::Folder(&beside_model(dir, folder, "Hy4.1-flash")?, None);
        let gave = image_answers(c, (dir, "image-found"), (found, Some(floor)), &args)?.0;
        let (mut s, d) = start(
            c,
            (dir, "image-asked"),
            block,
            ("1", Some(floor)),
            (&[], &args),
        )?;
        let err_log = d.join("server.err");
        let listened = s
            .address(&err_log, LISTEN_POLLS, Duration::from_secs(1))
            .is_ok();
        let said = std::fs::read_to_string(&err_log)?.contains(IMAGE_NEEDS_THE_PASS);
        println!("image-asked: listened {listened}, refused with {IMAGE_NEEDS_THE_PASS:?} {said}");
        check(
            &mut ok,
            "a_load_with_images_holds_the_pass",
            gave && !listened && said,
        );
        // The projector in the model's own folder, named by no flag, on a load that steps its prompt as asked and on the
        // least card of the plain load.
        let at = dir.join("eyes");
        std::fs::create_dir_all(&at)?;
        let file = at.join("Hy4.1-flash-00001-of-00001.gguf");
        linked(&file)?;
        let eye = at.join("mmproj.gguf");
        if eye.symlink_metadata().is_err() {
            std::os::unix::fs::symlink(std::fs::canonicalize(mmproj)?, &eye)?;
        }
        let all = ["--no-mmproj", "--ctx", ctx.as_str()];
        let (status, _, text) = seat(c).plan_under((dir, "plan-plain"), &file, &all, &least)?;
        if status.success() {
            return Err("a card budget of 1 MiB planned a load: the floor is not read".into());
        }
        let alone = floor_of(&text)?;
        let mut text_on = true;
        for (name, budget, args) in [
            ("eyes-steps", None, &["--prefill", "steps"][..]),
            ("eyes-tight", Some(alone), &[]),
        ] {
            text_on &= steps_without_images(c, (dir, name), (&file, budget), args)?;
        }
        check(&mut ok, "a_projector_nobody_named_leaves_the_text", text_on);
        Ok(ok)
    }

    /// Whether the server `name` of `file`, a projector beside it, steps its prompt, answers an image
    /// request 400 as a server of text alone does, and a text request after it.
    fn steps_without_images(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        (file, budget): (&Path, Option<u64>),
        args: &[&str],
    ) -> Result<bool, GateError> {
        let beside = Beside::Folder(file, None);
        let (mut s, d) = start(c, (dir, name), beside, ("1", budget), (&[], args))?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("{name}: the server never listened: {e}");
                return Ok(false);
            }
        };
        let url = format!("http://{addr}/v1/chat/completions");
        let image = json!({"max_tokens": 2, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}]});
        let (refused, said) = curl(&url, Some(&image), false)?;
        let words = json!({"max_tokens": 2, "messages": [{"role": "user", "content": IMAGE_ASK}]});
        let (answered, _) = curl(&url, Some(&words), false)?;
        let steps = std::fs::read_to_string(&err_log)?.contains("prompt steps: ");
        println!(
            "{name} server stopped: {}; steps its prompt {steps}; the image: HTTP {refused} {said}; the text after \
             it: HTTP {answered}",
            s.stop()?
        );
        Ok(steps && refused == 400 && said.contains("reads text only") && answered == 200)
    }

    /// Whether the server `name` under `beside` with `args`' projector, at a card budget where one is
    /// given, answers a greedy image request and one that samples, proposing exactly where its draft
    /// reads what the prompt's pass left; and the card bytes of the pass its plan holds.
    fn image_answers(
        c: &serve_gate::Clauses,
        (dir, name): (&Path, &str),
        (beside, budget): (Beside<'_>, Option<u64>),
        args: &[&str],
    ) -> Result<(bool, Option<u64>), GateError> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(IMAGE);
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut ask = json!({
            "messages": [{ "role": "user", "content": [
                { "type": "image_url", "image_url": {
                    "url": format!("data:image/png;base64,{}", base64(&bytes)) } },
                { "type": "text", "text": IMAGE_ASK },
            ] }],
            "temperature": 0, "max_tokens": IMAGE_N, "cache_prompt": false,
        });
        let (mut s, d) = start(c, (dir, name), beside, ("1", budget), (&[], args))?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!(
                    "{name}: the server never listened: {e}; stopped: {}",
                    s.stop()?
                );
                return Ok((false, None));
            }
        };
        let url = format!("http://{addr}/v1/chat/completions");
        let log = server_log(&err_log, c.kinds)?;
        let pass = match log.first(&record::PROMPT_PASS)? {
            Some(p) => Some(p.u64("reserve")?),
            None => None,
        };
        let records =
            log.first(&record::VISION)?.is_some() && log.first(&record::VISION_SEAT)?.is_some();
        let mut served = records;
        for temperature in [0.0, 0.9] {
            ask["temperature"] = json!(temperature);
            let (st, text) = curl(&url, Some(&ask), false)?;
            let reply: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            let prompt = reply["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
            let completion = reply["usage"]["completion_tokens"].as_u64().unwrap_or(0);
            let proposed = reply["timings"]["draft_n"].as_u64().unwrap_or(0);
            // The lookup reads the prompt's ids, which an image has none of; the block reads what
            // the prompt's pass left.
            let drafts = matches!(beside, Beside::Block(..)) == (proposed > 0);
            let good = st == 200 && prompt >= IMAGE_ROWS && completion > 1 && drafts;
            println!(
                "{name} at temperature {temperature}: HTTP {st}, prompt tokens {prompt} (the image's \
                 span is {IMAGE_ROWS}) in {:?} ms, {completion} completion tokens, draft_n \
                 {proposed}; vision and vision_seat records {records}",
                reply["timings"]["prompt_ms"].as_f64()
            );
            if !good {
                println!("{name} answer: {text}");
            }
            served &= good;
        }
        println!("{name} server stopped: {}", s.stop()?);
        Ok((served, pass))
    }

    /// The gate's arguments: `--dir`, the logs' directory, and `--mmproj`, the projector of the
    /// image clause.
    fn args() -> Result<(PathBuf, Option<PathBuf>), GateError> {
        const USAGE: &str = "usage: gate_hy4_serve --dir <dir> [--mmproj <file>]";
        let (mut dir, mut mmproj) = (None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--dir" => dir = Some(PathBuf::from(v)),
                "--mmproj" => mmproj = Some(PathBuf::from(v)),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        Ok((dir.ok_or(USAGE)?, mmproj))
    }

    fn seat(c: &serve_gate::Clauses) -> SeatGate {
        SeatGate {
            model: c.model,
            kinds: c.kinds,
        }
    }

    /// `slots_keep_their_own_rows` (the module header), on the server of two slots at `url`.
    fn slots_keep_their_own_rows(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let (p, q) = (tokenized(url, P_TEXT)?, tokenized(url, Q_TEXT)?);
        if p.is_empty() || p.first() == q.first() {
            return Err(format!(
                "the slot clause's prompts start with ids {:?} and {:?}: they must share no first id",
                p.first(),
                q.first()
            )
            .into());
        }
        let d = dir.join("two-slots");
        let (a1, v1) = greedy(url, p.clone(), N, &d, "slot_p", true)?;
        let cont: Vec<u32> = p.iter().chain(&a1.tokens).copied().collect();
        let (a2, va) = greedy(url, cont.clone(), N, &d, "slot_p_on", true)?;
        let (_, v2) = greedy(url, q, N, &d, "slot_q", true)?;
        let whole: Vec<u32> = cont.iter().chain(&a2.tokens).copied().collect();
        let (back, vb) = greedy(url, whole.clone(), N, &d, "slot_p_back", true)?;
        let (truth, _) = greedy(url, whole.clone(), N, &d, "slot_p_fresh", false)?;
        let apart = serve_gate::slot_of(&v1)? != serve_gate::slot_of(&v2)?;
        let held = serve_gate::slot_of(&va)? == serve_gate::slot_of(&v1)?
            && a2.cache_n == (cont.len() - 1) as u64;
        let returned = serve_gate::slot_of(&vb)? == serve_gate::slot_of(&v1)?
            && back.cache_n == (whole.len() - 1) as u64
            && back.tokens == truth.tokens;
        println!(
            "slots: P on slot {} and Q on slot {} apart {apart}; P and its answer kept {} of {} \
             {held}; P's history back on slot {} kept {} of {} ids, ids {:?} against the \
             uncached {:?} {returned}",
            serve_gate::slot_of(&v1)?,
            serve_gate::slot_of(&v2)?,
            a2.cache_n,
            cont.len(),
            serve_gate::slot_of(&vb)?,
            back.cache_n,
            whole.len(),
            back.tokens,
            truth.tokens,
        );
        check(
            &mut ok,
            "slots_keep_their_own_rows",
            apart && held && returned,
        );
        Ok(ok)
    }

    /// `a_slot_file_answers_on_the_other_slot` (the module header), on the server of two slots at `url`.
    fn a_slot_file_answers_on_the_other_slot(
        url: &dyn Fn(&str) -> String,
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_slot_file_answers_on_the_other_slot";
        let (talk, mut all) = live(url, CLAUSE)?;
        emptied(url)?;
        let from = say(url, &talk.first)?.slot;
        let to = u64::from(from == 0);
        let file = json!({ "filename": format!("{CLAUSE}.bin") });
        let (status, saved) = slot_action(url, from, "save", &file)?;
        all &= status == 200 && saved["n_saved"].as_u64() == Some(talk.held);
        for (what, ask, live) in [
            ("a second turn", &talk.asks[0], &talk.said[0]),
            (
                "another text after the prompt",
                &talk.asks[1],
                &talk.said[1],
            ),
        ] {
            emptied(url)?;
            let (status, _) = slot_action(url, to, "restore", &file)?;
            let between = say(url, &talk.other)?;
            let said = say(url, ask)?;
            let good = status == 200
                && (between.slot, between.kept) == (from, 0)
                && (said.slot, said.kept) == (to, live.kept)
                && said.ids == live.ids;
            println!(
                "{CLAUSE}: saved from slot {from} and read into slot {to} (HTTP {status}); another prompt on \
                 slot {} kept {}; {what} on slot {} kept {} positions, {} on the slot that wrote it; the same \
                 ids {}, the same logprobs {}",
                between.slot,
                between.kept,
                said.slot,
                said.kept,
                live.kept,
                said.ids == live.ids,
                said.probs == live.probs
            );
            all &= good;
        }
        let mut ok = true;
        check(&mut ok, CLAUSE, all);
        Ok(ok)
    }

    /// `tools_request_is_answered` and `tool_calls_follow_the_template` (the module header), on
    /// the server at `url`.
    fn tool_clauses(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let answer = chatted(
            url,
            &dir.join("two-slots"),
            "tools",
            &tool_chat(TOOL_TOKENS),
        );
        let (answered, called) = match &answer {
            Ok(v) => {
                let choice = &v["choices"][0];
                let calls = choice["message"]["tool_calls"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                let function = calls.first().map(|c| &c["function"]);
                let name = function.and_then(|f| f["name"].as_str());
                let city = function
                    .and_then(|f| f["arguments"].as_str())
                    .and_then(|a| serde_json::from_str::<Value>(a).ok())
                    .and_then(|a| a["city"].as_str().map(str::to_owned));
                println!(
                    "tools: finish {:?}, {} call(s), function {name:?}, city {city:?}; content \
                     {:?}",
                    choice["finish_reason"],
                    calls.len(),
                    choice["message"]["content"]
                );
                (
                    choice.is_object(),
                    choice["finish_reason"] == "tool_calls"
                        && calls.len() == 1
                        && name == Some("get_weather")
                        && city.is_some(),
                )
            }
            Err(e) => {
                println!("tools: {e}");
                (false, false)
            }
        };
        check(&mut ok, "tools_request_is_answered", answered);
        if tier::run_clause("tool_calls_follow_the_template", Tag::FileBound)? {
            check(&mut ok, "tool_calls_follow_the_template", called);
        }
        Ok(ok)
    }

    /// The clauses on the server of two slots; the server is stopped at the end.
    /// `points`: the host bytes the plan counts for the two sequences' checkpoints.
    fn two_slot_clauses(
        c: &serve_gate::Clauses,
        dir: &Path,
        points: u64,
    ) -> Result<bool, GateError> {
        let (mut s, addr, err_log) = match serve_gate::two_slot_server(c, dir, |d, _, args| {
            let saved = d.to_str().ok_or("the gate's directory is not UTF-8")?;
            args.extend(
                [
                    "--prefill",
                    "steps",
                    "--slot-save-path",
                    saved,
                    "--no-keep-cache",
                ]
                .map(str::to_owned),
            );
            Ok(())
        }) {
            Ok(v) => v,
            Err(e) => {
                println!("the two-slot server never listened: {e}");
                let mut ok = true;
                check(&mut ok, "two_slots_load", false);
                return Ok(ok);
            }
        };
        let url = |p: &str| format!("http://{addr}{p}");
        let mut ok = serve_gate::two_slots_load(c, &err_log)?;
        let log = std::fs::read_to_string(&err_log)
            .map_err(|e| format!("read {}: {e}", err_log.display()))?;
        let line = log.lines().find(|l| l.starts_with("cache ram="));
        println!("{line:?} (want checkpoints={points})");
        let term = format!("checkpoints={points}");
        check(
            &mut ok,
            "the_cache_line_names_the_checkpoints_of_the_plan",
            line.is_some_and(|l| l.split_whitespace().any(|t| t == term)),
        );
        ok &= slots_keep_their_own_rows(&url, dir)?;
        ok &= a_slot_file_answers_on_the_other_slot(&url)?;
        ok &= tool_clauses(&url, dir)?;
        println!("two-slot server stopped: {}", s.stop()?);
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let (dir, mmproj) = args()?;
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let mut read = PlanInputs::describe(&split)?;
        app::arch::hy4::configure(&mut read);
        let priced = read.checkpoints.ok_or("the inputs price no checkpoints")?;
        let points = priced.bytes(CTX, SLOTS)?;
        let layers = u64::try_from(read.model.layers)?;
        let template = file_template(&split)?;
        let end = split
            .value("tokenizer.ggml.eos_token_id")
            .and_then(gguf::Value::as_u64)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or("the file names no end id")?;
        drop(split);
        let marks = MARKS
            .iter()
            .find(|m| template.contains(m.tag))
            .ok_or("the file's chat template writes neither known tag")?;
        let scripted = SCRIPTED_CALL.replace(MARKS[0].tag, marks.tag);
        let c = serve_gate::Clauses {
            gate: "gate_hy4_serve",
            model: "hy4",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: model::arch::hy4::ARCH,
            layers,
            think: Some(marks.think),
            turn_end: Some(marks.turn_end),
            ctx: CTX,
            // A cut keeps the newest checkpoint at or below the shared prefix: the body takes one
            // at each prompt call's start and one id before its end (`app::arch::hy4`'s `Batch::cut`).
            cut: serve_gate::Cut::Checkpoint,
        };
        std::fs::create_dir_all(&dir)?;
        let says = hy4_seeded_draft::Says {
            first: RAISED[0],
            then: end,
            at: BEFORE_END,
        };
        let draft = hy4_seeded_draft::write(&dir, &read.hp, read.spec.vocab as usize, says)?;
        // The body takes a select and a step a slot (`Slots::swap_seq`): a round of several is
        // turns, and its pair of slots is held to each slot alone (`slots_together_as_alone`).
        let mut ok = serve_gate::plan_names_the_slots(&c, &dir, Pass::Turns)?;
        ok &= serve_gate::slots_together_as_alone(&serve_gate::Slots::of(&c, Pass::Turns), &dir)?;
        ok &= serve_gate::served_with(&c, &dir, serve_gate::Ask::THINK_SPAN)?;
        check(
            &mut ok,
            "tool_call_is_parsed",
            scripted_call(&template, &scripted, &dir)?,
        );
        ok &= two_slot_clauses(&c, &dir, points)?;
        ok &= host_share_serves_a_turn(&c, &dir)?;
        let named = dir.join("Hy4.1-flash-00001-of-00001.gguf");
        linked(&named)?;
        ok &= drafts_serve_the_plain_ids(&c, &dir, (&named, &draft, end), marks.tag)?;
        if let Some(m) = &mmproj {
            ok &= image_request_is_served(&c, &dir, m, (&named, &draft))?;
        } else {
            println!("image_request_is_served: skipped, no --mmproj");
        }
        if !ok {
            return Err(bloomery_gpu_gates::checks_failed());
        }
        println!(
            "PASSED: gate_hy4_serve the seat plans two resident slots, loads at the context it \
             was asked for, answers a chat turn with its reasoning split at the model's tags, \
             keeps the prefix by its cut's rule, keeps each slot's rows apart, answers a tools \
             request, parses the template's call markup, serves a turn with experts on the card and the host, \
             answers the plain ids under the lookup draft and a block draft, brings a conversation back from \
             the prompt cache and from its files as the live slot goes on, on another slot too, and answers \
             an image request under --mmproj with either"
        );
        Ok(())
    }
}
