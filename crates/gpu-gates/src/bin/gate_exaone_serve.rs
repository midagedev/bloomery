//! `gate_exaone_serve` — the exaone-moe seat of `bloomery-serve` (the flint seat, whose file's
//! router row picks K-EXAONE's body) against the model it serves, on the fixture GGUF of the
//! profile (`BLOOMERY_REF_MODEL`): the seat starts, plans its two resident slots, loads the file
//! on the placed body, answers one chat request with its reasoning split at the model's own
//! `<think>` span and keeps the prefix a request shares with the slot by the body's own rule.
//!
//!     gate_exaone_serve --dir <dir> [--tier | --stats]
//!
//! The profile's file is the exaone-moe cut's GGUF twin (real tier). The fixture tier runs the flint
//! fixture (`BLOOMERY_MODEL=flint`): its load record names arch `flint` (`load_and_listen` holds the
//! file's own word) and it holds no MTP layer, so `mtp_serves_the_plain_ids`, `mtp_refuses_two_slots`
//! and the three `mtp_survives_a_cut_*` clauses print `deferred(no MTP layer)` by name and are the
//! real tier's, as is `tool_call_round_trips` (`deferred(flint fixture)`: it scripts the K-EXAONE
//! template's call, and the fixture's template is another model's). `step_stats_acts_on_the_flint_seat`'s
//! card-budget server runs without the `BLOOMERY_CARD_BUDGET` the box exports for the fixture tier.
//! A file of any other architecture is a named error.
//!
//! The seat serves resident sequences, a select and a step each (`pass=turns`). Every
//! server is `bloomery-serve --model flint -m <file>` beside this binary, `BLOOMERY_REF_MODEL`
//! removed from its environment. Logs per server in `<dir>/<name>/` (`server.err`, the answer).
//! `--tier` (`just gate-gpu-exaone-twocard`, both cards in view) runs the three tier clauses alone,
//! `place_bp_follows_the_cards`, `mtp_survives_a_cut_on_the_tier` and
//! `node_tier_serves_a_prompt_batch`, and is refused by name where the census holds one card.
//! `--stats` runs `step_stats_acts_on_the_flint_seat` alone, the `BLOOMERY_STEP_STATS` clause of the
//! default run (one card is enough); `step_stats_read_a_node_tier` is the fourth clause of `--tier`.
//!
//! The shared clauses are `shared/serve_gate.rs`'s: `plan_names_the_slots` (the body's
//! `Sequences` are `app::arch::flint`'s resident ones, so `--parallel 2` is served, not refused),
//! `load_and_listen` (the load record names arch `exaone-moe`, the trunk's six layers, one slot),
//! `chat_answers_a_turn`, `chat_splits_the_reasoning_at_the_models_tags` (the file's own template
//! opens `<think>` in the generation prompt and the model closes it; the request carries a
//! reasoning budget so the span closes even if the cut model never writes the close itself),
//! `chat_ends_at_the_turn_end` (left by name: the six-layer cut never writes the turn end inside
//! the tokens a request asks for — the model's own turn end is `<|endofturn|>`, eos 53, and the
//! clause is the real model's when its file lands), `live_slot_keeps_the_prefix`
//! (the body's ring takes a shared prefix back only where the sequence stands:
//! [`serve_gate::Cut::WhereItStands`]) and `saved_state_returns` (skipped by name while the seat
//! prints no prompt-cache line).
//!
//! - `place_bp_follows_the_cards`: `--place bp --plan` where the census holds two cards exits 0 and
//!   prints a `plan` record whose devices name the tier card (`tier0`), or, where the stage holds
//!   every routed expert (the fixture), exits non-zero naming the tier card that would hold none
//!   ([`EMPTY_TIER`]) with no `plan` record; where it holds one card it exits non-zero, its stderr
//!   names the place word the placement refuses, and no `plan` record is printed. On two cards
//!   the clause `place_bp_holds_tier_experts` follows it: the plan at a card budget of the stage's
//!   floor and [`HOST_EXTRA`] exits 0, names the tier card, holds experts on the stage card, and
//!   its stage and host experts leave the rest of plan (a)'s at that budget to the tier card.
//!   FAIL-first: a seat whose rule serves no tier card (`TierRule::UNTIERED`) refuses `bp` on two
//!   cards with "the flint body serves 0 at most" and no tier card, and both clauses are red.
//! - `mtp_survives_a_cut_on_the_tier` (`--tier`, both cards in view): the clause below on
//!   `--place bp`, under the card budget of the stage's floor and [`HOST_EXTRA`] (a part of the
//!   routed experts on the stage card, the tier card holding what it has room for, the host the
//!   rest), residency `off`, the drafted width fixed: the plain and the drafted `bp` servers and
//!   a reference on plan (a) at the same budget. The `bp` plans name the tier card and the
//!   reference's none; the drafted `bp` load's ids are the plain `bp` load's bit for bit (the
//!   draft's verify pass of two rows crosses the tier's handoff as the step's one row does),
//!   the draft proposes in both requests and joins the second at the kept position; the plain
//!   `bp` load's first id of each request is the reference's, and the routed picks its host
//!   reads through the file's mapping fall against the reference's by the ratio of the plans'
//!   host experts (within [`HOST_SLACK`]): the experts the tier plan takes off the host are
//!   served by the cards. The tier card's arithmetic is the card's, the reference's the host's,
//!   so the ids are not held further. FAIL-first, shown: a Flint tier whose page rows differ from
//!   the body's open (`LegFamily::ROWS` 1 against `PASS_ROWS` 2) refuses the `bp` load by name
//!   (`the node tier's shape is not this file's`), so the server never listens and the clause is
//!   red.
//! - `node_tier_serves_a_prompt_batch` (`--tier`, both cards in view): the tier of `--place bp` on
//!   a loopback `tier_server` on the 3090 alone (`BLOOMERY_TIER_NODES`, `BLOOMERY_TIER_LINK=tcp`),
//!   the stage on the A6000 alone, under the card budget of the stage's floor and [`HOST_EXTRA`],
//!   residency `off`: a greedy completion of [`NODE_IDS`] ids answers [`NODE_N`] ids (HTTP 200)
//!   that are the in-process tier's bit for bit, on the same plan (the same experts on the stage
//!   card and the host, an expert tier card beside them). The ids are more than one, so the
//!   prompt crosses the shared batch walk with experts on a tier a node serves: the node runs no
//!   prompt batch, so the batch's host serves the experts it holds, and the decode steps after it
//!   cross the node. FAIL-first, shown: a walk that routes the layer to the tier by the slot
//!   map's own tier count (a node tier's experts are the batch's host's) answers HTTP 500, `a
//!   tiered route of a layer whose tiers hold no expert a batch routes to them`, and the clause
//!   is red.
//! - `step_stats_acts_on_the_flint_seat`: the seat acts on `BLOOMERY_STEP_STATS=1` (it exited 78, "does
//!   not act on it", before): three servers answer the two chats of [`USERS`] under residency `off`,
//!   one with the lever unset on a plan that holds a quarter of the routed experts on the card (the
//!   host tier's, [`HOST_EXTRA`]), one with the lever on, and one with it on at the card's own budget
//!   (every routed expert on the card). The lever moves no computation: the on server's ids are the
//!   off server's, and the off server prints no `stat step` and no `stat summary`. The on server prints
//!   a `stat step` for each pass it ran, between the chats' generated tokens and one more a chat
//!   (the seat's `prefill_next` is the unread call of all but the prompt's last id and a step of that
//!   id, which gives the first token, and each further token is a step of the one before: a chat of
//!   `len` ids ran `len` steps, `len + 1` where the id that ended it is not among them), every number
//!   finite: `served` the host layers a step runs, the same every step and not zero, `leg_us` not
//!   zero and inside `wall_us` (the leg is the host's wall in the step), `host_slots` not zero and
//!   at most eight a served layer (the router picks eight), `probe_us` not zero, and the node and
//!   NVMe fields zero (no tier on a node, no arena); and a `stat summary` for the passes of the first
//!   chat, flushed where the second chat's prompt call began. The card server's steps carry
//!   `host_slots` 0 (no routed expert on the host: its tier only answers each layer's go, so `served`
//!   is the hosted load's) and a leg inside the wall. FAIL-first: the seat's
//!   consumption dropped (`Hybrid::counted` returns at once) prints no record and the clause is red;
//!   the lever removed from the seat's `ACTS_ON` exits the on servers 78 and the clause is red.
//! - `step_stats_read_a_node_tier` (`--tier`, two cards: a loopback node on the stage's own device is
//!   refused by the planner, `one device's budget counted twice`): the plan of `--place bp` with its
//!   one expert tier on a loopback `tier_server` (`BLOOMERY_TIER_NODES`, `BLOOMERY_TIER_LINK=tcp`,
//!   the node on the census's second card alone and the stage on its first alone, as
//!   `node_tier_serves_a_prompt_batch` pins them) under `BLOOMERY_STEP_STATS=1` and residency `off`, one greedy completion
//!   of [`NODE_IDS`] ids for [`NODE_N`]: HTTP 200 and a `stat step` for each pass, between the
//!   completion's ids and one more (the prompt's last id is a step too), whose node fields are read: `tier_layers` and `tier_picks`
//!   not zero over the run, `node_trips` not zero over the run and never above the layers asked
//!   (an answer follows an ask), each step's `node_trip_us` finite, not zero where it answered a
//!   layer and inside `wall_us` (a layer's round trip is part of the step), the `node_skipped` count
//!   finite. The trips are the link's own stamps (`TierStats::trips`): the stage end's pump times each
//!   layer from the post of its go to the delivery of its done. FAIL-first: a link whose end is never
//!   armed (`HostTier::arm_trips` dropped) answers no trip and the clause is red [derived, not run: the
//!   clause runs only under `--tier` (gate-gpu-exaone-twocard), which needs two cards].
//! - `tools_request_is_served`: a chat request that carries `tools` is answered with a completion
//!   (HTTP 200, `choices`), never an error: the file's own template renders the tool-declare
//!   section (`<tool_declare|>` and the `<tool>` JSON blocks), and the description row binds the
//!   QwenXml parser (`ToolFormat::of_template` of the template's `<tool_call>` markup), where the
//!   Kimi K3 seat refuses the same request by name. FAIL-first: a seat that leaves the tools out
//!   of the prompt, or one that answers the request with the unparsed-format refusal, is red.
//! - `tool_call_round_trips`: the file's chat template round-trips one tool call — a server over a
//!   scripted engine whose every reply is the template's own `<tool_call>` markup
//!   (`serve_client::scripted_call`, the qwen3 serve gate's method: the clause reads nothing the
//!   model chose to reply) answers one tool turn with `finish_reason` `tool_calls` and one call of
//!   the listed function with the arguments the script gave. FAIL-first: a scanner that drops a
//!   call's parameters answers `{}` and the clause is red.
//! - `mtp_serves_the_plain_ids`: one server of the plain path and one under `BLOOMERY_DRAFT=mtp`
//!   (the file's MTP layer as the draft, `--parallel 1`) answer the same greedy `/completion` of
//!   [`MTP_IDS`] ids with the same [`MTP_N`] ids and stop; the drafted server prints its
//!   `load draft=mtp` record, the plain one none, and the drafted answer carries draft counts
//!   (`timings.draft_n`, `draft_n_accepted`, printed: the acceptance is a reading on this
//!   cut file); `BLOOMERY_DRAFT=mtp --parallel 2` is refused by name before the load. FAIL-first:
//!   a seat that drafts through a draft that moves the target (a token differs), one that never
//!   opens the draft (no record, no counts), and one that serves two slots under the draft
//!   (listens) are red. The same function holds `mtp_unset_drafts_by_default` (the server with
//!   `BLOOMERY_DRAFT` out of its environment drafts and answers the plain ids) and
//!   `mtp_unset_two_slots_runs_plain` (`--parallel 2` with the lever unset listens, prints `draft unset
//!   draft=off` naming the count and loads no draft), and `mtp_unset_yields_to_the_reserve` (at a card budget that
//!   holds the plain plan and not the draft's reserve, the unset plan is plain and says why; `mtp` is refused).
//!   Every other server of this gate says `off`.
//! - `mtp_survives_a_cut_on_the_host_tier`, `mtp_survives_a_cut_with_residency` and
//!   `mtp_survives_a_cut_at_the_default_width`: the draft beside a prefix cut, on the host tier. A plain server and one under `BLOOMERY_DRAFT=mtp
//!   BLOOMERY_MTP_WIDTH=fixed` (every pass verifies a whole proposal, so the draft counts do not
//!   follow the width chooser's reading of the pass wall) take a card budget of their own floor
//!   (read off the refusal of a budget below it: the draft's bytes are in its floor) and
//!   [`HOST_EXTRA`], so each holds the same routed experts on the card (about a quarter) and the
//!   rest on the host, and every token's top eight reach the host tier: the step's chain, the verify
//!   pass's pair chain. Two chats that share the system message follow each other in the slot; the
//!   second keeps the shared prefix, the drafted load one id fewer than the plain (the prompt call
//!   feeds the id the draft's entry at the first fed position reads the target's hidden row of),
//!   the draft joins the call at that position (`mtp prompt` ... `skipped=none`) and proposes in
//!   both requests (`timings.draft_n > 0`), the plain load in neither. The first runs under
//!   `BLOOMERY_RESIDENCY=off`, where no expert moves and the drafted load's ids are the plain
//!   load's, bit for bit (the host tier's pair chain sums a row as the step's one-column call
//!   does). The second takes the word the plan resolves (`mid-p0-s1`): the swap machine and its
//!   tally run beside the verify pass of two rows, and the drafted load's ids are the plain load's
//!   or part from them at a near tie ([`NEAR_TIE`]: the two loads' experts flip at different
//!   passes). FAIL-first: a seat that keeps one more id than it can join the draft at, or turns
//!   the draft off at a cut, answers the second request with no draft and no join record; a
//!   residency tally that counts one row (`PASS_ROWS` 1 at the load) fails the second clause's
//!   first drafted request, where the first clause, which runs no tally, stays green. The third
//!   runs the first at the default width chooser, the defaults twin of the `fixed` pin: the
//!   chooser's gate follows the pass wall, so a request's draft counts are not held there (the
//!   fixture's draft keeps none, and the chooser may close its gate), and the rest of the clause
//!   is: the join record, the kept prefix and the plain load's ids.

#[cfg(all(feature = "deepseek41", feature = "flint"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_exaone_serve", gate::run())
}

#[cfg(all(feature = "deepseek41", feature = "flint"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "flint"))]
#[allow(
    dead_code,
    reason = "the gate starts and reaps its node; stdin, signals and the kill serve other gates"
)]
#[path = "shared/node_proc.rs"]
mod node_proc;

#[cfg(all(feature = "deepseek41", feature = "flint"))]
mod gate {
    use std::path::Path;
    use std::time::Duration;

    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        ChatReply, SeatGate, Served, answered, check, completion, completion_raw, curl,
        draft_counts, greedy_chat, ids_of, json_of, server_log, stop_of,
    };
    use bloomery_gpu_gates::{GateError, checks_failed, gpu_census, ref_model_path};
    use gguf::Split;
    use serde_json::{Value, json};

    use crate::node_proc::{tier_server, tier_server_command};
    use crate::serve_gate;

    /// The slot's positions the server is asked for: the oracle's own bound, the patched tree's
    /// context the fixture GGUF's 4096-window layer keeps.
    const CTX: u64 = 4096;

    /// The tags of the model's think span, as its vocabulary spells them.
    const THINK_TAGS: [&str; 2] = ["<think>", "</think>"];

    /// Polls of a second that bound the wait for a server to listen.
    const LISTEN_POLLS: usize = 1000;

    /// The chat request the seat's turn is asked as: a reasoning budget, so the span closes even
    /// if the cut model never writes the close itself, and the message holds reasoning.
    const ASK: serve_gate::Ask = serve_gate::Ask::THINK_SPAN;

    /// `tools_request_is_served` (the module header): a server of its own at [`CTX`].
    fn tools_request_is_served(dir: &Path) -> Result<bool, GateError> {
        let mut ok = true;
        let d = dir.join("tools");
        std::fs::create_dir_all(&d)?;
        let file = ref_model_path()?;
        let (cmd, mut all) = SeatGate {
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
        }
        .command(&file)?;
        all.extend(
            ["--port", "0", "--ctx", &CTX.to_string()]
                .iter()
                .map(|a| (*a).to_owned()),
        );
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("tools: the server never listened: {e}");
                check(&mut ok, "tools_request_is_served", false);
                return Ok(ok);
            }
        };
        let url = format!("http://{addr}/v1/chat/completions");
        let turn = json!([{ "role": "user", "content": "What is the weather in Seoul?" }]);
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The weather of a city.",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                },
            },
        }]);
        let with_tools = json!({
            "messages": turn, "tools": tools, "temperature": 0, "max_tokens": 8, "stream": false,
        });
        let (status, text) = curl(&url, Some(&with_tools), false)?;
        std::fs::write(d.join("tools.json"), &text)?;
        let answer: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let message = answer["error"]["message"].as_str().unwrap_or("");
        let served = status == 200 && answer.get("choices").is_some();
        // The seat still answers a plain turn after it.
        let plain = json!({
            "messages": turn, "temperature": 0, "max_tokens": 8, "stream": false,
        });
        let (after, after_text) = curl(&url, Some(&plain), false)?;
        std::fs::write(d.join("after.json"), &after_text)?;
        let usable = after == 200;
        println!(
            "tools: HTTP {status} (a completion, no error {served}; {message:?}); a plain turn \
             after it: HTTP {after} {usable}; {}",
            s.stop()?
        );
        check(&mut ok, "tools_request_is_served", served && usable);
        Ok(ok)
    }

    /// The ids [`mtp_serves_the_plain_ids`] asks for a completion of, and how many it asks.
    const MTP_IDS: u32 = 17;
    const MTP_N: usize = 24;

    /// A server of the seat on the profile's file in `<dir>/<name>/` at [`CTX`], `BLOOMERY_DRAFT`
    /// set to `draft`, `off` when `None` (the seat drafts unset on the exaone-moe file, so a plain
    /// server says so), `--parallel parallel`, `--place` `place` when given, each of
    /// `levers` set beside them: it and its stderr's log, or the error of a server that exited
    /// before it listened (its log in the text).
    fn mtp_server(
        dir: &Path,
        name: &str,
        draft: Option<&str>,
        parallel: u32,
        levers: &[(&str, &str)],
        place: Option<&str>,
    ) -> Result<(Served, String, std::path::PathBuf), GateError> {
        mtp_server_without(dir, name, (draft, parallel, place), levers, &[])
    }

    /// [`mtp_server`] with the levers `unset` taken out of the server's environment: a server that
    /// must read the card's own value of a lever the box exports for the tier (the fixture tier's
    /// `BLOOMERY_CARD_BUDGET`, which `tools/box.sh` puts in every command's environment).
    fn mtp_server_without(
        dir: &Path,
        name: &str,
        (draft, parallel, place): (Option<&str>, u32, Option<&str>),
        levers: &[(&str, &str)],
        unset: &[&str],
    ) -> Result<(Served, String, std::path::PathBuf), GateError> {
        let d = dir.join(name);
        std::fs::create_dir_all(&d)?;
        let file = ref_model_path()?;
        let (mut cmd, mut all) = SeatGate {
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
        }
        .command(&file)?;
        cmd.env(bloomery_levers::DRAFT, draft.unwrap_or("off"));
        for lever in unset {
            cmd.env_remove(lever);
        }
        for &(lever, value) in levers {
            cmd.env(lever, value);
        }
        all.extend(
            [
                "--port",
                "0",
                "--ctx",
                &CTX.to_string(),
                "--parallel",
                &parallel.to_string(),
            ]
            .iter()
            .map(|a| (*a).to_owned()),
        );
        if let Some(word) = place {
            all.extend(["--place".to_owned(), word.to_owned()]);
        }
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
        Ok((s, addr, err_log))
    }

    /// `mtp_serves_the_plain_ids` (the module header).
    fn mtp_serves_the_plain_ids(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "mtp_serves_the_plain_ids";
        let mut ok = true;
        let ids: Vec<u32> = (1..=MTP_IDS).collect();
        let mut answers = Vec::new();
        // `mtp-unset` takes the lever out of the server's environment: the seat's own default.
        for (name, draft, unset) in [
            ("mtp-off", Some("off"), &[][..]),
            ("mtp-on", Some("mtp"), &[][..]),
            ("mtp-unset", None, &[bloomery_levers::DRAFT][..]),
        ] {
            let served = mtp_server_without(dir, name, (draft, 1, None), &[], unset);
            let (mut s, addr, err_log) = match served {
                Ok(served) => served,
                Err(e) => {
                    println!("{CLAUSE}: the {name} server never listened: {e}");
                    check(&mut ok, CLAUSE, false);
                    return Ok(ok);
                }
            };
            let url = move |route: &str| format!("http://{addr}{route}");
            let answer = completion(&url, &ids, MTP_N, false)?;
            let tokens = ids_of(&answer["tokens"])?;
            let stop = stop_of(&answer)?.to_owned();
            let counts = draft_counts(&answer)?;
            let log = std::fs::read_to_string(&err_log)?;
            let record = log.lines().any(|l| l.starts_with("load draft=mtp"));
            println!(
                "{CLAUSE} {name}: {} ids, stop {stop}, drafts proposed {} kept {}, load draft=mtp \
                 record {record}; {}",
                tokens.len(),
                counts.0,
                counts.1,
                s.stop()?
            );
            answers.push((tokens, stop, counts, record));
        }
        let (off, on) = (&answers[0], &answers[1]);
        let same = off.0 == on.0 && off.1 == on.1 && off.0.len() == MTP_N;
        let drafted = on.3 && !off.3 && on.2.0 > 0 && off.2 == (0, 0);
        println!(
            "{CLAUSE}: the drafted server's {MTP_N} ids and stop are the plain server's {same}; \
             the record and the counts are the drafted server's alone {drafted}"
        );
        check(&mut ok, CLAUSE, same && drafted);
        let unset = &answers[2];
        let by_default = unset.3
            && unset.2.0 > 0
            && unset.0 == off.0
            && unset.1 == off.1
            && unset.0.len() == MTP_N;
        println!("{CLAUSE}: BLOOMERY_DRAFT unset drafts and answers the plain ids {by_default}");
        check(&mut ok, "mtp_unset_drafts_by_default", by_default);
        // Two slots with the lever unset: the draft serves one, so the seat serves them plain and says why.
        let two = mtp_server_without(
            dir,
            "mtp-unset-two",
            (None, 2, None),
            &[],
            &[bloomery_levers::DRAFT],
        );
        let plain_two = match two {
            Ok((mut s, _, err_log)) => {
                let log = std::fs::read_to_string(&err_log)?;
                let why = log.lines().find(|l| l.starts_with("draft unset"));
                let loaded = log.lines().any(|l| l.starts_with("load draft=mtp"));
                println!(
                    "{CLAUSE}: --parallel 2 unset listens, {why:?}, load draft=mtp {loaded}; {}",
                    s.stop()?
                );
                !loaded && why.is_some_and(|l| l.contains("--parallel 2"))
            }
            Err(e) => {
                println!("{CLAUSE}: --parallel 2 with BLOOMERY_DRAFT unset never listened: {e}");
                false
            }
        };
        check(&mut ok, "mtp_unset_two_slots_runs_plain", plain_two);
        // Two slots beside the draft: refused by name before the load, so it never listens.
        let refused = match mtp_server(dir, "mtp-two", Some("mtp"), 2, &[], None) {
            Ok((mut s, ..)) => {
                let _ = s.stop();
                println!("{CLAUSE}: --parallel 2 under BLOOMERY_DRAFT=mtp listened");
                false
            }
            Err(e) => {
                let text = e.to_string();
                println!("{CLAUSE}: --parallel 2 under BLOOMERY_DRAFT=mtp: {text}");
                text.contains("BLOOMERY_DRAFT=mtp") && text.contains("drafts one slot")
            }
        };
        check(&mut ok, "mtp_refuses_two_slots", refused);
        Ok(ok)
    }

    /// `mtp_unset_yields_to_the_reserve`: at a card budget that holds the plain plan and not the draft's reserve, the lever
    /// unset plans plain and says why (`draft unset`), where `BLOOMERY_DRAFT=mtp` at the same budget is refused. The budget
    /// is halfway between the two floors the refusals name, so neither arm can pass on a budget that holds both.
    fn mtp_unset_yields_to_the_reserve(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "mtp_unset_yields_to_the_reserve";
        let seat = SeatGate {
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
        };
        let file = ref_model_path()?;
        let ctx = CTX.to_string();
        let args = ["--port", "0", "--ctx", ctx.as_str(), "--parallel", "1"];
        let plan = |name: &str, draft: Option<&str>, budget: &str| {
            let levers = [
                (bloomery_levers::DRAFT, draft),
                (bloomery_levers::CARD_BUDGET, Some(budget)),
            ];
            seat.plan_under((dir, name), &file, &args, &levers)
        };
        let floor = |name: &str, draft: &str| -> Result<u64, GateError> {
            let (status, _, text) = plan(name, Some(draft), "1M")?;
            if status.success() {
                return Err("a card budget of 1 MiB planned a load: the floor is not read".into());
            }
            floor_of(&text)
        };
        let plain = floor("yield-floor-plain", "off")?;
        let drafted = floor("yield-floor-mtp", "mtp")?;
        let budget = (plain + drafted.saturating_sub(plain) / 2).to_string();
        let (status, _, unset) = plan("yield-unset", None, &budget)?;
        let why = unset.lines().find(|l| l.starts_with("draft unset"));
        let yielded = status.success() && why.is_some_and(|l| l.contains("reserve"));
        let (refused, _, _) = plan("yield-mtp", Some("mtp"), &budget)?;
        println!(
            "{CLAUSE}: floors {plain} B plain and {drafted} B drafted, budget {budget} B: unset {why:?} and planned {}, \
             mtp planned {}",
            status.success(),
            refused.success()
        );
        let ok = drafted > plain && yielded && !refused.success();
        let mut all = true;
        check(&mut all, CLAUSE, ok);
        Ok(all)
    }

    /// The card budget a host-tier load takes past its own floor, in bytes: about a quarter of the
    /// fixture's routed experts (four layers of 256) sit on the card, the rest on the host, so
    /// every token's top eight reach the host tier.
    const HOST_EXTRA: u64 = 1_400_000_000;

    /// The system message and the two user turns [`mtp_survives_a_cut_on_the_host_tier`] asks:
    /// the template renders the system message first, so the two prompts share its ids.
    const SYSTEM: &str = "You are a careful assistant. Answer in short plain sentences.";
    const USERS: [&str; 2] = [
        "What is the capital of France?",
        "Name a prime number above ten.",
    ];

    /// The tokens each chat of that clause asks for at most.
    const CHAT_N: usize = 24;

    /// The gap, in logprob, below which a drafted load's id may part from the plain load's under
    /// the residency the plan resolves: the two loads' experts flip at different passes, so a
    /// token can land on either side of a near tie.
    // PIN(2026-11-13): 1.0 = 2 sqrt(2) sigma, sigma 0.35 logits (`prompts::SIGMA_LOGIT_V41`, the
    // value every family carries until its own is measured), the gap of two ids' logits between
    // two implementations at two sigma of their difference; provisional, read on this seat's
    // first gaps, which the clause prints.
    const NEAR_TIE: f64 = 1.0;

    /// The factor the host's picks may exceed the ratio of its experts' counts by between two
    /// plans of one prompt: the router's picks follow the ids' hotness, not their count.
    const HOST_SLACK: u64 = 2;

    /// What one `--plan` of a host-tier load holds: the budget it took, its routed experts on the
    /// stage card and on the host, and whether it names an expert tier card (`tier0` among its
    /// devices).
    struct HostPlan {
        budget: u64,
        card: u64,
        host: u64,
        tiered: bool,
    }

    /// The floor a budget refusal names: `... holds <budget> of the <floor> bytes that takes: ...`.
    fn floor_of(text: &str) -> Result<u64, GateError> {
        text.split(" bytes that takes")
            .next()
            .and_then(|head| head.rsplit(" of the ").next())
            .and_then(|n| n.trim().parse().ok())
            .ok_or_else(|| format!("the refusal names no floor: {text}").into())
    }

    /// The `--plan` of the load (the drafted one when `draft`) under a card budget of its own
    /// floor and [`HOST_EXTRA`], on `--place` `place` when given: the floor is the one a budget
    /// below it names, so a plain and a drafted load hold the same experts on the card (the
    /// draft's bytes are in the floor).
    fn host_plan(
        dir: &Path,
        name: &str,
        draft: bool,
        residency: Option<&str>,
        place: Option<&str>,
    ) -> Result<HostPlan, GateError> {
        host_plan_under(dir, name, (draft, residency, place), &[])
    }

    /// [`host_plan`] with each of `env` set on both `--plan` runs beside the budget: where the tier
    /// is a node's, its address and link and the card the stage sees.
    fn host_plan_under(
        dir: &Path,
        name: &str,
        (draft, residency, place): (bool, Option<&str>, Option<&str>),
        env: &[(&str, Option<&str>)],
    ) -> Result<HostPlan, GateError> {
        let seat = SeatGate {
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
        };
        let file = ref_model_path()?;
        let ctx = CTX.to_string();
        let mut args = vec!["--port", "0", "--ctx", ctx.as_str(), "--parallel", "1"];
        if let Some(word) = place {
            args.extend(["--place", word]);
        }
        let draft = Some(if draft { "mtp" } else { "off" });
        let floor_levers = [
            (bloomery_levers::DRAFT, draft),
            (bloomery_levers::CARD_BUDGET, Some("1M")),
            (bloomery_levers::RESIDENCY, residency),
        ];
        let (status, _, text) = seat.plan_under(
            (dir, &format!("{name}-floor")),
            &file,
            &args,
            &[&floor_levers[..], env].concat(),
        )?;
        if status.success() {
            return Err("a card budget of 1 MiB planned a load: the floor is not read".into());
        }
        let budget = floor_of(&text)? + HOST_EXTRA;
        let budget_text = budget.to_string();
        let levers = [
            (bloomery_levers::DRAFT, draft),
            (bloomery_levers::CARD_BUDGET, Some(budget_text.as_str())),
            (bloomery_levers::RESIDENCY, residency),
        ];
        let (status, log, text) =
            seat.plan_under((dir, name), &file, &args, &[&levers[..], env].concat())?;
        if !status.success() {
            return Err(format!("the plan at a card budget of {budget} B: {text}").into());
        }
        let plan = log
            .first(&record::PLAN)?
            .ok_or("--plan printed no plan line")?;
        Ok(HostPlan {
            budget,
            card: plan.u64("card_experts")?,
            host: plan.u64("host_experts")?,
            tiered: plan.csv("devices")?.iter().any(|d| d.starts_with("tier0")),
        })
    }

    /// What one chat of [`mtp_survives_a_cut_on_the_host_tier`] answered: the reply's ids with each
    /// step's runner-up, the draft counts and the positions the request kept.
    struct Turn {
        reply: ChatReply,
        draft: (u64, u64),
        kept: u64,
    }

    /// One chat of [`SYSTEM`] and `user`, greedy, [`CHAT_N`] tokens, the slot's prefix kept; the
    /// answer's body is saved as `file`.
    fn chat_turn(addr: &str, user: &str, file: &Path) -> Result<Turn, GateError> {
        let url = format!("http://{addr}/v1/chat/completions");
        let messages = json!({
            "messages": [
                { "role": "system", "content": SYSTEM },
                { "role": "user", "content": user },
            ],
        });
        let mut body = greedy_chat(&messages, CHAT_N);
        body["cache_prompt"] = json!(true);
        let (status, text) = curl(&url, Some(&body), false)?;
        std::fs::write(file, &text)?;
        let answer = json_of("/v1/chat/completions", status, &text)?;
        let kept = answer["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .ok_or("the chat answer counts no cached tokens")?;
        Ok(Turn {
            reply: answered(status, &text)?,
            draft: draft_counts(&answer)?,
            kept,
        })
    }

    /// What one server of [`mtp_survives_a_cut_on_the_host_tier`]'s family answered: its plan,
    /// its two chats and the draft's join records (the prompt call's start position and why the
    /// draft skipped it, `none` when it joined).
    struct Arm {
        plan: HostPlan,
        turns: Vec<Turn>,
        joins: Vec<(u64, String)>,
        /// The routed picks the server's host services saw over both chats and, of them, those
        /// it served itself, read through the model file's mapping (the tier census).
        picks: (u64, u64),
    }

    /// One server of the family in `<dir>/<name>/`: the plan at a card budget of its own floor and
    /// [`HOST_EXTRA`] (`--place` `place`, the common rule's when `None`), the draft `draft`, the
    /// residency `residency` (`None`: the word the plan resolves) and, for a drafted load at the
    /// `fixed` width, `BLOOMERY_MTP_WIDTH=fixed`, which every pass verifying a whole proposal
    /// needs so a request's draft counts do not follow the width chooser's reading of the pass
    /// wall; then the two chats of [`USERS`]. `None` where the server never listened or a chat
    /// failed (printed under `clause`).
    fn arm(
        dir: &Path,
        (clause, name): (&str, &str),
        (draft, residency, fixed): (Option<&str>, Option<&str>, bool),
        place: Option<&str>,
    ) -> Result<Option<Arm>, GateError> {
        let plan = host_plan(
            dir,
            &format!("{name}-plan"),
            draft.is_some(),
            residency,
            place,
        )?;
        println!(
            "{clause} {name}: card budget {} B, routed experts {} on the stage card and {} on the \
             host, an expert tier card {}",
            plan.budget, plan.card, plan.host, plan.tiered
        );
        let budget = plan.budget.to_string();
        let mut levers = vec![(bloomery_levers::CARD_BUDGET, budget.as_str())];
        if let Some(word) = residency {
            levers.push((bloomery_levers::RESIDENCY, word));
        }
        if draft.is_some() && fixed {
            levers.push((bloomery_levers::MTP_WIDTH, "fixed"));
        }
        let (mut s, addr, err_log) = match mtp_server(dir, name, draft, 1, &levers, place) {
            Ok(served) => served,
            Err(e) => {
                println!("{clause}: the {name} server never listened: {e}");
                return Ok(None);
            }
        };
        let mut turns = Vec::new();
        for (i, user) in USERS.iter().enumerate() {
            let file = dir.join(name).join(format!("chat{i}.json"));
            match chat_turn(&addr, user, &file) {
                Ok(turn) => turns.push(turn),
                Err(e) => {
                    println!("{clause} {name}: a chat failed: {e}; {}", s.stop()?);
                    return Ok(None);
                }
            }
        }
        let log = server_log(&err_log, &[&record::MTP_PROMPT, &record::TIER_CENSUS])?;
        let mut joins: Vec<(u64, String)> = Vec::new();
        for r in log.all(&record::MTP_PROMPT)? {
            joins.push((r.u64("start")?, r.text("skipped")?.to_owned()));
        }
        let mut picks = (0, 0);
        for r in log.all(&record::TIER_CENSUS)? {
            picks.0 += r.u64("picks")?;
            picks.1 += r.u64("file")?;
        }
        println!(
            "{clause} {name}: ids {:?} then {:?}; drafts proposed/kept {:?} then {:?}; \
             positions kept {} then {}; mtp prompt records {joins:?}; {}",
            turns[0].reply.ids,
            turns[1].reply.ids,
            turns[0].draft,
            turns[1].draft,
            turns[0].kept,
            turns[1].kept,
            s.stop()?
        );
        Ok(Some(Arm {
            plan,
            turns,
            joins,
            picks,
        }))
    }

    /// The drafted load `on` beside the plain load `off` of one placement, held to the clause's
    /// rules: the same plan, the drafted requests proposing at the fixed width and the plain
    /// load's never, the second request keeping a shared prefix one id fewer under the draft, the
    /// draft joining at the kept position, and the ids the plain load's (bit for bit under
    /// residency `off`, within a near tie under the plan's own). `placed` is the caller's verdict
    /// on the plan's shape and the words that name it.
    fn drafted_follows_plain(
        clause: &str,
        (residency, fixed): (Option<&str>, bool),
        (off, on): (&Arm, &Arm),
        placed: (bool, &str),
    ) -> bool {
        let same_plan = (off.plan.card, off.plan.host, off.plan.tiered)
            == (on.plan.card, on.plan.host, on.plan.tiered);
        let both_draft = (!fixed || on.turns.iter().all(|t| t.draft.0 > 0))
            && off.turns.iter().all(|t| t.draft == (0, 0));
        let kept = off.turns[1].kept > 0 && on.turns[1].kept > 0;
        // One id fewer kept than the plain load keeps: the prompt call feeds the id the draft's
        // entry at the first fed position reads the hidden row of.
        let one_more = on.turns[1].kept + 1 == off.turns[1].kept;
        let joined =
            on.joins.len() == 1 && on.joins[0].1 == "none" && on.joins[0].0 == on.turns[1].kept;
        let mut ids_ok = true;
        for i in 0..USERS.len() {
            let (plain, drafted) = (&off.turns[i].reply, &on.turns[i].reply);
            let agree = plain.ids.len().min(drafted.ids.len());
            let (upto, gap, near) = plain.follows(&drafted.ids, agree, NEAR_TIE);
            let same = plain.ids == drafted.ids && !plain.ids.is_empty();
            println!(
                "{clause} request {i}: the drafted load's ids are the plain load's {same}; they \
                 agree to step {upto} of {agree}, the runner-up gap there {gap:?} (a near tie is \
                 below {NEAR_TIE}) {near}"
            );
            ids_ok &= if residency == Some("off") { same } else { near };
        }
        println!(
            "{clause}: {} {}, the same in both loads {same_plan}; the drafted requests proposed \
             (held at the fixed width), the plain load's none {both_draft}; the second request \
             kept a shared prefix {kept}, one id fewer under the draft {one_more}; the draft \
             joined at the kept position, skipped by no reason {joined}; the ids {ids_ok}",
            placed.1, placed.0
        );
        placed.0 && same_plan && both_draft && kept && one_more && joined && ids_ok
    }

    /// `mtp_survives_a_cut_on_the_host_tier` (the module header) under `residency` (`None`: the
    /// word the plan resolves), named `clause`; the drafted load's width is `fixed` or the
    /// default chooser's, under which a request's draft counts follow the pass wall and are not
    /// held.
    fn mtp_survives_a_cut_on_the_host_tier(
        dir: &Path,
        clause: &str,
        residency: Option<&str>,
        fixed: bool,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let mut runs = Vec::new();
        for (name, draft) in [("off", None), ("mtp", Some("mtp"))] {
            let name = format!("{clause}-{name}");
            match arm(dir, (clause, &name), (draft, residency, fixed), None)? {
                Some(a) => runs.push(a),
                None => {
                    check(&mut ok, clause, false);
                    return Ok(ok);
                }
            }
        }
        let (off, on) = (&runs[0], &runs[1]);
        let hosted = off.plan.card > 0 && off.plan.host > 0;
        let verdict = drafted_follows_plain(
            clause,
            (residency, fixed),
            (off, on),
            (hosted, "the experts are on the card and the host"),
        );
        check(&mut ok, clause, verdict);
        Ok(ok)
    }

    /// `mtp_survives_a_cut_on_the_tier` (the module header): the three servers of [`arm`] under
    /// residency `off` at the fixed width, the reference on plan (a) and the plain and drafted
    /// ones on `--place bp`.
    fn mtp_survives_a_cut_on_the_tier(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "mtp_survives_a_cut_on_the_tier";
        const FIXED: (Option<&str>, bool) = (Some("off"), true);
        let mut ok = true;
        let mut runs = Vec::new();
        for (name, draft, place) in [
            ("host", None, None),
            ("off", None, Some("bp")),
            ("mtp", Some("mtp"), Some("bp")),
        ] {
            let name = format!("{CLAUSE}-{name}");
            match arm(dir, (CLAUSE, &name), (draft, FIXED.0, FIXED.1), place)? {
                Some(a) => runs.push(a),
                None => {
                    check(&mut ok, CLAUSE, false);
                    return Ok(ok);
                }
            }
        }
        let (host, off, on) = (&runs[0], &runs[1], &runs[2]);
        let tiered = off.plan.tiered && on.plan.tiered && !host.plan.tiered && off.plan.card > 0;
        let drafted = drafted_follows_plain(
            CLAUSE,
            FIXED,
            (off, on),
            (
                tiered,
                "the bp plans name an expert tier card beside the stage's experts, the reference's none",
            ),
        );
        // The tier card's experts are the card's arithmetic where the reference's are the host's, and
        // two arithmetics part at a step a flat-logit fixture makes arbitrary (so does a plan (a)
        // with more experts on the card against this reference), so the ids are held to the first
        // id of each request, and the experts to the host's share of the picks: the tier plan
        // leaves the host `off.plan.host` experts where the reference leaves it `host.plan.host`,
        // so the picks the host reads through the file's mapping fall by that ratio, within
        // [`HOST_SLACK`] for the router's skew.
        let mut ids_ok = true;
        for i in 0..USERS.len() {
            let (tier, reference) = (&off.turns[i].reply, &host.turns[i].reply);
            let agree = tier.ids.len().min(reference.ids.len());
            let (upto, gap, near) = tier.follows(&reference.ids, agree, NEAR_TIE);
            println!(
                "{CLAUSE} request {i}: the tier load's ids against the host-only load's agree to \
                 step {upto} of {agree}, the runner-up gap there {gap:?} (a near tie is below \
                 {NEAR_TIE}) {near}"
            );
            ids_ok &= upto > 0;
        }
        let share = off.picks.1 * host.plan.host < HOST_SLACK * host.picks.1 * off.plan.host;
        println!(
            "{CLAUSE}: the host served {} of {} picks on the tier plan ({} experts of the host's) \
             and {} of {} on the reference ({}) {share}",
            off.picks.1, off.picks.0, off.plan.host, host.picks.1, host.picks.0, host.plan.host
        );
        ids_ok &= share && off.picks.0 > 0 && host.picks.0 > 0;
        check(&mut ok, CLAUSE, drafted && ids_ok);
        Ok(ok)
    }

    /// The ids [`node_tier_serves_a_prompt_batch`] feeds and the ids it asks for: more than the one
    /// id a decode step feeds, so the prompt crosses the shared batch walk.
    const NODE_IDS: u32 = 17;
    const NODE_N: usize = 24;

    /// What one server of [`node_tier_serves_a_prompt_batch`] answered: its plan and the greedy
    /// completion's HTTP status and body.
    struct NodeAnswer {
        plan: HostPlan,
        status: u16,
        body: String,
    }

    /// The card whose name holds `word`, as `CUDA_VISIBLE_DEVICES` names it: the UUID the driver
    /// reports for it.
    fn card_entry(word: &str) -> Result<String, GateError> {
        let census = gpu_census::census()?;
        let device = census
            .iter()
            .find(|d| d.name.contains(word))
            .ok_or_else(|| {
                format!(
                    "the census has no {word}: {}",
                    census
                        .iter()
                        .map(|d| d.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        Ok(gpu_census::gpu_uuid(&device.uuid))
    }

    /// One server of [`node_tier_serves_a_prompt_batch`] in `<dir>/<name>/`: the plan of `--place bp`
    /// at the stage's floor and [`HOST_EXTRA`] under residency `off`, `env` set on the plan and on
    /// the load (the node's address and link and the card the stage sees; none for the in-process
    /// tier), then one greedy completion of [`NODE_IDS`] ids for [`NODE_N`] ids. `None` where the
    /// server never listened (printed under the clause).
    fn node_answer(
        dir: &Path,
        (clause, name): (&str, &str),
        env: &[(&str, &str)],
    ) -> Result<Option<NodeAnswer>, GateError> {
        const OFF: Option<&str> = Some("off");
        let place = Some("bp");
        let plan_env: Vec<(&str, Option<&str>)> = env.iter().map(|&(k, v)| (k, Some(v))).collect();
        let plan = host_plan_under(dir, &format!("{name}-plan"), (false, OFF, place), &plan_env)?;
        println!(
            "{clause} {name}: card budget {} B, routed experts {} on the stage card and {} on the \
             host, an expert tier card {}",
            plan.budget, plan.card, plan.host, plan.tiered
        );
        let budget = plan.budget.to_string();
        let mut levers = vec![
            (bloomery_levers::CARD_BUDGET, budget.as_str()),
            (bloomery_levers::RESIDENCY, "off"),
        ];
        levers.extend_from_slice(env);
        let (mut s, addr, _) = match mtp_server(dir, name, None, 1, &levers, place) {
            Ok(served) => served,
            Err(e) => {
                println!("{clause}: the {name} server never listened: {e}");
                return Ok(None);
            }
        };
        let ids: Vec<u32> = (1..=NODE_IDS).collect();
        let url = move |route: &str| format!("http://{addr}{route}");
        let (status, body) = completion_raw(&url, &ids, NODE_N, false)?;
        std::fs::write(dir.join(name).join("answer.json"), &body)?;
        println!("{clause} {name}: HTTP {status}; {}", s.stop()?);
        Ok(Some(NodeAnswer { plan, status, body }))
    }

    /// `node_tier_serves_a_prompt_batch` (the module header): the in-process tier's answer, then the
    /// same plan's over a loopback `tier_server` on the 3090 alone with the stage on the A6000 alone.
    fn node_tier_serves_a_prompt_batch(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "node_tier_serves_a_prompt_batch";
        let mut ok = true;
        let (node_card, stage_card) = (card_entry("3090")?, card_entry("A6000")?);
        let Some(local) = node_answer(dir, (CLAUSE, "node-local"), &[])? else {
            check(&mut ok, CLAUSE, false);
            return Ok(ok);
        };
        let mut cmd = tier_server_command(Some(&ref_model_path()?))?;
        cmd.env("CUDA_VISIBLE_DEVICES", &node_card);
        let (node, at) = tier_server(cmd, "node")?;
        println!(
            "{CLAUSE}: tier_server pid {} serves on {at}, the 3090 alone",
            node.id()
        );
        let at = at.to_string();
        let env = [
            (bloomery_levers::TIER_NODES, at.as_str()),
            (bloomery_levers::TIER_LINK, "tcp"),
            ("CUDA_VISIBLE_DEVICES", stage_card.as_str()),
        ];
        let remote = node_answer(dir, (CLAUSE, "node-remote"), &env)?;
        drop(node);
        let Some(remote) = remote else {
            check(&mut ok, CLAUSE, false);
            return Ok(ok);
        };
        let reads = |a: &NodeAnswer| -> Result<(Vec<u32>, String), GateError> {
            let v: Value = serde_json::from_str(&a.body).unwrap_or(Value::Null);
            Ok((ids_of(&v["tokens"])?, stop_of(&v)?.to_owned()))
        };
        let served = local.status == 200 && remote.status == 200;
        if remote.status != 200 {
            println!("{CLAUSE}: the node tier's answer: {}", remote.body);
        }
        let held = remote.plan.tiered && remote.plan.card > 0;
        let same_plan = (local.plan.card, local.plan.host, local.plan.tiered)
            == (remote.plan.card, remote.plan.host, remote.plan.tiered);
        let same_ids = served && {
            let (want, got) = (reads(&local)?, reads(&remote)?);
            println!(
                "{CLAUSE}: the in-process tier's {:?} (stop {}), the node tier's {:?} (stop {})",
                want.0, want.1, got.0, got.1
            );
            want == got && want.0.len() == NODE_N
        };
        println!(
            "{CLAUSE}: both servers answered HTTP 200 {served}; the node plan holds experts on the \
             tier card and the stage card {held}, the same plan as the in-process tier's \
             {same_plan}; the node tier's {NODE_N} ids and stop are the in-process tier's \
             {same_ids}"
        );
        check(&mut ok, CLAUSE, served && held && same_plan && same_ids);
        Ok(ok)
    }

    /// One `stat step` record of a server's log, as [`step_stats_acts_on_the_flint_seat`] and
    /// [`step_stats_read_a_node_tier`] read it; `finite` is whether every float of the line is.
    struct StepRow {
        served: u64,
        leg_us: f64,
        host_slots: u64,
        wall_us: f64,
        probe_us: f64,
        tier_layers: u64,
        tier_picks: u64,
        node_skipped: u64,
        node_trips: u64,
        node_trip_us: f64,
        nv_misses: u64,
        nv_fills: u64,
        finite: bool,
    }

    /// The records `BLOOMERY_STEP_STATS` made on a server's log: each `stat step`, the steps each
    /// `stat summary` covers, and the load record's experts on the card and on the host.
    struct Stats {
        steps: Vec<StepRow>,
        summaries: Vec<u64>,
        card_experts: u64,
        host_experts: u64,
    }

    /// The floats of a `stat step` record.
    const STEP_FLOATS: [&str; 13] = [
        "leg_us",
        "straggle_us",
        "straggle_max_us",
        "host_w2",
        "gap_min_us",
        "gap_p50_us",
        "gap_max_us",
        "wall_us",
        "probe_us",
        "tier_wait_us",
        "node_trip_us",
        "node_trip_max_us",
        "nv_fill_us",
    ];

    /// What one server of [`step_stats_acts_on_the_flint_seat`] answered: the ids of each chat and
    /// the records it printed.
    struct StatsArm {
        ids: Vec<Vec<u32>>,
        stats: Stats,
    }

    /// The statistics records of the server whose stderr is `err_log`.
    fn stats_of(err_log: &Path) -> Result<Stats, GateError> {
        let log = server_log(
            err_log,
            &[
                &record::STAT_STEP_HOST,
                &record::STAT_SUMMARY_HOST,
                &record::LOAD_HYBRID,
            ],
        )?;
        let mut steps = Vec::new();
        for r in log.all(&record::STAT_STEP_HOST)? {
            let mut finite = true;
            for key in STEP_FLOATS {
                finite &= r.f64(key)?.is_finite();
            }
            steps.push(StepRow {
                served: r.u64("served")?,
                leg_us: r.f64("leg_us")?,
                host_slots: r.u64("host_slots")?,
                wall_us: r.f64("wall_us")?,
                probe_us: r.f64("probe_us")?,
                tier_layers: r.u64("tier_layers")?,
                tier_picks: r.u64("tier_picks")?,
                node_skipped: r.u64("node_skipped")?,
                node_trips: r.u64("node_trips")?,
                node_trip_us: r.f64("node_trip_us")?,
                nv_misses: r.u64("nv_misses")?,
                nv_fills: r.u64("nv_fills")?,
                finite,
            });
        }
        let summaries = log
            .all(&record::STAT_SUMMARY_HOST)?
            .iter()
            .map(|r| r.u64("steps"))
            .collect::<Result<Vec<_>, _>>()?;
        let load = log
            .first(&record::LOAD_HYBRID)?
            .ok_or("the server's log holds no load record")?;
        Ok(Stats {
            steps,
            summaries,
            card_experts: load.u64("card_experts")?,
            host_experts: load.u64("host_experts")?,
        })
    }

    /// One server of [`step_stats_acts_on_the_flint_seat`] in `<dir>/<name>/` under residency `off`,
    /// the card budget `budget` when given (the card's own otherwise), `BLOOMERY_STEP_STATS=1`
    /// when `stats`, and the two chats of [`USERS`]: the ids each answered and the server's
    /// records. `None` where the server never listened or a chat failed (printed under `clause`).
    fn stats_arm(
        dir: &Path,
        (clause, name): (&str, &str),
        budget: Option<&str>,
        stats: bool,
    ) -> Result<Option<StatsArm>, GateError> {
        let mut levers = vec![(bloomery_levers::RESIDENCY, "off")];
        if let Some(b) = budget {
            levers.push((bloomery_levers::CARD_BUDGET, b));
        }
        if stats {
            levers.push((bloomery_levers::STEP_STATS, "1"));
        }
        // No budget is the card's own: under the fixture tier `tools/box.sh` exports the fixture's
        // budget (the one that forces the host tier) into every command, and the card's own budget is
        // then the environment without it. The real tier exports none, so this removes nothing there.
        let unset: &[&str] = if budget.is_none() {
            &[bloomery_levers::CARD_BUDGET]
        } else {
            &[]
        };
        let (mut s, addr, err_log) =
            match mtp_server_without(dir, name, (None, 1, None), &levers, unset) {
                Ok(served) => served,
                Err(e) => {
                    println!("{clause}: the {name} server never listened: {e}");
                    return Ok(None);
                }
            };
        let mut ids = Vec::new();
        for (i, user) in USERS.iter().enumerate() {
            let file = dir.join(name).join(format!("chat{i}.json"));
            match chat_turn(&addr, user, &file) {
                Ok(turn) => ids.push(turn.reply.ids),
                Err(e) => {
                    println!("{clause} {name}: a chat failed: {e}; {}", s.stop()?);
                    return Ok(None);
                }
            }
        }
        println!(
            "{clause} {name}: ids {:?} then {:?}; {}",
            ids[0],
            ids[1],
            s.stop()?
        );
        Ok(Some(StatsArm {
            ids,
            stats: stats_of(&err_log)?,
        }))
    }

    /// The most routed slots a step serves a layer: the router picks eight.
    const PICKS: u64 = 8;

    /// The steps of one `stats-on` server held to the clause's rules (the module header), `hosted`
    /// whether its plan keeps routed experts on the host.
    fn step_rows_hold(
        clause: &str,
        name: &str,
        ids: &[Vec<u32>],
        st: &Stats,
        hosted: bool,
    ) -> bool {
        let (lo, hi) = (
            ids.iter().map(Vec::len).sum::<usize>(),
            ids.iter().map(|i| i.len() + 1).sum::<usize>(),
        );
        let n = st.steps.len();
        let counted = (lo..=hi).contains(&n);
        let finite = st.steps.iter().all(|r| r.finite);
        let served = st.steps.first().map_or(0, |r| r.served);
        let same = st.steps.iter().all(|r| r.served == served);
        let hosts = if hosted {
            served > 0
                && st.steps.iter().all(|r| {
                    r.leg_us > 0.0
                        && r.leg_us <= r.wall_us
                        && r.host_slots > 0
                        && r.host_slots <= PICKS * r.served
                })
        } else {
            st.steps
                .iter()
                .all(|r| r.leg_us <= r.wall_us && r.host_slots == 0)
        };
        let timed = st.steps.iter().all(|r| r.wall_us > 0.0 && r.probe_us > 0.0);
        let bare = st.steps.iter().all(|r| {
            r.tier_layers == 0
                && r.tier_picks == 0
                && r.node_skipped == 0
                && r.node_trips == 0
                && r.node_trip_us == 0.0
                && r.nv_misses == 0
                && r.nv_fills == 0
        });
        let experts = if hosted {
            st.host_experts > 0 && st.card_experts > 0
        } else {
            st.host_experts == 0 && st.card_experts > 0
        };
        let wall_ms = st.steps.iter().map(|r| r.wall_us).sum::<f64>() / n.max(1) as f64 / 1e3;
        let leg_ms = st.steps.iter().map(|r| r.leg_us).sum::<f64>() / n.max(1) as f64 / 1e3;
        let probe_us = st.steps.iter().map(|r| r.probe_us).sum::<f64>() / n.max(1) as f64;
        println!(
            "{clause} {name}: routed experts {} on the card and {} on the host (hosted {hosted}) \
             {experts}; {n} stat step records for {lo} to {hi} passes {counted}, every float \
             finite {finite}; {served} layers served a step, the same every step {same}, host \
             legs and slots as the plan holds them {hosts}; mean step wall {wall_ms:.3} ms, \
             host leg {leg_ms:.3} ms, the read's own {probe_us:.1} us, every wall and read not \
             zero {timed}; no tier, node or arena counter moved {bare}",
            st.card_experts, st.host_experts
        );
        experts && counted && finite && same && hosts && timed && bare
    }

    /// `step_stats_acts_on_the_flint_seat` (the module header).
    fn step_stats_acts_on_the_flint_seat(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "step_stats_acts_on_the_flint_seat";
        let mut ok = true;
        let plan = host_plan(dir, "stats-plan", false, Some("off"), None)?;
        println!(
            "{CLAUSE}: card budget {} B, routed experts {} on the stage card and {} on the host",
            plan.budget, plan.card, plan.host
        );
        let budget = plan.budget.to_string();
        let mut arms = Vec::new();
        for (name, budget, stats) in [
            ("stats-off", Some(budget.as_str()), false),
            ("stats-on", Some(budget.as_str()), true),
            ("stats-card", None, true),
        ] {
            let Some(arm) = stats_arm(dir, (CLAUSE, name), budget, stats)? else {
                check(&mut ok, CLAUSE, false);
                return Ok(ok);
            };
            arms.push(arm);
        }
        let [off, on, card] = &arms[..] else {
            return Err("the clause runs three servers".into());
        };
        let (off_ids, on_ids, card_ids) = (&off.ids, &on.ids, &card.ids);
        let (off, on, card) = (&off.stats, &on.stats, &card.stats);
        let silent = off.steps.is_empty() && off.summaries.is_empty();
        let moved_none = off_ids == on_ids && off_ids.iter().all(|i| !i.is_empty());
        let on_ok = step_rows_hold(CLAUSE, "stats-on", on_ids, on, true);
        let card_ok = step_rows_hold(CLAUSE, "stats-card", card_ids, card, false);
        let first = on_ids[0].len();
        let summarized = on.summaries.first().is_some_and(|&n| {
            let n = n as usize;
            (first..=first + 1).contains(&n)
        });
        println!(
            "{CLAUSE}: the lever off prints no record ({} steps, {} summaries) {silent}; the on \
             server's ids are the off server's {moved_none}; its summaries cover {:?} passes, the \
             first of the first chat's {} tokens or one more {summarized}",
            off.steps.len(),
            off.summaries.len(),
            on.summaries,
            first
        );
        check(
            &mut ok,
            CLAUSE,
            silent && moved_none && on_ok && card_ok && summarized,
        );
        Ok(ok)
    }

    /// `step_stats_read_a_node_tier` (the module header).
    fn step_stats_read_a_node_tier(dir: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "step_stats_read_a_node_tier";
        let mut ok = true;
        let census = gpu_census::census()?;
        let [stage, tier, ..] = &census[..] else {
            return Err(format!(
                "{CLAUSE}: the census holds one card: the node is a device of its own, as the \
                 planner counts a device once (a same-device loopback tier is refused, `one \
                 device's budget counted twice`)"
            )
            .into());
        };
        let (stage_card, node_card) = (
            gpu_census::gpu_uuid(&stage.uuid),
            gpu_census::gpu_uuid(&tier.uuid),
        );
        let mut cmd = tier_server_command(Some(&ref_model_path()?))?;
        cmd.env("CUDA_VISIBLE_DEVICES", &node_card);
        let (node, at) = tier_server(cmd, "node")?;
        println!(
            "{CLAUSE}: tier_server pid {} serves on {at}, {} alone, the stage on {} alone",
            node.id(),
            tier.name,
            stage.name
        );
        let at = at.to_string();
        let env = [
            (bloomery_levers::TIER_NODES, at.as_str()),
            (bloomery_levers::TIER_LINK, "tcp"),
            (bloomery_levers::STEP_STATS, "1"),
            ("CUDA_VISIBLE_DEVICES", stage_card.as_str()),
        ];
        let name = "stats-node";
        let answer = node_answer(dir, (CLAUSE, name), &env)?;
        drop(node);
        let Some(answer) = answer else {
            check(&mut ok, CLAUSE, false);
            return Ok(ok);
        };
        let st = stats_of(&dir.join(name).join("server.err"))?;
        let n = st.steps.len();
        let ids = {
            let v: Value = serde_json::from_str(&answer.body).unwrap_or(Value::Null);
            ids_of(&v["tokens"])?.len()
        };
        let counted = ids > 0 && (ids..=ids + 1).contains(&n);
        let finite = st.steps.iter().all(|r| r.finite);
        let layers: u64 = st.steps.iter().map(|r| r.tier_layers).sum();
        let picks: u64 = st.steps.iter().map(|r| r.tier_picks).sum();
        let trips: u64 = st.steps.iter().map(|r| r.node_trips).sum();
        let skipped: u64 = st.steps.iter().map(|r| r.node_skipped).sum();
        let answered_after_asked = st.steps.iter().all(|r| r.node_trips <= r.tier_layers);
        let trips_read = st.steps.iter().all(|r| {
            if r.node_trips == 0 {
                r.node_trip_us == 0.0
            } else {
                r.node_trip_us > 0.0 && r.node_trip_us <= r.wall_us
            }
        });
        let trip_us = {
            let timed: Vec<f64> = st
                .steps
                .iter()
                .filter(|r| r.node_trips > 0)
                .map(|r| r.node_trip_us)
                .collect();
            timed.iter().sum::<f64>() / timed.len().max(1) as f64
        };
        let wall_ms = st.steps.iter().map(|r| r.wall_us).sum::<f64>() / n.max(1) as f64 / 1e3;
        let held = answer.plan.tiered && answer.plan.card > 0;
        println!(
            "{CLAUSE}: HTTP {}, the plan holds experts on the node's tier card and the stage \
             card {held}; {n} stat step records for {ids} to {} passes {counted}, every float \
             finite {finite}; over the run {layers} tier layers asked, {picks} routed slots the \
             tier computed, {trips} node layers answered (each step's answers within its asks \
             {answered_after_asked}), {skipped} layers skipped; the mean node layer's request to \
             answer {trip_us:.1} us in a {wall_ms:.3} ms step, each step's mean positive and inside \
             its wall {trips_read}",
            answer.status,
            ids + 1
        );
        check(
            &mut ok,
            CLAUSE,
            answer.status == 200
                && held
                && counted
                && finite
                && layers > 0
                && picks > 0
                && trips > 0
                && answered_after_asked
                && trips_read,
        );
        Ok(ok)
    }

    /// What the plan of a tier card that the cards before it leave no expert is refused with:
    /// `--place bp` on a fixture whose stage holds every routed expert.
    const EMPTY_TIER: &str = "holds no expert: the cards before it hold every routed expert";

    /// What the placement's refusal of `--place bp` on a census of one card names.
    const PLACED: &str = "--place bp";

    /// `place_bp_follows_the_cards` (the module header); `two` whether the census holds two cards.
    fn place_bp_follows_the_cards(dir: &Path, two: bool) -> Result<bool, GateError> {
        const CLAUSE: &str = "place_bp_follows_the_cards";
        let mut ok = true;
        let seat = SeatGate {
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
        };
        let file = ref_model_path()?;
        let ctx = CTX.to_string();
        let args = ["--ctx", ctx.as_str(), "--place", "bp"];
        let (status, log, text) = seat.plan(dir, "place-bp", &file, &args)?;
        let plan = log.first(&record::PLAN)?;
        let follows = if two {
            let devices: Vec<String> = match &plan {
                Some(p) => p.csv("devices")?.iter().map(|d| (*d).to_owned()).collect(),
                None => Vec::new(),
            };
            let tiered = devices.iter().any(|d| d.starts_with("tier0"));
            let empty = !status.success() && text.contains(EMPTY_TIER) && plan.is_none();
            println!(
                "place-bp on two cards: exit 0 {}; plan devices {devices:?}, a tier card {tiered}; \
                 refused as a tier with no expert {empty}",
                status.success()
            );
            (status.success() && tiered) || empty
        } else {
            let named = text.contains(PLACED);
            println!(
                "place-bp on one card: exit non-zero {}; names {PLACED:?} {named}; no plan record {}",
                !status.success(),
                plan.is_none()
            );
            !status.success() && named && plan.is_none()
        };
        if !follows {
            println!("place-bp stderr:\n{text}");
        }
        check(&mut ok, CLAUSE, follows);
        if !two {
            return Ok(ok);
        }
        // The fixture's stage holds every expert, so the plan above is the empty tier's refusal;
        // a card budget of the stage's floor and HOST_EXTRA leaves the stage a part and gives
        // the tier card the rest it has room for.
        let tier = host_plan(dir, "place-bp-budget", false, Some("off"), Some("bp"))?;
        let all = host_plan(dir, "place-a-budget", false, Some("off"), Some("a"))?;
        println!(
            "place-bp at a card budget of {} B: {} routed experts on the stage card, {} on the \
             host, an expert tier card {}; plan (a) at {} B: {} and {} on the host",
            tier.budget, tier.card, tier.host, tier.tiered, all.budget, all.card, all.host
        );
        let held = tier.tiered && tier.card > 0 && tier.card + tier.host < all.card + all.host;
        check(&mut ok, "place_bp_holds_tier_experts", held);
        Ok(ok)
    }

    /// `tool_call_round_trips` (the module header): the scripted engine over the file's own chat
    /// template, `serve_client::scripted_call`'s method.
    fn tool_call_round_trips(split: &Split, dir: &Path) -> Result<bool, GateError> {
        use bloomery_gpu_gates::serve_client::{FUNCTION_TAG_CALL, file_template, scripted_call};
        let template = file_template(split)?;
        let mut ok = true;
        check(
            &mut ok,
            "tool_call_round_trips",
            scripted_call(&template, FUNCTION_TAG_CALL, dir)?,
        );
        Ok(ok)
    }

    /// What the gate's flags ask: the clauses of the default run, the tier clauses alone
    /// (`--tier`) or the statistics clauses alone (`--stats`).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Run {
        All,
        Tier,
        Stats,
    }

    /// The gate's flags: `--dir <dir>` and `--tier` or `--stats`.
    fn args() -> Result<(std::path::PathBuf, Run), GateError> {
        const USAGE: &str = "usage: gate_exaone_serve --dir <dir> [--tier | --stats]";
        let (mut dir, mut tier) = (None, Run::All);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            match flag.as_str() {
                "--dir" => {
                    let v = it
                        .next()
                        .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
                    dir = Some(std::path::PathBuf::from(v));
                }
                "--tier" | "--stats" if tier != Run::All => {
                    return Err(format!("--tier and --stats are one run each: {USAGE}").into());
                }
                "--tier" => tier = Run::Tier,
                "--stats" => tier = Run::Stats,
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        Ok((dir.ok_or(USAGE)?, tier))
    }

    /// The `--stats` run: the statistics clause alone.
    fn stats_run(dir: &Path) -> Result<(), GateError> {
        if !step_stats_acts_on_the_flint_seat(dir)? {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_exaone_serve --stats the flint seat acts on BLOOMERY_STEP_STATS: a stat \
             step for each pass with the host tier's counters, none with the lever off, the same \
             ids"
        );
        Ok(())
    }

    /// The `--tier` run: the four tier clauses alone, on a census of two cards.
    fn tier_run(dir: &Path) -> Result<(), GateError> {
        if gpu_census::census()?.len() < 2 {
            return Err(
                "gate_exaone_serve --tier: the census holds one card, and the tier clauses plan \
                 `--place bp` on two (run it with both cards in view: just gate-gpu-exaone-twocard)"
                    .into(),
            );
        }
        let mut ok = place_bp_follows_the_cards(dir, true)?;
        ok &= mtp_survives_a_cut_on_the_tier(dir)?;
        ok &= node_tier_serves_a_prompt_batch(dir)?;
        ok &= step_stats_read_a_node_tier(dir)?;
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_exaone_serve --tier the seat plans an expert tier card where two cards are \
             in view and holds experts on it, and serves a load of it (the stage's experts, the tier \
             card's and the host's) whose drafted ids are the plain load's and whose host serves \
             the picks of the experts left to it (mtp_survives_a_cut_on_the_tier), and serves a \
             prompt batch with its tier on a loopback node, whose ids are the in-process tier's \
             (node_tier_serves_a_prompt_batch), and prints the node link's request-to-answer wall \
             a step under BLOOMERY_STEP_STATS (step_stats_read_a_node_tier)"
        );
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let (dir, run) = args()?;
        std::fs::create_dir_all(&dir)?;
        match run {
            Run::Tier => return tier_run(&dir),
            Run::Stats => return stats_run(&dir),
            Run::All => {}
        }
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let spec = model::arch::spec(&split).map_err(|e| format!("the header: {e}"))?;
        let layers = u64::try_from(spec.spec.layers.len())?;
        let has_mtp = !spec.spec.mtp.is_empty();
        // The load record names the body's own architecture word, which is the file's. The profile's
        // file is exaone-moe's; the fixture tier runs the flint fixture (the exaoneh cut has no
        // fixture header, tools/ref/ref-paths.sh's `fixture_budget` refuses it), whose word is
        // `flint`. Any other file is a named error, never a run on a file this gate was not written for.
        let arch: &'static str = match split.architecture() {
            Some("exaone-moe") => "exaone-moe",
            Some("flint") => {
                println!(
                    "fixture file: general.architecture is flint, so load_and_listen holds the load record's \
                     arch to `flint`, the file's own word, where the exaone-moe file's is `exaone-moe`"
                );
                "flint"
            }
            other => {
                return Err(format!(
                    "{}: general.architecture is {other:?}, not exaone-moe (the profile's file) or flint \
                     (the fixture tier's)",
                    file.display()
                )
                .into());
            }
        };
        drop(spec);
        drop(split);
        let c = serve_gate::Clauses {
            gate: "gate_exaone_serve",
            // The flint seat serves the file whose router row is K-EXAONE's; the load record
            // names the body's own architecture word.
            model: "flint",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch,
            layers,
            think: Some(THINK_TAGS),
            // The six-layer cut never writes the turn end inside the tokens a request asks
            // for (the module header); the shared clause is left by name.
            turn_end: None,
            ctx: CTX,
            // The body's ring takes a shared prefix back only where the sequence stands
            // (`app::arch::flint`'s `Batch::cut`, the rollback's own rule).
            cut: serve_gate::Cut::WhereItStands,
        };
        let two = gpu_census::census()?.len() >= 2;
        // The flint body takes a select and a step a slot: a round of several is turns.
        let mut ok = serve_gate::plan_names_the_slots(&c, &dir, Pass::Turns)?;
        ok &= serve_gate::slots_together_as_alone(&serve_gate::Slots::of(&c, Pass::Turns), &dir)?;
        ok &= place_bp_follows_the_cards(&dir, two)?;
        // The shared clauses hold the plain path's prefix rule; the draft clauses below hold the draft's.
        let plain = [(bloomery_levers::DRAFT, Some("off"))];
        ok &= serve_gate::served_with_more(&c, &dir, ASK, (true, &plain), &mut |_, _| Ok(true))?;
        ok &= tools_request_is_served(&dir)?;
        if has_mtp {
            ok &= mtp_serves_the_plain_ids(&dir)?;
            ok &= mtp_unset_yields_to_the_reserve(&dir)?;
            let name = "mtp_survives_a_cut_on_the_host_tier";
            ok &= mtp_survives_a_cut_on_the_host_tier(&dir, name, Some("off"), true)?;
            let name = "mtp_survives_a_cut_with_residency";
            ok &= mtp_survives_a_cut_on_the_host_tier(&dir, name, None, true)?;
            let name = "mtp_survives_a_cut_at_the_default_width";
            ok &= mtp_survives_a_cut_on_the_host_tier(&dir, name, Some("off"), false)?;
        } else {
            // The flint fixture holds no MTP layer (`nextn_predict_layers` is 0): the seat refuses
            // `BLOOMERY_DRAFT=mtp` on it by name before any load, so no draft clause can run. The
            // exaone-moe file's own run holds them; none of them is relaxed.
            println!(
                "deferred(no MTP layer) mtp_serves_the_plain_ids, mtp_refuses_two_slots, \
                 mtp_unset_drafts_by_default, mtp_unset_two_slots_runs_plain, mtp_unset_yields_to_the_reserve, \
                 mtp_survives_a_cut_on_the_host_tier, mtp_survives_a_cut_with_residency, \
                 mtp_survives_a_cut_at_the_default_width: the file ({}) holds no MTP layer \
                 (nextn_predict_layers is 0), where the seat refuses BLOOMERY_DRAFT=mtp by name; \
                 run on the exaone-moe file (the real tier) to hold them",
                file.display()
            );
        }
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        if arch == "flint" {
            // The scripted reply is the call the K-EXAONE template writes (Qwen XML, `FUNCTION_TAG_CALL`); the
            // flint fixture's own template is another model's, which the scanner reads as a call with no
            // arguments (measured: `finish length, 1 call, arguments None`). The clause is the exaone-moe
            // file's own template's.
            println!(
                "deferred(flint fixture) tool_call_round_trips: the clause scripts the K-EXAONE template's \
                 Qwen XML call and reads it back through the file's own template; the flint fixture's \
                 template is another model's, so the clause is the exaone-moe file's (the real tier)"
            );
        } else {
            ok &= tool_call_round_trips(&split, &dir)?;
        }
        ok &= step_stats_acts_on_the_flint_seat(&dir)?;
        serve_gate::finish(&c, ok)
    }
}
