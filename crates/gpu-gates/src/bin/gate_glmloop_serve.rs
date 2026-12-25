//! `gate_glmloop_serve` — the GLM-5.4 seat of `bloomery-serve` against the model it serves, on the
//! `glm_loop` file of the profile (`BLOOMERY_REF_MODEL`; the cut's GGUF under the fixture tier).
//!
//!     gate_glmloop_serve --dir <dir>
//!
//! Every server is `bloomery-serve --model glmloop -m <file> …` beside this binary,
//! `BLOOMERY_REF_MODEL` removed from its environment. Logs per server in `<dir>/<name>/`.
//!
//! A second slot is refused by name (the body's rings hold one sequence), which `bloomery-serve`'s own
//! test holds. The clauses are the shared ones (`shared/serve_gate.rs`) at the seat's facts: the seat
//! loads the file at the context it was asked for, prints its residency word (the servers run
//! `BLOOMERY_RESIDENCY=off`: the machine moves experts with the history of requests, and a value then
//! differs by which leg summed it), answers a chat turn, and keeps the prefix a request shares with the slot by the
//! body's cut: by position within the ring's reach and at a prompt call's checkpoints past it, its
//! answers judged here ([`serve_gate::Cut::CheckpointBand`]). The reasoning split and the turn end read
//! what the model writes, which the cut does not: they are the real file's (`Tag::FileBound`).
//!
//! `tool_call_is_parsed`: a server over a scripted engine whose every reply is a call in the template's
//! own markup ([`SCRIPTED_CALL`]), with the file's chat template, asked one tool turn, answers one call
//! `get_weather` of Seoul (`serve_client::scripted_call`); no model's reply is read. FAIL-first: a reply
//! in the Qwen XML markup is no call of this template, and the clause is red.
//!
//! `stepped_rows_answer_as_a_unit`: a prompt no clause before it fed ([`STEPPED_TEXT`]: over one they
//! fed, the slot's older rows are the same text's and hide a row that was not written), its reply's ids
//! and a question after them, on the live slot, which keeps the rows that reply wrote a step at a time,
//! and on an empty slot, which feeds them as one unit. The slot keeps every id of that reply but its
//! last, which the request after it feeds. A unit's row is the step's within a band
//! (`gate_glmloop_e2e`), so on the cut, up to the first id that differs, every logprob the two runs
//! both name is within [`APART_CUT`], and that id is the empty slot's runner-up within twice it, as
//! each of the two best moves by at most that (`serve_client::ChatReply::follows`). The whole file's
//! readings are printed and not judged ([`APART_CUT`]). FAIL-first: steps whose second walk writes
//! every row to one ring slot.
//!
//! `deep_cut_returns_to_a_checkpoint`: the shared clauses' cuts lie within the ring's reach and go back
//! by position; this one lies past it. A prompt of [`DEEP`] ids that shares its first [`DEEP_LED`] with
//! the slot, as a chat's later turn does, runs one call from there, and it and its reply leave the ring
//! without the rows a request that shares [`DEEP_SHARED`] of them reads next. So that request keeps the
//! call's checkpoint at its last unit's start, [`DEEP_KEPT`], and its tokens' probabilities are the
//! ones the same request writes with the cache off, value for value: from nine rows up a unit's bits do
//! not depend on where it is cut. FAIL-first: a checkpoint put back without its rows keeps the same
//! count and writes other probabilities; a sequence of the common budget alone has no slot for that
//! start and keeps [`DEEP_LED`].
//!
//! `requests_move_experts`: a server of its own with `BLOOMERY_RESIDENCY` unset, on a card budget that
//! leaves about half of a small file's experts to the host. It resolves the serving word; a second turn
//! keeps every id of the first and its reply but the last; a deep cut goes back to its checkpoint as
//! above; a stream whose client hangs up ends short of its tokens and the next request is answered; and
//! over the requests flips landed (`BLOOMERY_STEP_STATS`'s `residency pass` records). It compares no ids:
//! a value depends on which leg summed it. FAIL-first: a server under `BLOOMERY_RESIDENCY=off` resolves
//! no serving word and lands none.

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glmloop_serve", gate::run())
}

#[cfg(not(all(feature = "deepseek41", feature = "glmloop")))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_glmloop_serve: build with --features deepseek41,glmloop");
    std::process::ExitCode::from(64)
}

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
mod gate {
    use std::io::{BufRead, BufReader, Write};
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use bloomery_gpu_gates::serve_client::{
        ChatReply, SeatGate, Served, check, completion, curl, file_template, json_of, metric,
        repeated_ids, residency_lever_resolved, scripted_call, server_log, tokenized,
    };
    use bloomery_gpu_gates::{GateError, record, ref_model_path, tier};
    use gguf::Split;
    use model::arch::glm_loop::place::PlanInputs;
    use serde_json::{Value, json};

    use crate::serve_gate;

    /// The slot's positions the server is asked for.
    const CTX: u64 = 4096;

    /// The token that closes the model's turn, as its vocabulary spells it: the next turn's own.
    const TURN_END: &str = "<|user|>";

    /// The call `tool_call_is_parsed` scripts, after the close of the span the generation prompt opens.
    const SCRIPTED_CALL: &str = "</think><tool_call>get_weather<arg_key>city</arg_key>\
        <arg_value>Seoul</arg_value></tool_call>";

    /// The logprobs a token of a [`probed`] answer names.
    const PROBS: usize = 5;

    /// The prompt of `stepped_rows_answer_as_a_unit` and what follows its reply.
    const STEPPED_TEXT: &str = "A potter in the hill town fired his kiln twice a year. In spring he \
        made bowls for the market, plain and grey, and in autumn he made one large jar that he never \
        sold. The neighbours guessed at what the jars were for: some said rain, some said letters, and \
        a child said they held the sound of the bell that was lost in the flood. When the potter grew \
        old he";
    const STEPPED_ASK: &str = " The child, grown by then, opened the first jar and";
    /// The tokens each run of it makes.
    const STEPPED_TOKENS: usize = 64;
    /// The largest difference of a logprob between a row kept as steps wrote it and one a unit wrote, on
    /// the cut.
    // PIN(2026-12-24, RTX 5090): twice the 0.0253 read; the mutant above reads 0.206.
    //
    // The whole file has no band, its readings are printed: its depth and expert flips carry a rounding
    // further (1.227 read on the released model's Q3_K file over 292 logprobs of 64 tokens, the median
    // 0.165, the largest at an id of logprob -9; 0.749 on its IQ2_XXS mix), and no wrong row was read
    // there to show a band over that spread red. The spread is a rounding's: on the Q3_K file a
    // 257-id prompt as a unit against all steps moves ln PPL by -0.0088 +- 0.0086 and +0.0050 +- 0.0135
    // on two texts of 255 positions.
    const APART_CUT: f64 = 0.05;

    /// The ids the deep cut's first prompt shares with what the slot holds, where its call starts.
    const DEEP_LED: usize = 16;
    /// The deep cut's first prompt: past them three units of 512 less one, the last id stepped.
    const DEEP: usize = DEEP_LED + 1536;
    /// The start of that call's last unit, the checkpoint the cut returns to.
    const DEEP_KEPT: usize = DEEP_LED + 1024;
    /// The ids the second request shares with the first: past the checkpoint, and short of the ring's
    /// reach (512 positions below the highest written) once [`DEEP_REPLY_LEAST`] tokens are written.
    const DEEP_SHARED: usize = DEEP_KEPT + 6;
    /// The first request's reply, and the least of it the cut needs.
    const DEEP_REPLY: usize = 160;
    const DEEP_REPLY_LEAST: usize = 16;
    /// What the second request adds to the shared ids, and the tokens it makes.
    const DEEP_TAIL: usize = 64;
    const DEEP_TOKENS: usize = 16;
    /// The tokens the hung-up stream asks, and the event its client leaves at.
    const HUNG_ASKED: usize = 1024;
    const HUNG_AT: usize = 8;
    const DEEP_TEXT: &str = "A ship left the harbour at dawn with a cargo of salt and copper.";
    const DEEP_OTHER: &str = "Seven quiet lamps burned above the empty station platform.";

    /// A greedy `/completion` of `ids`, `n` tokens, each with its [`PROBS`] best logprobs, the slot's
    /// prefix kept as `cache` says; its body in `<dir>/<name>.json`.
    fn probed(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        name: &str,
        (ids, n, cache): (&[u32], usize, bool),
    ) -> Result<Value, GateError> {
        let body = json!({
            "prompt": ids, "n_predict": n, "temperature": 0, "return_tokens": true,
            "cache_prompt": cache, "n_probs": PROBS,
        });
        let (status, text) = curl(&url("/completion"), Some(&body), false)?;
        std::fs::write(dir.join(format!("{name}.json")), &text)?;
        json_of("/completion", status, &text)
    }

    /// The logprobs an answer of [`probed`] names, a token: the id and its logprob, best first.
    fn named(v: &Value) -> Result<Vec<Vec<(u32, f64)>>, GateError> {
        let tokens = v["completion_probabilities"]
            .as_array()
            .ok_or("the answer carries no completion_probabilities")?;
        tokens
            .iter()
            .map(|t| {
                let best = t["top_logprobs"]
                    .as_array()
                    .ok_or("a token with no top_logprobs")?;
                best.iter()
                    .map(|b| {
                        let id = b["id"].as_u64().ok_or("a logprob with no id")?;
                        let logprob = b["logprob"].as_f64().ok_or("a logprob with no value")?;
                        Ok((u32::try_from(id)?, logprob))
                    })
                    .collect()
            })
            .collect()
    }

    /// `best` as the reply [`ChatReply::follows`] judges: its ids and each one's runner-up and gap.
    fn reply(best: &[Vec<(u32, f64)>]) -> ChatReply {
        ChatReply {
            ids: best.iter().filter_map(|b| b.first()).map(|b| b.0).collect(),
            second: best
                .iter()
                .map(|b| Some((b.get(1)?.0, b.first()?.1 - b.get(1)?.1)))
                .collect(),
            prompt: 0,
            text: String::new(),
        }
    }

    /// `stepped_rows_answer_as_a_unit` (the module's doc) on the running server.
    fn stepped_rows(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let first = tokenized(url, STEPPED_TEXT)?;
        let n = usize::try_from(serve_gate::CHECKPOINT_REPLY)?;
        let said = probed(url, dir, "stepped_first", (&first, n, true))?;
        // The reply by its ids: its text may read as others, and the slot keeps the ids it wrote.
        let said_ids = reply(&named(&said)?).ids;
        let mut second = first.clone();
        second.extend(&said_ids);
        second.extend(tokenized(url, STEPPED_ASK)?);
        let live = probed(url, dir, "stepped_live", (&second, STEPPED_TOKENS, true))?;
        let cold = probed(url, dir, "stepped_cold", (&second, STEPPED_TOKENS, false))?;
        let kept = |v: &Value| v["timings"]["cache_n"].as_u64();
        let stepped = kept(&live).unwrap_or(0).saturating_sub(first.len() as u64);
        // The reply's ids but the last, which the next request feeds.
        let wrote = said_ids.len().saturating_sub(1) as u64;
        let judged = matches!(tier::Tier::from_env()?, tier::Tier::Fixture);
        let (live_best, cold_best) = (named(&live)?, named(&cold)?);
        let (live_ids, cold_reply) = (reply(&live_best).ids, reply(&cold_best));
        let (agree, gap, held) = cold_reply.follows(&live_ids, live_ids.len(), 2.0 * APART_CUT);
        let apart = live_best
            .iter()
            .zip(&cold_best)
            .take(agree + 1)
            .flat_map(|(a, b)| {
                a.iter().filter_map(|(id, x)| {
                    b.iter()
                        .find(|(other, _)| other == id)
                        .map(|(_, y)| (x - y).abs())
                })
            })
            .fold(0.0, f64::max);
        let band = if judged {
            format!("judged: under twice {APART_CUT}, at most {APART_CUT}")
        } else {
            "the whole file: read, not judged".to_owned()
        };
        println!(
            "stepped rows: {} ids, {stepped} of them kept as the reply's steps wrote them (want \
             {wrote}), the empty slot kept {:?}; the answers agree on {agree} of {} ids, then the \
             empty slot's gap to the live slot's id {gap:?}; logprobs apart by {apart:.4} ({band})",
            second.len(),
            kept(&cold),
            live_ids.len(),
        );
        let rows = stepped > 0 && stepped == wrote && kept(&cold) == Some(0);
        Ok(rows && !live_ids.is_empty() && (!judged || held && apart <= APART_CUT))
    }

    /// The deep cut's two requests, the slot holding [`STEPPED_TEXT`]'s prompt: the first's answer,
    /// the second's ids and its answer.
    fn deep_asks(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
    ) -> Result<(Value, Vec<u32>, Value), GateError> {
        let ask = |name: &str, ids: &[u32], n: usize| probed(url, dir, name, (ids, n, true));
        let mut first = tokenized(url, STEPPED_TEXT)?;
        first.truncate(DEEP_LED);
        first.extend(repeated_ids(url, DEEP_TEXT, DEEP - DEEP_LED)?);
        let mut second = first[..DEEP_SHARED].to_vec();
        second.extend(repeated_ids(url, DEEP_OTHER, DEEP_TAIL)?);
        let opened = ask("deep_first", &first, DEEP_REPLY)?;
        let made = opened["tokens"].as_array().map_or(0, Vec::len);
        if made < DEEP_REPLY_LEAST {
            return Err(format!(
                "the deep cut's first reply is {made} tokens: under {DEEP_REPLY_LEAST} the ring still \
                 reaches the cut and no checkpoint is asked for"
            )
            .into());
        }
        let back = ask("deep_back", &second, DEEP_TOKENS)?;
        Ok((opened, second, back))
    }

    /// `deep_cut_returns_to_a_checkpoint` (the module's doc) on the running server, after
    /// `stepped_rows`, which leaves its prompt in the slot.
    fn deep_cut(url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
        let (opened, second, back) = deep_asks(url, dir)?;
        let made = opened["tokens"].as_array().map_or(0, Vec::len);
        let fresh = probed(url, dir, "deep_fresh", (&second, DEEP_TOKENS, false))?;
        let kept = |v: &Value| v["timings"]["cache_n"].as_u64();
        let probs = |v: &Value| v["completion_probabilities"].as_array().map_or(0, Vec::len);
        let same = back["completion_probabilities"] == fresh["completion_probabilities"];
        println!(
            "deep cut: {DEEP} ids, {:?} of them kept (want {DEEP_LED}), and {made} tokens, then {} ids that share {DEEP_SHARED}: kept {:?} (want \
             {DEEP_KEPT}), the cache-off run {:?} (want 0); {} and {} tokens with probabilities, the \
             same values {same}",
            kept(&opened),
            second.len(),
            kept(&back),
            kept(&fresh),
            probs(&back),
            probs(&fresh),
        );
        Ok(kept(&opened) == Some(DEEP_LED as u64)
            && kept(&back) == Some(DEEP_KEPT as u64)
            && kept(&fresh) == Some(0)
            && probs(&back) > 0
            && same)
    }

    /// A streamed `/completion` of `ids` whose client hangs up at its [`HUNG_AT`]th token.
    fn hung_up(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<(), GateError> {
        let body = json!({
            "prompt": ids, "n_predict": HUNG_ASKED, "temperature": 0, "ignore_eos": true,
            "stream": true, "cache_prompt": true,
        });
        let mut client = Command::new("curl")
            .args(["-sSN", "--max-time", "600", "--data-binary", "@-"])
            .args(["-H", "Content-Type: application/json"])
            .arg(url("/completion"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = client.stdin.take().ok_or("curl: no stdin")?;
        stdin.write_all(body.to_string().as_bytes())?;
        drop(stdin);
        let stdout = client.stdout.take().ok_or("curl: no stdout")?;
        let mut events = 0;
        for line in BufReader::new(stdout).lines() {
            events += usize::from(line?.starts_with("data:"));
            if events == HUNG_AT {
                break;
            }
        }
        client.kill()?;
        client.wait()?;
        if events < HUNG_AT {
            return Err(format!("the stream ended after {events} events").into());
        }
        Ok(())
    }

    /// The card budget that leaves about half of the card's experts to the host, `None` where the
    /// plan already leaves the host some: the bytes the plan takes of the card less half its experts'.
    fn split_budget(seat: &SeatGate, dir: &Path, file: &Path) -> Result<Option<String>, GateError> {
        let ctx = CTX.to_string();
        let unset = [
            (bloomery_levers::CARD_BUDGET, None),
            (bloomery_levers::RESIDENCY, None),
        ];
        let at = (dir, "residency-plan");
        let (status, log, text) = seat.plan_under(at, file, &["--ctx", &ctx], &unset)?;
        if !status.success() {
            return Err("the plan of the residency clause failed".into());
        }
        let plan = log.one(&record::PLAN)?;
        if plan.u64("host_experts")? > 0 {
            return Ok(None);
        }
        let takes = text
            .lines()
            .find_map(|l| {
                l.strip_prefix("need ")?
                    .split_once("cards=[")?
                    .1
                    .split_once(']')
            })
            .and_then(|(cards, _)| cards.rsplit_once(':')?.1.parse::<u64>().ok())
            .ok_or("the plan prints no card bytes")?;
        Ok(Some(
            (takes - plan.u64("card_expert_bytes")? / 2).to_string(),
        ))
    }

    /// `requests_move_experts` (the module's doc).
    fn moves_experts(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        let budget = split_budget(&seat, dir, file)?;
        let d = dir.join("residency");
        std::fs::create_dir_all(&d)?;
        let (mut cmd, mut args) = seat.command(file)?;
        cmd.env_remove(bloomery_levers::RESIDENCY)
            .env(bloomery_levers::STEP_STATS, "1");
        match &budget {
            Some(bytes) => cmd.env(bloomery_levers::CARD_BUDGET, bytes),
            None => cmd.env_remove(bloomery_levers::CARD_BUDGET),
        };
        args.extend(["--port", "0", "--ctx"].map(str::to_owned));
        args.push(CTX.to_string());
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let mut server = Served::spawn_cmd(cmd, &args, &d)?;
        let err = d.join("server.err");
        let addr = server.address(&err, 1000, Duration::from_secs(1))?;
        let url = |p: &str| format!("http://{addr}{p}");
        let log = server_log(&err, c.kinds)?;
        let word = match log.first(&record::RESIDENCY_LEVER)? {
            Some(l) => l.word("residency")?.to_owned(),
            None => "none".to_owned(),
        };
        let resolved =
            word == bloomery_levers::RESIDENCY_SERVING && residency_lever_resolved(&log)?;

        let kept = |v: &Value| v["timings"]["cache_n"].as_u64();
        let mut turn = tokenized(&url, STEPPED_TEXT)?;
        let n = usize::try_from(serve_gate::CHECKPOINT_REPLY)?;
        let said = probed(&url, &d, "turn_first", (&turn, n, true))?;
        turn.extend(reply(&named(&said)?).ids);
        let held = turn.len() as u64 - 1;
        turn.extend(tokenized(&url, STEPPED_ASK)?);
        let second = probed(&url, &d, "turn_second", (&turn, DEEP_TOKENS, true))?;
        let (_, _, back) = deep_asks(&url, &d)?;

        let made = || metric(&url, "tokens_predicted_total");
        let before = made()?.ok_or("/metrics carries no tokens_predicted_total")?;
        hung_up(&url, &turn)?;
        let after = completion(&url, &turn, DEEP_TOKENS, true)?;
        let wrote = after["tokens"].as_array().map_or(0, Vec::len);
        let ran = made()?.unwrap_or(f64::NAN) - before;
        let (health, _) = curl(&url("/health"), None, false)?;
        server.stop()?;

        let mut landed = 0;
        for pass in server_log(&err, c.kinds)?.all(&record::RESIDENCY_PASS)? {
            landed += pass.u64("landed")?;
        }
        println!(
            "requests under residency {word} (card budget {budget:?}): the second turn kept {:?} (want \
             {held}); the deep cut kept {:?} (want {DEEP_KEPT}); a stream of {HUNG_ASKED} hung up at \
             {HUNG_AT} and the request after it, {wrote} tokens: {ran} tokens made; /health {health}; \
             {landed} flips landed",
            kept(&second),
            kept(&back),
        );
        Ok(resolved
            && kept(&second) == Some(held)
            && kept(&back) == Some(DEEP_KEPT as u64)
            && wrote > 0
            && ran < HUNG_ASKED as f64
            && health == 200
            && landed > 0)
    }

    pub fn run() -> Result<(), GateError> {
        let file = ref_model_path()?;
        let split = Split::open(&file).map_err(|e| format!("open {}: {e}", file.display()))?;
        let layers = u64::try_from(PlanInputs::describe(&split)?.model.layers)?;
        let template = file_template(&split)?;
        drop(split);
        let c = serve_gate::Clauses {
            gate: "gate_glmloop_serve",
            model: "glmloop",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: model::arch::Arch::GlmLoop.name(),
            layers,
            think: Some(["<think>", "</think>"]),
            turn_end: Some(TURN_END),
            ctx: CTX,
            cut: serve_gate::Cut::CheckpointBand,
        };
        let dir = serve_gate::dir_of(&c)?;
        std::fs::create_dir_all(&dir)?;
        let mut ok = true;
        check(
            &mut ok,
            "tool_call_is_parsed",
            scripted_call(&template, SCRIPTED_CALL, &dir)?,
        );
        // The clauses compare values, which hold where every expert stays where the plan put it.
        ok &= serve_gate::served_with_more(
            &c,
            &dir,
            serve_gate::Ask::THINK_SPAN,
            (true, &[(bloomery_levers::RESIDENCY, Some("off"))]),
            &mut |url: &dyn Fn(&str) -> String, d: &Path| {
                let mut held = true;
                check(
                    &mut held,
                    "stepped_rows_answer_as_a_unit",
                    stepped_rows(url, d)?,
                );
                check(
                    &mut held,
                    "deep_cut_returns_to_a_checkpoint",
                    deep_cut(url, d)?,
                );
                Ok(held)
            },
        )?;
        check(
            &mut ok,
            "requests_move_experts",
            moves_experts(&c, &dir, &file)?,
        );
        serve_gate::finish_one_slot(&c, ok)
    }
}
