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
//! call's checkpoint at its tail's start, [`DEEP_KEPT`], and feeds again no more than the call's last
//! [`CHECKPOINT_TAIL`] ids and the one stepped after them, and its tokens' probabilities are the
//! ones the same request writes with the cache off, value for value: from nine rows up a unit's bits do
//! not depend on where it is cut. FAIL-first: a checkpoint put back without its rows keeps the same
//! count and writes other probabilities; a sequence of the common budget alone has no slot for that
//! start and keeps [`DEEP_LED`]; a checkpoint at the last unit's start keeps 479 ids fewer.
//!
//! `requests_move_experts`: a server of its own with `BLOOMERY_RESIDENCY` unset, on a card budget that
//! leaves about half of a small file's experts to the host. It resolves the serving word; a second turn
//! keeps every id of the first and its reply but the last; a deep cut goes back to its checkpoint as
//! above; a stream whose client hangs up ends short of its tokens and the next request is answered; and
//! over the requests flips landed (`BLOOMERY_STEP_STATS`'s `residency pass` records). It compares no ids:
//! a value depends on which leg summed it. FAIL-first: a server under `BLOOMERY_RESIDENCY=off` resolves
//! no serving word and lands none.
//!
//! `a_plan_without_bulk_keeps_no_room_for_it`: on a card budget that leaves half the experts to the host, too
//! few to lend a long prompt its segments, a plan with every lever unset holds as many experts as one with
//! the bulk prompt, its walk's units and the expert stream off, and says why on one line. FAIL-first: a seat
//! that keeps the walk's units there.
//!
//! `long_prompts_stream_whole_layers`: a server at the serving defaults but for its cache's form
//! ([`BULK_FORM`]), on a card budget that leaves about a sixth of the experts to the host, so that a long walk
//! borrows most of the card's slots. A prompt whose
//! walk is an id under the least length ([`bloomery_gpu_glmloop::bulk_least`]) copies nothing and one an id
//! longer streams whole layers (`stat bulk`), all of its ids but the [`CHECKPOINT_TAIL`] past its last
//! checkpoint, at the units a walk of such a load; so does a second turn, from the prefix the slot kept; a request whose client leaves while its prompt runs makes no answer, and the
//! request after it has the same prompt. Each answer's logprobs, all of them decoded after the slots came
//! back, are within [`BULK_APART`] of a server's that holds every expert on the card and runs no such walk,
//! and flips land after the first loan. FAIL-first: steps that do not wait for the lent slots' experts, a
//! long walk that takes its positions from 0, a least length an id off either way, a loan never given back,
//! a server that does not see its client leave, and residency boundaries that end at the first loan.
//!
//! `a_long_prompt_outgrows_the_floor`: a server whose plan spreads the experts at a cache of [`FLOOR`]
//! positions, on a card budget that leaves some to the host, and once its first prompt has backed the floor's
//! pages this process holds what the card has free ([`squeeze`]); the cache's form, its place and the room given
//! back at a reset are what a server takes with neither flag nor lever set. A prompt of [`FLOOR_IDS`] takes the
//! pages of its rows from the experts (`elastic give-back`), none on the host (`kv room`), and still streams
//! whole layers: the rooms are fitted before the walk borrows the slots. A short prompt after it finds the
//! rooms back at the floor and the experts filled again (`elastic fill`), and the long one runs a second time
//! from there.
//!
//! `a_cache_too_deep_for_whole_layers_says_so`: the same with an `f16` cache, on a budget whose experts lend
//! a long prompt its segments at a call's first checkpoint ([`CHECKPOINT_EVERY`]) and no longer once
//! [`DEEP_IDS`] positions are held. A prompt at the floor streams whole layers. The deep one streams them up to that checkpoint and not
//! past it, the turn after it does not, and the server says why once. A request that shares the deep one's
//! rows up to the checkpoint and little more streams them again: the cut gives the pages past it back. So
//! does the first prompt, after a reset.
//!
//! Each answer of both is within its [`FloorAsk::apart`] of a server's that holds its experts and its whole cache on
//! the card. FAIL-first: a fit that takes slots whose lent experts are still on their way back, a reset that
//! gives nothing back, a cut that gives nothing back, one that gives back rows the sequence still reads, a call that fits its rooms through its end before its
//! first segment, a long call that asks for its segments whatever the slots hold, and a seat that drops the
//! cache's form.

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
#[path = "shared/kv_squeeze.rs"]
mod kv_squeeze;

#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
mod gate {
    use std::io::{BufRead, BufReader, Write};
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    use bloomery_gpu::Gpu;
    use bloomery_gpu::host::xstream::XMode;
    use bloomery_gpu_gates::serve_client::{
        ChatReply, SeatGate, Served, check, completion, curl, file_template, json_of, metric,
        repeated_ids, residency_lever_resolved, scripted_call, server_log, tokenized,
    };
    use bloomery_gpu_gates::{GateError, record, ref_model_path, tier};
    use bloomery_gpu_glmloop::rings::{CHECKPOINT_EVERY, CHECKPOINT_TAIL};
    use bloomery_gpu_glmloop::{WALK_UNITS, bulk_least};
    use gguf::Split;
    use model::arch::glm_loop::place::PlanInputs;
    use serde_json::{Value, json};

    use crate::kv_squeeze::squeeze;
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
    /// The start of that call's tail, the checkpoint the cut returns to.
    const DEEP_KEPT: usize = DEEP - 1 - CHECKPOINT_TAIL as usize;
    /// The ids the second request shares with the first: past the checkpoint, and short of the ring's
    /// reach (512 positions below the highest written) once [`DEEP_REPLY_LEAST`] tokens are written.
    const DEEP_SHARED: usize = DEEP_KEPT + 6;
    /// The first request's reply, and the least of it the cut needs.
    const DEEP_REPLY: usize = 560;
    const DEEP_REPLY_LEAST: usize = 512;
    /// What the second request adds to the shared ids, and the tokens it makes.
    const DEEP_TAIL: usize = 64;
    const DEEP_TOKENS: usize = 16;
    /// The tokens the hung-up stream asks, and the event its client leaves at.
    const HUNG_ASKED: usize = 1024;
    const HUNG_AT: usize = 8;

    /// The rows of the shortest walk that streams whole layers where the host is the other path.
    const BULK_LEAST: usize = bulk_least(XMode::Off);
    /// The ids of a prompt past its first walk: its tail, and the last one, stepped.
    const BULK_REST: usize = CHECKPOINT_TAIL as usize + 1;
    /// The positions of the bulk clause's servers: a prompt and a second turn, a long walk each.
    const BULK_CTX: usize = 3 * BULK_LEAST + 1024;
    /// The start of the line a plan prints where its card experts cannot lend the segments.
    const PLANNED_WITHOUT: &str = "bulk prompt: planned without its walk of 8 units:";
    /// The tokens each of its answers makes.
    const BULK_TOKENS: usize = 24;
    /// The share of the card's experts its budget leaves to the host: near the most that
    /// leaves the card two layers' room to lend, so that the host has experts for the residency to move.
    const BULK_HOST_SHARE: (u64, u64) = (1, 6);
    /// The largest difference of a logprob between its two servers, which sum the experts by other
    /// kernels. PIN(2026-12-25): the most of 31 answers read 0.0025, and one whose walk took its positions
    /// from 0 read 0.1007.
    const BULK_APART: f64 = 5e-3;
    /// The form its caches are in, whose rows keep every bit: a 4-bit row turns a rounding of the kernels
    /// into a step of its code, 0.0187 between these two servers without a walk.
    const BULK_FORM: [&str; 2] = ["--cache-type-k", "f16"];
    /// The positions the floor clause's plan spreads its experts at, its server's context, and its long
    /// prompt: past a page of every index's keys, and past one of a layer's rows in hq4.
    const FLOOR: &str = "1024";
    const FLOOR_CTX: usize = 9_728;
    const FLOOR_IDS: usize = 9_400;
    /// The second floor clause's context, its deep prompt, which ends under two of a call's checkpoints, and
    /// what that one's next turn adds, a long call.
    const TOO_DEEP_CTX: usize = 33_792;
    const DEEP_IDS: usize = 32_000;
    const DEEP_TURN: usize = BULK_LEAST + 50;
    /// The ids the request after the cut shares with the deep prompt past the checkpoint it keeps.
    const CUT_PAST: usize = 64;
    /// Its cache's form, whose rows are the widest: the more experts lie between what lends and what does not.
    const DEEP_FORM: [&str; 2] = BULK_FORM;
    /// The share of the card's experts that clause's budget leaves to the host: the card keeps 1,072 of
    /// 1,280. About 1,020 lend the segments; the rows up to the checkpoint and the cut's end take 35, and
    /// the deep prompt's 70 [derived: 7,680 B a position, slots of 3.5 MB].
    const DEEP_HOST_SHARE: (u64, u64) = (13, 80);
    /// What the seat says of a long call it runs without whole layers.
    const WITHOUT_BULK: &str =
        "bulk prompt: long prompts share the experts with the host from here:";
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

    /// Two answers of [`probed`] to one prompt.
    struct Apart {
        /// The first answer's ids, and the second as [`reply`] reads it.
        ids: Vec<u32>,
        want: ChatReply,
        /// The largest difference of a logprob both name, up to the first id that differs.
        logprob: f64,
    }

    impl Apart {
        fn of(a: &Value, b: &Value) -> Result<Apart, GateError> {
            let (a, b) = (named(a)?, named(b)?);
            let (ids, want) = (reply(&a).ids, reply(&b));
            let agree = ids
                .iter()
                .zip(&want.ids)
                .take_while(|(x, y)| x == y)
                .count();
            let logprob = a
                .iter()
                .zip(&b)
                .take(agree + 1)
                .flat_map(|(a, b)| {
                    a.iter().filter_map(|(id, x)| {
                        b.iter()
                            .find(|(other, _)| other == id)
                            .map(|(_, y)| (x - y).abs())
                    })
                })
                .fold(0.0, f64::max);
            Ok(Apart { ids, want, logprob })
        }

        /// [`ChatReply::follows`] of the first answer in the second, each of whose two best moves by at
        /// most `band`.
        fn follows(&self, band: f64) -> (usize, Option<f64>, bool) {
            self.want.follows(&self.ids, self.ids.len(), 2.0 * band)
        }

        fn within(&self, band: f64) -> bool {
            !self.ids.is_empty() && self.follows(band).2 && self.logprob <= band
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
        let read = Apart::of(&live, &cold)?;
        let (agree, gap, held) = read.follows(APART_CUT);
        let apart = read.logprob;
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
            read.ids.len(),
        );
        let rows = stepped > 0 && stepped == wrote && kept(&cold) == Some(0);
        Ok(rows && !read.ids.is_empty() && (!judged || held && apart <= APART_CUT))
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

    /// The client of a streamed `/completion` of `ids`, [`HUNG_ASKED`] tokens.
    fn streaming(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<Child, GateError> {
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
        Ok(client)
    }

    /// Waits until the server runs `n` requests.
    fn until_running(url: &dyn Fn(&str) -> String, n: f64) -> Result<(), GateError> {
        let asked = Instant::now();
        while metric(url, "requests_processing")? != Some(n) {
            if asked.elapsed() > Duration::from_secs(60) {
                return Err(format!("the server never ran {n} requests").into());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }

    /// A [`streaming`] client that hangs up at its [`HUNG_AT`]th token.
    fn hung_up(url: &dyn Fn(&str) -> String, ids: &[u32]) -> Result<(), GateError> {
        let mut client = streaming(url, ids)?;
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

    /// The card budget that leaves about `part` in `of` of the card's experts to the host at `ctx`
    /// positions, `None` where the plan already leaves the host some. A budget keeps room of its own
    /// beside the experts, so the bytes the free plan takes less the share are a first guess: a plan under it
    /// says how many experts it is off. A plan that cannot lend a long prompt its segments gives its walk's
    /// reserve back; one with the walk's `units` set keeps it, and its budget is one that lends them.
    fn split_budget(
        seat: &SeatGate,
        dir: &Path,
        file: &Path,
        (ctx, (part, of), flags): (u64, (u64, u64), &[&str]),
        more: &[(&str, Option<&str>)],
    ) -> Result<Option<String>, GateError> {
        let ctx = ctx.to_string();
        let planned = |budget: Option<&str>| -> Result<(u64, u64, u64, String), GateError> {
            let mut levers = vec![
                (bloomery_levers::CARD_BUDGET, budget),
                (bloomery_levers::RESIDENCY, None),
            ];
            levers.extend_from_slice(more);
            let at = (dir, "residency-plan");
            let args = [&["--ctx", ctx.as_str()], flags].concat();
            let (status, log, text) = seat.plan_under(at, file, &args, &levers)?;
            if !status.success() {
                return Err(format!("the plan under a card budget of {budget:?} failed").into());
            }
            let plan = log.one(&record::PLAN)?;
            Ok((
                plan.u64("card_experts")?,
                plan.u64("host_experts")?,
                plan.u64("card_expert_bytes")?,
                text,
            ))
        };
        let (all, host, bytes, text) = planned(None)?;
        if host > 0 {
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
        let guess = takes - bytes * part / of;
        let want = all - all * part / of;
        let (got, ..) = planned(Some(&guess.to_string()))?;
        let budget = (guess + want * (bytes / all) - got * (bytes / all)).to_string();
        let (got, host, ..) = planned(Some(&budget))?;
        println!(
            "a card budget of {budget} B: {got} experts on the card (want {want}), {host} on the host"
        );
        if host == 0 {
            return Err(format!("a budget of {budget} B leaves the host no expert").into());
        }
        Ok(Some(budget))
    }

    /// A server of the seat on `file` at `ctx` positions with `levers` set or, at `None`, not set, its
    /// logs in `d`, and the address it listens on.
    fn start(
        seat: &SeatGate,
        d: &Path,
        file: &Path,
        (ctx, flags): (u64, &[&str]),
        levers: &[(&str, Option<&str>)],
    ) -> Result<(Served, String), GateError> {
        std::fs::create_dir_all(d)?;
        let (mut cmd, mut args) = seat.command(file)?;
        for &(lever, value) in levers {
            match value {
                Some(v) => cmd.env(lever, v),
                None => cmd.env_remove(lever),
            };
        }
        args.extend(["--port", "0", "--ctx"].map(str::to_owned));
        args.push(ctx.to_string());
        args.extend(flags.iter().map(|&f| f.to_owned()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let mut server = Served::spawn_cmd(cmd, &args, d)?;
        let addr = server.address(&d.join("server.err"), 1000, Duration::from_secs(1))?;
        Ok((server, addr))
    }

    /// `requests_move_experts` (the module's doc).
    fn moves_experts(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        let budget = split_budget(
            &seat,
            dir,
            file,
            (CTX, (1, 2), &[]),
            &[(bloomery_levers::PREFILL_GROUP, None)],
        )?;
        let d = dir.join("residency");
        let levers = [
            (bloomery_levers::RESIDENCY, None),
            (bloomery_levers::CARD_BUDGET, budget.as_deref()),
            (bloomery_levers::STEP_STATS, Some("1")),
        ];
        let (mut server, addr) = start(&seat, &d, file, (CTX, &[]), &levers)?;
        let err = d.join("server.err");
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

    /// `a_plan_without_bulk_keeps_no_room_for_it` (the module's doc).
    fn plans_without_bulk(
        c: &serve_gate::Clauses,
        dir: &Path,
        file: &Path,
    ) -> Result<bool, GateError> {
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        let budget = split_budget(
            &seat,
            dir,
            file,
            (CTX, (1, 2), &[]),
            &[(bloomery_levers::PREFILL_GROUP, None)],
        )?;
        let ctx = CTX.to_string();
        let planned = |name: &str, off: bool| -> Result<(u64, bool), GateError> {
            let word = |w| off.then_some(w);
            let levers = [
                (bloomery_levers::RESIDENCY, None),
                (bloomery_levers::CARD_BUDGET, budget.as_deref()),
                (bloomery_levers::BULK_PROMPT, word("off")),
                (bloomery_levers::PREFILL_GROUP, word("1")),
                (bloomery_levers::XSTREAM, word("off")),
            ];
            let (status, log, text) =
                seat.plan_under((dir, name), file, &["--ctx", &ctx], &levers)?;
            if !status.success() {
                return Err(format!("the plan {name} failed").into());
            }
            let experts = log.one(&record::PLAN)?.u64("card_experts")?;
            let says = |l: &str| l.starts_with(PLANNED_WITHOUT) && l.contains("card experts");
            Ok((experts, text.lines().filter(|l| says(l)).count() == 1))
        };
        let (unset, told) = planned("bulk-unset", false)?;
        let (without, silent) = planned("bulk-none", true)?;
        println!(
            "half the experts on the card (budget {budget:?}): {unset} with every lever unset (told why: \
             {told}), {without} with the bulk prompt, its walk and the ring off (told: {silent})"
        );
        Ok(unset == without && told && !silent)
    }

    /// `long_prompts_stream_whole_layers` (the module's doc).
    fn long_prompts(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        let ctx = BULK_CTX as u64;
        let dir = dir.join("bulk");
        std::fs::create_dir_all(&dir)?;
        let units = WALK_UNITS.to_string();
        let walk = [(bloomery_levers::PREFILL_GROUP, Some(units.as_str()))];
        let budget = split_budget(&seat, &dir, file, (ctx, BULK_HOST_SHARE, &BULK_FORM), &walk)?;
        let levers = [
            (bloomery_levers::RESIDENCY, None),
            (bloomery_levers::BULK_PROMPT, None),
            (bloomery_levers::PREFILL_GROUP, None),
            (bloomery_levers::XSTREAM, None),
            (bloomery_levers::CARD_BUDGET, budget.as_deref()),
            (bloomery_levers::STEP_STATS, Some("1")),
        ];
        let d = dir.join("served");
        let (mut server, addr) = start(&seat, &d, file, (ctx, &BULK_FORM), &levers)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let ask =
            |name: &str, ids: &[u32], cache| probed(&url, &d, name, (ids, BULK_TOKENS, cache));
        let long = BULK_LEAST + BULK_REST;

        let mut turn = repeated_ids(&url, DEEP_TEXT, long)?;
        let mut asked = vec![("first", turn.clone())];
        let first = ask("first", &turn, true)?;
        turn.extend(reply(&named(&first)?).ids);
        let held = turn.len() as u64 - 1;
        turn.extend(repeated_ids(&url, DEEP_OTHER, long - 1)?);
        let second = ask("second", &turn, true)?;
        asked.push(("second", turn));
        let under = repeated_ids(&url, STEPPED_ASK, long - 1)?;
        let short = ask("under", &under, false)?;
        asked.push(("under", under));

        // The client leaves as soon as the server runs its request, whose prompt takes longer.
        let left = repeated_ids(&url, STEPPED_TEXT, long)?;
        let made = || metric(&url, "tokens_predicted_total");
        let before = made()?.ok_or("/metrics carries no tokens_predicted_total")?;
        let mut client = streaming(&url, &left)?;
        until_running(&url, 1.0)?;
        client.kill()?;
        client.wait()?;
        until_running(&url, 0.0)?;
        let ran = made()?.unwrap_or(f64::NAN) - before;
        let after = ask("after", &left, true)?;
        asked.push(("after", left));
        server.stop()?;

        let log = server_log(&d.join("server.err"), c.kinds)?;
        let group = log.one(&record::LOAD_HYBRID)?.u64("group")?;
        let bulks = log.all(&record::STAT_BULK)?;
        let walked = bulks
            .iter()
            .map(|b| b.u64("ids"))
            .collect::<Result<Vec<_>, _>>()?;
        let lent = bulks.iter().zip(&walked).find(|(_, ids)| **ids > 0);
        let mut landed = 0;
        for pass in log.all(&record::RESIDENCY_PASS)? {
            if lent.is_some_and(|(b, _)| pass.at() > b.at()) {
                landed += pass.u64("landed")?;
            }
        }

        // The same prompts of a server that holds every expert, none of them with the cache.
        let d = dir.join("whole");
        let levers = [
            (bloomery_levers::RESIDENCY, Some("off")),
            (bloomery_levers::BULK_PROMPT, Some("off")),
            (bloomery_levers::PREFILL_GROUP, None),
            (bloomery_levers::XSTREAM, None),
            (bloomery_levers::CARD_BUDGET, None),
        ];
        let (mut server, addr) = start(&seat, &d, file, (ctx, &BULK_FORM), &levers)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let mut alike = true;
        for ((name, ids), got) in asked.iter().zip([&first, &second, &short, &after]) {
            let want = probed(&url, &d, name, (ids, BULK_TOKENS, false))?;
            let read = Apart::of(got, &want)?;
            let (agree, gap, _) = read.follows(BULK_APART);
            let within = read.within(BULK_APART);
            println!(
                "long prompts, {name}: {} ids, {:?} of them kept; {agree} of {} ids agree, then a gap \
                 of {gap:?}; logprobs apart by {:.4} (at most {BULK_APART}) {within}",
                ids.len(),
                got["timings"]["cache_n"].as_u64(),
                read.ids.len(),
                read.logprob,
            );
            alike &= within;
        }
        server.stop()?;
        let over = BULK_LEAST as u64;
        println!(
            "long prompts at the least length {BULK_LEAST} (card budget {budget:?}), {group} units a walk \
             (want {WALK_UNITS}): walks that streamed \
             whole layers {walked:?} (want {over}, {over}, 0, {over} and none after); the second turn \
             kept {:?} (want {held}); the client that left at its prompt: {ran} tokens made; {landed} \
             flips landed after the first loan",
            second["timings"]["cache_n"].as_u64(),
        );
        let streamed = walked.starts_with(&[over, over, 0, over])
            && walked.iter().skip(4).all(|&ids| ids == 0);
        Ok(alike
            && streamed
            && group == WALK_UNITS as u64
            && second["timings"]["cache_n"].as_u64() == Some(held)
            && ran < HUNG_AT as f64
            && landed > 0)
    }

    /// One server's answers to prompts, each with its [`FloorAsk`]'s name and band, and its log.
    type Told = (Vec<(Value, &'static str, f64)>, record::Log, String);

    /// A floor clause's prompt: its ids, the tokens asked, whether the slot's prefix is kept, and the
    /// largest difference of a logprob between the clause's two servers. That is twice what a third server
    /// reads there, one of the same split that moves no expert, lends no slot and grows into free memory:
    /// what the host's kernels and the card's alone put between two sums of the experts.
    // PIN(2026-12-26, RTX 5090): each `apart` below, beside what it doubles.
    struct FloorAsk {
        name: &'static str,
        ids: Vec<u32>,
        n: usize,
        keep: bool,
        apart: f64,
    }

    type Asks = Vec<FloorAsk>;

    /// `asks` of a server whose plan spreads its experts at [`FLOOR`] positions and leaves `share` of them to
    /// the host at `ctx` positions, and of one that holds every expert and its whole cache on the card:
    /// whether each answer is within its [`FloorAsk::apart`] of the other's, and the first server's log.
    fn past_floor(
        c: &serve_gate::Clauses,
        (dir, file): (&Path, &Path),
        (ctx, share): (usize, (u64, u64)),
        flags: &[&str],
        asks: impl Fn(&dyn Fn(&str) -> String) -> Result<Asks, GateError>,
    ) -> Result<(bool, record::Log, String), GateError> {
        let seat = SeatGate {
            model: c.model,
            kinds: c.kinds,
        };
        std::fs::create_dir_all(dir)?;
        let units = WALK_UNITS.to_string();
        let plan = [
            (bloomery_levers::KV_FLOOR, Some(FLOOR)),
            (bloomery_levers::PREFILL_GROUP, Some(units.as_str())),
        ];
        let ctx = ctx as u64;
        let budget = split_budget(&seat, dir, file, (ctx, share, flags), &plan)?;
        let served = |whole: bool| -> Result<Told, GateError> {
            let d = dir.join(if whole { "whole" } else { "served" });
            let set = |w| whole.then_some(w);
            let budget = budget.as_deref().filter(|_| !whole);
            let levers = [
                (bloomery_levers::RESIDENCY, set("off")),
                (bloomery_levers::BULK_PROMPT, set("off")),
                (bloomery_levers::PREFILL_GROUP, None),
                (bloomery_levers::XSTREAM, None),
                (bloomery_levers::KV_HOST, None),
                (bloomery_levers::KV_FLOOR, (!whole).then_some(FLOOR)),
                (bloomery_levers::CARD_BUDGET, budget),
                (bloomery_levers::STEP_STATS, Some("1")),
            ];
            let (mut server, addr) = start(&seat, &d, file, (ctx, flags), &levers)?;
            let url = |p: &str| format!("http://{addr}{p}");
            let asks = asks(&url)?;
            // The first prompt backs the floor's pages; the budget is the plan's alone, so from there on
            // this process holds what the card has free beside the server.
            let mut held = None;
            let mut said = Vec::new();
            for a in &asks {
                let answer = probed(&url, &d, a.name, (&a.ids, a.n, a.keep && !whole))?;
                said.push((answer, a.name, a.apart));
                if !whole && held.is_none() {
                    let gpu = Gpu::new()?;
                    held = Some((squeeze(&gpu)?, gpu));
                }
            }
            server.stop()?;
            let err = d.join("server.err");
            let text = std::fs::read_to_string(&err)?;
            Ok((said, server_log(&err, c.kinds)?, text))
        };
        let (got, log, text) = served(false)?;
        let (want, ..) = served(true)?;
        let mut alike = true;
        for ((got, name, apart), (want, ..)) in got.iter().zip(&want) {
            let read = Apart::of(got, want)?;
            let within = read.within(*apart);
            println!(
                "past the floor, {name}: {} ids, {} of them as the whole cache's; logprobs apart by \
                 {:.4} (at most {apart}) {within}",
                read.ids.len(),
                read.follows(*apart).0,
                read.logprob,
            );
            alike &= within;
        }
        Ok((alike, log, text))
    }

    /// The ids each prompt call of `log` streamed whole layers for.
    fn walked(log: &record::Log) -> Result<Vec<u64>, GateError> {
        log.all(&record::STAT_BULK)?
            .iter()
            .map(|b| b.u64("ids").map_err(Into::into))
            .collect()
    }

    /// `a_long_prompt_outgrows_the_floor` (the module's doc).
    fn outgrows_floor(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let dir = dir.join("floor");
        let (alike, log, text) =
            past_floor(c, (&dir, file), (FLOOR_CTX, BULK_HOST_SHARE), &[], |url| {
                let long = repeated_ids(url, DEEP_TEXT, FLOOR_IDS)?;
                let short = tokenized(url, STEPPED_TEXT)?;
                // In hq4: 0.0408 the short prompt, 0.0050 the long one.
                let ask = |name, ids: &Vec<u32>, apart| FloorAsk {
                    name,
                    ids: ids.clone(),
                    n: BULK_TOKENS,
                    keep: false,
                    apart,
                };
                Ok(vec![
                    ask("floor", &short, 8.2e-2),
                    ask("first", &long, 1.0e-2),
                    ask("short", &short, 8.2e-2),
                    ask("second", &long, 1.0e-2),
                ])
            })?;
        let rooms = log
            .all(&record::KV_ROOM)?
            .iter()
            .map(|r| {
                Ok((
                    r.u64("positions")?,
                    r.u64("mapped_bytes")?,
                    r.u64("kv_host_bytes")?,
                ))
            })
            .collect::<Result<Vec<_>, GateError>>()?;
        // The load's, the floor's, the long prompt's, the reset's behind it and the second long one's: the
        // reset leaves the floor's bytes, and both long prompts stand at the same.
        let grown = matches!(rooms[..], [_, floor, first, reset, second]
            if floor.1 == reset.1 && first.1 == second.1 && floor.1 < first.1)
            && rooms.iter().all(|r| r.2 == 0);
        let bytes = |kind, key| -> Result<u64, GateError> {
            log.all(kind)?
                .iter()
                .map(|r| r.u64(key))
                .sum::<Result<u64, _>>()
                .map_err(Into::into)
        };
        let freed = bytes(&record::ELASTIC_GIVE_BACK, "freed")?;
        let filled = bytes(&record::ELASTIC_FILL, "bytes")?;
        let walked = walked(&log)?;
        let streamed = walked.iter().filter(|&&ids| ids > 0).count();
        let form = text.lines().find(|l| l.starts_with("kv cache:"));
        println!(
            "past the floor: {form:?}; (positions, card, host) bytes of the rooms {rooms:?}; experts' bytes \
             given {freed}, filled again {filled}; ids a call streamed whole layers for {walked:?}"
        );
        let quantized = form.is_some_and(|l| l.contains("(default"));
        Ok(alike && quantized && grown && freed > 0 && filled > 0 && streamed >= 2)
    }

    /// `a_cache_too_deep_for_whole_layers_says_so` (the module's doc).
    fn outgrows_bulk(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        let dir = dir.join("deep");
        let (alike, log, text) = past_floor(
            c,
            (&dir, file),
            (TOO_DEEP_CTX, DEEP_HOST_SHARE),
            &DEEP_FORM,
            |url| {
                let floor = repeated_ids(url, DEEP_OTHER, BULK_LEAST + BULK_REST)?;
                let deep = repeated_ids(url, DEEP_TEXT, DEEP_IDS)?;
                let mut turn = deep.clone();
                turn.extend(repeated_ids(url, DEEP_OTHER, DEEP_TURN)?);
                let mut cut = deep[..CHECKPOINT_EVERY as usize + CUT_PAST].to_vec();
                cut.extend(repeated_ids(
                    url,
                    DEEP_OTHER,
                    BULK_LEAST + BULK_REST - CUT_PAST,
                )?);
                // One token, which the prompt makes: no step comes between the walk that lends the slots and
                // the rooms that take them.
                let ask = |name, ids, (n, keep), apart| FloorAsk {
                    name,
                    ids,
                    n,
                    keep,
                    apart,
                };
                // In f16: 0.0016, 0.0051, 0.0132, 0.0131 and 0.0051.
                Ok(vec![
                    ask("floor", floor.clone(), (1, false), 3.2e-3),
                    ask("deep", deep, (BULK_TOKENS, false), 1.0e-2),
                    ask("turn", turn, (BULK_TOKENS, true), 2.6e-2),
                    ask("cut", cut, (BULK_TOKENS, true), 2.6e-2),
                    ask("after", floor, (BULK_TOKENS, false), 1.0e-2),
                ])
            },
        )?;
        let walked = walked(&log)?;
        let told = text.matches(WITHOUT_BULK).count();
        let over = BULK_LEAST as u64;
        let want = [over, u64::from(CHECKPOINT_EVERY), 0, over, over];
        println!(
            "a cache too deep: ids a call streamed whole layers for {walked:?} (want {want:?}); \
             told {told} times (want 1): {:?}",
            text.lines().find(|l| l.contains(WITHOUT_BULK)),
        );
        Ok(alike && walked == want && told == 1)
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
        check(
            &mut ok,
            "a_plan_without_bulk_keeps_no_room_for_it",
            plans_without_bulk(&c, &dir, &file)?,
        );
        check(
            &mut ok,
            "long_prompts_stream_whole_layers",
            long_prompts(&c, &dir, &file)?,
        );
        check(
            &mut ok,
            "a_long_prompt_outgrows_the_floor",
            outgrows_floor(&c, &dir, &file)?,
        );
        check(
            &mut ok,
            "a_cache_too_deep_for_whole_layers_says_so",
            outgrows_bulk(&c, &dir, &file)?,
        );
        serve_gate::finish_one_slot(&c, ok)
    }
}
