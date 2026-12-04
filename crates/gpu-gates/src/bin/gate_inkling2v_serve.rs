//! `gate_inkling2v_serve` — the Inkling 2 seat of `bloomery-serve` under `--mmproj`, on the Mini's real file
//! (`BLOOMERY_REF_MODEL`) and its real encoder (`refset::arch::inkling2::vis::MMPROJ`): the server's image input end to
//! end. Real tier only (`tools/ref/real-only.sh`): the fixture tier holds no encoder file, and the fixture's random weights
//! say nothing of a picture; `gate_inkling2_serve` stays the seat's text gate on that tier.
//!
//!     gate_inkling2v_serve --dir <dir>
//!
//! Every server is `bloomery-serve --model inkling2 -m <file> …` beside this binary, `BLOOMERY_REF_MODEL` removed from its
//! environment. The gate refuses to start with `BLOOMERY_DRAFT`, `BLOOMERY_DSPARK_MODEL` or `BLOOMERY_MTP_WIDTH` set: its
//! servers serve the unset draft word. Logs per server in `<dir>/<name>/` (`server.err`, the answers).
//!
//! The pictures are the oracle set's own, read from `tools/ref/clefvis/images`: [`PICTURE`] (`vis-640x400.png`), the picture
//! `ref_inkling2_vis_chatids_i1` was dumped from (640x400, 16x10 = 160 tokens; on the box the same bytes are
//! `/root/vis-test.png`), and [`OTHER`] (`text-qxvrzt-640x400.png`), another picture of the same size. The gate reads their
//! bytes and judges nothing of them: its checks are on the JSON replies' token counts and text.
//!
//! Without a load:
//!
//! - `a_draft_word_beside_mmproj_is_refused`: `--mmproj` with `BLOOMERY_DRAFT=lookup` or `recall` stops before any plan
//!   (non-zero, its stderr naming the lever and `--mmproj`, no `plan` record).
//! - `the_plan_under_mmproj_serves_recall`: `--mmproj --plan`, the draft word unset, plans (exit 0) and its `draft rule`
//!   record names the recall draft; under `BLOOMERY_DRAFT=off` it names `off`. A media load takes no DSpark draft, so the
//!   unset word's draft is the recall draft there.
//!
//! One server as a user starts it under `--mmproj`, the draft word unset:
//!
//! - `load_and_listen`: the `draft rule` names the recall draft, the `vision_seat` record comes before the `load` record
//!   and the encoder's `vision` record before the `listening` record.
//! - `the_prompt_is_the_oracles_ids`: `/apply-template` of the oracle's request (`tools/ref/clefvis/requests-inkling2.jsonl`:
//!   the picture, then a sentence) carries one pad id; expanded to the image's [`SPAN`] positions it is the set's 192 ids
//!   (`ref_inkling2_vis_chatids_i1`, llama-server's chat path), the 14 ahead of the pads and the 18 after them.
//! - `openai_image_is_192_and_answers`: `/v1/chat/completions` of that request at temperature 0, three runs, each answers
//!   `usage.prompt_tokens` 192 and a message `content` holding the words `red`, `circle`, `blue` and `square`.
//! - `anthropic_image_is_192`: `/v1/messages/count_tokens` of the request with the picture as an `image` block answers 192,
//!   and `/v1/messages` of it answers `usage.input_tokens` and `cache_read_input_tokens` summing to 192.
//! - `a_shared_prefix_is_kept_whole`: a second turn of the conversation (the first request, its answer, a user turn) keeps
//!   the whole first prompt (`cache_n` at least 192: the image's span with it); the first request again with [`OTHER`] in
//!   place of the picture keeps no position of the image (`cache_n` at most the span's first position, 14): the ids of the
//!   two prompts are one across the span, the key of the image tells them apart. A request whose image sits in the
//!   prefix it keeps feeds no image; such a request the clauses above send again.
//! - `image_requests_are_never_drafted`: after the stop, the log of this server, which answered only requests that carry
//!   the picture (the ones that feed it and the ones whose cache kept it), holds no `mtp width` record.
//!
//! A second server of the same flags, for two clauses:
//!
//! - `text_requests_are_drafted_and_image_requests_are_not`: a text request, the picture and the other one alternating
//!   (four requests that each feed their image: another picture keeps nothing of the one before it, so each is a media
//!   call), two text requests more, then a one-id request that closes the last text request out (the chooser's `mtp width`
//!   record of a request prints at the slot's next prompt call, and the gate stops its server with a kill). The log holds
//!   three `mtp width` records, the text requests': an image request runs plain steps from its media call to its end,
//!   the text call after its last mark included. The text request after the images, which starts from the same empty
//!   cache as the first, answers what the first answered at temperature 0: a draft proposes and the body verifies, so
//!   the picture before it changes no id.
//! - `an_image_request_reuses_the_text_before_its_span`: the first image request of that server follows the text request
//!   of the same opening, and keeps some of its ids and none of the picture's span (`cache_n` above 0 and at most 14).

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2v_serve", gate::run())
}

#[cfg(not(feature = "deepseek41"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_inkling2v_serve: build with --features deepseek41");
    std::process::ExitCode::from(64)
}

#[cfg(feature = "deepseek41")]
mod gate {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::serve_client::{
        SeatGate, Served, base64, check, curl, json_of, server_log,
    };
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path};
    use bloomery_record::Log;
    use gguf::digest::sha256_file;
    use refset::arch::inkling2::vis::{CHATIDS, MMPROJ};
    use refset::clefvis::ClefvisSet;
    use serde_json::{Value, json};
    use vision::media::expand_spans;

    const USAGE: &str = "usage: gate_inkling2v_serve --dir <dir>";

    /// Polls of a second that bound the wait for a server to listen (the file's load, then the encoder's).
    const LISTEN_POLLS: usize = 900;

    /// The context the server is asked for: every request here is a few hundred positions.
    const CTX: u64 = 8192;

    /// The tokens each reply is allowed.
    const MAX_TOKENS: u64 = 400;

    /// The context of the gate's servers: the Mini's file and its encoder.
    const SEAT: SeatGate = SeatGate {
        model: "inkling2",
        kinds: record::BLOOMERY_SERVE_INKLING2,
    };

    /// The levers a server of the unset word runs without.
    const DSPARK_MODEL: &str = "BLOOMERY_DSPARK_MODEL";

    /// The picture the oracle's chat ids were dumped from, and its sha256.
    const PICTURE: &str = "../../tools/ref/clefvis/images/vis-640x400.png";
    const PICTURE_SHA256: &str = "bb909b2325227682e3a90996c6e97f3a5f99b080833166367e959d49c51296f4";

    /// Another picture of the picture's size.
    const OTHER: &str = "../../tools/ref/clefvis/images/text-qxvrzt-640x400.png";

    /// The positions the picture takes: 640x400 is 16x10 merged tokens.
    const SPAN: usize = 160;

    /// The oracle's prompt: the picture's 160 pads and the 32 ids of text around them.
    const ORACLE_IDS: u64 = 192;

    /// The first position of the picture's span: the 12 of the effort block, then the user message's opening and the
    /// image block's header.
    const SPAN_AT: u64 = 14;

    /// The pad id the template writes once and the prompt expands ([`expand_spans`]).
    const IMAGE_PAD_ID: u32 = 200_054;

    /// What the oracle's request asks of the picture.
    const ASK: &str = "Describe the image in one sentence and quote any text you see.";

    /// The words the picture's answer holds.
    const WORDS: [&str; 4] = ["red", "circle", "blue", "square"];

    /// The request that closes the last text request out: one word, one generated id.
    const FLUSH_ASK: &str = "Hi";

    /// What the text requests ask.
    const TEXT_ASK: &str = "Name three primary colours, then say which one of them is the warmest.";

    /// The gate's `--dir`.
    fn dir() -> Result<PathBuf, GateError> {
        SEAT.dir(USAGE)
    }

    /// The bytes of the picture `name`, a path from this crate's directory, held to `sha256` where
    /// one is given.
    fn picture(root: &Path, name: &str, sha256: Option<&str>) -> Result<Vec<u8>, GateError> {
        let path = root.join(name);
        let got = sha256_file(&path)?;
        if let Some(want) = sha256
            && got != want
        {
            return Err(format!(
                "{} is {got}; the oracle's chat ids were dumped from the picture of {want}",
                path.display()
            )
            .into());
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("picture {name}: {} bytes, sha256 {got}", bytes.len());
        Ok(bytes)
    }

    /// The user turn of the oracle's request: the picture `png` (base64), then [`ASK`].
    fn turn(png: &str) -> Value {
        json!([
            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{png}") } },
            { "type": "text", "text": ASK },
        ])
    }

    /// The `draft rule` record's draft and why, `None` where the record was not printed.
    fn rule_of(log: &Log) -> Result<Option<(String, String)>, GateError> {
        log.first(&record::DRAFT_RULE)?
            .map(|r| -> Result<(String, String), GateError> {
                Ok((r.word("drafts")?.to_owned(), r.text("why")?.to_owned()))
            })
            .transpose()
    }

    /// `a_draft_word_beside_mmproj_is_refused` (the module header).
    fn a_draft_word_beside_mmproj_is_refused(
        dir: &Path,
        (file, mmproj): (&Path, &str),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for word in ["lookup", "recall"] {
            let (status, log, text) = SEAT.plan_under(
                (dir, &format!("refuse-{word}")),
                file,
                &["--mmproj", mmproj, "--plan"],
                &[(bloomery_levers::DRAFT, Some(word))],
            )?;
            let want =
                format!("BLOOMERY_DRAFT={word} with --mmproj: an image with a draft is refused");
            let named = text.contains(&want);
            let no_plan = log.first(&record::PLAN)?.is_none();
            println!(
                "refuse {word}: exit non-zero {}; names {want:?} {named}; no plan record {no_plan}",
                !status.success()
            );
            check(
                &mut ok,
                &format!("a_draft_word_beside_mmproj_is_refused {word}"),
                !status.success() && named && no_plan,
            );
        }
        Ok(ok)
    }

    /// `the_plan_under_mmproj_serves_recall` (the module header).
    fn the_plan_under_mmproj_serves_recall(
        dir: &Path,
        (file, mmproj): (&Path, &str),
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for (name, word, want) in [
            ("plan-unset", None, "recall"),
            ("plan-off", Some("off"), "off"),
        ] {
            let (status, log, _) = SEAT.plan_under(
                (dir, name),
                file,
                &["--mmproj", mmproj, "--plan"],
                &[
                    (bloomery_levers::DRAFT, word),
                    (DSPARK_MODEL, None),
                    (bloomery_levers::MTP_WIDTH, None),
                ],
            )?;
            let rule = rule_of(&log)?;
            let seated = log.first(&record::VISION_SEAT)?.is_some();
            let named = rule.as_ref().is_some_and(|(drafts, _)| drafts == want);
            println!(
                "{name}: exit 0 {}; the draft rule {rule:?} names {want:?} {named}; the vision_seat record \
                 {seated}",
                status.success()
            );
            check(
                &mut ok,
                "the_plan_under_mmproj_serves_recall",
                status.success() && named && seated,
            );
        }
        Ok(ok)
    }

    /// What one chat answer states: its status, the prompt's tokens and the text of its message.
    struct Reply {
        status: u16,
        prompt_tokens: u64,
        cache_n: u64,
        /// The message's `content`: the answer the client reads.
        content: String,
        /// The message's `reasoning_content`.
        reasoning: String,
    }

    /// The reply in `status`/`body` of `/v1/chat/completions`.
    fn chat_reply(status: u16, body: &str) -> Result<Reply, GateError> {
        let v = json_of("/v1/chat/completions", status, body)?;
        let message = &v["choices"][0]["message"];
        let text = |key: &str| message[key].as_str().unwrap_or("").to_owned();
        Ok(Reply {
            status,
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            cache_n: v["timings"]["cache_n"].as_u64().unwrap_or(0),
            content: text("content"),
            reasoning: text("reasoning_content"),
        })
    }

    /// The clauses on one server; `false` when the server never listened.
    fn served(dir: &Path, (file, mmproj): (&Path, &str), png: &[&str]) -> Result<bool, GateError> {
        let mut ok = true;
        let d = dir.join("serve");
        std::fs::create_dir_all(&d)?;
        let (cmd, mut all) = SEAT.command(file)?;
        let ctx = CTX.to_string();
        for a in ["--port", "0", "--ctx", &ctx, "--mmproj", mmproj] {
            all.push(a.to_owned());
        }
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the server never listened: {e}");
                check(&mut ok, "load_and_listen", false);
                return Ok(ok);
            }
        };
        // A clause whose requests fail is that clause's FAIL, printed; the gate goes on.
        let mut run = |name: &str, r: Result<bool, GateError>| {
            let pass = r.unwrap_or_else(|e| {
                println!("{name}: {e}");
                false
            });
            check(&mut ok, name, pass);
        };
        let url = |p: &str| format!("http://{addr}{p}");
        let [picture, other] = png[..] else {
            return Err("two pictures".into());
        };
        let records = server_log(&err_log, record::BLOOMERY_SERVE_INKLING2)?;
        run("load_and_listen", load_and_listen(&records));
        run(
            "the_prompt_is_the_oracles_ids",
            the_prompt_is_the_oracles_ids(&url, &d, picture),
        );
        let first = openai_image_is_192_and_answers(&url, &d, picture);
        run(
            "openai_image_is_192_and_answers",
            Ok(first.as_ref().map(|r| r.0).unwrap_or(false)),
        );
        run(
            "anthropic_image_is_192",
            anthropic_image_is_192(&url, &d, picture),
        );
        if let Ok((_, message)) = &first {
            run(
                "a_shared_prefix_is_kept_whole",
                a_shared_prefix_is_kept_whole(&url, &d, (picture, other), message),
            );
        } else {
            run("a_shared_prefix_is_kept_whole", Ok(false));
        }
        println!("serve at {addr} stopped: {}", s.stop()?);
        // Every request this server answered carries the picture, in the prompt it feeds or in the
        // prefix the cache kept: none ran a drafted pass, so none printed a width record.
        let drafted = server_log(&err_log, record::BLOOMERY_SERVE_INKLING2)?
            .all(&record::MTP_WIDTH)?
            .len();
        println!("image requests only: {drafted} mtp width record(s) after the stop");
        check(&mut ok, "image_requests_are_never_drafted", drafted == 0);
        Ok(ok)
    }

    /// `text_requests_are_drafted_and_image_requests_are_not` (the module header), on a server of
    /// its own: the draft clause's requests are the server's, so the record count after its stop is
    /// theirs alone.
    fn served_draft(
        dir: &Path,
        (file, mmproj): (&Path, &str),
        png: &[&str],
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let d = dir.join("draft");
        std::fs::create_dir_all(&d)?;
        let (cmd, mut all) = SEAT.command(file)?;
        let ctx = CTX.to_string();
        for a in ["--port", "0", "--ctx", &ctx, "--mmproj", mmproj] {
            all.push(a.to_owned());
        }
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("the draft clause's server never listened: {e}");
                return Ok(false);
            }
        };
        let [picture, other] = png[..] else {
            return Err("two pictures".into());
        };
        let url = |p: &str| format!("http://{addr}{p}");
        let sent = text_and_image_requests(&url, &d, (picture, other));
        println!("the draft clause's server at {addr} stopped: {}", s.stop()?);
        let reused = sent
            .as_ref()
            .ok()
            .and_then(|st| st.get(1))
            .map(|r| r.cache_n);
        let verdict = sent.and_then(|st| drafted(&err_log, &st));
        check(
            &mut ok,
            "text_requests_are_drafted_and_image_requests_are_not",
            verdict.unwrap_or_else(|e| {
                println!("text_requests_are_drafted_and_image_requests_are_not: {e}");
                false
            }),
        );
        // The first image request follows a text request of the same opening: the cache keeps the
        // text before the picture, never a position of the picture's span.
        println!(
            "the image request after a text request kept {reused:?} ids (more than none, at most \
             {SPAN_AT}, the span's first position)"
        );
        check(
            &mut ok,
            "an_image_request_reuses_the_text_before_its_span",
            reused.is_some_and(|n| n > 0 && n <= SPAN_AT),
        );
        Ok(ok)
    }

    /// `load_and_listen` (the module header).
    fn load_and_listen(log: &Log) -> Result<bool, GateError> {
        let rule = rule_of(log)?;
        let at = |k: &record::Kind| Ok::<_, GateError>(log.first(k)?.map(|r| r.at()));
        let (seat, load, vision, listen) = (
            at(&record::VISION_SEAT)?,
            at(&record::LOAD_INKLING2)?,
            at(&record::VISION)?,
            at(&record::LISTENING_INKLING2)?,
        );
        let in_order = matches!(
            (seat, load, vision, listen),
            (Some(a), Some(b), Some(c), Some(d)) if a < b && b < c && c < d
        );
        let named = rule.as_ref().is_some_and(|(drafts, _)| drafts == "recall");
        println!(
            "serve: the draft rule {rule:?} names recall {named}; vision_seat, load, vision, listening in \
             order {in_order} ({seat:?}, {load:?}, {vision:?}, {listen:?})"
        );
        Ok(named && in_order)
    }

    /// `the_prompt_is_the_oracles_ids` (the module header).
    fn the_prompt_is_the_oracles_ids(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        png: &str,
    ) -> Result<bool, GateError> {
        let body = json!({
            "messages": [{ "role": "user", "content": turn(png) }],
            "return_prompt_ids": true,
        });
        let (st, text) = curl(&url("/apply-template"), Some(&body), false)?;
        std::fs::write(dir.join("apply-template.json"), &text)?;
        let v = json_of("/apply-template", st, &text)?;
        let ids: Vec<u32> = serde_json::from_value(v["prompt_ids"].clone())
            .map_err(|e| format!("the answer's prompt_ids: {e}"))?;
        let want = ClefvisSet::open(&CHATIDS.path(CHATIDS.sets[0]), &CHATIDS)?.ids()?;
        let got = expand_spans(&ids, IMAGE_PAD_ID, &[SPAN]);
        let same = matches!(&got, Ok(g) if g.ids == want && want.len() as u64 == ORACLE_IDS);
        println!(
            "apply-template: {} ids with {} pad id(s); expanded to {} {} the oracle's {} ids",
            ids.len(),
            ids.iter().filter(|&&t| t == IMAGE_PAD_ID).count(),
            got.as_ref().map_or(0, |g| g.ids.len()),
            if same { "equal" } else { "differ from" },
            want.len()
        );
        if !same {
            println!(
                "apply-template: the prompt {:?}",
                v["prompt"].as_str().unwrap_or("")
            );
        }
        Ok(same)
    }

    /// `openai_image_is_192_and_answers` (the module header): whether it holds, and the first run's message
    /// (the shared-prefix clause's assistant turn).
    fn openai_image_is_192_and_answers(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        png: &str,
    ) -> Result<(bool, Value), GateError> {
        let body = json!({
            "messages": [{ "role": "user", "content": turn(png) }],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
        });
        let mut ok = true;
        let mut message = Value::Null;
        for n in 1..=3 {
            let (st, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
            std::fs::write(dir.join(format!("openai-{n}.json")), &text)?;
            let reply = chat_reply(st, &text)?;
            let lower = reply.content.to_lowercase();
            let words: Vec<&str> = WORDS
                .iter()
                .filter(|w| !lower.contains(*w))
                .copied()
                .collect();
            let said = if words.is_empty() {
                "all of them".to_owned()
            } else {
                format!("all but {words:?}")
            };
            println!(
                "openai run {n}: HTTP {}, prompt_tokens {} (the oracle's {ORACLE_IDS}), cache_n {}, \
                 the answer holds {WORDS:?}: {said}",
                reply.status, reply.prompt_tokens, reply.cache_n,
            );
            println!(
                "openai run {n} content: {:?} (reasoning_content: {} characters, {:?})",
                reply.content.trim(),
                reply.reasoning.chars().count(),
                reply.reasoning.chars().take(160).collect::<String>()
            );
            let pass = reply.status == 200
                && reply.prompt_tokens == ORACLE_IDS
                && reply.prompt_tokens > reply.cache_n
                && words.is_empty();
            check(&mut ok, "openai_image_is_192_and_answers", pass);
            if n == 1 {
                message =
                    json_of("/v1/chat/completions", st, &text)?["choices"][0]["message"].clone();
            }
        }
        Ok((ok, message))
    }

    /// `anthropic_image_is_192` (the module header).
    fn anthropic_image_is_192(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        png: &str,
    ) -> Result<bool, GateError> {
        let content = json!([
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": png } },
            { "type": "text", "text": ASK },
        ]);
        let count = json!({ "messages": [{ "role": "user", "content": content }] });
        let (st, text) = curl(&url("/v1/messages/count_tokens"), Some(&count), false)?;
        let counted = json_of("/v1/messages/count_tokens", st, &text)?["input_tokens"]
            .as_u64()
            .unwrap_or(0);
        let mut body = count;
        body["max_tokens"] = json!(MAX_TOKENS);
        body["temperature"] = json!(0);
        let (st, text) = curl(&url("/v1/messages"), Some(&body), false)?;
        std::fs::write(dir.join("anthropic.json"), &text)?;
        let v = json_of("/v1/messages", st, &text)?;
        let (input, read) = (
            v["usage"]["input_tokens"].as_u64().unwrap_or(0),
            v["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0),
        );
        let total = input + read;
        println!(
            "anthropic: count_tokens {counted} (the oracle's {ORACLE_IDS}); HTTP {st}, usage input_tokens \
             {input} + cache_read_input_tokens {read} = {total}"
        );
        let lower = v["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .map(|b| b["text"].as_str().unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            })
            .unwrap_or_default();
        let words: Vec<&str> = WORDS
            .iter()
            .filter(|w| !lower.contains(*w))
            .copied()
            .collect();
        println!(
            "anthropic answer holds {WORDS:?} {}; answer: {:?}",
            words.is_empty(),
            lower.trim()
        );
        Ok(st == 200 && counted == ORACLE_IDS && total == ORACLE_IDS)
    }

    /// `a_shared_prefix_is_kept_whole` (the module header): `message` is the first request's answer, as the
    /// client sends it back.
    fn a_shared_prefix_is_kept_whole(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        (picture, other): (&str, &str),
        message: &Value,
    ) -> Result<bool, GateError> {
        let second = json!({
            "messages": [
                { "role": "user", "content": turn(picture) },
                message,
                { "role": "user", "content": "Now name the shapes you left out." },
            ],
            "temperature": 0,
            "max_tokens": 96,
        });
        let ask = |name: &str, body: &Value| -> Result<Reply, GateError> {
            let (st, text) = curl(&url("/v1/chat/completions"), Some(body), false)?;
            std::fs::write(dir.join(format!("{name}.json")), &text)?;
            chat_reply(st, &text)
        };
        let extended = ask("prefix-second-turn", &second)?;
        let other_turn = json!({
            "messages": [{ "role": "user", "content": turn(other) }],
            "temperature": 0,
            "max_tokens": 96,
        });
        let replaced = ask("prefix-another-picture", &other_turn)?;
        let kept = extended.status == 200 && extended.cache_n >= ORACLE_IDS;
        let apart = replaced.status == 200
            && replaced.cache_n <= SPAN_AT
            && replaced.prompt_tokens == ORACLE_IDS;
        println!(
            "shared prefix: the second turn keeps {} (at least {ORACLE_IDS}) {kept}, prompt_tokens {}; the \
             request with another picture keeps {} (at most {SPAN_AT}, the span's first position) {apart}, \
             prompt_tokens {}",
            extended.cache_n, extended.prompt_tokens, replaced.cache_n, replaced.prompt_tokens
        );
        Ok(kept && apart)
    }

    /// What one request of `text_requests_are_drafted_and_image_requests_are_not` answered.
    struct Sent {
        /// `image`, `text`, or `flush` (the one-id request that closes the last text request out).
        kind: &'static str,
        status: u16,
        /// The ids the server kept from the request before it.
        cache_n: u64,
        /// The message's `content` and `reasoning_content`.
        said: String,
    }

    /// The requests of `text_requests_are_drafted_and_image_requests_are_not` (the module header): a
    /// text request, the picture and the other one alternating (each request feeds its image:
    /// another picture keeps nothing of the one before it), two text requests and the one that
    /// closes them out; what each answered.
    fn text_and_image_requests(
        url: &dyn Fn(&str) -> String,
        dir: &Path,
        (picture, other): (&str, &str),
    ) -> Result<Vec<Sent>, GateError> {
        let text = json!({
            "messages": [{ "role": "user", "content": TEXT_ASK }],
            "temperature": 0,
            "max_tokens": 96,
        });
        let flush = json!({
            "messages": [{ "role": "user", "content": FLUSH_ASK }],
            "temperature": 0,
            "max_tokens": 1,
        });
        let image = |png: &str| {
            json!({
                "messages": [{ "role": "user", "content": turn(png) }],
                "temperature": 0,
                "max_tokens": 32,
            })
        };
        let mut sent = Vec::new();
        for (kind, body) in [
            ("text", text.clone()),
            ("image", image(picture)),
            ("image", image(other)),
            ("image", image(picture)),
            ("image", image(other)),
            ("text", text.clone()),
            ("text", text),
            ("flush", flush),
        ] {
            let n = sent.len();
            let (status, reply) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
            std::fs::write(dir.join(format!("draft-{kind}-{n}.json")), &reply)?;
            let got = chat_reply(status, &reply)?;
            let v = json_of("/v1/chat/completions", status, &reply)?;
            println!(
                "draft request {n} ({kind}): HTTP {status}, prompt_tokens {}, cache_n {}, {} completion tokens",
                got.prompt_tokens,
                got.cache_n,
                v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            );
            sent.push(Sent {
                kind,
                status,
                cache_n: got.cache_n,
                said: format!("{}\n{}", got.reasoning, got.content),
            });
        }
        Ok(sent)
    }

    /// The verdict of `text_requests_are_drafted_and_image_requests_are_not`, read once the server
    /// stopped: the `mtp width` records are the text requests' (a request that ran no drafted pass
    /// prints none; the last text request's prints at the closing request's prompt call, the
    /// closing request's own never does), and the text requests that start from the first one's
    /// cache say what it said.
    fn drafted(err_log: &Path, sent: &[Sent]) -> Result<bool, GateError> {
        let records = server_log(err_log, record::BLOOMERY_SERVE_INKLING2)?
            .all(&record::MTP_WIDTH)?
            .len();
        let of = |k: &str| sent.iter().filter(|r| r.kind == k).count();
        let (text, image) = (of("text"), of("image"));
        let answered = sent.iter().all(|r| r.status == 200);
        let Some(first) = sent.first() else {
            return Err("no request was sent".into());
        };
        let later: Vec<&Sent> = sent[1..]
            .iter()
            .filter(|r| r.kind == "text" && r.cache_n == first.cache_n)
            .collect();
        let same = later.iter().filter(|r| r.said == first.said).count();
        println!(
            "draft: {image} image requests, {text} text requests, every request answered {answered}; \
             {records} mtp width record(s) after the stop (the text requests' {text}); {same} of the {} \
             text request(s) after the images that start from the first one's cache (cache_n {}) say what \
             it said ({} characters)",
            later.len(),
            first.cache_n,
            first.said.len()
        );
        Ok(answered
            && records == text
            && !first.said.trim().is_empty()
            && !later.is_empty()
            && same == later.len())
    }

    pub fn run() -> Result<(), GateError> {
        let dir = dir()?;
        for lever in [
            bloomery_levers::DRAFT,
            DSPARK_MODEL,
            bloomery_levers::MTP_WIDTH,
        ] {
            if std::env::var_os(lever).is_some_and(|v| !v.is_empty()) {
                return Err(format!(
                    "{lever} is set: this gate's servers serve the unset draft word; unset it"
                )
                .into());
            }
        }
        std::fs::create_dir_all(&dir)?;
        let file = ref_model_path()?;
        let mmproj = MMPROJ;
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let png = [
            picture(root, PICTURE, Some(PICTURE_SHA256))?,
            picture(root, OTHER, None)?,
        ];
        let base64 = png.iter().map(|b| base64(b)).collect::<Vec<_>>();
        let png: Vec<&str> = base64.iter().map(String::as_str).collect();
        let mut ok = true;
        ok &= a_draft_word_beside_mmproj_is_refused(&dir, (&file, mmproj))?;
        ok &= the_plan_under_mmproj_serves_recall(&dir, (&file, mmproj))?;
        ok &= served(&dir, (&file, mmproj), &png)?;
        ok &= served_draft(&dir, (&file, mmproj), &png)?;
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_inkling2v_serve the seat under --mmproj refuses a draft word by name, plans the \
             recall draft unset, loads the encoder, renders the oracle's 192 ids for the picture's request, \
             answers the picture at 192 prompt tokens on both routes, keeps a shared prefix whole and an \
             image apart, drafts its text requests and never an image request"
        );
        Ok(())
    }
}
