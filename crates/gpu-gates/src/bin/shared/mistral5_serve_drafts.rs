//! `gate_mistral5_serve`'s drafted clauses: the seat with the file's next-token block drafting
//! (`BLOOMERY_DRAFT=mtp`: the seat drafts only where the lever asks) against the same seat with
//! `BLOOMERY_DRAFT=off`, both with `BLOOMERY_RESIDENCY=off` (the comparison's premise: the machine
//! moves experts between the card and the host by each run's own picks, so two runs' placements,
//! and the near ties they round, may differ, as `generate_mistral5` turns it off beside
//! `--mtp-check`), one server after the other on the same plan (the recipe's
//! `BLOOMERY_CARD_EXPERTS_CAP` holds both plans' card experts equal), the same requests to each:
//! - `draft_loads_under_the_lever`: the `mtp` server prints its `load draft=mtp` record and names the
//!   draft in `/props` (`engine.draft.kind` `mtp`, `n_max` the depth, `sampled` true); the `off`
//!   server names none.
//! - `drafted_answers_as_plain`: a greedy `/completion` of the body's prompt as ids answers the
//!   plain server's ids, and its passes drafted (`draft_n` > 0, `draft_n_accepted` > 0).
//! - `max_tokens_inside_a_window`: for every `n_predict` of 1 ..= [`MAX_TOKENS_LAST`] the ids and
//!   the position the answer leaves (`timings.n_past`) are the plain server's: a bounded answer's
//!   last ids are stepped (`Engine::steps_answer_tail`).
//! - `stop_string_inside_a_window`: stop strings cut from a chat turn's greedy answer (its prompt
//!   as the server renders it, `/apply-template`, sent as ids) at each eighth of its text; each
//!   answer is the plain one. A request that parts from the answer at its last id (the plain
//!   server's position) keeps the plain server's positions (`cache_n`) and answers its ids: where
//!   the answer ended inside a window (the drafted `n_past` past the plain one: rows the window
//!   fed past the stop), the rows past the cut are taken back from the verify's row states
//!   (`Body::kept`), which hold the steps' bits, not dropped to the prompt's checkpoint. A request
//!   that continues the whole answer keeps at least the plain server's positions (the drafted one
//!   holds the last id's row too; its ids may part from the plain ones at a near tie, the plain
//!   server feeding that id in a prompt pass). At least one stop must land inside a window, or the
//!   clause did not run and is red.
//! - `eos_inside_a_window`: greedy chat turns that end on the turn's end id answer the plain
//!   turns and leave the plain position: a window keeps no row past an end id
//!   (`Seat::answer_ends`).
//! - `sampled_drafts_draw_as_plain`: each request of [`SAMPLED`] (a temperature, a seed, the best
//!   logits' draw and the whole row's) answers the plain server's ids: a window draws every id it
//!   keeps from the target's own verified row, one draw of the request's generator a kept id, as the
//!   steps draw them, so the output distribution is the target's and not only near it. Each drafted
//!   (`draft_n` > 0), drafts were kept, and at least one answer is not the greedy one (the premise:
//!   the draws decided ids).
//! - `reuse_after_a_cut_drafts_as_plain`: a request that extends the last answer's first ids cuts
//!   back to the prompt's checkpoint, keeps what the plain server keeps, drafts again
//!   (`draft_n` > 0) and answers the plain ids.
//!
//! One untimed look beside them (no clause, the server's own counters): a 256-token greedy chat's
//! decode rate with drafts and without.

use std::path::Path;
use std::time::Duration;

use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::record;
use bloomery_gpu_gates::serve_client::{
    SeatGate, Served, check, curl, ids_of, json_of, server_log,
};
use serde_json::{Value, json};

/// The largest `n_predict` of `max_tokens_inside_a_window`: past two windows of the default
/// depth's four rows, so every offset inside a window ends one.
const MAX_TOKENS_LAST: usize = 9;

/// The ids of the greedy answer the drafted clauses read.
const ANSWER_TOKENS: usize = 64;

/// Stop strings cut from the greedy answer: one at each of these eighths of its text.
const STOP_AT: [usize; 7] = [1, 2, 3, 4, 5, 6, 7];

/// The characters of a stop string.
const STOP_CHARS: usize = 3;

/// The chat turn whose greedy answer, as ids, the stop strings are cut from: varied prose (the
/// body's prompt continues as a table of repeats, where no cut stands where it first occurs).
const STOP_ASK: &str = LOOK_ASK;

/// The ids a request that continues an answer generates.
const CONTINUE_TOKENS: usize = 16;

/// Polls of a second that bound the wait for a server to listen.
const LISTEN_POLLS: usize = 1000;

/// Short chat turns that end on the turn's end id within [`CHAT_TOKENS`].
const EOS_ASKS: [&str; 3] = [
    "Reply with one word: the capital of France.",
    "Reply with one number: two plus three.",
    "Say hello in one short sentence.",
];

/// The most ids a chat turn of `eos_inside_a_window` generates.
const CHAT_TOKENS: usize = 400;

/// The untimed look's chat.
const LOOK_ASK: &str =
    "Write a short story about a lighthouse keeper who finds a message in a bottle.";

/// The untimed look's ids.
const LOOK_TOKENS: usize = 256;

/// The requests of `sampled_drafts_draw_as_plain`: temperature, seed, `top_k` (40 is read from the
/// card's best logits, 0 from the whole row).
const SAMPLED: [(f64, u32, u32); 4] = [(0.6, 7, 40), (0.6, 11, 0), (1.0, 7, 40), (1.0, 3, 0)];

/// The ids a request of [`SAMPLED`] generates.
const SAMPLED_TOKENS: usize = 48;

/// What one `/completion` or chat answered.
#[derive(Clone, Debug, Default)]
struct Answer {
    ids: Vec<u32>,
    content: String,
    stop: String,
    n_past: u64,
    cache_n: u64,
    draft_n: Option<u64>,
    accepted: Option<u64>,
    draft_off: Option<String>,
    rate: f64,
}

impl Answer {
    /// A `/completion` reply (`return_tokens`) or a chat reply (no ids: the text and the finish).
    fn of(v: &Value) -> Result<Answer, GateError> {
        let t = &v["timings"];
        let chat = v.get("choices").is_some();
        Ok(Answer {
            ids: if chat {
                Vec::new()
            } else {
                ids_of(&v["tokens"])?
            },
            content: if chat {
                format!(
                    "{}|{}",
                    v["choices"][0]["message"]["reasoning_content"]
                        .as_str()
                        .unwrap_or(""),
                    v["choices"][0]["message"]["content"].as_str().unwrap_or("")
                )
            } else {
                v["content"].as_str().unwrap_or("").to_owned()
            },
            stop: if chat {
                v["choices"][0]["finish_reason"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned()
            } else {
                v["stop_type"].as_str().unwrap_or("").to_owned()
            },
            n_past: t["n_past"]
                .as_u64()
                .ok_or_else(|| format!("timings.n_past missing: {t}"))?,
            cache_n: t["cache_n"].as_u64().unwrap_or(0),
            draft_n: t["draft_n"].as_u64(),
            accepted: t["draft_n_accepted"].as_u64(),
            draft_off: t["draft_off"].as_str().map(str::to_owned),
            rate: t["predicted_per_second"].as_f64().unwrap_or(0.0),
        })
    }
}

/// One stop string's requests: the answer it ends, the request that parts from the answer at its
/// last id (the plain server's position), and the request that continues the whole answer.
#[derive(Debug, Default)]
struct Stopped {
    word: String,
    answer: Answer,
    parted: Answer,
    whole: Answer,
}

/// Everything one server answered, in the order asked.
#[derive(Debug, Default)]
struct Runs {
    props: Value,
    loaded: bool,
    greedy: Answer,
    bounded: Vec<Answer>,
    story: Answer,
    stops: Vec<Stopped>,
    eos: Vec<Answer>,
    sampled: Vec<Answer>,
    reuse: (Answer, Answer),
    look: Answer,
}

/// `POST path` with `body` on the server at `base`, its JSON.
fn ask(base: &str, path: &str, body: &Value) -> Result<Value, GateError> {
    let (st, text) = curl(&format!("{base}{path}"), Some(body), false)?;
    json_of(path, st, &text)
}

/// `/completion` of `prompt` as ids, greedy unless `extra` says otherwise.
fn complete(base: &str, prompt: &[u32], n: usize, extra: &Value) -> Result<Answer, GateError> {
    let mut b = json!({
        "prompt": prompt, "n_predict": n, "temperature": 0, "return_tokens": true,
        "cache_prompt": false,
    });
    if let (Some(o), Some(e)) = (b.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            o.insert(k.clone(), v.clone());
        }
    }
    Answer::of(&ask(base, "/completion", &b)?)
}

/// A greedy chat turn of `content` of at most `n` ids, no probabilities (a pass reads none).
fn chat(base: &str, content: &str, n: usize) -> Result<Answer, GateError> {
    let b = json!({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": n, "temperature": 0, "cache_prompt": false,
    });
    Answer::of(&ask(base, "/v1/chat/completions", &b)?)
}

/// The stop strings of `answer`'s text ([`STOP_AT`]): from each eighth on, the first run of
/// [`STOP_CHARS`] characters, none of them blank, whose first place in the text is where it
/// stands (so the stop ends the answer there), each once. Any text gives them: the answer may
/// be words, code or marks.
fn stop_cuts(answer: &str) -> Vec<String> {
    let at: Vec<(usize, char)> = answer.char_indices().collect();
    let mut out: Vec<String> = Vec::new();
    for &e in &STOP_AT {
        let from = at.len() * e / 8;
        let cut = (from..at.len().saturating_sub(STOP_CHARS)).find_map(|i| {
            let run = &at[i..i + STOP_CHARS];
            if run.iter().any(|(_, c)| c.is_whitespace() || c.is_control()) {
                return None;
            }
            let end = at.get(i + STOP_CHARS).map_or(answer.len(), |(b, _)| *b);
            let w = &answer[run[0].0..end];
            (answer.find(w) == Some(run[0].0)).then(|| w.to_owned())
        });
        if let Some(w) = cut.filter(|w| !out.contains(w)) {
            out.push(w);
        }
    }
    out
}

/// The requests of the module doc on the server at `base`; `stops` the stop strings (cut from
/// this server's greedy answer when empty).
fn runs(base: &str, prompt: &[u32], stops: &mut Vec<String>) -> Result<Runs, GateError> {
    let (st, text) = curl(&format!("{base}/props"), None, false)?;
    let props = json_of("/props", st, &text)?;
    let greedy = complete(base, prompt, ANSWER_TOKENS, &json!({}))?;
    let bounded = (1..=MAX_TOKENS_LAST)
        .map(|n| complete(base, prompt, n, &json!({})))
        .collect::<Result<Vec<_>, _>>()?;
    let rendered = ask(
        base,
        "/apply-template",
        &json!({"messages": [{"role": "user", "content": STOP_ASK}], "return_prompt_ids": true}),
    )?;
    let asked = ids_of(&rendered["prompt_ids"])?;
    let story = complete(base, &asked, ANSWER_TOKENS, &json!({}))?;
    if stops.is_empty() {
        *stops = stop_cuts(&story.content);
    }
    let cont: Vec<u32> = prompt.iter().copied().take(12).collect();
    let mut stopped = Vec::new();
    let stop_at = |w: &str| {
        complete(
            base,
            &asked,
            ANSWER_TOKENS,
            &json!({"stop": [w], "cache_prompt": true}),
        )
    };
    let after = |ids: &[u32]| {
        let mut next = asked.clone();
        next.extend_from_slice(ids);
        next.extend_from_slice(&cont);
        complete(base, &next, CONTINUE_TOKENS, &json!({"cache_prompt": true}))
    };
    for w in stops.iter() {
        let answer = stop_at(w)?;
        let parted = after(&answer.ids[..answer.ids.len().saturating_sub(1)])?;
        // The answer again, so the whole answer's continuation cuts where this answer left it.
        stop_at(w)?;
        let whole = after(&answer.ids)?;
        stopped.push(Stopped {
            word: w.clone(),
            answer,
            parted,
            whole,
        });
    }
    let eos = EOS_ASKS
        .iter()
        .map(|q| chat(base, q, CHAT_TOKENS))
        .collect::<Result<Vec<_>, _>>()?;
    let sampled = SAMPLED
        .iter()
        .map(|&(t, seed, k)| {
            let of = json!({"temperature": t, "seed": seed, "top_k": k, "ignore_eos": true});
            complete(base, &asked, SAMPLED_TOKENS, &of)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first = complete(base, prompt, 32, &json!({"cache_prompt": true}))?;
    let mut next = prompt.to_vec();
    next.extend(first.ids.iter().copied().take(8));
    next.extend_from_slice(&cont);
    let second = complete(base, &next, 32, &json!({"cache_prompt": true}))?;
    let look = chat(base, LOOK_ASK, LOOK_TOKENS)?;
    Ok(Runs {
        props,
        loaded: false,
        greedy,
        bounded,
        story,
        stops: stopped,
        eos,
        sampled,
        reuse: (first, second),
        look,
    })
}

/// One server of `seat` on `file` at `ctx` under `draft` (`None` unset), its [`runs`]; its logs
/// in `<dir>/<name>/`.
fn served(
    seat: &SeatGate,
    (file, ctx): (&Path, u64),
    (dir, name): (&Path, &str),
    draft: Option<&str>,
    (prompt, stops): (&[u32], &mut Vec<String>),
) -> Result<Runs, GateError> {
    let d = dir.join(name);
    std::fs::create_dir_all(&d)?;
    let (mut cmd, mut all) = seat.command(file)?;
    match draft {
        Some(w) => cmd.env(bloomery_levers::DRAFT, w),
        None => cmd.env_remove(bloomery_levers::DRAFT),
    };
    cmd.env(bloomery_levers::RESIDENCY, "off");
    let ctx = ctx.to_string();
    // No prompt cache on either arm: the clauses read the cuts of the live sequence.
    all.extend(["--port", "0", "--ctx", ctx.as_str(), "--cache-ram", "0"].map(str::to_owned));
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let mut s = Served::spawn_cmd(cmd, &all, &d)?;
    let err_log = d.join("server.err");
    let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1));
    let got = addr.and_then(|a| runs(&format!("http://{a}"), prompt, stops));
    println!("{name}: server stopped: {}", s.stop()?);
    let mut r = got?;
    r.loaded = server_log(&err_log, seat.kinds)?
        .first(&record::LOAD_DRAFT_HYBRID)?
        .is_some();
    Ok(r)
}

/// The drafted clauses (module doc) of the seat on `file` at `ctx`, the body's `prompt` as ids.
pub fn clauses(
    seat: &SeatGate,
    (file, ctx): (&Path, u64),
    dir: &Path,
    prompt: &[u32],
) -> Result<bool, GateError> {
    let mut ok = true;
    let mut stops = Vec::new();
    let on = served(
        seat,
        (file, ctx),
        (dir, "drafts-on"),
        Some("mtp"),
        (prompt, &mut stops),
    )?;
    let off = served(
        seat,
        (file, ctx),
        (dir, "drafts-off"),
        Some("off"),
        (prompt, &mut stops),
    )?;
    println!(
        "drafts: the story's greedy answer ({} chars, equal {}) {:?}; stop strings {stops:?}",
        on.story.content.chars().count(),
        on.story.ids == off.story.ids,
        on.story.content.chars().take(160).collect::<String>()
    );
    let (dn, dp) = (&on.props["engine"]["draft"], &off.props["engine"]["draft"]);
    println!(
        "drafts: /props engine.draft on {dn}, off {dp}; load draft=mtp on {}, off {}",
        on.loaded, off.loaded
    );
    check(
        &mut ok,
        "draft_loads_under_the_lever",
        on.loaded
            && !off.loaded
            && dn["kind"] == "mtp"
            && dn["n_max"].as_u64().is_some_and(|n| n >= 1)
            && dn["sampled"] == true
            && dp.is_null(),
    );
    let (g, p) = (&on.greedy, &off.greedy);
    println!(
        "drafts: greedy {} ids, equal {}; draft_n {:?} accepted {:?}; plain draft_n {:?}",
        g.ids.len(),
        g.ids == p.ids,
        g.draft_n,
        g.accepted,
        p.draft_n
    );
    check(
        &mut ok,
        "drafted_answers_as_plain",
        g.ids == p.ids
            && !g.ids.is_empty()
            && g.draft_n.is_some_and(|n| n > 0)
            && g.accepted.is_some_and(|n| n > 0),
    );
    let mut bounded = true;
    for (i, (a, b)) in on.bounded.iter().zip(&off.bounded).enumerate() {
        let same = a.ids == b.ids && a.n_past == b.n_past;
        println!(
            "drafts: n_predict {}: ids equal {}, n_past {} / plain {}",
            i + 1,
            a.ids == b.ids,
            a.n_past,
            b.n_past
        );
        bounded &= same;
    }
    check(
        &mut ok,
        "max_tokens_inside_a_window",
        bounded && on.bounded.len() == MAX_TOKENS_LAST,
    );
    let (mut stopped, mut inside) = (on.stops.len() == off.stops.len() && !on.stops.is_empty(), 0);
    for (o, p) in on.stops.iter().zip(&off.stops) {
        let (a, pa) = (&o.answer, &p.answer);
        let landed = a.n_past > pa.n_past;
        println!(
            "drafts: stop {:?}: answer equal {} ({} / {}), n_past {} / plain {} (inside a window \
             {landed}); parted at its last id keeps {} / plain {}, ids equal {}; the whole \
             answer continued keeps {} / plain {}, ids equal {}",
            o.word,
            a.ids == pa.ids && a.content == pa.content,
            a.stop,
            pa.stop,
            a.n_past,
            pa.n_past,
            o.parted.cache_n,
            p.parted.cache_n,
            o.parted.ids == p.parted.ids,
            o.whole.cache_n,
            p.whole.cache_n,
            o.whole.ids == p.whole.ids
        );
        stopped &= a.ids == pa.ids && a.content == pa.content && a.stop == pa.stop;
        stopped &= o.parted.cache_n == p.parted.cache_n && o.parted.ids == p.parted.ids;
        stopped &= o.whole.cache_n >= p.whole.cache_n;
        inside += usize::from(landed);
    }
    check(
        &mut ok,
        "stop_string_inside_a_window",
        stopped && inside > 0,
    );
    let mut eos = on.eos.len() == off.eos.len();
    let mut ended = 0;
    for (a, b) in on.eos.iter().zip(&off.eos) {
        println!(
            "drafts: chat {:?} / plain {:?}: text equal {}, n_past {} / plain {}, draft_n {:?}",
            a.stop,
            b.stop,
            a.content == b.content,
            a.n_past,
            b.n_past,
            a.draft_n
        );
        eos &= a.content == b.content && a.stop == b.stop && a.n_past == b.n_past;
        ended += usize::from(b.stop == "stop");
    }
    check(&mut ok, "eos_inside_a_window", eos && ended > 0);
    let mut sampled = on.sampled.len() == SAMPLED.len() && off.sampled.len() == SAMPLED.len();
    let mut drawn = false;
    for ((s, p), (t, seed, k)) in on.sampled.iter().zip(&off.sampled).zip(SAMPLED) {
        let apart = s.ids.iter().zip(&p.ids).position(|(a, b)| a != b);
        println!(
            "drafts: sampled T {t} seed {seed} top_k {k}: {} ids, first apart {apart:?}, draft_n \
             {:?} accepted {:?}, draft_off {:?}",
            s.ids.len(),
            s.draft_n,
            s.accepted,
            s.draft_off
        );
        sampled &= s.ids == p.ids && s.ids.len() == SAMPLED_TOKENS && s.draft_off.is_none();
        sampled &= s.draft_n.is_some_and(|n| n > 0) && s.accepted.is_some_and(|n| n > 0);
        let n = p.ids.len().min(off.story.ids.len());
        drawn |= p.ids[..n] != off.story.ids[..n];
    }
    println!("drafts: a sampled answer left the greedy one: {drawn}");
    check(&mut ok, "sampled_drafts_draw_as_plain", sampled && drawn);
    let ((f, r), (pf, pr)) = (&on.reuse, &off.reuse);
    println!(
        "drafts: reuse first equal {}; second keeps {} / plain {}, draft_n {:?} accepted {:?}, \
         ids equal {}",
        f.ids == pf.ids,
        r.cache_n,
        pr.cache_n,
        r.draft_n,
        r.accepted,
        r.ids == pr.ids
    );
    check(
        &mut ok,
        "reuse_after_a_cut_drafts_as_plain",
        f.ids == pf.ids
            && r.cache_n == pr.cache_n
            && r.cache_n > 0
            && r.draft_n.is_some_and(|n| n > 0)
            && r.ids == pr.ids,
    );
    println!(
        "drafts look (untimed, the server's own counters): a {LOOK_TOKENS}-id greedy chat decodes \
         {:.1} tok/s with drafts (draft_n {:?}, accepted {:?}), {:.1} tok/s with BLOOMERY_DRAFT=off",
        on.look.rate, on.look.draft_n, on.look.accepted, off.look.rate
    );
    Ok(ok)
}
