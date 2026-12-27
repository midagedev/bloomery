//! The clauses of a serve gate whose body reads its prompts in walks of units (`PromptBody`), lends its card
//! experts to a long one and keeps checkpoints of what it read, one owner for every family of it. A gate hands
//! its family's facts and pins ([`Walks`]); the clauses it runs, what each holds and what turns it red are in
//! its own doc.
//!
//! A pin a family has not read yet is `None`: the clause then judges its counts, prints the reading and says
//! that it is not judged, and the family's first run pins it.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use bloomery_gpu::Gpu;
use bloomery_gpu::dspark::ring::CUT_REACH;
use bloomery_gpu_gates::serve_client::{
    ChatReply, SeatGate, Served, completion, curl, draft_counts, json_of, metric, rendered,
    repeated_ids, residency_lever_resolved, server_log, slot_action, tokenized,
};
use bloomery_gpu_gates::{GateError, record, tier};
use serde_json::{Value, json};

use crate::kv_squeeze::squeeze_but;
use crate::serve_gate;

/// A family's walks: what its body does, and what its answers may part by.
pub struct Walks {
    /// The units of a walk.
    pub units: usize,
    /// `BLOOMERY_PREFILL_GROUP`'s word for them, which holds a plan's reserve of them on any budget. `None`
    /// where the lever does not reach their count: such a plan keeps them by itself where its experts lend a
    /// long prompt its segments.
    pub lever: Option<&'static str>,
    /// The rows of the shortest walk that streams whole layers where the host is the other path.
    pub least: usize,
    /// The fewest ids of a walk that shares its layers with the host ([`split_prompts`]); `None` where the
    /// family shares none.
    pub split: Option<usize>,
    /// The ids past the last checkpoint before a call's end.
    pub tail: usize,
    /// How many of them the call behind the shortest walk runs by themselves: none where the walk takes that
    /// checkpoint inside, or is too short to have one.
    pub apart: usize,
    pub deep: Deep,
    /// The share of the card's experts a budget leaves to the host for the long prompts: near the most that
    /// leaves the card two layers' room to lend, so that the host has experts for the residency to move.
    pub share: (u64, u64),
    /// The largest difference of a logprob between a row kept as steps wrote it and one a unit wrote, on the
    /// fixture.
    pub stepped: Option<f64>,
    /// The same between a server that streams whole layers and one that holds every expert on the card.
    pub bulk: Option<f64>,
    /// The ids of a long prompt's answer that band judges, from the first, which the prompt's own passes
    /// make; each after it is a step on what the last ones left, and carries their rounding further.
    pub bulk_ids: usize,
    pub floor: Floor,
}

/// The deep cut: a prompt whose call leaves checkpoints, its reply, and a request that shares most of the
/// prompt.
pub struct Deep {
    /// How many of the [`DEEP_LED`] ids the prompt shares with the slot the body keeps.
    pub led_kept: usize,
    /// The first request's reply, and the least of it that puts the cut past what the body keeps by position.
    pub reply: usize,
    pub least: usize,
}

/// [`FloorAsk::apart`] of the short prompt and of the long one.
pub struct Floor {
    pub short: Option<f64>,
    pub long: Option<f64>,
}

impl Walks {
    /// The start of the deep call's tail, the checkpoint the cut returns to.
    const fn deep_kept(&self) -> usize {
        DEEP - 1 - self.tail
    }

    /// The ids the second request shares with the first: past the checkpoint.
    const fn deep_shared(&self) -> usize {
        self.deep_kept() + 6
    }

    /// The shortest prompt whose call streams whole layers: the walk, the ids it leaves to a call of their
    /// own, and the last id, stepped.
    pub const fn long(&self) -> usize {
        self.least + self.apart + 1
    }
}

/// What a clause says of a reading its family has no pin for.
const UNPINNED: &str = "read, not judged: no pin yet";

fn at_most(band: Option<f64>) -> String {
    band.map_or_else(|| UNPINNED.to_owned(), |b| format!("at most {b}"))
}

/// The logprobs a token of a [`probed`] answer names.
const PROBS: usize = 5;

/// The prompt of [`stepped_rows`] and what follows its reply.
const STEPPED_TEXT: &str = "A potter in the hill town fired his kiln twice a year. In spring he \
    made bowls for the market, plain and grey, and in autumn he made one large jar that he never \
    sold. The neighbours guessed at what the jars were for: some said rain, some said letters, and \
    a child said they held the sound of the bell that was lost in the flood. When the potter grew \
    old he";
const STEPPED_ASK: &str = " The child, grown by then, opened the first jar and";
/// The tokens each run of it makes.
const STEPPED_TOKENS: usize = 64;

/// The ids the deep cut's first prompt shares with what the slot holds.
const DEEP_LED: usize = 16;
/// The deep cut's first prompt: past them three units of 512 less one, the last id stepped.
const DEEP: usize = DEEP_LED + 1536;
/// What the second request adds to the shared ids, and the tokens it makes.
const DEEP_TAIL: usize = 64;
const DEEP_TOKENS: usize = 16;
/// The tokens the hung-up stream asks, and the event its client leaves at.
const HUNG_ASKED: usize = 1024;
const HUNG_AT: usize = 8;

/// The tokens each answer of the long prompts makes.
pub const BULK_TOKENS: usize = 24;
/// The form of their caches, whose rows keep every bit: a 4-bit row turns a rounding of the kernels into a
/// step of its code.
pub const BULK_FORM: [&str; 2] = ["--cache-type-k", "f16"];
/// The positions the floor clause's plan spreads its experts at, its server's context, and its long prompt:
/// past a page of a layer's rows in hq4 at 416 bytes a row.
const FLOOR: &str = "1024";
const FLOOR_CTX: usize = 9_728;
const FLOOR_IDS: usize = 9_400;
pub const DEEP_TEXT: &str = "A ship left the harbour at dawn with a cargo of salt and copper.";
pub const DEEP_OTHER: &str = "Seven quiet lamps burned above the empty station platform.";

/// A greedy `/completion` of `ids`, `n` tokens, each with its [`PROBS`] best logprobs, the slot's
/// prefix kept as `cache` says; its body in `<dir>/<name>.json`.
pub fn probed(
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
pub fn named(v: &Value) -> Result<Vec<Vec<(u32, f64)>>, GateError> {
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
pub fn reply(best: &[Vec<(u32, f64)>]) -> ChatReply {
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

/// Two answers of [`probed`] to one prompt, and how far the logprobs both name lie apart, up to the first id
/// that differs.
pub struct Apart {
    /// The first answer's ids, and the second as [`reply`] reads it.
    ids: Vec<u32>,
    want: ChatReply,
    /// The largest difference, and the token it lies at.
    logprob: f64,
    at: usize,
    /// The median difference, the upper one of an even count: half of the logprobs or more lie at least that
    /// far apart. NaN, which no band holds, where the answers share no name.
    median: f64,
}

/// How far two answers may lie apart. A choice of experts or of rows that a rounding flips moves the tokens it
/// falls on and leaves the others, so honest answers may part far at a few tokens; a wrong row or a wrong
/// expert that most tokens read moves the median.
#[derive(Clone, Copy)]
pub struct Band {
    /// The largest difference of a logprob.
    pub most: f64,
    /// The median difference; `None` holds the answers by the largest alone.
    pub median: Option<f64>,
    /// How far each of the two best may have moved where the ids part ([`Apart::follows`]).
    pub best: f64,
}

impl Band {
    /// `b` for the largest difference and for the two best where the ids part, the median not judged.
    pub const fn flat(b: f64) -> Band {
        Band {
            most: b,
            median: None,
            best: b,
        }
    }
}

impl Apart {
    fn of(a: &Value, b: &Value) -> Result<Apart, GateError> {
        Apart::over(a, b, usize::MAX)
    }

    /// [`Apart::of`] the answers' first `n` ids.
    fn over(a: &Value, b: &Value, n: usize) -> Result<Apart, GateError> {
        let (mut a, mut b) = (named(a)?, named(b)?);
        a.truncate(n);
        b.truncate(n);
        let (ids, want) = (reply(&a).ids, reply(&b));
        let agree = ids
            .iter()
            .zip(&want.ids)
            .take_while(|(x, y)| x == y)
            .count();
        let mut apart: Vec<(f64, usize)> = a
            .iter()
            .zip(&b)
            .take(agree + 1)
            .enumerate()
            .flat_map(|(at, (a, b))| {
                a.iter().filter_map(move |(id, x)| {
                    b.iter()
                        .find(|(other, _)| other == id)
                        .map(|(_, y)| ((x - y).abs(), at))
                })
            })
            .collect();
        apart.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (logprob, at) = apart.last().copied().unwrap_or((0.0, 0));
        let median = apart.get(apart.len() / 2).map_or(f64::NAN, |m| m.0);
        Ok(Apart {
            ids,
            want,
            logprob,
            at,
            median,
        })
    }

    /// [`ChatReply::follows`] of the first answer in the second, each of whose two best moves by at
    /// most `band`.
    fn follows(&self, band: f64) -> (usize, Option<f64>, bool) {
        self.want.follows(&self.ids, self.ids.len(), 2.0 * band)
    }

    /// [`Apart::holds`] of a flat band.
    fn within(&self, band: Option<f64>) -> bool {
        self.holds(band.map(Band::flat))
    }

    /// Whether the answers are within `band`; with none, only that there are answers to read.
    fn holds(&self, band: Option<Band>) -> bool {
        let near = |b: Band| {
            self.follows(b.best).2
                && self.logprob <= b.most
                && b.median.is_none_or(|m| self.median <= m)
        };
        !self.ids.is_empty() && band.is_none_or(near)
    }
}

/// `stepped_rows_answer_as_a_unit` (the gate's doc) on the running server.
pub fn stepped_rows(
    w: &Walks,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
) -> Result<bool, GateError> {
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
    let fixture = matches!(tier::Tier::from_env()?, tier::Tier::Fixture);
    let read = Apart::of(&live, &cold)?;
    let (agree, gap, _) = read.follows(w.stepped.unwrap_or(0.0));
    let apart = read.logprob;
    let judged = w.stepped.filter(|_| fixture);
    let band = match w.stepped {
        Some(b) if fixture => format!("judged: under twice {b}, at most {b}"),
        Some(_) => "the whole file: read, not judged".to_owned(),
        None => UNPINNED.to_owned(),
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
    Ok(rows && read.within(judged))
}

/// The deep cut's two requests, the slot holding [`STEPPED_TEXT`]'s prompt: the first's answer,
/// the second's ids and its answer.
fn deep_asks(
    w: &Walks,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
) -> Result<(Value, Vec<u32>, Value), GateError> {
    let ask = |name: &str, ids: &[u32], n: usize| probed(url, dir, name, (ids, n, true));
    let mut first = tokenized(url, STEPPED_TEXT)?;
    first.truncate(DEEP_LED);
    first.extend(repeated_ids(url, DEEP_TEXT, DEEP - DEEP_LED)?);
    let mut second = first[..w.deep_shared()].to_vec();
    second.extend(repeated_ids(url, DEEP_OTHER, DEEP_TAIL)?);
    let opened = ask("deep_first", &first, w.deep.reply)?;
    let made = opened["tokens"].as_array().map_or(0, Vec::len);
    if made < w.deep.least {
        return Err(format!(
            "the deep cut's first reply is {made} tokens: under {} the body may still reach the cut and no \
             checkpoint is asked for",
            w.deep.least
        )
        .into());
    }
    let back = ask("deep_back", &second, DEEP_TOKENS)?;
    Ok((opened, second, back))
}

/// `deep_cut_returns_to_a_checkpoint` (the gate's doc) on the running server, after
/// `stepped_rows`, which leaves its prompt in the slot.
pub fn deep_cut(w: &Walks, url: &dyn Fn(&str) -> String, dir: &Path) -> Result<bool, GateError> {
    let (opened, second, back) = deep_asks(w, url, dir)?;
    let made = opened["tokens"].as_array().map_or(0, Vec::len);
    let fresh = probed(url, dir, "deep_fresh", (&second, DEEP_TOKENS, false))?;
    let kept = |v: &Value| v["timings"]["cache_n"].as_u64();
    let probs = |v: &Value| v["completion_probabilities"].as_array().map_or(0, Vec::len);
    let same = back["completion_probabilities"] == fresh["completion_probabilities"];
    println!(
        "deep cut: {DEEP} ids, {:?} of them kept (want {}), and {made} tokens, then {} ids that share {}: \
         kept {:?} (want {}), the cache-off run {:?} (want 0); {} and {} tokens with probabilities, the same \
         values {same}",
        kept(&opened),
        w.deep.led_kept,
        second.len(),
        w.deep_shared(),
        kept(&back),
        w.deep_kept(),
        kept(&fresh),
        probs(&back),
        probs(&fresh),
    );
    Ok(kept(&opened) == Some(w.deep.led_kept as u64)
        && kept(&back) == Some(w.deep_kept() as u64)
        && kept(&fresh) == Some(0)
        && probs(&back) > 0
        && same)
}

/// The clauses of [`conversations`], in the order it answers them.
pub const TURN_KEPT: &str = "an_edited_message_keeps_what_stands_before_it";
pub const SYSTEM_KEPT: &str = "a_new_conversation_keeps_the_system_prompt";
pub const CACHE_FILE_BACK: &str = "a_cache_file_answers_as_the_slot_it_saved";
pub const SLOT_FILE_BACK: &str = "a_slot_file_answers_as_the_slot_it_saved";
pub const POINTS_TOLD: &str = "the_cache_line_names_the_checkpoints_of_the_plan";

/// The system prompt's sentence and how often it stands there: a prompt of more than two units before the
/// first message.
const TALK_SYSTEM: usize = 90;
/// The user's messages, each longer than the ids a call walks past its last checkpoint.
const TALKS: [&str; 3] = [
    STEPPED_TEXT,
    "The lamps on the platform were lit one by one, though no train had stopped there for a year. A \
     porter swept the stairs each evening, read the old timetable aloud, and wrote the names of the \
     stations in a small green book that he kept in his coat. Which of them had he visited",
    "Nobody in the valley could say who had planted the orchard on the north slope, where the frost \
     stayed until noon. The trees bore fruit every second year, small and very sweet, and the birds \
     left it alone. When the surveyor came with her maps, what did she find there",
];
/// How often the assistant's sentence stands in its reply between two of them: more than a unit.
const TALK_SAID: usize = 60;
/// The tokens each of their answers makes.
const TALK_TOKENS: usize = 16;
/// The names of the two files, and of the cache file's copy with its last byte cut off.
const TALK_SLOT: &str = "talk-slot.bin";
const TALK_CACHE: &str = "talk-cache";
const TALK_CUT: &str = "talk-cut";
/// The cache's form of the server that is refused the cache file: none of a family's unset ones.
const TALK_FORM: [&str; 2] = ["--cache-type-k", "q8_0"];

/// What the first server of [`conversations`] leaves for the second: the positions its files hold, two
/// prompts that go on from there and their answers on the live slot, and the bytes of the slot's file.
struct Talked {
    held: u64,
    asks: [(Vec<u32>, Value); 2],
    slot_bytes: Value,
}

fn cached(v: &Value) -> Option<u64> {
    v["timings"]["cache_n"].as_u64()
}

/// The positions a slot holds after `answer` to `ids`: the reply's ids but the last, which the next request
/// feeds.
fn fed(ids: &[u32], answer: &Value) -> Result<Vec<u32>, GateError> {
    let mut all = ids.to_vec();
    all.extend(reply(&named(answer)?).ids);
    all.pop();
    Ok(all)
}

/// What a family's [`conversations`] stand on.
pub struct Talk<'a> {
    /// The text its template opens a user's message with.
    pub opening: &'a str,
    /// How far below the highest position written its body takes a cut back by position: 0 for one that is cut
    /// at its checkpoints alone.
    pub reach: usize,
    /// The host bytes the plan of one sequence counts for its checkpoints, which the server's `cache` line
    /// names. `None` for a family whose seat does not name them there: the clause prints the line's figure and
    /// says that it is not judged.
    pub points: Option<u64>,
}

impl Talk<'_> {
    /// The positions the live slot that was fed `slot` keeps of `ids`: all the two share where the body takes
    /// them back by position, else those below its checkpoint at `point`.
    fn keeps(&self, slot: &[u32], ids: &[u32], point: usize) -> usize {
        let same = slot.iter().zip(ids).take_while(|(a, b)| a == b).count();
        if slot.len() - same <= self.reach {
            same
        } else {
            point
        }
    }
}

/// Whether two answers of [`probed`] write the same tokens with the same probabilities, value for value.
fn same_values(a: &Value, b: &Value) -> bool {
    let probs = |v: &Value| v["completion_probabilities"].as_array().map_or(0, Vec::len);
    probs(a) > 0 && a["completion_probabilities"] == b["completion_probabilities"]
}

/// A POST or a GET of the cache file routes, printed: its status and its JSON.
fn cache_route(
    url: &dyn Fn(&str) -> String,
    route: &str,
    body: &Value,
) -> Result<(u16, Value), GateError> {
    let (status, text) = curl(&url(route), Some(body), false)?;
    println!("{route} {body}: {status} {text}");
    Ok((status, serde_json::from_str(&text).unwrap_or(Value::Null)))
}

/// Whether the `cache` line of the server that wrote `err_log` names `points` bytes of checkpoints
/// ([`Talk::points`]).
fn points_told(err_log: &Path, points: Option<u64>) -> Result<bool, GateError> {
    let text =
        std::fs::read_to_string(err_log).map_err(|e| format!("read {}: {e}", err_log.display()))?;
    let line = text
        .lines()
        .find(|l| l.starts_with("cache ram="))
        .ok_or("the server prints no cache line")?;
    let told: Option<u64> = line
        .split_whitespace()
        .find_map(|term| term.strip_prefix("checkpoints="))
        .and_then(|n| n.parse().ok());
    match points {
        Some(want) => println!("{line:?}: checkpoints {told:?} (want {want})"),
        None => println!("{line:?}: checkpoints {told:?}, not judged: the seat does not name them"),
    }
    Ok(points.is_none_or(|want| told == Some(want)))
}

/// Conversations under one system prompt on one server, the files of its slot answered by a second, and the
/// cache file refused by a third whose cache has another form: the clauses [`TURN_KEPT`], [`SYSTEM_KEPT`],
/// [`CACHE_FILE_BACK`], [`SLOT_FILE_BACK`] and, of the first one's start, [`POINTS_TOLD`] (the gate's doc).
pub fn conversations(
    c: &serve_gate::Clauses,
    dir: &Path,
    file: &Path,
    talk: &Talk<'_>,
) -> Result<[(&'static str, bool); 5], GateError> {
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    let dir = dir.join("talks");
    let save = dir.join("save");
    std::fs::create_dir_all(&save)?;
    let folder = save.to_str().ok_or("the gate's directory is not UTF-8")?;
    let flags = ["--slot-save-path", folder];
    // Two runs of one prompt are compared value for value: every expert stays where the plan put it.
    let levers = [(bloomery_levers::RESIDENCY, Some("off"))];

    let d = dir.join("one");
    let (mut server, addr) = start(&seat, &d, file, (c.ctx, &flags), &levers)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let (turn, system, talked) = talks(&url, &d, talk)?;
    server.stop()?;
    let told = points_told(&d.join("server.err"), talk.points)?;

    let whole = std::fs::read(save.join(format!("{TALK_CACHE}.bcache")))?;
    let short = &whole[..whole.len().saturating_sub(1)];
    std::fs::write(save.join(format!("{TALK_CUT}.bcache")), short)?;
    let d = dir.join("two");
    let (mut server, addr) = start(&seat, &d, file, (c.ctx, &flags), &levers)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let (cache, slot) = files_answer(&url, &d, &talked)?;
    server.stop()?;

    let d = dir.join("form");
    let flags = [flags, TALK_FORM].concat();
    let (mut server, addr) = start(&seat, &d, file, (c.ctx, &flags), &levers)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let (status, other) = cache_route(&url, "/cache/load", &json!({ "file": TALK_CACHE }))?;
    server.stop()?;
    // The identity's own refusal names the field; the engine's, of a state it cannot read, names none.
    let error = &other["error"];
    let differs: Vec<_> = error["differs"]
        .as_array()
        .map(|fields| fields.iter().map(|d| d["field"].clone()).collect())
        .unwrap_or_default();
    let named =
        status == 409 && error["type"] == "cache_identity_mismatch" && differs == [json!("digest")];
    println!("the cache file in a server under {TALK_FORM:?}: refused by its identity {named}");
    let cache = cache && named;
    Ok([
        (TURN_KEPT, turn),
        (SYSTEM_KEPT, system),
        (CACHE_FILE_BACK, cache),
        (SLOT_FILE_BACK, slot),
        (POINTS_TOLD, told),
    ])
}

/// The three conversations of one system prompt, a user's message of [`TALKS`] each, as the server renders
/// them, and the position their message opens at, one for all: what stands before it is the same.
fn three_talks(
    url: &dyn Fn(&str) -> String,
    opening: &str,
) -> Result<([Vec<u32>; 3], usize), GateError> {
    let system = format!("{DEEP_TEXT} ").repeat(TALK_SYSTEM);
    let marker = tokenized(url, opening)?;
    let mut prompts = Vec::new();
    for user in TALKS {
        let messages = json!([
            { "role": "system", "content": system },
            { "role": "user", "content": user },
        ]);
        let ids = rendered(url, messages)?;
        let at = ids.windows(marker.len().max(1)).position(|w| w == marker);
        prompts.push((ids, at.ok_or("the template opens no user's message so")?));
    }
    let start = prompts[0].1;
    if prompts
        .iter()
        .any(|(ids, at)| *at != start || ids[..start] != prompts[0].0[..start])
    {
        let sizes: Vec<_> = prompts.iter().map(|(ids, at)| (ids.len(), *at)).collect();
        return Err(format!("the prompts (ids, first message) {sizes:?} part before it").into());
    }
    let ids: Vec<_> = prompts.into_iter().map(|(ids, _)| ids).collect();
    let talks = ids
        .try_into()
        .map_err(|_| "a prompt for each user's message")?;
    Ok((talks, start))
}

/// The first server's part of [`conversations`].
fn talks(
    url: &dyn Fn(&str) -> String,
    dir: &Path,
    talk: &Talk<'_>,
) -> Result<(bool, bool, Talked), GateError> {
    let ask = |name: &str, ids: &[u32], cache| probed(url, dir, name, (ids, TALK_TOKENS, cache));
    let system = format!("{DEEP_TEXT} ").repeat(TALK_SYSTEM);
    let marker = tokenized(url, talk.opening)?;
    let (prompts, start) = three_talks(url, talk.opening)?;
    let sizes = prompts.each_ref().map(Vec::len);

    // The slot's own: the same conversation with its message edited.
    let first = ask("talk_first", &prompts[0], true)?;
    let edited = ask("talk_edited", &prompts[1], true)?;
    let cold = ask("talk_edited_cold", &prompts[1], false)?;
    let same = same_values(&edited, &cold);
    let kept = [&first, &edited, &cold].map(cached);
    let want = talk.keeps(&fed(&prompts[0], &first)?, &prompts[1], start);
    println!(
        "conversations of {sizes:?} ids, the message at {start}: the edited message kept {kept:?} (want 0, \
         {want}, 0), the same values as with the cache off {same}"
    );
    let turn = want >= start && kept == [Some(0), Some(want as u64), Some(0)] && same;

    // The same in a conversation of two turns that another prompt interrupts: the prompt cache's session
    // goes back to its last message, not to its first.
    let other = repeated_ids(url, DEEP_OTHER, 256)?;
    let said = format!("{DEEP_OTHER} ").repeat(TALK_SAID);
    let mut twice = Vec::new();
    for user in [TALKS[1], TALKS[2]] {
        let messages = json!([
            { "role": "system", "content": system },
            { "role": "user", "content": TALKS[0] },
            { "role": "assistant", "content": said },
            { "role": "user", "content": user },
        ]);
        twice.push(rendered(url, messages)?);
    }
    let last = |ids: &[u32]| ids.windows(marker.len()).rposition(|w| w == marker);
    let again = last(&twice[0]).ok_or("the template opens no second message so")?;
    if last(&twice[1]) != Some(again) || again < start + 512 {
        return Err(format!("the second message opens at {again}, the first at {start}").into());
    }
    ask("talk_twice", &twice[0], true)?;
    ask("talk_between_turns", &other, true)?;
    let edited = ask("talk_twice_edited", &twice[1], true)?;
    let cold = ask("talk_twice_cold", &twice[1], false)?;
    let same = same_values(&edited, &cold);
    let kept = [&edited, &cold].map(cached);
    println!(
        "the second message of an interrupted conversation edited: kept {kept:?} (want {again}, 0), the same \
         values {same}"
    );
    let turn = turn && kept == [Some(again as u64), Some(0)] && same;

    // The prompt cache's: another prompt takes the slot, then a conversation under the same system prompt.
    ask("talk_between", &other, true)?;
    let branch = ask("talk_branch", &prompts[2], true)?;

    // The slot's files, and what goes on from the positions they hold.
    let mut on = prompts[2].clone();
    on.extend(reply(&named(&branch)?).ids);
    let held = on.len() as u64 - 1;
    let (status, saved) = slot_action(url, 0, "save", &json!({ "filename": TALK_SLOT }))?;
    let body = json!({ "file": TALK_CACHE, "slot": 0, "name": "talk" });
    let (cache_status, _) = cache_route(url, "/cache/save", &body)?;
    if (status, cache_status) != (200, 200) || saved["n_saved"] != json!(held) {
        return Err(format!("the slot of {held} positions was not saved to its two files").into());
    }
    let mut slot = on[..on.len() - 1].to_vec();
    let mut answered = |name: &str, more: &str| -> Result<(Vec<u32>, Value), GateError> {
        let mut ids = on.clone();
        ids.extend(tokenized(url, more)?);
        let answer = ask(name, &ids, true)?;
        let want = talk.keeps(&slot, &ids, on.len() - 1);
        if cached(&answer) != Some(want as u64) {
            let kept = cached(&answer);
            return Err(format!("{name} kept {kept:?} of {want} positions of the slot").into());
        }
        slot = fed(&ids, &answer)?;
        Ok((ids, answer))
    };
    // The second goes back over the first's ids: to where the files stand, a checkpoint of its call's start,
    // or within the body's reach to where the two part.
    let asks = [
        answered("talk_on", STEPPED_ASK)?,
        answered("talk_on_other", TALKS[1])?,
    ];

    let cold = ask("talk_branch_cold", &prompts[2], false)?;
    let same = same_values(&branch, &cold);
    let kept = [&branch, &cold].map(cached);
    println!(
        "a new conversation after another prompt took the slot kept {kept:?} (want {start}, 0), the same \
         values as with the cache off {same}"
    );
    let system = kept == [Some(start as u64), Some(0)] && same;
    let slot_bytes = saved["n_written"].clone();
    let talked = Talked {
        held,
        asks,
        slot_bytes,
    };
    Ok((turn, system, talked))
}

/// The second server's part of [`conversations`]: a fresh process over the first one's files.
fn files_answer(
    url: &dyn Fn(&str) -> String,
    dir: &Path,
    talked: &Talked,
) -> Result<(bool, bool), GateError> {
    let [(on, on_live), (other, other_live)] = &talked.asks;
    let held = talked.held;
    let ask = |name: &str, ids: &[u32]| probed(url, dir, name, (ids, TALK_TOKENS, true));
    let (cut, refused) = cache_route(url, "/cache/load", &json!({ "file": TALK_CUT }))?;
    let refused = cut == 422 && refused["error"]["type"] == "cache_corrupt";
    let (status, loaded) = cache_route(url, "/cache/load", &json!({ "file": TALK_CACHE }))?;
    let back = ask("talk_on", on)?;
    let same = same_values(&back, on_live);
    println!(
        "the cache file of {held} positions in a fresh server: a copy cut short refused {refused}; the \
         conversation that goes on kept {:?}, the live slot's values {same}",
        cached(&back)
    );
    let cache = refused
        && status == 200
        && loaded["loaded"][0]["tokens"] == json!(held)
        && cached(&back) == Some(held)
        && same;

    let (status, restored) = slot_action(url, 0, "restore", &json!({ "filename": TALK_SLOT }))?;
    let back = ask("talk_on_other", other)?;
    let same = same_values(&back, other_live);
    println!(
        "the slot file of {held} positions in a fresh server: the conversation that goes on kept {:?}, the \
         live slot's values {same}",
        cached(&back)
    );
    let slot = status == 200
        && restored["n_restored"] == json!(held)
        && restored["n_read"] == talked.slot_bytes
        && cached(&back) == Some(held)
        && same;
    Ok((cache, slot))
}

/// The clause of a server whose draft reads a context of its own ([`drafted`]).
pub const DRAFT_FOLLOWS: &str = "a_draft_reads_the_conversation_it_drafts_for";

/// The reply after which a cut to the message before it is past the rows a draft takes back by itself.
const DRAFTED_LONG: usize = CUT_REACH + 88;

/// One request of [`drafted`]: what it asks, and what the slot and the draft hold of it.
struct DraftedAsk {
    name: &'static str,
    ids: Vec<u32>,
    tokens: usize,
    /// The positions the slot keeps of it; `None` where it is another text's.
    kept: Option<usize>,
    /// The prompt's context rows the draft reads from the answer's first pass on.
    rows: usize,
}

/// The requests of [`drafted`] in their order: a conversation, its message edited, the first again with a
/// reply past the draft's own rows, the edit again; then a text of just the positions the conversations
/// share, one token, and a third conversation, which goes back to those positions of a session in the prompt
/// cache. The draft holds as many positions there as the target, of the other text.
fn drafted_asks(
    url: &dyn Fn(&str) -> String,
    opening: &str,
    window: usize,
) -> Result<Vec<DraftedAsk>, GateError> {
    let ([first, edited, branch], start) = three_talks(url, opening)?;
    let longest = first.len().max(edited.len()).max(branch.len());
    if longest > window {
        return Err(format!("prompts of {longest} ids, past the draft's window {window}").into());
    }
    let between = repeated_ids(url, DEEP_OTHER, start)?;
    let whole = |name, ids: &[u32], tokens, kept| DraftedAsk {
        name,
        ids: ids.to_vec(),
        tokens,
        kept,
        rows: ids.len(),
    };
    Ok(vec![
        whole("first", &first, TALK_TOKENS, Some(0)),
        whole("edited", &edited, TALK_TOKENS, Some(start)),
        whole("long", &first, DRAFTED_LONG, Some(start)),
        whole("edited_after_long", &edited, TALK_TOKENS, Some(start)),
        whole("between", &between, 1, None),
        DraftedAsk {
            rows: branch.len() - start,
            ..whole("branch", &branch, TALK_TOKENS, Some(start))
        },
    ])
}

/// [`DRAFT_FOLLOWS`] (the gate's doc): the seat with the draft `file.1`, whose blocks read `window` rows of
/// context, and without one, asked the same requests.
pub fn drafted(
    c: &serve_gate::Clauses,
    dir: &Path,
    (file, draft): (&Path, &Path),
    (opening, window): (&str, usize),
) -> Result<bool, GateError> {
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    let draft = draft.to_str().ok_or("the draft's path is not UTF-8")?;
    let answers = |name: &str, flags: &[&str], word| -> Result<_, GateError> {
        let d = dir.join(name);
        // Every block is verified whole, and every expert stays where the plan put it: the ids are the model's
        // alone.
        let levers = [
            (bloomery_levers::RESIDENCY, Some("off")),
            (bloomery_levers::DRAFT, word),
            (
                bloomery_levers::MTP_WIDTH,
                word.is_none().then_some("fixed"),
            ),
        ];
        let (mut server, addr) = start(&seat, &d, file, (c.ctx, flags), &levers)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let asks = drafted_asks(&url, opening, window)?;
        let mut said = Vec::new();
        for ask in &asks {
            let answer = completion(&url, &ask.ids, ask.tokens, true)?;
            std::fs::write(d.join(format!("{}.json", ask.name)), answer.to_string())?;
            said.push(answer);
        }
        server.stop()?;
        Ok((asks, said, server_log(&d.join("server.err"), c.kinds)?))
    };
    let (asks, with, log) = answers("drafted", &["--draft-model", draft], None)?;
    let (_, plain, _) = answers("undrafted", &[], Some("off"))?;

    // A prompt read in several calls prints a record a call. Its last stands an id short of the prompt's end:
    // the seat leaves that id to the answer's first pass.
    let records = log.all(&record::DRAFT_CONTEXT)?;
    let mut held = Vec::new();
    for r in &records {
        held.push((r.u64("pos")?, r.u64("rows")?));
    }
    let mut held = held.into_iter();
    let mut ok = true;
    for ((ask, with), plain) in asks.iter().zip(&with).zip(&plain) {
        let n = ask.ids.len();
        let rows = held
            .find(|&(pos, _)| pos + 1 == n as u64)
            .map(|(_, rows)| rows);
        let kept = [with, plain].map(cached);
        let made = with["tokens"].as_array().map_or(0, Vec::len);
        let same = made == ask.tokens && with["tokens"] == plain["tokens"];
        let (proposed, accepted) = draft_counts(with)?;
        let good = rows == Some(ask.rows as u64 - 1)
            && ask.kept.is_none_or(|k| kept == [Some(k as u64); 2])
            && same
            && (proposed > 0 || ask.tokens == 1);
        println!(
            "drafted {}: {n} ids, the draft reads {rows:?} rows (want {}); kept {kept:?} (want {:?}); {made} \
             tokens, those of the server with no draft {same}; {proposed} proposed, {accepted} kept: {}",
            ask.name,
            ask.rows - 1,
            ask.kept,
            if good { "ok" } else { "FAIL" },
        );
        ok &= good;
    }
    Ok(ok)
}

/// `lookup_serves_the_plain_ids` (the gate's doc): the seat under `BLOOMERY_DRAFT=lookup` and running plain
/// steps, asked a text that repeats, the turn after its answer, and that turn's sequel behind another prompt,
/// whose state comes back from the prompt cache.
pub fn looked_up(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
    /// The text's repeats, which the draft finds the last ids in, and the tokens of each answer.
    const REPEATS: usize = 6;
    const TOKENS: usize = 48;
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    let answers = |name: &str, word: &str| -> Result<Vec<Value>, GateError> {
        let d = dir.join(name);
        // Every window is verified, and every expert stays where the plan put it.
        let levers = [
            (bloomery_levers::RESIDENCY, Some("off")),
            (bloomery_levers::DRAFT, Some(word)),
            (
                bloomery_levers::MTP_WIDTH,
                (word == "lookup").then_some("fixed"),
            ),
        ];
        let (mut server, addr) = start(&seat, &d, file, (c.ctx, &[]), &levers)?;
        let url = |p: &str| format!("http://{addr}{p}");
        let text = tokenized(&url, DEEP_TEXT)?;
        let mut said = Vec::new();
        let mut ask = |name: &str, ids: &[u32], n: usize| -> Result<Vec<u32>, GateError> {
            let answer = completion(&url, ids, n, true)?;
            std::fs::write(d.join(format!("{name}.json")), answer.to_string())?;
            let made = serde_json::from_value(answer["tokens"].clone())?;
            said.push(answer);
            Ok(made)
        };
        let mut talk = text.repeat(REPEATS);
        for (turn, from_cache) in [("first", false), ("turn", false), ("resumed", true)] {
            if from_cache {
                ask("between", &tokenized(&url, DEEP_OTHER)?, 1)?;
            }
            let made = ask(turn, &talk, TOKENS)?;
            talk.extend(made);
            talk.extend(&text);
        }
        server.stop()?;
        Ok(said)
    };
    let (with, plain) = (answers("lookup", "lookup")?, answers("no-lookup", "off")?);
    let mut ok = with.len() == plain.len();
    for (i, (with, plain)) in with.iter().zip(&plain).enumerate() {
        let made = with["tokens"].as_array().map_or(0, Vec::len);
        let same = made > 0 && with["tokens"] == plain["tokens"];
        let kept = [with, plain].map(cached);
        let (proposed, accepted) = draft_counts(with)?;
        // The context follows the slot over the first two; the requests behind the cache hold no more than ids.
        let good = same && kept[0] == kept[1] && (proposed > 0 || i > 1);
        println!(
            "lookup request {i}: kept {kept:?}; {made} tokens, those of the plain server {same}; {proposed} \
             proposed, {accepted} kept: {}",
            if good { "ok" } else { "FAIL" }
        );
        ok &= good;
    }
    Ok(ok)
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

/// The card experts a walk's reserve asks for and those the plan holds beside it, off the line of a plan that
/// gave the reserve back; `None` of one that kept it.
fn walk_given_back(text: &str) -> Option<(u64, u64)> {
    let line = text
        .lines()
        .find(|l| l.starts_with("bulk prompt: planned without its walk of "))?;
    let (_, rest) = line.split_once("the room of about ")?;
    let (lend, rest) = rest.split_once(" card experts; the ")?;
    let (held, _) = rest.split_once(" there lend ")?;
    Some((lend.parse().ok()?, held.parse().ok()?))
}

/// The card budget that leaves about `part` in `of` of the card's experts to the host at `ctx`
/// positions, `None` where the plan already leaves the host some. A budget keeps room of its own
/// beside the experts, so the bytes the free plan takes less the share are a first guess: a plan under it
/// says how many experts it is off, or is refused with the bytes a plan of no card expert takes, over which
/// the share is counted. A plan that cannot lend a long prompt its segments gives its walk's
/// reserve back; one with the walk's `units` set keeps it, and its budget is one that lends them. Where no
/// lever reaches the units and the share is one that lends them, the count is over the plan with the reserve.
fn split_budget(
    seat: &SeatGate,
    dir: &Path,
    file: &Path,
    (ctx, (part, of), flags): (u64, (u64, u64), &[&str]),
    more: &[(&str, Option<&str>)],
) -> Result<Option<String>, GateError> {
    let ctx = ctx.to_string();
    type Planned = (u64, u64, u64, String);
    let ask = |budget: Option<&str>| -> Result<Result<Planned, u64>, GateError> {
        let mut levers = vec![
            (bloomery_levers::CARD_BUDGET, budget),
            (bloomery_levers::RESIDENCY, None),
        ];
        levers.extend_from_slice(more);
        let at = (dir, "residency-plan");
        let args = [&["--ctx", ctx.as_str()], flags].concat();
        let (status, log, text) = seat.plan_under(at, file, &args, &levers)?;
        if !status.success() {
            let least = text.lines().find_map(|l| {
                let (_, of) = l
                    .split_once(" bytes that takes: not even ")
                    .map(|(l, _)| l)?
                    .rsplit_once(" of the ")?;
                of.parse::<u64>().ok()
            });
            return match least {
                Some(least) => Ok(Err(least)),
                None => Err(format!("the plan under a card budget of {budget:?} failed").into()),
            };
        }
        let plan = log.one(&record::PLAN)?;
        Ok(Ok((
            plan.u64("card_experts")?,
            plan.u64("host_experts")?,
            plan.u64("card_expert_bytes")?,
            text,
        )))
    };
    let planned = |budget: Option<&str>| -> Result<Planned, GateError> {
        ask(budget)?.map_err(|least| {
            format!("the plan under a card budget of {budget:?} asks {least} B with no expert on the card").into()
        })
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
    let (guess, got) = match ask(Some(&guess.to_string()))? {
        Ok((got, ..)) => (guess, got),
        Err(least) => {
            let over = least + want * (bytes / all);
            (over, planned(Some(&over.to_string()))?.0)
        }
    };
    let budget = guess + want * (bytes / all) - got * (bytes / all);
    let mut plan = planned(Some(&budget.to_string()))?;
    let budget = match walk_given_back(&plan.3) {
        Some((lend, held)) if want >= lend => {
            let over = budget + want.saturating_sub(held) * (bytes / all);
            plan = planned(Some(&over.to_string()))?;
            over
        }
        _ => budget,
    };
    let (got, host, ..) = plan;
    let budget = budget.to_string();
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

/// `requests_move_experts` (the gate's doc).
pub fn moves_experts(
    (c, w): (&serve_gate::Clauses, &Walks),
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
        (c.ctx, (1, 2), &[]),
        &[(bloomery_levers::PREFILL_GROUP, None)],
    )?;
    let d = dir.join("residency");
    let levers = [
        (bloomery_levers::RESIDENCY, None),
        (bloomery_levers::CARD_BUDGET, budget.as_deref()),
        (bloomery_levers::STEP_STATS, Some("1")),
    ];
    let (mut server, addr) = start(&seat, &d, file, (c.ctx, &[]), &levers)?;
    let err = d.join("server.err");
    let url = |p: &str| format!("http://{addr}{p}");
    let log = server_log(&err, c.kinds)?;
    let word = match log.first(&record::RESIDENCY_LEVER)? {
        Some(l) => l.word("residency")?.to_owned(),
        None => "none".to_owned(),
    };
    let resolved = word == bloomery_levers::RESIDENCY_SERVING && residency_lever_resolved(&log)?;

    let kept = |v: &Value| v["timings"]["cache_n"].as_u64();
    let mut turn = tokenized(&url, STEPPED_TEXT)?;
    let n = usize::try_from(serve_gate::CHECKPOINT_REPLY)?;
    let said = probed(&url, &d, "turn_first", (&turn, n, true))?;
    turn.extend(reply(&named(&said)?).ids);
    let held = turn.len() as u64 - 1;
    turn.extend(tokenized(&url, STEPPED_ASK)?);
    let second = probed(&url, &d, "turn_second", (&turn, DEEP_TOKENS, true))?;
    let (_, _, back) = deep_asks(w, &url, &d)?;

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
         {held}); the deep cut kept {:?} (want {}); a stream of {HUNG_ASKED} hung up at \
         {HUNG_AT} and the request after it, {wrote} tokens: {ran} tokens made; /health {health}; \
         {landed} flips landed",
        kept(&second),
        kept(&back),
        w.deep_kept(),
    );
    Ok(resolved
        && kept(&second) == Some(held)
        && kept(&back) == Some(w.deep_kept() as u64)
        && wrote > 0
        && ran < HUNG_ASKED as f64
        && health == 200
        && landed > 0)
}

/// `a_plan_without_bulk_keeps_no_room_for_it` (the gate's doc).
pub fn plans_without_bulk(
    (c, w): (&serve_gate::Clauses, &Walks),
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
        (c.ctx, (1, 2), &[]),
        &[(bloomery_levers::PREFILL_GROUP, None)],
    )?;
    let ctx = c.ctx.to_string();
    let without = format!(
        "bulk prompt: planned without its walk of {} units:",
        w.units
    );
    let planned = |name: &str, off: bool| -> Result<(u64, bool), GateError> {
        let word = |w| off.then_some(w);
        let levers = [
            (bloomery_levers::RESIDENCY, None),
            (bloomery_levers::CARD_BUDGET, budget.as_deref()),
            (bloomery_levers::BULK_PROMPT, word("off")),
            (bloomery_levers::PREFILL_GROUP, word("1")),
            (bloomery_levers::XSTREAM, word("off")),
        ];
        let (status, log, text) = seat.plan_under((dir, name), file, &["--ctx", &ctx], &levers)?;
        if !status.success() {
            return Err(format!("the plan {name} failed").into());
        }
        let experts = log.one(&record::PLAN)?.u64("card_experts")?;
        let says = |l: &str| l.starts_with(&without) && l.contains("card experts");
        Ok((experts, text.lines().filter(|l| says(l)).count() == 1))
    };
    let (unset, told) = planned("bulk-unset", false)?;
    let (bare, silent) = planned("bulk-none", true)?;
    println!(
        "half the experts on the card (budget {budget:?}): {unset} with every lever unset (told why: \
         {told}), {bare} with the bulk prompt, its walk and the ring off (told: {silent})"
    );
    Ok(unset == bare && told && !silent)
}

/// `long_prompts_stream_whole_layers` (the gate's doc).
pub fn long_prompts(
    (c, w): (&serve_gate::Clauses, &Walks),
    dir: &Path,
    file: &Path,
) -> Result<bool, GateError> {
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    // A prompt and a second turn, a long walk each.
    let ctx = (3 * w.least + 1024) as u64;
    let dir = dir.join("bulk");
    std::fs::create_dir_all(&dir)?;
    let walk = [(bloomery_levers::PREFILL_GROUP, w.lever)];
    let budget = split_budget(&seat, &dir, file, (ctx, w.share, &BULK_FORM), &walk)?;
    let levers = [
        (bloomery_levers::RESIDENCY, None),
        (bloomery_levers::BULK_PROMPT, None),
        (bloomery_levers::PREFILL_GROUP, None),
        (bloomery_levers::XSTREAM, None),
        (bloomery_levers::CARD_BUDGET, budget.as_deref()),
        (bloomery_levers::STEP_STATS, Some("1")),
        // Whole layers for every walk; [`split_prompts`] reads the shared ones.
        (bloomery_levers::BULK_SHARE, w.split.map(|_| "off")),
    ];
    let d = dir.join("served");
    let (mut server, addr) = start(&seat, &d, file, (ctx, &BULK_FORM), &levers)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let ask = |name: &str, ids: &[u32], cache| probed(&url, &d, name, (ids, BULK_TOKENS, cache));
    let long = w.long();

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
    let split = bulks
        .iter()
        .map(|b| b.u64("split_layers"))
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
        let read = Apart::over(got, &want, w.bulk_ids)?;
        let (agree, gap, _) = read.follows(w.bulk.unwrap_or(0.0));
        let within = read.within(w.bulk);
        println!(
            "long prompts, {name}: {} ids, {:?} of them kept; {agree} of {} judged ids agree, then a gap \
             of {gap:?}; logprobs apart by {:.4} ({}) {within}",
            ids.len(),
            got["timings"]["cache_n"].as_u64(),
            read.ids.len(),
            read.logprob,
            at_most(w.bulk),
        );
        alike &= within;
    }
    server.stop()?;
    let over = w.least as u64;
    println!(
        "long prompts at the least length {over} (card budget {budget:?}), {group} units a walk \
         (want {}): walks that streamed \
         whole layers {walked:?} (want {over}, {over}, 0, {over} and none after), their layers shared with \
         the host {split:?} (want none); the second turn \
         kept {:?} (want {held}); the client that left at its prompt: {ran} tokens made; {landed} \
         flips landed after the first loan",
        w.units,
        second["timings"]["cache_n"].as_u64(),
    );
    let streamed =
        walked.starts_with(&[over, over, 0, over]) && walked.iter().skip(4).all(|&ids| ids == 0);
    Ok(alike
        && streamed
        && split.iter().all(|&layers| layers == 0)
        && group == w.units as u64
        && second["timings"]["cache_n"].as_u64() == Some(held)
        && ran < HUNG_AT as f64
        && landed > 0)
}

/// The longer prompt of [`split_prompts`]: a walk of three units, the last its tail's 32 ids, past the least
/// whole walk.
const SPLIT_LONG: usize = 1_025;

/// `short_walks_share_with_the_host` (the gate's doc): the fewest ids of a shared walk and [`SPLIT_LONG`],
/// each asked of a server at its default split and of one with it off, over one budget.
pub fn split_prompts(
    (c, w): (&serve_gate::Clauses, &Walks),
    dir: &Path,
    file: &Path,
) -> Result<bool, GateError> {
    let least = w
        .split
        .ok_or("a family that shares no walk's layers with the host")?;
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    let ctx = (3 * w.least + 1024) as u64;
    let dir = dir.join("split");
    std::fs::create_dir_all(&dir)?;
    let walk = [(bloomery_levers::PREFILL_GROUP, w.lever)];
    let budget = split_budget(&seat, &dir, file, (ctx, w.share, &BULK_FORM), &walk)?;
    let mut asked: Vec<(&str, Vec<u32>)> = Vec::new();
    let (mut answers, mut walks) = (Vec::new(), Vec::new());
    for (server, word) in [("shared", None), ("whole", Some("off"))] {
        let levers = [
            (bloomery_levers::RESIDENCY, None),
            (bloomery_levers::BULK_PROMPT, None),
            (bloomery_levers::PREFILL_GROUP, None),
            (bloomery_levers::XSTREAM, None),
            (bloomery_levers::CARD_BUDGET, budget.as_deref()),
            (bloomery_levers::STEP_STATS, Some("1")),
            (bloomery_levers::BULK_SHARE, word),
        ];
        let d = dir.join(server);
        let (mut server, addr) = start(&seat, &d, file, (ctx, &BULK_FORM), &levers)?;
        let url = |p: &str| format!("http://{addr}{p}");
        if asked.is_empty() {
            // The last id of each is a step's.
            asked.push(("least", repeated_ids(&url, DEEP_TEXT, least + 1)?));
            asked.push(("long", repeated_ids(&url, STEPPED_TEXT, SPLIT_LONG + 1)?));
        }
        for (name, ids) in &asked {
            answers.push(probed(&url, &d, name, (ids, 1, false))?);
        }
        server.stop()?;
        for b in server_log(&d.join("server.err"), c.kinds)?.all(&record::STAT_BULK)? {
            walks.push((
                b.u64("ids")?,
                b.u64("split_layers")? > 0,
                b.u64("hosted")? > 0,
            ));
        }
    }
    let mut alike = true;
    let (shared, whole) = answers.split_at(asked.len());
    for ((name, ids), (got, want)) in asked.iter().zip(shared.iter().zip(whole)) {
        let read = Apart::of(got, want)?;
        let within = read.within(w.bulk);
        println!(
            "short walks, {name}: {} ids; the first id's logprobs apart by {:.4} ({}) {within}",
            ids.len(),
            read.logprob,
            at_most(w.bulk),
        );
        alike &= within;
    }
    // Shared, both prompts are walks; whole, the shorter is the units' own. Of the longer one's experts the
    // host may be left none.
    let (few, many) = (least as u64, SPLIT_LONG as u64);
    let held = matches!(walks[..], [(a, true, true), (b, true, _), (0, false, false), (d, false, false)]
        if a == few && b == many && d == many);
    println!(
        "short walks shared with the host (card budget {budget:?}): (ids, shared, some the host's) {walks:?} \
         (want {few} and {many} shared, the first's in part the host's, then 0 and {many} whole)"
    );
    Ok(alike && held)
}

/// One server's answers to prompts, each with its [`FloorAsk`]'s name and band, and its log.
type Told = (
    Vec<(Value, &'static str, Option<Band>)>,
    record::Log,
    String,
);

/// A floor clause's prompt: its ids, the tokens asked, whether the slot's prefix is kept, and how far the
/// answers of the clause's two servers may lie apart, which sum the experts with the host's kernels and the
/// card's in one and with the card's alone in the other. A gate pins each band beside what it doubles.
pub struct FloorAsk {
    pub name: &'static str,
    pub ids: Vec<u32>,
    pub n: usize,
    pub keep: bool,
    pub apart: Option<Band>,
}

pub type Asks = Vec<FloorAsk>;

/// `asks` of a server whose plan spreads its experts at [`FLOOR`] positions and leaves `share` of them to
/// the host at `ctx` positions, and of one that holds every expert and its whole cache on the card:
/// whether each answer is within its [`FloorAsk::apart`] of the other's, and the first server's log.
/// Behind the first prompt the first server's card has `free` pages left.
pub fn past_floor(
    (c, w): (&serve_gate::Clauses, &Walks),
    (dir, file): (&Path, &Path),
    (ctx, share, free): (usize, (u64, u64), usize),
    flags: &[&str],
    asks: impl Fn(&dyn Fn(&str) -> String) -> Result<Asks, GateError>,
) -> Result<(bool, record::Log, String), GateError> {
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    std::fs::create_dir_all(dir)?;
    let plan = [
        (bloomery_levers::KV_FLOOR, Some(FLOOR)),
        (bloomery_levers::PREFILL_GROUP, w.lever),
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
        // this process holds what the card has free beside the server and `free` pages.
        let mut held = None;
        let mut said = Vec::new();
        for a in &asks {
            let answer = probed(&url, &d, a.name, (&a.ids, a.n, a.keep && !whole))?;
            said.push((answer, a.name, a.apart));
            if !whole && held.is_none() {
                let gpu = Gpu::new()?;
                held = Some((squeeze_but(&gpu, free)?, gpu));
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
        let within = read.holds(*apart);
        let (agree, gap, _) = read.follows(apart.map_or(0.0, |b| b.best));
        println!(
            "past the floor, {name}: {} ids, {agree} of them as the whole cache's, then a gap of {gap:?}; \
             logprobs apart by {:.4} at token {} ({}), the median {:.5} ({}) {within}",
            read.ids.len(),
            read.logprob,
            read.at,
            at_most(apart.map(|b| b.most)),
            read.median,
            apart
                .and_then(|b| b.median)
                .map_or_else(|| "not judged".to_owned(), |b| format!("at most {b}")),
        );
        alike &= within;
    }
    Ok((alike, log, text))
}

/// The ids each prompt call of `log` streamed whole layers for.
pub fn walked(log: &record::Log) -> Result<Vec<u64>, GateError> {
    log.all(&record::STAT_BULK)?
        .iter()
        .map(|b| b.u64("ids").map_err(Into::into))
        .collect()
}

/// `a_long_prompt_outgrows_the_floor` (the gate's doc).
pub fn outgrows_floor(
    (c, w): (&serve_gate::Clauses, &Walks),
    dir: &Path,
    file: &Path,
) -> Result<bool, GateError> {
    let dir = dir.join("floor");
    let at = (FLOOR_CTX, w.share, 0);
    let (alike, log, text) = past_floor((c, w), (&dir, file), at, &[], |url| {
        let long = repeated_ids(url, DEEP_TEXT, FLOOR_IDS)?;
        let short = tokenized(url, STEPPED_TEXT)?;
        let ask = |name, ids: &Vec<u32>, apart: Option<f64>| FloorAsk {
            name,
            ids: ids.clone(),
            n: BULK_TOKENS,
            keep: false,
            apart: apart.map(Band::flat),
        };
        Ok(vec![
            ask("floor", &short, w.floor.short),
            ask("first", &long, w.floor.long),
            ask("short", &short, w.floor.short),
            ask("second", &long, w.floor.long),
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

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{Apart, BULK_TOKENS, Band, PROBS};

    /// A band of the shape a floor clause pins: far at one token, near over most of them.
    const BAND: Band = Band {
        most: 0.17,
        median: Some(4.7e-3),
        best: 1.0e-2,
    };

    /// An answer of [`BULK_TOKENS`] tokens as the server writes it, best first: `logprob(t, id)` of the ids
    /// under [`PROBS`] at token `t`.
    fn answer(logprob: impl Fn(usize, usize) -> f64) -> Value {
        let tokens: Vec<Value> = (0..BULK_TOKENS)
            .map(|t| {
                let mut best: Vec<(usize, f64)> =
                    (0..PROBS).map(|id| (id, logprob(t, id))).collect();
                best.sort_by(|a, b| b.1.total_cmp(&a.1));
                let best: Vec<Value> = best
                    .iter()
                    .map(|(id, l)| json!({ "id": id, "logprob": l }))
                    .collect();
                json!({ "top_logprobs": best })
            })
            .collect();
        json!({ "completion_probabilities": tokens })
    }

    /// The answer whose token `t` lies `off(t)` from the plain one's, against that one.
    fn moved(off: impl Fn(usize) -> f64) -> Apart {
        let plain = |id: usize| -0.5 - id as f64;
        let (a, b) = (
            answer(|t, id| plain(id) + off(t)),
            answer(|_, id| plain(id)),
        );
        Apart::of(&a, &b).expect("two answers in the server's form")
    }

    /// One token far off is a choice that flipped; half of the tokens a little off is a wrong program, which
    /// the largest difference alone lets through.
    ///
    /// FAIL-first: a `holds` that does not read the median passes the second answer, and a median that takes
    /// the lower one of an even count does too.
    #[test]
    fn one_token_far_off_holds_and_half_of_them_a_little_off_do_not() {
        let one = moved(|t| if t == 7 { 0.08 } else { 1.0e-3 });
        assert_eq!(one.at, 7, "the largest difference lies at the token moved");
        assert!(
            (one.logprob - 0.08).abs() < 1e-9 && (one.median - 1.0e-3).abs() < 1e-9,
            "the largest is the one token's and the median the others'"
        );
        assert!(one.holds(Some(BAND)), "one token far off is honest");

        let half = moved(|t| if t % 2 == 0 { 0.02 } else { 1.0e-3 });
        assert!(
            !half.holds(Some(BAND)),
            "half of the tokens move the median"
        );
        assert!(
            half.within(Some(BAND.most)),
            "the largest difference alone does not see them"
        );

        let far = moved(|t| if t == 7 { 0.2 } else { 0.0 });
        assert!(!far.holds(Some(BAND)), "past the largest honest difference");
    }

    /// A wide largest difference does not let the ids part further: where they do, the gap is judged by `best`.
    ///
    /// FAIL-first: a `holds` that gives [`Apart::follows`] the `most` passes the first answer.
    #[test]
    fn a_wide_largest_difference_leaves_the_ids_their_own_band() {
        // At token 5 the second id lies `gap` under the first in one answer, and over it in the other.
        let parted = |gap: f64| {
            let at = |first: f64, second: f64| {
                answer(move |t, id| match (t, id) {
                    (5, 0) => first,
                    (5, 1) => second,
                    _ => -0.5 - id as f64,
                })
            };
            let (a, b) = (at(-0.5 - gap, -0.5), at(-0.5, -0.5 - gap));
            Apart::of(&a, &b).expect("two answers in the server's form")
        };
        assert!(!parted(0.1).holds(Some(BAND)), "a gap past twice `best`");
        assert!(
            parted(0.1).within(Some(BAND.most)),
            "twice the wide band would let that gap through"
        );
        assert!(parted(0.01).holds(Some(BAND)), "a near tie may part");
    }

    /// Two answers that share no name have no median, and no band holds one.
    #[test]
    fn answers_that_share_no_name_do_not_hold() {
        let other = json!({ "completion_probabilities": [
            { "top_logprobs": [{ "id": 90, "logprob": -0.5 }, { "id": 91, "logprob": -0.6 }] },
        ] });
        let read = Apart::of(&answer(|_, id| -0.5 - id as f64), &other).expect("two answers");
        assert!(
            read.median.is_nan() && !read.holds(Some(BAND)),
            "no difference to read is no agreement"
        );
    }
}
