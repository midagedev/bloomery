//! `k_cache` (the `inkling2` and `qwen38` rows and the default session's rows): the server over a
//! family's session keeps a prompt cache, read through its HTTP surface as a client reads it (an
//! in-process `serve::Server` on a loopback port, `POST /completion` of ids, greedy). Every cache
//! number below is the server's own answer (`timings.cache_n`, `timings.prompt_n`, `GET /cache`),
//! never the clause's count of what it did. The clause is the one text of every row: what a family
//! owes it is a [`Seat`] (its session's type, vocabulary, cache identity, the lengths of the
//! sequences to walk, whether it holds a recurrent store, and the length of the long sequence that
//! passes its rings and windows); the requests, the numbers and the mutants are the one.
//!
//! The run, on one server (steps 1 to 7 once for each length the seat names: the qwen rows walk
//! three lengths a position apart, so that a gated delta layer's state is saved and restored from
//! each of its three lanes):
//! 1. request A, a prompt of the pin's ids repeated: a cold slot, so `cache_n` 0, and the picks are
//!    the plain session's;
//! 2. the file of A's sequence is saved (`POST /cache/save`, slot 0);
//! 3. request B, ids that share no prefix with A: the slot's sequence is saved to the host cache
//!    (an entry of A's positions in `GET /cache`);
//! 4. request C, A's prompt and picks and a tail: the entry restores into the slot, so `cache_n` is
//!    the entry's positions, `prompt_n` the tail, and C's picks are the plain session's from A's end;
//! 5. `POST /cache/clear` empties the host cache and the slots, and C again prompts every id
//!    (`cache_n` 0) to the same picks;
//! 6. everything is cleared again (what a restart leaves: an empty slot and an empty cache, the
//!    file still on disk), the file is loaded (`POST /cache/load`), and C restores from it
//!    (`cache_n` the file's positions) to the same picks. The server is not made twice in one
//!    process: a second session does not fit beside the first on the gate's Mac.
//! 7. a slot file round trip below the window: slot 0's sequence is saved (`POST
//!    /slots/0?action=save`), the server cleared, the file restored (`action=restore`) and saved
//!    again: the second file's bytes equal the first's, and its positions are the first's.
//!
//! Then the same on a sequence past the family's rings and windows ([`Seat::deep`]: Inkling 2's
//! `ring_rows + 100` ids, so its window of keys wraps the ring in two runs; Qwen4's one past the
//! checkpoint spacing, so its two rings, its pool phase and its checkpoints are all passed; the
//! default session's 52 ids past its checkpoint spacing), on the one server:
//! 8. request P of those ids (cold), then its slot file `deep1`; request X of other ids, which
//!    takes the slot and leaves its own checkpoints in the session; `deep1` restored (a restore
//!    resets the session first, so X's checkpoints go) and saved again as `deep2`, whose bytes
//!    equal `deep1`'s;
//! 9. request R, P's ids and one that is not P's pick: it shares P's ids with the restored slot.
//!    Where the session holds a recurrent store no checkpoint is left to cut back to, so it
//!    prompts every id (`cache_n` 0); where it holds none, the slot is cut to P's ids and R prompts
//!    the one (`cache_n` P's ids). Either way to the plain session's picks;
//! 10. `deep1` restored again and request Q, P's ids and picks and a tail: it keeps the whole
//!    restored sequence (`cache_n` its positions, `prompt_n` the tail) to the plain session's
//!    picks.
//!
//! `k_cache_lookup` and `k_cache_mtp` are the same text over a server that drafts (`--cache-ram`
//! beside `--draft lookup`, on any row the verify pass serves, or beside `--draft mtp`, on the rows
//! `--mtp` names a sidecar for): the seat's `engine` is the one over the draft's window, every pick
//! is the plain session's, and a request that restores a sequence (the host cache's entry, the
//! cache file, the slot file) is drafted as the same request with every id prompted is
//! (`timings.draft_n` above 0, and its proposed and kept counts the cold run's). A drafting
//! server's target rows are not the plain session's (the rows a verify pass writes are another
//! kernel's), so its state is not held to the plain session's bytes here: the file round trips
//! hold a save, a restore and a save to the same bytes, the draft's side within them, and
//! `v_restore_serve` holds the restored state to the live drafted run's.
//!
//! Step 7's request C after the clear is the one the server feeds another way than the plain
//! session was (one prompt call of every id, where the plain session ran A's picks as steps), so its
//! picks cross two float paths. A seat whose weights are random (`Seat::tie_factor`: the Qwen4 row's
//! synthetic file) has each case fed to fresh sessions both ways before the server is made
//! (`Probe`), every step reading its logits row, and asks three things of the numbers: the server's
//! two largest log-probabilities at each pick of C after the clear are the cold feed's (the clear
//! leaves nothing behind); a pick the two feeds do not make alike fails by name, with the two
//! largest logits and their gap under each feed and the distance of the feeds' rows; and the
//! smallest gap of C's picks is above that distance by the seat's factor, so a seed or a chip
//! whose picks sit inside the paths' noise fails as a tie, not as the engine.
//!
//! Mutants (one-off host edits, recorded in the round that proves the clause, like the host
//! mutants of `mutants.rs`): a seat whose `resume` returns Ok without restoring leaves `cache_n`
//! at the entry's positions (the server trusts a seat's Ok) and moves C's picks off the plain
//! session's, which the clause reads; a session whose `restore` returns Ok(n) with its rows
//! untouched is refused by the engine (bytes left over, or a position that is not the state's), so
//! the server prompts every id and `cache_n` reads 0. A `restore_stores` that does not reset the
//! session leaves X's checkpoint at P's length, which R cuts back to (`cache_n` P's length, not
//! 0, and picks off the plain session's); a window of `window - 2` keys, a wrap run dropped, or a
//! restore that reads another row than a save took reads in step 8's byte comparison and in Q's
//! picks; a delta state read from another lane than the one a save took reads in C's picks. The
//! byte forms' own checks (every header field, `peek` on every cut, the rows of every position)
//! are Mac unit tests (`arch/inkling2/state.rs`, `arch/qwen3moe/session/state.rs`,
//! `arch/qwen4exp/state.rs`).

use std::io::{Read, Write};
use std::marker::PhantomData;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bloomery_device::conformance::{Clause, Verdict};
use bloomery_metal::agent::cacheid;
use bloomery_metal::arch::qwen3moe::session::{Session, StepMode};
use bloomery_metal::device::MetalDevice;
use bloomery_metal::kernels::HiddenRow;
use bloomery_metal::library::Library;
use model_hf::ModelFile;
use runtime::prompt::PrefillMode;
use runtime::width::{Chosen, Mode as WidthMode, Wall};
use runtime::{Lookup, Out, Speculative, Target, Want};
use serde_json::{Value, json};
use serve::cachefile::Identity;
use serve::flag::ApiKeys;
use serve::listener::Listener;
use serve::sampling::sampler_factory;
use serve::vocab::Vocab;
use serve::{Engine, EngineProps, Server, ServerConfig, SlotConfig, TargetEngine};

/// The picks of each request.
const GEN: usize = 16;

/// The host cache's budget: two entries of the clause's sequence, each about 100 MB on the
/// fixture, with room to spare.
const BUDGET: u64 = 512 << 20;

/// The name inside the file the clause saves A's sequence to (the file's own name is the case's).
const NAME: &str = "a-seq";

/// How long a request may take before the clause calls the server hung.
const WAIT: Duration = Duration::from_secs(900);

/// The plain session's greedy run as the server runs a request from the cache's end: the prompt
/// call of every id but the last, then a step each, `n` picks. The step that reads the first pick
/// reads the last id (the server's `prefill_next`), so the picks are the same as one call of all
/// the ids.
fn plain<T: Target>(s: &mut T, ids: &[u32], n: usize) -> Result<Vec<u32>, String> {
    let (&last, run) = ids.split_last().ok_or("a request of no ids")?;
    if !run.is_empty() {
        Target::prompt(s, run, Want::Argmax).map_err(|e| e.to_string())?;
    }
    let mut got = vec![
        Target::step(s, last, Want::Argmax)
            .map_err(|e| e.to_string())?
            .argmax(),
    ];
    while got.len() < n {
        let at = *got.last().expect("the first pick is in hand");
        got.push(
            Target::step(s, at, Want::Argmax)
                .map_err(|e| e.to_string())?
                .argmax(),
        );
    }
    Ok(got)
}

/// A row's two largest logits with their ids (the lower id first on a tie, as the server ranks
/// them).
type Top = [(u32, f32); 2];

fn top_two(row: &[f32]) -> Top {
    let mut best = [(0u32, f32::NEG_INFINITY); 2];
    for (i, &v) in row.iter().enumerate() {
        let id = u32::try_from(i).expect("a vocabulary fits u32");
        if v > best[0].1 {
            best[1] = best[0];
            best[0] = (id, v);
        } else if v > best[1].1 {
            best[1] = (id, v);
        }
    }
    best
}

/// The gap between a row's two largest logits.
fn gap(t: &Top) -> f32 {
    t[0].1 - t[1].1
}

/// What a run read: the two largest logits after every step, and the rows whole.
#[derive(Default)]
struct Rows {
    tops: Vec<Top>,
    rows: Vec<Vec<f32>>,
}

impl Rows {
    /// The step of `id` on `s`, its logits row read; the id it picks.
    fn step<T: Target>(&mut self, s: &mut T, id: u32) -> Result<u32, String> {
        let out = Target::step(s, id, Want::Logits).map_err(|e| e.to_string())?;
        let Out::Logits { argmax, row } = out else {
            return Err("a step that asked for its logits row answered the argmax".to_owned());
        };
        let top = top_two(row);
        if argmax != top[0].0 {
            return Err(format!(
                "a step's argmax {argmax} is not its row's largest logit {}",
                top[0].0
            ));
        }
        self.tops.push(top);
        self.rows.push(row.to_vec());
        Ok(argmax)
    }
}

/// What two feeds of one case read, on fresh sessions, for a row whose weights are random
/// ([`Seat::tie_factor`]): a pick of two logits closer than the two feeds' float paths can
/// differ is decided by the path, not by the engine, and this says so by the numbers.
///
/// The plain feed is what the clause's plain session was fed (the case's `first` and `more`); the
/// cold feed is what the server is fed for request C after a clear: one prompt call of every id
/// but the last, then a step each. The two differ in how the ids of A's picks were computed
/// (steps, then one prompt call), so their rows differ by the distance of a step kernel from a
/// prompt kernel.
struct Probe {
    plain: Rows,
    cold: Rows,
    /// The plain feed's words.
    words: String,
    /// [`Seat::tie_factor`].
    factor: f32,
}

impl Probe {
    /// Both feeds of `c` on `s`, reset before each; every step reads its logits row.
    fn of<T: Target>(s: &mut T, c: &Case, factor: f32) -> Result<Probe, String> {
        s.reset().map_err(|e| e.to_string())?;
        let mut plain = Rows::default();
        let mut picks = Vec::new();
        // A's run, then C's from A's end (`c.extended[c.at..]`): the calls `case_of` made.
        for ids in [&c.prompt[..], &c.extended[c.at..]] {
            let (&last, run) = ids.split_last().ok_or("a request of no ids")?;
            Target::prompt(s, run, Want::Argmax).map_err(|e| e.to_string())?;
            let mut at = last;
            for _ in 0..GEN {
                at = plain.step(s, at)?;
                picks.push(at);
            }
        }
        if picks[..GEN] != c.first[..] || picks[GEN..] != c.more[..] {
            return Err(format!(
                "case of {} ids: the plain feed read as logits picks {picks:?}, as argmax {:?} \
                 then {:?}",
                c.prompt.len(),
                c.first,
                c.more
            ));
        }
        s.reset().map_err(|e| e.to_string())?;
        let (&last, run) = c.extended.split_last().expect("C has ids");
        Target::prompt(s, run, Want::Argmax).map_err(|e| e.to_string())?;
        let mut cold = Rows::default();
        let mut at = last;
        for _ in 0..GEN {
            at = cold.step(s, at)?;
        }
        Ok(Probe {
            plain,
            cold,
            words: format!(
                "prompt {}, {GEN} steps, prompt {}, {GEN} steps",
                c.prompt.len() - 1,
                c.tail_n - 1
            ),
            factor,
        })
    }

    /// The cold feed's picks.
    fn cold_picks(&self) -> Vec<u32> {
        self.cold.tops.iter().map(|t| t[0].0).collect()
    }

    /// The first pick of C's `GEN` at which the cold feed picks another id than the plain feed.
    fn first_flip(&self, c: &Case) -> Option<usize> {
        self.cold_picks()
            .iter()
            .zip(&c.more)
            .position(|(a, b)| a != b)
    }

    /// How many of C's picks the feeds can be compared at: up to the first flip (past it the feeds
    /// are fed other ids).
    fn compared(&self, c: &Case) -> usize {
        self.first_flip(c).map_or(GEN, |k| k + 1)
    }

    /// The largest difference between two logits of one row of the two feeds, over the picks
    /// compared.
    fn row_distance(&self, c: &Case) -> f32 {
        (0..self.compared(c))
            .flat_map(|k| {
                self.plain.rows[GEN + k]
                    .iter()
                    .zip(&self.cold.rows[k])
                    .map(|(p, q)| (p - q).abs())
            })
            .fold(0.0, f32::max)
    }

    /// What pick `k` stands on: the gap between the plain feed's two largest logits, and how far
    /// the two feeds' rows are apart at the ids that contend for it (each feed's two largest), the
    /// largest of those four differences. A pick flips only where the gap is inside twice that.
    fn stand(&self, k: usize) -> (f32, f32) {
        let (p, q) = (&self.plain.tops[GEN + k], &self.cold.tops[k]);
        let moved = [p[0].0, p[1].0, q[0].0, q[1].0]
            .into_iter()
            .map(|id| {
                (self.plain.rows[GEN + k][id as usize] - self.cold.rows[k][id as usize]).abs()
            })
            .fold(0.0, f32::max);
        (gap(p), moved)
    }

    /// The compared pick whose gap is the fewest times its contenders' distance: its place, gap and
    /// distance (a distance of 0, feeds that agree to the bit there, counts as infinitely far).
    fn tightest(&self, c: &Case) -> (usize, f32, f32) {
        let times = |g: f32, m: f32| if m > 0.0 { g / m } else { f32::INFINITY };
        (0..self.compared(c))
            .map(|k| {
                let (g, m) = self.stand(k);
                (k, g, m)
            })
            .min_by(|a, b| times(a.1, a.2).total_cmp(&times(b.1, b.2)))
            .expect("C has picks")
    }

    /// The compared pick whose gap between the plain feed's two largest logits is the smallest:
    /// its place and gap.
    fn smallest_gap(&self, c: &Case) -> (usize, f32) {
        (0..self.compared(c))
            .map(|k| (k, gap(&self.plain.tops[GEN + k])))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("C has picks")
    }

    /// A flip said by the numbers: where it is, the two largest logits and their gap under each
    /// feed, and how far apart the feeds' rows are up to there.
    fn flip_words(&self, c: &Case, k: usize) -> String {
        let (p, q) = (&self.plain.tops[GEN + k], &self.cold.tops[k]);
        let noise = self.row_distance(c);
        format!(
            "pick {k} of C's {GEN}: the plain feed ({}) has the two largest logits {} ({:?}) and \
             {} ({:?}), gap {:e}; the cold feed (prompt {}, then a step each) has {} ({:?}) and {} \
             ({:?}), gap {:e}; the feeds' rows differ by up to {noise:e} up to there",
            self.words,
            p[0].0,
            p[0].1,
            p[1].0,
            p[1].1,
            gap(p),
            c.extended.len() - 1,
            q[0].0,
            q[0].1,
            q[1].0,
            q[1].1,
            gap(q),
        )
    }
}

/// The rounding of the server's log-probabilities against the logits they are made of: each is the
/// f32 rounding of `(logit - max)` less the log-sum, so two of them differ from the difference of
/// their logits by at most this many f32 epsilons of their sizes.
const LOGPROB_ROUNDING: f64 = 4.0;

impl Probe {
    /// The server's request C after the clear (`d`, with the two largest log-probabilities of each
    /// pick) is the cold feed's: the same picks, the same two ids at each, and the same gap between
    /// their logits (to the rounding of a log-probability). A clear that left something behind
    /// would move the rows, and the gap is the number a row's float path shows in; `d` that is
    /// not the cold feed's is a defect of the server's session, not a tie.
    fn server_is_cold(&self, d: &Answer, what: &str) -> Result<(), String> {
        if d.ids != self.cold_picks() {
            return Err(format!(
                "{what}: the server picked {:?} where a fresh session fed the same ids in the same \
                 call (prompt {}, then a step each) picks {:?}: the clear or what came before it \
                 left the session in a state a fresh one does not have",
                d.ids,
                d.ids.len(),
                self.cold_picks()
            ));
        }
        if d.tops.len() != self.cold.tops.len() {
            return Err(format!(
                "{what}: the server answered the log-probabilities of {} picks, {} were asked",
                d.tops.len(),
                self.cold.tops.len()
            ));
        }
        for (k, (got, want)) in d.tops.iter().zip(&self.cold.tops).enumerate() {
            let ids_match = got[0].0 == want[0].0 && got[1].0 == want[1].0;
            let (g, w) = (got[0].1 - got[1].1, f64::from(gap(want)));
            let slack = LOGPROB_ROUNDING
                * f64::from(f32::EPSILON)
                * (got[0].1.abs() + got[1].1.abs() + g.abs());
            if !ids_match || (g - w).abs() > slack {
                return Err(format!(
                    "{what}: pick {k}: the server's two largest are {:?} (gap {g:e}), a fresh \
                     session's fed the same ids in the same call {:?} (gap {w:e}); they differ by \
                     more than the log-probabilities' rounding {slack:e}: the clear or what came \
                     before it left the session in a state a fresh one does not have",
                    [got[0].0, got[1].0],
                    [want[0].0, want[1].0],
                ));
            }
        }
        Ok(())
    }

    /// Every compared pick of C stands above the distance of the feeds' rows at its contenders by
    /// the seat's factor: a pick that does not is one the float path may decide, so the row's seed
    /// (or the chip) is one where the clause reads a tie, not the engine. The distance is measured
    /// on this run's chip, the factor asked of it: 2 is the bound under which no pick can flip (a
    /// gap moves by the sum of two differences), and the factor leaves room above it.
    fn margin_above_noise(&self, c: &Case, what: &str) -> Result<(), String> {
        let (k, g, m) = self.tightest(c);
        if g > self.factor * m {
            return Ok(());
        }
        Err(format!(
            "{what}: pick {k} of C's {GEN} has a gap of {g:e} between its two largest logits, the \
             feeds' rows are {m:e} apart at the ids that contend for it ({:.2}x): not the {}x the \
             clause asks, so a pick this close is decided by the float path, not by the engine; \
             pick a seed whose picks stand further apart (`tools/ref/synth-qwen4.py`)",
            g / m,
            self.factor
        ))
    }
}

/// The server's answer to `method path`: its status and its JSON body (null for none).
fn http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Result<(u16, Value), String> {
    let text = body.map_or_else(String::new, Value::to_string);
    let mut s = TcpStream::connect(addr).map_err(|e| format!("{method} {path}: connect: {e}"))?;
    s.set_read_timeout(Some(WAIT))
        .map_err(|e| format!("{method} {path}: {e}"))?;
    let request = format!(
        "{method} {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{text}",
        text.len()
    );
    s.write_all(request.as_bytes())
        .map_err(|e| format!("{method} {path}: write: {e}"))?;
    let mut raw = String::new();
    s.read_to_string(&mut raw)
        .map_err(|e| format!("{method} {path}: read: {e}"))?;
    let (head, rest) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("{method} {path}: no head in {raw:?}"))?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or_else(|| format!("{method} {path}: no status in {head:?}"))?;
    let json = if rest.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(rest).map_err(|e| format!("{method} {path}: {e}: {rest:?}"))?
    };
    Ok((status, json))
}

/// What the server answered one request.
struct Answer {
    ids: Vec<u32>,
    cache_n: u64,
    prompt_n: u64,
    /// The ids the draft proposed and the target kept over the request (`timings.draft_n`,
    /// `draft_n_accepted`; the server leaves them out when the draft proposed none).
    draft_n: u64,
    draft_kept: u64,
    /// The two largest log-probabilities of each pick's row, with their ids, when the request
    /// asked for them (`n_probs`); empty otherwise.
    tops: Vec<[(u32, f64); 2]>,
}

/// `POST /completion` of `prompt`, greedy, `GEN` picks, cache on.
fn complete(addr: SocketAddr, prompt: &[u32], what: &str) -> Result<Answer, String> {
    complete_top(addr, prompt, what, false)
}

/// [`complete`], with the two largest log-probabilities of each pick's row asked for when `probs`.
fn complete_top(
    addr: SocketAddr,
    prompt: &[u32],
    what: &str,
    probs: bool,
) -> Result<Answer, String> {
    let mut body = json!({
        "prompt": prompt, "n_predict": GEN, "temperature": 0, "return_tokens": true,
        "cache_prompt": true,
    });
    if probs {
        body["n_probs"] = json!(2);
    }
    let (status, v) = http(addr, "POST", "/completion", Some(&body))?;
    if status != 200 {
        return Err(format!("{what}: /completion answered {status}: {v}"));
    }
    let ids = v["tokens"]
        .as_array()
        .ok_or_else(|| format!("{what}: no tokens in {v}"))?
        .iter()
        .map(|t| {
            t.as_u64()
                .and_then(|t| u32::try_from(t).ok())
                .ok_or_else(|| format!("{what}: token {t} is no id"))
        })
        .collect::<Result<Vec<u32>, String>>()?;
    let timing = |k: &str| {
        v["timings"][k]
            .as_u64()
            .ok_or_else(|| format!("{what}: no timings.{k} in {v}"))
    };
    let draft = |k: &str| v["timings"][k].as_u64().unwrap_or(0);
    let tops = if probs {
        v["completion_probabilities"]
            .as_array()
            .ok_or_else(|| format!("{what}: no completion_probabilities in {v}"))?
            .iter()
            .map(|e| {
                let alt = |i: usize| -> Result<(u32, f64), String> {
                    let a = &e["top_logprobs"][i];
                    let id = a["id"].as_u64().and_then(|t| u32::try_from(t).ok());
                    id.zip(a["logprob"].as_f64())
                        .ok_or_else(|| format!("{what}: no top_logprobs[{i}] in {e}"))
                };
                Ok([alt(0)?, alt(1)?])
            })
            .collect::<Result<Vec<_>, String>>()?
    } else {
        Vec::new()
    };
    let answer = Answer {
        ids,
        cache_n: timing("cache_n")?,
        prompt_n: timing("prompt_n")?,
        draft_n: draft("draft_n"),
        draft_kept: draft("draft_n_accepted"),
        tops,
    };
    println!(
        "k_cache {what}: prompt {} ids, cache_n {}, prompt_n {}, draft {}/{} (kept/proposed), picks {:?}",
        prompt.len(),
        answer.cache_n,
        answer.prompt_n,
        answer.draft_kept,
        answer.draft_n,
        answer.ids
    );
    Ok(answer)
}

/// The `kind` entries of `GET /cache` with their `tokens`; an entry with none is a named failure,
/// not an empty one.
fn listed(addr: SocketAddr, kind: &str, what: &str) -> Result<Vec<u64>, String> {
    let (status, v) = http(addr, "GET", "/cache", None)?;
    if status != 200 {
        return Err(format!("{what}: GET /cache answered {status}: {v}"));
    }
    v["entries"]
        .as_array()
        .ok_or_else(|| format!("{what}: no entries in {v}"))?
        .iter()
        .filter(|e| e["kind"] == kind)
        .map(|e| {
            e["tokens"]
                .as_u64()
                .ok_or_else(|| format!("{what}: a {kind} entry of GET /cache has no tokens: {e}"))
        })
        .collect()
}

/// `POST /cache/clear` of everything the server holds, the pinned states too: a state a file was
/// loaded into is pinned, and `{"all": true}` alone leaves it.
fn clear_all(addr: SocketAddr, what: &str) -> Result<(), String> {
    let (status, cleared) = http(
        addr,
        "POST",
        "/cache/clear",
        Some(&json!({"all": true, "pinned": true})),
    )?;
    if status != 200 {
        return Err(format!(
            "{what}: POST /cache/clear answered {status}: {cleared}"
        ));
    }
    Ok(())
}

/// `POST /slots/0?action=<action>` of the file `filename` under the cache folder: the answer's
/// JSON, the field `n` (`n_saved` or `n_restored`) checked against `positions`.
fn slot_file(
    addr: SocketAddr,
    action: &str,
    filename: &str,
    n: &str,
    positions: u64,
    what: &str,
) -> Result<(), String> {
    let (status, v) = http(
        addr,
        "POST",
        &format!("/slots/0?action={action}"),
        Some(&json!({ "filename": filename })),
    )?;
    if status != 200 {
        return Err(format!("{what}: slot {action} answered {status}: {v}"));
    }
    let got = v[n]
        .as_u64()
        .ok_or_else(|| format!("{what}: no {n} in {v}"))?;
    is(got, positions, what, n)
}

/// The slot's sequence saved to `first`, the server cleared, `first` restored and saved to
/// `second`: both files, whole, hold the same bytes (the restore wrote every row the save read,
/// where the save read it), and each says `positions`. The clear empties the slot and resets the
/// session, so the restore is into a session that holds none of it.
fn slot_round_trip(
    addr: SocketAddr,
    dir: &Path,
    names: (&str, &str),
    positions: u64,
    what: &str,
) -> Result<(), String> {
    slot_file(
        addr,
        "save",
        names.0,
        "n_saved",
        positions,
        &format!("{what}: the first save"),
    )?;
    clear_all(addr, what)?;
    slot_file(
        addr,
        "restore",
        names.0,
        "n_restored",
        positions,
        &format!("{what}: the restore"),
    )?;
    slot_file(
        addr,
        "save",
        names.1,
        "n_saved",
        positions,
        &format!("{what}: the second save"),
    )?;
    files_equal(dir, names, positions, what)
}

/// The files `names` under `dir` hold the same bytes, whole.
fn files_equal(dir: &Path, names: (&str, &str), positions: u64, what: &str) -> Result<(), String> {
    let read = |name: &str| {
        std::fs::read(dir.join(name))
            .map_err(|e| format!("{what}: {}: {e}", dir.join(name).display()))
    };
    let (a, b) = (read(names.0)?, read(names.1)?);
    if a != b {
        let at = a.iter().zip(&b).position(|(x, y)| x != y);
        return Err(format!(
            "{what}: save, restore, save: the second file ({} bytes) is not the first ({} bytes); \
             the first byte that differs is {at:?}",
            b.len(),
            a.len()
        ));
    }
    println!(
        "k_cache {what}: save, restore, save: {} bytes, {positions} positions, equal",
        a.len()
    );
    Ok(())
}

/// A request that restored a state on a drafting server is drafted: the draft proposed ids over it
/// (it joins the restored sequence where the saved one stood, so it is on from the request's first
/// call). Nothing is asked of a plain engine.
///
/// PIN(2026-12-08): before this day a restore left the MTP draft off until the next reset and the
/// lookup an empty context, so a hit on a drafting server proposed nothing (the engine refused
/// `--cache-ram` beside a draft; a slot or cache file restored with the draft off); the draft's
/// side now rides in the state's bytes ([`serve::DraftWindow::side_len`]). Derivation: C's prompt
/// repeats A's ids and continues A's picks, so the lookup finds n-grams at once, and the MTP draft
/// proposes from the first window; FAIL-first: a restore that drops the side leaves `draft_n` 0.
fn proposes(a: &Answer, drafts: bool, what: &str) -> Result<(), String> {
    if drafts && a.draft_n == 0 {
        return Err(format!(
            "{what}: the draft proposed no id over a request that restored {} positions; a \
             restored sequence drafts on",
            a.cache_n
        ));
    }
    Ok(())
}

/// A request that restored a sequence drafts what the same request does with every id prompted
/// (`cold`, after a clear): the draft proposed the ids and the target kept the ones the cold run's
/// draft did. The lookup's proposals are a function of the ids alone; the MTP draft's of its own
/// store, which the state's side carries bit for bit (`v_restore_serve` holds that to the live
/// run), and which a prompt call's rows write with the walks the verify pass's rows are written
/// with on these rows.
fn drafts_as_cold(
    restored: &Answer,
    cold: &Answer,
    drafts: bool,
    what: &str,
) -> Result<(), String> {
    if drafts && (restored.draft_n, restored.draft_kept) != (cold.draft_n, cold.draft_kept) {
        return Err(format!(
            "{what}: the draft kept {} of {} proposed over the request that restored a sequence; \
             over the same request with every id prompted it kept {} of {}",
            restored.draft_kept, restored.draft_n, cold.draft_kept, cold.draft_n
        ));
    }
    Ok(())
}

/// The positions a slot holds after a request, as the server says: `expected` exactly on a plain
/// engine; on a drafting one up to one more, since a pass that keeps the last id the request asks
/// for and the bonus id behind it feeds the position the response cuts at `n_predict`.
fn held_within(
    got: u64,
    expected: u64,
    drafts: bool,
    what: &str,
    name: &str,
) -> Result<u64, String> {
    if got == expected || (drafts && got == expected + 1) {
        return Ok(got);
    }
    let also = if drafts {
        format!(" or {}", expected + 1)
    } else {
        String::new()
    };
    Err(format!(
        "{what}: {name} is {got}; it must be {expected}{also}"
    ))
}

/// How long a family's long sequence is, and why: the clause's deep arm runs a sequence of `len`
/// ids, which must pass every ring and window the family's state keeps.
pub struct Deep {
    pub len: usize,
    /// What `len` passes, in the words of a refusal and of the verdict.
    pub passes: String,
}

/// What `k_cache` asks of a family besides [`Target`]: the facts the clause cannot know, and
/// everything a family differs in is read from here, never copied into the clause.
pub trait Seat {
    /// The family's session, the engine's target.
    type S: Target + Send + 'static;

    /// The family's name, in the engine's words.
    const NAME: &'static str;

    /// The rows the session's head writes: the vocabulary's count.
    fn vocab_cut(s: &Self::S) -> usize;

    /// What a cache file of the server over `s` belongs to (`bloomery_metal::agent::cacheid`): the
    /// one function the server and this gate both call, so the file the gate saves is the file the
    /// server loads.
    fn identity(path: &Path, ctx: usize, head_rows: usize, s: &Self::S)
    -> Result<Identity, String>;

    /// The deep arm's sequence for a session `s` of a cache of `ctx` rows, or why the cache holds
    /// none that passes the family's rings and windows.
    fn deep(s: &Self::S, ctx: usize) -> Result<Deep, String>;

    /// The ids of request A, one case each. A family whose state is held in lanes lists lengths a
    /// position apart so that a delta state is saved and restored from each lane it can stand in.
    #[must_use]
    fn lengths() -> Vec<usize> {
        vec![SHORT]
    }

    /// Whether the session holds a recurrent store: where it does, a request that diverges inside
    /// a restored sequence has no checkpoint to cut back to and prompts every id.
    fn recurrent() -> bool {
        true
    }

    /// The tokenizer the server over `path` reads ids with.
    fn vocab(path: &Path) -> Result<Arc<Vocab>, String> {
        let file = ModelFile::open(path).map_err(|e| e.to_string())?;
        let tok = file.tokenizer().map_err(|e| e.to_string())?;
        Ok(Arc::new(Vocab::new(tok)?))
    }

    /// How many times the distance of two float paths (the largest difference of the logits of one
    /// row fed in the clause's two ways, a step kernel's and a prompt kernel's) the smallest gap
    /// between the two largest logits of C's picks must be: asked of a row whose weights are
    /// random, where a gap can fall inside the noise of a path ([`Probe`]), and the clause feeds
    /// each case to fresh sessions both ways first. `None`: the row's picks are not read for it.
    #[must_use]
    fn tie_factor() -> Option<f32> {
        None
    }

    /// Whether the server's engine drafts: a request that restores a state is then held to
    /// proposing again, and its target rows to the walks a verify pass writes.
    const DRAFTS: bool = false;

    /// The server's engine over a session `s`, its head's rows, the vocabulary and the props, with
    /// the prompt cache's budget `ram`: the plain engine, or (a seat with [`Seat::DRAFTS`]) the
    /// engine over the draft's window ([`TargetEngine::drafted`]).
    fn engine(
        s: Self::S,
        head_rows: usize,
        vocab: Arc<Vocab>,
        props: EngineProps,
        ram: u64,
    ) -> Result<Box<dyn Engine>, String> {
        let what = format!("the e2e {} cache", Self::NAME);
        Ok(Box::new(
            TargetEngine::new(s, head_rows, vocab, what, props)?.with_cache_ram(ram)?,
        ))
    }
}

/// A server over a fresh session on a loopback port, with the cache budget and `dir` for files.
fn start<K: Seat>(
    open: &dyn Fn() -> Result<K::S, String>,
    path: &Path,
    ctx: usize,
    dir: &Path,
) -> Result<SocketAddr, String> {
    let s = open()?;
    let head_rows = K::vocab_cut(&s);
    let vocab = K::vocab(path)?;
    let identity = K::identity(path, ctx, head_rows, &s)?;
    let props = EngineProps {
        cache_identity: Some(identity),
        ..EngineProps::default()
    };
    let engine = K::engine(s, head_rows, vocab, props, BUDGET)?;
    let config = ServerConfig {
        model_alias: "e2e".to_owned(),
        model_path: path.display().to_string(),
        chat_template: "{%- for m in messages %}{{- m.content }}{%- endfor %}".to_owned(),
        chat_preparation: None,
        sampler: Some(sampler_factory()),
        fatal_linger: serve::FATAL_LINGER,
        slot_save_path: Some(dir.to_path_buf()),
        api_keys: ApiKeys::default(),
    };
    let listener = Listener::early(("127.0.0.1", 0)).map_err(|e| e.to_string())?;
    Server::bind_listener(listener, engine, config, SlotConfig::default())
        .map_err(|e| e.to_string())?
        .spawn()
        .map_err(|e| e.to_string())
}

/// `got` are the plain run's picks.
fn same(got: &[u32], plain: &[u32], what: &str) -> Result<(), String> {
    if got == plain {
        return Ok(());
    }
    Err(format!(
        "{what}: the server picked {got:?}; the plain session picks {plain:?}"
    ))
}

/// `got` is the number the server answered.
fn is(got: u64, want: u64, what: &str, field: &str) -> Result<(), String> {
    if got == want {
        return Ok(());
    }
    Err(format!("{what}: {field} is {got}; it must be {want}"))
}

/// The ids of request A's first case: the first of the pin's ids repeated. A family that walks
/// more cases names their lengths ([`Seat::lengths`]).
pub const SHORT: usize = 600;

/// One walk of steps 1 to 7: request A's prompt and the plain session's picks, the extension C
/// continues it with, and the ids that share nothing with A.
struct Case {
    prompt: Vec<u32>,
    first: Vec<u32>,
    extended: Vec<u32>,
    more: Vec<u32>,
    other: Vec<u32>,
    /// The positions A's slot holds: its prompt and every pick but the last.
    at: usize,
    tail_n: u64,
    /// The plain session's byte form after C's run (`extended` and its picks but the last): the
    /// state the server's slot holds after C, restored and continued, must end in the same bytes.
    state: Vec<u8>,
}

/// The case of a prompt of `len` ids made of `ids` cycled, `tail` the ids C adds, run on `s`.
fn case_of<T: Target>(s: &mut T, ids: &[u32], tail: &[u32], len: usize) -> Result<Case, String> {
    let prompt: Vec<u32> = ids.iter().copied().cycle().take(len).collect();
    s.reset().map_err(|e| e.to_string())?;
    let first = plain(s, &prompt, GEN)?;
    let mut extended = prompt.clone();
    extended.extend(&first);
    extended.extend(tail);
    let at = prompt.len() + GEN - 1;
    let more = plain(s, &extended[at..], GEN)?;
    let other = prompt.iter().map(|&t| t + 1).collect();
    let tail_n = (extended.len() - at) as u64;
    let mut state = Vec::new();
    let wrote = s
        .seq_bytes()
        .ok_or("the session keeps no byte form of its sequence")?
        .save(&mut state)
        .map_err(|e| e.to_string())?;
    if wrote != state.len() as u64 {
        return Err(format!(
            "the plain session's save reports {wrote} bytes and wrote {}",
            state.len()
        ));
    }
    Ok(Case {
        prompt,
        first,
        extended,
        more,
        other,
        at,
        tail_n,
        state,
    })
}

/// Steps 1 to 7 of the module's doc on `addr`, for the case `c` (number `n`: the files of each
/// case have a name of their own).
fn walk(
    addr: SocketAddr,
    dir: &Path,
    n: usize,
    c: &Case,
    drafts: bool,
    probe: Option<&Probe>,
) -> Result<(), String> {
    let what = |step: &str| format!("case {n} (a prompt of {} ids): {step}", c.prompt.len());
    clear_all(addr, &what("before the case"))?;
    let (file, below) = (
        format!("warm{n}"),
        (format!("below{n}a.bin"), format!("below{n}b.bin")),
    );

    let a = complete(addr, &c.prompt, &what("request A (cold)"))?;
    is(a.cache_n, 0, &what("request A (cold)"), "cache_n")?;
    same(&a.ids, &c.first, &what("request A (cold)"))?;
    let held = listed(addr, "slot", &what("after A"))?;
    // The positions A's sequence holds: the plain session's (`c.at`), or on a drafting server one
    // more where its last pass fed the id past the request's last.
    let at = held_within(
        held.first()
            .copied()
            .ok_or_else(|| what("after A: GET /cache lists no slot"))?,
        c.at as u64,
        drafts,
        &what("after A"),
        "slot 0 tokens",
    )?;
    let tail_n = c.extended.len() as u64 - at;

    let (status, saved) = http(
        addr,
        "POST",
        "/cache/save",
        Some(&json!({"file": file, "slot": 0, "name": NAME})),
    )?;
    if status != 200 {
        return Err(format!("POST /cache/save answered {status}: {saved}"));
    }

    let b = complete(addr, &c.other, &what("request B (shares nothing with A)"))?;
    is(b.cache_n, 0, &what("request B"), "cache_n")?;
    let entries = listed(addr, "prompt", &what("after B"))?;
    if entries != [at] {
        return Err(format!(
            "{}: GET /cache lists prompt entries of {entries:?} tokens; A's sequence, {at} tokens, \
             must be the one entry",
            what("after B")
        ));
    }

    let r = complete(addr, &c.extended, &what("request C (hit)"))?;
    is(r.cache_n, at, &what("request C (hit)"), "cache_n")?;
    is(r.prompt_n, tail_n, &what("request C (hit)"), "prompt_n")?;
    same(&r.ids, &c.more, &what("request C (hit)"))?;
    proposes(&r, drafts, &what("request C (hit)"))?;
    // The picks are the argmax of a state; the state itself is held to the plain session's bits:
    // the slot's file ends in the engine's state, the byte form the plain session saves at the
    // same position after the same ids. (A drafting server's target rows are not the plain
    // session's: the rows a verify pass writes are another kernel's, so its state is held by
    // `v_restore_serve` to the live drafted run's instead, and here by the file round trips.)
    let chit = format!("chit{n}.bin");
    let held = held_within(
        listed(addr, "slot", &what("after C"))?
            .first()
            .copied()
            .ok_or_else(|| what("after C: GET /cache lists no slot"))?,
        (c.extended.len() + GEN - 1) as u64,
        drafts,
        &what("after C"),
        "slot 0 tokens",
    )?;
    slot_file(addr, "save", &chit, "n_saved", held, &what("C's slot file"))?;
    let bytes = std::fs::read(dir.join(&chit)).map_err(|e| {
        format!(
            "{}: {}: {e}",
            what("C's slot file"),
            dir.join(&chit).display()
        )
    })?;
    if !drafts && !bytes.ends_with(&c.state) {
        let from = bytes.len().saturating_sub(c.state.len());
        let at_byte = bytes[from..].iter().zip(&c.state).position(|(x, y)| x != y);
        return Err(format!(
            "{}: the state the slot holds after request C (restored, then continued) is not the \
             plain session's: {} bytes against {}, the first byte that differs {at_byte:?}",
            what("request C (hit)"),
            bytes.len() - from,
            c.state.len()
        ));
    }

    clear_all(addr, &what("after C"))?;
    let left = listed(addr, "prompt", &what("after the clear"))?;
    if !left.is_empty() {
        return Err(format!(
            "{}: GET /cache still lists prompt entries of {left:?} tokens",
            what("after the clear")
        ));
    }
    let slots = listed(addr, "slot", &what("after the clear"))?;
    if slots.iter().any(|&t| t != 0) {
        return Err(format!(
            "{}: a slot still holds {slots:?} tokens",
            what("after the clear")
        ));
    }
    // Request C after the clear is the one request the server feeds another way than the plain
    // session was: every id in one prompt call, where the plain session's rows of A's picks came
    // from steps. A row with random weights ([`Seat::tie_factor`]) has the same ids fed to fresh
    // sessions in both ways (`Probe`) and the two largest log-probabilities of each pick asked
    // for: the server's equal the cold feed's (the clear leaves nothing behind), and a pick of the
    // plain session's that the cold feed does not make is a tie of the two feeds' paths, said by
    // the numbers.
    let d = complete_top(
        addr,
        &c.extended,
        &what("request C (after the clear)"),
        probe.is_some(),
    )?;
    is(
        d.cache_n,
        0,
        &what("request C (after the clear)"),
        "cache_n",
    )?;
    is(
        d.prompt_n,
        c.extended.len() as u64,
        &what("request C (after the clear)"),
        "prompt_n",
    )?;
    if let Some(p) = probe {
        p.server_is_cold(&d, &what("request C (after the clear)"))?;
        if let Some(k) = p.first_flip(c) {
            return Err(format!(
                "{}: the cold feed picks {:?}, the plain session's picks are {:?}: a tie of the two \
                 feeds' float paths, not a defect of the server (it picks the cold feed's); {}",
                what("request C (after the clear)"),
                p.cold_picks(),
                c.more,
                p.flip_words(c, k)
            ));
        }
    }
    same(&d.ids, &c.more, &what("request C (after the clear)"))?;
    if let Some(p) = probe {
        p.margin_above_noise(c, &what("request C (after the clear)"))?;
    }
    drafts_as_cold(&r, &d, drafts, &what("request C (hit)"))?;

    // What a restart leaves: an empty slot, an empty cache, and the file. A second session does
    // not fit beside the first on the Inkling 2 row's Mac (the fixture's load asks 9.3 GB of a
    // Mac with 6.5 GB free beside it), so the server is not made again: everything it holds is
    // cleared, and the file is loaded into it.
    clear_all(addr, &what("before the load"))?;
    let none = listed(addr, "prompt", &what("before the load"))?;
    if !none.is_empty()
        || listed(addr, "slot", &what("before the load"))?
            .iter()
            .any(|&t| t != 0)
    {
        return Err(format!(
            "{}: the cache lists prompt entries of {none:?} tokens, or a slot holds rows",
            what("before the load")
        ));
    }
    let (status, loaded) = http(addr, "POST", "/cache/load", Some(&json!({"file": file})))?;
    if status != 200 {
        return Err(format!("POST /cache/load answered {status}: {loaded}"));
    }
    let entries = listed(addr, "prompt", &what("after the load"))?;
    if entries != [at] {
        return Err(format!(
            "{}: GET /cache lists prompt entries of {entries:?} tokens; the saved sequence, {at} \
             tokens, must be the one entry",
            what("after the load")
        ));
    }
    let e = complete(addr, &c.extended, &what("request C (file loaded)"))?;
    is(e.cache_n, at, &what("request C (file loaded)"), "cache_n")?;
    is(
        e.prompt_n,
        tail_n,
        &what("request C (file loaded)"),
        "prompt_n",
    )?;
    same(&e.ids, &c.more, &what("request C (file loaded)"))?;
    proposes(&e, drafts, &what("request C (file loaded)"))?;
    drafts_as_cold(&e, &d, drafts, &what("request C (file loaded)"))?;

    // A slot file below the window: saved, the server cleared, restored, saved again.
    let held = held_within(
        listed(addr, "slot", &what("after the load"))?
            .first()
            .copied()
            .ok_or_else(|| what("after the load: GET /cache lists no slot"))?,
        (c.extended.len() + GEN - 1) as u64,
        drafts,
        &what("after request C (file loaded)"),
        "slot 0 tokens",
    )?;
    slot_round_trip(addr, dir, (&below.0, &below.1), held, &what("a slot file"))
}

/// `k_cache`: see the module's doc. `open` makes a fresh session each call; `ids` are the pin's,
/// from which each case's prompt, C's tail and the long sequence's ids are made.
pub fn k_cache<K: Seat>(
    open: &dyn Fn() -> Result<K::S, String>,
    path: &Path,
    ctx: usize,
    ids: &[u32],
) -> Clause {
    let tail = ids.get(..20).ok_or("the pin holds fewer than 20 ids")?;
    let mut s = open()?;
    let deep_seq = K::deep(&s, ctx)?;
    let (long, passes) = (deep_seq.len, deep_seq.passes);
    let lengths = K::lengths();
    let need = lengths.iter().copied().fold(long, usize::max);
    if need + 2 * GEN + tail.len() >= ctx {
        return Err(format!(
            "a cache of {ctx} rows holds no sequence of {need} ids and its picks (the long \
             sequence of {long} passes {passes}): the clause cannot pass what the family's state \
             keeps"
        ));
    }
    let head_rows = K::vocab_cut(&s);
    let cases = lengths
        .iter()
        .map(|&len| case_of(&mut s, ids, tail, len))
        .collect::<Result<Vec<_>, _>>()?;
    // A row with random weights has each case fed to a fresh session both ways, before the
    // server's session is made (`Probe`).
    let probes = match K::tie_factor() {
        Some(factor) => Some(
            cases
                .iter()
                .map(|c| Probe::of(&mut s, c, factor))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        None => None,
    };
    // The long sequence P, past the window and the ring, its extension Q, and R, which is P and
    // one id that is not P's first pick.
    s.reset().map_err(|e| e.to_string())?;
    let deep: Vec<u32> = ids.iter().copied().cycle().take(long).collect();
    let deep_first = plain(&mut s, &deep, GEN)?;
    let at2 = deep.len() + GEN - 1;
    let mut q_ids = deep.clone();
    q_ids.extend(&deep_first);
    q_ids.extend(tail);
    let deep_more = plain(&mut s, &q_ids[at2..], GEN)?;
    let pick = deep_first[0] as usize;
    let off = if pick + 1 < head_rows {
        pick + 1
    } else {
        pick - 1
    };
    let mut r_ids = deep.clone();
    r_ids.push(u32::try_from(off).map_err(|e| e.to_string())?);
    s.reset().map_err(|e| e.to_string())?;
    let r_picks = plain(&mut s, &r_ids, GEN)?;
    drop(s);
    let deep_other: Vec<u32> = deep.iter().map(|&t| t + 1).collect();
    // R shares P's ids with the restored slot: with a recurrent store there is no checkpoint to
    // cut the slot back to, so every id is prompted; without one the slot is cut to P's ids.
    let (r_cache, r_prompt) = if K::recurrent() {
        (0, r_ids.len() as u64)
    } else {
        (deep.len() as u64, 1)
    };

    let dir: PathBuf =
        std::env::temp_dir().join(format!("bloomery-e2e-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let run = || -> Result<Verdict, String> {
        let addr = start::<K>(open, path, ctx, &dir)?;
        for (n, c) in cases.iter().enumerate() {
            walk(addr, &dir, n, c, K::DRAFTS, probes.as_ref().map(|p| &p[n]))?;
        }

        // The long sequence, past the window and the ring.
        clear_all(addr, "before the long sequence")?;
        let p = complete(addr, &deep, "request P (past the ring, cold)")?;
        is(p.cache_n, 0, "request P", "cache_n")?;
        same(&p.ids, &deep_first, "request P")?;
        let held = listed(addr, "slot", "after P")?;
        // P's positions as the server says (a drafting one may hold one more, see `held_within`).
        let at2p = held_within(
            held.first()
                .copied()
                .ok_or("after P: GET /cache lists no slot")?,
            at2 as u64,
            K::DRAFTS,
            "after P",
            "slot 0 tokens",
        )?;
        let slot = |action: &str, file: &str, n: &str, what: &str| {
            slot_file(addr, action, file, n, at2p, what)
        };
        slot("save", "deep1.bin", "n_saved", "P's slot file")?;
        // X takes the slot and leaves its own checkpoint (at its end) in the session.
        let x = complete(addr, &deep_other, "request X (shares nothing with P)")?;
        is(x.cache_n, 0, "request X", "cache_n")?;
        let entries = listed(addr, "prompt", "after X")?;
        if entries != [at2p] {
            return Err(format!(
                "after X: GET /cache lists prompt entries of {entries:?} tokens; P's sequence, \
                 {at2p} tokens, must be the one entry"
            ));
        }
        slot(
            "restore",
            "deep1.bin",
            "n_restored",
            "P's file over X's slot",
        )?;
        slot("save", "deep2.bin", "n_saved", "the restored P saved again")?;
        files_equal(
            &dir,
            ("deep1.bin", "deep2.bin"),
            at2p,
            "a sequence past the window and the ring",
        )?;
        // R diverges from the restored P at P's length, where X's checkpoint would be: a restore
        // leaves none.
        let r = complete(addr, &r_ids, "request R (diverges inside the restored P)")?;
        is(r.cache_n, r_cache, "request R", "cache_n")?;
        is(r.prompt_n, r_prompt, "request R", "prompt_n")?;
        same(&r.ids, &r_picks, "request R")?;
        slot("restore", "deep1.bin", "n_restored", "P's file again")?;
        let q = complete(addr, &q_ids, "request Q (continues the restored P)")?;
        is(q.cache_n, at2p, "request Q", "cache_n")?;
        is(
            q.prompt_n,
            q_ids.len() as u64 - at2p,
            "request Q",
            "prompt_n",
        )?;
        same(&q.ids, &deep_more, "request Q")?;
        proposes(&q, K::DRAFTS, "request Q")?;

        let walked: Vec<String> = cases
            .iter()
            .map(|c| {
                format!(
                    "a prompt of {} ids parks {} positions (B shares nothing), C ({} ids) restores \
                     them (cache_n {}, prompt_n {}) and picks the plain session's, a clear makes C \
                     prompt all of them, the saved file loaded into the emptied server restores \
                     them again, and a slot file saves, restores and saves to the same bytes",
                    c.prompt.len(),
                    c.at,
                    c.extended.len(),
                    c.at,
                    c.tail_n
                )
            })
            .collect();
        let more = if K::DRAFTS {
            " (a drafting server holds up to one position more: its last pass feeds the id past the \
             request's last)"
        } else {
            ""
        };
        let paths = probes.as_ref().map_or_else(String::new, |ps| {
            let each: Vec<String> = cases
                .iter()
                .zip(ps)
                .map(|(c, p)| {
                    let (k, g, m) = p.tightest(c);
                    let (small_k, small) = p.smallest_gap(c);
                    format!(
                        "a prompt of {} ids: C's smallest gap is {small:e} (pick {small_k}), its \
                         tightest pick is {k}, a gap of {g:e} over {m:e} between the feeds' rows at \
                         its contenders ({:.1}x; the feeds' rows are at most {:e} apart anywhere)",
                        c.prompt.len(),
                        g / m,
                        p.row_distance(c)
                    )
                })
                .collect();
            format!(
                "; the server's rows after the clear are a fresh session's (the same ids in the \
                 same call, the same two largest at every pick), and the picks stand above the \
                 two feeds' paths by the seat's {}x ({})",
                ps.first().map_or(0.0, |p| p.factor),
                each.join("; ")
            )
        });
        Ok(Verdict::Noted(format!(
            "{GEN} picks a request{more}; {}; a sequence of {at2} positions (past {passes}) does the \
             slot file too, R inside it takes cache_n {r_cache} (prompt_n {r_prompt}) and Q after \
             it restores {at2} positions (prompt_n {}), all to the plain session's picks{paths}",
            walked.join("; "),
            q_ids.len() - at2,
        )))
    };
    let verdict = run();
    let _ = std::fs::remove_dir_all(&dir);
    verdict
}

/// The cache the qwen rows' sessions open `k_cache` over: rows for a long sequence past the
/// checkpoints' spacing, its picks, and the longest of the short cases, with room to spare.
const CTX_ROW: usize = 2304;

/// The lengths of request A on a qwen row: three, a position apart, so that the position a state
/// is saved at stands in each of a gated delta layer's three lanes (`at % LANES` is 0, 1 and 2).
const LENGTHS: [usize; 3] = [SHORT, SHORT + 1, SHORT + 2];

/// The draft beside the prompt cache on the default session's server: none (`--cache-ram` alone),
/// the lookup (`--draft lookup`) or the MTP draft (`--draft mtp`, over a sidecar).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Draft {
    None,
    Lookup,
    Mtp,
}

/// A type that names the [`Draft`] a [`Qwen3Moe`] seat sits beside.
trait Beside {
    const DRAFT: Draft;
}

/// No draft.
struct NoDraft;
/// The lookup draft.
struct LookupDraft;
/// The MTP draft.
struct MtpDraft;

impl Beside for NoDraft {
    const DRAFT: Draft = Draft::None;
}
impl Beside for LookupDraft {
    const DRAFT: Draft = Draft::Lookup;
}
impl Beside for MtpDraft {
    const DRAFT: Draft = Draft::Mtp;
}

/// What `k_cache` asks of the default session (`arch::qwen3moe::session`) on the current row: the
/// file at `path` opened at [`CTX_ROW`] rows a call, and the long sequence 52 ids past the session's
/// checkpoint spacing (so that a state left by a request in front of the restore stands at a
/// checkpoint a diverging request would be cut back to). `B` is the draft beside the cache: the
/// seat of `k_cache_lookup` and `k_cache_mtp` is this one over a drafting engine.
struct Qwen3Moe<B = NoDraft>(PhantomData<B>);

impl<B: Beside> Seat for Qwen3Moe<B> {
    type S = Session;
    const NAME: &'static str = "qwen3moe-session";
    const DRAFTS: bool = !matches!(B::DRAFT, Draft::None);

    fn vocab_cut(s: &Session) -> usize {
        s.vocab()
    }

    fn identity(
        path: &Path,
        ctx: usize,
        head_rows: usize,
        s: &Session,
    ) -> Result<Identity, String> {
        let file = ModelFile::open(path).map_err(|e| e.to_string())?;
        let arch = file.header().architecture().unwrap_or("unnamed");
        cacheid::identity_of_model(path, file.header(), arch, ctx, head_rows, s)
    }

    fn deep(s: &Session, ctx: usize) -> Result<Deep, String> {
        let every = s.checkpoint_every().map_or(2048, |e| e as usize);
        if every + 52 >= ctx {
            return Err(format!(
                "a cache of {ctx} rows holds no sequence 52 ids past the checkpoint spacing of \
                 {every}: the clause cannot pass what the session's checkpoints keep"
            ));
        }
        Ok(Deep {
            len: every + 52,
            passes: format!("the checkpoint spacing of {every}"),
        })
    }

    fn lengths() -> Vec<usize> {
        LENGTHS.to_vec()
    }

    fn recurrent() -> bool {
        super::row::current().recurrent
    }

    fn engine(
        s: Session,
        head_rows: usize,
        vocab: Arc<Vocab>,
        props: EngineProps,
        ram: u64,
    ) -> Result<Box<dyn Engine>, String> {
        let what = "the e2e drafted cache".to_owned();
        match B::DRAFT {
            Draft::None => Ok(Box::new(
                TargetEngine::new(
                    s,
                    head_rows,
                    vocab,
                    format!("the e2e {} cache", Self::NAME),
                    props,
                )?
                .with_cache_ram(ram)?,
            )),
            Draft::Lookup => {
                let window: Speculative<_, 2> = Speculative::new(
                    <Lookup as Chosen<Session>>::choosing_by(
                        Lookup::new(),
                        WidthMode::Fixed,
                        Lookup::RULE,
                        Wall::new(),
                    )
                    .map_err(|e| e.to_string())?,
                );
                Ok(Box::new(
                    TargetEngine::drafted(s, window, head_rows, vocab, what, props)?
                        .with_cache_ram(ram)?,
                ))
            }
            Draft::Mtp => {
                let window: Speculative<_, 2> = Speculative::new(
                    s.mtp_draft()
                        .map_err(|e| e.to_string())?
                        .choosing(WidthMode::Fixed)
                        .map_err(|e| e.to_string())?,
                );
                Ok(Box::new(
                    TargetEngine::drafted(s, window, head_rows, vocab, what, props)?
                        .with_cache_ram(ram)?,
                ))
            }
        }
    }
}

/// `k_cache` over the default session of the current row: the ids of the row's prompt and a
/// session of [`CTX_ROW`] rows a call.
pub fn k_cache_row(device: &MetalDevice, library: &Library, path: &Path) -> Clause {
    let ids = super::sets::prompt_ids(64)?;
    let open = || Session::open(device, library, path, CTX_ROW).map_err(|e| e.to_string());
    k_cache::<Qwen3Moe>(&open, path, CTX_ROW, &ids)
}

/// `k_cache` over a server that drafts (`--cache-ram` beside `--draft lookup|mtp`, and the slot and
/// cache files beside it): the clause's every request picks the plain session's ids, a save, a
/// restore and a save write the same bytes (the draft's side within them), and a request that
/// restores a sequence (from the host cache, a cache file or a slot file) is drafted: the draft
/// proposed ids over it, as many and as well as the same request with every id prompted. The lookup
/// runs on any row the verify pass serves, the MTP draft on the rows `--mtp` names a sidecar for.
fn k_cache_drafted<B: Beside>(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let name = super::row::current().name;
    if B::DRAFT == Draft::Mtp {
        if !super::mtp::ROWS.contains(&name) {
            return Ok(Verdict::Skip(format!(
                "row {name}: the sidecar is made for the rows {:?}",
                super::mtp::ROWS
            )));
        }
        if sidecar.is_none() {
            return Ok(Verdict::Skip(
                "no sidecar named (--mtp SIDECAR): the MTP draft is not opened".to_owned(),
            ));
        }
    }
    let ids = super::sets::prompt_ids(64)?;
    {
        let probe = Session::open(device, library, path, CTX_ROW).map_err(|e| e.to_string())?;
        if let Err(e) = probe.verify_serves() {
            return Ok(Verdict::Skip(format!(
                "the verify pass does not serve this file: {e}"
            )));
        }
    }
    let open = || {
        let mut s = Session::open(device, library, path, CTX_ROW).map_err(|e| e.to_string())?;
        if let (Draft::Mtp, Some(sidecar)) = (B::DRAFT, sidecar) {
            s.open_mtp(sidecar).map_err(|e| e.to_string())?;
            s.set_mtp_reading(HiddenRow::Post)
                .map_err(|e| e.to_string())?;
        }
        s.set_prefill(PrefillMode::Batch);
        s.set_argmax_mode(StepMode::HostFed)
            .map_err(|e| e.to_string())?;
        Ok(s)
    };
    k_cache::<Qwen3Moe<B>>(&open, path, CTX_ROW, &ids)
}

/// `k_cache_lookup`: [`k_cache_drafted`] beside the lookup draft.
pub fn k_cache_lookup(device: &MetalDevice, library: &Library, path: &Path) -> Clause {
    k_cache_drafted::<LookupDraft>(device, library, path, None)
}

/// `k_cache_mtp`: [`k_cache_drafted`] beside the MTP draft of the sidecar `--mtp` names.
pub fn k_cache_mtp(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    k_cache_drafted::<MtpDraft>(device, library, path, sidecar)
}
