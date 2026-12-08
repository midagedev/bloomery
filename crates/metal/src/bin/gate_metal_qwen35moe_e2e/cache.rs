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
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bloomery_device::conformance::{Clause, Verdict};
use bloomery_metal::agent::cacheid;
use bloomery_metal::arch::qwen3moe::session::Session;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::library::Library;
use model_hf::ModelFile;
use runtime::{Target, Want};
use serde_json::{Value, json};
use serve::cachefile::Identity;
use serve::flag::ApiKeys;
use serve::listener::Listener;
use serve::sampling::sampler_factory;
use serve::vocab::Vocab;
use serve::{EngineProps, Server, ServerConfig, SlotConfig, TargetEngine};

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
/// call of every id but the last, then a step each, `n` picks.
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
}

/// `POST /completion` of `prompt`, greedy, `GEN` picks, cache on.
fn complete(addr: SocketAddr, prompt: &[u32], what: &str) -> Result<Answer, String> {
    let body = json!({
        "prompt": prompt, "n_predict": GEN, "temperature": 0, "return_tokens": true,
        "cache_prompt": true,
    });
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
    let answer = Answer {
        ids,
        cache_n: timing("cache_n")?,
        prompt_n: timing("prompt_n")?,
    };
    println!(
        "k_cache {what}: prompt {} ids, cache_n {}, prompt_n {}, picks {:?}",
        prompt.len(),
        answer.cache_n,
        answer.prompt_n,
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
    let engine = TargetEngine::new(
        s,
        head_rows,
        vocab,
        format!("the e2e {} cache", K::NAME),
        EngineProps {
            cache_identity: Some(identity),
            ..EngineProps::default()
        },
    )?
    .with_cache_ram(BUDGET)?;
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
    Server::bind_listener(listener, Box::new(engine), config, SlotConfig::default())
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
fn walk(addr: SocketAddr, dir: &Path, n: usize, c: &Case) -> Result<(), String> {
    let at = c.at as u64;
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
    is(
        held.first()
            .copied()
            .ok_or_else(|| what("after A: GET /cache lists no slot"))?,
        at,
        &what("after A"),
        "slot 0 tokens",
    )?;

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
    is(r.prompt_n, c.tail_n, &what("request C (hit)"), "prompt_n")?;
    same(&r.ids, &c.more, &what("request C (hit)"))?;
    // The picks are the argmax of a state; the state itself is held to the plain session's bits:
    // the slot's file ends in the engine's state, the byte form the plain session saves at the
    // same position after the same ids.
    let chit = format!("chit{n}.bin");
    let held = (c.extended.len() + GEN - 1) as u64;
    slot_file(addr, "save", &chit, "n_saved", held, &what("C's slot file"))?;
    let bytes = std::fs::read(dir.join(&chit)).map_err(|e| {
        format!(
            "{}: {}: {e}",
            what("C's slot file"),
            dir.join(&chit).display()
        )
    })?;
    if !bytes.ends_with(&c.state) {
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
    let d = complete(addr, &c.extended, &what("request C (after the clear)"))?;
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
    same(&d.ids, &c.more, &what("request C (after the clear)"))?;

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
        c.tail_n,
        &what("request C (file loaded)"),
        "prompt_n",
    )?;
    same(&e.ids, &c.more, &what("request C (file loaded)"))?;

    // A slot file below the window: saved, the server cleared, restored, saved again.
    slot_round_trip(
        addr,
        dir,
        (&below.0, &below.1),
        (c.extended.len() + GEN - 1) as u64,
        &what("a slot file"),
    )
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
            walk(addr, &dir, n, c)?;
        }

        // The long sequence, past the window and the ring.
        clear_all(addr, "before the long sequence")?;
        let p = complete(addr, &deep, "request P (past the ring, cold)")?;
        is(p.cache_n, 0, "request P", "cache_n")?;
        same(&p.ids, &deep_first, "request P")?;
        let held = listed(addr, "slot", "after P")?;
        is(
            held.first()
                .copied()
                .ok_or("after P: GET /cache lists no slot")?,
            at2 as u64,
            "after P",
            "slot 0 tokens",
        )?;
        let slot = |action: &str, file: &str, n: &str, what: &str| {
            slot_file(addr, action, file, n, at2 as u64, what)
        };
        slot("save", "deep1.bin", "n_saved", "P's slot file")?;
        // X takes the slot and leaves its own checkpoint (at its end) in the session.
        let x = complete(addr, &deep_other, "request X (shares nothing with P)")?;
        is(x.cache_n, 0, "request X", "cache_n")?;
        let entries = listed(addr, "prompt", "after X")?;
        if entries != [at2 as u64] {
            return Err(format!(
                "after X: GET /cache lists prompt entries of {entries:?} tokens; P's sequence, \
                 {at2} tokens, must be the one entry"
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
            at2 as u64,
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
        is(q.cache_n, at2 as u64, "request Q", "cache_n")?;
        is(
            q.prompt_n,
            (q_ids.len() - at2) as u64,
            "request Q",
            "prompt_n",
        )?;
        same(&q.ids, &deep_more, "request Q")?;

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
        Ok(Verdict::Noted(format!(
            "{GEN} picks a request; {}; a sequence of {at2} positions (past {passes}) does the slot \
             file too, R inside it takes cache_n {r_cache} (prompt_n {r_prompt}) and Q after it \
             restores {at2} positions (prompt_n {}), all to the plain session's picks",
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

/// What `k_cache` asks of the default session (`arch::qwen3moe::session`) on the current row: the
/// file at `path` opened at [`CTX_ROW`] rows a call, and the long sequence 52 ids past the session's
/// checkpoint spacing (so that a state left by a request in front of the restore stands at a
/// checkpoint a diverging request would be cut back to).
struct Qwen3Moe;

impl Seat for Qwen3Moe {
    type S = Session;
    const NAME: &'static str = "qwen3moe-session";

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
}

/// `k_cache` over the default session of the current row: the ids of the row's prompt and a
/// session of [`CTX_ROW`] rows a call.
pub fn k_cache_row(device: &MetalDevice, library: &Library, path: &Path) -> Clause {
    let ids = super::sets::prompt_ids(64)?;
    let open = || Session::open(device, library, path, CTX_ROW).map_err(|e| e.to_string());
    k_cache::<Qwen3Moe>(&open, path, CTX_ROW, &ids)
}
