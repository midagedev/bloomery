//! `k_cache` (the `inkling2` row): the server over the Inkling 2 session keeps a prompt cache, read
//! through its HTTP surface as a client reads it (an in-process `serve::Server` on a loopback port,
//! `POST /completion` of ids, greedy). Every cache number below is the server's own answer
//! (`timings.cache_n`, `timings.prompt_n`, `GET /cache`), never the clause's count of what it did.
//!
//! The run, on one server:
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
//!
//! Mutants (one-off host edits, recorded in the round that proves the clause, like the host
//! mutants of `mutants.rs`): a seat whose `resume` returns Ok without restoring leaves `cache_n`
//! at the entry's positions (the server trusts a seat's Ok) and moves C's picks off the plain
//! session's, which the clause reads; a session whose `restore` returns Ok(n) with its rows
//! untouched is refused by the engine (bytes left over, or a position that is not the state's), so
//! the server prompts every id and `cache_n` reads 0.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bloomery_device::conformance::{Clause, Verdict};
use bloomery_metal::agent::cacheid;
use bloomery_metal::arch::inkling2::Session as InkSession;
use model_hf::ModelFile;
use runtime::{Target, Want};
use serde_json::{Value, json};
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

/// The file the clause saves A's sequence to, and the name inside it.
const FILE: &str = "warm";
const NAME: &str = "a-seq";

/// How long a request may take before the clause calls the server hung.
const WAIT: Duration = Duration::from_secs(900);

/// The plain session's greedy run as the server runs a request from the cache's end: the prompt
/// call of every id but the last, then a step each, `n` picks.
fn plain(s: &mut InkSession, ids: &[u32], n: usize) -> Result<Vec<u32>, String> {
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

/// The `kind` entries of `GET /cache` with their `tokens`.
fn listed(addr: SocketAddr, kind: &str, what: &str) -> Result<Vec<u64>, String> {
    let (status, v) = http(addr, "GET", "/cache", None)?;
    if status != 200 {
        return Err(format!("{what}: GET /cache answered {status}: {v}"));
    }
    Ok(v["entries"]
        .as_array()
        .ok_or_else(|| format!("{what}: no entries in {v}"))?
        .iter()
        .filter(|e| e["kind"] == kind)
        .map(|e| e["tokens"].as_u64().unwrap_or(0))
        .collect())
}

/// A server over a fresh session on a loopback port, with the cache budget and `dir` for files.
fn start(
    open: &dyn Fn() -> Result<InkSession, String>,
    path: &Path,
    ctx: usize,
    dir: &Path,
) -> Result<SocketAddr, String> {
    let s = open()?;
    let head_rows = s.vocab_cut();
    let file = ModelFile::open(path).map_err(|e| e.to_string())?;
    let vocab = Arc::new(Vocab::new(file.tokenizer().map_err(|e| e.to_string())?)?);
    drop(file);
    let identity = cacheid::identity_of(path, ctx, head_rows, &s)?;
    let engine = TargetEngine::new(
        s,
        head_rows,
        vocab,
        "the e2e inkling2 cache".into(),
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

/// `k_cache`: see the module's doc. `open` makes a fresh session each call; `prompt` is A's prompt
/// and `tail` what C adds to A's prompt and picks.
pub fn k_cache(
    open: &dyn Fn() -> Result<InkSession, String>,
    path: &Path,
    ctx: usize,
    prompt: &[u32],
    tail: &[u32],
) -> Clause {
    let mut s = open()?;
    s.reset().map_err(|e| e.to_string())?;
    let first = plain(&mut s, prompt, GEN)?;
    let mut extended = prompt.to_vec();
    extended.extend(&first);
    extended.extend(tail);
    let at = prompt.len() + GEN - 1;
    let more = plain(&mut s, &extended[at..], GEN)?;
    drop(s);
    let other: Vec<u32> = prompt.iter().map(|&t| t + 1).collect();
    let tail_n = (extended.len() - at) as u64;

    let dir: PathBuf =
        std::env::temp_dir().join(format!("bloomery-e2e-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let run = || -> Result<Verdict, String> {
        let addr = start(open, path, ctx, &dir)?;

        let a = complete(addr, prompt, "request A (cold)")?;
        is(a.cache_n, 0, "request A (cold)", "cache_n")?;
        same(&a.ids, &first, "request A (cold)")?;
        let held = listed(addr, "slot", "after A")?;
        is(
            held.first().copied().unwrap_or(0),
            at as u64,
            "after A",
            "slot 0 tokens",
        )?;

        let (status, saved) = http(
            addr,
            "POST",
            "/cache/save",
            Some(&json!({"file": FILE, "slot": 0, "name": NAME})),
        )?;
        if status != 200 {
            return Err(format!("POST /cache/save answered {status}: {saved}"));
        }

        let b = complete(addr, &other, "request B (shares nothing with A)")?;
        is(b.cache_n, 0, "request B", "cache_n")?;
        let entries = listed(addr, "prompt", "after B")?;
        if entries != [at as u64] {
            return Err(format!(
                "after B: GET /cache lists prompt entries of {entries:?} tokens; A's sequence, \
                 {at} tokens, must be the one entry"
            ));
        }

        let c = complete(addr, &extended, "request C (hit)")?;
        is(c.cache_n, at as u64, "request C (hit)", "cache_n")?;
        is(c.prompt_n, tail_n, "request C (hit)", "prompt_n")?;
        same(&c.ids, &more, "request C (hit)")?;

        let (status, cleared) = http(addr, "POST", "/cache/clear", Some(&json!({"all": true})))?;
        if status != 200 {
            return Err(format!("POST /cache/clear answered {status}: {cleared}"));
        }
        let left = listed(addr, "prompt", "after the clear")?;
        if !left.is_empty() {
            return Err(format!(
                "after the clear: GET /cache still lists prompt entries of {left:?} tokens"
            ));
        }
        let slots = listed(addr, "slot", "after the clear")?;
        if slots.iter().any(|&t| t != 0) {
            return Err(format!(
                "after the clear: a slot still holds {slots:?} tokens"
            ));
        }
        let d = complete(addr, &extended, "request C (after the clear)")?;
        is(d.cache_n, 0, "request C (after the clear)", "cache_n")?;
        is(
            d.prompt_n,
            extended.len() as u64,
            "request C (after the clear)",
            "prompt_n",
        )?;
        same(&d.ids, &more, "request C (after the clear)")?;

        // What a restart leaves: an empty slot, an empty cache, and the file. A second session
        // does not fit beside the first (the fixture's load asks 9.3 GB of a Mac with 6.5 GB
        // free beside it), so the server is not made again: everything it holds is cleared, and
        // the file is loaded into it.
        let (status, cleared) = http(addr, "POST", "/cache/clear", Some(&json!({"all": true})))?;
        if status != 200 {
            return Err(format!("POST /cache/clear answered {status}: {cleared}"));
        }
        let none = listed(addr, "prompt", "before the load")?;
        if !none.is_empty()
            || listed(addr, "slot", "before the load")?
                .iter()
                .any(|&t| t != 0)
        {
            return Err(format!(
                "before the load: the cache lists prompt entries of {none:?} tokens, or a slot holds rows"
            ));
        }
        let (status, loaded) = http(addr, "POST", "/cache/load", Some(&json!({"file": FILE})))?;
        if status != 200 {
            return Err(format!("POST /cache/load answered {status}: {loaded}"));
        }
        let entries = listed(addr, "prompt", "after the load")?;
        if entries != [at as u64] {
            return Err(format!(
                "after the load: GET /cache lists prompt entries of {entries:?} tokens; the saved \
                 sequence, {at} tokens, must be the one entry"
            ));
        }
        let e = complete(addr, &extended, "request C (file loaded)")?;
        is(e.cache_n, at as u64, "request C (file loaded)", "cache_n")?;
        is(e.prompt_n, tail_n, "request C (file loaded)", "prompt_n")?;
        same(&e.ids, &more, "request C (file loaded)")?;

        Ok(Verdict::Noted(format!(
            "{} prompt ids, {GEN} picks {first:?}; B shares nothing and parks A's {at} positions; C \
             ({} ids) restores them (cache_n {at}, prompt_n {tail_n}) and picks {more:?}, the plain \
             session's; after a clear C prompts all {} ids (cache_n 0) to the same picks; the saved file loaded into the emptied \
             server restores {at} positions to C again",
            prompt.len(),
            extended.len(),
            extended.len(),
        )))
    };
    let verdict = run();
    let _ = std::fs::remove_dir_all(&dir);
    verdict
}
