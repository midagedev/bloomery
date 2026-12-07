//! Gate: the cache time to live (`SlotConfig::cache_ttl`, `--cache-ttl`) over the mock engine, end to
//! end through the engine thread's idle wait: with one set, a prompt-cache state and the sequence a
//! free slot holds are dropped once they have idled that long, with no request to wake the thread, the
//! next request prefills again, and `/metrics` counts both; with none, nothing is dropped however long
//! the server idles. The edges of the clock itself (the exact instant, the order against the byte
//! budget, a copy still running) are pinned with an injected clock in the unit tests of
//! `src/promptcache.rs` and `src/worker.rs`; this gate runs the real timer.

mod common;

use std::net::SocketAddr;
use std::thread::sleep;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use serve::{FATAL_LINGER, MockEngine, Server, ServerConfig, SlotConfig};

use common::{V41_TEMPLATE, get, post};

/// Short enough that a gate waits on it, long enough that a loaded machine does not expire a state
/// between two requests of one clause.
const TTL: Duration = Duration::from_millis(400);

/// How long a clause waits for something the timer must do before it calls it not done.
const BOUND: Duration = Duration::from_secs(10);

/// A server on the mock engine with a prompt cache of 1 MiB and `ttl` as its cache time to live.
fn start_ttl(ttl: Option<Duration>) -> SocketAddr {
    let config = ServerConfig {
        model_alias: "mock".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: V41_TEMPLATE.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let slots = SlotConfig {
        cache_ttl: ttl,
        ..SlotConfig::default()
    };
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
}

fn metric(addr: SocketAddr, name: &str) -> f64 {
    let body = get(addr, "/metrics").body;
    body.lines()
        .find_map(|l| l.strip_prefix(&format!("llamacpp:{name} ")))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("no value for {name}:\n{body}"))
}

/// Polls `cond` until it holds; panics naming `what` after [`BOUND`].
fn until(what: &str, mut cond: impl FnMut() -> bool) {
    let end = Instant::now() + BOUND;
    while !cond() {
        assert!(Instant::now() < end, "never: {what}");
        sleep(Duration::from_millis(20));
    }
}

/// One greedy `/completion` of `prompt`: the ids the cache kept of it.
fn kept(addr: SocketAddr, prompt: &str) -> u64 {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": 5, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["timings"]["cache_n"].as_u64().expect("cache_n")
}

/// The positions slot 0 holds, as `/slots` shows them.
fn held(addr: SocketAddr) -> u64 {
    let slots: Value = get(addr, "/slots").json();
    slots[0]["n_past"].as_u64().expect("n_past")
}

/// A free slot's sequence is dropped once it has idled the time to live, with nothing to wake the
/// thread but its timer: the slot shows no positions, the drop is counted once however long the
/// server idles on, and the request that follows prefills the prompt again. Mutants: the idle wait
/// untimed, the drop not reaching the slot's reset, a slot that is dropped again while empty.
#[test]
#[ignore = "gate: just gate-serve"]
fn an_idle_slots_sequence_is_dropped_after_the_ttl() {
    let addr = start_ttl(Some(TTL));
    assert_eq!(metric(addr, "cache_ttl_seconds"), TTL.as_secs_f64());
    assert_eq!(kept(addr, "abcabc"), 0);
    assert!(held(addr) > 0, "the slot holds the request's sequence");
    until("the sequence is dropped", || {
        metric(addr, "slot_sequences_expired_total") >= 1.0
    });
    assert_eq!(held(addr), 0, "the reset emptied the slot");
    sleep(3 * TTL);
    assert_eq!(
        metric(addr, "slot_sequences_expired_total"),
        1.0,
        "dropped once, not again while empty"
    );
    assert_eq!(
        kept(addr, "abcabcabb"),
        0,
        "the prefix was lost with the sequence"
    );
}

/// A prompt-cache state is dropped once it has idled the time to live, and a request that would have
/// been served from it prefills instead. The same script with no time to live is served from the
/// cache: that is what the drop cost. Mutants: the entries' age ignored, the timer not set for an
/// entry alone (the slot's own sequence is dropped by the same wake, so the clause waits on both).
#[test]
#[ignore = "gate: just gate-serve"]
fn a_cached_state_is_dropped_after_the_ttl() {
    let warm = start_ttl(None);
    assert_eq!(kept(warm, "abcabc"), 0);
    assert_eq!(
        kept(warm, "xyzxyz"),
        0,
        "a second conversation cuts the slot"
    );
    let served = kept(warm, "abcabcabb");
    assert!(served > 0, "no time to live: the first state is served");

    let addr = start_ttl(Some(TTL));
    assert_eq!(kept(addr, "abcabc"), 0);
    assert_eq!(kept(addr, "xyzxyz"), 0);
    until("the cached state is dropped", || {
        metric(addr, "prompt_cache_expired_total") >= 1.0
            && metric(addr, "slot_sequences_expired_total") >= 1.0
    });
    assert_eq!(
        kept(addr, "abcabcabb"),
        0,
        "the first conversation's state expired"
    );
}

/// With no time to live nothing idles out: after a wait that is several of the other clauses' times to
/// live, the slot still holds its sequence, no counter moved, the gauge says never, and the next
/// request is served from the sequence as before the option.
#[test]
#[ignore = "gate: just gate-serve"]
fn without_a_ttl_nothing_idles_out() {
    let addr = start_ttl(None);
    assert_eq!(kept(addr, "abcabc"), 0);
    let held_before = held(addr);
    sleep(3 * TTL);
    assert_eq!(held(addr), held_before);
    assert_eq!(metric(addr, "cache_ttl_seconds"), 0.0);
    assert_eq!(metric(addr, "prompt_cache_expired_total"), 0.0);
    assert_eq!(metric(addr, "slot_sequences_expired_total"), 0.0);
    assert!(kept(addr, "abcabcabb") > 0, "served from the held sequence");
}
