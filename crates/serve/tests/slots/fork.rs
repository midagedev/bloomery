//! Gate: `POST /cache/fork` and the `cache` field over the mock engine. A prefix is run once and kept
//! under a name; the items that name it pay for their own rows alone, the chain base, base with
//! examples, base with examples and the task is three forks each of which reports its parent's
//! positions as what it restored, a request that names a cache never falls back to a full prefill
//! (the mismatch, the lost and the unavailable cases run no prompt row), and a fork that fails
//! leaves nothing behind.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use serve::flag::ApiKeys;
use serve::{Engine, MockEngine, SlotConfig};

use super::config;
use crate::common::{Reply, call_headers, get, post};

/// The cache budget of the mocks here: far above what the clauses keep.
pub(super) const RAM: u64 = 1 << 26;

/// A server of `parallel` slots on `engine`, its cache entries living `ttl`, under `keys`.
fn start_with(
    engine: impl Engine + 'static,
    parallel: usize,
    ttl: Option<Duration>,
    keys: ApiKeys,
) -> SocketAddr {
    let slots = SlotConfig {
        parallel,
        cache_ttl: ttl,
        ..SlotConfig::default()
    };
    let mut config = config(None);
    config.api_keys = keys;
    serve::Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
}

fn start(engine: impl Engine + 'static, parallel: usize) -> SocketAddr {
    start_with(engine, parallel, None, ApiKeys::default())
}

/// `slots` slots of the mock with a cache of `ram` bytes and its prompt rows counted.
fn counted_in(slots: usize, ram: u64) -> (SocketAddr, Arc<AtomicUsize>) {
    let (engine, rows) = MockEngine::new(16384)
        .with_slots(slots)
        .with_cache_ram(ram)
        .with_rows();
    (start(engine, slots), rows)
}

fn counted(slots: usize) -> (SocketAddr, Arc<AtomicUsize>) {
    counted_in(slots, RAM)
}

pub(super) fn rows_of(rows: &AtomicUsize) -> usize {
    rows.load(Ordering::SeqCst)
}

pub(super) fn assistant(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

/// The named and unnamed prompt entries of `GET /cache`.
pub(super) fn prompts(addr: SocketAddr) -> Vec<Value> {
    get(addr, "/cache").json()["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .cloned()
        .collect()
}

fn unpinned(addr: SocketAddr) -> usize {
    prompts(addr).iter().filter(|e| e["pinned"] != true).count()
}

pub(super) fn clear(addr: SocketAddr, body: &Value) -> Reply {
    let r = post(addr, "/cache/clear", body);
    assert_eq!(r.status, 200, "{}", r.body);
    r
}

/// `text` as a user message of `n` letters, each `ch`.
pub(super) fn long(ch: char, n: usize) -> Value {
    user(&ch.to_string().repeat(n))
}

pub(super) fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

pub(super) fn fork(addr: SocketAddr, body: &Value) -> Reply {
    post(addr, "/cache/fork", body)
}

pub(super) fn ok(r: &Reply) -> Value {
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()
}

/// The error object of an answer of `status` with the code `kind`.
pub(super) fn refused(r: &Reply, status: u16, kind: &str) -> Value {
    assert_eq!(r.status, status, "{}", r.body);
    let e = r.json()["error"].clone();
    assert_eq!(e["type"], kind, "{e}");
    assert_eq!(e["code"], status, "{e}");
    e
}

/// A greedy chat request of `messages` that names `cache`.
pub(super) fn item(addr: SocketAddr, cache: Value, messages: Value) -> Reply {
    post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": messages, "cache": cache, "max_tokens": 4, "temperature": 0}),
    )
}

/// A greedy chat request of `messages`, no cache.
pub(super) fn plain(addr: SocketAddr, messages: Value) -> Reply {
    post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": messages, "max_tokens": 4, "temperature": 0}),
    )
}

pub(super) fn timings(v: &Value, key: &str) -> u64 {
    v["timings"][key]
        .as_u64()
        .unwrap_or_else(|| panic!("no timings.{key} in {v}"))
}

pub(super) fn entry<'a>(listing: &'a Value, name: &str) -> &'a Value {
    listing["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("no entry {name}: {listing}"))
}

/// A pinned entry stays through what takes an unpinned one: its time to live, the
/// least-recently-used eviction of a full cache, and being covered by a longer state of the same
/// prefix. The control is the unpinned entries beside it, which each of the three takes. Mutants:
/// `expire`'s `!e.pinned` gone; `evict_oldest_landed`'s `!e.pinned` gone; `place`'s `covered` without
/// `!e.pinned`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_pinned_entry_survives_ttl_lru_and_being_covered() {
    let (engine, _) = MockEngine::new(16384).with_cache_ram(4000).with_rows();
    let addr = start_with(
        engine,
        1,
        Some(Duration::from_millis(600)),
        ApiKeys::default(),
    );
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");

    // Covered: a request that starts with the base ends in a longer state of the same ids; when
    // another request cuts the slot, that state is saved, and the base it covers stays.
    let v = ok(&item(
        addr,
        json!({"name": "base", "keep": true}),
        json!([user("one")]),
    ));
    assert_eq!(timings(&v, "cache_n"), tokens, "{v}");
    ok(&plain(addr, json!([long('z', 120)])));
    let list = prompts(addr);
    let held = list
        .iter()
        .filter(|e| e["name"] != "base" && e["tokens"].as_u64() > Some(tokens))
        .count();
    assert!(
        held >= 1,
        "the item's longer state, which covers the base, was saved: {list:?}"
    );
    assert!(
        list.iter().any(|e| e["name"] == "base"),
        "a covered pinned entry stays: {list:?}"
    );

    // LRU: the cache holds the base and two or three more; many others pass through it.
    for c in ['b', 'c', 'd', 'e', 'f', 'g'] {
        ok(&plain(addr, json!([long(c, 200)])));
    }
    assert!(
        entry_named(addr, "base").is_some(),
        "the base left with the least recently used: {:?}",
        prompts(addr)
    );
    let held_unpinned = unpinned(addr);
    assert!(
        (1..=3).contains(&held_unpinned),
        "the cache's 4000 bytes beside the base's hold only a few more: {:?}",
        prompts(addr)
    );

    // TTL: past it the unpinned entries are gone and the base is not.
    let deadline = Instant::now() + Duration::from_secs(10);
    while unpinned(addr) > 0 {
        assert!(
            Instant::now() < deadline,
            "an unpinned entry outlived the time to live: {:?}",
            prompts(addr)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let v = ok(&item(addr, json!("base"), json!([user("two")])));
    assert_eq!(timings(&v, "cache_n"), tokens, "{v}");
}

/// The entry of `GET /cache` named `name`.
fn entry_named(addr: SocketAddr, name: &str) -> Option<Value> {
    prompts(addr).into_iter().find(|e| e["name"] == name)
}

/// A chain base, base with examples, base with examples and the task is three forks; each fork runs
/// only what it appends, the parent's positions come back from its entry ([`Mock`] rows counted), and
/// an item by any of the three starts at that entry's end.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_chain_of_forks_restores_its_parents_tokens() {
    let (addr, rows) = counted(1);
    let mut chain = Vec::new();
    let mut parent: Option<(String, u64)> = None;
    for (name, body) in [
        ("base", json!({"append": {"messages": [long('a', 300)]}})),
        (
            "base+ex",
            json!({"from": "base", "append": {"messages": [assistant("ok"), long('b', 150)]}}),
        ),
        (
            "base+ex+task",
            json!({"from": "base+ex", "append": {"messages": [assistant("ok"), long('c', 80)]}}),
        ),
    ] {
        let mut body = body;
        body["name"] = json!(name);
        let before = rows_of(&rows);
        let made = ok(&fork(addr, &body));
        let ran = rows_of(&rows) - before;
        let tokens = made["tokens"].as_u64().expect("tokens");
        let appended = made["appended_tokens"].as_u64().expect("appended_tokens");
        match &parent {
            None => {
                assert_eq!(made["parent"], Value::Null, "{made}");
                assert_eq!(appended, tokens, "{made}");
            }
            Some((p, pt)) => {
                assert_eq!(made["parent"], json!(p), "{made}");
                assert_eq!(
                    tokens,
                    pt + appended,
                    "{name}: its parent's {pt} positions came back, and only the appended ran: {made}"
                );
            }
        }
        // The last prompt id enters the engine as the first step, not in a prompt call.
        assert_eq!(
            ran as u64 + 1,
            appended,
            "{name}: prompt rows the fork ran: {made}"
        );
        parent = Some((name.to_owned(), tokens));
        chain.push((name, tokens));
    }
    assert!(
        chain[0].1 < chain[1].1 && chain[1].1 < chain[2].1,
        "{chain:?}"
    );
    for (name, tokens) in chain {
        let before = rows_of(&rows);
        let v = ok(&item(addr, json!(name), json!([user("the item")])));
        assert_eq!(timings(&v, "cache_n"), tokens, "{name}: {v}");
        assert_eq!(
            timings(&v, "prompt_n") as usize,
            rows_of(&rows) - before + 1,
            "{name}: the item's rows alone: {v}"
        );
        assert!(timings(&v, "prompt_n") < 40, "{name}: {v}");
    }
    let listing = get(addr, "/cache").json();
    let tree = |n: &str| entry(&listing, n).clone();
    assert_eq!(tree("base+ex")["parent"], "base", "{listing}");
    assert_eq!(tree("base+ex+task")["parent"], "base+ex", "{listing}");
    assert_eq!(tree("base")["children"], json!(["base+ex"]), "{listing}");
    let text = listing.to_string();
    assert!(
        !text.contains("aaaaaaaa") && !text.contains("\"messages\":"),
        "the listing carries no conversation"
    );
}

/// The ids of the rendered `body` (`/apply-template`, then `/tokenize`): the path a request takes
/// to its prompt, read through the routes that show its two steps.
fn rendered_ids(addr: SocketAddr, body: &Value) -> Vec<u64> {
    let r = post(addr, "/apply-template", body);
    assert_eq!(r.status, 200, "{}", r.body);
    let text = r.json()["prompt"].as_str().expect("prompt").to_owned();
    let t = post(
        addr,
        "/tokenize",
        &json!({"content": text, "add_special": false, "parse_special": true}),
    );
    assert_eq!(t.status, 200, "{}", t.body);
    t.json()["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|v| v.as_u64().expect("an id"))
        .collect()
}

fn common(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn a_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "lookup", "description": "d",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}})
}

/// An item whose rendered ids do not start with the entry's ids is a 409 `cache_prefix_mismatch`
/// that carries the first position they differ at (read here through `/apply-template` and
/// `/tokenize`, not through the fork) and the entry's tokens; it runs no prompt row and leaves the
/// entry. Mutants: `first_diff_pos` read as 0; the check removed (the request runs a full prefill).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_prefix_mismatch_carries_the_first_differing_position() {
    let (addr, rows) = counted(1);
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "tools": [a_tool()], "append": {"messages": [long('a', 120)]}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");
    let with_tools = rendered_ids(
        addr,
        &json!({"messages": [long('a', 120)], "tools": [a_tool()], "add_generation_prompt": false}),
    );
    assert_eq!(
        with_tools.len() as u64,
        tokens,
        "the fork's ids are the rendered ones"
    );
    let item_alone = rendered_ids(addr, &json!({"messages": [long('a', 120), user("go")]}));
    let want = common(&with_tools, &item_alone);
    assert!(
        want > 0 && want < with_tools.len(),
        "the render differs inside the prefix: {want}"
    );

    let before = rows_of(&rows);
    let r = item(addr, json!("base"), json!([user("go")]));
    let e = refused(&r, 409, "cache_prefix_mismatch");
    assert_eq!(e["first_diff_pos"], want, "{e}");
    assert_eq!(e["entry_tokens"], tokens, "{e}");
    assert_eq!(rows_of(&rows), before, "a mismatch runs no prompt row");
    assert!(entry_named(addr, "base").is_some(), "the entry stays");

    // The item that repeats the tools starts from the entry.
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [user("go")], "tools": [a_tool()], "cache": "base",
                "max_tokens": 4, "temperature": 0}),
    );
    assert_eq!(timings(&ok(&r), "cache_n"), tokens);
    let ran = rows_of(&rows);

    // The whole conversation sent with `require` is the same check, named `cache_miss`.
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [long('a', 120), user("go")], "cache": {"name": "base", "require": true},
                "max_tokens": 4, "temperature": 0}),
    );
    let e = refused(&r, 409, "cache_miss");
    assert_eq!(e["first_diff_pos"], want, "{e}");
    assert_eq!(rows_of(&rows), ran, "the miss ran no prompt row");
}

/// Children answer after the parent is cleared: a fork's state is its own copy, so `POST /cache/clear`
/// of the parent leaves its children serving, `GET /cache` says the parent is not alive, and a fork
/// from the cleared name is a 404. Mutant: a clear that takes its children with it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_children_answer_after_the_parent_is_cleared() {
    let (addr, _) = counted(1);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
    ));
    let child = ok(&fork(
        addr,
        &json!({"name": "child", "from": "base", "append": {"messages": [assistant("ok"), long('b', 60)]}}),
    ));
    let tokens = child["tokens"].as_u64().expect("tokens");
    let gone = clear(addr, &json!({"names": ["base"]})).json();
    assert!(gone.to_string().contains("base"), "{gone}");
    assert!(entry_named(addr, "base").is_none());
    let c = entry_named(addr, "child").expect("the child is still listed");
    assert_eq!(c["parent"], "base", "{c}");
    assert_eq!(c["parent_alive"], false, "{c}");
    let v = ok(&item(addr, json!("child"), json!([user("the item")])));
    assert_eq!(timings(&v, "cache_n"), tokens, "{v}");
    // The slot holds that item's sequence, which shares the entry's ids and more.
    let v = ok(&item(addr, json!("child"), json!([user("the item")])));
    assert!(timings(&v, "cache_n") >= tokens, "{v}");
    let r = fork(
        addr,
        &json!({"name": "grand", "from": "base", "append": {"messages": [user("x")]}}),
    );
    let e = refused(&r, 404, "cache_not_found");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("\"base\"")),
        "{e}"
    );
    let r = item(addr, json!("base"), json!([user("x")]));
    refused(&r, 404, "cache_not_found");
}

/// A fork past the budget is refused (413 `cache_over_budget`) and the cache is as it was: the pinned
/// entry, the unpinned one beside it, their order; a fork that failed after its prompt ran leaves
/// no entry and the slot holds nothing of it, so the next request runs from its own prompt. Mutants:
/// the refusal after the insert; no `erase()` of the slot after a refusal.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_fork_over_the_budget_is_refused_and_a_failed_fork_leaves_nothing() {
    let (addr, rows) = counted_in(1, 3000);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 300)]}}),
    ));
    // An unpinned entry beside it: the budget holds both.
    ok(&plain(addr, json!([long('u', 100)])));
    ok(&plain(addr, json!([long('v', 100)])));
    let before = prompts(addr);
    assert!(
        before
            .iter()
            .any(|e| e["pinned"] != true && e["name"].is_null()),
        "{before:?}"
    );
    let ran = rows_of(&rows);
    let r = fork(
        addr,
        &json!({"name": "big", "append": {"messages": [long('b', 900)]}}),
    );
    let e = refused(&r, 413, "cache_over_budget");
    assert!(
        e["message"].as_str().is_some_and(|m| m.contains("pinned")),
        "the refusal says what pinned states hold: {e}"
    );
    assert!(
        rows_of(&rows) > ran,
        "the size of a state is the engine's, known after its prompt ran"
    );
    // Every entry there was is there, with its tokens; the fork's own prompt cut the slot, which
    // saved the sequence it held (one more unpinned entry), and nothing of `big` was kept.
    let after = prompts(addr);
    for e in &before {
        let kept = after.iter().find(|a| a["id"] == e["id"]);
        assert!(
            kept.is_some_and(|a| a["tokens"] == e["tokens"] && a["name"] == e["name"]),
            "a refused fork lost {e}: {after:?}"
        );
    }
    assert!(entry_named(addr, "big").is_none());
    let listing = get(addr, "/cache").json();
    let slot0 = listing["entries"]
        .as_array()
        .and_then(|l| l.iter().find(|e| e["id"] == "s0"))
        .expect("slot 0");
    assert_eq!(
        slot0["tokens"], 0,
        "the slot holds nothing of the refused prompt: {slot0}"
    );
    let v = ok(&item(addr, json!("base"), json!([user("the item")])));
    assert_eq!(timings(&v, "cache_n"), 302, "{v}");

    // Pinned states that already fill the budget refuse a fork before its prompt runs.
    let (addr, rows) = counted_in(1, 1224);
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 300)]}}),
    ));
    assert_eq!(made["bytes"], 1224, "{made}");
    let ran = rows_of(&rows);
    let r = fork(
        addr,
        &json!({"name": "more", "append": {"messages": [long('b', 40)]}}),
    );
    refused(&r, 413, "cache_over_budget");
    assert_eq!(rows_of(&rows), ran, "refused with no prompt row");
    assert!(entry_named(addr, "base").is_some());
    assert!(entry_named(addr, "more").is_none());
}

/// A request that starts from a named cache does not copy its own end state to the cache (the
/// origin clause of the snapshot-skip rule: its rows are the item's, which nobody reads again),
/// whatever the state's size says, unless it asks `keep`; the state it held before is judged by the
/// last request's flag. The control is the same request with `keep: true` and a plain request over
/// the same prefix, each of which leaves a state in the cache. Mutants: the origin clause removed
/// from `cachetail::skips`; `keep` read as no.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_pinned_origin_skips_unless_kept() {
    // One fresh server per case: the base, one request whose end state is the question, then an
    // unrelated request that cuts the slot, where an end state the rule copies is saved.
    let saved = |first: &dyn Fn(SocketAddr) -> Reply| -> usize {
        let (addr, _) = counted(1);
        ok(&fork(
            addr,
            &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
        ));
        ok(&first(addr));
        ok(&plain(addr, json!([long('z', 50)])));
        unpinned(addr)
    };
    // The control: a plain request over the same ids, small as it is, is copied.
    let control = saved(&|a| plain(a, json!([long('a', 200), user("plain")])));
    assert_eq!(control, 1, "a plain request's end state is copied");
    // From the name, by default: not copied, whatever the state's size says.
    let by_name = saved(&|a| item(a, json!("base"), json!([user("one")])));
    assert_eq!(by_name, 0, "an item by name copied its end");
    // `keep`: copied as for any request.
    let kept = saved(&|a| {
        item(
            a,
            json!({"name": "base", "keep": true}),
            json!([user("one")]),
        )
    });
    assert_eq!(kept, 1, "`keep` saves the end");
    // `keep: false` is the default spelled.
    let spelled = saved(&|a| {
        item(
            a,
            json!({"name": "base", "keep": false}),
            json!([user("one")]),
        )
    });
    assert_eq!(spelled, 0);
}

/// A request that names a cache is never a silent full prefill: the entry is not there (404), the
/// prompt does not start with its ids (409, [`hw_a_prefix_mismatch_carries_the_first_differing_position`]),
/// the engine refuses it for good (410 `cache_lost`, the entry gone) or for now (503
/// `cache_unavailable` with `Retry-After`, the entry kept, and it serves again the next time), and
/// each of them runs no prompt row. A plain request over the same ids runs from a full prefill, as
/// before. Mutants: the check after `open` removed from `Worker::start`; 410 and 503 swapped.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_an_explicit_cache_is_never_a_silent_full_prefill() {
    use serve::mock::{RESUME_FINAL, RESUME_LATER, RESUME_OK};
    let (engine, rows) = MockEngine::new(16384).with_cache_ram(RAM).with_rows();
    let (engine, refusal) = engine.with_refused_resumes();
    let addr = start(engine, 1);
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");
    // The slot holds something else, so the next request must take the entry back.
    ok(&plain(addr, json!([long('z', 50)])));

    let before = rows_of(&rows);
    refused(
        &item(addr, json!("nope"), json!([user("go")])),
        404,
        "cache_not_found",
    );
    assert_eq!(rows_of(&rows), before, "404 runs no prompt row");

    refusal.store(RESUME_LATER, Ordering::SeqCst);
    let r = item(addr, json!("base"), json!([user("go")]));
    let e = refused(&r, 503, "cache_unavailable");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("base") && m.contains("read back now")),
        "the engine's reason is in the message: {e}"
    );
    assert!(
        r.header("Retry-After").is_some(),
        "a transient refusal says when to retry: {}",
        r.head
    );
    assert_eq!(rows_of(&rows), before, "503 runs no prompt row");
    assert!(
        entry_named(addr, "base").is_some(),
        "a transient refusal keeps the entry"
    );

    refusal.store(RESUME_OK, Ordering::SeqCst);
    let v = ok(&item(addr, json!("base"), json!([user("go")])));
    assert_eq!(timings(&v, "cache_n"), tokens, "{v}");
    ok(&plain(addr, json!([long('z', 50)])));
    let before = rows_of(&rows);

    refusal.store(RESUME_FINAL, Ordering::SeqCst);
    let r = item(addr, json!("base"), json!([user("go")]));
    let e = refused(&r, 410, "cache_lost");
    assert!(
        e["message"].as_str().is_some_and(|m| m.contains("base")),
        "{e}"
    );
    assert!(r.header("Retry-After").is_none(), "{}", r.head);
    assert_eq!(rows_of(&rows), before, "410 runs no prompt row");
    assert!(
        entry_named(addr, "base").is_none(),
        "a refusal for good drops the entry"
    );
    refused(
        &item(addr, json!("base"), json!([user("go")])),
        404,
        "cache_not_found",
    );
    assert_eq!(rows_of(&rows), before);

    // A plain request is not an explicit cache: it keeps the tagged fallback.
    refusal.store(RESUME_OK, Ordering::SeqCst);
    let v = ok(&plain(addr, json!([long('a', 200), user("go")])));
    assert!(
        timings(&v, "cache_n") < 10,
        "only the slot's own few ids: {v}"
    );
    assert!(timings(&v, "prompt_n") > 190, "{v}");
    assert!(rows_of(&rows) > before + 100, "it ran its whole prompt");
}

/// Every refusal of a fork is named and runs no prompt row (but the size of a state, which only the
/// engine knows after its prompt: [`hw_a_fork_over_the_budget_is_refused_and_a_failed_fork_leaves_nothing`]):
/// the name, the unknown field, a parent that is not there, an entry that exists, a fork of nothing,
/// a slot that holds nothing, messages after a parent that kept none, a context too small (with the
/// numbers), a conversation whose end the template writes differently once a message follows, and a
/// server with no prompt cache. Mutants: each check's code swapped for another's.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_every_refusal_of_a_fork_is_named_and_runs_nothing() {
    let (addr, rows) = counted(2);
    let m = |t: &str| json!({"messages": [user(t)]});
    let bad = |body: Value, status: u16, kind: &str| -> Value {
        let before = rows_of(&rows);
        let e = refused(&fork(addr, &body), status, kind);
        assert_eq!(
            rows_of(&rows),
            before,
            "{kind}: a refusal known before the engine ran a row"
        );
        e
    };
    for name in ["", "a/b", "../x", " lead", "tab\t", &"n".repeat(300)] {
        bad(
            json!({"name": name, "append": m("x")}),
            400,
            "cache_name_invalid",
        );
    }
    bad(json!({"append": m("x")}), 400, "invalid_request_error");
    bad(
        json!({"name": 7, "append": m("x")}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "append": m("x"), "bogus": 1}),
        400,
        "invalid_request_error",
    );
    bad(json!({"name": "n"}), 400, "invalid_request_error");
    bad(
        json!({"name": "n", "from": 3, "append": m("x")}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "from": {"slot": 2}, "append": {"prompt": "x"}}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "append": {"messages": []}}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "append": {"messages": [user("x")], "prompt": "y"}}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "append": {"prompt": "y"}, "overwrite": "yes"}),
        400,
        "invalid_request_error",
    );
    bad(
        json!({"name": "n", "from": "ghost", "append": m("x")}),
        404,
        "cache_not_found",
    );
    bad(
        json!({"name": "n", "from": {"slot": 1}}),
        409,
        "cache_slot_empty",
    );

    ok(&fork(addr, &json!({"name": "Base", "append": m("a base")})));
    let e = bad(
        json!({"name": "Base", "append": m("again")}),
        409,
        "cache_exists",
    );
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|x| x.contains("overwrite")),
        "{e}"
    );
    let e = bad(
        json!({"name": "base", "append": m("again")}),
        409,
        "cache_exists",
    );
    assert!(
        e["message"].as_str().is_some_and(|x| x.contains("p0")),
        "names are unique by lowercase: {e}"
    );
    assert_eq!(e["param"], "name", "{e}");
    let e = bad(
        json!({"name": "n", "from": "base", "append": m("x")}),
        404,
        "cache_not_found",
    );
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|x| x.contains("\"Base\"")),
        "the case hint: {e}"
    );
    bad(
        json!({"name": "n", "from": "Base"}),
        400,
        "invalid_request_error",
    );

    // A context too small: the numbers are in the answer.
    let e = bad(
        json!({"name": "big", "from": "Base", "append": {"messages": [assistant("ok"), long('q', 20000)]}}),
        400,
        "cache_too_long",
    );
    assert_eq!(e["ctx_max"], 16384, "{e}");
    assert!(e["tokens"].as_u64() > Some(16384), "{e}");
    assert!(e["parent_tokens"].as_u64() > Some(0), "{e}");
    assert_eq!(
        e["appended_tokens"]
            .as_u64()
            .map(|a| a + e["parent_tokens"].as_u64().unwrap_or(0)),
        e["tokens"].as_u64(),
        "{e}"
    );

    // Messages cannot follow a parent that kept none (a prompt, a slot's sequence).
    ok(&fork(
        addr,
        &json!({"name": "raw", "append": {"prompt": "just a raw prompt"}}),
    ));
    let e = bad(
        json!({"name": "n", "from": "raw", "append": m("x")}),
        409,
        "cache_no_messages",
    );
    assert!(
        e["message"].as_str().is_some_and(|x| x.contains("require")),
        "{e}"
    );
    // A prompt can.
    ok(&fork(
        addr,
        &json!({"name": "raw2", "from": "raw", "append": {"prompt": " and more"}}),
    ));

    // A template that writes the end differently once a message follows: refused now.
    let qwen = include_str!("../fixtures/qwen3-chat-template.jinja");
    let (engine, _) = MockEngine::new(16384).with_cache_ram(RAM).with_rows();
    let slots = SlotConfig {
        parallel: 1,
        ..SlotConfig::default()
    };
    let mut cfg = config(None);
    cfg.chat_template = qwen.to_owned();
    let unstable = serve::Server::bind_with("127.0.0.1:0", Box::new(engine), cfg, slots)
        .expect("bind")
        .spawn()
        .expect("spawn");
    let r = fork(
        unstable,
        &json!({"name": "ex", "append": {"messages": [user("q"), assistant("a")]}}),
    );
    let e = refused(&r, 409, "cache_prefix_unstable");
    assert!(
        e["first_diff_pos"]
            .as_u64()
            .is_some_and(|p| p > 0 && p < e["tokens"].as_u64().unwrap_or(0)),
        "{e}"
    );
    assert!(entry_named(unstable, "ex").is_none());
    // Ending with a user message is stable on the same template.
    ok(&fork(
        unstable,
        &json!({"name": "ex", "append": {"messages": [user("q")]}}),
    ));

    // No prompt cache: refused before the engine, in the words of the flag's own refusal.
    let none = start(MockEngine::new(4096), 1);
    let e = refused(
        &fork(none, &json!({"name": "n", "append": m("x")})),
        501,
        "cache_unsupported",
    );
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|x| x.contains("seat runs no prompt_cache")
                && x.contains("docs/support.tsv: prompt_cache missing")),
        "{e}"
    );
    refused(
        &item(none, json!("n"), json!([user("x")])),
        501,
        "cache_unsupported",
    );
    // The unsupported routes refuse a `cache` field by name.
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": "abc", "cache": "base", "n_predict": 2}),
    );
    refused(&r, 400, "cache_unsupported_route");
}

/// The answer of a chat body, as the facts that must not differ between the ways of sending one
/// conversation: the text, the counts, the logprobs.
pub(super) fn answer_of(v: &Value) -> Value {
    json!({
        "content": v["choices"][0]["message"]["content"],
        "finish": v["choices"][0]["finish_reason"],
        "prompt_tokens": v["usage"]["prompt_tokens"],
        "completion_tokens": v["usage"]["completion_tokens"],
    })
}

/// The item-only form, the whole-conversation form and the same conversation sent plainly give the
/// same prompt (`usage.prompt_tokens`) and the same greedy answer, the mock's next id being a
/// function of its whole context; the two cached forms start at the entry and run its rows alone.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_item_forms_give_the_plain_conversations_ids() {
    let (addr, rows) = counted(1);
    let base = [
        user(&"p".repeat(150)),
        assistant("one"),
        user("a second example"),
    ];
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": base}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");
    for tail in [
        json!([assistant("two"), user("the item")]),
        json!([
            assistant("two"),
            user("another, longer item with more words in it")
        ]),
    ] {
        let mut whole = base.to_vec();
        whole.extend(tail.as_array().expect("tail").clone());
        let body = |extra: Value| {
            let mut b = json!({"max_tokens": 8, "temperature": 0, "logprobs": true});
            b.as_object_mut()
                .expect("object")
                .extend(extra.as_object().expect("object").clone());
            b
        };
        let plain_v = ok(&post(
            addr,
            "/v1/chat/completions",
            &body(json!({"messages": whole})),
        ));
        let before = rows_of(&rows);
        let only = ok(&post(
            addr,
            "/v1/chat/completions",
            &body(json!({"messages": tail, "cache": "base"})),
        ));
        let whole_form = ok(&post(
            addr,
            "/v1/chat/completions",
            &body(json!({"messages": whole, "cache": {"name": "base", "require": true}})),
        ));
        assert!(
            rows_of(&rows) - before < 2 * 60,
            "the two cached forms ran the item's rows alone"
        );
        assert_eq!(
            answer_of(&only),
            answer_of(&plain_v),
            "item-only against plain"
        );
        assert_eq!(
            answer_of(&whole_form),
            answer_of(&plain_v),
            "whole against plain"
        );
        assert_eq!(
            only["choices"][0]["logprobs"],
            plain_v["choices"][0]["logprobs"]
        );
        assert!(timings(&only, "cache_n") >= tokens, "{only}");
        assert!(timings(&whole_form, "cache_n") >= tokens, "{whole_form}");
        assert_ne!(
            answer_of(&plain_v)["prompt_tokens"],
            json!(null),
            "the prompt length is reported"
        );
    }
}

/// `n` = 3 over one name: three choices each start from the entry (an explicit cache, so each is
/// checked and none can be a silent full prefill), on one slot and on three, and the three run the
/// item's rows three times, not the entry's.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_n_choices_start_from_one_name() {
    for slots in [1, 3] {
        let (addr, rows) = counted(slots);
        let made = ok(&fork(
            addr,
            &json!({"name": "base", "append": {"messages": [long('a', 300)]}}),
        ));
        let tokens = made["tokens"].as_u64().expect("tokens");
        let before = rows_of(&rows);
        let r = post(
            addr,
            "/v1/chat/completions",
            &json!({"messages": [user("the item")], "cache": "base", "n": 3,
                    "max_tokens": 4, "temperature": 0}),
        );
        let v = ok(&r);
        assert_eq!(
            v["choices"].as_array().map(Vec::len),
            Some(3),
            "slots {slots}: {v}"
        );
        assert!(
            v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64() >= Some(tokens),
            "slots {slots}: {v}"
        );
        let ran = rows_of(&rows) - before;
        assert!(
            ran < 3 * 40,
            "slots {slots}: {ran} rows for three choices of an item over {tokens}"
        );
        assert!(entry_named(addr, "base").is_some());
    }
}

/// Two requests naming one cache at once on two slots both start from it, on a seat whose slots
/// share prefix pages (`with_shares`) and on one whose slots each restore from the host entry, and
/// the pick is stable: the rounds that follow find it again.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_two_slots_over_one_name() {
    for shares in [false, true] {
        let mock = MockEngine::new(16384).with_slots(2).with_cache_ram(RAM);
        let mock = if shares { mock.with_shares() } else { mock };
        let (engine, rows) = mock.with_rows();
        let addr = start(engine, 2);
        let made = ok(&fork(
            addr,
            &json!({"name": "base", "append": {"messages": [long('a', 300)]}}),
        ));
        let tokens = made["tokens"].as_u64().expect("tokens");
        // Both slots hold something else, so the first requests must take the entry (or a
        // sibling's pages) rather than a slot's own sequence.
        ok(&plain(addr, json!([long('y', 60)])));
        ok(&plain(addr, json!([long('z', 60)])));
        for round in 0..4 {
            let before = rows_of(&rows);
            let workers: Vec<_> = ["first", "second"]
                .iter()
                .map(|t| {
                    let text = format!("{round} {t} item");
                    std::thread::spawn(move || item(addr, json!("base"), json!([user(&text)])))
                })
                .collect();
            let mut slots_seen = Vec::new();
            for w in workers {
                let r = w.join().expect("worker");
                let v = ok(&r);
                assert!(
                    timings(&v, "cache_n") >= tokens,
                    "shares {shares}, round {round}: {v}"
                );
                slots_seen.push(v["id_slot"].clone());
            }
            let ran = rows_of(&rows) - before;
            assert!(
                ran < 2 * 60,
                "shares {shares}, round {round}: {ran} rows for two items"
            );
            let _ = slots_seen;
        }
        assert!(entry_named(addr, "base").is_some());
    }
}

/// The Anthropic route takes the same field: an item by name starts from the entry, a mismatch is
/// the route's own error envelope, and the same refusals (404, 409) read in it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_anthropic_route_takes_the_cache_field() {
    let (addr, rows) = counted(1);
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "tools": [a_tool()], "append": {"messages": [long('a', 200)]}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");
    let msg = |cache: Value, tools: Value| {
        post(
            addr,
            "/v1/messages",
            &json!({"model": "m", "max_tokens": 4, "temperature": 0, "cache": cache, "tools": tools,
                    "messages": [{"role": "user", "content": "the item"}]}),
        )
    };
    let anthropic_tool = json!([{"name": "lookup", "description": "d",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]);
    let before = rows_of(&rows);
    let r = msg(json!("base"), anthropic_tool.clone());
    let v = ok(&r);
    assert_eq!(v["type"], "message", "{v}");
    assert!(rows_of(&rows) - before < 60, "the item's rows alone");
    let _ = tokens;
    let r = msg(json!({"name": "base", "keep": true}), anthropic_tool);
    assert_eq!(ok(&r)["type"], "message");
    // No tools: the render differs, and the answer is the Anthropic envelope.
    let before = rows_of(&rows);
    let r = msg(json!("base"), json!([]));
    assert_eq!(r.status, 409, "{}", r.body);
    let v = r.json();
    assert_eq!(v["type"], "error", "{v}");
    assert_eq!(v["error"]["type"], "cache_prefix_mismatch", "{v}");
    assert!(v["error"]["first_diff_pos"].as_u64().is_some(), "{v}");
    assert_eq!(rows_of(&rows), before, "a mismatch runs no prompt row");
    let r = msg(json!("nope"), json!([]));
    assert_eq!(r.status, 404, "{}", r.body);
    assert_eq!(r.json()["error"]["type"], "cache_not_found");
    // Streamed: the same start, and a refusal before the first byte is a plain error.
    let r = post(
        addr,
        "/v1/messages",
        &json!({"model": "m", "max_tokens": 4, "temperature": 0, "stream": true, "cache": "nope",
                "messages": [{"role": "user", "content": "x"}]}),
    );
    assert_eq!(r.status, 404, "{}", r.body);
}

/// A fork from a live slot's prompt end: the slot's sequence cut where its last prompt ended (the
/// answer it generated is dropped), with nothing appended or a prompt appended; the entry keeps no
/// messages, so an item must send the whole conversation with `require`, and an item-only request
/// is a 409 that says so. A slot that holds nothing and a slot that does not exist are refused.
/// Mutant: the cut left out (the entry holds the answer too).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_fork_from_a_live_slots_prompt_end() {
    let (addr, rows) = counted(1);
    // A conversation whose answer is not the end-of-turn id alone, so the slot holds it.
    let r = ok(&plain(
        addr,
        json!([long('s', 200), assistant("ok"), user("again")]),
    ));
    let prompt = r["usage"]["prompt_tokens"].as_u64().expect("prompt_tokens");
    let listing = get(addr, "/cache").json();
    let s0 = listing["entries"]
        .as_array()
        .and_then(|l| l.iter().find(|e| e["id"] == "s0"))
        .expect("slot 0")["tokens"]
        .as_u64()
        .expect("tokens");
    assert!(
        s0 > prompt,
        "the slot holds the answer past the prompt: {s0} of {prompt}"
    );
    let before = rows_of(&rows);
    let made = ok(&fork(addr, &json!({"name": "live", "from": {"slot": 0}})));
    assert_eq!(
        made["tokens"].as_u64(),
        Some(prompt),
        "the prompt's end, not the answer's: {made}"
    );
    assert_eq!(made["appended_tokens"].as_u64(), Some(0), "{made}");
    assert_eq!(made["parent"], Value::Null, "{made}");
    assert_eq!(
        rows_of(&rows),
        before,
        "nothing was run: the slot's own rows"
    );
    let e = entry_named(addr, "live").expect("listed");
    assert_eq!(e["message_count"], Value::Null, "{e}");

    // A prompt appended: the tail's ids are run after the cut.
    let made = ok(&fork(
        addr,
        &json!({"name": "live+", "from": {"slot": 0}, "append": {"prompt": " and more"}}),
    ));
    assert_eq!(made["tokens"].as_u64(), Some(prompt + 9), "{made}");
    // Messages cannot follow a sequence.
    refused(
        &fork(
            addr,
            &json!({"name": "x", "from": {"slot": 0}, "append": {"messages": [user("m")]}}),
        ),
        409,
        "cache_no_messages",
    );
    // An item-only request has no messages to render the entry from.
    refused(
        &item(addr, json!("live"), json!([user("go")])),
        409,
        "cache_no_messages",
    );
    // The whole conversation, which starts with the entry's ids: the raw prompt continued.
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [long('s', 200), assistant("ok"), user("again"), assistant("x"), user("next")],
                "cache": {"name": "live", "require": true}, "max_tokens": 4, "temperature": 0}),
    );
    let v = ok(&r);
    assert!(
        timings(&v, "cache_n") >= prompt,
        "the entry's {prompt} ids lead the follow-up: {v}"
    );
    // The slot holds nothing after a clear: nothing to fork from.
    clear(addr, &json!({"kind": "slot", "slot": 0}));
    refused(
        &fork(addr, &json!({"name": "gone", "from": {"slot": 0}})),
        409,
        "cache_slot_empty",
    );
}

/// `overwrite` replaces an entry and orphans its children: they keep serving from their own copies,
/// `GET /cache` says their parent is not alive, and a refused overwrite (over the budget, a context
/// too small) leaves the old entry as it was, the same id. Without `overwrite` the name is taken
/// (409). Mutants: the old entry dropped before the new one is placed; children cleared with it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_overwrite_orphans_the_old_children() {
    let (addr, _) = counted_in(1, 5000);
    let first = ok(&fork(
        addr,
        &json!({"name": "base", "label": "v1", "append": {"messages": [long('a', 200)]}}),
    ));
    let child = ok(&fork(
        addr,
        &json!({"name": "child", "from": "base", "append": {"messages": [assistant("ok"), long('b', 40)]}}),
    ));
    let old_id = first["id"].clone();
    let e = refused(
        &fork(
            addr,
            &json!({"name": "base", "append": {"messages": [long('c', 100)]}}),
        ),
        409,
        "cache_exists",
    );
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("overwrite")),
        "{e}"
    );
    assert_eq!(
        entry_named(addr, "base").expect("base")["id"],
        old_id,
        "a refused fork changed nothing"
    );

    // A refused overwrite leaves the old entry.
    refused(
        &fork(
            addr,
            &json!({"name": "base", "overwrite": true, "append": {"messages": [long('d', 1500)]}}),
        ),
        413,
        "cache_over_budget",
    );
    assert_eq!(entry_named(addr, "base").expect("base")["id"], old_id);
    refused(
        &fork(
            addr,
            &json!({"name": "base", "overwrite": true, "append": {"messages": [long('d', 20000)]}}),
        ),
        400,
        "cache_too_long",
    );
    assert_eq!(entry_named(addr, "base").expect("base")["id"], old_id);

    let second = ok(&fork(
        addr,
        &json!({"name": "base", "overwrite": true, "label": "v2",
                "append": {"messages": [long('e', 120)]}}),
    ));
    assert_ne!(second["id"], old_id, "{second}");
    let list = prompts(addr);
    assert_eq!(
        list.iter().filter(|e| e["name"] == "base").count(),
        1,
        "{list:?}"
    );
    let base = entry_named(addr, "base").expect("base");
    assert_eq!(base["label"], "v2", "{base}");
    assert_eq!(
        base["children"],
        json!([]),
        "the new entry has no children: {base}"
    );
    let c = entry_named(addr, "child").expect("the child");
    assert_eq!(c["parent"], "base", "{c}");
    assert_eq!(c["parent_alive"], false, "{c}");
    let v = ok(&item(addr, json!("child"), json!([user("go")])));
    assert!(
        timings(&v, "cache_n") >= child["tokens"].as_u64().expect("tokens"),
        "{v}"
    );
    // A child of the new base is a child of the new entry.
    ok(&fork(
        addr,
        &json!({"name": "child2", "from": "base", "append": {"messages": [assistant("ok"), user("z")]}}),
    ));
    assert_eq!(
        entry_named(addr, "base").expect("base")["children"],
        json!(["child2"])
    );
}

/// The access rules of `/cache/clear` hold for `/cache/fork`: a key of `inference` or `read` scope
/// is refused (403), no key is 401, `admin` works, and items by name need only `inference`; with no
/// key a request that carries the `Origin` of another site is refused (403 `cross_origin_write`)
/// and makes no entry, while a local origin and no origin pass. Mutants: the route out of
/// `writes_state`; `cache_write_gates` not called by the route.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_fork_route_has_the_clear_routes_access_rules() {
    let dir = crate::common::fresh_dir("fork-keys");
    let file = dir.join("keys");
    std::fs::write(
        &file,
        "sk-gen scope=inference\nsk-look scope=read\nsk-root\n",
    )
    .expect("keys");
    let mut keys = ApiKeys::default();
    keys.add("--api-key-file", &file.display().to_string())
        .unwrap_or_else(|e| panic!("keys: {e}"));
    let engine = MockEngine::new(16384).with_cache_ram(RAM);
    let addr = start_with(engine, 1, None, keys);
    let with = |key: Option<&str>, path: &str, body: &Value| {
        let bearer = key.map(|k| format!("Bearer {k}"));
        let headers: Vec<(&str, &str)> = bearer
            .iter()
            .map(|b| ("Authorization", b.as_str()))
            .collect();
        call_headers(addr, "POST", path, &headers, Some(&body.to_string()))
    };
    let body = json!({"name": "base", "append": {"messages": [user("keyed")]}});
    for key in ["sk-gen", "sk-look"] {
        let r = with(Some(key), "/cache/fork", &body);
        assert_eq!(r.status, 403, "{key}: {}", r.body);
    }
    let r = with(None, "/cache/fork", &body);
    assert_eq!(r.status, 401, "{}", r.body);
    assert!(
        prompts_keyed(addr).is_empty(),
        "a refused fork made an entry"
    );
    let r = with(Some("sk-root"), "/cache/fork", &body);
    assert_eq!(r.status, 200, "{}", r.body);
    let ask =
        json!({"messages": [user("item")], "cache": "base", "max_tokens": 2, "temperature": 0});
    let r = with(Some("sk-gen"), "/v1/chat/completions", &ask);
    assert_eq!(r.status, 200, "{}", r.body);
    let r = with(Some("sk-look"), "/v1/chat/completions", &ask);
    assert_eq!(r.status, 403, "{}", r.body);
    crate::common::drop_dir(&dir);

    // No keys: the Origin rule.
    let addr = start(MockEngine::new(16384).with_cache_ram(RAM), 1);
    let body = json!({"name": "base", "append": {"messages": [user("origin")]}});
    let origin = |o: &str| {
        call_headers(
            addr,
            "POST",
            "/cache/fork",
            &[("Origin", o)],
            Some(&body.to_string()),
        )
    };
    let r = origin("http://evil.example");
    assert_error_kind(&r, 403, "cross_origin_write");
    // The browser's preflight for the route is refused the same way, and a local page's is not.
    let preflight = |o: &str| {
        call_headers(
            addr,
            "OPTIONS",
            "/cache/fork",
            &[("Origin", o), ("Access-Control-Request-Method", "POST")],
            None,
        )
    };
    assert_eq!(preflight("http://evil.example").status, 403);
    assert_eq!(preflight("http://localhost:3000").status, 204);
    assert!(prompts(addr).is_empty(), "a refused fork made an entry");
    let r = origin("http://localhost:3000");
    assert_eq!(r.status, 200, "{}", r.body);
    clear(addr, &json!({"names": ["base"]}));
    assert_eq!(
        fork(addr, &body).status,
        200,
        "no Origin: a client on this machine"
    );
}

/// `GET /cache` as the admin key sees it.
fn prompts_keyed(addr: SocketAddr) -> Vec<Value> {
    let r = call_headers(
        addr,
        "GET",
        "/cache",
        &[("Authorization", "Bearer sk-root")],
        None,
    );
    r.json()["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .cloned()
        .collect()
}

fn assert_error_kind(r: &Reply, status: u16, kind: &str) {
    let _ = refused(r, status, kind);
}

/// An image in the prefix, on the mock's media path: the fork encodes it (one engine call that
/// carries the span), the entry keeps its media (the span's key), and an item by name or the whole
/// conversation with `require` restores the positions the image holds and makes no encoder call;
/// an image appended in a child fork is encoded in that fork alone. Mutants: the entry's media
/// dropped (the item cannot start from it and the prefix check refuses); the item's restore
/// re-encoding.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_an_image_in_the_prefix_is_encoded_once() {
    let (engine, rows) = MockEngine::new(16384).with_cache_ram(RAM).with_rows();
    let (engine, log) = engine.with_media();
    let engine = engine.with_media_delay(Duration::from_millis(30));
    let addr = start(engine, 1);
    let calls = || log.lock().expect("the media log").len();
    let png = |b64: &str| format!("data:image/png;base64,{b64}");
    let with_image = |text: &str, b64: &str| {
        json!({"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": png(b64)}},
            {"type": "text", "text": "what is it?"},
        ]})
    };
    let base = fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('i', 100)]}}),
    );
    let base = ok(&base);
    assert_eq!(calls(), 0, "a text prefix needs no encoder");
    let ex = ok(&fork(
        addr,
        &json!({"name": "ex", "from": "base",
                "append": {"messages": [assistant("fine"), with_image("look", PNG_A)]}}),
    ));
    assert_eq!(calls(), 1, "the fork encoded its image once");
    // The engine's time in the image call is the encoder's: the call's last id is stepped in the
    // same call, so the timer must cover that call too (a real engine read 0.0 before it did).
    assert!(
        ex["timings"]["encode_ms"].as_f64().expect("encode_ms") >= 30.0,
        "the image call took 30 ms in the engine: {ex}"
    );
    assert!(
        base["timings"]["encode_ms"].as_f64().expect("encode_ms") < 1.0,
        "a text prefix has no encoder time: {base}"
    );
    let tokens = ex["tokens"].as_u64().expect("tokens");
    assert!(
        tokens > base["tokens"].as_u64().expect("tokens") + 2,
        "the span is positions: {ex}"
    );
    let call = log.lock().expect("the media log")[0].clone();
    assert_eq!(call.spans.len(), 1, "{call:?}");
    assert_eq!(
        call.ids.len() as u64 + 1,
        ex["appended_tokens"].as_u64().expect("appended"),
        "the call carries only what the fork appends to its parent's positions: {call:?}"
    );
    assert_eq!(call.spans[0].len, 2, "{call:?}");

    // The slot holds something else: what follows must take the entry back, image and all.
    ok(&plain(addr, json!([long('z', 60)])));
    // And no unnamed copy of the fork's sequence stands in for it.
    clear(addr, &json!({"kind": "prompt"}));
    let before = rows_of(&rows);
    let ask = |cache: Value, messages: Value| {
        post(
            addr,
            "/v1/chat/completions",
            &json!({"messages": messages, "cache": cache, "max_tokens": 4, "temperature": 0}),
        )
    };
    for i in 0..3 {
        let v = ok(&ask(
            json!("ex"),
            json!([assistant("it is a flag"), user(&format!("next {i}"))]),
        ));
        assert!(timings(&v, "cache_n") >= tokens, "{v}");
    }
    assert_eq!(
        calls(),
        1,
        "the items restored the image's positions: no encoder call"
    );
    assert!(rows_of(&rows) - before < 3 * 60);

    // The whole conversation with the same image restores it as well.
    let whole = json!([
        long('i', 100),
        assistant("fine"),
        with_image("look", PNG_A),
        assistant("it is a flag"),
        user("whole"),
    ]);
    let v = ok(&ask(json!({"name": "ex", "require": true}), whole));
    assert!(timings(&v, "cache_n") >= tokens, "{v}");
    assert_eq!(calls(), 1, "no encoder call for the entry's image");

    // Another image in the same place is another prefix: refused by name, nothing encoded.
    let other = json!([
        long('i', 100),
        assistant("fine"),
        with_image("look", PNG_B),
        assistant("it is a flag"),
        user("whole"),
    ]);
    let r = ask(json!({"name": "ex", "require": true}), other);
    refused(&r, 409, "cache_miss");
    assert_eq!(calls(), 1, "a refused request encoded nothing");
    // A new image after the entry is encoded, and only it.
    let v = ok(&ask(
        json!("ex"),
        json!([assistant("a"), with_image("again", PNG_B)]),
    ));
    assert!(timings(&v, "cache_n") >= tokens, "{v}");
    assert_eq!(calls(), 2, "the item's own new image is one more call");
}

/// 2×1 PNGs of two colours: two images of one size.
const PNG_A: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGM4kWIERAAKxQK9KV6Y1QAAAABJRU5ErkJggg==";
const PNG_B: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGMwSjkBRAAIbQK9i80DoQAAAABJRU5ErkJggg==";

/// The cache field composes with what a request brings: `stream` (a stream that starts from the
/// entry, and a refusal before its first byte is a plain error answer, not an event), `tools`, a
/// `response_format` enum with `scores`, and a conversation of several choices. The rows the item
/// runs are its own whichever it carries.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_cache_field_composes_with_stream_tools_schemas_and_scores() {
    let (addr, rows) = counted(1);
    let schema = json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": ["A", "B", "C"]}},
        "required": ["label"]}}});
    let made = ok(&fork(
        addr,
        &json!({"name": "base", "tools": [a_tool()], "append": {"messages": [long('a', 200)]}}),
    ));
    let tokens = made["tokens"].as_u64().expect("tokens");
    let ask = |extra: Value| {
        let mut b = json!({"messages": [user("the item")], "cache": "base", "tools": [a_tool()],
                           "max_tokens": 24, "temperature": 0});
        b.as_object_mut()
            .expect("object")
            .extend(extra.as_object().expect("object").clone());
        post(addr, "/v1/chat/completions", &b)
    };
    // stream
    let before = rows_of(&rows);
    let r = ask(json!({"stream": true}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        r.body.contains("data: ") && r.body.contains("[DONE]"),
        "{}",
        r.body
    );
    assert!(
        rows_of(&rows) - before < 60,
        "the stream ran the item's rows"
    );
    // a refusal before the first byte is a plain error, not an event stream
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [user("x")], "cache": "base", "stream": true, "max_tokens": 4}),
    );
    assert_eq!(r.status, 409, "{}", r.body);
    assert_eq!(
        r.json()["error"]["type"],
        "cache_prefix_mismatch",
        "{}",
        r.body
    );
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [user("x")], "cache": "nope", "stream": true, "max_tokens": 4}),
    );
    assert_eq!(r.status, 404, "{}", r.body);
    // a schema and scores
    let before = rows_of(&rows);
    let r = ask(json!({"response_format": schema, "scores": true}));
    let v = ok(&r);
    let scores = &v["choices"][0]["scores"];
    assert_eq!(scores[0]["field"], "/label", "{v}");
    assert_eq!(
        scores[0]["options"].as_array().map(Vec::len),
        Some(3),
        "{v}"
    );
    assert!(timings(&v, "cache_n") >= tokens, "{v}");
    assert!(
        rows_of(&rows) - before < 60,
        "the schema item ran its own rows"
    );
    // the same item sent whole to the same server gives the same scores
    let whole = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [long('a', 200), user("the item")], "tools": [a_tool()],
                "max_tokens": 24, "temperature": 0, "response_format": schema, "scores": true}),
    );
    let w = ok(&whole);
    assert_eq!(w["choices"][0]["scores"], v["choices"][0]["scores"]);
    assert_eq!(
        w["choices"][0]["message"]["content"],
        v["choices"][0]["message"]["content"]
    );
    // n choices with a schema
    let r = ask(json!({"response_format": schema, "n": 2}));
    assert_eq!(ok(&r)["choices"].as_array().map(Vec::len), Some(2));
}

/// A fork whose parent the engine will not take back is refused by name and leaves nothing: for now
/// (503 `cache_unavailable`, `Retry-After`, the parent kept), for good (410 `cache_lost`, the parent
/// dropped), and in neither case an entry of the fork, a prompt row run, or a state in the slot.
/// Mutant: the check after the parent's restore removed (the fork would run its parent's whole
/// prompt and make a child of a prefill the user did not ask for).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_fork_whose_parent_is_refused_leaves_nothing() {
    use serve::mock::{RESUME_FINAL, RESUME_LATER, RESUME_OK};
    let (engine, rows) = MockEngine::new(16384).with_cache_ram(RAM).with_rows();
    let (engine, refusal) = engine.with_refused_resumes();
    let addr = start(engine, 1);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
    ));
    ok(&plain(addr, json!([long('z', 50)])));
    let before = rows_of(&rows);
    let child = json!({"name": "child", "from": "base", "append": {"messages": [assistant("ok"), user("x")]}});

    refusal.store(RESUME_LATER, Ordering::SeqCst);
    let r = fork(addr, &child);
    refused(&r, 503, "cache_unavailable");
    assert!(r.header("Retry-After").is_some(), "{}", r.head);
    assert_eq!(rows_of(&rows), before);
    assert!(entry_named(addr, "child").is_none());
    assert!(entry_named(addr, "base").is_some(), "kept");

    refusal.store(RESUME_FINAL, Ordering::SeqCst);
    let r = fork(addr, &child);
    refused(&r, 410, "cache_lost");
    assert_eq!(rows_of(&rows), before);
    assert!(entry_named(addr, "child").is_none());
    assert!(entry_named(addr, "base").is_none(), "dropped for good");
    let listing = get(addr, "/cache").json();
    let slot0 = listing["entries"]
        .as_array()
        .and_then(|l| l.iter().find(|e| e["id"] == "s0"))
        .expect("slot 0");
    assert_eq!(slot0["tokens"], 0, "no half state in the slot: {slot0}");

    refusal.store(RESUME_OK, Ordering::SeqCst);
    refused(&fork(addr, &child), 404, "cache_not_found");
}
