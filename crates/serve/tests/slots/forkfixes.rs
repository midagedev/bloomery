//! Gate: the findings of the review of the fork commit, each as a request over HTTP. A fork from a slot
//! whose prompt end and tail pass the context is a named 400 and the server lives; a load that replaces a
//! name by its other case is admitted as the same case is (the file's own case rule is a unit test of the
//! container, `names_that_differ_in_case_only_are_one_name_in_a_file`); the Anthropic route refuses
//! `system` beside `cache`; a request's `cache` key is read as a key whatever its spelling in the JSON;
//! `GET /cache` lists a fork's `appended_tokens` as the fork answered it; a file whose parent links make a
//! loop is refused by name; a load says whether it linked each parent; a conversation past the one bound a
//! file holds is refused at fork time; `cache_prompt: false` is named as the reason a named cache did not
//! come back.

use std::io::{Read as _, Write as _};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use serde_json::{Value, json};
use serve::cachefile::{
    Build, CacheRoot, EntryKind, EntrySpec, ForkRecord, Messages, Parent, SaveOptions,
};
use serve::media::Held;
use serve::{FileHooks, MockEngine, SlotConfig};

use super::config;
use super::fork::{
    RAM, assistant, entry, fork, item, long, ok, plain, prompts, refused, rows_of, user,
};
use crate::common::{call, drop_dir, fresh_dir, get, post};

/// A server of one slot on `engine`, its cache folder `dir` if any.
fn serve_on(engine: MockEngine, dir: Option<&Path>) -> SocketAddr {
    serve::Server::bind_with(
        "127.0.0.1:0",
        Box::new(engine),
        config(dir),
        SlotConfig {
            parallel: 1,
            ..SlotConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("bind: {e}"))
    .spawn()
    .expect("spawn")
}

/// A server of one slot whose context is `ctx` and cache `ram` bytes, its prompt rows counted.
fn start(
    ctx: usize,
    ram: u64,
    dir: Option<&Path>,
) -> (SocketAddr, Arc<std::sync::atomic::AtomicUsize>) {
    let (engine, rows) = MockEngine::new(ctx).with_cache_ram(ram).with_rows();
    (serve_on(engine, dir), rows)
}

/// The state bytes and ids of the one entry of the file `file` (saved by a server).
fn entry_of(dir: &Path, file: &str) -> (Held, Vec<u8>) {
    let root = CacheRoot::new(dir).expect("root");
    let mut cf = root.open(&format!("{file}.bcache")).expect("open");
    let mut r = cf.entry(0).expect("entry 0");
    let held = r.read_held(4096).expect("held");
    let n = r.remaining();
    let mut bytes = Vec::new();
    (&mut r).take(n).read_to_end(&mut bytes).expect("state");
    (held, bytes)
}

/// A file `file` of entries named `names`, each with the ids and state `held` and `bytes` and the parent
/// (`name`, `digest`) it is given; returns each entry's digest. Entries with equal ids and bytes have equal
/// digests, which is how a crafted parent names the entry it means.
fn craft(
    dir: &Path,
    file: &str,
    held: &Held,
    bytes: &[u8],
    names: &[(&str, Option<(&str, String)>)],
) -> Vec<String> {
    let root = CacheRoot::new(dir).expect("root");
    let mut w = root
        .create(
            file,
            &SaveOptions::new(1 << 20),
            MockEngine::new(4096).own_identity(),
            Build {
                version: "test".to_owned(),
                git: "test".to_owned(),
            },
        )
        .expect("create");
    let mut digests = Vec::new();
    for (name, parent) in names {
        let mut spec = EntrySpec::new(EntryKind::Prompt);
        spec.name = Some((*name).to_owned());
        spec.pinned = true;
        if let Some((pn, pd)) = parent {
            spec.parent = Some(Parent {
                name: (*pn).to_owned(),
                digest: pd.clone(),
            });
        }
        spec.messages =
            Some(Messages::from_json(r#"[{"role":"user","content":"x"}]"#).expect("messages"));
        spec.fork = Some(ForkRecord {
            label: None,
            appended: 1,
            render: None,
        });
        let mut ew = w.begin_entry(spec, held).expect("entry");
        ew.write_all(bytes).expect("state");
        w = ew.finish().expect("finish entry");
        digests.push(w.last_digest().expect("digest").to_owned());
    }
    w.finish().expect("finish");
    digests
}

/// The ids and state of a fork of one long message, saved to a file and read back: what `craft` writes.
fn one_entry(dir: &Path) -> (Held, Vec<u8>) {
    let (addr, _) = start(4096, RAM, Some(dir));
    ok(&fork(
        addr,
        &json!({"name": "work", "append": {"messages": [long('a', 200)]}}),
    ));
    let r = post(
        addr,
        "/cache/save",
        &json!({"file": "src", "names": ["work"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    entry_of(dir, "src")
}

/// The unpinned and named prompt entries' names of `GET /cache`.
fn names(addr: SocketAddr) -> Vec<String> {
    prompts(addr)
        .iter()
        .filter_map(|e| e["name"].as_str().map(str::to_owned))
        .collect()
}

/// A fork from a slot's prompt end whose tail passes the context with it is a 400 `cache_too_long` that
/// names the whole (the tail alone fits, the context holds neither), the engine is not asked for a row, the
/// server lives (`/health` 200, a plain request answers), and the cache and the slot are as they were; the
/// same fork with a tail that fits is made. Before the fix the tail alone was checked, the engine met the
/// context in the middle of the fork's prompt and the server ended on the engine's error. Mutant: the check
/// of the whole out of `Slot::fork`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_fork_from_a_slot_past_the_context_is_refused_and_the_server_lives() {
    let (addr, rows) = start(2048, RAM, None);
    ok(&plain(addr, json!([long('a', 1200)])));
    let before = rows_of(&rows);
    let r = fork(
        addr,
        &json!({"name": "x", "from": {"slot": 0}, "append": {"prompt": "b".repeat(1000)}}),
    );
    let e = refused(&r, 400, "cache_too_long");
    assert_eq!(e["ctx_max"], 2048, "{e}");
    assert!(
        e["tokens"].as_u64().is_some_and(|t| t >= 2048),
        "it names the whole, the parent's positions with the tail: {e}"
    );
    assert!(
        e["parent_tokens"].as_u64().is_some_and(|t| t > 1000),
        "the slot's own prompt end is the parent: {e}"
    );
    assert_eq!(rows_of(&rows), before, "refused before the engine moved");
    assert_eq!(get(addr, "/health").status, 200, "the server lives");
    assert!(
        names(addr).is_empty(),
        "nothing was kept: {:?}",
        names(addr)
    );
    ok(&plain(addr, json!([long('c', 10)])));
    // A tail that fits, on a slot that still holds a prompt: made.
    ok(&plain(addr, json!([long('a', 1200)])));
    ok(&fork(
        addr,
        &json!({"name": "y", "from": {"slot": 0}, "append": {"prompt": "b".repeat(200)}}),
    ));
    assert_eq!(names(addr), ["y"]);
}

/// A load with `overwrite` of "base" over a pinned "Base" is admitted, as the same case is, when the cache's
/// budget holds one of the two: the replaced name's bytes are not counted twice. Mutant: `pinned_bytes_but`
/// comparing names exactly (a 413 `cache_over_budget` for a load that replaces what it would not fit beside).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_load_with_overwrite_replaces_a_name_that_differs_in_case_near_the_budget() {
    let dir = fresh_dir("forkfixes-casebudget");
    let (held, bytes) = one_entry(&dir);
    craft(&dir, "lower", &held, &bytes, &[("base", None)]);
    craft(&dir, "same", &held, &bytes, &[("Base", None)]);
    // The budget holds one such state (824 bytes of the mock's) and not two.
    let (addr, _) = start(4096, 1000, Some(&dir));
    ok(&fork(
        addr,
        &json!({"name": "Base", "append": {"messages": [long('a', 200)]}}),
    ));
    let control = post(
        addr,
        "/cache/load",
        &json!({"file": "same", "overwrite": true}),
    );
    assert_eq!(control.status, 200, "same case: {}", control.body);
    let r = post(
        addr,
        "/cache/load",
        &json!({"file": "lower", "overwrite": true}),
    );
    assert_eq!(r.status, 200, "the other case: {}", r.body);
    assert_eq!(names(addr), ["base"], "the name was replaced, not added");
    drop_dir(&dir);
}

/// `system` beside `cache` on the Anthropic route is a 400 `cache_system_unsupported` that names `system` and
/// says the cache holds the system prompt already; the same request without `system` is served. Before, the
/// system prompt became message 0 and the entry's prefix mismatched in a 409 that named no cause. Mutant: the
/// refusal removed.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_anthropic_route_refuses_system_beside_cache_by_name() {
    let (addr, rows) = start(16384, RAM, None);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [
            {"role": "system", "content": "be brief"}, long('a', 100)]}}),
    ));
    let msg = |system: Option<&str>| {
        let mut body = json!({"model": "m", "max_tokens": 4, "temperature": 0, "cache": "base",
            "messages": [{"role": "user", "content": "go"}]});
        if let Some(s) = system {
            body["system"] = json!(s);
        }
        post(addr, "/v1/messages", &body)
    };
    let before = rows_of(&rows);
    let r = msg(Some("be brief"));
    assert_eq!(r.status, 400, "{}", r.body);
    let v = r.json();
    assert_eq!(v["type"], "error", "{v}");
    assert_eq!(v["error"]["type"], "cache_system_unsupported", "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("system prompt")),
        "{v}"
    );
    assert_eq!(rows_of(&rows), before, "refused before a row ran");
    // Without `system` the request is the item the cache expects (the cache holds its own system message).
    let r = msg(None);
    assert_ne!(r.json()["error"]["type"], "cache_system_unsupported");
}

/// The `cache` key of a request body is read as a key: written with an escape (`"cache"`) it is the
/// same key as plain, so a route that refuses `cache` refuses it in both spellings, with the same answer.
/// Before, the route's refusal looked for the quoted word in the raw text, and the escaped spelling went
/// through as no cache at all (a full prefill, 200). Mutant: the substring pre-check back.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_an_escaped_cache_key_is_the_cache_key() {
    let (addr, _) = start(4096, RAM, None);
    let plain_key = r#"{"prompt":"hello","n_predict":2,"temperature":0,"cache":{"name":"nope"}}"#;
    let escaped = format!(
        r#"{{"prompt":"hello","n_predict":2,"temperature":0,"c{}che":{{"name":"nope"}}}}"#,
        "\\u0061"
    );
    assert!(!escaped.contains("\"cache\""), "the fixture's spelling");
    let a = call(addr, "POST", "/completion", Some(plain_key));
    let b = call(addr, "POST", "/completion", Some(&escaped));
    assert_ne!(a.status, 200, "the route refuses `cache`: {}", a.body);
    assert_eq!(
        (a.status, a.json()["error"]["type"].clone()),
        (b.status, b.json()["error"]["type"].clone()),
        "the escaped key is refused as the plain one is: {} | {}",
        a.body,
        b.body
    );
}

/// `GET /cache` lists a fork's `appended_tokens` as the fork's answer gave them: for a fork from a slot the
/// positions after the slot's prompt end (0 for none, the tail's for an appended prompt), not the whole.
/// Mutant: the listing's value read from the fork's tokens.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_forks_listing_says_the_appended_tokens_its_answer_said() {
    let (addr, _) = start(4096, RAM, None);
    ok(&plain(
        addr,
        json!([long('s', 200), assistant("ok"), long('t', 5)]),
    ));
    let a = ok(&fork(addr, &json!({"name": "live", "from": {"slot": 0}})));
    let b = ok(&fork(
        addr,
        &json!({"name": "live+", "from": {"slot": 0}, "append": {"prompt": " and more"}}),
    ));
    assert_eq!(a["appended_tokens"], 0, "{a}");
    assert!(b["appended_tokens"].as_u64() > Some(0), "{b}");
    let listing = get(addr, "/cache").json();
    for (name, made) in [("live", &a), ("live+", &b)] {
        assert_eq!(
            entry(&listing, name)["appended_tokens"],
            made["appended_tokens"],
            "{name}: {listing}"
        );
        assert_eq!(entry(&listing, name)["tokens"], made["tokens"], "{listing}");
    }
}

/// A file whose entry names itself as its parent, or two entries naming each other, is refused by name (422
/// `cache_parent_cycle`) before the engine reads a byte, and nothing is loaded; a file whose parent is
/// another entry is loaded. Before, such a file loaded, and a later save of it had a loop to walk. Mutant:
/// `check_parents` out of `check_entries`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_file_whose_parent_links_make_a_loop_is_refused_by_name() {
    let dir = fresh_dir("forkfixes-cycle");
    let (held, bytes) = one_entry(&dir);
    // The digest an entry with these ids and this state has: any entry of them has it.
    let own = craft(&dir, "probe", &held, &bytes, &[("A", None)])[0].clone();
    craft(
        &dir,
        "selfp",
        &held,
        &bytes,
        &[("A", Some(("A", own.clone())))],
    );
    craft(
        &dir,
        "pair",
        &held,
        &bytes,
        &[
            ("P", Some(("Q", own.clone()))),
            ("Q", Some(("P", own.clone()))),
        ],
    );
    craft(
        &dir,
        "chain",
        &held,
        &bytes,
        &[("R", None), ("S", Some(("R", own)))],
    );
    for file in ["selfp", "pair"] {
        let hooks = FileHooks::new();
        let engine = MockEngine::new(4096)
            .with_cache_ram(RAM)
            .with_file_hooks(Arc::clone(&hooks));
        let addr = serve_on(engine, Some(&dir));
        let r = post(addr, "/cache/load", &json!({"file": file}));
        refused(&r, 422, "cache_parent_cycle");
        assert_eq!(hooks.read_calls.load(SeqCst), 0, "{file}: no byte read");
        assert!(names(addr).is_empty(), "{file}: nothing loaded");
    }
    let (addr, _) = start(4096, RAM, Some(&dir));
    let r = post(addr, "/cache/load", &json!({"file": "chain"}));
    assert_eq!(r.status, 200, "{}", r.body);
    drop_dir(&dir);
}

/// A load's answer says, for each entry that names a parent, which parent and whether the load linked it
/// (`parent`, `parent_alive`): linked when the parent came with it, not when only the child was loaded.
/// Before, the answer carried neither, and a child that lost its parent was told by the listing alone.
/// Mutant: the result of `link_filed_parent` dropped (as it was).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_load_says_whether_each_parent_was_linked() {
    let dir = fresh_dir("forkfixes-link");
    let (addr, _) = start(16384, RAM, Some(&dir));
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 300)]}}),
    ));
    ok(&fork(
        addr,
        &json!({"name": "base+ex", "from": "base",
                "append": {"messages": [assistant("ok"), long('b', 150)]}}),
    ));
    let r = post(
        addr,
        "/cache/save",
        &json!({"file": "tree", "names": ["base", "base+ex"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let by_name = |v: &Value, name: &str| -> Value {
        v["loaded"]
            .as_array()
            .and_then(|a| a.iter().find(|e| e["name"] == name))
            .cloned()
            .unwrap_or_else(|| panic!("{name} not in {v}"))
    };
    let (both, _) = start(16384, RAM, Some(&dir));
    let r = post(both, "/cache/load", &json!({"file": "tree"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(by_name(&v, "base+ex")["parent"], "base", "{v}");
    assert_eq!(by_name(&v, "base+ex")["parent_alive"], true, "{v}");
    assert_eq!(by_name(&v, "base")["parent"], Value::Null, "{v}");
    let (alone, _) = start(16384, RAM, Some(&dir));
    let r = post(
        alone,
        "/cache/load",
        &json!({"file": "tree", "names": ["base+ex"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(by_name(&v, "base+ex")["parent"], "base", "{v}");
    assert_eq!(
        by_name(&v, "base+ex")["parent_alive"],
        false,
        "the parent was not loaded: {v}"
    );
    drop_dir(&dir);
}

/// A conversation past the one bound a cache file holds for an entry (4 MiB of JSON) is refused when the
/// fork is asked (413 `cache_messages_too_large`, with the bytes and the limit), before the prompt is
/// rendered or a row run, so no cache is made that no save could write. A conversation just under it is
/// not refused by the bound. Before, the fork's own bound was 64 MiB and the save refused what the fork had
/// made. Mutant: the fork's bound back at 64 MiB.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_forks_conversation_is_bounded_by_what_a_file_holds() {
    let (addr, rows) = start(16384, RAM, None);
    let before = rows_of(&rows);
    let big = json!({"role": "user", "content": "x".repeat(5 << 20)});
    let r = fork(addr, &json!({"name": "big", "append": {"messages": [big]}}));
    let e = refused(&r, 413, "cache_messages_too_large");
    assert_eq!(e["limit_bytes"], 4 << 20, "{e}");
    assert!(e["bytes"].as_u64() > Some(4 << 20), "{e}");
    assert_eq!(rows_of(&rows), before, "refused before a row ran");
    assert!(names(addr).is_empty());
}

/// A request that names a cache and sets `cache_prompt` to false, which turns the reuse of cached rows
/// off, is a 409 `cache_miss` whose message says that `cache_prompt` is the reason and that a request that
/// names a cache leaves it unset; with the field unset the same request is served. Before, the message was
/// the plain "kept 0 of N positions", which blames nothing. Mutant: the message without the reason.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_prompt_false_is_named_as_why_a_named_cache_did_not_come_back() {
    let (addr, rows) = start(16384, RAM, None);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 100)]}}),
    ));
    // The slot holds the fork's rows; another request cuts them, so the cache has to be restored.
    ok(&plain(addr, json!([long('z', 50)])));
    let before = rows_of(&rows);
    let r = post(
        addr,
        "/v1/chat/completions",
        &json!({"messages": [user("go")], "cache": "base", "cache_prompt": false,
                "max_tokens": 2, "temperature": 0}),
    );
    let e = refused(&r, 409, "cache_miss");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("cache_prompt")),
        "the message names cache_prompt: {e}"
    );
    assert_eq!(rows_of(&rows), before, "a miss runs no prompt row");
    ok(&item(addr, json!("base"), json!([user("go")])));
}

/// The end state of a request that started from a named cache is not copied (its rows are the item's), and
/// a plain request that takes the same slot next is judged by its own end, not by the named one's flag:
/// its end is copied when another request cuts it. Mutant: `set_from_named` called for a request that
/// names a cache alone, so the flag of the one before stays for a plain request (the state it leaves is
/// never copied).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_plain_request_after_a_named_one_is_judged_by_its_own_end() {
    let (addr, _) = start(16384, RAM, None);
    ok(&fork(
        addr,
        &json!({"name": "base", "append": {"messages": [long('a', 200)]}}),
    ));
    ok(&item(addr, json!("base"), json!([user("one")])));
    // A plain request over the same prefix, whose end the cache has no state of: then a cut.
    ok(&plain(addr, json!([long('a', 200), user("plain")])));
    ok(&plain(addr, json!([long('z', 50)])));
    let unpinned = prompts(addr).iter().filter(|e| e["pinned"] != true).count();
    assert_eq!(unpinned, 1, "the plain request's end was copied");
}
