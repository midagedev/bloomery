//! Gate: what a fork made survives `POST /cache/save` and `POST /cache/load`. A named cache is saved to a
//! file, a NEW server (a new process state: its own engine and an empty prompt cache) loads it, and the entry
//! is the one the fork made: pinned, with its name, label, parent, `appended_tokens` and conversation, so
//! that a request that names it by the `cache` field starts from its positions and answers as the same
//! request answered before the save. A child loaded without its parent lists the parent as gone and still
//! serves; the parent link is made by the parent's digest, not its name alone.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::SeqCst;

use serde_json::{Value, json};
use serve::{FileHooks, MockEngine, SlotConfig};

use super::config;
use super::fork::{
    RAM, answer_of, assistant, clear, entry, fork, item, long, ok, prompts, refused, rows_of,
    timings, user,
};
use crate::common::{Reply, drop_dir, fresh_dir, get, post};

/// A server of one slot whose cache folder is `dir`, its prompt rows counted. Two servers over one folder
/// share nothing else: each has its own engine and its own prompt cache.
fn start(dir: &Path) -> (SocketAddr, Arc<AtomicUsize>) {
    start_with(dir, Some(RAM))
}

/// [`start`] with a prompt cache of `ram` bytes, or none.
fn start_with(dir: &Path, ram: Option<u64>) -> (SocketAddr, Arc<AtomicUsize>) {
    let engine = MockEngine::new(16384);
    let (engine, rows) = match ram {
        Some(ram) => engine.with_cache_ram(ram).with_rows(),
        None => engine.with_rows(),
    };
    (serve_on(dir, engine), rows)
}

/// A server of one slot on `engine` whose cache folder is `dir`.
fn serve_on(dir: &Path, engine: MockEngine) -> SocketAddr {
    serve::Server::bind_with(
        "127.0.0.1:0",
        Box::new(engine),
        config(Some(dir)),
        SlotConfig {
            parallel: 1,
            ..SlotConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("bind: {e}"))
    .spawn()
    .expect("spawn")
}

fn load(addr: SocketAddr, body: &Value) -> Reply {
    post(addr, "/cache/load", body)
}

/// The two forks of the gates below, made on `addr`: `base` (a long instruction, labelled `rules`) and
/// `base+ex` from it (an example, labelled `examples`); returns the tokens of each.
fn make_tree(addr: SocketAddr) -> (u64, u64) {
    let base = ok(&fork(
        addr,
        &json!({"name": "base", "label": "rules", "append": {"messages": [long('a', 300)]}}),
    ));
    let ex = ok(&fork(
        addr,
        &json!({
            "name": "base+ex", "from": "base", "label": "examples",
            "append": {"messages": [assistant("ok"), long('b', 150)]},
        }),
    ));
    (
        base["tokens"].as_u64().expect("tokens"),
        ex["tokens"].as_u64().expect("tokens"),
    )
}

/// The item the gates send: it follows the example, which the cache's conversation ends with.
fn tail() -> Value {
    json!([assistant("ok"), user("the item")])
}

fn save_tree(addr: SocketAddr, file: &str) {
    let r = post(
        addr,
        "/cache/save",
        &json!({"file": file, "names": ["base", "base+ex"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["entries"].as_array().map(Vec::len), Some(2));
}

/// Fork `base` and `base+ex`, save both to one file, load them in a new server: both are pinned (a
/// `{"all": true}` clear leaves them), `base+ex` lists its parent alive with its label, `appended_tokens`
/// and conversation size as the fork made them, and an item that names it (item-only form and the whole
/// conversation with `require`) answers with `cache_n` the entry's tokens and the answer of the same item
/// before the save, running the item's rows alone. Mutants: the load drops `pinned` (the entries are not
/// pinned and the clear drops them); the load drops `parent` (the child lists none); the load drops the
/// conversation (the item-only form is `cache_no_messages`).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_forked_cache_saved_and_loaded_is_the_cache_the_fork_made() {
    let dir = fresh_dir("forkfile-round-trip");
    let (first, _) = start(&dir);
    let (base_tokens, tokens) = make_tree(first);
    let want = ok(&item(first, json!("base+ex"), tail()));
    assert_eq!(timings(&want, "cache_n"), tokens, "{want}");
    let made = entry(&get(first, "/cache").json(), "base+ex").clone();
    save_tree(first, "tree");

    let (second, rows) = start(&dir);
    assert!(prompts(second).is_empty(), "a new server holds no prompt");
    let r = load(second, &json!({"file": "tree"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let loaded = r.json();
    assert_eq!(
        loaded["loaded"].as_array().map(Vec::len),
        Some(2),
        "{loaded}"
    );
    assert_eq!(
        loaded["messages_dropped"], 0,
        "the conversations a fork made are kept: {loaded}"
    );

    let listing = get(second, "/cache").json();
    for name in ["base", "base+ex"] {
        assert_eq!(entry(&listing, name)["pinned"], true, "{name}: {listing}");
    }
    let (base, ex) = (entry(&listing, "base"), entry(&listing, "base+ex"));
    assert_eq!(ex["parent"], "base", "{listing}");
    assert_eq!(
        ex["parent_alive"], true,
        "the parent was loaded with it: {listing}"
    );
    assert_eq!(base["children"], json!(["base+ex"]), "{listing}");
    assert_eq!(base["parent_alive"], Value::Null, "{listing}");
    for key in [
        "label",
        "appended_tokens",
        "message_count",
        "messages_bytes",
    ] {
        assert_eq!(ex[key], made[key], "{key} as the fork made it: {listing}");
    }
    assert_eq!(ex["label"], "examples", "{listing}");
    assert_eq!(ex["tokens"], tokens, "{listing}");
    assert_eq!(base["tokens"], base_tokens, "{listing}");
    assert_eq!(base["label"], "rules", "{listing}");

    // Pinned: what clears the unpinned states leaves both.
    let cleared = clear(second, &json!({"all": true})).json();
    assert_eq!(cleared["left_pinned"], 2, "{cleared}");

    let before = rows_of(&rows);
    let got = ok(&item(second, json!("base+ex"), tail()));
    assert_eq!(timings(&got, "cache_n"), tokens, "{got}");
    assert_eq!(
        answer_of(&got),
        answer_of(&want),
        "the answer of the unsaved run"
    );
    assert_eq!(
        timings(&got, "prompt_n") as usize,
        rows_of(&rows) - before + 1,
        "the item's own rows alone: {got}"
    );
    // The whole conversation, with `require`: the same answer from the same positions.
    let mut whole = vec![long('a', 300), assistant("ok"), long('b', 150)];
    whole.extend(tail().as_array().expect("tail").clone());
    let required = ok(&post(
        second,
        "/v1/chat/completions",
        &json!({
            "messages": whole, "cache": {"name": "base+ex", "require": true},
            "max_tokens": 4, "temperature": 0,
        }),
    ));
    assert!(timings(&required, "cache_n") >= tokens, "{required}");
    assert_eq!(answer_of(&required), answer_of(&want));
    drop_dir(&dir);
}

/// A child loaded without its parent lists the parent by name and says it is gone (`parent_alive`
/// `false`), and still serves its own state and conversation. The parent loaded after it does not make it
/// alive (the link is made as the child arrives); a child loaded after its parent, in another call, is
/// linked to it, because the file names the parent by its digest and the cache knows the digest of the
/// entry it loaded. Mutants: the load links a parent by name alone (the replaced parent is taken for the
/// one the child was made from); the load drops the parent (`parent` null).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_child_loaded_alone_lists_its_parent_gone_and_a_later_load_links_it() {
    let dir = fresh_dir("forkfile-child");
    let (first, _) = start(&dir);
    let (_, tokens) = make_tree(first);
    save_tree(first, "tree");

    let (second, _) = start(&dir);
    let r = load(second, &json!({"file": "tree", "names": ["base+ex"]}));
    assert_eq!(r.status, 200, "{}", r.body);
    let listing = get(second, "/cache").json();
    let ex = entry(&listing, "base+ex");
    assert_eq!(ex["parent"], "base", "the parent's name is kept: {listing}");
    assert_eq!(
        ex["parent_alive"], false,
        "only the child is held: {listing}"
    );
    assert_eq!(ex["pinned"], true, "{listing}");
    let v = ok(&item(second, json!("base+ex"), tail()));
    assert_eq!(timings(&v, "cache_n"), tokens, "it serves alone: {v}");

    // The parent, loaded after: the child's link was not made, and stays gone.
    let r = load(second, &json!({"file": "tree", "names": ["base"]}));
    assert_eq!(r.status, 200, "{}", r.body);
    let listing = get(second, "/cache").json();
    assert_eq!(
        entry(&listing, "base+ex")["parent_alive"],
        false,
        "{listing}"
    );
    assert_eq!(entry(&listing, "base")["children"], json!([]), "{listing}");

    // Cleared and loaded again with its parent held: linked, by the digest the file names.
    clear(second, &json!({"names": ["base+ex"]}));
    let r = load(second, &json!({"file": "tree", "names": ["base+ex"]}));
    assert_eq!(r.status, 200, "{}", r.body);
    let listing = get(second, "/cache").json();
    assert_eq!(
        entry(&listing, "base+ex")["parent_alive"],
        true,
        "{listing}"
    );
    assert_eq!(
        entry(&listing, "base")["children"],
        json!(["base+ex"]),
        "{listing}"
    );

    // Another entry of the parent's name is not the parent the child was made from.
    let (third, _) = start(&dir);
    ok(&fork(
        third,
        &json!({"name": "base", "append": {"messages": [long('z', 200)]}}),
    ));
    let r = load(third, &json!({"file": "tree", "names": ["base+ex"]}));
    assert_eq!(r.status, 200, "{}", r.body);
    let listing = get(third, "/cache").json();
    assert_eq!(
        entry(&listing, "base+ex")["parent_alive"],
        false,
        "a base the file did not make: {listing}"
    );
    drop_dir(&dir);
}

/// A cache no conversation made (a raw prompt) is saved without one, and its load counts none as dropped:
/// it is pinned and named all the same. (The container's 4 MiB for one entry's conversation is the unit
/// tests': the mock's byte vocabulary cannot make a conversation that long inside its context.)
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_raw_prompt_cache_is_saved_and_loaded_with_no_conversation() {
    let dir = fresh_dir("forkfile-raw");
    let (first, _) = start(&dir);
    ok(&fork(
        first,
        &json!({"name": "raw", "append": {"prompt": "just a raw prompt"}}),
    ));
    let r = post(
        first,
        "/cache/save",
        &json!({"file": "raw", "names": ["raw"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let (second, _) = start(&dir);
    let r = load(second, &json!({"file": "raw"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["messages_dropped"], 0, "{}", r.body);
    let listing = get(second, "/cache").json();
    assert_eq!(entry(&listing, "raw")["pinned"], true, "{listing}");
    assert_eq!(entry(&listing, "raw")["message_count"], Value::Null);
    // Messages cannot follow it, as before the save.
    refused(
        &item(second, json!("raw"), json!([user("x")])),
        409,
        "cache_no_messages",
    );
    drop_dir(&dir);
}

/// The fork table of `docs/serving.md` (the one headed `| code | status |`): each code, back-ticked in the
/// first column (a row may name two), with the statuses its rows give.
fn documented_fork_codes() -> BTreeMap<String, BTreeSet<u16>> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/serving.md"
    ))
    .expect("docs/serving.md");
    let rows = text
        .lines()
        .skip_while(|l| !l.starts_with("| code | status |"))
        .take_while(|l| l.starts_with('|'))
        .skip(2);
    let mut codes: BTreeMap<String, BTreeSet<u16>> = BTreeMap::default();
    for row in rows {
        let mut cols = row.split('|').skip(1);
        let (first, status) = (cols.next().expect("codes"), cols.next().expect("status"));
        let status: u16 = status
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("a status in {row}"));
        for word in first.split('`').skip(1).step_by(2) {
            codes.entry(word.to_owned()).or_default().insert(status);
        }
    }
    assert!(!codes.is_empty(), "no fork table in docs/serving.md");
    codes
}

/// The fork rows of the refusal table are what the routes answer. Each row of the table is one of three: a
/// refusal this gate drives over HTTP (its status is one the row gives, and the row is reached), one that
/// a gate of `fork.rs` asserts with the same status (the source of that file has `refused(.., <status>,
/// "<code>")`, so a row whose status the table changes fails here until the gate does too), or one no gate
/// reaches over HTTP ([`NOT_OVER_HTTP`]: each needs what the mock cannot give). Every refusal this gate
/// sees is a row. Mutants: a driven row removed from the table (`cache_exists`); a status changed in a
/// row (`cache_lost` 410 as 409).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_fork_refusal_table_is_what_the_routes_answer() {
    /// The rows no gate reaches over HTTP, with what each needs: `cache_busy` 30 s of held slots,
    /// `cache_slot_unavailable` an engine that keeps none of a slot's prompt, or one that keeps less and an
    /// image in the positions it would feed again (the mock keeps every position),
    /// `cache_fork_cancelled` a client that leaves while the fork's prompt runs (a closed non-streaming
    /// connection is a FIN the server does not read as gone, and no one reads the answer anyway). The unit
    /// tests of `fork.rs` and `forkjob.rs` hold their codes. (A conversation past `cache_messages_too_large`
    /// is reachable: the fork's bound is the 4 MiB a file holds, under the body bound.)
    const NOT_OVER_HTTP: [&str; 3] = [
        "cache_busy",
        "cache_fork_cancelled",
        "cache_slot_unavailable",
    ];
    let dir = fresh_dir("forkfile-table");
    let documented = documented_fork_codes();
    let mut seen: BTreeSet<(u16, String)> = BTreeSet::new();
    let mut note = |r: &Reply| {
        let e = r.json()["error"].clone();
        let kind = e["type"]
            .as_str()
            .unwrap_or_else(|| panic!("an error type: {} {}", r.status, r.body))
            .to_owned();
        seen.insert((r.status, kind));
    };
    let m = |t: &str| json!({"messages": [user(t)]});
    let (addr, _) = start(&dir);
    note(&fork(addr, &json!({"name": "", "append": m("x")})));
    ok(&fork(addr, &json!({"name": "base", "append": m("a base")})));
    note(&fork(addr, &json!({"name": "base", "append": m("again")})));
    note(&fork(
        addr,
        &json!({"name": "n", "from": "ghost", "append": m("x")}),
    ));
    // A slot that holds nothing: a server of its own, since the forks above left their prompts in the slot.
    let (empty, _) = start(&dir);
    note(&fork(empty, &json!({"name": "n", "from": {"slot": 0}})));
    note(&fork(
        addr,
        &json!({"name": "big", "from": "base", "append": {"messages": [assistant("ok"), long('q', 20000)]}}),
    ));
    note(&fork(
        addr,
        &json!({"name": "huge", "append": {"messages": [long('q', 5 << 20)]}}),
    ));
    note(&post(
        addr,
        "/v1/messages",
        &json!({"model": "m", "max_tokens": 2, "cache": "base", "system": "s",
                "messages": [{"role": "user", "content": "go"}]}),
    ));
    ok(&fork(
        addr,
        &json!({"name": "raw", "append": {"prompt": "just a raw prompt"}}),
    ));
    note(&item(addr, json!("raw"), json!([user("x")])));
    note(&post(
        addr,
        "/completion",
        &json!({"prompt": "abc", "cache": "base", "n_predict": 2}),
    ));
    let (small, _) = start_with(&dir, Some(3000));
    note(&fork(
        small,
        &json!({"name": "big", "append": {"messages": [long('b', 900)]}}),
    ));
    let (none, _) = start_with(&dir, None);
    note(&fork(none, &json!({"name": "n", "append": m("x")})));

    for (status, kind) in &seen {
        assert!(
            documented.get(kind).is_some_and(|s| s.contains(status)),
            "{status} {kind} answered, and the table does not list it: {documented:?}"
        );
    }
    let gates = include_str!("fork.rs");
    for (kind, statuses) in &documented {
        let reached = seen.iter().any(|(_, k)| k == kind);
        let asserted = statuses
            .iter()
            .any(|s| gates.contains(&format!("{s}, \"{kind}\"")));
        let named = NOT_OVER_HTTP.contains(&kind.as_str());
        assert!(
            reached || asserted || named,
            "{kind} {statuses:?} is a row of the fork table that no gate reaches: {seen:?}"
        );
        assert!(
            !(named && (reached || asserted)),
            "{kind} is reached by a gate and is listed as not: drop it from the list"
        );
    }
    drop_dir(&dir);
}

/// A load whose name differs from a held cache's only in letter case is a 409 `cache_exists` before the
/// engine is asked to read one entry (names are unique by lowercase: the pre-check folds as the cache does),
/// and the held cache is as it was. Mutant: the pre-check by exact name (the engine reads the entry, and the
/// cache refuses it after).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_load_refuses_a_name_that_differs_only_in_case_before_the_engine_reads_a_byte() {
    let dir = fresh_dir("forkfile-twin");
    let (first, _) = start(&dir);
    ok(&fork(
        first,
        &json!({"name": "base", "append": {"messages": [long('a', 100)]}}),
    ));
    let r = post(
        first,
        "/cache/save",
        &json!({"file": "one", "names": ["base"]}),
    );
    assert_eq!(r.status, 200, "{}", r.body);

    let hooks = FileHooks::new();
    let engine = MockEngine::new(16384)
        .with_cache_ram(RAM)
        .with_file_hooks(Arc::clone(&hooks));
    let second = serve_on(&dir, engine);
    ok(&fork(
        second,
        &json!({"name": "BASE", "append": {"messages": [long('z', 50)]}}),
    ));
    let e = refused(&load(second, &json!({"file": "one"})), 409, "cache_exists");
    assert!(
        e["message"].as_str().is_some_and(|m| m.contains("p0")),
        "it names the held cache: {e}"
    );
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        0,
        "refused before the engine read a byte"
    );
    assert!(
        entry(&get(second, "/cache").json(), "BASE")["tokens"].as_u64() > Some(0),
        "the held cache is as it was"
    );
    drop_dir(&dir);
}
