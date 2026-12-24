//! The cache kept across a restart ([`super`]) over the mock engine: an orderly stop writes the file of
//! the slots' states and the named caches; a start that finds it puts them back before the listener serves, and
//! a request that begins with a state reports its tokens as `cache_n`; a file that does not match, a seat with
//! no cache file and the keep turned off each start empty with one line naming why; a stop with nothing held
//! leaves the file; a slot's state replaces a restored cache its ids extend, and sits beside one they do not;
//! what is written fits `--cache-ram`; a stop that cannot keep says so; slots that take the engine in turns are
//! kept too; a stop with a request running saves what the engine held.
//!
//! A server a test starts closes its listener's descriptor when the test's thread ends (`testserve`'s
//! `end_with_thread`), so the lib tests, which run in one process at the default limit of 1024 descriptors, hold
//! only the servers running at once; a test here still starts only the servers its restart chain needs.

use std::io::{self, Read};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use serde_json::{Value, json};

use super::super::testserve::{mock_config, roundtrip};
use super::super::{Server, SlotConfig, State, Stop, Waited, stop_line};
use super::{Assembled, Plan, ago, assemble, fit, present, restore};
use crate::MockEngine;
use crate::cachefile::{CacheRoot, Contents};
use crate::engine::{Tokenizer, saved_from_bytes};
use crate::media::Held;
use crate::mock::{FileHooks, MockTokenizer};
use crate::promptcache::Saveable;
use crate::swap::{Park, SwapEngine};

const BOUND: Duration = Duration::from_secs(10);

/// A prompt long enough to hold several tokens of the mock's byte vocabulary.
const PROMPT: &str = "the cat sat on the mat and the dog sat on the log and the ";

/// The prompt cache's room: 1 MiB, far past what a mock state holds.
const ROOM: u64 = 1 << 20;

/// The file the mock's model keeps: its digest's digits are all zeros.
const KEPT: &str = "restart-000000000000.bcache";

/// A new empty folder for one test.
fn fresh(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bloomery-keep-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a folder");
    dir
}

fn mock() -> MockEngine {
    MockEngine::new(4096).with_cache_ram(ROOM)
}

/// A server of `engine` over the cache folder `dir`, the keep `keep`, started: the restore (if any) has run
/// when this returns, as it has before a real server says `ready`.
fn start(
    engine: Box<dyn crate::engine::Engine>,
    dir: &Path,
    parallel: usize,
    keep: bool,
) -> (SocketAddr, Arc<State>) {
    let mut config = mock_config();
    config.slot_save_path = Some(dir.to_path_buf());
    let slots = SlotConfig {
        parallel,
        ..SlotConfig::default()
    };
    let server = Server::bind_with("127.0.0.1:0", engine, config, slots)
        .expect("bind")
        .with_cache_keep(keep);
    let addr = server.local_addr().expect("addr");
    let (state, _ended) = server.start().expect("start");
    (addr, state)
}

fn call(addr: SocketAddr, method: &str, path: &str, body: &str) -> Value {
    let (status, text) = roundtrip(addr, method, path, &[], body);
    assert_eq!(status, 200, "{method} {path}: {text}");
    serde_json::from_str(&text).unwrap_or(Value::Null)
}

/// A greedy `/completion` of `prompt`, `n` tokens.
fn ask(addr: SocketAddr, prompt: &str, n: usize) -> Value {
    call(
        addr,
        "POST",
        "/completion",
        &json!({"prompt": prompt, "n_predict": n, "temperature": 0}).to_string(),
    )
}

/// The orderly stop the first signal begins, and its wait: the loop leaves, and the save (if the server keeps)
/// ends inside its bound, so a returned `Done` means the file is written whole or was not to be.
fn stop(state: &State) {
    assert!(state.shared.begin_stop(&Stop::Sigterm), "the first stop");
    assert_eq!(
        state.shared.wait_stop(BOUND),
        Waited::Done,
        "the stop ended in order"
    );
}

/// The entries of [`KEPT`] in `dir`: name and tokens, in file order.
fn kept(dir: &Path) -> Vec<(String, u64)> {
    let root = CacheRoot::new(dir).expect("the folder");
    let file = root.open(KEPT).expect("the kept file");
    match &file.listing().contents {
        Contents::Container(m) => m
            .entries
            .iter()
            .map(|e| (e.name.clone().expect("a named entry"), e.tokens))
            .collect(),
        Contents::Bare(_) => panic!("{KEPT} is a bare slot file"),
    }
}

fn file_bytes(dir: &Path) -> Vec<u8> {
    std::fs::read(dir.join(KEPT)).expect("the kept file")
}

/// The names `GET /cache` lists as named caches.
fn named(addr: SocketAddr) -> Vec<String> {
    let v = call(addr, "GET", "/cache", "");
    let mut names: Vec<String> = v["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter_map(|e| e["name"].as_str().map(str::to_owned))
        .collect();
    names.sort();
    names
}

fn said(state: &State, part: &str) -> bool {
    state.shared.notes().iter().any(|l| l.contains(part))
}

fn lines(state: &State) -> String {
    state.shared.notes().join("\n")
}

/// The restart chain, whole: a stop with a slot holding a state writes [`KEPT`] (one entry named for the
/// slot, the tokens the slot held, a line saying what was kept); the next start puts it back before it serves (the
/// entry is a named, pinned cache the moment `start` returns, a line says what came back); a request that begins
/// with the slot's prompt and its answer reports the saved tokens as `cache_n`; a slot's state at the next stop
/// replaces the restored cache of its own name, beside a cache the user named. Mutants: the stop leaves the loop
/// without the save (no file); the entry written under another slot's name; the restore run after the listener
/// serves (the cache is empty at the first read); the ids dropped on the way (`cache_n` 0); a named cache whose name
/// the slot's collides with kept twice.
#[test]
fn a_stop_writes_the_file_a_start_reads_it_back_and_the_slot_replaces_its_restored_name() {
    let dir = fresh("chain");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    let asked = ask(first, PROMPT, 4);
    let held = asked["timings"]["prompt_n"].as_u64().expect("prompt_n");
    assert!(
        !dir.join(KEPT).exists(),
        "nothing is written before the stop"
    );
    stop(&a);
    let entries = kept(&dir);
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].0, "restart-slot-0", "{entries:?}");
    let tokens = entries[0].1;
    assert!(
        tokens >= held,
        "the slot's {tokens} tokens hold the prompt's {held}: {entries:?}"
    );
    assert!(
        said(&a, "cache keep: kept 1 entry (") && said(&a, &format!("in {KEPT} in ")),
        "the line says what was kept: {}",
        lines(&a)
    );

    let (second, b) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(named(second), ["restart-slot-0"], "{}", lines(&b));
    assert!(
        said(&b, &format!("restored 1 entry ({tokens} tokens, "))
            && said(&b, &format!("from {KEPT}")),
        "the line says what came back: {}",
        lines(&b)
    );
    let follow = format!(
        "{PROMPT}{} and then",
        asked["content"].as_str().expect("content")
    );
    let loaded = ask(second, &follow, 6);
    assert_eq!(
        loaded["timings"]["cache_n"], tokens,
        "the file's {tokens} positions are the request's cache_n: {loaded}"
    );

    // The slot now holds the follow-up; a cache the user names beside it keeps its own tokens.
    call(
        second,
        "POST",
        "/cache/save",
        &json!({"file": "work", "slot": 0, "name": "base"}).to_string(),
    );
    call(
        second,
        "POST",
        "/cache/load",
        &json!({"file": "work"}).to_string(),
    );
    assert_eq!(named(second), ["base", "restart-slot-0"]);
    stop(&b);
    let entries = kept(&dir);
    let mut names: Vec<&str> = entries.iter().map(|e| e.0.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["base", "restart-slot-0"], "{entries:?}");
    let slot = entries
        .iter()
        .find(|e| e.0 == "restart-slot-0")
        .expect("the slot's entry");
    assert_ne!(
        slot.1, tokens,
        "the slot holds the follow-up, not the restored {tokens}: {entries:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file that does not match this server (another context here) is no reason to refuse the start and none to skip
/// it unsaid: the server starts with an empty cache and serves, one line names the refusal and the field that
/// differs, and the file is left as it was, both by this start's stop (nothing held: a line says the file is left
/// as it is) and by a start with the keep turned off, which reads no file and writes none. Mutants: the refusal
/// line dropped; the stop with nothing held writing an empty file over it; the flag read at the stop only (the
/// file is read) or at the start only (the file is written over).
#[test]
fn a_file_of_another_context_starts_empty_and_names_the_reason_and_the_flag_leaves_it_alone() {
    let dir = fresh("mismatch");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    ask(first, PROMPT, 4);
    stop(&a);
    let before = file_bytes(&dir);

    let (second, b) = start(
        Box::new(MockEngine::new(8192).with_cache_ram(ROOM)),
        &dir,
        1,
        true,
    );
    assert_eq!(named(second), Vec::<String>::new(), "{}", lines(&b));
    let line = b
        .shared
        .notes()
        .into_iter()
        .find(|l| l.contains(&format!("{KEPT} not restored")))
        .unwrap_or_else(|| panic!("a line names the refusal: {}", lines(&b)));
    assert!(
        line.contains("the cache starts empty")
            && line.contains("cache_identity_mismatch")
            && line.contains("ctx"),
        "{line}"
    );
    assert!(!line.contains('\n'), "one line: {line:?}");
    stop(&b);
    assert!(
        said(
            &b,
            "nothing kept: no slot holds a state a file can keep and no cache is named"
        ) && said(&b, &format!("{KEPT} is left as it is")),
        "{}",
        lines(&b)
    );
    assert_eq!(file_bytes(&dir), before, "the file is left as it was");

    let (third, c) = start(Box::new(mock()), &dir, 1, false);
    assert!(said(&c, "cache keep: off"), "{}", lines(&c));
    assert_eq!(
        named(third),
        Vec::<String>::new(),
        "the file is not read: {}",
        lines(&c)
    );
    ask(third, "a different prompt, one the file never held", 4);
    stop(&c);
    assert_eq!(file_bytes(&dir), before, "the file is not written over");
    assert!(!said(&c, "kept "), "{}", lines(&c));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The file the other model keeps ([`other_model`]).
const OTHER: &str = "restart-111111111111.bcache";

/// A mock of another model: its cache files are of a digest of ones.
fn other_model() -> MockEngine {
    let engine = mock();
    let mut identity = engine.own_identity();
    identity.digest = format!("sha256:{}", "1".repeat(64));
    engine.with_cache_identity(identity)
}

/// Two models over one folder keep two files: the second starts with none, its stop leaves the first's as it was, and the
/// first's next start takes its own back. Mutant: one name for every model (the second's stop writes over the first's).
#[test]
fn two_models_over_one_folder_keep_two_files() {
    let dir = fresh("twomodels");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    ask(first, PROMPT, 4);
    stop(&a);
    let of_a = file_bytes(&dir);

    let (second, b) = start(Box::new(other_model()), &dir, 1, true);
    assert_eq!(named(second), Vec::<String>::new(), "{}", lines(&b));
    assert!(
        said(&b, &format!("no {OTHER} in the cache folder yet")),
        "{}",
        lines(&b)
    );
    ask(second, "another model's own conversation", 4);
    stop(&b);
    assert!(dir.join(OTHER).exists(), "{}", lines(&b));
    assert_eq!(
        file_bytes(&dir),
        of_a,
        "the first model's file is as it was"
    );

    let (third, c) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(named(third), ["restart-slot-0"], "{}", lines(&c));
    stop(&c);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The old name's file of this model is read where the model's own is not there, and the stop that writes the model's own
/// removes it and says so. Mutants: the old name never read (an empty start); the old file left beside the new one.
#[test]
fn a_file_of_the_old_name_moves_to_the_models_own() {
    let dir = fresh("oldname");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    ask(first, PROMPT, 4);
    stop(&a);
    std::fs::rename(dir.join(KEPT), dir.join("restart.bcache")).expect("an old file");

    let (second, b) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(named(second), ["restart-slot-0"], "{}", lines(&b));
    assert!(said(&b, "from restart.bcache"), "{}", lines(&b));
    stop(&b);
    assert!(dir.join(KEPT).exists(), "{}", lines(&b));
    assert!(!dir.join("restart.bcache").exists(), "{}", lines(&b));
    assert!(said(&b, "removed restart.bcache"), "{}", lines(&b));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The old name's file of another model is neither read nor removed, and the line says why nothing came back. Mutants:
/// the removal without the digest (the other model's file is gone after this model's stop); the old file loaded as this
/// model's (a refusal of its identity).
#[test]
fn a_file_of_the_old_name_of_another_model_is_left() {
    let dir = fresh("oldother");
    let (first, a) = start(Box::new(other_model()), &dir, 1, true);
    ask(first, "another model's own conversation", 4);
    stop(&a);
    std::fs::rename(dir.join(OTHER), dir.join("restart.bcache")).expect("an old file");
    let theirs = std::fs::read(dir.join("restart.bcache")).expect("their file");

    let (second, b) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(named(second), Vec::<String>::new(), "{}", lines(&b));
    assert!(
        said(&b, "restart.bcache is another model's and is left as it is"),
        "{}",
        lines(&b)
    );
    assert!(!said(&b, "not restored"), "{}", lines(&b));
    ask(second, PROMPT, 4);
    stop(&b);
    assert!(dir.join(KEPT).exists(), "{}", lines(&b));
    assert_eq!(
        std::fs::read(dir.join("restart.bcache")).expect("their file"),
        theirs
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A mock of context `ctx` whose seat says its context may grow ([`crate::cachefile::Identity::ctx_grows`]), as the
/// DeepSeek V4.1 seat does for its engine's own check.
fn growing(ctx: usize) -> MockEngine {
    let engine = MockEngine::new(ctx).with_cache_ram(ROOM);
    let identity = engine.own_identity().with_ctx_growth();
    engine.with_cache_identity(identity)
}

/// A seat that says its context may grow takes the file a smaller context kept, before `ready`, and a request that
/// begins with the kept ids reports them as `cache_n`; a start of the same seat at a smaller context than the file's
/// starts empty and names the refusal (the file's context, the server's and the `--ctx-size` that opens it, "or
/// more"); a seat that says nothing takes only its own context (the test above). Mutants: the rule not declared (the
/// larger server refuses), the comparison reversed (the smaller server takes a larger file).
#[test]
fn a_seat_that_grows_its_context_restores_a_smaller_contexts_file_and_names_a_larger_one() {
    let dir = fresh("grows");
    let (first, a) = start(Box::new(growing(4096)), &dir, 1, true);
    let asked = ask(first, PROMPT, 4);
    stop(&a);
    let entries = kept(&dir);
    assert_eq!(entries.len(), 1, "{entries:?}");
    let tokens = entries[0].1;

    let (second, b) = start(Box::new(growing(8192)), &dir, 1, true);
    assert_eq!(named(second), ["restart-slot-0"], "{}", lines(&b));
    assert!(
        said(&b, &format!("restored 1 entry ({tokens} tokens, ")),
        "{}",
        lines(&b)
    );
    let follow = format!(
        "{PROMPT}{} and then",
        asked["content"].as_str().expect("content")
    );
    assert_eq!(
        ask(second, &follow, 6)["timings"]["cache_n"],
        tokens,
        "the file's positions are the request's cache_n in the larger context"
    );
    stop(&b);

    // The stop of the larger server wrote its own context into the file: a start at the first's context is smaller.
    let (third, c) = start(Box::new(growing(4096)), &dir, 1, true);
    assert_eq!(named(third), Vec::<String>::new(), "{}", lines(&c));
    let line = c
        .shared
        .notes()
        .into_iter()
        .find(|l| l.contains(&format!("{KEPT} not restored")))
        .unwrap_or_else(|| panic!("a line names the refusal: {}", lines(&c)));
    assert!(
        line.contains("cache_identity_mismatch")
            && line.contains("ctx (file \"8192\", server \"4096\")")
            && line.contains("--ctx-size 8192 or more"),
        "{line}"
    );
    stop(&c);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A seat whose engine writes no state bytes (no cache file attached) says so at the start and again at the
/// stop, and writes nothing: the keep is never silent where it cannot work.
#[test]
fn a_seat_with_no_cache_file_says_so_and_keeps_nothing() {
    let dir = fresh("unsupported");
    let (addr, state) = start(Box::new(mock().without_cache_file()), &dir, 1, true);
    assert!(
        said(
            &state,
            "not restored: this engine (mock) has no cache file attached"
        ),
        "{}",
        lines(&state)
    );
    ask(addr, PROMPT, 4);
    stop(&state);
    assert!(
        said(
            &state,
            "nothing kept: this engine (mock) has no cache file attached"
        ),
        "{}",
        lines(&state)
    );
    assert!(!dir.join(KEPT).exists(), "nothing is written");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A server with no cache folder keeps nothing and says nothing of it; the keep asks for the folder only.
#[test]
fn a_server_with_no_folder_keeps_nothing() {
    let server = Server::bind("127.0.0.1:0", Box::new(mock()), mock_config()).expect("bind");
    let addr = server.local_addr().expect("addr");
    let (state, _ended) = server.start().expect("start");
    ask(addr, PROMPT, 4);
    stop(&state);
    assert!(!said(&state, "cache keep"), "{}", lines(&state));
}

/// Slots that take the engine in turns are kept too: the slot the engine holds is snapshotted and the other's
/// parked state is shared as it is, so both are in the file and both come back after a restart.
#[test]
fn slots_that_take_the_engine_in_turns_are_kept() {
    let dir = fresh("turns");
    let engine = |inner: MockEngine| -> Box<dyn crate::engine::Engine> {
        Box::new(
            SwapEngine::new(Box::new(inner), 2, Park::States { budget: 1 << 20 }).expect("swap"),
        )
    };
    let (first, a) = start(engine(mock()), &dir, 2, true);
    ask(first, PROMPT, 4);
    ask(
        first,
        "a second conversation, which shares nothing with the first",
        4,
    );
    stop(&a);
    let entries = kept(&dir);
    let mut names: Vec<&str> = entries.iter().map(|e| e.0.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["restart-slot-0", "restart-slot-1"], "{entries:?}");
    assert!(
        entries.iter().all(|e| e.1 > 0),
        "each slot's state holds positions: {entries:?} {}",
        lines(&a)
    );

    let (second, b) = start(engine(mock()), &dir, 2, true);
    assert_eq!(
        named(second),
        ["restart-slot-0", "restart-slot-1"],
        "{}",
        lines(&b)
    );
}

/// An engine that cannot snapshot (`Park::Ids`) keeps no state for an idle slot: the file holds the one slot the
/// engine holds, and the stop line counts one entry, never a slot it could not read.
#[test]
fn an_engine_that_parks_no_state_keeps_only_the_slot_it_holds() {
    let dir = fresh("ids");
    let engine = Box::new(SwapEngine::new(Box::new(mock()), 2, Park::Ids).expect("swap"));
    let (addr, state) = start(engine, &dir, 2, true);
    ask(addr, PROMPT, 4);
    ask(
        addr,
        "a second conversation, which shares nothing with the first",
        4,
    );
    stop(&state);
    let entries = kept(&dir);
    assert_eq!(
        entries.len(),
        1,
        "only the slot the engine holds: {entries:?} {}",
        lines(&state)
    );
    assert!(entries[0].1 > 0, "{entries:?}");
    assert!(said(&state, "kept 1 entry ("), "{}", lines(&state));
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------ what a stop writes

/// A state of `bytes` bytes holding `ids`, named `name`: what a slot's snapshot or a named cache is to `assemble`
/// and `fit`.
fn sv(name: Option<&str>, ids: &[u32], bytes: usize) -> Saveable {
    Saveable {
        slot: None,
        id: None,
        name: name.map(str::to_owned),
        held: Held::from(ids.to_vec()),
        state: saved_from_bytes(ids.len(), vec![0; bytes]),
        parent: None,
        meta: None,
        copy: None,
    }
}

fn names_of(items: &[Saveable]) -> Vec<&str> {
    items
        .iter()
        .map(|i| i.name.as_deref().expect("a named item"))
        .collect()
}

/// A slot's state replaces a restored entry its ids extend, whichever slot holds the extension and whatever the
/// entry is named by the slot's number, and a cache the user named is never replaced, extended or not. The ids
/// are equal or the slot's longer; a slot whose ids are the entry's head only (shorter) does not extend it.
/// Mutants: the match by the slot's own name only (the entry of slot 0 stays when slot 1 holds its extension; an
/// entry a slot of the same number holds something else under is dropped), the user's `base` taken for the keep's.
#[test]
fn a_restored_entry_is_replaced_when_a_slots_ids_extend_it_whichever_slot_holds_them() {
    let a = assemble(
        vec![(1, sv(None, &[1, 2, 3, 4, 5], 8))],
        vec![
            sv(Some("restart-slot-0"), &[1, 2, 3], 8),
            sv(Some("base"), &[1, 2], 8),
        ],
    );
    assert_eq!(names_of(&a.items), ["restart-slot-1", "base"]);
    assert_eq!(a.replaced, ["restart-slot-0 (3 tokens)"]);
    assert!(a.renamed.is_empty(), "{:?}", a.renamed);

    let same = assemble(
        vec![(0, sv(None, &[1, 2, 3], 8))],
        vec![sv(Some("restart-slot-0"), &[1, 2, 3], 8)],
    );
    assert_eq!(names_of(&same.items), ["restart-slot-0"]);
    assert_eq!(same.replaced.len(), 1, "equal ids are an extension");

    let shorter = assemble(
        vec![(0, sv(None, &[1, 2, 3], 8))],
        vec![sv(Some("restart-slot-0"), &[1, 2, 3, 4], 8)],
    );
    assert_eq!(
        names_of(&shorter.items),
        ["restart-slot-0", "restart-before-slot-0"],
        "a slot holding the head of the entry does not hold the entry"
    );
}

/// A restored entry no slot extends stays, under its own name where a slot takes its name, with a count after the
/// name when an entry of that name stays already; the entries that do not clash keep their names. The order is the
/// one the budget keeps first: the slots, the user's caches, then the keep's own older entries. Mutant: the
/// rename without the count (two entries of one name in the file).
#[test]
fn a_restored_entry_no_slot_extends_is_kept_under_a_name_of_its_own() {
    let a = assemble(
        vec![(0, sv(None, &[9, 9, 9], 8))],
        vec![
            sv(Some("restart-slot-0"), &[1, 2, 3], 8),
            sv(Some("restart-before-slot-0"), &[4, 4], 8),
            sv(Some("restart-slot-2"), &[5, 5], 8),
            sv(Some("base"), &[7], 8),
        ],
    );
    assert_eq!(
        names_of(&a.items),
        [
            "restart-slot-0",
            "base",
            "restart-before-slot-0",
            "restart-slot-2",
            "restart-before-slot-0-2",
        ]
    );
    assert_eq!(
        a.renamed,
        ["restart-slot-0 -> restart-before-slot-0-2 (3 tokens)"]
    );
    let Assembled { replaced, .. } = a;
    assert!(replaced.is_empty(), "{replaced:?}");
}

/// What fits is kept in the order given, each state at its own bytes: a state that does not is left out and named
/// with its tokens and size, a smaller one after it still fits, and the first state alone past the budget leaves
/// nothing. Mutant: the first miss ending the walk (the small one dropped too).
#[test]
fn the_states_that_fit_the_budget_are_kept_in_order_and_the_rest_are_named() {
    let kib = 1024;
    let items = vec![
        sv(Some("a"), &[1], 600 * kib),
        sv(Some("b"), &[2, 2], 600 * kib),
        sv(Some("c"), &[3], 300 * kib),
    ];
    let (kept, left) = fit(items, 1024 * kib as u64);
    assert_eq!(names_of(&kept), ["a", "c"]);
    assert_eq!(left.len(), 1, "{left:?}");
    assert!(
        left[0].starts_with(
            "b (2 tokens, 0.6 MiB) does not fit --cache-ram 1.0 MiB beside the 0.6 MiB kept"
        ),
        "{left:?}"
    );
    let (none, left) = fit(vec![sv(Some("big"), &[1], 2048 * kib)], 1024 * kib as u64);
    assert!(none.is_empty());
    assert!(
        left[0].contains("does not fit --cache-ram 1.0 MiB") && !left[0].contains("beside"),
        "{left:?}"
    );
}

/// A conversation that is not the restored one takes the slot, and the restored cache stays beside it: the file of
/// the second stop holds both, the line says what was kept under a new name, and the third start puts both back
/// and serves the restored conversation from its cache again. Mutant: a slot's state replacing the entry of its
/// name whatever its ids (the file holds the new conversation only, and the 150k tokens are gone).
#[test]
fn a_slot_that_does_not_extend_a_restored_cache_keeps_it_beside_it() {
    let dir = fresh("beside");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    let asked = ask(first, PROMPT, 4);
    stop(&a);
    let before = kept(&dir);
    let held = before[0].1;

    let (second, b) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(named(second), ["restart-slot-0"], "{}", lines(&b));
    ask(second, "zebras quietly cross the river at dawn", 4);
    stop(&b);
    let entries = kept(&dir);
    let mut names: Vec<&str> = entries.iter().map(|e| e.0.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        ["restart-before-slot-0", "restart-slot-0"],
        "{entries:?} {}",
        lines(&b)
    );
    let find = |n: &str| entries.iter().find(|e| e.0 == n).expect("an entry").1;
    assert_eq!(
        find("restart-before-slot-0"),
        held,
        "the restored one, whole"
    );
    assert_ne!(find("restart-slot-0"), held, "the new conversation's");
    assert!(
        said(
            &b,
            "kept from the stop before under a new name: restart-slot-0 -> restart-before-slot-0"
        ),
        "{}",
        lines(&b)
    );

    let (third, c) = start(Box::new(mock()), &dir, 1, true);
    assert_eq!(
        named(third),
        ["restart-before-slot-0", "restart-slot-0"],
        "{}",
        lines(&c)
    );
    let follow = format!(
        "{PROMPT}{} and then",
        asked["content"].as_str().expect("content")
    );
    assert_eq!(
        ask(third, &follow, 4)["timings"]["cache_n"],
        held,
        "the restored conversation is served from its cache"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A state that cannot sit in `--cache-ram` is left out of the file and named in the line, so that the next
/// start does not refuse the whole file for it: a slot's state (kept first) and a cache the user named, each
/// claiming 700 KiB of a 1 MiB budget (the mock's inflate hook), write the slot only, the line names `base`, and the
/// next start restores the slot's state. Mutant: no fit (both written, the next start refuses the file whole with
/// `cache_over_budget` and starts empty).
#[test]
fn a_file_is_written_with_what_fits_the_cache_budget_and_names_what_was_left_out() {
    let dir = fresh("fit");
    let hooks = FileHooks::new();
    hooks.inflate_bytes.store(700 * 1024, Ordering::SeqCst);
    let engine = || Box::new(mock().with_file_hooks(Arc::clone(&hooks)));
    let (first, a) = start(engine(), &dir, 1, true);
    ask(first, PROMPT, 4);
    call(
        first,
        "POST",
        "/cache/save",
        &json!({"file": "work", "slot": 0, "name": "base"}).to_string(),
    );
    call(
        first,
        "POST",
        "/cache/load",
        &json!({"file": "work"}).to_string(),
    );
    stop(&a);
    let entries = kept(&dir);
    assert_eq!(
        entries.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
        ["restart-slot-0"],
        "{entries:?} {}",
        lines(&a)
    );
    assert!(
        said(&a, "left out: base (")
            && said(
                &a,
                "does not fit --cache-ram 1.0 MiB beside the 0.7 MiB kept before it"
            ),
        "{}",
        lines(&a)
    );

    let (second, b) = start(engine(), &dir, 1, true);
    assert_eq!(named(second), ["restart-slot-0"], "{}", lines(&b));
    assert!(said(&b, "restored 1 entry ("), "{}", lines(&b));
    let _ = std::fs::remove_dir_all(&dir);
}

// ----------------------------------------------------------- a stop that cannot keep

/// Waits until slot 0 of the server at `addr` has decoded `n` tokens of its request.
fn wait_decoded(addr: SocketAddr, n: u64) {
    let until = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let slots = call(addr, "GET", "/slots", "");
        if slots[0]["next_token"]["n_decoded"].as_u64().unwrap_or(0) >= n {
            return;
        }
        assert!(
            std::time::Instant::now() < until,
            "no {n} tokens decoded: {slots}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A streaming `/completion` of `PROMPT` that runs `n` tokens on a thread of its own: the connection's answer
/// when it ends.
fn running(addr: SocketAddr, n: usize) -> std::thread::JoinHandle<(u16, String)> {
    let body =
        json!({"prompt": PROMPT, "n_predict": n, "temperature": 0, "stream": true}).to_string();
    std::thread::spawn(move || roundtrip(addr, "POST", "/completion", &[], &body))
}

/// A stop that arrives inside a long engine call gives up on the loop at its bound. A server that keeps then says
/// so: the one `cache_kept` event is `ok` false with its code, the stop line says the cache was not kept and that
/// the file of the stop before stays, and when the loop leaves after the process gave up the keep gathers and writes
/// nothing. Mutants: the wait returning with no event told, the stop line without the words, the late keep running
/// after the stop gave up (a file is written).
#[test]
fn a_stop_inside_an_engine_call_says_the_cache_was_not_kept_and_writes_nothing_late() {
    let dir = fresh("loopwait");
    let hooks = FileHooks::new();
    hooks.step_delay_ms.store(400, Ordering::SeqCst);
    let (addr, state) = start(
        Box::new(mock().with_file_hooks(Arc::clone(&hooks))),
        &dir,
        1,
        true,
    );
    let client = running(addr, 50);
    wait_decoded(addr, 1);
    assert!(state.shared.begin_stop(&Stop::Sigterm));
    let waited = state
        .shared
        .wait_stop_keeping(Duration::from_millis(100), Duration::from_secs(5));
    assert_eq!(waited, Waited::Loop, "the engine was inside its step");
    let told = state
        .shared
        .keep
        .get()
        .expect("a plan")
        .said
        .lock()
        .expect("said")
        .clone()
        .expect("the stop told");
    assert_eq!(
        (&told["ok"], &told["code"], &told["file"]),
        (&json!(false), &json!("engine_busy"), &json!(KEPT)),
        "{told:?}"
    );
    let line = stop_line(&Stop::Sigterm, waited, Some(KEPT));
    assert!(
        line.contains("cache not kept") && line.contains(&format!("{KEPT} stays")),
        "{line}"
    );
    assert!(
        !stop_line(&Stop::Sigterm, Waited::Loop, None).contains("cache not kept"),
        "a server that keeps nothing says nothing of a cache"
    );
    // The loop leaves once its call ends; the keep, told already, writes nothing.
    assert!(state.shared.wait_loop_end(Duration::from_secs(10)));
    assert!(
        !dir.join(KEPT).exists(),
        "no file written after the stop gave up"
    );
    let _ = client.join();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A save that outruns its bound is told once as `ok` false (`save_timeout`) and the stop line says the cache was
/// not kept; the save that lands afterwards does not tell a second answer. Mutants: no event at the bound (nothing
/// told while the stop already returned `Keep`), the late save telling its own answer over the first.
#[test]
fn a_save_that_outruns_its_bound_is_told_not_kept_once() {
    let dir = fresh("keepwait");
    let hooks = FileHooks::new();
    hooks.write_delay_ms.store(1500, Ordering::SeqCst);
    let (addr, state) = start(
        Box::new(mock().with_file_hooks(Arc::clone(&hooks))),
        &dir,
        1,
        true,
    );
    ask(addr, PROMPT, 4);
    assert!(state.shared.begin_stop(&Stop::Sigterm));
    let waited = state
        .shared
        .wait_stop_keeping(BOUND, Duration::from_millis(300));
    assert_eq!(waited, Waited::Keep, "the write took 1.5 s");
    let plan = state.shared.keep.get().expect("a plan");
    let told = plan.said.lock().expect("said").clone().expect("told");
    assert_eq!(
        (&told["ok"], &told["code"]),
        (&json!(false), &json!("save_timeout")),
        "{told:?}"
    );
    let line = stop_line(&Stop::Sigterm, waited, Some(KEPT));
    assert!(line.contains("cache not kept"), "{line}");
    // The late save finishes and tells nothing more: the answer given stays the answer.
    assert!(state.shared.wait_loop_end(Duration::from_secs(10)));
    assert!(dir.join(KEPT).exists(), "the save ran to its end");
    let after = plan.said.lock().expect("said").clone().expect("told");
    assert_eq!(after["code"], json!("save_timeout"), "{after:?}");
    assert!(!said(&state, "cache keep: kept "), "{}", lines(&state));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A panic while the stop gathers the slots ends in the save's own line and event, not in a thread that died: the
/// engine thread closes the engine and ends, so the stop's wait ends `Done` and not at the save's bound. Mutant:
/// the gather outside the guard (the thread unwinds, the loop never ends, the wait returns `Keep`).
#[test]
fn a_panic_while_gathering_is_a_stop_that_kept_nothing_and_ended() {
    let dir = fresh("gatherpanic");
    let hooks = FileHooks::new();
    let (addr, state) = start(
        Box::new(mock().with_file_hooks(Arc::clone(&hooks))),
        &dir,
        1,
        true,
    );
    ask(addr, PROMPT, 4);
    hooks.panic_snapshot.store(true, Ordering::SeqCst);
    assert!(state.shared.begin_stop(&Stop::Sigterm));
    assert_eq!(
        state
            .shared
            .wait_stop_keeping(BOUND, Duration::from_secs(3)),
        Waited::Done,
        "the engine thread ended by itself: {}",
        lines(&state)
    );
    assert!(
        said(
            &state,
            "not saved: the keep panicked: the mock's snapshot panicked"
        ),
        "{}",
        lines(&state)
    );
    assert!(!dir.join(KEPT).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A server that keeps nothing begins no copy of any slot at its stop: a seat with no cache file, and a cache
/// budget of 0, each end with the line and no copy begun on the engine's copy stream (the count of `begun` does
/// not move across the stop). Mutant: the gather before the checks (one copy begun, never awaited).
#[test]
fn a_server_that_keeps_nothing_begins_no_copy_at_its_stop() {
    for (case, engine) in [
        ("no cache file", mock().without_cache_file()),
        ("cache off", mock().with_cache_ram(0)),
    ] {
        let dir = fresh("nocopy");
        let (engine, stats) = engine.with_async_snapshots(Duration::from_millis(5));
        let (addr, state) = start(Box::new(engine), &dir, 1, true);
        ask(addr, PROMPT, 4);
        let begun = stats.begun.load(Ordering::SeqCst);
        stop(&state);
        assert_eq!(
            stats.begun.load(Ordering::SeqCst),
            begun,
            "{case}: a copy was begun at the stop: {}",
            lines(&state)
        );
        assert!(said(&state, "nothing kept: "), "{case}: {}", lines(&state));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ------------------------------------------------------------------- the start's reads

/// A partial file a killed save left (a process that is gone) is swept at the start, where the keep resolves the
/// folder, though no kept file is there to read. Mutant: the folder resolved without the sweep (the
/// partial stays until a `/cache` route is used).
#[test]
fn a_partial_a_killed_save_left_is_swept_at_the_start() {
    let dir = fresh("sweep");
    let partial = dir.join(".bloomery-cache-2000000000-1..partial");
    std::fs::write(&partial, b"half a file").expect("a partial");
    let (_addr, state) = start(Box::new(mock()), &dir, 1, true);
    assert!(
        said(&state, &format!("no {KEPT} in the cache folder yet")),
        "{}",
        lines(&state)
    );
    assert!(!partial.exists(), "the partial is still there");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Only a file that is not there reads as "no file yet": a look that fails (here the folder was
/// replaced by a file, ENOTDIR) is named with its error and the cache starts empty. Mutant: every stat error read
/// as absence.
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_looked_in_is_named_and_not_called_empty() {
    let dir = fresh("statfail");
    let (_addr, state) = start(Box::new(mock()), &dir, 1, false);
    let plan = Plan::of(&state, true).expect("a plan");
    std::fs::remove_dir_all(&dir).expect("the folder goes");
    std::fs::write(&dir, b"a file where the folder was").expect("a file");
    restore(&state, &plan);
    assert!(
        said(
            &state,
            &format!(
                "not restored, the cache starts empty: cannot look for {KEPT} in the cache folder"
            )
        ),
        "{}",
        lines(&state)
    );
    assert!(!said(&state, &format!("no {KEPT}")), "{}", lines(&state));
    let _ = std::fs::remove_file(&dir);
}

/// The look's verdict: found, absent for a `NotFound`, an error for any other kind.
#[test]
fn only_not_found_reads_as_absent() {
    let there = std::fs::metadata(std::env::temp_dir());
    assert!(matches!(present(there), Ok(Some(_))));
    let gone = Err(io::Error::from(io::ErrorKind::NotFound));
    assert!(matches!(present(gone), Ok(None)));
    for kind in [
        io::ErrorKind::PermissionDenied,
        io::ErrorKind::NotADirectory,
        io::ErrorKind::Other,
    ] {
        let e = present(Err(io::Error::from(kind))).expect_err("an error stays an error");
        assert_eq!(e.kind(), kind);
    }
}

/// How long ago a file was written reads in the unit that tells it.
#[test]
fn an_age_reads_in_seconds_minutes_hours_and_days() {
    let s = Duration::from_secs;
    assert_eq!(ago(s(0)), "0 s");
    assert_eq!(ago(s(119)), "119 s");
    assert_eq!(ago(s(120)), "2 min");
    assert_eq!(ago(s(7199)), "119 min");
    assert_eq!(ago(s(7200)), "2 h 0 min");
    assert_eq!(ago(s(3 * 3600 + 25 * 60)), "3 h 25 min");
    assert_eq!(ago(s(2 * 86_400)), "2 days");
}

/// The start says how long ago the file was written, so that the file an older stop left (a stop that could not
/// save leaves the one before) does not read as the last stop's: the line and the event's `age_s`.
/// Mutant: the age left out of the line.
#[test]
fn the_restore_line_says_how_long_ago_the_file_was_written() {
    let dir = fresh("age");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    ask(first, PROMPT, 4);
    stop(&a);
    let (_second, b) = start(Box::new(mock()), &dir, 1, true);
    assert!(
        said(&b, ", written ") && said(&b, " s ago in "),
        "{}",
        lines(&b)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stop request that arrives while the start restores the cache has begun the orderly stop: the server ends and
/// prints no `ready` before its `stopped`, as `docs/agents.md` says of a stop before `ready`; the cache it held is
/// still kept (`cache_kept` before `stopped`). A process of its own: it asks itself to stop 0.3 s into a restore
/// that takes 1.5 s. Mutant: `ready` printed whatever the start's end found.
#[cfg(unix)]
#[test]
fn a_stop_that_arrives_while_the_start_restores_prints_no_ready() {
    const NAME: &str = "api::restartcache::keep_tests::\
                        a_stop_that_arrives_while_the_start_restores_prints_no_ready";
    const FRESH: &str = "a-fresh-process-for-the-restore-stop";
    if let Some(dir) = std::env::args().skip_while(|a| a != FRESH).nth(1) {
        crate::event::enable();
        let hooks = FileHooks::new();
        hooks.read_delay_ms.store(1500, Ordering::SeqCst);
        let mut config = mock_config();
        config.slot_save_path = Some(PathBuf::from(dir));
        let server = Server::bind_with(
            "127.0.0.1:0",
            Box::new(mock().with_file_hooks(hooks)),
            config,
            SlotConfig {
                parallel: 1,
                ..SlotConfig::default()
            },
        )
        .expect("bind");
        let me = std::process::id();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            os::request_stop(me, os::StopCause::Terminate).expect("the stop request");
        });
        let _ = server.run();
        std::process::exit(2);
    }
    let dir = fresh("restorestop");
    let (first, a) = start(Box::new(mock()), &dir, 1, true);
    ask(first, PROMPT, 4);
    stop(&a);
    let mut command = std::process::Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args(["--exact", NAME, FRESH])
        .arg(&dir)
        .arg("--nocapture")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let out = os::spawn(&mut command)
        .and_then(std::process::Child::wait_with_output)
        .expect("the fresh process");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{err}");
    let text = String::from_utf8_lossy(&out.stdout);
    let events: Vec<String> = text
        .lines()
        .filter(|l| l.starts_with('{'))
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| v["event"].as_str().map(str::to_owned))
        .collect();
    assert!(
        !events.iter().any(|e| e == "ready"),
        "a server that is ending said ready: {events:?}\n{err}"
    );
    assert_eq!(
        events.last().map(String::as_str),
        Some("stopped"),
        "{events:?}"
    );
    let at = |name: &str| events.iter().position(|e| e == name);
    assert!(
        at("cache_kept").is_some_and(|k| k < at("stopped").expect("stopped")),
        "{events:?}\n{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ----------------------------------------------------------- a stop with a request running

/// The `content` pieces of a streamed `/completion` answer, joined.
fn streamed(text: &str) -> String {
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["content"].as_str().map(str::to_owned))
        .collect()
}

/// The ids and the state bytes' ids of entry `i` of [`KEPT`]: what the slot said it held and what the
/// engine's own bytes hold.
fn entry_ids(dir: &Path, i: usize, ctx: usize) -> (Vec<u32>, Vec<u32>) {
    let root = CacheRoot::new(dir).expect("the folder");
    let mut file = root.open(KEPT).expect("the kept file");
    let mut r = file.entry(i).expect("the entry");
    let held = r.read_held(ctx).expect("the ids");
    let n = r.remaining();
    let mut bytes = Vec::new();
    (&mut r).take(n).read_to_end(&mut bytes).expect("the state");
    // The mock's state: a 4-byte tag, a u32 version, a u64 count, then the ids, little endian.
    let state = bytes[16..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    (held.ids, state)
}

/// A stop with a request running halts it and then saves the slot as the engine held it: the entry's ids are the
/// state's ids position for position, they are the prompt and the tokens the client was streamed (the last sampled
/// token, not yet fed, may be missing), the stop line leaves nothing out, and a restart puts the entry back with
/// the tokens it had. Mutant: the slot's ids one short of the engine's state (the two disagree).
#[test]
fn a_stop_with_a_request_running_saves_what_the_engine_held() {
    let dir = fresh("running");
    let hooks = FileHooks::new();
    hooks.step_delay_ms.store(25, Ordering::SeqCst);
    let (addr, state) = start(
        Box::new(mock().with_file_hooks(Arc::clone(&hooks))),
        &dir,
        1,
        true,
    );
    let client = running(addr, 400);
    wait_decoded(addr, 8);
    stop(&state);
    let (status, text) = client.join().expect("the client");
    let received = streamed(&text);
    assert!(
        !received.is_empty(),
        "the client saw tokens before the halt: {status} {text}"
    );
    assert!(
        !said(&state, "left out"),
        "the running slot was saved, not left out: {}",
        lines(&state)
    );
    let entries = kept(&dir);
    assert_eq!(entries.len(), 1, "{entries:?} {}", lines(&state));
    assert_eq!(entries[0].0, "restart-slot-0");

    let (ids, state_ids) = entry_ids(&dir, 0, 4096);
    assert_eq!(
        ids, state_ids,
        "the ids the slot held are the ids the engine's state holds"
    );
    assert_eq!(entries[0].1 as usize, ids.len());
    let decoded = MockTokenizer.decode(&ids);
    let generated = decoded
        .split_once(PROMPT)
        .expect("the prompt's ids are the head of the slot")
        .1;
    assert!(
        !generated.is_empty() && received.starts_with(generated),
        "the generated ids {generated:?} are what the client was streamed {received:?}"
    );
    assert!(
        received.len() - generated.len() <= 8,
        "at most the one token sampled and not yet fed is missing: {generated:?} of {received:?}"
    );

    let (second, b) = start(Box::new(mock()), &dir, 1, true);
    assert!(
        said(&b, &format!("restored 1 entry ({} tokens, ", ids.len())),
        "{}",
        lines(&b)
    );
    let follow = format!("{PROMPT}{generated} and then");
    assert_eq!(
        ask(second, &follow, 4)["timings"]["cache_n"],
        ids.len(),
        "the saved state is served from the cache"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
