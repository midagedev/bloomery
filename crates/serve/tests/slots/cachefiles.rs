//! Gate: `POST /cache/save`, `POST /cache/load`, `GET /cache/files` and `POST /cache/files/delete` over the mock
//! engine: a named cache saved to a file under `--slot-save-path`, a NEW server loading it, and a request that
//! begins with the entry served from the loaded state (`cache_n` the entry's tokens, the prefix run as 0 rows);
//! every refusal named and made before the engine sees a byte of the file (the mock counts the calls the
//! engine takes); an entry that appears whole or not at all; a file that is never half written (a crash in
//! the middle of a save leaves the old file, a leftover temporary name is no file of the listing); a link
//! at the target or in the folder refused; the file's mode 0600; one lock per file (two saves to one name
//! serialise, a load never reads a file a save replaces); a load that holds the board against a clear; a
//! listing that pages past the container's bound; an entry with images refused by a server of another
//! encoder; and the `/slots` save written the same private way. The seats' own state bytes are the seats'
//! serve gates'.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use serve::cachefile::{Build, CacheRoot, EntryKind, EntrySpec, Messages, Parent, SaveOptions};
use serve::flag::ApiKeys;
use serve::media::Held;
use serve::{FileHooks, MockEngine, SlotConfig};

use super::config;
use crate::assert_error;
use crate::common::{Reply, call, call_headers, drop_dir, fresh_dir, get, post};

/// The prompt cache's room: 1 MiB, far past what a mock state holds.
const ROOM: u64 = 1 << 20;

/// One server of the mock with `hooks` and the cache room `ram`, its cache folder `dir`.
fn start_with(engine: MockEngine, dir: &Path, keys: ApiKeys) -> SocketAddr {
    start_keeping(engine, dir, keys, true)
}

/// [`start_with`], the restart keep (`serve::Server::with_cache_keep`) on or off. A server with the keep on resolves
/// its cache folder at its start, which sweeps the folder's leftover partials there; a gate of the routes' own first use
/// of a folder starts one with it off.
fn start_keeping(engine: MockEngine, dir: &Path, keys: ApiKeys, keep: bool) -> SocketAddr {
    let mut cfg = config(Some(dir));
    cfg.api_keys = keys;
    serve::Server::bind_with(
        "127.0.0.1:0",
        Box::new(engine),
        cfg,
        SlotConfig {
            parallel: 1,
            ..SlotConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("bind: {e}"))
    .with_cache_keep(keep)
    .spawn()
    .expect("spawn")
}

fn start(dir: &Path) -> SocketAddr {
    start_with(
        MockEngine::new(4096).with_cache_ram(ROOM),
        dir,
        ApiKeys::default(),
    )
}

/// A server whose engine counts and bends its cache file calls.
fn start_hooked(dir: &Path, ram: u64) -> (SocketAddr, Arc<FileHooks>) {
    let hooks = FileHooks::new();
    let engine = MockEngine::new(4096)
        .with_cache_ram(ram)
        .with_file_hooks(Arc::clone(&hooks));
    (start_with(engine, dir, ApiKeys::default()), hooks)
}

/// A greedy `/completion` of `prompt`, `n` tokens.
fn ask(addr: SocketAddr, prompt: &str, n: usize) -> Value {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": n, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()
}

fn save(addr: SocketAddr, body: &Value) -> Reply {
    post(addr, "/cache/save", body)
}

fn load(addr: SocketAddr, body: &Value) -> Reply {
    post(addr, "/cache/load", body)
}

/// The slot's held sequence saved as `name` in `file`; the entry's tokens.
fn save_slot(addr: SocketAddr, file: &str, name: &str) -> u64 {
    let r = save(addr, &json!({"slot": 0, "name": name, "file": file}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["entries"][0]["name"], name, "{v}");
    assert_eq!(v["entries"][0]["kind"], "slot", "{v}");
    v["entries"][0]["tokens"].as_u64().expect("tokens")
}

fn file_path(dir: &Path, file: &str) -> PathBuf {
    dir.join(format!("{file}.bcache"))
}

/// The names `GET /cache` lists as named caches.
fn named(addr: SocketAddr) -> Vec<String> {
    let v = get(addr, "/cache").json();
    let mut names: Vec<String> = v["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter_map(|e| e["name"].as_str().map(str::to_owned))
        .collect();
    names.sort();
    names
}

/// The mock engine's own entry in a listing, by file.
fn listed<'a>(files: &'a Value, file: &str) -> &'a Value {
    files["files"]
        .as_array()
        .and_then(|fs| fs.iter().find(|f| f["file"] == file))
        .unwrap_or_else(|| panic!("no {file} in {files}"))
}

/// A prompt long enough to hold several tokens of the mock's byte vocabulary.
const PROMPT: &str = "the cat sat on the mat and the dog sat on the log and the ";

/// Save a slot, start a NEW server over the same folder, load, and a request that begins with the entry
/// reads the entry's prefix as `cache_n` and runs none of it as rows. The file's entry, the listing's
/// `loadable`, the loaded entry's name and pin, and the engine asked once, are checked on the way.
/// Mutants: the load inserts the state but not its ids (`cache_n` 0), the engine's bytes dropped on the
/// way into `read_saved` (the request reads a state of 0 positions).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_file_round_trip_serves_the_prefix_from_a_new_server() {
    let dir = fresh_dir("cachefile-round-trip");
    let first = start(&dir);
    let asked = ask(first, PROMPT, 4);
    let n_prompt = asked["timings"]["prompt_n"].as_u64().expect("prompt_n");
    let tokens = save_slot(first, "work", "base");
    assert!(tokens >= n_prompt, "the slot holds {tokens} of {n_prompt}+");
    assert!(file_path(&dir, "work").is_file());

    let (second, hooks) = start_hooked(&dir, ROOM);
    let files = get(second, "/cache/files").json();
    let f = listed(&files, "work");
    assert_eq!(f["loadable"], true, "{f}");
    assert_eq!(
        f["entries"][0]["pinned"], true,
        "a saved entry is pinned: {f}"
    );
    assert_eq!(f["entries"][0]["name"], "base", "{f}");
    assert_eq!(f["entries"][0]["tokens"], tokens, "{f}");
    assert!(f["entries"][0].get("ids").is_none() && f["entries"][0].get("messages").is_none());
    assert_eq!(
        named(second),
        Vec::<String>::new(),
        "a fresh server holds no cache"
    );

    let r = load(second, &json!({"file": "work"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["loaded"][0]["name"], "base", "{v}");
    assert_eq!(v["loaded"][0]["tokens"], tokens, "{v}");
    assert_eq!(v["skipped"], json!([]), "{v}");
    for t in ["read_ms", "insert_ms", "engine_ms"] {
        assert!(v["timings"][t].is_number(), "{t} in {v}");
    }
    assert!(v["timings"].get("verify_ms").is_none(), "{v}");
    assert_eq!(v["evicted"], json!([]), "{v}");
    assert_eq!(v["loaded"][0]["prefix_reuse"], true, "{v}");
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        1,
        "the engine reads the entry once"
    );
    assert_eq!(named(second), ["base"]);
    let listing = get(second, "/cache").json();
    let entry = listing["entries"]
        .as_array()
        .and_then(|es| es.iter().find(|e| e["name"] == "base"))
        .expect("the loaded entry");
    assert_eq!(entry["pinned"], true, "{entry}");
    assert_eq!(entry["tokens"], tokens, "{entry}");

    // A request that begins with the entry (its prompt and what it answered, then a question): the whole
    // entry comes from the state and none of its prefix runs as rows; the answer is the one an
    // uninterrupted run (a server that never saw the file) gives.
    let follow = format!(
        "{PROMPT}{} and then",
        asked["content"].as_str().expect("content")
    );
    let loaded = ask(second, &follow, 6);
    let cache_n = loaded["timings"]["cache_n"].as_u64().expect("cache_n");
    assert_eq!(
        cache_n, tokens,
        "the entry's {tokens} positions are the request's cache_n: {loaded}"
    );
    let prompt_n = loaded["timings"]["prompt_n"].as_u64().expect("prompt_n");
    let plain = start(&fresh_dir("cachefile-round-trip-plain"));
    let uninterrupted = ask(plain, &follow, 6);
    assert_eq!(uninterrupted["timings"]["cache_n"], 0, "{uninterrupted}");
    assert_eq!(
        uninterrupted["timings"]["prompt_n"]
            .as_u64()
            .expect("prompt_n"),
        prompt_n + tokens,
        "the uninterrupted run runs the prefix as rows too: {uninterrupted}"
    );
    assert_eq!(
        loaded["content"], uninterrupted["content"],
        "the loaded state answers as the run that never stopped"
    );
    drop_dir(&dir);
}

/// The error object of a refusal: its status, its name (`error.type`) and, as named, the part of the message.
fn refused(r: &Reply, status: u16, name: &str, part: &str) -> Value {
    assert_eq!(r.status, status, "{}", r.body);
    assert_error(r, status, name, part);
    r.json()["error"].clone()
}

/// A folder holding the file `work` of one slot's `PROMPT` (4 tokens) and its tokens.
fn made(test: &str) -> (PathBuf, u64) {
    let dir = fresh_dir(test);
    let a = start(&dir);
    ask(a, PROMPT, 4);
    let tokens = save_slot(a, "work", "base");
    (dir, tokens)
}

/// The refusals of a load, each before the engine sees a byte: a file that is not there, a truncated
/// file, a flipped byte in an entry's chunk, a flipped byte of the trailer, and a file of the folder that is
/// no cache file. The one read pass holds every chunk to its crc32 before any entry is handed to the engine
/// (the mock counts the engine's calls), the server keeps serving and holds no cache, and the old `verify`
/// field is refused by name, not ignored. Mutants: the engine asked before the entry's chunks are read, a
/// chunk's checksum compared after the entry is handed on or not at all (the flipped chunk byte loads).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_refuses_a_damaged_file_before_the_engine_sees_a_byte() {
    let (dir, _) = made("cachefile-corrupt");
    let good = fs::read(file_path(&dir, "work")).expect("the file");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    let r = load(addr, &json!({"file": "nothere"}));
    refused(&r, 404, "cache_not_found", "nothere");

    let damaged: [(&str, Vec<u8>); 3] = [
        ("truncated", good[..good.len() - 7].to_vec()),
        ("flipped chunk byte", {
            let mut b = good.clone();
            b[40] ^= 0x55;
            b
        }),
        ("flipped trailer byte", {
            let mut b = good.clone();
            let last = b.len() - 1;
            b[last] ^= 0x01;
            b
        }),
    ];
    for (what, bytes) in damaged {
        fs::write(file_path(&dir, "bad"), &bytes).expect("the damaged file");
        let r = load(addr, &json!({"file": "bad"}));
        let e = refused(&r, 422, "cache_corrupt", "");
        assert!(e["message"].as_str().is_some(), "{what}: {e}");
        assert_eq!(
            hooks.read_calls.load(SeqCst),
            0,
            "{what}: the engine saw a byte"
        );
        assert_eq!(
            named(addr),
            Vec::<String>::new(),
            "{what}: an entry appeared"
        );
        // The listing reads the manifest and the trailer, not the chunks: a damaged chunk is the load's.
        let listed_bad = get(addr, "/cache/files").json();
        if what != "flipped chunk byte" {
            assert_eq!(
                listed(&listed_bad, "bad")["loadable"],
                false,
                "{what}: {listed_bad}"
            );
        }
    }
    fs::write(file_path(&dir, "notcache"), b"this is no cache file").expect("a stray file");
    refused(
        &load(addr, &json!({"file": "notcache"})),
        422,
        "cache_corrupt",
        "",
    );
    assert_eq!(hooks.read_calls.load(SeqCst), 0);
    // The server serves, and the good file still loads whole.
    let r = load(addr, &json!({"file": "work"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(hooks.read_calls.load(SeqCst), 1);
    for verify in ["full", "frames", "most"] {
        refused(
            &load(addr, &json!({"file": "work", "verify": verify})),
            400,
            "invalid_request_error",
            "verify",
        );
    }
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        1,
        "a refused field loads nothing"
    );
    drop_dir(&dir);
}

/// A server of another model refuses the file by name with both identities, field by field, and the
/// context rule in words; the engine was not asked. `GET /cache/files` says `loadable:false` with the
/// differing fields. Mutants: the identity check dropped (the load succeeds), `differs` left empty.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_refuses_another_identity_naming_both() {
    let (dir, _) = made("cachefile-identity");
    let own = MockEngine::new(4096).own_identity();
    let mut other = own.clone();
    other.n_vocab += 1;
    other.digest = format!("sha256:{}", "7".repeat(64));
    let hooks = FileHooks::new();
    let engine = MockEngine::new(4096)
        .with_cache_ram(ROOM)
        .with_file_hooks(Arc::clone(&hooks))
        .with_cache_identity(other.clone());
    let addr = start_with(engine, &dir, ApiKeys::default());
    let r = load(addr, &json!({"file": "work"}));
    let e = refused(&r, 409, "cache_identity_mismatch", "");
    let fields: Vec<&str> = e["differs"]
        .as_array()
        .expect("differs")
        .iter()
        .map(|d| d["field"].as_str().expect("field"))
        .collect();
    assert!(
        fields.contains(&"n_vocab") && fields.contains(&"digest"),
        "{e}"
    );
    assert_eq!(e["file"]["n_vocab"], own.n_vocab, "{e}");
    assert_eq!(e["server"]["n_vocab"], other.n_vocab, "{e}");
    assert_eq!(e["layer"], "container", "{e}");
    assert_eq!(hooks.read_calls.load(SeqCst), 0, "the engine was asked");
    assert_eq!(named(addr), Vec::<String>::new());
    let files = get(addr, "/cache/files").json();
    let f = listed(&files, "work");
    assert_eq!(f["loadable"], false, "{f}");
    assert!(
        f["mismatch"].as_array().is_some_and(|m| !m.is_empty()),
        "{f}"
    );

    // Another context size is its own named rule: a state opens only in a context of the size it was
    // saved in.
    let engine = MockEngine::new(2048).with_cache_ram(ROOM);
    let addr = start_with(engine, &dir, ApiKeys::default());
    let e = refused(
        &load(addr, &json!({"file": "work"})),
        409,
        "cache_identity_mismatch",
        "--ctx-size",
    );
    assert!(
        e["differs"]
            .as_array()
            .expect("differs")
            .iter()
            .any(|d| d["field"] == "ctx"),
        "{e}"
    );
    drop_dir(&dir);
}

/// The cache's room: a load that does not fit refuses by name with the bytes, evicts no pinned cache and
/// loads nothing (all or none); `names` picks the ones that fit; a name taken is `cache_exists` until
/// `overwrite` says to replace it. Mutants: a pinned cache evicted for the load, the early budget check
/// read off the unpinned bytes.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_over_budget_loses_nothing_and_names_pick() {
    let dir = fresh_dir("cachefile-budget");
    let a = start(&dir);
    ask(a, PROMPT, 4);
    let t_a = save_slot(a, "fa", "a");
    ask(
        a,
        "a different prompt that is a good deal longer than the first one was, to hold more",
        4,
    );
    let t_b = save_slot(a, "fb", "b");
    // One file of both: load each into a roomy server, save them by name.
    let roomy = start(&dir);
    assert_eq!(load(roomy, &json!({"file": "fa"})).status, 200);
    assert_eq!(load(roomy, &json!({"file": "fb"})).status, 200);
    let r = save(roomy, &json!({"names": ["a", "b"], "file": "both"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["entries"].as_array().expect("entries").len(), 2);

    // Room for one of the two, not both: the state of a is 16 + 4 * tokens bytes.
    let (bytes_a, bytes_b) = (16 + 4 * t_a, 16 + 4 * t_b);
    let (addr, hooks) = start_hooked(&dir, bytes_a.max(bytes_b) + 8);
    // PIN(2026-12-08): the lead's decision after the fork review — one status for one meaning; the route
    // has not shipped in a release. `cache_over_budget` is 413 here as on `POST /cache/fork` (was 422).
    let e = refused(
        &load(addr, &json!({"file": "both"})),
        413,
        "cache_over_budget",
        "nothing was evicted",
    );
    assert!(e["needed_bytes"].as_u64() >= Some(bytes_a + bytes_b), "{e}");
    assert_eq!(named(addr), Vec::<String>::new(), "all or none");
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        0,
        "refused before the engine"
    );
    // `names` picks one: the other is skipped by name.
    let r = load(addr, &json!({"file": "both", "names": ["a"]}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["loaded"].as_array().expect("loaded").len(), 1, "{v}");
    assert_eq!(v["skipped"][0]["name"], "b", "{v}");
    assert_eq!(named(addr), ["a"]);
    // A pinned cache is never evicted for another: b does not fit beside a, and a stays.
    // PIN(2026-12-08): as above, 413 (was 422).
    let e = refused(
        &load(addr, &json!({"file": "fb"})),
        413,
        "cache_over_budget",
        "pinned",
    );
    assert!(e["pinned_bytes"].as_u64() >= Some(bytes_a), "{e}");
    assert_eq!(named(addr), ["a"], "the pinned cache left for another");
    // A name taken: refused, nothing changed; with `overwrite` it is replaced by the file's.
    refused(
        &load(addr, &json!({"file": "fa"})),
        409,
        "cache_exists",
        "overwrite",
    );
    assert_eq!(
        load(addr, &json!({"file": "fa", "overwrite": true})).status,
        200
    );
    assert_eq!(named(addr), ["a"]);
    refused(
        &load(addr, &json!({"file": "both", "names": ["zzz"]})),
        404,
        "cache_not_found",
        "zzz",
    );
    drop_dir(&dir);
}

/// A save that stops between the temporary file and the rename leaves the old file whole and no
/// `*.bcache` that is half written; a temporary name left by a process that died is no file of the
/// listing, and the listing's and the load's view of the old file is unchanged. Mutants: the save
/// written in place (the old file is lost), the rename before the write is complete.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_save_that_stops_leaves_the_old_file() {
    let dir = fresh_dir("cachefile-crash");
    let (first, hooks) = start_hooked(&dir, ROOM);
    ask(first, PROMPT, 4);
    let t_old = save_slot(first, "w", "base");
    let old = fs::read(file_path(&dir, "w")).expect("the file");
    ask(
        first,
        "a second conversation, longer than the first one by a good deal of words",
        4,
    );
    hooks.fail_write.store(true, SeqCst);
    let r = save(
        first,
        &json!({"slot": 0, "name": "base", "file": "w", "overwrite": true}),
    );
    refused(&r, 500, "cache_failed", "middle of a write");
    assert_eq!(
        fs::read(file_path(&dir, "w")).expect("the file"),
        old,
        "the old file changed"
    );
    let names: Vec<String> = fs::read_dir(&dir)
        .expect("the folder")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["w.bcache"], "a half file stayed: {names:?}");
    // A process that died left its temporary name: it is no file, listed or loaded.
    fs::write(dir.join(".bloomery-cache-4242-1..partial"), b"BLMC half").expect("a leftover");
    let (second, _) = start_hooked(&dir, ROOM);
    let files = get(second, "/cache/files").json();
    assert_eq!(
        files["files"].as_array().expect("files").len(),
        1,
        "{files}"
    );
    assert_eq!(
        listed(&files, "w")["entries"][0]["tokens"],
        t_old,
        "{files}"
    );
    assert_eq!(load(second, &json!({"file": "w"})).status, 200);
    drop_dir(&dir);
}

/// A name is one plain file name in the folder: a path, `..`, a `.bcache` suffix of its own are 400s
/// (`cache_invalid_name`), a link at the name is `cache_path_escape` for the save, the load and the delete
/// and the file it points to is never written, and a saved file is its owner's alone (mode 0600).
/// Mutants: the link followed, the mode left to the umask.
#[cfg(unix)]
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_files_refuse_links_and_paths_and_are_private() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = fresh_dir("cachefile-links");
    let elsewhere = fresh_dir("cachefile-links-outside");
    let addr = start(&dir);
    ask(addr, PROMPT, 4);
    let victim = elsewhere.join("victim.bcache");
    symlink(&victim, dir.join("link.bcache")).expect("a link");
    let body = json!({"slot": 0, "name": "x", "file": "link", "overwrite": true});
    refused(&save(addr, &body), 400, "cache_path_escape", "");
    assert!(!victim.exists(), "the save went through the link");
    refused(
        &load(addr, &json!({"file": "link"})),
        400,
        "cache_path_escape",
        "",
    );
    refused(
        &post(addr, "/cache/files/delete", &json!({"file": "link"})),
        400,
        "cache_path_escape",
        "",
    );
    assert!(
        dir.join("link.bcache").is_symlink(),
        "the delete removed the link"
    );
    for bad in ["../x", "a/b", "..", ".", "", "x.bcache"] {
        let r = save(addr, &json!({"slot": 0, "name": "x", "file": bad}));
        refused(&r, 400, "cache_invalid_name", "");
        refused(
            &load(addr, &json!({"file": bad})),
            400,
            "cache_invalid_name",
            "",
        );
        refused(
            &post(addr, "/cache/files/delete", &json!({"file": bad})),
            400,
            "cache_invalid_name",
            "",
        );
    }
    save_slot(addr, "mine", "x");
    let mode = fs::metadata(file_path(&dir, "mine"))
        .expect("the file")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "mode {mode:o}");
    let listing = get(addr, "/cache/files").json();
    assert!(
        listing["files"]
            .as_array()
            .expect("files")
            .iter()
            .all(|f| f["file"] != "link" || f["loadable"] == false),
        "{listing}"
    );
    drop_dir(&dir);
    drop_dir(&elsewhere);
}

/// One lock per file: two saves to one name run one after the other (never two writes at once); a load that
/// arrives while a save replaces the file waits and reads the new file whole, never the old one or a part
/// of the new. Mutants: the lock dropped (two writes at once; the load answers the old file).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_file_locks_serialise_saves_and_hold_a_load_back() {
    let dir = fresh_dir("cachefile-locks");
    let (first, hooks) = start_hooked(&dir, ROOM);
    ask(first, PROMPT, 4);
    let t_old = save_slot(first, "w", "base");
    ask(
        first,
        "a second conversation, longer than the first one by a good deal of words",
        4,
    );
    hooks.write_delay_ms.store(300, SeqCst);
    let body = json!({"slot": 0, "name": "base", "file": "w", "overwrite": true});
    let t0 = Instant::now();
    let racers: Vec<_> = (0..2)
        .map(|_| {
            let body = body.clone();
            thread::spawn(move || save(first, &body))
        })
        .collect();
    let replies: Vec<Reply> = racers
        .into_iter()
        .map(|h| h.join().expect("a save"))
        .collect();
    for r in &replies {
        assert_eq!(r.status, 200, "{}", r.body);
    }
    assert_eq!(
        hooks.max_writes_at_once.load(SeqCst),
        1,
        "two writes of one file ran at once"
    );
    assert!(
        t0.elapsed() >= Duration::from_millis(600),
        "{:?}",
        t0.elapsed()
    );
    let t_new = replies[0].json()["entries"][0]["tokens"]
        .as_u64()
        .expect("tokens");
    assert!(t_new > t_old);

    // A load during a save of the same file.
    let (second, _) = start_hooked(&dir, ROOM);
    ask(
        first,
        "a third conversation, on top of what the second held, and then still more words",
        4,
    );
    let saver = thread::spawn(move || save(first, &body));
    thread::sleep(Duration::from_millis(100));
    let r = load(second, &json!({"file": "w"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let t_third = saver.join().expect("the save").json()["entries"][0]["tokens"]
        .as_u64()
        .expect("tokens");
    assert_eq!(
        r.json()["loaded"][0]["tokens"],
        t_third,
        "the load read the file the save replaced"
    );
    drop_dir(&dir);
}

/// A clear that meets a load waits its turn on the engine thread, as the board orders them, and finds the
/// loaded entries whole: the load's engine step (the mock's read takes 500 ms there) is an action that holds
/// no slot ([`Reserve::Cache`]); the clear reserves every slot, which are free, at once, and runs after the
/// step, so it answers 200 and lists the loaded entry whole (its full tokens) among what it cleared, and
/// the entry is gone after it. No 503, no half entry: neither of the two sees the other half done. Mutants:
/// the clear running ahead of the step (its `cleared` is empty and the entry survives); the load's step
/// refused while the clear waits (a 503).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_clear_during_a_load_waits_its_turn() {
    let (dir, tokens) = made("cachefile-clear-load");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    hooks.read_delay_ms.store(500, SeqCst);
    let loader = thread::spawn(move || load(addr, &json!({"file": "work"})));
    thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    let r = call_headers(
        addr,
        "POST",
        "/cache/clear",
        &[],
        Some(r#"{"all":true,"pinned":true}"#),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        t0.elapsed() >= Duration::from_millis(200),
        "the clear ran at once, ahead of the load's step: {:?}",
        t0.elapsed()
    );
    let cleared = r.json()["cleared"].clone();
    assert_eq!(cleared.as_array().map(Vec::len), Some(1), "{cleared}");
    assert_eq!(cleared[0]["name"], "base", "{cleared}");
    assert_eq!(
        cleared[0]["tokens"], tokens,
        "the entry was whole: {cleared}"
    );
    let r = loader.join().expect("the load");
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["loaded"][0]["tokens"], tokens);
    assert_eq!(named(addr), Vec::<String>::new(), "gone after the clear");
    drop_dir(&dir);
}

/// `GET /cache/files` pages past the 4,096 files one page may look at: each page holds at most `limit`
/// files and a cursor, the pages hold every file once in order, and a `limit` past the bound is a 400;
/// `POST /cache/files/delete` removes a file and nothing else, and a file that is not there is a 404.
/// Mutants: the cursor repeating the last file, a page ignoring `limit`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_files_list_pages_past_the_containers_bound_and_delete_removes_one() {
    let (dir, _) = made("cachefile-paging");
    let one = fs::read(file_path(&dir, "work")).expect("the file");
    for i in 0..4100 {
        fs::write(dir.join(format!("f{i:05}.bcache")), &one).expect("a copy");
    }
    let addr = start(&dir);
    let mut seen = Vec::new();
    let mut after = String::new();
    let mut pages = 0;
    loop {
        let r = get(addr, &format!("/cache/files?limit=1000&after={after}"));
        assert_eq!(r.status, 200, "{}", r.body);
        let v = r.json();
        let page: Vec<String> = v["files"]
            .as_array()
            .expect("files")
            .iter()
            .map(|f| f["file"].as_str().expect("file").to_owned())
            .collect();
        assert!(page.len() <= 1000, "a page of {}", page.len());
        seen.extend(page);
        pages += 1;
        match v["next"].as_str() {
            Some(n) => after = n.to_owned(),
            None => break,
        }
        assert!(pages < 20, "the cursor does not advance");
    }
    assert_eq!(seen.len(), 4101, "every file once");
    let mut sorted = seen.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted, seen, "in order, none twice");
    let big = get(addr, "/cache/files?limit=4096").json();
    assert!(
        big["files"].as_array().expect("files").len() <= 4096,
        "the container's bound"
    );
    assert_eq!(get(addr, "/cache/files?limit=4097").status, 400);
    assert_eq!(get(addr, "/cache/files?limit=0").status, 400);
    // No `limit`: the default page is 100 files and a cursor.
    let first = get(addr, "/cache/files").json();
    assert_eq!(
        first["files"].as_array().map(Vec::len),
        Some(100),
        "{first}"
    );
    assert!(first["next"].is_string(), "{first}");

    let r = post(addr, "/cache/files/delete", &json!({"file": "f00007"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(!file_path(&dir, "f00007").exists());
    assert!(file_path(&dir, "f00008").exists(), "another file went");
    refused(
        &post(addr, "/cache/files/delete", &json!({"file": "f00007"})),
        404,
        "cache_not_found",
        "",
    );
    fs::remove_dir_all(&dir).expect("remove the folder");
}

/// An entry with images belongs to its encoder: a server of another image encoder (its mmproj digest) or
/// of none refuses the file by name and the engine is not asked; the same encoder loads it. Mutants: the
/// encoder left out of the identity check.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_file_with_images_is_refused_by_another_encoder() {
    let dir = fresh_dir("cachefile-media");
    let media_config = |dir: &Path| {
        let mut cfg = config(Some(dir));
        cfg.chat_template = crate::CONTENT_TEMPLATE.to_owned();
        cfg
    };
    let serve_media = |engine: MockEngine, dir: &Path| {
        serve::Server::bind_with(
            "127.0.0.1:0",
            Box::new(engine),
            media_config(dir),
            SlotConfig::default(),
        )
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
    };
    let (mock, _) = MockEngine::new(4096).with_cache_ram(ROOM).with_media();
    let own = mock.own_identity();
    let first = serve_media(mock, &dir);
    let r = post(
        first,
        "/v1/chat/completions",
        &crate::image_chat(&crate::png_url(crate::PNG_A)),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    save_slot(first, "pic", "img");

    // Another encoder: the mmproj digest differs.
    let hooks = FileHooks::new();
    let (mock, _) = MockEngine::new(4096).with_cache_ram(ROOM).with_media();
    let mut other = own.clone();
    other.encoder.as_mut().expect("an encoder").mmproj_digest =
        format!("sha256:{}", "9".repeat(64));
    let addr = serve_media(
        mock.with_file_hooks(Arc::clone(&hooks))
            .with_cache_identity(other),
        &dir,
    );
    let e = refused(
        &load(addr, &json!({"file": "pic"})),
        409,
        "cache_identity_mismatch",
        "",
    );
    assert!(
        e["differs"]
            .as_array()
            .expect("differs")
            .iter()
            .any(|d| d["field"]
                .as_str()
                .is_some_and(|f| f.contains("encoder") || f.contains("mmproj"))),
        "{e}"
    );
    assert_eq!(
        e["file"]["encoder"]["mmproj"],
        own.encoder.as_ref().expect("encoder").mmproj_digest,
        "{e}"
    );
    assert_eq!(hooks.read_calls.load(SeqCst), 0);
    // A server with no image input at all.
    let plain = start_hooked(&dir, ROOM);
    refused(
        &load(plain.0, &json!({"file": "pic"})),
        409,
        "cache_identity_mismatch",
        "",
    );
    assert_eq!(plain.1.read_calls.load(SeqCst), 0);
    // The same encoder takes it, and the entry's images come back with it.
    let (mock, _) = MockEngine::new(4096).with_cache_ram(ROOM).with_media();
    let same = serve_media(mock, &dir);
    let r = load(same, &json!({"file": "pic"}));
    assert_eq!(r.status, 200, "{}", r.body);
    drop_dir(&dir);
}

/// The `/slots` save is written as a cache file is: a private file (mode 0600), through a temporary name
/// renamed over the target, a link at the target refused by name (the file it points to untouched), and the
/// restore of what it saved unchanged.
/// Mutants: `File::create` for the temporary (mode of the umask), the link replaced by the rename.
#[cfg(unix)]
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_slot_save_is_private_and_refuses_a_link_at_its_target() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = fresh_dir("cachefile-slotsave");
    let outside = fresh_dir("cachefile-slotsave-outside");
    let addr = start(&dir);
    ask(addr, PROMPT, 4);
    let slot = |action: &str, filename: &str| {
        post(
            addr,
            &format!("/slots/0?action={action}"),
            &json!({"filename": filename}),
        )
    };
    let r = slot("save", "kv.bin");
    assert_eq!(r.status, 200, "{}", r.body);
    let mode = fs::metadata(dir.join("kv.bin"))
        .expect("the file")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "mode {mode:o}");
    let leftovers: Vec<String> = fs::read_dir(&dir)
        .expect("the folder")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("partial"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    // A link at the target: refused, and what it points to is untouched.
    let target = outside.join("target.bin");
    fs::write(&target, b"untouched").expect("a file");
    symlink(&target, dir.join("link.bin")).expect("a link");
    let r = slot("save", "link.bin");
    assert_ne!(r.status, 200, "{}", r.body);
    assert!(r.body.contains("symbolic link"), "{}", r.body);
    assert_eq!(fs::read(&target).expect("the target"), b"untouched");
    assert!(dir.join("link.bin").is_symlink(), "the link was replaced");
    // The restore of what it saved: the slot answers as before.
    let r = slot("restore", "kv.bin");
    assert_eq!(r.status, 200, "{}", r.body);
    drop_dir(&dir);
    drop_dir(&outside);
}

/// Without a cache folder the routes refuse by name; a read-scope key lists the files and cannot save,
/// load or delete; an engine with no cache file attached refuses by name and says where the table is.
/// Mutants: `GET /cache/files` out of the read scope, a write route into it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_file_routes_need_a_folder_a_scope_and_an_engine_that_writes_state() {
    let plain = {
        let engine = MockEngine::new(4096).with_cache_ram(ROOM);
        serve::Server::bind_with(
            "127.0.0.1:0",
            Box::new(engine),
            config(None),
            SlotConfig::default(),
        )
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
    };
    for (method, path, body) in [
        ("POST", "/cache/save", Some(r#"{"all":true,"file":"x"}"#)),
        ("POST", "/cache/load", Some(r#"{"file":"x"}"#)),
        ("GET", "/cache/files", None),
        ("POST", "/cache/files/delete", Some(r#"{"file":"x"}"#)),
    ] {
        let r = call(plain, method, path, body);
        refused(&r, 501, "cache_dir_not_set", "");
    }

    let dir = fresh_dir("cachefile-scope");
    let keys_file = dir.join("keys");
    fs::write(&keys_file, "sk-look scope=read\nsk-root\n").expect("the key file");
    let mut keys = ApiKeys::default();
    keys.add("--api-key-file", &keys_file.display().to_string())
        .unwrap_or_else(|e| panic!("keys: {e}"));
    let folder = dir.join("files");
    fs::create_dir(&folder).expect("the cache folder");
    let addr = start_with(MockEngine::new(4096).with_cache_ram(ROOM), &folder, keys);
    let with = |key: &str, method: &str, path: &str, body: Option<&str>| {
        let bearer = format!("Bearer {key}");
        call_headers(addr, method, path, &[("Authorization", &bearer)], body)
    };
    assert_eq!(with("sk-look", "GET", "/cache/files", None).status, 200);
    for (path, body) in [
        ("/cache/save", r#"{"all":true,"file":"x"}"#),
        ("/cache/load", r#"{"file":"x"}"#),
        ("/cache/files/delete", r#"{"file":"x"}"#),
    ] {
        assert_eq!(
            with("sk-look", "POST", path, Some(body)).status,
            403,
            "{path}"
        );
    }
    assert_eq!(
        with("sk-root", "POST", "/cache/load", Some(r#"{"file":"x"}"#)).status,
        404
    );
    assert_eq!(call(addr, "GET", "/cache/files", None).status, 401);

    let engine = MockEngine::new(4096)
        .with_cache_ram(ROOM)
        .without_cache_file();
    let addr = start_with(engine, &folder, ApiKeys::default());
    refused(
        &load(addr, &json!({"file": "x"})),
        501,
        "cache_unsupported",
        "support.tsv",
    );
    refused(
        &save(addr, &json!({"all": true, "file": "x"})),
        501,
        "cache_unsupported",
        "support.tsv",
    );
    let v = get(addr, "/cache/files").json();
    assert_eq!(v["files"], json!([]), "{v}");
    drop_dir(&dir);
}

/// The three routes that write take the gates `POST /cache/clear` takes, in its order: a request from a web page
/// (a foreign `Origin`, no key) is a 403 `cross_origin_write` that did nothing (no file written, nothing
/// loaded, the file still there), its preflight is a 403 without `Access-Control-Allow-Origin`, and a local
/// origin passes. The clear is the reference in every clause. (A peer that is no loopback is the unit test of
/// `cachestore`'s: a test over TCP has a loopback peer; a key without `admin` is
/// `hw_cache_file_routes_need_a_folder_a_scope_and_an_engine_that_writes_state`.) Mutants: the gate never run
/// (`write_gate` always Ok): the saves, loads and deletes run; a route missing from `writes_state`: its
/// preflight answers 204.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_write_routes_take_the_clears_gates() {
    let (dir, _) = made("cachefile-origin");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    let evil = [("Origin", "http://evil.example")];
    let routes = [
        ("/cache/clear", r#"{"all":true,"pinned":true}"#),
        ("/cache/save", r#"{"slot":0,"name":"x","file":"made"}"#),
        ("/cache/load", r#"{"file":"work"}"#),
        ("/cache/files/delete", r#"{"file":"work"}"#),
    ];
    for (path, body) in routes {
        let r = call_headers(addr, "POST", path, &evil, Some(body));
        refused(&r, 403, "cross_origin_write", "evil.example");
        let pre = call_headers(
            addr,
            "OPTIONS",
            path,
            &[
                ("Origin", "http://evil.example"),
                ("Access-Control-Request-Method", "POST"),
            ],
            None,
        );
        assert_eq!(pre.status, 403, "{path}: {}", pre.body);
        assert!(
            pre.header("access-control-allow-origin").is_none(),
            "{path}: {:?}",
            pre.headers
        );
        assert_eq!(
            call_headers(
                addr,
                "OPTIONS",
                path,
                &[("Origin", "http://localhost")],
                None
            )
            .status,
            204,
            "{path}: a local page's preflight passes"
        );
    }
    assert!(file_path(&dir, "work").is_file(), "the delete went through");
    assert!(!file_path(&dir, "made").exists(), "the save went through");
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        0,
        "the load reached the engine"
    );
    assert_eq!(
        named(addr),
        Vec::<String>::new(),
        "the load put an entry in"
    );

    // A local page, and a client that sets no Origin at all, pass every gate.
    let local = [("Origin", "http://127.0.0.1:3000")];
    let r = call_headers(
        addr,
        "POST",
        "/cache/load",
        &local,
        Some(r#"{"file":"work"}"#),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let r = call_headers(
        addr,
        "POST",
        "/cache/save",
        &local,
        Some(r#"{"names":["base"],"file":"made"}"#),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(file_path(&dir, "made").is_file());
    let r = call_headers(
        addr,
        "POST",
        "/cache/files/delete",
        &[],
        Some(r#"{"file":"made"}"#),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    drop_dir(&dir);
}

/// A file's name follows the entry names' rule (`slotfile::valid_cache_name`) and the extension rule on every
/// route: the review's names (a right-to-left override, a zero-width joiner, a Hangul filler, a decomposed
/// letter, a leading dot, a device name, an id spelling) are 400 `cache_invalid_name` for the save, the load
/// and the delete, and nothing is written. `Work` and `work` are one name: a save under the second while the
/// first is there is 409 `cache_exists` (one file on macOS and Windows), and the per-file lock keys by the
/// lowercase form, so two saves under the two spellings run one after the other. Mutants: the file rule alone
/// (the names are saved); the lock keyed by the name as given (two writes at once).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_file_names_follow_the_entry_name_rule_and_case_is_one_name() {
    let dir = fresh_dir("cachefile-names");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    ask(addr, PROMPT, 4);
    for bad in [
        "evil\u{202e}gnp",
        "a\u{200d}b",
        "x\u{3164}y",
        "e\u{301}",
        ".hidden",
        "CONIN$",
        "con",
        "p12",
    ] {
        refused(
            &save(addr, &json!({"slot": 0, "name": "x", "file": bad})),
            400,
            "cache_invalid_name",
            "",
        );
        refused(
            &load(addr, &json!({"file": bad})),
            400,
            "cache_invalid_name",
            "",
        );
        refused(
            &post(addr, "/cache/files/delete", &json!({"file": bad})),
            400,
            "cache_invalid_name",
            "",
        );
    }
    let strays: Vec<_> = fs::read_dir(&dir)
        .expect("the folder")
        .filter_map(|e| e.ok())
        .collect();
    assert!(strays.is_empty(), "a refused name wrote {strays:?}");

    save_slot(addr, "Work", "base");
    let twin = save(
        addr,
        &json!({"slot": 0, "name": "base", "file": "work", "overwrite": true}),
    );
    refused(&twin, 409, "cache_exists", "letter case");
    // Both spellings are one lock: two saves of a name no file has yet, under its two spellings at once, never
    // write at once, and the second finds the first's file as its twin.
    hooks.write_delay_ms.store(300, SeqCst);
    let racers: Vec<_> = ["Alpha", "ALPHA"]
        .into_iter()
        .map(|f| {
            let body = json!({"slot": 0, "name": "base", "file": f});
            thread::spawn(move || save(addr, &body))
        })
        .collect();
    let mut statuses: Vec<u16> = racers
        .into_iter()
        .map(|h| h.join().expect("a save").status)
        .collect();
    statuses.sort_unstable();
    assert_eq!(
        hooks.max_writes_at_once.load(SeqCst),
        1,
        "two spellings of one name wrote at once: {statuses:?}"
    );
    assert_eq!(statuses, [200, 409], "one file, one refusal");
    drop_dir(&dir);
}

/// No answer carries a path of the server: the listing's error for a link in the folder, and each route's
/// refusal for a link, a folder of the name, a missing file and a name that is no file, say the file by its
/// cache name, never the folder's absolute path (the cache root is the operator's, a READ key sees the
/// listing). Mutants: `Display` for the answer (`shown()` unused); the listing's `error.message` as before.
#[cfg(unix)]
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_answers_never_name_a_server_path() {
    use std::os::unix::fs::symlink;
    let dir = fresh_dir("cachefile-nopath");
    let outside = fresh_dir("cachefile-nopath-outside");
    let addr = start(&dir);
    ask(addr, PROMPT, 4);
    symlink(outside.join("target.bcache"), dir.join("lnk.bcache")).expect("a link");
    fs::create_dir(dir.join("fold.bcache")).expect("a folder of a file's name");
    let canon = fs::canonicalize(&dir).expect("canonical");
    let mut texts: Vec<String> = Vec::new();
    texts.push(get(addr, "/cache/files").body);
    for file in ["lnk", "fold"] {
        texts.push(
            save(
                addr,
                &json!({"slot": 0, "name": "x", "file": file, "overwrite": true}),
            )
            .body,
        );
        texts.push(load(addr, &json!({"file": file})).body);
        texts.push(post(addr, "/cache/files/delete", &json!({"file": file})).body);
    }
    texts.push(load(addr, &json!({"file": "missing"})).body);
    let listing = get(addr, "/cache/files").json();
    let lnk = listed(&listing, "lnk");
    assert_eq!(lnk["loadable"], false, "{lnk}");
    let message = lnk["error"]["message"].as_str().expect("the error message");
    assert!(
        message.contains("lnk.bcache"),
        "named by its file: {message}"
    );
    for t in &texts {
        for forbidden in [
            dir.display().to_string(),
            canon.display().to_string(),
            outside.display().to_string(),
        ] {
            assert!(!t.contains(&forbidden), "{forbidden:?} in {t}");
        }
    }
    drop_dir(&dir);
    drop_dir(&outside);
}

/// The crash of a save leaves a partial name behind; the first route use after a start sweeps the ones whose
/// process is gone (here a child that exited, a cache save's and a slot save's name), never one of a live pid
/// (this very process: a save in progress), and never another file. The server here has the restart keep off: a
/// server with it on resolves the folder, and so sweeps it, at its start (the lib test
/// `a_partial_a_killed_save_left_is_swept_at_the_start`). Mutants: no sweep; the sweep removing a live pid's
/// partial.
#[cfg(unix)]
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_leftover_partials_are_swept_at_the_first_use() {
    let dir = fresh_dir("cachefile-sweep");
    let mut child = std::process::Command::new("true").spawn().expect("a child");
    let dead = child.id();
    child.wait().expect("the child ends");
    let live = std::process::id();
    let leftovers = [
        format!(".bloomery-cache-{dead}-0..partial"),
        format!(".bloomery-slot-{dead}-3..partial"),
    ];
    let kept = [
        format!(".bloomery-cache-{live}-0..partial"),
        "notes.txt".to_owned(),
    ];
    for n in leftovers.iter().chain(kept.iter()) {
        fs::write(dir.join(n), b"x").expect("a file");
    }
    let addr = start_keeping(
        MockEngine::new(4096).with_cache_ram(ROOM),
        &dir,
        ApiKeys::default(),
        false,
    );
    assert!(
        leftovers.iter().all(|n| dir.join(n).exists()),
        "swept at start, before any route use"
    );
    assert_eq!(get(addr, "/cache/files").status, 200);
    for n in &leftovers {
        assert!(!dir.join(n).exists(), "{n} was left");
    }
    for n in &kept {
        assert!(dir.join(n).exists(), "{n} was swept");
    }
    drop_dir(&dir);
}

/// A load says what it did to the cache: the unpinned states it evicted for room, each with its tokens, bytes
/// and why; a request that lists a name twice (or twice by letter case) is a 400 `cache_name_duplicate` for
/// the save and the load, with and without `overwrite`, and nothing is saved or loaded. Mutants: the list
/// left empty; the duplicate check dropped (the load answers `loaded` twice).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_names_what_it_evicted_and_duplicates_are_refused() {
    let (dir, tokens) = made("cachefile-evicted");
    // Room for the loaded entry beside two unpinned ones, not three.
    let entry_bytes = {
        let (probe, _) = start_hooked(&dir, ROOM);
        load(probe, &json!({"file": "work"})).json()["loaded"][0]["bytes"]
            .as_u64()
            .expect("bytes")
    };
    let (addr, hooks) = start_hooked(&dir, 3 * entry_bytes + entry_bytes / 2);
    for p in [
        "first one conversation, longer than the entry by a fair margin of words",
        "a second and different conversation, also longer than the entry that was saved",
        "and a third conversation again, unlike the two before it in all of its words",
    ] {
        ask(addr, p, 4);
    }
    let r = load(addr, &json!({"file": "work"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let evicted = v["evicted"].as_array().expect("evicted");
    assert!(
        !evicted.is_empty(),
        "the load made room and said nothing: {v}"
    );
    for e in evicted {
        assert!(e["tokens"].as_u64().is_some_and(|t| t > 0), "{e}");
        assert!(e["bytes"].as_u64().is_some_and(|t| t > 0), "{e}");
        assert!(e["why"].as_str().is_some(), "{e}");
    }
    assert_eq!(v["loaded"][0]["tokens"], tokens, "{v}");

    let reads = hooks.read_calls.load(SeqCst);
    for names in [json!(["base", "base"]), json!(["base", "BASE"])] {
        for overwrite in [false, true] {
            refused(
                &load(
                    addr,
                    &json!({"file": "work", "names": names, "overwrite": overwrite}),
                ),
                400,
                "cache_name_duplicate",
                "",
            );
            refused(
                &save(
                    addr,
                    &json!({"names": names, "file": "dup", "overwrite": overwrite}),
                ),
                400,
                "cache_name_duplicate",
                "",
            );
        }
    }
    assert!(!file_path(&dir, "dup").exists());
    assert_eq!(
        hooks.read_calls.load(SeqCst),
        reads,
        "a refused load reached the engine"
    );
    drop_dir(&dir);
}

/// A save of named caches and a load's insert hold no slot and wait for no request: with a request running
/// on one of two slots (each decode step 25 ms, 40 of them), a save by name and a load with `overwrite`
/// each answer well inside the request's run, a second request is admitted and ends before the first, and
/// the save of the busy slot is the one 503 (`unavailable_error`, `Retry-After`, naming the slot's
/// request): the slot's own state is the one thing a save of a slot cannot take under a running request.
/// Mutants: the cache steps reserve every slot (the save and the load wait for the request, past 1 s; the
/// second request is held behind them).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_save_and_load_hold_no_slot_and_wait_for_no_request() {
    let (dir, _) = made("cachefile-no-slot");
    let hooks = FileHooks::new();
    let engine = MockEngine::new(4096)
        .with_slots(2)
        .with_cache_ram(ROOM)
        .with_file_hooks(Arc::clone(&hooks));
    let mut cfg = config(Some(&dir));
    cfg.api_keys = ApiKeys::default();
    let addr = serve::Server::bind_with(
        "127.0.0.1:0",
        Box::new(engine),
        cfg,
        SlotConfig {
            parallel: 2,
            ..SlotConfig::default()
        },
    )
    .unwrap_or_else(|e| panic!("bind: {e}"))
    .spawn()
    .expect("spawn");
    assert_eq!(load(addr, &json!({"file": "work"})).status, 200);
    hooks.step_delay_ms.store(25, SeqCst);
    let t0 = Instant::now();
    let long = thread::spawn(move || {
        post(
            addr,
            "/completion",
            &json!({"prompt": "a long answer to be given", "n_predict": 40, "temperature": 0,
                    "ignore_eos": true}),
        )
    });
    thread::sleep(Duration::from_millis(150));
    let busy = save(addr, &json!({"slot": 0, "name": "now", "file": "now"}));
    assert_eq!(busy.status, 503, "{}", busy.body);
    assert!(busy.header("retry-after").is_some(), "{:?}", busy.headers);
    assert_error(&busy, 503, "unavailable_error", "processing a request");
    let t_save = Instant::now();
    let r = save(addr, &json!({"names": ["base"], "file": "by-name"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let r = load(addr, &json!({"file": "work", "overwrite": true}));
    assert_eq!(r.status, 200, "{}", r.body);
    let both = t_save.elapsed();
    let r2 = post(
        addr,
        "/completion",
        &json!({"prompt": "another one", "n_predict": 2, "temperature": 0}),
    );
    assert_eq!(r2.status, 200, "{}", r2.body);
    let second = t0.elapsed();
    let first = long.join().expect("the long request");
    assert_eq!(first.status, 200, "{}", first.body);
    let whole = t0.elapsed();
    assert!(
        both < Duration::from_millis(500),
        "the save and the load waited for the request: {both:?} of {whole:?}"
    );
    assert!(
        second < whole,
        "the second request was held behind them: {second:?} of {whole:?}"
    );
    drop_dir(&dir);
}

/// A save of a slot begins the copy on the engine's own copy stream ([`Engine::snapshot_begin`]) and the
/// connection's thread waits for it: the engine thread pays the call that begins it (`engine_ms`), the
/// copy's 300 ms is `copy_wait_ms`, no snapshot is taken on the request path, and a request that takes the
/// slot right after the save lands the copy before it cuts the slot's rows (no hazard). Mutants: the
/// synchronous `snapshot()` (`sync_snapshots` 1, `engine_ms` past 300); the slot not registered as saving
/// (a hazard).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_slot_save_uses_the_copy_lane_and_the_next_request_waits_for_it() {
    let dir = fresh_dir("cachefile-lane");
    let (engine, stats) = MockEngine::new(4096)
        .with_cache_ram(ROOM)
        .with_async_snapshots(Duration::from_millis(300));
    let addr = start_with(engine, &dir, ApiKeys::default());
    ask(addr, PROMPT, 4);
    thread::sleep(Duration::from_millis(450));
    let (begun, sync) = (stats.begun.load(SeqCst), stats.sync_snapshots.load(SeqCst));
    let r = save(addr, &json!({"slot": 0, "name": "base", "file": "lane"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let t = &r.json()["timings"];
    assert_eq!(stats.begun.load(SeqCst), begun + 1, "no copy was begun");
    assert_eq!(
        stats.sync_snapshots.load(SeqCst),
        sync,
        "a snapshot on the request path"
    );
    let engine_ms = t["engine_ms"].as_f64().expect("engine_ms");
    let wait_ms = t["copy_wait_ms"].as_f64().expect("copy_wait_ms");
    assert!(engine_ms < 150.0, "the engine thread paid the copy: {t}");
    assert!(
        wait_ms > 150.0,
        "the connection did not wait for the copy: {t}"
    );
    // The slot is used again at once: its request cuts the rows the copy read.
    ask(
        addr,
        "a different conversation that cuts the slot's rows right away",
        4,
    );
    assert_eq!(stats.hazards.load(SeqCst), 0, "a copy still read cut rows");
    let (second, _) = start_hooked(&dir, ROOM);
    assert_eq!(load(second, &json!({"file": "lane"})).status, 200);
    drop_dir(&dir);
}

/// A cache file made by hand in `dir` as the mock's own identity: each entry is `(name, ids, state bytes)`.
/// For the refusals a real save cannot make (an entry with no name, more ids than the context, bytes that no
/// engine takes).
fn crafted(dir: &Path, file: &str, entries: &[(Option<&str>, Vec<u32>, &[u8])]) {
    let identity = MockEngine::new(4096).own_identity();
    let root = CacheRoot::new(dir).unwrap_or_else(|e| panic!("root: {e}"));
    let mut w = root
        .create(
            file,
            &SaveOptions::new(1 << 20),
            identity,
            Build {
                version: "test".to_owned(),
                git: "test".to_owned(),
            },
        )
        .unwrap_or_else(|e| panic!("create: {e}"));
    for (name, ids, state) in entries {
        let mut spec = EntrySpec::new(EntryKind::Prompt);
        spec.name = name.map(str::to_owned);
        spec.pinned = true;
        let mut ew = w
            .begin_entry(spec, &Held::from(ids.clone()))
            .unwrap_or_else(|e| panic!("entry: {e}"));
        ew.write_all(state).expect("state bytes");
        w = ew.finish().unwrap_or_else(|e| panic!("finish: {e}"));
    }
    w.finish().unwrap_or_else(|e| panic!("finish: {e}"));
}

/// A cache file made by hand whose one entry, `name`, is its own parent: the digest it names is the digest
/// of an entry of the same ids and state, which a probe file of the same entry tells.
fn crafted_cycle(dir: &Path, file: &str, name: &str) {
    let root = CacheRoot::new(dir).unwrap_or_else(|e| panic!("root: {e}"));
    let build = || Build {
        version: "test".to_owned(),
        git: "test".to_owned(),
    };
    let entry = |parent: Option<Parent>| {
        let mut spec = EntrySpec::new(EntryKind::Prompt);
        spec.name = Some(name.to_owned());
        spec.pinned = true;
        spec.parent = parent;
        spec
    };
    let ids = Held::from(vec![5, 6, 7]);
    let probe = root
        .create(
            file,
            &SaveOptions::new(1 << 20),
            MockEngine::new(4096).own_identity(),
            build(),
        )
        .unwrap_or_else(|e| panic!("create: {e}"));
    let probe = probe
        .begin_entry(entry(None), &ids)
        .and_then(|ew| ew.finish())
        .unwrap_or_else(|e| panic!("entry: {e}"));
    let digest = probe.last_digest().expect("the entry's digest").to_owned();
    drop(probe);
    fs::remove_file(file_path(dir, file)).ok();
    let w = root
        .create(
            file,
            &SaveOptions::new(1 << 20),
            MockEngine::new(4096).own_identity(),
            build(),
        )
        .unwrap_or_else(|e| panic!("create: {e}"));
    let parent = Parent {
        name: name.to_owned(),
        digest,
    };
    w.begin_entry(entry(Some(parent)), &ids)
        .and_then(|ew| ew.finish())
        .and_then(|w| w.finish())
        .unwrap_or_else(|e| panic!("finish: {e}"));
}

/// The refusal table of `docs/serving.md`: each `error.type` (first column, back-ticked words) with the
/// statuses its rows give (second column).
fn documented_codes() -> BTreeMap<String, BTreeSet<u16>> {
    let text = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/serving.md"
    ))
    .expect("docs/serving.md");
    let rows = text
        .lines()
        .skip_while(|l| !l.starts_with("| `error.type` |"))
        .take_while(|l| l.starts_with('|'))
        .skip(2);
    let mut codes: BTreeMap<String, BTreeSet<u16>> = BTreeMap::default();
    for row in rows {
        let mut cols = row.split('|').skip(1);
        let (first, status) = (cols.next().expect("types"), cols.next().expect("statuses"));
        let statuses: Vec<u16> = status
            .split(',')
            .map(|n| {
                n.trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("a status in {row}"))
            })
            .collect();
        for word in first.split('`').skip(1).step_by(2) {
            if word.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                codes
                    .entry(word.to_owned())
                    .or_default()
                    .extend(statuses.iter().copied());
            }
        }
    }
    assert!(!codes.is_empty(), "no refusal table in docs/serving.md");
    codes
}

/// The refusal table of `docs/serving.md` and the routes agree: every code a route answers below is a row
/// of the table (by `error.type`), and every row of the table is reached here, over HTTP, with the status
/// the table says. One folder, the mock, a file made by hand where a real save cannot make the defect
/// (unnamed entry, entry past the context, bytes no engine takes, another container version, an old slot
/// file). Mutants: a row removed from the table (a code answered and not documented); a code renamed in the
/// source (a row never reached).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_refusal_table_is_what_the_routes_answer() {
    let dir = fresh_dir("cachefile-table");
    let mut seen: BTreeSet<(u16, String)> = BTreeSet::new();
    let mut note = |r: &Reply| -> Value {
        let v = r.json();
        let t = v["error"]["type"]
            .as_str()
            .expect("an error type")
            .to_owned();
        seen.insert((r.status, t));
        v["error"].clone()
    };

    // The folder, a good file, an old slot file, and the files made by hand.
    let (good, hooks) = start_hooked(&dir, ROOM);
    ask(good, PROMPT, 4);
    save_slot(good, "work", "base");
    assert_eq!(
        post(
            good,
            "/slots/0?action=save",
            &json!({"filename": "old.bin"})
        )
        .status,
        200
    );
    fs::rename(dir.join("old.bin"), file_path(&dir, "oldslot")).expect("an old slot file");
    crafted(&dir, "unnamed", &[(None, vec![5, 6, 7], b"")]);
    crafted(&dir, "overctx", &[(Some("big"), vec![5; 5000], b"")]);
    crafted_cycle(&dir, "cycle", "loop");
    crafted(
        &dir,
        "junk",
        &[(Some("junk"), vec![5, 6, 7], b"not a state")],
    );
    let mut v99 = fs::read(file_path(&dir, "work")).expect("the file");
    v99[9] = 99;
    fs::write(file_path(&dir, "v99"), &v99).expect("another version");
    let mut cut = fs::read(file_path(&dir, "work")).expect("the file");
    cut.truncate(cut.len() - 5);
    fs::write(file_path(&dir, "cut"), &cut).expect("a cut file");

    // The gates, in the clear's order: the key, the scope, the page.
    let keyed = {
        let keys_file = dir.join("keys");
        fs::write(&keys_file, "sk-look scope=read\nsk-root\n").expect("keys");
        let mut keys = ApiKeys::default();
        keys.add("--api-key-file", &keys_file.display().to_string())
            .expect("keys");
        fs::remove_file(&keys_file).ok();
        start_with(MockEngine::new(4096).with_cache_ram(ROOM), &dir, keys)
    };
    let with = |key: &str, path: &str, body: &str| {
        let bearer = format!("Bearer {key}");
        call_headers(
            keyed,
            "POST",
            path,
            &[("Authorization", &bearer)],
            Some(body),
        )
    };
    let r = call(keyed, "POST", "/cache/load", Some(r#"{"file":"work"}"#));
    assert_eq!(
        (r.status, note(&r)["type"].clone()),
        (401, json!("authentication_error"))
    );
    let r = with("sk-look", "/cache/load", r#"{"file":"work"}"#);
    assert_eq!(
        (r.status, note(&r)["type"].clone()),
        (403, json!("permission_error"))
    );
    let r = call_headers(
        good,
        "POST",
        "/cache/load",
        &[("Origin", "http://evil.example")],
        Some(r#"{"file":"work"}"#),
    );
    assert_eq!(
        (r.status, note(&r)["type"].clone()),
        (403, json!("cross_origin_write"))
    );

    // The request's own shape and names.
    let e = note(&load(good, &json!({})));
    assert_eq!(e["param"], "file", "{e}");
    for (r, name) in [
        (load(good, &json!({"file": "../x"})), "cache_invalid_name"),
        (
            load(good, &json!({"file": "work", "names": ["base", "base"]})),
            "cache_name_duplicate",
        ),
        (
            save(
                good,
                &json!({"slot": 0, "name": "a\u{202e}b", "file": "bad-entry"}),
            ),
            "cache_name_invalid",
        ),
        (load(good, &json!({"file": "missing"})), "cache_not_found"),
        (load(good, &json!({"file": "cut"})), "cache_corrupt"),
        (load(good, &json!({"file": "v99"})), "cache_version"),
        (
            load(good, &json!({"file": "oldslot"})),
            "cache_not_a_container",
        ),
        (
            load(good, &json!({"file": "unnamed"})),
            "cache_entry_unnamed",
        ),
        (load(good, &json!({"file": "overctx"})), "cache_over_ctx"),
        (load(good, &json!({"file": "cycle"})), "cache_parent_cycle"),
        (
            save(good, &json!({"slot": 0, "name": "base", "file": "work"})),
            "cache_exists",
        ),
    ] {
        let e = note(&r);
        assert_eq!(e["type"], name, "{e}");
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(dir.join("work.bcache"), file_path(&dir, "lnk"))
            .expect("a link");
        let e = note(&load(good, &json!({"file": "lnk"})));
        assert_eq!(e["type"], "cache_path_escape", "{e}");
    }
    // A name the folder has none of, in a save; a save of an empty slot.
    let e = note(&save(good, &json!({"names": ["nothing"], "file": "n"})));
    assert_eq!(e["type"], "cache_not_found", "{e}");
    let (fresh, _) = start_hooked(&fresh_dir("cachefile-table-empty"), ROOM);
    let e = note(&save(fresh, &json!({"slot": 0, "name": "x", "file": "x"})));
    assert_eq!(e["type"], "cache_empty", "{e}");
    let e = note(&save(fresh, &json!({"all": true, "file": "x"})));
    assert_eq!(e["type"], "cache_empty", "{e}");

    // The engine's own check, layer "engine": bytes the mock does not take.
    let e = note(&load(good, &json!({"file": "junk"})));
    assert!(
        e["message"].as_str().is_some_and(|m| m.contains("log")),
        "{e}"
    );
    assert_eq!(
        (e["type"].clone(), e["layer"].clone()),
        (json!("cache_identity_mismatch"), json!("engine"))
    );
    // The container's: another model's vocabulary.
    let mut other = MockEngine::new(4096).own_identity();
    other.n_vocab += 1;
    let theirs = start_with(
        MockEngine::new(4096)
            .with_cache_ram(ROOM)
            .with_cache_identity(other),
        &dir,
        ApiKeys::default(),
    );
    let e = note(&load(theirs, &json!({"file": "work"})));
    assert_eq!(
        (e["type"].clone(), e["layer"].clone()),
        (json!("cache_identity_mismatch"), json!("container"))
    );
    // The cache's room: off, and a budget the entry passes.
    let off = start_with(MockEngine::new(4096), &dir, ApiKeys::default());
    let e = note(&load(off, &json!({"file": "work"})));
    assert_eq!(e["type"], "cache_off", "{e}");
    let small = start_with(
        MockEngine::new(4096).with_cache_ram(8),
        &dir,
        ApiKeys::default(),
    );
    let e = note(&load(small, &json!({"file": "work"})));
    assert_eq!(e["type"], "cache_over_budget", "{e}");
    // A load that meets a name taken.
    assert_eq!(load(good, &json!({"file": "work"})).status, 200);
    let e = note(&load(good, &json!({"file": "work"})));
    assert_eq!(e["type"], "cache_exists", "{e}");

    // The drive, the write, the board.
    hooks.inflate_bytes.store(1 << 60, SeqCst);
    let e = note(&save(good, &json!({"names": ["base"], "file": "huge"})));
    assert_eq!(e["type"], "cache_disk_full", "{e}");
    hooks.inflate_bytes.store(0, SeqCst);
    hooks.fail_write.store(true, SeqCst);
    let e = note(&save(good, &json!({"names": ["base"], "file": "stops"})));
    assert_eq!(e["type"], "cache_failed", "{e}");
    hooks.fail_write.store(false, SeqCst);
    // An engine that reports more bytes than it wrote is a failed save, not a file: the size is the check.
    hooks.overcount.store(9, SeqCst);
    let e = note(&save(good, &json!({"names": ["base"], "file": "miscount"})));
    assert_eq!(e["type"], "cache_failed", "{e}");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains("reached the file")),
        "{e}"
    );
    assert!(
        !file_path(&dir, "miscount").exists(),
        "a file of a miscounted save"
    );
    hooks.overcount.store(0, SeqCst);
    hooks.step_delay_ms.store(40, SeqCst);
    let long = thread::spawn(move || {
        post(
            good,
            "/completion",
            &json!({"prompt": "a long one", "n_predict": 30, "temperature": 0, "ignore_eos": true}),
        )
    });
    thread::sleep(Duration::from_millis(200));
    let e = note(&save(
        good,
        &json!({"slot": 0, "name": "now", "file": "now"}),
    ));
    assert_eq!(e["type"], "unavailable_error", "{e}");
    long.join().expect("the long request");

    // The folder gone from under a running server: an I/O error, named by what failed, with no path.
    let gone = fresh_dir("cachefile-table-gone");
    let orphan = start(&gone);
    fs::remove_dir_all(&gone).expect("remove the folder");
    for r in [
        get(orphan, "/cache/files"),
        save(orphan, &json!({"slot": 0, "name": "x", "file": "x"})),
        load(orphan, &json!({"file": "x"})),
    ] {
        let e = note(&r);
        assert_eq!(e["type"], "cache_io", "{e}");
        let m = e["message"].as_str().expect("a message");
        assert!(
            m.contains("the cache folder") && !m.contains("cachefile-table-gone"),
            "the folder is named by its role, not its name: {m}"
        );
    }

    // The server without a folder, and one whose engine writes no state.
    let plain = serve::Server::bind_with(
        "127.0.0.1:0",
        Box::new(MockEngine::new(4096).with_cache_ram(ROOM)),
        config(None),
        SlotConfig::default(),
    )
    .unwrap_or_else(|e| panic!("bind: {e}"))
    .spawn()
    .expect("spawn");
    let e = note(&load(plain, &json!({"file": "work"})));
    assert_eq!(e["type"], "cache_dir_not_set", "{e}");
    let none = start_with(
        MockEngine::new(4096)
            .with_cache_ram(ROOM)
            .without_cache_file(),
        &dir,
        ApiKeys::default(),
    );
    let e = note(&load(none, &json!({"file": "work"})));
    assert_eq!(e["type"], "cache_unsupported", "{e}");

    let documented = documented_codes();
    for (status, kind) in &seen {
        assert!(
            documented.get(kind).is_some_and(|s| s.contains(status)),
            "{status} {kind} answered, and the table does not list it: {documented:?}"
        );
    }
    let reached: BTreeSet<&String> = seen.iter().map(|(_, t)| t).collect();
    let unreached: Vec<&String> = documented.keys().filter(|k| !reached.contains(k)).collect();
    assert!(
        unreached.is_empty(),
        "in the table and never answered: {unreached:?} of {seen:?}"
    );
    drop_dir(&dir);
}

/// A load says whether a request that shares only the front of an entry is served from it (`prefix_reuse`):
/// `true` on an engine whose states keep every prefix, `false` on a seat that takes a state whole, where a
/// request must begin with all of the entry's ids (a slot's prompt and its answer) and one that shares less
/// runs from a full prefill with `cache_n` 0 (and no `cache_refused`, since nothing was refused). The answer
/// is where the case is said, before the request. Mutants: `prefix_reuse` always `true`; the whole-only
/// state served as a prefix (`cache_n` past 0 for the shorter prompt).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_says_when_an_entry_serves_only_a_request_that_matches_all_of_it() {
    let (dir, tokens) = made("cachefile-whole");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    hooks.whole_only.store(true, SeqCst);
    let r = load(addr, &json!({"file": "work"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["loaded"][0]["prefix_reuse"], false, "{}", r.body);
    assert_eq!(r.json()["loaded"][0]["tokens"], tokens);
    // The front of the entry only: nothing is served from it, and nothing says it was refused.
    let shorter = &PROMPT[..PROMPT.len() - 10];
    let v = ask(addr, shorter, 2);
    assert_eq!(v["timings"]["cache_n"], 0, "{v}");
    assert!(v["timings"].get("cache_refused").is_none(), "{v}");
    drop_dir(&dir);
}

/// A file whose entry carries the messages its prompt was made from (a fork's `messages`, which no route here
/// writes) loads without them: they are the writer's text, never the cache's, and the answer counts how many
/// entries had some (`messages_dropped`), the listing never shows them. The file here is the saved `work`
/// rewritten with messages by hand. Mutants: `messages_dropped` always 0; the listing carrying messages.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_load_counts_the_messages_it_leaves_behind() {
    let (dir, tokens) = made("cachefile-messages");
    {
        let root = CacheRoot::new(&dir).expect("root");
        let mut cf = root.open("work.bcache").expect("open");
        let mut r = cf.entry(0).expect("entry 0");
        let held = r.read_held(4096).expect("the ids");
        let n = r.remaining();
        let mut bytes = Vec::new();
        (&mut r).take(n).read_to_end(&mut bytes).expect("the state");
        drop(r);
        let mut w = root
            .create(
                "withmsg",
                &SaveOptions::new(1 << 20),
                MockEngine::new(4096).own_identity(),
                Build {
                    version: "test".to_owned(),
                    git: "test".to_owned(),
                },
            )
            .expect("create");
        let mut spec = EntrySpec::new(EntryKind::Prompt);
        spec.name = Some("base".to_owned());
        spec.pinned = true;
        spec.messages = Some(
            Messages::from_json(r#"[{"role":"user","content":"a secret question"}]"#)
                .expect("messages"),
        );
        let mut ew = w.begin_entry(spec, &held).expect("entry");
        ew.write_all(&bytes).expect("state");
        w = ew.finish().expect("finish entry");
        w.finish().expect("finish");
    }
    let addr = start(&dir);
    let listing = get(addr, "/cache/files");
    assert!(!listing.body.contains("secret"), "{}", listing.body);
    let r = load(addr, &json!({"file": "withmsg"}));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["messages_dropped"], 1, "{v}");
    assert_eq!(v["loaded"][0]["tokens"], tokens, "{v}");
    assert!(!r.body.contains("secret"), "{}", r.body);
    drop_dir(&dir);
}

/// A delete of a file waits for a load that is reading it (one lock per file, the load holds it through its
/// engine step, here 500 ms), then removes it: the answer says `deleted`, comes after the load's, and the
/// load had its entry whole. Mutant: the delete without the file's lock (it answers at once and the file
/// goes under the load).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_delete_waits_for_a_load_of_its_file() {
    let (dir, tokens) = made("cachefile-delete-wait");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    hooks.read_delay_ms.store(500, SeqCst);
    let loader = thread::spawn(move || load(addr, &json!({"file": "work"})));
    thread::sleep(Duration::from_millis(150));
    let t0 = Instant::now();
    let r = post(addr, "/cache/files/delete", &json!({"file": "work"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        t0.elapsed() >= Duration::from_millis(200),
        "the delete did not wait for the load: {:?}",
        t0.elapsed()
    );
    let l = loader.join().expect("the load");
    assert_eq!(l.status, 200, "{}", l.body);
    assert_eq!(l.json()["loaded"][0]["tokens"], tokens);
    assert!(!file_path(&dir, "work").exists());
    drop_dir(&dir);
}
