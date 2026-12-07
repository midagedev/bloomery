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

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use serve::flag::ApiKeys;
use serve::{FileHooks, MockEngine, SlotConfig};

use super::config;
use crate::assert_error;
use crate::common::{Reply, call, call_headers, drop_dir, fresh_dir, get, post};

/// The prompt cache's room: 1 MiB, far past what a mock state holds.
const ROOM: u64 = 1 << 20;

/// One server of the mock with `hooks` and the cache room `ram`, its cache folder `dir`.
fn start_with(engine: MockEngine, dir: &Path, keys: ApiKeys) -> SocketAddr {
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
    for t in ["read_ms", "verify_ms"] {
        assert!(v["timings"][t].is_number(), "{t} in {v}");
    }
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
/// file, a flipped byte in an entry's chunk (under both `verify` modes), a flipped byte of the trailer, and
/// a file of the folder that is no cache file. The server keeps serving, holds no cache, and the engine
/// (counted by the mock) was never asked to read. Mutants: the engine asked before the entry's chunks are
/// read, a chunk's checksum compared after the entry is handed on.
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
        for verify in ["full", "frames"] {
            let r = load(addr, &json!({"file": "bad", "verify": verify}));
            let e = refused(&r, 422, "cache_corrupt", "");
            assert!(e["message"].as_str().is_some(), "{what} {verify}: {e}");
            assert_eq!(
                hooks.read_calls.load(SeqCst),
                0,
                "{what} {verify}: the engine saw a byte"
            );
            assert_eq!(
                named(addr),
                Vec::<String>::new(),
                "{what} {verify}: an entry appeared"
            );
        }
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
    let r = load(addr, &json!({"file": "work", "verify": "frames"}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(hooks.read_calls.load(SeqCst), 1);
    refused(
        &load(addr, &json!({"file": "work", "verify": "most"})),
        400,
        "invalid_request_error",
        "verify",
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
    let e = refused(
        &load(addr, &json!({"file": "both"})),
        422,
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
    let e = refused(
        &load(addr, &json!({"file": "fb"})),
        422,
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

/// A load holds the board for its one engine step: a clear that arrives during it is a 503 with
/// `Retry-After` and drops nothing, and the entry is whole after the load and gone, whole, after the clear.
/// Mutants: the engine step run off the board (the clear answers 200 with nothing to drop).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_clear_during_a_load_waits_its_turn() {
    let (dir, tokens) = made("cachefile-clear-load");
    let (addr, hooks) = start_hooked(&dir, ROOM);
    hooks.read_delay_ms.store(500, SeqCst);
    let loader = thread::spawn(move || load(addr, &json!({"file": "work"})));
    thread::sleep(Duration::from_millis(200));
    let r = call_headers(
        addr,
        "POST",
        "/cache/clear",
        &[],
        Some(r#"{"all":true,"pinned":true}"#),
    );
    assert_eq!(r.status, 503, "{}", r.body);
    assert!(r.header("retry-after").is_some(), "{:?}", r.headers);
    let r = loader.join().expect("the load");
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["loaded"][0]["tokens"], tokens);
    assert_eq!(named(addr), ["base"], "the entry is whole after the load");
    let r = post(addr, "/cache/clear", &json!({"all": true, "pinned": true}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(named(addr), Vec::<String>::new());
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
