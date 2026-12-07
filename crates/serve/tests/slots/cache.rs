//! Gate: `GET /cache` and `POST /cache/clear` over the mock engine: what the server keeps (a slot's
//! held sequence `s<i>`, a prompt-cache state `p<n>`) listed with its tokens, bytes, age and time to
//! live and nothing of the prompts; the list answering while the engine thread is held in a call; a
//! clear that names what it drops (`kind`, `slot`, `ids` or `all`), refuses a body that names nothing
//! (and clears nothing), is a 503 on a slot that runs a request and a 403 for a read-scope key, and
//! returns the host bytes it freed with `gave_back` null until a server returns pages to a pool;
//! `/slots`' erase leaving the prompt cache alone, as llama-server's does; and a turn-taking engine's
//! one-slot-at-a-time clear.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{Value, json};
use serve::flag::ApiKeys;
use serve::{Engine, EngineError, MockEngine, SavedState, SlotConfig, StateError, Tokenizer};

use super::{BOUND, ROOMY, config, start_swap};
use crate::Latch;
use crate::common::{Reply, call, call_headers, fresh_dir, get, post};
use crate::{assert_error, metric};

/// The time to live the listing clauses name: long enough that nothing expires inside one.
const TTL: Duration = Duration::from_secs(600);

/// A server of `parallel` slots on `engine` with `ttl` and `keys`, its slot actions saving in `dir`.
fn start_in(
    engine: Box<dyn Engine>,
    parallel: usize,
    ttl: Option<Duration>,
    keys: ApiKeys,
    dir: Option<&Path>,
) -> SocketAddr {
    let slots = SlotConfig {
        parallel,
        cache_ttl: ttl,
        ..SlotConfig::default()
    };
    let mut config = config(dir);
    config.api_keys = keys;
    serve::Server::bind_with("127.0.0.1:0", engine, config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
}

fn start(
    engine: Box<dyn Engine>,
    parallel: usize,
    ttl: Option<Duration>,
    keys: ApiKeys,
) -> SocketAddr {
    start_in(engine, parallel, ttl, keys, None)
}

/// The one-slot mock with a prompt cache of 1 MiB and no key check.
fn start_plain(ttl: Option<Duration>) -> SocketAddr {
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    start(Box::new(engine), 1, ttl, ApiKeys::default())
}

/// A greedy `/completion` of `prompt`.
fn ask(addr: SocketAddr, prompt: &str) -> Reply {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": 5, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r
}

/// Two conversations on the one slot: the first's state is in the prompt cache (`p0`) and the second's
/// sequence is on the slot (`s0`).
fn two_conversations(addr: SocketAddr) {
    ask(addr, "abcabc");
    ask(addr, "xyzxyz");
}

fn listing(addr: SocketAddr) -> Value {
    let r = get(addr, "/cache");
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()
}

/// The entry `id` of a listing.
fn entry<'a>(listing: &'a Value, id: &str) -> &'a Value {
    listing["entries"]
        .as_array()
        .and_then(|es| es.iter().find(|e| e["id"] == id))
        .unwrap_or_else(|| panic!("no {id} in {listing}"))
}

/// The listing without the clocks, which move between two reads.
fn stable(listing: &Value) -> Value {
    let mut v = listing.clone();
    for e in v["entries"].as_array_mut().expect("entries") {
        let e = e.as_object_mut().expect("an entry");
        e.remove("age_s");
        e.remove("ttl_left_s");
    }
    v
}

fn ids(listing: &Value) -> Vec<String> {
    listing["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .map(|e| e["id"].as_str().expect("an id").to_owned())
        .collect()
}

fn clear(addr: SocketAddr, body: &str) -> Reply {
    call(addr, "POST", "/cache/clear", Some(body))
}

/// What the listing says of each kind of entry, and that it says nothing of the prompts: a slot
/// with its tokens, a null byte count (the card's rows are not asked) and the time it has idled;
/// a prompt-cache state with its tokens and host bytes, the totals of which are the budget's use;
/// the policy in force (`--cache-ram`, `--cache-ttl`). Mutants: a `bytes` sum dropped (the total
/// says 0 beside entries that hold bytes), a prompt's text or ids in an entry.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_lists_what_the_server_keeps_and_nothing_of_the_prompts() {
    let addr = start_plain(Some(TTL));
    let empty = listing(addr);
    assert_eq!(empty["object"], "cache", "{empty}");
    assert_eq!(
        ids(&empty),
        ["s0"],
        "a slot is listed before it holds anything"
    );
    assert_eq!(empty["ttl_s"], TTL.as_secs_f64(), "{empty}");
    assert_eq!(
        empty["ram"],
        json!({"limit_bytes": 1 << 20, "used_bytes": 0, "pinned_bytes": 0})
    );
    let s0 = entry(&empty, "s0");
    assert_eq!(
        (&s0["tokens"], &s0["state"]),
        (&json!(0), &json!("idle")),
        "{s0}"
    );
    assert!(
        s0["age_s"].is_null() && s0["ttl_left_s"].is_null(),
        "an empty slot idles from nothing: {s0}"
    );

    two_conversations(addr);
    ask(addr, "mnomno");
    let now = listing(addr);
    assert_eq!(ids(&now), ["s0", "p0", "p1"], "{now}");
    let s0 = entry(&now, "s0");
    assert_eq!(
        (&s0["kind"], &s0["slot"], &s0["state"]),
        (&json!("slot"), &json!(0), &json!("idle"))
    );
    assert!(s0["tokens"].as_u64() > Some(0), "{s0}");
    assert!(
        s0["bytes"].is_null(),
        "the card's bytes are not asked: {s0}"
    );
    let (age, left) = (
        s0["age_s"].as_f64().expect("age_s"),
        s0["ttl_left_s"].as_f64().expect("ttl_left_s"),
    );
    assert!(
        age >= 0.0 && left > 0.0 && left <= TTL.as_secs_f64() - age + 1e-3,
        "{s0}"
    );
    let mut bytes = 0;
    for id in ["p0", "p1"] {
        let p = entry(&now, id);
        assert_eq!(p["kind"], "prompt", "{p}");
        assert!(p["tokens"].as_u64() > Some(0), "{p}");
        // Nothing here is named: no name, no parent, not pinned, and bytes shared with a parent
        // that no engine states are `null`, not 0.
        assert_eq!(
            (&p["name"], &p["parent"], &p["parent_alive"], &p["pinned"]),
            (&json!(null), &json!(null), &json!(null), &json!(false)),
            "{p}"
        );
        assert!(
            p["shared_bytes"].is_null() && p["own_bytes"].is_null(),
            "{p}"
        );
        bytes += p["bytes"]
            .as_u64()
            .filter(|&b| b > 0)
            .unwrap_or_else(|| panic!("no bytes in {p}"));
        assert!(p["age_s"].as_f64().is_some_and(|a| a >= 0.0), "{p}");
        assert!(p["ttl_left_s"].as_f64().is_some_and(|l| l > 0.0), "{p}");
    }
    assert_eq!(
        now["ram"]["used_bytes"], bytes,
        "the total is the entries' sum: {now}"
    );
    assert_eq!(now["ram"]["limit_bytes"], 1 << 20);

    // Nothing of a prompt: no field but the ones listed, no text, no ids.
    let allowed = [
        "id",
        "kind",
        "slot",
        "tokens",
        "bytes",
        "state",
        "age_s",
        "ttl_left_s",
        "name",
        "parent",
        "parent_alive",
        "pinned",
        "shared_bytes",
        "own_bytes",
    ];
    for e in now["entries"].as_array().expect("entries") {
        for key in e.as_object().expect("an entry").keys() {
            assert!(allowed.contains(&key.as_str()), "{key} in {e}");
        }
    }
    let body = get(addr, "/cache").body;
    for text in ["abcabc", "xyzxyz", "mnomno"] {
        assert!(!body.contains(text), "{text} in {body}");
    }

    // With no time to live nothing has one left.
    let never = start_plain(None);
    two_conversations(never);
    let l = listing(never);
    assert!(l["ttl_s"].is_null(), "{l}");
    assert!(
        entry(&l, "s0")["ttl_left_s"].is_null() && entry(&l, "p0")["ttl_left_s"].is_null(),
        "{l}"
    );
}

/// An engine that holds its thread in the first step after a prefill of a prompt holding `zzzz`,
/// until the latch is released.
struct Stalled {
    inner: MockEngine,
    latch: std::sync::Arc<Latch>,
    armed: bool,
}

impl Engine for Stalled {
    fn tokenizer(&self) -> std::sync::Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.armed |= self.inner.tokenizer().decode(ids).contains("zzzz");
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        if std::mem::take(&mut self.armed) {
            let mut g = self.latch.state.lock().expect("latch");
            g.0 = true;
            self.latch.cv.notify_all();
            while !g.1 {
                g = self.latch.cv.wait(g).expect("latch");
            }
        }
        self.inner.next(last, out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.inner.reset()
    }
    fn keepable(&self, n: usize) -> usize {
        self.inner.keepable(n)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.inner.cut(n)
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn save_state(&self, out: &mut dyn std::io::Write) -> Result<SavedState, StateError> {
        self.inner.save_state(out)
    }
    fn restore_state(&mut self, input: &mut dyn std::io::Read) -> Result<SavedState, StateError> {
        self.inner.restore_state(input)
    }
}

/// A server whose engine thread is held in a step of a request on `zzzz`, with the prompt cache
/// holding one state from before it; returns the address, the latch that frees it and the request's
/// thread.
fn held_in_a_step() -> (
    SocketAddr,
    std::sync::Arc<Latch>,
    std::thread::JoinHandle<Reply>,
) {
    let latch = std::sync::Arc::new(Latch::default());
    let engine = Stalled {
        inner: MockEngine::new(4096).with_cache_ram(1 << 20),
        latch: latch.clone(),
        armed: false,
    };
    let addr = start(Box::new(engine), 1, Some(TTL), ApiKeys::default());
    two_conversations(addr);
    let held = std::thread::spawn(move || {
        post(
            addr,
            "/completion",
            &json!({"prompt": "zzzzzzzz", "n_predict": 3, "temperature": 0}),
        )
    });
    assert!(latch.wait_entered(BOUND), "the engine thread never stepped");
    (addr, latch, held)
}

/// The listing is the worker's published view, never a call into the engine: with the engine thread
/// held in a step it answers at once, shows the running slot and the prompt cache's state, and the
/// cache gauges of `/metrics` answer too. Mutant: the listing run as an action on the engine thread
/// (a 503 on the running slot, or a wait until it ends).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_cache_answers_while_the_engine_thread_is_held_in_a_call() {
    let (addr, latch, held) = held_in_a_step();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send((get(addr, "/cache"), get(addr, "/metrics")));
    });
    let answer = rx.recv_timeout(Duration::from_secs(5));
    latch.release();
    let (list, metrics) = answer.expect("GET /cache waited for the engine thread");
    assert_eq!(list.status, 200, "{}", list.body);
    let list = list.json();
    assert_eq!(entry(&list, "s0")["state"], "running", "{list}");
    assert!(entry(&list, "p0")["bytes"].as_u64() > Some(0), "{list}");
    assert!(
        metric(&metrics.body, "prompt_cache_bytes") > 0.0,
        "{}",
        metrics.body
    );
    assert_eq!(metric(&metrics.body, "prompt_cache_entries"), 1.0);
    assert_eq!(held.join().expect("the held request").status, 200);
}

/// `{"kind":"prompt"}` drops every prompt-cache state and answers with what went and the host bytes it
/// freed, the sum the listing showed; `/metrics`' cache gauges fall to 0 and the listing keeps the
/// slot; `gave_back` is `null`, not 0, until a server returns pages to a pool. Mutants: the freed
/// bytes not summed, `gave_back` 0, the gauge not following the clear.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_prompt_frees_the_bytes_and_the_gauges_fall() {
    let addr = start_plain(Some(TTL));
    two_conversations(addr);
    ask(addr, "mnomno");
    let before = listing(addr);
    let held = entry(&before, "s0")["tokens"].clone();
    let bytes: u64 = ["p0", "p1"]
        .iter()
        .map(|id| entry(&before, id)["bytes"].as_u64().expect("bytes"))
        .sum();
    let metrics = get(addr, "/metrics").body;
    assert_eq!(metric(&metrics, "prompt_cache_bytes"), bytes as f64);
    assert_eq!(metric(&metrics, "prompt_cache_entries"), 2.0);
    assert_eq!(
        metric(&metrics, "prompt_cache_limit_bytes"),
        f64::from(1u32 << 20)
    );

    let r = clear(addr, r#"{"kind":"prompt"}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let cleared: Vec<&str> = v["cleared"]
        .as_array()
        .expect("cleared")
        .iter()
        .map(|e| e["id"].as_str().expect("id"))
        .collect();
    assert_eq!(cleared, ["p0", "p1"], "{v}");
    assert_eq!(v["freed"]["host_bytes"], bytes, "{v}");
    assert_eq!(v["freed"]["slot_positions"], 0, "{v}");
    assert!(
        v["gave_back"].is_null(),
        "null until a pool gives pages back, never 0: {v}"
    );
    assert!(v["timings"]["clear_ms"].is_number(), "{v}");

    let after = listing(addr);
    assert_eq!(ids(&after), ["s0"], "{after}");
    assert_eq!(
        entry(&after, "s0")["tokens"],
        held,
        "the slot's sequence stays"
    );
    assert_eq!(after["ram"]["used_bytes"], 0, "{after}");
    let metrics = get(addr, "/metrics").body;
    assert_eq!(metric(&metrics, "prompt_cache_bytes"), 0.0);
    assert_eq!(metric(&metrics, "prompt_cache_entries"), 0.0);
    // The conversation whose state went is prefilled again; the slot's own is still served.
    assert_eq!(ask(addr, "abcabcabb").json()["timings"]["cache_n"], 0);
}

/// `/slots`' erase drops the slot's sequence and nothing else, as llama-server's does: the prompt
/// cache keeps its states and bytes, the listing shows the slot empty, and the answer says the cache
/// was not touched and what it still holds. Mutant: the erase clearing the prompt cache too.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_slots_erase_leaves_the_prompt_cache_alone() {
    let dir = fresh_dir("cache-erase");
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    let addr = start_in(
        Box::new(engine),
        1,
        Some(TTL),
        ApiKeys::default(),
        Some(&dir),
    );
    two_conversations(addr);
    let before = listing(addr);
    let p0 = entry(&before, "p0").clone();
    let erased = call(addr, "POST", "/slots/0?action=erase", None);
    assert_eq!(erased.status, 200, "{}", erased.body);
    let v = erased.json();
    assert_eq!(v["id_slot"], 0, "{v}");
    assert_eq!(v["n_erased"], entry(&before, "s0")["tokens"], "{v}");
    assert_eq!(
        v["prompt_cache"],
        json!({"touched": false, "entries": 1, "bytes": p0["bytes"]}),
        "{v}"
    );
    let after = listing(addr);
    assert_eq!(ids(&after), ["s0", "p0"], "{after}");
    assert_eq!(entry(&after, "s0")["tokens"], 0, "{after}");
    assert_eq!(
        entry(&after, "p0")["bytes"],
        p0["bytes"],
        "the state is as it was"
    );
    assert_eq!(entry(&after, "p0")["tokens"], p0["tokens"]);
    assert_eq!(after["ram"], before["ram"], "the budget's use is as it was");
    // And it still serves: the erased slot's conversation comes back from the cache's state.
    assert!(ask(addr, "abcabcabb").json()["timings"]["cache_n"].as_u64() > Some(0));
    super::super::common::drop_dir(&dir);
}

/// A clear names what it drops. A body that names nothing, or names it wrongly, is a 400 that says
/// so, and clears nothing: the listing is the same after every one of them, an empty body above all.
/// Mutants: the selector check removed (an empty body clears everything), a second selector ignored.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_needs_a_selector_and_an_empty_body_clears_nothing() {
    let addr = start_plain(Some(TTL));
    two_conversations(addr);
    let before = listing(addr);
    for (body, part) in [
        ("", "name what to clear"),
        ("   ", "name what to clear"),
        ("{}", "name what to clear"),
        (r#"{"all":false}"#, "'all' must be true"),
        (r#"{"all":null}"#, "name what to clear"),
        (r#"{"kind":"everything"}"#, "'kind' must be"),
        (r#"{"kind":"slot"}"#, "needs 'slot'"),
        (r#"{"kind":"slot","slot":-1}"#, "slot number"),
        (r#"{"kind":"slot","slot":1}"#, "slots 0 to 0"),
        (r#"{"kind":"prompt","slot":0}"#, "belongs to kind"),
        (r#"{"ids":[]}"#, "at least one"),
        (r#"{"ids":"p0"}"#, "must be a list"),
        (r#"{"ids":["x0"]}"#, "an id is"),
        (r#"{"ids":["p"]}"#, "an id is"),
        (r#"{"ids":["s7"]}"#, "slots s0 to s0"),
        (r#"{"ids":[3]}"#, "an id is"),
        (r#"{"all":true,"kind":"prompt"}"#, "not several"),
        (r#"{"all":true,"ids":["p0"]}"#, "not several"),
        (r#"{"all":true,"names":["base"]}"#, "not several"),
        (r#"{"kind":"prompt","names":["base"]}"#, "not several"),
        (r#"{"pinned":true}"#, "name what to clear"),
        (r#"{"kind":"prompt","pinned":true}"#, "boolean beside 'all'"),
        (r#"{"ids":["p0"],"pinned":true}"#, "boolean beside 'all'"),
        (r#"{"all":true,"pinned":"yes"}"#, "boolean beside 'all'"),
        (r#"{"names":[]}"#, "at least one"),
        (r#"{"names":"base"}"#, "at least one"),
        (r#"{"names":[3]}"#, "a name is a string"),
        (r#"{"names":[""]}"#, "1 to 128"),
        (r#"{"names":["p0"]}"#, "spelled as an id"),
        (r#"{"clear":true}"#, "unknown field 'clear'"),
        ("not json", ""),
        ("[1]", ""),
    ] {
        let r = clear(addr, body);
        assert_error(&r, 400, "invalid_request_error", part);
        assert_eq!(
            stable(&listing(addr)),
            stable(&before),
            "{body:?} cleared something"
        );
    }
    assert_eq!(get(addr, "/cache").status, 200);
}

/// `{"ids":[…]}`, `{"kind":"slot"}` and `{"all":true}` each drop what they name and report it. A
/// state no longer there is a 404 by name, and the clear that named it drops nothing, so an
/// unknown id among known ones leaves the known ones. Ids are not reused after a state leaves.
/// Mutants: ids validated after the drop, a named id clearing its neighbour, `all` leaving the slots.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_by_ids_by_slot_and_all_names_what_went() {
    let addr = start_plain(Some(TTL));
    two_conversations(addr);
    ask(addr, "mnomno");
    let before = listing(addr);
    assert_eq!(ids(&before), ["s0", "p0", "p1"], "{before}");
    let (p0, p1, s0) = (
        entry(&before, "p0").clone(),
        entry(&before, "p1").clone(),
        entry(&before, "s0").clone(),
    );

    // An id that is not there: a 404, and p0, named beside it, stays.
    let r = clear(addr, r#"{"ids":["p0","p9"]}"#);
    assert_error(&r, 404, "not_found_error", "p9 is not in the prompt cache");
    assert_eq!(
        stable(&listing(addr)),
        stable(&before),
        "the clear that named p9 dropped p0"
    );

    // One state by id, twice: the second is a 404 for the state is gone.
    let r = clear(addr, r#"{"ids":["p1"]}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(
        v["cleared"],
        json!([{
            "id": "p1", "kind": "prompt", "name": null, "pinned": false,
            "tokens": p1["tokens"], "bytes": p1["bytes"],
        }]),
        "{v}"
    );
    assert_eq!(v["freed"]["host_bytes"], p1["bytes"]);
    assert_eq!(
        (&v["left_pinned"], &v["orphaned"]),
        (&json!(0), &json!([])),
        "{v}"
    );
    assert_eq!(ids(&listing(addr)), ["s0", "p0"]);
    assert_error(
        &clear(addr, r#"{"ids":["p1"]}"#),
        404,
        "not_found_error",
        "p1 is not in",
    );

    // A name nothing holds: a 404 by name, and nothing dropped, the known id beside it included.
    let r = clear(addr, r#"{"ids":["p0"],"names":["base"]}"#);
    assert_error(&r, 404, "not_found_error", "no cache is named \"base\"");
    assert_eq!(
        ids(&listing(addr)),
        ["s0", "p0"],
        "the clear that named base dropped p0"
    );

    // A new state gets a new id, never p1's.
    ask(addr, "qrsqrs");
    assert_eq!(ids(&listing(addr)), ["s0", "p0", "p2"]);

    // The slot by kind, and by id: the sequence's positions go and the prompt cache stays.
    let r = clear(addr, r#"{"kind":"slot","slot":0}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["cleared"][0]["id"], "s0", "{v}");
    assert_eq!(v["cleared"][0]["kind"], "slot", "{v}");
    assert_eq!(v["freed"]["host_bytes"], 0, "{v}");
    assert!(v["freed"]["slot_positions"].as_u64() > Some(0), "{v}");
    assert!(v["gave_back"].is_null(), "{v}");
    let after = listing(addr);
    assert_eq!(entry(&after, "s0")["tokens"], 0, "{after}");
    assert_eq!(ids(&after), ["s0", "p0", "p2"], "{after}");
    // An empty slot clears nothing and says so.
    let v = clear(addr, r#"{"ids":["s0"]}"#).json();
    assert_eq!(v["cleared"], json!([]), "{v}");
    assert_eq!(v["freed"]["slot_positions"], 0, "{v}");

    // Everything.
    ask(addr, "abcabcabb");
    let r = clear(addr, r#"{"all":true}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let went: Vec<&str> = v["cleared"]
        .as_array()
        .expect("cleared")
        .iter()
        .map(|e| e["id"].as_str().expect("id"))
        .collect();
    assert!(
        went.contains(&"s0") && went.contains(&"p0") && went.contains(&"p2"),
        "{v}"
    );
    let after = listing(addr);
    assert_eq!(
        (ids(&after), &after["ram"]["used_bytes"]),
        (vec!["s0".to_owned()], &json!(0)),
        "{after}"
    );
    assert_eq!(entry(&after, "s0")["tokens"], 0);
    assert_eq!(
        (&v["left_pinned"], &v["orphaned"]),
        (&json!(0), &json!([])),
        "{v}"
    );
    // `pinned` with `all` takes the same here (nothing is pinned: a named cache is made by the fork
    // round), and says none was left.
    ask(addr, "abcabcabb");
    let v = clear(addr, r#"{"all":true,"pinned":true}"#).json();
    assert_eq!(
        (&v["left_pinned"], &v["orphaned"]),
        (&json!(0), &json!([])),
        "{v}"
    );
    assert_eq!(ids(&listing(addr)), ["s0"], "{v}");
    let _ = (p0, s0);
}

/// A slot that runs a request is a 503 at once with `Retry-After`, as `/slots`' actions answer, saying
/// which slot runs it, for the clear that names it, for `all` and for the prompt cache (a copy of a
/// state may be landing while a request runs); the request goes on and ends, and the clear then goes
/// through. Mutants: the clear reserving nothing; the 503 without `Retry-After`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_while_a_request_runs_is_a_503() {
    let (addr, latch, held) = held_in_a_step();
    let before = listing(addr);
    for body in [
        r#"{"kind":"slot","slot":0}"#,
        r#"{"ids":["s0"]}"#,
        r#"{"all":true}"#,
        r#"{"kind":"prompt"}"#,
    ] {
        let r = clear(addr, body);
        assert_error(
            &r,
            503,
            "unavailable_error",
            "slot 0 is processing a request",
        );
        assert_eq!(r.header("retry-after"), Some("1"), "{body}");
    }
    assert_eq!(
        ids(&listing(addr)),
        ids(&before),
        "a refused clear dropped something"
    );
    latch.release();
    assert_eq!(held.join().expect("the held request").status, 200);
    let r = clear(addr, r#"{"all":true}"#);
    assert_eq!(r.status, 200, "{}", r.body);
}

/// After `{"all":true}` every slot says it holds nothing on `GET /slots` and `GET /metrics`
/// (`kv_cache_tokens`), at one slot and at two, where the second slot is erased only by a clear that
/// reserves them all. Mutants: the clear's all-slots arm not publishing the slots it erased;
/// `Reserve::All` as `Reserve::One(0)`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_all_leaves_slots_and_metrics_at_zero() {
    for parallel in [1usize, 2] {
        let engine = MockEngine::new(4096)
            .with_slots(parallel)
            .with_cache_ram(1 << 20);
        let addr = start(Box::new(engine), parallel, None, ApiKeys::default());
        two_conversations(addr);
        let positions = |addr| -> Vec<u64> {
            let r = get(addr, "/slots");
            assert_eq!(r.status, 200, "{}", r.body);
            r.json()
                .as_array()
                .expect("slots")
                .iter()
                .map(|s| s["n_past"].as_u64().expect("n_past"))
                .collect()
        };
        let held = positions(addr);
        assert!(
            held.iter().all(|&n| n > 0),
            "parallel {parallel}: every slot holds its conversation: {held:?}"
        );
        assert!(metric(&get(addr, "/metrics").body, "kv_cache_tokens") > 0.0);
        let r = clear(addr, r#"{"all":true}"#);
        assert_eq!(r.status, 200, "parallel {parallel}: {}", r.body);
        assert_eq!(
            positions(addr),
            vec![0; parallel],
            "parallel {parallel}: /slots"
        );
        let m = get(addr, "/metrics").body;
        assert_eq!(
            metric(&m, "kv_cache_tokens"),
            0.0,
            "parallel {parallel}: {m}"
        );
        assert_eq!(
            metric(&m, "kv_cache_usage_ratio"),
            0.0,
            "parallel {parallel}"
        );
    }
}

/// A key of `read` scope lists the cache and cannot clear it; a key of `admin` scope can; no key is
/// a 401. Mutants: `GET /cache` out of the read scope, `POST /cache/clear` into it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_read_key_lists_the_cache_and_cannot_clear_it() {
    let dir = fresh_dir("cache-keys");
    let file = dir.join("keys");
    std::fs::write(&file, "sk-look scope=read\nsk-root\n").expect("the key file");
    let mut keys = ApiKeys::default();
    keys.add("--api-key-file", &file.display().to_string())
        .unwrap_or_else(|e| panic!("keys: {e}"));
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    let addr = start(Box::new(engine), 1, Some(TTL), keys);
    let with = |key: &str, method: &str, path: &str, body: Option<&str>| {
        let bearer = format!("Bearer {key}");
        call_headers(addr, method, path, &[("Authorization", &bearer)], body)
    };
    let post_ask = |key: &str| {
        let body = r#"{"prompt":"abcabc","n_predict":5,"temperature":0}"#;
        with(key, "POST", "/completion", Some(body))
    };
    assert_eq!(post_ask("sk-root").status, 200);
    assert_eq!(post_ask("sk-root").status, 200);

    let r = with("sk-look", "GET", "/cache", None);
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["object"], "cache");
    for body in [r#"{"all":true}"#, r#"{"kind":"prompt"}"#, ""] {
        let r = with("sk-look", "POST", "/cache/clear", Some(body));
        assert_error(&r, 403, "permission_error", "scope does not reach");
    }
    assert_error(
        &call(addr, "GET", "/cache", None),
        401,
        "authentication_error",
        "Invalid API Key",
    );
    assert_error(
        &call(addr, "POST", "/cache/clear", Some(r#"{"all":true}"#)),
        401,
        "authentication_error",
        "Invalid API Key",
    );
    let kept = with("sk-root", "GET", "/cache", None).json();
    assert!(
        entry(&kept, "s0")["tokens"].as_u64() > Some(0),
        "a refused clear dropped the sequence: {kept}"
    );
    let r = with("sk-root", "POST", "/cache/clear", Some(r#"{"all":true}"#));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        entry(&with("sk-look", "GET", "/cache", None).json(), "s0")["tokens"],
        0
    );
    super::super::common::drop_dir(&dir);
}

/// On an engine whose slots take turns, the clear of one slot (`kind` slot, one slot's `ids`) and of
/// the prompt cache go through, and a clear of several slots is a 501 by name saying what to send
/// instead, clearing nothing; the listing carries the parked states of the slots.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_clear_on_a_turn_taking_engine_is_one_slot_at_a_time() {
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    let addr = start_swap(Box::new(engine), 2, ROOMY);
    ask(addr, "abcabc");
    ask(addr, "xyzxyz");
    let before = listing(addr);
    let held: Vec<String> = ids(&before)
        .into_iter()
        .filter(|i| i.starts_with('s'))
        .collect();
    assert_eq!(held, ["s0", "s1"], "{before}");
    let r = clear(addr, r#"{"all":true}"#);
    assert_error(&r, 501, "not_supported_error", "take turns");
    assert_eq!(
        stable(&listing(addr)),
        stable(&before),
        "the refused clear dropped something"
    );
    let r = clear(addr, r#"{"ids":["s0","s1"]}"#);
    assert_error(&r, 501, "not_supported_error", "take turns");

    let r = clear(addr, r#"{"kind":"slot","slot":1}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    let after = listing(addr);
    assert_eq!(entry(&after, "s1")["tokens"], 0, "{after}");
    assert_eq!(
        entry(&after, "s0")["tokens"],
        entry(&before, "s0")["tokens"],
        "the other slot is as it was"
    );
    let r = clear(addr, r#"{"kind":"prompt"}"#);
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.json()["gave_back"].is_null());
}
