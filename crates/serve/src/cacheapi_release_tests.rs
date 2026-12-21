//! Session cache release (`cache_release` in `/props`, `cache_key` on generation
//! routes, `POST /cache/release`, and `/metrics` counters).

use std::net::SocketAddr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::super::testserve::{mock_config, roundtrip, roundtrip_head};
use super::super::{Server, SlotConfig, relock};
use crate::engine::{Engine, EngineError, Tokenizer};
use crate::flag::ApiKeys;
use crate::{MockEngine, MockGiveback};

const EVIL: &str = "http://evil.example";
const BOUND: Duration = Duration::from_secs(10);
const RESET: MockGiveback = MockGiveback::Reset {
    floor: 4,
    bytes: 4096,
};

fn spawn_with(
    engine: Box<dyn Engine>,
    keys: ApiKeys,
    parallel: usize,
) -> (SocketAddr, Arc<super::super::State>) {
    let mut cfg = mock_config();
    cfg.api_keys = keys;
    let slots = SlotConfig {
        parallel,
        ..SlotConfig::default()
    };
    let server = Server::bind_with("127.0.0.1:0", engine, cfg, slots).expect("bind");
    let addr = server.local_addr().expect("addr");
    let (state, _end) = server.start().expect("start");
    (addr, state)
}

fn get_json(addr: SocketAddr, path: &str, headers: &[(&str, &str)]) -> (u16, Value) {
    let (status, text) = roundtrip(addr, "GET", path, headers, "");
    let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path} {status}: {e}: {text}"));
    (status, v)
}

fn post_json(addr: SocketAddr, path: &str, headers: &[(&str, &str)], body: &Value) -> (u16, Value) {
    let (status, text) = roundtrip(addr, "POST", path, headers, &body.to_string());
    let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path} {status}: {e}: {text}"));
    (status, v)
}

fn slot_tokens(cache: &Value, slot: usize) -> u64 {
    cache["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .find(|e| e["id"] == format!("s{slot}"))
        .expect("slot entry")["tokens"]
        .as_u64()
        .expect("tokens")
}

fn prompt_entries(cache: &Value) -> usize {
    cache["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .count()
}

fn metric_value(text: &str, name: &str) -> u64 {
    let prefix = format!("llamacpp:{name} ");
    text.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
        .trim()
        .parse::<u64>()
        .expect("integer counter")
}

/// `/props` declares `"cache_release": 1`, and bad `cache_key` shapes are
/// refused with 400 naming `"cache_key"` on both generation routes and
/// `POST /cache/release`.
#[test]
fn props_declares_cache_release_and_bad_keys_are_400_naming_cache_key() {
    let engine = MockEngine::new(256).with_cache_ram(1 << 20);
    let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);

    let (status, props) = get_json(addr, "/props", &[]);
    assert_eq!(status, 200);
    assert_eq!(props["cache_release"], json!(1), "{props}");

    let long_bad = "a".repeat(129);
    let bad_values = [
        json!(""),
        json!(long_bad),
        json!("has space"),
        json!("bad/slash"),
        json!("bad:colon"),
        json!("한글"),
        json!(123),
        json!(true),
        json!([]),
        json!({}),
    ];
    for bad in &bad_values {
        // Generation routes
        for (path, mut body) in [
            (
                "/v1/chat/completions",
                json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":2}),
            ),
            (
                "/v1/messages",
                json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":2}),
            ),
            ("/v1/responses", json!({"input":"hi","max_output_tokens":2})),
            ("/completion", json!({"prompt":"hi","n_predict":2})),
            ("/v1/completions", json!({"prompt":"hi","max_tokens":2})),
        ] {
            body["cache_key"] = bad.clone();
            let (status, v) = post_json(addr, path, &[], &body);
            assert_eq!(status, 400, "{path} with {bad}: {v}");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("cache_key")),
                "{path} error message must name cache_key: {v}"
            );
            // Anthropic `/v1/messages` omits `param` in its error envelope; all
            // other routes set `error.param == "cache_key"`.
            if path != "/v1/messages" {
                assert_eq!(v["error"]["param"], json!("cache_key"), "{path}: {v}");
            }
        }
        // Release route
        let (status, v) = post_json(addr, "/cache/release", &[], &json!({"cache_key": bad}));
        assert_eq!(status, 400, "release with {bad}: {v}");
        assert_eq!(v["error"]["param"], json!("cache_key"), "{v}");
    }

    // Missing / null / empty body / unknown field on /cache/release -> 400 naming field.
    for (raw, param) in [
        ("", "cache_key"),
        ("{}", "cache_key"),
        (r#"{"cache_key":null}"#, "cache_key"),
        (r#"{"cache_key":"ok","extra":1}"#, "extra"),
    ] {
        let (status, text) = roundtrip(addr, "POST", "/cache/release", &[], raw);
        assert_eq!(status, 400, "{raw}: {text}");
        let v: Value = serde_json::from_str(&text).expect("json");
        assert_eq!(v["error"]["param"], json!(param), "{raw}: {v}");
    }

    // Valid edge lengths (1 byte and 128 bytes with all allowed character classes).
    let max_ok = format!("A0_z-{}", "9".repeat(123));
    assert_eq!(max_ok.len(), 128);
    for ok in ["a", &max_ok] {
        let (status, v) = post_json(addr, "/cache/release", &[], &json!({"cache_key": ok}));
        assert_eq!(status, 200, "{ok}: {v}");
    }
}

/// Spec §5.4 / §6 same-output + trunk test: a greedy request with `cache_key`
/// produces the exact same tokens and restored-positions count (`cache_n`) as
/// the same request without `cache_key`; releasing the key erases the slot and
/// preserves the shared-prefix trunk so a third keyless request still restores
/// from it.
#[test]
fn request_with_cache_key_matches_keyless_and_release_preserves_trunk() {
    let prefix = "system prompt and tool definitions shared across sessions: ";
    let prompt_a = format!("{prefix}question alpha");
    let prompt_b = format!("{prefix}question beta");
    let prompt_c = format!("{prefix}question gamma");

    let run_pair = |with_key: bool| {
        let engine = MockEngine::new(512).with_cache_ram(1 << 20);
        let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);
        let req1 = json!({
            "prompt": prompt_a,
            "n_predict": 6,
            "temperature": 0.0,
            "return_tokens": true,
        });
        let (s1, v1) = post_json(addr, "/completion", &[], &req1);
        assert_eq!(s1, 200, "{v1}");

        let mut req2 = json!({
            "prompt": prompt_b,
            "n_predict": 6,
            "temperature": 0.0,
            "return_tokens": true,
        });
        if with_key {
            req2["cache_key"] = json!("deadbeef00112233445566778899aabb");
        }
        let (s2, v2) = post_json(addr, "/completion", &[], &req2);
        assert_eq!(s2, 200, "{v2}");
        (addr, v2)
    };

    let (_addr_plain, plain) = run_pair(false);
    let (addr_keyed, keyed) = run_pair(true);

    assert_eq!(keyed["content"], plain["content"], "identical output text");
    assert_eq!(keyed["tokens"], plain["tokens"], "identical token ids");
    assert_eq!(
        keyed["timings"]["cache_n"], plain["timings"]["cache_n"],
        "identical restored positions"
    );
    let restored_second = keyed["timings"]["cache_n"].as_u64().expect("cache_n");
    assert!(restored_second > 20, "shared prefix restored: {keyed}");

    // Release the keyed session: slot 0 is erased, 1 unclaimed trunk stays in
    // prompt cache.
    let (status, rel) = post_json(
        addr_keyed,
        "/cache/release",
        &[],
        &json!({"cache_key": "deadbeef00112233445566778899aabb"}),
    );
    assert_eq!(status, 200, "{rel}");
    assert_eq!(rel["released"]["slots"], json!(1), "{rel}");
    assert!(rel["freed"]["slot_positions"].as_u64().unwrap_or(0) > 0);
    assert_eq!(rel["pending"], json!(0));

    let (_, cache) = get_json(addr_keyed, "/cache", &[]);
    assert_eq!(slot_tokens(&cache, 0), 0, "slot 0 erased: {cache}");
    assert_eq!(prompt_entries(&cache), 1, "one trunk kept: {cache}");

    // Third keyless request restores the shared prefix from the trunk.
    let (s3, v3) = post_json(
        addr_keyed,
        "/completion",
        &[],
        &json!({
            "prompt": prompt_c,
            "n_predict": 4,
            "temperature": 0.0,
        }),
    );
    assert_eq!(s3, 200, "{v3}");
    let restored_third = v3["timings"]["cache_n"].as_u64().expect("cache_n");
    assert_eq!(
        restored_third, restored_second,
        "third keyless request restored the full shared prefix from the trunk"
    );
}

/// Sequential keyed sessions share one trunk; releasing session 2 drops its
/// state and slot completely, reports `gave_back` accurately (bytes on Reset,
/// 0 on Off/second call, null when unsupported), leaves other keys and pinned
/// caches untouched, and increments `/metrics` counters.
#[test]
fn release_reports_giveback_is_idempotent_and_updates_metrics() {
    let prefix = "shared system prompt and tools for every tongs run: ";
    for (give, first_gb, second_gb) in [
        (Some(RESET), json!(4096), json!(0)),
        (Some(MockGiveback::Off), json!(0), json!(0)),
        (None, Value::Null, Value::Null),
    ] {
        let engine = MockEngine::new(512).with_cache_ram(1 << 20);
        let engine = match give {
            Some(g) => engine.with_giveback(g),
            None => engine,
        };
        let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);

        // Unknown key is idempotent 200 with zeros.
        let (status, unk) = post_json(
            addr,
            "/cache/release",
            &[],
            &json!({"cache_key": "never-seen"}),
        );
        assert_eq!(status, 200, "{unk}");
        assert_eq!(
            unk,
            json!({
                "released": {"states": 0, "slots": 0},
                "freed": {"host_bytes": 0, "slot_positions": 0},
                "gave_back": second_gb,
                "pending": 0,
            })
        );

        // Session 1 runs and releases -> slot erased with give_back, 1 trunk kept.
        let (s1, _) = post_json(
            addr,
            "/completion",
            &[],
            &json!({
                "prompt": format!("{prefix}session one task"),
                "n_predict": 4,
                "temperature": 0.0,
                "cache_key": "sess-1",
            }),
        );
        assert_eq!(s1, 200);
        let (status, r1) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "sess-1"}));
        assert_eq!(status, 200, "{r1}");
        assert_eq!(r1["released"]["slots"], json!(1), "{r1}");
        assert_eq!(r1["gave_back"], first_gb, "{give:?}: {r1}");
        assert_eq!(r1["pending"], json!(0));

        // Second release of sess-1 is idempotent (zeros, gave_back 0/null).
        let (status, r1_again) =
            post_json(addr, "/cache/release", &[], &json!({"cache_key": "sess-1"}));
        assert_eq!(status, 200, "{r1_again}");
        assert_eq!(r1_again["released"]["slots"], json!(0));
        assert_eq!(r1_again["freed"]["slot_positions"], json!(0));
        assert_eq!(r1_again["gave_back"], second_gb, "{give:?}: {r1_again}");

        // Session 2 shares prefix -> restores from trunk -> releases -> still
        // only 1 trunk in cache, slot 0 erased, gave_back reported again.
        let (s2, v2) = post_json(
            addr,
            "/completion",
            &[],
            &json!({
                "prompt": format!("{prefix}session two task"),
                "n_predict": 4,
                "temperature": 0.0,
                "cache_key": "sess-2",
            }),
        );
        assert_eq!(s2, 200);
        assert!(v2["timings"]["cache_n"].as_u64().unwrap_or(0) > 10);
        let (status, r2) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "sess-2"}));
        assert_eq!(status, 200, "{r2}");
        assert_eq!(r2["released"]["slots"], json!(1));
        assert_eq!(r2["gave_back"], first_gb, "{give:?}: {r2}");

        let (_, cache) = get_json(addr, "/cache", &[]);
        assert_eq!(slot_tokens(&cache, 0), 0);
        assert_eq!(prompt_entries(&cache), 1, "still only one trunk: {cache}");

        // Metrics reflect all 4 release calls and 2 released slots.
        let (ms, metrics) = roundtrip(addr, "GET", "/metrics", &[], "");
        assert_eq!(ms, 200);
        assert_eq!(metric_value(&metrics, "cache_releases_total"), 4);
        assert_eq!(metric_value(&metrics, "slot_sequences_released_total"), 2);
        assert!(metric_value(&metrics, "slot_positions_released_total") > 20);
        // State release counters are always exposed.
        let _ = metric_value(&metrics, "prompt_cache_released_states_total");
        let _ = metric_value(&metrics, "prompt_cache_released_bytes_total");
    }
}

/// Multi-slot isolation + all three chat/API routes (`/v1/chat/completions`,
/// `/v1/messages`, `/v1/responses`): releasing key A drops only A's slot and
/// never touches key B's slot.
#[test]
fn release_isolates_keys_and_works_across_chat_messages_and_responses() {
    let engine = MockEngine::new(512).with_slots(2).with_cache_ram(0);
    let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 2);

    // /v1/chat/completions tags slot 0 with key-a; /v1/messages carries a
    // distinct system prompt so its shared prefix stays below the 10 % slot
    // similarity floor and seats on empty slot 1 with key-b.
    let (s, _) = post_json(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "messages": [
                {"role": "system", "content": "alpha_system_prompt_11111111111111111111111111111111111111"},
                {"role": "user", "content": "alpha topic one"},
            ],
            "max_tokens": 3,
            "temperature": 0.0,
            "cache_key": "key-a",
        }),
    );
    assert_eq!(s, 200);
    let (s, _) = post_json(
        addr,
        "/v1/messages",
        &[],
        &json!({
            "system": "beta_system_prompt_9999999999999999999999999999999999999999",
            "messages": [{"role": "user", "content": "zzzz completely different topic"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "cache_key": "key-b",
        }),
    );
    assert_eq!(s, 200);
    let (_, cache) = get_json(addr, "/cache", &[]);
    assert!(
        slot_tokens(&cache, 0) > 0 && slot_tokens(&cache, 1) > 0,
        "{cache}"
    );

    // Release key-a -> only slot 0 erased; slot 1 stays intact.
    let (s, r) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "key-a"}));
    assert_eq!(s, 200, "{r}");
    assert_eq!(r["released"]["slots"], json!(1), "{r}");
    let (_, cache) = get_json(addr, "/cache", &[]);
    assert_eq!(slot_tokens(&cache, 0), 0, "{cache}");
    assert!(slot_tokens(&cache, 1) > 0, "key-b untouched: {cache}");

    // /v1/responses tags the now-empty slot 0 with key-c.
    let (s, _) = post_json(
        addr,
        "/v1/responses",
        &[],
        &json!({
            "input": "responses route message",
            "max_output_tokens": 3,
            "temperature": 0.0,
            "cache_key": "key-c",
        }),
    );
    assert_eq!(s, 200);
    let (_, cache) = get_json(addr, "/cache", &[]);
    assert!(slot_tokens(&cache, 0) > 0, "{cache}");

    // Release key-c -> slot 0 erased again, key-b on slot 1 still untouched.
    let (s, r) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "key-c"}));
    assert_eq!(s, 200, "{r}");
    assert_eq!(r["released"]["slots"], json!(1), "{r}");
    let (_, cache) = get_json(addr, "/cache", &[]);
    assert_eq!(slot_tokens(&cache, 0), 0);
    assert!(slot_tokens(&cache, 1) > 0);
}

/// Auth scope & cross-origin gates: `scope=inference` is enough (403 for
/// `scope=read`, 401 without key); keyless server refuses foreign `Origin`
/// with 403 `cross_origin_write` (including preflight), and accepts local or
/// absent `Origin`.
#[test]
fn release_auth_scope_and_cross_origin_gates() {
    // Keyless server: foreign Origin refused on POST and OPTIONS preflight.
    let engine = MockEngine::new(256).with_cache_ram(1 << 20);
    let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);
    let (status, v) = post_json(
        addr,
        "/cache/release",
        &[("Origin", EVIL)],
        &json!({"cache_key": "abc"}),
    );
    assert_eq!(status, 403, "{v}");
    assert_eq!(v["error"]["type"], json!("cross_origin_write"), "{v}");

    let (status, head, _) = roundtrip_head(
        addr,
        "OPTIONS",
        "/cache/release",
        &[("Origin", EVIL), ("Access-Control-Request-Method", "POST")],
        "",
    );
    assert_eq!(status, 403, "{head}");
    assert!(
        !head.to_ascii_lowercase().contains("access-control-"),
        "{head}"
    );

    let (status, v) = post_json(
        addr,
        "/cache/release",
        &[("Origin", "http://localhost:3000")],
        &json!({"cache_key": "abc"}),
    );
    assert_eq!(status, 200, "{v}");

    // Keyed server: inference allowed (even with foreign Origin), read -> 403,
    // missing key -> 401.
    let (keys, _) = crate::flag::key_file(
        "release-scopes",
        "sk-inf scope=inference\nsk-rd scope=read\n",
    );
    let engine = MockEngine::new(256).with_cache_ram(1 << 20);
    let (addr, _state) = spawn_with(Box::new(engine), keys.expect("keys"), 1);

    let (status, _) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "abc"}));
    assert_eq!(status, 401);

    let (status, _) = post_json(
        addr,
        "/cache/release",
        &[("Authorization", "Bearer sk-rd")],
        &json!({"cache_key": "abc"}),
    );
    assert_eq!(status, 403);

    let (status, v) = post_json(
        addr,
        "/cache/release",
        &[("Authorization", "Bearer sk-inf"), ("Origin", EVIL)],
        &json!({"cache_key": "abc"}),
    );
    assert_eq!(status, 200, "{v}");
}

/// Two-step gate engine for deterministic busy-slot pending release testing:
/// blocks at `step == 1` (first decode step) and again at `step == 2`, letting
/// the worker execute `Reserve::Cache` release between the two steps while the
/// slot is still `Use::Running`.
#[derive(Default)]
struct StepGate {
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

impl StepGate {
    /// Engine thread enters step `n` and waits until the test allows step `n`.
    fn pause_at(&self, n: usize) {
        let mut g = self.state.lock().expect("gate");
        g.0 = n;
        self.cv.notify_all();
        while g.1 < n {
            g = self.cv.wait(g).expect("gate");
        }
    }

    fn wait_reached(&self, n: usize) -> bool {
        let g = self.state.lock().expect("gate");
        let (g, _) = self
            .cv
            .wait_timeout_while(g, BOUND, |s| s.0 < n)
            .expect("gate");
        g.0 >= n
    }

    fn allow_through(&self, n: usize) {
        self.state.lock().expect("gate").1 = n;
        self.cv.notify_all();
    }
}

struct SteppedEngine {
    inner: MockEngine,
    gate: Arc<StepGate>,
    step: usize,
}

impl Engine for SteppedEngine {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.step = 0;
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.step += 1;
        // Step 1 is the prompt's closing token inside `Worker::start`; step 2
        // runs in Round 1's `Worker::step`; Round 2's top runs `take_actions`
        // (our `Reserve::Cache` release) BEFORE step 3!
        if self.step == 2 || self.step == 3 {
            self.gate.pause_at(self.step);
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
    fn gave_back_bytes(&self) -> Option<u64> {
        self.inner.gave_back_bytes()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
}

/// Releasing a key whose slot is still busy generating returns 200 immediately
/// with `"pending": 1` (never 503, never waiting for generation to finish), and
/// once that generation finishes, the slot is automatically erased through the
/// reset give-back path.
#[test]
fn busy_slot_answers_pending_immediately_and_erases_when_done() {
    let gate = Arc::new(StepGate::default());
    let engine = SteppedEngine {
        inner: MockEngine::new(256).with_giveback(RESET),
        gate: Arc::clone(&gate),
        step: 0,
    };
    let (addr, state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);

    // Start a 4-token generation with cache_key "busy-session".
    let gen_handle = std::thread::spawn(move || {
        post_json(
            addr,
            "/completion",
            &[],
            &json!({
                "prompt": "ab ab ab ab ab",
                "n_predict": 4,
                "temperature": 0.0,
                "ignore_eos": true,
                "cache_key": "busy-session",
            }),
        )
    });
    assert!(gate.wait_reached(2), "generation reached step 2");

    // Queue POST /cache/release while step 2 is held, wait until the action is
    // actually queued on the board, then let step 2 finish so the worker enters
    // round 2, runs Reserve::Cache release immediately, and blocks at step 3.
    let t0 = Instant::now();
    let rel_handle = std::thread::spawn(move || {
        post_json(
            addr,
            "/cache/release",
            &[],
            &json!({"cache_key": "busy-session"}),
        )
    });
    while relock(&state.shared.board).actions_len() == 0 {
        assert!(t0.elapsed() < BOUND, "release never queued on board");
        std::thread::sleep(Duration::from_millis(5));
    }
    // Release step 2; step 3 holds generation open so release MUST return
    // before generation ends.
    gate.allow_through(2);
    assert!(gate.wait_reached(3), "generation reached step 3");

    let (status, rel) = rel_handle.join().expect("release answered while busy");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "release waited too long: {:?}",
        t0.elapsed()
    );
    assert_eq!(status, 200, "{rel}");
    assert_eq!(rel["pending"], json!(1), "{rel}");
    assert_eq!(rel["released"]["slots"], json!(0), "{rel}");
    assert_eq!(rel["gave_back"], json!(0), "{rel}");

    // Now let generation finish: deferred release erases slot 0 and runs reset
    // give-back before the response completes.
    gate.allow_through(3);
    let (gen_status, gen_body) = gen_handle.join().expect("generation finished");
    assert_eq!(gen_status, 200, "{gen_body}");

    let (_, cache) = get_json(addr, "/cache", &[]);
    assert_eq!(
        slot_tokens(&cache, 0),
        0,
        "deferred release erased slot 0: {cache}"
    );
    assert_eq!(
        cache["gave_back"],
        json!(4096),
        "deferred reset gave back VRAM: {cache}"
    );

    let (ms, metrics) = roundtrip(addr, "GET", "/metrics", &[], "");
    assert_eq!(ms, 200);
    assert_eq!(metric_value(&metrics, "cache_releases_total"), 1);
    assert_eq!(metric_value(&metrics, "slot_sequences_released_total"), 1);
    assert!(metric_value(&metrics, "slot_positions_released_total") > 0);
}

/// Prompt-cache states claimed only by `cache_key` are dropped and reported in
/// `released.states`, `freed.host_bytes`, and `/metrics`, while a pinned named
/// cache, an unclaimed shared trunk, and another owner's slot stay untouched.
#[test]
fn release_drops_keyed_prompt_cache_state_and_spares_pinned_and_keyless() {
    let prefix = "shared system prompt and tools for every tongs run: ";
    let engine = MockEngine::new(512).with_cache_ram(1 << 20);
    let (addr, _state) = spawn_with(Box::new(engine), ApiKeys::default(), 1);

    // 1. Pin a named cache via POST /cache/fork.
    let (s, fork) = post_json(
        addr,
        "/cache/fork",
        &[],
        &json!({
            "name": "pinned-base",
            "append": {"prompt": "pinned independent base content for fork test"},
        }),
    );
    assert_eq!(s, 200, "{fork}");

    // 2. Establish an unclaimed shared trunk for `prefix` by running a keyless
    //    request followed by session A (cutting slot 0 saves the keyless state
    //    into the prompt cache as unclaimed).
    let (s, _) = post_json(
        addr,
        "/completion",
        &[],
        &json!({
            "prompt": format!("{prefix}keyless baseline conversation"),
            "n_predict": 4,
            "temperature": 0.0,
        }),
    );
    assert_eq!(s, 200);

    // Run a different keyless prompt first so the baseline above is pushed into
    // the prompt cache as an unclaimed trunk (`2 * k < held.len()`).
    let (s, _) = post_json(
        addr,
        "/completion",
        &[],
        &json!({
            "prompt": "unrelated keyless prompt to flush baseline into prompt cache",
            "n_predict": 4,
            "temperature": 0.0,
        }),
    );
    assert_eq!(s, 200);

    // 3. Session A restores `prefix` from the unclaimed trunk, generates, and
    //    then another unrelated keyless request cuts slot 0 so Session A's
    //    state is saved into the prompt cache under `claims = {"sess-a"}`.
    let (s, va) = post_json(
        addr,
        "/completion",
        &[],
        &json!({
            "prompt": format!("{prefix}session alpha private turn"),
            "n_predict": 4,
            "temperature": 0.0,
            "cache_key": "sess-a",
        }),
    );
    assert_eq!(s, 200, "{va}");
    assert!(va["timings"]["cache_n"].as_u64().unwrap_or(0) > 10);

    let (s, _) = post_json(
        addr,
        "/completion",
        &[],
        &json!({
            "prompt": "second unrelated keyless request now occupying slot zero",
            "n_predict": 4,
            "temperature": 0.0,
        }),
    );
    assert_eq!(s, 200);

    let (_, before) = get_json(addr, "/cache", &[]);
    let slot0_before = slot_tokens(&before, 0);
    let prompts_before = prompt_entries(&before);
    assert!(slot0_before > 0);
    assert!(prompts_before >= 3, "pinned + trunk + sess-a: {before}");

    // 4. Release sess-a: its prompt-cache state drops, slot 0 (owned by the
    //    keyless request) and pinned-base and the unclaimed trunk all survive.
    let (s, rel) = post_json(addr, "/cache/release", &[], &json!({"cache_key": "sess-a"}));
    assert_eq!(s, 200, "{rel}");
    assert_eq!(rel["released"]["states"], json!(1), "{rel}");
    assert_eq!(
        rel["released"]["slots"],
        json!(0),
        "keyless slot untouched: {rel}"
    );
    let freed_bytes = rel["freed"]["host_bytes"].as_u64().expect("host_bytes");
    assert!(freed_bytes > 0, "{rel}");

    let (_, after) = get_json(addr, "/cache", &[]);
    assert_eq!(
        slot_tokens(&after, 0),
        slot0_before,
        "keyless slot 0 untouched"
    );
    assert_eq!(prompt_entries(&after), prompts_before - 1, "{after}");
    assert!(
        after["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .any(|e| e["name"] == "pinned-base"),
        "pinned cache untouched: {after}"
    );

    let (ms, metrics) = roundtrip(addr, "GET", "/metrics", &[], "");
    assert_eq!(ms, 200);
    assert_eq!(metric_value(&metrics, "cache_releases_total"), 1);
    assert_eq!(
        metric_value(&metrics, "prompt_cache_released_states_total"),
        1
    );
    assert_eq!(
        metric_value(&metrics, "prompt_cache_released_bytes_total"),
        freed_bytes
    );
}
