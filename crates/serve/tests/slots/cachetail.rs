//! Gate: the tail rule over HTTP (`BLOOMERY_CACHE_TAIL`, `genloop::cachetail`): a prompt of
//! 8,300 ids, then three requests that continue its first 8,300 ids with a short tail of their own, on one
//! slot of the mock whose snapshots run off the request path. The first request's state is copied
//! (nothing is predicted yet); the later ones leave states the cache restores all but ~50 rows of, and
//! the next request follows within the copy's time, so none is copied: `/metrics`' one counter says
//! so, `GET /cache` lists the one state, and the engine took one snapshot. A request that waits for the
//! slot when another ends is the worker's to tell the slot ([`Slot::set_queued`]): with a long gap
//! behind it, the state of the request that ends with another queued is still skipped, and the
//! request that ends alone after it is copied.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use serde_json::json;
use serve::flag::ApiKeys;
use serve::{
    Engine, EngineError, MockEngine, Pending, SaveStats, Saved, SlotConfig, StateError, Tokenizer,
};

use super::{BOUND, config};
use crate::common::{get, post};
use crate::{Latch, metric, wait_deferred};

/// The copy the mock's snapshot takes: long beside the gap between two requests on loopback, so the
/// rule's prediction (the gap against the copy's rate) holds on a loaded machine too.
const COPY: Duration = Duration::from_millis(400);

#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_state_the_cache_restores_all_but_a_tail_of_is_not_copied_and_is_counted() {
    let (engine, stats) = MockEngine::new(16384)
        .with_cache_ram(1 << 26)
        .with_async_snapshots(COPY);
    let slots = SlotConfig {
        parallel: 1,
        ..SlotConfig::default()
    };
    let mut config = config(None);
    config.api_keys = ApiKeys::default();
    let addr = serve::Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn");
    let prefix = "a".repeat(8300);
    let ask = |tail: &str| {
        let r = post(
            addr,
            "/completion",
            &json!({"prompt": format!("{prefix}{tail}"), "n_predict": 4, "temperature": 0}),
        );
        assert_eq!(r.status, 200, "{}", r.body);
        r
    };
    let metrics = || get(addr, "/metrics").body;
    let skipped = || metric(&metrics(), "prompt_cache_snapshots_skipped_total");

    assert_eq!(skipped(), 0.0, "nothing is skipped before a request ends");
    ask("");
    for tail in ["b".repeat(40), "c".repeat(40), "d".repeat(40)] {
        let r = ask(&tail);
        let cached = r.json()["timings"]["cache_n"].as_f64().expect("cache_n");
        assert!(cached >= 8300.0, "the prefix is restored: {cached}");
    }
    // A request's end is sealed by the worker after its reply went out: the last one's skip is counted
    // a moment later.
    let mut seen = skipped();
    for _ in 0..50 {
        if seen >= 3.0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        seen = skipped();
    }
    assert_eq!(
        seen,
        3.0,
        "every end after the first was skipped:\n{}",
        metrics()
    );
    assert_eq!(
        stats.begun.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "one snapshot taken"
    );
    assert_eq!(
        stats
            .sync_snapshots
            .load(std::sync::atomic::Ordering::SeqCst),
        0,
        "and none on the request path"
    );
    let listing = get(addr, "/cache").json();
    let states = listing["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .count();
    assert_eq!(states, 1, "the one state the first end copied: {listing}");
}

/// The async-snapshot mock with a latch in `next`: once `armed`, the next `next` blocks until the latch
/// is released, so one request holds the slot while another queues behind it.
struct Gated {
    inner: MockEngine,
    armed: Arc<AtomicBool>,
    latch: Arc<Latch>,
}

impl Engine for Gated {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        if self.armed.swap(false, SeqCst) {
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
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn slots(&self) -> usize {
        self.inner.slots()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.select_slot(slot)
    }
    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        self.inner.snapshot_size()
    }
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        self.inner.snapshot()
    }
    fn snapshots_async(&self) -> bool {
        self.inner.snapshots_async()
    }
    fn snapshot_begin(&self) -> Result<Pending, StateError> {
        self.inner.snapshot_begin()
    }
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        self.inner.resume(state)
    }
    fn resume_prefix(&mut self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
        self.inner.resume_prefix(state, n)
    }
}

/// The worker tells the slot how many requests wait when a request ends: the state of the request that
/// ends with another queued is skipped although the slot's last gap was long (a queued request arrives
/// the moment the slot frees), and the request after it, which ends alone behind that long gap, is
/// copied. Without the worker's call the slot predicts the long gap for both.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_request_that_ends_with_another_queued_is_skipped_through_the_worker() {
    let latch = Arc::new(Latch::default());
    let armed = Arc::new(AtomicBool::new(false));
    let (mock, stats): (MockEngine, Arc<SaveStats>) = {
        let (m, s) = MockEngine::new(16384)
            .with_cache_ram(1 << 26)
            .with_async_snapshots(COPY);
        (m, s)
    };
    let engine = Gated {
        inner: mock,
        armed: Arc::clone(&armed),
        latch: Arc::clone(&latch),
    };
    let slots = SlotConfig {
        parallel: 1,
        ..SlotConfig::default()
    };
    let mut config = config(None);
    config.api_keys = ApiKeys::default();
    let addr = serve::Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn");
    let prefix = "a".repeat(8300);
    let ask = move |tail: String| {
        let r = post(
            addr,
            "/completion",
            &json!({"prompt": format!("{prefix}{tail}"), "n_predict": 4, "temperature": 0}),
        );
        assert_eq!(r.status, 200, "{}", r.body);
    };
    let skipped = || {
        metric(
            &get(addr, "/metrics").body,
            "prompt_cache_snapshots_skipped_total",
        )
    };

    // The first request: nothing is known of its slot's arrivals, so its state is copied.
    ask(String::new());
    // A gap past the copy's time, so the slot's own history predicts a copy that would land first.
    std::thread::sleep(COPY * 3 + Duration::from_millis(300));
    // The second request runs while a third queues behind it.
    armed.store(true, SeqCst);
    let second = {
        let ask = ask.clone();
        std::thread::spawn(move || ask("b".repeat(40)))
    };
    assert!(
        latch.wait_entered(BOUND),
        "the second request never reached the engine"
    );
    let third = std::thread::spawn(move || ask("c".repeat(40)));
    wait_deferred(addr, 1, BOUND);
    latch.release();
    second.join().expect("the second request");
    third.join().expect("the third request");
    // The ends are sealed by the worker after the replies went out.
    for _ in 0..50 {
        if stats.begun.load(SeqCst) >= 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        skipped(),
        1.0,
        "the second request's state is skipped, a request waiting behind it:\n{}",
        get(addr, "/metrics").body
    );
    assert_eq!(
        stats.begun.load(SeqCst),
        2,
        "the first request's copy and the third's, which ended alone behind a long gap"
    );
}
