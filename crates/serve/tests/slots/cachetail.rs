//! Gate: the tail rule over HTTP (`BLOOMERY_CACHE_TAIL`, `genloop::cachetail`): a prompt of
//! 8,300 ids, then three requests that continue its first 8,300 ids with a short tail of their own, on one
//! slot of the mock whose snapshots run off the request path. The first request's state is copied
//! (nothing is predicted yet); the later ones leave states the cache restores all but ~50 rows of, and
//! the next request follows within the copy's time, so none is copied: `/metrics`' one counter says
//! so, `GET /cache` lists the one state, and the engine took one snapshot.

use std::time::Duration;

use serde_json::json;
use serve::flag::ApiKeys;
use serve::{MockEngine, SlotConfig};

use super::config;
use crate::common::{get, post};
use crate::metric;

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
