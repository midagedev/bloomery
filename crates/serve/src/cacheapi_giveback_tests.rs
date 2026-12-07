//! `GET /cache` carries the engine's running give-back total ([`super::super::worker::CacheView`]),
//! as `POST /cache/clear` carries one clear's own.

use serde_json::{Value, json};

use super::super::testserve::{mock_config, roundtrip};
use super::super::{Server, SlotConfig};
use crate::{MockEngine, MockGiveback};

/// A mock whose reset of a sequence past four positions gives back 4,096 bytes.
const RESET: MockGiveback = MockGiveback::Reset {
    floor: 4,
    bytes: 4096,
};

fn get_cache(addr: std::net::SocketAddr) -> Value {
    let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).expect("json")
}

/// Over HTTP the listing says what the engine's resets have given back so far, whatever any one
/// clear reported: `null` for a server whose engine has no give-back and 0 for one with it off
/// (from the first listing, before any request), the running total after a request and a clear of
/// the slot, and unchanged after a second clear that gave nothing back. Mutants: the field left
/// out or always `null`; the figure read once at the start; the figure of the last clear, which
/// reads 0 after the second.
#[test]
fn over_http_the_listing_carries_the_running_give_back() {
    let ask = r#"{"prompt":"ab ab ab ab ab","n_predict":3}"#;
    for (give, before, after_first, after_second) in [
        (Some(RESET), json!(0), json!(4096), json!(4096)),
        (Some(MockGiveback::Off), json!(0), json!(0), json!(0)),
        (None, Value::Null, Value::Null, Value::Null),
    ] {
        let engine = MockEngine::new(64).with_cache_ram(1 << 20);
        let engine = match give {
            Some(g) => engine.with_giveback(g),
            None => engine,
        };
        let server = Server::bind_with(
            "127.0.0.1:0",
            Box::new(engine),
            mock_config(),
            SlotConfig::default(),
        )
        .expect("bind");
        let addr = server.local_addr().expect("addr");
        let (_state, _end) = server.start().expect("start");
        let case = format!("{give:?}");
        assert_eq!(
            get_cache(addr)["gave_back"],
            before,
            "{case}: before any request"
        );
        let (status, body) = roundtrip(addr, "POST", "/completion", &[], ask);
        assert_eq!(status, 200, "{case}: {body}");
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/cache/clear",
            &[],
            r#"{"kind":"slot","slot":0}"#,
        );
        assert_eq!(status, 200, "{case}: {text}");
        assert_eq!(
            get_cache(addr)["gave_back"],
            after_first,
            "{case}: after the first clear"
        );
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/cache/clear",
            &[],
            r#"{"kind":"slot","slot":0}"#,
        );
        assert_eq!(status, 200, "{case}: {text}");
        assert_eq!(
            get_cache(addr)["gave_back"],
            after_second,
            "{case}: after the second clear"
        );
    }
}
