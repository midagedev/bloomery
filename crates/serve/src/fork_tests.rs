//! The fork route and the `cache` field on numbers: what the HTTP threads decide before any engine
//! work. The routes over the mock engine are `tests/slots/fork.rs`'s.

use std::net::SocketAddr;

use serde_json::{Value, json};

use super::Client;
use super::fork::{self, UNSUPPORTED_ROUTES};
use super::testserve::{mock_config, spawn_with};
use crate::flag::ApiKeys;
use crate::http::Request;
use crate::mock::MockEngine;

/// A fork's client that has no connection, which nothing ends.
fn detached() -> std::sync::Arc<Client> {
    std::sync::Arc::new(Client::detached())
}

fn lan() -> std::io::Result<SocketAddr> {
    Ok(SocketAddr::from(([192, 168, 1, 5], 40000)))
}

fn near() -> std::io::Result<SocketAddr> {
    Ok(SocketAddr::from(([127, 0, 0, 1], 40000)))
}

fn req(body: &str) -> Request {
    Request {
        body: body.as_bytes().to_vec(),
        ..super::closing()
    }
}

/// With no API key the fork answers a loopback peer alone, as the clear does, and refuses any other
/// with the same 403 before it reads the body or makes an entry; with keys the peer does not
/// matter. Mutants: `cache_write_gates` not called by the route; called for a keyed server; the body
/// read first.
#[test]
fn a_fork_without_a_key_is_looped_back_only() {
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    let (_addr, state, _end) = spawn_with(Box::new(engine), mock_config(), None);
    let body = r#"{"name":"base","append":{"prompt":"hello there"}}"#;
    let e =
        fork::fork_from(&state, &req(body), lan(), detached()).expect_err("a LAN peer is refused");
    assert_eq!(e.api.code, 403, "{}", e.api.message);
    assert_eq!(e.api.kind, "permission_error");
    assert!(
        e.api.message.contains("only from this machine"),
        "{}",
        e.api.message
    );
    // Refused before the body is read: not even a body that is not JSON is looked at.
    let e =
        fork::fork_from(&state, &req("not json"), lan(), detached()).expect_err("refused first");
    assert_eq!(e.api.code, 403, "{}", e.api.message);
    let made = fork::fork_from(&state, &req(body), near(), detached())
        .unwrap_or_else(|e| panic!("{}", e.api.message));
    assert_eq!(made["name"], "base", "{made}");

    let mut keys = ApiKeys::default();
    keys.add("--api-key", "sk-test").expect("a key");
    let mut config = mock_config();
    config.api_keys = keys;
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    let (_addr, state, _end) = spawn_with(Box::new(engine), config, None);
    let made = fork::fork_from(&state, &req(body), lan(), detached())
        .unwrap_or_else(|e| panic!("a key is the gate, not the peer: {}", e.api.message));
    assert_eq!(made["name"], "base", "{made}");
}

/// The routes that generate and take no `cache` field refuse one by name, before they run; a body
/// without the word, or with `cache: null`, passes; the two routes that take it are not listed.
/// Mutant: a route dropped from the list.
#[test]
fn a_route_without_the_cache_field_refuses_it_by_name() {
    let with = |route: &str, body: Value| fork::route_refusal(route, &req(&body.to_string()));
    for route in [
        "/completion",
        "/completions",
        "/v1/completions",
        "/v1/responses",
        "/responses",
    ] {
        let e = with(route, json!({"prompt": "x", "cache": "base"}))
            .err()
            .unwrap_or_else(|| panic!("{route} took the field"));
        assert_eq!(
            (e.code, e.kind),
            (400, "cache_unsupported_route"),
            "{route}"
        );
        assert!(e.message.contains(route), "{}", e.message);
        assert_eq!(e.param.as_deref(), Some("cache"));
        with(route, json!({"prompt": "x"})).unwrap_or_else(|e| panic!("{route}: {}", e.message));
        with(route, json!({"prompt": "x", "cache": null}))
            .unwrap_or_else(|e| panic!("{route}: {}", e.message));
    }
    for route in ["/v1/chat/completions", "/v1/messages"] {
        assert!(!UNSUPPORTED_ROUTES.contains(&route), "{route}");
        with(route, json!({"cache": "base"}))
            .unwrap_or_else(|e| panic!("the routes that take it: {}", e.message));
    }
}
