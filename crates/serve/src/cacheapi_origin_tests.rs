//! The routes that change state against a web page: with no API key a request that carries a foreign
//! `Origin` is refused, a request that carries none is not read, and the key decides on a server that has
//! one ([`super::super::cross_origin_gate`]).

use std::net::SocketAddr;

use serde_json::Value;

use super::super::testserve::{mock_config, roundtrip, roundtrip_head};
use super::super::{closing, cross_origin_gate};
use super::tests::fill_four;
use crate::MockEngine;
use crate::flag::ApiKeys;
use crate::http::Request;

const EVIL: &str = "http://evil.example";

fn with_origins(host: Option<&str>, origins: &[&str]) -> Request {
    let mut req = closing();
    if let Some(h) = host {
        req.headers.push(("Host".to_owned(), h.to_owned()));
    }
    for o in origins {
        req.headers.push(("origin".to_owned(), (*o).to_owned()));
    }
    req
}

/// The gate's own rule, by name: no `Origin` is not read, a local one (loopback, a webview scheme, the
/// request's own `Host`) passes, any other is a 403 `cross_origin_write` that names the origin and what
/// to do, a second `Origin` header cannot hide the first, and a keyed server does not read the header.
/// Mutants: the gate returning `Ok` for a foreign origin; it reading the header on a keyed server; the
/// first `Origin` only; `Host` ignored.
#[test]
fn a_foreign_origin_is_refused_and_no_origin_is_not_read() {
    let ok = |keyed, host, origins: &[&str]| cross_origin_gate(keyed, &with_origins(host, origins));
    assert!(
        ok(false, None, &[]).is_ok(),
        "a client that sends no Origin"
    );
    assert!(ok(false, None, &["http://localhost:3000"]).is_ok());
    assert!(ok(false, None, &["tauri://localhost"]).is_ok());
    assert!(ok(false, Some("lan.test:8080"), &["http://lan.test:8080"]).is_ok());
    let e = ok(false, Some("lan.test:8080"), &[EVIL]).expect_err("a foreign page");
    assert_eq!(
        (e.code, e.kind, e.retry_after),
        (403, "cross_origin_write", false)
    );
    assert!(
        e.message.contains(EVIL) && e.message.contains("--api-key") && e.message.contains("Origin"),
        "{}",
        e.message
    );
    let e = ok(false, None, &["null"]).expect_err("a sandboxed page");
    assert_eq!(e.code, 403);
    let e = ok(false, None, &["http://localhost", EVIL]).expect_err("a second header");
    assert_eq!(e.code, 403, "the second Origin header was not read");
    assert!(
        ok(true, None, &[EVIL]).is_ok(),
        "with a key the header is not read"
    );
}

fn server(keys: ApiKeys, slot_dir: Option<&std::path::Path>) -> SocketAddr {
    let mut config = mock_config();
    config.api_keys = keys;
    config.slot_save_path = slot_dir.map(std::path::Path::to_path_buf);
    let engine = MockEngine::new(64).with_slots(2).with_cache_ram(1 << 20);
    let slots = crate::SlotConfig {
        parallel: 2,
        ..crate::SlotConfig::default()
    };
    let mut server =
        crate::Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots).expect("bind");
    fill_four(&mut server.slot);
    let addr = server.local_addr().expect("addr");
    server.start().expect("start");
    addr
}

fn kind(body: &str) -> String {
    serde_json::from_str::<Value>(body).map_or_else(
        |_| body.to_owned(),
        |v| v["error"]["type"].as_str().unwrap_or("").to_owned(),
    )
}

/// Each route that changes state — the cache's clear, a slot's action, the residency reset — answers a
/// foreign `Origin` with the 403 before it reads its body or touches anything, answers a local one and
/// no `Origin` as it always did, and a route that only reads is not gated. Mutants: the gate not called
/// in `clear`, in `slot_action` or in `residency_reset` (each row below names its route); the gate on a
/// read route.
#[test]
fn over_http_each_route_that_changes_state_refuses_a_foreign_origin() {
    let dir = std::env::temp_dir().join(format!("bloomery-origin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("slot dir");
    let addr = server(ApiKeys::default(), Some(&dir));
    let routes = [
        ("POST", "/cache/clear", r#"{"all":true}"#),
        ("POST", "/slots/0?action=erase", ""),
        ("POST", "/residency/reset", ""),
    ];
    for (method, path, body) in routes {
        let (status, text) = roundtrip(addr, method, path, &[("Origin", EVIL)], body);
        assert_eq!(status, 403, "{path}: {text}");
        assert_eq!(kind(&text), "cross_origin_write", "{path}: {text}");
        for local in [
            "http://localhost:5173",
            "http://127.0.0.1:9",
            "tauri://localhost",
            &format!("http://{addr}"),
        ] {
            let (status, text) = roundtrip(addr, method, path, &[("Origin", local)], body);
            assert_ne!(status, 403, "{path} from {local}: {text}");
        }
        let (status, text) = roundtrip(addr, method, path, &[], body);
        assert_ne!(status, 403, "{path} with no Origin: {text}");
    }
    let (status, text) = roundtrip(addr, "GET", "/cache", &[("Origin", EVIL)], "");
    assert_eq!(status, 200, "a read is not gated: {text}");
    let (status, text) = roundtrip(addr, "GET", "/slots", &[("Origin", EVIL)], "");
    assert_eq!(status, 200, "a read is not gated: {text}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `POST /shutdown` is a route that changes state too: a foreign page cannot stop a keyless server
/// (the 403, and the server still answers), and its preflight is not allowed. Mutants: the gate not
/// called in `post_shutdown`; `/shutdown` out of the preflight's list.
#[test]
fn a_foreign_page_cannot_stop_the_server() {
    let addr = server(ApiKeys::default(), None);
    let (status, text) = roundtrip(addr, "POST", "/shutdown", &[("Origin", EVIL)], "");
    assert_eq!(status, 403, "{text}");
    assert_eq!(kind(&text), "cross_origin_write", "{text}");
    let (status, head, _) = roundtrip_head(
        addr,
        "OPTIONS",
        "/shutdown",
        &[("Origin", EVIL), ("Access-Control-Request-Method", "POST")],
        "",
    );
    assert_eq!(status, 403, "{head}");
    assert!(
        !head.to_ascii_lowercase().contains("access-control-"),
        "a foreign page was allowed: {head}"
    );
    let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
    assert_eq!(status, 200, "the server still answers: {text}");
}

fn entries(addr: SocketAddr) -> usize {
    let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).expect("json");
    v["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .count()
}

/// A refused clear drops nothing, and the clear that follows from a client with no `Origin` finds it all.
/// With a key the key decides: the same foreign `Origin` with a valid key clears, and with no key is a
/// 401 from the key check, not the origin's 403. Mutant: the clear running before the gate.
#[test]
fn a_refused_clear_leaves_the_cache_and_a_key_replaces_the_gate() {
    let addr = server(ApiKeys::default(), None);
    let held = entries(addr);
    assert_eq!(held, 4, "the seed put {held} prompt states in the cache");
    let (status, text) = roundtrip(
        addr,
        "POST",
        "/cache/clear",
        &[("Origin", EVIL)],
        r#"{"all":true,"pinned":true}"#,
    );
    assert_eq!(status, 403, "{text}");
    assert_eq!(entries(addr), held, "a refused clear dropped something");
    let (status, text) = roundtrip(
        addr,
        "POST",
        "/cache/clear",
        &[],
        r#"{"all":true,"pinned":true}"#,
    );
    assert_eq!(status, 200, "{text}");
    assert_eq!(entries(addr), 0, "{text}");

    let mut keys = ApiKeys::default();
    keys.add("--api-key", "sk-test").expect("a key");
    let addr = server(keys, None);
    let (status, _) = roundtrip(
        addr,
        "POST",
        "/cache/clear",
        &[("Origin", EVIL)],
        r#"{"all":true}"#,
    );
    assert_eq!(status, 401, "no key: the key check refuses first");
    let (status, text) = roundtrip(
        addr,
        "POST",
        "/cache/clear",
        &[("Origin", EVIL), ("Authorization", "Bearer sk-test")],
        r#"{"all":true,"pinned":true}"#,
    );
    assert_eq!(status, 200, "a key is the gate, not the origin: {text}");
    assert_eq!(entries_keyed(addr), 0, "{text}");
}

fn entries_keyed(addr: SocketAddr) -> usize {
    let (status, text) = roundtrip(
        addr,
        "GET",
        "/cache",
        &[("Authorization", "Bearer sk-test")],
        "",
    );
    assert_eq!(status, 200, "{text}");
    let v: Value = serde_json::from_str(&text).expect("json");
    v["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .filter(|e| e["kind"] == "prompt")
        .count()
}

/// The preflight of a route that changes state omits `Access-Control-Allow-Origin` (and the methods it
/// would allow) for a foreign origin when the server has no key, so the browser sends nothing; a local
/// origin, every other route and a keyed server get the 204 as before. Mutants: the preflight always
/// the 204; `Access-Control-Allow-Origin` on the 403; the gate on every route's preflight.
#[test]
fn the_preflight_of_a_route_that_changes_state_does_not_allow_a_foreign_origin() {
    let preflight = |addr: SocketAddr, path: &str, origin: &str| {
        roundtrip_head(
            addr,
            "OPTIONS",
            path,
            &[
                ("Origin", origin),
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Headers", "content-type"),
            ],
            "",
        )
    };
    let addr = server(ApiKeys::default(), None);
    for path in ["/cache/clear", "/slots/0", "/residency/reset"] {
        let (status, head, body) = preflight(addr, path, EVIL);
        assert_eq!(status, 403, "{path}: {head}");
        assert!(
            !head.to_ascii_lowercase().contains("access-control-"),
            "{path}: a foreign page was allowed: {head}"
        );
        assert_eq!(kind(&body), "cross_origin_write", "{path}: {body}");
        let (status, head, _) = preflight(addr, path, "http://localhost:5173");
        assert_eq!(status, 204, "{path}: {head}");
        assert!(head.contains("Access-Control-Allow-Origin: *"), "{head}");
        assert!(head.contains("Access-Control-Allow-Methods"), "{head}");
    }
    for path in ["/v1/chat/completions", "/cache", "/slots", "/v1/models"] {
        let (status, head, _) = preflight(addr, path, EVIL);
        assert_eq!(status, 204, "{path}: {head}");
        assert!(
            head.contains("Access-Control-Allow-Origin: *"),
            "{path}: {head}"
        );
    }
    let mut keys = ApiKeys::default();
    keys.add("--api-key", "sk-test").expect("a key");
    let addr = server(keys, None);
    let (status, head, _) = preflight(addr, "/cache/clear", EVIL);
    assert_eq!(
        status, 204,
        "a keyed server answers the preflight as before: {head}"
    );
    assert!(head.contains("Access-Control-Allow-Origin: *"), "{head}");
}
