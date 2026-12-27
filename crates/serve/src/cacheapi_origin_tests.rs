//! The routes that change state and the ones that show it against a web page: with no API key a request that
//! carries a foreign `Origin` is refused, a request that carries none is not read, a server on a loopback
//! address shows its state under this machine's names only, and the key decides on a server that has one
//! ([`super::super::cross_origin_gate`], [`super::super::cross_origin_read_gate`]).

use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};

use serde_json::Value;

use super::super::listener::Accepted;
use super::super::testserve::{mock_config, roundtrip, roundtrip_head};
use super::super::{
    Answers, CACHE_WRITES, closing, cross_origin_gate, cross_origin_read_gate,
    foreign_host_write_gate, keep_alive,
};
use super::tests::fill_four;
use crate::MockEngine;
use crate::flag::ApiKeys;
use crate::http::{self, Request};

const EVIL: &str = "http://evil.example";
/// Every route whose `GET` shows what the server holds or how it was started.
const SHOWS: [&str; 6] = [
    "/props",
    "/slots",
    "/slots/0",
    "/metrics",
    "/cache",
    "/cache/files",
];

/// `text` as the address a listener is bound to.
fn at(text: &str) -> SocketAddr {
    text.parse().expect("a socket address")
}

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
/// no `Origin` as it always did, and a route that shows state is refused by the read's own gate, not this
/// one. Mutants: the gate not called in `clear`, in `slot_action` or in `residency_reset` (each row below
/// names its route); the read gate not called in `keep_alive`.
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
    // PIN(2026-12-27): 403 `cross_origin_read` where both were 200. `/slots` carries each slot's rendered
    // prompt and `/cache` its names, and every answer allows any origin to read it, so a 200 here hands
    // them to the page. The 200s are what the server without `cross_origin_read_gate` answers.
    for path in ["/cache", "/slots"] {
        let (status, text) = roundtrip(addr, "GET", path, &[("Origin", EVIL)], "");
        assert_eq!(status, 403, "{path}: {text}");
        assert_eq!(kind(&text), "cross_origin_read", "{path}: {text}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The read gate's own rule: a `GET` or a preflight of a route that shows state is a 403
/// `cross_origin_read` for a foreign `Origin`, whose message names the page, the route and what to do;
/// no `Origin`, a local one, the server's own name on a server the network reaches, a keyed server and
/// every other route pass, and so does a method that is not a read. Mutants: the gate returning `Ok`;
/// the keyed case ignored; the preflight left out; every `GET` gated.
#[test]
fn a_foreign_page_cannot_read_what_the_server_holds() {
    let ask = |keyed, method: &str, path: &str, host: Option<&str>, origins: &[&str]| {
        let mut req = with_origins(host, origins);
        method.clone_into(&mut req.method);
        path.clone_into(&mut req.path);
        cross_origin_read_gate(keyed, at("0.0.0.0:8080"), &req)
    };
    for path in SHOWS {
        for origins in [&[EVIL][..], &["null"], &["http://localhost", EVIL]] {
            let e = ask(false, "GET", path, Some("127.0.0.1:8080"), origins).expect_err(path);
            assert_eq!(
                (e.code, e.kind, e.retry_after),
                (403, "cross_origin_read", false)
            );
            let page = origins.last().expect("an origin");
            assert!(
                e.message.contains(page)
                    && e.message.contains(&format!("cannot read {path} "))
                    && e.message.contains("--api-key"),
                "{}",
                e.message
            );
        }
        assert!(ask(false, "GET", path, None, &[]).is_ok(), "{path}");
        for local in [
            "http://localhost:5173",
            "http://[::1]:9",
            "tauri://localhost",
        ] {
            assert!(
                ask(false, "GET", path, None, &[local]).is_ok(),
                "{path} from {local}"
            );
        }
        let own = Some("lan.test:8080");
        assert!(ask(false, "GET", path, own, &["http://lan.test:8080"]).is_ok());
        assert!(
            ask(true, "GET", path, None, &[EVIL]).is_ok(),
            "{path}: a key is the gate"
        );
        assert!(
            ask(false, "POST", path, None, &[EVIL]).is_ok(),
            "{path}: a POST is the other gate's"
        );
    }
    for path in ["/props", "/slots", "/metrics", "/cache", "/cache/files"] {
        assert!(
            ask(false, "OPTIONS", path, None, &[EVIL]).is_err(),
            "{path}: its preflight"
        );
    }
    assert!(
        ask(false, "OPTIONS", "/slots/0", None, &[EVIL]).is_ok(),
        "a slot's preflight is the write gate's"
    );
    for path in [
        "/health",
        "/v1/health",
        "/v1/models",
        "/models",
        "/api/tags",
        "/v1/models/m",
        "/v1/responses/resp_1",
    ] {
        assert!(ask(false, "GET", path, None, &[EVIL]).is_ok(), "{path}");
    }
}

/// A server bound to a loopback address and given no key shows its state under this machine's own names
/// alone: a `Host` that is no IP address and no name of a machine to itself, whichever of several it is, is a 403
/// `foreign_host` whose message names it, the route and the ways on, for a `GET` and its preflight. A
/// request with no `Host`, a name of this machine at any port, a server bound wider, a keyed one, a
/// route that shows no state and a method that is not a read pass. Mutants: `foreign_host` returning
/// `None`; it reading the first `Host` alone; its bound address left out (a server on the network
/// refuses its own name); the rule asked before the key's.
#[test]
fn a_loopback_server_shows_its_state_under_this_machines_names() {
    let ask = |keyed, bound: &str, method: &str, path: &str, hosts: &[&str]| {
        let mut req = with_origins(None, &[]);
        for host in hosts {
            req.headers.push(("host".to_owned(), (*host).to_owned()));
        }
        method.clone_into(&mut req.method);
        path.clone_into(&mut req.path);
        cross_origin_read_gate(keyed, at(bound), &req)
    };
    const HERE: &str = "127.0.0.1:8080";
    let others: [&[&str]; 9] = [
        &["lan.test:8080"],
        &["lan.test"],
        &["docker.internal.lan.test:8080"],
        &["xdocker.internal:8080"],
        &["localhost.lan.test:8080"],
        &["127.0.0.1.lan.test:8080"],
        &["[::2].lan.test:8080"],
        &[""],
        &["localhost:8080", "lan.test:8080"],
    ];
    let own: [&[&str]; 13] = [
        &[],
        &["127.0.0.1:8080"],
        &["127.0.0.1"],
        &["127.5.6.7:9"],
        &["localhost:8080"],
        &["LOCALHOST.:9"],
        &["app.localhost"],
        &["[::1]:8080"],
        &["[::ffff:127.0.0.1]:8080"],
        &["192.168.1.9:8080"],
        &["0.0.0.0:8080"],
        &["[::2]:8080"],
        &["host.docker.internal:8080"],
    ];
    for path in SHOWS {
        for bound in [HERE, "[::1]:8080", "127.0.0.2:80", "[::ffff:127.0.0.1]:80"] {
            for hosts in others {
                let e = ask(false, bound, "GET", path, hosts).expect_err(path);
                assert_eq!(
                    (e.code, e.kind, e.retry_after),
                    (403, "foreign_host", false)
                );
                let named = format!("{:?}", hosts.last().expect("a host"));
                for word in [
                    named.as_str(),
                    &format!("cannot read {path} "),
                    "--api-key",
                    "--host",
                ] {
                    assert!(e.message.contains(word), "{word}: {}", e.message);
                }
            }
            for hosts in own {
                assert!(
                    ask(false, bound, "GET", path, hosts).is_ok(),
                    "{path} at {bound} for {hosts:?}"
                );
            }
        }
        for hosts in others {
            for wide in ["0.0.0.0:8080", "[::]:8080", "192.168.1.9:8080"] {
                assert!(
                    ask(false, wide, "GET", path, hosts).is_ok(),
                    "{path} at {wide} for {hosts:?}"
                );
            }
            assert!(ask(true, HERE, "GET", path, hosts).is_ok(), "{path}: keyed");
            assert!(ask(false, HERE, "POST", path, hosts).is_ok(), "{path}");
        }
    }
    assert!(ask(false, HERE, "OPTIONS", "/slots", others[0]).is_err());
    for path in ["/health", "/v1/models", "/v1/responses/resp_1", "/"] {
        assert!(
            ask(false, HERE, "GET", path, others[0]).is_ok(),
            "{path} shows no state"
        );
    }
}

/// The answer to `GET path` sent to `addr` with these `Host` lines and no `Origin`: its status, head
/// and body.
fn get_for(addr: SocketAddr, path: &str, hosts: &[&str]) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    let lines: String = hosts.iter().map(|h| format!("Host: {h}\r\n")).collect();
    write!(s, "GET {path} HTTP/1.0\r\n{lines}\r\n").expect("write");
    s.shutdown(Shutdown::Write).expect("the request's end");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
    let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok());
    (
        status.expect("a status line"),
        head.to_owned(),
        body.to_owned(),
    )
}

/// Over HTTP the server asks the address its listener is bound to: on a loopback one each route that
/// shows state is the `foreign_host` 403 for another name, with no header that lets a page read it, and
/// answers this machine's names and a request with no `Host`; the model list and the health check answer
/// every name. A listener bound wider answers its own names over the same loopback connection. Mutants:
/// `foreign_host` returning `None`; the connection's own address read in place of the listener's.
#[test]
fn over_http_the_listeners_address_says_which_names_read_the_state() {
    let dir = std::env::temp_dir().join(format!("bloomery-host-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("slot dir");
    let addr = server(ApiKeys::default(), Some(&dir));
    let port = addr.port();
    let other = format!("lan.test:{port}");
    for path in SHOWS {
        let (status, head, body) = get_for(addr, path, &[&other]);
        assert_eq!(status, 403, "{path}: {body}");
        assert_eq!(kind(&body), "foreign_host", "{path}: {body}");
        assert!(
            !head.to_ascii_lowercase().contains("access-control-"),
            "{path}: a page may read the refusal: {head}"
        );
        for host in [addr.to_string(), format!("localhost:{port}")] {
            let (status, _, body) = get_for(addr, path, &[&host]);
            assert_ne!(status, 403, "{path} for {host}: {body}");
        }
        let (status, _, body) = get_for(addr, path, &[]);
        assert_ne!(status, 403, "{path} with no Host: {body}");
    }
    for path in ["/health", "/v1/models"] {
        let (status, _, body) = get_for(addr, path, &[&other]);
        assert_eq!(status, 200, "{path}: {body}");
    }
    std::fs::remove_dir_all(&dir).ok();

    for (bound, want) in [("127.0.0.1:8080", 403), ("192.168.1.9:8080", 200)] {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let near = listener.local_addr().expect("addr");
        let asked = std::thread::spawn(move || get_for(near, "/slots", &["lan.test:8080"]));
        let (stream, _) = listener.accept().expect("accept");
        let conn = Accepted {
            stream,
            bound: at(bound),
        };
        keep_alive(conn, &Answers::default(), &ApiKeys::default(), |req, w| {
            http::respond(w, req, 200, "application/json", &[], b"[]")?;
            Ok(true)
        });
        let (status, _, body) = asked.join().expect("the client");
        assert_eq!(status, want, "a listener bound to {bound}: {body}");
    }
}

/// The answer to a `POST path` of a page served under `host`, a name that resolves to this machine: the
/// browser sends the name as both `Host` and `Origin`.
fn post_from(addr: SocketAddr, path: &str, host: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    write!(
        s,
        "POST {path} HTTP/1.0\r\nHost: {host}\r\nOrigin: http://{host}\r\nContent-Length: 2\r\n\r\n{{}}"
    )
    .expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
    let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok());
    (status.expect("a status line"), body.to_owned())
}

/// A page whose own name resolves to this machine changes nothing on a loopback server with no key: each
/// route that changes state is the `foreign_host` 403 and the server goes on, while the same request under
/// this machine's name is not refused. A keyed server, one bound wider, a route that changes nothing and a
/// request with no `Host` pass the gate. Mutants: the gate not called in `keep_alive` (`/shutdown` is a
/// 200); its bound address or its keys left out.
#[test]
fn a_page_whose_name_resolves_here_changes_no_state() {
    let ask = |keyed, bound: &str, path: &str, host: Option<&str>| {
        let mut req = with_origins(host, &["http://lan.test:8080"]);
        "POST".clone_into(&mut req.method);
        path.clone_into(&mut req.path);
        foreign_host_write_gate(keyed, at(bound), &req)
    };
    const HERE: &str = "127.0.0.1:8080";
    const PAGE: Option<&str> = Some("lan.test:8080");
    let others = [
        "/cache/release",
        "/slots/0",
        "/residency/reset",
        "/shutdown",
    ];
    let paths: Vec<&str> = CACHE_WRITES.into_iter().chain(others).collect();
    for path in &paths {
        let e = ask(false, HERE, path, PAGE).expect_err(path);
        assert_eq!((e.code, e.kind), (403, "foreign_host"), "{path}");
        assert!(
            e.message.contains("lan.test:8080") && e.message.contains(path),
            "{}",
            e.message
        );
        assert!(ask(true, HERE, path, PAGE).is_ok(), "{path}: keyed");
        assert!(ask(false, "0.0.0.0:8080", path, PAGE).is_ok(), "{path}");
        assert!(ask(false, HERE, path, Some("localhost:9")).is_ok());
        assert!(ask(false, HERE, path, None).is_ok(), "{path}: no Host");
    }
    assert!(ask(false, HERE, "/v1/chat/completions", PAGE).is_ok());

    let addr = server(ApiKeys::default(), None);
    let port = addr.port();
    for path in &paths {
        let (status, body) = post_from(addr, path, &format!("lan.test:{port}"));
        assert_eq!(status, 403, "{path}: {body}");
        assert_eq!(kind(&body), "foreign_host", "{path}: {body}");
    }
    let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
    assert_eq!(status, 200, "the server still answers: {text}");
    for path in paths.iter().filter(|path| **path != "/shutdown") {
        let (status, body) = post_from(addr, path, &format!("localhost:{port}"));
        assert_ne!(status, 403, "{path} under this machine's name: {body}");
    }
}

/// Over HTTP a foreign page's read of each route is the 403, and no header of the refusal lets the page
/// read even that; a local page, a client with no `Origin` and a page with the server's key are answered
/// as they always were, any origin allowed. No answer of these routes is kept by a browser: a page's
/// `no-cors` request sends no `Origin`, passes, and would leave a readable copy. The health check and the
/// model list stay open to every page. Mutants: the gate not called in `keep_alive`; the 403 written by
/// `http::respond` (`Access-Control-Allow-Origin` on it); `/metrics` or `/slots/<id>` out of
/// `flag::shows_state`; the `no-store` line dropped from `http::respond_cors`.
#[test]
fn over_http_a_foreign_page_reads_no_state() {
    let dir = std::env::temp_dir().join(format!("bloomery-origin-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("slot dir");
    let allowed = |head: &str| head.contains("Access-Control-Allow-Origin: *");
    let kept = |head: &str| !head.contains("Cache-Control: no-store");
    let addr = server(ApiKeys::default(), Some(&dir));
    for path in SHOWS {
        let (status, head, body) = roundtrip_head(addr, "GET", path, &[("Origin", EVIL)], "");
        assert_eq!(status, 403, "{path}: {body}");
        assert_eq!(kind(&body), "cross_origin_read", "{path}: {body}");
        assert!(
            !head.to_ascii_lowercase().contains("access-control-"),
            "{path}: a foreign page was allowed: {head}"
        );
        let own = format!("http://{addr}");
        let open: [&[(&str, &str)]; 3] = [
            &[],
            &[("Origin", "http://localhost:5173")],
            &[("Origin", own.as_str())],
        ];
        for headers in open {
            let (status, head, body) = roundtrip_head(addr, "GET", path, headers, "");
            assert_ne!(status, 403, "{path} {headers:?}: {body}");
            if path != "/slots/0" {
                assert_eq!(status, 200, "{path} {headers:?}: {body}");
            }
            assert!(allowed(&head), "{path} {headers:?}: {head}");
            assert!(!kept(&head), "{path} {headers:?}: {head}");
        }
    }
    for path in ["/health", "/v1/models"] {
        let (status, head, body) = roundtrip_head(addr, "GET", path, &[("Origin", EVIL)], "");
        assert_eq!(status, 200, "{path}: {body}");
        assert!(allowed(&head) && kept(&head), "{path}: {head}");
    }

    let mut keys = ApiKeys::default();
    keys.add("--api-key", "sk-test").expect("a key");
    let addr = server(keys, Some(&dir));
    for path in SHOWS {
        let (status, _) = roundtrip(addr, "GET", path, &[("Origin", EVIL)], "");
        assert_eq!(status, 401, "{path}: the key check refuses first");
        let keyed = [("Origin", EVIL), ("Authorization", "Bearer sk-test")];
        let (status, head, body) = roundtrip_head(addr, "GET", path, &keyed, "");
        assert_ne!(status, 403, "{path}: a key is the gate: {body}");
        assert!(allowed(&head), "{path}: {head}");
    }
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

/// The preflight of a route that changes or shows state omits `Access-Control-Allow-Origin` (and the
/// methods it would allow) for a foreign origin when the server has no key, so the browser sends nothing;
/// a local origin, every other route and a keyed server get the 204 as before. Mutants: the preflight
/// always the 204; `Access-Control-Allow-Origin` on the 403; the gate on every route's preflight; the
/// read gate reading a `GET` alone.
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
    // PIN(2026-12-27): the routes that show state are refused here where `/cache` and `/slots` were the
    // open 204s below: a preflight that allowed what the `GET` refuses would contradict it. The 204 is
    // what the server without `cross_origin_read_gate` answers.
    for (path, refusal) in [
        ("/cache/clear", "cross_origin_write"),
        ("/slots/0", "cross_origin_write"),
        ("/residency/reset", "cross_origin_write"),
        ("/props", "cross_origin_read"),
        ("/slots", "cross_origin_read"),
        ("/metrics", "cross_origin_read"),
        ("/cache", "cross_origin_read"),
        ("/cache/files", "cross_origin_read"),
    ] {
        let (status, head, body) = preflight(addr, path, EVIL);
        assert_eq!(status, 403, "{path}: {head}");
        assert!(
            !head.to_ascii_lowercase().contains("access-control-"),
            "{path}: a foreign page was allowed: {head}"
        );
        assert_eq!(kind(&body), refusal, "{path}: {body}");
        let (status, head, _) = preflight(addr, path, "http://localhost:5173");
        assert_eq!(status, 204, "{path}: {head}");
        assert!(head.contains("Access-Control-Allow-Origin: *"), "{head}");
        assert!(head.contains("Access-Control-Allow-Methods"), "{head}");
    }
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/models"] {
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
    for path in ["/cache/clear", "/slots"] {
        let (status, head, _) = preflight(addr, path, EVIL);
        assert_eq!(
            status, 204,
            "{path}: a keyed server answers the preflight as before: {head}"
        );
        assert!(head.contains("Access-Control-Allow-Origin: *"), "{head}");
    }
}
