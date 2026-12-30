//! What a client reads when the engine has no memory for its slot's next rows
//! ([`crate::Engine::refused_growth`]): the server's capacity 503 where nothing was sent yet, the error event
//! of a stream that is open; and a server that serves the next request.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use serde_json::{Value, json};

use super::testserve::{mock_config, roundtrip, roundtrip_head, spawn};
use super::{Client, StateError, fork, relock, state_error};
use crate::MockEngine;
use crate::http::Request;
use crate::worker::full_tests::Paged;

/// The four generation routes with a prompt whose answer, the mock's echo of it, never ends, for `n` tokens.
fn asks(n: usize, stream: bool) -> [(&'static str, Value); 4] {
    let text = "xyzxyzxyzxyz";
    let chat = json!([{"role": "user", "content": text}]);
    [
        (
            "/completion",
            json!({"prompt": text, "n_predict": n, "stream": stream}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": chat, "max_tokens": n, "stream": stream, "temperature": 0}),
        ),
        (
            "/v1/messages",
            json!({"messages": chat, "max_tokens": n, "stream": stream, "temperature": 0}),
        ),
        (
            "/v1/responses",
            json!({"input": text, "max_output_tokens": n, "stream": stream, "temperature": 0}),
        ),
    ]
}

/// Every route's answer to a slot with no memory: a 503 `unavailable_error` with `Retry-After` whose words name
/// the slot and what frees the memory; on a stream that is open an event with the same words, after the text
/// that was sent. `/health` stays 200 and the same request for fewer tokens is answered after each. Mutants: the
/// refusal answered as the engine's failure (a 500 `server_error`, `/health` 503); `run_choices` without its
/// arm (a 500); a stream whose event is left out.
#[test]
fn a_slot_with_no_memory_is_a_503_and_the_server_goes_on() {
    let (engine, _, _) = Paged::new(Box::new(MockEngine::new(4096)), 100);
    let (addr, state, _ended) = spawn(Box::new(engine), mock_config());
    let words = |body: &str| {
        for w in [
            "slot 0 is out of memory for its cache: no page for position 101",
            "this request ended and its memory was given back, the other requests go on",
            "a smaller --ctx-size or --parallel",
        ] {
            assert!(body.contains(w), "{w}: {body}");
        }
    };
    for stream in [false, true] {
        for ((route, big), (_, small)) in asks(400, stream).into_iter().zip(asks(4, stream)) {
            let post = |b: &Value| roundtrip_head(addr, "POST", route, &[], &b.to_string());
            let (status, head, body) = post(&big);
            words(&body);
            if stream {
                assert_eq!(status, 200, "{route}: the stream was open");
                let (before, last) = body.split_once("out of memory").expect("checked above");
                let named =
                    before.contains("unavailable_error") || last.contains("unavailable_error");
                assert!(named, "{route}: the event's kind: {body}");
                let events = before.matches("data: ").count();
                assert!(events > 40, "{route}: the text came first: {body}");
            } else {
                assert_eq!(status, 503, "{route}: {body}");
                assert!(head.contains("Retry-After: 1"), "{route}: {head}");
                let v: Value = serde_json::from_str(&body).expect("JSON");
                assert_eq!(v["error"]["type"], "unavailable_error", "{route}: {v}");
            }
            let (status, health) = roundtrip(addr, "GET", "/health", &[], "");
            assert_eq!(status, 200, "{route}: {health}");
            let (status, _, body) = post(&small);
            assert_eq!(status, 200, "{route}: {body}");
            assert!(!body.contains("out of memory"), "{route}: {body}");
        }
    }
    assert!(relock(&state.shared.fatal).is_none());
}

/// A fork whose prompt the engine has no memory for is refused by the fork's own code, which its wait for a
/// free slot does not take for a busy one and try again; the slot serves the next fork. Mutants: the refusal
/// under the busy answer's kind (the fork runs again for 30 s); the refusal fatal.
#[test]
fn a_fork_with_no_memory_is_refused_by_name() {
    let inner = MockEngine::new(4096).with_cache_ram(1 << 20);
    let (engine, pool, log) = Paged::new(Box::new(inner), 8);
    let (_addr, state, _ended) = spawn(Box::new(engine), mock_config());
    let make = || {
        let req = Request {
            body: json!({"name": "base", "append": {"prompt": "a prompt of more ids than eight"}})
                .to_string()
                .into_bytes(),
            ..super::closing()
        };
        let near = Ok(SocketAddr::from(([127, 0, 0, 1], 40000)));
        fork::fork_from(&state, &req, near, Arc::new(Client::detached()))
    };
    let e = make().expect_err("no memory");
    assert_eq!((e.api.code, e.api.kind), (503, "cache_unavailable"));
    assert!(!e.api.retry_after, "a parent in the slot is gone with it");
    assert!(
        e.api.message.contains("slot 0 is out of memory"),
        "{}",
        e.api.message
    );
    let refused = |d: &&crate::worker::full_tests::Did| {
        matches!(d, crate::worker::full_tests::Did::Refused(..))
    };
    assert_eq!(
        relock(&log).iter().filter(refused).count(),
        1,
        "it ran once"
    );
    pool.store(4096, SeqCst);
    let made = make().unwrap_or_else(|e| panic!("{}", e.api.message));
    assert_eq!(made["name"], "base", "{made}");
}

/// A slot file the card has no memory for now is the request's 503 with `Retry-After`, whatever status the
/// action gives a file it refuses, and leaves the server up. Mutant: the file's 400.
#[test]
fn a_state_with_no_memory_is_a_503() {
    let full = StateError::Full("slot 1 cannot grow: no page".to_owned());
    let (r, fatal) = state_error(full, "Unable to restore slot", 400, "invalid_request_error");
    let e = r.expect_err("a refusal");
    assert_eq!(
        (e.code, e.kind, e.retry_after),
        (503, "unavailable_error", true)
    );
    assert_eq!(
        e.message,
        "Unable to restore slot: slot 1 cannot grow: no page"
    );
    assert!(fatal.is_none());
}
