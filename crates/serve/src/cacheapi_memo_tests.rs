//! The tokenizer's memo of text is one of the things a server keeps of past requests, so the cache
//! controls reach it: `GET /cache` lists it, `{"all":true}` drops it, `--cache-ram 0` starts it off.

use std::net::SocketAddr;
use std::sync::Arc;

use serde_json::{Value, json};

use super::super::testserve::{mock_config, roundtrip};
use super::super::{Server, SlotConfig};
use crate::MockEngine;
use crate::vocab::Vocab;

/// A byte-level vocabulary: any text encodes, and a text of 64 bytes or more is one memo entry.
fn vocab() -> Arc<Vocab> {
    use gguf::Value as V;
    let mut texts: Vec<V> = tokenizer::byte_to_cpt_table()
        .into_iter()
        .map(|cp| V::String(char::from_u32(cp).unwrap().to_string()))
        .collect();
    let mut types = vec![V::I32(1); texts.len()];
    for special in ["<s>", "</s>"] {
        texts.push(V::String(special.into()));
        types.push(V::I32(3));
    }
    let tok = tokenizer::Tokenizer::from_keys(&[
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), V::Array(texts)),
        ("tokenizer.ggml.token_type".into(), V::Array(types)),
        ("tokenizer.ggml.merges".into(), V::Array(vec![])),
        ("tokenizer.ggml.bos_token_id".into(), V::U32(256)),
        ("tokenizer.ggml.eos_token_id".into(), V::U32(257)),
    ])
    .expect("a vocabulary");
    Arc::new(Vocab::new(tok).expect("a vocabulary the server takes"))
}

/// The address of a server over `engine`, and what keeps it up until the test drops it.
fn start(engine: MockEngine) -> (SocketAddr, Box<dyn std::any::Any>) {
    let server = Server::bind_with(
        "127.0.0.1:0",
        Box::new(engine),
        mock_config(),
        SlotConfig::default(),
    )
    .expect("bind");
    let addr = server.local_addr().expect("addr");
    let up = server.start().expect("start");
    (addr, Box::new(up))
}

fn json_of(status: u16, text: String) -> Value {
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).expect("json")
}

fn listing(addr: SocketAddr) -> Value {
    let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
    json_of(status, text)["fragment_memo"].clone()
}

fn clear(addr: SocketAddr, body: &str) -> Value {
    let (status, text) = roundtrip(addr, "POST", "/cache/clear", &[], body);
    json_of(status, text)
}

/// A request's text, as the server's own `/tokenize` encodes it.
fn tokenize(addr: SocketAddr, text: &str) {
    let (status, body) = roundtrip(
        addr,
        "POST",
        "/tokenize",
        &[],
        &json!({ "content": text }).to_string(),
    );
    assert_eq!(status, 200, "{body}");
}

/// A text sent twice is one miss and one hit, and `GET /cache` lists what the memo holds against
/// its limit. `{"kind":"prompt"}` and a slot's clear leave it, and say 0 freed; `{"all":true}` drops
/// it, says the bytes it held, and the next request for the text is a miss again; the counts of what
/// it served stay. Mutants: the listing without the memo; an `all` that leaves it or reports 0; a
/// `kind` clear that drops it.
#[test]
fn over_http_the_listing_shows_the_memo_and_an_all_clear_drops_it() {
    let (addr, _up) = start(
        MockEngine::new(64)
            .with_cache_ram(1 << 20)
            .with_tokenizer(vocab()),
    );
    let text = "the same long stretch of a conversation, sent again with its history. ".repeat(8);
    let before = listing(addr);
    assert_eq!(
        (
            &before["entries"],
            &before["used_bytes"],
            &before["limit_bytes"]
        ),
        (&json!(0), &json!(0), &json!(64 << 20)),
        "{before}"
    );
    tokenize(addr, &text);
    tokenize(addr, &text);
    let held = listing(addr);
    assert_eq!(
        (&held["entries"], &held["hits"], &held["misses"]),
        (&json!(1), &json!(1), &json!(1)),
        "{held}"
    );
    let bytes = held["used_bytes"].as_u64().expect("bytes");
    assert!(bytes > text.len() as u64, "{held}");
    assert_eq!(held["hit_bytes"], json!(text.len()), "{held}");

    for body in [r#"{"kind":"prompt"}"#, r#"{"kind":"slot","slot":0}"#] {
        let v = clear(addr, body);
        assert_eq!(v["freed"]["fragment_memo_bytes"], json!(0), "{body}: {v}");
        assert_eq!(listing(addr)["entries"], json!(1), "{body} leaves the memo");
    }

    let v = clear(addr, r#"{"all":true}"#);
    assert_eq!(v["freed"]["fragment_memo_bytes"], json!(bytes), "{v}");
    let after = listing(addr);
    assert_eq!(
        (&after["entries"], &after["used_bytes"], &after["hits"]),
        (&json!(0), &json!(0), &json!(1)),
        "dropped, and what it served is still counted: {after}"
    );
    tokenize(addr, &text);
    let again = listing(addr);
    assert_eq!(
        (&again["entries"], &again["misses"], &again["hits"]),
        (&json!(1), &json!(2), &json!(1)),
        "the text is encoded again after a clear: {again}"
    );
    let v = clear(addr, r#"{"all":true,"pinned":true}"#);
    assert_eq!(v["freed"]["fragment_memo_bytes"], json!(bytes), "{v}");
    assert_eq!(listing(addr)["entries"], json!(0));
}

/// A server with no prompt cache (`--cache-ram 0`: the mock's default) keeps no text of a request:
/// the memo starts at a limit of 0 and a text sent twice is two encodes. Mutant: the server leaves
/// the vocabulary's memo as it loaded.
#[test]
fn a_server_with_no_prompt_cache_keeps_no_text() {
    let (addr, _up) = start(MockEngine::new(64).with_tokenizer(vocab()));
    let text =
        "a text of more than sixty-four bytes, so that a memo would keep it if it kept any. ";
    tokenize(addr, text);
    tokenize(addr, text);
    let m = listing(addr);
    assert_eq!(
        (
            &m["limit_bytes"],
            &m["entries"],
            &m["used_bytes"],
            &m["hits"]
        ),
        (&json!(0), &json!(0), &json!(0), &json!(0)),
        "{m}"
    );
}

/// A vocabulary that keeps no memo (the mock's) is `null` in the listing and in a clear's `freed`,
/// not 0. Mutant: 0 where there is none.
#[test]
fn a_vocabulary_with_no_memo_is_null_not_zero() {
    let (addr, _up) = start(MockEngine::new(64).with_cache_ram(1 << 20));
    assert_eq!(listing(addr), Value::Null);
    let v = clear(addr, r#"{"all":true}"#);
    assert_eq!(v["freed"]["fragment_memo_bytes"], Value::Null, "{v}");
}
