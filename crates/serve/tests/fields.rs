//! Gate: the llama-server request fields this server cannot honour (`src/fields.rs`) over the mock
//! engine: each is a 400 naming it on every route that reaches the generation's parameters
//! (`/completion`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`), the values that
//! ask for nothing are served as they were, a field no list names is still ignored, and the 400s
//! that were there before (`api::unserved_samplers` and the rest of `gen_params`) answer as before.
//!
//! The lists here are written out, not read from the table, so a field dropped from the table
//! turns its test red.

mod common;

use std::net::SocketAddr;

use common::{Reply, V41_TEMPLATE, post, start};
use serde_json::{Value, json};
use serve::{FATAL_LINGER, MockEngine, Server, ServerConfig, SlotConfig};

const N_CTX: usize = 4096;

/// The routes whose generation is built in `gen_params`, with a body of one token each.
fn routes() -> [(&'static str, Value); 4] {
    [
        ("/completion", json!({"prompt": "ab", "n_predict": 1})),
        ("/v1/completions", json!({"prompt": "ab", "max_tokens": 1})),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        ),
        (
            "/v1/responses",
            json!({"input": "hi", "max_output_tokens": 1}),
        ),
    ]
}

/// `base` with `extra`'s keys set over it.
fn with(mut base: Value, extra: &Value) -> Value {
    for (k, v) in extra.as_object().expect("an object") {
        base[k] = v.clone();
    }
    base
}

/// Each route's answer to its body with `extra` set.
fn every_route(addr: SocketAddr, extra: &Value) -> Vec<(&'static str, Reply)> {
    routes()
        .into_iter()
        .map(|(path, base)| (path, post(addr, path, &with(base, extra))))
        .collect()
}

/// The fields with a value that asks for something, as they would be sent to a one-slot server
/// with `repeat_penalty` 1.1 (what `penalize_nl` false and `id_slot` 1 need to be refused).
fn refused() -> Vec<(&'static str, Value)> {
    vec![
        ("n_cmpl", json!(2)),
        ("response_fields", json!(["content"])),
        ("lora", json!([{"id": 0, "scale": 1.0}])),
        ("n_cache_reuse", json!(256)),
        ("t_max_predict_ms", json!(2000)),
        ("grammar_lazy", json!(true)),
        (
            "grammar_triggers",
            json!([{"type": 0, "value": "<tool_call>"}]),
        ),
        ("n_indent", json!(4)),
        ("thinking_forced_open", json!(true)),
        ("parse_tool_calls", json!(true)),
        ("image_data", json!([{"data": "AAAA", "id": 1}])),
        ("n_keep", json!(64)),
        ("n_discard", json!(128)),
        ("min_keep", json!(2)),
        ("tfs_z", json!(0.9)),
        ("penalize_nl", json!(false)),
        ("adaptive_target", json!(0.5)),
        ("id_slot", json!(1)),
    ]
}

/// The values that ask for nothing: what a client that sends every default sends.
fn neutral() -> Vec<(&'static str, Value)> {
    vec![
        ("n_cmpl", json!(1)),
        ("response_fields", json!([])),
        ("lora", json!([])),
        ("n_cache_reuse", json!(0)),
        ("t_max_predict_ms", json!(0)),
        ("grammar_lazy", json!(false)),
        ("grammar_triggers", json!([])),
        ("n_indent", json!(0)),
        ("thinking_forced_open", json!(false)),
        ("parse_tool_calls", json!(false)),
        ("image_data", json!([])),
        ("n_keep", json!(0)),
        ("n_discard", json!(0)),
        ("min_keep", json!(0)),
        ("min_keep", json!(1)),
        ("tfs_z", json!(1.0)),
        ("penalize_nl", json!(true)),
        ("penalize_nl", json!(false)),
        ("adaptive_target", json!(-1.0)),
        ("id_slot", json!(-1)),
        ("id_slot", json!(0)),
    ]
}

fn assert_refused(path: &str, r: &Reply, field: &str) {
    assert_eq!(r.status, 400, "{path} {field}: {}", r.body);
    let e = &r.json()["error"];
    assert_eq!(e["type"], "invalid_request_error", "{path} {field}: {e}");
    assert_eq!(e["code"], 400, "{path} {field}: {e}");
    assert_eq!(e["param"], field, "{path} {field}: {e}");
    let message = e["message"].as_str().expect("a message");
    assert!(
        message.starts_with(&format!("{field} is not supported by this server: "))
            && !message.ends_with(": "),
        "{path} {field}: {message}"
    );
}

#[test]
#[ignore = "gate: just gate-serve"]
fn every_route_serves_the_body_the_other_tests_alter() {
    // The base the refusals are read against: the same bodies, nothing set, are 200.
    let addr = start(N_CTX);
    for (path, r) in every_route(addr, &json!({})) {
        assert_eq!(r.status, 200, "{path}: {}", r.body);
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn each_field_that_asks_for_something_is_a_named_400_on_every_route() {
    let addr = start(N_CTX);
    // A repeat penalty is on, so `penalize_nl` false asks for the newline's exemption.
    let on = json!({"repeat_penalty": 1.1});
    for (field, v) in refused() {
        let extra = with(on.clone(), &json!({ field: v }));
        for (path, r) in every_route(addr, &extra) {
            assert_refused(path, &r, field);
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn each_field_that_asks_for_nothing_is_served_on_every_route() {
    let addr = start(N_CTX);
    for (field, v) in neutral() {
        for (path, r) in every_route(addr, &json!({ field: v })) {
            assert_eq!(r.status, 200, "{path} {field} {v}: {}", r.body);
        }
    }
    // `null` is unset, for every field.
    for (field, _) in refused() {
        for (path, r) in every_route(addr, &json!({ field: null })) {
            assert_eq!(r.status, 200, "{path} {field} null: {}", r.body);
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn a_field_no_list_names_is_still_ignored() {
    let addr = start(N_CTX);
    for field in ["temprature", "n_kep", "lora_adapters", "slot_id", "tfs"] {
        for (path, r) in every_route(addr, &json!({ field: 5 })) {
            assert_eq!(r.status, 200, "{path} {field}: {}", r.body);
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn a_refused_stream_is_the_same_400_before_any_event() {
    let addr = start(N_CTX);
    for (path, base) in routes() {
        let r = post(
            addr,
            path,
            &with(base, &json!({"stream": true, "n_keep": 8})),
        );
        assert_refused(path, &r, "n_keep");
        assert!(
            r.header("Content-Type")
                .is_some_and(|t| t.starts_with("application/json")),
            "{path}: {}",
            r.head
        );
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn penalize_nl_false_is_refused_only_beside_a_penalty() {
    let addr = start(N_CTX);
    for (path, r) in every_route(addr, &json!({"penalize_nl": false})) {
        assert_eq!(r.status, 200, "{path}: {}", r.body);
    }
    for (path, r) in every_route(
        addr,
        &json!({"penalize_nl": false, "frequency_penalty": 0.5}),
    ) {
        assert_refused(path, &r, "penalize_nl");
    }
    // `true` is what the penalties do, so it is served with or without one.
    for (path, r) in every_route(addr, &json!({"penalize_nl": true, "repeat_penalty": 1.1})) {
        assert_eq!(r.status, 200, "{path}: {}", r.body);
    }
}

/// A server of `parallel` slots on the mock engine.
fn start_parallel(parallel: usize) -> SocketAddr {
    let config = ServerConfig {
        model_alias: "mock".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: V41_TEMPLATE.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let slots = SlotConfig {
        parallel,
        ..SlotConfig::default()
    };
    let engine = MockEngine::new(N_CTX).with_slots(parallel);
    Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
}

#[test]
#[ignore = "gate: just gate-serve"]
fn id_slot_names_a_slot_only_where_there_is_no_choice() {
    // One slot: 0 is the slot the request runs in, -1 is any, anything else is no slot.
    let one = start_parallel(1);
    for (path, r) in every_route(one, &json!({"id_slot": 0})) {
        assert_eq!(r.status, 200, "{path} one slot, id_slot 0: {}", r.body);
    }
    for (path, r) in every_route(one, &json!({"id_slot": 1})) {
        assert_refused(path, &r, "id_slot");
    }
    // Two slots: a slot is chosen by prefix, so a number is no choice the client has.
    let two = start_parallel(2);
    for (path, r) in every_route(two, &json!({"id_slot": -1})) {
        assert_eq!(r.status, 200, "{path} two slots, id_slot -1: {}", r.body);
    }
    for id in [0, 1] {
        for (path, r) in every_route(two, &json!({ "id_slot": id })) {
            assert_refused(path, &r, "id_slot");
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn the_refusals_that_were_there_before_answer_as_before() {
    // `api::unserved_samplers`: the six samplers, each at a value that turns it on.
    let addr = start(N_CTX);
    let samplers = [
        ("typical_p", json!(0.5)),
        ("mirostat", json!(2)),
        ("dry_multiplier", json!(0.8)),
        ("xtc_probability", json!(0.5)),
        ("top_n_sigma", json!(1.0)),
        ("dynatemp_range", json!(0.5)),
    ];
    for (field, v) in samplers {
        for (path, r) in every_route(addr, &json!({ field: v })) {
            assert_eq!(r.status, 400, "{path} {field}: {}", r.body);
            let e = &r.json()["error"];
            assert_eq!(e["param"], field, "{path}: {e}");
            assert_eq!(
                e["message"],
                format!("{field} is not supported by this server"),
                "{path}: {e}"
            );
        }
    }
    // The rest of `gen_params`' list, on the route that keeps it whole: a grammar and `n` above 1.
    for (extra, field) in [
        (json!({"grammar": "root ::= \"a\""}), "grammar"),
        (json!({"n": 2}), "n"),
    ] {
        let r = post(
            addr,
            "/completion",
            &with(json!({"prompt": "ab", "n_predict": 1}), &extra),
        );
        assert_eq!(r.status, 400, "{field}: {}", r.body);
        let e = &r.json()["error"];
        assert_eq!(e["param"], field, "{e}");
        assert_eq!(
            e["message"],
            format!("{field} is not supported by this server"),
            "{e}"
        );
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn a_refusal_that_was_there_before_is_named_before_a_new_one() {
    // Both are set: the earlier refusal's field is the one the 400 names, as before the table.
    let addr = start(N_CTX);
    for (path, r) in every_route(addr, &json!({"n_cmpl": 3, "typical_p": 0.5})) {
        assert_eq!(r.status, 400, "{path}: {}", r.body);
        assert_eq!(
            r.json()["error"]["param"],
            "typical_p",
            "{path}: {}",
            r.body
        );
    }
}
