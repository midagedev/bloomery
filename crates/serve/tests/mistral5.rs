//! Gate: Mistral 5's chat in `/apply-template` and `/v1/chat/completions`, on the template the
//! `models` row carries (`models::mistral5::CHAT_TEMPLATE`, mistral-common's `v15` template) and the
//! vocabulary of a `tekken.json` (`tokenizer::Tekken`).
//!
//! The reference is mistral-common 2.0.0rc1: the prompt ids it writes for the chats of
//! `crates/tokenizer/tests/fixtures/mistral5/requests.json` (`tools/mistral5-oracle.py`). The server's
//! `prompt_ids` must be those, whatever it does around the template: the guard that keeps a client's
//! `[INST]` text, the `reasoning_effort` field, the tool call arguments as the client sent them. The
//! model's reply is split as its template teaches: `[THINK]…[/THINK]` the reasoning, the text after
//! it the content, `[TOOL_CALLS]NAME[ARGS]{json}` the calls.
//!
//! The vocabulary is the fixture cut of the real file (the tokens the chats use and their parts,
//! all 1000 special tokens), so every clause runs without the 33 MB file; the ids of the real file
//! are `crates/models/tests/mistral5_chat.rs`'s and `crates/tokenizer/tests/mistral5.rs`'s.

mod common;

use std::io::Read;
use std::net::SocketAddr;
use std::sync::Arc;

use common::post;
use models::mistral5::CHAT_TEMPLATE;
use serde_json::{Value, json};
use serve::reasoning::ThinkTags;
use serve::vocab::Vocab;
use serve::{FATAL_LINGER, ScriptedEngine, Server, ServerConfig};
use tokenizer::Tekken;

const FIXTURE: &[u8] = include_bytes!("../../tokenizer/tests/fixtures/mistral5/tekken.json.gz");
const FIXTURE_IDS: &str = include_str!("../../tokenizer/tests/fixtures/mistral5/fixture-ids.json");
const REQUESTS: &str = include_str!("../../tokenizer/tests/fixtures/mistral5/requests.json");

const THINK: ThinkTags = ThinkTags {
    open: "[THINK]",
    close: "[/THINK]",
    response: None,
};

fn tekken() -> Tekken {
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(FIXTURE)
        .read_to_end(&mut bytes)
        .expect("the fixture is gzip");
    Tekken::read(&bytes).expect("the fixture reads")
}

fn vocabulary() -> Arc<Vocab> {
    let tok = tekken().tokenizer().expect("the fixture loads");
    Arc::new(Vocab::new(tok).expect("the vocabulary names its EOS"))
}

/// A server on the `models` row's template whose every reply is the ids `script`, over the vocabulary.
fn start(script: Vec<u32>) -> SocketAddr {
    let config = ServerConfig {
        model_alias: "mistral5".to_owned(),
        model_path: "mistral5.gguf".to_owned(),
        chat_template: CHAT_TEMPLATE.to_owned(),
        chat_preparation: Some(serve::mistral5::prepare),
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let engine = ScriptedEngine::from_ids(8192, script).with_tokenizer(vocabulary());
    Server::bind("127.0.0.1:0", Box::new(engine), config)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .with_think_tags(THINK)
        .spawn()
        .expect("spawn")
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("an id array")
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("a u32"))
        .collect()
}

/// The request of the chat named `name`, as a client sends it.
fn request(name: &str) -> Value {
    let all: Value = serde_json::from_str(REQUESTS).expect("requests.json");
    all["chats"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no chat {name:?}"))["request"]
        .clone()
}

/// Every chat without an image reaches the reference's ids: the effort in every prompt, the tools in
/// one JSON line, a call's arguments and results in the call order, a past turn's reasoning in
/// `[THINK]` tokens, a response format in the settings, the text of two special tokens a client wrote
/// kept as text.
///
/// FAIL-first (2026-12-18, Spark), three mutations in one run, each its own chats: with the
/// row's branch of `keeps_typed_content` (`models::mistral5::owns_template`) removed, `system-parts-and-user-parts` differs
/// (the parts joined by a newline); with the `response_format` insertion of `serve::mistral5::prepare`
/// removed, `json-schema` and `json-object-low` differ; with `tool_arguments` removed,
/// `tool-call-string-args` and `tool-call-string-args-nested-and-empty` differ.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_mistral5_prompt_ids_are_mistral_commons() {
    let addr = start(Vec::new());
    let goldens: Value = serde_json::from_str(FIXTURE_IDS).expect("fixture-ids.json");
    let all: Value = serde_json::from_str(REQUESTS).expect("requests.json");
    let (mut n, mut wrong) = (0, Vec::new());
    for chat in all["chats"].as_array().unwrap() {
        let name = chat["name"].as_str().unwrap();
        if chat.get("images").is_some() {
            continue;
        }
        n += 1;
        let mut body = chat["request"].clone();
        body["return_prompt_ids"] = json!(true);
        let r = post(addr, "/apply-template", &body);
        if r.status != 200 {
            wrong.push(format!("{name}: {} {}", r.status, r.body));
            continue;
        }
        let got = ids_of(&r.json()["prompt_ids"]);
        let want = ids_of(&goldens["chats"][name]);
        if got != want {
            wrong.push(format!(
                "{name}: ours {} ids, reference {}\n{}",
                got.len(),
                want.len(),
                r.json()["prompt"].as_str().unwrap_or("")
            ));
        }
    }
    assert_eq!(n, 23, "the chats without an image");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A reply `[THINK]…[/THINK]answer[TOOL_CALLS]NAME[ARGS]{json}` and the model's stop, as ids.
fn reply(text: &str) -> Vec<u32> {
    let tok = vocabulary();
    let mut ids = tok.tokenizer().encode(text, false, true);
    ids.push(2);
    ids
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}}}}}])
}

/// A streamed chat folded back into `(finish_reason, reasoning, content, calls)`.
fn fold(body: &str) -> (Value, String, String, Vec<Value>) {
    let (mut finish, mut reasoning, mut content) = (Value::Null, String::new(), String::new());
    let mut calls: Vec<Value> = Vec::new();
    for e in body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")) {
        if e == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(e).expect("chunk JSON");
        assert!(v["error"].is_null(), "an error event: {e}");
        let Some(c) = v["choices"].get(0) else {
            continue;
        };
        if !c["finish_reason"].is_null() {
            finish = c["finish_reason"].clone();
        }
        let d = &c["delta"];
        reasoning.push_str(d["reasoning_content"].as_str().unwrap_or(""));
        content.push_str(d["content"].as_str().unwrap_or(""));
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            common::fold_call_delta(&mut calls, tc);
        }
    }
    let calls = calls.iter().map(|c| c["function"].clone()).collect();
    (finish, reasoning, content, calls)
}

/// The model writes `[THINK]` itself (the prompt ends at `[/INST]`): the text between the two tokens
/// is the reasoning, the text after it the content, and a call after that a `tool_calls` entry whose
/// arguments are the JSON it wrote; streamed or not, the same. Neither markup reaches the content.
///
/// The request is unwatched ([`common::unwatched`]): no program reads the reply, so the ids the
/// script holds (tekken's BPE of the whole text) reach the scan as they are. A watched call is
/// held to its schema by a program that feeds the ids it fixes (the jump arm), which a scripted
/// engine cannot follow over this vocabulary; the model's own call under a watch is a real-engine
/// run, not this gate's.

#[test]
#[ignore = "gate: just gate-serve"]
fn hw_mistral5_reply_splits_into_reasoning_content_and_calls() {
    let text = "[THINK]The user wants the weather in Seoul.[/THINK]Checking now.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Seoul\"}";
    let addr = start(reply(text));
    let body = |stream: bool| {
        common::unwatched(
            json!({"messages": [{"role": "user", "content": "Weather in Seoul?"}],
               "tools": tools(), "stream": stream}),
        )
    };
    let r = post(addr, "/v1/chat/completions", &body(false));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let (c, m) = (&v["choices"][0], &v["choices"][0]["message"]);
    assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    assert_eq!(
        m["reasoning_content"], "The user wants the weather in Seoul.",
        "{v}"
    );
    assert_eq!(m["content"], "Checking now.", "{v}");
    let calls: Vec<Value> = m["tool_calls"]
        .as_array()
        .expect("tool_calls")
        .iter()
        .map(|tc| tc["function"].clone())
        .collect();
    assert_eq!(
        calls,
        [json!({"name": "get_weather", "arguments": r#"{"city":"Seoul"}"#})],
        "{v}"
    );

    let r = post(addr, "/v1/chat/completions", &body(true));
    assert_eq!(r.status, 200, "{}", r.body);
    let (finish, reasoning, content, calls) = fold(&r.body);
    assert_eq!(finish, "tool_calls");
    assert_eq!(reasoning, "The user wants the weather in Seoul.");
    assert_eq!(content, "Checking now.");
    assert_eq!(
        calls,
        [json!({"name": "get_weather", "arguments": r#"{"city":"Seoul"}"#})]
    );
}

/// A request for no thinking has no switch to move on this template, and the effort field is the
/// template's own: `none` is sent as the lowest effort, `low`, as `/props` says. Of the words outside the
/// three the file lists, `medium` is sent as `high`; one the server has no nearer word for is the
/// template's refusal, a 400 that names the list, and a word of no list the server's own. Mutants:
/// `medium_as` left `None` in `probe_effort_aliases` (a 400), or `low` tried before `high`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_mistral5_effort_words_reach_the_template() {
    let addr = start(Vec::new());
    let prompt = |effort: &str| {
        let mut body = request("plain-default-high");
        body["reasoning_effort"] = json!(effort);
        post(addr, "/apply-template", &body)
    };
    for effort in ["low", "high", "max"] {
        let r = prompt(effort);
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(
            r.json()["prompt"],
            format!(
                "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]Hello, who are you?[/INST]"
            )
        );
    }
    let r = prompt("none");
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        r.json()["prompt"]
            .as_str()
            .unwrap()
            .contains("\"reasoning_effort\": \"low\""),
        "{}",
        r.body
    );
    // PIN(2026-12-27): 200 where the template's refusal was a 400. `medium` is a word of OpenAI's
    // `reasoning_effort`, and a template that refuses it and takes `high` is sent that (the server's
    // `probe_effort_aliases`), so the prompt is the one `high` gives. `xhigh` holds the refusal.
    let r = prompt("medium");
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["prompt"], prompt("high").json()["prompt"]);
    let r = prompt("xhigh");
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("reasoning_effort must be one of"),
        "{}",
        r.body
    );
    let r = prompt("sideways");
    assert_eq!(r.status, 400, "{}", r.body);
    let answer = r.json();
    let message = answer["error"]["message"].as_str().expect("a message");
    let want = r#"invalid value for "reasoning_effort": "sideways""#;
    assert!(message.starts_with(want), "{message}");
}
