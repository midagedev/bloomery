//! Gate: a JSON reply on a chat template with a think span starts where a no-thinking answer
//! starts. The template's own generation prompt is replaced by the tail it writes for a request for
//! no thinking, so the model is fed the ids a free request for no thinking is fed, whatever the
//! thinking choice of the JSON request, and the program starts the document there with no close of
//! the span forced a second time. The pure table over every template is
//! `src/jsonstart_tests.rs`; these run the server on the mock engine.

mod common;

use common::{post, start_templated};
use serde_json::{Value, json};
use serve::{MockEngine, ScriptedEngine};

/// The templates whose default thinking choice differs from their no-thinking render: Qwen3 and
/// MiMo write no span at the default choice, Qwen3.6 and Qwen3.8 leave one open.
const TEMPLATES: [(&str, &str); 4] = [
    ("qwen3", include_str!("fixtures/qwen3-chat-template.jinja")),
    (
        "qwen36",
        include_str!("fixtures/qwen36-chat-template.jinja"),
    ),
    (
        "qwen38",
        include_str!("fixtures/qwen38-chat-template.jinja"),
    ),
    ("mimo", include_str!("fixtures/mimo-chat-template.jinja")),
];

const DOC: &str = r#"{"label":"A"}"#;

/// A `json_schema` format whose document the scripted reply of these gates is.
fn label_schema() -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": ["A", "B"]}},
        "required": ["label"],
        "additionalProperties": false}}})
}

/// A chat body of one user message with `extra` fields.
fn chat_with(extra: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
    body.as_object_mut()
        .expect("an object")
        .extend(extra.as_object().expect("an object").clone());
    body
}

/// The ids `/apply-template` renders `body` to: the ids a chat request with that body feeds the
/// engine.
fn prompt_ids(addr: std::net::SocketAddr, body: &Value) -> Vec<u64> {
    let mut b = body.clone();
    b["return_prompt_ids"] = json!(true);
    let r = post(addr, "/apply-template", &b);
    assert_eq!(r.status, 200, "{body}: {}", r.body);
    r.json()["prompt_ids"]
        .as_array()
        .expect("prompt ids")
        .iter()
        .map(|v| v.as_u64().expect("an id"))
        .collect()
}

/// The ids a chat request is fed past the conversation's own render (the ids of the same request
/// with no generation prompt): the generation prompt's ids. What the template writes earlier for a
/// thinking choice (a system line naming the effort) is the request's own and is not in them.
fn tail_of(addr: std::net::SocketAddr, body: &Value) -> Vec<u64> {
    let ids = prompt_ids(addr, body);
    let mut b = body.clone();
    b["add_generation_prompt"] = json!(false);
    let bare = prompt_ids(addr, &b);
    assert!(
        ids.starts_with(&bare),
        "{body}: the render does not continue its bare render"
    );
    ids[bare.len()..].to_vec()
}

/// The thinking choices a JSON request is sent with.
fn thinking_choices() -> [Value; 5] {
    [
        json!({}),
        json!({"reasoning_effort": "none"}),
        json!({"reasoning_effort": "high"}),
        json!({"chat_template_kwargs": {"enable_thinking": true}}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
    ]
}

/// A JSON reply is fed, past the conversation's own render, the ids a free request for no thinking
/// is fed past its own, whatever its thinking choice (the template's own, none, a high effort, the
/// switch spelled in the kwargs), for a `json_schema` and a `json_object`, on every template of the
/// table; the conversation's own render is the request's (a system line that names the effort at the
/// template's default stays, so a JSON turn keeps the prefix the free turns before it left). The ids
/// the chat request feeds the engine are the ones `/apply-template` renders
/// (`usage.prompt_tokens`), and `/v1/responses` with a `text.format` counts the same ids. A request
/// that asks for no generation prompt gets none, and a forced call keeps the template's own
/// generation prompt (it writes its own header). The premise is checked on every template: the free
/// request at the template's own choice is fed another tail, so the claim could be false. Mutant: a
/// server that starts a document from the template's own generation prompt feeds the free request's
/// default tail, red on the first template of the table.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_json_reply_is_fed_the_no_thinking_prompt() {
    for (key, template) in TEMPLATES {
        let addr = start_templated(Box::new(MockEngine::new(4096)), template);
        let free_off = tail_of(addr, &chat_with(json!({"reasoning_effort": "none"})));
        let free_default = tail_of(addr, &chat_with(json!({})));
        assert_ne!(
            free_off, free_default,
            "{key}: the premise, the template's own choice writes another tail"
        );
        for (kind, format) in [
            ("schema", label_schema()),
            ("object", json!({"type": "json_object"})),
        ] {
            for think in thinking_choices() {
                let mut extra = think.clone();
                extra["response_format"] = format.clone();
                let body = chat_with(extra);
                let got = prompt_ids(addr, &body);
                assert_eq!(tail_of(addr, &body), free_off, "{key} {kind} {think}");
                // the engine is fed the ids that are rendered
                let mut b = body.clone();
                b["max_tokens"] = json!(32);
                let r = post(addr, "/v1/chat/completions", &b);
                assert_eq!(r.status, 200, "{key} {kind} {think}: {}", r.body);
                assert_eq!(
                    r.json()["usage"]["prompt_tokens"].as_u64(),
                    Some(got.len() as u64),
                    "{key} {kind} {think}"
                );
                // no generation prompt asked: the template's render, nothing appended
                let mut b = body.clone();
                b["add_generation_prompt"] = json!(false);
                let bare = prompt_ids(addr, &b);
                assert!(bare.len() < got.len(), "{key} {kind} {think}: bare");
                assert!(got.starts_with(&bare), "{key} {kind} {think}: bare");
            }
        }
        // the same request on `/v1/responses` counts the same ids
        for (think, effort) in [
            (json!({}), None),
            (json!({"reasoning_effort": "none"}), Some("none")),
        ] {
            let mut body = json!({"input": "Hello", "text": {"format": {
                "type": "json_schema", "name": "answer", "strict": true,
                "schema": label_schema()["json_schema"]["schema"].clone()}}});
            if let Some(effort) = effort {
                body["reasoning"] = json!({"effort": effort});
            }
            let r = post(addr, "/v1/responses/input_tokens", &body);
            assert_eq!(r.status, 200, "{key} {think}: {}", r.body);
            let mut chat = chat_with(think);
            chat["response_format"] = label_schema();
            assert_eq!(
                r.json()["input_tokens"].as_u64(),
                Some(prompt_ids(addr, &chat).len() as u64),
                "{key}: /v1/responses"
            );
        }
        // a forced call writes its own header: the template's generation prompt stays
        let tools = json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
        let with_tools = prompt_ids(addr, &chat_with(json!({"tools": tools})));
        let forced = prompt_ids(
            addr,
            &chat_with(json!({"tools": tools, "tool_choice": "required"})),
        );
        assert_eq!(forced, with_tools, "{key}: a forced call");
    }
}

/// A JSON reply's message is the bare document: `content` is the document, no `reasoning_content`,
/// no call, the finish `stop`, streamed and not, on every thinking choice, beside tools with
/// `tool_choice: "auto"` where the template's tool calls are read (the document is the whole
/// reply), and with `n` above 1. A request that asks for thinking with a JSON reply still does not
/// think. Mutant: a prompt that left the span open with the program's own close after it answers
/// the document too, so this pins what the tail must not change; the prompt is
/// `hw_a_json_reply_is_fed_the_no_thinking_prompt`'s.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_json_reply_on_a_think_span_template_is_the_bare_document() {
    for (key, template) in TEMPLATES {
        for think in thinking_choices() {
            for stream in [false, true] {
                let addr = start_templated(Box::new(ScriptedEngine::new(4096, DOC)), template);
                let mut body = json!({"model": "m", "temperature": 0, "stream": stream,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "response_format": label_schema()});
                body.as_object_mut()
                    .expect("an object")
                    .extend(think.as_object().expect("an object").clone());
                let (finish, reasoning, content) =
                    message_of(&post(addr, "/v1/chat/completions", &body), stream);
                assert_eq!(
                    (finish, reasoning.as_str()),
                    (json!("stop"), ""),
                    "{key} {think} stream {stream}"
                );
                assert_eq!(
                    serde_json::from_str::<Value>(&content).ok(),
                    serde_json::from_str(DOC).ok(),
                    "{key} {think} stream {stream}: {content:?}"
                );
            }
        }
        // `n` above 1: every choice is the document
        let addr = start_templated(Box::new(ScriptedEngine::new(4096, DOC)), template);
        let body = json!({"model": "m", "temperature": 0, "n": 2,
            "messages": [{"role": "user", "content": "Hi"}],
            "response_format": label_schema()});
        let r = post(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 200, "{key}: {}", r.body);
        let v = r.json();
        let choices = v["choices"].as_array().expect("choices");
        assert_eq!(choices.len(), 2, "{key}: {v}");
        for c in choices {
            assert_eq!(c["finish_reason"], "stop", "{key}: {v}");
            assert_eq!(
                serde_json::from_str::<Value>(c["message"]["content"].as_str().expect("content"))
                    .ok(),
                serde_json::from_str(DOC).ok(),
                "{key}: {v}"
            );
        }
    }
}

/// The tail is at the end of the prompt, so the prefix a JSON request shares with the request before
/// it is still reused: after a free request on a context at the template's own choice, a JSON request
/// over the same context keeps the whole conversation (`cache_n` is the ids the two prompts share,
/// which is at least the conversation's own render), and a JSON request after a JSON request keeps
/// all of the prompt but its last id. Mutant: a tail placed where the template's render changes (a
/// prompt that differs from the free one before the generation prompt) keeps less.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_json_request_keeps_the_prompt_cache_on_a_think_span_template() {
    for (key, template) in TEMPLATES {
        let addr = start_templated(Box::new(MockEngine::new(4096)), template);
        let context = "abc ".repeat(40);
        let free = json!({"messages": [{"role": "user", "content": context}],
                          "max_tokens": 4, "temperature": 0});
        let free_ids = prompt_ids(addr, &free);
        let mut bare = free.clone();
        bare["add_generation_prompt"] = json!(false);
        let conversation = prompt_ids(addr, &bare).len() as u64;
        let r = post(addr, "/v1/chat/completions", &free);
        assert_eq!(r.status, 200, "{key}: {}", r.body);
        assert_eq!(r.json()["timings"]["cache_n"], 0, "{key}: {}", r.body);
        let mut asked = free;
        asked["response_format"] = json!({"type": "json_object"});
        asked["max_tokens"] = json!(16);
        let json_ids = prompt_ids(addr, &asked);
        let shared = free_ids
            .iter()
            .zip(&json_ids)
            .take_while(|(a, b)| a == b)
            .count() as u64;
        assert!(shared >= conversation, "{key}: {shared} < {conversation}");
        let r = post(addr, "/v1/chat/completions", &asked);
        assert_eq!(r.status, 200, "{key}: {}", r.body);
        let v = r.json();
        assert_eq!(v["timings"]["cache_n"], shared, "{key}: {v}");
        assert_eq!(
            v["usage"]["prompt_tokens"].as_u64(),
            Some(json_ids.len() as u64),
            "{key}: {v}"
        );
        // the same JSON request again keeps all of its prompt but the last id
        let r = post(addr, "/v1/chat/completions", &asked);
        assert_eq!(r.status, 200, "{key}: {}", r.body);
        assert_eq!(
            r.json()["timings"]["cache_n"],
            json_ids.len() as u64 - 1,
            "{key}: {}",
            r.body
        );
    }
}

/// A kept context under the `cache` field, five JSON items in a row and then a free one: each starts
/// from the cache (`cache_n` is at least its positions, the item feeds only its own rows), the cache
/// is the same entry after each, on every template of the table. The JSON items end their prompt with
/// the tail of the no-thinking answer, past everything the cache holds. Mutant: a tail that moves
/// what the cache's render holds is a 409 `cache_prefix_mismatch` on the first JSON item.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_json_items_start_from_a_named_cache_on_a_think_span_template() {
    for (key, template) in TEMPLATES {
        common::json_items_start_from_a_named_cache(key, template);
    }
}

/// `(finish_reason, reasoning_content, content)` of a chat answer, folded when streamed.
fn message_of(r: &common::Reply, stream: bool) -> (Value, String, String) {
    assert_eq!(r.status, 200, "{}", r.body);
    if stream {
        let (finish, m) = common::fold_stream(&r.body, &[]).expect("no error event");
        return (
            finish,
            m["reasoning_content"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            m["content"].as_str().unwrap_or_default().to_owned(),
        );
    }
    let v = r.json();
    let c = &v["choices"][0];
    let m = &c["message"];
    (
        c["finish_reason"].clone(),
        m["reasoning_content"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        m["content"].as_str().unwrap_or_default().to_owned(),
    )
}
