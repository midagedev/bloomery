//! Gate: Amazon Ergo's tool calls and its `<ctrl1>`…`<ctrl2>` reasoning span on its own chat template
//! (`tests/fixtures/ergo-chat-template.jinja`, the GGUF's `tokenizer.chat_template` byte for byte;
//! `ergocall.rs`). The template teaches an assistant turn:
//!
//! ```text
//! Assistant<ctrl0><ctrl1>REASONING<ctrl2>CONTENT<ctrl3>{"name":"get_weather","arguments":{"location":"Seoul"}}<ctrl4><ctrl3>{…}<ctrl4><ctrl100>
//! CodeExecutor<ctrl0>RESULT<ctrl100>
//! ```
//!
//! its calls back to back with no id, the n-th result answering the n-th call. Its generation prompt ends
//! `<ctrl1>` (the model starts inside the span), or `<ctrl1><ctrl2>` with thinking off.
//!
//! `tests/fixtures/ergo-renders.json` holds the reference jinja2's text of the template for every case of
//! `render_ergo.py`: the assistant turns in it are the markup the template itself writes, and the parser must read
//! each back to the message that was rendered (`hw_the_templates_own_renders_parse_back`). The rest is the markup as a
//! model may write it: the calls, the content around them, the span before them, the refusals.
//!
//! No clause here reads a model file: the box's vocabulary clauses of the seat are `gate-gpu-ergo-serve`'s.

mod common;

use common::{
    every_chunking, msg, post, start_tagged, start_templated, tool_body, tool_call as call,
};
use serde_json::{Value, json};
use serve::callstream::CallPiece;
use serve::dsml::{ChatParser, MarkupError, Message, Spelling, ToolFormat, Tools};
use serve::ergocall::{CALL_CLOSE, CALL_OPEN, ErgoCallError};
use serve::glmxml::KvSpelling;
use serve::reasoning::{ReasoningFormat, ThinkTags};
use serve::{ChatTemplate, ScriptedEngine};

const TEMPLATE: &str = include_str!("fixtures/ergo-chat-template.jinja");
const RENDERS: &str = include_str!("fixtures/ergo-renders.json");
const QWEN3: &str = include_str!("fixtures/qwen3-chat-template.jinja");
const GLM5: &str = include_str!("fixtures/glm5-chat-template.jinja");

/// The generation prompt after one user turn, thinking on: the model starts inside the span.
const ON: &str = "User<ctrl0>q<ctrl100>\nAssistant<ctrl0><ctrl1>";
/// The prompt with thinking off: the template closes the span it opens.
const CLOSED: &str = "User<ctrl0>q<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>";

/// The model's own span tags, as the seat reads them from the file's description.
fn tags() -> ThinkTags {
    let (open, close) = models::ReasoningFormat::ERGO.think();
    ThinkTags {
        open,
        close,
        response: None,
    }
}

const WEATHER: &str = r#"{"name":"get_weather","arguments":{"location":"Seoul"}}"#;
const TIME: &str = r#"{"name":"get_time","arguments":{}}"#;

/// One call, as the template writes it: `<ctrl3>BODY<ctrl4>`.
fn spelled(body: &str) -> String {
    format!("{CALL_OPEN}{body}{CALL_CLOSE}")
}

/// `(name, prompt, raw output, expected message)`.
fn fixtures() -> Vec<(&'static str, &'static str, String, Message)> {
    let weather = spelled(WEATHER);
    let time = spelled(TIME);
    vec![
        (
            "reasoning, content and one call",
            ON,
            format!("Need the weather.<ctrl2>Let me check.{weather}"),
            msg(
                "Need the weather.",
                "Let me check.",
                vec![call(0, "get_weather", r#"{"location":"Seoul"}"#)],
            ),
        ),
        (
            "a closed span, then the call",
            CLOSED,
            weather.clone(),
            msg(
                "",
                "",
                vec![call(0, "get_weather", r#"{"location":"Seoul"}"#)],
            ),
        ),
        (
            "an empty span the model closes, then the call",
            ON,
            format!("<ctrl2>{time}"),
            msg("", "", vec![call(0, "get_time", "{}")]),
        ),
        (
            "two calls back to back, as the template writes them",
            ON,
            format!("<ctrl2>{weather}{time}"),
            msg(
                "",
                "",
                vec![
                    call(0, "get_weather", r#"{"location":"Seoul"}"#),
                    call(1, "get_time", "{}"),
                ],
            ),
        ),
        (
            "arguments as the template's string spelling",
            CLOSED,
            spelled(
                r#"{"name":"get_weather","arguments":"{\"location\": \"Seoul\", \"days\": 3}"}"#,
            ),
            msg(
                "",
                "",
                vec![call(0, "get_weather", r#"{"location":"Seoul","days":3}"#)],
            ),
        ),
        (
            "arguments in the model's key order, a non-ASCII value, nested values",
            CLOSED,
            spelled(
                r#"{"name":"save_note","arguments":{"text":"서울\n\"q\" <b>","n":2.5,"tags":["a",null],"on":true}}"#,
            ),
            msg(
                "",
                "",
                vec![call(
                    0,
                    "save_note",
                    r#"{"text":"서울\n\"q\" <b>","n":2.5,"tags":["a",null],"on":true}"#,
                )],
            ),
        ),
        (
            "text after a call stays content, its space with it",
            CLOSED,
            format!("{weather} done."),
            msg(
                "",
                " done.",
                vec![call(0, "get_weather", r#"{"location":"Seoul"}"#)],
            ),
        ),
        (
            "text between calls stays content",
            CLOSED,
            format!("{weather}and{time}"),
            msg(
                "",
                "and",
                vec![
                    call(0, "get_weather", r#"{"location":"Seoul"}"#),
                    call(1, "get_time", "{}"),
                ],
            ),
        ),
        (
            "a call inside the span is reasoning, the call after it is a call",
            ON,
            format!("Maybe {time} then.<ctrl2>Done.{weather}"),
            msg(
                &format!("Maybe {time} then."),
                "Done.",
                vec![call(0, "get_weather", r#"{"location":"Seoul"}"#)],
            ),
        ),
        (
            "no call",
            ON,
            "Thinking.<ctrl2>Hi.".to_owned(),
            msg("Thinking.", "Hi.", vec![]),
        ),
        (
            "text that is not a call opening, and one cut short at the end",
            CLOSED,
            "a <ctr b <ctrl4> c <ctrl3".to_owned(),
            msg("", "a <ctr b <ctrl4> c <ctrl3", vec![]),
        ),
    ]
}

/// `(name, raw output, the error)`, each after the prompt [`CLOSED`].
fn malformed() -> Vec<(&'static str, String, ErgoCallError)> {
    vec![
        (
            "unterminated",
            format!("{CALL_OPEN}{{\"name\":\"get_time\""),
            ErgoCallError::Unterminated {
                index: 0,
                text: format!("{CALL_OPEN}{{\"name\":\"get_time\""),
            },
        ),
        (
            "a body that is not JSON",
            spelled("not json"),
            ErgoCallError::NotJson {
                index: 0,
                found: "not json".to_owned(),
            },
        ),
        (
            "a body of JSON that is not an object",
            spelled("[1,2]"),
            ErgoCallError::NotJson {
                index: 0,
                found: "[1,2]".to_owned(),
            },
        ),
        (
            "an empty body",
            spelled(""),
            ErgoCallError::NotJson {
                index: 0,
                found: String::new(),
            },
        ),
        (
            "no name",
            spelled(r#"{"arguments":{}}"#),
            ErgoCallError::NoName {
                index: 0,
                found: r#"{"arguments":{}}"#.to_owned(),
            },
        ),
        (
            "no arguments",
            spelled(r#"{"name":"f"}"#),
            ErgoCallError::NoArguments {
                index: 0,
                name: "f".to_owned(),
                found: "absent".to_owned(),
            },
        ),
        (
            "arguments that are neither object nor string",
            spelled(r#"{"name":"f","arguments":3}"#),
            ErgoCallError::NoArguments {
                index: 0,
                name: "f".to_owned(),
                found: "3".to_owned(),
            },
        ),
        (
            "a string argument holding no object",
            spelled(r#"{"name":"f","arguments":"x"}"#),
            ErgoCallError::NoArguments {
                index: 0,
                name: "f".to_owned(),
                found: "x".to_owned(),
            },
        ),
        (
            "an unknown key",
            spelled(r#"{"name":"f","arguments":{},"id":5}"#),
            ErgoCallError::UnknownKey {
                index: 0,
                name: "f".to_owned(),
                key: "id".to_owned(),
            },
        ),
        (
            "the second call opens at EOF",
            format!("{}{CALL_OPEN}", spelled(TIME)),
            ErgoCallError::Unterminated {
                index: 1,
                text: CALL_OPEN.to_owned(),
            },
        ),
        (
            "the second call malformed",
            format!("{}{}", spelled(TIME), spelled("x")),
            ErgoCallError::NotJson {
                index: 1,
                found: "x".to_owned(),
            },
        ),
    ]
}

/// `raw` fed to a parser on `prompt` and Ergo's span tags in `pieces`, the deltas summed.
fn streamed(
    prompt: &str,
    format: ReasoningFormat,
    pieces: &[&str],
) -> Result<Message, MarkupError> {
    let mut p = ChatParser::with_tags(prompt, format, Some(Tools::ErgoCall), tags());
    common::sum_deltas(&mut p, pieces)
}

/// The assistant turns of the reference renders: for every case of `ergo-renders.json` that renders, each
/// assistant message's turn as the model writes it (what follows `Assistant<ctrl0><ctrl1>`, up to `<ctrl100>`), and
/// the message the case's variables hold for it. Named by the case and the turn.
fn rendered_examples() -> Vec<(String, String, Message)> {
    let text_of = |v: Option<&Value>| -> String {
        match v {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|p| match p {
                    Value::String(s) => s.clone(),
                    p => p["text"].as_str().expect("a text part").to_owned(),
                })
                .collect(),
            _ => String::new(),
        }
    };
    let renders: Value = serde_json::from_str(RENDERS).expect("the renders parse");
    let mut out = Vec::new();
    for case in renders["cases"].as_array().expect("cases") {
        let Some(prompt) = case["prompt"].as_str() else {
            continue;
        };
        let name = case["name"].as_str().expect("a name");
        let assistants: Vec<&Value> = case["vars"]["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .filter(|m| m["role"] == "assistant")
            .collect();
        let turns: Vec<&str> = prompt
            .split("Assistant<ctrl0><ctrl1>")
            .skip(1)
            .map(|t| t.split("<ctrl100>").next().expect("a split"))
            .collect();
        assert!(
            turns.len() >= assistants.len(),
            "{name}: {} turns for {} assistant messages",
            turns.len(),
            assistants.len()
        );
        for (k, (turn, m)) in turns.iter().zip(&assistants).enumerate() {
            let calls = m["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(i, c)| {
                    let args = match c["function"].get("arguments") {
                        Some(Value::String(s)) => serde_json::from_str(s).expect("JSON arguments"),
                        Some(v) if !v.is_null() => v.clone(),
                        _ => json!({}),
                    };
                    call(
                        i,
                        c["function"]["name"].as_str().expect("a name"),
                        &args.to_string(),
                    )
                })
                .collect();
            out.push((
                format!("{name} (turn {k})"),
                (*turn).to_owned(),
                msg(
                    &text_of(m.get("reasoning_content")),
                    &text_of(m.get("content")),
                    calls,
                ),
            ));
        }
    }
    out
}

/// The fixtures parse to their messages, their arguments JSON objects.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_fixtures_parse_to_expected_messages() {
    common::check_fixtures(
        fixtures()
            .into_iter()
            .map(|(name, prompt, raw, want)| (name, prompt, ReasoningFormat::Deepseek, raw, want))
            .collect(),
        streamed,
    );
}

/// Every assistant turn the template itself renders (the reference jinja2's text) reads back to the message
/// that was rendered: its reasoning, its content, its calls by name and arguments, in order. FAIL-first: with the
/// parser's case removed from `ToolFormat` and `Tools`, nothing here compiles; with the close tag `<ctrl4>` read as
/// `</tool_call>`, every one of these turns is an unterminated call.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_the_templates_own_renders_parse_back() {
    let examples = rendered_examples();
    let with_calls = examples
        .iter()
        .filter(|(_, _, m)| !m.calls.is_empty())
        .count();
    assert!(
        examples.len() >= 12 && with_calls >= 6,
        "the renders hold {} assistant turns, {with_calls} with calls",
        examples.len()
    );
    common::check_fixtures(
        examples
            .iter()
            .map(|(name, raw, want)| {
                (
                    name.as_str(),
                    ON,
                    ReasoningFormat::Deepseek,
                    raw.as_str(),
                    want.clone(),
                )
            })
            .collect(),
        streamed,
    );
}

/// Markup that does not parse is a named error, never content and never a guessed call.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_malformed_calls_are_named_errors() {
    common::check_malformed(malformed(), |pieces| {
        streamed(CLOSED, ReasoningFormat::Deepseek, pieces)
    });
}

/// A message, or an error, never depends on how the text was cut: whole, a character at a time (the decoder never
/// hands a half character, so a cut is at every character boundary, every byte boundary of ASCII text), in two at
/// every character, in three at every pair of tag boundaries (a call split across three stream pieces at its tags).
/// The template's own renders are cut the same way.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_parse_does_not_depend_on_chunking() {
    let examples = rendered_examples();
    let mut all: Vec<(&str, &str, ReasoningFormat, &str, Message)> = Vec::new();
    let fixed = fixtures();
    for (name, prompt, raw, want) in &fixed {
        all.push((name, prompt, ReasoningFormat::Deepseek, raw, want.clone()));
    }
    for (name, raw, want) in &examples {
        all.push((name, ON, ReasoningFormat::Deepseek, raw, want.clone()));
    }
    common::check_chunking(
        all,
        malformed(),
        (CLOSED, ReasoningFormat::Deepseek),
        streamed,
    );
}

/// A call a stream reports as it is read: the pieces concatenate, per call, to the arguments the call closes with,
/// under every cut. The call is announced once its name is read, before its `<ctrl4>`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_streamed_fragments_concatenate_to_the_arguments() {
    let raw = format!(
        "<ctrl2>Let me.{}{}",
        spelled(
            r#"{"name":"save_note","arguments":{"text":"서울 \"q\"","n":2.5,"tags":["a",null]}}"#
        ),
        spelled(TIME)
    );
    for pieces in every_chunking(&raw, 1) {
        let mut p =
            ChatParser::with_tags(ON, ReasoningFormat::Deepseek, Some(Tools::ErgoCall), tags())
                .streaming_calls();
        let mut got: Vec<(usize, String, String)> = Vec::new();
        let mut take = |p: &mut ChatParser| {
            for piece in p.take_pieces() {
                match piece {
                    CallPiece::Open { index, name } => {
                        assert_eq!(index, got.len(), "calls open once, in order");
                        got.push((index, name, String::new()));
                    }
                    CallPiece::Args { index, text } => {
                        let last = got.last_mut().expect("a call opened");
                        assert_eq!(last.0, index, "a fragment extends the open call");
                        last.2.push_str(&text);
                    }
                }
            }
        };
        for piece in &pieces {
            p.try_push(piece, &[]).expect("parses");
            take(&mut p);
        }
        p.try_finish().expect("closes");
        take(&mut p);
        let closed: Vec<(usize, String, String)> = p
            .message()
            .calls
            .iter()
            .map(|c| (c.index, c.name.clone(), c.arguments.clone()))
            .collect();
        assert_eq!(got, closed, "{pieces:?}");
        assert_eq!(closed.len(), 2, "{pieces:?}");
    }
}

/// The server reads the markup from its template: Ergo's for Ergo's, which spells `<ctrl3>` and `<ctrl4>` around a
/// rendered call whose body is JSON naming `name` and `arguments`; the source alone types it nothing (as Hermes'
/// `<tool_call>`, its body is only known from a rendered call). The other families keep their own: Qwen3's Hermes, GLM's
/// key/value markup, V4.1's DSML.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_detection_follows_the_template() {
    let parsed = |source: &str| ChatTemplate::parse(source).expect("template parses");
    assert_eq!(
        ToolFormat::of_chat_template(&parsed(TEMPLATE)),
        ToolFormat::ErgoCall
    );
    assert_eq!(ToolFormat::of_template(TEMPLATE), ToolFormat::Unparsed);
    assert_eq!(
        ToolFormat::of_chat_template(&parsed(QWEN3)),
        ToolFormat::Hermes
    );
    assert_eq!(
        ToolFormat::of_chat_template(&parsed(GLM5)),
        ToolFormat::KvMarkup(KvSpelling::Glm)
    );
    assert_eq!(
        ToolFormat::of_chat_template(&parsed(common::V41_TEMPLATE)),
        ToolFormat::Dsml(Spelling::Joined)
    );
    // A template that spells the two tags and renders no JSON call between them teaches nothing.
    let other = concat!(
        "{%- for m in messages %}{{ m.role }}<ctrl3>{{ m.content }}<ctrl4>{%- endfor %}",
        "{%- if add_generation_prompt %}A<ctrl3>{%- endif %}",
    );
    assert_eq!(
        ToolFormat::of_chat_template(&parsed(other)),
        ToolFormat::Unparsed
    );
}

// ---------------------------------------------------------------- the server

fn start(script: &str) -> std::net::SocketAddr {
    start_tagged(
        Box::new(ScriptedEngine::new(4096, script)),
        TEMPLATE,
        tags(),
    )
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object",
            "properties": {}}}},
    ])
}

/// A streamed chat body folded back ([`common::fold_stream`]) under this markup.
fn fold_stream(body: &str) -> Result<(Value, Value), String> {
    common::fold_stream(body, &[CALL_OPEN, CALL_CLOSE])
}

/// The scripts of the server clauses, each the model's reply after the prompt's open span: reasoning, its close, the
/// content, the calls as the template spells them. `tool_choice` auto reads them unwatched ([`common::unwatched`]), so
/// the markup reaches the scan as the model wrote it.
const ONE_CALL: &str = concat!(
    "Need the weather.<ctrl2>Let me check.",
    r#"<ctrl3>{"name":"get_weather","arguments":{"location":"Seoul"}}<ctrl4>"#
);
const TWO_CALLS: &str = concat!(
    "<ctrl2>",
    r#"<ctrl3>{"name":"get_weather","arguments":{"location":"Seoul"}}<ctrl4>"#,
    r#"<ctrl3>{"name":"get_time","arguments":{}}<ctrl4>"#
);

/// One and two calls, streamed and not: `tool_calls` in OpenAI's shape with `finish_reason` `tool_calls`, the
/// reasoning before the span's close in `reasoning_content` and the text before the calls the content, no marker in
/// either.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_chat_tool_calls_stream_and_non_stream() {
    for (script, reasoning, content, want) in [
        (
            ONE_CALL,
            "Need the weather.",
            "Let me check.",
            vec![json!({"name": "get_weather", "arguments": r#"{"location":"Seoul"}"#})],
        ),
        (
            TWO_CALLS,
            "",
            "",
            vec![
                json!({"name": "get_weather", "arguments": r#"{"location":"Seoul"}"#}),
                json!({"name": "get_time", "arguments": "{}"}),
            ],
        ),
    ] {
        let addr = start(script);
        let body = |stream| common::unwatched(tool_body(tools(), stream));
        let r = post(addr, "/v1/chat/completions", &body(false));
        assert_eq!(r.status, 200, "{}", r.body);
        let v = r.json();
        let c = &v["choices"][0];
        assert_eq!(c["finish_reason"], "tool_calls", "{v}");
        let m = &c["message"];
        assert_eq!(m["content"], content, "{v}");
        if reasoning.is_empty() {
            assert!(
                m["reasoning_content"].as_str().is_none_or(str::is_empty),
                "{v}"
            );
        } else {
            assert_eq!(m["reasoning_content"], reasoning, "{v}");
        }
        let calls: Vec<Value> = m["tool_calls"]
            .as_array()
            .expect("tool_calls")
            .iter()
            .map(|tc| tc["function"].clone())
            .collect();
        assert_eq!(calls, want, "{v}");
        for tc in m["tool_calls"].as_array().expect("tool_calls") {
            assert_eq!(tc["type"], "function", "{v}");
            assert!(
                tc["id"].as_str().is_some_and(|i| i.starts_with("call_")),
                "{v}"
            );
        }
        let r = post(addr, "/v1/chat/completions", &body(true));
        assert_eq!(r.status, 200, "{}", r.body);
        let (finish, folded) = fold_stream(&r.body).expect("no error event");
        assert_eq!(finish, "tool_calls");
        assert_eq!(folded["content"], content, "streamed == non-streamed");
        assert_eq!(
            folded["reasoning_content"], reasoning,
            "streamed == non-streamed"
        );
        assert_eq!(folded["calls"], json!(want), "streamed == non-streamed");
    }
}

/// `/v1/messages` answers the same generation with a `tool_use` block and `stop_reason` `tool_use`, the arguments an
/// object.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_messages_tool_use() {
    let addr = start(ONE_CALL);
    let b = json!({
        "model": "m",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "weather?"}],
        "temperature": 0,
        "tools": [
            {"name": "get_weather", "description": "",
             "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}}},
            {"name": "note", "description": "",
             "input_schema": {"type": "object", "properties": {"tags": {"type": "array"}}}},
        ],
    });
    let r = post(addr, "/v1/messages", &b);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
    let blocks = v["content"].as_array().expect("content blocks");
    let last = blocks.last().expect("a block");
    assert_eq!(last["type"], "tool_use", "{v}");
    assert_eq!(last["name"], "get_weather", "{v}");
    assert_eq!(last["input"], json!({"location": "Seoul"}), "{v}");
    let text = blocks
        .iter()
        .find(|b| b["type"] == "text")
        .expect("the text before the call");
    assert_eq!(text["text"], "Let me check.", "{v}");
}

/// `tool_choice` `none` reads no call: the request names tools and the reply, the call markup in it, is the answer
/// as the model wrote it. Its reasoning is still split out, and the finish is `stop`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_tool_choice_none_reads_no_call() {
    let addr = start(ONE_CALL);
    for stream in [false, true] {
        let mut body = tool_body(tools(), stream);
        body["tool_choice"] = json!("none");
        let r = post(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 200, "{}", r.body);
        let want = format!("Let me check.{}", spelled(WEATHER));
        if stream {
            let events = r.events();
            assert!(
                !events.iter().any(|e| e.contains("tool_calls")),
                "{}",
                r.body
            );
            let text: String = events
                .iter()
                .filter(|e| *e != "[DONE]")
                .filter_map(|e| serde_json::from_str::<Value>(e).ok())
                .filter_map(|v| {
                    v["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(str::to_owned)
                })
                .collect();
            assert_eq!(text, want, "{}", r.body);
        } else {
            let v = r.json();
            let c = &v["choices"][0];
            assert_eq!(c["finish_reason"], "stop", "{v}");
            assert!(c["message"].get("tool_calls").is_none(), "{v}");
            assert_eq!(c["message"]["content"], want, "{v}");
            assert_eq!(
                c["message"]["reasoning_content"], "Need the weather.",
                "{v}"
            );
        }
    }
}

/// Markup that does not parse is the request's named error: a 500 without a stream, an error event that ends a
/// stream (no `[DONE]`), for a malformed call and for one the generation leaves open.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_malformed_call_is_an_api_error() {
    for (script, want) in [
        (
            r#"<ctrl2><ctrl3>{"name":"f","arguments":3}<ctrl4>"#,
            "tool-call markup: tool call 0 (f) carries no arguments object: \"3\"",
        ),
        (
            r#"<ctrl2>Calling.<ctrl3>{"name":"f""#,
            "tool-call markup: tool call 0 is not closed by <ctrl4>",
        ),
    ] {
        common::check_api_error(
            start(script),
            |stream| common::unwatched(tool_body(tools(), stream)),
            want,
            fold_stream,
        );
    }
}

/// The template's chat caps say the server takes tools: a request with `tools` is accepted (it was a 501), a call and
/// its result reach the model, and two calls do.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_caps_say_tools_are_served() {
    let addr = start("<ctrl2>Hi.");
    let r = common::get(addr, "/props");
    assert_eq!(r.status, 200, "{}", r.body);
    let caps = r.json()["chat_template_caps"].clone();
    for key in [
        "supports_tools",
        "supports_tool_calls",
        "supports_parallel_tool_calls",
        "supports_system_role",
    ] {
        assert_eq!(caps[key], true, "{key}: {caps}");
    }
}

/// A call and its result in the next request: the call the server returned goes back in the history with its id and
/// the tool message answering that id, and the template writes the call (compact, back to back) and the result as a
/// `CodeExecutor` turn after it, in the order of the calls. Two calls with their results in the reverse order are
/// written in the calls' order.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_a_call_and_its_result_go_back_through_the_template() {
    let addr = start(TWO_CALLS);
    let r = post(
        addr,
        "/v1/chat/completions",
        &common::unwatched(tool_body(tools(), false)),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let first = r.json()["choices"][0]["message"].clone();
    let calls = first["tool_calls"].as_array().expect("calls").clone();
    assert_eq!(calls.len(), 2, "{first}");
    let (id_a, id_b) = (calls[0]["id"].clone(), calls[1]["id"].clone());
    assert_ne!(id_a, id_b, "{first}");
    let history = json!([
        {"role": "user", "content": "weather and time?"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": id_b, "content": "12:00"},
        {"role": "tool", "tool_call_id": id_a, "content": "sunny"},
    ]);
    let r = post(
        addr,
        "/apply-template",
        &json!({"messages": history, "tools": tools()}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let prompt = r.json()["prompt"].as_str().expect("a prompt").to_owned();
    let want = format!(
        "User<ctrl0>weather and time?<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>{}{}<ctrl100>\
         \nCodeExecutor<ctrl0>sunny<ctrl100>\nCodeExecutor<ctrl0>12:00<ctrl100>\nAssistant<ctrl0><ctrl1>",
        spelled(WEATHER),
        spelled(TIME)
    );
    assert!(
        prompt.ends_with(&want),
        "{prompt:?}\n  want the end {want:?}"
    );
}

/// `value` as every program writes a JSON object (`constrain/schema.rs`): compact, with one space after `:` and `,`.
fn spaced(value: &Value) -> String {
    match value {
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", json!(k), spaced(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// A forced call: `tool_choice` `required` or a named function answers one call of the listed tools, written in
/// Ergo's markup and read back by its parser, whatever the rows favour (the scripted engine's rows tie at every
/// choice, so the lowest id decides: `get_weather`, `celsius`, `1`, `false`). With thinking on the program starts at
/// the model's own close of the span (the script is that close); with thinking off the prompt closed it and the
/// program starts at once.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_a_forced_call_is_served() {
    let forced = json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"type": "integer", "enum": [1, 2, 3]}},
            "required": ["unit", "days"]}}},
        {"type": "function", "function": {"name": "set_flag", "parameters": {
            "type": "object", "properties": {"on": {"type": "boolean"}},
            "required": ["on"]}}},
    ]);
    let weather = json!({"unit": "celsius", "days": 1});
    for (script, thinking) in [("<ctrl2>", true), ("", false)] {
        let addr = start(script);
        for (choice, name, args) in [
            (json!("required"), "get_weather", weather.clone()),
            (
                json!({"type": "function", "function": {"name": "set_flag"}}),
                "set_flag",
                json!({"on": false}),
            ),
        ] {
            for stream in [false, true] {
                let mut body = json!({
                    "messages": [{"role": "user", "content": "go"}],
                    "tools": forced, "tool_choice": choice, "stream": stream,
                    "max_tokens": 600,
                });
                if !thinking {
                    body["chat_template_kwargs"] = json!({"enable_thinking": false});
                }
                let r = post(addr, "/v1/chat/completions", &body);
                let label = format!("thinking {thinking} {name} stream={stream}");
                assert_eq!(r.status, 200, "{label}: {}", r.body);
                let (finish, call) = if stream {
                    let (finish, m) = fold_stream(&r.body).expect("no error event");
                    assert_eq!(m["calls"].as_array().map(Vec::len), Some(1), "{label}: {m}");
                    (finish, m["calls"][0].clone())
                } else {
                    let v = r.json();
                    let c = &v["choices"][0];
                    assert_eq!(
                        c["message"]["tool_calls"].as_array().map(Vec::len),
                        Some(1),
                        "{label}: {v}"
                    );
                    (
                        c["finish_reason"].clone(),
                        c["message"]["tool_calls"][0]["function"].clone(),
                    )
                };
                assert_eq!(finish, "tool_calls", "{label}");
                assert_eq!(call["name"], name, "{label}: {call}");
                let got: Value = serde_json::from_str(call["arguments"].as_str().expect("text"))
                    .expect("JSON arguments");
                assert_eq!(got, args, "{label}");
                if !stream {
                    // The text the program wrote, token by token: Ergo's own spelling of a call, the wrapper
                    // as the template writes it (compact), the arguments as every program writes its object.
                    body["logprobs"] = json!(true);
                    body["top_logprobs"] = json!(1);
                    let v = post(addr, "/v1/chat/completions", &body).json();
                    let written: String = v["choices"][0]["logprobs"]["content"]
                        .as_array()
                        .expect("the written tokens")
                        .iter()
                        .map(|t| t["token"].as_str().expect("token text"))
                        .collect();
                    let want = format!(
                        "{CALL_OPEN}{{\"name\":\"{name}\",\"arguments\":{}}}{CALL_CLOSE}",
                        spaced(&args)
                    );
                    assert!(
                        written.ends_with(&want),
                        "{label}: {written:?} want the end {want:?}"
                    );
                }
            }
        }
    }
}

/// `tool_choice` auto on tools the structured-output subset compiles arms a watch: the reply is free until the model
/// writes `<ctrl3>`, and the call after it is held to the tool's schema (the markup's own spelling is the template's
/// compact wrapper). The scripted reply writes the program's text, so the call reads back as written.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_ergo_an_auto_watch_reads_the_call_it_follows() {
    let script = concat!(
        "<ctrl2>Checking.",
        r#"<ctrl3>{"name":"get_weather","arguments":{"location": "Seoul", "days": 3}}<ctrl4>"#
    );
    let addr = start(script);
    let r = post(addr, "/v1/chat/completions", &tool_body(tools(), false));
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    assert_eq!(c["message"]["content"], "Checking.", "{v}");
    let f = &c["message"]["tool_calls"][0]["function"];
    assert_eq!(f["name"], "get_weather", "{v}");
    assert_eq!(f["arguments"], r#"{"location":"Seoul","days":3}"#, "{v}");
}

/// A server on a template of another family still answers its own: the Qwen3 template with tools is Hermes', and the
/// Ergo scan reads nothing there (a template start is one format).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_another_template_keeps_its_own_markup() {
    let addr = start_templated(
        Box::new(ScriptedEngine::new(
            4096,
            "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>",
        )),
        QWEN3,
    );
    let r = post(
        addr,
        "/v1/chat/completions",
        &common::unwatched(tool_body(tools(), false)),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_time",
        "{v}"
    );
}
