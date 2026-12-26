//! A reply that is a JSON document is written where a no-thinking answer is written.
//!
//! What a request generates from is its rendered prompt and whatever its program forces before the
//! first free choice. For a JSON document that start is compared, template by template, with the
//! start of a free reply under a request for no thinking: both are text the model writes after the
//! template's own render of the conversation, so the two are compared past that render (the
//! conversation rendered with no generation prompt), which is the one part a thinking choice may
//! change without moving where the answer starts. On a template whose model opens its own block
//! (Inkling 2) the start is inside the answer block; on a template with a think span the prompt
//! ends with the tail that template writes for no thinking, and the program does not close the span
//! a second time.

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::fixture_templates::FIXTURE_TEMPLATES;
use super::{State, chat_plan, render_chat, testserve};
use crate::constrain::Walk;
use crate::inkling::ANSWER;
use crate::reasoning::{ResponseTags, ThinkEntry, ThinkTags};

const INKLING: &str = include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja");
const INKLING_SMALL: &str = include_str!("../tests/fixtures/inkling2-small-chat-template.jinja");

/// The tags of the span a template's seat serves it on. A template the format table names reads
/// them from there, as a seat does; the others spell their own, as their seats do.
fn tags_of(name: &str, source: &str) -> ThinkTags {
    match name {
        "hy4" => ThinkTags {
            open: "<think:6124c78e>",
            close: "</think:6124c78e>",
            response: None,
        },
        "solar" => ThinkTags::SOLAR,
        "mistral-large4" => ThinkTags {
            open: "[THINK]",
            close: "[/THINK]",
            response: None,
        },
        _ => match ::models::ReasoningFormat::of_template(source) {
            Some(f) => {
                let (open, close) = f.think();
                ThinkTags {
                    open,
                    close,
                    response: f
                        .response()
                        .map(|(open, close)| ResponseTags { open, close }),
                }
            }
            None => ThinkTags::THINK,
        },
    }
}

/// A server on `source` whose seat names `tags`; only its state is read. The V4.1 seat runs its
/// request preparation (its default is the thinking mode the official encoding writes), so a V4.1
/// template does here.
fn state_of(name: &str, source: &str, tags: ThinkTags) -> Arc<State> {
    let config = super::ServerConfig {
        chat_template: source.to_owned(),
        chat_preparation: name.starts_with("v41").then_some(crate::v41::prepare),
        ..testserve::mock_config()
    };
    let server = super::Server::bind(
        "127.0.0.1:0",
        Box::new(crate::MockEngine::new(4096)),
        config,
    )
    .expect("bind")
    .with_think_tags(tags);
    let (state, _ended) = server.start().expect("start");
    state
}

fn object(body: &Value) -> &Map<String, Value> {
    body.as_object().expect("an object")
}

/// The prompt a request is rendered to and what its program forces before the document: nothing
/// for a request with no program, a think span's close where the program ends an open one, and
/// for a `json_object` the document's own first bytes, which are cut (the document is not the
/// start).
fn start(state: &State, body: &Value) -> Result<String, String> {
    let plan = chat_plan(state, object(body), None).map_err(|e| e.message)?;
    let mut text = plan.prompt.as_str().expect("a text prompt").to_owned();
    if let Some(c) = &plan.p.constraint {
        let open = plan.p.think_entry == ThinkEntry::Open;
        let ids = Walk::new(c, open).forced_run(64).expect("a forced run");
        let forced = state.tok.decode(&ids);
        text.push_str(forced.split('{').next().unwrap_or_default());
    }
    Ok(text)
}

/// The conversation of `body` rendered with no generation prompt.
fn bare(state: &State, body: &Value) -> String {
    let mut b = body.clone();
    b["add_generation_prompt"] = json!(false);
    render_chat(state, object(&b))
        .unwrap_or_else(|e| panic!("{}", e.message))
        .text
}

/// What the model is left to write after the conversation: the start of `body` past its bare
/// render. A start that does not continue the bare render is named, not compared.
fn past_render(state: &State, body: &Value) -> Result<String, String> {
    let text = start(state, body)?;
    let head = bare(state, body);
    text.strip_prefix(&head)
        .map(str::to_owned)
        .ok_or_else(|| format!("does not continue the conversation's render: {text:?}"))
}

/// Whether text that ends in `tail` leaves the model inside a span it opened.
fn thinks(tail: &str, tags: ThinkTags) -> bool {
    match (tail.rfind(tags.open), tail.rfind(tags.close)) {
        (Some(_), None) => true,
        (Some(o), Some(c)) => o > c,
        _ => false,
    }
}

fn schema() -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "boolean"}}})
}

fn json_object() -> Value {
    json!({"type": "json_object"})
}

fn chat(extra: Value) -> Value {
    let mut b = json!({"messages": [{"role": "user", "content": "hi"}]});
    b.as_object_mut()
        .expect("an object")
        .extend(extra.as_object().expect("an object").clone());
    b
}

/// What a template's JSON requests are expected to do, found by the template's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// The JSON request starts where the free request for no thinking does, whatever the
    /// thinking choice.
    Same,
    /// The template has no way to ask for no thinking that closes its span (an effort switch
    /// that leaves it open): the program ends the span itself, so only that the document is
    /// written outside a span can hold.
    Open,
}

/// The expectation of every template this table covers: the fixtures of the shared list, then
/// those the list does not hold. A fixture missing here fails by name.
fn class_of(name: &str) -> Class {
    match name {
        "inkling2-mini"
        | "inkling2-small"
        | "v41"
        | "v41-spaced"
        | "musespark"
        | "mistral-large4"
        | "minimaxm31"
        | "qwen3-instruct-2507"
        | "qwen3coder"
        | "qwen3"
        | "qwen36"
        | "qwen38"
        | "nemotron"
        | "nemotron-bolt"
        | "nemotron-super"
        | "mimo"
        | "ergo"
        | "hy4"
        | "solar"
        | "ling33"
        | "mock" => Class::Same,
        "glm5" | "glm54" => Class::Open,
        other => panic!("no expectation for the fixture template {other}: add it to class_of"),
    }
}

/// The templates the shared fixture list does not hold, by name and source.
fn others() -> Vec<(&'static str, &'static str)> {
    vec![
        ("inkling2-mini", INKLING),
        ("inkling2-small", INKLING_SMALL),
        (
            "musespark",
            include_str!("../tests/fixtures/musespark-chat-template.jinja"),
        ),
        (
            "mistral-large4",
            include_str!("../tests/fixtures/mistral-large4-chat-template.jinja"),
        ),
        (
            "hy4",
            include_str!("../tests/fixtures/hy4-chat-template.jinja"),
        ),
        (
            "glm54",
            include_str!("../../jinja/tests/fixtures/glm54-chat-template.jinja"),
        ),
        (
            "ling33",
            include_str!("../../jinja/tests/fixtures/ling33-chat-template.jinja"),
        ),
        (
            "minimaxm31",
            include_str!("../tests/fixtures/minimaxm31-chat-template.jinja"),
        ),
        (
            "solar",
            include_str!("../tests/fixtures/solar-chat-template.jinja"),
        ),
        (
            "qwen3-instruct-2507",
            include_str!("../tests/fixtures/qwen3-instruct-2507-chat-template.jinja"),
        ),
        (
            "qwen3coder",
            include_str!("../tests/fixtures/qwen3coder-chat-template.jinja"),
        ),
        (
            "mimo",
            include_str!("../tests/fixtures/mimo-chat-template.jinja"),
        ),
        (
            "ergo",
            include_str!("../tests/fixtures/ergo-chat-template.jinja"),
        ),
        (
            "v41-spaced",
            include_str!("../tests/fixtures/v41-dsml-spaced-chat-template.jinja"),
        ),
        ("mock", testserve::TEMPLATE),
    ]
}

fn every_template() -> impl Iterator<Item = (&'static str, &'static str)> {
    FIXTURE_TEMPLATES.iter().copied().chain(others())
}

/// The thinking choices a JSON request is sent with, by label: the template's own, no thinking,
/// a high effort, and the switch spelled in the kwargs both ways.
fn thinking_choices() -> Vec<(&'static str, Value)> {
    vec![
        ("default", json!({})),
        ("no thinking", json!({"reasoning_effort": "none"})),
        ("high effort", json!({"reasoning_effort": "high"})),
        (
            "kwargs on",
            json!({"chat_template_kwargs": {"enable_thinking": true}}),
        ),
        (
            "kwargs off",
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
        ),
    ]
}

/// Where each JSON request of a template starts, past the render, beside the free request for no
/// thinking: `(label, start)` rows, the first being the free one. The JSON rows are a schema and
/// an object, each on every thinking choice, and a schema beside tools the model may call.
fn rows(state: &State) -> Vec<(String, Result<String, String>)> {
    let mut out = vec![(
        "free, no thinking".to_owned(),
        past_render(state, &chat(json!({"reasoning_effort": "none"}))),
    )];
    for (kind, format) in [("schema", schema()), ("object", json_object())] {
        for (think, extra) in thinking_choices() {
            let mut body = chat(extra);
            body["response_format"] = format.clone();
            out.push((format!("{kind}, {think}"), past_render(state, &body)));
        }
    }
    // beside tools: only on a template whose tool calls the server reads (any other refuses tools
    // by name, with or without a JSON reply)
    let mut body = chat(json!({"tools": tools(), "tool_choice": "auto"}));
    if chat_plan(state, object(&body), None).is_ok() {
        body["response_format"] = schema();
        out.push(("schema, tools, auto".to_owned(), past_render(state, &body)));
    }
    out
}

/// A tool the model may call beside a JSON reply.
fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
}

/// Where the JSON requests of the templates in `class` start, against the free request for no
/// thinking: every mismatch, one line each, or empty.
fn mismatches(class: Class) -> Vec<String> {
    let mut out = Vec::new();
    for (name, source) in every_template() {
        if class_of(name) != class {
            continue;
        }
        let state = state_of(name, source, tags_of(name, source));
        let rows = rows(&state);
        let free = rows[0].1.clone().unwrap_or_else(|e| panic!("{name}: {e}"));
        for (label, tail) in &rows[1..] {
            let tail = tail
                .clone()
                .unwrap_or_else(|e| panic!("{name} {label}: {e}"));
            if tail != free {
                out.push(format!(
                    "{name}, {label}: starts {tail:?}, the free reply for no thinking {free:?}"
                ));
            }
        }
    }
    out
}

/// A JSON document starts where a free no-thinking reply does, on every template whose
/// thinking switch can be asked to close the span (or that has no span): a `json_schema` and a
/// `json_object` request, on every thinking choice, alone or beside tools, generate from the text
/// a request for no thinking generates from, past the conversation's render: the template's own
/// spelling of its empty span, with no second close of it forced by the program (a Qwen3 or MiMo
/// template writes no span at its default choice, so the document would start with none; a
/// Qwen3.6 one leaves it open, so the program would close it with a newline fewer than the
/// template does). On Inkling 2 that is inside the answer block, which the template does not open
/// and the server appends. Mutants: a document that keeps the template's own generation prompt
/// (`Ending::NoThinking` read as `Ending::Own`) leaves the Qwen3, MiMo and Qwen3.6 rows red; a tail
/// cut by a newline leaves every template whose tail ends in one red; the Inkling rule read as
/// "a document starts at once" (no opener) leaves the Inkling rows with an empty start where the
/// free ones have the block's two special tokens.
#[test]
fn a_json_document_starts_where_a_no_thinking_answer_starts() {
    let red = mismatches(Class::Same);
    assert!(red.is_empty(), "{}", red.join("\n"));
    // a fixture the table does not name fails by name
    for (name, _) in every_template() {
        class_of(name);
    }
}

/// A template whose effort switch leaves the span open (GLM's `Low`) has no request for no
/// thinking to start a document from: the program closes the span, and the document is
/// written outside it on every thinking choice.
#[test]
fn a_json_document_on_a_template_that_cannot_close_its_span_is_written_outside_it() {
    for (name, source) in every_template() {
        if class_of(name) != Class::Open {
            continue;
        }
        let tags = tags_of(name, source);
        let state = state_of(name, source, tags);
        for extra in [
            json!({}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "high"}),
        ] {
            let mut body = chat(extra.clone());
            body["response_format"] = schema();
            let tail = past_render(&state, &body).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!thinks(&tail, tags), "{name} {extra}: starts {tail:?}");
        }
    }
}

/// A request that asks for thinking with a JSON reply still does not think: the document is
/// written outside any span on every template, whatever the effort. Mutant: a document that
/// leaves the span the template opened (no close forced, no opener) is inside it.
#[test]
fn a_json_document_with_thinking_asked_for_does_not_think() {
    for (name, source) in every_template() {
        let tags = tags_of(name, source);
        let state = state_of(name, source, tags);
        for format in [schema(), json_object()] {
            let mut body = chat(json!({"reasoning_effort": "high"}));
            body["response_format"] = format;
            let tail = past_render(&state, &body).unwrap_or_else(|e| panic!("{name}: {e}"));
            if name.starts_with("inkling2") {
                assert_eq!(tail, ANSWER, "{name}");
            } else {
                assert!(!thinks(&tail, tags), "{name}: starts {tail:?}");
            }
        }
    }
}

/// On Inkling 2 a JSON reply's prompt ends in the answer block whatever else the request says
/// about thinking, and only a request that asks for no generation prompt, or for a forced call,
/// ends elsewhere: a `json_schema` or `json_object` request with the template's choice, no
/// thinking, a high effort or the switch spelled in the kwargs; one beside tools with
/// `tool_choice: "auto"` (its program is the whole reply, so no call opens in the block); with
/// `tool_choice: "none"`. A forced call (`required` or a named function) writes its own header,
/// and a request with no JSON format and the template's own thinking choice ends where the
/// template ends. Mutants: the opener left to the thinking choice (a request with the default
/// choice has none); one given to every request that has a program (a forced call has it).
#[test]
fn an_inkling_json_reply_ends_its_prompt_in_the_answer_block() {
    let tools = tools();
    for (key, source) in [("mini", INKLING), ("small", INKLING_SMALL)] {
        let state = state_of("inkling2", source, ThinkTags::THINK);
        let ends = |extra: Value| -> bool {
            let b = chat(extra.clone());
            let plan = chat_plan(&state, object(&b), None)
                .unwrap_or_else(|e| panic!("{key} {extra}: {}", e.message));
            plan.prompt.as_str().expect("text").ends_with(ANSWER)
        };
        for format in [schema(), json_object()] {
            for think in [
                json!({}),
                json!({"reasoning_effort": "none"}),
                json!({"reasoning_effort": "high"}),
                json!({"reasoning_effort": "max"}),
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
                json!({"chat_template_kwargs": {"enable_thinking": true}}),
                json!({"enable_thinking": false}),
            ] {
                let mut extra = think.clone();
                extra["response_format"] = format.clone();
                assert!(ends(extra.clone()), "{key} {extra}");
                // beside tools the model is free to call: the document is the whole reply
                extra["tools"] = tools.clone();
                extra["tool_choice"] = json!("auto");
                assert!(ends(extra.clone()), "{key} {extra}: tools, auto");
                extra["tool_choice"] = json!("none");
                assert!(ends(extra.clone()), "{key} {extra}: tools, none");
                // no generation prompt: the render is the template's, with nothing appended
                extra["add_generation_prompt"] = json!(false);
                assert!(!ends(extra.clone()), "{key} {extra}: no generation prompt");
            }
        }
        // a forced call writes its own header
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ] {
            assert!(
                !ends(json!({"tools": tools, "tool_choice": choice})),
                "{key} {choice}"
            );
        }
        // a free reply with the template's own choice ends where the template ends
        assert!(!ends(json!({})), "{key}: a free reply");
        assert!(ends(json!({"reasoning_effort": "none"})), "{key}");
    }
}

/// A template that always thinks: no switch and no effort word, its generation prompt leaves the
/// span open.
const ALWAYS_THINKS: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";

/// A template that always thinks has no request for no thinking to start a document from
/// (`"none"` is a 400 there), so a JSON reply keeps the template's own generation prompt, the span
/// open, and the program closes it: the document is written outside the span on every effort the
/// request names. Mutant: the tail of a request for no thinking asked of every template (not only
/// of those that can be asked) is that 400 on a JSON request.
#[test]
fn a_json_document_on_a_template_that_always_thinks_is_written_outside_its_span() {
    let tags = ThinkTags::THINK;
    let state = state_of("always-thinks", ALWAYS_THINKS, tags);
    assert_eq!(
        state.thinking_off.word(),
        "fixed",
        "the premise: the template always thinks"
    );
    for extra in [json!({}), json!({"reasoning_effort": "high"})] {
        let mut body = chat(extra.clone());
        body["response_format"] = schema();
        let tail = past_render(&state, &body).unwrap_or_else(|e| panic!("{extra}: {e}"));
        assert!(!thinks(&tail, tags), "{extra}: starts {tail:?}");
        assert!(
            tail.starts_with("<|im_start|>assistant\n<think>\n"),
            "{extra}: the template's own generation prompt stays: {tail:?}"
        );
    }
}
