//! Which chat templates read a message's text parts as the list the request sent, and which family's
//! request preparation a template is served with.
//!
//! Mistral 5's template writes a message's text chunks one after another with nothing between them
//! (mistral-common concatenates them), so it takes the parts as the list ([`keeps_typed_content`]). A
//! template that reads one text takes the parts joined by a newline ([`content_text`]), as every
//! family did before Mistral 5's row: Mistral Large 4's template carries the same two markers
//! (`[MODEL_SETTINGS]`, `[IMG]`) the first reading of the rule looked for, and its prompts are those
//! of the base commit.

use std::sync::Arc;

use serde_json::{Value, json};

use super::{State, keeps_typed_content, render_chat, testserve};
use crate::ChatPreparation;

const LARGE4: &str = include_str!("../tests/fixtures/mistral-large4-chat-template.jinja");
const INKLING: &str = include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja");

/// A server on `source` with the seat's `preparation`; only its state is read.
fn state_of(source: &str, preparation: Option<ChatPreparation>) -> Arc<State> {
    let config = super::ServerConfig {
        chat_template: source.to_owned(),
        chat_preparation: preparation,
        ..testserve::mock_config()
    };
    let server = super::Server::bind(
        "127.0.0.1:0",
        Box::new(crate::MockEngine::new(4096)),
        config,
    )
    .expect("bind");
    let (state, _ended) = server.start().expect("start");
    state
}

/// The prompt `body` renders to.
fn prompt(state: &State, body: &Value) -> String {
    let body = body.as_object().expect("an object");
    render_chat(state, body)
        .unwrap_or_else(|e| panic!("{}", e.message))
        .text
}

/// A system and a user message, each content the two texts as parts (`typed`) or as one string `joiner` puts
/// between them.
fn chat(typed: bool, joiner: &str) -> Value {
    let content = |a: &str, b: &str| -> Value {
        if typed {
            json!([{"type": "text", "text": a}, {"type": "text", "text": b}])
        } else {
            json!(format!("{a}{joiner}{b}"))
        }
    };
    json!({"messages": [
        {"role": "system", "content": content("Part one. ", "Part two.")},
        {"role": "user", "content": content("Look: ", "this.")},
    ]})
}

/// Mistral Large 4's template has both markers the first reading of the typed-content rule keyed on, so
/// that reading sent its text parts to the template as blocks and its prompts changed (`"a\nb"` became
/// `"ab"`). They are the base commit's prompts: the parts joined by a newline, the same render as the
/// request that sent the joined text.
///
/// FAIL-first (2026-12-18, Spark): with the marker rule (`[MODEL_SETTINGS]` and `[IMG]`) this is red, the
/// parts rendered with nothing between them.
#[test]
fn mistral_large_4_keeps_its_text_parts_joined_by_a_newline() {
    assert!(
        LARGE4.contains("[MODEL_SETTINGS]") && LARGE4.contains("[IMG]"),
        "the premise: Large 4's template holds both markers"
    );
    let state = state_of(LARGE4, None);
    let got = prompt(&state, &chat(true, ""));
    assert_eq!(got, prompt(&state, &chat(false, "\n")), "the base render");
    assert!(
        got.contains("Part one. \nPart two.") && got.contains("Look: \nthis."),
        "the parts are joined by a newline: {got}"
    );
    assert!(
        !state.typed_content,
        "Large 4's template reads one text a message"
    );
}

/// Mistral 5's template takes a message's text parts as chunks: nothing is written between them, so the
/// request that sent the parts renders as the one that sent their concatenation (the reference ids of the
/// same chat, `system-parts-and-user-parts`, are `tests/mistral5.rs`'s).
///
/// FAIL-first (2026-12-18, Spark): with the row's branch of the rule removed the parts are joined by a
/// newline and this is red.
#[test]
fn mistral_5_writes_its_text_parts_as_chunks() {
    let state = state_of(::models::mistral5::CHAT_TEMPLATE, None);
    assert!(state.typed_content);
    let got = prompt(&state, &chat(true, ""));
    assert_eq!(got, prompt(&state, &chat(false, "")), "chunks, no joiner");
    assert!(got.contains("Part one. Part two."), "{got}");
}

/// Inkling 2's rule is unchanged, and a template that is not Mistral 5's row's own reads one text, whatever
/// markers it holds: a client's own Mistral 5 template (any other bytes) is its author's to read.
#[test]
fn only_inkling_and_the_mistral_5_row_keep_typed_content() {
    use ::models::mistral5::CHAT_TEMPLATE;
    assert!(keeps_typed_content(INKLING));
    assert!(keeps_typed_content(CHAT_TEMPLATE));
    assert!(!keeps_typed_content(LARGE4));
    assert!(!keeps_typed_content(&format!("{CHAT_TEMPLATE}\n")));
}

/// The row's template is served with its preparation whether or not the seat names it: the schema of a
/// `response_format` reaches the template's `[MODEL_SETTINGS]` block, where the model was trained to read
/// it. Another template with no preparation gets none.
///
/// FAIL-first (2026-12-18, Spark): with no default preparation the schema never reaches the template and
/// this is red.
#[test]
fn the_mistral_5_template_defaults_to_its_preparation() {
    let ask = json!({
        "messages": [{"role": "user", "content": "Make up a person."}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": {
            "type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]}}},
    });
    let named = prompt(
        &state_of(
            ::models::mistral5::CHAT_TEMPLATE,
            Some(crate::mistral5::prepare),
        ),
        &ask,
    );
    assert!(
        named.contains("\"json_schema\""),
        "the settings carry the schema: {named}"
    );
    let unnamed = state_of(::models::mistral5::CHAT_TEMPLATE, None);
    assert!(unnamed.preparation.is_some());
    assert_eq!(
        prompt(&unnamed, &ask),
        named,
        "the default is the named one"
    );
    assert!(state_of(LARGE4, None).preparation.is_none());
}

/// An assistant turn with no text and no tool call is the template's own refusal, which the server carries as a 400
/// naming it: the template is mistral-common's (`models::mistral5::CHAT_TEMPLATE`), whose message validation has no
/// such turn, and the server renders no other prompt than the one the model was trained on (a turn dropped or sent
/// as another text would be a prompt nothing wrote). A tool call with no text, and a text with no call, are turns.
///
/// FAIL-first (2026-12-18, Spark): with the template's refusal removed the first loop does not refuse and is red.
#[test]
fn mistral_5_refuses_an_empty_assistant_turn_with_the_templates_own_words() {
    let state = state_of(::models::mistral5::CHAT_TEMPLATE, None);
    let chat = |assistant: Value| {
        json!({"messages": [
            {"role": "user", "content": "Run it."},
            assistant,
            {"role": "user", "content": "Go on."},
        ]})
    };
    for empty in [
        json!({"role": "assistant", "content": ""}),
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant", "content": []}),
    ] {
        let body = chat(empty.clone());
        let err = render_chat(&state, body.as_object().expect("an object"))
            .err()
            .unwrap_or_else(|| panic!("{empty} rendered"));
        assert_eq!(err.code, 400, "{empty}");
        assert!(
            err.message
                .contains("Assistant message must have a string or a list of chunks"),
            "{empty}: {}",
            err.message
        );
    }
    let text = prompt(
        &state,
        &chat(json!({"role": "assistant", "content": "Done."})),
    );
    assert!(text.contains("Done."), "{text}");
    let call = json!({"role": "assistant", "content": "", "tool_calls": [{
        "id": "call00001", "type": "function",
        "function": {"name": "run", "arguments": "{\"cmd\": \"ls\"}"},
    }]});
    let text = prompt(&state, &chat(call));
    assert!(text.contains("[TOOL_CALLS]run"), "{text}");
}
