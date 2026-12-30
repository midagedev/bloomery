//! Mistral 5's request preparation: what the `v15` chat template
//! (`models::mistral5::CHAT_TEMPLATE`) reads from the request that the other templates do not, or
//! reads in a spelling the OpenAI API does not send.
//!
//! The template writes a JSON reply's schema into the `[MODEL_SETTINGS]` block of the first
//! user turn, the way mistral-common writes `response_format` into the settings it encodes
//! (`{"json_schema": {...}, "reasoning_effort": "high"}`): the model was trained to follow a
//! schema it reads there. The server reads the same field to constrain the reply
//! ([`crate::constrain::Kept::request`]), so the prompt and the program name one schema.
//!
//! The text parts of a message reach the template as the list the request sent
//! (`keeps_typed_content` in `api.rs`): the template concatenates a message's text chunks as the
//! reference does. The tool results of a turn are put in the order of the calls by the template.
//! A tool call's `arguments` string is this preparation's ([`tool_arguments`]).
//!
//! Both belong to the row's own template ([`::models::mistral5::owns_template`]): a server on it
//! takes the typed parts and, when its seat names no preparation, this one
//! ([`default_preparation`]); a seat that does name this one changes nothing.

use serde_json::Value;

use crate::{ChatPreparation, ChatRequest};

/// The preparation a server gives the chat template `source` when its seat names none: Mistral
/// 5's for the row's own template, none for any other. A seat that forgot the registration would
/// otherwise serve the schema-less settings block and compact tool arguments, a prompt the
/// model was not trained on, with nothing failing.
#[must_use]
pub(crate) fn default_preparation(source: &str) -> Option<ChatPreparation> {
    ::models::mistral5::owns_template(source).then_some(prepare)
}

/// Mistral 5's request preparation: the request as mistral-common reads it.
///
/// The request's `response_format`, marked as client text, joins the template's variables; a
/// `null` or absent one adds nothing, and a type the template does not know is the template's own
/// refusal, a 400 that names it. A tool call's arguments that are JSON text become the value they
/// hold ([`tool_arguments`]).
///
/// # Errors
///
/// None today: the signature is [`crate::ChatPreparation`]'s.
pub fn prepare(request: &mut ChatRequest<'_>) -> Result<(), String> {
    tool_arguments(request.messages);
    if let Some(value) = request.body.get("response_format")
        && !value.is_null()
    {
        let mut value = value.clone();
        request.mark(&mut value);
        request.vars.insert("response_format".into(), value);
    }
    Ok(())
}

/// The `arguments` of each tool call that are JSON text, as the JSON value, which the template
/// writes with `tojson`: Python's `json.dumps` spelling (`{"city": "Seoul"}`, a space after each `:`
/// and `,`, non-ASCII text as it is), the one mistral-common writes after parsing the string and
/// the one of the prompts the model was trained on. The template writes a string as it came, so a
/// client that sends compact JSON (`JSON.stringify`) would put a prompt the model did not see in
/// training.
///
/// Left as they are: an empty string, which the template writes as `{}` as mistral-common does;
/// text that is not JSON, which mistral-common writes as a JSON string (`"not json"`) and the
/// template as it came; and JSON text that holds a string, which stays that text. A number is
/// written as it was spelled (`1e3`), where mistral-common writes Python's float (`1000.0`).
fn tool_arguments(messages: &mut [Value]) {
    for message in messages {
        let Some(Value::Array(calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for call in calls {
            let Some(arguments) = call
                .get_mut("function")
                .and_then(|f| f.get_mut("arguments"))
            else {
                continue;
            };
            let parsed = match arguments {
                Value::String(text) => serde_json::from_str::<Value>(text).ok(),
                _ => None,
            };
            if let Some(value) = parsed.filter(|v| !v.is_string()) {
                *arguments = value;
            }
        }
    }
}
