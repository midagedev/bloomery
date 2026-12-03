//! What the served chat template takes, in the keys llama-server clients read from `/props`'
//! `chat_template_caps` (`common/jinja/caps.h`'s `supports_tools`, `supports_tool_calls`,
//! `supports_parallel_tool_calls` and `supports_system_role`; `/props` there is
//! `tools/server/server-context.cpp`). One owner computes them once when the server binds, and
//! `/props` and `/api/show`'s `capabilities` both read that answer.
//!
//! llama-server reads each key from what its template touches while it runs probe conversations
//! through it. This engine renders the same probe conversations and reads the text instead, and
//! a key is `true` only for a fact that holds: a request the server accepts, a markup it parses,
//! or a conversation the template renders. A probe that does not render is `false`, never a
//! guess. The keys llama-server reports about the template's content shapes and its reasoning
//! (`supports_string_content`, `supports_typed_content`, `supports_object_arguments`,
//! `supports_preserve_reasoning`, `supports_reasoning_effort`) are not reported: the server does
//! not decide them the way those keys mean them, and `/props`' `thinking_off` states the
//! reasoning knob.

use jinja::ChatTemplate;
use serde_json::{Map, Value, json};

use crate::dsml::ToolFormat;

/// The function names, argument and texts the probe conversations carry: each shows up in the
/// render only where the template wrote the part of the conversation that holds it.
const SYSTEM_TEXT: &str = "caps-probe-system-text";
const CALL_A: &str = "caps_probe_call_a";
const CALL_B: &str = "caps_probe_call_b";
const KEY: &str = "caps_probe_key";
const VALUE_A: &str = "caps-probe-value-a";
const VALUE_B: &str = "caps-probe-value-b";
const RESULT: &str = "caps-probe-result";

/// What the chat template takes, decided once ([`TemplateCaps::probe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TemplateCaps {
    tools: bool,
    tool_calls: bool,
    parallel_tool_calls: bool,
    system_role: bool,
}

impl TemplateCaps {
    /// Reads the caps from `t`'s renders and from the markup the server parses of it
    /// (`format`, [`ToolFormat::of_chat_template`]). `object_arguments` is whether the template
    /// takes a call's arguments as an object ([`crate::api`]'s probe): the probe conversations
    /// carry them as the server hands them to the template.
    ///
    /// - `supports_tools`: a request with `tools` is accepted and the calls in its output are
    ///   parsed, which every markup the server reads gives and a template with none does not (that
    ///   request is a 501).
    /// - `supports_tool_calls`: an assistant message with `tool_calls` and the `tool` message that
    ///   answers it reach the model, the template rendering the call's name and argument and the
    ///   result.
    /// - `supports_parallel_tool_calls`: the server takes tools, and an assistant message with two
    ///   calls reaches the model with both. Every markup the server parses is read for any number
    ///   of calls in one output.
    /// - `supports_system_role`: a system message's text reaches the model.
    #[must_use]
    pub(crate) fn probe(t: &ChatTemplate, format: ToolFormat, object_arguments: bool) -> Self {
        let tools = format != ToolFormat::Unparsed;
        let call = |name: &str, value: &str, id: &str| {
            let arguments = json!({ KEY: value });
            json!({"id": id, "type": "function", "function": {
                "name": name,
                "arguments": if object_arguments { arguments } else { Value::String(arguments.to_string()) },
            }})
        };
        let result = |name: &str, id: &str| json!({"role": "tool", "tool_call_id": id, "name": name, "content": RESULT});
        let history = |calls: Vec<Value>, results: Vec<Value>| {
            let mut messages = vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "assistant", "content": "", "tool_calls": calls}),
            ];
            messages.extend(results);
            messages.push(json!({"role": "assistant", "content": "done"}));
            messages.push(json!({"role": "user", "content": "go on"}));
            render(t, Value::Array(messages))
        };
        let one = history(
            vec![call(CALL_A, VALUE_A, "call_a")],
            vec![result(CALL_A, "call_a")],
        );
        let tool_calls = one
            .as_deref()
            .is_some_and(|r| [CALL_A, VALUE_A, RESULT].iter().all(|n| r.contains(n)));
        let parallel_tool_calls = tools
            && tool_calls
            && history(
                vec![
                    call(CALL_A, VALUE_A, "call_a"),
                    call(CALL_B, VALUE_B, "call_b"),
                ],
                vec![result(CALL_A, "call_a"), result(CALL_B, "call_b")],
            )
            .is_some_and(|r| r.contains(CALL_B) && r.contains(VALUE_B));
        let system_role = render(
            t,
            json!([
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": "hi"},
            ]),
        )
        .is_some_and(|r| r.contains(SYSTEM_TEXT));
        TemplateCaps {
            tools,
            tool_calls,
            parallel_tool_calls,
            system_role,
        }
    }

    /// Whether a request with `tools` is accepted: `/api/show`'s `tools` capability.
    #[must_use]
    pub(crate) fn tools(self) -> bool {
        self.tools
    }

    /// `/props`' `chat_template_caps`.
    #[must_use]
    pub(crate) fn props(self) -> Value {
        json!({
            "supports_tools": self.tools,
            "supports_tool_calls": self.tool_calls,
            "supports_parallel_tool_calls": self.parallel_tool_calls,
            "supports_system_role": self.system_role,
        })
    }
}

/// What `t` renders for `messages` with the two probe functions declared and no generation
/// prompt; `None` when it does not render.
fn render(t: &ChatTemplate, messages: Value) -> Option<String> {
    let mut vars = Map::new();
    vars.insert("messages".into(), messages);
    vars.insert("add_generation_prompt".into(), json!(false));
    vars.insert("bos_token".into(), json!(""));
    vars.insert("eos_token".into(), json!(""));
    vars.insert(
        "tools".into(),
        Value::Array(
            [CALL_A, CALL_B]
                .iter()
                .map(|name| {
                    json!({"type": "function", "function": {
                        "name": name,
                        "parameters": {"type": "object", "properties": {KEY: {"type": "string"}}},
                    }})
                })
                .collect(),
        ),
    );
    t.render(&vars).ok()
}
