//! Gate: Inkling 2 on the server: its two chat templates render as the reference renders them
//! (`tools/ref/inkling2-chat-render.sh`, llama.cpp PR #32695's jinja engine on the Mini's and the
//! Small's `tokenizer.chat_template`), the reply's blocks parse as `common/parsers/inkling.cpp`
//! reads them, and the server splits a scripted reply into `reasoning_content`, `content` and
//! `tool_calls`. A turn is a list of blocks, each `<|message_model|>` … `<|end_message|>`: a
//! thinking block (`<|content_thinking|>`), a text block (`<|content_text|>`) and, last, one block
//! a call (`NAME<|content_invoke_tool_json|>{"name":NAME,"args":{…}}`).

mod common;

use common::{msg, post, start_templated, tool_call as call};
use serde_json::{Value, json};
use serve::callstream::CallPiece;
use serve::dsml::{ChatParser, MarkupError, Message, ToolFormat, Tools};
use serve::inkling::{ANSWER, InklingError};
use serve::reasoning::ReasoningFormat;
use serve::{ChatTemplate, ScriptedEngine};

const MINI: &str = include_str!("fixtures/inkling2-mini-chat-template.jinja");
const SMALL: &str = include_str!("fixtures/inkling2-small-chat-template.jinja");
const RENDERS: &str = include_str!("fixtures/inkling2-renders.json");

const E: &str = "<|end_message|>";
const H: &str = "<|message_model|>";
const CALL: &str = "special_function<|content_invoke_tool_json|>{\"name\":\"special_function\",\"args\":{\"arg1\":1}}<|end_message|>";
/// What follows a header when the model writes a file's path and its code where the function's
/// name goes, with and without the block's end tag.
const PROSE_BLOCK_OPEN: &str = "FILE: tallybook/budget.py\n```python\nTOTAL = 1\n```\n";
const PROSE_BLOCK: &str = "FILE: tallybook/budget.py\n```python\nTOTAL = 1\n```\n<|end_message|>";

/// `(name, reasoning format, raw output, expected message)`; the first nine are the reference's own
/// cases (`tests/test-chat.cpp`, "Inkling 1 and 2").
fn fixtures() -> Vec<(&'static str, &'static str, ReasoningFormat, String, Message)> {
    use ReasoningFormat::{Deepseek, None as Keep};
    let hello = "Hello, world!\nWhat's up?";
    let think_then_text =
        format!("{H}<|content_thinking|>I'm thinking{E}{H}<|content_text|>{hello}{E}");
    vec![
        (
            "content only",
            "",
            Keep,
            format!("{H}<|content_text|>{hello}{E}"),
            msg("", hello, vec![]),
        ),
        (
            "a thinking block, then a content block",
            "",
            Deepseek,
            think_then_text.clone(),
            msg("I'm thinking", hello, vec![]),
        ),
        (
            "without reasoning extraction the thinking block stays in the content",
            "",
            Keep,
            think_then_text,
            msg(
                "",
                &format!("<|content_thinking|>I'm thinking{E}{hello}"),
                vec![],
            ),
        ),
        (
            "cut inside thinking",
            "",
            Deepseek,
            format!("{H}<|content_thinking|>I was still thinking"),
            msg("I was still thinking", "", vec![]),
        ),
        (
            "cut inside content",
            "",
            Deepseek,
            format!("{H}<|content_thinking|>I'm thinking{E}{H}<|content_text|>Hello, wor"),
            msg("I'm thinking", "Hello, wor", vec![]),
        ),
        (
            "a single call",
            "",
            Keep,
            format!("{H}{CALL}"),
            msg("", "", vec![call(0, "special_function", r#"{"arg1":1}"#)]),
        ),
        (
            "thinking, content, then a call",
            "",
            Deepseek,
            format!(
                "{H}<|content_thinking|>I should call it{E}{H}<|content_text|>On it.{E}{H}{CALL}"
            ),
            msg(
                "I should call it",
                "On it.",
                vec![call(0, "special_function", r#"{"arg1":1}"#)],
            ),
        ),
        (
            "parallel calls, one block each",
            "",
            Keep,
            format!(
                "{H}{CALL}{H}special_function_with_opt<|content_invoke_tool_json|>\
                 {{\"name\":\"special_function_with_opt\",\"args\":{{\"arg1\":1,\"arg2\":2}}}}{E}"
            ),
            msg(
                "",
                "",
                vec![
                    call(0, "special_function", r#"{"arg1":1}"#),
                    call(1, "special_function_with_opt", r#"{"arg1":1,"arg2":2}"#),
                ],
            ),
        ),
        (
            "the block closer inside a string argument does not end the block",
            "",
            Keep,
            format!(
                "{H}python<|content_invoke_tool_json|>{{\"name\":\"python\",\"args\":\
                 {{\"code\":\"print('<|end_message|>')\"}}}}{E}"
            ),
            msg(
                "",
                "",
                vec![call(0, "python", r#"{"code":"print('<|end_message|>')"}"#)],
            ),
        ),
        (
            "text blocks of one turn are one content",
            "",
            Keep,
            format!("{H}<|content_text|>One. {E}{H}<|content_text|>Two.{E}"),
            msg("", "One. Two.", vec![]),
        ),
        (
            "nested and non-ASCII arguments, whitespace between the tokens of the object",
            "",
            Keep,
            format!(
                "{H}save<|content_invoke_tool_json|>{{\"name\":\"save\",\"args\": {{\"note\": \"é 한\", \"tags\": [1, null], \"where\": {{\"a\": true}}}}}}{E}"
            ),
            msg(
                "",
                "",
                vec![call(
                    0,
                    "save",
                    r#"{"note":"é 한","tags":[1,null],"where":{"a":true}}"#,
                )],
            ),
        ),
        (
            "a call of no arguments",
            "",
            Keep,
            format!(
                "{H}get_time<|content_invoke_tool_json|>{{\"name\":\"get_time\",\"args\":{{}}}}{E}"
            ),
            msg("", "", vec![call(0, "get_time", "{}")]),
        ),
        (
            "text outside any block is content",
            "",
            Keep,
            "Hi.<|content_model_end_sampling|>".to_owned(),
            msg("", "Hi.<|content_model_end_sampling|>", vec![]),
        ),
        (
            "prose where the name goes: the block is content as written, the reasoning kept",
            "",
            Deepseek,
            format!("{H}<|content_thinking|>Write the files.{E}{H}{PROSE_BLOCK}"),
            msg("Write the files.", &format!("{H}{PROSE_BLOCK}"), vec![]),
        ),
        (
            "prose where the name goes, the generation ending inside the block",
            "",
            Deepseek,
            format!("{H}{PROSE_BLOCK_OPEN}"),
            msg("", &format!("{H}{PROSE_BLOCK_OPEN}"), vec![]),
        ),
        (
            "prose where the name goes, with the call's own tag after it, is no call",
            "",
            Keep,
            format!(
                "{H}Let me call it:\nget_time<|content_invoke_tool_json|>\
                 {{\"name\":\"get_time\",\"args\":{{}}}}{E}"
            ),
            msg(
                "",
                &format!(
                    "{H}Let me call it:\nget_time<|content_invoke_tool_json|>\
                     {{\"name\":\"get_time\",\"args\":{{}}}}{E}"
                ),
                vec![],
            ),
        ),
        (
            "prose after a first call: the call kept, the block content",
            "",
            Keep,
            format!("{H}{CALL}{H}{PROSE_BLOCK}"),
            msg(
                "",
                &format!("{H}{PROSE_BLOCK}"),
                vec![call(0, "special_function", r#"{"arg1":1}"#)],
            ),
        ),
        (
            "a call after prose keeps the first index",
            "",
            Keep,
            format!("{H}{PROSE_BLOCK}{H}{CALL}"),
            msg(
                "",
                &format!("{H}{PROSE_BLOCK}"),
                vec![call(0, "special_function", r#"{"arg1":1}"#)],
            ),
        ),
        (
            "a name that holds a <",
            "",
            Keep,
            format!("{H}a<b<|content_invoke_tool_json|>{{}}{E}"),
            msg(
                "",
                &format!("{H}a<b<|content_invoke_tool_json|>{{}}{E}"),
                vec![],
            ),
        ),
        (
            "a name that holds a newline, the generation ending inside the block",
            "",
            Keep,
            format!("{H}a\nb<|content_invoke_tool_json|>{{}}"),
            msg(
                "",
                &format!("{H}a\nb<|content_invoke_tool_json|>{{}}"),
                vec![],
            ),
        ),
        (
            "an empty name",
            "",
            Keep,
            format!("{H}<|content_invoke_tool_json|>{{}}{E}"),
            msg(
                "",
                &format!("{H}<|content_invoke_tool_json|>{{}}{E}"),
                vec![],
            ),
        ),
        (
            "a header closed at once",
            "",
            Keep,
            format!("{H}{E}"),
            msg("", &format!("{H}{E}"), vec![]),
        ),
    ]
}

/// `(name, raw output, the error)`.
fn malformed() -> Vec<(&'static str, String, InklingError)> {
    let call = |body: &str| format!("{H}f<|content_invoke_tool_json|>{body}");
    vec![
        (
            "a name with no body at the end",
            format!("{H}get_weather"),
            InklingError::Unterminated {
                index: 0,
                text: format!("{H}get_weather"),
            },
        ),
        (
            "a header the stream ends",
            H.to_owned(),
            InklingError::Unterminated {
                index: 0,
                text: H.to_owned(),
            },
        ),
        (
            "a body that names another function",
            call(&format!("{{\"name\":\"other\",\"args\":{{}}}}{E}")),
            InklingError::BadCall {
                index: 0,
                name: "f".to_owned(),
                found: "{\"name\":\"o".to_owned(),
            },
        ),
        (
            "arguments that are no object",
            call(&format!("{{\"name\":\"f\",\"args\":[1]}}{E}")),
            InklingError::BadCall {
                index: 0,
                name: "f".to_owned(),
                found: "[1]".to_owned(),
            },
        ),
        (
            "arguments whose brackets close no JSON",
            call(&format!("{{\"name\":\"f\",\"args\":{{x}}}}{E}")),
            InklingError::BadCall {
                index: 0,
                name: "f".to_owned(),
                found: "{x}".to_owned(),
            },
        ),
        (
            "arguments that begin no JSON value",
            call("{\"name\":\"f\",\"args\":now}"),
            InklingError::BadCall {
                index: 0,
                name: "f".to_owned(),
                found: "no".to_owned(),
            },
        ),
        (
            "a body whose closing brace is missing",
            call(&format!("{{\"name\":\"f\",\"args\":{{}}{E}")),
            InklingError::BadCall {
                index: 0,
                name: "f".to_owned(),
                found: "<".to_owned(),
            },
        ),
        (
            "arguments still growing at the end",
            call("{\"name\":\"f\",\"args\":{\"a\":1"),
            InklingError::Unterminated {
                index: 0,
                text: call("{\"name\":\"f\",\"args\":{\"a\":1"),
            },
        ),
        (
            "a call whose block is not closed at the end",
            call("{\"name\":\"f\",\"args\":{\"a\":1}}"),
            InklingError::Unterminated {
                index: 0,
                text: call("{\"name\":\"f\",\"args\":{\"a\":1}}"),
            },
        ),
        (
            "the second call malformed",
            format!("{H}{CALL}{H}g<|content_invoke_tool_json|>(",),
            InklingError::BadCall {
                index: 1,
                name: "g".to_owned(),
                found: "(".to_owned(),
            },
        ),
    ]
}

fn parse(format: ReasoningFormat, pieces: &[&str]) -> Result<Message, MarkupError> {
    let mut p = ChatParser::with_tools("", format, Some(Tools::Inkling));
    common::sum_deltas(&mut p, pieces)
}

/// The fixtures parse to their messages, their arguments JSON objects; the reference's own cases
/// are the first nine.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_fixtures_parse_to_expected_messages() {
    common::check_fixtures(fixtures(), |_, format, pieces| parse(format, pieces));
}

/// Markup that does not parse is a named error, never content and never a guessed call.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_malformed_calls_are_named_errors() {
    common::check_malformed(malformed(), |pieces| {
        parse(ReasoningFormat::Deepseek, pieces)
    });
}

/// A message, or an error, never depends on how the text was cut: whole, a character at a time,
/// in two at every character, in three at every pair of tag boundaries.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_parse_does_not_depend_on_chunking() {
    common::check_chunking(
        fixtures(),
        malformed(),
        ("", ReasoningFormat::Deepseek),
        |_, format, pieces| parse(format, pieces),
    );
}

/// A call the limit cut after its name was read stays a call with the arguments read; one cut
/// before its name is the text it consumed, as the reference reads the end of the input.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_cut_call_is_kept_or_given_back() {
    let run = |text: &str| {
        let mut p = ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Inkling))
            .streaming_calls();
        p.try_push(text, &[]).unwrap();
        p.try_finish_at(true).unwrap();
        p.message().clone()
    };
    assert_eq!(
        run(&format!(
            "{H}f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{{\"a\":1,\"b"
        )),
        msg("", "", vec![call(0, "f", r#"{"a":1,"b"#)]),
    );
    assert_eq!(
        run(&format!("{H}f<|content_invoke_tool_js")),
        msg("", &format!("{H}f<|content_invoke_tool_js"), vec![]),
    );
}

/// A block that names no function is content, and what a stream sent stays what it sent: fed as a
/// stream feeds it (a parser that reports its calls as it reads them), cut in two at every byte, the
/// call that went out before the block is the one the message holds and the deltas add up to the
/// message, so no cut of the markup (the header, the call tag, the name) makes the block diverge from
/// anything sent. The block's text is held while its header could still be a call's and goes out in
/// full once it cannot. Mutant: a scan that reads the block's name as a call's fails the push
/// that holds the first newline.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_a_block_that_names_no_function_is_content_as_it_is_read() {
    let raw = format!("{H}{CALL}{H}{PROSE_BLOCK}");
    let want = msg(
        "",
        &format!("{H}{PROSE_BLOCK}"),
        vec![call(0, "special_function", r#"{"arg1":1}"#)],
    );
    for cut in (0..=raw.len()).filter(|&c| raw.is_char_boundary(c)) {
        let mut p = ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Inkling))
            .streaming_calls();
        let mut total = Message::default();
        let mut args = String::new();
        let mut opened = Vec::new();
        for part in [&raw[..cut], &raw[cut..]] {
            let d = p
                .try_push(part, &[])
                .unwrap_or_else(|e| panic!("cut {cut}: {e}"));
            total.content.push_str(&d.content);
            total.reasoning.push_str(&d.reasoning);
            total.calls.extend(d.calls);
            for piece in p.take_pieces() {
                match piece {
                    CallPiece::Open { index, name } => opened.push((index, name)),
                    CallPiece::Args { text, .. } => args.push_str(&text),
                }
            }
        }
        let d = p.try_finish().unwrap_or_else(|e| panic!("cut {cut}: {e}"));
        total.content.push_str(&d.content);
        total.calls.extend(d.calls);
        assert_eq!(total, want, "cut {cut}");
        assert_eq!(p.message(), &want, "cut {cut}");
        assert_eq!(p.unnamed_blocks(), 1, "cut {cut}");
        assert_eq!(opened, [(0, "special_function".to_owned())], "cut {cut}");
        assert_eq!(args, r#"{"arg1":1}"#, "cut {cut}");
    }

    // A request that reads no call holds the same block as content by design, and counts none.
    let mut p = ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::InklingText));
    p.try_push(&raw, &[]).unwrap();
    p.try_finish().unwrap();
    assert_eq!(p.unnamed_blocks(), 0);

    let mut p = ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Inkling))
        .streaming_calls();
    let held = p.try_push(&format!("{H}FILE: tallybook"), &[]).unwrap();
    assert_eq!(
        held,
        Message::default(),
        "the header could still be a call's"
    );
    let sent = p.try_push("/budget.py\n```", &[]).unwrap();
    assert_eq!(
        sent.content,
        format!("{H}FILE: tallybook/budget.py\n```"),
        "the newline decides it, and all that was held goes out"
    );
}

/// The call a scan has opened is reported as it is read: its name once the body's opening is
/// whole and its first argument byte is read, the arguments' compact JSON growing to the close.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_open_calls_are_reported_as_they_are_read() {
    let mut p = ChatParser::with_tools("", ReasoningFormat::Deepseek, Some(Tools::Inkling))
        .streaming_calls();
    let mut pieces = Vec::new();
    for part in [
        format!(
            "{H}<|content_text|>On it.{E}{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"city\": \"Par"
        ),
        "is\", \"unit\": \"C\"}".to_owned(),
        format!("}}{E}"),
    ] {
        p.try_push(&part, &[]).unwrap();
        pieces.extend(p.take_pieces());
    }
    let _ = p.try_finish().unwrap();
    pieces.extend(p.take_pieces());
    assert_eq!(
        pieces,
        vec![
            CallPiece::Open {
                index: 0,
                name: "get_weather".to_owned()
            },
            CallPiece::Args {
                index: 0,
                text: r#"{"city":"Par"#.to_owned()
            },
            CallPiece::Args {
                index: 0,
                text: r#"is","unit":"C"}"#.to_owned()
            },
        ]
    );
}

/// The server reads the markup from the template: both released files' templates teach Inkling's
/// blocks, and the models crate's table names it too.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_detection_follows_the_template() {
    for template in [MINI, SMALL] {
        let parsed = ChatTemplate::parse(template).expect("template parses");
        assert_eq!(ToolFormat::of_chat_template(&parsed), ToolFormat::Inkling);
        assert_eq!(ToolFormat::of_template(template), ToolFormat::Inkling);
        assert_eq!(
            models::ToolFormat::of_template(template),
            Some(models::ToolFormat::Inkling)
        );
    }
}

/// Both chat templates render as the reference's jinja engine does: every case of the fixture
/// through `/apply-template` equals its reference render byte for byte, and the cases the
/// template refuses itself (`raise_exception`) are refused naming its message. The cases reach
/// the system turn, content parts, the tool declarations (one JSON line with sorted keys), a
/// call's sorted arguments with nested and non-ASCII values, a tool result named by its call id
/// and by its name, a thinking block kept in history, and the thinking effort line.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_templates_render_as_the_reference() {
    let fixture: Value = serde_json::from_str(RENDERS).expect("fixture JSON");
    for (key, template) in [("mini", MINI), ("small", SMALL)] {
        let addr = start_templated(Box::new(ScriptedEngine::new(4096, "")), template);
        let cases = fixture["templates"][key]["cases"]
            .as_array()
            .expect("cases");
        assert_eq!(cases.len(), 12, "{key}");
        for case in cases {
            let r = post(addr, "/apply-template", &case["body"]);
            if let Some(error) = case["error"].as_str() {
                assert_ne!(r.status, 200, "{key} {}: {}", case["name"], r.body);
                assert!(r.body.contains(error), "{key} {}: {}", case["name"], r.body);
                continue;
            }
            assert_eq!(r.status, 200, "{key} {}: {}", case["name"], r.body);
            // PIN(2026-11-27): the reference renders the template alone; the server ends the
            // prompt of a request for no thinking in the answer block, which the template does not
            // write (`hw_inkling2_thinking_off_ends_the_prompt_in_the_answer_block`).
            let ends = if case["body"]["reasoning_effort"] == "none" {
                ANSWER
            } else {
                ""
            };
            let want = format!("{}{ends}", case["prompt"].as_str().expect("a prompt"));
            assert_eq!(r.json()["prompt"], json!(want), "{key} {}", case["name"]);
        }
    }
}

/// The reference's render of the case `name` of the template `key` (`mini` or `small`).
fn reference(key: &str, name: &str) -> String {
    let fixture: Value = serde_json::from_str(RENDERS).expect("fixture JSON");
    fixture["templates"][key]["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{key}: no case {name}"))["prompt"]
        .as_str()
        .expect("a prompt")
        .to_owned()
}

/// A request for no thinking ends the prompt in the answer block: `reasoning_effort: "none"`,
/// `enable_thinking: false` (top level and in `chat_template_kwargs`), a kwargs `reasoning_effort`
/// of `"none"` and `reasoning_budget: 0` each render the template's effort-0 prompt and then
/// `<|message_model|><|content_text|>`, the template's own start of an assistant turn that is
/// only text, so the model writes no thinking block. The template writes no such prompt itself
/// (it ends at the last message and the model opens its own block, thinking among them), and a
/// request that asks for thinking or for nothing renders as the template does, byte for byte, as
/// does one that asks for no generation prompt. Mutant: a server that appends nothing renders the
/// effort-0 prompt alone for each spelling.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_thinking_off_ends_the_prompt_in_the_answer_block() {
    for (key, template) in [("mini", MINI), ("small", SMALL)] {
        let addr = start("", template);
        let prompt = |extra: &Value| -> String {
            let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            let r = post(addr, "/apply-template", &body);
            assert_eq!(r.status, 200, "{key} {extra}: {}", r.body);
            r.json()["prompt"].as_str().expect("a prompt").to_owned()
        };
        let stop = format!("{}{ANSWER}", reference(key, "effort none"));
        for extra in [
            json!({"reasoning_effort": "none"}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"enable_thinking": false}),
            json!({"chat_template_kwargs": {"reasoning_effort": "none"}}),
            json!({"reasoning_budget": 0}),
            json!({"reasoning_effort": "none", "enable_thinking": false, "reasoning_budget": 0}),
        ] {
            assert_eq!(prompt(&extra), stop, "{key} {extra}");
        }
        for (name, extra) in [
            ("a user turn", json!({})),
            ("a user turn", json!({"enable_thinking": true})),
            ("a user turn", json!({"reasoning_budget": -1})),
            ("a user turn", json!({"reasoning_budget": null})),
            ("effort low", json!({"reasoning_effort": "low"})),
            ("effort max", json!({"reasoning_effort": "max"})),
        ] {
            assert_eq!(prompt(&extra), reference(key, name), "{key} {extra}");
        }
        assert_eq!(
            prompt(&json!({"reasoning_effort": "none", "add_generation_prompt": false})),
            reference(key, "effort none"),
            "{key}: no generation prompt asked"
        );
    }
}

/// A request that may open a call takes no answer block: a forced call writes its own header, and
/// a `tool_choice: "auto"` request (or none given) with tools is a model free to open a call,
/// which the answer block (a text block) would take the slot of. Under `reasoning_effort: "none"`
/// they render the effort-0 prompt alone, and the model thinks as that prompt lets it. A request
/// that reads no call (`tool_choice: "none"`, no tools) still ends in the answer block, and so does
/// a JSON document, beside tools or not: its program is the whole reply, so no call opens in the
/// block (`hw_inkling2_a_json_reply_starts_in_the_answer_block`). Mutant: a server that appends the
/// block whatever the program leaves a forced call's header after it; one that appends it to a
/// `tool_choice: "auto"` request cuts the model's call off
/// (`hw_inkling2_a_thinking_off_request_with_tools_may_think_and_call`).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_request_that_may_call_gets_no_answer_block() {
    let addr = start("", MINI);
    let prompt = |extra: Value| -> String {
        let mut body = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": tools(),
            "reasoning_effort": "none",
        });
        body.as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        let r = post(addr, "/apply-template", &body);
        assert_eq!(r.status, 200, "{extra}: {}", r.body);
        r.json()["prompt"].as_str().expect("a prompt").to_owned()
    };
    // PIN(2026-11-29): lead decision — a request with tools that the server scans for calls
    // (`{}` and `auto`) renders the effort-0 prompt alone; it ended in the answer block, which
    // took the slot where the model opens its call. A request that reads no call keeps the block.
    for extra in [
        json!({"tool_choice": "required"}),
        json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
        json!({}),
        json!({"tool_choice": "auto"}),
    ] {
        let p = prompt(extra.clone());
        assert!(p.contains("Thinking effort level: 0<"), "{extra}: {p}");
        assert!(!p.ends_with(ANSWER), "{extra}: {p}");
    }
    // PIN(2026-12-08): a JSON document ends the prompt in the answer block, beside tools or not.
    // Derivation: the rule is that a document is written where a no-thinking answer is written
    // (docs/serving.md 11.4). The free request for no thinking with `tool_choice: "none"` or no
    // tools reads no call and ends in the block (the last list below). A document's program is the
    // whole reply, so a call never opens in the block and the tools beside it change nothing: its
    // prompt is that request's, with the effort the request asked for. Only a forced call writes
    // its own header (the first list). Before: the `json_object` rows stood in the first list, on
    // the premise that a request with tools has no answer block to end in.
    // FAIL-first: a server that gives a document the template's own prompt (the `Ending::Answer`
    // arm unreachable for it) fails `p.ends_with(ANSWER)` on both rows.
    for extra in [
        json!({"response_format": {"type": "json_object"}}),
        json!({"response_format": {"type": "json_object"}, "tool_choice": "auto"}),
    ] {
        let p = prompt(extra.clone());
        assert!(p.contains("Thinking effort level: 0<"), "{extra}: {p}");
        assert!(p.ends_with(ANSWER), "{extra}: {p}");
    }
    for extra in [json!({"tool_choice": "none"}), json!({"tools": []})] {
        let p = prompt(extra.clone());
        assert!(p.contains("Thinking effort level: 0<"), "{extra}: {p}");
        assert!(p.ends_with(ANSWER), "{extra}: {p}");
    }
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

/// The ids of the answer block's opener, as the prompt tokenizes it.
fn answer_ids(addr: std::net::SocketAddr) -> Vec<u64> {
    let r = post(
        addr,
        "/tokenize",
        &json!({"content": ANSWER, "add_special": false, "parse_special": true}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|v| v.as_u64().expect("an id"))
        .collect()
}

/// A `json_schema` format whose document the scripted reply of these gates is.
fn label_schema() -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": ["A", "B"]}},
        "required": ["label"],
        "additionalProperties": false}}})
}

const DOC: &str = r#"{"label":"A"}"#;

/// Whether `content` is a bare JSON document and nothing else: no block marker, and for the
/// `json_schema` the scripted [`DOC`] (parsed, so the program's own spacing is not pinned), for
/// the `json_object` any object (its program lets the engine write whatever it writes).
fn is_doc(content: &str, kind: &str) -> bool {
    let parsed = serde_json::from_str::<Value>(content).ok();
    !content.contains("<|")
        && match kind {
            "schema" => parsed == serde_json::from_str(DOC).ok(),
            _ => parsed.is_some_and(|v| v.is_object()),
        }
}

/// A chat body of one user message with `extra` fields.
fn chat_with(extra: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
    body.as_object_mut()
        .expect("an object")
        .extend(extra.as_object().expect("an object").clone());
    body
}

/// A JSON reply is written where a no-thinking answer is: its prompt is the free prompt of the same
/// request with the answer block's opener at the end, whatever the thinking choice (the template's
/// own, none, a high effort, the kwargs' switch), for a `json_schema` and a `json_object`, on both
/// templates; the ids the chat request feeds the engine are the ones `/apply-template` renders
/// (`usage.prompt_tokens`), and `/v1/responses` with a `text.format` counts the same ids. A free
/// request that already ends in the block (no thinking) is not given a second one; a request that
/// asks for no generation prompt gets none; a forced call is a call, on `/v1/messages` too, whose
/// prompt carries no block. Mutant: a server that starts a document with no block open renders the
/// free prompt alone for the template's choice and for a high effort.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_json_reply_starts_in_the_answer_block() {
    for (key, template) in [("mini", MINI), ("small", SMALL)] {
        let addr = start(DOC, template);
        let opener = answer_ids(addr);
        assert!(!opener.is_empty(), "{key}: the opener tokenizes to ids");
        for (kind, format) in [
            ("schema", label_schema()),
            ("object", json!({"type": "json_object"})),
        ] {
            for think in [
                json!({}),
                json!({"reasoning_effort": "none"}),
                json!({"reasoning_effort": "high"}),
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
            ] {
                let free = prompt_ids(addr, &chat_with(think.clone()));
                let mut extra = think.clone();
                extra["response_format"] = format.clone();
                let body = chat_with(extra.clone());
                let want = if free.ends_with(&opener) {
                    free.clone()
                } else {
                    [free.clone(), opener.clone()].concat()
                };
                let got = prompt_ids(addr, &body);
                assert_eq!(got, want, "{key} {kind} {think}");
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
                assert!(!bare.ends_with(&opener), "{key} {kind} {think}: bare");
                assert!(bare.len() < got.len(), "{key} {kind} {think}: bare");
            }
        }
        // the same request on `/v1/responses` counts the same ids
        for (think, effort) in [
            (json!({}), None),
            (json!({"reasoning_effort": "none"}), Some("none")),
        ] {
            let mut extra = think.clone();
            extra["response_format"] = label_schema();
            let want = prompt_ids(addr, &chat_with(extra)).len() as u64;
            let mut body = json!({"input": "Hello", "text": {"format": {
                "type": "json_schema", "name": "answer", "strict": true,
                "schema": label_schema()["json_schema"]["schema"].clone()}}});
            if let Some(effort) = effort {
                body["reasoning"] = json!({"effort": effort});
            }
            let r = post(addr, "/v1/responses/input_tokens", &body);
            assert_eq!(r.status, 200, "{key} {think}: {}", r.body);
            assert_eq!(
                r.json()["input_tokens"].as_u64(),
                Some(want),
                "{key} {think}: /v1/responses"
            );
        }
        // a forced call writes its own header: `/v1/messages` counts what the chat route renders
        let call_choice = json!({"type": "function", "function": {"name": "get_weather"}});
        let chat_call = prompt_ids(
            addr,
            &chat_with(json!({"tools": tools(), "tool_choice": call_choice})),
        );
        assert!(!chat_call.ends_with(&opener), "{key}: a forced call");
        let r = post(
            addr,
            "/v1/messages/count_tokens",
            &json!({"messages": [{"role": "user", "content": "Hello"}],
                    "tools": [{"name": "get_weather", "input_schema": {"type": "object",
                        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}},
                        {"name": "get_time", "input_schema": {"type": "object", "properties": {}}}],
                    "tool_choice": {"type": "tool", "name": "get_weather"}}),
        );
        assert_eq!(r.status, 200, "{key}: {}", r.body);
        assert_eq!(
            r.json()["input_tokens"].as_u64(),
            Some(chat_call.len() as u64),
            "{key}: /v1/messages, a forced call"
        );
    }
}

/// A JSON reply's message is the bare document: `content` is the document with no block marker, no
/// `reasoning_content`, no call, the finish `stop`, streamed and not, on every thinking choice,
/// beside tools with `tool_choice: "auto"` (the document is the whole reply), and with `n` above
/// 1; `/v1/responses` answers the same document as its output text. A request that asks for
/// thinking with a JSON reply still does not think. The reply reads the same with the opener and
/// without it (the program is the whole reply), so this pins what the opener must not change; the
/// prompt it adds is `hw_inkling2_a_json_reply_starts_in_the_answer_block`'s.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_json_reply_is_the_bare_document() {
    for (kind, format) in [
        ("schema", label_schema()),
        ("object", json!({"type": "json_object"})),
    ] {
        for think in [
            json!({}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "high"}),
        ] {
            for stream in [false, true] {
                for beside in [json!({}), json!({"tools": tools(), "tool_choice": "auto"})] {
                    let addr = start(&format!("{DOC}{E}"), MINI);
                    let mut body = plain_body(stream);
                    body["response_format"] = format.clone();
                    for extra in [&think, &beside] {
                        body.as_object_mut()
                            .expect("an object")
                            .extend(extra.as_object().expect("an object").clone());
                    }
                    let (finish, reasoning, content, calls) =
                        message_of(&post(addr, "/v1/chat/completions", &body), stream, &[H, E]);
                    assert_eq!(
                        (finish, reasoning.as_str(), calls.len()),
                        (json!("stop"), "", 0),
                        "{kind} {think} {beside} stream {stream}"
                    );
                    assert!(
                        is_doc(&content, kind),
                        "{kind} {think} {beside} stream {stream}: {content:?}"
                    );
                }
            }
        }
    }
    // `n` above 1: every choice is the document
    let addr = start(&format!("{DOC}{E}"), MINI);
    let mut body = plain_body(false);
    body["response_format"] = label_schema();
    body["n"] = json!(2);
    let r = post(addr, "/v1/chat/completions", &body);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let choices = v["choices"].as_array().expect("choices");
    assert_eq!(choices.len(), 2, "{v}");
    for c in choices {
        assert_eq!(
            (&c["finish_reason"], &c["message"]["reasoning_content"]),
            (&json!("stop"), &Value::Null),
            "{v}"
        );
        assert!(
            is_doc(c["message"]["content"].as_str().expect("content"), "schema"),
            "{v}"
        );
    }
    // `/v1/responses`
    let addr = start(&format!("{DOC}{E}"), MINI);
    let r = post(
        addr,
        "/v1/responses",
        &json!({"input": "Hello", "text": {"format": {
            "type": "json_schema", "name": "answer",
            "schema": label_schema()["json_schema"]["schema"].clone()}}}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let text = v["output"]
        .as_array()
        .expect("output")
        .iter()
        .filter(|o| o["type"] == "message")
        .flat_map(|o| o["content"].as_array().expect("content").iter())
        .filter_map(|c| c["text"].as_str())
        .collect::<String>();
    assert!(is_doc(&text, "schema"), "{v}");
}

/// The opener is at the end of the prompt, so the prefix a JSON request shares with the request
/// before it is still reused: after a free request on a context, a JSON request over the same
/// context keeps all of the free request's prompt (`cache_n` is its length), and a JSON request
/// repeated keeps all of its own prompt up to the last id. Mutant: an opener placed where the
/// template's render changes (a prompt that differs from the free one before its end) keeps less.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_json_request_keeps_the_prompt_cache() {
    let addr = common::start_templated(Box::new(serve::MockEngine::new(4096)), MINI);
    let context = "abc ".repeat(40);
    let free = json!({"messages": [{"role": "user", "content": context}],
                      "max_tokens": 4, "temperature": 0});
    let free_ids = prompt_ids(addr, &free).len() as u64;
    let r = post(addr, "/v1/chat/completions", &free);
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.json()["timings"]["cache_n"], 0, "{}", r.body);
    let mut asked = free;
    asked["response_format"] = json!({"type": "json_object"});
    asked["max_tokens"] = json!(16);
    let r = post(addr, "/v1/chat/completions", &asked);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["timings"]["cache_n"], free_ids, "{v}");
    let json_ids = free_ids + answer_ids(addr).len() as u64;
    assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(json_ids), "{v}");
    // the same JSON request again keeps all of its prompt but the last id
    let r = post(addr, "/v1/chat/completions", &asked);
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["timings"]["cache_n"], json_ids - 1, "{v}");
    assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(json_ids), "{v}");
}

/// A kept context under the `cache` field, five JSON items in a row and then a free one, on both
/// templates: each starts from the cache (`cache_n` is at least its positions, the item feeds only
/// its own rows) and the cache is the same entry after each. The opener is the end of the item's
/// prompt, past everything the cache holds. Mutant: an opener written where the cache's render
/// changes is a 409 `cache_prefix_mismatch` on the first JSON item.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_json_items_start_from_a_named_cache() {
    for (key, template) in [("mini", MINI), ("small", SMALL)] {
        common::json_items_start_from_a_named_cache(key, template);
    }
}

/// A JSON document whose string spells block markup comes back whole and parses, streamed and not:
/// the document's program is the whole reply and ends it, so what a request for no thinking sets
/// around its answer block is not set for it. Three spellings: what ends a no-thinking answer (a
/// thinking or a text block opening after the answer block, the generation's stop), the block's
/// own end, and a call block after that end. Mutants: the stops set for a document cut the string
/// at the first spelling (`content` is a document that does not parse); a scan that reads the
/// document as a block takes the end for the block's end and drops it from the value, and the
/// header after it opens a block. The control: the free request for no thinking with the first
/// reply is cut at the spelling, which is what the stops are for.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_json_string_that_spells_block_markup_is_whole() {
    let spellings = [
        format!("a{H}<|content_thinking|>b{H}<|content_text|>c"),
        format!("a{E}b"),
        format!("a{E}{H}get_weather<|content_invoke_tool_json|>b"),
    ];
    let note = json!({"type": "json_schema", "json_schema": {"name": "note", "schema": {
        "type": "object",
        "properties": {"note": {"type": "string"}},
        "required": ["note"],
        "additionalProperties": false}}});
    for (n, spelled) in spellings.iter().enumerate() {
        for stream in [false, true] {
            // the program feeds its fixed opening, `{"note": "`, before the engine's first row, so
            // the script starts at the string's first character
            let addr = start(&format!("{spelled}\"}}{E}"), MINI);
            let mut body = plain_body(stream);
            body["response_format"] = note.clone();
            // the document spells block markup in its string, so none is "leaked" markup here
            let (finish, reasoning, content, calls) =
                message_of(&post(addr, "/v1/chat/completions", &body), stream, &[]);
            assert_eq!(
                (finish, reasoning.as_str(), calls.len()),
                (json!("stop"), "", 0),
                "spelling {n}, stream {stream}: {content:?}"
            );
            assert_eq!(
                serde_json::from_str::<Value>(&content).ok(),
                Some(json!({"note": spelled})),
                "spelling {n}, stream {stream}: {content:?}"
            );
        }
    }
    // the control: the first reply asked for as free text with no thinking ends at the spelling
    for stream in [false, true] {
        let addr = start(&format!("{}{E}", spellings[0]), MINI);
        let mut body = plain_body(stream);
        body["reasoning_effort"] = json!("none");
        let (_, _, content, _) =
            message_of(&post(addr, "/v1/chat/completions", &body), stream, &[H, E]);
        assert_eq!(content, "a", "control, stream {stream}");
    }
}

// ---------------------------------------------------------------- the server

fn start(script: &str, template: &str) -> std::net::SocketAddr {
    start_templated(Box::new(ScriptedEngine::new(4096, script)), template)
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object",
            "properties": {}}}},
    ])
}

fn plain_body(stream: bool) -> Value {
    json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "stream": stream,
    })
}

/// A reply with thinking, text and a call is split into `reasoning_content`, `content` and
/// `tool_calls`, streamed and not, on both templates; a reply with no tools asked for is split
/// the same way (the thinking block is no `<think>` span, only the scan finds it).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_reply_splits_into_blocks() {
    let reply = format!(
        "{H}<|content_thinking|>The user wants the weather.{E}{H}<|content_text|>Checking.{E}\
         {H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":\
         {{\"city\":\"Paris\",\"unit\":\"C\"}}}}{E}"
    );
    let plain = format!("{H}<|content_thinking|>Greet back.{E}{H}<|content_text|>Hello!{E}");
    for template in [MINI, SMALL] {
        for stream in [false, true] {
            let addr = start(&reply, template);
            let r = post(
                addr,
                "/v1/chat/completions",
                &common::tool_body(tools(), stream),
            );
            assert_eq!(r.status, 200, "{}", r.body);
            let (finish, message) = if stream {
                let (f, m) =
                    common::fold_stream(&r.body, &["<|message_model|>", "<|end_message|>"])
                        .expect("no error event");
                (
                    f,
                    json!({"reasoning_content": m["reasoning_content"], "content": m["content"], "calls": m["calls"]}),
                )
            } else {
                let v = r.json();
                let c = &v["choices"][0];
                let m = &c["message"];
                let calls: Vec<Value> = m["tool_calls"]
                    .as_array()
                    .expect("tool_calls")
                    .iter()
                    .map(|tc| tc["function"].clone())
                    .collect();
                (
                    c["finish_reason"].clone(),
                    json!({"reasoning_content": m["reasoning_content"], "content": m["content"], "calls": calls}),
                )
            };
            assert_eq!(finish, "tool_calls", "stream {stream}");
            assert_eq!(
                message,
                json!({
                    "reasoning_content": "The user wants the weather.",
                    "content": "Checking.",
                    "calls": [{"name": "get_weather", "arguments": r#"{"city":"Paris","unit":"C"}"#}],
                }),
                "stream {stream}"
            );

            let addr = start(&plain, template);
            let r = post(addr, "/v1/chat/completions", &plain_body(stream));
            assert_eq!(r.status, 200, "{}", r.body);
            let (reasoning, content) = if stream {
                let (_, m) =
                    common::fold_stream(&r.body, &["<|message_model|>", "<|end_message|>"])
                        .expect("no error event");
                (m["reasoning_content"].clone(), m["content"].clone())
            } else {
                let m = &r.json()["choices"][0]["message"];
                (m["reasoning_content"].clone(), m["content"].clone())
            };
            assert_eq!(
                (reasoning, content),
                (json!("Greet back."), json!("Hello!")),
                "no tools, stream {stream}"
            );
        }
    }
}

/// A request that asks for no call reads none: under `tool_choice: "none"` a reply whose last
/// block is a call keeps that block in `content` as the model wrote it, the thinking block still
/// split out and the finish `stop`, streamed and not, on both templates. Mutant: the scan that
/// reads calls under `"none"` answers a `tool_calls` entry, the finish `tool_calls` and a content
/// without the block.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_tool_choice_none_reads_no_call() {
    let call = format!(
        "{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":\
         {{\"city\":\"Paris\"}}}}{E}"
    );
    let reply = format!(
        "{H}<|content_thinking|>The user wants the weather.{E}{H}<|content_text|>Checking.{E}{call}"
    );
    for template in [MINI, SMALL] {
        for stream in [false, true] {
            let addr = start(&reply, template);
            let mut body = common::tool_body(tools(), stream);
            body["tool_choice"] = json!("none");
            let r = post(addr, "/v1/chat/completions", &body);
            let (finish, reasoning, content, calls) = message_of(&r, stream, &[]);
            assert_eq!(
                (finish, reasoning.as_str(), content.as_str(), calls.len()),
                (
                    json!("stop"),
                    "The user wants the weather.",
                    format!("Checking.{call}").as_str(),
                    0
                ),
                "stream {stream}"
            );
        }
    }
}

/// Markup that does not parse is the request's named error: a 500 without a stream, an error
/// event that ends a stream. The request is unwatched ([`common::unwatched`]).
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_malformed_call_is_an_api_error() {
    let script =
        format!("{H}get_time<|content_invoke_tool_json|>{{\"name\":\"other\",\"args\":{{}}}}{E}");
    common::check_api_error(
        start(&script, MINI),
        |stream| common::unwatched(common::tool_body(tools(), stream)),
        "tool-call markup: tool call 0 (get_time) is not the template's call body: \"{\\\"name\\\":\\\"o\"",
        |body| common::fold_stream(body, &[]),
    );
}

/// A reply whose block holds prose where the function's name goes is an answer, not a failure:
/// `content` is the block as the model wrote it (header and end tag with it), the reasoning before
/// it kept, the finish `stop` and no call, streamed and not, on both templates; after a first call
/// the call is kept, the block is `content` and the finish is `tool_calls`. The request is the
/// default one with tools (watched) and the same with a tool outside the schema subset (unwatched),
/// since a watch writes a call's program and must not decide this. Mutant: a scan that refuses the
/// block answers a 500 (an error event that ends a stream) naming the call.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_block_that_names_no_function_is_an_answer() {
    let first = format!(
        "{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":\
         {{\"city\":\"Paris\"}}}}{E}"
    );
    let block = format!("{H}{PROSE_BLOCK}");
    let alone = format!("{H}<|content_thinking|>Write the files.{E}{block}");
    let after_call = format!("{first}{block}");
    for template in [MINI, SMALL] {
        for stream in [false, true] {
            for watched in [true, false] {
                let body = || {
                    let body = common::tool_body(tools(), stream);
                    if watched {
                        body
                    } else {
                        common::unwatched(body)
                    }
                };
                let at = format!(
                    "{} stream {stream} watched {watched}",
                    if template == MINI { "mini" } else { "small" }
                );

                let addr = start(&alone, template);
                let r = post(addr, "/v1/chat/completions", &body());
                let (finish, reasoning, content, calls) = message_of(&r, stream, &[]);
                assert_eq!(
                    (finish, reasoning.as_str(), content.as_str(), calls.len()),
                    (json!("stop"), "Write the files.", block.as_str(), 0),
                    "{at}"
                );

                let addr = start(&after_call, template);
                let r = post(addr, "/v1/chat/completions", &body());
                let (finish, reasoning, content, calls) = message_of(&r, stream, &[]);
                assert_eq!(
                    (finish, reasoning.as_str(), content.as_str(), calls),
                    (
                        json!("tool_calls"),
                        "",
                        block.as_str(),
                        vec![json!({"name": "get_weather", "arguments": r#"{"city":"Paris"}"#})]
                    ),
                    "{at}"
                );
            }
        }
    }
}

/// The message a chat answer carries as `(finish, reasoning, content, calls)`, whole or streamed.
fn message_of(
    r: &common::Reply,
    stream: bool,
    markup: &[&str],
) -> (Value, String, String, Vec<Value>) {
    assert_eq!(r.status, 200, "{}", r.body);
    if stream {
        let (finish, m) = common::fold_stream(&r.body, markup).expect("no error event");
        return (
            finish,
            m["reasoning_content"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            m["content"].as_str().unwrap_or_default().to_owned(),
            m["calls"].as_array().cloned().unwrap_or_default(),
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
        m["tool_calls"]
            .as_array()
            .map(|a| a.iter().map(|tc| tc["function"].clone()).collect())
            .unwrap_or_default(),
    )
}

/// A reply to a prompt that ends in the answer block is content from its first byte: the model
/// is already inside a text block, so its text is the block's and its `<|end_message|>` closes it
/// (it is no content), and a call block after it is not stopped: the request reads no call
/// (`tool_choice: "none"`, the one request with tools that ends in the block), so the block stays
/// in `content` as the model wrote it, streamed and not. Mutant: a parser that starts between
/// blocks leaves the block's end in the content; a stop on any block header cuts the call block
/// out of it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_reply_in_the_answer_block_is_content() {
    let call = format!(
        "{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":\
         {{\"city\":\"Paris\"}}}}{E}"
    );
    for stream in [false, true] {
        let addr = start(&format!("Hello!{E}"), MINI);
        let mut body = plain_body(stream);
        body["reasoning_effort"] = json!("none");
        let (finish, reasoning, content, calls) =
            message_of(&post(addr, "/v1/chat/completions", &body), stream, &[H, E]);
        assert_eq!(
            (finish, reasoning.as_str(), content.as_str(), calls.len()),
            (json!("stop"), "", "Hello!", 0),
            "stream {stream}"
        );

        let addr = start(&format!("On it.{E}{call}"), MINI);
        let mut body = common::tool_body(tools(), stream);
        body["reasoning_effort"] = json!("none");
        body["tool_choice"] = json!("none");
        let (finish, reasoning, content, calls) =
            message_of(&post(addr, "/v1/chat/completions", &body), stream, &[]);
        assert_eq!(
            (finish, reasoning.as_str(), content.as_str(), calls.len()),
            (json!("stop"), "", format!("On it.{call}").as_str(), 0),
            "stream {stream}"
        );
    }
}

/// A request for no thinking ends where its answer block ends: the model's next block being a
/// thinking block (it thinks after the answer it was asked to give straight) or another text block
/// (the answer again) is cut, so `content` is the answer block's text alone, `reasoning_content`
/// is empty and the finish is `stop`, streamed and not; on `/v1/messages` the stop is the turn's
/// `end_turn` with no `stop_sequence`, while a stop sequence the client sent still reports as
/// one. Without the request for no thinking the same blocks are the reply's reasoning and
/// content (`hw_inkling2_reply_splits_into_blocks`), and a call block after the answer is not
/// stopped (`hw_inkling2_a_reply_in_the_answer_block_is_content`). Mutant: a server that does not
/// stop answers `BD` and the thinking as reasoning, and `AA`; one that stops on the thinking
/// block alone answers `AA`; one that reports the server's stop as a `stop_sequence` answers it
/// on `/v1/messages`.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_thinking_off_reply_ends_where_its_answer_block_ends() {
    let thinks =
        format!("B{E}{H}<|content_thinking|>The user wants a letter. D.{E}{H}<|content_text|>D{E}");
    let again = format!("A{E}{H}<|content_text|>A{E}");
    for (name, reply, answer) in [("think", &thinks, "B"), ("again", &again, "A")] {
        for stream in [false, true] {
            let addr = start(reply, MINI);
            let mut body = plain_body(stream);
            body["reasoning_effort"] = json!("none");
            let (finish, reasoning, content, calls) =
                message_of(&post(addr, "/v1/chat/completions", &body), stream, &[H, E]);
            assert_eq!(
                (finish, reasoning.as_str(), content.as_str(), calls.len()),
                (json!("stop"), "", answer, 0),
                "{name}, stream {stream}"
            );
        }
        let addr = start(reply, MINI);
        let r = post(
            addr,
            "/v1/messages",
            &json!({
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hi"}],
                "thinking": {"type": "disabled"},
            }),
        );
        assert_eq!(r.status, 200, "{name}: {}", r.body);
        let v = r.json();
        assert_eq!(
            (&v["content"], &v["stop_reason"], &v["stop_sequence"]),
            (
                &json!([{"type": "text", "text": answer}]),
                &json!("end_turn"),
                &Value::Null
            ),
            "{name}: {v}"
        );
    }
    let addr = start(&format!("Hello X more{E}"), MINI);
    let r = post(
        addr,
        "/v1/messages",
        &json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
            "stop_sequences": ["X"],
        }),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(
        (&v["stop_reason"], &v["stop_sequence"]),
        (&json!("stop_sequence"), &json!("X")),
        "{v}"
    );
}

/// A request for no thinking that carries tools may think and then call: the prompt the engine
/// receives is the template's effort-0 render with no answer block (the chat request's prompt ids
/// are the ones `/apply-template` renders, the answer block's two ids missing), where a request
/// with no tools still ends in the block; so a reply that thinks and then calls is served as
/// `reasoning_content` and `tool_calls` (the finish `tool_calls`), streamed and not, on every way
/// to ask for no thinking, on both templates, on `/v1/messages` (`thinking: disabled`, and an
/// `enabled` budget of 0) and on `/v1/responses` (`reasoning.effort: "none"`). A budget of 0 is the
/// switch there, not a refusal, and any other budget is still a 400. Mutant: a server that ends a
/// request with tools in the answer block stops the reply at its thinking block (no call, empty
/// reasoning) and renders the block's two ids; one that never appends it renders a request with
/// no tools without the block.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_thinking_off_request_with_tools_may_think_and_call() {
    let call = format!(
        "{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":\
         {{\"city\":\"Paris\"}}}}{E}"
    );
    let thinks = "The user wants the weather in Paris. I call get_weather.";
    let reply = format!("{H}<|content_thinking|>{thinks}{E}{call}");
    let want_call = json!({"name": "get_weather", "arguments": r#"{"city":"Paris"}"#});
    let offs = [
        json!({"reasoning_effort": "none"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"enable_thinking": false}),
        json!({"reasoning_budget": 0}),
    ];
    for template in [MINI, SMALL] {
        for stream in [false, true] {
            for off in &offs {
                let addr = start(&reply, template);
                let mut body = common::tool_body(tools(), stream);
                body.as_object_mut()
                    .expect("an object")
                    .extend(off.as_object().expect("an object").clone());
                let (finish, reasoning, content, calls) =
                    message_of(&post(addr, "/v1/chat/completions", &body), stream, &[H, E]);
                assert_eq!(
                    (finish, reasoning.as_str(), content.as_str(), &calls),
                    (json!("tool_calls"), thinks, "", &vec![want_call.clone()]),
                    "{off}, stream {stream}"
                );
            }
        }
    }

    // The prompt the engine receives: what the chat request holds is what `/apply-template`
    // renders for it, and only the request that reads no call ends in the answer block.
    let addr = start(&reply, MINI);
    let seen = |extra: Value| -> (u64, usize, bool) {
        let mut body = common::tool_body(tools(), false);
        body["reasoning_effort"] = json!("none");
        body["max_tokens"] = json!(64);
        body.as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        let r = post(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 200, "{extra}: {}", r.body);
        let held = r.json()["usage"]["prompt_tokens"].as_u64().expect("usage");
        body["return_prompt_ids"] = json!(true);
        let a = post(addr, "/apply-template", &body);
        assert_eq!(a.status, 200, "{extra}: {}", a.body);
        let a = a.json();
        let ids = a["prompt_ids"].as_array().expect("prompt ids").len();
        (
            held,
            ids,
            a["prompt"].as_str().expect("a prompt").ends_with(ANSWER),
        )
    };
    let (held, ids, ends) = seen(json!({}));
    assert_eq!((held, ends), (ids as u64, false), "tools: auto");
    let (held, ids_none, ends) = seen(json!({"tool_choice": "none"}));
    assert_eq!(
        (held, ends),
        (ids_none as u64, true),
        "tools: tool_choice none"
    );
    assert!(ids_none > ids, "the block adds ids: {ids_none} vs {ids}");
    let (held, ids_plain, ends) = seen(json!({"tools": null}));
    assert_eq!((held, ends), (ids_plain as u64, true), "no tools");
    assert!(ids_plain < ids, "the tools' own text: {ids_plain} vs {ids}");

    // `/v1/messages`: `thinking: disabled`, and an enabled budget of 0, are thinking off.
    let anthropic_tools = json!([{"name": "get_weather", "input_schema": {"type": "object",
        "properties": {"city": {"type": "string"}}}}]);
    for thinking in [
        json!({"type": "disabled"}),
        json!({"type": "enabled", "budget_tokens": 0}),
    ] {
        let r = post(
            addr,
            "/v1/messages",
            &json!({
                "max_tokens": 400,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": anthropic_tools,
                "thinking": thinking,
            }),
        );
        assert_eq!(r.status, 200, "{thinking}: {}", r.body);
        let v = r.json();
        assert_eq!(
            (&v["stop_reason"], &v["stop_sequence"]),
            (&json!("tool_use"), &Value::Null),
            "{thinking}: {v}"
        );
        let blocks = v["content"].as_array().expect("content");
        assert_eq!(
            blocks.iter().map(|b| b["type"].clone()).collect::<Vec<_>>(),
            vec![json!("thinking"), json!("tool_use")],
            "{thinking}: {v}"
        );
        assert_eq!(blocks[0]["thinking"], json!(thinks), "{thinking}");
        assert_eq!(blocks[1]["input"], json!({"city": "Paris"}), "{thinking}");
    }

    // `/v1/responses`: `reasoning.effort: "none"` is thinking off.
    let r = post(
        addr,
        "/v1/responses",
        &json!({
            "input": "Weather in Paris?",
            "reasoning": {"effort": "none"},
            "tools": [{"type": "function", "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "max_output_tokens": 400,
        }),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let call_item = v["output"]
        .as_array()
        .expect("output")
        .iter()
        .find(|i| i["type"] == "function_call")
        .unwrap_or_else(|| panic!("no function_call: {v}"));
    assert_eq!(
        (&call_item["name"], &call_item["arguments"]),
        (&json!("get_weather"), &json!(r#"{"city":"Paris"}"#)),
        "{v}"
    );

    // A budget other than 0 is still refused, tools or not.
    let mut body = common::tool_body(tools(), false);
    body["reasoning_budget"] = json!(5);
    let r = post(addr, "/v1/chat/completions", &body);
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("reasoning_budget 5 is not supported"),
        "{}",
        r.body
    );
}

/// `reasoning_budget` on Inkling 2 is 0 or -1: its thinking is a block of its own that the budget
/// tracker (which reads `<think>` spans) cannot see, so a budget of 0 is the request for no
/// thinking (the prompt ends in the answer block and the reply is content), -1 and no budget leave
/// the model unrestricted, and any other budget is a 400 naming the field, on chat and on
/// `/completion`, where a prompt that already ends in the answer block takes any budget as moot.
/// Mutant: a server that accepts the budget answers 200 and never spends it.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_a_budget_is_zero_or_refused() {
    let addr = start(&format!("Hello!{E}"), MINI);
    let chat = |extra: Value| {
        let mut body = plain_body(false);
        body.as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        post(addr, "/v1/chat/completions", &body)
    };
    let (_, reasoning, content, _) =
        message_of(&chat(json!({"reasoning_budget": 0})), false, &[H, E]);
    assert_eq!((reasoning.as_str(), content.as_str()), ("", "Hello!"));
    for extra in [
        json!({"reasoning_budget": -1}),
        json!({"reasoning_budget": null}),
    ] {
        let r = chat(extra.clone());
        assert_eq!(r.status, 200, "{extra}: {}", r.body);
    }
    let r = chat(json!({"reasoning_budget": 5}));
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("reasoning_budget 5 is not supported")
            && r.body.contains("\"param\":\"reasoning_budget\""),
        "{}",
        r.body
    );
    // A program that starts at once takes no budget on any family, and a request that asks for no
    // generation prompt leaves no prompt to end in the answer block.
    for extra in [
        json!({"reasoning_budget": 0, "response_format": {"type": "json_object"}}),
        json!({"reasoning_budget": 0, "tools": tools(), "tool_choice": "required"}),
    ] {
        let r = chat(extra.clone());
        assert_eq!(r.status, 400, "{extra}: {}", r.body);
        assert!(
            r.body
                .contains("reasoning_budget is not supported with structured output"),
            "{extra}: {}",
            r.body
        );
    }
    let r = chat(json!({"reasoning_budget": 0, "add_generation_prompt": false}));
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("reasoning_budget 0 is not supported")
            && r.body
                .contains("a chat request that asks for a generation prompt"),
        "{}",
        r.body
    );
    let raw = |prompt: &str| {
        post(
            addr,
            "/completion",
            &json!({"prompt": prompt, "n_predict": 4, "reasoning_budget": 3}),
        )
    };
    let r = raw("<|message_user|><|content_text|>Hi<|end_message|>");
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("reasoning_budget 3 is not supported"),
        "{}",
        r.body
    );
    let r = raw(&format!(
        "<|message_user|><|content_text|>Hi<|end_message|>{ANSWER}"
    ));
    assert_eq!(r.status, 200, "{}", r.body);
}

/// `/v1/messages/count_tokens`' `input_tokens` for a request body whose `extra` fields are added
/// to one user message.
fn counted(addr: std::net::SocketAddr, extra: Value) -> u64 {
    let mut body = json!({"messages": [{"role": "user", "content": "Hello"}]});
    body.as_object_mut()
        .expect("an object")
        .extend(extra.as_object().expect("an object").clone());
    let r = post(addr, "/v1/messages/count_tokens", &body);
    assert_eq!(r.status, 200, "{extra}: {}", r.body);
    r.json()["input_tokens"].as_u64().expect("input_tokens")
}

/// Anthropic's `thinking: {"type": "disabled"}` is thinking off like the chat path's other
/// switches: the prompt it renders is the one `chat_template_kwargs.enable_thinking: false`
/// renders (the effort-0 prompt that ends in the answer block, counted by `count_tokens`), the
/// reply is a text block from its first byte with no thinking block before it, and one that
/// also sends `enable_thinking: true` in the kwargs is a 400 naming both. Mutant: a conversion
/// that drops `disabled` leaves the prompt as it was, so the count moves and the block's end
/// stays in the reply's text.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_messages_thinking_disabled_is_thinking_off() {
    let addr = start(&format!("Hello!{E}"), MINI);
    let ask = |extra: Value| {
        let mut body =
            json!({"max_tokens": 64, "messages": [{"role": "user", "content": "Hello"}]});
        body.as_object_mut()
            .expect("an object")
            .extend(extra.as_object().expect("an object").clone());
        post(addr, "/v1/messages", &body)
    };
    let r = ask(json!({"thinking": {"type": "disabled"}}));
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.json()["content"],
        json!([{"type": "text", "text": "Hello!"}])
    );
    let off = counted(addr, json!({"thinking": {"type": "disabled"}}));
    assert_eq!(
        off,
        counted(
            addr,
            json!({"chat_template_kwargs": {"enable_thinking": false}})
        )
    );
    assert!(off > counted(addr, json!({})), "{off}");
    assert_eq!(
        counted(addr, json!({"thinking": {"type": "adaptive"}})),
        counted(addr, json!({}))
    );
    let r = ask(json!({
        "thinking": {"type": "disabled"},
        "chat_template_kwargs": {"enable_thinking": true},
    }));
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(
        r.body.contains("thinking.type is disabled") && r.body.contains("opposite thinking"),
        "{}",
        r.body
    );
}

/// `thinking: {"type": "enabled", "budget_tokens": N}` on Inkling 2 is not refused: clients send
/// it on every request, and no tracker closes this model's thinking block, so the request runs
/// with the thinking the template has, unbounded (the thinking block and the text block both
/// come back), and the prompt is the one a request with no `thinking` renders. Mutant: a
/// conversion that keeps the budget is the chat path's 400.
#[test]
#[ignore = "gate: just gate-serve"]
fn hw_inkling2_messages_enabled_budget_is_not_refused() {
    let reply = format!("{H}<|content_thinking|>Greet back.{E}{H}<|content_text|>Hello!{E}");
    let addr = start(&reply, MINI);
    for budget in [2048, 1] {
        let r = post(
            addr,
            "/v1/messages",
            &json!({
                "max_tokens": 400,
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": {"type": "enabled", "budget_tokens": budget},
            }),
        );
        assert_eq!(r.status, 200, "{budget}: {}", r.body);
        assert_eq!(
            r.json()["content"],
            json!([
                {"type": "thinking", "thinking": "Greet back.", "signature": ""},
                {"type": "text", "text": "Hello!"},
            ]),
            "{budget}"
        );
    }
    assert_eq!(
        counted(
            addr,
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})
        ),
        counted(addr, json!({}))
    );
}
