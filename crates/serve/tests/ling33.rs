//! Gate: Ling 3.3's chat and tool calls on its own template (`crates/jinja/tests/fixtures/ling33-chat-template.jinja`, the
//! publisher's file byte for byte; its renders against jinja2's are the jinja crate's test). The template teaches an
//! assistant turn:
//!
//! ```text
//! <role>ASSISTANT</role>
//! <think>REASONING</think>CONTENT
//! <tool_call>NAME
//! <arg_key>KEY</arg_key>
//! <arg_value>VALUE</arg_value>
//! </tool_call>
//! <tool_call>…</tool_call><|role_end|>
//! ```
//!
//! GLM's tags, a line each ([`KvSpelling::GlmLines`]): the line feed before a call is the template's, there only where content
//! or another call stands before it. The generation prompt ends `<think>` (the model starts inside the span), or
//! `<think></think>` with `enable_thinking` false.

mod common;

use std::sync::Arc;

use common::{kv_scan as scan, kv_tools as tools, msg, post, tool_call as call};
use gguf::Value as Gguf;
use gguf::arch::bailingmoe3::MEDIA_TOKENS;
use serde_json::{Value, json};
use serve::dsml::{ChatParser, MarkupError, Message, ToolFormat};
use serve::glmxml::{KvError, KvSpelling};
use serve::reasoning::ReasoningFormat;
use serve::vocab::Vocab;
use serve::{
    ChatTemplate, Engine, EngineError, MockEngine, MockTokenizer, ScriptedEngine, Server,
    ServerConfig, Tokenizer,
};

const TEMPLATE: &str = include_str!("../../jinja/tests/fixtures/ling33-chat-template.jinja");

/// The prompt of one user turn, thinking on: the model starts inside the span.
const ON: &str = "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think>";
/// The same with thinking off: the template closes the span it opens.
const OFF: &str = "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>";

const ONE_CALL: &str = "Need the weather.</think><tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>Seoul</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";
const TWO_CALLS: &str = "Both.</think>Checking both.\n<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>Seoul</arg_value>\n</tool_call>\n<tool_call>get_time\n</tool_call>";
const BARE_TWO: &str = "Both.</think><tool_call>get_time\n</tool_call>\n<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>서울</arg_value>\n</tool_call>";
const NOTE: &str = "Write it.</think><tool_call>save_note\n<arg_key>filter</arg_key>\n<arg_value>{\"n\": [1, 2], \"q\": \"서울 ☃\"}</arg_value>\n<arg_key>text</arg_key>\n<arg_value>a<b & \"c\"\n  </tool\n</arg_value>\n</tool_call>";

/// `(name, prompt, format, raw output, expected message)`.
fn fixtures() -> Vec<(
    &'static str,
    &'static str,
    ReasoningFormat,
    &'static str,
    Message,
)> {
    use ReasoningFormat::Deepseek;
    let weather = |i, args: &str| call(i, "get_weather", args);
    let time = |i| call(i, "get_time", "{}");
    vec![
        (
            "one call right after the span",
            ON,
            Deepseek,
            ONE_CALL,
            msg(
                "Need the weather.",
                "",
                vec![weather(0, r#"{"location":"Seoul","days":3}"#)],
            ),
        ),
        (
            "content, then two calls: no line feed of theirs is content",
            ON,
            Deepseek,
            TWO_CALLS,
            msg(
                "Both.",
                "Checking both.",
                vec![weather(0, r#"{"location":"Seoul"}"#), time(1)],
            ),
        ),
        (
            "two calls and no content",
            ON,
            Deepseek,
            BARE_TWO,
            msg(
                "Both.",
                "",
                vec![time(0), weather(1, r#"{"location":"서울"}"#)],
            ),
        ),
        (
            "an object value, a string with markup and line ends of its own",
            ON,
            Deepseek,
            NOTE,
            msg(
                "Write it.",
                "",
                vec![call(
                    0,
                    "save_note",
                    r#"{"filter":{"n":[1,2],"q":"서울 ☃"},"text":"a<b & \"c\"\n  </tool\n"}"#,
                )],
            ),
        ),
        (
            "thinking off",
            OFF,
            Deepseek,
            "It is noon.\n<tool_call>get_time\n</tool_call>",
            msg("", "It is noon.", vec![time(0)]),
        ),
        (
            "one line feed before a call is the template's, the others are content",
            OFF,
            Deepseek,
            "A\n\n\n<tool_call>get_time\n</tool_call>",
            msg("", "A\n\n", vec![time(0)]),
        ),
        (
            "line ends that no call follows are content",
            OFF,
            Deepseek,
            "A\n\nB\n",
            msg("", "A\n\nB\n", vec![]),
        ),
        (
            "text after a call is content, its line feed too",
            OFF,
            Deepseek,
            "<tool_call>get_time\n</tool_call>\nDone.",
            msg("", "\nDone.", vec![time(0)]),
        ),
        (
            "the tags with no line feeds, as GLM writes them",
            OFF,
            Deepseek,
            "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Seoul</arg_value></tool_call>",
            msg("", "", vec![weather(0, r#"{"location":"Seoul"}"#)]),
        ),
    ]
}

/// Markup that is no call: `(name, raw output, the error)`.
fn malformed() -> Vec<(&'static str, &'static str, KvError)> {
    vec![
        (
            "a value with no key",
            "x</think>\n<tool_call>get_time\n<arg_value>1</arg_value>\n</tool_call>",
            KvError::Unexpected {
                index: 0,
                name: "get_time".to_owned(),
                expected: "<arg_key> or </tool_call>".to_owned(),
                found: "<arg_value>1</arg_value>\n".to_owned(),
            },
        ),
        (
            "a call the generation ends inside",
            "x</think><tool_call>get_time\n",
            KvError::Unterminated {
                index: 0,
                close: "</tool_call>",
                text: "<tool_call>get_time\n".to_owned(),
            },
        ),
    ]
}

/// Feeds `pieces` one by one; the deltas' sum, checked against the message.
fn streamed(
    prompt: &str,
    format: ReasoningFormat,
    pieces: &[&str],
) -> Result<Message, MarkupError> {
    let mut p = ChatParser::with_tools(prompt, format, scan(KvSpelling::GlmLines));
    common::sum_deltas(&mut p, pieces)
}

/// The template's rendered call, not its source, says each tag stands on a line of its own.
#[test]
fn the_template_names_the_lined_spelling() {
    let lines = ToolFormat::KvMarkup(KvSpelling::GlmLines);
    assert_eq!(ToolFormat::of_template(TEMPLATE), lines);
    let parsed = ChatTemplate::parse(TEMPLATE).expect("the template parses");
    assert_eq!(ToolFormat::of_chat_template(&parsed), lines);
}

#[test]
fn replies_parse_to_their_messages() {
    common::check_fixtures(fixtures(), streamed);
    common::check_malformed(malformed(), |pieces| {
        streamed(ON, ReasoningFormat::Deepseek, pieces)
    });
}

/// A message, or an error, never depends on how the text was cut: a line feed that may be a call's is held until
/// what follows says.
#[test]
fn a_reply_does_not_depend_on_its_pieces() {
    common::check_chunking(
        fixtures(),
        malformed(),
        (ON, ReasoningFormat::Deepseek),
        streamed,
    );
}

/// What the parser reads out of a reply renders back, as the history's assistant turn, to the reply's own bytes: the
/// next request's prompt continues the slot's text.
#[test]
fn a_parsed_reply_renders_back_to_itself() {
    let t = ChatTemplate::parse(TEMPLATE).expect("the template parses");
    for raw in [ONE_CALL, TWO_CALLS, BARE_TWO, NOTE] {
        let m = streamed(ON, ReasoningFormat::Deepseek, &[raw]).expect("parses");
        let calls: Vec<Value> = m
            .calls
            .iter()
            .map(|c| {
                let args: Value = serde_json::from_str(&c.arguments).expect("JSON");
                json!({"type": "function", "function": {"name": c.name, "arguments": args}})
            })
            .collect();
        let vars = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": m.content, "reasoning_content": m.reasoning, "tool_calls": calls},
        ]});
        let Value::Object(vars) = vars else {
            unreachable!()
        };
        assert_eq!(
            t.render(&vars).expect("renders"),
            format!("{ON}{raw}<|role_end|>")
        );
    }
}

/// `/apply-template`'s prompt for `body`.
fn prompt(addr: std::net::SocketAddr, body: &Value) -> String {
    let r = post(addr, "/apply-template", body);
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["prompt"].as_str().expect("a prompt").to_owned()
}

/// Thinking is on unless the request says otherwise, in each spelling the server takes for it.
#[test]
fn a_request_turns_thinking_off() {
    let addr = common::start_templated(Box::new(MockEngine::new(4096)), TEMPLATE);
    let with = |more: Value| {
        let mut b = json!({"messages": [{"role": "user", "content": "hi"}]});
        b.as_object_mut()
            .expect("an object")
            .extend(more.as_object().expect("an object").clone());
        prompt(addr, &b)
    };
    assert_eq!(with(json!({})), ON);
    for on in [
        json!({"chat_template_kwargs": {"enable_thinking": true}}),
        json!({"reasoning_effort": "high"}),
    ] {
        assert_eq!(with(on.clone()), ON, "{on}");
    }
    for off in [
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"reasoning_effort": "none"}),
    ] {
        assert_eq!(with(off.clone()), OFF, "{off}");
    }
}

/// A chat with tools through the server, whole and streamed: the reply's reasoning, content and calls apart, and the
/// results of two calls handed to the template by id.
#[test]
fn a_chat_calls_its_tools() {
    let addr = common::start_templated(Box::new(ScriptedEngine::new(4096, TWO_CALLS)), TEMPLATE);
    let r = post(
        addr,
        "/v1/chat/completions",
        &common::tool_body(tools(), false),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    assert_eq!(c["message"]["reasoning_content"], "Both.", "{v}");
    assert_eq!(c["message"]["content"], "Checking both.", "{v}");
    let calls = c["message"]["tool_calls"].as_array().expect("tool_calls");
    let functions: Vec<&Value> = calls.iter().map(|c| &c["function"]).collect();
    assert_eq!(
        functions,
        [
            &json!({"name": "get_weather", "arguments": r#"{"location":"Seoul"}"#}),
            &json!({"name": "get_time", "arguments": "{}"}),
        ]
    );
    let r = post(
        addr,
        "/v1/chat/completions",
        &common::tool_body(tools(), true),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let (finish, folded) =
        common::fold_stream(&r.body, &["<tool_call>", "<arg_key>"]).expect("no error event");
    assert_eq!(finish, "tool_calls");
    assert_eq!(folded["reasoning_content"], "Both.");
    assert_eq!(folded["content"], "Checking both.");
    assert_eq!(folded["calls"], json!(functions));

    // The history as a client sends it back: arguments as text, the results in the other order.
    let result = |i: usize, text: &str| json!({"role": "tool", "tool_call_id": calls[i]["id"], "content": text});
    let text = prompt(
        addr,
        &json!({"messages": [
            {"role": "user", "content": "hi"},
            c["message"],
            result(1, "12:00"),
            result(0, "Rain"),
        ]}),
    );
    let want = format!(
        "{ON}{TWO_CALLS}<|role_end|><role>OBSERVATION</role>\n<tool_response>\nRain\n</tool_response>\n<tool_response>\n\
         12:00\n</tool_response><|role_end|><role>ASSISTANT</role>\n<think>"
    );
    assert_eq!(text, want);
}

/// The seat reads text: an image or a video in a chat is refused by its name before a prompt is made, in the parts
/// the template itself would take.
#[test]
fn media_is_refused_by_name() {
    let addr = common::start_templated(Box::new(MockEngine::new(4096)), TEMPLATE);
    let url = json!({"url": "data:image/png;base64,AAAA"});
    for (part, want) in [
        (json!({"type": "image_url", "image_url": url}), "image"),
        (json!({"type": "video_url", "video_url": url}), "video"),
    ] {
        let body = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What?"}, part]}]});
        let r = post(addr, "/v1/chat/completions", &body);
        assert_eq!(r.status, 400, "{}", r.body);
        let want = format!("{want} input is not supported: this server reads text only");
        assert!(r.body.contains(&want), "{}", r.body);
    }
}

/// A server on the template over the mock with a prompt cache, its prompts held to a rule ([`Server::with_prompt_rule`])
/// that refuses `~`, whose id is given with the address.
fn held_to_a_rule() -> (std::net::SocketAddr, u32) {
    let [pad] = MockTokenizer.encode("~")[..] else {
        panic!("the mock's vocabulary has an id a byte");
    };
    let config = ServerConfig {
        model_alias: "mock".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: TEMPLATE.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: std::time::Duration::from_secs(1),
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let engine = MockEngine::new(4096).with_slots(1).with_cache_ram(1 << 26);
    let addr = Server::bind("127.0.0.1:0", Box::new(engine), config)
        .expect("binds")
        .with_prompt_rule(Box::new(move |ids| {
            match ids.iter().position(|&id| id == pad) {
                Some(at) => Err(format!("id {pad} at position {at} is a placeholder")),
                None => Ok(()),
            }
        }))
        .spawn()
        .expect("spawns");
    (addr, pad)
}

/// A raw prompt is held to the seat's rule, its text and its ids alike and a prompt that mixes both: a refused one is a
/// 400 in the rule's words, and any other runs.
#[test]
fn a_raw_prompt_is_held_to_the_seats_rule() {
    let (addr, pad) = held_to_a_rule();
    let [a, b] = MockTokenizer.encode("ab")[..] else {
        panic!("the mock's vocabulary has an id a byte");
    };
    let ask = |path: &str, prompt: Value| {
        post(
            addr,
            path,
            &json!({"prompt": prompt, "n_predict": 1, "max_tokens": 1}),
        )
    };
    for path in ["/completion", "/v1/completions"] {
        for prompt in [json!("ab~"), json!([a, b, pad]), json!(["a", b, pad])] {
            let r = ask(path, prompt.clone());
            assert_eq!(r.status, 400, "{path} {prompt}: {}", r.body);
            assert!(
                r.body
                    .contains(&format!("id {pad} at position 2 is a placeholder")),
                "{path} {prompt}: {}",
                r.body
            );
        }
        let r = ask(path, json!("abc"));
        assert_eq!(r.status, 200, "{path}: {}", r.body);
    }
}

/// So is a chat's whole prompt, whoever wrote the text in it: the mock's guard marks nothing, so the id reaches the rule.
/// Mutant: the rule not asked of a chat's ids, a 200.
#[test]
fn a_chat_is_held_to_the_seats_rule() {
    let (addr, pad) = held_to_a_rule();
    let ask = |past: &str| {
        let body = json!({"max_tokens": 1, "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": past},
            {"role": "user", "content": "go on"},
        ]});
        post(addr, "/v1/chat/completions", &body)
    };
    let r = ask("ab~");
    assert_eq!(r.status, 400, "{}", r.body);
    let e = &r.json()["error"];
    assert_eq!(e["param"], "messages", "{e}");
    assert!(
        e["message"]
            .as_str()
            .is_some_and(|m| m.contains(&format!("id {pad} at position "))),
        "{e}"
    );
    let r = ask("abc");
    assert_eq!(r.status, 200, "{}", r.body);
}

/// And so is the prompt a cache fork appends, after a slot's sequence, after a named cache and after nothing: the refused
/// fork keeps no cache. Mutant: the rule not asked at any one of the three, a 200 there.
#[test]
fn an_appended_prompt_is_held_to_the_seats_rule() {
    let (addr, pad) = held_to_a_rule();
    let fork = |name: &str, from: &Value, text: &str| {
        let body = json!({"name": name, "from": from, "append": {"prompt": text}});
        post(addr, "/cache/fork", &body)
    };
    let r = fork("base", &Value::Null, "base");
    assert_eq!(r.status, 200, "{}", r.body);
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": "a prompt", "n_predict": 1}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    for (name, from) in [
        ("after-slot", json!({"slot": 0})),
        ("after-base", json!("base")),
        ("after-nothing", Value::Null),
    ] {
        let r = fork(name, &from, "ab~");
        assert_eq!(r.status, 400, "{name}: {}", r.body);
        let e = &r.json()["error"];
        assert_eq!(e["param"], "append", "{name}: {e}");
        assert!(
            e["message"]
                .as_str()
                .is_some_and(|m| m.contains(&format!("id {pad} at position 2 is a placeholder"))),
            "{name}: {e}"
        );
        // The name is free: the refused fork made nothing under it.
        let r = fork(name, &from, "abc");
        assert_eq!(r.status, 200, "{name}: {}", r.body);
    }
}

/// The markers of the publisher's vocabulary the template writes, `true` a control token, from id [`FIRST`] on.
const MARKERS: [(&str, bool); 15] = [
    ("<|startoftext|>", true),
    ("<|endoftext|>", true),
    ("<|role_end|>", true),
    ("<role>", true),
    ("</role>", true),
    ("<think>", false),
    ("</think>", false),
    ("<tool_call>", false),
    ("</tool_call>", false),
    ("<tool_response>", false),
    ("</tool_response>", false),
    ("<arg_key>", false),
    ("</arg_key>", false),
    ("<arg_value>", false),
    ("</arg_value>", false),
];

/// The first marker's id: an id a byte and one merge come before it.
const FIRST: u32 = 257;

/// The media placeholders' ids, in [`MEDIA_TOKENS`]' order: the vocabulary's last.
fn media_ids() -> std::ops::Range<u32> {
    let first = FIRST + MARKERS.len() as u32;
    first..first + MEDIA_TOKENS.len() as u32
}

/// Ling's vocabulary in small, as the seat serves it: its placeholders the ids the program does not read.
fn small_vocabulary() -> Vocab {
    let mut tokens: Vec<String> = tokenizer::byte_to_cpt_table()
        .into_iter()
        .map(|c| {
            char::from_u32(c)
                .expect("a GPT-2 alphabet code point")
                .to_string()
        })
        .collect();
    tokens.push("ab".to_owned());
    let mut types = vec![1i32; tokens.len()];
    for (token, control) in MARKERS.into_iter().chain(MEDIA_TOKENS.map(|t| (t, true))) {
        tokens.push(token.to_owned());
        types.push(if control { 3 } else { 4 });
    }
    let strings = |v: Vec<String>| Gguf::Array(v.into_iter().map(Gguf::String).collect());
    let key = |k: &str, v: Gguf| (format!("tokenizer.ggml.{k}"), v);
    let keys = [
        key("model", Gguf::String("gpt2".to_owned())),
        key("pre", Gguf::String("qwen2".to_owned())),
        key("tokens", strings(tokens)),
        key(
            "token_type",
            Gguf::Array(types.into_iter().map(Gguf::I32).collect()),
        ),
        key("merges", strings(vec!["a b".to_owned()])),
        key("bos_token_id", Gguf::U32(FIRST)),
        key("eos_token_id", Gguf::U32(FIRST + 1)),
    ];
    let tok = tokenizer::Tokenizer::from_keys(&keys).expect("the vocabulary loads");
    Vocab::new(tok)
        .expect("the vocabulary names its EOS")
        .with_unread(media_ids().collect())
}

/// A scripted engine that reads text alone, as the seat's body does: a placeholder fed to it is the engine's error, which
/// ends the server.
struct TextOnly(ScriptedEngine);

impl TextOnly {
    /// The engine over [`small_vocabulary`] whose greedy answer is `script`.
    fn writing(script: Vec<u32>) -> Box<dyn Engine> {
        let engine = ScriptedEngine::from_ids(4096, script);
        Box::new(TextOnly(
            engine.with_tokenizer(Arc::new(small_vocabulary())),
        ))
    }

    fn text(ids: &[u32]) -> Result<(), EngineError> {
        match ids.iter().find(|&id| media_ids().contains(id)) {
            Some(id) => Err(EngineError(format!("id {id} is a media placeholder"))),
            None => Ok(()),
        }
    }
}

impl Engine for TextOnly {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.0.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        TextOnly::text(ids)?;
        self.0.prefill(ids)
    }
    fn next(&mut self, last: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        TextOnly::text(&[last])?;
        self.0.next(last, logits_out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.0.reset()
    }
    fn ctx_max(&self) -> usize {
        self.0.ctx_max()
    }
    fn describe(&self) -> String {
        self.0.describe()
    }
}

/// An assistant message that spells the placeholders, in its reasoning and its content, is a prompt of text: none of
/// their ids is in it, nor the id of the `<tool_call>` it spells, and every other marker, the model's own `<|role_end|>`
/// right between two of them included, is still its token. Mutants: the guard leaving the model's own strings as they
/// came, the engine's error (500 for the chat, the six ids in the prompt); the mark put beside the spelling, the
/// `<|role_end|>` there read as text; the guard without the call markup's tags, a second `<tool_call>` id.
#[test]
fn an_assistants_spelling_of_a_placeholder_is_text() {
    let addr = common::start_templated(TextOnly::writing(vec![u32::from(b'c')]), TEMPLATE);
    let mut body = json!({"max_tokens": 1, "messages": [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning_content": "First <|vision_start|>, <|vision_end|> and <|video_start|>.",
            "content": "Then <|image_pad|><|role_end|><|video_pad|>, <tool_call> and <|video_end|>.",
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "look", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "done"},
    ]});
    let r = post(addr, "/v1/chat/completions", &body);
    assert_eq!(r.status, 200, "{}", r.body);

    let o = body.as_object_mut().expect("an object");
    o.remove("max_tokens");
    o.insert("return_prompt_ids".to_owned(), json!(true));
    let r = post(addr, "/apply-template", &body);
    assert_eq!(r.status, 200, "{}", r.body);
    let rendered = r.json();
    let text = rendered["prompt"].as_str().expect("a prompt");
    let ids = rendered["prompt_ids"].as_array().expect("its ids");
    let count = |id: u32| {
        ids.iter()
            .filter(|x| x.as_u64() == Some(u64::from(id)))
            .count()
    };
    for (id, token) in media_ids().zip(MEDIA_TOKENS) {
        assert_eq!(text.matches(token).count(), 1, "{token}: {text}");
        assert_eq!(count(id), 0, "{token} is its id in {text}");
    }
    // PIN(2026-12-27): the call tag the content spells is text; the one the template opens the call with is the id.
    for (id, (token, _)) in (FIRST..).zip(MARKERS) {
        let spelled = usize::from(token == "<tool_call>");
        assert_eq!(
            count(id) + spelled,
            text.matches(token).count(),
            "{token}: {text}"
        );
    }
}

/// An answer ends where the model chooses a placeholder, by itself or by the request's `logit_bias`, and the id is never
/// fed; under `ignore_eos` it is not chosen at all, whatever its bias. Mutant: the vocabulary's stops without the ids its
/// program does not read, the engine's error (500) in all three.
#[test]
fn an_answer_ends_where_the_model_chooses_a_placeholder() {
    let (c, d) = (u32::from(b'c'), u32::from(b'd'));
    let ask = |script: Vec<u32>, more: Value| {
        let addr = common::start_templated(TextOnly::writing(script), TEMPLATE);
        let mut body = json!({"prompt": "hi", "n_predict": 4, "temperature": 0});
        body.as_object_mut()
            .expect("an object")
            .extend(more.as_object().expect("an object").clone());
        let r = post(addr, "/completion", &body);
        assert_eq!(r.status, 200, "{more}: {}", r.body);
        let out = r.json();
        json!([out["content"], out["stop_type"]])
    };
    for pad in media_ids() {
        assert_eq!(
            ask(vec![c, pad, d], json!({})),
            json!(["c", "eos"]),
            "{pad}"
        );
        let bias = json!({(pad.to_string()): 100});
        assert_eq!(
            ask(vec![c; 8], json!({"logit_bias": bias})),
            json!(["", "eos"]),
            "{pad}"
        );
        assert_eq!(
            ask(vec![c; 8], json!({"logit_bias": bias, "ignore_eos": true})),
            json!(["cccc", "limit"]),
            "{pad}"
        );
    }
}
