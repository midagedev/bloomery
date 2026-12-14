use gguf::Value as GgufValue;
use jinja::ChatTemplate;
use serde_json::{Map, Value, json};

use super::{
    AuditOutcome, CursorError, CursorRecord, Digest, KvKey, MismatchGuard, PrefixSkeleton,
    SkeletonRole, SkeletonTurn, TailPolicy, TailPreparation, TailRender, TokenCount,
    render_messages, render_tail, render_tail_guarded,
};
use crate::engine::Tokenizer as _;
use crate::media::{Held, ImageKey, MediaSpan};
use crate::vocab::Vocab;

// ------------------------------------------------------------------ fixture table (all 24 .jinja files)

struct Fixture {
    name: &'static str,
    source: &'static str,
    preparation: Option<TailPreparation>,
    supports_images: bool,
    supports_add_vision_id: bool,
    /// Requires `tool_call.arguments` as parsed JSON objects rather than JSON strings.
    object_arguments: bool,
    /// Refuses empty `messages` or conversations with no `user` message.
    needs_user: bool,
    /// Supports consecutive user messages (Mistral merges them, which is valid).
    allows_consecutive_users: bool,
}

const ALL_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "qwen38",
        source: include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: true,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "qwen36",
        source: include_str!("../tests/fixtures/qwen36-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: true,
        object_arguments: true,
        needs_user: true,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "qwen3",
        source: include_str!("../tests/fixtures/qwen3-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "qwen3-instruct-2507",
        source: include_str!("../tests/fixtures/qwen3-instruct-2507-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "qwen3coder",
        source: include_str!("../tests/fixtures/qwen3coder-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "v41-official",
        source: include_str!("templates/v41-official.jinja"),
        preparation: Some(crate::v41::prepare_messages),
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: false,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "v41",
        source: include_str!("../tests/fixtures/v41-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "v41-dsml-spaced",
        source: include_str!("../tests/fixtures/v41-dsml-spaced-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "glm5",
        source: include_str!("../tests/fixtures/glm5-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "mimo",
        source: include_str!("../tests/fixtures/mimo-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "ernie55",
        source: include_str!("templates/ernie55.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "ergo",
        source: include_str!("../tests/fixtures/ergo-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "hy4",
        source: include_str!("../tests/fixtures/hy4-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: true,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "inkling2-mini",
        source: include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "inkling2-small",
        source: include_str!("../tests/fixtures/inkling2-small-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "minimaxm31",
        source: include_str!("../tests/fixtures/minimaxm31-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "mistral-large4",
        source: include_str!("../tests/fixtures/mistral-large4-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: false,
        needs_user: true,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "musespark",
        source: include_str!("../tests/fixtures/musespark-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "nemotron",
        source: include_str!("../tests/fixtures/nemotron-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "nemotron-bolt",
        source: include_str!("../tests/fixtures/nemotron-bolt-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "nemotron-super",
        source: include_str!("../tests/fixtures/nemotron-super-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "solar",
        source: include_str!("../tests/fixtures/solar-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "lfm3",
        source: include_str!("../../jinja/tests/fixtures/lfm3-chat-template.jinja"),
        preparation: None,
        supports_images: true,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: false,
        allows_consecutive_users: true,
    },
    Fixture {
        name: "raon",
        source: include_str!("../../jinja/tests/fixtures/raon-chat-template.jinja"),
        preparation: None,
        supports_images: false,
        supports_add_vision_id: false,
        object_arguments: true,
        needs_user: true,
        allows_consecutive_users: true,
    },
];

// ------------------------------------------------------------------ deterministic helpers

fn sample_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "description": "City name" }
                    },
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path" }
                    },
                    "required": ["path"]
                }
            }
        }
    ])
}

fn base_vars(with_tools: bool, extra: &[(&str, Value)]) -> Map<String, Value> {
    let mut vars = Map::new();
    vars.insert("bos_token".to_owned(), Value::String("<bos>".to_owned()));
    vars.insert("eos_token".to_owned(), Value::String("<eos>".to_owned()));
    if with_tools {
        vars.insert("tools".to_owned(), sample_tools());
    }
    for (k, v) in extra {
        vars.insert((*k).to_owned(), v.clone());
    }
    vars
}

fn msg_sys(text: &str) -> Value {
    json!({ "role": "system", "content": text })
}

fn msg_user(text: &str) -> Value {
    json!({ "role": "user", "content": text })
}

fn msg_user_images(text: &str, n_images: usize) -> Value {
    let mut parts = Vec::with_capacity(n_images + 1);
    for _ in 0..n_images {
        parts.push(json!({ "type": "image" }));
    }
    parts.push(json!({ "type": "text", "text": text }));
    json!({ "role": "user", "content": parts })
}

fn msg_asst(text: &str, reasoning: Option<&str>) -> Value {
    let mut m = Map::new();
    m.insert("role".to_owned(), json!("assistant"));
    m.insert("content".to_owned(), json!(text));
    if let Some(r) = reasoning {
        m.insert("reasoning_content".to_owned(), json!(r));
    }
    Value::Object(m)
}

fn msg_asst_calls(
    text: &str,
    reasoning: Option<&str>,
    calls: &[(&str, &str, Value)],
    object_arguments: bool,
) -> Value {
    let mut m = Map::new();
    m.insert("role".to_owned(), json!("assistant"));
    m.insert("content".to_owned(), json!(text));
    if let Some(r) = reasoning {
        m.insert("reasoning_content".to_owned(), json!(r));
    }
    let tc: Vec<Value> = calls
        .iter()
        .map(|(id, name, args)| {
            let encoded = if object_arguments {
                args.clone()
            } else {
                Value::String(args.to_string())
            };
            json!({
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": encoded }
            })
        })
        .collect();
    m.insert("tool_calls".to_owned(), Value::Array(tc));
    Value::Object(m)
}

fn msg_tool(call_id: &str, output: &str) -> Value {
    json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": output
    })
}

/// Outcome of comparing `render_tail(skeleton(prefix), tail)` against the exact suffix of the
/// full render at the `rewrite` boundary (`render(prefix, bare)` -> `render(prefix + tail, gen)`).
#[derive(Debug, PartialEq, Eq)]
enum CheckResult {
    /// Full render preserves `render(prefix, bare)` as a prefix AND `render_tail` equals the exact suffix.
    Holds,
    /// Full render retroactively mutated `prefix` (Condition A fails), AND `render_tail` caught it
    /// cleanly with `Err(CursorError::PrefixUnstable)` (no silent wrong output).
    PrefixMutatedCaught,
    /// Full render retroactively mutated `prefix`, and `render_tail` returned `Ok` (silent mismatch!).
    PrefixMutatedSilent { tail_skel: String },
    /// Full render preserved `prefix`, but `render_tail` failed or produced a different suffix!
    TailMismatch {
        expected: String,
        got: Result<String, String>,
    },
}

fn check_case(
    fixture: &Fixture,
    template: &ChatTemplate,
    prefix: &[Value],
    tail: &[Value],
    vars: &Map<String, Value>,
) -> CheckResult {
    let opts = TailRender {
        template,
        preparation: fixture.preparation,
        vars,
        add_generation_prompt: true,
    };
    let full_prefix =
        render_messages(prefix.to_vec(), false, &opts).expect("full bare prefix must render");
    let mut combined = prefix.to_vec();
    combined.extend(tail.iter().cloned());
    let full_all = render_messages(combined, true, &opts).expect("full prefix + tail must render");

    let skel = PrefixSkeleton::from_messages(prefix).expect("skeleton extraction must succeed");
    let skel_res = render_tail(&skel, tail, &opts);

    match full_all.strip_prefix(&full_prefix) {
        Some(expected_suffix) => match skel_res {
            Ok(got) if got == expected_suffix => CheckResult::Holds,
            Ok(got) => CheckResult::TailMismatch {
                expected: expected_suffix.to_owned(),
                got: Ok(got),
            },
            Err(e) => CheckResult::TailMismatch {
                expected: expected_suffix.to_owned(),
                got: Err(e.to_string()),
            },
        },
        None => match skel_res {
            Err(CursorError::PrefixUnstable) => CheckResult::PrefixMutatedCaught,
            Ok(tail_skel) => CheckResult::PrefixMutatedSilent { tail_skel },
            Err(e) => panic!(
                "{}: unexpected error when prefix mutated: {e}",
                fixture.name
            ),
        },
    }
}

/// Deterministic xorshift64 PRNG for property testing.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn bool(&mut self) -> bool {
        self.next() & 1 == 1
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

/// A named conversation test case `(label, prefix, tail, with_tools)`.
struct Case {
    label: String,
    prefix: Vec<Value>,
    tail: Vec<Value>,
    with_tools: bool,
}

/// Builds a rich deterministic suite + randomized property cases for one fixture.
///
/// `include_tool_loop_close`: whether to include multi-step tool loops closed by a new `user`
/// message (the exact scenario that fails Condition A on templates stripping `<think>` before
/// the last user query).
fn build_cases(f: &Fixture, include_tool_loop_close: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    let oa = f.object_arguments;

    // 1. Systematic grid: system/no-system x tools/no-tools x reasoning/no-reasoning x consecutive users
    for has_sys in [false, true] {
        for with_tools in [false, true] {
            for has_reasoning in [false, true] {
                for consec_users in [false, true] {
                    if consec_users && !f.allows_consecutive_users {
                        continue;
                    }
                    let mut prefix = Vec::new();
                    if has_sys {
                        prefix.push(msg_sys("You are a careful coding assistant."));
                    }
                    prefix.push(msg_user("First user question with long context alpha."));
                    if consec_users {
                        prefix.push(msg_user("Second consecutive user note beta."));
                    }
                    let r = has_reasoning.then_some("Let me reason step by step.");
                    let mut tail = vec![msg_asst("Here is the answer.", r)];
                    tail.push(msg_user("Follow-up user question gamma."));
                    if consec_users {
                        tail.push(msg_user("Another consecutive follow-up delta."));
                    }
                    cases.push(Case {
                        label: format!(
                            "sys={has_sys},tools={with_tools},reason={has_reasoning},consec={consec_users}"
                        ),
                        prefix,
                        tail,
                        with_tools,
                    });
                }
            }
        }
    }

    // 2. Single-turn tool call + parallel out-of-order tool results (assistant + tools in tail)
    for has_sys in [false, true] {
        for has_reasoning in [false, true] {
            let mut prefix = Vec::new();
            if has_sys {
                prefix.push(msg_sys("System with tools."));
            }
            prefix.push(msg_user("Check weather and read README."));
            let r = has_reasoning.then_some("Need two tool calls.");
            let tail = vec![
                msg_asst_calls(
                    "Calling tools.",
                    r,
                    &[
                        ("call_1", "get_weather", json!({ "city": "Seoul" })),
                        ("call_2", "read_file", json!({ "path": "README.md" })),
                    ],
                    oa,
                ),
                // Out-of-order tool results test V4.1/GLM5/Solar/HY4/Ergo reordering!
                msg_tool("call_2", "README contents"),
                msg_tool("call_1", "22C sunny"),
            ];
            cases.push(Case {
                label: format!("parallel_tools:sys={has_sys},reason={has_reasoning}"),
                prefix,
                tail,
                with_tools: true,
            });
        }
    }

    // 3. Continuing inside a multi-step tool loop (previous turn had tool call + tool result;
    //    new tail has another tool call + tool result, NO new user message).
    for has_reasoning in [false, true] {
        let r1 = has_reasoning.then_some("Thinking on step 1.");
        let r2 = has_reasoning.then_some("Thinking on step 2.");
        let prefix = vec![
            msg_sys("Agent system."),
            msg_user("Inspect project."),
            msg_asst_calls(
                "Reading Cargo.toml.",
                r1,
                &[("call_1", "read_file", json!({ "path": "Cargo.toml" }))],
                oa,
            ),
            msg_tool("call_1", "[workspace]"),
        ];
        let tail = vec![
            msg_asst_calls(
                "Now checking weather.",
                r2,
                &[("call_2", "get_weather", json!({ "city": "Tokyo" }))],
                oa,
            ),
            msg_tool("call_2", "18C cloudy"),
        ];
        cases.push(Case {
            label: format!("tool_loop_continue:reason={has_reasoning}"),
            prefix,
            tail,
            with_tools: true,
        });
    }

    // 4. Multi-step tool loop CLOSED by a new user message!
    if include_tool_loop_close {
        for has_reasoning in [false, true] {
            let r1 = has_reasoning.then_some("Step 1 hidden reasoning.");
            let r2 = has_reasoning.then_some("Step 2 final reasoning.");
            let prefix = vec![
                msg_sys("Agent system."),
                msg_user("Inspect project."),
                msg_asst_calls(
                    "Reading Cargo.toml.",
                    r1,
                    &[("call_1", "read_file", json!({ "path": "Cargo.toml" }))],
                    oa,
                ),
                msg_tool("call_1", "[workspace]"),
            ];
            let tail = vec![
                msg_asst("Found workspace.", r2),
                msg_user("Thanks, next question!"),
            ];
            cases.push(Case {
                label: format!("tool_loop_close:reason={has_reasoning}"),
                prefix,
                tail,
                with_tools: true,
            });
        }
    }

    // 5. Images in prefix AND in tail (for multimodal templates)
    if f.supports_images {
        let prefix = vec![
            msg_sys("Vision system."),
            msg_user_images("Look at these two images.", 2),
            msg_asst("I see two images.", Some("Examining image 1 and 2.")),
            msg_user_images("And here is a third image.", 1),
        ];
        let tail = vec![
            msg_asst("That third image shows a chart.", Some("Reading chart.")),
            msg_user_images("Compare with these two new images.", 2),
        ];
        cases.push(Case {
            label: "images_prefix_and_tail".to_owned(),
            prefix,
            tail,
            with_tools: false,
        });
    }

    // 6. Multi-turn chat history (3 prior user/assistant exchanges before rewrite boundary)
    {
        let prefix = vec![
            msg_sys("Long history system."),
            msg_user("Turn 1 question."),
            msg_asst("Turn 1 answer.", Some("Turn 1 reasoning.")),
            msg_user("Turn 2 question."),
            msg_asst("Turn 2 answer.", None),
            msg_user("Turn 3 question."),
        ];
        let tail = vec![
            msg_asst("Turn 3 answer.", Some("Turn 3 reasoning.")),
            msg_user("Turn 4 question."),
        ];
        cases.push(Case {
            label: "multi_turn_3_prior".to_owned(),
            prefix,
            tail,
            with_tools: false,
        });
    }

    // 7. Randomized property-test conversations (48 per fixture)
    let mut rng = Rng(0x5EED_C0DE_2026_1214 ^ (f.name.len() as u64));
    for idx in 0..48 {
        let has_sys = rng.bool();
        let with_tools = rng.bool();
        let mut prefix = Vec::new();
        if has_sys {
            prefix.push(msg_sys("Random system instructions."));
        }
        let prior_turns = 1 + rng.range(3);
        let mut call_seq = 0usize;
        for t in 0..prior_turns {
            if f.supports_images && rng.range(4) == 0 {
                prefix.push(msg_user_images(
                    &format!("User turn {t} with img"),
                    1 + rng.range(2),
                ));
            } else {
                prefix.push(msg_user(&format!("User turn {t} payload #{idx}")));
            }
            if f.allows_consecutive_users && rng.range(4) == 0 {
                prefix.push(msg_user(&format!("Extra user turn {t} note")));
            }
            // Add an assistant + optionally tool round if not the last prefix turn, or if testing tool loop.
            let end_on_tool = t + 1 == prior_turns && with_tools && rng.bool();
            if t + 1 < prior_turns || end_on_tool {
                let reasoning = rng.bool().then_some("Randomized reasoning trace.");
                if with_tools && (end_on_tool || rng.bool()) {
                    call_seq += 1;
                    let cid = format!("call_p_{call_seq}");
                    prefix.push(msg_asst_calls(
                        if rng.bool() { "Calling." } else { "" },
                        reasoning,
                        &[(&cid, "get_weather", json!({ "city": "Busan" }))],
                        oa,
                    ));
                    prefix.push(msg_tool(&cid, "rainy 15C"));
                } else {
                    prefix.push(msg_asst(&format!("Prior answer {t}."), reasoning));
                }
            }
        }
        // If `include_tool_loop_close` is false and prefix ended on a tool turn, only continue
        // with another tool turn (not a new user message).
        let prefix_ends_tool = prefix
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("tool");
        let tail_is_tool =
            with_tools && (rng.bool() || (prefix_ends_tool && !include_tool_loop_close));
        let tail_reason = rng.bool().then_some("Tail reasoning trace.");
        let mut tail = Vec::new();
        if tail_is_tool {
            call_seq += 1;
            let cid = format!("call_t_{call_seq}");
            tail.push(msg_asst_calls(
                if rng.bool() { "Tail call." } else { "" },
                tail_reason,
                &[(&cid, "read_file", json!({ "path": "src/lib.rs" }))],
                oa,
            ));
            tail.push(msg_tool(&cid, "pub mod cursor;"));
        } else {
            tail.push(msg_asst("Last assistant reply.", tail_reason));
            if f.supports_images && rng.range(3) == 0 {
                tail.push(msg_user_images("New user message with image.", 1));
            } else {
                tail.push(msg_user("New user message at tail."));
            }
        }
        if f.needs_user
            && !prefix
                .iter()
                .any(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        {
            continue;
        }
        cases.push(Case {
            label: format!("rand#{idx}"),
            prefix,
            tail,
            with_tools,
        });
    }

    cases
}

fn fixture_by_name(name: &str) -> &'static Fixture {
    ALL_FIXTURES
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("unknown fixture {name}"))
}

// ------------------------------------------------------------------ property tests over ALL 24 templates

/// Verifies that every single template fixture where prefix-stability holds by default
/// passes `render_tail(skeleton(prefix), tail) == exact suffix of full render` across the entire
/// systematic + randomized conversation matrix (including images and `add_vision_id=true`).
#[test]
fn skeleton_tail_holds_on_all_prefix_stable_defaults() {
    // All 16 fixtures whose DEFAULT template settings preserve prefix stability across all
    // standard turns (including multi-step tool loops closed by a new user message).
    // Note: `hy4` without tools defaults to `preserved_thinking=false`, so `hy4` is checked
    // separately below (holds with tools, fails without tools on tool-loop close).
    let always_stable_defaults: &[&str] = &[
        "qwen38",
        "qwen3coder",
        "v41-official",
        "v41",
        "v41-dsml-spaced",
        "glm5",
        "mimo",
        "ernie55",
        "ergo",
        "inkling2-mini",
        "inkling2-small",
        "minimaxm31",
        "mistral-large4",
        "musespark",
        "raon",
    ];

    for &name in always_stable_defaults {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).unwrap_or_else(|e| panic!("compile {name}: {e}"));
        let cases = build_cases(f, true);
        for case in &cases {
            let vars = base_vars(case.with_tools, &[]);
            let got = check_case(f, &tpl, &case.prefix, &case.tail, &vars);
            assert_eq!(
                got,
                CheckResult::Holds,
                "{name} [{}] failed: {got:?}",
                case.label
            );
            if f.supports_add_vision_id {
                let vis_vars = base_vars(case.with_tools, &[("add_vision_id", json!(true))]);
                let got_vis = check_case(f, &tpl, &case.prefix, &case.tail, &vis_vars);
                assert_eq!(
                    got_vis,
                    CheckResult::Holds,
                    "{name} (add_vision_id=true) [{}] failed: {got_vis:?}",
                    case.label
                );
            }
        }
    }
}

/// Verifies that Qwen3.8 also holds for `enable_thinking=false` and all supported
/// `reasoning_effort` values (`low`, `medium`, `high`, `xhigh`), and that `qwen38` with explicit
/// `preserve_thinking=false` holds on single-step / tool-loop-continue turns and catches
/// multi-step tool-loop close with `PrefixUnstable`.
#[test]
fn qwen38_all_modes_and_preserve_thinking_false_boundary() {
    let f = fixture_by_name("qwen38");
    let tpl = ChatTemplate::parse(f.source).expect("compile qwen38");

    // Default (`preserve_thinking` unset -> true) across thinking on/off and all efforts
    let cases = build_cases(f, true);
    for extra in [
        vec![("enable_thinking", json!(false))],
        vec![("reasoning_effort", json!("low"))],
        vec![("reasoning_effort", json!("medium"))],
        vec![("reasoning_effort", json!("xhigh"))],
        vec![("add_vision_id", json!(true))],
    ] {
        for case in &cases {
            let vars = base_vars(case.with_tools, &extra);
            assert_eq!(
                check_case(f, &tpl, &case.prefix, &case.tail, &vars),
                CheckResult::Holds,
                "qwen38 extra={extra:?} [{}]",
                case.label
            );
        }
    }

    // Explicit `preserve_thinking=false`: holds when not closing a multi-step tool loop,
    // and catches multi-step tool-loop close as `PrefixUnstable` (never silent wrong output).
    let no_close_cases = build_cases(f, false);
    for case in &no_close_cases {
        let vars = base_vars(case.with_tools, &[("preserve_thinking", json!(false))]);
        assert_eq!(
            check_case(f, &tpl, &case.prefix, &case.tail, &vars),
            CheckResult::Holds,
            "qwen38 preserve_thinking=false [{}]",
            case.label
        );
    }

    // Minimal counter-example for `qwen38` with `preserve_thinking=false`:
    let prefix = vec![
        msg_user("Find bugs"),
        msg_asst_calls(
            "",
            Some("checking"),
            &[("c1", "read_file", json!({ "path": "a.rs" }))],
            true,
        ),
        msg_tool("c1", "ok"),
    ];
    let tail = vec![msg_asst("Done.", Some("final")), msg_user("Next task")];
    let vars = base_vars(true, &[("preserve_thinking", json!(false))]);
    assert_eq!(
        check_case(f, &tpl, &prefix, &tail, &vars),
        CheckResult::PrefixMutatedCaught,
        "qwen38 preserve_thinking=false must catch multi-step tool-loop close"
    );
}

/// Verifies every remaining fixture (the 9 templates whose default mode drops historical
/// `<think>` before the last user message):
/// 1. Holds across ALL single-step & tool-loop-continuation turns (no tool-loop close),
/// 2. Exhibits the exact minimal counter-example when closing a multi-step tool loop with a new
///    `user` message — AND `render_tail` catches it with `Err(CursorError::PrefixUnstable)` (zero
///    silent divergence!),
/// 3. Holds unconditionally when the template's own thinking-preservation kwarg is enabled
///    (for every template that provides one).
#[test]
fn drop_thinking_families_counterexamples_and_preserved_modes() {
    struct DropFamily {
        name: &'static str,
        /// Optional `(kwarg_key, kwarg_val)` that turns on preserved thinking.
        preserve_kwarg: Option<(&'static str, Value)>,
        /// Extra vars needed to trigger thinking-drop in the counter-example (e.g., `hy4` drops
        /// thinking by default only when `tools` is absent, or `preserved_thinking=false`).
        counterexample_with_tools: bool,
        counterexample_extra: &'static [(&'static str, bool)],
    }

    let drop_families = [
        DropFamily {
            name: "qwen3",
            preserve_kwarg: None,
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "qwen3-instruct-2507",
            preserve_kwarg: None,
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "qwen36",
            preserve_kwarg: Some(("preserve_thinking", json!(true))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "hy4",
            preserve_kwarg: Some(("preserved_thinking", json!(true))),
            counterexample_with_tools: false,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "nemotron",
            preserve_kwarg: Some(("truncate_history_thinking", json!(false))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "nemotron-bolt",
            preserve_kwarg: Some(("truncate_history_thinking", json!(false))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "nemotron-super",
            preserve_kwarg: Some(("truncate_history_thinking", json!(false))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "solar",
            preserve_kwarg: Some(("think_render_option", json!("preserved"))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
        DropFamily {
            name: "lfm3",
            preserve_kwarg: Some(("preserve_thinking", json!(true))),
            counterexample_with_tools: true,
            counterexample_extra: &[],
        },
    ];

    // Ensure ALL_FIXTURES (24) is partitioned completely with zero templates left untested.
    assert_eq!(
        15 + drop_families.len(),
        ALL_FIXTURES.len(),
        "every fixture in ALL_FIXTURES must be covered"
    );

    for df in &drop_families {
        let f = fixture_by_name(df.name);
        let tpl =
            ChatTemplate::parse(f.source).unwrap_or_else(|e| panic!("compile {}: {e}", df.name));

        // (a) Holds across all non-tool-loop-closing turns under default settings.
        let safe_cases = build_cases(f, false);
        for case in &safe_cases {
            let vars = base_vars(case.with_tools, &[]);
            assert_eq!(
                check_case(f, &tpl, &case.prefix, &case.tail, &vars),
                CheckResult::Holds,
                "{} safe case [{}] should hold",
                df.name,
                case.label
            );
        }

        // (b) Minimal counter-example: multi-step tool loop with reasoning closed by new user.
        let prefix = vec![
            msg_user("Do task"),
            msg_asst_calls(
                "",
                Some("step1 thought"),
                &[("c1", "read_file", json!({ "path": "x" }))],
                f.object_arguments,
            ),
            msg_tool("c1", "result"),
        ];
        let tail = vec![
            msg_asst("Answer.", Some("step2 thought")),
            msg_user("Next question"),
        ];
        let extra: Vec<(&str, Value)> = df
            .counterexample_extra
            .iter()
            .map(|&(k, b)| (k, Value::Bool(b)))
            .collect();
        let vars = base_vars(df.counterexample_with_tools, &extra);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "{} multi-step tool-loop close counter-example must mutate prefix and be caught",
            df.name
        );

        // (c) With preserved-thinking kwarg enabled, holds across ALL cases (incl. tool-loop close).
        if let Some((k, v)) = &df.preserve_kwarg {
            let all_cases = build_cases(f, true);
            for case in &all_cases {
                let vars = base_vars(case.with_tools, &[(k, v.clone())]);
                assert_eq!(
                    check_case(f, &tpl, &case.prefix, &case.tail, &vars),
                    CheckResult::Holds,
                    "{} ({k}={v}) [{}] should hold",
                    df.name,
                    case.label
                );
            }
        }
    }
}

/// Verifies every special/opt-in counter-example across templates:
/// - `nemotron-bolt` & `nemotron-super` with `medium_effort=true`: mutates previous user turn.
/// - `glm5` with `clear_thinking=true`, `raon` with `truncate_history_thinking=true`: mutates on
///   multi-step tool-loop close.
/// - `v41` / `v41-dsml-spaced` with `thinking=true` and no `tools`: adding a `tool` turn flips
///   global `ns.has_tool_calls` retroactively.
/// - `solar` / `ergo`: mid-conversation `system` message retroactively mutates position 0.
/// - `mistral-large4`: consecutive `assistant` across the boundary merges and drops `eos_token`.
/// - `inkling2-mini` / `inkling2-small` / `musespark`: delayed `tool` message referencing an
///   earlier prefix assistant's `call_id` succeeds BECAUSE `SkeletonTurn` carries `call_stubs`.
#[test]
fn special_counterexamples_and_skeleton_flags() {
    // 1. nemotron-bolt & nemotron-super medium_effort=true mutates the prior user message.
    for name in ["nemotron-bolt", "nemotron-super"] {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![msg_user("First user prompt")];
        let tail = vec![msg_asst("Reply", None), msg_user("Second user prompt")];
        let vars = base_vars(false, &[("medium_effort", json!(true))]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "{name} medium_effort=true must mutate prefix and be caught"
        );
    }

    // 2. glm5 (clear_thinking=true) & raon (truncate_history_thinking=true) on tool-loop close.
    for (name, key, val) in [
        ("glm5", "clear_thinking", json!(true)),
        ("raon", "truncate_history_thinking", json!(true)),
    ] {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![
            msg_user("Do task"),
            msg_asst_calls(
                "",
                Some("thought"),
                &[("c1", "read_file", json!({ "path": "x" }))],
                true,
            ),
            msg_tool("c1", "ok"),
        ];
        let tail = vec![msg_asst("Done", Some("more")), msg_user("Next")];
        let vars = base_vars(true, &[(key, val)]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "{name} {key}=true must catch tool-loop close"
        );
    }

    // 3. v41 & v41-dsml-spaced (non-official fixtures): thinking=true, no tools, adding first tool
    //    flips global `ns.has_tool_calls` from false to true, retroactively restoring reasoning!
    for name in ["v41", "v41-dsml-spaced"] {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![
            msg_user("Q1"),
            msg_asst("A1", Some("hidden thought")),
            msg_user("Q2"),
        ];
        let tail = vec![
            msg_asst_calls(
                "",
                Some("thought 2"),
                &[("c1", "read_file", json!({ "path": "x" }))],
                true,
            ),
            msg_tool("c1", "ok"),
        ];
        let vars = base_vars(false, &[("thinking", json!(true))]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "{name} thinking=true + first tool must catch global has_tool_calls flip"
        );
    }

    // 4. solar & ergo: mid-conversation system message mutates byte 0.
    for name in ["solar", "ergo"] {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![msg_user("Hello")];
        let tail = vec![
            msg_asst("Hi", None),
            msg_sys("Injected system"),
            msg_user("Next"),
        ];
        let vars = base_vars(false, &[]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "{name} mid-conversation system must mutate prefix and be caught"
        );
    }

    // 5. mistral-large4: consecutive assistant across the boundary merges and drops eos_token.
    {
        let f = fixture_by_name("mistral-large4");
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![msg_user("Hi"), msg_asst("First part", None)];
        let tail = vec![msg_asst("Second part", None), msg_user("Next")];
        let vars = base_vars(false, &[]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "mistral-large4 consecutive assistant across boundary must be caught"
        );
    }

    // 6. inkling2-mini, inkling2-small, musespark: delayed tool result referencing a prefix call_id
    //    succeeds because `SkeletonTurn::call_stubs` carries `(id, name)` without arguments.
    for name in ["inkling2-mini", "inkling2-small", "musespark"] {
        let f = fixture_by_name(name);
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![
            msg_user("Start async job"),
            msg_asst_calls(
                "Started.",
                None,
                &[("call_earlier", "read_file", json!({ "path": "secret.txt" }))],
                true,
            ),
            msg_user("Any update?"),
        ];
        let tail = vec![
            msg_asst("Checking.", None),
            msg_tool("call_earlier", "delayed file content"),
        ];
        let vars = base_vars(true, &[]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::Holds,
            "{name} delayed tool result referencing prefix call_id must hold via call_stubs"
        );
    }

    // 7. Confirm that stripping `images` from Qwen3.8 skeleton breaks `add_vision_id=true`,
    //    proving `images` count is genuinely required for `add_vision_id=true`.
    {
        let f = fixture_by_name("qwen38");
        let tpl = ChatTemplate::parse(f.source).expect("compile");
        let prefix = vec![msg_user_images("Look at this", 2)];
        let tail = vec![msg_asst("Nice", None), msg_user_images("And this", 1)];
        let vars = base_vars(false, &[("add_vision_id", json!(true))]);
        let opts = TailRender {
            template: &tpl,
            preparation: None,
            vars: &vars,
            add_generation_prompt: true,
        };
        let mut no_img_skel = PrefixSkeleton::from_messages(&prefix).expect("skel");
        no_img_skel.turns[0].images = 0;
        let wrong_tail = render_tail(&no_img_skel, &tail, &opts).expect("renders");
        assert!(
            wrong_tail.contains("Picture 1:"),
            "without image count, tail misnumbers image as Picture 1: {wrong_tail}"
        );
        let good_skel = PrefixSkeleton::from_messages(&prefix).expect("skel");
        let right_tail = render_tail(&good_skel, &tail, &opts).expect("renders");
        assert!(
            right_tail.contains("Picture 3:"),
            "with image count, tail numbers image as Picture 3: {right_tail}"
        );
    }

    // 8. Prove `tool_response_user` flag is required on Qwen3.8(preserve_thinking=false):
    //    (a) When `prefix` has only `<tool_response>` user messages, dropping the flag makes
    //        `last_query_index` land on `prefix[0]`, silently emitting `<think>` in the tail
    //        when the full render omits it.
    //    (b) When `prefix` has `[real_user, asst(thought), <tool_response>]` and `tail` closes
    //        the tool loop with a new real user, keeping the flag catches the prefix mutation
    //        while dropping the flag misses it.
    {
        let f = fixture_by_name("qwen38");
        let tpl = ChatTemplate::parse(f.source).expect("parse");
        let vars = base_vars(false, &[("preserve_thinking", json!(false))]);
        let opts = TailRender {
            template: &tpl,
            preparation: None,
            vars: &vars,
            add_generation_prompt: true,
        };

        // (a) Wrong tail when flag is dropped.
        let prefix_a = vec![msg_user("<tool_response>\nresult 1\n</tool_response>")];
        let tail_a = vec![
            msg_asst("Step 2", Some("step2 thought")),
            msg_user("<tool_response>\nresult 2\n</tool_response>"),
        ];
        assert_eq!(
            check_case(f, &tpl, &prefix_a, &tail_a, &vars),
            CheckResult::Holds,
            "with tool_response_user flag, tail matches full render"
        );
        let good_tail = render_tail(
            &PrefixSkeleton::from_messages(&prefix_a).expect("skel"),
            &tail_a,
            &opts,
        )
        .expect("good tail");
        let mut bad_skel = PrefixSkeleton::from_messages(&prefix_a).expect("skel");
        bad_skel.turns[0].tool_response_user = false;
        let wrong_tail = render_tail(&bad_skel, &tail_a, &opts).expect("bad tail renders");
        assert_ne!(
            wrong_tail, good_tail,
            "dropping tool_response_user silently produces the wrong tail"
        );
        assert!(!good_tail.contains("step2 thought"));
        assert!(wrong_tail.contains("step2 thought"));

        // (b) Missed prefix-mutation guard when flag is dropped.
        let prefix_b = vec![
            msg_user("Real user query"),
            msg_asst("Step 1", Some("step1 thought")),
            msg_user("<tool_response>\nresult 1\n</tool_response>"),
        ];
        let tail_b = vec![msg_asst("Step 2", Some("s2")), msg_user("New real query")];
        assert_eq!(
            check_case(f, &tpl, &prefix_b, &tail_b, &vars),
            CheckResult::PrefixMutatedCaught,
            "with tool_response_user flag, closing tool loop is caught as PrefixUnstable"
        );
        let mut bad_skel_b = PrefixSkeleton::from_messages(&prefix_b).expect("skel");
        bad_skel_b.turns[2].tool_response_user = false;
        assert!(
            render_tail(&bad_skel_b, &tail_b, &opts).is_ok(),
            "dropping tool_response_user silently misses the prefix mutation"
        );
    }

    // 9. Prove `has_tool_calls` flag is required on MiniMax M3.1 when prefix has a tool turn.
    {
        let f = fixture_by_name("minimaxm31");
        let tpl = ChatTemplate::parse(f.source).expect("parse");
        let prefix = vec![
            msg_user("Run tool"),
            msg_asst_calls(
                "Calling",
                None,
                &[("c1", "read_file", json!({ "path": "a" }))],
                true,
            ),
            msg_tool("c1", "ok"),
        ];
        let tail = vec![msg_asst("Done", None), msg_user("Next")];
        let vars = base_vars(true, &[]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::Holds,
            "minimaxm31 holds with has_tool_calls flag"
        );
        let mut bad_skel = PrefixSkeleton::from_messages(&prefix).expect("skel");
        bad_skel.turns[1].call_stubs.clear();
        let opts = TailRender {
            template: &tpl,
            preparation: None,
            vars: &vars,
            add_generation_prompt: true,
        };
        assert!(
            matches!(
                render_tail(&bad_skel, &tail, &opts),
                Err(CursorError::Template(_))
            ),
            "dropping call_stubs makes minimaxm31 reject the prefix tool message"
        );
    }

    // 10. musespark consecutive assistant with tool_calls across boundary changes <|eot|> -> <|eom|>.
    {
        let f = fixture_by_name("musespark");
        let tpl = ChatTemplate::parse(f.source).expect("parse");
        let prefix = vec![
            msg_user("Go"),
            msg_asst_calls(
                "",
                None,
                &[("c1", "read_file", json!({ "path": "a" }))],
                true,
            ),
        ];
        let tail = vec![msg_asst("Continuing", None), msg_user("Next")];
        let vars = base_vars(true, &[]);
        assert_eq!(
            check_case(f, &tpl, &prefix, &tail, &vars),
            CheckResult::PrefixMutatedCaught,
            "musespark consecutive assistant after tool_calls must be caught"
        );
    }

    // 11. v41-official across thinking=false, reasoning_effort=low/max, tool_choice=none, response_format.
    {
        let f = fixture_by_name("v41-official");
        let tpl = ChatTemplate::parse(f.source).expect("parse");
        let cases = build_cases(f, true);
        for extra in [
            vec![("thinking", json!(false))],
            vec![("reasoning_effort", json!("low"))],
            vec![("reasoning_effort", json!("max"))],
            vec![("tool_choice", json!("none"))],
            vec![("response_format", json!({ "type": "json_object" }))],
        ] {
            for case in &cases {
                let vars = base_vars(case.with_tools, &extra);
                assert_eq!(
                    check_case(f, &tpl, &case.prefix, &case.tail, &vars),
                    CheckResult::Holds,
                    "v41-official extra={extra:?} [{}]",
                    case.label
                );
            }
        }
    }

    // 12. hy4 with tools (default preserved_thinking=true) holds across ALL cases + add_vision_id=true.
    {
        let f = fixture_by_name("hy4");
        let tpl = ChatTemplate::parse(f.source).expect("parse");
        let cases = build_cases(f, true);
        for case in &cases {
            if !case.with_tools {
                continue;
            }
            for vis in [false, true] {
                let vars = base_vars(true, &[("add_vision_id", json!(vis))]);
                assert_eq!(
                    check_case(f, &tpl, &case.prefix, &case.tail, &vars),
                    CheckResult::Holds,
                    "hy4 tools=true add_vision_id={vis} [{}]",
                    case.label
                );
            }
        }
    }
}

// ------------------------------------------------------------------ Fix 1: false-"holds" edge cases across ALL 24 templates

fn make_tool_call_edge(id: &str, name: &str, args: Option<Value>, object_args: bool) -> Value {
    let mut func = Map::new();
    func.insert("name".to_owned(), json!(name));
    if let Some(a) = args {
        let a = if object_args {
            a
        } else {
            Value::String(a.to_string())
        };
        func.insert("arguments".to_owned(), a);
    }
    json!({
        "id": id,
        "type": "function",
        "function": Value::Object(func),
    })
}

fn msg_asst_custom(
    content: Value,
    reasoning: Option<&str>,
    tool_calls: Option<Vec<Value>>,
) -> Value {
    let mut m = Map::new();
    m.insert("role".to_owned(), json!("assistant"));
    m.insert("content".to_owned(), content);
    if let Some(r) = reasoning {
        m.insert("reasoning_content".to_owned(), json!(r));
    }
    if let Some(calls) = tool_calls {
        m.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    Value::Object(m)
}

/// Checks every edge case from review Fix 1 (empty/null/whitespace content with tool calls,
/// empty/whitespace reasoning, empty tool result, tool call with no arguments / empty arguments)
/// BOTH inside the skeletonized prefix and inside the tail across all 24 `.jinja` fixtures.
///
/// Any case that the template itself accepts on full render MUST either match byte-for-byte
/// (`CheckResult::Holds`) or be deterministically caught (`CheckResult::PrefixMutatedCaught`),
/// NEVER silently diverge (`TailMismatch` or `PrefixMutatedSilent`).
#[test]
fn edge_cases_empty_null_whitespace_and_no_args_across_all_24_fixtures() {
    let mut all_failures = Vec::new();
    for f in ALL_FIXTURES {
        let tpl = ChatTemplate::parse(f.source).unwrap_or_else(|e| panic!("parse {}: {e}", f.name));
        let oa = f.object_arguments;
        let call_std = make_tool_call_edge("c1", "read_file", Some(json!({ "path": "a" })), oa);
        let call_empty_obj_1 = make_tool_call_edge("c1", "ping", Some(json!({})), oa);
        let call_empty_obj_2 = make_tool_call_edge("c2", "ping", Some(json!({})), oa);
        let call_no_args_1 = make_tool_call_edge("c1", "ping", None, oa);
        let call_no_args_2 = make_tool_call_edge("c2", "ping", None, oa);
        let call_reuse_id_diff_name =
            make_tool_call_edge("c1", "get_weather", Some(json!({ "city": "Seoul" })), oa);
        let call_tail = make_tool_call_edge("c2", "read_file", Some(json!({ "path": "b" })), oa);

        let edge_cases: Vec<(&str, Vec<Value>, Vec<Value>)> = vec![
            // 1. Assistant with tool_calls + EMPTY content in prefix (tool-loop continue & close)
            (
                "prefix_asst_calls_empty_content_continue",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![
                    msg_asst_custom(json!(""), None, Some(vec![call_tail.clone()])),
                    msg_tool("c2", "ok2"),
                ],
            ),
            (
                "prefix_asst_calls_empty_content_close",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![msg_asst("done", None), msg_user("next")],
            ),
            // 2. Assistant with tool_calls + NULL content in prefix and tail
            (
                "prefix_asst_calls_null_content_continue",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(Value::Null, None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![
                    msg_asst_custom(Value::Null, None, Some(vec![call_tail.clone()])),
                    msg_tool("c2", "ok2"),
                ],
            ),
            (
                "prefix_asst_calls_null_content_close",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(Value::Null, None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![msg_asst("done", None), msg_user("next")],
            ),
            // 3. Assistant with tool_calls + WHITESPACE-ONLY or EDGE-WHITESPACE content
            (
                "prefix_asst_calls_ws_content_continue",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!("   \n\t  "), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![
                    msg_asst_custom(json!("  \n "), None, Some(vec![call_tail.clone()])),
                    msg_tool("c2", "ok2"),
                ],
            ),
            (
                "prefix_asst_calls_ws_content_close",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!("   \n\t  "), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![msg_asst("done", None), msg_user("next")],
            ),
            (
                "prefix_asst_calls_edge_ws_text_close",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(
                        json!("  calling tool  "),
                        None,
                        Some(vec![call_std.clone()]),
                    ),
                    msg_tool("c1", "ok"),
                ],
                vec![msg_asst("done", None), msg_user("next")],
            ),
            // 4. Assistant with reasoning PRESENT BUT EMPTY ("") and WHITESPACE-ONLY ("  \n\t ")
            (
                "prefix_asst_empty_reasoning_single",
                vec![
                    msg_sys("sys"),
                    msg_user("q1"),
                    msg_asst_custom(json!("a1"), Some(""), None),
                    msg_user("q2"),
                ],
                vec![msg_asst_custom(json!("a2"), Some(""), None), msg_user("q3")],
            ),
            (
                "prefix_asst_empty_reasoning_tool_loop_close",
                vec![
                    msg_sys("sys"),
                    msg_user("q1"),
                    msg_asst_custom(json!(""), Some(""), Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![msg_asst_custom(json!("a2"), Some(""), None), msg_user("q2")],
            ),
            (
                "prefix_asst_ws_reasoning_tool_loop_close",
                vec![
                    msg_sys("sys"),
                    msg_user("q1"),
                    msg_asst_custom(json!("step"), Some("  \n\t "), Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![
                    msg_asst_custom(json!("a2"), Some(" \n "), None),
                    msg_user("q2"),
                ],
            ),
            // 5. Tool result with EMPTY content in prefix and tail
            (
                "empty_tool_result_continue",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!("call"), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", ""),
                ],
                vec![
                    msg_asst_custom(json!("call2"), None, Some(vec![call_tail.clone()])),
                    msg_tool("c2", ""),
                ],
            ),
            (
                "empty_tool_result_close",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!("call"), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", ""),
                ],
                vec![msg_asst("done", None), msg_user("next")],
            ),
            // 6. Tool call with NO arguments (omitted) and with EMPTY object arguments ({}),
            //    both with fresh call ids AND reusing an earlier prefix call id (catches
            //    inkling2-mini / inkling2-small / musespark retroactive tool-header mutation).
            (
                "tool_call_empty_args_obj",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_empty_obj_1.clone()])),
                    msg_tool("c1", "pong"),
                ],
                vec![
                    msg_asst_custom(json!(""), None, Some(vec![call_empty_obj_2])),
                    msg_tool("c2", "pong2"),
                ],
            ),
            (
                "tool_call_omitted_args",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_no_args_1.clone()])),
                    msg_tool("c1", "pong"),
                ],
                vec![
                    msg_asst_custom(json!(""), None, Some(vec![call_no_args_2])),
                    msg_tool("c2", "pong2"),
                ],
            ),
            (
                "tool_call_reused_id_same_name",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_empty_obj_1.clone()])),
                    msg_tool("c1", "pong"),
                ],
                vec![
                    msg_asst_custom(json!(""), None, Some(vec![call_empty_obj_1])),
                    msg_tool("c1", "pong2"),
                ],
            ),
            (
                "tool_call_reused_id_diff_name",
                vec![
                    msg_sys("sys"),
                    msg_user("go"),
                    msg_asst_custom(json!(""), None, Some(vec![call_std.clone()])),
                    msg_tool("c1", "ok"),
                ],
                vec![
                    msg_asst_custom(json!(""), None, Some(vec![call_reuse_id_diff_name])),
                    msg_tool("c1", "sunny"),
                ],
            ),
            // 7. Empty / whitespace-only system, user, and plain assistant messages in prefix
            (
                "empty_sys_user_plain_asst",
                vec![
                    msg_sys(""),
                    msg_user(""),
                    msg_asst_custom(json!(""), None, None),
                    msg_user("   "),
                ],
                vec![
                    msg_asst_custom(json!("reply"), None, None),
                    msg_user("next"),
                ],
            ),
        ];

        let mut tested = 0usize;
        let mut var_sets = vec![base_vars(true, &[]), base_vars(false, &[])];
        if f.name == "qwen38" {
            var_sets.push(base_vars(true, &[("preserve_thinking", json!(false))]));
        }
        for vars in var_sets {
            let opts = TailRender {
                template: &tpl,
                preparation: f.preparation,
                vars: &vars,
                add_generation_prompt: true,
            };
            let tools_flag = vars.contains_key("tools");
            for (label, prefix, tail) in &edge_cases {
                // Skip shapes that the template itself refuses on a full render.
                let Ok(full_prefix) = render_messages(prefix.clone(), false, &opts) else {
                    continue;
                };
                let mut combined = prefix.clone();
                combined.extend(tail.iter().cloned());
                let Ok(full_all) = render_messages(combined, true, &opts) else {
                    continue;
                };
                tested += 1;

                let skel = PrefixSkeleton::from_messages(prefix).unwrap_or_else(|e| {
                    panic!("{} [{label}] skeleton extract failed: {e}", f.name)
                });
                let skel_res = render_tail(&skel, tail, &opts);

                match full_all.strip_prefix(&full_prefix) {
                    Some(expected_suffix) => match skel_res {
                        Ok(got) if got == expected_suffix => {}
                        Ok(got) => all_failures.push(format!(
                            "{} tools={tools_flag} [{label}] TAIL MISMATCH\n  expected={expected_suffix:?}\n  got={got:?}",
                            f.name
                        )),
                        Err(e) => all_failures.push(format!(
                            "{} tools={tools_flag} [{label}] EXPECTED HOLDS GOT ERR: {e}",
                            f.name
                        )),
                    },
                    None => {
                        if !matches!(skel_res, Err(CursorError::PrefixUnstable)) {
                            all_failures.push(format!(
                                "{} tools={tools_flag} [{label}] SILENT PREFIX MUTATION! got={skel_res:?}",
                                f.name
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            tested >= 4,
            "{} must exercise at least 4 accepted edge cases, ran {tested}",
            f.name
        );
    }
    assert!(
        all_failures.is_empty(),
        "edge case failures across 24 fixtures ({}):\n{}",
        all_failures.len(),
        all_failures.join("\n")
    );
}

// ------------------------------------------------------------------ Fix 3: tokenizer boundary tests (Qwen3.8 & DeepSeek V4.1)

/// Builds a synthetic byte-level GPT-2 BPE `tokenizer::Tokenizer` using the family's exact
/// production pre-tokenizer (`"qwen35"` or `"deepseek-v3"`), all 256 GPT-2 byte tokens, common
/// multi-byte merges (including merges across whitespace/newlines/words), and the family's real
/// special tokens.
fn build_family_tokenizer(
    pre: &str,
    bos_token: Option<&str>,
    eos_token: &str,
    specials: &[&str],
    add_bos: bool,
) -> tokenizer::Tokenizer {
    // GPT-2 byte-to-unicode mapping for the 256 raw byte tokens.
    let mut bs: Vec<u32> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(u32::from)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_sym = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        byte_sym[b as usize] = char::from_u32(c).expect("valid gpt2 char");
    }
    let encode_bytes =
        |s: &str| -> String { s.as_bytes().iter().map(|&b| byte_sym[b as usize]).collect() };

    let mut tokens: Vec<String> = (0..256).map(|b| byte_sym[b].to_string()).collect();
    let mut types: Vec<i32> = vec![1; 256]; // NORMAL
    let mut merges: Vec<String> = Vec::new();

    let mut add_merge = |left: &str, right: &str| {
        let l = encode_bytes(left);
        let r = encode_bytes(right);
        merges.push(format!("{l} {r}"));
        tokens.push(format!("{l}{r}"));
        types.push(1);
    };

    // Real multi-char merges including merges across newlines/words/punctuation so any broken
    // boundary merge would show up immediately.
    add_merge("u", "s");
    add_merge("us", "e");
    add_merge("use", "r");
    add_merge("a", "s");
    add_merge("as", "s");
    add_merge("ass", "i");
    add_merge("assi", "s");
    add_merge("assis", "t");
    add_merge("f", "o");
    add_merge("fo", "o");
    add_merge("b", "a");
    add_merge("ba", "r");
    add_merge("foo", "bar");
    add_merge("\n", "\n");
    add_merge(" ", "t");
    add_merge(" t", "h");
    add_merge(" th", "e");

    let mut bos_id: Option<u32> = None;
    let mut eos_id: Option<u32> = None;
    for &sp in specials {
        let id = u32::try_from(tokens.len()).expect("small vocab");
        if bos_token == Some(sp) {
            bos_id = Some(id);
        }
        if sp == eos_token {
            eos_id = Some(id);
        }
        tokens.push(sp.to_owned());
        types.push(3); // CONTROL
    }

    let mut keys: Vec<(String, GgufValue)> = vec![
        (
            "tokenizer.ggml.model".into(),
            GgufValue::String("gpt2".into()),
        ),
        ("tokenizer.ggml.pre".into(), GgufValue::String(pre.into())),
        (
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        ),
        (
            "tokenizer.ggml.merges".into(),
            GgufValue::Array(merges.into_iter().map(GgufValue::String).collect()),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            GgufValue::U32(eos_id.expect("eos in specials")),
        ),
        (
            "tokenizer.ggml.add_bos_token".into(),
            GgufValue::Bool(add_bos),
        ),
    ];
    if let Some(id) = bos_id {
        keys.push(("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(id)));
    }
    tokenizer::Tokenizer::from_keys(&keys).expect("build synthetic family tokenizer")
}

/// Proves the tokenizer boundary invariant `tokenize(full) == tokenize(prefix) ++ tokenize_no_bos(tail)`
/// at the `rewrite` boundary using Qwen3.8's `"qwen35"` pre-tokenizer and DeepSeek V4.1's
/// `"deepseek-v3"` pre-tokenizer, including the BOS rule (and a negative control proving the test
/// catches cross-boundary BPE merges).
///
/// Full production GGUF vocabularies for Qwen3.8 and DeepSeek V4.1 are not committed to the repo
/// (only header/pipeline metadata lives under `crates/hf/tests/fixtures/`); full-vocab boundary
/// verification on the box is held by `just gate-tokenizer` plus `just gate-gpu-qwen38-serve` and
/// `just gate-gpu-ds41-chat`.
#[test]
fn tokenizer_boundary_qwen38_and_v41_including_bos_rule() {
    // 1. Qwen3.8 (`qwen35` pre-tokenizer, `add_bos_token = false`).
    {
        let tok = build_family_tokenizer(
            "qwen35",
            None,
            "<|im_end|>",
            &[
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ],
            false,
        );
        let vocab = Vocab::new(tok).expect("qwen38 vocab");
        let f = fixture_by_name("qwen38");
        let tpl = ChatTemplate::parse(f.source).expect("parse qwen38");
        for case in build_cases(f, true).into_iter().take(16) {
            let vars = base_vars(case.with_tools, &[]);
            let opts = TailRender {
                template: &tpl,
                preparation: None,
                vars: &vars,
                add_generation_prompt: true,
            };
            let full_prefix = render_messages(case.prefix.clone(), false, &opts).expect("prefix");
            let mut combined = case.prefix.clone();
            combined.extend(case.tail.iter().cloned());
            let full_all = render_messages(combined, true, &opts).expect("full");
            let skel = PrefixSkeleton::from_messages(&case.prefix).expect("skel");
            let tail_text = render_tail(&skel, &case.tail, &opts).expect("tail");

            let full_ids = vocab.encode(&full_all);
            let mut split_ids = vocab.encode(&full_prefix);
            split_ids.extend(vocab.encode(&tail_text));
            assert_eq!(
                full_ids, split_ids,
                "qwen38 tokenizer boundary mismatch on [{}]",
                case.label
            );
        }
    }

    // 2. DeepSeek V4.1 (`deepseek-v3` pre-tokenizer): test BOTH `add_bos=false` (production
    //    `Vocab::encode`, where `v41-official.jinja` emits `bos_token` text at position 0) AND
    //    `add_bos=true` (explicit BOS rule: `encode(full, true)` == `encode(prefix, true) ++ encode(tail, false)`).
    {
        let bos_str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
        let eos_str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
        let user_str = "<\u{ff5c}User\u{ff5c}>";
        let asst_str = "<\u{ff5c}Assistant\u{ff5c}>";
        let specials = [
            bos_str,
            eos_str,
            user_str,
            asst_str,
            "<think>",
            "</think>",
            "<\u{ff5c}DSML\u{ff5c}function_calls>",
            "</\u{ff5c}DSML\u{ff5c}function_calls>",
            "<\u{ff5c}DSML\u{ff5c}invoke",
            "</\u{ff5c}DSML\u{ff5c}invoke>",
            "<\u{ff5c}DSML\u{ff5c}parameter",
            "</\u{ff5c}DSML\u{ff5c}parameter>",
        ];
        let tok_no_bos =
            build_family_tokenizer("deepseek-v3", Some(bos_str), eos_str, &specials, false);
        let vocab = Vocab::new(tok_no_bos).expect("v41 vocab");
        let tok_add_bos =
            build_family_tokenizer("deepseek-v3", Some(bos_str), eos_str, &specials, true);
        let bos_id = tok_add_bos.specials().bos.expect("v41 bos id");

        let f = fixture_by_name("v41-official");
        let tpl = ChatTemplate::parse(f.source).expect("parse v41-official");
        for case in build_cases(f, true).into_iter().take(16) {
            let mut vars = base_vars(case.with_tools, &[]);
            vars.insert("bos_token".to_owned(), json!(bos_str));
            vars.insert("eos_token".to_owned(), json!(eos_str));
            let opts = TailRender {
                template: &tpl,
                preparation: f.preparation,
                vars: &vars,
                add_generation_prompt: true,
            };
            let full_prefix = render_messages(case.prefix.clone(), false, &opts).expect("prefix");
            let mut combined = case.prefix.clone();
            combined.extend(case.tail.iter().cloned());
            let full_all = render_messages(combined, true, &opts).expect("full");
            let skel = PrefixSkeleton::from_messages(&case.prefix).expect("skel");
            let tail_text = render_tail(&skel, &case.tail, &opts).expect("tail");

            // Production Vocab::encode path (template emits BOS at index 0; tail never has BOS).
            let full_ids = vocab.encode(&full_all);
            let tail_ids = vocab.encode(&tail_text);
            assert_eq!(full_ids.first().copied(), Some(bos_id));
            assert!(
                !tail_ids.contains(&bos_id),
                "v41 tail must never carry BOS on [{}]",
                case.label
            );
            let mut split_ids = vocab.encode(&full_prefix);
            split_ids.extend(&tail_ids);
            assert_eq!(
                full_ids, split_ids,
                "v41 Vocab::encode boundary mismatch on [{}]",
                case.label
            );

            // Explicit add_bos=true BOS rule: prefix gets add_special=true, tail gets add_special=false.
            let full_bos = tok_add_bos.encode(&full_all, true, true);
            let mut split_bos = tok_add_bos.encode(&full_prefix, true, true);
            split_bos.extend(tok_add_bos.encode(&tail_text, false, true));
            assert_eq!(
                full_bos, split_bos,
                "v41 add_bos=true boundary mismatch on [{}]",
                case.label
            );
            // Duplicating BOS on the tail breaks the boundary invariant.
            let mut wrong_bos = tok_add_bos.encode(&full_prefix, true, true);
            wrong_bos.extend(tok_add_bos.encode(&tail_text, true, true));
            assert_ne!(
                full_bos, wrong_bos,
                "adding BOS to the tail must be rejected by boundary equality"
            );
        }

        // 3. Negative control: plain text across a non-special boundary (`"foo"` + `"bar"` with
        //    `"foobar"` merge) DOES break split tokenization.
        let merged = tok_add_bos.encode("foobar", false, true);
        let mut split = tok_add_bos.encode("foo", false, true);
        split.extend(tok_add_bos.encode("bar", false, true));
        assert_ne!(
            merged, split,
            "negative control must prove cross-boundary BPE merge breaks split encoding"
        );
    }
}

// ------------------------------------------------------------------ unit tests for skeleton, errors, record, runtime guard

#[test]
fn skeleton_carries_no_message_contents_and_extends_incrementally() {
    let secret = "SUPER_SECRET_USER_PROMPT_9f2a8b";
    let secret_arg = "SECRET_TOOL_ARG_VALUE_7731";
    let secret_thought = "SECRET_CHAIN_OF_THOUGHT_8812";
    let secret_output = "SECRET_TOOL_OUTPUT_9944";
    let prefix = vec![
        msg_sys(secret),
        msg_user(secret),
        msg_asst_calls(
            secret,
            Some(secret_thought),
            &[("call_1", "read_file", json!({ "path": secret_arg }))],
            true,
        ),
        msg_tool("call_1", secret_output),
    ];
    let skel = PrefixSkeleton::from_messages(&prefix).expect("skeleton");
    let rendered = serde_json::to_string(&skel.to_messages()).expect("json");
    for needle in [secret, secret_arg, secret_thought, secret_output] {
        assert!(
            !rendered.contains(needle),
            "skeleton must never retain message content {needle:?}: {rendered}"
        );
    }
    assert!(skel.turns()[2].has_tool_calls());
    assert!(skel.has_assistant_after_last_user());
    assert!(skel.has_reasoning_after_last_user());
    assert_eq!(skel.last_role(), Some(&SkeletonRole::Tool));

    // Extending incrementally matches extracting from the full conversation.
    let new_asst = msg_asst("Final reply", Some("final thought"));
    let new_user = msg_user("Next question");
    let mut full = prefix;
    full.push(new_asst.clone());
    full.push(new_user.clone());

    let mut incremental = skel;
    incremental.push(SkeletonTurn::from_message(0, &new_asst).expect("turn"));
    incremental
        .extend_from_messages(&[new_user])
        .expect("extend");
    assert_eq!(
        incremental,
        PrefixSkeleton::from_messages(&full).expect("full"),
        "incremental skeleton extension must equal full extraction"
    );
    assert_eq!(incremental.len(), 6);
    assert_eq!(incremental.turns().len(), 6);
    assert_eq!(incremental.image_count(), 0);
    assert_eq!(incremental.video_count(), 0);
    assert!(!incremental.has_assistant_after_last_user());
    assert!(!incremental.has_reasoning_after_last_user());

    // Media counts accumulate across turns.
    let vis = PrefixSkeleton::from_messages(&[
        msg_user_images("two", 2),
        json!({ "role": "user", "content": [{ "type": "video" }, { "type": "text", "text": "v" }] }),
    ])
    .expect("vis skel");
    assert_eq!(vis.image_count(), 2);
    assert_eq!(vis.video_count(), 1);
}

#[test]
fn skeleton_rejects_malformed_tool_calls_with_named_error() {
    let cases = [
        (
            "missing_name",
            json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "function": {} }] }),
        ),
        (
            "empty_name",
            json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "function": { "name": "" } }] }),
        ),
        (
            "whitespace_name",
            json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": "c1", "function": { "name": "   " } }] }),
        ),
        (
            "non_object_call",
            json!({ "role": "assistant", "content": "", "tool_calls": ["not_an_object"] }),
        ),
        (
            "non_array_tool_calls",
            json!({ "role": "assistant", "content": "", "tool_calls": "bad" }),
        ),
        (
            "non_string_id",
            json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": 123, "function": { "name": "read_file" } }] }),
        ),
    ];
    for (label, msg) in cases {
        let err = SkeletonTurn::from_message(3, &msg)
            .expect_err(&format!("{label} must return named InvalidMessage error"));
        assert!(
            matches!(err, CursorError::InvalidMessage { index: 3, .. }),
            "{label}: unexpected error {err:?}"
        );
    }
}

#[test]
fn render_tail_refuses_empty_prefix_or_tail() {
    let tpl = ChatTemplate::parse(fixture_by_name("qwen38").source).expect("compile");
    let vars = base_vars(false, &[]);
    let opts = TailRender {
        template: &tpl,
        preparation: None,
        vars: &vars,
        add_generation_prompt: true,
    };
    assert!(matches!(
        render_tail(&PrefixSkeleton::default(), &[msg_user("hi")], &opts),
        Err(CursorError::EmptyPrefix)
    ));
    let skel = PrefixSkeleton::from_messages(&[msg_user("hi")]).expect("skel");
    assert!(matches!(
        render_tail(&skel, &[], &opts),
        Err(CursorError::EmptyTail)
    ));
}

#[test]
fn cursor_record_and_runtime_mismatch_guard() {
    let fp = Digest::of_render_fields(&Map::new());
    let prefix = vec![msg_user("hello secret prompt")];
    let skel = PrefixSkeleton::from_messages(&prefix).expect("skel");
    let last_asst = SkeletonTurn::from_message(0, &msg_asst("world", None)).expect("asst");
    let held = Held {
        ids: vec![1, 2, 3, 4],
        media: vec![MediaSpan {
            at: 1,
            len: 2,
            key: ImageKey([0xAB; 32]),
        }],
    };
    let real_prefix_text = "<|im_start|>user\nhello secret prompt<|im_end|>\n";
    let dummy_prefix_text = "<|im_start|>user\nx<|im_end|>\n";
    let rec = CursorRecord {
        id: "resp_1".to_owned(),
        parent: None,
        prompt_kv: KvKey(7),
        answer_kv: Some(KvKey(1007)),
        prompt_tokens: TokenCount(4),
        answer_tokens: TokenCount(10),
        prompt_ids_hash: Digest::of_held(&held),
        answer_ids_hash: None,
        prefix_text_hash: Digest::of_prefix_text(real_prefix_text),
        prefix_digest: Some("sha256:abc".to_owned()),
        render_fingerprint: fp,
        tail_policy: TailPolicy::Rewrite,
        skeleton: skel.clone(),
        last_assistant: last_asst,
        pinned: false,
    };
    assert_eq!(rec.prompt_tokens.get(), 4);
    assert_eq!(rec.reuse_kv(), KvKey(7));
    assert!(rec.references_kv(KvKey(7)));
    assert!(rec.references_kv(KvKey(1007)));
    assert!(!rec.references_kv(KvKey(99)));
    assert!(rec.byte_estimate() > 0);
    assert!(rec.matches_real_prefix_text(real_prefix_text));
    // Prefix text hash tracks real prefix text, NOT skeleton dummy text.
    assert!(!rec.matches_real_prefix_text(dummy_prefix_text));

    let mut append_rec = rec.clone();
    append_rec.tail_policy = TailPolicy::Append;
    assert_eq!(append_rec.reuse_kv(), KvKey(1007));
    let next_skel = rec
        .next_skeleton(&[msg_user("follow up")])
        .expect("next skeleton");
    assert_eq!(next_skel.len(), 3);

    // Sampling cadence: sample_every=3 audits calls 0 and 3, skips 1 and 2; sample_every=0 never samples.
    let guard_off = MismatchGuard::new("qwen38", 0);
    assert!(!guard_off.should_audit());
    let guard = MismatchGuard::new("qwen38", 3);
    assert_eq!(guard.family(), "qwen38");
    assert!(guard.should_audit());
    assert!(!guard.should_audit());
    assert!(!guard.should_audit());
    assert!(guard.should_audit());

    // Matching tail tokens leave the guard enabled.
    let full = [10, 20, 30, 40, 50, 60];
    assert_eq!(
        guard.audit_tokens(&full, 4, &[50, 60]),
        AuditOutcome::Matched
    );
    assert!(!guard.is_unstable());
    assert!(guard.check_enabled().is_ok());

    // Any token mismatch permanently marks the family unstable and returns a named log line.
    let outcome = guard.audit_tokens(&full, 4, &[50, 999]);
    match outcome {
        AuditOutcome::Mismatch {
            family,
            prefix_tokens,
            full_len,
            cursor_tail_len,
            first_diff_pos,
            log_line,
        } => {
            assert_eq!(family, "qwen38");
            assert_eq!(prefix_tokens, 4);
            assert_eq!(full_len, 6);
            assert_eq!(cursor_tail_len, 2);
            assert_eq!(first_diff_pos, 5);
            assert!(log_line.contains("qwen38"));
            assert!(log_line.contains("first_diff_pos=5"));
            assert!(log_line.contains("answering from full render"));
        }
        AuditOutcome::Matched => panic!("token divergence must return Mismatch"),
    }
    assert!(guard.is_unstable());
    assert!(!guard.should_audit());

    // Subsequent guarded tail renders are refused for the rest of the process lifetime.
    let tpl = ChatTemplate::parse(fixture_by_name("qwen38").source).expect("compile");
    let vars = base_vars(false, &[]);
    let opts = TailRender {
        template: &tpl,
        preparation: None,
        vars: &vars,
        add_generation_prompt: true,
    };
    assert!(matches!(
        render_tail_guarded(&guard, &skel, &[msg_asst("ok", None), msg_user("next")], &opts),
        Err(CursorError::FamilyMarkedUnstable { ref family }) if family == "qwen38"
    ));
}
