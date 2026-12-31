//! Mistral 5's chat row: the template renders mistral-common's prompts, and the engine's own Jinja
//! and tokenizer turn it into mistral-common's ids.
//!
//! The reference is mistral-common 2.0.0rc1 on the real `tekken.json` (tokenizer version `v15`):
//! `ChatCompletionRequest.from_openai` then `encode_chat_completion`, written by
//! `crates/tokenizer/tools/mistral5-oracle.py` into the goldens of
//! `crates/tokenizer/tests/fixtures/mistral5/` (`requests.json` holds the 24 chats). The fixture
//! vocabulary there is the real file cut to the tokens those inputs use, and the same tests run
//! on the real file in the `hw_` test (`BLOOMERY_TEKKEN_JSON`, default
//! `/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json`).
//!
//! What the server does around the template (the guard on client text, the effort field, the
//! tools body, images) is `crates/serve/tests/mistral5.rs`.

use std::io::Read;
use std::path::PathBuf;

use jinja::ChatTemplate;
use models::mistral5::{self, CHAT_TEMPLATE};
use models::{ReasoningFormat, ToolFormat};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokenizer::{Tekken, Tokenizer};

const REQUESTS: &str = include_str!("../../tokenizer/tests/fixtures/mistral5/requests.json");
const FIXTURE: &[u8] = include_bytes!("../../tokenizer/tests/fixtures/mistral5/tekken.json.gz");
const FIXTURE_IDS: &str = include_str!("../../tokenizer/tests/fixtures/mistral5/fixture-ids.json");
const REAL_IDS: &str = include_str!("../../tokenizer/tests/fixtures/mistral5/real-ids.json");
const REAL_DEFAULT: &str = "/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json";

/// The sha256 of the template as mistral-common wrote it. Regenerate with
/// `convert_tokenizer_to_chat_template("tekken.json", use_special_token_variables=False,
/// use_generation_blocks=False)` on the real file (sha256
/// 27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c, 33 528 416 bytes), mistral-common
/// 2.0.0rc1.
const TEMPLATE_SHA256: &str = "d7dffca63326bd34bcc929bac28a28f8842dcb2b4edc214108c1ff1ce74364b4";

fn json(text: &str) -> Value {
    serde_json::from_str(text).expect("a checked-in JSON file")
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("an id array")
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("a u32"))
        .collect()
}

fn fixture() -> (Tekken, Tokenizer) {
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(FIXTURE)
        .read_to_end(&mut bytes)
        .expect("the fixture is gzip");
    let file = Tekken::read(&bytes).expect("the fixture reads");
    let tok = file.tokenizer().expect("the fixture loads");
    (file, tok)
}

/// The template's variables for one chat of `requests.json`: its request, as a client sends it.
fn vars_of(chat: &Value) -> Map<String, Value> {
    chat["request"].as_object().expect("a request").clone()
}

fn render(template: &ChatTemplate, vars: &Map<String, Value>) -> String {
    template
        .render(vars)
        .unwrap_or_else(|e| panic!("the template renders: {e}"))
}

/// llama.cpp's template is known with and without its last newline, and is not the model's: the
/// chats it renders otherwise are named here.
#[test]
fn llama_cpps_template_is_known() {
    let theirs = include_str!("../src/mistral5-llama-cpp-template.jinja");
    assert!(mistral5::is_llama_cpp_template(theirs));
    assert!(mistral5::is_llama_cpp_template(theirs.trim_end()));
    assert!(!mistral5::is_llama_cpp_template(CHAT_TEMPLATE));
    assert!(!mistral5::is_llama_cpp_template(&theirs[1..]));
    let ours = ChatTemplate::parse(CHAT_TEMPLATE).expect("the row's template");
    let theirs = ChatTemplate::parse(theirs).expect("llama.cpp's template");
    let chats = json(REQUESTS);
    let apart: Vec<&str> = chats["chats"]
        .as_array()
        .expect("the chats")
        .iter()
        .filter(|chat| {
            let mut vars = vars_of(chat);
            let model = ours.render(&vars).ok();
            vars.insert("bos_token".into(), json!("<s>"));
            vars.insert("eos_token".into(), json!("</s>"));
            theirs.render(&vars).ok() != model
        })
        .map(|chat| chat["name"].as_str().expect("a name"))
        .collect();
    // A past turn's `reasoning`, the response format (the server hands `json_schema` to no
    // template), the `developer` role it refuses, and the image it writes after the text.
    assert_eq!(
        apart,
        [
            "multi-turn-reasoning-field",
            "json-schema",
            "json-object-low",
            "developer-role",
            "image-turn",
            "two-images",
        ]
    );
}

/// A prompt's ids with each `[IMG]` expanded as the image processor writes it: `cols` of `[IMG]`
/// and an `[IMG_BREAK]` for each of `rows`, the last break an `[IMG_END]`.
fn expand(tok: &Tokenizer, file: &Tekken, ids: Vec<u32>, images: &[(u32, u32)]) -> Vec<u32> {
    let id = |text: &str| tok.encode(text, false, true)[0];
    let (img, brk, end) = (id("[IMG]"), id("[IMG_BREAK]"), id("[IMG_END]"));
    let grid = file.image().expect("the file names its image grid");
    let mut out = Vec::with_capacity(ids.len());
    let mut seen = 0;
    for id in ids {
        if id != img {
            out.push(id);
            continue;
        }
        let (w, h) = images[seen];
        seen += 1;
        let (cols, rows) = grid.grid(w, h);
        for row in 0..rows {
            out.extend(std::iter::repeat_n(img, cols as usize));
            out.push(if row + 1 == rows { end } else { brk });
        }
    }
    assert_eq!(seen, images.len(), "one [IMG] for each image");
    out
}

/// The chats whose tool call arguments are the JSON text a client sends. mistral-common parses such a
/// string and writes it back as Python's `json.dumps` does (`{"city": "서울"}`); the template it
/// generated writes the string as it came. The server's request preparation
/// (`serve::mistral5::prepare`) parses them first, so these two are `crates/serve/tests/mistral5.rs`'s.
const PREPARED: [&str; 2] = [
    "tool-call-string-args",
    "tool-call-string-args-nested-and-empty",
];

/// Every chat but the one whose user text spells special tokens, which the server's guard keeps
/// text (`crates/serve/tests/mistral5.rs`), and [`PREPARED`]: rendered through the template,
/// tokenized with special tokens parsed, images expanded, equal to the reference's ids.
fn check(file: &Tekken, tok: &Tokenizer, goldens: &str) {
    let template = ChatTemplate::parse(CHAT_TEMPLATE).expect("the template parses");
    let goldens = json(goldens);
    let mut differ = Vec::new();
    let mut n = 0;
    for chat in json(REQUESTS)["chats"].as_array().unwrap() {
        let name = chat["name"].as_str().unwrap();
        if name == "special-spelling-in-user-text" || PREPARED.contains(&name) {
            continue;
        }
        n += 1;
        let images: Vec<(u32, u32)> = chat["images"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|s| (s[0].as_u64().unwrap() as u32, s[1].as_u64().unwrap() as u32))
                    .collect()
            })
            .unwrap_or_default();
        let text = render(&template, &vars_of(chat));
        let got = expand(tok, file, tok.encode(&text, false, true), &images);
        let want = ids_of(&goldens["chats"][name]);
        if got != want {
            let at = got.iter().zip(&want).position(|(a, b)| a != b);
            differ.push(format!(
                "{name}: ours {} ids, reference {}, first difference at {at:?}\n{text}",
                got.len(),
                want.len()
            ));
        }
    }
    assert_eq!(n, 23);
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The template is mistral-common's, byte for byte.
#[test]
fn the_template_is_the_one_mistral_common_generated() {
    let hash: String = Sha256::digest(CHAT_TEMPLATE.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hash, TEMPLATE_SHA256);
}

/// 23 chats (the three efforts, tools, a call and its result, parallel calls whose results come
/// back out of order, a reasoning span of a past turn, a response format, system prompts, one and
/// two images) render and tokenize to mistral-common's ids on the fixture vocabulary.
///
/// FAIL-first (2026-12-18, Spark): with the template's default effort `'high'` made `'low'`, the
/// chats that name no effort differ from the reference at the effort word (`plain-default-high`,
/// `multi-turn`, `multi-turn-reasoning-field` among them, first difference at id 10).
#[test]
fn the_chats_render_to_the_references_ids() {
    let (file, tok) = fixture();
    check(&file, &tok, FIXTURE_IDS);
}

#[test]
#[ignore = "gate: the Mistral 5 tekken.json on the box"]
fn hw_the_chats_render_to_the_references_ids_on_the_real_file() {
    let path = std::env::var_os("BLOOMERY_TEKKEN_JSON")
        .map_or_else(|| PathBuf::from(REAL_DEFAULT), PathBuf::from);
    let file = Tekken::read_file(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tok = file.tokenizer().expect("the real file loads");
    check(&file, &tok, REAL_IDS);
}

/// The template writes a tool call's arguments string as it came, an empty one as `{}` and an
/// object with `tojson`; mistral-common writes all three as `json.dumps` of the parsed value. The
/// difference is the reason [`PREPARED`] exists: if a regenerated template parsed the string itself,
/// the preparation would be redundant and this test would say so.
///
/// A template that parses the string itself would fail the first assertion (derived).
#[test]
fn the_template_writes_a_string_of_arguments_as_it_came() {
    let template = ChatTemplate::parse(CHAT_TEMPLATE).unwrap();
    let chats = json(REQUESTS);
    let chat = |name: &str| {
        chats["chats"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("no chat {name:?}"))
    };
    let text = render(&template, &vars_of(chat("tool-call-string-args")));
    assert!(
        text.contains(r#"[TOOL_CALLS]get_weather[ARGS]{"city":"서울","unit":"celsius"}"#),
        "{text}"
    );
    let text = render(
        &template,
        &vars_of(chat("tool-call-string-args-nested-and-empty")),
    );
    assert!(
        text.contains(r#"[TOOL_CALLS]get_weather[ARGS]{"city":"Oslo","tags":["a",1,{"d":null}],"ok":true,"n":1.5}[TOOL_CALLS]get_weather[ARGS]{}"#),
        "{text}"
    );
}

/// The row says what the file and the template say: the efforts and the default are the file's
/// `model_settings_builder`, the tokenizer version is its own, the parsers are the ones the
/// template's markup names (`ToolFormat::of_template`); the reasoning span is the row's.
#[test]
fn the_row_says_what_the_file_and_the_template_say() {
    let (file, _) = fixture();
    let effort = file.reasoning_effort().expect("the file names its efforts");
    assert_eq!(effort.values, mistral5::REASONING_EFFORTS);
    assert_eq!(effort.default, mistral5::DEFAULT_REASONING_EFFORT);
    assert!(effort.accepts_none);
    assert_eq!(file.version(), mistral5::TEKKEN_VERSION);
    let chat = mistral5::chat();
    assert_eq!(chat.pre, "tekken-num3");
    assert_eq!(chat.template.as_deref(), Some(CHAT_TEMPLATE));
    assert_eq!(chat.tools, Some(ToolFormat::Mistral));
    assert_eq!(chat.reasoning, Some(ReasoningFormat::MISTRAL));
    assert_eq!(ToolFormat::of_template(CHAT_TEMPLATE), chat.tools);
    // The span is the row's own, not the template's to name: Mistral Large 4's template writes
    // `[THINK]` for the thinking of a past turn too, and names no span for its seat.
    assert_eq!(ReasoningFormat::MISTRAL.think(), ("[THINK]", "[/THINK]"));
}

/// An effort the file does not list is the template's own refusal, and no effort is `high`.
#[test]
fn an_effort_outside_the_files_three_is_refused_by_the_template() {
    let template = ChatTemplate::parse(CHAT_TEMPLATE).unwrap();
    let mut vars = Map::new();
    vars.insert(
        "messages".into(),
        json!([{"role": "user", "content": "hi"}]),
    );
    let high = render(&template, &vars);
    assert_eq!(
        high,
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]hi[/INST]"
    );
    for effort in mistral5::REASONING_EFFORTS {
        vars.insert("reasoning_effort".into(), json!(effort));
        assert!(render(&template, &vars).contains(&format!("\"reasoning_effort\": \"{effort}\"")));
    }
    for effort in ["none", "medium", "minimal", "xhigh", ""] {
        vars.insert("reasoning_effort".into(), json!(effort));
        let error = template.render(&vars).expect_err(effort);
        assert!(
            error
                .refusal()
                .is_some_and(|r| r.contains("reasoning_effort must be one of")),
            "{effort:?}: {error}"
        );
    }
}

/// The header keys a folder is given: the template and the card's three sampling values.
#[test]
fn the_header_keys_carry_the_template_and_the_cards_sampling() {
    let keys = mistral5::header_keys();
    let get = |name: &str| {
        &keys
            .iter()
            .find(|(k, _)| k == name)
            .unwrap_or_else(|| panic!("{name}"))
            .1
    };
    assert_eq!(get("tokenizer.chat_template").as_str(), Some(CHAT_TEMPLATE));
    for (name, want) in [
        ("general.sampling.temp", 1.0f32),
        ("general.sampling.top_p", 1.0),
        ("general.sampling.min_p", 0.005),
    ] {
        assert!(
            matches!(get(name), gguf::Value::F32(v) if *v == want),
            "{name}"
        );
    }
    assert_eq!(keys.len(), 4);
}
