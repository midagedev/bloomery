//! Mistral 5's chat surface (NemoChonk-Nano and its family): what a chat front end needs of the
//! model that no file of a checkpoint folder spells. The folder ships `tekken.json` and no chat
//! template (`tokenizer.chat_template`) and no sampling defaults; this module is that part of the
//! model's row, so the folder open, the GGUF writer and the server read one owner.
//!
//! - [`CHAT_TEMPLATE`] is the Jinja template mistral-common generates for the file's tokenizer
//!   version (`convert_tokenizer_to_chat_template`, mistral-common 2.0.0rc1, the real
//!   `tekken.json`, `use_special_token_variables=False`, `use_generation_blocks=False`), byte for
//!   byte; `tests/mistral5_chat.rs` pins its hash and the command. mistral-common's own encoder is what builds
//!   the prompts the model was trained on; the template renders the same text on every chat of
//!   `tests/mistral5_chat.rs` (24 chats: the three efforts, tools, calls and their results, the
//!   reasoning span of a past turn, a response format, system prompts, images), and the engine's
//!   Jinja and tokenizer reach the same ids from it.
//! - [`REASONING_EFFORTS`] and [`DEFAULT_REASONING_EFFORT`] are `model_settings_builder` of the
//!   file: `low`, `high`, `max`, `high` where the request names none. The template writes the
//!   setting into every prompt (`[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`),
//!   so a request with no effort still carries one, and a word outside the three is the template's
//!   own refusal. The model has no thinking-off switch: it opens `[THINK]` itself.
//! - [`TEMPERATURE`], [`TOP_P`] and [`MIN_P`] are the sampling the model card names.
//!
//! An image is one `[IMG]` in the rendered prompt; `tokenizer::Image::grid` says how many tokens
//! the image processor expands it to, which is the vision round's.

use gguf::Value;

use crate::{ChatSpec, ReasoningFormat, ToolFormat};

/// The tokenizer version of `tekken.json` this chat format is written for.
pub const TEKKEN_VERSION: &str = "v15";

/// `tokenizer.ggml.pre`: `tekken-num3`'s rule for numbers (`tokenizer` runs its category-spelled
/// reading when the vocabulary comes from a `tekken.json`).
pub const PRE: &str = "tekken-num3";

/// `tokenizer.chat_template`: mistral-common's `v15` template.
pub const CHAT_TEMPLATE: &str = include_str!("mistral5-chat-template.jinja");

/// Whether `source` is this row's own chat template ([`CHAT_TEMPLATE`], byte for byte): the template a server serves with this
/// row's request handling, which is two statements.
///
/// - A message's text parts reach the template as the list the request sent. mistral-common concatenates a message's text chunks
///   with nothing between them and the template does the same, so a newline joined into the parts would be text the reference
///   does not have.
/// - The request goes through `serve::mistral5::prepare` first: the `response_format` the template writes into
///   `[MODEL_SETTINGS]` and a tool call's arguments in the spelling the model was trained on.
///
/// The test is the template's text, never a marker spelling: Mistral Large 4's template holds the same `[MODEL_SETTINGS]` and
/// `[IMG]` markers and reads its parts as one text. A client's own template, any other bytes, is read as the template it is.
#[must_use]
pub fn owns_template(source: &str) -> bool {
    source == CHAT_TEMPLATE
}

/// llama.cpp's own template of the model (`models/templates/mistralai-NemoChonk.jinja`), which its converter writes into every
/// `nemochonk` file, since the checkpoint folder ships none.
const LLAMA_CPP_TEMPLATE: &str = include_str!("mistral5-llama-cpp-template.jinja");

/// Whether `source` is the template llama.cpp's converter writes into a file of the model, its last newline there or not. It is
/// no choice of the file's author: a server renders [`CHAT_TEMPLATE`] for it, as for a folder, and says so. The two part on the
/// chats `tests/mistral5_chat.rs` lists.
#[must_use]
pub fn is_llama_cpp_template(source: &str) -> bool {
    source.trim_end_matches('\n') == LLAMA_CPP_TEMPLATE.trim_end_matches('\n')
}

/// The efforts a prompt can carry, in `model_settings_builder`'s order.
pub const REASONING_EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The effort of a request that names none.
pub const DEFAULT_REASONING_EFFORT: &str = "high";

/// The model card's sampling: temperature 1.0, top_p 1.0, min_p 0.005.
pub const TEMPERATURE: f32 = 1.0;
pub const TOP_P: f32 = 1.0;
pub const MIN_P: f32 = 0.005;

/// The chat surface of a Mistral 5 file: its pre-tokenizer, template, tool-call parser
/// (`[TOOL_CALLS]NAME[ARGS]{json}`) and reasoning span.
#[must_use]
pub fn chat() -> ChatSpec {
    ChatSpec {
        pre: PRE.to_string(),
        template: Some(CHAT_TEMPLATE.to_string()),
        tools: Some(ToolFormat::Mistral),
        reasoning: Some(ReasoningFormat::MISTRAL),
    }
}

/// The header keys a folder without a template or sampling defaults is given: the chat template
/// and the card's `general.sampling.*` (`temp`, `top_p`, `min_p`).
#[must_use]
pub fn header_keys() -> Vec<(String, Value)> {
    vec![
        (
            "tokenizer.chat_template".to_string(),
            Value::String(CHAT_TEMPLATE.to_string()),
        ),
        (gguf::sampling::TEMP.to_string(), Value::F32(TEMPERATURE)),
        (gguf::sampling::TOP_P.to_string(), Value::F32(TOP_P)),
        (gguf::sampling::MIN_P.to_string(), Value::F32(MIN_P)),
    ]
}
