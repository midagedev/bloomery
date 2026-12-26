//! A Hugging Face repo's byte-level BPE tokenizer (`tokenizer.json`, `tokenizer_config.json`,
//! `config.json`, `generation_config.json`, `chat_template.jinja`) as GGUF's `tokenizer.*`
//! keys with HF's token types, special ids and generation stop set:
//!
//! - every id below the vocabulary size names its token; an id the tokenizer has no token for is
//!   `[PAD<id>]`, type unused (5);
//! - an added token is control (3) only when HF marks it special, else user-defined (4);
//!   every other token is normal (1);
//! - an added token keeps its spelling, which serving matches and decodes as written (llama.cpp's
//!   converter writes a user-defined token's U+2581 as a space);
//! - the merges are `tokenizer.json`'s, each pair joined by one space, a pair listed twice at its
//!   last place as HF ranks it;
//! - a special id is `tokenizer_config.json`'s `<kind>_token` looked up among the added tokens,
//!   else `config.json`'s `<kind>_token_id`, its text config's, then `generation_config.json`'s;
//! - the chat template is `chat_template.jinja`, else `tokenizer_config.json`'s.
//!
//! Every key of `tokenizer.json`, its `model` and added tokens, `tokenizer_config.json` and
//! `generation_config.json` is named in a table below with the values serving computes the same
//! way HF does ([`schema`]); any other key or value is refused by name. The ids serving stops
//! at are written as `tokenizer.bloomery.eog_token_ids`: HF's generate's (`generation_config.json`'s
//! `eos_token_id`, else `config.json`'s, else the EOS id) and the EOS token `tokenizer_config.json`
//! names, which mlx-lm and llama.cpp stop at beside the config's ids. This nonempty id array opts
//! serving into explicit token types and ids, without name-based overrides or model defaults,
//! and into HF's split on the added tokens (leftmost, then longest).
//! Serving checks every imported spelling against HF ByteLevel's decoded bytes, including
//! added tokens. The caller checks its split, special ids, automatic BOS/EOS and stop sets.
//!
//! The pre-tokenizers the table allows are the rows of [`PRE`]: each is the pipeline
//! `tokenizer.json` spells for one name of `tokenizer.ggml.pre` (the name llama.cpp gives the
//! vocabulary by the hash of its output), and the row `tokenizer.json` carries is the one
//! written, whatever `pretokenize_regex` of `tokenizer_config.json` says (a regex no row spells is
//! refused) and whatever `ByteLevel` trims of an encoding's offsets. A pipeline no row spells is
//! refused by name, a pipeline several rows spell is the row the folder's `model_type` names
//! (`llama-bpe` and `lfm2` spell one pipeline), and a [`VocabSpec`] may name the row its model
//! has. A row also says whether
//! its BPE takes a word that is itself a token whole, and `model.ignore_merges` must say the
//! same. For every row the stop id array also makes serving encode as `tokenizer.json` does: the
//! regex folds a contraction's case by Unicode, and BPE skips a byte the vocabulary lacks.
//! `post_processor` is read like the rows: absent, a ByteLevel that moves no id, or Llama 3's
//! Sequence of one and a template that adds the BOS first — the token the exported BOS id names,
//! and what makes the header's `add_bos_token` true. A bare template is read only for a row of
//! [`BARE_BOS`], whose token the header exports as the BOS, or a model whose map asks for it
//! ([`VocabSpec::with_bare_bos`]), whose token is the BOS the config names.
//!
//! A folder with `tiktoken.model` and no `tokenizer.json`, or a model whose [`VocabSpec`] names a
//! tiktoken row (`kimi-k2`), is read by [`tiktoken`] into the same [`Keys`].

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use gguf::Value;
use serde_json::Value as Json;

use crate::schema::{self, Fields, Rule::*, Type};

mod tiktoken;

/// Why the tokenizer was refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(String, #[source] std::io::Error),
    #[error("{0}: not JSON: {1}")]
    Json(String, #[source] serde_json::Error),
    #[error("tokenizer: {0}")]
    Vocab(String),
}

// The pipelines' parts as tokenizer.json spells them, one place each.
macro_rules! byte_level {
    ($space:literal, $trim:literal, $regex:literal) => {
        concat!(
            r#"{"type":"ByteLevel","add_prefix_space":"#,
            $space,
            r#","trim_offsets":"#,
            $trim,
            r#","use_regex":"#,
            $regex,
            "}"
        )
    };
}
macro_rules! qwen35_regex {
    () => {
        r#""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+""#
    };
}
macro_rules! qwen2_regex {
    () => {
        r#""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+""#
    };
}
macro_rules! llama3_regex {
    () => {
        r#""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+""#
    };
}
macro_rules! gpt4o_regex {
    () => {
        r#""[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+""#
    };
}
macro_rules! tekken_regex {
    () => {
        r#""[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+""#
    };
}
macro_rules! exaone_regex {
    () => {
        r#""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+""#
    };
}
// qwen2's alternatives in the Bailing family's spelling: the possessive quantifiers never back off into
// another match, their classes being disjoint from what follows, and `\\s*[\\r\\n]` ends where
// `\\s*[\\r\\n]+` does, at the run's last line end.
macro_rules! bailing_regex {
    () => {
        r#""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+""#
    };
}
// Three regex splits in turn, digits in threes, runs of CJK, the words, then ByteLevel without its
// own regex.
macro_rules! digits_cjk_words {
    () => {
        concat!(
            r#"{"type":"Sequence","pretokenizers":["#,
            r#"{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},"#,
            r#"{"type":"Split","pattern":{"Regex":"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"},"behavior":"Isolated","invert":false},"#,
            r##"{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},"##,
            byte_level!(false, true, false),
            "]}"
        )
    };
}
// One regex split, then ByteLevel without its own regex.
macro_rules! pre_tokenizer {
    ($regex:ident, $behavior:literal, $invert:literal, $trim:literal) => {
        concat!(
            r#"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"#,
            $regex!(),
            r#"},"behavior":""#,
            $behavior,
            r#"","invert":"#,
            $invert,
            "},",
            byte_level!(false, $trim, false),
            "]}"
        )
    };
}

/// The pre-tokenizers, each as `tokenizer.json` spells it, under its `tokenizer.ggml.pre` name,
/// and whether its BPE takes a word that is itself a token whole (`model.ignore_merges`, which
/// `tokenizer.json` must repeat: [`ignores_merges`]). `Removed` with `invert` keeps the regex's
/// matches and drops what lies between them, which `Isolated` keeps as pieces of their own; both
/// regexes match every codepoint, so no gap exists and the two split alike.
pub const PRE: [(&str, &str, bool); 14] = [
    (
        "qwen35",
        pre_tokenizer!(qwen35_regex, "Isolated", false, false),
        false,
    ),
    // Qwen4 uses qwen35's pre-tokenizer regex with `ignore_merges` (tiktoken-encoded);
    // `MODEL_TYPE_PRE` picks this row for `qwen4_moe` and `qwen4` checkpoints.
    (
        "qwen4",
        pre_tokenizer!(qwen35_regex, "Isolated", false, false),
        true,
    ),
    // K-EXAONE's pipeline: a letter word with its marks whose words a single space may join
    // (`hello world` is one word), no other row's split.
    (
        "exaone-moe",
        pre_tokenizer!(exaone_regex, "Isolated", false, false),
        false,
    ),
    (
        "minimax-m2",
        pre_tokenizer!(gpt4o_regex, "Removed", true, true),
        false,
    ),
    // The GPT-4o pipeline: the same regex split `Isolated`, a word that is itself a token taken
    // whole. Inkling 2's GGUF spells its pre-tokenizer `inkling2`, the same regex the tokenizer
    // crate reads here under this row's name.
    (
        "gpt-4o",
        pre_tokenizer!(gpt4o_regex, "Isolated", false, true),
        true,
    ),
    (
        "qwen2",
        pre_tokenizer!(qwen2_regex, "Isolated", false, false),
        false,
    ),
    // The Bailing family's pipeline (Ling), qwen2's splits in its own spelling.
    (
        "bailingmoe2",
        pre_tokenizer!(bailing_regex, "Isolated", false, true),
        false,
    ),
    (
        "lfm2",
        pre_tokenizer!(llama3_regex, "Isolated", false, true),
        true,
    ),
    // Llama 3's pipeline, the same one `lfm2` spells, under the name llama.cpp reads the
    // vocabulary by: it maps both names to its llama3 type, with `ignore_merges`. A folder
    // carrying this pipeline picks between the two rows by its `model_type`
    // ([`MODEL_TYPE_PRE`]).
    (
        "llama-bpe",
        pre_tokenizer!(llama3_regex, "Isolated", false, true),
        true,
    ),
    // GLM-5.4's folder carries Llama 3's pipeline whole, `ignore_merges` with it; its GGUF twins
    // say `glm4`, so the folder's `model_type` picks this row ([`MODEL_TYPE_PRE`]).
    (
        "glm4",
        pre_tokenizer!(llama3_regex, "Isolated", false, true),
        true,
    ),
    // DeepSeek-V3's pipeline (DeepSeek-V4.1's folder carries it).
    ("deepseek-v3", digits_cjk_words!(), false),
    // Hy4's folder spells the same pipeline; its GGUF names it `hy_v4`, and `MODEL_TYPE_PRE` picks
    // this row for its `model_type`.
    ("hy_v4", digits_cjk_words!(), false),
    // Nemotron-3.5's pipeline, under the name its GGUF twin states; the tokenizer crate runs the
    // name, and `tekken`, as the Tekken regex.
    (
        "pixtral",
        pre_tokenizer!(tekken_regex, "Isolated", false, true),
        true,
    ),
    // ERNIE 5.5's pipeline, as its `tokenizer.json` spells it: `Digits` cuts the runs of numbers,
    // three regexes over `\p{Nd}` cut each run of decimal digits in words of three from its end,
    // then DeepSeek-V3's CJK and word regexes, before ByteLevel without its own regex. Its
    // post-processor is a bare BOS template ([`BARE_BOS`]).
    (
        "ernie5",
        r##"{"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":false},{"type":"Split","pattern":{"Regex":"\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"\\A\\p{Nd}{3}|\\G\\p{Nd}{3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"##,
        false,
    ),
];

/// The rows whose `post_processor` is a bare `TemplateProcessing` (no ByteLevel before it) writing
/// one special token before the text, a token of its own that the header exports as the BOS where
/// the config names another: ERNIE's `tokenizer.json` prepends `<|ERNIE_MASK|>` (id 2), the config's
/// `bos_token_id` is `<|ERNIE_BEGIN|>` (id 1).
const BARE_BOS: [&str; 1] = ["ernie5"];

/// The names of [`PRE`] and of the tiktoken rows, as the refusal of an unknown one lists them.
fn pre_names() -> String {
    PRE.map(|(name, _, _)| name)
        .into_iter()
        .chain(tiktoken::pre_names())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `config.json` `model_type`s that name the row a folder's pipeline gets when several rows
/// spell it: Llama 3's and GLM-5.4's folders carry the same pipeline LFM's does, Hy4's carries
/// DeepSeek-V3's, and Qwen4's carries Qwen3.5's with `ignore_merges`; the model's name tells them
/// apart where the pipeline cannot.
const MODEL_TYPE_PRE: [(&str, &str); 5] = [
    ("hy_v4_flash", "hy_v4"),
    ("llama", "llama-bpe"),
    ("glm_loop", "glm4"),
    ("qwen4_moe", "qwen4"),
    ("qwen4", "qwen4"),
];

/// Whether the row `name` of [`PRE`] has its BPE take a word that is itself a token whole.
fn ignores_merges(name: &str) -> bool {
    PRE.iter()
        .find(|(row, _, _)| *row == name)
        .is_some_and(|&(_, _, ignore)| ignore)
}

/// `pre_tokenizer` with its `ByteLevel` parts' `trim_offsets` cleared. The flag trims the offsets an
/// encoding reports and moves no id; the keys written carry no offsets, so nothing downstream reads
/// it, and a pipeline that differs from a row only by it is that row.
fn ids_only(pre: &Json) -> Json {
    fn clear(part: &mut Json) {
        if part["type"] == "ByteLevel" && part.get("trim_offsets").is_some() {
            part["trim_offsets"] = Json::Bool(false);
        }
    }
    let mut pre = pre.clone();
    if pre["pretokenizers"].is_array() {
        pre["pretokenizers"]
            .as_array_mut()
            .into_iter()
            .flatten()
            .for_each(clear);
    } else {
        clear(&mut pre);
    }
    pre
}

/// Each row of [`PRE`] with its name, its pipeline as [`ids_only`] reads it and the regex it
/// splits by.
fn rows() -> impl Iterator<Item = (&'static str, Json, String)> {
    PRE.into_iter().map(|(name, spelled, _)| {
        let row: Json = serde_json::from_str(spelled).expect("a pre-tokenizer row is JSON");
        let regex = row["pretokenizers"]
            .as_array()
            .into_iter()
            .flatten()
            .find_map(|part| part["pattern"]["Regex"].as_str())
            .expect("a pre-tokenizer row splits by a regex")
            .to_string();
        (name, ids_only(&row), regex)
    })
}

/// The row of [`PRE`] a `tokenizer.json` pre-tokenizer is: its name and the regex it splits by.
/// A pipeline is a row when it spells the row's pretokenizers and options but for `ByteLevel`'s
/// `trim_offsets` ([`ids_only`]). A pipeline several rows spell is the row the folder's
/// `model_type` names among them ([`MODEL_TYPE_PRE`]), else the first of them.
fn pre_row(pre: Option<&Json>, model_type: Option<&str>) -> Result<(&'static str, String), Error> {
    let bad = |what: String| Error::Vocab(what);
    let pre = pre.ok_or_else(|| bad("tokenizer.json.pre_tokenizer is missing".into()))?;
    let own = ids_only(pre);
    let spelled: Vec<(&'static str, String)> = rows()
        .filter(|(_, row, _)| *row == own)
        .map(|(name, _, regex)| (name, regex))
        .collect();
    let named = model_type.and_then(|t| {
        MODEL_TYPE_PRE
            .iter()
            .find(|&&(models, _)| models == t)
            .map(|&(_, row)| row)
    });
    spelled
        .iter()
        .find(|(name, _)| Some(*name) == named)
        .or_else(|| spelled.first())
        .map(|&(name, ref regex)| (name, regex.clone()))
        .ok_or_else(|| {
            bad(format!(
                "tokenizer.json.pre_tokenizer {pre} is unsupported; supported rows: {}",
                pre_names()
            ))
        })
}

/// `tokenizer.json`.
const TOKENIZER: &Fields = &[
    ("version", Only(r#"["1.0"]"#)),
    // HF truncates or pads an encoding only when these are set.
    ("truncation", Only("[null]")),
    ("padding", Only("[null]")),
    ("added_tokens", Read),
    // NFC is written as `tokenizer.ggml.normalizer`, which serving applies; an empty Sequence
    // normalizes nothing, as null does.
    // PIN(2026-11-04): the empty Sequence is DeepSeek-V4.1's normalizer.
    (
        "normalizer",
        Only(r#"[null, {"type":"NFC"}, {"type":"Sequence","normalizers":[]}]"#),
    ),
    // The row it is, in `PRE`; the keys of `keys` take it from there.
    ("pre_tokenizer", Read),
    // Read by [`post_processor`]: a ByteLevel that moves no id, or a Sequence of one and the
    // BOS template Llama 3's folder carries.
    ("post_processor", Read),
    (
        "decoder",
        Need(concat!(
            "[",
            byte_level!(false, false, false),
            ",",
            byte_level!(true, true, true),
            // ERNIE's: the pipeline's own ByteLevel (`trim_offsets` trims an encoding's offsets,
            // which decoding does not read).
            ",",
            byte_level!(false, true, false),
            "]"
        )),
    ),
    ("model", Read),
];

/// `tokenizer.json`'s `model`: the BPE serving runs, ids and merges only.
const MODEL: &Fields = &[
    ("type", Need(r#"["BPE"]"#)),
    ("vocab", Read),
    ("merges", Read),
    ("dropout", Only("[null, 0, 0.0]")),
    // A name or null; `keys` takes a name only of a vocabulary that holds every byte
    // (`byte_alphabet`), where no piece is unknown.
    ("unk_token", Read),
    ("continuing_subword_prefix", Only(r#"[null, ""]"#)),
    ("end_of_word_suffix", Only(r#"[null, ""]"#)),
    ("fuse_unk", Only("[false]")),
    // `keys` takes true only of a vocabulary that holds every byte (`byte_alphabet`), where no
    // byte falls back.
    ("byte_fallback", Only("[false, true]")),
    // The pre-tokenizer row's own value ([`PRE`]); an absent key is HF's default, false.
    ("ignore_merges", Only("[false, true]")),
];

/// An added token, in `added_tokens` (with [`ID`]) or as `tokenizer_config.json` gives one.
/// Serving matches its text as written wherever it occurs.
const TOKEN: &Fields = &[
    ("content", Read),
    ("special", Read),
    // false; absent only on a special token, which HF then reads as not normalized.
    ("normalized", Read),
    ("single_word", Only("[false]")),
    ("lstrip", Only("[false]")),
    ("rstrip", Only("[false]")),
    // transformers' class tag of a token it serialized.
    ("__type", Only(r#"["AddedToken"]"#)),
];

const ID: &Fields = &[("id", Read)];

/// Whether `tokenizer.json`'s normalizer changes no text: none, or a Sequence of none.
fn plain(tok: &Json) -> bool {
    tok["normalizer"].is_null()
        || tok["normalizer"] == serde_json::json!({"type":"Sequence","normalizers":[]})
}

/// Whether an occurrence of `a` and one of `b` can share a character: one holds the other, or an
/// end of one is the start of the other.
fn overlap(a: &str, b: &str) -> bool {
    let joins = |x: &str, y: &str| {
        x.char_indices()
            .skip(1)
            .any(|(i, _)| y.starts_with(&x[i..]))
    };
    a.contains(b) || b.contains(a) || joins(a, b) || joins(b, a)
}

/// Why a named special token of `tokenizer_config.json` that no header key holds is not read.
const UNUSED: &str = "a name for a token of tokenizer.json that HF adds to no text here; its id is the \
                      vocabulary's";

/// `tokenizer_config.json`.
const TOKENIZER_CONFIG: &Fields = &[
    ("added_tokens_decoder", Read),
    ("additional_special_tokens", Read),
    ("extra_special_tokens", Read),
    ("bos_token", Read),
    ("eos_token", Read),
    ("pad_token", Read),
    ("sep_token", Read),
    ("unk_token", Read),
    ("add_bos_token", Read),
    ("add_eos_token", Read),
    ("chat_template", Read),
    ("cls_token", Ignore(Type::String, UNUSED)),
    ("gmask_token", Ignore(Type::String, UNUSED)),
    ("add_prefix_space", Only("[false]")),
    (
        "legacy",
        Ignore(
            Type::Bool,
            "the slow SentencePiece tokenizer's spacing rule; the folder's tokenizer is \
             tokenizer.json's",
        ),
    ),
    (
        "sp_model_kwargs",
        Ignore(
            Type::Object,
            "the slow SentencePiece model's options; the folder's tokenizer is tokenizer.json's",
        ),
    ),
    ("do_lower_case", Only("[false]")),
    // The slow tokenizers' collapse of runs of spaces; tokenizer.json has no such step.
    ("remove_space", Only("[false]")),
    ("split_special_tokens", Only("[false]")),
    (
        "padding_side",
        Ignore(
            Type::String,
            "the side HF pads a batch's shorter sequences on; each sequence's ids are its own",
        ),
    ),
    // The reference's decoder cleans spaces by the pre-tokenizer's name (its `clean_spaces`),
    // not this key; the value moves nothing here.
    ("clean_up_tokenization_spaces", Only("[false, true]")),
    // Serving decodes invalid UTF-8 as U+FFFD.
    ("errors", Only(r#"["replace"]"#)),
    // The regex of the pre-tokenizer row, when present.
    ("pretokenize_regex", Read),
    // Each builds the tokenizer from tokenizer.json; `TokenizersBackend` is
    // transformers' class for a tokenizer.json with no class of its own.
    (
        "tokenizer_class",
        Only(
            r#"["Qwen2Tokenizer", "Qwen2TokenizerFast", "PreTrainedTokenizerFast", "TokenizersBackend", "ErnieChatTokenizer"]"#,
        ),
    ),
    (
        "model_max_length",
        Ignore(
            Type::Number,
            "HF warns past it and truncates only when asked; the context length is config.json's",
        ),
    ),
    // `ErnieChatTokenizer` is a `PreTrainedTokenizerFast` whose one vocabulary file is
    // tokenizer.json (tokenization_ernie.py: `vocab_files_names`).
    (
        "auto_map",
        Ignore(
            Type::Object,
            "the remote class `tokenizer_class` names, which builds the tokenizer from \
             tokenizer.json",
        ),
    ),
    // Both build the fast tokenizer from tokenizer.json.
    ("backend", Only(r#"["tokenizers"]"#)),
    ("fast_tokenizer", Only("[true]")),
    // No slow tokenizer's files: the folder's vocabulary is tokenizer.json's alone.
    ("vocab_file", Only("[null]")),
    ("merges_file", Only("[null]")),
    (
        "trust_remote_code",
        Ignore(
            Type::Bool,
            "whether HF may run the folder's own classes; the ids are tokenizer.json's",
        ),
    ),
    // The tensors HF's model call takes; the ids are tokenizer.json's either way.
    (
        "model_input_names",
        Only(r#"[["input_ids", "attention_mask"]]"#),
    ),
    (
        "is_local",
        Ignore(
            Type::Bool,
            "where HF loaded the folder from; no id depends on it",
        ),
    ),
    (
        "local_files_only",
        Ignore(
            Type::Bool,
            "whether HF may reach the hub for the folder; no id depends on it",
        ),
    ),
    (
        "processor_class",
        Ignore(
            Type::String,
            "the multimodal processor's class; the text tokenizer is tokenizer_class",
        ),
    ),
    (
        "tool_parser_type",
        Ignore(
            Type::String,
            "the serving framework's tool-call parser; serving parses tool calls by the model's family",
        ),
    ),
    (
        "chat_control_tokens",
        Ignore(
            Type::Array,
            "the chat template's markers; each is an added token of tokenizer.json",
        ),
    ),
    ("audio_bos_token", Ignore(Type::String, MEDIA)),
    ("audio_eos_token", Ignore(Type::String, MEDIA)),
    ("audio_token", Ignore(Type::String, MEDIA)),
    ("audio_out_token", Ignore(Type::String, MEDIA)),
    ("image_token", Ignore(Type::String, MEDIA)),
    ("video_token", Ignore(Type::String, MEDIA)),
    ("image_start_token", Ignore(Type::String, MEDIA)),
    ("image_end_token", Ignore(Type::String, MEDIA)),
    ("image_newline_token", Ignore(Type::String, MEDIA)),
    ("video_start_token", Ignore(Type::String, MEDIA)),
    ("video_end_token", Ignore(Type::String, MEDIA)),
    ("vision_bos_token", Ignore(Type::String, MEDIA)),
    ("vision_eos_token", Ignore(Type::String, MEDIA)),
    ("vision_start_token", Ignore(Type::String, MEDIA)),
    ("vision_end_token", Ignore(Type::String, MEDIA)),
    ("model_specific_special_tokens", Ignore(Type::Object, MEDIA)),
    (
        "response_template",
        Ignore(
            Type::Object,
            "transformers' patterns that split generated text into content, reasoning and tool \
             calls; the prompt's ids and rendering are the chat template's",
        ),
    ),
    // Inkling 2's own spelling of the BOS token's name; the id is tokenizer.json's either way,
    // and the header's BOS comes from the post-processor's template and the special ids.
    (
        "begin_of_text",
        Ignore(
            Type::String,
            "the BOS token's name in Inkling 2's config; the id is tokenizer.json's",
        ),
    ),
    // Inkling 2's message envelope: every special token the template wraps a message in, named
    // one a row; each is an added token of tokenizer.json, which serving matches as written.
    ("endoftext", Ignore(Type::String, ENVELOPE)),
    ("end_message", Ignore(Type::String, ENVELOPE)),
    ("message_model", Ignore(Type::String, ENVELOPE)),
    ("message_system", Ignore(Type::String, ENVELOPE)),
    ("message_tool", Ignore(Type::String, ENVELOPE)),
    ("message_user", Ignore(Type::String, ENVELOPE)),
    ("content_image", Ignore(Type::String, ENVELOPE)),
    ("content_invoke_tool_json", Ignore(Type::String, ENVELOPE)),
    ("content_invoke_tool_text", Ignore(Type::String, ENVELOPE)),
    ("content_model_end_sampling", Ignore(Type::String, ENVELOPE)),
    ("content_text", Ignore(Type::String, ENVELOPE)),
    ("content_thinking", Ignore(Type::String, ENVELOPE)),
    ("content_tool_error", Ignore(Type::String, ENVELOPE)),
    ("content_xml", Ignore(Type::String, ENVELOPE)),
    // The converter's flag for Mistral-family pre-tokenizer regexes; the pipeline this folder
    // runs is tokenizer.json's own.
    (
        "fix_mistral_regex",
        Ignore(
            Type::Bool,
            "the convert's flag for Mistral regexes; the pipeline is tokenizer.json's",
        ),
    ),
];

const MEDIA: &str = "the processor's media markers by name; each is an added token of \
    tokenizer.json, which serving matches as written";

const ENVELOPE: &str = "the message envelope's token names; each is an added token of \
    tokenizer.json, which serving matches as written";

const SAMPLING: &str = "a default of HF's generate; serving samples by each request, and no \
    prompt's ids or logits depend on it";

const SAMPLED: &str = "the default a request that names none samples by, which a written file carries \
    (`crate::generation`); no prompt's ids or logits depend on it";

/// `generation_config.json`.
const GENERATION: &Fields = &[
    ("bos_token_id", Read),
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    (
        "max_length",
        Ignore(
            Type::Number,
            "HF's generate stops at that many tokens; serving's limit is each request's, and no \
             prompt's ids or logits depend on it",
        ),
    ),
    (
        "max_new_tokens",
        Ignore(
            Type::Number,
            "HF's generate stops after that many new tokens; serving's limit is each request's, and \
             no prompt's ids or logits depend on it",
        ),
    ),
    ("do_sample", Ignore(Type::Bool, SAMPLED)),
    ("temperature", Ignore(Type::Number, SAMPLED)),
    ("top_k", Ignore(Type::Number, SAMPLED)),
    ("top_p", Ignore(Type::Number, SAMPLED)),
    ("repetition_penalty", Ignore(Type::Number, SAMPLING)),
    (
        "transformers_version",
        Ignore(
            Type::String,
            "the writer's library version; no id depends on it",
        ),
    ),
    (
        "_from_model_config",
        Ignore(
            Type::Bool,
            "whether HF made the file from the model's config; no id depends on it",
        ),
    ),
    (
        "output_attentions",
        Ignore(
            Type::Bool,
            "HF's forward returns the attentions beside an unchanged output",
        ),
    ),
    (
        "output_hidden_states",
        Ignore(
            Type::Bool,
            "HF's forward returns the hidden states beside an unchanged output",
        ),
    ),
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
];

/// An added token's object at `path`, `id` with its id: the keys [`TOKEN`] names and HF's
/// unnormalized matching, which a normalized token also has when the tokenizer's normalizer
/// changes no text (`plain`).
fn token(token: &Json, path: &str, id: bool, plain: bool) -> Result<(), Error> {
    let tables: &[&Fields] = if id { &[ID, TOKEN] } else { &[TOKEN] };
    schema::check(token, path, tables).map_err(Error::Vocab)?;
    if token.get("special").is_some_and(|v| !v.is_boolean()) {
        return Err(Error::Vocab(format!("{path}.special is not boolean")));
    }
    match token.get("normalized") {
        Some(Json::Bool(false)) => Ok(()),
        // PIN(2026-11-04): DeepSeek-V4.1's added tokens are normalized under a normalizer that
        // changes no text.
        Some(Json::Bool(true)) if plain => Ok(()),
        None if token["special"] == true => Ok(()),
        _ => Err(Error::Vocab(format!("{path}.normalized must be false"))),
    }
}

const SPECIAL: [(&str, &str); 5] = [
    ("bos", "bos_token_id"),
    ("eos", "eos_token_id"),
    ("unk", "unknown_token_id"),
    ("sep", "seperator_token_id"),
    ("pad", "padding_token_id"),
];

/// What a model's map tells the tokenizer reader: the vocabulary size and the special ids its
/// `config.json` names, its `model_type`, and optionally the [`PRE`] row its model has.
#[derive(Debug)]
pub struct VocabSpec {
    size: u32,
    /// The tokenizer's own size, where the model pads its vocabulary over it (Inkling 2's
    /// `unpadded_vocab_size`): the token list and its types hold this many, the embedding and
    /// the head the padded `size`.
    unpadded: Option<u32>,
    ids: [Option<Vec<u32>>; 5],
    model_type: Option<String>,
    pre: Option<&'static str>,
    /// The folder's tokenizer is SentencePiece: [`keys`] reads `tokenizer.model`.
    spm: bool,
    /// The model's `tokenizer.json` writes the BOS with a bare template whatever its row
    /// ([`VocabSpec::with_bare_bos`]).
    bare_bos: bool,
}

/// The name of [`VocabSpec`] before a folder's map held it.
pub type Config = VocabSpec;

impl VocabSpec {
    /// Read only the vocabulary fields, refusing malformed counts and ids by name. The
    /// `model_type` names the row where several spell one pipeline ([`MODEL_TYPE_PRE`]); its
    /// validation is the folder map's.
    pub fn parse(config: &Json) -> Result<Self, Error> {
        let bad = |s: &str| Error::Vocab(s.into());
        if !config.is_object() {
            return Err(bad("config.json is not an object"));
        }
        let text = config.get("text_config").unwrap_or(config);
        if !text.is_object() {
            return Err(bad("text_config is not an object"));
        }
        let size = text
            .get("vocab_size")
            .or_else(|| config.get("vocab_size"))
            .and_then(Json::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| bad("vocab_size must be a positive u32"))?;
        let unpadded = text
            .get("unpadded_vocab_size")
            .and_then(Json::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .map(|n| {
                if n == 0 || n > size {
                    return Err(bad(
                        "unpadded_vocab_size must be a positive u32 within vocab_size",
                    ));
                }
                Ok(n)
            })
            .transpose()?;
        let mut out = Self {
            size,
            unpadded,
            ids: std::array::from_fn(|_| None),
            model_type: config
                .get("model_type")
                .and_then(Json::as_str)
                .map(str::to_string),
            pre: None,
            spm: false,
            bare_bos: false,
        };
        for (i, (kind, _)) in SPECIAL.iter().enumerate() {
            let key = format!("{kind}_token_id");
            out.ids[i] = config
                .get(&key)
                .filter(|v| !v.is_null())
                .or_else(|| text.get(&key).filter(|v| !v.is_null()))
                .map(|v| out.token_ids(&key, v))
                .transpose()?;
        }
        Ok(out)
    }

    /// The model's tokenizer has the [`PRE`] row `name`: [`keys`] refuses a `tokenizer.json`
    /// whose pre-tokenizer is another row. A name of a tiktoken row (`kimi-k2`) makes [`keys`]
    /// read the folder's `tiktoken.model`. A name no row has is refused here.
    pub fn with_pre(mut self, name: &'static str) -> Result<Self, Error> {
        if !PRE.iter().any(|&(row, _, _)| row == name) && !tiktoken::is_pre(name) {
            return Err(Error::Vocab(format!(
                "pre-tokenizer row {name:?} is not one of {}",
                pre_names()
            )));
        }
        self.pre = Some(name);
        Ok(self)
    }

    /// The model's tokenizer is SentencePiece ([`spm_keys`]): the folder's `tokenizer.model` is
    /// its vocabulary, as llama.cpp's converter writes it, and `tokenizer.json` is held to it.
    #[must_use]
    pub const fn with_spm(mut self) -> Self {
        self.spm = true;
        self
    }

    /// The model's `tokenizer.json` writes the BOS with a bare `TemplateProcessing` (no ByteLevel
    /// before it) over a row whose files usually do not (Muse Glimmer's `gpt-4o` pipeline): the
    /// spelling is accepted, and its token must still be the BOS the config names (a row of
    /// [`BARE_BOS`] exports the template's token instead). A map says so for its model alone; a
    /// folder of any other model under the same row still refuses the spelling.
    #[must_use]
    pub const fn with_bare_bos(mut self) -> Self {
        self.bare_bos = true;
        self
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// The count of tokens the tokenizer holds: its own size where the model pads its
    /// vocabulary, the vocabulary's size itself where it does not.
    #[must_use]
    pub fn token_count(&self) -> u32 {
        self.unpadded.unwrap_or(self.size)
    }

    /// The last EOS id resets the PLE hash; GGUF's tokenizer uses the first.
    pub fn ple_eos(&self) -> Option<u32> {
        self.ids[1].as_ref()?.last().copied()
    }

    fn token_id(&self, key: &str, v: &Json) -> Result<u32, Error> {
        let id = v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Error::Vocab(format!("{key} {v} is not a token id in u32")))?;
        if id >= self.size {
            return Err(Error::Vocab(format!(
                "{key} {id} is outside the vocabulary of {}",
                self.size
            )));
        }
        Ok(id)
    }

    fn token_ids(&self, key: &str, v: &Json) -> Result<Vec<u32>, Error> {
        match v {
            Json::Array(a) if !a.is_empty() => a.iter().map(|v| self.token_id(key, v)).collect(),
            Json::Array(_) => Err(Error::Vocab(format!("{key} is an empty token id list"))),
            _ => self.token_id(key, v).map(|id| vec![id]),
        }
    }
}

/// A repo's tokenizer as GGUF's `tokenizer.*` keys, with the ids serving must treat as HF does.
#[derive(Debug)]
pub struct Keys {
    pub keys: Vec<(String, Value)>,
    /// The added tokens' ids serving must split a text on: what HF splits on before BPE, and exactly
    /// the ids the keys type CONTROL, UNKNOWN or USER_DEFINED, which serving's loader splits on.
    pub added: Vec<u32>,
    /// A SentencePiece folder's plain (not special) added tokens of its `tokenizer.json`; a
    /// byte-level BPE vocabulary has none here (its plain added tokens are in `added`, typed
    /// USER_DEFINED). HF splits a text on each, so serving must encode each one's spelling as that one
    /// id: the keys type those the vocabulary's own merges would not form as one piece USER_DEFINED
    /// (in `added`), and leave a whitespace-only piece (a run of `\n`, `\t` or the metaspace mark)
    /// NORMAL for the merges. Serving's loader also makes a control token of one where the
    /// reference's names promote it (`<end_of_turn>`, `</s>`).
    pub plain_added: Vec<u32>,
    /// The ids serving stops at: `generation_config.json`'s `eos_token_id`, else `config.json`'s,
    /// else the EOS id, and the token `tokenizer_config.json` names as the EOS.
    pub stop: Vec<u32>,
}

/// A tokenizer's vocabulary as the GGUF keys spell it: every id's token and type, the merges in
/// HF's rank order, the added tokens by id (content, special), and every token's name by id.
struct Vocabulary<'a> {
    tokens: Vec<Value>,
    types: Vec<Value>,
    merges: Vec<Value>,
    added: HashMap<u32, (&'a str, bool)>,
    by_name: HashMap<&'a str, u32>,
}

/// The vocabulary of `tokenizer.json` (`model` its `model`), its added tokens checked against
/// `tokenizer_config.json` (`tc`), and its merges.
fn vocabulary<'a>(
    model: &'a Json,
    tok: &'a Json,
    tc: &Json,
    spec: &VocabSpec,
) -> Result<Vocabulary<'a>, Error> {
    let bad = |what: String| Error::Vocab(what);
    let plain = plain(tok);
    let vocab = model["vocab"]
        .as_object()
        .ok_or_else(|| bad("tokenizer.json has no model.vocab".into()))?;
    let mut by_id: HashMap<u32, &str> = HashMap::new();
    let mut by_name: HashMap<&str, u32> = HashMap::new();
    for (t, id) in vocab {
        let id = spec.token_id(&format!("model.vocab[{t:?}] id"), id)?;
        if by_id.contains_key(&id) {
            return Err(bad(format!("duplicate vocabulary id {id}")));
        }
        by_id.insert(id, t);
        by_name.insert(t, id);
    }
    let mut added: HashMap<u32, (&str, bool)> = HashMap::new();
    let (mut normalized, mut unnormalized) = (Vec::new(), Vec::new());
    for (i, a) in tok
        .get("added_tokens")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_array()
                .ok_or_else(|| bad("added_tokens is not an array".into()))
        })
        .transpose()?
        .into_iter()
        .flatten()
        .enumerate()
    {
        let id = spec.token_id("added_tokens.id", &a["id"])?;
        let t = a["content"]
            .as_str()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| bad(format!("added token {a} has no content")))?;
        if added.contains_key(&id)
            || by_id.get(&id).is_some_and(|&old| old != t)
            || by_name.get(t).is_some_and(|&old| old != id)
        {
            return Err(bad(format!(
                "conflicting added token id {id} or content {t:?}"
            )));
        }
        token(a, &format!("added_tokens[{i}]"), true, plain)?;
        by_name.insert(t, id);
        added.insert(id, (t, a["special"] == true));
        by_id.insert(id, t);
        if a["normalized"] == true {
            normalized.push(t);
        } else {
            unnormalized.push(t);
        }
    }
    // HF cuts the unnormalized added tokens out of the text before it looks for the normalized
    // ones in what is left, where serving looks for both in one leftmost-longest pass: the two
    // cut alike only while no token of one kind can share a character with one of the other.
    for &n in &normalized {
        if let Some(&u) = unnormalized.iter().find(|&&u| overlap(n, u)) {
            return Err(bad(format!(
                "added tokens {n:?} (normalized) and {u:?} (unnormalized) can overlap in a text, \
                 which HF cuts at the unnormalized one first"
            )));
        }
    }
    if let Some(decoder) = tc.get("added_tokens_decoder") {
        let decoder = decoder
            .as_object()
            .ok_or_else(|| bad("added_tokens_decoder is not an object".into()))?;
        for (id, t) in decoder {
            let path = format!("added_tokens_decoder[{id}]");
            token(t, &path, false, plain)?;
            let entry = id.parse::<u32>().ok().and_then(|id| added.get(&id));
            if !entry.is_some_and(|&(content, special)| {
                t["content"].as_str() == Some(content)
                    && t.get("special")
                        .is_none_or(|v| v.as_bool() == Some(special))
            }) {
                return Err(bad(format!(
                    "{path} content or special disagrees with tokenizer.json added_tokens"
                )));
            }
        }
    }
    let mut declared = Vec::new();
    if let Some(tokens) = tc.get("additional_special_tokens") {
        let tokens = tokens
            .as_array()
            .ok_or_else(|| bad("additional_special_tokens is not an array".into()))?;
        declared.extend(tokens.iter().map(|v| ("additional_special_tokens", v)));
    }
    // transformers writes the extra special tokens as an object of names to tokens, or as a list.
    match tc.get("extra_special_tokens") {
        None => {}
        Some(Json::Object(tokens)) => {
            declared.extend(tokens.values().map(|v| ("extra_special_tokens", v)));
        }
        Some(Json::Array(tokens)) => {
            declared.extend(tokens.iter().map(|v| ("extra_special_tokens", v)));
        }
        Some(_) => {
            return Err(bad(
                "extra_special_tokens is not an object or an array".into()
            ));
        }
    }
    for (field, t) in declared {
        if !t.is_string() {
            token(t, field, false, plain)?;
        }
        let content = t.as_str().or_else(|| t["content"].as_str());
        if !content.is_some_and(|c| added.values().any(|&(t, special)| t == c && special)) {
            return Err(bad(format!("{field} {t} is no special added token")));
        }
    }
    let (mut tokens, mut types) = (Vec::new(), Vec::new());
    for id in 0..spec.token_count() {
        let (t, ty) = match (by_id.get(&id), added.get(&id)) {
            (None, _) => {
                let pad = format!("[PAD{id}]");
                if by_name.contains_key(pad.as_str()) {
                    return Err(bad(format!(
                        "token {pad:?} spells the filler of unused id {id}"
                    )));
                }
                (pad, 5)
            }
            (Some(t), Some(&(_, true))) => (t.to_string(), 3),
            (Some(t), Some(_)) => (t.to_string(), 4),
            (Some(t), None) => (t.to_string(), 1),
        };
        tokens.push(Value::String(t));
        types.push(Value::I32(ty));
    }
    let pairs = model["merges"]
        .as_array()
        .ok_or_else(|| bad("tokenizer.json has no model.merges".into()))?
        .iter()
        .map(|m| {
            let pair = match m {
                Json::String(s) => s.split_once(' '),
                Json::Array(p) if p.len() == 2 => p[0].as_str().zip(p[1].as_str()),
                _ => None,
            };
            let (a, b) = pair
                .filter(|(a, b)| {
                    !a.is_empty() && !b.is_empty() && !a.contains(' ') && !b.contains(' ')
                })
                .ok_or_else(|| bad(format!("model.merges: {m} is not a pair of two tokens")))?;
            if !vocab.contains_key(a)
                || !vocab.contains_key(b)
                || !vocab.contains_key(&format!("{a}{b}"))
            {
                return Err(bad(format!(
                    "model.merges: {m} names a token outside model.vocab"
                )));
            }
            Ok((a, b))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    // HF ranks a pair listed twice by its last place, serving by its first: keep the last.
    let last: HashMap<_, _> = pairs.iter().enumerate().map(|(i, p)| (p, i)).collect();
    let merges = pairs
        .iter()
        .enumerate()
        .filter(|(i, p)| last[p] == *i)
        .map(|(_, (a, b))| Value::String(format!("{a} {b}")))
        .collect();
    Ok(Vocabulary {
        tokens,
        types,
        merges,
        added,
        by_name,
    })
}

/// [`special_ids`]: the `tokenizer.ggml.<kind>_token_id` keys and the generation stop ids.
type SpecialIds = (Vec<(String, Value)>, Option<Vec<u32>>);

/// The special ids the keys export, as `tokenizer.ggml.<kind>_token_id` keys, and the
/// generation stop ids: each kind's token named in `tokenizer_config.json` (`tc`), else
/// `config.json`'s id, else `generation_config.json`'s. The stop ids are the EOS ids of
/// `generation_config.json`, else `config.json`'s, else the exported EOS id, and the EOS token
/// `tc` names.
fn special_ids(
    tc: &Json,
    generation: &Json,
    spec: &VocabSpec,
    added: &HashMap<u32, (&str, bool)>,
    plain: bool,
) -> Result<SpecialIds, Error> {
    let bad = |what: String| Error::Vocab(what);
    let mut ids = Vec::new();
    let mut stop = None;
    for (i, (kind, key)) in SPECIAL.iter().enumerate() {
        let named = match &tc[format!("{kind}_token")] {
            Json::Null => None,
            Json::String(s) => Some(s.as_str()),
            v => {
                token(v, &format!("{kind}_token"), false, plain)?;
                Some(v.get("content").and_then(Json::as_str).ok_or_else(|| {
                    bad(format!("{kind}_token {v} is not a token or an added token"))
                })?)
            }
        };
        let field = format!("{kind}_token_id");
        let generated = generation
            .get(&field)
            .filter(|v| !v.is_null())
            .map(|v| spec.token_ids(&field, v))
            .transpose()?;
        let id = match named {
            Some(t) => Some(
                added
                    .iter()
                    .find(|(_, (c, _))| *c == t)
                    .map(|(&id, _)| id)
                    .ok_or_else(|| bad(format!("{kind}_token {t:?} is no added token")))?,
            ),
            None => spec.ids[i]
                .as_ref()
                .or(generated.as_ref())
                .and_then(|ids| ids.first().copied()),
        };
        if *kind == "eos" {
            // HF's generate stops at any of the config's ids; the tokenizer's own EOS is added
            // when it names one, or every answer would run past the token its template closes a
            // turn with. With none named, the exported id stands in only for a config of no id.
            let mut ids = generated
                .or_else(|| spec.ids[i].clone())
                .unwrap_or_default();
            if named.is_some() || ids.is_empty() {
                ids.extend(id);
            }
            stop = (!ids.is_empty()).then_some(ids);
        } else if *kind == "pad" && named.is_some() {
            // gguf-py's SpecialVocab takes the named token and reads a config's id only for a
            // kind it has not set; no id and no serving path reads the pad id.
        } else if let Some(other) = [&spec.ids[i], &generated]
            .into_iter()
            .flatten()
            .flatten()
            .find(|&&other| Some(other) != id)
        {
            return Err(bad(format!(
                "{field} {other} disagrees with the exported {kind} id {id:?}"
            )));
        }
        if let Some(id) = id {
            ids.push((format!("tokenizer.ggml.{key}"), Value::U32(id)));
        }
    }
    Ok((ids, stop))
}

/// The ByteLevel post-processors that move no id: the spellings a `tokenizer.json` carries,
/// whose `add_prefix_space` and `use_regex` act on no text and whose `trim_offsets` is clear.
fn byte_level_posts() -> [Json; 2] {
    [
        byte_level!(false, false, false),
        byte_level!(true, false, true),
    ]
    .map(|spelled| serde_json::from_str(spelled).expect("a ByteLevel post-processor is JSON"))
}

/// `tokenizer.json.post_processor`: absent, a lone ByteLevel that moves no id, or the Sequence
/// Llama 3's folder carries — a ByteLevel that moves no id, then a `TemplateProcessing` whose
/// single template writes one special token before the text. That token must be the BOS the
/// exported keys name (`bos`, the exported BOS id), and the template is what makes the header's
/// `add_bos_token` true. The pair template encodes two texts, which serving never does: its
/// pieces are read, their order and tokens free. Everything else — another processor, a
/// template of another shape, a token that is not the BOS, a template without the token's
/// `special_tokens` entry, an entry that names another id — is refused by name.
fn post_processor<'a>(
    post: Option<&'a Json>,
    bos: Option<u32>,
    by_name: &HashMap<&str, u32>,
    rule: Bos,
) -> Result<Option<(&'a str, u32)>, Error> {
    let bad = |what: String| Error::Vocab(what);
    let bare = rule.is_bare();
    let Some(post) = post.filter(|v| !v.is_null()) else {
        return if bare {
            Err(bad(
                "tokenizer.json.post_processor is absent, where this row's is a bare template \
                 that adds the BOS first"
                    .into(),
            ))
        } else {
            Ok(None)
        };
    };
    let unsupported = || {
        bad(format!(
            "tokenizer.json.post_processor {post} is unsupported; {}",
            if bare {
                "it is a bare template that adds the BOS first"
            } else {
                "it is absent, a ByteLevel that moves no id, or a Sequence of one and a template \
                 that adds the BOS first"
            }
        ))
    };
    let template = if bare {
        post
    } else {
        if byte_level_posts().iter().any(|v| v == post) {
            return Ok(None);
        }
        if post["type"] != "Sequence" || post.as_object().is_none_or(|o| o.len() != 2) {
            return Err(unsupported());
        }
        if !post.get("processors").is_some_and(|v| v.is_array()) {
            return Err(unsupported());
        }
        let processors = post["processors"].as_array().expect("an array");
        if processors.len() != 2 || !byte_level_posts().iter().any(|v| v == &processors[0]) {
            return Err(unsupported());
        }
        &processors[1]
    };
    if template["type"] != "TemplateProcessing"
        || !template.as_object().is_some_and(|o| {
            o.keys()
                .all(|k| matches!(k.as_str(), "type" | "single" | "pair" | "special_tokens"))
        })
    {
        return Err(unsupported());
    }
    // A piece: `SpecialToken` or `Sequence`, a token's text (or `A`/`B` for the input), and the
    // sequence it belongs to.
    fn piece(p: &Json) -> Option<(&str, &str, i64)> {
        let object = p.as_object()?;
        if object.len() != 1 {
            return None;
        }
        let (kind, body) = object.iter().next()?;
        if kind != "SpecialToken" && kind != "Sequence" {
            return None;
        }
        let body = body.as_object()?;
        if body.len() != 2 {
            return None;
        }
        Some((
            kind,
            body.get("id")?.as_str()?,
            body.get("type_id")?.as_i64()?,
        ))
    }
    let single = template["single"].as_array().ok_or_else(unsupported)?;
    let bad_template = || {
        bad(format!(
            "tokenizer.json.post_processor {post} has no single template of one special token \
             then the text"
        ))
    };
    if single.len() != 2 {
        return Err(bad_template());
    }
    let (kind, token, type_id) = piece(&single[0]).ok_or_else(bad_template)?;
    if kind != "SpecialToken" || type_id != 0 {
        return Err(bad_template());
    }
    let (kind, sequence, type_id) = piece(&single[1]).ok_or_else(bad_template)?;
    if kind != "Sequence" || sequence != "A" || type_id != 0 {
        return Err(bad_template());
    }
    if let Some(pair) = template.get("pair").filter(|v| !v.is_null())
        && !pair
            .as_array()
            .is_some_and(|pieces| pieces.iter().all(|p| piece(p).is_some()))
    {
        return Err(unsupported());
    }
    if let Some(tokens) = template.get("special_tokens").filter(|v| !v.is_null()) {
        let tokens = tokens.as_object().ok_or_else(|| {
            bad("tokenizer.json.post_processor special_tokens is not an object".into())
        })?;
        for (name, entry) in tokens {
            let id = by_name.get(name.as_str()).copied().ok_or_else(|| {
                bad(format!(
                    "tokenizer.json.post_processor special_tokens names {name:?}, no token of \
                     this vocabulary"
                ))
            })?;
            if entry["id"].as_str() != Some(name.as_str())
                || entry["tokens"] != serde_json::json!([name])
                || entry["ids"] != serde_json::json!([id])
            {
                return Err(bad(format!(
                    "tokenizer.json.post_processor special_tokens {name:?} does not spell its \
                     id {id}"
                )));
            }
        }
    }
    let id = by_name.get(token).copied().ok_or_else(|| {
        bad(format!(
            "tokenizer.json.post_processor names {token:?}, no token of this vocabulary"
        ))
    })?;
    if rule != Bos::Template && Some(id) != bos {
        return Err(bad(format!(
            "tokenizer.json.post_processor names {token:?} (id {id}), not the exported bos \
             token (id {bos:?})"
        )));
    }
    // The entry is what ties the name the template writes to an id, so a template without it
    // resolves the BOS through the vocabulary instead of the mapping the tokenizer runs by.
    if !template["special_tokens"]
        .as_object()
        .is_some_and(|tokens| tokens.contains_key(token))
    {
        return Err(bad(format!(
            "tokenizer.json.post_processor names {token:?} with no special_tokens entry for it"
        )));
    }
    Ok(Some((token, id)))
}

/// HF's `unk_token` and `byte_fallback` act on a piece the vocabulary lacks. Where either is set
/// the vocabulary must hold the byte-level token of every byte that occurs in UTF-8 text (all but
/// 0xC0, 0xC1 and 0xF5 to 0xFF, which no encoded string holds), so no piece of a ByteLevel word is
/// unknown and serving's BPE, which skips such a piece, makes HF's ids; an `unk_token` must name a
/// token of the vocabulary. Refused by name otherwise.
fn byte_alphabet(
    model: &Json,
    tokens: &[Value],
    by_name: &HashMap<&str, u32>,
) -> Result<(), Error> {
    let bad = |what: String| Error::Vocab(what);
    let unk = match &model["unk_token"] {
        Json::Null => None,
        Json::String(name) => Some(name.as_str()),
        v => {
            return Err(bad(format!(
                "tokenizer.json.model.unk_token {v} is not a name"
            )));
        }
    };
    if let Some(name) = unk
        && !by_name.contains_key(name)
    {
        return Err(bad(format!(
            "tokenizer.json.model.unk_token {name:?} is no token of this vocabulary"
        )));
    }
    if unk.is_none() && model["byte_fallback"] != Json::Bool(true) {
        return Ok(());
    }
    let held: std::collections::HashSet<&str> = tokens
        .iter()
        .filter_map(|t| match t {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    let mut buf = [0u8; 4];
    let missing: Vec<usize> = tokenizer::byte_to_cpt_table()
        .iter()
        .enumerate()
        .filter(|&(byte, &cp)| {
            !matches!(byte, 0xC0 | 0xC1 | 0xF5..=0xFF)
                && char::from_u32(cp)
                    .is_none_or(|c| !held.contains(c.encode_utf8(&mut buf) as &str))
        })
        .map(|(byte, _)| byte)
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(bad(format!(
            "tokenizer.json.model sets unk_token or byte_fallback, and its vocabulary lacks the \
             byte-level tokens of the bytes {missing:?}, which UTF-8 text holds: a piece of a word \
             would be unknown"
        )))
    }
}

/// What a row's post-processor says of the BOS.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bos {
    /// A Sequence of a ByteLevel and a template whose token is the BOS the config names.
    Exported,
    /// A bare template ([`VocabSpec::with_bare_bos`]) whose token is the BOS the config names.
    Bare,
    /// A bare template ([`BARE_BOS`]): its token is the BOS, the header exports it, and the
    /// config's `bos_token_id` is what the chat protocol writes itself.
    Template,
}

impl Bos {
    /// The post-processor is the template alone, with no ByteLevel before it.
    fn is_bare(self) -> bool {
        self != Bos::Exported
    }
}

/// The chat template of the repo at `dir`: `chat_template.jinja`, else `tokenizer_config.json`'s
/// (`tc`) `chat_template`; a value that is not a string is refused by name.
fn chat_template(dir: &Path, tc: &Json) -> Result<Option<String>, Error> {
    match fs::read_to_string(dir.join("chat_template.jinja")) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            match tc.get("chat_template").filter(|v| !v.is_null()) {
                Some(v) => Ok(Some(
                    v.as_str()
                        .ok_or_else(|| Error::Vocab(format!("chat_template {v} is not a string")))?
                        .to_string(),
                )),
                None => Ok(None),
            }
        }
        Err(e) => Err(Error::Io(
            dir.join("chat_template.jinja").display().to_string(),
            e,
        )),
    }
}

/// The `tokenizer.*` keys of the repo at `dir`: [`spm_keys`]'s when the model's tokenizer is
/// SentencePiece; [`tiktoken`]'s when the model names a tiktoken row, or the folder has
/// `tiktoken.model` and no `tokenizer.json`; else `tokenizer.json`'s.
///
/// # Errors
///
/// A file that cannot be read or parsed; in `tokenizer.json`, its `model`, an added token,
/// `tokenizer_config.json` or `generation_config.json`, a key the tables of this module do not
/// name or a value they do not allow; a pre-tokenizer no row of [`PRE`] spells or other than the
/// row `spec` names, a `pretokenize_regex` no row splits by, and an `ignore_merges` other than
/// the row's; a `tokenizer.json` without its vocabulary or merges, or with a merge that is not two tokens without a space whose
/// operands and joined token are all in its vocabulary; an added token whose id or content
/// conflicts; a token spelled as an unused id's `[PAD<id>]`; a vocabulary size
/// `config.json` does not give; a special token in `tokenizer_config.json` that is neither a
/// string nor an added token's object, or that no added token spells; a special token id that is
/// not an id or a list of them, lies outside the vocabulary, or is a BOS, pad, unknown or
/// separator id other than the one exported; a `post_processor` other than the ByteLevel
/// spellings that move no id or the BOS template, or a template that names a token other than
/// the exported BOS or carries no `special_tokens` entry for it; an `add_bos_token` or
/// `add_eos_token` that is not
/// boolean, and a `chat_template` that is not a string, each by name.
pub fn keys(dir: &Path, spec: &VocabSpec) -> Result<Keys, Error> {
    let bad = |what: String| Error::Vocab(what);
    let compat = dir.join("tokenizer-compat");
    let tok_dir = if !dir.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists()
    {
        compat.as_path()
    } else {
        dir
    };
    if spec.spm {
        return spm_keys(dir, spec);
    }
    if spec.pre.is_some_and(tiktoken::is_pre)
        || (!tok_dir.join("tokenizer.json").exists() && dir.join("tiktoken.model").exists())
    {
        return tiktoken::keys(dir, spec);
    }
    let read_tok = |file: &str| crate::read_json(tok_dir, file, Error::Io, Error::Json);
    let read_root = |file: &str| crate::read_json(dir, file, Error::Io, Error::Json);
    let tok = read_tok("tokenizer.json")?
        .ok_or_else(|| bad("no tokenizer.json (and no tiktoken.model)".into()))?;
    let tc = read_tok("tokenizer_config.json")?.unwrap_or_else(|| serde_json::json!({}));
    let generation = read_root("generation_config.json")?.unwrap_or_else(|| serde_json::json!({}));
    for (file, value, table) in [
        ("tokenizer.json", &tok, TOKENIZER),
        ("tokenizer_config.json", &tc, TOKENIZER_CONFIG),
        ("generation_config.json", &generation, GENERATION),
    ] {
        schema::check(value, file, &[table]).map_err(bad)?;
    }
    let (pre, regex) = pre_row(tok.get("pre_tokenizer"), spec.model_type.as_deref())?;
    if let Some(expected) = spec.pre.filter(|&expected| expected != pre) {
        return Err(bad(format!(
            "tokenizer.json.pre_tokenizer is the {pre:?} row, where this model's is {expected:?}"
        )));
    }
    // A construction argument of transformers' Qwen2Tokenizer: the pipeline a loaded folder runs is
    // `tokenizer.json`'s, so a regex of another row is not the folder's pipeline, and one no row
    // spells is a pipeline this converter cannot name.
    if let Some(v) = tc
        .get("pretokenize_regex")
        .filter(|&v| *v != regex && !rows().any(|(_, _, r)| *v == r))
    {
        return Err(bad(format!(
            "tokenizer_config.json.pretokenize_regex {v} is unsupported; the rows split by: {}",
            rows()
                .map(|(name, _, r)| format!("{name} {r:?}"))
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    let model = tok
        .get("model")
        .ok_or_else(|| bad("tokenizer.json has no model".into()))?;
    schema::check(model, "model", &[MODEL]).map_err(bad)?;
    let ignored = model["ignore_merges"].as_bool().unwrap_or(false);
    if ignored != ignores_merges(pre) {
        return Err(bad(format!(
            "tokenizer.json.model.ignore_merges is {ignored}, where the {pre:?} row's is {}",
            ignores_merges(pre)
        )));
    }
    let nfc = tok["normalizer"] == serde_json::json!({"type":"NFC"});
    let Vocabulary {
        tokens,
        types,
        merges,
        added,
        by_name,
    } = vocabulary(model, &tok, &tc, spec)?;
    byte_alphabet(model, &tokens, &by_name)?;
    let mut out = vec![
        (
            "tokenizer.ggml.model".to_string(),
            Value::String("gpt2".into()),
        ),
        ("tokenizer.ggml.pre".to_string(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".to_string(), Value::Array(tokens)),
        ("tokenizer.ggml.token_type".to_string(), Value::Array(types)),
        ("tokenizer.ggml.merges".to_string(), Value::Array(merges)),
    ];
    if nfc {
        out.push((
            "tokenizer.ggml.normalizer".into(),
            Value::String("NFC".into()),
        ));
    }
    let (ids, stop) = special_ids(&tc, &generation, spec, &added, plain(&tok))?;
    let bos = ids
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.bos_token_id")
        .and_then(|(_, v)| match v {
            Value::U32(id) => Some(*id),
            _ => None,
        });
    // The BOS template the post-processor spells is the header's `add_bos_token`; without one
    // the key the config writes stands.
    let rule = if BARE_BOS.contains(&pre) {
        Bos::Template
    } else if spec.bare_bos {
        Bos::Bare
    } else {
        Bos::Exported
    };
    let template = post_processor(tok.get("post_processor"), bos, &by_name, rule)?;
    let mut ids = ids;
    if let (Bos::Template, Some((_, id))) = (rule, template) {
        let value = Value::U32(id);
        match ids
            .iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.bos_token_id")
        {
            Some(entry) => entry.1 = value,
            None => ids.push(("tokenizer.ggml.bos_token_id".to_string(), value)),
        }
    }
    out.extend(ids);
    for kind in ["bos", "eos"] {
        let key = format!("add_{kind}_token");
        let set = tc.get(&key).filter(|v| !v.is_null());
        let mut b = match set {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| bad(format!("{key} {v} is not boolean")))?,
            None => false,
        };
        if kind == "bos" && template.is_some() {
            if set == Some(&Json::Bool(false)) {
                return Err(bad(format!(
                    "{key} false disagrees with the post-processor, whose template adds the \
                     bos first"
                )));
            }
            b = true;
        }
        out.push((format!("tokenizer.ggml.{key}"), Value::Bool(b)));
    }
    if let Some(t) = chat_template(tok_dir, &tc)? {
        out.push(("tokenizer.chat_template".to_string(), Value::String(t)));
    }
    let mut stop = stop
        .filter(|ids| !ids.is_empty())
        .ok_or_else(|| bad("eos_token_id defines no generation stop tokens".into()))?;
    stop.sort_unstable();
    stop.dedup();
    out.push((
        "tokenizer.bloomery.eog_token_ids".into(),
        Value::Array(stop.iter().copied().map(Value::U32).collect()),
    ));
    let mut added: Vec<u32> = added.into_keys().collect();
    added.sort_unstable();
    Ok(Keys {
        keys: out,
        added,
        plain_added: Vec::new(),
        stop,
    })
}

/// A SentencePiece folder's `tokenizer_config.json` keys beside [`TOKENIZER_CONFIG`]'s: the class
/// builds no vocabulary from `tokenizer.json`, and the chat parser's two keys move no token.
const SPM_CONFIG: &Fields = &[
    ("tokenizer_class", Read),
    (
        "response_template",
        Ignore(
            Type::Object,
            "the chat parser's field anchors; the turn is chat_template.jinja's",
        ),
    ),
    (
        "sanitize_control_tokens",
        Ignore(
            Type::Bool,
            "whether the chat parser strips control tokens from a message's text: a serving \
             choice no token depends on",
        ),
    ),
];

/// One field of a protobuf message: its number, its wire type, its bytes (a length-delimited
/// field's, a fixed number's) and its varint.
struct Proto<'a> {
    number: u32,
    wire: u8,
    bytes: &'a [u8],
    varint: u64,
}

/// The fields of the protobuf message `buf`, in order.
///
/// # Errors
///
/// A varint past ten bytes or past `u64`, a length past the buffer, and a wire type this reader
/// does not decode (a group's), each by name.
fn proto<'a>(what: &str, buf: &'a [u8]) -> Result<Vec<Proto<'a>>, Error> {
    let bad = |why: String| Error::Vocab(format!("{what}: {why}"));
    let varint = |at: &mut usize| -> Result<u64, Error> {
        let mut v = 0u64;
        for i in 0..10 {
            let b = buf
                .get(*at)
                .copied()
                .ok_or_else(|| bad("a varint runs past the end".into()))?;
            *at += 1;
            if i == 9 && b > 1 {
                return Err(bad("a varint passes u64".into()));
            }
            v |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("a varint passes ten bytes".into()))
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < buf.len() {
        let tag = varint(&mut at)?;
        let number =
            u32::try_from(tag >> 3).map_err(|_| bad("a field number passes u32".into()))?;
        let wire = (tag & 7) as u8;
        let mut value = 0;
        let len = match wire {
            0 => {
                value = varint(&mut at)?;
                0
            }
            1 => 8,
            5 => 4,
            2 => usize::try_from(varint(&mut at)?)
                .map_err(|_| bad("a length passes usize".into()))?,
            w => {
                return Err(bad(format!(
                    "field {number} has wire type {w}, which this reader does not decode"
                )));
            }
        };
        let bytes = buf
            .get(at..at + len)
            .ok_or_else(|| bad(format!("field {number} runs past the end")))?;
        at += len;
        out.push(Proto {
            number,
            wire,
            bytes,
            varint: value,
        });
    }
    Ok(out)
}

/// One piece of a SentencePiece model: its text, its score and its type (1 normal to 6 byte).
type SpmPiece = (String, f32, i64);

/// The pieces of a SentencePiece model (`tokenizer.model`), in id order — its text, score and type
/// (NORMAL 1, UNKNOWN 2, CONTROL 3, USER_DEFINED 4, UNUSED 5, BYTE 6) — and whether its normalizer
/// adds a dummy prefix to the text. The trainer's spec names no key.
///
/// # Errors
///
/// A model that is no protobuf message, a piece without text or not UTF-8, a piece's field this
/// reader does not read, and a type outside SentencePiece's six, each by name.
fn spm_model(model: &[u8]) -> Result<(Vec<SpmPiece>, bool), Error> {
    let bad = |what: String| Error::Vocab(format!("tokenizer.model: {what}"));
    let mut pieces: Vec<SpmPiece> = Vec::new();
    let mut prefix = None;
    for f in proto("tokenizer.model", model)? {
        match (f.number, f.wire) {
            (1, 2) => {
                let mut text = None;
                let mut score = 0.0f32;
                let mut ty = 1;
                for p in proto("a piece", f.bytes)? {
                    match (p.number, p.wire) {
                        (1, 2) => {
                            text = Some(
                                std::str::from_utf8(p.bytes)
                                    .map(str::to_string)
                                    .map_err(|_| bad("a piece is not UTF-8".into()))?,
                            );
                        }
                        (2, 5) => {
                            score = f32::from_le_bytes(p.bytes.try_into().expect("four bytes"))
                        }
                        (3, 0) => ty = p.varint as i64,
                        (n, w) => {
                            return Err(bad(format!(
                                "a piece's field {n} (wire type {w}) is not one this reader reads"
                            )));
                        }
                    }
                }
                pieces.push((
                    text.ok_or_else(|| bad("a piece has no text".into()))?,
                    score,
                    ty,
                ));
            }
            (3, 2) => {
                for p in proto("normalizer_spec", f.bytes)? {
                    if (p.number, p.wire) == (3, 0) {
                        prefix = Some(p.varint != 0);
                    }
                }
            }
            (2, 2) => {}
            (n, w) => {
                return Err(bad(format!(
                    "field {n} (wire type {w}) is not one this reader reads"
                )));
            }
        }
    }
    if let Some((text, _, ty)) = pieces.iter().find(|(_, _, ty)| !(1..=6).contains(ty)) {
        return Err(bad(format!(
            "piece {text:?} has type {ty}, not one of SentencePiece's six"
        )));
    }
    Ok((pieces, prefix.unwrap_or(true)))
}

/// SentencePiece's metaspace mark (U+2581): the piece spelling of a space.
const METASPACE: char = '\u{2581}';

/// The `tokenizer.*` keys of a SentencePiece folder, as llama.cpp's converter writes them
/// (`conversion/base.py`, `_set_vocab_sentencepiece` and its special vocabulary): `tokenizer.model`'s
/// pieces, scores and types are the `llama` vocabulary under the `default` pre-tokenizer, with no
/// merges (SentencePiece merges by score); a piece is typed UNKNOWN (2), CONTROL (3), UNUSED (5) or
/// BYTE (6) as the model types it and NORMAL (1) otherwise, its user-defined pieces included, as
/// the converter's SentencePiece session reports them. The space prefix is the normalizer's dummy
/// prefix. A special id is the piece `tokenizer_config.json` names as that token, else
/// `config.json`'s id; `add_bos_token` and `add_eos_token` are its flags and `clean_spaces` its
/// cleanup flag, each where it names one; the chat template is the folder's.
///
/// `tokenizer.json`, where the folder holds one, is held to the model: every piece is its
/// vocabulary's token of that id, and its special added tokens are exactly the control and unknown
/// pieces. HF also splits a text on its plain added tokens ([`Keys::plain_added`], a piece the model
/// types NORMAL), and the loader splits on the pieces typed CONTROL, UNKNOWN and USER_DEFINED alone,
/// so a plain added token is typed USER_DEFINED (4) here, which makes `<table>` or `<mask>` one id
/// as in HF, where the pieces would merge it into `<`, `table`, `>`. A whitespace-only plain added
/// token (a run of newlines, tabs or the metaspace mark, the vocabulary's own run pieces) stays
/// NORMAL: USER_DEFINED would cut every newline run out of a client's text and write a metaspace
/// run as marks, not as spaces. [`Keys::added`] is the ids the keys type CONTROL, UNKNOWN or
/// USER_DEFINED — the tokens serving splits a text on, with no marker key, which serving takes for a
/// byte-level BPE vocabulary — and [`Keys::stop`] the generation stop ids
/// (`generation_config.json`'s `eos_token_id`, else `config.json`'s, else the EOS token's), which
/// `tokenizer.ggml.eog_token_ids` carries so that serving ends generation at those and not also at
/// the pieces the reference names as an end.
///
/// # Errors
///
/// A folder with no `tokenizer.model`, every refusal of [`spm_model`], a piece count other than
/// `config.json`'s `vocab_size`, a `tokenizer.json` that disagrees with the model, a plain added
/// token that holds the metaspace mark beside other characters (typed USER_DEFINED it would be
/// written as marks, not spaces), a special token no piece spells, and a key or value the tables do
/// not name, each by name.
fn spm_keys(dir: &Path, spec: &VocabSpec) -> Result<Keys, Error> {
    let bad = |what: String| Error::Vocab(what);
    let read = |file: &str| crate::read_json(dir, file, Error::Io, Error::Json);
    let path = dir.join("tokenizer.model");
    let model = std::fs::read(&path).map_err(|e| Error::Io(path.display().to_string(), e))?;
    let (pieces, prefix) = spm_model(&model)?;
    if pieces.len() != spec.size as usize {
        return Err(bad(format!(
            "tokenizer.model holds {} pieces, where config.json's vocabulary has {}",
            pieces.len(),
            spec.size
        )));
    }
    let (tc, generation) = (
        read("tokenizer_config.json")?.unwrap_or_else(|| serde_json::json!({})),
        read("generation_config.json")?.unwrap_or_else(|| serde_json::json!({})),
    );
    for (value, path, tables) in [
        (
            &tc,
            "tokenizer_config.json",
            &[SPM_CONFIG, TOKENIZER_CONFIG][..],
        ),
        (&generation, "generation_config.json", &[GENERATION][..]),
    ] {
        schema::check(value, path, tables).map_err(bad)?;
    }
    let mut types: Vec<i32> = pieces
        .iter()
        .map(|&(_, _, ty)| match ty {
            2 | 3 | 5 | 6 => ty as i32,
            _ => 1,
        })
        .collect();
    let mut plain_added = Vec::new();
    if let Some(tok) = read("tokenizer.json")? {
        if let Some(vocab) = tok["model"]["vocab"].as_object() {
            for (id, (text, _, _)) in pieces.iter().enumerate() {
                if vocab.get(text).and_then(Json::as_u64) != Some(id as u64) {
                    return Err(bad(format!(
                        "tokenizer.json: model.vocab[{text:?}] is not id {id} of tokenizer.model"
                    )));
                }
            }
        }
        for a in tok["added_tokens"].as_array().into_iter().flatten() {
            let content = a["content"]
                .as_str()
                .ok_or_else(|| bad(format!("tokenizer.json: added token {a} has no content")))?;
            let id = a["id"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&id| id < pieces.len())
                .ok_or_else(|| {
                    bad(format!(
                        "tokenizer.json: added token {content:?} has id {}, outside tokenizer.model",
                        a["id"]
                    ))
                })?;
            if pieces[id].0 != content {
                return Err(bad(format!(
                    "tokenizer.json: added token {content:?} has id {id}, where tokenizer.model \
                     spells it {:?}",
                    pieces[id].0
                )));
            }
            let control = matches!(types[id], 2 | 3);
            if !control {
                plain_added.push(id as u32);
            }
            if control != (a["special"] == true) {
                return Err(bad(format!(
                    "tokenizer.json: added token {content:?} at {id} is {}, where tokenizer.model \
                     types it {}",
                    if a["special"] == true {
                        "special"
                    } else {
                        "not special"
                    },
                    types[id]
                )));
            }
        }
    }
    plain_added.sort_unstable();
    plain_added.dedup();
    for &id in &plain_added {
        let text = &pieces[id as usize].0;
        let marks = text.contains(METASPACE);
        let whitespace = text.chars().all(|c| c.is_whitespace() || c == METASPACE);
        if types[id as usize] != 1 || whitespace {
            continue;
        }
        if marks {
            return Err(bad(format!(
                "tokenizer.json: plain added token {text:?} at {id} holds the metaspace mark beside \
                 other characters: serving splits on it as a user-defined piece, which writes the \
                 mark as it is, where HF's decoder writes a space"
            )));
        }
        types[id as usize] = 4;
    }
    let added: Vec<u32> = types
        .iter()
        .enumerate()
        .filter(|(_, ty)| matches!(ty, 2..=4))
        .map(|(id, _)| id as u32)
        .collect();
    let mut keys = vec![
        (
            "tokenizer.ggml.model".to_string(),
            Value::String("llama".into()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            Value::String("default".into()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Value::Array(
                pieces
                    .iter()
                    .map(|(text, _, _)| Value::String(text.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores".to_string(),
            Value::Array(
                pieces
                    .iter()
                    .map(|&(_, score, _)| Value::F32(score))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            Value::Array(types.iter().map(|&ty| Value::I32(ty)).collect()),
        ),
    ];
    let id_of = |text: &str| pieces.iter().position(|(p, _, _)| p == text);
    let mut eos = None;
    for (i, (kind, key)) in SPECIAL.iter().enumerate() {
        let named = match tc.get(format!("{kind}_token")).filter(|v| !v.is_null()) {
            Some(Json::String(s)) => Some(s.as_str()),
            Some(o @ Json::Object(_)) => Some(o["content"].as_str().ok_or_else(|| {
                bad(format!(
                    "tokenizer_config.json: {kind}_token {o} names no content"
                ))
            })?),
            None => None,
            Some(v) => {
                return Err(bad(format!(
                    "tokenizer_config.json: {kind}_token {v} is neither a token's text nor an \
                     added token's object"
                )));
            }
        };
        let id = match named {
            Some(text) => Some(id_of(text).ok_or_else(|| {
                bad(format!(
                    "tokenizer_config.json: {kind}_token {text:?} is no piece of tokenizer.model"
                ))
            })? as u32),
            None => spec.ids[i].as_ref().and_then(|ids| ids.first().copied()),
        };
        if let Some(id) = id {
            keys.push((format!("tokenizer.ggml.{key}"), Value::U32(id)));
            if i == 1 {
                eos = Some(id);
            }
        }
    }
    for (path, name) in [
        ("add_bos_token", "tokenizer.ggml.add_bos_token"),
        ("add_eos_token", "tokenizer.ggml.add_eos_token"),
        (
            "clean_up_tokenization_spaces",
            "tokenizer.ggml.clean_spaces",
        ),
    ] {
        if let Some(v) = tc.get(path).filter(|v| !v.is_null()) {
            let flag = v
                .as_bool()
                .ok_or_else(|| bad(format!("tokenizer_config.json: {path} {v} is not a bool")))?;
            keys.push((name.to_string(), Value::Bool(flag)));
        }
    }
    keys.push((
        "tokenizer.ggml.add_space_prefix".to_string(),
        Value::Bool(prefix),
    ));
    if let Some(t) = chat_template(dir, &tc)? {
        keys.push(("tokenizer.chat_template".to_string(), Value::String(t)));
    }
    let mut stop = match generation.get("eos_token_id").filter(|v| !v.is_null()) {
        Some(v) => match v {
            Json::Array(ids) if !ids.is_empty() => ids
                .iter()
                .map(|v| spec.token_id("generation_config.json: eos_token_id", v))
                .collect::<Result<Vec<_>, _>>()?,
            Json::Array(_) => {
                return Err(bad(
                    "generation_config.json: eos_token_id is an empty list".into()
                ));
            }
            v => vec![spec.token_id("generation_config.json: eos_token_id", v)?],
        },
        None => spec.ids[1]
            .clone()
            .unwrap_or_else(|| eos.into_iter().collect()),
    };
    stop.sort_unstable();
    stop.dedup();
    // Serving's loader ends generation at the pieces the reference names as an end (`<end_of_turn>`,
    // `</s>`) beside the EOS, which the folder's own stop ids do not hold: the explicit array is
    // the folder's set, as the tiktoken reader writes it.
    keys.push((
        "tokenizer.ggml.eog_token_ids".to_string(),
        Value::Array(stop.iter().copied().map(Value::U32).collect()),
    ));
    Ok(Keys {
        keys,
        added,
        plain_added,
        stop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(dir: &Path) -> Result<Vec<(String, Value)>, Error> {
        let config =
            crate::read_json(dir, "config.json", Error::Io, Error::Json)?.unwrap_or(Json::Null);
        super::keys(dir, &Config::parse(&config)?).map(|k| k.keys)
    }

    /// A folder of `files` of its own: named by the process and the calling test, which runs on a
    /// thread of that name.
    fn repo(files: &[(&str, &str)]) -> std::path::PathBuf {
        let test = std::thread::current()
            .name()
            .unwrap_or("main")
            .replace("::", "-");
        let dir = std::env::temp_dir().join(format!("hf-vocab-{}-{test}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        dir
    }

    fn get<'a>(keys: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
        keys.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// A pad token the tokenizer names wins over a config's other pad id, as gguf-py's
    /// SpecialVocab takes it; a bos id that disagrees stays refused.
    #[test]
    fn a_named_pad_token_wins_over_a_config_s_pad_id() {
        let files = |tc: &'static str| {
            [
                (
                    "tokenizer.json",
                    r#"{"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
                "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},
                "added_tokens":[{"id":3,"content":"<|im_end|>","special":true}]}"#,
                ),
                ("tokenizer_config.json", tc),
                ("config.json", r#"{"text_config":{"vocab_size":4}}"#),
                (
                    "generation_config.json",
                    r#"{"bos_token_id":0,"pad_token_id":0}"#,
                ),
                ("chat_template.jinja", "{{ messages }}"),
            ]
        };
        let keys = self::keys(&repo(&files(
            r#"{"eos_token":"<|im_end|>","pad_token":"<|im_end|>","bos_token":null,"add_bos_token":false}"#,
        )))
        .unwrap();
        assert_eq!(
            get(&keys, "tokenizer.ggml.padding_token_id"),
            Some(&Value::U32(3))
        );
        let err = self::keys(&repo(&files(
            r#"{"eos_token":"<|im_end|>","bos_token":"<|im_end|>","add_bos_token":false}"#,
        )))
        .unwrap_err()
        .to_string();
        assert!(err.contains("bos_token_id 0 disagrees"), "{err}");
    }

    /// A Qwen3.5-shaped folder with no `generation_config.json`, whose `config.json` names the
    /// document end (`<|endoftext|>`, 3) and whose tokenizer names the turn end (`<|im_end|>`, 4)
    /// as its EOS: serving stops at both, or every answer ends with the turn end as text. A
    /// folder whose generation config or tokenizer says the same keeps its set, and with no EOS
    /// named the config's ids stand alone. Mutant: the named EOS left out of the stop set.
    #[test]
    fn the_tokenizer_s_eos_joins_the_config_s_stop_ids() {
        let tokenizer = r#"{"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
                "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},
                "added_tokens":[{"id":3,"content":"<|endoftext|>","special":true},
                {"id":4,"content":"<|im_end|>","special":true}]}"#;
        let stop = |config: &str, generation: Option<&str>, eos_token: &str| {
            let tc =
                format!(r#"{{"eos_token":{eos_token},"bos_token":null,"add_bos_token":false}}"#);
            let mut files = vec![
                ("tokenizer.json", tokenizer),
                ("tokenizer_config.json", tc.as_str()),
                ("config.json", config),
                ("chat_template.jinja", "{{ messages }}"),
            ];
            if let Some(generation) = generation {
                files.push(("generation_config.json", generation));
            }
            let dir = repo(&files);
            if generation.is_none() {
                // The folder is the test's own, and an earlier call left its file in it.
                let _ = std::fs::remove_file(dir.join("generation_config.json"));
            }
            let config = Config::parse(&serde_json::from_str(config).unwrap()).unwrap();
            let keys = super::keys(&dir, &config).unwrap();
            let written = match get(&keys.keys, "tokenizer.bloomery.eog_token_ids") {
                Some(Value::Array(ids)) => ids.clone(),
                other => panic!("{other:?}"),
            };
            assert_eq!(
                written,
                keys.stop
                    .iter()
                    .copied()
                    .map(Value::U32)
                    .collect::<Vec<_>>(),
                "the written key is the stop set"
            );
            keys.stop
        };
        let text = r#"{"text_config":{"vocab_size":5,"eos_token_id":3}}"#;
        let im_end = r#""<|im_end|>""#;
        // The folder that ends every answer with `<|im_end|>`: no generation config.
        assert_eq!(stop(text, None, im_end), [3, 4]);
        // A generation config that names both, one, or the document end alone.
        assert_eq!(
            stop(text, Some(r#"{"eos_token_id":[4,3]}"#), im_end),
            [3, 4]
        );
        assert_eq!(stop(text, Some(r#"{"eos_token_id":4}"#), im_end), [4]);
        assert_eq!(stop(text, Some(r#"{"eos_token_id":3}"#), im_end), [3, 4]);
        // A tokenizer that names no EOS leaves the config's ids as they were.
        assert_eq!(stop(text, None, "null"), [3]);
        assert_eq!(
            stop(text, Some(r#"{"eos_token_id":[4,3]}"#), "null"),
            [3, 4]
        );
        // A config that already names the tokenizer's EOS has nothing to add.
        let both = r#"{"text_config":{"vocab_size":5,"eos_token_id":[3,4]}}"#;
        assert_eq!(stop(both, None, im_end), [3, 4]);
        let turn = r#"{"text_config":{"vocab_size":5,"eos_token_id":4}}"#;
        assert_eq!(stop(turn, None, im_end), [4]);
    }

    /// A Qwen-shaped tokenizer: four tokens and three added ones (one special, one only looking
    /// special, one plain), a gap to the vocabulary size, a merge listed twice (HF ranks it at its
    /// last place), the special ids by name and by config.
    #[test]
    fn a_bpe_tokenizer_becomes_ggml_s_keys() {
        let dir = repo(&[
            (
                "tokenizer.json",
                r#"{"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
                "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"abb":6},"merges":["a b",["ab","b"],"a b"]},
                "added_tokens":[{"id":3,"content":"<|im_end|>","special":true},
                {"id":4,"content":"<|fim_pad|>","special":false,"normalized":false},
                {"id":5,"content":"<think>","special":false,"normalized":false}]}"#,
            ),
            (
                "tokenizer_config.json",
                r#"{"eos_token":"<|im_end|>","bos_token":null,"add_bos_token":false,"chat_template":"cfg"}"#,
            ),
            ("config.json", r#"{"text_config":{"vocab_size":8}}"#),
            (
                "generation_config.json",
                r#"{"bos_token_id":3,"pad_token_id":4}"#,
            ),
            ("chat_template.jinja", "{{ messages }}"),
        ]);
        let keys = self::keys(&dir).unwrap();
        let strings = |v: &Value| match v {
            Value::Array(a) => a
                .iter()
                .map(|x| match x {
                    Value::String(s) => s.clone(),
                    Value::I32(i) => i.to_string(),
                    _ => panic!("{x:?}"),
                })
                .collect::<Vec<_>>(),
            _ => panic!("{v:?}"),
        };
        let toks = strings(get(&keys, "tokenizer.ggml.tokens").unwrap());
        assert_eq!(
            toks,
            [
                "a",
                "b",
                "ab",
                "<|im_end|>",
                "<|fim_pad|>",
                "<think>",
                "abb",
                "[PAD7]"
            ]
        );
        let types = strings(get(&keys, "tokenizer.ggml.token_type").unwrap());
        assert_eq!(types, ["1", "1", "1", "3", "4", "4", "1", "5"]);
        assert_eq!(
            strings(get(&keys, "tokenizer.ggml.merges").unwrap()),
            ["ab b", "a b"]
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.eos_token_id"),
            Some(&Value::U32(3))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.bos_token_id"),
            Some(&Value::U32(3))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.padding_token_id"),
            Some(&Value::U32(4))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.add_bos_token"),
            Some(&Value::Bool(false))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.add_eos_token"),
            Some(&Value::Bool(false))
        );
        assert_eq!(
            get(&keys, "tokenizer.bloomery.eog_token_ids"),
            Some(&Value::Array(vec![Value::U32(3)]))
        );
        assert_eq!(
            get(&keys, "tokenizer.chat_template"),
            Some(&Value::String("{{ messages }}".into()))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.pre"),
            Some(&Value::String("qwen35".into()))
        );
        assert_eq!(
            get(&keys, "tokenizer.ggml.normalizer"),
            Some(&Value::String("NFC".into()))
        );
        let mut tokenizer: Json =
            serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap())
                .unwrap();
        for normalizer in [Some(Json::Null), None] {
            if let Some(value) = normalizer {
                tokenizer["normalizer"] = value;
            } else {
                tokenizer.as_object_mut().unwrap().remove("normalizer");
            }
            std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
            let keys = self::keys(&dir).unwrap();
            assert_eq!(get(&keys, "tokenizer.ggml.normalizer"), None);
        }
        std::fs::write(dir.join("generation_config.json"), "{}").unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"vocab_size":8,"eos_token_id":[3,4]}}"#,
        )
        .unwrap();
        let keys = self::keys(&dir).unwrap();
        assert_eq!(
            get(&keys, "tokenizer.ggml.eos_token_id"),
            Some(&Value::U32(3))
        );
        assert_eq!(
            get(&keys, "tokenizer.bloomery.eog_token_ids"),
            Some(&Value::Array(vec![Value::U32(3), Value::U32(4)]))
        );
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id":[4,3,4]}"#,
        )
        .unwrap();
        let keys = self::keys(&dir).unwrap();
        assert_eq!(
            get(&keys, "tokenizer.bloomery.eog_token_ids"),
            Some(&Value::Array(vec![Value::U32(3), Value::U32(4)]))
        );
        std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id":4}"#).unwrap();
        let keys = self::keys(&dir).unwrap();
        assert_eq!(
            get(&keys, "tokenizer.bloomery.eog_token_ids"),
            Some(&Value::Array(vec![Value::U32(4)]))
        );
        std::fs::write(dir.join("generation_config.json"), "{}").unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"vocab_size":8}}"#,
        )
        .unwrap();
        assert!(
            self::keys(&dir)
                .unwrap_err()
                .to_string()
                .contains("eos_token_id")
        );
        for f in [
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
        ] {
            std::fs::remove_file(dir.join(f)).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    /// The schema tables row by row: for every key of every table, one value accepted and one
    /// refused by the key's name, a key no table names refused in each object, and added tokens
    /// that overlap accepted.
    #[test]
    fn every_tokenizer_key_accepts_its_values_and_refuses_others() {
        use serde_json::json;
        let byte_level = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,
            "use_regex":false});
        let regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pre = json!({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":regex},
            "behavior":"Isolated","invert":false}, byte_level]});
        let end = json!({"id":3,"content":"<|im_end|>","special":true,"normalized":false,
            "single_word":false,"lstrip":false,"rstrip":false});
        let mut decoded = end.clone();
        decoded.as_object_mut().unwrap().remove("id");
        let base: std::collections::BTreeMap<&str, Json> = [
            (
                "tokenizer.json",
                json!({"version":"1.0","truncation":null,"padding":null,"normalizer":{"type":"NFC"},
                "pre_tokenizer":pre,"post_processor":byte_level,"decoder":byte_level,
                "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]},
                "added_tokens":[end, {"id":4,"content":"<think>","special":false,"normalized":false}]}),
            ),
            (
                "tokenizer_config.json",
                json!({"added_tokens_decoder":{"3":decoded},"pretokenize_regex":regex}),
            ),
            ("generation_config.json", json!({})),
            ("config.json", json!({"text_config":{"vocab_size":8,"eos_token_id":3}})),
        ]
        .into_iter()
        .collect();
        let dir = repo(&[]);
        let run = |files: &std::collections::BTreeMap<&str, Json>| {
            for (name, value) in files {
                std::fs::write(dir.join(name), value.to_string()).unwrap();
            }
            let config = Config::parse(&files["config.json"])?;
            super::keys(&dir, &config)
        };
        let all = |t: &Fields| t.iter().map(|&(k, _)| k).collect::<Vec<_>>();
        let objects: [(&str, &str, Vec<&str>); 6] = [
            ("tokenizer.json", "", all(TOKENIZER)),
            ("tokenizer.json", "/model", all(MODEL)),
            (
                "tokenizer.json",
                "/added_tokens/0",
                [all(ID), all(TOKEN)].concat(),
            ),
            (
                "tokenizer_config.json",
                "/added_tokens_decoder/3",
                all(TOKEN),
            ),
            ("tokenizer_config.json", "", all(TOKENIZER_CONFIG)),
            ("generation_config.json", "", all(GENERATION)),
        ];
        // PIN(2026-10-28): `model.ignore_merges` true, an `extra_special_tokens` array and a
        // ByteLevel post-processor (true, false, true) were refused; the `lfm2` row has the first,
        // LFM3's `tokenizer_config.json` the second, and its `tokenizer.json` the third (the
        // post-processor's `add_prefix_space` and `use_regex` act on no text).
        // file, object, key, a value accepted ("$" keeps the base's), a value refused.
        let rows: Vec<(&str, &str, &str, Json, Json)> = serde_json::from_str(r###"[
            ["tokenizer.json", "", "version", "1.0", "2.0"],
            ["tokenizer.json", "", "truncation", null, {"max_length":1}],
            ["tokenizer.json", "", "padding", null, {"length":8}],
            ["tokenizer.json", "", "added_tokens", "$", {"id":3}],
            ["tokenizer.json", "", "normalizer", null, {"type":"NFD"}],
            ["tokenizer.json", "", "normalizer", {"type":"Sequence","normalizers":[]}, {"type":"Sequence","normalizers":[{"type":"NFC"}]}],
            ["tokenizer.json", "", "pre_tokenizer", "$", {"type":"Whitespace"}],
            ["tokenizer.json", "", "post_processor", null, {"type":"TemplateProcessing"}],
            ["tokenizer.json", "", "decoder", "$", {"type":"WordPiece"}],
            ["tokenizer.json", "", "model", "$", {"type":"Unigram"}],
            ["tokenizer.json", "/model", "type", "BPE", "Unigram"],
            ["tokenizer.json", "/model", "vocab", {"a":0,"b":1,"ab":2,"c":5}, {"a":-1}],
            ["tokenizer.json", "/model", "merges", ["a b"], [["a","b","c"]]],
            ["tokenizer.json", "/model", "dropout", 0.0, 0.1],
            ["tokenizer.json", "/model", "unk_token", null, "a"],
            ["tokenizer.json", "/model", "continuing_subword_prefix", "", "##"],
            ["tokenizer.json", "/model", "end_of_word_suffix", "", "</w>"],
            ["tokenizer.json", "/model", "fuse_unk", false, true],
            ["tokenizer.json", "/model", "byte_fallback", false, true],
            ["tokenizer.json", "/model", "ignore_merges", false, "yes"],
            ["tokenizer.json", "/added_tokens/0", "id", 3, 8],
            ["tokenizer.json", "/added_tokens/0", "content", "$", ""],
            ["tokenizer.json", "/added_tokens/0", "special", true, "yes"],
            ["tokenizer.json", "/added_tokens/0", "normalized", false, true],
            ["tokenizer.json", "/added_tokens/0", "single_word", false, true],
            ["tokenizer.json", "/added_tokens/0", "lstrip", false, true],
            ["tokenizer.json", "/added_tokens/0", "rstrip", false, true],
            ["tokenizer.json", "/added_tokens/0", "__type", "AddedToken", "Token"],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "content", "$", "<think>"],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "special", true, false],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "normalized", false, true],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "single_word", false, true],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "lstrip", false, true],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "rstrip", false, true],
            ["tokenizer_config.json", "/added_tokens_decoder/3", "__type", "AddedToken", "Token"],
            ["tokenizer_config.json", "", "added_tokens_decoder", {}, []],
            ["tokenizer_config.json", "", "additional_special_tokens", ["<|im_end|>"], ["<think>"]],
            ["tokenizer_config.json", "", "extra_special_tokens", {"end":"<|im_end|>"}, "<|im_end|>"],
            ["tokenizer_config.json", "", "bos_token", "<|im_end|>", "missing"],
            ["tokenizer_config.json", "", "eos_token", {"content":"<|im_end|>","special":true}, 7],
            ["tokenizer_config.json", "", "pad_token", "<|im_end|>", {"content":"<|im_end|>","lstrip":true}],
            ["tokenizer_config.json", "", "sep_token", null, "missing"],
            ["tokenizer_config.json", "", "unk_token", "<|im_end|>", "missing"],
            ["tokenizer_config.json", "", "add_bos_token", false, "yes"],
            ["tokenizer_config.json", "", "add_eos_token", false, 1],
            ["tokenizer_config.json", "", "chat_template", "t", [{"template":"t"}]],
            ["tokenizer_config.json", "", "cls_token", "[CLS]", 1],
            ["tokenizer_config.json", "", "gmask_token", "[gMASK]", 1],
            ["tokenizer_config.json", "", "add_prefix_space", false, true],
            ["tokenizer_config.json", "", "legacy", true, "yes"],
            ["tokenizer_config.json", "", "sp_model_kwargs", {}, "none"],
            ["tokenizer_config.json", "", "do_lower_case", false, true],
            ["tokenizer_config.json", "", "remove_space", false, true],
            ["tokenizer_config.json", "", "split_special_tokens", false, true],
            ["tokenizer_config.json", "", "padding_side", "right", 1],
            ["tokenizer_config.json", "", "clean_up_tokenization_spaces", true, 1],
            ["tokenizer_config.json", "", "errors", "replace", "ignore"],
            ["tokenizer_config.json", "", "pretokenize_regex", "$", "different"],
            ["tokenizer_config.json", "", "tokenizer_class", "PreTrainedTokenizerFast", "LlamaTokenizer"],
            ["tokenizer_config.json", "", "model_max_length", 262144, "long"],
            ["tokenizer_config.json", "", "auto_map", {"AutoTokenizer":["a.B",null]}, "a.B"],
            ["tokenizer_config.json", "", "backend", "tokenizers", "sentencepiece"],
            ["tokenizer_config.json", "", "fast_tokenizer", true, false],
            ["tokenizer_config.json", "", "vocab_file", null, "vocab.json"],
            ["tokenizer_config.json", "", "merges_file", null, "merges.txt"],
            ["tokenizer_config.json", "", "trust_remote_code", true, "yes"],
            ["tokenizer_config.json", "", "model_input_names", ["input_ids", "attention_mask"], ["input_ids"]],
            ["tokenizer_config.json", "", "is_local", true, "yes"],
            ["tokenizer_config.json", "", "local_files_only", false, "yes"],
            ["tokenizer_config.json", "", "processor_class", "Qwen3VLProcessor", 1],
            ["tokenizer_config.json", "", "tool_parser_type", "qwen3_coder", 1],
            ["tokenizer_config.json", "", "chat_control_tokens", ["<|im_end|>"], "<|im_end|>"],
            ["tokenizer_config.json", "", "audio_bos_token", "<|audio_start|>", 1],
            ["tokenizer_config.json", "", "audio_eos_token", "<|audio_end|>", 1],
            ["tokenizer_config.json", "", "audio_token", "<|audio_pad|>", 1],
            ["tokenizer_config.json", "", "audio_out_token", "<|audio_out|>", 1],
            ["tokenizer_config.json", "", "image_token", "<|image_pad|>", 1],
            ["tokenizer_config.json", "", "video_token", "<|video_pad|>", 1],
            ["tokenizer_config.json", "", "image_start_token", "<|image_start|>", 1],
            ["tokenizer_config.json", "", "image_end_token", "<|image_end|>", 1],
            ["tokenizer_config.json", "", "image_newline_token", "<|image_newline|>", 1],
            ["tokenizer_config.json", "", "video_start_token", "<|video_start|>", 1],
            ["tokenizer_config.json", "", "video_end_token", "<|video_end|>", 1],
            ["tokenizer_config.json", "", "vision_bos_token", "<|vision_start|>", 1],
            ["tokenizer_config.json", "", "vision_eos_token", "<|vision_end|>", 1],
            ["tokenizer_config.json", "", "vision_start_token", "<|vision_start|>", 1],
            ["tokenizer_config.json", "", "vision_end_token", "<|vision_end|>", 1],
            ["tokenizer_config.json", "", "response_template", {"defaults":{"role":"assistant"}}, "x"],
            ["tokenizer_config.json", "", "model_specific_special_tokens", {"image_token":"<|image_pad|>"}, "x"],
            ["tokenizer_config.json", "", "begin_of_text", "<|begin_of_text|>", 1],
            ["tokenizer_config.json", "", "endoftext", "<|endoftext|>", 1],
            ["tokenizer_config.json", "", "end_message", "<|end_message|>", 1],
            ["tokenizer_config.json", "", "message_model", "<|message_model|>", 1],
            ["tokenizer_config.json", "", "message_system", "<|message_system|>", 1],
            ["tokenizer_config.json", "", "message_tool", "<|message_tool|>", 1],
            ["tokenizer_config.json", "", "message_user", "<|message_user|>", 1],
            ["tokenizer_config.json", "", "content_image", "<|content_image|>", 1],
            ["tokenizer_config.json", "", "content_invoke_tool_json", "<|content_invoke_tool_json|>", 1],
            ["tokenizer_config.json", "", "content_invoke_tool_text", "<|content_invoke_tool_text|>", 1],
            ["tokenizer_config.json", "", "content_model_end_sampling", "<|content_model_end_sampling|>", 1],
            ["tokenizer_config.json", "", "content_text", "<|content_text|>", 1],
            ["tokenizer_config.json", "", "content_thinking", "<|content_thinking|>", 1],
            ["tokenizer_config.json", "", "content_tool_error", "<|content_tool_error|>", 1],
            ["tokenizer_config.json", "", "content_xml", "<|content_xml|>", 1],
            ["tokenizer_config.json", "", "fix_mistral_regex", false, "no"],
            ["generation_config.json", "", "bos_token_id", 3, [3, 4]],
            ["generation_config.json", "", "eos_token_id", [3, 4], [3, "4"]],
            ["generation_config.json", "", "pad_token_id", 4, [4, 3]],
            ["generation_config.json", "", "max_length", 1048576, "long"],
            ["generation_config.json", "", "max_new_tokens", 131072, "long"],
            ["generation_config.json", "", "do_sample", true, "yes"],
            ["generation_config.json", "", "temperature", 1.0, "hot"],
            ["generation_config.json", "", "top_k", 20, "20"],
            ["generation_config.json", "", "top_p", 0.95, [0.95]],
            ["generation_config.json", "", "repetition_penalty", 1.05, "high"],
            ["generation_config.json", "", "transformers_version", "4.46.1", 4],
            ["generation_config.json", "", "_from_model_config", true, "yes"],
            ["generation_config.json", "", "output_attentions", false, "no"],
            ["generation_config.json", "", "output_hidden_states", false, "no"],
            ["generation_config.json", "", "use_cache", true, 1]
        ]"###)
        .unwrap();
        let mut missed = vec![];
        for (file, at, keys) in &objects {
            for key in keys {
                if !rows.iter().any(|r| (r.0, r.1, r.2) == (*file, *at, *key)) {
                    missed.push(format!("{file}{at} {key}: no row"));
                }
            }
        }
        let with = |file: &str, at: &str, key: &str, value: &Json| {
            let mut files = base.clone();
            let object = files.get_mut(file).unwrap().pointer_mut(at).unwrap();
            if value != "$" {
                object[key] = value.clone();
            }
            files
        };
        assert!(run(&base).is_ok(), "{:?}", run(&base));
        let unknown = objects
            .iter()
            .map(|(f, at, _)| (*f, *at, "zzz", json!("$"), json!(1)));
        for (file, at, key, allowed, refused) in rows.into_iter().chain(unknown) {
            if let Err(e) = run(&with(file, at, key, &allowed)) {
                missed.push(format!("{file}{at} {key}={allowed}: refused: {e}"));
            }
            match run(&with(file, at, key, &refused)) {
                Err(e) if e.to_string().contains(key) => {}
                other => missed.push(format!("{file}{at} {key}={refused}: {other:?}")),
            }
        }
        let mut stops = with("generation_config.json", "", "eos_token_id", &json!([4, 3]));
        stops.get_mut("tokenizer_config.json").unwrap()["eos_token"] = json!("<|im_end|>");
        let keys = run(&stops).unwrap();
        assert_eq!((keys.added, keys.stop), (vec![3, 4], vec![3, 4]));
        // A merge whose operand ("z") or joined token ("ba") is outside the vocabulary, which HF
        // refuses and serving would leave unmerged, or that is not two tokens without a space.
        for merge in [json!("a z"), json!("b a"), json!(["a b", "b"]), json!("ab")] {
            let mut files = base.clone();
            files.get_mut("tokenizer.json").unwrap()["model"]["merges"] = json!([merge]);
            match run(&files) {
                Err(e) if e.to_string().contains("model.merges") => {}
                other => missed.push(format!("merge {merge}: {other:?}")),
            }
        }
        // Added tokens may overlap: serving splits on them as HF does (crates/tokenizer).
        for texts in [
            ["xyz", "y"],
            ["xyx", "q"],
            ["xy", "yzw"],
            ["yzw", "xy"],
            ["xxy", "xyz"],
            ["xxxy", "xyz"],
        ] {
            let mut files = base.clone();
            let tokens = texts
                .iter()
                .zip(5..)
                .map(|(t, id)| json!({"id":id,"content":t,"special":false,"normalized":false}));
            files.get_mut("tokenizer.json").unwrap()["added_tokens"]
                .as_array_mut()
                .unwrap()
                .extend(tokens);
            if let Err(e) = run(&files) {
                missed.push(format!("added tokens {texts:?}: {e}"));
            }
        }
        for name in base.keys() {
            std::fs::remove_file(dir.join(name)).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
        assert!(missed.is_empty(), "{}", missed.join("\n"));
    }

    /// MiniMax's tokenizer files as shipped (its pre-tokenizer, decoder, `tokenizer_class`,
    /// `unk_token` and `transformers_version`) over a vocabulary cut to a few tokens, among them
    /// special tokens that overlap.
    fn minimax_files() -> Vec<(&'static str, String)> {
        use serde_json::json;
        let regex = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let token = |id: u32, content: &str, special: bool| {
            json!({"id":id,"content":content,"single_word":false,"lstrip":false,"rstrip":false,
                "normalized":false,"special":special})
        };
        let decoded = |content: &str, special: bool| {
            json!({"content":content,"lstrip":false,"normalized":false,"rstrip":false,
                "single_word":false,"special":special})
        };
        let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[token(5, "]!p~[", true), token(6, "]~b]", true), token(7, "[e~[", true),
                token(8, "<think>", false)],
            "normalizer":{"type":"NFC"},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":regex},"behavior":"Removed","invert":true},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
            "post_processor":null,
            "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"",
                "end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,
                "vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}});
        let config = json!({"add_prefix_space":false,
            "added_tokens_decoder":{"5":decoded("]!p~[", true),"6":decoded("]~b]", true),
                "7":decoded("[e~[", true),"8":decoded("<think>", false)},
            "bos_token":"]~b]","clean_up_tokenization_spaces":false,"eos_token":"[e~[",
            "pad_token":"]!p~[","model_max_length":40960000,"tokenizer_class":"PreTrainedTokenizerFast",
            "unk_token":"[e~["});
        let generation = json!({"bos_token_id":6,"do_sample":true,"eos_token_id":7,"temperature":1.0,
            "top_p":0.95,"transformers_version":"4.46.1"});
        vec![
            ("tokenizer.json", tokenizer.to_string()),
            ("tokenizer_config.json", config.to_string()),
            ("generation_config.json", generation.to_string()),
            (
                "config.json",
                json!({"model_type":"minimax_m3_vl","text_config":{"vocab_size":12}}).to_string(),
            ),
            ("chat_template.jinja", "{{ messages }}".to_string()),
        ]
    }

    fn minimax_repo(edit: impl FnOnce(&mut Json, &mut Json)) -> std::path::PathBuf {
        let mut files = minimax_files();
        let (mut tokenizer, mut config) = (
            serde_json::from_str(&files[0].1).unwrap(),
            serde_json::from_str(&files[1].1).unwrap(),
        );
        edit(&mut tokenizer, &mut config);
        files[0].1 = tokenizer.to_string();
        files[1].1 = config.to_string();
        repo(
            &files
                .iter()
                .map(|(n, t)| (*n, t.as_str()))
                .collect::<Vec<_>>(),
        )
    }

    fn spec_of(dir: &Path) -> VocabSpec {
        let config = crate::read_json(dir, "config.json", Error::Io, Error::Json).unwrap();
        VocabSpec::parse(&config.unwrap()).unwrap()
    }

    fn remove(dir: &Path) {
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A tokenizer whose pre-tokenizer is MiniMax's is written as the `minimax-m2` row, with the
    /// special ids by name (its `unk_token` is its eos), the stop id from `generation_config.json`
    /// and the chat template as the file has it. The row is the pre-tokenizer's, not a constant:
    /// the same files with Qwen's pre-tokenizer are `qwen35`.
    #[test]
    fn a_minimax_tokenizer_is_the_minimax_m2_row() {
        let dir = minimax_repo(|_, _| {});
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        let value = |key: &str| get(&keys.keys, key).cloned();
        assert_eq!(
            value("tokenizer.ggml.pre"),
            Some(Value::String("minimax-m2".into()))
        );
        for (key, id) in [
            ("bos_token_id", 6),
            ("eos_token_id", 7),
            ("unknown_token_id", 7),
        ] {
            assert_eq!(
                value(&format!("tokenizer.ggml.{key}")),
                Some(Value::U32(id)),
                "{key}"
            );
        }
        assert_eq!(
            value("tokenizer.ggml.padding_token_id"),
            Some(Value::U32(5))
        );
        assert_eq!(keys.stop, [7]);
        assert_eq!(keys.added, [5, 6, 7, 8]);
        assert_eq!(
            value("tokenizer.ggml.normalizer"),
            Some(Value::String("NFC".into()))
        );
        assert_eq!(
            value("tokenizer.chat_template"),
            Some(Value::String("{{ messages }}".into()))
        );
        let types = [1, 1, 1, 5, 5, 3, 3, 3, 4, 5, 5, 5].map(Value::I32);
        assert_eq!(
            value("tokenizer.ggml.token_type"),
            Some(Value::Array(types.to_vec()))
        );
        remove(&dir);

        let qwen = PRE[0].1;
        let dir = minimax_repo(|tokenizer, config| {
            tokenizer["pre_tokenizer"] = serde_json::from_str(qwen).unwrap();
            config.as_object_mut().unwrap().remove("unk_token");
        });
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("qwen35".into()))
        );
        remove(&dir);
    }

    /// A tokenizer whose pre-tokenizer is Qwen2's, which Qwen3-MoE keeps (a word takes letters
    /// alone, no mark), is the `qwen2` row; a spec that names the `qwen35` row refuses it by both
    /// names.
    #[test]
    fn a_qwen2_tokenizer_is_the_qwen2_row() {
        let qwen2 = PRE.iter().find(|r| r.0 == "qwen2").unwrap().1;
        let dir = minimax_repo(|tokenizer, config| {
            tokenizer["pre_tokenizer"] = serde_json::from_str(qwen2).unwrap();
            config.as_object_mut().unwrap().remove("unk_token");
        });
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("qwen2".into()))
        );
        super::keys(&dir, &spec_of(&dir).with_pre("qwen2").unwrap()).unwrap();
        let e = super::keys(&dir, &spec_of(&dir).with_pre("qwen35").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("qwen2") && e.contains("qwen35") && e.contains("pre_tokenizer"),
            "{e}"
        );
        remove(&dir);
    }

    /// A tokenizer whose pre-tokenizer is Nemotron-3.5's (a `Split` on the Tekken regex, `Isolated`,
    /// then `ByteLevel` with `trim_offsets`) and whose `model.ignore_merges` is true is the
    /// `pixtral` row, the name llama.cpp gives that vocabulary; a spec that names another row
    /// refuses it by both names, and the row holds `ignore_merges` to true.
    ///
    /// FAIL-first: the row out of [`PRE`] (`tokenizer.json.pre_tokenizer ... is unsupported`), its
    /// flag false (`ignore_merges is true, where the "pixtral" row's is false`) or one character of
    /// its regex changed fails it.
    #[test]
    fn a_tekken_pipeline_is_the_pixtral_row() {
        let tekken = PRE.iter().find(|r| r.0 == "pixtral").unwrap().1;
        let edit = |tokenizer: &mut Json, config: &mut Json| {
            tokenizer["pre_tokenizer"] = serde_json::from_str(tekken).unwrap();
            tokenizer["model"]["ignore_merges"] = true.into();
            config.as_object_mut().unwrap().remove("unk_token");
        };
        let dir = minimax_repo(edit);
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("pixtral".into()))
        );
        super::keys(&dir, &spec_of(&dir).with_pre("pixtral").unwrap()).unwrap();
        let e = super::keys(&dir, &spec_of(&dir).with_pre("qwen35").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("pixtral") && e.contains("qwen35") && e.contains("pre_tokenizer"),
            "{e}"
        );
        remove(&dir);

        let dir = minimax_repo(|tokenizer, config| {
            edit(tokenizer, config);
            tokenizer["model"]["ignore_merges"] = false.into();
        });
        let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
        assert!(
            e.contains("ignore_merges is false") && e.contains("\"pixtral\"") && e.contains("true"),
            "{e}"
        );
        remove(&dir);
    }

    /// The pre-tokenizer of mlx-community's Qwen3-30B-A3B-Instruct-2507-4bit at revision
    /// `e9675aa3ca5f900ccef55267914466d55ab325fa` (its `tokenizer.json`'s normalizer and pipeline,
    /// committed alone) is the `qwen2` row as the file spells it.
    #[test]
    fn the_real_qwen3_30b_pre_tokenizer_is_the_qwen2_row() {
        let path = format!(
            "{}/tests/fixtures/qwen3-30b-a3b-tokenizer-pipeline.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let pipeline: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(pipeline["normalizer"]["type"], "NFC");
        assert_eq!(
            pre_row(Some(&pipeline["pre_tokenizer"]), None).unwrap().0,
            "qwen2"
        );
    }

    /// A pre-tokenizer no row spells is refused by name, one character of the regex off, a
    /// `Split` that keeps the gaps beside MiniMax's regex, and a lone `ByteLevel`; so is a
    /// `pretokenize_regex` no row splits by.
    #[test]
    fn a_pre_tokenizer_no_row_spells_is_refused() {
        let regex = |tokenizer: &mut Json| {
            tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].take()
        };
        for (what, edit) in [
            (
                "one regex character",
                Box::new(|t: &mut Json, _: &mut Json| {
                    let r = regex(t).as_str().unwrap().replace("{1,3}", "{1,4}");
                    t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r.into();
                }) as Box<dyn Fn(&mut Json, &mut Json)>,
            ),
            (
                "the gaps kept",
                // A regex no row spells (the GPT-4o row spells this pipeline's regex `Isolated`,
                // so the edit moves off the regex itself).
                Box::new(|t: &mut Json, _: &mut Json| {
                    let re = t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
                        .as_str()
                        .unwrap()
                        .replace("\\p{N}{1,3}", "\\p{N}{1,4}");
                    t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = re.into();
                }),
            ),
            (
                "a lone ByteLevel",
                Box::new(|t: &mut Json, _: &mut Json| {
                    t["pre_tokenizer"] = t["pre_tokenizer"]["pretokenizers"][1].clone();
                }),
            ),
            (
                "a pretokenize_regex no row spells",
                Box::new(|_: &mut Json, c: &mut Json| {
                    let qwen: Json = serde_json::from_str(PRE[0].1).unwrap();
                    let r = qwen["pretokenizers"][0]["pattern"]["Regex"]
                        .as_str()
                        .unwrap();
                    c["pretokenize_regex"] = r.replace("\\p{N}|", "\\p{N}+|").into();
                }),
            ),
        ] {
            let dir = minimax_repo(|t, c| edit(t, c));
            let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
            assert!(
                e.contains("pre_tokenizer") || e.contains("pretokenize_regex"),
                "{what}: {e}"
            );
            assert!(e.contains("unsupported"), "{what}: {e}");
            remove(&dir);
        }
        let dir = minimax_repo(|t, c| {
            let own = t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].clone();
            c["pretokenize_regex"] = own;
        });
        super::keys(&dir, &spec_of(&dir)).unwrap();
        remove(&dir);
    }

    /// A `pretokenize_regex` of another row leaves the row `tokenizer.json` spells: the pipeline a
    /// loaded folder runs is the file's, and transformers' loader and mlx-lm tokenize
    /// mlx-community's Qwen3.8-27B-4bit with the file's pipeline beside a `pretokenize_regex` of
    /// another row.
    #[test]
    fn a_pretokenize_regex_of_another_row_leaves_the_files_row() {
        // PIN(2026-10-28): was refused; the loaders' pipeline is `tokenizer.json`'s, not this key's.
        let qwen: Json = serde_json::from_str(PRE[0].1).unwrap();
        let dir = minimax_repo(|_, c| {
            c["pretokenize_regex"] = qwen["pretokenizers"][0]["pattern"]["Regex"].clone();
        });
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("minimax-m2".into()))
        );
        remove(&dir);
    }

    /// `ByteLevel`'s `trim_offsets` moves no id, so a pipeline that differs from a row by it is
    /// that row; its other options do move ids, and a pipeline that differs by one is refused.
    #[test]
    fn trim_offsets_moves_no_row_and_the_other_byte_level_options_do() {
        for (name, spelled, _) in PRE {
            let mut row: Json = serde_json::from_str(spelled).unwrap();
            // The ByteLevel part is the last of the pipeline.
            let last = row["pretokenizers"].as_array().unwrap().len() - 1;
            let trim = row["pretokenizers"][last]["trim_offsets"]
                .as_bool()
                .unwrap();
            row["pretokenizers"][last]["trim_offsets"] = (!trim).into();
            // A row that differs only by `trim_offsets` is its row — the one a folder without a
            // `model_type` naming it reads, and for `llama-bpe` the one `llama` names.
            let found = pre_row(Some(&row), None).unwrap().0;
            let spelled = PRE.iter().find(|r| r.0 == found).unwrap().1;
            assert_eq!(
                ids_only(&serde_json::from_str::<Json>(spelled).unwrap()),
                ids_only(&row),
                "{name}"
            );
            if name == "llama-bpe" {
                assert_eq!(pre_row(Some(&row), Some("llama")).unwrap().0, name);
            }
            for option in ["add_prefix_space", "use_regex"] {
                let mut moved: Json = serde_json::from_str(spelled).unwrap();
                moved["pretokenizers"][last][option] = true.into();
                assert!(pre_row(Some(&moved), None).is_err(), "{name} {option}");
            }
        }
    }

    /// The pipelines of Qwen3.8-27B's `tokenizer.json` as two repos ship it, each with the
    /// `pretokenize_regex` of its `tokenizer_config.json` (the files' normalizer, pre-tokenizer,
    /// post-processor and decoder, committed alone), open as the row each file spells: mlx-community's
    /// re-save at `10c35caafbb80f7dc6a7a432cdd11af10a6d4818` is the `qwen2` row (letters alone,
    /// no mark; `trim_offsets` set) beside the `qwen35` regex, the official repo's at
    /// `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` the `qwen35` row.
    #[test]
    fn the_real_qwen3_8_27b_folders_open_as_the_row_their_tokenizer_json_spells() {
        let path = format!(
            "{}/tests/fixtures/qwen3.8-27b-tokenizer-pipelines.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let pipelines: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for (folder, row) in [
            (
                "mlx-community/Qwen3.8-27B-4bit@10c35caafbb80f7dc6a7a432cdd11af10a6d4818",
                "qwen2",
            ),
            (
                "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                "qwen35",
            ),
        ] {
            let p = &pipelines[folder];
            let dir = minimax_repo(|t, c| {
                for part in ["normalizer", "pre_tokenizer", "post_processor", "decoder"] {
                    t[part] = p[part].clone();
                }
                c["pretokenize_regex"] = p["pretokenize_regex"].clone();
            });
            let keys =
                super::keys(&dir, &spec_of(&dir)).unwrap_or_else(|e| panic!("{folder}: {e}"));
            assert_eq!(
                get(&keys.keys, "tokenizer.ggml.pre"),
                Some(&Value::String(row.into())),
                "{folder}"
            );
            remove(&dir);
        }
    }

    /// A spec that names a row accepts that row and refuses another by both names; a name no row
    /// has is refused when the spec is made.
    #[test]
    fn a_spec_names_its_pre_row() {
        let dir = minimax_repo(|_, _| {});
        super::keys(&dir, &spec_of(&dir).with_pre("minimax-m2").unwrap()).unwrap();
        let e = super::keys(&dir, &spec_of(&dir).with_pre("qwen35").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("minimax-m2") && e.contains("qwen35") && e.contains("pre_tokenizer"),
            "{e}"
        );
        let e = spec_of(&dir).with_pre("qwen36").unwrap_err().to_string();
        assert!(
            e.contains("qwen36") && e.contains("minimax-m2") && e.contains("qwen35"),
            "{e}"
        );
        remove(&dir);
    }

    /// The rows are distinct names, each one a `tokenizer.json`'s `pre_tokenizer` accepts.
    /// Where rows spell one pipeline (`lfm2`/`llama-bpe`/`glm4`, `qwen35`/`qwen4`), the first is
    /// what an unnamed folder reads and `MODEL_TYPE_PRE` names each other (never the first), so
    /// each `model_type` selects its row and its own `ignore_merges`.
    #[test]
    fn the_pre_rows_are_distinct_and_accepted() {
        let names: std::collections::BTreeSet<_> = PRE.iter().map(|r| r.0).collect();
        let rows: Vec<Json> = PRE
            .iter()
            .map(|r| serde_json::from_str(r.1).unwrap())
            .collect();
        assert_eq!(names.len(), PRE.len());
        for (i, a) in rows.iter().enumerate() {
            let named_models: Vec<&str> = MODEL_TYPE_PRE
                .iter()
                .filter(|&&(_, row)| row == PRE[i].0)
                .map(|&(models, _)| models)
                .collect();
            if named_models.is_empty() {
                assert_eq!(pre_row(Some(a), None).unwrap().0, PRE[i].0);
            } else {
                for m in &named_models {
                    assert_eq!(pre_row(Some(a), Some(m)).unwrap().0, PRE[i].0);
                }
            }
            // The first row of a pipeline is the default every later one is told apart from.
            if let Some(j) = rows[..i].iter().position(|b| ids_only(a) == ids_only(b)) {
                assert_eq!(pre_row(Some(a), None).unwrap().0, PRE[j].0);
                assert!(
                    !MODEL_TYPE_PRE.iter().any(|&(_, row)| row == PRE[j].0),
                    "default row {} should not be in MODEL_TYPE_PRE",
                    PRE[j].0
                );
                assert!(
                    !named_models.is_empty(),
                    "shared pipeline {} needs a MODEL_TYPE_PRE entry",
                    PRE[i].0
                );
            }
        }
        for &(models, row) in &MODEL_TYPE_PRE {
            assert!(PRE.iter().any(|r| r.0 == row), "{models} {row}");
        }
        // One pipeline, a row for each `model_type` that carries it.
        let llama3 = PRE.iter().position(|r| r.0 == "llama-bpe").unwrap();
        for (model_type, row) in [
            (None, "lfm2"),
            (Some("llama"), "llama-bpe"),
            (Some("glm_loop"), "glm4"),
        ] {
            assert_eq!(pre_row(Some(&rows[llama3]), model_type).unwrap().0, row);
        }
    }

    /// LFM3-1.7B-MLX-4bit's tokenizer files as the folder ships them
    /// (`lfm3-1.7b-tokenizer-files.json`: `tokenizer.json` but for the vocabulary and merges,
    /// which are cut to three tokens, then `tokenizer_config.json`, `generation_config.json` and
    /// `config.json` whole), after `edit`.
    fn lfm3_repo(edit: impl FnOnce(&mut Json)) -> std::path::PathBuf {
        let path = format!(
            "{}/tests/fixtures/lfm3-1.7b-tokenizer-files.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut files: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        files["tokenizer.json"]["model"]["vocab"] = serde_json::json!({"a":0,"b":1,"ab":2});
        files["tokenizer.json"]["model"]["merges"] = serde_json::json!([["a", "b"]]);
        edit(&mut files);
        let texts: Vec<(&str, String)> = [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "config.json",
        ]
        .into_iter()
        .map(|name| (name, files[name].to_string()))
        .collect();
        repo(
            &texts
                .iter()
                .map(|(n, t)| (*n, t.as_str()))
                .collect::<Vec<_>>(),
        )
    }

    /// LFM3's real files are the `lfm2` row, a llama3 split with `ignore_merges` on: the special
    /// ids by name (`<|startoftext|>`, `<|im_end|>`, `<|pad|>`), the stop id from the config's
    /// list, 140 added tokens of which the 16 spelled not special (`<think>`, the tool-call
    /// markers) are user-defined, and the ids past the added tokens unused. Mutants (each red
    /// at this line): the `lfm2` row out of [`PRE`] (`tokenizer.json.pre_tokenizer ... is
    /// unsupported`), `ignore_merges` back to `Only("[false]")`
    /// (`tokenizer.json.model.ignore_merges true is unsupported`), the post-processor list
    /// without `byte_level!(true, false, true)` (`tokenizer.json.post_processor ... is
    /// unsupported`), `extra_special_tokens` read as an object alone (`extra_special_tokens is
    /// not an object`), any of the six new keys' rows out of its table (`<file>.<key> is not a
    /// key this converter reads`).
    #[test]
    fn the_real_lfm3_tokenizer_files_open_as_the_lfm2_row() {
        let dir = lfm3_repo(|_| {});
        let keys = super::keys(&dir, &spec_of(&dir).with_pre("lfm2").unwrap()).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("lfm2".into())));
        for (key, id) in [
            ("bos_token_id", 124_894),
            ("eos_token_id", 124_900),
            ("padding_token_id", 124_893),
        ] {
            assert_eq!(value(key), Some(Value::U32(id)), "{key}");
        }
        for key in ["unknown_token_id", "seperator_token_id", "normalizer"] {
            assert_eq!(value(key), None, "{key}");
        }
        assert_eq!(value("add_bos_token"), Some(Value::Bool(false)));
        assert_eq!(value("add_eos_token"), Some(Value::Bool(false)));
        assert_eq!(keys.stop, [124_900]);
        assert_eq!(keys.added, (124_893..=125_032).collect::<Vec<u32>>());
        let Some(Value::Array(types)) = value("token_type") else {
            panic!("no token_type");
        };
        assert_eq!(types.len(), 128_000);
        for (id, ty) in [
            (0, 1),
            (124_893, 3),
            (124_894, 3),
            (124_900, 3),
            (124_901, 4),
            (124_905, 4),
            (125_032, 3),
            (125_033, 5),
            (127_999, 5),
        ] {
            assert_eq!(types[id], Value::I32(ty), "id {id}");
        }
        let user_defined = types.iter().filter(|t| **t == Value::I32(4)).count();
        assert_eq!(user_defined, 16);
        remove(&dir);
    }

    /// DeepSeek-V4.1-Flash-1017's tokenizer files (`deepseek-v4.1-flash-1017-tokenizer-files.json.gz`:
    /// the folder's `tokenizer.json` with the vocabulary cut to ids 0 to 2 and `a`, `b`, `ab`
    /// and the merges to theirs, then its `tokenizer_config.json` and `config.json` whole) are
    /// the `deepseek-v3` row. Their normalizer is an empty Sequence, so the 47 added tokens
    /// marked normalized match as written, as do the tokenizer config's serialized
    /// `AddedToken`s; the BOS is 0 and the one stop id the config's EOS 1. Under NFC a
    /// normalized added token is refused by name, and so is a normalized one that an
    /// unnormalized one can overlap. Mutant (red at the overlap assertion): `overlap` dropped.
    #[test]
    fn the_deepseek_v41_tokenizer_files_open_as_the_deepseek_v3_row() {
        let path = format!(
            "{}/tests/fixtures/deepseek-v4.1-flash-1017-tokenizer-files.json.gz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut raw = Vec::new();
        std::io::Read::read_to_end(
            &mut flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()),
            &mut raw,
        )
        .unwrap();
        let mut files: Json = serde_json::from_slice(&raw).unwrap();
        let open = |files: &Json| {
            let texts: Vec<(&str, String)> =
                ["tokenizer.json", "tokenizer_config.json", "config.json"]
                    .into_iter()
                    .map(|name| (name, files[name].to_string()))
                    .collect();
            let dir = repo(
                &texts
                    .iter()
                    .map(|(n, t)| (*n, t.as_str()))
                    .collect::<Vec<_>>(),
            );
            let keys = super::keys(&dir, &spec_of(&dir).with_pre("deepseek-v3").unwrap());
            remove(&dir);
            keys
        };
        let keys = open(&files).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("deepseek-v3".into())));
        assert_eq!(value("bos_token_id"), Some(Value::U32(0)));
        assert_eq!(value("normalizer"), None);
        assert_eq!((keys.stop.as_slice(), keys.added.len()), (&[1][..], 1283));
        let plain = files["tokenizer.json"]["normalizer"].clone();
        files["tokenizer.json"]["normalizer"] = serde_json::json!({"type": "NFC"});
        let e = open(&files).unwrap_err().to_string();
        assert!(e.contains("normalized must be false"), "{e}");
        // A normalized `cde` beside an unnormalized `cd`: HF reads `cde` as `cd`, `e`, the one
        // pass `cde`, so the pair is refused by name, as is an unnormalized `ef` that `cde`'s
        // end begins.
        files["tokenizer.json"]["normalizer"] = plain;
        let added = |id: u32, content: &str, normalized: bool| {
            serde_json::json!({"id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": normalized, "special": false})
        };
        let tokens = files["tokenizer.json"]["added_tokens"]
            .as_array_mut()
            .unwrap();
        tokens.push(added(3, "cde", true));
        tokens.push(added(4, "cd", false));
        let e = open(&files).unwrap_err().to_string();
        assert!(
            e.contains(r#""cde" (normalized) and "cd" (unnormalized)"#),
            "{e}"
        );
        files["tokenizer.json"]["added_tokens"][1284]["content"] = "ef".into();
        let e = open(&files).unwrap_err().to_string();
        assert!(
            e.contains(r#""cde" (normalized) and "ef" (unnormalized)"#),
            "{e}"
        );
    }

    /// K-EXAONE-2.0's tokenizer files (`exaone-2.0-tokenizer-files.json`: the folder's
    /// `tokenizer.json` with the vocabulary cut to the added tokens' ids and three merge tokens,
    /// the merges to their one merge and the added tokens to the ids below, then its
    /// `tokenizer_config.json`, `generation_config.json`, `config.json` and `chat_template.jinja`
    /// whole) are the `exaone-moe` row: the letter word a single space joins, BOS 1 (`[BOS]`),
    /// EOS 53 (`<|endofturn|>`), PAD 0 by name, the generation stops `[2, 53]`, the NFC
    /// normalizer written as a key, and the chat template the folder's jinja file spells. Mutants
    /// (each red at the row's assertion): the row out of [`PRE`] (`pre-tokenizer row "exaone-moe"
    /// is not one of …`), one character of its regex changed
    /// (`tokenizer.json.pre_tokenizer … is unsupported`).
    #[test]
    fn the_real_exaone_tokenizer_files_open_as_the_exaone_moe_row() {
        let path = format!(
            "{}/tests/fixtures/exaone-2.0-tokenizer-files.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let files: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let texts: Vec<(&str, String)> = [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "config.json",
            "chat_template.jinja",
        ]
        .into_iter()
        .map(|name| {
            // The jinja file is text, the others JSON as they ship.
            let text = match &files[name] {
                Json::String(s) => s.clone(),
                v => v.to_string(),
            };
            (name, text)
        })
        .collect();
        let dir = repo(
            &texts
                .iter()
                .map(|(n, t)| (*n, t.as_str()))
                .collect::<Vec<_>>(),
        );
        let keys = super::keys(&dir, &spec_of(&dir).with_pre("exaone-moe").unwrap()).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("exaone-moe".into())));
        assert_eq!(value("model"), Some(Value::String("gpt2".into())));
        for (key, id) in [
            ("bos_token_id", 1),
            ("eos_token_id", 53),
            ("padding_token_id", 0),
            ("unknown_token_id", 3),
        ] {
            assert_eq!(value(key), Some(Value::U32(id)), "{key}");
        }
        assert_eq!(value("normalizer"), Some(Value::String("NFC".into())));
        assert_eq!(value("add_bos_token"), Some(Value::Bool(false)));
        assert_eq!(value("add_eos_token"), Some(Value::Bool(false)));
        assert_eq!(keys.stop, [2, 53]);
        assert_eq!(keys.added, [0, 1, 2, 3, 4, 53]);
        let Some(Value::Array(types)) = value("token_type") else {
            panic!("no token_type");
        };
        assert_eq!(types.len(), 153_600);
        for (id, ty) in [
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 4),
            (53, 3),
            (60, 1),
            (62, 1),
            (63, 5),
        ] {
            assert_eq!(types[id], Value::I32(ty), "id {id}");
        }
        let Some(Value::Array(tokens)) = value("tokens") else {
            panic!("no tokens");
        };
        assert_eq!(tokens[53], Value::String("<|endofturn|>".into()));
        assert_eq!(
            get(&keys.keys, "tokenizer.chat_template"),
            Some(&Value::String(
                files["chat_template.jinja"].as_str().unwrap().into()
            ))
        );
        // A pipeline of another row is refused naming both rows.
        let e = super::keys(&dir, &spec_of(&dir).with_pre("qwen35").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("exaone-moe") && e.contains("qwen35") && e.contains("pre_tokenizer"),
            "{e}"
        );
        remove(&dir);
    }

    /// The `lfm2` row holds `ignore_merges` to its own value, both ways: LFM3's pipeline with the
    /// flag off, a Qwen pipeline with it on, and a flag that is no boolean are each refused by
    /// the key's name. Mutant (red at the first line): the check dropped, so a pipeline whose
    /// merges serving would not skip (or would skip) reads as the row.
    #[test]
    fn ignore_merges_is_held_to_the_pre_tokenizer_row() {
        let off = lfm3_repo(|f| f["tokenizer.json"]["model"]["ignore_merges"] = false.into());
        let e = super::keys(&off, &spec_of(&off)).unwrap_err().to_string();
        assert!(
            e.contains("ignore_merges is false") && e.contains("\"lfm2\"") && e.contains("true"),
            "{e}"
        );
        remove(&off);
        let absent = lfm3_repo(|f| {
            f["tokenizer.json"]["model"]
                .as_object_mut()
                .unwrap()
                .remove("ignore_merges");
        });
        let e = super::keys(&absent, &spec_of(&absent))
            .unwrap_err()
            .to_string();
        assert!(e.contains("ignore_merges is false"), "{e}");
        remove(&absent);
        let qwen = PRE[0].1;
        let on = minimax_repo(|tokenizer, config| {
            tokenizer["pre_tokenizer"] = serde_json::from_str(qwen).unwrap();
            tokenizer["model"]["ignore_merges"] = true.into();
            config.as_object_mut().unwrap().remove("unk_token");
        });
        let e = super::keys(&on, &spec_of(&on)).unwrap_err().to_string();
        assert!(
            e.contains("ignore_merges is true") && e.contains("\"qwen35\"") && e.contains("false"),
            "{e}"
        );
        remove(&on);
        let word = lfm3_repo(|f| f["tokenizer.json"]["model"]["ignore_merges"] = "yes".into());
        let e = super::keys(&word, &spec_of(&word)).unwrap_err().to_string();
        assert!(e.contains("ignore_merges"), "{e}");
        remove(&word);
        for (name, _, ignore) in PRE {
            assert_eq!(ignores_merges(name), ignore, "{name}");
        }
        assert!(!ignores_merges("no such row"));
    }

    /// A `ByteLevel` post-processor that moves no id is read: absent, `false false false`, and
    /// LFM3's `true false true`; one with `trim_offsets` set, or another processor, is refused by
    /// the key's name. Mutant (red at the first line): the list without the third spelling.
    #[test]
    fn the_byte_level_post_processors_that_move_no_id_are_read() {
        let post = |add: bool, trim: bool, regex: bool| {
            serde_json::json!({"type":"ByteLevel","add_prefix_space":add,
                "trim_offsets":trim,"use_regex":regex})
        };
        for (what, value) in [
            ("true false true", post(true, false, true)),
            ("false false false", post(false, false, false)),
            ("absent", Json::Null),
        ] {
            let dir = lfm3_repo(|f| f["tokenizer.json"]["post_processor"] = value);
            super::keys(&dir, &spec_of(&dir)).unwrap_or_else(|e| panic!("{what}: {e}"));
            remove(&dir);
        }
        for (what, value) in [
            ("true true true", post(true, true, true)),
            ("false false true", post(false, false, true)),
            (
                "a template",
                serde_json::json!({"type":"TemplateProcessing"}),
            ),
        ] {
            let dir = lfm3_repo(|f| f["tokenizer.json"]["post_processor"] = value);
            let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
            assert!(
                e.contains("post_processor") && e.contains("unsupported"),
                "{what}: {e}"
            );
            remove(&dir);
        }
    }

    /// `extra_special_tokens` as a list reads like `additional_special_tokens`: each token must be
    /// a special added token, so a list of one that is not (`<think>`, added but not special) or
    /// that no added token spells is refused by name, and the empty list LFM3 ships is read.
    /// Mutant (red at the first line): the key read as an object alone.
    #[test]
    fn extra_special_tokens_may_be_a_list() {
        let set =
            |list: Json| lfm3_repo(|f| f["tokenizer_config.json"]["extra_special_tokens"] = list);
        for (what, list) in [
            ("empty", serde_json::json!([])),
            ("one", serde_json::json!(["<|im_end|>"])),
        ] {
            let dir = set(list);
            super::keys(&dir, &spec_of(&dir)).unwrap_or_else(|e| panic!("{what}: {e}"));
            remove(&dir);
        }
        for (what, list) in [
            ("not special", serde_json::json!(["<think>"])),
            ("not added", serde_json::json!(["<|nowhere|>"])),
            ("not a token", serde_json::json!([3])),
        ] {
            let dir = set(list);
            let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
            assert!(e.contains("extra_special_tokens"), "{what}: {e}");
            remove(&dir);
        }
    }

    /// Llama-3.1-8B-Instruct's tokenizer files as the mlx folder ships them
    /// (`llama-3.1-8b-tokenizer-files.json`: `tokenizer.json` but for the vocabulary and merges,
    /// which the test sets, then `tokenizer_config.json` and `config.json` whole; the folder
    /// ships no `generation_config.json`), after `edit`.
    fn llama_repo(edit: impl FnOnce(&mut Json)) -> std::path::PathBuf {
        let path = format!(
            "{}/tests/fixtures/llama-3.1-8b-tokenizer-files.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut files: Json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        files["tokenizer.json"]["model"]["vocab"] = serde_json::json!({"a":0,"b":1,"ab":2});
        files["tokenizer.json"]["model"]["merges"] = serde_json::json!([["a", "b"]]);
        edit(&mut files);
        let texts: Vec<(&str, String)> = ["tokenizer.json", "tokenizer_config.json", "config.json"]
            .into_iter()
            .map(|name| (name, files[name].to_string()))
            .collect();
        repo(
            &texts
                .iter()
                .map(|(n, t)| (*n, t.as_str()))
                .collect::<Vec<_>>(),
        )
    }

    /// Llama-3.1's real files open as the `llama-bpe` row — the pipeline `lfm2` spells, told
    /// apart by the folder's `model_type` — with `ignore_merges` on, the BOS the
    /// post-processor's template names (`<|begin_of_text|>`, id 128000) making
    /// `add_bos_token` true though `tokenizer_config.json` writes no such key, the eos by name
    /// (`<|eot_id|>`, id 128009), the stop ids the config's list gives, and all 256 added tokens
    /// special. Mutants (each red at this line): the `llama-bpe` row or [`MODEL_TYPE_PRE`]
    /// dropped (the folder reads `lfm2`), the template read as no BOS (`add_bos_token` false),
    /// `clean_up_tokenization_spaces` back to `Only("[false]")`.
    #[test]
    fn the_real_llama_3_1_files_open_as_the_llama_bpe_row() {
        let dir = llama_repo(|_| {});
        let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("llama-bpe".into())));
        assert_eq!(value("model"), Some(Value::String("gpt2".into())));
        assert_eq!(value("bos_token_id"), Some(Value::U32(128_000)));
        assert_eq!(value("eos_token_id"), Some(Value::U32(128_009)));
        assert_eq!(value("add_bos_token"), Some(Value::Bool(true)));
        assert_eq!(value("add_eos_token"), Some(Value::Bool(false)));
        assert_eq!(value("normalizer"), None);
        assert_eq!(keys.stop, [128_001, 128_008, 128_009]);
        assert_eq!(keys.added, (128_000..=128_255).collect::<Vec<u32>>());
        let Some(Value::Array(types)) = value("token_type") else {
            panic!("no token_type");
        };
        assert_eq!(types.len(), 128_256);
        for (id, ty) in [
            (0, 1),
            (127_999, 5),
            (128_000, 3),
            (128_009, 3),
            (128_255, 3),
        ] {
            assert_eq!(types[id], Value::I32(ty), "id {id}");
        }
        assert!(get(&keys.keys, "tokenizer.chat_template").is_some());
        remove(&dir);
    }

    /// A template that names the BOS must carry its `special_tokens` entry for it: the
    /// entry is what ties the name the template writes to an id, so a map that is absent,
    /// null or empty is refused naming the token, not resolved through the vocabulary to an
    /// inferred BOS with `add_bos_token` forced true.
    ///
    /// FAIL-first: an absent map read as no validation and exported the inferred BOS.
    #[test]
    fn a_template_without_its_bos_special_tokens_entry_is_refused() {
        for (what, value) in [
            ("removed", None),
            ("null", Some(Json::Null)),
            ("empty", Some(serde_json::json!({}))),
        ] {
            let dir = llama_repo(|f| match value {
                Some(v) => {
                    f["tokenizer.json"]["post_processor"]["processors"][1]["special_tokens"] = v
                }
                None => {
                    f["tokenizer.json"]["post_processor"]["processors"][1]
                        .as_object_mut()
                        .unwrap()
                        .remove("special_tokens");
                }
            });
            let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
            assert!(
                e.contains("special_tokens") && e.contains("<|begin_of_text|>"),
                "{what}: {e}"
            );
            remove(&dir);
        }
    }

    /// A pipeline two rows spell is the row the folder's `model_type` names, else the first of
    /// them: Llama-3.1's files read `lfm2` with the `model_type` gone or another model's, a
    /// spec naming `lfm2` refuses the llama-typed folder by both names, and one naming
    /// `llama-bpe` opens it.
    #[test]
    fn a_shared_pipeline_names_its_row_by_model_type() {
        for model_type in [None, Some("lfm3"), Some("falcon3")] {
            let dir = llama_repo(|f| match model_type {
                Some(t) => f["config.json"]["model_type"] = serde_json::json!(t),
                None => {
                    f["config.json"]
                        .as_object_mut()
                        .unwrap()
                        .remove("model_type");
                }
            });
            let keys = super::keys(&dir, &spec_of(&dir)).unwrap();
            assert_eq!(
                get(&keys.keys, "tokenizer.ggml.pre"),
                Some(&Value::String("lfm2".into())),
                "{model_type:?}"
            );
            remove(&dir);
        }
        let dir = llama_repo(|_| {});
        let e = super::keys(&dir, &spec_of(&dir).with_pre("lfm2").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("llama-bpe") && e.contains("lfm2") && e.contains("pre_tokenizer"),
            "{e}"
        );
        super::keys(&dir, &spec_of(&dir).with_pre("llama-bpe").unwrap()).unwrap();
        remove(&dir);
    }

    /// Hy4's folder spells DeepSeek-V3's pipeline, and each folder's GGUF names its own row: the
    /// `model_type` tells the two apart. Mutant: the `hy_v4_flash` row of `MODEL_TYPE_PRE` out.
    #[test]
    fn hy4s_folder_names_its_own_row_of_the_deepseek_pipeline() {
        let spelled = |row: &str| {
            let (_, text, _) = PRE.iter().find(|(name, ..)| *name == row).unwrap();
            serde_json::from_str::<Json>(text).unwrap()
        };
        assert_eq!(spelled("hy_v4"), spelled("deepseek-v3"));
        let named = |model_type| pre_row(Some(&spelled("hy_v4")), model_type).unwrap().0;
        assert_eq!(named(Some("hy_v4_flash")), "hy_v4");
        assert_eq!(named(Some("deepseek_v41")), "deepseek-v3");
        assert_eq!(named(None), "deepseek-v3");
    }

    /// The post-processor's BOS template is read or refused by name: a single template of
    /// another shape, a special token of another `type_id`, a template token that is not the
    /// exported BOS or no token of the vocabulary, a pair of pieces another kind, a
    /// `special_tokens` entry with another id or naming no token, a Sequence whose ByteLevel
    /// moves ids, and an `add_bos_token` false beside the template. The pair template's own
    /// order moves no single text, so its pieces are free.
    #[test]
    fn the_bos_template_is_read_or_refused_by_name() {
        fn run(edit: impl Fn(&mut Json), needle: &str) {
            let dir = llama_repo(edit);
            let e = super::keys(&dir, &spec_of(&dir)).unwrap_err().to_string();
            assert!(e.contains(needle), "{e}");
            remove(&dir);
        }
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][1]["single"]
                    .as_array_mut()
                    .unwrap()
                    .truncate(1);
            },
            "post_processor",
        );
        run(
            |f| {
                let single = f["tokenizer.json"]["post_processor"]["processors"][1]["single"]
                    .as_array_mut()
                    .unwrap();
                single[0]["SpecialToken"]["type_id"] = serde_json::json!(1);
            },
            "post_processor",
        );
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][1]["single"][0]["SpecialToken"]
                    ["id"] = serde_json::json!("<|eot_id|>");
            },
            "not the exported bos",
        );
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][1]["single"][0]["SpecialToken"]
                    ["id"] = serde_json::json!("<|nowhere|>");
            },
            "no token of this vocabulary",
        );
        run(
            |f| {
                let pair = f["tokenizer.json"]["post_processor"]["processors"][1]["pair"]
                    .as_array_mut()
                    .unwrap();
                pair[0] = serde_json::json!({"Other": {"id": "<|begin_of_text|>", "type_id": 0}});
            },
            "post_processor",
        );
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][1]["special_tokens"]["<|begin_of_text|>"]
                    ["ids"] = serde_json::json!([1]);
            },
            "does not spell its id",
        );
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][1]["special_tokens"]
                    .as_object_mut()
                    .unwrap()
                    .insert("<|nowhere|>".into(), serde_json::json!({"id": "<|nowhere|>", "ids": [1], "tokens": ["<|nowhere|>"]}));
            },
            "no token of this vocabulary",
        );
        run(
            |f| {
                f["tokenizer.json"]["post_processor"]["processors"][0]["trim_offsets"] =
                    serde_json::json!(true);
            },
            "post_processor",
        );
        run(
            |f| {
                let post = f["tokenizer.json"]["post_processor"].take();
                let mut turned = post["processors"].as_array().unwrap().clone();
                turned.reverse();
                f["tokenizer.json"]["post_processor"]["processors"] = serde_json::json!(turned);
            },
            "post_processor",
        );
        run(
            |f| {
                f["tokenizer_config.json"]["add_bos_token"] = serde_json::json!(false);
            },
            "add_bos_token",
        );
        let dir = llama_repo(|f| {
            f["tokenizer.json"]["post_processor"]["processors"][1]["pair"]
                .as_array_mut()
                .unwrap()
                .reverse();
        });
        super::keys(&dir, &spec_of(&dir)).unwrap();
        remove(&dir);
    }

    /// ERNIE 5.5 Flash Preview's tokenizer files as the folder ships them but for the vocabulary,
    /// which holds the nine specials (ids 0 to 8: pad, begin, mask, five fillers, `<|ernie:im_end|>`)
    /// and the byte-level token of every byte UTF-8 text holds (247 of 256: the vocabulary lacks
    /// 0xC0, 0xC1 and 0xF5 to 0xFF), and no merges; the pipeline is [`PRE`]'s `ernie5` row
    /// itself. The post-processor is the bare `<|ERNIE_MASK|>` template (id 2), the config's
    /// `bos_token_id` is `<|ERNIE_BEGIN|>` (id 1), `unk_token` is the pad token and
    /// `byte_fallback` is on. `edit` takes `tokenizer.json`, `tokenizer_config.json` and
    /// `config.json`.
    fn ernie_repo(edit: impl FnOnce(&mut Json, &mut Json, &mut Json)) -> std::path::PathBuf {
        use serde_json::json;
        let specials = [
            "<|ERNIE_PAD|>",
            "<|ERNIE_BEGIN|>",
            "<|ERNIE_MASK|>",
            "<|ernie:3|>",
            "<|ernie:4|>",
            "<|ernie:5|>",
            "<|ernie:6|>",
            "<|ernie:7|>",
            "<|ernie:im_end|>",
        ];
        let mut vocab = serde_json::Map::new();
        for (id, name) in specials.iter().enumerate() {
            vocab.insert((*name).to_string(), json!(id));
        }
        for (byte, &cp) in tokenizer::byte_to_cpt_table().iter().enumerate() {
            if !matches!(byte, 0xC0 | 0xC1 | 0xF5..=0xFF) {
                let piece = char::from_u32(cp).expect("a byte's codepoint").to_string();
                vocab.insert(piece, json!(vocab.len()));
            }
        }
        let size = vocab.len();
        let added: Vec<Json> = specials
            .iter()
            .enumerate()
            .map(|(id, name)| {
                json!({"id":id,"content":name,"single_word":false,"lstrip":false,"rstrip":false,
                    "normalized":false,"special":true})
            })
            .collect();
        let row = PRE
            .iter()
            .find(|r| r.0 == "ernie5")
            .expect("the ernie5 row");
        let mut tokenizer = json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":added,"normalizer":null,
            "pre_tokenizer":serde_json::from_str::<Json>(row.1).unwrap(),
            "post_processor":{"type":"TemplateProcessing",
                "single":[{"SpecialToken":{"id":"<|ERNIE_MASK|>","type_id":0}},
                    {"Sequence":{"id":"A","type_id":0}}],
                "pair":[{"SpecialToken":{"id":"<|ERNIE_MASK|>","type_id":0}},
                    {"Sequence":{"id":"A","type_id":0}},
                    {"SpecialToken":{"id":"<|ERNIE_MASK|>","type_id":1}},
                    {"Sequence":{"id":"B","type_id":1}}],
                "special_tokens":{"<|ERNIE_MASK|>":{"id":"<|ERNIE_MASK|>","ids":[2],
                    "tokens":["<|ERNIE_MASK|>"]}}},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
            "model":{"type":"BPE","dropout":null,"unk_token":"<|ERNIE_PAD|>",
                "continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,
                "byte_fallback":true,"ignore_merges":false,"vocab":vocab,"merges":[]}});
        let mut tc = json!({"tokenizer_class":"ErnieChatTokenizer",
            "auto_map":{"AutoTokenizer":["tokenization_ernie.ErnieChatTokenizer",null]},
            "eos_token":"<|ernie:im_end|>","model_max_length":1_048_576,
            "clean_up_tokenization_spaces":false,"bos_token":"<|ERNIE_BEGIN|>",
            "pad_token":"<|ERNIE_PAD|>"});
        let mut config = json!({"model_type":"ernie5_5_moe","vocab_size":size,"bos_token_id":1,
            "eos_token_id":2,"pad_token_id":0});
        edit(&mut tokenizer, &mut tc, &mut config);
        let generation = json!({"bos_token_id":1,"eos_token_id":[2,8],"pad_token_id":0});
        repo(&[
            ("tokenizer.json", &tokenizer.to_string()),
            ("tokenizer_config.json", &tc.to_string()),
            ("generation_config.json", &generation.to_string()),
            ("config.json", &config.to_string()),
        ])
    }

    /// ERNIE's files are the `ernie5` row, with a bare BOS template: the header exports the
    /// template's token (`<|ERNIE_MASK|>`, id 2) as the BOS and adds it, where the config names
    /// `<|ERNIE_BEGIN|>` (id 1) that the chat protocol writes itself; the pad and the stops are the
    /// files'. Mutants (each red at this clause): the row's BOS rule off (`BARE_BOS` empty:
    /// `tokenizer.json.post_processor ... is unsupported`), the exported id left at the config's
    /// (`bos_token_id` is 1), the row out of [`PRE`] (`pre-tokenizer row "ernie5" is not one of`).
    #[test]
    fn the_ernie_files_open_as_the_ernie5_row() {
        let dir = ernie_repo(|_, _, _| {});
        let spec = spec_of(&dir).with_pre("ernie5").unwrap();
        let keys = super::keys(&dir, &spec).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("ernie5".into())));
        assert_eq!(value("bos_token_id"), Some(Value::U32(2)), "the template's");
        assert_eq!(value("add_bos_token"), Some(Value::Bool(true)));
        assert_eq!(value("padding_token_id"), Some(Value::U32(0)));
        assert_eq!(keys.stop, [2, 8]);
        remove(&dir);
    }

    /// A bare template is read or refused by name: with no post-processor, a ByteLevel Sequence
    /// around the template (another row's spelling), a template whose token is no token of the
    /// vocabulary, or whose `special_tokens` entry is missing, the row refuses and names the
    /// post-processor; and the bare spelling is the `ernie5` row's alone, so the same files under
    /// Qwen's pre-tokenizer refuse it as unsupported. Mutants: the bare arm taking any
    /// `post_processor`, every row taking the bare spelling.
    #[test]
    fn the_ernie_bare_template_is_read_or_refused_by_name() {
        fn run(edit: impl FnOnce(&mut Json, &mut Json, &mut Json), needle: &str) {
            let dir = ernie_repo(edit);
            let spec = spec_of(&dir).with_pre("ernie5").unwrap();
            let e = super::keys(&dir, &spec).unwrap_err().to_string();
            assert!(e.contains(needle), "{e}");
            remove(&dir);
        }
        run(
            |t, _, _| t["post_processor"] = Json::Null,
            "post_processor is absent",
        );
        run(
            |t, _, _| {
                let template = t["post_processor"].take();
                t["post_processor"] = serde_json::json!({"type":"Sequence","processors":[
                    {"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
                    template]});
            },
            "post_processor",
        );
        run(
            |t, _, _| {
                t["post_processor"]["single"][0]["SpecialToken"]["id"] =
                    serde_json::json!("<|nowhere|>");
            },
            "no token of this vocabulary",
        );
        run(
            |t, _, _| {
                t["post_processor"]["special_tokens"] = serde_json::json!({});
            },
            "post_processor",
        );
        let dir = ernie_repo(|t, _, _| {
            let qwen = PRE
                .iter()
                .find(|r| r.0 == "qwen35")
                .expect("the qwen35 row");
            t["pre_tokenizer"] = serde_json::from_str(qwen.1).unwrap();
        });
        let spec = spec_of(&dir).with_pre("qwen35").unwrap();
        let e = super::keys(&dir, &spec).unwrap_err().to_string();
        assert!(
            e.contains("post_processor") && e.contains("is unsupported"),
            "{e}"
        );
        remove(&dir);
    }

    /// The `ernie_repo` files under the `gpt-4o` row: the pre-tokenizer is the row's, the rest is
    /// ERNIE's, whose bare template writes `<|ERNIE_MASK|>` (id 2) where the config names
    /// `<|ERNIE_BEGIN|>` (id 1). With `glimmer_shaped` the config, the tokenizer config and the
    /// generation config all name `<|ERNIE_MASK|>` as the BOS, as Muse Glimmer's files name
    /// `<|begin_of_text|>` for the template's token.
    fn bare_bos_over_gpt4o(glimmer_shaped: bool) -> std::path::PathBuf {
        let dir = ernie_repo(|t, tc, config| {
            let row = PRE
                .iter()
                .find(|r| r.0 == "gpt-4o")
                .expect("the gpt-4o row");
            t["pre_tokenizer"] = serde_json::from_str(row.1).unwrap();
            t["model"]["ignore_merges"] = Json::Bool(true);
            if glimmer_shaped {
                tc["bos_token"] = Json::String("<|ERNIE_MASK|>".into());
                config["bos_token_id"] = serde_json::json!(2);
            }
        });
        if glimmer_shaped {
            let generation =
                serde_json::json!({"bos_token_id":2,"eos_token_id":[2,8],"pad_token_id":0});
            std::fs::write(dir.join("generation_config.json"), generation.to_string()).unwrap();
        }
        dir
    }

    /// Muse Glimmer's files are the `gpt-4o` row with a bare BOS template whose token is the
    /// config's BOS: the row alone refuses the bare template as unsupported, and the model's
    /// [`VocabSpec::with_bare_bos`] accepts it and adds that BOS. Mutants (each red at this
    /// clause): the flag not read in `keys` (the second `keys` call refuses), the flag read as
    /// always on (the first call opens).
    #[test]
    fn a_model_that_asks_for_the_bare_bos_template_reads_it_over_the_gpt4o_row() {
        let dir = bare_bos_over_gpt4o(true);
        let spec = spec_of(&dir).with_pre("gpt-4o").unwrap();
        let e = super::keys(&dir, &spec).unwrap_err().to_string();
        assert!(
            e.contains("post_processor") && e.contains("is unsupported"),
            "{e}"
        );
        let keys = super::keys(&dir, &spec.with_bare_bos()).unwrap();
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}")).cloned();
        assert_eq!(value("pre"), Some(Value::String("gpt-4o".into())));
        assert_eq!(value("bos_token_id"), Some(Value::U32(2)));
        assert_eq!(value("add_bos_token"), Some(Value::Bool(true)));
        remove(&dir);
    }

    /// `with_bare_bos` accepts the bare spelling and nothing else: a template whose token is not
    /// the BOS the config names is refused by name, where a row of [`BARE_BOS`] exports that token
    /// as the BOS. Mutant: the token check skipped for the flag (the call opens).
    #[test]
    fn a_bare_bos_template_over_the_gpt4o_row_names_the_configs_bos() {
        let dir = bare_bos_over_gpt4o(false);
        let spec = spec_of(&dir).with_pre("gpt-4o").unwrap().with_bare_bos();
        let e = super::keys(&dir, &spec).unwrap_err().to_string();
        assert!(
            e.contains("<|ERNIE_MASK|>\" (id 2), not the exported bos token (id Some(1))"),
            "{e}"
        );
        remove(&dir);
    }

    /// `unk_token` and `byte_fallback` ask for the byte-level token of every byte UTF-8 text holds:
    /// a vocabulary without one is refused naming the byte, an `unk_token` that names no token is
    /// refused, and a byte-level vocabulary that sets neither is free of the rule (a vocabulary
    /// short of a byte is another model's). Mutant: the check dropped from `keys`.
    #[test]
    fn unk_or_byte_fallback_need_the_whole_byte_alphabet() {
        fn run(edit: impl FnOnce(&mut Json, &mut Json, &mut Json), needle: &str) {
            let dir = ernie_repo(edit);
            let spec = spec_of(&dir).with_pre("ernie5").unwrap();
            let e = super::keys(&dir, &spec).unwrap_err().to_string();
            assert!(e.contains(needle), "{e}");
            remove(&dir);
        }
        // "A" (0x41) is its own byte-level token; with its id dropped the vocabulary has a hole.
        let without_a = |t: &mut Json| {
            let id = t["model"]["vocab"]
                .as_object_mut()
                .unwrap()
                .remove("A")
                .unwrap();
            let moved = t["model"]["vocab"]
                .as_object()
                .unwrap()
                .iter()
                .find(|(_, v)| v.as_u64() > id.as_u64())
                .map(|(k, _)| k.clone())
                .unwrap();
            t["model"]["vocab"][moved.as_str()] = id;
        };
        run(
            |t, _, c| {
                without_a(t);
                c["vocab_size"] = serde_json::json!(255);
            },
            "lacks the byte-level tokens of the bytes [65]",
        );
        run(
            |t, _, _| t["model"]["unk_token"] = serde_json::json!("<|nowhere|>"),
            "unk_token \"<|nowhere|>\" is no token",
        );
        let dir = ernie_repo(|t, _, c| {
            without_a(t);
            c["vocab_size"] = serde_json::json!(255);
            t["model"]["unk_token"] = Json::Null;
            t["model"]["byte_fallback"] = serde_json::json!(false);
        });
        super::keys(&dir, &spec_of(&dir).with_pre("ernie5").unwrap()).unwrap();
        remove(&dir);
    }

    /// Feed a key's value to a digest: a tag, then the value's bytes, a string and an array
    /// behind their length (u32 little endian), a number as its little endian bytes.
    fn feed(h: &mut sha2::Sha256, value: &Value) {
        use sha2::Digest;
        match value {
            Value::String(s) => {
                h.update(b"s");
                h.update(u32::try_from(s.len()).unwrap().to_le_bytes());
                h.update(s.as_bytes());
            }
            Value::U32(n) => {
                h.update(b"u");
                h.update(n.to_le_bytes());
            }
            Value::I32(n) => {
                h.update(b"i");
                h.update(n.to_le_bytes());
            }
            Value::Bool(b) => h.update([b'b', u8::from(*b)]),
            Value::Array(items) => {
                h.update(b"[");
                h.update(u32::try_from(items.len()).unwrap().to_le_bytes());
                for item in items {
                    feed(h, item);
                }
            }
            other => panic!("{other:?}"),
        }
    }

    /// The digest of a value: of one array key, or of every key in order with its name.
    fn digest(keys: &[(String, Value)], only: Option<&str>) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for (key, value) in keys.iter().filter(|(k, _)| only.is_none_or(|o| o == k)) {
            if only.is_none() {
                h.update(u32::try_from(key.len()).unwrap().to_le_bytes());
                h.update(key.as_bytes());
            }
            feed(&mut h, value);
        }
        format!("{:x}", h.finalize())
    }

    fn folder(var: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(
            std::env::var_os(var).unwrap_or_else(|| panic!("${var} names the folder")),
        )
    }

    fn derive(dir: &Path) -> Keys {
        super::keys(dir, &spec_of(dir)).unwrap()
    }

    /// The digest of every key `keys` derives from nvidia/Qwen3.8-Flash-Next-NVFP4's folder,
    /// from the reader as it was before the rows of [`PRE`].
    const QWEN38_KEYS: &str = "09dc38b98d7a8cb075c361de2671df46e4b8631b33394987b237d71921834f2b";

    /// Qwen3.8-Flash-Next's vocabulary is the one `keys` derived before the pre-tokenizer rows.
    #[test]
    #[ignore = "needs the nvidia/Qwen3.8-Flash-Next-NVFP4 tokenizer files and config.json at $BLOOMERY_QWEN38_HF"]
    fn hw_the_qwen38_vocabulary_is_unchanged() {
        let keys = derive(&folder("BLOOMERY_QWEN38_HF"));
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("qwen35".into()))
        );
        assert_eq!(digest(&keys.keys, None), QWEN38_KEYS);
    }

    /// MiniMax-M3.1-Flash's folder derives MiniMax-M3's GGUF vocabulary (unsloth's UD-IQ4_XS first
    /// shard, whose header the digests were taken from): the `minimax-m2` row, 200,064 tokens with
    /// their types, 199,744 merges, and bos, eos and pad ids, but for id 16474. The GGUF spells it
    /// U+FFFD as a control token and makes it the unknown token; the folder's is HF's, `ï¿½`
    /// as a normal token, and its `unk_token` is the eos.
    #[test]
    #[ignore = "needs MiniMaxAI/MiniMax-M3.1-Flash's tokenizer files and config.json at $BLOOMERY_MM31_HF"]
    fn hw_the_minimax_folder_derives_the_m3_gguf_vocabulary() {
        let dir = folder("BLOOMERY_MM31_HF");
        let keys = derive(&dir);
        let value = |key: &str| get(&keys.keys, &format!("tokenizer.ggml.{key}"));
        assert_eq!(value("pre"), Some(&Value::String("minimax-m2".into())));
        assert_eq!(value("model"), Some(&Value::String("gpt2".into())));
        for (key, id) in [
            ("bos_token_id", 200_019),
            ("eos_token_id", 200_020),
            ("padding_token_id", 200_000),
            ("unknown_token_id", 200_020),
        ] {
            assert_eq!(value(key), Some(&Value::U32(id)), "{key}");
        }
        assert_eq!(keys.stop, [200_020]);
        for (key, n, pin) in [
            (
                "tokens",
                200_064,
                "f02f13cde2895d89e272a17827acd63bc96e6838832099e0192638d71c0fc613",
            ),
            (
                "token_type",
                200_064,
                "8b65e4928e9e3c81a52ff904e38bd650eac3aa0db04f7b03c26fd3b66ae8a8d0",
            ),
            (
                "merges",
                199_744,
                "551be7213251dff64497a95d99d1f82680e630e16ac78ebf0c80a4d78543072d",
            ),
        ] {
            let Some(Value::Array(a)) = value(key) else {
                panic!("{key} is no array");
            };
            assert_eq!(a.len(), n, "{key}");
            assert_eq!(
                digest(&keys.keys, Some(&format!("tokenizer.ggml.{key}"))),
                pin,
                "{key}"
            );
        }
        let template = std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap();
        assert_eq!(template.len(), 11_633);
        assert_eq!(
            get(&keys.keys, "tokenizer.chat_template"),
            Some(&Value::String(template))
        );
    }

    #[test]
    fn qwen4_folder_reads_tokenizer_compat_and_emits_qwen4_pre() {
        let dir = repo(&[
            ("tiktoken.model", ""),
            ("generation_config.json", r#"{"eos_token_id":[3,2]}"#),
        ]);
        let compat = dir.join("tokenizer-compat");
        std::fs::create_dir_all(&compat).unwrap();
        let tok = r#"{"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
            {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},
            "added_tokens":[{"id":3,"content":"<|im_end|>","special":true}]}"#;
        std::fs::write(compat.join("tokenizer.json"), tok).unwrap();
        std::fs::write(
            compat.join("tokenizer_config.json"),
            r#"{"eos_token":"<|im_end|>"}"#,
        )
        .unwrap();
        std::fs::write(compat.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {"vocab_size": 4, "eos_token_id": 2}
        });
        let spec = VocabSpec::parse(&config).unwrap();
        let out = super::keys(&dir, &spec).unwrap();
        assert_eq!(
            get(&out.keys, "tokenizer.ggml.pre"),
            Some(&Value::String("qwen4".into()))
        );
        assert_eq!(
            get(&out.keys, "tokenizer.chat_template"),
            Some(&Value::String("{{ messages }}".into()))
        );
        assert_eq!(out.stop, [2, 3]);
    }
}

/// The SentencePiece reader ([`spm_keys`], [`VocabSpec::with_spm`]) on a toy folder of Amazon
/// Ergo's shape: `tokenizer.model`'s pieces, scores and types are the `llama` vocabulary, a
/// user-defined piece typed NORMAL as the converter types it (USER_DEFINED where `tokenizer.json`
/// lists it as a plain added token, which HF splits on and serving's loader splits only a
/// user-defined piece on) and a byte piece BYTE; the special ids are the pieces
/// `tokenizer_config.json` names, the stop ids `generation_config.json`'s, the flags and the chat
/// template the folder's; the tokens serving splits on are the control, unknown and user-defined
/// pieces. Without `tokenizer.json` there is no plain added token. A whitespace-only plain added
/// token stays NORMAL. Refused by name: a piece count other than `vocab_size`, a `tokenizer.json`
/// whose added token disagrees with the model's typing, a plain added token holding the metaspace
/// mark beside other characters, a special token no piece spells, and a model field this reader
/// does not read. Mutants: the dummy prefix read inverted (a model without a normalizer prefixes a
/// space), a generation stop id outside the vocabulary, a plain added token left NORMAL (`<mask>`
/// and `<table>` stay pieces' merges).
#[cfg(test)]
mod spm_tests {
    use super::*;
    use std::path::PathBuf;

    fn varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }
    fn tag(number: u8, wire: u8) -> Vec<u8> {
        varint((u64::from(number) << 3) | u64::from(wire))
    }
    fn delim(number: u8, bytes: &[u8]) -> Vec<u8> {
        [tag(number, 2), varint(bytes.len() as u64), bytes.to_vec()].concat()
    }
    fn piece(text: &str, score: f32, ty: u64) -> Vec<u8> {
        [
            delim(1, text.as_bytes()),
            tag(2, 5),
            score.to_le_bytes().to_vec(),
            tag(3, 0),
            varint(ty),
        ]
        .concat()
    }
    /// `(text, score, SentencePiece type)`.
    const PIECES: [(&str, f32, u64); 12] = [
        ("<pad>", 0.0, 3),
        ("<eos>", 0.0, 3),
        ("<bos>", 0.0, 3),
        ("<unk>", 0.0, 2),
        ("<mask>", 0.0, 4),
        ("<0x00>", 0.0, 6),
        ("▁", -3.0, 1),
        ("a", -2.5, 1),
        ("ab", -5.0, 1),
        ("b", -4.0, 1),
        ("c", -6.0, 1),
        ("d", -7.0, 1),
    ];

    fn model(pieces: &[(&str, f32, u64)], normalizer: bool, dummy: bool) -> Vec<u8> {
        let mut out = pieces
            .iter()
            .flat_map(|&(t, s, ty)| delim(1, &piece(t, s, ty)))
            .collect::<Vec<_>>();
        if normalizer {
            out.extend(delim(3, &[tag(3, 0), varint(u64::from(dummy))].concat()));
        }
        out
    }

    fn vocab_json(pieces: &[(&str, f32, u64)]) -> Json {
        let mut vocab = serde_json::Map::new();
        for (id, &(t, _, _)) in pieces.iter().enumerate() {
            vocab.insert(t.to_string(), Json::from(id as u64));
        }
        let special = |id: usize, t: &str, special: bool| {
            serde_json::json!({"id": id, "content": t, "special": special,
                "normalized": false, "single_word": false, "lstrip": false, "rstrip": false})
        };
        serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": null, "post_processor": null,
            "added_tokens": [special(0, "<pad>", true), special(1, "<eos>", true),
                special(2, "<bos>", true), special(3, "<unk>", true), special(4, "<mask>", false)],
            "decoder": null,
            "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]], "byte_fallback": true,
                "fuse_unk": true, "unk_token": "<unk>"}
        })
    }

    /// The toy folder at `dir`, with its tokenizer files as `tok` says (`Some(json)`).
    fn folder(tag: &str, pieces: &[(&str, f32, u64)], tok: Option<Json>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hf-vocab-spm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"ergo","vocab_size":12,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0}"#).unwrap();
        std::fs::write(dir.join("tokenizer.model"), model(pieces, true, false)).unwrap();
        if let Some(tok) = tok {
            std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        }
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"tokenizer_class":"ErgoTokenizer","model_max_length":1048576,"bos_token":"<bos>","eos_token":"<pad>","unk_token":"<unk>","pad_token":"<pad>","add_bos_token":false,"add_eos_token":false,"clean_up_tokenization_spaces":false,"response_template":{"start_anchor":"Assistant<ctrl0>"},"sanitize_control_tokens":true}"#).unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"bos_token_id":2,"do_sample":true,"eos_token_id":[1,0],"pad_token_id":0,"top_p":0.99}"#).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{%- turn -%}").unwrap();
        dir
    }

    fn spec() -> VocabSpec {
        VocabSpec::parse(&serde_json::json!({"model_type":"ergo","vocab_size":12,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0}))
            .unwrap()
            .with_spm()
    }

    fn get<'a>(keys: &'a [(String, Value)], key: &str) -> &'a Value {
        &keys
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("no {key}"))
            .1
    }

    fn strings(v: &Value) -> Vec<String> {
        match v {
            Value::Array(a) => a
                .iter()
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => panic!("{other:?}"),
                })
                .collect(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_sentencepiece_folder_is_the_llama_vocabulary_the_converter_writes() {
        for (tag, tok) in [("with-json", Some(vocab_json(&PIECES))), ("no-json", None)] {
            let dir = folder(tag, &PIECES, tok);
            let keys = super::keys(&dir, &spec()).unwrap();
            let k = &keys.keys;
            assert_eq!(
                get(k, "tokenizer.ggml.model"),
                &Value::String("llama".into())
            );
            assert_eq!(
                get(k, "tokenizer.ggml.pre"),
                &Value::String("default".into())
            );
            assert_eq!(
                strings(get(k, "tokenizer.ggml.tokens")),
                PIECES.iter().map(|p| p.0.to_string()).collect::<Vec<_>>()
            );
            let Value::Array(scores) = get(k, "tokenizer.ggml.scores") else {
                panic!("scores")
            };
            assert_eq!(scores.len(), 12);
            assert_eq!(scores[11], Value::F32(-7.0));
            let types: Vec<i32> = match get(k, "tokenizer.ggml.token_type") {
                Value::Array(a) => a
                    .iter()
                    .map(|v| match v {
                        Value::I32(t) => *t,
                        other => panic!("{other:?}"),
                    })
                    .collect(),
                other => panic!("{other:?}"),
            };
            // `<mask>` is a plain added token of `tokenizer.json`, typed user-defined.
            let mask = if tag == "with-json" { 4 } else { 1 };
            assert_eq!(types, [3, 3, 3, 2, mask, 6, 1, 1, 1, 1, 1, 1]);
            for (key, id) in [
                ("tokenizer.ggml.bos_token_id", 2),
                ("tokenizer.ggml.eos_token_id", 0),
                ("tokenizer.ggml.unknown_token_id", 3),
                ("tokenizer.ggml.padding_token_id", 0),
            ] {
                assert_eq!(get(k, key), &Value::U32(id), "{key}");
            }
            for key in [
                "tokenizer.ggml.add_bos_token",
                "tokenizer.ggml.add_eos_token",
                "tokenizer.ggml.clean_spaces",
            ] {
                assert_eq!(get(k, key), &Value::Bool(false), "{key}");
            }
            assert_eq!(
                get(k, "tokenizer.ggml.add_space_prefix"),
                &Value::Bool(false)
            );
            assert_eq!(
                get(k, "tokenizer.chat_template"),
                &Value::String("{%- turn -%}".into())
            );
            // model, pre, tokens, scores, token_type; four special ids; three flags; the
            // space prefix; the chat template; the stop ids
            assert_eq!(k.len(), 15);
            assert!(
                k.iter()
                    .all(|(key, _)| !key.starts_with("tokenizer.bloomery."))
            );
            assert_eq!(
                get(k, "tokenizer.ggml.eog_token_ids"),
                &Value::Array(vec![Value::U32(0), Value::U32(1)])
            );
            // The plain added token `<mask>` is HF's to split on, so serving splits on it too;
            // without a `tokenizer.json` HF names none.
            assert_eq!(
                keys.added,
                if tag == "with-json" {
                    vec![0, 1, 2, 3, 4]
                } else {
                    vec![0, 1, 2, 3]
                }
            );
            assert_eq!(
                keys.plain_added,
                if tag == "with-json" { vec![4] } else { vec![] }
            );
            assert_eq!(keys.stop, [0, 1]);
            let _ = std::fs::remove_dir_all(&dir);
        }
        // A model with no normalizer prefixes a space, as SentencePiece's default does.
        let dir = folder("no-normalizer", &PIECES, None);
        std::fs::write(dir.join("tokenizer.model"), model(&PIECES, false, false)).unwrap();
        let keys = super::keys(&dir, &spec()).unwrap();
        assert_eq!(
            get(&keys.keys, "tokenizer.ggml.add_space_prefix"),
            &Value::Bool(true)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The toy's pieces and then these, each listed in `tokenizer.json` as a plain added token:
    /// an HTML tag, a run of newlines and a run of the metaspace mark.
    const PLAIN: [(&str, f32, u64); 3] =
        [("<table>", -8.0, 1), ("\n\n", -9.0, 1), ("▁▁", -10.0, 1)];

    /// The toy folder of the twelve pieces and the pieces `extra`, each of `extra` listed as a plain
    /// added token, its `vocab_size` the count.
    fn folder_with(tag: &str, extra: &[(&str, f32, u64)]) -> (PathBuf, VocabSpec) {
        let pieces: Vec<(&str, f32, u64)> = PIECES.iter().chain(extra).copied().collect();
        let mut tok = vocab_json(&pieces);
        for (i, &(text, _, _)) in extra.iter().enumerate() {
            tok["added_tokens"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                "id": PIECES.len() + i, "content": text, "special": false, "normalized": false,
                "single_word": false, "lstrip": false, "rstrip": false}));
        }
        let dir = folder(tag, &pieces, Some(tok));
        let config = serde_json::json!({"model_type":"ergo","vocab_size":pieces.len(),
            "bos_token_id":2,"eos_token_id":1,"pad_token_id":0});
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        (dir, VocabSpec::parse(&config).unwrap().with_spm())
    }

    /// HF splits a text on each plain added token, and serving's loader splits only on the control,
    /// unknown and user-defined pieces: a plain added token is typed user-defined and is one of
    /// `added`, so `<table>` is one id here as in HF. A whitespace-only one (newlines, the metaspace
    /// mark) is the vocabulary's own run piece and stays NORMAL, held to one id by serving's check
    /// (`served_as_hf`); user-defined, a metaspace run would be written as marks, not spaces.
    #[test]
    fn a_plain_added_token_is_split_on_unless_it_is_a_whitespace_run() {
        let (dir, spec) = folder_with("typed", &PLAIN);
        let keys = super::keys(&dir, &spec).unwrap();
        let types: Vec<i32> = match get(&keys.keys, "tokenizer.ggml.token_type") {
            Value::Array(a) => a
                .iter()
                .map(|v| match v {
                    Value::I32(t) => *t,
                    other => panic!("{other:?}"),
                })
                .collect(),
            other => panic!("{other:?}"),
        };
        // `<mask>` and `<table>` user-defined; the newline run and the metaspace run NORMAL.
        assert_eq!(types, [3, 3, 3, 2, 4, 6, 1, 1, 1, 1, 1, 1, 4, 1, 1]);
        assert_eq!(keys.added, [0, 1, 2, 3, 4, 12]);
        assert_eq!(keys.plain_added, [4, 12, 13, 14]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A plain added token that holds the metaspace mark beside other characters cannot be typed
    /// user-defined (its mark would be written as it is), and cannot be left to the merges either:
    /// refused by name.
    #[test]
    fn a_plain_added_token_with_a_metaspace_mark_among_letters_is_refused_by_name() {
        let (dir, spec) = folder_with("marked", &[("▁table", -8.0, 1)]);
        let e = super::keys(&dir, &spec).unwrap_err().to_string();
        assert!(
            e.contains("plain added token \"▁table\" at 12 holds the metaspace mark beside other characters"),
            "{e}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sentencepiece_folder_that_disagrees_with_itself_is_refused_by_name() {
        // A piece count other than config.json's vocabulary.
        let dir = folder("count", &PIECES[..11], None);
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("tokenizer.model holds 11 pieces, where config.json's vocabulary has 12"),
            "{e}"
        );
        // An added token the model types NORMAL, marked special.
        let mut tok = vocab_json(&PIECES);
        tok["added_tokens"][4]["special"] = serde_json::json!(true);
        let dir = folder("special", &PIECES, Some(tok));
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("added token \"<mask>\" at 4 is special, where tokenizer.model types it 1"),
            "{e}"
        );
        // A control piece listed as a plain added token.
        let mut tok = vocab_json(&PIECES);
        tok["added_tokens"][1]["special"] = serde_json::json!(false);
        let dir = folder("plain", &PIECES, Some(tok));
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains(
                "added token \"<eos>\" at 1 is not special, where tokenizer.model types it 3"
            ),
            "{e}"
        );
        // Another id in the vocabulary.
        let mut tok = vocab_json(&PIECES);
        tok["model"]["vocab"]["ab"] = serde_json::json!(9);
        let dir = folder("vocab", &PIECES, Some(tok));
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("model.vocab[\"ab\"] is not id 8 of tokenizer.model"),
            "{e}"
        );
        // A model field this reader does not read, and a type outside the six.
        let dir = folder("field", &PIECES, None);
        let mut bytes = model(&PIECES, true, false);
        bytes.extend(delim(9, b"useless"));
        std::fs::write(dir.join("tokenizer.model"), bytes).unwrap();
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("tokenizer.model: field 9 (wire type 2) is not one this reader reads"),
            "{e}"
        );
        let mut odd = PIECES;
        odd[7].2 = 7;
        let dir = folder("type", &odd, None);
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("piece \"a\" has type 7, not one of SentencePiece's six"),
            "{e}"
        );
        // A special token no piece spells; a generation stop id outside the vocabulary.
        let dir = folder("nospecial", &PIECES, None);
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token":"</s>"}"#).unwrap();
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("eos_token \"</s>\" is no piece of tokenizer.model"),
            "{e}"
        );
        let dir = folder("stop", &PIECES, None);
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id":[1,12]}"#,
        )
        .unwrap();
        let e = super::keys(&dir, &spec()).unwrap_err().to_string();
        assert!(
            e.contains("eos_token_id 12 is outside the vocabulary"),
            "{e}"
        );
        // Without a generation config the stop ids are config.json's.
        let dir = folder("nostop", &PIECES, None);
        std::fs::remove_file(dir.join("generation_config.json")).unwrap();
        let keys = super::keys(&dir, &spec()).unwrap();
        assert_eq!(keys.stop, [1]);
    }
}
