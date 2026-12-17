//! Mistral's `tekken.json` as the GGUF `tokenizer.*` keys, so a Mistral 5 checkpoint folder, which
//! ships no `tokenizer.json`, loads through the same byte-level BPE as every other vocabulary.
//!
//! The file is mistral-common's `Tekkenizer` export: a tiktoken rank table plus the special tokens.
//!
//! - `config.pattern` is the pre-tokenizer regex, one row of [`PATTERNS`]: a pattern no row spells
//!   is refused, because the words it cuts are the vocabulary's. `config.version` is the tokenizer
//!   version of the chat format and is `v15` only; the counts in `config` are cross-checked.
//! - `vocab` is the ranks `0..n`, each `{rank, token_bytes (base64), token_str}`: the first 256
//!   are the single bytes in order, the bytes are distinct, and `token_str` is the bytes' UTF-8
//!   text, or null where they are not UTF-8.
//! - `special_tokens` is the ids `0..m` (`m` is `config.default_num_special_tokens`, 1000 in the
//!   Mistral 5 file), and the vocabulary's ranks follow at ids `m..m+n`: a token's id is its rank
//!   plus `m`, as `Tekkenizer` numbers them.
//! - `image` and `model_settings_builder` are the file's own words about its chat format (the
//!   patch grid of an image, the settings a prompt carries), read into [`Tekken`] for the renderer.
//!
//! Keys written, in the GPT-2 byte-level spelling the engine's BPE reads:
//!
//! - ids `0..m` are the special tokens, all CONTROL: `Tekkenizer` never reads a special token from
//!   text (it encodes the text alone and its chat encoder puts special ids in), which is what
//!   `parse_special = false` does to CONTROL tokens. `is_control = false` (`[THINK]`, `[/THINK]`)
//!   only tells its `SpecialTokenPolicy.IGNORE` decode to keep the text, where the engine's
//!   `decode` and the serving decoder render every special token.
//! - the merges are every split of a token into two tokens, in the order of the token's rank: the
//!   pair `(a, b)` of a token `a+b` ranks at its token's place, so merging the lowest-ranked
//!   adjacent pair first, the leftmost on a tie, reaches the token tiktoken's `byte_pair_merge`
//!   reaches (it merges the adjacent pair whose joined bytes rank lowest). A token with no split
//!   is reached whole only, as a word that is itself a token (`ignore_merges`).
//! - `tokenizer.ggml.pre` is `tekken-num3` and the stop key is the private
//!   `tokenizer.bloomery.eog_token_ids`, which selects the engine's `TekkenNum3Hf` reading: the
//!   pattern spells its letter classes by category, which is how that reading runs it.
//! - the stop set is `</s>` alone, the checkpoint's own word: the repo ships no
//!   `generation_config.json`, and `Tekkenizer` names `</s>` its end of sequence.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use gguf::Value;
use serde_json::{Map, Value as Json};

use crate::{Error, Tokenizer, byte_to_cpt_table};

/// The tokenizer version this reader knows: the chat format of mistral-common's
/// `InstructTokenizerV15` (`[MODEL_SETTINGS]`, `[THINK]`).
pub const VERSION: &str = "v15";

/// The `config.pattern` strings this reader runs, each with the `tokenizer.ggml.pre` name whose
/// engine reading is that regex (`Pre::hf_reading` of it, the category-spelled one).
const PATTERNS: [(&str, &str); 1] = [(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "tekken-num3",
)];

/// The special tokens the chat renderer and the stop set need by name.
const BOS: &str = "<s>";
const EOS: &str = "</s>";
const UNK: &str = "<unk>";
const PAD: &str = "<pad>";

/// How an image becomes tokens: `image` of the file. A side of `n` pixels is cut in patches of
/// `patch_size`, merged `spatial_merge_size` by `spatial_merge_size`, after the image is scaled
/// down to at most `max_size` on its longer side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub patch_size: u32,
    pub max_size: u32,
    pub spatial_merge_size: u32,
}

impl Image {
    /// The token grid of a `width` x `height` image, `(columns, rows)`: the image is first scaled
    /// down, keeping its shape, until its longer side is at most `max_size` (each side rounded,
    /// half to even, and never below one pixel), then each side is cut in cells of
    /// `patch_size * spatial_merge_size` pixels, the last one partial. `Tekkenizer`'s image
    /// encoder writes `[IMG]` `columns` times and `[IMG_BREAK]` once for each row, and the last
    /// `[IMG_BREAK]` as `[IMG_END]`.
    ///
    /// Equal to mistral-common's `ImageEncoder._image_to_num_tokens` (which rounds in floating
    /// point) on 80 120 sizes, the edges of the cells and of `max_size` among them; the integer
    /// form rounds the exact quotient.
    ///
    /// # Panics
    ///
    /// On a zero side: an image has none.
    pub fn grid(&self, width: u32, height: u32) -> (u32, u32) {
        assert!(
            width > 0 && height > 0,
            "an image of {width}x{height} pixels"
        );
        let (mut w, mut h) = (u64::from(width), u64::from(height));
        let (max, longest) = (u64::from(self.max_size), w.max(h));
        if longest > max {
            let scale = |side: u64| {
                let (q, r) = ((side * max) / longest, (side * max) % longest);
                let up = 2 * r > longest || (2 * r == longest && q % 2 == 1);
                (q + u64::from(up)).max(1)
            };
            (w, h) = (scale(w), scale(h));
        }
        let cell = u64::from(self.patch_size) * u64::from(self.spatial_merge_size);
        let cells =
            |side: u64| u32::try_from((side - 1) / cell + 1).expect("a side of at most max_size");
        (cells(w), cells(h))
    }
}

/// One setting of `model_settings_builder` that takes a word: the words it takes and the one a
/// prompt carries when the request names none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Setting {
    pub values: Vec<String>,
    pub default: String,
    /// Whether a request may leave the setting unset, and so get `default`.
    pub accepts_none: bool,
}

/// A read `tekken.json`: the `tokenizer.*` keys, and what the file says of its chat format.
#[derive(Clone, Debug)]
pub struct Tekken {
    keys: Vec<(String, Value)>,
    version: String,
    n_special: usize,
    n_vocab: usize,
    eos: u32,
    image: Option<Image>,
    reasoning_effort: Option<Setting>,
    json_schema: bool,
}

fn bad(what: impl Into<String>) -> Error {
    Error::Tekken(what.into())
}

/// `map`'s value at `key`, which `what` names in an error.
fn field<'a>(map: &'a Map<String, Json>, key: &str, what: &str) -> Result<&'a Json, Error> {
    map.get(key)
        .ok_or_else(|| bad(format!("{what} has no {key:?}")))
}

fn object<'a>(v: &'a Json, what: &str) -> Result<&'a Map<String, Json>, Error> {
    v.as_object()
        .ok_or_else(|| bad(format!("{what} is not an object")))
}

fn array<'a>(v: &'a Json, what: &str) -> Result<&'a Vec<Json>, Error> {
    v.as_array()
        .ok_or_else(|| bad(format!("{what} is not an array")))
}

fn string<'a>(v: &'a Json, what: &str) -> Result<&'a str, Error> {
    v.as_str()
        .ok_or_else(|| bad(format!("{what} is not a string")))
}

fn uint(v: &Json, what: &str) -> Result<u64, Error> {
    v.as_u64()
        .ok_or_else(|| bad(format!("{what} is not a non-negative integer")))
}

/// `map`'s keys are among `allowed` and, where `required`, all there: a file with a word this
/// reader does not know says something it cannot honour.
fn keys_of(
    map: &Map<String, Json>,
    required: &[&str],
    optional: &[&str],
    what: &str,
) -> Result<(), Error> {
    for key in map.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(bad(format!("{what} has the unknown key {key:?}")));
        }
    }
    for key in required {
        if !map.contains_key(*key) {
            return Err(bad(format!("{what} has no {key:?}")));
        }
    }
    Ok(())
}

/// The bytes `text` spells in standard base64 with its padding, and nothing else.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let sextet = |c: u8| match c {
        b'A'..=b'Z' => Some(u32::from(c - b'A')),
        b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
        b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    let (quads, _) = bytes.as_chunks::<4>();
    let last = quads.len() - 1;
    let mut out = Vec::with_capacity(quads.len() * 3);
    for (i, quad) in quads.iter().enumerate() {
        let pad = if i == last {
            quad.iter().rev().take_while(|&&c| c == b'=').count()
        } else {
            0
        };
        if pad > 2 {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = n << 6 | sextet(c)?;
        }
        n <<= 6 * pad;
        // The bits the padding leaves unused are zero in a canonical encoding.
        if n & ((1 << (8 * pad)) - 1) != 0 {
            return None;
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Some(out)
}

/// `bytes` in the GPT-2 byte-level alphabet, as a vocabulary string spells them.
fn spell(bytes: &[u8], table: &[u32; 256]) -> String {
    bytes
        .iter()
        .map(|&b| char::from_u32(table[b as usize]).expect("the byte alphabet is scalar values"))
        .collect()
}

impl Tekken {
    /// Reads the bytes of a `tekken.json`.
    ///
    /// # Errors
    ///
    /// [`Error::Tekken`], naming the field: not JSON; a key this reader does not know; a version
    /// or a pattern it does not run; counts that disagree; a rank out of place; a token that is
    /// not base64, not unique, or whose `token_str` is not its bytes' text; a missing byte token;
    /// a special token with no text, repeated, or a missing `<s>` or `</s>`; a setting it cannot
    /// read.
    pub fn read(json: &[u8]) -> Result<Tekken, Error> {
        let root: Json =
            serde_json::from_slice(json).map_err(|e| bad(format!("it is not JSON: {e}")))?;
        let root = object(&root, "the file")?;
        keys_of(
            root,
            &["config", "vocab", "special_tokens"],
            &["image", "model_settings_builder"],
            "the file",
        )?;

        let config = object(field(root, "config", "the file")?, "config")?;
        keys_of(
            config,
            &[
                "pattern",
                "num_vocab_tokens",
                "default_vocab_size",
                "default_num_special_tokens",
                "version",
            ],
            &[],
            "config",
        )?;
        let version = string(&config["version"], "config.version")?;
        if version != VERSION {
            return Err(bad(format!(
                "config.version is {version:?}, and this reader knows {VERSION:?} (the chat \
                 format of every other version is another renderer)"
            )));
        }
        let pattern = string(&config["pattern"], "config.pattern")?;
        let Some(&(_, pre)) = PATTERNS.iter().find(|(p, _)| *p == pattern) else {
            return Err(bad(format!(
                "config.pattern {pattern:?} is none of the {} this reader runs; a regex it does \
                 not spell would cut words the vocabulary was not ranked on",
                PATTERNS.len()
            )));
        };

        let vocab = array(field(root, "vocab", "the file")?, "vocab")?;
        let special = array(field(root, "special_tokens", "the file")?, "special_tokens")?;
        let (n_vocab, n_special) = (vocab.len(), special.len());
        let count = |key: &str| uint(&config[key], &format!("config.{key}"));
        let want_special = count("default_num_special_tokens")?;
        let want_size = count("default_vocab_size")?;
        let want_tokens = count("num_vocab_tokens")?;
        if want_special != n_special as u64 {
            return Err(bad(format!(
                "config.default_num_special_tokens is {want_special} and special_tokens has \
                 {n_special}"
            )));
        }
        // `Tekkenizer` cuts the vocabulary to `default_vocab_size` less the special tokens, so a
        // longer one reads as a shorter model than the file holds.
        if want_size != (n_special + n_vocab) as u64 {
            return Err(bad(format!(
                "config.default_vocab_size is {want_size} and special_tokens ({n_special}) plus \
                 vocab ({n_vocab}) is {}",
                n_special + n_vocab
            )));
        }
        if want_tokens != want_size {
            return Err(bad(format!(
                "config.num_vocab_tokens is {want_tokens} and default_vocab_size {want_size}"
            )));
        }
        if n_special == 0 || n_vocab < 256 {
            return Err(bad(format!(
                "{n_special} special tokens and {n_vocab} vocabulary tokens (the vocabulary \
                 starts with the 256 byte tokens)"
            )));
        }
        if u32::try_from(n_special + n_vocab).is_err() {
            return Err(Error::TooManyTokens(n_special + n_vocab));
        }

        let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(n_vocab);
        for (rank, entry) in vocab.iter().enumerate() {
            let at = format!("vocab[{rank}]");
            let entry = object(entry, &at)?;
            keys_of(entry, &["rank", "token_bytes", "token_str"], &[], &at)?;
            if uint(&entry["rank"], &format!("{at}.rank"))? != rank as u64 {
                return Err(bad(format!(
                    "{at}.rank is {}, and ranks run 0.. in order",
                    entry["rank"]
                )));
            }
            let text = string(&entry["token_bytes"], &format!("{at}.token_bytes"))?;
            let raw = base64_decode(text)
                .ok_or_else(|| bad(format!("{at}.token_bytes {text:?} is not base64")))?;
            match (&entry["token_str"], std::str::from_utf8(&raw)) {
                (Json::Null, Err(_)) => {}
                (Json::String(s), Ok(utf8)) if s == utf8 => {}
                (got, _) => {
                    return Err(bad(format!(
                        "{at}.token_str is {got}, and the bytes of the token are {raw:?} (its \
                         text where they are UTF-8, null where they are not)"
                    )));
                }
            }
            if rank < 256 && raw != [rank as u8] {
                return Err(bad(format!(
                    "{at} is {raw:?}, and the first 256 tokens are the bytes 0..=255 in order"
                )));
            }
            decoded.push(raw);
        }
        let mut rank_of: HashMap<&[u8], u32> = HashMap::with_capacity(n_vocab);
        for (rank, raw) in decoded.iter().enumerate() {
            if rank_of.insert(raw.as_slice(), rank as u32).is_some() {
                return Err(bad(format!("vocab[{rank}] repeats the bytes {raw:?}")));
            }
        }

        let table = byte_to_cpt_table();
        let spelled: Vec<String> = decoded.iter().map(|b| spell(b, &table)).collect();

        let mut texts: Vec<Value> = Vec::with_capacity(n_special + n_vocab);
        let mut types: Vec<Value> = Vec::with_capacity(n_special + n_vocab);
        let mut seen: HashSet<&str> = HashSet::with_capacity(n_special);
        let mut named: HashMap<&str, u32> = HashMap::new();
        for (id, entry) in special.iter().enumerate() {
            let at = format!("special_tokens[{id}]");
            let entry = object(entry, &at)?;
            keys_of(entry, &["rank", "token_str", "is_control"], &[], &at)?;
            if uint(&entry["rank"], &format!("{at}.rank"))? != id as u64 {
                return Err(bad(format!(
                    "{at}.rank is {}, and ranks run 0.. in order",
                    entry["rank"]
                )));
            }
            let text = string(&entry["token_str"], &format!("{at}.token_str"))?;
            if text.is_empty() {
                return Err(bad(format!("{at}.token_str is empty")));
            }
            if !entry["is_control"].is_boolean() {
                return Err(bad(format!("{at}.is_control is not a boolean")));
            }
            if !seen.insert(text) {
                return Err(bad(format!(
                    "{at}.token_str {text:?} repeats an earlier special token"
                )));
            }
            named.insert(text, id as u32);
            texts.push(Value::String(text.to_string()));
            types.push(Value::I32(3));
        }
        for s in &spelled {
            if seen.contains(s.as_str()) {
                return Err(Error::DuplicateToken(s.clone()));
            }
            texts.push(Value::String(s.clone()));
            types.push(Value::I32(1));
        }

        let mut merges: Vec<Value> = Vec::with_capacity(n_vocab * 2);
        for raw in decoded.iter().skip(256) {
            for cut in 1..raw.len() {
                if let (Some(&l), Some(&r)) = (rank_of.get(&raw[..cut]), rank_of.get(&raw[cut..])) {
                    merges.push(Value::String(format!(
                        "{} {}",
                        spelled[l as usize], spelled[r as usize]
                    )));
                }
            }
        }

        let id_of = |name: &str| named.get(name).copied();
        let bos = id_of(BOS).ok_or_else(|| bad(format!("special_tokens has no {BOS:?}")))?;
        let eos = id_of(EOS).ok_or_else(|| bad(format!("special_tokens has no {EOS:?}")))?;
        let mut keys: Vec<(String, Value)> = vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String(pre.into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(texts)),
            ("tokenizer.ggml.token_type".into(), Value::Array(types)),
            ("tokenizer.ggml.merges".into(), Value::Array(merges)),
            ("tokenizer.ggml.bos_token_id".into(), Value::U32(bos)),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
            // The chat template writes the `<s>` itself, and `Tekkenizer.encode` adds none.
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
            (
                "tokenizer.bloomery.eog_token_ids".into(),
                Value::Array(vec![Value::U32(eos)]),
            ),
        ];
        if let Some(id) = id_of(UNK) {
            keys.push(("tokenizer.ggml.unknown_token_id".into(), Value::U32(id)));
        }
        if let Some(id) = id_of(PAD) {
            keys.push(("tokenizer.ggml.padding_token_id".into(), Value::U32(id)));
        }

        let image = root.get("image").map(read_image).transpose()?;
        let (reasoning_effort, json_schema) = match root.get("model_settings_builder") {
            Some(v) => read_settings(v)?,
            None => (None, false),
        };
        Ok(Tekken {
            keys,
            version: version.to_string(),
            n_special,
            n_vocab,
            eos,
            image,
            reasoning_effort,
            json_schema,
        })
    }

    /// Reads the `tekken.json` at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::Tekken`] when the file cannot be read or [`Tekken::read`] refuses it.
    pub fn read_file(path: &Path) -> Result<Tekken, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| bad(format!("{} cannot be read: {e}", path.display())))?;
        Tekken::read(&bytes)
    }

    /// The `tokenizer.*` keys, as a GGUF header holds them.
    pub fn keys(&self) -> &[(String, Value)] {
        &self.keys
    }

    /// `config.version`: always [`VERSION`].
    pub fn version(&self) -> &str {
        &self.version
    }

    /// How many ids are special tokens: ids `0..n_special`, the vocabulary after them.
    pub fn n_special(&self) -> usize {
        self.n_special
    }

    /// The id of `</s>`, the one stop token.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// `image`: how an image becomes tokens, `None` for a file that carries none.
    pub fn image(&self) -> Option<Image> {
        self.image
    }

    /// `model_settings_builder.reasoning_effort`, `None` for a file whose prompts carry none.
    pub fn reasoning_effort(&self) -> Option<&Setting> {
        self.reasoning_effort.as_ref()
    }

    /// Whether `model_settings_builder` takes a `json_schema` (a response format).
    pub fn json_schema(&self) -> bool {
        self.json_schema
    }

    /// The tokenizer these keys load, checked against the file: its vocabulary is the file's
    /// ids, its special tokens are the file's, and its one stop token is `</s>`.
    ///
    /// # Errors
    ///
    /// Any [`Tokenizer::from_keys`] error, and [`Error::Tekken`] where the loaded tokenizer is not
    /// the file's.
    pub fn tokenizer(&self) -> Result<Tokenizer, Error> {
        let tok = Tokenizer::from_keys(&self.keys)?;
        if tok.n_vocab() != self.n_special + self.n_vocab {
            return Err(bad(format!(
                "the tokenizer has {} ids and the file {}",
                tok.n_vocab(),
                self.n_special + self.n_vocab
            )));
        }
        let mut special = tok.special_tokens().to_vec();
        special.sort_unstable();
        if !special.iter().copied().eq(0..self.n_special as u32) {
            return Err(bad(format!(
                "the tokenizer's {} special tokens are not the ids 0..{} of the file",
                special.len(),
                self.n_special
            )));
        }
        if tok.eog() != [self.eos] {
            return Err(bad(format!(
                "the tokenizer stops at {:?} and the file's one stop token is {}",
                tok.eog(),
                self.eos
            )));
        }
        Ok(tok)
    }
}

fn read_image(v: &Json) -> Result<Image, Error> {
    let map = object(v, "image")?;
    keys_of(
        map,
        &["image_patch_size", "max_image_size", "spatial_merge_size"],
        &[],
        "image",
    )?;
    let side = |key: &str| {
        let n = uint(&map[key], &format!("image.{key}"))?;
        u32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| bad(format!("image.{key} is {n}, and must be a positive u32")))
    };
    Ok(Image {
        patch_size: side("image_patch_size")?,
        max_size: side("max_image_size")?,
        spatial_merge_size: side("spatial_merge_size")?,
    })
}

/// `model_settings_builder`: the `reasoning_effort` enum and whether `json_schema` is there. Any
/// other setting is refused: a prompt would carry it and this reader could not name it.
fn read_settings(v: &Json) -> Result<(Option<Setting>, bool), Error> {
    let map = object(v, "model_settings_builder")?;
    keys_of(
        map,
        &[],
        &["reasoning_effort", "json_schema"],
        "model_settings_builder",
    )?;
    let effort = map
        .get("reasoning_effort")
        .map(|v| {
            let at = "model_settings_builder.reasoning_effort";
            let m = object(v, at)?;
            keys_of(m, &["type", "accepts_none", "default", "values"], &[], at)?;
            if string(&m["type"], &format!("{at}.type"))? != "enum" {
                return Err(bad(format!("{at}.type is not \"enum\"")));
            }
            let values = array(&m["values"], &format!("{at}.values"))?
                .iter()
                .map(|v| string(v, &format!("{at}.values[]")).map(str::to_string))
                .collect::<Result<Vec<_>, _>>()?;
            let default = string(&m["default"], &format!("{at}.default"))?.to_string();
            if !values.contains(&default) {
                return Err(bad(format!(
                    "{at}.default {default:?} is not one of {values:?}"
                )));
            }
            let accepts_none = m["accepts_none"]
                .as_bool()
                .ok_or_else(|| bad(format!("{at}.accepts_none is not a boolean")))?;
            Ok(Setting {
                values,
                default,
                accepts_none,
            })
        })
        .transpose()?;
    let schema = map
        .get("json_schema")
        .map(|v| {
            let at = "model_settings_builder.json_schema";
            let m = object(v, at)?;
            keys_of(m, &["type", "accepts_none", "default"], &[], at)?;
            if string(&m["type"], &format!("{at}.type"))? != "json_schema"
                || m["accepts_none"] != Json::Bool(false)
                || !m["default"].is_null()
            {
                return Err(bad(format!(
                    "{at} is not {{type: json_schema, accepts_none: false, default: null}}"
                )));
            }
            Ok(())
        })
        .transpose()?;
    Ok((effort, schema.is_some()))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn b64(bytes: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    /// A file of the 256 byte tokens, `ab`, `bc` and `abc` (ranks 256..259), and the special tokens
    /// `<unk>`, `<s>`, `</s>` and `[X]` (ids 0..4), so `a` is id 101 and `abc` id 262.
    fn mini() -> Json {
        let extra: [&[u8]; 3] = [b"ab", b"bc", b"abc"];
        let vocab: Vec<Json> = (0..=255u8)
            .map(|b| vec![b])
            .chain(extra.iter().map(|b| b.to_vec()))
            .enumerate()
            .map(|(rank, bytes)| {
                json!({
                    "rank": rank,
                    "token_bytes": b64(&bytes),
                    "token_str": String::from_utf8(bytes).ok(),
                })
            })
            .collect();
        let special: Vec<Json> = ["<unk>", "<s>", "</s>", "[X]"]
            .iter()
            .enumerate()
            .map(|(rank, s)| json!({"rank": rank, "token_str": s, "is_control": true}))
            .collect();
        json!({
            "config": {
                "pattern": PATTERNS[0].0,
                "num_vocab_tokens": 263,
                "default_vocab_size": 263,
                "default_num_special_tokens": 4,
                "version": VERSION,
            },
            "vocab": vocab,
            "special_tokens": special,
            "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
            "model_settings_builder": {
                "reasoning_effort": {
                    "type": "enum", "accepts_none": true, "default": "high",
                    "values": ["low", "high", "max"],
                },
                "json_schema": {"type": "json_schema", "accepts_none": false, "default": null},
            },
        })
    }

    fn read(file: &Json) -> Result<Tekken, Error> {
        Tekken::read(&serde_json::to_vec(file).unwrap())
    }

    fn key<'a>(t: &'a Tekken, name: &str) -> &'a Value {
        &t.keys().iter().find(|(k, _)| k == name).unwrap().1
    }

    /// The file's ids are the specials then the ranks, the merges every split of a token into two
    /// tokens in the order of the token's rank, and the loaded tokenizer encodes as that BPE:
    /// `abc` whole (a word that is a token), `bca` as `bc`, `a` (the pair `b c` ranks before
    /// `a bc`), `ab` and `c` apart where the vocabulary lacks `ca`.
    #[test]
    fn a_file_reads_as_keys_and_loads() {
        let t = read(&mini()).unwrap();
        assert_eq!(t.version(), "v15");
        assert_eq!((t.n_special(), t.eos()), (4, 2));
        assert_eq!(
            t.image(),
            Some(Image {
                patch_size: 14,
                max_size: 1540,
                spatial_merge_size: 2
            })
        );
        let effort = t.reasoning_effort().unwrap();
        assert_eq!(effort.values, ["low", "high", "max"]);
        assert_eq!(
            (effort.default.as_str(), effort.accepts_none),
            ("high", true)
        );
        assert!(t.json_schema());
        let Value::Array(merges) = key(&t, "tokenizer.ggml.merges") else {
            panic!("merges are an array");
        };
        let merges: Vec<_> = merges.iter().map(|m| m.as_str().unwrap()).collect();
        assert_eq!(merges, ["a b", "b c", "a bc", "ab c"]);
        assert_eq!(key(&t, "tokenizer.ggml.pre").as_str(), Some("tekken-num3"));

        let tok = t.tokenizer().unwrap();
        assert_eq!(tok.n_vocab(), 263);
        assert_eq!(tok.eog(), [2]);
        for (text, want) in [
            ("a", vec![4 + 97]),
            ("abc", vec![4 + 258]),
            ("bca", vec![4 + 257, 4 + 97]),
            ("ab c", vec![4 + 256, 4 + 32, 4 + 99]),
        ] {
            assert_eq!(tok.encode(text, false, false), want, "{text:?}");
        }
        assert_eq!(tok.decode(&[1, 4 + 258, 2]), "<s>abc</s>");
        // Every special spelling is plain text unless the caller parses specials, as
        // `Tekkenizer.encode` reads text.
        assert_eq!(tok.encode("[X]", false, true), [3]);
        assert_eq!(tok.encode("[X]", false, false).len(), 3);
    }

    fn refused(edit: impl FnOnce(&mut Json), needle: &str) {
        let mut file = mini();
        edit(&mut file);
        let error = read(&file).expect_err(needle).to_string();
        assert!(error.contains(needle), "{needle:?} is not in {error:?}");
    }

    /// Every word the file says that the reader cannot honour is a named error, each its own row,
    /// whose needle is the message of the one check that refuses it (so a check removed from
    /// `Tekken::read` fails its row: derived from the row's shape, not run per check).
    #[test]
    fn a_file_that_says_more_or_other_than_the_reader_runs_is_refused() {
        refused(
            |f| f["extra"] = json!(1),
            "the file has the unknown key \"extra\"",
        );
        refused(
            |f| {
                f.as_object_mut().unwrap().remove("vocab");
            },
            "has no \"vocab\"",
        );
        refused(
            |f| f["config"]["version"] = json!("v13"),
            "config.version is \"v13\"",
        );
        refused(
            |f| f["config"]["pattern"] = json!("\\p{L}+"),
            "config.pattern",
        );
        refused(
            |f| f["config"]["x"] = json!(0),
            "config has the unknown key \"x\"",
        );
        refused(
            |f| f["config"]["default_num_special_tokens"] = json!(5),
            "default_num_special_tokens is 5 and special_tokens has 4",
        );
        refused(
            |f| f["config"]["default_vocab_size"] = json!(300),
            "default_vocab_size is 300",
        );
        refused(
            |f| f["config"]["num_vocab_tokens"] = json!(262),
            "num_vocab_tokens is 262",
        );
        refused(|f| f["vocab"][7]["rank"] = json!(8), "vocab[7].rank is 8");
        refused(
            |f| f["vocab"][3] = json!({"rank": 3, "token_bytes": b64(&[9]), "token_str": "\t"}),
            "the first 256 tokens are the bytes",
        );
        refused(
            |f| f["vocab"][3]["token_bytes"] = json!("!!!!"),
            "is not base64",
        );
        refused(
            |f| {
                f["vocab"][258] =
                    json!({"rank": 258, "token_bytes": b64(b"ab"), "token_str": "ab"});
            },
            "vocab[258] repeats the bytes",
        );
        refused(
            |f| f["vocab"][257]["token_str"] = json!("xx"),
            "vocab[257].token_str is \"xx\"",
        );
        refused(
            |f| f["vocab"][200]["token_str"] = json!("é"),
            "vocab[200].token_str",
        );
        refused(
            |f| f["vocab"][7]["more"] = json!(1),
            "vocab[7] has the unknown key",
        );
        refused(
            |f| f["special_tokens"][1]["rank"] = json!(4),
            "special_tokens[1].rank is 4",
        );
        refused(
            |f| f["special_tokens"][3]["token_str"] = json!("<s>"),
            "repeats an earlier special token",
        );
        refused(
            |f| f["special_tokens"][3]["token_str"] = json!(""),
            "is empty",
        );
        refused(
            |f| f["special_tokens"][3]["is_control"] = json!(1),
            "is_control is not a boolean",
        );
        refused(
            |f| f["special_tokens"][2]["token_str"] = json!("<e>"),
            "has no \"</s>\"",
        );
        // A special token spelled as a vocabulary token's text is one name for two ids.
        refused(
            |f| f["special_tokens"][3]["token_str"] = json!("Ġ"),
            "appears twice",
        );
        refused(
            |f| f["model_settings_builder"]["temperature"] = json!({}),
            "model_settings_builder has the unknown key \"temperature\"",
        );
        refused(
            |f| f["model_settings_builder"]["reasoning_effort"]["default"] = json!("medium"),
            "is not one of",
        );
        refused(
            |f| f["image"]["image_patch_size"] = json!(0),
            "image.image_patch_size is 0",
        );
        assert!(
            Tekken::read(b"{\"config\":")
                .unwrap_err()
                .to_string()
                .contains("it is not JSON")
        );
    }

    /// A file with neither `image` nor `model_settings_builder` reads, with neither setting.
    #[test]
    fn a_file_without_chat_settings_reads_without_them() {
        let mut file = mini();
        let root = file.as_object_mut().unwrap();
        root.remove("image");
        root.remove("model_settings_builder");
        let t = read(&file).unwrap();
        assert_eq!(
            (t.image(), t.reasoning_effort(), t.json_schema()),
            (None, None, false)
        );
    }

    #[test]
    fn base64_is_the_canonical_standard_alphabet() {
        for bytes in [
            &b""[..],
            b"a",
            b"ab",
            b"abc",
            b"\x00\xff\xfe",
            b"\xff\xff\xff\xff",
        ] {
            if bytes.is_empty() {
                assert_eq!(base64_decode(""), None);
            } else {
                assert_eq!(
                    base64_decode(&b64(bytes)).as_deref(),
                    Some(bytes),
                    "{bytes:?}"
                );
            }
        }
        // Unused bits set, a third pad, a short quad and a URL-safe letter are not base64 of bytes.
        for bad in ["QR==", "Q===", "QQ=", "QQ-A", "QQ==QQ=="] {
            assert_eq!(base64_decode(bad), None, "{bad}");
        }
    }
}
