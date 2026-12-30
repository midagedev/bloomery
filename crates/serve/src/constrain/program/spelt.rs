//! A watched call in any tokens that write it: over vocabularies that hold a
//! format's tags as special tokens and cut every other text anywhere, a
//! character's bytes apart among them, a model that writes a valid call is held
//! to nothing, and each value is read under the name the model wrote.

use std::borrow::Cow;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::super::tests::freetext::short::made_as_stepped;
use super::super::tests::widened::{WATCHED, asked, tools_of};
use super::super::tests::{parser, written_call};
use super::super::vocab::SCANS;
use super::super::{Ask, Vocab};
use super::listed::a_row;
use super::tests::Rng;
use super::*;
use crate::dsml::ToolFormat;
use crate::engine::{Decoder, Tokenizer};
use crate::qwenxml::{CALL_CLOSE, CALL_OPEN};
use crate::reasoning::ThinkTags;

/// A vocabulary of the bytes, each a token, and tokens of any others beside them,
/// halves of characters among them, with some tags special: the production
/// vocabulary's decode, and the longest piece at each byte as its encode.
pub(super) struct Cut {
    vocab: crate::vocab::Vocab,
    /// Each id's bytes.
    tokens: Vec<Box<[u8]>>,
    /// The first `specials` ids are special tokens.
    specials: usize,
}

impl Cut {
    /// `tags` special, and `pieces` beside the bytes.
    pub(super) fn new(tags: &[&str], pieces: impl IntoIterator<Item = Vec<u8>>) -> Cut {
        use gguf::Value;

        let mut tokens: Vec<Box<[u8]>> = ["<s>", "</s>", "<think>", "</think>"]
            .iter()
            .chain(tags)
            .map(|t| t.as_bytes().into())
            .collect();
        let specials = tokens.len();
        tokens.extend((0..=u8::MAX).map(|b| Box::from([b])));
        let mut pieces: Vec<Vec<u8>> = pieces.into_iter().filter(|p| p.len() > 1).collect();
        pieces.sort_unstable();
        pieces.dedup();
        pieces.retain(|p| !tokens[..specials].iter().any(|t| **t == **p));
        tokens.extend(pieces.into_iter().map(Vec::into_boxed_slice));
        let alphabet = tokenizer::byte_to_cpt_table();
        let spelt = |bytes: &[u8]| -> String {
            bytes
                .iter()
                .map(|&b| char::from_u32(alphabet[usize::from(b)]).expect("the byte alphabet"))
                .collect()
        };
        let (texts, types): (Vec<_>, Vec<_>) = tokens
            .iter()
            .enumerate()
            .map(|(id, bytes)| {
                let (text, kind) = if id < specials {
                    (String::from_utf8(bytes.to_vec()).expect("a tag"), 3)
                } else {
                    (spelt(bytes), 1)
                };
                (Value::String(text), Value::I32(kind))
            })
            .unzip();
        let keys = [
            ("model", Value::String("gpt2".into())),
            ("pre", Value::String("qwen2".into())),
            ("tokens", Value::Array(texts)),
            ("token_type", Value::Array(types)),
            ("merges", Value::Array(Vec::new())),
            ("bos_token_id", Value::U32(0)),
            ("eos_token_id", Value::U32(1)),
        ]
        .map(|(key, value)| (format!("tokenizer.ggml.{key}"), value));
        let tok = tokenizer::Tokenizer::from_keys(&keys).expect("a vocabulary");
        Cut {
            vocab: crate::vocab::Vocab::new(tok).expect("the vocabulary names an EOS"),
            tokens,
            specials,
        }
    }

    /// The special token `text` begins with.
    fn special(&self, text: &[u8]) -> Option<usize> {
        (0..self.specials).find(|&id| text.starts_with(&self.tokens[id]))
    }

    /// The bytes of `text` before the first special token in it.
    fn plain(&self, text: &[u8]) -> usize {
        (0..text.len())
            .find(|&at| self.special(&text[at..]).is_some())
            .unwrap_or(text.len())
    }

    /// `text` as some tokens that write it: a tag its special token, and before,
    /// between and after them any others, none past one of `stops`.
    fn cut(&self, rng: &mut Rng, text: &str, stops: &[usize]) -> Vec<u32> {
        let text = text.as_bytes();
        let mut out = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let id = self.special(&text[at..]).unwrap_or_else(|| {
                let next = stops.iter().find(|&&stop| stop > at);
                let end = next.map_or(text.len(), |&stop| stop);
                let left = &text[at..end];
                let left = &left[..self.plain(left)];
                let fits: Vec<usize> = (self.specials..self.tokens.len())
                    .filter(|&id| left.starts_with(&self.tokens[id]))
                    .collect();
                fits[rng.below(fits.len())]
            });
            at += self.tokens[id].len();
            out.push(u32::try_from(id).expect("an id"));
        }
        out
    }
}

impl Tokenizer for Cut {
    fn encode(&self, text: &str) -> Vec<u32> {
        let text = text.as_bytes();
        let mut out = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let id = self.special(&text[at..]).unwrap_or_else(|| {
                let left = &text[at..at + self.plain(&text[at..])];
                (self.specials..self.tokens.len())
                    .filter(|&id| left.starts_with(&self.tokens[id]))
                    .max_by_key(|&id| self.tokens[id].len())
                    .expect("each byte is a token")
            });
            at += self.tokens[id].len();
            out.push(u32::try_from(id).expect("an id"));
        }
        out
    }
    fn guard<'a>(&self, _text: &'a str, _mark: &str) -> Cow<'a, str> {
        unreachable!("these tests render no chat prompt")
    }
    fn encode_marked(&self, _text: &str, _mark: &str) -> Vec<u32> {
        unreachable!("these tests render no chat prompt")
    }
    fn decode(&self, ids: &[u32]) -> String {
        self.vocab.decode(ids)
    }
    fn piece_bytes(&self, id: u32) -> Cow<'_, [u8]> {
        self.vocab.piece_bytes(id)
    }
    fn decoder(&self) -> Box<dyn Decoder> {
        self.vocab.decoder()
    }
    fn bos(&self) -> Option<u32> {
        self.vocab.bos()
    }
    fn eos(&self) -> u32 {
        self.vocab.eos()
    }
    fn stops(&self) -> Vec<u32> {
        self.vocab.stops()
    }
    fn add_bos(&self) -> bool {
        false
    }
    fn n_vocab(&self) -> usize {
        self.tokens.len()
    }
    fn is_special(&self, id: u32) -> bool {
        self.vocab.is_special(id)
    }
}

/// The tags of `format` its models' vocabularies hold as special tokens.
pub(super) fn specials(format: ToolFormat) -> Vec<&'static str> {
    match format {
        ToolFormat::QwenXml(_) => vec![CALL_OPEN, CALL_CLOSE],
        _ => format.tags(),
    }
}

/// Whether `format` writes a call's arguments as one JSON object.
fn is_json(format: ToolFormat) -> bool {
    matches!(
        format,
        ToolFormat::Hermes | ToolFormat::Mistral | ToolFormat::Inkling | ToolFormat::ErgoCall
    )
}

/// The byte a text holds where one token may not run from a value into what
/// follows it.
const STOP: char = '\u{1}';

/// A call of `f`, its tools, and the names it gives its arguments.
struct Said {
    tools: Value,
    names: Vec<String>,
    text: String,
    /// The bytes no token of it runs past ([`STOP`]).
    stops: Vec<usize>,
}

/// The names the calls give their arguments, some that begin alike, some of
/// characters a vocabulary cuts, some that part within one.
const NAMES: [&str; 14] = [
    "limit",
    "li",
    "offset",
    "파일",
    "파일명",
    "파이",
    "👍",
    "👎",
    "👍🏽",
    "é",
    "è",
    "a b",
    "名前",
    "名",
];

/// `name` in JSON with every character an escape.
fn escaped(name: &str) -> String {
    name.encode_utf16().map(|u| format!("\\u{u:04x}")).collect()
}

/// A call of `f` with the arguments `args` in `format`'s markup, and the bytes no
/// token of it runs past ([`STOP`]). A name before two of them is written in
/// escapes, where the format writes JSON.
fn written(format: ToolFormat, args: &[(String, String, bool)]) -> (String, Vec<usize>) {
    let args: Vec<(&str, &str, bool)> = args
        .iter()
        .map(|(k, v, text)| (k.as_str(), v.as_str(), *text))
        .collect();
    let mut marked = written_call(format, "f", &args).replace("\\u0001", "\u{1}");
    if matches!(format, ToolFormat::Dsml(_)) && args.is_empty() {
        // The template's own empty line for a call of no parameters.
        marked = marked.replace("\">\n</", "\">\n\n</");
    }
    for name in NAMES {
        let twice = format!("\"{name}{STOP}{STOP}\"");
        marked = marked.replace(&twice, &format!("\"{}{STOP}\"", escaped(name)));
    }
    let (mut text, mut stops) = (String::new(), Vec::new());
    for part in marked.split_inclusive(STOP) {
        text.push_str(part.trim_end_matches(STOP));
        if part.ends_with(STOP) {
            stops.push(text.len());
        }
    }
    (text, stops)
}

/// A random call in `format`'s markup that its tool's schema admits: declared
/// arguments, and others where the tool takes some, in any order.
fn said(rng: &mut Rng, format: ToolFormat) -> Said {
    let mut pool: Vec<&str> = NAMES.to_vec();
    let mut take = |rng: &mut Rng| pool.remove(rng.below(pool.len()));
    let mut properties = Map::new();
    let mut required = Vec::new();
    let mut args: Vec<(String, String, bool)> = Vec::new();
    let others = [json!(true), json!(false), json!({"type": "integer"})][rng.below(3)].clone();
    for _ in 0..rng.below(5) {
        let name = take(rng);
        let (schema, value, text) = match rng.below(5) {
            0 => (json!({"type": "integer"}), format!("20{STOP}"), false),
            1 => (json!({"type": "string"}), "둘, 셋👍".to_owned(), true),
            2 => (
                json!({"type": "string", "enum": ["파일", "파이", "a"]}),
                ["파일", "파이", "a"][rng.below(3)].to_owned(),
                true,
            ),
            3 => (
                json!({"anyOf": [{"type": "integer"}, {"type": "number"}]}),
                format!("2.5{STOP}"),
                false,
            ),
            _ => (json!({"type": "boolean"}), "true".to_owned(), false),
        };
        let free = text && schema.get("enum").is_none();
        properties.insert(name.to_owned(), schema);
        let must = rng.below(2) == 0;
        if must {
            required.push(name);
        }
        if must || rng.below(3) > 0 {
            let value = if free && is_json(format) {
                format!("{value}{STOP}")
            } else {
                value
            };
            // A name in JSON may be written in escapes too.
            let name = if is_json(format) && others != false && rng.below(3) == 0 {
                format!("{name}{STOP}{STOP}")
            } else {
                name.to_owned()
            };
            args.push((name, value, text));
        }
    }
    if others != false {
        for _ in 0..rng.below(4) {
            let name = take(rng);
            let name = if is_json(format) {
                format!("{name}{STOP}")
            } else {
                name.to_owned()
            };
            args.push((name, format!("7{STOP}"), false));
        }
    }
    for i in (1..args.len()).rev() {
        args.swap(i, rng.below(i + 1));
    }
    if format == ToolFormat::ErnieXml {
        args.sort();
    }
    let names = args.iter().map(|a| a.0.replace(STOP, "")).collect();
    let (text, stops) = written(format, &args);
    let parameters = json!({"type": "object", "properties": properties, "required": required,
        "additionalProperties": others});
    Said {
        tools: tools_of(&parameters),
        names,
        text,
        stops,
    }
}

/// A vocabulary of tokens cut at random out of `calls` and out of `format`'s own
/// tags, which are special.
pub(super) fn cut_from(rng: &mut Rng, format: ToolFormat, texts: &[String]) -> Cut {
    let tags = specials(format);
    // DSML's close begins with it, before the special token.
    let mut pieces = vec![b"</".to_vec()];
    for text in texts {
        let text = text.as_bytes();
        for _ in 0..24 {
            let at = rng.below(text.len());
            let end = (at + 2 + rng.below(9)).min(text.len());
            pieces.push(text[at..end].to_vec());
        }
    }
    for tag in &tags {
        let (tag, half) = (tag.as_bytes(), tag.len() / 2);
        pieces.extend([tag[..half].to_vec(), tag[half..].to_vec()]);
    }
    Cut::new(&tags, pieces)
}

/// The places a walk of these tests' calls may stand in at once: their members and
/// a few.
const PLACES: usize = 32;

/// The walk of `c`, a watched call's, once the model has written `ids`; where one
/// of them is not allowed or it stands in more than [`PLACES`], what it had
/// written. `most` is the places it stood in at once.
fn walked(
    tok: &dyn Tokenizer,
    c: &Constraint,
    ids: &[u32],
    most: &mut usize,
) -> Result<(), String> {
    let mut walk = Walk::new(c, false);
    let mut decoder = tok.decoder();
    for (at, &id) in ids.iter().enumerate() {
        let text = decoder.push(id).unwrap_or_default();
        if walk.in_free_text() {
            walk.saw(id, &text).map_err(|e| format!("{e:?}"))?;
            continue;
        }
        if !walk.allows(id) {
            return Err(format!(
                "after {:?} the walk refuses {:?}",
                tok.decode(&ids[..at]),
                String::from_utf8_lossy(&tok.piece_bytes(id))
            ));
        }
        *most = (*most).max(walk.heads.len());
        if *most > PLACES {
            return Err(format!("the walk stands in {most} places"));
        }
        walk.take(id).map_err(|e| format!("{e:?}"))?;
    }
    if walk.in_free_text() {
        Ok(())
    } else {
        Err("the call is not closed".to_owned())
    }
}

/// An object no name of which stands twice.
struct Once;

impl<'de> serde::Deserialize<'de> for Once {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Once, D::Error> {
        struct Members;
        impl<'de> serde::de::Visitor<'de> for Members {
            type Value = Once;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<Once, A::Error> {
                let mut names = std::collections::HashSet::new();
                while let Some((name, _)) = a.next_entry::<String, serde::de::IgnoredAny>()? {
                    if !names.insert(name) {
                        return Err(serde::de::Error::custom("a name stands twice"));
                    }
                }
                Ok(Once)
            }
        }
        d.deserialize_map(Members)
    }
}

/// A call read back: its name and its arguments.
type Call = (String, Map<String, Value>);

/// The names and the arguments of the calls the request's parser reads in `ids`, or
/// its error; where the format writes JSON, that of a name a call holds twice too,
/// which the parser reads as the last.
fn read(
    tok: &dyn Tokenizer,
    format: ToolFormat,
    tools: &Value,
    ids: &[u32],
) -> Result<Vec<Call>, String> {
    let mut m = parser(format, tools);
    let mut decoder = tok.decoder();
    for &id in ids {
        let text = decoder.push(id).unwrap_or_default();
        let len = tok.piece_bytes(id).len();
        let specials: Vec<(usize, usize)> = tok
            .is_special(id)
            .then(|| (text.len() - len, len))
            .into_iter()
            .collect();
        m.try_push(&text, &specials).map_err(|e| e.to_string())?;
    }
    m.try_finish().map_err(|e| e.to_string())?;
    if is_json(format) {
        let text = tok.decode(ids);
        // The arguments' own object, inside the call's or by itself.
        let nth = usize::from(format != ToolFormat::Mistral);
        let (at, _) = text.match_indices('{').nth(nth).expect("the arguments");
        let mut json = serde_json::Deserializer::from_str(&text[at..]);
        <Once as serde::Deserialize>::deserialize(&mut json).map_err(|e| e.to_string())?;
    }
    let calls = m.message().calls.iter().map(|call| {
        let args = serde_json::from_str(&call.arguments).map_err(|e| e.to_string())?;
        Ok((call.name.clone(), args))
    });
    calls.collect()
}

/// Walks over random calls of `format` in a vocabulary cut out of them: of each
/// call one at the start of its forced program, and, where the format is watched,
/// one somewhere inside the call as the model writes it.
pub(super) fn inside(rng: &mut Rng, format: ToolFormat) -> (Arc<dyn Tokenizer>, Vec<Walk>) {
    let calls: Vec<Said> = (0..3).map(|_| said(rng, format)).collect();
    let texts: Vec<String> = calls.iter().map(|c| c.text.clone()).collect();
    let cut = Arc::new(cut_from(rng, format, &texts));
    let tok: Arc<dyn Tokenizer> = Arc::clone(&cut) as Arc<dyn Tokenizer>;
    let vocab = Arc::new(Vocab::read(&*tok));
    let mut walks = Vec::new();
    for call in &calls {
        let mut one = call.tools.clone();
        (one.as_array_mut().expect("tools")).retain(|t| t["function"]["name"] == "f");
        one[0]["function"]["parameters"]["additionalProperties"] = json!(false);
        let forced = asked((&tok, &vocab), format, &one, "required").expect("served");
        walks.push(Walk::new(&forced.constraint.expect("a program"), false));
        if !WATCHED.contains(&format) {
            continue;
        }
        let watched = asked((&tok, &vocab), format, &call.tools, "auto").expect("served");
        let mut walk = Walk::new(&watched.constraint.expect("held"), false);
        let ids = cut.cut(rng, &call.text, &call.stops);
        let mut decoder = tok.decoder();
        let mut left = rng.below(ids.len());
        for &id in &ids {
            let text = decoder.push(id).unwrap_or_default();
            if walk.in_free_text() {
                walk.saw(id, &text).expect("the opener is taken");
            } else if left == 0 {
                break;
            } else {
                assert!(walk.allows(id), "a valid call is taken");
                walk.take(id).expect("an id it allows");
            }
            left = left.saturating_sub(1);
        }
        if !walk.in_free_text() {
            walks.push(walk);
        }
    }
    (tok, walks)
}

/// Whatever tokens a model writes a valid call in, the watch takes each of them:
/// a tag its special token, every other text cut at any byte, a name's too, and a
/// declared name JSON escapes write. The parser then reads each value under the
/// name the model wrote, and the walk stands in no more places than its object
/// has members and a few.
/// Mutants: a name past the first special token held to its own ids; names read
/// by their tokens' texts, a half character each U+FFFD; an escaped name of a
/// declared member that no member takes.
#[test]
fn a_call_is_taken_in_any_tokens_that_write_it() {
    let run = |format: ToolFormat| {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let mut faults = Vec::new();
        for _ in 0..6 {
            let calls: Vec<Said> = (0..12).map(|_| said(&mut rng, format)).collect();
            let texts: Vec<String> = calls.iter().map(|c| c.text.clone()).collect();
            let cut = Arc::new(cut_from(&mut rng, format, &texts));
            let tok: Arc<dyn Tokenizer> = Arc::clone(&cut) as Arc<dyn Tokenizer>;
            let vocab = Arc::new(Vocab::read(&*tok));
            for call in &calls {
                let asked = asked((&tok, &vocab), format, &call.tools, "auto").expect("served");
                let Some(c) = asked.constraint else {
                    panic!("{format:?}: {}: {:?}", call.tools, asked.unheld);
                };
                let mut most = 0;
                for _ in 0..4 {
                    let ids = cut.cut(&mut rng, &call.text, &call.stops);
                    assert_eq!(tok.decode(&ids), call.text);
                    let wrote = match read(&*tok, format, &call.tools, &ids).as_deref() {
                        Ok([(name, args)]) if name == "f" => {
                            args.keys().cloned().collect::<Vec<_>>()
                        }
                        other => panic!("{format:?}: {}: {other:?}", call.text),
                    };
                    assert_eq!(wrote, call.names, "{format:?}: {}", call.text);
                    if let Err(why) = walked(&*tok, &c, &ids, &mut most) {
                        faults.push(format!("{format:?}: {}: {why}", call.text));
                        break;
                    }
                }
            }
        }
        faults
    };
    let faults: Vec<Vec<String>> = std::thread::scope(|s| {
        let runs: Vec<_> = WATCHED.map(|format| s.spawn(move || run(format))).into();
        runs.into_iter()
            .map(|run| run.join().expect("a format's calls"))
            .collect()
    });
    let red: Vec<String> = faults
        .iter()
        .filter(|f| !f.is_empty())
        .map(|f| format!("{} like {}", f.len(), f[0]))
        .collect();
    assert!(red.is_empty(), "faults:\n{}", red.join("\n"));
}

/// A call of `f` in `format`'s markup with any of its `declared` arguments and
/// others, a name again among them, and any values.
fn wild(rng: &mut Rng, format: ToolFormat, declared: &Map<String, Value>) -> String {
    let mut names: Vec<&str> = declared.keys().map(String::as_str).collect();
    names.extend([NAMES[rng.below(NAMES.len())], NAMES[rng.below(NAMES.len())]]);
    let args: Vec<(String, String, bool)> = (0..1 + rng.below(5))
        .map(|_| {
            let name = names[rng.below(names.len())];
            let name = match is_json(format) && rng.below(3) == 0 {
                true => format!("{name}{STOP}{STOP}"),
                false => name.to_owned(),
            };
            let (value, text) = [("20", false), ("true", false), ("파이", true)][rng.below(3)];
            (name, value.to_owned(), text)
        })
        .collect();
    written(format, &args).0
}

/// Whether `value` is one the schemas of [`said`] admit.
fn admits(schema: &Value, value: &Value) -> bool {
    if let Some(all) = schema.get("enum") {
        return all.as_array().expect("options").contains(value);
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("integer") => value.as_f64().is_some_and(|n| n.fract() == 0.0),
        Some("string") => value.is_string(),
        Some("boolean") => value.is_boolean(),
        // `anyOf` an integer or a number, or a schema that is `true`.
        _ => schema.get("anyOf").is_none() || value.is_number(),
    }
}

/// Whatever ids a model picks among those the watch allows, the call it closes is
/// one its tool's schema admits, as the request's parser reads it: every required
/// argument there, no name twice, and each value one of the schema of the name it
/// stands under. The model starts on a call of its tool's names and any values,
/// a name again among them, and picks at random once the watch refuses that.
/// Mutants: an undeclared name that may be a declared one's, or be gathered as the
/// texts of its tokens; an escaped name of a member written already.
#[test]
fn a_call_of_any_allowed_tokens_is_the_tools_own() {
    let run = |format: ToolFormat| {
        let mut rng = Rng(0x6A09_E667_F3BC_C908);
        let (mut closed, mut faults) = (0, Vec::new());
        for _ in 0..40 {
            let call = said(&mut rng, format);
            let tok: Arc<dyn Tokenizer> =
                Arc::new(cut_from(&mut rng, format, std::slice::from_ref(&call.text)));
            let vocab = Arc::new(Vocab::read(&*tok));
            let asked = asked((&tok, &vocab), format, &call.tools, "auto").expect("served");
            let c = asked.constraint.expect("held");
            let mut tools = call.tools.as_array().expect("tools").iter();
            let f = tools.find(|t| t["function"]["name"] == "f");
            let parameters = &f.expect("the tool")["function"]["parameters"];
            let declared = parameters["properties"].as_object().expect("an object");
            let required = parameters["required"].as_array().expect("names");
            let valid = |args: &Map<String, Value>| {
                let others = &parameters["additionalProperties"];
                let mut names = required.iter().map(|name| name.as_str().expect("a name"));
                names.all(|name| args.contains_key(name))
                    && args.iter().all(|(name, value)| match declared.get(name) {
                        Some(schema) => admits(schema, value),
                        None => others != &json!(false) && admits(others, value),
                    })
            };
            for _ in 0..6 {
                let mut walk = Walk::new(&c, false);
                let mut decoder = tok.decoder();
                let mut ids = tok.encode(&call.text);
                let opener = (1..=ids.len()).find(|&n| {
                    let text = decoder.push(ids[n - 1]).unwrap_or_default();
                    walk.saw(ids[n - 1], &text).expect("the opener is taken");
                    !walk.in_free_text()
                });
                ids.truncate(opener.expect("the text opens a call"));
                let wants = wild(&mut rng, format, declared);
                let mut left = wants.as_bytes();
                left = &left[tok.decode(&ids).len()..];
                while !walk.in_free_text() && ids.len() < 300 {
                    let on: Vec<u32> = (0..vocab.n_vocab() as u32)
                        .filter(|&id| !vocab.bytes(id).is_empty())
                        .filter(|&id| left.starts_with(vocab.bytes(id)) && walk.allows(id))
                        .collect();
                    if on.is_empty() {
                        left = b"";
                        ids.push(walk.choose(&a_row(&mut rng, &vocab)).expect("a pick"));
                        continue;
                    }
                    let id = on[rng.below(on.len())];
                    walk.take(id).expect("an id it allows");
                    left = &left[vocab.bytes(id).len()..];
                    ids.push(id);
                }
                if !walk.in_free_text() {
                    continue;
                }
                let text = tok.decode(&ids);
                match read(&*tok, format, &call.tools, &ids) {
                    Err(why) => faults.push(format!("{text}: {why}")),
                    Ok(calls) => {
                        let f = calls.iter().filter(|(name, _)| name == "f");
                        if !calls.is_empty() && f.clone().all(|(_, args)| valid(args)) {
                            closed += f.count();
                        } else {
                            faults.push(format!("{text}: {parameters}"));
                        }
                    }
                }
            }
        }
        (closed, faults)
    };
    let runs: Vec<(usize, Vec<String>)> = std::thread::scope(|s| {
        let runs: Vec<_> = WATCHED.map(|format| s.spawn(move || run(format))).into();
        runs.into_iter()
            .map(|run| run.join().expect("a format's calls"))
            .collect()
    });
    for (format, (closed, faults)) in WATCHED.iter().zip(&runs) {
        println!("{format:?}: {closed} closed, {} faults", faults.len());
    }
    for (format, (closed, faults)) in WATCHED.iter().zip(&runs) {
        assert!(faults.is_empty(), "{format:?}: {}", faults[0]);
        assert!(*closed >= 20, "{format:?}: {closed} calls closed");
    }
}

/// What a server reads of its vocabulary as it starts ([`Vocab::read_for`]) is all that a
/// held call's picks read of it whole: in no format does one over random tools, its rows
/// random, add a string's body or a raw value's automaton, or a state of one.
/// Mutants: `Vocab::read_for` with no undeclared argument, or that reads no automaton's state;
/// `JsonStr::read_all` of the states outside an escape alone.
#[test]
fn a_started_server_has_read_what_a_calls_picks_read() {
    for format in WATCHED {
        let mut rng = Rng(0x3C6E_F372_FE94_F82B);
        let mut late = 0;
        for round in 0..24 {
            let call = said(&mut rng, format);
            let cut = cut_from(&mut rng, format, std::slice::from_ref(&call.text));
            let tok: Arc<dyn Tokenizer> = Arc::new(cut);
            let vocab = Arc::new(Vocab::read(&*tok));
            let started = round % 2 == 0;
            if started {
                Vocab::read_for(&Ask {
                    tok: &*tok,
                    vocab: &vocab,
                    format,
                    think: ThinkTags::THINK,
                });
            }
            let before = SCANS.get();
            let asked = asked((&tok, &vocab), format, &call.tools, "auto").expect("served");
            let c = asked.constraint.expect("held");
            for _ in 0..6 {
                let mut walk = Walk::new(&c, false);
                for id in tok.encode(&call.text) {
                    walk.saw(id, &tok.decode(&[id])).expect("the opener");
                    if !walk.in_free_text() {
                        break;
                    }
                }
                for _ in 0..200 {
                    if walk.in_free_text() {
                        break;
                    }
                    walk.choose(&a_row(&mut rng, &vocab)).expect("a pick");
                }
            }
            let read = SCANS.get() - before;
            if started {
                assert_eq!(read, 0, "{format:?} {round}");
            }
            late += read;
        }
        // Mistral's strings are plain ones, read with the vocabulary.
        let tagged = !matches!(format, ToolFormat::Mistral);
        assert_eq!(late > 24, tagged, "{format:?}: {late} reads with no start");
    }
}

/// A held call has the same ids on every engine: over random tools, calls and vocabularies
/// the ids a request's passes keep, whatever their draft misses, and its steps take, are
/// the walk's picks from whole rows one at a time. The model writes a call the tools
/// admit in any tokens, or one the program must overrule.
/// Mutants: `Gen::new` arming a watch's jump; `Walk::choose_top` taking an argmax for
/// an id the program fixes otherwise; a step whose pick of a fixed id reads the row the
/// step did not.
#[test]
fn a_held_call_has_the_same_ids_on_every_engine() {
    let run = |format: ToolFormat| {
        let mut rng = Rng(0xA54F_F53A_5F1D_36F1);
        let mut parted = 0;
        for round in 0..12 {
            let call = said(&mut rng, format);
            let cut = Arc::new(cut_from(&mut rng, format, std::slice::from_ref(&call.text)));
            let tok: Arc<dyn Tokenizer> = Arc::clone(&cut) as Arc<dyn Tokenizer>;
            let vocab = Arc::new(Vocab::read(&*tok));
            let asked = asked((&tok, &vocab), format, &call.tools, "auto").expect("served");
            let c = asked.constraint.expect("held");
            let tools = call.tools.as_array().expect("tools");
            let f = tools.iter().find(|t| t["function"]["name"] == "f");
            let properties = &f.expect("the tool")["function"]["parameters"]["properties"];
            let declared = properties.as_object().expect("an object");
            let other = wild(&mut rng, format, declared);
            for (text, stops) in [(&call.text, &call.stops), (&other, &Vec::new())] {
                let ids = cut.cut(&mut rng, text, stops);
                let limit = 8 + rng.below(ids.len() + 24);
                let what = format!("{format:?} {round}: {text:?}");
                parted += made_as_stepped(&tok, ids, &c, limit, &what);
            }
        }
        parted
    };
    let parted: Vec<usize> = std::thread::scope(|s| {
        let runs: Vec<_> = WATCHED.map(|format| s.spawn(move || run(format))).into();
        runs.into_iter()
            .map(|run| run.join().expect("a format's calls"))
            .collect()
    });
    for (format, parted) in WATCHED.iter().zip(&parted) {
        println!("{format:?}: {parted} of 48 answers not in the program's own ids");
    }
    // Where the tags are special tokens there is little text to spell otherwise.
    assert!(parted.iter().sum::<usize>() > 250, "{parted:?}");
}

/// A name is its bytes, whichever tokens cut its characters: two that share the
/// first half of one are two names, one written twice is refused, a declared one is
/// no undeclared one too, and a call of many costs a place each.
/// Mutant: a name gathered as the texts of its tokens, a half character each
/// U+FFFD, refuses the second name, takes the declared one twice and doubles the
/// places at each name.
#[test]
fn a_name_is_its_bytes_however_it_is_cut() {
    let many: Vec<String> = (1..=12).map(|n| "👎".repeat(n)).collect();
    let mut properties: Map<String, Value> = many
        .iter()
        .map(|name| (name.clone(), json!({"type": "integer"})))
        .collect();
    properties.insert("파일".to_owned(), json!({"type": "integer"}));
    let counts = json!({"type": "object", "properties": properties, "required": ["파일"],
        "additionalProperties": {"type": "integer"}});
    let mut every = vec![("파일", "3")];
    every.extend(many.iter().map(|name| (name.as_str(), "1")));
    let calls: [(&[(&str, &str)], bool); 5] = [
        (&[("👍", "1"), ("👏", "2"), ("파일", "3")], true),
        (&[("👍", "1"), ("👍", "2"), ("파일", "3")], false),
        (&[("파일", "1"), ("파일", "3")], false),
        (&[("👍", "1")], false),
        (&every, true),
    ];
    let mut faults = Vec::new();
    for format in WATCHED {
        let cut = Cut::new(&specials(format), [b"</".to_vec()]);
        let tok: Arc<dyn Tokenizer> = Arc::new(cut);
        let vocab = Arc::new(Vocab::read(&*tok));
        let c = asked((&tok, &vocab), format, &tools_of(&counts), "auto")
            .expect("served")
            .constraint
            .expect("held");
        for (args, valid) in calls {
            let mut args: Vec<_> = args.iter().map(|&(k, v)| (k, v, false)).collect();
            if format == ToolFormat::ErnieXml {
                args.sort_unstable();
            }
            let text = written_call(format, "f", &args);
            let taken = walked(&*tok, &c, &tok.encode(&text), &mut 0);
            if taken.is_ok() != valid {
                faults.push(format!("{format:?}: {text}: {taken:?}"));
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
