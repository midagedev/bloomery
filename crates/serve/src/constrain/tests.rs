//! The step arm against scripted rows: a request's fields to a program, the
//! program's pick at every token, and each format's inverse read back by its
//! own scanner.

use std::io;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};

use super::program::{self, Env};
use super::{Ask, Constraint, Fit, Part, Refusal, Vocab, Walk};
use crate::api::logprobs::Ask as Probs;
use crate::callstream::CallPiece;
use crate::dsml::{ChatParser, DSML, DsmlScan, MarkupError, Spelling, ToolFormat, Tools};
use crate::engine::{Decoder, Drafted, Engine, EngineError, Sampler, SamplingParams, Tokenizer};
use crate::ergocall::ErgoScan;
use crate::erniexml::ErnieScan;
use crate::genloop::{
    Event, GenError, GenParams, Outcome, Slot, StopKind, Timings, generate, generate_in_quanta,
};
use crate::glmxml::{ArgTypes, KvScan, KvSpelling};
use crate::hermes::HermesScan;
use crate::mistral::MistralScan;
use crate::mock::SPECIALS;
use crate::qwenxml::{CALL_CLOSE, CALL_OPEN, Framing, ParamKinds, QwenScan};
use crate::reasoning::{ReasoningFormat, ThinkEntry, ThinkSplit, ThinkTags};
use crate::sampling;

pub(crate) mod freetext;
mod kept;
mod limits;
mod orders;
mod sets;
pub(crate) mod widened;

/// The key/value markup in each spelling.
const GLM: ToolFormat = ToolFormat::KvMarkup(KvSpelling::Glm);
const LINES: ToolFormat = ToolFormat::KvMarkup(KvSpelling::GlmLines);
const SOLAR: ToolFormat = ToolFormat::KvMarkup(KvSpelling::Solar);
const HY4: ToolFormat = ToolFormat::KvMarkup(KvSpelling::Hy4);
const HY41: ToolFormat = ToolFormat::KvMarkup(KvSpelling::Hy41);

/// Hy4-flash's markup under the Hy4.1-flash checkpoint's suffix.
fn hy41(text: &str) -> String {
    text.replace(":6124c78e", ":opensource")
}
/// Qwen3-Coder's markup in each framing of a value.
const QWEN: ToolFormat = ToolFormat::QwenXml(Framing::Lines);
const QWEN_CODER: ToolFormat = ToolFormat::QwenXml(Framing::Coder);
const QWEN_COMPACT: ToolFormat = ToolFormat::QwenXml(Framing::Compact);

const CALL_SPECIALS: [&str; 4] = [
    CALL_OPEN,
    CALL_CLOSE,
    "<|tool_call:start|>",
    "<|tool_call:end|>",
];

/// Special tokens that spell only the start of a tag.
const PREFIX_SPECIALS: [&str; 4] = ["<tool", "<|too", "<th", "</th"];

/// The call tags and their prefixes, each one special piece.
const TAG_PIECES: [&str; 8] = [
    CALL_SPECIALS[0],
    CALL_SPECIALS[1],
    CALL_SPECIALS[2],
    CALL_SPECIALS[3],
    PREFIX_SPECIALS[0],
    PREFIX_SPECIALS[1],
    PREFIX_SPECIALS[2],
    PREFIX_SPECIALS[3],
];

/// The mock's ids: its specials, then a byte each, then these pieces.
const BYTES: u32 = SPECIALS.len() as u32;
const PIECES: u32 = BYTES + 256;

/// The mock's vocabulary with merged pieces on top: special tokens split
/// first, then ordinary pieces take the longest match, so `",` is one id.
pub(super) struct PieceTok(pub(super) &'static [&'static str]);

impl PieceTok {
    fn bytes_of(&self, id: u32) -> Vec<u8> {
        match id {
            i if i < BYTES => SPECIALS[i as usize].as_bytes().to_vec(),
            i if i < PIECES => vec![u8::try_from(i - BYTES).expect("a byte")],
            i => self.0[(i - PIECES) as usize].as_bytes().to_vec(),
        }
    }

    fn piece(&self, text: &str) -> u32 {
        PIECES + u32::try_from(self.0.iter().position(|p| *p == text).expect("a piece")).unwrap()
    }
}

/// A stop id besides the end of sequence, as a piece.
pub(super) const STOP_PIECE: &str = "[END]";

/// A [`PieceTok`] shared with the tests that name its ids.
pub(super) struct Pieces(pub(super) Arc<PieceTok>);

impl Tokenizer for Pieces {
    fn encode(&self, text: &str) -> Vec<u32> {
        let b = text.as_bytes();
        let tokens: Vec<_> = SPECIALS
            .iter()
            .enumerate()
            .map(|(k, s)| (k as u32, *s))
            .chain(
                self.0
                    .0
                    .iter()
                    .enumerate()
                    .map(|(k, s)| (PIECES + k as u32, *s)),
            )
            .collect();
        let specials: Vec<_> = tokens
            .iter()
            .copied()
            .filter(|&(id, _)| self.is_special(id))
            .collect();
        // Canonical encoding splits specials before matching ordinary pieces.
        let boundaries: Vec<_> = (0..b.len())
            .filter(|&at| {
                specials
                    .iter()
                    .any(|(_, s)| b[at..].starts_with(s.as_bytes()))
            })
            .collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let boundary = boundaries
                .get(boundaries.partition_point(|&at| at < i))
                .copied()
                .unwrap_or(b.len());
            let candidates = if boundary == i { &specials } else { &tokens };
            let end = if boundary == i { b.len() } else { boundary };
            let best = candidates
                .iter()
                .copied()
                .filter(|(_, s)| b[i..end].starts_with(s.as_bytes()))
                .max_by_key(|(_, s)| s.len());
            match best {
                Some((id, s)) => {
                    out.push(id);
                    i += s.len();
                }
                None => {
                    out.push(BYTES + u32::from(b[i]));
                    i += 1;
                }
            }
        }
        out
    }
    fn guard<'a>(&self, _text: &'a str, _mark: &str) -> std::borrow::Cow<'a, str> {
        unreachable!("the constrain tests render no chat prompt")
    }
    fn encode_marked(&self, _text: &str, _mark: &str) -> Vec<u32> {
        unreachable!("the constrain tests render no chat prompt")
    }
    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.0.bytes_of(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn piece_bytes(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
        self.0.bytes_of(id).into()
    }
    /// The production decoder over a vocabulary of these pieces: a byte id is its
    /// `<0xNN>` BYTE token, every other id a CONTROL token that renders its text, so
    /// the UTF-8 rule under test is `crate::vocab`'s.
    fn decoder(&self) -> Box<dyn Decoder> {
        use gguf::Value;

        let (tokens, types): (Vec<_>, Vec<_>) = (0..self.n_vocab())
            .map(|i| {
                let id = u32::try_from(i).expect("an id");
                let (text, kind) = if (BYTES..PIECES).contains(&id) {
                    (format!("<0x{:02X}>", id - BYTES), 6)
                } else {
                    (
                        String::from_utf8(self.0.bytes_of(id)).expect("a text piece"),
                        3,
                    )
                };
                (Value::String(text), Value::I32(kind))
            })
            .unzip();
        let keys = [
            ("model", Value::String("gpt2".into())),
            ("pre", Value::String("qwen2".into())),
            ("tokens", Value::Array(tokens)),
            ("token_type", Value::Array(types)),
            ("merges", Value::Array(Vec::new())),
            ("bos_token_id", Value::U32(0)),
            ("eos_token_id", Value::U32(1)),
        ]
        .map(|(key, value)| (format!("tokenizer.ggml.{key}"), value));
        let tok = tokenizer::Tokenizer::from_keys(&keys).expect("unique byte and literal pieces");
        crate::vocab::Vocab::new(tok)
            .expect("the vocabulary names an EOS")
            .decoder()
    }
    fn bos(&self) -> Option<u32> {
        Some(0)
    }
    fn eos(&self) -> u32 {
        1
    }
    fn stops(&self) -> Vec<u32> {
        let piece = self.0.0.iter().position(|p| *p == STOP_PIECE);
        let extra = piece.map(|k| PIECES + u32::try_from(k).expect("a piece"));
        [self.eos()].into_iter().chain(extra).collect()
    }
    fn add_bos(&self) -> bool {
        false
    }
    fn n_vocab(&self) -> usize {
        PIECES as usize + self.0.0.len()
    }
    /// The mock's specials, and the pieces that are call tags or their
    /// prefixes.
    fn is_special(&self, id: u32) -> bool {
        id < BYTES
            || TAG_PIECES
                .map(str::as_bytes)
                .contains(&&*self.0.bytes_of(id))
            || self.0.bytes_of(id) == DSML.as_bytes()
    }
}

fn bytes_tok() -> Arc<dyn Tokenizer> {
    Arc::new(Pieces(Arc::new(PieceTok(&[]))))
}

/// The bytes' vocabulary with [`STOP_PIECE`] a second stop id.
fn stop_tok() -> Arc<dyn Tokenizer> {
    Arc::new(Pieces(Arc::new(PieceTok(&[STOP_PIECE]))))
}

/// The row at step `k` of an engine that favours `want[k]` (the end of
/// generation once `want` is spent) over a fixed pseudo-random floor, and the
/// id it favours, which is the row's argmax.
fn row(tok: &dyn Tokenizer, want: &[u32], k: usize) -> (Vec<f32>, u32) {
    let mut row: Vec<f32> = (0..tok.n_vocab())
        .map(|i| ((i * 37 + k * 11) % 17) as f32 * 0.1)
        .collect();
    let id = want.get(k).copied().unwrap_or_else(|| tok.eos());
    row[id as usize] = 10.0;
    (row, id)
}

/// An engine whose row at its `k`-th step is [`row`]'s. `read` holds, for
/// each step, whether the caller asked for its row.
struct Rows {
    tok: Arc<dyn Tokenizer>,
    want: Vec<u32>,
    k: usize,
    read: Arc<Mutex<Vec<bool>>>,
}

impl Engine for Rows {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, _ids: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }
    fn next(&mut self, _last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.read.lock().expect("the log").push(out.is_some());
        let (logits, best) = row(&*self.tok, &self.want, self.k);
        self.k += 1;
        if let Some(out) = out {
            out.copy_from_slice(&logits);
        }
        Ok(best)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.k = 0;
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        4096
    }
    fn describe(&self) -> String {
        "rows".to_owned()
    }
}

fn params(constraint: Option<Constraint>, think: ThinkEntry) -> GenParams {
    GenParams {
        n_predict: 400,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        stop: Vec::new(),
        ignore_eos: false,
        stream: false,
        timings_per_token: false,
        return_progress: false,
        include_usage: false,
        cache_prompt: true,
        cache_key: None,
        reasoning_budget: None,
        reasoning_loop: false,
        think_entry: think,
        think: ThinkTags::THINK,
        think_split: None,
        logprobs: None,
        constraint,
        unheld: None,
        logit_bias: Vec::new(),
        script: None,
    }
}

/// One generation of `p` over rows that favour `want`, with whether each
/// step's row was asked for.
fn run_read(tok: &Arc<dyn Tokenizer>, p: &GenParams, want: &[u32]) -> (Outcome, Vec<bool>) {
    let read = Arc::new(Mutex::new(Vec::new()));
    // The rows follow the engine's step count, which is the step arm's.
    let mut slot = Slot::new(Box::new(Rows {
        tok: Arc::clone(tok),
        want: want.to_vec(),
        k: 0,
        read: Arc::clone(&read),
    }))
    .schema_jump(false);
    let o = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode("hi"),
        p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a generation");
    let read = read.lock().expect("the log").clone();
    (o, read)
}

/// One generation over rows that favour `want`.
fn run(
    tok: &Arc<dyn Tokenizer>,
    constraint: Option<Constraint>,
    think: ThinkEntry,
    want: &[u32],
) -> Outcome {
    run_read(tok, &params(constraint, think), want).0
}

/// The program `o`'s fields ask for, `None` where it is served without one.
pub(super) fn request(
    o: &Map<String, Value>,
    ask: &Ask<'_>,
) -> Result<Option<Constraint>, Refusal> {
    super::request(o, ask).map(|asked| asked.constraint)
}

fn build(
    tok: &Arc<dyn Tokenizer>,
    format: ToolFormat,
    body: &Value,
) -> Result<Constraint, Refusal> {
    let vocab = Arc::new(Vocab::read(&**tok));
    request(
        body.as_object().expect("a body"),
        &Ask {
            tok: &**tok,
            vocab: &vocab,
            format,
            think: ThinkTags::THINK,
        },
    )
    .map(|c| c.expect("the body asks for a constraint"))
}

fn schema_body(schema: &Value) -> Value {
    json!({"response_format": {"type": "json_schema",
        "json_schema": {"name": "x", "strict": true, "schema": schema}}})
}

fn ids(tok: &Arc<dyn Tokenizer>, text: &str) -> Vec<u32> {
    tok.encode(text)
}

fn with_eos(tok: &Arc<dyn Tokenizer>, mut v: Vec<u32>) -> Vec<u32> {
    v.push(tok.eos());
    v
}

fn weather_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "day": {"type": "integer", "enum": [1, 2, 3]},
            "ok": {"type": "boolean"},
            "kind": {"const": "weather"},
            "note": {"type": "string", "maxLength": 8}
        },
        "required": ["unit", "day", "ok", "kind", "note"],
        "additionalProperties": false
    })
}

const WEATHER: &str =
    r#"{"unit": "celsius", "day": 2, "ok": true, "kind": "weather", "note": "hi"}"#;

/// Where greedy already obeys the schema, the step arm is plain greedy: the
/// same ids, the same text, the same stop.
#[test]
fn the_step_arm_is_greedy_where_greedy_obeys() {
    let tok = bytes_tok();
    let want = ids(&tok, WEATHER);
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let plain = run(&tok, None, ThinkEntry::Closed, &want);
    let stepped = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert_eq!(plain.tokens, with_eos(&tok, want));
    assert_eq!(stepped.tokens, plain.tokens);
    assert_eq!(stepped.content, WEATHER);
    assert_eq!(stepped.stop, StopKind::Eos);
}

/// Where greedy does not obey, the mask does: rows that favour one wrong
/// letter everywhere still give a document the schema accepts, the free
/// string cut at its `maxLength`.
#[test]
fn the_mask_holds_when_greedy_does_not() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let wrong = vec![BYTES + u32::from(b'Z'); 200];
    let plain = run(&tok, None, ThinkEntry::Closed, &wrong);
    assert!(serde_json::from_str::<Value>(&plain.content).is_err());
    let o = run(&tok, Some(c), ThinkEntry::Closed, &wrong);
    let v: Value =
        serde_json::from_str(&o.content).unwrap_or_else(|e| panic!("{e}: {}", o.content));
    assert!(["celsius", "fahrenheit"].contains(&v["unit"].as_str().expect("unit")));
    assert!([1, 2, 3].contains(&v["day"].as_i64().expect("day")));
    assert!(v["ok"].is_boolean());
    assert_eq!(v["kind"], "weather");
    assert_eq!(v["note"], "ZZZZZZZZ");
    assert_eq!(o.stop, StopKind::Eos);
}

/// A `logit_bias` is added to the row before the mask: it reorders the ids
/// the program allows and lets in no other. +20 on `f` turns both of its
/// choices (`fahrenheit`, `false`), +100 on `Z` fills the free string alone,
/// and the document still follows the schema.
#[test]
fn a_bias_reorders_the_allowed_ids_and_lets_in_none() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let mut slot = Slot::new(Box::new(Rows {
        tok: Arc::clone(&tok),
        want: ids(&tok, WEATHER),
        k: 0,
        read: Arc::new(Mutex::new(Vec::new())),
    }))
    .schema_jump(false);
    let mut p = params(Some(c), ThinkEntry::Closed);
    p.logit_bias = vec![
        (BYTES + u32::from(b'Z'), 100.0),
        (BYTES + u32::from(b'f'), 20.0),
    ];
    let o = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode("hi"),
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a generation");
    let v: Value =
        serde_json::from_str(&o.content).unwrap_or_else(|e| panic!("{e}: {}", o.content));
    assert_eq!(v["unit"], "fahrenheit", "{v}");
    assert_eq!(v["ok"], false, "{v}");
    assert!([1, 2, 3].contains(&v["day"].as_i64().expect("day")), "{v}");
    assert_eq!(v["kind"], "weather", "{v}");
    assert_eq!(v["note"], "ZZZZZZZZ", "{v}");
    assert_eq!(o.stop, StopKind::Eos);
}

/// [`Rows`] drafting every request that reads its rows: a pass proposes
/// [`DRAFTED`] ids after `last`, each the favoured id of its row but every
/// third one, verifies them on the rows [`Rows`]'s steps would write there,
/// keeps the rows through the first draw that is not the proposal's and
/// takes the rest back.
struct Drafts {
    rows: Rows,
    proposals: usize,
    passes: Arc<Mutex<usize>>,
}

const DRAFTED: usize = 3;

impl Engine for Drafts {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.rows.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.rows.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.rows.next(last, out)
    }
    fn advance_rows(&self) -> usize {
        DRAFTED + 1
    }
    fn drafts_sampled(&self) -> bool {
        true
    }
    fn advance_sampled(
        &mut self,
        last: u32,
        mut history: Vec<u32>,
        mut sampler: crate::engine::Sampler,
        _best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (
        Result<crate::engine::Drafted, EngineError>,
        Vec<u32>,
        crate::engine::Sampler,
    ) {
        *self.passes.lock().expect("the passes") += 1;
        let (k, n) = (self.rows.k, self.rows.tok.n_vocab());
        let vocab = u32::try_from(n).expect("a vocabulary fits u32");
        let mut rows = vec![0.0f32; (DRAFTED + 1) * n];
        let mut draft = Vec::with_capacity(DRAFTED);
        for (i, row) in rows.chunks_exact_mut(n).enumerate() {
            let argmax = match self.rows.next(last, Some(row)) {
                Ok(g) => g,
                Err(e) => return (Err(e), history, sampler),
            };
            if i < DRAFTED {
                self.proposals += 1;
                draft.push(if self.proposals.is_multiple_of(3) {
                    (argmax + 1) % vocab
                } else {
                    argmax
                });
            }
        }
        let from = history.len();
        for (i, row) in rows.chunks_exact(n).enumerate() {
            let id = sampler.sample_whole(row, &history);
            history.push(id);
            out.push(id);
            if sampler.ends_pass() || draft.get(i) != Some(&id) {
                break;
            }
        }
        history.truncate(from);
        self.rows.k = k + out.len();
        let d = crate::engine::Drafted {
            proposed: DRAFTED,
            accepted: out.len() - 1,
        };
        (Ok(d), history, sampler)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.rows.reset()
    }
    fn ctx_max(&self) -> usize {
        self.rows.ctx_max()
    }
    fn describe(&self) -> String {
        "drafted rows".to_owned()
    }
}

/// A program's request drafts on an engine that drafts the requests that
/// read their rows, and takes the steps' ids, text and values on either arm:
/// greedy where greedy obeys and where only the mask does, sampled, and
/// asking for probabilities. Each kept id is the program's pick from its own
/// verified row, so the walk moves through the kept ids alone.
#[test]
fn a_drafted_walk_takes_the_steps_ids() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let rows = |want: &[u32]| Rows {
        tok: Arc::clone(&tok),
        want: want.to_vec(),
        k: 0,
        read: Arc::new(Mutex::new(Vec::new())),
    };
    let generated = |engine: Box<dyn Engine>, jump: bool, p: &GenParams| {
        let mut slot = Slot::new(engine).schema_jump(jump);
        generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("a generation")
    };
    let mut passed = 0;
    for want in [ids(&tok, WEATHER), vec![BYTES + u32::from(b'Z'); 200]] {
        for jump in [false, true] {
            for (temperature, asks) in [(0.0, false), (0.8, false), (0.0, true)] {
                let mut p = params(Some(c.clone()), ThinkEntry::Closed);
                p.sampling.temperature = temperature;
                p.sampling.seed = 9;
                let probs = |p: &mut GenParams| {
                    let ask = asks.then(|| Probs::new(2, tok.n_vocab()));
                    p.logprobs.clone_from(&ask);
                    ask
                };
                let what = format!("jump {jump}, T {temperature}, asks {asks}");
                let stepped_ask = probs(&mut p);
                let stepped = generated(Box::new(rows(&want)), jump, &p);
                let drafted_ask = probs(&mut p);
                let n = Arc::new(Mutex::new(0));
                let drafts = Drafts {
                    rows: rows(&want),
                    proposals: 0,
                    passes: Arc::clone(&n),
                };
                let drafted = generated(Box::new(drafts), jump, &p);
                assert_eq!(drafted.tokens, stepped.tokens, "{what}");
                assert_eq!(drafted.content, stepped.content, "{what}");
                assert_eq!(
                    drafted_ask.map(|a| a.whole(&*tok)),
                    stepped_ask.map(|a| a.whole(&*tok)),
                    "{what}"
                );
                serde_json::from_str::<Value>(&drafted.content)
                    .unwrap_or_else(|e| panic!("{what}: {e}: {}", drafted.content));
                passed += *n.lock().expect("the passes");
            }
        }
    }
    assert!(passed > 0, "no constrained request passed");
}

/// The subset past objects and scalars: an integer, an array of a `$ref`'s
/// strings, an `anyOf` of a number and null, an array of integers.
fn wide_schema() -> Value {
    json!({
        "$defs": {"tag": {"type": "string", "maxLength": 4}},
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "xs": {"type": "array", "items": {"$ref": "#/$defs/tag"}},
            "o": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "e": {"type": "array", "items": {"type": "integer"}}
        },
        "required": ["n", "xs", "o", "e"]
    })
}

/// Whether `text` is a document of [`wide_schema`].
fn wide_valid(text: &str) {
    let v: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
    let keys: Vec<&str> = v
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, ["n", "xs", "o", "e"], "{text}");
    assert!(v["n"].is_i64(), "{text}");
    for x in v["xs"].as_array().expect("xs") {
        assert!(x.as_str().expect("a tag").chars().count() <= 4, "{text}");
    }
    assert!(v["o"].is_number() || v["o"].is_null(), "{text}");
    assert!(
        v["e"].as_array().expect("e").iter().all(Value::is_i64),
        "{text}"
    );
}

/// The wider subset (integers, numbers, arrays, `$ref`, `anyOf`, null) and
/// `json_object` are greedy where greedy obeys, the documents' ids taken as
/// they are, but for an empty reply object, which `json_object` does not
/// write; where greedy does not obey the mask holds; a free string in an array ends
/// on a token that takes the text after it (`", "` and `"]`); and a
/// `json_object` value's first characters are tokenised with the `: ` before
/// them (` "`), as the document's own ids have them.
#[test]
fn the_wider_subset_and_json_object_are_greedy_where_greedy_obeys() {
    let tok = bytes_tok();
    // PIN(2026-10-29): arrays, anyOf, refs and free numbers replace subset refusals.
    let wide = build(&tok, ToolFormat::Hermes, &schema_body(&wide_schema())).expect("served");
    let object = json!({"response_format": {"type": "json_object"}});
    let any = build(&tok, ToolFormat::Hermes, &object).expect("served");
    for (c, doc) in [
        (
            &wide,
            r#"{"n": -12, "xs": ["ab", "c"], "o": 2.5e-3, "e": [0, 7]}"#,
        ),
        (&wide, r#"{"n": 0, "xs": [], "o": null, "e": []}"#),
        (
            &any,
            r#"{"a": [1, {"b": null}, []], "c": "x", "d": {}, "e": -0.5E+2, "f": [true, false]}"#,
        ),
    ] {
        let want = ids(&tok, doc);
        let o = run(&tok, Some(c.clone()), ThinkEntry::Closed, &want);
        assert_eq!(o.tokens, with_eos(&tok, want), "{doc}");
        assert_eq!(o.content, doc);
    }
    let empty = run(
        &tok,
        Some(any.clone()),
        ThinkEntry::Closed,
        &ids(&tok, "{}"),
    );
    assert!(empty.content.starts_with("{\""), "{}", empty.content);
    let wrong = vec![BYTES + u32::from(b'Z'); 400];
    wide_valid(&run(&tok, Some(wide), ThinkEntry::Closed, &wrong).content);
    let quotes = vec![BYTES + u32::from(b'"'); 400];
    let o = run(&tok, Some(any), ThinkEntry::Closed, &quotes);
    assert!(
        serde_json::from_str::<Value>(&o.content).is_ok_and(|v| v.is_object()),
        "{}",
        o.content
    );
    let pieces = Arc::new(PieceTok(&["[\"", "\", \"", "\"]", " \""]));
    let want = vec![
        pieces.piece("[\""),
        BYTES + u32::from(b'a'),
        pieces.piece("\", \""),
        BYTES + u32::from(b'b'),
        pieces.piece("\"]"),
    ];
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(pieces));
    let list = json!({"type": "array", "items": {"type": "string"}});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&list)).expect("served");
    let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert_eq!(o.tokens, with_eos(&tok, want));
    assert_eq!(o.content, r#"["a", "b"]"#);
    let c = build(&tok, ToolFormat::Hermes, &object).expect("served");
    let doc = r#"{"a": "b", "c": [1, "d"]}"#;
    let want = ids(&tok, doc);
    let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert_eq!(o.tokens, with_eos(&tok, want));
    assert_eq!(o.content, doc);
}

/// Rows that favour these bytes in turn, of which a number's end is one now
/// and then.
fn cycling(bytes: &[u8], n: usize) -> Vec<u32> {
    bytes
        .iter()
        .cycle()
        .take(n)
        .map(|&b| BYTES + u32::from(b))
        .collect()
}

/// A request that samples, or penalizes at temperature 0, draws among the ids
/// the program allows: rows that favour letters the schema mostly refuses
/// still give documents of the schema, and the draws differ by seed.
#[test]
fn a_sampled_request_draws_inside_the_mask() {
    let tok = bytes_tok();
    let mut schema = wide_schema();
    schema["properties"]["o"] = json!({"anyOf": [{"type": "integer"}, {"type": "null"}]});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
    let wrong = cycling(b"Z7,]}n", 400);
    let mut texts = Vec::new();
    for (seed, temperature, repeat_penalty) in [(1, 1.5, 1.0), (2, 1.5, 1.0), (3, 0.0, 1.3)] {
        let mut p = params(Some(c.clone()), ThinkEntry::Closed);
        p.sampling = SamplingParams {
            temperature,
            repeat_penalty,
            seed,
            ..SamplingParams::default()
        };
        let o = run_read(&tok, &p, &wrong).0;
        wide_valid(&o.content);
        assert_eq!(o.stop, StopKind::Eos);
        texts.push(o.content);
    }
    assert_ne!(texts[0], texts[1]);
}

/// A free string's end token takes the front of the text after it, and the
/// rest of that text is tokenised from there: `", "` is one id, `b": ` four.
#[test]
fn an_end_token_absorbs_the_front_of_the_next_text() {
    const PIECE: &str = "\", \"";
    let pieces = Arc::new(PieceTok(&[PIECE, "\"}", "\","]));
    let merged = pieces.piece(PIECE);
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(pieces));
    let schema = json!({"type": "object", "properties": {
        "a": {"type": "string"}, "b": {"type": "boolean"}}, "required": ["a", "b"]});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
    let mut want = ids(&tok, "{\"a\": \"");
    want.push(BYTES + u32::from(b'x'));
    want.push(merged);
    want.extend(ids(&tok, "b\": "));
    want.extend(ids(&tok, "true}"));
    let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert_eq!(o.tokens, with_eos(&tok, want));
    assert_eq!(o.content, "{\"a\": \"x\", \"b\": true}");
}

/// A prompt that left the think span open gets it closed first.
#[test]
fn an_open_think_span_is_closed_before_the_program() {
    let tok = bytes_tok();
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &schema_body(&json!({"type": "boolean"})),
    )
    .unwrap();
    let wrong = vec![BYTES + u32::from(b'Z'); 50];
    let open = run(&tok, Some(c.clone()), ThinkEntry::Open, &wrong);
    let close = ids(&tok, "</think>\n\n");
    assert_eq!(open.tokens[..close.len()], close);
    let closed = run(&tok, Some(c), ThinkEntry::Closed, &wrong);
    assert!(closed.content.starts_with(['t', 'f']), "{}", closed.content);
}

/// The step errors are named: a free string at its limit with no end id in
/// the row, and a row that holds none of the ids.
#[test]
fn a_walk_that_cannot_step_is_a_named_error() {
    let tok = bytes_tok();
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &schema_body(&json!({"type": "string", "maxLength": 0})),
    )
    .unwrap();
    let mut w = Walk::new(&c, false);
    assert_eq!(w.choose(&[]), Ok(BYTES + u32::from(b'"')));
    let e = w.choose(&[]).expect_err("no id in an empty row");
    assert!(e.to_string().contains("length limit"), "{e}");
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &schema_body(&json!({"enum": ["a", "b"]})),
    )
    .unwrap();
    let mut w = Walk::new(&c, false);
    w.choose(&[]).expect("the opening quote is forced");
    let e = w.choose(&[]).expect_err("no option id in an empty row");
    assert!(e.to_string().contains("none of the option ids"), "{e}");
}

/// Every refusal is named, with the path of the keyword, and says whether
/// the request is invalid or valid but outside what the compiler serves
/// (a watched call is held to something wider than the second).
#[test]
fn each_refusal_names_its_field() {
    let tok = bytes_tok();
    let node = |s: Value| schema_body(&json!({"type": "object", "properties": {"p": s}}));
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    // Each definition is an array of the one before it: shallow as written,
    // 129 arrays deep once its $refs are written out.
    let mut defs = Map::new();
    defs.insert("d0".to_owned(), json!({"type": "null"}));
    for i in 1..130 {
        let items = json!({"$ref": format!("#/$defs/d{}", i - 1)});
        defs.insert(format!("d{i}"), json!({"type": "array", "items": items}));
    }
    let deep = json!({"type": "object", "$defs": defs,
        "properties": {"x": {"$ref": "#/$defs/d129"}}});
    let cases: Vec<(Value, ToolFormat, &str, bool)> = vec![
        (
            json!({"tool_choice": "required", "tools": [{"function": {"name": "f",
                "parameters": deep}}]}),
            ToolFormat::Dsml(Spelling::Joined),
            "tools[0].f.parameters: the schema is too deeply nested once its $refs are written out",
            true,
        ),
        (
            schema_body(&deep),
            ToolFormat::Hermes,
            "schema: the schema is too deeply nested once its $refs are written out",
            true,
        ),
        (
            node(json!({"type": "string", "pattern": "a+"})),
            ToolFormat::Hermes,
            "schema.properties.p: the keyword \"pattern\"",
            true,
        ),
        (
            node(json!({"$ref": "#/x"})),
            ToolFormat::Hermes,
            "$ref \"#/x\" does not point into this schema",
            false,
        ),
        (
            schema_body(&json!({"type": "object", "properties": {"p": {"$ref": "#"}}})),
            ToolFormat::Hermes,
            "$ref \"#\" is met again inside the schema it points to",
            true,
        ),
        (
            node(json!({"$ref": "#/properties/p", "type": "string"})),
            ToolFormat::Hermes,
            "the keyword \"type\" beside $ref",
            true,
        ),
        (
            node(json!({"oneOf": [{"type": "string"}]})),
            ToolFormat::Hermes,
            "the keyword \"oneOf\"",
            true,
        ),
        (
            node(json!({"anyOf": []})),
            ToolFormat::Hermes,
            "anyOf must be a non-empty array",
            false,
        ),
        (
            node(json!({"type": "integer", "minimum": 0})),
            ToolFormat::Hermes,
            "the keyword \"minimum\"",
            true,
        ),
        (
            node(json!({"type": "array"})),
            ToolFormat::Hermes,
            "type array needs items",
            true,
        ),
        (
            node(json!({"type": "array", "items": {"type": "string"}, "minItems": 1})),
            ToolFormat::Hermes,
            "the keyword \"minItems\"",
            true,
        ),
        (
            json!({"tool_choice": "required", "tools": [{"function": {"name": "f", "parameters":
            {"type": "object", "properties": {"q": {"anyOf": [{"type": "integer"},
            {"type": "string"}]}}}}}]}),
            QWEN,
            "an anyOf with a text option",
            true,
        ),
        (
            node(json!({"type": "number", "enum": [1.5]})),
            ToolFormat::Hermes,
            "not an integer",
            true,
        ),
        (
            node(json!({"enum": [1, "a"]})),
            ToolFormat::Hermes,
            "mixed kinds",
            true,
        ),
        (
            node(json!({"enum": ["a", "a"]})),
            ToolFormat::Hermes,
            "listed twice",
            true,
        ),
        (
            node(json!({"enum": ["a", ""]})),
            ToolFormat::Hermes,
            "an empty string",
            true,
        ),
        (
            node(json!({"enum": [1, 10]})),
            ToolFormat::Hermes,
            "one is a prefix of the other",
            true,
        ),
        (
            node(json!({"enum": ["a", "ab"]})),
            ToolFormat::Hermes,
            "one is a prefix of the other",
            true,
        ),
        (
            node(json!({"type": "string", "enum": [1]})),
            ToolFormat::Hermes,
            "does not match",
            false,
        ),
        (
            node(json!({"type": "string", "maxLength": -1})),
            ToolFormat::Hermes,
            "maxLength must be",
            false,
        ),
        (
            node(json!({"type": "boolean", "maxLength": 3})),
            ToolFormat::Hermes,
            "beside type boolean",
            true,
        ),
        (
            node(json!({"description": "no type"})),
            ToolFormat::Hermes,
            "needs a type, an enum or a const",
            true,
        ),
        (
            schema_body(&json!({"type": "object", "required": ["q"],
                "additionalProperties": false})),
            ToolFormat::Hermes,
            "required names \"q\"",
            false,
        ),
        (
            json!({"tool_choice": "required", "tools": tools,
                "response_format": {"type": "json_object"}}),
            ToolFormat::Hermes,
            "has one program",
            false,
        ),
        (
            json!({"response_format": {"type": "xml"}}),
            ToolFormat::Hermes,
            "response_format",
            false,
        ),
        (
            json!({"response_format": {"type": "json_schema"}}),
            ToolFormat::Hermes,
            "json_schema.schema",
            false,
        ),
        (
            json!({"json_schema": {"type": "object"}}),
            ToolFormat::Hermes,
            "json_schema is not supported",
            false,
        ),
        (
            json!({"tool_choice": "required"}),
            ToolFormat::Hermes,
            "needs the request's tools",
            false,
        ),
        (
            json!({"tool_choice": "sometimes", "tools": tools}),
            ToolFormat::Hermes,
            "\"sometimes\"",
            false,
        ),
        (
            json!({"tool_choice": {"type": "function", "function": {"name": "g"}}, "tools": tools}),
            ToolFormat::Hermes,
            "the function g is not among",
            false,
        ),
        (
            json!({"tool_choice": "required", "tools": tools,
                "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "boolean"}}}}),
            ToolFormat::Hermes,
            "has one program",
            false,
        ),
        (
            json!({"tool_choice": "required", "tools": [{"function": {"name": "a<b"}}]}),
            ToolFormat::Hermes,
            "not a plain name",
            true,
        ),
    ];
    // A string `enum` with no `type` is forced as text, as the markup reads it.
    let choice = json!({"tool_choice": "required", "tools": [{"function": {"name": "f",
        "parameters": {"type": "object", "properties": {"q": {"enum": ["a"]}}}}}]});
    for format in [GLM, SOLAR, ToolFormat::ErnieXml, ToolFormat::MuseSpark] {
        assert!(build(&tok, format, &choice).is_ok(), "{format:?}");
    }
    for (body, format, needle, outside) in cases {
        let e = build(&tok, format, &body).expect_err(&body.to_string());
        assert!(e.message.contains(needle), "{body}: {e}");
        assert!(!e.unsupported, "{body}: {e}");
        assert_eq!(e.outside_subset, outside, "{body}: {e}");
    }
    let e = build(
        &tok,
        ToolFormat::Unparsed,
        &json!({"tool_choice": "required", "tools": tools}),
    )
    .expect_err("no markup");
    assert!(e.unsupported && e.message.contains("no inverse"), "{e}");
}

/// A schema small as sent but large once written out or compiled is refused
/// by name before the copies or the tokenising are done: `$ref`s to a 65 KiB
/// constant, in one schema or across a request's tools, a long name above
/// many schemas, and an `anyOf` that repeats a 10,000-byte property name in
/// each of its options.
#[test]
fn a_schema_is_refused_before_it_grows_past_its_budget() {
    let tok = bytes_tok();
    let refused = |schema: Value| {
        build(&tok, ToolFormat::Hermes, &schema_body(&schema))
            .expect_err("over budget")
            .message
    };
    let over = "the schema passes 67108864 bytes once its $refs are written out";
    // One property is required, so the optional ones follow it one by one
    // and the written-out bytes, not the alternatives of an object any of
    // whose properties may come first, are what each tool spends.
    let large = |refs: usize| {
        let props: Map<String, Value> = (0..refs)
            .map(|i| (format!("p{i}"), json!({"$ref": "#/$defs/large"})))
            .collect();
        json!({"type": "object", "properties": props, "required": ["p0"],
            "$defs": {"large": {"const": "a".repeat(65 * 1024)}}})
    };
    let e = refused(large(1024));
    assert!(e.contains(over), "{e}");
    // The tools of a request share one budget.
    let tools: Vec<Value> = (0..2)
        .map(|i| json!({"function": {"name": format!("f{i}"), "parameters": large(520)}}))
        .collect();
    let e = build(
        &tok,
        ToolFormat::Hermes,
        &json!({"tool_choice": "required", "tools": tools}),
    )
    .expect_err("over budget")
    .message;
    assert!(e.starts_with("tools[1]") && e.contains(over), "{e}");
    // Each schema's path is copied too: a long name above many schemas.
    let props: Map<String, Value> = (0..2000)
        .map(|i| (format!("p{i}"), json!({"type": "null"})))
        .collect();
    let e = refused(json!({"type": "object", "properties": {
        ("n".repeat(40 * 1024)): {"type": "object", "properties": props}}}));
    assert!(e.contains(over), "{e}");
    let named = |options: usize| {
        json!({"type": "object", "properties": {
            ("k".repeat(10_000)): {"anyOf": vec![json!({"type": "null"}); options]}}})
    };
    let e = refused(named(1000));
    assert!(
        e.contains("its program tokenises more than 16777216 bytes"),
        "{e}"
    );
    build(&tok, ToolFormat::Hermes, &schema_body(&named(50))).expect("50 options compile");
}

fn forecast_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"type": "integer", "enum": [1, 2, 3]}},
            "required": ["unit", "days"]}}},
        {"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {
                "query": {"type": "string", "maxLength": 16},
                "deep": {"type": "boolean"}},
            "required": ["query", "deep"]}}}
    ])
}

/// The text each format writes for `get_weather(unit="celsius", days=2)` and
/// for `search(query="cats", deep=false)`.
fn markup(format: ToolFormat) -> [String; 2] {
    if format == HY41 {
        return markup(HY4).map(|text| hy41(&text));
    }
    let texts: [&str; 2] = match format {
        HY41 => unreachable!("Hy4's, above"),
        ToolFormat::Hermes => [
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"celsius\", \"days\": 2}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"cats\", \"deep\": false}}\n</tool_call>",
        ],
        // A Coder framing writes the lines markup: a forced call always opens
        // `<tool_call>`, the bare first call is the model's own omission.
        ToolFormat::QwenXml(Framing::Lines | Framing::Coder) => [
            "<tool_call>\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=search>\n<parameter=query>\ncats\n</parameter>\n<parameter=deep>\nfalse\n</parameter>\n</function>\n</tool_call>",
        ],
        QWEN_COMPACT => [
            "<tool_call>\n<function=get_weather>\n<parameter=unit>celsius</parameter><parameter=days>2</parameter></function>\n</tool_call>",
            "<tool_call>\n<function=search>\n<parameter=query>cats</parameter><parameter=deep>false</parameter></function>\n</tool_call>",
        ],
        GLM => [
            "<tool_call>get_weather<arg_key>unit</arg_key><arg_value>celsius</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>",
            "<tool_call>search<arg_key>query</arg_key><arg_value>cats</arg_value><arg_key>deep</arg_key><arg_value>false</arg_value></tool_call>",
        ],
        LINES => [
            "<tool_call>get_weather\n<arg_key>unit</arg_key>\n<arg_value>celsius</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call>",
            "<tool_call>search\n<arg_key>query</arg_key>\n<arg_value>cats</arg_value>\n<arg_key>deep</arg_key>\n<arg_value>false</arg_value>\n</tool_call>",
        ],
        SOLAR => [
            "<|tool_call:start|>get_weather\n<|tool_arg:start|>unit<|tool_arg:value|>celsius<|tool_arg:end|>\n<|tool_arg:start|>days<|tool_arg:value|>2<|tool_arg:end|>\n<|tool_call:end|>",
            "<|tool_call:start|>search\n<|tool_arg:start|>query<|tool_arg:value|>cats<|tool_arg:end|>\n<|tool_arg:start|>deep<|tool_arg:value|>false<|tool_arg:end|>\n<|tool_call:end|>",
        ],
        HY4 => [
            "<tool_calls:6124c78e><tool_call:6124c78e>get_weather<arg_key:6124c78e>unit</arg_key:6124c78e><arg_value:6124c78e>celsius</arg_value:6124c78e><arg_key:6124c78e>days</arg_key:6124c78e><arg_value:6124c78e>2</arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>",
            "<tool_calls:6124c78e><tool_call:6124c78e>search<arg_key:6124c78e>query</arg_key:6124c78e><arg_value:6124c78e>cats</arg_value:6124c78e><arg_key:6124c78e>deep</arg_key:6124c78e><arg_value:6124c78e>false</arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>",
        ],
        ToolFormat::Dsml(_) => [
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"unit\" string=\"true\">celsius</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"search\">\n<｜DSML｜parameter name=\"query\" string=\"true\">cats</｜DSML｜parameter>\n<｜DSML｜parameter name=\"deep\" string=\"false\">false</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        ],
        ToolFormat::MuseSpark => [
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"unit\">celsius</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            " to=search<|message|><atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"query\">cats</atem:parameter>\n<atem:parameter name=\"deep\">false</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        ],
        ToolFormat::Mistral => [
            "[TOOL_CALLS]get_weather[ARGS]{\"unit\": \"celsius\", \"days\": 2}",
            "[TOOL_CALLS]search[ARGS]{\"query\": \"cats\", \"deep\": false}",
        ],
        ToolFormat::Inkling => [
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"unit\": \"celsius\", \"days\": 2}}<|end_message|>",
            "<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"query\": \"cats\", \"deep\": false}}<|end_message|>",
        ],
        // The protocol's renderer writes a call's keys sorted.
        ToolFormat::ErnieXml => [
            "<ernie:tool_call>\n<invoke name=\"get_weather\"><parameter name=\"days\">2</parameter><parameter name=\"unit\">celsius</parameter></invoke>\n</ernie:tool_call>",
            "<ernie:tool_call>\n<invoke name=\"search\"><parameter name=\"deep\">false</parameter><parameter name=\"query\">cats</parameter></invoke>\n</ernie:tool_call>",
        ],
        // The template's own spelling (a compact wrapper), the arguments the program's.
        ToolFormat::ErgoCall => [
            "<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"unit\": \"celsius\", \"days\": 2}}<ctrl4>",
            "<ctrl3>{\"name\":\"search\",\"arguments\":{\"query\": \"cats\", \"deep\": false}}<ctrl4>",
        ],
        ToolFormat::Unparsed => unreachable!("no markup"),
    };
    texts.map(|t| match format {
        ToolFormat::Dsml(Spelling::Spaced) => t
            .replace("｜DSML｜tool_calls", "｜DSML｜ calls")
            .replace("｜DSML｜invoke", "｜DSML｜ invoke")
            .replace("｜DSML｜parameter", "｜DSML｜ parameter"),
        _ => t.to_owned(),
    })
}

/// The calls the format's own scanner reads out of `text`: name and
/// arguments.
fn scanned(format: ToolFormat, tools: &Value, text: &str) -> Vec<(String, Value)> {
    let calls = match format {
        ToolFormat::Hermes => {
            let mut s = HermesScan::default();
            let mut out = s.push(text, &[]).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::QwenXml(framing) => {
            let mut s = QwenScan::new(ParamKinds::of_tools(Some(tools)), framing);
            let mut out = s.push(text).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::KvMarkup(spelling) => {
            let mut s = KvScan::new(spelling, ArgTypes::of_tools(Some(tools)));
            let mut out = s.push(text).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::Dsml(spelling) => {
            let mut s = DsmlScan::new(spelling);
            let mut out = s.push(text);
            out.calls.extend(s.finish().calls);
            out
        }
        ToolFormat::MuseSpark => {
            let mut s = crate::museatem::MuseScan::default();
            let mut out = s.push(text);
            out.calls.extend(s.finish().calls);
            out
        }
        ToolFormat::Mistral => {
            let mut s = MistralScan::default();
            let mut out = s.push(text).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::Inkling => {
            let mut s = crate::inkling::InklingScan::new(true);
            let mut out = s.push(text).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::ErnieXml => {
            let mut s = ErnieScan::new(ArgTypes::of_tools(Some(tools)));
            let mut out = s.push(text).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::ErgoCall => {
            let mut s = ErgoScan::default();
            let mut out = s.push(text, &[]).expect("parses");
            out.calls.extend(s.finish().expect("closes").calls);
            out
        }
        ToolFormat::Unparsed => unreachable!("no markup"),
    };
    assert!(
        calls.content.is_empty(),
        "{format:?}: content {:?}",
        calls.content
    );
    calls
        .calls
        .into_iter()
        .map(|c| {
            (
                c.name,
                serde_json::from_str(&c.arguments).expect("JSON arguments"),
            )
        })
        .collect()
}

/// Each format's inverse is read back by its own scanner: a forced call of
/// either tool (a choice of name, then that tool's arguments, a free string
/// among them) is one call with the arguments written, and a named call
/// skips the choice.
#[test]
fn each_formats_inverse_reads_back_through_its_scanner() {
    let tok = bytes_tok();
    let tools = forecast_tools();
    for format in [
        ToolFormat::Hermes,
        QWEN,
        QWEN_COMPACT,
        ToolFormat::QwenXml(Framing::Coder),
        GLM,
        LINES,
        SOLAR,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::MuseSpark,
        ToolFormat::Mistral,
        ToolFormat::Inkling,
        ToolFormat::ErnieXml,
        ToolFormat::ErgoCall,
    ] {
        let [weather, search] = markup(format);
        let required = json!({"tools": tools, "tool_choice": "required"});
        let named = json!({"tools": tools, "tool_choice":
            {"type": "function", "function": {"name": "search"}}});
        let flat = json!({"tools": tools, "tool_choice": {"type": "function", "name": "search"}});
        for (body, text, name, args) in [
            (
                &required,
                weather.as_str(),
                "get_weather",
                json!({"unit": "celsius", "days": 2}),
            ),
            (
                &required,
                search.as_str(),
                "search",
                json!({"query": "cats", "deep": false}),
            ),
            (
                &named,
                search.as_str(),
                "search",
                json!({"query": "cats", "deep": false}),
            ),
            (
                &flat,
                search.as_str(),
                "search",
                json!({"query": "cats", "deep": false}),
            ),
        ] {
            let c = build(&tok, format, body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let want = ids(&tok, text);
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            assert_eq!(o.tokens, with_eos(&tok, want), "{format:?} {name}");
            assert_eq!(o.content, text, "{format:?} {name}");
            assert_eq!(
                scanned(format, &tools, &o.content),
                vec![(name.to_owned(), args)],
                "{format:?}"
            );
        }
    }
}

/// A DSML call's ids are its text's own where the tags' mark is a special
/// token, `</` is one id and `>` with the line feed after it another, as in
/// V4.1's vocabulary: the prompt that holds the call tokenises to the ids the model
/// was given, so the next request reuses the call whole. A close cut from the
/// text after it would write `>` and the line feed as two ids, and the next
/// request would read the call again from its first parameter's close.
#[test]
fn a_dsml_call_over_a_special_mark_is_its_texts_own_ids() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&[DSML, "</", ">\n"]))));
    let tools = forecast_tools();
    let body = json!({"tools": tools, "tool_choice": "required"});
    for format in [
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
    ] {
        for text in markup(format) {
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let want = ids(&tok, &text);
            let joined = tok.encode(">\n");
            assert!(
                want.windows(joined.len()).any(|w| w == joined),
                "the text's own ids join `>` and the line feed"
            );
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            assert_eq!(o.tokens, with_eos(&tok, want), "{format:?}");
            assert_eq!(o.content, text, "{format:?}");
        }
        // A watched reply of two invokes: the first invoke's close and the
        // line feed after it are one id before the next invoke too.
        let [weather, search] = markup(format);
        let (first, last) = (
            weather.rfind("</").expect("the block's close"),
            search.rfind("</").expect("the block's close"),
        );
        let lead = search.find('\n').expect("the opener's line") + 1;
        let two = format!(
            "{}{}{}",
            &weather[..first],
            &search[lead..last],
            &weather[first..]
        );
        let auto = json!({"tools": tools, "tool_choice": "auto"});
        let c = build(&tok, format, &auto).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let mut want = ids(&tok, "sure. ");
        want.extend(ids(&tok, &two));
        let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
        assert_eq!(o.tokens, with_eos(&tok, want), "{format:?} watched");
    }
}

/// A forced call obeys the tools when greedy would not: rows that favour one
/// wrong letter give a call to one of the tools, its enum values among the
/// listed ones.
#[test]
fn a_forced_call_obeys_the_tools_when_greedy_does_not() {
    let tok = bytes_tok();
    let tools = forecast_tools();
    let wrong = vec![BYTES + u32::from(b'Z'); 300];
    for format in [
        ToolFormat::Hermes,
        QWEN,
        QWEN_COMPACT,
        GLM,
        LINES,
        SOLAR,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::MuseSpark,
        ToolFormat::Mistral,
        ToolFormat::Inkling,
        ToolFormat::ErnieXml,
        ToolFormat::ErgoCall,
    ] {
        let c = build(
            &tok,
            format,
            &json!({"tools": tools, "tool_choice": "required"}),
        )
        .unwrap();
        let o = run(&tok, Some(c), ThinkEntry::Closed, &wrong);
        let calls = scanned(format, &tools, &o.content);
        assert_eq!(calls.len(), 1, "{format:?}: {}", o.content);
        let (name, args) = &calls[0];
        match name.as_str() {
            "get_weather" => {
                assert!(["celsius", "fahrenheit"].contains(&args["unit"].as_str().unwrap()));
                assert!([1, 2, 3].contains(&args["days"].as_i64().unwrap()));
            }
            "search" => {
                assert_eq!(args["query"], "ZZZZZZZZZZZZZZZZ", "{format:?}");
                assert!(args["deep"].is_boolean());
            }
            other => panic!("{format:?}: a call to {other}"),
        }
        assert_eq!(o.stop, StopKind::Eos);
    }
}

/// A forced call whose arguments are an integer, an array of integers and an
/// `anyOf` of an integer and null is read back by each format's scanner as
/// those values, on rows that favour letters the schema mostly refuses.
#[test]
fn a_forced_calls_numbers_arrays_and_any_of_read_back() {
    let tok = bytes_tok();
    let params = json!({"type": "object", "properties": {
        "n": {"type": "integer"},
        "xs": {"type": "array", "items": {"type": "integer"}},
        "o": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
        "required": ["n", "xs", "o"]});
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": params}}]);
    let wrong = cycling(b"Z7,]}\n<n", 300);
    for format in FORMATS.into_iter().chain([ToolFormat::MuseSpark]) {
        let c =
            build(&tok, format, &call_body(&params)).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let o = run(&tok, Some(c), ThinkEntry::Closed, &wrong);
        let calls = scanned(format, &tools, &o.content);
        let [(name, args)] = calls.as_slice() else {
            panic!("{format:?}: {}", o.content);
        };
        assert_eq!(name, "f");
        assert!(args["n"].is_i64(), "{format:?}: {args}");
        assert!(
            args["xs"]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_i64)),
            "{format:?}: {args}"
        );
        assert!(
            args["o"].is_i64() || args["o"].is_null(),
            "{format:?}: {args}"
        );
        assert_eq!(o.stop, StopKind::Eos);
    }
}

/// Numeric arguments retain their values in complete calls and streamed
/// argument pieces, including numbers nested inside arrays and objects.
#[test]
fn numeric_tool_arguments_keep_their_values() {
    let mut wrong = Vec::new();
    for (value, want, schema) in [
        (
            "18446744073709551617",
            "18446744073709551617",
            json!({"type": "integer"}),
        ),
        ("1e999", "1e+999", json!({"type": "number"})),
        (
            "-18446744073709551617",
            "-18446744073709551617",
            json!({"type": "integer"}),
        ),
        ("-1e-999", "-1e-999", json!({"type": "number"})),
        (
            r#"[18446744073709551617,{"x":1e999}]"#,
            r#"[18446744073709551617,{"x":1e+999}]"#,
            json!({"type": "array"}),
        ),
    ] {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"n": schema}}}}]);
        let verbatim = format!(r#"{{"n":{value}}}"#);
        let want = format!(r#"{{"n":{want}}}"#);
        for format in FORMATS.into_iter().chain([ToolFormat::MuseSpark]) {
            let raw = match format {
                ToolFormat::Hermes => format!(
                    "<tool_call>\n{{\"name\":\"f\",\"arguments\":{{\"n\":{value}}}}}\n</tool_call>"
                ),
                QWEN => format!(
                    "<tool_call>\n<function=f>\n<parameter=n>\n{value}\n</parameter>\n</function>\n</tool_call>"
                ),
                QWEN_COMPACT => format!(
                    "<tool_call>\n<function=f>\n<parameter=n>{value}</parameter>\n</function>\n</tool_call>"
                ),
                GLM => format!(
                    "<tool_call>f<arg_key>n</arg_key><arg_value>{value}</arg_value></tool_call>"
                ),
                LINES => format!(
                    "<tool_call>f\n<arg_key>n</arg_key>\n<arg_value>{value}</arg_value>\n</tool_call>"
                ),
                SOLAR => format!(
                    "<|tool_call:start|>f\n<|tool_arg:start|>n<|tool_arg:value|>{value}<|tool_arg:end|>\n<|tool_call:end|>"
                ),
                HY4 | HY41 => {
                    let raw = format!(
                        "<tool_calls:6124c78e><tool_call:6124c78e>f<arg_key:6124c78e>n</arg_key:6124c78e><arg_value:6124c78e>{value}</arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>"
                    );
                    if format == HY41 { hy41(&raw) } else { raw }
                }
                ToolFormat::Dsml(spelling) => {
                    let raw = format!(
                        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"n\" string=\"false\">{value}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
                    );
                    if spelling == Spelling::Spaced {
                        raw.replace("｜DSML｜tool_calls", "｜DSML｜ calls")
                            .replace("｜DSML｜invoke", "｜DSML｜ invoke")
                            .replace("｜DSML｜parameter", "｜DSML｜ parameter")
                    } else {
                        raw
                    }
                }
                ToolFormat::MuseSpark => format!(
                    " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
                ),
                ToolFormat::ErnieXml => format!(
                    "<ernie:tool_call>\n<invoke name=\"f\"><parameter name=\"n\">{value}</parameter></invoke>\n</ernie:tool_call>"
                ),
                ToolFormat::ErgoCall => {
                    format!("<ctrl3>{{\"name\":\"f\",\"arguments\":{{\"n\":{value}}}}}<ctrl4>")
                }
                _ => unreachable!("a parsed format"),
            };
            let mut whole = parser(format, &tools);
            let result = whole.try_push(&raw, &[]).and_then(|_| whole.try_finish());
            match result {
                Ok(_)
                    if whole.message().calls.len() == 1
                        && whole.message().calls[0].name == "f"
                        && (whole.message().calls[0].arguments == want
                            || whole.message().calls[0].arguments == verbatim) => {}
                result => wrong.push(format!(
                    "{format:?} {value} whole: {result:?} {:?}",
                    whole.message()
                )),
            }
            let mut stream = parser(format, &tools).streaming_calls();
            let mut args = String::new();
            let result = raw
                .chars()
                .try_for_each(|ch| {
                    stream.try_push(&ch.to_string(), &[])?;
                    for piece in stream.take_pieces() {
                        if let CallPiece::Args { text, .. } = piece {
                            args.push_str(&text);
                        }
                    }
                    Ok::<_, MarkupError>(())
                })
                .and_then(|()| stream.try_finish().map(|_| ()));
            for piece in stream.take_pieces() {
                if let CallPiece::Args { text, .. } = piece {
                    args.push_str(&text);
                }
            }
            // Streaming may keep the exponent's original spelling.
            if result.is_err() || (args != want && args != verbatim) {
                wrong.push(format!("{format:?} {value} stream: {result:?} {args:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A parameter whose `$ref` names a string reads back as that string through
/// the GLM and Solar scanners, whole and streamed byte by byte: its digits
/// stay text.
#[test]
fn a_string_ref_reads_back_as_text() {
    let tok = bytes_tok();
    let params = json!({"type": "object",
        "$defs": {"s": {"type": "string", "const": "123"}},
        "properties": {"s": {"$ref": "#/$defs/s"}},
        "required": ["s"]});
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": params}}]);
    let want = json!({"s": "123"});
    for (format, spelling) in [
        (GLM, KvSpelling::Glm),
        (LINES, KvSpelling::GlmLines),
        (SOLAR, KvSpelling::Solar),
        (HY4, KvSpelling::Hy4),
        (HY41, KvSpelling::Hy41),
    ] {
        let c =
            build(&tok, format, &call_body(&params)).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let o = run(&tok, Some(c), ThinkEntry::Closed, &[]);
        assert_eq!(
            scanned(format, &tools, &o.content),
            vec![("f".to_owned(), want.clone())],
            "{format:?}: {}",
            o.content
        );
        let mut p = ChatParser::with_tools(
            "",
            ReasoningFormat::None,
            Some(Tools::KvMarkup(spelling, ArgTypes::of_tools(Some(&tools)))),
        )
        .streaming_calls();
        let mut args = String::new();
        let mut take = |p: &mut ChatParser| {
            for piece in p.take_pieces() {
                if let CallPiece::Args { text, .. } = piece {
                    args.push_str(&text);
                }
            }
        };
        for ch in o.content.chars() {
            p.try_push(&ch.to_string(), &[]).expect("parses");
            take(&mut p);
        }
        p.try_finish().expect("closes");
        take(&mut p);
        assert_eq!(
            serde_json::from_str::<Value>(&args).expect("JSON arguments"),
            want,
            "{format:?}"
        );
    }
}

/// The call `search(query=…, deep=false)` in `format`'s markup, its query
/// `value`: the text `raw` where the markup writes no JSON for it.
fn query_call(format: ToolFormat, raw: &str, value: &Value) -> String {
    let text = &markup(format)[1];
    match format {
        ToolFormat::Hermes | ToolFormat::Mistral | ToolFormat::Inkling | ToolFormat::ErgoCall => {
            let json = if value.is_string() {
                value.to_string()
            } else {
                raw.to_owned()
            };
            text.replace("\"cats\"", &json)
        }
        ToolFormat::Dsml(_) if !value.is_string() => {
            text.replace("string=\"true\">cats", &format!("string=\"false\">{raw}"))
        }
        _ => text.replace("cats", raw),
    }
}

/// The query the request's parser reads from the one call in `text`: whole, and
/// from the pieces of a stream of one character a push.
fn query_read(format: ToolFormat, tools: &Value, text: &str) -> [Value; 2] {
    let query = |args: &str| {
        serde_json::from_str::<Value>(args)
            .unwrap_or_else(|e| panic!("{format:?} {text}: {e}: {args}"))["query"]
            .clone()
    };
    let mut whole = parser(format, tools);
    whole
        .try_push(text, &[])
        .and_then(|_| whole.try_finish())
        .unwrap_or_else(|e| panic!("{format:?} {text}: {e}"));
    let [call] = whole.message().calls.as_slice() else {
        panic!("{format:?} {text}: {:?}", whole.message());
    };
    let mut stream = parser(format, tools).streaming_calls();
    let mut pieces = Vec::new();
    for c in text.chars() {
        stream
            .try_push(&c.to_string(), &[])
            .unwrap_or_else(|e| panic!("{format:?} {text}: {e}"));
        pieces.extend(stream.take_pieces());
    }
    stream
        .try_finish()
        .unwrap_or_else(|e| panic!("{format:?} {text}: {e}"));
    pieces.extend(stream.take_pieces());
    let sent: String = pieces
        .into_iter()
        .filter_map(|piece| match piece {
            CallPiece::Args { text, .. } => Some(text),
            CallPiece::Open { .. } => None,
        })
        .collect();
    [query(&call.arguments), query(&sent)]
}

/// What a forced call may write for an argument is what the request's parser
/// reads back as a value of its schema, in every format: a string raw where the
/// markup writes one so, `null` alone the null of a union that admits one, and
/// JSON for the rest. A schema a format does not write is refused by name for a
/// forced call, and the model's own call is read by the same rule. Mutant:
/// Muse Spark's `call_parts` writing `value(&a.schema, Style::JsonInMarkup(ends),
/// &a.path)` where the schema is no `is_text` puts quotes around the strings of
/// both unions, which are then part of the value.
#[test]
fn a_forced_argument_reads_back_as_the_value_it_was_written_for() {
    let tok = bytes_tok();
    let string = |s: &'static str| (s, Value::from(s));
    let null = || ("null", Value::Null);
    let rows = [
        (
            json!({"type": "string"}),
            vec![string("word"), string("null"), string("7"), string("\"q\"")],
        ),
        (
            json!({"type": ["string", "null"]}),
            vec![string("word"), null(), string("7")],
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            vec![string("word"), null(), string("7"), string("nulls")],
        ),
        (
            json!({"anyOf": [{"type": "string"}]}),
            vec![string("word"), string("null")],
        ),
        (
            json!({"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]}),
            vec![string("b"), null()],
        ),
        (
            json!({"type": "string", "enum": ["a", "null"]}),
            vec![string("a"), string("null")],
        ),
        (json!({"const": "7"}), vec![string("7")]),
        (json!({"type": "integer"}), vec![("7", json!(7))]),
        (
            json!({"type": "object", "properties": {"n": {"type": "integer"},
                "s": {"type": "string"}}, "required": ["n", "s"],
                "additionalProperties": false}),
            vec![("{\"n\": 1, \"s\": \"a\"}", json!({"n": 1, "s": "a"}))],
        ),
    ];
    for format in FORMATS.into_iter().chain([
        ToolFormat::MuseSpark,
        ToolFormat::Mistral,
        ToolFormat::Inkling,
    ]) {
        for (schema, values) in &rows {
            let mut tools = forecast_tools();
            tools[1]["function"]["parameters"]["properties"]["query"] = schema.clone();
            let body = json!({"tools": tools, "tool_choice":
                {"type": "function", "function": {"name": "search"}}});
            // DSML writes which of the two a value is before the value.
            let refusal = if schema["type"].is_array() {
                Some("a list of types")
            } else if matches!(format, ToolFormat::Dsml(_)) && schema["anyOf"].is_array() {
                Some("an anyOf with a text option")
            } else {
                None
            };
            for (raw, value) in values {
                let text = query_call(format, raw, value);
                match (build(&tok, format, &body), refusal) {
                    (Err(e), Some(why)) => {
                        assert!(e.message.contains(why), "{format:?} {schema}: {e}");
                    }
                    (Ok(c), None) => {
                        let mut p = params(Some(c), ThinkEntry::Closed);
                        p.n_predict = 2000;
                        let o = run_read(&tok, &p, &ids(&tok, &text)).0;
                        assert_eq!(o.content, text, "{format:?} {schema}");
                    }
                    (Err(e), None) => panic!("{format:?} {schema}: {e}"),
                    (Ok(_), Some(why)) => panic!("{format:?} {schema}: served, not {why:?}"),
                }
                assert_eq!(
                    query_read(format, &tools, &text),
                    [value.clone(), value.clone()],
                    "{format:?} {schema}: {text}"
                );
            }
        }
    }
}

/// A forced call of the function `f` whose parameters are `params`.
fn call_body(params: &Value) -> Value {
    json!({"tool_choice": "required", "tools": [
        {"type": "function", "function": {"name": "f", "parameters": params}}]})
}

const FORMATS: [ToolFormat; 12] = [
    ToolFormat::Hermes,
    QWEN,
    QWEN_COMPACT,
    GLM,
    LINES,
    SOLAR,
    HY4,
    HY41,
    ToolFormat::Dsml(Spelling::Joined),
    ToolFormat::Dsml(Spelling::Spaced),
    ToolFormat::ErnieXml,
    ToolFormat::ErgoCall,
];

/// Every closing tag a chat format's scanner looks for, in one string.
const TAGS: &str = "x</tool_call></arg_value><|tool_arg:end|><|tool_call:end|></｜DSML｜parameter></｜DSML｜ parameter>\n</parameter>\n</function><ctrl4>y";

/// A stop id in the program would end the generation with the program
/// unspent and call it a clean stop: the text that tokenises to one is
/// refused when the request compiles, wherever it stands in the program.
#[test]
fn a_stop_text_in_the_program_is_refused_by_name() {
    let tok = stop_tok();
    let stop = STOP_PIECE;
    let in_tool = |q: Value| call_body(&json!({"type": "object", "properties": {"q": q}}));
    let cases = [
        ("a const", schema_body(&json!({"const": stop}))),
        ("an enum option", schema_body(&json!({"enum": ["a", stop]}))),
        (
            "a property name",
            schema_body(&json!({"type": "object", "properties": {stop: {"type": "boolean"}}})),
        ),
        (
            "the text after a free string",
            schema_body(&json!({"type": "object", "properties": {
                "0": {"type": "string"}, stop: {"type": "boolean"}}})),
        ),
        ("a tool argument", in_tool(json!({"const": stop}))),
    ];
    for (what, body) in cases {
        let e = build(&tok, ToolFormat::Hermes, &body).expect_err(what);
        assert!(
            e.message.contains(&format!("the stop id {PIECES}")),
            "{what}: {e}"
        );
        assert!(!e.unsupported, "{what}: {e}");
        // PIN(2026-12-27): "tools" -> the tool's parameters: a forced call's
        // refusal names the tool whose own call is refused.
        let field = if what == "a tool argument" {
            "tools[0].f.parameters"
        } else {
            "response_format.json_schema.schema"
        };
        assert_eq!(e.field.as_deref(), Some(field), "{what}: {e}");
    }
}

/// A stop special's own text in a JSON literal is a string, not a stop: its
/// `<` is written as an escape, so the document comes out whole and the one
/// stop id is the end of generation.
#[test]
fn a_stop_special_in_a_json_literal_is_written_whole() {
    let tok = bytes_tok();
    let stop = SPECIALS[1];
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &schema_body(&json!({"const": stop})),
    )
    .expect("served");
    let o = run(&tok, Some(c), ThinkEntry::Closed, &[]);
    let v: Value =
        serde_json::from_str(&o.content).unwrap_or_else(|e| panic!("{e}: {}", o.content));
    assert_eq!(v, json!(stop));
    assert_eq!(o.tokens.last(), Some(&tok.eos()));
    assert_eq!(o.tokens.iter().filter(|&&t| t == tok.eos()).count(), 1);
    assert_eq!(o.stop, StopKind::Eos);
}

/// The walk's own guard, for an id the compiler does not see (the think
/// span's close): a stop id before the program is spent is a named error, and
/// after it the stop ids are what the walk takes.
#[test]
fn a_walk_takes_no_stop_id_before_the_program_is_spent() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let env = Env::new(&*tok, &vocab);
    let prog = program::compile(&[Part::Text("{".to_owned())], &env).expect("compiles");
    let c = Constraint::new(prog, Vec::new(), vec![tok.eos()], vocab);
    let e = Walk::new(&c, true)
        .choose(&[])
        .expect_err("a stop id before the program is spent");
    assert!(e.to_string().contains("before the program is spent"), "{e}");
    let mut w = Walk::new(&c, false);
    assert_eq!(w.choose(&[]), Ok(BYTES + u32::from(b'{')));
    let mut row = vec![0.0; tok.n_vocab()];
    row[tok.eos() as usize] = 1.0;
    assert_eq!(w.choose(&row), Ok(tok.eos()));
}

/// A waiting walk has no pick: its free text is the request's own draw, which
/// the walk only watches. Asked for one, it is the named error, not a pick
/// from a row. Mutant: the walk draws free text itself.
#[test]
fn a_waiting_walk_refuses_a_pick() {
    let tok = bytes_tok();
    let body = json!({"tools": forecast_tools(), "tool_choice": "auto"});
    let c = build(&tok, QWEN, &body).expect("served");
    let mut w = Walk::new(&c, false);
    assert!(w.waiting());
    let mut row = vec![0.0; tok.n_vocab()];
    row[(BYTES + u32::from(b'x')) as usize] = 1.0;
    let e = w.choose(&row).expect_err("a waiting walk picks nothing");
    assert!(
        e.to_string().contains("a waiting walk picks nothing"),
        "{e}"
    );
    assert!(w.waiting(), "the refusal leaves the walk waiting");
}

/// A tool's parameters are read by the one schema compiler: a keyword it does
/// not read, or a `required` naming nothing, is refused by name, never
/// dropped.
#[test]
fn a_tool_parameter_schema_is_read_whole() {
    let tok = bytes_tok();
    let q = json!({"q": {"type": "boolean"}});
    let cases = [
        (
            json!({"type": "object", "minProperties": 1}),
            "tools[0].f.parameters: the keyword \"minProperties\"",
        ),
        (
            json!({"anyOf": [{"type": "object", "properties": q}]}),
            "tools[0].f.parameters: the keyword \"anyOf\"",
        ),
        (
            json!({"type": "object", "properties": q, "$ref": "#/properties/q"}),
            "tools[0].f.parameters: the keyword \"$ref\"",
        ),
        (
            json!({"type": "object", "properties": q, "required": ["nope"],
                "additionalProperties": false}),
            "required names \"nope\"",
        ),
        (
            json!({"type": "object", "required": ["q"], "additionalProperties": false}),
            "required names \"q\"",
        ),
        (
            json!({"type": "object", "properties": q, "required": "q"}),
            "required must be an array",
        ),
    ];
    for format in [
        ToolFormat::Hermes,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
    ] {
        for (params, needle) in &cases {
            let e = build(&tok, format, &call_body(params)).expect_err(&params.to_string());
            assert!(e.message.contains(needle), "{params}: {e}");
            assert!(!e.unsupported, "{params}: {e}");
        }
    }
    let read = json!({"$schema": "x", "title": "t", "type": "object", "properties": q,
        "required": ["q"], "additionalProperties": false});
    for format in FORMATS {
        build(&tok, format, &call_body(&read)).unwrap_or_else(|e| panic!("{format:?}: {e}"));
    }
}

/// A `<` in a JSON string's text is written as `<` (a constant, an enum
/// option, a property name), so no markup a scanner looks for can be spelled;
/// the JSON reads back as the same string.
#[test]
fn an_angle_bracket_in_a_json_literal_is_written_as_an_escape() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "a<b": {"const": "x</y>"}, "e": {"enum": ["<p>", "q"]}}});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
    let text = r#"{"a\u003cb": "x\u003c/y>", "e": "\u003cp>"}"#;
    let o = run(&tok, Some(c), ThinkEntry::Closed, &ids(&tok, text));
    assert_eq!(o.content, text);
    let v: Value = serde_json::from_str(&o.content).expect("JSON");
    assert_eq!(v, json!({"a<b": "x</y>", "e": "<p>"}));
}

/// The rows of `tools/ref/clef/json-inner-cases.tsv`: a case's name, the
/// string, and the text between the quotes that spell it.
fn json_inner_cases() -> Vec<(String, String, String)> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/ref/clef/json-inner-cases.tsv");
    let table =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let literal = |name: &str, cell: &str| -> String {
        serde_json::from_str(cell)
            .unwrap_or_else(|e| panic!("{name}: {cell} is not a JSON string: {e}"))
    };
    let cases: Vec<_> = table
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let cells: Vec<&str> = l.split('\t').collect();
            let [name, input, body] = cells[..] else {
                panic!("{l:?} is not three tab-separated cells");
            };
            (name.to_owned(), literal(name, input), literal(name, body))
        })
        .collect();
    assert!(!cases.is_empty(), "{} holds no case", path.display());
    cases
}

/// A string in a JSON literal is spelled between its quotes as the table has
/// it, and the table's spelling reads back as the string. The Clef
/// comparison's `json_inner` (`tools/ref/clef/sjcmp.py`) is held to the same
/// table by its self-test, so neither side can change an escape alone.
#[test]
fn a_json_literal_is_spelled_as_the_table_has_it() {
    let tok = bytes_tok();
    for (name, input, body) in json_inner_cases() {
        let schema = schema_body(&json!({"const": input}));
        let c = build(&tok, ToolFormat::Hermes, &schema).expect("served");
        let o = run(&tok, Some(c), ThinkEntry::Closed, &[]);
        assert_eq!(o.content, format!("\"{body}\""), "{name}");
        let back: String = serde_json::from_str(&o.content).expect("a JSON string");
        assert_eq!(back, input, "{name}");
    }
}

/// A raw value ends at the text after it, so a raw literal that holds a `<`
/// could spell a closing tag: the formats that write a string raw refuse it,
/// and Hermes, which writes JSON, serves the same literal.
#[test]
fn a_raw_literal_with_an_angle_bracket_is_refused() {
    let tok = bytes_tok();
    let literals = [
        json!({"type": "string", "const": "a<b"}),
        json!({"type": "string", "enum": ["a<b", "c"]}),
    ];
    for q in &literals {
        let body = call_body(&json!({"type": "object", "properties": {"q": q}}));
        for format in [
            QWEN,
            QWEN_COMPACT,
            GLM,
            LINES,
            SOLAR,
            ToolFormat::Dsml(Spelling::Joined),
            ToolFormat::Dsml(Spelling::Spaced),
            ToolFormat::ErnieXml,
        ] {
            let e = build(&tok, format, &body).expect_err(&q.to_string());
            assert!(
                e.message.contains("raw string literals cannot contain '<'"),
                "{format:?} {q}: {e}"
            );
        }
        build(&tok, ToolFormat::Hermes, &body).expect("Hermes writes JSON");
    }
}

/// A literal that holds every closing tag reads back whole through each
/// format's own scanner: as a JSON string inside an object argument in all
/// but Hermes, and as the argument itself in Hermes.
#[test]
fn a_literal_with_closing_tags_reads_back_through_each_scanner() {
    let tok = bytes_tok();
    let nested = json!({"type": "object", "properties": {"q": {"type": "object", "properties": {
        "s": {"type": "string", "const": TAGS}}, "required": ["s"]}}, "required": ["q"]});
    let direct = json!({"type": "object", "properties": {
        "t": {"type": "string", "const": TAGS}}, "required": ["t"]});
    for format in FORMATS {
        let mut served = vec![(&nested, json!({"q": {"s": TAGS}}))];
        if format == ToolFormat::Hermes {
            served.push((&direct, json!({"t": TAGS})));
        }
        for (params, args) in served {
            let body = call_body(params);
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let o = run(&tok, Some(c), ThinkEntry::Closed, &[]);
            let tools = body["tools"].clone();
            assert_eq!(
                scanned(format, &tools, &o.content),
                vec![("f".to_owned(), args)],
                "{format:?}"
            );
        }
    }
}

/// Rows that favour one of a format's own tags, one byte a step, cannot make a
/// free string spell it. A raw value (the argument itself, in all but Hermes)
/// ends where its text completes its close and never spells a tag its scanner
/// cuts the call at; a JSON string inside a call's markup (Hermes's argument,
/// or a string inside an object a parameter holds) spells none of the tags its
/// scan reads there and holds the rest of their text, a `<` too.
/// The call reads back as one call, over a vocabulary of bytes and over one
/// where tags and their starts are special tokens, the string at its length
/// limit too.
#[test]
fn a_free_string_cannot_spell_its_formats_closing_tag() {
    let toks = [
        bytes_tok(),
        Arc::new(Pieces(Arc::new(PieceTok(&TAG_PIECES)))) as Arc<dyn Tokenizer>,
    ];
    let direct = call_body(&json!({"type": "object", "properties": {
        "q": {"type": "string", "maxLength": 40}}, "required": ["q"]}));
    let nested = call_body(&json!({"type": "object", "properties": {
        "q": {"type": "object", "properties": {"s": {"type": "string", "maxLength": 40}},
            "required": ["s"]}}, "required": ["q"]}));
    let dsml_j = ToolFormat::Dsml(Spelling::Joined);
    let dsml_s = ToolFormat::Dsml(Spelling::Spaced);
    let tags = [
        (ToolFormat::Hermes, "</tool_call>"),
        (QWEN, "\n</parameter>\n"),
        (QWEN_COMPACT, "</parameter>"),
        (ToolFormat::ErnieXml, "</parameter>"),
        (ToolFormat::ErnieXml, "</ernie:tool_call>"),
        (GLM, "</arg_value>"),
        (GLM, "</tool_call>"),
        (LINES, "</arg_value>"),
        (LINES, "</tool_call>"),
        (SOLAR, "<|tool_arg:end|>"),
        (SOLAR, "<|tool_call:end|>"),
        (HY4, "</arg_value:6124c78e>"),
        (HY4, "</tool_call:6124c78e>"),
        (HY41, "</arg_value:opensource>"),
        (HY41, "</tool_call:opensource>"),
        (dsml_j, "</｜DSML｜parameter>"),
        (dsml_j, "</｜DSML｜invoke>"),
        (dsml_s, "</｜DSML｜ parameter>"),
        (dsml_s, "</｜DSML｜ invoke>"),
        (ToolFormat::MuseSpark, "</atem:parameter>"),
        (ToolFormat::MuseSpark, "</atem:invoke>"),
        (ToolFormat::MuseSpark, "<|eom|>"),
    ];
    for (tok, (format, tag)) in toks.iter().flat_map(|t| tags.map(|r| (t, r))) {
        for (body, nested) in [(&direct, false), (&nested, true)] {
            let c = build(tok, format, body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let want: Vec<u32> = tag
                .bytes()
                .map(|b| BYTES + u32::from(b))
                .cycle()
                .take(300)
                .collect();
            let o = run(tok, Some(c), ThinkEntry::Closed, &want);
            let calls = scanned(format, &body["tools"], &o.content);
            assert_eq!(calls.len(), 1, "{format:?}: {}", o.content);
            let q = &calls[0].1["q"];
            let q = if nested { &q["s"] } else { q };
            let q = q
                .as_str()
                .unwrap_or_else(|| panic!("{format:?}: {}", o.content));
            assert!(!q.contains(tag), "{format:?}: {q:?}");
            if nested || format == ToolFormat::Hermes {
                // PIN(2026-12-18): a JSON string in markup keeps clear of the tags alone. It
                // took no `<` before, which broke every HTML or code argument (Mistral 5's
                // `write` lost its `<!doctype`, round chonk-jsonesc); the tag stays held above.
                assert!(q.contains('<'), "{format:?} nested {nested}: {q:?}");
            }
        }
    }
}

/// A raw value takes any text that spells none of its format's tags: HTML, a
/// heredoc, line feeds, the starts of the tags and characters the vocabulary
/// splits read back whole through each format's scanner, the value ending
/// where its text completes its close.
#[test]
fn a_raw_value_reads_back_whole_whatever_text_it_holds() {
    let tok = bytes_tok();
    let mut tools = forecast_tools();
    tools[1]["function"]["parameters"]["properties"]["query"] = json!({"type": "string"});
    let body = json!({"tools": tools, "tool_choice":
        {"type": "function", "function": {"name": "search"}}});
    let value = "<!DOCTYPE html>\n<html><p>a < b</p></html>\ncat <<'EOF' > x.sh\n\
                 </para </arg_val <|tool_arg:e </tool_cal </ernie:tool </atem:invo <|eo é｜\nEOF";
    for format in [
        QWEN,
        QWEN_COMPACT,
        GLM,
        LINES,
        SOLAR,
        HY4,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::MuseSpark,
        ToolFormat::ErnieXml,
    ] {
        let text = markup(format)[1].replace("cats", value);
        let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let mut p = params(Some(c), ThinkEntry::Closed);
        p.n_predict = 2000;
        let o = run_read(&tok, &p, &ids(&tok, &text)).0;
        assert_eq!(o.content, text, "{format:?}");
        assert_eq!(
            scanned(format, &tools, &o.content),
            vec![("search".to_owned(), json!({"query": value, "deep": false}))],
            "{format:?}"
        );
    }
}

/// The tag before a raw value is forced without its last token, which the
/// value's first token writes: a piece that joins the tag's end to the
/// value's start (`">/`, `"><`), as the model's own tokenization writes the
/// two, is taken, and the call reads back the same.
#[test]
fn a_raw_values_first_token_may_join_the_tag_before_it() {
    let pieces = Arc::new(PieceTok(&["\">", "\">/", "\"><"]));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    let mut tools = forecast_tools();
    tools[1]["function"]["parameters"]["properties"]["query"] = json!({"type": "string"});
    let body = json!({"tools": tools, "tool_choice":
        {"type": "function", "function": {"name": "search"}}});
    for (format, value, joined) in [
        (ToolFormat::ErnieXml, "/root/x/index.html", "\">/"),
        (ToolFormat::ErnieXml, "<!DOCTYPE html>", "\"><"),
        (ToolFormat::Dsml(Spelling::Spaced), "/root", "\">/"),
    ] {
        let text = markup(format)[1].replace("cats", value);
        let want = ids(&tok, &text);
        assert!(want.contains(&pieces.piece(joined)), "{text}");
        let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let mut p = params(Some(c), ThinkEntry::Closed);
        p.n_predict = 2000;
        let o = run_read(&tok, &p, &want).0;
        assert_eq!(o.tokens, with_eos(&tok, want), "{format:?} {value}");
        assert_eq!(
            scanned(format, &tools, &o.content),
            vec![("search".to_owned(), json!({"query": value, "deep": false}))],
            "{format:?}"
        );
    }
}

/// A raw value's token may hold value text and the start of its close, or
/// the close and the text after it, and is taken where the call goes on as
/// its text says; one that completes the close and goes on with text the call
/// does not hold is refused. A tail that starts the close and breaks off (`<`
/// before `</parameter>`) is the value's text, at its length limit too.
#[test]
fn a_raw_values_token_may_cross_its_close() {
    let format = ToolFormat::ErnieXml;
    for (pieces, value, max, bad) in [
        (&["</parameter></"][..], "cats", None, None),
        (&["s</par"][..], "cats", Some(4), None),
        (&[][..], "cats <", Some(6), None),
        (
            &["</parameter>x"][..],
            "cats",
            Some(6),
            Some("</parameter>x"),
        ),
    ] {
        let pieces = Arc::new(PieceTok(pieces));
        let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
        let mut tools = forecast_tools();
        let mut query = json!({"type": "string"});
        if let Some(m) = max {
            query["maxLength"] = json!(m);
        }
        tools[1]["function"]["parameters"]["properties"]["query"] = query;
        let body = json!({"tools": tools, "tool_choice":
            {"type": "function", "function": {"name": "search"}}});
        let text = markup(format)[1].replace("cats", value);
        let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{value}: {e}"));
        let o = match bad {
            None => {
                let want = ids(&tok, &text);
                if let Some(p) = pieces.0.first() {
                    assert!(want.contains(&pieces.piece(p)), "{text}");
                }
                let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
                assert_eq!(o.tokens, with_eos(&tok, want), "{value}");
                o
            }
            Some(p) => {
                let want = ids(
                    &tok,
                    &text.replacen("cats</parameter>", "cats</parameter>x", 1),
                );
                let bad = pieces.piece(p);
                assert!(want.contains(&bad), "{text}");
                let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
                assert!(!o.tokens.contains(&bad), "{}", o.content);
                o
            }
        };
        let calls = scanned(format, &tools, &o.content);
        assert_eq!(calls.len(), 1, "{}", o.content);
        let q = calls[0].1["query"].as_str().expect("a string");
        match bad {
            None => assert_eq!(q, value),
            Some(_) => assert!(q.starts_with("cats"), "{q:?}"),
        }
    }
}

/// ERNIE 5.5's renderer writes a call's keys sorted, so the program walks the
/// parameters in key order, each optional one left out or written in its
/// place: here an optional key that sorts before a required string value.
#[test]
fn ernie_walks_a_calls_parameters_in_key_order() {
    let tok = bytes_tok();
    let body = call_body(&json!({"type": "object", "properties": {
        "pattern": {"type": "string"}, "glob": {"type": "string"}, "path": {"type": "string"}},
        "required": ["pattern", "path"]}));
    let open = "<ernie:tool_call>\n<invoke name=\"f\">";
    let close = "</invoke>\n</ernie:tool_call>";
    let glob = "<parameter name=\"glob\">*.rs</parameter>";
    let rest =
        "<parameter name=\"path\">src</parameter><parameter name=\"pattern\">fn main</parameter>";
    for (text, args) in [
        (
            format!("{open}{glob}{rest}{close}"),
            json!({"glob": "*.rs", "path": "src", "pattern": "fn main"}),
        ),
        (
            format!("{open}{rest}{close}"),
            json!({"path": "src", "pattern": "fn main"}),
        ),
    ] {
        let c = build(&tok, ToolFormat::ErnieXml, &body).expect("served");
        let want = ids(&tok, &text);
        let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
        assert_eq!(o.tokens, with_eos(&tok, want), "{}", o.content);
        assert_eq!(
            scanned(ToolFormat::ErnieXml, &body["tools"], &o.content),
            vec![("f".to_owned(), args)]
        );
    }
}

/// A JSON string in a reply of its own is not inside any markup, so it may
/// hold a `<`: code and HTML in a `response_format` string come out whole,
/// whatever the chat format.
#[test]
fn a_response_format_string_may_hold_an_angle_bracket() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "code": {"type": "string", "maxLength": 40}}});
    let code = "for (i = 0; i < n; i++) </p>";
    let text = format!(r#"{{"code": "{code}"}}"#);
    for format in FORMATS {
        let c = build(&tok, format, &schema_body(&schema)).expect("served");
        let o = run(&tok, Some(c), ThinkEntry::Closed, &ids(&tok, &text));
        assert_eq!(o.content, text, "{format:?}");
        let v: Value = serde_json::from_str(&o.content).expect("JSON");
        assert_eq!(v, json!({"code": code}), "{format:?}");
    }
}

/// The request's chat parser, with its format and parameter types.
pub(super) fn parser(format: ToolFormat, tools: &Value) -> ChatParser {
    let scan = match format {
        ToolFormat::Hermes => Tools::Hermes,
        ToolFormat::QwenXml(framing) => Tools::QwenXml(framing, ParamKinds::of_tools(Some(tools))),
        ToolFormat::KvMarkup(spelling) => {
            Tools::KvMarkup(spelling, ArgTypes::of_tools(Some(tools)))
        }
        ToolFormat::Dsml(spelling) => Tools::Dsml(spelling),
        ToolFormat::MuseSpark => {
            Tools::MuseSpark(crate::museatem::ToolNames::of_tools(Some(tools)))
        }
        ToolFormat::Mistral => Tools::Mistral,
        ToolFormat::Inkling => Tools::Inkling,
        ToolFormat::ErnieXml => Tools::ErnieXml(ArgTypes::of_tools(Some(tools))),
        ToolFormat::ErgoCall => Tools::ErgoCall,
        ToolFormat::Unparsed => unreachable!("no markup"),
    };
    ChatParser::with_tools("", ReasoningFormat::None, Some(scan))
}

/// The content and call count read by the request's parser.
fn parsed(format: ToolFormat, tools: &Value, text: &str) -> Result<(String, usize), MarkupError> {
    let mut p = parser(format, tools);
    let (a, b) = (p.try_push(text, &[])?, p.try_finish()?);
    Ok((
        format!("{}{}", a.content, b.content),
        a.calls.len() + b.calls.len(),
    ))
}

/// A `response_format` beside tools the parser scans for: the reply is
/// scanned for each format's opening tag, so a free string cannot spell it and
/// the reply reads back as content with no call. With `tool_choice` "none"
/// nothing scans the reply and the string may hold a `<`.
#[test]
fn a_response_string_beside_scanned_tools_cannot_open_a_call() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "code": {"type": "string", "maxLength": 100}}});
    let blocks = [
        (ToolFormat::Hermes, "<tool_call></tool_call>"),
        (QWEN, "<tool_call></tool_call>"),
        (QWEN_COMPACT, "<tool_call></tool_call>"),
        (GLM, "<tool_call></tool_call>"),
        (LINES, "<tool_call></tool_call>"),
        (SOLAR, "<|tool_call:start|><|tool_call:end|>"),
        (
            ToolFormat::Dsml(Spelling::Joined),
            "<｜DSML｜tool_calls></｜DSML｜tool_calls>",
        ),
        (
            ToolFormat::Dsml(Spelling::Spaced),
            "<｜DSML｜ calls></｜DSML｜ calls>",
        ),
        (ToolFormat::ErgoCall, "<ctrl3><ctrl4>"),
    ];
    let mut bad = Vec::new();
    for (format, block) in blocks {
        let mut want = ids(&tok, r#"{"code": ""#);
        want.extend(
            block
                .bytes()
                .map(|b| BYTES + u32::from(b))
                .cycle()
                .take(300),
        );
        for choice in ["auto", "none"] {
            let mut body = schema_body(&schema);
            body["tools"] = forecast_tools();
            body["tool_choice"] = json!(choice);
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            if choice == "none" {
                assert!(o.content.contains('<'), "{format:?}: {}", o.content);
                continue;
            }
            match parsed(format, &body["tools"], &o.content) {
                Ok((content, 0)) if content == o.content => {}
                Ok((_, calls)) => bad.push(format!("{format:?}: {calls} call(s) in {}", o.content)),
                Err(e) => bad.push(format!("{format:?}: {e}")),
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// An id the program fixes is taken without its row: the only child of a
/// choice's node and every forced id ask the engine for none, the decisions
/// and the stop ask for one, and a request that wants probabilities reads
/// every row.
#[test]
fn a_fixed_id_asks_for_no_row() {
    let tok = bytes_tok();
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &schema_body(&json!({"type": "boolean"})),
    )
    .expect("served");
    let want = ids(&tok, "true");
    // t or f; then r, u, e, each the only child of its node; then a stop.
    let mut p = params(Some(c), ThinkEntry::Closed);
    let (o, read) = run_read(&tok, &p, &want);
    assert_eq!(o.content, "true");
    assert_eq!(read, [true, false, false, false, true]);
    p.logprobs = Some(Probs::new(1, tok.n_vocab()));
    let (o, read) = run_read(&tok, &p, &want);
    assert_eq!(o.content, "true");
    assert_eq!(read, [true; 5]);
}

// The jump arm: a run of ids the program fixes is one prefill call, the step
// that closes it gives the next decision's row.

/// The prompt every jump test generates from: two ids, the first fed by the
/// prompt's call and the last by its step.
const PROMPT: &str = "hi";

/// An engine call after the prompt's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Prefill(usize),
    Next,
    /// [`Engine::next_after`] of this many ids: one call.
    NextAfter(usize),
}

/// What an engine was fed.
#[derive(Default)]
struct Seen {
    /// Every id fed since the last reset, in order.
    fed: Vec<u32>,
    calls: Vec<Call>,
}

/// Ids to raise in a row, by the ids generated so far where they are raised.
type Peaks = Vec<(Vec<u32>, Vec<(u32, f32)>)>;

/// An engine whose row is a function of the ids it has been fed and nothing
/// else: a pseudo-random floor of the whole context, and the `peaks` that name
/// ids to raise at an exact context (the ids generated so far). The same
/// context gives the same row whichever calls fed it, so the two arms meet the
/// same rows at the same decisions.
struct Scripted {
    tok: Arc<dyn Tokenizer>,
    seed: u64,
    peaks: Peaks,
    ctx_max: usize,
    seen: Arc<Mutex<Seen>>,
}

impl Scripted {
    fn row(&self, fed: &[u32]) -> Vec<f32> {
        let hash = fed.iter().fold(self.seed ^ 0xcbf2_9ce4_8422_2325, |h, &i| {
            (h ^ u64::from(i)).wrapping_mul(0x0100_0000_01b3)
        });
        let mut row: Vec<f32> = (0..self.tok.n_vocab() as u64)
            .map(|i| {
                let x = (hash ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .wrapping_mul(0xff51_afd7_ed55_8ccd);
                ((x >> 40) % 1000) as f32 * 0.004 - 2.0
            })
            .collect();
        let made = &fed[self.tok.encode(PROMPT).len()..];
        for (at, peaks) in &self.peaks {
            if at == made {
                for &(id, v) in peaks {
                    row[id as usize] = v;
                }
            }
        }
        row
    }
}

impl Engine for Scripted {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        let mut s = self.seen.lock().expect("seen");
        s.fed.extend_from_slice(ids);
        s.calls.push(Call::Prefill(ids.len()));
        Ok(())
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.fed_row(&[last], Call::Next, out)
    }
    /// One call whose row is the one `prefill` and `next` of the same ids
    /// leave: the row is a function of the ids fed.
    fn next_after(&mut self, ids: &[u32], out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.fed_row(ids, Call::NextAfter(ids.len()), out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.seen.lock().expect("seen").fed.clear();
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        self.ctx_max
    }
    fn describe(&self) -> String {
        "scripted".to_owned()
    }
}

impl Scripted {
    /// `ids` fed as the one call `call`, and the row after them.
    fn fed_row(
        &mut self,
        ids: &[u32],
        call: Call,
        out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let row = {
            let mut s = self.seen.lock().expect("seen");
            s.fed.extend_from_slice(ids);
            s.calls.push(call);
            self.row(&s.fed)
        };
        let best = sampling::argmax(&row);
        if let Some(out) = out {
            out.copy_from_slice(&row);
        }
        Ok(best)
    }
}

/// One generation from [`PROMPT`] on a [`Scripted`] engine, the jump arm on or
/// off, with the engine's calls after the prompt's step, the prompt's own
/// calls and the ids it was fed.
struct Ran {
    out: Outcome,
    calls: Vec<Call>,
    prompt: Vec<Call>,
    fed: Vec<u32>,
}

/// Where the prompt's calls end in `calls`: at its step, a `next` (the step
/// arm's) or a `next_after` (the jump arm's, which carries the call).
fn prompt_end(calls: &[Call]) -> usize {
    calls
        .iter()
        .position(|c| matches!(c, Call::Next | Call::NextAfter(_)))
        .expect("the prompt's step")
        + 1
}

/// What the `Scripted` engine of `seed` is asked, the jump arm `jump`, and
/// the request's `n_predict`.
fn scripted(
    tok: &Arc<dyn Tokenizer>,
    c: &Constraint,
    seed: u64,
    peaks: Peaks,
    jump: bool,
    n_predict: i64,
) -> Ran {
    let mut p = params(Some(c.clone()), ThinkEntry::Closed);
    p.n_predict = n_predict;
    scripted_in(tok, &p, seed, peaks, jump, 4096)
}

/// [`scripted`] of the request `p` on an engine whose context holds
/// `ctx_max` positions.
fn scripted_in(
    tok: &Arc<dyn Tokenizer>,
    p: &GenParams,
    seed: u64,
    peaks: Peaks,
    jump: bool,
    ctx_max: usize,
) -> Ran {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let mut slot = Slot::new(Box::new(Scripted {
        tok: Arc::clone(tok),
        seed,
        peaks,
        ctx_max,
        seen: Arc::clone(&seen),
    }))
    .schema_jump(jump);
    let out = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode(PROMPT),
        p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a generation");
    let s = seen.lock().expect("seen");
    let end = prompt_end(&s.calls);
    Ran {
        out,
        calls: s.calls[end..].to_vec(),
        prompt: s.calls[..end].to_vec(),
        fed: s.fed.clone(),
    }
}

// PIN(2026-10-20): the jump tail is not fed and names EOS;
// compare the cached prefix and stop class instead of full equality.
/// The ids a generation fed are the prompt's and every id it generated up to
/// the last one an engine call took, which no call fed: the stop, or the
/// last id under the bounds, or, past the program's last pick, the pick
/// itself (the jump arm's tail, [`crate::genloop::Jump`]'s `tail`, takes the
/// ids after it with no call). The prompt cache holds the answer up to there.
fn assert_fed_the_answer(tok: &Arc<dyn Tokenizer>, r: &Ran) {
    let mut want = tok.encode(PROMPT);
    let tail = r.out.timings.jump.map_or(0, |j| j.tail);
    let body = &r.out.tokens[..r.out.tokens.len() - tail - 1];
    want.extend_from_slice(body);
    assert_eq!(r.fed, want, "tail {tail}");
}

/// The jump arm's ids against the step arm's: the same but for a stop the
/// step arm picks from a row, which the jump arm's tail names (the
/// vocabulary's end of sequence).
fn assert_step_arms_ids(tok: &Arc<dyn Tokenizer>, jump: &Ran, step: &Ran, what: &str) {
    assert_eq!(jump.out.stop, step.out.stop, "{what}");
    assert_eq!(jump.out.content, step.out.content, "{what}");
    let (j, s) = (&jump.out.tokens, &step.out.tokens);
    assert_eq!(j.len(), s.len(), "{what}");
    if jump.out.stop == StopKind::Eos {
        assert_eq!(j[..j.len() - 1], s[..s.len() - 1], "{what}");
        assert!(tok.stops().contains(&s[s.len() - 1]), "{what}");
        assert_eq!(j[j.len() - 1], tok.eos(), "{what}: the tail names the stop");
    } else {
        assert_eq!(j, s, "{what}");
    }
}

/// A program of text parts compiled on `tok`.
fn compiled(tok: &Arc<dyn Tokenizer>, parts: &[Part]) -> Constraint {
    let vocab = Arc::new(Vocab::read(&**tok));
    let prog = program::compile(parts, &Env::new(&**tok, &vocab)).expect("a program");
    Constraint::new(prog, Vec::new(), tok.encode("</think>\n\n"), vocab)
}

/// The jump arm takes the ids the step arm takes, over programs that mix
/// forced text, choices (one-token and many-token options), free strings whose
/// end token absorbs the front of the text after it, and a tool call, on rows
/// that differ by seed; both feed the prompt cache the same ids.
#[test]
fn the_jump_arm_takes_the_step_arms_ids() {
    let merged: Arc<dyn Tokenizer> =
        Arc::new(Pieces(Arc::new(PieceTok(&["\", \"", "\"}", "\","]))));
    let schema = json!({"type": "object", "properties": {
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "tag": {"type": "string", "maxLength": 6},
        "day": {"type": "integer", "enum": [1, 2, 3]},
        "ok": {"type": "boolean"},
        "kind": {"const": "weather"},
        "note": {"type": "string", "maxLength": 5}}});
    let call = json!({"tools": forecast_tools(), "tool_choice": "required"});
    let mut spanned = 0;
    for (tok, format, body) in [
        (bytes_tok(), ToolFormat::Hermes, schema_body(&schema)),
        (
            Arc::clone(&merged),
            ToolFormat::Hermes,
            schema_body(&schema),
        ),
        (bytes_tok(), QWEN, call.clone()),
        (bytes_tok(), QWEN_COMPACT, call.clone()),
        (stop_tok(), GLM, call),
        (bytes_tok(), ToolFormat::Hermes, schema_body(&wide_schema())),
        (
            bytes_tok(),
            ToolFormat::Hermes,
            json!({"response_format": {"type": "json_object"}}),
        ),
    ] {
        let c = build(&tok, format, &body).expect("served");
        for seed in 0..8 {
            let step = scripted(&tok, &c, seed, Vec::new(), false, 400);
            let jump = scripted(&tok, &c, seed, Vec::new(), true, 400);
            assert_step_arms_ids(&tok, &jump, &step, &format!("{format:?} seed {seed}"));
            assert_fed_the_answer(&tok, &step);
            assert_fed_the_answer(&tok, &jump);
            let (js, ss) = (
                jump.out.timings.jump.unwrap(),
                step.out.timings.jump.unwrap(),
            );
            assert_eq!((js.decisions, js.free_steps), (ss.decisions, ss.free_steps));
            assert!(
                js.next_calls + js.prefill_calls + js.next_after_calls < ss.next_calls,
                "{format:?} seed {seed}"
            );
            spanned += js.spans;
        }
    }
    assert!(spanned > 0);
}

/// A whole number with nothing after it may end the answer: rows that favour
/// `7` and then the end give `7` and the end on both arms, for an integer, a
/// number and an `anyOf` of the two at the root.
#[test]
fn a_whole_root_number_may_end_the_answer() {
    let tok = bytes_tok();
    let seven = BYTES + u32::from(b'7');
    for schema in [
        json!({"type": "integer"}),
        json!({"type": "number"}),
        json!({"anyOf": [{"type": "integer"}, {"type": "number"}]}),
    ] {
        let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
        let peaks: Peaks = vec![
            (Vec::new(), vec![(seven, 10.0)]),
            (vec![seven], vec![(tok.eos(), 10.0)]),
        ];
        let step = scripted(&tok, &c, 0, peaks.clone(), false, 40);
        let jump = scripted(&tok, &c, 0, peaks, true, 40);
        for r in [&step, &jump] {
            assert_eq!(
                (r.out.content.as_str(), r.out.stop),
                ("7", StopKind::Eos),
                "{schema}"
            );
        }
        assert_step_arms_ids(&tok, &jump, &step, &schema.to_string());
    }
}

/// A first step's lead that a later step reverses: with p(a) = .6, p(b|a) =
/// p(d|a) = .5 and p(c) = .4, and a forced end after every option, greedy
/// takes a then b (the lowest id of a tie), a path of .3 against c's .4. The
/// pick is the masked argmax at each node, in both arms, not the option with
/// the largest probability.
#[test]
fn a_lead_that_reverses_later_still_picks_greedy() {
    let tok = bytes_tok();
    let at = |ch: char| BYTES + u32::from(u8::try_from(ch).expect("ascii"));
    let (a, b, c, d) = (at('a'), at('b'), at('c'), at('d'));
    let alt = |text: &str| program::Alt {
        text: text.to_owned(),
        then: Vec::new(),
    };
    let con = compiled(
        &tok,
        &[
            Part::Pick(vec![alt("ab"), alt("ad"), alt("c")]),
            Part::Text("xyz!".to_owned()),
        ],
    );
    let low = -20.0;
    let peaks = vec![
        (
            vec![],
            vec![(a, 0.6f32.ln()), (c, 0.4f32.ln()), (b, low), (d, low)],
        ),
        (vec![a], vec![(b, 0.5f32.ln()), (d, 0.5f32.ln())]),
    ];
    let want = with_eos(&tok, [vec![a, b], ids(&tok, "xyz!")].concat());
    for jump in [false, true] {
        let r = scripted(&tok, &con, 3, peaks.clone(), jump, 400);
        assert_eq!(r.out.tokens, want, "jump {jump}");
        assert_eq!(r.out.content, "abxyz!");
        assert_fed_the_answer(&tok, &r);
        let j = r.out.timings.jump.expect("a constrained request");
        assert_eq!(j.decisions, 2);
        // The text after the second pick is the jump arm's tail: its four
        // ids and the stop taken with no call, no span fed.
        assert_eq!((j.spans, j.tail), (0, 5 * usize::from(jump)));
    }
}

/// A free string's decode steps copy no walk: the jump arm looks along the
/// program for its tail only where an id is fixed or the program is spent, so
/// the copies a request makes do not grow with the string's length.
#[test]
fn a_free_strings_steps_copy_no_walk() {
    let tok = bytes_tok();
    let mut ran = Vec::new();
    for max in [4, 24] {
        let schema = json!({"type": "object", "properties": {
            "note": {"type": "string", "maxLength": max}}});
        let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
        let before = program::aheads();
        let r = scripted(&tok, &c, 1, Vec::new(), true, 400);
        let j = r.out.timings.jump.expect("a constrained request");
        ran.push((j.free_steps, program::aheads() - before));
    }
    let [(short, short_copies), (long, long_copies)] = ran[..] else {
        unreachable!("two lengths")
    };
    assert!(long >= short + 16, "free steps {short} and {long}");
    assert_eq!(long_copies, short_copies, "free steps {short} and {long}");
}

/// A forced call with eight functions of two enum arguments each, whose
/// options differ at their first byte (the shape of an agent's tool call),
/// on a vocabulary of one id a byte. With D the indices of the three
/// decisions in the call's text of E ids, the jump arm makes four calls a
/// request where the step arm makes E + 2 (a prefill of the prompt but its
/// last id, its step, and a step for every id of the call):
///
/// - the prompt's call carries the call's opening text,
///   `<tool_call>\n<function=` (D0 ids, the answer's lead): a prefill of the
///   prompt's 2 ids and D0 but the last, whose step's row reads the
///   function's decision;
/// - span 1: the function's first byte, just picked, then its name and the
///   markup up to the first argument's value, D1 - D0 ids, the last of them
///   stepped in the call: one `next_after` whose row reads that value;
/// - span 2: the value and the markup up to the second value, D2 - D1 ids,
///   one `next_after` whose row reads it;
/// - the tail: the E - D2 - 1 ids after the last decision and the stop,
///   E - D2 ids, taken with no call (the stop named, the end of sequence).
///
/// The cache then holds the answer up to the last decision, which no call
/// fed.
#[test]
fn a_forced_call_is_fed_in_the_planned_calls() {
    let tok = bytes_tok();
    let fun = |name: &str| {
        json!({"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
                "mode": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["color", "mode"]}}})
    };
    let tools: Vec<Value> = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    ]
    .iter()
    .map(|n| fun(n))
    .collect();
    let c = build(
        &tok,
        QWEN,
        &json!({"tools": tools, "tool_choice": "required"}),
    )
    .expect("served");
    let text = "<tool_call>\n<function=bravo>\n<parameter=color>\ngreen\n</parameter>\n\
                <parameter=mode>\nno\n</parameter>\n</function>\n</tool_call>";
    let want = ids(&tok, text);
    let e = want.len();
    // The decisions: the function's first byte, then each value's.
    let d = [
        text.find("bravo").unwrap(),
        text.find("green").unwrap(),
        text.find("no\n").unwrap(),
    ];
    // Rows that favour the call on its decisions (every other id is forced
    // or masked).
    let peaks: Vec<_> = d
        .iter()
        .map(|&at| (want[..at].to_vec(), vec![(want[at], 9.0)]))
        .collect();
    let step = scripted(&tok, &c, 1, peaks.clone(), false, 400);
    let jump = scripted(&tok, &c, 1, peaks, true, 400);
    for r in [&step, &jump] {
        assert_eq!(r.out.tokens, with_eos(&tok, want.clone()));
        assert_eq!(r.out.content, text);
        assert_fed_the_answer(&tok, r);
    }
    assert_eq!(step.prompt, [Call::Prefill(1), Call::Next]);
    assert_eq!(step.calls, vec![Call::Next; e]);
    assert_eq!(jump.prompt, [Call::Prefill(1 + d[0]), Call::Next]);
    assert_eq!(
        jump.calls,
        [Call::NextAfter(d[1] - d[0]), Call::NextAfter(d[2] - d[1])]
    );
    let (s, j) = (
        step.out.timings.jump.unwrap(),
        jump.out.timings.jump.unwrap(),
    );
    assert_eq!(
        (s.arm, s.spans, s.span_ids, s.prefill_calls, s.next_calls),
        (false, 0, 0, 0, e)
    );
    assert_eq!(
        (s.next_after_calls, s.lead, s.tail),
        (0, 0, 0),
        "the step arm"
    );
    assert_eq!(
        (j.arm, j.spans, j.span_ids, j.prefill_calls, j.next_calls),
        (true, 2, d[2] - d[0], 0, 0)
    );
    assert_eq!((j.next_after_calls, j.lead, j.tail), (2, d[0], e - d[2]));
    assert_eq!(
        (s.decisions, s.free_steps, j.decisions, j.free_steps),
        (3, 0, 3, 0)
    );
    let t = jump.out.timings.to_json();
    assert_eq!(t["constrained"]["arm"], "jump");
    assert_eq!(t["constrained"]["next_after_calls"], 2);
    assert_eq!(t["constrained"]["lead"], d[0]);
}

/// With the arm off a constrained request makes the step arm's calls and
/// only those: one step for every id it feeds, no prefill.
#[test]
fn the_jump_arm_off_makes_the_step_arms_calls() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let r = scripted(&tok, &c, 5, Vec::new(), false, 400);
    let fed = r.out.tokens.len() - 1;
    assert_eq!(r.calls, vec![Call::Next; fed]);
    let j = r.out.timings.jump.expect("a constrained request");
    assert_eq!(
        (j.arm, j.spans, j.span_ids, j.prefill_calls, j.next_calls),
        (false, 0, 0, 0, fed)
    );
    assert_eq!((j.next_after_calls, j.lead, j.tail), (0, 0, 0));
    assert_eq!(r.prompt, [Call::Prefill(1), Call::Next]);
    let on = scripted(&tok, &c, 5, Vec::new(), true, 400);
    assert_eq!(on.out.tokens, r.out.tokens);
    assert!(matches!(on.prompt[..], [Call::Prefill(n), Call::Next] if n > 1));
    assert!(on.calls.iter().any(|c| matches!(c, Call::NextAfter(_))));
    // Free text carries no counts.
    let plain = run(&tok, None, ThinkEntry::Closed, &ids(&tok, "ab"));
    assert!(plain.timings.jump.is_none());
    assert!(plain.timings.to_json().get("constrained").is_none());
}

/// A free string's end token takes the front of the text after it, and the
/// rest of that text is the next run's: the ids are those the text spells,
/// with the end token merged, none dropped and none repeated.
#[test]
fn a_free_strings_end_hands_the_rest_to_the_run() {
    const PIECE: &str = "\", \"";
    let pieces = Arc::new(PieceTok(&[PIECE, "\"}", "\","]));
    let merged = pieces.piece(PIECE);
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(pieces));
    let schema = json!({"type": "object", "properties": {
        "a": {"type": "string"}, "bb": {"type": "boolean"}, "c": {"type": "string"}},
        "required": ["a", "bb", "c"]});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
    let x = BYTES + u32::from(b'x');
    // The first string says `x` and ends on the merged piece; the rest of
    // `", "bb": ` is forced; the boolean says true; the second string ends at
    // once on `"}`.
    let mut made = ids(&tok, "{\"a\": \"");
    let at_free = made.len();
    made.push(x);
    made.push(merged);
    made.extend(ids(&tok, "bb\": "));
    let at_bool = made.len();
    made.extend(ids(&tok, "true, \"c\": \""));
    let at_end = made.len();
    let close = tok.encode("\"}")[0];
    // Each string's opening quote is the model's pick beside `"}`, which
    // joins it and a `}` (`a_json_strings_first_token_may_join_its_opening_quote`):
    // the rows raise the quote alone.
    let quote = made[at_free - 1];
    let peaks = vec![
        (made[..at_free - 1].to_vec(), vec![(quote, 9.0)]),
        (made[..at_end - 1].to_vec(), vec![(made[at_end - 1], 9.0)]),
        (made[..at_free].to_vec(), vec![(x, 9.0)]),
        (made[..=at_free].to_vec(), vec![(merged, 9.0)]),
        (made[..at_bool].to_vec(), vec![(made[at_bool], 9.0)]),
        (made[..at_end].to_vec(), vec![(close, 9.0)]),
    ];
    let mut want = made.clone();
    want.push(close);
    for jump in [false, true] {
        let r = scripted(&tok, &c, 2, peaks.clone(), jump, 400);
        assert_eq!(
            r.out.content, "{\"a\": \"x\", \"bb\": true, \"c\": \"\"}",
            "jump {jump}"
        );
        assert_eq!(r.out.tokens, with_eos(&tok, want.clone()), "jump {jump}");
        assert_fed_the_answer(&tok, &r);
    }
}

/// The ids a request may still generate and the positions the cache has left
/// bound a run: the jump arm stops where the step arm does, on the same ids.
#[test]
fn a_run_is_cut_at_the_budget_and_the_context() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let mut cut = 0;
    for n_predict in [1, 2, 3, 4, 7, 12, 33] {
        let step = scripted(&tok, &c, 4, Vec::new(), false, n_predict);
        let jump = scripted(&tok, &c, 4, Vec::new(), true, n_predict);
        assert_eq!(jump.out.tokens, step.out.tokens, "n_predict {n_predict}");
        assert_eq!(jump.out.stop, StopKind::Limit);
        assert_fed_the_answer(&tok, &step);
        assert_fed_the_answer(&tok, &jump);
        let j = jump.out.timings.jump.unwrap();
        cut += j.spans + j.lead;
    }
    assert!(cut > 0);
    let p = params(Some(c), ThinkEntry::Closed);
    for ctx_max in [3, 4, 5, 9, 20, 41] {
        let step = scripted_in(&tok, &p, 4, Vec::new(), false, ctx_max);
        let jump = scripted_in(&tok, &p, 4, Vec::new(), true, ctx_max);
        assert_eq!(jump.out.tokens, step.out.tokens, "ctx {ctx_max}");
        assert_eq!(jump.out.truncated, step.out.truncated, "ctx {ctx_max}");
        assert_fed_the_answer(&tok, &step);
        assert_fed_the_answer(&tok, &jump);
        assert!(jump.fed.len() <= ctx_max);
    }
}

/// A penalized request's draws count the fixed ids before them: the lead
/// `{"a": "` holds `a` and the later run `", "c": "` holds `c`, so rows that
/// favour `a` over `b` and then `c` over `d` give `b` and `d` under a repeat
/// penalty of 2, the jump arm on or off.
#[test]
fn a_penalty_counts_the_fixed_ids_before_a_decision() {
    let tok = bytes_tok();
    let pair = |x: &str, y: &str| json!({"type": "string", "enum": [x, y]});
    let schema = json!({"type": "object",
        "properties": {"a": pair("a", "b"), "c": pair("c", "d")},
        "required": ["a", "c"]});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&schema)).expect("served");
    let byte = |b: u8| BYTES + u32::from(b);
    let favour = |hi: u8, lo: u8| vec![(byte(hi), 10.0), (byte(lo), 9.0)];
    // The second decision's rows follow either first pick, so each run's
    // count is seen apart from the other's.
    let peaks: Peaks = vec![
        (ids(&tok, "{\"a\": \""), favour(b'a', b'b')),
        (ids(&tok, "{\"a\": \"a\", \"c\": \""), favour(b'c', b'd')),
        (ids(&tok, "{\"a\": \"b\", \"c\": \""), favour(b'c', b'd')),
    ];
    let mut p = params(Some(c), ThinkEntry::Closed);
    p.sampling.repeat_penalty = 2.0;
    for jump in [false, true] {
        let r = scripted_in(&tok, &p, 0, peaks.clone(), jump, 4096);
        assert_eq!(r.out.content, r#"{"a": "b", "c": "d"}"#, "jump {jump}");
    }
}

/// A run of fixed ids fed in calls of a quantum asks the sink between the
/// calls, as a prompt's calls do: a client that went away ends the generation
/// at the next call with the rest of the run unfed, and one that stays gets
/// the whole run.
#[test]
fn a_run_fed_in_quanta_asks_the_sink_between_calls() {
    let tok = bytes_tok();
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&weather_schema())).expect("served");
    let run = |gone_at: usize| {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let mut slot = Slot::new(Box::new(Scripted {
            tok: Arc::clone(&tok),
            seed: 4,
            peaks: Vec::new(),
            ctx_max: 4096,
            seen: Arc::clone(&seen),
        }))
        .schema_jump(true);
        let p = params(Some(c.clone()), ThinkEntry::Closed);
        let mut asked = 0;
        let (r, timings) = generate_in_quanta(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode(PROMPT),
            &p,
            NonZeroUsize::new(2),
            &mut |ev| {
                if matches!(ev, Event::Text("", _, _)) {
                    asked += 1;
                    if asked == gone_at {
                        return Err(io::Error::new(io::ErrorKind::BrokenPipe, "gone"));
                    }
                }
                Ok(())
            },
            &mut |_| {},
        );
        assert_eq!(
            timings.n_past,
            slot.held_of(0).len(),
            "the positions the request reports are the cache's: gone_at {gone_at}"
        );
        let calls = seen.lock().expect("seen").calls.clone();
        (r, asked, calls[prompt_end(&calls)..].to_vec())
    };
    let (whole, asked, calls) = run(usize::MAX);
    whole.expect("a client that stays gets the answer");
    assert!(
        asked > 2,
        "the first run is fed in several calls: asked {asked}"
    );
    assert!(calls.len() > 2);
    let (gone, asked, calls) = run(2);
    assert!(
        matches!(gone, Err(GenError::Client(_))),
        "a failed sink ends the generation"
    );
    assert_eq!(asked, 2);
    assert_eq!(
        calls,
        vec![Call::Prefill(2); 2],
        "no call after the failed one"
    );
}

/// The suite's median request (`ko-06`: an intent of four options and a
/// boolean, Q = 2) as the program compiles it on Qwen's vocabulary,
/// `F[4] P{4} F[6] P{2} F[1]` — `{"` `intent` `":` ` "`, the option, `",`
/// ` "` `ang` `ry` `":` ` `, the boolean, `}` — on a vocabulary of those
/// pieces, its rows raising `refund` and `true`. The two arms of one seed;
/// the answer is 13 ids and the stop.
///
/// The engine calls a request, the prompt's included (prompt = 2 ids):
///
/// | arm | calls | count |
/// |---|---|---|
/// | step | `prefill(1)`, 14 `next` | 14 next + 1 prefill |
/// | jump at b0705d908 | `prefill(1)`, `next`, `prefill(3)`, `next`, `prefill(6)`, `next`, `next`, `next` | 5 next + 3 prefill (2 spans) |
/// | + L1 lead | `prefill(5)`, `next`, `prefill(6)`, `next`, `next`, `next` | 4 next + 2 prefill |
/// | + L2 no tail | `prefill(5)`, `next`, `prefill(6)`, `next` | 2 next + 2 prefill |
/// | + L3 `next_after` | `prefill(5)`, `next`, `next_after(7)` | 1 next + 1 prefill (the prompt's) + 1 next_after |
fn ko06(jump: bool) -> Ran {
    const PIECES_KO06: &[&str] = &[
        "{\"", "intent", "\":", " \"", "cancel", "other", "refund", "tracking", "\",", "ang", "ry",
        "true", "false", "}",
    ];
    let pieces = Arc::new(PieceTok(PIECES_KO06));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    let alt = |text: &str| program::Alt {
        text: text.to_owned(),
        then: Vec::new(),
    };
    let con = compiled(
        &tok,
        &[
            Part::Text("{\"intent\": \"".to_owned()),
            Part::Pick(["cancel", "other", "refund", "tracking"].map(alt).to_vec()),
            Part::Text("\", \"angry\": ".to_owned()),
            Part::Pick(["true", "false"].map(alt).to_vec()),
            Part::Text("}".to_owned()),
        ],
    );
    let lead = ids(&tok, "{\"intent\": \"");
    let mid = ids(&tok, "{\"intent\": \"refund\", \"angry\": ");
    assert_eq!((lead.len(), mid.len()), (4, 11), "the program's shape");
    let peaks = vec![
        (lead, vec![(pieces.piece("refund"), 9.0)]),
        (mid, vec![(pieces.piece("true"), 9.0)]),
    ];
    let r = scripted(&tok, &con, 6, peaks, jump, 400);
    assert_eq!(r.out.content, "{\"intent\": \"refund\", \"angry\": true}");
    assert_eq!(r.out.tokens.len(), 14);
    assert_fed_the_answer(&tok, &r);
    r
}

/// L1: the jump arm's prompt call carries the answer's lead, the four ids
/// before the first pick, and the step of the lead's last id is the row the
/// first pick reads: no call runs between the prompt's and the first pick,
/// and the prompt's calls feed the prompt's 2 ids and the lead.
/// FAIL-first: a `take_lead` that returns no id (b0705d908's prompt call)
/// feeds 2 ids and spends a step and a span on the lead.
#[test]
fn the_prompt_call_carries_the_lead() {
    let (step, jump) = (ko06(false), ko06(true));
    assert_step_arms_ids(&bytes_tok(), &jump, &step, "ko-06");
    let j = jump.out.timings.jump.expect("a constrained request");
    assert_eq!(j.lead, 4);
    let fed: usize = jump
        .prompt
        .iter()
        .map(|c| match *c {
            Call::Prefill(n) | Call::NextAfter(n) => n,
            Call::Next => 1,
        })
        .sum();
    assert_eq!(fed, 2 + 4, "{:?}", jump.prompt);
    // The first call after the prompt's feeds the first pick, `refund`.
    assert_eq!(jump.fed[2 + 4], step.out.tokens[4]);
    assert_eq!(step.out.timings.jump.expect("constrained").lead, 0);
}

/// L2: after the last pick nothing is fed or stepped: `}` and the stop are
/// the tail, taken with no call, the stop named (the end of sequence); the
/// cache holds the answer up to the last pick, 2 + 11 ids. FAIL-first: a
/// `tail_id` that never starts the tail (b0705d908) steps the pick and `}`,
/// two `next` more.
#[test]
fn nothing_is_fed_after_the_last_pick() {
    let jump = ko06(true);
    let j = jump.out.timings.jump.expect("a constrained request");
    assert_eq!(j.tail, 2);
    assert_eq!(jump.fed.len(), 2 + 11);
    assert_eq!(jump.out.tokens.last(), Some(&jump_eos()));
    assert_eq!(jump.out.stop, StopKind::Eos);
    assert_eq!(j.next_calls, 0, "{:?}", jump.calls);
}

/// The end of sequence of every vocabulary these tests build.
fn jump_eos() -> u32 {
    bytes_tok().eos()
}

/// L3: a span and the step that closes it are one `next_after`: the request
/// is the prompt's call, `prefill(5)` and `next` (the prompt and the lead,
/// whose step's row reads `refund`; a prompt call takes its checkpoints, so
/// it stays a prefill), and `next_after(7)` (`refund` and the six ids up to
/// the boolean, whose row reads `true`). The step arm is 15 calls.
/// FAIL-first: a span that never closes (b0705d908) makes `prefill(6)` and
/// `next` after the prompt's call.
#[test]
fn a_span_and_its_step_are_one_call() {
    let (step, jump) = (ko06(false), ko06(true));
    assert_eq!(step.prompt.len() + step.calls.len(), 15);
    assert_eq!(jump.prompt, [Call::Prefill(5), Call::Next]);
    assert_eq!(jump.calls, [Call::NextAfter(7)]);
    let j = jump.out.timings.jump.expect("a constrained request");
    assert_eq!(
        (
            j.spans,
            j.span_ids,
            j.next_calls,
            j.prefill_calls,
            j.next_after_calls
        ),
        (1, 7, 0, 0, 1)
    );
    assert_eq!(j.decisions, 2);
}

/// A think or call tag the vocabulary holds as one special token is markup
/// only where that token wrote it. Generated in ordinary ids, `</think>` and
/// `<tool_call>` stay in the reasoning, a whole copied call stays content and a
/// leading `<think>` opens no span, whole and streamed alike, while the special
/// ids end the span and open and close the call. The think budget reads the
/// span the same way: the ordinary `</think>` leaves it open, so the spent
/// budget forces the special close.
#[test]
fn a_tag_spelled_in_ordinary_ids_is_text() {
    let pieces = Arc::new(PieceTok(&TAG_PIECES));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    let plain = |text: &str| -> Vec<u32> { text.bytes().map(|b| BYTES + u32::from(b)).collect() };
    let tools = json!([{"type": "function", "function": {"name": "f",
        "parameters": {"type": "object", "properties": {}}}}]);
    let parser = |prompt: &str, format| {
        let tools = match format {
            ToolFormat::Hermes => Tools::Hermes,
            ToolFormat::QwenXml(framing) => {
                Tools::QwenXml(framing, ParamKinds::of_tools(Some(&tools)))
            }
            ToolFormat::KvMarkup(spelling) => {
                Tools::KvMarkup(spelling, ArgTypes::of_tools(Some(&tools)))
            }
            _ => unreachable!("the call formats with special tags"),
        };
        ChatParser::with_tools(prompt, ReasoningFormat::Deepseek, Some(tools))
            .for_template(format)
            .reading_specials(&*tok)
    };
    // The message of `want` generated after `prompt`, whole and streamed.
    let parsed = |prompt: &str, entry: ThinkEntry, want: &[u32], format| {
        let mut events: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
        let mut slot = Slot::new(Box::new(Rows {
            tok: Arc::clone(&tok),
            want: want.to_vec(),
            k: 0,
            read: Arc::default(),
        }));
        let o = generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            &params(None, entry),
            &mut |ev| {
                if let Event::Text(text, specials, _) = ev {
                    events.push((text.to_owned(), specials.to_vec()));
                }
                Ok(())
            },
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("a generation");
        assert_eq!(o.tokens, with_eos(&tok, want.to_vec()));
        let mut whole = parser(prompt, format).keeping_cut_call();
        whole
            .try_push(&o.content, &o.specials)
            .and_then(|_| whole.try_finish())
            .expect("the whole generation parses");
        let mut stream = parser(prompt, format).streaming_calls();
        for (text, specials) in &events {
            stream.try_push(text, specials).expect("a piece parses");
        }
        stream.try_finish().expect("the stream parses");
        assert_eq!(whole.message(), stream.message());
        (o, whole.message().clone())
    };
    for (format, open, close, call) in [
        (QWEN, CALL_OPEN, CALL_CLOSE, "\n<function=f>\n</function>\n"),
        (
            ToolFormat::Hermes,
            CALL_OPEN,
            CALL_CLOSE,
            "\n{\"name\":\"f\",\"arguments\":{}}\n",
        ),
        (GLM, CALL_OPEN, CALL_CLOSE, "f"),
        (LINES, CALL_OPEN, CALL_CLOSE, "f\n"),
        (SOLAR, CALL_SPECIALS[2], CALL_SPECIALS[3], "f\n"),
    ] {
        let quoted = format!("quote </think> and {open}");
        let copied = format!("{open}{call}{close}\n");
        let mut want = plain(&quoted);
        want.extend(ids(&tok, "</think>\n\n"));
        want.extend(plain(&copied));
        want.push(pieces.piece(open));
        want.extend(plain(call));
        want.push(pieces.piece(close));
        let (o, m) = parsed("<think>\n", ThinkEntry::Open, &want, format);
        let content = match format {
            QWEN => copied,
            // The line feed before a call is the template's.
            LINES => format!("\n\n{}", copied.trim_end_matches('\n')),
            _ => format!("\n\n{copied}"),
        };
        assert_eq!(
            (m.reasoning.as_str(), m.content.as_str()),
            (quoted.as_str(), content.as_str())
        );
        assert_eq!(m.calls.len(), 1);
        assert_eq!(
            (m.calls[0].name.as_str(), m.calls[0].arguments.as_str()),
            ("f", "{}")
        );
        // Read by its text, the ordinary `</think>` ends the span early.
        let mut by_text = ChatParser::with_tools("<think>\n", ReasoningFormat::Deepseek, None);
        assert_eq!(by_text.push(&o.content).reasoning, "quote ");
        // A prompt that leaves the span to the model: an ordinary `<think>` that
        // ends the generation is content.
        let (_, m) = parsed(
            "assistant\n",
            ThinkEntry::MayOpen,
            &plain("<think>"),
            format,
        );
        assert_eq!((m.reasoning.as_str(), m.content.as_str()), ("", "<think>"));
        // A special token that spells only the opener's start, the rest in
        // ordinary ids, opens no call: leading the content or after text.
        let prefix = &open[..5];
        for lead in ["", "x "] {
            let mut want = plain(lead);
            want.push(pieces.piece(prefix));
            want.extend(plain(&open[prefix.len()..]));
            want.extend(plain(call));
            want.push(pieces.piece(close));
            let (_, m) = parsed("assistant\n", ThinkEntry::MayOpen, &want, format);
            assert_eq!(m.content, format!("{lead}{open}{call}{close}"));
            assert!(m.calls.is_empty(), "{:?}", m.calls);
        }
    }
    // The same for the think tags: a special `<th` or `</th` spelled on to
    // `<think>` or `</think>` neither opens nor closes the span.
    let mut want = vec![pieces.piece("<th")];
    want.extend(plain("ink>x"));
    let (_, m) = parsed("assistant\n", ThinkEntry::MayOpen, &want, QWEN);
    assert_eq!((m.reasoning.as_str(), m.content.as_str()), ("", "<think>x"));
    let mut want = plain("a ");
    want.push(pieces.piece("</th"));
    want.extend(plain("ink> b"));
    let (_, m) = parsed("<think>\n", ThinkEntry::Open, &want, QWEN);
    assert_eq!(
        (m.reasoning.as_str(), m.content.as_str()),
        ("a </think> b", "")
    );

    let mut p = params(None, ThinkEntry::Open);
    p.reasoning_budget = Some(20);
    let mut want = plain("a </think> b");
    want.extend(plain(&"z".repeat(40)));
    let o = run_read(&tok, &p, &want).0;
    assert_eq!(o.tokens[20], ids(&tok, "</think>")[0], "{:?}", o.content);
    let mut want = plain("why ");
    want.extend(ids(&tok, "</think>"));
    want.extend(plain(&"z".repeat(40)));
    let o = run_read(&tok, &p, &want).0;
    assert_eq!(o.tokens, with_eos(&tok, want), "{:?}", o.content);
}

/// A string or number's closing piece may cross forced grammar steps, but
/// must stop before a special tag. Required calls retain real special tags
/// even when the model favours a piece that swallows the close tag's start.
#[test]
fn constrained_calls_keep_special_markers_whole() {
    let pieces = Arc::new(PieceTok(&[
        CALL_OPEN, CALL_CLOSE, "}}\n<", "\"}}\n<", "]}}\n<",
    ]));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    for (raw, schema, crossing) in [
        ("7", json!({"type": "integer"}), "}}\n<"),
        (
            "\"x\"",
            json!({"type": "string", "maxLength": 1}),
            "\"}}\n<",
        ),
        (
            "[7]",
            json!({"type": "array", "items": {"type": "integer"}}),
            "]}}\n<",
        ),
    ] {
        let body = call_body(&json!({"type": "object", "properties": {"n": schema}}));
        let text = format!(
            "{CALL_OPEN}\n{{\"name\": \"f\", \"arguments\": {{\"n\": {raw}}}}}\n{CALL_CLOSE}"
        );
        assert!(
            tok.encode(&text).contains(&pieces.piece(CALL_CLOSE)),
            "canonical encoding preserves the special"
        );
        let before = text.len() - CALL_CLOSE.len() - (crossing.len() - 1);
        let mut want = tok.encode(&text[..before]);
        want.push(pieces.piece(crossing));
        want.extend(tok.encode(&CALL_CLOSE[1..]));
        let mut slot = Slot::new(Box::new(Rows {
            tok: Arc::clone(&tok),
            want,
            k: 0,
            read: Arc::default(),
        }))
        .schema_jump(false);
        let mut p = params(
            Some(build(&tok, ToolFormat::Hermes, &body).expect("required call")),
            ThinkEntry::Closed,
        );
        p.logit_bias = (*b"}\"]").map(|b| (BYTES + u32::from(b), 4.0)).to_vec();
        let mut events = Vec::new();
        let o = generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            &p,
            &mut |ev| {
                if let Event::Text(text, specials, _) = ev {
                    events.push((text.to_owned(), specials.to_vec()));
                }
                Ok(())
            },
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("constrained generation");
        assert_eq!(o.stop, StopKind::Eos, "{}", o.content);
        assert!(
            o.tokens.contains(&pieces.piece(CALL_CLOSE)),
            "{}",
            o.content
        );
        let parser = || {
            ChatParser::with_tools("assistant\n", ReasoningFormat::None, Some(Tools::Hermes))
                .reading_specials(&*tok)
        };
        let mut whole = parser();
        whole.try_push(&o.content, &o.specials).expect("whole call");
        whole.try_finish().expect("whole call closes");
        let mut stream = parser().streaming_calls();
        for (text, specials) in events {
            stream.try_push(&text, &specials).expect("call piece");
        }
        stream.try_finish().expect("streamed call closes");
        assert_eq!(whole.message(), stream.message(), "whole and stream agree");
        let calls = &whole.message().calls;
        assert_eq!(calls.len(), 1, "{}", o.content);
        assert_eq!(calls[0].name, "f", "the requested function");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).expect("arguments"),
            json!({"n": serde_json::from_str::<Value>(raw).expect("expected value")}),
            "{raw}"
        );
    }
}

/// A special opener needs a special close. In Qwen XML an ordinary close
/// after the function is unexpected markup; in Hermes it leaves the call open.
#[test]
fn an_ordinary_call_close_cannot_close_a_special_call() {
    let tok = Pieces(Arc::new(PieceTok(&CALL_SPECIALS)));
    let tools = json!([{"type": "function", "function": {"name": "f",
        "parameters": {"type": "object", "properties": {}}}}]);
    for (tools, open, close, body, expected) in [
        (
            Tools::QwenXml(Framing::Lines, ParamKinds::of_tools(Some(&tools))),
            CALL_OPEN,
            CALL_CLOSE,
            "\n<function=f>\n</function>\n",
            "expected </tool_call>",
        ),
        (
            Tools::Hermes,
            CALL_OPEN,
            CALL_CLOSE,
            "\n{\"name\":\"f\",\"arguments\":{}}\n",
            "not closed",
        ),
        (
            Tools::KvMarkup(KvSpelling::Glm, ArgTypes::of_tools(Some(&tools))),
            CALL_OPEN,
            CALL_CLOSE,
            "f",
            "not closed",
        ),
        (
            Tools::KvMarkup(KvSpelling::Solar, ArgTypes::of_tools(Some(&tools))),
            CALL_SPECIALS[2],
            CALL_SPECIALS[3],
            "f\n",
            "not closed",
        ),
    ] {
        let mut p = ChatParser::with_tools("assistant\n", ReasoningFormat::None, Some(tools))
            .reading_specials(&tok);
        p.try_push(open, &[(0, open.len())])
            .expect("the special opens a call");
        p.try_push(&format!("{body}{close}"), &[])
            .expect("a short error waits for end of generation");
        let error = p
            .try_finish()
            .expect_err("ordinary text cannot close a call");
        assert!(error.to_string().contains(expected), "{error}");
        assert!(p.message().calls.is_empty(), "no call closed");
    }
}

/// A stop prefix can hold one special back while a previous special is sent.
/// Its offset belongs only to the event that releases its text, whether a
/// later token breaks the stop prefix or the generation ends while it is held.
#[test]
fn a_held_special_is_reported_only_when_its_text_is_sent() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&[CALL_OPEN, CALL_CLOSE]))));
    for suffix in ["", "x"] {
        let text = format!("{CALL_OPEN}{CALL_OPEN}{suffix}");
        let want = tok.encode(&text);
        let mut slot = Slot::new(Box::new(Rows {
            tok: Arc::clone(&tok),
            want,
            k: 0,
            read: Arc::default(),
        }));
        let mut p = params(None, ThinkEntry::Closed);
        p.stop = vec![format!("{CALL_OPEN}!")];
        let mut sent = String::new();
        let mut offsets = Vec::new();
        let o = generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            &p,
            &mut |ev| {
                if let Event::Text(text, specials, _) = ev {
                    assert!(
                        specials.iter().all(|&(at, len)| at + len <= text.len()),
                        "{text:?}: {specials:?}"
                    );
                    offsets.extend(specials.iter().map(|&(at, len)| (sent.len() + at, len)));
                    sent.push_str(text);
                }
                Ok(())
            },
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("the stop prefix is never completed");
        assert_eq!(sent, text, "all held text is released");
        assert_eq!(o.content, text, "whole and streamed text agree");
        assert_eq!(
            offsets,
            vec![(0, CALL_OPEN.len()), (CALL_OPEN.len(), CALL_OPEN.len())],
            "each special is sent once"
        );
        assert_eq!(o.specials, offsets, "whole and streamed offsets agree");
    }
    let mut p = params(None, ThinkEntry::Closed);
    p.stop = vec![format!("x{CALL_OPEN}")];
    let want = tok.encode(&format!("{CALL_OPEN}x{CALL_OPEN}"));
    let o = run_read(&tok, &p, &want).0;
    assert_eq!(
        o.stop,
        StopKind::Word,
        "the second special completes the stop"
    );
    assert_eq!(o.content, CALL_OPEN, "the stop word is excluded");
    assert_eq!(
        o.specials,
        vec![(0, CALL_OPEN.len())],
        "the stopped special has no content offset"
    );
}

/// A forced call after a prompt that left the think span open follows the
/// model's own reasoning: every id before the special close is the model's
/// (an ordinary `</think>`, a special `</th` spelled on to one and a special
/// call opener among them), the close is taken and fed once, and only then
/// does the program pick the call, required and named alike, on both arms.
/// A JSON document still closes the span first
/// ([`an_open_think_span_is_closed_before_the_program`]).
#[test]
fn a_forced_call_follows_the_models_own_close() {
    let pieces = Arc::new(PieceTok(&TAG_PIECES));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    let plain = |text: &str| -> Vec<u32> { text.bytes().map(|b| BYTES + u32::from(b)).collect() };
    let mut want = plain("a </think> b");
    want.push(pieces.piece("</th"));
    want.extend(plain("ink> c "));
    want.push(pieces.piece(CALL_OPEN));
    want.extend(plain(" d"));
    let reasoning = tok.decode(&want);
    want.extend(ids(&tok, "</think>"));
    let peaks: Peaks = (0..want.len())
        .map(|i| (want[..i].to_vec(), vec![(want[i], 50.0)]))
        .collect();
    let tools = json!([
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object",
            "properties": {"n": {"type": "integer"}}, "required": ["n"]}}},
        {"type": "function", "function": {"name": "g", "parameters": {"type": "object",
            "properties": {}}}},
    ]);
    for (choice, named) in [
        (json!("required"), None),
        (
            json!({"type": "function", "function": {"name": "g"}}),
            Some("g"),
        ),
    ] {
        let body = json!({"tools": tools, "tool_choice": choice});
        let p = params(
            Some(build(&tok, QWEN, &body).expect("served")),
            ThinkEntry::Open,
        );
        let jump = scripted_in(&tok, &p, 7, peaks.clone(), true, 4096);
        let step = scripted_in(&tok, &p, 7, peaks.clone(), false, 4096);
        assert_step_arms_ids(&tok, &jump, &step, &format!("{choice}"));
        assert_fed_the_answer(&tok, &jump);
        assert_eq!(jump.out.tokens[..want.len()], want, "{}", jump.out.content);
        let mut m = ChatParser::with_tools(
            "<think>\n",
            ReasoningFormat::Deepseek,
            Some(Tools::QwenXml(
                Framing::Lines,
                ParamKinds::of_tools(Some(&tools)),
            )),
        )
        .for_template(QWEN)
        .following_reasoning()
        .reading_specials(&*tok);
        m.try_push(&jump.out.content, &jump.out.specials)
            .and_then(|_| m.try_finish())
            .expect("the answer parses");
        let m = m.message();
        assert_eq!(m.reasoning, reasoning, "{choice}");
        assert_eq!(m.calls.len(), 1, "{choice}: {}", jump.out.content);
        let name = m.calls[0].name.as_str();
        assert!(
            named.map_or(["f", "g"].contains(&name), |n| n == name),
            "{name}"
        );
    }
}

/// A held call's reasoning draws with the request's bias, greedy and
/// sampled, and a model that ends inside the span is a named error, not a
/// call.
#[test]
fn a_held_calls_reasoning_takes_the_bias_and_ends_by_name() {
    let tok = bytes_tok();
    let c = build(&tok, QWEN, &call_body(&json!({"type": "object"}))).expect("served");
    let mut p = params(Some(c), ThinkEntry::Open);
    let raised = BYTES + u32::from(b'c');
    p.logit_bias = vec![(raised, 20.0)];
    p.n_predict = 4;
    let mut want = ids(&tok, "ab");
    want.extend(ids(&tok, "</think>"));
    for temperature in [0.0, 0.1] {
        p.sampling.temperature = temperature;
        let o = run_read(&tok, &p, &want).0;
        assert_eq!(o.tokens, [raised; 4], "{temperature}: {}", o.content);
    }
    p.sampling.temperature = 0.0;
    p.logit_bias.clear();
    p.n_predict = 400;
    let mut slot = Slot::new(Box::new(Rows {
        tok: Arc::clone(&tok),
        want: ids(&tok, "x"),
        k: 0,
        read: Arc::default(),
    }));
    let ended = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode("hi"),
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    );
    assert!(
        matches!(ended, Err(GenError::Unclosed)),
        "{:?}",
        ended.err()
    );
}

/// A text close hands off only with ASCII whitespace after it and no
/// decoder tail. Stop prefixes and token limits cannot release an unchosen
/// suffix later; a matched stop discards the decoder tail as usual. The
/// production vocabulary decoder reads the merged pieces, including raw
/// incomplete and invalid UTF-8, on the step, jump and probabilities paths.
#[test]
fn a_merged_close_writes_nothing_outside_the_held_program() {
    use gguf::Value as Gguf;

    const CLOSE: &str = ThinkTags::SOLAR.close;
    const MERGED: &[&[u8]] = &[
        b"<|think:end|>\xC3",
        b"<|think:end|>\xFF",
        b"<|think:end|>\xC2\xA0",
        b"<|think:end|>x!",
        b"<|think:end|>x",
        b"<|think:end|>\n!\xC3",
        b"<|think:end|>\n!",
        b"<|think:end|>\n",
        b"!<|think:end|>x\xC3",
    ];
    let byte_chars = tokenizer::byte_to_cpt_table().map(|c| char::from_u32(c).unwrap());
    let tokens =
        SPECIALS
            .iter()
            .map(|s| Gguf::String((*s).to_owned()))
            .chain(byte_chars.iter().map(|c| Gguf::String(c.to_string())))
            .chain(MERGED.iter().map(|bytes| {
                Gguf::String(bytes.iter().map(|&b| byte_chars[usize::from(b)]).collect())
            }))
            .collect();
    let types = std::iter::repeat_n(Gguf::I32(3), SPECIALS.len())
        .chain(std::iter::repeat_n(Gguf::I32(1), 256 + MERGED.len()))
        .collect();
    let vocab = tokenizer::Tokenizer::from_keys(&[
        ("tokenizer.ggml.model".into(), Gguf::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Gguf::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Gguf::Array(tokens)),
        ("tokenizer.ggml.token_type".into(), Gguf::Array(types)),
        ("tokenizer.ggml.merges".into(), Gguf::Array(vec![])),
        ("tokenizer.ggml.bos_token_id".into(), Gguf::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Gguf::U32(1)),
    ])
    .expect("a byte vocabulary with raw merged pieces");
    let tok: Arc<dyn Tokenizer> = Arc::new(crate::vocab::Vocab::new(vocab).unwrap());
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &call_body(&json!({"type": "object"})),
    );
    let mut p = params(Some(c.expect("served")), ThinkEntry::Open);
    p.think = ThinkTags::SOLAR;
    let mut bad = Vec::new();
    for (piece, stop, word) in [
        (0, None, None),
        (1, None, None),
        (2, None, None),
        (3, Some("!"), None),
        (4, None, None),
        (4, Some("x!"), None),
        (8, Some("!"), Some("ab")),
        (5, Some("!"), Some("ab<|think:end|>\n")),
        (6, Some("!"), Some("ab<|think:end|>\n")),
        (7, None, Some("")),
        (7, Some("\n!"), Some("")),
        (7, Some("b<|think:end|>\n!"), Some("")),
        (7, Some("b<|think:end|>\n<"), Some("a")),
    ] {
        for (jump, probs) in [(false, false), (true, false), (false, true)] {
            for limit in [3, 400] {
                p.n_predict = limit;
                p.stop = stop.into_iter().map(str::to_owned).collect();
                p.logprobs = probs.then(|| Probs::new(0, tok.n_vocab()));
                let mut want = ids(&tok, "ab");
                want.push(PIECES + u32::try_from(piece).unwrap());
                let mut slot = Slot::new(Box::new(Rows {
                    tok: Arc::clone(&tok),
                    want,
                    k: 0,
                    read: Arc::default(),
                }))
                .schema_jump(jump);
                let mut sent = String::new();
                let o = generate(
                    &mut slot,
                    &sampling::reference_factory(),
                    &tok.encode("hi"),
                    &p,
                    &mut |ev| {
                        if let Event::Text(text, _, _) = ev {
                            sent.push_str(text);
                        }
                        Ok(())
                    },
                    &mut |_| {},
                    &mut Timings::default(),
                );
                let label =
                    format!("piece={piece} stop={stop:?} jump={jump} probs={probs} limit={limit}");
                let valid = match (word, &o) {
                    (None, Err(GenError::Constrained(super::StepError::NoAllowed { why, .. }))) => {
                        why == "the think span's close also wrote text outside the forced call's program"
                            && sent == "ab"
                            && p.logprobs.as_ref().is_none_or(|p| p.len() == 2)
                    }
                    (Some(""), Ok(o)) => {
                        let prefix = format!("ab{CLOSE}\n");
                        let expected = if limit == 3 {
                            prefix
                        } else {
                            format!("{prefix}{CALL_OPEN}")
                        };
                        o.content.starts_with(&expected)
                            && o.content == sent
                            && (limit != 3 || o.stop == StopKind::Limit)
                    }
                    (Some(content), Ok(o)) => {
                        // This stop needs a program token after the close.
                        let pending = stop == Some("b<|think:end|>\n<") && limit == 3;
                        let expected = if pending {
                            "ab<|think:end|>\n"
                        } else {
                            content
                        };
                        let end = if pending {
                            StopKind::Limit
                        } else {
                            StopKind::Word
                        };
                        o.stop == end && o.content == expected && sent == expected
                    }
                    _ => false,
                };
                if !valid {
                    bad.push(format!(
                        "{label}: {:?}; sent={sent:?}",
                        o.as_ref().map(|o| (&o.content, o.stop))
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Whether `v` is an integer as JSON writes one, `5.0` and `1e3` among them.
fn integer(v: &Value) -> bool {
    v.as_f64().is_some_and(|x| x.fract() == 0.0)
}

/// A `tool_choice: auto` request's call, watched: the free text before the
/// opener is the model's own, and once the opener arrives the arguments the
/// schema types an array cannot be written as a Python literal — the mask
/// refuses the first id the schema does not allow — where JSON passes and
/// the closed call parses back through the format's own scanner. The opener
/// spelled in ordinary tokens and the vocabulary's one special token for it
/// both open the program; under a vocabulary that holds the special token,
/// the same characters in ordinary tokens stay free text, as the scanner
/// reads them.
#[test]
fn a_watched_call_is_held_to_its_schema_once_it_opens() {
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let literal = cycling(b"[{'a': 1}]", 120);
    for (tok, opener_special, spelled_opens) in [
        (bytes_tok(), false, true),
        (
            Arc::new(Pieces(Arc::new(PieceTok(&TAG_PIECES)))) as Arc<dyn Tokenizer>,
            true,
            true,
        ),
        (
            Arc::new(Pieces(Arc::new(PieceTok(&[CALL_OPEN])))) as Arc<dyn Tokenizer>,
            true,
            false,
        ),
    ] {
        let c = build(&tok, QWEN, &body).expect("served");
        // Free text, then the opener, then the literal at the typed value:
        // the one id the vocabulary holds for the opener, or its characters
        // one by one.
        let opener = match (opener_special, spelled_opens) {
            // The tag a special token owns, spelled in ordinary tokens.
            (true, false) => CALL_OPEN
                .bytes()
                .map(|b| BYTES + u32::from(b))
                .collect::<Vec<_>>(),
            _ => ids(&tok, CALL_OPEN),
        };
        let mut want = ids(&tok, "sure. ");
        want.extend(opener);
        want.extend(literal.iter().copied());
        let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
        let mut m = parser(QWEN, &tools).reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .expect("the answer parses");
        let m = m.message();
        if !spelled_opens {
            // Ordinary tokens spelling the tag a special token owns are
            // text: no call opens, nothing is held.
            assert_eq!(m.calls.len(), 0, "{}", o.content);
            assert!(o.content.contains(CALL_OPEN), "{}", o.content);
            assert!(o.content.contains("'a'"), "{}", o.content);
            continue;
        }
        assert_eq!(m.calls.len(), 1, "{}", o.content);
        assert_eq!(m.calls[0].name, "edit", "{}", o.content);
        let args: Value = serde_json::from_str(&m.calls[0].arguments)
            .unwrap_or_else(|e| panic!("{e}: {}", o.content));
        assert!(
            args["edits"]
                .as_array()
                .is_some_and(|a| a.iter().all(integer)),
            "{}: {}",
            o.content,
            m.calls[0].arguments
        );
        assert!(
            !m.calls[0].arguments.contains('\''),
            "the Python literal never lands: {}",
            m.calls[0].arguments
        );
        assert_eq!(o.stop, StopKind::Eos);
        assert!(o.content.starts_with("sure. "), "{}", o.content);
        // Rows that favour JSON at the typed value pass through the mask:
        // where greedy already obeys the program, the pick is greedy's.
        let c = build(&tok, QWEN, &body).expect("served");
        let call = format!(
            "{CALL_OPEN}\n<function=edit>\n<parameter=edits>\n[1, 2]\n</parameter>\n</function>\n{CALL_CLOSE}"
        );
        let mut want = ids(&tok, "sure. ");
        want.extend(ids(&tok, &call));
        let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
        let mut m = parser(QWEN, &tools).reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .expect("the answer parses");
        let m = m.message();
        assert_eq!(m.calls[0].arguments, r#"{"edits":[1, 2]}"#, "{}", o.content);
        // A sampled request draws its free text from the whole row and its
        // call from the mask: the literal is held off the same way.
        let c = build(&tok, QWEN, &body).expect("served");
        let mut p = params(Some(c), ThinkEntry::Closed);
        p.sampling.temperature = 0.1;
        let mut want = ids(&tok, "sure. ");
        want.extend(ids(&tok, CALL_OPEN));
        want.extend(literal.iter().copied());
        let o = run_read(&tok, &p, &want).0;
        let mut m = parser(QWEN, &tools).reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .expect("the answer parses");
        let m = m.message();
        assert_eq!(m.calls.len(), 1, "{}", o.content);
        assert!(
            serde_json::from_str::<Value>(&m.calls[0].arguments).is_ok_and(|v| v["edits"]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_i64))),
            "{}",
            o.content
        );
    }
}

/// A vocabulary that joins the `=` of `<function=` to a name's first letter
/// (`=s` `hell`, as Cascade-3's does) and holds the name whole (`shell`), with
/// a call tool `read` and `shell`, each with one string parameter.
pub(super) fn spelled_tools() -> (Arc<dyn Tokenizer>, Value) {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&[
        CALL_OPEN, CALL_CLOSE, "=s", "hell", "shell", "read",
    ]))));
    let param = |key: &str| json!({"type": "object", "properties": {key: {"type": "string"}}, "required": [key]});
    let tools = json!([
        {"type": "function", "function": {"name": "read", "parameters": param("path")}},
        {"type": "function", "function": {"name": "shell", "parameters": param("command")}}]);
    (tok, tools)
}

/// A watched call takes a tool's name in each spelling the vocabulary gives
/// it: the joined text's canonical tokens (`=s` `hell`) and the name apart
/// from the `=` before it (`=` `shell`), the spelling a model writes when its
/// training tokenised names on their own. Each is a call to `shell`, and `=`
/// `read` stays a call to `read`, in the model's own ids, whether the server's
/// jump arm is on or off. Mutant: a fork that takes each option in the
/// canonical ids of its joined text alone reads `=` `shell` as `read`.
#[test]
fn a_watched_call_takes_a_tool_name_in_each_spelling() {
    let (tok, tools) = spelled_tools();
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let apart = [ids(&tok, "="), ids(&tok, "shell")].concat();
    assert_eq!(apart.len(), 2, "`=` and `shell` are one id each");
    assert_ne!(
        ids(&tok, "=shell"),
        apart,
        "the joined text's tokens differ"
    );
    let spellings = [
        (apart, "shell", "command"),
        (ids(&tok, "=shell"), "shell", "command"),
        (ids(&tok, "=read"), "read", "path"),
    ];
    for ((spelled, name, key), jump) in spellings
        .iter()
        .flat_map(|s| [false, true].map(|jump| (s, jump)))
    {
        let c = build(&tok, QWEN, &body).expect("served");
        let mut want = ids(&tok, "sure. ");
        want.extend(ids(&tok, CALL_OPEN));
        want.extend(ids(&tok, "\n<function"));
        want.extend(spelled);
        want.extend(ids(
            &tok,
            &format!(">\n<parameter={key}>\nls\n</parameter>\n</function>\n"),
        ));
        want.extend(ids(&tok, CALL_CLOSE));
        let want = with_eos(&tok, want);
        // Each wanted id peaks on the row after the ids before it.
        let peaks: Peaks = (0..want.len())
            .map(|k| (want[..k].to_vec(), vec![(want[k], 10.0)]))
            .collect();
        let p = params(Some(c), ThinkEntry::Closed);
        let o = scripted_in(&tok, &p, 0, peaks, jump, 4096).out;
        assert_eq!(o.tokens, want, "{name}, jump {jump}: {}", o.content);
        let mut m = parser(QWEN, &tools).reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .unwrap_or_else(|e| panic!("{name}, jump {jump}: {e}: {}", o.content));
        let m = m.message();
        assert_eq!(m.calls.len(), 1, "jump {jump}: {}", o.content);
        assert_eq!(m.calls[0].name, *name, "jump {jump}: {}", o.content);
        assert_eq!(
            m.calls[0].arguments,
            format!(r#"{{"{key}":"ls"}}"#),
            "jump {jump}: {}",
            o.content
        );
    }
}

/// The probability of each name a watched call's walk reaches from `walk`,
/// its text so far `text` and its probability `p`, into `out`: at each
/// decision the row is `rows(text)` (ids and their probabilities, every other
/// id none) and the pick a draw from it over the ids the walk allows,
/// renormalised — a temperature of 1 with no cut, as a character-level
/// grammar draws (llama.cpp's).
fn name_odds(
    tok: &Arc<dyn Tokenizer>,
    walk: &Walk,
    text: &str,
    p: f64,
    rows: &dyn Fn(&str) -> Vec<(u32, f64)>,
    out: &mut std::collections::BTreeMap<String, f64>,
) {
    let mut walk = walk.ahead();
    // The text the program fixes splits no probability: every spelling writes it.
    let mut run = Vec::new();
    while walk.fixes() {
        run.push(walk.choose(&[]).expect("the program's own id"));
    }
    let text = format!("{text}{}", tok.decode(&run));
    if let Some((name, _)) = text
        .split_once("<function=")
        .and_then(|(_, t)| t.split_once('>'))
    {
        *out.entry(name.to_owned()).or_default() += p;
        return;
    }
    let one_hot = |id: u32| {
        let mut row = vec![-1e9f32; tok.n_vocab()];
        row[id as usize] = 0.0;
        row
    };
    let taken: Vec<(Walk, u32, f64)> = rows(&text)
        .into_iter()
        .filter_map(|(id, q)| {
            let mut next = walk.ahead();
            let row = one_hot(id);
            let got = next.choose_by(&row, &row, &mut program::Draw::Greedy);
            got.is_ok_and(|got| got == id).then_some((next, id, q))
        })
        .collect();
    let total: f64 = taken.iter().map(|t| t.2).sum();
    assert!(total > 0.0, "no id of the row is allowed after {text:?}");
    for (next, id, q) in taken {
        let text = format!("{text}{}", tok.decode(&[id]));
        name_odds(tok, &next, &text, p * q / total, rows, out);
    }
}

/// A watched call gives each tool the model's probability summed over the
/// spellings its tokens give the name, as a character-level grammar does:
/// over rows that put 0.995 on `=` and 0.005 on `=s` after `<function`, and
/// 0.5 each on `read` and `shell` after `=`, `shell` is drawn with 0.005 +
/// 0.995 × 0.5 = 0.5025 and `read` with 0.4975. Cascade-3's rows on a tool
/// prompt are of this shape (`=` ≥ 0.979 and `=s` ≤ 0.021 after `<function`,
/// `shell` 0.006–0.21 after `=`). Mutant: a fork that takes each option in the
/// canonical ids of its joined text alone gives `shell` 0.005, all its mass
/// after `=` moved to `read`.
#[test]
fn a_watched_calls_tool_odds_sum_over_the_names_spellings() {
    let (tok, tools) = spelled_tools();
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let c = build(&tok, QWEN, &body).expect("served");
    let mut walk = Walk::new(&c, false);
    let [open] = ids(&tok, CALL_OPEN)[..] else {
        panic!("the opener is one special id");
    };
    walk.saw(open, CALL_OPEN)
        .expect("the opener opens the call");
    let [eq] = ids(&tok, "=")[..] else {
        panic!("`=` is one id");
    };
    let [eq_s, _] = ids(&tok, "=shell")[..] else {
        panic!("`=shell` is `=s` `hell`");
    };
    let (read, shell) = (ids(&tok, "read")[0], ids(&tok, "shell")[0]);
    let rows = |text: &str| -> Vec<(u32, f64)> {
        if text.ends_with("<function") {
            vec![(eq, 0.995), (eq_s, 0.005)]
        } else if text.ends_with("<function=") {
            vec![(read, 0.5), (shell, 0.5)]
        } else {
            panic!("a decision after {text:?}")
        }
    };
    let mut odds = std::collections::BTreeMap::new();
    name_odds(&tok, &walk, "", 1.0, &rows, &mut odds);
    let shell_p = odds.get("shell").copied().unwrap_or(0.0);
    let read_p = odds.get("read").copied().unwrap_or(0.0);
    assert!(
        (shell_p - 0.5025).abs() < 1e-9 && (read_p - 0.4975).abs() < 1e-9,
        "the names' odds {odds:?}: shell 0.5025 and read 0.4975"
    );
}

/// Every format wired for a watched call holds its typed value: the opener
/// each format's own markup spells, then a Python literal at an argument the
/// schema types an array, gives one call whose arguments the schema accepts.
#[test]
fn each_watched_format_holds_its_typed_value() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let openers = [
        (ToolFormat::Hermes, "<tool_call>"),
        (QWEN, CALL_OPEN),
        (QWEN_COMPACT, CALL_OPEN),
        (GLM, "<tool_call>"),
        (LINES, "<tool_call>"),
        (SOLAR, "<|tool_call:start|>"),
        (ToolFormat::Dsml(Spelling::Joined), "<｜DSML｜tool_calls>"),
        (ToolFormat::Dsml(Spelling::Spaced), "<｜DSML｜ calls>"),
    ];
    for (format, opener) in openers {
        let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let mut want = ids(&tok, "hi ");
        want.extend(ids(&tok, opener));
        want.extend(cycling(b"[{'a': 1}]", 120).iter().copied());
        let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
        let mut m = parser(format, &tools);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .unwrap_or_else(|e| panic!("{format:?}: {e}: {}", o.content));
        let m = m.message();
        assert_eq!(m.calls.len(), 1, "{format:?}: {}", o.content);
        assert_eq!(m.calls[0].name, "edit", "{format:?}");
        let args: Value = serde_json::from_str(&m.calls[0].arguments)
            .unwrap_or_else(|e| panic!("{format:?}: {e}: {}", o.content));
        assert!(
            args["edits"]
                .as_array()
                .is_some_and(|a| a.iter().all(integer)),
            "{format:?}: {}",
            m.calls[0].arguments
        );
        assert!(
            !m.calls[0].arguments.contains('\''),
            "{format:?}: {}",
            m.calls[0].arguments
        );
        assert_eq!(o.stop, StopKind::Eos, "{format:?}");
    }
}

/// The free text around watched calls is unconstrained: any id before the
/// opener and after the close — an angle bracket and a newline among them —
/// and a second opener opens the program again.
#[test]
fn the_free_text_around_a_watched_call_is_unconstrained() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let c = build(&tok, QWEN, &body).expect("served");
    // Openers spread through the tail, free text between them: a call's own
    // forced ids take rows without reading them, so the free picks resume
    // wherever the rows stand.
    let mut want = ids(&tok, "a<b\nc ");
    want.extend(ids(&tok, CALL_OPEN));
    for _ in 0..20 {
        want.extend(ids(&tok, CALL_OPEN));
        want.extend(cycling(b"z<\n", 3));
    }
    want.extend(cycling(b"z<\n", 40));
    let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert!(
        o.content.starts_with("a<b\nc "),
        "the leading free text is the model's own: {}",
        o.content
    );
    let mut m = parser(QWEN, &tools).reading_specials(&*tok);
    m.try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish())
        .expect("the answer parses");
    let m = m.message();
    assert!(m.calls.len() >= 2, "{}", o.content);
    for call in &m.calls {
        let args: Value =
            serde_json::from_str(&call.arguments).unwrap_or_else(|e| panic!("{e}: {}", o.content));
        assert!(
            args["edits"]
                .as_array()
                .is_some_and(|a| a.iter().all(integer)),
            "{}",
            o.content
        );
    }
    let (_, after) = o
        .content
        .rsplit_once(CALL_CLOSE)
        .expect("the last call closed");
    assert!(
        after.contains('<') && after.contains('\n'),
        "the text past the close is free: {after:?}"
    );
    assert_eq!(o.stop, StopKind::Eos);
}

/// What builds no program, as today: `tool_choice: none`, a format whose
/// markup no watch reads (Muse Spark's recipient slot, markup nothing
/// parses). Tools with no `tool_choice` given are watched. A JSON
/// `response_format` beside tools under auto keeps its own one program —
/// the reply is the schema's, its strings kept clear of a call's opener, as
/// the refusal shape today is none.
#[test]
fn none_unwatched_and_json_replies_build_no_watch() {
    let tok = bytes_tok();
    let tools = forecast_tools();
    let vocab = Arc::new(Vocab::read(&*tok));
    let ask = |format: ToolFormat| Ask {
        tok: &*tok,
        vocab: &vocab,
        format,
        think: ThinkTags::THINK,
    };
    for (format, body) in [
        (
            ToolFormat::MuseSpark,
            json!({"tools": tools, "tool_choice": "none"}),
        ),
        (
            ToolFormat::MuseSpark,
            json!({"tools": tools, "tool_choice": "auto"}),
        ),
        (
            ToolFormat::Unparsed,
            json!({"tools": tools, "tool_choice": "auto"}),
        ),
    ] {
        assert!(
            request(body.as_object().unwrap(), &ask(format))
                .expect("served")
                .is_none(),
            "{format:?}: {}",
            body
        );
    }
    assert!(
        request(
            json!({"tools": tools}).as_object().unwrap(),
            &ask(ToolFormat::Hermes)
        )
        .expect("served")
        .is_some(),
        "tools with no tool_choice given are watched"
    );
    // A JSON response_format beside tools under auto keeps its own program:
    // the reply is the schema's, no call opens in it.
    let body = json!({"tools": tools, "response_format": {"type": "json_schema",
        "json_schema": {"name": "x", "strict": true, "schema": weather_schema()}}});
    let c = build(&tok, ToolFormat::Hermes, &body).expect("served");
    let o = run(&tok, Some(c), ThinkEntry::Closed, &ids(&tok, WEATHER));
    assert_eq!(o.content, WEATHER);
    assert_eq!(
        parsed(ToolFormat::Hermes, &tools, &o.content)
            .expect("parses")
            .1,
        0
    );
}

/// A `required` or `properties` of null reads as absent (some tool-schema
/// generators write null for an empty list or map): the call is watched,
/// not refused. Mutant: null refused as a non-array or non-object.
#[test]
fn a_null_required_or_properties_reads_as_absent() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    for parameters in [
        json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": null}),
        json!({"type": "object", "properties": null}),
        json!({"type": "object", "properties": null, "required": null}),
    ] {
        let tools = json!([{"type": "function", "function": {"name": "f",
            "parameters": parameters}}]);
        let watched = request(
            json!({"tools": tools, "tool_choice": "auto"})
                .as_object()
                .unwrap(),
            &Ask {
                tok: &*tok,
                vocab: &vocab,
                format: ToolFormat::Hermes,
                think: ThinkTags::THINK,
            },
        )
        .unwrap_or_else(|e| panic!("{parameters}: {e}"));
        assert!(watched.is_some(), "{parameters}: no watch");
    }
}

/// A required property another keyword supplies (`additionalProperties`
/// true, a schema, or none at all: JSON Schema allows any property then) is
/// valid JSON Schema the compiler cannot write: outside the subset, so
/// `tool_choice: auto` lets its call write any property more, and a forced
/// call and a JSON `response_format` refuse it rather than write an object that
/// leaves the property out. Mutant: the object rule compiles the declared properties
/// alone, or the validator reads an absent `additionalProperties` as `false`.
#[test]
fn a_required_property_with_no_schema_is_outside_the_subset() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let ask = Ask {
        tok: &*tok,
        vocab: &vocab,
        format: ToolFormat::Hermes,
        think: ThinkTags::THINK,
    };
    for schema in [
        json!({"type": "object", "properties": {}, "required": ["x"],
            "additionalProperties": true}),
        json!({"type": "object", "properties": {}, "required": ["x"],
            "additionalProperties": {"type": "string"}}),
        json!({"type": "object", "required": ["x"]}),
        json!({"type": "object", "properties": {"y": {"type": "string"}},
            "required": ["x", "y"]}),
    ] {
        let tools = json!([{"type": "function", "function": {"name": "f",
            "parameters": schema}}]);
        let auto = super::request(
            json!({"tools": tools, "tool_choice": "auto"})
                .as_object()
                .unwrap(),
            &ask,
        )
        .unwrap_or_else(|e| panic!("{schema}: auto refused: {e}"));
        assert!(auto.constraint.is_some(), "{schema}: auto unwatched");
        let unheld = auto.unheld.expect("a wider schema is named");
        assert!(unheld.contains("\"x\""), "{schema}: {unheld}");
        for body in [
            json!({"tools": tools, "tool_choice": "required"}),
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "schema": schema}}}),
        ] {
            let e = request(body.as_object().unwrap(), &ask).expect_err(&format!("{body}: served"));
            assert!(
                e.outside_subset && e.message.contains("\"x\""),
                "{body}: {e}"
            );
        }
    }
}

/// `additionalProperties: false` supplies no property, so a required name the
/// node's `properties` lacks contradicts the schema: it is invalid, not
/// outside the subset, on every route (`tool_choice: auto` too). Mutant: the
/// validator counts `false` as a keyword that supplies.
#[test]
fn a_required_name_no_keyword_supplies_is_invalid() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let ask = Ask {
        tok: &*tok,
        vocab: &vocab,
        format: ToolFormat::Hermes,
        think: ThinkTags::THINK,
    };
    for schema in [
        json!({"type": "object", "required": ["x"], "additionalProperties": false}),
        json!({"type": "object", "properties": {"y": {"type": "string"}},
            "required": ["x", "y"], "additionalProperties": false}),
    ] {
        let tools = json!([{"type": "function", "function": {"name": "f",
            "parameters": schema}}]);
        for body in [
            json!({"tools": tools, "tool_choice": "auto"}),
            json!({"tools": tools, "tool_choice": "required"}),
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "schema": schema}}}),
        ] {
            let e = request(body.as_object().unwrap(), &ask).expect_err(&format!("{body}: served"));
            assert!(!e.outside_subset && !e.unsupported, "{body}: {e}");
            assert!(e.message.contains("required names \"x\""), "{body}: {e}");
        }
    }
}

/// Under `tool_choice: auto` a tool whose schema is invalid (it contradicts
/// itself or JSON Schema) is refused by name, the refusal a forced choice
/// gives, and one that is valid but outside what the compiler serves (a
/// keyword it does not read, a shape or text it cannot write) is held to a wider
/// one, which the request's note names. A tool no call can be told by leaves the
/// reply to the model, and the note says that.
#[test]
fn an_invalid_tool_schema_under_auto_is_refused_and_one_outside_the_subset_is_widened() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let watch_tools = |format: ToolFormat, tools: &Value| {
        super::request(
            json!({"tools": tools, "tool_choice": "auto"})
                .as_object()
                .unwrap(),
            &Ask {
                tok: &*tok,
                vocab: &vocab,
                format,
                think: ThinkTags::THINK,
            },
        )
    };
    let watch = |format: ToolFormat, parameters: &Value| {
        let tools = json!([{"type": "function", "function": {"name": "f",
            "parameters": parameters}}]);
        watch_tools(format, &tools)
    };
    let prop = |p: Value| json!({"type": "object", "properties": {"p": p}});
    let invalid = [
        json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"],
            "additionalProperties": false}),
        json!({"type": "object", "properties": []}),
        json!({"type": "object", "required": "p"}),
        prop(json!({"type": "str"})),
        prop(json!({"type": 5})),
        prop(json!({"type": "string", "maxLength": -1})),
        prop(json!({"anyOf": []})),
        prop(json!({"enum": []})),
        prop(json!({"type": "string", "enum": [1]})),
        prop(json!({"$ref": "#/$defs/missing"})),
        prop(json!({"$ref": 5})),
        json!({"type": "string"}),
        json!(5),
        json!({"type": "object", "properties": {}, "required": [1],
            "additionalProperties": false}),
        json!({"type": "object", "properties": {}, "required": ["x"],
            "additionalProperties": false}),
        json!({"type": "object", "allOf": [{"properties": {"x": {"type": "string"}}}],
            "required": [1]}),
        json!({"type": "object", "additionalProperties": 5}),
        json!({"type": "object", "additionalProperties": {"type": "str"}}),
        prop(json!({"type": "object", "additionalProperties": 5})),
        prop(json!({"type": "object", "additionalProperties": {"type": "str"}})),
    ];
    for parameters in &invalid {
        for format in [ToolFormat::Hermes, QWEN] {
            let e = watch(format, parameters).expect_err(&parameters.to_string());
            assert!(!e.outside_subset && !e.unsupported, "{parameters}: {e}");
            assert!(
                e.field
                    .as_deref()
                    .is_some_and(|f| f.starts_with("tools[0].f.parameters")),
                "{parameters}: {e}"
            );
        }
    }
    // A JSON response_format keeps its own program and no watch, and still
    // refuses an invalid tool, `auto` given or not.
    let schema = json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}});
    for format_field in [json!({"type": "json_object"}), schema] {
        for choice in [Some("auto"), None] {
            for parameters in &invalid {
                let mut o = json!({"tools": [{"type": "function", "function": {"name": "f",
                    "parameters": parameters}}], "response_format": format_field});
                if let Some(c) = choice {
                    o["tool_choice"] = json!(c);
                }
                let e = request(
                    o.as_object().unwrap(),
                    &Ask {
                        tok: &*tok,
                        vocab: &vocab,
                        format: ToolFormat::Hermes,
                        think: ThinkTags::THINK,
                    },
                )
                .expect_err(&o.to_string());
                assert!(!e.outside_subset && !e.unsupported, "{o}: {e}");
                assert!(
                    e.field
                        .as_deref()
                        .is_some_and(|f| f.starts_with("tools[0].f.parameters")),
                    "{o}: {e}"
                );
            }
        }
    }
    let outside = [
        (
            ToolFormat::Hermes,
            prop(json!({"type": ["string", "null"]})),
        ),
        (
            ToolFormat::Hermes,
            prop(json!({"type": "string", "pattern": "a+"})),
        ),
        (ToolFormat::Hermes, prop(json!({"type": "array"}))),
        (ToolFormat::Hermes, prop(json!(true))),
        (ToolFormat::Hermes, prop(json!({"description": "no type"}))),
        (ToolFormat::Hermes, prop(json!({"enum": [1, "a"]}))),
        (ToolFormat::Hermes, prop(json!({"enum": ["a", "a"]}))),
        (
            ToolFormat::Hermes,
            prop(json!({"type": "number", "const": 1})),
        ),
        (
            ToolFormat::Hermes,
            prop(json!({"$ref": "https://example.com/s.json"})),
        ),
        (ToolFormat::Hermes, prop(json!({"$ref": "#"}))),
        (ToolFormat::Hermes, json!({"type": ["object", "null"]})),
        (ToolFormat::Hermes, json!({"anyOf": [{"type": "object"}]})),
        (
            ToolFormat::Hermes,
            json!({"type": "object", "allOf": [{"properties": {"x": {"type": "string"}}}],
                "required": ["x"]}),
        ),
        (
            QWEN,
            prop(json!({"anyOf": [{"type": "integer"}, {"type": "string"}]})),
        ),
    ];
    for (format, parameters) in &outside {
        let served = watch(*format, parameters)
            .unwrap_or_else(|e| panic!("{format:?} {parameters}: refused: {e}"));
        assert!(
            served.constraint.is_some(),
            "{format:?} {parameters}: unwatched"
        );
        let unheld = served
            .unheld
            .unwrap_or_else(|| panic!("{format:?} {parameters}: no note"));
        assert!(
            unheld.starts_with(
                "its tool calls are held to a wider schema than its tools', first at \
                 tools[0].f.parameters"
            ),
            "{format:?} {parameters}: {unheld}"
        );
    }
    // What the compiler serves is held as it is, with nothing to say. One
    // option that begins another is told from it as the ids part them.
    // PIN(2026-12-27): GLM's text argument with an `enum` alone reads as one of the listed values, so it is
    // watched; until then it was outside the subset.
    for (format, parameters) in [
        (
            ToolFormat::Hermes,
            prop(json!({"type": "array", "items": {"type": "integer"}})),
        ),
        (ToolFormat::Hermes, prop(json!({"enum": ["a", "ab"]}))),
        (GLM, prop(json!({"enum": ["a"]}))),
    ] {
        let served = watch(format, &parameters).expect("served");
        assert!(served.constraint.is_some(), "{format:?} {parameters}");
        assert_eq!(served.unheld, None, "{format:?} {parameters}");
    }
    // A tool listed twice, and one whose name the markup cannot hold.
    let tool = |name: &str| json!({"type": "function", "function": {"name": name}});
    for (tools, why) in [
        (
            json!([tool("f"), tool("g"), tool("f")]),
            "tools[2]: the tool f is listed twice",
        ),
        (
            json!([tool("f"), tool("a<b")]),
            "tools[1]: the tool name \"a<b\"",
        ),
    ] {
        let served = watch_tools(ToolFormat::Hermes, &tools).expect("served");
        assert!(served.constraint.is_none(), "{tools}: watched");
        let unheld = served.unheld.unwrap_or_else(|| panic!("{tools}: no note"));
        assert!(
            unheld.starts_with("its tool calls are not held") && unheld.contains(why),
            "{tools}: {unheld}"
        );
    }
    // A format no call is watched in has nothing to hold them to, and no note.
    let served = watch(ToolFormat::MuseSpark, &outside[0].1).expect("served");
    assert!(served.constraint.is_none() && served.unheld.is_none());
}

/// Whether a schema is invalid does not depend on what else the compiler
/// would refuse: an invalid node is refused by name beside a keyword outside
/// the subset on its own node, below an outside node (through `properties`,
/// `items`, `anyOf`, `additionalProperties` and a `$ref`'s target), and past an
/// unresolved or boolean sibling, on every route that reads a schema:
/// `tool_choice` auto, a forced call and `response_format`. Mutant: the
/// compiler's own order decides, the outside refusal first (and under auto,
/// the request served).
#[test]
fn an_invalid_node_is_refused_beside_an_outside_one() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let ask = |format: ToolFormat| Ask {
        tok: &*tok,
        vocab: &vocab,
        format,
        think: ThinkTags::THINK,
    };
    let prop = |p: Value| json!({"type": "object", "properties": {"p": p}});
    // The schema, and the path under it of the invalid node.
    let cases = [
        (
            prop(json!({"type": "str", "pattern": "a+"})),
            ".properties.p",
        ),
        (
            prop(json!({"type": "string", "maxLength": -1, "pattern": "a+"})),
            ".properties.p",
        ),
        (
            prop(json!({"type": "string", "enum": ["a", 1]})),
            ".properties.p",
        ),
        (
            prop(json!({"type": "integer", "minimum": 0, "properties": {"q": {"type": "str"}}})),
            ".properties.p.properties.q",
        ),
        (
            prop(json!({"type": "array", "minItems": 1, "items": {"type": "str"}})),
            ".properties.p.items",
        ),
        (
            prop(json!({"anyOf": [{"type": "string", "pattern": "a"}, {"type": "str"}]})),
            ".properties.p.anyOf[1]",
        ),
        (
            json!({"type": "object", "properties": {
                "a": {"type": "string", "pattern": "x"}, "b": {"$ref": "#/$defs/d"}},
                "$defs": {"d": {"type": "str"}}}),
            ".properties.b",
        ),
        (
            json!({"type": "object", "properties": {
                "a": {"$ref": "https://example.com/s.json"}, "b": {"$ref": "#/nope"}}}),
            ".properties.b",
        ),
        (
            json!({"type": "object", "properties": {"a": true, "b": {"type": "str"}}}),
            ".properties.b",
        ),
        (
            json!({"type": "object", "minProperties": 1, "required": ["q"],
                "additionalProperties": false}),
            "",
        ),
        (
            json!({"type": "object", "minProperties": 1, "additionalProperties": 5}),
            ".additionalProperties",
        ),
        (
            prop(
                json!({"type": "object", "additionalProperties": {"type": "str"},
                "propertyNames": {"pattern": "a"}}),
            ),
            ".properties.p.additionalProperties",
        ),
    ];
    let refused = |e: Refusal, field: String, body: &Value| {
        assert!(!e.outside_subset && !e.unsupported, "{body}: {e}");
        assert_eq!(e.field.as_deref(), Some(field.as_str()), "{body}: {e}");
    };
    for (schema, at) in &cases {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": schema}}]);
        let here = format!("tools[0].f.parameters{at}");
        for (format, choice) in [
            (ToolFormat::Hermes, "auto"),
            (QWEN, "auto"),
            (ToolFormat::Hermes, "required"),
        ] {
            let body = json!({"tools": tools, "tool_choice": choice});
            let e = request(body.as_object().unwrap(), &ask(format))
                .expect_err(&format!("{format:?} {body}"));
            refused(e, here.clone(), &body);
        }
        let body = schema_body(schema);
        let e = build(&tok, ToolFormat::Hermes, &body).expect_err(&body.to_string());
        refused(e, format!("response_format.json_schema.schema{at}"), &body);
    }
}

/// Every tool's schema is validated before the first tool the compiler
/// refuses as outside the subset decides: an earlier tool's outside keyword,
/// root `anyOf`, list of types, name that is not plain or repeated name does
/// not hide a later tool's invalid schema, under auto and under a forced
/// choice. Mutant: `funs` returns at the first refusal.
#[test]
fn an_invalid_tool_is_refused_after_an_outside_one() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
    let prop = |p: Value| json!({"type": "object", "properties": {"p": p}});
    let invalid = || prop(json!({"type": "str"}));
    let firsts = [
        tool("a", prop(json!({"type": "string", "pattern": "x"}))),
        tool("a", json!({"anyOf": [{"type": "object"}]})),
        tool("a", json!({"type": ["object", "null"]})),
        tool("a<b", prop(json!({"type": "string"}))),
        tool("b", prop(json!({"type": "string"}))),
    ];
    for first in &firsts {
        let tools = json!([first, tool("b", invalid())]);
        for (format, choice) in [
            (ToolFormat::Hermes, "auto"),
            (QWEN, "auto"),
            (ToolFormat::Hermes, "required"),
            (ToolFormat::Dsml(Spelling::Joined), "required"),
        ] {
            let body = json!({"tools": tools, "tool_choice": choice});
            let e = request(
                body.as_object().unwrap(),
                &Ask {
                    tok: &*tok,
                    vocab: &vocab,
                    format,
                    think: ThinkTags::THINK,
                },
            )
            .expect_err(&format!("{format:?} {body}"));
            assert!(!e.outside_subset && !e.unsupported, "{body}: {e}");
            assert_eq!(
                e.field.as_deref(),
                Some("tools[1].b.parameters.properties.p"),
                "{body}: {e}"
            );
        }
    }
}

/// A schema is invalid on every route or on none, and the compiler holds
/// only what the validator passed: a sweep of node shapes (a keyword of the
/// wrong type or of another kind than its partner, a missing partner), each
/// as the schema and below a well-formed object, is read on every route
/// (`response_format`, a forced call and a watched one, in each markup's
/// style); the routes agree on whether it is invalid, and none stops the
/// request thread. Mutant: a check the compiler dropped is not in the
/// validator, or a route skips the validator.
#[test]
fn a_schema_is_invalid_on_every_route_or_on_none() {
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % u64::try_from(n).unwrap()).unwrap()
        }
    }
    let pool: [(&str, [Value; 6]); 10] = [
        (
            "type",
            [
                json!("object"),
                json!("string"),
                json!("number"),
                json!("array"),
                json!(["string", "null"]),
                json!(5),
            ],
        ),
        (
            "enum",
            [
                json!([]),
                json!(["a"]),
                json!([1]),
                json!(["a", 1]),
                json!([1.5]),
                json!("a"),
            ],
        ),
        (
            "const",
            [
                json!("a"),
                json!(1),
                json!(1.5),
                json!(null),
                json!([1]),
                json!(true),
            ],
        ),
        (
            "anyOf",
            [
                json!([]),
                json!([{"type": "string"}]),
                json!([{"type": "integer"}, {"type": "null"}]),
                json!([5]),
                json!(5),
                json!([{"type": "str"}]),
            ],
        ),
        (
            "properties",
            [
                json!(null),
                json!({}),
                json!({"q": {"type": "string"}}),
                json!([]),
                json!({"q": 5}),
                json!({"q": true}),
            ],
        ),
        (
            "required",
            [
                json!(null),
                json!([]),
                json!(["q"]),
                json!(["z"]),
                json!("q"),
                json!([5]),
            ],
        ),
        (
            "additionalProperties",
            [
                json!(false),
                json!(true),
                json!({"type": "string"}),
                json!({"type": "str"}),
                json!(null),
                json!(5),
            ],
        ),
        (
            "items",
            [
                json!({"type": "integer"}),
                json!(5),
                json!([{"type": "integer"}]),
                json!(true),
                json!({}),
                json!(null),
            ],
        ),
        (
            "maxLength",
            [
                json!(0),
                json!(-1),
                json!("x"),
                json!(1.5),
                json!(9),
                json!(null),
            ],
        ),
        (
            "$ref",
            [
                json!("#"),
                json!("#/$defs/d"),
                json!("#/nope"),
                json!(5),
                json!("#d"),
                json!("#/properties/r"),
            ],
        ),
    ];
    let shape = |rng: &mut Rng| {
        let mut o = Map::new();
        for (key, values) in &pool {
            if rng.below(3) == 0 {
                o.insert((*key).to_owned(), values[rng.below(values.len())].clone());
            }
        }
        o
    };
    let routes: [(ToolFormat, &str); 6] = [
        (ToolFormat::Hermes, "required"),
        (QWEN, "required"),
        (GLM, "required"),
        (ToolFormat::Dsml(Spelling::Joined), "required"),
        (ToolFormat::Hermes, "auto"),
        (QWEN, "auto"),
    ];
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let read = |format: ToolFormat, body: &Value| {
        let ask = Ask {
            tok: &*tok,
            vocab: &vocab,
            format,
            think: ThinkTags::THINK,
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            request(body.as_object().unwrap(), &ask)
        }))
        .unwrap_or_else(|_| panic!("the compiler stopped on {body}"))
    };
    let invalid = |r: &Result<Option<Constraint>, Refusal>| {
        r.as_ref()
            .is_err_and(|e| !e.outside_subset && !e.unsupported)
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut refused, mut served) = (0, 0);
    for _ in 0..1500 {
        // Below a well-formed object, every route reads the node as a
        // property: the routes must agree on it.
        let wrapped = json!({"type": "object", "$defs": {"d": {"type": "string"}},
            "properties": {"q": shape(&mut rng), "r": {"type": "integer"}}, "required": ["q"]});
        let verdict = invalid(&read(ToolFormat::Hermes, &schema_body(&wrapped)));
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": wrapped}}]);
        for (format, choice) in routes {
            let body = json!({"tools": tools, "tool_choice": choice});
            assert_eq!(invalid(&read(format, &body)), verdict, "{format:?} {body}");
        }
        if verdict {
            refused += 1;
        } else {
            served += 1;
        }
        // As the schema itself, the compiler still stops on nothing.
        let alone = Value::Object(shape(&mut rng));
        let _ = read(ToolFormat::Hermes, &schema_body(&alone));
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": alone}}]);
        for (format, choice) in routes {
            let _ = read(format, &json!({"tools": tools, "tool_choice": choice}));
        }
    }
    assert!(
        refused > 100 && served > 100,
        "the sweep covers both: {refused} refused, {served} not"
    );
}

/// A watched call waits for the think span's own end: an opener inside the
/// span is reasoning where the format's parser reads it so (Hermes'), and
/// the program starts at the first opener past the close; where the parser's
/// own rule ends the span at a call opener (Qwen3-Coder's), the opener that
/// ends the span starts the program. A span the model opens itself is waited
/// out the same way.
#[test]
fn a_watched_call_waits_for_the_think_spans_own_end() {
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let mut bad = Vec::new();
    let one_call = |tok: &Arc<dyn Tokenizer>,
                    prompt: &str,
                    scan: Tools,
                    entry: ThinkEntry,
                    split: Option<ThinkSplit>,
                    want: &[u32],
                    reasoning: &str| {
        let c = build(tok, ToolFormat::Hermes, &body).expect("served");
        let mut p = params(Some(c), entry);
        p.think_split = split;
        let o = run_read(tok, &p, want).0;
        let mut m = ChatParser::with_tags(
            prompt,
            ReasoningFormat::Deepseek,
            Some(scan),
            ThinkTags::THINK,
        )
        .reading_specials(&**tok);
        let parsed = m
            .try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish());
        let m = m.message();
        let ok = parsed.is_ok()
            && m.reasoning == reasoning
            && m.calls.len() == 1
            && m.calls[0].name == "edit"
            && serde_json::from_str::<Value>(&m.calls[0].arguments)
                .is_ok_and(|v| v["edits"].as_array().is_some_and(|a| a.iter().all(integer)));
        (ok, o.content, m.reasoning.clone(), m.calls.len())
    };
    // A prompt that left the span open, Hermes' markup: the opener inside
    // the span is reasoning, and the program starts at the opener past the
    // close.
    let tok = bytes_tok();
    let mut want = ids(&tok, "mull <tool_call> mull ");
    want.extend(ids(&tok, "</think> rest "));
    want.extend(ids(&tok, CALL_OPEN));
    want.extend(cycling(b"[{'a': 1}]", 40));
    let (ok, content, reasoning, calls) = one_call(
        &tok,
        "<think>\n",
        Tools::Hermes,
        ThinkEntry::Open,
        None,
        &want,
        "mull <tool_call> mull ",
    );
    if !ok {
        bad.push(format!(
            "hermes open: {content:?} reasoning={reasoning:?} calls={calls}"
        ));
    }
    // Qwen3-Coder's markup ends the span at a call opener: the opener that
    // ends it starts the program.
    let mut want = ids(&tok, "mull ");
    want.extend(ids(&tok, CALL_OPEN));
    want.extend(cycling(b"[{'a': 1}]", 40));
    let split = ChatParser::with_tags(
        "<think>\n",
        ReasoningFormat::None,
        Some(Tools::QwenXml(Framing::Lines, ParamKinds::default())),
        ThinkTags::THINK,
    )
    .think;
    let c = build(&tok, QWEN, &body).expect("served");
    let mut p = params(Some(c), ThinkEntry::Open);
    p.think_split = split;
    let o = run_read(&tok, &p, &want).0;
    let mut m = ChatParser::with_tags(
        "<think>\n",
        ReasoningFormat::Deepseek,
        Some(Tools::QwenXml(
            Framing::Lines,
            ParamKinds::of_tools(Some(&tools)),
        )),
        ThinkTags::THINK,
    )
    .reading_specials(&*tok);
    let parsed = m
        .try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish());
    let m = m.message();
    if !(parsed.is_ok()
        && m.reasoning == "mull "
        && m.calls.len() == 1
        && m.calls[0].name == "edit"
        && serde_json::from_str::<Value>(&m.calls[0].arguments)
            .is_ok_and(|v| v["edits"].as_array().is_some_and(|a| a.iter().all(integer))))
    {
        bad.push(format!(
            "qwen open: {:?} reasoning={:?} calls={}",
            o.content,
            m.reasoning,
            m.calls.len()
        ));
    }
    // A span the model opens itself: the opener inside it is reasoning, the
    // program starts past the close.
    let mut want = ids(&tok, "<think>mull <tool_call> mull ");
    want.extend(ids(&tok, "</think> rest "));
    want.extend(ids(&tok, CALL_OPEN));
    want.extend(cycling(b"[{'a': 1}]", 40));
    let (ok, content, reasoning, calls) = one_call(
        &tok,
        "",
        Tools::Hermes,
        ThinkEntry::MayOpen,
        None,
        &want,
        "mull <tool_call> mull ",
    );
    if !ok {
        bad.push(format!(
            "hermes may-open: {content:?} reasoning={reasoning:?} calls={calls}"
        ));
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A call opener the vocabulary holds as one special token starts the watched
/// program where that token ends the free text, the first content of a reply
/// whose span the model may still open included, with whitespace before it or
/// none: the call that follows is held to its schema, not left as the model
/// wrote it. A spelling of the opener in ordinary ids is not an opener.
#[test]
fn a_special_opener_at_the_first_content_starts_the_watched_program() {
    let pieces = Arc::new(PieceTok(&TAG_PIECES));
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::clone(&pieces)));
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": {
        "type": "object",
        "properties": {"edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"]}}}]);
    let c = build(
        &tok,
        ToolFormat::Hermes,
        &json!({"tools": tools, "tool_choice": "auto"}),
    )
    .expect("served");
    // The call the model writes names `edits` a string: only the program
    // can make it the array of integers the schema asks for.
    let written = "\n{\"name\": \"edit\", \"arguments\": {\"edits\": \"x\"}}\n";
    let held = |opener: Vec<u32>, lead: &str| {
        let mut want = ids(&tok, lead);
        want.extend(opener);
        want.extend(ids(&tok, written));
        want.push(pieces.piece(CALL_CLOSE));
        let o = run_read(&tok, &params(Some(c.clone()), ThinkEntry::MayOpen), &want).0;
        let mut m = ChatParser::with_tags(
            "",
            ReasoningFormat::Deepseek,
            Some(Tools::Hermes),
            ThinkTags::THINK,
        )
        .reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .expect("the generation parses");
        m.message().clone()
    };
    for lead in ["", "\n"] {
        let m = held(vec![pieces.piece(CALL_OPEN)], lead);
        assert_eq!(m.calls.len(), 1, "{lead:?}: {m:?}");
        let args: Value = serde_json::from_str(&m.calls[0].arguments).expect("JSON arguments");
        assert!(
            args["edits"]
                .as_array()
                .is_some_and(|a| a.iter().all(Value::is_i64)),
            "{lead:?}: {args}"
        );
    }
    // The opener's characters in ordinary ids start no program: the call is
    // content and stays as written.
    let plain: Vec<u32> = CALL_OPEN.bytes().map(|b| BYTES + u32::from(b)).collect();
    let m = held(plain, "");
    assert!(m.calls.is_empty(), "{m:?}");
    assert!(m.content.contains("\"edits\": \"x\""), "{m:?}");
}

/// DSML's opener holds one special token among ordinary ones: a watch opens
/// where that token wrote it, and the same characters in ordinary ids start no
/// program, so what follows them stays as the model wrote it.
#[test]
fn a_quoted_dsml_opener_starts_no_watched_program() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&[DSML, "</", ">\n"]))));
    let body = json!({"tools": forecast_tools(), "tool_choice": "auto"});
    for (spelling, opener) in [
        (Spelling::Joined, "<｜DSML｜tool_calls>"),
        (Spelling::Spaced, "<｜DSML｜ calls>"),
    ] {
        let c = build(&tok, ToolFormat::Dsml(spelling), &body).expect("served");
        for think in [ThinkEntry::Closed, ThinkEntry::MayOpen] {
            let quoted: Vec<u32> = format!("{opener} and more.")
                .bytes()
                .map(|b| BYTES + u32::from(b))
                .collect();
            let o = run(&tok, Some(c.clone()), think, &quoted);
            assert_eq!(o.tokens, with_eos(&tok, quoted), "{spelling:?} quoted");
            // The token's own opener starts it: the free text after is not written.
            let real = ids(&tok, &format!("{opener} and more."));
            let o = run(&tok, Some(c.clone()), think, &real);
            assert!(
                !o.content.contains("and more."),
                "{spelling:?}: {}",
                o.content
            );
        }
    }
}

// ------------------------------------------------- the object rule

/// The tools of the object-rule tests: `city` required, then `days` and `ok`
/// optional, in the schema's order.
fn city_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "maxLength": 8},
            "days": {"type": "integer"},
            "ok": {"type": "boolean"}},
        "required": ["city"]}}}])
}

/// The arguments a call over [`city_tools`] with `keys` written holds, in
/// that order.
fn city_args(keys: &[&str]) -> Value {
    let mut v = Map::new();
    for k in keys {
        let a = match *k {
            "city" => json!("Seoul"),
            "days" => json!(3),
            "ok" => json!(true),
            other => panic!("{other}"),
        };
        v.insert((*k).to_owned(), a);
    }
    Value::Object(v)
}

/// `format`'s markup of one `get_weather` call over [`city_tools`] with
/// `keys` written, in the order given.
fn city_call(format: ToolFormat, keys: &[&str]) -> String {
    let args: Vec<(&str, &str, bool)> = keys
        .iter()
        .map(|&k| match k {
            "city" => (k, "Seoul", true),
            "days" => (k, "3", false),
            "ok" => (k, "true", false),
            other => unreachable!("{other}"),
        })
        .collect();
    written_call(format, "get_weather", &args)
}

/// `format`'s markup of one call of `name` with `args` written in the order
/// given: each one's key, its value's text, and whether that is text, which the
/// formats that write JSON quote.
pub(super) fn written_call(format: ToolFormat, name: &str, args: &[(&str, &str, bool)]) -> String {
    if format == HY41 {
        return hy41(&written_call(HY4, name, args));
    }
    let mut members = Vec::new();
    for (i, &(k, v, text)) in args.iter().enumerate() {
        members.push(match format {
            HY41 => unreachable!("Hy4's, above"),
            ToolFormat::Hermes
            | ToolFormat::Mistral
            | ToolFormat::Inkling
            | ToolFormat::ErgoCall => format!(
                "{}{}: {}",
                if i == 0 { "" } else { ", " },
                Value::from(k),
                if text {
                    Value::from(v).to_string()
                } else {
                    v.to_owned()
                }
            ),
            QWEN | QWEN_CODER => format!("<parameter={k}>\n{v}\n</parameter>\n"),
            QWEN_COMPACT => format!("<parameter={k}>{v}</parameter>"),
            GLM => format!("<arg_key>{k}</arg_key><arg_value>{v}</arg_value>"),
            LINES => format!("<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n"),
            SOLAR => format!("<|tool_arg:start|>{k}<|tool_arg:value|>{v}<|tool_arg:end|>\n"),
            HY4 => format!(
                "<arg_key:6124c78e>{k}</arg_key:6124c78e><arg_value:6124c78e>{v}</arg_value:6124c78e>"
            ),
            ToolFormat::Dsml(_) => format!(
                "<｜DSML｜parameter name=\"{k}\" string=\"{text}\">{v}</｜DSML｜parameter>\n"
            ),
            ToolFormat::MuseSpark => format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n"),
            ToolFormat::ErnieXml => format!("<parameter name=\"{k}\">{v}</parameter>"),
            ToolFormat::Unparsed => unreachable!("a parsed format"),
        });
    }
    let members = members.concat();
    let joined = match format {
        HY41 => unreachable!("Hy4's, above"),
        ToolFormat::Hermes => format!(
            "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{{members}}}}}\n</tool_call>"
        ),
        QWEN | QWEN_CODER | QWEN_COMPACT => {
            format!("<tool_call>\n<function={name}>\n{members}</function>\n</tool_call>")
        }
        GLM => format!("<tool_call>{name}{members}</tool_call>"),
        LINES => format!("<tool_call>{name}\n{members}</tool_call>"),
        SOLAR => format!("<|tool_call:start|>{name}\n{members}<|tool_call:end|>"),
        HY4 => format!(
            "<tool_calls:6124c78e><tool_call:6124c78e>{name}{members}</tool_call:6124c78e></tool_calls:6124c78e>"
        ),
        ToolFormat::Dsml(_) => format!(
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"{name}\">\n{members}\
             </｜DSML｜invoke>\n</｜DSML｜tool_calls>"
        ),
        ToolFormat::MuseSpark => format!(
            " to={name}<|message|><atem:function_calls>\n\
             <atem:invoke name=\"{name}\">\n{members}</atem:invoke>\n</atem:function_calls>"
        ),
        ToolFormat::Mistral => format!("[TOOL_CALLS]{name}[ARGS]{{{members}}}"),
        ToolFormat::Inkling => format!(
            "<|message_model|>{name}<|content_invoke_tool_json|>\
             {{\"name\":\"{name}\",\"args\":{{{members}}}}}<|end_message|>"
        ),
        ToolFormat::ErnieXml => format!(
            "<ernie:tool_call>\n<invoke name=\"{name}\">{members}</invoke>\n</ernie:tool_call>"
        ),
        ToolFormat::ErgoCall => {
            format!("<ctrl3>{{\"name\":\"{name}\",\"arguments\":{{{members}}}}}<ctrl4>")
        }
        ToolFormat::Unparsed => unreachable!("a parsed format"),
    };
    match format {
        ToolFormat::Dsml(Spelling::Spaced) => joined
            .replace("｜DSML｜tool_calls", "｜DSML｜ calls")
            .replace("｜DSML｜invoke", "｜DSML｜ invoke")
            .replace("｜DSML｜parameter", "｜DSML｜ parameter"),
        _ => joined,
    }
}

/// The object rule, llama.cpp's (`_build_object_rule`): a tool's optional
/// parameters may be left out — under the watch and under a forced call, in
/// every format — any subset of them in the schema's order, and a required
/// one is still forced (a script that leaves it out answers a call that
/// holds it).
#[test]
fn optional_parameters_may_be_left_out_in_schema_order() {
    let tok = bytes_tok();
    let tools = city_tools();
    let subsets: [&[&str]; 4] = [
        &["city"],
        &["city", "days"],
        &["city", "ok"],
        &["city", "days", "ok"],
    ];
    for format in [
        ToolFormat::Hermes,
        QWEN,
        QWEN_COMPACT,
        GLM,
        LINES,
        SOLAR,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::Mistral,
        ToolFormat::ErnieXml,
        ToolFormat::ErgoCall,
    ] {
        for keys in subsets {
            let body = json!({"tools": tools, "tool_choice": "auto"});
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            // [`city_call`] opens with the format's own call opener.
            let mut want = ids(&tok, "sure. ");
            want.extend(ids(&tok, &city_call(format, keys)));
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            let mut m = parser(format, &tools);
            m.try_push(&o.content, &o.specials)
                .and_then(|_| m.try_finish())
                .unwrap_or_else(|e| panic!("{format:?} {keys:?}: {e}: {}", o.content));
            let m = m.message();
            assert_eq!(m.calls.len(), 1, "{format:?} {keys:?}: {}", o.content);
            assert_eq!(m.calls[0].name, "get_weather", "{format:?}");
            let args: Value = serde_json::from_str(&m.calls[0].arguments)
                .unwrap_or_else(|e| panic!("{format:?} {keys:?}: {e}: {}", o.content));
            assert_eq!(args, city_args(keys), "{format:?} {keys:?}: {}", o.content);
        }
    }
    for format in [
        ToolFormat::Hermes,
        QWEN,
        QWEN_COMPACT,
        GLM,
        LINES,
        SOLAR,
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::MuseSpark,
        ToolFormat::Inkling,
        ToolFormat::ErnieXml,
        ToolFormat::ErgoCall,
    ] {
        for keys in subsets {
            let body = json!({"tools": tools, "tool_choice": "required"});
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let want = ids(&tok, &city_call(format, keys));
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            let mut m = parser(format, &tools);
            m.try_push(&o.content, &o.specials)
                .and_then(|_| m.try_finish())
                .unwrap_or_else(|e| panic!("{format:?} {keys:?}: {e}: {}", o.content));
            let m = m.message();
            assert_eq!(m.calls.len(), 1, "{format:?} {keys:?}: {}", o.content);
            assert_eq!(m.calls[0].name, "get_weather", "{format:?}");
            let args: Value = serde_json::from_str(&m.calls[0].arguments)
                .unwrap_or_else(|e| panic!("{format:?} {keys:?}: {e}: {}", o.content));
            assert_eq!(args, city_args(keys), "{format:?} {keys:?}: {}", o.content);
        }
        // The required parameter stays forced: rows that favour nothing of
        // the call still answer one whose arguments hold it.
        let body = json!({"tools": tools, "tool_choice": "required"});
        let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        let wrong = vec![BYTES + u32::from(b'Z'); 300];
        let o = run(&tok, Some(c), ThinkEntry::Closed, &wrong);
        let calls = scanned(format, &tools, &o.content);
        let [(name, args)] = calls.as_slice() else {
            panic!("{format:?}: {}", o.content);
        };
        assert_eq!(name, "get_weather", "{format:?}");
        assert!(args["city"].is_string(), "{format:?}: {args}");
    }
}

/// An object whose properties are all optional may leave every one of them
/// out — the empty arguments in the formats that need no parameter text of
/// their own for it (a DSML invoke writes the template's own empty line,
/// the next test), and the empty object of a `response_format` json_schema.
#[test]
fn an_object_with_no_required_property_may_be_empty() {
    let tok = bytes_tok();
    let tools = json!([{"type": "function", "function": {"name": "get_time", "parameters": {
        "type": "object", "properties": {"zone": {"type": "integer"}}}}}]);
    for format in [
        ToolFormat::Hermes,
        QWEN,
        QWEN_COMPACT,
        GLM,
        LINES,
        SOLAR,
        HY4,
        ToolFormat::Mistral,
    ] {
        for keys in [&[] as &[&str], &["zone"]] {
            let body = json!({"tools": tools, "tool_choice": "auto"});
            let c = build(&tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let call = match keys {
                [] => match format {
                    ToolFormat::Hermes => {
                        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>"
                    }
                    QWEN | QWEN_CODER | QWEN_COMPACT => {
                        "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
                    }
                    GLM => "<tool_call>get_time</tool_call>",
                    LINES => "<tool_call>get_time\n</tool_call>",
                    SOLAR => "<|tool_call:start|>get_time\n<|tool_call:end|>",
                    HY4 => {
                        "<tool_calls:6124c78e><tool_call:6124c78e>get_time</tool_call:6124c78e>\
                        </tool_calls:6124c78e>"
                    }
                    ToolFormat::Mistral => "[TOOL_CALLS]get_time[ARGS]{}",
                    HY41
                    | ToolFormat::Dsml(_)
                    | ToolFormat::MuseSpark
                    | ToolFormat::Inkling
                    | ToolFormat::ErnieXml
                    | ToolFormat::ErgoCall
                    | ToolFormat::Unparsed => {
                        unreachable!("not in this loop")
                    }
                },
                ["zone"] => match format {
                    ToolFormat::Hermes => {
                        "<tool_call>\n{\"name\": \"get_time\", \
                        \"arguments\": {\"zone\": 1}}\n</tool_call>"
                    }
                    QWEN | QWEN_CODER => {
                        "<tool_call>\n<function=get_time>\n<parameter=zone>\n1\n\
                        </parameter>\n</function>\n</tool_call>"
                    }
                    QWEN_COMPACT => {
                        "<tool_call>\n<function=get_time>\n<parameter=zone>1\
                        </parameter></function>\n</tool_call>"
                    }
                    GLM => {
                        "<tool_call>get_time<arg_key>zone</arg_key><arg_value>1</arg_value>\
                        </tool_call>"
                    }
                    LINES => {
                        "<tool_call>get_time\n<arg_key>zone</arg_key>\n<arg_value>1</arg_value>\n\
                        </tool_call>"
                    }
                    SOLAR => {
                        "<|tool_call:start|>get_time\n<|tool_arg:start|>zone\
                        <|tool_arg:value|>1<|tool_arg:end|>\n<|tool_call:end|>"
                    }
                    HY4 => {
                        "<tool_calls:6124c78e><tool_call:6124c78e>get_time<arg_key:6124c78e>zone\
                        </arg_key:6124c78e><arg_value:6124c78e>1</arg_value:6124c78e>\
                        </tool_call:6124c78e></tool_calls:6124c78e>"
                    }
                    ToolFormat::Mistral => "[TOOL_CALLS]get_time[ARGS]{\"zone\": 1}",
                    HY41
                    | ToolFormat::Dsml(_)
                    | ToolFormat::MuseSpark
                    | ToolFormat::Inkling
                    | ToolFormat::ErnieXml
                    | ToolFormat::ErgoCall
                    | ToolFormat::Unparsed => {
                        unreachable!("not in this loop")
                    }
                },
                _ => unreachable!("two keys"),
            };
            // `call` opens with the format's own call opener.
            let mut want = ids(&tok, "sure. ");
            want.extend(ids(&tok, call));
            let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
            let mut m = parser(format, &tools);
            m.try_push(&o.content, &o.specials)
                .and_then(|_| m.try_finish())
                .unwrap_or_else(|e| panic!("{format:?} {keys:?}: {e}: {}", o.content));
            let m = m.message();
            assert_eq!(m.calls.len(), 1, "{format:?} {keys:?}: {}", o.content);
            let want = match keys {
                [] => "{}".to_owned(),
                _ => r#"{"zone":1}"#.to_owned(),
            };
            assert_eq!(
                m.calls[0].arguments, want,
                "{format:?} {keys:?}: {}",
                o.content
            );
        }
    }
    // A `response_format` json_schema follows the same rule: an optional
    // property may be left out, and an object of optionals only may be `{}`.
    let with_required = json!({"type": "object", "properties": {
        "city": {"type": "string", "maxLength": 8}, "days": {"type": "integer"}},
        "required": ["city"]});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&with_required)).expect("served");
    let o = run(
        &tok,
        Some(c),
        ThinkEntry::Closed,
        &ids(&tok, r#"{"city": "Seoul"}"#),
    );
    assert_eq!(o.content, r#"{"city": "Seoul"}"#);
    let all_optional = json!({"type": "object", "properties": {
        "days": {"type": "integer"}, "ok": {"type": "boolean"}}});
    let c = build(&tok, ToolFormat::Hermes, &schema_body(&all_optional)).expect("served");
    let o = run(&tok, Some(c.clone()), ThinkEntry::Closed, &ids(&tok, "{}"));
    assert_eq!(o.content, "{}");
    let o = run(
        &tok,
        Some(c),
        ThinkEntry::Closed,
        &ids(&tok, r#"{"ok": false}"#),
    );
    assert_eq!(o.content, r#"{"ok": false}"#);
}

/// A DSML invoke whose parameters are all optional writes the template's own
/// empty line where the model leaves every one of them out, as it does for a
/// call of no parameters. Mutant: the empty alternative writes no newline.
#[test]
fn a_dsml_invoke_with_no_parameter_written_keeps_its_empty_line() {
    let tok = bytes_tok();
    let tools = json!([{"type": "function", "function": {"name": "get_time", "parameters": {
        "type": "object", "properties": {"zone": {"type": "integer"}}}}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let format = ToolFormat::Dsml(Spelling::Joined);
    let c = build(&tok, format, &body).expect("served");
    let call = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_time\">\n\n\
                </｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let mut want = ids(&tok, "sure. ");
    want.extend(ids(&tok, call));
    let o = run(&tok, Some(c), ThinkEntry::Closed, &want);
    assert!(o.content.contains(call), "{}", o.content);
    let mut m = parser(format, &tools);
    m.try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish())
        .expect("the answer parses");
    let m = m.message();
    assert_eq!(m.calls.len(), 1, "{}", o.content);
    assert_eq!(m.calls[0].arguments, "{}", "{}", o.content);
    assert_eq!(o.stop, StopKind::Eos);
}

// PIN(2026-11-01): `an_auto_watch_is_armed_only_on_an_engine_that_cuts_into_its_passes` removed: every engine arms the auto watch now, its pick reading the opener inside a pass.
// PIN(2026-11-01): `a_waiting_watch_takes_the_passes_and_its_call_the_rows` and
// `a_watch_on_an_engine_that_cuts_no_pass_steps_and_never_resets` removed: no pass is cut at the opener now;
// `a_watch_drafts_its_free_text_and_its_call` and `a_watch_on_an_engine_that_drafts_no_sampled_pass_steps` hold the passes.

/// What a [`Passes`] engine was asked, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// A step, and whether its row was read.
    Step(bool),
    /// A greedy drafted pass, which hands no row out.
    Pass,
    /// A drafted pass whose verified rows the request's pick reads.
    Sampled,
    /// A cut to this many positions.
    Cut(usize),
    /// A reset.
    Reset,
}

/// A drafting engine whose row at each position after the prompt's last is
/// [`row`]'s at that step: it favours `want`'s id there, the end of
/// generation once `want` is spent, and its draft proposes that id. A pass
/// keeps three ids: a greedy one the rows' argmaxes; a sampled one (on an
/// engine that drafts sampled requests, where `sampled`) the request's pick
/// from each verified row, stopping after the first pick that is not the
/// draft's or that ends the pass. The rows follow the positions fed whatever the calls were.
struct Passes {
    tok: Arc<dyn Tokenizer>,
    want: Vec<u32>,
    sampled: bool,
    pos: usize,
    /// The position of the prompt's last id, once stepped.
    start: Option<usize>,
    asked: Arc<Mutex<Vec<Asked>>>,
}

impl Passes {
    fn ask(&self, a: Asked) {
        self.asked.lock().expect("the log").push(a);
    }
}

impl Engine for Passes {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.pos += ids.len();
        Ok(())
    }
    fn next(&mut self, _last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.ask(Asked::Step(out.is_some()));
        let start = *self.start.get_or_insert(self.pos);
        let (logits, id) = row(&*self.tok, &self.want, self.pos - start);
        self.pos += 1;
        if let Some(out) = out {
            out.copy_from_slice(&logits);
        }
        Ok(id)
    }
    fn advance(&mut self, _last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        self.ask(Asked::Pass);
        let start = self.start.expect("the prompt's last id was stepped");
        for _ in 0..3 {
            out.push(row(&*self.tok, &self.want, self.pos - start).1);
            self.pos += 1;
        }
        Ok(Drafted {
            proposed: 2,
            accepted: 2,
        })
    }
    fn advance_rows(&self) -> usize {
        3
    }
    fn advance_sampled(
        &mut self,
        _last: u32,
        history: Vec<u32>,
        mut sampler: Sampler,
        _best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        self.ask(Asked::Sampled);
        let start = self.start.expect("the prompt's last id was stepped");
        let mut seen = history.clone();
        for _ in 0..3 {
            let (logits, draft) = row(&*self.tok, &self.want, self.pos - start);
            let id = sampler.sample_whole(&logits, &seen);
            seen.push(id);
            out.push(id);
            self.pos += 1;
            if sampler.ends_pass() || id != draft {
                break;
            }
        }
        let accepted = out.len() - 1;
        (
            Ok(Drafted {
                proposed: 2,
                accepted,
            }),
            history,
            sampler,
        )
    }
    fn drafts_sampled(&self) -> bool {
        self.sampled
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.ask(Asked::Cut(n));
        self.pos = n;
        Ok(())
    }
    /// Asked of the reply once the prompt's last id was stepped; the reset a
    /// fresh slot's request opens with is not the reply's.
    fn reset(&mut self) -> Result<(), EngineError> {
        if self.start.is_some() {
            self.ask(Asked::Reset);
        }
        self.pos = 0;
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        4096
    }
    fn describe(&self) -> String {
        "passes".to_owned()
    }
}

/// One generation of `p` from "hi" on a [`Passes`] engine whose rows favour
/// `want`, the jump arm `jump`, that drafts sampled requests where `sampled`,
/// and what the engine was asked; the outcome, or the generation's error.
fn run_passes_with(
    tok: &Arc<dyn Tokenizer>,
    p: &GenParams,
    want: &[u32],
    jump: bool,
    sampled: bool,
) -> (Result<Outcome, GenError>, Vec<Asked>) {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let mut slot = Slot::new(Box::new(Passes {
        tok: Arc::clone(tok),
        want: want.to_vec(),
        sampled,
        pos: 0,
        start: None,
        asked: Arc::clone(&asked),
    }))
    .schema_jump(jump);
    let o = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode("hi"),
        p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    );
    let asked = asked.lock().expect("the log").clone();
    (o, asked)
}

/// [`run_passes_with`] of a greedy request following `c` (none for free
/// text) with the span `think` left, which ends in an answer.
fn run_passes(
    tok: &Arc<dyn Tokenizer>,
    c: Option<Constraint>,
    think: ThinkEntry,
    want: &[u32],
    jump: bool,
    sampled: bool,
) -> (Outcome, Vec<Asked>) {
    let (o, asked) = run_passes_with(tok, &params(c, think), want, jump, sampled);
    (o.expect("a generation"), asked)
}

/// A watch drafts on an engine that drafts sampled requests: a
/// `tool_choice: auto` request with tools takes every id after the prompt's
/// through the engine's passes, its pick reading the free text inside each
/// pass — the think span's own close, then the call opener — and every id a
/// pass keeps after the opener's is the program's pick from its verified
/// row: the Python literal the rows favour never lands. Wherever the
/// opener's last id falls in a pass, on either arm, with or without the
/// model's reasoning first, the answer is the one plain steps give over the
/// same rows, the prompt's step reads no row, and nothing is cut or reset.
/// Mutant: the pick watches no free text inside a pass, and the literal
/// lands in the call.
#[test]
fn a_watch_drafts_its_free_text_and_its_call() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    for think in [ThinkEntry::Closed, ThinkEntry::Open] {
        for lead in ["a", "ab", "abc"] {
            let mut want = Vec::new();
            if think == ThinkEntry::Open {
                want.extend(ids(&tok, "plan"));
                want.extend(ids(&tok, ThinkTags::THINK.close));
            }
            want.extend(ids(&tok, &format!("sure {lead}. ")));
            want.extend(ids(&tok, CALL_OPEN));
            // The generated index of the opener's last id.
            let opener = want.len() - 1;
            want.extend(cycling(b"[{'a': 1}]", 120));
            let stepped = run(
                &tok,
                Some(build(&tok, QWEN, &body).expect("served")),
                think,
                &want,
            );
            for jump in [false, true] {
                let label = format!("think={think:?} lead={lead} jump={jump}");
                let c = build(&tok, QWEN, &body).expect("served");
                let (o, asked) = run_passes(&tok, Some(c), think, &want, jump, true);
                assert_eq!(o.content, stepped.content, "{label}");
                assert_eq!(o.tokens, stepped.tokens, "{label}");
                assert!(
                    !asked
                        .iter()
                        .any(|a| matches!(a, Asked::Reset | Asked::Cut(_))),
                    "{label}: {asked:?}"
                );
                // The prompt's step, then passes up to the one that keeps the
                // opener: the first id from the prompt's step, three a pass.
                let passes = opener.div_ceil(3);
                assert_eq!(asked[0], Asked::Step(false), "{label}: {asked:?}");
                assert!(
                    asked[1..=passes].iter().all(|a| *a == Asked::Sampled),
                    "{label}: {asked:?}"
                );
                // The step arm's call drafts to its close too.
                if !jump {
                    assert!(
                        asked[1..].iter().all(|a| *a == Asked::Sampled),
                        "{label}: {asked:?}"
                    );
                }
                let mut m = parser(QWEN, &tools).reading_specials(&*tok);
                m.try_push(&o.content, &o.specials)
                    .and_then(|_| m.try_finish())
                    .expect("the answer parses");
                let m = m.message();
                assert_eq!(m.calls.len(), 1, "{label}: {}", o.content);
                assert!(
                    serde_json::from_str::<Value>(&m.calls[0].arguments).is_ok_and(|v| v["edits"]
                        .as_array()
                        .is_some_and(|a| a.iter().all(integer))),
                    "{label}: {}",
                    o.content
                );
                assert!(
                    o.content.contains(&format!("sure {lead}. ")),
                    "{label}: {}",
                    o.content
                );
            }
        }
    }
}

/// A request with no tools takes the drafting engine's greedy passes as it
/// did: the prompt's step reads no row, and every id after it comes from a
/// pass that hands no row out, whether or not the engine drafts sampled
/// requests.
#[test]
fn a_request_with_no_tools_keeps_its_passes() {
    let tok = bytes_tok();
    let want = ids(&tok, "plain text, no call <tool_call> at all");
    for sampled in [true, false] {
        let (o, asked) = run_passes(&tok, None, ThinkEntry::Closed, &want, true, sampled);
        assert_eq!(o.content, "plain text, no call <tool_call> at all");
        assert_eq!(asked[0], Asked::Step(false), "sampled={sampled}: {asked:?}");
        assert!(
            asked[1..].iter().all(|a| *a == Asked::Pass),
            "sampled={sampled}: {asked:?}"
        );
        assert_eq!(
            asked.len(),
            1 + want.len().div_ceil(3),
            "sampled={sampled}: {asked:?}"
        );
    }
}

/// On a drafting engine that drafts no sampled request, a watch steps, as a
/// request that reads its rows does there, and reads no row while it waits:
/// the answer is the step arm's, on either arm, and nothing is cut or reset.
#[test]
fn a_watch_on_an_engine_that_drafts_no_sampled_pass_steps() {
    let tok = bytes_tok();
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    for lead in ["ab", "abc", "a"] {
        let mut want = ids(&tok, &format!("sure {lead}. "));
        want.extend(ids(&tok, CALL_OPEN));
        let opener = want.len() - 1;
        want.extend(cycling(b"[{'a': 1}]", 40));
        let stepped = run(
            &tok,
            Some(build(&tok, QWEN, &body).expect("served")),
            ThinkEntry::Closed,
            &want,
        );
        for jump in [false, true] {
            let label = format!("lead={lead} jump={jump}");
            let c = build(&tok, QWEN, &body).expect("served");
            let (o, asked) = run_passes(&tok, Some(c), ThinkEntry::Closed, &want, jump, false);
            assert_eq!(o.content, stepped.content, "{label}");
            assert_eq!(o.tokens, stepped.tokens, "{label}");
            assert!(
                asked.iter().all(|a| matches!(a, Asked::Step(_))),
                "{label}: {asked:?}"
            );
            // The prompt's step and one a free-text id up to the opener's
            // last, none reading its row.
            assert!(
                asked[..=opener].iter().all(|a| *a == Asked::Step(false)),
                "{label}: {asked:?}"
            );
        }
    }
}

/// An engine whose every row is `row`.
struct Flat {
    tok: Arc<dyn Tokenizer>,
    row: Vec<f32>,
}

impl Engine for Flat {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, _ids: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }
    fn next(&mut self, _last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        if let Some(out) = out {
            out.copy_from_slice(&self.row);
        }
        Ok(sampling::argmax(&self.row))
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        4096
    }
    fn describe(&self) -> String {
        "flat".to_owned()
    }
}

/// A greedy request that changes its rows (`ignore_eos`, a `logit_bias` on the
/// engine's pick) ties `-0.0` and `+0.0` by id, as the engine's argmax does,
/// whether or not a watch waits in its free text: the ids are the unwatched
/// request's. The row puts the end of generation first, then `-0.0` at the
/// lower id and `+0.0` at the higher over a floor below zero. Mutant: the
/// waiting watch's copy of the row keeps the zero signs, so the higher id wins
/// the `total_cmp` tie.
#[test]
fn a_waiting_watch_ties_signed_zeros_as_an_unwatched_request_does() {
    let tok = bytes_tok();
    let (low, high) = (BYTES + u32::from(b'x'), BYTES + u32::from(b'y'));
    let mut row = vec![-1.0; tok.n_vocab()];
    row[tok.eos() as usize] = 1.0;
    row[low as usize] = -0.0;
    row[high as usize] = 0.0;
    let body = json!({"tools": forecast_tools(), "tool_choice": "auto"});
    let ask = |constraint: Option<Constraint>, ignore_eos: bool, bias: Vec<(u32, f32)>| {
        let mut p = params(constraint, ThinkEntry::Closed);
        p.n_predict = 3;
        p.ignore_eos = ignore_eos;
        p.logit_bias = bias;
        let mut slot = Slot::new(Box::new(Flat {
            tok: Arc::clone(&tok),
            row: row.clone(),
        }))
        .schema_jump(false);
        generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("a generation")
    };
    for (ignore_eos, bias) in [(true, Vec::new()), (false, vec![(tok.eos(), -5.0)])] {
        let plain = ask(None, ignore_eos, bias.clone());
        assert_eq!(plain.tokens, [low; 3], "ignore_eos={ignore_eos}");
        let c = build(&tok, QWEN, &body).expect("served");
        let watched = ask(Some(c), ignore_eos, bias);
        assert_eq!(watched.tokens, plain.tokens, "ignore_eos={ignore_eos}");
    }
}

/// A sampled step in a watch's free text is the unwatched request's step: the
/// sampler draws from the engine's row (a copy only where the request
/// changes its rows), and the program's mask of the row is built for no id
/// while the watch waits. With the engine's rows and the sampler's seed the
/// same, a watched request that never opens a call returns the ids an
/// unwatched one does, whether it samples, bans the end of generation or
/// biases an id; a call that does open is drawn through the mask.
/// Mutant: a waiting walk draws through [`Draw::Sampled`] as a program does.
#[test]
fn a_waiting_watch_draws_free_text_as_an_unwatched_request_does() {
    let tok = bytes_tok();
    let body = json!({"tools": forecast_tools(), "tool_choice": "auto"});
    let plain_ids = |p: &GenParams, seed: u64| scripted_in(&tok, p, seed, Vec::new(), false, 4096);
    let mut distinct = std::collections::HashSet::new();
    for (temperature, ignore_eos, bias) in [
        (0.8, false, Vec::new()),
        (0.8, true, Vec::new()),
        (0.8, false, vec![(BYTES + u32::from(b'e'), 3.0)]),
        (0.0, true, Vec::new()),
        (0.0, false, vec![(tok.eos(), -9.0)]),
    ] {
        for seed in [1, 2, 3] {
            let label =
                format!("t={temperature} ignore_eos={ignore_eos} bias={bias:?} seed={seed}");
            let mut p = params(None, ThinkEntry::Closed);
            p.n_predict = 60;
            p.sampling.temperature = temperature;
            p.sampling.seed = seed;
            p.ignore_eos = ignore_eos;
            p.logit_bias = bias.clone();
            let plain = plain_ids(&p, seed);
            p.constraint = Some(build(&tok, QWEN, &body).expect("served"));
            let before = program::masks();
            let watched = plain_ids(&p, seed);
            assert_eq!(program::masks(), before, "{label}: a mask while waiting");
            assert_eq!(watched.out.tokens, plain.out.tokens, "{label}");
            assert_eq!(watched.out.content, plain.out.content, "{label}");
            distinct.insert((temperature.to_bits(), plain.out.tokens));
        }
    }
    assert!(
        distinct.len() > 5,
        "the seeds draw apart: {}",
        distinct.len()
    );
    // A call that opens is drawn through the mask.
    let mut want = ids(&tok, "sure. ");
    want.extend(ids(&tok, CALL_OPEN));
    let peaks: Peaks = (0..want.len())
        .map(|i| (want[..i].to_vec(), vec![(want[i], 50.0)]))
        .collect();
    let mut p = params(
        Some(build(&tok, QWEN, &body).expect("served")),
        ThinkEntry::Closed,
    );
    p.n_predict = 60;
    p.sampling.temperature = 0.8;
    p.sampling.seed = 1;
    let before = program::masks();
    let r = scripted_in(&tok, &p, 1, peaks, false, 4096);
    assert!(r.out.content.starts_with("sure. "), "{}", r.out.content);
    assert!(program::masks() > before, "the call's picks are masked");
}

/// The pieces a text opener splits into, the second carrying what follows
/// it: the program's own newline, or a byte no call program starts with.
const SPLIT_OPENER: [&str; 3] = ["<tool_call", ">\n", ">x"];

/// A text opener split over decoded pieces opens the watch, and the text
/// after it in the piece that ends it is the program's first: the call that
/// follows is held to its schema. Text after the opener that the program
/// does not start with is the named error, never free text inside a call,
/// on a step and inside a pass alike, a token limit that ends the request on
/// the id that wrote it included — unless a stop word ends the request at
/// the opener first: then it ends as a stop word ends it, the stop and the
/// text after it left out.
/// Mutant: the opener's suffix is refused before the stop words are read,
/// and the stopped request fails; the limit is read before the refusal, and
/// the refused text returns as a success; or a refusal drafted behind ids a
/// pass kept is returned before they are taken, and a limit among them is
/// lost.
#[test]
fn a_text_opener_split_over_pieces_opens_the_watch() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&SPLIT_OPENER))));
    let piece = |text: &str| PieceTok(&SPLIT_OPENER).piece(text);
    let schema = json!({"type": "object", "properties": {
        "edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "edit", "parameters": schema}}]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let mut want = ids(&tok, "sure. ");
    want.extend([piece("<tool_call"), piece(">\n")]);
    want.extend(cycling(b"[{'a': 1}]", 120));
    let o = run(
        &tok,
        Some(build(&tok, QWEN, &body).expect("served")),
        ThinkEntry::Closed,
        &want,
    );
    let mut m = parser(QWEN, &tools).reading_specials(&*tok);
    m.try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish())
        .expect("the answer parses");
    let m = m.message();
    assert_eq!(m.calls.len(), 1, "{}", o.content);
    assert!(
        serde_json::from_str::<Value>(&m.calls[0].arguments)
            .is_ok_and(|v| v["edits"].as_array().is_some_and(|a| a.iter().all(integer))),
        "{}",
        o.content
    );
    assert!(
        o.content.starts_with("sure. <tool_call>\n"),
        "{}",
        o.content
    );
    let mut want = ids(&tok, "sure. ");
    want.extend([piece("<tool_call"), piece(">x")]);
    let p = params(
        Some(build(&tok, QWEN, &body).expect("served")),
        ThinkEntry::Closed,
    );
    let by_steps = |p: &GenParams, want: &[u32]| {
        let mut slot = Slot::new(Box::new(Rows {
            tok: Arc::clone(&tok),
            want: want.to_vec(),
            k: 0,
            read: Arc::new(Mutex::new(Vec::new())),
        }))
        .schema_jump(false);
        generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut Timings::default(),
        )
    };
    let Err(e) = by_steps(&p, &want) else {
        panic!("text after the opener outside the program");
    };
    let refused = |e: &GenError| {
        matches!(e, GenError::Constrained(super::StepError::NoAllowed { why, .. })
            if why.contains("after the call opener"))
    };
    assert!(refused(&e), "{e}");
    let (e, _) = run_passes_with(&tok, &p, &want, false, true);
    assert!(
        e.as_ref().err().is_some_and(refused),
        "a pass: {:?}",
        e.err()
    );
    // The refusal belongs to the id that wrote the text: a limit that ends the
    // request on that id returns it, and a limit before the id leaves it
    // unread, wherever the id falls among the three a pass keeps.
    for lead in ["sure. ", "sure.. ", "sure... "] {
        let mut want = ids(&tok, lead);
        want.extend([piece("<tool_call"), piece(">x")]);
        let mut limited = p.clone();
        for n in 1..=want.len() {
            limited.n_predict = i64::try_from(n).expect("a short script");
            let by_pass = run_passes_with(&tok, &limited, &want, false, true).0;
            for (arm, r) in [("steps", by_steps(&limited, &want)), ("a pass", by_pass)] {
                if n == want.len() {
                    assert!(
                        r.as_ref().err().is_some_and(refused),
                        "{arm} at limit {n} of {lead:?}: {:?}",
                        r.err()
                    );
                } else {
                    let o = r.unwrap_or_else(|e| panic!("{arm} at limit {n} of {lead:?}: {e}"));
                    assert_eq!(
                        (o.stop, o.tokens.len()),
                        (StopKind::Limit, n),
                        "{arm} at limit {n} of {lead:?}"
                    );
                }
            }
        }
    }
    let mut stopped = p;
    stopped.stop = vec!["<tool_call>".to_owned()];
    let (o, _) = run_read(&tok, &stopped, &want);
    assert_eq!(o.stop, StopKind::Word);
    assert_eq!(o.stopping_word, "<tool_call>");
    assert_eq!(o.content, "sure. ");
    let (o, asked) = run_passes_with(&tok, &stopped, &want, false, true);
    let o = o.expect("a stop word ends a pass's request");
    assert!(asked.contains(&Asked::Sampled), "{asked:?}");
    assert_eq!(o.stop, StopKind::Word);
    assert_eq!(o.content, "sure. ");
}

/// A merged opener piece enters a function-name choice: GLM's call opens on
/// the name, and where the vocabulary's opener is text, the piece that ends
/// it can carry the name's first characters. The watched call's names are
/// text forks, which the text after the opener enters at any character, so
/// the call completes with the name the model goes on to choose, on a step
/// and inside a pass.
/// Mutant: the names stay a choice of ids, which no text enters, and the
/// call is refused at its opener.
#[test]
fn a_merged_opener_piece_enters_a_function_name() {
    const MERGED: [&str; 2] = ["<tool_call", ">get"];
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&MERGED))));
    let piece = |text: &str| PieceTok(&MERGED).piece(text);
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {
            "type": "object", "properties": {"zone": {"type": "integer"}}, "required": ["zone"]}}},
    ]);
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let mut want = ids(&tok, "sure. ");
    want.extend([piece("<tool_call"), piece(">get")]);
    want.extend(ids(
        &tok,
        "_time<arg_key>zone</arg_key><arg_value>7</arg_value></tool_call>",
    ));
    let stepped = run(
        &tok,
        Some(build(&tok, GLM, &body).expect("served")),
        ThinkEntry::Closed,
        &want,
    );
    let (drafted, _) = run_passes(
        &tok,
        Some(build(&tok, GLM, &body).expect("served")),
        ThinkEntry::Closed,
        &want,
        false,
        true,
    );
    for (arm, o) in [("step", &stepped), ("pass", &drafted)] {
        let mut m = parser(GLM, &tools).reading_specials(&*tok);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish())
            .unwrap_or_else(|e| panic!("{arm}: {e}: {}", o.content));
        let m = m.message();
        assert_eq!(m.calls.len(), 1, "{arm}: {}", o.content);
        assert_eq!(m.calls[0].name, "get_time", "{arm}: {}", o.content);
        assert_eq!(
            m.calls[0].arguments, r#"{"zone":7}"#,
            "{arm}: {}",
            o.content
        );
    }
}

/// An object of many optional properties none of which is required is
/// refused by name before its alternatives are built: any of them may come
/// first, so the alternatives grow as the square of the properties.
#[test]
fn an_object_of_many_optional_properties_is_refused_before_it_is_built() {
    let tok = bytes_tok();
    for n in [91, 4000] {
        let props: Map<String, Value> = (0..n)
            .map(|i| (format!("p{i}"), json!({"type": "integer"})))
            .collect();
        let e = build(
            &tok,
            ToolFormat::Hermes,
            &schema_body(&json!({"type": "object", "properties": props})),
        )
        .expect_err("over the schema budget");
        assert!(
            e.outside_subset
                && e.message
                    .contains(&format!("{n} optional properties and none required")),
            "{n}: {e}"
        );
    }
}

/// The byte ids of `bytes` in the byte vocabulary.
fn byte_ids(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().map(|&b| BYTES + u32::from(b)).collect()
}

/// A generation of the byte ids `want` that stops at its token limit:
/// the content, and the text its stream sent.
fn run_to_limit(want: &[u32], n_predict: usize) -> (String, String) {
    let tok = bytes_tok();
    let mut p = params(None, ThinkEntry::Open);
    p.n_predict = i64::try_from(n_predict).expect("a limit");
    p.stream = true;
    let read = Arc::new(Mutex::new(Vec::new()));
    let mut slot = Slot::new(Box::new(Rows {
        tok: Arc::clone(&tok),
        want: want.to_vec(),
        k: 0,
        read,
    }))
    .schema_jump(false);
    let mut sent = String::new();
    let o = generate(
        &mut slot,
        &sampling::reference_factory(),
        &tok.encode("hi"),
        &p,
        &mut |e| {
            if let Event::Text(t, ..) = e {
                sent.push_str(t);
            }
            Ok(())
        },
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a generation");
    (o.content, sent)
}

/// A reply cut at its token limit inside a multi-byte character ends at its
/// last whole character, in its content and in its stream; no U+FFFD is
/// written for the held incomplete tail.
#[test]
fn a_reply_cut_inside_a_character_ends_at_the_last_whole_one() {
    let want = byte_ids("ab가나".as_bytes());
    // "ab가" is five bytes, "나" three more: four tokens into "나".
    let (content, sent) = run_to_limit(&want, 7);
    assert_eq!(content, "ab가");
    assert_eq!(sent, "ab가");
    let (content, sent) = run_to_limit(&want, 5);
    assert_eq!(content, "ab가");
    assert_eq!(sent, "ab가");
}

/// An invalid byte inside a reply is still written as U+FFFD, and a reply cut
/// right after it loses nothing.
#[test]
fn an_invalid_byte_mid_reply_is_still_a_replacement_character() {
    let want = byte_ids(b"a\xFFb\xEA\xB0");
    let (content, sent) = run_to_limit(&want, 5);
    assert_eq!(content, "a\u{FFFD}b");
    assert_eq!(sent, "a\u{FFFD}b");
}

/// Mistral 5's vocabulary: the fixture cut of its `tekken.json` (the ids its
/// fixture chats use and their parts, the bytes among them).
fn tekken_vocab() -> crate::vocab::Vocab {
    let gz: &[u8] = include_bytes!("../../../tokenizer/tests/fixtures/mistral5/tekken.json.gz");
    let mut bytes = Vec::new();
    io::Read::read_to_end(&mut flate2::read::GzDecoder::new(gz), &mut bytes)
        .expect("the fixture is gzip");
    let tok = tokenizer::Tekken::read(&bytes)
        .expect("the fixture reads")
        .tokenizer()
        .expect("the fixture loads");
    crate::vocab::Vocab::new(tok).expect("the vocabulary names its EOS")
}

/// Pieces that hold an escape whole, end inside one (`a\`, `\u00`) or finish
/// one (`3c`), a quote inside a token (`x"`), and one that joins a string's
/// opening quote and its first character (`"<`).
const ESC_PIECES: [&str; 10] = [
    r#"\""#, r"\\", r"\n", r"\u00", "3c", "</p>", "x\"", "\"}", r"a\", "\"<",
];

/// A forced call of the `write` tool a coding agent declares.
fn write_body() -> Value {
    json!({"tool_choice": "required", "tools": [{"type": "function", "function": {
        "name": "write", "parameters": {"type": "object", "properties": {
            "content": {"type": "string"}}, "required": ["content"]}}}]})
}

/// JSON string bodies as a model writes them, and the text each holds: HTML
/// with a line feed, an escaped quote and a backslash before the close; a `<`
/// and an emoji as `\u` escapes, the emoji a surrogate pair.
const BODIES: [(&str, &str); 2] = [
    (
        r#"<!doctype html>\n<p class=\"a\">x</p>\\"#,
        "<!doctype html>\n<p class=\"a\">x</p>\\",
    ),
    (r"x\u003c\ud83d\ude00y", "x<\u{1F600}y"),
];

/// The walk of `c`'s program taking its fixed ids and, at each pick, the next
/// of `free` from a row that favours it alone: the ids taken, or how many of
/// `free` it took before it refused one, wanted one past them or ended. At a
/// string's opening ([`Walk::opener`]) it takes the next of `free` where that
/// token joins the forced id, the forced id alone otherwise.
fn forced_walk(tok: &dyn Tokenizer, c: &Constraint, free: &[u32]) -> Result<Vec<u32>, usize> {
    let mut w = Walk::new(c, false);
    let mut taken = Vec::new();
    let mut k = 0;
    let pick = |w: &mut Walk, want: u32| {
        let mut row = vec![0.0f32; tok.n_vocab()];
        row[want as usize] = 1.0;
        w.choose(&row).ok().filter(|&id| id == want)
    };
    while !w.spent() {
        if w.fixes() {
            taken.push(w.choose(&[]).expect("a fixed id"));
            continue;
        }
        if let Some(opener) = w.opener() {
            let head = tok.decode(&[opener]);
            let joins = free
                .get(k)
                .is_some_and(|&id| id != opener && tok.decode(&[id]).starts_with(&head));
            if !joins {
                taken.push(pick(&mut w, opener).expect("the opener is allowed"));
                continue;
            }
        }
        let Some(&want) = free.get(k) else {
            return Err(k);
        };
        match pick(&mut w, want) {
            Some(id) => taken.push(id),
            None => return Err(k),
        }
        k += 1;
    }
    if k == free.len() { Ok(taken) } else { Err(k) }
}

/// A JSON string's first token may join its opening quote, as a model's own
/// tokenization does (tekken's ` "<` after `":`): the walk offers the forced
/// quote and every token that writes it and goes on into the body, and the
/// pick is the model's; a join past the string's limit is not offered. (2026-12-18: the quote was forced alone, so Mistral
/// 5 wrote `<p>hi</p>` as ` <p>hi</p>`, round chonk-jsonesc.)
#[test]
fn a_json_strings_first_token_may_join_its_opening_quote() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&ESC_PIECES))));
    let body = write_body();
    let c = build(&tok, ToolFormat::Hermes, &body).expect("served");
    let join = tok.encode("\"<")[0];
    assert_eq!(tok.decode(&[join]), "\"<");
    let mut free = vec![join];
    free.extend(tok.encode("p>hi</p>"));
    free.push(tok.encode("\"}")[0]);
    let taken = forced_walk(&*tok, &c, &free).unwrap_or_else(|k| panic!("refused free id {k}"));
    assert!(taken.contains(&join), "the join is taken");
    assert_eq!(
        scanned(ToolFormat::Hermes, &body["tools"], &tok.decode(&taken)),
        vec![("write".to_owned(), json!({"content": "<p>hi</p>"}))]
    );
    // A string of at most no characters has no room for the join's `<`.
    let mut tight = write_body();
    tight["tools"][0]["function"]["parameters"]["properties"]["content"]["maxLength"] = json!(0);
    let c = build(&tok, ToolFormat::Hermes, &tight).expect("served");
    let mut w = Walk::new(&c, false);
    while w.fixes() {
        w.choose(&[]).expect("a fixed id");
    }
    assert!(
        w.opener().is_some(),
        "the walk stands at the string's opening"
    );
    let mut row = vec![0.0f32; tok.n_vocab()];
    row[join as usize] = 1.0;
    assert_ne!(w.choose(&row).ok(), Some(join), "no room for the join");
}

/// A free JSON string takes JSON's escapes, whole or split across tokens, token
/// by token: over Mistral 5's tekken vocabulary in Mistral's call (whose scan
/// ends the arguments by the JSON itself, so no tag cuts a string) and over
/// Hermes' (bytes, and pieces that split escapes), each read back through its
/// scan as the text it spells. A raw line feed or a quote inside a token is no
/// body text, and Hermes' string spells no `</tool_call>`. (2026-12-18: the
/// body took no `\`, so no escape: Mistral 5's `write` wrote its file's lines
/// as one, round chonk-jsonesc.)
#[test]
fn a_json_string_takes_escapes_token_by_token() {
    let tekken: Arc<dyn Tokenizer> = Arc::new(tekken_vocab());
    let bytes = bytes_tok();
    let pieces: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&ESC_PIECES))));
    let body = write_body();
    // Each with texts that hold a raw line feed, a quote inside a token or a
    // whole close tag: the walk refuses the token that holds it.
    let cases: [(_, _, &[&str]); 3] = [
        (&tekken, ToolFormat::Mistral, &["ab\ncd"]),
        (&bytes, ToolFormat::Hermes, &["ab\ncd", "a</tool_call>b"]),
        (
            &pieces,
            ToolFormat::Hermes,
            &["ab\ncd", "ax\"b", "a</tool_call>b"],
        ),
    ];
    for (tok, format, bad) in cases {
        let c = build(tok, format, &body).unwrap_or_else(|e| panic!("{format:?}: {e}"));
        for (escaped, text) in BODIES {
            let mut free = tok.encode(escaped);
            free.push(tok.encode("\"}")[0]);
            let taken = forced_walk(&**tok, &c, &free).unwrap_or_else(|k| {
                panic!(
                    "{format:?}: the walk refused free id {k} of {:?}",
                    free.iter().map(|&id| tok.decode(&[id])).collect::<Vec<_>>()
                )
            });
            let out = tok.decode(&taken);
            assert_eq!(
                scanned(format, &body["tools"], &out),
                vec![("write".to_owned(), json!({"content": text}))],
                "{format:?}: {out}"
            );
        }
        for text in bad {
            let free = tok.encode(text);
            let texts: Vec<String> = free.iter().map(|&id| tok.decode(&[id])).collect();
            let at = (0..texts.len()).find(|&k| {
                let p = &texts[k];
                p.contains('\n')
                    || (p.contains('"') && !p.starts_with('"'))
                    || texts[..=k].concat().contains("</tool_call>")
            });
            let at =
                at.unwrap_or_else(|| panic!("{format:?}: no token holds the fault in {texts:?}"));
            assert_eq!(
                forced_walk(&**tok, &c, &free),
                Err(at),
                "{format:?}: {texts:?}"
            );
        }
    }
}
