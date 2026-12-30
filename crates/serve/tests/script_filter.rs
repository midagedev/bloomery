//! End-to-end HTTP tests for the output-language script filter (`--output-lang`
//! / `Server::with_script_filter` and per-request `output_lang`,
//! `output_lang_bias`, `output_lang_scope`, `output_lang_gloss`).

use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;

use serde_json::{Value, json};
use serve::flag::ScriptFlags;
use serve::script::{Scope, ScriptFilter, ScriptSet, Strength};
use serve::{
    Decoder, Drafted, Engine, EngineError, FATAL_LINGER, Sampler, Server, ServerConfig, SlotConfig,
    Tokenizer,
};

/// Minimal byte-aware vocabulary for testing script filtering over HTTP:
/// 0: `<|eos|>` (special / stop)
/// 1: `<think>` (special)
/// 2: `</think>` (special)
/// 3: `"안녕"` (Korean)
/// 4: `"问题"` (Chinese / CJK)
/// 5: `"あ"` (Japanese Hiragana)
/// 6: `"。"` (Chinese fullwidth period)
/// 7: `"「"` (Korean corner bracket)
/// 8: `[0xE6]` (unambiguous CJK lead byte for `'是'` = `E6 98 AF`)
/// 9: `[0x98, 0xAF]` (UTF-8 continuation completing `'是'`)
/// 10: `"!"` (ASCII)
/// 11: `"{"`
/// 12: `"}"`
/// 13: `"\""`
/// 14: `":"`
/// 15: `"k"`
/// 16: `" "`
/// 17: `"\n"`
/// 18: `[0xE3]` (a lead byte the Korean set allows: `ㅋ`, `「`, `〈`)
/// 19: `[0x80]` (continuation: `E3 80` can still reach `〈`, `「`)
/// 20: `[0x82]` (continuation completing `。` after `E3 80`, banned under Korean)
/// 21: `[0x88]` (continuation completing `〈` after `E3 80`, allowed under Korean)
/// 22: `"P"` (ASCII)
/// 23: `"("`
/// 24: `")"`
struct ScriptVocab {
    pieces: Vec<Vec<u8>>,
}

impl ScriptVocab {
    fn new() -> Arc<ScriptVocab> {
        Arc::new(ScriptVocab {
            pieces: vec![
                b"<|eos|>".to_vec(),
                b"<think>".to_vec(),
                b"</think>".to_vec(),
                "안녕".as_bytes().to_vec(),
                "问题".as_bytes().to_vec(),
                "あ".as_bytes().to_vec(),
                "。".as_bytes().to_vec(),
                "「".as_bytes().to_vec(),
                vec![0xE6],
                vec![0x98, 0xAF],
                b"!".to_vec(),
                b"{".to_vec(),
                b"}".to_vec(),
                b"\"".to_vec(),
                b":".to_vec(),
                b"k".to_vec(),
                b" ".to_vec(),
                b"\n".to_vec(),
                vec![0xE3],
                vec![0x80],
                vec![0x82],
                vec![0x88],
                b"P".to_vec(),
                b"(".to_vec(),
                b")".to_vec(),
            ],
        })
    }
}

impl Tokenizer for ScriptVocab {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(after) = rest.strip_prefix("<think>") {
                out.push(1);
                rest = after;
            } else if let Some(after) = rest.strip_prefix("</think>") {
                out.push(2);
                rest = after;
            } else if let Some(after) = rest.strip_prefix("안녕") {
                out.push(3);
                rest = after;
            } else if let Some(after) = rest.strip_prefix("问题") {
                out.push(4);
                rest = after;
            } else if let Some(after) = rest.strip_prefix('{') {
                out.push(11);
                rest = after;
            } else if let Some(after) = rest.strip_prefix('}') {
                out.push(12);
                rest = after;
            } else if let Some(after) = rest.strip_prefix('"') {
                out.push(13);
                rest = after;
            } else if let Some(after) = rest.strip_prefix(':') {
                out.push(14);
                rest = after;
            } else if let Some(after) = rest.strip_prefix('k') {
                out.push(15);
                rest = after;
            } else if let Some(after) = rest.strip_prefix(' ') {
                out.push(16);
                rest = after;
            } else if let Some(after) = rest.strip_prefix('\n') {
                out.push(17);
                rest = after;
            } else {
                // Map any other prompt characters to ASCII `!` so prompts stay short.
                let ch = rest.chars().next().expect("non-empty");
                out.push(10);
                rest = &rest[ch.len_utf8()..];
            }
        }
        out
    }

    fn guard<'a>(&self, text: &'a str, _: &str) -> Cow<'a, str> {
        Cow::Borrowed(text)
    }

    fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
        self.encode(&text.replace(mark, ""))
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if let Some(p) = self.pieces.get(id as usize) {
                raw.extend_from_slice(p);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn piece_bytes(&self, id: u32) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.pieces.get(id as usize).map_or(&[], Vec::as_slice))
    }

    fn decoder(&self) -> Box<dyn Decoder> {
        struct D {
            pieces: Vec<Vec<u8>>,
            pending: Vec<u8>,
        }
        impl Decoder for D {
            fn push(&mut self, id: u32) -> Option<String> {
                if let Some(p) = self.pieces.get(id as usize) {
                    self.pending.extend_from_slice(p);
                }
                let mut out = String::new();
                loop {
                    match std::str::from_utf8(&self.pending) {
                        Ok(s) => {
                            out.push_str(s);
                            self.pending.clear();
                            break;
                        }
                        Err(e) => {
                            let valid = e.valid_up_to();
                            out.push_str(
                                std::str::from_utf8(&self.pending[..valid]).unwrap_or_default(),
                            );
                            match e.error_len() {
                                None => {
                                    self.pending.drain(..valid);
                                    break;
                                }
                                Some(bad) => {
                                    out.push(char::REPLACEMENT_CHARACTER);
                                    self.pending.drain(..valid + bad);
                                }
                            }
                        }
                    }
                }
                (!out.is_empty()).then_some(out)
            }
            fn flush(&mut self) -> String {
                let s = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                s
            }
        }
        Box::new(D {
            pieces: self.pieces.clone(),
            pending: Vec::new(),
        })
    }

    fn bos(&self) -> Option<u32> {
        None
    }

    fn eos(&self) -> u32 {
        0
    }

    fn add_bos(&self) -> bool {
        false
    }

    fn n_vocab(&self) -> usize {
        self.pieces.len()
    }

    fn is_special(&self, id: u32) -> bool {
        id <= 2
    }
}

/// Engine that emits scripted logit rows per request (and optionally drafts
/// sampled passes to verify speculative decoding interaction).
struct RowEngine {
    vocab: Arc<ScriptVocab>,
    script: Vec<Vec<f32>>,
    step: usize,
    draft_proposals: Option<VecDeque<u32>>,
    greedy_only_draft: bool,
}

impl RowEngine {
    fn new(rows: Vec<Vec<f32>>) -> RowEngine {
        RowEngine {
            vocab: ScriptVocab::new(),
            script: rows,
            step: 0,
            draft_proposals: None,
            greedy_only_draft: false,
        }
    }

    fn drafting(rows: Vec<Vec<f32>>, proposals: Vec<u32>) -> RowEngine {
        RowEngine {
            vocab: ScriptVocab::new(),
            script: rows,
            step: 0,
            draft_proposals: Some(proposals.into()),
            greedy_only_draft: false,
        }
    }

    fn greedy_drafting(rows: Vec<Vec<f32>>) -> RowEngine {
        RowEngine {
            vocab: ScriptVocab::new(),
            script: rows,
            step: 0,
            draft_proposals: None,
            greedy_only_draft: true,
        }
    }

    fn next_row(&mut self) -> Vec<f32> {
        let n = self.vocab.n_vocab();
        let row = self.script.get(self.step).cloned().unwrap_or_else(|| {
            let mut eos_row = vec![-100.0; n];
            eos_row[0] = 10.0;
            eos_row
        });
        self.step += 1;
        row
    }
}

fn row_of(scores: &[(u32, f32)]) -> Vec<f32> {
    let mut r = vec![-50.0f32; 25];
    for &(id, v) in scores {
        r[id as usize] = v;
    }
    r
}

fn argmax_id(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map_or(0, |(i, _)| u32::try_from(i).expect("vocab fits u32"))
}

impl Engine for RowEngine {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.vocab) as Arc<dyn Tokenizer>
    }

    fn prefill(&mut self, _: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }

    fn next(&mut self, _: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        let row = self.next_row();
        let g = argmax_id(&row);
        if let Some(out) = logits_out {
            out.copy_from_slice(&row);
        }
        Ok(g)
    }

    fn advance_rows(&self) -> usize {
        if self.draft_proposals.is_some() || self.greedy_only_draft {
            3
        } else {
            1
        }
    }

    fn drafts_sampled(&self) -> bool {
        self.draft_proposals.is_some()
    }

    fn advance_sampled(
        &mut self,
        _: u32,
        mut history: Vec<u32>,
        mut sampler: Sampler,
        _: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        let orig_len = history.len();
        let mut proposed = 0;
        let mut accepted = 0;
        for _ in 0..self.advance_rows() {
            let row = self.next_row();
            let picked = sampler.sample_whole(&row, &history);
            out.push(picked);
            history.push(picked);
            let Some(draft) = self.draft_proposals.as_mut().and_then(VecDeque::pop_front) else {
                break;
            };
            proposed += 1;
            if sampler.ends_pass() || picked != draft {
                break;
            }
            accepted += 1;
        }
        history.truncate(orig_len);
        (Ok(Drafted { proposed, accepted }), history, sampler)
    }

    fn describe(&self) -> String {
        "row-engine".to_owned()
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        self.step = 0;
        Ok(())
    }

    fn ctx_max(&self) -> usize {
        1024
    }
}

fn start(engine: RowEngine, template: &str, default_filter: Option<ScriptFilter>) -> SocketAddr {
    start_with(engine, template, default_filter, SlotConfig::default())
}

fn start_with(
    engine: RowEngine,
    template: &str,
    default_filter: Option<ScriptFilter>,
    slot: SlotConfig,
) -> SocketAddr {
    let config = ServerConfig {
        model_alias: "m".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: template.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let server = Server::bind_with(("127.0.0.1", 0), Box::new(engine), config, slot).expect("bind");
    let server = match default_filter {
        Some(f) => server.with_script_filter(f),
        None => server,
    };
    server.spawn().expect("spawn")
}

fn get(addr: SocketAddr, path: &str) -> (u16, Value) {
    let mut s = TcpStream::connect(addr).expect("connect");
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
    )
    .expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (head, payload) = raw.split_once("\r\n\r\n").expect("http framing");
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .expect("status")
        .parse()
        .expect("u16");
    let json = serde_json::from_str(payload).unwrap_or_else(|e| panic!("{e}: {payload}"));
    (status, json)
}

fn post(addr: SocketAddr, path: &str, body: &Value) -> (u16, Value) {
    let bytes = body.to_string();
    let mut s = TcpStream::connect(addr).expect("connect");
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{bytes}",
        bytes.len()
    )
    .expect("write");
    let mut raw = String::new();
    s.read_to_string(&mut raw).expect("read");
    let (head, payload) = raw.split_once("\r\n\r\n").expect("http framing");
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .expect("status")
        .parse()
        .expect("u16");
    let json = serde_json::from_str(payload).unwrap_or_else(|e| panic!("{e}: {payload}"));
    (status, json)
}

const PLAIN_TEMPLATE: &str = "{%- for m in messages %}{{ m['content'] }}{%- endfor %}";
const THINK_TEMPLATE: &str = "{%- for m in messages %}{{ m['content'] }}{%- endfor %}<think>";

#[test]
fn soft_bias_suppresses_accidental_cjk_while_allowing_overwhelming_explicit_cjk() {
    // Step 0: accidental CJK (10.0) vs Korean (7.0) -> diff 3 < 5, Korean wins under default -5.0 soft bias.
    // Step 1: overwhelming CJK (25.0) vs Korean (7.0) -> diff 18 > 5, CJK wins under default -5.0 soft bias.
    // Step 2: EOS.
    let engine = RowEngine::new(vec![
        row_of(&[(4, 10.0), (3, 7.0)]),
        row_of(&[(4, 25.0), (3, 7.0)]),
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start(
        engine,
        PLAIN_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN)),
    );

    let (st, props) = get(addr, "/props");
    assert_eq!(st, 200, "{props}");
    assert_eq!(
        props["output_lang"],
        json!({"lang": "ko", "bias": -5.0, "scope": "answer", "gloss": true}),
        "/props reports active server output_lang"
    );

    // Default server soft bias (-5.0): step 0 -> 안녕, step 1 -> 问题.
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕问题",
        "soft bias suppresses accidental leak but lets explicit CJK through"
    );

    // Override per request to hard ban: both steps become Korean.
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
            "output_lang_bias": "hard",
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕안녕",
        "hard ban blocks CJK regardless of logit margin"
    );

    // Override per request to off: server default disabled, both steps emit CJK.
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
            "output_lang": "off",
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"], "问题问题",
        "output_lang: off disables server default"
    );
}

#[test]
fn answer_scope_keeps_think_reasoning_unfiltered_and_filters_final_answer() {
    // Prompt ends with `<think>`:
    // Step 0 (inside think): CJK (10.0) vs Korean (7.0)
    // Step 1: `</think>` (10.0)
    // Step 2 (in answer): CJK (10.0) vs Korean (7.0)
    // Step 3 (in answer): Chinese fullwidth `。` (10.0) vs Korean corner bracket `「` (7.0)
    // Step 4: EOS
    let engine = RowEngine::new(vec![
        row_of(&[(4, 10.0), (3, 7.0)]),
        row_of(&[(2, 10.0)]),
        row_of(&[(4, 10.0), (3, 7.0)]),
        row_of(&[(6, 10.0), (7, 7.0)]),
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start(
        engine,
        THINK_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );

    // Default scope (answer): reasoning keeps CJK, answer flips CJK -> 안녕 and 。 -> 「.
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"], "问题",
        "reasoning inside <think> stays unfiltered under answer scope"
    );
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕「",
        "answer after </think> suppresses CJK and Chinese fullwidth punct while keeping 「"
    );

    // Scope = all: reasoning inside <think> is filtered too.
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
            "output_lang_scope": "all",
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"], "안녕",
        "scope=all filters inside <think> as well"
    );
    assert_eq!(v["choices"][0]["message"]["content"], "안녕「");
}

#[test]
fn language_switch_to_japanese_and_anthropic_forwarding() {
    // Step 0: Hangul (10.0) vs Hiragana `あ` (7.0)
    // Step 1: EOS
    let engine = RowEngine::new(vec![row_of(&[(3, 10.0), (5, 7.0)]), row_of(&[(0, 10.0)])]);
    let addr = start(engine, PLAIN_TEMPLATE, None);

    // Anthropic /v1/messages forwards output_lang + output_lang_bias cleanly.
    let (st, v) = post(
        addr,
        "/v1/messages",
        &json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "output_lang": "ja",
            "output_lang_bias": "hard",
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["content"][0]["text"], "あ",
        "Japanese preset blocks Hangul and keeps Hiragana via /v1/messages"
    );
}

#[test]
fn speculative_drafted_pass_rejects_disallowed_draft_token() {
    // Step 0: initial next() picks Korean `안녕` (3).
    // Pass step 1: draft proposes CJK `问题` (4), logits favor CJK (10.0) over Korean (7.0) ->
    // script filter overrides to Korean (3), mismatching draft and keeping Korean.
    // Next step: EOS.
    let engine = RowEngine::drafting(
        vec![
            row_of(&[(3, 10.0)]),
            row_of(&[(4, 10.0), (3, 7.0)]),
            row_of(&[(0, 10.0)]),
        ],
        vec![4, 0],
    );
    let addr = start(
        engine,
        PLAIN_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕안녕",
        "speculative pass applies script filter on verified rows"
    );
}

#[test]
fn sampled_generation_and_split_byte_cjk_are_filtered_over_http() {
    // Step 0: model tries split-byte CJK lead `[0xE6]` (8) at logit 12.0 vs Korean `안녕` (3) at 7.0.
    // Step 1: EOS.
    let engine = RowEngine::new(vec![row_of(&[(8, 12.0), (3, 7.0)]), row_of(&[(0, 10.0)])]);
    let addr = start(
        engine,
        PLAIN_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.8,
            "top_k": 5,
            "seed": 42,
            "cache_prompt": false,
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕",
        "sampled generation never draws banned split-byte CJK lead token"
    );
}

#[test]
fn invalid_api_fields_and_cli_flags_are_refused_by_name() {
    let engine = RowEngine::new(vec![row_of(&[(0, 10.0)])]);
    let addr = start(engine, PLAIN_TEMPLATE, None);

    let (st, props) = get(addr, "/props");
    assert_eq!(st, 200, "{props}");
    assert!(
        props.get("output_lang").is_none(),
        "/props omits output_lang when unset"
    );

    for (body, field) in [
        (json!({"output_lang": "mars"}), "output_lang"),
        (json!({"output_lang": 123}), "output_lang"),
        (
            json!({"output_lang": "ko", "output_lang_bias": 1.0}),
            "output_lang_bias",
        ),
        (
            json!({"output_lang": "ko", "output_lang_bias": 0.0}),
            "output_lang_bias",
        ),
        (json!({"output_lang_bias": "hard"}), "output_lang_bias"),
        (
            json!({"output_lang": "ko", "output_lang_scope": "think"}),
            "output_lang_scope",
        ),
        (json!({"output_lang_scope": "all"}), "output_lang_scope"),
        (
            json!({"output_lang": "ko", "output_lang_gloss": "off"}),
            "output_lang_gloss",
        ),
        (json!({"output_lang_gloss": false}), "output_lang_gloss"),
    ] {
        let mut req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
        });
        for (k, v) in body.as_object().expect("object") {
            req[k] = v.clone();
        }
        let (st, v) = post(addr, "/v1/chat/completions", &req);
        assert_eq!(st, 400, "expected 400 for {body}, got {v}");
        assert_eq!(v["error"]["param"], field, "error names {field}: {v}");
    }

    // CLI ScriptFlags validation.
    let mut f = ScriptFlags::default();
    f.add("--output-lang", "ko").expect("ko");
    f.add("--output-lang-bias", "-20").expect("-20");
    f.add("--output-lang-scope", "all").expect("all");
    let built = f.finish().expect("valid").expect("some");
    assert_eq!(built.scripts, ScriptSet::KOREAN);
    assert_eq!(built.strength, Strength::Soft(-20.0));
    assert_eq!(built.scope, Scope::All);

    assert!(built.gloss, "the gloss is on unless a flag turns it off");

    let mut off = ScriptFlags::default();
    off.add("--output-lang", "ko").expect("ko");
    off.add("--output-lang-gloss", "off").expect("off");
    assert!(!off.finish().expect("valid").expect("some").gloss);
    let mut on = ScriptFlags::default();
    on.add("--output-lang", "ko").expect("ko");
    on.add("--output-lang-gloss", "ON")
        .expect("on, in any case");
    assert!(on.finish().expect("valid").expect("some").gloss);
    let refused = ScriptFlags::default()
        .add("--output-lang-gloss", "maybe")
        .expect_err("not on or off");
    assert!(
        refused.contains("--output-lang-gloss") && refused.contains("\"maybe\""),
        "{refused}"
    );

    let mut bad = ScriptFlags::default();
    bad.add("--output-lang-bias", "hard").expect("parses");
    assert!(
        bad.finish().is_err(),
        "--output-lang-bias without --output-lang must fail"
    );
    let mut bad = ScriptFlags::default();
    bad.add("--output-lang-gloss", "off").expect("parses");
    let e = bad.finish().expect_err("a gloss switch needs a language");
    assert!(
        e.contains("--output-lang-gloss requires --output-lang"),
        "{e}"
    );
}

#[test]
fn schema_jump_with_open_think_still_activates_script_filter_for_json_values() {
    // Prompt leaves `<think>` open; `json_schema` forces `</think>{"k":"` via
    // `Gen::take_lead` when `schema_jump` is on. ScriptGuard must observe the
    // forced `</think>` in the lead so the string value row is filtered.
    let engine = RowEngine::new(vec![
        // Value of `"k"`: model favors CJK `问题` (4) at 10.0 over Korean `안녕` (3) at 7.0.
        row_of(&[(4, 10.0), (3, 7.0)]),
        // Closing quote `"` (13)
        row_of(&[(13, 10.0)]),
        // Closing brace `}` (12)
        row_of(&[(12, 10.0)]),
        // EOS
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start_with(
        engine,
        THINK_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
        SlotConfig {
            schema_jump: true,
            ..SlotConfig::default()
        },
    );
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "s",
                    "schema": {
                        "type": "object",
                        "properties": {"k": {"type": "string"}},
                        "required": ["k"]
                    }
                }
            }
        }),
    );
    assert_eq!(st, 200, "{v}");
    let parsed: Value = serde_json::from_str(
        v["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string"),
    )
    .expect("valid JSON");
    assert_eq!(
        parsed,
        json!({"k": "안녕"}),
        "forced </think> lead under schema_jump must activate ScriptGuard"
    );
}

#[test]
fn hard_script_filter_with_conflicting_sampled_schema_enum_does_not_500() {
    // Schema enum only permits `"问题"`, which hard Korean filter sets to -inf.
    // Sampled Walk must fall back cleanly to an allowed token rather than
    // drawing illegal id 0 and returning HTTP 500.
    let engine = RowEngine::new(vec![
        row_of(&[(4, 10.0)]),
        row_of(&[(13, 10.0)]),
        row_of(&[(12, 10.0)]),
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start(
        engine,
        PLAIN_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "seed": 1,
            "cache_prompt": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "e",
                    "schema": {
                        "type": "object",
                        "properties": {"k": {"type": "string", "enum": ["问题"]}},
                        "required": ["k"]
                    }
                }
            }
        }),
    );
    assert_eq!(st, 200, "{v}");
    let parsed: Value = serde_json::from_str(
        v["choices"][0]["message"]["content"]
            .as_str()
            .expect("content string"),
    )
    .expect("valid JSON");
    assert_eq!(parsed, json!({"k": "问题"}));
}

#[test]
fn logit_bias_works_alongside_output_lang_inside_and_outside_think() {
    // Step 0 (inside <think>, script paused): logit_bias boosts `!` (10) by +4
    //   over `问题` (4) at 8.0 vs 6.0 -> `!` (10) wins only if logit_bias stays
    //   active while script is paused.
    // Step 1: `</think>` (2).
    // Step 2 (outside <think>, script active at soft -5): `안녕` (3) at 8.0 vs
    //   `!` (10) at 5.0 with logit_bias +2 on `!` (10) -> 8.0 vs 7.0 (`안녕` wins;
    //   if logit_bias were applied twice, `!` would reach 9.0 and beat `안녕`).
    // Step 3: EOS.
    let engine = RowEngine::new(vec![
        row_of(&[(4, 8.0), (10, 6.0)]),
        row_of(&[(2, 10.0)]),
        row_of(&[(3, 8.0), (10, 5.0)]),
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start(
        engine,
        THINK_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN)),
    );
    let (st, v) = post(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "cache_prompt": false,
            "logit_bias": {"10": 2.5},
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"], "!",
        "logit_bias must still apply while script filter is paused inside <think>"
    );
    assert_eq!(
        v["choices"][0]["message"]["content"], "안녕",
        "logit_bias must be applied once, not twice, alongside output_lang"
    );
}

#[test]
fn completion_endpoint_respects_think_scope_and_reports_draft_off() {
    // `/completion` prompt opens `<think>`, emits CJK inside `<think>`, closes,
    // then tries CJK in the answer; greedy-only drafting engine reports
    // `timings.draft_off == "output_lang"`.
    let engine = RowEngine::greedy_drafting(vec![
        row_of(&[(4, 10.0), (3, 7.0)]),
        row_of(&[(2, 10.0)]),
        row_of(&[(4, 10.0), (3, 7.0)]),
        row_of(&[(0, 10.0)]),
    ]);
    let addr = start(
        engine,
        THINK_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );
    let (st, v) = post(
        addr,
        "/completion",
        &json!({
            "prompt": "<think>",
            "temperature": 0.0,
            "cache_prompt": false,
        }),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(
        v["content"], "问题</think>안녕",
        "/completion pauses inside <think> and filters after </think>"
    );
    assert_eq!(
        v["timings"]["draft_off"], "output_lang",
        "greedy-only drafting engine names output_lang as draft_off reason"
    );
}

#[test]
fn hard_after_an_allowed_lead_the_draw_finishes_the_character_over_http() {
    // Step 0: the model takes the lead `[0xE3]` (18, allowed under Korean: `ㅋ`, `「`, `〈`).
    // Step 1: `[0x80]` (19), a prefix `E3 80` that still reaches `〈` and `「`.
    // Step 2: the continuation the model wants is `[0x82]` (20, `。`, banned); `P` (22, ASCII)
    // is not banned as a token but cuts the character, and `[0x88]` (21, `〈`) is the one
    // continuation the set allows. A row that kept `P` wrote `E3 80 P`, a U+FFFD before the
    // `P` (the Hy4 answer `(�PHY)` of 2026-12-07). The three cases are the engine's argmax
    // on the banned continuation, on `P` (the greedy path reads its argmax unmoved unless the
    // guard says it moves), and a sampled draw.
    // Step 3: EOS.
    let rows = |step2: Vec<(u32, f32)>| {
        vec![
            row_of(&[(18, 12.0), (3, 7.0)]),
            row_of(&[(19, 12.0), (3, 7.0)]),
            row_of(&step2),
            row_of(&[(0, 10.0)]),
        ]
    };
    let greedy = json!({"prompt": "hi", "temperature": 0.0, "cache_prompt": false});
    let sampled = json!({
        "prompt": "hi", "temperature": 0.8, "top_k": 5, "seed": 42, "cache_prompt": false,
    });
    for (what, body, step2) in [
        (
            "greedy, argmax the banned continuation",
            &greedy,
            vec![(20, 12.0), (22, 8.0), (21, 1.0)],
        ),
        (
            "greedy, argmax P",
            &greedy,
            vec![(22, 12.0), (20, 8.0), (21, 1.0)],
        ),
        ("sampled", &sampled, vec![(20, 12.0), (22, 8.0), (21, 1.0)]),
    ] {
        let addr = start(
            RowEngine::new(rows(step2)),
            PLAIN_TEMPLATE,
            Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
        );
        let (st, v) = post(addr, "/completion", body);
        assert_eq!(st, 200, "{what}: {v}");
        assert_eq!(
            v["content"], "〈",
            "{what}: a lead the set allows is followed by a continuation it allows"
        );
        assert!(
            v["timings"].get("script_cut").is_none(),
            "{what}: no character was cut: {v}"
        );
    }
}

#[test]
fn a_generation_that_ends_inside_a_character_names_the_cut() {
    // Step 0: the lead `[0xE3]` (18), then the token limit: the stream ends inside the
    // character and the decoder writes U+FFFD for it. The filter cannot finish what the
    // limit cuts, so `timings.script_cut` says it did.
    let engine = RowEngine::new(vec![row_of(&[(18, 12.0), (3, 7.0)])]);
    let addr = start(
        engine,
        PLAIN_TEMPLATE,
        Some(ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard)),
    );
    let (st, v) = post(
        addr,
        "/completion",
        &json!({"prompt": "hi", "temperature": 0.0, "n_predict": 1, "cache_prompt": false}),
    );
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["content"], "\u{FFFD}", "the limit cut the character");
    assert_eq!(v["timings"]["script_cut"], 1, "the cut is named: {v}");
}

#[test]
fn a_hanja_gloss_is_written_behind_hangul_and_a_bracket_and_the_switches_turn_it_off() {
    // A greedy `hard` request over scripted rows. The model wants `问题` (Han, banned under
    // Korean) at three places:
    // Step 0: `안녕` (3). Step 1: `(` (23). Step 2: `问题` (4), inside a gloss. Step 3: `)` (24).
    // Step 4: `问题` again, behind a closing bracket: a leak. Step 5: EOS.
    // With the gloss on, step 2 writes it and step 4 falls back to `안녕`; with it off, step 2
    // falls back as well.
    let rows = || {
        vec![
            row_of(&[(3, 12.0)]),
            row_of(&[(23, 12.0)]),
            row_of(&[(4, 12.0), (3, 7.0)]),
            row_of(&[(24, 12.0)]),
            row_of(&[(4, 12.0), (3, 7.0)]),
            row_of(&[(0, 10.0)]),
        ]
    };
    let hard = ScriptFilter::new(ScriptSet::KOREAN).with_strength(Strength::Hard);
    let body = |extra: Value| {
        let mut b = json!({"prompt": "hi", "temperature": 0.0, "cache_prompt": false});
        for (k, v) in extra.as_object().expect("object") {
            b[k] = v.clone();
        }
        b
    };
    for (what, filter, extra, want) in [
        ("server default", hard, json!({}), "안녕(问题)안녕"),
        (
            "the request turns it off",
            hard,
            json!({"output_lang_gloss": false}),
            "안녕(안녕)안녕",
        ),
        (
            "the server flag turns it off",
            hard.with_gloss(false),
            json!({}),
            "안녕(안녕)안녕",
        ),
        (
            "the request turns it back on",
            hard.with_gloss(false),
            json!({"output_lang_gloss": true}),
            "안녕(问题)안녕",
        ),
        (
            "the request names a language of its own",
            hard,
            json!({"output_lang": "ko", "output_lang_gloss": false}),
            "안녕(안녕)안녕",
        ),
    ] {
        let addr = start(RowEngine::new(rows()), PLAIN_TEMPLATE, Some(filter));
        let (st, v) = post(addr, "/completion", &body(extra));
        assert_eq!(st, 200, "{what}: {v}");
        assert_eq!(v["content"], want, "{what}");
    }
    let addr = start(
        RowEngine::new(rows()),
        PLAIN_TEMPLATE,
        Some(hard.with_gloss(false)),
    );
    let (_, props) = get(addr, "/props");
    assert_eq!(
        props["output_lang"]["gloss"], false,
        "/props reports it: {props}"
    );
}
