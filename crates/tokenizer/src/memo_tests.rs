//! The fragment memo changes no id: a tokenizer with it on encodes every text as one with it off.

use gguf::Value;

use crate::Tokenizer;
use crate::guard_tests::{SPECIALS, bpe};
use crate::pretok::Pre;
use crate::spm_tests;
use crate::tests::{from_header, ids};

/// xorshift64*: a fixed seed gives the same strings on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Pieces of text a conversation holds, and what a merge depends on; none is a token's spelling, so
/// a fragment stays long.
const PIECES: &[&str] = &[
    "ab", "a", "b", "abab", " ", "  ", "\n", "\n\n\n", "국", "é", "e\u{301}", "😀", "x", "y",
    "<0x41>", "\u{1}", "\u{fffd}", "|im", "think", "<",
];

/// The spellings the vocabularies of the tests make tokens of (`SPECIALS`, `<mark>`, a hangul one).
const SPELLINGS: &[&str] = &[
    "<mark>",
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
    "|im_end|>",
    "한",
];

/// The lines of `tests/cases.txt`, the hand-picked texts of the tokenizer gate (digit runs, contractions,
/// every script, whitespace, emoji, decomposed accents, special spellings), decoded as the gate's
/// `printf %b` decodes them: `\n`, `\r`, `\t` and `\xHH`.
fn case_lines() -> Vec<Vec<u8>> {
    include_str!("../tests/cases.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let b = l.as_bytes();
            let mut out = Vec::with_capacity(b.len());
            let mut i = 0;
            while i < b.len() {
                let (byte, used) = match (b[i], b.get(i + 1)) {
                    (b'\\', Some(b'n')) => (b'\n', 2),
                    (b'\\', Some(b'r')) => (b'\r', 2),
                    (b'\\', Some(b't')) => (b'\t', 2),
                    (b'\\', Some(b'x')) => {
                        let hex = std::str::from_utf8(&b[i + 2..i + 4]).unwrap();
                        (u8::from_str_radix(hex, 16).unwrap(), 4)
                    }
                    (c, _) => (c, 1),
                };
                out.push(byte);
                i += used;
            }
            out
        })
        .collect()
}

/// `len` bytes or a little over of pieces of conversation, a malformed byte now and then and, with
/// `lines` given, a line of the gate's cases.
fn random_text(rng: &mut Rng, len: usize, lines: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        match rng.below(10) {
            // A malformed byte, below 0xF0: a four-byte sequence above U+10FFFF panics the BPE decoder.
            0 => out.push(0x80 + rng.below(0x70) as u8),
            1..=3 if !lines.is_empty() => {
                out.extend_from_slice(&lines[rng.below(lines.len())]);
            }
            _ => out.extend_from_slice(PIECES[rng.below(PIECES.len())].as_bytes()),
        }
    }
    out
}

/// `n` strings built from a small pool of long fragments, so the memo is hit, glued by special
/// spellings, sometimes with one byte of a fragment changed or the tail cut, so that a fragment that
/// resembles a held one is not it.
fn strings(seed: u64, n: usize, lines: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut rng = Rng(seed);
    let pool: Vec<Vec<u8>> = (0..24)
        .map(|_| {
            let len = 150 + rng.below(900);
            random_text(&mut rng, len, lines)
        })
        .collect();
    let glue = [
        "",
        "<|im_end|>",
        "<|im_start|>",
        "<think>",
        "<mark>",
        "\n",
        "한",
    ];
    (0..n)
        .map(|_| {
            let mut s = Vec::new();
            for _ in 0..1 + rng.below(5) {
                let mut f = pool[rng.below(pool.len())].clone();
                match rng.below(8) {
                    0 => {
                        let at = rng.below(f.len());
                        if f[at].is_ascii() {
                            f[at] ^= 1 << rng.below(5);
                        }
                    }
                    1 => f.truncate(1 + rng.below(f.len())),
                    2 => f.extend(random_text(&mut rng, 20, lines)),
                    3 => {
                        let at = rng.below(f.len());
                        let spelling = SPELLINGS[rng.below(SPELLINGS.len())].as_bytes();
                        f.splice(at..at, spelling.iter().copied());
                    }
                    _ => {}
                }
                s.extend_from_slice(&f);
                s.extend_from_slice(glue[rng.below(glue.len())].as_bytes());
            }
            s
        })
        .collect()
}

/// A tokenizer and its twin with the memo off, over three passes of the same strings (the later
/// passes are served from the memo); the memo's hits and misses after them.
fn same_ids(on: &Tokenizer, off: &Tokenizer, seed: u64, n: usize) -> (u64, u64) {
    let texts = strings(seed, n, &[]);
    let mut hits_seen = 0;
    for pass in 0..3 {
        for (i, t) in texts.iter().enumerate() {
            for (add, parse) in [(false, true), (true, false)] {
                assert_eq!(
                    on.encode(t, add, parse),
                    off.encode(t, add, parse),
                    "pass {pass} string {i} add {add} parse {parse}: {:?}",
                    String::from_utf8_lossy(t)
                );
            }
            if i % 7 == 0 {
                let marked = String::from_utf8_lossy(t).replace("<think>", "<think>~#");
                assert_eq!(
                    on.encode_marked(&marked, "~#", false, true),
                    off.encode_marked(&marked, "~#", false, true),
                    "pass {pass} string {i} marked"
                );
            }
        }
        hits_seen = on.fragment_memo_stats().hits;
    }
    (hits_seen, on.fragment_memo_stats().misses)
}

#[test]
fn bpe_ids_are_the_same_with_the_memo_on_and_off() {
    let (on, off) = (bpe(SPECIALS), bpe(SPECIALS).with_fragment_memo(0));
    let (hits, misses) = same_ids(&on, &off, 0x1234_5678, 1500);
    assert!(
        hits > 1000 && misses > 100,
        "the memo was not exercised: {hits} hits, {misses} misses"
    );
    assert_eq!(off.fragment_memo_stats().entries, 0);
}

#[test]
fn sentencepiece_ids_are_the_same_with_the_memo_on_and_off() {
    for space_prefix in [false, true] {
        let mut kvs = spm_tests::header();
        kvs.retain(|(k, _)| k != "tokenizer.ggml.add_space_prefix");
        kvs.push((
            "tokenizer.ggml.add_space_prefix".into(),
            gguf::Value::Bool(space_prefix),
        ));
        let on = from_header(&kvs).unwrap();
        let off = from_header(&kvs).unwrap().with_fragment_memo(0);
        let (hits, misses) = same_ids(&on, &off, 0x9E37_79B9 + u64::from(space_prefix), 1500);
        assert!(
            hits > 1000 && misses > 100,
            "space prefix {space_prefix}: {hits} hits, {misses} misses"
        );
    }
}

/// A budget smaller than the traffic: entries are dropped and encoded again, and the ids stay.
#[test]
fn a_small_budget_evicts_and_the_ids_stay() {
    let on = bpe(SPECIALS).with_fragment_memo(24 << 10);
    let off = bpe(SPECIALS).with_fragment_memo(0);
    same_ids(&on, &off, 77, 800);
    let s = on.fragment_memo_stats();
    assert!(
        s.held_bytes <= 24 << 10,
        "held {} of {}",
        s.held_bytes,
        24 << 10
    );
    assert!(s.misses > s.entries as u64, "nothing was evicted: {s:?}");
}

/// A clone has its own memo, empty, with the same budget, and the same ids.
#[test]
fn a_clone_starts_with_an_empty_memo() {
    let a = bpe(SPECIALS);
    let text = strings(5, 3, &[]).concat();
    let first = a.encode(&text, false, true);
    assert!(a.fragment_memo_stats().misses > 0);
    let held = a.fragment_memo_stats().entries;
    let b = a.clone();
    assert_eq!(b.fragment_memo_stats().entries, 0);
    assert_eq!(b.encode(&text, false, true), first);
    assert_eq!(
        a.fragment_memo_stats().entries,
        held,
        "the clone's memo is its own"
    );
}

/// Threads share one memo, and each gets its own ids.
#[test]
fn threads_sharing_a_memo_get_the_ids_of_the_oracle() {
    let on = std::sync::Arc::new(bpe(SPECIALS));
    let off = std::sync::Arc::new(bpe(SPECIALS).with_fragment_memo(0));
    let texts = std::sync::Arc::new(strings(31, 400, &[]));
    let want: Vec<Vec<u32>> = texts.iter().map(|t| off.encode(t, false, true)).collect();
    let want = std::sync::Arc::new(want);
    let handles: Vec<_> = (0..8)
        .map(|k| {
            let (on, texts, want) = (on.clone(), texts.clone(), want.clone());
            std::thread::spawn(move || {
                for round in 0..3 {
                    for i in 0..texts.len() {
                        let i = (i * 7 + k * 13 + round) % texts.len();
                        assert_eq!(
                            on.encode(&texts[i], false, true),
                            want[i],
                            "thread {k} string {i}"
                        );
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

/// A byte-level BPE vocabulary (the 256 byte tokens, one merge and `SPECIALS`) under the pre-tokenizer
/// `pre`, with the header's NFC normalizer when `nfc`, and marked as a Hugging Face tokenizer (its stop
/// key, which also makes the partition cut leftmost) when `hf`.
fn byte_level(pre: &str, nfc: bool, hf: bool) -> Result<Tokenizer, crate::Error> {
    let mut texts: Vec<Value> = crate::unicode::byte_to_cpt_table()
        .into_iter()
        .map(|cp| Value::String(char::from_u32(cp).unwrap().to_string()))
        .collect();
    let mut types = vec![Value::I32(1); texts.len()];
    texts.push(Value::String("ab".into()));
    types.push(Value::I32(1));
    for &(text, ty) in SPECIALS {
        texts.push(Value::String(text.into()));
        types.push(Value::I32(ty));
    }
    let mut header: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(texts)),
        ("tokenizer.ggml.token_type".into(), Value::Array(types)),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(vec![Value::String("a b".into())]),
        ),
    ];
    // Some names (`llama-bpe`) read a BOS and an EOS: the first two specials, whose ids follow the bytes' and the merge's.
    for (key, id) in [("bos", 257), ("eos", 258)] {
        header.push((format!("tokenizer.ggml.{key}_token_id"), Value::U32(id)));
    }
    if nfc {
        header.push((
            "tokenizer.ggml.normalizer".into(),
            Value::String("NFC".into()),
        ));
    }
    if hf {
        let end = 257 + SPECIALS.iter().position(|s| s.0 == "<|im_end|>").unwrap();
        header.push((
            "tokenizer.bloomery.eog_token_ids".into(),
            Value::Array(vec![Value::U32(end as u32)]),
        ));
    }
    from_header(&header)
}

/// Gemma 4's vocabulary shape, its own model type: `<0xNN>` byte tokens (byte fallback), the metaspace
/// and `SPECIALS`, which `byte_level` cannot make for it.
fn gemma4() -> Result<Tokenizer, crate::Error> {
    let mut tokens: Vec<(String, i32)> = ["<pad>", "<eos>", "<bos>", "<unk>"]
        .iter()
        .map(|t| (t.to_string(), 3))
        .collect();
    tokens.extend(SPECIALS.iter().map(|&(t, ty)| (t.to_string(), ty)));
    tokens.extend((0..=u8::MAX).map(|b| (format!("<0x{b:02X}>"), 6)));
    tokens.push(("\u{2581}".to_string(), 1));
    let (texts, types): (Vec<_>, Vec<_>) = tokens
        .into_iter()
        .map(|(t, ty)| (Value::String(t), Value::I32(ty)))
        .unzip();
    from_header(&[
        (
            "tokenizer.ggml.model".into(),
            Value::String("gemma4".into()),
        ),
        ("tokenizer.ggml.tokens".into(), Value::Array(texts)),
        ("tokenizer.ggml.token_type".into(), Value::Array(types)),
        ("tokenizer.ggml.merges".into(), Value::Array(vec![])),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ])
}

/// Every pre-tokenizer the crate runs, over a byte-level vocabulary plain, under the NFC normalizer
/// and read as Hugging Face's (leftmost partition, its own pre-tokenizer reading): the ids with the
/// memo on, on a first and a second pass, are the ids of a twin with it off, and a text cut at a
/// special token is the ids of its two sides around the token's id (the invariant the memo rests on:
/// a fragment's ids read nothing of its neighbours). The texts are the fragments the memo tests
/// build from conversation pieces and the lines of the gate's `cases.txt`, glued by special
/// spellings, changed, cut and extended; the 1,000,000-string runs on real vocabularies are
/// `bloomery-tokbench --fuzz`. Mutants: a memo that keys by the first 64 bytes; a hit that skips the
/// key compare; a `Pre` that keeps state in the scratch across fragments (the cut invariant).
#[test]
fn every_pretokenizer_gives_the_same_ids_with_the_memo_on_and_off() {
    let lines = case_lines();
    let texts = strings(0xC0FF_EE11, 24, &lines);
    let mut seen: Vec<Pre> = Vec::new();
    let mut built = 0;
    for &(name, pre) in &Pre::NAMES {
        if seen.contains(&pre) {
            continue;
        }
        seen.push(pre);
        for (nfc, hf) in [(false, false), (true, false), (false, true)] {
            if hf && pre.hf_reading().is_none() {
                continue;
            }
            let case = format!("pre {name} nfc {nfc} hf {hf}");
            let on = if pre == Pre::Gemma4 {
                if nfc {
                    continue;
                }
                gemma4()
            } else {
                byte_level(name, nfc, hf)
            }
            .unwrap_or_else(|e| panic!("{case}: {e}"));
            let off = on.clone().with_fragment_memo(0);
            built += 1;
            let want: Vec<[Vec<u32>; 2]> = texts
                .iter()
                .map(|t| [off.encode(t, false, true), off.encode(t, true, false)])
                .collect();
            for pass in 0..2 {
                for (i, t) in texts.iter().enumerate() {
                    assert_eq!(
                        on.encode(t, false, true),
                        want[i][0],
                        "{case} pass {pass} string {i}"
                    );
                    assert_eq!(
                        on.encode(t, true, false),
                        want[i][1],
                        "{case} pass {pass} string {i} bos"
                    );
                }
            }
            let s = on.fragment_memo_stats();
            assert!(
                s.hits >= texts.len() as u64 && s.misses > 0,
                "{case}: the memo was not exercised: {s:?}"
            );
            let cut = ids(&off, &["<think>"])[0];
            let cuts_apart = |a: &[u8], b: &[u8], what: String| {
                let joined = [a, b"<think>", b].concat();
                let mut sides = off.encode(a, false, true);
                sides.push(cut);
                sides.extend(off.encode(b, false, true));
                assert_eq!(off.encode(&joined, false, true), sides, "{case} cut {what}");
            };
            // The texts of the memo run, and every pair of the first cases (spaces, newlines and
            // numbers at the ends of a side: what a cut that read its neighbour would change).
            for (i, a) in texts.iter().enumerate().take(6) {
                cuts_apart(a, &texts[(i * 5 + 3) % texts.len()], format!("long {i}"));
            }
            for (i, a) in lines.iter().take(12).enumerate() {
                for (j, b) in lines.iter().take(12).enumerate() {
                    cuts_apart(a, b, format!("case {i} + case {j}"));
                }
            }
        }
    }
    assert!(built >= 3 * 15, "the matrix shrank: {built} vocabularies");
}
