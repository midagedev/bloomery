//! Mistral 5's `tekken.json`: our ids equal mistral-common's, id for id.
//!
//! The reference is mistral-common 2.0.0rc1 running `Tekkenizer.encode` (the text alone: it reads no
//! special token from text) and `ImageEncoder` on the same file; `tools/mistral5-oracle.py` writes
//! the ids and names its pin. Two vocabularies carry the ids:
//!
//! - the fixture, `fixtures/mistral5/tekken.json.gz`: the real file cut to the 3052 tokens the
//!   inputs use and their parts, all 1000 special tokens kept, ranks renumbered. It runs at every
//!   test run (`fixture-ids.json`).
//! - the real file (`BLOOMERY_TEKKEN_JSON`, default `/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json`),
//!   in the `hw_` tests (`real-ids.json`), and a larger differential the oracle writes on demand
//!   (`BLOOMERY_MISTRAL5_DIFF`, a TSV of `<text hex>\t<ids>` rows: `tools/mistral5-oracle.py diff`).
//!
//! The chat renderer's goldens (a template, then these ids) are `bloomery-models`' tests.

use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;
use tokenizer::{Tekken, Tokenizer};

const FIXTURE: &[u8] = include_bytes!("fixtures/mistral5/tekken.json.gz");
const FIXTURE_IDS: &str = include_str!("fixtures/mistral5/fixture-ids.json");
const REAL_IDS: &str = include_str!("fixtures/mistral5/real-ids.json");
const REQUESTS: &str = include_str!("fixtures/mistral5/requests.json");
const REAL_DEFAULT: &str = "/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json";

fn json(text: &str) -> Value {
    serde_json::from_str(text).expect("a checked-in JSON file")
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .expect("the fixture is gzip");
    out
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("an id array")
        .iter()
        .map(|id| u32::try_from(id.as_u64().expect("an id")).expect("a u32 id"))
        .collect()
}

fn fixture() -> (Tekken, Tokenizer, Vec<u8>) {
    let bytes = gunzip(FIXTURE);
    let file = Tekken::read(&bytes).expect("the fixture reads");
    let tok = file.tokenizer().expect("the fixture loads");
    (file, tok, bytes)
}

/// `goldens`' ids against ours: every text without special tokens parsed (as the oracle encodes
/// it), and with them parsed where the text spells none; the texts of all the special tokens
/// joined; the image grids; the vocabulary's size.
fn check(file: &Tekken, tok: &Tokenizer, goldens: &str) {
    let goldens = json(goldens);
    let requests = json(REQUESTS);
    assert_eq!(
        tok.n_vocab() as u64,
        goldens["source"]["n_vocab"].as_u64().unwrap()
    );
    assert_eq!(goldens["source"]["tekken_version"], file.version());
    let mut differ = Vec::new();
    for t in requests["texts"].as_array().unwrap() {
        let (name, text) = (t["name"].as_str().unwrap(), t["text"].as_str().unwrap());
        let want = ids(&goldens["texts"][name]);
        let got = tok.encode(text, false, false);
        if got != want {
            differ.push(format!("{name}: ours {got:?}, reference {want:?}"));
        }
        // A text that spells no special token reads the same whether specials are parsed.
        if name != "specials-as-text" && tok.encode(text, false, true) != want {
            differ.push(format!("{name}: parse_special changes the ids"));
        }
    }
    let joined = ids(&goldens["specials_joined"]);
    let all: Vec<String> = (0..file.n_special() as u32)
        .map(|id| tok.text(id).expect("a special token").to_string())
        .collect();
    if tok.encode(all.join(" "), false, false) != joined {
        differ.push("the special tokens' texts joined".to_string());
    }
    let image = file.image().expect("the file names its image grid");
    for (size, want) in goldens["image_grids"].as_object().unwrap() {
        let (w, h) = size.split_once('x').unwrap();
        let (w, h): (u32, u32) = (w.parse().unwrap(), h.parse().unwrap());
        let want = ids(want);
        if [image.grid(w, h).0, image.grid(w, h).1] != want[..] {
            differ.push(format!(
                "grid {size}: ours {:?}, reference {want:?}",
                image.grid(w, h)
            ));
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The cut real file reads, loads, and its ids are the reference's on every text.
///
/// FAIL-first (2026-12-18, Spark): with `TekkenReference` in place of `CasedHf` in the
/// `Pre::TekkenNum3Hf` arm of `pretok::split`, the ids of the `case-nonascii` text differ from the
/// reference's and this test fails (`tests/mistral5.rs:99`).
#[test]
fn the_fixture_encodes_to_the_references_ids() {
    let (file, tok, _) = fixture();
    check(&file, &tok, FIXTURE_IDS);
}

/// Every special token is its id when special tokens are parsed and is text when they are not,
/// as the chat renderer's template and a client's message need.
#[test]
fn every_special_token_is_its_id_when_parsed() {
    let (file, tok, bytes) = fixture();
    let specials = json(std::str::from_utf8(&bytes).unwrap())["special_tokens"].clone();
    let specials = specials.as_array().unwrap();
    assert_eq!(specials.len(), 1000);
    assert_eq!(file.n_special(), 1000);
    for s in specials {
        let (id, text) = (
            s["rank"].as_u64().unwrap() as u32,
            s["token_str"].as_str().unwrap(),
        );
        assert_eq!(tok.encode(text, false, true), [id], "{text}");
        assert_ne!(tok.encode(text, false, false), [id], "{text} unparsed");
        assert_eq!(tok.decode(&[id]), text);
    }
    // The ends of the chat format, by name.
    for (id, text) in [
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
    ] {
        assert_eq!(tok.text(id), Some(text));
    }
    assert_eq!(tok.eog(), [2]);
    assert_eq!(tok.specials().bos, Some(1));
}

/// An ASCII byte is its own token, the first 256 ranks after the special tokens.
#[test]
fn every_ascii_byte_has_its_token() {
    let (_, tok, _) = fixture();
    for b in 0..128u8 {
        let ids = tok.encode([b], false, false);
        assert_eq!(ids, [1000 + u32::from(b)], "byte {b}");
        assert_eq!(tok.decode_bytes(&ids, true), [b]);
    }
}

fn real() -> (Tekken, Tokenizer) {
    let path = std::env::var_os("BLOOMERY_TEKKEN_JSON")
        .map_or_else(|| PathBuf::from(REAL_DEFAULT), PathBuf::from);
    let started = Instant::now();
    let file = Tekken::read_file(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let read = started.elapsed();
    let tok = file.tokenizer().expect("the real file loads");
    println!(
        "{}: read {:.2?}, tokenizer built {:.2?} ({} ids)",
        path.display(),
        read,
        started.elapsed() - read,
        tok.n_vocab()
    );
    (file, tok)
}

/// The real file's ids are the reference's on every text, and its 262 144 ids are the specials
/// then the ranks.
#[test]
#[ignore = "gate: the Mistral 5 tekken.json on the box"]
fn hw_the_real_file_encodes_to_the_references_ids() {
    let (file, tok) = real();
    assert_eq!((file.n_special(), tok.n_vocab()), (1000, 262_144));
    check(&file, &tok, REAL_IDS);
}

/// The real file against the oracle's larger corpus (`BLOOMERY_MISTRAL5_DIFF`: every vocabulary
/// token as text, concatenations of two to four tokens, runs of one character, this tree's files).
#[test]
#[ignore = "gate: the Mistral 5 tekken.json and the oracle's corpus on the box"]
fn hw_the_real_file_equals_the_references_corpus() {
    let corpus = std::env::var_os("BLOOMERY_MISTRAL5_DIFF")
        .expect("BLOOMERY_MISTRAL5_DIFF names the TSV `tools/mistral5-oracle.py diff` wrote");
    let rows = std::fs::read_to_string(&corpus).expect("the corpus reads");
    let (_, tok) = real();
    let (mut n, mut differ, mut complete) = (0usize, Vec::new(), None);
    for line in rows.lines() {
        if let Some(c) = line.strip_prefix("# complete\t") {
            complete = Some(c.parse::<usize>().unwrap());
            continue;
        }
        let (hex, want) = line.split_once('\t').expect("two columns");
        let text: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let want: Vec<u32> = want
            .split_whitespace()
            .map(|i| i.parse().unwrap())
            .collect();
        n += 1;
        let got = tok.encode(&text, false, false);
        if got != want && differ.len() < 20 {
            differ.push(format!(
                "{:?}: ours {got:?}, reference {want:?}",
                String::from_utf8_lossy(&text)
            ));
        }
    }
    println!("{n} rows, {} shown differing", differ.len());
    assert_eq!(complete, Some(n), "the trailer names every row");
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The vocabulary keys llama.cpp's converter writes of a `tekken.json` whose keys are `folder`'s
/// (`_set_vocab_mistral` of its `conversion/base.py`): the merges of one token by the ids of
/// their parts, a `<s>` asked for, and no stop list.
fn as_the_converter_writes(folder: &[(String, gguf::Value)]) -> Vec<(String, gguf::Value)> {
    use gguf::Value as V;
    let array = |key: &str| match folder.iter().find(|(k, _)| k == key) {
        Some((_, V::Array(a))) => a.clone(),
        other => panic!("{key} is no array: {other:?}"),
    };
    let tokens = array("tokenizer.ggml.tokens");
    let id: std::collections::HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str().unwrap(), i))
        .collect();
    let mut merges = array("tokenizer.ggml.merges");
    let parts = |v: &V| {
        let (l, r) = v.as_str().unwrap().split_once(' ').unwrap();
        (id[l], id[r])
    };
    let whole = |v: &V| v.as_str().unwrap().replace(' ', "");
    for run in merges.chunk_by_mut(|a, b| whole(a) == whole(b)) {
        run.sort_by_key(parts);
    }
    let mut keys = vec![(
        "general.architecture".to_string(),
        V::String(gguf::arch::nemochonk::ARCH.into()),
    )];
    for (k, v) in folder {
        keys.push(match k.as_str() {
            "tokenizer.ggml.merges" => (k.clone(), V::Array(std::mem::take(&mut merges))),
            "tokenizer.ggml.add_bos_token" => (k.clone(), V::Bool(true)),
            "tokenizer.bloomery.eog_token_ids" => continue,
            _ => (k.clone(), v.clone()),
        });
    }
    keys
}

/// llama.cpp's file of the same `tekken.json` reads as the folder's keys, so as its ids; the keys
/// as the file holds them are another tokenizer.
#[test]
fn a_nemochonk_files_vocabulary_is_the_folders() {
    let (file, _, _) = fixture();
    let raw = as_the_converter_writes(file.keys());
    let of = |keys: &[(String, gguf::Value)], key: &str| {
        keys.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    };
    let merges = "tokenizer.ggml.merges";
    assert_ne!(
        of(&raw, merges),
        of(file.keys(), merges),
        "the converter's order"
    );
    let mut keys = raw.clone();
    gguf::arch::nemochonk::canonical_vocabulary(&mut keys);
    for (k, v) in file.keys() {
        assert!(of(&keys, k).as_ref() == Some(v), "{k}");
    }
    assert_eq!(
        keys.len(),
        file.keys().len() + 1,
        "and the architecture's word"
    );
    let tok = Tokenizer::from_keys(&keys).expect("the vocabulary loads");
    check(&file, &tok, FIXTURE_IDS);

    let mut other = raw;
    other[0].1 = gguf::Value::String("llama".into());
    let before = other.clone();
    gguf::arch::nemochonk::canonical_vocabulary(&mut other);
    assert!(
        other == before,
        "another architecture's vocabulary is left as it is"
    );
}

/// The published `nemochonk` file (`BLOOMERY_NEMOCHONK_GGUF`) against the folder's
/// `tekken.json`: every key the folder gives, and the references' ids.
#[test]
#[ignore = "gate: the Mistral 5 tekken.json and a nemochonk GGUF on the box"]
fn hw_a_published_files_vocabulary_is_the_folders() {
    let path = PathBuf::from(
        std::env::var_os("BLOOMERY_NEMOCHONK_GGUF")
            .expect("BLOOMERY_NEMOCHONK_GGUF names a published file"),
    );
    let (file, _) = real();
    let mut keys = gguf::inventory_of(&path).expect("the header reads").meta;
    gguf::arch::nemochonk::canonical_vocabulary(&mut keys);
    for (k, v) in file.keys() {
        let held = keys.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        assert!(held == Some(v), "{k}");
    }
    check(&file, &Tokenizer::from_gguf(&path).unwrap(), REAL_IDS);
}
