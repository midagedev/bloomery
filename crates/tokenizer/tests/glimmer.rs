//! Muse Glimmer 1.5's vocabulary: our ids equal Hugging Face's `tokenizers`, id for id, on every case of `cases-glimmer.txt`
//! (English, Korean and other scripts, the chat markup and special tokens in running text, code, emoji, digit runs of every
//! length and script, whitespace, contractions, and the letters a reference reading and Hugging Face's read apart: a capital
//! that is no ASCII capital beside capitals and lowercase letters, a mark that opens or joins a word, letters with no case),
//! with special tokens parsed and without. The reference is the package that runs the folder's own `tokenizer.json`; the pins
//! are `glimmer-ids.tsv`, written by `tools/glimmer_pins.py`, whose header names the version of the package.
//!
//! The vocabulary is read from that `tokenizer.json` as the header keys the folder's map writes: `tokenizer.ggml.pre`
//! `gpt-4o` (the one row of `crates/hf/src/vocab.rs` whose pipeline and `ignore_merges` the file spells, as Inkling 2's folder
//! does) with `tokenizer.bloomery.eog_token_ids`, which selects Hugging Face's reading of the pre-tokenizer
//! ([`Pre::MiniMaxM2Hf`]). Meta's GGUF writes the same vocabulary under `inkling2`, which the reference tree reads as
//! [`Pre::Inkling2`] (no end-of-generation marker, so no Hugging Face reading); the second test names where the two readings
//! part, so the choice of the folder's pre is a measured one.
//!
//! `hw_`: needs the model folder on the box (`BLOOMERY_REF_MODEL`, default `/models/Muse-Glimmer-1.5-30B-NVFP4`; the box's
//! model profile may export another model's path there, so name the folder): `BLOOMERY_REF_MODEL=/models/Muse-Glimmer-1.5-30B-NVFP4
//! bash tools/gate.sh --release -p bloomery-tokenizer --test glimmer -- --ignored --nocapture`. The vocabulary only: seconds.

#[path = "common/pins.rs"]
mod pins;

use gguf::Value;
use serde_json::Value as Json;
use tokenizer::Tokenizer;

/// The folder at its box path, where `BLOOMERY_REF_MODEL` names none.
const FOLDER: &str = "/models/Muse-Glimmer-1.5-30B-NVFP4";

fn folder() -> String {
    std::env::var("BLOOMERY_REF_MODEL")
        .ok()
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| FOLDER.to_string())
}

/// `<|begin_of_text|>`, which the post-processor writes first and the header names the BOS.
const BEGIN_OF_TEXT: u32 = 200000;
/// `<|end_of_text|>` and `<|eot|>`: the folder's `generation_config.json` ends a generation on both.
const END_OF_TEXT: u32 = 200001;
const EOT: u32 = 200008;

fn read(name: &str) -> Json {
    let path = format!("{}/{name}", folder());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!("{path}: {e} (BLOOMERY_REF_MODEL names the Muse Glimmer folder, which holds {name})")
    });
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("{path} parses: {e}"))
}

/// The folder's vocabulary as header keys: the byte-level tokens by id, the 2,048 added tokens (all special) as control
/// tokens, the merges as `a b`, under the pre-tokenizer name `pre`; `hf` adds the end-of-generation marker that selects
/// Hugging Face's reading of the name.
fn vocabulary(pre: &str, hf: bool) -> Tokenizer {
    let tok = read("tokenizer.json");
    let vocab = tok["model"]["vocab"].as_object().expect("a vocabulary");
    let added = tok["added_tokens"].as_array().expect("added tokens");
    let mut tokens = vec![String::new(); vocab.len() + added.len()];
    for (token, id) in vocab {
        tokens[id.as_u64().expect("an id") as usize] = token.clone();
    }
    let mut types = vec![1i32; tokens.len()];
    for a in added {
        let id = a["id"].as_u64().expect("an id") as usize;
        assert!(
            tokens[id].is_empty(),
            "added token {id} sits on a vocabulary token"
        );
        assert!(
            a["special"].as_bool().unwrap(),
            "added token {id} is special"
        );
        tokens[id] = a["content"].as_str().unwrap().to_string();
        types[id] = 3;
    }
    assert!(
        tokens.iter().all(|t| !t.is_empty()),
        "every id of 0..{} has a token",
        tokens.len()
    );
    let merges: Vec<Value> = tok["model"]["merges"]
        .as_array()
        .expect("merges")
        .iter()
        .map(|m| {
            let pair = m.as_array().expect("a merge is two tokens");
            Value::String(format!(
                "{} {}",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            ))
        })
        .collect();
    let strings = |v: Vec<String>| Value::Array(v.into_iter().map(Value::String).collect());
    let mut keys = vec![
        (
            "tokenizer.ggml.model".to_string(),
            Value::String("gpt2".into()),
        ),
        ("tokenizer.ggml.pre".to_string(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".to_string(), strings(tokens)),
        (
            "tokenizer.ggml.token_type".to_string(),
            Value::Array(types.into_iter().map(Value::I32).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), Value::Array(merges)),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            Value::U32(BEGIN_OF_TEXT),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            Value::U32(END_OF_TEXT),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Value::Bool(true),
        ),
    ];
    if hf {
        let eos: Vec<Value> = read("generation_config.json")["eos_token_id"]
            .as_array()
            .expect("the generation config's end ids")
            .iter()
            .map(|id| Value::U32(id.as_u64().unwrap() as u32))
            .collect();
        assert_eq!(eos, [Value::U32(END_OF_TEXT), Value::U32(EOT)]);
        keys.push((
            "tokenizer.bloomery.eog_token_ids".to_string(),
            Value::Array(eos),
        ));
    }
    Tokenizer::from_keys(&keys).expect("the Muse Glimmer vocabulary loads")
}

/// Every case encodes to Hugging Face's ids, special tokens parsed and not. FAIL-first: with the folder's pre on the
/// reference's reading (`inkling2`, no marker) the rows `reference_readings_part_from_hugging_face` names differ.
#[test]
#[ignore = "gate: the Muse Glimmer folder on the box"]
fn hw_glimmer_ids_equal_hugging_faces() {
    let tok = vocabulary("gpt-4o", true);
    assert_eq!(tok.pre(), "gpt-4o");
    let (rows, differ) = pins::compare(&tok, include_str!("glimmer-ids.tsv"));
    println!(
        "glimmer gpt-4o + hf marker: {rows} cases, {} differ",
        differ.len()
    );
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The corpus tells the readings apart (measured on the box, 66 cases in two modes). `gpt-4o` with no marker is the reference's
/// `minimax-m2` expression, whose words hold no mark and whose `ſ` and `İ` do not fold as Hugging Face's do: 11 case-modes
/// differ, among them the Devanagari and Thai rows. `inkling2` (Meta's GGUF, [`Pre::Inkling2`]) splits as Hugging Face does on
/// every row, the Unicode 15.0 and 16.0 ones too; its 3 differing case-modes are the parse-special-off rows of the chat markup,
/// where the reference matches `<|start|>` and `<|message|>` whatever the flag says (its always-rendered tokens) and
/// Hugging Face has no such mode (its oracle column is the file with its added tokens emptied): a rule of the vocabulary's
/// special tokens, not of the pre-tokenizer.
#[test]
#[ignore = "gate: the Muse Glimmer folder on the box"]
fn hw_glimmer_the_corpus_tells_the_readings_apart() {
    for (pre, hf) in [("gpt-4o", false), ("inkling2", false)] {
        let tok = vocabulary(pre, hf);
        assert_eq!(tok.pre(), pre);
        let (rows, differ) = pins::compare(&tok, include_str!("glimmer-ids.tsv"));
        println!(
            "glimmer {pre}, no marker: {rows} cases, {} differ",
            differ.len()
        );
        for d in &differ {
            println!("  {}", d.chars().take(150).collect::<String>());
        }
        if pre == "gpt-4o" {
            assert!(
                differ.iter().any(|d| d.starts_with("\"नमस")),
                "the Devanagari row differs: {} rows differ",
                differ.len()
            );
        } else {
            assert_eq!(differ.len(), 3, "{differ:?}");
            assert!(
                differ
                    .iter()
                    .all(|d| d.starts_with("\"<|") && d.contains("parse_special false")),
                "{differ:?}"
            );
        }
    }
}

/// The post-processor's template writes `<|begin_of_text|>` first, and a generation ends on `<|end_of_text|>` and `<|eot|>`
/// (the folder's `generation_config.json`). FAIL-first: with `add_bos_token` false no id is added; with an end id left out
/// of the marker the last assertion fails.
#[test]
#[ignore = "gate: the Muse Glimmer folder on the box"]
fn hw_glimmer_adds_bos_and_ends_on_both_end_tokens() {
    let tok = vocabulary("gpt-4o", true);
    assert!(tok.add_bos());
    let plain = tok.encode(b"Hello world", false, true);
    let with = tok.encode(b"Hello world", true, true);
    assert_eq!(with[0], BEGIN_OF_TEXT);
    assert_eq!(&with[1..], plain.as_slice());
    for (text, id) in [("<|end_of_text|>", END_OF_TEXT), ("<|eot|>", EOT)] {
        assert_eq!(tok.encode(text.as_bytes(), false, true), [id], "{text}");
        assert!(tok.eog().contains(&id), "{text} ends no generation");
    }
}
