//! Ling 3.3's vocabulary: our ids equal Hugging Face's `tokenizers`, id for id, on every case of `cases-ling33.txt`
//! (English, Chinese, Korean and other scripts, the chat markup and added tokens in running text, code, emoji, digits, line
//! ends, whitespace, contractions, and text the file's NFC normalizer changes), with special tokens parsed and without. The
//! reference is the package that runs the publisher's own `tokenizer.json`; the pins are `ling33-ids.tsv`, written by
//! `tools/hf-pins.py`, whose header names the version of the package.
//!
//! The vocabulary is read from the header of a GGUF our writer made of the folder, so the ids hold for the whole path: the
//! folder's `tokenizer.json`, the header's keys (`tokenizer.ggml.pre` `bailingmoe2`), this crate's reading of them. A file
//! llama.cpp's converter wrote takes the same test.
//!
//! The chat prompts are held the same way: `ling33-chat-ids.tsv` pins the ids of every prompt the publisher's template
//! renders in `crates/jinja/tests/fixtures/ling33-renders.json`, whose texts our template engine is held to byte for byte.
//!
//! `hw_`: needs a file on the box, which `just gate-ling33-meta` names (`BLOOMERY_REF_MODEL`). The vocabulary only: seconds.

#[path = "common/pins.rs"]
mod pins;

use tokenizer::Tokenizer;

/// Our ids of every row of `pins` equal Hugging Face's, special tokens parsed and not.
fn ids_equal(pins: &str) {
    let path = std::env::var("BLOOMERY_REF_MODEL")
        .unwrap_or_else(|e| panic!("BLOOMERY_REF_MODEL names a Ling 3.3 GGUF: {e}"));
    let tok = Tokenizer::from_gguf(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(tok.pre(), "bailingmoe2", "{path}");
    let (rows, differ) = pins::compare(&tok, pins);
    println!("ling33: {rows} cases, {} differ", differ.len());
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// Every case of `cases-ling33.txt`.
#[test]
#[ignore = "gate: a Ling 3.3 GGUF on the box"]
fn hw_ling33_ids_equal_the_publisher_s() {
    ids_equal(include_str!("ling33-ids.tsv"));
}

/// Every prompt of the publisher's chat template.
#[test]
#[ignore = "gate: a Ling 3.3 GGUF on the box"]
fn hw_ling33_chat_ids_equal_the_publisher_s() {
    ids_equal(include_str!("ling33-chat-ids.tsv"));
}
