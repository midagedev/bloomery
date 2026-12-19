//! glimmer meta gate, the seam of the two halves: the header the folder map writes from the Muse
//! Glimmer 1.5 NVFP4 checkpoint folder (`model_hf::folder::open`, the load half) read through the
//! description's reader (`model::arch::glimmer`, the description half), and the tokenizer the
//! folder opens with. The folder is `BLOOMERY_REF_MODEL`, unset the real folder at its box path.
//! No tensor byte is read.
//!
//! One `hw_` clause, `#[ignore]`d: [`hw_the_folder_header_reads_as_the_description_and_opens_its_tokenizer`].
//!
//! Predicted before its first run (2026-12-19): the open refuses nothing (the vocabulary tables take
//! the folder's `tokenizer_config.json` and `generation_config.json`; the plan places every tensor);
//! the reader accepts the plan's header (its `.scale` companions classify with their weights) with
//! `defaults` empty, 52 layers, 731 + 418 tensors; layer 0 ropes NEOX at 500,000 and layer 3 not at
//! all; the pre-tokenizer is `gpt-4o`; the stops are the generation config's `[200001, 200008]`;
//! the coverage list is 144 items (a windowed GQA, a rope'd QK norm and the sandwich on each of the
//! 39 sliding layers, the plain GQA and the sandwich on each of the 13 full ones) and the program.
//!
//! Measured 2026-12-19 (the open, the read and every assertion above the coverage count held; the
//! count did not): 92 items, not 144. The prediction took the synthetic header's three items per
//! sliding layer, whose NORM-tail rope with a q/k norm is an item; the folder declares NEOX pairs,
//! which the check covers, so a sliding layer holds two items (the windowed GQA, the sandwich), a
//! full layer one (the sandwich), and the program one: 39 x 2 + 13 + 1.

use std::path::PathBuf;

use model::arch::coverage;
use model::arch::glimmer::spec::read;
use model::arch::models::{Mixer, RopeMode, ToolFormat};
use model_hf::folder;

/// The real folder at its box path, where `BLOOMERY_REF_MODEL` names none.
const REAL_FOLDER: &str = "/models/Muse-Glimmer-1.5-30B-NVFP4";

fn dir() -> PathBuf {
    PathBuf::from(
        std::env::var("BLOOMERY_REF_MODEL")
            .ok()
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| REAL_FOLDER.to_string()),
    )
}

/// The folder's header is the file `muse-glimmer` reads: the architecture, the rope's pairing and
/// bases, the stated epsilon (no default recorded), the template and the tool format, every tensor
/// classified (the 418 `.scale`s with their weights), and what the coverage check leaves for a body.
/// The folder's vision tower is left out by name, and its tokenizer is HF's.
///
/// FAIL-first: a header key written as another type, a stem the map and the reader spell apart, or
/// a vocabulary table that refuses the folder's own files refuses the open or the read.
#[test]
#[ignore = "needs the folder at BLOOMERY_REF_MODEL (default /models/Muse-Glimmer-1.5-30B-NVFP4)"]
fn hw_the_folder_header_reads_as_the_description_and_opens_its_tokenizer() {
    let dir = dir();
    let o = folder::open(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    assert_eq!(o.header.architecture(), Some("muse-glimmer"));
    let r = read(&o.header).unwrap_or_else(|e| panic!("{e}"));
    assert!(r.defaults.is_empty(), "{:?}", r.defaults);
    assert_eq!(r.spec.layers.len(), 52);
    assert_eq!(r.tensors.layers, 52);
    assert_eq!(r.tensors.tensors.len(), 731 + 418);
    let rope = |l: usize| match &r.spec.layers[l].mixer {
        Mixer::Gqa(g) => (g.rope.mode, g.rope.dims, g.rope.base),
        other => panic!("layer {l}: {other:?}"),
    };
    assert_eq!(rope(0), (RopeMode::Neox, 128, 500_000.0));
    assert_eq!(rope(3).0, RopeMode::None);
    assert_eq!(r.spec.chat.pre, "gpt-4o");
    assert_eq!(r.spec.chat.tools, Some(ToolFormat::MuseSpark));
    assert!(r.spec.chat.template.is_some());
    assert_eq!(o.skipped.len(), 809);

    let items = coverage::check(&r.spec, &r.tensors);
    for u in &items {
        println!("glimmer coverage: {:?} {}", u.layer, u.feature);
    }
    assert!(
        items
            .iter()
            .any(|u| u.feature == "a layer program for muse-glimmer")
    );
    assert_eq!(items.len(), 39 * 2 + 13 + 1);

    let t = &o.tokenizer;
    assert_eq!(t.pre(), "gpt-4o");
    assert_eq!(t.specials().bos, Some(200_000));
    assert!(t.add_bos());
    assert_eq!(t.eog(), [200_001, 200_008]);
    assert_eq!(t.n_vocab(), 202_048);
    let plain = t.encode("Hello world", false, false);
    let marked = t.encode("Hello world", true, false);
    assert!(!plain.is_empty());
    assert_eq!(marked[0], 200_000);
    assert_eq!(marked[1..], plain[..], "the BOS is the only difference");
    println!(
        "glimmer folder: {} tensors, pre {}, bos {:?}, eog {:?}, {} ids, \"Hello world\" -> {marked:?}",
        r.tensors.tensors.len(),
        t.pre(),
        t.specials().bos,
        t.eog(),
        t.n_vocab()
    );
}
