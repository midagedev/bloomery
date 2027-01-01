//! DeepSeek-V4.1-Flash's DSpark draft against its target, from headers alone: which draft files the
//! reader takes, which target `output.weight` types the draft proposes through, and what the draft
//! takes on its card where its head reads the target's matrix in place and where it holds a copy.
//!
//! The draft's header tables are checked in beside this test (`ds41_dspark_public_hdr.kv.json`,
//! `ds41_dspark_public_tensors.tsv`: `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` of
//! ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF, whose dense weights are bf16, its general
//! keys, chat template and merges left out). The target is its two tensors the draft reads. Both are
//! laid out as a header-only `Split` (`common/header_tables.rs`) and read through the engine's own
//! reader.

use gguf::{GgmlType, Split};
use model::arch::dspark::{self, DraftCardBytes, DraftHparams, HeadAt};
use model::placement::kernels;
use model::placement::workstation::GRANULE;

#[path = "common/header_tables.rs"]
mod header_tables;

const KV: &str = include_str!("ds41_dspark_public_hdr.kv.json");
const TENSORS: &str = include_str!("ds41_dspark_public_tensors.tsv");

/// The vocabulary, whose token array the checked-in keys hold as a mark.
const VOCAB: u64 = 129_280;
const EMBD: u64 = 5120;

/// The draft's weight buffers with the head in place and a Q5_K `token_embd`: nine MXFP4 stacks of
/// 1,509,949,440 values at 17 bytes a 32-value block (7,219,445,760), 564,658,176 dense values in
/// Q8_0 planes at 34 bytes a block (599,949,312), 4,967,650 f32 (the norms, the hyper-connections,
/// the router's gates and biases, the confidence projection: 19,870,600), the two Markov tables of
/// 129,280 rows of 256 bf16 (132,382,720) and the mask token's row of 20 Q5_K super-blocks (3,520)
/// [derived].
const IN_PLACE_WEIGHTS: u64 = 7_971_651_912;

/// The draft's header, its tensor table `tensors`.
fn draft(tag: &str, tensors: &str) -> Split {
    let tokens = format!("[{}]", vec!["\"\""; VOCAB as usize].join(","));
    header_tables::header_of(tag, &KV.replacen("\"@TOKENS\"", &tokens, 1), tensors)
}

/// The two tensors of a target the draft reads, `output.weight` of type `output`.
fn target(tag: &str, output: GgmlType, embd: GgmlType) -> Split {
    let name = |ty: GgmlType| ty.name().expect("a named type").to_ascii_uppercase();
    header_tables::header_of(
        tag,
        "{\"general.architecture\": \"deepseek41\"}",
        &format!(
            "output.weight\t{}\t{EMBD}x{VOCAB}\t1\ntoken_embd.weight\t{}\t{EMBD}x{VOCAB}\t1",
            name(output),
            name(embd)
        ),
    )
}

fn card_bytes(draft: &Split, target: &Split, head: HeadAt) -> Result<DraftCardBytes, String> {
    dspark::card_bytes(draft, target, head, GRANULE).map_err(|e| e.to_string())
}

/// Every type a file stores a matrix in that the engine decodes, by file id.
fn types() -> impl Iterator<Item = GgmlType> {
    (0..=45)
        .chain(2000..=2008)
        .map(GgmlType::from_u32)
        .filter(|ty| ty.name().is_some() && ty.has_dequant())
}

/// The draft reads the file whose dense weights are bf16 and the file whose dense weights are Q8_0,
/// and both take the same bytes on the card.
#[test]
fn a_bf16_and_a_q8_0_draft_take_the_same_card_bytes() {
    let of = target("dspark41-t", GgmlType::Q5_K, GgmlType::Q5_K);
    let public = draft("dspark41-bf16", TENSORS);
    let hp = DraftHparams::read(&public).unwrap_or_else(|e| panic!("the public draft: {e}"));
    assert_eq!(
        (hp.n_layer, hp.block_size, hp.markov_rank, hp.n_vocab as u64),
        (3, 5, 256, VOCAB)
    );
    let got = card_bytes(&public, &of, HeadAt::Target).unwrap_or_else(|e| panic!("bf16: {e}"));
    println!("ds41 dspark, bf16 dense weights, head in place: {got:?}");
    assert_eq!(got.weights, IN_PLACE_WEIGHTS);

    // The same draft with its matrices in Q8_0 and its gates and projection in bf16.
    let stated: String = TENSORS
        .lines()
        .map(|l| {
            let l = if l.contains("markov") {
                l.to_string()
            } else {
                l.replace("\tBF16\t", "\tQ8_0\t")
            };
            if l.contains("ffn_gate_inp") || l.contains("conf_proj") {
                format!("{}\n", l.replace("\tF32\t", "\tBF16\t"))
            } else {
                format!("{l}\n")
            }
        })
        .collect();
    let q8 = draft("dspark41-q8", &stated);
    let same = card_bytes(&q8, &of, HeadAt::Target).unwrap_or_else(|e| panic!("Q8_0: {e}"));
    assert_eq!(same, got, "the card holds the same planes");
}

/// The draft proposes through a target head of every type the target itself opens with, in place at
/// none of the matrix's bytes and on another card at the matrix's own; a type with no head kernel is
/// refused by name before any load.
#[test]
fn every_head_the_target_opens_with_serves_the_draft() {
    let d = draft("dspark41-heads", TENSORS);
    let mut served = Vec::new();
    for ty in types().filter(|&ty| {
        ty.blck_size()
            .is_some_and(|b| b > 0 && EMBD.is_multiple_of(b))
            && ty.type_size().is_some()
    }) {
        let of = target(&format!("dspark41-h{ty}"), ty, GgmlType::Q5_K);
        let own = card_bytes(&d, &of, HeadAt::Own);
        let at = card_bytes(&d, &of, HeadAt::Target);
        if dspark::head_matrix(ty).is_none() {
            assert!(
                kernels::head(ty).is_none(),
                "{ty}: the target opens with it and the draft does not"
            );
            for e in [own, at] {
                let e = e.expect_err("a type with no head kernel");
                assert!(
                    e.contains("output.weight") && e.contains(&ty.to_string()),
                    "{e}"
                );
            }
            continue;
        }
        let (own, at) = (
            own.unwrap_or_else(|e| panic!("a copied {ty} head: {e}")),
            at.unwrap_or_else(|e| panic!("a {ty} head in place: {e}")),
        );
        assert_eq!(at.weights, IN_PLACE_WEIGHTS, "{ty}: no byte of the head");
        assert!(own.weights > at.weights, "{ty}: a copy takes its bytes");
        if ty == GgmlType::Q5_K {
            assert_eq!(own.weights - at.weights, VOCAB * EMBD / 256 * 176);
        }
        served.push(ty);
    }
    println!("ds41 dspark: heads that serve the draft: {served:?}");
    for ty in [GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q8_0] {
        assert!(served.contains(&ty), "{ty}");
    }
}

/// The mask token's row is the target's `token_embd` row as its file stores it, in whole words.
#[test]
fn the_mask_row_is_the_target_row_in_whole_words() {
    let d = draft("dspark41-mask", TENSORS);
    for (ty, row) in [
        (GgmlType::BF16, 10_240),
        (GgmlType::Q3_K, 2_200),
        (GgmlType::Q5_K, 3_520),
        (GgmlType::Q8_0, 5_440),
    ] {
        let of = target(&format!("dspark41-m{ty}"), GgmlType::Q5_K, ty);
        let got = card_bytes(&d, &of, HeadAt::Target).unwrap_or_else(|e| panic!("{ty}: {e}"));
        assert_eq!(got.weights, IN_PLACE_WEIGHTS - 3_520 + row, "{ty}");
    }
}
