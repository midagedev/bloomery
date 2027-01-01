//! ISTA-DASLab's `Qwen4-35B-A3B-GSQ-RCO-*` builds whose `output` is Q5_K (IQ2_S and Q3_K_XXS) draft
//! with the MTP layer the file carries, as published: the layer `blk.40.*` in Q4_K, the target's BF16
//! `token_embd` and its Q5_K `output` borrowed.
//!
//! The header is one file's key block (`qwen4_gsq_hdr.kv.json`: the tokenizer's tables by their
//! lengths, no chat template) and the tensor tables of the two, written here by stem, the n-gram table
//! the publisher ships as a file of its own beside them. A stem's types are dealt over its layers in the
//! order listed: the counts are the files', the layer each type sits on is not kept.

#[path = "common/header_tables.rs"]
mod header_tables;

use gguf::{GgmlType, Split};
use model::arch::models::headpick::{HeadSet, vocab_sha256};
use model::arch::qwen35moe::head_list::{HeadWhy, head_rows_of};
use model::arch::qwen35moe::mtp::{BorrowedHead, has_in_file, mtp_in_file};
use model::arch::qwen35moe::place::{MtpInputs, MtpLoad, MtpTensor, PlanInputs, mtp_head_bytes};
use model::placement::workstation::HostRead;

/// The trunk's layers; the MTP layer is the block after them.
const TRUNK: usize = 40;

/// The layers that hold a stem.
#[derive(Clone, Copy, PartialEq)]
enum On {
    /// The trunk's and the MTP layer.
    Every,
    /// Every fourth layer and the MTP layer.
    Attention,
    /// The trunk's other layers.
    Recurrent,
    /// The trunk's second layer.
    Ple,
    Mtp,
}

impl On {
    fn holds(self, l: usize) -> bool {
        let attention = l % 4 == 3 || l == TRUNK;
        match self {
            On::Every => true,
            On::Attention => attention,
            On::Recurrent => !attention,
            On::Ple => l == 1,
            On::Mtp => l == TRUNK,
        }
    }
}

/// The stems both files hold in one type over the trunk; the MTP layer's matrices are Q4_K but for
/// the indexer's.
const COMMON: &[(On, &str, &str, &str)] = &[
    (On::Every, "ffn_down_shexp.weight", "Q8_0", "512x2048"),
    (On::Every, "ffn_gate_inp.weight", "F32", "2048x256"),
    (On::Every, "ffn_gate_inp_shexp.weight", "F32", "2048"),
    (On::Every, "ffn_gate_shexp.weight", "Q8_0", "2048x512"),
    (On::Every, "ffn_up_shexp.weight", "Q8_0", "2048x512"),
    (On::Every, "hc_attn_down_inject.weight", "Q8_0", "8192x260"),
    (On::Every, "hc_attn_norm.weight", "F32", "8192"),
    (On::Every, "hc_attn_up.weight", "Q8_0", "256x8192"),
    (On::Every, "hc_ffn_down_inject.weight", "Q8_0", "8192x260"),
    (On::Every, "hc_ffn_norm.weight", "F32", "8192"),
    (On::Every, "hc_ffn_up.weight", "Q8_0", "256x8192"),
    (On::Attention, "attn_k.weight", "BF16", "2048x512"),
    (On::Attention, "attn_k_norm.weight", "F32", "256"),
    (On::Attention, "attn_q_norm.weight", "F32", "256"),
    (On::Attention, "attn_v.weight", "BF16", "2048x512"),
    (On::Attention, "indexer.k_norm.weight", "F32", "128"),
    (On::Attention, "indexer.k_proj.weight", "BF16", "2048x128"),
    (On::Attention, "indexer.q_norm.weight", "F32", "128"),
    (On::Attention, "indexer.q_proj.weight", "BF16", "2048x512"),
    (On::Recurrent, "ssm_a", "F32", "32"),
    (On::Recurrent, "ssm_beta_alpha.weight", "BF16", "2048x64"),
    (On::Recurrent, "ssm_conv1d.weight", "F32", "4x8192"),
    (On::Recurrent, "ssm_dt.bias", "F32", "32"),
    (On::Recurrent, "ssm_norm.weight", "F32", "128"),
    (On::Ple, "ple_conv1d.weight", "BF16", "4x8192"),
    (On::Ple, "ple_key.weight", "BF16", "2048x8192"),
    (On::Ple, "ple_norm_conv.weight", "F32", "8192"),
    (On::Ple, "ple_norm_key.weight", "F32", "8192"),
    (On::Ple, "ple_norm_query.weight", "F32", "8192"),
    (On::Ple, "ple_value.weight", "BF16", "2048x2048"),
    (On::Mtp, "nextn.eh_proj.weight", "Q4_K", "4096x2048"),
    (On::Mtp, "nextn.enorm.weight", "F32", "2048"),
    (On::Mtp, "nextn.hc_head_down.weight", "Q4_K", "8192x256"),
    (On::Mtp, "nextn.hc_head_norm.weight", "F32", "8192"),
    (On::Mtp, "nextn.hc_head_up.weight", "Q4_K", "256x8192"),
    (On::Mtp, "nextn.hnorm.weight", "F32", "8192"),
];

/// The stems whose types differ between the files, in [`FILES`]' column order.
const MIXED: [(On, &str, &str); 7] = [
    (On::Attention, "attn_q.weight", "2048x8192"),
    (On::Attention, "attn_output.weight", "4096x2048"),
    (On::Recurrent, "attn_qkv_gate.weight", "2048x12288"),
    (On::Recurrent, "ssm_out.weight", "4096x2048"),
    (On::Every, "ffn_gate_exps.weight", "2048x512x256"),
    (On::Every, "ffn_up_exps.weight", "2048x512x256"),
    (On::Every, "ffn_down_exps.weight", "512x2048x256"),
];

/// A stem's types and the trunk's layers that hold each.
type Types = &'static [(&'static str, usize)];

const IQ2_S_GATE_UP: Types = &[
    ("IQ1_M", 3),
    ("IQ1_S", 3),
    ("IQ2_S", 3),
    ("IQ2_XS", 9),
    ("IQ2_XXS", 15),
    ("IQ3_S", 7),
];
const Q3_K_XXS_GATE_UP: Types = &[("Q2_K", 28), ("Q3_K", 1), ("Q2_0", 11)];

/// Each file: [`MIXED`]'s columns over the trunk.
const FILES: [(&str, [Types; 7]); 2] = [
    (
        "IQ2_S",
        [
            &[("IQ4_XS", 6), ("Q4_K", 2), ("Q5_K", 2)],
            &[("IQ4_XS", 4), ("Q4_K", 2), ("Q5_K", 2), ("Q6_K", 2)],
            &[("IQ4_XS", 18), ("Q4_K", 5), ("Q5_K", 7)],
            &[("IQ4_XS", 8), ("Q4_K", 10), ("Q5_K", 12)],
            IQ2_S_GATE_UP,
            IQ2_S_GATE_UP,
            &[
                ("IQ2_S", 9),
                ("IQ2_XS", 10),
                ("IQ2_XXS", 3),
                ("IQ3_S", 16),
                ("IQ3_XXS", 2),
            ],
        ],
    ),
    (
        "Q3_K_XXS",
        [
            &[("Q8_0", 10)],
            &[("Q8_0", 10)],
            &[("Q8_0", 30)],
            &[("Q8_0", 30)],
            Q3_K_XXS_GATE_UP,
            Q3_K_XXS_GATE_UP,
            &[("Q2_K", 31), ("Q3_K", 6), ("Q4_K", 1), ("Q2_0", 2)],
        ],
    ),
];

/// The key block with the tokenizer's tables at their lengths.
fn keys() -> String {
    let mut table: serde_json::Value =
        serde_json::from_str(include_str!("qwen4_gsq_hdr.kv.json")).expect("the keys");
    let keys = table.as_object_mut().expect("an object");
    for (key, item) in [
        ("tokenizer.ggml.tokens", serde_json::json!("")),
        ("tokenizer.ggml.token_type", serde_json::json!(1)),
        ("tokenizer.ggml.merges", serde_json::json!("")),
    ] {
        let len = keys[key]["array_len"].as_u64().expect("the length");
        keys.insert(key.to_string(), vec![item; len as usize].into());
    }
    table.to_string()
}

/// The header of a file whose `output` is of type `head` and whose mixed stems hold `types`.
fn header(tag: &str, head: &str, types: &[Types; 7]) -> Split {
    let mut lines: Vec<(String, &str, &str)> = vec![
        ("output.weight".into(), head, "2048x248320"),
        ("output_hc_down.weight".into(), "BF16", "8192x256"),
        ("output_hc_norm.weight".into(), "F32", "8192"),
        ("output_hc_up.weight".into(), "BF16", "256x8192"),
        ("token_embd.weight".into(), "BF16", "2048x248320"),
        (
            "per_layer_token_embd.weight".into(),
            "BF16",
            "128x160003584",
        ),
    ];
    for l in 0..=TRUNK {
        // The MTP layer's matrices: Q4_K where the trunk holds a quantized type or an attention
        // matrix in BF16, the indexer's words kept.
        let of = |stem: &str, ty: &'static str| match ty {
            "F32" => ty,
            _ if l == TRUNK && !stem.starts_with("indexer.") => "Q4_K",
            _ => ty,
        };
        for &(on, stem, ty, dims) in COMMON {
            if on.holds(l) {
                lines.push((format!("blk.{l}.{stem}"), of(stem, ty), dims));
            }
        }
        for (&(on, stem, dims), types) in MIXED.iter().zip(types) {
            if !on.holds(l) {
                continue;
            }
            let nth = (0..l).filter(|&i| on.holds(i)).count();
            let ty = types
                .iter()
                .flat_map(|&(ty, n)| [ty].repeat(n))
                .nth(nth)
                .unwrap_or("Q4_K");
            lines.push((format!("blk.{l}.{stem}"), of(stem, ty), dims));
        }
    }
    let table: Vec<String> = lines
        .iter()
        .map(|(name, ty, dims)| format!("{name}\t{ty}\t{dims}\t0"))
        .collect();
    header_tables::header_of(tag, &keys(), &table.join("\n"))
}

// PIN(2026-12-31): a row list over a Q5_K output is read, not refused, and an unset pick is the
// tokenizer's rule. derivation: `bloomery_gpu::head_rows` holds a row-list launch for Q5_K, which
// `kernels::head_rows` names; the refusal stays on a type it does not name (Q3_K here).
/// Both files' own MTP layer reads and plans over the Q5_K `output` they carry: the head of its type,
/// whole or by a row list (an unset one is the tokenizer's pick, and this header's tokenizer is not the
/// shipped list's), the layer's Q4_K matrices requantized to Q8_0, and the arena's count the
/// activation, the matmul's ids and its column-major logits. Mutants: `output_form` without its last
/// arm (`mtp_in_file` refuses the layer: "tensor output.weight: is q5_K"); `kernels::head_rows`
/// without Q5_K (the pick's why is `WholeOutput(Q5_K)`, not `OtherTokenizer`).
#[test]
fn the_published_q5_k_output_drafts_with_the_files_own_layer() {
    for (what, types) in &FILES {
        let split = header(&format!("q4-gsq-{what}"), "Q5_K", types);
        let inputs = PlanInputs::describe_in(&split, (256 << 30, HostRead::Given))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(has_in_file(&split, &inputs.spec), "{what}");
        mtp_in_file(&split, &inputs.spec)
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .unwrap_or_else(|| panic!("{what}: no layer"));

        let pick = head_rows_of(None, &split, inputs.spec.vocab).expect("the head's pick");
        assert_eq!(pick.rows, HeadSet::Full, "{what}");
        assert!(
            matches!(pick.why, HeadWhy::OtherTokenizer(_)),
            "{what}: {}",
            pick.why
        );

        // A list over it plans, its head the same matrix.
        let list = |split: &Split| HeadSet::List {
            ids: vec![0u32].into(),
            digest: vocab_sha256(split).expect("the tokenizer's digest"),
            lead: None,
        };
        let listed = MtpInputs::read(&split, &split, &inputs, list(&split))
            .unwrap_or_else(|e| panic!("{what}: a row list over a Q5_K output: {e}"));
        assert_eq!(
            listed.borrowed_head,
            BorrowedHead::Site(GgmlType::Q5_K),
            "{what}"
        );

        // Over an output no row-list launch reads, a list is refused at the plan by the matrix's name
        // and type, and an unset pick is the full head for that type.
        let q3 = header(&format!("q4-gsq-q3-{what}"), "Q3_K", types);
        let q3_in = PlanInputs::describe_in(&q3, (256 << 30, HostRead::Given))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let q3_pick = head_rows_of(None, &q3, q3_in.spec.vocab).expect("the head's pick");
        assert_eq!(q3_pick.rows, HeadSet::Full, "{what}");
        assert_eq!(q3_pick.why, HeadWhy::WholeOutput(GgmlType::Q3_K), "{what}");
        let refused = MtpInputs::read(&q3, &q3, &q3_in, list(&q3))
            .expect_err("a row list over a Q3_K output")
            .to_string();
        assert!(
            refused.contains("output.weight: is q3_K, which no row-list launch"),
            "{what}: {refused}"
        );

        let mtp = MtpInputs::read(&split, &split, &inputs, pick.rows)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            mtp.borrowed_head,
            BorrowedHead::Site(GgmlType::Q5_K),
            "{what}"
        );
        // Every Q4_K matrix of the layer: q, k, v and the output, the routed and the shared gate, up and
        // down, the two sites' downs and ups, the input's projection and the head site's two.
        let requant = |t: &&MtpTensor| matches!(t.load, MtpLoad::RequantQ8(_));
        assert_eq!(mtp.tensors.iter().filter(requant).count(), 17, "{what}");
        assert!(mtp.card_bytes(8192).expect("the draft plans") > 0, "{what}");
    }
    // Eight columns of 2,048 values, 6,464 bytes each, then for the full head eight ids and eight
    // columns of 248,320 logits, four bytes a word; a list's launch writes the logits where they are read.
    let site =
        |rows: &HeadSet| mtp_head_bytes(BorrowedHead::Site(GgmlType::Q5_K), rows, (2048, 248_320));
    assert_eq!(site(&HeadSet::Full), 8 * 6464 + 4 * 8 + 4 * 8 * 248_320);
    let list = HeadSet::List {
        ids: vec![0u32].into(),
        digest: [0; 32],
        lead: None,
    };
    assert_eq!(site(&list), 8 * 6464);
}

/// An `output` no head launch reads refuses the layer by the matrix's name and type, and the file still
/// says it carries one: an unset draft goes off with that reason. Mutant: `has_in_file` as
/// `matches!(mtp_in_file(..), Ok(Some(_)))` (the refused layer reads as none).
#[test]
fn an_output_no_launch_reads_leaves_the_layer_named() {
    let split = header("q4-gsq-f16", "F16", &FILES[1].1);
    let inputs = PlanInputs::describe_in(&split, (256 << 30, HostRead::Given));
    let inputs = inputs.unwrap_or_else(|e| panic!("{e}"));
    let refused = mtp_in_file(&split, &inputs.spec)
        .expect_err("an F16 output")
        .to_string();
    assert!(
        refused.contains("tensor output.weight: is f16"),
        "{refused}"
    );
    assert!(has_in_file(&split, &inputs.spec));
}
