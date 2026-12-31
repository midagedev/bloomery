//! Hy4-flash's and Hy4.1-flash's header facts: the architecture word (one for both) and the quant
//! types each tensor stem may carry.
//!
//! The table is cut from Tencent's Q4_K_M file (`Hy4-flash-Q4_K_M`, two shards, read from the tensor
//! table of shard 1; Hy4.1-flash's holds the same types) and from the BF16 form its next-token block
//! is stored in:
//! - the trunk's projections are Q8_0, the routed gate and up stacks Q4_K, the down stack Q6_K on 19
//!   layers and Q4_K on 22, the head BF16, the token embedding Q8_0;
//! - the per-layer n-gram table (`per_layer_token_embd`) is ggml's F8_E4M3 under id 43, one byte a
//!   value and no tensor scale ([`GgmlType::F8E4M3`]: every row was scaled to the format's amax when
//!   the file was written and the scale dropped, so the first RMS norm of the engram delta undoes it);
//! - the next-token block (`blk.42`) keeps its projections and experts in BF16.
//!
//! A file llama.cpp's own converter wrote (`Hy4.1-flash-Q4_K_M` of Xylolabs) differs in three places:
//! the per-layer table is IQ4_NL in the table's real units, the pooled compressor's value and gate
//! projections are F32, which the load requantizes to the Q8_0 planes its kernel reads
//! ([`crate::requant`]), and there is no next-token block.
//!
//! The routed stacks may carry every type both legs of the body run (the card's gate, up and down
//! arms with a prompt GEMM, and the host's fused rows; `model::arch::hy4` pins the lists to that
//! rule). A gate or up of another type, a Q6_K or a Q8_0 one among them, is refused.
//!
//! A type outside a stem's list is a file this table was not written for, and the reader refuses it by
//! name; a type a later quantization of this family writes is added here with the kernel that reads it.

use crate::GgmlType;

/// `general.architecture` of a Hy4-flash file.
pub const ARCH: &str = "hy_v4_flash";

/// The per-layer n-gram table's tensor name.
pub const ENGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// The tag a file's chat template (`HYTK`) and vocabulary put in every special token (`<think:H>`,
/// `<｜hy_end:H｜>`): the one of Tencent's GGUF files, Hy4-flash's and Hy4.1-flash's, then the one of
/// the Hy4.1-flash checkpoint, which a file converted from it keeps. The ids are the same in both.
pub const TAGS: [&str; 2] = [":6124c78e", ":opensource"];

/// The one of [`TAGS`] the chat template `source` writes; `None` where it writes neither or both.
#[must_use]
pub fn tag_of(source: &str) -> Option<&'static str> {
    let mut found = TAGS.into_iter().filter(|t| source.contains(t));
    match (found.next(), found.next()) {
        (Some(tag), None) => Some(tag),
        _ => None,
    }
}

const F32: &[GgmlType] = &[GgmlType::F32];
/// A projection the dense gemv sites run: the released files' Q8_0, the next-token block's BF16, and
/// the K-quants a narrower set of the family is written with.
const DENSE: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::Q4_K,
    GgmlType::BF16,
];
/// The two per-head latent matrices, which the body reads as Q8_0 planes: a row of `attn_k_b` holds
/// 192 values, no whole super-block of a K-quant. BF16 is the next-token block's ([`trunk_types`]).
const PER_HEAD: &[GgmlType] = &[GgmlType::Q8_0, GgmlType::BF16];
/// The pooled compressor's value and gate projections: the file's Q8_0, the next-token block's BF16,
/// and the F32 a llama.cpp-converted file keeps them in.
const COMPRESSOR: &[GgmlType] = &[GgmlType::Q8_0, GgmlType::BF16, GgmlType::F32];
/// The routed gate and up stacks: the types both legs run (Tencent's file holds Q4_K), and BF16 in
/// the next-token block.
const GATE_UP: &[GgmlType] = &[
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q2_0,
    GgmlType::Q1_0,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_XS,
    GgmlType::BF16,
];
/// The routed down stacks: the types both legs run (Tencent's file holds Q6_K on 19 layers and Q4_K
/// on 22), and BF16 in the next-token block.
const DOWN: &[GgmlType] = &[
    GgmlType::Q6_K,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q1_0,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::Q2_0,
    GgmlType::BF16,
];
/// The token embedding: the card's row lookups read Q8_0.
const EMBED: &[GgmlType] = &[GgmlType::Q8_0];
/// The head: the released files' BF16, and the types of the common head's kernels a narrower set
/// holds it in.
const HEAD: &[GgmlType] = &[
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::Q4_K,
];
/// The per-layer n-gram table: Tencent's F8_E4M3 rows with no tensor scale, or llama.cpp's IQ4_NL.
const TABLE: &[GgmlType] = &[GgmlType::F8E4M3, GgmlType::IQ4_NL];

/// Every tensor stem of a Hy4-flash file (the name past `blk.N.` for a layer's tensor, the whole name
/// for a model-level one) with the types it may carry.
pub const STEM_TYPES: &[(&str, &[GgmlType])] = &[
    ("token_embd.weight", EMBED),
    ("output.weight", HEAD),
    ("output_norm.weight", F32),
    ("output_hc_fn.weight", F32),
    ("output_hc_base.weight", F32),
    ("output_hc_scale.weight", F32),
    (ENGRAM_TABLE, TABLE),
    // The attention block of every layer.
    ("attn_norm.weight", F32),
    ("attn_sinks.weight", F32),
    ("attn_q_a.weight", DENSE),
    ("attn_q_a_norm.weight", F32),
    ("attn_q_b.weight", DENSE),
    ("attn_kv_a_mqa.weight", DENSE),
    ("attn_kv_a_norm.weight", F32),
    ("attn_k_b.weight", PER_HEAD),
    ("attn_v_b.weight", PER_HEAD),
    ("attn_gate.weight", DENSE),
    ("attn_output.weight", DENSE),
    ("post_attention_norm.weight", F32),
    // The hyper-connection mixes of every trunk layer.
    ("hc_attn_fn.weight", F32),
    ("hc_attn_base.weight", F32),
    ("hc_attn_scale.weight", F32),
    ("hc_ffn_fn.weight", F32),
    ("hc_ffn_base.weight", F32),
    ("hc_ffn_scale.weight", F32),
    // The indexer of a sparse-attention layer: the query and key projections, the head weights, the key's
    // gain, and the pooling compressor's value and gate projections, position table and gain.
    ("indexer.attn_q_b.weight", DENSE),
    ("indexer.attn_k.weight", DENSE),
    ("indexer.proj.weight", &[GgmlType::F32, GgmlType::BF16]),
    ("indexer.k_norm.weight", F32),
    ("indexer_compressor_value.weight", COMPRESSOR),
    ("indexer_compressor_gate.weight", COMPRESSOR),
    ("indexer_compressor_ape.weight", F32),
    ("indexer_compressor_norm.weight", F32),
    // The engram site's delta: the fused key and value projection, its bias, the gate, the stream
    // scales, the lookup norm and the pre-gain.
    ("engram_kv.weight", DENSE),
    ("engram_kv_b.weight", F32),
    ("engram_gate.weight", F32),
    ("engram_hc_scale.weight", F32),
    ("engram_lookup_norm.weight", F32),
    ("engram_pre_gamma.weight", F32),
    // The feed-forward block: the dense layer's, the router, the routed stacks, the latent pair and
    // the shared expert.
    ("ffn_norm.weight", F32),
    ("post_ffw_norm.weight", F32),
    ("ffn_gate.weight", DENSE),
    ("ffn_up.weight", DENSE),
    ("ffn_down.weight", DENSE),
    ("ffn_gate_inp.weight", F32),
    ("exp_probs_b.bias", F32),
    ("ffn_gate_exps.weight", GATE_UP),
    ("ffn_up_exps.weight", GATE_UP),
    ("ffn_down_exps.weight", DOWN),
    ("ffn_routed_down.weight", DENSE),
    ("ffn_routed_up.weight", DENSE),
    ("ffn_gate_shexp.weight", DENSE),
    ("ffn_up_shexp.weight", DENSE),
    ("ffn_down_shexp.weight", DENSE),
    // The next-token block's own tensors.
    ("nextn.eh_proj.weight", &[GgmlType::BF16]),
    ("nextn.enorm.weight", F32),
    ("nextn.hnorm.weight", F32),
    ("nextn.shared_head_norm.weight", F32),
];

/// The types a tensor of stem `stem` may carry; `None` for a stem no Hy4-flash file holds.
#[must_use]
pub fn allowed_types(stem: &str) -> Option<&'static [GgmlType]> {
    STEM_TYPES
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|&(_, types)| types)
}

/// The types a trunk block may hold a tensor of stem `stem` in, where the table also lists BF16 for the
/// next-token block's sake alone: the per-head latent matrices and the pooled compressor's two
/// projections, whose kernels read Q8_0 planes. `None` for a stem whose list holds for every block.
#[must_use]
pub fn trunk_types(stem: &str) -> Option<&'static [GgmlType]> {
    match stem {
        "attn_k_b.weight" | "attn_v_b.weight" => Some(&[GgmlType::Q8_0]),
        "indexer_compressor_gate.weight" | "indexer_compressor_value.weight" => {
            Some(&[GgmlType::Q8_0, GgmlType::F32])
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{ARCH, ENGRAM_TABLE, STEM_TYPES, allowed_types};
    use crate::GgmlType::{
        BF16, F8E4M3, F8E4M3_ROWS, F32, IQ2_S, IQ3_S, IQ4_NL, Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
        Q8_0,
    };

    /// The table holds every stem of the Q4_K_M file once, in the types that file carries them in:
    /// the engram table is the scale-less F8 type (not bloomery's scaled rows, whose `.scale` a file
    /// must carry), the routed down stack is both K-quants, the head BF16. Mutant: the table's type
    /// changed to `F8E4M3_ROWS`, or a stem listed twice.
    #[test]
    fn the_table_holds_the_q4_k_m_files_types() {
        assert_eq!(ARCH, "hy_v4_flash");
        // PIN(2026-12-24): and IQ4_NL, the type llama.cpp's converter writes the table in; derivation:
        // the row is decoded by its own type (`model::arch::hy4::table`), and the delta norms it first.
        assert_eq!(allowed_types(ENGRAM_TABLE), Some(&[F8E4M3, IQ4_NL][..]));
        assert!(!allowed_types(ENGRAM_TABLE).unwrap().contains(&F8E4M3_ROWS));
        assert_eq!(allowed_types("token_embd.weight"), Some(&[Q8_0][..]));
        // PIN(2026-12-24): was BF16 alone; derivation: the common head multiplies by each of these
        // (`bloomery_gpu::head`), and the family's narrower sets hold it so.
        assert_eq!(
            allowed_types("output.weight"),
            Some(&[BF16, Q8_0, Q6_K, Q5_K, Q4_K][..])
        );
        let down = allowed_types("ffn_down_exps.weight").unwrap();
        assert!(down.contains(&Q6_K) && down.contains(&Q4_K) && down.contains(&BF16));
        assert!(
            !allowed_types("ffn_gate_exps.weight")
                .unwrap()
                .contains(&Q6_K)
        );
        assert_eq!(allowed_types("ffn_gate_inp.weight"), Some(&[F32][..]));
        for (i, (stem, _)) in STEM_TYPES.iter().enumerate() {
            assert!(
                STEM_TYPES[..i].iter().all(|(s, _)| s != stem),
                "{stem} is listed twice"
            );
        }
    }

    /// The types a llama.cpp-converted Hy4.1-flash file holds where Tencent's differ: the engram
    /// table IQ4_NL, the pooled compressor's two projections F32, and the stacks of its IQ2_M file.
    /// Q1_0, Q2_K and Q3_K are gates, ups and downs of the GSQ-RCO files; a Q6_K gate or up, which no
    /// card arm of the body reads, is in no list.
    /// Mutant: the compressor's stems back on `DENSE`, IQ2_S out of `GATE_UP`, Q3_K out of `DOWN`,
    /// Q1_0, Q2_K or Q3_K out of either.
    // PIN(2026-12-25): Q3_K was in no stack's list; derivation: the common card leg launches a Q3_K
    // down (`q3k_down_sel`) beside its prompt GEMM, so both legs run it (`model`'s hy4_meta test).
    // PIN(2026-12-31): a Q3_K gate or up was in no list; the leg launches one (`q3k_gate_up_sel`).
    #[test]
    fn the_table_holds_the_converted_files_types() {
        let holds = |stem: &str, ty| allowed_types(stem).unwrap().contains(&ty);
        assert!(holds(ENGRAM_TABLE, IQ4_NL));
        for stem in [
            "indexer_compressor_value.weight",
            "indexer_compressor_gate.weight",
        ] {
            assert!(holds(stem, F32) && holds(stem, Q8_0), "{stem}");
        }
        assert!(!holds("indexer.attn_k.weight", F32));
        for stem in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
            assert!(holds(stem, IQ2_S) && !holds(stem, Q6_K), "{stem}");
        }
        let down = "ffn_down_exps.weight";
        assert!(holds(down, IQ2_S) && holds(down, IQ3_S) && holds(down, Q3_K));
        for stem in ["ffn_gate_exps.weight", "ffn_up_exps.weight", down] {
            for ty in [Q1_0, Q2_K, Q3_K] {
                assert!(holds(stem, ty), "{stem} {ty}");
            }
        }
    }

    /// A stem no Hy4-flash file holds is no stem: another family's spelling, a fused projection and a
    /// layer-numbered name have no list.
    #[test]
    fn a_stem_no_file_holds_has_no_list() {
        for stem in [
            "attn_q.weight",
            "attn_qkv.weight",
            "ffn_routed_norm.weight",
            "blk.0.attn_gate.weight",
            "engram_embd.weight",
            "",
        ] {
            assert_eq!(allowed_types(stem), None, "{stem:?}");
        }
    }

    /// The narrower sets of the family: a dense projection and the head may be Q6_K, Q5_K or Q4_K, and
    /// the per-head latent matrices are none of the K-quants. Mutant: `attn_k_b` back on
    /// `DENSE`, a K-quant out of `DENSE`, Q6_K out of `HEAD`.
    #[test]
    fn a_narrower_set_holds_k_quants_off_the_per_head_matrices() {
        use crate::GgmlType as T;
        let holds = |stem: &str, ty| allowed_types(stem).is_some_and(|l| l.contains(&ty));
        for ty in [T::Q6_K, T::Q5_K, T::Q4_K] {
            for stem in [
                "attn_gate.weight",
                "attn_output.weight",
                "attn_q_b.weight",
                "ffn_routed_up.weight",
                "engram_kv.weight",
            ] {
                assert!(holds(stem, ty), "{stem} {ty}");
            }
            for stem in ["attn_k_b.weight", "attn_v_b.weight"] {
                assert!(!holds(stem, ty), "{stem} {ty}");
            }
        }
        assert!(!holds("output.weight", T::Q3_K));
    }
}
