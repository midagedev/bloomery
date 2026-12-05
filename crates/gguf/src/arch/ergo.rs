//! Amazon Ergo's header facts: the architecture word and the quant types each tensor stem may
//! carry.
//!
//! The stems are the ggml-org GGUF's (`ggml-org/Ergo-GGUF`, llama.cpp's `conversion/ergo.py`):
//! a fused `attn_qkv` ([q | k | v] rows), the two post-branch norms (`post_attention_norm`,
//! `post_ffw_norm`) with their residual scales (`attn_resid_scale`, `ffn_resid_scale`) beside the
//! input norms, per-head `attn_{q,k}_norm`, the dense first block's `ffn_{up,down}`, and on every
//! other block the router `ffn_gate_inp` with its `exp_probs_b.bias`, the routed stacks, the
//! per-expert output norm `ffn_post_exp_norm` and the shared expert with its output norm. The
//! keys the checkpoint map writes beside them are in `crates/model-hf`'s `arch::ergo`.
//!
//! The table is cut from what the checkpoint folder stores and the map writes of it
//! (`bloomery_model_hf::arch::ergo`), one tensor of the program a stored tensor or the quantizer's
//! first set of it:
//! - the routed stacks are OCP MXFP4, an E8M0 scale a 32 values ([`GgmlType::MXFP4`]), one matrix
//!   an expert: the checkpoint's own codes and scale bytes, as the ggml-org file holds them; or,
//!   in the low-bit quantization of the bootstrap set (`bloomery-quantize`, an importance matrix
//!   of this engine's own steps), IQ1_S or IQ2_XXS a stack, one type for a whole stack, and Q3_K
//!   on a stack of the band the mixed set keeps at it (`tools/quant-rules/ergo-mixed.rules`: the
//!   up stacks of layers 9 to 31 and the down stacks of 9 to 30, the rest as the 1.8 bpw set
//!   holds them): the host tier reads them all (`qdot`'s dots), the relu² card leg reads MXFP4,
//!   IQ1_S and IQ2_XXS (`placement::kernels::relu2_leg_runs`) and not Q3_K, so a layer whose
//!   stack is Q3_K has no expert on the card (placement keeps it host-only);
//! - every other matrix is the checkpoint's BF16 (the head, the attention, the dense block and the
//!   shared experts) or the Q8_0 the bootstrap set writes of it; the token embedding is Q8_0 of
//!   the checkpoint's F32 rows, or BF16 as the ggml-org file rounds them;
//! - the router, the biases, every norm and every residual scale F32.
//!
//! A type outside a stem's list is a file this table was not written for, and the reader refuses
//! it by name; a type a later quantization of this family writes (the K-quants of the trunk) is
//! added here with the kernel that reads it. A routed type is listed only with a leg that reads
//! it: the host tier's dot, the one every listed type here has.

use crate::GgmlType;

/// `general.architecture` of an Ergo file.
pub const ARCH: &str = "ergo";

const F32: &[GgmlType] = &[GgmlType::F32];
/// The token embedding: Q8_0 of the checkpoint's F32 rows, or BF16 as the ggml-org file holds them.
const EMBED: &[GgmlType] = &[GgmlType::Q8_0, GgmlType::BF16];
/// The head, the attention, the dense block's and the shared expert's projections: the
/// checkpoint's BF16, or Q8_0.
const TRUNK: &[GgmlType] = &[GgmlType::BF16, GgmlType::Q8_0];
/// The routed up and down stacks, one matrix an expert: MXFP4 as the checkpoint stores them, the
/// low-bit quantization's IQ1_S and IQ2_XXS, and Q3_K on a stack of the mixed rules' band.
const ROUTED: &[GgmlType] = &[
    GgmlType::MXFP4,
    GgmlType::IQ1_S,
    GgmlType::IQ2_XXS,
    GgmlType::Q3_K,
];

/// Every tensor stem of an Ergo file (the name past `blk.N.` for a block's tensor, the whole
/// name for a model-level one) with the types it may carry.
pub const STEM_TYPES: &[(&str, &[GgmlType])] = &[
    ("token_embd.weight", EMBED),
    ("output.weight", TRUNK),
    ("output_norm.weight", F32),
    // Every block: the two input norms, the two post-branch norms and their residual scales,
    // the fused attention projection, its output and the per-head norms.
    ("attn_norm.weight", F32),
    ("post_attention_norm.weight", F32),
    ("attn_resid_scale.weight", F32),
    ("ffn_norm.weight", F32),
    ("post_ffw_norm.weight", F32),
    ("ffn_resid_scale.weight", F32),
    ("attn_qkv.weight", TRUNK),
    ("attn_output.weight", TRUNK),
    ("attn_q_norm.weight", F32),
    ("attn_k_norm.weight", F32),
    // The dense first block.
    ("ffn_up.weight", TRUNK),
    ("ffn_down.weight", TRUNK),
    // A routed block: the router, its correction bias, the routed stacks with the per-expert
    // output norm, and the shared expert with its output norm.
    ("ffn_gate_inp.weight", F32),
    ("exp_probs_b.bias", F32),
    ("ffn_up_exps.weight", ROUTED),
    ("ffn_down_exps.weight", ROUTED),
    ("ffn_post_exp_norm.weight", F32),
    ("ffn_up_shexp.weight", TRUNK),
    ("ffn_down_shexp.weight", TRUNK),
    ("ffn_post_shexp_norm.weight", F32),
];

/// The types a tensor of stem `stem` may carry; `None` for a stem no Ergo file holds.
#[must_use]
pub fn allowed_types(stem: &str) -> Option<&'static [GgmlType]> {
    STEM_TYPES
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|&(_, types)| types)
}

/// Whether `word` is the architecture word of an Ergo file.
#[must_use]
pub fn is_arch(word: &str) -> bool {
    word == ARCH
}

#[cfg(test)]
mod tests {
    use super::{ARCH, STEM_TYPES, allowed_types, is_arch};
    use crate::GgmlType::{BF16, F32, IQ1_S, IQ2_XXS, MXFP4, Q3_K, Q8_0};

    /// The ggml-org GGUF's first shard (its header read by HTTP range): every tensor it names
    /// (the stacks and the trunk of blocks 1 to 11) is a stem of the table, in the type it holds.
    /// The stacks carry MXFP4, the two I-quants of the 1.8 bpw set and the Q3_K of its band, in
    /// that order (the list is compared as a slice).
    /// Mutant: a stem misspelled (`attn_q`, `ffn_down_shrexp`), the stacks widened past the four
    /// types (Q4_K), the Q3_K of the band dropped.
    #[test]
    fn the_table_holds_the_ggml_org_file() {
        assert_eq!(ARCH, "ergo");
        assert!(is_arch(ARCH) && !is_arch("Ergo"));
        for stem in ["ffn_down_exps.weight", "ffn_up_exps.weight"] {
            assert_eq!(
                allowed_types(stem),
                Some(&[MXFP4, IQ1_S, IQ2_XXS, Q3_K][..]),
                "{stem}"
            );
        }
        for stem in [
            "token_embd.weight",
            "output.weight",
            "attn_qkv.weight",
            "attn_output.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            assert!(
                allowed_types(stem).is_some_and(|t| t.contains(&BF16) && t.contains(&Q8_0)),
                "{stem}"
            );
        }
        // The vectors the file holds F32, with the stems of the two folded residual gates.
        for stem in [
            "output_norm.weight",
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_resid_scale.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
            "ffn_resid_scale.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_post_exp_norm.weight",
            "ffn_post_shexp_norm.weight",
        ] {
            assert_eq!(allowed_types(stem), Some(&[F32][..]), "{stem}");
        }
        assert_eq!(STEM_TYPES.len(), 23);
        for (i, (stem, _)) in STEM_TYPES.iter().enumerate() {
            assert!(
                STEM_TYPES[..i].iter().all(|(s, _)| s != stem),
                "{stem} is listed twice"
            );
        }
        // The spellings of the checkpoint and of another family's stems are no stem.
        for stem in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "ffn_gate_exps.weight",
            "ffn_gate_shexp.weight",
            "blk.0.attn_qkv.weight",
            "attention.wqkv.weight",
            "",
        ] {
            assert_eq!(allowed_types(stem), None, "{stem:?}");
        }
    }

    /// Every listed type has the kernel of its stem's site on the leg that reads it: the dense gemv
    /// sites of the card table (`GgmlType::card`) for a projection, the row lookup for the token
    /// embedding, the head's launch for `output.weight`.
    ///
    /// A routed stack is read by the host tier, and by the relu² card leg only where it runs the
    /// type (`placement::accepts::ergo_leg_card`: MXFP4, IQ1_S, IQ2_XXS), so the leg every listed
    /// type has is the host tier's dot: a type the CPU matmul takes an activation form for
    /// ([`crate::activation_format`]). A card entry is not asked of it: Q3_K
    /// has none for a routed stack (`Card::down` empty, its card entries are the dense site, the
    /// grouped GEMM and the embedding rows).
    ///
    /// PIN(2026-12-06): the routed stems ask the host tier's form, not `Card::down`. Before, the
    /// three types each held a card down entry and the test asked it of them; the Q3_K band
    /// (`tools/quant-rules/ergo-mixed.rules`) is the first routed type the card does not run, and
    /// the reader must take it while refusing a type no leg runs.
    /// Mutants: a type no leg reads added to a stem (F16 on an attention projection, TQ1_0 on a
    /// routed stack); the routed arm asking `Card::down` again (red on Q3_K).
    #[test]
    fn every_listed_type_has_its_sites_kernel() {
        for (stem, types) in STEM_TYPES {
            if types == &[F32] {
                continue;
            }
            for ty in *types {
                let card = ty.card();
                let (what, runs) = match *stem {
                    "token_embd.weight" => ("embed", card.embed.is_some()),
                    "output.weight" => ("head", card.head.is_some()),
                    "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                        ("host tier", crate::activation_format(*ty).is_ok())
                    }
                    _ => ("dense", card.dense.is_some()),
                };
                assert!(
                    runs,
                    "{stem}: {ty} has no {what} kernel: no card entry, or no activation form"
                );
            }
        }
    }
}
