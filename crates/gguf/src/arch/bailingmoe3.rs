//! Ling 3.3 Flash's header facts (llama.cpp's `bailingmoe3`): the architecture word, the
//! pre-tokenizer's name and the types each tensor stem may carry.
//!
//! The file is in llama.cpp's form, which `conversion/bailingmoe3.py` writes and
//! `src/models/bailingmoe3.cpp` reads (XylolabsInc/llama.cpp, branch `ling-3.3`, 360f850):
//! - the whole indexer (its projections, its LayerNorm and the pooled compressor's gate and position
//!   table) is F32. It picks the rows a layer attends, and llama.cpp's quantizer leaves it as it is
//!   (`src/llama-quant.cpp`), so another type is a file neither engine's quantizer writes;
//! - the projections, the head and the embedding are BF16 in the converter's file and a K-quant or
//!   Q8_0 in a quantized one; the norms, the biases, the decay's rates and the convolutions are F32;
//! - `attn_k_b`'s rows hold 128 values and `attn_v_b`'s 512: a K-quant's super-block of 256 fits the
//!   second alone.
//!
//! The split this repo's quantizer reads (`bloomery_model_hf::arch::ling33`) holds the checkpoint's FP8
//! matrices as [`GgmlType::FP8_B128`] and its BF16 ones as BF16.
//!
//! A type outside a stem's list is a file this table was not written for, and the reader refuses it by
//! name; a type a later quantization of this family writes is added here with the kernel that reads it.

use crate::GgmlType;

/// `general.architecture` of a Ling 3.3 file. Ling 3.0's files carry the same word with no indexer.
pub const ARCH: &str = "bailingmoe3";

/// `tokenizer.ggml.pre` of a Ling 3.3 file: the pre-tokenizer llama.cpp gives the Bailing family.
pub const PRE: &str = "bailingmoe2";

/// The media placeholders of the checkpoint's vocabulary, the names its config gives ids
/// (`image_token_id`, `video_token_id`, `vision_start_token_id` and their ends). No text holds one.
pub const MEDIA_TOKENS: [&str; 6] = [
    "<|image_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|video_start|>",
    "<|video_end|>",
    "<|video_pad|>",
];

const F32: &[GgmlType] = &[GgmlType::F32];
/// The convolutions' taps and the router: small tables the load reads as f32.
const WIDENED: &[GgmlType] = &[GgmlType::F32, GgmlType::F16, GgmlType::BF16];
/// A projection of one value a head, 64 rows: read as f32, or by a dense site.
const WIDENED_OR_DENSE: &[GgmlType] = &[
    GgmlType::F32,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::Q4_K,
];
/// A projection the dense sites run.
const DENSE: &[GgmlType] = &[
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::Q4_K,
    GgmlType::FP8_B128,
    GgmlType::BF16,
];
/// The per-head up-projection of the keys: 128 values a row, no whole super-block of a K-quant.
const KEY_HEADS: &[GgmlType] = &[GgmlType::Q8_0, GgmlType::BF16];
/// The routed gate and up stacks: the types both legs of a card and host step run, and the
/// checkpoint's own.
const GATE_UP: &[GgmlType] = &[
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q3_K,
    GgmlType::Q1_0,
    GgmlType::IQ1_S,
    GgmlType::IQ1_M,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_XS,
    GgmlType::Q6_K,
    GgmlType::Q8_0,
    GgmlType::FP8_B128,
    GgmlType::BF16,
];

/// Every tensor stem of a Ling 3.3 file (the name past `blk.N.` for a layer's tensor, the whole name
/// for a model-level one) with the types it may carry.
pub const STEM_TYPES: &[(&str, &[GgmlType])] = &[
    ("token_embd.weight", DENSE),
    ("output.weight", DENSE),
    ("output_norm.weight", F32),
    // Every layer's two norms and its mixer's output projection.
    ("attn_norm.weight", F32),
    ("ffn_norm.weight", F32),
    ("attn_output.weight", DENSE),
    // A delta layer: the three inputs with their convolutions, the full-rank decay and gate, the
    // write gate, the decay's rates and shifts, the heads' output norm.
    ("attn_q.weight", DENSE),
    ("attn_k.weight", DENSE),
    ("attn_v.weight", DENSE),
    ("ssm_conv1d_q.weight", WIDENED),
    ("ssm_conv1d_k.weight", WIDENED),
    ("ssm_conv1d_v.weight", WIDENED),
    ("ssm_f_a.weight", DENSE),
    ("ssm_g_a.weight", DENSE),
    ("ssm_beta.weight", WIDENED_OR_DENSE),
    ("ssm_a", F32),
    ("ssm_dt.bias", F32),
    ("ssm_norm.weight", F32),
    // A latent layer: the two latents, the per-head up-projections and the gate of one value a head.
    ("attn_q_a.weight", DENSE),
    ("attn_q_a_norm.weight", F32),
    ("attn_q_b.weight", DENSE),
    ("attn_kv_a_mqa.weight", DENSE),
    ("attn_kv_a_norm.weight", F32),
    ("attn_k_b.weight", KEY_HEADS),
    ("attn_v_b.weight", DENSE),
    ("attn_gate.weight", WIDENED_OR_DENSE),
    // Its indexer.
    ("indexer.attn_q_b.weight", F32),
    ("indexer.attn_k.weight", F32),
    ("indexer.k_norm.weight", F32),
    ("indexer.k_norm.bias", F32),
    ("indexer.proj.weight", F32),
    ("indexer_compressor_gate.weight", F32),
    ("indexer_compressor_ape.weight", F32),
    // The feed-forward block: the dense lead's, or the router, the routed stacks and the shared expert.
    ("ffn_gate.weight", DENSE),
    ("ffn_up.weight", DENSE),
    ("ffn_down.weight", DENSE),
    ("ffn_gate_inp.weight", WIDENED),
    ("exp_probs_b.bias", F32),
    ("ffn_gate_exps.weight", GATE_UP),
    ("ffn_up_exps.weight", GATE_UP),
    ("ffn_down_exps.weight", GATE_UP),
    ("ffn_gate_shexp.weight", DENSE),
    ("ffn_up_shexp.weight", DENSE),
    ("ffn_down_shexp.weight", DENSE),
];

/// The types a tensor of stem `stem` may carry; `None` for a stem no Ling 3.3 file holds.
#[must_use]
pub fn allowed_types(stem: &str) -> Option<&'static [GgmlType]> {
    STEM_TYPES
        .iter()
        .find(|(name, _)| *name == stem)
        .map(|&(_, types)| types)
}
