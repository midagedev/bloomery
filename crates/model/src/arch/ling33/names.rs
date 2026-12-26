//! Every tensor name a Ling 3.3 step reads: all of them spellings a family takes from
//! [`crate::arch::names`] (the delta rule's, the latent layer's, the indexer's, the routed block's).
//! llama.cpp writes the full-rank decay and output gate under the low-rank pairs' first names,
//! [`ssm_f_a`] and [`ssm_g_a`], with no second half beside either.

use crate::arch::names::{INDEXER_K_NORM_B, blk};

pub use crate::arch::names::{
    attn_gate, attn_k, attn_k_b, attn_kv_a_mqa, attn_kv_a_norm, attn_norm, attn_output, attn_q,
    attn_q_a, attn_q_a_norm, attn_q_b, attn_v, attn_v_b, exp_probs_b, ffn_down, ffn_down_exps,
    ffn_down_shexp, ffn_gate, ffn_gate_exps, ffn_gate_inp, ffn_gate_shexp, ffn_norm, ffn_up,
    ffn_up_exps, ffn_up_shexp, indexer_attn_k, indexer_attn_q_b, indexer_compressor_ape,
    indexer_compressor_gate, indexer_k_norm, indexer_proj, output, output_norm, ssm_a, ssm_beta,
    ssm_conv1d, ssm_dt_bias, ssm_f_a, ssm_g_a, ssm_norm, token_embd,
};

/// `blk.{l}.indexer.k_norm.bias` — the bias of the index key's LayerNorm; its gain is
/// [`indexer_k_norm`].
#[must_use]
pub fn indexer_k_norm_bias(l: usize) -> String {
    blk(l, INDEXER_K_NORM_B)
}
