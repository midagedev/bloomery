//! Every tensor name a `mistral5` header spells. The model-level names are the common ones and a
//! block's are `blk.{b}.{stem}`, `b` counting blocks (a mixer with its feed-forward block), not
//! the checkpoint's sublayer indices ([`super::spec`]). The next-token block follows the trunk's
//! last block.

use crate::arch::names::blk;

pub use crate::arch::names::{output, output_norm, token_embd};

/// The mixer's input norm: an RMS norm whose weight multiplies as it is (no `1 +`).
pub const ATTN_NORM: &str = "attn_norm.weight";
/// The mixer's reader of the three residual streams: one factor a stream, the logistic of the
/// checkpoint's `read_logit` ([`super::wide::read_factor`]).
pub const ATTN_CONN_READ: &str = "hc_attn_read.weight";
/// The mixer's writer: what a stream takes of the update ([`super::wide::write_factor`]).
pub const ATTN_CONN_WRITE: &str = "hc_attn_write.weight";
/// The mixer's writer's discount: what a stream keeps of itself ([`super::wide::keep_factor`]).
pub const ATTN_CONN_KEEP: &str = "hc_attn_keep.weight";
/// The feed-forward block's input norm.
pub const FFN_NORM: &str = "ffn_norm.weight";
/// The feed-forward block's reader.
pub const FFN_CONN_READ: &str = "hc_ffn_read.weight";
/// The feed-forward block's writer.
pub const FFN_CONN_WRITE: &str = "hc_ffn_write.weight";
/// The feed-forward block's writer's discount.
pub const FFN_CONN_KEEP: &str = "hc_ffn_keep.weight";
/// The head's reader of the streams, before the output norm.
pub const OUTPUT_CONN_READ: &str = "hc_head_read.weight";

/// The delta-product mixer's query projection.
pub const GDP_Q: &str = "gdp_q.weight";
/// The key projection: every Householder step's key.
pub const GDP_K: &str = "gdp_k.weight";
/// The value projection: every step's value.
pub const GDP_V: &str = "gdp_v.weight";
/// The output gate's projection (`z`).
pub const GDP_Z: &str = "gdp_z.weight";
/// The output projection.
pub const GDP_OUT: &str = "gdp_out.weight";
/// The decay logit's projection, one row a head.
pub const GDP_DECAY: &str = "gdp_decay.weight";
/// The beta logit's projection, one row a head and step.
pub const GDP_BETA: &str = "gdp_beta.weight";
/// The depthwise causal convolution taps over the query channels.
pub const GDP_Q_CONV: &str = "gdp_q_conv.weight";
/// The taps over the key channels.
pub const GDP_K_CONV: &str = "gdp_k_conv.weight";
/// The taps over the value channels.
pub const GDP_V_CONV: &str = "gdp_v_conv.weight";
/// The decay's rate, `-exp` of the checkpoint's `A_log`, one a head.
pub const GDP_RATE: &str = "gdp_rate.weight";
/// The decay logit's bias, one a head.
pub const GDP_DT_BIAS: &str = "gdp_dt.bias";
/// The group RMS norm's gain over the gated output.
pub const GDP_OUT_NORM: &str = "gdp_out_norm.weight";

/// The attention mixer's query projection.
pub const ATTN_Q: &str = "attn_q.weight";
/// The key projection (one key head).
pub const ATTN_K: &str = "attn_k.weight";
/// The value projection.
pub const ATTN_V: &str = "attn_v.weight";
/// The output projection.
pub const ATTN_OUTPUT: &str = "attn_output.weight";
/// The indexer's query projection, from the layer-normed input.
pub const INDEXER_Q_B: &str = "indexer_q_b.weight";
/// The indexer's key projection.
pub const INDEXER_K: &str = "indexer_k.weight";
/// The indexer's per-head weights projection.
pub const INDEXER_W: &str = "indexer_w.weight";
/// The LayerNorm of the indexer's input: gain.
pub const INDEXER_Q_NORM: &str = "indexer_q_norm.weight";
/// The LayerNorm of the indexer's input: bias.
pub const INDEXER_Q_NORM_B: &str = "indexer_q_norm.bias";
/// The LayerNorm of the indexer's keys: gain.
pub const INDEXER_K_NORM: &str = "indexer_k_norm.weight";
/// The LayerNorm of the indexer's keys: bias.
pub const INDEXER_K_NORM_B: &str = "indexer_k_norm.bias";

/// The dense feed-forward block's up projection (no gate).
pub const FFN_UP: &str = "ffn_up.weight";
/// The dense block's down projection.
pub const FFN_DOWN: &str = "ffn_down.weight";

/// The routed branch's norm of the block-start row: the shortcut the router and the latent
/// down-projection read.
pub const SHORTCUT_NORM: &str = "shortcut_norm.weight";
/// The shortcut's reader of the streams.
pub const SHORTCUT_CONN_READ: &str = "hc_moe_read.weight";
/// The router: one score an expert, from the shortcut row.
pub const FFN_GATE_INP: &str = "ffn_gate_inp.weight";
/// The selection bias added to the scores for the pick only.
pub const EXP_PROBS_B: &str = "exp_probs_b.bias";
/// The projection of the shortcut row down to the latent the experts read.
pub const FFN_LATENT_DOWN: &str = "ffn_latent_down.weight";
/// The projection of the normed latent sum back up to the hidden row.
pub const FFN_LATENT_UP: &str = "ffn_latent_up.weight";
/// The RMS norm of the experts' weighted latent sum.
pub const FFN_LATENT_NORM: &str = "ffn_latent_norm.weight";
/// The routed experts' up stack (the checkpoint's `w1`); the experts have no gate.
pub const FFN_UP_EXPS: &str = "ffn_up_exps.weight";
/// The routed experts' down stack (`w2`).
pub const FFN_DOWN_EXPS: &str = "ffn_down_exps.weight";
/// The shared expert's up projection, on the block's feed-forward row.
pub const FFN_UP_SHEXP: &str = "ffn_up_shexp.weight";
/// The shared expert's down projection.
pub const FFN_DOWN_SHEXP: &str = "ffn_down_shexp.weight";

/// The next-token block's join of the embedding and the hidden row.
pub const NEXTN_EH_PROJ: &str = "nextn.eh_proj.weight";
/// The norm of the next token's embedding.
pub const NEXTN_ENORM: &str = "nextn.enorm.weight";
/// The norm of the hidden row.
pub const NEXTN_HNORM: &str = "nextn.hnorm.weight";
/// The norm that closes the block, before the shared head.
pub const NEXTN_SHARED_HEAD_NORM: &str = "nextn.shared_head_norm.weight";

/// `blk.{b}.{stem}`.
#[must_use]
pub fn block_tensor(b: usize, stem: &str) -> String {
    blk(b, stem)
}

/// How a connection reader's name ends in a GGUF an earlier `generate_mistral5 --write-split` or
/// `--write-draft` wrote: its values are the checkpoint's logits, where [`ATTN_CONN_READ`] and its like
/// hold the factors.
pub const LOGIT_READ: &str = "_conn_read.weight";

/// [`OUTPUT_CONN_READ`], spelled as the model-level names are.
#[must_use]
pub fn output_conn_read() -> String {
    OUTPUT_CONN_READ.to_string()
}
