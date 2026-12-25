//! Every tensor name a GLM-5.4 file spells: llama.cpp's `glm-dsa` stems, `blk.{l}.{stem}` over the stored layers, and the
//! loop region's two damp gates at the model level, the one name the two dialects ([`Dialect`]) spell apart.

use super::hparams::Dialect;

pub use crate::arch::names::{INDEXER_K_NORM_B, output, output_norm, token_embd};

/// The pre-attention norm's gain.
pub const ATTN_NORM: &str = "attn_norm.weight";
/// The query latent's down-projection.
pub const ATTN_Q_A: &str = "attn_q_a.weight";
/// The RMS gain on the query latent.
pub const ATTN_Q_A_NORM: &str = "attn_q_a_norm.weight";
/// The query latent's up-projection to every head's unrotated and roped values.
pub const ATTN_Q_B: &str = "attn_q_b.weight";
/// The cached latent's down-projection, the rope part in its tail.
pub const ATTN_KV_A_MQA: &str = "attn_kv_a_mqa.weight";
/// The RMS gain on the cached latent.
pub const ATTN_KV_A_NORM: &str = "attn_kv_a_norm.weight";
/// The per-head up-projection of the latent to unrotated key values, transposed: the query is absorbed against it.
pub const ATTN_K_B: &str = "attn_k_b.weight";
/// The per-head up-projection of the latent to values.
pub const ATTN_V_B: &str = "attn_v_b.weight";
/// The attention output projection.
pub const ATTN_OUTPUT: &str = "attn_output.weight";
/// The indexer's query projection, from the query latent.
pub const INDEXER_ATTN_Q_B: &str = "indexer.attn_q_b.weight";
/// The index key projection, from the layer's normed input.
pub const INDEXER_ATTN_K: &str = "indexer.attn_k.weight";
/// The LayerNorm gain on the projected key.
pub const INDEXER_K_NORM_W: &str = "indexer.k_norm.weight";
/// The index heads' weights, one a head.
pub const INDEXER_PROJ: &str = "indexer.proj.weight";
/// The pre-FFN norm's gain.
pub const FFN_NORM: &str = "ffn_norm.weight";
/// A dense layer's gate, up and down projections.
pub const FFN_GATE: &str = "ffn_gate.weight";
pub const FFN_UP: &str = "ffn_up.weight";
pub const FFN_DOWN: &str = "ffn_down.weight";
/// The router: one score an expert.
pub const FFN_GATE_INP: &str = "ffn_gate_inp.weight";
/// The router's selection bias.
pub const EXP_PROBS_B: &str = "exp_probs_b.bias";
/// The routed experts' stacks.
pub const FFN_GATE_EXPS: &str = "ffn_gate_exps.weight";
pub const FFN_UP_EXPS: &str = "ffn_up_exps.weight";
pub const FFN_DOWN_EXPS: &str = "ffn_down_exps.weight";
/// The shared expert's projections.
pub const FFN_GATE_SHEXP: &str = "ffn_gate_shexp.weight";
pub const FFN_UP_SHEXP: &str = "ffn_up_shexp.weight";
pub const FFN_DOWN_SHEXP: &str = "ffn_down_shexp.weight";
/// The next-token layer's own tensors beside a layer's.
pub const NEXTN_EH_PROJ: &str = "nextn.eh_proj.weight";
pub const NEXTN_ENORM: &str = "nextn.enorm.weight";
pub const NEXTN_HNORM: &str = "nextn.hnorm.weight";
pub const NEXTN_SHARED_HEAD_NORM: &str = "nextn.shared_head_norm.weight";

/// The damp gate of walk `cycle` over the loop region: one row over the hidden width.
#[must_use]
pub fn loop_gate(dialect: Dialect, cycle: usize) -> String {
    format!("{}.weight", gate_stem(dialect, cycle))
}

/// The damp gate's bias, one value.
#[must_use]
pub fn loop_gate_bias(dialect: Dialect, cycle: usize) -> String {
    format!("{}.bias", gate_stem(dialect, cycle))
}

fn gate_stem(dialect: Dialect, cycle: usize) -> String {
    match dialect {
        Dialect::Bloomery => format!("loop_gate.{cycle}"),
        Dialect::LlamaCpp => format!("loop_gate_{cycle}"),
    }
}
