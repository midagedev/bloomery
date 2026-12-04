//! Every tensor name an `ergo` file spells its tensors by: the spellings every family takes from
//! [`crate::arch::names`], and this architecture's own — the attention branch's post norm and
//! residual scale, the feed-forward branch's, the per-expert output norm, the shared expert's
//! output norm and the fused q|k|v stack (llama.cpp `src/llama-arch.cpp`, the `LLM_TENSOR_*`
//! strings `src/models/ergo.cpp` creates the tensors under).
//!
//! A layer spells its q, k and v projections one of two ways (llama.cpp's `create_tensor_qkv`,
//! `src/llama-model.cpp:4229-4242`, which takes either): one fused stack `attn_qkv.weight`, or
//! the three tensors every other family names. The reader takes either and holds the trunk to
//! one of them ([`Qkv`]). Which rows of the fused stack are whose no GGUF key states: the
//! reference's own views do (`build_qkv`, `src/llama-graph.cpp:2092-2122`), and [`QkvRows`] is
//! that layout, for the body that reads the fused stack.

use crate::arch::names::blk;

pub use crate::arch::names::{
    attn_k, attn_k_norm, attn_norm, attn_output, attn_q, attn_q_norm, attn_v, exp_probs_b,
    ffn_down, ffn_down_exps, ffn_down_shexp, ffn_gate_inp, ffn_norm, ffn_up, ffn_up_exps,
    ffn_up_shexp, output, output_norm, token_embd,
};

/// The stem of the fused stack: `attn_qkv.weight`, `[embedding_length, q + k + v]` rows.
pub const ATTENTION_QKV: &str = "attn_qkv.weight";

/// `post_attention_norm.weight`: the attention branch's post norm, its gain carrying the branch
/// gate `σ(w)` folded at conversion.
pub const POST_ATTENTION_NORM: &str = "post_attention_norm.weight";

/// `attn_resid_scale.weight`: the per-channel scale on the stream at the attention join.
pub const ATTENTION_RESID_SCALE: &str = "attn_resid_scale.weight";

/// `post_ffw_norm.weight`: the feed-forward branch's post norm, the gate folded as the
/// attention's.
pub const POST_FFW_NORM: &str = "post_ffw_norm.weight";

/// `ffn_resid_scale.weight`: the per-channel scale on the stream at the feed-forward join.
pub const FFN_RESID_SCALE: &str = "ffn_resid_scale.weight";

/// `ffn_post_exp_norm.weight`: `[embedding_length, expert_count]`, one gain row an expert.
pub const FFN_POST_EXP_NORM: &str = "ffn_post_exp_norm.weight";

/// `ffn_post_shexp_norm.weight`: the shared expert's output-norm gain.
pub const FFN_POST_SHEXP_NORM: &str = "ffn_post_shexp_norm.weight";

/// `blk.{l}.attn_qkv.weight`: layer `l`'s fused q|k|v stack.
#[must_use]
pub fn attn_qkv(l: usize) -> String {
    blk(l, ATTENTION_QKV)
}

/// `blk.{l}.post_attention_norm.weight`.
#[must_use]
pub fn post_attention_norm(l: usize) -> String {
    blk(l, POST_ATTENTION_NORM)
}

/// `blk.{l}.attn_resid_scale.weight`.
#[must_use]
pub fn attn_resid_scale(l: usize) -> String {
    blk(l, ATTENTION_RESID_SCALE)
}

/// `blk.{l}.post_ffw_norm.weight`.
#[must_use]
pub fn post_ffw_norm(l: usize) -> String {
    blk(l, POST_FFW_NORM)
}

/// `blk.{l}.ffn_resid_scale.weight`.
#[must_use]
pub fn ffn_resid_scale(l: usize) -> String {
    blk(l, FFN_RESID_SCALE)
}

/// `blk.{l}.ffn_post_exp_norm.weight`.
#[must_use]
pub fn ffn_post_exp_norm(l: usize) -> String {
    blk(l, FFN_POST_EXP_NORM)
}

/// `blk.{l}.ffn_post_shexp_norm.weight`.
#[must_use]
pub fn ffn_post_shexp_norm(l: usize) -> String {
    blk(l, FFN_POST_SHEXP_NORM)
}

/// How a layer spells its q, k and v projections (llama.cpp's `create_tensor_qkv` takes either).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qkv {
    /// One fused stack, `attn_qkv.weight`: the query rows, then the key rows, then the value
    /// rows ([`QkvRows`]).
    Fused,
    /// Three tensors: `attn_q.weight`, `attn_k.weight` and `attn_v.weight`.
    Split,
}

impl Qkv {
    /// The spelling as a `defaults` line names it.
    pub(crate) const fn what(self) -> &'static str {
        match self {
            Qkv::Fused => "fused (attn_qkv.weight: the q rows, then the k rows, then the v rows)",
            Qkv::Split => "split (attn_q.weight, attn_k.weight, attn_v.weight)",
        }
    }
}

/// The rows of a layer's q, k and v projections by the head keys, and for the fused spelling
/// where each part starts: `build_qkv`'s views of the one projection (llama.cpp
/// `src/llama-graph.cpp:2092-2122`) — the query at row 0, the key at `query`, the value at
/// `query + key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvRows {
    /// `attention.head_count * attention.key_length` rows.
    pub query: u64,
    /// `attention.head_count_kv * attention.key_length` rows.
    pub key: u64,
    /// `attention.head_count_kv * attention.value_length` rows.
    pub value: u64,
}

impl QkvRows {
    /// The first row of the key part, and of the value part.
    #[must_use]
    pub const fn offsets(self) -> (u64, u64) {
        (self.query, self.query + self.key)
    }

    /// The fused stack's rows: the three widths summed.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.query + self.key + self.value
    }
}

#[cfg(test)]
mod tests {
    use super::{ATTENTION_QKV, Qkv, QkvRows};

    /// The fused stack has the 10,240 rows of the ggml-org file in the reference's order: q at 0,
    /// k at 8,192, v at 9,216, the stack 10,240 rows. Mutants: the key part starting at the value's
    /// offset; a total that leaves the value rows out.
    #[test]
    fn the_fused_stack_s_rows_are_the_references_views() {
        assert_eq!(ATTENTION_QKV, "attn_qkv.weight");
        assert_ne!(Qkv::Fused, Qkv::Split);
        let rows = QkvRows {
            query: 64 * 128,
            key: 8 * 128,
            value: 8 * 128,
        };
        assert_eq!(rows.offsets(), (8192, 9216));
        assert_eq!(rows.total(), 10_240);
    }
}
