//! Every tensor name a `muse-glimmer` file spells. The model-level names are the common ones and
//! the attention's stems are the Muse families' ([`crate::arch::muse::names`]); a layer's names
//! are `blk.{l}.{stem}`.

pub use crate::arch::muse::names::{
    ATTN_GATE, ATTN_K, ATTN_K_NORM, ATTN_NORM, ATTN_OUTPUT, ATTN_Q, ATTN_Q_NORM, ATTN_V, FFN_NORM,
    POST_FFW_NORM,
};
pub use crate::arch::names::{blk, output, output_norm, token_embd};

/// The RMS gain on the attention sublayer's output, normed before it joins the residual
/// (llama.cpp's `attn_post_norm`).
pub const POST_ATTN_NORM: &str = "post_attention_norm.weight";
/// The SwiGLU block's gate projection.
pub const FFN_GATE: &str = "ffn_gate.weight";
/// The SwiGLU block's up projection.
pub const FFN_UP: &str = "ffn_up.weight";
/// The SwiGLU block's down projection.
pub const FFN_DOWN: &str = "ffn_down.weight";
