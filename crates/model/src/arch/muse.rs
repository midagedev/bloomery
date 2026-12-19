//! What the Muse families share: Muse Spark's and Muse Glimmer's attention. Every layer is
//! grouped-query attention of one head width, the key and value widths equal, with a per-head q/k
//! norm and an output gate written by a projection of the layer input; the file's own
//! `attention.sliding_window_pattern` array says, layer by layer, which layers slide: a sliding
//! layer ropes inside its window and a full layer does not rope at all (NoPE, no window). The head
//! scales its logits then softcaps them.
//!
//! The owner of the keys that state this ([`Attention::read`]), of the tensor stems and their dims
//! ([`names`], [`Attention::want`]) and of the layer's description ([`Attention::gqa`],
//! [`Attention::epilogue`]); a family states what it alone has: the rope's pairing and base, whether
//! the heads' outputs are normed before the gate, and the feed-forward block.

use gguf::Split;
use models::{Gqa, LogitEpilogue, OutGate, Rope, RopeMode};

use crate::arch::stems::{self, Stem, join, req};
use crate::arch::{
    check_kv, finite_positive, metadata, optional_usize, per_layer_items, positive, spec_u32,
};
use crate::placement::{PlacementError, Role};

/// The tensor stems both families spell alike, `blk.{l}.{stem}`; each family's `names` re-exports
/// them.
pub(crate) mod names {
    /// The pre-attention norm's gain.
    pub const ATTN_NORM: &str = "attn_norm.weight";
    /// The query projection.
    pub const ATTN_Q: &str = "attn_q.weight";
    /// The key projection.
    pub const ATTN_K: &str = "attn_k.weight";
    /// The value projection.
    pub const ATTN_V: &str = "attn_v.weight";
    /// The per-head RMS gain on the query before the rope: the MetaP scale, which a checkpoint
    /// folder does not store (a constant at conversion).
    pub const ATTN_Q_NORM: &str = "attn_q_norm.weight";
    /// The per-head RMS gain on the key before the rope: ones.
    pub const ATTN_K_NORM: &str = "attn_k_norm.weight";
    /// The attention output gate: a projection of the layer input of its own, the output
    /// multiplied by its sigmoid.
    pub const ATTN_GATE: &str = "attn_gate.weight";
    /// The attention output projection.
    pub const ATTN_OUTPUT: &str = "attn_output.weight";
    /// The pre-FFN norm's gain.
    pub const FFN_NORM: &str = "ffn_norm.weight";
    /// The RMS gain on the FFN sublayer's output, normed before it joins the residual
    /// (llama.cpp's `post_ffw_norm`).
    pub const POST_FFW_NORM: &str = "post_ffw_norm.weight";
}

use names::{ATTN_GATE, ATTN_K, ATTN_K_NORM, ATTN_NORM, ATTN_OUTPUT, ATTN_Q, ATTN_Q_NORM, ATTN_V};

/// The output gate's projection.
const GATE: &[Stem] = &[req(ATTN_GATE, Role::Attention)];

/// A layer's attention tensors, every layer alike: the shared block with per-head query and key
/// norms, and the output gate's projection. A family's own roles hold the rest of the layer.
pub(crate) const ATTENTION: &[Stem] = &join::<8>(&[stems::ATTENTION, GATE]);

/// The `<arch>.` key suffixes [`Attention::read`] reads, for a reader's list of the keys it takes
/// ([`crate::arch::unread_keys_of`]).
pub(crate) const KEYS: &[&str] = &[
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.dimension_count",
    "logit_scale",
    "final_logit_softcapping",
];

/// Whether a layer norms the heads' outputs per head before the output gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadOutputs {
    /// Each head's output is RMS-normed before the gate and the output projection.
    Normed,
    /// The heads' outputs go to the gate as they are.
    Plain,
}

/// The attention facts both families' files state.
#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    /// `attention.head_count`.
    pub n_head: usize,
    /// `attention.head_count_kv`.
    pub n_head_kv: usize,
    /// `attention.key_length`, the value length's too.
    pub head_dim: usize,
    /// `rope.dimension_count`, the head when the file carries no key.
    pub rope_dims: usize,
    /// `attention.sliding_window`.
    pub window: usize,
    /// `attention.sliding_window_pattern`: whether each layer slides.
    pub sliding: Vec<bool>,
    /// `logit_scale`: the factor on the head's logits.
    pub logit_scale: f32,
    /// `final_logit_softcapping`: the tanh softcap's bound.
    pub softcap: f32,
}

impl Attention {
    /// The attention keys of `split`, for a file of `n_layer` layers. A missing key, a key of a
    /// value the model cannot hold (a nonpositive softcap, a value length other than the key
    /// length, a pattern of another length or of no bools, a rope width that is odd or past the
    /// head, key heads that do not divide the query heads) is an error naming the key. The rope
    /// width is the head where the file carries no key (llama-hparams.cpp), recorded in
    /// `defaults` as the default it is.
    pub(crate) fn read(
        split: &Split,
        n_layer: usize,
        defaults: &mut Vec<String>,
    ) -> Result<Attention, PlacementError> {
        let n_head = positive(split, "attention.head_count")?;
        let n_head_kv = positive(split, "attention.head_count_kv")?;
        check_kv(split, n_head, 0, n_head_kv)?;
        let head_dim = positive(split, "attention.key_length")?;
        let value_len = positive(split, "attention.value_length")?;
        if value_len != head_dim {
            return Err(metadata(
                split,
                "attention.value_length",
                format!("is {value_len}, the key length {head_dim}; one width serves q, k and v"),
            ));
        }
        let rope_dims = match optional_usize(split, "rope.dimension_count")? {
            Some(v) => v,
            None => {
                defaults.push(format!(
                    "rope.dimension_count = {head_dim} (the head, llama-hparams.cpp)"
                ));
                head_dim
            }
        };
        if rope_dims > head_dim || rope_dims % 2 != 0 {
            return Err(metadata(
                split,
                "rope.dimension_count",
                format!("is {rope_dims}, for a head of {head_dim}"),
            ));
        }
        Ok(Attention {
            n_head,
            n_head_kv,
            head_dim,
            rope_dims,
            window: positive(split, "attention.sliding_window")?,
            sliding: sliding(split, n_layer)?,
            logit_scale: finite_positive(split, "logit_scale")?,
            softcap: finite_positive(split, "final_logit_softcapping")?,
        })
    }

    /// The dims the keys give the eight attention tensors of a layer, ggml order, for a hidden
    /// width `n_embd`: the same at every layer.
    #[must_use]
    pub(crate) fn want(&self, n_embd: usize) -> Vec<(&'static str, Vec<u64>)> {
        let e = n_embd as u64;
        let d = self.head_dim as u64;
        let q = d * self.n_head as u64;
        let kv = d * self.n_head_kv as u64;
        vec![
            (ATTN_NORM, vec![e]),
            (ATTN_Q, vec![e, q]),
            (ATTN_K, vec![e, kv]),
            (ATTN_V, vec![e, kv]),
            (ATTN_Q_NORM, vec![d]),
            (ATTN_K_NORM, vec![d]),
            (ATTN_GATE, vec![e, q]),
            (ATTN_OUTPUT, vec![q, e]),
        ]
    }

    /// Layer `l`'s attention: the sliding layers rope in `pairing` over `rope_dims` values at
    /// `base` inside the window and the full layers are NoPE with no window; every layer norms q
    /// and k per head and gates its output by a projection of its own; `outputs` is whether the
    /// heads' outputs are normed per head first.
    pub(crate) fn gqa(
        &self,
        l: usize,
        pairing: RopeMode,
        base: f32,
        outputs: HeadOutputs,
    ) -> Result<Gqa, PlacementError> {
        let sliding = self.sliding[l];
        Ok(Gqa {
            heads: spec_u32("attention.head_count", self.n_head)?,
            kv_heads: spec_u32("attention.head_count_kv", self.n_head_kv)?,
            head_dim: spec_u32("attention.key_length", self.head_dim)?,
            value_dim: spec_u32("attention.value_length", self.head_dim)?,
            // Rope is the sliding layers' own: the full layers are NoPE.
            rope: Rope {
                mode: if sliding { pairing } else { RopeMode::None },
                dims: if sliding {
                    spec_u32("rope.dimension_count", self.rope_dims)?
                } else {
                    0
                },
                base: if sliding { base } else { 0.0 },
                yarn: None,
                factors: false,
            },
            qk_norm: true,
            o_norm: outputs == HeadOutputs::Normed,
            out_gate: OutGate::Proj,
            select: None,
            window: sliding.then_some(spec_u32("attention.sliding_window", self.window)?),
            sinks: false,
            value_scale: None,
        })
    }

    /// The head's epilogue: the logits scaled, then softcapped.
    #[must_use]
    pub(crate) fn epilogue(&self) -> LogitEpilogue {
        LogitEpilogue {
            scale: self.logit_scale,
            softcap: self.softcap,
            cut: None,
        }
    }
}

/// `attention.sliding_window_pattern` as one bool per layer. A scalar, a length other than
/// `n_layer` or a value that is no bool is refused by name: the file's own form is the per-layer
/// array, read as the file spells it and never reconstructed from a rule, and its entries decide
/// which layers rope.
fn sliding(split: &Split, n_layer: usize) -> Result<Vec<bool>, PlacementError> {
    let key = "attention.sliding_window_pattern";
    per_layer_items(split, key, n_layer)?
        .iter()
        .enumerate()
        .map(|(l, v)| {
            v.as_bool()
                .ok_or_else(|| metadata(split, key, format!("has no bool at layer {l}")))
        })
        .collect()
}
