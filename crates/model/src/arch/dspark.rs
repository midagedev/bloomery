//! `dspark` — the DSpark draft of DeepSeek-V4.1-Flash, the file whose
//! architecture string is `dflash`: three V4.1-shaped blocks (window-only
//! attention, hyper-connections, a routed MoE with MXFP4 experts and a shared
//! expert) behind `fc`, which projects the target's hidden states at
//! `target_layers`, and a head of its own norm plus the Markov correction
//! (`markov_w1`/`markov_w2`) and a confidence projection (`conf_proj`). The
//! token embedding and the output projection are the target's and are not in
//! this file.
//!
//! This module reads the file and does not run it: [`DraftHparams::read`]
//! takes every key with no defaults, [`names`] owns the draft's tensor names,
//! [`tensors`] states the shape and type of every tensor the draft reads, and
//! [`inventory`] checks the file against that statement and counts its bytes
//! by group, next to the two tensors borrowed from the target, and
//! [`card_bytes`] states what the draft takes on its card before any load.
//!
//! Two keys the file carries are not read. The rope keys of YaRN
//! (`rope.scaling.*`) and `attention.compress_rope_freq_base`: every block's
//! `compress_ratios` entry is 0, and a window-only layer rotates with plain
//! rope at `rope.freq_base` (the reference `model.py` and ik both ignore the
//! scaling on such a layer). And the indexer keys (`attention.indexer.*`): no
//! block carries an indexer.

use std::num::NonZeroU64;

use gguf::{GgmlType, Split, Value};
use runtime::dspark::{Context, DraftVocab, DsparkShape, HeadKind, HeadMatrix};

use super::deepseek41::hparams::HyperConnections;
use super::{meta_arr, meta_f32, meta_u64, meta_usize, metadata, n_vocab, optional_usize};
use crate::placement::kernels::{self, HeadEntry};
use crate::placement::{CardFormat, PlacementError};

/// ik's `LLM_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS` (llama-hparams.h:18).
const IK_SQRT_SOFTPLUS: u64 = 4;

/// The id of the mask token the draft fills a block's unknown positions with.
pub const MASK_TOKEN: &str = "tokenizer.ggml.mask_token_id";

/// The hyperparameters of the draft file.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftHparams {
    /// `block_count` — the draft's layers.
    pub n_layer: usize,
    /// `embedding_length` — one hyper-connection stream's width, the target's too.
    pub n_embd: usize,
    /// `attention.head_count`.
    pub n_head: usize,
    /// `attention.head_count_kv`.
    pub n_head_kv: usize,
    /// `attention.key_length`, which `attention.value_length` equals.
    pub head_dim: usize,
    /// `attention.q_lora_rank`.
    pub q_lora_rank: usize,
    /// `attention.output_group_count`.
    pub o_groups: usize,
    /// `attention.output_lora_rank`.
    pub o_lora_rank: usize,
    /// `rope.dimension_count` — the rotated tail of each head.
    pub rope_dims: usize,
    /// `rope.freq_base` — plain rope, no scaling (see the module comment).
    pub rope_base: f32,
    /// `attention.sliding_window` — the past positions a block row attends.
    pub window: usize,
    /// `attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,
    /// `vocab_size`, else the length of `tokenizer.ggml.tokens`.
    pub n_vocab: usize,
    /// `context_length`.
    pub n_ctx_train: usize,
    /// The hyper-connections, read as V4.1 reads them.
    pub hc: HyperConnections,
    /// The router and the experts.
    pub experts: DraftExperts,
    /// `swiglu_clamp_exp`, one per layer.
    pub swiglu_limit: Vec<f32>,
    /// `swiglu_clamp_shexp`, one per layer.
    pub swiglu_limit_shared: Vec<f32>,
    /// `block_size` — the tokens one draft pass proposes a block of.
    pub block_size: usize,
    /// `target_layers` — the target layers whose hidden states `fc` reads, in
    /// the order their rows are concatenated.
    pub target_layers: Vec<usize>,
    /// `tokenizer.ggml.mask_token_id`.
    pub mask_token: u32,
    /// The Markov correction's rank: `markov_w1`'s row length. No key carries it.
    pub markov_rank: usize,
}

/// The draft's mixture of experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftExperts {
    /// `expert_count`.
    pub n_expert: usize,
    /// `expert_used_count`.
    pub n_used: usize,
    /// `expert_shared_count`.
    pub n_shared: usize,
    /// `expert_feed_forward_length`.
    pub ff: usize,
    /// `expert_weights_scale`.
    pub routed_scale: f32,
    /// `expert_weights_norm`.
    pub weights_norm: bool,
}

impl DraftHparams {
    /// Every hyperparameter from `split`'s header. A missing or malformed key,
    /// a file of another architecture, or a value the draft's graph does not
    /// have (a compressed layer, a hash-routed layer, a gating other than
    /// sqrt-softplus) is an error naming the key.
    pub fn read(split: &Split) -> Result<DraftHparams, PlacementError> {
        if !super::is_dflash(split) {
            return Err(PlacementError::Metadata {
                key: "architecture".to_string(),
                detail: format!("is {:?}, not {:?}", split.architecture(), super::DFLASH),
            });
        }
        if super::dflash2::is_dflash2(split) {
            return Err(PlacementError::Metadata {
                key: "architecture".to_string(),
                detail: "is a DFlash2 draft (selector head), read by arch::dflash2".to_string(),
            });
        }
        let n_layer = meta_usize(split, "block_count")?;
        let head_dim = meta_usize(split, "attention.key_length")?;
        let value_length = meta_usize(split, "attention.value_length")?;
        if value_length != head_dim {
            let detail = format!("is {value_length}, the key length is {head_dim}");
            return Err(metadata(split, "attention.value_length", detail));
        }
        let rope_dims = meta_usize(split, "rope.dimension_count")?;
        if rope_dims > head_dim {
            let detail = format!("is {rope_dims}, more than a head's {head_dim}");
            return Err(metadata(split, "rope.dimension_count", detail));
        }
        window_only(split, n_layer)?;
        // A converter states the key only for a file that has such layers.
        let hash = optional_usize(split, "hash_layer_count")?.unwrap_or(0);
        if hash != 0 {
            let detail = format!("is {hash}; the draft routes every layer by its scores");
            return Err(metadata(split, "hash_layer_count", detail));
        }
        let block_size = meta_usize(split, "block_size")?;
        if block_size == 0 {
            return Err(metadata(split, "block_size", "is 0"));
        }
        Ok(DraftHparams {
            n_layer,
            n_embd: meta_usize(split, "embedding_length")?,
            n_head: meta_usize(split, "attention.head_count")?,
            n_head_kv: meta_usize(split, "attention.head_count_kv")?,
            head_dim,
            q_lora_rank: meta_usize(split, "attention.q_lora_rank")?,
            o_groups: meta_usize(split, "attention.output_group_count")?,
            o_lora_rank: meta_usize(split, "attention.output_lora_rank")?,
            rope_dims,
            rope_base: meta_f32(split, "rope.freq_base")?,
            window: meta_usize(split, "attention.sliding_window")?,
            rms_eps: meta_f32(split, "attention.layer_norm_rms_epsilon")?,
            n_vocab: n_vocab(split)?,
            n_ctx_train: meta_usize(split, "context_length")?,
            hc: HyperConnections {
                streams: meta_usize(split, "hyper_connection.count")?,
                sinkhorn_iters: meta_usize(split, "hyper_connection.sinkhorn_iterations")?,
                eps: meta_f32(split, "hyper_connection.epsilon")?,
            },
            experts: DraftExperts::read(split)?,
            swiglu_limit: per_layer_f32(split, "swiglu_clamp_exp", n_layer)?,
            swiglu_limit_shared: per_layer_f32(split, "swiglu_clamp_shexp", n_layer)?,
            block_size,
            target_layers: target_layers(split)?,
            mask_token: mask_token(split)?,
            markov_rank: markov_rank(split)?,
        })
    }

    /// The width of one hyper-connection mix vector: `streams` pre weights,
    /// `streams` post weights and the `streams²` combine matrix.
    pub fn hc_mix(&self) -> usize {
        (2 + self.hc.streams) * self.hc.streams
    }
}

/// The draft file's geometry as the common DSpark owner reads it. V4.1's
/// target taps are the rows entering each `target_layers` entry (the mean of
/// the four hyper-connection streams the layer before leaves), so its taps are
/// the file's list as it stands. The block is `[id_last, mask × (w − 1)]`
/// and row 0's output drafts id 0, so `w` ids take `w` rows
/// (`row0_drafts`). The head scores the target's own ids; the file carries
/// `conf_proj` among its required tensors. Pass the result to
/// `DsparkShape::check` before use.
#[must_use]
pub fn shape(hp: &DraftHparams) -> DsparkShape {
    DsparkShape {
        block: hp.block_size,
        row0_drafts: true,
        taps: hp.target_layers.clone(),
        hidden: hp.n_embd,
        context: Context::Fc,
        vocab: DraftVocab::Full { n: hp.n_vocab },
        mask_id: hp.mask_token,
        window: Some(hp.window),
        head: HeadKind::Markov {
            rank: hp.markov_rank,
            confidence: true,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{DraftExperts, DraftHparams, shape};
    use crate::arch::deepseek41::hparams::HyperConnections;
    use runtime::dspark::{DraftVocab, HeadKind};

    /// A draft file's hyperparameters with the geometry the shape reads.
    fn hparams() -> DraftHparams {
        DraftHparams {
            n_layer: 3,
            n_embd: 4096,
            n_head: 64,
            n_head_kv: 1,
            head_dim: 512,
            q_lora_rank: 1024,
            o_groups: 8,
            o_lora_rank: 1024,
            rope_dims: 64,
            rope_base: 10000.0,
            window: 128,
            rms_eps: 1e-6,
            n_vocab: 129_280,
            n_ctx_train: 4096,
            hc: HyperConnections {
                streams: 4,
                sinkhorn_iters: 20,
                eps: 1e-6,
            },
            experts: DraftExperts {
                n_expert: 128,
                n_used: 3,
                n_shared: 1,
                ff: 2048,
                routed_scale: 1.5,
                weights_norm: true,
            },
            swiglu_limit: vec![10.0; 3],
            swiglu_limit_shared: vec![10.0; 3],
            block_size: 5,
            target_layers: vec![2, 20, 38],
            mask_token: 128_799,
            markov_rank: 256,
        }
    }

    /// Each shape field is the file's value, the taps unconverted, and the
    /// result passes its own check; a V4.1 pair pass holds one id.
    #[test]
    fn the_shape_is_the_files_geometry() {
        let hp = hparams();
        let s = shape(&hp);
        assert_eq!(s.block, 5);
        assert!(s.row0_drafts);
        assert_eq!(s.ids_per_block(), 5);
        assert_eq!(s.rows(3), 3);
        assert_eq!(s.taps, [2, 20, 38]);
        assert_eq!(s.hidden, 4096);
        assert_eq!(s.vocab, DraftVocab::Full { n: 129_280 });
        assert_eq!(s.mask_id, 128_799);
        assert_eq!(s.window, Some(128));
        assert_eq!(
            s.head,
            HeadKind::Markov {
                rank: 256,
                confidence: true
            }
        );
        assert_eq!(s.check(), Ok(()));
        assert_eq!(s.width(2), 1);
    }
}

impl DraftExperts {
    fn read(split: &Split) -> Result<DraftExperts, PlacementError> {
        let gating = meta_u64(split, "expert_gating_func")?;
        if gating != IK_SQRT_SOFTPLUS {
            let detail = format!("is {gating}; the draft's router scores with sqrt-softplus");
            return Err(metadata(split, "expert_gating_func", detail));
        }
        let n_expert = meta_usize(split, "expert_count")?;
        let n_used = meta_usize(split, "expert_used_count")?;
        if n_used == 0 || n_used > n_expert {
            let detail = format!("is {n_used}, of {n_expert} experts");
            return Err(metadata(split, "expert_used_count", detail));
        }
        let key = "expert_weights_norm";
        let weights_norm = split
            .value(&split.arch_key(key))
            .and_then(Value::as_bool)
            .ok_or_else(|| metadata(split, key, "is absent or not a bool"))?;
        Ok(DraftExperts {
            n_expert,
            n_used,
            n_shared: meta_usize(split, "expert_shared_count")?,
            ff: meta_usize(split, "expert_feed_forward_length")?,
            routed_scale: meta_f32(split, "expert_weights_scale")?,
            weights_norm,
        })
    }
}

/// The draft's tensor names. The per-block names are V4.1's, the same
/// strings; the model-level ones below are the draft's own.
pub mod names {
    pub use crate::arch::deepseek41::names::{
        attn_kv, attn_kv_a_norm, attn_norm, attn_output_a, attn_output_b, attn_q_a, attn_q_a_norm,
        attn_q_b, attn_sinks, exp_probs_b, ffn_down_exps, ffn_down_shexp, ffn_gate_exps,
        ffn_gate_inp, ffn_gate_shexp, ffn_norm, ffn_up_exps, ffn_up_shexp, hc_attn_base,
        hc_attn_fn, hc_attn_scale, hc_ffn_base, hc_ffn_fn, hc_ffn_scale, output_norm,
    };

    /// `fc.weight` — the projection of the concatenated target hidden states
    /// to one stream's width.
    pub fn fc() -> String {
        "fc.weight".to_string()
    }

    /// `enc.output_norm.weight` — the RMS gain on `fc`'s output.
    pub fn enc_output_norm() -> String {
        "enc.output_norm.weight".to_string()
    }

    /// `markov_w1.weight` — one rank-sized row per token: the previous token's
    /// Markov embedding.
    pub fn markov_w1() -> String {
        "markov_w1.weight".to_string()
    }

    /// `markov_w2.weight` — the projection of that embedding to the vocabulary,
    /// added to the logits.
    pub fn markov_w2() -> String {
        "markov_w2.weight".to_string()
    }

    /// `conf_proj.weight` — the confidence score from the folded hidden state
    /// and the Markov embedding.
    pub fn conf_proj() -> String {
        "conf_proj.weight".to_string()
    }
}

/// What a draft tensor is for; the groups of the byte table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    /// A block's attention: norms, projections, sinks.
    Attention,
    /// A block's hyper-connection mixes.
    HyperConnection,
    /// A block's router: the gate and the selection bias.
    Router,
    /// A block's FFN norm and shared expert.
    SharedExpert,
    /// A block's routed experts.
    RoutedExperts,
    /// `fc` and its norm.
    Fc,
    /// The Markov correction.
    Markov,
    /// The confidence projection.
    Confidence,
    /// The draft's own final norm.
    OutputNorm,
}

/// A tensor the draft reads: its name, block, group, shape in ggml's `ne`
/// order, and the type this port reads it in.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftTensor {
    pub name: String,
    pub block: Option<usize>,
    pub group: Group,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
}

/// Every tensor of the draft, block by block and then the model-level ones,
/// with the shapes `hp` implies.
pub fn tensors(hp: &DraftHparams) -> Vec<DraftTensor> {
    let u = |v: usize| v as u64;
    let (embd, ff) = (u(hp.n_embd), u(hp.experts.ff));
    let q_lora = u(hp.q_lora_rank);
    let latent = u(hp.head_dim);
    let heads_latent = u(hp.n_head) * latent;
    let groups_out = u(hp.o_groups) * u(hp.o_lora_rank);
    let hc_in = u(hp.hc.streams) * embd;
    let mix = u(hp.hc_mix());
    let n_expert = u(hp.experts.n_expert);
    let shared_ff = ff * u(hp.experts.n_shared);
    let mut out = Vec::new();
    for b in 0..hp.n_layer {
        let mut t = |name: String, group: Group, dims: &[u64], ty: GgmlType| {
            out.push(DraftTensor {
                name,
                block: Some(b),
                group,
                dims: dims.to_vec(),
                ty,
            });
        };
        use GgmlType::{BF16, F32, MXFP4, Q8_0};
        use Group::{Attention, HyperConnection, RoutedExperts, Router, SharedExpert};
        t(names::attn_norm(b), Attention, &[embd], F32);
        t(names::attn_q_a(b), Attention, &[embd, q_lora], Q8_0);
        t(names::attn_q_a_norm(b), Attention, &[q_lora], F32);
        t(names::attn_q_b(b), Attention, &[q_lora, heads_latent], Q8_0);
        t(
            names::attn_kv(b),
            Attention,
            &[embd, u(hp.n_head_kv) * latent],
            Q8_0,
        );
        t(names::attn_kv_a_norm(b), Attention, &[latent], F32);
        t(names::attn_sinks(b), Attention, &[u(hp.n_head)], F32);
        let group_in = heads_latent / u(hp.o_groups);
        t(
            names::attn_output_a(b),
            Attention,
            &[group_in, groups_out],
            Q8_0,
        );
        t(
            names::attn_output_b(b),
            Attention,
            &[groups_out, embd],
            Q8_0,
        );
        t(names::hc_attn_fn(b), HyperConnection, &[hc_in, mix], F32);
        t(names::hc_attn_base(b), HyperConnection, &[mix], F32);
        t(names::hc_attn_scale(b), HyperConnection, &[3], F32);
        t(names::hc_ffn_fn(b), HyperConnection, &[hc_in, mix], F32);
        t(names::hc_ffn_base(b), HyperConnection, &[mix], F32);
        t(names::hc_ffn_scale(b), HyperConnection, &[3], F32);
        t(names::ffn_gate_inp(b), Router, &[embd, n_expert], BF16);
        t(names::exp_probs_b(b), Router, &[n_expert], F32);
        t(names::ffn_norm(b), SharedExpert, &[embd], F32);
        t(
            names::ffn_gate_shexp(b),
            SharedExpert,
            &[embd, shared_ff],
            Q8_0,
        );
        t(
            names::ffn_up_shexp(b),
            SharedExpert,
            &[embd, shared_ff],
            Q8_0,
        );
        t(
            names::ffn_down_shexp(b),
            SharedExpert,
            &[shared_ff, embd],
            Q8_0,
        );
        t(
            names::ffn_gate_exps(b),
            RoutedExperts,
            &[embd, ff, n_expert],
            MXFP4,
        );
        t(
            names::ffn_up_exps(b),
            RoutedExperts,
            &[embd, ff, n_expert],
            MXFP4,
        );
        t(
            names::ffn_down_exps(b),
            RoutedExperts,
            &[ff, embd, n_expert],
            MXFP4,
        );
    }
    let mut t = |name: String, group: Group, dims: &[u64], ty: GgmlType| {
        out.push(DraftTensor {
            name,
            block: None,
            group,
            dims: dims.to_vec(),
            ty,
        });
    };
    let features = u(hp.target_layers.len()) * embd;
    let rank = u(hp.markov_rank);
    let vocab = u(hp.n_vocab);
    t(names::fc(), Group::Fc, &[features, embd], GgmlType::Q8_0);
    t(names::enc_output_norm(), Group::Fc, &[embd], GgmlType::F32);
    t(
        names::markov_w1(),
        Group::Markov,
        &[rank, vocab],
        GgmlType::BF16,
    );
    t(
        names::markov_w2(),
        Group::Markov,
        &[rank, vocab],
        GgmlType::BF16,
    );
    t(
        names::conf_proj(),
        Group::Confidence,
        &[embd + rank, 1],
        GgmlType::BF16,
    );
    t(
        names::output_norm(),
        Group::OutputNorm,
        &[embd],
        GgmlType::F32,
    );
    out
}

/// The card format the draft loads `t` in: the Markov weights as the
/// file's bf16 words ([`CardFormat::Bf16Raw`] — the Markov kernel widens them
/// on the card), every other type by the GPU loader's rule
/// ([`CardFormat::of`]: the router's bf16 gate widened to f32 at load).
/// `None` for MXFP4, whose stacks load in `bloomery_gpu::mxfp4`'s two-plane
/// layout at the file's bytes, and for a type with no card format.
#[must_use]
pub fn card_format(t: &DraftTensor) -> Option<CardFormat> {
    match (t.group, t.ty) {
        (Group::Markov, GgmlType::BF16) => Some(CardFormat::Bf16Raw),
        (_, ty) => CardFormat::of(ty),
    }
}

/// The card format the draft loads `t` in from a file that stores it as `ty`: [`card_format`]'s for
/// the type [`tensors`] states, and for the two types a converter that keeps the checkpoint's dense
/// weights writes instead, the layout the same kernel reads. A bf16 matrix stated as Q8_0 is
/// requantized into the Q8_0 planes at load; the router's gate and the confidence projection, which
/// the card holds as f32, come from f32 as from bf16. `None` for a type the draft does not take
/// ([`takes`]) and for a stated type with no card format.
#[must_use]
pub fn file_card_format(t: &DraftTensor, ty: GgmlType) -> Option<CardFormat> {
    match (t.ty, ty) {
        (stated, ty) if stated == ty => card_format(t),
        (GgmlType::Q8_0, GgmlType::BF16) => Some(CardFormat::Q8_0Planes),
        (GgmlType::BF16, GgmlType::F32) if card_format(t) == Some(CardFormat::Bf16AsF32) => {
            Some(CardFormat::F32)
        }
        _ => None,
    }
}

/// Whether the draft reads `t` from a file that stores it as `ty`: the type [`tensors`] states, or
/// one [`file_card_format`] gives a layout.
#[must_use]
pub fn takes(t: &DraftTensor, ty: GgmlType) -> bool {
    ty == t.ty || file_card_format(t, ty).is_some()
}

/// Whether the GPU loader uploads `t` ([`card_format`] is its own rule's format for the stated
/// type), not the draft's own upload.
#[must_use]
pub fn by_loader(t: &DraftTensor) -> bool {
    card_format(t).is_some_and(|f| CardFormat::of(t.ty) == Some(f))
}

/// Where the draft's head reads the target's `output.weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadAt {
    /// Where the target holds it: the draft stands on that card, and none of the matrix's bytes are
    /// the draft's.
    Target,
    /// In a copy of its own: the draft stands on another card.
    Own,
}

/// How the draft uses a tensor of the target's file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Borrow {
    /// Rows are read per step (the block's token ids); the mask token's row alone is resident.
    RowSource,
    /// Copied whole to the draft's card at load ([`HeadAt::Own`]).
    Copied,
    /// Read where the target holds it on the draft's card ([`HeadAt::Target`]); nothing is resident.
    InPlace,
}

/// A target tensor the draft borrows.
#[derive(Clone, Debug, PartialEq)]
pub struct Borrowed {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub bytes: u64,
    pub borrow: Borrow,
}

impl Borrowed {
    /// The buffers the draft's card holds of this tensor, in bytes: a copied tensor's by the
    /// loader's rule, a row source's one resident row (the mask token's) as the file's bytes in
    /// whole words, none of a tensor read in place. A type or width without them is refused by name.
    pub fn card_buffers(&self) -> Result<Vec<u64>, PlacementError> {
        match self.borrow {
            Borrow::InPlace => Ok(Vec::new()),
            Borrow::Copied => format_buffers(
                &self.name,
                CardFormat::of(self.ty),
                self.ty,
                &self.dims,
                self.dims.iter().skip(1).product(),
            ),
            Borrow::RowSource => {
                let k = self.dims.first().copied().unwrap_or(0);
                let row = match (self.ty.type_size(), self.ty.blck_size()) {
                    (Some(size), Some(blck)) if k > 0 && k.is_multiple_of(blck) => k / blck * size,
                    _ => {
                        return Err(PlacementError::Tensor {
                            name: self.name.clone(),
                            detail: format!("a row of {k} {} values has no file bytes", self.ty),
                        });
                    }
                };
                Ok(vec![row.next_multiple_of(4)])
            }
        }
    }
}

/// One tensor the draft reads, against what the file holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub want: DraftTensor,
    /// The file's dims, type and bytes; `None` when the file lacks the name.
    pub found: Option<(Vec<u64>, GgmlType, u64)>,
}

impl Row {
    /// The file holds the tensor with the stated shape, in a type the draft reads it from
    /// ([`takes`]).
    pub fn holds(&self) -> bool {
        self.found
            .as_ref()
            .is_some_and(|(d, ty, _)| *d == self.want.dims && takes(&self.want, *ty))
    }

    /// Its bytes on the draft's card, in [`card_format`]'s format: the
    /// Markov weights at the file's bf16 size, the router gate widened to
    /// f32, a Q8_0 matrix at its planes' size whichever type the file has, the
    /// rest at the file's size; MXFP4 counts at its file bytes, which
    /// its two-plane card layout keeps. `None` when the file does not hold the
    /// tensor as stated.
    pub fn card_bytes(&self) -> Option<u64> {
        if !self.holds() {
            return None;
        }
        let (dims, ty, bytes) = self.found.as_ref()?;
        match file_card_format(&self.want, *ty) {
            None if *ty == GgmlType::MXFP4 => Some(*bytes),
            None => None,
            Some(f) => f.resident_bytes(*ty, dims[0], dims[1..].iter().product()),
        }
    }
}

/// The draft file against [`tensors`], and the target tensors it borrows.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftInventory {
    /// One row per tensor the draft reads, in [`tensors`]' order.
    pub rows: Vec<Row>,
    /// Tensors in the file that no row names.
    pub unread: Vec<String>,
    /// `token_embd` (row source) and `output` (copied, or read in place) from the target.
    pub borrowed: Vec<Borrowed>,
}

impl DraftInventory {
    /// The first disagreement between the file and [`tensors`]: an absent or
    /// misshapen tensor, or one the draft does not read.
    pub fn check(&self) -> Result<(), PlacementError> {
        if !self.unread.is_empty() {
            return Err(PlacementError::Unclassified {
                names: self.unread.clone(),
            });
        }
        let Some(bad) = self.rows.iter().find(|r| !r.holds()) else {
            return Ok(());
        };
        let detail = match &bad.found {
            None => "is not in the file".to_string(),
            Some((d, ty, _)) => format!(
                "is {ty} {d:?}, the draft reads {} {:?}",
                [bad.want.ty, GgmlType::BF16, GgmlType::F32]
                    .into_iter()
                    .enumerate()
                    .filter(|&(i, ty)| i == 0 || (ty != bad.want.ty && takes(&bad.want, ty)))
                    .map(|(_, ty)| ty.to_string())
                    .collect::<Vec<_>>()
                    .join(" or "),
                bad.want.dims
            ),
        };
        Err(PlacementError::Tensor {
            name: bad.want.name.clone(),
            detail,
        })
    }

    /// The file bytes of `group`'s tensors (every block's).
    pub fn file_bytes(&self, group: Group) -> u64 {
        self.rows
            .iter()
            .filter(|r| r.want.group == group)
            .filter_map(|r| r.found.as_ref().map(|f| f.2))
            .sum()
    }

    /// The card bytes of `group`'s tensors ([`Row::card_bytes`]); `None` if
    /// any of them has none.
    pub fn card_bytes(&self, group: Group) -> Option<u64> {
        self.rows
            .iter()
            .filter(|r| r.want.group == group)
            .map(Row::card_bytes)
            .try_fold(0u64, |acc, b| acc.checked_add(b?))
    }
}

/// `draft` against [`tensors`] of `hp`, and the target's `token_embd` and
/// `output` read from `target`'s header, the latter where `head` puts it. The
/// target's tensors must be as wide as the draft's stream and its vocabulary,
/// and its `output` of a type a head reads ([`head_matrix`]).
pub fn inventory(
    draft: &Split,
    hp: &DraftHparams,
    target: &Split,
    head: HeadAt,
) -> Result<DraftInventory, PlacementError> {
    let want = tensors(hp);
    let unread = draft
        .iter_tensors()
        .map(|(_, t)| &t.name)
        .filter(|n| !want.iter().any(|w| &w.name == *n))
        .cloned()
        .collect();
    let rows = want
        .into_iter()
        .map(|w| {
            let found = draft
                .find(&w.name)
                .map(|(_, t)| (t.dims.clone(), t.ty, t.nbytes));
            Row { want: w, found }
        })
        .collect();
    let target_names = [
        (super::deepseek41::names::token_embd(), Borrow::RowSource),
        (
            super::deepseek41::names::output(),
            match head {
                HeadAt::Target => Borrow::InPlace,
                HeadAt::Own => Borrow::Copied,
            },
        ),
    ];
    let mut borrowed = Vec::with_capacity(target_names.len());
    for (name, borrow) in target_names {
        let Some((_, t)) = target.find(&name) else {
            return Err(PlacementError::Tensor {
                name,
                detail: "is not in the target file".to_string(),
            });
        };
        let wide = [hp.n_embd as u64, hp.n_vocab as u64];
        if t.dims != wide {
            let detail = format!("is {:?} in the target, the draft needs {wide:?}", t.dims);
            return Err(PlacementError::Tensor { name, detail });
        }
        if borrow != Borrow::RowSource && head_matrix(t.ty).is_none() {
            let detail = format!(
                "is {} in the target, a type with no head kernel: the draft proposes through the \
                 target's own head",
                t.ty
            );
            return Err(PlacementError::Tensor { name, detail });
        }
        borrowed.push(Borrowed {
            name,
            dims: t.dims.clone(),
            ty: t.ty,
            bytes: t.nbytes,
            borrow,
        });
    }
    Ok(DraftInventory {
        rows,
        unread,
        borrowed,
    })
}

/// The matrix a draft's head reads of a target whose `output.weight` is `ty`, the one table of them:
/// every type the target's own head opens with ([`kernels::head`]), the E4M3 planes beside its
/// entries, and the low-bit blocks a head reads once for all its rows ([`HeadMatrix::LowBit`]; the
/// card's module holds its list to this one at build). `None` for a type no head has a row kernel for.
#[must_use]
pub const fn head_matrix(ty: GgmlType) -> Option<HeadMatrix> {
    if let Some(entry) = kernels::head(ty) {
        return Some(match entry {
            HeadEntry::Q6k => HeadMatrix::Q6K,
            HeadEntry::Q5k => HeadMatrix::Q5K,
            HeadEntry::Q4k => HeadMatrix::Q4K,
            HeadEntry::Q3k | HeadEntry::Iq3s | HeadEntry::Iq4xs => HeadMatrix::LowBit,
            HeadEntry::Q8_0 => HeadMatrix::Q8_0,
            HeadEntry::Bf16 => HeadMatrix::Bf16,
            HeadEntry::Nvfp4 => HeadMatrix::Nvfp4,
        });
    }
    match ty {
        GgmlType::MXFP8 => Some(HeadMatrix::Mxfp8),
        GgmlType::MXFP6 => Some(HeadMatrix::Mxfp6),
        GgmlType::FP8_B128 => Some(HeadMatrix::Fp8B128),
        GgmlType::Q2_K
        | GgmlType::Q2_0
        | GgmlType::IQ1_S
        | GgmlType::IQ1_M
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ3_XXS => Some(HeadMatrix::LowBit),
        _ => None,
    }
}

/// The body's device bytes beside its weights and rings — the block pass's
/// buffers for its widest block, the head's logits, the append's staging and
/// the kernel modules its context loads — an allowance [assumed].
pub const SCRATCH_ALLOWANCE: u64 = 64 << 20;

/// What the draft takes on its card, from the two files' headers alone
/// ([`card_bytes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftCardBytes {
    /// Every weight buffer the load allocates: the draft's tensors in their
    /// card formats (MXFP4 in its two planes) and, from the target, the mask
    /// token's embedding row and the head where the draft copies it.
    pub weights: u64,
    /// Every layer's window ring: `window` rows of `head_dim` f16. A ring,
    /// so it does not grow with the serving context.
    pub kv: u64,
    /// The allocator's granules past `weights + kv`.
    pub rounding: u64,
    /// [`SCRATCH_ALLOWANCE`], and beside it the working buffers a family's
    /// formula states where they are more than the allowance holds (the
    /// Mistral Large 4 draft's inbox of the window's tapped rows).
    pub scratch: u64,
}

impl DraftCardBytes {
    /// The draft's resident bytes on its card: the sum of the four.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.kv + self.rounding + self.scratch
    }

    /// What the allocator takes for the weight and ring buffers: the sum of
    /// the first three terms.
    #[must_use]
    pub fn buffers(&self) -> u64 {
        self.weights + self.kv + self.rounding
    }

    /// Hold `held`, the buffers a load counted of itself, to this formula
    /// term by term on card `card`, on a card of allocation granule
    /// `granule`: the weight bytes, the ring bytes, what the allocator takes
    /// for both lists in allocation order, and the working buffers against
    /// [`SCRATCH_ALLOWANCE`]. The first term that differs is refused by name.
    pub fn check_held(
        &self,
        held: &DraftHeld,
        granule: NonZeroU64,
        card: &str,
    ) -> Result<(), DraftHeldError> {
        let term = |term: &'static str, held: u64, planned: u64| {
            if held == planned {
                Ok(())
            } else {
                Err(DraftHeldError::Term {
                    term,
                    card: card.to_string(),
                    held,
                    planned,
                })
            }
        };
        term("weights", held.weight_bytes(), self.weights)?;
        term("kv", held.ring_bytes(), self.kv)?;
        term("allocator total", held.buffers(granule), self.buffers())?;
        if held.working > self.scratch {
            return Err(DraftHeldError::Working {
                card: card.to_string(),
                held: held.working,
                scratch: self.scratch,
            });
        }
        Ok(())
    }
}

/// The device buffers a draft's load allocated, counted from the buffers
/// themselves and split as [`DraftCardBytes`] splits them. Zero-length
/// buffers allocate nothing and are not listed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftHeld {
    /// Every weight buffer in allocation order.
    pub weights: Vec<u64>,
    /// Every layer's ring, after the weights.
    pub rings: Vec<u64>,
    /// The block pass's and the append's working buffers, in all.
    pub working: u64,
}

impl DraftHeld {
    /// Bytes of the weight buffers.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weights.iter().sum()
    }

    /// Bytes of the rings.
    #[must_use]
    pub fn ring_bytes(&self) -> u64 {
        self.rings.iter().sum()
    }

    /// What the allocator takes for the weight buffers, then the rings, in
    /// that order, on a card of allocation granule `granule`.
    #[must_use]
    pub fn buffers(&self, granule: NonZeroU64) -> u64 {
        crate::placement::allocator_bytes(granule, self.weights.iter().chain(&self.rings).copied())
    }

    /// The draft's resident bytes on its card: [`DraftHeld::buffers`] and the
    /// working buffers.
    #[must_use]
    pub fn resident(&self, granule: NonZeroU64) -> u64 {
        self.buffers(granule) + self.working
    }
}

/// A load that does not hold to [`DraftCardBytes`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DraftHeldError {
    /// A term of the load's own count that is not the formula's.
    #[error(
        "the DSpark draft's load holds {held} B of {term} on {card}, the plan's formula has \
         {planned} B"
    )]
    Term {
        term: &'static str,
        card: String,
        held: u64,
        planned: u64,
    },
    /// Working buffers past the formula's scratch allowance.
    #[error(
        "the DSpark draft's working buffers hold {held} B on {card}, past the formula's scratch \
         allowance of {scratch} B"
    )]
    Working {
        card: String,
        held: u64,
        scratch: u64,
    },
}

/// An MXFP4 stack's two card planes of `values` values: 16 code bytes and
/// one scale byte per 32-value block.
fn mxfp4_planes(t: &DraftTensor) -> Result<[u64; 2], PlacementError> {
    let values: u64 = t.dims.iter().product();
    if values == 0 || !values.is_multiple_of(32) {
        return Err(PlacementError::Tensor {
            name: t.name.clone(),
            detail: format!("dims {:?} are not whole 32-value MXFP4 blocks", t.dims),
        });
    }
    let blocks = values / 32;
    Ok([16 * blocks, blocks])
}

/// `rows` rows of the first dim of `dims`, in `format`: the buffers the
/// upload allocates, or the refusal naming `name`.
pub(crate) fn format_buffers(
    name: &str,
    format: Option<CardFormat>,
    ty: GgmlType,
    dims: &[u64],
    rows: u64,
) -> Result<Vec<u64>, PlacementError> {
    let k = dims.first().copied().unwrap_or(0);
    format
        .and_then(|f| f.buffer_bytes(ty, k, rows))
        .ok_or_else(|| PlacementError::Tensor {
            name: name.to_string(),
            detail: format!("{rows} rows of {k} {ty} values have no card buffers"),
        })
}

/// The draft's resident bytes on a card of allocation granule `granule`,
/// before any load: `draft`'s header checked against [`tensors`] and the
/// target's borrowed tensors read from `target`'s ([`inventory`]), then the
/// load's buffers in its allocation order — the GPU loader's tensors in file
/// order, the target's head where the draft copies it ([`HeadAt::Own`]), the
/// Markov weights and the MXFP4 stacks in
/// [`tensors`]' order, the mask row, then the rings — through the plan's
/// allocator model ([`crate::placement::allocator_bytes`]), and the scratch
/// allowance. A file the inventory refuses is refused.
pub fn card_bytes(
    draft: &Split,
    target: &Split,
    head: HeadAt,
    granule: NonZeroU64,
) -> Result<DraftCardBytes, PlacementError> {
    let hp = DraftHparams::read(draft)?;
    let inv = inventory(draft, &hp, target, head)?;
    inv.check()?;
    let rows_of = |dims: &[u64]| dims.iter().skip(1).product::<u64>();
    let want = tensors(&hp);
    let mut weights = Vec::new();
    for (_, f) in draft.iter_tensors() {
        if let Some(t) = want.iter().find(|w| w.name == f.name && by_loader(w)) {
            let format = file_card_format(t, f.ty);
            let bufs = format_buffers(&t.name, format, f.ty, &t.dims, rows_of(&t.dims))?;
            weights.extend(bufs);
        }
    }
    let (sources, held): (Vec<&Borrowed>, Vec<&Borrowed>) = inv
        .borrowed
        .iter()
        .partition(|b| b.borrow == Borrow::RowSource);
    for b in held {
        weights.extend(b.card_buffers()?);
    }
    for t in want.iter().filter(|t| !by_loader(t)) {
        match card_format(t) {
            Some(f) => weights.extend(format_buffers(
                &t.name,
                Some(f),
                t.ty,
                &t.dims,
                rows_of(&t.dims),
            )?),
            None if t.ty == GgmlType::MXFP4 => weights.extend(mxfp4_planes(t)?),
            None => {
                return Err(PlacementError::Tensor {
                    name: t.name.clone(),
                    detail: format!("{} has no card format the draft loads", t.ty),
                });
            }
        }
    }
    for b in sources {
        weights.extend(b.card_buffers()?);
    }
    let ring = (hp.window * hp.head_dim * 2) as u64;
    let rings = vec![ring; hp.n_layer];
    let (w, kv): (u64, u64) = (weights.iter().sum(), rings.iter().sum());
    let taken = crate::placement::allocator_bytes(granule, weights.into_iter().chain(rings));
    Ok(DraftCardBytes {
        weights: w,
        kv,
        rounding: taken - w - kv,
        scratch: SCRATCH_ALLOWANCE,
    })
}

/// `attention.compress_ratios`, the first `n_layer` entries, must all be 0:
/// the draft's blocks attend their window and nothing compressed.
fn window_only(split: &Split, n_layer: usize) -> Result<(), PlacementError> {
    let key = "attention.compress_ratios";
    let items = meta_arr(split, key)?;
    if items.len() < n_layer {
        let detail = format!("has {} entries for {n_layer} layers", items.len());
        return Err(metadata(split, key, detail));
    }
    if let Some((l, v)) = items[..n_layer]
        .iter()
        .enumerate()
        .find(|(_, v)| v.as_unsigned() != Some(0))
    {
        let detail = format!("layer {l} is {v:?}; every draft layer is window-only");
        return Err(metadata(split, key, detail));
    }
    Ok(())
}

/// The first `n_layer` entries of the per-layer float table `suffix`.
fn per_layer_f32(split: &Split, suffix: &str, n_layer: usize) -> Result<Vec<f32>, PlacementError> {
    let items = meta_arr(split, suffix)?;
    if items.len() < n_layer {
        let detail = format!("has {} entries for {n_layer} layers", items.len());
        return Err(metadata(split, suffix, detail));
    }
    items[..n_layer]
        .iter()
        .enumerate()
        .map(|(l, v)| {
            v.as_f32()
                .ok_or_else(|| metadata(split, suffix, format!("entry {l} is not a float")))
        })
        .collect()
}

/// `target_layers`: non-empty and strictly increasing.
pub(super) fn target_layers(split: &Split) -> Result<Vec<usize>, PlacementError> {
    let key = "target_layers";
    let mut layers: Vec<usize> = Vec::new();
    for (i, v) in meta_arr(split, key)?.iter().enumerate() {
        let l = v
            .as_unsigned()
            .and_then(|l| usize::try_from(l).ok())
            .ok_or_else(|| metadata(split, key, format!("entry {i} is not a layer")))?;
        if layers.last().is_some_and(|&p| p >= l) {
            let detail = format!("entry {i} ({l}) does not follow the one before");
            return Err(metadata(split, key, detail));
        }
        layers.push(l);
    }
    if layers.is_empty() {
        return Err(metadata(split, key, "is empty"));
    }
    Ok(layers)
}

/// `tokenizer.ggml.mask_token_id`.
pub(super) fn mask_token(split: &Split) -> Result<u32, PlacementError> {
    split
        .value(MASK_TOKEN)
        .and_then(Value::as_unsigned)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| PlacementError::Metadata {
            key: MASK_TOKEN.to_string(),
            detail: "is absent or not a token id".to_string(),
        })
}

/// `markov_w1`'s row length: the Markov correction's rank, which no key states.
pub(super) fn markov_rank(split: &Split) -> Result<usize, PlacementError> {
    let name = names::markov_w1();
    let (_, t) = split.find(&name).ok_or_else(|| PlacementError::Tensor {
        name: name.clone(),
        detail: "is not in the file, and it alone states the Markov rank".to_string(),
    })?;
    usize::try_from(t.dims[0]).map_err(|_| PlacementError::Tensor {
        name,
        detail: format!("row length {} does not fit usize", t.dims[0]),
    })
}

#[cfg(test)]
mod held_tests {
    use std::num::NonZeroU64;

    use super::{DraftCardBytes, DraftHeld, DraftHeldError};

    const G: u64 = 4096;
    const SCRATCH: u64 = 1000;

    fn granule() -> NonZeroU64 {
        NonZeroU64::new(G).expect("not zero")
    }

    /// Weights `[3G, 100]`, rings `[200, 200]` on a 4 KiB granule: the
    /// 3G buffer takes three granules, the three small ones share a fourth.
    fn planned() -> DraftCardBytes {
        DraftCardBytes {
            weights: 3 * G + 100,
            kv: 400,
            rounding: G - 500,
            scratch: SCRATCH,
        }
    }

    fn held() -> DraftHeld {
        DraftHeld {
            weights: vec![3 * G, 100],
            rings: vec![200, 200],
            working: SCRATCH,
        }
    }

    fn refusal(plan: &DraftCardBytes, held: &DraftHeld) -> DraftHeldError {
        plan.check_held(held, granule(), "A6000")
            .expect_err("the load differs from the formula")
    }

    fn term(name: &'static str, held: u64, planned: u64) -> DraftHeldError {
        DraftHeldError::Term {
            term: name,
            card: "A6000".to_string(),
            held,
            planned,
        }
    }

    #[test]
    fn a_load_that_is_the_formula_holds_with_working_at_the_allowance() {
        assert_eq!(planned().check_held(&held(), granule(), "A6000"), Ok(()));
        assert_eq!(held().resident(granule()), planned().buffers() + SCRATCH);
    }

    #[test]
    fn a_weight_buffer_missing_from_the_count_is_refused_by_the_weights_term() {
        let mut h = held();
        h.weights.pop();
        assert_eq!(refusal(&planned(), &h), term("weights", 3 * G, 3 * G + 100));
    }

    #[test]
    fn a_ring_missing_from_the_count_is_refused_by_the_kv_term() {
        let mut h = held();
        h.rings.pop();
        assert_eq!(refusal(&planned(), &h), term("kv", 200, 400));
    }

    #[test]
    fn equal_sums_in_other_buffers_are_refused_by_the_allocator_total() {
        let plan = DraftCardBytes {
            weights: G,
            kv: 0,
            rounding: 0,
            scratch: SCRATCH,
        };
        let same = DraftHeld {
            weights: vec![G / 2, G / 2],
            rings: Vec::new(),
            working: 0,
        };
        assert_eq!(plan.check_held(&same, granule(), "A6000"), Ok(()));
        let split = DraftHeld {
            weights: vec![G / 2 + 1, G / 2 - 1],
            ..same
        };
        assert_eq!(refusal(&plan, &split), term("allocator total", 2 * G, G));
    }

    #[test]
    fn working_buffers_past_the_scratch_allowance_are_refused() {
        let mut h = held();
        h.working = SCRATCH + 1;
        let err = refusal(&planned(), &h);
        assert_eq!(
            err,
            DraftHeldError::Working {
                card: "A6000".to_string(),
                held: SCRATCH + 1,
                scratch: SCRATCH,
            }
        );
        let msg = err.to_string();
        assert!(msg.contains("A6000") && msg.contains("1001") && msg.contains("1000"));
    }

    #[test]
    fn a_refusal_names_the_term_both_numbers_and_the_card() {
        let mut h = held();
        h.weights.pop();
        let msg = refusal(&planned(), &h).to_string();
        for part in ["weights", "12288", "12388", "A6000"] {
            assert!(msg.contains(part), "{part} is not in {msg:?}");
        }
    }
}
