//! Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `NemoChonk-Flash-422B-A24B-Preview`): the
//! consolidated folder read as the family `mistral5`. The folder holds `params.json`, `consolidated-0000N-of-0000M.safetensors` with
//! their `consolidated.safetensors.index.json`, and `tekken.json`; it has no `config.json`, so the
//! folder's config is `params.json` wrapped as `{"model_type": "mistral5", "params": ...}`
//! ([`from_params`]).
//!
//! What the map reads is `params.json` ([`Checkpoint::parse`], every key read or refused by name)
//! and the names the checkpoint spells ([`Checkpoint::map`], every tensor mapped or refused by
//! name). The model crate's `mistral5` reads the header this map writes
//! (`model::arch::mistral5`).
//!
//! - **Sublayers.** `hybrid_layer_pattern` has a character a sublayer (72 and 92); a mixer (`M`, `*`) with the
//!   feed-forward character after it (`-`, `E`) is one block ([`Layout`]). The checkpoint numbers
//!   its tensors by sublayer: a block's mixer tensors and its MoE tensors both sit under the
//!   mixer's index, a dense block's under the `-`'s own, and an `E` index holds nothing. The
//!   header numbers blocks.
//! - **Routed experts** are stored packed, `layers.N.experts.E.w{1,2}.weight` U8 with a
//!   `weight_scale` U8 of E8M0 bytes a 32 values: OCP MXFP4 ([`Format::Mxfp4`]), the experts of a
//!   layer one stack. A load that keeps the folder in place declares the stack
//!   [`GgmlType::MXFP4_ROWS`] in [`StackLayout::Planes`]: the host reads each expert's code and
//!   scale planes where the folder stores them, and a card's experts are made at upload through
//!   the mover every packed MXFP4 map shares, with the nibbles moved to ggml's order. A load that
//!   writes the file (`Keep::Made`) makes MXFP4's blocks the same way. No requantization: every
//!   code and scale byte is the one stored.
//! - **FP8-trained weights** (the `*` attention, the indexer's `wq_b`, the shared experts, the
//!   dense blocks' feed-forward and the next-token block's join) are BF16 with an F32
//!   `qscale_weight` a 32 values of a row. The BF16 values are master weights, not dequantized
//!   FP8: measured on the released folder, 94.1 % of `weight / scale` lie off the E4M3 grid. The
//!   reference loader rounds them to E4M3 under the power-of-two scale at load
//!   (`quantize_weight_to_mxfp8`), and so does [`Use::Mxfp8Scaled`], written as MXFP8. The params
//!   say so in a `quantization` section. A folder without one (the Flash's) holds the same matrices
//!   as plain BF16 with no scale beside them, and the map fits them as the mixers' below.
//! - **The delta-product mixers' matrices** are BF16 and no scale sits beside them. A step reads
//!   all of them, so the map fits them to MXFP8 ([`Plain::Mxfp8`]: a power-of-two scale a 32
//!   values), 33 bytes a 32 weights for 64. The fit rounds: decoding
//!   8,740 text positions on the card, a KL divergence of 0.0029 +- 0.0003 from the stored words,
//!   the same first token at 98.2 % and a perplexity ratio of 0.9995 (2026-12-22). [`Stored`] is
//!   the map without it.
//! - **Six-bit words.** A load whose card reads them ([`crate::folder::Ask::six`]) holds the
//!   matrices of the two rows above and the output projection as MXFP6 ([`Plain::Mxfp6`]), 25
//!   bytes a 32 weights, each fitted from the folder's BF16 values: the `qscale_weight` of an
//!   FP8-trained one belongs to E4M3's grid and is not read. Of the two released folders the one
//!   with a `quantization` section alone. The same 8,740 positions: a KL divergence of 0.0037 +-
//!   0.0004 from the stored words, the same first token at 97.5 % and a perplexity ratio of 1.0016
//!   (2026-12-24), where MXFP8 beside it read 0.0032 +- 0.0006, 97.8 % and 0.9990.
//! - The vision tower and the patch merger and adapter are skipped with the reason (the image
//!   path is its own round); the next-token block is carried as `blk.{trunk}` with the `nextn.*`
//!   stems; `tekken.json` has no reader yet (the tokenizer's round).

use std::collections::BTreeMap;
use std::path::Path;

use gguf::{GgmlType, StackLayout, Value};
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::{Config, ModuleClass};
use hf::schema::{Fields, Rule::*, Type};
use model::arch::mistral5::ARCH as ARCHITECTURE;
use model::arch::mistral5::hparams::{Attn, Gdp, Hparams, Indexer, Moe, Mtp, Wide};
use model::arch::mistral5::moe::BiasSpace;
use model::arch::mistral5::names;
use model::arch::mistral5::roles;
use model::arch::mistral5::spec::{Ffn, Layout, Owner};
use model::arch::mistral5::wide;
use safetensors::{Folder, expert_stack};
use serde_json::{Value as Json, json};

use super::section::Section;
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, VocabSpec, refuse};
use crate::part;

#[cfg(test)]
mod tests;

/// The `model_type` [`from_params`] writes: a `params.json` names no model type of its own.
pub const MODEL_TYPE: &str = "mistral5";

const ROOT: &Fields = &[
    ("dim", Read),
    ("n_layers", Read),
    ("head_dim", Read),
    ("hidden_dim", Read),
    ("n_heads", Read),
    ("n_kv_heads", Read),
    (
        "rope_theta",
        Ignore(
            Type::Number,
            "nope: no layer rotates, so no value reads the base (design report section 3)",
        ),
    ),
    ("norm_eps", Read),
    ("vocab_size", Read),
    ("tied_embeddings", Need("[false]")),
    ("max_position_embeddings", Read),
    ("ragged_attention", Only("[null]")),
    ("nope", Need(r#"["nope"]"#)),
    ("softmax_tanh_gating", Only("[null]")),
    ("llama_4_scaling", Only("[null]")),
    ("q_lora_rank", Only("[null]")),
    ("qk_rope_head_dim", Only("[null]")),
    ("qk_nope_head_dim", Only("[null]")),
    ("kv_lora_rank", Only("[null]")),
    ("v_head_dim", Only("[null]")),
    ("ssmax_scaling", Only("[false]")),
    ("lerope", Only("[false]")),
    ("dsa", Read),
    ("yarn", Only("[null]")),
    ("kv_sharing", Only("[null]")),
    ("moe", Read),
    (
        "vision_encoder",
        Ignore(
            Type::Object,
            "the image path's geometry; its tensors are skipped with a reason",
        ),
    ),
    ("mtp", Read),
    ("hybrid_layer_pattern", Read),
    ("layer_naming_convention", Need(r#"["megatron"]"#)),
    ("ffn_type", Need(r#"["squared_relu"]"#)),
    ("squared_relu_tanh_clamp_scale", Read),
    ("unemb_logits_in_fp32", Read),
    ("residual_in_fp32", Read),
    ("gdp", Read),
    ("residual", Read),
    ("quantization", Read),
    ("converted", Read),
];

/// The indexer and cache settings `dsa` and `mtp.dsa` share; their `sharing` differs.
const DSA: &Fields = &[
    ("topk", Read),
    ("n_heads", Read),
    ("head_dim", Read),
    ("rope_head_dim", Need("[0]")),
    ("match_nope", Need("[true]")),
    ("ssmax_scaling", Need("[false]")),
    ("norm_eps", Read),
    ("fp8_indexer", Read),
    ("fp8_kv_cache", Read),
];
const DSA_SHARING: &Fields = &[("sharing", Read)];
const MTP_DSA_SHARING: &Fields = &[("sharing", Only("[null]"))];

const MOE: &Fields = &[
    (
        "expert_parallel",
        Ignore(
            Type::Number,
            "training-time parallelism: no value depends on it",
        ),
    ),
    (
        "expert_model_parallel",
        Ignore(
            Type::Number,
            "training-time parallelism: no value depends on it",
        ),
    ),
    ("route_every_n", Need("[1]")),
    ("first_k_dense_replace", Need("[0]")),
    ("num_experts", Read),
    ("num_experts_per_tok", Read),
    ("num_expert_groups", Need("[1]")),
    ("num_expert_groups_per_tok", Need("[1]")),
    ("routed_scale", Read),
    ("expert_hidden_dim", Read),
    ("num_shared_experts", Read),
    ("expert_latent_dim", Read),
    ("expert_latent_rms_norm", Need("[true]")),
    ("shortcut_moe_pos1", Need("[true]")),
    ("experts_fake_quant", Need(r#"["mxfp4"]"#)),
    ("renorm_strategy", Need(r#"["NORMALIZED_SIGMOID"]"#)),
    ("use_load_balancing_bias", Need("[true]")),
    ("router_bias_space", Read),
];

const MTP: &Fields = &[
    ("n_layers", Need("[1]")),
    ("depth", Read),
    ("ragged_attention", Only("[null]")),
    ("target_activation_layers", Need(r#"["-1"]"#)),
    ("norm_strategy", Need(r#"["megatron"]"#)),
    ("dspark", Only("[null]")),
    ("is_moe", Need("[true]")),
    ("nope", Need(r#"["nope"]"#)),
    ("shortcut_moe", Read),
    ("dsa", Read),
];

const GDP: &Fields = &[
    ("n_qk_heads", Read),
    ("n_v_heads", Read),
    ("qk_head_dim", Read),
    ("v_head_dim", Read),
    ("conv_kernel_size", Read),
    ("output_gate", Need(r#"["mamba2"]"#)),
    ("decay", Read),
    ("num_householder", Read),
];
const GDP_DECAY: &Fields = &[
    ("activation", Need(r#"["softplus"]"#)),
    ("lower_bound", Read),
];

const RESIDUAL: &Fields = &[
    ("residual_discount", Only("[null]")),
    ("wide_residual", Read),
];
const WIDE: &Fields = &[
    ("num_residuals", Read),
    ("wide_embedding", Need("[false]")),
    (
        "write_init_scale",
        Ignore(
            Type::Number,
            "an initial value; the checkpoint holds the trained parameter",
        ),
    ),
    ("retention", Read),
];
const RETENTION: &Fields = &[
    (
        "init",
        Ignore(
            Type::Number,
            "an initial value; the checkpoint holds the trained parameter",
        ),
    ),
    ("max_forget", Read),
];

/// The block-scaled FP8 form the reference loader reads the BF16 masters in: E4M3 values, E8M0
/// scales a 32 along the input, the activations quantized dynamically alike. A value this map
/// does not run is refused, not read past.
const QUANTIZATION: &Fields = &[
    ("qscheme_act", Need(r#"["BLOCK"]"#)),
    ("qformat_weight", Need(r#"["fp8_e4m3"]"#)),
    ("qdynamic_act", Need("[true]")),
    ("qscheme_weight", Need(r#"["BLOCK"]"#)),
    ("use_ue8m0_for_qscales", Need("[true]")),
    ("block_size_out", Need("[1]")),
    ("block_size_in", Need("[32]")),
    ("quantize_kv_a", Need("[false]")),
    ("qformat_act", Need(r#"["fp8_e4m3"]"#)),
    ("quantize_attn_projections", Need("[true]")),
    ("quantize_indexer_q_projection", Need("[true]")),
];
const CONVERTED: &Fields = &[("PackMxfp4RoutedExperts", Need("[true]"))];

/// How a checkpoint tensor is read: the role the header's type follows from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    /// A big matrix: Q8_0 where the rewrite is asked, else its stored BF16.
    Matrix,
    /// The output projection: a [`How::Matrix`], MXFP6 under [`Words::Six`].
    Head,
    /// A BF16 matrix every token reads, in the words the load holds such matrices in ([`Words`]).
    Fit,
    /// A matrix kept BF16 whatever the rewrite: a router, an indexer's key or weights projection,
    /// which the rewrite's rounding would move.
    Bf16,
    /// A vector, a norm or a convolution: F32.
    F32,
    /// An F32 vector the header holds as the values the model computes with ([`Step`]).
    Logit(Factor),
    /// A BF16 matrix with an F32 `qscale_weight`, written MXFP8 ([`Use::Mxfp8Scaled`]), or fitted
    /// from its master values under [`Words::Six`]; in a folder whose params have no `quantization`
    /// section it has no scale and is a [`How::Fit`].
    Scaled,
}

/// The words a load holds the matrices of every step in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Words {
    /// The folder's own BF16 for a [`How::Fit`] ([`Stored`]).
    Stored,
    /// MXFP8: 33 bytes a 32 weights for BF16's 64.
    Eight,
    /// MXFP6, 25 bytes, for the output projection too.
    Six,
}

impl How {
    /// The role under `words`.
    fn role(self, words: Words) -> Use {
        match (self, words) {
            (How::Head | How::Fit | How::Scaled, Words::Six) => Use::Matrix(Plain::Mxfp6),
            (How::Matrix | How::Head, _) => Use::Matrix(Plain::Q8_0),
            (How::Bf16, _) | (How::Fit, Words::Stored) => Use::Matrix(Plain::Bf16),
            (How::Fit, Words::Eight) => Use::Matrix(Plain::Mxfp8),
            (How::F32 | How::Logit(_), _) => Use::Matrix(Plain::F32),
            (How::Scaled, _) => Use::Mxfp8Scaled,
        }
    }
}

/// What a trained logit of the checkpoint is in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Factor {
    /// A stream's part of a read.
    Read,
    /// What a stream takes of an update.
    Write,
    /// What a stream keeps of itself.
    Keep,
    /// A head's log decay a unit of its gate, `-exp(A_log)`.
    Rate,
}

/// A vector's values from the checkpoint's logits, each one f32 operation chain
/// (`model::arch::mistral5::wide`'s factors): the header holds what the model computes with, which
/// is what a GGUF of another converter holds too, and the logits cannot be had back from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// [`wide::read_factor`].
    Read,
    /// [`wide::write_factor`].
    Write,
    /// [`wide::keep_factor`] at the params' `max_forget`.
    Keep { max_forget: f32 },
    /// `-exp(x)`.
    Rate,
}

impl Step {
    /// `t`, the F32 source of the tensor `name`, as the factors: refused where it is not F32 or a
    /// value is not finite, and `t` is then as it was.
    fn apply(self, name: &str, t: &mut Normal) -> Result<(), String> {
        let (values, rest) = t.bytes.as_chunks::<4>();
        if t.type_id != GgmlType::F32.as_u32() || !rest.is_empty() {
            return Err(format!(
                "{name}: {self:?} reads F32 values, not type {} of {} bytes",
                t.type_id,
                t.bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(t.bytes.len());
        for (i, b) in values.iter().enumerate() {
            let x = f32::from_le_bytes(*b);
            let y = match self {
                Step::Read => wide::read_factor(x),
                Step::Write => wide::write_factor(x),
                Step::Keep { max_forget } => wide::keep_factor(x, max_forget),
                Step::Rate => -x.exp(),
            };
            if !(x.is_finite() && y.is_finite()) {
                return Err(format!("{name}: {self:?} of {x} at {i} is {y}"));
            }
            out.extend_from_slice(&y.to_le_bytes());
        }
        t.bytes = out;
        Ok(())
    }
}

/// A stack's experts as the folder holds them: expert id to its name and logical shape.
type Experts<'a> = BTreeMap<usize, (&'a str, &'a [usize])>;

/// A checkpoint tensor name past `layers.N.`, its header stem and how it is read.
type Row = (&'static str, &'static str, How);

const MIXER_NORM: &[Row] = &[("attention_norm.weight", names::ATTN_NORM, How::F32)];
const MIXER_CONN: &[Row] = &[
    (
        "attention_connection.reader.read_logit",
        names::ATTN_CONN_READ,
        How::Logit(Factor::Read),
    ),
    (
        "attention_connection.writer.write_logit",
        names::ATTN_CONN_WRITE,
        How::Logit(Factor::Write),
    ),
    (
        "attention_connection.writer.discount.retention_logit",
        names::ATTN_CONN_KEEP,
        How::Logit(Factor::Keep),
    ),
];
const GDP_ROWS: &[Row] = &[
    ("attention.wq.weight", names::GDP_Q, How::Fit),
    ("attention.wk.weight", names::GDP_K, How::Fit),
    ("attention.wv.weight", names::GDP_V, How::Fit),
    ("attention.wo_gate.weight", names::GDP_Z, How::Fit),
    ("attention.wo.weight", names::GDP_OUT, How::Fit),
    ("attention.w_decay.weight", names::GDP_DECAY, How::Fit),
    ("attention.w_beta.weight", names::GDP_BETA, How::Fit),
    ("attention.q_conv1d.weight", names::GDP_Q_CONV, How::F32),
    ("attention.k_conv1d.weight", names::GDP_K_CONV, How::F32),
    ("attention.v_conv1d.weight", names::GDP_V_CONV, How::F32),
    (
        "attention.decay.A_log",
        names::GDP_RATE,
        How::Logit(Factor::Rate),
    ),
    ("attention.decay.dt_bias", names::GDP_DT_BIAS, How::F32),
    ("attention.o_norm.weight", names::GDP_OUT_NORM, How::F32),
];
const DSA_ROWS: &[Row] = &[
    ("attention.wq.weight", names::ATTN_Q, How::Scaled),
    ("attention.wk.weight", names::ATTN_K, How::Scaled),
    ("attention.wv.weight", names::ATTN_V, How::Scaled),
    ("attention.wo.weight", names::ATTN_OUTPUT, How::Scaled),
    (
        "attention.indexer.wq_b.weight",
        names::INDEXER_Q_B,
        How::Scaled,
    ),
    ("attention.indexer.wk.weight", names::INDEXER_K, How::Bf16),
    (
        "attention.indexer.weights_proj.weight",
        names::INDEXER_W,
        How::Bf16,
    ),
    (
        "attention.indexer.q_input_norm.weight",
        names::INDEXER_Q_NORM,
        How::F32,
    ),
    (
        "attention.indexer.q_input_norm.bias",
        names::INDEXER_Q_NORM_B,
        How::F32,
    ),
    (
        "attention.indexer.k_norm.weight",
        names::INDEXER_K_NORM,
        How::F32,
    ),
    (
        "attention.indexer.k_norm.bias",
        names::INDEXER_K_NORM_B,
        How::F32,
    ),
];
const FFN_NORM: &[Row] = &[("ffn_norm.weight", names::FFN_NORM, How::F32)];
const FFN_CONN: &[Row] = &[
    (
        "ffn_connection.reader.read_logit",
        names::FFN_CONN_READ,
        How::Logit(Factor::Read),
    ),
    (
        "ffn_connection.writer.write_logit",
        names::FFN_CONN_WRITE,
        How::Logit(Factor::Write),
    ),
    (
        "ffn_connection.writer.discount.retention_logit",
        names::FFN_CONN_KEEP,
        How::Logit(Factor::Keep),
    ),
];
const DENSE_ROWS: &[Row] = &[
    ("ffn.ffn.w1.weight", names::FFN_UP, How::Scaled),
    ("ffn.ffn.w2.weight", names::FFN_DOWN, How::Scaled),
];
const MOE_ROWS: &[Row] = &[
    ("gate.weight", names::FFN_GATE_INP, How::Bf16),
    ("router_biases", names::EXP_PROBS_B, How::F32),
    (
        "routed_expert_down_proj.weight",
        names::FFN_LATENT_DOWN,
        How::Matrix,
    ),
    (
        "routed_expert_up_proj.weight",
        names::FFN_LATENT_UP,
        How::Matrix,
    ),
    (
        "routed_expert_norm.weight",
        names::FFN_LATENT_NORM,
        How::F32,
    ),
    ("shared_experts.w1.weight", names::FFN_UP_SHEXP, How::Scaled),
    (
        "shared_experts.w2.weight",
        names::FFN_DOWN_SHEXP,
        How::Scaled,
    ),
    (
        "shortcut_moe_pre_norm.weight",
        names::SHORTCUT_NORM,
        How::F32,
    ),
    (
        "shortcut_moe_reader.read_logit",
        names::SHORTCUT_CONN_READ,
        How::Logit(Factor::Read),
    ),
];

/// The folder tensors no `mistral5` tensor is made of, and why; `None` for one the map reads.
fn skip_reason(name: &str) -> Option<&'static str> {
    const VISION: [&str; 4] = [
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
    ];
    VISION
        .iter()
        .any(|p| name.starts_with(p))
        .then_some("the vision tower, its patch merger and adapter, which the image path reads")
}

/// The row of `tables` that spells `rest`.
fn find(tables: &[&[Row]], rest: &str) -> Option<(&'static str, How)> {
    tables
        .iter()
        .flat_map(|t| t.iter())
        .find(|(from, ..)| *from == rest)
        .map(|&(_, stem, how)| (stem, how))
}

/// The folder's `params.json` as the config the folder maps read: the model type a
/// `params.json` does not name, and the params themselves. A file with no layer pattern is no
/// Mistral 5 params and is refused.
pub fn from_params(params: Json) -> Result<Json, Error> {
    if params.get("hybrid_layer_pattern").is_none() {
        return Err(Error::Refused(
            "params.json has no hybrid_layer_pattern: not the params of a mistral5 folder"
                .to_string(),
        ));
    }
    let mut params = params;
    // A text-only cut writes `vision_encoder: null`: no image path, the same as the key's absence.
    if params.get("vision_encoder").is_some_and(Json::is_null)
        && let Some(object) = params.as_object_mut()
    {
        object.remove("vision_encoder");
    }
    Ok(json!({ "model_type": MODEL_TYPE, "params": params }))
}

/// `params.json`, read.
#[derive(Debug)]
pub struct Checkpoint {
    hp: Hparams,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
    words: Words,
    /// `residual.wide_residual.retention.max_forget`: what a stream loses at most in a write.
    max_forget: f32,
    /// The params have a `quantization` section: the FP8-trained matrices ([`How::Scaled`]) carry
    /// their scales.
    scaled: bool,
}

fn flag(s: &Section<'_, Error>, key: &str) -> Result<bool, Error> {
    s.field(key)?
        .as_bool()
        .ok_or_else(|| s.bad(key, "must be a boolean"))
}

fn text<'a>(s: &Section<'a, Error>, key: &str) -> Result<&'a str, Error> {
    s.field(key)?
        .as_str()
        .ok_or_else(|| s.bad(key, "must be a string"))
}

fn count(s: &Section<'_, Error>, key: &str) -> Result<usize, Error> {
    Ok(s.count(key)? as usize)
}

/// A `dsa` object (`pattern` is the trunk's, `None` for the next-token block's): the indexer, the
/// K/V cache's precision, and where the pattern puts each sharing.
fn dsa(s: &Section<'_, Error>, layout: Option<&Layout>) -> Result<(Indexer, bool), Error> {
    s.check(&[
        DSA,
        if layout.is_some() {
            DSA_SHARING
        } else {
            MTP_DSA_SHARING
        },
    ])?;
    if let Some(layout) = layout {
        let sharing = text(s, "sharing")?;
        let pattern = layout.pattern();
        let parts: Vec<&str> = sharing.split(',').collect();
        if parts.len() != pattern.chars().count() {
            return Err(s.bad(
                "sharing",
                &format!(
                    "has {} entries, the layer pattern {} sublayers",
                    parts.len(),
                    pattern.chars().count()
                ),
            ));
        }
        for (at, (part, c)) in parts.iter().zip(pattern.chars()).enumerate() {
            let want = if c == '*' { "full" } else { "off" };
            if *part != want {
                return Err(s.bad(
                    "sharing",
                    &format!(
                        "sublayer {at} is {part:?}; a {c:?} sublayer is {want:?}, the one \
                         sharing this map reads"
                    ),
                ));
            }
        }
    }
    let indexer = Indexer {
        n_head: count(s, "n_heads")?,
        dim: count(s, "head_dim")?,
        top_k: count(s, "topk")?,
        eps: s.number("norm_eps")?,
        fp8: flag(s, "fp8_indexer")?,
    };
    Ok((indexer, flag(s, "fp8_kv_cache")?))
}

impl FolderMap for Checkpoint {
    /// The logits' factors. Every other tensor's stored layout is the program's, the pack's
    /// nibbles aside, which the MXFP4 reader moves.
    type Step = Step;

    const MODEL_TYPES: &'static [&'static str] = &[MODEL_TYPE];

    fn parse(config: &Json) -> Result<Self, Error> {
        let params = config.get("params").ok_or_else(|| {
            Error::Refused(
                "config has no params: a mistral5 folder's config is its params.json wrapped by \
                 from_params"
                    .to_string(),
            )
        })?;
        let root = Section::<Error>::new(params, "params.json")?;
        root.check(&[ROOT])?;
        let pattern = text(&root, "hybrid_layer_pattern")?;
        let layout =
            Layout::parse(pattern).map_err(|e| root.bad("hybrid_layer_pattern", &e.to_string()))?;
        if count(&root, "n_layers")? != layout.sublayers() {
            return Err(root.bad(
                "n_layers",
                &format!(
                    "is {}, the layer pattern has {} sublayers",
                    root.count("n_layers")?,
                    layout.sublayers()
                ),
            ));
        }

        let (indexer, fp8_kv_cache) = dsa(
            &Section::new(root.field("dsa")?, "params.json dsa")?,
            Some(&layout),
        )?;
        let attn = Attn {
            n_head: count(&root, "n_heads")?,
            n_kv: count(&root, "n_kv_heads")?,
            head_dim: count(&root, "head_dim")?,
            fp8_kv_cache,
            indexer,
        };

        let gdp_s = Section::<Error>::new(root.field("gdp")?, "params.json gdp")?;
        gdp_s.check(&[GDP])?;
        let decay_json = gdp_s.field("decay")?;
        let decay = Section::<Error>::new(decay_json, "params.json gdp.decay")?;
        decay.check(&[GDP_DECAY])?;
        let gdp = Gdp {
            n_qk_heads: count(&gdp_s, "n_qk_heads")?,
            n_v_heads: count(&gdp_s, "n_v_heads")?,
            qk_dim: count(&gdp_s, "qk_head_dim")?,
            v_dim: count(&gdp_s, "v_head_dim")?,
            conv_kernel: count(&gdp_s, "conv_kernel_size")?,
            steps: count(&gdp_s, "num_householder")?,
            // Absent is null: the reference reads it with `get`.
            decay_floor: match decay_json.get("lower_bound") {
                None | Some(Json::Null) => None,
                Some(value) => Some(
                    value
                        .as_f64()
                        .map(|f| f as f32)
                        .filter(|f| f.is_finite() && *f <= 0.0)
                        .ok_or_else(|| {
                            decay.bad("lower_bound", "must be null or a finite number at most 0")
                        })?,
                ),
            },
        };

        let moe_s = Section::<Error>::new(root.field("moe")?, "params.json moe")?;
        moe_s.check(&[MOE])?;
        let expert_ff = count(&moe_s, "expert_hidden_dim")?;
        let moe = Moe {
            n_expert: count(&moe_s, "num_experts")?,
            top_k: count(&moe_s, "num_experts_per_tok")?,
            ff: expert_ff,
            latent: count(&moe_s, "expert_latent_dim")?,
            shared_ff: count(&moe_s, "num_shared_experts")?
                .checked_mul(expert_ff)
                .ok_or_else(|| {
                    moe_s.bad("num_shared_experts", "times expert_hidden_dim overflows")
                })?,
            routed_scale: moe_s.number("routed_scale")?,
            bias_space: BiasSpace::of(text(&moe_s, "router_bias_space")?)
                .ok_or_else(|| moe_s.bad("router_bias_space", "must be \"score\" or \"logit\""))?,
        };
        if moe.top_k > moe.n_expert {
            return Err(moe_s.bad(
                "num_experts_per_tok",
                &format!("is {}, above the {} experts", moe.top_k, moe.n_expert),
            ));
        }

        let residual = Section::<Error>::new(root.field("residual")?, "params.json residual")?;
        residual.check(&[RESIDUAL])?;
        let wide_s = Section::<Error>::new(
            residual.field("wide_residual")?,
            "params.json residual.wide_residual",
        )?;
        wide_s.check(&[WIDE])?;
        let retention = Section::<Error>::new(
            wide_s.field("retention")?,
            "params.json residual.wide_residual.retention",
        )?;
        retention.check(&[RETENTION])?;
        let wide = Wide {
            streams: count(&wide_s, "num_residuals")?,
            fp32: params.get("residual_in_fp32").is_some() && flag(&root, "residual_in_fp32")?,
        };
        let max_forget: f32 = retention.number("max_forget")?;
        if !(max_forget > 0.0 && max_forget < 1.0) {
            return Err(retention.bad("max_forget", "must be above 0 and below 1"));
        }

        let scaled = match params.get("quantization") {
            None => false,
            Some(section) => {
                Section::<Error>::new(section, "params.json quantization")?
                    .check(&[QUANTIZATION])?;
                true
            }
        };
        Section::<Error>::new(root.field("converted")?, "params.json converted")?
            .check(&[CONVERTED])?;

        // `mtp: null` is a folder with no next-token block (a text-only cut of the model): the header then names none.
        let mtp = match root.field("mtp")? {
            Json::Null => None,
            value => {
                let mtp_s = Section::<Error>::new(value, "params.json mtp")?;
                mtp_s.check(&[MTP])?;
                let (mtp_indexer, mtp_fp8_kv_cache) = dsa(
                    &Section::new(mtp_s.field("dsa")?, "params.json mtp.dsa")?,
                    None,
                )?;
                if mtp_indexer != attn.indexer {
                    return Err(mtp_s.bad(
                        "dsa",
                        &format!(
                            "is {mtp_indexer:?}, the trunk's {:?}: the draft block runs the \
                             trunk's indexer",
                            attn.indexer
                        ),
                    ));
                }
                Some(Mtp {
                    depth: count(&mtp_s, "depth")?,
                    fp8_kv_cache: mtp_fp8_kv_cache,
                    shortcut: value.get("shortcut_moe").is_some() && flag(&mtp_s, "shortcut_moe")?,
                })
            }
        };

        let blocks = layout.blocks().len();
        let drafts = usize::from(mtp.is_some());
        let hp = Hparams {
            n_layer: blocks + drafts,
            n_trunk: blocks,
            n_nextn: drafts,
            n_embd: count(&root, "dim")?,
            n_ctx: count(&root, "max_position_embeddings")?,
            n_vocab: count(&root, "vocab_size")?,
            rms_eps: root.number("norm_eps")?,
            layout,
            gdp,
            attn,
            dense_ff: count(&root, "hidden_dim")?,
            clamp_scale: root.number("squared_relu_tanh_clamp_scale")?,
            moe,
            wide,
            logits_fp32: flag(&root, "unemb_logits_in_fp32")?,
            mtp,
        };
        let mut keys = hp.keys().map_err(|e| Error::Refused(e.to_string()))?;
        // `moe.renorm_strategy` is `NORMALIZED_SIGMOID` (checked above), which the header
        // spells as the sigmoid router (`expert_gating_func`) and the renormalized weights.
        keys.sort_by(|a, b| a.0.cmp(&b.0));
        let vocab = hf::vocab::Config::parse(&json!({
            "model_type": MODEL_TYPE,
            "vocab_size": hp.n_vocab,
        }))?;
        Ok(Self {
            hp,
            vocab,
            keys,
            words: Words::Eight,
            max_forget,
            scaled,
        })
    }

    /// Six-bit words for the folder whose params have a `quantization` section, the one their loss
    /// is measured on; another keeps its eight.
    fn for_six(self) -> Self {
        Checkpoint {
            words: if self.scaled { Words::Six } else { self.words },
            ..self
        }
    }

    fn architecture(&self) -> &'static str {
        ARCHITECTURE
    }

    fn module_class(&self, _module: &str) -> Option<ModuleClass> {
        None
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<Self::Step>, Error> {
        let mut out = Mapping {
            tensors: BTreeMap::new(),
            skipped: BTreeMap::new(),
        };
        // The routed experts of a block, by projection: expert id to its (name, shape).
        let mut stacks: BTreeMap<(usize, &str), Experts<'_>> = BTreeMap::new();
        for &(name, shape) in tensors {
            if let Some(why) = skip_reason(name) {
                out.skipped.insert(name.to_string(), why.to_string());
                continue;
            }
            if !super::trunk::sized(shape) {
                return Err(refuse(
                    name,
                    format!("shape {shape:?} is empty, zero, or overflows usize"),
                ));
            }
            match self.place(name)? {
                Place::Tensor { to, how, origin } => {
                    let how = match how {
                        How::Scaled if !self.scaled => How::Fit,
                        how => how,
                    };
                    let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
                    let stem = to.strip_prefix("blk.").map_or(to.as_str(), |t| {
                        t.split_once('.').map_or(t, |(_, stem)| stem)
                    });
                    let want = roles::dims(&self.hp, stem)
                        .ok_or_else(|| refuse(name, format!("{to} has no dims in the params")))?;
                    if dims != want {
                        return Err(refuse(
                            name,
                            format!(
                                "shape {shape:?}, the params give {:?}",
                                want.iter().rev().collect::<Vec<_>>()
                            ),
                        ));
                    }
                    let mapped = Mapped {
                        sources: vec![name.to_string()],
                        role: how.role(self.words),
                        steps: match how {
                            How::Logit(factor) => vec![self.step(factor)],
                            _ => vec![],
                        },
                        dims,
                        origin,
                    };
                    if let Some(prev) = out.tensors.insert(to, mapped) {
                        return Err(refuse(
                            &prev.sources[0],
                            "maps to a mistral5 name another tensor has",
                        ));
                    }
                }
                Place::Expert {
                    block,
                    projection,
                    id,
                } => {
                    if stacks
                        .entry((block, projection))
                        .or_default()
                        .insert(id, (name, shape))
                        .is_some()
                    {
                        return Err(refuse(name, "an expert twice"));
                    }
                }
            }
        }
        for ((block, projection), by_id) in stacks {
            let (sources, dims) = expert_stack(&by_id, self.hp.moe.n_expert)
                .map_err(|e| refuse(&format!("block {block} {projection}"), e.to_string()))?;
            let (stem, expected) = if projection == "w1" {
                (
                    names::FFN_UP_EXPS,
                    roles::dims(&self.hp, names::FFN_UP_EXPS),
                )
            } else {
                (
                    names::FFN_DOWN_EXPS,
                    roles::dims(&self.hp, names::FFN_DOWN_EXPS),
                )
            };
            let dims: Vec<u64> = dims.into_iter().map(|d| d as u64).collect();
            if Some(&dims) != expected.as_ref() {
                return Err(refuse(
                    &sources[0],
                    format!("dims {dims:?}, the params give {expected:?} for {stem}"),
                ));
            }
            out.tensors.insert(
                names::block_tensor(block, stem),
                Mapped {
                    sources,
                    role: Use::Matrix(Plain::Q8_0),
                    steps: vec![],
                    dims,
                    origin: Origin::Stack {
                        ty: GgmlType::MXFP4_ROWS,
                        layout: StackLayout::Planes,
                    },
                },
            );
        }
        self.complete(&out)?;
        Ok(out)
    }

    fn mover(&self, name: &str, steps: &[Self::Step]) -> Option<part::Step> {
        (!steps.is_empty()).then(|| {
            let (name, steps) = (name.to_string(), steps.to_vec());
            Box::new(move |n: &mut Normal| steps.iter().try_for_each(|s| s.apply(&name, n)))
                as part::Step
        })
    }

    fn header(
        &self,
        _planned: &[(&str, &[u64])],
        _folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error> {
        Ok(super::trunk::header(ARCHITECTURE, &self.keys))
    }

    fn vocab(&self) -> &VocabSpec {
        &self.vocab
    }

    /// The consolidated folder carries no quantization config of its own: its routed experts are
    /// the one MXFP4 module class.
    fn quant_config(&self, _dir: &Path) -> Result<Config, Error> {
        Ok(Config::parse(
            &json!({ "quantization_config": { "quant_method": "mxfp4" } }),
            None,
        )?)
    }
}

/// [`Checkpoint`] with every BF16 matrix in the folder's own words, none fitted to MXFP8: what the
/// taps dumped over the stored weights are compared with (`gate_mistral5_body`'s stored arm). No
/// load of a model opens it.
#[derive(Debug)]
pub struct Stored(Checkpoint);

impl FolderMap for Stored {
    type Step = <Checkpoint as FolderMap>::Step;

    const MODEL_TYPES: &'static [&'static str] = Checkpoint::MODEL_TYPES;

    fn parse(config: &Json) -> Result<Self, Error> {
        Ok(Stored(Checkpoint {
            words: Words::Stored,
            ..Checkpoint::parse(config)?
        }))
    }

    fn architecture(&self) -> &'static str {
        self.0.architecture()
    }

    fn module_class(&self, module: &str) -> Option<ModuleClass> {
        self.0.module_class(module)
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<Self::Step>, Error> {
        self.0.map(tensors)
    }

    fn mover(&self, name: &str, steps: &[Self::Step]) -> Option<part::Step> {
        self.0.mover(name, steps)
    }

    fn header(
        &self,
        planned: &[(&str, &[u64])],
        folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error> {
        self.0.header(planned, folder)
    }

    fn vocab(&self) -> &VocabSpec {
        self.0.vocab()
    }

    fn quant_config(&self, dir: &Path) -> Result<Config, Error> {
        self.0.quant_config(dir)
    }
}

/// Where a checkpoint tensor goes.
enum Place {
    /// One header tensor.
    Tensor {
        to: String,
        how: How,
        origin: Origin,
    },
    /// One expert's matrix of block `block`'s stack `projection`.
    Expert {
        block: usize,
        projection: &'static str,
        id: usize,
    },
}

impl Checkpoint {
    /// The step that makes `factor` of this checkpoint's logits.
    fn step(&self, factor: Factor) -> Step {
        match factor {
            Factor::Read => Step::Read,
            Factor::Write => Step::Write,
            Factor::Keep => Step::Keep {
                max_forget: self.max_forget,
            },
            Factor::Rate => Step::Rate,
        }
    }

    /// The header tensor of the checkpoint tensor `name`, or its refusal.
    fn place(&self, name: &str) -> Result<Place, Error> {
        let model = |to: String, how: How, origin: Origin| Place::Tensor { to, how, origin };
        match name {
            "tok_embeddings.weight" => {
                return Ok(model(
                    names::token_embd(),
                    How::Bf16,
                    Origin::File(GgmlType::BF16),
                ));
            }
            "output.weight" => return Ok(model(names::output(), How::Head, Origin::Made)),
            "norm.weight" => return Ok(model(names::output_norm(), How::F32, Origin::Made)),
            "wide_residual_readout.read_logit" => {
                return Ok(model(
                    names::output_conn_read(),
                    How::Logit(Factor::Read),
                    Origin::Made,
                ));
            }
            _ => {}
        }
        if let Some(module) = name.strip_suffix(".qscale_weight") {
            // A scale the plan placed beside its weight is that weight's companion and never
            // reaches the map; one that does is no companion.
            return Err(refuse(
                name,
                format!(
                    "a qscale_weight no placed weight claims: {module}.weight is missing or not \
                     BF16, or this is not one F32 a 32 values of each of its rows"
                ),
            ));
        }
        let hp = &self.hp;
        if let Some(rest) = name.strip_prefix("mtp_") {
            let draft = hp.n_trunk;
            let to = |stem: &str| names::block_tensor(draft, stem);
            let found = match rest {
                "linear.weight" => Some((names::NEXTN_EH_PROJ, How::Scaled)),
                "norm.weight" => Some((names::NEXTN_SHARED_HEAD_NORM, How::F32)),
                "norm_e.weight" => Some((names::NEXTN_ENORM, How::F32)),
                "norm_h.weight" => Some((names::NEXTN_HNORM, How::F32)),
                _ => None,
            };
            if let Some((stem, how)) = found {
                return Ok(model(to(stem), how, Origin::Made));
            }
            let (id, rest) = rest
                .strip_prefix("layers.")
                .and_then(|r| r.split_once('.'))
                .ok_or_else(|| refuse(name, "not a mistral5 tensor"))?;
            if id != "0" {
                return Err(refuse(
                    name,
                    format!("next-token layer {id}: the params carry one (mtp.n_layers 1)"),
                ));
            }
            if let Some(expert) = expert_of(rest) {
                let (id, projection) = expert.map_err(|why| refuse(name, why))?;
                return Ok(Place::Expert {
                    block: draft,
                    projection,
                    id,
                });
            }
            return match find(&[MIXER_NORM, DSA_ROWS, FFN_NORM, MOE_ROWS], rest) {
                Some((names::SHORTCUT_NORM, _)) if !hp.mtp.is_some_and(|m| m.shortcut) => {
                    Err(refuse(
                        name,
                        "the params give the next-token block no shortcut (mtp.shortcut_moe): its \
                         routed branch reads the feed-forward block's row",
                    ))
                }
                Some((stem, how)) => Ok(model(to(stem), how, Origin::Made)),
                None => Err(refuse(
                    name,
                    "not a tensor of the next-token block (an attention mixer and a MoE block on \
                     one stream)",
                )),
            };
        }
        let (l, rest) = name
            .strip_prefix("layers.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(l, rest)| Some((l.parse::<usize>().ok()?, rest)))
            .ok_or_else(|| refuse(name, "not a mistral5 tensor"))?;
        let owner = hp.layout.owner(l).ok_or_else(|| {
            refuse(
                name,
                format!(
                    "layer {l} is past the pattern's {} sublayers",
                    hp.layout.sublayers()
                ),
            )
        })?;
        let (b, found, why) = match owner {
            Owner::Empty => {
                return Err(refuse(
                    name,
                    format!(
                        "layer {l} is an E sublayer, which holds no tensor: its block's MoE \
                         tensors sit under the mixer's index"
                    ),
                ));
            }
            Owner::Dense(b) => (
                b,
                find(&[DENSE_ROWS, FFN_NORM, FFN_CONN], rest),
                "a dense feed-forward block's",
            ),
            Owner::Mixer(b) => {
                let block = &hp.layout.blocks()[b];
                let mixer = match block.mixer {
                    model::arch::mistral5::spec::Mixer::Gdp => GDP_ROWS,
                    model::arch::mistral5::spec::Mixer::Dsa => DSA_ROWS,
                };
                if let Some(expert) = expert_of(rest) {
                    if block.ffn != Ffn::Moe {
                        return Err(refuse(
                            name,
                            format!("layer {l}'s block has no MoE, an expert is not its tensor"),
                        ));
                    }
                    let (id, projection) = expert.map_err(|why| refuse(name, why))?;
                    return Ok(Place::Expert {
                        block: b,
                        projection,
                        id,
                    });
                }
                let found =
                    find(&[MIXER_NORM, MIXER_CONN, mixer], rest).or_else(|| match block.ffn {
                        Ffn::Moe => find(&[FFN_NORM, FFN_CONN, MOE_ROWS], rest),
                        _ => None,
                    });
                (b, found, "a mixer's (or its MoE block's)")
            }
        };
        match found {
            Some((stem, how)) => Ok(model(names::block_tensor(b, stem), how, Origin::Made)),
            None => Err(refuse(
                name,
                format!("not {why} tensor of layer {l}'s block"),
            )),
        }
    }

    /// Every tensor the params give the header is mapped: the first one missing is refused by
    /// name.
    fn complete(&self, out: &Mapping<Step>) -> Result<(), Error> {
        for (name, _) in self.hp.tensors() {
            if !out.tensors.contains_key(&name) {
                return Err(refuse(
                    &name,
                    "is a tensor of the header's blocks and the folder has none to make it",
                ));
            }
        }
        Ok(())
    }
}

/// The expert id and projection (`w1` or `w2`) of `rest` (past `layers.N.`) when it is an expert's
/// weight; `None` for a name that is not an expert's, an error for one that is a malformed one.
fn expert_of(rest: &str) -> Option<Result<(usize, &'static str), String>> {
    let tail = rest.strip_prefix("experts.")?;
    let parsed = tail.split_once('.').and_then(|(id, projection)| {
        let id = id.parse::<usize>().ok()?;
        match projection {
            "w1.weight" => Some((id, "w1")),
            "w2.weight" => Some((id, "w2")),
            _ => None,
        }
    });
    Some(parsed.ok_or_else(|| "not an expert's w1.weight or w2.weight".to_string()))
}
