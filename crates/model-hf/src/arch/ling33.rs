//! Ling 3.3's checkpoint folder (`model_type: bailing_moe_v3_vl`) in the names, layouts and keys of a
//! `bailingmoe3` GGUF, llama.cpp's form of the family (`conversion/bailingmoe3.py`;
//! [`model::arch::ling33`] reads it), for `prepare` and `bloomery-quantize --hf`.
//!
//! [`Checkpoint::table`] is the whole map: every tensor a folder of the config stores, its shape and
//! type, and what it becomes. A folder that lacks one of its tensors, holds one at another shape or
//! holds one more is refused by the tensor's name.
//!
//! - **Values.** The projections are FP8 (E4M3) with one F32 scale a 128×128 block, a
//!   `weight_scale_inv` grid beside each that a value is multiplied by, whatever its name says. They
//!   are kept as [`gguf::GgmlType::FP8_B128`], the values as stored, for the quantizer to read. What the
//!   checkpoint leaves BF16 stays BF16 (the embedding, the head, `b_proj`, the latent layers' gate and
//!   per-head up-projections) or is F32 (the norms, the convolutions, the router and the whole
//!   indexer, which llama.cpp's quantizer never touches).
//! - **The roped rows.** The checkpoint ropes neighbouring rows; llama.cpp ropes a head's halves.
//!   `attn_q_b` and `attn_kv_a_mqa` hold their 64 roped rows a head as the pairs' first rows, then
//!   their second ones: [`Move::undo`] of the move the reader's load makes. The indexer keeps the
//!   checkpoint's order.
//! - **The per-head up-projections** `w_kc` `[64, 128, 512]` and `w_vc` `[64, 512, 128]` are written
//!   with each head transposed.
//! - **The decay's rates** are `+exp(A_log)`, a `[1, 64]` tensor.
//! - **The vision tower** (`model.visual.`, `linear_proj.`) is skipped.
//!
//! The block draft the publisher ships beside it is a folder and a map of its own ([`dspark`]).

use std::collections::BTreeMap;

use gguf::arch::bailingmoe3::{ARCH, PRE};
use gguf::{GgmlType, Value};
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::ModuleClass;
use hf::schema::{Fields, Rule::*, Type};
use model::arch::ling33::names;
use model::arch::ling33::rows::Move;
use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::section::Section;
use super::trunk;
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, Stored, VocabSpec, refuse};
use crate::part;

pub mod dspark;
#[cfg(test)]
mod tests;

/// `expert_gating_func`'s sigmoid router, llama.cpp's `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const SIGMOID: u32 = 2;

/// The rows and the columns one scale of an FP8 weight covers.
const SCALE_BLOCK: usize = 128;

/// Where the vision tower's tensors and its projector's sit.
const VISION: [&str; 2] = ["model.visual.", "linear_proj."];

const TRAINING: &str = "acts in training only";
const VIDEO: &str = "lays out a video's frames, which the skipped vision tower reads";
const OFF: &str = "a setting of a switch this map holds off";

/// The rule of an id that marks an image's or a video's place in the text.
const MEDIA: hf::schema::Rule = Ignore(
    Type::Number,
    "marks a place the skipped vision tower fills; the vocabulary holds the token by its text",
);

/// `config.json`'s top-level keys.
const ROOT: &Fields = &[
    (
        "architectures",
        Need(r#"[["BailingMoeV3VLForConditionalGeneration"]]"#),
    ),
    ("model_type", Need(r#"["bailing_moe_v3_vl"]"#)),
    ("text_config", Read),
    ("quantization_config", Read),
    trunk::HEAD_OWN,
    trunk::DTYPE,
    ("norm_query_embeds", Only("[false]")),
    (
        "vision_config",
        Ignore(Type::Object, "the vision tower, which the map skips"),
    ),
    ("image_token_id", MEDIA),
    ("video_token_id", MEDIA),
    ("vision_start_token_id", MEDIA),
    ("vision_end_token_id", MEDIA),
    ("video_start_token_id", MEDIA),
    ("video_end_token_id", MEDIA),
];

/// `text_config`'s keys. A switch that changes what a layer computes is held to the one value the
/// described layers run; where the publisher's configuration class has another default, the key must be
/// there.
const TEXT: &Fields = &[
    ("model_type", Need(r#"["bailing_hybrid"]"#)),
    ("num_hidden_layers", Read),
    ("max_position_embeddings", Read),
    ("hidden_size", Read),
    ("vocab_size", Read),
    ("rms_norm_eps", Read),
    ("hidden_act", Need(r#"["silu"]"#)),
    ("num_attention_heads", Read),
    // One key head a query head: every head has its own keys, whatever the mixer.
    ("num_key_value_heads", Read),
    // Which layers are delta ones (1) and which latent ones (0).
    ("layer_group_size", Read),
    // The delta layers: a full-rank decay in its bounded form, convolutions with SiLU, a norm a head.
    ("head_dim", Read),
    ("no_kda_lora", Need("[true]")),
    ("use_kda_lora", Only("[false]")),
    ("kda_safe_gate", Need("[true]")),
    ("kda_lower_bound", Read),
    ("short_conv_kernel_size", Read),
    ("linear_silu", Need("[true]")),
    ("group_norm_size", Need("[1]")),
    // The latent layers: roped, with one output gate value a head.
    ("use_mla_nope", Need("[false]")),
    ("q_lora_rank", Read),
    ("kv_lora_rank", Read),
    ("qk_head_dim", Read),
    ("qk_nope_head_dim", Read),
    ("qk_rope_head_dim", Read),
    ("v_head_dim", Read),
    ("rotary_dim", Read),
    ("rope_theta", Read),
    ("rope_scaling", Only("[null]")),
    ("mrope_section", Read),
    ("rope_interleave", Need("[true]")),
    (
        "gated_attention_proj_granularity_type",
        Need(r#"["head_wise"]"#),
    ),
    (
        "partial_rotary_factor",
        Ignore(
            Type::Number,
            "the publisher's rope sets it to 1 over the qk_rope_head_dim values",
        ),
    ),
    ("use_qk_norm", Only("[true]")),
    // Their indexer: pools weighted by a gate, a LayerNorm over the pooled key, the rope of pairs.
    ("index_n_heads", Read),
    ("index_head_dim", Read),
    ("index_topk", Read),
    ("index_compress_ratio", Read),
    ("index_weighted_pooling", Need("[true]")),
    ("index_kpool_always_select_tail", Only("[true]")),
    ("index_k_norm_type", Need(r#"["LayerNorm"]"#)),
    ("index_k_norm_eps", Read),
    ("indexer_rope_interleave", Need("[true]")),
    // The feed-forward blocks: a dense lead, then routed ones of grouped experts and one shared.
    ("intermediate_size", Read),
    ("first_k_dense_replace", Read),
    ("moe_intermediate_size", Read),
    ("moe_shared_expert_intermediate_size", Read),
    ("num_experts", Read),
    ("num_shared_experts", Need("[1]")),
    ("num_experts_per_tok", Read),
    ("n_group", Read),
    ("topk_group", Read),
    ("norm_topk_prob", Need("[true]")),
    ("routed_scaling_factor", Read),
    ("score_function", Need(r#"["sigmoid"]"#)),
    ("scoring_func", Need(r#"["sigmoid"]"#)),
    ("topk_method", Need(r#"["noaux_tc"]"#)),
    ("router_dtype", Only(r#"["fp32"]"#)),
    ("moe_router_enable_expert_bias", Need("[true]")),
    // Each layer's bound on the activation of its routed experts and of its shared one.
    ("expert_swiglu_limit_list", Read),
    ("share_expert_swiglu_limit_list", Read),
    // What this map has no layer for.
    ("use_latent_moe", Only("[false]")),
    ("use_attention_residual", Only("[false]")),
    ("use_power_adaptive_activation", Only("[false]")),
    ("num_nextn_predict_layers", Only("[0]")),
    ("mtp_use_kda", Only("[false]")),
    ("use_nGPT", Only("[false]")),
    ("value_norm", Only("[false]")),
    ("up_proj_norm", Only("[false]")),
    ("use_bias", Only("[false]")),
    ("use_qkv_bias", Only("[false]")),
    ("latent_moe_scale_factor", Ignore(Type::Number, OFF)),
    ("latent_moe_route_on_latent", Ignore(Type::Bool, OFF)),
    ("attention_residual_block_size", Ignore(Type::Number, OFF)),
    ("attn_res_split_attn_mlp", Ignore(Type::Bool, OFF)),
    ("power_adaptive_m", Ignore(Type::Number, OFF)),
    ("mtp_loss_scaling_factor", Ignore(Type::Number, TRAINING)),
    // The tokenizer's ids, which `hf::vocab::Config` reads.
    ("bos_token_id", Read),
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    trunk::HEAD_OWN,
    trunk::DTYPE,
    ("embedding_dropout", Ignore(Type::Number, TRAINING)),
    ("attention_dropout", Ignore(Type::Number, TRAINING)),
    ("output_dropout", Ignore(Type::Number, TRAINING)),
    ("seq_aux", Ignore(Type::Bool, TRAINING)),
    (
        "initializer_range",
        Ignore(Type::Number, "initializes weights the checkpoint holds"),
    ),
    (
        "output_router_logits",
        Ignore(
            Type::Bool,
            "returns the router logits beside an unchanged output",
        ),
    ),
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
    (
        "max_window_layers",
        Ignore(
            Type::Number,
            "a sliding window's layers; no layer of the publisher's code has a window",
        ),
    ),
    ("use_interleaved_frame_timestamp", Ignore(Type::Bool, VIDEO)),
];

/// A move of a normalized tensor into the file's layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// The rows of a matrix from the checkpoint's roped pairs to the file's halves.
    Rows(Move),
    /// Each head's BF16 matrix of a `[heads, rows, cols]` tensor transposed.
    TransposeHeads,
    /// `+exp(x)` of an F32 vector, computed in f64 and rounded once, as one column.
    Exp,
    /// The same values under other dims, ggml order.
    Dims(Vec<u64>),
}

impl Step {
    /// Move `t`, the normalized source of the tensor `name`, into the layout. A source of another
    /// shape or type than the move reads is refused with why, and `t` is then as it was.
    pub fn apply(&self, name: &str, t: &mut Normal) -> Result<(), String> {
        let why = |what: &str| {
            format!(
                "{name}: {self:?} {what}, not type {} dims {:?} of {} bytes",
                t.type_id,
                t.dims,
                t.bytes.len()
            )
        };
        let is = |ty: GgmlType| t.type_id == ty.as_u32();
        let count = |dims: &[u64]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        };
        match self {
            Step::Rows(mv) => {
                // A row of either type is whole blocks, each with its own scale: it moves as bytes.
                let (Move::HalvesToPairs { head, .. } | Move::HeadToTail { head, .. }) = *mv;
                let row = match t.dims[..] {
                    [cols, rows] if is(GgmlType::FP8_B128) || is(GgmlType::BF16) => count(&[rows])
                        .filter(|&rows| {
                            rows > 0
                                && rows.is_multiple_of(head)
                                && cols > 0
                                && t.bytes.len().is_multiple_of(rows)
                        })
                        .map(|rows| t.bytes.len() / rows),
                    _ => None,
                };
                let row = row.ok_or_else(|| why("reads whole heads of FP8_B128 or BF16 rows"))?;
                t.bytes = mv.undo(&t.bytes, row);
            }
            Step::TransposeHeads => {
                let [cols, rows, heads] = t.dims[..] else {
                    return Err(why("reads one BF16 matrix a head"));
                };
                let sizes = count(&t.dims).and_then(|n| n.checked_mul(2));
                if !is(GgmlType::BF16) || sizes != Some(t.bytes.len()) || t.bytes.is_empty() {
                    return Err(why("reads one BF16 matrix a head"));
                }
                let (c, r) = (cols as usize, rows as usize);
                let mut out = Vec::with_capacity(t.bytes.len());
                for head in t.bytes.chunks_exact(r * c * 2) {
                    for col in 0..c {
                        for row in 0..r {
                            let at = (row * c + col) * 2;
                            out.extend_from_slice(&head[at..at + 2]);
                        }
                    }
                }
                t.bytes = out;
                t.dims = vec![rows, cols, heads];
            }
            Step::Exp => {
                let [n] = t.dims[..] else {
                    return Err(why("reads one F32 vector"));
                };
                if !is(GgmlType::F32) || count(&[n, 4]) != Some(t.bytes.len()) {
                    return Err(why("reads one F32 vector"));
                }
                let mut out = Vec::with_capacity(t.bytes.len());
                for (i, b) in t.bytes.as_chunks::<4>().0.iter().enumerate() {
                    // The file's rate is the negation of the one the other delta families store.
                    let y = -super::neg_exp(f32::from_le_bytes(*b))
                        .map_err(|e| format!("{name}: {self:?} at {i}: {e}"))?;
                    out.extend_from_slice(&y.to_le_bytes());
                }
                t.bytes = out;
                t.dims = vec![1, n];
            }
            Step::Dims(dims) => {
                if count(dims).is_none() || count(dims) != count(&t.dims) {
                    return Err(why("reads the same number of values"));
                }
                t.dims.clone_from(dims);
            }
        }
        Ok(())
    }
}

/// How a stored tensor is read.
#[derive(Clone, Debug)]
enum How {
    /// A matrix the checkpoint quantizes, its blocks kept.
    Matrix,
    /// A matrix the checkpoint leaves BF16, as stored.
    Stored,
    /// F32, the BF16 values widened.
    Wide,
    /// F32 as stored.
    Float,
    /// A quantized matrix whose heads hold roped rows.
    Roped(Move),
    /// A per-head up-projection.
    Heads,
    /// `A_log`.
    Rate,
    /// A depthwise convolution's taps, llama.cpp's four dims.
    Conv,
}

/// One tensor of [`Checkpoint::table`].
struct Entry {
    /// The stored tensors: one, or a routed stack's experts in order, each of `shape`.
    sources: Vec<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    to: String,
    role: Use,
    steps: Vec<Step>,
    dims: Vec<u64>,
}

/// The config values the map reads, checked, and the header keys they make.
#[derive(Debug)]
pub struct Checkpoint {
    /// Whether each layer is a delta one; the others are latent.
    delta: Vec<bool>,
    /// The layers before the first routed one.
    dense_lead: usize,
    hidden: usize,
    vocab_size: usize,
    heads: usize,
    kda_head: usize,
    conv: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    v_head: usize,
    index_heads: usize,
    index_dim: usize,
    pool: usize,
    dense_ff: usize,
    expert_ff: usize,
    shared_ff: usize,
    experts: usize,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

/// The entries of the per-layer list `key` of `s`, one a layer, each as `read` takes it.
fn per_layer<T>(
    s: &Section<'_, Error>,
    key: &str,
    layers: usize,
    want: &str,
    read: impl Fn(&Json) -> Option<T>,
) -> Result<Vec<T>, Error> {
    let list = s.array(key)?;
    if list.len() != layers {
        return Err(s.bad(
            key,
            &format!(
                "holds {} entries, where num_hidden_layers is {layers}",
                list.len()
            ),
        ));
    }
    list.iter()
        .enumerate()
        .map(|(l, v)| read(v).ok_or_else(|| s.bad(key, &format!("entry {l} is {v}, not {want}"))))
        .collect()
}

impl Checkpoint {
    /// The config `config`, whose top-level keys `root_keys` say.
    fn read(config: &Json, root_keys: &[&Fields]) -> Result<Checkpoint, Error> {
        let root = Section::<Error>::new(config, "config.json")?;
        root.check(root_keys)?;
        let text = Section::<Error>::new(root.field("text_config")?, "text_config")?;
        text.check(&[TEXT])?;
        let n = |key: &str| text.count(key);
        let size = |key: &str| text.count(key).map(|v| v as usize);

        let layers = size("num_hidden_layers")?;
        let delta = per_layer(&text, "layer_group_size", layers, "0 or 1", |v| {
            match v.as_u64() {
                Some(1) => Some(true),
                Some(0) => Some(false),
                _ => None,
            }
        })?;
        if delta.iter().all(|&d| d) || !delta.contains(&true) {
            return Err(text.bad(
                "layer_group_size",
                "names one kind of layer; the family has delta (1) and latent (0) ones",
            ));
        }
        // `null` and 0 are the publisher's two spellings of no bound.
        let clamps = |key: &str| {
            per_layer(&text, key, layers, "a bound of 0 or more", |v| {
                if v.is_null() {
                    return Some(0.0);
                }
                v.as_f64()
                    .map(|v| v as f32)
                    .filter(|v| v.is_finite() && *v >= 0.0)
            })
        };
        let (clamp, clamp_shared) = (
            clamps("expert_swiglu_limit_list")?,
            clamps("share_expert_swiglu_limit_list")?,
        );

        let heads = size("num_attention_heads")?;
        if size("num_key_value_heads")? != heads {
            return Err(text.bad(
                "num_key_value_heads",
                &format!("is not num_attention_heads {heads}: every head has its own keys"),
            ));
        }
        let (nope, roped) = (size("qk_nope_head_dim")?, size("qk_rope_head_dim")?);
        if size("qk_head_dim")? != nope + roped {
            return Err(text.bad(
                "qk_head_dim",
                &format!("is not qk_nope_head_dim {nope} + qk_rope_head_dim {roped}"),
            ));
        }
        if !roped.is_multiple_of(2) || size("rotary_dim")? != roped {
            return Err(text.bad(
                "rotary_dim",
                &format!("is not qk_rope_head_dim {roped}, whole pairs the rope turns"),
            ));
        }
        let index_dim = size("index_head_dim")?;
        if roped >= index_dim {
            return Err(text.bad(
                "index_head_dim",
                &format!("is {index_dim}, no wider than the {roped} values the rope turns"),
            ));
        }
        let (pool, top_k) = (size("index_compress_ratio")?, size("index_topk")?);
        if pool < 2 || !top_k.is_multiple_of(pool) {
            return Err(text.bad(
                "index_compress_ratio",
                &format!(
                    "is {pool}: the indexer keeps index_topk {top_k} positions in whole pools of two \
                     or more"
                ),
            ));
        }
        let bound = text
            .field("kda_lower_bound")?
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v < 0.0)
            .ok_or_else(|| {
                text.bad(
                    "kda_lower_bound",
                    "is not below 0, the bound of the decay's exponent",
                )
            })?;
        let dense_lead = size("first_k_dense_replace")?;
        if dense_lead >= layers {
            return Err(text.bad("first_k_dense_replace", "leaves no routed layer"));
        }
        let (experts, used) = (n("num_experts")?, n("num_experts_per_tok")?);
        let (groups, kept) = (n("n_group")?, n("topk_group")?);
        if !experts.is_multiple_of(groups) || kept > groups {
            return Err(text.bad(
                "n_group",
                &format!(
                    "is {groups}: num_experts {experts} in equal groups, topk_group {kept} of them"
                ),
            ));
        }
        if used > experts / groups * kept {
            return Err(text.bad(
                "num_experts_per_tok",
                "exceeds the experts of the topk_group groups a token keeps",
            ));
        }
        let axes = text
            .array("mrope_section")?
            .iter()
            .map(|v| v.as_u64().and_then(|v| i32::try_from(v).ok()))
            .collect::<Option<Vec<i32>>>()
            .filter(|a| {
                a.len() == 3 && a.iter().map(|&v| i64::from(v)).sum::<i64>() * 2 == roped as i64
            })
            .ok_or_else(|| {
                text.bad(
                    "mrope_section",
                    &format!(
                        "is not three axes sharing the {} pairs of the rope",
                        roped / 2
                    ),
                )
            })?;

        let u = |v: usize| Value::U32(v as u32);
        let floats = |v: &[f32]| Value::Array(v.iter().copied().map(Value::F32).collect());
        let (q_lora, kv_lora) = (size("q_lora_rank")?, size("kv_lora_rank")?);
        let v_head = size("v_head_dim")?;
        let kda_head = size("head_dim")?;
        let conv = size("short_conv_kernel_size")?;
        let (expert_ff, shared_ff) = (
            size("moe_intermediate_size")?,
            size("moe_shared_expert_intermediate_size")?,
        );
        let shared = n("num_shared_experts")?;
        // The cached row of a latent layer is the latent and the roped part beside it, one a position
        // whatever the heads: `key_length` and one key head say that, and the `_mla` pair the heads'
        // own widths. A delta layer caches no row, so it has no key head.
        let key_heads = delta.iter().map(|&d| Value::I32(i32::from(!d))).collect();
        let keys: Vec<(&str, Value)> = vec![
            ("block_count", u(layers)),
            ("context_length", Value::U32(n("max_position_embeddings")?)),
            ("embedding_length", Value::U32(n("hidden_size")?)),
            ("feed_forward_length", Value::U32(n("intermediate_size")?)),
            ("attention.head_count", u(heads)),
            ("attention.head_count_kv", Value::Array(key_heads)),
            ("rope.freq_base", Value::F32(text.number("rope_theta")?)),
            (
                "attention.layer_norm_rms_epsilon",
                Value::F32(text.number("rms_norm_eps")?),
            ),
            ("expert_count", Value::U32(experts)),
            ("expert_used_count", Value::U32(used)),
            ("expert_group_count", Value::U32(groups)),
            ("expert_group_used_count", Value::U32(kept)),
            ("expert_gating_func", Value::U32(SIGMOID)),
            ("attention.key_length", u(kv_lora + roped)),
            // The config's one `head_dim`, as the converter's common part writes it.
            ("attention.value_length", u(kda_head)),
            ("vocab_size", Value::U32(n("vocab_size")?)),
            ("ssm.conv_kernel", u(conv)),
            ("kda.head_dim", u(kda_head)),
            ("kda.safe_gate", Value::Bool(true)),
            ("kda.gate_lower_bound", Value::F32(bound)),
            ("attention.q_lora_rank", u(q_lora)),
            ("attention.kv_lora_rank", u(kv_lora)),
            ("rope.dimension_count", u(roped)),
            ("attention.key_length_mla", u(nope + roped)),
            ("attention.value_length_mla", u(v_head)),
            (
                "attention.indexer.head_count",
                Value::U32(n("index_n_heads")?),
            ),
            ("attention.indexer.key_length", u(index_dim)),
            ("attention.indexer.top_k", u(top_k)),
            ("attention.indexer.kpool", u(pool)),
            ("attention.indexer.kpool_select_tail", Value::Bool(true)),
            (
                "attention.layer_norm_epsilon",
                Value::F32(text.number("index_k_norm_eps")?),
            ),
            ("expert_feed_forward_length", u(expert_ff)),
            ("expert_shared_feed_forward_length", u(shared_ff)),
            ("expert_shared_count", Value::U32(shared)),
            ("leading_dense_block_count", u(dense_lead)),
            (
                "expert_weights_scale",
                Value::F32(text.number("routed_scaling_factor")?),
            ),
            ("expert_weights_norm", Value::Bool(true)),
            ("swiglu_clamp_exp", floats(&clamp)),
            ("swiglu_clamp_shexp", floats(&clamp_shared)),
            (
                "rope.dimension_sections",
                // A fourth axis no model here has, as llama.cpp's converters pad the list.
                Value::Array(axes.into_iter().chain([0]).map(Value::I32).collect()),
            ),
        ];
        Ok(Checkpoint {
            delta,
            dense_lead,
            hidden: size("hidden_size")?,
            vocab_size: size("vocab_size")?,
            heads,
            kda_head,
            conv,
            q_lora,
            kv_lora,
            nope,
            rope: roped,
            v_head,
            index_heads: size("index_n_heads")?,
            index_dim,
            pool,
            dense_ff: size("intermediate_size")?,
            expert_ff,
            shared_ff,
            experts: experts as usize,
            vocab: hf::vocab::Config::parse(config)?.with_pre(PRE)?,
            keys: keys.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        })
    }

    /// The stored tensors `sources`, each of `shape`, read as `how` says into `to`.
    fn entry(&self, sources: Vec<String>, shape: &[usize], how: How, to: String) -> Entry {
        let mut dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        if sources.len() > 1 {
            dims.push(sources.len() as u64);
        }
        let blocks = Use::Matrix(Plain::Q8_0);
        let wide = Use::Matrix(Plain::F32);
        let bf16 = Use::Matrix(Plain::Bf16);
        let (dtype, role, steps) = match how {
            How::Matrix => (Dtype::F8E4M3, blocks, vec![]),
            How::Roped(mv) => (Dtype::F8E4M3, blocks, vec![Step::Rows(mv)]),
            How::Stored => (Dtype::Bf16, bf16, vec![]),
            How::Wide => (Dtype::Bf16, wide, vec![]),
            How::Float => (Dtype::F32, wide, vec![]),
            How::Heads => {
                dims.swap(0, 1);
                (Dtype::Bf16, bf16, vec![Step::TransposeHeads])
            }
            How::Rate => {
                dims.insert(0, 1);
                (Dtype::F32, wide, vec![Step::Exp])
            }
            How::Conv => {
                dims.push(1);
                (Dtype::Bf16, wide, vec![Step::Dims(dims.clone())])
            }
        };
        Entry {
            sources,
            dtype,
            shape: shape.to_vec(),
            to,
            role,
            steps,
            dims,
        }
    }

    /// Every tensor a folder of this config stores but the vision tower's, and what each becomes.
    fn table(&self) -> Vec<Entry> {
        use How::{Conv, Float, Heads, Matrix, Rate, Roped, Wide};
        let e = self.hidden;
        let mut out = vec![
            self.entry(
                vec!["model.word_embeddings.weight".into()],
                &[self.vocab_size, e],
                How::Stored,
                names::token_embd(),
            ),
            self.entry(
                vec!["lm_head.weight".into()],
                &[self.vocab_size, e],
                How::Stored,
                names::output(),
            ),
            self.entry(
                vec!["model.norm.weight".into()],
                &[e],
                Wide,
                names::output_norm(),
            ),
        ];
        for (l, &delta) in self.delta.iter().enumerate() {
            let at = format!("model.layers.{l}.");
            let mut layer = |rest: &str, shape: &[usize], how: How, to: String| {
                out.push(self.entry(vec![format!("{at}{rest}")], shape, how, to));
            };
            layer("input_layernorm.weight", &[e], Wide, names::attn_norm(l));
            layer(
                "post_attention_layernorm.weight",
                &[e],
                Wide,
                names::ffn_norm(l),
            );
            let mut attn = |rest: &str, shape: &[usize], how: How, to: String| {
                layer(&format!("attention.{rest}"), shape, how, to);
            };
            let h = self.heads;
            if delta {
                let d = h * self.kda_head;
                for (proj, to) in [
                    ("q_proj", names::attn_q(l)),
                    ("k_proj", names::attn_k(l)),
                    ("v_proj", names::attn_v(l)),
                    ("f_proj", names::ssm_f_a(l)),
                    ("g_proj", names::ssm_g_a(l)),
                ] {
                    attn(&format!("{proj}.weight"), &[d, e], Matrix, to);
                }
                for part in ['q', 'k', 'v'] {
                    attn(
                        &format!("{part}_conv1d.weight"),
                        &[d, 1, self.conv],
                        Conv,
                        names::ssm_conv1d(l, part),
                    );
                }
                attn("b_proj.weight", &[h, e], How::Stored, names::ssm_beta(l));
                attn("A_log", &[h], Rate, names::ssm_a(l));
                attn("dt_bias", &[d], Float, names::ssm_dt_bias(l));
                attn("o_norm.weight", &[self.kda_head], Wide, names::ssm_norm(l));
                attn("o_proj.weight", &[e, d], Matrix, names::attn_output(l));
            } else {
                let (q, kv, rope) = (self.q_lora, self.kv_lora, self.rope);
                let head = self.nope + rope;
                attn("q_a_proj.weight", &[q, e], Matrix, names::attn_q_a(l));
                attn("q_a_layernorm.weight", &[q], Wide, names::attn_q_a_norm(l));
                attn(
                    "q_b_proj.weight",
                    &[h * head, q],
                    Roped(Move::HalvesToPairs { head, rope }),
                    names::attn_q_b(l),
                );
                attn(
                    "kv_a_proj_with_mqa.weight",
                    &[kv + rope, e],
                    Roped(Move::HalvesToPairs {
                        head: kv + rope,
                        rope,
                    }),
                    names::attn_kv_a_mqa(l),
                );
                attn(
                    "kv_a_layernorm.weight",
                    &[kv],
                    Wide,
                    names::attn_kv_a_norm(l),
                );
                attn("w_kc", &[h, self.nope, kv], Heads, names::attn_k_b(l));
                attn("w_vc", &[h, kv, self.v_head], Heads, names::attn_v_b(l));
                attn("g_proj.weight", &[h, e], How::Stored, names::attn_gate(l));
                attn(
                    "dense.weight",
                    &[e, h * self.v_head],
                    Matrix,
                    names::attn_output(l),
                );
                let (n, d) = (self.index_heads, self.index_dim);
                for (rest, shape, to) in [
                    ("wq_b.weight", vec![n * d, q], names::indexer_attn_q_b(l)),
                    ("wk.weight", vec![d, e], names::indexer_attn_k(l)),
                    ("weights_proj.weight", vec![n, e], names::indexer_proj(l)),
                    ("k_norm.weight", vec![d], names::indexer_k_norm(l)),
                    ("k_norm.bias", vec![d], names::indexer_k_norm_bias(l)),
                    (
                        "wk_gate.weight",
                        vec![d, e],
                        names::indexer_compressor_gate(l),
                    ),
                    (
                        "wk_gate_ape",
                        vec![self.pool, d],
                        names::indexer_compressor_ape(l),
                    ),
                ] {
                    attn(&format!("indexer.{rest}"), &shape, Wide, to);
                }
            }
            if l < self.dense_lead {
                let ff = self.dense_ff;
                layer("mlp.gate_proj.weight", &[ff, e], Matrix, names::ffn_gate(l));
                layer("mlp.up_proj.weight", &[ff, e], Matrix, names::ffn_up(l));
                layer("mlp.down_proj.weight", &[e, ff], Matrix, names::ffn_down(l));
                continue;
            }
            let (ff, n) = (self.shared_ff, self.experts);
            layer("mlp.gate.weight", &[n, e], Wide, names::ffn_gate_inp(l));
            layer("mlp.gate.expert_bias", &[n], Float, names::exp_probs_b(l));
            for (proj, shape, to) in [
                ("gate_proj", [ff, e], names::ffn_gate_shexp(l)),
                ("up_proj", [ff, e], names::ffn_up_shexp(l)),
                ("down_proj", [e, ff], names::ffn_down_shexp(l)),
            ] {
                let rest = format!("mlp.shared_experts.{proj}.weight");
                layer(&rest, &shape, Matrix, to);
            }
            let ff = self.expert_ff;
            for (proj, shape, to) in [
                ("gate_proj", [ff, e], names::ffn_gate_exps(l)),
                ("up_proj", [ff, e], names::ffn_up_exps(l)),
                ("down_proj", [e, ff], names::ffn_down_exps(l)),
            ] {
                let experts = (0..n)
                    .map(|x| format!("{at}mlp.experts.{x}.{proj}.weight"))
                    .collect();
                out.push(self.entry(experts, &shape, Matrix, to));
            }
        }
        out
    }
}

/// Why the map skips the folder tensor `name`; `None` for a name it reads.
fn skip_reason(name: &str) -> Option<&'static str> {
    VISION
        .iter()
        .any(|at| name.starts_with(at))
        .then_some("the vision tower: this map makes the text model alone")
}

impl FolderMap for Checkpoint {
    type Step = Step;

    const MODEL_TYPES: &'static [&'static str] = &["bailing_moe_v3_vl"];

    fn parse(config: &Json) -> Result<Self, Error> {
        Checkpoint::read(config, &[ROOT])
    }

    fn architecture(&self) -> &'static str {
        ARCH
    }

    fn module_class(&self, module: &str) -> Option<ModuleClass> {
        super::module_class(module)
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<Step>, Error> {
        let mut left: BTreeMap<&str, &[usize]> = BTreeMap::new();
        let mut skipped = BTreeMap::new();
        for &(name, shape) in tensors {
            match skip_reason(name) {
                Some(why) => {
                    skipped.insert(name.to_string(), why.to_string());
                }
                None => {
                    left.insert(name, shape);
                }
            }
        }
        let mut tensors = BTreeMap::new();
        for entry in self.table() {
            for source in &entry.sources {
                let shape = left
                    .remove(source.as_str())
                    .ok_or_else(|| refuse(source, "is missing from the folder"))?;
                if shape != entry.shape {
                    return Err(refuse(
                        source,
                        format!("holds {shape:?} where the config gives {:?}", entry.shape),
                    ));
                }
            }
            let made = Mapped {
                sources: entry.sources,
                role: entry.role,
                steps: entry.steps,
                dims: entry.dims,
                origin: Origin::Made,
            };
            tensors.insert(entry.to, made);
        }
        if let Some((name, _)) = left.first_key_value() {
            return Err(refuse(
                name,
                "is a tensor no layer of this config holds: layer_group_size, \
                 first_k_dense_replace and num_hidden_layers say which layers hold which",
            ));
        }
        Ok(Mapping { tensors, skipped })
    }

    fn mover(&self, name: &str, steps: &[Step]) -> Option<part::Step> {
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
        Ok(trunk::header(ARCH, &self.keys))
    }

    fn vocab(&self) -> &VocabSpec {
        &self.vocab
    }

    fn stored(&self) -> Option<Stored> {
        let mut tensors = vec![];
        for entry in self.table() {
            for name in entry.sources {
                if entry.dtype == Dtype::F8E4M3 {
                    let grid = entry.shape.iter().map(|n| n.div_ceil(SCALE_BLOCK));
                    tensors.push((format!("{name}_scale_inv"), Dtype::F32, grid.collect()));
                }
                tensors.push((name, entry.dtype, entry.shape.clone()));
            }
        }
        Some(Stored {
            tensors,
            skips: skip_reason,
        })
    }
}
