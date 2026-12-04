//! Amazon Ergo's checkpoint folder (`model_type: ergo`) in the ergo names, layouts and keys of
//! the ggml-org GGUF (`ggml-org/Ergo-GGUF`, what llama.cpp's `conversion/ergo.py` writes), which
//! [`gguf::arch::ergo`] holds the stem types of.
//!
//! Every tensor maps to one ergo tensor but for these moves:
//! - the fused `attention.wqkv.weight` is `blk.L.attn_qkv.weight` as stored, its rows the query
//!   heads, then the key heads, then the value heads;
//! - a gated residual's two F32 vectors are two tensors: `post_attention_norm.weight` is the
//!   stored norm times `σ(w)` and `attn_resid_scale.weight` is `sqrt(1 + σ(w)) · exp(−½ softplus(w))`
//!   of the stored `post_attention_residual.scale` `w` ([`Step::GateNorm`], [`Step::GateScale`]),
//!   as the converter folds them; the feed-forward pair makes `post_ffw_norm.weight` and
//!   `ffn_resid_scale.weight`;
//! - `feed_forward.gate_kernel`, `shared_up_proj` and `shared_down_proj` are stored `[in, out]`
//!   and written `[out, in]` ([`Step::Transpose`]); the router as F32, the checkpoint's BF16
//!   widened exactly;
//! - a routed block's experts are one bare 3-D tensor a projection, every expert's E2M1 pairs
//!   `[experts, rows, in/2]` beside an E8M0 scale plane `[experts, rows, in/32]`
//!   ([`hf::quant_config::Format::Mxfp4Stacked`]), the stack `ffn_{up,down}_exps.weight` in the
//!   OCP MXFP4 blocks, expert after expert.
//!
//! The formats are the quantization config's (`quant_method: mxfp4`: the routed planes, and
//! nothing else is quantized): the attention, the head, the dense block's and the shared expert's
//! matrices BF16, the token embedding F32, every norm, bias and vector F32. A matrix the map
//! reads as Q8_0 is the checkpoint's BF16 where no rewrite asks for Q8_0. The embedding is read as
//! Q8_0 too, and the reader holds no F32 for it ([`gguf::arch::ergo`]): `prepare` writes it Q8_0
//! under `BLOOMERY_PREPARE_Q8=1` and refuses it by name without, and the quantizer's source
//! ([`crate::folder::Options::source`]) keeps the checkpoint's F32 for the quantizer to write in
//! its file type.
//!
//! The header's keys are the ggml-org file's, by the table [`ROOT`] reads: every config key is
//! read into a header key, fixed to the value the program assumes (a folder of another value is
//! refused by name) or ignored with its reason. The file states no vocabulary size and no rope
//! dimension count, as the converter writes neither. The vocabulary is the folder's
//! `tokenizer.model` as the converter writes it ([`hf::vocab::VocabSpec::with_spm`]).

use std::collections::BTreeMap;

use gguf::arch::ergo::ARCH as ARCHITECTURE;
use gguf::{GgmlType, Value};
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::ModuleClass;
use hf::schema::{Fields, Rule::*, Type};
use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::section::Section;
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, Stored, VocabSpec, refuse};
use crate::part;

/// `expert_gating_func`'s sigmoid router, llama.cpp's `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const SIGMOID: u32 = 2;

/// The one shared expert a block holds.
const SHARED: u32 = 1;

/// A pack's scale covers this many values.
pub const MXFP4_BLOCK: usize = 32;

/// `config.json`'s keys. A key the program fixes holds that value alone; a key it does not run is
/// ignored with the reason no result depends on it.
const ROOT: &Fields = &[
    ("architectures", Need(r#"[["ErgoForCausalLM"]]"#)),
    ("model_type", Need(r#"["ergo"]"#)),
    ("quantization_config", Read),
    // The tokenizer's ids and the vocabulary.
    ("vocab_size", Read),
    ("bos_token_id", Read),
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    // The trunk.
    ("hidden_size", Read),
    ("num_hidden_layers", Read),
    ("num_attention_heads", Read),
    ("num_key_value_heads", Read),
    ("head_dim", Read),
    ("max_position_embeddings", Read),
    ("rms_norm_eps", Read),
    ("rope_theta", Read),
    ("local_attention_window", Read),
    ("global_attention_every_n_layers", Read),
    // The reference applies no scale to the full layers' scores; a file of one is not read.
    ("global_attention_scale", Need("[null]")),
    ("tie_word_embeddings", Need("[false]")),
    // The dense first block and the routed blocks.
    ("num_dense_blocks", Read),
    ("first_dense_intermediate_size", Read),
    ("moe_intermediate_size", Read),
    ("intermediate_size", Read),
    ("num_experts", Read),
    ("num_experts_per_tok", Read),
    ("shared_intermediate_size", Read),
    ("moe_routed_scaling_factor", Read),
    ("moe_expert_output_rms_norm", Need("[true]")),
    ("moe_routing_method", Need(r#"["sigmoid_topk"]"#)),
    // A latent the experts would run in: none here, the experts are whole matrices.
    ("moe_latent_size", Need("[0]")),
    // What no result depends on.
    (
        "model_flavor",
        Ignore(
            Type::String,
            "a label of the release; no tensor or key depends on it",
        ),
    ),
    (
        "moe_load_balance_strategy",
        Ignore(
            Type::String,
            "a training-time load-balancing loss; the released router is a plain projection",
        ),
    ),
    (
        "source_tp_size",
        Ignore(
            Type::Number,
            "the training run's tensor parallel; the released tensors are whole",
        ),
    ),
    (
        "torch_dtype",
        Ignore(
            Type::String,
            "the dtype HF loads in; each tensor keeps its stored format",
        ),
    ),
    (
        "transformers_version",
        Ignore(Type::String, "the version that wrote the file"),
    ),
    (
        "auto_map",
        Ignore(Type::Object, "the remote modeling code HF would run"),
    ),
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
];

/// The move the map makes of a normalized tensor, one of this architecture's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// An F32 or BF16 matrix stored `[in, out]` rows, written as its `[out, in]` rows.
    Transpose,
    /// The gated residual's post-branch norm: the stored norm times `σ(w)`, of the F32 pair
    /// `[hidden, 1, 2]` (the norm, then the gate `w`).
    GateNorm,
    /// The gated residual's scale of the stream: `sqrt(1 + σ(w)) · exp(−½ softplus(w))`, of the
    /// same pair.
    GateScale,
}

/// `σ(x)` in f32, as torch's sigmoid computes it.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `softplus(x)` in f32: `x` past torch's threshold of 20, else `log(1 + exp(x))`.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

impl Step {
    /// Move `t`, the normalized source of the tensor `name`, into the layout: its bytes and dims
    /// become the tensor's. A source of other values than the move reads is refused with why,
    /// and `t` is then as it was.
    pub fn apply(&self, name: &str, t: &mut Normal) -> Result<(), String> {
        let why = |what: String| format!("{name}: {self:?} {what}");
        match *self {
            Step::Transpose => {
                let &[cols, rows] = t.dims.as_slice() else {
                    return Err(why(format!("reads a matrix, not dims {:?}", t.dims)));
                };
                let (cols, rows) = (cols as usize, rows as usize);
                let size = match t.type_id {
                    t if t == GgmlType::F32.as_u32() => 4,
                    t if t == GgmlType::BF16.as_u32() => 2,
                    t => {
                        return Err(why(format!("reads an F32 or BF16 matrix, not type {t}")));
                    }
                };
                if cols.checked_mul(rows).and_then(|n| n.checked_mul(size)) != Some(t.bytes.len()) {
                    return Err(why(format!(
                        "reads {rows} rows of {cols} values, not {} bytes",
                        t.bytes.len()
                    )));
                }
                let mut out = Vec::with_capacity(t.bytes.len());
                for j in 0..cols {
                    for i in 0..rows {
                        out.extend_from_slice(&t.bytes[(i * cols + j) * size..][..size]);
                    }
                }
                t.bytes = out;
                t.dims = vec![rows as u64, cols as u64];
            }
            Step::GateNorm | Step::GateScale => {
                let [hidden, 1, 2] = t.dims.as_slice() else {
                    return Err(why(format!("reads a stacked pair, not dims {:?}", t.dims)));
                };
                let hidden = *hidden as usize;
                if t.type_id != GgmlType::F32.as_u32()
                    || Some(t.bytes.len()) != hidden.checked_mul(8)
                {
                    return Err(why(format!(
                        "reads two F32 vectors of {hidden}, not type {} of {} bytes",
                        t.type_id,
                        t.bytes.len()
                    )));
                }
                let (norm, gate) = t.bytes.split_at(hidden * 4);
                let mut out = Vec::with_capacity(hidden * 4);
                for (i, (n, w)) in norm
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(gate.as_chunks::<4>().0)
                    .enumerate()
                {
                    let w = f32::from_le_bytes(*w);
                    let branch = sigmoid(w);
                    let y = if *self == Step::GateNorm {
                        f32::from_le_bytes(*n) * branch
                    } else {
                        (1.0 + branch).sqrt() * (-0.5 * softplus(w)).exp()
                    };
                    if !y.is_finite() {
                        return Err(why(format!("at {i}: the value is {y}")));
                    }
                    out.extend_from_slice(&y.to_le_bytes());
                }
                t.bytes = out;
                t.dims = vec![hidden as u64];
            }
        }
        Ok(())
    }
}

/// The stems every block holds, whatever its feed-forward block.
const EVERY_BLOCK: [&str; 10] = [
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_resid_scale.weight",
    "ffn_norm.weight",
    "post_ffw_norm.weight",
    "ffn_resid_scale.weight",
    "attn_qkv.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
];

/// The stems a dense block's feed-forward block holds.
const DENSE: [&str; 2] = ["ffn_up.weight", "ffn_down.weight"];

/// The stems a routed block's feed-forward block holds.
const ROUTED: [&str; 8] = [
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_post_exp_norm.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_post_shexp_norm.weight",
];

/// `blk.{l}.{stem}`.
fn blk(l: usize, stem: &str) -> String {
    format!("blk.{l}.{stem}")
}

/// `shape` reversed: ggml's dims of a row-major tensor.
fn ggml_dims(shape: &[usize]) -> Vec<u64> {
    shape.iter().rev().map(|&d| d as u64).collect()
}

/// The Ergo folder map.
#[derive(Debug)]
pub struct Checkpoint {
    layers: usize,
    dense: usize,
    experts: usize,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    expert_ff: u64,
    shared_ff: u64,
    dense_ff: u64,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

impl Checkpoint {
    /// The stems block `l` holds.
    fn expected(&self, l: usize) -> Vec<&'static str> {
        let mut stems: Vec<&'static str> = EVERY_BLOCK.to_vec();
        stems.extend(if l < self.dense {
            &DENSE[..]
        } else {
            &ROUTED[..]
        });
        stems
    }

    /// Every tensor the config says the folder holds is mapped, with the shape the config gives
    /// it, and no tensor the config says it does not.
    fn complete(&self, mapped: &BTreeMap<String, Mapped<Step>>) -> Result<(), Error> {
        let (hidden, head_dim, heads, kv) = (self.hidden, self.head_dim, self.heads, self.kv_heads);
        let qkv = (heads + 2 * kv) * head_dim;
        for l in 0..self.layers {
            let want: BTreeMap<&str, Vec<u64>> = [
                ("attn_norm.weight", vec![hidden]),
                ("post_attention_norm.weight", vec![hidden]),
                ("attn_resid_scale.weight", vec![hidden]),
                ("ffn_norm.weight", vec![hidden]),
                ("post_ffw_norm.weight", vec![hidden]),
                ("ffn_resid_scale.weight", vec![hidden]),
                ("attn_qkv.weight", vec![hidden, qkv]),
                ("attn_output.weight", vec![hidden, heads * head_dim]),
                ("attn_q_norm.weight", vec![head_dim]),
                ("attn_k_norm.weight", vec![head_dim]),
            ]
            .into_iter()
            .chain(if l < self.dense {
                vec![
                    ("ffn_up.weight", vec![hidden, self.dense_ff]),
                    ("ffn_down.weight", vec![self.dense_ff, hidden]),
                ]
            } else {
                vec![
                    ("ffn_gate_inp.weight", vec![hidden, self.experts as u64]),
                    ("exp_probs_b.bias", vec![self.experts as u64]),
                    (
                        "ffn_up_exps.weight",
                        vec![hidden, self.expert_ff, self.experts as u64],
                    ),
                    (
                        "ffn_down_exps.weight",
                        vec![self.expert_ff, hidden, self.experts as u64],
                    ),
                    (
                        "ffn_post_exp_norm.weight",
                        vec![hidden, self.experts as u64],
                    ),
                    ("ffn_up_shexp.weight", vec![hidden, self.shared_ff]),
                    ("ffn_down_shexp.weight", vec![self.shared_ff, hidden]),
                    ("ffn_post_shexp_norm.weight", vec![hidden]),
                ]
            })
            .collect();
            for stem in self.expected(l) {
                let Some(m) = mapped.get(&blk(l, stem)) else {
                    return Err(refuse(&blk(l, stem), "is missing from the folder"));
                };
                if m.dims != want[stem] {
                    return Err(refuse(
                        &m.sources[0],
                        format!("dims {:?}, not {stem} of {:?}", m.dims, want[stem]),
                    ));
                }
            }
        }
        for name in mapped.keys() {
            let Some((l, stem)) = name
                .strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(l, stem)| Some((l.parse::<usize>().ok()?, stem)))
            else {
                continue;
            };
            if l >= self.layers || !self.expected(l).contains(&stem) {
                return Err(refuse(
                    &mapped[name].sources[0],
                    format!(
                        "is a tensor a {} block {l} of this config does not hold",
                        if l < self.dense { "dense" } else { "routed" }
                    ),
                ));
            }
        }
        let vocab = u64::from(self.vocab.size());
        for (stem, [rows, cols]) in [
            ("token_embd.weight", [hidden, vocab]),
            ("output.weight", [hidden, vocab]),
        ] {
            let m = mapped
                .get(stem)
                .ok_or_else(|| refuse(stem, "is missing from the folder"))?;
            if m.dims != [rows, cols] {
                return Err(refuse(
                    &m.sources[0],
                    format!(
                        "dims {:?}, not hidden {} by vocabulary {vocab}",
                        m.dims, self.hidden
                    ),
                ));
            }
        }
        if !mapped.contains_key("output_norm.weight") {
            return Err(refuse("output_norm.weight", "is missing from the folder"));
        }
        Ok(())
    }
}

/// One branch of a block: its attention, or its feed-forward block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Branch {
    Attention,
    Ffn,
}

impl Branch {
    /// The stems the gated residual's two tensors take.
    fn stems(self) -> (&'static str, &'static str) {
        match self {
            Branch::Attention => ("post_attention_norm.weight", "attn_resid_scale.weight"),
            Branch::Ffn => ("post_ffw_norm.weight", "ffn_resid_scale.weight"),
        }
    }
}

/// A gated residual's pair: the stored norm and the gate, each with its stored name and shape.
type Pair<'a> = [Option<(&'a str, &'a [usize])>; 2];

/// The tensors a folder of this config stores, as the checkpoint names, types and shapes them:
/// BF16 matrices, F32 vectors and the F32 token embedding, and each routed projection as one U8
/// plane of E2M1 pairs beside its U8 plane of E8M0 scales.
fn stored_tensors(c: &Checkpoint) -> Vec<(String, Dtype, Vec<usize>)> {
    use Dtype::{Bf16, F32, U8};
    let (hidden, head, heads, kv) = (
        c.hidden as usize,
        c.head_dim as usize,
        c.heads as usize,
        c.kv_heads as usize,
    );
    let (experts, eff, shared, dense) = (
        c.experts,
        c.expert_ff as usize,
        c.shared_ff as usize,
        c.dense_ff as usize,
    );
    let vocab = c.vocab.size() as usize;
    let mut t: Vec<(String, Dtype, Vec<usize>)> = vec![
        ("tok_embeddings.weight".into(), F32, vec![vocab, hidden]),
        ("output.weight".into(), Bf16, vec![vocab, hidden]),
        ("norm.weight".into(), F32, vec![hidden]),
    ];
    for l in 0..c.layers {
        let p = format!("layers.{l}.");
        let layer =
            |rest: &str, dtype, shape: &[usize]| (format!("{p}{rest}"), dtype, shape.to_vec());
        for rest in [
            "attention_norm.weight",
            "ffn_norm.weight",
            "post_attention_norm.weight",
            "post_attention_residual.scale",
            "post_ffn_norm.weight",
            "post_ffn_residual.scale",
        ] {
            t.push(layer(rest, F32, &[hidden]));
        }
        t.push(layer("attention.q_norm.weight", F32, &[head]));
        t.push(layer("attention.k_norm.weight", F32, &[head]));
        t.push(layer(
            "attention.wqkv.weight",
            Bf16,
            &[(heads + 2 * kv) * head, hidden],
        ));
        t.push(layer("attention.wo.weight", Bf16, &[hidden, heads * head]));
        if l < c.dense {
            t.push(layer("feed_forward.up.weight", Bf16, &[dense, hidden]));
            t.push(layer("feed_forward.down.weight", Bf16, &[hidden, dense]));
            continue;
        }
        t.push(layer("feed_forward.gate_kernel", Bf16, &[hidden, experts]));
        t.push(layer("feed_forward.router_bias", F32, &[experts]));
        t.push(layer(
            "feed_forward.expert_output_norm.scale",
            F32,
            &[experts, hidden],
        ));
        t.push(layer(
            "feed_forward.shared_up_proj",
            Bf16,
            &[hidden, shared],
        ));
        t.push(layer(
            "feed_forward.shared_down_proj",
            Bf16,
            &[shared, hidden],
        ));
        t.push(layer(
            "feed_forward.shared_expert_output_norm.scale",
            F32,
            &[hidden],
        ));
        t.push(layer(
            "feed_forward.up_proj",
            U8,
            &[experts, eff, hidden / 2],
        ));
        t.push(layer(
            "feed_forward.up_proj_scale",
            U8,
            &[experts, eff, hidden / MXFP4_BLOCK],
        ));
        t.push(layer(
            "feed_forward.down_proj",
            U8,
            &[experts, hidden, eff / 2],
        ));
        t.push(layer(
            "feed_forward.down_proj_scale",
            U8,
            &[experts, hidden, eff / MXFP4_BLOCK],
        ));
    }
    t.sort_by(|a, b| a.0.cmp(&b.0));
    t
}

impl FolderMap for Checkpoint {
    type Step = Step;

    const MODEL_TYPES: &'static [&'static str] = &["ergo"];

    fn parse(config: &Json) -> Result<Self, Error> {
        let s = Section::<Error>::new(config, "config.json")?;
        s.check(&[ROOT])?;
        let n = |key: &str| s.count(key);
        let f = |key: &str| s.number(key);
        let (layers, dense) = (
            n("num_hidden_layers")? as usize,
            n("num_dense_blocks")? as usize,
        );
        if dense > layers {
            return Err(s.bad(
                "num_dense_blocks",
                &format!("exceeds num_hidden_layers {layers}"),
            ));
        }
        let (hidden, heads, kv, head_dim) = (
            u64::from(n("hidden_size")?),
            u64::from(n("num_attention_heads")?),
            u64::from(n("num_key_value_heads")?),
            u64::from(n("head_dim")?),
        );
        if heads * head_dim != hidden {
            return Err(s.bad(
                "head_dim",
                &format!(
                    "times num_attention_heads {heads} is not hidden_size {hidden}: the \
                     checkpoint's attention is plain grouped-query attention"
                ),
            ));
        }
        if !heads.is_multiple_of(kv) {
            return Err(s.bad("num_key_value_heads", "must divide num_attention_heads"));
        }
        let (experts, used) = (n("num_experts")? as usize, n("num_experts_per_tok")?);
        if used as usize > experts {
            return Err(s.bad("num_experts_per_tok", "exceeds num_experts"));
        }
        let expert_ff = n("moe_intermediate_size")?;
        if n("intermediate_size")? != expert_ff {
            return Err(s.bad(
                "intermediate_size",
                &format!(
                    "is not moe_intermediate_size {expert_ff}: the converter reads it as the \
                     expert width, the dense blocks holding their own"
                ),
            ));
        }
        // A routed projection's rows are whole 32-value blocks of its MXFP4 planes.
        for (key, width) in [
            ("hidden_size", hidden),
            ("moe_intermediate_size", u64::from(expert_ff)),
        ] {
            if !width.is_multiple_of(MXFP4_BLOCK as u64) {
                return Err(s.bad(
                    key,
                    &format!("{width} is not a multiple of {MXFP4_BLOCK}: the experts' MXFP4 planes are cut on 32-value blocks"),
                ));
            }
        }
        let every = n("global_attention_every_n_layers")?;
        let pattern: Vec<Value> = (0..layers)
            .map(|l| Value::Bool(!(l as u32 + 1).is_multiple_of(every)))
            .collect();
        let u = |key: &str, from: u32| (key.to_string(), Value::U32(from));
        let fl = |key: &str, v: f32| (key.to_string(), Value::F32(v));
        let keys = vec![
            u("block_count", layers as u32),
            u("context_length", n("max_position_embeddings")?),
            u("embedding_length", hidden as u32),
            u("feed_forward_length", n("first_dense_intermediate_size")?),
            u("attention.head_count", heads as u32),
            u("attention.head_count_kv", kv as u32),
            fl("rope.freq_base", f("rope_theta")?),
            fl("attention.layer_norm_rms_epsilon", f("rms_norm_eps")?),
            u("expert_count", experts as u32),
            u("expert_used_count", used),
            u("attention.key_length", head_dim as u32),
            u("attention.value_length", head_dim as u32),
            u("leading_dense_block_count", dense as u32),
            u("expert_feed_forward_length", expert_ff),
            u(
                "expert_shared_feed_forward_length",
                n("shared_intermediate_size")?,
            ),
            u("expert_shared_count", SHARED),
            u("expert_gating_func", SIGMOID),
            ("expert_weights_norm".to_string(), Value::Bool(true)),
            fl("expert_weights_scale", f("moe_routed_scaling_factor")?),
            u("attention.sliding_window", n("local_attention_window")?),
            (
                "attention.sliding_window_pattern".to_string(),
                Value::Array(pattern),
            ),
        ];
        Ok(Checkpoint {
            layers,
            dense,
            experts,
            hidden,
            heads,
            kv_heads: kv,
            head_dim,
            expert_ff: u64::from(expert_ff),
            shared_ff: u64::from(n("shared_intermediate_size")?),
            dense_ff: u64::from(n("first_dense_intermediate_size")?),
            vocab: hf::vocab::Config::parse(config)?.with_spm(),
            keys,
        })
    }

    fn architecture(&self) -> &'static str {
        ARCHITECTURE
    }

    fn module_class(&self, module: &str) -> Option<ModuleClass> {
        if module == "tok_embeddings" {
            return Some(ModuleClass::Embedding);
        }
        let (l, rest) = module.strip_prefix("layers.")?.split_once('.')?;
        let l = l.parse::<usize>().ok()?;
        let dense = l < self.dense;
        let linear = match rest {
            "attention.wqkv" | "attention.wo" => true,
            "feed_forward.up" | "feed_forward.down" => dense,
            "feed_forward.up_proj"
            | "feed_forward.down_proj"
            | "feed_forward.shared_up_proj"
            | "feed_forward.shared_down_proj" => !dense,
            _ => false,
        };
        linear.then_some(ModuleClass::Linear)
    }

    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<Step>, Error> {
        let mut out = Mapping {
            tensors: BTreeMap::new(),
            skipped: BTreeMap::new(),
        };
        let mut gates: BTreeMap<(usize, Branch), Pair<'_>> = BTreeMap::new();
        let (hidden, head, heads, kv) = (
            self.hidden as usize,
            self.head_dim as usize,
            self.heads as usize,
            self.kv_heads as usize,
        );
        let (experts, eff, shared, dense) = (
            self.experts,
            self.expert_ff as usize,
            self.shared_ff as usize,
            self.dense_ff as usize,
        );
        let vocab = self.vocab.size() as usize;
        for &(name, shape) in tensors {
            if !super::trunk::sized(shape) {
                return Err(refuse(
                    name,
                    format!("shape {shape:?} is empty, zero, or overflows usize"),
                ));
            }
            // The step's output dims: a transpose turns the stored rows into the columns.
            let dims = |steps: &[Step]| {
                if steps.contains(&Step::Transpose) {
                    shape.iter().map(|&d| d as u64).collect::<Vec<_>>()
                } else {
                    ggml_dims(shape)
                }
            };
            let made = |role: Use, steps: &[Step], origin| Mapped {
                sources: vec![name.to_string()],
                role,
                steps: steps.to_vec(),
                dims: dims(steps),
                origin,
            };
            let f32s = || made(Use::Matrix(Plain::F32), &[], Origin::Made);
            let q8 = || made(Use::Matrix(Plain::Q8_0), &[], Origin::Made);
            let shaped = |want: &[usize]| -> Result<(), Error> {
                if shape == want {
                    Ok(())
                } else {
                    Err(refuse(name, format!("shape {shape:?}, not {want:?}")))
                }
            };
            let mut put = |to: String, m: Mapped<Step>| match out.tensors.insert(to, m) {
                Some(prev) => Err(refuse(
                    &prev.sources[0],
                    "maps to an ergo name another tensor has",
                )),
                None => Ok(()),
            };
            if !name.starts_with("layers.") {
                let matrix = [vocab, hidden];
                match name {
                    // The reader runs the embedding as Q8_0 or BF16 ([`gguf::arch::ergo`]'s table),
                    // never as the checkpoint's F32: a split of this map holds it Q8_0.
                    "tok_embeddings.weight" if shaped(&matrix).is_ok() => {
                        put("token_embd.weight".to_string(), q8())?
                    }
                    // The head too is made Q8_0 from the checkpoint's BF16, as the embedding is.
                    "output.weight" if shaped(&matrix).is_ok() => {
                        put("output.weight".to_string(), q8())?
                    }
                    "norm.weight" if shaped(&[hidden]).is_ok() => {
                        put("output_norm.weight".to_string(), f32s())?
                    }
                    _ => return Err(refuse(name, "not an Ergo tensor")),
                }
                continue;
            }
            let (l, rest) = name
                .strip_prefix("layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(l, rest)| Some((l.parse::<usize>().ok()?, rest)))
                .ok_or_else(|| refuse(name, "not an Ergo tensor"))?;
            if l >= self.layers {
                return Err(refuse(name, format!("layer {l} of {}", self.layers)));
            }
            let dense_block = l < self.dense;
            let vector = shaped(&[hidden]);
            match rest {
                "attention_norm.weight" if vector.is_ok() => {
                    put(blk(l, "attn_norm.weight"), f32s())?
                }
                "ffn_norm.weight" if vector.is_ok() => put(blk(l, "ffn_norm.weight"), f32s())?,
                "attention.q_norm.weight" if shaped(&[head]).is_ok() => {
                    put(blk(l, "attn_q_norm.weight"), f32s())?
                }
                "attention.k_norm.weight" if shaped(&[head]).is_ok() => {
                    put(blk(l, "attn_k_norm.weight"), f32s())?
                }
                "attention.wqkv.weight" if shaped(&[(heads + 2 * kv) * head, hidden]).is_ok() => {
                    put(blk(l, "attn_qkv.weight"), q8())?
                }
                "attention.wo.weight" if shaped(&[hidden, heads * head]).is_ok() => {
                    put(blk(l, "attn_output.weight"), q8())?
                }
                "post_attention_norm.weight" | "post_attention_residual.scale"
                    if vector.is_ok() =>
                {
                    let slot = usize::from(rest.ends_with("residual.scale"));
                    gates.entry((l, Branch::Attention)).or_default()[slot] = Some((name, shape));
                }
                "post_ffn_norm.weight" | "post_ffn_residual.scale" if vector.is_ok() => {
                    let slot = usize::from(rest.ends_with("residual.scale"));
                    gates.entry((l, Branch::Ffn)).or_default()[slot] = Some((name, shape));
                }
                "feed_forward.up.weight" if dense_block && shaped(&[dense, hidden]).is_ok() => {
                    put(blk(l, "ffn_up.weight"), q8())?
                }
                "feed_forward.down.weight" if dense_block && shaped(&[hidden, dense]).is_ok() => {
                    put(blk(l, "ffn_down.weight"), q8())?
                }
                "feed_forward.gate_kernel"
                    if !dense_block && shaped(&[hidden, experts]).is_ok() =>
                {
                    // The router is F32, as the converter writes the checkpoint's BF16.
                    put(
                        blk(l, "ffn_gate_inp.weight"),
                        made(Use::Matrix(Plain::F32), &[Step::Transpose], Origin::Made),
                    )?
                }
                "feed_forward.router_bias" if !dense_block && shaped(&[experts]).is_ok() => {
                    put(blk(l, "exp_probs_b.bias"), f32s())?
                }
                // The reader hands a bare weight its unpacked shape: the plane's E2M1 pairs are
                // two values a byte ([`hf::quant_config::Format::Mxfp4Stacked`]).
                "feed_forward.up_proj"
                    if !dense_block && shaped(&[experts, eff, hidden]).is_ok() =>
                {
                    put(
                        blk(l, "ffn_up_exps.weight"),
                        Mapped {
                            sources: vec![name.to_string()],
                            role: Use::Matrix(Plain::Q8_0),
                            steps: vec![],
                            dims: vec![self.hidden, self.expert_ff, experts as u64],
                            origin: Origin::Made,
                        },
                    )?
                }
                "feed_forward.down_proj"
                    if !dense_block && shaped(&[experts, hidden, eff]).is_ok() =>
                {
                    put(
                        blk(l, "ffn_down_exps.weight"),
                        Mapped {
                            sources: vec![name.to_string()],
                            role: Use::Matrix(Plain::Q8_0),
                            steps: vec![],
                            dims: vec![self.expert_ff, self.hidden, experts as u64],
                            origin: Origin::Made,
                        },
                    )?
                }
                "feed_forward.expert_output_norm.scale"
                    if !dense_block && shaped(&[experts, hidden]).is_ok() =>
                {
                    put(blk(l, "ffn_post_exp_norm.weight"), f32s())?
                }
                "feed_forward.shared_up_proj"
                    if !dense_block && shaped(&[hidden, shared]).is_ok() =>
                {
                    // Stored `[in, out]`: the shared expert's matrices are written `[out, in]`,
                    // BF16 as stored.
                    put(
                        blk(l, "ffn_up_shexp.weight"),
                        made(Use::Matrix(Plain::Bf16), &[Step::Transpose], Origin::Made),
                    )?
                }
                "feed_forward.shared_down_proj"
                    if !dense_block && shaped(&[shared, hidden]).is_ok() =>
                {
                    put(
                        blk(l, "ffn_down_shexp.weight"),
                        made(Use::Matrix(Plain::Bf16), &[Step::Transpose], Origin::Made),
                    )?
                }
                "feed_forward.shared_expert_output_norm.scale"
                    if !dense_block && vector.is_ok() =>
                {
                    put(blk(l, "ffn_post_shexp_norm.weight"), f32s())?
                }
                // The scale planes: read by their projection's place in the plan.
                "feed_forward.up_proj_scale" | "feed_forward.down_proj_scale" => {}
                _ => {
                    return Err(refuse(
                        name,
                        format!(
                            "not an Ergo tensor of a {} block {l}",
                            if dense_block { "dense" } else { "routed" }
                        ),
                    ));
                }
            }
        }
        for ((l, branch), pair) in gates {
            let [Some(norm), Some(gate)] = pair else {
                let have: Vec<&str> = pair.iter().flatten().map(|p| p.0).collect();
                return Err(refuse(
                    have.first().copied().unwrap_or("a residual pair"),
                    format!("{have:?} is half of a norm and residual gate pair"),
                ));
            };
            let sources = vec![norm.0.to_string(), gate.0.to_string()];
            for (stem, step) in [
                (branch.stems().0, Step::GateNorm),
                (branch.stems().1, Step::GateScale),
            ] {
                if out
                    .tensors
                    .insert(
                        blk(l, stem),
                        Mapped {
                            sources: sources.clone(),
                            role: Use::Matrix(Plain::F32),
                            steps: vec![step],
                            dims: vec![self.hidden],
                            origin: Origin::Made,
                        },
                    )
                    .is_some()
                {
                    return Err(refuse(norm.0, "maps to an ergo name another tensor has"));
                }
            }
        }
        self.complete(&out.tensors)?;
        Ok(out)
    }

    fn mover(&self, name: &str, steps: &[Step]) -> Option<part::Step> {
        (!steps.is_empty()).then(|| {
            let (name, steps) = (name.to_string(), steps.to_vec());
            Box::new(move |t: &mut Normal| steps.iter().try_for_each(|s| s.apply(&name, t)))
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

    fn stored(&self) -> Option<Stored> {
        Some(Stored {
            tensors: stored_tensors(self),
            skips: |_| None,
        })
    }
}
