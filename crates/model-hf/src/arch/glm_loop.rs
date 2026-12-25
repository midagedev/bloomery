//! GLM-5.4's checkpoint folder (`model_type: glm_loop`) in the names, layouts and keys of a
//! `glm_loop` GGUF ([`model::arch::glm_loop::names`]), for `bloomery-quantize --hf`.
//!
//! [`Checkpoint::table`] is the whole map: every tensor a folder of the config stores, its shape
//! and type, and what it becomes. A folder that lacks one of its tensors, holds one at another
//! shape or holds one more is refused by the tensor's name.
//!
//! - **Values.** The matrices are FP8 (E4M3) with one E8M0 scale a 32 values of a row, a U8
//!   `weight_scale_inv` `[rows, cols / 32]` beside each. A value is its E4M3 byte **times**
//!   `2^(scale - 127)`, whatever the companion's name says. They are read as the BF16 that holds
//!   each value exactly ([`Use::Exact`]), which the quantizer searches and the moves below cut; a
//!   folder that stores its matrices BF16 is read as stored. Norms, the routers and the damp gates
//!   are F32.
//! - **`kv_b_proj`** holds each head's 192 key rows then its 256 value rows over the latent. It is
//!   two tensors: `attn_k_b.weight` `[192, 512, 64]`, the key rows transposed, and
//!   `attn_v_b.weight` `[512, 256, 64]`, the value rows as stored ([`kimi_k3::Step`]).
//! - **The index heads.** A head of the indexer is 128 values, and the model's rope turns its first
//!   64. The index kernel turns the last 64 (`crates/gpu/src/index_key.rs`), so each head's rows
//!   are written with the roped half last, `[64..128, 0..64]`, each half in its own order
//!   ([`Step::IndexTail`]): the query projection's 32 heads, the key projection's one, and the key
//!   norm's gain and bias. A LayerNorm and a dot product do not see an order both sides share, and
//!   the rope's pairs stay whole. `attention.indexer.rope_last` says the file is written so: a
//!   loader must not turn it again.
//! - **The next-token layer** is stored as the layer after the last, and is the header's last block
//!   beside its own `nextn` tensors. The config lists no kind for it: it holds an indexer of its own
//!   and routed experts.
//! - **The vision tower** (`model.visual.`) is skipped.

use std::collections::BTreeMap;

use gguf::{GgmlType, Value};
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::ModuleClass;
use hf::schema::{Fields, Rule::*, Type};
use model::arch::glm_loop::hparams::Dialect;
use model::arch::glm_loop::names;
use model::arch::mistrallarge4::rows::rope_rows_to_tail;
use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::section::Section;
use super::{kimi_k3, trunk};
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, Stored, VocabSpec, refuse};
use crate::part;

#[cfg(test)]
mod tests;

/// The header's architecture word, the config's `model_type`.
pub const ARCH: &str = "glm_loop";

/// `expert_gating_func`'s sigmoid router, llama.cpp's `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const SIGMOID: u32 = 2;

/// The epsilon of the index key's LayerNorm, which the modeling code sets and no config key names.
const INDEX_NORM_EPS: f32 = 1e-6;

/// The values one E8M0 scale of an FP8 weight covers.
const SCALE_BLOCK: usize = 32;

/// Where the vision tower's tensors sit.
const VISION: &str = "model.visual.";

/// `config.json`'s top-level keys.
const ROOT: &Fields = &[
    (
        "architectures",
        Need(r#"[["GlmLoopForConditionalGeneration"]]"#),
    ),
    ("model_type", Need(r#"["glm_loop"]"#)),
    ("text_config", Read),
    ("quantization_config", Read),
    // The tokenizer's ids, which `hf::vocab::Config` reads.
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    trunk::HEAD_OWN,
    (
        "vision_config",
        Ignore(Type::Object, "the vision tower, which the map skips"),
    ),
    ("image_start_token_id", IMAGE),
    ("image_end_token_id", IMAGE),
    ("image_token_id", IMAGE),
    ("video_start_token_id", IMAGE),
    ("video_end_token_id", IMAGE),
    ("video_token_id", IMAGE),
    (
        "transformers_version",
        Ignore(Type::String, "the version that wrote the file"),
    ),
];

/// The rule of an id that marks an image's or a video's place in the text.
const IMAGE: hf::schema::Rule = Ignore(
    Type::Number,
    "marks a place the skipped vision tower fills; the vocabulary holds the token by its text",
);

/// `text_config`'s keys.
const TEXT: &Fields = &[
    ("model_type", Need(r#"["glm_loop_text"]"#)),
    ("num_hidden_layers", Read),
    ("num_nextn_predict_layers", Read),
    ("max_position_embeddings", Read),
    ("hidden_size", Read),
    ("vocab_size", Read),
    ("rms_norm_eps", Read),
    ("hidden_act", Only(r#"["silu"]"#)),
    ("attention_bias", Only("[false]")),
    // The latent attention: a query latent, a cached latent, heads of an unrotated and a roped
    // part.
    ("num_attention_heads", Read),
    ("num_key_value_heads", Read),
    ("q_lora_rank", Read),
    ("kv_lora_rank", Read),
    ("qk_head_dim", Read),
    ("qk_nope_head_dim", Read),
    ("qk_rope_head_dim", Read),
    ("v_head_dim", Read),
    ("rope_parameters", Read),
    // Pairs of neighbours, which is how the engine's ropes turn.
    ("rope_interleave", Need("[true]")),
    ("indexer_rope_interleave", Need("[true]")),
    // The indexer, and which layers hold one.
    ("layer_types", Read),
    ("indexer_types", Read),
    ("index_head_dim", Read),
    ("index_n_heads", Read),
    ("index_topk", Read),
    // A draft's later steps read the first step's list.
    ("index_share_for_mtp_iteration", Need("[true]")),
    // The loop region and the second walk's window.
    ("loop_prelude_layers", Read),
    ("loop_layers", Read),
    ("loop_coda_layers", Read),
    ("loop_cycles", Read),
    ("loop_swa_window", Read),
    // The feed-forward blocks: a dense lead, then routed ones.
    ("intermediate_size", Read),
    ("first_k_dense_replace", Read),
    ("mlp_layer_types", Read),
    ("moe_intermediate_size", Read),
    ("n_routed_experts", Read),
    ("n_shared_experts", Read),
    ("num_experts_per_tok", Read),
    ("norm_topk_prob", Read),
    ("routed_scaling_factor", Read),
    ("scoring_func", Need(r#"["sigmoid"]"#)),
    ("topk_method", Need(r#"["noaux_tc"]"#)),
    ("n_group", Only("[1]")),
    ("topk_group", Only("[1]")),
    ("moe_router_dtype", Only(r#"["float32"]"#)),
    // The tokenizer's ids, which `hf::vocab::Config` reads.
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    trunk::HEAD_OWN,
    trunk::DTYPE,
    (
        "attention_dropout",
        Ignore(Type::Number, "dropout acts in training only"),
    ),
    (
        "initializer_range",
        Ignore(Type::Number, "initializes weights the checkpoint holds"),
    ),
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
];

/// `rope_parameters`' keys: an unscaled rope of one base over the whole roped part, whose pairs
/// three position axes share for an image and turn alike for text.
const ROPE: &Fields = &[
    ("rope_theta", Read),
    ("rope_type", Only(r#"["default"]"#)),
    ("partial_rotary_factor", Only("[1.0]")),
    ("mrope_section", Read),
];

/// A move of a normalized tensor into the program's layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// A half of the fused key and value up-projection.
    Half(kimi_k3::Step),
    /// Every run of `head` rows (or, of a vector, values) with its first `rope` moved behind the
    /// rest: `[rope | rest]` becomes `[rest | rope]`, both in their own order.
    IndexTail { head: usize, rope: usize },
}

impl Step {
    /// Move `t`, the normalized source of the tensor `name`, into the layout. A source of another
    /// shape or type than the move reads is refused with why, and `t` is then as it was.
    pub fn apply(&self, name: &str, t: &mut Normal) -> Result<(), String> {
        let (head, rope) = match self {
            Step::Half(step) => return step.apply(name, t),
            &Step::IndexTail { head, rope } => (head, rope),
        };
        // The bytes of one row of a BF16 matrix, or of one value of an F32 vector.
        let row = match t.dims[..] {
            [cols, _] if t.type_id == GgmlType::BF16.as_u32() => usize::try_from(cols)
                .ok()
                .and_then(|cols| cols.checked_mul(2)),
            [_] if t.type_id == GgmlType::F32.as_u32() => Some(4),
            _ => None,
        };
        let block = row
            .and_then(|row| Some((head.checked_mul(row)?, rope.checked_mul(row)?)))
            .filter(|&(head, rope)| {
                rope < head && !t.bytes.is_empty() && t.bytes.len().is_multiple_of(head)
            });
        let Some((head, rope)) = block else {
            return Err(format!(
                "{name}: {self:?} reads whole heads of BF16 rows or of F32 values, not type {} \
                 dims {:?}",
                t.type_id, t.dims
            ));
        };
        rope_rows_to_tail(&mut t.bytes, head, rope);
        Ok(())
    }
}

/// How a stored tensor is read.
#[derive(Clone, Copy)]
enum How {
    /// A matrix the checkpoint quantizes: its values exact.
    Matrix,
    /// A matrix the checkpoint leaves BF16: as stored.
    Stored,
    /// A norm, a router, a bias or a damp gate: F32.
    Wide,
    /// `kv_b_proj`, which is `attn_k_b` and `attn_v_b`.
    KeyValue,
    /// An index projection the checkpoint quantizes: its heads turned.
    IndexMatrix,
    /// The index key norm's gain or bias: its values turned.
    IndexNorm,
}

/// One tensor of [`Checkpoint::table`].
struct Entry {
    /// The stored tensors: one, or a routed stack's experts in order, each of `shape`.
    sources: Vec<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    /// What they make: each tensor's name, role, moves and ggml dims.
    makes: Vec<(String, Use, Vec<Step>, Vec<u64>)>,
}

/// The config values the map reads, checked, and the header keys they make.
#[derive(Debug)]
pub struct Checkpoint {
    /// The stored layers of the trunk; the next-token layers follow them.
    layers: usize,
    nextn: usize,
    /// Whether each block, the next-token layers' last, holds an indexer of its own.
    indexer: Vec<bool>,
    /// The blocks before the first routed one.
    dense_lead: usize,
    hidden: usize,
    vocab_size: usize,
    heads: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    v_head: usize,
    index_heads: usize,
    index_dim: usize,
    dense_ff: usize,
    expert_ff: usize,
    /// The shared experts' rows together.
    shared_ff: usize,
    experts: usize,
    cycles: usize,
    /// Whether the folder stores its matrices FP8, each beside its scales.
    fp8: bool,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

/// The entries of the per-layer list `key` of `s`, one string a trunk layer.
fn kinds<'a>(s: &Section<'a, Error>, key: &str, layers: usize) -> Result<Vec<&'a str>, Error> {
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
        .map(|v| {
            v.as_str()
                .ok_or_else(|| s.bad(key, "is not a list of strings"))
        })
        .collect()
}

impl Checkpoint {
    fn read(config: &Json) -> Result<Checkpoint, Error> {
        let root = Section::<Error>::new(config, "config.json")?;
        root.check(&[ROOT])?;
        let text = Section::<Error>::new(root.field("text_config")?, "text_config")?;
        text.check(&[TEXT])?;
        let rope = Section::<Error>::new(text.field("rope_parameters")?, "rope_parameters")?;
        rope.check(&[ROPE])?;
        let n = |key: &str| text.count(key);
        let size = |key: &str| text.count(key).map(|v| v as usize);

        let layers = size("num_hidden_layers")?;
        let nextn = size("num_nextn_predict_layers")?;
        let (start, looped, coda) = (
            size("loop_prelude_layers")?,
            size("loop_layers")?,
            size("loop_coda_layers")?,
        );
        if start + looped + coda != layers {
            return Err(text.bad(
                "loop_layers",
                &format!(
                    "is {looped} between a prelude of {start} and a coda of {coda}, which are not \
                     the {layers} of num_hidden_layers"
                ),
            ));
        }
        let kind = kinds(&text, "layer_types", layers)?;
        if let Some(l) = kind.iter().position(|&k| k != "indexed_attention") {
            return Err(text.bad(
                "layer_types",
                &format!("entry {l} is {:?}, not indexed_attention", kind[l]),
            ));
        }
        let mut indexer = Vec::with_capacity(layers + nextn);
        for (l, kind) in kinds(&text, "indexer_types", layers)?
            .into_iter()
            .enumerate()
        {
            indexer.push(match kind {
                "full" => true,
                "shared" if l > 0 => false,
                _ => {
                    return Err(text.bad(
                        "indexer_types",
                        &format!("entry {l} is {kind:?}, not full or a shared one after a full"),
                    ));
                }
            });
        }
        indexer.extend(std::iter::repeat_n(true, nextn));
        let dense_lead = size("first_k_dense_replace")?;
        for (l, kind) in kinds(&text, "mlp_layer_types", layers)?
            .into_iter()
            .enumerate()
        {
            let want = if l < dense_lead { "dense" } else { "sparse" };
            if kind != want {
                return Err(text.bad(
                    "mlp_layer_types",
                    &format!(
                        "entry {l} is {kind:?}, where first_k_dense_replace {dense_lead} makes it \
                         {want}"
                    ),
                ));
            }
        }
        if dense_lead >= layers {
            return Err(text.bad("first_k_dense_replace", "leaves no routed layer"));
        }

        let (nope, roped) = (size("qk_nope_head_dim")?, size("qk_rope_head_dim")?);
        if size("qk_head_dim")? != nope + roped {
            return Err(text.bad(
                "qk_head_dim",
                &format!("is not qk_nope_head_dim {nope} + qk_rope_head_dim {roped}"),
            ));
        }
        let index_dim = size("index_head_dim")?;
        if roped >= index_dim {
            return Err(text.bad(
                "index_head_dim",
                &format!("is {index_dim}, no wider than the {roped} values the rope turns"),
            ));
        }
        let (experts, used) = (n("n_routed_experts")?, n("num_experts_per_tok")?);
        if used > experts {
            return Err(text.bad("num_experts_per_tok", "exceeds n_routed_experts"));
        }
        let axes = rope
            .array("mrope_section")?
            .iter()
            .map(|v| v.as_u64().and_then(|v| i32::try_from(v).ok()))
            .collect::<Option<Vec<i32>>>()
            .filter(|a| {
                a.len() == 3 && a.iter().map(|&v| i64::from(v)).sum::<i64>() * 2 == roped as i64
            })
            .ok_or_else(|| {
                rope.bad(
                    "mrope_section",
                    &format!(
                        "is not three axes sharing the {} pairs of the rope",
                        roped / 2
                    ),
                )
            })?;
        let expert_ff = n("moe_intermediate_size")?;
        let shared = n("n_shared_experts")?;
        let norm = text
            .field("norm_topk_prob")?
            .as_bool()
            .ok_or_else(|| text.bad("norm_topk_prob", "is not a bool"))?;

        let u = |v: usize| Value::U32(v as u32);
        // The cached row is the latent and the roped part beside it, one a position whatever the
        // heads: `key_length`, `value_length` and one key head say that, and the `_mla` pair the
        // heads' own widths, as llama.cpp's converters write a latent attention.
        let (q_lora, kv_lora) = (size("q_lora_rank")?, size("kv_lora_rank")?);
        let v_head = size("v_head_dim")?;
        let keys: Vec<(&str, Value)> = vec![
            ("vocab_size", Value::U32(n("vocab_size")?)),
            ("context_length", Value::U32(n("max_position_embeddings")?)),
            ("embedding_length", Value::U32(n("hidden_size")?)),
            ("block_count", u(layers + nextn)),
            ("nextn_predict_layers", u(nextn)),
            ("feed_forward_length", Value::U32(n("intermediate_size")?)),
            ("leading_dense_block_count", u(dense_lead)),
            (
                "attention.head_count",
                Value::U32(n("num_attention_heads")?),
            ),
            ("attention.head_count_kv", Value::U32(1)),
            ("attention.key_length", u(kv_lora + roped)),
            ("attention.value_length", u(kv_lora)),
            ("attention.key_length_mla", u(nope + roped)),
            ("attention.value_length_mla", u(v_head)),
            ("attention.q_lora_rank", u(q_lora)),
            ("attention.kv_lora_rank", u(kv_lora)),
            (
                "attention.layer_norm_rms_epsilon",
                Value::F32(text.number("rms_norm_eps")?),
            ),
            ("attention.layer_norm_epsilon", Value::F32(INDEX_NORM_EPS)),
            (
                "attention.sliding_window",
                Value::U32(n("loop_swa_window")?),
            ),
            (
                "attention.indexer.head_count",
                Value::U32(n("index_n_heads")?),
            ),
            ("attention.indexer.key_length", u(index_dim)),
            ("attention.indexer.top_k", Value::U32(n("index_topk")?)),
            (
                "attention.indexer.types",
                Value::Array(indexer.iter().map(|&full| Value::Bool(full)).collect()),
            ),
            ("attention.indexer.rope_last", Value::Bool(true)),
            ("rope.dimension_count", u(roped)),
            (
                "rope.dimension_sections",
                // A fourth axis no model here has, as llama.cpp's converters pad the list.
                Value::Array(axes.into_iter().chain([0]).map(Value::I32).collect()),
            ),
            ("rope.freq_base", Value::F32(rope.number("rope_theta")?)),
            ("loop.start", u(start)),
            ("loop.end", u(start + looped)),
            ("loop.count", Value::U32(n("loop_cycles")?)),
            ("expert_count", Value::U32(experts)),
            ("expert_used_count", Value::U32(used)),
            ("expert_shared_count", Value::U32(shared)),
            ("expert_feed_forward_length", Value::U32(expert_ff)),
            ("expert_gating_func", Value::U32(SIGMOID)),
            ("expert_weights_norm", Value::Bool(norm)),
            (
                "expert_weights_scale",
                Value::F32(text.number("routed_scaling_factor")?),
            ),
            ("expert_group_count", Value::U32(n("n_group")?)),
            ("expert_group_used_count", Value::U32(n("topk_group")?)),
        ];
        Ok(Checkpoint {
            layers,
            nextn,
            indexer,
            dense_lead,
            hidden: size("hidden_size")?,
            vocab_size: size("vocab_size")?,
            heads: size("num_attention_heads")?,
            q_lora,
            kv_lora,
            nope,
            rope: roped,
            v_head,
            index_heads: size("index_n_heads")?,
            index_dim,
            dense_ff: size("intermediate_size")?,
            expert_ff: expert_ff as usize,
            shared_ff: shared as usize * expert_ff as usize,
            experts: experts as usize,
            cycles: size("loop_cycles")?,
            fp8: root.value.get("quantization_config").is_some(),
            vocab: hf::vocab::Config::parse(config)?.with_pre("glm4")?,
            keys: keys.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        })
    }

    /// The stored tensors `sources`, each of `shape`, read as `how` says into `to` (for
    /// [`How::KeyValue`] the key half, the value half beside it).
    fn entry(&self, sources: Vec<String>, shape: &[usize], how: How, to: String) -> Entry {
        let mut dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        if sources.len() > 1 {
            dims.push(sources.len() as u64);
        }
        let turned = || {
            vec![Step::IndexTail {
                head: self.index_dim,
                rope: self.rope,
            }]
        };
        let makes = match how {
            How::Matrix | How::Stored => vec![(to, Use::Exact, vec![], dims)],
            How::Wide => vec![(to, Use::Matrix(Plain::F32), vec![], dims)],
            How::IndexMatrix => vec![(to, Use::Exact, turned(), dims)],
            How::IndexNorm => vec![(to, Use::Matrix(Plain::F32), turned(), dims)],
            How::KeyValue => {
                let (heads, nope, v) = (self.heads, self.nope, self.v_head);
                let (rank, count) = (self.kv_lora as u64, heads as u64);
                let values = to.replace(names::ATTN_K_B, names::ATTN_V_B);
                vec![
                    (
                        to,
                        Use::Exact,
                        vec![Step::Half(kimi_k3::Step::KeyHalf { heads, nope, v })],
                        vec![nope as u64, rank, count],
                    ),
                    (
                        values,
                        Use::Exact,
                        vec![Step::Half(kimi_k3::Step::ValueHalf { heads, nope, v })],
                        vec![rank, v as u64, count],
                    ),
                ]
            }
        };
        let dtype = match how {
            How::Matrix | How::KeyValue | How::IndexMatrix if self.fp8 => Dtype::F8E4M3,
            _ => Dtype::Bf16,
        };
        Entry {
            sources,
            dtype,
            shape: shape.to_vec(),
            makes,
        }
    }

    /// Every tensor a folder of this config stores but the vision tower's, and what each becomes.
    fn table(&self) -> Vec<Entry> {
        use How::{IndexMatrix, IndexNorm, KeyValue, Matrix, Stored, Wide};
        let e = self.hidden;
        let mut out = vec![];
        let mut model = |name: &str, shape: &[usize], how: How, to: String| {
            out.push(self.entry(vec![name.to_string()], shape, how, to));
        };
        let table = [self.vocab_size, e];
        model(
            "model.language_model.embed_tokens.weight",
            &table,
            Stored,
            names::token_embd(),
        );
        model("lm_head.weight", &table, Stored, names::output());
        model(
            "model.language_model.norm.weight",
            &[e],
            Wide,
            names::output_norm(),
        );
        for c in 0..self.cycles {
            let gate = format!("loop_region_gate_1_{c}");
            model(
                &format!("{gate}.weight"),
                &[1, e],
                Wide,
                names::loop_gate(Dialect::Bloomery, c),
            );
            model(
                &format!("{gate}.bias"),
                &[1],
                Wide,
                names::loop_gate_bias(Dialect::Bloomery, c),
            );
        }
        for b in 0..self.layers + self.nextn {
            let at = format!("model.language_model.layers.{b}.");
            let blk = |stem: &str| format!("blk.{b}.{stem}");
            let mut layer = |rest: &str, shape: &[usize], how: How, stem: &str| {
                out.push(self.entry(vec![format!("{at}{rest}")], shape, how, blk(stem)));
            };
            let head = self.nope + self.rope;
            let (q, kv) = (self.q_lora, self.kv_lora);
            layer("input_layernorm.weight", &[e], Wide, names::ATTN_NORM);
            layer(
                "post_attention_layernorm.weight",
                &[e],
                Wide,
                names::FFN_NORM,
            );
            layer(
                "self_attn.q_a_proj.weight",
                &[q, e],
                Matrix,
                names::ATTN_Q_A,
            );
            layer(
                "self_attn.q_a_layernorm.weight",
                &[q],
                Wide,
                names::ATTN_Q_A_NORM,
            );
            let rows = self.heads * head;
            layer(
                "self_attn.q_b_proj.weight",
                &[rows, q],
                Matrix,
                names::ATTN_Q_B,
            );
            layer(
                "self_attn.kv_a_proj_with_mqa.weight",
                &[kv + self.rope, e],
                Matrix,
                names::ATTN_KV_A_MQA,
            );
            layer(
                "self_attn.kv_a_layernorm.weight",
                &[kv],
                Wide,
                names::ATTN_KV_A_NORM,
            );
            let rows = self.heads * (self.nope + self.v_head);
            layer(
                "self_attn.kv_b_proj.weight",
                &[rows, kv],
                KeyValue,
                names::ATTN_K_B,
            );
            let values = self.heads * self.v_head;
            layer(
                "self_attn.o_proj.weight",
                &[e, values],
                Matrix,
                names::ATTN_OUTPUT,
            );
            if self.indexer[b] {
                let (n, d) = (self.index_heads, self.index_dim);
                let mut index = |rest: &str, shape: &[usize], how: How, stem: &str| {
                    layer(&format!("self_attn.indexer.{rest}"), shape, how, stem);
                };
                index(
                    "wq_b.weight",
                    &[n * d, q],
                    IndexMatrix,
                    names::INDEXER_ATTN_Q_B,
                );
                index("wk.weight", &[d, e], IndexMatrix, names::INDEXER_ATTN_K);
                index("k_norm.weight", &[d], IndexNorm, names::INDEXER_K_NORM_W);
                index("k_norm.bias", &[d], IndexNorm, names::INDEXER_K_NORM_B);
                index("weights_proj.weight", &[n, e], Stored, names::INDEXER_PROJ);
            }
            if b < self.dense_lead {
                let ff = self.dense_ff;
                layer("mlp.gate_proj.weight", &[ff, e], Matrix, names::FFN_GATE);
                layer("mlp.up_proj.weight", &[ff, e], Matrix, names::FFN_UP);
                layer("mlp.down_proj.weight", &[e, ff], Matrix, names::FFN_DOWN);
            } else {
                let (ff, n) = (self.shared_ff, self.experts);
                layer("mlp.gate.weight", &[n, e], Wide, names::FFN_GATE_INP);
                layer(
                    "mlp.gate.e_score_correction_bias",
                    &[n],
                    Wide,
                    names::EXP_PROBS_B,
                );
                let mut shared = |proj: &str, shape: &[usize], stem: &str| {
                    layer(
                        &format!("mlp.shared_experts.{proj}.weight"),
                        shape,
                        Matrix,
                        stem,
                    );
                };
                shared("gate_proj", &[ff, e], names::FFN_GATE_SHEXP);
                shared("up_proj", &[ff, e], names::FFN_UP_SHEXP);
                shared("down_proj", &[e, ff], names::FFN_DOWN_SHEXP);
            }
            if b >= self.layers {
                layer("eh_proj.weight", &[e, 2 * e], Stored, names::NEXTN_EH_PROJ);
                layer("enorm.weight", &[e], Wide, names::NEXTN_ENORM);
                layer("hnorm.weight", &[e], Wide, names::NEXTN_HNORM);
                layer(
                    "shared_head.norm.weight",
                    &[e],
                    Wide,
                    names::NEXTN_SHARED_HEAD_NORM,
                );
            }
            if b >= self.dense_lead {
                let ff = self.expert_ff;
                for (proj, shape, stem) in [
                    ("gate_proj", [ff, e], names::FFN_GATE_EXPS),
                    ("up_proj", [ff, e], names::FFN_UP_EXPS),
                    ("down_proj", [e, ff], names::FFN_DOWN_EXPS),
                ] {
                    let experts = (0..self.experts)
                        .map(|x| format!("{at}mlp.experts.{x}.{proj}.weight"))
                        .collect();
                    out.push(self.entry(experts, &shape, Matrix, blk(stem)));
                }
            }
        }
        // The one tensor the checkpoint stores F32.
        for entry in &mut out {
            if entry.sources[0].ends_with(".e_score_correction_bias") {
                entry.dtype = Dtype::F32;
            }
        }
        out
    }
}

/// Why the map skips the folder tensor `name`; `None` for a name it reads.
fn skip_reason(name: &str) -> Option<&'static str> {
    name.starts_with(VISION)
        .then_some("the vision tower: this map makes the text model alone")
}

impl FolderMap for Checkpoint {
    type Step = Step;

    const MODEL_TYPES: &'static [&'static str] = &["glm_loop"];

    fn parse(config: &Json) -> Result<Self, Error> {
        Checkpoint::read(config)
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
            for (to, role, steps, dims) in entry.makes {
                let made = Mapped {
                    sources: entry.sources.clone(),
                    role,
                    steps,
                    dims,
                    origin: Origin::Made,
                };
                tensors.insert(to, made);
            }
        }
        if let Some((name, _)) = left.first_key_value() {
            return Err(refuse(
                name,
                "is a tensor no layer of this config holds: indexer_types, first_k_dense_replace, \
                 num_hidden_layers and num_nextn_predict_layers say which layers hold which",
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
                    let grid = vec![entry.shape[0], entry.shape[1].div_ceil(SCALE_BLOCK)];
                    tensors.push((format!("{name}_scale_inv"), Dtype::U8, grid));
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
