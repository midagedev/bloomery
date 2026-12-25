//! Hy4.1-flash's checkpoint folder (`model_type: hy_v4_flash`) in the names, layouts and keys of a
//! `hy_v4_flash` GGUF ([`gguf::arch::hy_v4_flash`]), for `bloomery-quantize --hf`.
//!
//! [`Checkpoint::table`] is the whole map: every tensor a folder of the config stores, its shape
//! and type, and what it becomes. A folder that lacks one of its tensors, holds one at another
//! shape or holds one more is refused by the tensor's name.
//!
//! - **`kv_b_proj`** holds each head's 192 key rows then its 256 value rows over the latent. It is
//!   two tensors: `attn_k_b.weight` `[192, 512, heads]`, the key rows transposed, and
//!   `attn_v_b.weight` `[512, 256, heads]`, the value rows as stored ([`kimi_k3::Step`]). No row is
//!   turned for the rope.
//! - **The experts** are two tensors a layer: `gate_up_proj` `[experts, 2 ff, latent]`, each
//!   expert's gate rows then its up rows, cut into the two stacks, and `down_proj`.
//! - **An n-gram site**'s four key projections and its value projection are the rows of one matrix
//!   (`engram_kv.weight`), their biases its `engram_kv_b.weight`; `engram_gate.weight` is each
//!   key's `norm_key` times its `norm_query`, which only ever meet as a product.
//! - **The n-gram rows** are skipped: 660 million rows of 96 values a folder keeps in BF16, 127 GB,
//!   which no reader of the program takes. A GGUF set holds them as a shard of its own
//!   (`per_layer_token_embd.weight`, F8_E4M3 or IQ4_NL), and a loader refuses a set without it by
//!   that name. The hash that finds a row is the header's: the bucket sizes of the config, the
//!   offsets and multipliers derived ([`hf::engram`]), and the sites' one `lookup_table`.
//! - **The draft** (`model.dfly_layers.`) and **the vision tower** (`vit.`) are skipped.

use std::collections::BTreeMap;

use gguf::{GgmlType, Value};
use hf::modelopt::{Normal, Plain, Use};
use hf::quant_config::ModuleClass;
use hf::schema::{Fields, Rule, Rule::*, Type};
use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::section::Section;
use super::{kimi_k3, trunk};
use crate::folder::{Error, FolderMap, Mapped, Mapping, Origin, Stored, VocabSpec, refuse};
use crate::part;

#[cfg(test)]
mod tests;

/// The header's architecture word, the config's `model_type`.
pub const ARCH: &str = gguf::arch::hy_v4_flash::ARCH;

/// `expert_gating_func`'s sigmoid router, llama.cpp's `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const SIGMOID: u32 = 2;

/// Where a site's n-gram rows and its token table sit in a layer.
const SITE_ROWS: &str = "engram_layer.multi_head_embedding.embedding.weight";
const SITE_TOKENS: &str = "engram_layer.lookup_table";

/// The key projections of one n-gram site, beside its one value projection.
const SITE_KEYS: usize = 4;

/// The rule of a field of the block-parallel draft.
const DRAFT_NUMBER: Rule = Ignore(Type::Number, "the draft, which the map skips");
const DRAFT_BOOL: Rule = Ignore(Type::Bool, "the draft, which the map skips");
const DRAFT_STRING: Rule = Ignore(Type::String, "the draft, which the map skips");
const DRAFT_ARRAY: Rule = Ignore(Type::Array, "the draft, which the map skips");
/// A field of the draft that is null or a number.
const DRAFT_UNSET: Rule = Only("[null]");

/// The rule of an id that marks an image's or a video's place in the text.
const IMAGE: Rule = Ignore(
    Type::Number,
    "marks a place the skipped vision tower fills; the vocabulary holds the token by its text",
);

/// `config.json`'s top-level keys.
const ROOT: &Fields = &[
    (
        "architectures",
        Need(r#"[["HYV4FlashForConditionalGeneration"]]"#),
    ),
    ("model_type", Need(r#"["hy_v4_flash"]"#)),
    ("text_config", Read),
    trunk::DTYPE,
    (
        "vision_config",
        Ignore(Type::Object, "the vision tower, which the map skips"),
    ),
    (
        "processor_class",
        Ignore(Type::String, "names the image processor"),
    ),
    (
        "spatial_merge_size",
        Ignore(Type::Number, "the vision tower, which the map skips"),
    ),
    ("image_start_token_id", IMAGE),
    ("image_end_token_id", IMAGE),
    ("image_newline_token_id", IMAGE),
    ("image_token_id", IMAGE),
    ("video_start_token_id", IMAGE),
    ("video_end_token_id", IMAGE),
    ("video_token_id", IMAGE),
    ("vision_start_token_id", IMAGE),
    ("dfly_attn_causal", DRAFT_BOOL),
    ("dfly_attn_post_proj_norm", DRAFT_BOOL),
    ("dfly_block_size", DRAFT_NUMBER),
    ("dfly_confidence_head_with_lc", DRAFT_BOOL),
    ("dfly_context_local_window", DRAFT_UNSET),
    ("dfly_enable_confidence_head", DRAFT_BOOL),
    ("dfly_enable_hidden_correction", DRAFT_BOOL),
    ("dfly_enable_ihc", DRAFT_BOOL),
    ("dfly_enable_lm_head_fp32", DRAFT_BOOL),
    ("dfly_enable_logit_correction", DRAFT_BOOL),
    ("dfly_has_own_lm_head", DRAFT_BOOL),
    ("dfly_hidden_correction_intermediate_size", DRAFT_UNSET),
    ("dfly_intermediate_size", DRAFT_NUMBER),
    ("dfly_logit_correction_intermediate_size", DRAFT_NUMBER),
    ("dfly_logit_correction_num_slots", DRAFT_NUMBER),
    ("dfly_logit_correction_rank", DRAFT_NUMBER),
    ("dfly_mask_token_id", DRAFT_NUMBER),
    ("dfly_mlp_type", DRAFT_STRING),
    ("dfly_mtp_fusion", DRAFT_STRING),
    ("dfly_num_hidden_layers", DRAFT_NUMBER),
    ("dfly_rms_norm_eps", DRAFT_NUMBER),
    ("dfly_sample_from_anchor", DRAFT_BOOL),
    ("dfly_target_index_layer", DRAFT_ARRAY),
    ("dfly_target_index_topk", DRAFT_NUMBER),
    ("dfly_target_kv_layers", DRAFT_ARRAY),
    ("dfly_use_mtp_fuse012", DRAFT_BOOL),
];

/// A field that picks one of several kernels of the same result.
const KERNEL: &str = "picks a kernel of the same result";
/// A field only training reads.
const TRAINING: &str = "acts in training only";

/// `text_config`'s keys.
const TEXT: &Fields = &[
    ("architectures", Only(r#"[["HYV4FlashForCausalLM"]]"#)),
    ("model_type", Need(r#"["hy_v4_flash"]"#)),
    ("num_hidden_layers", Read),
    ("num_nextn_predict_layers", Only("[0]")),
    ("max_position_embeddings", Read),
    ("hidden_size", Read),
    ("vocab_size", Read),
    ("rms_norm_eps", Read),
    ("hidden_act", Only(r#"["silu"]"#)),
    ("attention_bias", Only("[false]")),
    trunk::HEAD_OWN,
    // The latent attention: a query latent, a cached latent, heads of an unrotated and a roped
    // part, an elementwise gate before the output projection and a sink a head.
    ("use_mla", Need("[true]")),
    ("num_attention_heads", Read),
    ("num_key_value_heads", Read),
    ("q_lora_rank", Read),
    ("kv_lora_rank", Read),
    ("qk_head_dim", Read),
    ("qk_nope_head_dim", Read),
    ("qk_rope_head_dim", Read),
    ("v_head_dim", Read),
    ("head_dim", Read),
    ("qk_norm", Need("[true]")),
    ("full_nope", Only("[false]")),
    ("gated_mla", Need("[true]")),
    ("gating_type", Need(r#"["elementwise"]"#)),
    ("gate_groups", Only("[1]")),
    ("gate_lora_op", Only(r#"["none"]"#)),
    ("gate_lora_rank", Only("[null]")),
    ("o_groups", Only("[1]")),
    ("o_lora_op", Only(r#"["none"]"#)),
    ("o_lora_rank", Only("[null]")),
    ("learnable_sink", Need("[true]")),
    (
        "learnable_sink_init",
        Ignore(Type::Number, "initializes weights the checkpoint holds"),
    ),
    ("sandwich_norm", Need("[true]")),
    ("dsa_skip_attn_post_norm", Only("[false]")),
    ("rope_parameters", Read),
    // The window layers, and which layers they are.
    ("layer_types", Read),
    ("swa_pattern", Read),
    ("sliding_window", Read),
    ("window_size", Read),
    ("swa_num_attention_heads", Read),
    ("swa_qk_head_dim", Read),
    ("swa_qk_nope_head_dim", Read),
    ("swa_qk_rope_head_dim", Read),
    ("swa_v_head_dim", Read),
    // The sparse layers' index over pooled keys. Every one holds an index of its own; the fine
    // index the pooled one was trained beside is not in the folder.
    ("use_dsa", Need("[true]")),
    ("indexer_types", Read),
    ("use_compressed_indexer", Need("[true]")),
    ("compressed_indexer_num_attention_heads", Read),
    ("compressed_indexer_head_dim", Read),
    ("compressed_indexer_compress_ratio", Read),
    ("compressed_indexer_group_topk", Read),
    ("compressed_indexer_candidate_topk", Read),
    ("compressed_indexer_key_pooling", Need(r#"["gated"]"#)),
    ("compressed_indexer_reuse_fine_indexer", Need("[false]")),
    ("compressed_indexer_skip_fine_select", Need("[true]")),
    (
        "compressed_indexer_stage2_query_block_size",
        Ignore(Type::Number, KERNEL),
    ),
    (
        "compressed_indexer_teacher_pooling_type",
        Ignore(Type::String, TRAINING),
    ),
    (
        "compressed_indexer_triton_pooling_min_groups",
        Ignore(Type::Number, KERNEL),
    ),
    (
        "compressed_indexer_use_triton_pooling",
        Ignore(Type::Bool, KERNEL),
    ),
    ("index_head_dim", Read),
    ("index_n_heads", Read),
    ("index_topk", Read),
    // The hyper-connections: `enable_ihc`'s streams, mixed by `hc_pre`.
    ("enable_ihc", Need("[true]")),
    ("hc_mult", Read),
    ("hc_eps", Read),
    ("hc_magnitude", Read),
    ("ihc_kernel_backend", Ignore(Type::String, KERNEL)),
    // The feed-forward blocks: a dense lead, then routed ones over a latent.
    ("intermediate_size", Read),
    ("first_k_dense_replace", Read),
    ("mlp_layer_types", Read),
    ("moe_intermediate_size", Read),
    ("routed_expert_hidden_size", Read),
    ("n_routed_experts", Read),
    ("n_shared_experts", Read),
    ("num_experts_per_tok", Read),
    ("norm_topk_prob", Read),
    ("routed_scaling_factor", Read),
    ("swiglu_limit", Read),
    ("moe_router_use_sigmoid", Need("[true]")),
    ("moe_router_enable_expert_bias", Need("[true]")),
    ("n_group", Only("[1]")),
    ("topk_group", Only("[1]")),
    ("use_grouped_mm", Ignore(Type::Bool, KERNEL)),
    ("moe_aux_loss_coeff", Ignore(Type::Number, TRAINING)),
    ("output_router_logits", Only("[false]")),
    // The n-gram sites.
    ("engram_layer_ids", Read),
    ("engram_layer_head_vocab_sizes", Read),
    ("engram_max_ngram_size", Read),
    ("engram_n_embed_per_ngram", Read),
    ("engram_n_head_per_ngram", Read),
    ("engram_pad_id", Read),
    ("engram_seed", Only("[0]")),
    ("engram_fp8_embedding", Only("[false]")),
    ("engram_isolate_fffd_namespace", Only("[false]")),
    (
        "engram_vocab_size",
        Ignore(
            Type::Array,
            "where the search for each site's bucket sizes starts, which the config lists",
        ),
    ),
    (
        "engram_embed_random_seed",
        Ignore(Type::Number, "initializes weights the checkpoint holds"),
    ),
    ("engram_tokenizer_name_or_path", Only("[null]")),
    ("engram_vocab_map_path", Only("[null]")),
    // The tokenizer's ids, which `hf::vocab::Config` reads.
    ("bos_token_id", Read),
    ("eos_token_id", Read),
    ("pad_token_id", Read),
    (
        "attention_dropout",
        Ignore(Type::Number, "dropout acts in training only"),
    ),
    (
        "initializer_range",
        Ignore(Type::Number, "initializes weights the checkpoint holds"),
    ),
    ("bitwise_backward_align", Ignore(Type::Bool, TRAINING)),
    (
        "enable_lm_head_fp32",
        Ignore(
            Type::Bool,
            "the head's products summed in F32, as the program sums them",
        ),
    ),
    ("fast_op_fp32_linear_gemm", Ignore(Type::Bool, KERNEL)),
    (
        "return_bos_score",
        Ignore(
            Type::Bool,
            "an output of the pooled index the text needs none of",
        ),
    ),
    (
        "return_max_logit",
        Ignore(
            Type::Bool,
            "an output of the pooled index the text needs none of",
        ),
    ),
    (
        "use_cache",
        Ignore(
            Type::Bool,
            "whether HF keeps its cache; outputs are the same",
        ),
    ),
];

/// One entry of `rope_parameters`: an unscaled rope whose pairs three position axes share for an
/// image and turn alike for text.
const ROPE: &Fields = &[
    ("rope_theta", Read),
    ("rope_type", Need(r#"["default"]"#)),
    ("mrope_interleaved", Need("[true]")),
    ("mrope_section", Read),
];

/// The two kinds of a layer, `layer_types`' words and `rope_parameters`' entries.
const SPARSE: &str = "deepseek_sparse_attention";
const WINDOW: &str = "sliding_attention";

/// `rope_parameters`' entries, one a kind of layer.
const ROPES: &Fields = &[(SPARSE, Read), (WINDOW, Read)];

/// A move of a normalized tensor into the program's layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// A half of the fused key and value up-projection.
    Half(kimi_k3::Step),
    /// Of a stack of experts of `2 · rows` rows each, the rows `at · rows` on: the gate (0) or the
    /// up (1).
    Rows { rows: usize, at: usize },
    /// A stack of matrices as the rows of one, `[k, rows, n]` as `[k, rows · n]`.
    Joined,
    /// A stack of F32 vector pairs `[k, 1, 2 n]` as each pair's elementwise product, `[k, n]`.
    Pairs,
}

impl Step {
    /// Move `t`, the normalized source of the tensor `name`, into the layout. A source of another
    /// shape or type than the move reads is refused with why, and `t` is then as it was.
    pub fn apply(&self, name: &str, t: &mut Normal) -> Result<(), String> {
        let why = |t: &Normal, reads: &str| {
            Err(format!(
                "{name}: {self:?} reads {reads}, not type {} dims {:?} of {} bytes",
                t.type_id,
                t.dims,
                t.bytes.len()
            ))
        };
        match *self {
            Step::Half(ref step) => return step.apply(name, t),
            Step::Rows { rows, at } => {
                let block = match t.dims[..] {
                    [k, both, n]
                        if t.type_id == GgmlType::BF16.as_u32()
                            && at < 2
                            && rows > 0
                            && both == 2 * rows as u64 =>
                    {
                        usize::try_from(k)
                            .ok()
                            .and_then(|k| k.checked_mul(2 * rows))
                            .filter(|half| Some(t.bytes.len()) == half.checked_mul(2 * n as usize))
                    }
                    _ => None,
                };
                let Some(half) = block.filter(|&half| half > 0) else {
                    return why(t, "a BF16 stack of the gate's and the up's rows");
                };
                let expert = 2 * half;
                let experts = t.bytes.len() / expert;
                for x in 0..experts {
                    let from = x * expert + at * half;
                    t.bytes.copy_within(from..from + half, x * half);
                }
                t.bytes.truncate(experts * half);
                t.dims[1] = rows as u64;
            }
            Step::Joined => {
                let [k, rows, n] = t.dims[..] else {
                    return why(t, "a stack of matrices");
                };
                t.dims = vec![k, rows * n];
            }
            Step::Pairs => {
                let (k, n) = match t.dims[..] {
                    [k, 1, both]
                        if t.type_id == GgmlType::F32.as_u32()
                            && both.is_multiple_of(2)
                            && t.bytes.len() as u64 == 4 * k * both =>
                    {
                        (k as usize, both / 2)
                    }
                    _ => return why(t, "F32 vectors in pairs"),
                };
                let mut out = Vec::with_capacity(t.bytes.len() / 2);
                for pair in t.bytes.chunks_exact(8 * k) {
                    let (a, b) = pair.split_at(4 * k);
                    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
                        let y = f32::from_le_bytes(*a) * f32::from_le_bytes(*b);
                        if !y.is_finite() {
                            return Err(format!("{name}: {self:?}: a product is {y}"));
                        }
                        out.extend_from_slice(&y.to_le_bytes());
                    }
                }
                t.bytes = out;
                t.dims = vec![k as u64, n];
            }
        }
        Ok(())
    }
}

/// How a stored tensor is read.
#[derive(Clone, Copy)]
enum How {
    /// A matrix: BF16 as stored.
    Matrix,
    /// A norm, a bias, a scale, the router, or a table of the hyper-connections and the pooled index:
    /// F32.
    Wide,
    /// `kv_b_proj` of a layer of this many heads, which is `attn_k_b` and `attn_v_b`.
    KeyValue(usize),
    /// `gate_up_proj`, which is the gate stack and the up stack.
    GateUp,
    /// Sources joined as the rows of one BF16 matrix.
    JoinedRows,
    /// Vectors joined as the rows of one F32 matrix.
    JoinedWide,
    /// Vectors in pairs, each pair its product.
    Products,
}

/// One tensor of [`Checkpoint::table`].
struct Entry {
    /// The stored tensors, each of `shape`.
    sources: Vec<String>,
    dtype: Dtype,
    shape: Vec<usize>,
    /// What they make: each tensor's name, role, moves and ggml dims.
    makes: Vec<(String, Use, Vec<Step>, Vec<u64>)>,
}

/// One n-gram site: its layer, and its buckets' sizes, the orders in turn.
#[derive(Debug)]
struct Site {
    layer: usize,
    sizes: Vec<u64>,
}

/// The config values the map reads, checked, and the header keys they make.
#[derive(Debug)]
pub struct Checkpoint {
    /// Each layer's heads and whether it is a sparse one, which holds a pooled index.
    layers: Vec<(usize, bool)>,
    /// The blocks before the first routed one.
    dense_lead: usize,
    hidden: usize,
    vocab_size: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    v_head: usize,
    index_heads: usize,
    index_dim: usize,
    /// Positions a pooled key covers.
    pool: usize,
    /// The hyper-connections' streams.
    streams: usize,
    dense_ff: usize,
    expert_ff: usize,
    /// The shared experts' rows together.
    shared_ff: usize,
    latent: usize,
    experts: usize,
    sites: Vec<Site>,
    /// The values of one n-gram bucket's row.
    row: usize,
    ngram: usize,
    vocab: VocabSpec,
    /// The header's model keys by suffix, under the architecture's name.
    keys: Vec<(String, Value)>,
}

/// The entries of the per-layer list `key` of `s`, one string a layer.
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

/// `key` of `s` as a list of whole numbers.
fn numbers(s: &Section<'_, Error>, key: &str) -> Result<Vec<u64>, Error> {
    s.array(key)?
        .iter()
        .map(Json::as_u64)
        .collect::<Option<_>>()
        .ok_or_else(|| s.bad(key, "is not a list of whole numbers"))
}

/// `key` of `s` refused unless it is `want`, which `of` says.
fn same(s: &Section<'_, Error>, key: &str, want: usize, of: &str) -> Result<(), Error> {
    let v = s.count(key)? as usize;
    if v == want {
        return Ok(());
    }
    Err(s.bad(key, &format!("is {v}, not {of} {want}")))
}

/// The entry `kind` of `rope_parameters`: its base and its three axes, which share the `pairs`
/// pairs of the roped part.
fn rope_of(ropes: &Json, kind: &str, pairs: usize) -> Result<(f32, Vec<i32>), Error> {
    let entry = ropes
        .get(kind)
        .ok_or_else(|| Error::Refused(format!("rope_parameters.{kind} is missing")))?;
    let path = format!("rope_parameters.{kind}");
    let s = Section::<Error>::new(entry, &path)?;
    s.check(&[ROPE])?;
    let axes = numbers(&s, "mrope_section")?;
    if axes.len() != 3 || axes.iter().sum::<u64>() != pairs as u64 {
        return Err(s.bad(
            "mrope_section",
            &format!("is not three axes sharing the {pairs} pairs of the rope"),
        ));
    }
    Ok((
        s.number("rope_theta")?,
        axes.into_iter().map(|v| v as i32).collect(),
    ))
}

impl Checkpoint {
    fn read(config: &Json) -> Result<Checkpoint, Error> {
        let root = Section::<Error>::new(config, "config.json")?;
        root.check(&[ROOT])?;
        let text = Section::<Error>::new(root.field("text_config")?, "text_config")?;
        text.check(&[TEXT])?;
        let n = |key: &str| text.count(key);
        let size = |key: &str| text.count(key).map(|v| v as usize);

        // The attention's widths, one set for both kinds of layer but the heads.
        let (nope, roped) = (size("qk_nope_head_dim")?, size("qk_rope_head_dim")?);
        let v_head = size("v_head_dim")?;
        same(&text, "qk_head_dim", nope + roped, "the two parts'")?;
        same(&text, "head_dim", roped, "qk_rope_head_dim's")?;
        same(&text, "swa_qk_head_dim", nope + roped, "qk_head_dim's")?;
        same(&text, "swa_qk_nope_head_dim", nope, "qk_nope_head_dim's")?;
        same(&text, "swa_qk_rope_head_dim", roped, "qk_rope_head_dim's")?;
        same(&text, "swa_v_head_dim", v_head, "v_head_dim's")?;
        let heads = size("num_attention_heads")?;
        same(&text, "num_key_value_heads", heads, "num_attention_heads'")?;
        let window_heads = size("swa_num_attention_heads")?;

        let count = size("num_hidden_layers")?;
        let window_words = numbers(&text, "swa_pattern")?;
        let mut layers = Vec::with_capacity(count);
        for (l, kind) in kinds(&text, "layer_types", count)?.into_iter().enumerate() {
            let sparse = match kind {
                SPARSE => true,
                WINDOW => false,
                _ => {
                    return Err(text.bad(
                        "layer_types",
                        &format!("entry {l} is {kind:?}, not {SPARSE} or {WINDOW}"),
                    ));
                }
            };
            if window_words.get(l) != Some(&u64::from(!sparse)) || window_words.len() != count {
                return Err(text.bad(
                    "swa_pattern",
                    &format!("does not mark layer {l} as layer_types' {kind} does"),
                ));
            }
            layers.push((if sparse { heads } else { window_heads }, sparse));
        }
        if let Some(l) = kinds(&text, "indexer_types", count)?
            .iter()
            .position(|&k| k != "full")
        {
            return Err(text.bad("indexer_types", &format!("entry {l} is not full")));
        }
        let dense_lead = size("first_k_dense_replace")?;
        if dense_lead >= count {
            return Err(text.bad("first_k_dense_replace", "leaves no routed layer"));
        }
        for (l, kind) in kinds(&text, "mlp_layer_types", count)?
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
        let window = n("sliding_window")?;
        if numbers(&text, "window_size")? != [u64::from(window) - 1, 0] {
            return Err(text.bad(
                "window_size",
                &format!("is not the {window} of sliding_window, all behind the position"),
            ));
        }

        // The pooled index, whose words the fine index's repeat.
        let index_heads = size("compressed_indexer_num_attention_heads")?;
        let index_dim = size("compressed_indexer_head_dim")?;
        let (pool, kept) = (
            size("compressed_indexer_compress_ratio")?,
            size("compressed_indexer_candidate_topk")?,
        );
        same(&text, "index_n_heads", index_heads, "the pooled index's")?;
        same(&text, "index_head_dim", index_dim, "the pooled index's")?;
        same(&text, "index_topk", kept, "the pooled index's")?;
        same(
            &text,
            "compressed_indexer_group_topk",
            kept / pool,
            "the pools of its candidates,",
        )?;

        let ropes = text.field("rope_parameters")?;
        Section::<Error>::new(ropes, "rope_parameters")?.check(&[ROPES])?;
        let (base, axes) = rope_of(ropes, SPARSE, roped / 2)?;
        let (window_base, window_axes) = rope_of(ropes, WINDOW, roped / 2)?;
        if axes != window_axes {
            return Err(text.bad("rope_parameters", "gives its two kinds other axes"));
        }

        let (experts, used) = (n("n_routed_experts")?, n("num_experts_per_tok")?);
        if used > experts {
            return Err(text.bad("num_experts_per_tok", "exceeds n_routed_experts"));
        }
        let (expert_ff, shared) = (n("moe_intermediate_size")?, n("n_shared_experts")?);
        let norm = text
            .field("norm_topk_prob")?
            .as_bool()
            .ok_or_else(|| text.bad("norm_topk_prob", "is not a bool"))?;
        let clamp = text.number("swiglu_limit")?;

        // The n-gram sites: the config counts layers from 1.
        let ngram = size("engram_max_ngram_size")?;
        let per_order = size("engram_n_head_per_ngram")?;
        let wide = size("engram_n_embed_per_ngram")?;
        if ngram < 2 || !wide.is_multiple_of(per_order) {
            return Err(text.bad(
                "engram_n_embed_per_ngram",
                &format!("is {wide}, not rows of {per_order} heads"),
            ));
        }
        let lists = text
            .field("engram_layer_head_vocab_sizes")?
            .as_object()
            .ok_or_else(|| text.bad("engram_layer_head_vocab_sizes", "is not an object"))?;
        let ids = numbers(&text, "engram_layer_ids")?;
        if lists.len() != ids.len() {
            return Err(text.bad(
                "engram_layer_head_vocab_sizes",
                &format!("lists {} sites of {}", lists.len(), ids.len()),
            ));
        }
        let mut sites = vec![];
        for id in ids {
            let bad = |why: &str| {
                text.bad(
                    "engram_layer_head_vocab_sizes",
                    &format!("entry {id} {why}"),
                )
            };
            let layer = usize::try_from(id)
                .ok()
                .and_then(|id| id.checked_sub(1))
                .filter(|&l| l < count)
                .ok_or_else(|| text.bad("engram_layer_ids", &format!("holds {id}, no layer")))?;
            let orders: Vec<Vec<u64>> = lists
                .get(&id.to_string())
                .and_then(Json::as_array)
                .and_then(|orders| {
                    orders
                        .iter()
                        .map(|o| o.as_array()?.iter().map(Json::as_u64).collect())
                        .collect::<Option<_>>()
                })
                .ok_or_else(|| bad("is not a list of bucket sizes an order"))?;
            if orders.len() != ngram - 1 || orders.iter().any(|o| o.len() != per_order) {
                return Err(bad(&format!(
                    "is not {per_order} bucket sizes for each of {} orders",
                    ngram - 1
                )));
            }
            sites.push(Site {
                layer,
                sizes: orders.concat(),
            });
        }
        if sites.is_empty() || !sites.is_sorted_by(|a, b| a.layer < b.layer) {
            return Err(text.bad("engram_layer_ids", "is not a rising list of layers"));
        }

        let u = |v: usize| Value::U32(v as u32);
        let sizes: Vec<u64> = sites.iter().flat_map(|s| s.sizes.clone()).collect();
        let mut end = 0u64;
        let offsets = sizes
            .iter()
            .map(|size| {
                let at = end;
                end += size;
                Value::U64(at)
            })
            .collect();
        let (q_lora, kv_lora) = (size("q_lora_rank")?, size("kv_lora_rank")?);
        let row = wide / per_order;
        // The cached row is the latent and the roped part beside it, one a position whatever the
        // heads: `key_length`, `value_length` and one key head say that, and the `_mla` pair the
        // heads' own widths, as llama.cpp's converters write a latent attention.
        let keys: Vec<(&str, Value)> = vec![
            ("vocab_size", Value::U32(n("vocab_size")?)),
            ("context_length", Value::U32(n("max_position_embeddings")?)),
            ("embedding_length", Value::U32(n("hidden_size")?)),
            ("block_count", u(count)),
            ("feed_forward_length", Value::U32(n("intermediate_size")?)),
            ("leading_dense_block_count", u(dense_lead)),
            (
                "attention.head_count",
                Value::Array(layers.iter().map(|l| Value::I32(l.0 as i32)).collect()),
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
            ("attention.sliding_window", Value::U32(window)),
            (
                "attention.sliding_window_pattern",
                Value::Array(layers.iter().map(|l| Value::Bool(!l.1)).collect()),
            ),
            ("attention.indexer.head_count", u(index_heads)),
            ("attention.indexer.key_length", u(index_dim)),
            ("attention.indexer.top_k", u(kept)),
            (
                "attention.indexer.types",
                Value::Array(layers.iter().map(|l| Value::Bool(l.1)).collect()),
            ),
            ("attention.indexer.kpool", u(pool)),
            // The query's own pool is always among the kept ones.
            ("attention.indexer.kpool_select_tail", Value::Bool(true)),
            ("rope.dimension_count", u(roped)),
            (
                "rope.dimension_sections",
                // A fourth axis no model here has, as llama.cpp's converters pad the list.
                Value::Array(axes.into_iter().chain([0]).map(Value::I32).collect()),
            ),
            ("rope.freq_base", Value::F32(base)),
            ("rope.freq_base_swa", Value::F32(window_base)),
            ("hyper_connection.count", Value::U32(n("hc_mult")?)),
            (
                "hyper_connection.epsilon",
                Value::F32(text.number("hc_eps")?),
            ),
            (
                "hyper_connection.magnitude",
                Value::F32(text.number("hc_magnitude")?),
            ),
            ("expert_count", Value::U32(experts)),
            ("expert_used_count", Value::U32(used)),
            ("expert_shared_count", Value::U32(shared)),
            ("expert_feed_forward_length", Value::U32(expert_ff)),
            (
                "expert_latent_length",
                Value::U32(n("routed_expert_hidden_size")?),
            ),
            ("expert_gating_func", Value::U32(SIGMOID)),
            ("expert_weights_norm", Value::Bool(norm)),
            (
                "expert_weights_scale",
                Value::F32(text.number("routed_scaling_factor")?),
            ),
            (
                "swiglu_clamp_exp",
                Value::Array(vec![Value::F32(clamp); count]),
            ),
            (
                "ple.layers",
                Value::Array(sites.iter().map(|s| Value::I32(s.layer as i32)).collect()),
            ),
            ("ple.ngram_size", u(ngram)),
            ("ple.heads_per_ngram", u(per_order)),
            ("embedding_length_per_layer_input", u(row)),
            (
                "ple.head_vocab_sizes",
                Value::Array(sizes.into_iter().map(Value::U64).collect()),
            ),
            ("ple.head_offsets", Value::Array(offsets)),
            ("engram.pad_token_id", Value::U32(n("engram_pad_id")?)),
        ];
        Ok(Checkpoint {
            layers,
            dense_lead,
            hidden: size("hidden_size")?,
            vocab_size: size("vocab_size")?,
            q_lora,
            kv_lora,
            nope,
            rope: roped,
            v_head,
            index_heads,
            index_dim,
            pool,
            streams: size("hc_mult")?,
            dense_ff: size("intermediate_size")?,
            expert_ff: expert_ff as usize,
            shared_ff: shared as usize * expert_ff as usize,
            latent: size("routed_expert_hidden_size")?,
            experts: experts as usize,
            sites,
            row,
            ngram,
            vocab: hf::vocab::Config::parse(config)?,
            keys: keys.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        })
    }

    /// The header keys of the hash, from the sites' one token table `tokens`: the compressed id of
    /// each token it covers, each later id of the vocabulary itself; and the multipliers of a
    /// compressed vocabulary of the table's ids.
    fn hash_keys(&self, tokens: &[i32]) -> Result<Vec<(String, Value)>, Error> {
        let bad = |why: String| refuse(SITE_TOKENS, why);
        if tokens.is_empty() || tokens.len() > self.vocab_size {
            return Err(bad(format!(
                "covers {} tokens of a vocabulary of {}",
                tokens.len(),
                self.vocab_size
            )));
        }
        if let Some(t) = tokens.iter().find(|&&t| t < 0) {
            return Err(bad(format!("holds the id {t}")));
        }
        let compressed = tokens.iter().max().map_or(0, |&t| t as u64 + 1);
        let ids: Vec<u64> = self.sites.iter().map(|s| s.layer as u64 + 1).collect();
        let multipliers = hf::engram::multipliers(&ids, self.ngram, compressed).map_err(bad)?;
        let map = tokens
            .iter()
            .copied()
            .chain((tokens.len()..self.vocab_size).map(|id| id as i32));
        Ok(vec![
            (
                format!("{ARCH}.ple.layer_multipliers"),
                Value::Array(multipliers.into_iter().map(Value::U64).collect()),
            ),
            (
                format!("{ARCH}.engram.token_map"),
                Value::Array(map.map(Value::I32).collect()),
            ),
        ])
    }

    /// The stored tensors `sources`, each of `shape`, read as `how` says into `to` (for a tensor
    /// that makes two the first, the second beside it).
    fn entry(&self, sources: Vec<String>, shape: &[usize], how: How, to: String) -> Entry {
        let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
        let (bf16, wide) = (Use::Matrix(Plain::Bf16), Use::Matrix(Plain::F32));
        let n = sources.len() as u64;
        let makes = match how {
            How::Matrix => vec![(to, bf16, vec![], dims)],
            How::Wide => vec![(to, wide, vec![], dims)],
            How::KeyValue(heads) => {
                let (nope, v) = (self.nope, self.v_head);
                let (rank, count) = (self.kv_lora as u64, heads as u64);
                let values = to.replace("attn_k_b", "attn_v_b");
                vec![
                    (
                        to,
                        bf16,
                        vec![Step::Half(kimi_k3::Step::KeyHalf { heads, nope, v })],
                        vec![nope as u64, rank, count],
                    ),
                    (
                        values,
                        bf16,
                        vec![Step::Half(kimi_k3::Step::ValueHalf { heads, nope, v })],
                        vec![rank, v as u64, count],
                    ),
                ]
            }
            How::GateUp => {
                let rows = self.expert_ff;
                let up = to.replace("ffn_gate_exps", "ffn_up_exps");
                [(to, 0), (up, 1)]
                    .into_iter()
                    .map(|(to, at)| {
                        let dims = vec![dims[0], rows as u64, dims[2]];
                        (to, bf16, vec![Step::Rows { rows, at }], dims)
                    })
                    .collect()
            }
            How::JoinedRows => vec![(to, bf16, vec![Step::Joined], vec![dims[0], dims[1] * n])],
            How::JoinedWide => vec![(to, wide, vec![Step::Joined], vec![dims[0], n])],
            How::Products => vec![(to, wide, vec![Step::Pairs], vec![dims[0], n / 2])],
        };
        Entry {
            sources,
            dtype: Dtype::Bf16,
            shape: shape.to_vec(),
            makes,
        }
    }

    /// Every tensor a folder of this config stores but the skipped ones, and what each becomes.
    fn table(&self) -> Vec<Entry> {
        use How::{GateUp, JoinedRows, JoinedWide, KeyValue, Matrix, Products, Wide};
        let e = self.hidden;
        let mut out = vec![];
        let mut model = |name: &str, shape: &[usize], how: How, to: &str| {
            out.push(self.entry(vec![name.to_string()], shape, how, to.to_string()));
        };
        let table = [self.vocab_size, e];
        model(
            "model.embed_tokens.weight",
            &table,
            Matrix,
            "token_embd.weight",
        );
        model("lm_head.weight", &table, Matrix, "output.weight");
        model("model.norm.weight", &[e], Wide, "output_norm.weight");
        let hc = self.streams;
        for (part, shape) in [
            ("fn", vec![hc, hc * e]),
            ("base", vec![hc]),
            ("scale", vec![1]),
        ] {
            model(
                &format!("model.hc_head.hc_head_{part}"),
                &shape,
                Wide,
                &format!("output_hc_{part}.weight"),
            );
        }
        for (b, &(heads, sparse)) in self.layers.iter().enumerate() {
            let at = format!("model.layers.{b}.");
            let mut stack = |sources: Vec<String>, shape: &[usize], how: How, stem: &str| {
                let sources = sources.iter().map(|s| format!("{at}{s}")).collect();
                out.push(self.entry(sources, shape, how, format!("blk.{b}.{stem}")));
            };
            let mut layer = |name: &str, shape: &[usize], how: How, stem: &str| {
                stack(vec![name.to_string()], shape, how, stem);
            };
            layer("input_layernorm.weight", &[e], Wide, "attn_norm.weight");
            layer(
                "post_attention_layernorm.weight",
                &[e],
                Wide,
                "ffn_norm.weight",
            );
            layer(
                "self_attn.post_proj_norm.weight",
                &[e],
                Wide,
                "post_attention_norm.weight",
            );
            let post = if b < self.dense_lead {
                "mlp.post_fc2_norm.weight"
            } else {
                "mlp.combine_output_norm.weight"
            };
            layer(post, &[e], Wide, "post_ffw_norm.weight");
            for (sub, stem) in [("attn", "hc_attn"), ("mlp", "hc_ffn")] {
                let from = format!("hc_{sub}_layer.hc_pre.hc_");
                for (part, shape) in [
                    ("fn", vec![2 * hc, hc * e]),
                    ("base", vec![2 * hc]),
                    ("scale", vec![2]),
                ] {
                    let to = format!("{stem}_{part}.weight");
                    layer(&format!("{from}{part}"), &shape, Wide, &to);
                }
            }

            let (q, kv) = (self.q_lora, self.kv_lora);
            let mut attn = |name: &str, shape: &[usize], how: How, stem: &str| {
                layer(&format!("self_attn.{name}"), shape, how, stem);
            };
            attn("q_a_proj.weight", &[q, e], Matrix, "attn_q_a.weight");
            attn("q_a_layernorm.weight", &[q], Wide, "attn_q_a_norm.weight");
            let turned = heads * (self.nope + self.rope);
            attn("q_b_proj.weight", &[turned, q], Matrix, "attn_q_b.weight");
            attn(
                "kv_a_proj_with_mqa.weight",
                &[kv + self.rope, e],
                Matrix,
                "attn_kv_a_mqa.weight",
            );
            attn(
                "kv_a_layernorm.weight",
                &[kv],
                Wide,
                "attn_kv_a_norm.weight",
            );
            let fused = heads * (self.nope + self.v_head);
            attn(
                "kv_b_proj.weight",
                &[fused, kv],
                KeyValue(heads),
                "attn_k_b.weight",
            );
            let values = heads * self.v_head;
            attn(
                "linear_gate.weight",
                &[values, e],
                Matrix,
                "attn_gate.weight",
            );
            attn("o_proj.weight", &[e, values], Matrix, "attn_output.weight");
            attn("learnable_sink_param", &[heads], Wide, "attn_sinks.weight");
            if sparse {
                let (n, d) = (self.index_heads, self.index_dim);
                let mut index = |name: &str, shape: &[usize], how: How, stem: &str| {
                    let from = format!("compressed_indexer.{name}");
                    attn(&from, shape, how, &format!("indexer{stem}.weight"));
                };
                index("query_projection.weight", &[n * d, q], Matrix, ".attn_q_b");
                index("token_key_projection.weight", &[d, e], Matrix, ".attn_k");
                index("token_key_norm.weight", &[d], Wide, ".k_norm");
                index("head_weight_projection.weight", &[n, e], Wide, ".proj");
                index("intra_group_ape", &[self.pool, d], Wide, "_compressor_ape");
                index("key_norm.weight", &[d], Wide, "_compressor_norm");
                index(
                    "key_gate_projection.weight",
                    &[d, d],
                    Wide,
                    "_compressor_gate",
                );
                index(
                    "key_value_projection.weight",
                    &[d, d],
                    Wide,
                    "_compressor_value",
                );
            }

            let mut mlp = |name: &str, shape: &[usize], how: How, stem: &str| {
                layer(&format!("mlp.{name}"), shape, how, stem);
            };
            if b < self.dense_lead {
                let ff = self.dense_ff;
                mlp("gate_proj.weight", &[ff, e], Matrix, "ffn_gate.weight");
                mlp("up_proj.weight", &[ff, e], Matrix, "ffn_up.weight");
                mlp("down_proj.weight", &[e, ff], Matrix, "ffn_down.weight");
            } else {
                let (n, lat) = (self.experts, self.latent);
                mlp("gate.weight", &[n, e], Wide, "ffn_gate_inp.weight");
                mlp(
                    "gate.e_score_correction_bias",
                    &[n],
                    Wide,
                    "exp_probs_b.bias",
                );
                mlp(
                    "routed_expert_down_proj.weight",
                    &[lat, e],
                    Matrix,
                    "ffn_routed_down.weight",
                );
                mlp(
                    "routed_expert_up_proj.weight",
                    &[e, lat],
                    Matrix,
                    "ffn_routed_up.weight",
                );
                let ff = self.shared_ff;
                mlp(
                    "shared_experts.gate_proj.weight",
                    &[ff, e],
                    Matrix,
                    "ffn_gate_shexp.weight",
                );
                mlp(
                    "shared_experts.up_proj.weight",
                    &[ff, e],
                    Matrix,
                    "ffn_up_shexp.weight",
                );
                mlp(
                    "shared_experts.down_proj.weight",
                    &[e, ff],
                    Matrix,
                    "ffn_down_shexp.weight",
                );
                let ff = self.expert_ff;
                mlp(
                    "experts.gate_up_proj",
                    &[n, 2 * ff, lat],
                    GateUp,
                    "ffn_gate_exps.weight",
                );
                mlp(
                    "experts.down_proj",
                    &[n, lat, ff],
                    Matrix,
                    "ffn_down_exps.weight",
                );
            }

            let Some(site) = self.sites.iter().find(|s| s.layer == b) else {
                continue;
            };
            let (buckets, row) = (site.sizes.len(), self.row);
            // The rows a position's buckets give, side by side.
            let looked = buckets * row;
            let of = |rest: &str| format!("engram_layer.{rest}");
            let projections = |part: &str| {
                (0..SITE_KEYS)
                    .map(|i| of(&format!("key_projs.{i}.{part}")))
                    .chain([of(&format!("value_proj.{part}"))])
                    .collect::<Vec<_>>()
            };
            stack(
                projections("weight"),
                &[e, looked],
                JoinedRows,
                "engram_kv.weight",
            );
            stack(projections("bias"), &[e], JoinedWide, "engram_kv_b.weight");
            let gates = (0..SITE_KEYS)
                .flat_map(|i| ["norm_key", "norm_query"].map(|n| of(&format!("{n}.{i}.weight"))))
                .collect();
            stack(gates, &[e], Products, "engram_gate.weight");
            let scales = (0..hc)
                .map(|i| of(&format!("unified_per_hc_scales.{i}")))
                .collect();
            stack(scales, &[e], JoinedWide, "engram_hc_scale.weight");
            let norms = (0..buckets)
                .map(|i| of(&format!("lookup_per_head_norms.{i}.weight")))
                .collect();
            stack(norms, &[row], JoinedWide, "engram_lookup_norm.weight");
            stack(
                vec![of("unified_pre_gamma")],
                &[e],
                Wide,
                "engram_pre_gamma.weight",
            );
        }
        // What the checkpoint stores F32.
        for entry in &mut out {
            let name = entry.sources[0].as_str();
            let index = name.contains(".compressed_indexer.")
                && !name.contains(".token_key_")
                && !name.contains("query_projection")
                && !name.contains("head_weight_projection");
            if index
                || name.contains(".hc_")
                || name.ends_with(".learnable_sink_param")
                || name.ends_with(".e_score_correction_bias")
            {
                entry.dtype = Dtype::F32;
            }
        }
        out
    }
}

/// Why the map skips the folder tensor `name`; `None` for a name it reads.
fn skip_reason(name: &str) -> Option<&'static str> {
    if name.starts_with("vit.") {
        Some("the vision tower: this map makes the text model alone")
    } else if name.starts_with("model.dfly_layers.") {
        Some("the block-parallel draft: this map makes the text model alone")
    } else if name.ends_with(SITE_ROWS) {
        Some("a site's n-gram rows: a GGUF set holds them as a shard of its own")
    } else if name.ends_with(SITE_TOKENS) {
        Some("the hash's token table: the header's engram.token_map")
    } else {
        None
    }
}

impl FolderMap for Checkpoint {
    type Step = Step;

    const MODEL_TYPES: &'static [&'static str] = &["hy_v4_flash"];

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
                "is a tensor no layer of this config holds: layer_types, first_k_dense_replace, \
                 num_hidden_layers and engram_layer_ids say which layers hold which",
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
        folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error> {
        let mut one: Option<Vec<i32>> = None;
        for site in &self.sites {
            let name = format!("model.layers.{}.{SITE_TOKENS}", site.layer);
            let raw = folder.raw(&name)?;
            if raw.dtype != Dtype::I32 {
                return Err(refuse(&name, format!("is {:?}, not I32", raw.dtype)));
            }
            let ids = raw.bytes.as_chunks::<4>().0;
            let ids: Vec<i32> = ids.iter().map(|b| i32::from_le_bytes(*b)).collect();
            match &one {
                Some(first) if *first != ids => {
                    return Err(refuse(&name, "is not the first site's token table"));
                }
                Some(_) => {}
                None => one = Some(ids),
            }
        }
        let mut keys = trunk::header(ARCH, &self.keys);
        keys.extend(self.hash_keys(&one.unwrap_or_default())?);
        Ok(keys)
    }

    fn vocab(&self) -> &VocabSpec {
        &self.vocab
    }

    fn stored(&self) -> Option<Stored> {
        let tensors = self
            .table()
            .into_iter()
            .flat_map(|e| {
                let (dtype, shape) = (e.dtype, e.shape);
                e.sources
                    .into_iter()
                    .map(move |name| (name, dtype, shape.clone()))
            })
            .collect();
        Some(Stored {
            tensors,
            skips: skip_reason,
        })
    }
}
