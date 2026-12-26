//! Which type each tensor gets: llama-quantize's `llama_tensor_get_type` (`src/llama-quant.cpp`) for the
//! file types `k31-quant.sh` runs and the architectures [`ARCHS`] names, step for step, with its running
//! counters.
//!
//! Only the branches those reach are ported; a file type, an architecture or a result type outside them is refused
//! by name, never typed some other way. The counters (`i_attention_wv`, `i_ffn_down`, …) move only when the
//! standard logic runs for a tensor, so a tensor a rule or `--output-tensor-type` types leaves them where they were,
//! as in ggml's driver; the order the caller passes the tensors in is therefore part of the result.

use crate::rules::Rules;
use crate::source::Source;
use crate::{Error, Result};
use gguf::quant::GgmlType;

/// The architectures the type logic is ported for, each under the lines of `llama-quant.cpp`
/// that show the ported branches are the whole logic for a set of it: none of the branches keyed
/// to an architecture (`tensor_allows_quantization`'s rows at `:337-410`,
/// `llama_tensor_get_type_impl`'s at `:534-573`, FALCON's at `:574,705-740`) applies to a set of
/// the row beyond what the port already carries (ernie5_5's in [`ARCH_KEPT`], deepseek41's among
/// the arch-free exclusions, kimi-k3's, exaone-moe's and qwen4exp's in none), and a tensor that
/// reaches a branch the port does not (an `n_expert` below four's head-count ratio under an IQ
/// type, the first eighth of `ffn_down` under one) is refused by name.
pub const ARCHS: &[(&str, &str)] = &[
    (
        "kimi-k3",
        "the KIMI_K31 exclusions (`llama-quant.cpp:375-380`) name the indexer tensors the \
         pipeline drops at prepare (`tools/ref/k31-quant.sh`), and a prepared set holds no tensor \
         the GLM5_NEXT rows (`:382-400`, `:534-551`) name",
    ),
    (
        "exaone-moe",
        "no branch of `llama-quant.cpp` names it, and none needs one: `exp_probs_b.bias` fails \
         the `weight` ending, the `nextn` and `*_norm` tensors the norm rule, the next-token \
         block (`blk.<layers>.`) is a block like any other, and its `nextn.eh_proj` takes the \
         standard logic — the Q8_0 floor of it is glm5-next's alone (`:534-551`)",
    ),
    (
        "deepseek41",
        "the only lines of the DeepSeek-V4 merge's `llama-quant.cpp` that name it are \
         `tensor_allows_quantization`'s exclusions by tensor name (`ffn_gate_tid2eid.weight`, \
         `engram_q.weight`, `engram_k.weight`, `:308-318`), which `allows_quantization` carries \
         beside the folded `engram_gate.weight`; no branch of `llama_tensor_get_type_impl` is \
         keyed to it, and the grouped `attn_output_a` takes the standard logic (its name is not \
         the `attn_output.weight` category)",
    ),
    (
        "ernie5_5",
        "the only lines of `llama-quant.cpp` that name it are the ERNIE 5.5 conversion's block of \
         `tensor_allows_quantization` (its pull request's hunk, after the KIMI_K31 exclusions): \
         the mHC mixers, the VHA head mix, the compressor's position table and the indexer stay \
         as converted. No branch of `llama_tensor_get_type_impl` is keyed to it, and its \
         projections take the standard logic",
    ),
    (
        "qwen4exp",
        "the tree the port's lines are from (llama.cpp 7bcbc04, 2026-11-11) names the architecture \
         in `llama-arch.h:53` and no line of `llama-quant.cpp` keys to it: the rows keyed to an \
         architecture are other architectures' alone, so a set of it takes the arch-free checks \
         and the standard logic. `attn_qkv_gate` is attn_v-like (the attn_v branch types it; the \
         ATTENTION_QKV row after `attn_output`'s, `:758-764`, never runs: every file type takes \
         the category in an arm before it), `hc_ffn_down_inject` and `hc_ffn_up` are `ffn_down` \
         and `ffn_up` by the substring rule, as the expert stacks and the shared expert are, and \
         `ssm_out`, `ssm_beta_alpha`, `hc_attn_*`, `output_hc_*`, `nextn.*` and the PLE key and \
         value are OTHER, the file type's type. A tensor the file holds in a type the file type \
         would move (IQ4_NL embeddings, BF16, the expert stacks) stays only behind a rule naming \
         that type",
    ),
    (
        "ergo",
        "no branch of `llama-quant.cpp` names it, and none needs one: `exp_probs_b.bias` fails \
         the `weight` ending, every `*_norm.weight` the norm rule, `ffn_gate_inp.weight` the \
         gate rule, and `attn_resid_scale.weight` and `ffn_resid_scale.weight` are \
         one-dimensional, which it never quantizes; the rest takes the standard logic, the routed \
         stacks included, which a rule keeps MXFP4 (`ffn_(up|down)_exps\\.weight$=mxfp4`)",
    ),
    (
        "glm_loop",
        "llama.cpp has no word for it, so no branch of `llama-quant.cpp` names it: \
         `exp_probs_b.bias` and `indexer.k_norm.bias` fail the `weight` ending, every norm the \
         norm rule, `ffn_gate_inp.weight` the gate rule and the damp gates are one row, which it \
         never quantizes; the latent attention's projections, the indexer's and \
         `nextn.eh_proj` are OTHER, the file type's type, and the rest takes the standard logic. \
         `attn_k_b`, whose rows hold no whole super-block, and `attn_v_b` have rows of \
         [`ARCH_TYPED`]",
    ),
    (
        "hy_v4_flash",
        "no branch of `llama_tensor_get_type_impl` is keyed to it. The rows of [`ARCH_KEPT`] keep the \
         hyper-connection mixes, the engram site's bias and scales, the n-gram table and the pooled \
         compressor as converted (its gate is in the arch-free list), `exp_probs_b.bias` and \
         `attn_sinks.weight` fail the `weight` ending or the two dimensions, and the rest takes the \
         standard logic: `attn_gate` is its own category and, with the latent attention's projections, the indexer's, the latent pair and \
         `engram_kv`, takes the file type's type. `attn_k_b`, whose rows hold no whole super-block, and \
         `attn_v_b` have rows of [`ARCH_TYPED`]",
    ),
    (
        "bailingmoe3",
        "the Ling 3.3 tree's `llama-quant.cpp` (XylolabsInc/llama.cpp 360f850) names it in one line, \
         `:392-394`: no tensor whose name holds `indexer` is quantized, which is the row of \
         [`ARCH_KEPT`]. No branch of `llama_tensor_get_type_impl` is keyed to it: `ssm_a`, \
         `ssm_dt.bias` and `exp_probs_b.bias` fail the `weight` ending, every norm the norm rule, \
         `ssm_conv1d_*` and `ffn_gate_inp.weight` rules of their own; the full-rank `ssm_f_a` and \
         `ssm_g_a`, `ssm_beta` and the latents are OTHER, the file type's type, and the rest takes \
         the standard logic. `attn_k_b`, whose rows hold no whole super-block, and `attn_v_b` have \
         rows of [`ARCH_TYPED`]",
    ),
    (
        "dflash",
        "a block draft of routed experts (Ling 3.3's: the word is every block draft's, and one with no \
         `expert_count` is refused by that key). No branch of `llama-quant.cpp` names it, and none needs \
         one: every norm fails by the norm rule, `ffn_gate_inp.weight` by the gate rule, \
         `exp_probs_b.bias` and `conf_proj.bias` by the `weight` ending, and `conf_proj.weight` is one row, \
         which it never quantizes. Its matrices are read as Q8_0 rows alone, whatever the file type, and \
         have rows of [`ARCH_TYPED`]; the expert stacks take the standard logic; the Markov tables stay as \
         converted ([`ARCH_KEPT`])",
    ),
];

/// The tensors of one architecture whose type does not follow the file type, by their name's ending, the
/// type they take where no rule types them, and the others a rule may name; a rule that names any other
/// type is refused by name.
///
/// `attn_k_b`'s rows hold no whole 256-value super-block: llama-quantize falls back there to a type of
/// 32-value blocks this port does not write (Q4_0, Q5_0), and Q8_0 is the one such type it does.
/// `attn_v_b`'s rows hold two. The hy_v4_flash body reads both matrices as Q8_0 planes alone; the glm_loop
/// body also reads `attn_v_b` as a stack of the heads in the super-block types of [`HEAD_STACK`].
const ARCH_TYPED: &[(&str, &str, GgmlType, &[GgmlType])] = &[
    ("glm_loop", ".attn_k_b.weight", GgmlType::Q8_0, &[]),
    ("glm_loop", ".attn_v_b.weight", GgmlType::Q8_0, HEAD_STACK),
    ("hy_v4_flash", ".attn_k_b.weight", GgmlType::Q8_0, &[]),
    ("hy_v4_flash", ".attn_v_b.weight", GgmlType::Q8_0, &[]),
    ("bailingmoe3", ".attn_k_b.weight", GgmlType::Q8_0, &[]),
    ("bailingmoe3", ".attn_v_b.weight", GgmlType::Q8_0, KQUANTS),
    ("dflash", ".attn_q_a.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_q_b.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_kv_a_mqa.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_k_b.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_v_b.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_gate.weight", GgmlType::Q8_0, &[]),
    ("dflash", ".attn_output.weight", GgmlType::Q8_0, &[]),
    ("dflash", "_shexp.weight", GgmlType::Q8_0, &[]),
    ("dflash", "fc.weight", GgmlType::Q8_0, &[]),
];

/// The K-quants a dense site reads (`gguf::arch::bailingmoe3`).
const KQUANTS: &[GgmlType] = &[GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K];

/// The types this quantizer writes that a body reads a stack of heads in
/// (`placement::kernels::heads::v_b`).
const HEAD_STACK: &[GgmlType] = &[
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ1_S,
    GgmlType::IQ2_XXS,
];

/// What a set of one architecture keeps as converted: `tensor_allows_quantization`'s rows keyed to an architecture,
/// each a fragment a tensor's name holds or a tensor's whole name. A set of an architecture no row names takes the
/// arch-free checks alone.
const ARCH_KEPT: &[(&str, &[Kept])] = &[
    (
        "ernie5_5",
        &[
            // The conversion's rows, in the spelling of the names the ernie55 map writes: the
            // mHC mixers and the head's fold, the head mix (`attn_vha_u`, `attn_vha_v`), the
            // compressor's position table.
            Kept::Fragment("hc_"),
            Kept::Fragment("attn_vha_"),
            Kept::Fragment("attn_compressor_ape"),
            // The indexer's rows, cut to the tensors the checkpoint stores BF16 and F32: its
            // FP8 query projection takes the file type with every dense projection.
            Kept::Fragment("indexer.attn_k."),
            Kept::Fragment("indexer.proj."),
            Kept::Fragment("indexer.k_norm"),
            // The tensors the reader's table holds in their stored type alone (`gguf::arch::ernie55`):
            // the embedding, the head and the two routers BF16, the routed stacks MXFP4; and the
            // compressor's two matrices, BF16 as the folder load keeps them.
            Kept::Whole("token_embd.weight"),
            Kept::Whole("output.weight"),
            Kept::Fragment("ffn_gate_inp_1."),
            Kept::Fragment("ffn_gate_exps."),
            Kept::Fragment("ffn_up_exps."),
            Kept::Fragment("ffn_down_exps."),
            Kept::Fragment("attn_compressor_kv."),
            Kept::Fragment("attn_compressor_gate."),
        ],
    ),
    (
        "hy_v4_flash",
        &[
            // The identity mixes of a layer and of the head, and the engram site's stream scales.
            Kept::Fragment("hc_"),
            // The bias rows of the engram site's projection, which the delta adds.
            Kept::Fragment("engram_kv_b."),
            // The n-gram table, whose stored type its reader decodes row by row on the host.
            Kept::Whole("per_layer_token_embd.weight"),
            // The indexer's head weights and its pooled compressor: rows of 16, 4 and 128 values.
            Kept::Fragment("indexer.proj."),
            Kept::Fragment("indexer_compressor_"),
        ],
    ),
    // The whole indexer, projections and compressor: it picks the rows a layer attends.
    ("bailingmoe3", &[Kept::Fragment("indexer")]),
    // The previous id's table and the correction's, which the draft's loop reads as BF16 pairs.
    ("dflash", &[Kept::Fragment("markov_w")]),
];

/// One row keyed to an architecture: a fragment the tensor's name holds, or the tensor's whole name.
enum Kept {
    Fragment(&'static str),
    Whole(&'static str),
}

/// The file types the logic is ported for (`llama_ftype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ftype {
    Q8_0,
    Q3KM,
    Q4KM,
    Q5KM,
    Q6K,
    Iq2Xxs,
    Iq1S,
}

impl Ftype {
    /// The type `llama-quantize` names `s` (case-insensitive), when it is one this port covers.
    pub fn parse(s: &str) -> Result<Ftype> {
        Ok(match s.to_ascii_uppercase().as_str() {
            "Q8_0" => Ftype::Q8_0,
            "Q3_K_M" => Ftype::Q3KM,
            "Q4_K_M" => Ftype::Q4KM,
            "Q5_K_M" => Ftype::Q5KM,
            "Q6_K" => Ftype::Q6K,
            "IQ2_XXS" => Ftype::Iq2Xxs,
            "IQ1_S" => Ftype::Iq1S,
            o => {
                return Err(Error::Usage(format!(
                    "file type {o}: the quantizer covers Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ2_XXS and IQ1_S; bloomery-quantize --help prints the usage"
                )));
            }
        })
    }

    /// `llama_ftype`'s number: the value `general.file_type` holds.
    #[must_use]
    pub fn id(self) -> u32 {
        match self {
            Ftype::Q8_0 => 7,
            Ftype::Q3KM => 12,
            Ftype::Q4KM => 15,
            Ftype::Q5KM => 17,
            Ftype::Q6K => 18,
            Ftype::Iq2Xxs => 19,
            Ftype::Iq1S => 24,
        }
    }

    /// `llama_ftype_get_default_type`.
    #[must_use]
    pub fn default_type(self) -> GgmlType {
        match self {
            Ftype::Q8_0 => GgmlType::Q8_0,
            Ftype::Q3KM => GgmlType::Q3_K,
            Ftype::Q4KM => GgmlType::Q4_K,
            Ftype::Q5KM => GgmlType::Q5_K,
            Ftype::Q6K => GgmlType::Q6_K,
            Ftype::Iq2Xxs => GgmlType::IQ2_XXS,
            Ftype::Iq1S => GgmlType::IQ1_S,
        }
    }

    /// The IQ file types, whose `n_gqa`/`n_expert` attention rules differ.
    fn is_iq(self) -> bool {
        matches!(self, Ftype::Iq2Xxs | Ftype::Iq1S)
    }
}

/// The type a flag or a rule names: one the port writes, or a source type the port copies (F16,
/// BF16, MXFP4, FP8_B128, IQ4_NL): a tensor that already is in a copied type stays as it is, and
/// one that is not is refused by name ([`Target::of`] has no writer for it). IQ4_NL is how the
/// Qwen4-35B-A3B UD file stores its embeddings: a rule naming it holds them as the file has them.
pub fn parse_type(s: &str) -> Result<GgmlType> {
    Ok(match s.to_ascii_uppercase().as_str() {
        "F32" => GgmlType::F32,
        "Q3_K" => GgmlType::Q3_K,
        "Q4_K" => GgmlType::Q4_K,
        "Q5_K" => GgmlType::Q5_K,
        "Q6_K" => GgmlType::Q6_K,
        "Q8_0" => GgmlType::Q8_0,
        "IQ1_S" => GgmlType::IQ1_S,
        "IQ2_XXS" => GgmlType::IQ2_XXS,
        "IQ3_XXS" => GgmlType::IQ3_XXS,
        "IQ4_NL" => GgmlType::IQ4_NL,
        "F16" => GgmlType::F16,
        "BF16" => GgmlType::BF16,
        "MXFP4" => GgmlType::MXFP4,
        "FP8_B128" => GgmlType::FP8_B128,
        o => {
            return Err(Error::refused(format!(
                "type {o}: the quantizer writes F32, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ2_XXS and IQ3_XXS, and copies F16, BF16, MXFP4, FP8_B128 and IQ4_NL"
            )));
        }
    })
}

/// What the type logic reads of the model: its architecture word (the rows of
/// `tensor_allows_quantization` keyed to one, [`ARCH_KEPT`]), `<arch>.block_count` and
/// `<arch>.expert_count`.
#[derive(Debug, Clone, Copy)]
pub struct Model {
    /// The architecture's row of [`ARCHS`].
    pub arch: &'static str,
    pub n_layer_all: u32,
    pub n_expert: u32,
}

impl Model {
    /// From the first shard's metadata; an architecture no row of [`ARCHS`] names is refused
    /// naming the rows.
    pub fn read(set: &dyn Source) -> Result<Model> {
        let word = set.architecture().unwrap_or("");
        let Some(&(arch, _)) = ARCHS.iter().find(|&&(name, _)| name == word) else {
            let names: Vec<&str> = ARCHS.iter().map(|&(name, _)| name).collect();
            return Err(Error::refused(format!(
                "architecture {word:?}: the type logic is ported for {} only",
                names.join(", ")
            )));
        };
        let get = |suffix: &str| {
            set.arch_get_u64(suffix)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| Error::refused(format!("no {}", set.arch_key(suffix))))
        };
        Ok(Model {
            arch,
            n_layer_all: get("block_count")?,
            n_expert: get("expert_count")?,
        })
    }
}

/// The flags that move the logic.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub ftype: Ftype,
    pub output_tensor_type: Option<GgmlType>,
    pub token_embedding_type: Option<GgmlType>,
}

/// One tensor as the logic reads it.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ty: GgmlType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Output,
    TokenEmbd,
    AttentionQkv,
    AttentionKvB,
    AttentionV,
    AttentionK,
    AttentionQ,
    AttentionOutput,
    FfnUp,
    FfnGate,
    FfnLatent,
    AttentionGate,
    FfnDown,
    Other,
}

/// `tensor_get_category`.
fn category(name: &str) -> Category {
    let has = |s: &str| name.contains(s);
    if name == "output.weight" {
        Category::Output
    } else if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        Category::TokenEmbd
    } else if has("attn_qkv.weight") || has("attn_qkv_gate.weight") {
        Category::AttentionQkv
    } else if has("attn_kv_b.weight") {
        Category::AttentionKvB
    } else if has("attn_v.weight") {
        Category::AttentionV
    } else if has("attn_k.weight") {
        Category::AttentionK
    } else if has("attn_q.weight") {
        Category::AttentionQ
    } else if has("attn_output.weight") {
        Category::AttentionOutput
    } else if has("ffn_up") {
        Category::FfnUp
    } else if has("ffn_gate") {
        Category::FfnGate
    } else if has("ffn_latent") {
        Category::FfnLatent
    } else if has("attn_gate.weight") {
        Category::AttentionGate
    } else if has("ffn_down") {
        Category::FfnDown
    } else {
        Category::Other
    }
}

fn is_attn_v(c: Category) -> bool {
    matches!(
        c,
        Category::AttentionV | Category::AttentionQkv | Category::AttentionKvB
    )
}

/// `tensor_allows_quantization`, as it reads with `quantize_output_tensor` on and no `only_copy`: the
/// arch-free checks every [`ARCHS`] set needs, and the rows keyed to the set's own architecture
/// ([`ARCH_KEPT`]), none of another's.
fn allows_quantization(arch: &str, name: &str, dims: &[u64]) -> bool {
    let n_dims = gguf::ggml_n_dims(dims).len();
    if n_dims < 2 || !name.ends_with("weight") {
        return false;
    }
    let kept = |row: &Kept| match row {
        Kept::Fragment(f) => name.contains(f),
        Kept::Whole(w) => name == *w,
    };
    if ARCH_KEPT
        .iter()
        .filter(|&&(word, _)| word == arch)
        .flat_map(|&(_, rows)| rows.iter())
        .any(kept)
    {
        return false;
    }
    const EXCLUDED: &[&str] = &[
        "_norm.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_tid2eid.weight",
        "engram_gate.weight",
        "engram_q.weight",
        "engram_k.weight",
        "altup",
        "laurel",
        "per_layer_model_proj",
        "ssm_conv1d",
        "shortconv.conv.weight",
        "conv2d_spatial.weight",
        "conv_dw",
        "indexer.k_proj.weight",
        "indexer.q_proj.weight",
        "time_mix_first.weight",
        "time_mix_w0.weight",
        "time_mix_w1.weight",
        "time_mix_w2.weight",
        "time_mix_v0.weight",
        "time_mix_v1.weight",
        "time_mix_v2.weight",
        "time_mix_a0.weight",
        "time_mix_a1.weight",
        "time_mix_a2.weight",
        "time_mix_g1.weight",
        "time_mix_g2.weight",
        "time_mix_decay_w1.weight",
        "time_mix_decay_w2.weight",
        "time_mix_lerp_fused.weight",
        "attn_rel_b.weight",
        ".position_embd",
        "sam.pos_embd",
        "sam.neck.",
        "sam.net_",
        ".rel_pos",
        ".patch_embd",
        ".patch_merger",
        "a.rvq.codebook",
        "mm.a.code_embd",
    ];
    !(EXCLUDED.iter().any(|e| name.contains(e))
        || name.starts_with("a.conv1d.")
        || name.starts_with("a.gen.wav.")
        // the positional-embedding and token-type tensors LLM_TN names for BERT-like architectures
        || name == "position_embd.weight"
        || name == "token_types.weight")
}

/// `use_more_bits`.
fn use_more_bits(i_layer: i64, n_layers: i64) -> bool {
    i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2
}

/// The layer `blk.<n>.` at the start of a name (`sscanf(name, "blk.%d.", …)`).
#[must_use]
pub fn layer_of(name: &str) -> Option<i64> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find(|c: char| !c.is_ascii_digit())?;
    (end > 0 && rest[end..].starts_with('.'))
        .then(|| rest[..end].parse().ok())
        .flatten()
}

struct State {
    n_attention_wv: i64,
    n_ffn_down: i64,
    i_attention_wv: i64,
    i_ffn_down: i64,
    has_tied_embeddings: bool,
}

/// `tensor_type_fallback`: a row that is not a whole number of the target's blocks.
fn fallback(name: &str, ne0: u64, target: GgmlType) -> Result<GgmlType> {
    let blck = target.blck_size().unwrap_or(1);
    if ne0.is_multiple_of(blck) {
        return Ok(target);
    }
    Err(Error::refused(format!(
        "{name}: {ne0} columns are not a whole number of {target:?} blocks of {blck}: llama-quantize falls back to another type there, which this port does not write"
    )))
}

/// `llama_tensor_get_type_impl` for the covered file types.
fn type_impl(
    st: &mut State,
    m: &Model,
    o: &Options,
    t: &TensorRef<'_>,
    mut new_type: GgmlType,
    cat: Category,
) -> Result<GgmlType> {
    let ftype = o.ftype;
    let n_expert = m.n_expert;
    let unported = |what: &str| {
        Err(Error::refused(format!(
            "{}: llama-quantize's type for it under {ftype:?} is {what}, which the quantizer does not write",
            t.name
        )))
    };
    let layer_info = |i_layer: i64, n_layer: i64| -> Result<(i64, i64)> {
        if n_expert > 1 {
            let l = layer_of(t.name).ok_or_else(|| {
                Error::refused(format!("Failed to determine layer for tensor {}", t.name))
            })?;
            if l < 0 || l >= n_layer {
                return Err(Error::refused(format!(
                    "Bad layer {l} for tensor {}. Must be in [0, {n_layer})",
                    t.name
                )));
            }
            Ok((l, n_layer))
        } else {
            Ok((i_layer, n_layer))
        }
    };
    if cat == Category::Output || (st.has_tied_embeddings && cat == Category::TokenEmbd) {
        if let Some(ot) = o.output_tensor_type {
            new_type = ot;
        } else {
            let qk_k = new_type.blck_size().unwrap_or(1);
            if !t.dims[0].is_multiple_of(qk_k) {
                new_type = GgmlType::Q8_0;
            } else if ftype.is_iq() {
                new_type = GgmlType::Q5_K;
            } else if new_type != GgmlType::Q8_0 {
                new_type = GgmlType::Q6_K;
            }
        }
    } else if cat == Category::TokenEmbd {
        if ftype.is_iq() {
            return unported("Q2_K");
        }
    } else if ftype.is_iq() {
        if is_attn_v(cat) {
            if n_expert >= 4 {
                new_type = GgmlType::Q4_K;
            } else {
                return unported("a type chosen by the head counts' ratio");
            }
            st.i_attention_wv += 1;
        } else if n_expert == 8 && cat == Category::AttentionK {
            new_type = GgmlType::Q4_K;
        } else if cat == Category::FfnDown {
            if st.i_ffn_down < st.n_ffn_down / 8 {
                return unported("Q2_K");
            }
            st.i_ffn_down += 1;
        } else if cat == Category::AttentionOutput {
            if n_expert == 8 {
                new_type = GgmlType::Q5_K;
            } else if ftype == Ftype::Iq1S {
                new_type = GgmlType::IQ2_XXS;
            }
        }
    } else if is_attn_v(cat) {
        if ftype == Ftype::Q3KM {
            new_type = if st.i_attention_wv < 2 {
                GgmlType::Q5_K
            } else {
                GgmlType::Q4_K
            };
        } else if matches!(ftype, Ftype::Q4KM | Ftype::Q5KM)
            && use_more_bits(st.i_attention_wv, st.n_attention_wv)
        {
            new_type = GgmlType::Q6_K;
        }
        if n_expert == 8 {
            new_type = GgmlType::Q8_0;
        }
        st.i_attention_wv += 1;
    } else if cat == Category::AttentionK {
        if n_expert == 8 {
            new_type = GgmlType::Q8_0;
        }
    } else if cat == Category::FfnDown {
        let (i_layer, n_layer) = layer_info(st.i_ffn_down, st.n_ffn_down)?;
        if ftype == Ftype::Q3KM {
            // the Falcon row of ggml's Q3_K_M (Q3_K where `use_more_bits` fails) is no row of `ARCHS`
            new_type = if i_layer < n_layer / 16 {
                GgmlType::Q5_K
            } else {
                GgmlType::Q4_K
            };
        } else if matches!(ftype, Ftype::Q4KM | Ftype::Q5KM) && use_more_bits(i_layer, n_layer) {
            new_type = GgmlType::Q6_K;
        }
        st.i_ffn_down += 1;
    } else if cat == Category::AttentionOutput {
        if n_expert == 8 {
            if matches!(ftype, Ftype::Q3KM | Ftype::Q4KM) {
                new_type = GgmlType::Q5_K;
            }
        } else if ftype == Ftype::Q3KM {
            new_type = GgmlType::Q4_K;
        }
    } else if cat == Category::FfnGate || cat == Category::FfnUp {
        layer_info(0, st.n_ffn_down)?;
    }
    Ok(new_type)
}

/// Every tensor's type, in the order given (the order ggml's driver walks them).
pub fn resolve(
    tensors: &[TensorRef<'_>],
    rules: &Rules,
    m: &Model,
    o: &Options,
) -> Result<Vec<GgmlType>> {
    let mut st = State {
        n_attention_wv: 0,
        n_ffn_down: i64::from(m.n_layer_all),
        i_attention_wv: 0,
        i_ffn_down: 0,
        has_tied_embeddings: true,
    };
    for t in tensors {
        let c = category(t.name);
        if is_attn_v(c) {
            st.n_attention_wv += 1;
        }
        if c == Category::Output {
            st.has_tied_embeddings = false;
        }
    }
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        if !allows_quantization(m.arch, t.name, t.dims) {
            out.push(t.ty);
            continue;
        }
        let cat = category(t.name);
        if let (Some(tt), Category::TokenEmbd) = (o.token_embedding_type, cat)
            && t.name != "per_layer_token_embd.weight"
        {
            out.push(tt);
            continue;
        }
        if let (Some(tt), Category::Output) = (o.output_tensor_type, cat) {
            out.push(tt);
            continue;
        }
        let mut new_type = o.ftype.default_type();
        let manual = match rules.type_of(t.name) {
            Some(r) => {
                new_type = parse_type(r)?;
                true
            }
            None => false,
        };
        let typed = ARCH_TYPED
            .iter()
            .find(|&&(arch, end, ..)| arch == m.arch && t.name.ends_with(end));
        if !manual {
            new_type = match typed {
                Some(&(_, _, ty, _)) => ty,
                None => type_impl(&mut st, m, o, t, new_type, cat)?,
            };
        }
        let ty = fallback(t.name, t.dims[0], new_type)?;
        if let Some(&(_, _, own, also)) = typed
            && ty != own
            && !also.contains(&ty)
        {
            let also: String = also.iter().map(|ty| format!(", {ty:?}")).collect();
            return Err(Error::refused(format!(
                "{}: a rule types it {ty:?}, and the body of a {} set reads that matrix in {own:?}{also} \
                 and no other type: a set written with another is refused at its load",
                t.name, m.arch
            )));
        }
        out.push(ty);
    }
    Ok(out)
}
