//! A qwen4exp MTP draft — either its own GGUF (`mtp_of`, shared like Qwen3.8's
//! `mtp-…-shared-Q8_0.gguf` or self-contained like Qwen4's `mtp-Qwen4-35B-A3B-Q8_0.gguf`)
//! or the target GGUF's own tail block (`mtp_in_file`, e.g. `blk.40.*` inside
//! `Qwen4-35B-A3B-UD-Q4_K_XL`) — and a qwen35moe or qwen35 file's own next-token
//! layer (`in_file`). The two families do not share a branch: qwen4exp's layer
//! uses gated hyper-connections, and the qwen35 family's is one plain
//! full-attention layer whose feed-forward block is the trunk's kind (routed
//! experts in a qwen35moe file, dense SwiGLU in a qwen35 one).
//!
//! In a qwen4exp MTP draft, `block_count` is the target's trunk layers plus
//! one, `nextn_predict_layers` is 1, and its layer is `blk.{block_count − 1}`.
//! The card program (`Mtp38`) runs that layer as dense full attention regardless
//! of `full_attention_interval` or `attention.compress_ratios` (leaving any
//! `indexer.*` tensors unread, matching `model-hf`'s folder draft), and borrows
//! the target's resident `token_embd` and `output` even when a self-contained
//! sidecar carries its own copies.

use gguf::{GgmlType, Split, TensorInfo};
use models::headpick::HeadSet;
use models::{
    Arch, DraftSpec, Ffn, Gqa, HcKind, LayerSpec, Mixer, ModelSpec, MtpDraft, MtpHeadNorm,
    MtpInput, MtpSource, OutGate, Residual, Rope, RopeMode,
};

use super::hparams::{
    ATTN_STEMS, EXP_HC_BASE_STEMS, EXP_MOE_STEMS, FfnKind, GDN_MERGED_STEMS, GDN_STEMS,
    HC_MERGED_PAIRS, Hparams, NORM_STEMS, PLE_STEMS, Variant, expert_ff, refuse_unless, sections,
};
use super::place::{PlaceError, PlanInputs};
use super::spec::{arch_of, dense_at, out_gate, routed_at};
use crate::arch::draft::{EMBEDDING, HEAD, borrows, same, same_token_ids};
use crate::arch::names::blk;
use crate::arch::{
    architecture_is, meta_arr, meta_f32, meta_usize, metadata, n_vocab, qwen35moe_variant, spec_u32,
};
use crate::placement::kernels::{self, HeadEntry};
use crate::placement::{ModelTensor, ModelTensors, PlacementError};

/// The layer's own stems: the input's norms and projection and the
/// gated-residual head.
const NEXTN_STEMS: &[&str] = &[
    EH_PROJ,
    ENORM,
    HNORM,
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_up.weight",
];

/// The attention stems a selecting layer reads and a dense one does not: a
/// file may carry them either way.
const INDEXER_STEMS: &[&str] = &[
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
];

/// The description of the MTP layer `draft` carries, read against the
/// target `spec` was read from (`target`, for its token ids and its
/// embedding and output matrices). The keys are compared with the target's
/// before any tensor is looked at.
pub fn mtp_of(
    draft: &Split,
    target: &Split,
    spec: &ModelSpec,
) -> Result<DraftSpec, PlacementError> {
    mtp_read(draft, target, spec, false)
}

/// The description of the in-file MTP layer (`blk.{n_main}.*`) carried inside a
/// `qwen4exp` target GGUF `target`, or `Ok(None)` when `target` carries no
/// next-token layer (no `nextn_predict_layers` or `0`, or no `blk.{n_main}.nextn.eh_proj.weight`).
pub fn mtp_in_file(target: &Split, spec: &ModelSpec) -> Result<Option<DraftSpec>, PlacementError> {
    if spec.arch != Arch::Qwen4Exp {
        return Ok(None);
    }
    let key = target.arch_key("nextn_predict_layers");
    let nextn = match target.value(&key) {
        Some(v) => v.as_u64().ok_or_else(|| PlacementError::Metadata {
            key,
            detail: "expected an integer count of next-token layers".to_string(),
        })?,
        None => 0,
    };
    if nextn == 0 {
        return Ok(None);
    }
    let index = spec.layers.len();
    let eh = format!("blk.{index}.{EH_PROJ}");
    if target.find(&eh).is_none() {
        return Ok(None);
    }
    mtp_read(target, target, spec, true).map(Some)
}

/// Whether `target` carries a next-token layer of its own, one the draft's reader refuses included:
/// what an unset draft asks before it reads the layer, so that a refusal turns the draft off with its
/// reason and does not end the start.
#[must_use]
pub fn has_in_file(target: &Split, spec: &ModelSpec) -> bool {
    !matches!(mtp_in_file(target, spec), Ok(None))
}

/// Whether `draft` and `target` refer to the same GGUF split carrying trunk
/// layers beside `blk.{n_main}.*` (i.e. an in-file `qwen4exp` MTP layer, as
/// opposed to a standalone sidecar or a header-only checkpoint-folder draft).
pub fn is_in_file_split(draft: &Split, target: &Split) -> bool {
    draft.shard_path(0).is_some()
        && draft.shard_path(0) == target.shard_path(0)
        && draft
            .iter_tensors()
            .any(|(_, t)| t.name.starts_with("blk.0."))
}

fn mtp_read(
    draft: &Split,
    target: &Split,
    spec: &ModelSpec,
    in_file: bool,
) -> Result<DraftSpec, PlacementError> {
    let t = Target::of(spec)?;
    if qwen35moe_variant(draft)? != Variant::Qwen4Exp {
        return Err(architecture_is(
            "qwen35moe; an MTP draft file of this family is qwen4exp",
        ));
    }
    let nextn = meta_usize(draft, "nextn_predict_layers")?;
    if nextn != 1 {
        return Err(metadata(
            draft,
            "nextn_predict_layers",
            format!("is {nextn}; one next-token layer is built"),
        ));
    }
    let n_main = spec.layers.len();
    let n_layer = meta_usize(draft, "block_count")?;
    if n_layer != n_main + 1 {
        return Err(metadata(
            draft,
            "block_count",
            format!("is {n_layer}, not the target's {n_main} layers and the next-token one"),
        ));
    }
    let index = n_main;
    let hidden = meta_usize(draft, "embedding_length")?;
    same(draft, "embedding_length", hidden, spec.hidden)?;
    let heads = meta_usize(draft, "attention.head_count")?;
    same(draft, "attention.head_count", heads, t.gqa.heads)?;
    let kv_heads = meta_usize(draft, "attention.head_count_kv")?;
    same(draft, "attention.head_count_kv", kv_heads, t.gqa.kv_heads)?;
    let head_dim = meta_usize(draft, "attention.key_length")?;
    same(draft, "attention.key_length", head_dim, t.gqa.head_dim)?;
    if draft
        .value(&draft.arch_key("attention.value_length"))
        .is_some()
    {
        let v = meta_usize(draft, "attention.value_length")?;
        same(draft, "attention.value_length", v, t.gqa.head_dim)?;
    }
    let moe = spec.layers[0]
        .moe()
        .ok_or_else(|| target_lacks("a routed first layer"))?;
    same(
        draft,
        "expert_count",
        meta_usize(draft, "expert_count")?,
        moe.experts,
    )?;
    same(
        draft,
        "expert_used_count",
        meta_usize(draft, "expert_used_count")?,
        moe.top_k,
    )?;
    same(
        draft,
        "expert_feed_forward_length",
        expert_ff(draft)?,
        moe.expert_ff,
    )?;
    let shared = moe.shared.ok_or_else(|| target_lacks("a shared expert"))?;
    same(
        draft,
        "expert_shared_feed_forward_length",
        meta_usize(draft, "expert_shared_feed_forward_length")?,
        shared.ff,
    )?;
    refuse_unless(draft, "expert_gating_func", |v| v.as_u64() == Some(1))?;
    refuse_unless(draft, "expert_weights_norm", |v| v.as_bool() == Some(true))?;
    refuse_unless(draft, "expert_weights_scale", |v| v.as_f32() == Some(1.0))?;
    let hc = spec.hc.ok_or_else(|| target_lacks("hyper-connections"))?;
    let streams = meta_usize(draft, "hyper_connection.count")?;
    same(draft, "hyper_connection.count", streams, hc.streams)?;
    let rank = hc_rank(spec)?;
    same(
        draft,
        "hyper_connection.low_rank",
        meta_usize(draft, "hyper_connection.low_rank")?,
        rank,
    )?;
    same(draft, "vocab_size", n_vocab(draft)?, spec.vocab)?;
    if !in_file {
        same_token_ids(draft, target)?;
    }
    // Validate the compress_ratios array's presence, length and non-negativity.
    // A positive ratio (e.g. Qwen4-35B-A3B's `compress_ratios[40] == 4`) is
    // admitted: Mtp38 runs the MTP layer with dense full attention and leaves
    // `INDEXER_STEMS` unread (matching `model-hf/src/arch/qwen35moe/folder.rs`).
    ratio(draft, n_layer, n_main)?;
    layer_tensors_at(draft, index, in_file)?;
    let borrows = if in_file {
        models::Borrows {
            embedding: true,
            head: true,
        }
    } else {
        borrows(draft)?
    };
    let (hidden_u, vocab_u) = (u64::from(spec.hidden), u64::from(spec.vocab));
    // The types as well as the shape: `token_embd` admits every embedding form
    // the card runs (`kernels::embed`, matching `PlanInputs::mtp_borrows` and
    // `Mtp38`), `output` admits `output_form`.
    for (name, borrowed, kinds) in [
        (
            EMBEDDING,
            borrows.embedding,
            "Q8_0, BF16 or K-quant/IQ4_NL".to_string(),
        ),
        (HEAD, borrows.head, output_types()),
    ] {
        let (file, whose) = if borrowed {
            (target, "the target's")
        } else {
            (draft, "the draft's")
        };
        let found = file.find(name).map(|(_, t)| t);
        let ok = |t: &TensorInfo| {
            t.dims == [hidden_u, vocab_u]
                && if name == EMBEDDING {
                    crate::placement::kernels::embed(t.ty).is_some()
                } else {
                    output_form(t.ty).is_some()
                }
        };
        if !found.is_some_and(ok) {
            return Err(PlacementError::Tensor {
                name: name.to_string(),
                detail: format!(
                    "is {} in {whose} file; the MTP layer reads a {kinds} [{hidden_u}, {vocab_u}] \
                     matrix",
                    found.map_or("absent".to_string(), |t| format!("{} {:?}", t.ty, t.dims))
                ),
            });
        }
    }
    let blk = |stem: &str| format!("blk.{index}.{stem}");
    let wide = u64::from(streams_u32(streams)?) * hidden_u;
    for (stem, dims) in [
        (EH_PROJ, vec![2 * hidden_u, hidden_u]),
        (ENORM, vec![hidden_u]),
        (HNORM, vec![wide]),
    ] {
        let name = blk(stem);
        let t = tensor(draft, &name)?;
        if t.dims != dims {
            return Err(PlacementError::Tensor {
                name,
                detail: format!(
                    "is {:?}; the input joins the {hidden_u}-value embedding with each of the {wide}-value streams' rows, {dims:?}",
                    t.dims
                ),
            });
        }
    }
    let q = blk("attn_q.weight");
    let rows = tensor(draft, &q)?.dims.get(1).copied();
    let layer = LayerSpec {
        mixer: Mixer::Gqa(Gqa {
            heads: t.gqa.heads,
            kv_heads: t.gqa.kv_heads,
            head_dim: t.gqa.head_dim,
            value_dim: t.gqa.value_dim,
            rope: Rope {
                mode: RopeMode::Imrope {
                    sections: sections(draft)?,
                },
                dims: spec_u32(
                    "rope.dimension_count",
                    meta_usize(draft, "rope.dimension_count")?,
                )?,
                base: meta_f32(draft, "rope.freq_base")?,
                yarn: None,
                factors: false,
            },
            qk_norm: true,
            o_norm: false,
            out_gate: out_gate(q, rows, t.gqa.heads, t.gqa.head_dim)?,
            select: None,
            window: None,
            sinks: false,
            value_scale: None,
        }),
        // The keys matched the target's, and the architecture's router and
        // shared-expert gate are its constants: the target's block.
        ffn: Ffn::Moe(moe.clone()),
        residual: Residual::Hc,
        extras: Vec::new(),
    };
    let index_u32 = spec_u32("block_count", index)?;
    let source = if in_file {
        MtpSource::InFile { layer: index_u32 }
    } else {
        MtpSource::File {
            first_shard: draft
                .shard_path(0)
                .ok_or_else(|| PlacementError::Metadata {
                    key: "split".to_string(),
                    detail: "has no first shard".to_string(),
                })?
                .to_path_buf(),
            bytes: draft.iter_tensors().map(|(_, t)| t.nbytes).sum(),
            borrows,
        }
    };
    Ok(DraftSpec::Mtp(Box::new(MtpDraft {
        source,
        layer,
        index: index_u32,
        hidden: spec.hidden,
        vocab: spec.vocab,
        rms_eps: meta_f32(draft, "attention.layer_norm_rms_epsilon")?,
        hc: Some(hc),
        input: MtpInput::Streams,
        head_norm: MtpHeadNorm::HcHead,
        head_rows: HeadSet::Full,
    })))
}

/// What the draft is compared with: the target's attention geometry.
struct Target<'a> {
    gqa: &'a Gqa,
}

impl<'a> Target<'a> {
    fn of(spec: &'a ModelSpec) -> Result<Target<'a>, PlacementError> {
        if spec.arch != Arch::Qwen4Exp {
            return Err(PlacementError::Metadata {
                key: "target".to_string(),
                detail: format!(
                    "is {}; an MTP draft pairs with a qwen4exp target",
                    spec.arch.name()
                ),
            });
        }
        let gqa = spec
            .layers
            .iter()
            .find_map(|l| match &l.mixer {
                Mixer::Gqa(g) => Some(g),
                _ => None,
            })
            .ok_or_else(|| target_lacks("an attention layer"))?;
        Ok(Target { gqa })
    }
}

/// The error naming what the target lacks for an MTP draft to be read against it.
fn target_lacks(what: &str) -> PlacementError {
    PlacementError::Metadata {
        key: "target".to_string(),
        detail: format!("has no {what}; an MTP draft pairs with a qwen4exp target"),
    }
}

/// The target's hyper-connection rank.
fn hc_rank(spec: &ModelSpec) -> Result<u32, PlacementError> {
    match spec.hc.map(|h| h.kind) {
        Some(HcKind::Gated { rank }) => Ok(rank),
        _ => Err(target_lacks("gated-residual hyper-connections")),
    }
}

fn streams_u32(streams: usize) -> Result<u32, PlacementError> {
    spec_u32("hyper_connection.count", streams)
}

/// The MTP layer's pool from `attention.compress_ratios`, as ik reads it: an
/// array of `n_layer` values gives the layer its own; one of the `n_main`
/// main layers' makes it inherit the last main layer's. Any other length,
/// which ik truncates or reads as all zeros, is refused.
fn ratio(draft: &Split, n_layer: usize, n_main: usize) -> Result<usize, PlacementError> {
    let key = "attention.compress_ratios";
    let items = meta_arr(draft, key)?;
    let at = if items.len() == n_layer {
        n_layer - 1
    } else if items.len() == n_main {
        n_main - 1
    } else {
        return Err(metadata(
            draft,
            key,
            format!(
                "has {} values; the file covers its {n_layer} layers or the {n_main} main ones",
                items.len()
            ),
        ));
    };
    items[at]
        .as_unsigned()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| metadata(draft, key, format!("has no count at {at}")))
}

/// The draft's tensor `name`.
fn tensor<'a>(draft: &'a Split, name: &str) -> Result<&'a TensorInfo, PlacementError> {
    draft
        .find(name)
        .map(|(_, t)| t)
        .ok_or_else(|| PlacementError::Tensor {
            name: name.to_string(),
            detail: "is not in the draft file".to_string(),
        })
}

/// The draft carries the layer's tensors on `blk.{index}` and nothing else
/// (besides `token_embd` and `output` in a standalone file, or trunk tensors
/// outside `blk.{index}.` when `in_file` is true): no PLE tensor, no GDN or
/// block-norm stem, no stray tensor on `blk.{index}`.
fn layer_tensors_at(draft: &Split, index: usize, in_file: bool) -> Result<(), PlacementError> {
    let own = |stem: &&str| format!("blk.{index}.{stem}");
    let prefix = format!("blk.{index}.");
    let names: Vec<&str> = draft
        .iter_tensors()
        .map(|(_, t)| t.name.as_str())
        .filter(|n| !in_file || n.starts_with(&prefix))
        .collect();
    let mut required: Vec<String> = ATTN_STEMS
        .iter()
        .filter(|s| !INDEXER_STEMS.contains(s))
        .chain(EXP_HC_BASE_STEMS)
        .chain(EXP_MOE_STEMS)
        .chain(NEXTN_STEMS)
        .map(own)
        .collect();
    for &(merged, (a, b)) in HC_MERGED_PAIRS {
        let nm = own(&merged);
        if names.contains(&nm.as_str()) {
            required.push(nm);
        } else {
            required.push(own(&a));
            required.push(own(&b));
        }
    }
    let allowed: Vec<String> = INDEXER_STEMS.iter().map(own).collect();
    let ple: Vec<String> = PLE_STEMS
        .iter()
        .map(own)
        .chain(["per_layer_token_embd.weight".to_string()])
        .collect();
    if let Some(name) = names.iter().find(|n| ple.iter().any(|p| p == *n)) {
        return Err(PlacementError::Tensor {
            name: (*name).to_string(),
            detail: "is a PLE tensor; the MTP layer carries no PLE site".to_string(),
        });
    }
    let missing: Vec<&String> = required
        .iter()
        .filter(|r| !names.contains(&r.as_str()))
        .collect();
    if let Some(name) = missing.first() {
        return Err(PlacementError::Tensor {
            name: (*name).clone(),
            detail: format!(
                "is not in the draft file ({} tensor(s) the MTP layer needs are missing: {})",
                missing.len(),
                missing
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
    }
    let other: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| {
            !required.iter().any(|r| r == n)
                && !allowed.iter().any(|a| a == n)
                && *n != EMBEDDING
                && *n != HEAD
                && !gguf::scaled_weight(draft, n).is_some_and(|weight| required.contains(&weight))
        })
        .collect();
    if let Some(name) = other.first() {
        let kind = if GDN_STEMS
            .iter()
            .chain(GDN_MERGED_STEMS)
            .chain(NORM_STEMS)
            .any(|s| own(s) == *name)
        {
            "a GDN or block-norm stem, and the MTP layer is attention under hyper-connections"
        } else {
            "not the MTP layer's"
        };
        return Err(PlacementError::Tensor {
            name: (*name).to_string(),
            detail: format!(
                "is in the draft file and is {kind} ({} such: {})",
                other.len(),
                other.join(", ")
            ),
        });
    }
    Ok(())
}

/// Whether the qwen4exp set whose first shard is `target` can run its draft
/// file ([`crate::arch::draft::draft_usable`]'s qwen4exp rule): the plan's
/// own rule for the matrices the draft borrows
/// ([`PlanInputs::mtp_borrows`]). The draft is one shared file, so a set that
/// names the checkpoint it is made from is a table error, refused.
pub fn target_usable(target: &Split, checkpoint: Option<&str>) -> Result<(), PlaceError> {
    if let Some(c) = checkpoint {
        return Err(PlacementError::Metadata {
            key: "general.name".to_string(),
            detail: format!("is named {c:?} for a qwen4exp draft, which is one shared file"),
        }
        .into());
    }
    PlanInputs::describe(target)?.mtp_borrows()
}

/// The borrowed `output.weight`'s form, as [`mtp_of`] admitted it: Q8_0
/// planes, the Q6_K rows the card head's quantizer feeds
/// (`bloomery_gpu::q6k_ids`), BF16 words (a target the load keeps in
/// them, `ModelTensors::bf16_words`), which read the f32 rows as Q8_0 does, or
/// any other type of the head table, which the dense matmul of its type
/// (`bloomery_gpu::site::kgemv`) reads over the same quantized rows as Q6_K's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BorrowedHead {
    Q8_0,
    Q6K,
    Bf16,
    Site(GgmlType),
}

impl BorrowedHead {
    /// Whether a launch of the draft's head reads the rows a list names
    /// (`HeadSet::List`) out of a matrix of this form ([`kernels::head_rows`]);
    /// one that does not reads it whole.
    #[must_use]
    pub fn reads_rows(self) -> bool {
        match self {
            BorrowedHead::Q8_0 | BorrowedHead::Q6K | BorrowedHead::Bf16 => true,
            BorrowedHead::Site(ty) => kernels::head_rows(ty),
        }
    }
}

/// The head [`mtp_of`] admitted for the `target`'s `output.weight`: the form
/// its card program launches. [`mtp_of`] refused every other type and shape,
/// so a tensor of one here is refused by name — the admission and this
/// reading stay one contract.
pub fn head_kind(target: &Split, hidden: u32, vocab: u32) -> Result<BorrowedHead, PlacementError> {
    let found = target
        .find(HEAD)
        .map(|(_, t)| t)
        .ok_or_else(|| PlacementError::Tensor {
            name: HEAD.to_string(),
            detail: format!(
                "is absent in the target file; the MTP layer reads a {} [{hidden}, {vocab}] matrix",
                output_types()
            ),
        })?;
    match output_form(found.ty) {
        Some(kind) if found.dims == [u64::from(hidden), u64::from(vocab)] => Ok(kind),
        _ => Err(PlacementError::Tensor {
            name: HEAD.to_string(),
            detail: format!(
                "is {} {:?} in the target file; the MTP layer reads a {} [{hidden}, {vocab}] matrix",
                found.ty,
                found.dims,
                output_types()
            ),
        }),
    }
}

/// The form the draft's borrowed head reads an `output` matrix of: every type
/// the kernel table's head entry reads (`kernels::head`), a type with no launch
/// of the draft's own through the dense matmul of its type (`kernels::dense`).
/// `None` for a type neither reads. The one owner of that list, matched by
/// [`head_kind`] and asked by
/// [`PlanInputs::mtp_borrows`](super::place::PlanInputs::mtp_borrows), so
/// the borrow check and the reader admit the same types.
#[must_use]
pub fn output_form(ty: GgmlType) -> Option<BorrowedHead> {
    match kernels::head(ty)? {
        HeadEntry::Q8_0 => Some(BorrowedHead::Q8_0),
        HeadEntry::Q6k => Some(BorrowedHead::Q6K),
        HeadEntry::Bf16 => Some(BorrowedHead::Bf16),
        _ => kernels::dense(ty).map(|_| BorrowedHead::Site(ty)),
    }
}

/// The types [`output_form`] names, for a refusal's text: `q4_K, q5_K or q8_0`.
#[must_use]
pub fn output_types() -> String {
    let names: Vec<String> = gguf::qtype::QROWS
        .iter()
        .filter(|r| output_form(r.ty).is_some())
        .map(|r| r.ty.to_string())
        .collect();
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => names.concat(),
    }
}

/// The join `nextn.eh_proj` reads: the embedding's half, then the head's row
/// (`2 × hidden` values). [`MtpInput::HeadRow`] states that order and has no
/// field for it.
pub const EH_JOIN: [&str; 2] = ["e", "h"];

/// The input join's projection, after `blk.{index}.`: `[e | h]` to one stream.
pub const EH_PROJ: &str = "nextn.eh_proj.weight";
/// The gain norming the embedding half of the join.
pub const ENORM: &str = "nextn.enorm.weight";
/// The gain norming the head-row half of the join.
pub const HNORM: &str = "nextn.hnorm.weight";
/// The gain norming the layer's output before the borrowed head, and the row
/// the next step reads as its `h`.
pub const SHARED_HEAD_NORM: &str = "nextn.shared_head_norm.weight";

/// The stems every shaped qwen35moe or qwen35 next-token layer carries before
/// its feed-forward block: the attention, the pre-feed-forward norm. No
/// hyper-connection head: the layer is one plain stream.
const ATTN_DRAFT_STEMS: &[&str] = &[
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "post_attention_norm.weight",
];

/// The routed feed-forward stems of a qwen35moe next-token layer.
const ROUTED_DRAFT_STEMS: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

/// The dense feed-forward stems of a qwen35 next-token layer.
const DENSE_DRAFT_STEMS: &[&str] = &["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];

/// The layer's own stems: the join's projection, its two norms and the head's.
const OWN_DRAFT_STEMS: &[&str] = &[EH_PROJ, ENORM, HNORM, SHARED_HEAD_NORM];

/// The stems a shaped next-token layer of `variant` carries, in the order a
/// missing one is reported: the attention block, the variant's feed-forward
/// kind ([`Variant::ffn`]), then the layer's own.
pub(super) fn draft_stems(variant: Variant) -> impl Iterator<Item = &'static str> {
    let ffn = match variant.ffn() {
        Some(FfnKind::Dense) => DENSE_DRAFT_STEMS,
        Some(FfnKind::Routed) | None => ROUTED_DRAFT_STEMS,
    };
    ATTN_DRAFT_STEMS
        .iter()
        .chain(ffn)
        .chain(OWN_DRAFT_STEMS)
        .copied()
}

/// Card bytes of the draft's step scratch and the allocator's rounding of the layer's tensors,
/// the most a load holds past [`weight_bytes`] and the K/V of the layer ([`Mtp35::scratch_bytes`]
/// of the gpu crate): `gate-gpu-qwen35moe-mtp` (d) holds it above the engine's own figure.
// PIN(2026-11-16): the 27B's step scratch measured 49,613,152 B (the 35B's 18,358,956 B) plus
// the layer's 15 buffers at a 2 MiB granule each at most, 81,070,432 B, rounded up to 80 MiB.
pub const STEP_BYTES: u64 = 80 << 20;

/// Card bytes of the weights the next-token layer at block `index` holds: each tensor of the
/// block as the file stores it, a bf16 one widened to the f32 the card decodes it to. The
/// target's embedding and head carry no layer index and are not here (the draft reads them in
/// place).
#[must_use]
pub fn weight_bytes(tensors: &[ModelTensor], index: usize) -> u64 {
    tensors
        .iter()
        .filter(|t| t.layer == Some(index))
        .map(|t| {
            if t.ty == GgmlType::BF16 {
                4 * t.dims.iter().product::<u64>()
            } else {
                t.file_bytes
            }
        })
        .sum()
}

/// Matrices the layer borrows from the target. A file that carries its own
/// is refused; the role table does not name them either.
const OWN_MATRICES: &[&str] = &["nextn.embed_tokens.weight", "nextn.shared_head_head.weight"];

/// What a qwen35moe file's own next-token layer is ([`in_file`]).
#[derive(Debug)]
pub enum InFile {
    /// One shaped draft at `n_trunk`. Boxed: the layer description is many
    /// times the other variants.
    Draft(Box<MtpDraft>),
    /// The key is absent, or the blocks past the trunk are trunk layers.
    Absent,
    /// The key is set and the tail block holds no tensor. `reason` is the
    /// line [`crate::arch::nextn_layers`] records.
    Stripped {
        /// The defaults line, naming the block.
        reason: String,
    },
    /// The key is 1 and every tail tensor is a one-element vector: the
    /// role table's stub, not a draft's shapes.
    Unshaped,
    /// A qwen35 file's tail has the attention block and the join and none of
    /// the three dense feed-forward tensors: the layer ik_llama.cpp builds
    /// without a feed-forward block (`src/graphs/build_qwen35.cpp`: the FFN is
    /// optional, the 9B's and 4B's has none). This reader builds the layer
    /// with one, so the file has no draft here; its plain load is unchanged.
    Ffnless,
}

/// The qwen35moe or qwen35 file's own next-token layer, or why it is not a
/// draft. A file that carries `nextn.embed_tokens` or `nextn.shared_head_head`
/// is refused here, by those names.
pub fn in_file(split: &Split) -> Result<InFile, PlacementError> {
    refuse_own(split)?;
    let hp = Hparams::read(split)?;
    if hp.variant == Variant::Qwen4Exp {
        return Err(architecture_is(&format!(
            "{:?}; an in-file next-token draft of this family is qwen35moe or qwen35",
            hp.variant
        )));
    }
    let tensors = super::roles::classify(split, &hp)?;
    Ok(match describe(&hp, &tensors)? {
        Some(draft) => InFile::Draft(Box::new(draft)),
        None => no_draft(&hp, &tensors)?,
    })
}

/// The draft `hp` and `tensors` describe, when they are a shaped qwen35moe or
/// qwen35 next-token layer. `None` when the file has no such layer: another
/// variant, no key, a stripped tail, a one-element stub, or a qwen35 tail with
/// no feed-forward tensor ([`InFile::Ffnless`]). A shaped tail that is not
/// this layer is an error naming the key or the tensor.
pub(crate) fn describe(
    hp: &Hparams,
    tensors: &ModelTensors,
) -> Result<Option<MtpDraft>, PlacementError> {
    if hp.variant == Variant::Qwen4Exp {
        return Ok(None);
    }
    let past = hp
        .n_layer
        .checked_sub(hp.n_trunk)
        .ok_or_else(|| PlacementError::Metadata {
            key: "block_count".to_string(),
            detail: format!("is {}, under the trunk {}", hp.n_layer, hp.n_trunk),
        })?;
    if past == 0 {
        return Ok(None);
    }
    if past != 1 {
        return Err(PlacementError::Metadata {
            key: format!("{}.nextn_predict_layers", arch_of(hp.variant).name()),
            detail: format!("is {past}; one next-token layer is built"),
        });
    }
    let index = hp.n_trunk;
    let tail = tail_of(tensors, index);
    if let Some(name) = tail.iter().map(|t| t.name.as_str()).find(|n| gdn_name(n)) {
        return Err(PlacementError::Tensor {
            name: name.to_string(),
            detail: "is a gated-delta stem on the next-token layer, which is full attention"
                .to_string(),
        });
    }
    if let Some(name) = tail.iter().map(|t| t.name.as_str()).find(|n| own_name(n)) {
        return Err(own_error(name, &[name]));
    }
    if tail.is_empty() || tail.iter().all(|t| t.dims == [1]) || ffnless(hp, &tail) {
        return Ok(None);
    }
    Ok(Some(shaped(hp, tensors, index)?))
}

/// The tensors of layer `index`.
fn tail_of(tensors: &ModelTensors, index: usize) -> Vec<&ModelTensor> {
    tensors
        .tensors
        .iter()
        .filter(|t| t.layer == Some(index))
        .collect()
}

/// A dense file's `tail` holds none of the dense feed-forward stems: the
/// attention block and the join alone ([`InFile::Ffnless`]). One or two of the
/// three is a partial block, which [`shaped`] names.
fn ffnless(hp: &Hparams, tail: &[&ModelTensor]) -> bool {
    hp.variant.ffn() == Some(FfnKind::Dense)
        && !tail.iter().any(|t| {
            DENSE_DRAFT_STEMS
                .iter()
                .any(|stem| t.name.ends_with(&format!(".{stem}")))
        })
}

/// `split` carries a matrix the next-token layer borrows from the target.
fn refuse_own(split: &Split) -> Result<(), PlacementError> {
    let found: Vec<&str> = split
        .iter_tensors()
        .map(|(_, t)| t.name.as_str())
        .filter(|n| own_name(n))
        .collect();
    match found.first() {
        Some(name) => Err(own_error(name, &found)),
        None => Ok(()),
    }
}

fn own_name(name: &str) -> bool {
    OWN_MATRICES.iter().any(|s| name.ends_with(s))
}

fn own_error(name: &str, found: &[&str]) -> PlacementError {
    PlacementError::Tensor {
        name: name.to_string(),
        detail: format!(
            "is in the file; the next-token layer borrows token_embd.weight and output.weight \
             ({}: {})",
            found.len(),
            found.join(", ")
        ),
    }
}

fn gdn_name(name: &str) -> bool {
    let Some(stem) = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, s)| s)
    else {
        return false;
    };
    stem.starts_with("ssm_") || GDN_STEMS.contains(&stem)
}

fn no_draft(hp: &Hparams, tensors: &ModelTensors) -> Result<InFile, PlacementError> {
    if hp.n_layer == hp.n_trunk {
        return Ok(InFile::Absent);
    }
    let index = hp.n_trunk;
    let tail = tail_of(tensors, index);
    if tail.is_empty() {
        let reason = hp
            .defaults
            .iter()
            .find(|d| d.contains("stripped next-token layer"))
            .cloned()
            .ok_or_else(|| PlacementError::Metadata {
                key: format!("{}.nextn_predict_layers", arch_of(hp.variant).name()),
                detail: format!(
                    "is set and blk.{index} carries no tensor, and the read recorded no \
                     stripped-layer line"
                ),
            })?;
        return Ok(InFile::Stripped { reason });
    }
    if tail.iter().any(|t| t.dims != [1]) && ffnless(hp, &tail) {
        return Ok(InFile::Ffnless);
    }
    Ok(InFile::Unshaped)
}

fn shaped(hp: &Hparams, tensors: &ModelTensors, index: usize) -> Result<MtpDraft, PlacementError> {
    let missing: Vec<String> = draft_stems(hp.variant)
        .map(|s| blk(index, s))
        .filter(|n| named(tensors, n).is_err())
        .collect();
    if let Some(name) = missing.first() {
        return Err(PlacementError::Tensor {
            name: name.clone(),
            detail: format!(
                "is not in the file ({} tensor(s) the next-token layer needs are missing: {})",
                missing.len(),
                missing.join(", ")
            ),
        });
    }
    require_widths(hp, tensors, index)?;
    let layer = layer_of(hp, tensors, index)?;
    Ok(MtpDraft {
        source: MtpSource::InFile {
            layer: spec_u32("block_count", index)?,
        },
        layer,
        index: spec_u32("block_count", index)?,
        hidden: spec_u32("embedding_length", hp.n_embd)?,
        vocab: spec_u32("vocab", hp.n_vocab)?,
        rms_eps: hp.rms_eps,
        hc: None,
        input: MtpInput::HeadRow,
        head_norm: MtpHeadNorm::Rms,
        head_rows: HeadSet::Full,
    })
}

fn require_widths(
    hp: &Hparams,
    tensors: &ModelTensors,
    index: usize,
) -> Result<(), PlacementError> {
    let n = hp.n_embd as u64;
    let join = [2 * n, n];
    let eh = named(tensors, &blk(index, EH_PROJ))?;
    if eh.dims.as_slice() != join {
        return Err(PlacementError::Tensor {
            name: eh.name.clone(),
            detail: format!(
                "is {:?}; the join is {} then {} ({} values to {})",
                eh.dims,
                EH_JOIN[0],
                EH_JOIN[1],
                2 * hp.n_embd,
                hp.n_embd
            ),
        });
    }
    for stem in [
        HNORM,
        ENORM,
        SHARED_HEAD_NORM,
        "attn_norm.weight",
        "post_attention_norm.weight",
    ] {
        let t = named(tensors, &blk(index, stem))?;
        if t.dims.as_slice() != [n] {
            return Err(PlacementError::Tensor {
                name: t.name.clone(),
                detail: format!(
                    "is {:?}; one stream norms {} values, not {}",
                    t.dims,
                    hp.n_embd,
                    4 * hp.n_embd
                ),
            });
        }
    }
    let head = hp.head_dim as u64;
    for stem in ["attn_q_norm.weight", "attn_k_norm.weight"] {
        let t = named(tensors, &blk(index, stem))?;
        if t.dims.as_slice() != [head] {
            return Err(PlacementError::Tensor {
                name: t.name.clone(),
                detail: format!("is {:?}; q and k are normed over the head ({head})", t.dims),
            });
        }
    }
    let borrowed = [n, hp.n_vocab as u64];
    for name in [EMBEDDING, HEAD] {
        let t = named(tensors, name)?;
        if t.dims.as_slice() != borrowed {
            return Err(PlacementError::Tensor {
                name: name.to_string(),
                detail: format!(
                    "is {:?}; the next-token layer borrows a [{}, {}] matrix",
                    t.dims, hp.n_embd, hp.n_vocab
                ),
            });
        }
    }
    Ok(())
}

/// The next-token layer's feed-forward block: the trunk's kind for the
/// variant ([`Variant::ffn`]) over `blk.{index}`'s own tensors.
fn ffn_of(hp: &Hparams, tensors: &ModelTensors, index: usize) -> Result<Ffn, PlacementError> {
    let arch = arch_of(hp.variant);
    let kind = hp.variant.ffn().unwrap_or(if hp.n_expert > 0 {
        FfnKind::Routed
    } else {
        FfnKind::Dense
    });
    match kind {
        FfnKind::Dense => {
            let ffn = dense_at(hp, arch, index)?;
            let Ffn::Dense { ff, .. } = &ffn else {
                return Err(PlacementError::Metadata {
                    key: format!("{}.feed_forward_length", arch.name()),
                    detail: format!("layer {index} is not dense"),
                });
            };
            let n = hp.n_embd as u64;
            let ff = u64::from(*ff);
            for (stem, dims) in [
                ("ffn_gate.weight", [n, ff]),
                ("ffn_up.weight", [n, ff]),
                ("ffn_down.weight", [ff, n]),
            ] {
                let t = named(tensors, &blk(index, stem))?;
                if t.dims.as_slice() != dims {
                    return Err(PlacementError::Tensor {
                        name: t.name.clone(),
                        detail: format!(
                            "is {:?}; the next-token layer's dense block reads {dims:?} (hidden \
                             {}, feed_forward_length {ff})",
                            t.dims, hp.n_embd
                        ),
                    });
                }
            }
            Ok(ffn)
        }
        FfnKind::Routed => {
            let has = |name: String| tensors.tensors.iter().any(|t| t.name == name);
            let ffn = routed_at(hp, arch, index, true, &has)?;
            let Ffn::Moe(moe) = &ffn else {
                return Err(PlacementError::Metadata {
                    key: format!("{}.expert_count", arch.name()),
                    detail: format!("layer {index} is not routed"),
                });
            };
            let shared = moe.shared.as_ref().ok_or_else(|| PlacementError::Tensor {
                name: blk(index, "ffn_up_shexp.weight"),
                detail: "is not in the file; the next-token layer runs a shared expert".to_string(),
            })?;
            if !shared.sigmoid_gate {
                return Err(PlacementError::Tensor {
                    name: blk(index, "ffn_gate_inp_shexp.weight"),
                    detail: "is not in the file; the shared expert's gate is a sigmoid".to_string(),
                });
            }
            Ok(ffn)
        }
    }
}

fn layer_of(
    hp: &Hparams,
    tensors: &ModelTensors,
    index: usize,
) -> Result<LayerSpec, PlacementError> {
    let heads = spec_u32("attention.head_count", hp.n_head)?;
    let head_dim = spec_u32("attention.key_length", hp.head_dim)?;
    let kv_heads = spec_u32("attention.head_count_kv", hp.n_head_kv)?;
    let q = blk(index, "attn_q.weight");
    let rows = named(tensors, &q)?.dims.get(1).copied();
    let gate = out_gate(q.clone(), rows, heads, head_dim)?;
    if gate != OutGate::Packed {
        return Err(PlacementError::Tensor {
            name: q,
            detail: "writes the query without the per-head gate".to_string(),
        });
    }
    let ffn = ffn_of(hp, tensors, index)?;
    Ok(LayerSpec {
        mixer: Mixer::Gqa(Gqa {
            heads,
            kv_heads,
            head_dim,
            value_dim: head_dim,
            rope: Rope {
                mode: RopeMode::Imrope {
                    sections: hp.rope_sections,
                },
                dims: spec_u32("rope.dimension_count", hp.rope_dims)?,
                base: hp.rope_base,
                yarn: None,
                factors: false,
            },
            qk_norm: true,
            o_norm: false,
            out_gate: OutGate::Packed,
            select: None,
            window: None,
            sinks: false,
            value_scale: None,
        }),
        ffn,
        residual: Residual::Plain,
        extras: Vec::new(),
    })
}

fn named<'a>(tensors: &'a ModelTensors, name: &str) -> Result<&'a ModelTensor, PlacementError> {
    tensors
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| PlacementError::Tensor {
            name: name.to_string(),
            detail: "is not in the file".to_string(),
        })
}

#[cfg(test)]
mod tests {
    use models::{Borrows, DraftSpec, Mixer, ModelSpec, MtpDraft, MtpSource, OutGate};

    use super::super::hparams::tests::{keys, tensors};
    use super::super::hparams::{ATTN_STEMS, EXP_LAYER_STEMS};
    use super::{BorrowedHead, EMBEDDING, HEAD, NEXTN_STEMS, head_kind, mtp_of, output_form};
    use crate::arch::synthetic::{Ty, V, header_typed};
    use crate::placement::kernels;
    use gguf::GgmlType;

    /// The small target of the `hparams` tests: four layers, the last one
    /// attention (its `attn_q` writing the gate), 64 values, a two-token
    /// vocabulary, the embedding and head Q8_0.
    fn target_tensors() -> Vec<(String, Vec<u64>, Ty)> {
        tensors()
            .into_iter()
            .map(|(n, d)| match n.as_str() {
                "blk.3.attn_q.weight" => (n, vec![64, 128], Ty::F32),
                EMBEDDING | HEAD => (n, vec![64, 2], Ty::Q8_0),
                _ => (n, d, Ty::F32),
            })
            .collect()
    }

    /// The un-prefixed keys both files carry.
    fn tokens() -> Vec<(&'static str, V)> {
        vec![
            ("tokenizer.ggml.pre", V::Str("qwen35")),
            ("tokenizer.ggml.eos_token_id", V::U32(1)),
            ("tokenizer.ggml.padding_token_id", V::U32(0)),
        ]
    }

    /// A shared draft of the target: `block_count` 5, its layer `blk.4`
    /// dense (`[4] = 0`, the last main layer's pool 4).
    fn draft_keys() -> Vec<(&'static str, V)> {
        vec![
            ("block_count", V::U32(5)),
            ("nextn_predict_layers", V::U32(1)),
            ("nextn_shared_target_tensors", V::Bool(true)),
            ("embedding_length", V::U32(64)),
            ("attention.head_count", V::U32(4)),
            ("attention.head_count_kv", V::U32(2)),
            ("attention.key_length", V::U32(16)),
            ("attention.value_length", V::U32(16)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-6)),
            ("rope.dimension_count", V::U32(8)),
            ("rope.dimension_sections", V::I32s(vec![2, 2, 0, 0])),
            ("rope.freq_base", V::F32(1e7)),
            ("expert_count", V::U32(8)),
            ("expert_used_count", V::U32(2)),
            ("expert_feed_forward_length", V::U32(16)),
            ("expert_shared_feed_forward_length", V::U32(16)),
            ("hyper_connection.count", V::U32(4)),
            ("hyper_connection.low_rank", V::U32(8)),
            ("attention.compress_ratios", V::I32s(vec![0, 0, 0, 4, 0])),
        ]
    }

    fn draft_tensors() -> Vec<(String, Vec<u64>, Ty)> {
        ATTN_STEMS
            .iter()
            .chain(EXP_LAYER_STEMS)
            .chain(NEXTN_STEMS)
            .map(|s| {
                let dims = match *s {
                    "attn_q.weight" => vec![64, 128],
                    "nextn.eh_proj.weight" => vec![128, 64],
                    "nextn.enorm.weight" => vec![64],
                    "nextn.hnorm.weight" => vec![256],
                    _ => vec![1],
                };
                (format!("blk.4.{s}"), dims, Ty::F32)
            })
            .collect()
    }

    /// The two matrices of an unshared draft.
    fn own_matrices() -> Vec<(String, Vec<u64>, Ty)> {
        [EMBEDDING, HEAD]
            .iter()
            .map(|n| ((*n).to_string(), vec![64, 2], Ty::Q8_0))
            .collect()
    }

    /// `kv` with `key` set to `v`, or dropped for `None`.
    fn with(kv: Vec<(&'static str, V)>, key: &'static str, v: Option<V>) -> Vec<(&'static str, V)> {
        let mut v = v;
        let mut out: Vec<(&'static str, V)> = kv
            .into_iter()
            .filter_map(|(k, old)| {
                if k == key {
                    v.take().map(|v| (k, v))
                } else {
                    Some((k, old))
                }
            })
            .collect();
        if let Some(v) = v {
            out.push((key, v));
        }
        out
    }

    /// A draft header, read against the small target.
    struct Case {
        arch: &'static str,
        kv: Vec<(&'static str, V)>,
        global: Vec<(&'static str, V)>,
        tensors: Vec<(String, Vec<u64>, Ty)>,
        /// The target's keys and tensors.
        target_kv: Vec<(&'static str, V)>,
        target: Vec<(String, Vec<u64>, Ty)>,
    }

    impl Case {
        fn shared() -> Case {
            Case {
                arch: "qwen4exp",
                kv: draft_keys(),
                global: tokens(),
                tensors: draft_tensors(),
                target_kv: keys(),
                target: target_tensors(),
            }
        }

        /// [`Case::shared`] at `embedding_length` 256, the smallest hidden a
        /// Q6_K or Q4_K block divides: the reader refuses a K-quant row
        /// whose width is not whole blocks, so a target head of one needs a
        /// hidden the block divides.
        fn wide() -> Case {
            let kv = |mut kv: Vec<(&'static str, V)>| {
                for (k, v) in kv.iter_mut() {
                    if *k == "embedding_length" {
                        *v = V::U32(256);
                    } else if *k == "embedding_length_per_layer_input" {
                        // Four PLE rows a ngram: heads·row stays the
                        // embedding's width.
                        *v = V::U32(64);
                    }
                }
                kv
            };
            let tensors = |ts: Vec<(String, Vec<u64>, Ty)>| {
                ts.into_iter()
                    .map(|(n, d, ty)| {
                        let d = match n.rsplit('.').next().unwrap_or("") {
                            "weight" if d == [64] => vec![256],
                            "weight" if d == [128, 64] => vec![512, 256],
                            "weight" if d == [256] => vec![1024],
                            "weight" if d == [64, 128] => vec![256, 128],
                            "weight" if d == [64, 2] => vec![256, 2],
                            "weight" if d == [16, 20] => vec![64, 20],
                            _ => d,
                        };
                        (n, d, ty)
                    })
                    .collect()
            };
            Case {
                arch: "qwen4exp",
                kv: kv(draft_keys()),
                global: tokens(),
                tensors: tensors(draft_tensors()),
                target_kv: kv(keys()),
                target: tensors(target_tensors()),
            }
        }

        fn unshared() -> Case {
            let mut c = Case::shared();
            c.kv = with(c.kv, "nextn_shared_target_tensors", None);
            c.tensors.extend(own_matrices());
            c
        }

        /// The target's and the draft's headers written and opened.
        fn files(&self, tag: &str) -> (gguf::Split, gguf::Split) {
            let tpath = header_typed(
                &format!("{tag}-t"),
                "qwen4exp",
                &self.target_kv,
                &tokens(),
                &self.target,
            );
            let dpath = header_typed(
                &format!("{tag}-d"),
                self.arch,
                &self.kv,
                &self.global,
                &self.tensors,
            );
            (
                gguf::Split::open(&tpath).expect("the synthetic target opens"),
                gguf::Split::open(&dpath).expect("the synthetic draft opens"),
            )
        }

        fn read_with(
            &self,
            tag: &str,
            edit: impl FnOnce(&mut ModelSpec),
        ) -> Result<MtpDraft, String> {
            let (target, draft) = self.files(tag);
            let mut spec = super::super::spec::read(&target)
                .expect("the target reads")
                .spec;
            edit(&mut spec);
            let out = mtp_of(&draft, &target, &spec).map_err(|e| e.to_string());
            remove(&target, &draft);
            out.map(|d| match d {
                DraftSpec::Mtp(m) => *m,
                DraftSpec::Block(_) => panic!("an MTP file read as a block draft"),
            })
        }

        fn read(&self, tag: &str) -> Result<MtpDraft, String> {
            self.read_with(tag, |_| {})
        }

        fn refused(&self, tag: &str, want: &str) {
            let err = self.read(tag).expect_err("the draft is refused");
            assert!(err.contains(want), "want {want:?} in: {err}");
        }
    }

    /// The header files [`Case::files`] wrote.
    fn remove(target: &gguf::Split, draft: &gguf::Split) {
        for split in [target, draft] {
            if let Some(path) = split.shard_path(0) {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    fn borrows_of(m: &MtpDraft) -> Borrows {
        match &m.source {
            MtpSource::File { borrows, .. } => *borrows,
            MtpSource::InFile { .. } => panic!("a draft file read as in the target's"),
        }
    }

    fn dense(m: &MtpDraft) -> bool {
        matches!(&m.layer.mixer, Mixer::Gqa(g) if g.select.is_none() && g.out_gate == OutGate::Packed && g.qk_norm)
    }

    #[test]
    fn a_shared_file_borrows_both_matrices() {
        let m = Case::shared()
            .read("mtp-shared")
            .expect("the shared draft reads");
        assert_eq!(m.index, 4);
        assert!(dense(&m), "{:?}", m.layer.mixer);
        assert_eq!(
            borrows_of(&m),
            Borrows {
                embedding: true,
                head: true
            }
        );
        assert_eq!((m.hidden, m.vocab), (64, 2));
    }

    #[test]
    fn an_unshared_file_borrows_neither() {
        let m = Case::unshared()
            .read("mtp-own")
            .expect("the unshared draft reads");
        assert_eq!(
            borrows_of(&m),
            Borrows {
                embedding: false,
                head: false
            }
        );
        let MtpSource::File { bytes, .. } = m.source else {
            panic!("a file source")
        };
        let own = Case::shared()
            .read("mtp-own-b")
            .expect("the shared draft reads");
        let MtpSource::File { bytes: shared, .. } = own.source else {
            panic!("a file source")
        };
        assert_eq!(bytes - shared, 2 * (64 * 2 / 32 * 34));
    }

    // PIN(2026-12-08): flipped from refusing positive `compress_ratios` on the MTP layer to
    // admitting it as dense attention — official `Qwen4-35B-A3B` GGUFs (`Qwen4-35B-A3B-UD-Q4_K_XL`
    // and `mtp-Qwen4-35B-A3B-Q8_0.gguf`) set `compress_ratios[40] = 4` while `Mtp38` runs dense
    // full attention leaving `INDEXER_STEMS` unread (matching `model-hf/src/arch/qwen35moe/folder.rs`).
    #[test]
    fn a_ratio_array_of_block_count_admits_zero_and_positive_pool() {
        let m = Case::shared().read("mtp-r5").expect("the draft reads");
        assert!(dense(&m));
        let mut c = Case::shared();
        c.kv = with(
            c.kv,
            "attention.compress_ratios",
            Some(V::I32s(vec![0, 0, 0, 0, 4])),
        );
        // Qwen4-35B-A3B sets compress_ratios[40] = 4; Mtp38 runs dense attention
        // and leaves INDEXER_STEMS unread.
        let m4 = c
            .read("mtp-r5-sel")
            .expect("positive compress_ratios on MTP layer is admitted as dense");
        assert!(dense(&m4));
    }

    // PIN(2026-12-08): flipped from refusing self-contained drafts carrying `token_embd.weight` /
    // `output.weight` — official standalone `mtp-Qwen4-35B-A3B-Q8_0.gguf` bundles those matrices
    // with `nextn_shared_target_tensors = false`, while `Mtp38` always borrows the target's
    // resident copies and skips uploading the sidecar's duplicates.
    /// A self-contained standalone MTP sidecar (like Qwen4's `mtp-Qwen4-35B-A3B-Q8_0.gguf`,
    /// carrying its own `token_embd.weight` and `output.weight`, and `compress_ratios` 4)
    /// loads via `MtpInputs::read`, skipping the sidecar's global matrices and borrowing
    /// the target's resident copies.
    #[test]
    fn the_load_accepts_a_self_contained_draft_borrowing_the_target() {
        use super::super::place::{MtpInputs, PlanInputs};
        use crate::placement::workstation::HostRead;
        use models::headpick::HeadSet;

        for (tag, own) in [("mtp-load-dense", 0), ("mtp-load-sel", 4)] {
            let (target, draft) = shaped_pair(tag, own, Ty::Q8_0, true);
            let inputs = PlanInputs::describe_in(&target, (u64::MAX, HostRead::Given))
                .expect("the target describes");
            let mtp = MtpInputs::read(&draft, &target, &inputs, HeadSet::Full)
                .expect("self-contained draft reads borrowing target matrices");
            remove(&target, &draft);
            assert!(
                !mtp.model
                    .tensors
                    .iter()
                    .any(|t| t.name == EMBEDDING || t.name == HEAD),
                "pool {own}: global matrices must not be uploaded from the draft file"
            );
            let plan = mtp
                .card_bytes(64)
                .expect("self-contained draft plans cleanly");
            assert!(plan > 0, "pool {own}");
        }
    }

    /// An in-file `qwen4exp` MTP layer (`blk.4.*` inside the target GGUF, e.g.
    /// `Qwen4-35B-A3B-UD-Q4_K_XL` with Q5_K MTP weights, IQ4_NL `token_embd`,
    /// Q6_K `output`, and `compress_ratios[4] == 4`) reads via `mtp_in_file`
    /// and `MtpInputs::read(&target, &target, ...)`, requantizing K-quant weights
    /// to Q8_0 in the plan.
    #[test]
    fn in_file_qwen4exp_mtp_reads_and_plans_q8_and_q5k() {
        use super::super::place::{MtpInputs, MtpLoad, PlanInputs};
        use super::mtp_in_file;
        use crate::placement::workstation::HostRead;
        use models::headpick::HeadSet;

        let mut planned_bytes = Vec::new();
        for (tag, mtp_ty, expect_requant) in [
            ("mtp-infile-q8", Ty::Q8_0, false),
            ("mtp-infile-q5k", Ty::Q5K, true),
        ] {
            let target = shaped_in_file_target(tag, mtp_ty);
            let inputs = PlanInputs::describe_in(&target, (u64::MAX, HostRead::Given))
                .expect("the target describes");
            let spec = mtp_in_file(&target, &inputs.spec)
                .expect("mtp_in_file reads")
                .expect("target carries in-file MTP");
            let DraftSpec::Mtp(d) = spec else {
                panic!("expected Mtp draft");
            };
            assert!(matches!(d.source, MtpSource::InFile { layer: 4 }));
            let mtp = MtpInputs::read(&target, &target, &inputs, HeadSet::Full)
                .expect("in-file MTP inputs read");
            let has_requant = mtp
                .tensors
                .iter()
                .any(|t| matches!(t.load, MtpLoad::RequantQ8(_)));
            assert_eq!(has_requant, expect_requant, "{tag}");
            let bytes = mtp.card_bytes(64).expect("in-file MTP plans cleanly");
            assert!(bytes > 0, "{tag}");
            planned_bytes.push(bytes);
            let path = target.shard_path(0).expect("shard").to_path_buf();
            drop(target);
            let _ = std::fs::remove_file(path);
        }
        assert_eq!(
            planned_bytes[0], planned_bytes[1],
            "Q5_K requantized to Q8_0 must reserve the exact same card_bytes as native Q8_0"
        );
    }

    fn shaped_blk4_tensors(ty: Ty) -> Vec<(String, Vec<u64>, Ty)> {
        let mut out: Vec<(String, Vec<u64>, Ty)> = vec![
            ("blk.4.attn_q.weight".into(), vec![256, 512], ty),
            ("blk.4.attn_k.weight".into(), vec![256, 128], ty),
            ("blk.4.attn_v.weight".into(), vec![256, 128], ty),
            ("blk.4.attn_output.weight".into(), vec![256, 256], ty),
            ("blk.4.attn_q_norm.weight".into(), vec![64], Ty::F32),
            ("blk.4.attn_k_norm.weight".into(), vec![64], Ty::F32),
            ("blk.4.hc_attn_norm.weight".into(), vec![1024], Ty::F32),
            (
                "blk.4.hc_attn_down_inject.weight".into(),
                vec![1024, 260],
                ty,
            ),
            ("blk.4.hc_attn_up.weight".into(), vec![256, 1024], ty),
            ("blk.4.hc_ffn_norm.weight".into(), vec![1024], Ty::F32),
            (
                "blk.4.hc_ffn_down_inject.weight".into(),
                vec![1024, 260],
                ty,
            ),
            ("blk.4.hc_ffn_up.weight".into(), vec![256, 1024], ty),
            ("blk.4.ffn_gate_inp.weight".into(), vec![256, 8], Ty::F32),
            ("blk.4.ffn_gate_inp_shexp.weight".into(), vec![256], Ty::F32),
            ("blk.4.ffn_gate_shexp.weight".into(), vec![256, 256], ty),
            ("blk.4.ffn_up_shexp.weight".into(), vec![256, 256], ty),
            ("blk.4.ffn_down_shexp.weight".into(), vec![256, 256], ty),
            ("blk.4.ffn_gate_exps.weight".into(), vec![256, 256, 8], ty),
            ("blk.4.ffn_up_exps.weight".into(), vec![256, 256, 8], ty),
            ("blk.4.ffn_down_exps.weight".into(), vec![256, 256, 8], ty),
            ("blk.4.nextn.eh_proj.weight".into(), vec![512, 256], ty),
            ("blk.4.nextn.enorm.weight".into(), vec![256], Ty::F32),
            ("blk.4.nextn.hnorm.weight".into(), vec![1024], Ty::F32),
            (
                "blk.4.nextn.hc_head_norm.weight".into(),
                vec![1024],
                Ty::F32,
            ),
            (
                "blk.4.nextn.hc_head_down.weight".into(),
                vec![1024, 256],
                ty,
            ),
            ("blk.4.nextn.hc_head_up.weight".into(), vec![256, 1024], ty),
            (
                "blk.4.indexer.q_proj.weight".into(),
                vec![256, 64],
                Ty::Bf16,
            ),
            (
                "blk.4.indexer.k_proj.weight".into(),
                vec![256, 16],
                Ty::Bf16,
            ),
            ("blk.4.indexer.q_norm.weight".into(), vec![16], Ty::F32),
            ("blk.4.indexer.k_norm.weight".into(), vec![16], Ty::F32),
        ];
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    fn shaped_pair(
        tag: &str,
        ratio: i32,
        ty: Ty,
        include_globals: bool,
    ) -> (gguf::Split, gguf::Split) {
        let mut tk = keys();
        for (k, v) in tk.iter_mut() {
            match *k {
                "embedding_length" => *v = V::U32(256),
                "embedding_length_per_layer_input" => *v = V::U32(64),
                "attention.key_length" | "attention.value_length" => *v = V::U32(64),
                "hyper_connection.low_rank" => *v = V::U32(256),
                "expert_feed_forward_length" | "expert_shared_feed_forward_length" => {
                    *v = V::U32(256)
                }
                _ => {}
            }
        }
        let mut tt: Vec<(String, Vec<u64>, Ty)> = target_tensors()
            .into_iter()
            .map(|(n, d, t)| {
                let d = match n.as_str() {
                    "token_embd.weight" | "output.weight" => vec![256, 2],
                    "per_layer_token_embd.weight" => vec![64, 20],
                    "blk.3.attn_q.weight" => vec![256, 512],
                    _ => d,
                };
                let t = match n.as_str() {
                    "output.weight" => Ty::Q6K,
                    _ => t,
                };
                (n, d, t)
            })
            .collect();
        tt.sort_by(|a, b| a.0.cmp(&b.0));

        let mut dk = draft_keys();
        for (k, v) in dk.iter_mut() {
            match *k {
                "embedding_length" => *v = V::U32(256),
                "attention.key_length" | "attention.value_length" => *v = V::U32(64),
                "hyper_connection.low_rank" => *v = V::U32(256),
                "expert_feed_forward_length" | "expert_shared_feed_forward_length" => {
                    *v = V::U32(256)
                }
                "attention.compress_ratios" => *v = V::I32s(vec![0, 0, 0, 4, ratio]),
                _ => {}
            }
        }
        if include_globals {
            dk = with(dk, "nextn_shared_target_tensors", Some(V::Bool(false)));
        }
        let mut dt = shaped_blk4_tensors(ty);
        if include_globals {
            dt.push((EMBEDDING.into(), vec![256, 2], Ty::Q8_0));
            dt.push((HEAD.into(), vec![256, 2], Ty::Q8_0));
        }
        let tp = header_typed(&format!("{tag}-t"), "qwen4exp", &tk, &tokens(), &tt);
        let dp = header_typed(&format!("{tag}-d"), "qwen4exp", &dk, &tokens(), &dt);
        (
            gguf::Split::open(&tp).expect("target opens"),
            gguf::Split::open(&dp).expect("draft opens"),
        )
    }

    fn shaped_in_file_target(tag: &str, mtp_ty: Ty) -> gguf::Split {
        let mut tk = keys();
        for (k, v) in tk.iter_mut() {
            match *k {
                "block_count" => *v = V::U32(5),
                "embedding_length" => *v = V::U32(256),
                "embedding_length_per_layer_input" => *v = V::U32(64),
                "attention.key_length" | "attention.value_length" => *v = V::U32(64),
                "hyper_connection.low_rank" => *v = V::U32(256),
                "expert_feed_forward_length" | "expert_shared_feed_forward_length" => {
                    *v = V::U32(256)
                }
                "attention.compress_ratios" => *v = V::I32s(vec![0, 0, 0, 4, 4]),
                _ => {}
            }
        }
        tk.push(("nextn_predict_layers", V::U32(1)));
        let mut tt: Vec<(String, Vec<u64>, Ty)> = target_tensors()
            .into_iter()
            .map(|(n, d, t)| {
                let d = match n.as_str() {
                    "token_embd.weight" | "output.weight" => vec![256, 2],
                    "per_layer_token_embd.weight" => vec![64, 20],
                    "blk.3.attn_q.weight" => vec![256, 512],
                    _ => d,
                };
                let t = match n.as_str() {
                    "token_embd.weight" => Ty::Iq4Nl,
                    "output.weight" => Ty::Q6K,
                    _ => t,
                };
                (n, d, t)
            })
            .collect();
        tt.extend(shaped_blk4_tensors(mtp_ty));
        let tp = header_typed(tag, "qwen4exp", &tk, &tokens(), &tt);
        gguf::Split::open(&tp).expect("in-file target opens")
    }

    // PIN(2026-12-08): flipped `mtp-r4-sel` from refused to admitted as dense attention —
    // official `Qwen4-35B-A3B` files carry `compress_ratios = 4` on the MTP layer, which `Mtp38`
    // runs with dense attention leaving `INDEXER_STEMS` unread.
    /// An array of the main layers' values makes the layer inherit the last one's.
    #[test]
    fn a_ratio_array_of_the_main_layers_inherits_the_last() {
        let mut c = Case::shared();
        c.kv = with(
            c.kv,
            "attention.compress_ratios",
            Some(V::I32s(vec![0, 0, 0, 4])),
        );
        assert!(dense(
            &c.read("mtp-r4-sel")
                .expect("inherited positive ratio is admitted as dense")
        ));
        let mut c = Case::shared();
        c.kv = with(
            c.kv,
            "attention.compress_ratios",
            Some(V::I32s(vec![0, 0, 4, 0])),
        );
        assert!(dense(&c.read("mtp-r4-dense").expect("the draft reads")));
    }

    #[test]
    fn a_ratio_array_of_another_length_or_none_is_refused() {
        for (tag, v) in [
            ("mtp-r3", Some(vec![0, 0, 0])),
            ("mtp-r6", Some(vec![0; 6])),
            ("mtp-r0", None),
        ] {
            let mut c = Case::shared();
            c.kv = with(c.kv, "attention.compress_ratios", v.map(V::I32s));
            c.refused(tag, "qwen4exp.attention.compress_ratios");
        }
    }

    /// Every key the layer shares with the target, set off by one, is refused by its name.
    #[test]
    fn a_key_unlike_the_targets_is_refused_by_name() {
        for key in [
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "expert_shared_feed_forward_length",
            "hyper_connection.count",
            "hyper_connection.low_rank",
        ] {
            let mut c = Case::shared();
            let v = match c.kv.iter().find(|(k, _)| *k == key) {
                Some((_, V::U32(x))) => *x,
                _ => panic!("{key} is a u32 of the draft keys"),
            };
            c.kv = with(c.kv, key, Some(V::U32(v + 1)));
            c.refused(
                &format!("mtp-key-{key}"),
                &format!("qwen4exp.{key}: is {}; the target's is {v}", v + 1),
            );
        }
    }

    #[test]
    fn a_vocabulary_unlike_the_targets_is_refused() {
        let mut c = Case::shared();
        c.kv.push(("vocab_size", V::U32(3)));
        c.refused("mtp-vocab", "qwen4exp.vocab_size: is 3; the target's is 2");
    }

    #[test]
    fn an_eos_or_pad_unlike_the_targets_is_refused() {
        for key in [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
        ] {
            let mut c = Case::shared();
            c.global = with(c.global, key, Some(V::U32(7)));
            c.refused(
                &format!("mtp-{key}"),
                &format!("metadata {key}: is Some(7) in the draft file"),
            );
        }
    }

    #[test]
    fn a_draft_of_another_architecture_is_refused() {
        let mut c = Case::shared();
        c.arch = "qwen35moe";
        c.refused(
            "mtp-arch",
            "is qwen35moe; an MTP draft file of this family is qwen4exp",
        );
    }

    #[test]
    fn a_target_of_another_architecture_is_refused() {
        let err = Case::shared()
            .read_with("mtp-tarch", |s| s.arch = models::Arch::Qwen35Moe)
            .expect_err("the target is refused");
        assert!(
            err.contains(
                "metadata target: is qwen35moe; an MTP draft pairs with a qwen4exp target"
            ),
            "{err}"
        );
    }

    #[test]
    fn more_than_one_next_token_layer_is_refused() {
        let mut c = Case::shared();
        c.kv = with(c.kv, "nextn_predict_layers", Some(V::U32(2)));
        c.refused("mtp-nextn", "qwen4exp.nextn_predict_layers: is 2");
    }

    #[test]
    fn a_block_count_off_the_target_is_refused() {
        let mut c = Case::shared();
        c.kv = with(c.kv, "block_count", Some(V::U32(6)));
        c.refused("mtp-blocks", "qwen4exp.block_count: is 6");
    }

    #[test]
    fn a_ple_tensor_is_refused() {
        let mut c = Case::shared();
        c.tensors
            .push(("blk.4.ple_key.weight".to_string(), vec![1], Ty::F32));
        c.refused("mtp-ple", "tensor blk.4.ple_key.weight: is a PLE tensor");
    }

    #[test]
    fn a_missing_nextn_tensor_is_refused() {
        for stem in NEXTN_STEMS {
            let mut c = Case::shared();
            let name = format!("blk.4.{stem}");
            c.tensors.retain(|(n, _, _)| *n != name);
            c.refused(
                &format!("mtp-miss-{stem}"),
                &format!("tensor {name}: is not in the draft file"),
            );
        }
    }

    #[test]
    fn a_gdn_stem_or_block_norm_is_refused() {
        for stem in ["attn_qkv.weight", "attn_norm.weight"] {
            let mut c = Case::shared();
            c.tensors.push((format!("blk.4.{stem}"), vec![1], Ty::F32));
            c.refused(&format!("mtp-extra-{stem}"), "a GDN or block-norm stem");
        }
    }

    #[test]
    fn a_matrix_not_q8_0_of_hidden_by_vocab_is_refused() {
        let mut c = Case::unshared();
        c.tensors.retain(|(n, _, _)| n != HEAD);
        c.tensors.push((HEAD.to_string(), vec![64, 2], Ty::F32));
        c.refused(
            "mtp-head-ty",
            "tensor output.weight: is f32 [64, 2] in the draft's file",
        );
    }

    // PIN(2026-12-31): the head takes every type `kernels::head` names. derivation: a type with no
    // launch of the draft's own runs the dense matmul the target's own head of it runs
    // (`BorrowedHead::Site`), so Q4_K moves to the test of the admitted types and F16, which the
    // head table has no entry for, stands here.
    /// A borrowed matrix is the target's, held to the forms it reads: a target
    /// head of a type the kernel table has no head entry for is refused by name.
    #[test]
    fn a_target_head_the_table_does_not_name_is_refused() {
        for (tag, ty, shown) in [
            ("mtp-thead-f32", Ty::F32, "f32"),
            ("mtp-thead-f16", Ty::F16, "f16"),
        ] {
            let mut c = Case::wide();
            for t in &mut c.target {
                if t.0 == HEAD {
                    t.2 = ty;
                }
            }
            c.refused(
                tag,
                &format!("tensor output.weight: is {shown} [256, 2] in the target's file"),
            );
        }
    }

    /// A Q6_K target head is admitted: the card program reads its rows
    /// through the row-map gemv, and `head_kind` records the form.
    #[test]
    fn a_q6_k_target_head_is_admitted() {
        let mut c = Case::wide();
        for t in &mut c.target {
            if t.0 == HEAD {
                t.2 = Ty::Q6K;
            }
        }
        let m = c.read("mtp-thead-q6k").expect("the draft reads");
        assert_eq!(
            borrows_of(&m),
            Borrows {
                embedding: true,
                head: true
            }
        );
        let mut tk = keys();
        for (k, v) in tk.iter_mut() {
            if *k == "embedding_length" {
                *v = V::U32(256);
            }
        }
        let path = header_typed("mtp-hk-q6k", "qwen4exp", &tk, &tokens(), &c.target);
        let target = gguf::Split::open(&path).expect("the synthetic target opens");
        let got = head_kind(&target, 256, 2).expect("the target's head reads");
        assert_eq!(got, BorrowedHead::Q6K);
        let _ = std::fs::remove_file(&path);
    }

    /// Every other type the head table names is admitted through the dense matmul of its type, whatever
    /// the list of launches the draft has of its own; the form answers a row list where a row-list
    /// launch reads its type ([`kernels::head_rows`]).
    #[test]
    fn a_target_head_of_any_type_the_table_names_is_admitted() {
        // PIN(2026-12-31): Q5_K and Q4_K answer a row list. derivation: `bloomery_gpu::head_rows`
        // holds a launch for each; NVFP4 has none and keeps the old answer.
        for (tag, ty, form, rows) in [
            ("mtp-thead-q5k", Ty::Q5K, GgmlType::Q5_K, true),
            ("mtp-thead-q4k", Ty::Q4K, GgmlType::Q4_K, true),
            ("mtp-thead-nvfp4", Ty::Nvfp4, GgmlType::NVFP4, false),
        ] {
            let mut c = Case::wide();
            for t in &mut c.target {
                if t.0 == HEAD {
                    t.2 = ty;
                }
            }
            c.read(tag).unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!(output_form(form), Some(BorrowedHead::Site(form)), "{tag}");
            assert_eq!(BorrowedHead::Site(form).reads_rows(), rows, "{tag}");
        }
        for row in gguf::qtype::QROWS {
            assert_eq!(
                output_form(row.ty).is_some(),
                kernels::head(row.ty).is_some(),
                "{}: a head entry the draft does not read",
                row.name
            );
        }
    }

    /// A target whose load keeps its BF16 head and embedding in their words
    /// (`prepare`'s default, the stored form) is admitted with both borrowed, and
    /// `head_kind` records the BF16 form the draft's head reads.
    #[test]
    fn a_bf16_target_head_and_embedding_are_admitted() {
        let mut c = Case::wide();
        for t in &mut c.target {
            if t.0 == HEAD || t.0 == EMBEDDING {
                t.2 = Ty::Bf16;
            }
        }
        let m = c.read("mtp-t-bf16").expect("the draft reads");
        assert_eq!(
            borrows_of(&m),
            Borrows {
                embedding: true,
                head: true
            }
        );
        let mut tk = keys();
        for (k, v) in tk.iter_mut() {
            if *k == "embedding_length" {
                *v = V::U32(256);
            }
        }
        let path = header_typed("mtp-hk-bf16", "qwen4exp", &tk, &tokens(), &c.target);
        let target = gguf::Split::open(&path).expect("the synthetic target opens");
        let got = head_kind(&target, 256, 2).expect("the target's head reads");
        assert_eq!(got, BorrowedHead::Bf16);
        let _ = std::fs::remove_file(&path);
    }

    // PIN(2026-12-08): flipped from refusing `Q6_K` `token_embd.weight` to admitting every card
    // embedding format (`kernels::embed`, including `Q6_K` and `IQ4_NL` shipped in official
    // `Qwen4-35B-A3B-UD-Q4_K_XL`); `F32` remains refused by name.
    /// The embedding admits every card embedding format (`kernels::embed`,
    /// including Q6_K and IQ4_NL used by Qwen4-35B-A3B UD-Q4_K_XL); an
    /// unsupported format like F32 is refused by name.
    #[test]
    fn kquant_and_iq4nl_token_embd_are_admitted_and_f32_is_refused() {
        for (tag, ty) in [("mtp-temb-q6k", Ty::Q6K), ("mtp-temb-iq4nl", Ty::Iq4Nl)] {
            let mut c = Case::wide();
            for t in &mut c.target {
                if t.0 == EMBEDDING {
                    t.2 = ty;
                }
            }
            let m = c.read(tag).expect("the draft reads");
            assert_eq!(
                borrows_of(&m),
                Borrows {
                    embedding: true,
                    head: true
                }
            );
        }
        let mut c = Case::wide();
        for t in &mut c.target {
            if t.0 == EMBEDDING {
                t.2 = Ty::F32;
            }
        }
        c.refused(
            "mtp-temb-f32",
            "tensor token_embd.weight: is f32 [256, 2] in the target's file",
        );
    }

    /// `head_kind` names the target's `output` form, refusing what `mtp_of`
    /// would have refused.
    #[test]
    fn head_kind_reads_the_targets_head_form() {
        let path = header_typed("mtp-hk", "qwen4exp", &keys(), &tokens(), &target_tensors());
        let target = gguf::Split::open(&path).expect("the synthetic target opens");
        let got = head_kind(&target, 64, 2).expect("the target's head reads");
        assert_eq!(got, BorrowedHead::Q8_0);
        let _ = std::fs::remove_file(&path);
        let mut f32s = target_tensors();
        for t in &mut f32s {
            if t.0 == HEAD {
                t.2 = Ty::F32;
            }
        }
        let path = header_typed("mtp-hk-f32", "qwen4exp", &keys(), &tokens(), &f32s);
        let target = gguf::Split::open(&path).expect("the synthetic target opens");
        let err = head_kind(&target, 64, 2)
            .err()
            .map_or("read".to_string(), |e| e.to_string());
        assert!(
            err.contains("tensor output.weight: is f32 [64, 2] in the target file"),
            "{err}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_matrix_of_another_shape_is_refused() {
        let mut c = Case::unshared();
        for t in &mut c.tensors {
            if t.0 == HEAD {
                t.1 = vec![64, 32];
            }
        }
        c.refused(
            "mtp-head-dims",
            "tensor output.weight: is q8_0 [64, 32] in the draft's file",
        );
    }

    #[test]
    fn an_input_projection_of_another_shape_is_refused() {
        let mut c = Case::shared();
        for t in &mut c.tensors {
            if t.0 == "blk.4.nextn.hnorm.weight" {
                t.1 = vec![64];
            }
        }
        c.refused("mtp-hnorm", "tensor blk.4.nextn.hnorm.weight: is [64]");
    }
}

// PIN(2026-10-14): duplicate mixer, no-HC and shaped-spec checks remain in d1; tail roles remain in hparams tests.
// PIN(2026-10-14): card-byte tests removed with the unused sizing API.
#[cfg(test)]
mod in_file_tests {
    use models::{Ffn, Mixer, MtpHeadNorm, MtpInput, MtpSource, OutGate, Residual};

    use super::{EH_JOIN, InFile, in_file};
    use crate::arch::Read;
    use crate::arch::draft::draft_usable;
    use crate::arch::synthetic::{V, header_shaped};

    fn keys(blocks: u32, nextn: Option<u32>) -> Vec<(&'static str, V)> {
        let mut kv = vec![
            ("block_count", V::U32(blocks)),
            ("embedding_length", V::U32(64)),
            ("context_length", V::U32(128)),
            ("attention.head_count", V::U32(4)),
            ("attention.head_count_kv", V::U32(2)),
            ("attention.key_length", V::U32(16)),
            ("attention.value_length", V::U32(16)),
            ("attention.layer_norm_rms_epsilon", V::F32(1e-6)),
            ("rope.dimension_count", V::U32(8)),
            ("rope.dimension_sections", V::I32s(vec![2, 2, 0, 0])),
            ("rope.freq_base", V::F32(1e7)),
            ("expert_count", V::U32(8)),
            ("expert_used_count", V::U32(2)),
            ("expert_feed_forward_length", V::U32(16)),
            ("expert_shared_feed_forward_length", V::U32(16)),
            ("ssm.conv_kernel", V::U32(4)),
            ("ssm.state_size", V::U32(8)),
            ("ssm.group_count", V::U32(2)),
            ("ssm.time_step_rank", V::U32(4)),
            ("ssm.inner_size", V::U32(32)),
            ("full_attention_interval", V::U32(4)),
        ];
        if let Some(n) = nextn {
            kv.push(("nextn_predict_layers", V::U32(n)));
        }
        kv
    }

    /// The trunk: three delta layers, then attention. `embed` is the borrowed
    /// matrices' shape.
    fn trunk(embed: Vec<u64>) -> Vec<(String, Vec<u64>)> {
        let mut t = vec![
            ("token_embd.weight".to_string(), embed.clone()),
            ("output_norm.weight".to_string(), vec![64]),
            ("output.weight".to_string(), embed),
        ];
        for l in 0..4 {
            if l == 3 {
                t.push((format!("blk.{l}.attn_q.weight"), vec![64, 128]));
            } else {
                t.push((format!("blk.{l}.attn_qkv.weight"), vec![1]));
            }
            t.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![1]));
        }
        t
    }

    /// Layer `l` as a shaped next-token layer. `hnorm`, `eh` and `q` are the
    /// widths the contract distinguishes.
    fn tail(l: usize, hnorm: Vec<u64>, eh: Vec<u64>, q: Vec<u64>) -> Vec<(String, Vec<u64>)> {
        vec![
            (format!("blk.{l}.attn_norm.weight"), vec![64]),
            (format!("blk.{l}.attn_q.weight"), q),
            (format!("blk.{l}.attn_k.weight"), vec![64, 32]),
            (format!("blk.{l}.attn_v.weight"), vec![64, 32]),
            (format!("blk.{l}.attn_output.weight"), vec![64, 64]),
            (format!("blk.{l}.attn_q_norm.weight"), vec![16]),
            (format!("blk.{l}.attn_k_norm.weight"), vec![16]),
            (format!("blk.{l}.post_attention_norm.weight"), vec![64]),
            (format!("blk.{l}.ffn_gate_inp.weight"), vec![64, 8]),
            (format!("blk.{l}.ffn_gate_exps.weight"), vec![1]),
            (format!("blk.{l}.ffn_up_exps.weight"), vec![1]),
            (format!("blk.{l}.ffn_down_exps.weight"), vec![1]),
            (format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![64]),
            (format!("blk.{l}.ffn_gate_shexp.weight"), vec![1]),
            (format!("blk.{l}.ffn_up_shexp.weight"), vec![1]),
            (format!("blk.{l}.ffn_down_shexp.weight"), vec![1]),
            (format!("blk.{l}.nextn.eh_proj.weight"), eh),
            (format!("blk.{l}.nextn.enorm.weight"), vec![64]),
            (format!("blk.{l}.nextn.hnorm.weight"), hnorm),
            (format!("blk.{l}.nextn.shared_head_norm.weight"), vec![64]),
        ]
    }

    fn shaped() -> Vec<(String, Vec<u64>)> {
        let mut t = trunk(vec![64, 2]);
        t.extend(tail(4, vec![64], vec![128, 64], vec![64, 128]));
        t
    }

    /// Every tail tensor a one-element vector, the role table's stub.
    /// `tail` writes the shaped widths; this file is the names alone.
    fn stub() -> Vec<(String, Vec<u64>)> {
        let mut t = trunk(vec![1]);
        t.extend(
            tail(4, vec![1], vec![1], vec![1])
                .into_iter()
                .map(|(n, _)| (n, vec![1])),
        );
        t
    }

    fn open(
        tag: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> (Read, Result<InFile, String>) {
        open_as(tag, "qwen35moe", kv, tensors)
    }

    fn open_as(
        tag: &str,
        arch: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> (Read, Result<InFile, String>) {
        let path = header_shaped(
            tag,
            arch,
            kv,
            &[("tokenizer.ggml.pre", V::Str("qwen35"))],
            tensors,
        );
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let read = crate::arch::spec(&split);
        let draft = in_file(&split).map_err(|e| e.to_string());
        drop(split);
        let _ = std::fs::remove_file(&path);
        (read.expect("the description reads"), draft)
    }

    fn refused(tag: &str, kv: &[(&str, V)], tensors: &[(String, Vec<u64>)]) -> String {
        refused_as(tag, "qwen35moe", kv, tensors)
    }

    fn refused_as(
        tag: &str,
        arch: &str,
        kv: &[(&str, V)],
        tensors: &[(String, Vec<u64>)],
    ) -> String {
        let path = header_shaped(tag, arch, kv, &[], tensors);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let err = in_file(&split).map_or_else(|e| e.to_string(), |_| "accepted".to_string());
        drop(split);
        let _ = std::fs::remove_file(&path);
        err
    }

    /// The keys of a dense qwen35 file: the trunk's, no expert key, the dense
    /// width.
    fn dense_keys(blocks: u32, nextn: Option<u32>) -> Vec<(&'static str, V)> {
        let mut kv: Vec<(&'static str, V)> = keys(blocks, nextn)
            .into_iter()
            .filter(|(k, _)| !k.starts_with("expert_"))
            .collect();
        kv.push(("feed_forward_length", V::U32(96)));
        kv
    }

    /// The dense trunk: three delta layers, then attention, each with its
    /// dense block's gate.
    fn dense_trunk(embed: Vec<u64>) -> Vec<(String, Vec<u64>)> {
        let mut t = trunk(embed);
        t.retain(|(n, _)| !n.ends_with(".ffn_gate_inp.weight"));
        for l in 0..4 {
            t.push((format!("blk.{l}.ffn_gate.weight"), vec![1]));
        }
        t
    }

    /// Layer `l` as a shaped dense next-token layer: the attention block, the
    /// join and `ffn` as the dense block's three matrices.
    fn dense_tail(l: usize, ffn: [Vec<u64>; 3]) -> Vec<(String, Vec<u64>)> {
        let [gate, up, down] = ffn;
        let mut t = tail(l, vec![64], vec![128, 64], vec![64, 128]);
        t.retain(|(n, _)| !n.contains(".ffn_"));
        t.extend([
            (format!("blk.{l}.ffn_gate.weight"), gate),
            (format!("blk.{l}.ffn_up.weight"), up),
            (format!("blk.{l}.ffn_down.weight"), down),
        ]);
        t
    }

    fn dense_shaped() -> Vec<(String, Vec<u64>)> {
        let mut t = dense_trunk(vec![64, 2]);
        t.extend(dense_tail(4, [vec![64, 96], vec![64, 96], vec![96, 64]]));
        t
    }

    /// A qwen35 file's shaped tail is the layer the trunk's dense block builds:
    /// `Ffn::Dense` of the file's `feed_forward_length`, in `spec.mtp` too, with
    /// the draft's input and head the family's. Mutant: `describe` returns `None`
    /// for every variant but qwen35moe (the tree before the dense draft).
    #[test]
    fn q_a_dense_shaped_file_is_an_in_file_head_row_draft() {
        let (read, draft) = open_as(
            "q35d-d1",
            "qwen35",
            &dense_keys(5, Some(1)),
            &dense_shaped(),
        );
        let InFile::Draft(d) = draft.expect("the layer is a draft") else {
            panic!("not a draft");
        };
        assert!(matches!(d.source, MtpSource::InFile { layer: 4 }));
        assert_eq!(d.index, 4);
        assert_eq!(d.input, MtpInput::HeadRow);
        assert_eq!(d.head_norm, MtpHeadNorm::Rms);
        assert_eq!((d.hidden, d.vocab), (64, 2));
        assert_eq!(d.layer.residual, Residual::Plain);
        assert!(matches!(d.layer.mixer, Mixer::Gqa(_)));
        let Ffn::Dense { ff, act } = &d.layer.ffn else {
            panic!("the feed-forward block is not dense: {:?}", d.layer.ffn);
        };
        assert_eq!(*ff, 96);
        assert_eq!(*act, models::Act::SwiGlu { limit: None });
        assert_eq!(read.spec.mtp.as_slice(), std::slice::from_ref(&d.layer));
        assert_eq!(read.spec.layers.len(), 4);
        assert!(
            read.spec
                .layers
                .iter()
                .all(|l| matches!(l.ffn, Ffn::Dense { ff: 96, .. })),
            "the trunk's blocks are the dense kind the draft's is"
        );
    }

    /// The draft's card weights are the tail block's tensors alone: the file's bytes of each, a
    /// bf16 one widened to f32, no trunk layer's and no model-level tensor. Mutants: the filter
    /// dropped (every layer counts), the widening dropped.
    #[test]
    fn q_a_draft_layers_weight_bytes_are_its_own_block_widened() {
        let (read, _) = open_as(
            "q35d-wb",
            "qwen35",
            &dense_keys(5, Some(1)),
            &dense_shaped(),
        );
        let mut all = read.tensors.tensors;
        let own: u64 = all
            .iter()
            .filter(|t| t.name.starts_with("blk.4."))
            .map(|t| t.dims.iter().product::<u64>() * 4)
            .sum();
        assert!(own > 0, "the synthetic tail holds tensors");
        assert_eq!(super::weight_bytes(&all, 4), own, "f32 tensors as stored");
        let mut wide = all
            .iter()
            .find(|t| t.layer == Some(4))
            .expect("a tail tensor")
            .clone();
        (wide.ty, wide.dims, wide.file_bytes) = (gguf::GgmlType::BF16, vec![2, 3], 12);
        all.push(wide);
        assert_eq!(
            super::weight_bytes(&all, 4),
            own + 24,
            "a bf16 tensor is 4 bytes a value on the card, not the file's 2"
        );
    }

    /// The dense draft's rule: the qwen35 body's registry row runs the same
    /// in-file rule as qwen35moe's. Mutant: the row's `draft` back to `None`
    /// (`NoRule`).
    #[test]
    fn q_a_dense_file_has_the_in_file_rule() {
        let path = header_shaped(
            "q35d-rule",
            "qwen35",
            &dense_keys(5, Some(1)),
            &[],
            &dense_shaped(),
        );
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        draft_usable(&split, None).expect("a shaped dense in-file draft can run");
        let named = draft_usable(&split, Some("other")).expect_err("not a sidecar");
        assert!(
            named.to_string().contains("other") && named.to_string().contains("qwen35 draft"),
            "{named}"
        );
        drop(split);
        let _ = std::fs::remove_file(&path);

        let path = header_shaped(
            "q35d-rule-abs",
            "qwen35",
            &dense_keys(4, None),
            &[],
            &dense_trunk(vec![1]),
        );
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let err = draft_usable(&split, None)
            .expect_err("no layer")
            .to_string();
        drop(split);
        let _ = std::fs::remove_file(&path);
        assert!(
            err.contains("qwen35.nextn_predict_layers") && !err.contains("no rule"),
            "{err}"
        );
    }

    /// A qwen35 tail with the attention block and the join and no dense
    /// feed-forward tensor (ik_llama.cpp builds such a layer without the
    /// block) is its own case: the file reads and loads plain, `in_file` says
    /// `Ffnless`, and the rule refuses it by that reason. Mutant: `ffnless`
    /// false, the tail then fails the description by the missing `ffn_gate`.
    #[test]
    fn q_a_dense_tail_without_a_feed_forward_block_is_ffnless_and_reads_plain() {
        let mut t = dense_trunk(vec![64, 2]);
        t.extend(
            dense_tail(4, [vec![1], vec![1], vec![1]])
                .into_iter()
                .filter(|(n, _)| !n.contains(".ffn_"))
                .map(|(n, d)| {
                    // The shaped widths of the attention block and the join.
                    let shaped = tail(4, vec![64], vec![128, 64], vec![64, 128]);
                    let dims = shaped
                        .into_iter()
                        .find(|(m, _)| *m == n)
                        .map_or(d, |(_, dims)| dims);
                    (n, dims)
                }),
        );
        let (read, draft) = open_as("q35d-nof", "qwen35", &dense_keys(5, Some(1)), &t);
        assert!(
            matches!(draft, Ok(InFile::Ffnless)),
            "an FFN-less dense tail: {draft:?}"
        );
        assert!(
            read.spec.mtp.is_empty(),
            "an FFN-less tail is no draft layer"
        );
        assert_eq!(read.spec.layers.len(), 4, "the trunk reads as before");
        let path = header_shaped("q35d-nof-rule", "qwen35", &dense_keys(5, Some(1)), &[], &t);
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let err = draft_usable(&split, None)
            .expect_err("no block, no draft")
            .to_string();
        drop(split);
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("no feed-forward tensor"), "{err}");
    }

    /// One or two of the dense block's three matrices is a partial block, a
    /// named missing tensor and not the FFN-less case.
    #[test]
    fn q_a_partial_dense_block_names_the_missing_tensor() {
        let mut t = dense_shaped();
        t.retain(|(n, _)| n != "blk.4.ffn_up.weight");
        let err = refused_as("q35d-part", "qwen35", &dense_keys(5, Some(1)), &t);
        assert!(
            err.contains("blk.4.ffn_up.weight") && err.contains("is not in the file"),
            "{err}"
        );
    }

    /// The dense block's matrices read the file's `feed_forward_length`: a
    /// down projection of the wrong width is refused by name.
    #[test]
    fn q_a_dense_block_of_another_width_is_refused() {
        let mut t = dense_trunk(vec![64, 2]);
        t.extend(dense_tail(4, [vec![64, 96], vec![64, 96], vec![64, 96]]));
        let err = refused_as("q35d-wide", "qwen35", &dense_keys(5, Some(1)), &t);
        assert!(
            err.contains("blk.4.ffn_down.weight") && err.contains("feed_forward_length 96"),
            "{err}"
        );
    }

    #[test]
    fn d1_a_shaped_file_is_an_in_file_head_row_draft() {
        let (read, draft) = open("q35m-d1", &keys(5, Some(1)), &shaped());
        let InFile::Draft(d) = draft.expect("the layer is a draft") else {
            panic!("not a draft");
        };
        assert!(matches!(d.source, MtpSource::InFile { layer: 4 }));
        assert_eq!(d.index, 4);
        assert_eq!(d.input, MtpInput::HeadRow);
        assert_eq!(d.head_norm, MtpHeadNorm::Rms);
        assert!(d.hc.is_none());
        assert_eq!(d.layer.residual, Residual::Plain);
        assert_eq!(d.hidden, 64);
        assert_eq!(d.vocab, 2);
        let Mixer::Gqa(g) = &d.layer.mixer else {
            panic!("the mixer is not full attention: {:?}", d.layer.mixer);
        };
        assert!(g.out_gate == OutGate::Packed && g.qk_norm && g.select.is_none());
        let Ffn::Moe(moe) = &d.layer.ffn else {
            panic!("the feed-forward block is not routed");
        };
        assert!(moe.shared.is_some_and(|s| s.sigmoid_gate));
        assert_eq!(read.spec.mtp.as_slice(), std::slice::from_ref(&d.layer));
        assert_eq!(read.spec.layers.len(), 4);
    }

    #[test]
    fn m_a_the_join_is_embedding_then_hidden() {
        assert_eq!(EH_JOIN, ["e", "h"]);
        let mut t = shaped();
        for row in &mut t {
            if row.0 == "blk.4.nextn.eh_proj.weight" {
                row.1 = vec![64, 64];
            }
        }
        let err = refused("q35m-ma", &keys(5, Some(1)), &t);
        assert!(
            err.contains("e then h") && err.contains("blk.4.nextn.eh_proj.weight"),
            "{err}"
        );
    }

    #[test]
    fn m_d_a_key_with_no_tensors_is_not_a_draft() {
        let (read, draft) = open("q35m-md", &keys(5, Some(1)), &trunk(vec![1]));
        assert!(
            read.spec.mtp.is_empty(),
            "a stripped layer is a draft layer"
        );
        let InFile::Stripped { reason } = draft.expect("the file still reads") else {
            panic!("a stripped layer was accepted as a draft");
        };
        assert!(reason.contains("stripped next-token layer"), "{reason}");
        assert!(
            read.defaults.iter().any(|d| d == &reason),
            "{:?}",
            read.defaults
        );
    }

    #[test]
    fn m_e_hnorm_is_one_stream_of_n_embd() {
        let (_read, draft) = open("q35m-me", &keys(5, Some(1)), &shaped());
        assert!(
            matches!(draft, Ok(InFile::Draft(_))),
            "hnorm of n_embd was refused: {draft:?}"
        );
        let mut wide = shaped();
        for row in &mut wide {
            if row.0 == "blk.4.nextn.hnorm.weight" {
                row.1 = vec![256];
            }
        }
        let err = refused("q35m-me-wide", &keys(5, Some(1)), &wide);
        assert!(err.contains("one stream norms 64 values, not 256"), "{err}");
    }

    #[test]
    fn d3_spec_mtp_is_one_layer_only_for_a_shaped_tail() {
        let (absent, absent_draft) = open("q35m-d3-abs", &keys(4, None), &trunk(vec![1]));
        assert!(absent.spec.mtp.is_empty());
        assert!(matches!(absent_draft, Ok(InFile::Absent)));

        let (plain, _) = open("q35m-d3-base", &keys(4, None), &trunk(vec![1]));
        let (with_stub, stub_draft) = open("q35m-d3-stub", &keys(5, Some(1)), &stub());
        assert!(matches!(stub_draft, Ok(InFile::Unshaped)));
        assert_eq!(with_stub.spec, plain.spec, "a stub is no layer of the spec");
        assert_eq!(with_stub.defaults, plain.defaults[1..]);
    }

    #[test]
    fn d3_a_count_other_than_one_is_refused_by_name() {
        let err = refused("q35m-n2", &keys(6, Some(2)), &trunk(vec![1]));
        assert!(
            err.contains("qwen35moe.nextn_predict_layers: is 2; one next-token layer is built"),
            "{err}"
        );
    }

    #[test]
    fn d3_a_gated_delta_stem_on_the_tail_is_refused_by_name() {
        let mut t = stub();
        t.push(("blk.4.ssm_a".to_string(), vec![1]));
        let err = refused("q35m-gdn", &keys(5, Some(1)), &t);
        assert!(
            err.contains("blk.4.ssm_a") && err.contains("full attention"),
            "{err}"
        );
    }

    #[test]
    fn d1_a_file_that_carries_its_own_embedding_or_head_is_refused_by_name() {
        let mut t = shaped();
        t.push(("blk.4.nextn.embed_tokens.weight".to_string(), vec![64, 2]));
        t.push((
            "blk.4.nextn.shared_head_head.weight".to_string(),
            vec![64, 2],
        ));
        let err = refused("q35m-own", &keys(5, Some(1)), &t);
        assert!(
            err.contains("borrows token_embd.weight")
                && err.contains("nextn.embed_tokens.weight")
                && err.contains("nextn.shared_head_head.weight"),
            "{err}"
        );
    }

    // PIN(2026-10-14): require named refusal errors; the former empty-mtp contract concealed invalid tails.
    /// A shaped tail the draft refuses fails the description by name.
    /// Absent, stripped and stub tails stay a successful read with no draft.
    #[test]
    fn d6_a_refused_tail_fails_the_description() {
        let mut gdn = stub();
        gdn.push(("blk.4.ssm_a".to_string(), vec![1]));
        let mut wide = shaped();
        for row in &mut wide {
            if row.0 == "blk.4.nextn.hnorm.weight" {
                row.1 = vec![256];
            }
        }
        for (tag, kv, tensors, needle) in [
            (
                "q35m-d6-n2",
                keys(6, Some(2)),
                trunk(vec![1]),
                "qwen35moe.nextn_predict_layers: is 2; one next-token layer is built",
            ),
            ("q35m-d6-gdn", keys(5, Some(1)), gdn, "blk.4.ssm_a"),
            (
                "q35m-d6-wide",
                keys(5, Some(1)),
                wide,
                "one stream norms 64 values, not 256",
            ),
        ] {
            // spec reads the tokenizer before the tail. open() carries the same pre.
            let path = header_shaped(
                tag,
                "qwen35moe",
                &kv,
                &[("tokenizer.ggml.pre", V::Str("qwen35"))],
                &tensors,
            );
            let split = gguf::Split::open(&path).expect("the synthetic header opens");
            let err = crate::arch::spec(&split)
                .map_or_else(|e| e.to_string(), |_| "accepted".to_string());
            drop(split);
            let _ = std::fs::remove_file(&path);
            assert!(err.contains(needle), "{tag}: {err}");
            if tag == "q35m-d6-gdn" {
                assert!(err.contains("full attention"), "{tag}: {err}");
            }
        }
    }

    #[test]
    fn d4_qwen35moe_has_an_in_file_rule() {
        let path = header_shaped("q35m-d4", "qwen35moe", &keys(5, Some(1)), &[], &shaped());
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        draft_usable(&split, None).expect("a shaped in-file draft can run");
        let named = draft_usable(&split, Some("other-checkpoint")).expect_err("not a sidecar");
        drop(split);
        let _ = std::fs::remove_file(&path);
        assert!(named.to_string().contains("other-checkpoint"), "{named}");

        let path = header_shaped(
            "q35m-d4-abs",
            "qwen35moe",
            &keys(4, None),
            &[],
            &trunk(vec![1]),
        );
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let err = draft_usable(&split, None)
            .expect_err("no layer")
            .to_string();
        drop(split);
        let _ = std::fs::remove_file(&path);
        assert!(
            err.contains("nextn_predict_layers") && !err.contains("no rule"),
            "{err}"
        );

        let path = header_shaped(
            "q35m-d4-strip",
            "qwen35moe",
            &keys(5, Some(1)),
            &[],
            &trunk(vec![1]),
        );
        let split = gguf::Split::open(&path).expect("the synthetic header opens");
        let err = draft_usable(&split, None)
            .expect_err("stripped")
            .to_string();
        drop(split);
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("stripped next-token layer"), "{err}");
    }
}
