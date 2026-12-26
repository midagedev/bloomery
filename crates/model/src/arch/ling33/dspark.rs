//! `bailingmoe3`'s DSpark draft: a `dflash` file whose blocks are latent-attention stages over a query
//! latent, each with a routed block of its own. The architecture string is shared with V4.1's draft
//! (hyper-connections, no kv latent, [`crate::arch::dspark`]), Mistral Large 4's (no query latent, a
//! dense block, [`crate::arch::mistrallarge4::dspark`]) and DFlash2's (grouped-query attention and a
//! selector, [`crate::arch::dflash2`]); the keys and tensors tell them apart ([`is_draft`]).
//!
//! The draft: `fc` projects the target's rows at `target_layers` (each `embedding_length` wide) and
//! `enc.output_norm` normalizes the projection. Every stage turns that row into its own latent, with no
//! norm of the stage before it (`attn_kv_a_mqa`; the RMS gain `attn_kv_a_norm` on the first
//! `kv_lora_rank` values, the rope on the last `rope.dimension_count`), at the row's position. A block of
//! `block_size` rows then runs through `block_count` stages: row 0 is the anchor token's embedding and the
//! rest the mask token's, both the target's. A stage is the target's latent attention without its indexer
//! (a query latent, the per-head up projections absorbed, a gate of one value a head), attending the
//! context rows inside the sliding window and every row of the block, which is not causal; then the
//! target's routed block (a sigmoid router with a selection bias, the best groups' best experts, one
//! shared expert) at the draft's own counts, with no clamp. `output_norm` precedes the target's output
//! projection. The head is V4.1's Markov one: `markov_w2 · markov_w1[prev]` added to a row's logits, the
//! row's id the argmax and the next row's `prev`; with `sample_from_anchor` the anchor row drafts the
//! first id. `conf_proj` over `[normed row | markov_w1[prev]]`, its bias and a sigmoid is the probability
//! that the target takes the id ([`runtime::dspark::confidence`]). The references are SGLang's
//! `BailingMoeV3DSparkModel` and vLLM's `dspark_mla`.
//!
//! The roped values stay in the checkpoint's neighbouring pairs, the order the kernels turn, so a load
//! moves no row.
//!
//! This module reads the file and does not run it: [`Hparams::read`] takes every key, [`tensors`] states
//! every tensor's shape and types, [`check`] holds the file to that statement and [`fit`] holds it to a
//! target; [`card_bytes`] states what the draft takes on the card before any load.

use std::num::NonZeroU64;

use gguf::{GgmlType, Split};
use runtime::dspark::{Context, DraftVocab, DsparkShape, HeadKind};

use super::batch::{ATTN_ROWS, FLASH_SEGMENTS, SEG_KEYS};
use super::hparams::Hparams as Target;
use super::names as stem;
use crate::arch::delta_mla::Mla;
use crate::arch::dspark::{
    DraftCardBytes, MASK_TOKEN, SCRATCH_ALLOWANCE, format_buffers, markov_rank, mask_token,
    target_layers,
};
use crate::arch::names::blk;
use crate::arch::noaux::{self, Experts};
use crate::arch::{
    DFLASH, finite_positive, is_dflash, known_keys, meta_bool, metadata, n_vocab, plain_rope,
    positive,
};
use crate::placement::{CardFormat, PlacementError, accepts, allocator_bytes, kernels};

/// Rows one block pass and one append group take, the row kernels' column bound: each stage's ring keeps
/// this many rows past the window.
pub const PASS_ROWS: usize = 8;

/// The keys that tell this file from the other `dflash` ones: both latents, and a router's groups.
const OWN: [&str; 3] = [
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "expert_group_count",
];

/// Every `dflash.` key [`Hparams::read`] reads but the routed block's ([`noaux::KEYS`]), by suffix.
const READ: &[&str] = &[
    "block_count",
    "context_length",
    "embedding_length",
    "vocab_size",
    "attention.head_count",
    "attention.key_length",
    "attention.value_length",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "block_size",
    "target_layers",
    "sample_from_anchor",
    "has_confidence_head",
];

/// Whether `split` is this family's draft.
#[must_use]
pub fn is_draft(split: &Split) -> bool {
    is_dflash(split)
        && OWN
            .iter()
            .all(|k| split.value(&split.arch_key(k)).is_some())
        && split.find(&names::markov_w1()).is_some()
}

/// The hyperparameters of a Ling 3.3 DSpark draft.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// `block_count`: the draft's stages.
    pub n_layer: usize,
    /// `embedding_length`: the draft's width, the target's too.
    pub n_embd: usize,
    /// `attention.head_count`.
    pub n_head: usize,
    /// A stage's attention widths; its `pe` values of a key are the roped ones.
    pub mla: Mla,
    /// `rope.freq_base`.
    pub rope_base: f32,
    /// `attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,
    /// `attention.sliding_window`: the past positions a block row attends.
    pub window: usize,
    /// `context_length`.
    pub n_ctx_train: usize,
    /// A stage's router, its groups and experts.
    pub experts: Experts,
    /// `block_size`: rows of one block, the anchor and `block_size - 1` masks.
    pub block_size: usize,
    /// `tokenizer.ggml.mask_token_id`: the token the block's rows past the anchor embed.
    pub mask_token: u32,
    /// `target_layers`: the target layers whose entering rows `fc` reads, in the order they are
    /// concatenated; the target's layer count is the row its last layer leaves.
    pub target_layers: Vec<usize>,
    /// `sample_from_anchor`: whether the anchor row drafts the first id.
    pub sample_from_anchor: bool,
    /// `vocab_size`, else the token list's length: the target's ids.
    pub n_vocab: usize,
    /// `markov_w1`'s row length, which no key states.
    pub markov_rank: usize,
}

impl Hparams {
    /// Every hyperparameter from `split`'s header. A missing or malformed key, a key this reader does not
    /// know, a file of another draft, and a value the draft's rule does not have (no confidence head, a
    /// scaled rope, a router that does not renormalize or keeps every group, a block of one row, a mask
    /// token past the vocabulary) are errors naming the key or tensor.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        if !is_draft(split) {
            return Err(PlacementError::Metadata {
                key: "architecture".to_string(),
                detail: format!(
                    "is {:?} without {} or {}: not a {DFLASH:?} draft of two latents and routed experts",
                    split.architecture(),
                    OWN.map(|k| split.arch_key(k)).join(", "),
                    names::markov_w1()
                ),
            });
        }
        known_keys(split, &[READ, noaux::KEYS].concat())?;
        plain_rope(split)?;
        let mla = Mla::read(split)?;
        let value = positive(split, "attention.value_length")?;
        if value != mla.head_v {
            let detail = format!("is {value}, not value_length_mla {}", mla.head_v);
            return Err(metadata(split, "attention.value_length", detail));
        }
        // The file states no line a default would fill in: a key this reader took one for is refused.
        let mut defaults = Vec::new();
        let experts = Experts::read_grouped(split, &mut defaults)?;
        if let Some(line) = defaults.first() {
            return Err(metadata(split, "expert_gating_func", line.clone()));
        }
        if experts.groups.is_none() || !experts.weights_norm {
            let (key, detail) = if experts.weights_norm {
                (
                    "expert_group_used_count",
                    "keeps every group; the draft's router drops some",
                )
            } else {
                (
                    "expert_weights_norm",
                    "is false; the draft's router divides the kept weights by their sum",
                )
            };
            return Err(metadata(split, key, detail));
        }
        if !meta_bool(split, "has_confidence_head")? {
            let detail = "is false; a proposal's length is read from the confidence head";
            return Err(metadata(split, "has_confidence_head", detail));
        }
        let block_size = positive(split, "block_size")?;
        if block_size < 2 {
            return Err(metadata(split, "block_size", "is 1: no row to draft"));
        }
        let (n_vocab, mask_token) = (n_vocab(split)?, mask_token(split)?);
        if mask_token as usize >= n_vocab {
            return Err(PlacementError::Metadata {
                key: MASK_TOKEN.to_string(),
                detail: format!("is {mask_token}, past the vocabulary's {n_vocab} ids"),
            });
        }
        Ok(Hparams {
            n_layer: positive(split, "block_count")?,
            n_embd: positive(split, "embedding_length")?,
            n_head: positive(split, "attention.head_count")?,
            mla,
            rope_base: finite_positive(split, "rope.freq_base")?,
            rms_eps: finite_positive(split, "attention.layer_norm_rms_epsilon")?,
            window: positive(split, "attention.sliding_window")?,
            n_ctx_train: positive(split, "context_length")?,
            experts,
            block_size,
            mask_token,
            target_layers: target_layers(split)?,
            sample_from_anchor: meta_bool(split, "sample_from_anchor")?,
            n_vocab,
            markov_rank: markov_rank(split)?,
        })
    }

    /// Values of one context row before `fc`: every tap's row, in `target_layers` order.
    #[must_use]
    pub fn fc_in(&self) -> usize {
        self.target_layers.len() * self.n_embd
    }

    /// The rows of a stage's ring: the window, and a pass's own past it.
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        self.window + PASS_ROWS
    }

    /// The most context rows one append takes: the window in whole groups.
    #[must_use]
    pub fn append_rows(&self) -> usize {
        self.window.div_ceil(PASS_ROWS) * PASS_ROWS
    }
}

/// The geometry the common draft owner runs this file at. Pass the result to `DsparkShape::check` before
/// use.
#[must_use]
pub fn shape(hp: &Hparams) -> DsparkShape {
    DsparkShape {
        block: hp.block_size,
        row0_drafts: hp.sample_from_anchor,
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

/// The model-level tensor names; a stage's are the target family's under `blk.{l}.` ([`tensors`]).
pub mod names {
    pub use crate::arch::dspark::names::{
        conf_proj, enc_output_norm, fc, markov_w1, markov_w2, output_norm,
    };

    /// `conf_proj.bias`: the confidence score's bias.
    #[must_use]
    pub fn conf_proj_b() -> String {
        "conf_proj.bias".to_string()
    }
}

/// The types a tensor may have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// A gain, a bias, the router, the confidence projection: f32.
    F32,
    /// A matrix a row kernel reads: Q8_0.
    Q8_0,
    /// A Markov table: BF16, the form the loop's kernel widens.
    Bf16,
    /// A gate or an up stack of the routed experts: a type the resident card leg runs.
    GateUp,
    /// The down stack beside them.
    Down,
}

impl Ty {
    fn takes(self, ty: GgmlType) -> bool {
        match self {
            Ty::F32 => ty == GgmlType::F32,
            Ty::Q8_0 => ty == GgmlType::Q8_0,
            Ty::Bf16 => ty == GgmlType::BF16,
            Ty::GateUp => accepts::planes_leg_gate_up(ty),
            Ty::Down => accepts::resident_down_runs(ty) || kernels::card_planes_runs(ty),
        }
    }

    /// The types in a refusal's words.
    const fn words(self) -> &'static str {
        match self {
            Ty::F32 => "F32",
            Ty::Q8_0 => "Q8_0",
            Ty::Bf16 => "BF16",
            Ty::GateUp => "a gate or up type the resident card leg runs",
            Ty::Down => "a down type the resident card leg runs",
        }
    }
}

/// A tensor the draft reads: its name, its shape in ggml's order, and the types it may have.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: Ty,
}

/// What a stage's tensor of `stem` is read as.
fn stage_ty(stem: &str) -> Ty {
    match stem {
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => Ty::GateUp,
        "ffn_down_exps.weight" => Ty::Down,
        "ffn_gate_inp.weight" | "exp_probs_b.bias" => Ty::F32,
        s if s.ends_with("_norm.weight") => Ty::F32,
        _ => Ty::Q8_0,
    }
}

/// Every tensor of the draft, stage by stage and then the model-level ones, with the shapes `hp` implies.
#[must_use]
pub fn tensors(hp: &Hparams) -> Vec<Tensor> {
    let u = |v: usize| v as u64;
    let (e, h) = (u(hp.n_embd), u(hp.n_head));
    let mut out = Vec::new();
    for l in 0..hp.n_layer {
        let mut stage = hp.mla.dims(e, h).to_vec();
        for (stem, dims) in &mut stage {
            // One gate value a head, as the target's.
            if *stem == "attn_gate.weight" {
                *dims = vec![e, h];
            }
        }
        stage.push(("ffn_norm.weight", vec![e]));
        stage.extend(hp.experts.dims(e));
        out.extend(stage.into_iter().map(|(stem, dims)| Tensor {
            name: blk(l, stem),
            dims,
            ty: stage_ty(stem),
        }));
    }
    let (rank, vocab) = (u(hp.markov_rank), u(hp.n_vocab));
    let t = |name: String, dims: Vec<u64>, ty: Ty| Tensor { name, dims, ty };
    out.extend([
        t(names::fc(), vec![u(hp.fc_in()), e], Ty::Q8_0),
        t(names::enc_output_norm(), vec![e], Ty::F32),
        t(names::output_norm(), vec![e], Ty::F32),
        t(names::markov_w1(), vec![rank, vocab], Ty::Bf16),
        t(names::markov_w2(), vec![rank, vocab], Ty::Bf16),
        t(names::conf_proj(), vec![e + rank, 1], Ty::F32),
        t(names::conf_proj_b(), vec![1], Ty::F32),
    ]);
    out
}

/// Hold `split` to [`tensors`]: every stated tensor present with its shape and a type it may have, and no
/// tensor the statement does not name. Each mismatch is an error naming the tensor. Dims are held in the
/// `ggml_n_dims` form: a writer may leave the confidence row's unit dim out.
pub fn check(split: &Split, hp: &Hparams) -> Result<(), PlacementError> {
    let stated = tensors(hp);
    let bad = |name: &str, detail: String| PlacementError::Tensor {
        name: name.to_string(),
        detail,
    };
    for s in &stated {
        let (_, t) = split
            .find(&s.name)
            .ok_or_else(|| bad(&s.name, "is not in the file".to_string()))?;
        if gguf::ggml_n_dims(&t.dims) != gguf::ggml_n_dims(&s.dims) {
            return Err(bad(
                &s.name,
                format!(
                    "has dims {:?}; the hyperparameters imply {:?}",
                    t.dims, s.dims
                ),
            ));
        }
        if !s.ty.takes(t.ty) {
            return Err(bad(
                &s.name,
                format!("is {}; this reader takes {}", t.ty, s.ty.words()),
            ));
        }
    }
    if let Some((_, t)) = split
        .iter_tensors()
        .find(|(_, t)| !stated.iter().any(|s| s.name == t.name))
    {
        return Err(bad(
            &t.name,
            "is in the file but not in the draft's statement".to_string(),
        ));
    }
    Ok(())
}

/// Refuse a file whose gains are full of zeros, by the first such tensor's name. A trained gain is no zero; a
/// file written with holes has them by the page. The publisher's upload of 2026-12-25 is one (a fifth of its
/// pages, 63 % of the final norm), and a draft made of it runs and is right one time in ten.
pub fn whole(split: &Split, hp: &Hparams) -> Result<(), PlacementError> {
    for t in tensors(hp) {
        if !t.name.ends_with("_norm.weight") {
            continue;
        }
        let bad = |detail: String| PlacementError::Tensor {
            name: t.name.clone(),
            detail,
        };
        let bytes = split.data(&t.name).map_err(|e| bad(e.to_string()))?;
        let (gains, _) = bytes.as_chunks::<4>();
        let zeros = holes(gains);
        if zeros * 64 > gains.len() {
            return Err(bad(format!(
                "holds {zeros} zeros in {} gains: the checkpoint this file was made of is damaged, make it of a \
                 whole one (docs/quantize.md)",
                gains.len()
            )));
        }
    }
    Ok(())
}

/// The f32 values of `gains` that are zero.
fn holes(gains: &[[u8; 4]]) -> usize {
    gains
        .iter()
        .filter(|b| f32::from_le_bytes(**b) == 0.0)
        .count()
}

/// Hold the draft `hp` to the target `target` it would draft for: the same stream width, the same ids, and
/// every tapped row inside the target. The first disagreement is refused by name.
pub fn fit(hp: &Hparams, target: &Target) -> Result<(), PlacementError> {
    let off = |suffix: &str, detail: String| PlacementError::Metadata {
        key: format!("{DFLASH}.{suffix}"),
        detail,
    };
    if hp.n_embd != target.n_embd {
        return Err(off(
            "embedding_length",
            format!("is {}, the target's stream is {}", hp.n_embd, target.n_embd),
        ));
    }
    if hp.n_vocab != target.n_vocab {
        return Err(off(
            "vocab_size",
            format!("is {}, the target has {} ids", hp.n_vocab, target.n_vocab),
        ));
    }
    if let Some(&l) = hp.target_layers.iter().find(|&&l| l > target.n_layer) {
        return Err(off(
            "target_layers",
            format!("names layer {l}, the target has {} layers", target.n_layer),
        ));
    }
    Ok(())
}

/// Whether a load uploads the tensor with the stages' weights, in the file's order: every tensor of a
/// stage. The owner's are made after them, one at a time.
#[must_use]
pub fn of_stage(name: &str) -> bool {
    name.starts_with("blk.")
}

/// The draft's resident bytes on a card of allocation granule `granule`, before any load: `split`, held to
/// [`check`], in the load's order (the stages' tensors in the file's order, `fc` and its norm, the head's
/// norm, the Markov tables, then the rings) through the plan's allocator model, and the scratch: the
/// working buffers ([`working_bytes`]) beside [`SCRATCH_ALLOWANCE`]. The confidence head is read on the
/// host and the target's output matrix in place, so neither is here. A type the load has no card buffers
/// for is refused by name.
pub fn card_bytes(split: &Split, granule: NonZeroU64) -> Result<DraftCardBytes, PlacementError> {
    let hp = Hparams::read(split)?;
    check(split, &hp)?;
    let rows_of = |dims: &[u64]| dims.iter().skip(1).product::<u64>();
    let mut weights: Vec<u64> = Vec::new();
    for (_, t) in split.iter_tensors().filter(|(_, t)| of_stage(&t.name)) {
        let format = t.ty.card().layout;
        weights.extend(format_buffers(
            &t.name,
            format,
            t.ty,
            &t.dims,
            rows_of(&t.dims),
        )?);
    }
    let own = [
        (names::fc(), CardFormat::Q8_0Planes),
        (names::enc_output_norm(), CardFormat::F32),
        (names::output_norm(), CardFormat::F32),
    ];
    for (name, format) in own {
        let (_, t) = split.find(&name).ok_or_else(|| PlacementError::Tensor {
            name: name.clone(),
            detail: "is not in the file".to_string(),
        })?;
        weights.extend(format_buffers(
            &name,
            Some(format),
            t.ty,
            &t.dims,
            rows_of(&t.dims),
        )?);
    }
    // The Markov tables stay in their BF16 values, two to a word.
    let table = 2 * (hp.markov_rank * hp.n_vocab) as u64;
    weights.extend([table; 2]);
    let rings = vec![ring_bytes(&hp); hp.n_layer];
    let (w, kv): (u64, u64) = (weights.iter().sum(), rings.iter().sum());
    let taken = allocator_bytes(granule, weights.into_iter().chain(rings));
    Ok(DraftCardBytes {
        weights: w,
        kv,
        rounding: taken - w - kv,
        scratch: SCRATCH_ALLOWANCE + working_bytes(&hp),
    })
}

/// A stage's ring, 2 bytes a value.
fn ring_bytes(hp: &Hparams) -> u64 {
    (hp.ring_rows() * hp.mla.row() * 2) as u64
}

/// The host bytes of a mark of the draft's context (`DraftLayers::mark`): every stage's ring as it stands.
#[must_use]
pub fn mark_bytes(hp: &Hparams) -> u64 {
    ring_bytes(hp) * hp.n_layer as u64
}

/// The working buffers whose size grows with the window or the vocabulary, 4 bytes a value: the common
/// owner's (the window's rows and their tapped inbox, a group of `fc`'s), the append's positions, the
/// attention's list, the value and `(max, sum)` partials of every segment its launch cuts a query row into,
/// and the head's logits. What is a few rows wide is left to
/// [`SCRATCH_ALLOWANCE`]: a load holds its working buffers to the sum of both
/// ([`DraftCardBytes::check_held`]).
#[must_use]
pub fn working_bytes(hp: &Hparams) -> u64 {
    let (rows, cap) = (PASS_ROWS, hp.append_rows());
    let owner = cap * hp.n_embd + rows * hp.n_embd + cap * hp.fc_in() + 1;
    let append = cap * (hp.mla.pe + 1);
    let lists = hp.block_size * hp.ring_rows();
    let segments = if hp.ring_rows() as u64 <= SEG_KEYS {
        1
    } else {
        FLASH_SEGMENTS
    };
    let partials = ATTN_ROWS as u64 * hp.n_head as u64 * segments * (hp.mla.kv_lora + 2) as u64;
    let logits = rows * hp.n_vocab;
    4 * ((owner + append + lists + logits) as u64 + partials)
}

/// A stage's tensor names: what the card's sites are loaded under.
pub mod stage {
    pub use super::stem::{
        attn_gate, attn_k_b, attn_kv_a_mqa, attn_kv_a_norm, attn_norm, attn_output, attn_q_a,
        attn_q_a_norm, attn_q_b, attn_v_b, exp_probs_b, ffn_down_shexp, ffn_gate_inp,
        ffn_gate_shexp, ffn_norm, ffn_up_shexp,
    };
    pub use crate::arch::names::routed_stacks;
}

#[cfg(test)]
mod tests {
    use gguf::Split;

    use super::{
        Hparams, SCRATCH_ALLOWANCE, Tensor, Ty, card_bytes, check, fit, holes, is_draft,
        mark_bytes, names, shape, tensors, whole, working_bytes,
    };
    use crate::arch::delta_mla::Mla;
    use crate::arch::models::RouterGroups;
    use crate::arch::noaux::Experts;
    use crate::arch::synthetic::{self, Ty as Written, V};
    use crate::placement::workstation::GRANULE;

    /// The draft the checkpoint's publisher ships.
    fn real() -> Hparams {
        Hparams {
            n_layer: 3,
            n_embd: 4096,
            n_head: 64,
            mla: Mla {
                q_lora: 1536,
                kv_lora: 512,
                head_k: 192,
                head_v: 128,
                pe: 64,
            },
            rope_base: 2e7,
            rms_eps: 1e-6,
            window: 2048,
            n_ctx_train: 1_048_576,
            experts: Experts {
                n_expert: 128,
                n_used: 4,
                ff: 1280,
                n_shared: 1,
                shared_width: 1280,
                weights_scale: 2.5,
                weights_norm: true,
                groups: Some(RouterGroups { count: 8, used: 4 }),
            },
            block_size: 5,
            mask_token: 156_894,
            target_layers: vec![56, 64, 72],
            sample_from_anchor: true,
            n_vocab: 157_184,
            markov_rank: 256,
        }
    }

    /// A draft small enough to write: every first dim whole blocks of its type.
    fn tiny() -> Hparams {
        Hparams {
            n_layer: 2,
            n_embd: 256,
            n_head: 2,
            mla: Mla {
                q_lora: 64,
                kv_lora: 32,
                head_k: 40,
                head_v: 32,
                pe: 8,
            },
            window: 16,
            n_ctx_train: 4096,
            experts: Experts {
                n_expert: 16,
                n_used: 2,
                ff: 256,
                shared_width: 256,
                ..real().experts
            },
            mask_token: 95,
            target_layers: vec![1, 2],
            n_vocab: 96,
            markov_rank: 32,
            ..real()
        }
    }

    /// The statement holds the 64 tensors the publisher's file makes (its fused key-value projection split
    /// in two, its 384 experts stacked by projection), at the dims its shapes give.
    #[test]
    fn the_statement_is_the_publishers_file() {
        let t = tensors(&real());
        assert_eq!(t.len(), 3 * 19 + 7);
        let of = |name: &str| {
            let t = t.iter().find(|t| t.name == name);
            let t = t.unwrap_or_else(|| panic!("{name} not stated"));
            (t.dims.clone(), t.ty)
        };
        for (name, dims, ty) in [
            ("fc.weight", vec![12_288, 4096], Ty::Q8_0),
            ("blk.0.attn_q_a.weight", vec![4096, 1536], Ty::Q8_0),
            ("blk.0.attn_q_a_norm.weight", vec![1536], Ty::F32),
            ("blk.0.attn_q_b.weight", vec![1536, 12_288], Ty::Q8_0),
            ("blk.1.attn_kv_a_mqa.weight", vec![4096, 576], Ty::Q8_0),
            ("blk.1.attn_k_b.weight", vec![128, 512, 64], Ty::Q8_0),
            ("blk.1.attn_v_b.weight", vec![512, 128, 64], Ty::Q8_0),
            ("blk.2.attn_gate.weight", vec![4096, 64], Ty::Q8_0),
            ("blk.2.attn_output.weight", vec![8192, 4096], Ty::Q8_0),
            ("blk.2.ffn_gate_inp.weight", vec![4096, 128], Ty::F32),
            ("blk.2.exp_probs_b.bias", vec![128], Ty::F32),
            (
                "blk.2.ffn_up_exps.weight",
                vec![4096, 1280, 128],
                Ty::GateUp,
            ),
            (
                "blk.2.ffn_down_exps.weight",
                vec![1280, 4096, 128],
                Ty::Down,
            ),
            ("blk.2.ffn_down_shexp.weight", vec![1280, 4096], Ty::Q8_0),
            ("markov_w1.weight", vec![256, 157_184], Ty::Bf16),
            ("conf_proj.weight", vec![4352, 1], Ty::F32),
            ("conf_proj.bias", vec![1], Ty::F32),
        ] {
            assert_eq!(of(name), (dims, ty), "{name}");
        }
        // The publisher's file is 12,857,353,806 bytes: two for each of these values, two more for each of
        // the 384 F32 biases, and a 151,116-byte header.
        let values: u64 = t.iter().map(|t| t.dims.iter().product::<u64>()).sum();
        assert_eq!(values, 6_428_600_961);
        assert_eq!(12_857_353_806 - 2 * values - 2 * 384, 151_116);
    }

    #[test]
    fn the_real_shape_drafts_five_ids_from_the_anchor() {
        let s = shape(&real());
        assert_eq!(s.check(), Ok(()));
        assert_eq!((s.ids_per_block(), s.rows(3), s.first_row()), (5, 3, 0));
        assert_eq!((s.window, s.mask_id), (Some(2048), 156_894));
        assert_eq!(s.taps, [56, 64, 72]);
    }

    /// A mark is the three rings: 2,048 rows and a pass's 8, a latent of 512 and 64 roped values each.
    #[test]
    fn a_mark_is_the_rings_bytes() {
        assert_eq!(mark_bytes(&real()), 3 * 2_056 * (512 + 64) * 2);
    }

    /// The working buffers of the published draft: 139,952,292 B of rows, lists and logits, and 84,213,760 B of
    /// partials (512 query rows by 80 segments by 514 values). Without the partials a load on the card, which
    /// held 227,118,088 B, was refused by its own allowance. Mutant: the partials left out.
    #[test]
    fn the_partials_are_counted() {
        assert_eq!(working_bytes(&real()), 139_952_292 + 84_213_760);
        assert!(227_118_088 <= SCRATCH_ALLOWANCE + working_bytes(&real()));
    }

    fn keys(hp: &Hparams) -> Vec<(&'static str, V)> {
        let u = |v: usize| V::U32(u32::try_from(v).unwrap());
        let groups = hp.experts.groups.unwrap();
        vec![
            ("block_count", u(hp.n_layer)),
            ("context_length", u(hp.n_ctx_train)),
            ("embedding_length", u(hp.n_embd)),
            ("vocab_size", u(hp.n_vocab)),
            ("attention.head_count", u(hp.n_head)),
            ("attention.key_length", u(hp.mla.row())),
            ("attention.value_length", u(hp.mla.head_v)),
            ("attention.key_length_mla", u(hp.mla.head_k)),
            ("attention.value_length_mla", u(hp.mla.head_v)),
            ("attention.q_lora_rank", u(hp.mla.q_lora)),
            ("attention.kv_lora_rank", u(hp.mla.kv_lora)),
            ("attention.layer_norm_rms_epsilon", V::F32(hp.rms_eps)),
            ("attention.sliding_window", u(hp.window)),
            ("rope.dimension_count", u(hp.mla.pe)),
            ("rope.freq_base", V::F32(hp.rope_base)),
            ("expert_count", u(hp.experts.n_expert)),
            ("expert_used_count", u(hp.experts.n_used)),
            ("expert_feed_forward_length", u(hp.experts.ff)),
            ("expert_shared_count", u(hp.experts.n_shared)),
            ("expert_gating_func", V::U32(2)),
            ("expert_weights_scale", V::F32(hp.experts.weights_scale)),
            ("expert_weights_norm", V::Bool(hp.experts.weights_norm)),
            ("expert_group_count", u(groups.count.into())),
            ("expert_group_used_count", u(groups.used.into())),
            ("block_size", u(hp.block_size)),
            (
                "target_layers",
                V::I32s(hp.target_layers.iter().map(|&l| l as i32).collect()),
            ),
            ("sample_from_anchor", V::Bool(hp.sample_from_anchor)),
            ("has_confidence_head", V::Bool(true)),
        ]
    }

    /// What `f` says of a file of `stated`'s tensors under the tiny draft's keys as `edit` leaves them.
    fn with_file<T>(
        tag: &str,
        stated: &Hparams,
        edit: impl FnOnce(&mut Vec<(&'static str, V)>, &mut Vec<Tensor>),
        f: impl FnOnce(&Split) -> T,
    ) -> T {
        let (mut kv, mut t) = (keys(&tiny()), tensors(stated));
        edit(&mut kv, &mut t);
        let typed: Vec<_> = t
            .into_iter()
            .map(|t| {
                let ty = match t.ty {
                    Ty::F32 => Written::F32,
                    Ty::Q8_0 => Written::Q8_0,
                    Ty::Bf16 => Written::Bf16,
                    Ty::GateUp | Ty::Down => Written::Q4K,
                };
                (t.name, t.dims, ty)
            })
            .collect();
        let global = [("tokenizer.ggml.mask_token_id", V::U32(95))];
        let path = synthetic::header_typed(tag, "dflash", &kv, &global, &typed);
        let split = Split::open(&path).expect("open the synthetic draft");
        let _ = std::fs::remove_file(&path);
        f(&split)
    }

    /// A file of the statement reads back to the hyperparameters it was written from and passes the check;
    /// no other `dflash` reader takes it, and its card bytes are the buffers' own.
    #[test]
    fn a_file_of_the_statement_reads_and_checks() {
        with_file(
            "ling33dspark-ok",
            &tiny(),
            |_, _| {},
            |split| {
                assert!(is_draft(split));
                let hp = Hparams::read(split).expect("read the keys");
                assert_eq!(hp, tiny());
                check(split, &hp).expect("the statement's own file checks");
                assert!(crate::arch::dspark::DraftHparams::read(split).is_err());
                assert!(crate::arch::mistrallarge4::dspark::Hparams::read(split).is_err());
                assert!(crate::arch::dflash2::Hparams::read(split).is_err());
                let b = card_bytes(split, GRANULE).expect("card bytes");
                let conf = [names::conf_proj(), names::conf_proj_b()];
                let file: u64 = tensors(&hp)
                    .iter()
                    .filter(|t| !conf.contains(&t.name))
                    .map(|t| {
                        let n: u64 = t.dims.iter().product();
                        match t.ty {
                            Ty::F32 => 4 * n,
                            Ty::Q8_0 => n / 32 * 34,
                            Ty::Bf16 => 2 * n,
                            Ty::GateUp | Ty::Down => n / 256 * 144,
                        }
                    })
                    .sum();
                assert_eq!(b.weights, file);
                assert_eq!(b.kv, 2 * (16 + 8) * (32 + 8) * 2);
                assert_eq!(b.buffers() % GRANULE.get(), 0);
                assert_eq!(b.scratch, SCRATCH_ALLOWANCE + working_bytes(&hp));
            },
        );
    }

    /// A file of the statement whose data is all holes is refused by its first gain's name. Mutant: the check
    /// left out of the open, or a count of values that are not zero.
    #[test]
    fn a_file_with_holes_is_refused() {
        with_file(
            "ling33dspark-holes",
            &tiny(),
            |_, _| {},
            |split| {
                let e = whole(split, &tiny()).expect_err("a file of zeros");
                let e = e.to_string();
                assert!(e.contains("_norm.weight") && e.contains("damaged"), "{e}");
            },
        );
        let one = 1.0f32.to_le_bytes();
        assert_eq!(holes(&[one, [0; 4], one, (-0.0f32).to_le_bytes()]), 2);
    }

    /// A missing key, a key no rule here reads, and a value the draft's rule does not have are refused by
    /// the key's name.
    #[test]
    fn a_key_off_the_rule_is_named() {
        type Edit = (&'static str, Option<V>);
        let edits: [Edit; 11] = [
            ("block_size", None),
            ("block_size", Some(V::U32(1))),
            ("attention.sliding_window", None),
            ("attention.key_length", Some(V::U32(41))),
            ("attention.value_length", Some(V::U32(40))),
            ("has_confidence_head", Some(V::Bool(false))),
            ("expert_weights_norm", Some(V::Bool(false))),
            ("expert_group_used_count", Some(V::U32(8))),
            ("expert_gating_func", None),
            ("rope.scaling.type", Some(V::Str("yarn"))),
            ("swiglu_clamp_exp", Some(V::F32s(vec![10.0; 2]))),
        ];
        for (i, (key, value)) in edits.into_iter().enumerate() {
            let tag = format!("ling33dspark-key{i}");
            let edit = |kv: &mut Vec<(&'static str, V)>, _: &mut Vec<Tensor>| {
                kv.retain(|(k, _)| *k != key);
                kv.extend(value.map(|v| (key, v)));
            };
            let err = with_file(&tag, &tiny(), edit, |split| {
                Hparams::read(split).expect_err(key).to_string()
            });
            assert!(err.contains(key), "{key}: {err}");
        }
    }

    /// A tensor of another shape, one of a type no launch reads, one missing and one too many are refused
    /// by name.
    #[test]
    fn a_tensor_off_the_statement_is_named() {
        let of = |tag: &str, edit: fn(&mut Vec<Tensor>)| {
            with_file(
                tag,
                &tiny(),
                |_, t| edit(t),
                |split| check(split, &tiny()).expect_err(tag).to_string(),
            )
        };
        let e = of("ling33dspark-dims", |t| t[1].dims[1] = 32);
        assert!(
            e.contains("blk.0.attn_q_a.weight") && e.contains("dims"),
            "{e}"
        );
        let e = of("ling33dspark-type", |t| t[1].ty = Ty::Bf16);
        assert!(
            e.contains("blk.0.attn_q_a.weight") && e.contains("Q8_0"),
            "{e}"
        );
        let e = of("ling33dspark-none", |t| {
            t.retain(|t| t.name != "conf_proj.bias");
        });
        assert!(e.contains("conf_proj.bias"), "{e}");
        let e = of("ling33dspark-more", |t| {
            let more = Tensor {
                name: "blk.0.attn_k_b.scale".to_string(),
                ..t[0].clone()
            };
            t.push(more);
        });
        assert!(e.contains("blk.0.attn_k_b.scale"), "{e}");
    }

    /// A draft of another width, vocabulary or depth than the target's is refused by the key.
    #[test]
    fn a_draft_of_another_target_is_named() {
        let target = crate::arch::ling33::fixture::header::released();
        fit(&real(), &target).expect("the publisher's pair");
        type Edit = fn(&mut Hparams);
        let edits: [(&str, Edit); 3] = [
            ("embedding_length", |hp| hp.n_embd = 2048),
            ("vocab_size", |hp| hp.n_vocab = 157_185),
            ("target_layers", |hp| hp.target_layers[2] = 73),
        ];
        for (key, edit) in edits {
            let mut hp = real();
            edit(&mut hp);
            let e = fit(&hp, &target).expect_err(key).to_string();
            assert!(e.contains(key), "{key}: {e}");
        }
    }
}
