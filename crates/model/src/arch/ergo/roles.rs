//! The role of every tensor in an `ergo` file, by stem and by its layer's kind; the stem groups
//! the tensor-set check, the shape check and the classification share. Every layer carries the
//! same attention block (under its spelling of the q, k and v projections, [`Qkv`]) and the same
//! feed-forward mix vectors; its feed-forward side is the dense block or the routed mixture, as
//! `leading_dense_block_count` says. Every stem is required: `src/models/ergo.cpp` creates each
//! with no `TENSOR_NOT_REQUIRED`. The branch's post norm and residual scale sit with their
//! sublayer, Muse Spark's placement (the attention's on the mixer's rows, the feed-forward's with
//! the pre-FFN norm); the per-expert output norm is the router's, a table whose rows the picked
//! experts gather on the layer's card; the shared expert's output norm is a norm gain of the
//! feed-forward side, with that side's other vectors (an expert's weights it is not).

use crate::arch::classify::{Counts, classify_with, model_level_role};
use crate::arch::stems::{SELECTION_BIAS, Stem, req};
use crate::placement::{ModelTensors, PlacementError, Role};

use super::hparams::Hparams;
use super::names::{self, Qkv};

/// A trunk layer's feed-forward side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The dense block: `ffn_up`, `ffn_down`, no gate.
    Dense,
    /// The routed mixture: the router and its bias, the stacks, the per-expert output norm, the
    /// shared expert and its output norm.
    Routed,
}

impl Kind {
    /// The side as a refusal names it.
    pub(super) const fn what(self) -> &'static str {
        match self {
            Kind::Dense => "dense",
            Kind::Routed => "routed",
        }
    }

    /// The stems of its own a layer of this kind carries none of, as a refusal names them.
    pub(super) const fn lacks(self) -> &'static str {
        match self {
            Kind::Dense => "ffn_up.weight, ffn_down.weight",
            Kind::Routed => "the routed block's stems",
        }
    }
}

const ATTENTION_FUSED: &[Stem] = &[
    req("attn_norm.weight", Role::Attention),
    req(names::ATTENTION_QKV, Role::Attention),
    req("attn_q_norm.weight", Role::Attention),
    req("attn_k_norm.weight", Role::Attention),
    req("attn_output.weight", Role::Attention),
    req(names::POST_ATTENTION_NORM, Role::Attention),
    req(names::ATTENTION_RESID_SCALE, Role::Attention),
];

const ATTENTION_SPLIT: &[Stem] = &[
    req("attn_norm.weight", Role::Attention),
    req("attn_q.weight", Role::Attention),
    req("attn_k.weight", Role::Attention),
    req("attn_v.weight", Role::Attention),
    req("attn_q_norm.weight", Role::Attention),
    req("attn_k_norm.weight", Role::Attention),
    req("attn_output.weight", Role::Attention),
    req(names::POST_ATTENTION_NORM, Role::Attention),
    req(names::ATTENTION_RESID_SCALE, Role::Attention),
];

/// The feed-forward branch's own vectors, every layer's.
const MIX: &[Stem] = &[
    req("ffn_norm.weight", Role::FfnNorm),
    req(names::POST_FFW_NORM, Role::FfnNorm),
    req(names::FFN_RESID_SCALE, Role::FfnNorm),
];

const DENSE: &[Stem] = &[
    req("ffn_up.weight", Role::DenseFfn),
    req("ffn_down.weight", Role::DenseFfn),
];

const ROUTED: &[Stem] = &[
    req("ffn_gate_inp.weight", Role::Router),
    req(SELECTION_BIAS, Role::Router),
    req("ffn_up_exps.weight", Role::RoutedExperts),
    req("ffn_down_exps.weight", Role::RoutedExperts),
    req(names::FFN_POST_EXP_NORM, Role::Router),
    req("ffn_up_shexp.weight", Role::SharedExpert),
    req("ffn_down_shexp.weight", Role::SharedExpert),
    req(names::FFN_POST_SHEXP_NORM, Role::FfnNorm),
];

/// The stem groups a layer of kind `kind` carries under the spelling `qkv`.
pub(super) fn groups(kind: Kind, qkv: Qkv) -> Vec<&'static [Stem]> {
    let attention = match qkv {
        Qkv::Fused => ATTENTION_FUSED,
        Qkv::Split => ATTENTION_SPLIT,
    };
    match kind {
        Kind::Dense => vec![attention, MIX, DENSE],
        Kind::Routed => vec![attention, MIX, ROUTED],
    }
}

/// The stems of the feed-forward side `kind` alone, which the other side carries none of.
pub(super) fn side(kind: Kind) -> &'static [Stem] {
    match kind {
        Kind::Dense => DENSE,
        Kind::Routed => ROUTED,
    }
}

/// How layer `l` spells its q, k and v projections: `Some` where the file settles it. A layer
/// carrying the fused stack beside any of the three tensors is refused by name (one spelling a
/// layer: the reference's loader takes the stack when it is there and never the three then, so
/// which the step reads would be the reader's guess); a layer carrying one or two of the three is
/// `Split`, and the tensor-set check names the ones it lacks.
pub(super) fn qkv_of(split: &gguf::Split, l: usize) -> Result<Option<Qkv>, PlacementError> {
    let has = |stem: &str| split.find(&format!("blk.{l}.{stem}")).is_some();
    let split_stems = ["attn_q.weight", "attn_k.weight", "attn_v.weight"];
    let fused = has(names::ATTENTION_QKV);
    let parts: Vec<&str> = split_stems.iter().copied().filter(|s| has(s)).collect();
    if fused && !parts.is_empty() {
        return Err(PlacementError::Tensor {
            name: format!("blk.{l}.{}", parts[0]),
            detail: format!(
                "is in the file beside blk.{l}.{}: a layer spells its q, k and v projections one \
                 way, the fused stack or the three tensors",
                names::ATTENTION_QKV
            ),
        });
    }
    Ok(match (fused, parts.is_empty()) {
        (true, _) => Some(Qkv::Fused),
        (false, true) => None,
        (false, false) => Some(Qkv::Split),
    })
}

/// The one spelling of the q, k and v projections over the trunk, refused by name naming the
/// first layer that spells them another way.
pub(super) fn qkv_over(split: &gguf::Split, layers: usize) -> Result<Qkv, PlacementError> {
    let mut of: Option<(usize, Qkv)> = None;
    for l in 0..layers {
        let Some(qkv) = qkv_of(split, l)? else {
            continue;
        };
        match of {
            None => of = Some((l, qkv)),
            Some((first, had)) if had != qkv => {
                return Err(PlacementError::Tensor {
                    name: names::attn_qkv(l),
                    detail: format!(
                        "is in the file, and layer {first} spells its q, k and v projections {}: \
                         this reader reads one spelling over the trunk",
                        had.what()
                    ),
                });
            }
            _ => {}
        }
    }
    of.map(|(_, qkv)| qkv).ok_or_else(|| PlacementError::Tensor {
        name: names::attn_qkv(0),
        detail: format!(
            "is not in the file, nor are the three tensors of any of the {layers} layers: a layer \
             carries attn_qkv.weight, or attn_q.weight, attn_k.weight and attn_v.weight"
        ),
    })
}

/// Every tensor of `split` with its role: the model-level three, and each trunk layer's stems by
/// its kind and the trunk's one spelling ([`Hparams::qkv`]). A name no layer's groups hold fails
/// the file with every such name listed.
pub(super) fn classify(split: &gguf::Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    classify_with(
        split,
        |name| {
            model_level_role(name).or_else(|| {
                let (l, stem) = crate::arch::classify::block_stem(name, hp.layers)?;
                let kind = if l < hp.dense_lead {
                    Kind::Dense
                } else {
                    Kind::Routed
                };
                groups(kind, hp.qkv)
                    .iter()
                    .flat_map(|g| g.iter())
                    .find(|s| s.name == stem)
                    .map(|s| (s.role, Some(l)))
            })
        },
        Counts::new(hp.layers, hp.experts, hp.used),
    )
}

#[cfg(test)]
mod tests {
    use super::{Kind, Qkv, groups};
    use crate::arch::stems::required;

    /// No stem is listed twice over a layer's groups, and the two spellings share every stem but
    /// the projections. Mutants: a stem repeated in a table; the fused table keeping a split stem.
    #[test]
    fn a_layer_s_groups_list_each_stem_once() {
        for qkv in [Qkv::Fused, Qkv::Split] {
            for kind in [Kind::Dense, Kind::Routed] {
                let all: Vec<_> = groups(kind, qkv).iter().flat_map(|g| required(g)).collect();
                for (i, s) in all.iter().enumerate() {
                    assert!(!all[..i].contains(s), "{s} twice ({kind:?}, {qkv:?})");
                }
            }
        }
        let count = |qkv| {
            groups(Kind::Dense, qkv)
                .iter()
                .map(|g| g.len())
                .sum::<usize>()
        };
        assert_eq!(count(Qkv::Fused) + 2, count(Qkv::Split));
    }

    /// The fused spelling names the reference's stack and none of the three tensors; the split
    /// spelling the three and not the stack. (`qkv_of` and `qkv_over` are read against synthetic
    /// headers in `hparams`' tests.)
    #[test]
    fn the_spellings_name_disjoint_stems() {
        let fused: Vec<_> = groups(Kind::Routed, Qkv::Fused)
            .iter()
            .flat_map(|g| required(g))
            .collect();
        let split: Vec<_> = groups(Kind::Routed, Qkv::Split)
            .iter()
            .flat_map(|g| required(g))
            .collect();
        assert!(fused.contains(&"attn_qkv.weight") && !split.contains(&"attn_qkv.weight"));
        for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
            assert!(split.contains(&s) && !fused.contains(&s), "{s}");
        }
    }
}
