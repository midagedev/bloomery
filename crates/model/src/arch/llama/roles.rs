//! The role of every tensor in a dense llama file, by exact name: the three
//! model-level names, then the per-layer stems. There is no prefix rule and no
//! catch-all: a name the table does not hold — an output or FFN bias, a
//! merged `attn_qkv`, a router — fails the file with every such name listed,
//! because this chain would not read it. The query's, key's and value's own
//! biases are held: a layer carries all three or none ([`QKV_BIAS`]). The rope's frequency factors are the
//! one model-level tensor beside the three: read once by the load, no step's
//! operand ([`rope_freqs_role`]). The tensors
//! the chain does read must all be in the file, at the dims the keys give; the
//! head is its own matrix when the file holds `output.weight` and the token
//! embedding when it does not (a head tied to it, which every reader of
//! [`Role::Head`] resolves the same way — no role of this table says which).

use gguf::Split;

use super::hparams::Hparams;
use crate::arch::classify::{Counts, block_stem, classify_with, model_level_role, rope_freqs_role};
use crate::arch::{dims_agree, names, refuse_tensor_set};
use crate::placement::{ModelTensors, PlacementError, Role};

/// The per-layer stems every layer carries.
const LAYER: [&str; 9] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// The per-head q and k norms a layer carries both of or neither: the
/// description's `qk_norm`.
const QK_NORM: [&str; 2] = ["attn_q_norm.weight", "attn_k_norm.weight"];

/// The query's, key's and value's own biases a layer carries all three of or none: a projection's
/// output plus one value per row, added before the head norm and the rope.
const QKV_BIAS: [&str; 3] = ["attn_q.bias", "attn_k.bias", "attn_v.bias"];

/// The role of a per-layer stem.
fn layer_role(stem: &str) -> Option<Role> {
    match stem {
        "attn_norm.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
        | "attn_output.weight" | "attn_q_norm.weight" | "attn_k_norm.weight" | "attn_q.bias"
        | "attn_k.bias" | "attn_v.bias" => Some(Role::Attention),
        "ffn_norm.weight" => Some(Role::FfnNorm),
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => Some(Role::DenseFfn),
        _ => None,
    }
}

/// A tensor's role and its layer, when a table holds its name.
pub(crate) type Claim = Option<(Role, Option<usize>)>;

/// A tensor's role and layer by its name; `None` when the table does not
/// hold it, or its layer is past `n_layer`.
fn role(name: &str, n_layer: usize) -> Claim {
    if let Some(model_level) = model_level_role(name).or_else(|| rope_freqs_role(name)) {
        return Some(model_level);
    }
    let (layer, stem) = block_stem(name, n_layer)?;
    layer_role(stem).map(|r| (r, Some(layer)))
}

/// Every tensor of `split` with its role and header facts, and the model's
/// layer count from `hp`, the file's [`Hparams`]; no expert.
pub(crate) fn classify(split: &Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    classify_and(split, hp, |_, _| None)
}

/// [`classify`] for a family whose files hold tensors past the trunk's: `more` names the role of
/// one the table does not hold, given the table itself.
pub(crate) fn classify_and(
    split: &Split,
    hp: &Hparams,
    more: impl Fn(&str, &dyn Fn(&str) -> Claim) -> Claim,
) -> Result<ModelTensors, PlacementError> {
    let trunk = |name: &str| role(name, hp.n_layer);
    let tensors = classify_with(
        split,
        |name| trunk(name).or_else(|| more(name, &trunk)),
        Counts {
            layers: hp.n_layer,
            experts: 0,
            experts_used: 0,
        },
    )?;
    require(split, hp)?;
    Ok(tensors)
}

/// The dims of one layer's tensors as the keys give them, ggml order.
fn layer_dims(hp: &Hparams) -> Vec<(&'static str, Vec<u64>)> {
    let e = hp.n_embd as u64;
    let ff = hp.n_ff as u64;
    let q = (hp.n_head * hp.head_dim) as u64;
    let kv = (hp.n_head_kv * hp.head_dim) as u64;
    let d = hp.head_dim as u64;
    vec![
        ("attn_norm.weight", vec![e]),
        ("attn_q.weight", vec![e, q]),
        ("attn_k.weight", vec![e, kv]),
        ("attn_v.weight", vec![e, kv]),
        ("attn_output.weight", vec![q, e]),
        ("attn_q_norm.weight", vec![d]),
        ("attn_k_norm.weight", vec![d]),
        ("attn_q.bias", vec![q]),
        ("attn_k.bias", vec![kv]),
        ("attn_v.bias", vec![kv]),
        ("ffn_norm.weight", vec![e]),
        ("ffn_gate.weight", vec![e, ff]),
        ("ffn_up.weight", vec![e, ff]),
        ("ffn_down.weight", vec![ff, e]),
    ]
}

/// Every tensor the chain reads is in the file, a layer's q and k norms come
/// as a pair and its q, k and v biases as a triple, and every tensor has the dims the keys give it; the first tensor
/// that is not so, by name. `output.weight` is not among the tensors demanded:
/// a file without it has its head tied to the token embedding, which the
/// readers of [`Role::Head`] resolve, so the dims check passes it by the same
/// rule.
fn require(split: &Split, hp: &Hparams) -> Result<(), PlacementError> {
    let missing: Vec<String> = [names::token_embd(), names::output_norm()]
        .into_iter()
        .chain((0..hp.n_layer).flat_map(|l| LAYER.map(|stem| names::blk(l, stem))))
        .filter(|name| split.find(name).is_none())
        .collect();
    refuse_tensor_set(&missing, &[], "a dense llama trunk needs", "")?;
    for l in 0..hp.n_layer {
        let [q, k] = QK_NORM.map(|stem| names::blk(l, stem));
        let (has_q, has_k) = (split.find(&q).is_some(), split.find(&k).is_some());
        if has_q != has_k {
            let (present, absent) = if has_q { (q, k) } else { (k, q) };
            return Err(PlacementError::Tensor {
                name: absent,
                detail: format!(
                    "is not in the file, and {present} is; a per-head q/k norm is both \
                     tensors or neither"
                ),
            });
        }
    }
    for l in 0..hp.n_layer {
        let names = QKV_BIAS.map(|stem| names::blk(l, stem));
        let held: Vec<bool> = names.iter().map(|n| split.find(n).is_some()).collect();
        if let (Some(present), Some(absent)) =
            (held.iter().position(|&h| h), held.iter().position(|&h| !h))
        {
            return Err(PlacementError::Tensor {
                name: names[absent].clone(),
                detail: format!(
                    "is not in the file, and {} is; a layer's q, k and v biases are all three \
                     tensors or none",
                    names[present]
                ),
            });
        }
    }
    dims_agree(
        split,
        hp.n_embd,
        hp.n_vocab,
        (0..hp.n_layer).map(|_| layer_dims(hp)),
    )
}

#[cfg(test)]
mod tests {
    use super::{LAYER, QK_NORM, QKV_BIAS, role};
    use crate::placement::Role;

    /// Every name of the table has its role on its layer; a name the table
    /// does not hold, or a layer past the model, has none, so `classify`
    /// lists it. PIN(2026-11-02): `attn_q.bias`, `attn_k.bias` and `attn_v.bias` hold a role, was
    /// none: a Qwen2 folder's projections carry them, and the chain plans them
    /// (`spec::tests::qkv_bias_is_the_tensors_triple` holds the pairing); `attn_qkv.bias`,
    /// `attn_output.bias` and the FFN's stay unread. Mutant: the bias arm of `layer_role`
    /// dropped (the loop over `QKV_BIAS`).
    #[test]
    fn the_table_is_exact() {
        assert_eq!(
            role("token_embd.weight", 52),
            Some((Role::TokenEmbedding, None))
        );
        assert_eq!(role("output.weight", 52), Some((Role::Head, None)));
        assert_eq!(role("output_norm.weight", 52), Some((Role::Head, None)));
        assert_eq!(role("rope_freqs.weight", 52), Some((Role::Unread, None)));
        for stem in LAYER.into_iter().chain(QK_NORM).chain(QKV_BIAS) {
            let name = format!("blk.51.{stem}");
            assert!(
                matches!(role(&name, 52), Some((_, Some(51)))),
                "{name} has no role"
            );
        }
        assert_eq!(
            role("blk.3.ffn_norm.weight", 52),
            Some((Role::FfnNorm, Some(3)))
        );
        assert_eq!(
            role("blk.3.ffn_down.weight", 52),
            Some((Role::DenseFfn, Some(3)))
        );
        for name in [
            "blk.52.attn_q.weight",
            "blk.52.attn_q.bias",
            "blk.0.attn_qkv.weight",
            "blk.0.attn_qkv.bias",
            "blk.0.attn_output.bias",
            "blk.0.ffn_up.bias",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.post_attention_norm.weight",
            "output.bias",
        ] {
            assert_eq!(role(name, 52), None, "{name}");
        }
    }
}
