//! The role of every tensor in a Ling 3.3 file, by exact name: the three model-level names, then the
//! per-layer stems by the groups a layer's kind carries ([`stems_of`]: the full-rank delta mixer or the
//! latent one with its indexer, and a dense or routed feed-forward block), which the header reader's
//! tensor check reads too. A name the layer's kind does not hold (the second half of a low-rank decay
//! or gate, the other kind's stem, an indexer on a delta layer, a next-token tensor, a block past the
//! model) fails the file with every such name listed.

use gguf::Split;

use super::hparams::{Hparams, Kind};
use crate::arch::classify::{Counts, classify_with, role_by_layer};
use crate::arch::delta_mla::MLA;
use crate::arch::kda::FULL_RANK_STEMS;
use crate::arch::noaux;
use crate::arch::stems::{DENSE, Stem, req};
use crate::placement::{ModelTensor, ModelTensors, PlacementError, Role};

/// A latent layer's indexer: the query and key projections, the head weights, the key's LayerNorm and
/// the pooling compressor's gate and position table. The key pools itself, so there is no value
/// projection. Read every token on the layer's card beside the attention rows, so they sit with them.
pub(super) const INDEXER: &[Stem] = &[
    req("indexer.attn_q_b.weight", Role::Attention),
    req("indexer.attn_k.weight", Role::Attention),
    req("indexer.proj.weight", Role::Attention),
    req("indexer.k_norm.weight", Role::Attention),
    req("indexer.k_norm.bias", Role::Attention),
    req("indexer_compressor_gate.weight", Role::Attention),
    req("indexer_compressor_ape.weight", Role::Attention),
];

/// What a layer is: its mixer, and a dense (`true`) or routed feed-forward block.
pub(super) type LayerKind = (Kind, bool);

/// Every kind of layer a file may hold.
pub(super) const KINDS: [LayerKind; 4] = [
    (Kind::Kda, true),
    (Kind::Kda, false),
    (Kind::Csa, true),
    (Kind::Csa, false),
];

/// The stem groups a layer of `kind` carries.
pub(super) fn stems_of((mixer, dense): LayerKind) -> Vec<&'static [Stem]> {
    let ffn = if dense { DENSE } else { noaux::BLOCK };
    match mixer {
        Kind::Kda => vec![FULL_RANK_STEMS, ffn],
        Kind::Csa => vec![MLA, INDEXER, ffn],
    }
}

/// Every tensor of `split` with its role and header facts.
pub fn classify(split: &Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    let e = &hp.experts;
    let mut model = classify_with(
        split,
        |name| role_by_layer(name, hp.n_layer, |l| stems_of(hp.layer_kind(l))),
        Counts::new(hp.n_layer, e.n_expert, e.n_used),
    )?;
    model.bf16_words = bf16_words;
    Ok(model)
}

/// Whether the body reads BF16 tensor `t` in its words ([`ModelTensors::bf16_words`]): the head and the
/// two gates' projections, which the dense sites take. The latent layer's per-head matrices load
/// widened to f32.
fn bf16_words(t: &ModelTensor) -> bool {
    t.name == super::names::output()
        || [".attn_gate.weight", ".ssm_beta.weight"]
            .iter()
            .any(|stem| t.name.ends_with(stem))
}

#[cfg(test)]
mod tests {
    use super::{INDEXER, KINDS, Kind, stems_of};
    use crate::arch::classify::{assert_one_role_per_stem, role_by_layer};
    use crate::placement::Role;

    /// A tensor's role and layer by its name in an 8-layer file: layers 0 to 3 dense, layer 7 latent.
    fn role(name: &str) -> Option<(Role, Option<usize>)> {
        role_by_layer(name, 8, |l| {
            stems_of((if l == 7 { Kind::Csa } else { Kind::Kda }, l < 4))
        })
    }

    /// A stem two groups hold names one role, and no group lists a stem twice.
    #[test]
    fn a_stem_has_one_role() {
        let groups: Vec<_> = KINDS.into_iter().flat_map(stems_of).collect();
        assert_one_role_per_stem(&groups);
    }

    /// Every stem of the type table is one a layer of some kind holds, and the reverse: a tensor with a
    /// role and no type rule would pass in any type.
    #[test]
    fn the_roles_and_the_types_name_the_same_stems() {
        let mut roles: Vec<&str> = KINDS
            .into_iter()
            .flat_map(stems_of)
            .flat_map(|g| g.iter().map(|s| s.name))
            .chain(["token_embd.weight", "output.weight", "output_norm.weight"])
            .collect();
        roles.sort_unstable();
        roles.dedup();
        let mut types: Vec<&str> = gguf::arch::bailingmoe3::STEM_TYPES
            .iter()
            .map(|(stem, _)| *stem)
            .collect();
        types.sort_unstable();
        assert_eq!(roles, types);
    }

    /// The table is exact: a stem has its role on a layer of its kind, and a name the kind does not hold
    /// has none, so `classify` lists it. Mutant: every layer given the stems of every kind.
    #[test]
    fn the_table_is_exact() {
        assert_eq!(
            role("blk.4.ssm_f_a.weight"),
            Some((Role::Attention, Some(4)))
        );
        assert_eq!(
            role("blk.4.ffn_up_exps.weight"),
            Some((Role::RoutedExperts, Some(4)))
        );
        assert_eq!(
            role("blk.7.exp_probs_b.bias"),
            Some((Role::Router, Some(7)))
        );
        assert_eq!(
            role("blk.0.ffn_gate.weight"),
            Some((Role::DenseFfn, Some(0)))
        );
        for s in INDEXER {
            assert_eq!(
                role(&format!("blk.7.{}", s.name)),
                Some((Role::Attention, Some(7))),
                "{}",
                s.name
            );
            assert_eq!(role(&format!("blk.4.{}", s.name)), None, "{}", s.name);
        }
        for name in [
            "blk.4.ssm_f_b.weight",
            "blk.4.ssm_g_b.weight",
            "blk.4.ssm_g.weight",
            "blk.4.attn_gate.weight",
            "blk.7.ssm_a",
            "blk.7.indexer_compressor_value.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.4.ffn_gate.weight",
            "blk.8.attn_norm.weight",
            "blk.7.nextn.eh_proj.weight",
            "v.blk.0.attn_q.weight",
        ] {
            assert_eq!(role(name), None, "{name}");
        }
    }
}
