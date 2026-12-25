//! The role of every tensor in a GLM-5.4 file, by exact name. A trunk layer's stems follow its
//! kind: every layer the attention block and the pre-FFN norm, a full indexer layer the indexer's
//! five besides, a dense lead layer the gate, up and down, a routed layer the router with its
//! selection bias, the three routed stacks and the shared expert's three. The damp gates are the
//! loop's, one a walk, on the card of the region's first layer. The next-token layer's tensors are
//! [`Role::Unused`]: described, their bytes the file's, loaded by no program; [`nextn_role`] is what
//! each does where one loads it. A name no table holds fails the file with every such name listed.

use gguf::Split;

use super::hparams::Hparams;
use super::names;
use crate::arch::classify::{Counts, block_stem, classify_with, role_by_layer};
use crate::arch::stems::{Stem, req};
use crate::placement::{ModelTensors, PlacementError, Role};

/// The attention block every layer carries.
const ATTN: &[Stem] = &[
    req(names::ATTN_NORM, Role::Attention),
    req(names::ATTN_Q_A, Role::Attention),
    req(names::ATTN_Q_A_NORM, Role::Attention),
    req(names::ATTN_Q_B, Role::Attention),
    req(names::ATTN_KV_A_MQA, Role::Attention),
    req(names::ATTN_KV_A_NORM, Role::Attention),
    req(names::ATTN_K_B, Role::Attention),
    req(names::ATTN_V_B, Role::Attention),
    req(names::ATTN_OUTPUT, Role::Attention),
];

/// The indexer's stems, a full indexer layer's own.
const INDEXER: &[Stem] = &[
    req(names::INDEXER_ATTN_Q_B, Role::Attention),
    req(names::INDEXER_ATTN_K, Role::Attention),
    req(names::INDEXER_K_NORM_W, Role::Attention),
    req(names::INDEXER_K_NORM_B, Role::Attention),
    req(names::INDEXER_PROJ, Role::Attention),
];

/// A dense lead layer's feed-forward block.
const DENSE: &[Stem] = &[
    req(names::FFN_NORM, Role::FfnNorm),
    req(names::FFN_GATE, Role::DenseFfn),
    req(names::FFN_UP, Role::DenseFfn),
    req(names::FFN_DOWN, Role::DenseFfn),
];

/// A routed layer's feed-forward block: the router and its selection bias, the routed stacks and
/// the shared expert.
const MOE: &[Stem] = &[
    req(names::FFN_NORM, Role::FfnNorm),
    req(names::FFN_GATE_INP, Role::Router),
    req(names::EXP_PROBS_B, Role::Router),
    req(names::FFN_GATE_EXPS, Role::RoutedExperts),
    req(names::FFN_UP_EXPS, Role::RoutedExperts),
    req(names::FFN_DOWN_EXPS, Role::RoutedExperts),
    req(names::FFN_GATE_SHEXP, Role::SharedExpert),
    req(names::FFN_UP_SHEXP, Role::SharedExpert),
    req(names::FFN_DOWN_SHEXP, Role::SharedExpert),
];

/// The next-token layer's own stems, in their roles where a load runs it: the projection of the
/// next token's embedding beside the trunk's row and the two norms before it are the layer's input,
/// the last norm stands for the head's.
const NEXTN: &[Stem] = &[
    req(names::NEXTN_EH_PROJ, Role::Attention),
    req(names::NEXTN_ENORM, Role::Attention),
    req(names::NEXTN_HNORM, Role::Attention),
    req(names::NEXTN_SHARED_HEAD_NORM, Role::Head),
];

/// The groups the next-token layer carries: a full indexer layer that routes, and its own stems.
const NEXTN_GROUPS: [&[Stem]; 4] = [ATTN, INDEXER, MOE, NEXTN];

/// The role a next-token layer's stem takes in a load that runs the layer; `None` for a stem it
/// does not carry. The file's own plan keeps every one [`Role::Unused`] ([`classify`]).
#[must_use]
pub fn nextn_role(stem: &str) -> Option<Role> {
    NEXTN_GROUPS
        .iter()
        .flat_map(|g| g.iter())
        .find(|s| s.name == stem)
        .map(|s| s.role)
}

/// The role and layer of `name` in the file `hp` was read from; `None` for a name it does not hold.
fn role_of(name: &str, hp: &Hparams) -> Option<(Role, Option<usize>)> {
    let gate = |walk| {
        name == names::loop_gate(hp.dialect, walk)
            || name == names::loop_gate_bias(hp.dialect, walk)
    };
    if (0..hp.region.walks).any(gate) {
        return Some((Role::DampGate, Some(hp.region.start)));
    }
    if let Some((l, stem)) = block_stem(name, hp.n_trunk + hp.n_nextn)
        && l >= hp.n_trunk
    {
        return nextn_role(stem).map(|_| (Role::Unused, Some(l)));
    }
    role_by_layer(name, hp.n_trunk, |l| {
        let ffn = if l < hp.dense_lead { DENSE } else { MOE };
        let indexer = hp.runs_indexer(l).then_some(INDEXER);
        [Some(ATTN), indexer, Some(ffn)].into_iter().flatten()
    })
}

/// Every tensor of `split` with its role and header facts.
pub fn classify(split: &Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    classify_with(
        split,
        |name| role_of(name, hp),
        Counts::new(hp.n_trunk, hp.n_expert, hp.n_used),
    )
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{Q8, file, keys, open, released, tensors};
    use super::*;
    use crate::arch::synthetic::Ty;

    /// Every tensor of the released file has a role: three routed stacks on each of the 75 routed
    /// layers, the attention's nine on every trunk layer and the indexer's five on the 21 full ones,
    /// the damp gates on the loop's first layer. The next-token layer's are unused in the file's own
    /// plan, 9.95 G weights of them, and each has a role in a load that runs the layer. Mutants: the
    /// loop's gates left without a layer, the next-token layer's stacks counted as routed.
    #[test]
    fn every_tensor_has_a_role() {
        let hp = released();
        let model = classify(&file("roles", &hp), &hp).expect("every name is known");
        assert_eq!(
            (model.layers, model.experts, model.experts_used),
            (78, 256, 8)
        );
        let count = |role| model.tensors.iter().filter(|t| t.role == role).count();
        assert_eq!(count(Role::RoutedExperts), 3 * 75);
        assert_eq!(count(Role::Attention), 9 * 78 + 5 * 21);
        assert_eq!(count(Role::DampGate), 4);
        assert_eq!(count(Role::SharedExpert), 3 * 75);
        assert_eq!(count(Role::Router), 2 * 75);
        assert_eq!(count(Role::DenseFfn), 3 * 3);
        assert_eq!(count(Role::FfnNorm), 78);
        for walk in 0..2 {
            for name in [
                names::loop_gate(hp.dialect, walk),
                names::loop_gate_bias(hp.dialect, walk),
            ] {
                let t = model.tensors.iter().find(|t| t.name == name).expect(&name);
                assert_eq!((t.role, t.layer), (Role::DampGate, Some(26)), "{name}");
            }
        }
        let unused: Vec<_> = model
            .tensors
            .iter()
            .filter(|t| t.role == Role::Unused)
            .collect();
        assert!(unused.iter().all(|t| t.layer == Some(78)));
        assert_eq!(unused.len(), hp.want(78).len());
        let weights: u64 = unused.iter().map(|t| t.dims.iter().product::<u64>()).sum();
        println!("next-token layer: {weights} weights");
        assert_eq!((weights + 5_000_000) / 10_000_000, 995);
        for (stem, _) in hp.want(78) {
            assert!(nextn_role(stem).is_some(), "{stem}");
        }
        assert_eq!(nextn_role(names::FFN_DOWN_EXPS), Some(Role::RoutedExperts));
        assert_eq!(nextn_role(names::NEXTN_SHARED_HEAD_NORM), Some(Role::Head));
        assert_eq!(nextn_role(names::FFN_GATE), None);
    }

    /// A tensor no table names fails the file, each by name: an indexer on a shared layer, a dense
    /// block on a routed one, a next-token stem on a trunk layer, a third walk's gate and a layer past
    /// the file's.
    #[test]
    fn a_leftover_tensor_is_refused_by_name() {
        let hp = released();
        for name in [
            "blk.3.indexer.proj.weight",
            "blk.3.ffn_gate.weight",
            "blk.4.nextn.enorm.weight",
            "loop_gate.2.weight",
            "blk.79.attn_norm.weight",
        ] {
            let mut t = tensors(&hp, &Q8);
            t.push((name.to_string(), vec![32], Ty::F32));
            let e = classify(&open("leftover", &keys(&hp), &t), &hp)
                .expect_err("a leftover")
                .to_string();
            assert!(e.contains(name), "{name}: {e}");
        }
    }
}
