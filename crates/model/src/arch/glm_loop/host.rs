//! The host tier's view of a routed `glm_loop` layer: the stacks and widths a [`HostLayer`] serves
//! by, read from the hyperparameters and the tensor names, the one place that wires them into a
//! [`HostLayerSpec`]. A layer the loop walks twice is one view: both walks route over the same
//! experts, so the host holds and serves them once a layer, not once a visit.

use super::hparams::Hparams;
use crate::ModelError;
use crate::arch::names;
use crate::moe::{HostLayer, HostLayerSpec};
use crate::r8file::R8Source;

/// Layer `layer`'s routed experts as the host tier serves them, built from `src`
/// ([`HostLayer::build`]), a plain SwiGLU. A layer of the dense lead, and one past the trunk (the
/// next-token layer, which no program loads), is refused by name. Load-time only: the stacks are
/// checked here.
pub fn layer(src: R8Source<'_>, hp: &Hparams, layer: usize) -> Result<HostLayer, ModelError> {
    if !(hp.dense_lead..hp.n_trunk).contains(&layer) {
        return Err(ModelError::MissingTensor(format!(
            "layer {layer}'s routed stacks: the trunk's routed layers are {}..{}",
            hp.dense_lead, hp.n_trunk
        )));
    }
    let [gate, up, down] = names::routed_stacks(layer);
    HostLayer::build(
        src,
        &HostLayerSpec {
            gate: &gate,
            up: &up,
            down: &down,
            n_expert: hp.n_expert,
            embd: hp.n_embd,
            ff: hp.expert_ff,
            swiglu_limit: 0.0,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{file, released};
    use super::*;
    use crate::ops::ExpertForm;

    /// A routed layer is one view of its own three stacks at the experts' width, a layer the loop
    /// walks twice no different; the dense lead and the next-token layer are refused by the trunk's
    /// routed layers. Mutant: the range opened to the file's last block.
    #[test]
    fn a_routed_layer_is_one_view_of_its_stacks() {
        let hp = released();
        let split = file("host", &hp);
        let src = R8Source::rows(&split);
        for l in [3, 26, 53, 77] {
            let view = layer(src, &hp, l).expect("a routed layer");
            assert_eq!((view.n_expert(), view.ff()), (256, 2048));
            assert_eq!(view.form(), ExpertForm::Gated { limit: 0.0 });
            let stacks = view.stacks().map(|t| t.info().name.clone());
            assert_eq!(stacks, names::routed_stacks(l));
        }
        for l in [0, 2, 78] {
            let Err(e) = layer(src, &hp, l) else {
                panic!("layer {l} is no routed layer of the trunk");
            };
            let said = e.to_string();
            assert!(
                said.contains(&format!("layer {l}'s routed stacks")) && said.contains("3..78"),
                "{said}"
            );
        }
    }
}
