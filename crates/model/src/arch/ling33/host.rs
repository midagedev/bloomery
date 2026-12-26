//! The host tier's view of a routed Ling 3.3 layer: the stacks and widths a [`HostLayer`] serves by and
//! the layer's activation clamp, read from the hyperparameters and the tensor names, the one place that
//! wires them into a [`HostLayerSpec`].

use super::hparams::Hparams;
use crate::ModelError;
use crate::arch::names;
use crate::moe::{HostLayer, HostLayerSpec};
use crate::r8file::R8Source;

/// Layer `layer`'s routed experts as the host tier serves them, built from `src`
/// ([`HostLayer::build`]), its two activation halves clamped at the layer's limit where it has one. A
/// layer of the dense lead is refused by name. Load-time only: the stacks are checked here.
pub fn layer(src: R8Source<'_>, hp: &Hparams, layer: usize) -> Result<HostLayer, ModelError> {
    if !(hp.dense_lead..hp.n_layer).contains(&layer) {
        return Err(ModelError::MissingTensor(format!(
            "layer {layer}'s routed stacks: the file's routed layers are {}..{}",
            hp.dense_lead, hp.n_layer
        )));
    }
    let [gate, up, down] = names::routed_stacks(layer);
    HostLayer::build(
        src,
        &HostLayerSpec {
            gate: &gate,
            up: &up,
            down: &down,
            n_expert: hp.experts.n_expert,
            embd: hp.n_embd,
            ff: hp.experts.ff,
            swiglu_limit: hp.clamp[layer],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{file, released};
    use super::*;
    use crate::ops::ExpertForm;

    /// A routed layer is a view of its own three stacks at the experts' width, clamped in the last
    /// eight layers alone; the dense lead is refused by the layers that route.
    #[test]
    fn a_routed_layer_is_a_view_of_its_stacks_under_its_clamp() {
        let hp = released();
        let split = file("host", &hp);
        let src = R8Source::rows(&split);
        for (l, limit) in [(4, 0.0), (63, 0.0), (64, 10.0), (71, 10.0)] {
            let view = layer(src, &hp, l).expect("a routed layer");
            assert_eq!((view.n_expert(), view.ff()), (512, hp.experts.ff));
            assert_eq!(view.form(), ExpertForm::Gated { limit });
            let stacks = view.stacks().map(|t| t.info().name.clone());
            assert_eq!(stacks, names::routed_stacks(l));
        }
        for l in [0, 3, 72] {
            let Err(e) = layer(src, &hp, l) else {
                panic!("layer {l} routes nothing");
            };
            let said = e.to_string();
            assert!(
                said.contains(&format!("layer {l}'s routed stacks")) && said.contains("4..72"),
                "{said}"
            );
        }
    }
}
