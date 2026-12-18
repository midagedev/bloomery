//! Mistral 5's routed experts as the common host tier serves them: an `E` block's two MXFP4
//! stacks (an up and a down, no gate) in the latent width, the combine the tanh-clamped square
//! ([`HostLayer::build_relu2_clamped`]). The weighted sum, the routed norm and the latent up
//! projection stay on the card (`crates/gpu-mistral5`'s join), so the host layer carries no norm.

use crate::ModelError;
use crate::moe::{HostLayer, Relu2Spec};
use crate::r8file::R8Source;

use super::hparams::Hparams;
use super::names::{self, FFN_DOWN_EXPS, FFN_UP_EXPS};
use super::spec::Ffn;

/// Block `b`'s routed stacks as a clamped relu² host layer over the latent row: `n_expert`
/// experts of `latent -> ff -> latent` at the file's clamp scale. A block outside the trunk or
/// without an `E` sublayer is refused by name before a tensor is opened. Load-time only.
pub fn layer(src: R8Source<'_>, hp: &Hparams, b: usize) -> Result<HostLayer, ModelError> {
    let refuse = |detail: String| ModelError::Metadata {
        key: format!("block {b} routed block"),
        detail,
    };
    let block = hp
        .layout
        .blocks()
        .get(b)
        .ok_or_else(|| refuse(format!("outside the trunk's {} blocks", hp.n_trunk)))?;
    if block.ffn != Ffn::Moe {
        return Err(refuse(format!(
            "its feed-forward part is {:?}, not the routed experts",
            block.ffn
        )));
    }
    let (up, down) = (
        names::block_tensor(b, FFN_UP_EXPS),
        names::block_tensor(b, FFN_DOWN_EXPS),
    );
    HostLayer::build_relu2_clamped(
        src,
        &Relu2Spec {
            up: &up,
            down: &down,
            n_expert: hp.moe.n_expert,
            embd: hp.moe.latent,
            ff: hp.moe.ff,
        },
        hp.clamp_scale,
    )
}
