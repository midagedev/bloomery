//! The prompt walk: the prompt's ids one step each, the captured step's chain, from the model's
//! position. The body has no prompt batch (no MXFP4 32-value prompt GEMM yet): a prompt of `n` ids
//! is `n` steps, so the last row's logits are the step's and every store row is what the steps
//! write.

use bloomery_gpu::GpuError;

use crate::body::{ErgoModel, shape};

/// Run `ids` one step each from the model's position; the last step's argmax. An empty prompt is
/// refused by name.
pub fn prompt(m: &mut ErgoModel, ids: &[u32]) -> Result<u32, GpuError> {
    let mut last = None;
    for &id in ids {
        last = Some(m.step(&[id])?);
    }
    last.ok_or_else(|| shape("an empty prompt: no step to run"))
}
