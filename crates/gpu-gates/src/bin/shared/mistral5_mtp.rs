//! The next-token draft's greedy walk the Mistral 5 runners share (`gate_mistral5_real`, `generate_mistral5 --draft-mtp`):
//! windows of the file's next-token block's drafts ([`MtpWalk`], `bloomery_gpu_mistral5::body::walk`, which the server's seat
//! walks too) verified by the trunk and taken back to the rows they earned, with the drafts kept at each depth. With the verify and the take-back exact,
//! the walk's ids are the plain walk's whatever the drafts, and the step after them bit for bit the plain walk's.

use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_mistral5::body::Body;

pub use bloomery_gpu_mistral5::body::walk::{Acceptance, MtpWalk, Sure};

use crate::mistral5_drafts::{Greedy, Start};

/// The walk's `start`, then greedy windows of the next-token draft's `k` drafts (up to `k` that stop
/// as `sure` says, all of them at `None`) to `n` ids, then the step of the last id: with the verify and the take-back exact, the ids are the plain walk's
/// whatever the drafts, and the step after them bit for bit the plain walk's.
pub fn greedy_mtp(
    model: &mut GpuModel<Body>,
    start: Start<'_>,
    n: usize,
    (k, sure): (usize, Option<Sure>),
) -> Result<(Greedy, Acceptance), GpuError> {
    let mut out = vec![start(model)?];
    let mut walk = MtpWalk::after_prompt(model, out[0], k);
    walk.sure = sure;
    while out.len() < n {
        let got = walk.window(model, out[out.len() - 1], (k, n - out.len()))?;
        out.extend_from_slice(&got);
    }
    model.step(&[out[n - 1]])?;
    Ok((
        Greedy {
            ids: out,
            logits: model.logits()?,
            windows: walk.windows,
            kept: walk.kept,
        },
        walk.acc,
    ))
}
