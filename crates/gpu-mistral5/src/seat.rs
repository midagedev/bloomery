//! What a server's seat needs of the body past the step and the pass: the prompt's checkpoints
//! and the host tier's accessors.
//!
//! A GDP block's conv ring and recurrent state hold the position they stand at alone, so a cut
//! keeps every held position, the empty model, or a checkpoint: each GDP block's ring and state
//! ([`crate::mixer::Mixers::copied`]) copied to a host slot of the common owner ([`Checkpoints`]). A prompt call
//! ([`Body::prompt_kept`]) takes one at its start where the model holds any position and one at its
//! end ([`CHECKPOINT_EVERY`] 0), so the next request of a growing conversation, which shares the
//! last prompt and differs from the reply's first re-rendered id on, goes back to the last
//! prompt's end and feeds the rest. The DSA caches are rows by position, read below the live
//! count: a cut leaves them as they are. The host tier's accessors ([`TierBody`]) are the placed
//! load's side ([`PlacedHost`]).

use bloomery_gpu::checkpoint::{Checkpoints, Marked, prompt_marked};
use bloomery_gpu::host::placed::PlacedHost;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::hybrid::{Chain, Hybrid};
use bloomery_gpu::media::{MediaBody, MediaSpan};
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::DeviceBuffer;
use runtime::seqstate::{Kept, Take};

use super::{Body, WHAT};

/// Positions between checkpoints inside one prompt call: 0, a call's start and end only. A point
/// is each GDP block's ring and state, 36 MB on the Nano (32 blocks of 786,432 B of state and
/// 337,920 B of ring [derived from the shapes]); the growing conversation a seat serves goes back
/// to the last prompt's end, which the end point holds.
pub const CHECKPOINT_EVERY: u32 = 0;

/// Why a tier accessor that demands the tier panics on a load with no host share: a reader that
/// serves either load asks [`TierBody::host_tier`].
const NO_TIER: &str = "mistral5::Body: a load whose card holds every expert has no host tier";

impl Body {
    /// The prompt `ids` from the model's position ([`Body::prompt`]) and the call's checkpoints
    /// ([`prompt_marked`]): one at its start where the model holds any position, one at its end.
    pub fn prompt_kept(model: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_marked(model, ids, Body::prompt)
    }

    /// [`Body::prompt_kept`] of a call that carries image rows: the body's own media call
    /// ([`MediaBody::prefill_media`], which opens the call's residency pass itself, so it is never
    /// called beside `app::Session::prompt_media`'s) under the same checkpoints. The checkpoints
    /// are a call's start and end ([`CHECKPOINT_EVERY`] 0), so the marks leave the call whole; a
    /// call a mark would cut is refused by name, as the spans' positions are the call's.
    pub fn prompt_media_kept(
        model: &mut GpuModel<Body>,
        ids: &[u32],
        spans: &[MediaSpan<'_>],
    ) -> Result<u32, GpuError> {
        let n = ids.len();
        prompt_marked(model, ids, |m, seg| {
            if seg.len() != n {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "a media prompt call of {n} ids cut by a checkpoint mark into a segment \
                         of {}: the spans' positions are the whole call's",
                        seg.len()
                    ),
                ));
            }
            <Body as MediaBody>::prefill_media(m, seg, spans)
        })
    }

    /// What a cut to at most `n` positions of a model standing at `pos` keeps, and why: every
    /// position, the empty model, a position the last verify's row states hold
    /// ([`Body::verify_keeps`]: a drafted window's rows past an answer that ended inside it, taken
    /// back when the next request cuts there), or the nearest checkpoint at or below `n`. After a
    /// call that failed part-way the stores hold other positions than `pos`, so only a checkpoint
    /// is kept.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        if self.held == pos {
            if n < pos && self.verify_keeps(n) {
                return Kept::rule(n, pos, n);
            }
            self.ckpt.kept(n, pos)
        } else {
            self.ckpt.kept(n.min(pos), self.held)
        }
    }

    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }

    /// A checkpoint at `pos`, the position the model stands at: each GDP block's ring and state
    /// copied to a host slot, or nothing where one stands. Refused by name when the stores hold
    /// another position (a call that failed part-way).
    pub fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        if self.held != pos {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a checkpoint at position {pos} on stores that hold {} (a call failed \
                     part-way: cut back to a checkpoint or reset first)",
                    if self.held == u32::MAX {
                        "no position".to_string()
                    } else {
                        format!("{} positions", self.held)
                    }
                ),
            ));
        }
        let Body { mixers, ckpt, .. } = self;
        let mut stores = mixers.copied();
        ckpt.take(gpu.stream(), pos, &mut stores)
    }

    /// A cut to `pos` carried out at once: the checkpoint at `pos` copied back into each GDP
    /// block's ring and state, or both zeroed for the empty model. Any other position is refused
    /// by name ([`Body::kept`] says what a cut keeps). Waits for the copies.
    pub(super) fn cut_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        self.ckpt.cut(pos, self.held)?;
        self.verified = None;
        self.held = pos;
        let Body {
            mixers,
            ckpt,
            skip_restore,
            ..
        } = self;
        if *skip_restore {
            // The mutant: the slot is copied into buffers of the stores' sizes that nothing reads,
            // so the stores keep the later position's state.
            let mut lost: Vec<DeviceBuffer<f32>> = mixers
                .copied()
                .iter()
                .map(|b| DeviceBuffer::zeroed(gpu.stream(), b.len()))
                .collect::<Result<_, _>>()?;
            let mut stores: Vec<&mut DeviceBuffer<f32>> = lost.iter_mut().collect();
            return ckpt.apply(gpu.stream(), &mut stores);
        }
        let mut stores = mixers.copied();
        ckpt.apply(gpu.stream(), &mut stores)
    }

    /// A gate's FAIL-first: with `skip` a cut to a checkpoint moves the position and leaves each
    /// GDP block's ring and state where they stand (past the cut), so the next pass reads
    /// positions the cut took back.
    pub fn skip_restore(&mut self, skip: bool) {
        self.skip_restore = skip;
    }
}

impl Marked for Body {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.ckpt.marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        Body::checkpoint(self, gpu, pos)
    }
}

impl TierBody for Body {
    type Experts = HostRun;

    fn hybrid(&self) -> &Hybrid<HostRun> {
        self.placed.as_ref().expect(NO_TIER).hybrid()
    }

    fn host_tier(&self) -> Option<&Hybrid<HostRun>> {
        self.placed.as_ref().map(PlacedHost::hybrid)
    }

    fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        self.placed.as_mut().expect(NO_TIER).hybrid_mut()
    }

    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        self.placed.as_mut().and_then(TierBody::residency_parts)
    }

    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        match self.placed.as_mut() {
            Some(placed) => placed.serve_chain(chain),
            None => Err(GpuError::shape(WHAT, NO_TIER)),
        }
    }
}
