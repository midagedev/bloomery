//! The points a prompt walk takes for the users' messages that open inside it ([`Points`],
//! [`Body::turns_of`](crate::body::Body::turns_of)).
//!
//! The walk is the one it would be with no message told, so its rows and its logits are too. A ring holds a
//! window and one fewer than the widest unit's rows ([`runtime::stores::later_rows`]): behind the unit a
//! message opens in, it still holds every row a step at the message reads. So each looped layer's ring is
//! copied to the point's slot once that unit's rows are in it, ahead of the next unit's.

use bloomery_gpu::GpuError;
use bloomery_gpu::checkpoint::{Checkpoints, Pending};
use cuda_core::CudaStream;

use crate::rings::Rings;

/// A call's points inside its walks.
pub(crate) struct Points<'a> {
    ckpt: &'a mut Checkpoints,
    rings: &'a mut Rings,
    /// The messages' positions inside the call, ascending.
    turns: Vec<u32>,
    /// The walk's open takes, each with the unit its message opens in.
    open: Vec<(usize, Pending)>,
}

impl<'a> Points<'a> {
    /// The points at those of `turns` past a call's start at `from` and before its end at `to`, where the
    /// call's own checkpoints stand ([`bloomery_gpu::checkpoint::prompt_marked`]).
    pub(crate) fn new(
        (ckpt, rings): (&'a mut Checkpoints, &'a mut Rings),
        turns: &[u32],
        (from, to): (u32, u32),
    ) -> Points<'a> {
        let inside = |p: &u32| from < *p && *p < to;
        Points {
            ckpt,
            rings,
            turns: turns.iter().copied().filter(inside).collect(),
            open: Vec::new(),
        }
    }

    /// Ahead of the walk's launches: a take opened at each message past the first of unit `u`'s `m`
    /// positions from `at`, up to the one behind its last; none where a point stands.
    pub(crate) fn open(
        &mut self,
        stream: &CudaStream,
        (u, at, m): (usize, u32, usize),
    ) -> Result<(), GpuError> {
        let end = at.saturating_add(m as u32);
        for &turn in self.turns.iter().filter(|&&p| at < p && p <= end) {
            let mut planes = self.rings.planes();
            let take = self
                .ckpt
                .open_take_with(stream, turn, &mut [], &mut planes)?;
            self.open.extend(take.map(|take| (u, take)));
            self.ckpt.turn(turn)?;
        }
        Ok(())
    }

    /// Unit `u`'s rows are in the ring of the loop's layer `i`, the next unit's not yet: that ring to the
    /// takes opened for the unit.
    pub(crate) fn copy(
        &mut self,
        stream: &CudaStream,
        (u, i): (usize, usize),
    ) -> Result<(), GpuError> {
        for (_, take) in self.open.iter_mut().filter(|(unit, _)| *unit == u) {
            let ring = self.rings.plane(i)?;
            self.ckpt.copy_plane(stream, take, i, ring)?;
        }
        Ok(())
    }

    /// The walk is enqueued: its takes hold their points.
    pub(crate) fn seal(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let mut end = Ok(());
        for (_, take) in std::mem::take(&mut self.open) {
            // Once one failed the rest are given back, and the first failure is the call's.
            let next = if end.is_ok() {
                self.ckpt.seal(stream, take)
            } else {
                self.ckpt.abandon(stream, take)
            };
            end = end.and(next);
        }
        end
    }

    /// The call failed: its open takes are given back.
    pub(crate) fn abandon(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        std::mem::take(&mut self.open)
            .into_iter()
            .map(|(_, take)| self.ckpt.abandon(stream, take))
            .fold(Ok(()), Result::and)
    }
}
