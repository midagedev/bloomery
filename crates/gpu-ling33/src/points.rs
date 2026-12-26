//! The points a prompt walk takes inside itself ([`Points`]): where a user's message opens
//! ([`Body::turns_of`](crate::body::Body::turns_of)) a unit starts, and each layer's stores are copied to the
//! point's slot before that unit's rows pass the layer. The stores then hold the message's position exactly,
//! whatever the group did after, and the walk is the call's own: cutting the call there instead would run a
//! whole-layer walk more. The start of the call's last ids is such a point too where the walk has room for
//! the unit they are ([`runtime::seqstate::tail_inside`]): run behind it, they would take the host's own pass.

use bloomery_gpu::GpuError;
use bloomery_gpu::checkpoint::{Checkpoints, Pending};
use cuda_core::CudaStream;

use crate::mix::Store;
use crate::seq::lend;

/// A call's points inside its walk.
pub(crate) struct Points<'a> {
    ckpt: &'a mut Checkpoints,
    /// Where a unit starts for one, ascending.
    starts: Vec<u32>,
    /// The one of them that is the tail's start and no user's turn.
    tail: Option<u32>,
    /// The group's open takes, each with the unit whose rows it stands before.
    open: Vec<(usize, Pending)>,
}

impl<'a> Points<'a> {
    /// The points at those of `turns` a call from `from` to `to` walks past, and at `tail` if it does, which
    /// lies past every turn or is the last.
    pub(crate) fn new(
        ckpt: &'a mut Checkpoints,
        (turns, tail): (&[u32], Option<u32>),
        (from, to): (u32, u32),
    ) -> Points<'a> {
        let tail = tail.filter(|p| !turns.contains(p));
        let inside = |p: &u32| from < *p && *p < to;
        Points {
            ckpt,
            starts: turns.iter().copied().chain(tail).filter(inside).collect(),
            tail,
            open: Vec::new(),
        }
    }

    pub(crate) fn starts(&self) -> &[u32] {
        &self.starts
    }

    /// Ahead of the group's walk: the take of the point at `at` opened for unit `u`, which starts there;
    /// nothing where no point is asked for or one stands.
    pub(crate) fn open(
        &mut self,
        stream: &CudaStream,
        stores: &mut [Store],
        (u, at): (usize, u32),
    ) -> Result<(), GpuError> {
        if !self.starts.contains(&at) {
            return Ok(());
        }
        let (mut state, mut rings) = lend(stores);
        let open = self
            .ckpt
            .open_take_with(stream, at, &mut state, &mut rings)?;
        self.open.extend(open.map(|take| (u, take)));
        if self.tail == Some(at) {
            return Ok(());
        }
        self.ckpt.turn(at)
    }

    /// Before unit `u`'s rows pass layer `l`: the layer's stores to the take opened for the unit.
    pub(crate) fn copy(
        &mut self,
        stream: &CudaStream,
        stores: &mut [Store],
        (l, u): (usize, usize),
    ) -> Result<(), GpuError> {
        let Some((_, take)) = self.open.iter_mut().find(|(unit, _)| *unit == u) else {
            return Ok(());
        };
        let (before, from) = stores.split_at_mut(l);
        let deltas = before.iter().filter(|s| matches!(s, Store::Kda(_))).count();
        match &mut from[0] {
            Store::Kda(k) => k
                .parts_mut()
                .into_iter()
                .enumerate()
                .try_for_each(|(i, part)| self.ckpt.copy(stream, take, 2 * deltas + i, part)),
            Store::Csa { index, .. } => {
                let ring = index.ring.buf_mut();
                self.ckpt.copy_plane(stream, take, l - deltas, ring)
            }
        }
    }

    /// The group's walk is enqueued: its takes hold their points.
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
