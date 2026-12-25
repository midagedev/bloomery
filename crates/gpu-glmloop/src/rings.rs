//! The positions a cut keeps. A later walk's rows lie in a ring behind each looped layer's own, which
//! holds the window a step reads for the last positions written and no others; every other store is a
//! plane of positions, which a later position never reads before it writes.
//!
//! So a cut within the ring's reach of the highest position written takes the rows back by position.
//! A deeper one goes to a checkpoint: a prompt call copies the ring rows the next position reads, a
//! window less one of each looped layer, to the host (the common owner's [`Checkpoints`]), and a cut to
//! that position puts them back.

use std::ops::Range;

use bloomery_gpu::checkpoint::{Checkpoints, Marked, RingWindow};
use bloomery_gpu::model::Rollback;
use bloomery_gpu::ring_list::Ring;
use bloomery_gpu::{Gpu, GpuError, WindowMut};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use runtime::seqstate::{Floors, Kept, Take, with_tail};
use runtime::stores::{ring_floor, ring_written_end};
use std::sync::Arc;

use crate::attn::LayerStore;
use crate::body::{Body, Shape};
use crate::prefill::T_MAX;

/// The spacing of a prompt call's checkpoints inside it, beside those at its ends and at its tail's start
/// ([`CHECKPOINT_TAIL`]): at a context of 262,144 positions a sequence holds 19 of them, 78 MB of host
/// memory at the released widths in f16 rows and 46 MB in q8_0 ones [derived].
pub const CHECKPOINT_EVERY: u32 = 16_384;

/// The ids a call of more than one unit walks past its last checkpoint before its end
/// ([`Marked::marks`] says where that is a unit instead). A chat's next request shares the prompt but for
/// its last few ids, so it feeds these again and its own, and no more; and since each stretch between
/// checkpoints is a walk of its own, which the host sums where it is short, they are as few as cover a
/// template's last ids.
pub const CHECKPOINT_TAIL: u32 = 32;

/// The rings of `looped` as the checkpoints copy them, one plane a layer.
fn ring_window(sh: &Shape, looped: &Range<usize>) -> RingWindow {
    RingWindow {
        planes: looped.len(),
        n_kv: 1,
        head: sh.kv_row,
        rows: sh.ring.len as usize,
        window: sh.window,
    }
}

/// The checkpoints of a sequence of `sh`'s context, none taken. The common budget holds a prompt's marks
/// over the whole context and one point more. A chat's later turn here starts where no point stands, since
/// a cut within the ring's reach takes none, so its marks leave first (`runtime::seqstate::Ledger::call`),
/// and it takes two that must stand together: its tail's start ([`Marked::marks`]) and its end. So
/// the budget is that of a context two spacings longer, which is two points more.
pub(crate) fn checkpoints(
    cuda: &Arc<CudaContext>,
    sh: &Shape,
    looped: &Range<usize>,
) -> Result<Checkpoints, GpuError> {
    let win = ring_window(sh, looped);
    let positions = sh.ctx + 2 * CHECKPOINT_EVERY as usize;
    Checkpoints::sequence_windowed(cuda, Vec::new(), win, positions, CHECKPOINT_EVERY)
}

/// The rings alone of the looped layers' caches, in layer order.
fn lend<'a>(
    stores: &'a mut [LayerStore],
    looped: &Range<usize>,
    ring: Ring,
) -> Result<Vec<WindowMut<'a, u16>>, GpuError> {
    stores[looped.clone()]
        .iter_mut()
        .map(|st| {
            let cols = st.latent.cols();
            let at = ring.base as usize * cols * size_of::<u16>();
            WindowMut::of_mut(st.latent.buf_mut(), at, ring.len as usize * cols)
        })
        .collect()
}

impl Body {
    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }

    /// The ring's `(rows, window)`, what the common ring rules are asked with.
    fn ring_rows(&self) -> [(u64, u64); 1] {
        [(u64::from(self.sh.ring.len), self.sh.window as u64)]
    }

    /// The lowest position a cut takes back to by position: the ring's reach below the end it stands at.
    /// The position a sound model stands at is never below it.
    fn by_position(&self) -> u32 {
        ring_floor(self.written, self.ring_rows())
    }

    /// What a cut to at most `n` of the `pos` positions the model stands at keeps, and why: `n` itself
    /// within the ring's reach, else the nearest checkpoint at or below it, else nothing.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        let floors = Floors {
            by_position: self.by_position(),
            restore: 0,
        };
        self.ckpt.kept_floored(n, pos, floors)
    }

    /// A waiting cut carried out, ahead of the first launch after it.
    pub(crate) fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if !self.ckpt.pending() {
            return Ok(());
        }
        let mut rings = lend(&mut self.stores, &self.looped.layers, self.sh.ring)?;
        let mut planes: Vec<&mut DeviceBuffer<u16>> = rings.iter_mut().map(|r| &mut **r).collect();
        self.ckpt.apply_with(stream, &mut [], &mut planes)
    }

    /// Ahead of launches that write the rows of positions below `end`: the copy a checkpoint left
    /// waiting is enqueued, and waited for where they would write a row it reads.
    pub(crate) fn fence(&mut self, end: u32) -> Result<(), GpuError> {
        if self.ckpt.deferred().is_some() {
            let mut rings = lend(&mut self.stores, &self.looped.layers, self.sh.ring)?;
            let planes: Vec<&mut DeviceBuffer<u16>> = rings.iter_mut().map(|r| &mut **r).collect();
            self.ckpt.kick(&planes)?;
        }
        self.ckpt.fence(end)
    }
}

impl Marked for Body {
    /// The common rule's, and the start of the call's last [`CHECKPOINT_TAIL`] ids: a chat's next request
    /// shares the prompt less its last few, so the point at the call's end lies past what they share, and
    /// this one does not. A walk that streams whole layers costs the same however few its ids, so it ends at
    /// the last unit's start instead where the ids up to the tail would take one more ([`with_tail`]).
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        let walk = self.units.bulk_least().map(|_| self.units.group());
        let marks = self.ckpt.marks(from, to);
        with_tail(marks, from, (T_MAX as u32, CHECKPOINT_TAIL), walk)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        let mut rings = lend(&mut self.stores, &self.looped.layers, self.sh.ring)?;
        let mut planes: Vec<&mut DeviceBuffer<u16>> = rings.iter_mut().map(|r| &mut **r).collect();
        self.ckpt.take_with(gpu.stream(), pos, &mut [], &mut planes)
    }
}

impl Rollback for Body {
    /// Back to `pos` by position within the ring's reach, else to the checkpoint at `pos`, its rows put
    /// back at the next device call. Any other position is refused by name ([`Body::kept`] says what a
    /// cut keeps).
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        if pos >= self.by_position() {
            self.ckpt.by_position(pos, self.written)
        } else {
            self.ckpt.restore(pos)?;
            self.written = ring_written_end(pos, self.ring_rows());
            Ok(())
        }
    }
}
