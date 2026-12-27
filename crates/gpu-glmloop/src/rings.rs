//! The positions a cut keeps. A later walk's rows lie in a ring behind each looped layer's own, which
//! holds the window a step reads for the last positions written and no others; every other store is a
//! plane of positions, which a later position never reads before it writes.
//!
//! So a cut within the ring's reach of the highest position written takes the rows back by position.
//! A deeper one goes to a checkpoint: a prompt call copies the ring rows the next position reads, a
//! window less one of each looped layer, to the host (the common owner's [`Checkpoints`]), and a cut to
//! that position puts them back. What else a sequence holds is listed in [`crate::seq`].

use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::checkpoint::{Checkpoints, Marked, RingWindow, price_windowed};
use bloomery_gpu::model::Rollback;
use bloomery_gpu::ring_list::Ring;
use bloomery_gpu::{Gpu, GpuError, WindowMut};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use model::arch::glm_loop::place::PlanInputs;
use model::arch::place_hybrid::CheckpointHost;
use runtime::seqstate::{Floors, Kept, Take, opens_turn, turn_marks, with_tail};
use runtime::stores::{later_rows, ring_floor, ring_written_end};

use crate::attn::LayerStore;
use crate::body::{Body, Shape, cache_row};
use crate::prefill::T_MAX;

const WHAT: &str = "glm_loop rings";

/// The spacing of a prompt call's checkpoints inside it, beside those at its ends, at its tail's start
/// ([`CHECKPOINT_TAIL`]) and where a user's message opens ([`Body::turns_of`]).
pub const CHECKPOINT_EVERY: u32 = 16_384;

/// The points a sequence holds past those one call over its context takes: a later turn's own at its tail's
/// start and at its end, which stand beside a prompt's, and the starts of the user's messages, which an
/// edited message, a branch and a new conversation under the same system prompt go back to
/// (`runtime::seqstate::Ledger::turn`). At a context of 262,144 positions a sequence holds 22 points, 33 MB
/// of host memory at the released widths in hq4 rows, 53 MB in q8_0 ones and 90 MB in f16 ones [derived].
pub const CHECKPOINT_SPARE: u32 = 5;

/// The positions past its context a sequence's ledger is sized for.
const PAST: u32 = CHECKPOINT_SPARE * CHECKPOINT_EVERY;

/// The ids a call of more than one unit walks past its last checkpoint before its end
/// ([`Marked::marks`] says where that is a unit instead). A chat's next request shares the prompt but for
/// its last few ids, so it feeds these again and its own, and no more; and since each stretch between
/// checkpoints is a walk of its own, which the host sums where it is short, they are as few as cover a
/// template's last ids.
pub const CHECKPOINT_TAIL: u32 = 32;

/// The rings of `layers` looped layers as the checkpoints copy them, one plane a layer, a row of `head`
/// values.
fn ring_window(layers: usize, head: usize, (rows, window): (usize, usize)) -> RingWindow {
    RingWindow {
        planes: layers,
        n_kv: 1,
        head,
        rows,
        window,
    }
}

/// What a sequence's points pin on the host, by the widths and the cache's form alone: the plan's term and
/// a saved sequence's ([`crate::seq::SeqBytes`]). The load's own ledger ([`checkpoints`]) is of the same
/// price and the same positions, but at a context under the window, whose points are shorter.
pub fn checkpoint_host(inputs: &PlanInputs) -> Result<CheckpointHost, GpuError> {
    let region = &inputs.hp.region;
    let ring = later_rows(region.window as u64, T_MAX as u64, u64::MAX) as usize;
    let head = cache_row(&inputs.hp, inputs.kv.latent_kv())?;
    let win = ring_window(region.end - region.start, head, (ring, region.window));
    Ok(CheckpointHost {
        price: price_windowed(&[], &win, CHECKPOINT_EVERY),
        past: u64::from(PAST),
    })
}

/// The checkpoints of a sequence of `sh`'s context, none taken. The common budget holds a prompt's marks
/// over the whole context and one point more; [`CHECKPOINT_SPARE`] says what the others are for. A chat's
/// later turn here starts where no point stands, since a cut within the ring's reach takes none, so its
/// marks leave first (`runtime::seqstate::Ledger::call`).
pub(crate) fn checkpoints(
    cuda: &Arc<CudaContext>,
    sh: &Shape,
    looped: &Range<usize>,
) -> Result<Checkpoints, GpuError> {
    let win = ring_window(looped.len(), sh.kv_row, (sh.ring.len as usize, sh.window));
    let positions = sh.ctx + PAST as usize;
    Checkpoints::sequence_windowed(cuda, Vec::new(), win, positions, CHECKPOINT_EVERY)
}

/// The rings alone of the looped layers' caches, in layer order: a window over each one's rows, made once.
/// They lie in the tensor of the layer's rows by position, so a call that reads both holds these beside it.
pub(crate) struct Rings(Vec<WindowMut<'static, u16>>);

impl Rings {
    /// The rings `ring` names behind the rows of `stores`' `looped` layers. Refused by name for a store that
    /// ends before its ring does.
    pub(crate) fn of(
        cuda: &Arc<CudaContext>,
        stores: &[LayerStore],
        looped: &Range<usize>,
        ring: Ring,
    ) -> Result<Rings, GpuError> {
        let window = |st: &LayerStore| {
            let (buf, cols) = (st.latent.buf(), st.latent.cols());
            let (at, len) = (ring.base as usize * cols, ring.len as usize * cols);
            if at + len > buf.len() {
                return Err(GpuError::shape(
                    WHAT,
                    format!("a ring of {len} values at {at} of a store of {}", buf.len()),
                ));
            }
            let ptr = buf.cu_deviceptr() + (at * size_of::<u16>()) as u64;
            // SAFETY: the range lies inside the store by the check above. A store is a room, reserved whole at
            // one address until it drops, whatever pages a fit or a give-back maps there, and the body drops
            // these windows before its stores. Everything that reads or writes a ring, through its window or
            // through its store, is enqueued on the engine stream or behind a wait for it ([`Body::fence`]).
            Ok(unsafe { WindowMut::from_raw(ptr, len, cuda) })
        };
        stores[looped.clone()]
            .iter()
            .map(window)
            .collect::<Result<_, _>>()
            .map(Rings)
    }

    /// The planes the checkpoints copy, whole.
    pub(crate) fn planes(&mut self) -> Vec<&mut DeviceBuffer<u16>> {
        self.0.iter_mut().map(|r| &mut **r).collect()
    }

    /// The ring of the loop's layer `i`, counted from its first.
    pub(crate) fn plane(&mut self, i: usize) -> Result<&mut DeviceBuffer<u16>, GpuError> {
        let layers = self.0.len();
        match self.0.get_mut(i) {
            Some(ring) => Ok(&mut **ring),
            None => Err(GpuError::shape(
                WHAT,
                format!("ring {i} of a loop of {layers} layers"),
            )),
        }
    }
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
    pub(crate) fn by_position(&self) -> u32 {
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
        let mut planes = self.rings.planes();
        self.ckpt.apply_with(stream, &mut [], &mut planes)
    }

    /// The ring's record after `n` positions were put back on it, a window less one of its rows below `n`.
    pub(crate) fn stand_at(&mut self, n: u32) {
        self.written = ring_written_end(n, self.ring_rows());
    }

    /// The next prompt call, of `n` ids from `from`, opens a user's message at each of `starts`: a point is
    /// taken where [`turn_marks`] says, inside the call's walks ([`crate::points`]), and the one at the call's
    /// start is a message's where one opens right after it. Told before every call: an empty list forgets
    /// the last call's.
    pub fn turns_of(&mut self, starts: &[u32], (from, n): (u32, u32)) {
        let least = T_MAX as u32;
        let call = (from, from.saturating_add(n));
        self.turns = turn_marks(starts, call, (least, CHECKPOINT_TAIL));
        if from > 0 && opens_turn(starts, from, least) {
            self.turns.insert(0, from);
        }
    }

    /// Ahead of launches that write the rows of positions below `end`: the copy a checkpoint left
    /// waiting is enqueued, and waited for where they would write a row it reads.
    pub(crate) fn fence(&mut self, end: u32) -> Result<(), GpuError> {
        if self.ckpt.deferred().is_some() {
            self.ckpt.kick(&self.rings.planes())?;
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
        let mut planes = self.rings.planes();
        let take = self
            .ckpt
            .take_with(gpu.stream(), pos, &mut [], &mut planes)?;
        if self.turns.contains(&pos) {
            self.ckpt.turn(pos)?;
        }
        Ok(take)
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
            self.stand_at(pos);
            Ok(())
        }
    }
}
