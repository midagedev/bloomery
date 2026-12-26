//! The positions a cut keeps. A delta layer's state holds the last position alone, and a latent layer's
//! raw index rows the last few; every other store is a plane of positions, which a later position never
//! reads before it writes. So a cut goes to a checkpoint: a prompt call copies each delta layer's state and
//! conv ring and the raw index rows of a pool not yet complete to the host (the common owner's
//! [`Checkpoints`]), and a cut to that position puts them back at the next device call. The rows of a verify
//! are the exception: they are records beside the states until a later call folds them, so a cut to any of
//! them, or to where the verify began, is taken by position ([`crate::draft::pass`]).

use std::sync::Arc;

use bloomery_gpu::checkpoint::{Checkpoints, Marked, RingWindow, price_windowed};
use bloomery_gpu::linear::kda_book::KdaStore;
use bloomery_gpu::model::Rollback;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use model::arch::ling33::batch::PROMPT_ROWS;
use model::arch::ling33::hparams::{Hparams, Kind};
use runtime::seqstate::{
    Floors, Kept, Price, Take, opens_turn, tail_inside, turn_marks, with_tail,
};

use crate::body::Body;
use crate::draft::pass::Pass;
use crate::index::INDEX_ROW;
use crate::mix::Store;
use crate::tensors::kda_dims;

const WHAT: &str = "ling33 stores";

/// The spacing of a prompt call's checkpoints inside it, beside those at its ends and at its tail's start
/// ([`CHECKPOINT_TAIL`]) and where a user's turn starts ([`CHECKPOINT_SPARE`]). A point is 0.33 GB of host
/// memory at the released widths whatever its position [derived: [`price`]].
pub const CHECKPOINT_EVERY: u32 = 65_536;

/// The points a sequence holds past those one call over its context takes: a later turn's own at its tail's
/// start and at its end, which stand beside a prompt's, and the starts of the user's turns, which an edited
/// message, a branch and a new conversation under the same system prompt go back to
/// (`runtime::seqstate::Ledger::turn`). Ten points of 3.32 GB at 262,144 positions [derived].
pub const CHECKPOINT_SPARE: u32 = 5;

/// The ids a call of more than one unit walks past its last checkpoint before its end: a chat's next
/// request shares the prompt but for its template's last few ids, so it feeds these again and its own.
pub const CHECKPOINT_TAIL: u32 = 32;

/// `held` of stores a call that failed part of the way left between positions.
pub(crate) const NOWHERE: u32 = u32::MAX;

/// The latent layers' raw index rows a checkpoint copies.
fn index_window(hp: &Hparams) -> RingWindow {
    RingWindow {
        planes: hp.kinds.iter().filter(|k| **k == Kind::Csa).count(),
        n_kv: 1,
        head: INDEX_ROW,
        rows: hp.index_ring(),
        window: hp.indexer.kpool,
    }
}

/// A checkpoint's price by the widths alone, before any store is made: each delta layer's state and its
/// whole conv ring, as [`lend`] hands them over, and [`index_window`]'s rows. The one count of a point: the
/// plan's host term and a saved sequence's bytes ([`crate::seq_bytes`]) read it, and the load holds the
/// body's own to it.
pub fn price(hp: &Hparams) -> Result<Price, GpuError> {
    let delta = hp.kinds.iter().filter(|k| **k == Kind::Kda).count();
    let store = kda_dims(hp)?.shape.lens(1);
    let lens: Vec<usize> = std::iter::repeat_n(store, delta).flatten().collect();
    Ok(price_windowed(&lens, &index_window(hp), CHECKPOINT_EVERY))
}

/// The checkpoints of a sequence of `ctx` positions over `stores`, none taken. The budget is that of a
/// context [`CHECKPOINT_SPARE`] spacings longer, that many points more.
pub(crate) fn checkpoints(
    cuda: &Arc<CudaContext>,
    (hp, ctx): (&Hparams, usize),
    stores: &mut [Store],
) -> Result<Checkpoints, GpuError> {
    let (state, _) = lend(stores);
    let lens = state.iter().map(|b| b.len()).collect();
    let positions = ctx + (CHECKPOINT_SPARE * CHECKPOINT_EVERY) as usize;
    Checkpoints::sequence_windowed(cuda, lens, index_window(hp), positions, CHECKPOINT_EVERY)
}

/// The stores a checkpoint copies, in layer order: each delta layer's state, then its conv ring; and the
/// latent layers' raw index rows.
pub(crate) fn lend(
    stores: &mut [Store],
) -> (Vec<&mut DeviceBuffer<f32>>, Vec<&mut DeviceBuffer<u16>>) {
    let (mut state, mut rings) = (Vec::new(), Vec::new());
    for store in stores {
        match store {
            Store::Kda(k) => state.extend(k.parts_mut()),
            Store::Csa { index, .. } => rings.push(index.ring.buf_mut()),
        }
    }
    (state, rings)
}

pub(crate) fn deltas(stores: &mut [Store]) -> impl Iterator<Item = &mut KdaStore> {
    stores.iter_mut().filter_map(|s| match s {
        Store::Kda(k) => Some(k),
        Store::Csa { .. } => None,
    })
}

impl<R: RouterEntry> Body<R> {
    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }

    /// What a cut to at most `n` positions of a model standing at `pos` keeps, and why: every position, the
    /// empty model, or the nearest checkpoint at or below `n`. After a call that failed part of the way the
    /// stores hold other positions than `pos`, so only a checkpoint is kept.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        if self.held == pos {
            let floors = Floors {
                by_position: self.recorded_from(),
                restore: 0,
            };
            self.ckpt.kept_floored(n, pos, floors)
        } else {
            self.ckpt.kept(n.min(pos), self.held)
        }
    }

    /// The lowest position a cut takes back to by position: where the delta layers' states stand, every row
    /// past it a record of the last verify.
    fn recorded_from(&self) -> u32 {
        self.held - self.pass.as_deref().map_or(0, Pass::pending)
    }

    /// Every delta layer's state and conv ring on the host as the sequence stands, the rows of the last
    /// verify that stood folded in: a gate's readout. Blocking.
    pub fn delta_stores(&mut self, gpu: &Gpu) -> Result<Vec<Vec<f32>>, GpuError> {
        let stream = gpu.stream();
        self.apply_cut(stream)?;
        self.settle(stream)?;
        let parts = deltas(&mut self.stores).flat_map(|k| {
            let k: &KdaStore = k;
            k.parts()
        });
        Ok(parts
            .map(|b| b.to_host_vec(stream))
            .collect::<Result<_, _>>()?)
    }

    /// Every store that holds one position back to an empty sequence's.
    pub(crate) fn clear_stores(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        for k in deltas(&mut self.stores) {
            k.clear(gpu.stream())?;
        }
        self.ckpt.clear();
        self.turns.clear();
        self.tail = None;
        self.held = 0;
        self.forget_records();
        Ok(())
    }

    /// The next prompt call, of `n` ids from `from`, opens a user's message at each of `starts`: a point is
    /// taken where [`turn_marks`] says, and the one at the call's start is a turn's where a message starts
    /// right after it. Where the call's last walk has room for the tail ([`tail_inside`]) its point is one of
    /// that walk's too. Told before every call: an empty list forgets the last call's; a call that is not told
    /// ends at its tail and runs that by itself.
    pub fn turns_of(&mut self, starts: &[u32], (from, n): (u32, u32)) {
        let least = PROMPT_ROWS as u32;
        self.turns = turn_marks(
            starts,
            (from, from.saturating_add(n)),
            (least, CHECKPOINT_TAIL),
        );
        if from > 0 && opens_turn(starts, from, least) {
            self.turns.insert(0, from);
        }
        self.tail = self.units.bulk_least().and_then(|fewest| {
            let marks = self.ckpt.marks(from, from.saturating_add(n));
            let walk = (fewest, self.units.group());
            tail_inside(&marks, from, &self.turns, (least, CHECKPOINT_TAIL), walk)
        });
    }

    /// The last verify's rows dropped: the states were written by something other than the pass that would
    /// fold them in.
    pub(crate) fn forget_records(&mut self) {
        if let Some(pass) = self.pass.as_deref_mut() {
            pass.take_back(u32::MAX);
        }
    }

    /// A waiting cut carried out, ahead of the first launch after it: the stores from the checkpoint's
    /// slot, or zeroed for the empty model, and every delta store's stamp on the position the cut went to.
    pub(crate) fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if !self.ckpt.pending() {
            return Ok(());
        }
        let (mut state, mut rings) = lend(&mut self.stores);
        self.ckpt.apply_with(stream, &mut state, &mut rings)?;
        for k in deltas(&mut self.stores) {
            k.stand_at(stream, self.held)?;
        }
        Ok(())
    }

    /// Ahead of launches that write the rows of positions below `end`: the copy a checkpoint left
    /// waiting is enqueued, and waited for where they would write a row it reads.
    pub(crate) fn fence(&mut self, end: u32) -> Result<(), GpuError> {
        if self.ckpt.deferred().is_some() {
            let (_, rings) = lend(&mut self.stores);
            self.ckpt.kick(&rings)?;
        }
        self.ckpt.fence(end)
    }

    /// Refused by name unless the stores hold `pos` positions.
    pub(crate) fn stands_at(&self, pos: u32) -> Result<(), GpuError> {
        if self.held == pos {
            return Ok(());
        }
        let held = match self.held {
            NOWHERE => "no position".to_owned(),
            n => format!("{n} positions"),
        };
        Err(GpuError::shape(
            WHAT,
            format!(
                "a call at position {pos} on stores that hold {held}: cut back to a checkpoint or reset \
                 first"
            ),
        ))
    }
}

impl<R: RouterEntry> Marked for Body<R> {
    /// The common rule's, and the start of the call's last [`CHECKPOINT_TAIL`] ids, or of its last unit
    /// where a walk that streams whole layers would take one more for them ([`with_tail`]); not where that
    /// walk takes the point itself ([`Body::turns_of`]).
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        let walk = self.units.bulk_least().map(|_| self.units.group());
        let marks = self.ckpt.marks(from, to);
        if (self.tail).is_some_and(|at| from < at && at + CHECKPOINT_TAIL == to) {
            return marks;
        }
        with_tail(marks, from, (PROMPT_ROWS as u32, CHECKPOINT_TAIL), walk)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        self.stands_at(pos)?;
        self.apply_cut(gpu.stream())?;
        self.settle(gpu.stream())?;
        let (mut state, mut rings) = lend(&mut self.stores);
        let take = self
            .ckpt
            .take_with(gpu.stream(), pos, &mut state, &mut rings)?;
        if self.turns.contains(&pos) {
            self.ckpt.turn(pos)?;
        }
        Ok(take)
    }
}

impl<R: RouterEntry> Rollback for Body<R> {
    /// Back to `pos`: nothing at the position the stores stand at; a position the last verify's records
    /// reach, by dropping those past it; the empty model at 0; else the checkpoint at `pos`, put back at the
    /// next device call. Any other position is refused by name ([`Body::kept`] says what a cut keeps).
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        let recorded = self.held != NOWHERE && (self.recorded_from()..self.held).contains(&pos);
        let back = if recorded {
            self.held - pos
        } else {
            self.ckpt.cut(pos, self.held)?;
            u32::MAX
        };
        if let Some(pass) = self.pass.as_deref_mut().filter(|_| pos != self.held) {
            pass.take_back(back);
        }
        self.held = pos;
        Ok(())
    }
}
