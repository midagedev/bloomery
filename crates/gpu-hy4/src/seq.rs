//! A sequence of Hy4-flash: what it holds, the points a cut goes back to, and its state saved and put
//! back ([`bloomery_gpu::checkpoint::pointed`]).
//!
//! Every piece of a sequence, and what a point and a saved state hold of it. A piece missing here would
//! be a wrong answer with no error, so a store added to [`Store`] or to [`crate::Seq`] gets its row:
//!
//! | piece | a point | a saved state |
//! |---|---|---|
//! | a sparse layer's cache rows, 576 f16 a position | none: a position after the cut writes its row before any launch reads it | the rows of every position held |
//! | its pooled keys, 128 f16 a pool of four | none, as the rows | the keys of every pool held |
//! | its index rows, 256 f16 a position in a ring | those of the pool still open: the [`Tail`] | the same |
//! | a window layer's ring of `W` rows, 576 f16 a position | the `W - 1` rows below the position ([`RingWindow`]) | the same |
//! | the engram history, the last `n - 1` ids on the host | the [`Tail`]'s last words | the same |
//! | the position | the ledger's | the state's own |
//!
//! A saved state also carries the points a later request is likely to go back to
//! ([`runtime::seqstate::Ledger::save_points`]), each as the second column says.
//!
//! What a sequence leaves behind and no state holds:
//! - a sparse layer's scores, its list and the list's count: every launch writes them before it reads them;
//! - a verify that waits for its commit: it is committed whole before any copy ([`Body::apply_cut`]);
//! - a draft's side. The DFly2.1 draft has no context of its own: it reads the cache rows above, and the
//!   lists and the hidden row of the last pass, which its tap ([`crate::draft_tap`]) holds. A put-back
//!   clears the tap and the prompt call after it fills it. So a state is the same with a draft and without;
//! - an image: its rows stand at ordinary positions of the stores above, and each left the history a dead
//!   id. Which image it was is the server's record (`serve::media`), which its cache is keyed by;
//! - where the experts stand: the residency is the load's, whatever sequence runs;
//! - the engram rows read ahead: a running call's, dropped with it.

use std::num::NonZeroUsize;

use bloomery_gpu::checkpoint::pointed::{PointBody, PointStores};
use bloomery_gpu::checkpoint::saved::Spans;
use bloomery_gpu::checkpoint::{Checkpoints, RingWindow, price_windowed};
use bloomery_gpu::latent::{INDEX_HEAD, INDEX_ROW, POOL};
use bloomery_gpu::{DeviceBufferRaw, Gpu, GpuError, Pitched, Window, WindowMut, dtod_2d};
use cuda_core::{CudaStream, DeviceBuffer};
use engram::hash::History;
use model::arch::hy4::hparams::Hparams;
use model::arch::place_hybrid::CheckpointHost;
use runtime::seqstate::{Take, opens_turn, turn_marks};

use crate::batch::{INDEX_RING, PASS_ROWS};
use crate::body::{Body, ROW, Sparse, Store};

/// What this file's refusals name.
const WHAT: &str = "hy4 sequence state";

/// The spacing of a prompt call's checkpoints inside it, beside those at its start and its end and where a
/// user's message opens ([`Body::turns_of`]). A point is 17.7 MB of host memory at the released widths
/// whatever its position [derived: [`checkpoint_host`]].
pub const CHECKPOINT_EVERY: u32 = 65_536;

/// The points a sequence holds past those one call over its context takes: a later call's own start and
/// end, and the starts of the user's messages, which an edited message, a branch and a new conversation
/// under the same system prompt go back to. Ten points of 177 MB together at 262,144 positions [derived].
pub const CHECKPOINT_SPARE: u32 = 5;

/// The positions past its context a sequence's ledger is sized for.
const PAST: u32 = CHECKPOINT_SPARE * CHECKPOINT_EVERY;

/// The most index rows a pool still open holds.
const OPEN: usize = POOL - 1;

/// The bytes of an index row.
const INDEX_BYTES: usize = INDEX_ROW * size_of::<u16>();

// The tail is lent to the checkpoints as f32 words.
const _: () = assert!(INDEX_BYTES.is_multiple_of(size_of::<f32>()));

/// The f32 words of a [`Tail`] of `sparse` layers and a history of `grams` ids.
const fn tail_words(sparse: usize, grams: usize) -> usize {
    sparse * OPEN * INDEX_BYTES / size_of::<f32>() + grams
}

/// The sparse layers of `hp`, and the ids of its engram history.
fn tail_shape(hp: &Hparams) -> (usize, usize) {
    let sparse = (0..hp.n_layer).filter(|&l| hp.dsa(l)).count();
    (sparse, hp.engram.as_ref().map_or(0, |e| e.ngram - 1))
}

/// The window layers' rings, of which a point keeps the rows the next position reads.
fn ring_window(hp: &Hparams) -> RingWindow {
    RingWindow {
        planes: (0..hp.n_layer).filter(|&l| !hp.dsa(l)).count(),
        n_kv: 1,
        head: ROW,
        rows: hp.window,
        window: hp.window,
    }
}

/// What a sequence's points pin on the host, by the widths alone: the plan's term, and the ledger
/// [`Points`] makes.
#[must_use]
pub fn checkpoint_host(hp: &Hparams) -> CheckpointHost {
    let (sparse, grams) = tail_shape(hp);
    let lens = [tail_words(sparse, grams)];
    CheckpointHost {
        price: price_windowed(&lens, &ring_window(hp), CHECKPOINT_EVERY),
        past: u64::from(PAST),
    }
}

/// The host bytes of a saved sequence of `n` positions
/// ([`bloomery_gpu::checkpoint::pointed::PointSeq::bytes`]'s terms at plan time): each sparse layer's rows
/// and pooled keys, and the stores of one position at the state's own and at each point a save carries at
/// most, the first, the last user's message, the last and the anchors between.
#[must_use]
pub fn seq_bytes(hp: &Hparams, n: usize) -> u64 {
    state_bytes(tail_shape(hp).0, checkpoint_host(hp).price.point_bytes, n)
}

/// [`seq_bytes`] of `sparse` layers and points of `point` bytes.
fn state_bytes(sparse: usize, point: u64, n: usize) -> u64 {
    let pos = u32::try_from(n).unwrap_or(u32::MAX);
    let anchors = (0..u32::BITS)
        .map_while(|i| {
            CHECKPOINT_EVERY
                .checked_shl(i)
                .filter(|&a| a >> i == CHECKPOINT_EVERY)
        })
        .take_while(|&a| a < pos)
        .count();
    // The first, the last user's message and the last. No length rules one of them out: calls of a few ids
    // each leave all three within a pass's rows.
    let carried = 3 + anchors;
    let values = n * ROW + n.div_ceil(POOL) * INDEX_HEAD;
    (sparse * values * size_of::<u16>()) as u64 + point * (1 + carried) as u64
}

/// The index rows of the pool open at `pos`: each one's place in the tail, and its byte in the ring.
fn open_rows(pos: u32) -> impl Iterator<Item = (usize, usize)> {
    let pos = pos as usize;
    (pos - pos % POOL..pos)
        .enumerate()
        .map(|(j, p)| (j, (p % INDEX_RING) * INDEX_BYTES))
}

fn copy_index_row<S, D>(
    stream: &CudaStream,
    src: (&DeviceBuffer<S>, usize),
    dst: (&mut DeviceBuffer<D>, usize),
) -> Result<(), GpuError> {
    let one = Pitched {
        width: INDEX_BYTES,
        rows: 1,
        dev_pitch: INDEX_BYTES,
        host_pitch: INDEX_BYTES,
    };
    dtod_2d(stream, src, dst, one)
}

/// What a sequence holds at one position beside its window rings, in one buffer the checkpoints copy
/// whole: for each sparse layer, in layer order, the index rows of the pool open there (row `j` position
/// `pos - pos % POOL + j`'s, zeros past the position), then the engram history's ids as their bits, oldest
/// first. It holds a position only from [`Tail::fill`] to the copy after it, or from a copy into it to
/// [`Tail::put_back`]. Under 20 KB on the card, counted with no store.
struct Tail {
    words: DeviceBuffer<f32>,
    grams: usize,
}

impl Tail {
    fn history_at(&self) -> usize {
        self.words.num_bytes() - self.grams * size_of::<u32>()
    }

    /// The tail of `stores` at `pos`, `hist` the engram history there. Refused by name for a history of
    /// another position or length.
    fn fill(
        &mut self,
        stream: &CudaStream,
        stores: &[Store],
        pos: u32,
        hist: Option<&History>,
    ) -> Result<(), GpuError> {
        let ids = hist.map_or(&[][..], History::tokens);
        let next = hist.map_or(u64::from(pos), History::next_pos);
        if ids.len() != self.grams || next != u64::from(pos) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a copy of position {pos} with an engram history of {} ids at position {next}: the \
                     model's holds {}",
                    ids.len(),
                    self.grams
                ),
            ));
        }
        self.words.zero_raw(stream)?;
        let sparse = stores.iter().filter_map(|s| match s {
            Store::Dsa(d) => Some(d),
            Store::Swa { .. } => None,
        });
        for (i, d) in sparse.enumerate() {
            for (j, at) in open_rows(pos) {
                let to = (i * OPEN + j) * INDEX_BYTES;
                copy_index_row(stream, (d.index.buf(), at), (&mut self.words, to))?;
            }
        }
        if self.grams > 0 {
            let at = self.history_at();
            WindowMut::<u32>::of_mut(&mut self.words, at, self.grams)?
                .copy_from_host(stream, ids)?;
        }
        Ok(())
    }

    /// The index rows back in `stores`, which then stand at `pos`, and the engram history there. Waits for
    /// the copies ahead of it.
    fn put_back(
        &self,
        stream: &CudaStream,
        stores: &mut [Store],
        pos: u32,
    ) -> Result<Option<History>, GpuError> {
        let sparse = stores.iter_mut().filter_map(|s| match s {
            Store::Dsa(d) => Some(d),
            Store::Swa { .. } => None,
        });
        for (i, d) in sparse.enumerate() {
            for (j, at) in open_rows(pos) {
                let from = (i * OPEN + j) * INDEX_BYTES;
                copy_index_row(stream, (&self.words, from), (d.index.buf_mut(), at))?;
            }
        }
        if self.grams == 0 {
            return Ok(None);
        }
        let ids = Window::<u32>::of(&self.words, self.history_at(), self.grams)?;
        Ok(Some(History::of(ids.to_host_vec(stream)?, u64::from(pos))))
    }
}

/// The window layers' rings, in layer order.
fn rings(stores: &mut [Store]) -> Vec<&mut DeviceBuffer<u16>> {
    stores
        .iter_mut()
        .filter_map(|s| match s {
            Store::Swa { ring } => Some(ring.buf_mut()),
            Store::Dsa(_) => None,
        })
        .collect()
}

/// One sequence's points ([`Checkpoints`]) and the buffer their stores of one position pass through.
pub(crate) struct Points {
    pub(crate) copies: Checkpoints,
    tail: Tail,
}

impl Points {
    /// The points of a sequence of `ctx` positions of `hp`, none taken.
    pub(crate) fn new(gpu: &Gpu, hp: &Hparams, ctx: usize) -> Result<Points, GpuError> {
        Points::of(gpu, tail_shape(hp), ring_window(hp), ctx)
    }

    fn of(
        gpu: &Gpu,
        (sparse, grams): (usize, usize),
        win: RingWindow,
        ctx: usize,
    ) -> Result<Points, GpuError> {
        let words = tail_words(sparse, grams);
        let positions = ctx + PAST as usize;
        Ok(Points {
            copies: Checkpoints::sequence_windowed(
                gpu.context(),
                vec![words],
                win,
                positions,
                CHECKPOINT_EVERY,
            )?,
            tail: Tail {
                words: DeviceBuffer::zeroed(gpu.stream(), words)?,
                grams,
            },
        })
    }

    /// Refused by name where a sequence's points pin other bytes than `planned` counts for one of `ctx`
    /// positions: the host's room was read against the plan's. Nothing to hold on a plan that counts none.
    pub(crate) fn counted(
        &self,
        planned: Option<CheckpointHost>,
        ctx: usize,
    ) -> Result<(), GpuError> {
        let Some(planned) = planned else {
            return Ok(());
        };
        let counted = planned
            .bytes(ctx as u64, NonZeroUsize::MIN)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let pins = self.copies.bytes() * self.copies.capacity() as u64;
        if pins == counted {
            return Ok(());
        }
        Err(GpuError::shape(
            WHAT,
            format!(
                "a sequence's checkpoints pin {pins} B on the host; the plan counted {counted} B"
            ),
        ))
    }

    /// The points of another sequence of `ctx` positions of the same model, `stores` its layers', none taken.
    pub(crate) fn like(&self, gpu: &Gpu, stores: &[Store], ctx: usize) -> Result<Points, GpuError> {
        let win = self.copies.window().ok_or(GpuError::State {
            what: WHAT,
            missing: "the window of the live sequence's points",
        })?;
        let sparse = stores.iter().filter(|s| matches!(s, Store::Dsa(_))).count();
        Points::of(gpu, (sparse, self.tail.grams), win, ctx)
    }

    /// A point of `stores` at `pos`, `hist` the engram history there; nothing where one stands. The window
    /// rows are waited for: a ring of `W` rows holds the `W - 1` a point keeps and one more, so the second
    /// position written after the point would take one of them.
    pub(crate) fn take(
        &mut self,
        stream: &CudaStream,
        stores: &mut [Store],
        pos: u32,
        hist: Option<&History>,
    ) -> Result<Take, GpuError> {
        self.tail.fill(stream, stores, pos, hist)?;
        let mut rings = rings(stores);
        let mut tail = [&mut self.tail.words];
        let take = self.copies.take_with(stream, pos, &mut tail, &mut rings)?;
        self.copies.kick(&rings)?;
        self.copies.land()?;
        Ok(take)
    }

    /// The cut that waits carried out on `stores`, which then stand at `pos`: the engram history there,
    /// `None` at 0, whose stores hold nothing a launch reads.
    pub(crate) fn apply(
        &mut self,
        stream: &CudaStream,
        stores: &mut [Store],
        pos: u32,
    ) -> Result<Option<History>, GpuError> {
        let mut tail = [&mut self.tail.words];
        self.copies
            .apply_with(stream, &mut tail, &mut rings(stores))?;
        if pos == 0 {
            return Ok(None);
        }
        self.tail.put_back(stream, stores, pos)
    }
}

impl PointBody for Body {
    const WHAT: &'static str = self::WHAT;

    /// The tail is filled here: a save copies it as the stores of the state's own position.
    fn settled(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        self.held_at(pos)?;
        self.apply_cut(gpu.stream())?;
        let hist = self.host.hash.as_ref().map(|(_, hist)| hist);
        self.ckpt.tail.fill(gpu.stream(), &self.stores, pos, hist)
    }

    fn reach(&mut self, n: usize) -> Result<(), GpuError> {
        self.fit(0, n)
    }

    fn lend(&mut self, n: usize) -> Result<PointStores<'_>, GpuError> {
        let (mut rows, mut planes) = (Vec::new(), Vec::new());
        for store in &mut self.stores {
            match store {
                Store::Dsa(d) => {
                    let Sparse { cache, pooled, .. } = &mut **d;
                    let (row, key) = (cache.cols(), pooled.cols());
                    rows.push(Spans::by_position(cache.buf_mut(), 1, 0, n, row)?);
                    rows.push(Spans::by_pool(pooled.buf_mut(), 1, 0, n, (POOL, key))?);
                }
                Store::Swa { ring } => planes.push(ring.buf_mut()),
            }
        }
        Ok(PointStores {
            who: &self.who,
            rows,
            recurrent: vec![&mut self.ckpt.tail.words],
            planes,
            ckpt: &mut self.ckpt.copies,
        })
    }

    /// The tail put back holds the index rows and the engram history of `n`.
    fn stand(&mut self, gpu: &Gpu, n: u32) -> Result<(), GpuError> {
        let back = self.ckpt.tail.put_back(gpu.stream(), &mut self.stores, n)?;
        self.stands_at(n, back);
        self.drop_verify();
        self.untap();
        Ok(())
    }
}

impl Body {
    /// The stores hold `n` positions, `back` the engram history there where it was put back with them.
    pub(crate) fn stands_at(&mut self, n: u32, back: Option<History>) {
        if let (Some(back), Some((_, hist))) = (back, self.host.hash.as_mut()) {
            *hist = back;
        }
        self.held = n;
    }

    /// The next prompt call, of `n` ids from `from`, opens a user's message at each of `starts`: a point is
    /// taken at the first and at the last of those [`turn_marks`] names, the two a save carries
    /// ([`runtime::seqstate::Ledger::save_points`]), and the one at the call's start is a message's where one
    /// opens right after it. Each ends a walk of the call, so a call walks at most two times more for them,
    /// and none stands closer than a pass's rows to the one before. Told before every call: an empty list
    /// forgets the last call's.
    pub fn turns_of(&mut self, starts: &[u32], (from, n): (u32, u32)) {
        let rows = self.pass().map_or(1, |pass| pass.shape().rows);
        self.turns = turns_in(starts, (from, n), rows.min(PASS_ROWS) as u32);
    }
}

/// [`Body::turns_of`] of a pass of `least` rows.
fn turns_in(starts: &[u32], (from, n): (u32, u32), least: u32) -> Vec<u32> {
    // One id, the call's last, is the least a mark leaves behind it: the walk there needs one.
    let mut turns = turn_marks(starts, (from, from.saturating_add(n)), (least, 1));
    if turns.len() > 2 {
        turns.drain(1..turns.len() - 1);
    }
    if from > 0 && opens_turn(starts, from, least) {
        turns.insert(0, from);
    }
    turns
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released file's layers: 12 sparse and 30 window layers of 512 rows.
    const SPARSE: usize = 12;
    const WINDOW: RingWindow = RingWindow {
        planes: 30,
        n_kv: 1,
        head: ROW,
        rows: 512,
        window: 512,
    };

    /// The pool still open has its rows and no other: none at a pool's end, three before the next, and the
    /// ring's first rows once the positions pass its end.
    #[test]
    fn the_open_pool_is_the_rows_past_the_last_whole_one() {
        let of = |pos| {
            open_rows(pos)
                .map(|(j, at)| (j, at / INDEX_BYTES))
                .collect::<Vec<_>>()
        };
        assert_eq!(of(0), []);
        assert_eq!(of(8), []);
        assert_eq!(of(11), [(0, 8), (1, 9), (2, 10)]);
        // 1,027 rows are no whole pools: the pool of positions 1,024 to 1,027 wraps inside.
        assert_eq!(INDEX_RING, 1_027);
        assert_eq!(of(1_027), [(0, 1_024), (1, 1_025), (2, 1_026)]);
        assert_eq!(of(1_030), [(0, 1), (1, 2)]);
        let wraps = 1_027 * 3 + 1;
        assert_eq!(wraps % POOL as u32, 2);
        assert_eq!(of(wraps), [(0, 1_026), (1, 0)]);
    }

    /// A point's bytes and a state's at the released widths, the terms written out.
    #[test]
    fn a_state_of_the_released_widths_is_its_terms() {
        let point = price_windowed(&[tail_words(SPARSE, 2)], &WINDOW, CHECKPOINT_EVERY).point_bytes;
        assert_eq!(point, 30 * 511 * 576 * 2 + 12 * 3 * 512 + 2 * 4);
        // The rows and the keys of 32,768 positions are 14,592 B each; the state's own position, the first
        // point, the last message's and the last.
        assert_eq!(
            state_bytes(SPARSE, point, 32_768),
            32_768 * 14_592 + 4 * point
        );
        // Past 65,536 and 131,072, an anchor each.
        assert_eq!(
            state_bytes(SPARSE, point, 262_144),
            262_144 * 14_592 + 6 * point
        );
        // A state of a few short calls holds its three points too; its open pool has a key of its own.
        assert_eq!(
            state_bytes(SPARSE, point, 230),
            (230 * 576 + 58 * 128) * 2 * 12 + 4 * point
        );
    }

    /// A call's marks are its first message and its last, none within a pass of the call's start; a call
    /// that opens with a message marks its own start.
    #[test]
    fn a_call_marks_its_first_message_and_its_last() {
        assert!(turns_in(&[], (0, 9_000), 512).is_empty());
        assert!(turns_in(&[100], (0, 9_000), 512).is_empty());
        assert_eq!(turns_in(&[600], (0, 9_000), 512), [600]);
        assert_eq!(
            turns_in(&[600, 3_000, 5_000, 8_000], (0, 9_000), 512),
            [600, 8_000]
        );
        assert_eq!(turns_in(&[4_001], (4_000, 500), 512), [4_000]);
        assert_eq!(
            turns_in(&[4_001, 6_000], (4_000, 3_000), 512),
            [4_000, 6_000]
        );
        // The same start at 0 is the empty model, which needs no point.
        assert!(turns_in(&[1], (0, 500), 512).is_empty());
    }
}
