//! The remapped route table: [`GemmKernels::enqueue_route`]'s table built
//! from ids that first go through a per-expert map — `map[id]` the expert's
//! slot in the card's stack, or [`HOST`] for an expert the host tier
//! computes. Built on the card by `gemm_route_remap` (declared in
//! `kernels32.rs`), read by every GEMM over the same slots and stack, of
//! either family.
//!
//! Slots that carry their place in the stack instead of an expert id (an
//! expert tier's block) take the same table through [`place_map`]: their
//! ids are the places, a [`HOST`] place the one id past the stack
//! (`gemm_place_ids`, [`Gemm32Kernels::enqueue_place_ids`]), which that map
//! sends back to the place, or to [`HOST`].
//!
//! A table is filled in one of two forms ([`RouteForm`]), word for word the
//! same. One block holds its counts in shared memory, so at 512 experts 16 of
//! its warps walk the slots, and a walk takes a pass a warp for every 512
//! slots: 381 passes, twice, for a prompt walk of 19,500 rows of ten slots.
//! Past [`ROUTE_LONG`] slots the fill goes over blocks of
//! [`ROUTE_BLOCK_SLOTS`] slots side by side, eight passes a walk at 512
//! experts whatever the table's length: every block's counts
//! (`gemm_route_count`), one block that turns them into first indices and
//! writes the tiles (`gemm_route_scan`), and every block's slots
//! (`gemm_route_fill`). Between the launches the counts are in the table's
//! own buffer (`GemmRoute::counts`).
//!
//! [`GemmKernels::enqueue_route`]: super::GemmKernels::enqueue_route

use super::GEMM_BN;
use super::GemmRoute;
use super::kernels32::Gemm32Kernels;
use super::route::{
    GEMM_MAX_EXPERTS, NO_EXPERT, ROUTE_BLOCK_SLOTS, ROUTE_HIST, ROUTE_LONG, ROUTE_THREADS,
    ROUTE_WARPS, count_words, gemm_max_tiles, tile_word,
};
use crate::fault::{FaultSink, FaultSite};
use crate::hybrid::HOST;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, thread, warp};

/// [`ROUTE_THREADS`] as the block width a launch takes.
const REMAP_THREADS_U32: u32 = ROUTE_THREADS as u32;
const _: () = assert!(REMAP_THREADS_U32 as usize == ROUTE_THREADS);
// The fill over blocks spells its block's slots and the most experts it takes
// in its launch contracts ([`count_words`]).
const _: () = assert!(ROUTE_BLOCK_SLOTS == 4096 && ROUTE_THREADS == 1024);
/// The block width of `gemm_place_ids`, which its launch contract spells.
const PLACE_THREADS: u32 = 256;

/// Slot `s`'s expert in the remapped route's walks over a chunk that ends at
/// `hi`: [`NO_EXPERT`] with `false` for a lane past the chunk and for a slot
/// whose id maps to [`HOST`] (the host serves it: no tile, not refused);
/// the mapped slot `map[id]` of the card's stack when it is below the
/// stack's first `e_n` experts; and [`NO_EXPERT`] with `true` — the slot the
/// count walk raises and the table lists as refused — for an id at or past
/// the map (`n_map`) or a map value at or past the stack that is not
/// [`HOST`].
///
/// # Safety
///
/// `hi <= ids.len()` and `n_map <= map.len()`.
#[inline(always)]
pub(super) unsafe fn remap_id(
    ids: &[u32],
    map: &[u32],
    s: usize,
    hi: usize,
    n_map: u32,
    n_experts: u32,
    e_n: usize,
) -> (u32, bool) {
    if s >= hi {
        return (NO_EXPERT, false);
    }
    // SAFETY: s < hi <= ids.len() by this fn's contract.
    let id = unsafe { *ids.get_unchecked(s) };
    if id >= n_map {
        return (NO_EXPERT, true);
    }
    // SAFETY: id < n_map <= map.len() by this fn's contract.
    let v = unsafe { *map.get_unchecked(id as usize) };
    if v == HOST {
        (NO_EXPERT, false)
    } else if v < n_experts && (v as usize) < e_n {
        (v, false)
    } else {
        (NO_EXPERT, true)
    }
}

/// What the remapped route's walks read: the slots' ids, the map and its entry
/// count, and the stack's experts as the launch names them and as the block's
/// counters hold them (`e_n`, at most the launch's).
#[derive(Clone, Copy)]
pub(super) struct Mapped<'a> {
    pub ids: &'a [u32],
    pub map: &'a [u32],
    pub n_map: u32,
    pub n_experts: u32,
    pub e_n: usize,
}

/// The count walk of a warp over its chunk `lo .. hi`, in slot order: per pass
/// the lowest lane of each group of equal mapped ids adds the group's size to
/// the warp's `row`, a word an expert. The chunk's refused slots are returned,
/// each raised on `raise` where the caller gives a sink: a table's slots are
/// raised by one walk of it.
///
/// # Safety
///
/// Every lane of the warp calls it, with the same chunk and row. [`remap_id`]'s
/// contract at `hi`, and `row` holds `src.e_n` words no other warp touches.
#[inline(always)]
pub(super) unsafe fn count_walk(
    src: Mapped<'_>,
    (lo, hi): (usize, usize),
    row: *mut u32,
    raise: Option<FaultSink>,
) -> u32 {
    let lane = warp::lane_id() as usize;
    let mut refused = 0u32;
    let mut base = lo;
    while base < hi {
        // SAFETY: this fn's contract.
        let (id, bad) = unsafe {
            remap_id(
                src.ids,
                src.map,
                base + lane,
                hi,
                src.n_map,
                src.n_experts,
                src.e_n,
            )
        };
        if let Some(fault) = raise
            && bad
        {
            fault.raise(FaultSite::ExpertId);
        }
        refused += warp::ballot(bad).count_ones();
        let peers = warp::match_any_sync(u32::MAX, id);
        if id != NO_EXPERT && peers.trailing_zeros() as usize == lane {
            // SAFETY: id < e_n, inside this warp's row; one lane per id, and
            // no other warp touches the row.
            unsafe { *row.add(id as usize) += peers.count_ones() };
        }
        warp::sync_mask(u32::MAX);
        base += 32;
    }
    refused
}

/// The stable fill of a warp over its chunk `lo .. hi`, in slot order: slot `s`
/// goes to its mapped expert's next free index in the warp's `row`, the lanes
/// of a pass that share an expert taking consecutive indices in lane (= slot)
/// order, and a refused slot to the chunk's next refused index, from
/// `next_bad`. A host slot is written nowhere.
///
/// # Safety
///
/// [`count_walk`]'s contract, with the row's words the chunk's first index of
/// each expert and `next_bad` its first refused one: as many indices of `cols`
/// from each as [`count_walk`] counted in the chunk are this warp's alone.
#[inline(always)]
pub(super) unsafe fn fill_walk(
    src: Mapped<'_>,
    (lo, hi): (usize, usize),
    row: *mut u32,
    mut next_bad: u32,
    cols: &mut DisjointSlice<u32>,
) {
    let lane = warp::lane_id() as usize;
    let mut base = lo;
    while base < hi {
        let s = base + lane;
        // SAFETY: this fn's contract.
        let (id, bad) =
            unsafe { remap_id(src.ids, src.map, s, hi, src.n_map, src.n_experts, src.e_n) };
        let peers = warp::match_any_sync(u32::MAX, id);
        let rank = (peers & warp::lanemask_lt()).count_ones();
        if id != NO_EXPERT {
            // SAFETY: id < e_n, inside this warp's row; the index is one of
            // the chunk's of its expert, and each slot writes its own.
            unsafe {
                let pos = *row.add(id as usize) + rank;
                *cols.get_unchecked_mut(pos as usize) = s as u32;
            }
        }
        let bads = warp::ballot(bad);
        if bad {
            // SAFETY: one of the chunk's refused indices; each slot writes its
            // own.
            unsafe {
                let pos = next_bad + (bads & warp::lanemask_lt()).count_ones();
                *cols.get_unchecked_mut(pos as usize) = s as u32;
            }
        }
        next_bad += bads.count_ones();
        warp::sync_mask(u32::MAX);
        if id != NO_EXPERT && peers.trailing_zeros() as usize == lane {
            // SAFETY: id < e_n, inside this warp's row; one lane per id, after
            // every lane of the pass has read the old index.
            unsafe { *row.add(id as usize) += peers.count_ones() };
        }
        warp::sync_mask(u32::MAX);
        base += 32;
    }
}

/// `n` words of shared memory at a stride of `pitch`, counts, turned in place
/// into the sum of those before each, from `first` on. The counts' sum and
/// `first`.
///
/// # Safety
///
/// `at` is the first of the `n` words, and no other thread touches them.
#[inline(always)]
pub(super) unsafe fn shared_starts(at: *mut u32, (n, pitch): (usize, usize), first: u32) -> u32 {
    let (mut run, mut w) = (first, 0usize);
    while w < n {
        // SAFETY: w < n, this fn's contract.
        unsafe {
            let p = at.add(w * pitch);
            let count = *p;
            *p = run;
            run += count;
        }
        w += 1;
    }
    run
}

/// The slots warp `wid < chunks` walks in block `b` of a fill of `n_slots`
/// slots over blocks: a whole number of passes of the block's
/// [`ROUTE_BLOCK_SLOTS`], the last ones short or empty.
#[inline(always)]
pub(super) fn block_chunk((b, n_slots): (usize, u32), chunks: usize, wid: usize) -> (usize, usize) {
    let end = (n_slots as usize).min((b + 1) * ROUTE_BLOCK_SLOTS);
    let per = ROUTE_BLOCK_SLOTS.div_ceil(chunks).div_ceil(32) * 32;
    let lo = b * ROUTE_BLOCK_SLOTS + wid * per;
    (lo, (lo + per).min(end))
}

/// The counts of block `b`'s slots of `n_slots` ([`block_chunk`]): `hist` a row
/// of `src.e_n` words a chunk, `bad_at` the chunks' refused slots, each raised
/// on `raise` ([`count_walk`]). The chunks, as many as the block's rows fit in
/// [`ROUTE_HIST`] words; every thread of the block may read them from here on.
///
/// # Safety
///
/// Every thread of a block of [`ROUTE_THREADS`] calls it with the same
/// arguments, `hist` [`ROUTE_HIST`] and `bad_at` [`ROUTE_WARPS`] words of its
/// shared memory nothing else touches; `src.ids` holds `n_slots` words,
/// `src.map` `src.n_map`, and `1 <= src.e_n <= ROUTE_THREADS`.
#[inline(always)]
pub(super) unsafe fn block_counts(
    src: Mapped<'_>,
    (b, n_slots): (usize, u32),
    (hist, bad_at): (*mut u32, *mut u32),
    raise: Option<FaultSink>,
) -> usize {
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let chunks = (ROUTE_HIST / src.e_n).min(ROUTE_WARPS);
    let mut i = tid;
    while i < chunks * src.e_n {
        // SAFETY: i < chunks · e_n <= ROUTE_HIST.
        unsafe { *hist.add(i) = 0 };
        i += ROUTE_THREADS;
    }
    thread::sync_threads();
    if wid < chunks {
        let span = block_chunk((b, n_slots), chunks, wid);
        // SAFETY: the span ends at or under n_slots, and row wid of `hist` is
        // this warp's alone.
        let refused = unsafe { count_walk(src, span, hist.add(wid * src.e_n), raise) };
        if warp::lane_id() == 0 {
            // SAFETY: wid < chunks <= ROUTE_WARPS; one lane a chunk.
            unsafe { *bad_at.add(wid) = refused };
        }
    }
    thread::sync_threads();
    chunks
}

/// The exclusive scan of `v` over the threads of a block of [`ROUTE_THREADS`],
/// in thread order.
///
/// # Safety
///
/// Every thread of the block calls it, and `wt` is 32 words of its shared
/// memory nothing else touches.
#[inline(always)]
pub(super) unsafe fn block_scan(v: u32, wt: *mut u32) -> u32 {
    let lane = warp::lane_id() as usize;
    let wid = thread::threadIdx_x() as usize / 32;
    let mut incl = v;
    let mut o = 1u32;
    while o < 32 {
        let up = warp::shuffle_up(incl, o);
        if lane as u32 >= o {
            incl += up;
        }
        o <<= 1;
    }
    if lane == 31 {
        // SAFETY: wid < 32.
        unsafe { *wt.add(wid) = incl };
    }
    thread::sync_threads();
    if wid == 0 {
        // SAFETY: lane < 32.
        let x = unsafe { *wt.add(lane) };
        let mut ix = x;
        let mut o = 1u32;
        while o < 32 {
            let up = warp::shuffle_up(ix, o);
            if lane as u32 >= o {
                ix += up;
            }
            o <<= 1;
        }
        warp::sync_mask(u32::MAX);
        // SAFETY: lane < 32; every lane read its slot before the sync.
        unsafe { *wt.add(lane) = ix - x };
    }
    thread::sync_threads();
    // SAFETY: wid < 32, published by the barrier above.
    incl - v + unsafe { *wt.add(wid) }
}

/// Expert `e`'s tiles: its `c` slots from index `off` of the slot list on, cut
/// at [`GEMM_BN`], from tile `toff` on. A tile past `max_tiles` is not written
/// and raises [`FaultSite::ExpertId`]: [`gemm_max_tiles`] bounds them all, and
/// it is kept loud.
///
/// # Safety
///
/// `tiles` holds two words of each of `max_tiles` tiles, and no other thread
/// writes the expert's.
#[inline(always)]
pub(super) unsafe fn expert_tiles(
    e: u32,
    (c, off, toff): (u32, u32, u32),
    max_tiles: u32,
    tiles: &mut DisjointSlice<u32>,
    fault: FaultSink,
) {
    let mut i = 0u32;
    while i < c.div_ceil(GEMM_BN as u32) {
        let tix = (toff + i) as usize;
        if tix < max_tiles as usize {
            let len = (c - i * GEMM_BN as u32).min(GEMM_BN as u32);
            // SAFETY: tix < max_tiles, so both words are inside tiles, and the
            // tile is this expert's.
            unsafe {
                *tiles.get_unchecked_mut(2 * tix) = e;
                *tiles.get_unchecked_mut(2 * tix + 1) = tile_word(off + i * GEMM_BN as u32, len);
            }
        } else {
            fault.raise(FaultSite::ExpertId);
        }
        i += 1;
    }
}

/// Blocks whose counts one thread of `gemm_route_scan` reads ahead of the sum.
const COUNT_AHEAD: usize = 8;

/// Column `at` of the blocks' counts (`blocks` rows of `pitch` words) at the
/// [`COUNT_AHEAD`] blocks from `b`, zero past the last: every read issued
/// before any is used.
///
/// # Safety
///
/// `counts` holds `blocks · pitch` words, `at < pitch`, and no thread writes
/// the column while it is read.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn counts_ahead(
    counts: *const u32,
    (blocks, pitch): (usize, usize),
    at: usize,
    b: usize,
) -> [u32; COUNT_AHEAD] {
    let mut v = [0u32; COUNT_AHEAD];
    for k in 0..COUNT_AHEAD {
        thread::__unroll_config::<0>();
        if b + k < blocks {
            // SAFETY: b + k < blocks and at < pitch, this fn's contract.
            v[k] = unsafe { *counts.add((b + k) * pitch + at) };
        }
    }
    v
}

/// The sum of column `at` of the blocks' counts.
///
/// # Safety
///
/// [`counts_ahead`]'s contract.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
pub(super) unsafe fn column_sum(
    counts: *const u32,
    (blocks, pitch): (usize, usize),
    at: usize,
) -> u32 {
    let (mut sum, mut b) = (0u32, 0usize);
    while b < blocks {
        // SAFETY: this fn's contract.
        let v = unsafe { counts_ahead(counts, (blocks, pitch), at, b) };
        for k in 0..COUNT_AHEAD {
            thread::__unroll_config::<0>();
            sum += v[k];
        }
        b += COUNT_AHEAD;
    }
    sum
}

/// Column `at` of the blocks' counts turned in place into each block's first
/// index, from `first` on: the counts of the blocks before it added up.
///
/// # Safety
///
/// [`counts_ahead`]'s contract, and no other thread touches the column.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
pub(super) unsafe fn column_starts(
    counts: *mut u32,
    (blocks, pitch): (usize, usize),
    at: usize,
    first: u32,
) {
    let (mut run, mut b) = (first, 0usize);
    while b < blocks {
        // SAFETY: this fn's contract.
        let v = unsafe { counts_ahead(counts, (blocks, pitch), at, b) };
        for k in 0..COUNT_AHEAD {
            thread::__unroll_config::<0>();
            if b + k < blocks {
                // SAFETY: b + k < blocks and at < pitch, this fn's contract.
                unsafe { *counts.add((b + k) * pitch + at) = run };
            }
            run += v[k];
        }
        b += COUNT_AHEAD;
    }
}

/// How a remapped table is filled; the table is the same, word for word, and
/// so are its faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteForm {
    /// One launch of one block (`gemm_route_remap`).
    OneBlock,
    /// Three launches, the slots cut over blocks (module doc).
    Blocks,
}

impl RouteForm {
    /// The form of a fill of `n_slots` slots of `route`: over blocks past
    /// [`ROUTE_LONG`] slots, where the table holds their counts.
    #[must_use]
    pub fn of(route: &GemmRoute, n_slots: usize) -> RouteForm {
        if n_slots > ROUTE_LONG && route.counts.is_some() {
            RouteForm::Blocks
        } else {
            RouteForm::OneBlock
        }
    }
}

/// The map that routes a stack of `n_experts` experts by place: entries
/// `0 .. n_experts` the places themselves, then [`HOST`] — so the ids
/// [`Gemm32Kernels::enqueue_place_ids`] writes reach the stack slot each
/// place names, a [`HOST`] place (id `n_experts`) reaches the host, and a
/// place in `[n_experts, HOST)` is an id past the map, which the route
/// refuses and raises. A stack past a route table's `GEMM_MAX_EXPERTS` is
/// refused by name. Load-time only.
pub fn place_map(n_experts: usize) -> Result<Vec<u32>, GpuError> {
    if !(1..=GEMM_MAX_EXPERTS).contains(&n_experts) {
        return Err(GpuError::shape(
            "gemm::place_map",
            format!("a stack of {n_experts} experts: a route table takes 1 to {GEMM_MAX_EXPERTS}"),
        ));
    }
    let n = launch_u32("gemm::place_map", "n_experts", n_experts)?;
    Ok((0..n).chain(std::iter::once(HOST)).collect())
}

impl Gemm32Kernels {
    /// Enqueue the route table for `n_slots` slots whose expert ids are
    /// `ids[0..n_slots]` (slot `token · top_k + k`), each id mapped through
    /// `map` (`map.len()` experts, entry `e` the expert's slot in the stack
    /// the table routes over, or [`HOST`]), read on the card: no host
    /// synchronisation, capturable. The table is
    /// [`GemmKernels::enqueue_route`]'s over the mapped ids, less the slots
    /// that map to [`HOST`]: those are neither in a tile nor refused, so
    /// every GEMM over the table leaves their output rows as they were. An id
    /// at or past `map.len()`, or a map value at or past the table's expert
    /// count that is not [`HOST`], raises [`FaultSite::ExpertId`] on `fault`
    /// and lists its slot as refused (NaN outputs).
    ///
    /// The slot list then holds the listed slots at its start and the
    /// refused ones at its end (`GemmRoute::refused_back`); the entries
    /// between them — as many as there are host slots — are not written by
    /// this fill and hold nothing a reader may use.
    ///
    /// One launch, or three for a long table ([`RouteForm::of`]).
    ///
    /// [`GemmKernels::enqueue_route`]: super::GemmKernels::enqueue_route
    /// [`FaultSite::ExpertId`]: crate::FaultSite::ExpertId
    pub fn enqueue_route_remap(
        &self,
        stream: &CudaStream,
        ids: &DeviceBuffer<u32>,
        map: &DeviceBuffer<u32>,
        n_slots: usize,
        route: &mut GemmRoute,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let form = RouteForm::of(route, n_slots);
        self.enqueue_route_remap_by(form, stream, ids, map, n_slots, route, fault)
    }

    /// [`Gemm32Kernels::enqueue_route_remap`] in `form`, for the gates and
    /// benches that hold one form to the other: the blocks over a table that
    /// holds no counts are refused by name.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fill's arguments beside its form (rust-quality R8)"
    )]
    pub fn enqueue_route_remap_by(
        &self,
        form: RouteForm,
        stream: &CudaStream,
        ids: &DeviceBuffer<u32>,
        map: &DeviceBuffer<u32>,
        n_slots: usize,
        route: &mut GemmRoute,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "Gemm32Kernels::enqueue_route_remap";
        if n_slots == 0 || n_slots > route.max_slots || ids.len() < n_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= n_slots <= the table's {} slots and ids.len() {} >= n_slots, got \
                     {n_slots}",
                    route.max_slots,
                    ids.len()
                ),
            ));
        }
        if map.is_empty() || map.len() >= HOST as usize {
            return Err(GpuError::shape(
                what,
                format!("the map holds 1 to {} experts, got {}", HOST - 1, map.len()),
            ));
        }
        let held = route.counts.as_ref().map_or(0, DeviceBuffer::len);
        if form == RouteForm::Blocks
            && (held == 0 || held < count_words(route.max_slots, route.n_experts))
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "a table of {} slots over {} experts filled over blocks, which holds {held} \
                     counts: tables past {ROUTE_LONG} slots over 2 to {} experts hold them",
                    route.max_slots,
                    route.n_experts,
                    ROUTE_THREADS - 1
                ),
            ));
        }
        route.invalidate_dense(stream)?;
        let max_tiles = gemm_max_tiles(n_slots, route.n_experts);
        let n_slots_u = launch_u32(what, "n_slots", n_slots)?;
        let n_map = launch_u32(what, "n_map", map.len())?;
        let n_experts = launch_u32(what, "n_experts", route.n_experts)?;
        let max_tiles = launch_u32(what, "max_tiles", max_tiles)?;
        let one = LaunchConfig1D::new(1, REMAP_THREADS_U32, 0);
        let m = &self.module;
        match (form, &mut route.counts) {
            (RouteForm::Blocks, Some(counts)) => {
                let blocks = launch_u32(what, "blocks", n_slots.div_ceil(ROUTE_BLOCK_SLOTS))?;
                let all = LaunchConfig1D::new(blocks, REMAP_THREADS_U32, 0);
                let prep = m.prepare_gemm_route_count(all)?;
                m.gemm_route_count(
                    stream, &prep, ids, map, n_slots_u, n_map, n_experts, blocks, counts, fault,
                )?;
                let prep = m.prepare_gemm_route_scan(one)?;
                m.gemm_route_scan(
                    stream,
                    &prep,
                    n_slots_u,
                    n_experts,
                    blocks,
                    max_tiles,
                    counts,
                    &mut route.tiles,
                    &mut route.n_tiles,
                    fault,
                )?;
                let prep = m.prepare_gemm_route_fill(all)?;
                m.gemm_route_fill(
                    stream,
                    &prep,
                    ids,
                    map,
                    n_slots_u,
                    n_map,
                    n_experts,
                    blocks,
                    counts,
                    &mut route.cols,
                )?;
            }
            _ => {
                let prep = m.prepare_gemm_route_remap(one)?;
                m.gemm_route_remap(
                    stream,
                    &prep,
                    ids,
                    map,
                    n_slots_u,
                    n_map,
                    n_experts,
                    max_tiles,
                    &mut route.cols,
                    &mut route.tiles,
                    &mut route.n_tiles,
                    fault,
                )?;
            }
        }
        route.filled = Some(n_slots);
        Ok(())
    }

    /// Enqueue the remapped route's ids of `n_slots` slots that carry a
    /// place in a stack of `n_experts` experts, not an expert id
    /// (`gemm_place_ids`): a place as it is, [`HOST`] as `n_experts`, the ids
    /// [`place_map`]'s map of that stack sends back to each place. No slot,
    /// a stack of no expert, and buffers short of `n_slots` are refused by
    /// name. One launch; asynchronous, allocation-free, capturable.
    pub fn enqueue_place_ids(
        &self,
        stream: &CudaStream,
        sel: &DeviceBuffer<u32>,
        (n_slots, n_experts): (usize, usize),
        ids: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let what = "Gemm32Kernels::enqueue_place_ids";
        if n_slots == 0 || n_experts == 0 || sel.len() < n_slots || ids.len() < n_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "{n_slots} slots of a stack of {n_experts} experts from {} places into {} \
                     ids: at least one of each, both buffers long enough",
                    sel.len(),
                    ids.len()
                ),
            ));
        }
        let n = launch_u32(what, "n_slots", n_slots)?;
        let n_experts = launch_u32(what, "n_experts", n_experts)?;
        let grid = n.div_ceil(PLACE_THREADS);
        let prep =
            self.module
                .prepare_gemm_place_ids(LaunchConfig1D::new(grid, PLACE_THREADS, 0))?;
        self.module
            .gemm_place_ids(stream, &prep, sel, n, n_experts, ids)?;
        Ok(())
    }
}
