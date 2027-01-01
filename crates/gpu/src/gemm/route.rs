//! The route table: the slots grouped by expert, ascending slot order within
//! an expert, cut into tiles of at most [`GEMM_BN`] columns, built on the
//! card by `gemm_route` (declared in `kernels.rs`) and read by every GEMM
//! over the same slots and stack.

use super::{GEMM_BN, GEMM_MAX_SLOTS, GEMM_SLOT_CAP, GemmKernels};
use crate::fault::FaultSink;
use crate::host::bulk::Cells;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};

/// Experts one stack may have — the route kernel's counters live in shared
/// memory, one per (chunk, expert), at least one chunk's.
pub(super) const GEMM_MAX_EXPERTS: usize = 1024;
/// The order a launch's blocks take the pairs of a route tile and a tile of
/// the weight's rows. Every block's output is the same under either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOrder {
    /// Every row tile of a route tile, then the next route tile's: a table
    /// over many experts, whose tiles each read their own matrix.
    Tiles,
    /// Every route tile of a row tile, then the next row tile's: a table whose
    /// tiles all read one matrix, so the blocks that read one row tile run
    /// side by side and each weight byte leaves the card's memory once,
    /// whatever the matrix's size beside the L2.
    Rows,
}

/// Threads of the route kernel.
pub(super) const ROUTE_THREADS: usize = 1024;
/// [`ROUTE_THREADS`] as the block width a launch takes.
const ROUTE_THREADS_U32: u32 = ROUTE_THREADS as u32;
/// Warps of the route kernel: the most chunks the slots are cut into.
pub(super) const ROUTE_WARPS: usize = ROUTE_THREADS / 32;
/// u32 words of the route kernel's per-chunk counts, one per (chunk,
/// expert): a stack of `e` experts is cut into `min(ROUTE_WARPS,
/// ROUTE_HIST / e)` chunks.
pub(super) const ROUTE_HIST: usize = 8192;
/// A staged id the route refused (past the stack) or a lane past the slots.
pub(super) const NO_EXPERT: u32 = u32::MAX;
/// Slots a remapped fill takes in one block (`gemm_route_remap`); a longer one
/// goes over blocks (`remap.rs`), whose counts only a longer table holds: the
/// widest unit a family's own plan counts tables for keeps the bytes it counts.
pub(super) const ROUTE_LONG: usize = GEMM_MAX_SLOTS;
/// Slots a block of the fill over blocks takes.
pub(super) const ROUTE_BLOCK_SLOTS: usize = 4096;

const _: () = assert!(ROUTE_THREADS_U32 as usize == ROUTE_THREADS);
// `gemm_route`'s launch bounds and launch contract spell the block out.
const _: () = assert!(ROUTE_THREADS == 1024);
const _: () = assert!(GEMM_MAX_EXPERTS <= ROUTE_THREADS);
// At the expert cap the counts still hold one chunk; at the chunk cap one
// warp per chunk.
const _: () = assert!(ROUTE_HIST >= GEMM_MAX_EXPERTS && ROUTE_WARPS * 32 == ROUTE_THREADS);
/// Bits of the slot count in a word the route scans; its tile count takes the
/// rest.
const SCAN_COUNT_BITS: u32 = 19;
/// Bits of a tile's first index in its word ([`tile_word`]); its length takes the rest.
const TILE_START_BITS: u32 = 25;
// Every slot listed is GEMM_SLOT_CAP of them, and the most tiles are
// `gemm_max_tiles`'s. A tile's first index is below the slots, its length at
// most GEMM_BN (`tile_word`).
const _: () = assert!(
    GEMM_SLOT_CAP < 1 << SCAN_COUNT_BITS
        && GEMM_SLOT_CAP / GEMM_BN + GEMM_MAX_EXPERTS < 1 << (32 - SCAN_COUNT_BITS)
        && GEMM_SLOT_CAP <= 1 << TILE_START_BITS
        && GEMM_BN < 1 << (32 - TILE_START_BITS)
);

/// An expert's slots and tiles as the one word the route scans over experts.
#[inline(always)]
pub(super) const fn scan_word(slots: u32, tiles: u32) -> u32 {
    slots | (tiles << SCAN_COUNT_BITS)
}

/// A sum of [`scan_word`]s as `(slots, tiles)`.
#[inline(always)]
pub(super) const fn scan_parts(word: u32) -> (u32, u32) {
    (word & ((1 << SCAN_COUNT_BITS) - 1), word >> SCAN_COUNT_BITS)
}

/// A tile's word in the route table: its first index into the slot list in
/// the low [`TILE_START_BITS`], its length in the high ones.
#[inline(always)]
pub(super) const fn tile_word(start: u32, len: u32) -> u32 {
    start | (len << TILE_START_BITS)
}

/// A [`tile_word`]'s two halves, `(start, len)`.
#[inline(always)]
pub(super) const fn tile_parts(word: u32) -> (u32, u32) {
    (word & ((1 << TILE_START_BITS) - 1), word >> TILE_START_BITS)
}

/// The slots a one-expert table lists, the first of `cols`: where its last tile ends. The slots a remapped
/// fill left to the host and the ones it refused are past them.
///
/// # Safety
///
/// `n_tiles.len() >= 1`, and `tiles` holds the two words of each of the `n_tiles[0]` tiles.
#[inline(always)]
pub(super) unsafe fn one_expert_listed(tiles: &[u32], n_tiles: &[u32]) -> usize {
    // SAFETY: this fn's contract.
    let n = unsafe { *n_tiles.get_unchecked(0) } as usize;
    if n == 0 {
        return 0;
    }
    // SAFETY: tile n - 1 is the last, both its words inside `tiles` by this fn's contract.
    let (start, len) = tile_parts(unsafe { *tiles.get_unchecked(2 * n - 1) });
    (start + len) as usize
}

/// Tile `tile` of a one-expert table's `listed` slots, `(first index, length)`, where the launch cuts its
/// `n_slots` into at most `max_tiles` equal tiles of whole n-tiles instead of taking the table's; `None` past
/// the listed slots. A tile is at most [`GEMM_BN`] wide where `n_slots <= GEMM_BN · max_tiles`.
#[inline(always)]
pub(super) fn even_tile(
    tile: usize,
    listed: usize,
    n_slots: usize,
    max_tiles: usize,
) -> Option<(usize, usize)> {
    let cols = 8 * n_slots.div_ceil(8 * max_tiles);
    let start = tile * cols;
    if start >= listed {
        return None;
    }
    Some((start, (listed - start).min(cols)))
}

/// An expert's tiles taken two at a time: where tile `tile` of the table's `n` starts a pair, its expert, its first
/// index and its length, with the next tile's where that is the same expert's. `None` for a tile the one before it
/// takes, and past the tiles. An expert's pairs cover its slots as its tiles do, each but the last `2 · GEMM_BN` of
/// them.
///
/// # Safety
///
/// `tiles` holds the two words of each of the table's `n` tiles, an expert's side by side.
#[inline(always)]
pub(super) unsafe fn tile_pair(
    tiles: &[u32],
    n: usize,
    tile: usize,
) -> Option<(usize, usize, usize)> {
    if tile >= n {
        return None;
    }
    // SAFETY: each `t` below is at most `tile + 1` and checked below `n` (this fn's contract).
    let expert = |t: usize| unsafe { *tiles.get_unchecked(2 * t) };
    let e = expert(tile);
    // The expert's first tile: steps back that double while they land on the expert, then halve.
    let (mut first, mut step) = (tile, 1usize);
    while first >= step && expert(first - step) == e {
        first -= step;
        step *= 2;
    }
    while step > 0 {
        if first >= step && expert(first - step) == e {
            first -= step;
        }
        step /= 2;
    }
    if (tile - first) % 2 == 1 {
        return None;
    }
    // SAFETY: as `expert`'s.
    let parts = |t: usize| tile_parts(unsafe { *tiles.get_unchecked(2 * t + 1) });
    let (start, mut len) = parts(tile);
    if tile + 1 < n && expert(tile + 1) == e {
        len += parts(tile + 1).1;
    }
    Some((e as usize, start as usize, len as usize))
}

/// The most tiles `n_slots` slots over `n_experts` experts can make: an
/// expert with `c > 0` slots makes `ceil(c / GEMM_BN)` tiles, which is at
/// most `(c - 1) / GEMM_BN` plus one, so the sum is at most
/// `n_slots / GEMM_BN` plus the count of experts that got a slot.
#[must_use]
pub(super) fn gemm_max_tiles(n_slots: usize, n_experts: usize) -> usize {
    n_slots / GEMM_BN + n_experts.min(n_slots)
}

/// Words of the counts a table of `max_slots` slots over `n_experts` experts
/// holds for a fill over blocks: a word an expert and one for the refused
/// slots, each block. None for a table one block fills: up to [`ROUTE_LONG`]
/// slots, over one expert (a dense table, whose slots are in order as they
/// are), and over [`ROUTE_THREADS`] experts, where the scan has no thread left
/// for the refused slots' column.
#[must_use]
pub(super) const fn count_words(max_slots: usize, n_experts: usize) -> usize {
    if max_slots <= ROUTE_LONG || n_experts < 2 || n_experts >= ROUTE_THREADS {
        0
    } else {
        max_slots.div_ceil(ROUTE_BLOCK_SLOTS) * (n_experts + 1)
    }
}

/// Slot `s`'s expert in the route's walks over a chunk that ends at `hi`:
/// [`NO_EXPERT`] for a lane past the chunk, and for an id with no expert in
/// the stack's first `e_n` — then with `true`, the slot the count walk
/// raises.
///
/// # Safety
///
/// `hi <= ids.len()`.
#[inline(always)]
pub(super) unsafe fn route_id(
    ids: &[u32],
    s: usize,
    hi: usize,
    n_experts: u32,
    e_n: usize,
) -> (u32, bool) {
    if s >= hi {
        return (NO_EXPERT, false);
    }
    // SAFETY: s < hi <= ids.len() by this fn's contract.
    let id = unsafe { *ids.get_unchecked(s) };
    if id < n_experts && (id as usize) < e_n {
        (id, false)
    } else {
        (NO_EXPERT, true)
    }
}

/// One tile of a route table as the host reads it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmTile {
    /// The tile's expert.
    pub expert: u32,
    /// Its first index into the slot list.
    pub start: u32,
    /// Its slot count, 1..=[`GEMM_BN`].
    pub len: u32,
}

/// The device route table one [`GemmKernels::enqueue_route`] fills and any
/// number of GEMMs over the same slots and stack read: the slot list grouped
/// by expert with the refused slots at its end, the tiles, the tile count
/// and the refused count. Remembers the slot count and
/// stack it was last filled for, so a GEMM over another count, another
/// stack or an unfilled table is a named error rather than a launch that
/// computes nothing.
pub struct GemmRoute {
    pub(super) cols: DeviceBuffer<u32>,
    pub(super) tiles: DeviceBuffer<u32>,
    pub(super) n_tiles: DeviceBuffer<u32>,
    /// All-zero ids for the dense table (a one-expert route).
    zeros: Option<DeviceBuffer<u32>>,
    /// The blocks' counts of a fill over blocks ([`count_words`]), written and
    /// read by that fill alone.
    pub(super) counts: Option<DeviceBuffer<u32>>,
    pub(super) max_slots: usize,
    pub(super) n_experts: usize,
    /// The slot count of the last enqueued fill.
    pub(super) filled: Option<usize>,
    /// `(n_cols, stream)` when the card already holds the deterministic
    /// one-expert dense table for `n_cols` on that stream and no graph capture
    /// has ever referenced this table.
    pub(super) dense_ready: Option<(usize, usize)>,
    /// The last enqueued fill is the dense one of `filled` columns ([`GemmKernels::enqueue_route_dense`]): slot
    /// `s` reads column `s` and every slot is listed, so a launch over the fill's columns needs no table.
    pub(super) dense: bool,
    /// Set once any launch against this table runs inside a graph capture, so a
    /// replay can never silently invalidate an eager dense-table cache hit.
    pub(super) captured: bool,
}

impl GemmRoute {
    /// A table for up to `max_slots` (1..=[`GEMM_SLOT_CAP`]) slots over a
    /// stack of `n_experts` (1..=[`GEMM_MAX_EXPERTS`]) experts. Load-time
    /// only.
    pub fn new(
        stream: &CudaStream,
        max_slots: usize,
        n_experts: usize,
    ) -> Result<GemmRoute, GpuError> {
        GemmRoute::cut(&mut Cells::own(stream), max_slots, n_experts)
    }

    /// [`GemmRoute::new`] with its buffers from `cells`. Every fill writes what the GEMMs read of them, so a
    /// room's bytes do as zeroed ones but for a one-expert table's ids: refused by name over a room.
    pub fn cut(
        cells: &mut Cells<'_>,
        max_slots: usize,
        n_experts: usize,
    ) -> Result<GemmRoute, GpuError> {
        let what = "GemmRoute::new";
        if !(1..=GEMM_SLOT_CAP).contains(&max_slots) {
            return Err(GpuError::shape(
                what,
                format!("1 <= max_slots <= {GEMM_SLOT_CAP}, got {max_slots}"),
            ));
        }
        if !(1..=GEMM_MAX_EXPERTS).contains(&n_experts) {
            return Err(GpuError::shape(
                what,
                format!("1 <= n_experts <= {GEMM_MAX_EXPERTS}, got {n_experts}"),
            ));
        }
        if n_experts == 1 && cells.room().is_some() {
            return Err(GpuError::shape(
                what,
                "a one-expert table over a room, whose bytes are not its zeroed ids",
            ));
        }
        let zeros = (n_experts == 1)
            .then(|| cells.take(max_slots))
            .transpose()?;
        let words = count_words(max_slots, n_experts);
        Ok(GemmRoute {
            cols: cells.take(max_slots)?,
            tiles: cells.take(2 * gemm_max_tiles(max_slots, n_experts))?,
            n_tiles: cells.take(2)?,
            zeros,
            counts: (words > 0).then(|| cells.take(words)).transpose()?,
            max_slots,
            n_experts,
            filled: None,
            dense_ready: None,
            dense: false,
            captured: false,
        })
    }

    /// The stack's expert count this table routes over.
    #[must_use]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// Whether the table can route over a stack of `n_experts` experts: the count it has now, or one
    /// [`GemmRoute::over_experts`] takes.
    #[must_use]
    pub(crate) fn takes(&self, n_experts: usize) -> bool {
        n_experts == self.n_experts
            || ((2..=GEMM_MAX_EXPERTS).contains(&n_experts)
                && self.zeros.is_none()
                && gemm_max_tiles(self.max_slots, n_experts) <= self.tiles.len() / 2
                && self
                    .counts
                    .as_ref()
                    .is_none_or(|c| count_words(self.max_slots, n_experts) <= c.len()))
    }

    /// The table routed over a stack of `n_experts` experts from here on, at most as many as its
    /// tiles were made for ([`GemmRoute::new`]) and more than one (a one-expert table holds the
    /// dense ids); refused by name otherwise. Its last fill is forgotten: a GEMM needs a new one.
    /// For a walk whose stacks change size from layer to layer.
    pub fn over_experts(&mut self, n_experts: usize) -> Result<(), GpuError> {
        if n_experts < 2 || !self.takes(n_experts) {
            let room = self.tiles.len() / 2;
            return Err(GpuError::shape(
                "GemmRoute::over_experts",
                format!(
                    "{n_experts} experts on a table of {} slots and {room} tiles over {}",
                    self.max_slots, self.n_experts
                ),
            ));
        }
        if n_experts != self.n_experts {
            self.n_experts = n_experts;
            self.filled = None;
        }
        Ok(())
    }

    /// The unique active-slot list and counters for per-slot expert operations.
    pub(crate) fn expert_slots(&self) -> (&DeviceBuffer<u32>, &DeviceBuffer<u32>) {
        (&self.cols, &self.n_tiles)
    }

    /// Record that a fill is about to rewrite this table on `stream`, dropping
    /// any cached dense identity state and latching `captured` inside graph capture.
    pub(super) fn invalidate_dense(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if crate::graph::capturing(stream)? {
            self.captured = true;
        }
        self.dense_ready = None;
        self.dense = false;
        Ok(())
    }

    /// Device bytes of the table.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.cols.num_bytes()
            + self.tiles.num_bytes()
            + self.n_tiles.num_bytes()
            + self.zeros.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.counts.as_ref().map_or(0, DeviceBuffer::num_bytes)
    }

    /// The device bytes of a table of `max_slots` slots over `n_experts` experts, as
    /// [`GemmRoute::new`] allocates it and [`GemmRoute::bytes`] reads it: the plan's count of a
    /// load's tables before any is made.
    #[must_use]
    pub fn bytes_at(max_slots: usize, n_experts: usize) -> usize {
        let word = size_of::<u32>();
        let zeros = if n_experts == 1 { max_slots } else { 0 };
        let counts = count_words(max_slots, n_experts);
        word * (max_slots + 2 * gemm_max_tiles(max_slots, n_experts) + 2 + zeros + counts)
    }

    /// The table as it stands on the card: the slot list and the tiles. A
    /// blocking read on `stream`, for gates and diagnostics.
    pub fn read_back(&self, stream: &CudaStream) -> Result<(Vec<u32>, Vec<GemmTile>), GpuError> {
        let n_slots = self
            .filled
            .ok_or_else(|| GpuError::state("GemmRoute::read_back", "the table was never filled"))?;
        let n = self.n_tiles.to_host_vec(stream)?[0] as usize;
        let raw = self.tiles.to_host_vec(stream)?;
        if 2 * n > raw.len() {
            return Err(GpuError::shape(
                "GemmRoute::read_back",
                format!("tile count {n} exceeds the table's {} tiles", raw.len() / 2),
            ));
        }
        let tiles = raw[..2 * n]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                let (start, len) = tile_parts(p[1]);
                GemmTile {
                    expert: p[0],
                    start,
                    len,
                }
            })
            .collect();
        let mut cols = self.cols.to_host_vec(stream)?;
        cols.truncate(n_slots);
        Ok((cols, tiles))
    }

    /// The slots the last fill refused (an expert id past the stack), in
    /// ascending slot order — the end of the slot list. A blocking read on
    /// `stream`, for gates and diagnostics.
    pub fn refused_back(&self, stream: &CudaStream) -> Result<Vec<u32>, GpuError> {
        let what = "GemmRoute::refused_back";
        let n_slots = self
            .filled
            .ok_or_else(|| GpuError::state(what, "the table was never filled"))?;
        let refused = self.n_tiles.to_host_vec(stream)?[1] as usize;
        if refused > n_slots {
            return Err(GpuError::shape(
                what,
                format!("refused count {refused} exceeds the table's {n_slots} slots"),
            ));
        }
        let cols = self.cols.to_host_vec(stream)?;
        Ok(cols[n_slots - refused..n_slots].to_vec())
    }
}

/// The route tables of one pass over stacks whose expert count differs by layer. A grouped GEMM's
/// table holds the experts of the one stack it routes over, so a pass whose layers' card stacks
/// hold several counts makes one table a distinct count, all of `max_slots` slots, and each layer
/// asks the set for the table of its stack's count. The one owner of that lookup for every walk
/// that runs a layer's slots through a route GEMM.
pub struct RouteSet {
    /// One table a distinct count, ascending by [`GemmRoute::n_experts`].
    tables: Vec<GemmRoute>,
}

impl RouteSet {
    /// The distinct nonzero counts of `counts`, ascending: the tables a set over them holds.
    #[must_use]
    pub fn distinct(counts: impl IntoIterator<Item = usize>) -> Vec<usize> {
        let mut counts: Vec<usize> = counts.into_iter().filter(|&n| n > 0).collect();
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    /// A table of `max_slots` slots for each distinct nonzero count of `counts` (each within
    /// [`GemmRoute::new`]'s bounds). A set over no count holds no table: a lookup is then refused
    /// by name. Load-time only.
    pub fn new(
        stream: &CudaStream,
        max_slots: usize,
        counts: impl IntoIterator<Item = usize>,
    ) -> Result<RouteSet, GpuError> {
        RouteSet::cut(&mut Cells::own(stream), max_slots, counts)
    }

    /// [`RouteSet::new`] with its tables' buffers from `cells` ([`GemmRoute::cut`]).
    pub fn cut(
        cells: &mut Cells<'_>,
        max_slots: usize,
        counts: impl IntoIterator<Item = usize>,
    ) -> Result<RouteSet, GpuError> {
        let tables = Self::distinct(counts)
            .into_iter()
            .map(|n| GemmRoute::cut(cells, max_slots, n))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RouteSet { tables })
    }

    /// The counts the set holds a table of, ascending.
    pub fn counts(&self) -> impl Iterator<Item = usize> + '_ {
        self.tables.iter().map(GemmRoute::n_experts)
    }

    /// Device bytes of the set's tables.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.tables.iter().map(GemmRoute::bytes).sum()
    }

    /// The device bytes of the set [`RouteSet::new`] makes over `counts` at `max_slots` slots: the
    /// plan's count of a load's tables before any is made.
    #[must_use]
    pub fn bytes_at(max_slots: usize, counts: impl IntoIterator<Item = usize>) -> usize {
        Self::distinct(counts)
            .into_iter()
            .map(|n| GemmRoute::bytes_at(max_slots, n))
            .sum()
    }

    /// The place in the set's order (ascending count) of the table of a layer whose stack holds
    /// `n_experts` experts, for a caller that keeps state beside each table. Refused by name, as
    /// `what`'s refusal of layer `layer`, when the set holds none of that count.
    pub fn at(
        &self,
        what: &'static str,
        layer: usize,
        n_experts: usize,
    ) -> Result<usize, GpuError> {
        self.tables
            .iter()
            .position(|t| t.n_experts == n_experts)
            .ok_or_else(|| self.refusal(what, layer, n_experts))
    }

    /// The table of a layer whose stack holds `n_experts` experts, refused as [`RouteSet::at`].
    pub fn of(
        &self,
        what: &'static str,
        layer: usize,
        n_experts: usize,
    ) -> Result<&GemmRoute, GpuError> {
        Ok(&self.tables[self.at(what, layer, n_experts)?])
    }

    /// [`RouteSet::of`] for a fill, which writes the table.
    pub fn of_mut(
        &mut self,
        what: &'static str,
        layer: usize,
        n_experts: usize,
    ) -> Result<&mut GemmRoute, GpuError> {
        let at = self.at(what, layer, n_experts)?;
        Ok(&mut self.tables[at])
    }

    fn refusal(&self, what: &'static str, layer: usize, n_experts: usize) -> GpuError {
        GpuError::Shape {
            what,
            detail: format!(
                "layer {layer}: a route table of {n_experts} experts; the set holds {:?}",
                self.counts().collect::<Vec<_>>()
            ),
        }
    }
}

impl GemmKernels {
    /// Enqueue the route table for `n_slots` slots whose expert ids are
    /// `ids[0..n_slots]` (slot `token * top_k + k`), read on the card: no
    /// host synchronisation, capturable. An id at or past the table's expert
    /// count raises [`FaultSite::ExpertId`] on `fault` and its slot is left
    /// out of the tiles and listed as refused, so every GEMM over the table
    /// writes NaN to its outputs — the step that reads the fault word back
    /// turns it into `GpuError::Fault`.
    ///
    /// [`FaultSite::ExpertId`]: crate::FaultSite::ExpertId
    pub fn enqueue_route(
        &self,
        stream: &CudaStream,
        ids: &DeviceBuffer<u32>,
        n_slots: usize,
        route: &mut GemmRoute,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_route";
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
        self.route_launch(stream, ids, n_slots, route, fault)
    }

    /// Enqueue the dense table: `n_cols` slots, all on expert 0 of a
    /// one-expert table, slot `s` reading column `s` — the GEMM is then a
    /// plain `y = W · x` over `n_cols` columns. Outside graph capture on a
    /// table no capture has touched, a repeat call for the same `(n_cols,
    /// stream)` is a no-op: the deterministic identity table is already in
    /// place on that stream.
    pub fn enqueue_route_dense(
        &self,
        stream: &CudaStream,
        n_cols: usize,
        route: &mut GemmRoute,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_route_dense";
        if route.n_experts != 1 {
            return Err(GpuError::shape(
                what,
                format!("a dense table has one expert, this one {}", route.n_experts),
            ));
        }
        if n_cols == 0 || n_cols > route.max_slots {
            return Err(GpuError::shape(
                what,
                format!("1 <= n_cols <= {}, got {n_cols}", route.max_slots),
            ));
        }
        let stream_key = stream.cu_stream() as usize;
        if !crate::graph::capturing(stream)? && route.dense_ready == Some((n_cols, stream_key)) {
            return Ok(());
        }
        let zeros = route
            .zeros
            .take()
            .ok_or_else(|| GpuError::state(what, "the one-expert table's zero ids"))?;
        let r = self.route_launch(stream, &zeros, n_cols, route, fault);
        route.zeros = Some(zeros);
        route.dense = r.is_ok();
        if r.is_ok() && !route.captured {
            route.dense_ready = Some((n_cols, stream_key));
        }
        r
    }

    /// The one launcher of `gemm_route`.
    fn route_launch(
        &self,
        stream: &CudaStream,
        ids: &DeviceBuffer<u32>,
        n_slots: usize,
        route: &mut GemmRoute,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_route";
        route.invalidate_dense(stream)?;
        let max_tiles = gemm_max_tiles(n_slots, route.n_experts);
        let n_slots_u = launch_u32(what, "n_slots", n_slots)?;
        let n_experts = launch_u32(what, "n_experts", route.n_experts)?;
        let max_tiles = launch_u32(what, "max_tiles", max_tiles)?;
        let prep = self
            .module
            .prepare_gemm_route(LaunchConfig1D::new(1, ROUTE_THREADS_U32, 0))?;
        self.module.gemm_route(
            stream,
            &prep,
            ids,
            n_slots_u,
            n_experts,
            max_tiles,
            &mut route.cols,
            &mut route.tiles,
            &mut route.n_tiles,
            fault,
        )?;
        route.filled = Some(n_slots);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_pairs_cover_each_experts_slots_once_in_order() {
        // Slots an expert, side by side in the table: none, one, a tile's, one past it, a pair's, odd tile counts
        // and a run long enough for every step back.
        let counts = [
            0usize,
            1,
            GEMM_BN,
            GEMM_BN + 1,
            2 * GEMM_BN,
            3 * GEMM_BN,
            0,
            7,
            37 * GEMM_BN + 5,
            640,
            160,
        ];
        let (mut tiles, mut starts, mut at) = (Vec::new(), Vec::new(), 0usize);
        for (e, &c) in counts.iter().enumerate() {
            starts.push(at);
            for lo in (0..c).step_by(GEMM_BN) {
                let len = (c - lo).min(GEMM_BN);
                tiles.extend([e as u32, tile_word((at + lo) as u32, len as u32)]);
            }
            at += c;
        }
        let n = tiles.len() / 2;
        // Words past the table, as a shorter fill leaves them: the last expert's again, whose tiles are odd in number.
        tiles.extend([counts.len() as u32 - 1, tile_word(0, 1)]);
        let mut covered = vec![0usize; counts.len()];
        for t in 0..n + 3 {
            // SAFETY: the table above; an expert's tiles are side by side.
            let Some((e, start, len)) = (unsafe { tile_pair(&tiles, n, t) }) else {
                continue;
            };
            assert_eq!(
                start,
                starts[e] + covered[e],
                "tile {t}: a gap in expert {e}"
            );
            let rest = counts[e] - covered[e];
            assert_eq!(
                len,
                rest.min(2 * GEMM_BN),
                "tile {t}: a pair is full but for its expert's last"
            );
            covered[e] += len;
        }
        assert_eq!(covered, counts, "every slot is in one pair");
    }

    #[test]
    fn even_tiles_cover_the_listed_slots_once() {
        for n_slots in 1..=300usize {
            for max_tiles in n_slots.div_ceil(GEMM_BN)..=n_slots.div_ceil(8) {
                for listed in [0, 1, n_slots / 2, n_slots] {
                    let mut at = 0;
                    for t in 0..max_tiles {
                        let Some((start, len)) = even_tile(t, listed, n_slots, max_tiles) else {
                            continue;
                        };
                        assert_eq!(
                            start, at,
                            "{n_slots} slots, {max_tiles} tiles, {listed} listed"
                        );
                        assert!((1..=GEMM_BN).contains(&len));
                        at += len;
                    }
                    assert_eq!(at, listed, "{n_slots} slots, {max_tiles} tiles");
                }
            }
        }
    }

    #[test]
    fn a_set_holds_one_table_a_distinct_nonzero_count_ascending() {
        assert_eq!(
            RouteSet::distinct([120, 0, 121, 120, 121, 0]),
            vec![120, 121]
        );
        assert!(RouteSet::distinct([0, 0]).is_empty());
        assert!(RouteSet::distinct(std::iter::empty()).is_empty());
    }

    #[test]
    fn a_sets_bytes_are_its_tables_bytes_at_each_count() {
        let (slots, counts) = (3_072, [67, 67, 0, 1]);
        assert_eq!(
            RouteSet::bytes_at(slots, counts),
            GemmRoute::bytes_at(slots, 1) + GemmRoute::bytes_at(slots, 67)
        );
        assert_eq!(RouteSet::bytes_at(slots, [0]), 0);
    }

    /// A table up to the widest unit a family's plan counts for holds the slot list, the tiles and the two
    /// counts alone, as those plans' own formulas have it (`model`'s `route_bytes`); past it a block of 4,096
    /// slots a row of the experts and the refused slots, 100 rows of 513 words at the most slots. Mutant:
    /// `ROUTE_LONG` at half the unit, or `count_words` left out of `bytes_at`.
    #[test]
    fn only_a_table_past_the_widest_unit_holds_the_blocks_counts() {
        let bare = |slots: usize, e: usize| 4 * (slots + 2 * (slots / 64 + e) + 2);
        for (slots, e) in [(3_072, 67), (40_960, 120), (40_960, 512)] {
            assert_eq!(count_words(slots, e), 0);
            assert_eq!(GemmRoute::bytes_at(slots, e), bare(slots, e));
        }
        for (slots, e, blocks) in [(40_961, 512, 11), (194_820, 67, 48), (409_600, 512, 100)] {
            assert_eq!(count_words(slots, e), blocks * (e + 1));
            assert_eq!(
                GemmRoute::bytes_at(slots, e),
                bare(slots, e) + 4 * blocks * (e + 1)
            );
        }
        for e in [1, GEMM_MAX_EXPERTS] {
            assert_eq!(count_words(GEMM_SLOT_CAP, e), 0, "{e} experts");
        }
    }

    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_dense_ready_invalidates_on_route_remap_and_capture() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let gk = crate::gemm::GemmKernels::load(gpu.context()).expect("gemm kernels");
        let g32 = crate::gemm::Gemm32Kernels::load(gpu.context()).expect("gemm32 kernels");
        let want_cols: Vec<u32> = (0..8).collect();
        let want_tiles = vec![GemmTile {
            expert: 0,
            start: 0,
            len: 8,
        }];

        // 1. `enqueue_route` invalidates `dense_ready` (refusing ids rewrite cols/tiles).
        let mut route = GemmRoute::new(stream, 8, 1).expect("dense table");
        let bad_ids = DeviceBuffer::from_host(stream, &[1u32; 8]).expect("refused ids");
        gk.enqueue_route_dense(stream, 8, &mut route, gpu.unlabelled_sink())
            .expect("dense 1");
        gk.enqueue_route(stream, &bad_ids, 4, &mut route, gpu.unlabelled_sink())
            .expect("route overwrite");
        let _ = gpu.take_fault().expect("clear fault");
        gk.enqueue_route_dense(stream, 8, &mut route, gpu.unlabelled_sink())
            .expect("dense refill after enqueue_route");
        assert_eq!(
            route.read_back(stream).expect("read back 1"),
            (want_cols.clone(), want_tiles.clone()),
            "enqueue_route must invalidate dense_ready"
        );

        // 2. `enqueue_route_remap` invalidates `dense_ready`.
        let map = DeviceBuffer::from_host(stream, &[crate::hybrid::HOST]).expect("host map");
        let zero_ids = DeviceBuffer::from_host(stream, &[0u32; 8]).expect("zero ids");
        g32.enqueue_route_remap(
            stream,
            &zero_ids,
            &map,
            4,
            &mut route,
            gpu.unlabelled_sink(),
        )
        .expect("remap overwrite");
        gk.enqueue_route_dense(stream, 8, &mut route, gpu.unlabelled_sink())
            .expect("dense refill after enqueue_route_remap");
        assert_eq!(
            route.read_back(stream).expect("read back 2"),
            (want_cols.clone(), want_tiles.clone()),
            "enqueue_route_remap must invalidate dense_ready"
        );

        // 3. Capturing a graph against the table latches `captured` so a replay
        // followed by an eager `enqueue_route_dense` always refills the table.
        let mut captured_route = GemmRoute::new(stream, 8, 1).expect("captured dense table");
        gk.enqueue_route_dense(stream, 8, &mut captured_route, gpu.unlabelled_sink())
            .expect("pre-capture dense");
        let sink = gpu.unlabelled_sink();
        let graph = gpu
            .capture(|cs| gk.enqueue_route(cs, &bad_ids, 4, &mut captured_route, sink))
            .expect("captured overwrite");
        gk.enqueue_route_dense(stream, 8, &mut captured_route, sink)
            .expect("eager dense before replay");
        graph.launch(stream).expect("replay overwrite");
        let _ = gpu.take_fault().expect("clear replay fault");
        gk.enqueue_route_dense(stream, 8, &mut captured_route, sink)
            .expect("eager dense after replay");
        assert_eq!(
            captured_route.read_back(stream).expect("read back 3"),
            (want_cols, want_tiles),
            "graph replay must not leave stale dense_ready cache"
        );
    }
}
