//! The expert-select launch of a run of tokens, whose slots can name one
//! expert (a verify's rows of one sequence): the first slot naming an expert
//! reads its rows and writes them for every slot that names it, one slot after
//! the other, and the other slots' warps load no weight. Each distinct
//! expert's rows leave memory once a run, and a slot's row is the slot-local
//! entry's walk ([`super::sel`]) bit for bit, whatever else the run holds.
//!
//! The format is a parameter: a [`RowWalk`] is one row's dot with one
//! activation column, and [`gate_up_cols_body`] and [`down_cols_body`] are the
//! run over any of them. A format adds its walk and two entries over these
//! bodies; the entries of Q4_K and Q5_K ([`WalkA`]) come from
//! [`crate::quant_sel`]'s lines, Q6_K's are `q6k_sel`'s and MXFP4's
//! `mxfp4_sel`'s.
//!
//! The gate·up is one warp a row, eight rows a 256-thread block, as the
//! slot-local entries: thread row `n = slot · rows_per_expert + r`. A down's
//! warp takes several rows ([`DOWN_WARP_ROWS`]). Ids as [`super::sel`]'s:
//! [`HOST`] is skipped; any other id at or past the stack's expert count
//! raises [`FaultSite::ExpertId`] before the first weight load, the gate·up
//! writing NaN into its rows and the down leaving its rows as they were.
//!
//! `ahead` asks L2 for the warp's rows before their first load
//! ([`l2_prefetch`]): what an integrated device's launches pass
//! ([`crate::row_prefetch`]).

use super::act;
use super::walk::{SbDecode, row_dot_1col};
use crate::cores::l2_prefetch;
use crate::fault::{FaultSink, FaultSite};
use crate::hybrid::HOST;
use crate::mxfp4_sel::names_before;
use crate::{GpuError, launch_u32};
use cuda_device::{DisjointSlice, warp};
use std::marker::PhantomData;

/// Warps of a 256-thread block.
const ROWS_PER_BLOCK: usize = 8;

/// One format's row walk over the activation planes it reads.
pub(crate) trait RowWalk {
    /// File bytes of a row; row `r` of a stack starts at byte `r · row_bytes`.
    fn row_bytes(&self) -> usize;

    /// The dot of row `row` of the stack `w` with activation column `col`,
    /// reduced over the warp: every lane gets the sum.
    ///
    /// # Safety
    ///
    /// Row `row` lies inside `w` and column `col` inside the walk's planes;
    /// all 32 lanes of the warp are here with one `row` and one `col`, `lane`
    /// this lane's index.
    unsafe fn dot(&self, w: &[u32], row: usize, col: usize, lane: usize) -> f32;
}

/// Walk A ([`row_dot_1col`]) over format `D`: the q4, s8 and d8 planes of a
/// `Q8Act` of `n_sb` super-blocks a column, `iters = ceil(n_sb / 4)`.
pub(crate) struct WalkA<'a, D> {
    pub(crate) q: &'a [u32],
    pub(crate) s8: &'a [i32],
    pub(crate) d8: &'a [f32],
    pub(crate) n_sb: usize,
    pub(crate) iters: u32,
    pub(crate) format: PhantomData<D>,
}

impl<D: SbDecode> RowWalk for WalkA<'_, D> {
    #[inline(always)]
    fn row_bytes(&self) -> usize {
        4 * D::WORDS * self.n_sb
    }

    #[inline(always)]
    unsafe fn dot(&self, w: &[u32], row: usize, col: usize, lane: usize) -> f32 {
        // SAFETY: the row and the column are this fn's contract, and iters is
        // the struct's.
        let f = unsafe {
            row_dot_1col::<D>(
                w, self.q, self.s8, self.d8, self.n_sb, self.iters, row, col, lane,
            )
        };
        warp::reduce_sum_f32(f)
    }
}

/// The slots of a launch: `n_slots` ids `sel` into stacks of `n_experts`
/// experts of `rows_per_expert` rows, and whether its warps ask L2 for their
/// rows first.
pub(crate) struct Run<'a> {
    pub(crate) sel: &'a [u32],
    pub(crate) n_experts: u32,
    pub(crate) rows_per_expert: u32,
    pub(crate) n_slots: u32,
    pub(crate) ahead: bool,
    pub(crate) fault: FaultSink,
}

/// The slots of a run that name one expert, from the first of them on, in slot
/// order. Warp-collective: every lane walks the same one.
struct SlotsNaming {
    /// The first slot no ballot has covered.
    next: usize,
    /// The slots of the last ballot still to serve, bit `b` slot `next - 32 + b`.
    hits: u32,
}

impl SlotsNaming {
    /// The next slot of `run` naming `id`.
    ///
    /// # Safety
    ///
    /// `run.n_slots <= run.sel.len()`, `lane` this lane's index, and all 32
    /// lanes of the warp are here with the same walk, `run` and `id`.
    #[inline(always)]
    unsafe fn next(&mut self, run: &Run<'_>, id: u32, lane: usize) -> Option<usize> {
        let n_slots = run.n_slots as usize;
        while self.hits == 0 {
            if self.next >= n_slots {
                return None;
            }
            let i = self.next + lane;
            // SAFETY: i < n_slots <= sel.len() by this fn's contract.
            self.hits = warp::ballot(i < n_slots && unsafe { *run.sel.get_unchecked(i) } == id);
            self.next += 32;
        }
        let at = self.next - 32 + self.hits.trailing_zeros() as usize;
        self.hits &= self.hits - 1;
        Some(at)
    }
}

/// Rows a warp of a run's down takes. A down's slots read a column each, so a
/// warp that serves a repeated slot loads a column no other block on its SM has
/// read; over several rows it waits for the column once, and its later rows'
/// weights are on their way meanwhile.
pub(crate) const DOWN_WARP_ROWS: u32 = 4;

/// The blocks of a run's down launch of `n_slots` slots of `rows_per_expert`
/// rows, [`DOWN_WARP_ROWS`] a warp, and the warps of a slot; an expert whose
/// rows are not whole warps is refused.
pub(crate) fn down_cols_grid(
    what: &'static str,
    n_slots: usize,
    rows_per_expert: usize,
) -> Result<(u32, u32), GpuError> {
    let warp_rows = DOWN_WARP_ROWS as usize;
    if !rows_per_expert.is_multiple_of(warp_rows) {
        return Err(GpuError::shape(
            what,
            format!("an expert of {rows_per_expert} rows is not whole warps of {warp_rows}"),
        ));
    }
    let slot_warps = rows_per_expert / warp_rows;
    let grid = (n_slots * slot_warps).div_ceil(ROWS_PER_BLOCK);
    Ok((
        launch_u32(what, "grid", grid)?,
        launch_u32(what, "slot_warps", slot_warps)?,
    ))
}

/// The down of a run (module doc): warp `at` of the launch takes rows `r0 ..
/// r0 + warp_rows` of slot `at / slot_warps`. A warp past the last slot, or
/// whose slot's expert an earlier slot names, returns; otherwise it writes `y[s
/// · rows_per_expert + r]` for every slot `s` naming the expert and each of its
/// rows `r`, the expert's row against column `s`.
///
/// # Safety
///
/// All 32 lanes of warp `at` are here, no two warps of the launch with one
/// `at`; `rows_per_expert == slot_warps · warp_rows`, positive; `sel.len() >=
/// n_slots`, `w` holds `n_experts · rows_per_expert` rows of the walk's, its
/// planes `n_slots` columns, and `y.len() >= n_slots · rows_per_expert`.
#[inline(always)]
pub(crate) unsafe fn down_cols_body<W: RowWalk>(
    walk: &W,
    w: &[u32],
    run: &Run<'_>,
    (at, slot_warps, warp_rows): (usize, u32, u32),
    y: &mut DisjointSlice<f32>,
) {
    let (rpe, warp_rows) = (run.rows_per_expert as usize, warp_rows as usize);
    let slot_warps = slot_warps as usize;
    if at >= run.n_slots as usize * slot_warps {
        return;
    }
    let (slot, r0) = (at / slot_warps, (at % slot_warps) * warp_rows);
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract; the load is
    // warp-uniform, so the returns below never diverge a warp.
    let id = unsafe { *run.sel.get_unchecked(slot) };
    let lane = warp::lane_id() as usize;
    if id >= run.n_experts {
        if id != HOST && lane == 0 {
            run.fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    // SAFETY: slot < n_slots <= sel.len(); every lane reads one id and slot.
    if unsafe { names_before(run.sel, id, slot, lane) } {
        return;
    }
    let row0 = id as usize * rpe + r0;
    if run.ahead {
        let bytes = walk.row_bytes();
        l2_prefetch(w, row0 * bytes, warp_rows * bytes, lane);
    }
    let mut slots = SlotsNaming {
        next: slot,
        hits: 0,
    };
    // SAFETY: n_slots <= sel.len(); every return above is warp-uniform.
    while let Some(s) = unsafe { slots.next(run, id, lane) } {
        let mut j = 0;
        while j < warp_rows {
            // SAFETY: id < n_experts and r0 + j < rpe name a row of the stack,
            // column s < n_slots of the planes; the warp's lanes share both.
            let v = unsafe { walk.dot(w, row0 + j, s, lane) };
            if lane == 0 {
                // SAFETY: s · rpe + r0 + j < n_slots · rows_per_expert <=
                // y.len(); slot s names this warp's expert, this warp is its
                // first slot's and alone holds row r0 + j, so lane 0 here is
                // the row's only writer.
                unsafe { *y.get_unchecked_mut(s * rpe + r0 + j) = v };
            }
            j += 1;
        }
    }
}

/// The gate·up of a run (module doc): the warp of thread row `row = slot ·
/// rows_per_expert + r` returns when an earlier slot names its expert;
/// otherwise it writes `h[s · rows_per_expert + r]` for every slot `s` naming
/// it, the rule `(act, limit)` ([`act::apply_checked`]) over row `r` of the
/// expert in both stacks against column `s / slots_per_col`.
///
/// # Safety
///
/// `row < n_slots · rows_per_expert` is the calling warp's (one warp a row),
/// all 32 lanes here; `sel.len() >= n_slots`, both stacks hold `n_experts ·
/// rows_per_expert` rows of the walk's, `slots_per_col >= 1`, the
/// planes of `ceil(n_slots / slots_per_col)` columns, and `h.len() >= n_slots ·
/// rows_per_expert`.
#[inline(always)]
pub(crate) unsafe fn gate_up_cols_body<W: RowWalk>(
    walk: &W,
    (wg, wu): (&[u32], &[u32]),
    run: &Run<'_>,
    slots_per_col: u32,
    (act, limit): (u32, f32),
    row: usize,
    h: &mut DisjointSlice<f32>,
) {
    let rpe = run.rows_per_expert as usize;
    let (slot, r) = (row / rpe, row % rpe);
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract; the load is
    // warp-uniform, so the returns below never diverge a warp.
    let id = unsafe { *run.sel.get_unchecked(slot) };
    let lane = warp::lane_id() as usize;
    if id >= run.n_experts {
        if id != HOST && lane == 0 {
            run.fault.raise(FaultSite::ExpertId);
            // SAFETY: row < n_slots · rows_per_expert <= h.len() by this fn's
            // contract; only lane 0 of the warp writes h[row].
            unsafe { *h.get_unchecked_mut(row) = f32::NAN };
        }
        return;
    }
    // SAFETY: slot < n_slots <= sel.len(); every lane reads one id and slot.
    if unsafe { names_before(run.sel, id, slot, lane) } {
        return;
    }
    let at_row = id as usize * rpe + r;
    if run.ahead {
        let bytes = walk.row_bytes();
        l2_prefetch(wg, at_row * bytes, bytes, lane);
        l2_prefetch(wu, at_row * bytes, bytes, lane);
    }
    let mut slots = SlotsNaming {
        next: slot,
        hits: 0,
    };
    // SAFETY: n_slots <= sel.len(); every return above is warp-uniform.
    while let Some(s) = unsafe { slots.next(run, id, lane) } {
        let col = s / slots_per_col as usize;
        // SAFETY: id < n_experts and r < rpe name a row of both stacks, and
        // column col is one of the planes' because s < n_slots; the warp's
        // lanes share both.
        let (g, u) = unsafe {
            (
                walk.dot(wg, at_row, col, lane),
                walk.dot(wu, at_row, col, lane),
            )
        };
        if lane == 0 {
            // SAFETY: s · rpe + r < n_slots · rows_per_expert <= h.len(); slot
            // s names this warp's expert and this warp is its first slot's, so
            // lane 0 here is the row's only writer.
            unsafe {
                *h.get_unchecked_mut(s * rpe + r) = act::apply_checked(act, limit, g, u, run.fault);
            }
        }
    }
}
