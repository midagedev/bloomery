//! A routed gate and up of one grouped type with their SwiGLU and the 32-value quantizer behind them, in one
//! launch over pairs of the route table's tiles: the bytes and faults of `GemmKernels::enqueue_gemm` twice and
//! then `Gemm32Kernels::enqueue_swiglu_quant32_sel`, where a prompt is long enough to fill such a tile.
//!
//! Geometry. A block is [`PAIR_THREADS`] threads over up to [`PAIR_COLS`] of one expert's slots, two tiles of
//! the table ([`tile_pair`]), and [`PAIR_FEATURES`] features, the gate's row and the up's of each: eight warps
//! of sixteen rows by two side by side. A tile entry of `grouped.rs` decodes a row once for 64 columns, in each
//! warp as it multiplies. Here the block decodes it once for twice as many, a step ahead of the products, as
//! the wide form does (`wide.rs`, whose rows, sums and folds these are); a routed table never took that form,
//! because its 256 columns are more than an expert has. The sixteen rows a warp multiplies are eight of the
//! gate and the same eight of the up, so a lane holds both factors of its features' SwiGLU and neither product
//! is stored. That order is the one Strata's fused expert tile has (v0.2.47, `moe_fused_iq_body.inc`, MIT); the
//! code is this crate's.
//!
//! A step is one 128-value block with one barrier, the wide form's: before it every thread asks for the next
//! step's raw words, 32 values of one row, and waits for this step's copies; after it the next step's columns
//! are copied, the warps multiply this step's stages, and the raw words are decoded into the stage the step
//! before used. Once the walk is done the stages hold the block's SwiGLU values, and the warps round them.
//!
//! Numeric contract: `grouped.rs`'s, block by block of 128 values in the order of K, by the wide form's own
//! folds; then the rule and the rounding of `swiglu_quant32_sel` ([`quant32_lane`]). The same bits.
//!
//! A block's tile is a pair's first; the block of a pair's second returns at once, as one past the table does.

use super::act32::{quant32_lane, quant32_store};
use super::grouped::{B_COL_W, GEMM_NT, GemmLaunch, GemmStack, scale_off};
use super::route::tile_pair;
use super::wide::{Rows, land_row, ntile, read_rows};
use super::wide_rows::{
    A_ROW_W, Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q1_0, Q2k, Q3k, Q4k, Q5k, Q6k,
    Sum, WideRow,
};
use super::{
    GEMM_BN, Gemm32Kernels, GemmAct, GemmAct32, GemmArgs, GemmInput, GemmKernels, GemmRoute,
    GemmWeight, SwigluSlots,
};
use crate::elem::silu_mul;
use crate::fault::{FaultSink, FaultSite};
use crate::tensor::DeviceTensor;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
};
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Features a block takes: two 32-value blocks of each slot's down column.
const PAIR_FEATURES: usize = 64;
/// Rows a block stages: a feature's gate row and its up row.
const PAIR_ROWS: usize = 2 * PAIR_FEATURES;
/// Columns a block takes at most, two tiles of the route table.
const PAIR_COLS: usize = 2 * GEMM_BN;
/// Warps side by side over the same rows, [`GEMM_NT`] n-tiles each at most.
const WARPS_WIDE: usize = PAIR_COLS / (8 * GEMM_NT);
const PAIR_THREADS: usize = 512;
const PAIR_THREADS_U32: u32 = PAIR_THREADS as u32;
/// Shared words of the block's range vote, one a warp (`exact_vote!` takes the name from here).
const VOTE_WORDS: usize = PAIR_THREADS / 32;

// The block's dynamic shared memory, in words: two stages of the rows, two of the columns' codes, two of the
// columns' scales, two of their code sums (a type of `Sum::Odd` alone), then the range vote.
const A_STAGE_W: usize = PAIR_ROWS * A_ROW_W;
const B_STAGE_W: usize = PAIR_COLS * B_COL_W;
const B_AT: usize = 2 * A_STAGE_W;
const D_AT: usize = B_AT + 2 * B_STAGE_W;
const C_AT: usize = D_AT + 2 * PAIR_COLS;
const VOTE_AT: usize = C_AT + 2 * PAIR_COLS;
const DYN_BYTES: usize = 4 * (VOTE_AT + VOTE_WORDS);
const DYN_BYTES_U32: u32 = DYN_BYTES as u32;
/// Words between two columns of the SwiGLU values, which take the rows' and the codes' stages after the walk:
/// the block's features and four of pad, so the eight columns a phase writes land in distinct banks.
const H_PITCH: usize = PAIR_FEATURES + 4;

// A thread has two of a row's eight units and two of a column's eight code chunks.
const _: () = assert!(PAIR_THREADS == 4 * PAIR_ROWS && PAIR_THREADS == 4 * PAIR_COLS);
const _: () = assert!(PAIR_THREADS == 32 * WARPS_WIDE * (PAIR_ROWS / 16));
// The entries' attributes spell the block and its dynamic bytes as literals.
const _: () = assert!(PAIR_THREADS == 512 && DYN_BYTES == 75_840 && GEMM_NT == 8);
// What a block may hold, and what the SwiGLU values may take of it.
const _: () = assert!(DYN_BYTES <= 101_376 && PAIR_COLS * H_PITCH <= D_AT);
const _: () = assert!(B_AT.is_multiple_of(4) && D_AT.is_multiple_of(4) && C_AT.is_multiple_of(4));

/// The mean columns an expert of the layer from which [`RoutedForm::Rule`] takes the pairs: half a tile of the
/// table. A tile of fewer leaves half a block's warps without an n-tile as often as not, and then the block
/// decodes as many rows a column as a tile entry does, with a barrier a step more.
const PAIR_MEAN_COLS: usize = GEMM_BN / 2;

/// One thread's place in its block, and the block's operands.
#[derive(Clone, Copy)]
struct Place<'a> {
    /// The stack the thread's staged row is of, the gate's or the up's.
    w: &'a [u32],
    /// The block's shared memory.
    sh: *mut u32,
    tid: usize,
    n_sb: usize,
    /// The first byte of the thread's row, and whether the matrix has the row.
    x0: u32,
    row_live: bool,
    /// The thread's column of the block and its quarter of each block's codes, whether the tile has the
    /// column, and the column's codes (from that quarter), code sums and scales.
    col: usize,
    quarter: usize,
    col_live: bool,
    codes: *const u32,
    sums: *const i32,
    scales: *const f32,
    /// The warp's first column, its n-tiles the tile holds, and whether it multiplies.
    c0: usize,
    nt_live: usize,
    active: bool,
}

/// What a thread reads of a block one step ahead: its two units' raw words and, of a type of [`Sum::Odd`],
/// the code sums of its column.
#[derive(Clone, Copy)]
struct Asked {
    raw: [[u32; 8]; 2],
    sums: [u32; 4],
    x: u32,
    hh: u32,
}

impl Place<'_> {
    /// The thread's first unit of its row.
    #[inline(always)]
    fn unit(&self) -> usize {
        2 * (self.tid & 3)
    }

    /// The thread's copies of 128-value block `h` of its column into stage `st`: a quarter of its codes, and
    /// on quarter 0 the block's scale.
    ///
    /// # Safety
    /// `h` is below the columns' blocks, and no thread reads the stage before the copies are waited for and a
    /// barrier.
    #[inline(always)]
    unsafe fn copy(&self, h: usize, st: usize) {
        if !self.col_live {
            return;
        }
        // SAFETY: col < PAIR_COLS, so the destinations are inside stage `st`, 16-byte aligned; the source's
        // runs, each term a multiple of four words, are block h's of a column inside the planes. Quarter q
        // is side q % 2 of the q6 permutation's runs q / 2 and q / 2 + 2.
        unsafe {
            let to = self.sh.add(
                B_AT + st * B_STAGE_W
                    + self.col * B_COL_W
                    + 4 * (self.quarter & 1)
                    + 8 * (self.quarter >> 1),
            );
            let from = self.codes.add(32 * (h & !3) + 8 * (h & 3));
            cp_async_cg_16(to, from);
            cp_async_cg_16(to.add(16), from.add(64));
            if self.quarter == 0 {
                cp_async_ca_4(
                    self.sh.add(D_AT + st * PAIR_COLS + self.col),
                    self.scales.add(h).cast::<u32>(),
                );
            }
        }
    }

    /// The raw words of block `h`, nothing where not `live`.
    ///
    /// # Safety
    /// `h` is below the blocks of a row where `live`.
    #[inline(always)]
    unsafe fn ask<R: WideRow>(&self, h: usize, live: bool) -> Asked {
        let (x, hh) = (self.x0 + (h / 2) as u32 * R::BB as u32, h as u32 & 1);
        let u = self.unit() as u32;
        let raw = if live && self.row_live {
            [R::load(self.w, x, hh, u), R::load(self.w, x, hh, u + 1)]
        } else {
            [[0; 8]; 2]
        };
        let odd = matches!(R::SUM, Sum::Odd);
        let sums = if odd && live && self.col_live && self.quarter == 1 {
            // SAFETY: groups 4h .. 4h + 3 of the column, 16 bytes at a multiple of four words.
            unsafe { *(self.sums.add(4 * h) as *const U32x4) }.0
        } else {
            [0; 4]
        };
        Asked { raw, sums, x, hh }
    }

    /// `asked` decoded into stage `st`, nothing where not `live`.
    ///
    /// # Safety
    /// No thread reads the stage before the next barrier.
    #[inline(always)]
    unsafe fn land<R: WideRow>(&self, asked: Asked, live: bool, st: usize) {
        if live && self.row_live {
            // SAFETY: row tid / 4 < PAIR_ROWS of stage `st`, its units `unit()` and the next this thread's.
            unsafe {
                let row = self.sh.add(st * A_STAGE_W + (self.tid / 4) * A_ROW_W);
                let u = self.unit();
                land_row::<R>(row, &asked.raw[0], asked.x, asked.hh, u);
                land_row::<R>(row, &asked.raw[1], asked.x, asked.hh, u + 1);
            }
        }
        if matches!(R::SUM, Sum::Odd) && live && self.col_live && self.quarter == 1 {
            let s = asked.sums;
            // SAFETY: col < PAIR_COLS of stage `st`, this thread's alone on quarter 1. The sum of the sums is
            // the same modulo 2^32 signed or not.
            unsafe {
                *self.sh.add(C_AT + st * PAIR_COLS + self.col) = s[0]
                    .wrapping_add(s[1])
                    .wrapping_add(s[2])
                    .wrapping_add(s[3]);
            }
        }
    }

    /// Stage `st`'s block of n-tile `nt` of the warp into its four cells `acc[j0 ..]`.
    ///
    /// # Safety
    /// The whole warp calls it, `nt < nt_live`, over a published stage.
    #[inline(always)]
    unsafe fn fold<R: WideRow, const EXACT: bool>(
        &self,
        rows: Rows,
        st: usize,
        nt: usize,
        acc: &mut [f32; 4 * GEMM_NT],
        j0: usize,
    ) {
        let lane = self.tid % 32;
        let (g, t) = (lane / 4, lane & 3);
        let (n, n0) = (self.c0 + 8 * nt + g, self.c0 + 8 * nt + 2 * t);
        // SAFETY: columns n and n0, n0 + 1 (n0 even) are staged ones of the block, words 8t .. 8t + 8 < 32 of
        // column n the lane's.
        let cells = unsafe {
            ntile::<R, EXACT>(
                rows,
                self.sh.add(B_AT + st * B_STAGE_W + n * B_COL_W + 8 * t),
                self.sh.add(D_AT + st * PAIR_COLS + n0).cast::<f32>(),
                self.sh.add(C_AT + st * PAIR_COLS + n0).cast::<i32>(),
                [acc[j0], acc[j0 + 1], acc[j0 + 2], acc[j0 + 3]],
            )
        };
        acc[j0] = cells[0];
        acc[j0 + 1] = cells[1];
        acc[j0 + 2] = cells[2];
        acc[j0 + 3] = cells[3];
    }

    /// One walk of the K steps: every n-tile of the warp folded into `acc` in F32, or where `EXACT` n-tile
    /// `nx` alone into `acc[0..4]` by `scaled_sum`. Returns whether the F32 walk met a scale it does not take
    /// (`grouped.rs`, "Range"), on the thread that copied it.
    ///
    /// # Safety
    /// Every thread of the block calls it, converged, and no thread still reads a stage.
    #[inline(always)]
    unsafe fn walk<R: WideRow, const EXACT: bool>(
        &self,
        nx: usize,
        acc: &mut [f32; 4 * GEMM_NT],
    ) -> bool {
        let mut off = false;
        // SAFETY: block 0 into stage 0, which this fn's contract leaves free; one group commits its copies.
        unsafe {
            self.copy(0, 0);
            cp_async_commit_group();
            self.land::<R>(self.ask::<R>(0, true), true, 0);
        }
        let steps = 2 * self.n_sb;
        let mut h = 0usize;
        while h < steps {
            let st = h & 1;
            let more = h + 1 < steps;
            // SAFETY: block h + 1 < steps where asked for. One group of copies a step and none newer, so
            // waiting for all leaves step h's complete; the barrier publishes them and step h's rows, and
            // tells that every warp is done with the stage of step h - 1, which step h + 1's copies fill.
            let asked = unsafe {
                let asked = self.ask::<R>(h + 1, more);
                cp_async_wait_group(0);
                thread::sync_threads();
                if more {
                    self.copy(h + 1, st ^ 1);
                }
                cp_async_commit_group();
                asked
            };
            if !EXACT && self.col_live && self.quarter == 0 {
                // SAFETY: col < PAIR_COLS of stage `st`, published by the barrier.
                let d = unsafe { *self.sh.add(D_AT + st * PAIR_COLS + self.col) };
                off |= scale_off(f32::from_bits(d));
            }
            if self.active {
                let lane = self.tid % 32;
                // SAFETY: the warp's sixteen rows of stage `st`, published by the barrier; every branch is on
                // the warp's rows and columns.
                let rows = unsafe {
                    let rg = self.tid / 32 / WARPS_WIDE;
                    read_rows::<R>(self.sh.add(st * A_STAGE_W + 16 * rg * A_ROW_W), lane)
                };
                if EXACT {
                    if nx < self.nt_live {
                        // SAFETY: as the rows'; nx is one of the warp's n-tiles.
                        unsafe { self.fold::<R, EXACT>(rows, st, nx, acc, 0) };
                    }
                } else if self.nt_live == GEMM_NT {
                    let mut nt = 0usize;
                    while nt < GEMM_NT {
                        thread::__unroll_config::<0>();
                        // SAFETY: as the rows', every n-tile of the warp live.
                        unsafe { self.fold::<R, EXACT>(rows, st, nt, acc, 4 * nt) };
                        nt += 1;
                    }
                } else {
                    let mut nt = 0usize;
                    while nt < GEMM_NT {
                        thread::__unroll_config::<0>();
                        if nt < self.nt_live {
                            // SAFETY: as the rows', a live n-tile.
                            unsafe { self.fold::<R, EXACT>(rows, st, nt, acc, 4 * nt) };
                        }
                        nt += 1;
                    }
                }
            }
            // SAFETY: stage st ^ 1's rows and sums are read after the next step's barrier.
            unsafe { self.land::<R>(asked, more, st ^ 1) };
            h += 1;
        }
        off
    }
}

/// A launch's operands beside the two stacks and the output.
#[derive(Clone, Copy)]
struct Operands<'a> {
    q6: &'a [u32],
    s8: &'a [i32],
    d8: &'a [f32],
    cols: &'a [u32],
    tiles: &'a [u32],
    n_tiles: &'a [u32],
    sel: &'a [u32],
    n_card: u32,
    rows: usize,
    n_sb: usize,
    half_it: usize,
    n_slots: usize,
    max_tiles: usize,
    slot_div: u32,
    /// The down column's 32-value blocks and 64-value steps.
    blocks: usize,
    steps: usize,
}

impl Operands<'_> {
    /// Whether slot `slot`'s place is a card expert's, whose column the launch writes.
    ///
    /// # Safety
    /// `slot < n_slots`, and `sel` holds as many.
    #[inline(always)]
    unsafe fn on_card(&self, slot: usize) -> bool {
        // SAFETY: this fn's contract.
        unsafe { *self.sel.get_unchecked(slot) < self.n_card }
    }
}

/// One block: the pair of tiles that tile `block / slabs` starts, against features `64 · slab ..` of its
/// expert, `slab` the block's rest. Block 0 first checks every slot's place, and the blocks of tile 0 write
/// refused blocks over their features of every slot the route refused (the last `n_tiles[1]` of `cols`) on a
/// card place.
///
/// # Safety
/// Every thread of a block of [`PAIR_THREADS`] calls it, converged, `sh` its [`DYN_BYTES`] of shared memory,
/// 16-byte aligned; the operands are an entry's under its launch contract, the route table the one filled for
/// these stacks and this slot count.
#[inline(always)]
unsafe fn pair_body<R: WideRow>(
    [gate, up]: [&[u32]; 2],
    o: Operands<'_>,
    (oq, od, os): (
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<i32>,
    ),
    fault: FaultSink,
    sh: *mut u32,
) {
    let (block, tid) = (
        thread::blockIdx_x() as usize,
        thread::threadIdx_x() as usize,
    );
    let slabs = o.rows.div_ceil(PAIR_FEATURES);
    let (tile, slab) = (block / slabs, block % slabs);
    // The slab's first 32-value block of a down column.
    let b0 = slab * (PAIR_FEATURES / 32);
    if block == 0 {
        let mut slot = tid;
        while slot < o.n_slots {
            // SAFETY: slot < n_slots <= sel.len() by the launch contract.
            let place = unsafe { *o.sel.get_unchecked(slot) };
            if place != crate::hybrid::HOST && place >= o.n_card {
                fault.raise(FaultSite::ExpertId);
            }
            slot += PAIR_THREADS;
        }
    }
    // SAFETY: n_tiles.len() >= 2 by the launch contract.
    let (n, refused) = unsafe {
        (
            *o.n_tiles.get_unchecked(0) as usize,
            *o.n_tiles.get_unchecked(1) as usize,
        )
    };
    // Block-uniform: every thread read the same word.
    if tile == 0 && refused > 0 {
        let mut u = tid;
        while u < refused * 16 {
            let b = b0 + (u / 8) % 2;
            // SAFETY: the route wrote `refused` slots below n_slots at the end of cols, so the entry is a
            // slot's; b < blocks is a block of its column. No tile lists a refused slot, and each word is one
            // thread's.
            unsafe {
                let slot = *o.cols.get_unchecked(o.n_slots - refused + u / 16) as usize;
                if b < o.blocks && o.on_card(slot) {
                    let nan = (0, 0, f32::NAN);
                    quant32_store(nan, (slot, b, u % 8), o.steps, oq, od, os);
                    fault.raise(FaultSite::QuantColumn);
                }
            }
            u += PAIR_THREADS;
        }
    }
    // SAFETY: tiles.len() >= 2 · max_tiles by the launch contract, and the fill put an expert's tiles side by
    // side.
    let Some((expert, start, len)) = (unsafe { tile_pair(o.tiles, n.min(o.max_tiles), tile) })
    else {
        return; // block-uniform
    };
    let (wid, lane) = (tid / 32, tid % 32);
    let (rg, cg) = (wid / WARPS_WIDE, wid % WARPS_WIDE);
    // The block's n-tiles, half to each of the warps side by side; the last one's columns past the tile's
    // length repeat its first column, whose cells are not stored.
    let nt_all = len.div_ceil(8);
    let nts = nt_all.div_ceil(WARPS_WIDE);
    let nt_live = nt_all.saturating_sub(cg * nts).min(nts);
    // The warp's features, and the thread's staged row: sixteen a warp's rows, eight of the gate and the same
    // eight of the up.
    let f0 = slab * PAIR_FEATURES + 8 * rg;
    let sr = tid / 4;
    let f = slab * PAIR_FEATURES + 8 * (sr / 16) + sr % 8;
    let (col, quarter) = (tid / 4, tid & 3);
    // SAFETY: the entry is a listed slot's; its activation column is below act_cols, so the three column
    // starts are inside their planes.
    let (codes, sums, scales) = unsafe {
        let slot = *o
            .cols
            .get_unchecked(start + if col < len { col } else { 0 });
        let c = (slot / o.slot_div) as usize;
        (
            o.q6.as_ptr()
                .add(c * (128 * o.half_it) + 4 * (quarter & 1) + 32 * (quarter >> 1)),
            o.s8.as_ptr().add(c * 8 * o.n_sb),
            o.d8.as_ptr().add(c * 2 * o.n_sb),
        )
    };
    let p = Place {
        w: if sr % 16 < 8 { gate } else { up },
        sh,
        tid,
        n_sb: o.n_sb,
        // The host holds a stack's bytes below 2^32.
        x0: (expert * o.rows + f) as u32 * (R::BB as u32 * o.n_sb as u32),
        row_live: f < o.rows,
        col,
        quarter,
        col_live: col < 8 * nt_all,
        codes,
        sums,
        scales,
        c0: 8 * cg * nts,
        nt_live,
        // Warp-uniform, as rows come in whole 32s. A warp past the matrix's rows or the tile's columns decodes
        // and copies with the block and multiplies nothing.
        active: f0 < o.rows && nt_live > 0,
    };

    let mut acc = [0.0f32; 4 * GEMM_NT];
    // SAFETY: the block's threads are converged and its stages unread.
    let off = unsafe { p.walk::<R, false>(0, &mut acc) };
    let active = p.active;
    // SAFETY: the votes' words are the last of the block's shared memory.
    let votes = unsafe { sh.add(VOTE_AT) };
    if exact_vote!(active, acc, off, votes) {
        let mut nx = 0usize;
        while nx < nts {
            // Every warp is done with the walk before, whose last steps read the stages this walk's first
            // steps fill.
            thread::sync_threads();
            let mut one = [0.0f32; 4 * GEMM_NT];
            // SAFETY: as above, after the barrier.
            unsafe { p.walk::<R, true>(nx, &mut one) };
            if active && nx < nt_live {
                let mut j = 0usize;
                while j < 4 * GEMM_NT {
                    thread::__unroll_config::<0>();
                    if j / 4 == nx {
                        acc[j] = one[j % 4];
                    }
                    j += 1;
                }
            }
            nx += 1;
        }
    }

    // Every warp is done with its walk, so the stages hold the block's SwiGLU values: column `c` at word
    // `c · H_PITCH`, the slab's features in order.
    thread::sync_threads();
    let hs = sh.cast::<f32>();
    if active {
        let mut nt = 0usize;
        while nt < GEMM_NT {
            thread::__unroll_config::<0>();
            if nt < nt_live {
                let mut i = 0usize;
                while i < 2 {
                    thread::__unroll_config::<0>();
                    let c = p.c0 + 8 * nt + 2 * (lane & 3) + i;
                    if c < len {
                        // The lane's cells 0 and 1 are its gate row's, 2 and 3 its up row's.
                        let h = silu_mul(acc[4 * nt + i], acc[4 * nt + 2 + i]);
                        // SAFETY: c < PAIR_COLS and feature 8 · rg + lane / 4 < PAIR_FEATURES put the word
                        // below D_AT; one lane writes it.
                        unsafe { *hs.add(c * H_PITCH + 8 * rg + lane / 4) = h };
                    }
                    i += 1;
                }
            }
            nt += 1;
        }
    }
    thread::sync_threads();
    // An octet rounds one 32-value block of one column: a warp takes both blocks of two columns a round.
    let (o2, i) = (lane >> 3, lane & 7);
    let mut c0 = 2 * wid;
    while c0 < len {
        let (c, b) = (c0 + (o2 >> 1), o2 & 1);
        // SAFETY: c < PAIR_COLS and values 32b + 4i .. of the slab's 64 lie in the stage, 16-byte aligned (H_PITCH is a
        // multiple of four), published by the barrier; what no lane wrote is not stored below.
        let w = unsafe { *hs.add(c * H_PITCH + 32 * b + 4 * i).cast::<U32x4>() }.0;
        let v = [
            f32::from_bits(w[0]),
            f32::from_bits(w[1]),
            f32::from_bits(w[2]),
            f32::from_bits(w[3]),
        ];
        let (word, sum, dv, bad) = quant32_lane(v, lane);
        if c < len && b0 + b < o.blocks {
            // SAFETY: start + c is a listed slot's place in cols, the slot below n_slots and the block below
            // its column's; one lane of one block has the word.
            unsafe {
                let slot = *o.cols.get_unchecked(start + c) as usize;
                if o.on_card(slot) {
                    quant32_store((word, sum, dv), (slot, b0 + b, i), o.steps, oq, od, os);
                    if bad && i == 0 {
                        fault.raise(FaultSite::QuantColumn);
                    }
                }
            }
        }
        c0 += 2 * (PAIR_THREADS / 32);
    }
}

/// The entries, one line each: its name, its rows' type with the bytes of a super-block; and [`PairKernels`]'s
/// launch of the entry a weight type names.
macro_rules! pair_entries {
    ($($entry:ident, $prepare:ident: $R:ident, $bb:literal, $ty:ident;)*) => {
        $( const _: () = assert!(<$R as WideRow>::BB == $bb); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod pair_kernels {
            use super::*;

            $(
                /// The fused gate and up (module doc) over two stacks of the line's type: `n_experts` experts
                /// of `rows` rows of `n_sb` super-blocks each, the file's bytes. `cols`, `tiles` and `n_tiles`
                /// are the filled route table's; slot `s` reads activation column `s / slot_div` and, where
                /// its place `sel[s]` is below `n_card`, its column of `oq`, `od`, `os` takes the SwiGLU's
                /// `oblocks` blocks (`osteps` steps a column).
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds(512, 1)]
                #[launch_contract(
                    domain = 1,
                    block = (512, 1, 1),
                    dynamic_shared = 75840,
                    requires = (
                        4 * gate.len() >= n_experts * rows * $bb * n_sb,
                        4 * up.len() >= n_experts * rows * $bb * n_sb,
                        q6.len() >= act_cols * 128 * half_it,
                        s8.len() >= act_cols * 8 * n_sb,
                        d8.len() >= act_cols * 2 * n_sb,
                        cols.len() >= n_slots,
                        tiles.len() >= 2 * max_tiles,
                        n_tiles.len() >= 2,
                        sel.len() >= n_slots,
                        slot_div >= 1,
                        n_slots <= act_cols * slot_div,
                        oblocks >= 1,
                        rows == 32 * oblocks,
                        2 * osteps >= oblocks,
                        oq.len() >= n_slots * 16 * osteps,
                        od.len() >= n_slots * 2 * osteps,
                        os.len() >= n_slots * 2 * osteps
                    )
                )]
                pub fn $entry(
                    gate: &[u32],
                    up: &[u32],
                    q6: &[u32],
                    s8: &[i32],
                    d8: &[f32],
                    cols: &[u32],
                    tiles: &[u32],
                    n_tiles: &[u32],
                    sel: &[u32],
                    n_experts: u32,
                    rows: u32,
                    n_sb: u32,
                    half_it: u32,
                    act_cols: u32,
                    n_slots: u32,
                    max_tiles: u32,
                    slot_div: u32,
                    n_card: u32,
                    oblocks: u32,
                    osteps: u32,
                    mut oq: DisjointSlice<u32>,
                    mut od: DisjointSlice<f32>,
                    mut os: DisjointSlice<i32>,
                    fault: FaultSink,
                ) {
                    // Read by the launch contract only.
                    let _ = (n_experts, act_cols);
                    let o = Operands {
                        q6,
                        s8,
                        d8,
                        cols,
                        tiles,
                        n_tiles,
                        sel,
                        n_card,
                        rows: rows as usize,
                        n_sb: n_sb as usize,
                        half_it: half_it as usize,
                        n_slots: n_slots as usize,
                        max_tiles: max_tiles as usize,
                        slot_div,
                        blocks: oblocks as usize,
                        steps: osteps as usize,
                    };
                    let sh = DynamicSharedArray::<u32, 16>::get();
                    // SAFETY: the launch contract, a block of PAIR_THREADS with DYN_BYTES of shared memory;
                    // the host guarantees the table was filled for these stacks and this slot count.
                    unsafe {
                        pair_body::<$R>([gate, up], o, (&mut oq, &mut od, &mut os), fault, sh)
                    }
                }
            )*
        }

        impl PairKernels {
            /// The entry of `ty`'s launch over `a`, checked as `l`.
            fn launch(
                &self,
                stream: &CudaStream,
                a: &GateUpSwiglu<'_>,
                l: &PairLaunch<'_>,
                out: &mut GemmAct32,
                fault: FaultSink,
            ) -> Result<(), GpuError> {
                match a.ty[0] {
                    $(
                        GemmWeight::$ty => {
                            let prep = self.module.$prepare(LaunchConfig1D::new(
                                l.grid,
                                PAIR_THREADS_U32,
                                DYN_BYTES_U32,
                            ))?;
                            self.module.$entry(
                                stream,
                                &prep,
                                a.w[0].buf(),
                                a.w[1].buf(),
                                &a.act.q6,
                                &a.act.s8,
                                &a.act.d8,
                                &a.route.cols,
                                &a.route.tiles,
                                &a.route.n_tiles,
                                l.sel,
                                l.g.n_experts,
                                l.g.rows,
                                l.g.n_sb,
                                l.g.half_it,
                                l.g.act_cols,
                                l.g.n_slots,
                                l.g.max_tiles,
                                l.g.slot_div,
                                l.n_card,
                                l.blocks,
                                l.steps,
                                &mut out.q,
                                &mut out.d,
                                &mut out.s,
                                fault,
                            )?;
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

pair_entries! {
    gate_up_q2k_pair, prepare_gate_up_q2k_pair: Q2k, 84, Q2K;
    gate_up_q3k_pair, prepare_gate_up_q3k_pair: Q3k, 110, Q3K;
    gate_up_q4k_pair, prepare_gate_up_q4k_pair: Q4k, 144, Q4K;
    gate_up_q5k_pair, prepare_gate_up_q5k_pair: Q5k, 176, Q5K;
    gate_up_q6k_pair, prepare_gate_up_q6k_pair: Q6k, 210, Q6K;
    gate_up_iq2xxs_pair, prepare_gate_up_iq2xxs_pair: Iq2Xxs, 66, Iq2Xxs;
    gate_up_iq2xs_pair, prepare_gate_up_iq2xs_pair: Iq2Xs, 74, Iq2Xs;
    gate_up_iq2s_pair, prepare_gate_up_iq2s_pair: Iq2S, 82, Iq2S;
    gate_up_iq1s_pair, prepare_gate_up_iq1s_pair: Iq1S, 50, Iq1S;
    gate_up_iq1m_pair, prepare_gate_up_iq1m_pair: Iq1M, 56, Iq1M;
    gate_up_q1_0_pair, prepare_gate_up_q1_0_pair: Q1_0, 36, Q1_0;
    gate_up_iq3xxs_pair, prepare_gate_up_iq3xxs_pair: Iq3Xxs, 98, Iq3Xxs;
    gate_up_iq3s_pair, prepare_gate_up_iq3s_pair: Iq3S, 110, Iq3S;
    gate_up_iq4xs_pair, prepare_gate_up_iq4xs_pair: Iq4Xs, 136, Iq4Xs;
}

/// The entries a routed layer's gate and up take. Every form gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedForm {
    /// The fused launch where it can run ([`RoutedForm::Pairs`]), the card's tensor cores are a native FP4
    /// build's ([`crate::NATIVE_FP4`]) and the slots make [`PAIR_MEAN_COLS`] columns an expert of the layer;
    /// the tiles otherwise.
    Rule,
    /// The fused launch, refused by name where it has no entry: a gate and up of two types, a stack a 32-bit
    /// offset does not address, every slot's SwiGLU, or a down that reads the native FP4 form.
    Pairs,
    /// The gate's launch, the up's and the SwiGLU's ([`GemmKernels::enqueue_up_swiglu32`]).
    Tiles,
}

/// [`GemmKernels::enqueue_gate_up_swiglu32`]'s arguments: the gate's and the up's stacks of one layer over one
/// route ([`GemmArgs`]).
pub struct GateUpSwiglu<'a> {
    pub ty: [GemmWeight; 2],
    pub w: [&'a DeviceTensor<u32>; 2],
    pub rows_per_expert: usize,
    pub act: &'a GemmAct,
    pub route: &'a GemmRoute,
    pub input: GemmInput,
    /// Experts the slots were routed over, those of the stacks and those elsewhere: what the slots an expert
    /// gets are counted by.
    pub picks: usize,
    /// The gate's and the up's rows, `n_slots · rows_per_expert` each, which the fused launch leaves as they
    /// are.
    pub rows: [&'a mut DeviceBuffer<f32>; 2],
}

/// The fused entries, loaded into a context.
pub(super) struct PairKernels {
    module: pair_kernels::LoadedModule,
}

/// A fused launch's own shape, beside the checked [`GemmLaunch`].
struct PairLaunch<'a> {
    g: GemmLaunch,
    grid: u32,
    sel: &'a DeviceBuffer<u32>,
    n_card: u32,
    blocks: u32,
    steps: u32,
}

impl PairKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<PairKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
        // checks its launch contract.
        let module = unsafe { crate::shared_module!(pair_kernels, ctx)? };
        Ok(PairKernels { module })
    }
}

/// Why the fused launch has no entry for a gate and up of types `ty` in `words` words each, `None` where it
/// has one: `all` the SwiGLU of every slot, `native` a down in the native FP4 form.
fn no_pairs(
    ty: [GemmWeight; 2],
    words: [usize; 2],
    all: bool,
    native: bool,
) -> Option<&'static str> {
    if ty[0] != ty[1] {
        Some("the gate and the up are of two types")
    } else if words.iter().any(|&w| w > (u32::MAX / 4) as usize) {
        Some("a stack is past a 32-bit byte offset")
    } else if all {
        Some("the SwiGLU is every slot's, not the card slots'")
    } else if native {
        Some("the down reads the native FP4 form")
    } else {
        None
    }
}

/// Whether [`RoutedForm::Rule`] takes the fused launch for `n_slots` slots routed over `picks` experts.
fn fills_pairs(native_fp4: bool, n_slots: usize, picks: usize) -> bool {
    native_fp4 && n_slots >= PAIR_MEAN_COLS * picks
}

impl GemmKernels {
    /// The handle whose routed gate and up take `routed`: a gate's or a bench's, to hold the forms against
    /// each other. The same bits.
    #[must_use]
    pub fn with_routed_form(self, routed: RoutedForm) -> GemmKernels {
        GemmKernels { routed, ..self }
    }

    /// Enqueue `out = q8_1_32(silu(gate · x) · (up · x))` over `slots` of the last fill of `a.route`: the bytes
    /// and faults of [`GemmKernels::enqueue_gemm`] over the gate into `a.rows[0]` and then
    /// [`GemmKernels::enqueue_up_swiglu32`] over the up. In the fused form ([`RoutedForm`]) it is one launch
    /// over pairs of the table's tiles (`pair.rs`) that writes neither of `a.rows`. Asynchronous,
    /// allocation-free, capturable; `out`'s filled count is the route's slot count.
    pub fn enqueue_gate_up_swiglu32(
        &self,
        g32: &Gemm32Kernels,
        stream: &CudaStream,
        a: GateUpSwiglu<'_>,
        slots: SwigluSlots<'_>,
        out: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GemmKernels::enqueue_gate_up_swiglu32";
        let stack = |at: usize| GemmStack {
            ty: a.ty[at],
            w: a.w[at],
            rows_per_expert: a.rows_per_expert,
            act: a.act,
            route: a.route,
            input: a.input,
        };
        let g = GemmLaunch::check_stack(WHAT, &stack(0))?;
        GemmLaunch::check_stack(WHAT, &stack(1))?;
        let n_slots = g.n_slots as usize;
        #[cfg(bloomery_nvfp4_mma)]
        let native = out.native.is_some();
        #[cfg(not(bloomery_nvfp4_mma))]
        let native = false;
        let card = match slots {
            SwigluSlots::All => None,
            SwigluSlots::Card { sel, n_card } => Some((sel, n_card)),
        };
        let words = [a.w[0].buf().len(), a.w[1].buf().len()];
        let none = no_pairs(a.ty, words, card.is_none(), native);
        let pairs = match (self.routed, none) {
            (RoutedForm::Tiles, _) => false,
            (RoutedForm::Rule, none) => {
                none.is_none() && fills_pairs(crate::NATIVE_FP4, n_slots, a.picks)
            }
            (RoutedForm::Pairs, None) => true,
            (RoutedForm::Pairs, Some(why)) => {
                return Err(GpuError::shape(WHAT, format!("no fused launch: {why}")));
            }
        };
        if let (true, Some((sel, n_card))) = (pairs, card) {
            let (blocks, steps) =
                out.swiglu_launch(WHAT, n_slots, a.rows_per_expert, &*a.rows[0])?;
            if sel.len() < n_slots {
                return Err(GpuError::shape(
                    WHAT,
                    format!("sel.len() {} < {n_slots} slots", sel.len()),
                ));
            }
            let slabs = a.rows_per_expert.div_ceil(PAIR_FEATURES);
            let l = PairLaunch {
                grid: launch_u32(WHAT, "grid", slabs * g.max_tiles as usize)?,
                g,
                sel,
                n_card: launch_u32(WHAT, "n_card", n_card)?,
                blocks,
                steps,
            };
            self.pair.launch(stream, &a, &l, out, fault)?;
            out.fill(n_slots);
            return Ok(());
        }
        let GateUpSwiglu {
            ty,
            w,
            rows_per_expert,
            act,
            route,
            input,
            picks: _,
            rows: [gate, up],
        } = a;
        self.enqueue_gemm(
            stream,
            GemmArgs {
                ty: ty[0],
                w: w[0],
                rows_per_expert,
                act,
                route,
                input,
                y: &mut *gate,
            },
        )?;
        self.enqueue_up_swiglu32(
            g32,
            stream,
            GemmArgs {
                ty: ty[1],
                w: w[1],
                rows_per_expert,
                act,
                route,
                input,
                y: up,
            },
            gate,
            slots,
            out,
            fault,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the rule takes the fused launch: a long prompt's walks on a build with the native FP4 products.
    /// Mutant: the build left out of the rule.
    #[test]
    fn the_rule_takes_pairs_where_half_a_tile_an_expert_is_routed() {
        // Ten slots a row over 512 experts: 1,639 rows make 32 columns an expert.
        assert!(!fills_pairs(true, 1_638 * 10, 512));
        assert!(fills_pairs(true, 1_639 * 10, 512));
        assert!(fills_pairs(true, 20_480 * 10, 512));
        // A card of any other build keeps its entries.
        assert!(!fills_pairs(false, 20_480 * 10, 512));
    }

    /// What the fused launch has no entry for, each alone.
    #[test]
    fn a_launch_with_no_fused_entry_says_why() {
        let (a, b) = (GemmWeight::Iq3S, GemmWeight::Iq2S);
        let most = (u32::MAX / 4) as usize;
        assert_eq!(no_pairs([a, a], [most, most], false, false), None);
        for none in [
            no_pairs([a, b], [1, 1], false, false),
            no_pairs([a, a], [1, most + 1], false, false),
            no_pairs([a, a], [1, 1], true, false),
            no_pairs([a, a], [1, 1], false, true),
        ] {
            assert!(none.is_some());
        }
    }
}
