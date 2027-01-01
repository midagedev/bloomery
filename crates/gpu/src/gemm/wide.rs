//! The wide form of the grouped GEMM: the launch a one-expert table takes ([`WideKernels::takes`]), with the
//! numeric contract, the operands and the bits of `grouped.rs`'s entries.
//!
//! Geometry. A block is [`WIDE_THREADS`] threads over [`WIDE_ROWS`] rows and up to [`WIDE_COLS`] columns: a
//! warp takes sixteen rows by `8 · nts` columns, four warps side by side over the same rows. A tile of
//! `grouped.rs` decodes a super-block once for 64 columns, and there each of a row's four lanes reads the same
//! bytes; here a super-block is decoded once for all of a block's columns, each value by one thread. That is
//! what the shape is for: at 64 columns the decode, its reads of the row and of the grid tables and their
//! latency at the head of every step, was the larger part of an i-quant's step, and the tensor cores idled.
//!
//! A step is one 128-value block. The block's shared memory holds two stages of the rows' int8 values
//! (`wide_rows.rs`) and of the columns' codes, and a step has one barrier: before it every thread asks for the
//! next step's raw words and waits for this step's copies; after it the next step's columns are copied into
//! the stage the step before used, the warps multiply this step's stages, and the raw words, by then in
//! registers, are decoded into that other stage. A warp takes its rows with `ldmatrix.x4`, one a 32-value
//! sub-block, and the codes in the quantizer's q6 permutation, the instruction's own.
//!
//! One block is resident an SM. How wide a tile is ([`warp_tiles`]) is the launch's: as wide as keeps the
//! waves over the card's SMs few, so a matrix of few rows spreads over more, narrower tiles.
//!
//! Range. The F32 walk marks each staged activation scale once, on the thread that asked for it, instead of in
//! every warp; the rule and the exact walk that follows are `grouped.rs`'s.

use super::f32tile::ProductCell;
use super::gemm32::{RASTER_BYTES, raster_group, raster32};
use super::grouped::{B_COL_W, GEMM_NT, GemmLaunch, scale_off, scaled_sum, sum32, sum32_one};
use super::route::one_expert_listed;
use super::wide_rows::{
    A_FACTOR, A_ROW_W, A_SCALE, Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Min, Q1_0,
    Q2k, Q3k, Q4k, Q5k, Q6k, Sum, WideRow,
};
use super::{GEMM_BN, GemmArgs, GemmWeight};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, LaunchConfig1D};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::{F32x2, U32x2, U32x4};
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k16_s32_s8, mma_m16n8k32_s32_s8};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Rows a block takes: four warps of sixteen.
const WIDE_ROWS: usize = 64;
/// Warps side by side over the same rows.
const WARPS_WIDE: usize = 4;
/// Columns a block takes at most, [`GEMM_NT`] n-tiles a warp.
const WIDE_COLS: usize = WARPS_WIDE * 8 * GEMM_NT;
const WIDE_THREADS: usize = 512;
const WIDE_THREADS_U32: u32 = WIDE_THREADS as u32;
/// Shared words of the block's range vote, one a warp (`exact_vote!` takes the name from here).
const VOTE_WORDS: usize = WIDE_THREADS / 32;

// The block's dynamic shared memory, in words: two stages of the rows, two of the columns' codes, two of the
// columns' scales, two of their code sums (a type of `Sum::Odd` alone), then the range vote.
const A_STAGE_W: usize = WIDE_ROWS * A_ROW_W;
const B_STAGE_W: usize = WIDE_COLS * B_COL_W;
const B_AT: usize = 2 * A_STAGE_W;
const D_AT: usize = B_AT + 2 * B_STAGE_W;
const C_AT: usize = D_AT + 2 * WIDE_COLS;
const VOTE_AT: usize = C_AT + 2 * WIDE_COLS;
const DYN_BYTES: usize = 4 * (VOTE_AT + VOTE_WORDS);
const DYN_BYTES_U32: u32 = DYN_BYTES as u32;

// Every sixteen values of a stage's rows have one thread, and every four of a column's eight code chunks.
const _: () = assert!(WIDE_THREADS == 8 * WIDE_ROWS && WIDE_THREADS == 2 * WIDE_COLS);
const _: () = assert!(WIDE_THREADS == 32 * WARPS_WIDE * (WIDE_ROWS / 16));
// The entries' attributes spell the block and its dynamic bytes as literals, the contract the tile's width.
const _: () = assert!(WIDE_THREADS == 512 && DYN_BYTES == 96_320 && GEMM_NT == 8 && GEMM_BN == 64);
// What a block may hold.
const _: () = assert!(DYN_BYTES <= 101_376);
const _: () = assert!(B_AT.is_multiple_of(4) && D_AT.is_multiple_of(4) && C_AT.is_multiple_of(4));

/// Factor byte `b` of a staged row's two factor words, signed.
#[inline(always)]
fn signed_factor(f: [u32; 2], b: usize) -> i32 {
    ((f[b / 4] >> (8 * (b % 4))) as u8 as i8) as i32
}

/// Factor byte `b` in every byte of a word.
#[inline(always)]
fn factor_word(f: [u32; 2], b: usize) -> u32 {
    ((f[b / 4] >> (8 * (b % 4))) & 0xff) * 0x0101_0101
}

/// The factors of 32-value sub-block `c`'s two halves in the rows of factor words `f0` and `f1`, a row after
/// the other: `by16` each half's own, else the sub-block's one in both.
#[inline(always)]
fn scales_of(by16: bool, (f0, f1): ([u32; 2], [u32; 2]), c: usize) -> [i32; 4] {
    if by16 {
        [
            signed_factor(f0, 2 * c),
            signed_factor(f0, 2 * c + 1),
            signed_factor(f1, 2 * c),
            signed_factor(f1, 2 * c + 1),
        ]
    } else {
        let (s0, s1) = (signed_factor(f0, 2 * c), signed_factor(f1, 2 * c));
        [s0, s0, s1, s1]
    }
}

/// The minima of sub-block `c` as an A fragment of their own, each repeated over the values it covers: the
/// two rows' over values 0..16, then over 16..32.
#[inline(always)]
fn mins_of(by16: bool, (f0, f1): ([u32; 2], [u32; 2]), c: usize) -> [u32; 4] {
    let second = [factor_word(f0, 2 * c + 1), factor_word(f1, 2 * c + 1)];
    let first = if by16 {
        [factor_word(f0, 2 * c), factor_word(f1, 2 * c)]
    } else {
        second
    };
    [first[0], first[1], second[0], second[1]]
}

/// The lane's words of the four 8x8 matrices whose rows start at `p`, a lane's own.
///
/// # Safety
/// The whole warp issues it, `p` the lane's 16-byte aligned row of the block's shared memory.
#[inline(always)]
pub(super) unsafe fn quad(p: *mut u32) -> [u32; 4] {
    // SAFETY: this fn's contract.
    unsafe { ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(p.cast_const().cast::<u8>())) }
}

/// The four sums of an n-tile over the step's sub-blocks, the accumulators chained: `a` the sub-blocks' A
/// fragments, `b` the n-tile's eight code words.
///
/// # Safety
/// Every lane of the warp calls it, its fragments in the layout of `mma.sync.m16n8k32`.
#[inline(always)]
unsafe fn chain32(a: [[u32; 4]; 4], b: [u32; 8]) -> [i32; 4] {
    // SAFETY: this fn's contract.
    unsafe {
        let s = mma_m16n8k32_s32_s8([0; 4], a[0], [b[0], b[1]]);
        let s = mma_m16n8k32_s32_s8(s, a[1], [b[2], b[3]]);
        let s = mma_m16n8k32_s32_s8(s, a[2], [b[4], b[5]]);
        mma_m16n8k32_s32_s8(s, a[3], [b[6], b[7]])
    }
}

/// The four `isum` of an n-tile as `R`'s staged row holds its values ([`Sum`]): `sc` its factors
/// ([`scales_of`]), `odd` the code sums of the two columns.
///
/// # Safety
/// [`chain32`]'s.
#[inline(always)]
unsafe fn isums<R: WideRow>(
    a: [[u32; 4]; 4],
    sc: [[i32; 4]; 4],
    b: [u32; 8],
    odd: [i32; 2],
) -> [i32; 4] {
    let mut sum = [0i32; 4];
    match R::SUM {
        // SAFETY: this fn's contract.
        Sum::Plain => unsafe { chain32(a, b) },
        Sum::Odd => {
            // SAFETY: this fn's contract.
            let s = unsafe { chain32(a, b) };
            [
                2 * s[0] + odd[0],
                2 * s[1] + odd[1],
                2 * s[2] + odd[0],
                2 * s[3] + odd[1],
            ]
        }
        Sum::By32 => {
            let mut c = 0usize;
            while c < 4 {
                thread::__unroll_config::<0>();
                // SAFETY: this fn's contract.
                let s = unsafe { mma_m16n8k32_s32_s8([0; 4], a[c], [b[2 * c], b[2 * c + 1]]) };
                sum[0] += sc[c][0] * s[0];
                sum[1] += sc[c][0] * s[1];
                sum[2] += sc[c][2] * s[2];
                sum[3] += sc[c][2] * s[3];
                c += 1;
            }
            sum
        }
        Sum::By16 => {
            let mut c = 0usize;
            while c < 4 {
                thread::__unroll_config::<0>();
                // SAFETY: this fn's contract; the low half of a k32 A fragment is the k16 fragment of
                // values 0..16, the high half of 16..32.
                let (l, u) = unsafe {
                    (
                        mma_m16n8k16_s32_s8([0; 4], [a[c][0], a[c][1]], b[2 * c]),
                        mma_m16n8k16_s32_s8([0; 4], [a[c][2], a[c][3]], b[2 * c + 1]),
                    )
                };
                sum[0] += sc[c][0] * l[0] + sc[c][1] * u[0];
                sum[1] += sc[c][0] * l[1] + sc[c][1] * u[1];
                sum[2] += sc[c][2] * l[2] + sc[c][3] * u[2];
                sum[3] += sc[c][2] * l[3] + sc[c][3] * u[3];
                c += 1;
            }
            sum
        }
    }
}

/// What a lane holds of a step's sixteen staged rows: the A fragments of the four sub-blocks, and of its two
/// rows the factors ([`scales_of`]), the minima ([`mins_of`]) and the floats `[d, min]`.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    a: [[u32; 4]; 4],
    sc: [[i32; 4]; 4],
    mins: [[u32; 4]; 4],
    d: [[f32; 2]; 2],
}

/// The lane's [`Rows`] of the staged rows `rows`.
///
/// # Safety
/// The whole warp calls it on sixteen rows of [`A_ROW_W`] words of its shared memory, 16-byte aligned and
/// published by a barrier.
#[inline(always)]
pub(super) unsafe fn read_rows<R: WideRow>(rows: *mut u32, lane: usize) -> Rows {
    // SAFETY: this fn's contract.
    let (a, r0, r1) = unsafe {
        let p = rows.add((lane % 16) * A_ROW_W + 4 * (lane / 16));
        let q = rows.add((lane / 4) * A_ROW_W + A_SCALE);
        (
            [quad(p), quad(p.add(8)), quad(p.add(16)), quad(p.add(24))],
            (*(q as *const U32x4)).0,
            (*(q.add(8 * A_ROW_W) as *const U32x4)).0,
        )
    };
    let f = ([r0[2], r0[3]], [r1[2], r1[3]]);
    let sc = match R::SUM {
        Sum::Plain | Sum::Odd => [[0; 4]; 4],
        Sum::By32 | Sum::By16 => {
            let by16 = matches!(R::SUM, Sum::By16);
            [
                scales_of(by16, f, 0),
                scales_of(by16, f, 1),
                scales_of(by16, f, 2),
                scales_of(by16, f, 3),
            ]
        }
    };
    let mins = match R::MIN {
        Min::None => [[0; 4]; 4],
        Min::By32 | Min::By16 => {
            let by16 = matches!(R::MIN, Min::By16);
            [
                mins_of(by16, f, 0),
                mins_of(by16, f, 1),
                mins_of(by16, f, 2),
                mins_of(by16, f, 3),
            ]
        }
    };
    let d = [
        [f32::from_bits(r0[0]), f32::from_bits(r0[1])],
        [f32::from_bits(r1[0]), f32::from_bits(r1[1])],
    ];
    Rows { a, sc, mins, d }
}

/// The lane's four cells of one n-tile, `acc` with a step's block folded in: by `scaled_sum` where `EXACT`,
/// else in F32 (`grouped.rs`, "Range"). `b` is the lane's eight code words of the n-tile, `dt` and `ct` the
/// scales and the code sums of its two columns.
///
/// # Safety
/// The whole warp calls it; the pointers are into published stages, `b` 16-byte and the others 8-byte
/// aligned, `ct` read for a type of [`Sum::Odd`] alone.
#[inline(always)]
pub(super) unsafe fn ntile<R: WideRow, const EXACT: bool>(
    rows: Rows,
    b: *const u32,
    dt: *const f32,
    ct: *const i32,
    acc: [f32; 4],
) -> [f32; 4] {
    let min = !matches!(R::MIN, Min::None);
    // SAFETY: this fn's contract.
    let (isum, imin, dcol) = unsafe {
        let (lo, hi) = ((*(b as *const U32x4)).0, (*(b.add(4) as *const U32x4)).0);
        let b = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        let odd = if matches!(R::SUM, Sum::Odd) {
            let c = (*(ct as *const U32x2)).0;
            [c[0] as i32, c[1] as i32]
        } else {
            [0; 2]
        };
        (
            isums::<R>(rows.a, rows.sc, b, odd),
            if min { chain32(rows.mins, b) } else { [0; 4] },
            (*(dt as *const F32x2)).0,
        )
    };
    let mut out = [0.0f32; 4];
    let mut i = 0usize;
    while i < 4 {
        thread::__unroll_config::<0>();
        let (a, scale) = (rows.d[i / 2], dcol[i & 1]);
        let sums = [isum[i] as f32, imin[i] as f32];
        out[i] = if EXACT {
            let a = [f64::from(a[0]), if min { f64::from(a[1]) } else { 0.0 }];
            scaled_sum(a, sums, scale, f64::from(acc[i])) as f32
        } else if min {
            sum32(a, sums, scale, acc[i])
        } else {
            sum32_one(a[0], sums[0], scale, acc[i])
        };
        i += 1;
    }
    out
}

/// Starts the copies of a thread's half of one 128-value block of its column's codes: the four runs of the
/// q6 permutation at the block's place, sixteen bytes of each.
///
/// # Safety
/// `from + 32i` and `to + 8i` (i < 4) are 16-byte aligned runs of four words, the first of global memory,
/// the second of shared memory no thread reads before the copies are waited for.
#[inline(always)]
unsafe fn copy_codes(to: *mut u32, from: *const u32) {
    // SAFETY: this fn's contract.
    unsafe {
        cp_async_cg_16(to, from);
        cp_async_cg_16(to.add(8), from.add(32));
        cp_async_cg_16(to.add(16), from.add(64));
        cp_async_cg_16(to.add(24), from.add(96));
    }
}

/// Unit `u` of a staged row, decoded from its raw words `raw` and written to `row`.
///
/// # Safety
/// `row` is a row of [`A_ROW_W`] words of a stage no thread reads before the next barrier, 16-byte aligned,
/// and each of its eight units is one thread's.
#[inline(always)]
pub(super) unsafe fn land_row<R: WideRow>(
    row: *mut u32,
    raw: &[u32; 8],
    x: u32,
    hh: u32,
    u: usize,
) {
    let c = R::codes(raw, x, hh, u as u32);
    // SAFETY: this fn's contract; the eight units write words 0..32 once each, unit 0 the words from
    // A_SCALE and unit `u` byte `u` of the factor words.
    unsafe {
        if R::RUN {
            *(row.add(4 * u) as *mut U32x4) = U32x4(c);
        } else {
            *row.add(R::at(u, 0)) = c[0];
            *row.add(R::at(u, 1)) = c[1];
            *row.add(R::at(u, 2)) = c[2];
            *row.add(R::at(u, 3)) = c[3];
        }
        if matches!(R::SUM, Sum::By32 | Sum::By16) || !matches!(R::MIN, Min::None) {
            *row.add(A_FACTOR).cast::<u8>().add(u) = R::factor(raw, x, hh, u as u32) as u8;
        }
        if u == 0 {
            let d = R::scales(raw, x);
            *row.add(A_SCALE) = d[0].to_bits();
            if !matches!(R::MIN, Min::None) {
                *row.add(A_SCALE + 1) = d[1].to_bits();
            }
        }
    }
}

/// One thread's place in its block, and the block's operands.
#[derive(Clone, Copy)]
struct Place<'a> {
    w: &'a [u32],
    /// The block's shared memory.
    sh: *mut u32,
    tid: usize,
    n_sb: usize,
    /// The first byte of the thread's row, and whether the matrix has the row.
    x0: u32,
    row_live: bool,
    /// The thread's column of the block and its half of each run of codes, whether the tile has the column,
    /// and the column's codes (from that half), code sums and scales.
    col: usize,
    side: usize,
    col_live: bool,
    codes: *const u32,
    sums: *const i32,
    scales: *const f32,
    /// The warp's first column, its n-tiles the tile holds, and whether it multiplies.
    c0: usize,
    nt_live: usize,
    active: bool,
}

/// What a thread reads of a block one step ahead: its unit's raw words and, of a type of [`Sum::Odd`], the
/// code sums of its column.
#[derive(Clone, Copy)]
struct Asked {
    raw: [u32; 8],
    sums: [u32; 4],
    x: u32,
    hh: u32,
}

impl Place<'_> {
    /// The thread's copies of 128-value block `h` of its column into stage `st`: its codes, and on side 0 the
    /// block's scale.
    ///
    /// # Safety
    /// `h` is below the columns' blocks, and no thread reads the stage before the copies are waited for and a
    /// barrier.
    #[inline(always)]
    unsafe fn copy(&self, h: usize, st: usize) {
        if !self.col_live {
            return;
        }
        // SAFETY: col < WIDE_COLS, so the destinations are inside stage `st`, 16-byte aligned; the source's
        // runs, each term a multiple of four words, are block h's of a column inside the planes.
        unsafe {
            copy_codes(
                self.sh
                    .add(B_AT + st * B_STAGE_W + self.col * B_COL_W + 4 * self.side),
                self.codes.add(32 * (h & !3) + 8 * (h & 3)),
            );
            if self.side == 0 {
                cp_async_ca_4(
                    self.sh.add(D_AT + st * WIDE_COLS + self.col),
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
        let raw = if live && self.row_live {
            R::load(self.w, x, hh, self.tid as u32 & 7)
        } else {
            [0; 8]
        };
        let odd = matches!(R::SUM, Sum::Odd);
        let sums = if odd && live && self.col_live && self.side == 1 {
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
            // SAFETY: row tid / 8 < WIDE_ROWS of stage `st`, its unit tid % 8 this thread's.
            unsafe {
                let row = self.sh.add(st * A_STAGE_W + (self.tid / 8) * A_ROW_W);
                land_row::<R>(row, &asked.raw, asked.x, asked.hh, self.tid & 7);
            }
        }
        if matches!(R::SUM, Sum::Odd) && live && self.col_live && self.side == 1 {
            let s = asked.sums;
            // SAFETY: col < WIDE_COLS of stage `st`, this thread's alone on side 1. The sum of the sums is
            // the same modulo 2^32 signed or not.
            unsafe {
                *self.sh.add(C_AT + st * WIDE_COLS + self.col) = s[0]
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
                self.sh.add(D_AT + st * WIDE_COLS + n0).cast::<f32>(),
                self.sh.add(C_AT + st * WIDE_COLS + n0).cast::<i32>(),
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
    /// (module doc, "Range"), on the thread that copied it.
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
            if !EXACT && self.col_live && self.side == 0 {
                // SAFETY: col < WIDE_COLS of stage `st`, published by the barrier.
                let d = unsafe { *self.sh.add(D_AT + st * WIDE_COLS + self.col) };
                off |= scale_off(f32::from_bits(d));
            }
            if self.active {
                // SAFETY: the warp's sixteen rows of stage `st`, and its n-tiles below nt_live, published by
                // the barrier; every branch is on the warp's rows and columns.
                unsafe {
                    let rg = self.tid / 32 / WARPS_WIDE;
                    let rows = read_rows::<R>(
                        self.sh.add(st * A_STAGE_W + 16 * rg * A_ROW_W),
                        self.tid % 32,
                    );
                    if EXACT {
                        if nx < self.nt_live {
                            self.fold::<R, EXACT>(rows, st, nx, acc, 0);
                        }
                    } else if self.nt_live == GEMM_NT {
                        let mut nt = 0usize;
                        while nt < GEMM_NT {
                            thread::__unroll_config::<0>();
                            self.fold::<R, EXACT>(rows, st, nt, acc, 4 * nt);
                            nt += 1;
                        }
                    } else {
                        let mut nt = 0usize;
                        while nt < GEMM_NT {
                            thread::__unroll_config::<0>();
                            if nt < self.nt_live {
                                self.fold::<R, EXACT>(rows, st, nt, acc, 4 * nt);
                            }
                            nt += 1;
                        }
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

/// A block's output tile: `y[slot · rows + r]` of the `len` slots from `cols[start]` on, and the warp's first
/// row.
#[derive(Clone, Copy)]
pub(super) struct Tile<'a> {
    pub(super) cols: &'a [u32],
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) rows: usize,
    pub(super) row0: usize,
}

impl Tile<'_> {
    /// The lane's four cells of n-tile `nt` of a warp whose first column is `c0`, from `acc[j0 ..]`, into
    /// `y`; a column past the tile's length is not stored.
    ///
    /// # Safety
    /// The warp's rows are the matrix's, and each lane stores an n-tile once.
    #[inline(always)]
    pub(super) unsafe fn store<Y: ProductCell>(
        &self,
        y: &mut DisjointSlice<Y>,
        (c0, nt): (usize, usize),
        acc: &[f32; 4 * GEMM_NT],
        j0: usize,
    ) {
        let lane = warp::lane_id() as usize;
        let mut i = 0usize;
        while i < 4 {
            thread::__unroll_config::<0>();
            let n = c0 + 8 * nt + 2 * (lane & 3) + (i & 1);
            if n < self.len {
                let r = self.row0 + lane / 4 + 8 * (i / 2);
                // SAFETY: start + n is a listed slot's place in cols, the slot below n_slots and r below
                // rows, so the cell is inside y, and one lane of one block has it.
                unsafe {
                    let slot = *self.cols.get_unchecked(self.start + n) as usize;
                    *y.get_unchecked_mut(slot * self.rows + r) = Y::of(acc[j0 + i]);
                }
            }
            i += 1;
        }
    }
}

/// A launch's operands beside the weights and the output.
#[derive(Clone, Copy)]
struct Operands<'a> {
    q6: &'a [u32],
    s8: &'a [i32],
    d8: &'a [f32],
    cols: &'a [u32],
    tiles: &'a [u32],
    n_tiles: &'a [u32],
    rows: usize,
    n_sb: usize,
    half_it: usize,
    n_slots: usize,
    slot_div: u32,
    /// The grid: slabs, tiles, tiles a group, n-tiles a warp.
    grid: [usize; 4],
}

/// One block: tile `tile` of the table's listed slots, `8 · nts · WARPS_WIDE` of them, against slab `slab` of
/// the matrix, [`WIDE_ROWS`] rows. The blocks of tile 0 first write NaN over their rows of every slot the
/// route refused, the last `n_tiles[1]` entries of `cols`; a slot a remapped route left to the host is
/// neither listed nor refused, and nothing of it is written.
///
/// # Safety
/// Every thread of a block of [`WIDE_THREADS`] calls it, converged, `sh` its [`DYN_BYTES`] of shared memory,
/// 16-byte aligned; the operands are an entry's under its launch contract, the route table the one filled for
/// this stack and slot count.
#[inline(always)]
unsafe fn wide_body<R: WideRow, Y: ProductCell>(
    w: &[u32],
    o: Operands<'_>,
    y: &mut DisjointSlice<Y>,
    sh: *mut u32,
) {
    let [row_tiles, col_tiles, group, nts] = o.grid;
    let Some((tile, slab)) = raster32(thread::blockIdx_x() as usize, row_tiles, col_tiles, group)
    else {
        return; // block-uniform
    };
    let tid = thread::threadIdx_x() as usize;
    // SAFETY: n_tiles.len() >= 2 by the launch contract. The fill made at most ceil(n_slots / GEMM_BN) tiles
    // of one expert, and `tiles` is whole tiles of two words (`GemmRoute::new`), so the contract's
    // 32 · tiles.len() >= n_slots holds them all.
    let (listed, refused) = unsafe {
        (
            one_expert_listed(o.tiles, o.n_tiles),
            *o.n_tiles.get_unchecked(1) as usize,
        )
    };
    // Block-uniform: every thread read the same word.
    if tile == 0 && refused > 0 {
        let first = o.n_slots - refused;
        let mut u = tid;
        while u < refused * WIDE_ROWS {
            let r = slab * WIDE_ROWS + u % WIDE_ROWS;
            if r < o.rows {
                // SAFETY: the route wrote `refused` slots below n_slots at cols[first..n_slots], and r is
                // below rows, so the cell is inside y; no tile lists a refused slot, and each (slot, row) is
                // one thread's.
                unsafe {
                    let slot = *o.cols.get_unchecked(first + u / WIDE_ROWS) as usize;
                    *y.get_unchecked_mut(slot * o.rows + r) = Y::of(f32::NAN);
                }
            }
            u += WIDE_THREADS;
        }
    }
    let start = tile * (8 * WARPS_WIDE) * nts;
    if start >= listed {
        return; // block-uniform
    }
    let len = (listed - start).min(8 * WARPS_WIDE * nts);
    // The block's n-tiles; the last one's columns past the tile's length repeat its first column, whose cells
    // are not stored.
    let nt_all = len.div_ceil(8);
    let (rg, cg) = (tid / 32 / WARPS_WIDE, tid / 32 % WARPS_WIDE);
    let nt_live = nt_all.saturating_sub(cg * nts).min(nts);
    let row0 = slab * WIDE_ROWS + 16 * rg;
    let row = slab * WIDE_ROWS + tid / 8;
    let (col, side) = (tid / 2, tid & 1);
    // SAFETY: the entry is a listed slot's; its activation column is below act_cols, so the three column
    // starts are inside their planes.
    let (codes, sums, scales) = unsafe {
        let slot = *o
            .cols
            .get_unchecked(start + if col < len { col } else { 0 });
        let c = (slot / o.slot_div) as usize;
        (
            o.q6.as_ptr().add(c * (128 * o.half_it) + 4 * side),
            o.s8.as_ptr().add(c * 8 * o.n_sb),
            o.d8.as_ptr().add(c * 2 * o.n_sb),
        )
    };
    let p = Place {
        w,
        sh,
        tid,
        n_sb: o.n_sb,
        // The host holds the stack's bytes below 2^32.
        x0: row as u32 * (R::BB as u32 * o.n_sb as u32),
        row_live: row < o.rows,
        col,
        side,
        col_live: col < 8 * nt_all,
        codes,
        sums,
        scales,
        c0: 8 * cg * nts,
        nt_live,
        // Warp-uniform, as rows come in sixteens. A warp past the matrix's rows or the tile's columns decodes
        // and copies with the block and multiplies nothing.
        active: row0 < o.rows && nt_live > 0,
    };
    let cells = Tile {
        cols: o.cols,
        start,
        len,
        rows: o.rows,
        row0,
    };

    let mut acc = [0.0f32; 4 * GEMM_NT];
    // SAFETY: the block's threads are converged and its stages unread.
    let off = unsafe { p.walk::<R, false>(0, &mut acc) };
    let active = p.active;
    // SAFETY: the votes' words are the last of the block's shared memory.
    let votes = unsafe { sh.add(VOTE_AT) };
    if exact_vote!(active, acc, off, votes) {
        // Block-uniform: warp column 0's n-tiles, the most of any.
        let nt_most = nt_all.min(nts);
        let mut nx = 0usize;
        while nx < nt_most {
            // Every warp is done with the walk before, whose last steps read the stages this walk's first
            // steps fill.
            thread::sync_threads();
            let mut one = [0.0f32; 4 * GEMM_NT];
            // SAFETY: as above, after the barrier; the store is on the warp's rows and columns, and the F32
            // walk's cells are not stored.
            unsafe {
                p.walk::<R, true>(nx, &mut one);
                if active && nx < nt_live {
                    cells.store(y, (p.c0, nx), &one, 0);
                }
            }
            nx += 1;
        }
    } else if active {
        let mut nt = 0usize;
        while nt < GEMM_NT {
            thread::__unroll_config::<0>();
            if nt < nt_live {
                // SAFETY: the warp's rows are the matrix's, and each n-tile is stored once.
                unsafe { cells.store(y, (p.c0, nt), &acc, 4 * nt) };
            }
            nt += 1;
        }
    }
}

/// The entries, one line each: its name, its rows' type with the bytes of a super-block, and its cell; and
/// [`WideKernels`]'s launch of the entry a weight type and a cell name.
macro_rules! wide_entries {
    ($($entry:ident, $prepare:ident: $R:ident, $bb:literal, $Y:ty;)*) => {
        $( const _: () = assert!(<$R as WideRow>::BB == $bb); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod wide_kernels {
            use super::*;

            $(
                /// The wide GEMM (module doc) over a one-expert stack of the line's type: `rows` rows of
                /// `n_sb` super-blocks, the file's bytes. `cols`, `tiles` and `n_tiles` are the filled
                /// route table's, `row_tiles` slabs by `col_tiles` tiles of `32 · nts` slots the grid, in groups
                /// of `group` tiles (`raster32`); slot `s` reads activation column `s / slot_div` and
                /// writes `y[s · rows ..]`.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds(512, 1)]
                #[launch_contract(
                    domain = 1,
                    block = (512, 1, 1),
                    dynamic_shared = 96320,
                    requires = (
                        4 * w.len() >= rows * $bb * n_sb,
                        q6.len() >= act_cols * 128 * half_it,
                        s8.len() >= act_cols * 8 * n_sb,
                        d8.len() >= act_cols * 2 * n_sb,
                        cols.len() >= n_slots,
                        32 * tiles.len() >= n_slots,
                        n_tiles.len() >= 2,
                        slot_div >= 1,
                        n_slots <= act_cols * slot_div,
                        group >= 1,
                        nts >= 1,
                        nts <= 8,
                        y.len() >= n_slots * rows
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    q6: &[u32],
                    s8: &[i32],
                    d8: &[f32],
                    cols: &[u32],
                    tiles: &[u32],
                    n_tiles: &[u32],
                    rows: u32,
                    n_sb: u32,
                    half_it: u32,
                    act_cols: u32,
                    n_slots: u32,
                    slot_div: u32,
                    row_tiles: u32,
                    col_tiles: u32,
                    group: u32,
                    nts: u32,
                    mut y: DisjointSlice<$Y>,
                ) {
                    // Read by the launch contract only.
                    let _ = act_cols;
                    let o = Operands {
                        q6,
                        s8,
                        d8,
                        cols,
                        tiles,
                        n_tiles,
                        rows: rows as usize,
                        n_sb: n_sb as usize,
                        half_it: half_it as usize,
                        n_slots: n_slots as usize,
                        slot_div,
                        grid: [
                            row_tiles as usize,
                            col_tiles as usize,
                            group as usize,
                            nts as usize,
                        ],
                    };
                    let sh = DynamicSharedArray::<u32, 16>::get();
                    // SAFETY: the launch contract, a block of WIDE_THREADS with DYN_BYTES of shared memory;
                    // the host guarantees the table was filled for this stack and slot count.
                    unsafe { wide_body::<$R, $Y>(w, o, &mut y, sh) }
                }
            )*
        }
    };
}

wide_entries! {
    gemm_q2k_wide, prepare_gemm_q2k_wide: Q2k, 84, f32;
    gemm_q3k_wide, prepare_gemm_q3k_wide: Q3k, 110, f32;
    gemm_q4k_wide, prepare_gemm_q4k_wide: Q4k, 144, f32;
    gemm_q5k_wide, prepare_gemm_q5k_wide: Q5k, 176, f32;
    gemm_q6k_wide, prepare_gemm_q6k_wide: Q6k, 210, f32;
    gemm_iq2xxs_wide, prepare_gemm_iq2xxs_wide: Iq2Xxs, 66, f32;
    gemm_iq2xs_wide, prepare_gemm_iq2xs_wide: Iq2Xs, 74, f32;
    gemm_iq2s_wide, prepare_gemm_iq2s_wide: Iq2S, 82, f32;
    gemm_iq1s_wide, prepare_gemm_iq1s_wide: Iq1S, 50, f32;
    gemm_iq1m_wide, prepare_gemm_iq1m_wide: Iq1M, 56, f32;
    gemm_q1_0_wide, prepare_gemm_q1_0_wide: Q1_0, 36, f32;
    gemm_iq3xxs_wide, prepare_gemm_iq3xxs_wide: Iq3Xxs, 98, f32;
    gemm_iq3s_wide, prepare_gemm_iq3s_wide: Iq3S, 110, f32;
    gemm_iq4xs_wide, prepare_gemm_iq4xs_wide: Iq4Xs, 136, f32;
    gemm_q3k_wide_bf16, prepare_gemm_q3k_wide_bf16: Q3k, 110, u16;
    gemm_q4k_wide_bf16, prepare_gemm_q4k_wide_bf16: Q4k, 144, u16;
    gemm_q5k_wide_bf16, prepare_gemm_q5k_wide_bf16: Q5k, 176, u16;
    gemm_q6k_wide_bf16, prepare_gemm_q6k_wide_bf16: Q6k, 210, u16;
    gemm_iq4xs_wide_bf16, prepare_gemm_iq4xs_wide_bf16: Iq4Xs, 136, u16;
}

/// N-tiles of eight columns a warp takes, 1..=8, for a launch of `row_tiles` slabs over `n_slots` slots on
/// `sms` SMs: the width whose waves cost least, a wave [`STEP_TILES`] plus the width.
///
/// A block's step costs its rows' decode and its copies whatever the width, about three n-tiles' worth by the
/// instruction counts of the i-quants' steps, and a wave not full costs a full one's time: 104 slabs over 512
/// slots on 170 SMs are two waves of 312 blocks at six n-tiles and two of 208 at eight.
fn warp_tiles(row_tiles: usize, n_slots: usize, sms: usize) -> usize {
    /// What a step costs beside its n-tiles, in n-tiles.
    const STEP_TILES: usize = 3;
    let cost = |nts: usize| {
        (row_tiles * n_slots.div_ceil(8 * WARPS_WIDE * nts)).div_ceil(sms.max(1))
            * (STEP_TILES + nts)
    };
    // Ties go to the wider tile, fewer blocks for the same time.
    (1..=GEMM_NT)
        .rev()
        .min_by_key(|&nts| cost(nts))
        .unwrap_or(GEMM_NT)
}

/// Tiles of `cols` columns one group of a grouped launch's blocks takes: `grouped.rs`'s raster groups
/// ([`raster_group`]), in this launch's tiles.
fn tile_group(bytes: usize, k: usize, cols: usize) -> usize {
    if bytes < RASTER_BYTES {
        1
    } else {
        (raster_group(bytes, k) * GEMM_BN / cols).max(1)
    }
}

/// The entries a one-expert table's launch takes. Every form gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseForm {
    /// The wide form, its tiles as wide as the card's waves ask ([`warp_tiles`]).
    Rule,
    /// The wide form at `n` n-tiles of eight columns a warp, 1..=8.
    Wide(usize),
    /// The tile entries a routed table takes.
    Tiles,
}

/// The wide entries, loaded into a context, and the card's SMs.
pub(super) struct WideKernels {
    module: wide_kernels::LoadedModule,
    sms: usize,
}

/// A wide launch's own shape, beside the checked [`GemmLaunch`].
struct WideLaunch {
    grid: u32,
    row_tiles: u32,
    col_tiles: u32,
    group: u32,
    nts: u32,
}

macro_rules! launch_wide {
    ($k:ident, $stream:ident, $g:ident, $a:ident, $l:ident, $prepare:ident, $entry:ident) => {{
        let prep = $k.module.$prepare(LaunchConfig1D::new(
            $l.grid,
            WIDE_THREADS_U32,
            DYN_BYTES_U32,
        ))?;
        $k.module.$entry(
            $stream,
            &prep,
            $a.w.buf(),
            &$a.act.q6,
            &$a.act.s8,
            &$a.act.d8,
            &$a.route.cols,
            &$a.route.tiles,
            &$a.route.n_tiles,
            $g.rows,
            $g.n_sb,
            $g.half_it,
            $g.act_cols,
            $g.n_slots,
            $g.slot_div,
            $l.row_tiles,
            $l.col_tiles,
            $l.group,
            $l.nts,
            $a.y,
        )?;
    }};
}

impl WideKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<WideKernels, GpuError> {
        const WHAT: &str = "WideKernels::load";
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the launchers
        // check its launch contract.
        let module = unsafe { crate::shared_module!(wide_kernels, ctx)? };
        let sms = usize::try_from(ctx.multiprocessor_count()?)
            .map_err(|_| GpuError::shape(WHAT, "an SM count past usize"))?;
        Ok(WideKernels { module, sms })
    }

    /// Whether the launch `g` over `words` words of weights is this form's: a one-expert table, whose slots
    /// are one run, over a stack whose bytes a 32-bit offset addresses.
    pub(super) fn takes(g: &GemmLaunch, words: usize) -> bool {
        g.n_experts == 1 && words <= (u32::MAX / 4) as usize
    }

    /// The shape of `g`'s launch of a `ty` stack, at the width `form` names; `groups` the tiles in groups
    /// ([`tile_group`]).
    fn shape(
        &self,
        what: &'static str,
        ty: GemmWeight,
        g: &GemmLaunch,
        (form, groups): (DenseForm, bool),
    ) -> Result<WideLaunch, GpuError> {
        let (rows, n_slots, n_sb) = (g.rows as usize, g.n_slots as usize, g.n_sb as usize);
        let row_tiles = rows.div_ceil(WIDE_ROWS);
        let nts = match form {
            DenseForm::Rule | DenseForm::Tiles => warp_tiles(row_tiles, n_slots, self.sms),
            DenseForm::Wide(n) if (1..=GEMM_NT).contains(&n) => n,
            DenseForm::Wide(n) => {
                return Err(GpuError::shape(
                    what,
                    format!("a wide tile is 1 to {GEMM_NT} n-tiles a warp, got {n}"),
                ));
            }
        };
        let cols = 8 * WARPS_WIDE * nts;
        let col_tiles = n_slots.div_ceil(cols);
        let group = if groups {
            tile_group(rows * n_sb * ty.block_bytes(), 256 * n_sb, cols)
        } else {
            1
        };
        Ok(WideLaunch {
            grid: launch_u32(what, "grid", row_tiles * col_tiles)?,
            row_tiles: launch_u32(what, "row_tiles", row_tiles)?,
            col_tiles: launch_u32(what, "col_tiles", col_tiles)?,
            group: launch_u32(what, "group", group)?,
            nts: launch_u32(what, "nts", nts)?,
        })
    }

    /// Enqueue `a`, checked as `g`, which [`WideKernels::takes`] took, in the form and with the groups of the
    /// handle.
    pub(super) fn enqueue(
        &self,
        stream: &CudaStream,
        what: &'static str,
        a: GemmArgs<'_>,
        g: &GemmLaunch,
        form: (DenseForm, bool),
    ) -> Result<(), GpuError> {
        let l = self.shape(what, a.ty, g, form)?;
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {
                launch_wide!(self, stream, g, a, l, $prepare, $entry)
            };
        }
        match a.ty {
            GemmWeight::Q2K => launch!(prepare_gemm_q2k_wide, gemm_q2k_wide),
            GemmWeight::Q3K => launch!(prepare_gemm_q3k_wide, gemm_q3k_wide),
            GemmWeight::Q4K => launch!(prepare_gemm_q4k_wide, gemm_q4k_wide),
            GemmWeight::Q5K => launch!(prepare_gemm_q5k_wide, gemm_q5k_wide),
            GemmWeight::Q6K => launch!(prepare_gemm_q6k_wide, gemm_q6k_wide),
            GemmWeight::Iq2Xxs => launch!(prepare_gemm_iq2xxs_wide, gemm_iq2xxs_wide),
            GemmWeight::Iq2Xs => launch!(prepare_gemm_iq2xs_wide, gemm_iq2xs_wide),
            GemmWeight::Iq2S => launch!(prepare_gemm_iq2s_wide, gemm_iq2s_wide),
            GemmWeight::Iq1S => launch!(prepare_gemm_iq1s_wide, gemm_iq1s_wide),
            GemmWeight::Iq1M => launch!(prepare_gemm_iq1m_wide, gemm_iq1m_wide),
            GemmWeight::Q1_0 => launch!(prepare_gemm_q1_0_wide, gemm_q1_0_wide),
            GemmWeight::Iq3Xxs => launch!(prepare_gemm_iq3xxs_wide, gemm_iq3xxs_wide),
            GemmWeight::Iq3S => launch!(prepare_gemm_iq3s_wide, gemm_iq3s_wide),
            GemmWeight::Iq4Xs => launch!(prepare_gemm_iq4xs_wide, gemm_iq4xs_wide),
        }
        Ok(())
    }

    /// [`WideKernels::enqueue`] into BF16 cells; a type with no BF16 store ([`GemmWeight::stores_bf16`]) is
    /// refused by name.
    pub(super) fn enqueue_bf16(
        &self,
        stream: &CudaStream,
        what: &'static str,
        a: GemmArgs<'_, u16>,
        g: &GemmLaunch,
        form: (DenseForm, bool),
    ) -> Result<(), GpuError> {
        let l = self.shape(what, a.ty, g, form)?;
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {
                launch_wide!(self, stream, g, a, l, $prepare, $entry)
            };
        }
        match a.ty {
            GemmWeight::Q3K => launch!(prepare_gemm_q3k_wide_bf16, gemm_q3k_wide_bf16),
            GemmWeight::Q4K => launch!(prepare_gemm_q4k_wide_bf16, gemm_q4k_wide_bf16),
            GemmWeight::Q5K => launch!(prepare_gemm_q5k_wide_bf16, gemm_q5k_wide_bf16),
            GemmWeight::Q6K => launch!(prepare_gemm_q6k_wide_bf16, gemm_q6k_wide_bf16),
            GemmWeight::Iq4Xs => launch!(prepare_gemm_iq4xs_wide_bf16, gemm_iq4xs_wide_bf16),
            GemmWeight::Q2K
            | GemmWeight::Iq2Xxs
            | GemmWeight::Iq2Xs
            | GemmWeight::Iq2S
            | GemmWeight::Iq1S
            | GemmWeight::Iq1M
            | GemmWeight::Q1_0
            | GemmWeight::Iq3Xxs
            | GemmWeight::Iq3S => {
                return Err(GpuError::shape(
                    what,
                    format!("{:?} has no BF16 store; a dense site's K-quant does", a.ty),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_is_as_wide_as_the_cards_waves_ask() {
        // Slabs of 64 rows on 170 SMs, 512 slots.
        let nts = |rows: usize| warp_tiles(rows.div_ceil(WIDE_ROWS), 512, 170);
        assert_eq!(nts(19_968), 8); // 624 blocks, four waves; at seven 936, six
        assert_eq!(nts(6_656), 6); // 312 blocks, two waves; at eight 208, two dearer ones
        assert_eq!(nts(4_096), 8); // 128 blocks, one wave; at seven 192, two
        assert_eq!(nts(256), 1); // 64 blocks: a matrix of few rows takes narrow tiles
        assert_eq!(warp_tiles(1, 1, 170), 1); // one column, one block at any width
    }

    #[test]
    fn a_group_holds_the_columns_a_raster_group_does() {
        assert_eq!(tile_group(RASTER_BYTES - 1, 2_048, 256), 1);
        let tiles = raster_group(RASTER_BYTES, 2_048);
        assert_eq!(tile_group(RASTER_BYTES, 2_048, 256) * 256, tiles * GEMM_BN);
        // Columns so long that a group is less than one wide tile.
        assert_eq!(tile_group(RASTER_BYTES, 1 << 20, 256), 1);
    }
}
