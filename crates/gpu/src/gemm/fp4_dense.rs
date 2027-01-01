//! The FP4 products of a one-expert table over a prompt unit's columns, in tiles of 128 weight rows and
//! [`COLS`] columns: 256, or 128 where 256 do not fit the registers.
//!
//! The routed tile (`nvfp4mma.rs`) is 64 columns wide, two blocks an SM, because a route tile is. Every
//! block copies its 128 weight rows from L2, so it reads 13.8 KB for 1.05 M products, and its 4-byte scale
//! copies take 32-byte sectors beside them. A dense unit has no route to follow: here one block of 512
//! threads holds four times the columns over the same weight rows, and a scale copy brings a row's 16
//! bytes, the scales of two steps.
//!
//! One step is 128 values of K. Every thread copies its pieces of the step after the next (`cp.async`), waits
//! for its own copies of this one, meets the block at a barrier, and multiplies: a warp holds 32 rows by 64
//! columns, two row fragments by eight column fragments, a chain of [`HALVES`] MMAs a step each. The MMA
//! takes a column fragment's scale from one lane of each quad and a row fragment's from two
//! ([`mma_of`]), so a lane loads one word for the scales of four column fragments, or of both row fragments.
//!
//! Numeric contract: the bits of the routed entries. A cell is the same chain of the same MMA over the same
//! 64-value blocks in the same K order, scaled by the same rule, and the fused entry's SwiGLU, its Q8 codes
//! and its FP4 planes are the routed one's functions of those cells.
//!
//! The tile's extent and its split among warps follow NVIDIA CUTLASS's block-scaled Blackwell GEMM
//! (BSD-3-Clause, `sm120_blockscaled_mma_tma.hpp`), read for its design: 128 by 128 by 256 in two stages, 32
//! by 64 cells a warp. This tile differs in its width, in its three stages and in loading by `cp.async`.

use super::f32tile::ProductCell;
use super::nvfp4mma::{
    Act, FRAME_NONE, FRAME_REFUSED, GateUpFrames, HALVES, PAIR_PITCH, PAIR_ROWS, ROW_W, arrive,
    b_pair, chunk, column_scale, fp4_sub, lift_column, scale_byte,
};
use super::{GemmAct32, ProductOut};
use crate::GpuError;
use crate::mxfp4_sel::Nvfp4Stack;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::wmma::ldmatrix_x4_shared_u32;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread,
    warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Weight rows of a block. A fused gate and up block holds [`PAIR_ROWS`] rows of each.
const ROWS: usize = 128;
/// The two widths of a block, two threads a column and one block an SM: 512 threads of 128 registers each, the SM's
/// 65,536 shared out, or 256 threads of 255.
const WIDE: usize = 256;
const NARROW: usize = 128;
/// The width the launchers take: [`WIDE`] while ptxas holds the K walk of each of its three entries in 128 registers,
/// else [`NARROW`]: a walk that wants a 129th register keeps its sums in local memory. The fused entry stores four
/// registers before its walk and reads them after it (the pins of `gate-ptx-spill`).
const COLS: usize = WIDE;
/// Code stages. A step's copies land two steps ahead.
const STAGES: usize = 3;
/// Steps a scale copy serves: a line's 16 bytes are the scales of 256 values.
const SCALE_STEPS: usize = 2;
/// u32 words of a line's scales in a scale stage.
const SCALE_W: usize = SCALE_STEPS * HALVES;
/// Scale stages: the one the warps read and the one being copied in. A stage is refilled at the first step
/// after the two that read it.
const SCALE_STAGES: usize = 2;
/// Values of K one step holds, and one scale copy.
const STEP_VALUES: usize = 64 * HALVES;
const SCALE_VALUES: usize = STEP_VALUES * SCALE_STEPS;
/// Rows and columns of one warp's cells, its fragments of each, and its accumulators a lane.
const WARP_ROWS: usize = 32;
const WARP_COLS: usize = 64;
const ROW_FRAGS: usize = WARP_ROWS / 16;
const COL_FRAGS: usize = WARP_COLS / 8;
const CELLS: usize = ROW_FRAGS * COL_FRAGS * 4;

/// A block of `C` columns: its threads and its shared words.
struct Block<const C: usize>;

impl<const C: usize> Block<C> {
    const THREADS: usize = 2 * C;
    /// Shared-memory lines of a stage: the weight rows, then the columns.
    const LINES: usize = ROWS + C;
    /// The weight lines a thread copies a piece of every step, [`Block::NEXT`] apart.
    const ROW_LINES: usize = ROWS / Self::NEXT;
    /// Lines the threads' pieces cover, four threads a line: the way from a thread's line to its next.
    const NEXT: usize = Self::THREADS / 4;
    /// u32 words of a code stage and of a scale stage.
    const STAGE: usize = Self::LINES * ROW_W;
    const SCALE_STAGE: usize = Self::LINES * SCALE_W;
    /// Where the scale stages start in the block's shared words, then the columns' input scales.
    const SCALES_AT: usize = STAGES * Self::STAGE;
    const INPUT_AT: usize = Self::SCALES_AT + SCALE_STAGES * Self::SCALE_STAGE;
    /// The block's shared memory. `#[launch_contract(dynamic_shared = ..)]` takes a literal: the entries spell it.
    const BYTES: usize = 4 * (Self::INPUT_AT + C);

    /// What the bodies take of a width.
    const fn check() {
        assert!(Self::BYTES <= 101_376);
        assert!(Self::THREADS / 32 == (ROWS / WARP_ROWS) * (C / WARP_COLS));
        // The threads' pieces are the weight rows' in one or two lines each and the columns' in two, and a line's
        // scales have a thread.
        assert!(Self::ROW_LINES * Self::NEXT == ROWS && Self::ROW_LINES <= 2);
        assert!(2 * Self::NEXT == C && Self::LINES <= Self::THREADS);
        // A piece's word is the same in each of a thread's lines (`chunk` goes by the line's lowest three bits).
        assert!(Self::NEXT.is_multiple_of(8) && ROWS.is_multiple_of(8));
        // The fused entry's SwiGLU tile stands in the code stages the walk has left; the last block's flag is the
        // first scale word.
        assert!(C * PAIR_PITCH <= Self::SCALES_AT);
    }
}

const _: () = {
    Block::<WIDE>::check();
    Block::<NARROW>::check();
    assert!(COLS == WIDE || COLS == NARROW);
    // The scale stage of a step's copies is the one the last two steps read.
    assert!(STAGES - 1 == SCALE_STEPS && PAIR_ROWS * 2 == ROWS);
};

/// The piece of a line a thread copies every step: its line among [`Block::NEXT`], its 16-byte piece of the
/// step's 64 bytes, and the piece's first word in those lines' stage words. The same piece of the weight rows
/// and of the columns [`Block::NEXT`] lines on.
#[inline(always)]
const fn piece(tid: usize) -> (usize, usize, usize) {
    let (line, q) = (tid / 4, tid % 4);
    (line, q, chunk(line, q))
}

/// Which stack weight line `line` of a block reads, and which of that stack's rows from the block's first: a
/// product block's 128 rows in order, or a fused block's 64 gate rows and 64 up rows, 16 of the gate and the
/// same 16 of the up a warp.
#[inline(always)]
const fn weight_line<const PAIR: bool>(line: usize) -> (usize, usize) {
    if PAIR {
        ((line / 16) % 2, 16 * (line / WARP_ROWS) + line % 16)
    } else {
        (0, line)
    }
}

/// The line, from its warp's first (row fragments') or its column quad's first, whose scale word lane `lane`
/// loads: line `g` of fragment `t`'s eight, so that a quad's lanes hold the words [`mma_of`] selects.
#[inline(always)]
const fn scale_line(lane: usize) -> usize {
    8 * (lane & 3) + lane / 4
}

/// The cell of a warp's lane at accumulator `4 (COL_FRAGS m + n) + j`: its weight line from the warp's first
/// and its column from the warp's first.
#[inline(always)]
const fn cell(lane: usize, m: usize, n: usize, j: usize) -> (usize, usize) {
    let (g, t) = (lane / 4, lane & 3);
    (16 * m + g + 8 * (j / 2), 8 * n + 2 * t + j % 2)
}

/// Whether a dense launch runs in tiles of `width` columns on a card of `sms` multiprocessors: `lines` weight
/// rows (a fused gate and up counts both) over `cols` columns of `k` values. Below more route tiles than
/// multiprocessors a 64-column block has one to itself, and a block of more products is the longer one.
const fn fits(width: usize, (lines, k, cols): (usize, usize, usize), sms: usize) -> bool {
    lines.is_multiple_of(ROWS)
        && k.is_multiple_of(SCALE_VALUES)
        && lines > 0
        && k > 0
        && cols > width / 2
        && (lines / ROWS) * cols.div_ceil(64) > sms
}

// The fragments the selectors of [`mma_of`] tell apart.
const _: () = assert!(ROW_FRAGS == 2 && COL_FRAGS.is_multiple_of(4));

/// The FP4 MMA of `nvfp4mma.rs` (`mma`) with its scales from chosen lanes: the row fragment's from lanes
/// `2M` and `2M + 1` of each quad, the column fragment's from lane `N` (PTX ISA, "Block Scaling for
/// mma.sync": `thread-id-a`, `thread-id-b`).
macro_rules! selected_mma {
    ($($m:pat, $n:pat => $template:literal),+ $(,)?) => {
        /// `c + a · b` of one fragment, `a` under row fragment `m`'s scales and `b` under column fragment
        /// `n`'s (`m < 2`, `n < 4`, both constants once the caller's loops are unrolled).
        ///
        /// # Safety
        /// Every lane of the warp calls it with one `m` and one `n`; `sa` and `sb` are the words
        /// [`scale_line`] names.
        #[inline(always)]
        unsafe fn mma_of(
            (m, n): (usize, usize),
            c: [f32; 4],
            a: [u32; 4],
            b: [u32; 2],
            (sa, sb): (u32, u32),
        ) -> [f32; 4] {
            let (d0, d1, d2, d3): (f32, f32, f32, f32);
            match (m, n) {
                $(
                    ($m, $n) => {
                        // SAFETY: a register-only instruction every lane of the warp executes (this fn's
                        // contract).
                        unsafe {
                            ptx_asm!(
                                $template,
                                out("=f") d0, out("=f") d1, out("=f") d2, out("=f") d3,
                                in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3],
                                in("r") b[0], in("r") b[1],
                                in("f") c[0], in("f") c[1], in("f") c[2], in("f") c[3],
                                in("r") sa, in("r") sb,
                            );
                        }
                    }
                )+
            }
            [d0, d1, d2, d3]
        }
    };
}
selected_mma!(
    0, 0 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,0}, %15, {0,0};",
    0, 1 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,0}, %15, {0,1};",
    0, 2 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,0}, %15, {0,2};",
    0, 3 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,0}, %15, {0,3};",
    1, 0 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,1}, %15, {0,0};",
    1, 1 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,1}, %15, {0,1};",
    1, 2 => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,1}, %15, {0,2};",
    _, _ => "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,1}, %15, {0,3};",
);

/// What one thread copies each step, and where it lands.
#[derive(Clone, Copy)]
struct Copies {
    /// The first words of its piece of each of its [`Block::ROW_LINES`] weight rows, null past them, and of its
    /// column of each half of the block.
    rows: [*const u32; 2],
    columns: [*const u32; 2],
    /// Whether the columns of each half are copied: a tile past its live warps' columns leaves them.
    live: [bool; 2],
    /// The first scale words of its line, null past the block's lines.
    scales: *const u32,
    /// Its piece's word in its first line of a stage, and its line's in a scale stage.
    at: usize,
    line_at: usize,
}

impl Copies {
    /// Commits one group: this thread's copies of step `s`, nothing past the walk's `steps`.
    ///
    /// # Safety
    /// `base` is the block's shared words; no thread reads step `s`'s code stage `stage` or its scale stage
    /// until the barrier after the wait that completes the group.
    #[inline(always)]
    unsafe fn step<const C: usize>(self, base: *mut u32, s: usize, stage: usize, steps: usize) {
        if s < steps {
            // SAFETY: stage < STAGES, and the piece's four words are inside the stage's weight lines.
            let to = unsafe { base.add(stage * Block::<C>::STAGE + self.at) };
            for i in 0..2 {
                ::cuda_device::thread::__unroll_config::<0>();
                if i < Block::<C>::ROW_LINES {
                    // SAFETY: step s < steps of this thread's row i, an aligned piece inside the plane; the
                    // destination is this thread's own, i lines of its own on.
                    unsafe {
                        cp_async_cg_16(
                            to.add(i * Block::<C>::NEXT * ROW_W),
                            self.rows[i].add(s * ROW_W),
                        );
                    }
                }
            }
            for i in 0..2 {
                ::cuda_device::thread::__unroll_config::<0>();
                if self.live[i] {
                    // SAFETY: the same piece of a live column, ROWS lines and i halves of the columns on.
                    unsafe {
                        cp_async_cg_16(
                            to.add((ROWS + i * Block::<C>::NEXT) * ROW_W),
                            self.columns[i].add(s * ROW_W),
                        );
                    }
                }
            }
            if s.is_multiple_of(SCALE_STEPS) && !self.scales.is_null() {
                let ring = s / SCALE_STEPS % SCALE_STAGES;
                // SAFETY: the line's scales of steps s and s + 1 are in the plane (K is whole scale
                // copies); the destination is this line's four words of its scale stage.
                unsafe {
                    cp_async_cg_16(
                        base.add(
                            Block::<C>::SCALES_AT + ring * Block::<C>::SCALE_STAGE + self.line_at,
                        ),
                        self.scales.add(s * HALVES),
                    );
                }
            }
        }
        // SAFETY: closes this thread's own copies of the step.
        unsafe { cp_async_commit_group() };
    }
}

/// A dense launch's sizes in a block: rows of a stack a block takes, live columns, steps of K.
#[derive(Clone, Copy)]
struct Tile {
    /// The block's first row in its stacks, its first column, and its live columns.
    row0: usize,
    col0: usize,
    live: usize,
    steps: usize,
}

/// The K walk: the warp's cells of `w · a`, unscaled, into `acc` ([`cell`]).
///
/// # Safety
/// The converged threads of a [`Block`] of `C` columns with its [`Block::BYTES`] of dynamic shared memory at
/// `base`, 16-byte aligned. Weight line `l` of the block is row `row0 + weight_line::<PAIR>(l).1` of stack
/// `w[weight_line::<PAIR>(l).0]`, inside its planes; so are columns `col0 .. col0 + live` of `a`,
/// `1 <= live <= C`. `steps` is even, the planes are 16-byte aligned.
#[inline(always)]
#[expect(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn walk<const PAIR: bool, const C: usize>(
    base: *mut u32,
    w: [(&[u32], &[u32]); 2],
    (aq, ae): (&[u32], &[u32]),
    t: Tile,
    acc: &mut [f32; CELLS],
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let (wr, wc) = (tid / 32 % 4, tid / 32 / 4);
    let (line, q, at) = piece(tid);
    let row_words = t.steps * ROW_W;
    // A column past the last live one is its copy, which no store reads.
    let column = |c: usize| t.col0 + c.min(t.live - 1);
    let warps_cols = t.live.next_multiple_of(WARP_COLS);
    // A weight line's stack and its row in it. A choice of the two, not an index, which would put `w` in memory.
    let weight = |line: usize| {
        let (stack, row) = weight_line::<PAIR>(line);
        (if stack == 0 { w[0] } else { w[1] }, t.row0 + row)
    };
    let scales = if tid < ROWS {
        let ((_, e), row) = weight(tid);
        // SAFETY: a row of the block, its first scale word (this fn's contract).
        unsafe { e.as_ptr().add(row * t.steps * HALVES) }
    } else if tid < Block::<C>::LINES && tid - ROWS < warps_cols {
        // SAFETY: a live column's first scale word.
        unsafe { ae.as_ptr().add(column(tid - ROWS) * t.steps * HALVES) }
    } else {
        core::ptr::null()
    };
    let piece_of = |line: usize| {
        if line < ROWS {
            let ((codes, _), row) = weight(line);
            // SAFETY: piece q of the first step of a row of the block.
            unsafe { codes.as_ptr().add(row * row_words + 4 * q) }
        } else {
            core::ptr::null()
        }
    };
    // SAFETY: piece q of the first step of a live column.
    let column_of = |c: usize| unsafe { aq.as_ptr().add(column(c) * row_words + 4 * q) };
    let next = Block::<C>::NEXT;
    let copies = Copies {
        rows: [piece_of(line), piece_of(next + line)],
        columns: [column_of(line), column_of(next + line)],
        live: [line < warps_cols, next + line < warps_cols],
        scales,
        at,
        line_at: SCALE_W * tid,
    };
    // SAFETY: no thread reads a stage before the first barrier.
    unsafe {
        copies.step::<C>(base, 0, 0, t.steps);
        copies.step::<C>(base, 1, 1, t.steps);
    }
    let (mut stage, mut fill) = (0, 2);
    let mut s = 0;
    while s < t.steps {
        // SAFETY: the newest group is step s + 1's, so this completes this thread's copies of step s.
        unsafe { cp_async_wait_group(1) };
        // Publishes step s, and tells that every thread is done with step s - 1.
        thread::sync_threads();
        // SAFETY: the barrier left step s - 1's code stage and, at an even step, step s - 1's scale stage
        // without a reader.
        unsafe { copies.step::<C>(base, s + 2, fill, t.steps) };
        if wc * WARP_COLS < t.live {
            // SAFETY: stage < STAGES.
            let codes = unsafe { base.add(stage * Block::<C>::STAGE) };
            let ring = s / SCALE_STEPS % SCALE_STAGES;
            // SAFETY: ring < SCALE_STAGES; this lane's row word of the step's first half, then its column
            // quads' 32 lines apart.
            let row_scale = unsafe {
                base.add(
                    Block::<C>::SCALES_AT
                        + ring * Block::<C>::SCALE_STAGE
                        + SCALE_W * (WARP_ROWS * wr + scale_line(lane))
                        + HALVES * (s % SCALE_STEPS),
                )
            };
            // SAFETY: the same half's word of the lane's line of the warp's first column quad.
            let col_scale = unsafe {
                row_scale.add(SCALE_W * (ROWS + WARP_COLS * wc) - SCALE_W * WARP_ROWS * wr)
            };
            for h in 0..HALVES {
                ::cuda_device::thread::__unroll_config::<0>();
                let mut a = [[0u32; 4]; ROW_FRAGS];
                for m in 0..ROW_FRAGS {
                    ::cuda_device::thread::__unroll_config::<0>();
                    let from = chunk(WARP_ROWS * wr + 16 * m + (lane & 15), 2 * h + (lane >> 4));
                    // SAFETY: the whole warp loads; its four sets of eight aligned lines are fragment m's
                    // rows in the published stage.
                    a[m] = unsafe {
                        ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                            codes.add(from).cast_const().cast::<u8>(),
                        ))
                    };
                }
                // SAFETY: a published scale word of the half.
                let sa = unsafe { *row_scale.add(h) };
                for quad in 0..COL_FRAGS / 4 {
                    ::cuda_device::thread::__unroll_config::<0>();
                    // SAFETY: a published scale word of the half, a column of the quad's 32.
                    let sb = unsafe { *col_scale.add(SCALE_W * 32 * quad + h) };
                    let mut b = [[0u32; 2]; 4];
                    for p in 0..2 {
                        ::cuda_device::thread::__unroll_config::<0>();
                        let n = COL_FRAGS * wc + 4 * quad + 2 * p;
                        // SAFETY: the whole warp loads fragments n and n + 1 of the stage's columns.
                        [b[2 * p], b[2 * p + 1]] =
                            unsafe { b_pair(codes.add(ROWS * ROW_W), n, h, lane) };
                    }
                    for i in 0..4 {
                        ::cuda_device::thread::__unroll_config::<0>();
                        for m in 0..ROW_FRAGS {
                            ::cuda_device::thread::__unroll_config::<0>();
                            let c = 4 * (COL_FRAGS * m + 4 * quad + i);
                            // SAFETY: every lane of the warp; sa and sb are scale_line's words.
                            let d = unsafe {
                                mma_of(
                                    (m, i),
                                    [acc[c], acc[c + 1], acc[c + 2], acc[c + 3]],
                                    a[m],
                                    b[i],
                                    (sa, sb),
                                )
                            };
                            acc[c] = d[0];
                            acc[c + 1] = d[1];
                            acc[c + 2] = d[2];
                            acc[c + 3] = d[3];
                        }
                    }
                }
            }
        }
        stage = if stage + 1 == STAGES { 0 } else { stage + 1 };
        fill = if fill + 1 == STAGES { 0 } else { fill + 1 };
        s += 1;
    }
}

/// A cell of the chain `sum` under its expert's and its column's scale: the routed entries' rule.
#[inline(always)]
fn scaled(sum: f32, weight: f32, input: f32) -> f32 {
    super::grouped::scaled_sum([f64::from(sum), 0.0], [weight, 0.0], input, 0.0) as f32
}

/// The block's place: its row tile and column tile, a row tile's blocks side by side, so the weight rows one
/// of them brings into L2 serve the rest.
#[inline(always)]
fn place(col_tiles: u32) -> (usize, usize) {
    let block = thread::blockIdx_x();
    ((block / col_tiles) as usize, (block % col_tiles) as usize)
}

/// Puts the tile's input scales in the block's shared words, a thread a column.
///
/// # Safety
/// `base` is the block's shared words, whose last `C` no thread reads before the walk's first barrier;
/// `ag` holds columns `col0 .. col0 + live`.
#[inline(always)]
unsafe fn put_inputs<const C: usize>(base: *mut u32, ag: &[f32], t: Tile) {
    let tid = thread::threadIdx_x() as usize;
    if tid < t.live {
        // SAFETY: tid < live <= C, this thread's own word.
        unsafe { *base.add(Block::<C>::INPUT_AT + tid) = ag[t.col0 + tid].to_bits() };
    }
}

/// The product entries' block: the walk and its cells' stores, `y[column · rows + row]`.
///
/// # Safety
/// The entries' launch contract.
#[inline(always)]
unsafe fn product<Y: ProductCell, const C: usize>(
    (wq, we, ws): (&[u32], &[u32], &[f32]),
    (aq, ae, ag): (&[u32], &[u32], &[f32]),
    (rows, steps, n, col_tiles): (u32, u32, u32, u32),
    y: &mut DisjointSlice<Y>,
) {
    let base = DynamicSharedArray::<u32, 16>::get();
    let (rt, ct) = place(col_tiles);
    let (rows, n) = (rows as usize, n as usize);
    let t = Tile {
        row0: rt * ROWS,
        col0: ct * C,
        live: (n - ct * C).min(C),
        steps: steps as usize,
    };
    let mut acc = [0.0f32; CELLS];
    // SAFETY: the launch contract: whole row tiles, live columns, whole scale copies of K.
    unsafe {
        put_inputs::<C>(base, ag, t);
        walk::<false, C>(base, [(wq, we); 2], (aq, ae), t, &mut acc);
    }
    let (wi, lane) = (
        thread::threadIdx_x() as usize / 32,
        warp::lane_id() as usize,
    );
    let (wr, wc) = (wi % 4, wi / 4);
    let weight = ws[0];
    for nf in 0..COL_FRAGS {
        ::cuda_device::thread::__unroll_config::<0>();
        for side in 0..2 {
            ::cuda_device::thread::__unroll_config::<0>();
            let c = WARP_COLS * wc + cell(lane, 0, nf, side).1;
            if c >= t.live {
                continue;
            }
            // SAFETY: a live column's word, published by the walk's barriers.
            let input = f32::from_bits(unsafe { *base.add(Block::<C>::INPUT_AT + c) });
            for m in 0..ROW_FRAGS {
                ::cuda_device::thread::__unroll_config::<0>();
                for half in 0..2 {
                    ::cuda_device::thread::__unroll_config::<0>();
                    let j = side + 2 * half;
                    let row = t.row0 + WARP_ROWS * wr + cell(lane, m, nf, j).0;
                    let v = scaled(acc[4 * (COL_FRAGS * m + nf) + j], weight, input);
                    // SAFETY: one lane of the launch owns this row of this live column.
                    unsafe {
                        *y.get_unchecked_mut((t.col0 + c) * rows + row) = Y::of(v);
                    }
                }
            }
        }
    }
}

/// The fused entries' block: the walk over 64 rows of the gate and the same 64 of the up, their SwiGLU, its Q8
/// blocks and their FP4 into the planes `q`, `e` and `scale`.
///
/// # Safety
/// The entries' launch contract.
#[inline(always)]
unsafe fn fused<const C: usize>(
    [(gq, ge, gw), (uq, ue, uw)]: [(&[u32], &[u32], &[f32]); 2],
    (aq, ae, ag): (&[u32], &[u32], &[f32]),
    (rows, steps, n, col_tiles): (u32, u32, u32, u32),
    (q, e, scale): (
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<f32>,
    ),
    (frames, arrivals): (&mut DisjointSlice<i32>, &mut DisjointSlice<u32>),
    fault: crate::fault::FaultSink,
) {
    let base = DynamicSharedArray::<u32, 16>::get();
    let (rt, ct) = place(col_tiles);
    let (rows, n) = (rows as usize, n as usize);
    let t = Tile {
        row0: rt * PAIR_ROWS,
        col0: ct * C,
        live: (n - ct * C).min(C),
        steps: steps as usize,
    };
    let mut acc = [0.0f32; CELLS];
    // SAFETY: the launch contract: whole row tiles of both stacks, live columns, whole scale copies of K.
    unsafe {
        put_inputs::<C>(base, ag, t);
        walk::<true, C>(base, [(gq, ge), (uq, ue)], (aq, ae), t, &mut acc);
    }
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let wi = tid / 32;
    let (wr, wc) = (wi % 4, wi / 4);
    // The SwiGLU tile takes the code stages once every warp has left them.
    thread::sync_threads();
    let vp = base.cast::<f32>();
    let (gate_scale, up_scale) = (gw[0], uw[0]);
    for nf in 0..COL_FRAGS {
        ::cuda_device::thread::__unroll_config::<0>();
        for side in 0..2 {
            ::cuda_device::thread::__unroll_config::<0>();
            let c = WARP_COLS * wc + cell(lane, 0, nf, side).1;
            if c >= t.live {
                continue;
            }
            // SAFETY: a live column's word, published by the walk's barriers; the tile below ends
            // before it.
            let input = f32::from_bits(unsafe { *base.add(Block::<C>::INPUT_AT + c) });
            for half in 0..2 {
                ::cuda_device::thread::__unroll_config::<0>();
                let j = side + 2 * half;
                let gv = scaled(acc[4 * nf + j], gate_scale, input);
                let uv = scaled(acc[4 * (COL_FRAGS + nf) + j], up_scale, input);
                let v = if gv.is_finite() && uv.is_finite() {
                    crate::elem::silu_mul(gv, uv)
                } else {
                    f32::NAN
                };
                let row = 16 * wr + cell(lane, 0, nf, j).0;
                // SAFETY: this lane owns row `row < PAIR_ROWS` of column c of the tile.
                unsafe { *vp.add(c * PAIR_PITCH + row) = v };
            }
        }
    }
    thread::sync_threads();
    // Each octet quantizes one 32-value block of a column, two a column; its codes and its scale take the
    // first nine words of the block's own values, which the octet has read.
    let i = lane & 7;
    let mut item = 4 * wi + (lane >> 3);
    while item < 2 * C {
        let (c, blk) = (item / 2, item % 2);
        let at = c * PAIR_PITCH + 32 * blk;
        let v = if c < t.live {
            // SAFETY: the barrier published this live column's aligned quad.
            unsafe { (*vp.add(at + 4 * i).cast::<F32x4>()).0 }
        } else {
            [0.0; 4]
        };
        let (word, _, dv, refused) = super::act32::quant32_lane(v, lane);
        if c < t.live {
            // SAFETY: word i of the block, one lane each, after the octet's exchange, so after every one
            // of its loads.
            unsafe { *base.add(at + i) = word };
            if i == 0 {
                // SAFETY: the block's ninth word, the octet's first lane's.
                unsafe { *base.add(at + 8) = dv.to_bits() };
                if refused {
                    fault.raise(crate::FaultSite::QuantColumn);
                }
            }
        }
        item += Block::<C>::THREADS / 8;
    }
    thread::sync_threads();
    // Thread (c, sb) packs sub-block sb of column c's step; a column's quad of lanes takes the step's
    // frame, the largest exponent of its sub-blocks.
    let sb = tid % 4;
    let n_steps = rows / PAIR_ROWS;
    for pass in 0..C / Block::<C>::NEXT {
        ::cuda_device::thread::__unroll_config::<0>();
        let c = tid / 4 + pass * Block::<C>::NEXT;
        let (codes, sub, m) = if c < t.live {
            let at = c * PAIR_PITCH + 32 * (sb / 2);
            // SAFETY: the barrier published the live column's block scale.
            let dv = f32::from_bits(unsafe { *base.add(at + 8) });
            if dv.is_nan() {
                ([0; 2], FRAME_REFUSED, 0)
            } else {
                // SAFETY: the barrier published these four aligned code words of column c.
                let words = unsafe { (*base.add(at + 4 * (sb % 2)).cast::<U32x4>()).0 };
                fp4_sub(words, dv)
            }
        } else {
            ([0; 2], FRAME_NONE, 0)
        };
        let mut frame = sub;
        frame = frame.max(warp::shuffle_xor(frame as u32, 1) as i32);
        frame = frame.max(warp::shuffle_xor(frame as u32, 2) as i32);
        let mut word = scale_byte(sub, m, frame) << (8 * sb);
        word |= warp::shuffle_xor(word, 1);
        word |= warp::shuffle_xor(word, 2);
        if c < t.live {
            let column = t.col0 + c;
            let at = column * rows / 8 + 2 * (4 * rt + sb);
            // SAFETY: the two code words of sub-block 4 rt + sb < rows / 16 of this live column, this
            // thread's.
            unsafe {
                *q.get_unchecked_mut(at) = codes[0];
                *q.get_unchecked_mut(at + 1) = codes[1];
            }
            if sb == 0 {
                // SAFETY: step rt < n_steps of this live column, the quad's first thread's.
                unsafe {
                    *e.get_unchecked_mut(column * n_steps + rt) = word;
                    *frames.get_unchecked_mut(column * n_steps + rt) = frame;
                }
            }
        }
    }
    // The column tile's last block to store moves every step into its column's frame.
    thread::sync_threads();
    if tid == 0 {
        cuda_device::fence::threadfence();
        // SAFETY: ct < col_tiles, one word a column tile; only the tile's blocks arrive at it, and its
        // last one returns it to 0 after every block arrived.
        let last = unsafe { arrive(arrivals.as_mut_ptr().add(ct)) } as usize + 1 == n_steps;
        if last {
            // SAFETY: the same word, which no block of this launch reads again.
            unsafe { *arrivals.get_unchecked_mut(ct) = 0 };
        }
        // SAFETY: the first scale word, which the walk no longer reads.
        unsafe { *base.add(Block::<C>::SCALES_AT) = u32::from(last) };
    }
    thread::sync_threads();
    // SAFETY: the flag the barrier published.
    if unsafe { *base.add(Block::<C>::SCALES_AT) } == 0 {
        return;
    }
    for pass in 0..C / Block::<C>::NEXT {
        ::cuda_device::thread::__unroll_config::<0>();
        let c = tid / 4 + pass * Block::<C>::NEXT;
        // A quad past the live columns lifts no step: it is there for the warp's shuffles.
        let (at, quads) = if c < t.live {
            ((t.col0 + c) * n_steps, n_steps / 4)
        } else {
            (0, 0)
        };
        // SAFETY: the live column's n_steps frames and scale words, stored before every block's arrival,
        // n_steps a multiple of four; this column's quad of lanes alone touches them now, each lane its
        // own quads.
        let top = unsafe {
            lift_column(
                (frames.as_mut_ptr().add(at).cast(), e.as_mut_ptr().add(at)),
                (sb, quads),
            )
        };
        if sb == 0 && c < t.live {
            // SAFETY: the live column's own word, its quad's first lane's.
            unsafe { *scale.get_unchecked_mut(t.col0 + c) = column_scale(top) };
        }
    }
}

/// The three entries of a block width: its columns, threads and shared bytes as the attributes' literals.
macro_rules! dense_entries {
    ($($cols:tt, $threads:tt, $bytes:tt: $product:ident, $product_bf16:ident, $gate_up:ident;)*) => {
        $(const _: () = assert!(Block::<$cols>::THREADS == $threads && Block::<$cols>::BYTES == $bytes);)*

        #[expect(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod dense {
            use super::*;

            $(
                /// `y[column · rows + row]` of `n` columns, the bits of `gemm_nvfp4_mma` over the dense table of
                /// `n` slots.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds($threads, 1)]
                #[launch_contract(
                    domain = 1,
                    block = ($threads, 1, 1),
                    dynamic_shared = $bytes,
                    requires = (
                        n >= 1,
                        $cols * col_tiles >= n,
                        wq.len() >= rows * steps * 16,
                        we.len() >= rows * steps * 2,
                        ws.len() >= 1,
                        aq.len() >= n * steps * 16,
                        ae.len() >= n * steps * 2,
                        ag.len() >= n,
                        y.len() >= n * rows
                    )
                )]
                pub fn $product(
                    wq: &[u32],
                    we: &[u32],
                    ws: &[f32],
                    aq: &[u32],
                    ae: &[u32],
                    ag: &[f32],
                    rows: u32,
                    steps: u32,
                    n: u32,
                    col_tiles: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    let sizes = (rows, steps, n, col_tiles);
                    // SAFETY: the launch contract; the launcher takes whole row tiles and whole scale copies.
                    unsafe { product::<f32, $cols>((wq, we, ws), (aq, ae, ag), sizes, &mut y) }
                }

                /// The products as BF16, each value its F32 one rounded to nearest even.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds($threads, 1)]
                #[launch_contract(
                    domain = 1,
                    block = ($threads, 1, 1),
                    dynamic_shared = $bytes,
                    requires = (
                        n >= 1,
                        $cols * col_tiles >= n,
                        wq.len() >= rows * steps * 16,
                        we.len() >= rows * steps * 2,
                        ws.len() >= 1,
                        aq.len() >= n * steps * 16,
                        ae.len() >= n * steps * 2,
                        ag.len() >= n,
                        y.len() >= n * rows
                    )
                )]
                pub fn $product_bf16(
                    wq: &[u32],
                    we: &[u32],
                    ws: &[f32],
                    aq: &[u32],
                    ae: &[u32],
                    ag: &[f32],
                    rows: u32,
                    steps: u32,
                    n: u32,
                    col_tiles: u32,
                    mut y: DisjointSlice<u16>,
                ) {
                    let sizes = (rows, steps, n, col_tiles);
                    // SAFETY: the launch contract; the launcher takes whole row tiles and whole scale copies.
                    unsafe { product::<u16, $cols>((wq, we, ws), (aq, ae, ag), sizes, &mut y) }
                }

                /// `gate_up_nvfp4_mma_dense` in this file's tiles ([`fused`]), bit for bit, over `n` columns.
                /// `row_tiles` (`rows / 64`) divides 4; `arrivals` holds a word a column tile.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds($threads, 1)]
                #[launch_contract(
                    domain = 1,
                    block = ($threads, 1, 1),
                    dynamic_shared = $bytes,
                    requires = (
                        n >= 1,
                        $cols * col_tiles >= n,
                        gq.len() >= rows * steps * 16,
                        ge.len() >= rows * steps * 2,
                        gw.len() >= 1,
                        uq.len() >= rows * steps * 16,
                        ue.len() >= rows * steps * 2,
                        uw.len() >= 1,
                        aq.len() >= n * steps * 16,
                        ae.len() >= n * steps * 2,
                        ag.len() >= n,
                        8 * q.len() >= n * rows,
                        64 * e.len() >= n * rows,
                        scale.len() >= n,
                        64 * frames.len() >= n * rows,
                        arrivals.len() >= col_tiles
                    )
                )]
                pub fn $gate_up(
                    gq: &[u32],
                    ge: &[u32],
                    gw: &[f32],
                    uq: &[u32],
                    ue: &[u32],
                    uw: &[f32],
                    aq: &[u32],
                    ae: &[u32],
                    ag: &[f32],
                    rows: u32,
                    steps: u32,
                    n: u32,
                    col_tiles: u32,
                    mut q: DisjointSlice<u32>,
                    mut e: DisjointSlice<u32>,
                    mut scale: DisjointSlice<f32>,
                    mut frames: DisjointSlice<i32>,
                    mut arrivals: DisjointSlice<u32>,
                    fault: crate::fault::FaultSink,
                ) {
                    // SAFETY: the launch contract; the launcher takes whole row tiles and whole scale copies.
                    unsafe {
                        fused::<$cols>(
                            [(gq, ge, gw), (uq, ue, uw)],
                            (aq, ae, ag),
                            (rows, steps, n, col_tiles),
                            (&mut q, &mut e, &mut scale),
                            (&mut frames, &mut arrivals),
                            fault,
                        )
                    }
                }
            )*
        }
    };
}

dense_entries! {
    256, 512, 87040: gemm_nvfp4_dense, gemm_nvfp4_dense_bf16, gate_up_nvfp4_dense;
    128, 256, 57856: gemm_nvfp4_dense_c128, gemm_nvfp4_dense_bf16_c128, gate_up_nvfp4_dense_c128;
}

/// A block width no entry has.
fn no_width(what: &'static str, cols: usize) -> GpuError {
    GpuError::shape(
        what,
        format!("no entry has blocks of {cols} columns, only {WIDE} and {NARROW}"),
    )
}

/// The entries, and whether the launchers take them.
pub(super) struct Kernels {
    module: dense::LoadedModule,
    sms: usize,
    /// The blocks' columns: [`COLS`], which the tests set to each of the two widths.
    cols: usize,
    /// Off, every launch keeps the routed tiles.
    pub(super) on: bool,
}

/// A dense launch the tiles take: `rows` rows a stack over the first `n` columns of `act`.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    rows: u32,
    steps: u32,
    n: u32,
    col_tiles: u32,
    cfg: LaunchConfig1D,
}

impl Kernels {
    /// Load this file's device bundle into `ctx`, on as [`bloomery_levers::fp4_dense`] asks. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        const WHAT: &str = "fp4_dense::Kernels::load";
        let on = bloomery_levers::fp4_dense().map_err(|e| GpuError::plan(WHAT, e))?;
        // SAFETY: this package owns the embedded device module.
        let module = unsafe { crate::shared_module!(dense, ctx)? };
        let sms = usize::try_from(ctx.multiprocessor_count()?)
            .map_err(|_| GpuError::shape(WHAT, "an SM count past usize"))?;
        Ok(Self {
            module,
            sms,
            cols: COLS,
            on,
        })
    }

    /// The launch of stacks `w` of `rows` rows each over the first `n` columns of `act`, `lines` weight rows a
    /// [`ROWS`]-line block's share together, where these tiles run it: the lever on, [`fits`], and every scale
    /// plane 16-byte aligned, which a 16-byte copy needs and the routed tiles' 4-byte ones do not. `None`
    /// leaves the launch to the routed tiles, which give the same bits.
    fn shape(
        &self,
        what: &'static str,
        w: &[Nvfp4Stack<'_>],
        (rows, n): (u32, usize),
        act: &GemmAct32,
        planes: &Act,
    ) -> Result<Option<Shape>, GpuError> {
        let lines = w.len() * rows as usize;
        let aligned = |b: &DeviceBuffer<u32>| b.cu_deviceptr().is_multiple_of(16);
        let scales = w.iter().all(|w| aligned(w.e.buf())) && aligned(&planes.e);
        if !(self.on && scales && fits(self.cols, (lines, act.k, n), self.sms)) {
            return Ok(None);
        }
        let n = crate::launch_u32(what, "n", n)?;
        let (threads, bytes) = match self.cols {
            WIDE => (Block::<WIDE>::THREADS, Block::<WIDE>::BYTES),
            NARROW => (Block::<NARROW>::THREADS, Block::<NARROW>::BYTES),
            cols => return Err(no_width(what, cols)),
        };
        let col_tiles = n.div_ceil(crate::launch_u32(what, "cols", self.cols)?);
        let grid = u32::try_from(lines / ROWS)
            .ok()
            .and_then(|rt| rt.checked_mul(col_tiles))
            .ok_or_else(|| GpuError::shape(what, "grid overflow"))?;
        Ok(Some(Shape {
            rows,
            steps: crate::launch_u32(what, "steps", act.k / STEP_VALUES)?,
            n,
            col_tiles,
            cfg: LaunchConfig1D::new(
                grid,
                crate::launch_u32(what, "threads", threads)?,
                crate::launch_u32(what, "shared bytes", bytes)?,
            ),
        }))
    }

    /// The dense product `w · act` over its first `n` columns into `y`; `y` back, with nothing enqueued, where
    /// these tiles do not run it ([`Kernels::shape`]).
    pub(super) fn product<'y>(
        &self,
        stream: &CudaStream,
        w: Nvfp4Stack<'_>,
        (act, planes): (&GemmAct32, &Act),
        (rows, n): (u32, usize),
        y: ProductOut<'y>,
    ) -> Result<Option<ProductOut<'y>>, GpuError> {
        const WHAT: &str = "NVFP4 dense product";
        let Some(s) = self.shape(WHAT, &[w], (rows, n), act, planes)? else {
            return Ok(Some(y));
        };
        macro_rules! launch {
            ($prepare:ident, $entry:ident, $y:expr) => {{
                let prep = self.module.$prepare(s.cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    w.qs.buf(),
                    w.e.buf(),
                    w.scales.buf(),
                    &planes.q,
                    &planes.e,
                    &planes.scale,
                    s.rows,
                    s.steps,
                    s.n,
                    s.col_tiles,
                    $y,
                )?;
            }};
        }
        match (self.cols, y) {
            (WIDE, ProductOut::F32(y)) => launch!(prepare_gemm_nvfp4_dense, gemm_nvfp4_dense, y),
            (WIDE, ProductOut::Bf16(y)) => {
                launch!(prepare_gemm_nvfp4_dense_bf16, gemm_nvfp4_dense_bf16, y);
            }
            (NARROW, ProductOut::F32(y)) => {
                launch!(prepare_gemm_nvfp4_dense_c128, gemm_nvfp4_dense_c128, y);
            }
            (NARROW, ProductOut::Bf16(y)) => launch!(
                prepare_gemm_nvfp4_dense_bf16_c128,
                gemm_nvfp4_dense_bf16_c128,
                y
            ),
            (cols, _) => return Err(no_width(WHAT, cols)),
        }
        Ok(None)
    }

    /// The fused gate and up of `rows` rows each over the first `n` columns of `x`, into the planes `out` of a
    /// scratch made for it; `false`, with nothing enqueued, where these tiles do not run it.
    pub(super) fn gate_up(
        &self,
        stream: &CudaStream,
        w: [Nvfp4Stack<'_>; 2],
        (x, planes): (&GemmAct32, &Act),
        (rows, n): (u32, usize),
        out: &mut Act,
        fault: crate::fault::FaultSink,
    ) -> Result<bool, GpuError> {
        const WHAT: &str = "NVFP4 dense gate and up";
        if !super::nvfp4mma::gate_up_by_rows(rows as usize) {
            return Ok(false);
        }
        let Some(s) = self.shape(WHAT, &w, (rows, n), x, planes)? else {
            return Ok(false);
        };
        let Act {
            q,
            e,
            scale,
            gate_up: Some(GateUpFrames { frames, arrivals }),
        } = out
        else {
            return Err(GpuError::state(
                WHAT,
                "a scratch made for the fused gate and up",
            ));
        };
        let [gate, up] = w;
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(s.cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    gate.qs.buf(),
                    gate.e.buf(),
                    gate.scales.buf(),
                    up.qs.buf(),
                    up.e.buf(),
                    up.scales.buf(),
                    &planes.q,
                    &planes.e,
                    &planes.scale,
                    s.rows,
                    s.steps,
                    s.n,
                    s.col_tiles,
                    q,
                    e,
                    scale,
                    frames,
                    arrivals,
                    fault,
                )?;
            }};
        }
        match self.cols {
            WIDE => launch!(prepare_gate_up_nvfp4_dense, gate_up_nvfp4_dense),
            NARROW => launch!(prepare_gate_up_nvfp4_dense_c128, gate_up_nvfp4_dense_c128),
            cols => return Err(no_width(WHAT, cols)),
        }
        Ok(true)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gemm::{
        BlockOrder, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmInput, GemmKernels, GemmRoute,
    };
    use crate::tensor::DeviceTensor;

    /// The threads' copies bring every 16-byte piece of a stage's lines in once and every line's scales once,
    /// at both widths, and a thread's piece stands in each of its lines as in its first.
    fn covers_a_stage_once<const C: usize>() {
        let mut pieces = vec![0u32; Block::<C>::STAGE / 4];
        let mut scales = vec![0u32; Block::<C>::LINES];
        for tid in 0..Block::<C>::THREADS {
            let (line, q, at) = piece(tid);
            let rows = (0..Block::<C>::ROW_LINES).map(|i| i * Block::<C>::NEXT);
            for first in rows.chain([ROWS, ROWS + Block::<C>::NEXT]) {
                assert_eq!(chunk(first + line, q), first * ROW_W + at);
                pieces[(first * ROW_W + at) / 4] += 1;
            }
            if tid < Block::<C>::LINES {
                scales[tid] += 1;
            }
        }
        assert!(pieces.iter().chain(&scales).all(|&n| n == 1));
    }

    #[test]
    fn the_threads_copies_cover_a_stage_once() {
        covers_a_stage_once::<WIDE>();
        covers_a_stage_once::<NARROW>();
    }

    /// A warp's 32 lanes hold each of its 32 lines by 64 columns once; a fused block's lines are the same 64
    /// rows of the gate and of the up, a warp's first row fragment the gate's 16 and its second the up's.
    #[test]
    fn a_warps_cells_and_a_fused_blocks_lines_are_each_held_once() {
        let mut held = vec![0u32; WARP_ROWS * WARP_COLS];
        for lane in 0..32 {
            for (m, n, j) in (0..CELLS).map(|i| (i / (4 * COL_FRAGS), i / 4 % COL_FRAGS, i % 4)) {
                let (row, col) = cell(lane, m, n, j);
                assert_eq!((row / 16, col / 8), (m, n));
                held[row * WARP_COLS + col] += 1;
            }
        }
        assert!(held.iter().all(|&n| n == 1));
        let mut rows = [[0u32; PAIR_ROWS]; 2];
        for line in 0..ROWS {
            let (stack, row) = weight_line::<true>(line);
            let (warp, fragment) = (line / WARP_ROWS, line % WARP_ROWS / 16);
            assert_eq!((stack, row / 16), (fragment, warp));
            rows[stack][row] += 1;
            assert_eq!(weight_line::<false>(line), (0, line));
        }
        assert!(rows.iter().flatten().all(|&n| n == 1));
    }

    /// Lane `t` of quad `g` holds the scale word of row `8 t + g`: lanes 0 and 1 those of row fragment 0's row
    /// pairs, 2 and 3 of fragment 1's, and lane `N` column fragment `N`'s, which is what [`mma_of`] selects.
    #[test]
    fn a_quads_lanes_hold_the_words_the_mma_selects() {
        for lane in 0..32 {
            let (g, t) = (lane / 4, lane % 4);
            assert_eq!(scale_line(lane), 8 * t + g);
            assert_eq!(scale_line(lane) / 16, t / 2);
            assert_eq!(scale_line(lane) % 8, g);
        }
    }

    /// The tiles take whole 128-row tiles of a K in whole scale copies, over more than half a tile of columns
    /// that fill the card in the routed tiles, and leave every other launch.
    #[test]
    fn the_tiles_take_only_whole_tiles_that_fill_the_card() {
        let sms = 170;
        for (lines, k, cols, wide, narrow) in [
            (6_656, 6_656, 2_048, true, true),
            (2 * 19_968, 6_656, 512, true, true),
            (6_656, 19_968, 256, true, true),
            (2 * 19_968, 6_656, 129, true, true),
            (2 * 19_968, 6_656, 128, false, true),
            (2 * 19_968, 6_656, 65, false, true),
            (2 * 19_968, 6_656, 64, false, false),
            (6_656, 6_656, 128, false, false),
            (6_656, 6_656, 129, false, false),
            (6_656, 6_656, 193, true, true),
            (6_656 + 64, 6_656, 2_048, false, false),
            (6_656, 6_656 + 128, 2_048, false, false),
            (1_280, 6_656, 1_088, false, false),
            (1_280, 6_656, 1_089, true, true),
            (0, 6_656, 2_048, false, false),
            (6_656, 0, 2_048, false, false),
        ] {
            let taken = [WIDE, NARROW].map(|width| fits(width, (lines, k, cols), sms));
            assert_eq!(taken, [wide, narrow], "{lines} {k} {cols}");
        }
    }

    /// A xorshift's words.
    pub(in crate::gemm) fn words(seed: u64) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        }
    }

    /// One matrix of `rows` rows of `k` values: random codes under block scales that span the frames.
    pub(in crate::gemm) struct Matrix(
        pub(in crate::gemm) DeviceTensor<u32>,
        pub(in crate::gemm) DeviceTensor<u32>,
        pub(in crate::gemm) DeviceTensor<f32>,
    );

    impl Matrix {
        pub(in crate::gemm) fn random(
            stream: &CudaStream,
            rows: usize,
            k: usize,
            word: &mut impl FnMut() -> u32,
        ) -> Result<Matrix, GpuError> {
            let q: Vec<u32> = (0..rows * k / 8).map(|_| word()).collect();
            let e: Vec<u32> = (0..rows * k / 64)
                .map(|_| u32::from_le_bytes(word().to_le_bytes().map(|b| 0x10 + b % 0x50)))
                .collect();
            Ok(Matrix(
                DeviceTensor::upload(stream, &q, rows, k / 8)?,
                DeviceTensor::upload(stream, &e, rows, k / 64)?,
                DeviceTensor::upload(stream, &[0.01f32], 1, 1)?,
            ))
        }

        pub(in crate::gemm) fn planes(&self) -> Gemm32Weight<'_> {
            Gemm32Weight::Nvfp4Planes(Nvfp4Stack {
                qs: &self.0,
                e: &self.1,
                scales: &self.2,
            })
        }
    }

    /// `cols` columns of `k` values: zero ones, subnormal ones, one that is refused and the rest dense.
    fn columns(cols: usize, k: usize) -> Vec<f32> {
        (0..cols * k)
            .map(|i| match (i / k) % 7 {
                1 => 0.0,
                2 => f32::from_bits(1) * (i % 127) as f32,
                3 if i / k == 3 && i % k == 5 => f32::NAN,
                c => ((i * 37 % 257) as f32 - 128.0) / 64.0 * (1 << c) as f32,
            })
            .collect()
    }

    /// The routed tiles, then this file's at each width: whether these are on, and their columns.
    const ARMS: [(bool, usize); 3] = [(false, WIDE), (true, WIDE), (true, NARROW)];

    /// A card, its kernels with the tiles taking every width they can, and the dense table's.
    pub(in crate::gemm) struct Rig {
        pub(in crate::gemm) gpu: crate::Gpu,
        pub(in crate::gemm) kernels: Gemm32Kernels,
        routes: GemmKernels,
    }

    /// Quantized columns and the dense table over them.
    pub(in crate::gemm) struct Input(pub(in crate::gemm) GemmAct32, pub(in crate::gemm) GemmRoute);

    /// What a launch wrote, as words, and its fault word.
    #[derive(PartialEq, Debug)]
    struct Wrote(Vec<Vec<u32>>, Option<String>);

    impl Rig {
        pub(in crate::gemm) fn new() -> Result<Rig, GpuError> {
            let gpu = crate::Gpu::new()?;
            let mut kernels = Gemm32Kernels::load(gpu.context())?;
            kernels.native.dense.sms = 0;
            let routes = GemmKernels::load(gpu.context())?;
            Ok(Rig {
                gpu,
                kernels,
                routes,
            })
        }

        pub(in crate::gemm) fn input(&self, cols: usize, k: usize) -> Result<Input, GpuError> {
            let (stream, sink) = (self.gpu.stream(), self.gpu.unlabelled_sink());
            let x = DeviceBuffer::from_host(stream, &columns(cols, k))?;
            let mut act = GemmAct32::new_native_input(stream, cols, k)?;
            self.kernels
                .enqueue_quantize_gemm32(stream, &x, cols, &mut act, sink)?;
            let _ = self.gpu.take_fault()?;
            let mut route = GemmRoute::new(stream, cols, 1)?;
            self.routes
                .enqueue_route_dense(stream, cols, &mut route, sink)?;
            Ok(Input(act, route))
        }

        /// Launches `graph` twice and fails unless it holds `want`'s entry of arm `on`, `width` at `cols`
        /// columns: the routed one, a block's at more than half its columns.
        fn launch(
            &self,
            graph: &crate::graph::Graph,
            want: &[[&str; 3]],
            ((on, width), cols): ((bool, usize), usize),
        ) -> Result<(), GpuError> {
            let mut ran: Vec<String> = graph
                .nodes()?
                .into_iter()
                .filter_map(|n| n.kernel.map(|k| k.name))
                .collect();
            ran.sort();
            let arm = match (on && cols > width / 2, width) {
                (false, _) => 0,
                (true, WIDE) => 1,
                (true, _) => 2,
            };
            let mut want: Vec<&str> = want.iter().map(|names| names[arm]).collect();
            want.sort_unstable();
            assert_eq!(ran, want, "width {width} on {on} at {cols} columns");
            graph.launch(self.gpu.stream())?;
            graph.launch(self.gpu.stream())
        }

        /// The F32 products and the BF16 ones of one matrix, by arm `arm`.
        fn products(
            &mut self,
            arm: (bool, usize),
            w: &Matrix,
            (rows, cols): (usize, usize),
            Input(act, route): &Input,
        ) -> Result<Wrote, GpuError> {
            (self.kernels.native.dense.on, self.kernels.native.dense.cols) = arm;
            let stream = self.gpu.stream();
            let mut y = DeviceBuffer::<f32>::zeroed(stream, cols * rows)?;
            let mut half = DeviceBuffer::<u16>::zeroed(stream, cols * rows)?;
            let (w, input) = (w.planes(), GemmInput::PerSlot);
            let graph = self.gpu.capture(|s| {
                self.kernels.enqueue_gemm32(
                    s,
                    Gemm32Args {
                        w,
                        rows_per_expert: rows,
                        act,
                        route,
                        input,
                        y: &mut y,
                    },
                )?;
                self.kernels.enqueue_gemm32_bf16(
                    s,
                    Gemm32Args {
                        w,
                        rows_per_expert: rows,
                        act,
                        route,
                        input,
                        y: &mut half,
                    },
                )
            })?;
            let want = [
                [
                    "gemm_nvfp4_mma",
                    "gemm_nvfp4_dense",
                    "gemm_nvfp4_dense_c128",
                ],
                [
                    "gemm_nvfp4_mma_bf16",
                    "gemm_nvfp4_dense_bf16",
                    "gemm_nvfp4_dense_bf16_c128",
                ],
            ];
            self.launch(&graph, &want, (arm, cols))?;
            let y = y.to_host_vec(stream)?.into_iter().map(f32::to_bits);
            let half = half.to_host_vec(stream)?.into_iter().map(u32::from);
            Ok(Wrote(vec![y.collect(), half.collect()], None))
        }

        /// The codes, scale words and column scales of the fused gate and up of two matrices, by arm `arm`.
        fn gate_up(
            &mut self,
            arm: (bool, usize),
            [gate, up]: [&Matrix; 2],
            (rows, cols): (usize, usize),
            Input(x, route): &Input,
        ) -> Result<Wrote, GpuError> {
            (self.kernels.native.dense.on, self.kernels.native.dense.cols) = arm;
            let (stream, sink) = (self.gpu.stream(), self.gpu.unlabelled_sink());
            let mut act = GemmAct32::new_gate_up_output(stream, cols, rows)?;
            let graph = self.gpu.capture(|s| {
                self.kernels.enqueue_gate_up_fused32(
                    s,
                    [gate.planes(), up.planes()],
                    rows,
                    (x, route, GemmInput::PerSlot),
                    (&mut act, BlockOrder::Rows),
                    sink,
                )
            })?;
            let want = [[
                "gate_up_nvfp4_mma_dense",
                "gate_up_nvfp4_dense",
                "gate_up_nvfp4_dense_c128",
            ]];
            // The second of its launches needs the arrival words the first left.
            self.launch(&graph, &want, (arm, cols))?;
            let fault = self.gpu.take_fault()?.map(|f| format!("{f:?}"));
            assert_eq!(act.filled(), cols);
            let native = act.native.as_ref().expect("a native scratch");
            let frames = native.gate_up.as_ref().expect("the frames");
            let arrivals = frames.arrivals.to_host_vec(stream)?;
            assert!(arrivals.iter().all(|&n| n == 0), "arrivals left counted");
            let scale = native.scale.to_host_vec(stream)?;
            let wrote = vec![
                native.q.to_host_vec(stream)?,
                native.e.to_host_vec(stream)?,
                scale.into_iter().map(f32::to_bits).collect(),
            ];
            Ok(Wrote(wrote, fault))
        }
    }

    /// Fails with the count of `names`' words that differ, where any does.
    fn same(what: &str, names: &[&str], routed: &Wrote, dense: &Wrote) {
        for (name, (a, b)) in names.iter().zip(routed.0.iter().zip(&dense.0)) {
            assert_eq!(a.len(), b.len(), "{what}: {name}");
            let off = a.iter().zip(b).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{what}: {name} differ of {}", a.len());
        }
        assert_eq!(routed.1, dense.1, "{what}: the fault word");
    }

    /// The dense product, F32 and BF16, is the routed tiles' bit for bit at both widths, over whole and part
    /// tiles of columns and one to many row tiles, with zero, subnormal and refused columns, up to the
    /// matrices of a 30B dense model at a prompt unit's columns; and each arm ran its own entry.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_dense_products_are_the_routed_tiles_bits() -> Result<(), GpuError> {
        let mut rig = Rig::new()?;
        let mut word = words(0x9e37_79b9_7f4a_7c15);
        for (rows, k, cols) in [
            (128usize, 256usize, 129usize),
            (384, 512, 300),
            (640, 2_560, 513),
            (2_048, 1_280, 2_048),
            (256, 6_656, 2_048),
            (4_096, 6_656, 1_217),
            (6_656, 4_096, 2_048),
            (6_656, 19_968, 1_217),
            (19_968, 6_656, 2_048),
        ] {
            let w = Matrix::random(rig.gpu.stream(), rows, k, &mut word)?;
            let input = rig.input(cols, k)?;
            let routed = rig.products(ARMS[0], &w, (rows, cols), &input)?;
            let nonzero = routed.0[0].iter().filter(|&&b| b << 1 != 0).count();
            assert!(nonzero > rows * cols / 2);
            for arm in &ARMS[1..] {
                let what = format!("width={} rows={rows} k={k} cols={cols}", arm.1);
                let dense = rig.products(*arm, &w, (rows, cols), &input)?;
                same(&what, &["F32 cells", "BF16 cells"], &routed, &dense);
                println!("dense_product {what} f32_bf16_equal=true PASS");
            }
        }
        Ok(())
    }

    /// The fused gate and up in these tiles writes the routed launch's planes, column scales and fault word at
    /// both widths, bit for bit, leaves its arrival words at 0, and ran its own entry.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_dense_gate_up_writes_the_routed_planes() -> Result<(), GpuError> {
        let mut rig = Rig::new()?;
        let mut word = words(0xd1b5_4a32_d192_ed03);
        for (rows, k, cols) in [
            (256usize, 256usize, 129usize),
            (1_280, 256, 300),
            (19_968, 256, 513),
            (19_968, 6_656, 1_217),
            (19_968, 6_656, 2_048),
        ] {
            let gate = Matrix::random(rig.gpu.stream(), rows, k, &mut word)?;
            let up = Matrix::random(rig.gpu.stream(), rows, k, &mut word)?;
            let input = rig.input(cols, k)?;
            let routed = rig.gate_up(ARMS[0], [&gate, &up], (rows, cols), &input)?;
            assert!(routed.0.iter().all(|p| p.iter().any(|&w| w != 0)));
            for arm in &ARMS[1..] {
                let what = format!("width={} rows={rows} k={k} cols={cols}", arm.1);
                let dense = rig.gate_up(*arm, [&gate, &up], (rows, cols), &input)?;
                let names = ["codes", "scale words", "column scales"];
                same(&what, &names, &routed, &dense);
                println!(
                    "dense_gate_up {what} planes_equal=true fault={:?} PASS",
                    routed.1
                );
            }
        }
        Ok(())
    }

    /// Every number of columns a prompt unit can end on, 1 to 2,048, gives the routed tiles' bits in both the
    /// product and the fused gate and up at both widths, each launch of more than half a block its own entry.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_every_number_of_columns_gives_the_routed_bits() -> Result<(), GpuError> {
        const K: usize = 256;
        let mut rig = Rig::new()?;
        let mut word = words(0x2545_f491_4f6c_dd1d);
        let [w, gate, up] =
            [128, 256, 256].map(|rows| Matrix::random(rig.gpu.stream(), rows, K, &mut word));
        let (w, gate, up) = (w?, gate?, up?);
        for cols in 1..=2_048 {
            let input = rig.input(cols, K)?;
            let product = rig.products(ARMS[0], &w, (128, cols), &input)?;
            let planes = rig.gate_up(ARMS[0], [&gate, &up], (256, cols), &input)?;
            for arm in &ARMS[1..] {
                let what = format!("width={} cols={cols}", arm.1);
                let dense = rig.products(*arm, &w, (128, cols), &input)?;
                same(&what, &["F32 cells", "BF16 cells"], &product, &dense);
                let dense = rig.gate_up(*arm, [&gate, &up], (256, cols), &input)?;
                let names = ["codes", "scale words", "column scales"];
                same(&what, &names, &planes, &dense);
            }
        }
        println!("dense_columns 1..=2048 at widths {WIDE} and {NARROW} equal=true PASS");
        Ok(())
    }

    /// A fill by ids, a remapped or refused one among them, leaves no dense table, and a dense fill inside a
    /// capture is one.
    #[test]
    #[ignore = "needs a card"]
    fn hw_only_a_dense_fill_is_dense() -> Result<(), GpuError> {
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let routes = GemmKernels::load(gpu.context())?;
        let sink = gpu.unlabelled_sink();
        let ids = DeviceBuffer::<u32>::zeroed(stream, 8)?;
        let mut route = GemmRoute::new(stream, 8, 1)?;
        assert!(!route.dense);
        routes.enqueue_route_dense(stream, 8, &mut route, sink)?;
        routes.enqueue_route_dense(stream, 8, &mut route, sink)?;
        assert!(
            route.dense,
            "a dense fill, and the repeat that enqueues nothing"
        );
        routes.enqueue_route(stream, &ids, 8, &mut route, sink)?;
        assert!(!route.dense, "a fill by ids");
        let _graph = gpu.capture(|s| routes.enqueue_route_dense(s, 8, &mut route, sink))?;
        assert!(route.dense, "a captured dense fill");
        Ok(())
    }
}
