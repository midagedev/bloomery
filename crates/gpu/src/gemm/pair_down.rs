//! A routed down of Q2_0 or IQ4_NL file blocks over pairs of the route table's tiles: the bytes of
//! `Gemm32Kernels::enqueue_gemm32_bf16` (`gemm_q2_0_bf16`, `gemm_iq4nl_bf16`), where a prompt is long enough to
//! fill such a tile.
//!
//! Geometry. The block and its walk are `pair_walk.rs`'s, over [`PAIR_ROWS`] rows of one expert: a row's blocks
//! are decoded once for up to 128 columns, where the tile's entry decodes them once for 64. A step is 128 values
//! of K, [`STEP_BLOCKS`] blocks of 32 where the tile's has two, so K 640 takes five barriers and not ten; a K that
//! ends inside a step leaves the step's later blocks out. A thread has one 32-value block of one row and one of
//! one column. A step is folded in two halves of two blocks, so that a warp holds the fragments of one half.
//!
//! Numeric contract: `gemm32.rs`'s for the two types, block by block of 32 values in the order of K from
//! `acc = 0`, `acc = fma(d_a, d_w · f32(isum), acc)`, `isum` the exact sum; a cell stored as its BF16 bits rounded
//! to nearest even ([`ProductCell`]); and the exact walk of `grouped.rs` ("Range"). The same bits. `f32(isum)` is
//! the sum `mma` adds onto the bits of [`SHIFT`], less [`SHIFT`] ([`shifted`]).
//!
//! A block's tile is a pair's first; the block of a pair's second returns at once, as one past the table does.

use super::f32tile::ProductCell;
use super::gemm32::{
    Gemm32Launch, IQ4_NL_BLOCK_BYTES, Q2_0_BLOCK_BYTES, iq4_nl_file_block, q2_0_file_half,
};
use super::grouped::{GEMM_BM, GEMM_NT, scale_off, scaled_sum, sum32_one};
use super::pair_walk::{
    Cells, Cut, DOWN_PAIR_MEAN_COLS, PAIR_COLS, PAIR_ROWS, PAIR_THREADS, PAIR_THREADS_U32,
    PairSteps, VOTE_WORDS, offsets_fit, table_counts, walks,
};
use super::route::tile_pair;
use super::wide::{Tile, quad};
use super::{Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmKernels};
use crate::GpuError;
use crate::flash::half_bits_to_f32;
use cuda_core::{CudaContext, CudaStream, LaunchConfig1D};
use cuda_device::async_copy::{cp_async_ca_4, cp_async_cg_16};
use cuda_device::float::add_rn_f32;
use cuda_device::vector::{U32x2, U32x4};
use cuda_device::wmma::mma_m16n8k32_s32_s8;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, kernel, launch_bounds, launch_contract, thread,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// 32-value blocks of a step, one a thread of a row's four and of a column's.
const STEP_BLOCKS: usize = 4;
/// Words of a staged row and of a staged column: the step's codes, eight words a block, then the blocks' four
/// scales. The pitch is odd in 16-byte units, so the eight rows or columns one `ldmatrix` reads lie in distinct
/// banks.
const LINE_W: usize = 8 * STEP_BLOCKS + STEP_BLOCKS;
/// A line's first scale.
const SCALES_AT: usize = 8 * STEP_BLOCKS;

// The block's dynamic shared memory, in words: two stages of the rows, two of the columns, then the range vote.
const A_STAGE_W: usize = PAIR_ROWS * LINE_W;
const B_STAGE_W: usize = PAIR_COLS * LINE_W;
const B_AT: usize = 2 * A_STAGE_W;
const VOTE_AT: usize = B_AT + 2 * B_STAGE_W;
const DYN_BYTES: usize = 4 * (VOTE_AT + VOTE_WORDS);
const DYN_BYTES_U32: u32 = DYN_BYTES as u32;

// The grid is the tile launch's, whose slabs are as many rows; a line's blocks are its four threads'.
const _: () = assert!(PAIR_ROWS == GEMM_BM);
const _: () = assert!(PAIR_THREADS == STEP_BLOCKS * PAIR_ROWS);
const _: () = assert!(PAIR_THREADS == STEP_BLOCKS * PAIR_COLS);
const _: () = assert!(LINE_W.is_multiple_of(4) && (LINE_W / 4) % 2 == 1);
// The entries' attributes spell the block's dynamic bytes as a literal, and what a block may hold.
const _: () = assert!(DYN_BYTES == 73_792 && DYN_BYTES <= 101_376);

/// 3 · 2^22, where the floats are one apart: an integer under 2^22 in magnitude added to its bits is added to its
/// value.
const SHIFT: f32 = f32::from_bits(0x4b40_0000);
/// The largest sum of a block in magnitude, 32 products of two int8 values, which stays in that range.
const MOST_SUM: i32 = 32 * 128 * 128;
const _: () = assert!(MOST_SUM < 1 << 22);

/// The float of the integer `mma` added onto [`SHIFT`]'s bits: exact, and `+0` of 0, so the bits of `as f32`.
#[inline(always)]
fn shifted(sum: i32) -> f32 {
    add_rn_f32(f32::from_bits(sum as u32), -SHIFT)
}

/// A file's blocks as the launch reads them, by the number of a 32-value block in the stack.
trait FileRows {
    /// Bytes of a file block, and the 32-value blocks it holds.
    const BYTES: usize;
    const HOLDS: usize;
    /// The `d` bits and the eight staged code words of 32-value block `b` from the five words that cover its
    /// file block, which starts at byte `x`.
    fn decode(w: [u32; 5], x: usize, b: usize) -> (u16, [u32; 8]);

    /// The first byte of the file block that holds 32-value block `b`.
    #[inline(always)]
    fn at(b: u32) -> u32 {
        b / Self::HOLDS as u32 * Self::BYTES as u32
    }
}

struct Iq4NlRows;
struct Q2_0Rows;

impl FileRows for Iq4NlRows {
    const BYTES: usize = IQ4_NL_BLOCK_BYTES;
    const HOLDS: usize = 1;

    #[inline(always)]
    fn decode(w: [u32; 5], x: usize, _b: usize) -> (u16, [u32; 8]) {
        iq4_nl_file_block(w, x)
    }
}

impl FileRows for Q2_0Rows {
    const BYTES: usize = Q2_0_BLOCK_BYTES;
    const HOLDS: usize = 2;

    #[inline(always)]
    fn decode(w: [u32; 5], x: usize, b: usize) -> (u16, [u32; 8]) {
        q2_0_file_half(w, x, b & 1)
    }
}

/// One thread's place in its block, and the block's operands.
struct Place<'a, R> {
    cut: Cut,
    w: &'a [u32],
    /// The block's shared memory.
    sh: *mut u32,
    tid: usize,
    /// K's 32-value blocks.
    kb: usize,
    /// The thread's 32-value block of its row's step 0, by its number in the stack, and whether the matrix has the
    /// row.
    b0: u32,
    row_live: bool,
    /// The codes and the scales of the thread's column.
    codes: *const u32,
    scales: *const f32,
    weight: std::marker::PhantomData<R>,
}

/// A lane's fragments of its warp's sixteen rows over half a step: per block the four words `mma.m16n8k32` takes,
/// and the scales of rows `g` and `g + 8`.
#[derive(Clone, Copy)]
struct HalfRows {
    a: [[u32; 4]; 2],
    d: [[f32; 2]; 2],
}

impl<R> Place<'_, R> {
    /// Whether the thread's block of step `h` is one of K's.
    #[inline(always)]
    fn has(&self, h: u32) -> bool {
        STEP_BLOCKS * h as usize + self.cut.quarter < self.kb
    }

    /// Words `SCALES_AT + 2 · part` and the next of the line at `line`: its two scales of half `part`.
    ///
    /// # Safety
    /// `line` is a staged line's first word, its stage published.
    #[inline(always)]
    unsafe fn two_scales(line: *const u32, part: usize) -> [f32; 2] {
        // SAFETY: inside the line by this fn's contract; a line starts on 16 bytes and the offset is even.
        let d = unsafe { *line.add(SCALES_AT + 2 * part).cast::<U32x2>() }.0;
        [f32::from_bits(d[0]), f32::from_bits(d[1])]
    }
}

impl<R: FileRows> PairSteps for Place<'_, R> {
    type Asked = [u32; 5];
    type Rows = HalfRows;
    const PARTS: usize = 2;

    #[inline(always)]
    fn cut(&self) -> Cut {
        self.cut
    }

    #[inline(always)]
    fn steps(&self) -> u32 {
        self.kb.div_ceil(STEP_BLOCKS) as u32
    }

    #[inline(always)]
    fn whole(&self, h: u32) -> bool {
        STEP_BLOCKS * (h as usize + 1) <= self.kb
    }

    /// The thread's block of its column: 32 codes and the scale.
    #[inline(always)]
    unsafe fn copy(&self, h: u32, st: usize) {
        if !(self.cut.col_live && self.has(h)) {
            return;
        }
        let q = self.cut.quarter;
        // SAFETY: col < PAIR_COLS, so the line is inside stage `st`, on 16 bytes, and the thread's eight code words
        // and its scale are its own; block 4h + q < kb is one of a column's inside the planes, whose blocks start on
        // 32 bytes of the codes.
        unsafe {
            let line = self.sh.add(B_AT + st * B_STAGE_W + self.cut.col * LINE_W);
            let b = STEP_BLOCKS * h as usize + q;
            let from = self.codes.add(8 * b);
            cp_async_cg_16(line.add(8 * q), from);
            cp_async_cg_16(line.add(8 * q + 4), from.add(4));
            cp_async_ca_4(line.add(SCALES_AT + q), self.scales.add(b).cast::<u32>());
        }
    }

    /// The five words that cover the file block of the thread's 32 values.
    #[inline(always)]
    unsafe fn ask(&self, h: u32) -> [u32; 5] {
        if !(self.row_live && self.has(h)) {
            return [0; 5];
        }
        let a = (R::at(self.b0 + STEP_BLOCKS as u32 * h) / 4) as usize;
        // SAFETY: the file block is one of a row the stack holds (launch contract). Its 18 bytes start on an even
        // one, so they reach into the fifth word from the one that holds the first and no further.
        unsafe {
            [
                *self.w.get_unchecked(a),
                *self.w.get_unchecked(a + 1),
                *self.w.get_unchecked(a + 2),
                *self.w.get_unchecked(a + 3),
                *self.w.get_unchecked(a + 4),
            ]
        }
    }

    #[inline(always)]
    unsafe fn land(&self, asked: [u32; 5], h: u32, st: usize) {
        if !(self.row_live && self.has(h)) {
            return;
        }
        let b = self.b0 + STEP_BLOCKS as u32 * h;
        let (d, c) = R::decode(asked, R::at(b) as usize, b as usize);
        let q = self.tid % STEP_BLOCKS;
        // SAFETY: row tid / 4 < PAIR_ROWS of stage `st`, on 16 bytes, the eight code words and the scale of block
        // `q` this thread's.
        unsafe {
            let line = self
                .sh
                .add(st * A_STAGE_W + self.tid / STEP_BLOCKS * LINE_W);
            *line.add(8 * q).cast::<U32x4>() = U32x4([c[0], c[1], c[2], c[3]]);
            *line.add(8 * q + 4).cast::<U32x4>() = U32x4([c[4], c[5], c[6], c[7]]);
            *line.add(SCALES_AT + q) = half_bits_to_f32(d).to_bits();
        }
    }

    #[inline(always)]
    unsafe fn marks(&self, h: u32, st: usize) -> bool {
        if !(self.cut.col_live && self.has(h)) {
            return false;
        }
        // SAFETY: the scale this thread copied into stage `st`, published by this fn's contract.
        let d = unsafe {
            *self
                .sh
                .add(B_AT + st * B_STAGE_W + self.cut.col * LINE_W + SCALES_AT + self.cut.quarter)
        };
        scale_off(f32::from_bits(d))
    }

    #[inline(always)]
    unsafe fn rows(&self, st: usize, part: usize) -> HalfRows {
        let lane = self.tid % 32;
        // SAFETY: the warp's sixteen lines of stage `st`, published by this fn's contract. The lanes read rows 0 ..
        // 16 at each 16-byte half of a block's codes, so the four matrices are the instruction's four words, and
        // rows g and g + 8 for the scales.
        unsafe {
            let first = self
                .sh
                .add(st * A_STAGE_W + 16 * self.cut.rg * LINE_W)
                .cast_const();
            let codes = first.add(lane % 16 * LINE_W + 16 * part + 4 * (lane / 16));
            let (a0, a1) = (quad(codes.cast_mut()), quad(codes.add(8).cast_mut()));
            let lo = Self::two_scales(first.add(lane / 4 * LINE_W), part);
            let hi = Self::two_scales(first.add((lane / 4 + 8) * LINE_W), part);
            HalfRows {
                a: [a0, a1],
                d: [[lo[0], hi[0]], [lo[1], hi[1]]],
            }
        }
    }

    #[inline(always)]
    unsafe fn fold<const EXACT: bool, const WHOLE: bool>(
        &self,
        rows: HalfRows,
        (h, st, part): (u32, usize, usize),
        nt: usize,
        acc: &mut Cells,
        j0: usize,
    ) {
        let first = STEP_BLOCKS * h as usize + 2 * part;
        if !WHOLE && first >= self.kb {
            return; // block-uniform
        }
        let lane = self.tid % 32;
        // SAFETY: the n-tile's eight columns are staged ones of the block (nt < nt_live), their stage published. The
        // lanes read each at the half's four 16-byte chunks, so matrices 2j and 2j + 1 are block j's two words.
        let (b, d) = unsafe {
            let col0 = self
                .sh
                .add(B_AT + st * B_STAGE_W + (self.cut.c0 + 8 * nt) * LINE_W)
                .cast_const();
            let codes = col0.add(lane % 8 * LINE_W + 16 * part + 4 * (lane / 8));
            let pair = col0.add(2 * (lane & 3) * LINE_W);
            (
                quad(codes.cast_mut()),
                [
                    Self::two_scales(pair, part),
                    Self::two_scales(pair.add(LINE_W), part),
                ],
            )
        };
        let mut j = 0usize;
        while j < 2 {
            thread::__unroll_config::<0>();
            if WHOLE || first + j < self.kb {
                // SAFETY: every branch around it is the warp's, and the fragments are in the instruction's layout.
                let s = unsafe {
                    let onto = [SHIFT.to_bits() as i32; 4];
                    mma_m16n8k32_s32_s8(onto, rows.a[j], [b[2 * j], b[2 * j + 1]])
                };
                let mut i = 0usize;
                while i < 4 {
                    thread::__unroll_config::<0>();
                    // Cell i is row g + 8 (i / 2) by column 2t + i % 2.
                    let (dw, da, sum) = (rows.d[j][i / 2], d[i & 1][j], shifted(s[i]));
                    acc[j0 + i] = if EXACT {
                        scaled_sum([f64::from(dw), 0.0], [sum, 0.0], da, f64::from(acc[j0 + i]))
                            as f32
                    } else {
                        sum32_one(dw, sum, da, acc[j0 + i])
                    };
                    i += 1;
                }
            }
            j += 1;
        }
    }
}

/// A launch's operands beside the output.
#[derive(Clone, Copy)]
struct Operands<'a> {
    w: &'a [u32],
    q: &'a [u32],
    d: &'a [f32],
    cols: &'a [u32],
    tiles: &'a [u32],
    n_tiles: &'a [u32],
    rows: usize,
    /// The 32-value blocks of K, and the activations' 64-value steps.
    kb: usize,
    steps: usize,
    n_slots: usize,
    max_tiles: usize,
    slot_div: u32,
}

/// One block: the pair of tiles that tile `block / slabs` starts, against rows `128 · slab ..` of its expert,
/// `slab` the block's rest. The blocks of tile 0 first write NaN over their rows of every slot the route refused,
/// the last `n_tiles[1]` of `cols`; a slot a remapped route left to the host is neither listed nor refused, and
/// nothing of it is written.
///
/// # Safety
/// Every thread of a block of [`PAIR_THREADS`] calls it, converged, `sh` its [`DYN_BYTES`] of shared memory,
/// 16-byte aligned; the operands are an entry's under its launch contract, the route table the one filled for this
/// stack and this slot count.
#[inline(always)]
unsafe fn down_body<R: FileRows>(o: Operands<'_>, y: &mut DisjointSlice<u16>, sh: *mut u32) {
    let (block, tid) = (
        thread::blockIdx_x() as usize,
        thread::threadIdx_x() as usize,
    );
    let slabs = o.rows.div_ceil(PAIR_ROWS);
    let (tile, slab) = (block / slabs, block % slabs);
    let row0 = slab * PAIR_ROWS;
    // SAFETY: n_tiles.len() >= 2 by the launch contract.
    let (n, refused) = unsafe { table_counts(o.n_tiles) };
    // Block-uniform: every thread read the same word.
    if tile == 0 && refused > 0 {
        let mut u = tid;
        while u < refused * PAIR_ROWS {
            let r = row0 + u % PAIR_ROWS;
            if r < o.rows {
                // SAFETY: the route wrote `refused` slots below n_slots at the end of cols, so the cell is inside y.
                // No tile lists a refused slot, and each cell is one thread's.
                unsafe {
                    let slot = *o.cols.get_unchecked(o.n_slots - refused + u / PAIR_ROWS) as usize;
                    *y.get_unchecked_mut(slot * o.rows + r) = ProductCell::of(f32::NAN);
                }
            }
            u += PAIR_THREADS;
        }
    }
    // SAFETY: tiles.len() >= 2 · max_tiles by the launch contract, and the fill put an expert's tiles side by side.
    let Some((expert, start, len)) = (unsafe { tile_pair(o.tiles, n.min(o.max_tiles), tile) })
    else {
        return; // block-uniform
    };
    // The last n-tile's columns past the pair's length repeat its first column, and their cells are not stored.
    // Rows come in whole sixteens.
    let cut = Cut::of(tid, len, (slab, 16, o.rows));
    let r = row0 + tid / STEP_BLOCKS;
    // SAFETY: the entry is a listed slot's; its activation column is below act_cols, so the two starts are inside
    // their planes.
    let (codes, scales) = unsafe {
        let slot = *o
            .cols
            .get_unchecked(start + if cut.col < len { cut.col } else { 0 });
        let c = (slot / o.slot_div) as usize;
        (
            o.q.as_ptr().add(c * 16 * o.steps),
            o.d.as_ptr().add(c * 2 * o.steps),
        )
    };
    let p = Place::<R> {
        cut,
        w: o.w,
        sh,
        tid,
        kb: o.kb,
        // The host holds a stack's bytes below 2^32, and its 32-value blocks are fewer.
        b0: ((expert * o.rows + r) * o.kb + cut.quarter) as u32,
        row_live: r < o.rows,
        codes,
        scales,
        weight: std::marker::PhantomData,
    };
    let mut acc: Cells = [0.0; 4 * GEMM_NT];
    // SAFETY: the block's threads are converged and its stages unread; the votes' words are the last of its shared
    // memory.
    unsafe { walks(&p, sh.add(VOTE_AT), &mut acc) };
    if cut.active {
        let cells = Tile {
            cols: o.cols,
            start,
            len,
            rows: o.rows,
            row0: row0 + 16 * cut.rg,
        };
        let mut nt = 0usize;
        while nt < GEMM_NT {
            thread::__unroll_config::<0>();
            if nt < cut.nt_live {
                // SAFETY: the warp's rows are the matrix's, and each n-tile is stored once.
                unsafe { cells.store(y, (cut.c0, nt), &acc, 4 * nt) };
            }
            nt += 1;
        }
    }
}

/// The entries, one line each: its name, its blocks, the bytes of a file block and the 32-value blocks it holds,
/// and the weight; and [`DownPairKernels`]'s launch of the entry a weight names.
macro_rules! down_entries {
    ($($entry:ident, $prepare:ident: $R:ident, $bytes:literal / $holds:literal, $weight:ident;)*) => {
        $( const _: () = assert!(
            <$R as FileRows>::BYTES == $bytes && <$R as FileRows>::HOLDS == $holds
        ); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod pair_down_kernels {
            use super::*;

            $(
                /// The down (module doc) over a stack of the line's blocks: `n_experts` experts of `rows` rows of
                /// `blocks` blocks of 32 values each, the file's bytes. `cols`, `tiles` and `n_tiles` are the
                /// filled route table's; slot `s` reads activation column `s / slot_div` and its rows are
                /// `y[s · rows ..]`.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds(512, 1)]
                #[launch_contract(
                    domain = 1,
                    block = (512, 1, 1),
                    dynamic_shared = 73792,
                    requires = (
                        $holds * 4 * w.len() >= n_experts * rows * $bytes * blocks,
                        2 * steps >= blocks,
                        q.len() >= act_cols * 16 * steps,
                        d.len() >= act_cols * 2 * steps,
                        cols.len() >= n_slots,
                        tiles.len() >= 2 * max_tiles,
                        n_tiles.len() >= 2,
                        slot_div >= 1,
                        n_slots <= act_cols * slot_div,
                        rows >= 1,
                        y.len() >= n_slots * rows
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    q: &[u32],
                    d: &[f32],
                    cols: &[u32],
                    tiles: &[u32],
                    n_tiles: &[u32],
                    n_experts: u32,
                    rows: u32,
                    blocks: u32,
                    steps: u32,
                    act_cols: u32,
                    n_slots: u32,
                    max_tiles: u32,
                    slot_div: u32,
                    mut y: DisjointSlice<u16>,
                ) {
                    // Read by the launch contract only.
                    let _ = (n_experts, act_cols);
                    let o = Operands {
                        w,
                        q,
                        d,
                        cols,
                        tiles,
                        n_tiles,
                        rows: rows as usize,
                        kb: blocks as usize,
                        steps: steps as usize,
                        n_slots: n_slots as usize,
                        max_tiles: max_tiles as usize,
                        slot_div,
                    };
                    let sh = DynamicSharedArray::<u32, 16>::get();
                    // SAFETY: the launch contract, a block of PAIR_THREADS with DYN_BYTES of shared memory; the host
                    // guarantees the table was filled for this stack and this slot count.
                    unsafe { down_body::<$R>(o, &mut y, sh) }
                }
            )*
        }

        /// Why there is no launch over pairs for a down of `w`, `None` where there is one.
        fn no_pairs(w: &Gemm32Weight<'_>) -> Option<&'static str> {
            match w {
                $( Gemm32Weight::$weight(w) if offsets_fit(w.buf().len()) => None, )*
                $( Gemm32Weight::$weight(_) )|* => Some("the stack is past a 32-bit byte offset"),
                _ => Some("the weights are neither Q2_0 nor IQ4_NL file blocks"),
            }
        }

        impl DownPairKernels {
            /// The entry of `a.w`'s launch, checked as `g`; a weight [`no_pairs`] names is refused.
            fn launch(
                &self,
                what: &'static str,
                stream: &CudaStream,
                a: Gemm32Args<'_, u16>,
                g: &Gemm32Launch,
            ) -> Result<(), GpuError> {
                let Gemm32Args { w, act, route, y, .. } = a;
                match w {
                    $(
                        Gemm32Weight::$weight(w) => {
                            let prep = self.module.$prepare(LaunchConfig1D::new(
                                g.grid,
                                PAIR_THREADS_U32,
                                DYN_BYTES_U32,
                            ))?;
                            self.module.$entry(
                                stream,
                                &prep,
                                w.buf(),
                                &act.q,
                                &act.d,
                                &route.cols,
                                &route.tiles,
                                &route.n_tiles,
                                g.n_experts,
                                g.rows,
                                g.kb,
                                g.steps,
                                g.act_cols,
                                g.n_slots,
                                g.max_tiles,
                                g.slot_div,
                                y,
                            )?;
                            Ok(())
                        }
                    )*
                    _ => Err(GpuError::shape(what, "no pair launch of these weights")),
                }
            }
        }
    };
}

down_entries! {
    gemm_q2_0_bf16_pair, prepare_gemm_q2_0_bf16_pair: Q2_0Rows, 18 / 2, Q2_0File;
    gemm_iq4nl_bf16_pair, prepare_gemm_iq4nl_bf16_pair: Iq4NlRows, 18 / 1, Iq4NlFile;
}

/// The down's entries over pairs of tiles, loaded into a context.
pub(super) struct DownPairKernels {
    module: pair_down_kernels::LoadedModule,
}

impl DownPairKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<DownPairKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher
        // checks its launch contract.
        let module = unsafe { crate::shared_module!(pair_down_kernels, ctx)? };
        Ok(DownPairKernels { module })
    }
}

impl GemmKernels {
    /// Enqueue a routed down's products as BF16 bits: the bytes of [`Gemm32Kernels::enqueue_gemm32_bf16`] over
    /// `a`, whose slots were routed over `picks` experts, those of the stack and those elsewhere. In the paired
    /// form ([`super::RoutedForm`]) the launch goes over pairs of the table's tiles (`pair_down.rs`).
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_down_bf16(
        &self,
        g32: &Gemm32Kernels,
        stream: &CudaStream,
        a: Gemm32Args<'_, u16>,
        picks: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GemmKernels::enqueue_down_bf16";
        // A table that was never filled has no slots, and either launch's check refuses it by name.
        let n_slots = a.route.filled().unwrap_or(0);
        let form = ("pair launch", no_pairs(&a.w));
        if !self.takes_pairs(WHAT, form, (Some(DOWN_PAIR_MEAN_COLS), n_slots, picks))? {
            return g32.enqueue_gemm32_bf16(stream, a);
        }
        let g = Gemm32Launch::check(WHAT, &a)?;
        self.down_pair.launch(WHAT, stream, a, &g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sum a block can give, by the shift, is the integer's float: bit for bit, `+0` of 0.
    /// Mutant: a shift of 2^23, under which the floats are half a unit apart.
    #[test]
    fn a_shifted_sum_is_the_integers_float() {
        for s in -MOST_SUM..=MOST_SUM {
            let onto = (SHIFT.to_bits() as i32).wrapping_add(s);
            let v = f32::from_bits(onto as u32) - SHIFT;
            assert_eq!(v.to_bits(), (s as f32).to_bits(), "{s}");
        }
    }

    /// A 32-value block's five words cover its file block, for every block of a row: the words [`FileRows::at`]
    /// names, against the block cut out of the bytes. Q2_0's codes too; IQ4_NL looks its codes up by `prmt`, which
    /// runs on a card alone (`gate_gemm --case down_pairs` holds them). Mutants: `at` without the division (Q2_0),
    /// the half taken from the block's place in its step.
    #[test]
    fn a_blocks_words_are_its_file_blocks() {
        fn holds<R: FileRows>(decoded: impl Fn([u32; 5], usize, usize, &[u8])) {
            let blocks = 40usize;
            let bytes: Vec<u8> = (0..blocks / R::HOLDS * R::BYTES)
                .map(|i| (i * 37 + i / 7) as u8)
                .collect();
            let mut padded = bytes.clone();
            padded.resize(bytes.len().next_multiple_of(4), 0);
            let words: Vec<u32> = padded
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            for b in 0..blocks {
                let x = R::at(b as u32) as usize;
                let a = x / 4;
                let five: [u32; 5] = std::array::from_fn(|i| words[a + i]);
                let file = &bytes[b / R::HOLDS * R::BYTES..][..R::BYTES];
                let covered: Vec<u8> = five.iter().flat_map(|w| w.to_le_bytes()).collect();
                assert_eq!(&covered[x % 4..][..R::BYTES], file, "block {b}");
                decoded(five, x, b, file);
            }
        }
        holds::<Q2_0Rows>(|five, x, b, file| {
            let (d, c) = Q2_0Rows::decode(five, x, b);
            assert_eq!(d, u16::from_le_bytes([file[0], file[1]]), "block {b}");
            let codes: Vec<i8> = c
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .map(|v| v as i8)
                .collect();
            let own: Vec<i8> = (32 * (b % 2)..32 * (b % 2) + 32)
                .map(|j| ((file[2 + j / 4] >> (2 * (j % 4))) & 3) as i8 - 1)
                .collect();
            assert_eq!(codes, own, "block {b}");
        });
        holds::<Iq4NlRows>(|_, _, _, _| ());
    }
}
