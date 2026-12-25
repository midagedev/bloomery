//! A draft's NVFP4 matrices on the card ([`Nv4Rows`]) and their W4A16 product over up to
//! [`COLS`] columns: the weight's E2M1 codes and E4M3 block scales read once for every column,
//! dequantized in registers to bf16 and multiplied on the bf16 tensor-core MMA
//! (`mma.m16n8k16 … f32.bf16.bf16.f32`) against the columns rounded once to bf16, F32 sums.
//!
//! # The weight (ModelOpt's W4A16_NVFP4)
//!
//! A matrix of `rows` rows of `k` values is `<stem>.weight` (U8 `[rows, k/2]`, value `2i` in the
//! low nibble of byte `i`, `2i + 1` in its high nibble), `<stem>.weight_scale` (E4M3 `[rows, k/16]`,
//! one unsigned scale a 16-value block) and `<stem>.weight_scale_2` (one F32, the tensor's scale);
//! a value is `e2m1 · scale · tensor scale`. `e2m1 · scale` is exact in bf16 (at most six
//! significant bits, inside bf16's exponent range); the tensor scale multiplies the F32 sum.
//!
//! # The walk
//!
//! A warp owns a tile of [`TILE`] rows and walks its `k` in chunks of [`CHUNK`] values, four MMA
//! steps of 16 a chunk; step `j` of chunk `c` takes the scale block `4c + j` of every row, and in
//! it lane `4g + t` holds values `16j + 4t .. 16j + 4t + 4` of the chunk for rows `g` and `g + 8`
//! (the MMA's k slots `2t, 2t+1, 2t+8, 2t+9`, in that order). The columns are permuted the same
//! way, so every product pairs the weight and column values of one `k`. [`Nv4Rows::pack`] lays a
//! tile-chunk's codes out so lane `ℓ`'s four steps are its 16 bytes at `16ℓ` (one 16-byte load),
//! and its scale bytes as one word a row (byte `j` step `j`'s). [`Cols`] holds the columns as bf16
//! words in the permuted order (the chunk's value `16j + 4t + e` at `16t + 4j + e`), so a lane's
//! values of a chunk are 32 bytes of its column's row. A block is [`WARPS`] warps on adjacent tiles
//! over one span of chunks, so the block's warps read the same column words. A walk with more
//! chunks than its tiles need warps splits them in spans ([`plan`]), each writing its own partial
//! sums, which one launch adds in span order ([`W4a16::enqueue_product`]).
//!
//! # Numeric contract
//!
//! Every (row, column) is `tensor scale · Σ_k w_k · bf16(x_k)` with the products exact and the
//! sums F32 in the tensor core's order inside a step, the steps in `k` order inside a span, the
//! spans in order. The columns' rounding to bf16 (nearest even) is the only rounding past the
//! sums. A pair matrix ([`Nv4Rows::pack_pair`], gate and up interleaved by eight rows) runs
//! `silu(gate) · up` (`elem::silu_mul`) on its F32 sums and writes the result as the next
//! product's columns.
//!
//! Geometry: [`THREADS`] threads a block, a 1 KB code table and a 1 KB scale table in shared
//! memory, built by every block before its walk.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::bf16x2::fma_bf16x2;
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::vector::U32x4;
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;

use crate::{GpuError, launch_u32};

const WHAT: &str = "dspark::w4a16";

/// Rows of one warp's tile: the MMA's 16.
pub const TILE: usize = 16;
/// Values of one chunk of the walk: four MMA steps of 16, one scale block each.
pub const CHUNK: usize = 64;
/// Values a scale covers.
pub const BLOCK: usize = 16;
/// Warps of a block, on adjacent tiles.
pub const WARPS: usize = 4;
/// Threads of a block.
pub const THREADS: u32 = 128;
/// The most columns one product takes: two MMA column groups of 8.
pub const COLS: usize = 16;
/// Columns of one MMA.
const GROUP: usize = 8;
/// Code words of one tile-chunk: 16 rows of 64 four-bit values.
const CODE_WORDS: usize = TILE * CHUNK / 8;
/// Scale words of one tile-chunk: one a row, a byte a step.
const SCALE_WORDS: usize = TILE;
/// Warps a launch aims for before it splits its chunks into spans: enough loads in flight to
/// keep the card's memory busy at a few warps a multiprocessor.
const TARGET_WARPS: usize = 1536;
/// The fewest chunks a span walks.
const MIN_SPAN: usize = 4;

// The entries' launch bounds and contracts spell the block out.
const _: () = assert!(THREADS as usize == WARPS * 32 && COLS == 2 * GROUP);

/// The chunk-local position of value `v < CHUNK` in a column's permuted chunk (module doc).
#[inline(always)]
const fn col_slot(v: usize) -> usize {
    16 * ((v % 16) / 4) + 4 * (v / 16) + v % 4
}

/// Bf16 bits of the E2M1 code `nib` (its sign bit 3).
#[inline(always)]
const fn e2m1_bf16(nib: u32) -> u32 {
    let mag = nib & 7;
    let bits = if mag >= 2 {
        (((mag >> 1) + 126) << 7) | ((mag & 1) << 6)
    } else if mag == 1 {
        0x3F00
    } else {
        0
    };
    bits | ((nib & 8) << 12)
}

/// The UE4M3 scale byte `b` (bit 7 clear: the load refuses the rest) as f32.
#[inline(always)]
fn ue4m3_f32(b: u32) -> f32 {
    let (e, mm) = ((b >> 3) & 15, b & 7);
    if e >= 1 {
        f32::from_bits(((e + 120) << 23) | (mm << 20))
    } else {
        mm as f32 * (1.0 / 512.0)
    }
}

#[cuda_module]
mod w4a16_kernels {
    use super::*;

    /// Both tables into shared memory, then the block's barrier: `code[b]` the bf16 pair of
    /// byte `b`'s two codes (the low nibble in the low half), `scale[b]` scale byte `b`'s bf16
    /// twice.
    ///
    /// # Safety
    /// [`THREADS`] converged threads; `code` and `scale` the block's 256-word tables.
    #[inline(always)]
    unsafe fn tables(code: *mut u32, scale: *mut u32) {
        let tid = thread::threadIdx_x() as usize;
        let mut b = tid;
        while b < 256 {
            let v = b as u32;
            let s = ue4m3_f32(v & 0x7F).to_bits() >> 16;
            // SAFETY: b < 256, the tables' length; each word written by one thread.
            unsafe {
                *code.add(b) = e2m1_bf16(v & 15) | (e2m1_bf16(v >> 4) << 16);
                *scale.add(b) = s | (s << 16);
            }
            b += THREADS as usize;
        }
        thread::sync_threads();
    }

    /// One chunk's operands a lane holds: its 16 code bytes, its rows' scale words, and its
    /// columns' 16 bf16 values of each column group.
    #[derive(Clone, Copy)]
    struct Chunk {
        w: [u32; 4],
        s: [u32; 2],
        x0: [u32; 8],
        x1: [u32; 8],
    }

    /// Chunk `c` of tile `tile` for lane `(g, t)`: `groups` column groups, a column past `m`
    /// read as the last column (its sums are not stored).
    ///
    /// # Safety
    /// The launch's checked lengths: `w` holds the tile's chunk, `s` its scale words, `x` the
    /// columns' chunk of `groups · 8` columns.
    #[allow(
        clippy::too_many_arguments,
        reason = "device body: the walk's indices (rust-quality R8)"
    )]
    #[inline(always)]
    unsafe fn fetch(
        (w, s, x): (&[u32], &[u32], &[u16]),
        tile_chunk: usize,
        c: usize,
        (g, t, lane): (usize, usize, usize),
        (m, groups, k): (usize, usize, usize),
    ) -> Chunk {
        // SAFETY: the caller's lengths bound each index (`tile_chunk < tiles · chunks`, lane < 32,
        // g + 8 < 16, a column below `groups · 8`, `c < chunks`).
        unsafe {
            let wv = (*w
                .as_ptr()
                .add(tile_chunk * CODE_WORDS + 4 * lane)
                .cast::<U32x4>())
            .0;
            let sb = tile_chunk * SCALE_WORDS;
            let sv = [*s.get_unchecked(sb + g), *s.get_unchecked(sb + g + 8)];
            let col = |grp: usize| {
                let mut j = grp * GROUP + g;
                if j >= m {
                    j = m - 1;
                }
                let at = j * k + c * CHUNK + 16 * t;
                let lo = (*x.as_ptr().add(at).cast::<U32x4>()).0;
                let hi = (*x.as_ptr().add(at + 8).cast::<U32x4>()).0;
                [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
            };
            let x0 = col(0);
            let x1 = if groups > 1 { col(1) } else { x0 };
            Chunk {
                w: wv,
                s: sv,
                x0,
                x1,
            }
        }
    }

    /// One MMA step `j` of `ch`: the four code bytes of word `w` dequantized and scaled, then
    /// multiplied into each column group's sums.
    ///
    /// # Safety
    /// `code` and `scale` the block's built tables; every lane of the warp converged.
    #[inline(always)]
    unsafe fn step(
        (code, scale): (*const u32, *const u32),
        (w, s0, s1): (u32, u32, u32),
        (b0, b1): ([u32; 2], [u32; 2]),
        groups: usize,
        acc: &mut [[f32; 4]; 2],
    ) {
        // SAFETY: every index is a byte, below the tables' 256 words.
        let (sg, sg8, c0, c1, c2, c3) = unsafe {
            (
                *scale.add((s0 & 0xFF) as usize),
                *scale.add((s1 & 0xFF) as usize),
                *code.add((w & 0xFF) as usize),
                *code.add(((w >> 8) & 0xFF) as usize),
                *code.add(((w >> 16) & 0xFF) as usize),
                *code.add((w >> 24) as usize),
            )
        };
        let a = [
            fma_bf16x2(c0, sg, 0),
            fma_bf16x2(c1, sg8, 0),
            fma_bf16x2(c2, sg, 0),
            fma_bf16x2(c3, sg8, 0),
        ];
        // SAFETY: the caller's converged warp.
        unsafe {
            acc[0] = mma_m16n8k16_f32_bf16(acc[0], a, b0);
            if groups > 1 {
                acc[1] = mma_m16n8k16_f32_bf16(acc[1], a, b1);
            }
        }
    }

    /// A chunk's four steps into `acc`.
    ///
    /// # Safety
    /// As [`step`].
    #[inline(always)]
    unsafe fn chunk(
        tabs: (*const u32, *const u32),
        ch: &Chunk,
        groups: usize,
        acc: &mut [[f32; 4]; 2],
    ) {
        let (s0, s1) = (ch.s[0], ch.s[1]);
        // SAFETY: the caller's tables and warp.
        unsafe {
            step(
                tabs,
                (ch.w[0], s0, s1),
                ([ch.x0[0], ch.x0[1]], [ch.x1[0], ch.x1[1]]),
                groups,
                acc,
            );
            step(
                tabs,
                (ch.w[1], s0 >> 8, s1 >> 8),
                ([ch.x0[2], ch.x0[3]], [ch.x1[2], ch.x1[3]]),
                groups,
                acc,
            );
            step(
                tabs,
                (ch.w[2], s0 >> 16, s1 >> 16),
                ([ch.x0[4], ch.x0[5]], [ch.x1[4], ch.x1[5]]),
                groups,
                acc,
            );
            step(
                tabs,
                (ch.w[3], s0 >> 24, s1 >> 24),
                ([ch.x0[6], ch.x0[7]], [ch.x1[6], ch.x1[7]]),
                groups,
                acc,
            );
        }
    }

    /// Tile `tile`'s sums over chunks `c0 .. c1`, two chunks' loads ahead of the MMA.
    ///
    /// # Safety
    /// As [`fetch`] and [`chunk`]; `c0 < c1 <= chunks`.
    #[allow(
        clippy::too_many_arguments,
        reason = "device body: the walk's operands (rust-quality R8)"
    )]
    #[inline(always)]
    unsafe fn walk(
        ops: (&[u32], &[u32], &[u16]),
        tabs: (*const u32, *const u32),
        (tile, chunks, c0, c1): (usize, usize, usize, usize),
        lane3: (usize, usize, usize),
        cols: (usize, usize, usize),
    ) -> [[f32; 4]; 2] {
        let mut acc = [[0.0f32; 4]; 2];
        let groups = cols.1;
        let last = c1 - 1;
        let at = |c: usize| tile * chunks + c;
        // SAFETY: every chunk loaded is in c0 ..= last.
        unsafe {
            let mut p0 = fetch(ops, at(c0), c0, lane3, cols);
            let n1 = if c0 < last { c0 + 1 } else { last };
            let mut p1 = fetch(ops, at(n1), n1, lane3, cols);
            let mut c = c0;
            while c < c1 {
                let n2 = if c + 2 <= last { c + 2 } else { last };
                let p2 = fetch(ops, at(n2), n2, lane3, cols);
                chunk(tabs, &p0, groups, &mut acc);
                p0 = p1;
                p1 = p2;
                c += 1;
            }
        }
        acc
    }

    /// `y = w · x` over `m <= 16` columns (module doc): a block is [`WARPS`] tiles of `w`'s
    /// `n` rows over span `blockIdx / row_blocks` of `per_span` chunks. One span writes its sums
    /// times `gs0` to `y0` (rows below `n0`) and times `gs1` to `y1` (the rest), token-major
    /// (`y0[col · n0 + row]`, `y1[col · (n − n0) + row − n0]`); more write their raw sums to
    /// `part[(span · m + col) · n + row]`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, block = (128, 1, 1))]
    pub fn w4a16_product(
        w: &[u32],
        s: &[u32],
        x: &[u16],
        gs0: f32,
        gs1: f32,
        n: u32,
        n0: u32,
        k: u32,
        m: u32,
        per_span: u32,
        spans: u32,
        row_blocks: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut part: DisjointSlice<f32>,
    ) {
        static mut CODE: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<u32, 256> = SharedArray::UNINIT;
        // SAFETY: the block's own tables, reached only through these pointers.
        let (code, scale) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut CODE),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        // SAFETY: the launch contract's 128 converged threads.
        unsafe { tables(code, scale) };
        let block = thread::blockIdx_x() as usize;
        let (rb, span) = (block % row_blocks as usize, block / row_blocks as usize);
        let tile = rb * WARPS + thread::threadIdx_x() as usize / 32;
        let (n, n0, k, m) = (n as usize, n0 as usize, k as usize, m as usize);
        let (chunks, tiles) = (k / CHUNK, n / TILE);
        let per = per_span as usize;
        let c0 = span * per;
        let c1 = if c0 + per < chunks { c0 + per } else { chunks };
        if tile >= tiles || c0 >= c1 {
            return; // warp-uniform
        }
        let lane = warp::lane_id() as usize;
        let (g, t) = (lane / 4, lane & 3);
        let groups = if m > GROUP { 2 } else { 1 };
        // SAFETY: the host-checked lengths: w and s hold `tiles · chunks` tile-chunks, x holds
        // `groups · 8` columns of `k / 2` words; the tables are built.
        let acc = unsafe {
            walk(
                (w, s, x),
                (code.cast_const(), scale.cast_const()),
                (tile, chunks, c0, c1),
                (g, t, lane),
                (m, groups, k),
            )
        };
        let spans = spans as usize;
        let mut grp = 0usize;
        while grp < groups {
            let a = acc[grp];
            let mut i = 0usize;
            while i < 4 {
                let row = tile * TILE + g + 8 * (i / 2);
                let col = grp * GROUP + 2 * t + (i & 1);
                if col < m {
                    // SAFETY: row < n and col < m, below each output's host-checked length;
                    // one lane owns each (row, col) of this span.
                    unsafe {
                        if spans == 1 {
                            if row < n0 {
                                *y0.get_unchecked_mut(col * n0 + row) = gs0 * a[i];
                            } else {
                                *y1.get_unchecked_mut(col * (n - n0) + row - n0) = gs1 * a[i];
                            }
                        } else {
                            *part.get_unchecked_mut((span * m + col) * n + row) = a[i];
                        }
                    }
                }
                i += 1;
            }
            grp += 1;
        }
    }

    /// The spans' sums of [`w4a16_product`] added in span order, times `gs0` or `gs1`, into
    /// `y0` and `y1` as one span writes them: one thread an output value.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn w4a16_sum(
        part: &[f32],
        gs0: f32,
        gs1: f32,
        n: u32,
        n0: u32,
        m: u32,
        spans: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let (n, n0, m) = (n as usize, n0 as usize, m as usize);
        if i >= n * m {
            return;
        }
        let (col, row) = (i / n, i % n);
        let mut acc = 0.0f32;
        let mut sp = 0usize;
        while sp < spans as usize {
            // SAFETY: (sp · m + col) · n + row < spans · m · n, the host-checked length.
            acc += unsafe { *part.get_unchecked((sp * m + col) * n + row) };
            sp += 1;
        }
        // SAFETY: as the product's single-span store; one thread an output value.
        unsafe {
            if row < n0 {
                *y0.get_unchecked_mut(col * n0 + row) = gs0 * acc;
            } else {
                *y1.get_unchecked_mut(col * (n - n0) + row - n0) = gs1 * acc;
            }
        }
    }

    /// `act = silu(gate) · up` of a pair matrix (module doc) over `m <= 16` columns of `x`: tile
    /// `T`'s rows `0..8` are gate rows `8T..8T + 8`, rows `8..16` the same up rows. The result is
    /// written as bf16 columns of `n / 2` values in the permuted order ([`Cols`]), one span.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, block = (128, 1, 1))]
    pub fn w4a16_gate_up(
        w: &[u32],
        s: &[u32],
        x: &[u16],
        gs_gate: f32,
        gs_up: f32,
        n: u32,
        k: u32,
        m: u32,
        mut act: DisjointSlice<u16>,
    ) {
        static mut CODE: SharedArray<u32, 256> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<u32, 256> = SharedArray::UNINIT;
        // SAFETY: the block's own tables, reached only through these pointers.
        let (code, scale) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut CODE),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        // SAFETY: the launch contract's 128 converged threads.
        unsafe { tables(code, scale) };
        let tile = thread::blockIdx_x() as usize * WARPS + thread::threadIdx_x() as usize / 32;
        let (n, k, m) = (n as usize, k as usize, m as usize);
        let (chunks, tiles) = (k / CHUNK, n / TILE);
        if tile >= tiles {
            return; // warp-uniform
        }
        let lane = warp::lane_id() as usize;
        let (g, t) = (lane / 4, lane & 3);
        let groups = if m > GROUP { 2 } else { 1 };
        // SAFETY: as w4a16_product's.
        let acc = unsafe {
            walk(
                (w, s, x),
                (code.cast_const(), scale.cast_const()),
                (tile, chunks, 0, chunks),
                (g, t, lane),
                (m, groups, k),
            )
        };
        let inter = n / 2;
        let v = tile * 8 + g;
        let at = (v / CHUNK) * CHUNK + col_slot(v % CHUNK);
        let mut grp = 0usize;
        while grp < groups {
            let a = acc[grp];
            let mut i = 0usize;
            while i < 2 {
                let col = grp * GROUP + 2 * t + i;
                if col < m {
                    let y = crate::elem::silu_mul(gs_gate * a[i], gs_up * a[2 + i]);
                    // SAFETY: col < m and at < inter, below the host-checked `m · inter`; one
                    // lane owns each value.
                    unsafe {
                        *act.get_unchecked_mut(col * inter + at) =
                            (cvt_bf16x2_f32(y, 0.0) & 0xFFFF) as u16;
                    }
                }
                i += 1;
            }
            grp += 1;
        }
    }

    /// `m` token-major f32 rows of `k` values into bf16 columns in the permuted order
    /// ([`Cols`]): one thread a pair of values.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn w4a16_cols(x: &[f32], k: u32, m: u32, mut y: DisjointSlice<u16>) {
        let i = thread::index_1d().get();
        let (k, m) = (k as usize, m as usize);
        let pairs = k / 2;
        if i >= m * pairs {
            return;
        }
        let (col, p) = (i / pairs, 2 * (i % pairs));
        let (c, r) = (p / CHUNK, p % CHUNK);
        // The permuted slot r = 16t + 4j + e holds chunk value 16j + 4t + e, and r + 1 the next.
        let v = 16 * ((r % 16) / 4) + 4 * (r / 16) + r % 4;
        let src = col * k + c * CHUNK + v;
        // SAFETY: src + 1 < m · k, the host-checked length (v even, below CHUNK).
        let (a, b) = unsafe { (*x.get_unchecked(src), *x.get_unchecked(src + 1)) };
        let word = cvt_bf16x2_f32(a, b);
        let dst = col * k + p;
        // SAFETY: dst + 1 < m · k, the host-checked length; one thread a pair.
        unsafe {
            *y.get_unchecked_mut(dst) = (word & 0xFFFF) as u16;
            *y.get_unchecked_mut(dst + 1) = (word >> 16) as u16;
        }
    }
}

/// A ModelOpt NVFP4 matrix as stored (module doc): `rows` rows of `k` values, row `r`'s codes
/// at `codes[r · k/2 ..]` and its scales at `scales[r · k/16 ..]`, and the tensor scale.
#[derive(Clone, Copy)]
pub struct Nv4Matrix<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub scale: f32,
    pub rows: usize,
    pub k: usize,
}

impl<'a> Nv4Matrix<'a> {
    /// The matrix over `codes` and `scales`, their lengths checked against `rows` rows of `k`
    /// and refused by name otherwise.
    pub fn new(
        (codes, scales, scale): (&'a [u8], &'a [u8], f32),
        rows: usize,
        k: usize,
    ) -> Result<Nv4Matrix<'a>, GpuError> {
        if !scale.is_finite()
            || !k.is_multiple_of(BLOCK)
            || codes.len() != rows * k / 2
            || scales.len() != rows * k / BLOCK
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} code and {} scale bytes (tensor scale {scale}) for {rows} rows of {k}: {} and {} wanted, finite scale",
                    codes.len(),
                    scales.len(),
                    rows * k / 2,
                    rows * k / BLOCK
                ),
            ));
        }
        Ok(Nv4Matrix {
            codes,
            scales,
            scale,
            rows,
            k,
        })
    }

    /// Row `r`'s code and scale bytes.
    fn row(&self, r: usize) -> Result<Nv4Row<'a>, GpuError> {
        if r >= self.rows {
            return Err(GpuError::shape(
                WHAT,
                format!("row {r} of a matrix of {} rows", self.rows),
            ));
        }
        let (c, e) = (self.k / 2, self.k / BLOCK);
        Ok((
            &self.codes[r * c..(r + 1) * c],
            &self.scales[r * e..(r + 1) * e],
        ))
    }
}

/// An NVFP4 matrix quantized at load ([`Nv4Owned::from_bf16`]), its parts as ModelOpt stores them.
pub struct Nv4Owned {
    codes: Vec<u8>,
    scales: Vec<u8>,
    scale: f32,
    rows: usize,
    k: usize,
}

/// Row `r` of a matrix into a slice of a row's values, read by many threads at once.
pub type RowInto<'a> = dyn Fn(usize, &mut [f32]) -> Result<(), GpuError> + Sync + 'a;

/// The scale codes a block tries, from the least that holds its greatest value down: eight are an
/// octave, and past half of it the clipped value costs more than the others gain.
const SCALE_TRIES: u8 = 8;

/// The E2M1 code nearest `a >= 0`, and its value.
#[inline(always)]
fn e2m1_near(a: f32) -> (u8, f32) {
    if a < 2.0 {
        let q = (2.0 * a + 0.5) as u8;
        (q, 0.5 * f32::from(q))
    } else if a < 4.0 {
        let q = (a + 0.5) as u8;
        (q + 2, f32::from(q))
    } else {
        let q = (0.5 * a + 0.5) as u8;
        let q = if q > 3 { 3 } else { q };
        (q + 4, 2.0 * f32::from(q))
    }
}

/// The least UE4M3 scale byte whose value is at least `v > 0`, the greatest scale past it.
#[inline(always)]
fn scale_over(v: f32) -> u8 {
    let b = if v >= 1.0 / 64.0 {
        ((v.to_bits() + 0xF_FFFF) >> 20) - (120 << 3)
    } else {
        (v * 512.0).ceil() as u32
    };
    b.clamp(1, 0x7E) as u8
}

/// One block's scale byte and codes, `v` in units of the tensor scale: of [`SCALE_TRIES`] scales, the
/// one of the least squared error.
fn quantize_block(v: &[f32; BLOCK]) -> (u8, [u8; BLOCK / 2]) {
    let top = v.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 6.0;
    if top == 0.0 {
        return (0, [0; BLOCK / 2]);
    }
    let hold = scale_over(top);
    let mut best = (f32::INFINITY, 0u8);
    for b in hold.saturating_sub(SCALE_TRIES - 1).max(1)..=hold {
        let s = ue4m3_host(b);
        let inv = 1.0 / s;
        let mut err = 0.0f32;
        for x in v {
            let a = x.abs() * inv;
            let d = a - e2m1_near(a).1;
            err += d * d;
        }
        err *= s * s;
        if err <= best.0 {
            best = (err, b);
        }
    }
    let inv = 1.0 / ue4m3_host(best.1);
    let mut codes = [0u8; BLOCK / 2];
    for (i, x) in v.iter().enumerate() {
        let c = e2m1_near(x.abs() * inv).0 | (u8::from(x.is_sign_negative()) << 3);
        codes[i / 2] |= c << (4 * (i % 2));
    }
    (best.1, codes)
}

impl Nv4Owned {
    /// [`Nv4Owned::from_rows`] of `rows` rows of `k` values that lie in memory as bf16; a length that
    /// is not `rows · k` is refused by name. Load-time only.
    pub fn from_bf16(bits: &[u16], rows: usize, k: usize) -> Result<Nv4Owned, GpuError> {
        if k == 0 || !k.is_multiple_of(BLOCK) || bits.len() != rows * k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} values for {rows} rows of {k}: an NVFP4 row runs in blocks of {BLOCK}",
                    bits.len()
                ),
            ));
        }
        Nv4Owned::from_rows(rows, k, &|r, out| {
            for (v, &b) in out.iter_mut().zip(&bits[r * k..(r + 1) * k]) {
                *v = f32::from_bits(u32::from(b) << 16);
            }
            Ok(())
        })
    }

    /// `rows` rows of `k` values quantized on the host's pool, `k` a multiple of 16: the tensor scale
    /// puts the greatest value at the top of the block scales, and each block takes the scale of the
    /// least squared error. `row` reads each row twice, the greatest value first, so the host holds a
    /// row a thread beside the codes and never the matrix. A row that does not read and a value that
    /// is not finite are refused by name. Load-time only.
    pub fn from_rows(rows: usize, k: usize, row: &RowInto<'_>) -> Result<Nv4Owned, GpuError> {
        if k == 0 || !k.is_multiple_of(BLOCK) {
            return Err(GpuError::shape(
                WHAT,
                format!("rows of {k} values: an NVFP4 row runs in blocks of {BLOCK}"),
            ));
        }
        let refused: std::sync::Mutex<Option<GpuError>> = std::sync::Mutex::new(None);
        let refuse = |e: GpuError| {
            refused
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_or_insert(e);
        };
        let taken = || {
            refused
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .map_or(Ok(()), Err)
        };
        let top = std::sync::atomic::AtomicU32::new(0);
        threads::pool().for_each_chunk(rows, |range| {
            let mut v = vec![0.0f32; k];
            let mut most = 0u32;
            for r in range {
                if let Err(e) = row(r, &mut v) {
                    return refuse(e);
                }
                most = v.iter().fold(most, |m, x| m.max(x.to_bits() & 0x7FFF_FFFF));
            }
            top.fetch_max(most, std::sync::atomic::Ordering::Relaxed);
        });
        taken()?;
        let top = f32::from_bits(top.into_inner());
        if !top.is_finite() {
            return Err(GpuError::shape(
                WHAT,
                format!("{rows} rows of {k} hold a value that is not finite"),
            ));
        }
        let scale = if top == 0.0 {
            1.0
        } else {
            top / (6.0 * ue4m3_host(0x7E))
        };
        let inv = 1.0 / scale;
        type Part = (usize, Vec<u8>, Vec<u8>);
        let parts: std::sync::Mutex<Vec<Part>> = std::sync::Mutex::new(Vec::new());
        threads::pool().for_each_chunk(rows, |range| {
            let first = range.start;
            let mut codes = Vec::with_capacity(range.len() * k / 2);
            let mut scales = Vec::with_capacity(range.len() * k / BLOCK);
            let mut values = vec![0.0f32; k];
            for r in range {
                if let Err(e) = row(r, &mut values) {
                    return refuse(e);
                }
                for blk in values.as_chunks::<BLOCK>().0 {
                    let (s, c) = quantize_block(&blk.map(|x| x * inv));
                    scales.push(s);
                    codes.extend(c);
                }
            }
            parts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((first, codes, scales));
        });
        taken()?;
        let mut parts = parts
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        parts.sort_by_key(|p| p.0);
        let mut out = Nv4Owned {
            codes: Vec::with_capacity(rows * k / 2),
            scales: Vec::with_capacity(rows * k / BLOCK),
            scale,
            rows,
            k,
        };
        for (_, c, s) in parts {
            out.codes.extend(c);
            out.scales.extend(s);
        }
        Ok(out)
    }

    /// The matrix, for a pack.
    pub fn matrix(&self) -> Result<Nv4Matrix<'_>, GpuError> {
        Nv4Matrix::new((&self.codes, &self.scales, self.scale), self.rows, self.k)
    }
}

/// One row of a ModelOpt NVFP4 matrix as stored: its `k / 2` code bytes and `k / 16` scale bytes.
pub type Nv4Row<'a> = (&'a [u8], &'a [u8]);

/// An NVFP4 matrix in the walk's layout on the host ([`Nv4Rows::pack`] and its kin), what
/// [`Nv4Rows::upload`] puts on the card.
pub struct Packed {
    w: Vec<u32>,
    s: Vec<u32>,
    rows: usize,
    k: usize,
    scale: [f32; 2],
    split: usize,
    pair: bool,
}

/// An NVFP4 matrix on the card in the walk's layout (module doc): `rows` rows of `k` values,
/// `rows` a multiple of [`TILE`] and `k` of [`CHUNK`].
pub struct Nv4Rows {
    /// The tile-chunks' code words, tile after tile, a tile's chunks in `k` order.
    w: DeviceBuffer<u32>,
    /// The tile-chunks' scale words in the same order.
    s: DeviceBuffer<u32>,
    rows: usize,
    k: usize,
    /// The tensor scales: rows below `split` take the first, the rest the second; a pair
    /// matrix's gate's, then its up's.
    scale: [f32; 2],
    split: usize,
    /// Gate and up interleaved by eight rows ([`Nv4Rows::pack_pair`]).
    pair: bool,
}

impl Nv4Rows {
    /// The bytes [`Nv4Rows`] of `rows` rows of `k` values holds on the card.
    #[must_use]
    pub fn bytes_at(rows: usize, k: usize) -> u64 {
        (rows * k / 2 + rows * k / BLOCK) as u64
    }

    /// The card bytes this matrix holds: its codes, then its scales.
    #[must_use]
    pub fn buffers(&self) -> [u64; 2] {
        [self.w.num_bytes() as u64, self.s.num_bytes() as u64]
    }

    /// Rows, then values a row.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.k)
    }

    /// Whether this is one matrix under one scale: neither a stack nor a pair.
    #[must_use]
    pub fn single(&self) -> bool {
        !self.pair && self.split == self.rows
    }

    /// `m`'s rows in the walk's layout, row `r` the matrix's row `pick(r)`. A shape off the
    /// walk's multiples and a scale byte UE4M3 does not define as a scale (bit 7 set, or `0x7F`)
    /// are refused by name.
    pub fn pack(
        m: &Nv4Matrix<'_>,
        pick: &(dyn Fn(usize) -> usize + Sync),
    ) -> Result<Packed, GpuError> {
        let (w, s) = tiles(m.rows, m.k, &|r| m.row(pick(r)))?;
        Ok(Packed {
            w,
            s,
            rows: m.rows,
            k: m.k,
            scale: [m.scale; 2],
            split: m.rows,
            pair: false,
        })
    }

    /// `a`'s rows (row `r` its row `pick(r)`) over `b`'s, each under its own tensor scale: one
    /// walk whose rows below `a.rows` go to a product's first output ([`Out::Two`]). Both of
    /// `k` values, `a.rows` a multiple of [`TILE`].
    pub fn pack_stack(
        (a, pick): (&Nv4Matrix<'_>, &(dyn Fn(usize) -> usize + Sync)),
        b: &Nv4Matrix<'_>,
    ) -> Result<Packed, GpuError> {
        if a.k != b.k || !a.rows.is_multiple_of(TILE) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} rows of {} over {} rows of {}: one width, the first rows a multiple of {TILE}",
                    a.rows, a.k, b.rows, b.k
                ),
            ));
        }
        let (w, s) = tiles(a.rows + b.rows, a.k, &|r| {
            if r < a.rows {
                a.row(pick(r))
            } else {
                b.row(r - a.rows)
            }
        })?;
        Ok(Packed {
            w,
            s,
            rows: a.rows + b.rows,
            k: a.k,
            scale: [a.scale, b.scale],
            split: a.rows,
            pair: false,
        })
    }

    /// A pair matrix of `gate` and `up` (one shape, rows a multiple of 8): tile `T` the gate rows
    /// `8T..8T + 8`, then the same up rows.
    pub fn pack_pair(gate: &Nv4Matrix<'_>, up: &Nv4Matrix<'_>) -> Result<Packed, GpuError> {
        let inter = gate.rows;
        if (up.rows, up.k) != (inter, gate.k) || !inter.is_multiple_of(TILE / 2) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a pair of {inter} gate rows of {} and {} up rows of {}: one shape, rows a \
                     multiple of {}",
                    gate.k,
                    up.rows,
                    up.k,
                    TILE / 2
                ),
            ));
        }
        let (w, s) = tiles(2 * inter, gate.k, &|r| {
            let (tile, i) = (r / TILE, r % TILE);
            if i < TILE / 2 {
                gate.row(tile * 8 + i)
            } else {
                up.row(tile * 8 + i - 8)
            }
        })?;
        Ok(Packed {
            w,
            s,
            rows: 2 * inter,
            k: gate.k,
            scale: [gate.scale, up.scale],
            split: 2 * inter,
            pair: true,
        })
    }

    /// `packed` on the card.
    pub fn upload(stream: &CudaStream, packed: &Packed) -> Result<Nv4Rows, GpuError> {
        Ok(Nv4Rows {
            w: DeviceBuffer::from_host(stream, &packed.w)?,
            s: DeviceBuffer::from_host(stream, &packed.s)?,
            rows: packed.rows,
            k: packed.k,
            scale: packed.scale,
            split: packed.split,
            pair: packed.pair,
        })
    }
}

/// The code and scale words of `rows` rows of `k` values in the walk's layout, row `r` read by
/// `row(r)` (module doc), refused by name as [`Nv4Rows::pack`] refuses.
fn tiles<'a>(
    rows: usize,
    k: usize,
    row: &dyn Fn(usize) -> Result<Nv4Row<'a>, GpuError>,
) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
    if rows == 0 || !rows.is_multiple_of(TILE) || k == 0 || !k.is_multiple_of(CHUNK) {
        return Err(GpuError::shape(
            WHAT,
            format!("{rows} rows of {k}: rows a multiple of {TILE}, k of {CHUNK}"),
        ));
    }
    let chunks = k / CHUNK;
    let tiles = rows / TILE;
    let mut w = vec![0u32; tiles * chunks * CODE_WORDS];
    let mut s = vec![0u32; tiles * chunks * SCALE_WORDS];
    let mut tile_rows: Vec<Nv4Row<'a>> = Vec::with_capacity(TILE);
    for tile in 0..tiles {
        tile_rows.clear();
        for r in 0..TILE {
            let (q, e) = row(tile * TILE + r)?;
            if q.len() != k / 2 || e.len() != k / BLOCK {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "row {} holds {} code and {} scale bytes; {} and {} wanted",
                        tile * TILE + r,
                        q.len(),
                        e.len(),
                        k / 2,
                        k / BLOCK
                    ),
                ));
            }
            if let Some(bad) = e.iter().find(|&&b| b & 0x80 != 0 || b == 0x7F) {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "row {}: scale byte {bad:#04x} is not a UE4M3 scale",
                        tile * TILE + r
                    ),
                ));
            }
            tile_rows.push((q, e));
        }
        for c in 0..chunks {
            let tc = tile * chunks + c;
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for j in 0..4 {
                    // Values 16j + 4t .. + 4 of the chunk: bytes 8j + 2t and 8j + 2t + 1.
                    let byte =
                        |r: usize, b: usize| u32::from(tile_rows[r].0[32 * c + 8 * j + 2 * t + b]);
                    w[tc * CODE_WORDS + 4 * lane + j] = byte(g, 0)
                        | (byte(g + 8, 0) << 8)
                        | (byte(g, 1) << 16)
                        | (byte(g + 8, 1) << 24);
                }
            }
            for (r, (_, e)) in tile_rows.iter().enumerate() {
                let b = &e[4 * c..4 * c + 4];
                s[tc * SCALE_WORDS + r] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
    Ok((w, s))
}

/// Up to [`COLS`] columns of `k` values as bf16 words in the walk's permuted order (module doc),
/// a product's input.
pub struct Cols {
    pub buf: DeviceBuffer<u16>,
    pub k: usize,
}

impl Cols {
    /// Zeroed room for [`COLS`] columns of `k` values.
    pub fn new(stream: &CudaStream, k: usize) -> Result<Cols, GpuError> {
        if k == 0 || !k.is_multiple_of(CHUNK) {
            return Err(GpuError::shape(
                WHAT,
                format!("columns of {k}: a multiple of {CHUNK}"),
            ));
        }
        Ok(Cols {
            buf: DeviceBuffer::zeroed(stream, COLS * k)?,
            k,
        })
    }

    /// The bytes [`Cols::new`] allocates.
    #[must_use]
    pub fn bytes_at(k: usize) -> u64 {
        (COLS * k * 2) as u64
    }
}

/// Where a product's values go, token-major: every row to one buffer, or a stacked matrix's
/// ([`Nv4Rows::pack_stack`]) first rows to `y0` and the rest to `y1`.
pub enum Out<'a> {
    One(&'a mut DeviceBuffer<f32>),
    Two {
        y0: &'a mut DeviceBuffer<f32>,
        y1: &'a mut DeviceBuffer<f32>,
    },
}

/// The spans a product of `rows` rows of `k` splits its chunks into, and the chunks of each:
/// one span until its tiles' warps fall short of [`TARGET_WARPS`], spans of at least
/// [`MIN_SPAN`] chunks.
#[must_use]
pub fn plan(rows: usize, k: usize) -> (usize, usize) {
    let (tiles, chunks) = (rows / TILE, k / CHUNK);
    let want = TARGET_WARPS.div_ceil(tiles.max(1));
    let most = (chunks / MIN_SPAN).max(1);
    let spans = want.clamp(1, most);
    let per = chunks.div_ceil(spans);
    (chunks.div_ceil(per), per)
}

/// Partial-sum floats a product of `rows` rows of `k` over `m` columns needs.
#[must_use]
pub fn part_len(rows: usize, k: usize, m: usize) -> usize {
    match plan(rows, k) {
        (1, _) => 0,
        (spans, _) => spans * m * rows,
    }
}

/// The loaded module and the spans' partial sums. Owns no stream: each enqueue takes the
/// engine stream.
pub struct W4a16 {
    module: w4a16_kernels::LoadedModule,
    part: DeviceBuffer<f32>,
    /// The second output of a product that has none.
    spare: DeviceBuffer<f32>,
}

impl W4a16 {
    /// Load this file's device bundle into `ctx`, with `part` floats of partial sums (the most
    /// any of its products needs, [`part_len`]). Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        part: usize,
    ) -> Result<W4a16, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above;
        // the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(w4a16_kernels, ctx)? };
        Ok(W4a16 {
            module,
            part: DeviceBuffer::zeroed(stream, part.max(1))?,
            spare: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    /// The bytes [`W4a16::load`] allocates for `part` floats.
    #[must_use]
    pub fn bytes_at(part: usize) -> u64 {
        (4 * (part.max(1) + 1)) as u64
    }

    /// The card bytes this owner holds.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.part.num_bytes() + self.spare.num_bytes()) as u64
    }

    /// `m` token-major rows of `x` (`m · cols.k` values) into `cols`. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_cols(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        m: usize,
        cols: &mut Cols,
    ) -> Result<(), GpuError> {
        let k = cols.k;
        if m == 0 || m > COLS || x.len() < m * k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} columns of {k} from {} values; 1..={COLS} columns",
                    x.len()
                ),
            ));
        }
        let pairs = m * k / 2;
        let grid = launch_u32(WHAT, "grid", pairs.div_ceil(256))?;
        let prep = self
            .module
            .prepare_w4a16_cols(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.w4a16_cols(
            stream,
            &prep,
            x,
            launch_u32(WHAT, "k", k)?,
            launch_u32(WHAT, "m", m)?,
            &mut cols.buf,
        )?;
        Ok(())
    }

    /// `y = w · x` over `x`'s first `m` columns into `out` (module doc): one launch, and one
    /// more that adds the spans' sums where [`plan`] splits the walk. A pair matrix, a width
    /// that is not the columns', `m` outside `1..=COLS`, one output for a stacked matrix or two
    /// for another, and short outputs are refused by name. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_product(
        &mut self,
        stream: &CudaStream,
        w: &Nv4Rows,
        x: &Cols,
        m: usize,
        out: Out<'_>,
    ) -> Result<(), GpuError> {
        if w.pair || w.k != x.k || m == 0 || m > COLS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a product of {} rows of {} (pair {}) over {m} columns of {}: one matrix, \
                     its k the columns', 1..={COLS} columns",
                    w.rows, w.k, w.pair, x.k
                ),
            ));
        }
        let (n, at) = (w.rows, w.split);
        let (y0, y1) = match out {
            Out::One(y) if at == n => (y, &mut self.spare),
            Out::Two { y0, y1 } if at < n => (y0, y1),
            _ => {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "a matrix of {n} rows stacked at row {at}: one output for one matrix, \
                         two for a stack"
                    ),
                ));
            }
        };
        if y0.len() < m * at || (at < n && y1.len() < m * (n - at)) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "outputs of {} and {} values for {m} columns of rows split at {at} of {n}",
                    y0.len(),
                    y1.len()
                ),
            ));
        }
        let (spans, per) = plan(n, w.k);
        if spans > 1 && self.part.len() < spans * m * n {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} partial floats; {spans} spans of {m} columns of {n} rows want {}",
                    self.part.len(),
                    spans * m * n
                ),
            ));
        }
        let row_blocks = n.div_ceil(TILE * WARPS);
        let grid = launch_u32(WHAT, "grid", row_blocks * spans)?;
        let u = |name, v| launch_u32(WHAT, name, v);
        let prep = self
            .module
            .prepare_w4a16_product(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.w4a16_product(
            stream,
            &prep,
            &w.w,
            &w.s,
            &x.buf,
            w.scale[0],
            w.scale[1],
            u("n", n)?,
            u("n0", at)?,
            u("k", w.k)?,
            u("m", m)?,
            u("per_span", per)?,
            u("spans", spans)?,
            u("row_blocks", row_blocks)?,
            y0,
            y1,
            &mut self.part,
        )?;
        if spans > 1 {
            let grid = launch_u32(WHAT, "grid", (m * n).div_ceil(256))?;
            let prep = self
                .module
                .prepare_w4a16_sum(LaunchConfig1D::new(grid, 256, 0))?;
            self.module.w4a16_sum(
                stream,
                &prep,
                &self.part,
                w.scale[0],
                w.scale[1],
                u("n", n)?,
                u("n0", at)?,
                u("m", m)?,
                u("spans", spans)?,
                y0,
                y1,
            )?;
        }
        Ok(())
    }

    /// `act = silu(gate · x) · (up · x)` of the pair matrix `w` over `x`'s first `m` columns,
    /// written as `act`'s columns. Refused by name as [`W4a16::enqueue_product`] refuses, and
    /// for `act` of another width than `w`'s `rows / 2`. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        w: &Nv4Rows,
        x: &Cols,
        m: usize,
        act: &mut Cols,
    ) -> Result<(), GpuError> {
        if !w.pair || w.k != x.k || act.k != w.rows / 2 || m == 0 || m > COLS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a gate and up of {} rows of {} (pair {}) over {m} columns of {} into \
                     columns of {}",
                    w.rows, w.k, w.pair, x.k, act.k
                ),
            ));
        }
        let grid = launch_u32(WHAT, "grid", w.rows.div_ceil(TILE * WARPS))?;
        let u = |name, v| launch_u32(WHAT, name, v);
        let prep = self
            .module
            .prepare_w4a16_gate_up(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.w4a16_gate_up(
            stream,
            &prep,
            &w.w,
            &w.s,
            &x.buf,
            w.scale[0],
            w.scale[1],
            u("n", w.rows)?,
            u("k", w.k)?,
            u("m", m)?,
            &mut act.buf,
        )?;
        Ok(())
    }
}

/// E2M1 code `nib`'s value (host twin of the device table).
#[must_use]
pub fn e2m1_host(nib: u8) -> f32 {
    f32::from_bits(e2m1_bf16(u32::from(nib)) << 16)
}

/// UE4M3 scale byte `b`'s value (host twin of the device table).
#[must_use]
pub fn ue4m3_host(b: u8) -> f32 {
    ue4m3_f32(u32::from(b & 0x7F))
}

/// The host's product of a row (codes, scales) against `x` (`k` values rounded to bf16 as the
/// columns are), summed in f64, and the sum of its terms' magnitudes: the reference a card
/// product is held to and the scale of its F32 sums' error.
#[must_use]
pub fn row_dot_host(row: Nv4Row<'_>, x: &[f32]) -> (f64, f64) {
    let (q, e) = row;
    let (mut acc, mut mag) = (0.0f64, 0.0f64);
    for (i, &xi) in x.iter().enumerate() {
        let byte = q[i / 2];
        let nib = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
        let w = f64::from(e2m1_host(nib)) * f64::from(ue4m3_host(e[i / BLOCK]));
        let term = w * f64::from(bf16_round(xi));
        acc += term;
        mag += term.abs();
    }
    (acc, mag)
}

/// `v` rounded to bf16 (nearest even) and widened back.
#[must_use]
pub fn bf16_round(v: f32) -> f32 {
    let b = v.to_bits();
    let r = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
    f32::from_bits(r & 0xFFFF_0000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;

    /// The tables' values: every E2M1 code and the UE4M3 scales' normal and subnormal ranges.
    #[test]
    fn the_tables_decode_e2m1_and_ue4m3() {
        let mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (c, &v) in mags.iter().enumerate() {
            assert_eq!(e2m1_host(c as u8), v, "code {c}");
            assert_eq!(e2m1_host(c as u8 | 8), -v, "code {}", c | 8);
        }
        assert_eq!(ue4m3_host(0x38), 1.0);
        assert_eq!(ue4m3_host(0x7E), 448.0);
        assert_eq!(ue4m3_host(0x01), 1.0 / 512.0);
        assert_eq!(ue4m3_host(0x07), 7.0 / 512.0);
        assert_eq!(ue4m3_host(0x08), 1.0 / 64.0);
        assert_eq!(ue4m3_host(0x00), 0.0);
        for b in 0..0x7Fu8 {
            let s = ue4m3_host(b);
            assert_eq!(s.to_bits() & 0xFFFF, 0, "scale {b:#x} is exact in bf16");
        }
    }

    /// Each block's values come back within half a step of their neighbours in E2M1 or clipped at six
    /// scales, the error of the scale the block took no more than any other try's, and zero, the
    /// signs and the tensor's greatest value hold.
    #[test]
    fn a_quantized_matrix_reads_back_near_its_values() {
        let (rows, k) = (32usize, 128usize);
        let mut x = 0x9E37_79B9u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            f32::from_bits((x >> 9) | 0x3F80_0000) - 1.5
        };
        let bits: Vec<u16> = (0..rows * k)
            .map(|i| {
                let v = rnd() * rnd() * [1.0, 0.01, 30.0][i / BLOCK % 3];
                (bf16_round(v).to_bits() >> 16) as u16
            })
            .collect();
        let q = Nv4Owned::from_bf16(&bits, rows, k).unwrap();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (i, &b) in bits.iter().enumerate() {
            let want = f64::from(f32::from_bits(u32::from(b) << 16));
            let c = q.codes[i / 2] >> (4 * (i % 2)) & 15;
            let have = f64::from(e2m1_host(c)) * f64::from(ue4m3_host(q.scales[i / BLOCK]));
            let have = have * f64::from(q.scale);
            assert!(have * want >= 0.0, "value {i}: {want} read back as {have}");
            num += (have - want).powi(2);
            den += want * want;
        }
        let rel = (num / den).sqrt();
        for b in 1..=0x7Eu8 {
            let v = ue4m3_host(b);
            assert_eq!(scale_over(v), b);
            assert_eq!(scale_over(v * 0.9999), b);
        }
        assert!(rel < 0.09, "relative error {rel}");
        assert!(rel > 0.02, "relative error {rel}: not four bits");
        assert!(Nv4Owned::from_bf16(&bits[1..], rows, k).is_err());
        assert!(Nv4Owned::from_bf16(&vec![0x7F80; k], 1, k).is_err());
        let short =
            |r: usize, _: &mut [f32]| Err(GpuError::shape(WHAT, format!("row {r} does not read")));
        assert!(Nv4Owned::from_rows(rows, k, &short).is_err());
        let zeros = Nv4Owned::from_bf16(&vec![0; k], 1, k).unwrap();
        assert!(zeros.codes.iter().chain(&zeros.scales).all(|&b| b == 0));
    }

    /// The permutation of a column's chunk is a bijection and its inverse is the kernel's.
    #[test]
    fn the_column_permutation_is_one_to_one() {
        let mut seen = [false; CHUNK];
        for v in 0..CHUNK {
            let p = col_slot(v);
            assert!(!seen[p], "slot {p} twice");
            seen[p] = true;
            let back = 16 * ((p % 16) / 4) + 4 * (p / 16) + p % 4;
            assert_eq!(back, v);
        }
    }

    /// The split never leaves a span empty and covers every chunk.
    #[test]
    fn a_plan_covers_the_walk() {
        for (rows, k) in [
            (4096, 6656),
            (2048, 6656),
            (6656, 4096),
            (39936, 6656),
            (6656, 19968),
            (6656, 33280),
            (16, 64),
        ] {
            let (spans, per) = plan(rows, k);
            let chunks = k / CHUNK;
            assert!(spans >= 1 && per >= 1);
            assert!(
                spans * per >= chunks && (spans - 1) * per < chunks,
                "{rows} x {k}: {spans} x {per}"
            );
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    /// A random NVFP4 matrix as ModelOpt stores it: codes, scales in 0x20..0x48 and some
    /// subnormal and zero scales.
    fn matrix(rows: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, Vec<u8>) {
        let q: Vec<u8> = (0..rows * k / 2).map(|_| rng.next() as u8).collect();
        let e: Vec<u8> = (0..rows * k / BLOCK)
            .map(|i| match i % 97 {
                0 => 0,
                1 => 3,
                _ => 0x20 + (rng.next() % 0x28) as u8,
            })
            .collect();
        (q, e)
    }

    fn nv4<'a>(qe: &'a (Vec<u8>, Vec<u8>), scale: f32, rows: usize, k: usize) -> Nv4Matrix<'a> {
        Nv4Matrix::new((&qe.0, &qe.1, scale), rows, k).expect("matrix")
    }

    /// The card's product against the host's f64 sum of the same bf16 columns and exact weights,
    /// at every column count's group shape, single span and split, a stack of two matrices under
    /// their own scales into two outputs (the first's rows picked in reverse), and the pair
    /// matrix's SwiGLU (its columns read back through the permutation).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_w4a16_is_the_host_product() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let mut rng = Rng(7);
        let cases = [
            (64usize, 64usize, false),
            (128, 6656, true),
            (2048, 6656, true),
            (6656, 4096, false),
            (4096, 256, false),
        ];
        let mut k8 = W4a16::load(gpu.context(), s, 1 << 22).expect("module");
        for (rows, k, stacked) in cases {
            let at = if stacked { rows / 2 } else { rows };
            let a = matrix(at, k, &mut rng);
            let b = matrix(rows - at, k, &mut rng);
            let (gs0, gs1) = (0.37f32, 1.75f32);
            let flip = move |r: usize| at - 1 - r;
            let packed = if stacked {
                Nv4Rows::pack_stack((&nv4(&a, gs0, at, k), &flip), &nv4(&b, gs1, rows - at, k))
            } else {
                Nv4Rows::pack(&nv4(&a, gs0, rows, k), &|r| r)
            }
            .expect("pack");
            let w = Nv4Rows::upload(s, &packed).expect("upload");
            // The host's row r of the walk: its matrix, its row there and its scale.
            let host_row = |r: usize| {
                if r < at {
                    let i = if stacked { flip(r) } else { r };
                    (nv4(&a, gs0, at, k).row(i).expect("row"), gs0)
                } else {
                    (nv4(&b, gs1, rows - at, k).row(r - at).expect("row"), gs1)
                }
            };
            for m in [1usize, 5, 8, 9, 16] {
                let x: Vec<f32> = (0..m * k).map(|_| rng.f() * 3.0).collect();
                let xd = DeviceBuffer::from_host(s, &x).expect("x");
                let mut cols = Cols::new(s, k).expect("cols");
                k8.enqueue_cols(s, &xd, m, &mut cols).expect("cols launch");
                let mut y0 = DeviceBuffer::<f32>::zeroed(s, m * at).expect("y0");
                let mut y1 = DeviceBuffer::<f32>::zeroed(s, (m * (rows - at)).max(1)).expect("y1");
                let out = if stacked {
                    Out::Two {
                        y0: &mut y0,
                        y1: &mut y1,
                    }
                } else {
                    Out::One(&mut y0)
                };
                k8.enqueue_product(s, &w, &cols, m, out).expect("product");
                let (h0, h1) = (
                    y0.to_host_vec(s).expect("y0"),
                    y1.to_host_vec(s).expect("y1"),
                );
                let mut worst = 0.0f64;
                for c in 0..m {
                    let xr = &x[c * k..(c + 1) * k];
                    for r in 0..rows {
                        let (wr, gs) = host_row(r);
                        let (dot, mag) = row_dot_host(wr, xr);
                        let (host, mag) = (f64::from(gs) * dot, f64::from(gs) * mag);
                        let card = if r < at {
                            h0[c * at + r]
                        } else {
                            h1[c * (rows - at) + r - at]
                        };
                        let err = (f64::from(card) - host).abs() / mag.max(1e-30);
                        worst = worst.max(err);
                        assert!(
                            err <= 1e-5,
                            "{rows} x {k}, m {m}, col {c}, row {r}: card {card} host {host} (|terms| {mag})"
                        );
                    }
                }
                println!(
                    "w4a16 {rows} x {k} m {m} stacked {stacked} spans {:?}: worst {worst:.3e}",
                    plan(rows, k)
                );
            }
        }
        // The pair: 64 gate and 64 up rows of 4096, SwiGLU into permuted columns.
        let (inter, k) = (64usize, 4096usize);
        let (gate, up) = (matrix(inter, k, &mut rng), matrix(inter, k, &mut rng));
        let (gm, um) = (nv4(&gate, 0.5, inter, k), nv4(&up, 0.25, inter, k));
        let packed = Nv4Rows::pack_pair(&gm, &um).expect("pair");
        let w = Nv4Rows::upload(s, &packed).expect("upload");
        for m in [3usize, 16] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.f()).collect();
            let xd = DeviceBuffer::from_host(s, &x).expect("x");
            let mut cols = Cols::new(s, k).expect("cols");
            let mut act = Cols::new(s, inter).expect("act");
            k8.enqueue_cols(s, &xd, m, &mut cols).expect("cols");
            k8.enqueue_gate_up(s, &w, &cols, m, &mut act)
                .expect("gate up");
            let bits = act.buf.to_host_vec(s).expect("act");
            for c in 0..m {
                let xr = &x[c * k..(c + 1) * k];
                for i in 0..inter {
                    let g = 0.5 * row_dot_host(gm.row(i).expect("g"), xr).0;
                    let u = 0.25 * row_dot_host(um.row(i).expect("u"), xr).0;
                    let want = g / (1.0 + (-g).exp()) * u;
                    let p = (i / CHUNK) * CHUNK + col_slot(i % CHUNK);
                    let card = f64::from(f32::from_bits(u32::from(bits[c * inter + p]) << 16));
                    assert!(
                        (card - want).abs() <= 1e-2 * want.abs() + 1e-3,
                        "pair m {m} col {c} row {i}: card {card} host {want}"
                    );
                }
            }
        }
    }

    /// Development timing of the draft's shapes (not a published number): each product enqueued
    /// over copies of its matrix that together outgrow the card's L2, so every read comes from
    /// memory as in the draft's pass; the card's wall over the weight bytes. Run alone
    /// (`--test-threads 1`).
    #[test]
    #[ignore = "needs a CUDA device; development timing, run by hand on the box"]
    fn hw_w4a16_draft_shapes_rate() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let mut rng = Rng(11);
        let mut k8 = W4a16::load(gpu.context(), s, 1 << 23).expect("module");
        let mut total = (0.0f64, 0u64);
        for (name, rows, k, m, pair) in [
            ("q", 4096usize, 6656usize, 16usize, false),
            ("kv", 2048, 6656, 16, false),
            ("o", 6656, 4096, 16, false),
            ("gate_up", 39936, 6656, 16, true),
            ("down", 6656, 19968, 16, false),
            ("fc m4", 6656, 33280, 4, false),
            ("kv m4", 2048, 6656, 4, false),
        ] {
            let bytes = Nv4Rows::bytes_at(rows, k);
            let copies = (512u64 << 20).div_ceil(bytes) as usize;
            let mats: Vec<Nv4Rows> = (0..copies)
                .map(|_| {
                    let packed = if pair {
                        let (g, u) = (matrix(rows / 2, k, &mut rng), matrix(rows / 2, k, &mut rng));
                        Nv4Rows::pack_pair(&nv4(&g, 1.0, rows / 2, k), &nv4(&u, 1.0, rows / 2, k))
                    } else {
                        Nv4Rows::pack(&nv4(&matrix(rows, k, &mut rng), 1.0, rows, k), &|r| r)
                    };
                    Nv4Rows::upload(s, &packed.expect("pack")).expect("upload")
                })
                .collect();
            let x: Vec<f32> = (0..m * k).map(|_| rng.f()).collect();
            let xd = DeviceBuffer::from_host(s, &x).expect("x");
            let mut cols = Cols::new(s, k).expect("cols");
            k8.enqueue_cols(s, &xd, m, &mut cols).expect("cols");
            let mut y = DeviceBuffer::<f32>::zeroed(s, m * rows).expect("y");
            let mut act = Cols::new(s, rows / 2).expect("act");
            let mut run = |k8: &mut W4a16, w: &Nv4Rows| {
                if pair {
                    k8.enqueue_gate_up(s, w, &cols, m, &mut act)
                        .expect("gate up");
                } else {
                    k8.enqueue_product(s, w, &cols, m, Out::One(&mut y))
                        .expect("product");
                }
            };
            for w in &mats {
                run(&mut k8, w);
            }
            s.synchronize().expect("sync");
            let reps = 4 * copies;
            let t = std::time::Instant::now();
            for i in 0..reps {
                run(&mut k8, &mats[i % copies]);
            }
            s.synchronize().expect("sync");
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            total.0 += us;
            total.1 += bytes;
            println!(
                "w4a16 rate {name}: {rows} x {k} m {m} spans {:?} over {copies} copies: {us:.1} us, \
                 {:.0} GB/s",
                plan(rows, k),
                bytes as f64 / us / 1e3
            );
        }
        println!(
            "w4a16 rate total: {:.1} us, {:.0} GB/s",
            total.0,
            total.1 as f64 / total.0 / 1e3
        );
    }
}
