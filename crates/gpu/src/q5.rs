//! Q5_0 / Q5_1 gemv (package P2): the legacy 32-value block types against
//! q8_1 activations quantized on the device. Cores live here outside this
//! file's `#[cuda_module]` (docs/gpu-design.md decision 6), the module holds
//! the activation quantizers — every column, or the card's expert slots'
//! columns alone (`q5_quantize_q8_sel`; `q5_quantize_q8_rep` for slots that
//! share a source column, `q5_quantize_q8_sel_relu_sqr` over the squared ReLU
//! of each value) — and the gemv wrappers, and the host side owns the
//! load-time weight repack, the activation scratch and the enqueue API.

use crate::GpuError;
use crate::fault::{FaultSink, FaultSite, LAYER_NONE, quad_finite};
use crate::flash::half_bits_to_f32;
use crate::hybrid::HOST;
use crate::launch_u32;
use crate::q4k_sel::QuantSel;
use crate::q5_1_sel::q5_1_codes;
use crate::q8_1_quant_block;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, dotprod::dp4a_s32, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::half_to_f32;
use std::sync::Arc;

// ------------------------------------------------------------------- cores

/// The eight code words of 32-value block `b` of the `pack_q5_1` row based at
/// word `wbase`, in that layout's transposed order (word i at
/// `wbase + 256*(b>>5) + 32*i + (b&31)`), so a warp's eight code loads are
/// lane-consecutive.
///
/// # Safety
///
/// `wbase + 256 * (b >> 5) + 255 < w.len()`: the eight words are at most
/// `wbase + 256 * (b >> 5) + (b & 31) + 224`. It holds when the row based at
/// `wbase` lies inside `w` and carries `q_stride >= 256 * ((b >> 5) + 1)`
/// code words — `b < k_blocks` and `q_stride >= 256 * ceil(k_blocks / 32)`.
#[inline(always)]
pub(crate) unsafe fn q5_code_words(w: &[u32], wbase: usize, b: usize) -> [u32; 8] {
    let base = wbase + 256 * (b >> 5) + (b & 31);
    // SAFETY: base + 224 <= wbase + 256*(b>>5) + 255 < w.len() by this fn's
    // `# Safety`.
    unsafe {
        [
            *w.get_unchecked(base),
            *w.get_unchecked(base + 32),
            *w.get_unchecked(base + 64),
            *w.get_unchecked(base + 96),
            *w.get_unchecked(base + 128),
            *w.get_unchecked(base + 160),
            *w.get_unchecked(base + 192),
            *w.get_unchecked(base + 224),
        ]
    }
}

/// u32 words of one `pack_q5_0` row of `k_blocks` 32-value blocks: four
/// planes of `k_blocks` `qs` words, one plane of `k_blocks` `qh` words, then
/// the blocks' f16 scales two to a word (`k_blocks.div_ceil(2)` words) — the
/// file's 22 bytes a block, plus two bytes of padding when `k_blocks` is odd.
#[inline(always)]
#[must_use]
pub const fn q5_0_row_words(k_blocks: usize) -> usize {
    5 * k_blocks + k_blocks.div_ceil(2)
}

/// The eight code words of one Q5_0 block from its `qh` word and its four
/// `qs` words: [`q5_1_codes`]'s unsigned codes `q` (0..31) less 16 a byte, so
/// each byte is the signed `q − 16` (−16..15) and the dp4a chain is the exact
/// signed block dot. Per byte `((c | 0x80) − 0x10) ^ 0x80` is `c − 16` modulo
/// 256: a byte of `c | 0x8080_8080` is at least `0x80`, so the subtraction
/// borrows from no neighbour.
#[inline(always)]
#[must_use]
pub fn q5_0_codes(qh: u32, qs: [u32; 4]) -> [u32; 8] {
    let c = q5_1_codes(qh, qs);
    let less16 = |x: u32| ((x | 0x8080_8080) - 0x1010_1010) ^ 0x8080_8080;
    [
        less16(c[0]),
        less16(c[1]),
        less16(c[2]),
        less16(c[3]),
        less16(c[4]),
        less16(c[5]),
        less16(c[6]),
        less16(c[7]),
    ]
}

/// Block `b` of the `pack_q5_0` row based at word `wbase` (`k_blocks` blocks a
/// row): its eight code words ([`q5_0_codes`]) and its scale `d`, the file's
/// f16 widened exactly to f32. Each of the six loads is lane-consecutive
/// across a warp whose lanes take consecutive blocks: plane words `wbase +
/// i·k_blocks + b` (`i < 4` the `qs` words, `i = 4` the `qh` word) and the
/// scale word `wbase + 5·k_blocks + b/2`, half `b & 1`.
///
/// # Safety
///
/// `b < k_blocks` and `wbase + q5_0_row_words(k_blocks) <= w.len()`: the
/// largest index read is `wbase + 5·k_blocks + (k_blocks − 1)/2`.
#[inline(always)]
pub(crate) unsafe fn q5_0_block(
    w: &[u32],
    wbase: usize,
    k_blocks: usize,
    b: usize,
) -> ([u32; 8], f32) {
    let p = wbase + b;
    // SAFETY: p + 4·k_blocks < wbase + 5·k_blocks and wbase + 5·k_blocks + b/2
    // < wbase + q5_0_row_words(k_blocks) <= w.len(), as b < k_blocks, by this
    // fn's `# Safety`.
    let (qs, qh, dw) = unsafe {
        (
            [
                *w.get_unchecked(p),
                *w.get_unchecked(p + k_blocks),
                *w.get_unchecked(p + 2 * k_blocks),
                *w.get_unchecked(p + 3 * k_blocks),
            ],
            *w.get_unchecked(p + 4 * k_blocks),
            *w.get_unchecked(wbase + 5 * k_blocks + (b >> 1)),
        )
    };
    let d = half_bits_to_f32((dw >> (16 * (b & 1))) as u16);
    (q5_0_codes(qh, qs), d)
}

/// One block's A chain: its eight code words dp4a-accumulated against the q8
/// words at base `qb`, word i at `qb + 32*i` (the quantizer's matching
/// transposed order, so each of the eight loads is one 128 B line across the
/// warp).
///
/// # Safety
///
/// `qb + 224 < q.len()`: the eight words are `qb + 32 * i`, `i < 8`. A caller
/// keeps them inside one column's q8 word span: `qb = col * q_stride + 256 *
/// (b >> 5) + (b & 31)` with `b < k_blocks`, `q_stride >= 256 * ceil(k_blocks
/// / 32)` and `q.len() >= (col + 1) * q_stride`.
#[inline(always)]
pub(crate) unsafe fn q5_a_chain(cw: &[u32; 8], q: &[u32], qb: usize) -> i32 {
    // SAFETY: qb + 224 < q.len() by this fn's `# Safety`, and every index
    // below is at most qb + 224.
    let (w0, w1, w2, w3, w4, w5, w6, w7) = unsafe {
        (
            *q.get_unchecked(qb),
            *q.get_unchecked(qb + 32),
            *q.get_unchecked(qb + 64),
            *q.get_unchecked(qb + 96),
            *q.get_unchecked(qb + 128),
            *q.get_unchecked(qb + 160),
            *q.get_unchecked(qb + 192),
            *q.get_unchecked(qb + 224),
        )
    };
    let a = dp4a_s32(cw[0], w0, 0);
    let a = dp4a_s32(cw[1], w1, a);
    let a = dp4a_s32(cw[2], w2, a);
    let a = dp4a_s32(cw[3], w3, a);
    let a = dp4a_s32(cw[4], w4, a);
    let a = dp4a_s32(cw[5], w5, a);
    let a = dp4a_s32(cw[6], w6, a);
    dp4a_s32(cw[7], w7, a)
}

/// One (block, column) term. `mds` is the Q5_1 min-term numerator `m·s` of
/// this (block, column) pair; Q5_0 passes 0.0, for which the add is exact,
/// so both types share the body.
///
/// # Safety
///
/// [`q5_a_chain`]'s: `qb + 224 < q.len()`.
#[inline(always)]
unsafe fn q5_block_col(cw: &[u32; 8], q: &[u32], qb: usize, d: f32, mds: f32, e: f32) -> f32 {
    // SAFETY: this fn's `# Safety` is the chain's.
    (unsafe { q5_a_chain(cw, q, qb) } as f32 * d + mds) * e
}

/// One row's dot products with `m_cols` (1..=8) activation columns,
/// pre-reduction: lane `lane` walks the row's 32-value blocks with warp
/// stride and keeps per-column partial sums in scalars; the wrapper reduces
/// them across the warp. Returns only the first `m_cols` accumulators.
///
/// Buffer layouts (the packers and `q5_quantize_q8` write, this reads):
/// - `w`, per row, Q5_0 (`q5_1` false): the `pack_q5_0` row of
///   [`q5_0_row_words`] words, each block decoded in registers by
///   [`q5_0_block`] to code bytes `q − 16` ∈ [−16, 15], making the dp4a
///   chain the exact signed block dot, and its f32 scale d.
/// - `w`, per row, Q5_1 (`q5_1` true): `q_stride` code words (block b's word
///   i at `256*(b>>5) + 32*i + (b&31)`, one byte per value, the unsigned
///   0..31 code), then `k_blocks` f32 block scales d, then `k_blocks` f32
///   block mins m; the `m·(block sum)` offset term carries the code's offset.
/// - `q`, per column: `q_stride` words in the transposed order above; `d8`
///   and `s8`, per column: `k_blocks` entries, block-indexed. Column c reads
///   `(col0 + c)` of each.
///
/// Weight rows are `row_words` words apart, row `row_abs` based at word
/// `row_abs * row_words`.
///
/// # Safety
///
/// `w.len() >= (row_abs + 1) * row_words`, `row_words >=
/// q5_0_row_words(k_blocks)` (or `>= q_stride + 2*k_blocks` when `q5_1`),
/// `q_stride >= 256 * ceil(k_blocks / 32)`, `q.len() >= (col0 + m_cols) *
/// q_stride`, `d8.len()` and `s8.len()` `>= (col0 + m_cols) * k_blocks`, and
/// `1 <= m_cols <= 8` (column 0 is always read). A kernel caller discharges
/// them from its launch facts (`crate::view`'s module doc): the `requires`
/// clauses bounding the four buffers at its guarded row and its columns, and
/// `q_stride` and `m_cols` as its launchers pass them.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q5_row_dot(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    s8: &[i32],
    k_blocks: usize,
    q_stride: usize,
    row_words: usize,
    row_abs: usize,
    col0: usize,
    m_cols: usize,
    lane: usize,
    q5_1: bool,
) -> [f32; 8] {
    let wbase = row_abs * row_words;
    // Q5_1's scale and min planes follow its code words.
    let sbase = wbase + q_stride;
    let d8b0 = col0 * k_blocks;
    let q0 = col0 * q_stride;

    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut f3 = 0.0f32;
    let mut f4 = 0.0f32;
    let mut f5 = 0.0f32;
    let mut f6 = 0.0f32;
    let mut f7 = 0.0f32;

    let mut b = lane;
    while b < k_blocks {
        let (cw, d, mv) = if q5_1 {
            // SAFETY: b < k_blocks and q_stride >= 256*((b>>5)+1), and the
            // row at wbase ends at or before w.len(), by this fn's `# Safety`.
            let cw = unsafe { q5_code_words(w, wbase, b) };
            // SAFETY: sbase + b and sbase + k_blocks + b lie before
            // sbase + 2*k_blocks <= wbase + row_words <= w.len() by this fn's
            // contract.
            let (d, m) = unsafe {
                (
                    *w.get_unchecked(sbase + b),
                    *w.get_unchecked(sbase + k_blocks + b),
                )
            };
            (cw, f32::from_bits(d), f32::from_bits(m))
        } else {
            // SAFETY: b < k_blocks, and wbase + q5_0_row_words(k_blocks) <=
            // wbase + row_words <= w.len() by this fn's `# Safety`.
            let (cw, d) = unsafe { q5_0_block(w, wbase, k_blocks, b) };
            (cw, d, 0.0)
        };
        let qslot = 256 * (b >> 5) + (b & 31);

        // Column 0 (always active). Column c's chain reads up to q0 +
        // c*q_stride + qslot + 224 < (col0 + c + 1)*q_stride, because qslot +
        // 224 <= 256*(b>>5) + 255 < q_stride; that is <= q.len() when m_cols >
        // c (this fn's `# Safety`) — the `q5_block_col` calls below.
        {
            // SAFETY: d8b0 + b < (col0+1)*k_blocks <= d8.len() (m_cols >= 1).
            let e0 = unsafe { *d8.get_unchecked(d8b0 + b) };
            let s0 = if q5_1 {
                // SAFETY: the same index as e0 in the parallel s8 buffer:
                // d8b0 + b < (col0+1)*k_blocks <= s8.len() when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + b) }
            } else {
                0
            };
            // SAFETY: column 0 of the note above; m_cols >= 1.
            f0 += unsafe { q5_block_col(&cw, q, q0 + qslot, d, mv * s0 as f32, e0) };
        }
        // Columns 1..7: one launch-uniform guard per column so the work and
        // the buffer bounds scale with m_cols. Column c reads q words at
        // q0 + c*q_stride + qslot (+224 inside the chain), the d8/s8 block
        // at d8b0 + c*k_blocks + b.
        if m_cols > 1 {
            // SAFETY: m_cols > 1 => d8.len() >= (col0+2)*k_blocks >
            // d8b0 + k_blocks + b.
            let e1 = unsafe { *d8.get_unchecked(d8b0 + k_blocks + b) };
            let s1 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 1 of the note above; m_cols > 1.
            f1 += unsafe { q5_block_col(&cw, q, q0 + q_stride + qslot, d, mv * s1 as f32, e1) };
        }
        if m_cols > 2 {
            // SAFETY: m_cols > 2 => d8.len() >= (col0+3)*k_blocks >
            // d8b0 + 2*k_blocks + b.
            let e2 = unsafe { *d8.get_unchecked(d8b0 + 2 * k_blocks + b) };
            let s2 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 2 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 2 of the note above; m_cols > 2.
            f2 += unsafe { q5_block_col(&cw, q, q0 + 2 * q_stride + qslot, d, mv * s2 as f32, e2) };
        }
        if m_cols > 3 {
            // SAFETY: m_cols > 3 => d8.len() >= (col0+4)*k_blocks >
            // d8b0 + 3*k_blocks + b.
            let e3 = unsafe { *d8.get_unchecked(d8b0 + 3 * k_blocks + b) };
            let s3 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 3 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 3 of the note above; m_cols > 3.
            f3 += unsafe { q5_block_col(&cw, q, q0 + 3 * q_stride + qslot, d, mv * s3 as f32, e3) };
        }
        if m_cols > 4 {
            // SAFETY: m_cols > 4 => d8.len() >= (col0+5)*k_blocks >
            // d8b0 + 4*k_blocks + b.
            let e4 = unsafe { *d8.get_unchecked(d8b0 + 4 * k_blocks + b) };
            let s4 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 4 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 4 of the note above; m_cols > 4.
            f4 += unsafe { q5_block_col(&cw, q, q0 + 4 * q_stride + qslot, d, mv * s4 as f32, e4) };
        }
        if m_cols > 5 {
            // SAFETY: m_cols > 5 => d8.len() >= (col0+6)*k_blocks >
            // d8b0 + 5*k_blocks + b.
            let e5 = unsafe { *d8.get_unchecked(d8b0 + 5 * k_blocks + b) };
            let s5 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 5 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 5 of the note above; m_cols > 5.
            f5 += unsafe { q5_block_col(&cw, q, q0 + 5 * q_stride + qslot, d, mv * s5 as f32, e5) };
        }
        if m_cols > 6 {
            // SAFETY: m_cols > 6 => d8.len() >= (col0+7)*k_blocks >
            // d8b0 + 6*k_blocks + b.
            let e6 = unsafe { *d8.get_unchecked(d8b0 + 6 * k_blocks + b) };
            let s6 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 6 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 6 of the note above; m_cols > 6.
            f6 += unsafe { q5_block_col(&cw, q, q0 + 6 * q_stride + qslot, d, mv * s6 as f32, e6) };
        }
        if m_cols > 7 {
            // SAFETY: m_cols > 7 => d8.len() >= (col0+8)*k_blocks >
            // d8b0 + 7*k_blocks + b.
            let e7 = unsafe { *d8.get_unchecked(d8b0 + 7 * k_blocks + b) };
            let s7 = if q5_1 {
                // SAFETY: the same index in the parallel s8 buffer, which is
                // as long as d8 when q5_1.
                unsafe { *s8.get_unchecked(d8b0 + 7 * k_blocks + b) }
            } else {
                0
            };
            // SAFETY: column 7 of the note above; m_cols > 7.
            f7 += unsafe { q5_block_col(&cw, q, q0 + 7 * q_stride + qslot, d, mv * s7 as f32, e7) };
        }

        b += 32;
    }

    [f0, f1, f2, f3, f4, f5, f6, f7]
}

/// Specialized one-column Q5_0 row dot: bit for bit [`q5_row_dot`] with
/// `m_cols = 1` and `q5_1 = false`, without the `m_cols > 1..7` branches or
/// `s8` loads. Uses a single uniform `while b < k_blocks` loop so short rows
/// (`k_blocks` 58..84) never diverge across lanes.
///
/// # Safety
///
/// [`q5_row_dot`]'s contract at `m_cols = 1`, `q5_1 = false`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q5_0_row_dot_1col(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    k_blocks: usize,
    q_stride: usize,
    row_words: usize,
    row_abs: usize,
    col: usize,
    lane: usize,
) -> f32 {
    let wbase = row_abs * row_words;
    let d8b0 = col * k_blocks;
    let q0 = col * q_stride;
    let mut f0 = 0.0f32;
    let mut b = lane;
    while b < k_blocks {
        // SAFETY: b < k_blocks; within the row and activation bounds.
        let (cw, d) = unsafe { q5_0_block(w, wbase, k_blocks, b) };
        // SAFETY: d8b0 + b < (col + 1) * k_blocks <= d8.len().
        let e0 = unsafe { *d8.get_unchecked(d8b0 + b) };
        let qslot = 256 * (b >> 5) + (b & 31);
        // SAFETY: q0 + qslot + 224 < (col + 1) * q_stride <= q.len().
        f0 += unsafe { q5_block_col(&cw, q, q0 + qslot, d, 0.0, e0) };
        b += 32;
    }
    f0
}

/// What a 32-value quantizer does to each f32 as it reads it, before the
/// block's finiteness check, scale and codes. The quantizer is one body; the
/// input it is handed is the rule's.
pub(crate) trait Load {
    /// The value the quantizer takes for the stored `v`.
    fn value(v: f32) -> f32;
}

/// The stored values as they are: the plain quantizer.
pub(crate) struct Plain;

impl Load for Plain {
    #[inline(always)]
    fn value(v: f32) -> f32 {
        v
    }
}

/// `max(v, 0)²` for a finite `v`: the up rows of a relu² expert quantized
/// without the f32 round trip through memory. A non-finite value passes
/// through as it is, so its block is refused (`max` would turn a NaN or a
/// negative infinity into 0 before the quantizer could see it) and the
/// square of an infinity is not a code.
pub(crate) struct ReluSqr;

impl Load for ReluSqr {
    #[inline(always)]
    fn value(v: f32) -> f32 {
        if !v.is_finite() {
            v
        } else {
            let r = if v > 0.0 { v } else { 0.0 };
            r * r
        }
    }
}

/// One warp's group of four 32-value quant blocks of column `col`, read from
/// column `src` of `x` through `L`: the body every 32-value quantizer entry
/// of this module runs, so none can drift from the others. Lane ℓ owns the
/// values of word ℓ (values `128g + 4ℓ .. +3`), its octet `ℓ>>3` is one
/// 32-value block, and the block's scale and byte sum are 1-2-4 xor
/// butterflies inside that octet — masks that never cross an octet, so a
/// partial last group is safe. Lanes past the last block read the final
/// block's values (full-warp shuffles, in bounds) and store nothing. A lane
/// whose values, after `L`, are not all finite raises [`FaultSite::Q5Quant`]
/// on `fault`; the stores are unchanged.
///
/// Lives outside the `#[cuda_module]` for the reason the cores above do: a
/// device-callable body shared by several kernels. It takes the module's
/// `DisjointSlice` outputs, which no core does.
///
/// SAFETY: the caller guarantees `col < m_cols`, `g < n_groups`, the launch
/// contract's bounds on `x` (`src` a column of it), `q`, `s8` and `d8`, and
/// that all 32 lanes of one warp enter with the same `(src, col, g)` — the
/// shuffles below are warp-wide.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q5_quant_group<L: Load>(
    x: &[f32],
    src: usize,
    col: usize,
    g: usize,
    k_blocks: u32,
    q_stride: u32,
    lane: usize,
    q: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
    fault: FaultSink,
) {
    let oct = lane >> 3; // block within the group (0..4)
    let i = lane & 7; // word within the block (0..8)
    let b = 4 * g + oct;
    let active = b < k_blocks as usize;
    // Inactive lanes of a partial last group read the LAST block's values
    // so every shuffle below runs on a full warp; they store nothing.
    let bread = if active { b } else { k_blocks as usize - 1 };
    let base = src * k_blocks as usize * 32 + 32 * bread + 4 * i;
    // SAFETY: base + 3 < (src+1)*32*k_blocks <= x.len() by the caller's
    // contract (`src` a column of `x`).
    let (v0, v1, v2, v3) = unsafe {
        (
            L::value(*x.get_unchecked(base)),
            L::value(*x.get_unchecked(base + 1)),
            L::value(*x.get_unchecked(base + 2)),
            L::value(*x.get_unchecked(base + 3)),
        )
    };
    if !quad_finite([v0, v1, v2, v3]) {
        fault.raise(FaultSite::Q5Quant);
    }
    // Octet amax (masks 1, 2, 4 stay inside the octet).
    let lmax = v0.abs().max(v1.abs()).max(v2.abs()).max(v3.abs());
    let mut amax = lmax;
    amax = amax.max(warp::shuffle_xor_f32(amax, 1));
    amax = amax.max(warp::shuffle_xor_f32(amax, 2));
    amax = amax.max(warp::shuffle_xor_f32(amax, 4));
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let q0 = ((v0 / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let q1 = ((v1 / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let q2 = ((v2 / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let q3 = ((v3 / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let word = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    // Octet block sum (the same masks), so lane&7 == 0 holds the total.
    let mut s = (q0 as i8 as i32) + (q1 as i8 as i32) + (q2 as i8 as i32) + (q3 as i8 as i32);
    s += warp::shuffle_xor(s as u32, 1) as i32;
    s += warp::shuffle_xor(s as u32, 2) as i32;
    s += warp::shuffle_xor(s as u32, 4) as i32;
    if active {
        // SAFETY: b < k_blocks, so 256*(b>>5) + 32*i + (b&31) + 0 (i < 8)
        // < 256*((b>>5)+1) <= q_stride, hence slot < (col+1)*q_stride <=
        // m_cols*q_stride <= q.len(); and col*k_blocks + b < m_cols*k_blocks
        // <= s8.len() and d8.len(). One lane writes each slot.
        unsafe {
            *q.get_unchecked_mut(col * q_stride as usize + 256 * (b >> 5) + 32 * i + (b & 31)) =
                word;
            if i == 0 {
                *s8.get_unchecked_mut(col * k_blocks as usize + b) = s;
                *d8.get_unchecked_mut(col * k_blocks as usize + b) = d;
            }
        }
    }
}

/// [`q5_quant_group`] for the card slot `j` of a launch: the group `g` of
/// output column `col = c0 + j`, read from column `col / rep` of `x` through
/// `L` when the slot's place `sel[j]` is below `n_card`, the card's experts,
/// and a return before any load otherwise: a slot the host serves ([`HOST`])
/// has no activation here and its column keeps what it held. A place in
/// `[n_card, HOST)`, no expert either side serves, raises
/// [`FaultSite::ExpertId`] on `fault` first. `rep` columns share one source
/// column (a token's `rep` slots); `rep = 1` is a column of its own.
///
/// SAFETY: `q5_quant_group`'s, with `j < sel.len()`, `rep >= 1`, and all 32
/// lanes of one warp entering with the same `(j, g)`, so the return is
/// warp-uniform.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q5_quant_slot<L: Load>(
    x: &[f32],
    sel: &[u32],
    rep: usize,
    c0: usize,
    j: usize,
    g: usize,
    n_card: u32,
    k_blocks: u32,
    q_stride: u32,
    lane: usize,
    q: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
    fault: FaultSink,
) {
    // SAFETY: j < sel.len() by the caller's contract.
    let place = unsafe { *sel.get_unchecked(j) };
    if place >= n_card {
        if place != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    let col = c0 + j;
    // SAFETY: the caller's contract: column `col / rep` of `x`, column `col`
    // of the outputs.
    unsafe {
        q5_quant_group::<L>(
            x,
            col / rep,
            col,
            g,
            k_blocks,
            q_stride,
            lane,
            q,
            s8,
            d8,
            fault,
        )
    }
}

// ----------------------------------------------------------------- module

#[cuda_module]
mod q5_kernels {
    use super::*;

    /// Quantize f32 activations to the straight q8_1 geometry the q5 gemvs
    /// read: per 32-value block, f32 d = amax/127 (1.0 for an all-zero
    /// block) and int8 q = round(x/d) clamped to ±127, one u32 word per four
    /// consecutive values, plus the block's f32 scale and i32 byte sum s (the
    /// Q5_1 offset term's Σq). One warp per (column, group of FOUR blocks —
    /// 128 values = 32 words): lane ℓ owns the values of word ℓ (values
    /// 128g + 4ℓ .. +3), its octet ℓ>>3 is one 32-value block, and the word
    /// lands in the gemv's transposed slot `256*(b>>5) + 32*(ℓ&7) + (b&31)`,
    /// so a gemv warp's eight q8 loads are one 128 B line each. Block scale
    /// and sum are 1-2-4 xor butterflies inside the octet (the masks never
    /// cross an octet, so a partial last group is safe). Lanes past the last
    /// block of a partial group read the final block's values (full-warp
    /// shuffles, in-bounds) and store nothing. The window padding past
    /// `8*k_blocks` words per column is never written or read.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= m_cols * k_blocks * 32,
            q.len() >= m_cols * q_stride,
            s8.len() >= m_cols * k_blocks,
            d8.len() >= m_cols * k_blocks
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    pub fn q5_quantize_q8(
        x: &[f32],
        m_cols: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // One warp per four 32-value quant blocks (eight warps per 256-thread
        // CTA): grp is the global warp index (global tid / 32).
        let grp = thread::index_1d().get() / 32;
        let total = m_cols as usize * n_groups as usize;
        if grp >= total {
            return;
        }
        let col = grp / n_groups as usize;
        let g = grp % n_groups as usize;
        let lane = warp::lane_id() as usize;
        // SAFETY: col < m_cols and g < n_groups by the two lines above; the
        // launch contract carries the rest of `q5_quant_group`'s
        // preconditions, and the group index is warp-uniform.
        unsafe {
            q5_quant_group::<Plain>(
                x, col, col, g, k_blocks, q_stride, lane, &mut q, &mut s8, &mut d8, fault,
            )
        }
    }

    /// [`q5_quantize_q8`] of the columns the card's expert slots read: one
    /// warp per (column `c0 + j`, group of four blocks), `j < m_cols`, which
    /// quantizes column `c0 + j` of `x` into the same column of the outputs
    /// ([`q5_quant_group`], so a column's bytes are the plain quantizer's)
    /// when its slot's place `sel[j]` is below `n_card`, the card's experts,
    /// and returns before any load otherwise: a slot the host serves
    /// ([`HOST`]) has no activation here, and its column keeps what it held.
    /// A place in `[n_card, HOST)`, no expert either side serves, raises
    /// [`FaultSite::ExpertId`] on `fault` first. A non-finite value of a card
    /// column raises [`FaultSite::Q5Quant`] on `fault`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= (c0 + m_cols) * k_blocks * 32,
            sel.len() >= m_cols,
            q.len() >= (c0 + m_cols) * q_stride,
            s8.len() >= (c0 + m_cols) * k_blocks,
            d8.len() >= (c0 + m_cols) * k_blocks
        )
    )]
    pub fn q5_quantize_q8_sel(
        x: &[f32],
        sel: &[u32],
        c0: u32,
        m_cols: u32,
        n_card: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        if grp >= m_cols as usize * n_groups as usize {
            return;
        }
        let (j, g) = (grp / n_groups as usize, grp % n_groups as usize);
        // SAFETY: j < m_cols <= sel.len() by the launch contract. The 32 lanes
        // share `grp`, hence `j`: the return is warp-uniform.
        let place = unsafe { *sel.get_unchecked(j) };
        let lane = warp::lane_id() as usize;
        if place >= n_card {
            if place != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        // SAFETY: column c0 + j < c0 + m_cols and g < n_groups by the lines
        // above; the launch contract bounds x, q, s8 and d8 at c0 + m_cols
        // columns, and the group index is warp-uniform.
        unsafe {
            q5_quant_group::<Plain>(
                x,
                c0 as usize + j,
                c0 as usize + j,
                g,
                k_blocks,
                q_stride,
                lane,
                &mut q,
                &mut s8,
                &mut d8,
                fault,
            )
        }
    }

    /// [`q5_quantize_q8_sel`] with one source row for `rep` consecutive
    /// columns: the 32-value q8_1 form of row `c / rep` of `x` into column
    /// `c = c0 + j` of the outputs, for the slots `j < m_cols` whose place
    /// `sel[j]` is below `n_card` ([`q5_quant_slot`]; the rest as that
    /// kernel leaves them). A token's normed row, quantized once into each of
    /// its `rep` routed slots' columns, is the input of an ungated up `_sel`
    /// that reads column `s` for slot `s` like a down: no `_sel` entry needs a
    /// second column rule.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= x_rows * k_blocks * 32,
            c0 + m_cols <= x_rows * rep,
            sel.len() >= m_cols,
            q.len() >= (c0 + m_cols) * q_stride,
            s8.len() >= (c0 + m_cols) * k_blocks,
            d8.len() >= (c0 + m_cols) * k_blocks
        )
    )]
    pub fn q5_quantize_q8_rep(
        x: &[f32],
        sel: &[u32],
        rep: u32,
        x_rows: u32,
        c0: u32,
        m_cols: u32,
        n_card: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // x_rows only bounds the activation in the launch contract.
        let _ = x_rows;
        let grp = thread::index_1d().get() / 32;
        if grp >= m_cols as usize * n_groups as usize {
            return;
        }
        let (j, g) = (grp / n_groups as usize, grp % n_groups as usize);
        let lane = warp::lane_id() as usize;
        // SAFETY: j < m_cols <= sel.len() and, `m_cols` being non-zero here,
        // 1 <= rep by the launch contract's `c0 + m_cols <= x_rows * rep`;
        // column (c0 + j) / rep < x_rows and the outputs' columns c0 + j <
        // c0 + m_cols are inside the contract's bounds; the group index is
        // warp-uniform.
        unsafe {
            q5_quant_slot::<Plain>(
                x,
                sel,
                rep as usize,
                c0 as usize,
                j,
                g,
                n_card,
                k_blocks,
                q_stride,
                lane,
                &mut q,
                &mut s8,
                &mut d8,
                fault,
            )
        }
    }

    /// [`q5_quantize_q8_sel`] over the squared ReLU of each value
    /// ([`ReluSqr`]): the relu² expert's up rows quantized as the input of its
    /// down `_sel`, the bytes `elem`'s `relu_sqr` then the plain quantizer
    /// leave, without the squared rows in memory. A non-finite value is not
    /// the rule's input: it raises [`FaultSite::Q5Quant`] on `fault` as the
    /// plain quantizer raises it.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= (c0 + m_cols) * k_blocks * 32,
            sel.len() >= m_cols,
            q.len() >= (c0 + m_cols) * q_stride,
            s8.len() >= (c0 + m_cols) * k_blocks,
            d8.len() >= (c0 + m_cols) * k_blocks
        )
    )]
    pub fn q5_quantize_q8_sel_relu_sqr(
        x: &[f32],
        sel: &[u32],
        c0: u32,
        m_cols: u32,
        n_card: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        if grp >= m_cols as usize * n_groups as usize {
            return;
        }
        let (j, g) = (grp / n_groups as usize, grp % n_groups as usize);
        let lane = warp::lane_id() as usize;
        // SAFETY: j < m_cols <= sel.len(), column c0 + j < c0 + m_cols of `x`
        // and the outputs by the launch contract; the group index is
        // warp-uniform.
        unsafe {
            q5_quant_slot::<ReluSqr>(
                x,
                sel,
                1,
                c0 as usize,
                j,
                g,
                n_card,
                k_blocks,
                q_stride,
                lane,
                &mut q,
                &mut s8,
                &mut d8,
                fault,
            )
        }
    }

    /// One-column (or `m_cols`) `q5_quantize_q8` over `max(v, 0)²` of each
    /// value ([`ReluSqr`]): fuses `elem::relu_sqr` + `q5_quantize_q8` for a
    /// dense Q5_0 shared expert down projection.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= m_cols * k_blocks * 32,
            q.len() >= m_cols * q_stride,
            s8.len() >= m_cols * k_blocks,
            d8.len() >= m_cols * k_blocks
        )
    )]
    pub fn q5_quantize_q8_relu_sqr(
        x: &[f32],
        m_cols: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        if grp >= m_cols as usize * n_groups as usize {
            return;
        }
        let col = grp / n_groups as usize;
        let g = grp % n_groups as usize;
        let lane = warp::lane_id() as usize;
        // SAFETY: col < m_cols and g < n_groups; contract bounds x, q, s8, d8.
        unsafe {
            q5_quant_group::<ReluSqr>(
                x, col, col, g, k_blocks, q_stride, lane, &mut q, &mut s8, &mut d8, fault,
            )
        }
    }

    /// The two quantizations of the MoE half in one launch: blocks below
    /// `total_a` run [`q5_quant_group`] over `xa` (the routed experts'
    /// 32-value form), the rest [`q8_1_quant_block`] over `xb` (the shared
    /// expert's q8_1). Both read only their own source and write only their
    /// own outputs, and the two sources do not alias, so this is one launch
    /// where there were two — not a change of work.
    ///
    /// The arm is a block-uniform branch and each body is the one its own
    /// kernel calls, so each output is the bytes its own launch would have
    /// written. The two geometries differ (a q5 group is four 32-value
    /// blocks, a q8_1 block is 128 values) and stay separate: nothing is
    /// reduced across the arm.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            xa.len() >= m_a * k_blocks * 32,
            qa.len() >= m_a * q_stride,
            s8a.len() >= m_a * k_blocks,
            d8a.len() >= m_a * k_blocks,
            xb.len() >= m_b * 256 * n_sb,
            q3b.len() >= m_b * 64 * half_it,
            q4b.len() >= m_b * 256 * quad_it,
            q6b.len() >= m_b * 128 * half_it,
            s8b.len() >= m_b * 8 * n_sb,
            d8b.len() >= m_b * 2 * n_sb
        )
    )]
    pub fn q5_q8_1_quantize_pair(
        xa: &[f32],
        xb: &[f32],
        m_a: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        m_b: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut qa: DisjointSlice<u32>,
        mut s8a: DisjointSlice<i32>,
        mut d8a: DisjointSlice<f32>,
        mut q3b: DisjointSlice<u64>,
        mut q4b: DisjointSlice<u32>,
        mut q6b: DisjointSlice<u32>,
        mut s8b: DisjointSlice<i32>,
        mut d8b: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let blk = thread::index_1d().get() / 32;
        let total_a = m_a as usize * n_groups as usize;
        let n_sb = n_sb as usize;
        let total_b = m_b as usize * 2 * n_sb;
        if blk >= total_a + total_b {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: each arm's indices are inside its own total, so `requires`
        // bounds its source and outputs; one warp per block index, never split
        // across the arm; the launcher passes n_sb.div_ceil(2), div_ceil(4).
        unsafe {
            if blk < total_a {
                let (col, g) = (blk / n_groups as usize, blk % n_groups as usize);
                q5_quant_group::<Plain>(
                    xa, col, col, g, k_blocks, q_stride, lane, &mut qa, &mut s8a, &mut d8a, fault,
                );
            } else {
                let k = blk - total_a;
                let (col, b) = (k / (2 * n_sb), k % (2 * n_sb));
                q8_1_quant_block(
                    xb,
                    0,
                    col,
                    b,
                    n_sb,
                    half_it,
                    quad_it,
                    lane,
                    &mut q3b,
                    &mut q4b,
                    &mut q6b,
                    &mut s8b,
                    &mut d8b,
                    fault,
                    FaultSite::QuantColumn,
                );
            }
        }
    }

    /// Q5_0 gemv (one warp per row, eight warps per 256-thread block):
    /// `n_rows` rows of the flat stacked weight tensor starting at absolute
    /// row `row0`, against activation columns `col0..col0+m_cols` of the q8
    /// scratch, writing `y[y0 + r*m_cols + c]` (r the local row). Layouts and
    /// bounds: `q5_row_dot`, whose contract this kernel's launch contract
    /// states over its own parameters: rows are `5·k_blocks + s_words` words
    /// apart, at least `q5_0_row_words(k_blocks)` when `2·s_words >=
    /// k_blocks` (the launcher passes `s_words = ⌈k_blocks/2⌉`, the packed
    /// row's own).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            w.len() >= (row0 + n_rows) * (5 * k_blocks + s_words),
            q.len() >= (col0 + m_cols) * q_stride,
            d8.len() >= (col0 + m_cols) * k_blocks,
            s8.len() >= (col0 + m_cols) * k_blocks,
            y.len() >= y0 + n_rows * m_cols
        )
    )]
    pub fn q5_0_gemv(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        s8: &[i32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        row0: u32,
        n_rows: u32,
        col0: u32,
        m_cols: u32,
        y0: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        if m_cols == 1 {
            // SAFETY: row < n_rows and m_cols == 1, so `requires` bounds w at
            // row0 + row and q, d8 at col0.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    5 * k_blocks as usize + s_words as usize,
                    row0 as usize + row,
                    col0 as usize,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: y0 + row < y0 + n_rows <= y.len() by the contract.
                unsafe { *y.get_unchecked_mut(y0 as usize + row) = s };
            }
            return;
        }
        // SAFETY: row < n_rows, so `requires` bounds w at row0 + row (rows of
        // 5*k_blocks + s_words >= q5_0_row_words(k_blocks) words, as 2*s_words
        // >= k_blocks) and q, d8, s8 at col0 + m_cols columns;
        // `enqueue_gemv_q5_0` passes the activation's own q_stride and refuses
        // m_cols outside 1..=8.
        let f = unsafe {
            q5_row_dot(
                w,
                q,
                d8,
                s8,
                k_blocks as usize,
                q_stride as usize,
                5 * k_blocks as usize + s_words as usize,
                row0 as usize + row,
                col0 as usize,
                m_cols as usize,
                lane,
                false,
            )
        };
        let s = reduce_cols(f, m_cols as usize);
        if lane == 0 {
            let yb = y0 as usize + row * m_cols as usize;
            // SAFETY: yb + c < y0 + n_rows*m_cols <= y.len() by the launch
            // contract; store c is guarded by m > c and lane 0 of each warp
            // writes a disjoint m-slot segment.
            unsafe {
                *y.get_unchecked_mut(yb) = s[0];
                if m_cols > 1 {
                    *y.get_unchecked_mut(yb + 1) = s[1];
                }
                if m_cols > 2 {
                    *y.get_unchecked_mut(yb + 2) = s[2];
                }
                if m_cols > 3 {
                    *y.get_unchecked_mut(yb + 3) = s[3];
                }
                if m_cols > 4 {
                    *y.get_unchecked_mut(yb + 4) = s[4];
                }
                if m_cols > 5 {
                    *y.get_unchecked_mut(yb + 5) = s[5];
                }
                if m_cols > 6 {
                    *y.get_unchecked_mut(yb + 6) = s[6];
                }
                if m_cols > 7 {
                    *y.get_unchecked_mut(yb + 7) = s[7];
                }
            }
        }
    }

    /// [`q5_0_gemv`] at one column and two warps (two rows) per 64-thread
    /// block, using [`q5_0_row_dot_1col`]: bit for bit `q5_0_gemv(..., m_cols=1)`
    /// with 4× grid spread and two-block weight load hoisting.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            w.len() >= (row0 + n_rows) * (5 * k_blocks + s_words),
            q.len() >= (col0 + 1) * q_stride,
            d8.len() >= (col0 + 1) * k_blocks,
            y.len() >= y0 + n_rows
        )
    )]
    pub fn q5_0_gemv_w2(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        row0: u32,
        n_rows: u32,
        col0: u32,
        y0: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows; contract bounds w, q, d8 and y.
        let f = unsafe {
            q5_0_row_dot_1col(
                w,
                q,
                d8,
                k_blocks as usize,
                q_stride as usize,
                5 * k_blocks as usize + s_words as usize,
                row0 as usize + row,
                col0 as usize,
                lane,
            )
        };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: y0 + row < y0 + n_rows <= y.len().
            unsafe { *y.get_unchecked_mut(y0 as usize + row) = s };
        }
    }

    /// Three Q5_0 one-column projections sharing one quantized column 0 in one
    /// launch (2 rows/block): bit for bit three `q5_0_gemv` calls.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: three projections, shared activation and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            w0.len() >= n0 * (5 * k_blocks + s_words),
            w1.len() >= n1 * (5 * k_blocks + s_words),
            w2.len() >= n2 * (5 * k_blocks + s_words),
            q.len() >= q_stride,
            d8.len() >= k_blocks,
            y0.len() >= n0,
            y1.len() >= n1,
            y2.len() >= n2
        )
    )]
    pub fn q5_0_gemv_trio(
        w0: &[u32],
        n0: u32,
        w1: &[u32],
        n1: u32,
        w2: &[u32],
        n2: u32,
        q: &[u32],
        d8: &[f32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        let (n0, n1, n2) = (n0 as usize, n1 as usize, n2 as usize);
        let rw = 5 * k_blocks as usize + s_words as usize;
        let lane = warp::lane_id() as usize;
        if row < n0 {
            // SAFETY: row < n0 bounds w0 and y0 by the launch contract.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w0,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    rw,
                    row,
                    0,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: row < n0 <= y0.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y0.get_unchecked_mut(row) = s };
            }
        } else if row < n0 + n1 {
            let r = row - n0;
            // SAFETY: r < n1 bounds w1 and y1 by the launch contract.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w1,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    rw,
                    r,
                    0,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: r < n1 <= y1.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y1.get_unchecked_mut(r) = s };
            }
        } else if row < n0 + n1 + n2 {
            let r = row - n0 - n1;
            // SAFETY: r < n2 bounds w2 and y2 by the launch contract.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w2,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    rw,
                    r,
                    0,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: r < n2 <= y2.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y2.get_unchecked_mut(r) = s };
            }
        }
    }

    /// Two Q5_0 one-column projections sharing one quantized column 0 in one
    /// launch (2 rows/block): e.g. Q and K when V is Q8_0.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: two projections, shared activation and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            w0.len() >= n0 * (5 * k_blocks + s_words),
            w1.len() >= n1 * (5 * k_blocks + s_words),
            q.len() >= q_stride,
            d8.len() >= k_blocks,
            y0.len() >= n0,
            y1.len() >= n1
        )
    )]
    pub fn q5_0_gemv_pair(
        w0: &[u32],
        n0: u32,
        w1: &[u32],
        n1: u32,
        q: &[u32],
        d8: &[f32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        let (n0, n1) = (n0 as usize, n1 as usize);
        let rw = 5 * k_blocks as usize + s_words as usize;
        let lane = warp::lane_id() as usize;
        if row < n0 {
            // SAFETY: row < n0 bounds w0 and y0 by the launch contract.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w0,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    rw,
                    row,
                    0,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: row < n0 <= y0.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y0.get_unchecked_mut(row) = s };
            }
        } else if row < n0 + n1 {
            let r = row - n0;
            // SAFETY: r < n1 bounds w1 and y1 by the launch contract.
            let f = unsafe {
                q5_0_row_dot_1col(
                    w1,
                    q,
                    d8,
                    k_blocks as usize,
                    q_stride as usize,
                    rw,
                    r,
                    0,
                    lane,
                )
            };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: r < n1 <= y1.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y1.get_unchecked_mut(r) = s };
            }
        }
    }

    /// Q5_1 gemv: same geometry as `q5_0_gemv` over the Q5_1 layout
    /// (`row_words = q_stride + 2*k_blocks`; unsigned codes plus the
    /// `m·(block sum)` offset term). See `q5_row_dot`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= (row0 + n_rows) * (q_stride + 2 * k_blocks),
            q.len() >= (col0 + m_cols) * q_stride,
            d8.len() >= (col0 + m_cols) * k_blocks,
            s8.len() >= (col0 + m_cols) * k_blocks,
            y.len() >= y0 + n_rows * m_cols
        )
    )]
    pub fn q5_1_gemv(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        s8: &[i32],
        k_blocks: u32,
        q_stride: u32,
        row0: u32,
        n_rows: u32,
        col0: u32,
        m_cols: u32,
        y0: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows, so `requires` bounds w at row0 + row and q, d8,
        // s8 at col0 + m_cols columns; `enqueue_gemv_q5_1` passes the
        // activation's own q_stride and refuses m_cols outside 1..=8.
        let f = unsafe {
            q5_row_dot(
                w,
                q,
                d8,
                s8,
                k_blocks as usize,
                q_stride as usize,
                q_stride as usize + 2 * k_blocks as usize,
                row0 as usize + row,
                col0 as usize,
                m_cols as usize,
                lane,
                true,
            )
        };
        let s = reduce_cols(f, m_cols as usize);
        if lane == 0 {
            let yb = y0 as usize + row * m_cols as usize;
            // SAFETY: row < n_rows, so the slots written below lie in
            // yb .. yb + m_cols <= y0 + n_rows*m_cols <= y.len(), the launch
            // contract's bound; only lane 0 of the row's warp writes.
            unsafe {
                *y.get_unchecked_mut(yb) = s[0];
                if m_cols > 1 {
                    *y.get_unchecked_mut(yb + 1) = s[1];
                }
                if m_cols > 2 {
                    *y.get_unchecked_mut(yb + 2) = s[2];
                }
                if m_cols > 3 {
                    *y.get_unchecked_mut(yb + 3) = s[3];
                }
                if m_cols > 4 {
                    *y.get_unchecked_mut(yb + 4) = s[4];
                }
                if m_cols > 5 {
                    *y.get_unchecked_mut(yb + 5) = s[5];
                }
                if m_cols > 6 {
                    *y.get_unchecked_mut(yb + 6) = s[6];
                }
                if m_cols > 7 {
                    *y.get_unchecked_mut(yb + 7) = s[7];
                }
            }
        }
    }

    /// Q5_0 gemv over expert slots selected on the device (the MoE down
    /// projection, decode shape): one launch computes `n_slots` experts of
    /// the resident flat stack — `n_experts * rows_per_expert` rows of
    /// `5·k_blocks + s_words` words as `q5_0_gemv` takes them — where slot s
    /// reads activation column
    /// `s` of the q8 scratch (each expert's down input differs) and writes
    /// `y[s*rows_per_expert + r]`; m_cols = 1 per slot. The selected ids
    /// are read from `sel`, a device buffer, so the launch is addressable
    /// from inside a captured graph whose replay consumes whatever a
    /// router kernel last wrote there. The per-row body is `q5_row_dot`
    /// (col0 = slot, m_cols = 1), bit-identical to `q5_0_gemv` run with
    /// row0 = sel[s]*rows_per_expert, col0 = s.
    ///
    /// An id >= n_experts cannot be rejected by the host contract (it
    /// lives in device memory): the slot's warps return before their first
    /// load — warp-uniform, no divergent branch — leaving that slot of `y`
    /// untouched and every other slot unaffected. [`HOST`] is a slot the
    /// host tier serves and raises nothing; any other id past the stack
    /// raises [`FaultSite::ExpertId`] on `fault` first.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            w.len() >= n_experts * rows_per_expert * (5 * k_blocks + s_words),
            q.len() >= n_slots * q_stride,
            d8.len() >= n_slots * k_blocks,
            s8.len() >= n_slots * k_blocks,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q5_0_gemv_sel(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        s8: &[i32],
        sel: &[u32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let _ = s8;
        let row = thread::index_1d().get() / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes of the warp share `row`, hence
        // `slot`), so the out-of-range return below never diverges a warp.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let id = id as usize;
        // SAFETY: id < n_experts and slot < n_slots, so `requires` bounds w at
        // the row and q, d8 at column slot.
        let f = unsafe {
            q5_0_row_dot_1col(
                w,
                q,
                d8,
                k_blocks as usize,
                q_stride as usize,
                5 * k_blocks as usize + s_words as usize,
                id * rows_per_expert as usize + row % rows_per_expert as usize,
                slot,
                lane,
            )
        };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_slots*rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s;
            }
        }
    }

    /// [`q5_0_gemv_sel`] where `slots_per_col` consecutive slots share one
    /// activation column (`col = slot / slots_per_col`): for an ungated Q5_0
    /// routed up projection, every slot of a token reads the single quantized
    /// column without replicating it `slots_per_col` times.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * s_words >= k_blocks,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            w.len() >= n_experts * rows_per_expert * (5 * k_blocks + s_words),
            q.len() >= m_cols * q_stride,
            d8.len() >= m_cols * k_blocks,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q5_0_gemv_sel_shared(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        k_blocks: u32,
        s_words: u32,
        q_stride: u32,
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let row = thread::index_1d().get() / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; warp-uniform.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let col = slot / slots_per_col as usize;
        // SAFETY: id < n_experts, slot < n_slots <= m_cols * slots_per_col so
        // col < m_cols, bounding w, q and d8 by the launch contract.
        let f = unsafe {
            q5_0_row_dot_1col(
                w,
                q,
                d8,
                k_blocks as usize,
                q_stride as usize,
                5 * k_blocks as usize + s_words as usize,
                id as usize * rows_per_expert as usize + row % rows_per_expert as usize,
                col,
                lane,
            )
        };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_slots * rows_per_expert <= y.len().
            unsafe {
                *y.get_unchecked_mut(row) = s;
            }
        }
    }

    /// Warp-uniform reduction of the eight accumulators. m_cols is a
    /// launch-wide constant, so every lane takes the same branch and the
    /// shuffles stay warp-collective; inactive columns keep their zero
    /// accumulator. Callers must invoke this from all 32 lanes of one warp.
    fn reduce_cols(f: [f32; 8], m_cols: usize) -> [f32; 8] {
        let s0 = warp::reduce_sum_f32(f[0]);
        let s1 = if m_cols > 1 {
            warp::reduce_sum_f32(f[1])
        } else {
            0.0
        };
        let s2 = if m_cols > 2 {
            warp::reduce_sum_f32(f[2])
        } else {
            0.0
        };
        let s3 = if m_cols > 3 {
            warp::reduce_sum_f32(f[3])
        } else {
            0.0
        };
        let s4 = if m_cols > 4 {
            warp::reduce_sum_f32(f[4])
        } else {
            0.0
        };
        let s5 = if m_cols > 5 {
            warp::reduce_sum_f32(f[5])
        } else {
            0.0
        };
        let s6 = if m_cols > 6 {
            warp::reduce_sum_f32(f[6])
        } else {
            0.0
        };
        let s7 = if m_cols > 7 {
            warp::reduce_sum_f32(f[7])
        } else {
            0.0
        };
        [s0, s1, s2, s3, s4, s5, s6, s7]
    }
}

// ------------------------------------------------------------------- host

/// q8_1 activation scratch for up to `m` columns of `k` values (k a multiple
/// of 32), in the straight 32-value-block geometry the q5 gemvs read — not
/// `Q8Act`, whose layout is permuted for the K-quant lanes. One set per
/// distinct input site.
///
/// Buffer sizes (the quantizer's launch contract verbatim): per column
/// `q_stride = 256*ceil(k_blocks/32)` u32 words (256 per 32-block window; the
/// padding past `8*k_blocks` is never touched), `k_blocks = k/32` i32 block
/// sums and `k_blocks` f32 block scales.
pub struct Q8Blocks32 {
    pub(crate) q: DeviceBuffer<u32>,
    pub(crate) s8: DeviceBuffer<i32>,
    pub(crate) d8: DeviceBuffer<f32>,
    m: usize,
    k: usize,
    q_stride: usize,
}

impl Q8Blocks32 {
    /// Allocate for `m` (1..=8) columns of `k` values. Load-time only.
    pub fn new(stream: &CudaStream, k: usize, m: usize) -> Result<Self, GpuError> {
        if !(1..=8).contains(&m) {
            return Err(GpuError::shape(
                "Q8Blocks32::new",
                format!("1 <= m <= 8, got {m}"),
            ));
        }
        Q8Blocks32::alloc("Q8Blocks32::new", stream, k, m)
    }

    /// Allocate for `cols` (1..=[`crate::tensor::Q8ACT_MAX_SLOTS`]) columns
    /// of `k` values, one per expert slot: the input of a `_sel` down, which
    /// reads column `s` for slot `s`, and of the quantizer that writes it. The
    /// multi-column gemvs refuse more than eight columns by their own check.
    /// Load-time only.
    pub fn with_slots(stream: &CudaStream, k: usize, cols: usize) -> Result<Self, GpuError> {
        let max = crate::tensor::Q8ACT_MAX_SLOTS;
        if !(1..=max).contains(&cols) {
            return Err(GpuError::shape(
                "Q8Blocks32::with_slots",
                format!("1 <= cols <= {max}, got {cols}"),
            ));
        }
        Q8Blocks32::alloc("Q8Blocks32::with_slots", stream, k, cols)
    }

    /// The three buffers for `m` columns of `k` values, `k` checked here.
    fn alloc(
        what: &'static str,
        stream: &CudaStream,
        k: usize,
        m: usize,
    ) -> Result<Self, GpuError> {
        if k == 0 || !k.is_multiple_of(32) {
            return Err(GpuError::shape(
                what,
                format!("k must be a positive multiple of 32, got {k}"),
            ));
        }
        let k_blocks = k / 32;
        let q_stride = 256 * k_blocks.div_ceil(32);
        Ok(Q8Blocks32 {
            q: DeviceBuffer::zeroed(stream, q_stride * m)?,
            s8: DeviceBuffer::zeroed(stream, k_blocks * m)?,
            d8: DeviceBuffer::zeroed(stream, k_blocks * m)?,
            m,
            k,
            q_stride,
        })
    }

    /// Quantized columns available (the allocation width).
    pub(crate) fn m(&self) -> usize {
        self.m
    }

    /// Values per column.
    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// u32 words per column of `q` (window-padded; see the struct doc).
    pub(crate) fn q_stride(&self) -> usize {
        self.q_stride
    }

    /// Read the three buffers back to the host — a gate's comparison between
    /// two paths (the fields are crate-private). Diagnostic readback:
    /// synchronizes `stream`, so load-time/gate use only, never inside a
    /// graph capture.
    pub fn readback(&self, stream: &CudaStream) -> Result<Q8Blocks32Host, GpuError> {
        Ok(Q8Blocks32Host {
            q: self.q.to_host_vec(stream)?,
            s8: self.s8.to_host_vec(stream)?,
            d8: self.d8.to_host_vec(stream)?,
        })
    }
}

/// The three buffers of a `Q8Blocks32` on the host, as `readback` returns
/// them.
pub struct Q8Blocks32Host {
    pub q: Vec<u32>,
    pub s8: Vec<i32>,
    pub d8: Vec<f32>,
}

impl Q8Blocks32Host {
    /// Column `c` of a form of `cols` columns of `k` values: its codes in
    /// value order and its scale a 32-value block.
    pub fn column(&self, c: usize, k: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
        let kb = k / 32;
        let q_stride = self.q.len() / cols;
        let mut q = vec![0i8; k];
        for b in 0..kb {
            for i in 0..8 {
                let word = self.q[c * q_stride + 256 * (b >> 5) + 32 * i + (b & 31)];
                for (v, byte) in word.to_le_bytes().into_iter().enumerate() {
                    q[32 * b + 4 * i + v] = byte as i8;
                }
            }
        }
        (q, self.d8[c * kb..(c + 1) * kb].to_vec())
    }
}

/// The bytes of one gguf Q5_0 block: f16 `d`, the high-bit word `qh` at
/// byte 2, the 16 nibble bytes `qs` at byte 6.
const Q5_0_BLOCK_BYTES: usize = 22;

/// Repack `rows` rows of raw gguf Q5_0 bytes (22 B per 32-value block: d f16,
/// qh u32 at +2, 16 qs bytes at +6) into the gemv weight layout, the file's
/// bytes regrouped by kind so a warp's lanes, one block each, load
/// consecutive words: per row of `kb = k/32` blocks, [`q5_0_row_words`]
/// words — plane `i < 4` holds block b's `qs` bytes `4i..4i+4` as word
/// `i·kb + b`, plane 4 its `qh` as word `4·kb + b`, then block b's f16 `d`
/// is half `b & 1` (low half for even b) of word `5·kb + b/2`, a last odd
/// half zero. Nothing is decoded here: [`q5_0_block`] unpacks a block's
/// codes `q − 16` and widens `d` in registers. Load-time cost.
pub fn pack_q5_0(bytes: &[u8], k: usize, rows: usize) -> Result<Vec<u32>, GpuError> {
    let k_blocks = q5_blocks("pack_q5_0", bytes, k, rows, Q5_0_BLOCK_BYTES)?;
    let row_words = q5_0_row_words(k_blocks);
    let mut out = vec![0u32; row_words * rows];
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    for (r, row) in out.chunks_exact_mut(row_words).enumerate() {
        for b in 0..k_blocks {
            let blk = &bytes[(r * k_blocks + b) * Q5_0_BLOCK_BYTES..][..Q5_0_BLOCK_BYTES];
            for i in 0..4 {
                row[i * k_blocks + b] = word(&blk[6 + 4 * i..]);
            }
            row[4 * k_blocks + b] = word(&blk[2..]);
            let d = u32::from(u16::from_le_bytes([blk[0], blk[1]]));
            row[5 * k_blocks + b / 2] |= d << (16 * (b % 2));
        }
    }
    Ok(out)
}

/// Repack `rows` rows of raw gguf Q5_1 bytes (24 B per block: d f16, m f16,
/// qh u32 at +4, 16 qs bytes at +8) into the gemv weight layout: per row
/// `q_stride + 2*k/32` words — the code section (byte v of block b's word i
/// is the unsigned 0..31 code of value `32b + 4i + v`; word i at `256*(b>>5)
/// + 32*i + (b&31)`, window padding zero, `q_stride = 256*ceil(k/1024)`),
/// then `k/32` f32 scales d, then `k/32` f32 mins m (value = q5·d + m). The
/// gemv adds `m·(block sum)` as the offset term. Load-time cost.
pub fn pack_q5_1(bytes: &[u8], k: usize, rows: usize) -> Result<Vec<u32>, GpuError> {
    let k_blocks = q5_blocks("pack_q5_1", bytes, k, rows, 24)?;
    let q_stride = 256 * k_blocks.div_ceil(32);
    let row_words = q_stride + 2 * k_blocks;
    let mut out = vec![0u32; row_words * rows];
    for (r, row) in out.chunks_exact_mut(row_words).enumerate() {
        for b in 0..k_blocks {
            let blk = &bytes[(r * k_blocks + b) * 24..][..24];
            let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let m = half_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            row[q_stride + b] = d.to_bits();
            row[q_stride + k_blocks + b] = m.to_bits();
            let wbase = 256 * (b >> 5) + (b & 31);
            for j in 0..16usize {
                let qs = blk[8 + j];
                // The fifth bit of value j is qh bit j, of value 16+j qh bit
                // 16+j (ggml's xh_0/xh_1 shifts, scalar form).
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let lo = u32::from(qs & 0x0f) | xh0;
                let hi = u32::from(qs >> 4) | xh1;
                let sh = 8 * u32::try_from(j % 4).expect("j % 4 < 4");
                row[wbase + 32 * (j / 4)] |= lo << sh;
                row[wbase + 32 * (j / 4 + 4)] |= hi << sh;
            }
        }
    }
    Ok(out)
}

/// The block count `k/32` of a q5 repack of `rows` rows of `k` values from
/// `bytes`, `blk_bytes` a block; a `k` that is not a positive multiple of 32
/// or `bytes` shorter than the rows is refused by name.
fn q5_blocks(
    what: &'static str,
    bytes: &[u8],
    k: usize,
    rows: usize,
    blk_bytes: usize,
) -> Result<usize, GpuError> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(GpuError::shape(
            what,
            format!("k must be a positive multiple of 32, got {k}"),
        ));
    }
    let need = k / 32 * blk_bytes * rows;
    if bytes.len() < need {
        return Err(GpuError::shape(
            what,
            format!(
                "bytes.len() {len} < k/32 * block * rows = {need}",
                len = bytes.len()
            ),
        ));
    }
    Ok(k / 32)
}

/// What the card-slot quantizers check before they launch: the slots'
/// columns `q.cols` non-empty and inside `act`, `q.x` holding `x_cols`
/// columns of `act.k()` values, a place a slot and at least one card expert.
/// Returns the launch's slot count.
fn check_sel(
    what: &'static str,
    q: &QuantSel<'_>,
    act: &Q8Blocks32,
    x_cols: usize,
) -> Result<usize, GpuError> {
    let (k, m) = (act.k(), q.cols.len());
    if m == 0 || q.cols.end > act.m() || q.x.len() < x_cols * k || q.sel.len() < m || q.n_card == 0
    {
        return Err(GpuError::shape(
            what,
            format!(
                "columns {:?} of {k} values from {} values ({x_cols} source columns needed) \
                 into {} columns, {} places, a card of {} experts: the columns non-empty and \
                 inside both, a place a column, at least one expert",
                q.cols,
                q.x.len(),
                act.m(),
                q.sel.len(),
                q.n_card
            ),
        ));
    }
    Ok(m)
}

/// The loaded q5 device module and its enqueue API. Every enqueue is
/// asynchronous, allocation-free and capturable (the engine stream; never the
/// null stream).
pub struct Q5Kernels {
    module: q5_kernels::LoadedModule,
    /// The fault word of the `Gpu` that owns the context: what the `_sel`
    /// gemv's id past the stack raises into.
    fault: Arc<DeviceBuffer<u32>>,
}

impl Q5Kernels {
    /// Load this file's device bundle into `ctx`, raising into `word`, the
    /// fault word of the `Gpu` that owns `ctx` ([`crate::Gpu::fault_word`]);
    /// a word of another context is refused. Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        word: &Arc<DeviceBuffer<u32>>,
    ) -> Result<Q5Kernels, GpuError> {
        let fault = crate::module_fault_word(ctx, word, "Q5Kernels::load")?;
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(q5_kernels, ctx)? };
        Ok(Q5Kernels { module, fault })
    }

    /// Enqueue the q8 quantization of `x` — `act.m()` columns of `act.k()`
    /// f32, concatenated — into `act`. A non-finite value raises `fault`.
    pub fn enqueue_quantize_q8(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (m, k_blocks, q_stride) = (act.m(), act.k() / 32, act.q_stride());
        if x.len() < m * k_blocks * 32 {
            return Err(GpuError::shape(
                "enqueue_quantize_q8",
                format!(
                    "x.len() {len} < m*k = {need}",
                    len = x.len(),
                    need = m * k_blocks * 32
                ),
            ));
        }
        let n_groups = k_blocks.div_ceil(4);
        let what = "enqueue_quantize_q8";
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let m = launch_u32(what, "m", m)?;
        let n_groups = launch_u32(what, "n_groups", n_groups)?;
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", q_stride)?;
        let prep =
            self.module
                .prepare_q5_quantize_q8(LaunchConfig1D::new(grid.div_ceil(8), 256, 0))?;
        self.module.q5_quantize_q8(
            stream,
            &prep,
            x,
            m,
            n_groups,
            k_blocks,
            q_stride,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue [`q5_kernels::q5_quantize_q8_relu_sqr`]: `max(x, 0)²` quantized
    /// into `act`, bit for bit `elem::relu_sqr` followed by `enqueue_quantize_q8`.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_q8_relu_sqr(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (m, k_blocks, q_stride) = (act.m(), act.k() / 32, act.q_stride());
        if x.len() < m * k_blocks * 32 {
            return Err(GpuError::shape(
                "enqueue_quantize_q8_relu_sqr",
                format!("x.len() {} < m*k = {}", x.len(), m * k_blocks * 32),
            ));
        }
        let n_groups = k_blocks.div_ceil(4);
        let what = "enqueue_quantize_q8_relu_sqr";
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep = self
            .module
            .prepare_q5_quantize_q8_relu_sqr(LaunchConfig1D::new(grid.div_ceil(8), 256, 0))?;
        self.module.q5_quantize_q8_relu_sqr(
            stream,
            &prep,
            x,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue the q8 quantization of the first `m` (`1..=act.m()`) columns of
    /// `x` into columns `0..m` of `act`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_q8_cols(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Blocks32,
        m: usize,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_quantize_q8_cols";
        let (k_blocks, q_stride) = (act.k() / 32, act.q_stride());
        if m == 0 || m > act.m() || x.len() < m * k_blocks * 32 {
            return Err(GpuError::shape(
                what,
                format!(
                    "m={m} (act.m()={}), x.len() {} < {}",
                    act.m(),
                    x.len(),
                    m * k_blocks * 32
                ),
            ));
        }
        let n_groups = k_blocks.div_ceil(4);
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep =
            self.module
                .prepare_q5_quantize_q8(LaunchConfig1D::new(grid.div_ceil(8), 256, 0))?;
        self.module.q5_quantize_q8(
            stream,
            &prep,
            x,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue [`q5_kernels::q5_quantize_q8_sel`]: the 32-value q8_1 form of
    /// the columns `q.cols` of `q.x` whose slot's place is on the card
    /// ([`QuantSel`], the K-quant quantizer's selection), into the same
    /// columns of `act`; every other column of `act` keeps what it held, and
    /// one whose place is in `[n_card, HOST)` raises [`FaultSite::ExpertId`]
    /// on `fault`. The input of a `_sel` down over the card's slots
    /// (`q5_1_gemv_sel`). One
    /// launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_q8_sel(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_quantize_q8_sel";
        let m = check_sel(what, q, act, q.cols.end)?;
        let (k_blocks, q_stride) = (act.k() / 32, act.q_stride());
        let n_groups = k_blocks.div_ceil(4);
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep = self.module.prepare_q5_quantize_q8_sel(LaunchConfig1D::new(
            grid.div_ceil(8),
            256,
            0,
        ))?;
        self.module.q5_quantize_q8_sel(
            stream,
            &prep,
            q.x,
            q.sel,
            launch_u32(what, "c0", q.cols.start)?,
            launch_u32(what, "m_cols", m)?,
            launch_u32(what, "n_card", q.n_card)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue [`q5_kernels::q5_quantize_q8_rep`]: [`Self::
    /// enqueue_quantize_q8_sel`] with `rep` consecutive columns sharing one
    /// source column: column `c` of `q.cols` of `act` is the 32-value q8_1
    /// form of column `c / rep` of `q.x` (`ceil(q.cols.end / rep)` columns of
    /// `act.k()` values), for the slots the card serves; the other columns of
    /// `act` and the faults are that launcher's. A token's normed row quantized
    /// into the columns of its `rep` slots is the input of an ungated up `_sel`
    /// over the card's slots. One launch. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_quantize_q8_rep(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        rep: usize,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_quantize_q8_rep";
        if rep == 0 {
            return Err(GpuError::shape(
                what,
                "rep must be at least 1, the columns a source column fills".to_owned(),
            ));
        }
        let x_rows = q.cols.end.div_ceil(rep);
        let m = check_sel(what, q, act, x_rows)?;
        let (k_blocks, q_stride) = (act.k() / 32, act.q_stride());
        let n_groups = k_blocks.div_ceil(4);
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep = self.module.prepare_q5_quantize_q8_rep(LaunchConfig1D::new(
            grid.div_ceil(8),
            256,
            0,
        ))?;
        self.module.q5_quantize_q8_rep(
            stream,
            &prep,
            q.x,
            q.sel,
            launch_u32(what, "rep", rep)?,
            launch_u32(what, "x_rows", x_rows)?,
            launch_u32(what, "c0", q.cols.start)?,
            launch_u32(what, "m_cols", m)?,
            launch_u32(what, "n_card", q.n_card)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue [`q5_kernels::q5_quantize_q8_sel_relu_sqr`]: [`Self::
    /// enqueue_quantize_q8_sel`] over `max(v, 0)²` of each value, the up rows
    /// of a relu² expert as the input of its down `_sel`. The bytes are
    /// `ElemKernels::enqueue_relu_sqr` then `enqueue_quantize_q8_sel`'s; a
    /// non-finite value of a card column refuses its block and raises
    /// [`FaultSite::Q5Quant`] on `fault`. One launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_quantize_q8_sel_relu_sqr(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_quantize_q8_sel_relu_sqr";
        let m = check_sel(what, q, act, q.cols.end)?;
        let (k_blocks, q_stride) = (act.k() / 32, act.q_stride());
        let n_groups = k_blocks.div_ceil(4);
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep = self
            .module
            .prepare_q5_quantize_q8_sel_relu_sqr(LaunchConfig1D::new(grid.div_ceil(8), 256, 0))?;
        self.module.q5_quantize_q8_sel_relu_sqr(
            stream,
            &prep,
            q.x,
            q.sel,
            launch_u32(what, "c0", q.cols.start)?,
            launch_u32(what, "m_cols", m)?,
            launch_u32(what, "n_card", q.n_card)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }

    /// Both MoE quantizations in one launch: `xa` into the routed experts'
    /// 32-value scratch `a`, `xb` into the shared expert's q8_1 scratch `b`.
    /// The bytes are the ones `enqueue_quantize_q8(xa, a)` and
    /// `Gpu::enqueue_quantize_q8_1(xb, b)` write, so the two sources must
    /// not alias and the caller must have enqueued both producers first.
    /// A non-finite value in either raises `fault` (the q5 arm as
    /// [`FaultSite::Q5Quant`], the q8_1 arm as [`FaultSite::QuantColumn`]).
    /// Asynchronous, allocation-free, capturable.
    pub(crate) fn enqueue_quantize_q8_pair(
        &self,
        stream: &CudaStream,
        xa: &DeviceBuffer<f32>,
        a: &mut Q8Blocks32,
        xb: &DeviceBuffer<f32>,
        b: &mut crate::tensor::Q8Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (m_a, k_blocks, q_stride) = (a.m(), a.k() / 32, a.q_stride());
        if xa.len() < m_a * k_blocks * 32 {
            return Err(GpuError::shape(
                "enqueue_quantize_q8_pair",
                format!(
                    "xa.len() {len} < m*k = {need}",
                    len = xa.len(),
                    need = m_a * k_blocks * 32
                ),
            ));
        }
        let (m_b, n_sb) = (b.m(), b.n_sb());
        if xb.len() < m_b * b.k() {
            return Err(GpuError::shape(
                "enqueue_quantize_q8_pair",
                format!(
                    "xb.len() {len} < m*k = {need}",
                    len = xb.len(),
                    need = m_b * b.k()
                ),
            ));
        }
        let n_groups = k_blocks.div_ceil(4);
        let blocks = m_a * n_groups + m_b * 2 * n_sb;
        let what = "enqueue_quantize_q8_pair";
        let blocks = launch_u32(what, "grid", blocks)?;
        let m_a = launch_u32(what, "a.m()", m_a)?;
        let n_groups = launch_u32(what, "n_groups", n_groups)?;
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", q_stride)?;
        let m_b = launch_u32(what, "b.m()", m_b)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let prep = self
            .module
            .prepare_q5_q8_1_quantize_pair(LaunchConfig1D::new(blocks.div_ceil(8), 256, 0))?;
        self.module.q5_q8_1_quantize_pair(
            stream,
            &prep,
            xa,
            xb,
            m_a,
            n_groups,
            k_blocks,
            q_stride,
            m_b,
            n_sb,
            n_sb.div_ceil(2),
            n_sb.div_ceil(4),
            &mut a.q,
            &mut a.s8,
            &mut a.d8,
            &mut b.q3,
            &mut b.q4,
            &mut b.q6,
            &mut b.s8,
            &mut b.d8,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue `y[y0 + r*m_cols + c] = w_row(row0 + r) · act column
    /// (col0 + c)` for Q5_0 weights packed by `pack_q5_0` — `w` uploaded
    /// with `cols = q5_0_row_words(k/32)` over the whole flat stack, so
    /// experts are reached by `row0` without a gather copy.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher: one argument per kernel argument it binds (rust-quality R8)"
    )]
    pub fn enqueue_gemv_q5_0(
        &self,
        stream: &CudaStream,
        w: &crate::DeviceTensor<u32>,
        act: &Q8Blocks32,
        row0: usize,
        n_rows: usize,
        col0: usize,
        m_cols: usize,
        y: &mut DeviceBuffer<f32>,
        y0: usize,
    ) -> Result<(), GpuError> {
        let k_blocks = act.k() / 32;
        if w.cols() != q5_0_row_words(k_blocks) {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0",
                format!(
                    "Q5_0 row is 5·k/32 + ⌈k/64⌉ = {} words, got cols {}",
                    q5_0_row_words(k_blocks),
                    w.cols()
                ),
            ));
        }
        if w.rows() < row0 + n_rows || n_rows == 0 {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0",
                format!(
                    "rows {rows} < row0 {row0} + n_rows {n_rows} or n_rows == 0",
                    rows = w.rows()
                ),
            ));
        }
        if !(1..=8).contains(&m_cols) || col0 + m_cols > act.m() {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0",
                format!(
                    "need 1 <= m_cols <= 8 and col0 + m_cols <= {}, got col0 {col0} m_cols {m_cols}",
                    act.m()
                ),
            ));
        }
        if y.len() < y0 + n_rows * m_cols {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0",
                format!(
                    "y.len() {len} < y0 + n_rows*m_cols = {need}",
                    len = y.len(),
                    need = y0 + n_rows * m_cols
                ),
            ));
        }
        let what = "enqueue_gemv_q5_0";
        let s_words = launch_u32(what, "s_words", k_blocks.div_ceil(2))?;
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", act.q_stride())?;
        let row0 = launch_u32(what, "row0", row0)?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let col0 = launch_u32(what, "col0", col0)?;
        let m_cols_u = launch_u32(what, "m_cols", m_cols)?;
        let y0 = launch_u32(what, "y0", y0)?;
        if m_cols == 1 && n_rows <= 2560 {
            let prep =
                self.module
                    .prepare_q5_0_gemv_w2(LaunchConfig1D::new(n_rows.div_ceil(2), 64, 0))?;
            self.module.q5_0_gemv_w2(
                stream,
                &prep,
                w.buf(),
                &act.q,
                &act.d8,
                k_blocks,
                s_words,
                q_stride,
                row0,
                n_rows,
                col0,
                y0,
                y,
            )?;
        } else {
            let prep =
                self.module
                    .prepare_q5_0_gemv(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
            self.module.q5_0_gemv(
                stream,
                &prep,
                w.buf(),
                &act.q,
                &act.d8,
                &act.s8,
                k_blocks,
                s_words,
                q_stride,
                row0,
                n_rows,
                col0,
                m_cols_u,
                y0,
                y,
            )?;
        }
        Ok(())
    }

    /// Enqueue three Q5_0 one-column gemvs sharing column 0 of `act` in one
    /// launch (`q5_0_gemv_trio`). Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q5_0_trio(
        &self,
        stream: &CudaStream,
        w: [&crate::DeviceTensor<u32>; 3],
        act: &Q8Blocks32,
        ys: [&mut DeviceBuffer<f32>; 3],
    ) -> Result<(), GpuError> {
        let what = "enqueue_gemv_q5_0_trio";
        let k_blocks = act.k() / 32;
        let rw = q5_0_row_words(k_blocks);
        for (i, (wt, y)) in w.iter().zip(ys.iter()).enumerate() {
            if wt.cols() != rw || wt.rows() == 0 || y.len() < wt.rows() {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "site {i}: {}x{}, want cols {rw}, y.len() {}",
                        wt.rows(),
                        wt.cols(),
                        y.len()
                    ),
                ));
            }
        }
        let total = w[0].rows() + w[1].rows() + w[2].rows();
        let grid = launch_u32(what, "grid", total.div_ceil(2))?;
        let prep = self
            .module
            .prepare_q5_0_gemv_trio(LaunchConfig1D::new(grid, 64, 0))?;
        let [y0, y1, y2] = ys;
        self.module.q5_0_gemv_trio(
            stream,
            &prep,
            w[0].buf(),
            launch_u32(what, "n0", w[0].rows())?,
            w[1].buf(),
            launch_u32(what, "n1", w[1].rows())?,
            w[2].buf(),
            launch_u32(what, "n2", w[2].rows())?,
            &act.q,
            &act.d8,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "s_words", k_blocks.div_ceil(2))?,
            launch_u32(what, "q_stride", act.q_stride())?,
            y0,
            y1,
            y2,
        )?;
        Ok(())
    }

    /// Enqueue two Q5_0 one-column gemvs sharing column 0 of `act` in one
    /// launch (`q5_0_gemv_pair`). Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q5_0_pair(
        &self,
        stream: &CudaStream,
        w: [&crate::DeviceTensor<u32>; 2],
        act: &Q8Blocks32,
        ys: [&mut DeviceBuffer<f32>; 2],
    ) -> Result<(), GpuError> {
        let what = "enqueue_gemv_q5_0_pair";
        let k_blocks = act.k() / 32;
        let rw = q5_0_row_words(k_blocks);
        for (i, (wt, y)) in w.iter().zip(ys.iter()).enumerate() {
            if wt.cols() != rw || wt.rows() == 0 || y.len() < wt.rows() {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "site {i}: {}x{}, want cols {rw}, y.len() {}",
                        wt.rows(),
                        wt.cols(),
                        y.len()
                    ),
                ));
            }
        }
        let total = w[0].rows() + w[1].rows();
        let grid = launch_u32(what, "grid", total.div_ceil(2))?;
        let prep = self
            .module
            .prepare_q5_0_gemv_pair(LaunchConfig1D::new(grid, 64, 0))?;
        let [y0, y1] = ys;
        self.module.q5_0_gemv_pair(
            stream,
            &prep,
            w[0].buf(),
            launch_u32(what, "n0", w[0].rows())?,
            w[1].buf(),
            launch_u32(what, "n1", w[1].rows())?,
            &act.q,
            &act.d8,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "s_words", k_blocks.div_ceil(2))?,
            launch_u32(what, "q_stride", act.q_stride())?,
            y0,
            y1,
        )?;
        Ok(())
    }

    /// Enqueue the device-indirect MoE down projection for Q5_0: one launch
    /// computes `n_slots` experts, slot s writing
    /// `y[s*rows_per_expert .. (s+1)*rows_per_expert]` as
    /// `w[sel[s]*rows_per_expert .. +rows_per_expert] · act` column `s` (m
    /// per slot is 1; `act` holds at least `n_slots` quantized columns).
    /// `w` is the full resident stack packed by `pack_q5_0`,
    /// `cols = q5_0_row_words(k/32)`, `rows` a positive multiple of
    /// `rows_per_expert` (`n_experts = rows/rows_per_expert`). `sel` is a
    /// device buffer of at least `n_slots` ids read by the kernel per
    /// launch, so a captured graph replay picks up new ids written between
    /// replays; an id >= n_experts leaves that slot of `y` untouched, and
    /// one that is not [`HOST`] raises [`FaultSite::ExpertId`] on the owning
    /// `Gpu`'s fault word as an unlabelled launch ([`LAYER_NONE`]).
    /// Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher: one argument per kernel argument it binds (rust-quality R8)"
    )]
    pub fn enqueue_gemv_q5_0_sel(
        &self,
        stream: &CudaStream,
        w: &crate::DeviceTensor<u32>,
        act: &Q8Blocks32,
        sel: &DeviceBuffer<u32>,
        n_slots: usize,
        rows_per_expert: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let fault = crate::sink_over(&self.fault, LAYER_NONE);
        self.enqueue_gemv_q5_0_sel_at(stream, (w, act), (sel, n_slots), rows_per_expert, fault, y)
    }

    /// [`Q5Kernels::enqueue_gemv_q5_0_sel`] raising into `fault`, the sink of
    /// the caller's layer, so an id past the stack names its layer.
    pub fn enqueue_gemv_q5_0_sel_at(
        &self,
        stream: &CudaStream,
        (w, act): (&crate::DeviceTensor<u32>, &Q8Blocks32),
        (sel, n_slots): (&DeviceBuffer<u32>, usize),
        rows_per_expert: usize,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let k_blocks = act.k() / 32;
        if w.cols() != q5_0_row_words(k_blocks) {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0_sel",
                format!(
                    "Q5_0 row is 5·k/32 + ⌈k/64⌉ = {} words, got cols {}",
                    q5_0_row_words(k_blocks),
                    w.cols()
                ),
            ));
        }
        if rows_per_expert == 0 || !w.rows().is_multiple_of(rows_per_expert) {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0_sel",
                format!(
                    "w.rows() {} must be a positive multiple of \
                 rows_per_expert {rows_per_expert}",
                    w.rows()
                ),
            ));
        }
        if n_slots == 0 || n_slots > act.m() || sel.len() < n_slots {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0_sel",
                format!(
                    "need 1 <= n_slots <= act.m() = {} and sel.len() >= \
                 n_slots, got n_slots {n_slots} sel.len() {}",
                    act.m(),
                    sel.len()
                ),
            ));
        }
        if y.len() < n_slots * rows_per_expert {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_0_sel",
                format!(
                    "y.len() {len} < n_slots*rows_per_expert = {need}",
                    len = y.len(),
                    need = n_slots * rows_per_expert
                ),
            ));
        }
        let what = "enqueue_gemv_q5_0_sel";
        let grid = launch_u32(what, "grid", (n_slots * rows_per_expert).div_ceil(8))?;
        let s_words = launch_u32(what, "s_words", k_blocks.div_ceil(2))?;
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", act.q_stride())?;
        let n_experts = launch_u32(what, "n_experts", w.rows() / rows_per_expert)?;
        let rows_per_expert = launch_u32(what, "rows_per_expert", rows_per_expert)?;
        let n_slots = launch_u32(what, "n_slots", n_slots)?;
        let prep = self
            .module
            .prepare_q5_0_gemv_sel(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.q5_0_gemv_sel(
            stream,
            &prep,
            w.buf(),
            &act.q,
            &act.d8,
            &act.s8,
            sel,
            k_blocks,
            s_words,
            q_stride,
            n_experts,
            rows_per_expert,
            n_slots,
            fault,
            y,
        )?;
        Ok(())
    }

    /// [`Self::enqueue_gemv_q5_0_sel_at`] where `slots_per_col` consecutive
    /// slots share one column of `act` (`col = slot / slots_per_col`), reading
    /// `m_cols = ceil(n_slots / slots_per_col)` columns instead of `n_slots`.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q5_0_sel_shared(
        &self,
        stream: &CudaStream,
        (w, act): (&crate::DeviceTensor<u32>, &Q8Blocks32),
        (sel, n_slots, slots_per_col): (&DeviceBuffer<u32>, usize, usize),
        rows_per_expert: usize,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_gemv_q5_0_sel_shared";
        let k_blocks = act.k() / 32;
        if w.cols() != q5_0_row_words(k_blocks) {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q5_0 row is 5·k/32 + ⌈k/64⌉ = {} words, got cols {}",
                    q5_0_row_words(k_blocks),
                    w.cols()
                ),
            ));
        }
        if rows_per_expert == 0 || !w.rows().is_multiple_of(rows_per_expert) || slots_per_col == 0 {
            return Err(GpuError::shape(
                what,
                format!(
                    "w.rows() {}, rows_per_expert {rows_per_expert}, slots_per_col {slots_per_col}",
                    w.rows()
                ),
            ));
        }
        let m_cols = n_slots.div_ceil(slots_per_col);
        if n_slots == 0 || m_cols > act.m() || sel.len() < n_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "n_slots {n_slots}, m_cols {m_cols}, act.m() {}, sel.len() {}",
                    act.m(),
                    sel.len()
                ),
            ));
        }
        if y.len() < n_slots * rows_per_expert {
            return Err(GpuError::shape(
                what,
                format!(
                    "y.len() {} < n_slots*rows_per_expert = {}",
                    y.len(),
                    n_slots * rows_per_expert
                ),
            ));
        }
        let grid = launch_u32(what, "grid", (n_slots * rows_per_expert).div_ceil(8))?;
        let prep = self
            .module
            .prepare_q5_0_gemv_sel_shared(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.q5_0_gemv_sel_shared(
            stream,
            &prep,
            w.buf(),
            &act.q,
            &act.d8,
            sel,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "s_words", k_blocks.div_ceil(2))?,
            launch_u32(what, "q_stride", act.q_stride())?,
            launch_u32(what, "n_experts", w.rows() / rows_per_expert)?,
            launch_u32(what, "rows_per_expert", rows_per_expert)?,
            launch_u32(what, "n_slots", n_slots)?,
            launch_u32(what, "m_cols", m_cols)?,
            launch_u32(what, "slots_per_col", slots_per_col)?,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the Q5_1 counterpart of `enqueue_gemv_q5_0` — `w` packed by
    /// `pack_q5_1` with `cols = q_stride + 2*k/32`.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher: one argument per kernel argument it binds (rust-quality R8)"
    )]
    pub fn enqueue_gemv_q5_1(
        &self,
        stream: &CudaStream,
        w: &crate::DeviceTensor<u32>,
        act: &Q8Blocks32,
        row0: usize,
        n_rows: usize,
        col0: usize,
        m_cols: usize,
        y: &mut DeviceBuffer<f32>,
        y0: usize,
    ) -> Result<(), GpuError> {
        let k_blocks = act.k() / 32;
        if w.cols() != act.q_stride() + 2 * k_blocks {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_1",
                format!(
                    "Q5_1 row is q_stride + 2*k/32 = {} words, got cols {}",
                    act.q_stride() + 2 * k_blocks,
                    w.cols()
                ),
            ));
        }
        if w.rows() < row0 + n_rows || n_rows == 0 {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_1",
                format!(
                    "rows {rows} < row0 {row0} + n_rows {n_rows} or n_rows == 0",
                    rows = w.rows()
                ),
            ));
        }
        if !(1..=8).contains(&m_cols) || col0 + m_cols > act.m() {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_1",
                format!(
                    "need 1 <= m_cols <= 8 and col0 + m_cols <= {}, got col0 {col0} m_cols {m_cols}",
                    act.m()
                ),
            ));
        }
        if y.len() < y0 + n_rows * m_cols {
            return Err(GpuError::shape(
                "enqueue_gemv_q5_1",
                format!(
                    "y.len() {len} < y0 + n_rows*m_cols = {need}",
                    len = y.len(),
                    need = y0 + n_rows * m_cols
                ),
            ));
        }
        let what = "enqueue_gemv_q5_1";
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", act.q_stride())?;
        let row0 = launch_u32(what, "row0", row0)?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let col0 = launch_u32(what, "col0", col0)?;
        let m_cols = launch_u32(what, "m_cols", m_cols)?;
        let y0 = launch_u32(what, "y0", y0)?;
        let prep =
            self.module
                .prepare_q5_1_gemv(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module.q5_1_gemv(
            stream,
            &prep,
            w.buf(),
            &act.q,
            &act.d8,
            &act.s8,
            k_blocks,
            q_stride,
            row0,
            n_rows,
            col0,
            m_cols,
            y0,
            y,
        )?;
        Ok(())
    }
}
