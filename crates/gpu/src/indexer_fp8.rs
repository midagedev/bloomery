//! Mistral 5's FP8 indexer on the card: a third instance beside `indexer`'s V4.1 (32 heads, f16 keys) and ERNIE (64 heads,
//! f32 keys) ones, in a file of its own so that the entries of `indexer` stay the text they were.
//!
//! The score pass serves Mistral 5's indexer (`m5_indexer_score`: the Nano's 4
//! heads of 128, FP8; `m5_indexer_score_h8`: the Flash's 8, the same body
//! with every column of the B tile live and one more add across the quad). Its keys are the reference's 132-byte rows (128 e4m3 codes, then
//! the key's f32 scale: [`KEY_WORDS_M5`] u32 words), written by
//! `m5_index_key_append` (the LayerNorm in f64 as the reference holds it, then
//! one power-of-two scale and the codes). The query is the caller's gemv of
//! the LayerNorm'd input, raw: every block quantizes the token's four heads
//! itself (each head's `amax/448` rounded up to a power of two through the
//! exponent bits, e4m3 codes to nearest even) and folds the head's scale into
//! its weight (`(w · scale) · weights_scale`, the reference's order). A code
//! is exact in f16, so the dot product is the tensor cores' own: one
//! `mma.m16n8k16` per 16 dims with the key rows as the A tile (16 keys), the
//! query's four heads as the B tile's first four columns and the other four
//! zero, eight k-steps, an f32 accumulator row per key and head. The dims
//! are permuted the same way in both operands (the lane's word of four
//! consecutive codes is the lane's two registers), so a key row is read as
//! eight u32 loads a lane, no unpack in memory. The score is `Σ_h w'_h ·
//! relu(dot_h · key_scale)`, the head sum two products then one add across the
//! quad; `-0` is stored as `+0`. The histogram and the top-k pass are the
//! 32-head pass's. With `n_vis <= top_k` the pass writes nothing (the list is
//! every row).
//!
//! The histogram and the top-k pass are `indexer`'s: [`IndexerFp8Kernels::enqueue_topk`] is [`IndexerF32Kernels::enqueue_topk`]
//! over this pass's scores.

use crate::fault::{FaultSink, FaultSite};
use crate::indexer::{HEAD_DIM, HIST_BINS, IndexerF32Kernels, TopkArgs};
use crate::qsa::order_key;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32, DeviceAtomicU32};
use cuda_device::f16x2::mul_f16x2;
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::prmt::prmt;
use cuda_device::wmma::mma_m16n8k16_f32_f16;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Warps of a score block, and its threads: `indexer`'s.
const SCORE_WARPS: usize = 8;
const SCORE_THREADS: u32 = 256;
const _: () = assert!(SCORE_WARPS * 32 == SCORE_THREADS as usize);

/// Query heads of Mistral 5's FP8 indexer (`dsa.n_heads`); its heads are
/// [`HEAD_DIM`] wide.
pub const HEADS_M5: usize = 4;
/// Query heads of the wider Mistral 5 (Flash).
pub const HEADS_M5X2: usize = 2 * HEADS_M5;
/// u32 words of one Mistral 5 index-key row: the [`HEAD_DIM`] e4m3 codes, four
/// to a word (dims `4w ..`, the first the low byte), then the key's f32
/// scale: the reference's 132 bytes.
pub const KEY_WORDS_M5: usize = HEAD_DIM / 4 + 1;
/// Keys one warp scores per step of `m5_indexer_score`: an `mma` m-tile.
const M5_TILE_KEYS: usize = 16;
/// `mma` k-steps over a head.
const M5_K_STEPS: usize = HEAD_DIM / 16;
/// Threads of `m5_index_key_append`'s block: a warp a token.
const M5_APPEND_WARPS: usize = 4;
/// The largest finite e4m3 value; a group's scale is its `amax / 448` rounded
/// up to a power of two.
const E4M3_MAX: f32 = 448.0;
const _: () = assert!(HEAD_DIM == 128 && KEY_WORDS_M5 == 33 && M5_K_STEPS == 8);

// ------------------------------------------------------------------ cores

/// `x` where it is above zero, `+0` elsewhere (NaN included).
#[inline(always)]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

/// The e4m3 (`float8_e4m3fn`) code of `x` clamped to `±448`, round to nearest
/// even, bit for bit the host reference's `e4m3_encode`
/// (`model::arch::mistral5::attn`): below `2^-6` whole multiples of `2^-9`
/// (the magic-number round of `rope_neox::nearest_int`), else the top three
/// mantissa bits with the rounding carry moving into the exponent. A NaN
/// gives an arbitrary byte; the callers raise before they store.
#[inline(always)]
#[allow(
    clippy::manual_clamp,
    reason = "device code: two compares, with no call and no panic path for the codegen to carry"
)]
fn e4m3_code(x: f32) -> u32 {
    let x = if x > E4M3_MAX {
        E4M3_MAX
    } else if x < -E4M3_MAX {
        -E4M3_MAX
    } else {
        x
    };
    let bits = x.to_bits();
    let sign = (bits >> 24) & 0x80;
    let mag = bits & 0x7FFF_FFFF;
    let code = if mag < 0x3C80_0000 {
        let v = f32::from_bits(mag) * 512.0;
        ((v + 12_582_912.0).to_bits() & 0x007F_FFFF).wrapping_sub(0x0040_0000)
    } else {
        ((mag + 0x7_FFFF + ((mag >> 20) & 1)) >> 20).wrapping_sub(120 << 3)
    };
    sign | (code & 0x7F)
}

/// A group's scale: `max(amax, floor) / 448` in f32, rounded up to a power of
/// two through the exponent bits (`(bits + 0x7FFFFF) & 0x7F800000`), the
/// reference's `pow2_scale`; an all-zero group has scale 0.
#[inline(always)]
fn pow2_scale(amax: f32, floor: f32) -> f32 {
    let a = if amax > floor { amax } else { floor };
    let s = a / E4M3_MAX;
    f32::from_bits(s.to_bits().wrapping_add(0x007F_FFFF) & 0x7F80_0000)
}

/// Four e4m3 codes (byte `i` of `x` is dim `i`) as two f16x2 registers, the
/// low pair first. A code's seven magnitude bits go to f16's bits 13..7 (the
/// same exponent and mantissa fields shifted by the bias gap: the value times
/// `2^-8`, subnormal codes included), its sign to bit 15, and one exact
/// `mul.f16x2` by 256 restores the value. The codes `0x7F` and `0xFF` (NaN in
/// e4m3) decode as ±480: the appends never write them.
#[inline(always)]
fn e4m3x4_to_f16x2(x: u32) -> (u32, u32) {
    let lo = prmt(x, 0, 0x1404);
    let hi = prmt(x, 0, 0x3424);
    (e4m3_pair(lo), e4m3_pair(hi))
}

/// [`e4m3x4_to_f16x2`]'s second step on `[0, a, 0, b]`: the two codes in the
/// high byte of each half.
#[inline(always)]
fn e4m3_pair(t: u32) -> u32 {
    let f = ((t >> 1) & 0x3F80_3F80) | (t & 0x8000_8000);
    mul_f16x2(f, 0x5C00_5C00)
}

/// The score pass of [`indexer_fp8_kernels::m5_indexer_score`] over `HEADS`
/// query heads (4 or 8, a warp each and a B-tile column each): block `(t, gb)`
/// quantizes the token's heads, scores the tiles `gb` owns and adds its
/// histogram.
///
/// SAFETY: the entry's launch contract at `HEADS` heads and a block of
/// [`SCORE_THREADS`] threads; `qb`, `wh` and `hs` are the block's own shared
/// `HEADS · 64`, `HEADS` and [`HIST_BINS`] values.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "a kernel entry's flat arguments, handed on (rust-quality R8)"
)]
unsafe fn score_body<const HEADS: usize>(
    q: &[f32],
    w: &[f32],
    ints: &[u32],
    keys: &[u32],
    blocks: u32,
    n_vis_at: u32,
    top_k_at: u32,
    rows: u32,
    stride: u32,
    scale: f32,
    q_floor: f32,
    fault: FaultSink,
    mut w_out: DisjointSlice<f32>,
    mut qc_out: DisjointSlice<u32>,
    mut scores: DisjointSlice<f32>,
    mut hist: DisjointSlice<u32>,
    qb: *mut u32,
    wh: *mut f32,
    hs: *mut u32,
) {
    const { assert!(HEADS == 4 || HEADS == SCORE_WARPS) };
    let bid = thread::blockIdx_x();
    let t = (bid / blocks) as usize;
    let gb = (bid % blocks) as usize;
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id();
    let wid = tid / 32;
    // SAFETY: t < tokens (the grid is blocks · tokens), so n_vis_at + t
    // < ints.len() by the launch contract.
    let n = unsafe { *ints.get_unchecked(n_vis_at as usize + t) }.min(rows) as usize;
    // SAFETY: top_k_at < ints.len() by the launch contract.
    let k = unsafe { *ints.get_unchecked(top_k_at as usize) }.min(stride) as usize;
    let tiles = n.div_ceil(M5_TILE_KEYS);
    if n <= k || k == 0 || gb * SCORE_WARPS >= tiles {
        return; // block-uniform: no barrier is skipped
    }
    let mut b = tid;
    while b < HIST_BINS {
        // SAFETY: b < HIST_BINS; thread tid alone writes bins tid + 256·i
        // before the barrier below.
        unsafe { *hs.add(b) = 0 };
        b += SCORE_THREADS as usize;
    }

    // ---- the query: warp `h` quantizes head `h`, lane `l` its dims
    // 4l .. 4l + 3, and leaves its two f16x2 registers where the B
    // fragment of (head h, lane l % 4, k-step l / 4) reads them.
    if wid < HEADS {
        let h = wid;
        let base = (t * HEADS + h) * HEAD_DIM + 4 * lane as usize;
        let mut x = [0.0f32; 4];
        let mut i = 0usize;
        while i < 4 {
            thread::__unroll_config::<0>();
            // SAFETY: (t·HEADS + h)·128 + 4·lane + i < tokens·HEADS·128 <= q.len()
            // (launch contract).
            x[i] = unsafe { *q.get_unchecked(base + i) };
            i += 1;
        }
        // SAFETY: t·HEADS + h < tokens·HEADS <= w.len() (launch contract).
        let wv = unsafe { *w.get_unchecked(t * HEADS + h) };
        let bad = warp::ballot(
            !(x[0].is_finite() && x[1].is_finite() && x[2].is_finite() && x[3].is_finite()),
        ) != 0
            || !wv.is_finite();
        if bad && lane == 0 {
            fault.raise(FaultSite::PoolSelect);
        }
        let mut amax = 0.0f32;
        i = 0;
        while i < 4 {
            thread::__unroll_config::<0>();
            let a = x[i].abs();
            amax = if a > amax { a } else { amax };
            i += 1;
        }
        let sc = pow2_scale(warp::reduce_max_f32(amax), q_floor);
        let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
        let word = e4m3_code(x[0] * inv)
            | (e4m3_code(x[1] * inv) << 8)
            | (e4m3_code(x[2] * inv) << 16)
            | (e4m3_code(x[3] * inv) << 24);
        let (pa, pb) = e4m3x4_to_f16x2(word);
        // SAFETY: (h·32 + lane)·2 + 1 < HEADS · 64; this lane alone
        // writes the two words, before the barrier below.
        unsafe {
            *qb.add((h * 32 + lane as usize) * 2) = pa;
            *qb.add((h * 32 + lane as usize) * 2 + 1) = pb;
        }
        let folded = mul_rn_f32(mul_rn_f32(wv, sc), scale);
        if lane == 0 {
            // SAFETY: h < HEADS; lane 0 of warp h alone writes the slot.
            unsafe { *wh.add(h) = folded };
        }
        if gb == 0 {
            // SAFETY: (t·HEADS + h)·32 + lane < tokens·HEADS·32 <= qc_out.len() and
            // t·HEADS + h < tokens·HEADS <= w_out.len() (launch contract); block
            // (t, 0) alone writes them, this lane its own word.
            unsafe {
                *qc_out.get_unchecked_mut((t * HEADS + h) * 32 + lane as usize) = word;
                if lane == 0 {
                    *w_out.get_unchecked_mut(t * HEADS + h) = folded;
                }
            }
        }
    }
    thread::sync_threads();

    // The B fragments of this lane (head g, k-step s, word c of the
    // step's four) and the folded weights of the heads its accumulator
    // columns carry, 2c and 2c + 1 (a column past the last head is the
    // zero pad).
    let g = (lane / 4) as usize;
    let c = (lane % 4) as usize;
    let mut bf = [0u32; 2 * M5_K_STEPS];
    let mut s = 0usize;
    // The pad columns (heads HEADS..7) read the last head's words and
    // mask them to zero, so the loop has no branch around it.
    let gh = g.min(HEADS - 1);
    let live = u32::from(g < HEADS).wrapping_neg();
    while s < M5_K_STEPS {
        thread::__unroll_config::<0>();
        // SAFETY: (gh·32 + 4s + c)·2 + 1 < HEADS · 64; published by the
        // barrier above.
        unsafe {
            bf[2 * s] = *qb.add((gh * 32 + 4 * s + c) * 2) & live;
            bf[2 * s + 1] = *qb.add((gh * 32 + 4 * s + c) * 2 + 1) & live;
        }
        s += 1;
    }
    let (w0, w1) = if 2 * c < HEADS {
        // SAFETY: 2c + 1 < HEADS; written before the barrier above.
        unsafe { (*wh.add(2 * c), *wh.add(2 * c + 1)) }
    } else {
        (0.0, 0.0)
    };

    // ---- the keys: the A fragments straight from the cache rows. Lane
    // (g, c) holds key g and key g + 8 of the tile, word 4s + c of each
    // row at k-step s, its four codes the dims 16s + 4c .. + 3.
    let stride_tiles = blocks as usize * SCORE_WARPS;
    let sbase = t * rows as usize;
    let mut tile = gb * SCORE_WARPS + wid;
    while tile < tiles {
        let key0 = tile * M5_TILE_KEYS;
        let r0 = key0 + g;
        let r1 = r0 + 8;
        let (live0, live1) = (r0 < n, r1 < n);
        let mut a0 = [0u32; M5_K_STEPS];
        let mut a1 = [0u32; M5_K_STEPS];
        let mut ks0 = 0.0f32;
        let mut ks1 = 0.0f32;
        s = 0;
        while s < M5_K_STEPS {
            thread::__unroll_config::<0>();
            if live0 {
                // SAFETY: r0 < n <= rows and 4s + c < 32 put the word
                // inside row r0 of `keys`, rows·33 words (launch contract).
                a0[s] = unsafe { *keys.get_unchecked(r0 * KEY_WORDS_M5 + 4 * s + c) };
            }
            if live1 {
                // SAFETY: as row r0's, for r1 < n.
                a1[s] = unsafe { *keys.get_unchecked(r1 * KEY_WORDS_M5 + 4 * s + c) };
            }
            s += 1;
        }
        if live0 {
            // SAFETY: row r0's scale word, inside `keys` as above.
            ks0 = f32::from_bits(unsafe { *keys.get_unchecked(r0 * KEY_WORDS_M5 + HEAD_DIM / 4) });
        }
        if live1 {
            // SAFETY: row r1's scale word, inside `keys` as above.
            ks1 = f32::from_bits(unsafe { *keys.get_unchecked(r1 * KEY_WORDS_M5 + HEAD_DIM / 4) });
        }
        // Accumulator: c[0], c[1] the dots of key g with heads 2c, 2c + 1;
        // c[2], c[3] key g + 8's.
        let mut acc = [0.0f32; 4];
        s = 0;
        while s < M5_K_STEPS {
            thread::__unroll_config::<0>();
            let (l0, h0) = e4m3x4_to_f16x2(a0[s]);
            let (l1, h1) = e4m3x4_to_f16x2(a1[s]);
            // SAFETY: the whole warp issues this mma.sync with fragments
            // it built (the loop bounds are warp-uniform).
            acc =
                unsafe { mma_m16n8k16_f32_f16(acc, [l0, l1, h0, h1], [bf[2 * s], bf[2 * s + 1]]) };
            s += 1;
        }
        let t0 = fma_rn_f32(
            w1,
            relu(mul_rn_f32(acc[1], ks0)),
            mul_rn_f32(w0, relu(mul_rn_f32(acc[0], ks0))),
        );
        let t1 = fma_rn_f32(
            w1,
            relu(mul_rn_f32(acc[3], ks1)),
            mul_rn_f32(w0, relu(mul_rn_f32(acc[2], ks1))),
        );
        // The quad's lanes 0 and 1 hold four heads: their two sums meet.
        // Lanes 2 and 3 carry the zero pad at four heads and the other
        // four at eight, whose sum meets the first four's.
        let mut u0 = add_rn_f32(t0, warp::shuffle_xor_f32(t0, 1));
        let mut u1 = add_rn_f32(t1, warp::shuffle_xor_f32(t1, 1));
        if HEADS > 4 {
            u0 = add_rn_f32(u0, warp::shuffle_xor_f32(u0, 2));
            u1 = add_rn_f32(u1, warp::shuffle_xor_f32(u1, 2));
        }
        if c < 2 {
            let (key, sv) = if c == 0 { (r0, u0) } else { (r1, u1) };
            if key < n {
                // `-0` and `+0` are one score.
                let sv = if sv == 0.0 { 0.0 } else { sv };
                if !sv.is_finite() {
                    fault.raise(FaultSite::PoolSelect);
                }
                // SAFETY: key < n <= rows, so sbase + key < tokens·rows <=
                // scores.len() (launch contract); one lane of one warp
                // scores each key.
                unsafe { *scores.get_unchecked_mut(sbase + key) = sv };
                let bin = (order_key(sv) >> 22) as usize;
                // SAFETY: bin < HIST_BINS, block-shared; every access to
                // the histogram between the two barriers is atomic.
                unsafe {
                    BlockAtomicU32::from_ptr(hs.add(bin)).fetch_add(1, AtomicOrdering::Relaxed)
                };
            }
        }
        tile += stride_tiles;
    }
    thread::sync_threads();
    let hist_ptr = hist.as_mut_ptr();
    let mut b = tid;
    while b < HIST_BINS {
        // SAFETY: b < HIST_BINS; the barrier above ordered every add first.
        let cnt = unsafe { *hs.add(b) };
        if cnt != 0 {
            // SAFETY: t·HIST_BINS + b < tokens·HIST_BINS <= hist.len()
            // (launch contract); every access to it in this launch is
            // atomic.
            unsafe {
                DeviceAtomicU32::from_ptr(hist_ptr.add(t * HIST_BINS + b))
                    .fetch_add(cnt, AtomicOrdering::Relaxed)
            };
        }
        b += SCORE_THREADS as usize;
    }
}

// ---------------------------------------------------------------- kernels

#[cuda_module]
mod indexer_fp8_kernels {
    use super::*;

    /// Mistral 5's index-key append (module doc): token `t` of `x` (`[m][128]`
    /// f32, the key projection of the layer's input, raw) is normalized by
    /// the LayerNorm `gain`·(x − mean)/√(var + eps) + `bias` — mean and
    /// variance in f64 over the row, the value rounded to f32 once, as the
    /// reference's `layer_norm` — then quantized as one group (scale
    /// `pow2_scale(amax, amax_floor)`, e4m3 codes) and stored as the row
    /// `pos[t]` of `rows` (`[ctx][33]` u32). One warp a token, four tokens a
    /// block. A position at or past `ctx` stores nothing and raises
    /// [`FaultSite::CachePos`]; a row holding a non-finite value (or whose
    /// variance is not finite) is stored as zero codes under a NaN scale, so
    /// every score against it is NaN, and raises [`FaultSite::CacheValue`].
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            x.len() >= m * 128,
            gain.len() >= 128,
            bias.len() >= 128,
            pos.len() >= m,
            rows.len() >= ctx * 33
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn m5_index_key_append(
        x: &[f32],
        gain: &[f32],
        bias: &[f32],
        pos: &[u32],
        eps: f32,
        amax_floor: f32,
        ctx: u32,
        m: u32,
        fault: FaultSink,
        mut rows: DisjointSlice<u32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let t = thread::blockIdx_x() as usize * M5_APPEND_WARPS + tid / 32;
        if t >= m as usize {
            return; // warp-uniform: no barrier is used
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;
        if p >= ctx as usize {
            if lane == 0 {
                fault.raise(FaultSite::CachePos);
            }
            return; // warp-uniform
        }
        let mut v = [0.0f32; 4];
        let mut i = 0usize;
        while i < 4 {
            thread::__unroll_config::<0>();
            // SAFETY: t·128 + 4·lane + i < m·128 <= x.len() (launch contract).
            v[i] = unsafe { *x.get_unchecked(t * HEAD_DIM + 4 * lane + i) };
            i += 1;
        }
        let mut sum = 0.0f64;
        i = 0;
        while i < 4 {
            thread::__unroll_config::<0>();
            sum += f64::from(v[i]);
            i += 1;
        }
        let mut lv = 0u32;
        while lv < 5 {
            thread::__unroll_config::<0>();
            sum += warp::shuffle_xor_f64(sum, 1 << lv);
            lv += 1;
        }
        let mean = sum / HEAD_DIM as f64;
        let mut sq = 0.0f64;
        i = 0;
        while i < 4 {
            thread::__unroll_config::<0>();
            let d = f64::from(v[i]) - mean;
            sq += d * d;
            i += 1;
        }
        lv = 0;
        while lv < 5 {
            thread::__unroll_config::<0>();
            sq += warp::shuffle_xor_f64(sq, 1 << lv);
            lv += 1;
        }
        let var = sq / HEAD_DIM as f64;
        let rstd = 1.0 / (var + f64::from(eps)).sqrt();
        let mut y = [0.0f32; 4];
        i = 0;
        while i < 4 {
            thread::__unroll_config::<0>();
            let d = 4 * lane + i;
            // SAFETY: d < 128 <= gain.len(), bias.len() (launch contract).
            let (gv, bv) = unsafe { (*gain.get_unchecked(d), *bias.get_unchecked(d)) };
            y[i] = ((f64::from(v[i]) - mean) * rstd * f64::from(gv) + f64::from(bv)) as f32;
            i += 1;
        }
        let bad = warp::ballot(
            !y[0].is_finite() || !y[1].is_finite() || !y[2].is_finite() || !y[3].is_finite(),
        ) != 0;
        let mut amax = 0.0f32;
        i = 0;
        while i < 4 {
            thread::__unroll_config::<0>();
            let a = y[i].abs();
            amax = if a > amax { a } else { amax };
            i += 1;
        }
        let scale = if bad {
            f32::NAN
        } else {
            pow2_scale(warp::reduce_max_f32(amax), amax_floor)
        };
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let word = if bad {
            0
        } else {
            e4m3_code(y[0] * inv)
                | (e4m3_code(y[1] * inv) << 8)
                | (e4m3_code(y[2] * inv) << 16)
                | (e4m3_code(y[3] * inv) << 24)
        };
        // SAFETY: p < ctx, so p·33 + 32 < ctx·33 <= rows.len() (launch
        // contract); lane l alone writes word l of the row, lane 0 also the
        // scale word, and no other warp names row p (the caller's positions
        // are distinct).
        unsafe {
            *rows.get_unchecked_mut(p * KEY_WORDS_M5 + lane) = word;
            if lane == 0 {
                *rows.get_unchecked_mut(p * KEY_WORDS_M5 + HEAD_DIM / 4) = scale.to_bits();
                if bad {
                    fault.raise(FaultSite::CacheValue);
                }
            }
        }
    }

    /// Mistral 5's score pass (module doc): block `b` serves token `b /
    /// blocks`, its warps walk that token's 16-key tiles `j = (b % blocks)·8
    /// + warp`, then every `8·blocks` after it. `q` is the query projection,
    /// raw, `[tokens][4][128]` f32 token-major; `w` the head-weight
    /// projection, `[tokens][4]`; `keys` the index-key rows `[rows][33]` u32;
    /// `scale` the reference's `128^-0.5 · 4^-0.5` as f32; `q_floor` the
    /// query's amax floor. Block `(t, 0)` also writes the token's folded head
    /// weights `w_out` (`[tokens][4]`) and its query codes `qc_out`
    /// (`[tokens][4][32]` words, four codes a word). A query or weight that is
    /// not finite, and a score that is not, raise [`FaultSite::PoolSelect`].
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= tokens * 512,
            w.len() >= tokens * 4,
            ints.len() >= n_vis_at + tokens,
            ints.len() > top_k_at,
            keys.len() >= rows * 33,
            w_out.len() >= tokens * 4,
            qc_out.len() >= tokens * 128,
            scores.len() >= tokens * rows,
            hist.len() >= tokens * 1024
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn m5_indexer_score(
        q: &[f32],
        w: &[f32],
        ints: &[u32],
        keys: &[u32],
        tokens: u32,
        blocks: u32,
        n_vis_at: u32,
        top_k_at: u32,
        rows: u32,
        stride: u32,
        scale: f32,
        q_floor: f32,
        fault: FaultSink,
        w_out: DisjointSlice<f32>,
        qc_out: DisjointSlice<u32>,
        scores: DisjointSlice<f32>,
        hist: DisjointSlice<u32>,
    ) {
        // The query's fragments, the folded head weights and the token's
        // histogram over this block's keys.
        static mut QB: SharedArray<u32, { HEADS_M5 * 64 }> = SharedArray::UNINIT;
        static mut WH: SharedArray<f32, HEADS_M5> = SharedArray::UNINIT;
        static mut HS: SharedArray<u32, HIST_BINS> = SharedArray::UNINIT;

        let _ = tokens;
        // SAFETY: each `static mut` above is this block's own shared
        // allocation of the size `score_body` asks at HEADS_M5; the launch
        // contract is its own.
        unsafe {
            score_body::<HEADS_M5>(
                q,
                w,
                ints,
                keys,
                blocks,
                n_vis_at,
                top_k_at,
                rows,
                stride,
                scale,
                q_floor,
                fault,
                w_out,
                qc_out,
                scores,
                hist,
                SharedArray::as_raw_mut_ptr(&raw mut QB),
                SharedArray::as_raw_mut_ptr(&raw mut WH),
                SharedArray::as_raw_mut_ptr(&raw mut HS),
            )
        };
    }

    /// [`m5_indexer_score`] at [`HEADS_M5X2`] query heads: eight warps quantize a
    /// head each and the B tile's eight columns are all live.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            q.len() >= tokens * 1024,
            w.len() >= tokens * 8,
            ints.len() >= n_vis_at + tokens,
            ints.len() > top_k_at,
            keys.len() >= rows * 33,
            w_out.len() >= tokens * 8,
            qc_out.len() >= tokens * 256,
            scores.len() >= tokens * rows,
            hist.len() >= tokens * 1024
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn m5_indexer_score_h8(
        q: &[f32],
        w: &[f32],
        ints: &[u32],
        keys: &[u32],
        tokens: u32,
        blocks: u32,
        n_vis_at: u32,
        top_k_at: u32,
        rows: u32,
        stride: u32,
        scale: f32,
        q_floor: f32,
        fault: FaultSink,
        w_out: DisjointSlice<f32>,
        qc_out: DisjointSlice<u32>,
        scores: DisjointSlice<f32>,
        hist: DisjointSlice<u32>,
    ) {
        // The query's fragments, the folded head weights and the token's
        // histogram over this block's keys.
        static mut QB: SharedArray<u32, { HEADS_M5X2 * 64 }> = SharedArray::UNINIT;
        static mut WH: SharedArray<f32, HEADS_M5X2> = SharedArray::UNINIT;
        static mut HS: SharedArray<u32, HIST_BINS> = SharedArray::UNINIT;

        let _ = tokens;
        // SAFETY: each `static mut` above is this block's own shared
        // allocation of the size `score_body` asks at HEADS_M5X2; the launch
        // contract is its own.
        unsafe {
            score_body::<HEADS_M5X2>(
                q,
                w,
                ints,
                keys,
                blocks,
                n_vis_at,
                top_k_at,
                rows,
                stride,
                scale,
                q_floor,
                fault,
                w_out,
                qc_out,
                scores,
                hist,
                SharedArray::as_raw_mut_ptr(&raw mut QB),
                SharedArray::as_raw_mut_ptr(&raw mut WH),
                SharedArray::as_raw_mut_ptr(&raw mut HS),
            )
        };
    }
}

// ------------------------------------------------------------------- host

/// [`IndexerFp8Kernels::enqueue_key_append`]'s arguments: `m` tokens' raw index
/// keys `x` (`[m][128]` f32, the layer's `wk` projection), the LayerNorm's
/// `gain` and `bias` (128 each) and `eps`, the cache row of each token
/// (`pos`, `m` words), the key quantizer's amax floor, the cache's rows
/// `ctx`, and the key rows `[ctx][`[`KEY_WORDS_M5`]`]` u32 they are stored in.
pub struct KeyAppendFp8Args<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub gain: &'a DeviceBuffer<f32>,
    pub bias: &'a DeviceBuffer<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub eps: f32,
    pub amax_floor: f32,
    pub ctx: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub rows: &'a mut DeviceBuffer<u32>,
}

/// What one step of the FP8 indexer leaves besides the list, allocated once
/// at load for `tokens` tokens of `n_head` heads over `rows` key rows: the folded
/// head weights `[tokens][n_head]`, the query's codes `[tokens][n_head][32]` words, the scores
/// `[tokens × rows]` and the histogram `[tokens × HIST_BINS]` (zeroed, and
/// zero again after each score and top-k pair).
pub struct IndexerFp8Scratch {
    pub w: DeviceBuffer<f32>,
    pub q_codes: DeviceBuffer<u32>,
    pub scores: DeviceBuffer<f32>,
    pub hist: DeviceBuffer<u32>,
    n_head: usize,
    tokens: usize,
    rows: usize,
}

impl IndexerFp8Scratch {
    /// Allocate for `tokens` tokens of `n_head` heads over `rows` key rows. Load-time only.
    pub fn new(
        stream: &CudaStream,
        n_head: usize,
        tokens: usize,
        rows: usize,
    ) -> Result<IndexerFp8Scratch, GpuError> {
        Ok(IndexerFp8Scratch {
            w: DeviceBuffer::zeroed(stream, tokens * n_head)?,
            q_codes: DeviceBuffer::zeroed(stream, tokens * n_head * (HEAD_DIM / 4))?,
            scores: DeviceBuffer::zeroed(stream, tokens * rows)?,
            hist: DeviceBuffer::zeroed(stream, tokens * HIST_BINS)?,
            n_head,
            tokens,
            rows,
        })
    }

    /// Bytes of device memory the scratch holds.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        4 * (self.w.len() + self.q_codes.len() + self.scores.len() + self.hist.len())
    }
}

/// [`IndexerFp8Kernels::enqueue_score`]'s arguments: the query projection `q`
/// (`[tokens][n_head][128]` f32, raw, token-major), the head-weight projection `w`
/// (`[tokens][n_head]`, raw), the counts `ints` (token `t`'s `n_vis` at
/// `ints[n_vis_at + t]`, `top_k` at `ints[top_k_at]`), the key rows `keys`
/// (`[rows][`[`KEY_WORDS_M5`]`]` u32, [`KeyAppendFp8Args::rows`]), the query's
/// amax floor and the scratch.
pub struct ScoreFp8Args<'a> {
    pub q: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub ints: &'a DeviceBuffer<u32>,
    pub n_vis_at: usize,
    pub top_k_at: usize,
    pub keys: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub tokens: usize,
    pub q_amax_floor: f32,
    pub stride: usize,
    pub fault: FaultSink,
    pub scratch: &'a mut IndexerFp8Scratch,
}

/// Mistral 5's FP8 indexer kernels (module doc): the key append, the 4- or 8-head
/// score pass and the shared top-k pass. Owns no stream: each enqueue takes
/// the engine stream, so its launches order with the rest of the step and
/// capture.
pub struct IndexerFp8Kernels {
    module: indexer_fp8_kernels::LoadedModule,
    /// The one top-k pass (`ds41_indexer_topk`), the F32 indexer's launcher.
    topk: IndexerF32Kernels,
    /// Score blocks per token: one per multiprocessor.
    blocks: usize,
    n_head: usize,
    scale: f32,
}

impl IndexerFp8Kernels {
    /// Load this file's device bundle into `ctx` for the FP8 indexer of
    /// `n_head` heads of `head_dim` (the kernels are built for [`HEADS_M5`] and
    /// [`HEADS_M5X2`] of [`HEAD_DIM`]). Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        n_head: usize,
        head_dim: usize,
    ) -> Result<IndexerFp8Kernels, GpuError> {
        let what = "IndexerFp8Kernels::load";
        if !matches!(n_head, HEADS_M5 | HEADS_M5X2) || head_dim != HEAD_DIM {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "the indexer has {n_head} heads of {head_dim}; the kernels are built for \
                     {HEADS_M5} and {HEADS_M5X2} of {HEAD_DIM}"
                ),
            });
        }
        let blocks = usize::try_from(ctx.multiprocessor_count()?).map_err(|_| GpuError::Shape {
            what,
            detail: "the multiprocessor count passes usize".to_string(),
        })?;
        // SAFETY: this crate owns the embedded device bundle produced for the
        // module above; the launchers check their launch contracts.
        let module = unsafe { crate::shared_module!(indexer_fp8_kernels, ctx)? };
        Ok(IndexerFp8Kernels {
            module,
            topk: IndexerF32Kernels::load(ctx)?,
            blocks: blocks.max(1),
            n_head,
            // The reference's `head_dim^-0.5 · n_head^-0.5`, formed in f64 and rounded once.
            scale: ((head_dim as f64).powf(-0.5) * (n_head as f64).powf(-0.5)) as f32,
        })
    }

    /// The weights' scale the score pass applies.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Enqueue `m5_index_key_append` over `m` tokens: one launch. Refused
    /// before the launch: no token or row, short `x`, `gain`, `bias`, `pos` or
    /// `rows`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_key_append(
        &self,
        stream: &CudaStream,
        a: KeyAppendFp8Args<'_>,
    ) -> Result<(), GpuError> {
        let what = "IndexerFp8Kernels::enqueue_key_append";
        if a.m == 0 || a.ctx == 0 {
            return Err(GpuError::shape(
                what,
                format!("need m and ctx >= 1, got m={} ctx={}", a.m, a.ctx),
            ));
        }
        crate::short(
            what,
            &[
                ("x", a.x.len(), a.m * HEAD_DIM),
                ("gain", a.gain.len(), HEAD_DIM),
                ("bias", a.bias.len(), HEAD_DIM),
                ("pos", a.pos.len(), a.m),
                ("rows", a.rows.len(), a.ctx * KEY_WORDS_M5),
            ],
        )?;
        let grid = launch_u32(what, "grid", a.m.div_ceil(M5_APPEND_WARPS))?;
        let prep = self
            .module
            .prepare_m5_index_key_append(LaunchConfig1D::new(
                grid,
                32 * M5_APPEND_WARPS as u32,
                0,
            ))?;
        self.module.m5_index_key_append(
            stream,
            &prep,
            a.x,
            a.gain,
            a.bias,
            a.pos,
            a.eps,
            a.amax_floor,
            launch_u32(what, "ctx", a.ctx)?,
            launch_u32(what, "m", a.m)?,
            a.fault,
            a.rows,
        )?;
        Ok(())
    }

    /// Enqueue the FP8 score pass (module doc): the grid comes from the token
    /// count and the device, so a captured graph replays it at any `n_vis`
    /// and `top_k`. Refused before the launch: no token or row, short `q`,
    /// `w`, `ints`, `keys`, or an `a.scratch` of fewer tokens or other rows (a
    /// scratch of more tokens serves a shorter pass: token `t`'s values start
    /// at `t` times the per-token width either way, and the rows past the
    /// pass's stay as they were). Asynchronous, allocation-free, capturable.
    pub fn enqueue_score(&self, stream: &CudaStream, a: ScoreFp8Args<'_>) -> Result<(), GpuError> {
        let what = "IndexerFp8Kernels::enqueue_score";
        let (tokens, rows) = (a.tokens, a.rows);
        if tokens == 0 || rows == 0 {
            return Err(GpuError::shape(
                what,
                format!("need tokens and rows >= 1, got tokens={tokens} rows={rows}"),
            ));
        }
        let heads = self.n_head;
        if a.scratch.tokens < tokens || a.scratch.rows != rows || a.scratch.n_head != heads {
            return Err(GpuError::shape(
                what,
                format!(
                    "the scratch serves up to {} tokens of {} heads over {} rows, the launch {tokens} of \
                     {heads} over {rows}",
                    a.scratch.tokens, a.scratch.n_head, a.scratch.rows
                ),
            ));
        }
        crate::short(
            what,
            &[
                ("q", a.q.len(), tokens * heads * HEAD_DIM),
                ("w", a.w.len(), tokens * heads),
                ("ints (n_vis)", a.ints.len(), a.n_vis_at + tokens),
                ("ints (top_k)", a.ints.len(), a.top_k_at + 1),
                ("keys", a.keys.len(), rows * KEY_WORDS_M5),
            ],
        )?;
        let grid = launch_u32(what, "score grid", self.blocks * tokens)?;
        let cfg = LaunchConfig1D::new(grid, SCORE_THREADS, 0);
        let tokens = launch_u32(what, "tokens", tokens)?;
        let blocks = launch_u32(what, "blocks", self.blocks)?;
        let n_vis_at = launch_u32(what, "n_vis_at", a.n_vis_at)?;
        let top_k_at = launch_u32(what, "top_k_at", a.top_k_at)?;
        let rows = launch_u32(what, "rows", rows)?;
        let stride = launch_u32(what, "stride", a.stride)?;
        let s = &mut *a.scratch;
        if heads == HEADS_M5X2 {
            let prep = self.module.prepare_m5_indexer_score_h8(cfg)?;
            self.module.m5_indexer_score_h8(
                stream,
                &prep,
                a.q,
                a.w,
                a.ints,
                a.keys,
                tokens,
                blocks,
                n_vis_at,
                top_k_at,
                rows,
                stride,
                self.scale,
                a.q_amax_floor,
                a.fault,
                &mut s.w,
                &mut s.q_codes,
                &mut s.scores,
                &mut s.hist,
            )?;
        } else {
            let prep = self.module.prepare_m5_indexer_score(cfg)?;
            self.module.m5_indexer_score(
                stream,
                &prep,
                a.q,
                a.w,
                a.ints,
                a.keys,
                tokens,
                blocks,
                n_vis_at,
                top_k_at,
                rows,
                stride,
                self.scale,
                a.q_amax_floor,
                a.fault,
                &mut s.w,
                &mut s.q_codes,
                &mut s.scores,
                &mut s.hist,
            )?;
        }
        Ok(())
    }

    /// Enqueue the top-k pass over the scores [`IndexerFp8Kernels::enqueue_score`]
    /// left: [`IndexerF32Kernels::enqueue_topk`] itself, the one `ds41_indexer_topk`.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_topk(&self, stream: &CudaStream, a: TopkArgs<'_>) -> Result<(), GpuError> {
        self.topk.enqueue_topk(stream, a)
    }
}
