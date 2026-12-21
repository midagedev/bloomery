//! Multi-tier quantized KV cache kernels for head-128 GQA (`attention_h128`):
//!
//! - `f16` (`tag = 0`, 16.0 b/val, unrotated)
//! - `q8_0` (`tag = 1`, 8.5 b/val, block-32 symmetric INT8, unrotated)
//! - `hq4` (`tag = 2`, 4.5 b/val, FWHT + block-32 symmetric 4-bit)
//! - `hq4_1` (`tag = 3`, 5.0 b/val, FWHT + block-32 asymmetric `[min, max]` 4-bit)
//! - `hq3` (`tag = 4`, 3.5 b/val, FWHT + block-32 symmetric 3-bit)
//!
//! Every combination `(k_fmt, v_fmt)` runs through the same compact set of kernels with zero
//! warp divergence (format tags are grid-uniform) and zero extra launches:
//!
//! 1. [`KvQuantH128Kernels::enqueue_append`] fuses QK RMS norm, optional RoPE (`Turn`), optional
//!    self-inverse randomized FWHT (`R(x) = D · H_128 · D · x`) on Q/K and/or V, and per-warp
//!    block-32 quantization into the layer's `k_codes`, `v_codes`, and shared `scales` buffers.
//! 2. [`KvQuantH128Kernels::enqueue_attention`] stages quantized K and V tiles into the exact same
//!    shared-memory f16 layout as [`crate::flash_gqa_h128_swa`] (dequantizing on the fly while
//!    loading from HBM — zero inner-loop rotation, 1.9×–4.6× less KV memory bandwidth), then runs
//!    the merge kernel with fused inverse FWHT when `v_fmt.is_rotated()`.

use crate::GpuError;
use crate::attention_h128::Turn;
use crate::elem::rms_scale_of_mean_checked;
use crate::fault::{FaultSink, FaultSite};
use crate::flash::{
    MERGE_BATCH, cache_f16_pair, f32_to_f16_bits, f32x2_to_f16x2_bits, half_bits_to_f32,
    online_fold,
};
use crate::flash_gqa::{
    GROUP, GROUP_16, HEAD, KEY_TILE, SEG_KEYS, SEGMENTS, q8_word_values, seg_span, window_cut,
    window_segments,
};
use crate::flash_gqa_h128_swa::{
    GROUP_4, K_STRIDE, MERGE_THREADS, PACKS_16, ROW_QWORDS, THREADS_G4_U32, THREADS_U32, fold_tile,
    group_refusal, group_sinks_refusal, launch_key_heads, live_keys, served_group,
};
use crate::launch_u32;
use crate::rope_neox::neox_pair;
use crate::rope_table::rope_pair_rn;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use model::arch::kv_quant::{KvPair, KvSideFmt, RADEMACHER_SIGN_BITS};
use std::sync::Arc;

const APPEND_THREADS: usize = HEAD / 2;
const APPEND_THREADS_U32: u32 = APPEND_THREADS as u32;
const ROW_WORDS: usize = HEAD / 2;
const ILP: usize = 4;
const INV_SQRT_128: f32 = 0.088_388_35;
const F16_MAX: f32 = 65_504.0;

const TAG_F16: u32 = 0;
const TAG_Q8_0: u32 = 1;
const TAG_HQ4: u32 = 2;
const TAG_HQ4_1: u32 = 3;
const TAG_HQ3: u32 = 4;

const _: () = assert!(
    APPEND_THREADS == 64
        && HEAD == 128
        && KvSideFmt::F16.tag() == TAG_F16
        && KvSideFmt::Q8_0.tag() == TAG_Q8_0
        && KvSideFmt::Hq4.tag() == TAG_HQ4
        && KvSideFmt::Hq4_1.tag() == TAG_HQ4_1
        && KvSideFmt::Hq3.tag() == TAG_HQ3
);

/// ggml magic-number round to nearest integer (matches `rope_neox::nearest_int`).
#[inline(always)]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    ((f32::to_bits(val) & 0x007f_ffff) as i32) - 0x0040_0000
}

/// Apply the deterministic balanced Rademacher sign flip to coordinate `idx` (`0..128`).
#[inline(always)]
fn rademacher_flip(x: f32, idx: usize) -> f32 {
    let word = match idx >> 5 {
        0 => RADEMACHER_SIGN_BITS[0],
        1 => RADEMACHER_SIGN_BITS[1],
        2 => RADEMACHER_SIGN_BITS[2],
        _ => RADEMACHER_SIGN_BITS[3],
    };
    let bit = (word >> (idx & 31)) & 1;
    f32::from_bits(x.to_bits() ^ (bit << 31))
}

/// Self-inverse randomized FWHT `R(x) = D · H_128 · D · x` over a 64-thread block where thread
/// `tid` (`0..64`) owns values `(tid, tid + 64)`.
///
/// # Safety
/// All 64 threads of the block call this together; `smem` points to 128 f32 of block-shared
/// memory. Leaves a trailing `sync_threads` so `smem` can be reused immediately afterward.
#[inline(always)]
unsafe fn fwht_128_pair(x0: f32, x1: f32, tid: usize, lane: usize, smem: *mut f32) -> (f32, f32) {
    let mut a0 = rademacher_flip(x0, tid);
    let mut a1 = rademacher_flip(x1, tid + APPEND_THREADS);

    // Stages 0..4 (strides 1, 2, 4, 8, 16): pure warp shuffles inside each 32-lane warp.
    let mut mask = 1u32;
    while mask <= 16 {
        let p0 = warp::shuffle_xor_f32(a0, mask);
        let p1 = warp::shuffle_xor_f32(a1, mask);
        let hi = (lane & (mask as usize)) != 0;
        a0 = if hi { p0 - a0 } else { a0 + p0 };
        a1 = if hi { p1 - a1 } else { a1 + p1 };
        mask <<= 1;
    }

    // Stage 5 (stride 32, across warp 0 and warp 1).
    // SAFETY: tid < 64, so tid and tid + 64 lie inside smem[0..128].
    unsafe {
        *smem.add(tid) = a0;
        *smem.add(tid + APPEND_THREADS) = a1;
    }
    thread::sync_threads();
    let peer = tid ^ 32;
    // SAFETY: peer < 64 and all 64 threads wrote before the barrier above.
    let (p0, p1) = unsafe { (*smem.add(peer), *smem.add(peer + APPEND_THREADS)) };
    let hi32 = (tid & 32) != 0;
    a0 = if hi32 { p0 - a0 } else { a0 + p0 };
    a1 = if hi32 { p1 - a1 } else { a1 + p1 };
    thread::sync_threads();

    // Stage 6 (stride 64, local within the thread) + normalization + trailing Rademacher signs.
    let y0 = rademacher_flip((a0 + a1) * INV_SQRT_128, tid);
    let y1 = rademacher_flip((a0 - a1) * INV_SQRT_128, tid + APPEND_THREADS);
    (y0, y1)
}

/// Self-inverse randomized FWHT `R(x) = D · H_128 · D · x` over a 128-thread block where thread
/// `d` (`0..128`) owns coordinate `d`. Uses one `sync_threads` barrier.
///
/// # Safety
/// All 128 threads of the block call this together; `smem` points to 128 f32 of block-shared
/// memory.
#[inline(always)]
unsafe fn fwht_128_block(x: f32, d: usize, smem: *mut f32) -> f32 {
    let mut v = rademacher_flip(x, d);
    let lane = d & 31;
    let mut mask = 1u32;
    while mask <= 16 {
        let p = warp::shuffle_xor_f32(v, mask);
        v = if (lane & (mask as usize)) != 0 {
            p - v
        } else {
            v + p
        };
        mask <<= 1;
    }
    // SAFETY: d < 128, inside smem[0..128].
    unsafe { *smem.add(d) = v };
    thread::sync_threads();
    // Stages 5 & 6 (strides 32 and 64) across the 4 warps in one 4-point Hadamard butterfly.
    // SAFETY: lane < 32, so lane + {0, 32, 64, 96} < 128 and all 128 threads published above.
    let (a0, a1, a2, a3) = unsafe {
        (
            *smem.add(lane),
            *smem.add(lane + 32),
            *smem.add(lane + 64),
            *smem.add(lane + 96),
        )
    };
    let b0 = a0 + a1;
    let b1 = a0 - a1;
    let b2 = a2 + a3;
    let b3 = a2 - a3;
    let out = match d >> 5 {
        0 => b0 + b2,
        1 => b1 + b3,
        2 => b0 - b2,
        _ => b1 - b3,
    };
    rademacher_flip(out * INV_SQRT_128, d)
}

/// Quantize one 32-value block (`blk` in `0..4`) of `row` in format `fmt` from the 32 warp lanes.
///
/// # Safety
/// All 32 lanes of the warp call this together for the same `(fmt, row, blk)`. Output offsets for
/// `fmt` lie within `codes` and `scales[scale_base..]`, and no other warp writes `(row, blk)`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device helper: flat state avoids register spills (rust-quality R8)"
)]
unsafe fn write_block_warp(
    fmt: u32,
    x: f32,
    blk: usize,
    row: usize,
    lane: usize,
    codes: &mut DisjointSlice<u32>,
    scales: &mut DisjointSlice<u16>,
    scale_base: usize,
    fault: FaultSink,
) {
    match fmt {
        TAG_F16 => {
            let peer = warp::shuffle_xor_f32(x, 1);
            if (lane & 1) == 0 {
                let (h0, h1) = cache_f16_pair(x, peer, fault);
                let word = u32::from(h0) | (u32::from(h1) << 16);
                // SAFETY: caller's launch contract guarantees row * 64 + blk * 16 + lane/2 in bounds.
                unsafe { *codes.get_unchecked_mut(row * 64 + blk * 16 + (lane >> 1)) = word };
            }
        }
        TAG_Q8_0 => {
            let amax = warp::reduce_max_f32(x.abs());
            let dv_raw = amax / 127.0;
            let bad = warp::ballot(!x.is_finite()) != 0 || dv_raw > F16_MAX;
            let dv = if bad { f32::NAN } else { dv_raw };
            let id = if bad || amax == 0.0 {
                0.0
            } else {
                127.0 / amax
            };
            let byte = (if bad {
                0u32
            } else {
                (nearest_int(x * id).clamp(-128, 127) as u32) & 0xff
            }) << (8 * (lane & 3));
            let mut word = byte | warp::shuffle_xor(byte, 1);
            word |= warp::shuffle_xor(word, 2);
            // SAFETY: caller guarantees Q8_0 code/scale slices fit row * 32 and row * 4.
            unsafe {
                if (lane & 3) == 0 {
                    *codes.get_unchecked_mut(row * 32 + blk * 8 + (lane >> 2)) = word;
                }
                if lane == 0 {
                    *scales.get_unchecked_mut(scale_base + row * 4 + blk) = f32_to_f16_bits(dv);
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
        TAG_HQ4 => {
            let amax = warp::reduce_max_f32(x.abs());
            let dv_raw = amax / 7.5;
            let bad = warp::ballot(!x.is_finite()) != 0 || dv_raw > F16_MAX;
            let dbits = if bad {
                f32_to_f16_bits(f32::NAN)
            } else {
                f32_to_f16_bits(dv_raw)
            };
            let dq = half_bits_to_f32(dbits);
            let id = if bad || dq == 0.0 { 0.0 } else { 1.0 / dq };
            let nib = if bad {
                0u32
            } else {
                nearest_int(f32::mul_add(x, id, 7.5)).clamp(0, 15) as u32
            };
            let shifted = nib << (4 * (lane & 7));
            let mut word = shifted | warp::shuffle_xor(shifted, 1);
            word |= warp::shuffle_xor(word, 2);
            word |= warp::shuffle_xor(word, 4);
            // SAFETY: caller guarantees HQ4 code/scale slices fit row * 16 and row * 4.
            unsafe {
                if (lane & 7) == 0 {
                    *codes.get_unchecked_mut(row * 16 + blk * 4 + (lane >> 3)) = word;
                }
                if lane == 0 {
                    *scales.get_unchecked_mut(scale_base + row * 4 + blk) = dbits;
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
        TAG_HQ4_1 => {
            let hi = warp::reduce_max_f32(x);
            let lo = -warp::reduce_max_f32(-x);
            let mut bad =
                warp::ballot(!x.is_finite()) != 0 || lo.abs() > F16_MAX || hi.abs() > F16_MAX;
            let lo_bits = if bad {
                f32_to_f16_bits(f32::NAN)
            } else {
                f32_to_f16_bits(lo)
            };
            let lo_q = half_bits_to_f32(lo_bits);
            let dv_raw = (hi - lo_q).max(0.0) / 15.0;
            bad = bad || dv_raw > F16_MAX;
            let dv_bits = if bad {
                f32_to_f16_bits(f32::NAN)
            } else {
                f32_to_f16_bits(dv_raw)
            };
            let dv_q = half_bits_to_f32(dv_bits);
            let id = if bad || dv_q == 0.0 { 0.0 } else { 1.0 / dv_q };
            let nib = if bad {
                0u32
            } else {
                nearest_int((x - lo_q) * id).clamp(0, 15) as u32
            };
            let shifted = nib << (4 * (lane & 7));
            let mut word = shifted | warp::shuffle_xor(shifted, 1);
            word |= warp::shuffle_xor(word, 2);
            word |= warp::shuffle_xor(word, 4);
            // SAFETY: caller guarantees HQ4_1 code/scale slices fit row * 16 and row * 8.
            unsafe {
                if (lane & 7) == 0 {
                    *codes.get_unchecked_mut(row * 16 + blk * 4 + (lane >> 3)) = word;
                }
                if lane == 0 {
                    let sb = scale_base + row * 8 + blk * 2;
                    *scales.get_unchecked_mut(sb) = dv_bits;
                    *scales.get_unchecked_mut(sb + 1) = if bad {
                        f32_to_f16_bits(f32::NAN)
                    } else {
                        lo_bits
                    };
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
        _ => {
            // TAG_HQ3: 3-bit symmetric uniform per 32-value block, packed as [lo0, lo1, hi].
            let amax = warp::reduce_max_f32(x.abs());
            let dv_raw = amax / 3.5;
            let bad = warp::ballot(!x.is_finite()) != 0 || dv_raw > F16_MAX;
            let dbits = if bad {
                f32_to_f16_bits(f32::NAN)
            } else {
                f32_to_f16_bits(dv_raw)
            };
            let dq = half_bits_to_f32(dbits);
            let id = if bad || dq == 0.0 { 0.0 } else { 1.0 / dq };
            let code = if bad {
                0u32
            } else {
                nearest_int(f32::mul_add(x, id, 3.5)).clamp(0, 7) as u32
            };
            let lo2 = (code & 3) << (2 * (lane & 15));
            let mut lo_word = lo2 | warp::shuffle_xor(lo2, 1);
            lo_word |= warp::shuffle_xor(lo_word, 2);
            lo_word |= warp::shuffle_xor(lo_word, 4);
            lo_word |= warp::shuffle_xor(lo_word, 8);
            let hi_word = warp::ballot((code & 4) != 0);
            let base = row * 12 + blk * 3;
            // SAFETY: caller guarantees HQ3 code/scale slices fit row * 12 and row * 4.
            unsafe {
                if lane == 0 {
                    *codes.get_unchecked_mut(base) = lo_word;
                    *codes.get_unchecked_mut(base + 2) = hi_word;
                    *scales.get_unchecked_mut(scale_base + row * 4 + blk) = dbits;
                }
                if lane == 16 {
                    *codes.get_unchecked_mut(base + 1) = lo_word;
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
    }
}

/// Dequantize 4 consecutive elements (`word` in `0..32`, covering `4*word .. 4*word+4`) of `row`
/// in format `fmt` into packed 4×f16 (`u64`) for the `seg_h128` shared-memory staging tiles.
///
/// # Safety
/// `word < 32`, and `row` lies inside `codes` and `scales[scale_base..]` for `fmt`.
#[inline(always)]
unsafe fn dequant_word(
    fmt: u32,
    codes: &[u32],
    scales: &[u16],
    scale_base: usize,
    row: usize,
    word: usize,
) -> u64 {
    let blk = word >> 3;
    match fmt {
        TAG_F16 => {
            // SAFETY: row * 64 + 2 * word + 1 is in bounds by launch contract.
            let (w0, w1) = unsafe {
                (
                    *codes.get_unchecked(row * 64 + 2 * word),
                    *codes.get_unchecked(row * 64 + 2 * word + 1),
                )
            };
            u64::from(w0) | (u64::from(w1) << 32)
        }
        TAG_Q8_0 => {
            // SAFETY: row * 32 + word and scale_base + row * 4 + blk are in bounds.
            let (cw, dbits) = unsafe {
                (
                    *codes.get_unchecked(row * 32 + word),
                    *scales.get_unchecked(scale_base + row * 4 + blk),
                )
            };
            let v = q8_word_values(cw, half_bits_to_f32(dbits));
            let lo = f32x2_to_f16x2_bits(v[0], v[1]);
            u64::from(lo) | (u64::from(f32x2_to_f16x2_bits(v[2], v[3])) << 32)
        }
        TAG_HQ4 => {
            // SAFETY: row * 16 + word/2 and scale_base + row * 4 + blk are in bounds.
            let (cw, dbits) = unsafe {
                (
                    *codes.get_unchecked(row * 16 + (word >> 1)),
                    *scales.get_unchecked(scale_base + row * 4 + blk),
                )
            };
            let half16 = cw >> ((word & 1) * 16);
            let d = half_bits_to_f32(dbits);
            let m = -7.5 * d;
            let v0 = f32::mul_add((half16 & 0xf) as f32, d, m);
            let v1 = f32::mul_add(((half16 >> 4) & 0xf) as f32, d, m);
            let v2 = f32::mul_add(((half16 >> 8) & 0xf) as f32, d, m);
            let v3 = f32::mul_add(((half16 >> 12) & 0xf) as f32, d, m);
            let lo = f32x2_to_f16x2_bits(v0, v1);
            u64::from(lo) | (u64::from(f32x2_to_f16x2_bits(v2, v3)) << 32)
        }
        TAG_HQ4_1 => {
            // SAFETY: row * 16 + word/2 and scale_base + row * 8 + blk * 2 + 1 are in bounds.
            let (cw, dbits, mbits) = unsafe {
                let sb = scale_base + row * 8 + blk * 2;
                (
                    *codes.get_unchecked(row * 16 + (word >> 1)),
                    *scales.get_unchecked(sb),
                    *scales.get_unchecked(sb + 1),
                )
            };
            let half16 = cw >> ((word & 1) * 16);
            let d = half_bits_to_f32(dbits);
            let m = half_bits_to_f32(mbits);
            let v0 = f32::mul_add((half16 & 0xf) as f32, d, m);
            let v1 = f32::mul_add(((half16 >> 4) & 0xf) as f32, d, m);
            let v2 = f32::mul_add(((half16 >> 8) & 0xf) as f32, d, m);
            let v3 = f32::mul_add(((half16 >> 12) & 0xf) as f32, d, m);
            let lo = f32x2_to_f16x2_bits(v0, v1);
            u64::from(lo) | (u64::from(f32x2_to_f16x2_bits(v2, v3)) << 32)
        }
        _ => {
            // TAG_HQ3
            let sub_w = word & 7;
            let base = row * 12 + blk * 3;
            // SAFETY: base + 2 < (row + 1) * 12 and scale_base + row * 4 + blk are in bounds.
            let (lo_word, hi_word, dbits) = unsafe {
                (
                    *codes.get_unchecked(base + (sub_w >> 2)),
                    *codes.get_unchecked(base + 2),
                    *scales.get_unchecked(scale_base + row * 4 + blk),
                )
            };
            let lo8 = lo_word >> ((sub_w & 3) * 8);
            let hi4 = hi_word >> (sub_w * 4);
            let d = half_bits_to_f32(dbits);
            let m = -3.5 * d;
            let q0 = (lo8 & 3) | ((hi4 & 1) << 2);
            let q1 = ((lo8 >> 2) & 3) | (((hi4 >> 1) & 1) << 2);
            let q2 = ((lo8 >> 4) & 3) | (((hi4 >> 2) & 1) << 2);
            let q3 = ((lo8 >> 6) & 3) | (((hi4 >> 3) & 1) << 2);
            let v0 = f32::mul_add(q0 as f32, d, m);
            let v1 = f32::mul_add(q1 as f32, d, m);
            let v2 = f32::mul_add(q2 as f32, d, m);
            let v3 = f32::mul_add(q3 as f32, d, m);
            let lo = f32x2_to_f16x2_bits(v0, v1);
            u64::from(lo) | (u64::from(f32x2_to_f16x2_bits(v2, v3)) << 32)
        }
    }
}

/// Segment pass over quantized K/V planes, sharing the exact dot-product and online-softmax tile
/// math of `flash_gqa_h128_swa::seg_h128`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "kernel body: flat arguments mirror seg_h128 (rust-quality R8)"
)]
unsafe fn seg_h128_quant<const G: usize, const PACKS: usize>(
    q: &[f32],
    k_codes: &[u32],
    v_codes: &[u32],
    scales: &[u16],
    n_keys_buf: &[u32],
    scale: f32,
    n_kv: u32,
    phys_kv: u32,
    ctx: u32,
    segs: u32,
    seg_keys: u32,
    m: u32,
    window: u32,
    k_fmt: u32,
    v_fmt: u32,
    v_scale_off: u32,
    mut part_v: DisjointSlice<f32>,
    mut part_ms: DisjointSlice<f32>,
    qs: *mut f32,
    ks: *mut u32,
    vs: *mut u64,
    ws: *mut f32,
) {
    const { assert!(G == GROUP || G == GROUP_4) };
    const { assert!(PACKS == 1 || (PACKS == PACKS_16 && G == GROUP)) };
    const { assert!((KEY_TILE * ROW_QWORDS).is_multiple_of(G * 32) && G * HEAD == G * 32 * 4) };
    let threads = G * 32;
    let stage = KEY_TILE * ROW_QWORDS / threads;

    let b = thread::blockIdx_x() as usize;
    let nkv = n_kv as usize;
    let n_seg = segs as usize;
    let rows = m as usize;
    if b >= rows * nkv * n_seg {
        return; // block-uniform
    }
    let t = b % rows;
    let sk = b / rows;
    let seg = sk / nkv;
    let kh = sk - seg * nkv;
    let pkh = kh / PACKS;
    if pkh >= phys_kv as usize {
        return; // block-uniform
    }
    let tid = thread::threadIdx_x() as usize;
    let w = tid / 32;
    let lane = warp::lane_id() as usize;
    let n_head = nkv * G;
    let h = kh * G + w;
    let idx = (t * n_head + h) * n_seg + seg;
    let ctx = ctx as usize;
    // SAFETY: t < m <= n_keys_buf.len() by the launch contract.
    let limit = live_keys(unsafe { *n_keys_buf.get_unchecked(t) }, ctx);
    let (first, n_w) = window_cut(limit, window as usize);
    let span = seg_span(n_w, n_seg, seg_keys as usize);
    let lo = first + seg * span;
    if lo >= first + n_w {
        if lane == 0 {
            // SAFETY: idx < m·n_kv·G·segs, both slots inside part_ms.
            unsafe {
                *part_ms.get_unchecked_mut(2 * idx) = f32::NEG_INFINITY;
                *part_ms.get_unchecked_mut(2 * idx + 1) = 0.0;
            }
        }
        return; // block-uniform
    }
    let hi = (lo + span).min(first + n_w);

    let qb = (t * n_head + kh * G) * HEAD;
    let mut i = 0usize;
    while i < 4 {
        // SAFETY: qb + 4·tid + i lies inside q and 4·tid + i < G·HEAD.
        unsafe { *qs.add(4 * tid + i) = *q.get_unchecked(qb + 4 * tid + i) };
        i += 1;
    }

    let row0 = pkh * ctx;
    let v_sbase = v_scale_off as usize;
    let mut mx = f32::NEG_INFINITY;
    let mut s_sum = 0.0f32;
    let mut acc = [0.0f32; 4];
    let mut t0 = lo;
    while t0 < hi {
        thread::sync_threads();
        let mut i = 0usize;
        while i < stage {
            let e = tid + threads * i;
            let key = e / ROW_QWORDS;
            let word = e - key * ROW_QWORDS;
            let (kw, vw) = if t0 + key < hi {
                let row = row0 + (t0 + key);
                // SAFETY: row < phys_kv * ctx and word < 32; slices satisfy the launch contract.
                unsafe {
                    (
                        dequant_word(k_fmt, k_codes, scales, 0, row, word),
                        dequant_word(v_fmt, v_codes, scales, v_sbase, row, word),
                    )
                }
            } else {
                (0u64, 0u64)
            };
            // SAFETY: key < 32 and word < 32, inside the staged tiles.
            unsafe {
                *ks.add(key * K_STRIDE + 2 * word) = kw as u32;
                *ks.add(key * K_STRIDE + 2 * word + 1) = (kw >> 32) as u32;
                *vs.add(key * ROW_QWORDS + word) = vw;
            }
            i += 1;
        }
        thread::sync_threads();

        let live = t0 + lane < hi;
        let mut a = [0.0f32; ILP];
        let mut wd = 0usize;
        while wd < ROW_WORDS {
            let mut p = 0usize;
            while p < ILP {
                // SAFETY: lane < 32 and wd + p < ROW_WORDS, inside the staged tiles.
                let (kw, q0, q1) = unsafe {
                    (
                        *ks.add(lane * K_STRIDE + wd + p),
                        *qs.add(w * HEAD + 2 * (wd + p)),
                        *qs.add(w * HEAD + 2 * (wd + p) + 1),
                    )
                };
                let k0 = half_bits_to_f32(kw as u16);
                let k1 = half_bits_to_f32((kw >> 16) as u16);
                a[p] = f32::mul_add(q0, k0, a[p]);
                a[p] = f32::mul_add(q1, k1, a[p]);
                p += 1;
            }
            wd += ILP;
        }
        let dot = (a[0] + a[1]) + (a[2] + a[3]);
        let sc = if live { dot * scale } else { f32::NEG_INFINITY };

        // SAFETY: ws and vs are this block's tiles published by the barrier above, and w < G.
        unsafe { fold_tile(sc, live, &mut mx, &mut s_sum, &mut acc, ws, vs, w, lane) };
        t0 += KEY_TILE;
    }

    // SAFETY: idx is inside part_v and part_ms; each lane owns 4 consecutive dims.
    unsafe {
        let o = idx * HEAD + 4 * lane;
        *part_v.get_unchecked_mut(o) = acc[0];
        *part_v.get_unchecked_mut(o + 1) = acc[1];
        *part_v.get_unchecked_mut(o + 2) = acc[2];
        *part_v.get_unchecked_mut(o + 3) = acc[3];
        if lane == 0 {
            *part_ms.get_unchecked_mut(2 * idx) = mx;
            *part_ms.get_unchecked_mut(2 * idx + 1) = s_sum;
        }
    }
}

/// Merge segments ascending, optional per-head sink, and optional fused inverse FWHT (`rot_v != 0`)
/// before storing `y`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "kernel body: flat arguments mirror gqa_flash_merge_h128_swa (rust-quality R8)"
)]
unsafe fn merge_h128_rot_body<const HAS_SINKS: bool>(
    part_v: &[f32],
    part_ms: &[f32],
    n_keys_buf: &[u32],
    sinks: &[f32],
    n_head: u32,
    ctx: u32,
    segs: u32,
    seg_keys: u32,
    m: u32,
    window: u32,
    rot_v: u32,
    fault: FaultSink,
    mut y: DisjointSlice<f32>,
    smem: *mut f32,
) {
    let b = thread::blockIdx_x() as usize;
    let nh = n_head as usize;
    if b >= m as usize * nh {
        return; // block-uniform
    }
    let t = b / nh;
    let h = b - t * nh;
    let d = thread::threadIdx_x() as usize;
    let n_seg = segs as usize;
    // SAFETY: t < m <= n_keys_buf.len() by the launch contract.
    let limit = live_keys(unsafe { *n_keys_buf.get_unchecked(t) }, ctx as usize);
    if limit == 0 {
        if d == 0 {
            fault.raise(FaultSite::KeyCount);
        }
        // SAFETY: b·HEAD + d is inside y; thread d owns it.
        unsafe { *y.get_unchecked_mut(b * HEAD + d) = f32::NAN };
        return; // block-uniform
    }
    let (_, n_w) = window_cut(limit, window as usize);
    let live = n_w.div_ceil(seg_span(n_w, n_seg, seg_keys as usize));
    let mut mx = f32::NEG_INFINITY;
    let mut s = 0.0f32;
    let mut acc = 0.0f32;
    let mut j = 0usize;
    while j < live {
        let mut ms = [0.0f32; 2 * MERGE_BATCH];
        let mut vs = [0.0f32; MERGE_BATCH];
        for i in 0..MERGE_BATCH {
            cuda_device::thread::__unroll_config::<0>();
            if j + i < live {
                let idx = b * n_seg + j + i;
                // SAFETY: idx is inside the row's segments.
                unsafe {
                    ms[2 * i] = *part_ms.get_unchecked(2 * idx);
                    ms[2 * i + 1] = *part_ms.get_unchecked(2 * idx + 1);
                    vs[i] = *part_v.get_unchecked(idx * HEAD + d);
                }
            }
        }
        for i in 0..MERGE_BATCH {
            cuda_device::thread::__unroll_config::<0>();
            if j + i < live && ms[2 * i + 1] != 0.0 {
                (mx, s, acc) = online_fold(mx, s, acc, ms[2 * i], ms[2 * i + 1], vs[i]);
            }
        }
        j += MERGE_BATCH;
    }
    let mut out = if HAS_SINKS {
        // SAFETY: h < n_head <= sinks.len() by the launch contract.
        let sink = unsafe { *sinks.get_unchecked(h) };
        let (_, s, acc) = online_fold(mx, s, acc, sink, 1.0, 0.0);
        if sink.is_nan() || sink == f32::INFINITY {
            f32::NAN
        } else {
            acc * (1.0 / s)
        }
    } else {
        acc * (1.0 / s)
    };
    if rot_v != 0 {
        // SAFETY: all 128 threads reach here together (limit > 0 is block-uniform) and smem holds 128 f32.
        out = unsafe { fwht_128_block(out, d, smem) };
    }
    // SAFETY: b·HEAD + d is inside y; thread d owns it.
    unsafe { *y.get_unchecked_mut(b * HEAD + d) = out };
}

#[cuda_module]
mod kv_quant_h128_kernels {
    use super::*;

    /// QK RMS norm, optional RoPE (`turn`: 0=None, 1=Neox, 2=NormPair), optional FWHT on Q/K and V,
    /// and quantized K/V append into `k_codes`, `v_codes`, and shared `scales`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            q.len() >= m * n_head * 128,
            k.len() >= m * n_kv * 128,
            v.len() >= m * n_kv * 128,
            gq.len() >= 128,
            gk.len() >= 128,
            table.len() >= ctx * rot_stride,
            pos.len() >= m,
            k_codes.len() >= n_kv * ctx * k_code_words,
            v_codes.len() >= n_kv * ctx * v_code_words,
            scales.len() >= n_kv * ctx * k_scale_u16s + n_kv * ctx * v_scale_u16s
        )
    )]
    pub fn qk_append_quant_h128(
        gq: &[f32],
        gk: &[f32],
        table: &[f32],
        pos: &[u32],
        v: &[f32],
        eps: f32,
        n_head: u32,
        n_kv: u32,
        ctx: u32,
        m: u32,
        turn: u32,
        rot_stride: u32,
        k_fmt: u32,
        v_fmt: u32,
        k_rot: u32,
        v_rot: u32,
        k_code_words: u32,
        v_code_words: u32,
        k_scale_u16s: u32,
        v_scale_u16s: u32,
        fault: FaultSink,
        mut q: DisjointSlice<f32>,
        mut k: DisjointSlice<f32>,
        mut k_codes: DisjointSlice<u32>,
        mut v_codes: DisjointSlice<u32>,
        mut scales: DisjointSlice<u16>,
    ) {
        static mut WSUM: SharedArray<f64, 2> = SharedArray::UNINIT;
        static mut SMEM: SharedArray<f32, HEAD> = SharedArray::UNINIT;

        let _ = (k_code_words, v_code_words, v_scale_u16s, rot_stride);
        let heads = (n_head + n_kv) as usize;
        let b = thread::blockIdx_x() as usize;
        if b >= m as usize * heads {
            return; // block-uniform
        }
        let t = b / heads;
        let h = b - t * heads;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let w = tid >> 5;
        let is_q = h < n_head as usize;
        let kh = h.wrapping_sub(n_head as usize);
        let base = if is_q {
            (t * n_head as usize + h) * HEAD
        } else {
            (t * n_kv as usize + kh) * HEAD
        };
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;

        // SAFETY: base + tid + 64 lies inside q or k by the launch contract.
        let (x0, x1) = unsafe {
            if is_q {
                (
                    *q.get_unchecked_mut(base + tid),
                    *q.get_unchecked_mut(base + tid + APPEND_THREADS),
                )
            } else {
                (
                    *k.get_unchecked_mut(base + tid),
                    *k.get_unchecked_mut(base + tid + APPEND_THREADS),
                )
            }
        };
        let mut acc = f64::from(x0 * x0) + f64::from(x1 * x1);
        acc += warp::shuffle_xor_f64(acc, 16);
        acc += warp::shuffle_xor_f64(acc, 8);
        acc += warp::shuffle_xor_f64(acc, 4);
        acc += warp::shuffle_xor_f64(acc, 2);
        acc += warp::shuffle_xor_f64(acc, 1);
        // SAFETY: WSUM is this block's own 2-slot shared array.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        if lane == 0 {
            // SAFETY: w < 2.
            unsafe { *ws.add(w) = acc };
        }
        thread::sync_threads();
        // SAFETY: both slots written before the barrier above.
        let sum = unsafe { *ws.add(0) + *ws.add(1) };
        let mean = (sum / HEAD as f64) as f32;
        let scale = rms_scale_of_mean_checked(mean, eps, fault, tid == 0);

        if p >= ctx as usize {
            if tid == 0 {
                fault.raise(FaultSite::CachePos);
            }
            // SAFETY: same slots read above; this thread owns them.
            unsafe {
                if is_q {
                    *q.get_unchecked_mut(base + tid) = f32::NAN;
                    *q.get_unchecked_mut(base + tid + APPEND_THREADS) = f32::NAN;
                } else {
                    *k.get_unchecked_mut(base + tid) = f32::NAN;
                    *k.get_unchecked_mut(base + tid + APPEND_THREADS) = f32::NAN;
                }
            }
            return; // block-uniform
        }

        // SAFETY: tid + 64 < 128 <= gq.len(), gk.len().
        let (g0, g1) = unsafe {
            let g = if is_q { gq } else { gk };
            (
                *g.get_unchecked(tid),
                *g.get_unchecked(tid + APPEND_THREADS),
            )
        };
        let n0 = (scale * g0) * x0;
        let n1 = (scale * g1) * x1;
        // SAFETY: SMEM is this block's own 128-f32 shared array.
        let smem = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SMEM) };

        let (mut y0, mut y1) = if turn == 0 {
            (n0, n1)
        } else if turn == 1 {
            // NeoX halves: thread `tid` already holds pair `(tid, tid + 64)`.
            let row_t = p * HEAD;
            // SAFETY: p < ctx and rot_stride == 128 when turn != 0.
            let (c, s) = unsafe {
                (
                    *table.get_unchecked(row_t + 2 * tid),
                    *table.get_unchecked(row_t + 2 * tid + 1),
                )
            };
            neox_pair(n0, n1, c, s)
        } else {
            // NORM pairs `(2*tid, 2*tid + 1)` via SMEM transpose.
            // SAFETY: tid < 64, smem holds 128 f32.
            unsafe {
                *smem.add(tid) = n0;
                *smem.add(tid + APPEND_THREADS) = n1;
            }
            thread::sync_threads();
            let row_t = p * HEAD;
            // SAFETY: 2*tid + 1 < 128 and p < ctx with rot_stride == 128.
            let (a0, a1, c, s) = unsafe {
                (
                    *smem.add(2 * tid),
                    *smem.add(2 * tid + 1),
                    *table.get_unchecked(row_t + 2 * tid),
                    *table.get_unchecked(row_t + 2 * tid + 1),
                )
            };
            let (r0, r1) = rope_pair_rn(a0, a1, c, s);
            thread::sync_threads();
            // SAFETY: 2*tid + 1 < 128; all threads read before the barrier above.
            unsafe {
                *smem.add(2 * tid) = r0;
                *smem.add(2 * tid + 1) = r1;
            }
            thread::sync_threads();
            // SAFETY: tid + 64 < 128; all threads wrote before the barrier above.
            let out = unsafe { (*smem.add(tid), *smem.add(tid + APPEND_THREADS)) };
            thread::sync_threads();
            out
        };

        if k_rot != 0 {
            // SAFETY: all 64 threads reach here together; smem holds 128 f32.
            (y0, y1) = unsafe { fwht_128_pair(y0, y1, tid, lane, smem) };
        }

        if is_q {
            // SAFETY: base + tid + 64 lies inside q; this thread owns both slots.
            unsafe {
                *q.get_unchecked_mut(base + tid) = y0;
                *q.get_unchecked_mut(base + tid + APPEND_THREADS) = y1;
            }
            return; // block-uniform
        }

        // SAFETY: base + tid + 64 lies inside k; this thread owns both slots.
        unsafe {
            *k.get_unchecked_mut(base + tid) = y0;
            *k.get_unchecked_mut(base + tid + APPEND_THREADS) = y1;
        }
        let row = kh * ctx as usize + p;
        // Warp 0 holds blocks 0 and 2; warp 1 holds blocks 1 and 3.
        // SAFETY: row < n_kv * ctx and launch contract bounds k_codes and scales[0..v_sbase].
        unsafe {
            write_block_warp(k_fmt, y0, w, row, lane, &mut k_codes, &mut scales, 0, fault);
            write_block_warp(
                k_fmt,
                y1,
                w + 2,
                row,
                lane,
                &mut k_codes,
                &mut scales,
                0,
                fault,
            );
        }

        // SAFETY: base + tid + 64 lies inside v by the launch contract.
        let (mut v0, mut v1) = unsafe {
            (
                *v.get_unchecked(base + tid),
                *v.get_unchecked(base + tid + APPEND_THREADS),
            )
        };
        if v_rot != 0 {
            // SAFETY: all 64 threads of this key-head block reach here together; smem holds 128 f32.
            (v0, v1) = unsafe { fwht_128_pair(v0, v1, tid, lane, smem) };
        }
        let v_sbase = n_kv as usize * ctx as usize * k_scale_u16s as usize;
        // SAFETY: row < n_kv * ctx and launch contract bounds v_codes and scales[v_sbase..].
        unsafe {
            write_block_warp(
                v_fmt,
                v0,
                w,
                row,
                lane,
                &mut v_codes,
                &mut scales,
                v_sbase,
                fault,
            );
            write_block_warp(
                v_fmt,
                v1,
                w + 2,
                row,
                lane,
                &mut v_codes,
                &mut scales,
                v_sbase,
                fault,
            );
        }
    }

    /// Quantized segment pass at `GROUP` (8) query heads per key head.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 8 * 128,
            k_codes.len() >= phys_kv * ctx * k_code_words,
            v_codes.len() >= phys_kv * ctx * v_code_words,
            scales.len() >= phys_kv * ctx * k_scale_u16s + phys_kv * ctx * v_scale_u16s,
            part_v.len() >= m * n_kv * 8 * segs * 128,
            part_ms.len() >= m * n_kv * 8 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_quant(
        q: &[f32],
        k_codes: &[u32],
        v_codes: &[u32],
        scales: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        phys_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        k_fmt: u32,
        v_fmt: u32,
        k_code_words: u32,
        v_code_words: u32,
        k_scale_u16s: u32,
        v_scale_u16s: u32,
        v_scale_off: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP * KEY_TILE }> = SharedArray::UNINIT;

        let _ = (k_code_words, v_code_words, k_scale_u16s, v_scale_u16s);
        // SAFETY: shared tiles belong to this block and satisfy `seg_h128_quant`'s contract.
        unsafe {
            seg_h128_quant::<GROUP, 1>(
                q,
                k_codes,
                v_codes,
                scales,
                n_keys_buf,
                scale,
                n_kv,
                phys_kv,
                ctx,
                segs,
                seg_keys,
                m,
                window,
                k_fmt,
                v_fmt,
                v_scale_off,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

    /// Quantized segment pass at `GROUP_4` (4) query heads per key head.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 4 * 128,
            k_codes.len() >= phys_kv * ctx * k_code_words,
            v_codes.len() >= phys_kv * ctx * v_code_words,
            scales.len() >= phys_kv * ctx * k_scale_u16s + phys_kv * ctx * v_scale_u16s,
            part_v.len() >= m * n_kv * 4 * segs * 128,
            part_ms.len() >= m * n_kv * 4 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_quant_g4(
        q: &[f32],
        k_codes: &[u32],
        v_codes: &[u32],
        scales: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        phys_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        k_fmt: u32,
        v_fmt: u32,
        k_code_words: u32,
        v_code_words: u32,
        k_scale_u16s: u32,
        v_scale_u16s: u32,
        v_scale_off: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP_4 * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP_4 * KEY_TILE }> = SharedArray::UNINIT;

        let _ = (k_code_words, v_code_words, k_scale_u16s, v_scale_u16s);
        // SAFETY: shared tiles belong to this block and satisfy `seg_h128_quant`'s contract.
        unsafe {
            seg_h128_quant::<GROUP_4, 1>(
                q,
                k_codes,
                v_codes,
                scales,
                n_keys_buf,
                scale,
                n_kv,
                phys_kv,
                ctx,
                segs,
                seg_keys,
                m,
                window,
                k_fmt,
                v_fmt,
                v_scale_off,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

    /// Quantized segment pass at `GROUP_16` (16 query heads per key head, 2 packs of 8).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 8 * 128,
            k_codes.len() >= phys_kv * ctx * k_code_words,
            v_codes.len() >= phys_kv * ctx * v_code_words,
            scales.len() >= phys_kv * ctx * k_scale_u16s + phys_kv * ctx * v_scale_u16s,
            part_v.len() >= m * n_kv * 8 * segs * 128,
            part_ms.len() >= m * n_kv * 8 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_quant_p2(
        q: &[f32],
        k_codes: &[u32],
        v_codes: &[u32],
        scales: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        phys_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        k_fmt: u32,
        v_fmt: u32,
        k_code_words: u32,
        v_code_words: u32,
        k_scale_u16s: u32,
        v_scale_u16s: u32,
        v_scale_off: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP * KEY_TILE }> = SharedArray::UNINIT;

        let _ = (k_code_words, v_code_words, k_scale_u16s, v_scale_u16s);
        // SAFETY: shared tiles belong to this block and satisfy `seg_h128_quant`'s contract.
        unsafe {
            seg_h128_quant::<GROUP, PACKS_16>(
                q,
                k_codes,
                v_codes,
                scales,
                n_keys_buf,
                scale,
                n_kv,
                phys_kv,
                ctx,
                segs,
                seg_keys,
                m,
                window,
                k_fmt,
                v_fmt,
                v_scale_off,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

    /// Segment merge with per-head sinks and optional fused inverse FWHT (`rot_v != 0`).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            sinks.len() >= n_head,
            part_v.len() >= m * n_head * segs * 128,
            part_ms.len() >= m * n_head * segs * 2,
            y.len() >= m * n_head * 128
        )
    )]
    pub fn gqa_flash_merge_h128_rot(
        part_v: &[f32],
        part_ms: &[f32],
        n_keys_buf: &[u32],
        sinks: &[f32],
        n_head: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        rot_v: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        static mut SMEM: SharedArray<f32, HEAD> = SharedArray::UNINIT;
        // SAFETY: SMEM belongs to this block and holds 128 f32.
        unsafe {
            merge_h128_rot_body::<true>(
                part_v,
                part_ms,
                n_keys_buf,
                sinks,
                n_head,
                ctx,
                segs,
                seg_keys,
                m,
                window,
                rot_v,
                fault,
                y,
                SharedArray::as_raw_mut_ptr(&raw mut SMEM),
            )
        };
    }

    /// Segment merge without sinks and optional fused inverse FWHT (`rot_v != 0`).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: device ABI takes arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            part_v.len() >= m * n_head * segs * 128,
            part_ms.len() >= m * n_head * segs * 2,
            y.len() >= m * n_head * 128
        )
    )]
    pub fn gqa_flash_merge_h128_rot_nosink(
        part_v: &[f32],
        part_ms: &[f32],
        n_keys_buf: &[u32],
        n_head: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        rot_v: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        static mut SMEM: SharedArray<f32, HEAD> = SharedArray::UNINIT;
        // SAFETY: SMEM belongs to this block and holds 128 f32.
        unsafe {
            merge_h128_rot_body::<false>(
                part_v,
                part_ms,
                n_keys_buf,
                &[],
                n_head,
                ctx,
                segs,
                seg_keys,
                m,
                window,
                rot_v,
                fault,
                y,
                SharedArray::as_raw_mut_ptr(&raw mut SMEM),
            )
        };
    }
}

/// Arguments for [`KvQuantH128Kernels::enqueue_append`].
pub struct QuantAppendArgs<'a> {
    pub q: &'a mut DeviceBuffer<f32>,
    pub k: &'a mut DeviceBuffer<f32>,
    pub v: &'a DeviceBuffer<f32>,
    pub gq: &'a DeviceBuffer<f32>,
    pub gk: &'a DeviceBuffer<f32>,
    pub table: &'a DeviceBuffer<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub eps: f32,
    pub n_head: usize,
    pub n_kv: usize,
    pub ctx: usize,
    pub m: usize,
    pub turn: Turn,
    pub kv: KvPair,
    pub fault: FaultSink,
    pub k_codes: &'a mut DeviceBuffer<u32>,
    pub v_codes: &'a mut DeviceBuffer<u32>,
    pub scales: &'a mut DeviceBuffer<u16>,
}

/// Arguments for [`KvQuantH128Kernels::enqueue_attention`].
pub struct QuantAttnArgs<'a> {
    pub q: &'a DeviceBuffer<f32>,
    pub k_codes: &'a DeviceBuffer<u32>,
    pub v_codes: &'a DeviceBuffer<u32>,
    pub scales: &'a DeviceBuffer<u16>,
    pub n_keys: &'a DeviceBuffer<u32>,
    pub scale: f32,
    pub n_head: usize,
    pub n_kv: usize,
    pub ctx: usize,
    pub m: usize,
    pub window: usize,
    pub kv: KvPair,
    pub sinks: Option<&'a DeviceBuffer<f32>>,
    pub part_v: &'a mut DeviceBuffer<f32>,
    pub part_ms: &'a mut DeviceBuffer<f32>,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Loaded device module for quantized head-128 KV append and attention. Allocates zero device
/// scratch.
pub struct KvQuantH128Kernels {
    module: kv_quant_h128_kernels::LoadedModule,
}

impl KvQuantH128Kernels {
    /// Load the device module into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: this package owns the embedded device bundle for `kv_quant_h128_kernels`.
        let module = unsafe { crate::shared_module!(kv_quant_h128_kernels, ctx)? };
        Ok(Self { module })
    }

    /// Enqueue QK RMS norm, optional RoPE, optional FWHT, and quantized K/V append.
    ///
    /// # Safety
    /// Valid positions in `args.pos[..args.m]` are distinct so no two blocks write the same row.
    pub unsafe fn enqueue_append(
        &self,
        stream: &CudaStream,
        args: QuantAppendArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "kv_quant_h128::enqueue_append";
        let QuantAppendArgs {
            q,
            k,
            v,
            gq,
            gk,
            table,
            pos,
            eps,
            n_head,
            n_kv,
            ctx,
            m,
            turn,
            kv,
            fault,
            k_codes,
            v_codes,
            scales,
        } = args;
        if n_head == 0 || n_kv == 0 || m == 0 || ctx == 0 || m > ctx {
            return Err(GpuError::shape(
                what,
                format!(
                    "need n_head, n_kv, ctx >= 1 and 1 <= m <= ctx, got n_head={n_head} \
                     n_kv={n_kv} ctx={ctx} m={m}"
                ),
            ));
        }
        let k_cw =
            kv.k.row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid k_fmt for head 128"))?;
        let v_cw =
            kv.v.row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid v_fmt for head 128"))?;
        let k_su =
            kv.k.row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid k_fmt scales for head 128"))?;
        let v_su =
            kv.v.row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid v_fmt scales for head 128"))?;
        let rot_stride = if turn == Turn::None { 0 } else { HEAD };
        let rows = n_kv * ctx;
        let lens = [
            ("q", q.len(), m * n_head * HEAD),
            ("k", k.len(), m * n_kv * HEAD),
            ("v", v.len(), m * n_kv * HEAD),
            ("gq", gq.len(), HEAD),
            ("gk", gk.len(), HEAD),
            ("table", table.len(), ctx * rot_stride),
            ("pos", pos.len(), m),
            ("k_codes", k_codes.len(), rows * k_cw),
            ("v_codes", v_codes.len(), rows * v_cw),
            ("scales", scales.len(), rows * (k_su + v_su)),
        ];
        if let Some((name, got, need)) = lens.iter().find(|(_, got, need)| got < need) {
            return Err(GpuError::shape(
                what,
                format!("{name}.len() {got} < {need}"),
            ));
        }
        let turn_u: u32 = match turn {
            Turn::None => 0,
            Turn::Neox => 1,
            Turn::NormPair => 2,
        };
        let grid = launch_u32(what, "grid", m * (n_head + n_kv))?;
        let prep = self
            .module
            .prepare_qk_append_quant_h128(LaunchConfig1D::new(grid, APPEND_THREADS_U32, 0))?;
        self.module.qk_append_quant_h128(
            stream,
            &prep,
            gq,
            gk,
            table,
            pos,
            v,
            eps,
            launch_u32(what, "n_head", n_head)?,
            launch_u32(what, "n_kv", n_kv)?,
            launch_u32(what, "ctx", ctx)?,
            launch_u32(what, "m", m)?,
            turn_u,
            rot_stride as u32,
            kv.k.tag(),
            kv.v.tag(),
            u32::from(kv.k.is_rotated()),
            u32::from(kv.v.is_rotated()),
            k_cw as u32,
            v_cw as u32,
            k_su as u32,
            v_su as u32,
            fault,
            q,
            k,
            k_codes,
            v_codes,
            scales,
        )?;
        Ok(())
    }

    /// Enqueue quantized flash GQA attention (`seg_h128_quant` + `merge_h128_rot`).
    pub fn enqueue_attention(
        &self,
        stream: &CudaStream,
        args: QuantAttnArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "kv_quant_h128::enqueue_attention";
        let QuantAttnArgs {
            q,
            k_codes,
            v_codes,
            scales,
            n_keys,
            scale,
            n_head,
            n_kv,
            ctx,
            m,
            window,
            kv,
            sinks,
            part_v,
            part_ms,
            fault,
            y,
        } = args;
        if n_kv == 0 || ctx == 0 || m == 0 {
            return Err(GpuError::shape(
                what,
                format!("need n_kv, ctx and m >= 1, got n_kv={n_kv} ctx={ctx} m={m}"),
            ));
        }
        let Some(group) = served_group(n_head, n_kv) else {
            return Err(GpuError::shape(
                what,
                group_refusal("quant kernels", n_head, n_kv),
            ));
        };
        if let Some(why) = group_sinks_refusal(group, sinks.is_some()) {
            return Err(GpuError::shape(what, why));
        }
        if !scale.is_finite() {
            return Err(GpuError::shape(
                what,
                format!("the score scale must be finite, got {scale}"),
            ));
        }
        let k_cw =
            kv.k.row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid k_fmt"))?;
        let v_cw =
            kv.v.row_code_words(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid v_fmt"))?;
        let k_su =
            kv.k.row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid k_fmt scales"))?;
        let v_su =
            kv.v.row_scale_u16s(HEAD)
                .ok_or_else(|| GpuError::shape(what, "invalid v_fmt scales"))?;
        let segs = window_segments(window);
        let rows = n_kv * ctx;
        let v_scale_off = rows * k_su;
        let lens = [
            ("q", q.len(), m * n_head * HEAD),
            ("k_codes", k_codes.len(), rows * k_cw),
            ("v_codes", v_codes.len(), rows * v_cw),
            ("scales", scales.len(), rows * (k_su + v_su)),
            ("n_keys", n_keys.len(), m),
            ("part_v", part_v.len(), m * n_head * segs * HEAD),
            ("part_ms", part_ms.len(), m * n_head * segs * 2),
            ("y", y.len(), m * n_head * HEAD),
        ];
        if let Some((name, got, need)) = lens.iter().find(|(_, got, need)| got < need) {
            return Err(GpuError::shape(
                what,
                format!("{name}.len() {got} < {need}"),
            ));
        }
        if let Some(sinks) = sinks
            && sinks.len() < n_head
        {
            return Err(GpuError::shape(
                what,
                format!("sinks.len() {} < {n_head}", sinks.len()),
            ));
        }

        let key_heads = launch_key_heads(group, n_kv);
        let grid = launch_u32(what, "grid", m * key_heads * segs)?;
        let n_kv_u = launch_u32(what, "n_kv", key_heads)?;
        let phys_kv_u = launch_u32(what, "phys_kv", n_kv)?;
        let ctx_u = launch_u32(what, "ctx", ctx)?;
        let segs_u = launch_u32(what, "segs", segs)?;
        let seg_keys = launch_u32(what, "seg_keys", SEG_KEYS)?;
        let m_u = launch_u32(what, "m", m)?;
        let window_u = launch_u32(what, "window", window)?;
        let heads_u = launch_u32(what, "n_head", n_head)?;
        let v_scale_off_u = launch_u32(what, "v_scale_off", v_scale_off)?;
        let k_fmt = kv.k.tag();
        let v_fmt = kv.v.tag();

        match group {
            GROUP_4 => {
                let prep = self
                    .module
                    .prepare_gqa_flash_seg_h128_quant_g4(LaunchConfig1D::new(
                        grid,
                        THREADS_G4_U32,
                        0,
                    ))?;
                self.module.gqa_flash_seg_h128_quant_g4(
                    stream,
                    &prep,
                    q,
                    k_codes,
                    v_codes,
                    scales,
                    n_keys,
                    scale,
                    n_kv_u,
                    phys_kv_u,
                    ctx_u,
                    segs_u,
                    seg_keys,
                    m_u,
                    window_u,
                    k_fmt,
                    v_fmt,
                    k_cw as u32,
                    v_cw as u32,
                    k_su as u32,
                    v_su as u32,
                    v_scale_off_u,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            GROUP => {
                let prep = self
                    .module
                    .prepare_gqa_flash_seg_h128_quant(LaunchConfig1D::new(grid, THREADS_U32, 0))?;
                self.module.gqa_flash_seg_h128_quant(
                    stream,
                    &prep,
                    q,
                    k_codes,
                    v_codes,
                    scales,
                    n_keys,
                    scale,
                    n_kv_u,
                    phys_kv_u,
                    ctx_u,
                    segs_u,
                    seg_keys,
                    m_u,
                    window_u,
                    k_fmt,
                    v_fmt,
                    k_cw as u32,
                    v_cw as u32,
                    k_su as u32,
                    v_su as u32,
                    v_scale_off_u,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            GROUP_16 => {
                let prep = self
                    .module
                    .prepare_gqa_flash_seg_h128_quant_p2(LaunchConfig1D::new(
                        grid,
                        THREADS_U32,
                        0,
                    ))?;
                self.module.gqa_flash_seg_h128_quant_p2(
                    stream,
                    &prep,
                    q,
                    k_codes,
                    v_codes,
                    scales,
                    n_keys,
                    scale,
                    n_kv_u,
                    phys_kv_u,
                    ctx_u,
                    segs_u,
                    seg_keys,
                    m_u,
                    window_u,
                    k_fmt,
                    v_fmt,
                    k_cw as u32,
                    v_cw as u32,
                    k_su as u32,
                    v_su as u32,
                    v_scale_off_u,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            other => {
                return Err(GpuError::shape(
                    what,
                    format!("no quant segment entry for group {other}"),
                ));
            }
        }

        let merge_grid = launch_u32(what, "merge grid", m * n_head)?;
        let merge = LaunchConfig1D::new(merge_grid, MERGE_THREADS, 0);
        let rot_v = u32::from(kv.v.is_rotated());
        if let Some(sinks) = sinks {
            let prep = self.module.prepare_gqa_flash_merge_h128_rot(merge)?;
            self.module.gqa_flash_merge_h128_rot(
                stream, &prep, part_v, part_ms, n_keys, sinks, heads_u, ctx_u, segs_u, seg_keys,
                m_u, window_u, rot_v, fault, &mut *y,
            )?;
        } else {
            let prep = self.module.prepare_gqa_flash_merge_h128_rot_nosink(merge)?;
            self.module.gqa_flash_merge_h128_rot_nosink(
                stream, &prep, part_v, part_ms, n_keys, heads_u, ctx_u, segs_u, seg_keys, m_u,
                window_u, rot_v, fault, &mut *y,
            )?;
        }
        Ok(())
    }
}

const _: () = assert!(SEGMENTS >= 1);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::flash_gqa_h128_swa::{H128SwaArgs, H128SwaKernels};
    use crate::qk_rms::{QkRmsArgs, QkRmsKernels};
    use crate::rope_neox::{NeoxArgs, RopeNeoxKernels};
    use crate::rope_table::{RopeRows, RopeSpec, RopeTable};

    fn synth(n: usize, seed: u64, outliers: bool) -> Vec<f32> {
        let mut s = seed;
        let mut next = || -> f32 {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        };
        let mut out = vec![0.0f32; n];
        for (i, v) in out.iter_mut().enumerate() {
            let d = i % HEAD;
            let boost = if outliers && matches!(d, 3 | 17 | 64 | 111) {
                8.0
            } else {
                1.0
            };
            *v = next() * boost;
        }
        out
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
    }

    /// Real-GPU parity check of every quantized KV format (`q8_0`, `q8_0/hq4`, `hq4_1`, `hq4`,
    /// `hq3`, `f16/hq4`, `hq4/f16`) across `Turn::None` and `Turn::Neox`, and across `GROUP_4`,
    /// `GROUP`, and `GROUP_16` (Glimmer's 32/2), against the exact FP16 reference kernels.
    #[test]
    #[ignore = "requires CUDA GPU; run via cargo oxide test --release -- --ignored"]
    fn hw_kv_quant_h128_matches_f16_reference() {
        let gpu = Gpu::new().expect("open gpu");
        let stream = gpu.stream();
        let fault = gpu.layer_sink(0).expect("fault sink");
        let qk = QkRmsKernels::load(gpu.context()).expect("load qk");
        let rope_k = RopeNeoxKernels::load(gpu.context()).expect("load rope");
        let flash = H128SwaKernels::load(gpu.context()).expect("load flash");
        let quant = KvQuantH128Kernels::load(gpu.context()).expect("load quant");

        let ctx = 128usize;
        let m = 96usize;
        let eps = 1e-6f32;
        let scale = 1.0 / (HEAD as f32).sqrt();
        let table = RopeTable::new(&RopeSpec::window(10_000.0, HEAD)).expect("rope table");
        let rope = RopeRows::new(stream, &table, HEAD, ctx).expect("rope rows");
        let pos_h: Vec<u32> = (0..m as u32).collect();
        let n_keys_h: Vec<u32> = (1..=m as u32).collect();
        let pos = DeviceBuffer::from_host(stream, &pos_h).expect("pos");
        let n_keys = DeviceBuffer::from_host(stream, &n_keys_h).expect("n_keys");
        let gq = DeviceBuffer::from_host(stream, &vec![1.0f32; HEAD]).expect("gq");
        let gk = DeviceBuffer::from_host(stream, &vec![1.0f32; HEAD]).expect("gk");

        for (n_head, n_kv, turn) in [
            (32usize, 2usize, Turn::None),
            (16usize, 2usize, Turn::Neox),
            (8usize, 2usize, Turn::None),
        ] {
            let q_in = synth(m * n_head * HEAD, 101 + n_head as u64, true);
            let k_in = synth(m * n_kv * HEAD, 202 + n_head as u64, true);
            let v_in = synth(m * n_kv * HEAD, 303 + n_head as u64, true);

            // Reference FP16 run.
            let mut q_ref = DeviceBuffer::from_host(stream, &q_in).expect("q_ref");
            let mut k_ref = DeviceBuffer::from_host(stream, &k_in).expect("k_ref");
            let v_dev = DeviceBuffer::from_host(stream, &v_in).expect("v_dev");
            let mut ck_ref = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD).expect("ck");
            let mut cv_ref = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD).expect("cv");
            let segs = window_segments(0);
            let mut part_v =
                DeviceBuffer::<f32>::zeroed(stream, m * n_head * segs * HEAD).expect("pv");
            let mut part_ms =
                DeviceBuffer::<f32>::zeroed(stream, m * n_head * segs * 2).expect("pm");
            let mut y_ref = DeviceBuffer::<f32>::zeroed(stream, m * n_head * HEAD).expect("y_ref");
            match turn {
                Turn::None => qk
                    .enqueue(
                        stream,
                        QkRmsArgs {
                            q: &mut q_ref,
                            k: &mut k_ref,
                            v: &v_dev,
                            gq: &gq,
                            gk: &gk,
                            pos: &pos,
                            eps,
                            n_head,
                            n_kv,
                            ctx,
                            m,
                            fault,
                            cache_k: &mut ck_ref,
                            cache_v: &mut cv_ref,
                        },
                    )
                    .expect("ref qk"),
                Turn::Neox => {
                    // SAFETY: `pos` holds distinct `0..m` indices inside `ctx`.
                    unsafe {
                        rope_k
                            .enqueue_head_norm_neox_append(
                                stream,
                                NeoxArgs {
                                    q: &mut q_ref,
                                    k: &mut k_ref,
                                    v: &v_dev,
                                    gq: &gq,
                                    gk: &gk,
                                    table: &rope.table,
                                    pos: &pos,
                                    eps,
                                    n_head,
                                    n_kv,
                                    ctx,
                                    m,
                                    fault,
                                    cache_k: &mut ck_ref,
                                    cache_v: &mut cv_ref,
                                },
                            )
                            .expect("ref neox");
                    }
                }
                Turn::NormPair => unreachable!(),
            }
            flash
                .enqueue(
                    stream,
                    H128SwaArgs {
                        q: &q_ref,
                        kc: &ck_ref,
                        vc: &cv_ref,
                        n_keys: &n_keys,
                        scale,
                        n_kv,
                        ctx,
                        m,
                        window: 0,
                        sinks: None,
                        part_v: &mut part_v,
                        part_ms: &mut part_ms,
                        fault,
                        y: &mut y_ref,
                    },
                    n_head,
                )
                .expect("ref flash");
            let ref_out = y_ref.to_host_vec(stream).expect("ref out");
            assert!(ref_out.iter().all(|x| x.is_finite()));

            for (kv, min_cos) in [
                (
                    KvPair {
                        k: KvSideFmt::Q8_0,
                        v: KvSideFmt::Q8_0,
                    },
                    0.9999,
                ),
                (
                    KvPair {
                        k: KvSideFmt::Q8_0,
                        v: KvSideFmt::Hq4,
                    },
                    0.997,
                ),
                (
                    KvPair {
                        k: KvSideFmt::F16,
                        v: KvSideFmt::Hq4,
                    },
                    0.997,
                ),
                (
                    KvPair {
                        k: KvSideFmt::Hq4,
                        v: KvSideFmt::F16,
                    },
                    0.997,
                ),
                (
                    KvPair {
                        k: KvSideFmt::Hq4_1,
                        v: KvSideFmt::Hq4_1,
                    },
                    0.995,
                ),
                (
                    KvPair {
                        k: KvSideFmt::Hq4,
                        v: KvSideFmt::Hq4,
                    },
                    0.994,
                ),
                (
                    KvPair {
                        k: KvSideFmt::Hq3,
                        v: KvSideFmt::Hq3,
                    },
                    0.975,
                ),
            ] {
                let mut q_d = DeviceBuffer::from_host(stream, &q_in).expect("q");
                let mut k_d = DeviceBuffer::from_host(stream, &k_in).expect("k");
                let k_cw = kv.k.row_code_words(HEAD).unwrap();
                let v_cw = kv.v.row_code_words(HEAD).unwrap();
                let k_su = kv.k.row_scale_u16s(HEAD).unwrap();
                let v_su = kv.v.row_scale_u16s(HEAD).unwrap();
                let mut k_codes = DeviceBuffer::<u32>::zeroed(stream, n_kv * ctx * k_cw).unwrap();
                let mut v_codes = DeviceBuffer::<u32>::zeroed(stream, n_kv * ctx * v_cw).unwrap();
                let mut scales =
                    DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * (k_su + v_su)).unwrap();
                let mut y_d = DeviceBuffer::<f32>::zeroed(stream, m * n_head * HEAD).unwrap();
                // SAFETY: `pos` holds distinct `0..m` indices inside `ctx`.
                unsafe {
                    quant
                        .enqueue_append(
                            stream,
                            QuantAppendArgs {
                                q: &mut q_d,
                                k: &mut k_d,
                                v: &v_dev,
                                gq: &gq,
                                gk: &gk,
                                table: &rope.table,
                                pos: &pos,
                                eps,
                                n_head,
                                n_kv,
                                ctx,
                                m,
                                turn,
                                kv,
                                fault,
                                k_codes: &mut k_codes,
                                v_codes: &mut v_codes,
                                scales: &mut scales,
                            },
                        )
                        .expect("quant append");
                }
                quant
                    .enqueue_attention(
                        stream,
                        QuantAttnArgs {
                            q: &q_d,
                            k_codes: &k_codes,
                            v_codes: &v_codes,
                            scales: &scales,
                            n_keys: &n_keys,
                            scale,
                            n_head,
                            n_kv,
                            ctx,
                            m,
                            window: 0,
                            kv,
                            sinks: None,
                            part_v: &mut part_v,
                            part_ms: &mut part_ms,
                            fault,
                            y: &mut y_d,
                        },
                    )
                    .expect("quant attn");
                let got = y_d.to_host_vec(stream).expect("got");
                assert!(
                    got.iter().all(|x| x.is_finite()),
                    "non-finite output for {kv}"
                );
                let cos = cosine(&ref_out, &got);
                eprintln!(
                    "kv_quant_h128 parity: heads={n_head}/{n_kv} turn={turn:?} kv={kv} cosine={cos:.6}"
                );
                assert!(
                    cos >= min_cos,
                    "heads={n_head}/{n_kv} turn={turn:?} kv={kv} cosine={cos:.6} < {min_cos}"
                );
            }
        }
    }
}
