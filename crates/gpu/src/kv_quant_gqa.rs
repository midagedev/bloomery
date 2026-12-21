//! Shared device quantization & in-register warp FWHT helpers for Qwen GQA caches (`HEAD = 128`
//! and `HEAD = 256`), serving `rope_neox`, `rope_norm`, `flash_gqa`, and `flash_gqa_prefill`.
//!
//! Layout per side (`K` or `V`) in two-plane form `(codes: &[u32], scales: &[u16])` for a head of
//! `HEAD` values (`128` or `256`, `HEAD/32` blocks of 32):
//!
//! - `f16` (`tag = 0`): `codes` holds `HEAD / 2` `u32` words (two `f16` values per word), `scales`
//!   empty (`0` `u16`).
//! - `q8_0` (`tag = 1`): `codes` holds `HEAD / 4` `u32` words (`4` signed `i8` per word), `scales`
//!   holds `HEAD / 32` `u16` f16 scales.
//! - `hq4` (`tag = 2`): rotated via `R_HEAD = D · H_HEAD · D`, `codes` holds `HEAD / 8` `u32`
//!   words (`8` nibbles per word), `scales` holds `HEAD / 32` `u16` f16 scales.
//! - `hq4_1` (`tag = 3`): rotated via `R_HEAD`, `codes` holds `HEAD / 8` `u32` words, `scales`
//!   holds `HEAD / 16` `u16` `(scale, min)` pairs.
//! - `hq3` (`tag = 4`): rotated via `R_HEAD`, `codes` holds `3 * HEAD / 32` `u32` words
//!   (`[lo0, lo1, hi]` per block), `scales` holds `HEAD / 32` `u16` f16 scales.
//!
//! Because `dequant_side_{128,256}_warp` applies the self-inverse warp FWHT in registers when
//! staging key and value tiles back into the original basis, queries `Q` (including `NormedRows`)
//! and gated/merged outputs `O` (including `GatedOut` and `gqa_flash_merge`) require zero rotation
//! changes and zero extra kernel launches.

use crate::fault::{FaultSink, FaultSite};
use crate::flash::{cache_f16_pair, f32_to_f16_bits, half_bits_to_f32};
use crate::flash_gqa::q8_word_values;
use cuda_device::{DisjointSlice, thread, warp};
use model::arch::kv_quant::{KvSideFmt, RADEMACHER_SIGN_BITS, RADEMACHER_SIGN_BITS_256};

const INV_SQRT_128: f32 = 0.088_388_35;
const INV_SQRT_256: f32 = 0.062_5;
const F16_MAX: f32 = 65_504.0;

pub(crate) const TAG_F16: u32 = KvSideFmt::F16.tag();
pub(crate) const TAG_Q8_0: u32 = KvSideFmt::Q8_0.tag();
pub(crate) const TAG_HQ4: u32 = KvSideFmt::Hq4.tag();
pub(crate) const TAG_HQ4_1: u32 = KvSideFmt::Hq4_1.tag();

/// ggml magic-number round to nearest integer.
#[inline(always)]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    ((f32::to_bits(val) & 0x007f_ffff) as i32) - 0x0040_0000
}

/// Deterministic balanced 128-bit Rademacher sign flip at `idx` (`0..128`).
#[inline(always)]
fn rademacher_flip_128(x: f32, idx: usize) -> f32 {
    let word = match idx >> 5 {
        0 => RADEMACHER_SIGN_BITS[0],
        1 => RADEMACHER_SIGN_BITS[1],
        2 => RADEMACHER_SIGN_BITS[2],
        _ => RADEMACHER_SIGN_BITS[3],
    };
    let bit = (word >> (idx & 31)) & 1;
    f32::from_bits(x.to_bits() ^ (bit << 31))
}

/// Deterministic balanced 256-bit Rademacher sign flip at `idx` (`0..256`).
#[inline(always)]
fn rademacher_flip_256(x: f32, idx: usize) -> f32 {
    let word = match idx >> 5 {
        0 => RADEMACHER_SIGN_BITS_256[0],
        1 => RADEMACHER_SIGN_BITS_256[1],
        2 => RADEMACHER_SIGN_BITS_256[2],
        3 => RADEMACHER_SIGN_BITS_256[3],
        4 => RADEMACHER_SIGN_BITS_256[4],
        5 => RADEMACHER_SIGN_BITS_256[5],
        6 => RADEMACHER_SIGN_BITS_256[6],
        _ => RADEMACHER_SIGN_BITS_256[7],
    };
    let bit = (word >> (idx & 31)) & 1;
    f32::from_bits(x.to_bits() ^ (bit << 31))
}

/// Self-inverse 7-stage randomized FWHT-128 across a 32-lane warp, 100% in registers (zero smem,
/// zero barriers). Lane `lane` (`0..32`) owns contiguous elements `4*lane .. 4*lane + 3`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) fn fwht_128_warp(mut v: [f32; 4], lane: usize) -> [f32; 4] {
    let base = lane << 2;
    v[0] = rademacher_flip_128(v[0], base);
    v[1] = rademacher_flip_128(v[1], base + 1);
    v[2] = rademacher_flip_128(v[2], base + 2);
    v[3] = rademacher_flip_128(v[3], base + 3);
    // Stages 0 & 1 (strides 1 and 2): local 4-point Hadamard butterfly.
    let s0 = v[0] + v[1];
    let s1 = v[0] - v[1];
    let s2 = v[2] + v[3];
    let s3 = v[2] - v[3];
    v = [s0 + s2, s1 + s3, s0 - s2, s1 - s3];
    // Stages 2..6 (strides 4, 8, 16, 32, 64): 5 warp shuffles.
    let mut mask = 1u32;
    while mask <= 16 {
        let hi = (lane & (mask as usize)) != 0;
        for k in 0..4 {
            cuda_device::thread::__unroll_config::<0>();
            let p = warp::shuffle_xor_f32(v[k], mask);
            v[k] = if hi { p - v[k] } else { v[k] + p };
        }
        mask <<= 1;
    }
    [
        rademacher_flip_128(v[0] * INV_SQRT_128, base),
        rademacher_flip_128(v[1] * INV_SQRT_128, base + 1),
        rademacher_flip_128(v[2] * INV_SQRT_128, base + 2),
        rademacher_flip_128(v[3] * INV_SQRT_128, base + 3),
    ]
}

/// Self-inverse 8-stage randomized FWHT-256 across a 32-lane warp, 100% in registers (zero smem,
/// zero barriers). Lane `lane` (`0..32`) owns `v[0..4] = 4*lane + 0..3` and
/// `v[4..8] = 128 + 4*lane + 0..3`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) fn fwht_256_warp(mut v: [f32; 8], lane: usize) -> [f32; 8] {
    let base = lane << 2;
    for k in 0..4 {
        cuda_device::thread::__unroll_config::<0>();
        v[k] = rademacher_flip_256(v[k], base + k);
        v[4 + k] = rademacher_flip_256(v[4 + k], 128 + base + k);
    }
    // Stages 0 & 1 (strides 1 and 2): two local 4-point butterflies.
    let a0 = v[0] + v[1];
    let a1 = v[0] - v[1];
    let a2 = v[2] + v[3];
    let a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    let b0 = v[4] + v[5];
    let b1 = v[4] - v[5];
    let b2 = v[6] + v[7];
    let b3 = v[6] - v[7];
    v[4] = b0 + b2;
    v[5] = b1 + b3;
    v[6] = b0 - b2;
    v[7] = b1 - b3;
    // Stages 2..6 (strides 4, 8, 16, 32, 64): 5 warp shuffles.
    let mut mask = 1u32;
    while mask <= 16 {
        let hi = (lane & (mask as usize)) != 0;
        for k in 0..8 {
            cuda_device::thread::__unroll_config::<0>();
            let p = warp::shuffle_xor_f32(v[k], mask);
            v[k] = if hi { p - v[k] } else { v[k] + p };
        }
        mask <<= 1;
    }
    // Stage 7 (stride 128): local butterfly between low and high halves + scale + post-Rademacher.
    let mut out = [0.0f32; 8];
    for k in 0..4 {
        cuda_device::thread::__unroll_config::<0>();
        let lo = v[k];
        let hi = v[4 + k];
        out[k] = rademacher_flip_256((lo + hi) * INV_SQRT_256, base + k);
        out[4 + k] = rademacher_flip_256((lo - hi) * INV_SQRT_256, 128 + base + k);
    }
    out
}

/// Quantize one 32-value block (`blk` in `0..HEAD/32`) of row `row` in format `fmt` from the 32
/// warp lanes into two-plane buffers `(codes, scales)`.
///
/// # Safety
/// All 32 lanes of the warp call together for the same `(fmt, row, blk)`. Output offsets for
/// `fmt` and `HEAD` lie within `codes` and `scales`, and no other warp writes `(row, blk)`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device helper: flat state avoids register spills (rust-quality R8)"
)]
unsafe fn write_gqa_block_warp<const HEAD: usize>(
    fmt: u32,
    x: f32,
    blk: usize,
    row: usize,
    lane: usize,
    codes: &mut DisjointSlice<u32>,
    scales: &mut DisjointSlice<u16>,
    fault: FaultSink,
) {
    const { assert!(HEAD == 128 || HEAD == 256) };
    let blocks = HEAD / 32;
    match fmt {
        TAG_F16 => {
            let peer = warp::shuffle_xor_f32(x, 1);
            if (lane & 1) == 0 {
                let (h0, h1) = cache_f16_pair(x, peer, fault);
                let word = u32::from(h0) | (u32::from(h1) << 16);
                // SAFETY: row * (HEAD/2) + blk * 16 + lane/2 lies inside `codes`.
                unsafe {
                    *codes.get_unchecked_mut(row * (HEAD / 2) + blk * 16 + (lane >> 1)) = word
                };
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
            // SAFETY: caller guarantees Q8_0 code and scale planes fit `(row, blk)`.
            unsafe {
                if (lane & 3) == 0 {
                    *codes.get_unchecked_mut(row * (HEAD / 4) + blk * 8 + (lane >> 2)) = word;
                }
                if lane == 0 {
                    *scales.get_unchecked_mut(row * blocks + blk) = f32_to_f16_bits(dv);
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
            // SAFETY: caller guarantees HQ4 code and scale planes fit `(row, blk)`.
            unsafe {
                if (lane & 7) == 0 {
                    *codes.get_unchecked_mut(row * (HEAD / 8) + blk * 4 + (lane >> 3)) = word;
                }
                if lane == 0 {
                    *scales.get_unchecked_mut(row * blocks + blk) = dbits;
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
            // SAFETY: caller guarantees HQ4_1 code and scale planes fit `(row, blk)`.
            unsafe {
                if (lane & 7) == 0 {
                    *codes.get_unchecked_mut(row * (HEAD / 8) + blk * 4 + (lane >> 3)) = word;
                }
                if lane == 0 {
                    let sb = row * (blocks * 2) + blk * 2;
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
            let base = row * (blocks * 3) + blk * 3;
            // SAFETY: caller guarantees HQ3 code and scale planes fit `(row, blk)`.
            unsafe {
                if lane == 0 {
                    *codes.get_unchecked_mut(base) = lo_word;
                    *codes.get_unchecked_mut(base + 2) = hi_word;
                    *scales.get_unchecked_mut(row * blocks + blk) = dbits;
                } else if lane == 16 {
                    *codes.get_unchecked_mut(base + 1) = lo_word;
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
    }
}

/// Apply optional randomized FWHT (`R_128` or `R_256`) to the `HEAD` values staged in
/// `smem[0..HEAD]` by a block of `HEAD / 2` threads, then quantize and store into `(codes, scales)`
/// at row `row`. Leaves a trailing `sync_threads()` so `smem` can be reused immediately afterward.
///
/// # Safety
/// All `HEAD / 2` threads (`tid = 0..HEAD/2`) call together after publishing `smem[0..HEAD]` with
/// `sync_threads()`. `codes` and `scales` hold row `row` for `(HEAD, fmt)` and no other block
/// writes `row`.
#[inline(always)]
pub(crate) unsafe fn write_gqa_row_from_smem<const HEAD: usize>(
    fmt: u32,
    tid: usize,
    row: usize,
    codes: &mut DisjointSlice<u32>,
    scales: &mut DisjointSlice<u16>,
    smem: *mut f32,
    fault: FaultSink,
) {
    const { assert!(HEAD == 128 || HEAD == 256) };
    let half = HEAD / 2;
    let wid = tid >> 5;
    let lane = tid & 31;

    if fmt != TAG_F16 && fmt != TAG_Q8_0 {
        // SAFETY: tid < HEAD/2, so tid and tid + half lie inside smem[0..HEAD].
        let (x0, x1) = unsafe { (*smem.add(tid), *smem.add(tid + half)) };
        let (mut a0, mut a1) = if HEAD == 128 {
            (
                rademacher_flip_128(x0, tid),
                rademacher_flip_128(x1, tid + half),
            )
        } else {
            (
                rademacher_flip_256(x0, tid),
                rademacher_flip_256(x1, tid + half),
            )
        };
        // Stages 0..4 (strides 1, 2, 4, 8, 16): pure warp shuffles.
        let mut mask = 1u32;
        while mask <= 16 {
            let p0 = warp::shuffle_xor_f32(a0, mask);
            let p1 = warp::shuffle_xor_f32(a1, mask);
            let hi = (lane & (mask as usize)) != 0;
            a0 = if hi { p0 - a0 } else { a0 + p0 };
            a1 = if hi { p1 - a1 } else { a1 + p1 };
            mask <<= 1;
        }
        thread::sync_threads();
        // SAFETY: tid and tid + half lie inside smem[0..HEAD].
        unsafe {
            *smem.add(tid) = a0;
            *smem.add(tid + half) = a1;
        }
        thread::sync_threads();

        if HEAD == 128 {
            // Stage 5 (stride 32) across the 2 warps, then stage 6 (stride 64) local.
            let peer = tid ^ 32;
            // SAFETY: peer < 64.
            let (p0, p1) = unsafe { (*smem.add(peer), *smem.add(peer + 64)) };
            let hi32 = (tid & 32) != 0;
            a0 = if hi32 { p0 - a0 } else { a0 + p0 };
            a1 = if hi32 { p1 - a1 } else { a1 + p1 };
            let y0 = rademacher_flip_128((a0 + a1) * INV_SQRT_128, tid);
            let y1 = rademacher_flip_128((a0 - a1) * INV_SQRT_128, tid + 64);
            thread::sync_threads();
            // SAFETY: tid and tid + 64 lie inside smem[0..128].
            unsafe {
                *smem.add(tid) = y0;
                *smem.add(tid + 64) = y1;
            }
            thread::sync_threads();
        } else {
            // HEAD == 256: stages 5 & 6 (strides 32 and 64) across the 4 warps, then stage 7 (128).
            // SAFETY: lane < 32, so lane + {0, 32, 64, 96} < 128 and +128 < 256.
            let (l0, l1, l2, l3, h0, h1, h2, h3) = unsafe {
                (
                    *smem.add(lane),
                    *smem.add(lane + 32),
                    *smem.add(lane + 64),
                    *smem.add(lane + 96),
                    *smem.add(128 + lane),
                    *smem.add(128 + lane + 32),
                    *smem.add(128 + lane + 64),
                    *smem.add(128 + lane + 96),
                )
            };
            let combine4 = |u0: f32, u1: f32, u2: f32, u3: f32, w: usize| {
                let s0 = u0 + u1;
                let s1 = u0 - u1;
                let s2 = u2 + u3;
                let s3 = u2 - u3;
                match w {
                    0 => s0 + s2,
                    1 => s1 + s3,
                    2 => s0 - s2,
                    _ => s1 - s3,
                }
            };
            let lo = combine4(l0, l1, l2, l3, wid);
            let hi = combine4(h0, h1, h2, h3, wid);
            let y0 = rademacher_flip_256((lo + hi) * INV_SQRT_256, tid);
            let y1 = rademacher_flip_256((lo - hi) * INV_SQRT_256, tid + 128);
            thread::sync_threads();
            // SAFETY: tid and tid + 128 lie inside smem[0..256].
            unsafe {
                *smem.add(tid) = y0;
                *smem.add(tid + 128) = y1;
            }
            thread::sync_threads();
        }
    }

    // Each warp (`2` for HEAD=128, `4` for HEAD=256) quantizes its 2 contiguous 32-value blocks.
    let blk0 = wid * 2;
    // SAFETY: (blk0 + 1) * 32 + lane < HEAD, published above.
    let (v0, v1) = unsafe {
        (
            *smem.add(blk0 * 32 + lane),
            *smem.add((blk0 + 1) * 32 + lane),
        )
    };
    // SAFETY: all 32 lanes call together on disjoint blocks per warp.
    unsafe {
        write_gqa_block_warp::<HEAD>(fmt, v0, blk0, row, lane, codes, scales, fault);
        write_gqa_block_warp::<HEAD>(fmt, v1, blk0 + 1, row, lane, codes, scales, fault);
    }
    thread::sync_threads();
}

/// Dequantize 4 contiguous values `4*lane .. 4*lane + 3` of one 128-value slice (`half` in `0..1`
/// for HEAD=128, `0..2` for HEAD=256) of row `row` in format `fmt` (BEFORE any inverse FWHT).
///
/// # Safety
/// `row` lies inside `(codes, scales)` sized for `(HEAD, fmt)`, `lane < 32`, `half < HEAD/128`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn dequant_quad_raw<const HEAD: usize>(
    fmt: u32,
    codes: &[u32],
    scales: &[u16],
    row: usize,
    half: usize,
    lane: usize,
) -> [f32; 4] {
    const { assert!(HEAD == 128 || HEAD == 256) };
    let blocks = HEAD / 32;
    let blk = half * 4 + (lane >> 3);
    let in_blk = lane & 7; // 0..8 -> elements 4*in_blk .. +3
    match fmt {
        TAG_F16 => {
            let base = row * (HEAD / 2) + half * 64 + 2 * lane;
            // SAFETY: base + 1 < (row + 1) * (HEAD/2) <= codes.len().
            let (w0, w1) = unsafe { (*codes.get_unchecked(base), *codes.get_unchecked(base + 1)) };
            [
                half_bits_to_f32(w0 as u16),
                half_bits_to_f32((w0 >> 16) as u16),
                half_bits_to_f32(w1 as u16),
                half_bits_to_f32((w1 >> 16) as u16),
            ]
        }
        TAG_Q8_0 => {
            // SAFETY: row * (HEAD/4) + half * 32 + lane < codes.len() and row * blocks + blk < scales.len().
            let (cw, dbits) = unsafe {
                (
                    *codes.get_unchecked(row * (HEAD / 4) + half * 32 + lane),
                    *scales.get_unchecked(row * blocks + blk),
                )
            };
            q8_word_values(cw, half_bits_to_f32(dbits))
        }
        TAG_HQ4 => {
            // SAFETY: row * (HEAD/8) + blk * 4 + (in_blk >> 1) < codes.len() and row * blocks + blk < scales.len().
            let (cw, dbits) = unsafe {
                (
                    *codes.get_unchecked(row * (HEAD / 8) + blk * 4 + (in_blk >> 1)),
                    *scales.get_unchecked(row * blocks + blk),
                )
            };
            let d = half_bits_to_f32(dbits);
            let nibs = cw >> (16 * (in_blk & 1));
            [
                ((nibs & 0xf) as f32 - 7.5) * d,
                (((nibs >> 4) & 0xf) as f32 - 7.5) * d,
                (((nibs >> 8) & 0xf) as f32 - 7.5) * d,
                (((nibs >> 12) & 0xf) as f32 - 7.5) * d,
            ]
        }
        TAG_HQ4_1 => {
            let sb = row * (blocks * 2) + blk * 2;
            // SAFETY: codes and scales fit HQ4_1 for `(row, blk)`.
            let (cw, dbits, mbits) = unsafe {
                (
                    *codes.get_unchecked(row * (HEAD / 8) + blk * 4 + (in_blk >> 1)),
                    *scales.get_unchecked(sb),
                    *scales.get_unchecked(sb + 1),
                )
            };
            let d = half_bits_to_f32(dbits);
            let m = half_bits_to_f32(mbits);
            let nibs = cw >> (16 * (in_blk & 1));
            [
                f32::mul_add((nibs & 0xf) as f32, d, m),
                f32::mul_add(((nibs >> 4) & 0xf) as f32, d, m),
                f32::mul_add(((nibs >> 8) & 0xf) as f32, d, m),
                f32::mul_add(((nibs >> 12) & 0xf) as f32, d, m),
            ]
        }
        _ => {
            // TAG_HQ3: [lo0, lo1, hi] per block.
            let base = row * (blocks * 3) + blk * 3;
            let lo_idx = in_blk >> 2; // 0 for 0..15, 1 for 16..31
            let lo_shift = 8 * (in_blk & 3);
            let hi_shift = 4 * in_blk;
            // SAFETY: codes and scales fit HQ3 for `(row, blk)`.
            let (lo_w, hi_w, dbits) = unsafe {
                (
                    *codes.get_unchecked(base + lo_idx),
                    *codes.get_unchecked(base + 2),
                    *scales.get_unchecked(row * blocks + blk),
                )
            };
            let d = half_bits_to_f32(dbits);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                cuda_device::thread::__unroll_config::<0>();
                let lo = (lo_w >> (lo_shift + 2 * k)) & 3;
                let hi = ((hi_w >> (hi_shift + k)) & 1) << 2;
                out[k] = ((lo | hi) as f32 - 3.5) * d;
            }
            out
        }
    }
}

/// Dequantize a whole 128-dim row `row` across a 32-lane warp (lane `lane` receives elements
/// `4*lane .. 4*lane + 3`), applying inverse `R_128` 100% in registers when `fmt` is rotated.
///
/// # Safety
/// All 32 lanes of the warp call together on the same `(fmt, row)`. `row` lies within `(codes, scales)`.
#[inline(always)]
pub(crate) unsafe fn dequant_side_128_warp(
    fmt: u32,
    codes: &[u32],
    scales: &[u16],
    row: usize,
    lane: usize,
) -> [f32; 4] {
    // SAFETY: forwarded from this fn's contract.
    let raw = unsafe { dequant_quad_raw::<128>(fmt, codes, scales, row, 0, lane) };
    if fmt != TAG_F16 && fmt != TAG_Q8_0 {
        fwht_128_warp(raw, lane)
    } else {
        raw
    }
}

/// Dequantize a whole 256-dim row `row` across a 32-lane warp (lane `lane` receives
/// `v[0..4] = 4*lane .. +3` and `v[4..8] = 128 + 4*lane .. +3`), applying inverse `R_256` 100% in
/// registers when `fmt` is rotated.
///
/// # Safety
/// All 32 lanes of the warp call together on the same `(fmt, row)`. `row` lies within `(codes, scales)`.
#[inline(always)]
pub(crate) unsafe fn dequant_side_256_warp(
    fmt: u32,
    codes: &[u32],
    scales: &[u16],
    row: usize,
    lane: usize,
) -> [f32; 8] {
    // SAFETY: forwarded from this fn's contract.
    let q0 = unsafe { dequant_quad_raw::<256>(fmt, codes, scales, row, 0, lane) };
    // SAFETY: forwarded from this fn's contract.
    let q1 = unsafe { dequant_quad_raw::<256>(fmt, codes, scales, row, 1, lane) };
    let v = [q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]];
    if fmt != TAG_F16 && fmt != TAG_Q8_0 {
        fwht_256_warp(v, lane)
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use crate::Gpu;
    use crate::flash_gqa::{
        CachePlanes, FlashGqaKernels, GROUP, GqaArgs, GqaListArgs, GqaQ8Args, GqaSelArgs, HEAD,
        HEAD_256, listed_partials_ms_len, listed_partials_v_len_256, partials_ms_len,
        partials_v_len, partials_v_len_256,
    };
    use crate::flash_gqa_prefill::{FlashGqaPrefill, GqaPrefillArgs, GqaPrefillQ8Args, QueryNorm};
    use crate::rope_neox::{
        NeoxArgs, NeoxQ8Args, PartialNeoxArgs, PartialNeoxQ8Args, ROT_256, RopeNeoxKernels,
    };
    use cuda_core::{CudaStream, DeviceBuffer};
    use model::arch::kv_quant::{KvPair, KvSideFmt};

    fn pseudo_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 33) as f32 / (u32::MAX as f32 * 0.5)) - 1.0
            })
            .collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite output");
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn alloc_quant_planes(
        stream: &CudaStream,
        rows: usize,
        head: usize,
        fmt: KvPair,
    ) -> (
        DeviceBuffer<u32>,
        DeviceBuffer<u16>,
        DeviceBuffer<u32>,
        DeviceBuffer<u16>,
    ) {
        let k_w = fmt.k.row_code_words(head).unwrap();
        let k_s = fmt.k.row_scale_u16s(head).unwrap();
        let v_w = fmt.v.row_code_words(head).unwrap();
        let v_s = fmt.v.row_scale_u16s(head).unwrap();
        let alloc_u16 = |n: usize| {
            if n == 0 {
                // SAFETY: zero-length borrowed empty view for F16 side (0 scales).
                unsafe { crate::tensor::borrowed::<u16>(0, 0, stream.context()) }
            } else {
                DeviceBuffer::<u16>::zeroed(stream, n).expect("scales")
            }
        };
        (
            DeviceBuffer::<u32>::zeroed(stream, rows * k_w).expect("kq"),
            alloc_u16(rows * k_s),
            DeviceBuffer::<u32>::zeroed(stream, rows * v_w).expect("vq"),
            alloc_u16(rows * v_s),
        )
    }

    /// End-to-end GPU parity test for Qwen HEAD=128 and HEAD=256 (dense, gated prefill, and QSA
    /// listed sparse decode/prefill) across all 5 quantization formats including mixed `f16/hq4`.
    #[test]
    #[ignore = "needs a CUDA device; run on ws with cargo oxide test"]
    fn hw_kv_quant_gqa_matches_f16_reference() {
        let gpu = Gpu::with_device(0).expect("device 0");
        let stream = gpu.stream();
        let neox = RopeNeoxKernels::load(gpu.context()).expect("neox");
        let flash = FlashGqaKernels::load(gpu.context()).expect("flash");
        let prefill = FlashGqaPrefill::load(gpu.context()).expect("prefill");
        let fault = gpu.unlabelled_sink();

        let cases = [
            (KvPair::F16, 0.999_99),
            (
                KvPair {
                    k: KvSideFmt::Q8_0,
                    v: KvSideFmt::Q8_0,
                },
                0.999_8,
            ),
            (
                KvPair {
                    k: KvSideFmt::F16,
                    v: KvSideFmt::Hq4,
                },
                0.993,
            ),
            (
                KvPair {
                    k: KvSideFmt::Q8_0,
                    v: KvSideFmt::Hq4,
                },
                0.993,
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq4_1,
                    v: KvSideFmt::Hq4_1,
                },
                0.990,
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq4,
                    v: KvSideFmt::Hq4,
                },
                0.985,
            ),
            (
                KvPair {
                    k: KvSideFmt::Hq3,
                    v: KvSideFmt::Hq3,
                },
                0.950,
            ),
        ];

        // ---- 1. HEAD = 128 (Qwen3): append_quant + decode flash_128 + prefill_128 ----
        {
            let (n_kv, n_head, ctx) = (2usize, 16usize, 140usize);
            let scale = 1.0 / (HEAD as f32).sqrt();
            let q_h = pseudo_vec(ctx * n_head * HEAD, 101);
            let k_h = pseudo_vec(ctx * n_kv * HEAD, 202);
            let v_h = pseudo_vec(ctx * n_kv * HEAD, 303);
            let gq_h = vec![1.0f32; HEAD];
            let gk_h = vec![1.0f32; HEAD];
            let table_h: Vec<f32> = (0..ctx)
                .flat_map(|p| {
                    (0..HEAD / 2).flat_map(move |i| {
                        let a = (p as f32) * (10_000.0f32).powf(-((2 * i) as f32) / HEAD as f32);
                        [a.cos(), a.sin()]
                    })
                })
                .collect();
            let pos_h: Vec<u32> = (0..ctx as u32).collect();
            let nkeys_h: Vec<u32> = (1..=ctx as u32).collect();

            let gq = DeviceBuffer::from_host(stream, &gq_h).unwrap();
            let gk = DeviceBuffer::from_host(stream, &gk_h).unwrap();
            let table = DeviceBuffer::from_host(stream, &table_h).unwrap();
            let pos = DeviceBuffer::from_host(stream, &pos_h).unwrap();
            let n_keys = DeviceBuffer::from_host(stream, &nkeys_h).unwrap();
            let v = DeviceBuffer::from_host(stream, &v_h).unwrap();

            // Reference FP16
            let mut q_ref = DeviceBuffer::from_host(stream, &q_h).unwrap();
            let mut k_ref = DeviceBuffer::from_host(stream, &k_h).unwrap();
            let mut ck = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD).unwrap();
            let mut cv = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD).unwrap();
            // SAFETY: positions 0..ctx are distinct.
            unsafe {
                neox.enqueue_head_norm_neox_append(
                    stream,
                    NeoxArgs {
                        q: &mut q_ref,
                        k: &mut k_ref,
                        v: &v,
                        gq: &gq,
                        gk: &gk,
                        table: &table,
                        pos: &pos,
                        eps: 1e-6,
                        n_head,
                        n_kv,
                        ctx,
                        m: ctx,
                        fault,
                        cache_k: &mut ck,
                        cache_v: &mut cv,
                    },
                )
                .unwrap();
            }
            let mut part_v =
                DeviceBuffer::<f32>::zeroed(stream, partials_v_len(ctx, n_head)).unwrap();
            let mut part_ms =
                DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(ctx, n_head)).unwrap();
            let mut y_dec_ref = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD).unwrap();
            let mut y_pre_ref = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD).unwrap();
            flash
                .enqueue_pass::<GROUP>(
                    stream,
                    GqaArgs {
                        q: &q_ref,
                        kc: &ck,
                        vc: &cv,
                        n_keys: &n_keys,
                        scale,
                        n_kv,
                        ctx,
                        m: ctx,
                        part_v: &mut part_v,
                        part_ms: &mut part_ms,
                        fault,
                        y: &mut y_dec_ref,
                    },
                    true,
                )
                .unwrap();
            prefill
                .enqueue(
                    stream,
                    GqaPrefillArgs {
                        q: &q_ref,
                        kc: &ck,
                        vc: &cv,
                        n_keys: &n_keys,
                        scale,
                        n_head,
                        n_kv,
                        ctx,
                        t: ctx,
                        fault,
                        y: &mut y_pre_ref,
                    },
                )
                .unwrap();
            stream.synchronize().unwrap();
            let dec_ref = y_dec_ref.to_host_vec(stream).unwrap();
            let pre_ref = y_pre_ref.to_host_vec(stream).unwrap();

            for (fmt, min_cos) in cases {
                let mut q = DeviceBuffer::from_host(stream, &q_h).unwrap();
                let mut k = DeviceBuffer::from_host(stream, &k_h).unwrap();
                let (mut kq, mut kd, mut vq, mut vd) =
                    alloc_quant_planes(stream, n_kv * ctx, HEAD, fmt);
                // SAFETY: positions 0..ctx are distinct.
                unsafe {
                    neox.enqueue_head_norm_neox_append_quant(
                        stream,
                        NeoxQ8Args {
                            q: &mut q,
                            k: &mut k,
                            v: &v,
                            gq: &gq,
                            gk: &gk,
                            table: &table,
                            pos: &pos,
                            eps: 1e-6,
                            n_head,
                            n_kv,
                            ctx,
                            m: ctx,
                            fault,
                            kq: &mut kq,
                            kd: &mut kd,
                            vq: &mut vq,
                            vd: &mut vd,
                        },
                        fmt,
                    )
                    .unwrap();
                }
                let mut y_dec = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD).unwrap();
                let mut y_pre = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD).unwrap();
                flash
                    .enqueue_pass_quant(
                        stream,
                        GqaQ8Args {
                            q: &q,
                            kq: &kq,
                            kd: &kd,
                            vq: &vq,
                            vd: &vd,
                            n_keys: &n_keys,
                            scale,
                            n_kv,
                            ctx,
                            m: ctx,
                            part_v: &mut part_v,
                            part_ms: &mut part_ms,
                            fault,
                            y: &mut y_dec,
                        },
                        fmt,
                    )
                    .unwrap();
                prefill
                    .enqueue_quant(
                        stream,
                        GqaPrefillQ8Args {
                            q: &q,
                            kq: &kq,
                            kd: &kd,
                            vq: &vq,
                            vd: &vd,
                            n_keys: &n_keys,
                            scale,
                            n_head,
                            n_kv,
                            ctx,
                            t: ctx,
                            fault,
                            y: &mut y_pre,
                        },
                        fmt,
                    )
                    .unwrap();
                stream.synchronize().unwrap();
                assert!(gpu.take_fault().unwrap().is_none(), "h128 {fmt}: fault");
                let c_dec = cosine_sim(&y_dec.to_host_vec(stream).unwrap(), &dec_ref);
                let c_pre = cosine_sim(&y_pre.to_host_vec(stream).unwrap(), &pre_ref);
                eprintln!("[kv_quant_gqa h128] {fmt}: dec_cos={c_dec:.6} pre_cos={c_pre:.6}");
                assert!(c_dec >= min_cos, "h128 dec {fmt}: {c_dec} < {min_cos}");
                assert!(c_pre >= min_cos, "h128 pre {fmt}: {c_pre} < {min_cos}");
            }
        }

        // ---- 2. HEAD = 256 (Qwen3.8/Qwen4): gated p4 prefill + p4 decode + QSA p12 listed ----
        {
            let (n_kv, n_head, ctx, width) = (2usize, 24usize, 140usize, 96usize);
            let scale = 1.0 / (HEAD_256 as f32).sqrt();
            let qg_h = pseudo_vec(ctx * n_head * 2 * HEAD_256, 404);
            let k_h = pseudo_vec(ctx * n_kv * HEAD_256, 505);
            let v_h = pseudo_vec(ctx * n_kv * HEAD_256, 606);
            let gq_h = vec![1.0f32; HEAD_256];
            let gk_h = vec![1.0f32; HEAD_256];
            let table_h: Vec<f32> = (0..ctx)
                .flat_map(|p| {
                    (0..ROT_256 / 2).flat_map(move |i| {
                        let a = (p as f32) * (10_000.0f32).powf(-((2 * i) as f32) / ROT_256 as f32);
                        [a.cos(), a.sin()]
                    })
                })
                .collect();
            let pos_h: Vec<u32> = (0..ctx as u32).collect();
            let nkeys_h: Vec<u32> = (1..=ctx as u32).collect();
            let mut list_h = vec![0u32; ctx * width];
            let mut nsel_h = vec![0u32; ctx];
            for t in 0..ctx {
                let c = (t + 1).min(width);
                nsel_h[t] = c as u32;
                let start = (t + 1) - c;
                for j in 0..c {
                    list_h[t * width + j] = (start + j) as u32;
                }
            }

            let qg = DeviceBuffer::from_host(stream, &qg_h).unwrap();
            let gq = DeviceBuffer::from_host(stream, &gq_h).unwrap();
            let gk = DeviceBuffer::from_host(stream, &gk_h).unwrap();
            let table = DeviceBuffer::from_host(stream, &table_h).unwrap();
            let pos = DeviceBuffer::from_host(stream, &pos_h).unwrap();
            let n_keys = DeviceBuffer::from_host(stream, &nkeys_h).unwrap();
            let list = DeviceBuffer::from_host(stream, &list_h).unwrap();
            let n_sel = DeviceBuffer::from_host(stream, &nsel_h).unwrap();
            let v = DeviceBuffer::from_host(stream, &v_h).unwrap();
            let qnorm = QueryNorm {
                gain: &gq,
                table: &table,
                pos: &pos,
                eps: 1e-6,
            };

            // Reference FP16
            let mut q_ref = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
            let mut k_ref = DeviceBuffer::from_host(stream, &k_h).unwrap();
            let mut ck = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD_256).unwrap();
            let mut cv = DeviceBuffer::<u16>::zeroed(stream, n_kv * ctx * HEAD_256).unwrap();
            // SAFETY: positions 0..ctx are distinct.
            unsafe {
                neox.enqueue_head_norm_neox_append_256(
                    stream,
                    PartialNeoxArgs {
                        qg: &qg,
                        q: &mut q_ref,
                        k: &mut k_ref,
                        v: &v,
                        gq: &gq,
                        gk: &gk,
                        table: &table,
                        pos: &pos,
                        eps: 1e-6,
                        n_head,
                        n_kv,
                        ctx,
                        m: ctx,
                        fault,
                        cache_k: &mut ck,
                        cache_v: &mut cv,
                    },
                )
                .unwrap();
            }
            let mut part_v =
                DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(ctx, n_head)).unwrap();
            let mut part_ms =
                DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(ctx, n_head)).unwrap();
            let mut sel_pv =
                DeviceBuffer::<f32>::zeroed(stream, listed_partials_v_len_256(ctx, n_head, width))
                    .unwrap();
            let mut sel_pm =
                DeviceBuffer::<f32>::zeroed(stream, listed_partials_ms_len(ctx, n_head, width))
                    .unwrap();
            let mut y_p4_ref =
                DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
            let mut y_pg_ref =
                DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
            let mut y_sd_ref =
                DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
            let mut y_sp_ref =
                DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
            flash
                .enqueue_pass_256_p4(
                    stream,
                    GqaArgs {
                        q: &q_ref,
                        kc: &ck,
                        vc: &cv,
                        n_keys: &n_keys,
                        scale,
                        n_kv,
                        ctx,
                        m: ctx,
                        part_v: &mut part_v,
                        part_ms: &mut part_ms,
                        fault,
                        y: &mut y_p4_ref,
                    },
                    n_head,
                    true,
                )
                .unwrap();
            prefill
                .enqueue_256_p4_gated(
                    stream,
                    GqaPrefillArgs {
                        q: &qg,
                        kc: &ck,
                        vc: &cv,
                        n_keys: &n_keys,
                        scale,
                        n_head,
                        n_kv,
                        ctx,
                        t: ctx,
                        fault,
                        y: &mut y_pg_ref,
                    },
                    qnorm,
                )
                .unwrap();
            flash
                .enqueue_pass_256_p12_sel(
                    stream,
                    GqaSelArgs {
                        attn: GqaListArgs {
                            q: &q_ref,
                            kv: CachePlanes::F16 { kc: &ck, vc: &cv },
                            list: &list,
                            n_sel: &n_sel,
                            width,
                            scale,
                            n_kv,
                            ctx,
                            m: ctx,
                            fault,
                            y: &mut y_sd_ref,
                        },
                        part_v: &mut sel_pv,
                        part_ms: &mut sel_pm,
                        gate: Some(&qg),
                    },
                    n_head,
                )
                .unwrap();
            prefill
                .enqueue_256_p12_sel_gated(
                    stream,
                    GqaListArgs {
                        q: &qg,
                        kv: CachePlanes::F16 { kc: &ck, vc: &cv },
                        list: &list,
                        n_sel: &n_sel,
                        width,
                        scale,
                        n_kv,
                        ctx,
                        m: ctx,
                        fault,
                        y: &mut y_sp_ref,
                    },
                    n_head,
                    qnorm,
                )
                .unwrap();
            stream.synchronize().unwrap();
            let p4_ref = y_p4_ref.to_host_vec(stream).unwrap();
            let pg_ref = y_pg_ref.to_host_vec(stream).unwrap();
            let sd_ref = y_sd_ref.to_host_vec(stream).unwrap();
            let sp_ref = y_sp_ref.to_host_vec(stream).unwrap();

            for (fmt, min_cos) in cases {
                let mut q = DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
                let mut k = DeviceBuffer::from_host(stream, &k_h).unwrap();
                let (mut kq, mut kd, mut vq, mut vd) =
                    alloc_quant_planes(stream, n_kv * ctx, HEAD_256, fmt);
                // SAFETY: positions 0..ctx are distinct.
                unsafe {
                    neox.enqueue_head_norm_neox_append_256_quant(
                        stream,
                        PartialNeoxQ8Args {
                            qg: &qg,
                            q: &mut q,
                            k: &mut k,
                            v: &v,
                            gq: &gq,
                            gk: &gk,
                            table: &table,
                            pos: &pos,
                            eps: 1e-6,
                            n_head,
                            n_kv,
                            ctx,
                            m: ctx,
                            fault,
                            kq: &mut kq,
                            kd: &mut kd,
                            vq: &mut vq,
                            vd: &mut vd,
                        },
                        fmt,
                    )
                    .unwrap();
                }
                let mut y_p4 =
                    DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
                let mut y_pg =
                    DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
                let mut y_sd =
                    DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
                let mut y_sp =
                    DeviceBuffer::<f32>::zeroed(stream, ctx * n_head * HEAD_256).unwrap();
                flash
                    .enqueue_pass_256_p4_quant(
                        stream,
                        GqaQ8Args {
                            q: &q,
                            kq: &kq,
                            kd: &kd,
                            vq: &vq,
                            vd: &vd,
                            n_keys: &n_keys,
                            scale,
                            n_kv,
                            ctx,
                            m: ctx,
                            part_v: &mut part_v,
                            part_ms: &mut part_ms,
                            fault,
                            y: &mut y_p4,
                        },
                        n_head,
                        fmt,
                    )
                    .unwrap();
                prefill
                    .enqueue_256_p4_gated_quant(
                        stream,
                        GqaPrefillQ8Args {
                            q: &qg,
                            kq: &kq,
                            kd: &kd,
                            vq: &vq,
                            vd: &vd,
                            n_keys: &n_keys,
                            scale,
                            n_head,
                            n_kv,
                            ctx,
                            t: ctx,
                            fault,
                            y: &mut y_pg,
                        },
                        qnorm,
                        fmt,
                    )
                    .unwrap();
                let planes = CachePlanes::Quant {
                    fmt,
                    kq: &kq,
                    kd: &kd,
                    vq: &vq,
                    vd: &vd,
                };
                flash
                    .enqueue_pass_256_p12_sel(
                        stream,
                        GqaSelArgs {
                            attn: GqaListArgs {
                                q: &q,
                                kv: planes,
                                list: &list,
                                n_sel: &n_sel,
                                width,
                                scale,
                                n_kv,
                                ctx,
                                m: ctx,
                                fault,
                                y: &mut y_sd,
                            },
                            part_v: &mut sel_pv,
                            part_ms: &mut sel_pm,
                            gate: Some(&qg),
                        },
                        n_head,
                    )
                    .unwrap();
                prefill
                    .enqueue_256_p12_sel_gated(
                        stream,
                        GqaListArgs {
                            q: &qg,
                            kv: planes,
                            list: &list,
                            n_sel: &n_sel,
                            width,
                            scale,
                            n_kv,
                            ctx,
                            m: ctx,
                            fault,
                            y: &mut y_sp,
                        },
                        n_head,
                        qnorm,
                    )
                    .unwrap();
                stream.synchronize().unwrap();
                assert!(gpu.take_fault().unwrap().is_none(), "h256 {fmt}: fault");
                let c_p4 = cosine_sim(&y_p4.to_host_vec(stream).unwrap(), &p4_ref);
                let c_pg = cosine_sim(&y_pg.to_host_vec(stream).unwrap(), &pg_ref);
                let c_sd = cosine_sim(&y_sd.to_host_vec(stream).unwrap(), &sd_ref);
                let c_sp = cosine_sim(&y_sp.to_host_vec(stream).unwrap(), &sp_ref);
                eprintln!(
                    "[kv_quant_gqa h256] {fmt}: p4_dec={c_p4:.6} p4_gated_pre={c_pg:.6} \
                     sel_dec={c_sd:.6} sel_gated_pre={c_sp:.6}"
                );
                assert!(c_p4 >= min_cos, "h256 p4_dec {fmt}: {c_p4} < {min_cos}");
                assert!(c_pg >= min_cos, "h256 p4_pre {fmt}: {c_pg} < {min_cos}");
                assert!(c_sd >= min_cos, "h256 sel_dec {fmt}: {c_sd} < {min_cos}");
                assert!(c_sp >= min_cos, "h256 sel_pre {fmt}: {c_sp} < {min_cos}");
            }
        }
    }
}
