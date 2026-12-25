//! Shared device quantization & in-register warp FWHT-512 helpers for 512-dim MLA latent caches
//! (DeepSeek V4.1 compressed rows via [`crate::compress`] and GLM-5.3-Flash latent rows via
//! [`crate::latent`], both read by [`crate::hca`]; a roped MLA's rows via [`crate::fused`], read by
//! [`crate::flash`]'s selected pass).
//!
//! Every quantized format packs one 512-value latent row (`16` blocks of `32` values) into a
//! single contiguous `[codes | scales]` slice of `u16` elements (`DeviceTensor<u16>` /
//! `RoomTensor<u16>`), so virtual paging, host spill, prefix sharing, and `--cache-ram` snapshots
//! work unchanged on the row stride:
//!
//! | Format | Codes (`u16`) | Scales (`u16`) | Row width (`u16`) | Row bytes | Compression |
//! |--------|---------------|----------------|-------------------|-----------|-------------|
//! | `f16`  | 512           | 0              | 512               | 1024 B    | 1.00x       |
//! | `q8_0` | 256 (16/blk)  | 16 (1/blk)     | 272               | 544 B     | 1.88x       |
//! | `hq4_1`| 128 (8/blk)   | 32 (2/blk)     | 160               | 320 B     | 3.20x       |
//! | `hq4`  | 128 (8/blk)   | 16 (1/blk)     | 144               | 288 B     | 3.56x       |
//! | `hq3`  | 96 (6/blk)    | 16 (1/blk)     | 112               | 224 B     | 4.57x       |
//!
//! A cache may keep values of another form ahead of each packed latent (GLM-5.4's 64 f16 rope
//! values): the writer and the reader take their count as `BESIDE`, and a row is that many `u16`
//! wider.
//!
//! On append (`write_latent_row_128t_from_smem`), 128 threads (`4` warps) apply the self-inverse
//! randomized Walsh-Hadamard transform `R_512 = D · H_512 · D` when `fmt` is rotated, then each
//! warp quantizes 4 blocks of 32 directly into the packed row.
//!
//! On attend (`stage_quant_row_warp`), a 32-lane warp inside [`crate::hca`]'s Tensor Core
//! `mma_segment_walk!` dequantizes 16 elements per lane straight into the exact element order
//! `idx = (i << 6) | (lane << 1) | p` (`ww = lane + 32*i`), runs all 9 stages of `R_512` 100%
//! in registers (4 local butterflies + 5 `warp::shuffle_xor_f32` stages — zero shared memory,
//! zero barriers!), and returns `[u32; 8]` f16 pairs ready for `kt`.

use crate::fault::{FaultSink, FaultSite};
use crate::flash::{f16_finite, f32_to_f16_bits, f32x2_to_f16x2_bits, half_bits_to_f32};
use cuda_device::{DisjointSlice, thread, warp};
use model::arch::kv_quant::{KvSideFmt, RADEMACHER_SIGN_BITS_512};

/// Width of an MLA latent row (`16` blocks of `32`).
pub const LATENT: usize = 512;

const INV_SQRT_512: f32 = 0.044_194_174;
const F16_MAX: f32 = 65_504.0;

pub(crate) const TAG_F16: u32 = KvSideFmt::F16.tag();
pub(crate) const TAG_Q8_0: u32 = KvSideFmt::Q8_0.tag();
pub(crate) const TAG_HQ4: u32 = KvSideFmt::Hq4.tag();
pub(crate) const TAG_HQ4_1: u32 = KvSideFmt::Hq4_1.tag();

const Q8_ROW_U16S: usize = 272;
const HQ4_ROW_U16S: usize = 144;
const HQ4_1_ROW_U16S: usize = 160;
const HQ3_ROW_U16S: usize = 112;

const _: () = assert!(
    KvSideFmt::Q8_0.packed_row_u16s(LATENT).unwrap() == Q8_ROW_U16S
        && KvSideFmt::Hq4.packed_row_u16s(LATENT).unwrap() == HQ4_ROW_U16S
        && KvSideFmt::Hq4_1.packed_row_u16s(LATENT).unwrap() == HQ4_1_ROW_U16S
        && KvSideFmt::Hq3.packed_row_u16s(LATENT).unwrap() == HQ3_ROW_U16S
);

/// ggml magic-number round to nearest integer.
#[inline(always)]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    ((f32::to_bits(val) & 0x007f_ffff) as i32) - 0x0040_0000
}

/// Deterministic balanced 512-bit Rademacher sign flip at coordinate `idx` (`0..512`).
#[inline(always)]
fn rademacher_flip_512(x: f32, idx: usize) -> f32 {
    let word = match idx >> 5 {
        0 => RADEMACHER_SIGN_BITS_512[0],
        1 => RADEMACHER_SIGN_BITS_512[1],
        2 => RADEMACHER_SIGN_BITS_512[2],
        3 => RADEMACHER_SIGN_BITS_512[3],
        4 => RADEMACHER_SIGN_BITS_512[4],
        5 => RADEMACHER_SIGN_BITS_512[5],
        6 => RADEMACHER_SIGN_BITS_512[6],
        7 => RADEMACHER_SIGN_BITS_512[7],
        8 => RADEMACHER_SIGN_BITS_512[8],
        9 => RADEMACHER_SIGN_BITS_512[9],
        10 => RADEMACHER_SIGN_BITS_512[10],
        11 => RADEMACHER_SIGN_BITS_512[11],
        12 => RADEMACHER_SIGN_BITS_512[12],
        13 => RADEMACHER_SIGN_BITS_512[13],
        14 => RADEMACHER_SIGN_BITS_512[14],
        _ => RADEMACHER_SIGN_BITS_512[15],
    };
    let bit = (word >> (idx & 31)) & 1;
    f32::from_bits(x.to_bits() ^ (bit << 31))
}

/// Quantize one 32-value block (`blk` in `0..16`) of row `row` in format `fmt` (`!= TAG_F16`)
/// across all 32 warp lanes and write it directly into the packed `[codes | scales]` `u16` row,
/// which lies behind the row's `BESIDE` values of another form (0: the row is the latent alone).
///
/// # Safety
/// All 32 lanes call together on the same `(fmt, row, blk)`. `cache` holds at least
/// `(row + 1) * (BESIDE + packed_row_u16s(512))` elements, and no other warp writes `(row, blk)`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device helper: flat arguments avoid register spills (rust-quality R8)"
)]
unsafe fn write_packed_block_warp<const BESIDE: usize>(
    fmt: u32,
    x: f32,
    blk: usize,
    row: usize,
    lane: usize,
    cache: &mut DisjointSlice<u16>,
    fault: FaultSink,
) {
    match fmt {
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
            let byte = if bad {
                0u32
            } else {
                (nearest_int(x * id).clamp(-128, 127) as u32) & 0xff
            };
            let peer = warp::shuffle_xor(byte, 1);
            let base = row * (Q8_ROW_U16S + BESIDE) + BESIDE;
            // SAFETY: base + blk * 16 + lane / 2 < base + 256 and base + 256 + blk < base + 272.
            unsafe {
                if (lane & 1) == 0 {
                    let word = (byte | (peer << 8)) as u16;
                    *cache.get_unchecked_mut(base + blk * 16 + (lane >> 1)) = word;
                }
                if lane == 0 {
                    *cache.get_unchecked_mut(base + 256 + blk) = f32_to_f16_bits(dv);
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
            let shifted = nib << (4 * (lane & 3));
            let mut word = shifted | warp::shuffle_xor(shifted, 1);
            word |= warp::shuffle_xor(word, 2);
            let base = row * (HQ4_ROW_U16S + BESIDE) + BESIDE;
            // SAFETY: base + blk * 8 + lane / 4 < base + 128 and base + 128 + blk < base + 144.
            unsafe {
                if (lane & 3) == 0 {
                    *cache.get_unchecked_mut(base + blk * 8 + (lane >> 2)) = word as u16;
                }
                if lane == 0 {
                    *cache.get_unchecked_mut(base + 128 + blk) = dbits;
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
            let shifted = nib << (4 * (lane & 3));
            let mut word = shifted | warp::shuffle_xor(shifted, 1);
            word |= warp::shuffle_xor(word, 2);
            let base = row * (HQ4_1_ROW_U16S + BESIDE) + BESIDE;
            // SAFETY: base + blk * 8 + lane / 4 < base + 128 and base + 128 + 2*blk + 1 < base + 160.
            unsafe {
                if (lane & 3) == 0 {
                    *cache.get_unchecked_mut(base + blk * 8 + (lane >> 2)) = word as u16;
                }
                if lane == 0 {
                    let sb = base + 128 + blk * 2;
                    *cache.get_unchecked_mut(sb) = dv_bits;
                    *cache.get_unchecked_mut(sb + 1) = if bad {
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
            // TAG_HQ3: 3-bit symmetric uniform per 32-value block, packed as 6 u16s:
            // [lo0_lo, lo0_hi, lo1_lo, lo1_hi, hi_lo, hi_hi] + 1 u16 scale.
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
            let lo2 = (code & 3) << (2 * (lane & 7));
            let mut lo_w = lo2 | warp::shuffle_xor(lo2, 1);
            lo_w |= warp::shuffle_xor(lo_w, 2);
            lo_w |= warp::shuffle_xor(lo_w, 4);
            let hi_word = warp::ballot((code & 4) != 0);
            let base = row * (HQ3_ROW_U16S + BESIDE) + BESIDE;
            // SAFETY: base + blk * 6 + 5 < base + 96 and base + 96 + blk < base + 112.
            unsafe {
                if (lane & 7) == 0 {
                    *cache.get_unchecked_mut(base + blk * 6 + (lane >> 3)) = lo_w as u16;
                }
                if lane == 0 {
                    *cache.get_unchecked_mut(base + blk * 6 + 4) = hi_word as u16;
                    *cache.get_unchecked_mut(base + blk * 6 + 5) = (hi_word >> 16) as u16;
                    *cache.get_unchecked_mut(base + 96 + blk) = dbits;
                }
            }
            if bad && lane == 0 {
                fault.raise(FaultSite::KvQuant);
            }
        }
    }
}

/// Apply optional randomized FWHT-512 (`R_512 = D · H_512 · D`) to the 512 f32 values already
/// staged in `smem[0..512]`, then quantize and write them as packed row `row` in `cache`, behind
/// the row's `BESIDE` values of another form.
///
/// # Safety
/// All 128 threads (`tid = 0..128`) of the block call together after publishing `smem[0..512]`
/// with a `sync_threads()` barrier. `cache` holds at least `(row + 1) * (BESIDE +
/// packed_row_u16s(512))` elements and no other block writes `row`.
#[inline(always)]
pub(crate) unsafe fn write_latent_row_128t_from_smem<const BESIDE: usize>(
    fmt: u32,
    tid: usize,
    row: usize,
    cache: &mut DisjointSlice<u16>,
    smem: *mut f32,
    fault: FaultSink,
) {
    if fmt == TAG_F16 {
        let base = row * (LATENT + BESIDE) + BESIDE + 4 * tid;
        let mut ok = true;
        let mut k = 0usize;
        while k < 4 {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: 4*tid + k < 512, published in smem by caller's barrier.
            let x = unsafe { *smem.add(4 * tid + k) };
            let h = f32_to_f16_bits(x);
            ok &= f16_finite(h);
            // SAFETY: base + k < (row + 1) * 512 <= cache.len().
            unsafe { *cache.get_unchecked_mut(base + k) = h };
            k += 1;
        }
        if !ok {
            fault.raise(FaultSite::CacheValue);
        }
        return;
    }

    let wid = tid >> 5;
    let lane = tid & 31;

    if fmt != TAG_Q8_0 {
        // Self-inverse randomized FWHT-512: R_512(x) = D · H_512 · D · x.
        // Thread `tid` loads contiguous 4 values `4*tid .. 4*tid + 3`.
        let mut v = [0.0f32; 4];
        let mut k = 0usize;
        while k < 4 {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: 4*tid + k < 512, published in smem by caller's barrier.
            let raw = unsafe { *smem.add(4 * tid + k) };
            v[k] = rademacher_flip_512(raw, 4 * tid + k);
            k += 1;
        }
        // Stages 0 & 1 (strides 1 and 2): local 4-point Hadamard butterfly.
        let s0 = v[0] + v[1];
        let s1 = v[0] - v[1];
        let s2 = v[2] + v[3];
        let s3 = v[2] - v[3];
        v = [s0 + s2, s1 + s3, s0 - s2, s1 - s3];

        // Stages 2..6 (strides 4, 8, 16, 32, 64): pure warp shuffles inside each 32-lane warp.
        let mut mask = 1u32;
        while mask <= 16 {
            let hi = (lane & (mask as usize)) != 0;
            let mut j = 0usize;
            while j < 4 {
                cuda_device::thread::__unroll_config::<0>();
                let p = warp::shuffle_xor_f32(v[j], mask);
                v[j] = if hi { p - v[j] } else { v[j] + p };
                j += 1;
            }
            mask <<= 1;
        }

        // Publish warp-local 128-point transforms into smem for cross-warp stages 7 & 8.
        thread::sync_threads();
        let mut j = 0usize;
        while j < 4 {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: 4*tid + j < 512.
            unsafe { *smem.add(4 * tid + j) = v[j] };
            j += 1;
        }
        thread::sync_threads();

        // Stages 7 & 8 (strides 128 and 256) across the 4 warps + normalize + post-Rademacher.
        let mut out = [0.0f32; 4];
        let mut j = 0usize;
        while j < 4 {
            cuda_device::thread::__unroll_config::<0>();
            let off = 4 * lane + j;
            // SAFETY: off < 128, so off + {0, 128, 256, 384} < 512.
            let (a0, a1, a2, a3) = unsafe {
                (
                    *smem.add(off),
                    *smem.add(off + 128),
                    *smem.add(off + 256),
                    *smem.add(off + 384),
                )
            };
            let b0 = a0 + a1;
            let b1 = a0 - a1;
            let b2 = a2 + a3;
            let b3 = a2 - a3;
            let combined = match wid {
                0 => b0 + b2,
                1 => b1 + b3,
                2 => b0 - b2,
                _ => b1 - b3,
            };
            out[j] = rademacher_flip_512(combined * INV_SQRT_512, 4 * tid + j);
            j += 1;
        }
        thread::sync_threads();
        let mut j = 0usize;
        while j < 4 {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: 4*tid + j < 512.
            unsafe { *smem.add(4 * tid + j) = out[j] };
            j += 1;
        }
        thread::sync_threads();
    }

    // Each of the 4 warps quantizes its 4 contiguous 32-value blocks into the packed row.
    let mut b = 0usize;
    while b < 4 {
        let blk = wid * 4 + b;
        // SAFETY: blk * 32 + lane < 512, published before this loop.
        let x = unsafe { *smem.add(blk * 32 + lane) };
        // SAFETY: all 32 lanes call together; blocks are disjoint across the 4 warps.
        unsafe { write_packed_block_warp::<BESIDE>(fmt, x, blk, row, lane, cache, fault) };
        b += 1;
    }
}

/// Dequantize one packed 512-dim quantized row `src_row` from `comp` across a 32-lane warp,
/// apply the 9-stage in-register warp inverse `R_512` (zero shared memory, zero barriers!) when
/// `fmt` is rotated, and return `[u32; 8]` containing the 16 f16 values for `lane` in the exact
/// `ww = lane + 32 * i` (`idx = 64*i + 2*lane + {0, 1}`) order `mma_segment_walk!` writes to `kt`.
/// The packed latent lies behind the row's `BESIDE` values of another form, which are not read here.
///
/// # Safety
/// All 32 lanes of the warp call together with the same `fmt` (`!= TAG_F16`). When `live` is
/// true, `src_row` lies inside `comp` (`(src_row + 1) * (BESIDE + packed_row_u16s(512)) <=
/// comp.len()`).
/// When `live` is false, `comp` is not read and `[0u32; 8]` is returned (all 32 lanes still
/// participate in warp shuffles cleanly because `live` is warp-uniform per row!).
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn stage_quant_row_warp<const BESIDE: usize>(
    fmt: u32,
    comp: &[u16],
    src_row: usize,
    live: bool,
    lane: usize,
) -> [u32; 8] {
    if !live {
        return [0u32; 8]; // warp-uniform: `live` is identical across all 32 lanes of the row
    }
    let mut v = [0.0f32; 16];
    let hi_blk = lane >> 4; // 0 for lanes 0..16, 1 for lanes 16..32
    let in_blk = lane & 15; // 0..16, pair (2*in_blk, 2*in_blk + 1)

    match fmt {
        TAG_Q8_0 => {
            let base = src_row * (Q8_ROW_U16S + BESIDE) + BESIDE;
            for i in 0..8 {
                cuda_device::thread::__unroll_config::<0>();
                let blk = 2 * i + hi_blk;
                // SAFETY: base + 32*i + lane < base + 256 and base + 256 + blk < base + 272.
                let (word, d_bits) = unsafe {
                    (
                        *comp.get_unchecked(base + 32 * i + lane),
                        *comp.get_unchecked(base + 256 + blk),
                    )
                };
                let d = half_bits_to_f32(d_bits);
                v[2 * i] = (word as u8 as i8 as f32) * d;
                v[2 * i + 1] = ((word >> 8) as u8 as i8 as f32) * d;
            }
        }
        TAG_HQ4 => {
            let base = src_row * (HQ4_ROW_U16S + BESIDE) + BESIDE;
            let shift = (lane & 1) * 8;
            for i in 0..8 {
                cuda_device::thread::__unroll_config::<0>();
                let blk = 2 * i + hi_blk;
                // SAFETY: base + 16*i + lane/2 < base + 128 and base + 128 + blk < base + 144.
                let (word, d_bits) = unsafe {
                    (
                        *comp.get_unchecked(base + 16 * i + (lane >> 1)),
                        *comp.get_unchecked(base + 128 + blk),
                    )
                };
                let d = half_bits_to_f32(d_bits);
                let byte = (word >> shift) as u8;
                let n0 = f32::from(byte & 0x0f) - 7.5;
                let n1 = f32::from(byte >> 4) - 7.5;
                v[2 * i] = n0 * d;
                v[2 * i + 1] = n1 * d;
            }
        }
        TAG_HQ4_1 => {
            let base = src_row * (HQ4_1_ROW_U16S + BESIDE) + BESIDE;
            let shift = (lane & 1) * 8;
            for i in 0..8 {
                cuda_device::thread::__unroll_config::<0>();
                let blk = 2 * i + hi_blk;
                // SAFETY: base + 16*i + lane/2 < base + 128 and base + 128 + 2*blk + 1 < base + 160.
                let (word, d_bits, m_bits) = unsafe {
                    (
                        *comp.get_unchecked(base + 16 * i + (lane >> 1)),
                        *comp.get_unchecked(base + 128 + 2 * blk),
                        *comp.get_unchecked(base + 128 + 2 * blk + 1),
                    )
                };
                let d = half_bits_to_f32(d_bits);
                let m = half_bits_to_f32(m_bits);
                let byte = (word >> shift) as u8;
                v[2 * i] = f32::mul_add(f32::from(byte & 0x0f), d, m);
                v[2 * i + 1] = f32::mul_add(f32::from(byte >> 4), d, m);
            }
        }
        _ => {
            // TAG_HQ3: 6 u16s per block ([lo0_lo, lo0_hi, lo1_lo, lo1_hi, hi_lo, hi_hi]) + 1 scale.
            let base = src_row * (HQ3_ROW_U16S + BESIDE) + BESIDE;
            let e = 2 * in_blk; // 0, 2, ..., 30
            let lo_idx = e >> 3; // 0..4
            let lo_shift = 2 * (e & 7); // 0, 4, 8, 12
            let hi_idx = 4 + (e >> 4); // 4 or 5
            let hi_shift = e & 15; // 0, 2, ..., 14
            for i in 0..8 {
                cuda_device::thread::__unroll_config::<0>();
                let blk = 2 * i + hi_blk;
                // SAFETY: blk * 6 + 5 < 96 and 96 + blk < 112.
                let (lo_u16, hi_u16, d_bits) = unsafe {
                    (
                        *comp.get_unchecked(base + blk * 6 + lo_idx),
                        *comp.get_unchecked(base + blk * 6 + hi_idx),
                        *comp.get_unchecked(base + 96 + blk),
                    )
                };
                let d = half_bits_to_f32(d_bits);
                let c0 = ((lo_u16 >> lo_shift) & 3) | (((hi_u16 >> hi_shift) & 1) << 2);
                let c1 = ((lo_u16 >> (lo_shift + 2)) & 3) | (((hi_u16 >> (hi_shift + 1)) & 1) << 2);
                v[2 * i] = (f32::from(c0) - 3.5) * d;
                v[2 * i + 1] = (f32::from(c1) - 3.5) * d;
            }
        }
    }

    if fmt != TAG_Q8_0 {
        // 9-stage self-inverse randomized FWHT-512 100% in registers!
        // Coordinate index for v[2*i + p] is idx = (i << 6) | (lane << 1) | p.
        for i in 0..8 {
            cuda_device::thread::__unroll_config::<0>();
            let idx0 = (i << 6) | (lane << 1);
            let a = rademacher_flip_512(v[2 * i], idx0);
            let b = rademacher_flip_512(v[2 * i + 1], idx0 + 1);
            // Stage 0 (stride 1, bit 0): local pair butterfly.
            v[2 * i] = a + b;
            v[2 * i + 1] = a - b;
        }
        // Stages 1..5 (strides 2, 4, 8, 16, 32 — bits 1..5): 5 warp xor shuffles.
        let mut mask = 1u32;
        while mask <= 16 {
            let hi = (lane & (mask as usize)) != 0;
            for k in 0..16 {
                cuda_device::thread::__unroll_config::<0>();
                let p = warp::shuffle_xor_f32(v[k], mask);
                v[k] = if hi { p - v[k] } else { v[k] + p };
            }
            mask <<= 1;
        }
        // Stage 6 (stride 64, bit 6 — i ^ 1).
        for p in 0..2 {
            cuda_device::thread::__unroll_config::<0>();
            for g in 0..4 {
                cuda_device::thread::__unroll_config::<0>();
                let a = 2 * (2 * g) + p;
                let b = 2 * (2 * g + 1) + p;
                let (u, w) = (v[a], v[b]);
                v[a] = u + w;
                v[b] = u - w;
            }
        }
        // Stage 7 (stride 128, bit 7 — i ^ 2).
        for p in 0..2 {
            cuda_device::thread::__unroll_config::<0>();
            for g in 0..2 {
                cuda_device::thread::__unroll_config::<0>();
                for o in 0..2 {
                    cuda_device::thread::__unroll_config::<0>();
                    let a = 2 * (4 * g + o) + p;
                    let b = 2 * (4 * g + o + 2) + p;
                    let (u, w) = (v[a], v[b]);
                    v[a] = u + w;
                    v[b] = u - w;
                }
            }
        }
        // Stage 8 (stride 256, bit 8 — i ^ 4) + normalize + trailing Rademacher signs.
        for p in 0..2 {
            cuda_device::thread::__unroll_config::<0>();
            for o in 0..4 {
                cuda_device::thread::__unroll_config::<0>();
                let a = 2 * o + p;
                let b = 2 * (o + 4) + p;
                let (u, w) = (v[a], v[b]);
                let idx_a = (o << 6) | (lane << 1) | p;
                let idx_b = ((o + 4) << 6) | (lane << 1) | p;
                v[a] = rademacher_flip_512((u + w) * INV_SQRT_512, idx_a);
                v[b] = rademacher_flip_512((u - w) * INV_SQRT_512, idx_b);
            }
        }
    }

    let mut out = [0u32; 8];
    for i in 0..8 {
        cuda_device::thread::__unroll_config::<0>();
        out[i] = f32x2_to_f16x2_bits(v[2 * i], v[2 * i + 1]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceTensor;
    use crate::Gpu;
    use crate::flash::{
        FlashGeom, FlashMergeSelArgs, FlashSelArgs, partials_ms_len, partials_v_len,
    };
    use crate::fused::FusedKernels;
    use crate::hca::{self, AttnArgs, AttnKernels, SelectedRows};
    use crate::latent::{LatentAppendArgs, LatentKernels, Rows};
    use crate::test_gguf::Rng;
    use cuda_core::DeviceBuffer;
    use model::arch::kv_quant::unpack_latent_512_host;

    fn cos_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    /// Real-GPU parity test of `latent_rms_append_quant` + `hca::ds41_attn_seg_quant` /
    /// `ds41_attn_seg_sel_quant` against lossless FP16 across all 5 formats (`f16`, `q8_0`,
    /// `hq4_1`, `hq4`, `hq3`) with strong channel outliers (15×).
    #[test]
    #[ignore = "needs a CUDA card; run with -- --ignored --nocapture"]
    fn hw_kv_quant_mla512_matches_f16_reference() {
        let gpu = Gpu::with_device(0).expect("device 0");
        let ctx = gpu.context();
        let stream = gpu.stream();
        let lat_k = LatentKernels::load(ctx).expect("latent kernels");
        let attn_k = AttnKernels::load(ctx).expect("hca kernels");
        let fault = gpu.unlabelled_sink();

        let n_keys = 128usize;
        let heads = 16usize;
        let scale = 1.0f32 / (128.0f32).sqrt();

        // Deterministic pseudo-random inputs with strong channel outliers (mimicking MLA latents).
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        };
        let mut x_host = vec![0.0f32; n_keys * LATENT];
        for t in 0..n_keys {
            for d in 0..LATENT {
                let outlier = if d == 19 || d == 277 { 15.0 } else { 1.0 };
                x_host[t * LATENT + d] = next_f32() * outlier;
            }
        }
        let gain_host: Vec<f32> = (0..LATENT)
            .map(|d| 0.8 + 0.4 * ((d % 7) as f32 / 6.0))
            .collect();
        let q_host: Vec<f32> = (0..heads * LATENT).map(|_| next_f32()).collect();
        let pos_host: Vec<u32> = (0..n_keys as u32).collect();
        let sel_host: Vec<u32> = (0..n_keys as u32).rev().collect();
        let sinks_host = vec![f32::NEG_INFINITY; heads];
        let vis_host = vec![0u32, n_keys as u32];

        let x_dev = DeviceBuffer::from_host(stream, &x_host).unwrap();
        let gain_dev = DeviceBuffer::from_host(stream, &gain_host).unwrap();
        let q_dev = DeviceBuffer::from_host(stream, &q_host).unwrap();
        let pos_dev = DeviceBuffer::from_host(stream, &pos_host).unwrap();
        let sel_dev = DeviceBuffer::from_host(stream, &sel_host).unwrap();
        let sinks_dev = DeviceBuffer::from_host(stream, &sinks_host).unwrap();
        let vis_dev = DeviceBuffer::from_host(stream, &vis_host).unwrap();

        let run_one = |fmt: KvSideFmt, use_sel: bool| -> Vec<f32> {
            let cols = fmt.packed_row_u16s(LATENT).unwrap();
            let mut cache = DeviceTensor::<u16>::zeroed(stream, n_keys, cols).unwrap();
            lat_k
                .enqueue_latent_append_fmt(
                    stream,
                    LatentAppendArgs {
                        rows: Rows {
                            x: &x_dev,
                            stride: LATENT,
                            m: n_keys,
                        },
                        off: 0,
                        gain: &gain_dev,
                        pos: &pos_dev,
                        eps: 1e-6,
                        fault,
                        cache: &mut cache,
                    },
                    fmt,
                )
                .unwrap();

            let segs = hca::segments(0, n_keys);
            let mut part_v =
                DeviceBuffer::zeroed(stream, hca::partials_v_len(heads, segs)).unwrap();
            let mut part_ms =
                DeviceBuffer::zeroed(stream, hca::partials_ms_len(heads, segs)).unwrap();
            let mut y = DeviceBuffer::zeroed(stream, heads * LATENT).unwrap();
            // SAFETY: 0-row window view on live allocation `cache`, released before `cache` drops.
            let win =
                unsafe { DeviceTensor::<u16>::window(cache.buf().cu_deviceptr(), 0, LATENT, ctx) };
            let r = attn_k.enqueue_fmt(
                stream,
                AttnArgs {
                    q: &q_dev,
                    window: &win,
                    compressed: Some(&cache),
                    selected: use_sel.then_some(SelectedRows {
                        rows: &sel_dev,
                        stride: n_keys,
                    }),
                    vis: &vis_dev,
                    sinks: &sinks_dev,
                    scale,
                    tokens: 1,
                    heads,
                    part_v: &mut part_v,
                    part_ms: &mut part_ms,
                    y: &mut y,
                    fault,
                },
                fmt,
            );
            DeviceTensor::release(win);
            r.unwrap();
            stream.synchronize().unwrap();
            assert_eq!(gpu.take_fault().unwrap(), None, "device fault on {fmt}");
            y.to_host_vec(stream).unwrap()
        };

        for use_sel in [false, true] {
            let ref_y = run_one(KvSideFmt::F16, use_sel);
            for (fmt, min_cos) in [
                (KvSideFmt::Q8_0, 0.999_9),
                (KvSideFmt::Hq4_1, 0.998),
                (KvSideFmt::Hq4, 0.998),
                (KvSideFmt::Hq3, 0.992),
            ] {
                let got = run_one(fmt, use_sel);
                let c = cos_sim(&ref_y, &got);
                eprintln!("mla512 sel={use_sel} fmt={fmt:<5}: cos={c:.6} (min={min_cos})");
                assert!(
                    c >= min_cos,
                    "mla512 sel={use_sel} {fmt}: cos={c} < {min_cos}"
                );
            }
        }
    }
    /// The roped latent row's rope values, and its row in f32 and f16.
    const ROPE: usize = 64;
    const ROPED: usize = ROPE + LATENT;

    /// The `n` positions of a store of `n` rows, out of order (`n` no multiple of 7).
    fn scattered(n: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 7 + 3) % n) as u32).collect()
    }

    /// `rows` rows of the key path into a store of `rows` rows in `fmt`: the store's values and the
    /// f32 row it was stored from.
    struct Stored {
        cache: DeviceTensor<u16>,
        kvr: Vec<f32>,
    }

    fn store(gpu: &Gpu, fused: &FusedKernels, rows: usize, fmt: KvSideFmt) -> Stored {
        let stream = gpu.stream();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut next = |scale: f32| (rng.below(20_001) as f32 / 10_000.0 - 1.0) * scale;
        let kv_a: Vec<f32> = (0..rows * ROPED)
            .map(|i| {
                next(if matches!(i % ROPED, 19 | 277) {
                    15.0
                } else {
                    1.0
                })
            })
            .collect();
        let cs: Vec<f32> = (0..rows * ROPE / 2)
            .flat_map(|i| {
                let a = i as f32 * 0.37;
                [a.cos(), a.sin()]
            })
            .collect();
        let gain: Vec<f32> = (0..LATENT).map(|d| 0.8 + (d % 7) as f32 * 0.05).collect();
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v).expect("an upload");
        let pos = DeviceBuffer::from_host(stream, &scattered(rows)).expect("the positions");
        let mut kv_s = DeviceBuffer::zeroed(stream, rows * ROPED).expect("kv_s");
        let mut kvr = DeviceBuffer::zeroed(stream, rows * ROPED).expect("kvr");
        let cols = ROPE + fmt.packed_row_u16s(LATENT).expect("whole blocks");
        let mut cache = DeviceTensor::<u16>::zeroed(stream, rows, cols).expect("the store");
        fused
            .enqueue_kv_norm_rope_append_fmt(
                stream,
                &up(&kv_a),
                &up(&gain),
                &up(&cs),
                &pos,
                1e-6,
                LATENT,
                ROPE,
                rows,
                &mut kv_s,
                &mut kvr,
                &mut cache,
                gpu.unlabelled_sink(),
                fmt,
            )
            .expect("the key path");
        stream.synchronize().expect("the store's end");
        assert_eq!(gpu.take_fault().expect("a readable word"), None, "{fmt}");
        Stored {
            cache,
            kvr: kvr.to_host_vec(stream).expect("kvr"),
        }
    }

    /// The selected attention of `tokens` tokens over `cache`, each over a list of its own.
    fn attend(gpu: &Gpu, cache: &DeviceTensor<u16>, fmt: KvSideFmt) -> Vec<f32> {
        const TOKENS: usize = 3;
        const HEADS: usize = 16;
        let (stream, rows) = (gpu.stream(), cache.rows());
        let mut rng = Rng(0x51ab_u64 | 1);
        let q: Vec<f32> = (0..TOKENS * HEADS * ROPED)
            .map(|_| rng.below(20_001) as f32 / 10_000.0 - 1.0)
            .collect();
        // Token `t` picks every `t + 1`-th row, last row first: counts on, off and across a tile.
        let mut list = vec![u32::MAX; TOKENS * rows];
        let mut counts = Vec::new();
        for t in 0..TOKENS {
            let picks: Vec<u32> = (0..rows as u32).rev().step_by(t + 1).collect();
            list[t * rows..t * rows + picks.len()].copy_from_slice(&picks);
            counts.push(picks.len() as u32);
        }
        let q = DeviceBuffer::from_host(stream, &q).expect("q");
        let list = DeviceBuffer::from_host(stream, &list).expect("the lists");
        let counts = DeviceBuffer::from_host(stream, &counts).expect("the counts");
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n).expect("an output");
        let mut part_v = z(partials_v_len(TOKENS * HEADS, rows));
        let mut part_ms = z(partials_ms_len(TOKENS * HEADS, rows));
        let mut y = z(TOKENS * HEADS * LATENT);
        gpu.flash
            .enqueue_flash_latent_mma_sel_fmt(
                stream,
                FlashSelArgs {
                    q: &q,
                    kv: cache,
                    list: &list,
                    counts: &counts,
                    stride: rows,
                    kq_scale: 1.0 / 16.0,
                    geom: FlashGeom {
                        tokens: TOKENS,
                        heads: HEADS,
                        rope_dims: ROPE,
                        latent_dims: LATENT,
                    },
                    part_v: &mut part_v,
                    part_ms: &mut part_ms,
                    fault: gpu.unlabelled_sink(),
                },
                fmt,
            )
            .expect("the segment pass");
        gpu.flash
            .enqueue_flash_merge_sel(
                stream,
                FlashMergeSelArgs {
                    counts: &counts,
                    stride: rows,
                    tokens: TOKENS,
                    heads: HEADS,
                    latent_dims: LATENT,
                    part_v: &part_v,
                    part_ms: &part_ms,
                    y: &mut y,
                },
            )
            .expect("the merge");
        stream.synchronize().expect("the attention's end");
        assert_eq!(gpu.take_fault().expect("a readable word"), None, "{fmt}");
        y.to_host_vec(stream).expect("y")
    }

    /// A roped latent's rows in a packed format: the rope values are the f16 store's own at every
    /// position, a q8_0 latent is its row to half a step of its block, and the attention over a
    /// format's rows lies along the f16 store's and is bit for bit the f16 entry's over the same
    /// rows unpacked on the host.
    #[test]
    #[ignore = "needs a CUDA card; run with -- --ignored --nocapture"]
    fn hw_a_roped_latents_packed_rows_attend_as_their_unpacked_ones() {
        const ROWS: usize = 331;
        let gpu = Gpu::with_device(0).expect("device 0");
        let stream = gpu.stream();
        let fused = FusedKernels::load(gpu.context()).expect("the key path's kernels");
        let plain = store(&gpu, &fused, ROWS, KvSideFmt::F16);
        let f16_rows = plain.cache.buf().to_host_vec(stream).expect("the f16 rows");
        let f16_y = attend(&gpu, &plain.cache, KvSideFmt::F16);
        let at = scattered(ROWS);
        for (fmt, min_cos) in [
            (KvSideFmt::Q8_0, 0.999_9),
            (KvSideFmt::Hq4_1, 0.998),
            (KvSideFmt::Hq4, 0.998),
            (KvSideFmt::Hq3, 0.992),
        ] {
            let packed = store(&gpu, &fused, ROWS, fmt);
            let rows = packed.cache.buf().to_host_vec(stream).expect("the rows");
            let cols = packed.cache.cols();
            assert!(
                (packed.kvr.iter().zip(&plain.kvr)).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{fmt}: the key path's f32 row is not the f16 path's"
            );
            for r in 0..ROWS {
                assert_eq!(
                    rows[r * cols..][..ROPE],
                    f16_rows[r * ROPED..][..ROPE],
                    "{fmt}: row {r}'s rope values"
                );
            }
            let y = attend(&gpu, &packed.cache, fmt);
            let cos = cos_sim(&f16_y, &y);
            eprintln!("roped mla512 fmt={fmt:<5}: cos={cos:.6} (min={min_cos})");
            assert!(cos >= min_cos, "{fmt}: cos={cos} < {min_cos}");
            let latents: Vec<[f32; LATENT]> = (rows.chunks(cols))
                .map(|row| unpack_latent_512_host(fmt, &row[ROPE..]).expect("a whole row"))
                .collect();
            if fmt == KvSideFmt::Q8_0 {
                for (t, &p) in at.iter().enumerate() {
                    let p = p as usize;
                    for (d, got) in latents[p].iter().enumerate() {
                        let want = plain.kvr[t * ROPED + ROPE + d];
                        let step = half_bits_to_f32(rows[p * cols + ROPE + LATENT / 2 + d / 32]);
                        // Half a step of the code, and the step's own f16 rounding over 127 codes.
                        let bound = step * (0.5 + 127.0 / 2048.0) + 1e-6;
                        assert!(
                            (want - got).abs() <= bound,
                            "row {p} value {d}: {got} for {want}, bound {bound}"
                        );
                    }
                }
            }
            let mut unpacked = f16_rows.clone();
            for (row, latent) in unpacked.chunks_mut(ROPED).zip(&latents) {
                for (slot, &v) in row[ROPE..].iter_mut().zip(latent) {
                    *slot = f32_to_f16_bits(v);
                }
            }
            let host =
                DeviceTensor::upload(stream, &unpacked, ROWS, ROPED).expect("the unpacked rows");
            let want = attend(&gpu, &host, KvSideFmt::F16);
            let off = (y.iter().zip(&want)).filter(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                off.count(),
                0,
                "{fmt}: the packed walk is not the f16 walk of its rows"
            );
        }
    }

    /// A position the store has no row for writes nothing and raises, and a store of another
    /// format's width is refused before a launch.
    #[test]
    #[ignore = "needs a CUDA card; run with -- --ignored --nocapture"]
    fn hw_a_roped_row_past_the_store_raises_and_another_width_is_refused() {
        let gpu = Gpu::with_device(0).expect("device 0");
        let stream = gpu.stream();
        let fused = FusedKernels::load(gpu.context()).expect("the key path's kernels");
        let ones = |n: usize| DeviceBuffer::from_host(stream, &vec![1.0f32; n]).expect("ones");
        let run = |cache: &mut DeviceTensor<u16>, at: u32, fmt: KvSideFmt| {
            let pos = DeviceBuffer::from_host(stream, &[at]).expect("a position");
            let mut kv_s = DeviceBuffer::zeroed(stream, ROPED).expect("kv_s");
            let mut kvr = DeviceBuffer::zeroed(stream, ROPED).expect("kvr");
            let r = fused.enqueue_kv_norm_rope_append_fmt(
                stream,
                &ones(ROPED),
                &ones(LATENT),
                &ones(ROPE),
                &pos,
                1e-6,
                LATENT,
                ROPE,
                1,
                &mut kv_s,
                &mut kvr,
                cache,
                gpu.unlabelled_sink(),
                fmt,
            );
            stream.synchronize().expect("the row's end");
            r
        };
        let cols = |fmt: KvSideFmt| ROPE + fmt.packed_row_u16s(LATENT).expect("whole blocks");
        let mut cache =
            DeviceTensor::<u16>::zeroed(stream, 4, cols(KvSideFmt::Q8_0)).expect("a store");
        gpu.clear_fault().expect("a clean word");
        run(&mut cache, 4, KvSideFmt::Q8_0).expect("the launch itself is sound");
        let fault = gpu.take_fault().expect("a readable word");
        assert!(fault.is_some(), "a row past the store raised nothing");
        let held = cache.buf().to_host_vec(stream).expect("the store");
        assert!(held.iter().all(|&v| v == 0), "a refused row was written");
        run(&mut cache, 3, KvSideFmt::Q8_0).expect("the last row");
        assert_eq!(gpu.take_fault().expect("a readable word"), None);
        run(&mut cache, 0, KvSideFmt::Hq4).expect_err("a q8_0 store is not an hq4 one");
    }
}
