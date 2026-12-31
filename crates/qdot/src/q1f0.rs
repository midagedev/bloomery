//! Q1_0 x Q8_K: one-bit weights against the activation column the K-quant and i-quant kernels
//! read.
//!
//! A block ([`GgmlType::Q1_0`], llama.cpp `43f93ee` ggml-common.h:200-205) is 18 bytes, 128 values:
//! f16 `d` @0, then 16 code bytes, value `j` bit `j % 8` of byte `j / 8`, `+d` where it is set and
//! `−d` where it is clear. Two blocks are one 256-value Q8_K block, so a row is whole pairs.
//!
//! With `q` the column's codes, a block's dot is `d · Σ ±q = d · (2·Σ_set q − Σ q)`. The kernel
//! picks the set codes with a 0/1 byte a value on `maddubs`' unsigned side and takes the whole
//! sum from the column's sixteen `bsums`, so no code is negated and none of the 128 is read
//! twice. Per 256 values and column that is eight `maddubs` with their adds and nine closing
//! steps (two lane folds and their add, the doubling, the sums, `madd` to i32, the conversion, the
//! scale and one fma); the 0/1 bytes cost four steps (`shuffle`, `and`, `cmpeq`, `and`) per 32
//! values and are made once for all of a call's columns.
//!
//! i16: a `maddubs` pair is at most 2·128 and a lane adds eight of them, 2048 in magnitude; twice
//! that and a 16-value sum (2048) stay below 2^13. The i32 sums are exact and so are their f32
//! conversions. Lane `l < 4` of the float accumulator holds, of the pair's first block, twice the
//! set codes at `(j % 16) / 4 == l` less the whole of sub-block `l`; lanes 4..8 the same of its
//! second block. [`dot_scalar`] makes those lanes from the format's definition, and each column of
//! [`dot_tile_avx2`] is [`dot_avx2`]'s value bit for bit.
//!
//! [`GgmlType::Q1_0`]: gguf::GgmlType::Q1_0

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::Q8K_STRIDE;
#[cfg(target_arch = "x86_64")]
use super::{TILE_COLS, f16c_to_f32, hsum_float_8};
use gguf::quant::half_to_f32;

/// `sizeof(block_q1_0)`: 18 bytes / 128 values.
const BLOCK: usize = 18;

/// Bytes of the two blocks one 256-value Q8_K block meets.
pub(super) const PAIR: usize = 2 * BLOCK;

/// Where a Q8_K block keeps its codes and its 16-value sums.
const CODES: usize = 8;
const BSUMS: usize = 264;

/// The scalar mirror of [`dot_avx2`]: the same lanes, their integers from the codes alone (the
/// column's sums are read as the kernel reads them), and the same float steps.
pub(super) fn dot_scalar(wrow: &[u8], acol: &[u8], nb: usize) -> f32 {
    let mut acc = [0.0f32; 8];
    let (pairs, cols) = (wrow.as_chunks::<PAIR>().0, acol.as_chunks::<Q8K_STRIDE>().0);
    for (pair, col) in pairs[..nb].iter().zip(&cols[..nb]) {
        let dy = f32::from_le_bytes([col[0], col[1], col[2], col[3]]);
        for (half, blk) in pair.as_chunks::<BLOCK>().0.iter().enumerate() {
            let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * dy;
            let mut lanes = [0i32; 4];
            for j in 0..128 {
                if (blk[2 + j / 8] >> (j % 8)) & 1 != 0 {
                    lanes[(j % 16) / 4] += 2 * i32::from(col[CODES + 128 * half + j] as i8);
                }
            }
            for (l, lane) in lanes.iter_mut().enumerate() {
                for g in 2 * l..2 * l + 2 {
                    let at = BSUMS + 2 * (8 * half + g);
                    *lane -= i32::from(i16::from_le_bytes([col[at], col[at + 1]]));
                }
                let a = &mut acc[4 * half + l];
                *a = d.mul_add(*lane as f32, *a);
            }
        }
    }
    let t = [
        acc[0] + acc[4],
        acc[1] + acc[5],
        acc[2] + acc[6],
        acc[3] + acc[7],
    ];
    (t[0] + t[2]) + (t[1] + t[3])
}

/// AVX2+FMA+F16C row dot: the one-column tile.
///
/// # Safety
/// AVX2, FMA and F16C must be available; `wrow` must hold `nb` block pairs and `acol` `nb` Q8_K
/// blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn dot_avx2(wrow: &[u8], acol: &[u8], nb: usize) -> f32 {
    // SAFETY: the contract above is the callee's.
    let [dot] = unsafe { dot_tile_avx2::<1>(wrow, &[acol.as_ptr()], nb) };
    dot
}

/// One row's block pairs against `C` columns: a pair's 0/1 bytes and scales are made once, then
/// each column takes its products and its one fma.
///
/// # Safety
/// AVX2, FMA and F16C must be available; `wrow` must hold `nb` block pairs and each of `acols`
/// address `nb` Q8_K blocks, their `bsums` filled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn dot_tile_avx2<const C: usize>(
    wrow: &[u8],
    acols: &[*const u8; C],
    nb: usize,
) -> [f32; C] {
    const { assert!(C != 0 && C <= TILE_COLS) };
    // Code byte `v / 8` to the byte lane of value `v`: bytes 0, 1 in the low half, 2, 3 in the high.
    let spread = _mm256_set_epi64x(
        0x0303_0303_0303_0303,
        0x0202_0202_0202_0202,
        0x0101_0101_0101_0101,
        0,
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let one = _mm256_set1_epi8(1);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); C];
    let wp = wrow.as_ptr();
    for i in 0..nb {
        // SAFETY: pair `i < nb` lies inside `wrow` per contract, and so do both of its scales.
        let (blk, d0, d1) = unsafe {
            let blk = wp.add(PAIR * i);
            (
                blk,
                f16c_to_f32(blk.cast::<u16>().read_unaligned()),
                f16c_to_f32(blk.add(BLOCK).cast::<u16>().read_unaligned()),
            )
        };
        let d = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
        let mut set = [_mm256_setzero_si256(); 8];
        for (s, set) in set.iter_mut().enumerate() {
            // SAFETY: sub-block `s % 4` of block `s / 4`: four of its sixteen code bytes.
            let code = unsafe {
                blk.add(BLOCK * (s / 4) + 2 + 4 * (s % 4))
                    .cast::<i32>()
                    .read_unaligned()
            };
            let byte = _mm256_shuffle_epi8(_mm256_set1_epi32(code), spread);
            *set = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(byte, bit), bit), one);
        }
        for (col, acc) in acols.iter().zip(&mut acc) {
            // SAFETY: Q8_K block `i < nb` lies inside the column per contract; `s < 8` keeps
            // each 32-byte load among its 256 codes, and the sums are its last 32 bytes.
            let (dy, picked, sums) = unsafe {
                let col = col.add(Q8K_STRIDE * i);
                let mut picked = [_mm256_setzero_si256(); 2];
                for (s, &set) in set.iter().enumerate() {
                    let q = _mm256_loadu_si256(col.add(CODES + 32 * s).cast());
                    picked[s / 4] = _mm256_add_epi16(picked[s / 4], _mm256_maddubs_epi16(set, q));
                }
                (
                    col.cast::<f32>().read_unaligned(),
                    picked,
                    _mm256_loadu_si256(col.add(BSUMS).cast()),
                )
            };
            // The low 128 bits take the first block's lanes, the high the second's, as the
            // column's sums lie.
            let set_sum = _mm256_add_epi16(
                _mm256_permute2x128_si256::<0x20>(picked[0], picked[1]),
                _mm256_permute2x128_si256::<0x31>(picked[0], picked[1]),
            );
            let dot = _mm256_sub_epi16(_mm256_add_epi16(set_sum, set_sum), sums);
            let dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, ones));
            *acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(dy)), dot, *acc);
        }
    }
    let mut out = [0.0f32; C];
    for (o, acc) in out.iter_mut().zip(&acc) {
        // SAFETY: AVX and SSE3, both implied by AVX2.
        *o = unsafe { hsum_float_8(*acc) };
    }
    out
}
