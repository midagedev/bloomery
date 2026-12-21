//! MXFP8 x Q8_2_X4: OCP MX blocks of F8_E4M3 values against the activation column the NVFP4 and
//! MXFP4 kernels read.
//!
//! A block ([`GgmlType::MXFP8`]) is 33 bytes: the E8M0 scale byte `E`, then 32 F8_E4M3 values, so
//! value `j` is `e4m3(b_j) · 2^(E − 127)`. Every E4M3 value is a whole multiple of `2^-9`, at most
//! 448 · 2^9 = 229,376 of them, which no 8-bit code holds (so the type is no
//! [`super::generic::HostDecode`]) and an i32 does. The kernels take the values in that unit: a
//! product with an activation code is at most 2^18 · 2^7 in magnitude and a lane adds four, so a
//! block's integer sums are exact, and the unit goes into the block's float factor
//! ([`unit_scale`]), itself exact for every `E`.
//!
//! The float steps are one `fma(dw·da, sum, acc)` on eight lanes a block, lane `l` holding the
//! values `l`, `l + 8`, `l + 16` and `l + 24`, and [`hsum_float_8`]'s reduction at the row's end.
//! [`dot_scalar`] mirrors them bit for bit, and each column of [`dot_tile_avx2`] is [`dot_avx2`]'s
//! value.
//!
//! A value byte 0x7F or 0xFF and a scale byte 0xFF are NaNs the kernels do not test for:
//! `gguf::quant::check_mxfp8` refuses them.
//!
//! [`GgmlType::MXFP8`]: gguf::GgmlType::MXFP8

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{Q82_BLOCK, Q82X4_STRIDE, bf16_bits_to_f32};
#[cfg(target_arch = "x86_64")]
use super::{TILE_COLS, hsum_float_8};

/// Bytes of one block: the scale byte and 32 value bytes.
pub(super) const BLOCK: usize = 33;

/// `2^(e − 127) · 2^-9`, the block scale times the integer values' unit: a power of two from
/// 2^-136 (a subnormal f32) up, exact for every `e`.
#[inline(always)]
fn unit_scale(e: u8) -> f32 {
    let e = u32::from(e);
    f32::from_bits(if e >= 10 {
        (e - 9) << 23
    } else {
        1 << (e + 13)
    })
}

/// An F8_E4M3 byte in units of 2^-9: `(8 + m) · 2^(x − 1)` for exponent field `x` above 0, `m` for
/// a subnormal, with its sign.
#[inline]
fn units(b: u8) -> i32 {
    let (x, m) = (i32::from((b >> 3) & 15), i32::from(b & 7));
    let mag = if x == 0 { m } else { (8 | m) << (x - 1) };
    if b & 0x80 == 0 { mag } else { -mag }
}

/// Where block `i` of an `nb`-block column keeps its bf16 scale and its 32 codes: in an x4 group,
/// or in a q8_2 tail block past the last whole group.
#[inline]
fn column_at(i: usize, nb: usize) -> (usize, usize) {
    let groups = nb / 4;
    if i < 4 * groups {
        let g = i / 4 * Q82X4_STRIDE;
        (g + 2 * (i % 4), g + 16 + 32 * (i % 4))
    } else {
        let t = groups * Q82X4_STRIDE + (i - 4 * groups) * Q82_BLOCK;
        (t, t + 4)
    }
}

/// The scalar mirror of [`dot_avx2`].
pub(super) fn dot_scalar(wrow: &[u8], acol: &[u8], nb: usize) -> f32 {
    let mut acc = [0.0f32; 8];
    for (i, blk) in wrow.as_chunks::<BLOCK>().0[..nb].iter().enumerate() {
        let (scale, codes) = column_at(i, nb);
        let da = bf16_bits_to_f32(u16::from_le_bytes([acol[scale], acol[scale + 1]]));
        let d = unit_scale(blk[0]) * da;
        let mut sums = [0i32; 8];
        for (j, (&w, &a)) in blk[1..].iter().zip(&acol[codes..codes + 32]).enumerate() {
            sums[j % 8] += units(w) * i32::from(a as i8);
        }
        for (acc, &s) in acc.iter_mut().zip(&sums) {
            *acc = d.mul_add(s as f32, *acc);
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

/// [`units`] of the eight bytes at `p`, expanded directly inside a `#[target_feature(enable = "avx2")]`
/// body so the kernel never splits into a helper call.
#[cfg(target_arch = "x86_64")]
macro_rules! units_avx2 {
    ($p:expr) => {{
        let p: *const u8 = $p;
        // SAFETY: eight readable bytes at `p` per caller contract.
        let b = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(p.cast()) });
        let x = _mm256_and_si256(_mm256_srli_epi32::<3>(b), _mm256_set1_epi32(15));
        let m = _mm256_and_si256(b, _mm256_set1_epi32(7));
        // All ones where the value is normal: the implicit 8, and the −1 of the shift.
        let normal = _mm256_cmpgt_epi32(x, _mm256_setzero_si256());
        let mant = _mm256_or_si256(m, _mm256_and_si256(normal, _mm256_set1_epi32(8)));
        let mag = _mm256_sllv_epi32(mant, _mm256_add_epi32(x, normal));
        // The sign bit at bit 31 over a 1, so no lane is the zero `sign` would clear.
        let sign = _mm256_or_si256(_mm256_slli_epi32::<24>(b), _mm256_set1_epi32(1));
        _mm256_sign_epi32(mag, sign)
    }};
}

/// AVX2+FMA row dot: the one-column tile.
///
/// # Safety
/// AVX2 and FMA must be available; `wrow` must hold `nb` blocks and `acol` the `nb / 4` Q8_2_X4
/// groups and `nb % 4` q8_2 tail blocks of their column.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn dot_avx2(wrow: &[u8], acol: &[u8], nb: usize) -> f32 {
    // SAFETY: the contract above is the callee's.
    let [dot] = unsafe { dot_tile_avx2::<1>(wrow, &[acol.as_ptr()], nb) };
    dot
}

/// One row's blocks against `C` columns: a block's values are decoded once, then each column takes
/// its integer products and its one fma. Walks whole `Q8_2_X4` groups first and `q8_2` tail blocks
/// after, so the hot loop carries no group/tail branch.
///
/// # Safety
/// AVX2 and FMA must be available; `wrow` must hold `nb` blocks and each of `acols` address the
/// `nb / 4` Q8_2_X4 groups and `nb % 4` q8_2 tail blocks of a column.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn dot_tile_avx2<const C: usize>(
    wrow: &[u8],
    acols: &[*const u8; C],
    nb: usize,
) -> [f32; C] {
    const { assert!(C != 0 && C <= TILE_COLS) };
    let mut acc = [_mm256_setzero_ps(); C];
    let nbg = nb / 4;
    let wp = wrow.as_ptr();
    for g in 0..nbg {
        let g_off = g * Q82X4_STRIDE;
        for k in 0..4usize {
            // SAFETY: block `4 * g + k < nb` lies inside `wrow` per contract.
            let bp = unsafe { wp.add((4 * g + k) * BLOCK) };
            // SAFETY: byte 0 of the block is its E8M0 scale.
            let dw = unit_scale(unsafe { *bp });
            // SAFETY: bytes 1..9 of the block lie inside `wrow` per contract.
            let w0 = units_avx2!(unsafe { bp.add(1) });
            // SAFETY: bytes 9..17 of the block lie inside `wrow` per contract.
            let w1 = units_avx2!(unsafe { bp.add(9) });
            // SAFETY: bytes 17..25 of the block lie inside `wrow` per contract.
            let w2 = units_avx2!(unsafe { bp.add(17) });
            // SAFETY: bytes 25..33 of the block lie inside `wrow` per contract.
            let w3 = units_avx2!(unsafe { bp.add(25) });
            let scale = g_off + 2 * k;
            let codes = g_off + 16 + 32 * k;
            for (col, acc) in acols.iter().zip(&mut acc) {
                // SAFETY: group `g`'s two scale bytes for block `k` lie inside `col` per contract.
                let da = unsafe { [*col.add(scale), *col.add(scale + 1)] };
                let d = dw * bf16_bits_to_f32(u16::from_le_bytes(da));
                // SAFETY: group `g`'s 32 code bytes for block `k` lie inside `col` per contract.
                let cptr = unsafe { col.add(codes) };
                // SAFETY: `cptr..cptr+8` holds 8 valid i8 activation codes.
                let a0 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.cast()) });
                // SAFETY: `cptr+8..cptr+16` holds 8 valid i8 activation codes.
                let a1 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(8).cast()) });
                // SAFETY: `cptr+16..cptr+24` holds 8 valid i8 activation codes.
                let a2 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(16).cast()) });
                // SAFETY: `cptr+24..cptr+32` holds 8 valid i8 activation codes.
                let a3 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(24).cast()) });
                let mut sums = _mm256_mullo_epi32(w0, a0);
                sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w1, a1));
                sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w2, a2));
                sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w3, a3));
                *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), *acc);
            }
        }
    }
    let nb4 = 4 * nbg;
    let tail_base = nbg * Q82X4_STRIDE;
    for i in nb4..nb {
        // SAFETY: tail block `i < nb` lies inside `wrow` per contract.
        let bp = unsafe { wp.add(i * BLOCK) };
        // SAFETY: byte 0 of the block is its E8M0 scale.
        let dw = unit_scale(unsafe { *bp });
        // SAFETY: bytes 1..9 of the block lie inside `wrow` per contract.
        let w0 = units_avx2!(unsafe { bp.add(1) });
        // SAFETY: bytes 9..17 of the block lie inside `wrow` per contract.
        let w1 = units_avx2!(unsafe { bp.add(9) });
        // SAFETY: bytes 17..25 of the block lie inside `wrow` per contract.
        let w2 = units_avx2!(unsafe { bp.add(17) });
        // SAFETY: bytes 25..33 of the block lie inside `wrow` per contract.
        let w3 = units_avx2!(unsafe { bp.add(25) });
        let t = tail_base + (i - nb4) * Q82_BLOCK;
        for (col, acc) in acols.iter().zip(&mut acc) {
            // SAFETY: tail block `i - nb4`'s two scale bytes lie inside `col` per contract.
            let da = unsafe { [*col.add(t), *col.add(t + 1)] };
            let d = dw * bf16_bits_to_f32(u16::from_le_bytes(da));
            // SAFETY: tail block `i - nb4`'s 32 code bytes lie inside `col` per contract.
            let cptr = unsafe { col.add(t + 4) };
            // SAFETY: `cptr..cptr+8` holds 8 valid i8 activation codes.
            let a0 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.cast()) });
            // SAFETY: `cptr+8..cptr+16` holds 8 valid i8 activation codes.
            let a1 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(8).cast()) });
            // SAFETY: `cptr+16..cptr+24` holds 8 valid i8 activation codes.
            let a2 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(16).cast()) });
            // SAFETY: `cptr+24..cptr+32` holds 8 valid i8 activation codes.
            let a3 = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(cptr.add(24).cast()) });
            let mut sums = _mm256_mullo_epi32(w0, a0);
            sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w1, a1));
            sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w2, a2));
            sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(w3, a3));
            *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), *acc);
        }
    }
    let mut out = [0.0f32; C];
    for c in 0..C {
        // SAFETY: AVX is on in this function.
        out[c] = unsafe { hsum_float_8(acc[c]) };
    }
    out
}

#[cfg(test)]
mod tests {
    use gguf::GgmlType;
    use gguf::quant::dequant_row;

    use super::*;
    use crate::{col_bytes, dot_row, dot_row_cols, dot_row_scalar, quantize_col};

    const TY: GgmlType = GgmlType::MXFP8;

    /// A deterministic 64-bit stream (splitmix64).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    /// `nb` blocks of every value that is no NaN, their scales in `lo..hi`.
    fn row(rng: &mut Rng, nb: usize, (lo, hi): (u8, u8)) -> Vec<u8> {
        let mut out = Vec::with_capacity(nb * BLOCK);
        for _ in 0..nb {
            out.push(lo + (rng.next() % u64::from(hi - lo)) as u8);
            out.extend((0..32).map(|_| {
                loop {
                    let b = rng.next() as u8;
                    if b & 0x7F != 0x7F {
                        break b;
                    }
                }
            }));
        }
        out
    }

    fn column(rng: &mut Rng, k: usize) -> Vec<u8> {
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        let mut col = vec![0u8; col_bytes(TY, k)];
        quantize_col(TY, &x, &mut col);
        col
    }

    /// Every value byte and every scale byte, against `gguf`'s decoder of the type.
    #[test]
    fn units_times_the_unit_scale_is_the_decoded_value() {
        for e in 0..=254u8 {
            for b in (0..=u8::MAX).filter(|b| b & 0x7F != 0x7F) {
                let top = u16::from((b & 0x7F) >> 3);
                if u16::from(e) + top >= 262 {
                    continue;
                }
                let mut blk = [b; BLOCK];
                blk[0] = e;
                let mut want = [0.0f32; 32];
                dequant_row(TY, &blk, &mut want).unwrap();
                let got = units(b) as f32 * unit_scale(e);
                assert_eq!(got, want[0], "scale {e} value {b:#04x}");
            }
        }
    }

    /// The vector decode is the scalar one for every byte.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_vector_units_are_the_scalar_ones() {
        #[target_feature(enable = "avx2")]
        unsafe fn decode8(chunk: &[u8; 8]) -> [i32; 8] {
            let mut got = [0i32; 8];
            let v = units_avx2!(chunk.as_ptr());
            // SAFETY: 32 writable bytes in `got`.
            unsafe { _mm256_storeu_si256(got.as_mut_ptr().cast(), v) };
            got
        }
        if !crate::supports(TY) {
            return;
        }
        let bytes: Vec<u8> = (0..=u8::MAX).collect();
        for chunk in bytes.as_chunks::<8>().0 {
            // SAFETY: `supports(MXFP8)` verified AVX2.
            let got = unsafe { decode8(chunk) };
            assert_eq!(got, chunk.map(units));
        }
    }

    /// The dot against the f64 sum of the decoded row and the decoded column, over whole groups
    /// and tail blocks.
    #[test]
    fn the_dot_is_the_decoded_rows_product() {
        let mut rng = Rng(1);
        for nb in [1usize, 2, 3, 4, 5, 7, 8, 36, 72] {
            let k = 32 * nb;
            let w = row(&mut rng, nb, (110, 130));
            let a = column(&mut rng, k);
            let mut wf = vec![0.0f32; k];
            dequant_row(TY, &w, &mut wf).unwrap();
            let (mut want, mut mass) = (0.0f64, 0.0f64);
            for (j, &wv) in wf.iter().enumerate() {
                let (scale, codes) = column_at(j / 32, nb);
                let da = bf16_bits_to_f32(u16::from_le_bytes([a[scale], a[scale + 1]]));
                let p = f64::from(wv) * f64::from(da) * f64::from(a[codes + j % 32] as i8);
                want += p;
                mass += p.abs();
            }
            let got = f64::from(dot_row_scalar(TY, &w, &a, k).unwrap());
            assert!((got - want).abs() <= 1e-6 * mass, "nb {nb}: {got} {want}");
        }
    }

    /// The dispatched dot and every tile width give the scalar mirror's bits, subnormal and large
    /// scales among the rows.
    #[test]
    fn every_path_gives_the_mirrors_bits() {
        let mut rng = Rng(2);
        for nb in [1usize, 3, 4, 6, 9, 36, 72] {
            for scales in [(0, 12), (100, 140), (230, 246)] {
                let k = 32 * nb;
                let w = row(&mut rng, nb, scales);
                let cols: Vec<Vec<u8>> =
                    (0..crate::TILE_COLS).map(|_| column(&mut rng, k)).collect();
                let want: Vec<u32> = cols
                    .iter()
                    .map(|a| dot_row_scalar(TY, &w, a, k).unwrap().to_bits())
                    .collect();
                for (a, &want) in cols.iter().zip(&want) {
                    assert_eq!(dot_row(TY, &w, a, k).unwrap().to_bits(), want, "nb {nb}");
                }
                for c in 1..=cols.len() {
                    let refs: Vec<&[u8]> = cols[..c].iter().map(Vec::as_slice).collect();
                    let mut out = vec![0.0f32; c];
                    dot_row_cols(TY, &w, &refs, k, &mut out).unwrap();
                    let got: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got, want[..c], "nb {nb} columns {c}");
                }
            }
        }
    }

    /// Weight bytes a second on one thread over a stack larger than the caches, beside NVFP4's:
    /// `cargo test --release -p bloomery-qdot --lib mxfp8 -- --ignored --nocapture`.
    #[test]
    #[ignore = "a rate, not a check"]
    fn rate() {
        let (k, rows) = (2304usize, 48 * 1024usize);
        let mut rng = Rng(3);
        for (ty, bytes) in [(TY, k / 32 * BLOCK), (GgmlType::NVFP4, k / 64 * 36)] {
            let one = row(&mut rng, k / 32, (110, 130));
            let stack: Vec<u8> = one.iter().copied().cycle().take(bytes * rows).collect();
            for cols in [1usize, 8] {
                let a: Vec<Vec<u8>> = (0..cols).map(|_| column(&mut rng, k)).collect();
                let refs: Vec<&[u8]> = a.iter().map(Vec::as_slice).collect();
                let mut out = vec![0.0f32; cols];
                let t = std::time::Instant::now();
                let mut passes = 0;
                while t.elapsed().as_secs_f64() < 1.0 {
                    for w in stack.chunks_exact(bytes) {
                        dot_row_cols(ty, w, &refs, k, &mut out).unwrap();
                        std::hint::black_box(&out);
                    }
                    passes += 1;
                }
                let secs = t.elapsed().as_secs_f64();
                let gb = (passes * rows * bytes) as f64 / secs / 1e9;
                let values = (passes * rows * k * cols) as f64 / secs / 1e9;
                println!("{ty:?} cols {cols}: {gb:.1} GB/s of weights, {values:.1} Gvalue/s");
            }
        }
    }

    /// The extreme codes: the largest value under code −128 in every place, whose product an
    /// 8-bit sign fold would wrap.
    #[test]
    fn the_largest_sum_does_not_wrap() {
        let mut blk = vec![127u8];
        blk.extend([0x7Eu8; 32]);
        let mut col = vec![0u8; Q82_BLOCK];
        col[..2].copy_from_slice(&0x3F80u16.to_le_bytes());
        col[4..].fill(0x80);
        let want = -448.0 * 128.0 * 32.0;
        assert_eq!(dot_row_scalar(TY, &blk, &col, 32).unwrap(), want);
        assert_eq!(dot_row(TY, &blk, &col, 32).unwrap(), want);
    }
}
