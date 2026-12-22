//! The host layers' attention over f16 rows ([`crate::host`]): dots, weighted sums and the rounding to
//! f16, AVX2 with FMA and F16C. [`supported`] says whether this CPU runs them; the host layers are
//! refused by name where it does not, so off x86-64 the scalar twins are reached by no load.

use gguf::quant::f32_to_f16_bits;
#[cfg(any(test, not(target_arch = "x86_64")))]
use gguf::quant::half_to_f32;

/// Whether this CPU runs the vector bodies.
#[must_use]
pub(crate) fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Append `x` to `to`, each value rounded to the nearest f16, ties to even.
///
/// # Safety
/// [`supported`] must have answered `true` on x86-64.
pub(crate) unsafe fn push_f16(x: &[f32], to: &mut Vec<u16>) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller saw AVX2 and F16C.
    unsafe {
        push_f16_avx2(x, to);
    }
    #[cfg(not(target_arch = "x86_64"))]
    push_f16_scalar(x, to);
}

/// `out[j] = scale · (q · keys[j])`, the keys f16 rows of `q.len()` values (a multiple of 8).
///
/// # Safety
/// [`supported`] must have answered `true` on x86-64.
pub(crate) unsafe fn dots(q: &[f32], keys: &[u16], scale: f32, out: &mut [f32]) {
    assert!(
        q.len().is_multiple_of(8) && keys.len() == out.len() * q.len(),
        "a key row a score, each as wide as the query"
    );
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller saw AVX2, FMA and F16C; the rows' lengths are checked above.
    unsafe {
        dots_avx2(q, keys, scale, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dots_scalar(q, keys, scale, out);
}

/// `out += Σ w[j] · values[j]`, the values f16 rows of `out.len()` values (a multiple of 8).
///
/// # Safety
/// [`supported`] must have answered `true` on x86-64.
pub(crate) unsafe fn weigh(w: &[f32], values: &[u16], out: &mut [f32]) {
    assert!(
        out.len().is_multiple_of(8) && values.len() == w.len() * out.len(),
        "a value row a weight, each as wide as the output"
    );
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller saw AVX2, FMA and F16C; the rows' lengths are checked above.
    unsafe {
        weigh_avx2(w, values, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    weigh_scalar(w, values, out);
}

/// [`push_f16`]'s vector body; a tail of fewer than 8 values is rounded one by one.
///
/// # Safety
/// AVX2 and F16C must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn push_f16_avx2(x: &[f32], to: &mut Vec<u16>) {
    use std::arch::x86_64::*;
    let (blocks, tail) = x.as_chunks::<8>();
    for x in blocks {
        let mut half = [0u16; 8];
        // SAFETY: `x` is 8 floats.
        let x = unsafe { _mm256_loadu_ps(x.as_ptr()) };
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
        // SAFETY: `half` is 16 writable bytes.
        unsafe { _mm_storeu_si128(half.as_mut_ptr().cast(), h) };
        to.extend_from_slice(&half);
    }
    to.extend(tail.iter().map(|&x| f32_to_f16_bits(x)));
}

/// [`dots`]' vector body: 32 values a turn into four sums, then the 8-value groups left into the first.
///
/// # Safety
/// AVX2, FMA and F16C must be available; [`dots`] checked the lengths.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dots_avx2(q: &[f32], keys: &[u16], scale: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    for (k, o) in keys.chunks_exact(q.len()).zip(out) {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (i, (a, b)) in q
            .as_chunks::<8>()
            .0
            .iter()
            .zip(k.as_chunks::<8>().0)
            .enumerate()
        {
            // SAFETY: `a` is 8 floats.
            let a = unsafe { _mm256_loadu_ps(a.as_ptr()) };
            // SAFETY: `b` is 8 halves, 16 bytes.
            let b = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(b.as_ptr().cast()) });
            acc[i % 4] = _mm256_fmadd_ps(a, b, acc[i % 4]);
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        *o = scale * _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
}

/// [`weigh`]'s vector body.
///
/// # Safety
/// AVX2, FMA and F16C must be available; [`weigh`] checked the lengths.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weigh_avx2(w: &[f32], values: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    for (v, &w) in values.chunks_exact(out.len()).zip(w) {
        let w = _mm256_set1_ps(w);
        for (o, v) in out
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(v.as_chunks::<8>().0)
        {
            // SAFETY: `v` is 8 halves, 16 bytes.
            let v = _mm256_cvtph_ps(unsafe { _mm_loadu_si128(v.as_ptr().cast()) });
            // SAFETY: `o` is 8 floats.
            let y = _mm256_fmadd_ps(w, v, unsafe { _mm256_loadu_ps(o.as_ptr()) });
            // SAFETY: `o` is 8 writable floats.
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), y) };
        }
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn push_f16_scalar(x: &[f32], to: &mut Vec<u16>) {
    to.extend(x.iter().map(|&x| f32_to_f16_bits(x)));
}

/// The vector body's sums and their order.
#[cfg(any(test, not(target_arch = "x86_64")))]
fn dots_scalar(q: &[f32], keys: &[u16], scale: f32, out: &mut [f32]) {
    for (k, o) in keys.chunks_exact(q.len()).zip(out) {
        let mut acc = [[0f32; 8]; 4];
        for (i, (&a, &b)) in q.iter().zip(k).enumerate() {
            let s = &mut acc[i / 8 % 4][i % 8];
            *s = a.mul_add(half_to_f32(b), *s);
        }
        let s: [f32; 8] =
            std::array::from_fn(|j| (acc[0][j] + acc[1][j]) + (acc[2][j] + acc[3][j]));
        let s: [f32; 4] = std::array::from_fn(|j| s[j] + s[j + 4]);
        *o = scale * ((s[0] + s[2]) + (s[1] + s[3]));
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn weigh_scalar(w: &[f32], values: &[u16], out: &mut [f32]) {
    for (v, &w) in values.chunks_exact(out.len()).zip(w) {
        for (o, &v) in out.iter_mut().zip(v) {
            *o = w.mul_add(half_to_f32(v), *o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` values between -2 and 2, no two rows alike.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 22) as f32 - 2.0
            })
            .collect()
    }

    /// The vector bodies give the scalar twins' bits, at a width whose groups fill the four sums and at
    /// one that leaves some. Mutants: a sum's lanes swapped; the rounding toward zero.
    #[test]
    fn the_vector_bodies_are_the_scalar_twins() {
        if !supported() {
            return;
        }
        for hd in [128, 40] {
            let rows = 7;
            let floats = values(rows * hd, 1);
            let (mut keys, mut twin) = (Vec::new(), Vec::new());
            // SAFETY: `supported` answered.
            unsafe { push_f16(&floats, &mut keys) };
            push_f16_scalar(&floats, &mut twin);
            assert_eq!(keys, twin, "halves at width {hd}");
            let q = values(hd, 2);
            let (mut got, mut want) = (vec![0f32; rows], vec![0f32; rows]);
            // SAFETY: `supported` answered.
            unsafe { dots(&q, &keys, 0.25, &mut got) };
            dots_scalar(&q, &keys, 0.25, &mut want);
            assert_eq!(got, want, "dots at width {hd}");
            let (w, mut got) = (values(rows, 3), values(hd, 4));
            let mut want = got.clone();
            // SAFETY: `supported` answered.
            unsafe { weigh(&w, &keys, &mut got) };
            weigh_scalar(&w, &keys, &mut want);
            assert_eq!(got, want, "sums at width {hd}");
        }
    }

    /// The edges of f16: halfway cases go to even, a value past the range to infinity, a subnormal
    /// stays, and a length that is no multiple of 8 keeps its tail.
    #[test]
    fn halves_round_to_even_and_keep_the_tail() {
        if !supported() {
            return;
        }
        let x = [
            1.0 + f32::powi(2.0, -11),
            1.0 + 3.0 * f32::powi(2.0, -11),
            65520.0,
            -65504.0,
            f32::powi(2.0, -24),
            0.0,
            -0.0,
            1.5,
            -2.25,
        ];
        let mut got = Vec::new();
        // SAFETY: `supported` answered.
        unsafe { push_f16(&x, &mut got) };
        assert_eq!(
            got,
            [
                0x3c00, 0x3c02, 0x7c00, 0xfbff, 0x0001, 0, 0x8000, 0x3e00, 0xc080
            ],
            "nearest, ties to even"
        );
    }
}
