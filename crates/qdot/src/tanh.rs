//! `tanh` one lane at a time in operations a vector unit has, and the combine that runs it over a
//! routed expert's activations. libm's `tanhf` is a call a value: over an expert's 2,048 it is as
//! long as the expert's dot products are on 32 threads, and it runs on one of them.
//!
//! The lanes are the scalar function: every step is one IEEE operation a value, so the loop's bits
//! are [`tanh_1`]'s at any vector width, and where a value sits in the slice never moves them.

/// `tanh(x)` within 3 ulp, from `expm1(-2|x|)`: reduced by `n ln 2` to `|r| <= ln 2 / 2`, a series
/// of `r` to its 7th power (the 8th's share of the sum is under 2e-8), rebuilt as `2^n (e^r - 1) +
/// (2^n - 1)`, and `tanh = -t / (t + 2)`. From 9.5 on the answer is 1, which rounds the same. A NaN
/// gives 1 with its sign: a caller that can meet one looks at its input ([`relu2_clamp`]).
#[inline(always)]
#[must_use]
pub fn tanh_1(x: f32) -> f32 {
    const PAST: f32 = 9.5;
    const SHIFT: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer in the low bits
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
    let a = x.abs();
    let y = -2.0 * if a < PAST { a } else { PAST };
    let z = y.mul_add(std::f32::consts::LOG2_E, SHIFT);
    let n = z - SHIFT;
    let r = n.mul_add(-LN2_LO, n.mul_add(-LN2_HI, y));
    let q = r
        .mul_add(1.0 / 5040.0, 1.0 / 720.0)
        .mul_add(r, 1.0 / 120.0)
        .mul_add(r, 1.0 / 24.0)
        .mul_add(r, 1.0 / 6.0)
        .mul_add(r, 0.5);
    let p = (r * r).mul_add(q, r);
    let k = f32::from_bits((z.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let t = p.mul_add(k, k - 1.0);
    (-t / (t + 2.0)).copysign(x)
}

/// `out[i] = relu(scale · tanh(up[i] / scale))²` ([`tanh_1`]), Mistral 5's `clamped_relu2`. `false`
/// where a value of `up` is not finite, which it would write as a finite one; the slices are one
/// length.
#[must_use]
pub fn relu2_clamp(up: &[f32], scale: f32, out: &mut [f32]) -> bool {
    assert_eq!(up.len(), out.len(), "relu2_clamp: one output per input");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the features were just detected.
        return unsafe { relu2_clamp_avx2(up, scale, out) };
    }
    relu2_clamp_lanes(up, scale, out)
}

/// # Safety
/// The CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn relu2_clamp_avx2(up: &[f32], scale: f32, out: &mut [f32]) -> bool {
    relu2_clamp_lanes(up, scale, out)
}

#[inline(always)]
fn relu2_clamp_lanes(up: &[f32], scale: f32, out: &mut [f32]) -> bool {
    // Absolute f32 encodings put every finite value below infinity and NaN.
    let mut max_bits = 0u32;
    for (o, &u) in out.iter_mut().zip(up) {
        max_bits = max_bits.max(u.to_bits() & 0x7fff_ffff);
        let r = scale * tanh_1(u / scale);
        let r = if r > 0.0 { r } else { 0.0 };
        *o = r * r;
    }
    max_bits < f32::INFINITY.to_bits()
}

#[cfg(test)]
mod tests {
    use super::{relu2_clamp, tanh_1};

    /// Ulps between `got` and the f64 value `want`, in units of `want`'s f32 spacing.
    fn ulps(got: f32, want: f64) -> f64 {
        let near = want as f32;
        let step = f64::from(f32::from_bits(near.to_bits() + 1)) - f64::from(near);
        (f64::from(got) - want).abs() / step
    }

    /// Every 211th f32 from the least normal to past the clamp, both signs, within 3 ulp of the f64
    /// tanh. Mutants: the series cut at `1/720`, `LN2_LO` left out, 1.0 at `PAST` 8.0.
    #[test]
    fn tanh_is_within_three_ulp_of_the_f64_one() {
        let (mut worst, mut at) = (0.0f64, 0.0f32);
        for bits in (f32::MIN_POSITIVE.to_bits()..12.0f32.to_bits()).step_by(211) {
            let x = f32::from_bits(bits);
            let e = ulps(tanh_1(x), f64::from(x).tanh());
            if e > worst {
                (worst, at) = (e, x);
            }
            assert_eq!(tanh_1(-x).to_bits(), (-tanh_1(x)).to_bits(), "{x}: odd");
        }
        println!("tanh_1: worst {worst:.3} ulp at {at}");
        assert!(worst <= 3.0, "{worst} ulp at {at}");
        assert_eq!(tanh_1(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanh_1(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!((tanh_1(9.5), tanh_1(1e30), tanh_1(-1e30)), (1.0, 1.0, -1.0));
    }

    /// The slice call writes each value's own bits wherever it sits (a length off any vector
    /// width), 0 for a value at or under 0, and says so where one is not finite.
    #[test]
    fn a_slice_is_its_values_and_names_a_non_finite_one() {
        let up: Vec<f32> = (0..1003).map(|i| (i as f32 - 400.0) * 0.11).collect();
        let mut out = vec![7.0f32; up.len()];
        assert!(relu2_clamp(&up, 16.0, &mut out));
        for (&u, &o) in up.iter().zip(&out) {
            let r = (16.0 * tanh_1(u / 16.0)).max(0.0);
            assert_eq!(o.to_bits(), (r * r).to_bits(), "{u}");
            assert_eq!(u <= 0.0, o == 0.0, "{u}: {o}");
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut up = up.clone();
            up[777] = bad;
            assert!(!relu2_clamp(&up, 16.0, &mut out), "{bad}");
        }
    }
}
