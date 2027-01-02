//! The rounding of an int8 block, the same on the card and the host: its scale, its codes, and whether its largest value
//! is far enough over the rest to cost more than MXFP8's rounding would.

use super::BIAS;
#[cfg(bloomery_nvfp4_mma)]
use crate::gemm::twin::encode::four;

/// The least magnitude a scale is made for, a block of zeros' too: 2^-100, whose scale and inverse are normal.
const LEAST: f32 = f32::from_bits((127 - 100) << 23);

/// The scale of values of largest magnitude `amax`, and its inverse: a 127th of it, up to the next f32 of 22
/// significant bits, so that `3 · 2^22` times a scale is exact. NaN and 0 for a magnitude that is not finite.
#[inline(always)]
pub(super) fn scale(amax: f32) -> (f32, f32) {
    let s = amax.max(LEAST) * (1.0 / 127.0);
    let s = f32::from_bits((s.to_bits() + 3) & !3);
    if amax.is_finite() {
        (s, 1.0 / s)
    } else {
        (f32::NAN, 0.0)
    }
}

/// The int8 code of `v` under the inverse scale `inv`, in the low byte: nearest, ties to even, -127 to 127.
#[inline(always)]
#[allow(
    clippy::manual_clamp,
    reason = "a NaN takes the bound here, where `clamp` keeps it and its bits would be the code"
)]
pub(super) fn code(v: f32, inv: f32) -> u32 {
    ((v * inv).max(-127.0).min(127.0) + BIAS).to_bits() & 0xff
}

#[inline(always)]
pub(super) fn word(v: [f32; 4], inv: f32) -> u32 {
    code(v[0], inv) | (code(v[1], inv) << 8) | (code(v[2], inv) << 16) | (code(v[3], inv) << 24)
}

/// The four code words of sixteen values `s·A + o`, `A` the int8 values of `a` in value order.
#[cfg(bloomery_nvfp4_mma)]
#[inline(always)]
pub(super) fn words(a: [u32; 4], so: [f32; 2], inv: f32) -> [u32; 4] {
    [
        word(four(a[0], so), inv),
        word(four(a[1], so), inv),
        word(four(a[2], so), inv),
        word(four(a[3], so), inv),
    ]
}

/// How many times its root mean square a block's largest magnitude is past which the block counts as an outlier's
/// ([`over`]). A block's codes are off by `s / sqrt(12)` rms under a scale `s` of a 127th of its largest value, so by a
/// 440th of this ratio relative to the block: past 11 more than the 0.024 a side MXFP8's codes are off by. The ratio is
/// 16 at most, where one value holds the whole block, so a block is never off by more than 0.036.
const PEAK: f32 = 11.0;

/// Whether a block of 256 values of largest magnitude `amax` and sum of squares `squares` counts as an outlier's.
#[inline(always)]
pub(super) fn over(amax: f32, squares: f32) -> bool {
    amax * amax * 256.0 > PEAK * PEAK * squares
}

/// The sum of the squares of four values.
#[inline(always)]
pub(super) fn squares(v: [f32; 4]) -> f32 {
    v[0] * v[0] + v[1] * v[1] + (v[2] * v[2] + v[3] * v[3])
}

/// The sum of the squares of sixteen values `s·A + o`.
#[cfg(bloomery_nvfp4_mma)]
#[inline(always)]
pub(super) fn energy(a: [u32; 4], so: [f32; 2]) -> f32 {
    squares(four(a[0], so))
        + squares(four(a[1], so))
        + (squares(four(a[2], so)) + squares(four(a[3], so)))
}
