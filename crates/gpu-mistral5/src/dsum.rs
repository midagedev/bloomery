//! A block's sum of non-negative `f32` values to about 48 bits without the card's FP64 units.
//!
//! A row norm's reference sums its `f32` squares in `f64` and narrows the mean to `f32`. A consumer
//! card runs FP64 at 1/64 of its FP32 rate, two lanes a clock an SM, so a block that adds its row in
//! `f64` waits on that unit for most of its life. Here a sum is a pair `hi + lo` of `f32`
//! ([`Pair`], the error-free transform of Knuth's two-sum): each add keeps its rounding error in
//! `lo`, so the pair's relative error stays near `2^-44` for a row's few thousand values, and the
//! mean narrowed to `f32` is the `f64` sum's except where that mean lies within `2^-20` of an ulp
//! of a rounding boundary. The last step, one lane's, joins the pair in `f64`.

use cuda_device::float::add_rn_f32;
use cuda_device::warp;

/// An unevaluated sum `hi + lo`, `hi` the sum rounded to `f32`.
#[derive(Clone, Copy)]
pub struct Pair {
    pub hi: f32,
    pub lo: f32,
}

/// `a + b` rounded, and the rounding's error, exactly (no overflow).
#[inline(always)]
fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = add_rn_f32(a, b);
    let bb = add_rn_f32(s, -a);
    let e = add_rn_f32(add_rn_f32(a, -add_rn_f32(s, -bb)), add_rn_f32(b, -bb));
    (s, e)
}

impl Pair {
    /// The sum of three values, in order.
    #[inline(always)]
    pub fn of3(v: [f32; 3]) -> Pair {
        let (s, e) = two_sum(v[0], v[1]);
        let (s, f) = two_sum(s, v[2]);
        Pair {
            hi: s,
            lo: add_rn_f32(e, f),
        }
    }

    /// The sum of two pairs. Symmetric in its arguments bit for bit, so both ends of a butterfly's
    /// exchange hold one value.
    #[inline(always)]
    #[must_use]
    pub fn plus(self, o: Pair) -> Pair {
        let (s, e) = two_sum(self.hi, o.hi);
        let lo = add_rn_f32(add_rn_f32(self.lo, o.lo), e);
        let hi = add_rn_f32(s, lo);
        Pair {
            hi,
            lo: add_rn_f32(lo, -add_rn_f32(hi, -s)),
        }
    }

    /// The warp's 32 pairs summed into every lane (the xor butterfly). Every lane of the warp
    /// calls it.
    #[inline(always)]
    #[must_use]
    pub fn warp_sum(self) -> Pair {
        let step = |p: Pair, lane: u32| {
            p.plus(Pair {
                hi: warp::shuffle_xor_f32(p.hi, lane),
                lo: warp::shuffle_xor_f32(p.lo, lane),
            })
        };
        step(step(step(step(step(self, 16), 8), 4), 2), 1)
    }

    /// The sum in `f64`: one lane's work, at a block's end.
    #[inline(always)]
    pub fn wide(self) -> f64 {
        f64::from(self.hi) + f64::from(self.lo)
    }
}
