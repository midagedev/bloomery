//! Top-p's cut without summing every candidate's `f64` exponential.
//!
//! The reference normalizes top-p over every top-k survivor (`llama_sample_top_p_impl`): with
//! `top_k = 0` that is one `f64` `exp` per vocabulary entry on every token, about 1 ms at
//! V = 151,936 (issue #1317). The cut only asks, prefix by prefix of the sorted survivors, whether
//! the prefix's mass reaches `top_p`. [`Bracket`] bounds the normalizer from a vectorizable
//! approximation whose error is bounded, and [`keep_bracketed`] answers each prefix from those
//! bounds alone when they decide it. A prefix the bounds cannot decide returns `None`, and the
//! caller sums the reference's normalizer and cuts with [`keep`], so the kept prefix is the one
//! the reference keeps in every case.

use crate::{Candidate, weight};

/// Fewer candidates than this sum the reference's normalizer outright: a top-k list of a few
/// dozen pays more for the survivors' copy than its exponentials cost.
pub(crate) const BRACKET_MIN: usize = 1024;

/// `exp` arguments are clamped here: `e^-700` is a normal `f64`, and every term below it is
/// counted as `e^-700` (an overestimate of at most that much a term).
const FLOOR: f64 = -700.0;

/// `1.5 · 2^52`: adding it rounds an `f64` of magnitude below `2^51` to an integer, which its
/// low mantissa bits hold.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// Relative error of [`exp_approx`] against the real `e^d`, with room to spare: the degree-8
/// Taylor remainder for `|f| <= ln 2 / 2` is below `4.1e-10` of `e^f`, and the reduction and
/// Horner roundings add a few `f64::EPSILON`.
const TERM_REL: f64 = 1e-9;

/// Bounds on the reference's normalizer `Σ weight(c.logit, max, 1.0)`, summed in the order of
/// the candidates: `lo <= norm <= hi`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bracket {
    lo: f64,
    hi: f64,
}

impl Bracket {
    /// Bounds on the normalizer of `cand` about `max`, the largest logit (finite). One pass,
    /// without a library `exp`.
    pub(crate) fn of(cand: &[Candidate], max: f32) -> Self {
        Self::over(cand, |c| f64::from(c.logit - max))
    }

    /// Bounds on `Σ weight(v, max, inv_t)` over a row's logits, in any order of the sum; a NaN
    /// counts as `-inf`.
    pub(crate) fn of_row(row: &[f32], max: f32, inv_t: f64) -> Self {
        Self::over(row, |&v| f64::from(v - max) * inv_t)
    }

    /// `(lo, hi)`.
    pub(crate) fn bounds(self) -> (f64, f64) {
        (self.lo, self.hi)
    }

    #[inline(always)]
    fn over<T>(items: &[T], arg: impl Fn(&T) -> f64) -> Self {
        const LANES: usize = 8;
        let mut acc = [0.0f64; LANES];
        let (blocks, rest) = items.as_chunks::<LANES>();
        for block in blocks {
            for (a, c) in acc.iter_mut().zip(block) {
                *a += exp_approx(arg(c));
            }
        }
        for c in rest {
            acc[0] += exp_approx(arg(c));
        }
        let approx: f64 = acc.iter().sum();
        // Each approximate term is within TERM_REL of its real value, and so is each of the
        // reference's `exp`s (correctly rounded to an ulp); both sums of n positive terms round
        // within n·EPSILON. The clamped terms add at most `e^FLOOR` each to `approx`.
        let n = items.len() as f64;
        let rel = 2.0 * TERM_REL + 2.0 * (n + 8.0) * f64::EPSILON;
        Self {
            lo: approx * (1.0 - rel) - 2.0 * n * FLOOR.exp(),
            hi: approx * (1.0 + rel),
        }
    }
}

/// `e^d` for `d <= 0` (or `-inf`) to within [`TERM_REL`]: `2^k · e^f` with `k` the nearest
/// integer to `d / ln 2` and `|f| <= ln 2 / 2`, `e^f` from its degree-8 Taylor polynomial.
/// Straight-line `f64` arithmetic and integer bit moves, so a loop over it vectorizes.
#[inline(always)]
fn exp_approx(d: f64) -> f64 {
    let x = d.max(FLOOR) * std::f64::consts::LOG2_E;
    let t = x + ROUND;
    let k = t - ROUND;
    let f = (x - k) * std::f64::consts::LN_2;
    // The integer `k` (in -1011..=0) in two's complement, from `t`'s low mantissa bits.
    let ki = t.to_bits().wrapping_sub(ROUND.to_bits()) as i64;
    let scale = f64::from_bits(((ki + 1023) as u64) << 52);
    let p: f64 = 1.0 / 40_320.0;
    let p = p.mul_add(f, 1.0 / 5_040.0);
    let p = p.mul_add(f, 1.0 / 720.0);
    let p = p.mul_add(f, 1.0 / 120.0);
    let p = p.mul_add(f, 1.0 / 24.0);
    let p = p.mul_add(f, 1.0 / 6.0);
    let p = p.mul_add(f, 0.5);
    let p = p.mul_add(f, 1.0);
    let p = p.mul_add(f, 1.0);
    p * scale
}

/// The reference's top-p cut over `surv` (sorted best first): the shortest prefix whose
/// mass, each weight over `norm` accumulated in order, reaches `target`; all of `surv` when
/// none does.
pub(crate) fn keep(surv: &[Candidate], max: f32, target: f64, norm: f64) -> usize {
    reached(surv, max, target, norm).unwrap_or(surv.len())
}

/// The shortest prefix of `surv` whose mass reaches `target`, `None` when none does. A larger
/// `norm` never gives a shorter one: every division and sum rounds monotonically.
pub(crate) fn reached(surv: &[Candidate], max: f32, target: f64, norm: f64) -> Option<usize> {
    let mut mass = 0.0;
    let at = surv.iter().position(|c| {
        mass += weight(c.logit, max, 1.0) / norm;
        mass >= target
    });
    at.map(|i| i + 1)
}

/// [`keep`] decided from the normalizer's bounds alone: `Some` when every prefix up to the cut
/// is decided by them, and then it is the prefix [`keep`] gives with any normalizer inside the
/// bracket; `None` when a prefix's mass sits too close to `target` to tell.
pub(crate) fn keep_bracketed(
    surv: &[Candidate],
    max: f32,
    target: f64,
    b: Bracket,
) -> Option<usize> {
    let mut sum = 0.0;
    for (i, c) in surv.iter().enumerate() {
        sum += weight(c.logit, max, 1.0);
        // `keep`'s mass after i + 1 terms is within (2i + 4)·EPSILON of sum / norm, and `sum`
        // within i·EPSILON of the real sum; the products below round once more each.
        let e = (3.0 * i as f64 + 8.0) * f64::EPSILON;
        if sum * (1.0 - e) >= target * b.hi * (1.0 + e) {
            return Some(i + 1);
        }
        if sum * (1.0 + e) >= target * b.lo * (1.0 - e) {
            return None;
        }
    }
    Some(surv.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cands(logits: &[f32]) -> Vec<Candidate> {
        (0u32..)
            .zip(logits)
            .map(|(id, &logit)| Candidate { id, logit })
            .collect()
    }

    /// A deterministic spread of logits: `n` values from a linear congruential stream mapped
    /// to `[lo, hi)`.
    fn spread(n: usize, lo: f32, hi: f32, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (s >> 40) as f32 / (1u64 << 24) as f32;
                lo + (hi - lo) * u
            })
            .collect()
    }

    #[test]
    fn exp_approx_is_within_its_bound() {
        let mut d = 0.0f32;
        while d > -745.0 {
            let want = f64::from(d).exp();
            let got = exp_approx(f64::from(d));
            if f64::from(d) >= FLOOR {
                assert!(
                    (got - want).abs() <= TERM_REL * want,
                    "d={d} got={got} want={want}"
                );
            } else {
                assert!(got >= want && got <= 2.0 * FLOOR.exp(), "d={d}");
            }
            d -= 0.013_7;
        }
        assert_eq!(exp_approx(0.0), 1.0);
        assert_eq!(exp_approx(f64::NEG_INFINITY), exp_approx(-700.0));
    }

    #[test]
    fn bracket_holds_the_reference_normalizer() {
        for (seed, (lo, hi)) in [
            (1u64, (-20.0, 30.0)),
            (2, (-3.0, 3.0)),
            (3, (-1000.0, 5.0)),
            (4, (0.0, 0.0)),
        ] {
            for n in [1, 7, 8, 9, 1000, 151_936] {
                let mut l = spread(n, lo, hi, seed);
                if n > 3 {
                    l[2] = f32::NEG_INFINITY;
                }
                let c = cands(&l);
                let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let norm: f64 = c.iter().map(|c| weight(c.logit, max, 1.0)).sum();
                let b = Bracket::of(&c, max);
                assert!(
                    b.lo <= norm && norm <= b.hi,
                    "n={n} lo={} norm={norm} hi={}",
                    b.lo,
                    b.hi
                );
                assert!(b.hi - b.lo <= 1e-8 * norm, "n={n}: bracket too wide");
            }
        }
    }

    /// Where the bounds decide, the bracketed cut is the reference's; on rows built to put a
    /// prefix's mass on `target` they must not decide.
    #[test]
    fn bracketed_cut_matches_or_defers() {
        let mut decided = 0;
        for seed in 0..200u64 {
            let l = spread(4096, -12.0, 8.0, seed);
            let c = cands(&l);
            let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let norm: f64 = c.iter().map(|c| weight(c.logit, max, 1.0)).sum();
            let mut surv: Vec<Candidate> =
                c.iter().copied().filter(|c| c.logit >= max - 3.0).collect();
            surv.sort_unstable_by(crate::best_first);
            let b = Bracket::of(&c, max);
            for target in [0.05, 0.5, 0.9, 0.95, 0.99, 0.999_999] {
                let want = keep(&surv, max, target, norm);
                if let Some(got) = keep_bracketed(&surv, max, target, b) {
                    assert_eq!(got, want, "seed={seed} target={target}");
                    decided += 1;
                }
            }
            // A target equal to a prefix's own mass sits on the boundary: deferred.
            let mut mass = 0.0;
            for s in surv.iter().take(3) {
                mass += weight(s.logit, max, 1.0) / norm;
            }
            assert_eq!(keep_bracketed(&surv, max, mass, b), None, "seed={seed}");
        }
        assert!(decided > 1000, "the bounds decided only {decided} cuts");
    }
}
