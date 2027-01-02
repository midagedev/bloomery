//! What the gates' host transcriptions and bands share about float
//! arithmetic: the unit roundoffs, the `γ(n)` bound on a result that went
//! through `n` roundings, and the warp butterfly whose order our kernels sum
//! 32 lanes in.

/// f32's unit roundoff, 2^-24.
pub const U_F32: f32 = f32::EPSILON / 2.0;

/// f32's unit roundoff as an f64, for a bound computed in f64.
pub const U: f64 = U_F32 as f64;

/// f64's unit roundoff, 2^-53.
pub const U64: f64 = f64::EPSILON / 2.0;

/// BF16's unit roundoff, 2^-8.
pub use crate::act_rule::BF16_REL as U_BF16;

/// `x` rounded to the nearest BF16, ties to even, as an f32.
pub fn bf16_round(x: f32) -> f32 {
    gguf::quant::bf16_bits_to_f32(gguf::quant::fp32_to_bf16_bits(x))
}

/// `γ(n) = n·u / (1 − n·u)` with f32's `u`: the relative bound on a result
/// that went through `n` f32 roundings.
pub fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// The xor butterfly `warp::reduce_sum_f32` runs over 32 lane values (and
/// `warp::shuffle_xor_f64` in f64): for `off` = 16, 8, 4, 2, 1 each lane adds
/// its partner `lane ^ off` to its own value. Lane 0's result.
pub fn butterfly<T: Copy + std::ops::Add<Output = T>>(mut v: [T; 32]) -> T {
    for off in [16, 8, 4, 2, 1] {
        let prev = v;
        for (l, s) in v.iter_mut().enumerate() {
            *s = prev[l] + prev[l ^ off];
        }
    }
    v[0]
}

/// One GEMM epilogue step on the host, bit for bit `bloomery_gpu::gemm`'s
/// `scaled_sum`: `fma(scale, fma(a[1], b[1], a[0]·b[0]), acc)` in F32 while
/// every intermediate stays in the F32 normal range, and otherwise the inner
/// sum (F32 when it stayed in range, else exact) times `scale` plus `acc` as
/// one F64 fused multiply-add (the kernel's `inner * scale + acc` contracts
/// to `fma.rn.f64`), so an intermediate overflow or underflow cannot erase a
/// finite result. A GEMM contract walks its blocks with it (`grouped.rs` module
/// doc, "Range").
#[must_use]
pub fn scaled_sum(a: [f64; 2], b: [f32; 2], scale: f32, acc: f64) -> f64 {
    let first = a[0] as f32 * b[0];
    let inner = (a[1] as f32).mul_add(b[1], first);
    let result = scale.mul_add(inner, acc as f32);
    let inner_in_range = f64::from(a[0] as f32) == a[0]
        && f64::from(a[1] as f32) == a[1]
        && (first.abs() >= f32::MIN_POSITIVE || a[0] == 0.0 || b[0] == 0.0)
        && first.is_finite()
        && (inner.abs() >= f32::MIN_POSITIVE || inner == 0.0)
        && inner.is_finite();
    if inner_in_range
        && f64::from(acc as f32) == acc
        && (result.abs() >= f32::MIN_POSITIVE || (inner == 0.0 && acc == 0.0) || scale == 0.0)
        && result.is_finite()
    {
        f64::from(result)
    } else {
        let inner = if inner_in_range
            && result.is_finite()
            && (result.abs() >= f32::MIN_POSITIVE
                || f64::from(inner) * f64::from(scale) + acc == 0.0)
        {
            f64::from(inner)
        } else {
            a[0] * f64::from(b[0]) + a[1] * f64::from(b[1])
        };
        inner.mul_add(f64::from(scale), acc)
    }
}

/// One head's norm and NeoX turn, in the device rule's sum order.
#[cfg(feature = "gpu")]
#[must_use]
pub fn neox_head<const H: usize, const R: usize>(
    x: &[f32],
    gain: &[f32],
    cs: &[f32],
    eps: f32,
) -> Vec<f32> {
    const { assert!(H >= 64 && H.is_multiple_of(64) && R.is_multiple_of(2) && R <= H) };
    assert_eq!(x.len(), H, "neox_head: input width");
    assert_eq!(gain.len(), H, "neox_head: gain width");
    assert_eq!(cs.len(), R, "neox_head: rope width");
    let warp = |w| {
        butterfly(std::array::from_fn(|l| {
            let (a, b) = bloomery_gpu::rope_neox::owned_pair(H, R, 32 * w + l);
            f64::from(x[a] * x[a]) + f64::from(x[b] * x[b])
        }))
    };
    let sum = (1..H / 64).fold(warp(0), |s, w| s + warp(w));
    let scale = 1.0 / ((sum / H as f64) as f32 + eps).sqrt();
    let mut y: Vec<f32> = x.iter().zip(gain).map(|(&v, &g)| (scale * g) * v).collect();
    for i in 0..R / 2 {
        let (a, b) = (y[i], y[i + R / 2]);
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        y[i] = a.mul_add(c, -(b * s));
        y[i + R / 2] = a.mul_add(s, b * c);
    }
    y
}

/// One head's NORM turn in the device rule, with no norm: pair `(x[2i],
/// x[2i + 1])` turned by `(cs[2i], cs[2i + 1])` as `y0 = x0·c − x1·s`, `y1 = x0·s
/// + x1·c`, each product and each sum rounded on its own (host f32 `*`, `+` and
/// `-` are exactly `mul_rn` and `add_rn`, which rustc never contracts).
#[must_use]
pub fn norm_head<const H: usize>(x: &[f32], cs: &[f32]) -> Vec<f32> {
    const { assert!(H >= 2 && H.is_multiple_of(2)) };
    assert_eq!(x.len(), H, "norm_head: input width");
    assert_eq!(cs.len(), H, "norm_head: rope width");
    let mut y = vec![0.0f32; H];
    for i in 0..H / 2 {
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        y[2 * i] = x0 * c - x1 * s;
        y[2 * i + 1] = x0 * s + x1 * c;
    }
    y
}

/// A 32-value block's largest magnitude over its RMS, at most: a block of
/// one nonzero value, √32 — the crest [`q8_32_rel`] takes.
pub const CREST_MAX_32: f64 = 5.656_854_249_492_381;

/// The error model of a q8 activation of 32 values (scale `d = amax/127`,
/// codes rounded to nearest): each value moves by at most `d/2`, uniformly,
/// so by `d/√12` in RMS, and the block's RMS error over its RMS is
/// `crest/(127·√12)`, at most [`CREST_MAX_32`]`/(127·√12)` = 1.2858e-2. A
/// projection passes that relative error to its output. Every band a gate
/// derives for an input the 32-value quantizers made starts here.
#[must_use]
pub fn q8_32_rel() -> f64 {
    CREST_MAX_32 / (127.0 * 12f64.sqrt())
}

/// The bound on a `k`-term dot with both operands rounded to BF16 and F32
/// accumulation, as a fraction of its terms' absolute sum `Σ|w·x|`.
pub fn bf16_dot_rel(k: usize) -> f64 {
    let u = U_BF16;
    2.0 * u + u * u + gamma(k)
}

/// BF16 operands against exact dequantized rows and the released Q8_0
/// weight/activation representation. KL is over each column's output rows.
pub fn check_mma(tag: &str, (y, x, k): (&[f32], &[f32], usize), w: &[Vec<f32>]) -> bool {
    use crate::prompts::log_softmax;
    use crate::verdict;
    use gguf::quant::quantize_row_q8_0_roundtrip;

    let rows = w.len();
    let mut wq = vec![vec![0.0; k]; rows];
    for (src, dst) in w.iter().zip(&mut wq) {
        quantize_row_q8_0_roundtrip(src, dst);
    }
    let (act, _) = crate::gemm32::host_act(x, k, x.len() / k);
    let xq: Vec<f32> = act
        .codes
        .iter()
        .enumerate()
        .map(|(i, &q)| f32::from(q) * act.d[i / 32])
        .collect();
    let q8_representable = wq.iter().flatten().chain(&xq).all(|v| v.is_finite());
    let mut kl = 0.0f64;
    let mut kl_q8 = 0.0f64;
    let mut worst = 0.0f64;
    let mut band = true;
    let mut err2 = 0.0f64;
    let mut qerr2 = 0.0f64;
    for c in 0..x.len() / k {
        let mut exact = Vec::with_capacity(rows);
        let mut q8 = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut sum = 0.0f64;
            let mut mag = 0.0f64;
            let mut sq = 0.0f64;
            for j in 0..k {
                let term = f64::from(w[r][j]) * f64::from(x[c * k + j]);
                sum += term;
                mag += term.abs();
                sq += f64::from(wq[r][j]) * f64::from(xq[c * k + j]);
            }
            let bound = bf16_dot_rel(k) * mag;
            let err = (f64::from(y[c * rows + r]) - sum).abs();
            band &= err.is_finite() && err <= bound;
            worst = worst.max(if bound > 0.0 { err / bound } else { err });
            err2 += err * err;
            qerr2 += (sq - sum).powi(2);
            exact.push(sum as f32);
            q8.push(sq as f32);
        }
        let p = log_softmax(&exact);
        let q = log_softmax(&y[c * rows..][..rows]);
        let q8 = if q8_representable {
            log_softmax(&q8)
        } else {
            vec![0.0; rows]
        };
        for ((p, q), q8) in p.into_iter().zip(q).zip(q8) {
            kl += p.exp() * (p - q);
            if q8_representable {
                kl_q8 += p.exp() * (p - q8);
            }
        }
    }
    let cols = x.len() / k;
    kl /= cols as f64;
    kl_q8 /= cols as f64;
    // A single dot's L2 error depends on cancellation; KL and the derived band decide acceptance.
    let quality = kl.is_finite()
        && (!q8_representable || (kl_q8.is_finite() && kl.max(0.0) <= kl_q8.max(0.0) + 1e-12));
    let pass = band && quality;
    println!(
        "dense_mma {tag} columns={cols} q8_representable={q8_representable} worst_err_over_band={worst:.6e} \
         kl={kl:.6e} q8_kl={kl_q8:.6e} error_l2={:.6e} q8_error_l2={:.6e} {}",
        err2.sqrt(),
        qerr2.sqrt(),
        verdict(pass)
    );
    pass
}

/// F32 ulps of its largest magnitude one BF16 `m16n8k16` step may move an
/// accumulator by: the sixteen exact products and the accumulator are aligned
/// to the largest exponent and lose up to an ulp each there, and the result
/// loses one as it is rounded. Every term may be cut the same way, so the
/// steps' losses add up in full and do not cancel.
const MMA_STEP_ULPS: f64 = 18.0;

/// The exact dot of the BF16 values `w` and `x`, and how far the tensor cores'
/// F32 sum of it may lie: [`MMA_STEP_ULPS`] of each step's largest magnitude
/// (a product, or the sum before or after the step), the steps in order of K.
/// Both operands are BF16 values, so nothing of their rounding is in it
/// ([`bf16_dot_rel`] is that, and hundreds of times as wide).
#[must_use]
pub fn mma_dot(w: &[f32], x: &[f32]) -> (f64, f64) {
    let (mut sum, mut bound) = (0.0f64, 0.0f64);
    for (w, x) in w.chunks(16).zip(x.chunks(16)) {
        let mut most = sum.abs();
        for (&w, &x) in w.iter().zip(x) {
            let term = f64::from(w) * f64::from(x);
            most = most.max(term.abs());
            sum += term;
        }
        bound += MMA_STEP_ULPS * 2.0 * U * most.max(sum.abs());
    }
    (sum, bound)
}

/// [`mma_dot`] of a dot taken as `parts` equal products of K and added in
/// their order, each addition one f32 rounding.
#[must_use]
pub fn mma_dot_parts(w: &[f32], x: &[f32], parts: usize) -> (f64, f64) {
    let k = w.len() / parts;
    let (mut sum, mut bound) = (0.0f64, 0.0f64);
    for (p, (w, x)) in w.chunks(k).zip(x.chunks(k)).enumerate() {
        let (part, off) = mma_dot(w, x);
        sum += part;
        bound += off;
        if p > 0 {
            bound += U * (sum.abs() + bound);
        }
    }
    (sum, bound)
}

/// Whether every dot of `y` (`[columns][rows]`), the tensor cores' F32 sums of
/// the BF16 rows `w` over the BF16 columns `x` of `k` values in `parts`
/// products, lies within its own [`mma_dot_parts`] bound: the sums themselves,
/// before anything rounds them to BF16.
pub fn check_mma_sums(
    tag: &str,
    (y, x, k): (&[f32], &[f32], usize),
    w: &[Vec<f32>],
    parts: usize,
) -> bool {
    let (mut worst, mut off2, mut bound2, mut sum2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut pass = !y.is_empty() && y.len() == x.len() / k * w.len();
    for (dots, x) in y.chunks_exact(w.len()).zip(x.chunks_exact(k)) {
        for (&dot, w) in dots.iter().zip(w) {
            let (sum, bound) = mma_dot_parts(w, x, parts);
            let off = (f64::from(dot) - sum).abs();
            pass &= off <= bound;
            worst = worst.max(off / bound.max(f64::MIN_POSITIVE));
            off2 += off * off;
            bound2 += bound * bound;
            sum2 += sum * sum;
        }
    }
    println!(
        "mma_sums {tag} columns={} parts={parts} worst_err_over_bound={worst:.3e} \
         rms_err={:.3e} rms_bound={:.3e} {}",
        x.len() / k,
        (off2 / sum2).sqrt(),
        (bound2 / sum2).sqrt(),
        crate::verdict(pass)
    );
    pass
}

/// Values an int8 code line shares a scale of.
const INT8_RUN: usize = 256;

/// What an int8 rounding of a line of values leaves of it, a run of 256: the square of the run's step, a 127th of its
/// largest value, and the sum of its values' squares.
#[must_use]
pub fn int8_runs(v: &[f32]) -> Vec<(f64, f64)> {
    let of = |run: &[f32; INT8_RUN]| {
        let (peak, squares) = run.iter().fold((0.0f64, 0.0f64), |(peak, sum), &v| {
            (peak.max(f64::from(v).abs()), sum + f64::from(v).powi(2))
        });
        ((peak / 127.0).powi(2), squares)
    };
    v.as_chunks::<INT8_RUN>().0.iter().map(of).collect()
}

/// The spread of the dot of a row and a column of int8 codes about the values' own, [`int8_runs`] of either: a code is
/// off by a rounding to nearest, uniform over its step `s`, so by `s² / 12` in variance, which the other line's values
/// weigh. Derived, never measured.
#[must_use]
pub fn int8_sigma(row: &[(f64, f64)], col: &[(f64, f64)]) -> f64 {
    let runs = row.iter().zip(col);
    let v: f64 = runs.map(|((sw, w), (sx, x))| sw * x + sx * w).sum();
    (v / 12.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A BF16 MMA's F32 sum on the host: each step's terms cut toward zero two
    /// bits under an ulp of its largest, the sum cut to 24 bits.
    fn mma_sum(w: &[f32], x: &[f32]) -> f32 {
        let cut = |v: f64, unit: f64| (v / unit).trunc() * unit;
        let unit = |most: f64, bits: i32| 2f64.powi(most.log2().floor() as i32 + 1 - bits);
        let mut sum = 0.0f64;
        for (w, x) in w.chunks(16).zip(x.chunks(16)) {
            let terms: Vec<f64> = (w.iter().zip(x))
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .collect();
            let most = terms.iter().fold(sum.abs(), |m, t| m.max(t.abs()));
            let fine = unit(most, 26);
            let next = terms.iter().map(|&t| cut(t, fine)).sum::<f64>() + cut(sum, fine);
            sum = if next == 0.0 {
                0.0
            } else {
                cut(next, unit(next.abs(), 24))
            };
        }
        sum as f32
    }

    /// The sums' check passes a row in one product and in eight, and refuses
    /// each way a part can go wrong, all of them inside [`bf16_dot_rel`]'s band.
    #[test]
    fn the_sums_check_sees_what_the_operand_band_hides() {
        const K: usize = 10_240;
        const PARTS: usize = 8;
        let mut state = 0x9e37_79b9u32;
        let mut value = |scale: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bf16_round((f64::from(state >> 8) / 8_388_608.0 - 1.0) as f32 * scale)
        };
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..K).map(|_| value(0.05)).collect())
            .collect();
        let x: Vec<f32> = (0..3 * K).map(|_| value(1.7)).collect();
        let dots = |one: &dyn Fn(&[f32], &[f32]) -> f32| -> Vec<f32> {
            (x.as_chunks::<K>().0.iter())
                .flat_map(|x| rows.iter().map(|w| one(w, x)).collect::<Vec<_>>())
                .collect()
        };
        let parted = |keep: &dyn Fn(f32) -> f32, w: &[f32], x: &[f32]| -> f32 {
            (w.chunks(K / PARTS).zip(x.chunks(K / PARTS)))
                .map(|(w, x)| keep(mma_sum(w, x)))
                .fold(0.0, |sum, part| sum + part)
        };
        let whole = dots(&mma_sum);
        let parts = dots(&|w, x| parted(&|v| v, w, x));
        let sums = |y: &[f32], parts| check_mma_sums("host", (y, &x, K), &rows, parts);
        assert!(sums(&whole, 1) && sums(&parts, PARTS));

        let as_bf16 = dots(&|w, x| parted(&bf16_round, w, x));
        let twice = dots(&|w, x| parted(&|v| v, w, x) + mma_sum(&w[K - 16..], &x[K - 16..]));
        let short = dots(&|w, x| parted(&|v| v, &w[..K - 32], &x[..K - 32]));
        for (name, y) in [("as_bf16", &as_bf16), ("twice", &twice), ("short", &short)] {
            assert!(!sums(y, PARTS), "{name} passed the sums' check");
            let hidden =
                (x.as_chunks::<K>().0.iter().zip(y.chunks_exact(rows.len()))).all(|(x, dots)| {
                    rows.iter().zip(dots).all(|(w, &dot)| {
                        let mag: f64 = (w.iter().zip(x))
                            .map(|(&w, &x)| (f64::from(w) * f64::from(x)).abs())
                            .sum();
                        (f64::from(dot) - mma_dot(w, x).0).abs() <= bf16_dot_rel(K) * mag
                    })
                });
            assert!(hidden, "{name} is outside the operand band too");
        }
    }

    #[test]
    fn mma_rejects_undefined_kl() {
        let mut w = vec![vec![0.0; 64]];
        let mut x = vec![0.0; 64];
        w[0][0] = f32::from_bits(0x7f01_0000);
        x[0] = f32::from_bits(0x3ffe_0419);
        let scalar = check_mma(
            "overflow_scalar",
            (&[f32::from_bits(0x7f7f_fc00)], &x, 64),
            &w,
        );
        let rows = check_mma(
            "overflow_rows",
            (&[f32::MAX, 0.0], &[4.0; 64], 64),
            &[vec![2.0f32.powi(120); 64], vec![0.0; 64]],
        );
        assert!(
            !scalar && !rows,
            "undefined KL accepted: scalar={scalar} rows={rows}"
        );
    }

    /// √32 is the crest's bound, and the model's value is the one the
    /// bands' derivations quote.
    #[test]
    fn the_q8_32_error_model() {
        assert!((CREST_MAX_32 * CREST_MAX_32 - 32.0).abs() < 1e-12);
        assert!((q8_32_rel() - 1.2858e-2).abs() < 1e-6, "{}", q8_32_rel());
    }

    /// A host's int8 dots of 64 rows and 8 columns of 2,560 values lie about the exact ones as [`int8_sigma`] says, in RMS
    /// within a tenth, and so do those over a column with a value 30 times the rest in each run, whose codes are off by
    /// 3.2 % of the run. Mutants: the columns' term left out; the step a 255th of the largest value.
    #[test]
    fn int8_dots_lie_as_far_off_as_their_steps_say() {
        const K: usize = 2560;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut line = |spike: bool| -> Vec<f32> {
            (0..K)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let v = (seed >> 40) as f32 / 8_388_608.0 - 1.0;
                    if spike && i % INT8_RUN == 100 {
                        30.0 / 3f32.sqrt()
                    } else {
                        v
                    }
                })
                .collect()
        };
        let coded = |v: &[f32]| -> Vec<f64> {
            let steps = int8_runs(v).into_iter().map(|(s, _)| s.sqrt());
            let runs = v.as_chunks::<INT8_RUN>().0.iter().zip(steps);
            runs.flat_map(|(run, s)| run.iter().map(move |&v| (f64::from(v) / s).round() * s))
                .collect()
        };
        let rows: Vec<Vec<f32>> = (0..64).map(|_| line(false)).collect();
        for spike in [false, true] {
            let (mut z2, mut off2, mut all2) = (0.0f64, 0.0f64, 0.0f64);
            for _ in 0..8 {
                let x = line(spike);
                let (xq, runs) = (coded(&x), int8_runs(&x));
                for (v, q) in x.iter().zip(&xq) {
                    off2 += (f64::from(*v) - q).powi(2);
                    all2 += f64::from(*v).powi(2);
                }
                for w in &rows {
                    let dot = |w: &mut dyn Iterator<Item = f64>,
                               x: &mut dyn Iterator<Item = f64>| {
                        w.zip(x).map(|(w, x)| w * x).sum::<f64>()
                    };
                    let wide = |v: &[f32]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
                    let exact = dot(&mut wide(w).into_iter(), &mut wide(&x).into_iter());
                    let got = dot(&mut coded(w).into_iter(), &mut xq.iter().copied());
                    z2 += ((got - exact) / int8_sigma(&int8_runs(w), &runs)).powi(2);
                }
            }
            let z = (z2 / (64.0 * 8.0)).sqrt();
            assert!((z - 1.0).abs() < 0.1, "spike {spike}: {z}");
            let off = (off2 / all2).sqrt();
            let want = if spike { 0.032 } else { 0.0039 };
            assert!((off / want - 1.0).abs() < 0.03, "spike {spike}: {off}");
        }
    }
}
