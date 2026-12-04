//! The vision attention gate's oracle: the inputs, the exact attention of
//! their f16 values in f64, and the error the kernel is allowed.
//!
//! The kernel reads f16 `q`, `k` and `v`, accumulates scores in f32, rounds each
//! softmax weight to f16 for the value product and stores f16. Against the exact
//! attention of the same f16 inputs its error per output value is therefore
//! bounded by (`vmax` is the largest `|v|` of the head, `o` the output):
//!
//! - the weights' rounding: each `p_j` is off by at most `2^-11 p_j` (f16 has 11
//!   significant bits), plus `2^-18` of it for the fast `exp2`; the output
//!   `sum p_j v_j / l` moves by at most `(2^-11 + 2^-18) vmax`;
//! - the stored value's rounding: `2^-11 |o| <= 2^-11 vmax`;
//! - the f32 sums over `n` keys: at most `(n + 8) 2^-24` of the sum of the
//!   absolute terms, which is at most `vmax` after the division by `l`.
//!
//! [`bound`] is their sum. A value outside it is the kernel's, not rounding's.

use gguf::quant::{f32_to_f16_bits, half_to_f32};

/// How wide the scores spread: the queries and keys are uniform in
/// `[-amplitude, amplitude)`, so a score has a standard deviation of
/// `amplitude^2 / 3` (the score is scaled by `1 / sqrt(head)` and sums `head`
/// products of variance `amplitude^4 / 9`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spread {
    /// Scores of standard deviation 3: a few keys dominate a row.
    Typical,
    /// Scores of standard deviation 0.0008: every weight is about `1 / n`, the sum
    /// of `n` equal terms.
    Flat,
    /// Scores of standard deviation 21: one key outweighs the rest, and most weights
    /// underflow f16.
    Peaked,
}

impl Spread {
    fn amplitude(self) -> f32 {
        match self {
            Self::Typical => 3.0,
            Self::Flat => 0.05,
            Self::Peaked => 8.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Typical => "spread",
            Self::Flat => "flat",
            Self::Peaked => "peaked",
        }
    }
}

/// `n` rows of `heads * head` f16 values for each of q, k and v (bits), row
/// major.
pub struct Rows {
    pub n: usize,
    pub heads: usize,
    pub head: usize,
    pub q: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

/// A deterministic stream of values in `[-1, 1)`.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

impl Rows {
    /// The inputs of one scene: the queries and keys at the spread's amplitude, the
    /// values in `[-1, 1)`.
    #[must_use]
    pub fn draw(n: usize, heads: usize, head: usize, spread: Spread, seed: u64) -> Self {
        let mut draw =
            Draw(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0xff51_afd7_ed55_8ccd) ^ n as u64);
        let len = n * heads * head;
        let mut part = |amplitude: f32| -> Vec<u16> {
            (0..len)
                .map(|_| f32_to_f16_bits(draw.next() * amplitude))
                .collect()
        };
        let q = part(spread.amplitude());
        let k = part(spread.amplitude());
        let v = part(1.0);
        Self {
            n,
            heads,
            head,
            q,
            k,
            v,
        }
    }

    /// The row width.
    #[must_use]
    pub fn width(&self) -> usize {
        self.heads * self.head
    }
}

/// The rows an accuracy check reads: every row when there are few, else the
/// rows at the edges of the row blocks of every size the kernel takes (8, 16,
/// 32, 64), the last rows, and a deterministic spread of the rest.
#[must_use]
pub fn sample_rows(n: usize) -> Vec<usize> {
    if n <= 300 {
        return (0..n).collect();
    }
    let mut rows = vec![
        0,
        1,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        n - 1,
        n - 2,
        n - 9,
        n - 17,
        n - 33,
    ];
    let mut draw = Draw(0xd1b5_4a32_d192_ed03 ^ n as u64);
    for _ in 0..110 {
        rows.push(((draw.next() + 1.0) * 0.5 * n as f32) as usize % n);
    }
    rows.retain(|r| *r < n);
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// The exact attention of `rows`' f16 values, in f64, of the rows `sample`
/// names: `[sample][head][value]`. The scale is `1 / sqrt(head)`.
#[must_use]
pub fn exact(rows: &Rows, sample: &[usize]) -> Vec<f64> {
    let (n, heads, head) = (rows.n, rows.heads, rows.head);
    let width = rows.width();
    let decode =
        |bits: &[u16]| -> Vec<f64> { bits.iter().map(|b| f64::from(half_to_f32(*b))).collect() };
    let (q, k, v) = (decode(&rows.q), decode(&rows.k), decode(&rows.v));
    let scale = 1.0 / (head as f64).sqrt();
    let mut out = vec![0f64; sample.len() * width];
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let work = sample.len() * heads;
    let per = work.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_at, chunk) in out.chunks_mut(per * head).enumerate() {
            let (q, k, v) = (&q, &k, &v);
            scope.spawn(move || {
                let mut scores = vec![0f64; n];
                for (i, dst) in chunk.chunks_mut(head).enumerate() {
                    let pair = chunk_at * per + i;
                    let (s, h) = (pair / heads, pair % heads);
                    let qrow = &q[sample[s] * width + h * head..][..head];
                    let mut top = f64::NEG_INFINITY;
                    for (j, score) in scores.iter_mut().enumerate() {
                        let krow = &k[j * width + h * head..][..head];
                        *score = scale * qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f64>();
                        top = top.max(*score);
                    }
                    let mut sum = 0f64;
                    dst.fill(0.0);
                    for (j, score) in scores.iter().enumerate() {
                        let w = (score - top).exp();
                        sum += w;
                        let vrow = &v[j * width + h * head..][..head];
                        for (d, x) in dst.iter_mut().zip(vrow) {
                            *d += w * x;
                        }
                    }
                    for d in dst.iter_mut() {
                        *d /= sum;
                    }
                }
            });
        }
    });
    out
}

/// The largest `|v|` of each head over every key and value.
#[must_use]
pub fn vmax(rows: &Rows) -> Vec<f64> {
    let width = rows.width();
    (0..rows.heads)
        .map(|h| {
            (0..rows.n)
                .flat_map(|j| rows.v[j * width + h * rows.head..][..rows.head].iter())
                .map(|b| f64::from(half_to_f32(*b)).abs())
                .fold(0.0, f64::max)
        })
        .collect()
}

/// The error the kernel is allowed on a value of a head whose largest `|v|`
/// is `vmax`, over `n` keys (the module's derivation).
#[must_use]
pub fn bound(n: usize, vmax: f64) -> f64 {
    let weights = 2f64.powi(-11) + 2f64.powi(-18);
    let stored = 2f64.powi(-11);
    let sums = (n as f64 + 8.0) * 2f64.powi(-24);
    (weights + stored + sums) * vmax
}

/// How far the kernel's output is from the exact attention, over the sampled
/// rows.
pub struct Fit {
    /// The largest `|error| / bound` of any value: at most 1 passes.
    pub worst: f64,
    /// Where it is: sample row, head, value.
    pub at: (usize, usize, usize),
    /// The largest absolute error.
    pub max_abs: f64,
    /// Values compared.
    pub values: usize,
}

/// The kernel's output (`out`, `out_stride` elements a row, f16 bits) against the
/// exact attention of the sampled rows, for the heads `heads` names.
pub fn fit(
    rows: &Rows,
    sample: &[usize],
    exact: &[f64],
    out: &[u16],
    out_stride: usize,
    heads: &[usize],
) -> Result<Fit, String> {
    let (n, head) = (rows.n, rows.head);
    let width = rows.width();
    let vmax = vmax(rows);
    let mut fit = Fit {
        worst: 0.0,
        at: (0, 0, 0),
        max_abs: 0.0,
        values: 0,
    };
    for (s, &row) in sample.iter().enumerate() {
        for &h in heads {
            let allowed = bound(n, vmax[h]);
            for d in 0..head {
                let got = f64::from(half_to_f32(out[row * out_stride + h * head + d]));
                let want = exact[s * width + h * head + d];
                if !got.is_finite() {
                    return Err(format!(
                        "n={n} row {row} head {h} value {d} is {got}, the exact attention {want}"
                    ));
                }
                let err = (got - want).abs();
                let ratio = err / allowed;
                if ratio > fit.worst {
                    fit.worst = ratio;
                    fit.at = (row, h, d);
                }
                fit.max_abs = fit.max_abs.max(err);
                fit.values += 1;
            }
        }
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two keys of equal score weigh 1/2 each: the output is the mean of the two
    /// value rows, and a key far above the other takes the whole weight.
    #[test]
    fn exact_attention_of_two_keys() {
        let bits = |xs: &[f32]| xs.iter().map(|x| f32_to_f16_bits(*x)).collect::<Vec<u16>>();
        let rows = Rows {
            n: 2,
            heads: 1,
            head: 8,
            q: bits(&[0.0; 16]),
            k: bits(&[1.0; 16]),
            v: bits(&[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0,
            ]),
        };
        let out = exact(&rows, &[0, 1]);
        for d in 0..8 {
            let want =
                (f64::from(half_to_f32(rows.v[d])) + f64::from(half_to_f32(rows.v[8 + d]))) / 2.0;
            assert!(
                (out[d] - want).abs() < 1e-12,
                "row 0 value {d}: {} vs {want}",
                out[d]
            );
            assert!((out[8 + d] - want).abs() < 1e-12, "row 1 value {d}");
        }
        // Row 0's query now matches key 0 far more than key 1.
        let mut peaked = rows;
        peaked.q = bits(&[
            40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]);
        peaked.k = bits(&[
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
        ]);
        let out = exact(&peaked, &[0]);
        for (d, got) in out.iter().enumerate().take(8) {
            let first = f64::from(half_to_f32(peaked.v[d]));
            assert!((got - first).abs() < 1e-12, "value {d}: {got} vs {first}");
        }
    }

    /// The sample holds the block edges and the last rows of a long scene, once
    /// each, in order, and every row of a short one.
    #[test]
    fn sample_rows_cover_edges() {
        assert_eq!(sample_rows(5), vec![0, 1, 2, 3, 4]);
        let rows = sample_rows(3520);
        for edge in [0, 31, 32, 63, 64, 3519, 3518, 3511] {
            assert!(rows.contains(&edge), "row {edge} is sampled");
        }
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert!(rows.len() > 100);
    }

    /// The bound grows with the key count and scales with `vmax`.
    #[test]
    fn bound_grows_with_keys() {
        assert!(bound(3520, 1.0) > bound(100, 1.0));
        assert!((bound(100, 2.0) - 2.0 * bound(100, 1.0)).abs() < 1e-15);
        assert!(bound(3520, 1.0) < 2e-3);
    }
}
