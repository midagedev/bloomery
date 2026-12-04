// The vision tower kernels' oracle: what the dense-f16 GEMM and the pointwise
// passes of `kernels/gemm.metal` and `kernels/vit.metal` must give, on the host
// and in exact arithmetic (f64). Pure: no Metal here, so its own tests run
// anywhere the gate's body builds.
//
// Two kinds of reference:
//
// - Bounded: the GEMM, LayerNorm and GELU are f32 pipelines whose sum order or
//   transcendental the host does not repeat, so each is compared with the exact
//   f64 value within a bound the oracle derives (below), the f16 rounding of
//   the stored value plus the f32 slack of the pipeline.
// - Bitwise: the rope turn and the position rows are a fixed sequence of f32
//   operations, each rounded on its own (the kernel's file turns contraction
//   off), so the host's f32 operations in the same order give the same bits.
//
// The f16 stored value: a value `y` rounds to the nearest binary16, whose
// error is at most 2^-11 |y| for a normal value and 2^-25 (half the spacing
// 2^-24) for a subnormal one: `f16_bound`.
//
// The GEMM's f32 accumulation: the products of two half values are exact in
// f32, and a sum of k exact terms rounds at most (k - 1) times, each rounding
// at most 2^-24 of a partial sum's magnitude, itself at most the sum of the
// absolute terms: `k 2^-24 sum |w x|`. The residual epilogue adds one rounding
// of the result.

use gguf::quant::{f32_to_f16_bits, half_to_f32};

/// 2^-24, the f32 unit roundoff.
pub const U32: f64 = 1.0 / 16_777_216.0;

/// A deterministic stream of values in [-1, 1).
pub struct Draw(u64);

impl Draw {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    pub fn floats(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.unit() * scale).collect()
    }

    pub fn halves(&mut self, len: usize, scale: f32) -> Vec<u16> {
        (0..len).map(|_| f16_of(self.unit() * scale)).collect()
    }
}

/// The binary16 bits of `x`, round to nearest even.
pub fn f16_of(x: f32) -> u16 {
    f32_to_f16_bits(x)
}

/// The value of binary16 bits, exactly.
pub fn half(bits: u16) -> f64 {
    f64::from(half_to_f32(bits))
}

/// The most a value of magnitude `y` moves when it is stored as binary16.
pub fn f16_bound(y: f64) -> f64 {
    y.abs() * 2f64.powi(-11) + 2f64.powi(-25)
}

/// One output element's exact sum and the sum of its terms' magnitudes.
pub struct Dot {
    pub sum: f64,
    pub abs: f64,
}

/// The dot of a weight row of half bits with exact activation values.
pub fn dot(w: &[u16], x: &[f64]) -> Dot {
    let (mut sum, mut abs) = (0.0, 0.0);
    for (&w, &x) in w.iter().zip(x) {
        let t = half(w) * x;
        sum += t;
        abs += t.abs();
    }
    Dot { sum, abs }
}

/// The f32 accumulation bound of a dot of `k` terms; `resid` is the output's
/// earlier value when the epilogue adds into it (one more rounding).
pub fn gemm_bound(k: usize, d: &Dot, resid: Option<f64>) -> f64 {
    let mut bound = k as f64 * U32 * d.abs;
    if let Some(y0) = resid {
        bound += U32 * (y0.abs() + d.sum.abs() + bound);
    }
    bound
}

/// A LayerNorm row's exact values and the bound each may be off by.
pub struct NormRow {
    pub y: Vec<f64>,
    pub bound: Vec<f64>,
}

/// `y = ((x - mean) / sqrt(var + eps)) gain + bias` in f64, from the f32
/// inputs. The bound: the f16 rounding of the stored value, plus the f32
/// pipeline's slack. The mean is a sum of `dim` terms in f32 (per-thread runs of
/// at most a few dozen terms, then a tree of 8 + 5 adds), whose error is at most
/// 64 u of the largest magnitude A; it moves every centred value alike, so the
/// normalized value moves by at most 64 u A rstd, and the products and the sum
/// of the three rounded steps by 8 u of their magnitudes: `64 u (A rstd + 1)
/// (|g| (|n| + 1) + |b|)` covers both.
pub fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32], eps: f32) -> NormRow {
    let dim = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / dim;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / dim;
    let rstd = 1.0 / (var + f64::from(eps)).sqrt();
    let a = x.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    let mut row = NormRow {
        y: Vec::with_capacity(x.len()),
        bound: Vec::with_capacity(x.len()),
    };
    for i in 0..x.len() {
        let n = (f64::from(x[i]) - mean) * rstd;
        let (g, b) = (f64::from(gain[i]), f64::from(bias[i]));
        let y = n * g + b;
        row.y.push(y);
        row.bound.push(
            f16_bound(y) + 64.0 * U32 * (a * rstd + 1.0) * (g.abs() * (n.abs() + 1.0) + b.abs()),
        );
    }
    row
}

/// `0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x x)))` in f64 of the f32 `x`.
pub fn gelu(x: f32) -> f64 {
    let x = f64::from(x);
    let inner = (2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// The bound of the GELU's stored value: the f16 rounding, and the f32
/// pipeline's slack (the transcendental's few ulps and the six roundings around
/// it, 8 u of `|x| + |y|`).
pub fn gelu_bound(x: f32, y: f64) -> f64 {
    f16_bound(y) + 8.0 * U32 * (f64::from(x).abs() + y.abs())
}

/// The tower's rotary base (`ggml_rope_multi(..., 10000, ...)`).
pub const ROPE_THETA: f32 = 10000.0;

/// Pairs of a head of 72.
pub const PAIRS: usize = 36;

/// The `(cos, sin)` table of an `n_h x n_w` grid in raster order, the CUDA
/// tower's rule (`gpu-vision` `RopeTable72::in_order`) in f32 as llama.cpp's
/// vision rope builds its cache: `theta_scale = theta^(-2/36)`, the angle of pair
/// `k` of an axis the position times `theta_scale^k` by repeated multiplication,
/// the first eighteen pairs on the row, the next eighteen on the column, `cos`
/// and `sin` of the f32 angle correctly rounded. Pair `j` of patch `p` at
/// `[2 (p 36 + j)]`.
pub fn rope_table(n_h: usize, n_w: usize, theta: f32) -> Vec<f32> {
    let theta_scale = f64::from(theta).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
    let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
    for y in 0..n_h {
        for x in 0..n_w {
            for pos in [y, x] {
                let mut angle = pos as f32;
                for _ in 0..PAIRS / 2 {
                    cs.push(f64::from(angle).cos() as f32);
                    cs.push(f64::from(angle).sin() as f32);
                    angle *= theta_scale;
                }
            }
        }
    }
    cs
}

/// The turn of one pair, every op rounded on its own.
pub fn rope_pair(x1: f32, x2: f32, c: f32, s: f32) -> (f32, f32) {
    let (a, b, d, e) = (x1 * c, x2 * s, x2 * c, x1 * s);
    (a - b, d + e)
}

/// bf16 by round-to-nearest-even, widened back to f32.
pub fn bf16_round(v: f32) -> f32 {
    let mut b = v.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return v;
    }
    b = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    f32::from_bits(b & 0xffff_0000)
}

/// One axis of the bilinear resize: the two source indices and the weight of the
/// second.
fn axis(i: usize, dst: usize, src: usize) -> (usize, usize, f32) {
    let scale = if dst > 1 && src > 1 {
        (dst - 1) as f32 / (src - 1) as f32
    } else {
        dst as f32 / src as f32
    };
    let u = i as f32 / scale;
    let last = src as i64 - 1;
    let f = u.floor() as i64;
    let (lo, hi) = (f.clamp(0, last), (f + 1).clamp(0, last));
    let d = (u - lo as f32).clamp(0.0, 1.0);
    (lo as usize, hi as usize, d)
}

/// The position rows of an `n_y x n_x` grid from a `side x side` table of
/// `dim`-value rows, in merge order (groups of 2 x 2 patches in raster order,
/// the patches of a group in raster order), the rule of `gpu-vision`'s
/// `pos_bilinear_ref` before its bf16 rounding; `round` rounds every value to
/// bf16.
pub fn positions(
    table: &[f32],
    side: usize,
    dim: usize,
    (n_y, n_x): (usize, usize),
    round: bool,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_y * n_x * dim);
    for gy in 0..n_y / 2 {
        for gx in 0..n_x / 2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let (y, x) = (gy * 2 + dy, gx * 2 + dx);
                    let (y0, y1, wy) = axis(y, n_y, side);
                    let (x0, x1, wx) = axis(x, n_x, side);
                    for c in 0..dim {
                        let at = |yy: usize, xx: usize| table[(yy * side + xx) * dim + c];
                        let (a, b, cc, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
                        let v = a * (1.0 - wx) * (1.0 - wy)
                            + b * wx * (1.0 - wy)
                            + cc * (1.0 - wx) * wy
                            + d * wx * wy;
                        out.push(if round { bf16_round(v) } else { v });
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle's own conversions: round to nearest even, subnormals kept.
    #[test]
    fn the_f16_conversion_keeps_subnormals_and_ties_to_even() {
        assert_eq!(f16_of(2f32.powi(-20)), 0x0010);
        assert_eq!(f16_of(2f32.powi(-24)), 0x0001);
        assert_eq!(
            f16_of(2f32.powi(-25)),
            0x0000,
            "a tie goes to the even zero"
        );
        assert_eq!(
            f16_of(3.0 * 2f32.powi(-25)),
            0x0002,
            "a tie goes to the even two"
        );
        assert_eq!(half(0x0010), 2f64.powi(-20));
        assert_eq!(f16_of(65504.0), 0x7bff);
    }

    /// A row of a constant normalizes to the bias; a row of two values to the
    /// signs.
    #[test]
    fn layer_norm_of_known_rows() {
        let row = layer_norm(&[3.0; 8], &[2.0; 8], &[0.5; 8], 1e-6);
        assert!(row.y.iter().all(|&y| (y - 0.5).abs() < 1e-12));
        let row = layer_norm(&[1.0, -1.0, 1.0, -1.0], &[1.0; 4], &[0.0; 4], 0.0);
        assert_eq!(row.y, vec![1.0, -1.0, 1.0, -1.0]);
    }

    #[test]
    fn gelu_of_known_values() {
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(10.0) - 10.0).abs() < 1e-9);
        assert!(gelu(-10.0).abs() < 1e-9);
        // ggml's tanh approximation at 1: 0.841192...
        assert!((gelu(1.0) - 0.841_191_990_1).abs() < 1e-8);
    }

    /// Patch (0, 0) turns by angle zero; the table is `(cos, sin) = (1, 0)`
    /// for every pair there, and a pair turned by it is unchanged.
    #[test]
    fn the_rope_table_starts_at_the_identity() {
        let cs = rope_table(2, 3, ROPE_THETA);
        assert_eq!(cs.len(), 6 * 2 * PAIRS);
        assert!(cs[..2 * PAIRS].chunks(2).all(|p| p == [1.0, 0.0]));
        assert_eq!(rope_pair(0.25, -0.5, 1.0, 0.0), (0.25, -0.5));
        assert_eq!(rope_pair(1.0, 0.0, 0.0, 1.0), (0.0, 1.0));
    }

    /// A grid the size of the table takes the table's own rows, reordered into
    /// merge order.
    #[test]
    fn positions_of_a_matching_grid_are_the_table_rows_in_merge_order() {
        let side = 4;
        let table: Vec<f32> = (0..side * side * 2).map(|i| i as f32).collect();
        let rows = positions(&table, side, 2, (side, side), false);
        // Merge row 1 is patch (0, 1); row 2 is patch (1, 0); row 4 is patch (0, 2).
        assert_eq!(&rows[2..4], &table[2..4]);
        assert_eq!(&rows[4..6], &table[(side) * 2..side * 2 + 2]);
        assert_eq!(&rows[8..10], &table[4..6]);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(
            bf16_round(f32::from_bits(0x3f80_8000)),
            1.0,
            "a tie goes to even"
        );
        assert_eq!(
            bf16_round(f32::from_bits(0x3f81_8000)),
            f32::from_bits(0x3f82_0000)
        );
    }
}
