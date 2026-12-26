//! The f64 rules of a roped k-pool selector's pool and score passes, each with the band the
//! kernels' f32 arithmetic is held to, and the seeded inputs of the gates that hold them
//! (`gate_hy4_dsa`, `gate_ling33_kernels`). What a family's selector changes is an argument: the
//! pooled key's norm ([`IndexNorm`]), the rope table's base, the query heads, the pools a row
//! sees.

use bloomery_gpu::kpool::DIM;
use bloomery_gpu::latent::{INDEX_HEAD, INDEX_ROW, POOL, ROT};
use gguf::quant::{f32_to_f16_bits, half_to_f32};

use crate::rounding::{U, gamma};

/// The tensor-core dot's bound in units of `U` times its products' magnitude [derived,
/// `gate_glm_sel`'s `TC_UNITS`]: one k-step errs by at most 36u of its addends' magnitude,
/// eight k-steps a head.
const TC_UNITS: f64 = 288.0;
/// The pool and score bands' margin over their derived f32 distance.
const MARGIN: f64 = 2.0;

/// Roundings one head's weighted term meets in the score's head sum at `heads` heads: a product
/// and the fused multiply-adds along its lane group of eight, then three butterfly levels.
fn head_sum_roundings(heads: usize) -> usize {
    heads / 8 + 3
}

/// Half an f16 ulp at magnitude `x` (subnormals included).
#[must_use]
pub fn half_ulp_f16(x: f64) -> f64 {
    let x = x.abs();
    if x < 2f64.powi(-14) {
        2f64.powi(-25)
    } else {
        2f64.powi(x.log2().floor() as i32 - 11)
    }
}

/// The f16 `b`, exact.
#[must_use]
pub fn widen(b: u16) -> f64 {
    f64::from(half_to_f32(b))
}

/// `|got − want|` over half an f16 ulp and `band`, infinite when `got` is NaN: at most 1 for a
/// value the kernel wrote.
#[must_use]
pub fn f16_over_band(got: u16, want: f64, band: f64) -> f64 {
    let got = widen(got);
    let e = (got - want).abs();
    if e.is_nan() {
        return f64::INFINITY;
    }
    e / (band + half_ulp_f16(got.abs().max(want.abs()) * (1.0 + 1e-3)))
}

/// A 64-bit LCG (Knuth's MMIX constants); the high 24 bits as a unit float.
pub struct Lcg(pub u64);

impl Lcg {
    /// The next state.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// `n` values uniform on `[lo, hi)`.
    pub fn fill(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| lo + (hi - lo) * self.unit()).collect()
    }
    /// [`Lcg::fill`] rounded to f16.
    pub fn f16(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u16> {
        self.fill(n, lo, hi)
            .into_iter()
            .map(f32_to_f16_bits)
            .collect()
    }
}

/// `ctx` rows of an indexer's rope table at `base`: row `p` the 32 pairs `[cos θ_i, sin θ_i]` of
/// `θ_i = p · base^(−2i/64)`, each rounded to f32 once; no `base` writes cos 1 and sin 0
/// everywhere.
#[must_use]
pub fn rope_rows(ctx: usize, base: Option<f64>) -> Vec<f32> {
    let mut out = Vec::with_capacity(ctx * ROT);
    for p in 0..ctx {
        for i in 0..ROT / 2 {
            match base {
                None => out.extend([1.0f32, 0.0]),
                Some(base) => {
                    let th = p as f64 * base.powf(-2.0 * i as f64 / ROT as f64);
                    out.extend([th.cos() as f32, th.sin() as f32]);
                }
            }
        }
    }
    out
}

/// How many values of `a` and `b` differ, the longer one's rest counted.
#[must_use]
pub fn diff_u16(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// The norm of a pooled key.
#[derive(Clone, Copy)]
pub enum IndexNorm<'a> {
    /// ggml's RMS norm with a gain.
    Rms { gain: &'a [f32] },
    /// A LayerNorm with a weight and a bias.
    Layer { w: &'a [f32], b: &'a [f32] },
}

/// The inputs of one pool launch beside the index rows and the counts.
#[derive(Clone, Copy)]
pub struct PoolIn<'a> {
    pub ape: &'a [f32],
    pub norm: IndexNorm<'a>,
    pub table: &'a [f32],
    pub eps: f32,
    pub ctx: usize,
}

/// What [`pool_ref`] leaves out: a clause's mutants.
#[derive(Clone, Copy, PartialEq)]
pub enum PoolMut {
    Base,
    /// The gate's position bias.
    NoApe,
    /// The softmax weights.
    PlainMean,
    /// The turn at the pool's first position: at its last instead.
    TurnLast,
    /// The norm's scale.
    NoNorm,
    /// The LayerNorm's mean.
    NoCentre,
    /// The LayerNorm's bias.
    NoBias,
}

/// The f64 rule of pool `j` over `cache` (`[ring][INDEX_ROW]` f16, position `p` in slot `p mod
/// ring`) and each value's band before its f16 rounding: twice the f32 arithmetic's derived
/// distance (module doc of `latent`'s pool: the exponentials' 2 ulps and their arguments'
/// roundings, the weights' and the sum's roundings; the norm's centre and scale errors from the
/// pool's; the turn's two products and add).
#[must_use]
pub fn pool_ref(cache: &[u16], p: &PoolIn<'_>, j: usize, mu: PoolMut) -> (Vec<f64>, Vec<f64>) {
    let ring = cache.len() / INDEX_ROW;
    let row = |i: usize| &cache[((POOL * j + i) % ring) * INDEX_ROW..][..INDEX_ROW];
    let mut pv = vec![0.0f64; INDEX_HEAD];
    let mut pe = vec![0.0f64; INDEX_HEAD];
    for d in 0..INDEX_HEAD {
        let k: Vec<f64> = (0..POOL).map(|i| widen(row(i)[d])).collect();
        let kmax = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if mu == PoolMut::PlainMean {
            pv[d] = k.iter().sum::<f64>() / POOL as f64;
            continue;
        }
        let z: Vec<f64> = (0..POOL)
            .map(|i| {
                let a = if mu == PoolMut::NoApe {
                    0.0
                } else {
                    f64::from(p.ape[i * INDEX_HEAD + d])
                };
                widen(row(i)[INDEX_HEAD + d]) + a
            })
            .collect();
        let mx = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let s: f64 = e.iter().sum();
        pv[d] = e.iter().zip(&k).map(|(e, k)| e * k).sum::<f64>() / s;
        let eps_max = z
            .iter()
            .map(|v| 4.0 * U + U * (v.abs() + mx.abs() + (v - mx).abs()))
            .fold(0.0f64, f64::max);
        pe[d] = (2.0 * eps_max + 9.0 * U) * kmax;
    }
    let (mut y, mut ye) = norm_ref((pv, pe), p, mu);
    let at_pos = if mu == PoolMut::TurnLast {
        POOL * j + POOL - 1
    } else {
        POOL * j
    };
    let tab = &p.table[at_pos * ROT..][..ROT];
    for i in 0..ROT / 2 {
        let at = INDEX_HEAD - ROT + 2 * i;
        let (c, sn) = (f64::from(tab[2 * i]), f64::from(tab[2 * i + 1]));
        let (a, b) = (y[at], y[at + 1]);
        let (ea, eb) = (ye[at], ye[at + 1]);
        y[at] = a * c - b * sn;
        y[at + 1] = a * sn + b * c;
        ye[at] = c.abs() * ea + sn.abs() * eb + 2.0 * U * ((a * c).abs() + (b * sn).abs());
        ye[at + 1] = sn.abs() * ea + c.abs() * eb + 2.0 * U * ((a * sn).abs() + (b * c).abs());
    }
    let band = ye.iter().map(|e| MARGIN * e).collect();
    (y, band)
}

/// The norm of the pooled key `pv`, whose values the kernel holds within `pe`: the normed values
/// and their f32 distance.
fn norm_ref(
    (mut pv, mut pe): (Vec<f64>, Vec<f64>),
    p: &PoolIn<'_>,
    mu: PoolMut,
) -> (Vec<f64>, Vec<f64>) {
    let n = INDEX_HEAD as f64;
    let (w, bias) = match p.norm {
        IndexNorm::Rms { gain } => (gain, None),
        IndexNorm::Layer { w, b } => {
            if mu != PoolMut::NoCentre {
                // The mean's cast and each value's distance, then the difference's rounding.
                let mean = pv.iter().sum::<f64>() / n;
                let em = pe.iter().sum::<f64>() / n + U * mean.abs();
                for (v, e) in pv.iter_mut().zip(&mut pe) {
                    *v -= mean;
                    *e += em + U * v.abs();
                }
            }
            (w, (mu != PoolMut::NoBias).then_some(b))
        }
    };
    let s2: f64 = pv.iter().map(|v| v * v).sum();
    let s = if mu == PoolMut::NoNorm {
        1.0
    } else {
        1.0 / (s2 / n + f64::from(p.eps)).sqrt()
    };
    let mean_rel = 2.0 * pv.iter().zip(&pe).map(|(v, e)| v.abs() * e).sum::<f64>() / s2 + 2.0 * U;
    let ds = 0.5 * (mean_rel + U) + 2.0 * U;
    (0..INDEX_HEAD)
        .map(|d| {
            let g = f64::from(w[d]);
            let y = pv[d] * s * g;
            let e = g.abs() * s * (pe[d] + pv[d].abs() * ds) + 2.0 * U * y.abs();
            match bias {
                None => (y, e),
                Some(b) => {
                    let y = y + f64::from(b[d]);
                    (y, e + U * y.abs())
                }
            }
        })
        .unzip()
}

/// The split of one query value the kernel makes: `hi = f16(q)`, `lo = f16(q − hi)`, each
/// widened back.
fn split(q: f32) -> (f32, f32) {
    let hi = half_to_f32(f32_to_f16_bits(q));
    let lo = half_to_f32(f32_to_f16_bits(q - hi));
    (hi, lo)
}

/// One NORM pair turned as the kernels' `rope_pair_rn` turns it: `x0·c − x1·s` and `x0·s +
/// x1·c`, every product and sum rounded on its own (the host never fuses them).
fn turn(x0: f32, x1: f32, c: f32, s: f32) -> (f32, f32) {
    (x0 * c - x1 * s, x0 * s + x1 * c)
}

/// What [`score_ref`] changes: a clause's mutants.
#[derive(Clone, Copy, PartialEq)]
pub enum ScoreMut {
    Base,
    /// The query as it comes, unturned.
    NoTurn,
    /// The weights scaled by `1/√128`.
    Scale128,
    /// Head `h` weighted by head `h + 1`'s weight.
    NextHead,
    /// The negative dots, kept.
    NoRelu,
}

/// One row's f64 scores over its pools, and the band per pool.
pub struct ScoreRef {
    pub score: Vec<f64>,
    pub band: Vec<f64>,
}

/// The inputs of a roped score launch: token `t`'s value `i` of the query at `i · tokens + t`
/// (the gemvs' layout), its weight of head `h` at `h · tokens + t`.
#[derive(Clone, Copy)]
pub struct ScoreIn<'a> {
    pub q: &'a [f32],
    pub w: &'a [f32],
    pub tokens: usize,
    pub heads: usize,
    pub table: &'a [f32],
    pub keys: &'a [u16],
    pub scale: f32,
}

/// Token `t` of `a` at live count `c`, over the first `n` pools of its keys: the f64 rule (the
/// query turned in f64 at position `c − 1` by the table's f32 cos and sin, the weights scaled
/// in f32 as the kernel does, `relu`, the sum exact) and its band — `gate_glm_sel`'s
/// tensor-core band over the kernel's own turned and split query, its split's distance to
/// its turned f32 query, and that query's distance to the f64 turn (two products and an add
/// a value), each carried by `|w_h|`, then the head sum's roundings.
#[must_use]
pub fn score_ref(a: &ScoreIn<'_>, t: usize, c: usize, n: usize, mu: ScoreMut) -> ScoreRef {
    let &ScoreIn {
        q,
        w,
        tokens,
        heads,
        table,
        keys,
        scale,
    } = a;
    let tab = &table[(c - 1) * ROT..][..ROT];
    // Per value: the kernel's turned f32 query's split, the f64 turned query, and the
    // turn's f32 distance bound.
    let mut sp = vec![[0.0f64; 4]; heads * DIM];
    for h in 0..heads {
        let at = |i: usize| q[(h * DIM + i) * tokens + t];
        for i in 0..DIM {
            sp[h * DIM + i] = [0.0, 0.0, f64::from(at(i)), 0.0];
        }
        for i in 0..ROT / 2 {
            let d = DIM - ROT + 2 * i;
            let (x0, x1) = (at(d), at(d + 1));
            let (cs, sn) = (tab[2 * i], tab[2 * i + 1]);
            if mu != ScoreMut::NoTurn {
                let (c64, s64) = (f64::from(cs), f64::from(sn));
                let (a, b) = (f64::from(x0), f64::from(x1));
                sp[h * DIM + d][2] = a * c64 - b * s64;
                sp[h * DIM + d + 1][2] = a * s64 + b * c64;
                let m = (a * c64).abs() + (b * s64).abs();
                let m1 = (a * s64).abs() + (b * c64).abs();
                sp[h * DIM + d][3] = 2.0 * U * m;
                sp[h * DIM + d + 1][3] = 2.0 * U * m1;
            }
        }
        // The kernel's own f32 turn, then its split.
        for i in 0..DIM {
            let y = if i >= DIM - ROT {
                let pi = (i - (DIM - ROT)) / 2;
                let d = DIM - ROT + 2 * pi;
                let (y0, y1) = turn(at(d), at(d + 1), tab[2 * pi], tab[2 * pi + 1]);
                if i == d { y0 } else { y1 }
            } else {
                at(i)
            };
            let (hi, lo) = split(y);
            sp[h * DIM + i][0] = f64::from(hi);
            sp[h * DIM + i][1] = f64::from(lo);
            // The split's distance to the kernel's f32 query joins the turn's.
            sp[h * DIM + i][3] += (f64::from(y) - f64::from(hi) - f64::from(lo)).abs();
        }
    }
    let sc = if mu == ScoreMut::Scale128 {
        1.0 / 128f32.sqrt()
    } else {
        scale
    };
    let w64: Vec<f64> = (0..heads)
        .map(|h| {
            let hh = if mu == ScoreMut::NextHead {
                (h + 1) % heads
            } else {
                h
            };
            f64::from(w[hh * tokens + t] * sc)
        })
        .collect();
    let mut out = ScoreRef {
        score: Vec::with_capacity(n),
        band: Vec::with_capacity(n),
    };
    let hs = gamma(head_sum_roundings(heads));
    for j in 0..n {
        let k: Vec<f64> = keys[j * DIM..(j + 1) * DIM]
            .iter()
            .map(|&b| widen(b))
            .collect();
        let (mut s, mut kb, mut smag) = (0.0f64, 0.0f64, 0.0f64);
        for (h, &wh) in w64.iter().enumerate() {
            let (mut exact, mut tc, mut p, mut rep) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&[hi, lo, q64, e], &kv) in sp[h * DIM..(h + 1) * DIM].iter().zip(&k) {
                exact += q64 * kv;
                tc += (hi + lo) * kv;
                p += (hi * kv).abs() + (lo * kv).abs();
                rep += e * kv.abs();
            }
            let act = if mu == ScoreMut::NoRelu {
                exact
            } else {
                exact.max(0.0)
            };
            s += wh * act;
            smag += wh.abs() * act.abs();
            kb += wh.abs() * (TC_UNITS * U * p + 2.0 * U * tc.abs() + rep);
        }
        out.score.push(s);
        out.band.push(MARGIN * ((1.0 + hs) * kb + hs * smag));
    }
    out
}
