//! The f64 reference of a KDA layer with the bounded sigmoid decay, `beta_scale` 1 and no write
//! gate (Kimi K3's and Ling 3.3's), written from llama.cpp's `build_kda_layer`
//! (`src/models/kimi-k3.cpp`, and `build_delta_net_autoregressive` of
//! `src/models/delta-net-base.cpp`) in the graph's order, with the seeded inputs and the measures
//! of the gates that hold a layer to it. The projections are the caller's ([`KdaProjection`]): a
//! family factors its forget and gate ones as its file does.

use bloomery_gpu::linear::{CONV_TAPS, HEAD, RING_ROWS};

use crate::{GateRng, par_map};

/// A layer's two sizes: heads (query/key and value alike) and hidden width.
#[derive(Clone, Copy)]
pub struct Geo {
    pub heads: usize,
    pub embd: usize,
}

impl Geo {
    /// `d_inner`: the width of q, k, v, the gate and the output's input.
    #[must_use]
    pub fn inner(self) -> usize {
        self.heads * HEAD
    }

    /// The joined q·k·v channels.
    #[must_use]
    pub fn channels(self) -> usize {
        3 * self.inner()
    }
}

/// `n` values uniform on `[-lim, lim)`.
pub fn fill(r: &mut GateRng, n: usize, lim: f32) -> Vec<f32> {
    (0..n).map(|_| r.uni(-lim, lim)).collect()
}

/// A weight of `n` values over `k` inputs: uniform with variance `1/k`, so a projection of a unit
/// row is of unit scale.
pub fn weight(r: &mut GateRng, n: usize, k: usize) -> Vec<f32> {
    fill(r, n, (3.0 / k as f32).sqrt())
}

/// The layer's state before the first token: the conv ring holding the three inputs before it, the
/// recurrent state `[head][value][key]` and the tokens' hidden rows.
pub struct Warm {
    /// The conv inputs of positions `p0 - 3 .. p0`, `[3][channels]`.
    pub hist: Vec<f32>,
    /// The conv ring, `[RING_ROWS][channels]`: the history at its slots, the rest random.
    pub ring: Vec<f32>,
    pub state: Vec<f32>,
    /// `[tokens][embd]`.
    pub x: Vec<f32>,
}

impl Warm {
    /// A warm layer at position `p0` with `tokens` rows to run.
    #[must_use]
    pub fn new(geo: Geo, seed: u64, (p0, tokens): (usize, usize)) -> Warm {
        let mut r = GateRng(seed);
        let c = geo.channels();
        let hist = fill(&mut r, (CONV_TAPS - 1) * c, 2.0);
        let mut ring = fill(&mut r, RING_ROWS * c, 2.0);
        for (i, row) in hist.chunks_exact(c).enumerate() {
            let slot = (p0 - (CONV_TAPS - 1) + i) % RING_ROWS;
            ring[slot * c..(slot + 1) * c].copy_from_slice(row);
        }
        Warm {
            hist,
            ring,
            state: fill(&mut r, geo.heads * HEAD * HEAD, 0.5),
            x: fill(&mut r, tokens * geo.embd, 2.0),
        }
    }
}

/// The layer's f32 vectors as the kernels read them.
#[derive(Clone, Copy)]
pub struct KdaVectors<'a> {
    /// `attn_norm`, `[embd]`.
    pub gain: &'a [f32],
    /// `ssm_conv1d_q`, `_k`, `_v`: each `[d][CONV_TAPS]`, oldest tap first.
    pub taps: &'a [Vec<f32>; 3],
    /// `ssm_dt.bias`, `[d]`.
    pub dt: &'a [f32],
    /// `−exp(A_log)`, `[heads]`.
    pub sa: &'a [f32],
    /// `ssm_norm`, `[HEAD]`.
    pub onorm: &'a [f32],
    /// `layer_norm_rms_epsilon`: the norms' and the l2 floor.
    pub eps: f32,
    /// `kda.gate_lower_bound`.
    pub lower_bound: f32,
}

/// A projection the layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdaProjection {
    /// q, k and v of the normed row, one after another.
    Qkv,
    /// The decay's raw rows of the normed row.
    Forget,
    /// β's raw rows of the normed row.
    Beta,
    /// The output gate's rows of the normed row.
    Gate,
    /// The output projection of the gated rows.
    Out,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One dot in f64, four partial sums.
fn dot(w: &[f32], x: &[f64]) -> f64 {
    let mut a = [0.0f64; 4];
    for (wc, xc) in w.as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0) {
        for ((acc, &wv), &xv) in a.iter_mut().zip(wc).zip(xc) {
            *acc += f64::from(wv) * xv;
        }
    }
    (a[0] + a[1]) + (a[2] + a[3])
}

/// `W · x` for the rows of `x.len()` values of `w`, in f64, the rows shared among threads.
#[must_use]
pub fn matvec(w: &[f32], x: &[f64]) -> Vec<f64> {
    let k = x.len();
    par_map(w.len() / k, |r| dot(&w[r * k..(r + 1) * k], x))
}

/// What the reference leaves: the output rows `[tokens][embd]`, the state after the first token and
/// after the last, `[head][value][key]`.
pub struct Ref {
    pub out: Vec<f64>,
    pub first: Vec<f64>,
    pub last: Vec<f64>,
}

/// The layer over the warm tokens in f64, one token at a time (the autoregressive recurrence): norm,
/// the three projections and their convs with SiLU, the decay from the forget projection plus `dt`,
/// times `sa`, β, the l2 norms, the delta step, the output norm times σ(gate), the output projection.
pub fn reference(
    geo: Geo,
    l: &KdaVectors<'_>,
    w: &Warm,
    project: impl Fn(KdaProjection, &[f64]) -> Vec<f64>,
) -> Ref {
    let Geo { heads, embd } = geo;
    let (d, c) = (geo.inner(), geo.channels());
    let eps = f64::from(l.eps);
    // The conv's inputs by position index: the history, then each token's raw projection.
    let mut inputs: Vec<Vec<f64>> = w
        .hist
        .chunks_exact(c)
        .map(|row| row.iter().map(|&v| f64::from(v)).collect())
        .collect();
    let mut st: Vec<f64> = w.state.iter().map(|&v| f64::from(v)).collect();
    let (mut out, mut first) = (Vec::with_capacity(w.x.len()), Vec::new());
    for (t, xt) in w.x.chunks_exact(embd).enumerate() {
        let ms = xt.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / embd as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        let xn: Vec<f64> = xt
            .iter()
            .zip(l.gain)
            .map(|(&v, &g)| f64::from(v) * inv * f64::from(g))
            .collect();
        // q, k and v are three matrices one after another: the rows of the joined weight.
        inputs.push(project(KdaProjection::Qkv, &xn));
        // Each channel's conv over the last four inputs, oldest tap first, then SiLU.
        let span = &inputs[t..t + CONV_TAPS];
        let conv: Vec<f64> = (0..c)
            .map(|ch| {
                let taps = &l.taps[ch / d][(ch % d) * CONV_TAPS..][..CONV_TAPS];
                let acc: f64 = (0..CONV_TAPS)
                    .map(|j| f64::from(taps[j]) * span[j][ch])
                    .sum();
                acc * sigmoid(acc)
            })
            .collect();
        // g1 = (f + dt) · sa; the decay exponent is lb · σ(−g1).
        let f = project(KdaProjection::Forget, &xn);
        let g: Vec<f64> = (0..d)
            .map(|i| {
                let a = (f[i] + f64::from(l.dt[i])) * f64::from(l.sa[i / HEAD]);
                f64::from(l.lower_bound) * sigmoid(-a)
            })
            .collect();
        let beta: Vec<f64> = project(KdaProjection::Beta, &xn)
            .into_iter()
            .map(sigmoid)
            .collect();
        let g2 = project(KdaProjection::Gate, &xn);
        let mut o = vec![0.0f64; d];
        for h in 0..heads {
            let unit = |at: usize| -> Vec<f64> {
                let v = &conv[at..at + HEAD];
                let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(eps);
                v.iter().map(|x| x / n).collect()
            };
            let q: Vec<f64> = unit(h * HEAD)
                .iter()
                .map(|x| x / (HEAD as f64).sqrt())
                .collect();
            let k = unit(d + h * HEAD);
            let v = &conv[2 * d + h * HEAD..2 * d + (h + 1) * HEAD];
            let s = &mut st[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
            // The decay is per key channel: it scales column `kc` of every value row.
            for kc in 0..HEAD {
                let a = g[h * HEAD + kc].exp();
                for vr in 0..HEAD {
                    s[vr * HEAD + kc] *= a;
                }
            }
            for vr in 0..HEAD {
                let row = &mut s[vr * HEAD..(vr + 1) * HEAD];
                let sk: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                let delta = (v[vr] - sk) * beta[h];
                for (a, b) in row.iter_mut().zip(&k) {
                    *a += b * delta;
                }
                o[h * HEAD + vr] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
            }
        }
        // RMS norm over each head's 128 values with `ssm_norm`, times σ of the gate projection.
        let mut gated = vec![0.0f64; d];
        for h in 0..heads {
            let oh = &o[h * HEAD..(h + 1) * HEAD];
            let ms = oh.iter().map(|x| x * x).sum::<f64>() / HEAD as f64;
            let inv = 1.0 / (ms + eps).sqrt();
            for (j, (&ov, &gain)) in oh.iter().zip(l.onorm).enumerate() {
                gated[h * HEAD + j] = ov * inv * f64::from(gain) * sigmoid(g2[h * HEAD + j]);
            }
        }
        out.extend(project(KdaProjection::Out, &gated));
        if t == 0 {
            first = st.clone();
        }
    }
    Ref {
        out,
        first,
        last: st,
    }
}

/// `‖a − b‖₂ / ‖b‖₂` in f64; infinite for another length or a non-finite value.
#[must_use]
pub fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += (f64::from(x) - y).powi(2);
        den += y * y;
    }
    if a.len() != b.len() || !num.is_finite() {
        return f64::INFINITY;
    }
    (num / den.max(f64::MIN_POSITIVE)).sqrt()
}

/// The largest per-token relative L2 of `got` against `want`, rows of `row`; infinite for another
/// length.
#[must_use]
pub fn worst_token(got: &[f32], want: &[f64], row: usize) -> f64 {
    if got.len() != want.len() || got.is_empty() {
        return f64::INFINITY;
    }
    got.chunks(row)
        .zip(want.chunks(row))
        .map(|(g, w)| rel_l2(g, w))
        .fold(0.0, f64::max)
}
