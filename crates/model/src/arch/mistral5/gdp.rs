//! One `M` sublayer of Mistral 5 Nano ("NemoChonk"): the Gated DeltaProduct (GDP) mixer, as host
//! reference math. The card body is gated against this file's taps; the file itself is checked
//! against the reference implementation's own functions (`tools/ref/mistral5/gdp_ref.py`, fixture
//! `tests/mistral5_gdp_fixture.bin`).
//!
//! # The math
//!
//! The authority is Mistral's vLLM fork (commit 16916ca), `models/mistral/mistral_large5/nvidia/gdp.py`
//! `MistralGDPAttention.forward` (1526-1573) and the FLA recurrence it calls
//! (`third_party/flash_linear_attention/ops/fused_recurrent.py:123-150`). Per token `x` (the block's
//! normed mixer input, `dim` values):
//!
//! ```text
//! q, k, v, z   = x Wq^T, x Wk^T, x Wv^T, x Wo_gate^T      k and v carry `steps` rows per head
//! decay, b     = x W_decay^T, x W_beta^T                  heads and heads * steps logits
//! q, k, v      = silu(causal_conv(q | k | v))             depthwise, `conv_taps` taps, no bias
//! g[h]         = -exp(A_log[h]) * softplus(decay[h] + dt_bias[h])        (floor: max(g, floor))
//! beta[h][j]   = sigmoid(b[h][j])
//! S[h]        *= exp(g[h])                                the decay, once per token
//! for j in 0..steps:                                      the Householder updates, in order
//!     kj       = l2(k[h][j])                              x / sqrt(sum(x * x) + 1e-6)
//!     S[h]    += beta[h][j] * (v[h][j] - S[h] kj) kj^T    S[h] is [v_dim][qk_dim]
//! o[h]         = S[h] (l2(q[h]) / sqrt(qk_dim))           the state is read after the last update
//! o            = rms_norm_per_head(o * silu(z)) * o_norm  group of `v_dim`, eps `norm_eps`
//! y            = o Wo^T
//! ```
//!
//! The reference's prompt pass expands each token into `steps` sub-tokens of the FLA gated delta
//! rule (`_expand_householder_updates`: the decay on the first, zero log-decay on the rest, `q`
//! only on the last) and its decode kernel applies the three updates natively; the two are the
//! same arithmetic in the same order, and this file runs the native form for any number of tokens.
//!
//! # What differs from the Qwen3.5/3.8 gated delta net (`crates/chain/src/linear.rs`, the card
//! `linear` module)
//!
//! * `v_dim` is 64 while `qk_dim` is 128: the state is `[heads][v_dim][qk_dim]`, not square, and
//!   `chain::linear::HEAD = 128` (d_k = d_v) does not describe it.
//! * `steps` is 3: `k` and `v` (and `beta`, one logit per head and step) are three rows per head, so
//!   the conv runs over `heads * (qk_dim + steps * (qk_dim + v_dim))` channels, 16,896 at Nano.
//! * The output gate is Mamba-2's `RMSNormGated(norm_before_gate = False)`: the norm sees
//!   `o * silu(z)`, per head, then the gain. Qwen's gate is `rms_norm(o) * silu(z)`. This is exactly
//!   the host Mamba-2's [`mamba2::gate_z`] then [`mamba2::grouped_rms`], which this file calls.
//! * The decay's `softplus` has no lower bound at Nano (`lower_bound null`); [`Geom::decay_floor`]
//!   carries the reference's optional clamp for a sibling config that sets one.
//!
//! No host gated-delta recurrence existed in this crate before this file: `crates/chain` holds the
//! card layers' geometry only, and [`mamba2`] is a selective scan. The conv is [`mamba2::conv_tokens`]
//! (tap 0 multiplies the oldest input, the state is `age + channel * (taps - 1)`), checked against the
//! reference's `causal_conv1d_update` (`gdp_decode_prep.py:103-107`) by the fixture.
//!
//! # Numbers
//!
//! Everything is `f32`; every dot product (projections, `S k`, `S q`) sums exact `f64` products
//! left to right and rounds once to `f32`, so the order of evaluation changes no bit and a pass of
//! `m` tokens equals `m` steps bit for bit ([`Layer::pass`] and [`Layer::step`] are one code path).
//! The reference runs bfloat16 projections and conv outputs with `f32` gates and state; no bf16
//! rounding point is modelled here, so a card body is gated against this file within a band that
//! includes its own bf16 rounding.
//!
//! # State per sequence
//!
//! The recurrent state is `heads * v_dim * qk_dim` f32 and the conv state the last `conv_taps - 1`
//! inputs of every conv channel. At Nano that is 786,432 B recurrent plus 101,376 B conv (bf16 in the
//! reference's cache) = 887,808 B per `M` layer, 28,409,856 B for the 32 `M` layers of the model,
//! constant in context ([`Checked::reference_state_bytes`]). This host [`State`] keeps the conv state
//! in f32: 989,184 B per layer ([`Checked::host_state_bytes`]).

use super::forward::{Shared, par_chunks};
use crate::mamba2::{self, Mamba2Error};

/// `l2norm`'s epsilon in the FLA recurrence: `x / sqrt(sum(x * x) + L2_EPS)`.
const L2_EPS: f32 = 1e-6;

/// `softplus(x)` is `x` above this, as `torch.nn.functional.softplus` and the reference's kernels.
const SOFTPLUS_LINEAR_ABOVE: f32 = 20.0;

/// The widths of one GDP layer. `n_qk_heads == n_v_heads`: the reference refuses any other pair
/// (`transformers_utils/configs/mistral.py`, "MistralLarge5 GDP requires n_qk_heads == n_v_heads"),
/// so there is one head count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geom {
    /// Hidden size of the block (the mixer's input and output width).
    pub dim: usize,
    /// Heads, for `q`, `k`, `v` alike.
    pub heads: usize,
    /// Width of a `q` and `k` head (`qk_head_dim`).
    pub qk_dim: usize,
    /// Width of a `v` head and of the state's rows (`v_head_dim`).
    pub v_dim: usize,
    /// Householder updates per token (`num_householder`).
    pub steps: usize,
    /// Taps of the depthwise causal conv (`conv_kernel_size`).
    pub conv_taps: usize,
    /// Epsilon of the output group norm (`norm_eps`).
    pub norm_eps: f32,
    /// The decay's lower bound on `g`, when the config sets one (`decay.lower_bound`).
    pub decay_floor: Option<f32>,
}

impl Geom {
    /// Mistral 5 Nano's `M` layers (`params.json` `gdp`, `dim`, `norm_eps`).
    pub const MISTRAL5_NANO: Geom = Geom {
        dim: 3072,
        heads: 24,
        qk_dim: 128,
        v_dim: 64,
        steps: 3,
        conv_taps: 4,
        norm_eps: 1e-5,
        decay_floor: None,
    };
}

/// A geometry or an input this layer refuses, by name. Nothing is written when one is returned.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum GdpError {
    /// A width of zero.
    #[error("gdp: {0} is zero")]
    Zero(&'static str),
    /// A width or a buffer whose size does not fit `usize`.
    #[error("gdp: {0} size overflows usize")]
    Size(&'static str),
    /// A norm epsilon that is not a positive finite number.
    #[error("gdp: norm_eps {0} is not a positive finite number")]
    Eps(f32),
    /// A decay floor that is not a finite number at or below zero.
    #[error("gdp: decay floor {0} is not a finite number at or below zero")]
    Floor(f32),
    /// A buffer whose length is not the geometry's.
    #[error("gdp: {what} has {got} values; it needs {need}")]
    Len {
        /// Which buffer.
        what: &'static str,
        /// Its length.
        got: usize,
        /// The length the geometry gives it.
        need: usize,
    },
    /// An input that is not a whole number of `dim`-wide rows.
    #[error("gdp: the input has {got} values, not a whole number of rows of {dim}")]
    Rows {
        /// The input's length.
        got: usize,
        /// The row width.
        dim: usize,
    },
    /// A pass of no rows.
    #[error("gdp: a pass needs at least one row")]
    Empty,
    /// The conv refused its buffers (lengths this file has already checked, so a bug here).
    #[error(transparent)]
    Conv(#[from] Mamba2Error),
}

/// The widths a [`Geom`] gives, in values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widths {
    /// `q` channels: `heads * qk_dim`.
    pub q: usize,
    /// `k` channels: `heads * steps * qk_dim`, head-major, then step, then element.
    pub k: usize,
    /// `v` channels: `heads * steps * v_dim`, in the same order.
    pub v: usize,
    /// Output channels, and the gate's: `heads * v_dim`.
    pub out: usize,
    /// Beta logits: `heads * steps`, head-major.
    pub beta: usize,
    /// Conv channels: `q + k + v`, 16,896 at Nano.
    pub conv_channels: usize,
    /// Recurrent state: `heads * v_dim * qk_dim`.
    pub delta_len: usize,
    /// Conv state: `conv_channels * (conv_taps - 1)`.
    pub conv_len: usize,
}

/// A [`Geom`] whose widths divide and fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Checked {
    geom: Geom,
    widths: Widths,
}

impl Checked {
    /// The geometry this check accepted.
    #[must_use]
    pub fn geom(self) -> Geom {
        self.geom
    }

    /// The widths it gives.
    #[must_use]
    pub fn widths(self) -> Widths {
        self.widths
    }

    /// Bytes of one sequence's state in the reference's cache: the recurrent state in f32 and the
    /// conv state in bf16.
    #[must_use]
    pub fn reference_state_bytes(self) -> usize {
        self.widths.delta_len * 4 + self.widths.conv_len * 2
    }

    /// Bytes of this file's [`State`]: both parts in f32.
    #[must_use]
    pub fn host_state_bytes(self) -> usize {
        (self.widths.delta_len + self.widths.conv_len) * 4
    }
}

/// Accept a geometry or refuse it by name.
pub fn check(g: Geom) -> Result<Checked, GdpError> {
    let sizes = [
        ("dim", g.dim),
        ("heads", g.heads),
        ("qk_dim", g.qk_dim),
        ("v_dim", g.v_dim),
        ("steps", g.steps),
        ("conv_taps", g.conv_taps),
    ];
    if let Some(&(what, _)) = sizes.iter().find(|(_, v)| *v == 0) {
        return Err(GdpError::Zero(what));
    }
    if !(g.norm_eps.is_finite() && g.norm_eps > 0.0) {
        return Err(GdpError::Eps(g.norm_eps));
    }
    if let Some(f) = g.decay_floor.filter(|f| !(f.is_finite() && *f <= 0.0)) {
        return Err(GdpError::Floor(f));
    }
    let mul = |a: usize, b: usize, what: &'static str| a.checked_mul(b).ok_or(GdpError::Size(what));
    let beta = mul(g.heads, g.steps, "beta width")?;
    let q = mul(g.heads, g.qk_dim, "q width")?;
    let k = mul(beta, g.qk_dim, "k width")?;
    let v = mul(beta, g.v_dim, "v width")?;
    let out = mul(g.heads, g.v_dim, "output width")?;
    let conv_channels = q
        .checked_add(k)
        .and_then(|s| s.checked_add(v))
        .ok_or(GdpError::Size("conv channels"))?;
    let delta_len = mul(out, g.qk_dim, "recurrent state")?;
    let conv_len = mul(conv_channels, g.conv_taps - 1, "conv state")?;
    // The weight matrices the widths imply must be countable too: `Layer::new` multiplies freely.
    for (what, width) in [
        ("wq", q),
        ("wk", k),
        ("wv", v),
        ("wo_gate", out),
        ("w_beta", beta),
    ] {
        mul(width, g.dim, what)?;
    }
    mul(conv_channels, g.conv_taps, "conv weight")?;
    Ok(Checked {
        geom: g,
        widths: Widths {
            q,
            k,
            v,
            out,
            beta,
            conv_channels,
            delta_len,
            conv_len,
        },
    })
}

/// One layer's weights as the checkpoint stores them (`layers.N.attention.*`), widened to f32.
/// Matrices are `[out, in]` row-major; a conv is `[channels, conv_taps]`, tap 0 the oldest input.
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    /// `wq`: `[heads * qk_dim, dim]`.
    pub wq: &'a [f32],
    /// `wk`: `[heads * steps * qk_dim, dim]`, row `(head * steps + step) * qk_dim + i`.
    pub wk: &'a [f32],
    /// `wv`: `[heads * steps * v_dim, dim]`, row `(head * steps + step) * v_dim + i`.
    pub wv: &'a [f32],
    /// `wo_gate`: `[heads * v_dim, dim]`, the output gate `z`.
    pub wo_gate: &'a [f32],
    /// `wo`: `[dim, heads * v_dim]`.
    pub wo: &'a [f32],
    /// `w_decay`: `[heads, dim]`.
    pub w_decay: &'a [f32],
    /// `w_beta`: `[heads * steps, dim]`, row `head * steps + step`.
    pub w_beta: &'a [f32],
    /// `q_conv1d`: `[heads * qk_dim, conv_taps]`.
    pub q_conv: &'a [f32],
    /// `k_conv1d`: `[heads * steps * qk_dim, conv_taps]`.
    pub k_conv: &'a [f32],
    /// `v_conv1d`: `[heads * steps * v_dim, conv_taps]`.
    pub v_conv: &'a [f32],
    /// `-exp(decay.A_log)`: `[heads]`, a head's log decay a unit of its gate.
    pub rate: &'a [f32],
    /// `decay.dt_bias`: `[heads]`.
    pub dt_bias: &'a [f32],
    /// `o_norm.weight`: `[heads * v_dim]`, the gain of the output group norm.
    pub o_norm: &'a [f32],
}

/// One sequence's state in one layer: the conv's last inputs and the recurrent state.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    conv: Vec<f32>,
    delta: Vec<f32>,
}

impl State {
    /// A sequence's start: zeros, as the reference's `has_initial_state == False`.
    #[must_use]
    pub fn new(g: Checked) -> State {
        State {
            conv: vec![0.0; g.widths.conv_len],
            delta: vec![0.0; g.widths.delta_len],
        }
    }

    /// Back to a sequence's start.
    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.delta.fill(0.0);
    }

    /// The conv state: per channel (q, then k, then v channels) its last `conv_taps - 1` inputs,
    /// oldest first: index `age + channel * (conv_taps - 1)`.
    #[must_use]
    pub fn conv(&self) -> &[f32] {
        &self.conv
    }

    /// The recurrent state: `[head][v_dim][qk_dim]`, `qk_dim` fastest.
    #[must_use]
    pub fn delta(&self) -> &[f32] {
        &self.delta
    }
}

/// Every stage of one pass, for the gates that compare a card body stage by stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Taps {
    /// `q` after conv and SiLU: `[m, widths.q]`.
    pub q: Vec<f32>,
    /// `k` after conv and SiLU: `[m, widths.k]`.
    pub k: Vec<f32>,
    /// `v` after conv and SiLU: `[m, widths.v]`.
    pub v: Vec<f32>,
    /// `g`, the log decay of each token and head: `[m, heads]`.
    pub log_decay: Vec<f32>,
    /// `beta` after the sigmoid: `[m, widths.beta]`.
    pub beta: Vec<f32>,
    /// The delta rule's output before the gate: `[m, widths.out]`.
    pub o_delta: Vec<f32>,
    /// After `* silu(z)` and the per-head norm with its gain: `[m, widths.out]`.
    pub o_normed: Vec<f32>,
    /// The layer's output, after `wo`: `[m, dim]`.
    pub y: Vec<f32>,
}

/// A layer: its geometry and weights, lengths checked once.
#[derive(Clone, Copy, Debug)]
pub struct Layer<'a> {
    geom: Checked,
    w: Weights<'a>,
}

fn need(what: &'static str, got: usize, want: usize) -> Result<(), GdpError> {
    if got == want {
        Ok(())
    } else {
        Err(GdpError::Len {
            what,
            got,
            need: want,
        })
    }
}

impl<'a> Layer<'a> {
    /// A layer over `w`, refused by name when a weight's length is not the geometry's.
    pub fn new(geom: Checked, w: Weights<'a>) -> Result<Layer<'a>, GdpError> {
        let (g, wd) = (geom.geom, geom.widths);
        let lens = [
            ("wq", w.wq.len(), wd.q * g.dim),
            ("wk", w.wk.len(), wd.k * g.dim),
            ("wv", w.wv.len(), wd.v * g.dim),
            ("wo_gate", w.wo_gate.len(), wd.out * g.dim),
            ("wo", w.wo.len(), g.dim * wd.out),
            ("w_decay", w.w_decay.len(), g.heads * g.dim),
            ("w_beta", w.w_beta.len(), wd.beta * g.dim),
            ("q_conv", w.q_conv.len(), wd.q * g.conv_taps),
            ("k_conv", w.k_conv.len(), wd.k * g.conv_taps),
            ("v_conv", w.v_conv.len(), wd.v * g.conv_taps),
            ("rate", w.rate.len(), g.heads),
            ("dt_bias", w.dt_bias.len(), g.heads),
            ("o_norm", w.o_norm.len(), wd.out),
        ];
        for (what, got, want) in lens {
            need(what, got, want)?;
        }
        Ok(Layer { geom, w })
    }

    /// The checked geometry.
    #[must_use]
    pub fn geom(&self) -> Checked {
        self.geom
    }

    /// One decode token: `x` is `dim` values; returns `dim` values and advances `state`.
    pub fn step(&self, state: &mut State, x: &[f32]) -> Result<Vec<f32>, GdpError> {
        need("step input", x.len(), self.geom.geom.dim)?;
        self.pass(state, x)
    }

    /// A pass of `x.len() / dim` tokens from `state`, which it advances: the same as that many
    /// [`Layer::step`]s, bit for bit.
    pub fn pass(&self, state: &mut State, x: &[f32]) -> Result<Vec<f32>, GdpError> {
        Ok(self.pass_with_taps(state, x)?.y)
    }

    /// [`Layer::pass`] with every stage kept. Every length is checked before `state` is touched.
    pub fn pass_with_taps(&self, state: &mut State, x: &[f32]) -> Result<Taps, GdpError> {
        let (g, wd) = (self.geom.geom, self.geom.widths);
        need("conv state", state.conv.len(), wd.conv_len)?;
        need("recurrent state", state.delta.len(), wd.delta_len)?;
        let m = self.rows(x.len())?;
        let w = &self.w;

        let q_raw = project(x, g.dim, w.wq);
        let k_raw = project(x, g.dim, w.wk);
        let v_raw = project(x, g.dim, w.wv);
        let z = project(x, g.dim, w.wo_gate);
        let decay_logit = project(x, g.dim, w.w_decay);
        let beta_logit = project(x, g.dim, w.w_beta);

        let ages = g.conv_taps - 1;
        let (conv_q, rest) = state.conv.split_at_mut(wd.q * ages);
        let (conv_k, conv_v) = rest.split_at_mut(wd.k * ages);
        let q = conv_silu(g.conv_taps, conv_q, &q_raw, w.q_conv)?;
        let k = conv_silu(g.conv_taps, conv_k, &k_raw, w.k_conv)?;
        let v = conv_silu(g.conv_taps, conv_v, &v_raw, w.v_conv)?;

        let (log_decay, beta) = self.gates(&decay_logit, &beta_logit);
        let inp = DeltaIn {
            q: &q,
            k: &k,
            v: &v,
            log_decay: &log_decay,
            beta: &beta,
        };
        let o_delta = delta_rule(&self.geom, &mut state.delta, &inp, m);

        let mut o_normed = o_delta.clone();
        for (row, z_row) in o_normed
            .chunks_exact_mut(wd.out)
            .zip(z.chunks_exact(wd.out))
        {
            gate_and_norm(row, z_row, w.o_norm, g.heads, g.norm_eps)?;
        }
        let y = project(&o_normed, wd.out, w.wo);
        Ok(Taps {
            q,
            k,
            v,
            log_decay,
            beta,
            o_delta,
            o_normed,
            y,
        })
    }

    /// The row count of an input of `len` values, refusing what is not whole rows or would not fit
    /// the widest buffer of the pass.
    fn rows(&self, len: usize) -> Result<usize, GdpError> {
        let dim = self.geom.geom.dim;
        if !len.is_multiple_of(dim) {
            return Err(GdpError::Rows { got: len, dim });
        }
        let m = len / dim;
        if m == 0 {
            return Err(GdpError::Empty);
        }
        // The conv channels are the widest buffer of a pass (`q`, `k` and `v` together).
        m.checked_mul(self.geom.widths.conv_channels)
            .map(|_| m)
            .ok_or(GdpError::Size("pass buffer"))
    }

    /// `g` and `beta` of every token: `g = -exp(A_log) * softplus(decay + dt_bias)` floored when the
    /// geometry says so (`compute_log_decay`, `gdp.py:672-681`), `beta = sigmoid(logit)`.
    fn gates(&self, decay_logit: &[f32], beta_logit: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let g = self.geom.geom;
        let mut log_decay = Vec::with_capacity(decay_logit.len());
        for row in decay_logit.chunks_exact(g.heads) {
            for ((&logit, &rate), &dt_bias) in row.iter().zip(self.w.rate).zip(self.w.dt_bias) {
                let log = rate * softplus(logit + dt_bias);
                log_decay.push(g.decay_floor.map_or(log, |floor| log.max(floor)));
            }
        }
        let beta = beta_logit.iter().map(|&b| sigmoid(b)).collect();
        (log_decay, beta)
    }
}

/// `softplus`, torch's: `log1p(exp(x))`, and `x` itself above [`SOFTPLUS_LINEAR_ABOVE`].
fn softplus(x: f32) -> f32 {
    if x <= SOFTPLUS_LINEAR_ABOVE {
        x.exp().ln_1p()
    } else {
        x
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `sum(a * b)` over `f64` products of the `f32` values, left to right: the products are exact and
/// the sum rounds in `f64`, so the caller's one narrowing to `f32` is the rounding that counts.
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// `x [m, dim] * w^T` for `w [n, dim]`: `[m, n]`. Each weight row is read once for all `m` rows. A product big enough to pay for
/// a dispatch splits the weight rows over the pool; an output's value does not depend on the split.
fn project(x: &[f32], dim: usize, w: &[f32]) -> Vec<f32> {
    let n = w.len() / dim;
    let m = x.len() / dim;
    let mut out = vec![0.0f32; m * n];
    let shared = Shared::new(&mut out);
    par_chunks(n, n * m * dim, |r| {
        for j in r {
            let w_row = &w[j * dim..(j + 1) * dim];
            for (t, x_row) in x.chunks_exact(dim).enumerate() {
                // SAFETY: column `j` of every row is written by the one chunk whose range holds `j`.
                unsafe { shared.put(t * n + j, dot_f64(x_row, w_row) as f32) };
            }
        }
    });
    out
}

/// One channel group's causal depthwise conv over the `m` rows of `x_new` (`[m, channels]`), then
/// SiLU. `state` is the group's slice of [`State::conv`] and becomes the last inputs.
fn conv_silu(
    taps: usize,
    state: &mut [f32],
    x_new: &[f32],
    w: &[f32],
) -> Result<Vec<f32>, GdpError> {
    let channels = w.len() / taps;
    let bias = vec![0.0f32; channels];
    let mut conv = vec![0.0f32; x_new.len()];
    mamba2::conv_tokens(taps, state, x_new, w, &bias, &mut conv)?;
    let ones = vec![1.0f32; conv.len()];
    let mut out = vec![0.0f32; conv.len()];
    qdot::swiglu(&conv, &ones, &mut out);
    Ok(out)
}

/// The tokens' conv outputs and gates, as one pass hands them to the delta rule.
struct DeltaIn<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    log_decay: &'a [f32],
    beta: &'a [f32],
}

/// `dst = src / sqrt(sum(src * src) + L2_EPS) * scale` (FLA's `l2norm`, then the recurrence's `q`
/// scale; `fused_recurrent.py:128-131`).
fn l2_scaled_into(src: &[f32], scale: f32, dst: &mut [f32]) {
    let inv = 1.0 / (dot_f64(src, src) as f32 + L2_EPS).sqrt();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s * inv * scale;
    }
}

/// One Householder update of one head's state `[v_dim][qk_dim]` by the unit key `k`, value row `v`
/// and strength `beta`: `S += beta * (v - S k) k^T` (`fused_recurrent.py:140-147`).
fn householder(state: &mut [f32], k: &[f32], v: &[f32], beta: f32) {
    for (row, &value) in state.chunks_exact_mut(k.len()).zip(v) {
        let coeff = beta * (value - dot_f64(row, k) as f32);
        for (s, &key) in row.iter_mut().zip(k) {
            *s += coeff * key;
        }
    }
}

/// The delta rule of `m` tokens over every head: decay once, the Householder updates in step
/// order, then the read with `q`. Returns `[m, widths.out]`.
fn delta_rule(c: &Checked, delta: &mut [f32], inp: &DeltaIn<'_>, m: usize) -> Vec<f32> {
    let (g, wd) = (c.geom, c.widths);
    let q_scale = (g.qk_dim as f64).powf(-0.5) as f32;
    let head_len = g.v_dim * g.qk_dim;
    let mut out = vec![0.0f32; m * wd.out];
    let mut key = vec![0.0f32; g.qk_dim];
    let mut q_unit = vec![0.0f32; g.qk_dim];
    for t in 0..m {
        for h in 0..g.heads {
            let state = &mut delta[h * head_len..(h + 1) * head_len];
            let decay = inp.log_decay[t * g.heads + h].exp();
            for s in state.iter_mut() {
                *s *= decay;
            }
            for j in 0..g.steps {
                let step = h * g.steps + j;
                let k_at = t * wd.k + step * g.qk_dim;
                l2_scaled_into(&inp.k[k_at..k_at + g.qk_dim], 1.0, &mut key);
                let v_at = t * wd.v + step * g.v_dim;
                let beta = inp.beta[t * wd.beta + step];
                householder(state, &key, &inp.v[v_at..v_at + g.v_dim], beta);
            }
            let q_at = t * wd.q + h * g.qk_dim;
            l2_scaled_into(&inp.q[q_at..q_at + g.qk_dim], q_scale, &mut q_unit);
            let o_at = t * wd.out + h * g.v_dim;
            for (o, row) in out[o_at..o_at + g.v_dim]
                .iter_mut()
                .zip(state.chunks_exact(g.qk_dim))
            {
                *o = dot_f64(row, &q_unit) as f32;
            }
        }
    }
    out
}

/// The output gate of one token, `RMSNormGated(norm_before_gate = False, activation = silu)` with
/// one group per head: `o = group_rms_norm(o * silu(z)) * gain`. The gate comes first.
fn gate_and_norm(
    o: &mut [f32],
    z: &[f32],
    gain: &[f32],
    heads: usize,
    eps: f32,
) -> Result<(), GdpError> {
    mamba2::gate_z(o, z)?;
    mamba2::grouped_rms(o, gain, heads, eps)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's float32 unit roundoff.
    const U: f64 = 1.0 / 16_777_216.0;

    const FIXTURE: &[u8] = include_bytes!("../../../tests/mistral5_gdp_fixture.bin");

    struct Reader<'a> {
        buf: &'a [u8],
        at: usize,
    }

    impl Reader<'_> {
        fn u32(&mut self) -> u32 {
            let b = &self.buf[self.at..self.at + 4];
            self.at += 4;
            u32::from_le_bytes(b.try_into().unwrap())
        }

        fn f32(&mut self) -> f32 {
            f32::from_bits(self.u32())
        }

        fn f32s(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f32()).collect()
        }
    }

    struct PassCase {
        x: Vec<f32>,
        y: Vec<f32>,
        taps: Option<Taps>,
    }

    struct Case {
        name: &'static str,
        geom: Geom,
        w: Vec<Vec<f32>>,
        passes: Vec<PassCase>,
        conv: Vec<f32>,
        delta: Vec<f32>,
    }

    impl Case {
        fn weights(&self) -> Weights<'_> {
            let w = &self.w;
            Weights {
                wq: &w[0],
                wk: &w[1],
                wv: &w[2],
                wo_gate: &w[3],
                wo: &w[4],
                w_decay: &w[5],
                w_beta: &w[6],
                q_conv: &w[7],
                k_conv: &w[8],
                v_conv: &w[9],
                rate: &w[10],
                dt_bias: &w[11],
                o_norm: &w[12],
            }
        }

        fn layer(&self) -> Layer<'_> {
            Layer::new(check(self.geom).unwrap(), self.weights()).unwrap()
        }

        fn all_x(&self) -> Vec<f32> {
            self.passes
                .iter()
                .flat_map(|p| p.x.iter().copied())
                .collect()
        }
    }

    fn fixture() -> Vec<Case> {
        assert_eq!(&FIXTURE[..8], b"M5GDPFX1", "fixture magic");
        let mut r = Reader {
            buf: FIXTURE,
            at: 8,
        };
        let n = r.u32() as usize;
        let names = ["narrow", "wide"];
        let cases: Vec<Case> = (0..n)
            .map(|i| {
                let dim = r.u32() as usize;
                let heads = r.u32() as usize;
                let qk_dim = r.u32() as usize;
                let v_dim = r.u32() as usize;
                let steps = r.u32() as usize;
                let conv_taps = r.u32() as usize;
                let norm_eps = r.f32();
                let floor_on = r.u32();
                let floor = r.f32();
                let n_passes = r.u32() as usize;
                let geom = Geom {
                    dim,
                    heads,
                    qk_dim,
                    v_dim,
                    steps,
                    conv_taps,
                    norm_eps,
                    decay_floor: (floor_on == 1).then_some(floor),
                };
                let wd = check(geom).unwrap().widths;
                let sizes = [
                    wd.q * dim,
                    wd.k * dim,
                    wd.v * dim,
                    wd.out * dim,
                    dim * wd.out,
                    heads * dim,
                    wd.beta * dim,
                    wd.q * conv_taps,
                    wd.k * conv_taps,
                    wd.v * conv_taps,
                    heads,
                    heads,
                    wd.out,
                ];
                let mut w: Vec<Vec<f32>> = sizes.iter().map(|&len| r.f32s(len)).collect();
                // The fixture holds the checkpoint's `A_log`, a header its rate.
                for v in &mut w[10] {
                    *v = -v.exp();
                }
                let passes = (0..n_passes)
                    .map(|_| {
                        let m = r.u32() as usize;
                        let has_taps = r.u32() == 1;
                        let x = r.f32s(m * dim);
                        let y = r.f32s(m * dim);
                        let taps = has_taps.then(|| Taps {
                            q: r.f32s(m * wd.q),
                            k: r.f32s(m * wd.k),
                            v: r.f32s(m * wd.v),
                            log_decay: r.f32s(m * heads),
                            beta: r.f32s(m * wd.beta),
                            o_delta: r.f32s(m * wd.out),
                            o_normed: r.f32s(m * wd.out),
                            y: y.clone(),
                        });
                        PassCase { x, y, taps }
                    })
                    .collect();
                Case {
                    name: names[i],
                    geom,
                    w,
                    passes,
                    conv: r.f32s(wd.conv_len),
                    delta: r.f32s(wd.delta_len),
                }
            })
            .collect();
        assert_eq!(r.at, FIXTURE.len(), "the fixture is read to its last byte");
        cases
    }

    /// Largest `|got - want|` over `max(1, max|want|)`; infinite when `got` holds a NaN.
    fn dev(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len(), "a tap's length");
        let scale = want.iter().fold(1.0f64, |a, &w| a.max(f64::from(w).abs()));
        let worst = got.iter().zip(want).fold(0.0f64, |a, (&g, &w)| {
            let d = (f64::from(g) - f64::from(w)).abs();
            if d.is_nan() { f64::INFINITY } else { a.max(d) }
        });
        worst / scale
    }

    // The bands, in units of the float32 unit roundoff `U`.
    //
    // Set 2026-12-18: derived before the first run, then checked against the deviations that
    // `fixture_matches_the_reference_functions` prints (`--nocapture`).
    //
    // Derivation. This file and the reference run the same float32 operations in the same order; they
    // differ in how a sum or a libm function rounds: every projection is an f64-accumulated dot
    // rounded once (bit equal up to the order of an f64 sum, ~1e-16), the conv adds four products
    // (3 roundings), SiLU/exp/softplus/sigmoid are 1-2 ulp libm functions, and the state recurrence
    // injects at most 3 roundings of size U * |S| per update. The Householder update is
    // non-expansive (beta in (0, 1), |k| = 1) and the decay shrinks old noise by exp(g) <= exp(-0.009)
    // = 0.991 at the slowest head of the fixture, so the noise of the state is a random walk of
    // 3 U steps with memory 1 / (1 - 0.991^2) = 55 updates: 3 U * sqrt(55) = 22 U (rms); a stage tap
    // is bounded by 3 sigma = 64 U of its scale max(1, max|tap|) (|S| <= max|v|, q and k are unit).
    // The gate-norm divides by the group's rms: an o_delta error becomes an o_normed error times
    // 1 / sqrt(var + eps), 25 at the narrow fixture and 85 at the wide one (the ratio of the taps'
    // rms: o_normed 0.9 / o_delta 0.04, and 0.7 / 0.008), of an o_delta error that is itself a few
    // U, so o_normed and y are bounded by 256 U.
    //
    // Measured (DGX Spark, aarch64, this fixture): stage taps at most 3.1 U (final recurrent state,
    // narrow), o_normed 3.5 U, y 12.3 U; log_decay, beta and the conv state are bit equal. The
    // bands hold 20x above the measured noise and the mutants of the FAIL-first runs sit orders of
    // magnitude above them (see the round report).
    const STAGE_BAND: f64 = 64.0 * U;
    const NORMED_BAND: f64 = 256.0 * U;

    fn band(label: &str) -> f64 {
        if label.ends_with("o_normed") || label.ends_with(".y") {
            NORMED_BAND
        } else {
            STAGE_BAND
        }
    }

    #[test]
    fn fixture_matches_the_reference_functions() {
        let mut rows: Vec<(String, f64)> = Vec::new();
        for case in fixture() {
            let layer = case.layer();
            let mut state = State::new(layer.geom());
            for (i, p) in case.passes.iter().enumerate() {
                let got = layer.pass_with_taps(&mut state, &p.x).unwrap();
                let tag = format!("{}.pass{i}", case.name);
                rows.push((format!("{tag}.y"), dev(&got.y, &p.y)));
                if let Some(t) = &p.taps {
                    for (name, g, w) in [
                        ("q", &got.q, &t.q),
                        ("k", &got.k, &t.k),
                        ("v", &got.v, &t.v),
                        ("log_decay", &got.log_decay, &t.log_decay),
                        ("beta", &got.beta, &t.beta),
                        ("o_delta", &got.o_delta, &t.o_delta),
                        ("o_normed", &got.o_normed, &t.o_normed),
                    ] {
                        rows.push((format!("{tag}.{name}"), dev(g, w)));
                    }
                }
            }
            rows.push((
                format!("{}.final_conv", case.name),
                dev(state.conv(), &case.conv),
            ));
            rows.push((
                format!("{}.final_delta", case.name),
                dev(state.delta(), &case.delta),
            ));
        }
        let mut red = Vec::new();
        for (label, d) in &rows {
            let b = band(label);
            eprintln!(
                "gdp-dev {label:28} {d:.3e} = {:6.1} U  band {:5.0} U",
                d / U,
                b / U
            );
            if *d > b {
                red.push(format!("{label}: {d:.3e} > band {b:.3e}"));
            }
        }
        assert!(
            red.is_empty(),
            "taps outside their band:\n{}",
            red.join("\n")
        );
    }

    #[test]
    fn a_pass_equals_stepping_token_by_token_bit_for_bit() {
        for case in fixture() {
            let layer = case.layer();
            let dim = case.geom.dim;
            let x = case.all_x();
            fn bits(v: &[f32]) -> Vec<u32> {
                v.iter().map(|f| f.to_bits()).collect()
            }

            let mut whole = State::new(layer.geom());
            let y_whole = layer.pass(&mut whole, &x).unwrap();

            let mut stepped = State::new(layer.geom());
            let y_stepped: Vec<f32> = x
                .chunks_exact(dim)
                .flat_map(|row| layer.step(&mut stepped, row).unwrap())
                .collect();

            // The fixture's own chain (1, 4, 64, 300 rows) and an uneven split.
            let mut chained = State::new(layer.geom());
            let mut y_chained = Vec::new();
            let mut split = State::new(layer.geom());
            let mut y_split = Vec::new();
            let mut at = 0;
            for p in &case.passes {
                y_chained.extend(layer.pass(&mut chained, &p.x).unwrap());
            }
            for rows in [7, 100, 1, 261] {
                let part = &x[at * dim..(at + rows) * dim];
                y_split.extend(layer.pass(&mut split, part).unwrap());
                at += rows;
            }
            assert_eq!(
                at * dim,
                x.len(),
                "{}: the split covers every row",
                case.name
            );

            for (label, y, st) in [
                ("stepped", &y_stepped, &stepped),
                ("chained", &y_chained, &chained),
                ("split", &y_split, &split),
            ] {
                assert_eq!(bits(y), bits(&y_whole), "{} {label}: y", case.name);
                assert_eq!(
                    bits(st.conv()),
                    bits(whole.conv()),
                    "{} {label}: conv state",
                    case.name
                );
                assert_eq!(
                    bits(st.delta()),
                    bits(whole.delta()),
                    "{} {label}: recurrent state",
                    case.name
                );
            }
        }
    }

    #[test]
    fn state_bytes_and_widths_at_nano() {
        let c = check(Geom::MISTRAL5_NANO).unwrap();
        let wd = c.widths();
        assert_eq!(
            (wd.q, wd.k, wd.v, wd.out, wd.beta),
            (3072, 9216, 4608, 1536, 72)
        );
        assert_eq!(wd.conv_channels, 16_896);
        assert_eq!(wd.delta_len * 4, 786_432, "recurrent state bytes, f32");
        assert_eq!(wd.conv_len * 2, 101_376, "conv state bytes, bf16");
        assert_eq!(c.reference_state_bytes(), 887_808);
        assert_eq!(
            32 * c.reference_state_bytes(),
            28_409_856,
            "the 32 M layers of the model"
        );
        assert_eq!(wd.conv_len * 4, 202_752, "conv state bytes, f32");
        assert_eq!(c.host_state_bytes(), 989_184);
        // The checkpoint's bytes of one layer (tensors.json, BF16): 123,411,552.
        let dim = 3072;
        let projections = (wd.q + wd.k + wd.v + 2 * wd.out + wd.beta + 24) * dim;
        let conv = wd.conv_channels * 4;
        let small = 24 + 24 + wd.out;
        assert_eq!(projections, 61_636_608, "projection weights, values");
        assert_eq!(
            (projections + conv + small) * 2,
            123_411_552,
            "one layer, bytes as stored"
        );
        let state = State::new(c);
        assert_eq!(
            (state.delta().len() + state.conv().len()) * 4,
            c.host_state_bytes()
        );
    }

    #[test]
    fn a_geometry_or_input_that_is_undefined_is_refused_by_name() {
        let tiny = Geom {
            dim: 4,
            heads: 2,
            qk_dim: 4,
            v_dim: 2,
            steps: 3,
            conv_taps: 4,
            norm_eps: 1e-5,
            decay_floor: None,
        };
        for (what, g) in [
            ("dim", Geom { dim: 0, ..tiny }),
            ("heads", Geom { heads: 0, ..tiny }),
            ("qk_dim", Geom { qk_dim: 0, ..tiny }),
            ("v_dim", Geom { v_dim: 0, ..tiny }),
            ("steps", Geom { steps: 0, ..tiny }),
            (
                "conv_taps",
                Geom {
                    conv_taps: 0,
                    ..tiny
                },
            ),
        ] {
            assert_eq!(check(g), Err(GdpError::Zero(what)));
        }
        assert_eq!(
            check(Geom {
                norm_eps: 0.0,
                ..tiny
            }),
            Err(GdpError::Eps(0.0))
        );
        assert!(matches!(
            check(Geom {
                norm_eps: f32::NAN,
                ..tiny
            }),
            Err(GdpError::Eps(_))
        ));
        assert_eq!(
            check(Geom {
                decay_floor: Some(0.5),
                ..tiny
            }),
            Err(GdpError::Floor(0.5))
        );
        assert!(matches!(
            check(Geom {
                decay_floor: Some(f32::NEG_INFINITY),
                ..tiny
            }),
            Err(GdpError::Floor(_))
        ));
        assert_eq!(
            check(Geom {
                heads: usize::MAX,
                ..tiny
            }),
            Err(GdpError::Size("beta width"))
        );

        let case = fixture().remove(0);
        let c = check(case.geom).unwrap();
        let mut short = case.w[1].clone();
        short.pop();
        let mut w = case.weights();
        w.wk = &short;
        assert_eq!(
            Layer::new(c, w).err(),
            Some(GdpError::Len {
                what: "wk",
                got: short.len(),
                need: short.len() + 1
            })
        );

        let layer = case.layer();
        let mut st = State::new(c);
        let before = st.clone();
        assert_eq!(
            layer.pass(&mut st, &[0.0; 5]).err(),
            Some(GdpError::Rows {
                got: 5,
                dim: case.geom.dim
            })
        );
        assert_eq!(layer.pass(&mut st, &[]).err(), Some(GdpError::Empty));
        assert_eq!(
            layer.step(&mut st, &vec![0.0; 2 * case.geom.dim]).err(),
            Some(GdpError::Len {
                what: "step input",
                got: 2 * case.geom.dim,
                need: case.geom.dim
            })
        );
        let mut bad = State::new(
            check(Geom {
                heads: 1,
                ..case.geom
            })
            .unwrap(),
        );
        assert!(matches!(
            layer.pass(&mut bad, &vec![0.0; case.geom.dim]).err(),
            Some(GdpError::Len {
                what: "conv state",
                ..
            })
        ));
        assert_eq!(st, before, "a refused call leaves the state alone");
    }

    #[test]
    fn householder_with_unit_beta_writes_the_value_and_steps_keep_earlier_keys() {
        // Orthonormal keys, beta 1: after the update S k = v, and a later key orthogonal to it
        // leaves it: three steps in order give S k_j = v_j for j = 0, 1, 2.
        let keys: [[f32; 4]; 3] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let values: [[f32; 2]; 3] = [[0.25, -1.5], [2.0, 0.75], [-3.0, 0.5]];
        let mut s = vec![0.5f32, -0.25, 0.75, 1.0, -1.0, 0.125, 0.0, 2.0];
        for (k, v) in keys.iter().zip(&values) {
            householder(&mut s, k, v, 1.0);
        }
        for (k, v) in keys.iter().zip(&values) {
            for (row, &want) in s.as_chunks::<4>().0.iter().zip(v) {
                assert_eq!(dot_f64(row, k) as f32, want);
            }
        }
        // Beta 0 changes nothing.
        let mut same = s.clone();
        householder(&mut same, &keys[0], &values[1], 0.0);
        assert_eq!(same, s);
    }

    #[test]
    fn the_decay_applies_once_per_token_not_once_per_step() {
        let g = Geom {
            dim: 2,
            heads: 1,
            qk_dim: 4,
            v_dim: 2,
            steps: 3,
            conv_taps: 2,
            norm_eps: 1e-5,
            decay_floor: None,
        };
        let c = check(g).unwrap();
        let wd = c.widths();
        // Beta 0: no update changes the state, so the state after a token is the decayed one.
        let s0: Vec<f32> = (0..wd.delta_len).map(|i| 0.1 * i as f32 - 0.3).collect();
        let (q, k, v) = (vec![1.0; wd.q], vec![1.0; wd.k], vec![1.0; wd.v]);
        let inp = DeltaIn {
            q: &q,
            k: &k,
            v: &v,
            log_decay: &[-0.5],
            beta: &[0.0; 3],
        };
        let mut s = s0.clone();
        let out = delta_rule(&c, &mut s, &inp, 1);
        let a = (-0.5f32).exp();
        for (got, &was) in s.iter().zip(&s0) {
            assert_eq!(*got, was * a, "exp(g) once, not exp(3 g)");
        }
        // The read is S q' with q' = unit(q) / sqrt(qk_dim) = 0.5 * 0.5 = 0.25 on each of 4 entries.
        for (row, o) in s.as_chunks::<4>().0.iter().zip(&out) {
            let want: f64 = row.iter().map(|&x| f64::from(x) * 0.25).sum();
            assert!(
                (f64::from(*o) - want).abs() < 1e-6,
                "the read after the last update"
            );
        }
    }

    #[test]
    fn the_gate_comes_before_the_norm() {
        // One head of four values, gain 1. norm(o * silu(z)) is not norm(o) * silu(z).
        let o = [1.0f32, -2.0, 0.5, 3.0];
        let z = [0.5f32, -1.0, 2.0, 0.1];
        let gain = [1.0f32; 4];
        let eps = 1e-5f32;
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let gated: Vec<f64> = o
            .iter()
            .zip(&z)
            .map(|(&a, &b)| f64::from(a) * silu(f64::from(b)))
            .collect();
        let rms = (gated.iter().map(|x| x * x).sum::<f64>() / 4.0 + f64::from(eps)).sqrt();
        let want: Vec<f64> = gated.iter().map(|x| x / rms).collect();
        let mut got = o;
        gate_and_norm(&mut got, &z, &gain, 1, eps).unwrap();
        let err = got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0, f64::max);
        assert!(err < 8.0 * U, "norm(o * silu(z)): {err:e}");
        // The other order, norm first, differs by far more than the band.
        let rms_o =
            (o.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / 4.0 + f64::from(eps)).sqrt();
        let other: Vec<f64> = o
            .iter()
            .zip(&z)
            .map(|(&a, &b)| f64::from(a) / rms_o * silu(f64::from(b)))
            .collect();
        let gap = other
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            gap > 1e3 * err.max(U),
            "the two orders are distinguishable: {gap:e}"
        );
    }

    #[test]
    fn the_decay_floor_and_the_softplus_branches() {
        let g = Geom {
            dim: 1,
            heads: 2,
            qk_dim: 2,
            v_dim: 1,
            steps: 1,
            conv_taps: 2,
            norm_eps: 1e-5,
            decay_floor: Some(-0.25),
        };
        let c = check(g).unwrap();
        let wd = c.widths();
        let zeros = |n: usize| vec![0.0f32; n];
        let (wq, wk, wv, wog, wo, wdec, wbeta) = (
            zeros(wd.q),
            zeros(wd.k),
            zeros(wd.v),
            zeros(wd.out),
            zeros(wd.out),
            zeros(2),
            zeros(wd.beta),
        );
        let (qc, kc, vc) = (zeros(wd.q * 2), zeros(wd.k * 2), zeros(wd.v * 2));
        let (rate, dt_bias, o_norm) = (vec![-1.0f32, -1.0], vec![0.0f32, 0.0], vec![1.0f32, 1.0]);
        let w = Weights {
            wq: &wq,
            wk: &wk,
            wv: &wv,
            wo_gate: &wog,
            wo: &wo,
            w_decay: &wdec,
            w_beta: &wbeta,
            q_conv: &qc,
            k_conv: &kc,
            v_conv: &vc,
            rate: &rate,
            dt_bias: &dt_bias,
            o_norm: &o_norm,
        };
        let layer = Layer::new(c, w).unwrap();
        // A rate of -1: g = -softplus(logit). 0 -> -ln 2 = -0.693, clamped to the floor -0.25;
        // -30 -> -9.4e-14, above the floor and not clamped.
        let (log_decay, beta) = layer.gates(&[0.0, -30.0], &[0.0]);
        assert_eq!(log_decay[0], -0.25, "g below the floor is the floor");
        assert!(
            (log_decay[1] + (-30.0f32).exp()).abs() < 1e-18,
            "g above the floor stays"
        );
        assert_eq!(beta, vec![0.5]);
        assert_eq!(softplus(25.0), 25.0, "softplus is the identity above 20");
        assert!(
            (softplus(0.0) - std::f32::consts::LN_2).abs() < 2e-7,
            "softplus(0) is ln 2"
        );
        assert_eq!(sigmoid(0.0), 0.5);
    }
}
