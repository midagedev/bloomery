//! The KDA mixer of one layer over `m` rows: the one launch sequence every
//! KDA family runs (GLM-5.3-Flash, Solar-Open2, Raon-1, Kimi K3), over the
//! family's own projections ([`KdaProj`]) and the buffers its body lends
//! ([`KdaBufs`]).
//! The step is `m` = 1; a prompt batch is its `m` rows in position order,
//! bit for bit the steps (the conv and the delta step walk the rows in order).
//!
//! The launches, in order (ik `src/llama-kda.cpp`):
//! 1. `attn_norm` RMS of `x` into `xn`;
//! 2. [`KdaProj::input`]: the joined q·k·v projection, the forget and gate
//!    low-rank halves (`ssm_f_a`, `ssm_g_a`), β's raw projection of `xn`,
//!    then `ssm_f_b` and `ssm_g_b` on the halves' outputs, in the family's
//!    order (a GEMM front may run `g_b` beside the first four);
//! 3. the conv and prep with one decay per key channel (`kda_conv_prep` at
//!    the layer's [`KdaRule`]: the conv over the ring by each row's position,
//!    SiLU, the q and k L2 norms, `beta_scale · σ(β)`, the decay), and on a
//!    rule with a write gate the values scaled by `σ(b + w) / σ(b)`
//!    ([`crate::linear::write_gate`], Raon Delta Attention);
//! 4. the delta step (`kda_delta_lanes`) over the state's lane, its stamp
//!    checked against the position;
//! 5. the gated per-head RMS norm with the sigmoid gate;
//! 6. [`KdaProj::output`]: the output projection into `out`.
//!
//! The projections are the family's: a weight's format and how a body groups
//! its quantizations (one q8_1 of `xn` for four K-quant sites, a GEMM front
//! past a batch width) are not the mixer's. Launches 1 and 3-5 are this
//! module's and the same for every family; the launch count is
//! [`CORE_LAUNCHES`] (one more with a write gate, [`KdaRule::launches`]) plus
//! what the family's projections launch.
//!
//! Kimi K3 runs this sequence as it is, with the rule `Sigmoid { lower_bound: -5 }`
//! at `beta_scale` 1 (`build_kda_layer` of llama.cpp's `kimi-k3.cpp`: the decay
//! `exp(lb · σ(−ssm_a · (f + dt)))`, β = σ(b), the output `RMSNorm(o) · σ(g)`). Its
//! three separate q, k and v convs are the one depthwise conv over the joined
//! channels with the three tap sets joined in that order, and its head count is
//! the shape's. What differs is the gate's projection: `ssm_g` is one full-rank
//! matrix, so a K3 [`KdaProj::input`] writes `z` straight from `xn` and leaves
//! `ga` unread and unwritten (the body lends a buffer of any size for it).
//! [`KdaDims::of_file`] is the load-time check of a file's numbers against what
//! the kernels tile.
//!
//! A run may hold the rows of several sequences ([`enqueue_seqs`]): launches 3
//! and 4 then run once a sequence over its rows and its store, the others once
//! over all of them.
//!
//! The mixer never clamps the state; the delta step raises its fault site
//! when the state stops being finite.

use std::ops::Range;

use cuda_core::{CudaStream, DeviceBuffer};

use crate::fault::FaultSink;
use crate::linear::conv::{KdaBetaScale, KdaConvArgs, KdaGateRule};
use crate::linear::delta::{DeltaArgs, DeltaLanesArgs, KdaLanesArgs};
use crate::linear::norm_gate::{GdnGate, NormGateArgs};
use crate::linear::write_gate::WriteGateArgs;
use crate::linear::{CONV_TAPS, HEAD, KHeadMap, LinearKernels, LinearShape};
use crate::{Gpu, GpuError, Window, WindowMut};

const WHAT: &str = "mixer_kda::enqueue";

/// The launches the mixer makes itself (1 and 3-5 of the module doc).
pub const CORE_LAUNCHES: usize = 4;

/// How a layer's decay is made, the file's fact (the description's
/// `models::KdaGate`, mapped by the body at load).
///
/// so3's conv-prep launcher takes the variant; this is the value the body
/// hands the mixer, and the mixer passes it through unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KdaDecay {
    /// `exp(lb · σ(−ssm_a · (f + dt)))`, `lb` < 0 (GLM-5.3-Flash).
    Sigmoid { lower_bound: f32 },
    /// `exp(ssm_a · softplus(f + dt))`, unbounded (Solar-Open2).
    Softplus,
}

/// A KDA layer's rule: the decay, the scale on `σ(b_proj x)` (1 for GLM,
/// 2 for Solar's `allow_neg_eigval`) and whether a write gate apart from that
/// erase gate scales the values (Raon Delta Attention: `σ(b + w) / σ(b)`, `w`
/// the family's write projection, [`KdaIn::write_raw`]). Only the pairs so3's
/// conv-prep entries instantiate are accepted, and a write gate only over the
/// erase gate `σ(b)` ([`KdaRule::check`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KdaRule {
    pub decay: KdaDecay,
    pub beta_scale: f32,
    pub write_gate: bool,
}

impl KdaRule {
    /// The rule, refused by name when no conv-prep entry runs it
    /// (`(Sigmoid` with a bound below 0`, 1)` and `(Softplus, 2)` today).
    /// Load-time only.
    pub fn check(self, what: &'static str) -> Result<KdaRule, GpuError> {
        self.entry(what).map(|_| self)
    }

    /// The launches the mixer makes itself at this rule: [`CORE_LAUNCHES`],
    /// and the write gate's.
    #[must_use]
    pub fn launches(self) -> usize {
        CORE_LAUNCHES + usize::from(self.write_gate)
    }

    /// The conv-prep launch's gate rule and β scale: the one table of the
    /// pairs.
    fn entry(self, what: &'static str) -> Result<(KdaGateRule, KdaBetaScale), GpuError> {
        if self.write_gate && self.beta_scale != 1.0 {
            return Err(GpuError::shape(
                what,
                format!(
                    "a write gate scales the values by sigmoid(b + w) / sigmoid(b), over the \
                     erase gate sigmoid(b); beta_scale {} is not 1",
                    self.beta_scale
                ),
            ));
        }
        match (self.decay, self.beta_scale) {
            (KdaDecay::Sigmoid { lower_bound }, scale) if scale == 1.0 && lower_bound < 0.0 => {
                Ok((KdaGateRule::Sigmoid { lower_bound }, KdaBetaScale::X1))
            }
            (KdaDecay::Softplus, 2.0) => Ok((KdaGateRule::Softplus, KdaBetaScale::X2)),
            (decay, scale) => Err(GpuError::shape(
                what,
                format!(
                    "no conv-prep entry runs {decay:?} with beta_scale {scale}; the entries \
                     are (Sigmoid with lower_bound < 0, 1) and (Softplus, 2)"
                ),
            )),
        }
    }
}

/// The widths and constants every launch of the mixer takes, read once.
#[derive(Clone, Copy, Debug)]
pub struct KdaDims {
    pub embd: usize,
    pub shape: LinearShape,
    pub rms_eps: f32,
    pub rule: KdaRule,
}

/// The numbers a KDA layer's file gives for [`KdaDims::of_file`]: its hidden
/// width, its heads (as many query/key as value heads, every KDA family's
/// shape), `kda.head_dim`, `ssm.conv_kernel` and `layer_norm_rms_epsilon`.
#[derive(Clone, Copy, Debug)]
pub struct KdaFile {
    pub embd: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub conv_taps: usize,
    pub rms_eps: f32,
}

impl KdaDims {
    /// The dims of a KDA layer from the numbers its file gives, each refused
    /// by name when the kernels have no geometry for it: a head width other
    /// than [`HEAD`] or a conv of other than [`CONV_TAPS`] taps (both are
    /// compiled into the kernels), no head, a hidden width that is not a
    /// positive multiple of 32 (the norm's), an epsilon that is not a positive
    /// finite number, and a rule no conv-prep entry runs ([`KdaRule::check`]).
    /// Load-time only.
    pub fn of_file(what: &'static str, f: KdaFile, rule: KdaRule) -> Result<KdaDims, GpuError> {
        let bad = |detail: String| Err(GpuError::shape(what, detail));
        if f.head_dim != HEAD {
            return bad(format!(
                "kda.head_dim {}: the kernels tile {HEAD} values a head",
                f.head_dim
            ));
        }
        if f.conv_taps != CONV_TAPS {
            return bad(format!(
                "ssm.conv_kernel {}: the kernels take a conv of {CONV_TAPS} taps",
                f.conv_taps
            ));
        }
        if f.heads == 0 {
            return bad("no KDA head".to_owned());
        }
        if f.embd == 0 || !f.embd.is_multiple_of(32) {
            return bad(format!(
                "embedding length {}: the norm takes a positive multiple of 32",
                f.embd
            ));
        }
        if !(f.rms_eps.is_finite() && f.rms_eps > 0.0) {
            return bad(format!(
                "rms epsilon {}: the norms take a positive finite one",
                f.rms_eps
            ));
        }
        Ok(KdaDims {
            embd: f.embd,
            shape: LinearShape {
                n_k: f.heads,
                n_v: f.heads,
                map: KHeadMap::Tiled,
            },
            rms_eps: f.rms_eps,
            rule: rule.check(what)?,
        })
    }
}

/// A layer's resident f32 vectors, resolved once at load by the family.
pub struct KdaVecs<'a> {
    pub norm: &'a DeviceBuffer<f32>,
    /// The q|k|v conv weights, concatenated at load.
    pub conv: &'a DeviceBuffer<f32>,
    pub dt_bias: &'a DeviceBuffer<f32>,
    /// `ssm_a` = −exp(A_log), as the file bakes it.
    pub a: &'a DeviceBuffer<f32>,
    pub gate_norm: &'a DeviceBuffer<f32>,
}

/// The layer's recurrent store and the lane the launch reads and writes: the
/// committed lane word, how many lanes the store holds, whether each row
/// writes its own lane (a verify's rows) and the row base (`KdaLanesArgs`).
pub struct KdaState<'a> {
    pub state: &'a mut DeviceBuffer<f32>,
    pub stamp: &'a mut DeviceBuffer<u32>,
    pub ring: &'a mut DeviceBuffer<f32>,
    pub lane: &'a DeviceBuffer<u32>,
    pub lanes: usize,
    pub each: bool,
    pub row: usize,
}

/// The buffers the body lends the mixer, each at least `m` rows of its
/// width: `x` the layer input in, `out` the update out, the rest
/// intermediates the mixer writes before it reads them.
pub struct KdaBufs<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub xn: &'a mut DeviceBuffer<f32>,
    pub qkv: &'a mut DeviceBuffer<f32>,
    pub fa: &'a mut DeviceBuffer<f32>,
    pub ga: &'a mut DeviceBuffer<f32>,
    pub beta_raw: &'a mut DeviceBuffer<f32>,
    /// The write projection's raw rows (`[m][n_v]`), lent exactly when the
    /// rule has a write gate.
    pub write_raw: Option<&'a mut DeviceBuffer<f32>>,
    pub f: &'a mut DeviceBuffer<f32>,
    pub z: &'a mut DeviceBuffer<f32>,
    pub conv: &'a mut DeviceBuffer<f32>,
    pub beta: &'a mut DeviceBuffer<f32>,
    pub decay: &'a mut DeviceBuffer<f32>,
    pub o: &'a mut DeviceBuffer<f32>,
    pub gated: &'a mut DeviceBuffer<f32>,
    pub out: &'a mut DeviceBuffer<f32>,
}

/// The rows [`KdaProj::input`] writes: the four projections of `xn`, the
/// low-rank halves' intermediates `fa` and `ga`, `f`, `z` from them, and on a
/// rule with a write gate the write projection's raw rows `write_raw`.
pub struct KdaIn<'a> {
    pub qkv: &'a mut DeviceBuffer<f32>,
    pub fa: &'a mut DeviceBuffer<f32>,
    pub ga: &'a mut DeviceBuffer<f32>,
    pub beta_raw: &'a mut DeviceBuffer<f32>,
    pub write_raw: Option<&'a mut DeviceBuffer<f32>>,
    pub f: &'a mut DeviceBuffer<f32>,
    pub z: &'a mut DeviceBuffer<f32>,
}

/// A family's projections of layer `l` over `m` rows, token-major. glm5next
/// implements it over its q8_0 weights (the gemv at a step, the chunked
/// gemvs or the GEMM front over a batch); Solar over typed sites
/// (`crate::site`: Q4_K, Q6_K, Q5_0) with one quantization of `xn` for the
/// four input sites.
pub trait KdaProj {
    /// q·k·v, `f_a`, `g_a`, β's raw rows of the normed rows `xn`, then
    /// `f = f_b · fa` and `z = g_b · ga`; the order is the family's.
    fn input(
        &mut self,
        gpu: &Gpu,
        l: usize,
        m: usize,
        xn: &DeviceBuffer<f32>,
        y: KdaIn<'_>,
    ) -> Result<(), GpuError>;

    /// `out = o_proj · gated`.
    fn output(
        &mut self,
        gpu: &Gpu,
        l: usize,
        m: usize,
        gated: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError>;
}

/// Enqueue layer `l`'s KDA mixer over `m` rows on `stream` (module doc):
/// the norm, the family's input projections, the conv-prep at `d.rule`, the delta
/// step over `st`'s lane, the gated norm, the output projection. A rule no
/// entry runs is refused by name ([`KdaRule::check`] at load).
#[allow(
    clippy::too_many_arguments,
    reason = "the launch context, the family's projections and the layer's four parts, each named as the module doc names it (rust-quality R8)"
)]
pub fn enqueue(
    gpu: &Gpu,
    stream: &CudaStream,
    k: &LinearKernels,
    proj: &mut impl KdaProj,
    (l, m, d): (usize, usize, &KdaDims),
    v: &KdaVecs<'_>,
    st: KdaState<'_>,
    b: KdaBufs<'_>,
) -> Result<(), GpuError> {
    let KdaState {
        state,
        stamp,
        ring,
        lane,
        lanes,
        each,
        row,
    } = st;
    enqueue_with(gpu, stream, k, proj, (l, m, d), v, ring, b, |r| {
        k.delta.enqueue_kda_delta_lanes(
            stream,
            KdaLanesArgs {
                lanes: DeltaLanesArgs {
                    delta: DeltaArgs {
                        qkv: r.conv,
                        beta: r.beta,
                        decay: r.decay,
                        lane,
                        lane_at: 0,
                        lanes,
                        shape: d.shape,
                        m,
                        fault: r.fault,
                        o: r.o,
                        state,
                    },
                    each,
                    pos: r.pos,
                    stamp,
                },
                row,
            },
        )
    })
}

/// The rows the delta step reads and the output it leaves, of a mixer's run ([`enqueue_with`]).
pub struct DeltaRows<'a> {
    pub conv: &'a DeviceBuffer<f32>,
    pub beta: &'a DeviceBuffer<f32>,
    pub decay: &'a DeviceBuffer<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub fault: FaultSink,
    pub o: &'a mut DeviceBuffer<f32>,
}

/// [`enqueue`] over the conv ring `ring` with the delta step's launch the caller's own: what a store that
/// keeps more than a lane of state gives ([`super::kda_records`]).
///
/// # Errors
/// As [`enqueue`], and `delta`'s.
#[allow(
    clippy::too_many_arguments,
    reason = "the launches' kernels, sites, layer, ring, rows and delta step"
)]
pub fn enqueue_with(
    gpu: &Gpu,
    stream: &CudaStream,
    k: &LinearKernels,
    proj: &mut impl KdaProj,
    (l, m, d): (usize, usize, &KdaDims),
    v: &KdaVecs<'_>,
    ring: &mut DeviceBuffer<f32>,
    b: KdaBufs<'_>,
    delta: impl FnOnce(DeltaRows<'_>) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    around((gpu, stream, k), proj, (l, m, d), v, b, |mut r| {
        r.prepare((stream, k), (m, d), v, ring)?;
        delta(DeltaRows {
            conv: r.conv,
            beta: r.beta,
            decay: r.decay,
            pos: r.pos,
            fault: r.fault,
            o: r.o,
        })
    })
}

/// Consecutive rows of a mixer's run that are one sequence's, and the store they run on.
pub struct KdaSeq<'a> {
    pub rows: Range<usize>,
    pub st: KdaState<'a>,
}

/// [`enqueue`] over the rows of several sequences, each over its own store: the norms and the projections run
/// once over all `m` rows, the conv-prep and the delta step once a sequence over its rows, in the order of
/// `seqs`. Each sequence's rows are the launches of its rows alone, bit for bit, so a run of `n` sequences is
/// [`KdaRule::launches`]' recurrent ones `n - 1` times more than a run of one. `pos` holds each sequence's
/// rows at consecutive positions.
///
/// # Errors
/// As [`enqueue`], and by name for sequences whose rows are not the run's, each once in order.
#[allow(
    clippy::too_many_arguments,
    reason = "the launches' kernels, sites, layer, sequences and rows"
)]
pub fn enqueue_seqs(
    gpu: &Gpu,
    stream: &CudaStream,
    k: &LinearKernels,
    proj: &mut impl KdaProj,
    (l, m, d): (usize, usize, &KdaDims),
    v: &KdaVecs<'_>,
    seqs: Vec<KdaSeq<'_>>,
    b: KdaBufs<'_>,
) -> Result<(), GpuError> {
    if !tiles(seqs.iter().map(|q| &q.rows), m) {
        return Err(GpuError::shape(
            "mixer_kda::enqueue_seqs",
            format!("layer {l}: sequences whose rows are not the run's {m}, each once in order"),
        ));
    }
    around((gpu, stream, k), proj, (l, m, d), v, b, |mut r| {
        for KdaSeq { rows, st } in seqs {
            r.part(&rows, d.shape, |mut own| {
                own.prepare((stream, k), (rows.len(), d), v, &mut *st.ring)?;
                let delta = DeltaArgs {
                    qkv: own.conv,
                    beta: own.beta,
                    decay: own.decay,
                    lane: st.lane,
                    lane_at: 0,
                    lanes: st.lanes,
                    shape: d.shape,
                    m: rows.len(),
                    fault: own.fault,
                    o: own.o,
                    state: st.state,
                };
                let lanes = DeltaLanesArgs {
                    delta,
                    each: st.each,
                    pos: own.pos,
                    stamp: st.stamp,
                };
                let row = st.row;
                k.delta
                    .enqueue_kda_delta_lanes(stream, KdaLanesArgs { lanes, row })
            })?;
        }
        Ok(())
    })
}

/// Whether `parts` are the rows `0..m`, each once in order and none empty.
fn tiles<'a>(parts: impl Iterator<Item = &'a Range<usize>>, m: usize) -> bool {
    let mut at = 0;
    for r in parts {
        if r.start != at || r.is_empty() {
            return false;
        }
        at = r.end;
    }
    at == m
}

/// The rows the recurrent launches read and write, between a run's projections.
struct Recur<'a> {
    qkv: &'a DeviceBuffer<f32>,
    beta_raw: &'a DeviceBuffer<f32>,
    write_raw: Option<&'a DeviceBuffer<f32>>,
    f: &'a DeviceBuffer<f32>,
    pos: &'a DeviceBuffer<u32>,
    conv: &'a mut DeviceBuffer<f32>,
    beta: &'a mut DeviceBuffer<f32>,
    decay: &'a mut DeviceBuffer<f32>,
    o: &'a mut DeviceBuffer<f32>,
    fault: FaultSink,
}

impl Recur<'_> {
    /// The conv and prep of the `m` rows over `ring`, and the write gate of a rule that has one.
    fn prepare(
        &mut self,
        (stream, k): (&CudaStream, &LinearKernels),
        (m, d): (usize, &KdaDims),
        v: &KdaVecs<'_>,
        ring: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gate, beta_scale) = d.rule.entry(WHAT)?;
        k.conv.enqueue_kda_conv_prep(
            stream,
            KdaConvArgs {
                x: self.qkv,
                b_raw: self.beta_raw,
                f: self.f,
                w: v.conv,
                dt_bias: v.dt_bias,
                ssm_a: v.a,
                pos: self.pos,
                shape: d.shape,
                gate,
                beta_scale,
                eps: d.rms_eps,
                m,
                fault: self.fault,
                y: &mut *self.conv,
                beta: &mut *self.beta,
                decay: &mut *self.decay,
                ring,
            },
        )?;
        let Some(w) = self.write_raw else {
            return Ok(());
        };
        k.write_gate.enqueue_write_gate(
            stream,
            WriteGateArgs {
                b: self.beta_raw,
                w,
                shape: d.shape,
                m,
                fault: self.fault,
                y: &mut *self.conv,
            },
        )
    }

    /// Run `f` on rows `r` alone.
    fn part(
        &mut self,
        r: &Range<usize>,
        shape: LinearShape,
        f: impl FnOnce(Recur<'_>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        const WORD: usize = size_of::<f32>();
        let (joined, heads, values) = (shape.channels(), shape.n_v, shape.n_v * HEAD);
        let at = |n: usize| (r.start * n * WORD, r.len() * n);
        let of = |b, n| Window::of(b, at(n).0, at(n).1);
        let (qkv, beta_raw, forget) = (
            of(self.qkv, joined)?,
            of(self.beta_raw, heads)?,
            of(self.f, values)?,
        );
        let write_raw = self.write_raw.map(|w| of(w, heads)).transpose()?;
        let pos = Window::of(self.pos, r.start * size_of::<u32>(), r.len())?;
        let mut conv = WindowMut::of_mut(self.conv, at(joined).0, at(joined).1)?;
        let mut beta = WindowMut::of_mut(self.beta, at(heads).0, at(heads).1)?;
        let mut decay = WindowMut::of_mut(self.decay, at(values).0, at(values).1)?;
        let mut o = WindowMut::of_mut(self.o, at(values).0, at(values).1)?;
        f(Recur {
            qkv: &qkv,
            beta_raw: &beta_raw,
            write_raw: write_raw.as_deref(),
            f: &forget,
            pos: &pos,
            conv: &mut conv,
            beta: &mut beta,
            decay: &mut decay,
            o: &mut o,
            fault: self.fault,
        })
    }
}

/// The launches of a run whose rows need no other row's (the norm, the family's projections, the gated norm),
/// over all `m`, around `recur`, the conv-prep and the delta step.
fn around(
    (gpu, stream, k): (&Gpu, &CudaStream, &LinearKernels),
    proj: &mut impl KdaProj,
    (l, m, d): (usize, usize, &KdaDims),
    v: &KdaVecs<'_>,
    b: KdaBufs<'_>,
    recur: impl FnOnce(Recur<'_>) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    d.rule.entry(WHAT)?;
    let fault = gpu.layer_sink(l)?;
    let KdaBufs {
        x,
        pos,
        xn,
        qkv,
        fa,
        ga,
        beta_raw,
        mut write_raw,
        f,
        z,
        conv,
        beta,
        decay,
        o,
        gated,
        out,
    } = b;
    if d.rule.write_gate != write_raw.is_some() {
        return Err(GpuError::state(
            WHAT,
            "the write projection's rows exactly when the rule has a write gate",
        ));
    }
    gpu.elem()
        .enqueue_rms_norm(stream, x, v.norm, d.rms_eps, d.embd, m, xn)?;
    proj.input(
        gpu,
        l,
        m,
        xn,
        KdaIn {
            qkv: &mut *qkv,
            fa,
            ga,
            beta_raw: &mut *beta_raw,
            write_raw: write_raw.as_deref_mut(),
            f: &mut *f,
            z: &mut *z,
        },
    )?;
    recur(Recur {
        qkv,
        beta_raw,
        write_raw: write_raw.as_deref(),
        f,
        pos,
        conv,
        beta,
        decay,
        o: &mut *o,
        fault,
    })?;
    k.norm_gate.enqueue_norm_gate(
        stream,
        NormGateArgs {
            o,
            z,
            w: v.gate_norm,
            gate: GdnGate::Sigmoid,
            eps: d.rms_eps,
            n_v: d.shape.n_v,
            m,
            fault,
            y: &mut *gated,
        },
    )?;
    proj.output(gpu, l, m, gated, out)
}

#[cfg(test)]
mod tests {
    use super::{KdaDecay, KdaRule, tiles};

    /// Rows that leave a gap, overlap, end short, run past the run's or hold nothing do not tile it: a launch
    /// over them would read another sequence's rows or leave some unwritten.
    #[test]
    fn a_runs_sequences_hold_each_row_once_in_order() {
        let held = |parts: &[std::ops::Range<usize>], m| tiles(parts.iter(), m);
        assert!(held(&[0..1, 1..2], 2) && held(&[0..1, 1..4], 4));
        for parts in [
            &[0..1, 2..3][..],
            &[0..2, 1..3],
            &[1..2, 0..1],
            &[0..1, 1..1, 1..3],
            &[0..1, 1..2],
            &[0..1, 1..4],
            &[],
        ] {
            assert!(!held(parts, 3), "{parts:?}");
        }
    }

    /// The pairs a conv-prep entry runs pass `check` unchanged; every other
    /// pair, and a sigmoid bound that is not below 0, is refused by name.
    #[test]
    fn check_accepts_only_the_pairs_an_entry_runs() {
        let rule = |decay, beta_scale| KdaRule {
            decay,
            beta_scale,
            write_gate: false,
        };
        let sigmoid = |lower_bound| KdaDecay::Sigmoid { lower_bound };
        let write = |r: KdaRule| KdaRule {
            write_gate: true,
            ..r
        };
        for ok in [
            rule(sigmoid(-5.0), 1.0),
            rule(KdaDecay::Softplus, 2.0),
            write(rule(sigmoid(-5.0), 1.0)),
        ] {
            assert_eq!(ok.check("test").unwrap(), ok, "{ok:?}");
        }
        let e = write(rule(KdaDecay::Softplus, 2.0))
            .check("test")
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("test: a write gate scales"), "{e}");
        for bad in [
            rule(sigmoid(-5.0), 2.0),
            rule(KdaDecay::Softplus, 1.0),
            rule(sigmoid(0.0), 1.0),
            rule(sigmoid(5.0), 1.0),
            rule(sigmoid(f32::NAN), 1.0),
            rule(KdaDecay::Softplus, f32::NAN),
        ] {
            let e = bad.check("test").unwrap_err().to_string();
            assert!(
                e.starts_with("test: no conv-prep entry runs "),
                "{bad:?}: {e}"
            );
        }
    }
}
