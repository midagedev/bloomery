//! Host bindings for four-stream gated hyper-connections (`qwen4exp`,
//! `kernels/hc_gated.metal`).
//!
//! The projections (`down`, `inject`, `up`) run through the shared quantized /
//! F32 matvec and GEMM pipelines, while the four small elementwise/reduction
//! launches live here:
//! - [`Kernels::hc_gated_norm`] — per-stream RMSNorm with optional fused init
//!   or combine;
//! - [`Kernels::hc_gated_lo`] — bottleneck SiLU + optional inject `2*sigmoid`;
//! - [`Kernels::hc_gated_mix`] — `mean_s(xn[s] * sigmoid(g[s]))`;
//! - [`Kernels::hc_gated_combine`] — standalone `res[s] += wgt[s] * y`.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::library::{Library, Pipeline};

use super::{Kernels, check_window_len, pack, range, word};

const WHAT: &str = "hc gated";
const NORM_THREADS: usize = 256;
const ELEM_THREADS: usize = 256;

/// Pipelines for `kernels/hc_gated.metal`.
pub(crate) struct Pipelines {
    norm: Pipeline,
    lo: Pipeline,
    mix: Pipeline,
    combine: Pipeline,
    zero: Pipeline,
}

impl Pipelines {
    pub(crate) fn new(library: &Library) -> Result<Self, DeviceError> {
        Ok(Self {
            norm: library.pipeline("hc_gated_norm")?,
            lo: library.pipeline("hc_gated_lo")?,
            mix: library.pipeline("hc_gated_mix")?,
            combine: library.pipeline("hc_gated_combine")?,
            zero: library.pipeline("hc_gated_zero")?,
        })
    }
}

/// Optional fused stream update before per-stream RMSNorm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcNormMode {
    /// Normalize `res` in place without mutating `res`.
    Plain = 0,
    /// Broadcast `y` into every stream of `res`, then normalize.
    Init = 1,
    /// `res[s] = fma(wgt[s], y, res[s])`, then normalize.
    Combine = 2,
}

/// Parameters for [`Kernels::hc_gated_norm`].
pub struct HcNormParams<'w> {
    pub hidden: usize,
    pub streams: usize,
    pub m: usize,
    pub mode: HcNormMode,
    /// Stream tensor `[m][streams][hidden]`, mutated in `Init`/`Combine`.
    pub res: WindowMut<'w, f32, MetalDevice>,
    /// Sublayer output `[m][hidden]` (or embedding in `Init`). Unused in `Plain`.
    pub y: Option<Window<'w, f32, MetalDevice>>,
    /// Inject weights `[m][streams]`. Required in `Combine`.
    pub wgt: Option<Window<'w, f32, MetalDevice>>,
    /// Per-stream RMS gains `[streams][hidden]`.
    pub gamma: Window<'w, f32, MetalDevice>,
    /// Normed streams output `[m][streams][hidden]`.
    pub xn: WindowMut<'w, f32, MetalDevice>,
    pub eps: f32,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::hc_gated_lo`].
pub struct HcLoParams<'w> {
    pub rank: usize,
    pub streams: usize,
    pub m: usize,
    /// Row stride of `down_raw` (`rank` for separate, `rank + streams` for merged).
    pub down_stride: usize,
    /// Row stride of `inj_raw` (`streams` for separate, `rank + streams` for merged).
    pub inj_stride: usize,
    /// Raw down projection output (`m * down_stride`, or sliced at start).
    pub down_raw: Window<'w, f32, MetalDevice>,
    /// Raw inject projection output (`None` for the final mix without combine).
    pub inj_raw: Option<Window<'w, f32, MetalDevice>>,
    /// Bottleneck output `[m][rank]`.
    pub lo: WindowMut<'w, f32, MetalDevice>,
    /// Inject weights output `[m][streams]` (required iff `inj_raw` is `Some`).
    pub wgt: Option<WindowMut<'w, f32, MetalDevice>>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::hc_gated_mix`].
pub struct HcMixParams<'w> {
    pub hidden: usize,
    pub streams: usize,
    pub m: usize,
    /// Normed streams `[m][streams][hidden]`.
    pub xn: Window<'w, f32, MetalDevice>,
    /// Up-projected pre-sigmoid gates `[m][streams][hidden]`.
    pub g: Window<'w, f32, MetalDevice>,
    /// Mixed single-stream output `[m][hidden]`.
    pub mixed: WindowMut<'w, f32, MetalDevice>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::hc_gated_combine`].
pub struct HcCombineParams<'w> {
    pub hidden: usize,
    pub streams: usize,
    pub m: usize,
    pub res: WindowMut<'w, f32, MetalDevice>,
    pub y: Window<'w, f32, MetalDevice>,
    pub wgt: Window<'w, f32, MetalDevice>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

fn refuse(detail: impl Into<String>) -> DeviceError {
    range(WHAT, detail)
}

impl Kernels {
    /// Encode per-stream RMSNorm (with optional fused `Init` or `Combine`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn hc_gated_norm(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: HcNormParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.hidden == 0 || p.streams == 0 || p.m == 0 {
            return Err(refuse(format!(
                "zero shape: hidden={}, streams={}, m={}",
                p.hidden, p.streams, p.m
            )));
        }
        if !p.eps.is_finite() || p.eps <= 0.0 {
            return Err(refuse(format!("eps {} is not finite and positive", p.eps)));
        }
        let wide = p
            .streams
            .checked_mul(p.hidden)
            .ok_or_else(|| refuse("streams * hidden wraps"))?;
        let total =
            p.m.checked_mul(wide)
                .ok_or_else(|| refuse("m * streams * hidden wraps"))?;
        let mh =
            p.m.checked_mul(p.hidden)
                .ok_or_else(|| refuse("m * hidden wraps"))?;
        let ms =
            p.m.checked_mul(p.streams)
                .ok_or_else(|| refuse("m * streams wraps"))?;
        check_window_len(WHAT, "res", p.res.len(), total)?;
        check_window_len(WHAT, "gamma", p.gamma.len(), wide)?;
        check_window_len(WHAT, "xn", p.xn.len(), total)?;
        if p.mode != HcNormMode::Plain {
            let y =
                p.y.as_ref()
                    .ok_or_else(|| refuse("hc_gated_norm Init/Combine needs y"))?;
            check_window_len(WHAT, "y", y.len(), mh)?;
        }
        if p.mode == HcNormMode::Combine {
            let wgt = p
                .wgt
                .as_ref()
                .ok_or_else(|| refuse("hc_gated_norm Combine needs wgt"))?;
            check_window_len(WHAT, "wgt", wgt.len(), ms)?;
        }

        let args = [
            word(WHAT, "hidden", p.hidden)?,
            word(WHAT, "streams", p.streams)?,
            word(WHAT, "m", p.m)?,
            p.mode as u32,
            p.layer,
            p.eps.to_bits(),
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.hc_gated.norm);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of_mut(&p.res)?)?;
        slot.set(Binding::of(p.y.as_ref().unwrap_or(&p.gamma))?)?;
        slot.set(Binding::of(p.wgt.as_ref().unwrap_or(&p.gamma))?)?;
        slot.set(Binding::of(&p.gamma)?)?;
        slot.set(Binding::of_mut(&p.xn)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(ms, 1, NORM_THREADS)
    }

    /// Encode bottleneck `SiLU(down / S)` and optional `2 * sigmoid(inj / S)`.
    #[must_use = "a refused launch encoded nothing"]
    pub fn hc_gated_lo(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: HcLoParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.rank == 0 || p.streams == 0 || p.m == 0 {
            return Err(refuse(format!(
                "zero shape: rank={}, streams={}, m={}",
                p.rank, p.streams, p.m
            )));
        }
        if p.down_stride < p.rank {
            return Err(refuse(format!(
                "down_stride {} < rank {}",
                p.down_stride, p.rank
            )));
        }
        let mr =
            p.m.checked_mul(p.rank)
                .ok_or_else(|| refuse("m * rank wraps"))?;
        let ms =
            p.m.checked_mul(p.streams)
                .ok_or_else(|| refuse("m * streams wraps"))?;
        let down_need = (p.m - 1)
            .checked_mul(p.down_stride)
            .and_then(|v| v.checked_add(p.rank))
            .ok_or_else(|| refuse("down_raw length wraps"))?;
        if p.down_raw.len().get() < down_need {
            return Err(refuse(format!(
                "down_raw holds {} elements, need at least {down_need}",
                p.down_raw.len().get()
            )));
        }
        check_window_len(WHAT, "lo", p.lo.len(), mr)?;
        let has_inject = match (&p.inj_raw, &p.wgt) {
            (Some(inj), Some(wgt)) => {
                if p.inj_stride < p.streams {
                    return Err(refuse(format!(
                        "inj_stride {} < streams {}",
                        p.inj_stride, p.streams
                    )));
                }
                let inj_need = (p.m - 1)
                    .checked_mul(p.inj_stride)
                    .and_then(|v| v.checked_add(p.streams))
                    .ok_or_else(|| refuse("inj_raw length wraps"))?;
                if inj.len().get() < inj_need {
                    return Err(refuse(format!(
                        "inj_raw holds {} elements, need at least {inj_need}",
                        inj.len().get()
                    )));
                }
                check_window_len(WHAT, "wgt", wgt.len(), ms)?;
                1u32
            }
            (None, None) => 0u32,
            _ => {
                return Err(refuse("inj_raw and wgt must both be Some or both be None"));
            }
        };

        let per_tok = p.rank + if has_inject != 0 { p.streams } else { 0 };
        let total =
            p.m.checked_mul(per_tok)
                .ok_or_else(|| refuse("total lo elements wrap"))?;
        let args = [
            word(WHAT, "rank", p.rank)?,
            word(WHAT, "streams", p.streams)?,
            word(WHAT, "m", p.m)?,
            word(WHAT, "down_stride", p.down_stride)?,
            word(WHAT, "inj_stride", p.inj_stride)?,
            has_inject,
            p.layer,
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.hc_gated.lo);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.down_raw)?)?;
        slot.set(Binding::of(p.inj_raw.as_ref().unwrap_or(&p.down_raw))?)?;
        slot.set(Binding::of_mut(&p.lo)?)?;
        slot.set(Binding::of_mut(p.wgt.as_ref().unwrap_or(&p.lo))?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(total.div_ceil(ELEM_THREADS), 1, ELEM_THREADS)
    }

    /// Encode `mixed[t, d] = mean_s(xn[t, s, d] * sigmoid(g[t, s, d]))`.
    #[must_use = "a refused launch encoded nothing"]
    pub fn hc_gated_mix(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: HcMixParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.hidden == 0 || p.streams == 0 || p.m == 0 {
            return Err(refuse(format!(
                "zero shape: hidden={}, streams={}, m={}",
                p.hidden, p.streams, p.m
            )));
        }
        let mh =
            p.m.checked_mul(p.hidden)
                .ok_or_else(|| refuse("m * hidden wraps"))?;
        let total = mh
            .checked_mul(p.streams)
            .ok_or_else(|| refuse("m * streams * hidden wraps"))?;
        check_window_len(WHAT, "xn", p.xn.len(), total)?;
        check_window_len(WHAT, "g", p.g.len(), total)?;
        check_window_len(WHAT, "mixed", p.mixed.len(), mh)?;

        let args = [
            word(WHAT, "hidden", p.hidden)?,
            word(WHAT, "streams", p.streams)?,
            word(WHAT, "m", p.m)?,
            p.layer,
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.hc_gated.mix);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.xn)?)?;
        slot.set(Binding::of(&p.g)?)?;
        slot.set(Binding::of_mut(&p.mixed)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(mh.div_ceil(ELEM_THREADS), 1, ELEM_THREADS)
    }

    /// Encode standalone `res[t, s, d] = fma(wgt[t, s], y[t, d], res[t, s, d])`.
    #[must_use = "a refused launch encoded nothing"]
    pub fn hc_gated_combine(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: HcCombineParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.hidden == 0 || p.streams == 0 || p.m == 0 {
            return Err(refuse(format!(
                "zero shape: hidden={}, streams={}, m={}",
                p.hidden, p.streams, p.m
            )));
        }
        let mh =
            p.m.checked_mul(p.hidden)
                .ok_or_else(|| refuse("m * hidden wraps"))?;
        let ms =
            p.m.checked_mul(p.streams)
                .ok_or_else(|| refuse("m * streams wraps"))?;
        let total = mh
            .checked_mul(p.streams)
            .ok_or_else(|| refuse("m * streams * hidden wraps"))?;
        check_window_len(WHAT, "res", p.res.len(), total)?;
        check_window_len(WHAT, "y", p.y.len(), mh)?;
        check_window_len(WHAT, "wgt", p.wgt.len(), ms)?;

        let args = [
            word(WHAT, "hidden", p.hidden)?,
            word(WHAT, "streams", p.streams)?,
            word(WHAT, "m", p.m)?,
            p.layer,
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.hc_gated.combine);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of_mut(&p.res)?)?;
        slot.set(Binding::of(&p.y)?)?;
        slot.set(Binding::of(&p.wgt)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(total.div_ceil(ELEM_THREADS), 1, ELEM_THREADS)
    }

    /// Zero a float window in place on the active compute encoder.
    #[must_use = "a refused launch encoded nothing"]
    pub fn zero_f32(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        dst: WindowMut<'_, f32, MetalDevice>,
    ) -> Result<(), DeviceError> {
        let len = dst.len().get();
        if len == 0 {
            return Ok(());
        }
        let n = word(WHAT, "zero len", len)?;
        encoder.set_pipeline(&self.hc_gated.zero);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of_mut(&dst)?)?;
        slot.set(Binding::bytes(&n.to_ne_bytes())?)?;
        slot.dispatch_groups(len.div_ceil(ELEM_THREADS), 1, ELEM_THREADS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::MetalDevice;
    use crate::instance::QWEN4_35B_A3B;
    use crate::kernels::{
        AttentionSelRowsParams, AttnCache, Kernels, PLE_DILATION, PLE_RING_ROWS, PLE_TAPS,
        PleConvParams, PleGateParams, QSA_DIM, QSA_HEADS, QSA_POOL, QSA_RING_ROWS, QSA_ROT,
        QsaAppendParams, QsaPoolParams, QsaScoreParams, QsaTopkParams,
    };
    use bloomery_device::{Buffer, Device, Elems, FaultWord, Stream};

    fn deterministic(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
                (u - 0.5) * 2.0
            })
            .collect()
    }

    #[test]
    fn m4_qwen4_hc_gated_matches_reference() {
        let dev = MetalDevice::open(&QWEN4_35B_A3B).expect("open Metal device for QWEN4");
        let k = Kernels::new(&dev).expect("build QWEN4 Metal pipelines");
        let stream = dev.stream();
        let fault = dev.fault_word();
        let hidden = 2048usize;
        let streams = 4usize;
        let rank = 256usize;
        let m = 3usize;
        let eps = 1e-6f32;

        let res_in = deterministic(m * streams * hidden, 1);
        let gamma = deterministic(streams * hidden, 2)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect::<Vec<_>>();
        let down_raw = deterministic(m * (rank + streams), 3);
        let g_raw = deterministic(m * streams * hidden, 4);
        let y_in = deterministic(m * hidden, 5);

        let mut buf_res = dev.upload(stream, &res_in).unwrap();
        let buf_gamma = dev.upload(stream, &gamma).unwrap();
        let mut buf_xn = dev.zeroed::<f32>(stream, Elems(res_in.len())).unwrap();
        let buf_down = dev.upload(stream, &down_raw).unwrap();
        let mut buf_lo = dev.zeroed::<f32>(stream, Elems(m * rank)).unwrap();
        let mut buf_wgt = dev.zeroed::<f32>(stream, Elems(m * streams)).unwrap();
        let buf_g = dev.upload(stream, &g_raw).unwrap();
        let mut buf_mixed = dev.zeroed::<f32>(stream, Elems(m * hidden)).unwrap();
        let buf_y = dev.upload(stream, &y_in).unwrap();

        let mut rec = stream.begin().unwrap();
        {
            let mut enc = rec.compute_encoder().unwrap();
            k.hc_gated_norm(
                &mut enc,
                HcNormParams {
                    hidden,
                    streams,
                    m,
                    mode: HcNormMode::Plain,
                    res: buf_res.whole_mut().unwrap(),
                    y: None,
                    wgt: None,
                    gamma: buf_gamma.whole().unwrap(),
                    xn: buf_xn.whole_mut().unwrap(),
                    eps,
                    layer: 0,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.hc_gated_lo(
                &mut enc,
                HcLoParams {
                    rank,
                    streams,
                    m,
                    down_stride: rank + streams,
                    inj_stride: rank + streams,
                    down_raw: buf_down.whole().unwrap(),
                    inj_raw: Some(
                        buf_down
                            .window(Elems(rank), Elems(down_raw.len() - rank))
                            .unwrap(),
                    ),
                    lo: buf_lo.whole_mut().unwrap(),
                    wgt: Some(buf_wgt.whole_mut().unwrap()),
                    layer: 0,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.hc_gated_mix(
                &mut enc,
                HcMixParams {
                    hidden,
                    streams,
                    m,
                    xn: buf_xn.whole().unwrap(),
                    g: buf_g.whole().unwrap(),
                    mixed: buf_mixed.whole_mut().unwrap(),
                    layer: 0,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.hc_gated_combine(
                &mut enc,
                HcCombineParams {
                    hidden,
                    streams,
                    m,
                    res: buf_res.whole_mut().unwrap(),
                    y: buf_y.whole().unwrap(),
                    wgt: buf_wgt.whole().unwrap(),
                    layer: 0,
                    fault,
                },
            )
            .unwrap();
            enc.end();
        }
        stream.submit(rec).unwrap();
        stream.sync().unwrap();
        assert_eq!(fault.read(stream).unwrap(), None, "no GPU fault");

        let mut got_xn = vec![0.0f32; res_in.len()];
        let mut got_lo = vec![0.0f32; m * rank];
        let mut got_wgt = vec![0.0f32; m * streams];
        let mut got_mixed = vec![0.0f32; m * hidden];
        let mut got_res = vec![0.0f32; res_in.len()];
        dev.read(stream, buf_xn.whole().unwrap(), &mut got_xn)
            .unwrap();
        dev.read(stream, buf_lo.whole().unwrap(), &mut got_lo)
            .unwrap();
        dev.read(stream, buf_wgt.whole().unwrap(), &mut got_wgt)
            .unwrap();
        dev.read(stream, buf_mixed.whole().unwrap(), &mut got_mixed)
            .unwrap();
        dev.read(stream, buf_res.whole().unwrap(), &mut got_res)
            .unwrap();

        let mut max_err = 0.0f32;
        for t in 0..m {
            let mut xn_ref = vec![0.0f32; streams * hidden];
            for s in 0..streams {
                let base = (t * streams + s) * hidden;
                let sq: f32 = res_in[base..base + hidden].iter().map(|&v| v * v).sum();
                let sc = 1.0 / (sq / hidden as f32 + eps).sqrt();
                for d in 0..hidden {
                    let v = (res_in[base + d] * sc) * gamma[s * hidden + d];
                    xn_ref[s * hidden + d] = v;
                    max_err = max_err.max((got_xn[base + d] - v).abs());
                }
            }
            for r in 0..rank {
                let v = down_raw[t * (rank + streams) + r] / streams as f32;
                let want = v / (1.0 + (-v).exp());
                max_err = max_err.max((got_lo[t * rank + r] - want).abs());
            }
            for s in 0..streams {
                let v = down_raw[t * (rank + streams) + rank + s] / streams as f32;
                let want = 2.0 / (1.0 + (-v).exp());
                max_err = max_err.max((got_wgt[t * streams + s] - want).abs());
                for d in 0..hidden {
                    let idx = (t * streams + s) * hidden + d;
                    let comb = want.mul_add(y_in[t * hidden + d], res_in[idx]);
                    max_err = max_err.max((got_res[idx] - comb).abs());
                }
            }
            for d in 0..hidden {
                let mut acc = 0.0f32;
                for s in 0..streams {
                    let g = g_raw[(t * streams + s) * hidden + d];
                    acc += xn_ref[s * hidden + d] / (1.0 + (-g).exp());
                }
                let want = acc / streams as f32;
                max_err = max_err.max((got_mixed[t * hidden + d] - want).abs());
            }
        }
        assert!(max_err < 1e-5, "hc_gated max_err={max_err}");
    }

    #[test]
    fn m4_qwen4_ple_and_qsa_match_reference() {
        let dev = MetalDevice::open(&QWEN4_35B_A3B).expect("open Metal device for QWEN4");
        let k = Kernels::new(&dev).expect("build QWEN4 Metal pipelines");
        let stream = dev.stream();
        let fault = dev.fault_word();

        // --- PLE test (m=5, streams=4, hidden=2048) ---
        let hidden = 2048usize;
        let streams = 4usize;
        let ch = streams * hidden;
        let m = 5usize;
        let eps = 1e-6f32;
        let key = deterministic(m * ch, 10);
        let val = deterministic(m * hidden, 11);
        let x = deterministic(m * ch, 12);
        let kg = deterministic(ch, 13)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect::<Vec<_>>();
        let qg = deterministic(ch, 14)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect::<Vec<_>>();
        let cg = deterministic(ch, 15)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect::<Vec<_>>();
        let cw = deterministic(ch * PLE_TAPS, 16);

        let b_key = dev.upload(stream, &key).unwrap();
        let b_val = dev.upload(stream, &val).unwrap();
        let b_x = dev.upload(stream, &x).unwrap();
        let b_kg = dev.upload(stream, &kg).unwrap();
        let b_qg = dev.upload(stream, &qg).unwrap();
        let b_cg = dev.upload(stream, &cg).unwrap();
        let b_cw = dev.upload(stream, &cw).unwrap();
        let mut b_gv = dev.zeroed::<f32>(stream, Elems(m * ch)).unwrap();
        let mut b_ngv = dev.zeroed::<f32>(stream, Elems(m * ch)).unwrap();
        let mut b_ring = dev
            .zeroed::<f32>(stream, Elems(PLE_RING_ROWS * ch))
            .unwrap();
        let mut b_out = dev.zeroed::<f32>(stream, Elems(m * ch)).unwrap();

        let mut rec = stream.begin().unwrap();
        {
            let mut enc = rec.compute_encoder().unwrap();
            k.ple_gate(
                &mut enc,
                PleGateParams {
                    hidden,
                    streams,
                    m,
                    key: b_key.whole().unwrap(),
                    value: b_val.whole().unwrap(),
                    x: b_x.whole().unwrap(),
                    key_gain: b_kg.whole().unwrap(),
                    q_gain: b_qg.whole().unwrap(),
                    conv_gain: b_cg.whole().unwrap(),
                    gv: b_gv.whole_mut().unwrap(),
                    ngv: b_ngv.whole_mut().unwrap(),
                    eps,
                    layer: 1,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.ple_conv(
                &mut enc,
                PleConvParams {
                    channels: ch,
                    m,
                    pos0: 0,
                    x: b_x.whole().unwrap(),
                    gv: b_gv.whole().unwrap(),
                    ngv: b_ngv.whole().unwrap(),
                    conv_w: b_cw.whole().unwrap(),
                    ring: b_ring.whole_mut().unwrap(),
                    out: b_out.whole_mut().unwrap(),
                    layer: 1,
                    fault,
                },
            )
            .unwrap();
            enc.end();
        }
        stream.submit(rec).unwrap();
        stream.sync().unwrap();
        assert_eq!(fault.read(stream).unwrap(), None, "no PLE GPU fault");
        let mut got_out = vec![0.0f32; m * ch];
        dev.read(stream, b_out.whole().unwrap(), &mut got_out)
            .unwrap();
        assert!(got_out.iter().all(|v| v.is_finite()), "PLE out all finite");

        // --- QSA + selected attention test (ctx=64, kept=4 pools = 16 tokens, m=32) ---
        let ctx = 64usize;
        let kept = 4usize;
        let qm = 32usize;
        let score_stride = ctx / QSA_POOL;
        let list_stride = kept * QSA_POOL + QSA_POOL - 1;

        let raw_k = deterministic(qm * QSA_DIM, 20);
        let raw_q = deterministic(qm * QSA_HEADS * QSA_DIM, 21);
        let iq_gain = vec![1.0f32; QSA_DIM];
        let ik_gain = vec![1.0f32; QSA_DIM];
        let mut rope = vec![0.0f32; ctx * QSA_ROT];
        for p in 0..ctx {
            for i in 0..(QSA_ROT / 2) {
                let ang = (p as f32) * 10000.0f32.powf(-((2 * i) as f32) / QSA_ROT as f32);
                rope[p * QSA_ROT + 2 * i] = ang.cos();
                rope[p * QSA_ROT + 2 * i + 1] = ang.sin();
            }
        }

        let b_rk = dev.upload(stream, &raw_k).unwrap();
        let b_rq = dev.upload(stream, &raw_q).unwrap();
        let b_iqg = dev.upload(stream, &iq_gain).unwrap();
        let b_ikg = dev.upload(stream, &ik_gain).unwrap();
        let b_rope = dev.upload(stream, &rope).unwrap();
        let mut b_qring = dev
            .zeroed::<u16>(stream, Elems(QSA_RING_ROWS * QSA_DIM))
            .unwrap();
        let mut b_pk = dev
            .zeroed::<u16>(stream, Elems((ctx / QSA_POOL) * QSA_DIM))
            .unwrap();
        let mut b_sc = dev.zeroed::<f32>(stream, Elems(qm * score_stride)).unwrap();
        let mut b_tl = dev.zeroed::<u32>(stream, Elems(qm * list_stride)).unwrap();
        let mut b_vl = dev.zeroed::<u32>(stream, Elems(qm)).unwrap();

        let mut rec = stream.begin().unwrap();
        {
            let mut enc = rec.compute_encoder().unwrap();
            k.qsa_pool(
                &mut enc,
                QsaPoolParams {
                    m: qm,
                    pos0: 0,
                    ctx,
                    raw_k: b_rk.whole().unwrap(),
                    ring: b_qring.whole().unwrap(),
                    k_gain: b_ikg.whole().unwrap(),
                    rope: b_rope.whole().unwrap(),
                    pooled_k: b_pk.whole_mut().unwrap(),
                    eps,
                    layer: 3,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.qsa_key_append(
                &mut enc,
                QsaAppendParams {
                    m: qm,
                    pos0: 0,
                    raw_k: b_rk.whole().unwrap(),
                    ring: b_qring.whole_mut().unwrap(),
                    layer: 3,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.qsa_score(
                &mut enc,
                QsaScoreParams {
                    m: qm,
                    pos0: 0,
                    ctx,
                    kept,
                    score_stride,
                    raw_q: b_rq.whole().unwrap(),
                    q_gain: b_iqg.whole().unwrap(),
                    rope: b_rope.whole().unwrap(),
                    pooled_k: b_pk.whole().unwrap(),
                    scores: b_sc.whole_mut().unwrap(),
                    eps,
                    layer: 3,
                    fault,
                },
            )
            .unwrap();
            enc.memory_barrier();
            k.qsa_topk(
                &mut enc,
                QsaTopkParams {
                    m: qm,
                    pos0: 0,
                    ctx,
                    kept,
                    score_stride,
                    list_stride,
                    scores: b_sc.whole().unwrap(),
                    token_list: b_tl.whole_mut().unwrap(),
                    vis_len: b_vl.whole_mut().unwrap(),
                    layer: 3,
                    fault,
                },
            )
            .unwrap();
            enc.end();
        }
        stream.submit(rec).unwrap();
        stream.sync().unwrap();
        assert_eq!(fault.read(stream).unwrap(), None, "no QSA GPU fault");

        let mut got_sc = vec![0.0f32; qm * score_stride];
        let mut got_tl = vec![0u32; qm * list_stride];
        let mut got_vl = vec![0u32; qm];
        dev.read(stream, b_sc.whole().unwrap(), &mut got_sc)
            .unwrap();
        dev.read(stream, b_tl.whole().unwrap(), &mut got_tl)
            .unwrap();
        dev.read(stream, b_vl.whole().unwrap(), &mut got_vl)
            .unwrap();

        let qsa = runtime::qsa::Qsa::new((kept * QSA_POOL) as u32, QSA_POOL as u32).unwrap();
        for t in 0..qm {
            let live = t + 1;
            let want_len = qsa.list_len(live);
            assert_eq!(got_vl[t] as usize, want_len, "row {t} vis_len");
            let row_tl = &got_tl[t * list_stride..t * list_stride + want_len];
            if qsa.selects(live) {
                let complete = qsa.complete(live);
                let row_sc = &got_sc[t * score_stride..t * score_stride + complete];
                let pools = runtime::qsa::select_pools(row_sc, kept);
                let want_tl = runtime::qsa::token_list(qsa, live, &pools);
                assert_eq!(row_tl, want_tl.as_slice(), "row {t} selected tokens");
            } else {
                let want_tl: Vec<u32> = (0..live as u32).collect();
                assert_eq!(row_tl, want_tl.as_slice(), "row {t} dense tokens");
            }
        }

        // --- Selected flash attention smoke on M4 Pro GPU ---
        let g = k.geom().attn;
        let a_q = deterministic(qm * g.qg_len().unwrap(), 30);
        let a_k = deterministic(qm * g.kv_heads * g.head, 31);
        let a_v = deterministic(qm * g.kv_heads * g.head, 32);
        let qgain = vec![1.0f32; g.head];
        let kgain = vec![1.0f32; g.head];
        let b_aq = dev.upload(stream, &a_q).unwrap();
        let b_ak = dev.upload(stream, &a_k).unwrap();
        let b_av = dev.upload(stream, &a_v).unwrap();
        let b_aqg = dev.upload(stream, &qgain).unwrap();
        let b_akg = dev.upload(stream, &kgain).unwrap();
        let mut b_ck = dev
            .zeroed::<u16>(stream, Elems(g.f16_len(ctx).unwrap()))
            .unwrap();
        let mut b_cv = dev
            .zeroed::<u16>(stream, Elems(g.f16_len(ctx).unwrap()))
            .unwrap();
        let mut b_aout = dev
            .zeroed::<f32>(stream, Elems(qm * g.out_len().unwrap()))
            .unwrap();

        let mut rec = stream.begin().unwrap();
        {
            let mut enc = rec.compute_encoder().unwrap();
            k.attention_sel_rows(
                &mut enc,
                AttentionSelRowsParams {
                    head_dim: g.head,
                    query_heads: g.query_heads,
                    kv_heads: g.kv_heads,
                    ctx,
                    eps,
                    layer: 3,
                    from: 0,
                    rows: qm,
                    q: b_aq.whole().unwrap(),
                    q_stride: g.qg_len().unwrap(),
                    k: b_ak.whole().unwrap(),
                    k_stride: g.kv_heads * g.head,
                    v: b_av.whole().unwrap(),
                    v_stride: g.kv_heads * g.head,
                    q_gain: Some(b_aqg.whole().unwrap()),
                    k_gain: Some(b_akg.whole().unwrap()),
                    rope: b_rope.whole().unwrap(),
                    cache: AttnCache::F16 {
                        k: b_ck.whole_mut().unwrap(),
                        v: b_cv.whole_mut().unwrap(),
                    },
                    token_list: b_tl.whole().unwrap(),
                    list_stride,
                    vis_len: b_vl.whole().unwrap(),
                    out: b_aout.whole_mut().unwrap(),
                    out_stride: g.out_len().unwrap(),
                    fault,
                },
            )
            .unwrap();
            enc.end();
        }
        stream.submit(rec).unwrap();
        stream.sync().unwrap();
        assert_eq!(fault.read(stream).unwrap(), None, "no sel-attn GPU fault");
        let mut got_aout = vec![0.0f32; qm * g.out_len().unwrap()];
        dev.read(stream, b_aout.whole().unwrap(), &mut got_aout)
            .unwrap();
        assert!(
            got_aout.iter().all(|v| v.is_finite()),
            "sel-attn out all finite"
        );
        let _ = PLE_DILATION;
    }
}
