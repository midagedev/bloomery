//! Host bindings for per-layer n-gram embedding (`qwen4exp`, `kernels/ple.metal`).
//!
//! Two launches:
//! - [`Kernels::ple_gate`] — per `(token, stream)` RMSNorm(key)·RMSNorm(x) -> gate -> `gv`, `ngv`.
//! - [`Kernels::ple_conv`] — causal 4-tap dilation-3 depthwise conv + SiLU + stream add + ring update.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::library::{Library, Pipeline};

use super::{Kernels, check_window_len, pack, range, word};

const WHAT: &str = "ple";
const GATE_THREADS: usize = 256;
const CONV_THREADS: usize = 128;

/// Conv taps (`ple.conv_kernel`).
pub const PLE_TAPS: usize = 4;
/// Conv dilation (`ple.ngram_size`).
pub const PLE_DILATION: usize = 3;
/// Conv history reach `(TAPS - 1) * DILATION`.
pub const PLE_HIST: usize = (PLE_TAPS - 1) * PLE_DILATION;
/// Slots of the conv ring (`HIST + PASS_ROWS` = 17).
pub const PLE_RING_ROWS: usize = 17;

/// Pipelines for `kernels/ple.metal`.
pub(crate) struct Pipelines {
    gate: Pipeline,
    conv: Pipeline,
}

impl Pipelines {
    pub(crate) fn new(library: &Library) -> Result<Self, DeviceError> {
        Ok(Self {
            gate: library.pipeline("ple_gate")?,
            conv: library.pipeline("ple_conv")?,
        })
    }
}

/// Parameters for [`Kernels::ple_gate`].
pub struct PleGateParams<'w> {
    pub hidden: usize,
    pub streams: usize,
    pub m: usize,
    /// Projected keys `[m][streams][hidden]`.
    pub key: Window<'w, f32, MetalDevice>,
    /// Projected values `[m][hidden]`.
    pub value: Window<'w, f32, MetalDevice>,
    /// Input streams `[m][streams][hidden]`.
    pub x: Window<'w, f32, MetalDevice>,
    /// Gains `[streams][hidden]`.
    pub key_gain: Window<'w, f32, MetalDevice>,
    pub q_gain: Window<'w, f32, MetalDevice>,
    pub conv_gain: Window<'w, f32, MetalDevice>,
    /// Outputs `[m][streams][hidden]`.
    pub gv: WindowMut<'w, f32, MetalDevice>,
    pub ngv: WindowMut<'w, f32, MetalDevice>,
    pub eps: f32,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::ple_conv`].
pub struct PleConvParams<'w> {
    pub channels: usize,
    pub m: usize,
    pub pos0: u32,
    pub x: Window<'w, f32, MetalDevice>,
    pub gv: Window<'w, f32, MetalDevice>,
    pub ngv: Window<'w, f32, MetalDevice>,
    /// `[channels][PLE_TAPS]`.
    pub conv_w: Window<'w, f32, MetalDevice>,
    /// `[PLE_RING_ROWS][channels]`.
    pub ring: WindowMut<'w, f32, MetalDevice>,
    /// `[m][channels]`.
    pub out: WindowMut<'w, f32, MetalDevice>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

fn refuse(detail: impl Into<String>) -> DeviceError {
    range(WHAT, detail)
}

impl Kernels {
    /// Encode PLE gate (`ple_gate`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn ple_gate(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: PleGateParams<'_>,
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
        check_window_len(WHAT, "key", p.key.len(), total)?;
        check_window_len(WHAT, "value", p.value.len(), mh)?;
        check_window_len(WHAT, "x", p.x.len(), total)?;
        check_window_len(WHAT, "key_gain", p.key_gain.len(), wide)?;
        check_window_len(WHAT, "q_gain", p.q_gain.len(), wide)?;
        check_window_len(WHAT, "conv_gain", p.conv_gain.len(), wide)?;
        check_window_len(WHAT, "gv", p.gv.len(), total)?;
        check_window_len(WHAT, "ngv", p.ngv.len(), total)?;

        let inv_sqrt_hidden = 1.0f32 / (p.hidden as f32).sqrt();
        let args = [
            word(WHAT, "hidden", p.hidden)?,
            word(WHAT, "streams", p.streams)?,
            word(WHAT, "m", p.m)?,
            p.layer,
            p.eps.to_bits(),
            inv_sqrt_hidden.to_bits(),
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.ple.gate);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.key)?)?;
        slot.set(Binding::of(&p.value)?)?;
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of(&p.key_gain)?)?;
        slot.set(Binding::of(&p.q_gain)?)?;
        slot.set(Binding::of(&p.conv_gain)?)?;
        slot.set(Binding::of_mut(&p.gv)?)?;
        slot.set(Binding::of_mut(&p.ngv)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(ms, 1, GATE_THREADS)
    }

    /// Encode PLE depthwise conv + residual add + ring commit (`ple_conv`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn ple_conv(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: PleConvParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.channels == 0 || p.m == 0 {
            return Err(refuse(format!(
                "zero shape: channels={}, m={}",
                p.channels, p.m
            )));
        }
        let total =
            p.m.checked_mul(p.channels)
                .ok_or_else(|| refuse("m * channels wraps"))?;
        let cw = p
            .channels
            .checked_mul(PLE_TAPS)
            .ok_or_else(|| refuse("channels * PLE_TAPS wraps"))?;
        let ring = p
            .channels
            .checked_mul(PLE_RING_ROWS)
            .ok_or_else(|| refuse("channels * PLE_RING_ROWS wraps"))?;
        check_window_len(WHAT, "x", p.x.len(), total)?;
        check_window_len(WHAT, "gv", p.gv.len(), total)?;
        check_window_len(WHAT, "ngv", p.ngv.len(), total)?;
        check_window_len(WHAT, "conv_w", p.conv_w.len(), cw)?;
        check_window_len(WHAT, "ring", p.ring.len(), ring)?;
        check_window_len(WHAT, "out", p.out.len(), total)?;

        let args = [
            word(WHAT, "channels", p.channels)?,
            word(WHAT, "m", p.m)?,
            p.pos0,
            p.layer,
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.ple.conv);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.x)?)?;
        slot.set(Binding::of(&p.gv)?)?;
        slot.set(Binding::of(&p.ngv)?)?;
        slot.set(Binding::of(&p.conv_w)?)?;
        slot.set(Binding::of_mut(&p.ring)?)?;
        slot.set(Binding::of_mut(&p.out)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.channels.div_ceil(CONV_THREADS), 1, CONV_THREADS)
    }
}
