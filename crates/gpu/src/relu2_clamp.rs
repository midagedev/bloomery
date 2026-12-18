//! The clamped squared ReLU, `relu(s · tanh(x / s))²`: the activation of a
//! non-gated expert or FFN whose square is bounded by a tanh clamp (Mistral 5's
//! `squared_relu_tanh_clamp_scale`, `nvidia/mlp.py` and `nvidia/moe.py`). Two
//! entries, each one launch:
//!
//! - `relu2_clamp_rows`: the rule over `n` f32 values into `y`, the activation
//!   between a dense FFN's two projections (the shared expert, the dense `-`
//!   sublayer), whose sites read f32 rows;
//! - `q5_quantize_q8_sel_clamp_sqr`: the relu² card leg's activation quantizer
//!   (`Q5Kernels::enqueue_quantize_q8_sel_relu_sqr`, `card_leg::Relu2Leg`) with
//!   the clamp in its load: the card slots' up rows quantized as the input of
//!   the down `_sel`, without the activated rows in memory. Its body is the
//!   common 32-value quantizer (`q5::q5_quant_slot`) over [`TanhClampSqr`].
//!
//! The rule is computed in f32 with no rounding point, the engine's path; the
//! served model rounds the routed experts' clamped value to bf16 before the
//! square (a verification-side form, `model::arch::mistral5::moe`). A
//! non-finite value passes through the load unchanged, so the quantizer's
//! finiteness check refuses its block and raises [`FaultSite::Q5Quant`], as the
//! plain relu² quantizer does; `relu2_clamp_rows` raises
//! [`FaultSite::F32Product`] on one and stores it as it is.

use crate::GpuError;
use crate::fault::{FaultSink, FaultSite};
use crate::launch_u32;
use crate::q4k_sel::QuantSel;
use crate::q5::{Load, Q8Blocks32, q5_quant_slot};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// The clamp scale the quantizer entry is compiled for: Mistral 5 Nano's and
/// Flash's `squared_relu_tanh_clamp_scale`. Another scale is refused by name at
/// the launch ([`Relu2ClampKernels::enqueue_quantize_q8_sel_clamp_sqr`]); the
/// rows entry takes any finite positive scale.
pub const CLAMP_SCALE: f32 = 16.0;

/// [`CLAMP_SCALE`] as the quantizer's const parameter.
const CLAMP_SCALE_U32: u32 = 16;
const _: () = assert!(CLAMP_SCALE_U32 as f32 == CLAMP_SCALE);

/// `relu(s · tanh(x / s))²` in f32 for a finite `x`, a non-finite `x` as it
/// is. `x / s` and `s · t` are two rounded products (no fused step), the
/// relu keeps the sign test of the host rule (`f32::max` would map a NaN to 0).
#[inline(always)]
pub fn clamped_relu2(x: f32, s: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let c = s * (x / s).tanh();
    let r = if c > 0.0 { c } else { 0.0 };
    r * r
}

/// The quantizer's load: [`clamped_relu2`] at the scale `S`.
pub(crate) struct TanhClampSqr<const S: u32>;

impl<const S: u32> Load for TanhClampSqr<S> {
    #[inline(always)]
    fn value(v: f32) -> f32 {
        clamped_relu2(v, S as f32)
    }
}

#[cuda_module]
mod relu2_clamp_kernels {
    use super::*;

    /// `y[i] = relu(s · tanh(x[i] / s))²` over `n` values ([`clamped_relu2`]),
    /// a square below the f32 normal range stored as 0; a non-finite value
    /// raises [`FaultSite::F32Product`] and is stored as it is.
    ///
    /// The flush is for the product that reads `y`: the prompt GEMM's MMA tile
    /// replays every column holding a subnormal on its exact owner
    /// (`gemm::f32tile::mma_fits`), and a clamped square below `2^-126` (a
    /// clamp below `2^-63`) is common in Mistral 5's shared-expert and dense
    /// FFN rows. Measured 2026-12-18 on the 5090, Nano's 4096-id prompt at 256
    /// rows: the shared expert's down GEMM 4.61 ms a call with them, 0.17 ms
    /// for the same shape on rows without; the value moves by under `2^-126`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), requires = (x.len() >= n, y.len() >= n))]
    pub fn relu2_clamp_rows(
        x: &[f32],
        n: u32,
        s: f32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        let v = x[i];
        if !v.is_finite() {
            fault.raise(FaultSite::F32Product);
        }
        // The square is never negative; a NaN fails the compare and is stored as it is.
        let r = clamped_relu2(v, s);
        let r = if r < f32::MIN_POSITIVE { 0.0 } else { r };
        // SAFETY: i < n <= y.len() by the launch contract; each thread owns i.
        unsafe {
            *y.get_unchecked_mut(i) = r;
        }
    }

    /// `q5_quantize_q8_sel_relu_sqr` over the clamped square
    /// ([`TanhClampSqr`] at [`CLAMP_SCALE`]): the card slots' up rows
    /// quantized as the 32-value input of their down `_sel`; a slot the run
    /// places off the card is left alone, a place past the card that is not
    /// the host's raises [`FaultSite::ExpertId`].
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= (c0 + m_cols) * k_blocks * 32,
            sel.len() >= m_cols,
            q.len() >= (c0 + m_cols) * q_stride,
            s8.len() >= (c0 + m_cols) * k_blocks,
            d8.len() >= (c0 + m_cols) * k_blocks
        )
    )]
    pub fn q5_quantize_q8_sel_clamp_sqr(
        x: &[f32],
        sel: &[u32],
        c0: u32,
        m_cols: u32,
        n_card: u32,
        n_groups: u32,
        k_blocks: u32,
        q_stride: u32,
        mut q: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        if grp >= m_cols as usize * n_groups as usize {
            return;
        }
        let (j, g) = (grp / n_groups as usize, grp % n_groups as usize);
        let lane = warp::lane_id() as usize;
        // SAFETY: j < m_cols <= sel.len(), column c0 + j < c0 + m_cols of `x`
        // and the outputs by the launch contract; the group index is
        // warp-uniform.
        unsafe {
            q5_quant_slot::<TanhClampSqr<CLAMP_SCALE_U32>>(
                x,
                sel,
                1,
                c0 as usize,
                j,
                g,
                n_card,
                k_blocks,
                q_stride,
                lane,
                &mut q,
                &mut s8,
                &mut d8,
                fault,
            )
        }
    }
}

/// The loaded module. Owns no stream: every enqueue takes the caller's, so the
/// launches order with the step and are capturable.
pub struct Relu2ClampKernels {
    module: relu2_clamp_kernels::LoadedModule,
}

impl Relu2ClampKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Relu2ClampKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the
        // module above; every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(relu2_clamp_kernels, ctx)? };
        Ok(Relu2ClampKernels { module })
    }

    /// Enqueue `y = relu(s · tanh(x / s))²` over the first `n` values of `x`.
    /// `s` finite and above 0, `x` and `y` at least `n` values. One launch.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_rows(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        n: usize,
        s: f32,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Relu2ClampKernels::enqueue_rows";
        if n == 0 || x.len() < n || y.len() < n || !(s.is_finite() && s > 0.0) {
            return Err(GpuError::shape(
                what,
                format!(
                    "{n} values (at least one) from {} into {}, scale {s} (finite, above 0)",
                    x.len(),
                    y.len()
                ),
            ));
        }
        let n = launch_u32(what, "n", n)?;
        let prep =
            self.module
                .prepare_relu2_clamp_rows(LaunchConfig1D::new(n.div_ceil(256), 256, 0))?;
        self.module
            .relu2_clamp_rows(stream, &prep, x, n, s, fault, y)?;
        Ok(())
    }

    /// Enqueue `q5_quantize_q8_sel_clamp_sqr`: the card slots' columns
    /// `q.cols` of `q.x` (`act.k()` values each) through the clamped square
    /// into `act`, a slot placed off the card (`q.sel` at or past `q.n_card`)
    /// left alone. `scale` must be [`CLAMP_SCALE`], the one the entry is
    /// compiled for; another is refused by name, as are columns outside `act`,
    /// a place short of the columns, or no card expert. One launch.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_q8_sel_clamp_sqr(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        scale: f32,
        act: &mut Q8Blocks32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "Relu2ClampKernels::enqueue_quantize_q8_sel_clamp_sqr";
        if scale.to_bits() != CLAMP_SCALE.to_bits() {
            return Err(GpuError::shape(
                what,
                format!("a clamp scale of {scale}: the entry is compiled for {CLAMP_SCALE} alone"),
            ));
        }
        let (k, m) = (act.k(), q.cols.len());
        if m == 0
            || q.cols.end > act.m()
            || q.x.len() < q.cols.end * k
            || q.sel.len() < m
            || q.n_card == 0
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "columns {:?} of {k} values from {} values into {} columns, {} places, a card \
                     of {} experts: the columns non-empty and inside both, a place a column, at \
                     least one expert",
                    q.cols,
                    q.x.len(),
                    act.m(),
                    q.sel.len(),
                    q.n_card
                ),
            ));
        }
        let (k_blocks, q_stride) = (k / 32, act.q_stride());
        let n_groups = k_blocks.div_ceil(4);
        let grid = launch_u32(what, "grid", m * n_groups)?;
        let prep = self
            .module
            .prepare_q5_quantize_q8_sel_clamp_sqr(LaunchConfig1D::new(grid.div_ceil(8), 256, 0))?;
        self.module.q5_quantize_q8_sel_clamp_sqr(
            stream,
            &prep,
            q.x,
            q.sel,
            launch_u32(what, "c0", q.cols.start)?,
            launch_u32(what, "m_cols", m)?,
            launch_u32(what, "n_card", q.n_card)?,
            launch_u32(what, "n_groups", n_groups)?,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", q_stride)?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        Ok(())
    }
}
