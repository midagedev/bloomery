//! The clamped squared ReLU, `relu(s · tanh(x / s))²`: the activation of a
//! non-gated expert or FFN whose square is bounded by a tanh clamp (Mistral 5's
//! `squared_relu_tanh_clamp_scale`, `nvidia/mlp.py` and `nvidia/moe.py`). Its
//! entries, each one launch:
//!
//! - `relu2_clamp_rows`: the rule over `n` f32 values into `y`, the activation
//!   between a dense FFN's two projections (the shared expert, the dense `-`
//!   sublayer), whose sites read f32 rows;
//! - `q5_quantize_q8_sel_clamp_sqr`: the relu² card leg's activation quantizer
//!   (`Q5Kernels::enqueue_quantize_q8_sel_relu_sqr`, `card_leg::Relu2Leg`) with
//!   the clamp in its load: the card slots' up rows quantized as the input of
//!   the down `_sel`, without the activated rows in memory. Its body is the
//!   common 32-value quantizer (`q5::q5_quant_slot`) over [`TanhClampSqr`];
//! - `q8_1_quantize_sel_clamp_sqr` and `q8_1_quantize_rep`: the leg's two
//!   quantizers over the 128-value form, for the stacks whose `_sel` and
//!   grouped GEMM read a `Q8Act`'s planes (the i-quants): the card slots' up
//!   rows through the same load, and a token's row once a slot. Their body is
//!   the common 128-value quantizer (`crate::q8_1_quant_vals`).
//!
//! The rule is computed in f32 with no rounding point, the engine's path; the
//! served model rounds the routed experts' clamped value to bf16 before the
//! square (a verification-side form, `model::arch::mistral5::moe`). A
//! non-finite value passes through the load unchanged, so the quantizer's
//! finiteness check refuses its block and raises [`FaultSite::Q5Quant`] (over
//! the 128-value form [`FaultSite::QuantColumn`]), as the plain relu² quantizer
//! does; `relu2_clamp_rows` raises [`FaultSite::F32Product`] on one and stores
//! it as it is.

use crate::GpuError;
use crate::fault::{FaultSink, FaultSite};
use crate::gemm::GemmAct;
use crate::hybrid::HOST;
use crate::launch_u32;
use crate::q4k_sel::QuantSel;
use crate::q5::{Load, Plain, Q8Blocks32, q5_quant_slot};
use crate::tensor::Q8Act;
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

/// One 128-value block of a slot's column in the q8_1 form, through the load `L`: block `b` of
/// column `j / rep` of `x` into column `j` of the planes where the slot's place `sel[j]` is on the
/// card, by the common quantizer ([`crate::q8_1_quant_vals`]). A slot the host sums is left alone
/// before any load of `x`; a place past the card that is not the host's raises
/// [`FaultSite::ExpertId`], a non-finite value [`FaultSite::QuantColumn`].
///
/// # Safety
/// All 32 lanes of one warp call it with one `(j, b)`, `lane` the calling lane's id, and no other
/// warp of the grid with that pair; `b < 2 · n_sb`, `j < sel.len()`; `x` holds `j / rep + 1` columns
/// of `256 · n_sb` values and the planes `j + 1` columns of their size at `half_it =
/// ceil(n_sb / 2)` and `quad_it = ceil(n_sb / 4)` ([`crate::q8_1_quant_block`]).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn q8_1_quant_slot<L: Load>(
    x: &[f32],
    sel: &[u32],
    (rep, j, b): (usize, usize, usize),
    n_card: u32,
    n_sb: usize,
    (half_it, quad_it): (u32, u32),
    lane: usize,
    q3: &mut DisjointSlice<u64>,
    q4: &mut DisjointSlice<u32>,
    q6: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
    fault: FaultSink,
) {
    // SAFETY: j < sel.len() by the caller's contract.
    let place = unsafe { *sel.get_unchecked(j) };
    if place >= n_card {
        if place != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    let base = (j / rep) * 256 * n_sb + 128 * b + 4 * lane;
    // SAFETY: base + 3 is inside column j / rep of `x` by the caller's contract.
    let v = unsafe {
        [
            L::value(*x.get_unchecked(base)),
            L::value(*x.get_unchecked(base + 1)),
            L::value(*x.get_unchecked(base + 2)),
            L::value(*x.get_unchecked(base + 3)),
        ]
    };
    // SAFETY: the caller's contract is the quantizer's; `v` holds values 128b + 4·lane .. +3 of
    // the column's row.
    let refused = unsafe {
        crate::q8_1_quant_vals(v, j, b, n_sb, half_it, quad_it, lane, q3, q4, q6, s8, d8)
    };
    if refused && lane == 0 {
        fault.raise(FaultSite::QuantColumn);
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

    /// The card slots' up rows through the clamped square ([`TanhClampSqr`] at [`CLAMP_SCALE`]) as
    /// the 128-value input of their down: column `j` of `x` into column `j` of the planes where
    /// `sel[j]` is on the card ([`q8_1_quant_slot`]).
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
            x.len() >= m_cols * 256 * n_sb,
            sel.len() >= m_cols,
            q3.len() >= m_cols * 64 * half_it,
            q4.len() >= m_cols * 256 * quad_it,
            q6.len() >= m_cols * 128 * half_it,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb
        )
    )]
    pub fn q8_1_quantize_sel_clamp_sqr(
        x: &[f32],
        sel: &[u32],
        m_cols: u32,
        n_card: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut q3: DisjointSlice<u64>,
        mut q4: DisjointSlice<u32>,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        let blk = thread::index_1d().get() / 32;
        let blocks = 2 * n_sb as usize;
        if blk >= m_cols as usize * blocks {
            return;
        }
        let at = (1, blk / blocks, blk % blocks);
        let lane = warp::lane_id() as usize;
        // SAFETY: the slot is below m_cols <= sel.len(), its row's column inside `x` and its own
        // inside the planes by the launch contract, whose half_it and quad_it the launcher passes as
        // ceil(n_sb / 2) and ceil(n_sb / 4); one warp a block index, `lane` its id.
        unsafe {
            q8_1_quant_slot::<TanhClampSqr<CLAMP_SCALE_U32>>(
                x,
                sel,
                at,
                n_card,
                n_sb as usize,
                (half_it, quad_it),
                lane,
                &mut q3,
                &mut q4,
                &mut q6,
                &mut s8,
                &mut d8,
                fault,
            )
        }
    }

    /// A token's row once a slot, as the 128-value input of the slots' up: column `j / rep` of `x`
    /// into column `j` of the planes where `sel[j]` is on the card ([`q8_1_quant_slot`]); `rep` the
    /// slots of a token, at least 1, over the first `x_rows` rows of `x`.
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
            x.len() >= x_rows * 256 * n_sb,
            m_cols <= x_rows * rep,
            sel.len() >= m_cols,
            q3.len() >= m_cols * 64 * half_it,
            q4.len() >= m_cols * 256 * quad_it,
            q6.len() >= m_cols * 128 * half_it,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb
        )
    )]
    pub fn q8_1_quantize_rep(
        x: &[f32],
        sel: &[u32],
        x_rows: u32,
        rep: u32,
        m_cols: u32,
        n_card: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut q3: DisjointSlice<u64>,
        mut q4: DisjointSlice<u32>,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // x_rows only bounds the activation in the launch contract.
        let _ = x_rows;
        let blk = thread::index_1d().get() / 32;
        let blocks = 2 * n_sb as usize;
        if blk >= m_cols as usize * blocks {
            return;
        }
        let at = (rep as usize, blk / blocks, blk % blocks);
        let lane = warp::lane_id() as usize;
        // SAFETY: the slot is below m_cols <= sel.len(), its row's column inside `x` and its own
        // inside the planes by the launch contract, whose half_it and quad_it the launcher passes as
        // ceil(n_sb / 2) and ceil(n_sb / 4); one warp a block index, `lane` its id.
        unsafe {
            q8_1_quant_slot::<Plain>(
                x,
                sel,
                at,
                n_card,
                n_sb as usize,
                (half_it, quad_it),
                lane,
                &mut q3,
                &mut q4,
                &mut q6,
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

    /// Enqueue `q8_1_quantize_sel_clamp_sqr`: the card slots' columns `0 .. q.cols.end` of `q.x`
    /// through the clamped square into the 128-value planes `to`, a slot placed off the card left
    /// alone. `scale` must be [`CLAMP_SCALE`]. Refused by name: another scale, columns that do not
    /// start at 0 or pass `to`'s, a place short of the columns, no card expert. One launch.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_sel_clamp_sqr(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        scale: f32,
        to: Planes128<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "Relu2ClampKernels::enqueue_quantize_sel_clamp_sqr";
        if scale.to_bits() != CLAMP_SCALE.to_bits() {
            return Err(GpuError::shape(
                what,
                format!("a clamp scale of {scale}: the entry is compiled for {CLAMP_SCALE} alone"),
            ));
        }
        let l = to.check(what, q, 1)?;
        let prep = self
            .module
            .prepare_q8_1_quantize_sel_clamp_sqr(LaunchConfig1D::new(l.grid, 256, 0))?;
        self.module.q8_1_quantize_sel_clamp_sqr(
            stream, &prep, q.x, q.sel, l.m, l.n_card, l.n_sb, l.half_it, l.quad_it, to.q3, to.q4,
            to.q6, to.s8, to.d8, fault,
        )?;
        Ok(())
    }

    /// Enqueue `q8_1_quantize_rep`: each card slot `j` of `0 .. q.cols.end` gets the q8_1 form of
    /// column `j / rep` of `q.x`, its token's row, in column `j` of `to`; a slot placed off the card
    /// is left alone. Refused by name: `rep` 0 and what
    /// [`Relu2ClampKernels::enqueue_quantize_sel_clamp_sqr`] refuses of `q`. One launch.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_rep(
        &self,
        stream: &CudaStream,
        q: &QuantSel<'_>,
        rep: usize,
        to: Planes128<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "Relu2ClampKernels::enqueue_quantize_rep";
        let l = to.check(what, q, rep)?;
        let prep = self
            .module
            .prepare_q8_1_quantize_rep(LaunchConfig1D::new(l.grid, 256, 0))?;
        self.module.q8_1_quantize_rep(
            stream,
            &prep,
            q.x,
            q.sel,
            launch_u32(what, "x_rows", q.cols.end.div_ceil(rep))?,
            launch_u32(what, "rep", rep)?,
            l.m,
            l.n_card,
            l.n_sb,
            l.half_it,
            l.quad_it,
            to.q3,
            to.q4,
            to.q6,
            to.s8,
            to.d8,
            fault,
        )?;
        Ok(())
    }
}

/// The 128-value form's planes a quantizer writes, of a [`Q8Act`] or a [`GemmAct`] (one layout), and
/// the columns and values a column they hold.
pub struct Planes128<'a> {
    q3: &'a mut DeviceBuffer<u64>,
    q4: &'a mut DeviceBuffer<u32>,
    q6: &'a mut DeviceBuffer<u32>,
    s8: &'a mut DeviceBuffer<i32>,
    d8: &'a mut DeviceBuffer<f32>,
    cols: usize,
    k: usize,
}

impl<'a> From<&'a mut Q8Act> for Planes128<'a> {
    fn from(a: &'a mut Q8Act) -> Planes128<'a> {
        let (cols, k) = (a.m(), a.k());
        Planes128 {
            q3: &mut a.q3,
            q4: &mut a.q4,
            q6: &mut a.q6,
            s8: &mut a.s8,
            d8: &mut a.d8,
            cols,
            k,
        }
    }
}

impl<'a> From<&'a mut GemmAct> for Planes128<'a> {
    fn from(a: &'a mut GemmAct) -> Planes128<'a> {
        let (cols, k) = (a.cols(), a.k());
        let p = a.planes_mut();
        Planes128 {
            q3: p.q3,
            q4: p.q4,
            q6: p.q6,
            s8: p.s8,
            d8: p.d8,
            cols,
            k,
        }
    }
}

/// A 128-value quantizer launch's checked shape, as the entries take it.
struct Launch128 {
    grid: u32,
    m: u32,
    n_card: u32,
    n_sb: u32,
    half_it: u32,
    quad_it: u32,
}

impl Planes128<'_> {
    /// The launch over `q`'s columns, `rep` of them a column of `q.x`; refused by name as the
    /// launchers say.
    fn check(
        &self,
        what: &'static str,
        q: &QuantSel<'_>,
        rep: usize,
    ) -> Result<Launch128, GpuError> {
        let (k, m) = (self.k, q.cols.end);
        if q.cols.start != 0
            || m == 0
            || rep == 0
            || m > self.cols
            || q.x.len() < m.div_ceil(rep) * k
            || q.sel.len() < m
            || q.n_card == 0
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "columns {:?} at {rep} a row of {k} values from {} into {} columns, {} places, \
                     a card of {} experts: the columns from 0, non-empty and inside the planes, a \
                     row for each, a place a column, at least one expert",
                    q.cols,
                    q.x.len(),
                    self.cols,
                    q.sel.len(),
                    q.n_card
                ),
            ));
        }
        let n_sb = k / 256;
        Ok(Launch128 {
            grid: launch_u32(what, "grid", (m * 2 * n_sb).div_ceil(8))?,
            m: launch_u32(what, "m_cols", m)?,
            n_card: launch_u32(what, "n_card", q.n_card)?,
            n_sb: launch_u32(what, "n_sb", n_sb)?,
            half_it: launch_u32(what, "half_it", n_sb.div_ceil(2))?,
            quad_it: launch_u32(what, "quad_it", n_sb.div_ceil(4))?,
        })
    }
}
