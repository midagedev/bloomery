//! Mistral 5's latent MoE pieces that are this architecture's alone: the shapes of an `E` block
//! ([`MoeSpec`]) and the join of the routed slots, `latent_sum_norm` — the slots' rows weighted and
//! summed in slot order, then `routed_expert_norm` (one RMS norm over the summed latent, its weight
//! multiplying directly), in one launch.
//!
//! Everything else of the routed branch is common code: the router is
//! `bloomery_gpu::route_body::sigmoid_keyed_512_10`, the experts run through the common card leg's
//! relu² form with the clamped square (`card_leg::Relu2Leg::enqueue_clamped`), and the latent
//! projections are dense sites by name ([`crate::lin`]).
//!
//! The join reads each slot's row from the card's rows or from a host tier's rows by the slot's
//! place (`sel[slot] < n_card`: the card's), so the placement round's host tier lands its rows in a
//! buffer of its own and this launch joins both, in slot order, with no copy; an all-card program
//! passes the card's rows for both and `n_card` the router's expert count.
//!
//! A placed step's join at Nano's latent width runs `latent_sum_norm_hsum_768`: a value a lane, every
//! read issued at once, the sum of squares in pairs of f32 ([`crate::dsum`]).

use crate::dsum::Pair;
use crate::wide::{LANE_ROWS, norm_scale};
use bloomery_gpu::relu2_clamp::CLAMP_SCALE;
use bloomery_gpu::route_body::sigmoid_keyed_512_10::{self, BiasSpace};
use bloomery_gpu::{FaultSink, FaultSite, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Experts a router scores: the router instance's.
pub const N_EXPERT: usize = sigmoid_keyed_512_10::N_EXPERT;
/// Experts a token routes to: the router instance's.
pub const N_USED: usize = sigmoid_keyed_512_10::N_USED;

/// Threads of a join block: one block a token.
const JOIN_THREADS: u32 = 256;

/// The one latent width `latent_sum_norm_hsum_768` runs, a lane a value.
const LANE_LATENT: usize = 768;
// The entry's `launch_bounds`, contract block, slot loads and shared arrays are literals.
const _: () = assert!(LANE_LATENT == 768 && N_USED == 10);

/// The shapes and scalars of an `E` block (`params.json` `moe`, `norm_eps`,
/// `squared_relu_tanh_clamp_scale`). The expert and pick counts are the router instance's
/// ([`N_EXPERT`], [`N_USED`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeSpec {
    /// `moe.expert_latent_dim` (Nano 768, Flash 1536).
    pub latent: usize,
    /// `moe.expert_hidden_dim` (Nano 4096, Flash 7168).
    pub expert_ff: usize,
    /// The shared expert's width (its `w1` rows; Nano 4096).
    pub shared_ff: usize,
    /// `moe.routed_scale` (3.16).
    pub routed_scale: f32,
    /// `squared_relu_tanh_clamp_scale` (16).
    pub clamp_scale: f32,
    /// `norm_eps`, the routed norm's (1e-5).
    pub eps: f32,
    /// `moe.router_bias_space` (Nano the score, Flash the logit).
    pub space: BiasSpace,
}

impl MoeSpec {
    /// Widths the launches run: the latent and the expert width multiples of 32 (the 32-value
    /// blocks of the experts' stacks and their activation), the shared width above 0, the scales
    /// finite, and the clamp scale the one the routed experts' quantizer is compiled for
    /// ([`CLAMP_SCALE`]): another is refused here, at the load, not by the quantizer's first
    /// launch (`Relu2ClampKernels::enqueue_quantize_q8_sel_clamp_sqr`).
    pub fn check(&self, what: &'static str) -> Result<(), GpuError> {
        let ok = self.latent > 0
            && self.latent.is_multiple_of(32)
            && self.expert_ff > 0
            && self.expert_ff.is_multiple_of(32)
            && self.shared_ff > 0
            && self.routed_scale.is_finite()
            && self.clamp_scale.is_finite()
            && self.clamp_scale > 0.0
            && self.eps.is_finite();
        if !ok {
            return Err(GpuError::shape(
                what,
                format!(
                    "{self:?}: latent and expert width positive multiples of 32, a shared width, \
                     finite scales"
                ),
            ));
        }
        if self.clamp_scale.to_bits() != CLAMP_SCALE.to_bits() {
            return Err(GpuError::shape(
                what,
                format!(
                    "squared_relu_tanh_clamp_scale {}: the routed experts' quantizer is compiled \
                     for {CLAMP_SCALE} alone",
                    self.clamp_scale
                ),
            ));
        }
        Ok(())
    }
}

#[cuda_module]
mod moe_kernels {
    use super::*;

    /// The join of token `blockIdx.x` of `m`: per latent index `i`, `sum = Σ_s w[s] · row_s[i]`
    /// over the token's `u` slots in slot order (each product rounded, then added: the host's
    /// `s += weight · o`), `row_s` the card's (`card`) where the slot's place is below `n_card`
    /// and the host tier's (`host`) otherwise, both slot-major `[m·u][l]`; then
    /// `out = sum · rsqrt(mean(sum²) + eps) · gain`, the f32 squares summed in f64. A sum whose
    /// squares are not finite raises [`FaultSite::F32Product`].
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
            card.len() >= m * u * l,
            host.len() >= m * u * l,
            sel.len() >= m * u,
            w.len() >= m * u,
            gain.len() >= l,
            sum.len() >= m * l,
            out.len() >= m * l
        )
    )]
    pub fn latent_sum_norm(
        card: &[f32],
        host: &[f32],
        sel: &[u32],
        w: &[f32],
        gain: &[f32],
        n_card: u32,
        u: u32,
        l: u32,
        m: u32,
        eps: f32,
        mut sum: DisjointSlice<f32>,
        mut out: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let t = thread::blockIdx_x() as usize;
        // Block-uniform: no barrier below is skipped by part of a block.
        if t >= m as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let (us, ls) = (u as usize, l as usize);
        let mut ss = 0.0f64;
        let mut i = tid;
        while i < ls {
            let mut acc = 0.0f32;
            let mut s = 0usize;
            while s < us {
                let slot = t * us + s;
                let v = if sel[slot] < n_card {
                    card[slot * ls + i]
                } else {
                    host[slot * ls + i]
                };
                acc = add_rn_f32(acc, mul_rn_f32(w[slot], v));
                s += 1;
            }
            // SAFETY: t·l + i < m·l <= sum.len() by the launch contract; this thread owns i.
            unsafe { *sum.get_unchecked_mut(t * ls + i) = acc };
            ss += f64::from(mul_rn_f32(acc, acc));
            i += JOIN_THREADS as usize;
        }
        // SAFETY: SS and SCALE are this block's own shared arrays; the raw form reaches each
        // `static mut` without a reference.
        let (ps, pk) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut SS),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        // SAFETY: tid < 256, the array's length; each thread writes its own slot before the
        // barrier that publishes it.
        unsafe { *ps.add(tid) = ss };
        thread::sync_threads();
        if tid == 0 {
            let mut total = 0.0f64;
            let mut j = 0usize;
            while j < JOIN_THREADS as usize {
                // SAFETY: j < 256; every slot was written before the barrier above.
                total += unsafe { *ps.add(j) };
                j += 1;
            }
            if !total.is_finite() {
                fault.raise(FaultSite::F32Product);
            }
            // SAFETY: one slot, thread 0 alone writes it before the barrier below.
            unsafe { *pk = norm_scale(total, l, eps) };
        }
        thread::sync_threads();
        // SAFETY: thread 0 wrote the slot before the barrier above.
        let k = unsafe { *pk };
        let mut i = tid;
        while i < ls {
            // SAFETY: t·l + i < m·l, the index this thread wrote above, and inside out's m·l.
            unsafe {
                let v = *sum.get_unchecked_mut(t * ls + i);
                *out.get_unchecked_mut(t * ls + i) = mul_rn_f32(mul_rn_f32(v, k), gain[i]);
            }
            i += JOIN_THREADS as usize;
        }
    }

    /// [`latent_sum_norm`] of a placed load: per latent index `i` of token `blockIdx.x`, `sum` is
    /// the host tier's weighted sum of the token's host slots (`hsum`, `[m][l]`, already
    /// `Σ w · row` over the slots whose place is `n_card` or above) plus `Σ_s w[s] · card_s[i]`
    /// over the slots whose place is below `n_card`, in slot order (each product rounded, then
    /// added); then the routed norm as there. A sum whose squares are not finite raises
    /// [`FaultSite::F32Product`].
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
            card.len() >= m * u * l,
            hsum.len() >= m * l,
            sel.len() >= m * u,
            w.len() >= m * u,
            gain.len() >= l,
            sum.len() >= m * l,
            out.len() >= m * l
        )
    )]
    pub fn latent_sum_norm_hsum(
        card: &[f32],
        hsum: &[f32],
        sel: &[u32],
        w: &[f32],
        gain: &[f32],
        n_card: u32,
        u: u32,
        l: u32,
        m: u32,
        eps: f32,
        mut sum: DisjointSlice<f32>,
        mut out: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SS: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let t = thread::blockIdx_x() as usize;
        // Block-uniform: no barrier below is skipped by part of a block.
        if t >= m as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let (us, ls) = (u as usize, l as usize);
        let mut ss = 0.0f64;
        let mut i = tid;
        while i < ls {
            let mut acc = hsum[t * ls + i];
            let mut s = 0usize;
            while s < us {
                let slot = t * us + s;
                if sel[slot] < n_card {
                    acc = add_rn_f32(acc, mul_rn_f32(w[slot], card[slot * ls + i]));
                }
                s += 1;
            }
            // SAFETY: t·l + i < m·l <= sum.len() by the launch contract; this thread owns i.
            unsafe { *sum.get_unchecked_mut(t * ls + i) = acc };
            ss += f64::from(mul_rn_f32(acc, acc));
            i += JOIN_THREADS as usize;
        }
        // SAFETY: SS and SCALE are this block's own shared arrays; the raw form reaches each
        // `static mut` without a reference.
        let (ps, pk) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut SS),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        // SAFETY: tid < 256, the array's length; each thread writes its own slot before the
        // barrier that publishes it.
        unsafe { *ps.add(tid) = ss };
        thread::sync_threads();
        if tid == 0 {
            let mut total = 0.0f64;
            let mut j = 0usize;
            while j < JOIN_THREADS as usize {
                // SAFETY: j < 256; every slot was written before the barrier above.
                total += unsafe { *ps.add(j) };
                j += 1;
            }
            if !total.is_finite() {
                fault.raise(FaultSite::F32Product);
            }
            // SAFETY: one slot, thread 0 alone writes it before the barrier below.
            unsafe { *pk = norm_scale(total, l, eps) };
        }
        thread::sync_threads();
        // SAFETY: thread 0 wrote the slot before the barrier above.
        let k = unsafe { *pk };
        let mut i = tid;
        while i < ls {
            // SAFETY: t·l + i < m·l, the index this thread wrote above, and inside out's m·l.
            unsafe {
                let v = *sum.get_unchecked_mut(t * ls + i);
                *out.get_unchecked_mut(t * ls + i) = mul_rn_f32(mul_rn_f32(v, k), gain[i]);
            }
            i += JOIN_THREADS as usize;
        }
    }

    /// [`latent_sum_norm_hsum`] at 768 latent values and ten slots, lane `i` the value `i`: the same
    /// sum in the same slot order. Every slot's card row is read whatever its place (a host slot's
    /// row holds an earlier step's values, inside `card` by the contract) and taken only below
    /// `n_card`, so no read waits on another. The sum of squares is a [`Pair`], joined in f64 by
    /// one lane.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(768)]
    #[launch_contract(
        domain = 1,
        block = (768, 1, 1),
        requires = (
            card.len() >= m * 7680,
            hsum.len() >= m * 768,
            sel.len() >= m * 10,
            w.len() >= m * 10,
            gain.len() >= 768,
            sum.len() >= m * 768,
            out.len() >= m * 768
        )
    )]
    pub fn latent_sum_norm_hsum_768(
        card: &[f32],
        hsum: &[f32],
        sel: &[u32],
        w: &[f32],
        gain: &[f32],
        n_card: u32,
        m: u32,
        eps: f32,
        mut sum: DisjointSlice<f32>,
        mut out: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SS: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;
        let t = thread::blockIdx_x() as usize;
        // Block-uniform: no barrier below is skipped by part of a block.
        if t >= m as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        // SAFETY: t < m and tid < 768, so the token's row of `hsum`, its ten slots' rows of `card`,
        // its ten places and weights, and the gain's value lie in their buffers by the launch
        // contract.
        let (h, g, cp, sp, wp) = unsafe {
            (
                *hsum.as_ptr().add(t * 768 + tid),
                *gain.as_ptr().add(tid),
                card.as_ptr().add(t * 7680 + tid),
                sel.as_ptr().add(t * 10),
                w.as_ptr().add(t * 10),
            )
        };
        macro_rules! slot {
            ($s:literal) => {
                // SAFETY: the slot is below 10, inside the rows above.
                unsafe { (*cp.add($s * 768), *sp.add($s), *wp.add($s)) }
            };
        }
        let (s0, s1, s2, s3, s4) = (slot!(0), slot!(1), slot!(2), slot!(3), slot!(4));
        let (s5, s6, s7, s8, s9) = (slot!(5), slot!(6), slot!(7), slot!(8), slot!(9));
        let take = |acc: f32, (c, at, w): (f32, u32, f32)| {
            if at < n_card {
                add_rn_f32(acc, mul_rn_f32(w, c))
            } else {
                acc
            }
        };
        let acc = take(take(take(take(take(h, s0), s1), s2), s3), s4);
        let acc = take(take(take(take(take(acc, s5), s6), s7), s8), s9);
        // SAFETY: inside sum's m·768 by the launch contract; lane `tid` alone writes the value.
        unsafe { *sum.get_unchecked_mut(t * 768 + tid) = acc };
        let ss = Pair {
            hi: mul_rn_f32(acc, acc),
            lo: 0.0,
        }
        .warp_sum();
        // SAFETY: SS and SCALE are this block's own shared arrays; the raw form reaches each
        // `static mut` without a reference.
        let (ps, pk) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut SS),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        let (warp, lane) = (tid / 32, tid % 32);
        if lane == 0 {
            // SAFETY: warp < 24, two values a warp in 64 slots; its lane 0 alone writes them before
            // the barrier that publishes them.
            unsafe {
                *ps.add(2 * warp) = ss.hi;
                *ps.add(2 * warp + 1) = ss.lo;
            }
        }
        thread::sync_threads();
        if warp == 0 {
            let part = if lane < 24 {
                // SAFETY: lane < 24; every warp's pair was written before the barrier above.
                unsafe {
                    Pair {
                        hi: *ps.add(2 * lane),
                        lo: *ps.add(2 * lane + 1),
                    }
                }
            } else {
                Pair { hi: 0.0, lo: 0.0 }
            };
            let total = part.warp_sum();
            if lane == 0 {
                let total = total.wide();
                if !total.is_finite() {
                    fault.raise(FaultSite::F32Product);
                }
                // SAFETY: one slot, thread 0 alone writes it before the barrier below.
                unsafe { *pk = norm_scale(total, 768, eps) };
            }
        }
        thread::sync_threads();
        // SAFETY: thread 0 wrote the slot before the barrier above.
        let k = unsafe { *pk };
        // SAFETY: inside out's m·768 by the launch contract; lane `tid` alone writes the value.
        unsafe { *out.get_unchecked_mut(t * 768 + tid) = mul_rn_f32(mul_rn_f32(acc, k), g) };
    }
}

/// What a placed load's join reads ([`JoinKernels::enqueue_hosted`]): the card slots' rows, the
/// host tier's weighted sum of the rest, each slot's place in the card's stacks (or the host
/// mark), the weights, the routed norm's gain, for `m` tokens of [`N_USED`] slots of `latent`
/// values.
pub struct JoinHosted<'a> {
    pub card: &'a DeviceBuffer<f32>,
    pub hsum: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub weights: &'a DeviceBuffer<f32>,
    pub gain: &'a DeviceBuffer<f32>,
    pub n_card: usize,
    pub latent: usize,
    pub m: usize,
    pub eps: f32,
}

/// What one join reads: the slots' rows on the card and on the host tier, their places and
/// weights, the routed norm's gain, for `m` tokens of [`N_USED`] slots of `latent` values.
pub struct Join<'a> {
    pub card: &'a DeviceBuffer<f32>,
    /// The host tier's rows; `None` where every slot is on the card (`sel` below `n_card`).
    pub host: Option<&'a DeviceBuffer<f32>>,
    pub sel: &'a DeviceBuffer<u32>,
    pub weights: &'a DeviceBuffer<f32>,
    pub gain: &'a DeviceBuffer<f32>,
    pub n_card: usize,
    pub latent: usize,
    pub m: usize,
    pub eps: f32,
}

/// The loaded join module.
pub struct JoinKernels {
    module: moe_kernels::LoadedModule,
    /// The host's sums of [`LANE_ROWS`] tokens with no slot on the host: zeros, [`LANE_LATENT`] a token.
    no_host: DeviceBuffer<f32>,
}

impl JoinKernels {
    /// Load this crate's join entries into `ctx`, on `stream`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>, stream: &CudaStream) -> Result<JoinKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above;
        // the launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(moe_kernels, ctx)? };
        let no_host = DeviceBuffer::zeroed(stream, LANE_ROWS * LANE_LATENT)?;
        Ok(JoinKernels { module, no_host })
    }

    /// Device bytes held beside the module.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.no_host.num_bytes()
    }

    /// Enqueue the join of `j` into `sum` (the slots' weighted sum) and `out` (normed). A few tokens
    /// with every slot on the card take the placed join's lane form over a host sum of zeros, whose
    /// chain starts from the same 0. Shapes outside the buffers are refused by name before the launch. One launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        j: &Join<'_>,
        sum: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "mistral5::JoinKernels::enqueue";
        let (m, l, u) = (j.m, j.latent, N_USED);
        if j.host.is_none() && l == LANE_LATENT && m <= LANE_ROWS {
            let hosted = JoinHosted {
                card: j.card,
                hsum: &self.no_host,
                sel: j.sel,
                weights: j.weights,
                gain: j.gain,
                n_card: j.n_card,
                latent: l,
                m,
                eps: j.eps,
            };
            return self.enqueue_hosted(stream, &hosted, sum, out, fault);
        }
        let host = j.host.unwrap_or(j.card);
        if m == 0
            || l == 0
            || j.card.len() < m * u * l
            || host.len() < m * u * l
            || j.sel.len() < m * u
            || j.weights.len() < m * u
            || j.gain.len() < l
            || sum.len() < m * l
            || out.len() < m * l
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} tokens (at least one) of {u} slots of {l}: card rows {}, host rows {}, \
                     places {}, weights {}, gain {}, sum {}, out {}",
                    j.card.len(),
                    host.len(),
                    j.sel.len(),
                    j.weights.len(),
                    j.gain.len(),
                    sum.len(),
                    out.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "m", m)?;
        let prep =
            self.module
                .prepare_latent_sum_norm(LaunchConfig1D::new(grid, JOIN_THREADS, 0))?;
        self.module.latent_sum_norm(
            stream,
            &prep,
            j.card,
            host,
            j.sel,
            j.weights,
            j.gain,
            launch_u32(WHAT, "n_card", j.n_card)?,
            launch_u32(WHAT, "u", u)?,
            launch_u32(WHAT, "l", l)?,
            grid,
            j.eps,
            sum,
            out,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue the placed join of `j` into `sum` (the host's sum and the card slots' weighted
    /// rows) and `out` (normed). Shapes outside the buffers are refused by name before the launch.
    /// One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_hosted(
        &self,
        stream: &CudaStream,
        j: &JoinHosted<'_>,
        sum: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "mistral5::JoinKernels::enqueue_hosted";
        let (m, l, u) = (j.m, j.latent, N_USED);
        if m == 0
            || l == 0
            || j.card.len() < m * u * l
            || j.hsum.len() < m * l
            || j.sel.len() < m * u
            || j.weights.len() < m * u
            || j.gain.len() < l
            || sum.len() < m * l
            || out.len() < m * l
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} tokens (at least one) of {u} slots of {l}: card rows {}, host sums {}, \
                     places {}, weights {}, gain {}, sum {}, out {}",
                    j.card.len(),
                    j.hsum.len(),
                    j.sel.len(),
                    j.weights.len(),
                    j.gain.len(),
                    sum.len(),
                    out.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "m", m)?;
        if l == LANE_LATENT && m <= LANE_ROWS {
            let prep = self
                .module
                .prepare_latent_sum_norm_hsum_768(LaunchConfig1D::new(grid, 768, 0))?;
            self.module.latent_sum_norm_hsum_768(
                stream,
                &prep,
                j.card,
                j.hsum,
                j.sel,
                j.weights,
                j.gain,
                launch_u32(WHAT, "n_card", j.n_card)?,
                grid,
                j.eps,
                sum,
                out,
                fault,
            )?;
            return Ok(());
        }
        let prep = self
            .module
            .prepare_latent_sum_norm_hsum(LaunchConfig1D::new(grid, JOIN_THREADS, 0))?;
        self.module.latent_sum_norm_hsum(
            stream,
            &prep,
            j.card,
            j.hsum,
            j.sel,
            j.weights,
            j.gain,
            launch_u32(WHAT, "n_card", j.n_card)?,
            launch_u32(WHAT, "u", u)?,
            launch_u32(WHAT, "l", l)?,
            grid,
            j.eps,
            sum,
            out,
            fault,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bloomery_gpu::GpuError;
    use bloomery_gpu::relu2_clamp::CLAMP_SCALE;
    use bloomery_gpu::route_body::sigmoid_keyed_512_10::BiasSpace;

    use super::MoeSpec;

    fn spec(clamp_scale: f32) -> MoeSpec {
        MoeSpec {
            latent: 64,
            expert_ff: 128,
            shared_ff: 64,
            routed_scale: 3.16,
            clamp_scale,
            eps: 1e-5,
            space: BiasSpace::Score,
        }
    }

    /// A clamp scale the routed experts' quantizer is not compiled for is refused at the load, by
    /// the name of the folder's key, and the compiled one passes; a scale that is no finite
    /// positive value keeps the general refusal.
    /// Mutant: `check` without the `CLAMP_SCALE` comparison takes the 8.
    #[test]
    fn a_clamp_scale_the_routed_quantizer_is_not_compiled_for_is_refused_at_the_load() {
        spec(CLAMP_SCALE).check("test").expect("the compiled scale");
        for scale in [8.0, 16.5, f32::from_bits(CLAMP_SCALE.to_bits() + 1)] {
            match spec(scale).check("test") {
                Err(GpuError::Shape { detail, .. }) => assert!(
                    detail.contains("squared_relu_tanh_clamp_scale") && detail.contains("16"),
                    "{detail}"
                ),
                other => panic!("a clamp scale of {scale} must be refused, got {other:?}"),
            }
        }
        for scale in [0.0, -16.0, f32::NAN, f32::INFINITY] {
            match spec(scale).check("test") {
                Err(GpuError::Shape { detail, .. }) => {
                    assert!(detail.contains("finite scales"), "{scale}: {detail}");
                }
                other => panic!("a clamp scale of {scale} must be refused, got {other:?}"),
            }
        }
    }
}
