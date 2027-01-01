//! The gated router's routing warp in each form of its pick ([`Arm`]), and the logits of a BF16 weight from a block that no
//! engine entry has ([`Block::Split`]), for the pick bench (`bench_picks --arm router_`) and the test that holds the forms
//! to the contract's bits. No engine path launches it.
//!
//! An entry takes the arm as a launch argument and is otherwise the engine's: the routing alone at
//! 128, 256 and 512 experts (`qwen35moe_router_route`; the engine has no 128), and the two fused
//! launches the served files run, 512 experts over a BF16 weight
//! (`qwen35moe_router_fused_512_bf16_mma`, Qwen3.8-Flash-Next) and 256 over an F32 weight and BF16
//! pairs (`qwen35moe_router_pairs`, Qwen4-35B-A3B). [`Arm::Unrouted`] leaves the routing out, so a
//! fused launch less it is the routing's share of that launch.

use super::router::gated::RouterWeight;
use super::router::{
    Bf16Vecs, F32Vecs, RouteForm, gated_mma_fused_body, gated_pairs_body, gated_route_body,
    route_warp_gated,
};
use crate::fault::{FaultSink, FaultSite};
use crate::gemm::{NARROW_ROWS, NARROW_WORDS};
use crate::route_core::{sigmoid, take};
use crate::route_pick::RouteOut;
use crate::route_softmax::{FUSED_THREADS_U32, FUSED_WARPS, MAX_TOKENS, RouterBufs};
use crate::tensor::check_alignment;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::{F32x4, U32x4, as_vectors};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// A form of the routing warp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Arm {
    /// The contract written out ([`contract_warp`]), what the other forms' bits are held to.
    Contract = 0,
    /// The engine's routing with rounds at every pick count.
    Rounds = 1,
    /// The engine's routing with the list at every pick count.
    List = 2,
    /// No routing: the launch writes its logits, where it has any, and nothing else.
    Unrouted = 3,
}

impl Arm {
    /// The pick's two forms; the engine takes one by the pick count (`route_pick::LIST_FROM`).
    pub const FORMS: [Arm; 2] = [Arm::Rounds, Arm::List];

    /// The form the engine routes `used` picks with.
    #[must_use]
    pub fn shipped(used: usize) -> Arm {
        if used < crate::route_pick::LIST_FROM {
            Arm::Rounds
        } else {
            Arm::List
        }
    }

    /// The arm's name in the bench's rows.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Arm::Contract => "contract",
            Arm::Rounds => "rounds",
            Arm::List => "list",
            Arm::Unrouted => "unrouted",
        }
    }
}

/// The block that computes a fused launch's logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    /// `gated_mma_fused_body`'s, the engine's for a BF16 weight: sixteen rows, a row's `k / 16` products one after another
    /// in one warp, an operand the tensor cores refuse replayed.
    Chain,
    /// `gated_pairs_body`'s, the engine's for an F32 weight and pairs: so many rows, a power of two up to sixteen, a row's
    /// products split over the eight warps and their partial sums added.
    ///
    /// Over a BF16 weight and F32 activations no engine entry has it. Its logits are not the chain's bits: the same
    /// products of the same rounded operands, added in another order. They are one token's bits at every token count and
    /// every grid, and nothing is replayed: a replay keeps the chain's bits to the exact tile's, which a split sum leaves
    /// anyway, and an operand past BF16 gives a logit that is not finite, which the routing refuses by its fault.
    Split(usize),
}

/// The gated router's contract for one token, one operation after another: a walk of the lane's entries out of shared
/// memory for every stage of the softmax, and for every slot a walk of them and a butterfly under
/// [`take`](crate::route_core::take)`::<false>`.
///
/// # Safety
/// [`route_warp_gated`]'s, `PER_LANE` at most 32.
#[inline(always)]
unsafe fn contract_warp<const PER_LANE: usize>(
    g: f32,
    p: *mut f32,
    used: usize,
    out: &mut impl RouteOut,
    fault: FaultSink,
) {
    let lane = warp::lane_id() as usize;
    let mut finite = g.is_finite();
    let mut j = 0usize;
    while j < PER_LANE {
        // SAFETY: lane + 32 j < n, this lane's own entry (this fn's contract).
        finite &= unsafe { *p.add(lane + 32 * j) }.is_finite();
        j += 1;
    }
    // Warp-uniform: every lane leaves the ballot with the same mask.
    if warp::ballot(!finite) != 0 {
        let mut j = 0usize;
        while j < PER_LANE {
            // SAFETY: lane + 32 j < n, this lane's own slot (this fn's contract).
            unsafe { out.prob(lane + 32 * j, f32::NAN) };
            j += 1;
        }
        if lane == 0 {
            out.raise(fault);
            let mut s = 0usize;
            while s <= used {
                // SAFETY: s <= used, a slot of the token's, and lane 0 its only writer.
                unsafe { out.weight(s, f32::NAN) };
                s += 1;
            }
        }
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    let mut j = 0usize;
    while j < PER_LANE {
        // SAFETY: as in the finiteness walk.
        mx = mx.max(unsafe { *p.add(lane + 32 * j) });
        j += 1;
    }
    let mut off = 16u32;
    while off > 0 {
        mx = mx.max(warp::shuffle_xor_f32(mx, off));
        off >>= 1;
    }
    let mut sum = 0.0f64;
    let mut j = 0usize;
    while j < PER_LANE {
        // SAFETY: as in the finiteness walk; this lane is the entry's only reader and writer.
        unsafe {
            let at = p.add(lane + 32 * j);
            let e = (*at - mx).exp();
            *at = e;
            sum += f64::from(e);
        }
        j += 1;
    }
    let mut off = 16u32;
    while off > 0 {
        sum += warp::shuffle_xor_f64(sum, off);
        off >>= 1;
    }
    let inv = sum as f32;
    let mut j = 0usize;
    while j < PER_LANE {
        // SAFETY: lane + 32 j < n, this lane's own entry and probability.
        unsafe {
            let at = p.add(lane + 32 * j);
            let pj = *at / inv;
            *at = pj;
            out.prob(lane + 32 * j, pj);
        }
        j += 1;
    }
    // Every lane reads each slot's winner, whichever lane wrote it.
    warp::sync_mask(u32::MAX);
    // Bit `j`: this lane's entry `j` is taken.
    let mut taken = 0u32;
    let mut chosen = 0.0f64;
    let mut mine = 0.0f32;
    let mut s = 0usize;
    while s < used {
        let (mut bv, mut bi) = (f32::NEG_INFINITY, 0u32);
        let mut j = 0usize;
        while j < PER_LANE {
            let e = lane + 32 * j;
            // SAFETY: e < n, this lane's own entry.
            let v = unsafe { *p.add(e) };
            if (taken >> j) & 1 == 0 && take::<false>(v, e as u32, bv, bi) {
                (bv, bi) = (v, e as u32);
            }
            j += 1;
        }
        let mut off = 16u32;
        while off > 0 {
            let (ov, oi) = (warp::shuffle_xor_f32(bv, off), warp::shuffle_xor(bi, off));
            if take::<false>(ov, oi, bv, bi) {
                (bv, bi) = (ov, oi);
            }
            off >>= 1;
        }
        if bi as usize % 32 == lane {
            taken |= 1 << (bi as usize / 32);
        }
        // SAFETY: bi < n, published to the warp and not written since.
        let pw = unsafe { *p.add(bi as usize) };
        chosen += f64::from(pw);
        if lane == s {
            mine = pw;
        }
        if lane == 0 {
            // SAFETY: s < used, and lane 0 is the slot's only writer.
            unsafe { out.id(s, bi) };
        }
        s += 1;
    }
    let chosen = chosen as f32;
    if lane < used {
        // SAFETY: lane < used, and lane `lane` is the slot's only writer.
        unsafe { out.weight(lane, mine / chosen) };
    }
    if lane == 0 {
        // SAFETY: slot `used` is the gate's, and lane 0 its only writer.
        unsafe {
            out.id(used, 32 * PER_LANE as u32);
            out.weight(used, sigmoid(g));
        }
    }
}

/// The launch's [`Arm`] as the kernels take it.
#[derive(Clone, Copy)]
struct Form(u32);

impl RouteForm for Form {
    #[inline(always)]
    unsafe fn route<const PER_LANE: usize>(
        self,
        g: f32,
        p: *mut f32,
        used: usize,
        out: &mut impl RouteOut,
        fault: FaultSink,
    ) {
        // SAFETY: every form's contract is this fn's; the arm is the launch's, one for the warp.
        unsafe {
            match self.0 {
                0 => contract_warp::<PER_LANE>(g, p, used, out, fault),
                // A token takes 1 to 32 picks: no count reaches the list, and every one does.
                1 => route_warp_gated::<PER_LANE, 33>(g, p, used, out, fault),
                2 => route_warp_gated::<PER_LANE, 1>(g, p, used, out, fault),
                _ => {}
            }
        }
    }
}

// The entries' launch contracts and bodies spell these out.
const _: () = assert!(MAX_TOKENS == 8 && FUSED_WARPS == 8 && FUSED_THREADS_U32 == 256);
const _: () = assert!(MAX_TOKENS * 512 <= NARROW_WORDS);

#[cuda_module]
mod probe_kernels {
    use super::*;

    /// `qwen35moe_router_route` in the form `arm` at 128 experts.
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
            used >= 1,
            used <= 32,
            logits.len() >= 129 * n_tok,
            probs.len() >= 128 * n_tok,
            ids.len() >= (used + 1) * n_tok,
            weights.len() >= (used + 1) * n_tok
        )
    )]
    pub fn gated_route_probe_128(
        arm: u32,
        logits: &[f32],
        n_tok: u32,
        used: u32,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut P: SharedArray<f32, { FUSED_WARPS * 128 }> = SharedArray::UNINIT;
        // SAFETY: P is this block's own shared allocation of FUSED_WARPS tokens' entries (the raw
        // form reaches the `static mut` without a reference); the block is 256 wide; 1 <= used <=
        // 32 and the lengths are the launch contract's.
        unsafe {
            gated_route_body::<4>(
                Form(arm),
                logits,
                n_tok,
                used,
                SharedArray::as_raw_mut_ptr(&raw mut P),
                &mut probs,
                &mut ids,
                &mut weights,
                fault,
            );
        }
    }

    /// `qwen35moe_router_route` in the form `arm` at 256 experts.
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
            used >= 1,
            used <= 32,
            logits.len() >= 257 * n_tok,
            probs.len() >= 256 * n_tok,
            ids.len() >= (used + 1) * n_tok,
            weights.len() >= (used + 1) * n_tok
        )
    )]
    pub fn gated_route_probe_256(
        arm: u32,
        logits: &[f32],
        n_tok: u32,
        used: u32,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut P: SharedArray<f32, { FUSED_WARPS * 256 }> = SharedArray::UNINIT;
        // SAFETY: as in `gated_route_probe_128`.
        unsafe {
            gated_route_body::<8>(
                Form(arm),
                logits,
                n_tok,
                used,
                SharedArray::as_raw_mut_ptr(&raw mut P),
                &mut probs,
                &mut ids,
                &mut weights,
                fault,
            );
        }
    }

    /// `qwen35moe_router_route_512` in the form `arm`.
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
            used >= 1,
            used <= 32,
            logits.len() >= 513 * n_tok,
            probs.len() >= 512 * n_tok,
            ids.len() >= (used + 1) * n_tok,
            weights.len() >= (used + 1) * n_tok
        )
    )]
    pub fn gated_route_probe_512(
        arm: u32,
        logits: &[f32],
        n_tok: u32,
        used: u32,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut P: SharedArray<f32, { FUSED_WARPS * 512 }> = SharedArray::UNINIT;
        // SAFETY: as in `gated_route_probe_128`.
        unsafe {
            gated_route_body::<16>(
                Form(arm),
                logits,
                n_tok,
                used,
                SharedArray::as_raw_mut_ptr(&raw mut P),
                &mut probs,
                &mut ids,
                &mut weights,
                fault,
            );
        }
    }

    /// `qwen35moe_router_fused_512_bf16_mma` in the form `arm`.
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
            m_cols >= 1,
            m_cols <= 8,
            used >= 1,
            used <= 32,
            2 * w.len() >= 513 * k,
            x.len() >= m_cols * k,
            logits.len() >= 513 * m_cols,
            probs.len() >= 512 * m_cols,
            ids.len() >= (used + 1) * m_cols,
            weights.len() >= (used + 1) * m_cols,
            done.len() >= 1
        )
    )]
    pub fn gated_route_probe_fused_512(
        arm: u32,
        w: &[u32],
        x: &[f32],
        k: u32,
        m_cols: u32,
        used: u32,
        mut logits: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        mut done: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut STAGE: SharedArray<u32, NARROW_WORDS, 16> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        // SAFETY: STAGE and LAST are this block's own shared allocations, STAGE 16-byte aligned;
        // every thread arrives converged on the launcher's grid of ⌈513 / 16⌉ blocks of 256; the
        // launcher checks k and both alignments, the launch contract bounds m_cols, used and every
        // slice, and `done[0]` is zero before the launch.
        unsafe {
            gated_mma_fused_body::<16, false>(
                Form(arm),
                w,
                x,
                k,
                m_cols,
                used,
                SharedArray::as_raw_mut_ptr(&raw mut LAST),
                SharedArray::as_raw_mut_ptr(&raw mut STAGE),
                &mut logits,
                &mut probs,
                &mut ids,
                &mut weights,
                &mut done,
                fault,
            );
        }
    }

    /// `qwen35moe_router_pairs` in the form `arm`, set up behind the launch before it and not while
    /// that one runs: a launch of a chain is then its own time.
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
            m_cols >= 1,
            m_cols <= 8,
            used >= 1,
            used <= 32,
            w.len() >= 257 * k,
            2 * xb.len() >= m_cols * k,
            logits.len() >= 257 * m_cols,
            probs.len() >= 256 * m_cols,
            ids.len() >= (used + 1) * m_cols,
            weights.len() >= (used + 1) * m_cols,
            done.len() >= 1
        )
    )]
    pub fn gated_route_probe_pairs(
        arm: u32,
        w: &[f32],
        xb: &[f32],
        k: u32,
        m_cols: u32,
        used: u32,
        mut logits: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        mut done: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut P: SharedArray<f32, { MAX_TOKENS * 256 }> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        // SAFETY: u32 and f32 have one size and alignment, every bit pattern a u32.
        let xw = unsafe { core::slice::from_raw_parts(xb.as_ptr().cast::<u32>(), xb.len()) };
        let (Some(wv), Some(xv)) = (as_vectors::<F32x4>(w), as_vectors::<U32x4>(xw)) else {
            fault.raise(FaultSite::Router);
            return;
        };
        // SAFETY: P and LAST are this block's own shared allocations; every thread arrives
        // converged on the grid the body reads its rows off, of blocks of 256; the launch contract
        // and the launcher's checks are the body's.
        unsafe {
            gated_pairs_body::<8, 4, false, _, _>(
                Form(arm),
                F32Vecs(wv),
                Bf16Vecs(xv),
                (k as usize, m_cols as usize, used as usize),
                SharedArray::as_raw_mut_ptr(&raw mut LAST),
                SharedArray::as_raw_mut_ptr(&raw mut P),
                &mut logits,
                &mut probs,
                &mut ids,
                &mut weights,
                &mut done,
                fault,
            );
        }
    }

    /// `qwen35moe_router_fused_512_bf16_mma`'s launch with the products of a row split over the block's warps
    /// ([`Block::Split`]), in the form `arm`. A warp's twenty products of 2,560 values load in one trip to memory.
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
            m_cols >= 1,
            m_cols <= 8,
            used >= 1,
            used <= 32,
            2 * w.len() >= 513 * k,
            x.len() >= m_cols * k,
            logits.len() >= 513 * m_cols,
            probs.len() >= 512 * m_cols,
            ids.len() >= (used + 1) * m_cols,
            weights.len() >= (used + 1) * m_cols,
            done.len() >= 1
        )
    )]
    pub fn gated_route_probe_split_512(
        arm: u32,
        w: &[u32],
        x: &[f32],
        k: u32,
        m_cols: u32,
        used: u32,
        mut logits: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        mut done: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut P: SharedArray<f32, { MAX_TOKENS * 512 }> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let (Some(wv), Some(xv)) = (as_vectors::<U32x4>(w), as_vectors::<F32x4>(x)) else {
            fault.raise(FaultSite::Router);
            return;
        };
        // SAFETY: as in `gated_route_probe_pairs`.
        unsafe {
            gated_pairs_body::<16, 5, false, _, _>(
                Form(arm),
                Bf16Vecs(wv),
                F32Vecs(xv),
                (k as usize, m_cols as usize, used as usize),
                SharedArray::as_raw_mut_ptr(&raw mut LAST),
                SharedArray::as_raw_mut_ptr(&raw mut P),
                &mut logits,
                &mut probs,
                &mut ids,
                &mut weights,
                &mut done,
                fault,
            );
        }
    }
}

/// What a routing launch leaves: `experts` probabilities a token, and `used + 1` ids and weights.
pub struct Routed {
    /// The softmax of a token's logits.
    pub probs: DeviceBuffer<f32>,
    /// A token's picks, then the shared expert.
    pub ids: DeviceBuffer<u32>,
    /// The picks' weights, then the shared expert's.
    pub weights: DeviceBuffer<f32>,
    experts: usize,
    used: usize,
    tokens: usize,
}

impl Routed {
    /// Room for `tokens` tokens of `experts` experts and `used` picks.
    pub fn new(
        stream: &CudaStream,
        experts: usize,
        used: usize,
        tokens: usize,
    ) -> Result<Routed, GpuError> {
        Ok(Routed {
            probs: DeviceBuffer::zeroed(stream, tokens * experts)?,
            ids: DeviceBuffer::zeroed(stream, tokens * (used + 1))?,
            weights: DeviceBuffer::zeroed(stream, tokens * (used + 1))?,
            experts,
            used,
            tokens,
        })
    }
}

/// The loaded probe module.
pub struct RouteProbe {
    module: probe_kernels::LoadedModule,
}

impl RouteProbe {
    /// Load this file's device bundle into `ctx`.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RouteProbe, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; each
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(probe_kernels, ctx)? };
        Ok(RouteProbe { module })
    }

    /// Enqueue the routing alone of `out`'s tokens from `logits` (`experts + 1` a token, the gate's
    /// last) in the form `arm`. 128, 256 or 512 experts.
    pub fn enqueue_route(
        &self,
        stream: &CudaStream,
        arm: Arm,
        logits: &DeviceBuffer<f32>,
        out: &mut Routed,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "qwen3moe::route_probe::enqueue_route";
        let tokens = out.tokens;
        if tokens == 0 || logits.len() < tokens * (out.experts + 1) {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} logits for {tokens} tokens of {} experts and a gate",
                    logits.len(),
                    out.experts
                ),
            ));
        }
        let (n_tok, used) = (
            launch_u32(what, "n_tok", tokens)?,
            launch_u32(what, "used", out.used)?,
        );
        let grid = launch_u32(what, "grid", tokens.div_ceil(FUSED_WARPS))?;
        let cfg = LaunchConfig1D::new(grid, FUSED_THREADS_U32, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    arm as u32,
                    logits,
                    n_tok,
                    used,
                    &mut out.probs,
                    &mut out.ids,
                    &mut out.weights,
                    fault,
                )?;
            }};
        }
        match out.experts {
            128 => launch!(prepare_gated_route_probe_128, gated_route_probe_128),
            256 => launch!(prepare_gated_route_probe_256, gated_route_probe_256),
            512 => launch!(prepare_gated_route_probe_512, gated_route_probe_512),
            n => {
                return Err(GpuError::shape(
                    what,
                    format!("{n} experts, want 128, 256 or 512"),
                ));
            }
        }
        Ok(())
    }

    /// Enqueue the fused router of `m` tokens in the form `arm`, its logits from a `block`: a BF16
    /// weight's at 512 experts, `x` the activations, or an F32 weight's at 256 (split blocks alone),
    /// `x` their BF16 pairs, as
    /// [`RouterKernels::enqueue_fused`](super::router::gated::RouterKernels::enqueue_fused) and
    /// [`RouterKernels::enqueue_pairs`](super::router::gated::RouterKernels::enqueue_pairs) take
    /// them.
    #[allow(
        clippy::too_many_arguments,
        reason = "the engine launcher's arguments and the form"
    )]
    pub fn enqueue_fused(
        &self,
        stream: &CudaStream,
        (arm, block): (Arm, Block),
        w: RouterWeight<'_>,
        x: &DeviceBuffer<f32>,
        m: usize,
        fault: FaultSink,
        out: &mut RouterBufs,
    ) -> Result<(), GpuError> {
        let what = "qwen3moe::route_probe::enqueue_fused";
        let (experts, rows, k, per_word) = match w {
            RouterWeight::Bf16 { w } => (512, w.rows(), 2 * w.cols(), 1),
            RouterWeight::F32(w) => (256, w.rows(), w.cols(), 2),
        };
        let (per, unit) = match block {
            Block::Chain => (NARROW_ROWS, 32),
            Block::Split(per) => (per, 512),
        };
        let dims = out.dims();
        if !dims.gated() || dims.experts() != experts || rows != experts + 1 {
            return Err(GpuError::shape(
                what,
                format!(
                    "a weight of {rows} rows into buffers for {} experts, want {experts} and a gate",
                    dims.experts()
                ),
            ));
        }
        if k == 0
            || !k.is_multiple_of(unit)
            || !(1..=MAX_TOKENS.min(out.tokens())).contains(&m)
            || per_word * x.len() < m * k
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "{m} tokens of {k} (a multiple of {unit}) in {} words of activations, buffers \
                     for {}",
                    x.len(),
                    out.tokens()
                ),
            ));
        }
        if !per.is_power_of_two() || per > NARROW_ROWS {
            return Err(GpuError::shape(
                what,
                format!("{per} rows a block, want a power of two up to {NARROW_ROWS}"),
            ));
        }
        check_alignment::<U32x4, _>(what, "x", x)?;
        let used = launch_u32(what, "used", dims.used())?;
        let grid = launch_u32(what, "grid", experts / per + 1)?;
        let (k, m) = (launch_u32(what, "k", k)?, launch_u32(what, "m", m)?);
        let cfg = LaunchConfig1D::new(grid, FUSED_THREADS_U32, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident, $w:expr) => {{
                check_alignment::<U32x4, _>(what, "router weight", $w)?;
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    arm as u32,
                    $w,
                    x,
                    k,
                    m,
                    used,
                    &mut out.logits,
                    &mut out.probs,
                    &mut out.ids,
                    &mut out.weights,
                    &mut out.done,
                    fault,
                )?;
            }};
        }
        match (w, block) {
            (RouterWeight::Bf16 { w }, Block::Chain) => launch!(
                prepare_gated_route_probe_fused_512,
                gated_route_probe_fused_512,
                w.buf()
            ),
            (RouterWeight::Bf16 { w }, Block::Split(_)) => launch!(
                prepare_gated_route_probe_split_512,
                gated_route_probe_split_512,
                w.buf()
            ),
            (RouterWeight::F32(w), Block::Split(_)) => launch!(
                prepare_gated_route_probe_pairs,
                gated_route_probe_pairs,
                w.buf()
            ),
            (RouterWeight::F32(_), Block::Chain) => {
                return Err(GpuError::shape(what, "no chain block over an F32 weight"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::arch::qwen3moe::router::gated::RouterKernels;
    use crate::route_softmax::{self, RouterDims};
    use model::arch::models::shape::{MoeShape, rules};

    /// Tokens a family of logits has.
    const TOKENS: usize = 32;

    /// Seeded values in `0 .. 1`.
    struct Draw(u64);

    impl Draw {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// The families of logits, [`TOKENS`] tokens each: expert `e` of `n`'s in a token.
    type Family = (&'static str, fn(&mut Draw, usize, usize) -> f32);
    const FAMILIES: [Family; 7] = [
        // Independent, a few dozen apart: short lists, and past 20 picks long ones.
        ("random", |d, _, _| 8.0 * d.unit()),
        // Eight experts a level: equal probabilities inside a short list.
        ("tied", |d, _, n| (d.unit() * (n / 8) as f32).floor() / 16.0),
        // Two levels: the pick is the ids' order, past any list.
        ("level", |d, _, _| (2.0 * d.unit()).floor()),
        // The greatest on three lanes: a lane holds many of the picks.
        ("crowded", |d, e, _| {
            d.unit() + if e % 32 < 3 { 6.0 } else { 0.0 }
        }),
        // Exps down to the last subnormal, whose quotients round twice.
        ("denormal", |d, _, _| -104.0 * d.unit()),
        // Differences past f32, whose exps are 0: fewer nonzero probabilities than picks.
        ("huge", |d, _, _| 3.0e38 * (2.0 * d.unit() - 1.0)),
        // Eight experts with weight and zeros elsewhere: picks among equal zeros.
        (
            "sparse",
            |d, e, n| {
                if e % (n / 8) == 3 { d.unit() } else { -200.0 }
            },
        ),
    ];

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    /// The picks and weights of one token's probabilities: a sort by value, equal ones by id, and
    /// the f64 sum in slot order.
    fn host_picks(probs: &[f32], used: usize) -> (Vec<u32>, Vec<u32>) {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        order.truncate(used);
        let kept = order.iter().fold(0.0f64, |s, &e| s + f64::from(probs[e])) as f32;
        (
            order.iter().map(|&e| e as u32).collect(),
            order.iter().map(|&e| (probs[e] / kept).to_bits()).collect(),
        )
    }

    /// Entries at or above the `used`-th greatest of the lanes' greatest: the list's length.
    fn listed(probs: &[f32], used: usize) -> usize {
        let mut best: Vec<f32> = (0..32)
            .map(|l| {
                probs
                    .iter()
                    .skip(l)
                    .step_by(32)
                    .copied()
                    .fold(0.0, f32::max)
            })
            .collect();
        best.sort_by(|a, b| b.total_cmp(a));
        probs.iter().filter(|&&p| p >= best[used - 1]).count()
    }

    /// Every form of the routing warp leaves the contract's bits ([`contract_warp`]), and so do the
    /// engine's own entries, the plain router's at 128 experts among them: probabilities, ids and
    /// weights, over [`FAMILIES`] at 128, 256 and 512 experts and 1 to 32 picks, lists short and too
    /// long among them. The contract's picks are the host's sort of its probabilities, its weights the
    /// host's over them. A token with a NaN or an infinity, in an expert's logit or the gate's, raises
    /// the router's fault in every form, gets NaNs and keeps its ids, the tokens beside it unharmed.
    ///
    /// Mutants, each with the assertion it turns red first: [`crate::route_pick`]'s `comes_first`
    /// without the place (`a.0 > b.0`), "List: ids" of the tied family; `list_picks` returning false
    /// without writing `v` back, "List: ids" of the random family past 20 picks; `route_token` with
    /// `small` left false, "probabilities" of the denormal family; `best_entry` with its winner's key
    /// left, "Rounds: ids" of the random family at 2 picks; `round_picks` without the one added to the
    /// bits, "Rounds: weights" of the random family at 2 picks.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_every_form_of_the_routing_warp_is_the_contract() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let probe = RouteProbe::load(gpu.context()).expect("the probe");
        let engine = RouterKernels::load(gpu.context()).expect("the router");
        let plain = route_softmax::RouterKernels::load(gpu.context()).expect("the plain router");
        let sink = gpu.layer_sink(0).expect("a sink");
        // The launch's outputs as bits, and whether it raised the router's fault.
        let run = |arm: Arm, logits: &DeviceBuffer<f32>, n: usize, used: usize, tokens: usize| {
            let mut out = Routed::new(s, n, used, tokens).expect("the outputs");
            out.ids = DeviceBuffer::from_host(s, &vec![7u32; tokens * (used + 1)]).expect("ids");
            probe
                .enqueue_route(s, arm, logits, &mut out, sink)
                .expect("a routing launch");
            s.synchronize().expect("synchronized");
            let fault = gpu.take_fault().expect("the fault word");
            let raised = fault.map(|f| f.site());
            (
                bits(&out.probs.to_host_vec(s).expect("probabilities")),
                out.ids.to_host_vec(s).expect("ids"),
                bits(&out.weights.to_host_vec(s).expect("weights")),
                raised,
            )
        };
        let (mut short, mut long, mut subnormal) = (0usize, 0usize, 0usize);
        for n in [128usize, 256, 512] {
            let mut draw = Draw(0x5bd1_e995 + n as u64);
            for (family, logit) in FAMILIES {
                let row = n + 1;
                let clean: Vec<f32> = (0..TOKENS * row)
                    .map(|i| match i % row {
                        e if e == n => 4.0 * draw.unit() - 2.0,
                        e => logit(&mut draw, e, n),
                    })
                    .collect();
                let logits = DeviceBuffer::from_host(s, &clean).expect("logits");
                for used in 1..=32usize {
                    let at = format!("{n} experts, {family}, {used} picks");
                    let (probs, ids, weights, raised) =
                        run(Arm::Contract, &logits, n, used, TOKENS);
                    assert_eq!(raised, None, "{at}: a fault over finite logits");
                    for t in 0..TOKENS {
                        let p: Vec<f32> = probs[t * n..][..n]
                            .iter()
                            .map(|&b| f32::from_bits(b))
                            .collect();
                        let slots = t * (used + 1);
                        let (want_ids, want_weights) = host_picks(&p, used);
                        assert_eq!(ids[slots..][..used], want_ids, "{at}: token {t}, the sort");
                        assert_eq!(
                            weights[slots..][..used],
                            want_weights,
                            "{at}: token {t}, the host's weights"
                        );
                        assert_eq!(ids[slots + used], n as u32, "{at}: the shared slot");
                        let long_list = listed(&p, used) > 32;
                        long += usize::from(long_list);
                        short += usize::from(!long_list);
                        subnormal += p.iter().filter(|p| p.is_subnormal()).count();
                    }
                    for arm in Arm::FORMS {
                        let got = run(arm, &logits, n, used, TOKENS);
                        assert_eq!(got.0, probs, "{at}, {arm:?}: probabilities");
                        assert_eq!(got.1, ids, "{at}, {arm:?}: ids");
                        assert_eq!(got.2, weights, "{at}, {arm:?}: weights");
                        assert_eq!(got.3, None, "{at}, {arm:?}: a fault");
                    }
                    // The engine's entry at this width: the gated router's, or the plain one's over the
                    // same logits without the gate's.
                    let gated = n != 128;
                    let dims = RouterDims::of(MoeShape {
                        rule: if gated {
                            rules::SOFTMAX_NORM_GATED
                        } else {
                            rules::SOFTMAX_NORM
                        },
                        experts: n as u32,
                        top_k: used as u32,
                    })
                    .expect("the router's shape");
                    let mut out = RouterBufs::for_ubatch(s, dims, TOKENS).expect("the outputs");
                    if gated {
                        out.logits = DeviceBuffer::from_host(s, &clean).expect("logits");
                        engine.enqueue_route(s, TOKENS, sink, &mut out)
                    } else {
                        let rows = clean.chunks_exact(row).flat_map(|t| &t[..n]);
                        let rows: Vec<f32> = rows.copied().collect();
                        out.logits = DeviceBuffer::from_host(s, &rows).expect("logits");
                        plain.enqueue_route(s, TOKENS, sink, &mut out)
                    }
                    .expect("the engine's routing");
                    s.synchronize().expect("synchronized");
                    let slots = |v: &[u32]| -> Vec<u32> {
                        let rows = v.chunks_exact(used + 1);
                        rows.flat_map(|t| &t[..used + usize::from(gated)])
                            .copied()
                            .collect()
                    };
                    let got = out.probs.to_host_vec(s).expect("probabilities");
                    assert_eq!(bits(&got), probs, "{at}, the engine's: probabilities");
                    let got = out.ids.to_host_vec(s).expect("ids");
                    assert_eq!(got, slots(&ids), "{at}, the engine's: ids");
                    let got = out.weights.to_host_vec(s).expect("weights");
                    assert_eq!(bits(&got), slots(&weights), "{at}, the engine's: weights");
                }
                if family != "random" {
                    continue;
                }
                // Every other token holds one value that is not finite, the gate's in two of them.
                let mut bad = clean;
                for t in (0..TOKENS).step_by(2) {
                    let e = [n, 0, 31, n - 1, n / 2 + 5][t / 2 % 5];
                    bad[t * row + e] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][t / 2 % 3];
                }
                let bad = DeviceBuffer::from_host(s, &bad).expect("logits");
                let used = 10;
                let whole = run(Arm::Contract, &logits, n, used, TOKENS);
                for arm in Arm::FORMS {
                    let at = format!("{n} experts, not finite, {arm:?}");
                    let (probs, ids, weights, raised) = run(arm, &bad, n, used, TOKENS);
                    assert_eq!(raised, Some(Some(FaultSite::Router)), "{at}: the fault");
                    for t in 0..TOKENS {
                        let (p, w) = (t * n..(t + 1) * n, t * (used + 1)..(t + 1) * (used + 1));
                        if t % 2 == 1 {
                            assert_eq!(probs[p.clone()], whole.0[p], "{at}: token {t} beside one");
                            assert_eq!(ids[w.clone()], whole.1[w.clone()], "{at}: token {t}'s ids");
                            assert_eq!(weights[w.clone()], whole.2[w], "{at}: token {t}'s weights");
                            continue;
                        }
                        let nan = |b: &u32| f32::from_bits(*b).is_nan();
                        assert!(probs[p].iter().all(nan), "{at}: token {t}'s probabilities");
                        assert!(
                            weights[w.clone()].iter().all(nan),
                            "{at}: token {t}'s weights"
                        );
                        assert!(ids[w].iter().all(|&i| i == 7), "{at}: token {t}'s kept ids");
                    }
                }
            }
        }
        println!("routing warp: {short} short lists, {long} long ones, {subnormal} subnormal");
        assert!(
            short > 1000 && long > 1000 && subnormal > 1000,
            "the families miss a path: {short} short lists, {long} long, {subnormal} subnormal"
        );
    }
}
