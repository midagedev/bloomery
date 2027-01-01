//! A one-row step's routing without its own chain of launches: the router's
//! logits alone ([`RoutedKernels::enqueue_logits`]), then the picked experts'
//! gate·up whose blocks rank those logits themselves
//! ([`RoutedKernels::enqueue_gate_up`]).
//!
//! `qwen35moe_router_fused` ends with a ticket: the block that finishes last
//! routes, by one warp, while the card holds nothing else. Here warp 0 of each
//! gate·up block runs that same routing warp
//! ([`super::router::route_warp_gated`]) over the logits the launch before
//! left, its slot's expert goes to the block's other warps through shared
//! memory, and block 0 alone stores the probabilities, ids and weights. The
//! logits, the routing and the rows of `h` are the two launches' bit for bit.

use super::router::{RouteForm, Shipped, fused_row_sums};
use crate::fault::{FaultSink, FaultSite};
use crate::kquant::sel::{gate_up_id_body, walk_a_planes};
use crate::kquant::{Act, Q4k, Q5k, SbDecode};
use crate::route_pick::RouteOut;
use crate::{DeviceTensor, GpuError, Q8Act, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Experts a lane owns, the experts, and the router's rows.
const PER_LANE: usize = 8;
const EXPERTS: usize = 32 * PER_LANE;
const ROWS: usize = EXPERTS + 1;
/// Routed slots of a token, and with the shared expert's.
const USED: usize = 8;
const SLOTS: usize = USED + 1;
/// Rows a block of the gate·up takes, a warp each.
const WARPS: usize = 8;

/// A block's copy of the token's ids, and the launch's outputs where the block
/// is the one that stores them.
struct BlockRoute<'a, 'p, 'i, 'w> {
    picks: *mut u32,
    store: bool,
    probs: &'a mut DisjointSlice<'p, f32>,
    ids: &'a mut DisjointSlice<'i, u32>,
    weights: &'a mut DisjointSlice<'w, f32>,
}

impl RouteOut for BlockRoute<'_, '_, '_, '_> {
    #[inline(always)]
    unsafe fn prob(&mut self, e: usize, v: f32) {
        if self.store {
            // SAFETY: e < 256, and one block stores (`route_warp_gated`'s contract).
            unsafe { *self.probs.get_unchecked_mut(e) = v };
        }
    }
    #[inline(always)]
    unsafe fn id(&mut self, s: usize, v: u32) {
        // SAFETY: s < SLOTS: the block's own entry, and the one storing block's slot.
        unsafe {
            self.picks.add(s).write(v);
            if self.store {
                *self.ids.get_unchecked_mut(s) = v;
            }
        }
    }
    #[inline(always)]
    unsafe fn weight(&mut self, s: usize, v: f32) {
        if self.store {
            // SAFETY: s < SLOTS, and one block stores.
            unsafe { *self.weights.get_unchecked_mut(s) = v };
        }
    }
    #[inline(always)]
    fn raise(&self, fault: FaultSink) {
        if self.store {
            fault.raise(FaultSite::Router);
        }
    }
}

/// The routed gate·up of format `D` (module doc): warp `w` of block `b` is row
/// `8·b + w` of the eight slots' `rows_per_expert` rows. A token whose logits
/// are not all finite keeps the ids it had in `ids`, gets NaN weights and
/// raises the router's fault; the rows are then of experts `0..8`.
///
/// # Safety
/// The entry's launch contract; every thread of the block calls it; `p` and
/// `picks` are 256 and [`SLOTS`] entries of the block's shared memory.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn routed_gate_up_body<D: SbDecode>(
    [wg, wu, q]: [&[u32]; 3],
    s8: &[i32],
    [d8, logits]: [&[f32]; 2],
    [n_experts, rows_per_expert, n_sb, iters, act]: [u32; 5],
    limit: f32,
    fault: FaultSink,
    (p, picks): (*mut f32, *mut u32),
    h: &mut DisjointSlice<f32>,
    probs: &mut DisjointSlice<f32>,
    ids: &mut DisjointSlice<u32>,
    weights: &mut DisjointSlice<f32>,
) {
    let b = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let row = b * WARPS + tid / 32;
    if row >= USED * rows_per_expert as usize {
        return; // block-uniform: the rows are whole blocks
    }
    if tid < 32 {
        // SAFETY: 257 logits; this lane's own entries of `p`; the whole warp is
        // here and no other warp touches `p` before the barrier.
        unsafe {
            for j in 0..PER_LANE {
                thread::__unroll_config::<0>();
                p.add(lane + 32 * j)
                    .write(*logits.get_unchecked(lane + 32 * j));
            }
            if lane < SLOTS {
                picks.add(lane).write(lane as u32);
            }
            warp::sync_mask(u32::MAX);
            let g = *logits.get_unchecked(EXPERTS);
            let mut out = BlockRoute {
                picks,
                store: b == 0,
                probs,
                ids,
                weights,
            };
            Shipped.route::<PER_LANE>(g, p, USED, &mut out, fault);
        }
    }
    thread::sync_threads();
    // SAFETY: the slot is below 8, its id written before the barrier; the rest
    // is this fn's contract at one column.
    unsafe {
        let id = picks.add(row / rows_per_expert as usize).read();
        gate_up_id_body::<D>(
            wg,
            wu,
            q,
            s8,
            d8,
            id,
            n_experts,
            rows_per_expert,
            0,
            n_sb,
            iters,
            act,
            limit,
            fault,
            row,
            h,
        );
    }
}

#[cuda_module]
mod routed_kernels {
    use super::*;

    /// A gated router's 257 logits of one token, a one-warp block a row: the
    /// logits `qwen35moe_router_fused` stores.
    #[kernel]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        block = (32, 1, 1),
        requires = (w.len() >= 257 * k, x.len() >= k, logits.len() >= 257)
    )]
    pub fn gated_router_logits(w: &[f32], x: &[f32], k: u32, mut logits: DisjointSlice<f32>) {
        let row = thread::blockIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        if row < ROWS {
            // SAFETY: row < 257 rows of k values, one column; the launcher
            // passes k a positive multiple of 32; the warp is whole.
            let sum = unsafe { fused_row_sums(w, x, k, row, 1, lane) }[0];
            if lane == 0 {
                // SAFETY: row < 257, this block's own slot.
                unsafe { *logits.get_unchecked_mut(row) = sum };
            }
        }
    }

    /// The routed gate·up over Q4_K stacks (module doc), four blocks an SM
    /// pinned as `kq_gate_up_act_q4k`.
    #[kernel]
    #[launch_bounds(256, 4)]
    #[launch_contract(
                                        domain = 1,
                                        block = (256, 1, 1),
                                        requires = (
                                            wg.len() >= n_experts * rows_per_expert * 36 * n_sb,
                                            wu.len() >= n_experts * rows_per_expert * 36 * n_sb,
                                            q.len() >= 256 * iters,
                                            s8.len() >= 8 * n_sb,
                                            d8.len() >= 2 * n_sb,
                                            logits.len() >= 257,
                                            h.len() >= 8 * rows_per_expert,
                                            probs.len() >= 256,
                                            ids.len() >= 9,
                                            weights.len() >= 9
                                        )
                                    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn gate_up_routed_q4k(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        logits: &[f32],
        n_experts: u32,
        rows_per_expert: u32,
        n_sb: u32,
        iters: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
    ) {
        static mut P: SharedArray<f32, EXPERTS> = SharedArray::UNINIT;
        static mut PICKS: SharedArray<u32, SLOTS> = SharedArray::UNINIT;
        // SAFETY: the launch contract is the body's; both arrays are this
        // block's own, reached without a reference.
        unsafe {
            routed_gate_up_body::<Q4k>(
                [wg, wu, q],
                s8,
                [d8, logits],
                [n_experts, rows_per_expert, n_sb, iters, act],
                limit,
                fault,
                (
                    SharedArray::as_raw_mut_ptr(&raw mut P),
                    SharedArray::as_raw_mut_ptr(&raw mut PICKS),
                ),
                &mut h,
                &mut probs,
                &mut ids,
                &mut weights,
            );
        }
    }

    /// The routed gate·up over Q5_K stacks (module doc), four blocks an SM
    /// pinned as `kq_gate_up_act_q5k`.
    #[kernel]
    #[launch_bounds(256, 4)]
    #[launch_contract(
                                        domain = 1,
                                        block = (256, 1, 1),
                                        requires = (
                                            wg.len() >= n_experts * rows_per_expert * 44 * n_sb,
                                            wu.len() >= n_experts * rows_per_expert * 44 * n_sb,
                                            q.len() >= 256 * iters,
                                            s8.len() >= 8 * n_sb,
                                            d8.len() >= 2 * n_sb,
                                            logits.len() >= 257,
                                            h.len() >= 8 * rows_per_expert,
                                            probs.len() >= 256,
                                            ids.len() >= 9,
                                            weights.len() >= 9
                                        )
                                    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn gate_up_routed_q5k(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        logits: &[f32],
        n_experts: u32,
        rows_per_expert: u32,
        n_sb: u32,
        iters: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
    ) {
        static mut P: SharedArray<f32, EXPERTS> = SharedArray::UNINIT;
        static mut PICKS: SharedArray<u32, SLOTS> = SharedArray::UNINIT;
        // SAFETY: the launch contract is the body's; both arrays are this
        // block's own, reached without a reference.
        unsafe {
            routed_gate_up_body::<Q5k>(
                [wg, wu, q],
                s8,
                [d8, logits],
                [n_experts, rows_per_expert, n_sb, iters, act],
                limit,
                fault,
                (
                    SharedArray::as_raw_mut_ptr(&raw mut P),
                    SharedArray::as_raw_mut_ptr(&raw mut PICKS),
                ),
                &mut h,
                &mut probs,
                &mut ids,
                &mut weights,
            );
        }
    }
}

/// The stacks the routed gate·up has an entry for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedTy {
    Q4k,
    Q5k,
}

/// The routed gate·up's inputs: both stacks, the row's q8_1 column and the
/// router's logits.
pub struct RoutedGateUp<'a> {
    pub ty: RoutedTy,
    pub wg: &'a DeviceTensor<u32>,
    pub wu: &'a DeviceTensor<u32>,
    pub act: &'a Q8Act,
    pub logits: &'a DeviceBuffer<f32>,
    pub rows_per_expert: usize,
    pub rule: Act,
}

/// The loaded module.
pub struct RoutedKernels {
    module: routed_kernels::LoadedModule,
}

impl RoutedKernels {
    /// Load the device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RoutedKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(routed_kernels, ctx)? };
        Ok(RoutedKernels { module })
    }

    /// Enqueue the 257 logits of the row `x` into `logits`. Refused by name: a
    /// weight of other than 257 rows of a positive multiple of 32 values.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_logits(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<f32>,
        x: &DeviceBuffer<f32>,
        logits: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "qwen3moe::routed::enqueue_logits";
        let k = w.cols();
        if w.rows() != ROWS || k == 0 || !k.is_multiple_of(32) {
            return Err(GpuError::shape(
                what,
                format!("router weight is {} x {k}", w.rows()),
            ));
        }
        let cfg = LaunchConfig1D::new(launch_u32(what, "grid", ROWS)?, 32, 0);
        let prep = self.module.prepare_gated_router_logits(cfg)?;
        let k = launch_u32(what, "k", k)?;
        self.module
            .gated_router_logits(stream, &prep, w.buf(), x, k, logits)?;
        Ok(())
    }

    /// Enqueue the routing of `a.logits` with the picked experts' gate·up into
    /// `h`: `(probs, ids, weights)` as the gated router leaves one token's.
    /// Refused by name: an activation of another width than the stacks or of
    /// no column, stacks of no whole expert or fewer than 256 of them, rows
    /// that are no whole blocks. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        a: &RoutedGateUp<'_>,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
        (probs, ids, weights): (
            &mut DeviceBuffer<f32>,
            &mut DeviceBuffer<u32>,
            &mut DeviceBuffer<f32>,
        ),
    ) -> Result<(), GpuError> {
        let what = "qwen3moe::routed::enqueue_gate_up";
        let (n_sb, per) = (a.act.n_sb(), a.rows_per_expert);
        let words = match a.ty {
            RoutedTy::Q4k => Q4k::WORDS,
            RoutedTy::Q5k => Q5k::WORDS,
        };
        if per == 0
            || !per.is_multiple_of(WARPS)
            || a.act.m() == 0
            || [a.wg, a.wu]
                .iter()
                .any(|w| w.cols() != n_sb * words || w.rows() != EXPERTS * per)
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "stacks of {} x {} and {} x {} words, {per} rows an expert, {} columns of \
                     {n_sb} super-blocks",
                    a.wg.rows(),
                    a.wg.cols(),
                    a.wu.rows(),
                    a.wu.cols(),
                    a.act.m(),
                ),
            ));
        }
        let (act, limit) = a.rule.code(what)?;
        let (q, s8, d8) = walk_a_planes(a.act);
        let u = |name, v| launch_u32(what, name, v);
        let cfg = LaunchConfig1D::new(u("grid", USED * per / WARPS)?, 256, 0);
        let (n, per) = (u("experts", EXPERTS)?, u("rows", per)?);
        let (sb, iters) = (u("n_sb", n_sb)?, u("iters", n_sb.div_ceil(4))?);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    a.wg.buf(),
                    a.wu.buf(),
                    q,
                    s8,
                    d8,
                    a.logits,
                    n,
                    per,
                    sb,
                    iters,
                    act,
                    limit,
                    fault,
                    h,
                    probs,
                    ids,
                    weights,
                )?;
            }};
        }
        match a.ty {
            RoutedTy::Q4k => launch!(prepare_gate_up_routed_q4k, gate_up_routed_q4k),
            RoutedTy::Q5k => launch!(prepare_gate_up_routed_q5k, gate_up_routed_q5k),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::qwen3moe::router::gated;
    use crate::card_leg::tests::{stack_bytes, words_of};
    use crate::kquant::GateUpAct;
    use crate::quant_sel::QuantSelKernels;
    use crate::route_softmax::{RouterBufs, RouterDims};
    use crate::{Gpu, Q8Act};
    use gguf::quant::GgmlType;
    use model::arch::models::shape::{MoeShape, rules};

    /// The logits launch and the gate·up that routes them against the fused
    /// router and the gate·up over its ids: logits, probabilities, ids, weights
    /// and every row of `h` bit for bit, over a tied logit and both formats, and
    /// a row with an infinite value, which both forms refuse with the router's
    /// fault. Mutants: the ranking read from one logit further; the slot's id
    /// from the slot after.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_routed_gate_up_is_the_router_and_the_gate_up() {
        const K: usize = 2048;
        const FF: usize = 64;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let s = gpu.stream();
        let router = gated::RouterKernels::load(gpu.context()).expect("the router");
        let routed = RoutedKernels::load(gpu.context()).expect("the routed entries");
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("the kquant module");
        let sink = gpu.layer_sink(0).expect("a sink");
        let mut state = 0x5bd1_e995_u64;
        let mut draw = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
                })
                .collect()
        };
        let mut w = draw(ROWS * K, 0.05);
        // Experts 40 and 201 tie, high enough to be picked.
        let row: Vec<f32> = w[40 * K..41 * K].iter().map(|v| 3.0 * v).collect();
        w[40 * K..41 * K].copy_from_slice(&row);
        w[201 * K..202 * K].copy_from_slice(&row);
        let mut x = draw(K, 1.0);
        for (v, r) in x.iter_mut().zip(&row) {
            *v += 0.5 * r.signum();
        }
        let w = DeviceTensor::upload(s, &w, ROWS, K).expect("the router's weight");
        let dims = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: 256,
            top_k: 8,
        })
        .expect("the router's shape");
        for (ty, routed_ty) in [
            (GgmlType::Q4_K, RoutedTy::Q4k),
            (GgmlType::Q5_K, RoutedTy::Q5k),
        ] {
            let stack = |seed| {
                let rows = EXPERTS * FF;
                let v = words_of(&stack_bytes(ty, rows, K, seed), rows);
                DeviceTensor::upload(s, &v, rows, v.len() / rows).expect("a stack")
            };
            let (wg, wu) = (stack(3), stack(5));
            for bad in [false, true] {
                let mut row = x.clone();
                if bad {
                    row[77] = f32::INFINITY;
                }
                let row = DeviceBuffer::from_host(s, &row).expect("the row");
                let clean = DeviceBuffer::from_host(s, &x).expect("the row");
                let mut act = Q8Act::with_tier_cols(s, 1, K).expect("the columns");
                gpu.enqueue_quantize_q8_1_cols(&clean, &mut act, 1, 0)
                    .expect("q8_1");
                let mut two = [
                    RouterBufs::with_tokens(s, dims, 1).expect("the outputs"),
                    RouterBufs::with_tokens(s, dims, 1).expect("the outputs"),
                ];
                let [a, b] = &mut two;
                let mut h = [
                    DeviceBuffer::<f32>::zeroed(s, USED * FF).expect("h"),
                    DeviceBuffer::<f32>::zeroed(s, USED * FF).expect("h"),
                ];
                router
                    .enqueue_fused(s, &w, &row, 1, sink, a)
                    .expect("the fused router");
                let g = GateUpAct {
                    wg: &wg,
                    wu: &wu,
                    act: &act,
                    sel: &a.ids,
                    n_slots: USED,
                    rows_per_expert: FF,
                    slots_per_col: USED,
                    rule: Act::SiluMul,
                };
                match ty {
                    GgmlType::Q4_K => kq.enqueue_gate_up_q4k(s, &g, sink, &mut h[0]),
                    _ => kq.enqueue_gate_up_q5k(s, &g, sink, &mut h[0]),
                }
                .expect("the gate·up");
                s.synchronize().expect("synchronized");
                let f0 = gpu.take_fault().expect("the fault word");
                routed
                    .enqueue_logits(s, &w, &row, &mut b.logits)
                    .expect("the logits");
                let r = RoutedGateUp {
                    ty: routed_ty,
                    wg: &wg,
                    wu: &wu,
                    act: &act,
                    logits: &b.logits,
                    rows_per_expert: FF,
                    rule: Act::SiluMul,
                };
                let out = (&mut b.probs, &mut b.ids, &mut b.weights);
                routed
                    .enqueue_gate_up(s, &r, sink, &mut h[1], out)
                    .expect("the routed gate·up");
                s.synchronize().expect("synchronized");
                let f1 = gpu.take_fault().expect("the fault word");
                let site = |f: &Option<crate::fault::Fault>| f.as_ref().and_then(|f| f.site());
                assert_eq!(f0.is_some(), bad, "{ty}: {f0:?}");
                assert_eq!(site(&f0), site(&f1), "{ty}, bad {bad}");
                let bits = |b: &DeviceBuffer<f32>| -> Vec<u32> {
                    let v = b.to_host_vec(s).expect("a readback");
                    v.iter()
                        .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() })
                        .collect()
                };
                for (name, p, q) in [
                    ("logits", &a.logits, &b.logits),
                    ("probabilities", &a.probs, &b.probs),
                    ("weights", &a.weights, &b.weights),
                ] {
                    assert_eq!(bits(p), bits(q), "{ty}, bad {bad}: {name}");
                }
                if bad {
                    continue; // no ids: the rows are of no pick
                }
                let ids = |b: &RouterBufs| b.ids.to_host_vec(s).expect("the ids");
                assert_eq!(ids(a), ids(b), "{ty}: ids");
                assert!(
                    ids(a).contains(&40) && ids(a).contains(&201),
                    "{ty}: the tie is not among the picks {:?}",
                    ids(a)
                );
                assert_eq!(bits(&h[0]), bits(&h[1]), "{ty}: the rows of h");
            }
        }
    }
}
