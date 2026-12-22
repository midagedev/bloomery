//! A step's router on the card, and a verify's: `bloomery_gpu::route_body::sigmoid_keyed_512_10` for one
//! to [`ROUTE_ROWS`] tokens in one launch, its bits kept, with a selection that has no serial walk.
//!
//! A token's grid is the common entry's: 128 blocks of 128 threads, a warp a row of the router, and the
//! token's block that draws its last ticket selects. There the common entry's lane 0 walks all 512 keys in
//! shared memory for a value that is not finite, after ten rounds that read sixteen keys a lane from
//! shared memory. Here a lane issues the reads of its sixteen scores and biases together, keeps the
//! keys in registers and checks its own; the warp votes once. The ten picked scores are read, divided
//! and stored by ten lanes, and one lane sums them in f64 in slot order, as the common entry does.
//!
//! The step's experts wait on this launch: the host tier's share starts at its ids and works while
//! the card goes on to the block's mixer ([`crate::body::placed`]), so its length is time the host
//! does not have. The common rows entry waits twice for the card's front end, a product launch
//! and a pick launch; here a verify's tokens are more blocks of the one launch, each token's own (512
//! warps a token, every one resident on the card at once), reading the router again from the L2. A
//! pass of more rows keeps the common entry's two launches.

use bloomery_gpu::q8f32::f32_lane_partial_1col_w32;
use bloomery_gpu::route_body::sigmoid_keyed_512_10::{BiasSpace, N_EXPERT, N_USED};
use bloomery_gpu::route_core::{Sigmoid, renorm_divisor, router_score};
use bloomery_gpu::{DeviceTensor, FaultSink, FaultSite, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, threadfence, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Threads of a router block, four rows of the router a block.
const ROUTE_THREADS: u32 = 128;
/// Blocks a token: every expert's row has one warp.
const ROUTE_BLOCKS: usize = N_EXPERT / 4;
/// The most tokens of one launch: a verify's.
pub const ROUTE_ROWS: usize = super::body::VERIFY_ROWS;
/// Keys a lane of the selecting warp holds.
const HELD: usize = 16;
// The entry's `launch_bounds`, contract, rows a block, keys a lane and slots are literals.
const _: () = assert!(ROUTE_THREADS == 128 && N_EXPERT == 32 * HELD && N_USED == 10);
const _: () = assert!(ROUTE_BLOCKS == 128);

#[allow(
    dead_code,
    reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
)]
#[cuda_module]
mod route_kernels {
    use super::*;

    /// The router for `m` tokens, blocks `128 t .. 128 (t + 1)` token `t`'s, row `t` of `x` and of
    /// every result. For each token: `logits[e]` (row `e` of `w` by `x`, the common row walk), `probs[e]`
    /// its sigmoid, and the ten largest keys (`probs[e] + bias[e]`, or `logits[e] + bias[e]` with
    /// `logit_key`), equal keys to the smaller id, into `ids` in rank order with
    /// `weights = p / (sum p + 1e-20) · scale`. A key that is not finite raises
    /// [`FaultSite::Router`] and leaves NaN weights; `ids` is then no defined pick. `done[t]` is
    /// the token's block ticket count: zero before the launch and after it.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            w.len() >= 512 * k,
            x.len() >= m * k,
            bias.len() >= 512,
            logits.len() >= m * 512,
            probs.len() >= m * 512,
            ids.len() >= m * 10,
            weights.len() >= m * 10,
            done.len() >= m
        )
    )]
    pub fn route_rows_512_10(
        w: &[f32],
        x: &[f32],
        bias: &[f32],
        logit_key: u32,
        k: u32,
        m: u32,
        scale: f32,
        mut logits: DisjointSlice<f32>,
        mut probs: DisjointSlice<f32>,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
        mut done: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        static mut PICK: SharedArray<f32, 11> = SharedArray::UNINIT;
        // SAFETY: LAST and PICK are this block's own shared arrays; the raw form reaches each
        // `static mut` without a reference.
        let (last, pick) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut LAST),
                SharedArray::as_raw_mut_ptr(&raw mut PICK),
            )
        };
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let block = thread::blockIdx_x() as usize;
        let t = block / 128;
        if t >= m as usize {
            return;
        }
        let row = block % 128 * 4 + tid / 32;
        // The token's row of each result.
        let (keyed, slots) = (t * 512, t * 10);
        {
            // SAFETY: t < m, so the token's k values lie inside x by the launch contract.
            let x =
                unsafe { core::slice::from_raw_parts(x.as_ptr().add(t * k as usize), k as usize) };
            // SAFETY: row < 512, so the row lies in `w` by the launch contract, and `x` holds its k;
            // the launcher passes k a positive multiple of 32; lane < 32.
            let partial = unsafe { f32_lane_partial_1col_w32(w, x, k, row, lane) };
            let logit = warp::reduce_sum_f32(partial);
            if lane == 0 {
                // SAFETY: t < m and row < 512, inside both by the launch contract; lane 0 of the
                // row's warp is each slot's only writer.
                unsafe {
                    *logits.get_unchecked_mut(keyed + row) = logit;
                    *probs.get_unchecked_mut(keyed + row) = router_score::<Sigmoid>(logit);
                }
            }
        }
        threadfence();
        thread::sync_threads();
        // SAFETY: t < m, inside `done` by the launch contract.
        let ticket = unsafe { done.as_mut_ptr().add(t) };
        if tid == 0 {
            // SAFETY: `ticket` is done[t], inside `done`; every access to it is atomic.
            let count = unsafe { DeviceAtomicU32::from_ptr(ticket) };
            let drawn = count.fetch_add(1, AtomicOrdering::AcqRel) + 1;
            // SAFETY: one slot, thread 0 alone writes it before the barrier below.
            unsafe { *last = u32::from(drawn == 128) };
        }
        thread::sync_threads();
        // Block-uniform: no barrier below is skipped by part of a block.
        // SAFETY: thread 0 wrote the slot before the barrier above.
        if unsafe { *last } == 0 {
            return;
        }

        // The token's last block: every row's logit and score are published.
        let mut mine = 0u32;
        let mut refused = false;
        if tid < 32 {
            // SAFETY: t < m, so the token's 512 values lie inside both by the launch contract.
            let of = unsafe {
                if logit_key != 0 {
                    logits.as_mut_ptr().add(keyed)
                } else {
                    probs.as_mut_ptr().add(keyed)
                }
            };
            macro_rules! each {
                ($f:ident) => {
                    [
                        $f!(0),
                        $f!(1),
                        $f!(2),
                        $f!(3),
                        $f!(4),
                        $f!(5),
                        $f!(6),
                        $f!(7),
                        $f!(8),
                        $f!(9),
                        $f!(10),
                        $f!(11),
                        $f!(12),
                        $f!(13),
                        $f!(14),
                        $f!(15),
                    ]
                };
            }
            // Every read is issued before the first use of one.
            macro_rules! score_at {
                ($j:literal) => {
                    // SAFETY: lane + 32·j < 512, inside the token's values.
                    unsafe { core::ptr::read_volatile(of.add(lane + 32 * $j)) }
                };
            }
            macro_rules! bias_at {
                ($j:literal) => {
                    // SAFETY: lane + 32·j < 512, inside bias by the launch contract.
                    unsafe { *bias.get_unchecked(lane + 32 * $j) }
                };
            }
            let scores: [f32; HELD] = each!(score_at);
            let biases: [f32; HELD] = each!(bias_at);
            macro_rules! key_at {
                ($j:literal) => {
                    scores[$j] + biases[$j]
                };
            }
            let mut keys: [f32; HELD] = each!(key_at);
            macro_rules! bad_at {
                ($j:literal) => {
                    !keys[$j].is_finite()
                };
            }
            let bad: [bool; HELD] = each!(bad_at);
            let bad = (bad[0] | bad[1] | bad[2] | bad[3])
                | (bad[4] | bad[5] | bad[6] | bad[7])
                | (bad[8] | bad[9] | bad[10] | bad[11])
                | (bad[12] | bad[13] | bad[14] | bad[15]);
            if bad {
                fault.raise(FaultSite::Router);
            }
            refused = warp::any(bad);

            // The larger key; the first on a tie, which is the smaller id at every use below.
            let max = |a: (f32, u32), b: (f32, u32)| if b.0 > a.0 { b } else { a };
            let mut s = 0usize;
            while s < 10 {
                macro_rules! cand {
                    ($j:literal) => {
                        (keys[$j], $j as u32)
                    };
                }
                let c: [(f32, u32); HELD] = each!(cand);
                let q0 = max(max(c[0], c[1]), max(c[2], c[3]));
                let q1 = max(max(c[4], c[5]), max(c[6], c[7]));
                let q2 = max(max(c[8], c[9]), max(c[10], c[11]));
                let q3 = max(max(c[12], c[13]), max(c[14], c[15]));
                let (mut bv, bj) = max(max(q0, q1), max(q2, q3));
                let mut bi = lane as u32 + 32 * bj;
                let mut off = 16u32;
                while off > 0 {
                    let (ov, oi) = (warp::shuffle_xor_f32(bv, off), warp::shuffle_xor(bi, off));
                    if ov > bv || (ov == bv && oi < bi) {
                        bv = ov;
                        bi = oi;
                    }
                    off >>= 1;
                }
                // Every lane leaves the butterfly with the same winner; its owner drops the key.
                let won = if bi % 32 == lane as u32 { bi / 32 } else { 32 };
                macro_rules! left {
                    ($j:literal) => {
                        if won == $j {
                            f32::NEG_INFINITY
                        } else {
                            keys[$j]
                        }
                    };
                }
                keys = each!(left);
                if s == lane {
                    mine = bi;
                }
                s += 1;
            }
            if lane < 10 {
                // SAFETY: mine < 512, a held key's id, inside the token's probs; lane < 10, inside the
                // token's ids and PICK, each entry written by its own lane before the barrier below.
                unsafe {
                    *pick.add(lane) =
                        core::ptr::read_volatile(probs.as_mut_ptr().add(keyed + mine as usize));
                    *ids.get_unchecked_mut(slots + lane) = mine;
                }
            }
        }
        thread::sync_threads();
        if tid == 0 {
            let mut sum = 0.0f64;
            let mut s = 0usize;
            while s < 10 {
                // SAFETY: s < 10, published by the barrier above.
                sum += f64::from(unsafe { *pick.add(s) });
                s += 1;
            }
            // SAFETY: the eleventh entry, thread 0 alone writes it before the barrier below.
            unsafe { *pick.add(10) = renorm_divisor(sum as f32) };
        }
        thread::sync_threads();
        if tid < 10 {
            let wt = if refused {
                f32::NAN
            } else {
                // SAFETY: tid < 10 and entry 10, published by the barriers above.
                unsafe { *pick.add(tid) / *pick.add(10) * scale }
            };
            if !wt.is_finite() {
                fault.raise(FaultSite::Router);
            }
            // SAFETY: tid < 10, inside the token's weights by the launch contract; one lane a slot.
            unsafe { *weights.get_unchecked_mut(slots + tid) = wt };
        }
        if tid == 0 {
            // SAFETY: `ticket` is done[t]; every block of the token has drawn its ticket by now.
            let count = unsafe { DeviceAtomicU32::from_ptr(ticket) };
            count.store(0, AtomicOrdering::Relaxed);
        }
    }
}

/// Where a launch writes its tokens' results, a row a token.
pub struct RouteOut<'a> {
    /// The router's logits, `[m][N_EXPERT]`.
    pub logits: &'a mut DeviceBuffer<f32>,
    /// The picks in rank order, `[m][N_USED]`.
    pub ids: &'a mut DeviceBuffer<u32>,
    /// The picks' weights, `[m][N_USED]`.
    pub weights: &'a mut DeviceBuffer<f32>,
}

/// The router's module, its scores and its ticket counts. Both serve one launch at a time, so one
/// stream orders the launches of a `RouteKernels`.
pub struct RouteKernels {
    module: route_kernels::LoadedModule,
    probs: DeviceBuffer<f32>,
    done: DeviceBuffer<u32>,
}

impl RouteKernels {
    /// Load the entry into `ctx`, the ticket counts zeroed on `stream`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>, stream: &CudaStream) -> Result<RouteKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(route_kernels, ctx)? };
        Ok(RouteKernels {
            module,
            probs: DeviceBuffer::zeroed(stream, ROUTE_ROWS * N_EXPERT)?,
            done: DeviceBuffer::zeroed(stream, ROUTE_ROWS)?,
        })
    }

    /// The device bytes of the scores and the ticket counts.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.probs.num_bytes() + self.done.num_bytes()
    }

    /// The scores of the last launch's tokens, `[m][N_EXPERT]`.
    #[must_use]
    pub fn probs(&self) -> &DeviceBuffer<f32> {
        &self.probs
    }

    /// The ticket counts as they stand: zero between launches.
    pub fn tickets(&self, stream: &CudaStream) -> Result<Vec<u32>, GpuError> {
        Ok(self.done.to_host_vec(stream)?)
    }

    /// Enqueue the router for `m` tokens (at most [`ROUTE_ROWS`]) on `stream`: `w` the router
    /// ([`N_EXPERT`] rows of a positive multiple of 32 values), `x` a row a token, `bias` the
    /// selection biases in `space`, `scale` the file's `routed_scale`; the results into `out`, bit for
    /// bit what `sigmoid_keyed_512_10::RouterKernels::enqueue_router` writes for each token by itself.
    /// Shapes outside the buffers are refused by name. One launch. Asynchronous, allocation-free,
    /// capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "the launcher's inputs are the kernel's (rust-quality R8)"
    )]
    pub fn enqueue(
        &mut self,
        stream: &CudaStream,
        w: &DeviceTensor<f32>,
        (x, m): (&DeviceBuffer<f32>, usize),
        (bias, space): (&DeviceBuffer<f32>, BiasSpace),
        scale: f32,
        out: RouteOut<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "mistral5::route_rows";
        let k = w.cols();
        if w.rows() != N_EXPERT || k == 0 || !k.is_multiple_of(32) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a router of {} x {k}, not {N_EXPERT} rows of a positive multiple of 32",
                    w.rows()
                ),
            ));
        }
        if m == 0
            || m > ROUTE_ROWS
            || x.len() < m * k
            || bias.len() < N_EXPERT
            || out.logits.len() < m * N_EXPERT
            || out.ids.len() < m * N_USED
            || out.weights.len() < m * N_USED
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} tokens of {k} (1 to {ROUTE_ROWS}): x {}, bias {}, logits {}, ids {}, weights {}",
                    x.len(),
                    bias.len(),
                    out.logits.len(),
                    out.ids.len(),
                    out.weights.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "grid", m * ROUTE_BLOCKS)?;
        let prep =
            self.module
                .prepare_route_rows_512_10(LaunchConfig1D::new(grid, ROUTE_THREADS, 0))?;
        self.module.route_rows_512_10(
            stream,
            &prep,
            w.buf(),
            x,
            bias,
            u32::from(space == BiasSpace::Logit),
            launch_u32(WHAT, "k", k)?,
            launch_u32(WHAT, "m", m)?,
            scale,
            out.logits,
            &mut self.probs,
            out.ids,
            out.weights,
            &mut self.done,
            fault,
        )?;
        Ok(())
    }
}
