//! The launch that writes a unit's f32 rows as the int8 columns a product reads, and what a launch that has a column's
//! values in its registers writes of them itself ([`put_runs`]).

use super::turn::{HALF, RUNS, fold, turn};
use super::{RUN, SIDE, col_scale_at, round};
use crate::GpuError;
use crate::fault::{FaultSink, FaultSite, quad_finite};
use crate::gemm::act32::form_launch;
use crate::gemm::{GemmAct32, MmaForm};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::vector::{F32x4, U32x2};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Values a lane holds of a column's [`RUN`].
const LANE: usize = RUN / 32;

/// The eight values of `v`'s largest magnitude, infinite when one is not finite: `max` drops a NaN.
#[inline(always)]
pub(super) fn peak8(v: [[f32; 4]; 2]) -> f32 {
    let four = |v: [f32; 4]| (v[0].abs().max(v[1].abs())).max(v[2].abs().max(v[3].abs()));
    if quad_finite(v[0]) & quad_finite(v[1]) {
        four(v[0]).max(four(v[1]))
    } else {
        f32::INFINITY
    }
}

/// The largest `v` of the warp's lanes.
#[inline(always)]
fn warp_max(mut v: f32) -> f32 {
    v = v.max(warp::shuffle_xor_f32(v, 1));
    v = v.max(warp::shuffle_xor_f32(v, 2));
    v = v.max(warp::shuffle_xor_f32(v, 4));
    v = v.max(warp::shuffle_xor_f32(v, 8));
    v.max(warp::shuffle_xor_f32(v, 16))
}

/// The sum of `v` over the warp's lanes.
#[inline(always)]
fn warp_sum(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 1);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 8);
    v + warp::shuffle_xor_f32(v, 16)
}

/// Warps of the block that calls [`put_runs`], which holds a run's 256 values, one a thread.
const WARPS: usize = RUN / 32;
/// Shared f32s [`put_runs`] uses, 16-byte aligned: the warps' largest values and sums of squares of each run, then the
/// inverse scales.
pub(crate) const RUNS_SHARED: usize = 2 * RUNS * WARPS + RUNS;

/// The planes a launch writes columns into itself: the codes, the scales' bits ([`col_scale_at`]), the two counters
/// ([`super::Counted`]), and the runs a column holds.
#[derive(Clone, Copy)]
pub(crate) struct ColumnPlanes {
    pub(crate) xq: *mut u32,
    pub(crate) d: *mut u32,
    pub(crate) over: *mut u32,
    pub(crate) blocks: usize,
}

/// Runs `b .. b + live` of column `c` into `o`, the codes and scales [`int8_columns`](int8_column_kernels::int8_columns)
/// writes of the same values: value `t` of run `b + i` is thread `t`'s `v[i]`. Whether a value of the run this thread
/// closed is not finite: that run's scale is NaN.
///
/// # Safety
/// The 256 threads `tid` of a block call converged with the same `c`, `b` and `live <= MOST <= RUNS`. `o` has room for the runs, and
/// no other block writes them; `sh` is the block's aligned [`RUNS_SHARED`] f32s, which nothing else uses meanwhile.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn put_runs<const MOST: usize>(
    o: ColumnPlanes,
    (c, b, live): (usize, usize, usize),
    v: &[f32; RUNS],
    tid: usize,
    sh: *mut f32,
) -> bool {
    const SQUARES: usize = RUNS * WARPS;
    const INVERSES: usize = 2 * RUNS * WARPS;
    let (wp, lane) = (tid / 32, tid % 32);
    // Eight runs of one kind at a time: what a thread holds here is what bounds the blocks on a core ([`HALF`]).
    for g in 0..RUNS / HALF {
        thread::__unroll_config::<0>();
        let mut tops = [0.0f32; HALF];
        for i in 0..HALF {
            thread::__unroll_config::<0>();
            if g * HALF + i < MOST && g * HALF + i < live {
                let x = v[g * HALF + i];
                // `max` drops a NaN.
                tops[i] = if x.is_finite() {
                    x.abs()
                } else {
                    f32::INFINITY
                };
            }
        }
        let top = fold::<false>(&mut tops, lane);
        if lane < 2 * HALF && lane.is_multiple_of(2) {
            // SAFETY: run `g·HALF + lane / 2`'s word of this warp, inside the block's shared words, this lane's alone.
            unsafe { *sh.add((g * HALF + lane / 2) * WARPS + wp) = top };
        }
    }
    for g in 0..RUNS / HALF {
        thread::__unroll_config::<0>();
        let mut squares = [0.0f32; HALF];
        for i in 0..HALF {
            thread::__unroll_config::<0>();
            if g * HALF + i < MOST && g * HALF + i < live {
                squares[i] = v[g * HALF + i] * v[g * HALF + i];
            }
        }
        let square = fold::<true>(&mut squares, lane);
        if lane < 2 * HALF && lane.is_multiple_of(2) {
            // SAFETY: as above, in the words of the sums.
            unsafe { *sh.add(SQUARES + (g * HALF + lane / 2) * WARPS + wp) = square };
        }
    }
    thread::sync_threads();
    let mut refused = false;
    if tid < live {
        // SAFETY: run `tid`'s eight words of either kind, 16-byte aligned, which the barrier published.
        let (t, q) = unsafe {
            let (t, q) = (sh.add(tid * WARPS), sh.add(SQUARES + tid * WARPS));
            (
                [(*t.cast::<F32x4>()).0, (*t.add(4).cast::<F32x4>()).0],
                [(*q.cast::<F32x4>()).0, (*q.add(4).cast::<F32x4>()).0],
            )
        };
        let amax = peak8(t);
        refused = !amax.is_finite();
        let (scale, inv) = round::scale(amax);
        let four = |v: [f32; 4]| v[0] + v[1] + (v[2] + v[3]);
        // SAFETY: this thread's own inverse, and the plane's own index of (column, run), this thread's alone.
        unsafe {
            *sh.add(INVERSES + tid) = inv;
            *o.d.add(col_scale_at(c, b + tid, o.blocks)) = scale.to_bits();
        }
        if round::over(amax, four(q[0]) + four(q[1])) {
            // SAFETY: word 1 of the two counters; every access to it is atomic.
            let count = unsafe { DeviceAtomicU32::from_ptr(o.over.add(1)) };
            count.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
    thread::sync_threads();
    for g in 0..RUNS / 4 {
        thread::__unroll_config::<0>();
        if 4 * g < MOST && 4 * g < live {
            // SAFETY: four inverses of the block's sixteen, aligned, published by the barrier; those past `live` are
            // multiplied into codes that are not stored.
            let inv = unsafe { (*sh.add(INVERSES + 4 * g).cast::<F32x4>()).0 };
            let codes = round::code(v[4 * g], inv[0])
                | (round::code(v[4 * g + 1], inv[1]) << 8)
                | (round::code(v[4 * g + 2], inv[2]) << 16)
                | (round::code(v[4 * g + 3], inv[3]) << 24);
            let word = turn(codes, lane);
            let run = 4 * g + lane % 4;
            if run < live {
                // SAFETY: word `tid / 4` of a live run's 64: of the four lanes that share it, this run is this lane's.
                unsafe { *o.xq.add((c * o.blocks + b + run) * (RUN / 4) + tid / 4) = word };
            }
        }
    }
    refused
}

#[allow(
    dead_code,
    reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
)]
#[cuda_module]
mod int8_column_kernels {
    use super::*;

    /// The columns' codes into `xq` and their scales' bits into `d`, a warp a column: lane `l` holds values
    /// `8l .. 8l + 8` of each [`RUN`]. An outlier's block is added to word 1 of `over`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            n >= 1,
            k >= 256,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            over.len() >= 2
        )
    )]
    pub fn int8_columns(
        x: &[f32],
        n: u32,
        k: u32,
        mut xq: DisjointSlice<u32>,
        mut d: DisjointSlice<u32>,
        mut over: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        let (c, lane) = (thread::index_1d().get() / 32, warp::lane_id() as usize);
        if c >= n as usize {
            return; // warp-uniform: one warp a column
        }
        let k = k as usize;
        let blocks = k / RUN;
        let (mut refused, mut outliers) = (false, 0u32);
        let mut b = 0;
        while b < blocks {
            let at = c * k + RUN * b + LANE * lane;
            // SAFETY: eight values of column `c < n`'s block `b < k / RUN`, 16-byte aligned from an aligned base, which
            // the launcher checks.
            let v = unsafe {
                [
                    (*x.as_ptr().add(at).cast::<F32x4>()).0,
                    (*x.as_ptr().add(at + 4).cast::<F32x4>()).0,
                ]
            };
            let amax = warp_max(peak8(v));
            refused |= !amax.is_finite();
            outliers += u32::from(round::over(
                amax,
                warp_sum(round::squares(v[0]) + round::squares(v[1])),
            ));
            let (scale, inv) = round::scale(amax);
            let words = U32x2([round::word(v[0], inv), round::word(v[1], inv)]);
            // SAFETY: words `2l` and `2l + 1` of the block's 64, an aligned pair, this lane's alone.
            unsafe {
                *xq.as_mut_ptr()
                    .add(c * k / 4 + RUN / 4 * b + 2 * lane)
                    .cast::<U32x2>() = words;
            }
            if lane == 0 {
                // SAFETY: the plane's own index of (column, block), this lane's alone; the launcher checks the plane
                // holds whole tiles of columns.
                unsafe { *d.get_unchecked_mut(col_scale_at(c, b, blocks)) = scale.to_bits() };
            }
            b += 1;
        }
        if lane == 0 {
            if refused {
                fault.raise(FaultSite::QuantColumn);
            }
            if outliers > 0 {
                // SAFETY: word 1 of the two the contract holds; every access to it is atomic.
                let count = unsafe { DeviceAtomicU32::from_ptr(over.as_mut_ptr().add(1)) };
                count.fetch_add(outliers, AtomicOrdering::Relaxed);
            }
        }
    }
}

pub(super) struct Kernels {
    module: int8_column_kernels::LoadedModule,
}

impl Kernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the launcher checks its
        // launch contract.
        let module = unsafe { crate::shared_module!(int8_column_kernels, ctx)? };
        Ok(Kernels { module })
    }

    /// The int8 form of the first `n` columns of `x` into `act`.
    pub(super) fn enqueue(
        &self,
        stream: &CudaStream,
        (x, n): (&DeviceBuffer<f32>, usize),
        act: &mut GemmAct32,
        over: &mut DeviceBuffer<u32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::columns";
        let blocks = act.k() / RUN;
        let (cfg, k, n_cols, form) = form_launch(WHAT, x, n, act, MmaForm::Int8)?;
        form.of = None;
        if !form.words.cu_deviceptr().is_multiple_of(16)
            || form.scales.len() < n.next_multiple_of(SIDE) * blocks
        {
            return Err(GpuError::state(
                WHAT,
                "a form at a 16-byte address, a scale a run of whole tiles",
            ));
        }
        let prep = self.module.prepare_int8_columns(cfg)?;
        let (words, scales) = (&mut form.words, &mut form.scales);
        self.module
            .int8_columns(stream, &prep, x, n_cols, k, words, scales, over, fault)?;
        form.of = Some((x.cu_deviceptr(), n));
        Ok(())
    }
}
