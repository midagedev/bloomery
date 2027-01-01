//! [`super::ahead`]'s mix with both matrices in registers ([`MixForm::Held`]): its values bit for bit, in its three
//! launches, the norm the same entry.
//!
//! An up block of [`super::ahead`] takes most of a multiprocessor's registers, so its weights are asked for only once the
//! down's blocks have left. Here one BF16 word, two neighbouring lanes' values, goes to one thread: half the registers
//! hold a row, and a down block and an up block are resident side by side with every weight of the mix on its way while
//! the norm still runs.
//!
//! - `hc_held_down_bf16_4`: a block takes eight rows of one stream, a half-warp a row, held before the wait; behind it the
//!   block's threads touch each line of the stream once, so the walk reads L1, and walk the columns two at a time.
//! - `hc_held_up_mix_bf16_4`: a block takes sixteen hidden values, a half-warp each, their four rows held before the wait.
//!
//! Order of arithmetic: thread `j` of a half-warp carries lanes `2j` and `2j + 1` of the one-warp walk, each its own chain
//! of fused multiply-adds from 0.0 in increasing `t`, and [`half_sum`] adds the lanes as `warp::reduce_sum_f32` does.

use super::ahead::down_inject_held;
use super::*;
use crate::cores::{next_may_start, still_written, wait_for_last};
use cuda_device::vector::{F32x2, as_vectors};

/// Threads that take one row: each the two values of a word.
const HALF: usize = 16;
/// Rows a down block takes of one stream, a half-warp each, and its threads.
const DOWN_ROWS: usize = 8;
pub(super) const HELD_DOWN_THREADS: usize = DOWN_ROWS * HALF;
/// Steps of 32 values in the widest stream.
const STEPS: usize = 2560 / 32;
const STEPS_2048: usize = 2048 / 32;
/// Steps whose stream values are asked for together.
const TRIP: usize = 8;
const _: () = assert!(STEPS.is_multiple_of(TRIP) && STEPS_2048.is_multiple_of(TRIP));
/// Passes of a down block's threads over the lines of a stream's columns: 32 values, one step, are an L1 line.
const TOUCHES: usize = (MAX_COLS * STEPS).div_ceil(HELD_DOWN_THREADS);
/// Warps of a down block, and the chunks of an inject row each takes.
const INJ_WARPS: usize = HELD_DOWN_THREADS / 32;
const INJ_CHUNKS: usize = DOWN_WARPS / INJ_WARPS;
/// Hidden values an up block takes, a half-warp each, and its threads.
const UP_HIDDEN: usize = 16;
pub(super) const HELD_UP_THREADS: usize = UP_HIDDEN * HALF;
const _: () = assert!((runtime::hc_gated::HIDDEN_ALIGN as usize).is_multiple_of(UP_HIDDEN));
/// Passes of an up block's threads over the bottleneck.
const UP_PASSES: usize = (MAX_COLS * RANK).div_ceil(HELD_UP_THREADS);
/// A column mixes in one thread of its half-warp.
const _: () = assert!(MAX_COLS <= HALF);

/// The sum of a row's 32 lanes from thread `j`'s two, `[lane 2j, lane 2j + 1]`, in all sixteen threads of its half-warp:
/// `warp::reduce_sum_f32`'s tree. Lane xor 16, 8, 4 and 2 are thread xor 8, 4, 2 and 1 and lane xor 1 joins the two
/// parities. A thread keeps one parity from the first exchange on, its partner in it the other, so each exchange is one
/// shuffle.
#[inline(always)]
fn half_sum(f: [f32; 2], j: usize) -> f32 {
    let odd = j & 8 != 0;
    let (keep, give) = if odd { (f[1], f[0]) } else { (f[0], f[1]) };
    let v = keep + warp::shuffle_xor_f32(give, 8);
    let v = v + warp::shuffle_xor_f32(v, 4);
    let v = v + warp::shuffle_xor_f32(v, 2);
    let v = v + warp::shuffle_xor_f32(v, 1);
    v + warp::shuffle_xor_f32(v, 8)
}

/// A down block's rows over streams of `32·H` values: each half-warp one row of stream `s`, held ahead of the entry's wait,
/// which this makes, then `m` columns of the streams two at a time.
///
/// # Safety
/// The entry's launch contract with `hidden` `32·H`, a live tile's stream `s < STREAMS` and first row `row0`, `row0 +
/// 7 < rank`; every thread of a [`HELD_DOWN_THREADS`] block calls it.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn down_held<const H: usize>(
    w: &[u32],
    xn: &[f32],
    (rank, m): (usize, usize),
    (row0, s): (usize, usize),
    fault: FaultSink,
    part: &mut DisjointSlice<f32>,
) {
    let tid = thread::threadIdx_x() as usize;
    let (row, j) = (row0 + tid / HALF, tid % HALF);
    let hid = 32 * H;
    let mut wv = [0u32; H];
    for t in 0..H {
        thread::__unroll_config::<0>();
        // SAFETY: values 32t + 2j and the one behind it of row `row` < rank's stream s: one word of the words.
        wv[t] = unsafe { *w.get_unchecked((row * STREAMS + s) * (hid / 2) + HALF * t + j) };
    }
    wait_for_last();
    let Some(xs) = as_vectors::<F32x2>(xn) else {
        fault.raise(SITE);
        return;
    };
    // Pair 0 of column c's stream.
    let col = |c: usize| (c * STREAMS + s) * (hid / 2);
    let mut finite = true;
    for p in 0..TOUCHES {
        thread::__unroll_config::<0>();
        let l = tid + p * HELD_DOWN_THREADS;
        if l < m * H {
            // SAFETY: column l / H < m, step l mod H < H: a pair of the column's stream.
            let F32x2([v, _]) = unsafe { *xs.get_unchecked(col(l / H) + HALF * (l % H)) };
            finite &= v.is_finite();
        }
    }
    // Every row's sum over such a value is not finite either, which raises the same fault.
    if !finite {
        fault.raise(SITE);
    }
    let mut c0 = 0;
    while c0 < m {
        // An odd count's last column walks beside itself.
        let c1 = if c0 + 1 < m { c0 + 1 } else { c0 };
        let at = [col(c0) + j, col(c1) + j];
        let mut f = [[0.0f32; 2]; 2];
        for g in 0..H / TRIP {
            thread::__unroll_config::<0>();
            let mut x = [[[0.0f32; 2]; TRIP]; 2];
            for c in 0..2 {
                thread::__unroll_config::<0>();
                for t in 0..TRIP {
                    thread::__unroll_config::<0>();
                    // SAFETY: step TRIP·g + t < H of a column below m.
                    x[c][t] = unsafe { xs.get_unchecked(at[c] + HALF * (TRIP * g + t)).0 };
                }
            }
            for t in 0..TRIP {
                thread::__unroll_config::<0>();
                let q = wv[TRIP * g + t];
                let v = [Bf16Words::widen(q, false), Bf16Words::widen(q, true)];
                for c in 0..2 {
                    thread::__unroll_config::<0>();
                    f[c][0] = f32::mul_add(v[0], x[c][t][0], f[c][0]);
                    f[c][1] = f32::mul_add(v[1], x[c][t][1], f[c][1]);
                }
            }
        }
        let (a, b) = (half_sum(f[0], j), half_sum(f[1], j));
        if j == 0 {
            if !(a.is_finite() & b.is_finite()) {
                fault.raise(SITE);
            }
            // SAFETY: slots (c·rank + row)·4 + s of columns below m and a row below rank, this half-warp's own.
            unsafe {
                *part.get_unchecked_mut((c0 * rank + row) * STREAMS + s) = a;
                if c1 != c0 {
                    *part.get_unchecked_mut((c1 * rank + row) * STREAMS + s) = b;
                }
            }
        }
        c0 += 2;
    }
}

/// An up block over BF16 rows of `R` values ([`super::up_bf16`]'s values): half-warp `h mod 16` holds hidden value `h`'s
/// four rows, waits once, asks for the down's sums of its share of the bottleneck and the normed values of its thread's
/// column together, and after the block's barrier walks the rows two columns at a time.
///
/// # Safety
/// The entry's launch contract with `rank` `R`; every thread of a [`HELD_UP_THREADS`] block calls it, and `lo_s` is
/// `MAX_COLS·RANK` f32 of the block's shared memory, 8-byte aligned, nothing else uses.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn up_held<const R: usize>(
    w: &[u32],
    (sums, ipart, xn): (&[f32], &[f32], &[f32]),
    (hidden, m, inject): (u32, u32, u32),
    fault: FaultSink,
    (lo, wgt, mixed): (
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<f32>,
    ),
    lo_s: *mut f32,
) {
    let (b, tid) = (
        thread::blockIdx_x() as usize,
        thread::threadIdx_x() as usize,
    );
    let (hid, cols) = (hidden as usize, m as usize);
    let (h, j) = (b * UP_HIDDEN + tid / HALF, tid % HALF);
    if h >= hid {
        return; // block-uniform: hidden is a multiple of UP_HIDDEN
    }
    let mut q = [[0u32; UP_CHUNKS]; STREAMS];
    for s in 0..STREAMS {
        thread::__unroll_config::<0>();
        for t in 0..UP_CHUNKS {
            thread::__unroll_config::<0>();
            if t < R / 32 {
                // SAFETY: row s·hidden + h < STREAMS·hidden, values 32t + 2j and the one behind it below R.
                q[s][t] = unsafe { *w.get_unchecked((s * hid + h) * (R / 2) + HALF * t + j) };
            }
        }
    }
    // The loads above are of weights; everything below is a value the launches before this one write.
    wait_for_last();
    let Some(sv) = as_vectors::<F32x4>(sums) else {
        fault.raise(SITE);
        return;
    };
    let mut part = [[0.0f32; 4]; UP_PASSES];
    for p in 0..UP_PASSES {
        thread::__unroll_config::<0>();
        let e = tid + p * HELD_UP_THREADS;
        if e < cols * R {
            // SAFETY: sums holds four values for each of the m·R of the bottleneck.
            part[p] = unsafe { sv.get_unchecked(e).0 };
        }
    }
    let mut xs = [0.0f32; STREAMS];
    if j < cols {
        for s in 0..STREAMS {
            thread::__unroll_config::<0>();
            // SAFETY: column j < m, stream s, h < hidden.
            xs[s] = unsafe { *xn.get_unchecked((j * STREAMS + s) * hid + h) };
        }
    }
    if b == 0 && inject == 1 {
        // SAFETY: the launch contract holds with inject 1; block 0 alone writes wgt, each thread its own slot.
        unsafe { inject_weights(ipart, m, tid, fault, wgt) };
    }
    for p in 0..UP_PASSES {
        thread::__unroll_config::<0>();
        let e = tid + p * HELD_UP_THREADS;
        if e < cols * R {
            let [s0, s1, s2, s3] = part[p];
            let sum = ((s0 + s1) + s2) + s3;
            let l = if sum.is_finite() {
                silu(sum * INV)
            } else {
                f32::NAN
            };
            // SAFETY: e < m·R <= MAX_COLS·R, this thread's slot.
            unsafe { *lo_s.add(e) = l };
            if b == 0 {
                if !l.is_finite() {
                    fault.raise(SITE);
                }
                // SAFETY: e < m·R <= lo.len(); block 0 alone writes lo.
                unsafe { *lo.get_unchecked_mut(e) = l };
            }
        }
    }
    thread::sync_threads();
    let pairs = lo_s.cast_const().cast::<F32x2>();
    let mut mine = [0.0f32; STREAMS];
    let mut c0 = 0;
    while c0 < cols {
        // An odd count's last column walks beside itself.
        let c1 = if c0 + 1 < cols { c0 + 1 } else { c0 };
        let at = [c0 * (R / 2) + j, c1 * (R / 2) + j];
        let mut x = [[[0.0f32; 2]; UP_CHUNKS]; 2];
        for c in 0..2 {
            thread::__unroll_config::<0>();
            for t in 0..UP_CHUNKS {
                thread::__unroll_config::<0>();
                if t < R / 32 {
                    // SAFETY: values 32t + 2j and the one behind it of a column below m, which lo_s holds since the
                    // barrier; an even value of an aligned array.
                    x[c][t] = unsafe { (*pairs.add(at[c] + HALF * t)).0 };
                }
            }
        }
        for s in 0..STREAMS {
            thread::__unroll_config::<0>();
            let mut f = [[0.0f32; 2]; 2];
            for t in 0..UP_CHUNKS {
                thread::__unroll_config::<0>();
                if t < R / 32 {
                    let v = [
                        Bf16Words::widen(q[s][t], false),
                        Bf16Words::widen(q[s][t], true),
                    ];
                    for c in 0..2 {
                        thread::__unroll_config::<0>();
                        f[c][0] = f32::mul_add(v[0], x[c][t][0], f[c][0]);
                        f[c][1] = f32::mul_add(v[1], x[c][t][1], f[c][1]);
                    }
                }
            }
            let (g0, g1) = (half_sum(f[0], j), half_sum(f[1], j));
            if j == c0 {
                mine[s] = g0;
            } else if j == c1 {
                mine[s] = g1;
            }
        }
        c0 += 2;
    }
    if j < cols {
        let mut acc = 0.0f32;
        for s in 0..STREAMS {
            thread::__unroll_config::<0>();
            acc = mix_step(acc, xs[s], gate_value(mine[s]), s);
        }
        // SAFETY: j·hidden + h < m·hidden <= mixed.len(); this half-warp owns h.
        unsafe { store_mix(acc, j * hid + h, fault, mixed) };
    }
}

// ---------------------------------------------------------------- kernels

#[cuda_module]
mod held_kernels {
    use super::*;

    /// `hc_ahead_down_bf16_4` in its values, its rows in registers ahead of the wait ([`down_held`]): block `b < rank / 8 ·
    /// 4` takes stream `b mod 4` of the eight rows from `8·(b / 4)`, a half-warp a row; with `inject` 1 the sixteen behind
    /// them are `down_inject`'s.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            inject <= 1,
            hidden <= 2560,
            2 * w.len() >= 4 * rank * hidden,
            inj.len() >= inject * 16 * hidden,
            xn.len() >= m * 4 * hidden,
            dpart.len() >= m * 4 * rank,
            ipart.len() >= m * 16
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_held_down_bf16_4(
        w: &[u32],
        inj: &[f32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut dpart: DisjointSlice<f32>,
        mut ipart: DisjointSlice<f32>,
    ) {
        static mut IP: SharedArray<f32, { DOWN_WARPS * MAX_COLS }> = SharedArray::UNINIT;
        next_may_start();
        still_written(xn);
        let b = thread::blockIdx_x() as usize;
        let (r, cols) = (rank as usize, m as usize);
        let blocks = r / DOWN_ROWS * STREAMS;
        if b >= blocks {
            if inject == 1 && b - blocks < DOWN_INJ_BLOCKS {
                // SAFETY: the launch contract holds with inject 1, every thread of the block is here, and IP is this
                // block's private DOWN_WARPS * MAX_COLS allocation.
                unsafe {
                    let ip = SharedArray::as_raw_mut_ptr(&raw mut IP);
                    let at = (hidden as usize, cols, b - blocks);
                    down_inject_held::<INJ_WARPS, INJ_CHUNKS>(inj, xn, at, fault, &mut ipart, ip);
                }
            }
            return; // block-uniform
        }
        let at = (b / STREAMS * DOWN_ROWS, b % STREAMS);
        // SAFETY: the rows lie below rank, a multiple of 8, and the launch contract holds with `hidden` the arm's; every
        // thread takes the same arm.
        unsafe {
            match hidden {
                2560 => down_held::<STEPS>(w, xn, (r, cols), at, fault, &mut dpart),
                2048 => down_held::<STEPS_2048>(w, xn, (r, cols), at, fault, &mut dpart),
                _ => fault.raise(SITE),
            }
        }
    }

    /// `hc_ahead_up_mix_bf16_4` in its values, at 1 to 8 columns ([`up_held`]).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            inject <= 1,
            rank <= 320,
            2 * w.len() >= 4 * rank * hidden,
            sums.len() >= m * 4 * rank,
            ipart.len() >= m * 16,
            xn.len() >= m * 4 * hidden,
            lo.len() >= m * rank,
            wgt.len() >= m * 4,
            mixed.len() >= m * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_held_up_mix_bf16_4(
        w: &[u32],
        sums: &[f32],
        ipart: &[f32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut lo: DisjointSlice<f32>,
        mut wgt: DisjointSlice<f32>,
        mut mixed: DisjointSlice<f32>,
    ) {
        static mut LO: SharedArray<f32, { MAX_COLS * RANK }, 16> = SharedArray::UNINIT;
        // SAFETY: LO owns MAX_COLS * RANK values in this block.
        let lo_s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LO) };
        next_may_start();
        still_written(sums);
        still_written(ipart);
        still_written(xn);
        let (ins, geo) = ((sums, ipart, xn), (hidden, m, inject));
        let outs = (&mut lo, &mut wgt, &mut mixed);
        // SAFETY: the launch contract holds and `rank` is the arm's R; every thread takes the same arm.
        unsafe {
            match rank {
                320 => up_held::<RANK>(w, ins, geo, fault, outs, lo_s),
                256 => up_held::<RANK_256>(w, ins, geo, fault, outs, lo_s),
                _ => fault.raise(SITE),
            }
        }
    }
}

/// The loaded module.
pub struct HeldKernels {
    module: held_kernels::LoadedModule,
}

/// A mix behind its norm, as [`HcGatedKernels`]' launcher of the launches ahead of their waits checked it: the two
/// matrices' words, the inject's rows or a slice no launch writes, and the launch's numbers.
pub(super) struct HeldArgs<'a> {
    pub(super) down: &'a DeviceBuffer<u32>,
    pub(super) up: &'a DeviceBuffer<u32>,
    pub(super) inj: &'a DeviceBuffer<f32>,
    pub(super) inject: u32,
    pub(super) m: u32,
    pub(super) fault: FaultSink,
    pub(super) scratch: &'a mut HcScratch,
    pub(super) mixed: &'a mut DeviceBuffer<f32>,
}

impl HeldKernels {
    /// Load the device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<HeldKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the launcher checks its
        // launch contracts.
        let module = unsafe { crate::shared_module!(held_kernels, ctx)? };
        Ok(HeldKernels { module })
    }

    /// The down and the up of a mix whose norm is enqueued.
    pub(super) fn enqueue_products(
        &self,
        what: &'static str,
        stream: &CudaStream,
        a: HeldArgs<'_>,
    ) -> Result<(), GpuError> {
        let (s, k) = (a.scratch, &self.module);
        let geo = s.geo;
        check_alignment::<F32x2, _>(what, "the normed streams", &s.xn)?;
        let hidden = launch_u32(what, "hidden", geo.d())?;
        let rank = launch_u32(what, "rank", geo.r())?;
        let inj_blocks = if a.inject == 1 { DOWN_INJ_BLOCKS } else { 0 };
        let grid = geo.r() / DOWN_ROWS * STREAMS + inj_blocks;
        let grid = launch_u32(what, "down grid", grid)?;
        let cfg = LaunchConfig1D::new(grid, HELD_DOWN_THREADS as u32, 0);
        let prep = k.prepare_hc_held_down_bf16_4(cfg)?;
        k.hc_held_down_bf16_4(
            stream,
            &prep,
            a.down,
            a.inj,
            &s.xn,
            rank,
            hidden,
            a.m,
            a.inject,
            a.fault,
            &mut s.dpart,
            &mut s.ipart,
        )?;
        let grid = launch_u32(what, "up grid", geo.d() / UP_HIDDEN)?;
        let cfg = LaunchConfig1D::new(grid, HELD_UP_THREADS as u32, 0);
        let prep = k.prepare_hc_held_up_mix_bf16_4(cfg)?;
        k.hc_held_up_mix_bf16_4(
            stream, &prep, a.up, &s.dpart, &s.ipart, &s.xn, rank, hidden, a.m, a.inject, a.fault,
            &mut s.lo, &mut s.wgt, a.mixed,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::overlap::tests::{behind_a_slow_launch, bits};
    use std::cell::RefCell;

    /// Word `i` of the noise of `seed`.
    fn noise(i: usize, seed: u32) -> u32 {
        let h = (i as u32 ^ seed.wrapping_mul(0x27d4_eb2f)).wrapping_mul(0x9e37_79b9);
        (h ^ h >> 15).wrapping_mul(0x85eb_ca6b) ^ h >> 13
    }

    /// `n` values of both signs, `scale` at most in magnitude.
    fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((noise(i, seed) >> 8) as f32 * 2.0f32.powi(-23) - 1.0) * scale)
            .collect()
    }

    /// `n` words of two BF16 values of both signs over five binades from `2^(e - 127)`: a sum taken in another order
    /// rounds to other bits.
    fn words(n: usize, seed: u32, e: u32) -> Vec<u32> {
        let half = |v: u32| (v & 1) << 15 | (e + (v >> 1) % 5) << 7 | v >> 8 & 0x7f;
        (0..n)
            .map(|i| half(noise(i, seed)) | half(noise(i, seed ^ 0x55)) << 16)
            .collect()
    }

    /// What one mix left: every output of it, a NaN as one pattern, and its fault's code.
    fn left(
        gpu: &Gpu,
        k: &HcGatedKernels,
        (geo, m): (Geometry, usize),
        form: MixForm,
        start: &[f32],
        (w, y): (SiteWeights<'_>, &DeviceBuffer<f32>),
    ) -> (Vec<u32>, Option<u32>) {
        let stream = gpu.stream();
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v).expect("an upload");
        let mut res = up(start);
        let mut scratch = HcScratch::new(stream, geo).expect("a scratch");
        let z = geo.sizes(m);
        // The combine's gates, a column's four adding to one.
        let gates: Vec<f32> = (0..scratch.wgt.len())
            .map(|i| 0.1 * (1 + i % 4) as f32)
            .collect();
        scratch.wgt = up(&gates);
        let mut mixed = up(&vec![7.0; z.mixed]);
        let a = MixArgs {
            res: &mut res,
            before: Before::Combine { y },
            w,
            eps: 1e-6,
            m,
            fault: gpu.unlabelled_sink(),
            scratch: &mut scratch,
            mixed: &mut mixed,
        };
        k.enqueue_mix_in(stream, form, a).expect("the mix");
        stream.synchronize().expect("its end");
        let fault = gpu.take_fault().expect("the fault word").map(|f| f.code);
        let s = &scratch;
        let outputs = [
            (&res, z.xn),
            (&s.xn, z.xn),
            (&s.dpart, z.down_part),
            (&s.ipart, z.inject_part),
            (&s.lo, z.lo),
            (&s.wgt, z.wgt),
            (&mixed, z.mixed),
        ];
        let mut all = Vec::new();
        for (b, n) in outputs {
            let v = b.to_host_vec(stream).expect("a readback");
            all.extend((v[..n].iter()).map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() }));
        }
        (all, fault)
    }

    /// The mix whose matrices wait in registers is the mix behind its norm bit for bit, and the one ahead of it: the
    /// streams, the normed streams, the partials of the down and of the inject, the bottleneck, the weights and the mixed
    /// values, at both ranks over both widths and at 1 to 8 columns, over noise and over operands at the edges of the
    /// format: zeros of both signs, subnormals, a product that overflows, and a stream value that is not a number, each
    /// with the fault it raises. Mutants: [`half_sum`] keeping the other parity in its upper half; an odd last column
    /// walked as the one before it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_held_mix_is_the_mix() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = HcGatedKernels::load(gpu.context()).expect("the mix's kernels");
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v).expect("an upload");
        for (rank, hidden) in [(320usize, 2560usize), (256, 2048), (320, 2048), (256, 2560)] {
            let geo = Geometry::new(4, rank as u32, hidden as u32).expect("a geometry");
            let wide = STREAMS * hidden;
            let gains: Vec<f32> = values(wide, 3, 0.1).iter().map(|v| 1.0 + v).collect();
            let gamma = up(&gains);
            let inj = values(STREAMS * wide, 13, 0.02);
            let inj = DeviceTensor::upload(stream, &inj, STREAMS, wide).expect("the inject rows");
            let y = up(&values(MAX_COLS * hidden, 19, 1.0));
            let start = values(MAX_COLS * wide, 23, 1.0);
            let matrices = |edge: &str| {
                let mut down = words(rank * wide / 2, 5, 119);
                let mut lift = words(wide * rank / 2, 9, 121);
                match edge {
                    "zeros and subnormals" => {
                        for (i, w) in down.iter_mut().chain(&mut lift).enumerate() {
                            match noise(i, 31) % 5 {
                                0 => *w = 0x8000_0000,
                                1 => *w = 0x0001_807f,
                                _ => {}
                            }
                        }
                    }
                    // Row 9 of the down, in its second stream: the largest finite BF16 value over and over.
                    "an overflow" => {
                        let at = (9 * STREAMS + 1) * hidden / 2;
                        down[at..at + hidden / 2].fill(0x7f7f_7f7f);
                    }
                    _ => {}
                }
                (
                    DeviceTensor::upload(stream, &down, rank, wide / 2).expect("the down"),
                    DeviceTensor::upload(stream, &lift, wide, rank / 2).expect("the up"),
                )
            };
            for edge in ["noise", "zeros and subnormals", "an overflow", "a NaN"] {
                let (down, lift) = matrices(edge);
                let raises = ["an overflow", "a NaN"].contains(&edge);
                for m in 1..=MAX_COLS {
                    let mut from = start[..m * wide].to_vec();
                    if edge == "a NaN" {
                        from[(m - 1) * wide + 2 * hidden + 77] = f32::NAN;
                    }
                    if edge == "an overflow" {
                        // Values of one sign under the row of one sign.
                        for v in &mut from {
                            *v = v.abs() + 1.0;
                        }
                    }
                    for inject in [true, false] {
                        let case = format!("{rank}x{hidden} {edge} m={m} inject={inject}");
                        let w = || SiteWeights {
                            gamma: &gamma,
                            down: HcMatrix::Bf16(&down),
                            up: HcMatrix::Bf16(&lift),
                            inject: inject.then_some(&inj),
                        };
                        let run = |form| left(&gpu, &k, (geo, m), form, &from, (w(), &y));
                        let want = run(MixForm::Behind);
                        assert_eq!(want.1.is_some(), raises, "{case}: {:?}", want.1);
                        for form in [MixForm::Ahead, MixForm::Held] {
                            let got = run(form);
                            assert_eq!(got.1, want.1, "{case} {form:?}: the fault");
                            let part = got.0.iter().zip(&want.0).position(|(a, b)| a != b);
                            assert_eq!(part, None, "{case} {form:?}: the first output that parts");
                        }
                    }
                }
            }
        }
    }

    /// A width or a rank an entry has no arm for raises the mix's fault, and one it has raises none. Mutant: the last arm
    /// of either entry left empty.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_shape_without_an_arm_raises_the_fault() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = HeldKernels::load(gpu.context())
            .expect("the kernels")
            .module;
        let (most, m, sink) = (2560usize, 2usize, gpu.unlabelled_sink());
        let w = words(STREAMS * RANK * most / 2, 5, 119);
        let w = DeviceBuffer::from_host(stream, &w).expect("the words");
        let floats = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n).expect("a buffer of floats");
        let x = floats(m * STREAMS * most);
        let (mut sums, mut part) = (floats(m * STREAMS * RANK), floats(m * 16));
        let (mut lo, mut wgt) = (floats(m * RANK), floats(m * STREAMS));
        let mut mixed = floats(m * most);
        let raised = Some(SITE as u32);
        let ended = |what: String, want: Option<u32>| {
            stream.synchronize().expect("its end");
            let got = gpu.take_fault().expect("the fault word").map(|f| f.code);
            assert_eq!(got, want, "{what}");
        };
        for (hidden, want) in [(2560usize, None), (1024, raised), (2048, None)] {
            let grid = (RANK / DOWN_ROWS * STREAMS) as u32;
            let cfg = LaunchConfig1D::new(grid, HELD_DOWN_THREADS as u32, 0);
            let prep = k.prepare_hc_held_down_bf16_4(cfg).expect("the down");
            let (r, h, mu) = (RANK as u32, hidden as u32, m as u32);
            let (sums, part) = (&mut sums, &mut part);
            k.hc_held_down_bf16_4(stream, &prep, &w, &x, &x, r, h, mu, 0, sink, sums, part)
                .expect("its launch");
            ended(format!("hidden {hidden}"), want);
        }
        for (rank, want) in [(RANK, None), (192, raised), (RANK_256, None)] {
            let cfg = LaunchConfig1D::new((most / UP_HIDDEN) as u32, HELD_UP_THREADS as u32, 0);
            let prep = k.prepare_hc_held_up_mix_bf16_4(cfg).expect("the up");
            let (r, h, mu) = (rank as u32, most as u32, m as u32);
            let (lo, wgt, mixed) = (&mut lo, &mut wgt, &mut mixed);
            k.hc_held_up_mix_bf16_4(
                stream, &prep, &w, &x, &x, &x, r, h, mu, 0, sink, lo, wgt, mixed,
            )
            .expect("its launch");
            ended(format!("rank {rank}"), want);
        }
    }

    /// Each of the two launches behind a slow launch whose values are what it reads of the launches before it
    /// ([`behind_a_slow_launch`]): the down's streams with the inject, the up's sums, inject partials and streams.
    /// Mutants: the wait moved behind the touches of the streams in [`down_held`], behind the reads of the sums in
    /// [`up_held`].
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_each_held_launch_waits_for_the_launch_before_it() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = HeldKernels::load(gpu.context())
            .expect("the kernels")
            .module;
        let sink = gpu.unlabelled_sink();
        let floats = |n: usize| {
            RefCell::new(DeviceBuffer::<f32>::zeroed(stream, n).expect("a buffer of floats"))
        };
        let all = |of: &[&RefCell<DeviceBuffer<f32>>]| -> Vec<u32> {
            of.iter().flat_map(|b| bits(stream, &b.borrow())).collect()
        };
        // The slow launch hands on 32,768 values: four columns of streams of 2,048, or eight of 1,024.
        for (hidden, m) in [(2048usize, 4usize), (1024, 8)] {
            let (r, h, mu) = (RANK as u32, hidden as u32, m as u32);
            let w = words(STREAMS * RANK * hidden / 2, 5, 116);
            let w = DeviceBuffer::from_host(stream, &w).expect("the words");
            if hidden == 2048 {
                let inj = values(STREAMS * STREAMS * hidden, 13, 2.0f32.powi(-9));
                let inj = DeviceBuffer::from_host(stream, &inj).expect("the inject's rows");
                let (sums, part) = (floats(m * STREAMS * RANK), floats(m * 16));
                behind_a_slow_launch(
                    &gpu,
                    "hc_held_down_bf16_4",
                    &|s, x| {
                        let grid = (RANK / DOWN_ROWS * STREAMS + DOWN_INJ_BLOCKS) as u32;
                        let cfg = LaunchConfig1D::new(grid, HELD_DOWN_THREADS as u32, 0);
                        let prep = k.prepare_hc_held_down_bf16_4(cfg)?;
                        let (sums, part) = (&mut *sums.borrow_mut(), &mut *part.borrow_mut());
                        k.hc_held_down_bf16_4(
                            s, &prep, &w, &inj, x, r, h, mu, 1, sink, sums, part,
                        )?;
                        Ok(())
                    },
                    &|| all(&[&sums, &part]),
                );
            }
            let (lo, wgt, mixed) = (floats(m * RANK), floats(m * STREAMS), floats(m * hidden));
            behind_a_slow_launch(
                &gpu,
                &format!("hc_held_up_mix_bf16_4 hidden={hidden} m={m}"),
                &|s, x| {
                    let grid = (hidden / UP_HIDDEN) as u32;
                    let cfg = LaunchConfig1D::new(grid, HELD_UP_THREADS as u32, 0);
                    let prep = k.prepare_hc_held_up_mix_bf16_4(cfg)?;
                    let (lo, wgt) = (&mut *lo.borrow_mut(), &mut *wgt.borrow_mut());
                    let mixed = &mut *mixed.borrow_mut();
                    k.hc_held_up_mix_bf16_4(
                        s, &prep, &w, x, x, x, r, h, mu, 1, sink, lo, wgt, mixed,
                    )?;
                    Ok(())
                },
                &|| all(&[&lo, &wgt, &mixed]),
            );
        }
    }
}
