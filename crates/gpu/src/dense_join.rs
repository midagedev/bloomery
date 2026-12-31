//! The dense products that read one input row, in one launch: three Q8_0
//! weights and two BF16 weights over the same `x`, each into its own output,
//! bit for bit the launches they replace
//! ([`crate::q8f32::Q8F32Kernels::enqueue_q8_0_gemv`] and
//! `enqueue_bf16_gemv` at one column).
//!
//! The weights stay where the load put them: a block picks its rows' planes,
//! so nothing is laid out again and nothing is held twice.
//!
//! **Q8_0 rows, four a warp** ([`quad`]). The one-column gemv gives a row to
//! a warp: lane `L` takes the code words `L, L + 32, …` and folds them in
//! order, and the 32 partials meet in the butterfly. Here eight lanes take
//! that row: lane `g` of the eight folds the four walks `4g .. 4g + 4`, whose
//! words of one step are sixteen consecutive bytes, one load. The three outer
//! steps of the butterfly pair the lanes and the two inner ones pair a lane's
//! own four, so each sum meets in the order the gemv's does. A warp asks for
//! [`HOIST`] steps of four rows, 2 KB of codes, before its first product.
//!
//! **BF16 rows, one a warp**: the one-column vector walk
//! ([`bf16_vec_lane_partial_1col`]).
//!
//! **BF16 weights alone, over one to eight columns** ([`wide_rows`]): two or
//! four of them, each row the vector walk's of its columns
//! (`enqueue_bf16_gemv_mcol`), token-major. Launches one behind another on a
//! stream wait for each other though they share only their input; here they
//! are one. A warp asks for [`WIDE_HOIST`] steps of its row before the first
//! product, so it waits for DRAM once, and it asks while the launch before
//! still writes the columns (`crate::overlap`).

use crate::cores::still_written;
use crate::flash::half_bits_to_f32;
use crate::q8f32::{
    Q8_0Bytes, bf16_hi, bf16_lo, bf16_vec_lane_partial_1col, gemv_lane_sums, word_dot,
};
use crate::tensor::DeviceTensor;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Threads of a block: four warps, sixteen Q8_0 rows or four BF16 rows.
const THREADS: u32 = 128;
/// Q8_0 rows a warp takes.
const ROWS: usize = 4;
/// Steps of 128 values whose codes and scales a warp asks for at once.
const HOIST: usize = 4;
/// Values a row's step covers: 32 code words, one a walk of the gemv.
const STEP: usize = 128;
/// Values a BF16 row's step covers.
const WIDE_STEP: usize = 256;
/// Steps of a BF16 row whose words a warp of [`wide_rows`] asks for at once: a whole row of 2,048 values.
const WIDE_HOIST: usize = 8;
/// Columns a launch of [`wide_rows`] takes at most.
const COLS: usize = 8;

/// One Q8_0 weight of a launch and its output.
#[derive(Clone, Copy)]
struct Part {
    qs: *const u32,
    d: *const u16,
    rows: usize,
    y: *mut f32,
}

/// Rows `r0 .. r0 + 4` of `p` against `x`, eight lanes a row (module doc); a
/// row past the weight's last is that last row, computed and not stored.
///
/// # Safety
/// `p`'s planes hold `p.rows` rows of `k` values and `p.y` `p.rows` slots,
/// `x` `k` values, `k` a positive multiple of [`STEP`], the code plane and
/// `x` 16-byte aligned, `r0 < p.rows`; the calling warp alone writes the four
/// slots, and all its lanes are here.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn quad(p: Part, r0: usize, x: *const f32, k: usize, lane: usize) {
    let (r, g) = (lane / 8, lane % 8);
    let live = r0 + r < p.rows;
    let row = if live { r0 + r } else { p.rows - 1 };
    let steps = k / STEP;
    // SAFETY: row < p.rows and g < 8: the row's codes and scales, and step 0's
    // sixteen values of `x`.
    let (wq, wd, xs) = unsafe {
        (
            p.qs.add(row * (k / 4) + 4 * g).cast::<U32x4>(),
            p.d.add(row * (k / 32) + g / 2),
            x.add(16 * g).cast::<F32x4>(),
        )
    };
    let mut f = [0.0f32; 4];
    let mut s = 0usize;
    while s + HOIST <= steps {
        let mut q = [[0u32; 4]; HOIST];
        let mut d = [0u16; HOIST];
        for i in 0..HOIST {
            thread::__unroll_config::<0>();
            // SAFETY: s + i < steps: a step moves 32 code words, 4 scales and
            // 128 values on, all inside the row.
            unsafe {
                q[i] = (*wq.add(8 * (s + i))).to_array();
                d[i] = *wd.add(4 * (s + i));
            }
        }
        for i in 0..HOIST {
            thread::__unroll_config::<0>();
            // SAFETY: as above.
            unsafe { step(&mut f, q[i], d[i], xs.add(32 * (s + i))) };
        }
        s += HOIST;
    }
    while s < steps {
        // SAFETY: s < steps.
        unsafe {
            step(
                &mut f,
                (*wq.add(8 * s)).to_array(),
                *wd.add(4 * s),
                xs.add(32 * s),
            )
        };
        s += 1;
    }
    // The gemv's butterfly pairs walks 16, 8 and 4 apart, four, two and one
    // lanes here, then 2 and 1 apart, a lane's own.
    for b in 0..3u32 {
        thread::__unroll_config::<0>();
        let off = 4u32 >> b;
        for j in 0..4 {
            thread::__unroll_config::<0>();
            f[j] += warp::shuffle_xor_f32(f[j], off);
        }
    }
    let sum = (f[0] + f[2]) + (f[1] + f[3]);
    if g == 0 && live {
        // SAFETY: row < p.rows, and this lane alone writes it.
        unsafe { p.y.add(row).write(sum) };
    }
}

/// Four consecutive walks' words of one step, all in one half of a block of
/// 32 values: each folds its four terms.
///
/// # Safety
/// `x` points at the step's sixteen values, 16-byte aligned.
#[inline(always)]
unsafe fn step(f: &mut [f32; 4], q: [u32; 4], d: u16, x: *const F32x4) {
    let d = half_bits_to_f32(d);
    for j in 0..4 {
        thread::__unroll_config::<0>();
        // SAFETY: the caller's sixteen values.
        f[j] = word_dot::<Q8_0Bytes>(f[j], q[j], d, unsafe { *x.add(j) });
    }
}

/// One BF16 row of `k` values against `x`, a warp a row: `bf16_gemv_1col_vec`'s.
/// An `x` with no vector view (the launcher refuses one) stores NaN.
///
/// # Safety
/// `row < rows`, `w` holds `rows · k / 2` words, 16-byte aligned, `y` `rows`
/// slots and `x` `k` values, `k` a positive multiple of [`WIDE_STEP`]; the
/// calling warp alone writes the slot, and all its lanes are here.
#[inline(always)]
unsafe fn wide(w: &[u32], x: &[f32], k: u32, row: usize, lane: usize, y: &mut DisjointSlice<f32>) {
    // SAFETY: this fn's contract.
    let f = unsafe { bf16_vec_lane_partial_1col(w, x, k, row, lane) };
    let s = warp::reduce_sum_f32(f.unwrap_or(f32::NAN));
    if lane == 0 {
        // SAFETY: row < rows <= y.len(), and this lane alone writes it.
        unsafe { *y.get_unchecked_mut(row) = s };
    }
}

/// Warp `at` of the launch over the Q8_0 weights `parts` in order, four rows a
/// warp: its weight's rows, or the warps past the last weight's.
///
/// # Safety
/// Each part as [`quad`]'s, with `x`, `k` and `lane`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn coded<const P: usize>(
    parts: [Part; P],
    at: usize,
    x: *const f32,
    k: usize,
    lane: usize,
) -> Option<usize> {
    let (mut part, mut r0, mut found, mut first) = (parts[0], 0usize, false, 0usize);
    for p in 0..P {
        thread::__unroll_config::<0>();
        let warps = parts[p].rows.div_ceil(ROWS);
        if !found && at < first + warps {
            part = parts[p];
            r0 = (at - first) * ROWS;
            found = true;
        }
        first += warps;
    }
    if !found {
        return Some(at - first);
    }
    // SAFETY: r0 < part.rows, the weight's own rows.
    unsafe { quad(part, r0, x, k, lane) };
    None
}

/// One BF16 weight of a [`wide_rows`] launch and its output, column `c` of row
/// `r` at `y[c · rows + r]`.
#[derive(Clone, Copy)]
struct WidePart {
    w: *const u32,
    rows: usize,
    y: *mut f32,
}

/// The calling warp's row of the launch over the weights `parts` in order, a
/// warp a row: its `m` columns of `x`, each the vector walk's sum (module doc).
/// The warps past the last weight's rows leave. The launch before it may still
/// write `x`, which the entry handed to [`still_written`].
///
/// # Safety
/// Each part's `w` holds `rows · k / 2` words, 16-byte aligned, and its `y`
/// `rows · m` slots; `x` holds `m · k` values, 16-byte aligned, `m` in
/// `1..=COLS`, `k` a positive multiple of [`WIDE_STEP`]; every thread of a
/// block of [`THREADS`] is here, converged, and nothing else writes the
/// outputs.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn wide_rows<const P: usize>(parts: [WidePart; P], x: *const f32, (k, m): (usize, usize)) {
    crate::cores::next_may_start();
    let lane = warp::lane_id() as usize;
    let at = thread::blockIdx_x() as usize * (THREADS as usize / 32)
        + thread::threadIdx_x() as usize / 32;
    let (mut part, mut row, mut found, mut first) = (parts[0], 0usize, false, 0usize);
    for p in 0..P {
        thread::__unroll_config::<0>();
        if !found && at < first + parts[p].rows {
            part = parts[p];
            row = at - first;
            found = true;
        }
        first += parts[p].rows;
    }
    if !found {
        return;
    }
    let steps = k / WIDE_STEP;
    // SAFETY: row < part.rows: the row's words, the lane's four of step 0.
    let w = unsafe { part.w.add(row * (k / 2) + 4 * lane).cast::<U32x4>() };
    // SAFETY: 8 · lane + 8 <= WIDE_STEP <= k: the lane's eight values of step 0, column 0.
    let xs = unsafe { x.add(8 * lane).cast::<F32x4>() };
    let mut f = [0.0f32; COLS];
    let mut s = 0usize;
    while s < steps {
        let mut a = [[0u32; 4]; WIDE_HOIST];
        for i in 0..WIDE_HOIST {
            thread::__unroll_config::<0>();
            // A step past the row re-reads the group's first and multiplies nothing.
            let t = if s + i < steps { s + i } else { s };
            // SAFETY: t < steps: a step moves 128 words on, inside the row.
            a[i] = unsafe { (*w.add(32 * t)).to_array() };
        }
        if s == 0 {
            // The loads above are of weights, which no launch writes.
            crate::cores::wait_for_last();
        }
        for i in 0..WIDE_HOIST {
            thread::__unroll_config::<0>();
            if s + i < steps {
                let q = a[i];
                // SAFETY: s + i < steps: a step moves 256 values on, inside each of the m columns.
                unsafe {
                    let xs = xs.add(64 * (s + i));
                    let near = [bf16_lo(q[0]), bf16_hi(q[0]), bf16_lo(q[1]), bf16_hi(q[1])];
                    four(&mut f, near, xs, (k / 4, m));
                    let far = [bf16_lo(q[2]), bf16_hi(q[2]), bf16_lo(q[3]), bf16_hi(q[3])];
                    four(&mut f, far, xs.add(1), (k / 4, m));
                }
            }
        }
        s += WIDE_HOIST;
    }
    let sums = gemv_lane_sums(f, m as u32);
    if lane == 0 {
        for c in 0..COLS {
            thread::__unroll_config::<0>();
            if c < m {
                // SAFETY: c < m and row < part.rows, and this lane alone writes the slot.
                unsafe { part.y.add(c * part.rows + row).write(sums[c]) };
            }
        }
    }
}

/// Four values `v` of a row against the same four of each of the `m` columns,
/// folded into the columns' partials in order.
///
/// # Safety
/// `x` points at the four values of column 0, 16-byte aligned, and column `c <
/// m`'s lie `c · col` vectors on.
#[allow(
    clippy::needless_range_loop,
    reason = "device loop: the index also addresses the column, and an iterator does not unroll"
)]
#[inline(always)]
unsafe fn four(f: &mut [f32; COLS], v: [f32; 4], x: *const F32x4, (col, m): (usize, usize)) {
    for c in 0..COLS {
        thread::__unroll_config::<0>();
        if c < m {
            // SAFETY: c < m: this fn's contract.
            let x = unsafe { *x.add(c * col) }.to_array();
            let mut acc = f[c];
            acc = v[0].mul_add(x[0], acc);
            acc = v[1].mul_add(x[1], acc);
            acc = v[2].mul_add(x[2], acc);
            acc = v[3].mul_add(x[3], acc);
            f[c] = acc;
        }
    }
}

#[cuda_module]
mod dense_join_kernels {
    use super::*;

    /// Three Q8_0 weights and two BF16 ones over `x` (module doc).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: five weights, their row counts and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            4 * qs0.len() >= n0 * k,
            32 * d0.len() >= n0 * k,
            4 * qs1.len() >= n1 * k,
            32 * d1.len() >= n1 * k,
            4 * qs2.len() >= n2 * k,
            32 * d2.len() >= n2 * k,
            2 * w3.len() >= n3 * k,
            2 * w4.len() >= n4 * k,
            x.len() >= k,
            y0.len() >= n0,
            y1.len() >= n1,
            y2.len() >= n2,
            y3.len() >= n3,
            y4.len() >= n4
        )
    )]
    pub fn dense_join_3_2(
        qs0: &[u32],
        d0: &[u16],
        n0: u32,
        qs1: &[u32],
        d1: &[u16],
        n1: u32,
        qs2: &[u32],
        d2: &[u16],
        n2: u32,
        w3: &[u32],
        n3: u32,
        w4: &[u32],
        n4: u32,
        x: &[f32],
        k: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
        mut y4: DisjointSlice<f32>,
    ) {
        let lane = warp::lane_id() as usize;
        let at = thread::index_1d().get() / 32;
        let parts = [
            Part {
                qs: qs0.as_ptr(),
                d: d0.as_ptr(),
                rows: n0 as usize,
                y: y0.as_mut_ptr(),
            },
            Part {
                qs: qs1.as_ptr(),
                d: d1.as_ptr(),
                rows: n1 as usize,
                y: y1.as_mut_ptr(),
            },
            Part {
                qs: qs2.as_ptr(),
                d: d2.as_ptr(),
                rows: n2 as usize,
                y: y2.as_mut_ptr(),
            },
        ];
        // SAFETY: the contract's lengths; the launcher checked the alignments
        // and that k is a multiple of 256, and a warp's rows are its own.
        unsafe {
            if let Some(row) = coded(parts, at, x.as_ptr(), k as usize, lane) {
                let n3 = n3 as usize;
                if row < n3 {
                    wide(w3, x, k, row, lane, &mut y3);
                } else if row - n3 < n4 as usize {
                    wide(w4, x, k, row - n3, lane, &mut y4);
                }
            }
        }
    }

    /// Two BF16 weights over the `m` columns of `x` ([`wide_rows`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: two weights, their row counts and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            2 * w0.len() >= n0 * k,
            2 * w1.len() >= n1 * k,
            x.len() >= m * k,
            y0.len() >= n0 * m,
            y1.len() >= n1 * m
        )
    )]
    pub fn dense_join_wide_2(
        w0: &[u32],
        n0: u32,
        w1: &[u32],
        n1: u32,
        x: &[f32],
        k: u32,
        m: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
    ) {
        let parts = [
            WidePart {
                w: w0.as_ptr(),
                rows: n0 as usize,
                y: y0.as_mut_ptr(),
            },
            WidePart {
                w: w1.as_ptr(),
                rows: n1 as usize,
                y: y1.as_mut_ptr(),
            },
        ];
        still_written(x);
        // SAFETY: the contract's lengths; the launcher checked the alignments and that k is a positive multiple of 256.
        unsafe { wide_rows(parts, x.as_ptr(), (k as usize, m as usize)) };
    }

    /// Four BF16 weights over the `m` columns of `x` ([`wide_rows`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: four weights, their row counts and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            2 * w0.len() >= n0 * k,
            2 * w1.len() >= n1 * k,
            2 * w2.len() >= n2 * k,
            2 * w3.len() >= n3 * k,
            x.len() >= m * k,
            y0.len() >= n0 * m,
            y1.len() >= n1 * m,
            y2.len() >= n2 * m,
            y3.len() >= n3 * m
        )
    )]
    pub fn dense_join_wide_4(
        w0: &[u32],
        n0: u32,
        w1: &[u32],
        n1: u32,
        w2: &[u32],
        n2: u32,
        w3: &[u32],
        n3: u32,
        x: &[f32],
        k: u32,
        m: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
    ) {
        let parts = [
            WidePart {
                w: w0.as_ptr(),
                rows: n0 as usize,
                y: y0.as_mut_ptr(),
            },
            WidePart {
                w: w1.as_ptr(),
                rows: n1 as usize,
                y: y1.as_mut_ptr(),
            },
            WidePart {
                w: w2.as_ptr(),
                rows: n2 as usize,
                y: y2.as_mut_ptr(),
            },
            WidePart {
                w: w3.as_ptr(),
                rows: n3 as usize,
                y: y3.as_mut_ptr(),
            },
        ];
        still_written(x);
        // SAFETY: the contract's lengths; the launcher checked the alignments and that k is a positive multiple of 256.
        unsafe { wide_rows(parts, x.as_ptr(), (k as usize, m as usize)) };
    }
}

/// A Q8_0 weight in the q8f32 planes and where its product goes.
pub struct Q8Site<'a> {
    pub planes: (&'a DeviceTensor<u32>, &'a DeviceTensor<u16>),
    pub y: &'a mut DeviceBuffer<f32>,
}

/// A BF16 weight, two values a word, and where its product goes.
pub struct Bf16Site<'a> {
    pub w: &'a DeviceTensor<u32>,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct DenseJoinKernels {
    module: dense_join_kernels::LoadedModule,
}

impl DenseJoinKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<DenseJoinKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(dense_join_kernels, ctx)? };
        Ok(DenseJoinKernels { module })
    }

    /// Three Q8_0 products and two BF16 ones of `x`, one column each, in one
    /// launch, bit for bit their five (module doc). Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        [a, b, c]: [Q8Site<'_>; 3],
        [d, e]: [Bf16Site<'_>; 2],
        x: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const W: &str = "dense_join";
        let k = width(W, a.planes, x)?;
        let (n0, n1, n2) = (rows_q8(W, &a, k)?, rows_q8(W, &b, k)?, rows_q8(W, &c, k)?);
        let (n3, n4) = (rows_bf16(W, &d, (k, 1))?, rows_bf16(W, &e, (k, 1))?);
        let all = warps(n0) + warps(n1) + warps(n2) + n3 as usize + n4 as usize;
        let grid = launch_u32(W, "grid", all.div_ceil(4))?;
        let prep = self
            .module
            .prepare_dense_join_3_2(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.dense_join_3_2(
            stream,
            &prep,
            a.planes.0.buf(),
            a.planes.1.buf(),
            n0,
            b.planes.0.buf(),
            b.planes.1.buf(),
            n1,
            c.planes.0.buf(),
            c.planes.1.buf(),
            n2,
            d.w.buf(),
            n3,
            e.w.buf(),
            n4,
            x,
            k as u32,
            a.y,
            b.y,
            c.y,
            d.y,
            e.y,
        )?;
        Ok(())
    }
}

impl DenseJoinKernels {
    /// The products of two or four BF16 weights with the first `m` (1..=8)
    /// columns of `x` in one launch, token-major, bit for bit
    /// `enqueue_bf16_gemv_mcol`'s (module doc). Another count of weights or
    /// columns, weights of two widths, a width off whole steps of
    /// [`WIDE_STEP`] and an output too short are named errors. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_wide(
        &self,
        stream: &CudaStream,
        sites: &mut [Bf16Site<'_>],
        x: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        const W: &str = "dense_join_wide";
        let k = sites.first().map_or(0, |s| 2 * s.w.cols());
        if k == 0
            || !(1..=COLS).contains(&m)
            || x.len() < m * k
            || !x.cu_deviceptr().is_multiple_of(16)
        {
            return Err(GpuError::shape(
                W,
                format!(
                    "{m} columns of {k} values against {} at {:#x}: one to {COLS} columns, 16-byte aligned",
                    x.len(),
                    x.cu_deviceptr()
                ),
            ));
        }
        let (k_u32, m_u32) = (launch_u32(W, "k", k)?, launch_u32(W, "m", m)?);
        let config = |rows: &[u32]| -> Result<LaunchConfig1D, GpuError> {
            let all: usize = rows.iter().map(|&r| r as usize).sum();
            let grid = launch_u32(W, "grid", all.div_ceil(THREADS as usize / 32))?;
            Ok(LaunchConfig1D::new(grid, THREADS, 0))
        };
        match sites {
            [a, b] => {
                let n = [rows_bf16(W, a, (k, m))?, rows_bf16(W, b, (k, m))?];
                let prep = self.module.prepare_dense_join_wide_2(config(&n)?)?;
                self.module.dense_join_wide_2(
                    stream,
                    &prep,
                    a.w.buf(),
                    n[0],
                    b.w.buf(),
                    n[1],
                    x,
                    k_u32,
                    m_u32,
                    a.y,
                    b.y,
                )?;
            }
            [a, b, c, d] => {
                let n = [
                    rows_bf16(W, a, (k, m))?,
                    rows_bf16(W, b, (k, m))?,
                    rows_bf16(W, c, (k, m))?,
                    rows_bf16(W, d, (k, m))?,
                ];
                let prep = self.module.prepare_dense_join_wide_4(config(&n)?)?;
                self.module.dense_join_wide_4(
                    stream,
                    &prep,
                    a.w.buf(),
                    n[0],
                    b.w.buf(),
                    n[1],
                    c.w.buf(),
                    n[2],
                    d.w.buf(),
                    n[3],
                    x,
                    k_u32,
                    m_u32,
                    a.y,
                    b.y,
                    c.y,
                    d.y,
                )?;
            }
            _ => {
                return Err(GpuError::shape(
                    W,
                    format!("{} weights: a launch takes two or four", sites.len()),
                ));
            }
        }
        Ok(())
    }
}

/// Warps a Q8_0 weight of `rows` rows takes.
fn warps(rows: u32) -> usize {
    (rows as usize).div_ceil(ROWS)
}

/// The launch's row width, `planes`' own: a positive multiple of [`STEP`] that
/// `x`, 16-byte aligned, holds.
fn width(
    what: &'static str,
    planes: (&DeviceTensor<u32>, &DeviceTensor<u16>),
    x: &DeviceBuffer<f32>,
) -> Result<usize, GpuError> {
    let k = planes.1.cols() * 32;
    if k == 0 || !k.is_multiple_of(STEP) || x.len() < k || !x.cu_deviceptr().is_multiple_of(16) {
        return Err(GpuError::shape(
            what,
            format!(
                "rows of {k} values against {} at {:#x}: the width is a positive multiple of {STEP} and x 16-byte aligned",
                x.len(),
                x.cu_deviceptr()
            ),
        ));
    }
    launch_u32(what, "k", k)?;
    Ok(k)
}

/// A Q8_0 site's rows, its planes and output checked against the width `k`.
fn rows_q8(what: &'static str, s: &Q8Site<'_>, k: usize) -> Result<u32, GpuError> {
    let (qs, d) = s.planes;
    let n = d.rows();
    if n == 0
        || d.cols() * 32 != k
        || qs.rows() != n
        || qs.cols() * 4 != k
        || s.y.len() < n
        || !qs.buf().cu_deviceptr().is_multiple_of(16)
    {
        return Err(GpuError::shape(
            what,
            format!(
                "codes {}x{} and scales {n}x{} into {} values: every weight of the launch has rows of {k} values",
                qs.rows(),
                qs.cols(),
                d.cols(),
                s.y.len()
            ),
        ));
    }
    launch_u32(what, "rows", n)
}

/// A BF16 site's rows, as [`rows_q8`], its output holding `m` columns of
/// them; its walk takes a width in whole steps of [`WIDE_STEP`].
fn rows_bf16(
    what: &'static str,
    s: &Bf16Site<'_>,
    (k, m): (usize, usize),
) -> Result<u32, GpuError> {
    let n = s.w.rows();
    if n == 0
        || s.w.cols() * 2 != k
        || !k.is_multiple_of(WIDE_STEP)
        || s.y.len() < n * m
        || !s.w.buf().cu_deviceptr().is_multiple_of(16)
    {
        return Err(GpuError::shape(
            what,
            format!(
                "a BF16 weight of {n}x{} words by {m} columns into {} values: every weight of the launch has rows of {k} values, whole steps of {WIDE_STEP} beside a BF16 one",
                s.w.cols(),
                s.y.len()
            ),
        ));
    }
    launch_u32(what, "rows", n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlap::tests::{behind_a_slow_launch, bits};
    use crate::q8f32::{Bf16GemvMcolArgs, GemvOut};
    use crate::{Gpu, WindowMut};
    use std::cell::RefCell;

    /// What an output holds before a launch, and slots past an output's rows.
    const HELD: f32 = -7.25;
    const PAST: usize = 5;

    fn words(n: usize, seed: u32) -> Vec<u32> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(seed);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 16) as u32
            })
            .collect()
    }

    /// `n` values of both signs, magnitudes 2^-6 to 2^2.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let of = |w: u32| f32::from_bits((w & 0x807f_ffff) | (121 + (w >> 24 & 7)) << 23);
        words(n, seed).into_iter().map(of).collect()
    }

    type Q8 = (DeviceTensor<u32>, DeviceTensor<u16>);

    /// Random codes, −128 included, and scales of 2^-9 to 2^-6 with any mantissa.
    fn coded_rows(st: &CudaStream, rows: usize, k: usize, seed: u32) -> Q8 {
        let d: Vec<u16> = words(rows * k / 32, seed ^ 0x5bd1)
            .into_iter()
            .map(|w| ((6 + (w >> 20 & 3)) << 10 | w & 0x3ff) as u16)
            .collect();
        (
            DeviceTensor::upload(st, &words(rows * k / 4, seed), rows, k / 4).expect("codes"),
            DeviceTensor::upload(st, &d, rows, k / 32).expect("scales"),
        )
    }

    fn site<'a>(w: &'a Q8, y: &'a mut DeviceBuffer<f32>) -> Q8Site<'a> {
        Q8Site {
            planes: (&w.0, &w.1),
            y,
        }
    }

    fn wide_rows(st: &CudaStream, rows: usize, k: usize, seed: u32) -> DeviceTensor<u32> {
        let w: Vec<u32> = values(rows * k, seed)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].to_bits() >> 16 | p[1].to_bits() & 0xffff_0000)
            .collect();
        DeviceTensor::upload(st, &w, rows, k / 2).expect("BF16 rows")
    }

    /// Two and four BF16 weights over one to eight columns: every output is
    /// `enqueue_bf16_gemv_mcol`'s of its weight alone, bit for bit, and the
    /// slots past its columns keep what they held, at the width of the files
    /// that run it, at one step, at a whole group of steps and one more, with
    /// row counts off the block's four. Behind a slow launch the products read
    /// the columns that one writes. Refused by name: three weights, nine
    /// columns, two widths, a width off the step, a short input, one off its
    /// 16-byte alignment and a short output. Mutants: the pad's step folded in
    /// (`s + i < steps` taken off the second loop); a column's distance in
    /// steps for one in vectors; the wait behind the first products.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_joined_wide_products_are_their_gemvs() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let st = gpu.stream();
        let kn = DenseJoinKernels::load(gpu.context()).expect("the module");
        let held = |n: usize| DeviceBuffer::from_host(st, &vec![HELD; n + PAST]).expect("y");
        for (at, (k, rows)) in [
            (2048usize, [512usize, 512, 128, 511]),
            (2560, [5, 3, 128, 1]),
            (2304, [7, 1, 2, 6]),
            (256, [1, 2, 3, 1]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 1000 + 100 * at as u32;
            let w = [0, 1, 2, 3].map(|i| wide_rows(st, rows[i], k, seed + i as u32));
            for m in [1usize, 2, 3, 8] {
                let x = DeviceBuffer::from_host(st, &values(m * k, seed + 9)).expect("x");
                let mut want = rows.map(|r| held(r * m));
                for (w, y) in w.iter().zip(&mut want) {
                    let args = Bf16GemvMcolArgs {
                        w,
                        x: &x,
                        m,
                        out: GemvOut::TokenMajor,
                        y,
                    };
                    let q = gpu.q8f32();
                    q.enqueue_bf16_gemv_mcol(st, args).expect("the gemv");
                }
                for n in [2usize, 4] {
                    let mut got = rows.map(|r| held(r * m));
                    let mut sites: Vec<_> = w
                        .iter()
                        .zip(&mut got)
                        .map(|(w, y)| Bf16Site { w, y })
                        .collect();
                    let run = kn.enqueue_wide(st, &mut sites[4 - n..], &x, m);
                    run.expect("the joined launch");
                    for i in 4 - n..4 {
                        let g = got[i].to_host_vec(st).expect("y");
                        let w = want[i].to_host_vec(st).expect("y");
                        assert!(w[..rows[i] * m].iter().all(|v| *v != HELD && v.is_finite()));
                        for (r, (a, b)) in g.iter().zip(&w).enumerate() {
                            let same = a.to_bits() == b.to_bits();
                            assert!(same, "k {k}, m {m}, {n} weights, {i} at {r}: {a} for {b}");
                        }
                    }
                }
            }
        }
        let (k, m, n) = (2048usize, 3usize, 512usize);
        let w = [0, 1, 2, 3].map(|i| wide_rows(st, n, k, 77 + i));
        let y = RefCell::new([0, 1, 2, 3].map(|_| held(n * m)));
        let run = |s: &CudaStream, x: &DeviceBuffer<f32>| {
            let y = &mut *y.borrow_mut();
            let mut sites: Vec<_> = w.iter().zip(y).map(|(w, y)| Bf16Site { w, y }).collect();
            kn.enqueue_wide(s, &mut sites, x, m)
        };
        let read = || y.borrow().iter().flat_map(|y| bits(st, y)).collect();
        behind_a_slow_launch(&gpu, "dense_join_wide_4", &run, &read);

        let refused = |w: &[&DeviceTensor<u32>], x: &DeviceBuffer<f32>, m: usize, room: usize| {
            let mut y: Vec<_> = w.iter().map(|_| held(0)).collect();
            for y in &mut y {
                *y = DeviceBuffer::zeroed(st, room).expect("y");
            }
            let mut sites: Vec<_> = w
                .iter()
                .zip(&mut y)
                .map(|(w, y)| Bf16Site { w, y })
                .collect();
            kn.enqueue_wide(st, &mut sites, x, m).is_err()
        };
        let x = DeviceBuffer::from_host(st, &values(9 * k, 5)).expect("x");
        let (a, room) = (&w[0], 9 * n);
        assert!(
            !refused(&[a, a], &x, m, room),
            "the launch the rest part from"
        );
        assert!(refused(&[a, a, a], &x, m, room), "three weights");
        assert!(refused(&[a, a], &x, 9, room), "nine columns");
        assert!(refused(&[a, a], &x, 0, room), "no column");
        let other = wide_rows(st, 4, 2 * k, 6);
        assert!(refused(&[a, &other], &x, m, room), "two widths");
        let odd = wide_rows(st, 4, 640, 6);
        assert!(refused(&[&odd, &odd], &x, m, room), "a width off the step");
        assert!(refused(&[a, a], &x, m, n * m - 1), "a short output");
        let few = DeviceBuffer::from_host(st, &values(m * k - 1, 7)).expect("x");
        assert!(refused(&[a, a], &few, m, room), "a short input");
        let mut long = DeviceBuffer::from_host(st, &values(m * k + 1, 7)).expect("x");
        let off = WindowMut::of_mut(&mut long, 4, m * k).expect("a window");
        assert!(
            refused(&[a, a], &off, m, room),
            "an input off its alignment"
        );
    }

    /// Every output of the launch is the one-column gemv of its weight alone,
    /// bit for bit, and the slots past its rows keep what they held: at the
    /// widths of the files that run it, at 256 values (no whole group of
    /// steps) and at 768 (a rest after one), with row counts that leave a
    /// warp one, two and three rows. Refused by name: weights of two widths,
    /// a width off the BF16 rows' 256, a short input, a short output, an input
    /// off its 16-byte alignment. Mutants: the inner butterfly's pairs swapped
    /// (`f[0] + f[1]`); the last warp's spare rows stored.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_joined_products_are_their_gemvs() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let st = gpu.stream();
        let kn = DenseJoinKernels::load(gpu.context()).expect("the module");
        for (at, (k, n, f)) in [
            (2048usize, [2049usize, 514, 511], [128usize, 127]),
            (2560, [96, 33, 5], [16, 3]),
            (4096, [64, 18, 7], [1, 2]),
            (768, [9, 10, 11], [5, 4]),
            (256, [1, 2, 3], [1, 1]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 100 * at as u32;
            let x = DeviceBuffer::from_host(st, &values(k, seed + 1)).expect("x");
            let q: Vec<Q8> = (0..3)
                .map(|i| coded_rows(st, n[i], k, seed + 10 + i as u32))
                .collect();
            let w: Vec<_> = (0..2)
                .map(|i| wide_rows(st, f[i], k, seed + 20 + i as u32))
                .collect();
            let rows = [n[0], n[1], n[2], f[0], f[1]];
            let held = |r: usize| DeviceBuffer::from_host(st, &vec![HELD; r + PAST]).expect("y");
            let mut want = rows.map(held);
            for i in 0..3 {
                gpu.q8f32()
                    .enqueue_q8_0_gemv(st, &q[i].0, &q[i].1, &x, 1, &mut want[i])
                    .expect("the Q8_0 gemv");
            }
            for i in 0..2 {
                gpu.q8f32()
                    .enqueue_bf16_gemv(st, &w[i], &x, 1, &mut want[3 + i])
                    .expect("the BF16 gemv");
            }
            let mut got = rows.map(held);
            let run = |x: &DeviceBuffer<f32>, y: &mut [DeviceBuffer<f32>; 5], q: [&Q8; 3]| {
                let [a, b, c, d, e] = y;
                let coded = [site(q[0], a), site(q[1], b), site(q[2], c)];
                let wide = [Bf16Site { w: &w[0], y: d }, Bf16Site { w: &w[1], y: e }];
                kn.enqueue(st, coded, wide, x)
            };
            let all = [&q[0], &q[1], &q[2]];
            run(&x, &mut got, all).expect("the joined launch");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let (g, w) = (g.to_host_vec(st).expect("y"), w.to_host_vec(st).expect("y"));
                assert!(w[..rows[i]].iter().all(|v| *v != HELD && v.is_finite()));
                for (r, (a, b)) in g.iter().zip(&w).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "k {k}, weight {i}, row {r}");
                }
            }
            let other = coded_rows(st, 4, 2 * k, seed + 30);
            assert!(run(&x, &mut got, [&q[0], &other, &q[2]]).is_err(), "widths");
            let few = DeviceBuffer::from_host(st, &values(k - 1, 7)).expect("x");
            assert!(run(&few, &mut got, all).is_err(), "a short input");
            let long = DeviceBuffer::from_host(st, &values(k + 1, 7)).expect("x");
            let mut long = long;
            let odd = WindowMut::of_mut(&mut long, 4, k).expect("a window");
            assert!(run(&odd, &mut got, all).is_err(), "an odd input");
            got[1] = DeviceBuffer::from_host(st, &vec![HELD; rows[1] - 1]).expect("y");
            assert!(run(&x, &mut got, all).is_err(), "a short output");
        }
        let (k, n) = (640, 4);
        let x = DeviceBuffer::from_host(st, &values(k, 3)).expect("x");
        let (a, w) = (coded_rows(st, n, k, 4), wide_rows(st, n, k, 5));
        let mut y: Vec<_> = (0..5)
            .map(|_| DeviceBuffer::<f32>::zeroed(st, n).expect("y"))
            .collect();
        let [y0, y1, y2, y3, y4] = y.as_mut_slice() else {
            unreachable!("five outputs")
        };
        let wide = [Bf16Site { w: &w, y: y3 }, Bf16Site { w: &w, y: y4 }];
        let off = kn.enqueue(st, [site(&a, y0), site(&a, y1), site(&a, y2)], wide, &x);
        assert!(off.is_err(), "a width off the BF16 step");
    }
}
