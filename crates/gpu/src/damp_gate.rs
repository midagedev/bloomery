//! The damp gate at the edges of a looped region (GLM-5.4's `loop_region_gate`): a walk of the
//! region commits a share `beta` of what it changed, one scalar a row, read off the rows that
//! **entered** the walk:
//!
//! ```text
//! enter:  x = h;  beta = sigmoid(w · rms_norm(x) + b)
//! exit:   h = x + beta · (h − x)
//! ```
//!
//! - `damp_enter` — a block of [`RMS_THREADS`] threads a row, before the walk's first layer: it keeps
//!   the row and writes its `beta`. The norm has no weight and divides by the root of the mean
//!   square plus [`EPS`].
//! - `damp_exit` — one thread a value, after the walk's last layer, in place on the stream.
//!
//! A step, a verify's rows and a prompt unit launch the same two entries over their `m` rows. The
//! walks of a region follow one another, so one pair of kept rows and betas serves them all.
//!
//! Numeric contract: the norm's scale is the shared norm's, bit for bit
//! ([`rms_partial_sq`], [`rms_warp_tree`], [`rms_scale_checked`]); the dot `Σ w·x` is summed in
//! the same per-thread and tree order, one fused multiply-add a value, and the logit is
//! `fma(scale, Σ w·x, b)`. The exit rounds `h − x` on its own and the product and the sum
//! together. A row whose norm or logit is not finite raises [`FaultSite::F32Product`]; its `beta`
//! is NaN, and so is every value it commits.

use crate::elem::{
    RMS_THREADS, RMS_THREADS_U32, RMS_WARPS, rms_partial_sq, rms_scale_checked, rms_warp_tree,
};
use crate::fault::{FaultSink, FaultSite};
use crate::route_core::{Sigmoid, router_score};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, fma_rn_f32};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// The norm's epsilon, f32's own machine epsilon.
pub const EPS: f32 = f32::EPSILON;

/// Strides of a row a thread of `damp_enter` loads before it folds the first of them.
const BATCH: usize = 8;

/// Threads a block of `damp_exit` takes; the entry's `launch_bounds` spells the same count.
const EXIT_THREADS: u32 = 256;

#[cuda_module]
mod damp_kernels {
    use super::*;

    /// Row `t = blockIdx.x` of `h` kept in `x`, and its `beta[t]` (the module doc). `h` is only
    /// read.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (h.len() >= n * m, w.len() >= n, x.len() >= n * m, beta.len() >= m, n >= 1)
    )]
    pub fn damp_enter(
        h: &[f32],
        w: &[f32],
        b: f32,
        n: u32,
        m: u32,
        fault: FaultSink,
        mut x: DisjointSlice<f32>,
        mut beta: DisjointSlice<f32>,
    ) {
        // A warp's sum of squares at its index, its dot RMS_WARPS after it.
        static mut WSUM: SharedArray<f32, { 2 * RMS_WARPS }> = SharedArray::UNINIT;

        let t = thread::blockIdx_x() as usize;
        if t >= m as usize {
            return; // block-uniform
        }
        let tid = thread::threadIdx_x() as usize;
        let len = n as usize;
        let base = t * len;
        // SAFETY: base + len = (t + 1)·n <= m·n <= h.len() (the guard above and the launch
        // contract), and tid < RMS_THREADS, the contract's block width.
        let sq = warp::reduce_sum_f32(unsafe { rms_partial_sq(h, base, len, tid) });
        let mut acc = 0.0f32;
        let mut at = tid;
        while at < len {
            let (mut v, mut g) = ([0.0f32; BATCH], [0.0f32; BATCH]);
            let mut j = 0usize;
            while j < BATCH {
                thread::__unroll_config::<0>();
                let i = at + j * RMS_THREADS;
                if i < len {
                    // SAFETY: i < n <= w.len(), and base + i < m·n <= h.len() (launch contract).
                    unsafe {
                        v[j] = *h.get_unchecked(base + i);
                        g[j] = *w.get_unchecked(i);
                    }
                }
                j += 1;
            }
            let mut j = 0usize;
            while j < BATCH {
                thread::__unroll_config::<0>();
                let i = at + j * RMS_THREADS;
                if i < len {
                    acc = fma_rn_f32(g[j], v[j], acc);
                    // SAFETY: base + i < m·n <= x.len() (launch contract); this thread alone
                    // writes the value.
                    unsafe { *x.get_unchecked_mut(base + i) = v[j] };
                }
                j += 1;
            }
            at += BATCH * RMS_THREADS;
        }
        let dot = warp::reduce_sum_f32(acc);

        // SAFETY: WSUM is this block's own shared allocation; every access below is under its
        // length and ordered by `sync_threads`.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < RMS_WARPS, so both slots are inside WSUM; one lane a warp
            // writes them.
            unsafe {
                *ws.add(tid / 32) = sq;
                *ws.add(RMS_WARPS + tid / 32) = dot;
            }
        }
        thread::sync_threads();
        if tid != 0 {
            return;
        }
        let tree = |from: usize| {
            // SAFETY: from is 0 or RMS_WARPS, so the eight slots are inside WSUM, all written
            // before the barrier.
            rms_warp_tree(unsafe {
                [
                    *ws.add(from),
                    *ws.add(from + 1),
                    *ws.add(from + 2),
                    *ws.add(from + 3),
                    *ws.add(from + 4),
                    *ws.add(from + 5),
                    *ws.add(from + 6),
                    *ws.add(from + 7),
                ]
            })
        };
        // A row with no norm behind it raises there and scales by NaN.
        let scale = rms_scale_checked(tree(0), n, EPS, fault, true);
        let z = fma_rn_f32(scale, tree(RMS_WARPS), b);
        if !z.is_finite() {
            fault.raise(FaultSite::F32Product);
        }
        // SAFETY: t < m <= beta.len() (launch contract); thread 0 alone writes the row's scalar.
        // A logit that is not finite scores NaN.
        unsafe { *beta.get_unchecked_mut(t) = router_score::<Sigmoid>(z) };
    }

    /// `h[i] = fma(beta[i / n], h[i] − x[i], x[i])` over the `m · n` values, one thread a value.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= n * m, beta.len() >= m, h.len() >= n * m, n >= 1)
    )]
    pub fn damp_exit(x: &[f32], beta: &[f32], n: u32, m: u32, mut h: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= n as usize * m as usize {
            return;
        }
        // The launcher holds n·m to a u32, so the row's division is a 32-bit one.
        let t = (i as u32 / n) as usize;
        // SAFETY: i < n·m <= x.len() and h.len(), and t < m <= beta.len() (launch contract);
        // thread i alone reads and writes h[i]. The negation is exact, so the sum is the rounded
        // difference.
        unsafe {
            let xv = *x.get_unchecked(i);
            let d = add_rn_f32(*h.get_unchecked_mut(i), -xv);
            *h.get_unchecked_mut(i) = fma_rn_f32(*beta.get_unchecked(t), d, xv);
        }
    }
}

/// What a walk's entry reads and writes ([`DampGateKernels::enqueue_enter`]).
pub struct DampEnterArgs<'a> {
    /// The stream entering the walk: `m` rows of `n`.
    pub h: &'a DeviceBuffer<f32>,
    /// The walk's gate, `n` values.
    pub w: &'a DeviceBuffer<f32>,
    /// The gate's bias, finite.
    pub b: f32,
    /// Values a row.
    pub n: usize,
    /// Rows.
    pub m: usize,
    /// Where a row whose gate is not finite raises.
    pub fault: FaultSink,
    /// The kept rows, `m · n`.
    pub x: &'a mut DeviceBuffer<f32>,
    /// The rows' betas, `m`.
    pub beta: &'a mut DeviceBuffer<f32>,
}

/// What a walk's exit reads ([`DampGateKernels::enqueue_exit`]): the entry's `x` and `beta`.
pub struct DampExitArgs<'a> {
    /// The rows the entry kept.
    pub x: &'a DeviceBuffer<f32>,
    /// The betas the entry wrote.
    pub beta: &'a DeviceBuffer<f32>,
    /// Values a row.
    pub n: usize,
    /// Rows.
    pub m: usize,
}

/// The loaded module. Owns no stream: each launch takes the engine stream.
pub struct DampGateKernels {
    module: damp_kernels::LoadedModule,
}

impl DampGateKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<DampGateKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launchers check the launch contracts.
        let module = unsafe { crate::shared_module!(damp_kernels, ctx)? };
        Ok(DampGateKernels { module })
    }

    /// Enqueue a walk's entry (the module doc), before anything writes the stream: one block a
    /// row. Refused by name, nothing enqueued: no row or no width, a bias that is not finite, a
    /// short buffer. Asynchronous, allocation-free, capturable.
    pub fn enqueue_enter(&self, stream: &CudaStream, a: DampEnterArgs<'_>) -> Result<(), GpuError> {
        const WHAT: &str = "damp_gate::enqueue_enter";
        let len = values(WHAT, a.n, a.m)? as usize;
        if !a.b.is_finite() {
            return Err(GpuError::shape(WHAT, format!("a bias of {}", a.b)));
        }
        crate::short(
            WHAT,
            &[
                ("h", a.h.len(), len),
                ("w", a.w.len(), a.n),
                ("x", a.x.len(), len),
                ("beta", a.beta.len(), a.m),
            ],
        )?;
        let (n, m) = (launch_u32(WHAT, "n", a.n)?, launch_u32(WHAT, "m", a.m)?);
        let prep = self
            .module
            .prepare_damp_enter(LaunchConfig1D::new(m, RMS_THREADS_U32, 0))?;
        self.module
            .damp_enter(stream, &prep, a.h, a.w, a.b, n, m, a.fault, a.x, a.beta)?;
        Ok(())
    }

    /// Enqueue a walk's exit over `h`, in place (the module doc): `ceil(m · n / 256)` blocks.
    /// Refused by name, nothing enqueued: no row or no width, a short buffer. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_exit(
        &self,
        stream: &CudaStream,
        a: DampExitArgs<'_>,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "damp_gate::enqueue_exit";
        let cells = values(WHAT, a.n, a.m)?;
        let len = cells as usize;
        crate::short(
            WHAT,
            &[
                ("x", a.x.len(), len),
                ("beta", a.beta.len(), a.m),
                ("h", h.len(), len),
            ],
        )?;
        let (n, m) = (launch_u32(WHAT, "n", a.n)?, launch_u32(WHAT, "m", a.m)?);
        let prep = self.module.prepare_damp_exit(LaunchConfig1D::new(
            cells.div_ceil(EXIT_THREADS),
            EXIT_THREADS,
            0,
        ))?;
        self.module.damp_exit(stream, &prep, a.x, a.beta, n, m, h)?;
        Ok(())
    }
}

/// The values of `m` rows of `n`, at least one and within a launch's u32.
fn values(what: &'static str, n: usize, m: usize) -> Result<u32, GpuError> {
    match n.checked_mul(m) {
        None | Some(0) => Err(GpuError::shape(what, format!("{m} rows of {n} values"))),
        Some(len) => launch_u32(what, "values", len),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_gguf::Rng;
    use crate::{Fault, Gpu, LAYER_NONE};

    /// GLM-5.4's hidden width.
    const N: usize = 6144;

    /// `m` rows whose sizes differ by orders: the smallest row's mean square (3e-9) is under
    /// [`EPS`], so the epsilon sets its norm, and every seventh row is zero.
    fn rows(m: usize, rng: &mut Rng) -> Vec<f32> {
        let mut out = Vec::with_capacity(m * N);
        for t in 0..m {
            let size = if t % 7 == 6 {
                0.0
            } else {
                [1.0, 1e-4, 300.0][t % 3]
            };
            out.extend((0..N).map(|_| rng.uni(-1.0, 1.0) * size));
        }
        out
    }

    /// A row's beta in f64: the module doc's rule, written out with f32's machine epsilon, 2⁻²³.
    fn beta_of(x: &[f32], w: &[f32], b: f32) -> f64 {
        let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
        let dot: f64 = x
            .iter()
            .zip(w)
            .map(|(&v, &g)| f64::from(v) * f64::from(g))
            .sum();
        let z = dot / (mean + 2f64.powi(-23)).sqrt() + f64::from(b);
        1.0 / (1.0 + (-z).exp())
    }

    /// The gate's weight: logits of a few units either way.
    fn weight(rng: &mut Rng) -> Vec<f32> {
        (0..N).map(|_| rng.uni(-0.05, 0.05)).collect()
    }

    /// The two entries around a walk that replaces the stream: `x` is the entering rows bit for
    /// bit, each beta is the f64 rule over the **entering** row, and the stream ends as
    /// `x + beta (h − x)`, at one row, at three and past a 4,096-row prompt unit. Mutants: the betas
    /// recomputed from the stream at the exit, the epsilon left out, `h − x` turned round.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_damp_gate_commits_a_share_of_the_walk_read_off_the_rows_that_entered_it() {
        const B: f32 = -0.375;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = DampGateKernels::load(gpu.context()).expect("the kernels");
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let w = weight(&mut rng);
        let wd = DeviceBuffer::from_host(stream, &w).expect("w");
        for m in [1usize, 3, 4_099] {
            let (entered, walked) = (rows(m, &mut rng), rows(m, &mut rng));
            let mut h = DeviceBuffer::from_host(stream, &entered).expect("h");
            let mut x = DeviceBuffer::<f32>::zeroed(stream, m * N).expect("x");
            let mut beta = DeviceBuffer::<f32>::zeroed(stream, m).expect("beta");
            gpu.clear_fault().expect("a clean word");
            k.enqueue_enter(
                stream,
                DampEnterArgs {
                    h: &h,
                    w: &wd,
                    b: B,
                    n: N,
                    m,
                    fault: gpu.unlabelled_sink(),
                    x: &mut x,
                    beta: &mut beta,
                },
            )
            .expect("the entry");
            let left = h.to_host_vec(stream).expect("the stream");
            assert!(left == entered, "m={m}: the entry wrote the stream");
            h.copy_from_host(stream, &walked).expect("the walk");
            let a = DampExitArgs {
                x: &x,
                beta: &beta,
                n: N,
                m,
            };
            k.enqueue_exit(stream, a, &mut h).expect("the exit");
            stream.synchronize().expect("synchronized");
            assert_eq!(gpu.take_fault().expect("the word"), None, "m={m}");
            let (x, beta, h) = (
                x.to_host_vec(stream).expect("x"),
                beta.to_host_vec(stream).expect("beta"),
                h.to_host_vec(stream).expect("h"),
            );
            assert!(x == entered, "m={m}: the kept rows are the entering rows");
            let (mut worst_b, mut worst_h, mut lo, mut hi) = (0.0f64, 0.0f64, 1.0f64, 0.0f64);
            for (t, &got) in beta.iter().enumerate() {
                let row = t * N..(t + 1) * N;
                let want = beta_of(&entered[row.clone()], &w, B);
                (lo, hi) = (lo.min(want), hi.max(want));
                worst_b = worst_b.max((f64::from(got) - want).abs());
                for i in row {
                    let (xv, hv) = (f64::from(entered[i]), f64::from(walked[i]));
                    let size = xv.abs() + hv.abs() + 1e-30;
                    let err = f64::from(h[i]) - (xv + want * (hv - xv));
                    worst_h = worst_h.max(err.abs() / size);
                }
            }
            println!(
                "damp gate m={m}: betas {lo:.3}..{hi:.3}, worst |beta err| {worst_b:.2e}, worst \
                 |h err| / (|x| + |h|) {worst_h:.2e}"
            );
            assert!(
                worst_b <= 2e-6,
                "m={m}: a beta is {worst_b:.3e} off the rule"
            );
            assert!(
                worst_h <= 2e-6,
                "m={m}: a value is {worst_h:.3e} off the rule"
            );
        }
    }

    /// A captured entry, walk and exit replay the eager bits.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_captured_damp_gate_replays_the_eager_bits() {
        const M: usize = 5;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = DampGateKernels::load(gpu.context()).expect("the kernels");
        let mut rng = Rng(0x51ab_dead_beef);
        let wd = DeviceBuffer::from_host(stream, &weight(&mut rng)).expect("w");
        let entered = rows(M, &mut rng);
        let mut h = DeviceBuffer::from_host(stream, &entered).expect("h");
        let mut x = DeviceBuffer::<f32>::zeroed(stream, M * N).expect("x");
        let mut beta = DeviceBuffer::<f32>::zeroed(stream, M).expect("beta");
        let mut pass = |h: &mut DeviceBuffer<f32>| {
            k.enqueue_enter(
                stream,
                DampEnterArgs {
                    h,
                    w: &wd,
                    b: 0.25,
                    n: N,
                    m: M,
                    fault: gpu.unlabelled_sink(),
                    x: &mut x,
                    beta: &mut beta,
                },
            )?;
            gpu.elem().enqueue_scale_rows(stream, h, M * N, -1.5)?;
            let a = DampExitArgs {
                x: &x,
                beta: &beta,
                n: N,
                m: M,
            };
            k.enqueue_exit(stream, a, h)
        };
        pass(&mut h).expect("the eager pass");
        let eager = h.to_host_vec(stream).expect("the eager stream");
        assert!(eager != entered, "the walk changed the stream");
        let graph = gpu.capture(|_| pass(&mut h)).expect("the capture");
        assert_eq!(graph.node_count(), 3);
        h.copy_from_host(stream, &entered).expect("the rows again");
        graph.launch(stream).expect("a replay");
        stream.synchronize().expect("synchronized");
        assert!(h.to_host_vec(stream).expect("the stream") == eager);
    }

    /// A row with no finite gate raises and commits nothing plausible, and the rows beside it are
    /// what they are without it: a NaN, an infinity, squares past f32, and a weight whose dot
    /// alone overflows. Mutant: the raise on the logit taken out (the last case is then silent).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_gate_that_is_not_finite_raises_and_its_row_is_nan() {
        const M: usize = 3;
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = DampGateKernels::load(gpu.context()).expect("the kernels");
        let mut rng = Rng(0x7a77_0a11_d00d);
        let (w, clean) = (weight(&mut rng), rows(M, &mut rng));
        // The rows, the weight and the bias; what each row's beta must be is asked of row 1 only.
        let run = |h: &[f32], w: &[f32]| -> (Vec<f32>, Option<Fault>) {
            let mut h = DeviceBuffer::from_host(stream, h).expect("h");
            let wd = DeviceBuffer::from_host(stream, w).expect("w");
            let mut x = DeviceBuffer::<f32>::zeroed(stream, M * N).expect("x");
            let mut beta = DeviceBuffer::<f32>::zeroed(stream, M).expect("beta");
            gpu.clear_fault().expect("a clean word");
            let a = DampEnterArgs {
                h: &h,
                w: &wd,
                b: 0.0,
                n: N,
                m: M,
                fault: gpu.unlabelled_sink(),
                x: &mut x,
                beta: &mut beta,
            };
            k.enqueue_enter(stream, a).expect("the entry");
            let a = DampExitArgs {
                x: &x,
                beta: &beta,
                n: N,
                m: M,
            };
            k.enqueue_exit(stream, a, &mut h).expect("the exit");
            stream.synchronize().expect("synchronized");
            let fault = gpu.take_fault().expect("the word");
            (h.to_host_vec(stream).expect("h"), fault)
        };
        let raised = Some(FaultSite::F32Product);
        let (good, fault) = run(&clean, &w);
        assert_eq!(fault, None, "the clean rows");
        let mut heavy = w.clone();
        // The dot of row 1 alone overflows: its norm is finite, and so are the rows beside it.
        heavy[17] = 3e38;
        let mut lifted = clean.clone();
        lifted[17] = 0.0;
        lifted[2 * N + 17] = 0.0;
        lifted[N + 17] = 1e4;
        let mut cases = vec![("a dot past f32", lifted, heavy)];
        for (name, v) in [("NaN", f32::NAN), ("inf", f32::INFINITY), ("1e30", 1e30)] {
            let mut h = clean.clone();
            h[N + 4_321] = v;
            cases.push((name, h, w.clone()));
        }
        for (name, h, w) in cases {
            let (got, fault) = run(&h, &w);
            let site = fault.and_then(|f| f.site());
            println!("damp gate, {name}: {fault:?}");
            assert_eq!(site, raised, "{name}");
            assert_eq!(fault.map(|f| f.layer), Some(LAYER_NONE), "{name}");
            assert!(got[N..2 * N].iter().all(|v| v.is_nan()), "{name}: row 1");
            if name != "a dot past f32" {
                assert!(
                    got[..N] == good[..N] && got[2 * N..] == good[2 * N..],
                    "{name}"
                );
            }
        }
    }
}
