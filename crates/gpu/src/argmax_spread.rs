//! The argmax of a head's `m` interleaved logit rows, spread over the card.
//!
//! [`crate::elem::ElemKernels::enqueue_argmax_rows_fault`] gives each row one
//! block, and a block walks its whole row in the gemvs' `y[r·m + c]` layout:
//! one SM pulls every sector of all `m` rows through its own port, so eight
//! rows of a 248,320-id vocabulary take 88 µs where the bytes are 8 MB of the
//! card's L2. Here a block takes [`IDS_PER_BLOCK`] ids of every row: its
//! warps share the sectors they read, and the blocks lie on as many SMs as the
//! vocabulary fills.
//!
//! Each warp publishes its best as one packed key ([`argmax_key`]) by a
//! device-wide atomic max on its row's word; each block then draws a ticket,
//! and the block that draws the last writes the rows' ids and the fault into
//! the readback — `argmax_rows_fault`'s layout, `out[c]` row c's id, `out[m]`
//! the first-layer word, `out[m + 1]` its layer's site mask — and puts the
//! words back to zero for the next launch or graph replay.
//!
//! The ids are `argmax_rows_fault`'s whatever order the warps publish in:
//! [`argmax_take`] is a total order on (value, index) over the values that are
//! not NaN, a NaN is never taken, every walk starts from `(−inf, 0)`, and the
//! packed key's integer order is that order.

use crate::GpuError;
use crate::arch::qwen3moe::head_argmax::argmax_key;
use crate::elem::argmax_take;
use crate::fault::{FaultSink, FaultSite};
use crate::launch_u32;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU64};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Threads a block.
const THREADS: u32 = 1024;
/// Warps a block: the most rows a launch takes, one warp each at least.
const WARPS: u32 = THREADS / 32;
/// The ids of every row a block walks, unless the vocabulary would then need
/// more than [`MOST_BLOCKS`].
const IDS_PER_BLOCK: usize = 2048;
/// Blocks a launch has at most: under one an SM on a full-size card.
const MOST_BLOCKS: usize = 128;

/// The blocks a launch over `n` ids has.
fn blocks_of(n: usize) -> usize {
    n.div_ceil(IDS_PER_BLOCK).min(MOST_BLOCKS)
}

#[cuda_module]
mod argmax_spread_kernels {
    use super::*;

    /// The argmax of each of `m` interleaved rows of `n` values into `out[c]`
    /// (ties to the lower index) with the fault behind them (module doc).
    /// `keys[c]` is row c's key and `keys[m]` the ticket count: zero before
    /// the launch, zero after it.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= n * m, out.len() >= m + 2, keys.len() >= m + 1)
    )]
    pub fn argmax_spread_fault(
        x: &[f32],
        n: u32,
        m: u32,
        fault: FaultSink,
        mut out: DisjointSlice<u32>,
        mut keys: DisjointSlice<u64>,
    ) {
        // SAFETY: this kernel's launch contract is the walk's.
        unsafe { spread::<false>(x, n, m, fault, &mut out, &mut keys) }
    }

    /// [`argmax_spread_fault`] for a head whose logits no quantizer checked
    /// before them (a projection over f32 rows): a warp that read a value
    /// that is not finite raises [`FaultSite::Logit`] before its block's
    /// ticket, so the word the last block copies has every raise in it. A NaN
    /// never wins the walk: without the raise a row of NaNs answers index 0.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (x.len() >= n * m, out.len() >= m + 2, keys.len() >= m + 1)
    )]
    pub fn argmax_spread_finite_fault(
        x: &[f32],
        n: u32,
        m: u32,
        fault: FaultSink,
        mut out: DisjointSlice<u32>,
        mut keys: DisjointSlice<u64>,
    ) {
        // SAFETY: this kernel's launch contract is the walk's.
        unsafe { spread::<true>(x, n, m, fault, &mut out, &mut keys) }
    }

    /// Both entries' body. Warp `w` takes row `w % m` and, of its block's ids,
    /// the 32-id runs `w / m` of every `parts`, the warps on that row.
    ///
    /// # Safety
    ///
    /// `n · m <= x.len()`, `1 <= m <= WARPS`, `out` holds `m + 2` words and
    /// `keys` `m + 1`, which only this launch touches while it runs.
    #[inline(always)]
    unsafe fn spread<const CHECK: bool>(
        x: &[f32],
        n: u32,
        m: u32,
        fault: FaultSink,
        out: &mut DisjointSlice<u32>,
        keys: &mut DisjointSlice<u64>,
    ) {
        let tid = thread::threadIdx_x();
        let lane = warp::lane_id();
        let w = tid / 32;
        let c = w % m;
        let part = w / m;
        let parts = (WARPS - 1 - c) / m + 1;
        let blocks = thread::gridDim_x();
        let per = n.div_ceil(blocks);
        let lo = thread::blockIdx_x() * per;
        let end = lo + per;
        let hi = if end < n { end } else { n };

        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        let mut finite = true;
        let mut i = lo + part * 32 + lane;
        while i < hi {
            // SAFETY: i < n and c < m, so i*m + c < n*m <= x.len().
            let v = unsafe { *x.get_unchecked((i * m + c) as usize) };
            if CHECK {
                finite &= v.is_finite();
            }
            if argmax_take(v, i, best_v, best_i) {
                best_v = v;
                best_i = i;
            }
            i += parts * 32;
        }
        let bad = if CHECK { warp::ballot(!finite) } else { 0 };
        let mut off = 16u32;
        while off > 0 {
            let (ov, oi) = (
                warp::shuffle_xor_f32(best_v, off),
                warp::shuffle_xor(best_i, off),
            );
            if argmax_take(ov, oi, best_v, best_i) {
                best_v = ov;
                best_i = oi;
            }
            off >>= 1;
        }

        let base = keys.as_mut_ptr();
        if lane == 0 {
            // SAFETY: c < m < keys.len(); every access to the keys on the card
            // is atomic.
            let key = unsafe { DeviceAtomicU64::from_ptr(base.add(c as usize)) };
            key.fetch_max(argmax_key(best_v, best_i), AtomicOrdering::Relaxed);
            if CHECK && bad != 0 {
                fault.raise(FaultSite::Logit);
            }
        }
        // Every warp's max and raise come before its block's ticket.
        thread::sync_threads();
        let mut last = false;
        if tid == 0 {
            // SAFETY: m < keys.len(), as above.
            let count = unsafe { DeviceAtomicU64::from_ptr(base.add(m as usize)) };
            // The ticket's release orders this block's keys and raises before
            // it; the last block's acquire sees every block's.
            last = count.fetch_add(1, AtomicOrdering::AcqRel) + 1 == u64::from(blocks);
            if last {
                count.store(0, AtomicOrdering::Relaxed);
            }
        }
        // Thread 0's acquire comes before the warp's reads of the keys.
        thread::sync_threads();
        if w != 0 {
            return;
        }
        if warp::ballot(last) == 0 {
            return;
        }
        if lane < m {
            // SAFETY: lane < m: the key as above, and out[lane] is this lane's
            // alone in the one block that gets here.
            unsafe {
                let key = DeviceAtomicU64::from_ptr(base.add(lane as usize));
                let best = key.load(AtomicOrdering::Relaxed);
                key.store(0, AtomicOrdering::Relaxed);
                *out.get_unchecked_mut(lane as usize) = !(best as u32);
            }
        }
        if lane == 0 {
            let word = fault.read();
            let sites = fault.read_sites(word);
            // SAFETY: m + 1 < out.len(); lane 0 of that one block alone writes
            // both.
            unsafe {
                *out.get_unchecked_mut(m as usize) = word;
                *out.get_unchecked_mut(m as usize + 1) = sites;
            }
        }
    }
}

/// The spread argmax of heads of one row count: its kernels and the rows' keys
/// with the ticket count behind them, zero between launches. One launch at a
/// time, so launches of one of these must be ordered on one stream.
pub struct ArgmaxSpread {
    module: argmax_spread_kernels::LoadedModule,
    keys: DeviceBuffer<u64>,
    m: usize,
}

impl ArgmaxSpread {
    /// The kernels loaded into `ctx` and the words of `m` rows at zero; a row
    /// count past a block's warps is refused by name. Load-time only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        m: usize,
    ) -> Result<ArgmaxSpread, GpuError> {
        const WHAT: &str = "ArgmaxSpread::new";
        if m == 0 || m > WARPS as usize {
            return Err(GpuError::shape(
                WHAT,
                format!("{m} rows; a launch takes 1..={WARPS}"),
            ));
        }
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(argmax_spread_kernels, ctx)? };
        Ok(ArgmaxSpread {
            module,
            keys: DeviceBuffer::zeroed(stream, m + 1)?,
            m,
        })
    }

    /// Enqueue the argmax of each of the `m` interleaved rows of `n` values
    /// `x[i·m + c]` into `out[c]`, the fault behind them at `out[m]` and
    /// `out[m + 1]`: the head's readback of tokens and fault in one copy.
    /// `finite` also raises [`FaultSite::Logit`] on `fault` when a value of
    /// any row is not finite, that raise in the copied word. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &mut self,
        stream: &CudaStream,
        (x, n): (&DeviceBuffer<f32>, usize),
        finite: bool,
        fault: FaultSink,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "ArgmaxSpread::enqueue";
        let m = self.m;
        if n == 0 || x.len() < n * m || out.len() < m + 2 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "n={n} m={m}, x.len() {}, out.len() {} (need m+2)",
                    x.len(),
                    out.len()
                ),
            ));
        }
        // The walk indexes i*m + c in u32, and steps past n by a block's ids.
        launch_u32(WHAT, "n*m", (n + THREADS as usize) * m)?;
        let blocks = launch_u32(WHAT, "blocks", blocks_of(n))?;
        let (n, m) = (launch_u32(WHAT, "n", n)?, launch_u32(WHAT, "m", m)?);
        let grid = LaunchConfig1D::new(blocks, THREADS, 0);
        if finite {
            let prep = self.module.prepare_argmax_spread_finite_fault(grid)?;
            self.module.argmax_spread_finite_fault(
                stream,
                &prep,
                x,
                n,
                m,
                fault,
                out,
                &mut self.keys,
            )?;
        } else {
            let prep = self.module.prepare_argmax_spread_fault(grid)?;
            self.module
                .argmax_spread_fault(stream, &prep, x, n, m, fault, out, &mut self.keys)?;
        }
        Ok(())
    }

    /// Whether the keys and the count stand at zero, as they must between
    /// launches. Blocking read; gate use.
    pub fn at_rest(&self, stream: &CudaStream) -> Result<bool, GpuError> {
        Ok(self.keys.to_host_vec(stream)?.iter().all(|&k| k == 0))
    }

    /// Device bytes of the words.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.keys.num_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;

    /// The shape no comparison of ids sees: a head's vocabulary lies on as many
    /// blocks as it has runs of [`IDS_PER_BLOCK`] ids, never more than
    /// [`MOST_BLOCKS`], and no block starts past its end.
    #[test]
    fn a_vocabulary_spreads_over_the_card() {
        for (n, want) in [
            (1, 1),
            (2048, 1),
            (2049, 2),
            (102_400, 50),
            (248_320, 122),
            (400_000, 128),
        ] {
            let blocks = blocks_of(n);
            assert_eq!(blocks, want, "{n} ids");
            assert!(
                (blocks - 1) * n.div_ceil(blocks) < n,
                "{n} ids: an empty block"
            );
        }
    }

    /// The rows' answers by the host's walk: [`argmax_take`] in index order
    /// from `(−inf, 0)`.
    fn host(x: &[f32], n: usize, m: usize) -> Vec<u32> {
        (0..m)
            .map(|c| {
                let mut best = (f32::NEG_INFINITY, 0u32);
                for i in 0..n {
                    let v = x[i * m + c];
                    if argmax_take(v, i as u32, best.0, best.1) {
                        best = (v, i as u32);
                    }
                }
                best.1
            })
            .collect()
    }

    /// Rows with what a walk can get wrong: ties across blocks, warps and
    /// lanes, both zeros, infinities, a NaN beside the best, a row of −inf,
    /// and the best at the last id.
    fn planted(n: usize, m: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        let mut x: Vec<f32> = (0..n * m)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 4001) as f32 / 100.0 - 60.0
            })
            .collect();
        for c in 0..m {
            let mut put = |i: usize, v: f32| x[(i % n) * m + c] = v;
            match (c + seed as usize) % 6 {
                0 => {
                    put(n - 1, 50.0);
                    put(n / 2, 50.0);
                    put(n / 3, 50.0);
                }
                1 => put(n - 1, 41.0),
                2 => {
                    for i in 0..n {
                        put(i, if i % 3 == 0 { -0.0 } else { -1.0 });
                    }
                    put(n / 2 + 1, 0.0);
                }
                3 => {
                    put(n / 5, f32::NAN);
                    put(n / 5 + 1, 45.0);
                    put(n - 1, f32::NAN);
                }
                4 => (0..n).for_each(|i| put(i, f32::NEG_INFINITY)),
                _ => {
                    put(n * 3 / 4, f32::INFINITY);
                    put(n * 3 / 4 + 33, f32::INFINITY);
                }
            }
        }
        x
    }

    /// Every row's id is the host walk's and `argmax_rows_fault`'s, at row
    /// counts that divide a block's warps and that do not, over vocabularies
    /// under a warp, past a block and of the largest head; the words are back
    /// at zero after each launch, so a second launch answers the same.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_spread_argmax_is_each_rows_argmax() {
        let gpu = Gpu::with_device(0).expect("open CUDA device 0");
        let stream = gpu.stream();
        for m in [1usize, 2, 3, 5, 8, 16, 32] {
            let mut spread = ArgmaxSpread::new(gpu.context(), stream, m).expect("the argmax");
            for n in [1usize, 31, 2049, 151_936, 262_147] {
                for seed in 0..3 {
                    let x = planted(n, m, 0x9e37_79b1 ^ (seed * 7919));
                    let want = host(&x, n, m);
                    let d_x = DeviceBuffer::from_host(stream, &x).expect("rows");
                    let mut out = DeviceBuffer::<u32>::zeroed(stream, m + 2).expect("ids");
                    let mut one = DeviceBuffer::<u32>::zeroed(stream, m + 2).expect("ids");
                    gpu.elem()
                        .enqueue_argmax_rows_fault(stream, &d_x, n, m, gpu.fault_sink(0), &mut one)
                        .expect("a block a row");
                    for turn in 0..2 {
                        spread
                            .enqueue(stream, (&d_x, n), false, gpu.fault_sink(0), &mut out)
                            .expect("the spread argmax");
                        let got = crate::head::read_tokens(&gpu, &out).expect("no fault");
                        assert_eq!(got, want, "n {n} m {m} seed {seed} launch {turn}");
                        assert!(spread.at_rest(stream).expect("the words"), "n {n} m {m}");
                    }
                    let one = crate::head::read_tokens(&gpu, &one).expect("no fault");
                    assert_eq!(one, want, "n {n} m {m} seed {seed}: a block a row");
                }
            }
        }
        assert!(ArgmaxSpread::new(gpu.context(), stream, 0).is_err());
        assert!(ArgmaxSpread::new(gpu.context(), stream, 33).is_err());
    }

    /// With `finite`, one value that is not finite in any row, in the last
    /// block's last run as in the first, raises [`FaultSite::Logit`] in the
    /// copied word; finite rows and the entry without the check raise nothing.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_spread_argmax_refuses_a_logit_that_is_not_finite() {
        let gpu = Gpu::with_device(0).expect("open CUDA device 0");
        let stream = gpu.stream();
        let n = 151_936usize;
        for m in [1usize, 3, 8] {
            let mut spread = ArgmaxSpread::new(gpu.context(), stream, m).expect("the argmax");
            let mut x: Vec<f32> = (0..n * m).map(|i| (i % 977) as f32).collect();
            for c in 0..m {
                x[(n - 7 - c) * m + c] = 5000.0;
            }
            let want = host(&x, n, m);
            let mut out = DeviceBuffer::<u32>::zeroed(stream, m + 2).expect("ids");
            let mut run = |x: &[f32], finite: bool| {
                let d_x = DeviceBuffer::from_host(stream, x).expect("rows");
                gpu.clear_fault().expect("clear");
                spread
                    .enqueue(stream, (&d_x, n), finite, gpu.fault_sink(0), &mut out)
                    .expect("the spread argmax");
                crate::head::read_tokens(&gpu, &out)
            };
            assert_eq!(run(&x, true).expect("finite rows"), want, "m {m}");
            for (at, bad) in [(0, f32::NAN), (n - 1, f32::NAN), (n / 2, f32::INFINITY)] {
                for c in [0, m - 1] {
                    let mut y = x.clone();
                    y[at * m + c] = bad;
                    match run(&y, true) {
                        Err(GpuError::Fault { fault, .. }) => {
                            assert_eq!(fault.site(), Some(FaultSite::Logit), "m {m} at {at}");
                        }
                        other => panic!("m {m} at {at} row {c}: {bad} gave {other:?}"),
                    }
                    assert!(run(&y, false).is_ok(), "m {m} at {at}: unchecked");
                }
            }
            gpu.clear_fault().expect("clear");
        }
    }
}
