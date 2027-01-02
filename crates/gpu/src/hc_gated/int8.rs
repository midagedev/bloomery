//! The wide mix over an int8 copy of its BF16 down ([`Int8Down`], a slot of `crate::gemm`'s int8 twin that holds the
//! down's rows and the inject's below them), for a unit long enough that the copy pays for its write.
//!
//! - The norm ([`hc_int8_kernels::hc_gated_norm_4w16_int8`]) writes its normed values as int8 columns, a scale a 256
//!   values ([`put_runs`]), in place of their BF16 words, and each stream's scale `r` beside them. The streams it leaves
//!   are the BF16 mix's, bit for bit.
//! - The down and the inject are the twin's product in [`parts`] of the rows' values
//!   ([`Int8Twin::gemm_parts`](crate::gemm::twin::int8::Int8Twin::gemm_parts)), whose dots the bottleneck's launch adds in
//!   order, as the BF16 down's.
//! - The up's mix ([`hc_int8_kernels::hc_gated_up_mma_mix_4_scaled`]) makes a normed value again from the stream's:
//!   `(x·r)·γ`, the f32 the norm rounded, so the mix has no rounding of `xn` at all.
//!
//! What the BF16 mix writes and reads of `xn` a row at 4 streams of 2,560, in KB: the norm writes 20.5, the down and the up
//! read 20.5 each. Here the norm writes 10.4, the down reads 10.4, and the up reads the streams' 20.5.
//!
//! Where the values stand in [`HcWideScratch`]: the codes in `xn`; in `down`, which a BF16 down does not use, the runs'
//! scales of whole tiles of columns and behind them the `[m][streams]` scales `r`.

use super::{HcWideScratch, STREAMS, SiteWeights, Streams, down_parts};
use crate::GpuError;
use crate::fault::FaultSink;
use crate::gemm::twin::int8::{Int8Planes, Int8Twin, RUN, scales};
use crate::tensor::Window;
#[cfg(not(bloomery_nvfp4_mma))]
use cuda_core::{CudaContext, LaunchConfig1D};
use cuda_core::{CudaStream, DeviceBuffer};
use runtime::hc_gated::Geometry;
#[cfg(not(bloomery_nvfp4_mma))]
use std::sync::Arc;

/// A mix's BF16 down and its inject's rows below it as int8 planes.
#[derive(Clone, Copy)]
pub struct Int8Down<'a> {
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        expect(dead_code, reason = "the twin's kernels, on a build that has them")
    )]
    twin: &'a Int8Twin,
    planes: Int8Planes<'a>,
}

/// Runs of a stream the int8 norm takes at most, one value of each a thread: Flash-Next's 2,560 values. The registers of the
/// six more a chunk has room for leave two of its blocks on a core where three stand.
const MOST: usize = 10;

/// Products the int8 down cuts its rows' values into: the BF16 down's ([`down_parts`]), of whole runs, or one. They fix the
/// down's bits, a function of the row alone.
#[must_use]
pub(super) fn parts(geo: Geometry) -> usize {
    let n = down_parts(geo);
    if (geo.wide() / RUN).is_multiple_of(n) {
        n
    } else {
        1
    }
}

impl<'a> Int8Down<'a> {
    pub(crate) fn new(twin: &'a Int8Twin, planes: Int8Planes<'a>) -> Int8Down<'a> {
        Int8Down { twin, planes }
    }

    /// Whether the mix of `m` columns can run over these planes, `fused` whether its up and mix are one product over BF16
    /// operands: refused by name where not, before any launch.
    pub(super) fn fits(
        &self,
        what: &'static str,
        geo: Geometry,
        m: usize,
        (res, fused, w): (&Streams<'_>, bool, &SiteWeights<'_>),
        scratch: &HcWideScratch,
    ) -> Result<(), GpuError> {
        let rows = geo.r() + if w.inject.is_some() { STREAMS } else { 0 };
        let wide = geo.wide();
        if self.planes.dims() != (rows, wide) || !geo.d().is_multiple_of(RUN) {
            return Err(GpuError::shape(
                what,
                format!(
                    "int8 planes of {:?} (rows, values) for a down and inject of {rows} rows of {wide} values in \
                     streams of whole runs of {RUN}",
                    self.planes.dims()
                ),
            ));
        }
        if geo.d() > MOST * RUN {
            return Err(GpuError::shape(
                what,
                format!(
                    "a stream of {} values: the int8 norm takes {} at most",
                    geo.d(),
                    MOST * RUN
                ),
            ));
        }
        if !fused || !matches!(res, Streams::Bf16(_)) {
            return Err(GpuError::state(
                what,
                "BF16 streams and a BF16 up fused with the mix, which an int8 down's mix reads",
            ));
        }
        let (codes, kept) = (m * wide / 4, scales(m, wide) + m * STREAMS);
        let dots = parts(geo) * m * rows;
        if scratch.xn.len() < codes || scratch.down.len() < kept || scratch.g.len() < dots {
            return Err(GpuError::shape(
                what,
                format!(
                    "{m} int8 columns take {codes} words, {kept} scales and {dots} dots; the scratch holds {}, {} and {}",
                    scratch.xn.len(),
                    scratch.down.len(),
                    scratch.g.len()
                ),
            ));
        }
        Ok(())
    }

    /// The down's and the inject's dots of the `m` columns the norm left in `xn` and `kept` ([`HcWideScratch::down`]) into
    /// `y`: `[parts][m][rank + 4]` with an inject, `[parts][m][rank]` without.
    pub(super) fn launch(
        &self,
        stream: &CudaStream,
        geo: Geometry,
        m: usize,
        (xn, kept): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let xq = Window::<u32>::of(xn, 0, m * geo.wide() / 4)?;
        let d = Window::<u32>::of(kept, 0, scales(m, geo.wide()))?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            let parts = parts(geo);
            (self.twin).gemm_parts(stream, self.planes, (&*xq, &*d, m), parts, y)
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, xq, d, y);
            Err(GpuError::state("Int8Down::launch", NATIVE))
        }
    }
}

/// A launch's sizes, rule and sink: hidden, eps, m, combine, init and the fault sink.
pub(super) type NormRule = (u32, f32, u32, u32, u32, FaultSink);
/// The up's BF16 words, and the bottleneck with its words and refusal words.
pub(super) type UpOf<'a> = (
    &'a DeviceBuffer<u32>,
    (
        &'a DeviceBuffer<f32>,
        &'a DeviceBuffer<u32>,
        &'a DeviceBuffer<u32>,
    ),
);

#[cfg(not(bloomery_nvfp4_mma))]
const NATIVE: &str = "a build with the native tensor-core products";

/// The int8 mix's own launches; none on a build without the native tensor-core products, which makes no planes to read.
pub(super) struct Kernels {
    #[cfg(bloomery_nvfp4_mma)]
    module: native::hc_int8_kernels::LoadedModule,
}

#[cfg(not(bloomery_nvfp4_mma))]
#[allow(
    clippy::unused_self,
    clippy::too_many_arguments,
    reason = "the signatures of the build that has the launches"
)]
impl Kernels {
    pub(super) fn load(_: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
        Ok(Kernels {})
    }

    pub(super) fn norm(
        &self,
        _: &CudaStream,
        _: LaunchConfig1D,
        _: &Int8Down<'_>,
        _: (&DeviceBuffer<f32>, &DeviceBuffer<f32>, &DeviceBuffer<f32>),
        _: NormRule,
        _: &mut DeviceBuffer<u16>,
        _: (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        Err(GpuError::state("hc_gated::int8::norm", NATIVE))
    }

    pub(super) fn up_mix(
        &self,
        _: &CudaStream,
        _: LaunchConfig1D,
        _: UpOf<'_>,
        _: (&DeviceBuffer<u16>, &DeviceBuffer<f32>, &DeviceBuffer<f32>),
        _: (u32, u32, u32),
        _: FaultSink,
        _: (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        Err(GpuError::state("hc_gated::int8::up_mix", NATIVE))
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod native {
    use super::super::{
        NORM_CHUNK, NORM_THREADS, NORM_WARPS, NormOut, Normed, SITE, STAGE_FLOATS, STAGES,
        norm_wide, up_mma_mix_body,
    };
    use super::{Int8Down, Kernels, MOST, NormRule, RUN, STREAMS, UpOf, scales};
    use crate::fault::FaultSink;
    use crate::gemm::twin::int8::RUNS;
    use crate::gemm::twin::int8::columns::{ColumnPlanes, RUNS_SHARED, put_runs};
    use crate::q8f32::{Bf16Words, RowValues};
    use crate::tensor::{Window, WindowMut};
    use crate::{GpuError, launch_u32};
    use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
    use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
    use cuda_host::cuda_module;
    use std::sync::Arc;

    // A chunk of a norm block holds one value of each of its runs a thread.
    const _: () = assert!(NORM_CHUNK == RUNS && NORM_THREADS == RUN);

    /// A norm block's normed values as int8 runs: a chunk's values stay in the threads' registers until the chunk ends.
    struct Runs {
        planes: ColumnPlanes,
        v: [f32; NORM_CHUNK],
        sh: *mut f32,
        fault: FaultSink,
    }

    impl NormOut for Runs {
        const MOST: usize = MOST;

        #[inline(always)]
        unsafe fn put(&mut self, j: usize, _: usize, v: f32) {
            self.v[j] = v;
        }

        #[inline(always)]
        unsafe fn close(&mut self, (c, s, hid): (usize, usize, usize), at: usize, tid: usize) {
            let b = (s * hid + at) / RUN;
            let live = ((hid - at) / RUN).min(RUNS);
            // SAFETY: the block's threads end one chunk of stream `s` of column `c` together, and that stream's runs are
            // this block's alone; `sh` is its own allocation.
            if unsafe { put_runs::<MOST>(self.planes, (c, b, live), &self.v, tid, self.sh) } {
                self.fault.raise(SITE);
            }
        }
    }

    /// The normed streams made again from the BF16 streams `res`: `(x·r)·γ`, in the norm's own order.
    #[derive(Clone, Copy)]
    struct Scaled<'a> {
        res: &'a [u32],
        r: &'a [f32],
        gamma: &'a [f32],
    }

    impl Normed for Scaled<'_> {
        #[inline(always)]
        unsafe fn normed(self, col: usize, s: usize, h: usize, hid: usize) -> f32 {
            let cs = col * STREAMS + s;
            // SAFETY: value `h` of stream `s` of a live column, its stream's scale and its gain (this fn's contract).
            let (x, r, gain) = unsafe {
                (
                    Bf16Words(self.res).at(cs * hid + h),
                    *self.r.get_unchecked(cs),
                    *self.gamma.get_unchecked(s * hid + h),
                )
            };
            (x * r) * gain
        }

        #[inline(always)]
        fn words(&self) -> &[u32] {
            self.res
        }
    }

    #[allow(
        dead_code,
        reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
    )]
    #[cuda_module]
    pub(super) mod hc_int8_kernels {
        use super::*;

        /// `hc_gated_norm_4w16_bf16` leaving the normed values as int8 columns ([`put_runs`]): `m` columns of
        /// `4 · hidden` codes in `xq`; in `kept` their runs' scales, `at` words of them, then each stream's scale `r`,
        /// `[m][4]`, the bits of f32s. An outlier's run is added to word 1 of `over`.
        #[kernel]
        #[launch_bounds(256)]
        #[launch_contract(
            domain = 1,
            block = (256, 1, 1),
            requires = (
                combine + init <= 1,
                y.len() >= (combine + init) * m * hidden,
                wgt.len() >= combine * m * 4,
                gamma.len() >= 4 * hidden,
                res.len() >= m * 4 * hidden,
                xq.len() >= m * hidden,
                kept.len() >= at + m * 4,
                over.len() >= 2
            )
        )]
        #[allow(
            clippy::too_many_arguments,
            reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
        )]
        pub fn hc_gated_norm_4w16_int8(
            y: &[f32],
            wgt: &[f32],
            gamma: &[f32],
            hidden: u32,
            eps: f32,
            m: u32,
            combine: u32,
            init: u32,
            at: u32,
            fault: FaultSink,
            mut res: DisjointSlice<u16>,
            mut xq: DisjointSlice<u32>,
            mut kept: DisjointSlice<u32>,
            mut over: DisjointSlice<u32>,
        ) {
            static mut WS: SharedArray<f32, NORM_WARPS> = SharedArray::UNINIT;
            static mut SH: SharedArray<f32, RUNS_SHARED, 16> = SharedArray::UNINIT;
            // SAFETY: this block's own shared allocations, reached without a reference; `norm_stream`'s `block_sum` is the
            // one's only user, `put_runs` the other's.
            let (ws, sh) = unsafe {
                (
                    SharedArray::as_raw_mut_ptr(&raw mut WS),
                    SharedArray::as_raw_mut_ptr(&raw mut SH),
                )
            };
            let mut runs = Runs {
                planes: ColumnPlanes {
                    xq: xq.as_mut_ptr(),
                    d: kept.as_mut_ptr(),
                    over: over.as_mut_ptr(),
                    blocks: STREAMS * hidden as usize / RUN,
                },
                v: [0.0; NORM_CHUNK],
                sh,
                fault,
            };
            let rule = (hidden, eps);
            let of = (m, combine, init);
            // SAFETY: the launch contract, whole runs a stream and the scales' room, which the launcher checks; every
            // thread of the block is here.
            let r =
                unsafe { norm_wide((y, wgt, gamma), rule, of, fault, (&mut res, &mut runs), ws) };
            let b = thread::blockIdx_x() as usize;
            if thread::threadIdx_x() == 0 && b < m as usize * STREAMS {
                // SAFETY: stream `b % 4` of column `b / 4`, this block's alone.
                unsafe { *kept.get_unchecked_mut(at as usize + b) = r.to_bits() };
            }
        }

        /// `hc_gated_up_mma_mix_4` over the BF16 streams `res`, their scales `r` and the gains `gamma` in place of the
        /// normed values ([`Scaled`]).
        #[kernel]
        #[launch_bounds(256, 2)]
        #[launch_contract(
            domain = 1,
            block = (256, 1, 1),
            requires = (
                hidden > 0, rank > 0, m > 8,
                2 * w.len() >= 4 * hidden * rank,
                lo.len() >= m * rank,
                2 * lo_words.len() >= m * rank,
                lo_refused.len() >= m,
                2 * res.len() >= m * 4 * hidden,
                r.len() >= m * 4,
                gamma.len() >= 4 * hidden,
                g.len() >= m * 4 * hidden,
                mixed.len() >= m * hidden
            )
        )]
        #[allow(
            clippy::too_many_arguments,
            reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
        )]
        pub fn hc_gated_up_mma_mix_4_scaled(
            w: &[u32],
            lo: &[f32],
            lo_words: &[u32],
            lo_refused: &[u32],
            res: &[u32],
            r: &[f32],
            gamma: &[f32],
            hidden: u32,
            rank: u32,
            m: u32,
            fault: FaultSink,
            mut g: DisjointSlice<f32>,
            mut mixed: DisjointSlice<f32>,
        ) {
            static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
            // SAFETY: this block's aligned shared allocation, without a reference.
            let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
            let x = (lo, lo_words, lo_refused, Scaled { res, r, gamma });
            // SAFETY: the checked launch gives 256 converged threads, the MMA grid
            // and the spans above; sh is this block's allocation.
            unsafe { up_mma_mix_body(w, x, (hidden, rank, m), fault, &mut g, &mut mixed, (), sh) };
        }
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(in crate::hc_gated) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launchers check its
            // launch contracts.
            let module = unsafe { crate::shared_module!(hc_int8_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// The norm of an int8 mix over the grid `cfg`, its spans checked by [`Int8Down::fits`]: `y`, the combine weights
        /// and `γ`, the streams `res`, and the scratch's `xn` and `down` the columns go to.
        #[allow(
            clippy::too_many_arguments,
            reason = "the launch's stream, grid, copy, operands, rule, streams and planes (rust-quality R8)"
        )]
        pub(in crate::hc_gated) fn norm(
            &self,
            stream: &CudaStream,
            cfg: LaunchConfig1D,
            copy: &Int8Down<'_>,
            (y, wgt, gamma): (&DeviceBuffer<f32>, &DeviceBuffer<f32>, &DeviceBuffer<f32>),
            (hidden, eps, m, combine, init, fault): NormRule,
            res: &mut DeviceBuffer<u16>,
            (xn, kept): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
        ) -> Result<(), GpuError> {
            let (cols, wide) = (m as usize, STREAMS * hidden as usize);
            let at = scales(cols, wide);
            let mut xq = WindowMut::<u32>::of_mut(xn, 0, cols * wide / 4)?;
            let mut kept = WindowMut::<u32>::of_mut(kept, 0, at + cols * STREAMS)?;
            let at = launch_u32("hc_gated::int8::norm", "scales", at)?;
            let prep = self.module.prepare_hc_gated_norm_4w16_int8(cfg)?;
            copy.twin.counting(cols * wide / RUN, |over| {
                self.module.hc_gated_norm_4w16_int8(
                    stream, &prep, y, wgt, gamma, hidden, eps, m, combine, init, at, fault, res,
                    &mut xq, &mut kept, over,
                )?;
                Ok(())
            })
        }

        /// The up and the mix of an int8 mix over the grid `cfg`, into `g` where a tile is replayed and `mixed`.
        #[allow(
            clippy::too_many_arguments,
            reason = "the launch's stream, grid, operands, sizes, sink and outputs (rust-quality R8)"
        )]
        pub(in crate::hc_gated) fn up_mix(
            &self,
            stream: &CudaStream,
            cfg: LaunchConfig1D,
            (w, (lo, lo_words, lo_refused)): UpOf<'_>,
            (res, kept, gamma): (&DeviceBuffer<u16>, &DeviceBuffer<f32>, &DeviceBuffer<f32>),
            (hidden, rank, m): (u32, u32, u32),
            fault: FaultSink,
            (g, mixed): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
        ) -> Result<(), GpuError> {
            let (cols, wide) = (m as usize, STREAMS * hidden as usize);
            let res = Window::<u32>::of(res, 0, cols * wide / 2)?;
            let at = scales(cols, wide) * size_of::<f32>();
            let r = Window::<f32>::of(kept, at, cols * STREAMS)?;
            let prep = self.module.prepare_hc_gated_up_mma_mix_4_scaled(cfg)?;
            self.module.hc_gated_up_mma_mix_4_scaled(
                stream, &prep, w, lo, lo_words, lo_refused, &res, &r, gamma, hidden, rank, m,
                fault, g, mixed,
            )?;
            Ok(())
        }
    }
}
