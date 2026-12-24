//! The MXFP8 form of a prompt chunk's thousands of rows ([`BulkForm`]) and the
//! dense product over it, on block-scaled tensor cores (sm_120a, sm_121a).
//!
//! The form is one quantizer launch a chunk; the grouped expert products
//! (`bulk_experts.rs`) and today's W8A8 tile (`nvfp4mma::mxfp8_w8a8_gemm`,
//! [`Gemm32Kernels::enqueue_mxfp8_w8a8_bulk`]) read the same planes. A dense
//! tile of 192 x 128 outputs written for this form ran level with that tile on
//! thousands of rows (`docs/perf-tried.md`), so there is none here.
//!
//! Numeric contract. Each 32-value block of a row takes a UE8M0 scale
//! `2^ceil(log2(amax / 448))` and E4M3 values, nearest even. An output is the
//! chain of its `K / 32` block products in increasing K from zero, so its bits
//! depend on its weight row and its batch row alone. A non-finite input value
//! makes its row's code NaN, so every output of that row is NaN, and the
//! quantizer raises [`FaultSite::F32Product`]; no value is replayed on an exact
//! path. A value smaller than its block's step rounds to zero as E4M3 rounds it.
//!
//! [`FaultSite::F32Product`]: crate::fault::FaultSite::F32Product

use super::act32::ColsForm;
use super::{Gemm32Kernels, ProductOut};
use crate::GpuError;
use crate::fault::FaultSink;
use crate::q8f32::{E4m3Scales, E4m3Weight, Q8F32Kernels};
use crate::tensor::DeviceTensor;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use std::sync::Arc;

/// Values of K one scale word covers.
pub const BULK_LINE: usize = 128;

/// Batch rows from which an MXFP6 weight's product is shorter by way of MXFP8's plane
/// ([`Gemm32Kernels::enqueue_mxfp6_w8a8_unpacked`]) than over its own words, measured on 18,536 rows of
/// 3,072 values (`docs/cards/m5six-ab.card`): the copy adds 41 to 43 us to a launch at 512 rows and 40 at
/// 768, the packed words 37 to 38 and 63 to 64.
pub const UNPACKED_ROWS: usize = 640;

/// `cols` batch rows of `k` values as MXFP8 planes: the codes, `k / 4` words a
/// row, the UE8M0 scale words, `k / 128` a row, and a refusal word a row, which
/// stays zero (the module's contract replays none).
pub struct BulkForm {
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        allow(dead_code, reason = "only the native build's launches read the planes")
    )]
    planes: ColsForm,
    cols: usize,
    k: usize,
    /// Rows the last launch that wrote it filled.
    filled: usize,
    /// Whether that was the quantizer's launch, which zeroes the refusal words.
    dense: bool,
}

impl BulkForm {
    /// The device bytes of a form of `cols` rows of `k` values.
    #[must_use]
    pub const fn bytes_at(cols: usize, k: usize) -> usize {
        cols * k + cols * k.div_ceil(BULK_LINE) * 4 + cols * 4
    }

    /// Room for `cols` rows of `k` values, `k` a positive multiple of
    /// [`BULK_LINE`]. Load-time only.
    pub fn new(stream: &CudaStream, cols: usize, k: usize) -> Result<BulkForm, GpuError> {
        const WHAT: &str = "BulkForm::new";
        if cols == 0 || k == 0 || !k.is_multiple_of(BULK_LINE) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{cols} rows of {k} values: a row or more of a positive multiple of {BULK_LINE}"
                ),
            ));
        }
        let planes = [
            DeviceBuffer::zeroed(stream, cols * k / 4)?,
            DeviceBuffer::zeroed(stream, cols * k / BULK_LINE)?,
            DeviceBuffer::zeroed(stream, cols)?,
        ];
        BulkForm::over(planes, cols, k)
    }

    /// A form of `cols` rows of `k` values over the caller's planes, whatever they hold: `cols * k`
    /// bytes of codes, a scale byte a 32 values and a word a row. Refused by name as
    /// [`BulkForm::new`], and for a short plane.
    pub fn over(
        [codes, scales, refused]: [DeviceBuffer<u32>; 3],
        cols: usize,
        k: usize,
    ) -> Result<BulkForm, GpuError> {
        if cols == 0
            || k == 0
            || !k.is_multiple_of(BULK_LINE)
            || codes.len() < cols * k / 4
            || scales.len() < cols * k / BULK_LINE
            || refused.len() < cols
        {
            return Err(GpuError::shape(
                "BulkForm::over",
                format!(
                    "{cols} rows of {k} values (a positive multiple of {BULK_LINE}) over {} code \
                     words, {} scale words and {} refusal words",
                    codes.len(),
                    scales.len(),
                    refused.len()
                ),
            ));
        }
        Ok(BulkForm {
            planes: ColsForm {
                words: codes,
                scales,
                refused,
                of: None,
            },
            cols,
            k,
            filled: 0,
            dense: false,
        })
    }

    /// Values a row.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Rows it has room for.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Rows the last launch that wrote it filled.
    #[must_use]
    pub fn filled(&self) -> usize {
        self.filled
    }

    #[cfg(bloomery_nvfp4_mma)]
    pub(super) fn planes(&self) -> (&DeviceBuffer<u32>, &DeviceBuffer<u32>) {
        (&self.planes.words, &self.planes.scales)
    }

    /// The planes for an expert launch that writes the first `filled` rows and no refusal words: a
    /// dense product refuses them by name.
    #[cfg(bloomery_nvfp4_mma)]
    pub(super) fn planes_mut(
        &mut self,
        filled: usize,
    ) -> (&mut DeviceBuffer<u32>, &mut DeviceBuffer<u32>) {
        (self.filled, self.dense) = (filled, false);
        (&mut self.planes.words, &mut self.planes.scales)
    }
}

/// The form's quantizer and the grouped expert products (`bulk_experts.rs`) on
/// one device. They need the block-scaled tensor cores: a build for another
/// target holds none, and [`BulkKernels::load`] says so by returning `None`.
pub struct BulkKernels {
    #[cfg(bloomery_nvfp4_mma)]
    module: native::LoadedModule,
    /// `bulk_experts.rs`'s kernels.
    #[cfg(bloomery_nvfp4_mma)]
    pub(super) experts: super::bulk_experts::native::LoadedModule,
}

impl BulkKernels {
    /// The kernels on `ctx`'s device, `None` in a build without the
    /// block-scaled tensor cores. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Option<BulkKernels>, GpuError> {
        #[cfg(bloomery_nvfp4_mma)]
        {
            // SAFETY: this package owns the embedded device module.
            let module = unsafe { crate::shared_module!(native, ctx)? };
            use super::bulk_experts::native as experts;
            // SAFETY: as above.
            let experts = unsafe { crate::shared_module!(experts, ctx)? };
            Ok(Some(BulkKernels { module, experts }))
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = ctx;
            Ok(None)
        }
    }

    /// The MXFP8 planes of the first `n` rows of `x` (`form.k()` values each)
    /// into `form`; a non-finite value raises [`FaultSite::F32Product`] and
    /// leaves its row's codes NaN. A memset of the refusal words and one
    /// launch, asynchronous, allocation-free, capturable.
    ///
    /// [`FaultSite::F32Product`]: crate::fault::FaultSite::F32Product
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        allow(unused_variables, reason = "the native build's launch reads them")
    )]
    pub fn enqueue_form(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        n: usize,
        form: &mut BulkForm,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkKernels::enqueue_form";
        if n == 0 || n > form.cols || x.len() < n * form.k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{n} rows of {} values into a form of {}, from {} values",
                    form.k,
                    form.cols,
                    x.len()
                ),
            ));
        }
        crate::tensor::check_alignment::<cuda_device::vector::F32x4, _>(WHAT, "x", x)?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            use crate::{DeviceBufferRaw, launch_u32};
            let (k32, n32) = (launch_u32(WHAT, "k", form.k)?, launch_u32(WHAT, "n", n)?);
            let cfg = cuda_core::LaunchConfig1D::new(n32.div_ceil(native::FORM_WARPS), 256, 0);
            let prep = self.module.prepare_bulk_form(cfg)?;
            form.planes.refused.zero_raw(stream)?;
            self.module.bulk_form(
                stream,
                &prep,
                x,
                k32,
                n32,
                fault,
                &mut form.planes.words,
                &mut form.planes.scales,
            )?;
            (form.filled, form.dense) = (n, true);
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        Err(GpuError::state(WHAT, NATIVE))
    }
}

impl Gemm32Kernels {
    /// `y[c * rows + r]`, the product of batch row `c < n` of `form`, `x`'s
    /// planes ([`BulkKernels::enqueue_form`]), and row `r` of the MXFP8 weight
    /// `w`, each cell as `y`'s type stores it: [`Self::enqueue_mxfp8_w8a8`]'s
    /// tile. One launch, asynchronous, allocation-free, capturable. Refused by
    /// name: a weight whose scales are not MXFP8's, a K the form does not hold,
    /// rows no quantizer launch wrote, more than it filled, a short `y`.
    #[cfg_attr(
        not(bloomery_nvfp4_mma),
        allow(unused_variables, reason = "the native build's launch reads them")
    )]
    pub fn enqueue_mxfp8_w8a8_bulk<'y>(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        (x, form): (&DeviceBuffer<f32>, &BulkForm),
        n: usize,
        y: impl Into<ProductOut<'y>>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Gemm32Kernels::enqueue_mxfp8_w8a8_bulk";
        if !matches!(w.scales, E4m3Scales::Mxfp8 | E4m3Scales::Mxfp6) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the weight's scales are {:?}: a bulk form is read against MXFP8's",
                    w.scales
                ),
            ));
        }
        let (_, k) = w.dimensions(WHAT)?;
        if k != form.k {
            return Err(GpuError::shape(
                WHAT,
                format!("a weight of K {k} over a form of {}", form.k),
            ));
        }
        if form.filled > 0 && !form.dense {
            return Err(GpuError::state(
                WHAT,
                "rows the form's quantizer wrote (BulkKernels::enqueue_form)",
            ));
        }
        if n > form.filled {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} batch rows: the form holds {}", form.filled),
            ));
        }
        let y = y.into();
        let t = match &y {
            ProductOut::F32(y) => super::f32tile::mxfp8_mma_launch(WHAT, w, x, n, y)?,
            ProductOut::Bf16(y) => super::f32tile::mxfp8_mma_launch(WHAT, w, x, n, y)?,
        };
        #[cfg(bloomery_nvfp4_mma)]
        return self.native.mxfp8_w8a8(stream, w, x, &form.planes, &t, y);
        #[cfg(not(bloomery_nvfp4_mma))]
        Err(GpuError::state(WHAT, NATIVE))
    }

    /// [`Self::enqueue_mxfp8_w8a8_bulk`] of the MXFP6 weight `w`, its codes first written to `plane` as
    /// MXFP8's plane holds them: the same bits, two launches, the second [`Self::enqueue_mxfp8_w8a8_bulk`]'s
    /// MXFP8 tile. What `plane` held is lost. Refused by name: a weight of other words, a `plane`
    /// shorter than a byte a value.
    pub fn enqueue_mxfp6_w8a8_unpacked<'y>(
        &self,
        (stream, q8): (&CudaStream, &Q8F32Kernels),
        w: E4m3Weight<'_>,
        plane: &mut DeviceBuffer<u32>,
        (x, form): (&DeviceBuffer<f32>, &BulkForm),
        n: usize,
        y: impl Into<ProductOut<'y>>,
    ) -> Result<(), GpuError> {
        let (rows, k) = w.dimensions("Gemm32Kernels::enqueue_mxfp6_w8a8_unpacked")?;
        q8.enqueue_mxfp6_unpack(stream, w, plane)?;
        let codes = DeviceTensor::<u32>::window_of(plane, 0, rows, k / 4)?;
        let w = E4m3Weight {
            qs: &codes,
            e: w.e,
            scales: E4m3Scales::Mxfp8,
        };
        self.enqueue_mxfp8_w8a8_bulk(stream, w, (x, form), n, y)
    }
}

#[cfg(not(bloomery_nvfp4_mma))]
pub(super) const NATIVE: &str = "a build for block-scaled tensor cores (sm_120a, sm_121a)";

#[cfg(bloomery_nvfp4_mma)]
use cuda_host::cuda_module;

#[cfg(bloomery_nvfp4_mma)]
#[cuda_module]
mod native {
    use super::super::nvfp4mma::ue8m0_block;
    use super::BULK_LINE;
    use crate::fault::{FaultSink, FaultSite};
    use cuda_device::vector::F32x4;
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};

    /// Warps of a quantizer block, a row each.
    pub(super) const FORM_WARPS: u32 = 8;

    /// The [`super::BulkForm`] planes of `n` rows of `k` f32 values, a warp a
    /// row: 128 values a step, eight lanes a 32-value block.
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
            n >= 1,
            x.len() >= n * k,
            4 * qs.len() >= n * k,
            128 * e.len() >= n * k
        )
    )]
    pub fn bulk_form(
        x: &[f32],
        k: u32,
        n: u32,
        fault: FaultSink,
        mut qs: DisjointSlice<u32>,
        mut e: DisjointSlice<u32>,
    ) {
        use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
        let (k, n) = (k as usize, n as usize);
        let c = thread::blockIdx_x() as usize * FORM_WARPS as usize
            + thread::threadIdx_x() as usize / 32;
        if c >= n {
            return;
        }
        let lane = warp::lane_id() as usize;
        let mut finite = true;
        let mut span = 0;
        while span < k / BULK_LINE {
            let at = c * k + BULK_LINE * span + 4 * lane;
            // SAFETY: values at .. at + 4 lie in row c of x, 16-byte aligned
            // (the launcher's check).
            let v = unsafe { (*x.as_ptr().add(at).cast::<F32x4>()).0 };
            finite &= v[0].is_finite() & v[1].is_finite() & v[2].is_finite() & v[3].is_finite();
            let mut amax = v[0].abs().max(v[1].abs()).max(v[2].abs()).max(v[3].abs());
            amax = amax.max(warp::shuffle_xor_f32(amax, 1));
            amax = amax.max(warp::shuffle_xor_f32(amax, 2));
            amax = amax.max(warp::shuffle_xor_f32(amax, 4));
            let (exp, inv) = ue8m0_block(amax);
            let lo = u32::from(cvt_rn_satfinite_e4m3x2_f32(v[0] * inv, v[1] * inv));
            let hi = u32::from(cvt_rn_satfinite_e4m3x2_f32(v[2] * inv, v[3] * inv));
            // SAFETY: word at / 4 is this lane's own.
            unsafe { *qs.get_unchecked_mut(at / 4) = lo | (hi << 16) };
            // Lanes 0, 8, 16 and 24 hold the span's four block scales.
            let word = warp::shuffle(exp, 0)
                | (warp::shuffle(exp, 8) << 8)
                | (warp::shuffle(exp, 16) << 16)
                | (warp::shuffle(exp, 24) << 24);
            if lane == 0 {
                // SAFETY: lane 0 of row c's warp is the span's only writer.
                unsafe { *e.get_unchecked_mut(at / BULK_LINE) = word };
            }
            span += 1;
        }
        if !finite {
            fault.raise(FaultSite::F32Product);
        }
    }
}
