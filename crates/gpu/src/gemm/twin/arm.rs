//! A kernel bench's door to the matrices the card writes anew ([`StackTwin`], [`Fp8Twin`], [`Int8Twin`]) and to the products
//! over them: `gate_gemm --bench-kernels --bench-arm twin`, and `int8`, price a write and a product beside the file type's own GEMM. No model
//! reads through it.

use super::fp8::Fp8Twin;
#[cfg(not(bloomery_nvfp4_mma))]
use super::int8::NATIVE;
use super::int8::{Int8Host, Int8Twin, Int8Walk, Outliers, ValueRows, scales};
use super::stack::StackTwin;
use crate::fault::FaultSink;
use crate::gemm::{
    Gemm32Args, Gemm32Kernels, GemmAct32, GemmInput, GemmRoute, MmaForm, ProductOut,
};
use crate::hc_gated::Int8Down;
use crate::tensor::DeviceTensor;
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;

/// The places a [`TwinArm`] writes: as many as a layer has stacks, so a burst that takes them in turn reads no place a
/// launch just wrote.
pub const TWIN_SLOTS: usize = 3;

/// Room for [`TWIN_SLOTS`] stacks of `experts` experts of `rows × k`, as NVFP4 and as MXFP8.
pub struct TwinArm {
    fp4: StackTwin,
    fp8: Fp8Twin,
    experts: usize,
    rows: usize,
    k: usize,
}

impl TwinArm {
    /// Load-time only. Refused by name on a build without the native tensor-core products.
    pub fn new(gpu: &Gpu, experts: usize, (rows, k): (usize, usize)) -> Result<TwinArm, GpuError> {
        let values = rows * k;
        Ok(TwinArm {
            fp4: StackTwin::new(gpu, experts, values)?,
            fp8: Fp8Twin::new(gpu, &[experts * values; TWIN_SLOTS])?,
            experts,
            rows,
            k,
        })
    }

    /// The stack `w` of type `ty` written at place `at` as NVFP4, a scale an expert: two launches.
    pub fn write_fp4(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
    ) -> Result<(), GpuError> {
        self.fp4.write(gpu, at, (ty, w), self.experts)
    }

    /// The same as MXFP8: one launch.
    pub fn write_fp8(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
    ) -> Result<(), GpuError> {
        (self.fp8).write(gpu, at, (ty, w), self.experts * self.rows * self.k)
    }

    /// The NVFP4 product over place `at` for the slots of `route`, as [`Gemm32Kernels::enqueue_gemm32`] runs it: the
    /// routed tile over several experts, the dense one over one.
    pub fn gemm_fp4(
        &self,
        (g32, stream): (&Gemm32Kernels, &CudaStream),
        at: usize,
        (act, route, input): (&GemmAct32, &GemmRoute, GemmInput),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let planes = self.fp4.planes(at, self.experts, self.k)?;
        g32.enqueue_gemm32(
            stream,
            Gemm32Args {
                w: planes.weight(),
                rows_per_expert: self.rows,
                act,
                route,
                input,
                y,
            },
        )
    }

    /// The MXFP8 product over place `at` with every expert's rows as one matrix's: each of the first `n` columns of `x`,
    /// whose MXFP8 form `act` holds, against all `experts · rows` rows. Over several experts this is the work of a routed
    /// W8A8 tile of 128 columns when every expert has `n` slots, its blocks and the weight bytes they read, but for the
    /// columns, which a route gives each expert anew and this product gives all of them alike.
    pub fn gemm_fp8(
        &self,
        (g32, stream): (&Gemm32Kernels, &CudaStream),
        at: usize,
        (x, act, n): (&DeviceBuffer<f32>, &GemmAct32, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let planes = (self.fp8).planes(at, (self.experts * self.rows, self.k))?;
        g32.enqueue_mxfp8_w8a8(stream, planes.dense(), x, act, n, y)
    }
}

/// Room for [`TWIN_SLOTS`] matrices of `rows × k` as int8 planes, and the launch that makes their columns.
pub struct Int8Arm {
    twin: Int8Twin,
    dims: (usize, usize),
}

impl Int8Arm {
    /// Load-time only. Refused by name on a build without the native tensor-core products.
    pub fn new(gpu: &Gpu, (rows, k): (usize, usize)) -> Result<Int8Arm, GpuError> {
        Ok(Int8Arm {
            twin: Int8Twin::new(gpu, &[(rows * k, scales(rows, k)); TWIN_SLOTS])?,
            dims: (rows, k),
        })
    }

    /// The matrix `w` of type `ty` written at place `at`: one launch.
    pub fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        w: (GgmlType, &DeviceTensor<u32>),
    ) -> Result<(), GpuError> {
        self.twin.write(gpu, at, w, self.dims)
    }

    /// The values of `of`'s matrices written at place `at`, the rows of each below the last's: a launch each.
    pub fn write_values(
        &mut self,
        gpu: &Gpu,
        at: usize,
        of: &[ValueRows<'_>],
    ) -> Result<(), GpuError> {
        self.twin.write_values(gpu, at, of)
    }

    /// Place `at`'s planes as a hyper-connection's down, its inject's rows below it.
    pub fn down(&self, at: usize) -> Result<Int8Down<'_>, GpuError> {
        Ok(Int8Down::new(&self.twin, self.twin.planes(at, self.dims)?))
    }

    /// Place `at`'s planes on the host, and the columns whose codes are `xq` and scales `d`. It waits for the card.
    pub fn host_over(
        &self,
        stream: &CudaStream,
        at: usize,
        (xq, d): (Vec<u32>, Vec<f32>),
    ) -> Result<Int8Host, GpuError> {
        Int8Host::over(stream, self.twin.planes(at, self.dims)?, (xq, d))
    }

    /// The int8 form of the first `n` columns of `x` into `act`: one launch.
    pub fn columns(
        &self,
        stream: &CudaStream,
        (x, n): (&DeviceBuffer<f32>, usize),
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.twin.columns(stream, x, n, act, fault)
    }

    /// The product over place `at` and the first `n` columns of `x`, whose int8 form `act` holds: refused by name where it
    /// does not.
    pub fn gemm<'a>(
        &self,
        stream: &CudaStream,
        at: usize,
        x: (&DeviceBuffer<f32>, usize, &GemmAct32),
        y: impl Into<ProductOut<'a>>,
    ) -> Result<(), GpuError> {
        let planes = self.twin.planes(at, self.dims)?;
        if self.twin.gemm(stream, planes, x, y.into())? {
            return Ok(());
        }
        Err(GpuError::state(
            "Int8Arm::gemm",
            "the int8 form of the columns",
        ))
    }

    /// The order the blocks of every product from here on walk their stages in, and a down's ([`Int8Arm::down`]). Refused
    /// by name on a build without the native tensor-core products.
    pub fn set_walk(&mut self, walk: Int8Walk) -> Result<(), GpuError> {
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.twin.set_walk(walk);
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = walk;
            Err(GpuError::state("Int8Arm::set_walk", NATIVE))
        }
    }

    /// [`Int8Arm::gemm`] in `parts` products, each over its part of the rows' runs into its `n · rows` cells of `y`, as a
    /// hyper-connection's down runs it.
    pub fn gemm_parts(
        &self,
        stream: &CudaStream,
        at: usize,
        (x, n, act): (&DeviceBuffer<f32>, usize, &GemmAct32),
        parts: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Arm::gemm_parts";
        let planes = self.twin.planes(at, self.dims)?;
        let form = (act
            .form_of(MmaForm::Int8, x, n)
            .filter(|_| act.k() == self.dims.1))
        .ok_or_else(|| GpuError::state(WHAT, "the int8 form of the columns"))?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            let x = (&form.words, &form.scales, n);
            self.twin.gemm_parts(stream, planes, x, parts, y)
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, planes, form, parts, y);
            Err(GpuError::state(WHAT, NATIVE))
        }
    }

    /// Place `at`'s planes and the columns' on the host. It waits for the card.
    pub fn host(
        &self,
        stream: &CudaStream,
        at: usize,
        x: (&DeviceBuffer<f32>, usize, &GemmAct32),
    ) -> Result<Int8Host, GpuError> {
        Int8Host::of(stream, self.twin.planes(at, self.dims)?, x)
    }

    /// The blocks made since the last call of this and the outliers' among them, `None` for none. It waits for the card.
    pub fn take_outliers(&self, stream: &CudaStream) -> Result<Option<Outliers>, GpuError> {
        self.twin.take_outliers(stream)
    }
}
