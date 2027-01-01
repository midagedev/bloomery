//! A kernel bench's door to the matrices the card writes anew ([`StackTwin`], [`Fp8Twin`]) and to the products over them:
//! `gate_gemm --bench-kernels --bench-arm twin` prices a write and a product beside the file type's own GEMM. No model
//! reads through it.

use super::fp8::Fp8Twin;
use super::stack::StackTwin;
use crate::gemm::{Gemm32Args, Gemm32Kernels, GemmAct32, GemmInput, GemmRoute};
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
