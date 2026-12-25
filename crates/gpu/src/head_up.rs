//! `attn_v_b` of a latent attention, each head's latent output up-projected to its values, read as
//! the file holds it: Q8_0 planes, which the per-head q8_0 gemvs run
//! (`model::StepKernels::enqueue_q8_0_gemv_heads` and its many-column form in `q8f32.rs`), or a
//! stack whose experts are the heads, which the down `_sel` launch of its type runs over one q8_1
//! column a head ([`HeadUpKernels::enqueue`]). Which types are which is the kernel table's
//! ([`placement::kernels::heads`](::model::placement::kernels::heads)).

use ::model::placement::kernels::heads::{SelUp, UpProj, v_b};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;

use crate::kquant::SelDown;
use crate::q6k_sel::Q6kSelKernels;
use crate::quant_sel::QuantSelKernels;
use crate::tensor::DeviceTensor;
use crate::weights::{DevWeight, Weights};
use crate::{FaultSink, Gpu, GpuError, Q8Act};

const WHAT: &str = "head up-projection";

/// A resident `attn_v_b`, by how it is read.
pub enum HeadUp {
    /// Q8_0 planes, by name.
    Planes(String),
    /// A stack of the heads.
    Sel(HeadStack),
}

/// An `attn_v_b` the down `_sel` launch of `family` reads, the heads its experts.
pub struct HeadStack {
    name: String,
    ty: GgmlType,
    family: SelUp,
}

impl HeadUp {
    /// The tensor `name` of file type `ty`, resident in `w` as `rows` rows of `k` values. A type no
    /// launch reads, a tensor that is not resident and one of another shape are refused by name.
    pub fn of(
        w: &Weights,
        name: String,
        ty: GgmlType,
        (rows, k): (usize, usize),
    ) -> Result<HeadUp, GpuError> {
        let read = v_b(&name, ty).map_err(|e| GpuError::shape(WHAT, e))?;
        match (read, w.resident(WHAT, &name)?) {
            (UpProj::Planes, DevWeight::Q8_0 { d, .. })
                if d.rows() == rows && d.cols() * 32 == k =>
            {
                Ok(HeadUp::Planes(name))
            }
            (UpProj::Sel(family), DevWeight::KQuant { ty, w, k: got })
                if w.rows() == rows && *got == k =>
            {
                Ok(HeadUp::Sel(HeadStack {
                    ty: *ty,
                    name,
                    family,
                }))
            }
            _ => Err(GpuError::shape(
                WHAT,
                format!("{name} is not a resident {ty} weight of {rows} rows of {k} values"),
            )),
        }
    }
}

/// The columns a [`HeadStack`] is read over: each head's latent output of up to `rows` rows as q8_1,
/// and the head each column is of.
pub struct HeadCols {
    act: Q8Act,
    ids: DeviceBuffer<u32>,
    heads: usize,
}

impl HeadCols {
    /// Load-time only.
    pub fn new(
        stream: &CudaStream,
        (rows, heads, latent): (usize, usize, usize),
    ) -> Result<HeadCols, GpuError> {
        let ids: Vec<u32> = (0..rows).flat_map(|_| 0..heads as u32).collect();
        Ok(HeadCols {
            act: Q8Act::with_slots(stream, rows * heads, latent)?,
            ids: DeviceBuffer::from_host(stream, &ids)?,
            heads,
        })
    }

    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.act.device_bytes() + self.ids.num_bytes()
    }
}

/// The `_sel` launchers beyond the `Gpu`'s own.
pub struct HeadUpKernels {
    iq: QuantSelKernels,
    q6: Q6kSelKernels,
}

impl HeadUpKernels {
    pub fn load(gpu: &Gpu) -> Result<HeadUpKernels, GpuError> {
        let ctx = gpu.context();
        Ok(HeadUpKernels {
            iq: QuantSelKernels::load(ctx, gpu.fault_word())?,
            q6: Q6kSelKernels::load(ctx, gpu.fault_word())?,
        })
    }

    /// The heads' latent outputs `x` of `rows` rows, `[rows × heads × latent]`, up-projected through
    /// `stack` into `y`, `[rows × heads × head_v]`, for layer `layer`. `x` fills `cols`, whose rows
    /// past `rows` no launch reads. Asynchronous, allocation-free.
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        (w, stack): (&Weights, &HeadStack),
        cols: &mut HeadCols,
        (x, rows, head_v, layer): (&DeviceBuffer<f32>, usize, usize, usize),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        gpu.enqueue_quantize_q8_1_layer(x, &mut cols.act, layer)?;
        let down = SelDown {
            w: words(w, &stack.name)?,
            act: &cols.act,
            sel: &cols.ids,
            n_slots: rows * cols.heads,
            rows_per_expert: head_v,
        };
        let stream = gpu.stream();
        match stack.family {
            SelUp::Q4k => gpu.q4k_sel().enqueue_gemv_q4k_sel(
                stream,
                down.w,
                down.act,
                down.sel,
                down.n_slots,
                down.rows_per_expert,
                y,
            ),
            SelUp::Q5k => self.iq.enqueue_gemv_q5k_sel(stream, &down, fault, y),
            SelUp::Q6k => self.q6.enqueue_gemv_q6k_sel(
                stream,
                down.w,
                down.act,
                down.sel,
                down.n_slots,
                down.rows_per_expert,
                y,
            ),
            SelUp::IQuant => self.iq.enqueue_gemv_sel(stream, stack.ty, &down, fault, y),
        }
    }
}

fn words<'w>(w: &'w Weights, name: &str) -> Result<&'w DeviceTensor<u32>, GpuError> {
    match w.resident(WHAT, name)? {
        DevWeight::KQuant { w, .. } => Ok(w),
        _ => Err(GpuError::tensor(WHAT, name, "a stack in the file's blocks")),
    }
}
