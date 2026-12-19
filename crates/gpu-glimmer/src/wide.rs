//! The dense block's wide arm for a walk of more than one row: the gate, up and down sites as the common gated block
//! ([`site::gated`]) over the walk's rows on a one-expert table, each weight read once for every row. The narrow arm (the
//! step's [`ByName`](bloomery_gpu::site::ByName) gemv, each column the step's one-column launch bit for bit) reads it once a
//! [`BY_NAME_COLS`](bloomery_gpu::site::BY_NAME_COLS) columns and the column cost grows with the rows; the wide arm's rows
//! are not the step's bit for bit (an NVFP4 site's GEMM reads its activation in the native FP4 form on a native build, a
//! K-quant site's the q8_1 blocks of 128 through the grouped GEMM's own sum order).

use bloomery_gpu::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
use bloomery_gpu::kquant::Act;
use bloomery_gpu::site::{
    self, BY_NAME_COLS, Gated, GatedIo, SiteTy, SiteWeight, WideActs, WideKernels, of_resident,
};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::DeviceBuffer;

use crate::body::{Layer, WHAT};

/// The wide arm's tables and activation forms for walks of up to `rows` rows, and each layer's site types.
pub(crate) struct FfnWide {
    gemm: GemmKernels,
    route: GemmRoute,
    /// The forms the gate and up read of the block's normed rows.
    x: WideActs,
    /// The forms the down reads of the SwiGLU's rows.
    h: WideActs,
    /// Each layer's gate, up and down site type, resolved at the load.
    tys: Vec<[SiteTy; 3]>,
    rows: usize,
    hidden: usize,
    ff: usize,
    /// Whether every site's GEMM is the native FP4 product ([`FfnWide::takes`]).
    native: bool,
}

impl FfnWide {
    /// The arm for walks of up to `rows` rows over `layers`' resident sites. Load-time only.
    pub(crate) fn new(
        gpu: &Gpu,
        w: &Weights,
        layers: &[Layer],
        rows: usize,
        (hidden, ff): (usize, usize),
    ) -> Result<FfnWide, GpuError> {
        let stream = gpu.stream();
        let tys = layers
            .iter()
            .map(|l| {
                let ty = |name: &String| {
                    of_resident(w.resident(WHAT, name)?).ok_or_else(|| {
                        GpuError::shape(WHAT, format!("{name}: no site type for its resident form"))
                    })
                };
                Ok([ty(&l.sites[0])?, ty(&l.sites[1])?, ty(&l.sites[2])?])
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let gate_up: Vec<SiteTy> = tys.iter().flat_map(|t| [t[0], t[1]]).collect();
        let down: Vec<SiteTy> = tys.iter().map(|t| t[2]).collect();
        let native = bloomery_gpu::NATIVE_FP4 && tys.iter().flatten().all(|&t| t == SiteTy::Nvfp4);
        Ok(FfnWide {
            gemm: GemmKernels::load(gpu.context())?,
            route: GemmRoute::new(stream, rows, 1)?,
            x: WideActs::new(stream, WideActs::wants_of(&gate_up), rows, hidden)?,
            h: WideActs::new(stream, WideActs::wants_of(&down), rows, ff)?,
            tys,
            rows,
            hidden,
            ff,
            native,
        })
    }

    /// Whether a unit of `m` rows takes this arm: past [`BY_NAME_COLS`] rows always (the gemv reads each weight once
    /// every [`BY_NAME_COLS`] columns), and at two to [`BY_NAME_COLS`] rows where every site's GEMM is the native FP4
    /// product. There the GEMM is the faster ([measured] an NVFP4 block at 8 rows 190 us against the gemv's 304 on the
    /// 5090, the verify 19.50 ms against 25.24); the K-quant GEMM is not (the Q4_K verify 20.52 ms against 19.95 on the
    /// gemv: 11 us a layer slower).
    pub(crate) fn takes(&self, m: usize) -> bool {
        m > BY_NAME_COLS || (m > 1 && self.native)
    }

    /// Device bytes of the table and the forms.
    pub(crate) fn bytes(&self) -> usize {
        self.route.bytes() + self.x.bytes() + self.h.bytes()
    }

    /// The one-expert table for the next walk's `m` rows: one launch a walk, before its first layer, so a captured walk
    /// carries it and a walk of another width that ran between two replays leaves it right.
    pub(crate) fn fill(&mut self, gpu: &Gpu, m: usize) -> Result<(), GpuError> {
        if !(1..=self.rows).contains(&m) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a wide dense block of {m} rows; the arm holds 1..={}",
                    self.rows
                ),
            ));
        }
        let fault = gpu.unlabelled_sink();
        self.gemm
            .enqueue_route_dense(gpu.stream(), m, &mut self.route, fault)
    }

    /// Layer `l`'s block over the `m` rows of `x`: the gate and up GEMMs into `g` and `u`, the SwiGLU into the down's
    /// form, the down GEMM into `y`, token-major as the narrow arm writes them.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the weights, the 32-value kernels, the layer, its sites, the rows and the outputs (rust-quality R8)"
    )]
    pub(crate) fn run(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        g32: &Gemm32Kernels,
        (l, sites): (usize, &[String; 3]),
        (x, m): (&DeviceBuffer<f32>, usize),
        (g, u): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let fault = gpu.layer_sink(l)?;
        let [gate, up, down] = *self.tys.get(l).ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!("layer {l} of a wide arm of {}", self.tys.len()),
            )
        })?;
        let kernels = WideKernels {
            gemm: &self.gemm,
            g32: Some(g32),
        };
        self.x.quantize(gpu, &kernels, fault, x, m, &[gate, up])?;
        let block = Gated {
            w,
            route: &self.route,
            gate: (gate, SiteWeight::Resident(&sites[0])),
            up: (up, SiteWeight::Resident(&sites[1])),
            down: (down, SiteWeight::Resident(&sites[2])),
            ff: self.ff,
            hidden: self.hidden,
            rule: Act::SiluMul,
            input: GemmInput::PerSlot,
        };
        let input = self.x.input(x);
        let io = GatedIo {
            x: &input,
            gate: g,
            up: u,
            rows: self.h.swiglu_rows(),
            y,
        };
        site::gated(gpu, &kernels, &block, (m, m), io, fault)
    }
}
