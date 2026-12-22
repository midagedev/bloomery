//! The dense block's wide arm for a walk of more than one row: the gate, up and down sites as the common gated block
//! ([`site::gated`]) over the walk's rows on a one-expert table, each weight read once for every row. The narrow arm (the
//! step's [`ByName`](bloomery_gpu::site::ByName) gemv, each column the step's one-column launch bit for bit) reads it once a
//! [`BY_NAME_COLS`](bloomery_gpu::site::BY_NAME_COLS) columns and the column cost grows with the rows; the wide arm's rows
//! are not the step's bit for bit (an NVFP4 site's GEMM reads its activation in the native FP4 form on a native build, a
//! K-quant site's the q8_1 blocks of 128 through the grouped GEMM's own sum order). At a verify's 2..=`BY_NAME_COLS` rows
//! on a load whose dense sites are all NVFP4 the three products read the rows as BF16 instead ([`site::gated_w4a16`]).

use bloomery_gpu::gemm::{Gemm32Kernels, GemmInput, GemmKernels, GemmRoute};
use bloomery_gpu::kquant::Act;
use bloomery_gpu::site::{
    self, BY_NAME_COLS, ByNameKernels, Gated, GatedIo, SiteTy, SiteWeight, WideActs, WideKernels,
    of_resident,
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
    /// The W4A16 arm's BF16 stage ([`FfnWide::stage_words`]), where every site is NVFP4 at widths
    /// of whole 128-value steps: walks of 2..=[`BY_NAME_COLS`] rows take it.
    w4a16: Option<DeviceBuffer<f32>>,
    /// The W4A16 arm's layer runs since the last [`FfnWide::take_runs_w4a16`].
    runs_w4a16: u64,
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
        let all: Vec<SiteTy> = tys.iter().flatten().copied().collect();
        let w4a16 = (site::w4a16_fits(&all, hidden) && site::w4a16_fits(&all, ff))
            .then(|| DeviceBuffer::zeroed(stream, FfnWide::stage_words(rows, (hidden, ff))))
            .transpose()?;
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
            w4a16,
            runs_w4a16: 0,
        })
    }

    /// Exchange the first layer's site types: the walk of one layer that is not the arm's own
    /// ([`crate::stream`]) runs as its layer 0.
    pub(crate) fn set_first(&mut self, tys: [SiteTy; 3]) -> [SiteTy; 3] {
        std::mem::replace(&mut self.tys[0], tys)
    }

    /// The words of the W4A16 arm's BF16 stage for walks of up to `rows` rows: the pairs of the
    /// wider input at the arm's most rows.
    pub(crate) fn stage_words(rows: usize, (hidden, ff): (usize, usize)) -> usize {
        rows.min(BY_NAME_COLS) * hidden.max(ff) / 2
    }

    /// Whether a unit of `m` rows takes this arm: past [`BY_NAME_COLS`] rows always (the gemv reads each weight once
    /// every [`BY_NAME_COLS`] columns), and at two to [`BY_NAME_COLS`] rows where every site's GEMM is the native FP4
    /// product or the arm holds a W4A16 BF16 stage (NVFP4 or Q4_K).
    pub(crate) fn takes(&self, m: usize) -> bool {
        m > BY_NAME_COLS || (m > 1 && (self.native || self.w4a16.is_some()))
    }

    /// Whether a walk of `m` rows takes the W4A16 BF16 stage on this arm.
    pub(crate) fn has_w4a16(&self, m: usize) -> bool {
        self.w4a16.is_some() && (2..=BY_NAME_COLS).contains(&m)
    }

    /// Writable W4A16 BF16 stage buffer, when allocated, for a fused
    /// `gated_join_rms_bf16` preceding this dense block.
    pub(crate) fn w4a16_stage_mut(&mut self) -> Option<&mut DeviceBuffer<f32>> {
        self.w4a16.as_mut()
    }

    /// Run layer `l`'s W4A16 dense block when `self.w4a16` already holds the `m`
    /// normed rows as BF16 pairs (written by `gated_join_rms_bf16`): only 2
    /// launches (`*_w4a16_gate_up_act_bf16` + `*_w4a16` down).
    pub(crate) fn run_bf16_ready(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        by_k: &ByNameKernels,
        (l, sites): (usize, &[String; 3]),
        m: usize,
        (g, u, y): (
            &mut DeviceBuffer<f32>,
            &mut DeviceBuffer<f32>,
            &mut DeviceBuffer<f32>,
        ),
    ) -> Result<(), GpuError> {
        let fault = gpu.layer_sink(l)?;
        let [gate, up, down] = *self.tys.get(l).ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!("layer {l} of a wide arm of {}", self.tys.len()),
            )
        })?;
        let stage = self
            .w4a16
            .as_ref()
            .ok_or_else(|| GpuError::shape(WHAT, "run_bf16_ready without W4A16 stage"))?;
        site::gated_w4a16_bf16(
            gpu.stream(),
            by_k,
            site::GatedW4Bf16Args {
                w,
                sites: [(gate, &sites[0]), (up, &sites[1]), (down, &sites[2])],
                act: Act::SiluMul,
                xb: stage,
                m,
                hidden: self.hidden,
                ff: self.ff,
                g,
                u,
                y,
                fault,
            },
        )?;
        self.runs_w4a16 += 1;
        Ok(())
    }

    /// The W4A16 arm's layer runs enqueued since the last call, zeroed: a gate's proof the arm ran.
    pub(crate) fn take_runs_w4a16(&mut self) -> u64 {
        std::mem::take(&mut self.runs_w4a16)
    }

    /// Device bytes of the table and the forms.
    pub(crate) fn bytes(&self) -> usize {
        self.route.bytes()
            + self.x.bytes()
            + self.h.bytes()
            + self.w4a16.as_ref().map_or(0, DeviceBuffer::num_bytes)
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
    /// form, the down GEMM into `y`, token-major as the narrow arm writes them. At 2..=[`BY_NAME_COLS`] rows of an arm
    /// with a BF16 stage the three products are W4A16 ([`site::gated_w4a16`]: [measured, RTX 5090, 8 rows] the block
    /// 150.3 us against the W4A4 tile's 188.7, and 177.4 with its down split over K; `docs/cards/g5fverify-mlpw4.card`).
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the weights, the 32-value kernels, the layer, its sites, the rows and the outputs (rust-quality R8)"
    )]
    pub(crate) fn run(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (g32, by_k): (&Gemm32Kernels, &ByNameKernels),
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
        if let Some(stage) = self.w4a16.as_mut()
            && (2..=BY_NAME_COLS).contains(&m)
        {
            site::gated_w4a16(
                gpu.stream(),
                by_k,
                (
                    w,
                    [(gate, &sites[0]), (up, &sites[1]), (down, &sites[2])],
                    Act::SiluMul,
                ),
                (x, m),
                (self.hidden, self.ff),
                (g, u, stage, y),
                fault,
            )?;
            self.runs_w4a16 += 1;
            return Ok(());
        }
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
