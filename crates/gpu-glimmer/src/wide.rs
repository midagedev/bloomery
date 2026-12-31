//! The dense block's wide arm for a walk of more than one row: the gate, up and down sites as the common gated block
//! ([`site::gated`]) over the walk's rows on a one-expert table, each weight read once for every row. The narrow arm (the
//! step's [`ByName`](bloomery_gpu::site::ByName) gemv, each column the step's one-column launch bit for bit) reads it once a
//! [`BY_NAME_COLS`](bloomery_gpu::site::BY_NAME_COLS) columns and the column cost grows with the rows; the wide arm's rows
//! are not the step's bit for bit (an NVFP4 site's GEMM reads its activation in the native FP4 form on a native build, a
//! K-quant site's the q8_1 blocks of 128 through the grouped GEMM's own sum order). At a verify's 2..=[`A16_COLS`] rows
//! on a load whose every dense site has a BF16 entry ([`site::a16_fits`]) the three products read the rows as BF16 instead,
//! each weight once for all of them ([`site::gated_w4a16`]).

use bloomery_gpu::gemm::{
    BlockOrder, Gemm32Kernels, GemmAct32, GemmInput, GemmKernels, GemmRoute, Nvfp4Twin,
};
use bloomery_gpu::kquant::Act;
use bloomery_gpu::raw_a16::A16_COLS;
use bloomery_gpu::site::{
    self, BY_NAME_COLS, ByNameKernels, Gated, GatedIo, SiteTy, SiteWeight, SwigluRows, TwinBlock,
    WideActs, WideForms, WideKernels, of_resident,
};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::DeviceBuffer;

use crate::body::{Layer, WHAT};

/// How the wide arm runs a block's gate, up and SwiGLU at the rows its BF16 stage does not take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseArm {
    /// The gate GEMM, the up GEMM and the SwiGLU with the down's quantizer, one launch each.
    #[default]
    Split,
    /// The one NVFP4 launch that stores the down's FP4 columns alone
    /// ([`Gemm32Kernels::enqueue_gate_up_fused32`]), its blocks in this order.
    Fused(BlockOrder),
}

impl DenseArm {
    /// `BLOOMERY_PASS_MLP`'s word for the arm.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            DenseArm::Split => "split",
            DenseArm::Fused(BlockOrder::Rows) => "fused",
            DenseArm::Fused(BlockOrder::Tiles) => "fused-tiles",
        }
    }
}

/// The wide arm's tables and activation forms for walks of up to `rows` rows, and each layer's site types.
pub(crate) struct FfnWide {
    gemm: GemmKernels,
    route: GemmRoute,
    /// The forms the gate and up read of the block's normed rows.
    x: WideActs,
    /// The forms the down reads of the SwiGLU's rows.
    h: WideActs,
    /// The down's FP4 columns as the fused gate and up launch writes them, where every site is NVFP4 on a build that
    /// has the launch.
    fused: Option<GemmAct32>,
    /// The arm of the walks the BF16 stage does not take ([`FfnWide::set_arm`]).
    arm: DenseArm,
    /// The fused launches since the last [`FfnWide::take_runs_fused`].
    runs_fused: u64,
    /// The rows whose normed columns `x` already holds for the next block ([`FfnWide::joined_input`]), 0 for none.
    staged: usize,
    /// The joined norm launches of the walks since the last [`FfnWide::take_runs_joined`], the attention's among them.
    pub(crate) runs_joined: u64,
    /// Each layer's gate, up and down site type, resolved at the load.
    tys: Vec<[SiteTy; 3]>,
    rows: usize,
    hidden: usize,
    ff: usize,
    /// Whether every site's GEMM is the native FP4 product ([`FfnWide::takes`]).
    native: bool,
    /// The BF16 arm's stage ([`FfnWide::stage_words`]), where [`FfnWide::reads_bf16`] holds every layer: walks of
    /// 2..=[`A16_COLS`] rows take it.
    w4a16: Option<DeviceBuffer<f32>>,
    /// The W4A16 arm's layer runs since the last [`FfnWide::take_runs_w4a16`].
    runs_w4a16: u64,
    /// The NVFP4 twin of the low-bit sites, on an arm that reads every site as NVFP4 ([`FfnWide::over_twin`]): a slot a
    /// site of a block on the split launches, which `gated` reads together, else two.
    twin: Option<Nvfp4Twin>,
}

impl FfnWide {
    /// The arm for walks of up to `rows` rows over `layers`' resident sites. Load-time only.
    pub(crate) fn new(
        gpu: &Gpu,
        w: &Weights,
        layers: &[Layer],
        (rows, ff_rows): (usize, usize),
        (hidden, ff): (usize, usize),
    ) -> Result<FfnWide, GpuError> {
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
        FfnWide::over(gpu, (tys, true), (rows, ff_rows), (hidden, ff))
    }

    /// The arm for units of [`TWIN_ROWS`](bloomery_gpu::gemm::TWIN_ROWS) to `rows` rows that reads every site as
    /// NVFP4: a low-bit one's planes written into the twin before its product. At `ff_rows` 0 it runs the fused launch
    /// alone ([`site::gated_twin`]), the gate's planes and the down's in one slot, the up's in another. Else it holds
    /// that many gate, up and SwiGLU rows and runs the split launches over 8-bit rows, a slot a site. Load-time only.
    /// Refused by name: a site with no twin that is not NVFP4, layers whose every site is, and, at `ff_rows` 0, a width
    /// the fused launch does not take.
    pub(crate) fn over_twin(
        gpu: &Gpu,
        w: &Weights,
        layers: &[Layer],
        (rows, ff_rows): (usize, usize),
        (hidden, ff): (usize, usize),
    ) -> Result<FfnWide, GpuError> {
        let fused = ff_rows == 0;
        let mut slots = [Vec::new(), Vec::new(), Vec::new()];
        for l in layers {
            let down = if fused { 0 } else { 2 };
            for (name, slot) in l.sites.iter().zip([0, 1, down]) {
                if of_resident(w.resident(WHAT, name)?) != Some(SiteTy::Nvfp4) {
                    slots[slot].push(name.as_str());
                }
            }
        }
        let twin = Nvfp4Twin::new(gpu, w, &slots)?;
        let tys = vec![[SiteTy::Nvfp4; 3]; layers.len()];
        let mut arm = FfnWide::over(gpu, (tys, fused), (rows, ff_rows), (hidden, ff))?;
        if fused && arm.fused.is_none() {
            return Err(GpuError::shape(
                WHAT,
                format!("a dense block of {ff} values: the fused gate and up does not take it"),
            ));
        }
        arm.twin = Some(twin);
        Ok(arm)
    }

    /// The arm over layers of site types `tys`: the split launches' SwiGLU rows for `ff_rows` rows, none at 0. Not
    /// `fp4`: NVFP4 sites read 8-bit rows, and the arm takes no unit of a verify's rows.
    fn over(
        gpu: &Gpu,
        (tys, fp4): (Vec<[SiteTy; 3]>, bool),
        (rows, ff_rows): (usize, usize),
        (hidden, ff): (usize, usize),
    ) -> Result<FfnWide, GpuError> {
        let stream = gpu.stream();
        let gate_up: Vec<SiteTy> = tys.iter().flat_map(|t| [t[0], t[1]]).collect();
        let down: Vec<SiteTy> = tys.iter().map(|t| t[2]).collect();
        let native =
            fp4 && bloomery_gpu::NATIVE_FP4 && tys.iter().flatten().all(|&t| t == SiteTy::Nvfp4);
        let wants = |tys: &[SiteTy]| {
            let want = WideActs::wants_of(tys);
            WideForms {
                fp4: want.fp4 && fp4,
                ..want
            }
        };
        // No stage where the arm holds no split rows ([`FfnWide::over_twin`]): its units are longer than the stage's, and
        // its types are the twin's, not those of the bytes the stage's entries read.
        let w4a16 =
            (fp4 && ff_rows > 0 && tys.iter().all(|&t| FfnWide::reads_bf16(t, (hidden, ff))))
                .then(|| DeviceBuffer::zeroed(stream, FfnWide::stage_words(rows, (hidden, ff))))
                .transpose()?;
        let fused = (native && Gemm32Kernels::gate_up_fused_takes(ff, BlockOrder::Tiles))
            .then(|| GemmAct32::new_gate_up_output(stream, rows, ff))
            .transpose()?;
        Ok(FfnWide {
            fused,
            arm: DenseArm::Split,
            runs_fused: 0,
            staged: 0,
            runs_joined: 0,
            gemm: GemmKernels::load(gpu.context())?,
            route: GemmRoute::new(stream, rows, 1)?,
            x: WideActs::new(stream, wants(&gate_up), rows, hidden)?,
            h: if ff_rows > 0 {
                WideActs::new(stream, wants(&down), ff_rows, ff)?
            } else {
                WideActs::new(stream, WideForms::NONE, 1, ff)?
            },
            tys,
            rows,
            hidden,
            ff,
            native,
            w4a16,
            runs_w4a16: 0,
            twin: None,
        })
    }

    /// Whether a block of gate, up and down types `tys` runs on BF16 rows: each site's own entry reads them
    /// ([`site::a16_fits`]), a Q8_0 site aside, which stays on its GEMM.
    fn reads_bf16([gate, up, down]: [SiteTy; 3], (hidden, ff): (usize, usize)) -> bool {
        [(gate, hidden), (up, hidden), (down, ff)]
            .into_iter()
            .all(|(ty, k)| ty != SiteTy::Q8_0 && site::a16_fits(ty, k))
    }

    /// From here on the low-bit sites of a long unit read rows rounded to FP4 ([`WideActs::read_as_fp4`]). Load-time
    /// only.
    pub(crate) fn read_as_fp4(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.x.read_as_fp4(gpu)?;
        self.h.read_as_fp4(gpu)
    }

    /// Exchange the first layer's site types: the walk of one layer that is not the arm's own
    /// ([`crate::stream`]) runs as its layer 0.
    pub(crate) fn set_first(&mut self, tys: [SiteTy; 3]) -> [SiteTy; 3] {
        std::mem::replace(&mut self.tys[0], tys)
    }

    /// The words of the W4A16 arm's BF16 stage for walks of up to `rows` rows: the pairs of the
    /// wider input at the arm's most rows.
    pub(crate) fn stage_words(rows: usize, (hidden, ff): (usize, usize)) -> usize {
        rows.min(A16_COLS) * hidden.max(ff) / 2
    }

    /// Whether a unit of `m` rows takes this arm: past [`BY_NAME_COLS`] rows always (the gemv reads each weight once
    /// every [`BY_NAME_COLS`] columns), and at two to [`BY_NAME_COLS`] rows where every site's GEMM is the native FP4
    /// product or the arm holds the BF16 stage.
    pub(crate) fn takes(&self, m: usize) -> bool {
        m > BY_NAME_COLS || (m > 1 && (self.native || self.w4a16.is_some()))
    }

    /// Whether layer `l`'s block over a walk of `m` rows runs on the BF16 stage.
    pub(crate) fn has_w4a16(&self, l: usize, m: usize) -> bool {
        self.w4a16.is_some()
            && (2..=A16_COLS).contains(&m)
            && (self.tys.get(l)).is_some_and(|&t| FfnWide::reads_bf16(t, (self.hidden, self.ff)))
    }

    /// Writable W4A16 BF16 stage buffer, when allocated, for a fused
    /// `gated_join_rms_bf16` preceding this dense block.
    pub(crate) fn w4a16_stage_mut(&mut self) -> Option<&mut DeviceBuffer<f32>> {
        self.w4a16.as_mut()
    }

    /// Run layer `l`'s W4A16 dense block when `self.w4a16` already holds the `m`
    /// normed rows as BF16 pairs (written by `gated_join_rms_bf16`): the launches
    /// [`site::gated_w4a16_bf16`] makes of the layer's types.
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
            .as_mut()
            .ok_or_else(|| GpuError::shape(WHAT, "run_bf16_ready without W4A16 stage"))?;
        site::gated_w4a16_bf16(
            gpu,
            by_k,
            site::GatedW4Bf16Args {
                w,
                sites: [(gate, &sites[0]), (up, &sites[1]), (down, &sites[2])],
                act: Act::SiluMul,
                stage,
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

    /// Whether the arm can run `arm`: the fused launch where its scratch is held and it takes the block's width in that
    /// order.
    pub(crate) fn holds(&self, arm: DenseArm) -> bool {
        match arm {
            DenseArm::Split => self.twin.is_none() || self.fused.is_none(),
            DenseArm::Fused(order) => {
                self.fused.is_some() && Gemm32Kernels::gate_up_fused_takes(self.ff, order)
            }
        }
    }

    /// Whether every layer's gate and up read columns a joined norm launch can write ([`FfnWide::joined_input`]).
    pub(crate) fn joins(&self) -> bool {
        self.native && self.x.q32.as_ref().is_some_and(Gemm32Kernels::joins_into)
    }

    /// The arm of the walks from here on.
    pub(crate) fn set_arm(&mut self, arm: DenseArm) {
        self.arm = arm;
    }

    /// The layer runs through the fused gate and up launch since the last call, zeroed: a gate's proof the arm ran.
    pub(crate) fn take_runs_fused(&mut self) -> u64 {
        std::mem::take(&mut self.runs_fused)
    }

    /// The columns layer `l`'s gate and up read of its normed rows, for the launch that ends its attention to write
    /// (`Gemm32Kernels::enqueue_gated_join_rms32`) over a walk of `m` rows; the block's norm and quantizer then run nothing.
    /// `None`: a walk of up to [`BY_NAME_COLS`] rows, one the block's BF16 stage takes, and sites `WideActs::joined` does
    /// not take.
    pub(crate) fn joined_input(&mut self, l: usize, m: usize) -> Option<&mut GemmAct32> {
        let &[gate, up, _] = self.tys.get(l)?;
        if m <= BY_NAME_COLS || self.has_w4a16(l, m) {
            return None;
        }
        let act = self.x.joined(&[gate, up])?;
        self.staged = m;
        self.runs_joined += 1;
        Some(act)
    }

    /// Whether the next block's normed columns of `m` rows are staged ([`FfnWide::joined_input`]).
    pub(crate) fn staged(&self, m: usize) -> bool {
        self.staged == m
    }

    /// Forget columns staged for a block that never ran: a walk calls it before its first layer.
    pub(crate) fn clear_joined(&mut self) {
        self.staged = 0;
    }

    /// The joined norm launches since the last call, zeroed: a gate's proof they ran.
    pub(crate) fn take_runs_joined(&mut self) -> u64 {
        std::mem::take(&mut self.runs_joined)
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
            + self.fused.as_ref().map_or(0, GemmAct32::bytes)
            + self.w4a16.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.twin.as_ref().map_or(0, Nvfp4Twin::bytes)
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
    /// form, the down GEMM into `y`, token-major as the narrow arm writes them; under [`DenseArm::Fused`] the first three as
    /// one launch, `g` and `u` left unwritten. At 2..=[`A16_COLS`] rows of an arm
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
        // A streamed layer ([`FfnWide::set_first`]) may be of a type the stage's entries do not read.
        if self.has_w4a16(l, m)
            && let Some(stage) = self.w4a16.as_mut()
        {
            site::gated_w4a16(
                gpu,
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
        if std::mem::take(&mut self.staged) != m {
            self.x.quantize(gpu, &kernels, fault, x, m, &[gate, up])?;
        }
        if let (Some(twin), Some(act)) = (self.twin.as_mut(), self.fused.as_mut()) {
            let DenseArm::Fused(order) = self.arm else {
                return Err(GpuError::shape(
                    WHAT,
                    "the split launches over the NVFP4 twin a fused arm's block takes turns in",
                ));
            };
            self.runs_fused += 1;
            let block = TwinBlock {
                w,
                route: &self.route,
                sites: sites.each_ref().map(String::as_str),
                ff: self.ff,
                hidden: self.hidden,
            };
            let input = self.x.input(x);
            return site::gated_twin(
                gpu,
                &kernels,
                (&block, twin),
                (&input, m),
                (act, order),
                y,
                fault,
            );
        }
        if let Some(twin) = self.twin.as_mut() {
            for name in sites {
                if twin.holds(name) {
                    twin.write(gpu, w, name)?;
                }
            }
        }
        let of = |name| match &self.twin {
            Some(twin) => SiteWeight::of_twin(name, twin),
            None => SiteWeight::Resident(name),
        };
        let block = Gated {
            w,
            route: &self.route,
            gate: (gate, of(&sites[0])),
            up: (up, of(&sites[1])),
            down: (down, of(&sites[2])),
            ff: self.ff,
            hidden: self.hidden,
            rule: Act::SiluMul,
            input: GemmInput::PerSlot,
        };
        let input = self.x.input(x);
        // A streamed layer ([`FfnWide::set_first`]) may be of another type than the arm's own: it runs split.
        let nvfp4 = [gate, up, down] == [SiteTy::Nvfp4; 3];
        let rows = match self.arm {
            DenseArm::Fused(order) if nvfp4 => {
                self.runs_fused += 1;
                let act = self.fused.as_mut().ok_or_else(|| {
                    GpuError::shape(WHAT, "the fused gate and up on an arm without its scratch")
                })?;
                SwigluRows::fused(act, order)
            }
            _ => self.h.swiglu_rows(),
        };
        let io = GatedIo {
            x: &input,
            gate: g,
            up: u,
            rows,
            y,
        };
        site::gated(gpu, &kernels, &block, (m, m), io, fault)
    }
}
