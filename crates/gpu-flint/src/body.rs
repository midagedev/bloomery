//! Checked load, sequence ownership and common model seam for the head128
//! sink/SWA program: Flint's files and K-EXAONE's `exaone-moe` ones run this
//! one body, every difference a plan value read from the description (windows,
//! rope, dense lead, clamps, widths) beside the router instance `R`, the one
//! compiled piece, which the file's router shape picks at the load
//! (`place::router_row_of`).

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::attention_h128::{Binding, Cache, Kernels, Scratch as AttnScratch};
use bloomery_gpu::card_experts::CardFamily;
use bloomery_gpu::card_leg::ExpertInput;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::leg_tier::{Hang, LegOpen};
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencyGlue, ResidencySpec, hosted_stacks};
use bloomery_gpu::host::tier::TierOpen;
use bloomery_gpu::hybrid::{Chain, HostResidency, Hybrid, SlotMap};
use bloomery_gpu::model::{
    CardBytes, ChainBody, HostServed, Rollback, Slots, StepMode, hosted_hybrid_tiered,
    refuse_reserve_past, refuse_scratch_past, stage_run,
};
use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, GpuModel};
use bloomery_gpu_deepseek41::prompt_walk::{self, BatchBufs};
use bloomery_gpu_deepseek41::shared_routed::{FfnConfig, ResidualOrder, Routed, RoutedDims};
use bloomery_levers::HostCfg;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::flint::host;
use model::arch::flint::place::{self, MoeWidths, PlanInputs};
use model::arch::kv_quant::KvPair;
use model::arch::names;
use model::embed::EmbedTable;
use model::placement::Plan;
use model::placement::accepts::Program;
use runtime::layer::{Layer, MixerKind, ResidualKind, hosted};

use crate::draft::Draft;

pub(crate) const WHAT: &str = "flint Body";

/// The rows a verify pass holds in flight: the step's and one drafted row. The routed block's step
/// buffers, the host boundary and the expert tier's page are made for this many rows.
pub const PASS_ROWS: usize = 2;

/// Flint's compiled router: the floor-normalized 256/top-6 instance
/// (`gpu/src/route_body.rs sigmoid_floor_256_6`).
pub type FlintRouter = bloomery_gpu::route_body::sigmoid_floor_256_6::RouterKernels;
/// K-EXAONE's: the biased selected-sum 256/top-8 instance
/// (`gpu-deepseek41/src/router.rs mimo2`).
pub type ExaoneRouter = bloomery_gpu_deepseek41::router::mimo2::RouterKernels;

/// The body over the router `R`, the one compiled piece: Flint's files load
/// [`Body`] (`FlintBody<FlintRouter>`), K-EXAONE's [`ExaoneBody`]. Weights,
/// kernels and scratch belong to the load; only caches and their high-water
/// mark belong to a sequence.
pub struct FlintBody<R: RouterEntry = FlintRouter> {
    pub(crate) shell: TierShell<HostRun>,
    pub(crate) cfg: Vec<Layer>,
    pub(crate) bindings: Vec<Binding>,
    pub(crate) stores: Vec<Cache>,
    pub(crate) k: Kernels,
    pub(crate) attention: AttnScratch,
    pub(crate) batch_attention: AttnScratch,
    pub(crate) s: StepRows,
    /// The step rows of rows 1.. of a verify pass ([`PASS_ROWS`] less the step's: one of them): each row's running
    /// row, its normed and delta rows and its position words.
    pub(crate) rows: Vec<StepRows>,
    pub(crate) rope: RopeRows,
    pub(crate) ffn: Routed<R>,
    pub(crate) units: BatchBufs,
    /// The MTP layer, on a load that opened it ([`FlintBody::open_placed_slots_drafted`]).
    pub(crate) draft: Option<Draft>,
    pub(crate) embed: EmbedTable,
    row: bloomery_gpu::PinnedStage<f32>,
    pub(crate) slots: Arc<DeviceTensor<u32>>,
    pub(crate) at: u32,
    pub(crate) ctx: usize,
    pub(crate) hidden: usize,
    eps: f32,
    slots_planned: usize,
    slots_made: usize,
    prompt_reserve: u64,
    full_kv: KvPair,
}

/// Flint's file's body: the floor-normalized top-six router.
pub type Body = FlintBody;
/// K-EXAONE's file's body: the biased top-eight router.
pub type ExaoneBody = FlintBody<ExaoneRouter>;

pub type FlintModel = GpuModel<Body>;
/// K-EXAONE's model: the body over its router instance.
pub type ExaoneModel = GpuModel<ExaoneBody>;
pub(crate) type FfnBody<R> = Routed<R>;

/// The per-replay position. The embedding row is staged before refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepInput {
    pub pos: u32,
}

pub(crate) struct StepRows {
    pub x: DeviceBuffer<f32>,
    pub x1: DeviceBuffer<f32>,
    pub xn: DeviceBuffer<f32>,
    pub delta: DeviceBuffer<f32>,
    pub pos: DeviceBuffer<u32>,
    pub n_keys: DeviceBuffer<u32>,
}

impl StepRows {
    fn new(stream: &CudaStream, hidden: usize) -> Result<Self, GpuError> {
        Ok(Self {
            x: DeviceBuffer::zeroed(stream, hidden)?,
            x1: DeviceBuffer::zeroed(stream, hidden)?,
            xn: DeviceBuffer::zeroed(stream, hidden)?,
            delta: DeviceBuffer::zeroed(stream, hidden)?,
            pos: DeviceBuffer::zeroed(stream, 1)?,
            n_keys: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.x, &self.x1, &self.xn, &self.delta]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + self.pos.num_bytes()
            + self.n_keys.num_bytes()
    }
}

impl<R: RouterEntry> FlintBody<R> {
    #[allow(
        clippy::too_many_arguments,
        reason = "the checked placed load's disjoint common loader parts"
    )]
    fn load(
        gpu: &Gpu,
        file: &Arc<Split>,
        w: &Weights,
        (plan, inputs, card): (&Plan<'_>, &PlanInputs, usize),
        host_cfg: HostCfg,
        (set, glue): (HostResidency, ResidencyGlue),
        (tiers, seqs): (&[TierOpen], NonZeroUsize),
        draft: bool,
    ) -> Result<Self, GpuError> {
        gpu.context().bind_to_thread()?;
        let spec = &inputs.spec;
        let MoeWidths {
            experts,
            used,
            expert_ff,
            ..
        } = inputs.hp;
        let (layers, ctx) = stage_run(WHAT, plan, card, spec.layers.len())?;
        let hidden = spec.hidden as usize;
        let cfg: Vec<_> = spec.layers.iter().map(Layer::of).collect();
        for (l, kind) in cfg.iter().enumerate() {
            if kind.mixer != MixerKind::Gqa || kind.residual != ResidualKind::Plain {
                return Err(shape(format!(
                    "layer {l}: {kind:?}, not plain-residual GQA"
                )));
            }
        }
        let run = hosted(&spec.layers).map_err(|e| shape(e.to_string()))?;
        let tier_cards: Vec<_> = tiers.iter().map(|t| t.card).collect();
        let map = SlotMap::of_plan_tiers(plan, card, &tier_cards, run.clone(), experts)?;
        let bindings = spec
            .layers
            .iter()
            .enumerate()
            .map(|(l, s)| Binding::load(file, w, l, s, hidden, spec.rms_eps, ctx))
            .collect::<Result<Vec<_>, _>>()?;
        let full_kv = inputs.kv.full_kv();
        let stores = bindings
            .iter()
            .map(|b| Cache::new_with(gpu, b, full_kv))
            .collect::<Result<Vec<_>, _>>()?;
        let held: usize = stores.iter().map(Cache::bytes).sum();
        let planned = inputs.kv.bytes(layers, plan.ctx_max);
        if held as u64 != planned {
            return Err(shape(format!(
                "stores hold {held} bytes; the plan counts {planned}"
            )));
        }
        for (l, b) in bindings.iter().enumerate() {
            let counted = inputs.kv.rows_at(l, plan.ctx_max);
            if b.capacity() as u64 != counted {
                return Err(shape(format!(
                    "layer {l}: {} physical rows; the plan counts {counted}",
                    b.capacity()
                )));
            }
        }
        let (rope_base, rope_dims) = place::rope_of(spec).map_err(|e| GpuError::plan(WHAT, e))?;
        let table = RopeTable::new(&RopeSpec::window(rope_base, rope_dims as usize))?;
        let rope = RopeRows::new(gpu.stream(), &table, rope_dims as usize, ctx)?;
        let slots = Arc::new(DeviceTensor::upload(
            gpu.stream(),
            &map.stage_view(),
            run.len(),
            experts,
        )?);
        let mut ffn = Routed::<R>::new_configured(
            gpu,
            file,
            w,
            (&spec.layers, &map, &slots),
            RoutedDims {
                embd: hidden,
                rms_eps: spec.rms_eps,
                batch_rows: crate::prefill::T_MAX,
            },
            CardFamily {
                what: WHAT,
                n_expert: experts,
                n_used: used,
                stacks: names::routed_stacks,
                program: Program::FlintBody,
            },
            FfnConfig {
                residual: ResidualOrder::RoutedSharedResidual,
                expert_input: ExpertInput::AmaxF16,
            },
        )?;
        // The step's routed buffers, the host boundary and the expert tier's page hold a verify's rows
        // in flight.
        ffn.arm_rows(gpu, &map, PASS_ROWS)?;
        let draft = if draft {
            let mtp = spec.mtp.first().ok_or_else(|| {
                shape("an MTP draft on a file with no MTP layer (nextn_predict_layers is 0)")
            })?;
            if seqs.get() != 1 {
                return Err(shape(format!(
                    "an MTP draft with {seqs} resident sequences: the draft holds one sequence's store"
                )));
            }
            Some(Draft::load(
                gpu,
                (file, w),
                &mut ffn,
                (mtp, spec.layers.len()),
                (hidden, spec.rms_eps, ctx),
            )?)
        } else {
            None
        };
        let hang = Hang {
            tiers,
            family: &crate::tier::NODE_FAMILY,
            open: LegOpen {
                n_expert: experts,
                layers: cfg.len(),
                hidden,
                n_used: used,
                rows: PASS_ROWS,
            },
            cols: crate::prefill::T_MAX,
            card_dontneed: host_cfg.card_dontneed,
            bytes: CardBytes::File,
        };
        let mut hybrid = hosted_hybrid_tiered(
            (gpu, file, plan),
            (run.clone(), map),
            (host_cfg, set, &glue),
            (
                HostWidths {
                    embd: hidden,
                    ff: expert_ff,
                    n_used: used,
                },
                PASS_ROWS,
            ),
            Some(&hang),
            |src| {
                run.clone()
                    .map(|l| host::layer(src, spec, l))
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        prompt_walk::prepare_host(gpu, &mut hybrid, crate::prefill::T_MAX)?;
        let embed = EmbedTable::new(Arc::clone(file), &names::token_embd(), hidden)?;
        if embed.n_vocab() != spec.vocab as usize {
            return Err(shape(format!(
                "embedding vocabulary {} differs from {}",
                embed.n_vocab(),
                spec.vocab
            )));
        }
        let prompt_reserve = inputs
            .prompt_batch_bytes(plan.machine)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let body = Self {
            shell: TierShell::new(hybrid, glue, hidden, WHAT),
            k: Kernels::load(gpu)?,
            attention: AttnScratch::new(gpu, &bindings, 1)?,
            batch_attention: AttnScratch::new(gpu, &bindings, crate::prefill::T_MAX)?,
            s: StepRows::new(gpu.stream(), hidden)?,
            rows: (1..PASS_ROWS)
                .map(|_| StepRows::new(gpu.stream(), hidden))
                .collect::<Result<Vec<_>, _>>()?,
            units: BatchBufs::new(gpu, hidden, crate::prefill::T_MAX, 1)?,
            draft,
            cfg,
            bindings,
            stores,
            rope,
            ffn,
            embed,
            row: bloomery_gpu::PinnedStage::new(gpu.context(), PASS_ROWS * hidden)?,
            slots,
            at: 0,
            ctx,
            hidden,
            eps: spec.rms_eps,
            slots_planned: seqs.get(),
            slots_made: 1,
            prompt_reserve,
            full_kv,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes(),
            "step rows, attention, routed blocks, rope, host boundary and slot map",
        )?;
        body.check_prompt_reserve()?;
        Ok(body)
    }

    /// The verify pass's host half: row `r` of `tokens` staged as the step stages its one row, the
    /// embedding of `tokens[r]` and its words at `pos + r`, in row `r`'s own buffers. Refused by name:
    /// other than [`PASS_ROWS`] ids, the taps armed (they copy the step's one row), a row past the context
    /// or the vocabulary.
    pub(crate) fn plan_pass(
        &mut self,
        stream: &CudaStream,
        tokens: &[u32],
        pos: u32,
    ) -> Result<(), GpuError> {
        if self.shell.taps.is_some() {
            return Err(shape(
                "a verify pass with the taps armed: they copy the step's one row (set_taps off)",
            ));
        }
        if tokens.len() != PASS_ROWS {
            return Err(shape(format!(
                "{} rows; the pass runs {PASS_ROWS}",
                tokens.len()
            )));
        }
        let hidden = self.hidden;
        {
            let stage = self.row.host_mut()?;
            for (r, &token) in tokens.iter().enumerate() {
                u32::try_from(r)
                    .ok()
                    .and_then(|r| pos.checked_add(r))
                    .filter(|&at| (at as usize) < self.ctx)
                    .ok_or_else(|| {
                        shape(format!(
                            "row {r} at position {pos} + {r} past context {}",
                            self.ctx
                        ))
                    })?;
                self.embed
                    .row_into(token, &mut stage[r * hidden..(r + 1) * hidden])?;
            }
        }
        for r in 0..tokens.len() {
            let at = pos + (r as u32);
            let rows = match r {
                0 => &mut self.s,
                r => &mut self.rows[r - 1],
            };
            self.row
                .upload_range(stream, r * hidden, &mut rows.x, 0, hidden)?;
            bloomery_gpu::write_u32_async(stream, &mut rows.pos, at)?;
            bloomery_gpu::write_u32_async(stream, &mut rows.n_keys, at + 1)?;
            self.at = self.at.max(at + 1);
        }
        if let Some(d) = self.draft.as_mut() {
            d.passing(pos);
        }
        Ok(())
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }
    pub fn kinds(&self) -> Vec<Layer> {
        self.cfg.clone()
    }
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(Cache::bytes).sum()
    }
    pub fn scratch_bytes(&self) -> usize {
        self.s.bytes()
            + self.rows.iter().map(StepRows::bytes).sum::<usize>()
            + self.attention.bytes()
            + self.k.bytes()
            + self.ffn.bytes()
            + self.rope.table.num_bytes()
            + self.shell.hybrid.boundary().device_bytes()
            + self.slots.buf().num_bytes()
    }
    pub fn prompt_bytes(&self) -> usize {
        self.batch_attention.bytes() + self.units.bytes() + self.ffn.batch_bytes()
    }
    pub(crate) fn check_prompt_reserve(&self) -> Result<(), GpuError> {
        refuse_reserve_past(
            WHAT,
            "prompt batch buffers",
            self.prompt_reserve,
            (self.prompt_bytes() + self.draft.as_ref().map_or(0, Draft::bytes)) as u64,
            "attention rows, common walk units, shared routed batch buffers and the MTP layer",
        )
    }

    /// Rollback never restores a ring. Its depth is measured from the greatest written end, not the last cut.
    /// The MTP layer's own ring, when it is loaded, is held to the same depth.
    pub fn cut_keeps(&self, pos: u32, n: u32) -> bool {
        let end = self.at.max(pos);
        n <= end
            && self.bindings.iter().all(|b| {
                runtime::stores::cut_depth_keeps(
                    u64::from(end - n),
                    b.capacity() as u64,
                    self.ctx as u64,
                    b.window() as u64,
                )
            })
            && self
                .draft
                .as_ref()
                .is_none_or(|d| d.cut_keeps(u64::from(end - n)))
    }
    pub fn keepable_at(&self, pos: u32, n: u32) -> u32 {
        if self.cut_keeps(pos, n) { n } else { 0 }
    }
    pub fn stand_for_cut(&mut self, pos: u32) {
        self.at = self.at.max(pos);
    }
    pub fn hybrid(&self) -> &Hybrid<HostRun> {
        self.shell.hybrid()
    }
    pub fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        self.shell.hybrid_mut()
    }
    pub fn taps(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        self.shell.taps(gpu)
    }
}

/// The chain of the body over the router `R`, whose files detect as `$arch`:
/// one instance a load, named by the architecture its description row reads.
macro_rules! chain_body {
    ($router:ty, $arch:expr) => {
        impl FlintBody<$router> {
            /// A single-sequence placed load with fixed expert residency.
            pub fn open_placed(
                file: Split,
                plan: &Plan<'_>,
                inputs: &PlanInputs,
                card: usize,
                host: HostCfg,
            ) -> Result<GpuModel<Self>, GpuError> {
                Self::open_placed_slots(
                    file,
                    plan,
                    inputs,
                    card,
                    host,
                    Residency::Off,
                    NonZeroUsize::MIN,
                )
            }

            /// Load exactly the number of resident sequences counted by the placement.
            #[allow(
                clippy::too_many_arguments,
                reason = "the placed load's file, plan, card and host policy, residency and                           sequence count"
            )]
            pub fn open_placed_slots(
                file: Split,
                plan: &Plan<'_>,
                inputs: &PlanInputs,
                card: usize,
                host: HostCfg,
                residency: Residency,
                slots: NonZeroUsize,
            ) -> Result<GpuModel<Self>, GpuError> {
                Self::open_placed_with(file, plan, inputs, card, host, residency, slots, false)
            }

            /// [`Self::open_placed_slots`] with the file's MTP layer loaded beside the target
            /// ([`crate::draft`]): its card bytes are the plan's reserve
            /// (`place::configure_draft`). One resident sequence only; refused by name past it and on
            /// a file with no MTP layer.
            #[allow(
                clippy::too_many_arguments,
                reason = "the placed load's file, plan, card and host policy, residency and sequence count"
            )]
            pub fn open_placed_slots_drafted(
                file: Split,
                plan: &Plan<'_>,
                inputs: &PlanInputs,
                card: usize,
                host: HostCfg,
                residency: Residency,
                slots: NonZeroUsize,
            ) -> Result<GpuModel<Self>, GpuError> {
                Self::open_placed_with(file, plan, inputs, card, host, residency, slots, true)
            }

            #[allow(
                clippy::too_many_arguments,
                reason = "the placed load's file, plan, card and host policy, residency, sequence count and draft"
            )]
            fn open_placed_with(
                file: Split,
                plan: &Plan<'_>,
                inputs: &PlanInputs,
                card: usize,
                host: HostCfg,
                residency: Residency,
                slots: NonZeroUsize,
                draft: bool,
            ) -> Result<GpuModel<Self>, GpuError> {
                let tiers = TierOpen::one_of(plan.machine, WHAT)?;
                let (layers, _) = stage_run(WHAT, plan, card, inputs.spec.layers.len())?;
                let one = inputs.kv.bytes(layers, plan.ctx_max);
                refuse_store_count(plan, card, one, slots)?;
                let widths = inputs.hp;
                let run = hosted(&inputs.spec.layers).map_err(|e| shape(e.to_string()))?;
                let residency = ResidencySpec::hosted(
                    residency,
                    widths.used,
                    PASS_ROWS,
                    Arc::new(hosted_stacks(&inputs.model, WHAT, (run.len(), true))?),
                );
                let mut m = GpuModel::load_placed_with(
                    file,
                    plan,
                    card,
                    host,
                    residency,
                    |_, _, _, _| Ok(()),
                    |gpu, file, w, set, glue| {
                        Self::load(
                            gpu,
                            file,
                            w,
                            (plan, inputs, card),
                            host,
                            (set, glue),
                            (&tiers, slots),
                            draft,
                        )
                    },
                )?;
                let (gpu, _, body) = m.body_parts(WHAT)?;
                body.start_residency(gpu)?;
                Ok(m)
            }
        }

        impl ChainBody for FlintBody<$router> {
            type Input = StepInput;
            type Host = FlintBody<$router>;
            const UNHOSTED_POOL: bloomery_levers::UnhostedPool =
                bloomery_levers::UnhostedPool::NotCarried;
            fn arch() -> Arch {
                $arch
            }
            fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepInput, GpuError> {
                if pos as usize >= self.ctx {
                    return Err(shape(format!("position {pos} past context {}", self.ctx)));
                }
                let hidden = self.hidden;
                self.embed.row_into(token, &mut self.row.host_mut()?[..hidden])?;
                Ok(StepInput { pos })
            }
            fn refresh(&mut self, stream: &CudaStream, input: &StepInput) -> Result<(), GpuError> {
                self.row.upload_into(stream, &mut self.s.x, self.hidden)?;
                bloomery_gpu::write_u32_async(stream, &mut self.s.pos, input.pos)?;
                bloomery_gpu::write_u32_async(stream, &mut self.s.n_keys, input.pos + 1)?;
                self.at = self.at.max(input.pos + 1);
                if let Some(d) = self.draft.as_mut() {
                    d.stepping(input.pos);
                }
                Ok(())
            }
            fn enqueue_chain(
                &mut self,
                gpu: &Gpu,
                w: &Weights,
                head: &mut Head,
            ) -> Result<(), GpuError> {
                crate::step::enqueue(gpu, w, self, head)
            }
            fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
                self.shell.hybrid.settle(gpu.stream())?;
                self.at = 0;
                if let Some(d) = self.draft.as_mut() {
                    d.reset();
                }
                Ok(())
            }
            fn head_eps(&self) -> f32 {
                self.eps
            }
            fn resident_bytes(&self) -> usize {
                self.store_bytes()
                    + self.scratch_bytes()
                    + self.prompt_bytes()
                    + self.draft.as_ref().map_or(0, Draft::bytes)
                    + self
                        .shell
                        .taps
                        .as_ref()
                        .map_or(0, |t| t.iter().map(DeviceBuffer::num_bytes).sum())
            }
            fn layers(&self) -> Range<usize> {
                0..self.cfg.len()
            }
            fn host(&mut self) -> Option<&mut Self::Host> {
                Some(self)
            }
        }

        impl TierBody for FlintBody<$router> {
            type Experts = HostRun;
            fn hybrid(&self) -> &Hybrid<HostRun> {
                self.shell.hybrid()
            }
            fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
                self.shell.hybrid_mut()
            }
            fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
                self.shell.residency_parts(&self.slots)
            }
            fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
                self.shell.hybrid.serve_captured_of(chain)
            }
        }

        impl Rollback for FlintBody<$router> {
            fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
                if !self.cut_keeps(self.at, pos) {
                    return Err(shape(format!(
                        "rollback to {pos} from written end {} loses ring keys; reset and refeed",
                        self.at
                    )));
                }
                if let Some(d) = self.draft.as_mut() {
                    d.cut(pos);
                }
                Ok(())
            }
        }

        impl Slots for FlintBody<$router> {
            type Seq = Seq;
            fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
                if self.slots_made >= self.slots_planned {
                    return Err(shape(format!(
                        "sequence {} exceeds {} planned resident sequences",
                        self.slots_made + 1,
                        self.slots_planned
                    )));
                }
                let need = self.store_bytes();
                let free = gpu.alloc_room()?;
                if need > free {
                    return Err(shape(format!(
                        "sequence needs {need} store bytes, card has {free}"
                    )));
                }
                let stores = self
                    .bindings
                    .iter()
                    .map(|b| Cache::new_with(gpu, b, self.full_kv))
                    .collect::<Result<Vec<_>, _>>()?;
                self.slots_made += 1;
                Ok(Seq { stores, at: 0 })
            }
            fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
                if self.stores.len() != seq.stores.len()
                    || self
                        .stores
                        .iter()
                        .zip(&seq.stores)
                        .any(|(a, b)| a.bytes() != b.bytes())
                {
                    return Err(shape("parked sequence has another store layout"));
                }
                std::mem::swap(&mut self.stores, &mut seq.stores);
                std::mem::swap(&mut self.at, &mut seq.at);
                Ok(())
            }
            fn seq_bytes(&self) -> usize {
                self.store_bytes()
            }
        }
    };
}

chain_body!(FlintRouter, Arch::Flint);
chain_body!(ExaoneRouter, Arch::ExaoneMoe);

/// One resident sequence's device stores and greatest written end.
pub struct Seq {
    stores: Vec<Cache>,
    at: u32,
}

impl<R: RouterEntry> Drop for FlintBody<R> {
    fn drop(&mut self) {
        self.shell.hybrid.stop_swap();
    }
}

/// Arm or disarm the per-layer stream taps of a loaded body of either router
/// instance, under eager steps (a capture then carries them).
pub fn set_taps<R: RouterEntry>(m: &mut GpuModel<FlintBody<R>>, on: bool) -> Result<(), GpuError>
where
    FlintBody<R>: ChainBody,
{
    m.set_mode(StepMode::Eager);
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.shell.set_taps(gpu, body.cfg.len(), on)
}

fn refuse_store_count(
    plan: &Plan<'_>,
    card: usize,
    one: u64,
    slots: NonZeroUsize,
) -> Result<(), GpuError> {
    let want = one.saturating_mul(slots.get() as u64);
    let actual = plan
        .cards
        .get(card)
        .ok_or_else(|| shape(format!("no card {card} in plan")))?
        .kv_bytes;
    if want != actual {
        return Err(shape(format!(
            "{slots} resident sequences need {want} store bytes; plan counts {actual}"
        )));
    }
    Ok(())
}

pub(crate) fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}
