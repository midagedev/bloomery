//! The placed body: every layer's attention, the dense blocks and the plan's share of the routed
//! experts on one card, the other experts on the common host tier, and one token a step
//! ([`crate::step`]).
//!
//! The trunk is walked by visit ([`models::ModelSpec::visits`]): a stored layer the loop runs twice
//! has two visits over the same weights and one cache tensor, the first walk's rows by position and
//! the second's behind them in a ring ([`Ring`]). Which list a visit reads is
//! [`model::arch::glm_loop::spec::list_visits`]' answer, and which visits join a list with the
//! window is [`model::arch::glm_loop::spec::list_joins`]'.
//!
//! Nothing the step reads depends on the position but the few words and the embedding row the
//! refresh writes, so one captured chain serves every position.

use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::arch::hybrid::{Acts, DecodeInput};
use bloomery_gpu::checkpoint::Checkpoints;
use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::damp_gate::DampGateKernels;
use bloomery_gpu::head::{Head, HeadNorm};
use bloomery_gpu::head_up::HeadCols;
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencyGlue, ResidencySpec, hosted_stacks};
use bloomery_gpu::hybrid::{Chain, HostResidency, Hybrid, SlotMap};
use bloomery_gpu::model::{
    ChainBody, GpuModel, HostServed, hosted_hybrid_tiered, refuse_scratch_past, stage_run,
};
use bloomery_gpu::ring_list::{Ring, RingListKernels};
use bloomery_gpu::rope_table::{Direction, RopeSpec, RopeTable};
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::tier_rooms::{self, RoomBook, TierRooms};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    DeviceTensor, Gpu, GpuError, KvStage, PinnedStage, RoomTensor, write_u32_async,
};
use bloomery_gpu_deepseek41::prompt_walk::{self, BatchBufs};
use bloomery_gpu_deepseek41::shared_routed::RoutedDims;
use bloomery_levers::{BonusPick, HostCfg, KvHost, UnhostedPool};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::glm_loop::hparams::Hparams;
use model::arch::glm_loop::place::PlanInputs;
use model::arch::glm_loop::stream::stream_room_cap;
use model::arch::glm_loop::{host, place, spec};
use model::arch::kv_quant::KvSideFmt;
use model::arch::names;
use model::arch::place_hybrid::{INDEX_ROOM, LATENT_ROOM};
use model::embed::EmbedTable;
use model::placement::Plan;
use models::{ModelSpec, Visit};
use runtime::layer::{Layer as LayerKind, hosted};

use crate::attn::{IndexStore, Kernels, LayerStore, Scratch, Words};
use crate::ffn::{self, Routed};
use crate::prefill::{Prefill, T_MAX};
use crate::rings::{self, Rings};
use crate::taps::Taps;
use crate::tensors::{self, Gate, Layer};

const WHAT: &str = "glm_loop Body::load";
pub(crate) const STEP: &str = "glm_loop Body::enqueue_chain";

/// The placed model.
pub type GlmLoopModel = GpuModel<Body>;

/// The widths the step's buffers are cut for, from the file's keys and the plan's context.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub hidden: usize,
    pub heads: usize,
    pub q_lora: usize,
    /// A query head's whole width, its roped values the last `rope` of it.
    pub head_k: usize,
    pub head_v: usize,
    /// The latent's width; a cache row is the roped key values in f16, then the latent in `kv`.
    pub latent: usize,
    pub rope: usize,
    /// The form the cached latent is stored in, and a cache row's u16 values in it.
    pub kv: KvSideFmt,
    pub kv_row: usize,
    pub idx_heads: usize,
    pub idx_d: usize,
    pub top_k: usize,
    /// The rows of its own a second-walk row attends, no more than the context holds.
    pub window: usize,
    pub eps: f32,
    pub idx_eps: f32,
    pub ctx: usize,
    /// Some layer's `attn_v_b` is read as a stack of the heads ([`HeadStack`]).
    ///
    /// [`HeadStack`]: bloomery_gpu::head_up::HeadStack
    pub head_stacks: bool,
    /// Where a looped layer's second-walk rows lie in its cache tensor.
    pub ring: Ring,
}

/// The walk's rows between the launches of a step.
pub(crate) struct Rows {
    /// The running row.
    pub x: DeviceBuffer<f32>,
    /// The attention's output, then the row after its residual add.
    pub att: DeviceBuffer<f32>,
    pub ffn_inp: DeviceBuffer<f32>,
    /// A dense block's normed row and output.
    pub xn: DeviceBuffer<f32>,
    pub delta: DeviceBuffer<f32>,
    /// The row a walk of the loop started from, and the walk's damp value.
    pub kept: DeviceBuffer<f32>,
    pub beta: DeviceBuffer<f32>,
    /// A second-walk visit's list, and the rows it holds.
    pub joined: DeviceBuffer<u32>,
    pub live: DeviceBuffer<u32>,
}

/// The loop: its stored layers, a gate a walk and the kernels of its edges and its second walk.
pub(crate) struct LoopParts {
    pub layers: Range<usize>,
    pub gates: Vec<Gate>,
    pub damp: DampGateKernels,
    pub ring: RingListKernels,
}

/// The host sides of the words a refresh writes.
struct Stages {
    row: PinnedStage<f32>,
    ints: PinnedStage<u32>,
    cs: PinnedStage<f32>,
    cs_bits: PinnedStage<u32>,
    host_cs: Vec<f32>,
}

/// The body ([module doc](self)).
pub struct Body {
    pub(crate) sh: Shape,
    /// The walk, and for each visit the stored layer whose list it reads and whether that list is
    /// joined with the later walk's window ahead of it.
    pub(crate) visits: Vec<Visit>,
    pub(crate) listers: Vec<usize>,
    pub(crate) joins: Vec<bool>,
    /// Per stored layer: its kind, its attention and its stores.
    pub(crate) kinds: Vec<LayerKind>,
    pub(crate) layers: Vec<Layer>,
    /// The looped layers' rings, windows into the stores below: declared, and so dropped, ahead of them.
    pub(crate) rings: Rings,
    pub(crate) stores: Vec<LayerStore>,
    /// The card copy a prompt pass reads a layer's cached rows from; `None` where no page of them may
    /// leave the card.
    pub(crate) stage: Option<KvStage<u16>>,
    /// What the stores' rooms are fitted and given back by ([`crate::rooms`]).
    pub(crate) rooms: RoomBook,
    pub(crate) looped: LoopParts,
    pub(crate) k: Kernels,
    pub(crate) acts: Acts,
    pub(crate) words: Words,
    pub(crate) s: Scratch,
    pub(crate) rows: Rows,
    pub(crate) ffn: Routed,
    pub(crate) shell: TierShell<HostRun>,
    pub(crate) taps: Option<Taps>,
    /// The prompt batch: its attention's buffers, the walk's units, the card bytes the plan reserved for
    /// both and its armed taps.
    pub(crate) prefill: Prefill,
    pub(crate) units: BatchBufs,
    pub(crate) prompt_reserve: u64,
    pub(crate) unit_taps: Option<Taps>,
    slots: Arc<DeviceTensor<u32>>,
    pub(crate) embed: EmbedTable,
    pub(crate) table: RopeTable,
    stages: Stages,
    /// What a saved sequence of this load belongs to ([`crate::seq`]).
    pub(crate) who: Identity,
    /// The ring rows a cut past the ring's reach goes back to ([`crate::rings`]).
    pub(crate) ckpt: Checkpoints,
    /// Where the next prompt call takes a point for a user's message ([`Body::turns_of`]).
    pub(crate) turns: Vec<u32>,
    /// The end the ring's rows stand at: one past the highest position a step or a prompt unit wrote,
    /// whatever was cut by position since; after a checkpoint is put back, its
    /// [`runtime::stores::ring_written_end`].
    pub(crate) written: u32,
}

/// The u16 values of a cache row whose latent is stored in `kv`: the roped key values in f16, then the
/// latent. Refused by name for a form the latent is no whole blocks of.
pub(crate) fn cache_row(hp: &Hparams, kv: KvSideFmt) -> Result<usize, GpuError> {
    let latent = kv.packed_row_u16s(hp.kv_lora).ok_or_else(|| {
        GpuError::shape(
            WHAT,
            format!(
                "a latent of {} values is not whole blocks of {kv}",
                hp.kv_lora
            ),
        )
    })?;
    Ok(hp.rope_dims + latent)
}

impl Shape {
    fn of(hp: &Hparams, ctx: usize, inputs: &PlanInputs) -> Result<Shape, GpuError> {
        let region = &hp.region;
        let rows = |l: usize| inputs.kv.rows_at(l, ctx as u64);
        let first = rows(region.start);
        let ring = first.checked_sub(ctx as u64).filter(|&r| r > 0);
        let same = (region.start..region.end).all(|l| rows(l) == first);
        let (Some(ring), true) = (ring, same) else {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the plan gives layer {} of the loop {first} cache rows at {ctx} positions: \
                     every layer of it needs the context's and one ring's",
                    region.start
                ),
            ));
        };
        let word = |what: &str, v: u64| {
            u32::try_from(v)
                .map_err(|_| GpuError::shape(WHAT, format!("{what} {v} is past a u32 row")))
        };
        let kv = inputs.kv.latent_kv();
        Ok(Shape {
            hidden: hp.n_embd,
            heads: hp.n_head,
            q_lora: hp.q_lora,
            head_k: hp.head_k,
            head_v: hp.head_v,
            latent: hp.kv_lora,
            rope: hp.rope_dims,
            kv,
            kv_row: cache_row(hp, kv)?,
            idx_heads: hp.indexer_heads,
            idx_d: hp.indexer_d,
            top_k: hp.indexer_top_k,
            window: region.window.min(ctx),
            eps: hp.rms_eps,
            idx_eps: hp.idx_norm_eps,
            ctx,
            head_stacks: place::head_stacks(hp, &inputs.model)
                .map_err(|e| GpuError::plan(WHAT, e))?,
            ring: Ring {
                base: word("the context", ctx as u64)?,
                len: word("the ring", ring)?,
            },
        })
    }

    /// The columns `rows` rows of a value projection read as a stack take; `None` where no layer
    /// reads one so.
    pub(crate) fn head_cols(
        &self,
        stream: &CudaStream,
        rows: usize,
    ) -> Result<Option<HeadCols>, GpuError> {
        self.head_stacks
            .then(|| HeadCols::new(stream, (rows, self.heads, self.latent)))
            .transpose()
    }

    /// The cells of a second-walk list.
    pub(crate) fn joined(&self) -> usize {
        self.top_k + self.window
    }
}

impl Rows {
    fn new(stream: &CudaStream, sh: &Shape) -> Result<Rows, GpuError> {
        let z = |n: usize| DeviceBuffer::zeroed(stream, n);
        Ok(Rows {
            x: z(sh.hidden)?,
            att: z(sh.hidden)?,
            ffn_inp: z(sh.hidden)?,
            xn: z(sh.hidden)?,
            delta: z(sh.hidden)?,
            kept: z(sh.hidden)?,
            beta: z(1)?,
            joined: DeviceBuffer::zeroed(stream, sh.joined())?,
            live: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    fn bytes(&self) -> usize {
        let rows = [
            &self.x,
            &self.att,
            &self.ffn_inp,
            &self.xn,
            &self.delta,
            &self.kept,
            &self.beta,
        ];
        rows.into_iter().map(DeviceBuffer::num_bytes).sum::<usize>()
            + self.joined.num_bytes()
            + self.live.num_bytes()
    }
}

impl Body {
    /// [`Body::open_placed_with`] with every expert staying where the plan put it.
    ///
    /// # Errors
    /// [`Body::open_placed_with`]'s.
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
    ) -> Result<GlmLoopModel, GpuError> {
        Body::open_placed_with(file, plan, inputs, card, host, Residency::Off)
    }

    /// `file` resident by `plan`, which `inputs` made: the trunk on card `card`, the routed experts
    /// where the plan put them and, under a `residency` other than [`Residency::Off`], moved between the
    /// card and the host by the common machine, whose rule counts a looped layer's picks at each of
    /// its visits ([`Tally::set_visits`]), so an expert both visits pick weighs twice. A prompt call keeps
    /// no row, so the rule counts decode rows alone.
    ///
    /// [`Tally::set_visits`]: bloomery_gpu::host::swap::Tally::set_visits
    ///
    /// # Errors
    /// By name: a plan with an expert tier card or more than one stage card, a tensor of a type no
    /// launch reads, a context past the trained one, and buffers past the plan's counts.
    pub fn open_placed_with(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
        residency: Residency,
    ) -> Result<GlmLoopModel, GpuError> {
        if !plan.machine.tiers.is_empty() {
            return Err(GpuError::plan(
                WHAT,
                "an expert tier card: this body's experts are the stage card's and the host's",
            ));
        }
        let run = hosted(&inputs.spec.layers).map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let stacks = Arc::new(hosted_stacks(&inputs.model, WHAT, (run.len(), true))?);
        let moved = ResidencySpec::hosted(residency, ffn::N_USED, 1, stacks);
        let mut m = GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            moved,
            |stream, file, layers, w| {
                tensors::index_heads_to_tail(stream, file, &inputs.hp, layers, w)
            },
            |gpu, file, w, set, glue| {
                Body::load(gpu, (file, w), (plan, inputs, card), host, (set, glue))
            },
        )?;
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.start_residency(gpu)?;
        body.count_visits(&inputs.spec, run)?;
        Ok(m)
    }

    /// The machine's tally told how often a pass visits each layer of `run`, and a prompt call that
    /// gives back what it moved told to do so whole at its end: its last walk picks a looped layer
    /// again after the visit a layer's own return would follow. Nothing on a load with no machine.
    fn count_visits(&mut self, spec: &ModelSpec, run: Range<usize>) -> Result<(), GpuError> {
        let Some(tally) = self.shell.hybrid_mut().swap_tally() else {
            return Ok(());
        };
        let visits: Vec<u32> = run.map(|l| spec.passes_of(l)).collect();
        tally.set_visits(&visits)?;
        self.units.stream_mut().set_return_at_end(true)
    }

    fn load(
        gpu: &Gpu,
        (file, w): (&Arc<Split>, &Weights),
        (plan, inputs, card): (&Plan<'_>, &PlanInputs, usize),
        host_cfg: HostCfg,
        (set, glue): (HostResidency, ResidencyGlue),
    ) -> Result<Body, GpuError> {
        gpu.context().bind_to_thread()?;
        let (hp, described) = (&inputs.hp, &inputs.spec);
        let n = described.layers.len();
        let (run_of_card, ctx) = stage_run(WHAT, plan, card, n)?;
        spec::serve_ctx(ctx as u64, described).map_err(|e| GpuError::plan(WHAT, e))?;
        let sh = Shape::of(hp, ctx, inputs)?;
        let stream = gpu.stream();
        let layers = (0..n)
            .map(|l| Layer::of((file, w), hp, l))
            .collect::<Result<Vec<_>, _>>()?;
        let engine = gpu.stream_handle();
        let backings = tier_rooms::backings(gpu, plan, card, glue.source().is_some());
        let decl = inputs.rooms().ok_or(GpuError::State {
            what: WHAT,
            missing: "the plan's declaration of the stores' rooms",
        })?;
        let stores = layers
            .iter()
            .enumerate()
            .map(|(l, a)| {
                let (rows, decl) = (inputs.kv.rows_at(l, plan.ctx_max), decl.buffers(l));
                let ring = (rows as usize).saturating_sub(ctx);
                let latent: RoomTensor<u16> =
                    backings.room_with_tail(&engine, decl, LATENT_ROOM, ctx, ring)?;
                let keys = |_| {
                    Ok::<_, GpuError>(IndexStore {
                        keys: backings.room(&engine, decl, INDEX_ROOM, ctx)?,
                        list: DeviceBuffer::zeroed(stream, sh.top_k)?,
                    })
                };
                let index = a.idx.as_ref().map(keys).transpose()?;
                let cols = (latent.cols(), index.as_ref().map(|i| i.keys.cols()));
                if cols != (sh.kv_row, a.idx.as_ref().map(|_| sh.idx_d)) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "layer {l}: the plan declares rows of {cols:?} u16 values; the launches \
                             write {} and {}",
                            sh.kv_row, sh.idx_d
                        ),
                    ));
                }
                Ok(LayerStore { latent, index })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let held: usize = stores.iter().map(LayerStore::bytes).sum();
        let planned = inputs.kv.bytes(run_of_card, plan.ctx_max);
        if held as u64 != planned {
            return Err(GpuError::shape(
                WHAT,
                format!("the stores hold {held} bytes; the plan counts {planned}"),
            ));
        }
        let stage = (backings.word != KvHost::Off).then(|| {
            let rows = stores.iter().map(|st| st.latent.rows()).max().unwrap_or(0);
            KvStage::new(stream, rows, sh.kv_row)
        });
        let visits = described.visits();
        let listers: Vec<usize> = spec::list_visits(described)
            .into_iter()
            .map(|k| visits[k].layer as usize)
            .collect();
        let looped = LoopParts {
            layers: hp.region.start..hp.region.end,
            gates: (0..hp.region.walks)
                .map(|cycle| Gate::of((file, w), hp, cycle))
                .collect::<Result<_, _>>()?,
            damp: DampGateKernels::load(gpu.context())?,
            ring: RingListKernels::load(gpu.context())?,
        };
        let table = RopeTable::new(&RopeSpec::window(hp.rope_base, sh.rope))
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let run = hosted(&described.layers).map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let map = SlotMap::of_plan_tiers(plan, card, &[], run.clone(), ffn::N_EXPERT)?;
        let slots = Arc::new(DeviceTensor::upload(
            stream,
            &map.stage_view(),
            run.len(),
            ffn::N_EXPERT,
        )?);
        let ffn = Routed::new(
            gpu,
            file,
            w,
            (&described.layers, &map, &slots),
            RoutedDims {
                embd: sh.hidden,
                rms_eps: sh.eps,
                batch_rows: T_MAX,
            },
            ffn::CARD,
        )?;
        let widths = HostWidths {
            embd: sh.hidden,
            ff: hp.expert_ff,
            n_used: ffn::N_USED,
        };
        let mut hybrid = hosted_hybrid_tiered(
            (gpu, file, plan),
            (run.clone(), map),
            (host_cfg, set, &glue),
            (widths, 1),
            None,
            |src| {
                run.map(|l| host::layer(src, hp, l))
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        // The host's resident path serves a one-row step through the union's slabs too.
        prompt_walk::prepare_host(gpu, &mut hybrid, T_MAX)?;
        let embed = EmbedTable::new(Arc::clone(file), &names::token_embd(), sh.hidden)?;
        if embed.n_vocab() != hp.n_vocab {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the embedding holds {} rows, the vocabulary {}",
                    embed.n_vocab(),
                    hp.n_vocab
                ),
            ));
        }
        let pinned = gpu.context();
        let joins = spec::list_joins(described);
        let prefill = Prefill::new(gpu, &sh, &layers, (&listers, &joins))?;
        let mut units = BatchBufs::new(gpu, sh.hidden, T_MAX, 1)?;
        units.set_ring_cap(Some(stream_room_cap(plan, inputs)));
        let prompt_reserve = inputs
            .prompt_batch_bytes(plan.machine)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let region = hp.region.start..hp.region.end;
        let body = Body {
            visits,
            listers,
            joins,
            prefill,
            units,
            prompt_reserve,
            unit_taps: None,
            kinds: described.layers.iter().map(LayerKind::of).collect(),
            k: Kernels::load(gpu, &sh)?,
            acts: Acts::new(stream, layers.iter().flat_map(Layer::sites))?,
            words: Words::new(stream, &sh)?,
            s: Scratch::new(stream, &sh)?,
            rows: Rows::new(stream, &sh)?,
            layers,
            rings: Rings::of(gpu.context(), &stores, &region, sh.ring)?,
            stores,
            stage: stage.transpose()?,
            rooms: RoomBook::new(engine, plan.kv_floor),
            looped,
            ffn,
            shell: TierShell::new(hybrid, glue, sh.hidden, WHAT),
            taps: None,
            slots,
            embed,
            table,
            stages: Stages {
                row: PinnedStage::new(pinned, sh.hidden)?,
                ints: PinnedStage::new(pinned, 2)?,
                cs: PinnedStage::new(pinned, sh.rope)?,
                cs_bits: PinnedStage::new(pinned, sh.rope)?,
                host_cs: Vec::with_capacity(sh.rope),
            },
            who: Identity::of_load(Arch::GlmLoop.name(), file, gpu, ctx)?,
            ckpt: rings::checkpoints(gpu.context(), &sh, &region)?,
            turns: Vec::new(),
            written: 0,
            sh,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes() + body.ffn.bonus_room(),
            "step rows, attention, activation forms, lists and scores, routed blocks, a resident bonus, \
             host boundary, slot map and the prompt batch's scores",
        )?;
        body.check_prompt_reserve(prompt_reserve)?;
        Ok(body)
    }

    /// The step's device bytes beside the weights and the stores, and what of the prompt batch's the
    /// context sizes: its index scores and the card copy of a layer's rows.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        let lists: usize = self
            .stores
            .iter()
            .filter_map(|st| st.index.as_ref())
            .map(|i| i.list.num_bytes())
            .sum();
        self.s.bytes()
            + self.words.bytes()
            + self.rows.bytes()
            + lists
            + self.acts.bytes()
            + self.ffn.bytes()
            + self.shell.hybrid.boundary().device_bytes()
            + self.slots.buf().num_bytes()
            + self.prefill.scratch_bytes()
            + self.stage.as_ref().map_or(0, KvStage::bytes)
    }

    /// The visits whose units read their cached rows from the card copy, over the load's life.
    #[must_use]
    pub fn staged_visits(&self) -> u64 {
        self.stage.as_ref().map_or(0, KvStage::opened)
    }

    /// The form the cached latents are stored in, the plan's.
    #[must_use]
    pub fn latent_kv(&self) -> KvSideFmt {
        self.sh.kv
    }

    /// The bytes of the cache rows and the index keys over the whole context, whatever the rooms back of
    /// them ([`Body::room_mapped`]).
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(LayerStore::bytes).sum()
    }

    /// The trunk's visits in the order the step walks them.
    #[must_use]
    pub fn visits(&self) -> &[Visit] {
        &self.visits
    }

    /// The load's router dials, before any capture ([`Routed::set_dials`]): the resident bonus on the
    /// decode rows' picks, a draft's verify rows with them where the load is `drafted`.
    pub fn set_route_dials(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        dials: &RouteDials,
        drafted: bool,
    ) -> Result<(), GpuError> {
        self.ffn.set_dials((gpu, w), dials, drafted)
    }

    /// The resident bonus the load runs and why.
    #[must_use]
    pub fn route_bonus(&self) -> Option<BonusPick> {
        self.ffn.bonus()
    }

    /// Whether the card holds experts of stored layer `l`.
    #[must_use]
    pub fn card_experts(&self, l: usize) -> bool {
        self.ffn.card_has(l)
    }
}

impl ChainBody for Body {
    type Input = DecodeInput;
    type Host = Body;
    const UNHOSTED_POOL: UnhostedPool = UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::GlmLoop
    }

    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        self.embed.row_into(token, self.stages.row.host_mut()?)?;
        Ok(DecodeInput { token, pos })
    }

    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        let DecodeInput { pos, .. } = *input;
        if pos as usize >= self.sh.ctx {
            return Err(GpuError::shape(
                "glm_loop Body::refresh",
                format!("position {pos} of a context of {}", self.sh.ctx),
            ));
        }
        self.apply_cut(stream)?;
        self.fence(pos + 1)?;
        self.fit(pos as usize, 1)?;
        let (sh, words, st) = (&self.sh, &mut self.words, &mut self.stages);
        let (seen, top_k) = (pos + 1, sh.top_k as u32);
        st.host_cs.clear();
        self.table.push(pos, Direction::Forward, &mut st.host_cs);
        st.cs.host_mut()?.copy_from_slice(&st.host_cs);
        for (bits, v) in st.cs_bits.host_mut()?.iter_mut().zip(&st.host_cs) {
            *bits = v.to_bits();
        }
        st.row.upload_into(stream, &mut self.rows.x, sh.hidden)?;
        st.cs.upload_into(stream, &mut words.cs, sh.rope)?;
        st.cs_bits
            .upload_into(stream, &mut words.cs_bits, sh.rope)?;
        st.ints
            .write_and_upload(stream, &mut words.ints, &[seen, top_k])?;
        write_u32_async(stream, &mut words.pos, pos)?;
        write_u32_async(stream, &mut words.ring_row, sh.ring.row(pos))?;
        write_u32_async(stream, &mut words.listed, seen.min(top_k))?;
        self.written = self.written.max(seen);
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        crate::step::enqueue(gpu, w, self, head)
    }

    /// Back to no position held, the rooms' pages past what it reached given back. No store is cleared:
    /// a step reads the rows below its own position and the ring's rows of its window, each written
    /// since the reset.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.reset_rooms(gpu, |body| {
            body.ckpt.clear();
            body.turns.clear();
            body.written = 0;
            Ok(())
        })
    }

    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        self.give_back_rooms(gpu, parked_keep)
    }

    fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        self.free_card(site, want)
    }

    fn head_eps(&self) -> f32 {
        self.sh.eps
    }

    fn head_norm(&self) -> HeadNorm {
        HeadNorm::Rms
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes() + self.scratch_bytes() + self.taps.as_ref().map_or(0, Taps::bytes)
    }

    fn layers(&self) -> Range<usize> {
        0..self.layers.len()
    }

    fn host(&mut self) -> Option<&mut Body> {
        Some(self)
    }
}

impl TierBody for Body {
    type Experts = HostRun;

    fn hybrid(&self) -> &Hybrid<HostRun> {
        self.shell.hybrid()
    }

    fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        self.shell.hybrid_mut()
    }

    fn residency_ready(&mut self) -> Result<(), GpuError> {
        self.units.settle_bulk()
    }

    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        self.shell.residency_parts(&self.slots)
    }

    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        self.shell.hybrid.serve_captured_of(chain)
    }
}
