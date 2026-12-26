//! The placed body: every layer's mixer, the dense blocks and the plan's share of the routed experts on one
//! card, the other experts on the common host tier, and one token a step ([`crate::step`]).
//!
//! Nothing the step reads depends on the position but the few words and the embedding row the refresh
//! writes, so one captured chain serves every position.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::arch::hybrid::{Acts, DecodeInput};
use bloomery_gpu::arch::latent_roped::RopedDims;
use bloomery_gpu::checkpoint::Checkpoints;
use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::draft_taps::CardTaps;
use bloomery_gpu::head::{Head, HeadNorm};
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencyGlue, ResidencySpec, hosted_stacks};
use bloomery_gpu::hybrid::{Chain, HostResidency, Hybrid, SlotMap};
use bloomery_gpu::linear::kda_book::{KdaStore, Lane};
use bloomery_gpu::model::{
    ChainBody, GpuModel, HostServed, hosted_hybrid_cols, refuse_scratch_past, stage_run,
};
use bloomery_gpu::rope_table::{Direction, RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::{self, RoomBook, TierRooms};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    DeviceTensor, Gpu, GpuError, KvBackings, KvStage, PinnedStage, write_u32_async,
};
use bloomery_gpu_deepseek41::prompt_walk::{self, BatchBufs};
use bloomery_gpu_deepseek41::shared_routed::RoutedDims;
use bloomery_levers::{BonusPick, HostCfg, KvHost, UnhostedPool};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::kv_quant::KvSideFmt;
use model::arch::ling33::hparams::{Hparams, Kind};
use model::arch::ling33::media::MediaTokens;
use model::arch::ling33::place::PlanInputs;
use model::arch::ling33::stream::stream_room_cap;
use model::arch::ling33::{batch, host};
use model::arch::names;
use model::arch::place_hybrid::LATENT_ROOM;
use model::embed::EmbedTable;
use model::placement::Plan;
use runtime::layer::{Layer as LayerKind, hosted};
use runtime::stores::PosLayout;

use crate::draft::features::FeatureTap;
use crate::draft::pass::{self, Pass};
use crate::ffn::{self, Released, Routed};
use crate::index::{IdxDims, IndexStore};
use crate::mix::{Dims, Kernels, Scratch, Store};
use crate::prefill::{Prefill, T_MAX};
use crate::seq;
use crate::slots::Seqs;
use crate::taps::Taps;
use crate::tensors::{self, Mixer};

const WHAT: &str = "ling33 Body::load";
const REFRESH: &str = "ling33 Body::refresh";

/// The placed model under the released file's router.
pub type LingModel = GpuModel<Body<Released>>;

/// The rows between a layer's halves, of one step.
pub(crate) struct Rows {
    /// The running row.
    pub x: DeviceBuffer<f32>,
    /// The mixer's update.
    pub mixed: DeviceBuffer<f32>,
    pub ffn_inp: DeviceBuffer<f32>,
    /// A dense block's normed row and output.
    pub xn: DeviceBuffer<f32>,
    pub delta: DeviceBuffer<f32>,
}

/// The step's words, written by the refresh and read by every launch that takes them.
pub(crate) struct Words {
    pub pos: DeviceBuffer<u32>,
    /// The live key count, the position plus one.
    pub n_keys: DeviceBuffer<u32>,
    /// The cells of a latent layer's list.
    pub listed: DeviceBuffer<u32>,
    /// The position's rope row.
    pub cs: DeviceBuffer<f32>,
}

/// The host sides of the words a refresh writes.
struct Stages {
    row: PinnedStage<f32>,
    cs: PinnedStage<f32>,
    host_cs: Vec<f32>,
}

/// The body ([module doc](self)), over the router `R` of the file's expert count.
pub struct Body<R: RouterEntry> {
    pub(crate) hp: Hparams,
    /// The ids no pass runs: a media placeholder's rows are an encoder's, which this body has none of.
    media: MediaTokens,
    pub(crate) ctx: usize,
    pub(crate) d: Dims,
    /// Per layer: its feed-forward's kind, its mixer and its store.
    pub(crate) kinds: Vec<LayerKind>,
    pub(crate) mixers: Vec<Mixer>,
    pub(crate) stores: Vec<Store>,
    /// The card copy a prompt pass reads a layer's cached rows from; `None` where no page of them may
    /// leave the card.
    pub(crate) stage: Option<KvStage<u16>>,
    pub(crate) rooms: RoomBook,
    pub(crate) lane: Lane,
    pub(crate) k: Kernels,
    pub(crate) acts: Acts,
    pub(crate) words: Words,
    pub(crate) s: Scratch,
    pub(crate) rows: Rows,
    pub(crate) ffn: Routed<R>,
    pub(crate) shell: TierShell<HostRun>,
    pub(crate) taps: Option<Taps>,
    /// The verify's buffers, on a load whose plan reserves them, and the rows a draft reads.
    pub(crate) pass: Option<Box<Pass>>,
    pub(crate) feat: Option<FeatureTap>,
    /// The prompt batch: its mixers' buffers, the walk's units, the card bytes the plan reserved for both
    /// and its armed taps.
    pub(crate) prefill: Prefill,
    pub(crate) units: BatchBufs,
    pub(crate) prompt_reserve: u64,
    pub(crate) unit_taps: Option<Taps>,
    slots: Arc<DeviceTensor<u32>>,
    pub(crate) embed: EmbedTable,
    pub(crate) table: RopeTable,
    /// Every position's rope row on the card.
    pub(crate) rope: RopeRows,
    stages: Stages,
    pub(crate) ckpt: Checkpoints,
    /// The position the stores stand at, [`seq::NOWHERE`] inside a call and after one that failed.
    pub(crate) held: u32,
    /// Where the next prompt call takes a point for a user's turn ([`Body::turns_of`]).
    pub(crate) turns: Vec<u32>,
    /// What the load's other sequences are made by.
    pub(crate) seqs: Seqs,
    /// Where it takes the one at its tail's start inside its walk; `None` where the tail is a call.
    pub(crate) tail: Option<u32>,
    /// What a saved sequence of this load belongs to.
    pub(crate) who: Identity,
}

impl Rows {
    fn new(stream: &CudaStream, hidden: usize) -> Result<Rows, GpuError> {
        let z = || DeviceBuffer::zeroed(stream, hidden);
        Ok(Rows {
            x: z()?,
            mixed: z()?,
            ffn_inp: z()?,
            xn: z()?,
            delta: z()?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.x, &self.mixed, &self.ffn_inp, &self.xn, &self.delta]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum()
    }
}

impl Words {
    fn new(stream: &CudaStream, rope: usize) -> Result<Words, GpuError> {
        Ok(Words {
            pos: DeviceBuffer::zeroed(stream, 1)?,
            n_keys: DeviceBuffer::zeroed(stream, 1)?,
            listed: DeviceBuffer::zeroed(stream, 1)?,
            cs: DeviceBuffer::zeroed(stream, rope)?,
        })
    }

    fn bytes(&self) -> usize {
        self.pos.num_bytes()
            + self.n_keys.num_bytes()
            + self.listed.num_bytes()
            + self.cs.num_bytes()
    }
}

/// Whether the load runs passes of several rows: a drafted one's verify, and a pass of several of its `slots`
/// sequences' rows.
fn passes(inputs: &PlanInputs, slots: NonZeroUsize) -> bool {
    inputs.verify_reserve > 0 || slots.get() > 1
}

/// The rows of the host boundary and the columns of each: the units and their rows of a load that
/// [`passes`], else the step's one.
fn boundary(inputs: &PlanInputs, slots: NonZeroUsize) -> (usize, usize) {
    if passes(inputs, slots) {
        (pass::UNITS, pass::UNIT_ROWS)
    } else {
        (1, 1)
    }
}

/// The widths of both mixers in a load of `ctx` positions.
fn dims(hp: &Hparams, ctx: usize, inputs: &PlanInputs) -> Result<Dims, GpuError> {
    let m = &hp.mla;
    let index = IdxDims::of(hp, ctx);
    if index.listed() != hp.listed() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "a list of {} cells for a top_k of {} by pools of {}: the kernels keep pools of 4",
                index.listed(),
                hp.indexer.top_k,
                hp.indexer.kpool
            ),
        ));
    }
    Ok(Dims {
        roped: RopedDims {
            hidden: hp.n_embd,
            heads: hp.n_head,
            q_lora: m.q_lora,
            head_k: m.head_k,
            head_v: m.head_v,
            latent: m.kv_lora,
            rope: m.pe,
            kv: inputs.kv.latent_kv(),
            eps: hp.rms_eps,
            listed: hp.listed(),
        },
        index,
        kda: tensors::kda_dims(hp)?,
        stacks: batch::head_stacks(hp, &inputs.model).map_err(|e| GpuError::plan(WHAT, e))?,
    })
}

impl<R: RouterEntry> Body<R> {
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
    ) -> Result<GpuModel<Body<R>>, GpuError> {
        Body::open_placed_with(file, plan, inputs, card, host, Residency::Off)
    }

    /// `file` resident by `plan`, which `inputs` made: the trunk on card `card`, the routed experts
    /// where the plan put them and, under a `residency` other than [`Residency::Off`], moved between the
    /// card and the host by the common machine.
    ///
    /// # Errors
    /// By name: experts other than the router's, a plan with an expert tier card or more than one stage
    /// card, a tensor of a type no launch reads, a context past the trained one, and buffers past the
    /// plan's counts.
    pub fn open_placed_with(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
        residency: Residency,
    ) -> Result<GpuModel<Body<R>>, GpuError> {
        let one = NonZeroUsize::MIN;
        Body::open_placed_slots(file, (plan, one), inputs, card, host, residency)
    }

    /// [`Body::open_placed_with`] for `slots` sequences, which `plan` counts
    /// (`PlanInputs::plan_with_slots`): the first is made here, the others by `GpuModel::add_slots`.
    ///
    /// # Errors
    /// [`Body::open_placed_with`]'s.
    pub fn open_placed_slots(
        file: Split,
        (plan, slots): (&Plan<'_>, NonZeroUsize),
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
        residency: Residency,
    ) -> Result<GpuModel<Body<R>>, GpuError> {
        if !plan.machine.tiers.is_empty() {
            return Err(GpuError::plan(
                WHAT,
                "an expert tier card: this body's experts are the stage card's and the host's",
            ));
        }
        let e = &inputs.hp.experts;
        if (e.n_expert, e.n_used) != (R::N_EXPERT, R::N_USED) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a file that routes {} of {} experts under a router of {} of {}",
                    e.n_used,
                    e.n_expert,
                    R::N_USED,
                    R::N_EXPERT
                ),
            ));
        }
        let run = hosted(&inputs.spec.layers).map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let stacks = Arc::new(hosted_stacks(&inputs.model, WHAT, (run.len(), true))?);
        let (rows, cols) = boundary(inputs, slots);
        let moved = ResidencySpec::hosted(residency, R::N_USED, rows * cols, stacks);
        let mut m = GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            moved,
            |stream, file, layers, w| tensors::derive(stream, file, &inputs.hp, layers, w),
            |gpu, file, w, set, glue| {
                Body::load(
                    gpu,
                    (file, w),
                    ((plan, slots), inputs, card),
                    host,
                    (set, glue),
                )
            },
        )?;
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.start_residency(gpu)?;
        Ok(m)
    }

    fn load(
        gpu: &Gpu,
        (file, w): (&Arc<Split>, &Weights),
        ((plan, slots), inputs, card): ((&Plan<'_>, NonZeroUsize), &PlanInputs, usize),
        host_cfg: HostCfg,
        (set, glue): (HostResidency, ResidencyGlue),
    ) -> Result<Body<R>, GpuError> {
        gpu.context().bind_to_thread()?;
        let (hp, described) = (&inputs.hp, &inputs.spec);
        let n = described.layers.len();
        let (run_of_card, ctx) = stage_run(WHAT, plan, card, n)?;
        inputs
            .check_ctx(ctx as u64)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let d = dims(hp, ctx, inputs)?;
        let media = MediaTokens::read(file).map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let stream = gpu.stream();
        let mixers = (0..n)
            .map(|l| Mixer::of((file, w), hp, (&d.roped, &d.kda), l))
            .collect::<Result<Vec<_>, _>>()?;
        let engine = gpu.stream_handle();
        let seqs = Seqs {
            rooms: inputs
                .rooms()
                .ok_or(GpuError::state(WHAT, "the plan's declaration of the rooms"))?
                .clone(),
            backings: tier_rooms::backings(gpu, plan, card, glue.source().is_some()),
            planned: slots,
            made: 1,
        };
        let backings = seqs.backings;
        let mut stores = stores(&engine, (hp, &d, ctx), (&seqs.rooms, backings))?;
        let held: usize = stores.iter().map(Store::bytes).sum();
        let planned = inputs.kv.bytes(run_of_card, plan.ctx_max);
        if held as u64 != planned {
            return Err(GpuError::shape(
                WHAT,
                format!("the stores hold {held} bytes; the plan counts {planned}"),
            ));
        }
        let stage = (backings.word != KvHost::Off)
            .then(|| KvStage::new(stream, ctx, kv_row(&d.roped)?))
            .transpose()?;
        let run = hosted(&described.layers).map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let map = SlotMap::of_plan_tiers(plan, card, &[], run.clone(), R::N_EXPERT)?;
        let slots = Arc::new(DeviceTensor::upload(
            stream,
            &map.stage_view(),
            run.len(),
            R::N_EXPERT,
        )?);
        let (rows, cols) = boundary(inputs, seqs.planned);
        let mut ffn = Routed::new(
            gpu,
            file,
            w,
            (&described.layers, &map, &slots),
            RoutedDims {
                embd: hp.n_embd,
                rms_eps: hp.rms_eps,
                batch_rows: T_MAX,
            },
            ffn::card::<R>(),
        )?;
        let widths = HostWidths {
            embd: hp.n_embd,
            ff: hp.experts.ff,
            n_used: R::N_USED,
        };
        let layers: Vec<usize> = run.clone().collect();
        let mut hybrid = hosted_hybrid_cols(
            (gpu, file, plan),
            (&layers, layers.len(), map),
            (host_cfg, set, &glue),
            (widths, rows, cols),
            None,
            |src| {
                run.map(|l| host::layer(src, hp, l))
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        // The host's resident path serves a one-row step through the union's slabs too.
        prompt_walk::prepare_host(gpu, &mut hybrid, T_MAX)?;
        let embed = EmbedTable::new(Arc::clone(file), &names::token_embd(), hp.n_embd)?;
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
        let table = RopeTable::new(&RopeSpec::window(hp.rope_base, d.roped.rope))
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let pinned = gpu.context();
        let sites = || mixers.iter().flat_map(Mixer::sites);
        let prefill = Prefill::new(gpu, &d, sites().collect())?;
        let pass = if passes(inputs, seqs.planned) {
            ffn.arm_cols(gpu, (rows, cols))?;
            let verifies = inputs.verify_reserve > 0;
            Some(Box::new(Pass::new(gpu, &d, &mixers, verifies)?))
        } else {
            None
        };
        let mut units = BatchBufs::new(gpu, hp.n_embd, T_MAX, 1)?;
        units.set_group_max(batch::WALK_UNITS);
        units.set_ring_cap(Some(stream_room_cap(plan, inputs)));
        let prompt_reserve = inputs
            .slots_batch_bytes(plan.machine, seqs.planned)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let body = Body {
            media,
            hp: hp.clone(),
            ctx,
            ckpt: seq::checkpoints(gpu.context(), (hp, ctx), &mut stores)?,
            prefill,
            units,
            prompt_reserve,
            unit_taps: None,
            kinds: described.layers.iter().map(LayerKind::of).collect(),
            k: Kernels::load(gpu, d.stacks)?,
            acts: Acts::new(stream, sites())?,
            words: Words::new(stream, d.roped.rope)?,
            s: Scratch::new(stream, &d, 1)?,
            rows: Rows::new(stream, hp.n_embd)?,
            lane: Lane::new(stream)?,
            mixers,
            stores,
            stage,
            rooms: RoomBook::new(engine, plan.kv_floor),
            ffn,
            shell: TierShell::new(hybrid, glue, hp.n_embd, WHAT),
            taps: None,
            pass,
            feat: None,
            slots,
            embed,
            rope: RopeRows::new(stream, &table, d.roped.rope, ctx)?,
            table,
            stages: Stages {
                row: PinnedStage::new(pinned, hp.n_embd)?,
                cs: PinnedStage::new(pinned, d.roped.rope)?,
                host_cs: Vec::with_capacity(d.roped.rope),
            },
            held: 0,
            turns: Vec::new(),
            seqs,
            tail: None,
            who: Identity::of_load(Arch::Ling33.name(), file, gpu, ctx)?,
            d,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes() + body.ffn.bonus_room(),
            "step rows, mixers, activation forms, lists, routed blocks, a resident bonus, host boundary, \
             slot map, rope rows and the prompt batch's scores",
        )?;
        body.check_prompt_reserve(prompt_reserve)?;
        Ok(body)
    }

    /// The step's device bytes beside the weights and the stores, and what of the prompt batch's the
    /// context sizes: its index scores and the card copy of a layer's rows.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.s.bytes()
            + self.words.bytes()
            + self.rows.bytes()
            + self.lane.bytes()
            + self.acts.bytes()
            + self.ffn.bytes()
            + self.shell.hybrid.boundary().device_bytes()
            + self.slots.buf().num_bytes()
            + self.rope.table.num_bytes()
            + self.prefill.scratch_bytes()
            + self.stage.as_ref().map_or(0, KvStage::bytes)
    }

    /// The layers whose units read their cached rows from the card copy, over the load's life.
    #[must_use]
    pub fn staged_layers(&self) -> u64 {
        self.stage.as_ref().map_or(0, KvStage::opened)
    }

    /// The form the cached latents are stored in, the plan's.
    #[must_use]
    pub fn latent_kv(&self) -> KvSideFmt {
        self.d.roped.kv
    }

    /// The bytes of the stores over the whole context, whatever the rooms back of them
    /// ([`TierRooms::room_mapped`]).
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(Store::bytes).sum()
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

    /// Whether the card holds experts of layer `l`.
    #[must_use]
    pub fn card_experts(&self, l: usize) -> bool {
        self.ffn.card_has(l)
    }
}

/// A cached row's u16 values in the plan's form.
fn kv_row(d: &RopedDims) -> Result<usize, GpuError> {
    d.kv_row().ok_or_else(|| {
        GpuError::shape(
            WHAT,
            format!(
                "a latent of {} values is not whole blocks of {}",
                d.latent, d.kv
            ),
        )
    })
}

/// A sequence's stores, a layer each: a delta layer's state, a latent layer's cached rows in the room `rooms`
/// declares with its indexer's.
pub(crate) fn stores(
    stream: &Arc<CudaStream>,
    (hp, d, ctx): (&Hparams, &Dims, usize),
    (rooms, backings): (&PosLayout, KvBackings),
) -> Result<Vec<Store>, GpuError> {
    let width = kv_row(&d.roped)?;
    (0..hp.n_layer)
        .map(|l| match hp.kind(l) {
            Kind::Kda => Ok(Store::Kda(KdaStore::new(stream, d.kda.shape)?)),
            Kind::Csa => {
                let latent = backings.room(stream, rooms.buffers(l), LATENT_ROOM, ctx)?;
                if (latent.rows(), latent.cols()) != (ctx, width) {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "layer {l}: the plan declares {} rows of {} u16 values; the launches write \
                             {ctx} of {width}",
                            latent.rows(),
                            latent.cols()
                        ),
                    ));
                }
                Ok(Store::Csa {
                    latent,
                    index: IndexStore::new(stream, (&d.index, hp.index_ring()))?,
                })
            }
        })
        .collect()
}

impl<R: RouterEntry> Body<R> {
    /// Refused by name, before anything runs: a media placeholder among `ids`.
    pub(crate) fn text(&self, ids: &[u32]) -> Result<(), GpuError> {
        self.media
            .check(ids)
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))
    }
}

impl<R: RouterEntry> ChainBody for Body<R> {
    type Input = DecodeInput;
    type Host = Body<R>;
    const UNHOSTED_POOL: UnhostedPool = UnhostedPool::NotCarried;

    /// The feature tap's rows of the last step or verify, for a draft on this card.
    fn card_taps(m: &mut GpuModel<Self>, rows: usize) -> Result<Option<CardTaps<'_>>, GpuError> {
        let (gpu, _, body) = m.body_parts("card_taps")?;
        let tap = body.feat.as_mut();
        tap.map(|f| f.step.on_card(gpu.stream(), rows)).transpose()
    }

    fn arch() -> Arch {
        Arch::Ling33
    }

    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        self.text(&[token])?;
        self.embed.row_into(token, self.stages.row.host_mut()?)?;
        Ok(DecodeInput { token, pos })
    }

    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        let DecodeInput { pos, .. } = *input;
        if pos as usize >= self.ctx {
            return Err(GpuError::shape(
                REFRESH,
                format!("position {pos} of a context of {}", self.ctx),
            ));
        }
        self.stands_at(pos)?;
        self.apply_cut(stream)?;
        self.settle(stream)?;
        self.fence(pos + 1)?;
        self.fit(pos as usize, 1)?;
        let (rope, words, st) = (self.d.roped.rope, &mut self.words, &mut self.stages);
        let seen = pos + 1;
        st.host_cs.clear();
        self.table.push(pos, Direction::Forward, &mut st.host_cs);
        st.cs.host_mut()?.copy_from_slice(&st.host_cs);
        st.row
            .upload_into(stream, &mut self.rows.x, self.hp.n_embd)?;
        st.cs.upload_into(stream, &mut words.cs, rope)?;
        write_u32_async(stream, &mut words.pos, pos)?;
        write_u32_async(stream, &mut words.n_keys, seen)?;
        let listed = self.hp.listed_at(seen as usize) as u32;
        write_u32_async(stream, &mut words.listed, listed)?;
        self.held = seen;
        if let Some(f) = self.feat.as_mut() {
            f.step.plan(1);
        }
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        crate::step::enqueue(gpu, w, self, head)
    }

    /// Back to no position held: the stores that hold one position cleared, the rooms' pages past what
    /// the sequence reached given back. The planes of positions keep their rows, each written again before
    /// a step reads it.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.reset_rooms(gpu, |body| body.clear_stores(gpu))
    }

    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        self.give_back_rooms(gpu, parked_keep)
    }

    fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        self.free_card(site, want)
    }

    fn head_eps(&self) -> f32 {
        self.hp.rms_eps
    }

    fn head_norm(&self) -> HeadNorm {
        HeadNorm::Rms
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes()
            + self.scratch_bytes()
            + self.taps.as_ref().map_or(0, Taps::bytes)
            + self.verify_buffers()
            + self.feat.as_ref().map_or(0, FeatureTap::bytes)
    }

    fn layers(&self) -> Range<usize> {
        0..self.mixers.len()
    }

    fn host(&mut self) -> Option<&mut Body<R>> {
        Some(self)
    }
}

impl<R: RouterEntry> TierBody for Body<R> {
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
