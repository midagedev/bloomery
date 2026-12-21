//! Checked placed load and the common model seam of the Ergo body: the plan's card weights (the
//! fused q|k|v stack cut into three stems at the load), each layer's GQA binding, store and two
//! gated joins, the routed block's router and card leg, the shared and dense blocks by name, and
//! the host tier over the routed layers' run with each expert's own output norm. Weights,
//! kernels and scratch belong to the load; the stores and their high-water mark to the sequence.

use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::attention_h128::{
    Binding, Cache, Kernels, Scratch as AttnScratch, split_fused_qkv,
};
use bloomery_gpu::card_leg::{LegShape, Relu2Bufs, Relu2Leg, Relu2Stacks as LegStacks};
use bloomery_gpu::elem::GatedJoin;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencyGlue, ResidencySpec};
use bloomery_gpu::hybrid::{Chain, HostResidency, Hybrid, SlotMap};
use bloomery_gpu::model::{
    ChainBody, HostServed, Rollback, StepMode, hosted_hybrid_tiered, refuse_scratch_past, stage_run,
};
use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::routed_block::{RouteBlock, RouteBufs, RouteDims, RouteLayer, RouterEntry};
use bloomery_gpu::site::{ByName, ByNameKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, GpuModel};
use bloomery_levers::HostCfg;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::ergo::place::PlanInputs;
use model::arch::ergo::{host, names};
use model::embed::EmbedTable;
use model::placement::Plan;
use models::{Ffn, Mixer, ModelSpec, PostExpNorm, Residual, RopeMode};
use runtime::layer::{Layer, MixerKind, ResidualKind, hosted};

use crate::rows::{CardGain, card_ids, f32_row};

pub(crate) const WHAT: &str = "ergo Body";

/// The rows a step holds in flight: the one token's. The host boundary and the card leg's
/// buffers are made for this many rows.
pub const STEP_ROWS: usize = 1;

/// The head width every Ergo attention layer runs at (`attention_h128`).
const HEAD: usize = 128;

/// Ergo's compiled router: the biased sigmoid 256/top-8 instance, the kept scores normalized by
/// their sum and scaled at the launch (`gpu/src/route_body.rs sigmoid_256_8`).
pub type ErgoRouter = bloomery_gpu::route_body::sigmoid_256_8::RouterKernels;

/// The per-replay position. The embedding row is staged before refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepInput {
    pub pos: u32,
}

/// The step's running rows and position words.
pub(crate) struct StepRows {
    /// The layer's input; the next layer's after the feed-forward join.
    pub x: DeviceBuffer<f32>,
    /// The attention join's output: the feed-forward block's input and residual.
    pub x1: DeviceBuffer<f32>,
    /// A dense block's normed input.
    pub xn: DeviceBuffer<f32>,
    pub pos: DeviceBuffer<u32>,
    pub n_keys: DeviceBuffer<u32>,
}

impl StepRows {
    fn new(stream: &CudaStream, hidden: usize) -> Result<Self, GpuError> {
        Ok(Self {
            x: DeviceBuffer::zeroed(stream, hidden)?,
            x1: DeviceBuffer::zeroed(stream, hidden)?,
            xn: DeviceBuffer::zeroed(stream, hidden)?,
            pos: DeviceBuffer::zeroed(stream, 1)?,
            n_keys: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.x, &self.x1, &self.xn]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + self.pos.num_bytes()
            + self.n_keys.num_bytes()
    }
}

/// The feed-forward blocks' step buffers: the up rows and their squares (the widest of the dense
/// and shared blocks), the down row, the shared expert's normed output, the card experts' sum and
/// the block's output (`gated_join_sum`'s `ffn`, mainline's `ffn_out`).
pub(crate) struct FfnRows {
    pub h: DeviceBuffer<f32>,
    pub hr: DeviceBuffer<f32>,
    pub d: DeviceBuffer<f32>,
    pub sh_y: DeviceBuffer<f32>,
    pub acc: DeviceBuffer<f32>,
    pub ffn: DeviceBuffer<f32>,
}

impl FfnRows {
    fn new(stream: &CudaStream, hidden: usize, ff: usize) -> Result<Self, GpuError> {
        Ok(Self {
            h: DeviceBuffer::zeroed(stream, ff)?,
            hr: DeviceBuffer::zeroed(stream, ff)?,
            d: DeviceBuffer::zeroed(stream, hidden)?,
            sh_y: DeviceBuffer::zeroed(stream, hidden)?,
            acc: DeviceBuffer::zeroed(stream, hidden)?,
            ffn: DeviceBuffer::zeroed(stream, hidden)?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.h, &self.hr, &self.d, &self.sh_y, &self.acc, &self.ffn]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum()
    }
}

/// One layer's probe of the step's one row, copied while the taps are armed ([`set_taps`]): the
/// router's picks in rank order, its logits, its scores and the picks' weights (a routed layer's),
/// the feed-forward block's input (the attention join's output, mainline's `ffn_inp`) and its
/// output (mainline's `ffn_out`: a dense block's down row, a routed block's host, card and shared
/// sum), and a routed block's parts of that sum: the normed row every pick reads, the host
/// experts' weighted sum, the card experts' and the shared expert's normed row.
pub(crate) struct Probe {
    pub picks: DeviceBuffer<u32>,
    pub logits: DeviceBuffer<f32>,
    pub probs: DeviceBuffer<f32>,
    pub weights: DeviceBuffer<f32>,
    pub ffn_in: DeviceBuffer<f32>,
    pub ffn_out: DeviceBuffer<f32>,
    pub normed: DeviceBuffer<f32>,
    pub hsum: DeviceBuffer<f32>,
    pub card: DeviceBuffer<f32>,
    pub shared: DeviceBuffer<f32>,
}

impl Probe {
    fn new(stream: &CudaStream, hidden: usize) -> Result<Self, GpuError> {
        Ok(Self {
            picks: DeviceBuffer::zeroed(stream, ErgoRouter::N_USED)?,
            logits: DeviceBuffer::zeroed(stream, ErgoRouter::N_EXPERT)?,
            probs: DeviceBuffer::zeroed(stream, ErgoRouter::N_EXPERT)?,
            weights: DeviceBuffer::zeroed(stream, ErgoRouter::N_USED)?,
            ffn_in: DeviceBuffer::zeroed(stream, hidden)?,
            ffn_out: DeviceBuffer::zeroed(stream, hidden)?,
            normed: DeviceBuffer::zeroed(stream, hidden)?,
            hsum: DeviceBuffer::zeroed(stream, hidden)?,
            card: DeviceBuffer::zeroed(stream, hidden)?,
            shared: DeviceBuffer::zeroed(stream, hidden)?,
        })
    }
}

/// A routed layer's router read back: the picks in rank order, the logits and the scores (the
/// sigmoid of the logits, before the selection bias), [`ErgoRouter::N_EXPERT`] values each, and
/// the weights the picks' rows are summed by, [`ErgoRouter::N_USED`] in the picks' order.
#[derive(Clone, Debug)]
pub struct RouteRow {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub weights: Vec<f32>,
}

/// A routed block's parts of its output, `hidden` values each: `ffn_out` is `host + card +
/// shared`, each a row the step wrote.
#[derive(Clone, Debug)]
pub struct MoeRow {
    /// The normed row every pick and the shared expert read.
    pub normed: Vec<f32>,
    /// The host experts' sum: each pick's down row through its own norm, by its weight.
    pub host: Vec<f32>,
    /// The card experts' sum, as the host's; zeros on a layer with no expert on the card.
    pub card: Vec<f32>,
    /// The shared expert's down row through its norm.
    pub shared: Vec<f32>,
}

/// One layer's [`Probe`] read back.
#[derive(Clone, Debug)]
pub struct ProbeRow {
    /// The router's row; `None` on a dense layer.
    pub route: Option<RouteRow>,
    /// The feed-forward block's input (mainline's `ffn_inp`).
    pub ffn_in: Vec<f32>,
    /// The feed-forward block's output (mainline's `ffn_out`).
    pub ffn_out: Vec<f32>,
    /// The routed block's parts of `ffn_out`; `None` on a dense layer.
    pub moe: Option<MoeRow>,
}

/// One routed layer's card-side facts: its experts on the card, their gain rows in the stacks'
/// order, the norms' epsilons and the shared expert's width, and the tensor names the step reads
/// (made once at the load and checked there: the step builds none).
pub(crate) struct Routed {
    pub n_card: usize,
    pub gain: CardGain,
    pub post_eps: f32,
    pub shared_ff: usize,
    pub shared_eps: f32,
    /// The card experts' up and down stacks, by name: the card leg reads the stacks while
    /// `n_card > 0` (the load's check and [`crate::step`]'s shadow), and the importance collector
    /// keys its up entry by the first at any `n_card` ([`crate::step`]'s front, [`crate::collect`]:
    /// a collecting load holds none on the card).
    pub exps: [String; 2],
    /// The shared expert's up and down sites and its output norm's gain.
    pub shexp: [String; 2],
    pub shexp_norm: String,
}

/// One layer's feed-forward block.
pub(crate) enum Block {
    /// The dense squared-ReLU block of `ff` values: its norm's gain and its up and down sites,
    /// named once at the load.
    Dense {
        ff: usize,
        norm: String,
        sites: [String; 2],
    },
    Routed(Routed),
}

/// One layer's own parts beside its binding and store: the two gated joins and its block.
pub(crate) struct ErgoLayer {
    pub attn_join: GatedJoin,
    pub ffn_join: GatedJoin,
    pub block: Block,
}

/// The Ergo body. Weights, kernels and scratch belong to the load; the stores and their
/// high-water mark to the one resident sequence.
pub struct ErgoBody {
    pub(crate) shell: TierShell<HostRun>,
    pub(crate) cfg: Vec<Layer>,
    pub(crate) bindings: Vec<Binding>,
    pub(crate) stores: Vec<Cache>,
    pub(crate) k: Kernels,
    pub(crate) attention: AttnScratch,
    pub(crate) s: StepRows,
    pub(crate) rope: RopeRows,
    pub(crate) route: RouteBlock<ErgoRouter>,
    pub(crate) route_bufs: RouteBufs<ErgoRouter>,
    pub(crate) leg: Relu2Leg,
    pub(crate) leg_bufs: Relu2Bufs,
    pub(crate) by: ByName,
    pub(crate) by_k: ByNameKernels,
    pub(crate) g32: Gemm32Kernels,
    pub(crate) layers: Vec<ErgoLayer>,
    pub(crate) f: FfnRows,
    pub(crate) embed: EmbedTable,
    row: bloomery_gpu::PinnedStage<f32>,
    pub(crate) slots: Arc<DeviceTensor<u32>>,
    pub(crate) full_kv: model::arch::kv_quant::KvPair,
    pub(crate) at: u32,
    pub(crate) ctx: usize,
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    /// Per layer, the step's row's probe ([`Probe`]) while the taps are armed ([`set_taps`]);
    /// `None` while they are not.
    pub(crate) probes: Option<Vec<Probe>>,
    /// The prompt pass's buffers once made ([`crate::pass::attach`]); `None` steps a prompt.
    pub(crate) pass: Option<crate::pass::Pass>,
}

pub type ErgoModel = GpuModel<ErgoBody>;

/// Layer `l`'s attention, or a named refusal.
fn gqa(spec: &ModelSpec, l: usize) -> Result<&models::Gqa, GpuError> {
    match &spec.layers.get(l).map(|s| &s.mixer) {
        Some(Mixer::Gqa(g)) => Ok(g),
        other => Err(shape(format!("layer {l}: {other:?}, not GQA"))),
    }
}

/// The rope base of the description's roped layers, held to one over them: the table every
/// windowed layer reads (a NoPE layer reads none).
fn rope_base(spec: &ModelSpec) -> Result<f32, GpuError> {
    let mut base = None;
    for l in 0..spec.layers.len() {
        let g = gqa(spec, l)?;
        if g.rope.mode == RopeMode::None {
            continue;
        }
        if g.rope.dims as usize != HEAD {
            return Err(shape(format!(
                "layer {l}: rope over {} dims; the body turns all {HEAD}",
                g.rope.dims
            )));
        }
        match base {
            None => base = Some(g.rope.base),
            Some(b) if b == g.rope.base => {}
            Some(b) => {
                return Err(shape(format!(
                    "layer {l}: rope base {} beside {b}; the body holds one table",
                    g.rope.base
                )));
            }
        }
    }
    base.ok_or_else(|| shape("no roped layer: no window table to build"))
}

impl ErgoBody {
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
    ) -> Result<Self, GpuError> {
        gpu.context().bind_to_thread()?;
        let spec = &inputs.spec;
        let widths = inputs.hp;
        let (experts, used) = (widths.experts, widths.used);
        let (layers, ctx) = stage_run(WHAT, plan, card, spec.layers.len())?;
        if layers != (0..spec.layers.len()) {
            return Err(shape(format!(
                "card {card} carries layers {layers:?} of {}; the body runs the whole trunk on one card",
                spec.layers.len()
            )));
        }
        let hidden = spec.hidden as usize;
        let cfg: Vec<_> = spec.layers.iter().map(Layer::of).collect();
        for (l, kind) in cfg.iter().enumerate() {
            if kind.mixer != MixerKind::Gqa || kind.residual != ResidualKind::Gated {
                return Err(shape(format!(
                    "layer {l}: {kind:?}, not gated-residual GQA"
                )));
            }
        }
        if ErgoRouter::N_EXPERT != experts || ErgoRouter::N_USED != used {
            return Err(shape(format!(
                "{experts} experts top {used}; the compiled router runs {} top {}",
                ErgoRouter::N_EXPERT,
                ErgoRouter::N_USED
            )));
        }
        let run = hosted(&spec.layers).map_err(|e| shape(e.to_string()))?;
        let map = SlotMap::of_plan_tiers(plan, card, &[], run.clone(), experts)?;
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
        let table = RopeTable::new(&RopeSpec::window(rope_base(spec)?, HEAD))?;
        let rope = RopeRows::new(gpu.stream(), &table, HEAD, ctx)?;
        let slots = Arc::new(DeviceTensor::upload(
            gpu.stream(),
            &map.stage_view(),
            run.len(),
            experts,
        )?);
        let mut route_layers = Vec::with_capacity(spec.layers.len());
        let mut ergo_layers = Vec::with_capacity(spec.layers.len());
        let mut sites = Vec::new();
        let mut widest = 0;
        let mut expert_ff = None;
        let mut scale = None;
        for (l, s) in spec.layers.iter().enumerate() {
            let Residual::Gated { eps: join_eps } = s.residual else {
                return Err(shape(format!(
                    "layer {l}: {:?}, not the gated join",
                    s.residual
                )));
            };
            let join = |gain: String, scale: String| -> Result<GatedJoin, GpuError> {
                GatedJoin::load(
                    gpu.stream(),
                    &f32_row(file, &gain, hidden)?,
                    &f32_row(file, &scale, hidden)?,
                    join_eps,
                )
            };
            let attn_join = join(names::post_attention_norm(l), names::attn_resid_scale(l))?;
            let ffn_join = join(names::post_ffw_norm(l), names::ffn_resid_scale(l))?;
            let block = match &s.ffn {
                Ffn::Dense { ff, act } => {
                    if *act != models::Act::ReluSqr {
                        return Err(shape(format!(
                            "layer {l}: a dense {act:?} block; the body runs the squared ReLU"
                        )));
                    }
                    route_layers.push(None);
                    let dense = [names::ffn_up(l), names::ffn_down(l)];
                    sites.extend(dense.iter().cloned());
                    widest = widest.max(*ff as usize);
                    let norm = names::ffn_norm(l);
                    w.f32_buf(WHAT, &norm)?;
                    Block::Dense {
                        ff: *ff as usize,
                        norm,
                        sites: dense,
                    }
                }
                Ffn::Moe(moe) => {
                    let Some(PostExpNorm::PerExpert { eps: post_eps }) = moe.post_exp_norm else {
                        return Err(shape(format!(
                            "layer {l}: output norm {:?}, not each expert's own",
                            moe.post_exp_norm
                        )));
                    };
                    let shared = moe.shared.as_ref().ok_or_else(|| {
                        shape(format!("layer {l}: a routed block with no shared expert"))
                    })?;
                    let shared_eps = shared.out_norm.ok_or_else(|| {
                        shape(format!("layer {l}: the shared expert has no output norm"))
                    })?;
                    if *expert_ff.get_or_insert(moe.expert_ff) != moe.expert_ff {
                        return Err(shape(format!(
                            "layer {l}: experts of {} values beside {expert_ff:?}; the leg's \
                             buffers hold one width",
                            moe.expert_ff
                        )));
                    }
                    route_layers.push(Some(RouteLayer {
                        norm: names::ffn_norm(l),
                        router: names::ffn_gate_inp(l),
                        bias: moe.router.bias.then(|| names::exp_probs_b(l)),
                        row_off: map
                            .row_offset(l)
                            .ok_or_else(|| shape(format!("layer {l}: no row in the slot map")))?,
                    }));
                    let shexp = [names::ffn_up_shexp(l), names::ffn_down_shexp(l)];
                    sites.extend(shexp.iter().cloned());
                    widest = widest.max(shared.ff as usize);
                    let shexp_norm = names::ffn_post_shexp_norm(l);
                    w.f32_buf(WHAT, &shexp_norm)?;
                    let ids = card_ids(&map, l)?;
                    let gain = CardGain::of(gpu, (file, w), l, &ids, (experts, hidden))?;
                    if *scale.get_or_insert(moe.router.scale) != moe.router.scale {
                        return Err(shape(format!(
                            "layer {l}: router scale {} beside {scale:?}; the block holds one",
                            moe.router.scale
                        )));
                    }
                    Block::Routed(Routed {
                        n_card: ids.len(),
                        gain,
                        post_eps,
                        shared_ff: shared.ff as usize,
                        shared_eps,
                        exps: [names::ffn_up_exps(l), names::ffn_down_exps(l)],
                        shexp,
                        shexp_norm,
                    })
                }
            };
            ergo_layers.push(ErgoLayer {
                attn_join,
                ffn_join,
                block,
            });
        }
        let expert_ff = expert_ff.ok_or_else(|| shape("no routed layer"))? as usize;
        let scale = scale.ok_or_else(|| shape("no routed layer"))?;
        let route = RouteBlock::new(
            gpu,
            w,
            WHAT,
            (route_layers, &slots),
            RouteDims {
                embd: hidden,
                rms_eps: spec.rms_eps,
                scale,
            },
        )?;
        let by = ByName::for_sites(gpu, w, sites.iter().map(String::as_str), STEP_ROWS)?;
        let leg_bufs = Relu2Bufs::with_post(
            gpu.stream(),
            LegShape {
                cap: STEP_ROWS,
                slots_per_col: used,
                n: hidden,
                ff: expert_ff,
            },
        )?;
        for (l, layer) in ergo_layers.iter().enumerate() {
            if let Block::Routed(r) = &layer.block
                && r.n_card > 0
            {
                let [up, down] = &r.exps;
                LegStacks::of(w, [up.as_str(), down.as_str()])
                    .and_then(|stacks| stacks.check(r.n_card, leg_bufs.shape()))
                    .map_err(|e| shape(format!("layer {l}: the card's stacks: {e}")))?;
            }
        }
        let hybrid = hosted_hybrid_tiered(
            (gpu, file, plan),
            (run.clone(), map),
            (host_cfg, set, &glue),
            (
                HostWidths {
                    embd: hidden,
                    ff: expert_ff,
                    n_used: used,
                },
                STEP_ROWS,
            ),
            None,
            |src| {
                run.clone()
                    .map(|l| host::layer(src, spec, l))
                    .collect::<Result<Vec<_>, _>>()
            },
        )?;
        let embed = EmbedTable::new(Arc::clone(file), &names::token_embd(), hidden)?;
        if embed.n_vocab() != spec.vocab as usize {
            return Err(shape(format!(
                "embedding vocabulary {} differs from {}",
                embed.n_vocab(),
                spec.vocab
            )));
        }
        let body = Self {
            shell: TierShell::new(hybrid, glue, hidden, WHAT),
            k: Kernels::load(gpu)?,
            attention: AttnScratch::new(gpu, &bindings, STEP_ROWS)?,
            s: StepRows::new(gpu.stream(), hidden)?,
            route_bufs: RouteBufs::new(gpu.stream(), STEP_ROWS)?,
            leg: Relu2Leg::load(gpu)?,
            leg_bufs,
            by,
            by_k: ByNameKernels::load(gpu)?,
            g32: Gemm32Kernels::load(gpu.context())?,
            f: FfnRows::new(gpu.stream(), hidden, widest)?,
            layers: ergo_layers,
            cfg,
            bindings,
            stores,
            rope,
            route,
            embed,
            row: bloomery_gpu::PinnedStage::new(gpu.context(), hidden)?,
            slots,
            full_kv,
            at: 0,
            ctx,
            hidden,
            eps: spec.rms_eps,
            probes: None,
            pass: None,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes(),
            "step rows, attention, joins, router, card leg, by-name sites, rope, gathered gain \
             rows and slot map",
        )?;
        Ok(body)
    }

    /// A single-sequence placed load with the plan's expert residency for the model's life
    /// (`Residency::Off`): the experts stay where the plan put them, so the card's gain rows,
    /// gathered once in its stacks' order, stay its experts'. A plan that names an expert tier
    /// card is refused by name (`PlanInputs::tier_reserve` is none: the planner refuses it first).
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
    ) -> Result<ErgoModel, GpuError> {
        let run = hosted(&inputs.spec.layers).map_err(|e| shape(e.to_string()))?;
        let residency = ResidencySpec::hosted(
            Residency::Off,
            inputs.hp.used,
            STEP_ROWS,
            Arc::new(crate::tier::Relu2Stacks::of(&inputs.model, run.len())?),
        );
        let spec = &inputs.spec;
        let mut m = GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            residency,
            |stream, file, layers, w| {
                for l in layers {
                    split_fused_qkv(file, w, stream, l, gqa(spec, l)?)?;
                }
                Ok(())
            },
            |gpu, file, w, set, glue| {
                Self::load(gpu, file, w, (plan, inputs, card), host, (set, glue))
            },
        )?;
        let (gpu, _, body) = m.body_parts(WHAT)?;
        body.start_residency(gpu)?;
        Ok(m)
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
        self.attention.bytes()
            + self.s.bytes()
            + self.f.bytes()
            + self.route_bufs.bytes()
            + self.route.bytes()
            + self.leg_bufs.bytes()
            + self.by.bytes()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.attn_join.bytes()
                        + l.ffn_join.bytes()
                        + match &l.block {
                            Block::Routed(r) => r.gain.bytes(),
                            Block::Dense { .. } => 0,
                        }
                })
                .sum::<usize>()
            + self.k.bytes()
            + self.rope.table.num_bytes()
            + self.shell.hybrid.boundary().device_bytes()
            + self.slots.buf().num_bytes()
    }
    /// The experts each routed layer holds on the card, in layer order (0 on a dense layer).
    pub fn card_experts(&self) -> Vec<usize> {
        self.layers
            .iter()
            .map(|l| match &l.block {
                Block::Routed(r) => r.n_card,
                Block::Dense { .. } => 0,
            })
            .collect()
    }
    /// Whether layer `l`'s card gain rows were gathered at the load (the card holds its experts
    /// in another order than the ids from 0); `None` on a dense layer.
    pub fn gain_gathered(&self, l: usize) -> Option<bool> {
        match &self.layers.get(l)?.block {
            Block::Routed(r) => Some(matches!(r.gain, CardGain::Gathered(_))),
            Block::Dense { .. } => None,
        }
    }
    /// The prompt pass's buffers once made ([`crate::pass::attach`]); `None` steps a prompt.
    pub fn pass(&self) -> Option<&crate::pass::Pass> {
        self.pass.as_ref()
    }
    /// Whether a cut to `n` positions keeps what a prompt at `n` reads: a full layer's plane holds
    /// every position, and a windowed layer's ring holds `[end - rows, end)`, of which the prompt
    /// at `n` reads down to `n - window + 1` ([`runtime::stores::cut_depth_keeps`]). The depth is
    /// measured from the greatest written end (`at`), not the position the model stands at: a
    /// rollback never restores a ring, and rows written past a cut stay there until written over.
    /// Every layer must keep its keys; a layer that does not refuses the cut for the body.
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

    /// Per layer, the expert ids the router picked for the last step's row, in rank order:
    /// `None` on a dense layer. Waits for the stream. Refused by name while the taps are not
    /// armed ([`set_taps`]).
    pub fn picks(&self, gpu: &Gpu) -> Result<Vec<Option<Vec<u32>>>, GpuError> {
        Ok(self
            .probes(gpu)?
            .into_iter()
            .map(|p| p.route.map(|r| r.ids))
            .collect())
    }

    /// Per layer, the last step's row's probe read back ([`ProbeRow`]). Waits for the stream.
    /// Refused by name while the taps are not armed ([`set_taps`]).
    pub fn probes(&self, gpu: &Gpu) -> Result<Vec<ProbeRow>, GpuError> {
        let Some(probes) = &self.probes else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "the probe taps: set_taps(true) arms them",
            });
        };
        let stream = gpu.stream();
        probes
            .iter()
            .zip(&self.layers)
            .map(|(p, layer)| {
                let (route, moe) = match layer.block {
                    Block::Routed(_) => (
                        Some(RouteRow {
                            ids: p.picks.to_host_vec(stream)?,
                            logits: p.logits.to_host_vec(stream)?,
                            probs: p.probs.to_host_vec(stream)?,
                            weights: p.weights.to_host_vec(stream)?,
                        }),
                        Some(MoeRow {
                            normed: p.normed.to_host_vec(stream)?,
                            host: p.hsum.to_host_vec(stream)?,
                            card: p.card.to_host_vec(stream)?,
                            shared: p.shared.to_host_vec(stream)?,
                        }),
                    ),
                    Block::Dense { .. } => (None, None),
                };
                Ok(ProbeRow {
                    route,
                    ffn_in: p.ffn_in.to_host_vec(stream)?,
                    ffn_out: p.ffn_out.to_host_vec(stream)?,
                    moe,
                })
            })
            .collect()
    }
}

impl ChainBody for ErgoBody {
    type Input = StepInput;
    type Host = ErgoBody;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;
    fn arch() -> Arch {
        Arch::Ergo
    }
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepInput, GpuError> {
        if pos as usize >= self.ctx {
            return Err(shape(format!("position {pos} past context {}", self.ctx)));
        }
        self.embed.row_into(token, self.row.host_mut()?)?;
        Ok(StepInput { pos })
    }
    fn refresh(&mut self, stream: &CudaStream, input: &StepInput) -> Result<(), GpuError> {
        self.row.upload_into(stream, &mut self.s.x, self.hidden)?;
        bloomery_gpu::write_u32_async(stream, &mut self.s.pos, input.pos)?;
        bloomery_gpu::write_u32_async(stream, &mut self.s.n_keys, input.pos + 1)?;
        self.at = self.at.max(input.pos + 1);
        Ok(())
    }
    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        crate::step::enqueue(gpu, w, self, head)
    }
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.shell.hybrid.settle(gpu.stream())?;
        self.at = 0;
        Ok(())
    }
    fn head_eps(&self) -> f32 {
        self.eps
    }
    fn resident_bytes(&self) -> usize {
        self.store_bytes()
            + self.scratch_bytes()
            + self.pass.as_ref().map_or(0, crate::pass::Pass::bytes)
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

impl TierBody for ErgoBody {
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

/// Take back the positions from `pos` on, so the next step runs at `pos`: the ring's rows are
/// addressed by position, so the prompt at `pos` writes over the rows it took back and reads the
/// keys below `pos` where every layer still holds them ([`ErgoBody::cut_keeps`]). A cut a window
/// layer's ring cannot serve is refused by name and the body stands where it did; nothing is
/// enqueued.
impl Rollback for ErgoBody {
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        if !self.cut_keeps(pos, pos) {
            return Err(shape(format!(
                "rollback to {pos} from the written end {} loses ring keys; reset and refeed",
                self.at
            )));
        }
        Ok(())
    }
}

/// One resident sequence's device stores and greatest written end.
pub struct Seq {
    stores: Vec<Cache>,
    at: u32,
}

impl bloomery_gpu::model::Slots for ErgoBody {
    type Seq = Seq;

    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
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

impl Drop for ErgoBody {
    fn drop(&mut self) {
        self.shell.hybrid.stop_swap();
    }
}

/// Arm or disarm the per-layer stream taps (each layer's output at the step's one row) and
/// probes ([`Probe`]) of a loaded body, under eager steps (a capture then carries them).
pub fn set_taps(m: &mut ErgoModel, on: bool) -> Result<(), GpuError> {
    m.set_mode(StepMode::Eager);
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.probes = if on {
        Some(
            (0..body.cfg.len())
                .map(|_| Probe::new(gpu.stream(), body.hidden))
                .collect::<Result<_, _>>()?,
        )
    } else {
        None
    };
    body.shell.set_taps(gpu, body.cfg.len(), on)
}

/// One routed layer's planted route ([`plant_routes`]): the picks and their scaled weights,
/// [`ErgoRouter::N_USED`] each.
pub type Route = (Vec<u32>, Vec<f32>);

/// Plant the routes the next steps take ([`RouteBufs::plant`]): per layer of the load, `Some`
/// picks and weights ([`ErgoRouter::N_USED`] each) on a routed layer, written over the router's
/// own after its launch, or `None` (the router's own picks: a plant the layer holds is taken
/// back); `routes` itself `None` takes every plant back. A plant puts the model in eager steps
/// ([`StepMode::Eager`], as [`set_taps`]: a captured graph does not carry a plant, and a later
/// `Graph` step with one standing is refused by name when it captures). A gate's forced arm: the
/// oracle's routes taken, so an exchange of picks at a near tie cannot part the chain. Refused by
/// name: a plant on a dense layer, a list of another length than the load's layers, and
/// [`RouteBufs::plant`]'s refusals; a refused list leaves no plant standing.
pub fn plant_routes(m: &mut ErgoModel, routes: Option<&[Option<Route>]>) -> Result<(), GpuError> {
    let Some(routes) = routes else {
        m.body_parts(WHAT)?.2.route_bufs.unplant();
        return Ok(());
    };
    m.set_mode(StepMode::Eager);
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let planted = plant_all(gpu, body, routes);
    if planted.is_err() {
        body.route_bufs.unplant();
    }
    planted
}

/// [`plant_routes`]' layers, one by one.
fn plant_all(gpu: &Gpu, body: &mut ErgoBody, routes: &[Option<Route>]) -> Result<(), GpuError> {
    if routes.len() != body.layers.len() {
        return Err(shape(format!(
            "a route plant of {} layers on a load of {}",
            routes.len(),
            body.layers.len()
        )));
    }
    for (l, (r, layer)) in routes.iter().zip(&body.layers).enumerate() {
        match (r, &layer.block) {
            (None, _) => body.route_bufs.unplant_layer(l),
            (Some((ids, w)), Block::Routed(_)) => {
                body.route_bufs.plant(gpu.stream(), l, (ids, w))?;
            }
            (Some(_), Block::Dense { .. }) => {
                return Err(shape(format!("a route planted on dense layer {l}")));
            }
        }
    }
    Ok(())
}

pub(crate) fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}
