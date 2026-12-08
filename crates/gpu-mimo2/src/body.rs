//! The MiMo-V2.6-Flash body: the load, the stores, the step's buffers and
//! [`Body`] behind `GpuModel`.
//!
//! All 48 layers are one card's chain: the dense layer 0 and 47 routed layers
//! whose experts run on the card where the plan puts them
//! ([`bloomery_gpu::card_experts`]: the common per-slot pair, in the host leg's
//! shadow), on the plan's expert tier card ([`crate::tier`]) and on the host
//! tier otherwise. Each layer is a GQA attention over its store — a window
//! layer a ring of the plan's rows, a full layer the plane of every position —
//! and a block; the step is [`crate::program`]'s walk, one token at a time. A
//! pass of several slots' rows, one row each, is `slots`'s walk over the same
//! layers (there is no verify pass of several rows of one sequence and no
//! draft). A prompt is fed by the step an id or in batches of up to a union's
//! columns ([`prefill`]), which leave the model in the same state bit for bit.
//! A sequence saved between calls is [`seq`]: every layer's K and V on the
//! host, a full layer's rows up to the position and a window layer the ring its
//! store holds. The embedding is a host row, dequantized per step and copied
//! into `x` before the launch.
//!
//! The body serves resident sequence slots ([`Slots`]): a sequence is its
//! layers' stores ([`Seq`]), and a select exchanges those handles while the
//! model parks each slot's captured steps and position. Everything else is
//! the load's, one for whichever slot is live: the step's buffers (and, on a
//! load of several sequences, the buffers of a pass of `slots::MAX_ROWS`
//! rows), the batch feed's arena (written and read inside one call), the rope
//! tables, the host tier and the taps.
//!
//! What the load refuses, by name: a plan of other than one stage card, more
//! expert tier cards than the host tier serves, an expert tier card on a load
//! of several sequences (their pass runs their rows as columns of one row, and
//! the tier's handoff writes one), card experts whose stacks are not resident
//! in the rows the slot map counts, a description whose layers the K192
//! kernels or the routed block do not run ([`facts::attn_args`],
//! [`facts::block_args`]), a resident weight of
//! other rows than the description's, a non-finite sink, stores whose bytes
//! are not the plan's, a scratch past the plan's term, and a prompt batch's
//! shared buffers and first unit past the plan's reserve for them
//! ([`place::prompt_reserve_bytes`]), and a tiered load's own buffers past the
//! plan's tier reserve ([`place::tier_reserve_bytes`]).

use bloomery_gpu::DeviceBufferRaw;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use bloomery_gpu::card_experts::CardExperts;
use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::flash_gqa::{self, FlashGqaKernels, HEAD, HEAD_K192};
use bloomery_gpu::head::Head;
use bloomery_gpu::host::PassKind;
use bloomery_gpu::host::leg_tier::{self, Hang, LegOpen};
use bloomery_gpu::host::run::{HostRun, HostWidths};
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::host::swap::{PassReport, Residency};
use bloomery_gpu::host::swap_source::{FileSwap, ResidencyGlue, ResidencySpec};
use bloomery_gpu::host::tier::TierOpen;
use bloomery_gpu::hybrid::{Boundary, BoundaryShape, Chain, HostResidency, Hybrid, SlotMap};
use bloomery_gpu::model::{
    CardBytes, ChainBody, HostServed, Rollback, Slots, StepMode, refuse_reserve_past,
    refuse_scratch_past, stage_run,
};
use bloomery_gpu::rope_neox::{ROT_K192, RopeNeoxKernels};
use bloomery_gpu::rope_table::{RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::routed_block::{RouteBlock, RouteBufs, RouteDims, RouteLayer};
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, GpuModel};
use bloomery_gpu_deepseek41::block::{BlockPlan, BlockScratch, KBlockKernels};
use bloomery_gpu_deepseek41::experts::ExpertKernels;
use bloomery_gpu_deepseek41::router::mimo2::{N_EXPERT, N_USED, RouterKernels};
use bloomery_levers::HostCfg;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::mimo2::names;
use model::arch::mimo2::place::{self, PlanInputs, Rows};
use model::arch::mimo2::program::{self as facts, AttnArgs, AttnBuilt, BlockArgs, RouterBuilt};
use model::embed::EmbedTable;
use model::placement::Plan;
use runtime::layer::{FfnKind, Layer, ResidualKind, hosted};

use crate::attn::{AttnNames, checked_sinks};
use crate::card;
use crate::ffn::{FfnNames, routed_layers};
use crate::program;
use crate::swap;
use crate::tier::{self, TierBatch, TierParts};

#[path = "prefill.rs"]
pub mod prefill;
#[path = "seq.rs"]
pub mod seq;
#[path = "slots.rs"]
pub(crate) mod slots;
use prefill::PromptState;

/// What the body's errors name.
pub(crate) const WHAT: &str = "mimo2 Body";

/// The MiMo model: one card, the skeleton over this body.
pub type Mimo2Model = GpuModel<Body>;

/// The kernels the step launches besides `Gpu`'s own, loaded once.
pub(crate) struct Kernels {
    pub rope: RopeNeoxKernels,
    pub flash: FlashGqaKernels,
    pub experts: ExpertKernels,
    /// The K-quant dense block's kernels: `None` on a file whose dense block is q8_0.
    pub block: Option<KBlockKernels>,
}

impl Kernels {
    fn load(gpu: &Gpu, k_block: bool) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            rope: RopeNeoxKernels::load(ctx)?,
            flash: FlashGqaKernels::load(ctx)?,
            experts: ExpertKernels::load(ctx)?,
            block: k_block.then(|| KBlockKernels::load(gpu)).transpose()?,
        })
    }
}

/// The file's widths and constants the launches take, read once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dims {
    pub embd: usize,
    /// Query heads, every layer's.
    pub heads: usize,
    pub rms_eps: f32,
    /// `expert_weights_scale`.
    pub scale: f32,
    /// The scores' scale, `1/√192`.
    pub score_scale: f32,
}

/// One layer's programs and the values its launches take.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerCfg {
    pub kind: Layer,
    pub attn: AttnArgs,
    /// The layer's rope table, an index into the body's tables.
    pub rope: usize,
    pub ffn: BlockArgs,
    /// A dense layer's block by its file's types ([`BlockPlan`]); `None` on a routed layer.
    pub block: Option<BlockPlan>,
    /// The layer's row in the slot map's card copy, as a word offset
    /// ([`SlotMap::row_offset`]); 0 on a dense layer.
    pub row_off: usize,
}

/// A layer's tensor names, made at load.
pub(crate) struct LayerNames {
    pub attn: AttnNames,
    pub ffn: FfnNames,
}

/// A layer's cache: its key plane of `kv_heads · rows` rows of 192 f16 and its
/// value plane of `kv_heads · rows` rows of 128, as the f16 bits the append
/// writes. `rows` is the context on a full layer and on a window layer whose
/// ring fills the context, and the ring's height otherwise.
pub(crate) struct Store {
    pub k: DeviceBuffer<u16>,
    pub v: DeviceBuffer<u16>,
    /// Rows one key head holds.
    pub rows: usize,
}

impl Store {
    fn new(stream: &CudaStream, kv_heads: usize, rows: usize) -> Result<Store, GpuError> {
        Ok(Store {
            k: DeviceBuffer::zeroed(stream, kv_heads * rows * HEAD_K192)?,
            v: DeviceBuffer::zeroed(stream, kv_heads * rows * HEAD)?,
            rows,
        })
    }

    fn bytes(&self) -> usize {
        self.k.num_bytes() + self.v.num_bytes()
    }
}

/// Device bytes of a store of `kv_heads` key heads and `rows` rows: the key
/// and value planes [`Store::new`] allocates.
fn store_device_bytes(kv_heads: usize, rows: usize) -> usize {
    kv_heads
        .saturating_mul(rows)
        .saturating_mul(HEAD_K192 + HEAD)
        * size_of::<u16>()
}

/// Rows layer `layer` holds, from the plan's layout. Refused by name when
/// that count is not in `1..=ctx`.
fn plan_rows(
    kv: &place::KvLayout,
    layer: usize,
    ctx_max: u64,
    ctx: usize,
) -> Result<usize, GpuError> {
    let rows = kv.rows_at(layer, ctx_max);
    usize::try_from(rows)
        .ok()
        .filter(|&r| (1..=ctx).contains(&r))
        .ok_or_else(|| {
            shape(format!(
                "layer {layer}: the plan counts {rows} rows in stores of {ctx}"
            ))
        })
}

/// Rows one layer holds under `choice`: [`Rows::count`], with no window on a
/// full layer (`window == 0`).
fn rows_for(choice: Rows, window: usize, ctx: usize) -> usize {
    let window = (window != 0).then_some(window as u64);
    usize::try_from(choice.count(window, ctx as u64))
        .expect("row count is bounded by ctx and therefore fits usize")
}

/// One rope base's table on the card: the K192 rows at base `theta`. The full
/// and the window layers turn by their own bases (`rope.freq_base`,
/// `rope.freq_base_swa`), so a layer reads the table of its own.
pub(crate) struct RopeBase {
    pub theta: f32,
    pub rows: RopeRows,
}

impl RopeBase {
    /// Rows `0..ctx` of the table at base `theta`. Load-time only.
    fn new(stream: &CudaStream, theta: f32, ctx: usize) -> Result<RopeBase, GpuError> {
        let table = RopeTable::new(&RopeSpec::window(theta, ROT_K192))?;
        Ok(RopeBase {
            theta,
            rows: RopeRows::new(stream, &table, ROT_K192, ctx)?,
        })
    }
}

/// Every buffer the step writes or reads besides the stores, one token's (or
/// a pass's rows', [`Scratch::new`]).
pub(crate) struct Scratch {
    /// The layer's input and output: the embedding writes it before the
    /// chain, and each layer's block writes it back (the last layer's output
    /// goes to the head's input instead).
    pub x: DeviceBuffer<f32>,
    /// The residual after the attention.
    pub x1: DeviceBuffer<f32>,
    /// A sub-layer's normed input, and its projection's output.
    pub xn: DeviceBuffer<f32>,
    pub out: DeviceBuffer<f32>,
    /// The fused q·k·v rows of the widest layer, the roped query heads, the
    /// flash's partials and its output rows.
    pub qkv: DeviceBuffer<f32>,
    pub q: DeviceBuffer<f32>,
    pub part_v: DeviceBuffer<f32>,
    pub part_ms: DeviceBuffer<f32>,
    pub y: DeviceBuffer<f32>,
    /// The dense block's gate·up·SwiGLU rows.
    pub h: DeviceBuffer<f32>,
    /// The K-quant dense block's buffers: `None` on a file whose dense block is q8_0.
    pub block: Option<BlockScratch>,
    /// The routed block's buffers: the router's results and each slot's place.
    pub route: RouteBufs<RouterKernels>,
    /// The step's position, and its live key count (`pos + 1`).
    pub pos: DeviceBuffer<u32>,
    pub n_keys: DeviceBuffer<u32>,
}

impl Scratch {
    /// The buffers for `rows` tokens of a model of `d`, `qkv` values a token
    /// of the widest layer and `ff` the widest dense block, `blocks` the dense
    /// blocks' plans with their widths: the step's at one row, a pass's at its
    /// rows (the flash's partials for that many rows, which its launches
    /// share one after another; the K-quant dense block's buffers are one
    /// row's, its columns run one after another). Load-time only.
    pub(crate) fn new(
        stream: &CudaStream,
        d: &Dims,
        (qkv, ff): (usize, usize),
        blocks: impl IntoIterator<Item = (BlockPlan, usize)>,
        rows: usize,
    ) -> Result<Scratch, GpuError> {
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n);
        Ok(Scratch {
            x: z(rows * d.embd)?,
            x1: z(rows * d.embd)?,
            xn: z(rows * d.embd)?,
            out: z(rows * d.embd)?,
            qkv: z(rows * qkv)?,
            q: z(rows * d.heads * HEAD_K192)?,
            part_v: z(flash_gqa::partials_v_len(rows, d.heads))?,
            part_ms: z(flash_gqa::partials_ms_len(rows, d.heads))?,
            y: z(rows * d.heads * HEAD)?,
            h: z((rows * ff).max(1))?,
            block: BlockScratch::new(stream, d.embd, blocks)?,
            route: RouteBufs::new(stream, rows)?,
            pos: DeviceBuffer::zeroed(stream, rows)?,
            n_keys: DeviceBuffer::zeroed(stream, rows)?,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let f = [
            &self.x,
            &self.x1,
            &self.xn,
            &self.out,
            &self.qkv,
            &self.q,
            &self.part_v,
            &self.part_ms,
            &self.y,
            &self.h,
        ];
        f.iter().map(|b| b.num_bytes()).sum::<usize>()
            + self.block.as_ref().map_or(0, BlockScratch::bytes)
            + self.route.bytes()
            + self.pos.num_bytes()
            + self.n_keys.num_bytes()
    }
}

/// The token embedding as the host reads it: the shared table's rows of a
/// type [`EmbedTable`] reads, one dequantized per step.
struct Embedding {
    table: EmbedTable,
    row: bloomery_gpu::PinnedStage<f32>,
}

impl Embedding {
    fn new(
        ctx: &Arc<cuda_core::CudaContext>,
        file: Arc<Split>,
        n_embd: usize,
    ) -> Result<Embedding, GpuError> {
        let name = names::token_embd();
        let table = EmbedTable::new(file, &name, n_embd)?;
        Ok(Embedding {
            table,
            row: bloomery_gpu::PinnedStage::new(ctx, n_embd)?,
        })
    }

    /// Row `token`, dequantized into pinned staging; a token past the
    /// vocabulary is refused by name.
    fn fill(&mut self, token: u32) -> Result<(), GpuError> {
        self.table.row_into(token, self.row.host_mut()?)?;
        Ok(())
    }

    /// Row `token`, dequantized into `row` (one row of `n_embd` values);
    /// refused as [`Embedding::fill`] refuses.
    fn fill_into(&self, token: u32, row: &mut [f32]) -> Result<(), GpuError> {
        self.table.row_into(token, row)?;
        Ok(())
    }
}

/// One step's host values: its position.
#[derive(Clone, Copy, Debug)]
pub struct StepInput {
    pos: u32,
}

/// The MiMo body. Field order is drop order: the shell, whose host tier (its
/// lock over the host set and its page windows) comes first, before the
/// buffers.
pub struct Body {
    /// The host tier, the residency glue and the taps ([`TierShell`]); the
    /// glue holds the load's residency side: the machine's source and shape,
    /// which [`HostServed::start_residency`] starts once the body's pieces
    /// are sized, [`ResidencyGlue::off`] under [`Residency::Off`].
    shell: TierShell<HostRun>,
    layers: Range<usize>,
    cfg: Vec<LayerCfg>,
    names: Vec<LayerNames>,
    dims: Dims,
    k: Kernels,
    s: Scratch,
    /// The buffers of a pass of several slots' rows, on a load planned for
    /// several sequences ([`slots`]).
    pass: Option<slots::PassBufs>,
    /// The card's routed experts and the step's buffers they run in.
    card: CardExperts,
    stores: Vec<Store>,
    /// One table a distinct rope base.
    ropes: Vec<RopeBase>,
    /// The slot map's card copy, the host run's rows. The host tier holds the
    /// host copy, and the residency machine, when the load runs one, moves
    /// both.
    slots: Arc<DeviceTensor<u32>>,
    /// The routed layers' router, handoff and tensors, over `slots`.
    routed: RouteBlock<RouterKernels>,
    /// The stage card's side of the expert tier card, on a load that hangs one.
    tier: Option<TierParts>,
    embd: Embedding,
    /// The position bound: a step at or past it is refused. A ring layer's
    /// store is shorter; this stays the bound of the rope table and of the
    /// live key count.
    ctx: usize,
    /// Rows each layer of a sequence the load planned holds, from the plan's
    /// layout. The live stores can be a sequence made beside that plan
    /// ([`Body::new_seq_rows`]).
    seq_rows: Vec<usize>,
    /// The greatest position the live sequence may have written. A cut
    /// measures its depth from here, and nothing here moves it backward: a
    /// rollback leaves the rows in place, so a later cut still has to see
    /// the overwritten end. Reset clears it. A swap parks it on the sequence.
    at: u32,
    /// The position [`ChainBody::decode_input`] accepted and the step has not
    /// stood past yet. A capture enqueues the chain with this clear, so the
    /// capture does not move [`Body::at`].
    pending: Option<u32>,
    /// How a prompt is fed, and the batch feed's buffers.
    prompt: PromptState,
    /// The resident sequences the load's plan counts, the live one included
    /// ([`Body::open_placed_slots`]), and the ones made so far.
    slots_planned: usize,
    slots_made: usize,
    /// The residency the body was loaded with: `off` keeps the load's slot map
    /// for the model's life.
    residency: Residency,
    /// The load a saved sequence belongs to. A resume onto another file, card
    /// or context is refused by name.
    who: Identity,
}

/// The walk's parts, lent apart from the host tier.
pub(crate) struct Parts<'s> {
    pub k: &'s Kernels,
    pub d: &'s Dims,
    pub cfg: &'s [LayerCfg],
    pub names: &'s [LayerNames],
    pub s: &'s mut Scratch,
    pub card: &'s mut CardExperts,
    pub stores: &'s mut [Store],
    pub ropes: &'s [RopeBase],
    pub routed: &'s RouteBlock<RouterKernels>,
    /// The stage card's side of the expert tier card, on a load that hangs one.
    pub tier: Option<&'s mut TierParts>,
    pub taps: Option<&'s mut [DeviceBuffer<f32>]>,
    pub ctx: usize,
}

/// A shape the kernels have no geometry for, by name.
pub(crate) fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::Shape {
        what: WHAT,
        detail: detail.into(),
    }
}

/// The resident weight `name` holds `rows` rows of `k` values, in q8_0 when
/// `q8_0` and in f32 otherwise: a weight of other shapes would leave the
/// rows its launch reads unwritten, so the load refuses it by name.
fn expect_weight(
    w: &Weights,
    name: &str,
    q8_0: bool,
    (rows, k): (usize, usize),
) -> Result<(), GpuError> {
    let found = w.resident(WHAT, name)?;
    let (is_q8, got_k) = match found {
        DevWeight::Q8_0 { k, .. } => (true, *k),
        DevWeight::F32 { k, .. } => (false, *k),
        _ => (false, 0),
    };
    let got_rows = found.rows();
    if is_q8 != q8_0 || got_rows != rows || got_k != k {
        return Err(shape(format!(
            "{name} holds {got_rows} rows of {got_k} {}; its launch reads {rows} rows of {k} {}",
            if is_q8 {
                "q8_0"
            } else {
                "values of another format"
            },
            if q8_0 { "q8_0" } else { "f32" },
        )));
    }
    Ok(())
}

/// Every weight layer `l` reads is resident in the rows its launches take.
fn check_layer(w: &Weights, c: &LayerCfg, n: &LayerNames, d: &Dims) -> Result<(), GpuError> {
    let a = c.attn;
    let qkv_rows = d.heads * HEAD_K192 + a.kv_heads * (HEAD_K192 + HEAD);
    expect_weight(w, &n.attn.norm, false, (1, d.embd))?;
    expect_weight(w, &n.attn.qkv, true, (qkv_rows, d.embd))?;
    expect_weight(w, &n.attn.o, true, (d.embd, d.heads * HEAD))?;
    if let Some(sinks) = &n.attn.sinks {
        expect_weight(w, sinks, false, (1, d.heads))?;
    }
    match &n.ffn {
        FfnNames::Dense {
            norm,
            gate,
            up,
            down,
        } => {
            expect_weight(w, norm, false, (1, d.embd))?;
            let plan = c
                .block
                .ok_or_else(|| shape(format!("a dense layer without its block plan ({gate})")))?;
            plan.check_resident(w, WHAT, [gate, up, down], (c.ffn.ff, d.embd))?;
        }
        FfnNames::Moe { norm, router, bias } => {
            expect_weight(w, norm, false, (1, d.embd))?;
            expect_weight(w, router, false, (N_EXPERT, d.embd))?;
            if let Some(bias) = bias {
                expect_weight(w, bias, false, (1, N_EXPERT))?;
            }
        }
    }
    Ok(())
}

/// The file's widths and constants, each checked against the kernel that
/// fixes it.
fn dims_of(inputs: &PlanInputs) -> Result<Dims, GpuError> {
    let hp = &inputs.hp;
    let checks = [
        ("attention.key_length", hp.head_k, HEAD_K192),
        ("attention.value_length", hp.head_v, HEAD),
        ("rope.dimension_count", hp.rope_dims, ROT_K192),
        ("expert_count", hp.n_expert, N_EXPERT),
        ("expert_used_count", hp.n_used, N_USED),
    ];
    for (key, got, want) in checks {
        if got != want {
            return Err(shape(format!(
                "{key} is {got}; the kernels are built for {want}"
            )));
        }
    }
    if !hp.n_embd.is_multiple_of(32) {
        return Err(shape(format!(
            "embedding_length {} is not whole blocks of 32",
            hp.n_embd
        )));
    }
    Ok(Dims {
        embd: hp.n_embd,
        heads: hp.n_head,
        rms_eps: hp.rms_eps,
        scale: hp.weights_scale,
        score_scale: 1.0 / (HEAD_K192 as f32).sqrt(),
    })
}

/// Layer `l`'s programs and values from its description `s`: the attention's
/// ([`facts::attn_args`]) with its rope base's table in `thetas` (added
/// when new), the block's ([`facts::block_args`]). A layer that is not a
/// plain residual is refused
/// by name; a routed layer's row in the card copy is the caller's to fill.
fn layer_cfg(
    l: usize,
    s: &models::LayerSpec,
    d: &Dims,
    thetas: &mut Vec<f32>,
) -> Result<LayerCfg, GpuError> {
    let kind = Layer::of(s);
    if kind.residual != ResidualKind::Plain {
        return Err(shape(format!(
            "layer {l}: hyper-connection streams; the mimo2 chain is a plain residual"
        )));
    }
    let built = AttnBuilt {
        score_head: HEAD_K192,
        value_head: HEAD,
        rotated: ROT_K192,
        heads: d.heads,
    };
    let attn = facts::attn_args(l, s, built).map_err(|r| shape(r.to_string()))?;
    let router = RouterBuilt {
        n_expert: N_EXPERT,
        n_used: N_USED,
        scale: d.scale,
    };
    let ffn = facts::block_args(l, s, router).map_err(|r| shape(r.to_string()))?;
    let rope = match thetas
        .iter()
        .position(|t| t.to_bits() == attn.theta.to_bits())
    {
        Some(i) => i,
        None => {
            thetas.push(attn.theta);
            thetas.len() - 1
        }
    };
    Ok(LayerCfg {
        kind,
        attn,
        rope,
        ffn,
        block: None,
        row_off: 0,
    })
}

impl Body {
    /// Card `card` of `plan`, which `inputs` made, resident: the layers' weights
    /// the plan puts on the card, the stores at the plan's `ctx_max`, the host
    /// tier over every routed layer and the embedding as a host row; the load's
    /// slot map for the model's life ([`Residency::Off`]), and the plan's
    /// expert tier card, when it names one, hung under the host tier. Refused
    /// by name (module doc): a plan of other than one stage card, more expert
    /// tier cards than the host tier serves, card experts the resident stacks
    /// do not hold, a layer or a width no kernel here runs, routed layers that
    /// are not one run, stores whose bytes are not the plan's, and the
    /// machine's own refusals at the load.
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
    ) -> Result<Mimo2Model, GpuError> {
        Body::open_placed_slots(
            file,
            plan,
            inputs,
            card,
            host,
            Residency::Off,
            NonZeroUsize::MIN,
        )
    }

    /// [`Body::open_placed`] by a plan that counts `slots` resident
    /// sequences ([`PlanInputs::plan_with_slots`]): the model then makes up
    /// to `slots` of them, the live one included
    /// ([`bloomery_gpu::GpuModel::add_slots`]), and refuses one past them by
    /// name ([`Slots::new_seq`]) — a sequence the plan did not count is card
    /// memory nothing reserved. A plan that counts another number of
    /// sequences is refused by name at the load.
    ///
    /// Under `residency` ([`ResidencySpec`]) the host set also holds each
    /// layer's churn pool ([`GpuModel::load_placed_with`]) and the body starts
    /// the machine over its slot map once its pieces are sized
    /// ([`HostServed::start_residency`]); [`Residency::Off`] keeps the load's
    /// slot map for the model's life. A plan that names an expert tier card
    /// with more than one sequence is refused by name before anything loads:
    /// the pass of several slots' rows runs them as the columns of one row, and
    /// the tier's handoff writes one column a row.
    pub fn open_placed_slots(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
        residency: Residency,
        slots: NonZeroUsize,
    ) -> Result<Mimo2Model, GpuError> {
        let tiers = TierOpen::one_of(plan.machine, WHAT)?;
        if !tiers.is_empty() && slots.get() > 1 {
            return Err(shape(format!(
                "a load of {slots} sequences beside the expert tier card {}: their pass runs \
                 their rows as the columns of one row, and the tier's handoff writes one column \
                 a row (serve one sequence beside the tier, or the stage card alone)",
                tiers[0].name
            )));
        }
        let spec = ResidencySpec::hosted(
            residency,
            N_USED,
            swap::LOAD_ROWS,
            Arc::new(swap::stacks(inputs)?),
        );
        GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            spec,
            |_, _, _, _| Ok(()),
            |gpu, file, w, set, glue| {
                Body::load(
                    gpu,
                    Arc::clone(file),
                    w,
                    (plan, inputs, card, &tiers),
                    host,
                    (set, glue, residency),
                    slots,
                )
            },
        )
    }

    /// The body of card `card`: its layers' programs and values from the
    /// plan's description, the stores at the plan's `ctx_max`, the step's
    /// buffers, the slot map the plan's routed segments make (the stage card's
    /// and the expert tier cards' `tiers`) and the host tier over the routed
    /// run with the tier cards hung under it. `residency` is the host set the
    /// load read in, the residency glue and the lever it was made under.
    fn load(
        gpu: &Gpu,
        file: Arc<Split>,
        w: &Weights,
        (plan, inputs, card, tiers): (&Plan<'_>, &PlanInputs, usize, &[TierOpen]),
        host: HostCfg,
        (set, glue, lever): (HostResidency, ResidencyGlue, Residency),
        seqs: NonZeroUsize,
    ) -> Result<Body, GpuError> {
        let (hp, spec) = (&inputs.hp, &inputs.spec);
        let (layers, ctx) = stage_run(WHAT, plan, card, spec.layers.len())?;
        let dims = dims_of(inputs)?;
        let run = hosted(&spec.layers).map_err(|e| shape(e.to_string()))?;
        let tier_cards: Vec<usize> = tiers.iter().map(|t| t.card).collect();
        let map = SlotMap::of_plan_tiers(plan, card, &tier_cards, run.clone(), N_EXPERT)?;
        let mut thetas = Vec::new();
        let mut cfg = Vec::with_capacity(spec.layers.len());
        for (l, s) in spec.layers.iter().enumerate() {
            let mut c = layer_cfg(l, s, &dims, &mut thetas)?;
            if c.kind.ffn == FfnKind::Moe {
                c.row_off = map.row_offset(l).ok_or_else(|| {
                    shape(format!("layer {l}: a routed layer with no slot-map row"))
                })?;
            }
            cfg.push(c);
        }
        let names: Vec<LayerNames> = cfg
            .iter()
            .enumerate()
            .map(|(l, c)| LayerNames {
                attn: AttnNames::of(l, &c.attn),
                ffn: FfnNames::of(l, c.kind.ffn, &c.ffn),
            })
            .collect();
        for (c, n) in cfg.iter_mut().zip(&names) {
            if let FfnNames::Dense { gate, up, down, .. } = &n.ffn {
                let block =
                    BlockPlan::of_file(&file, WHAT, [gate, up, down], (c.ffn.ff, dims.embd))?;
                c.block = Some(block);
            }
            check_layer(w, c, n, &dims)?;
        }
        // A load planned for several sequences runs a pass of their rows
        // through the step port's columns; a load for one sequence the step.
        let rows = if seqs.get() > 1 { slots::MAX_ROWS } else { 1 };
        let card_experts = card::experts(
            gpu,
            w,
            (&spec.layers, &map),
            (dims.embd, hp.expert_ff),
            rows,
            !tiers.is_empty(),
        )?;
        gpu.context().bind_to_thread()?;
        let stream = gpu.stream();
        // MiMo fact: only the window layers carry sinks, one per query head, file constants.
        for (l, n) in names.iter().enumerate() {
            if let Some(name) = &n.attn.sinks {
                let sinks = w.f32_buf(WHAT, name)?.to_host_vec(stream)?;
                checked_sinks(l, &sinks, dims.heads)?;
            }
        }
        let qkv = cfg
            .iter()
            .map(|c| dims.heads * HEAD_K192 + c.attn.kv_heads * (HEAD_K192 + HEAD))
            .max()
            .unwrap_or(0);
        let ff = cfg.iter().map(|c| c.ffn.ff).max().unwrap_or(0);
        let k_block = cfg.iter().any(|c| c.block.is_some_and(|p| !p.is_q8()));
        let blocks = || cfg.iter().filter_map(|c| c.block.map(|p| (p, c.ffn.ff)));
        let s = Scratch::new(stream, &dims, (qkv, ff), blocks(), 1)?;
        let pass = (rows > 1)
            .then(|| slots::PassBufs::new(stream, &dims, (qkv, ff), blocks(), rows))
            .transpose()?;
        let mut seq_rows = Vec::with_capacity(cfg.len());
        for (l, _) in cfg.iter().enumerate() {
            seq_rows.push(plan_rows(&inputs.kv, l, plan.ctx_max, ctx)?);
        }
        let stores = seq_rows
            .iter()
            .zip(&cfg)
            .map(|(&rows, c)| Store::new(stream, c.attn.kv_heads, rows))
            .collect::<Result<Vec<_>, _>>()?;
        let held: usize = stores.iter().map(Store::bytes).sum();
        let planned = inputs.kv.bytes(layers.clone(), plan.ctx_max);
        if held as u64 != planned {
            return Err(shape(format!(
                "the stores hold {held} device bytes; the plan's layout counts {planned}"
            )));
        }
        let counted = plan
            .cards
            .get(card)
            .map(|t| t.kv_bytes)
            .ok_or_else(|| shape(format!("the plan has no card {card}")))?;
        let want = planned.saturating_mul(seqs.get() as u64);
        if counted != want {
            return Err(shape(format!(
                "the plan counts {counted} store bytes on card {card}; a load of {seqs} \
                 resident sequences of {} positions holds {want} (plan it with \
                 PlanInputs::plan_with_slots at the load's sequences)",
                plan.ctx_max
            )));
        }
        let ropes = thetas
            .iter()
            .map(|&t| RopeBase::new(stream, t, ctx))
            .collect::<Result<Vec<_>, _>>()?;
        let slots = Arc::new(DeviceTensor::upload(
            stream,
            &map.stage_view(),
            run.len(),
            N_EXPERT,
        )?);
        let routes = cfg
            .iter()
            .zip(&names)
            .map(|(c, n)| match &n.ffn {
                FfnNames::Moe { norm, router, bias } => Some(RouteLayer {
                    norm: norm.clone(),
                    router: router.clone(),
                    bias: bias.clone(),
                    row_off: c.row_off,
                }),
                FfnNames::Dense { .. } => None,
            })
            .collect();
        let route_dims = RouteDims {
            embd: dims.embd,
            rms_eps: dims.rms_eps,
            scale: dims.scale,
        };
        let routed = RouteBlock::new(gpu, w, WHAT, (routes, &slots), route_dims)?;
        let boundary = Boundary::with_cols(
            gpu.context(),
            stream,
            BoundaryShape {
                hidden: dims.embd,
                n_used: N_USED,
            },
            1,
            rows,
        )?;
        let experts = HostRun::build(
            Arc::clone(&file),
            run.start,
            host.r8,
            HostWidths {
                embd: hp.n_embd,
                ff: hp.expert_ff,
                n_used: hp.n_used,
            },
            |src| routed_layers(src, hp, run.clone()),
        )?;
        let mut hybrid = Hybrid::new(boundary, map, experts, run.len())?;
        hybrid.watch_fault(gpu.fault_word())?;
        hybrid.keep_residency(set);
        let hang = Hang {
            tiers,
            family: &tier::NODE_FAMILY,
            open: LegOpen {
                n_expert: hp.n_expert,
                layers: spec.layers.len(),
                hidden: dims.embd,
                n_used: hp.n_used,
                rows: tier::PAGE_ROWS,
            },
            cols: prefill::T_MAX,
            card_dontneed: host.card_dontneed,
            bytes: CardBytes::File,
        };
        leg_tier::hang_tiers((gpu, &file, plan), &hang, &mut hybrid)?;
        let tier = (!tiers.is_empty())
            .then(|| TierParts::new(gpu, hybrid.slots(), spec.layers.len(), dims.embd))
            .transpose()?;
        if let Some(t) = &tier {
            refuse_reserve_past(
                WHAT,
                "expert tier buffers",
                inputs.tier_reserve.unwrap_or(0),
                (t.bytes() + TierBatch::bytes_of(prefill::T_MAX, N_USED)) as u64,
                "the step's tier side, and the prompt batch's tier places and the join's copies",
            )?;
        }
        let who = Identity::of_load("mimo2", &file, gpu, ctx)?;
        let embd = Embedding::new(gpu.context(), file, dims.embd)?;
        if embd.table.n_vocab() != hp.n_vocab {
            return Err(shape(format!(
                "the embedding has {} rows, the file's vocabulary {}",
                embd.table.n_vocab(),
                hp.n_vocab
            )));
        }
        let mut body = Body {
            shell: TierShell::new(hybrid, glue, dims.embd, WHAT),
            layers,
            cfg,
            names,
            dims,
            k: Kernels::load(gpu, k_block)?,
            s,
            pass,
            card: card_experts,
            stores,
            ropes,
            slots,
            routed,
            tier,
            embd,
            ctx,
            seq_rows,
            at: 0,
            pending: None,
            prompt: PromptState::new(hp, inputs.prompt_reserve),
            slots_planned: seqs.get(),
            slots_made: 1,
            residency: lever,
            who,
        };
        refuse_scratch_past(
            WHAT,
            plan,
            card,
            body.scratch_bytes(),
            "the step's buffers, a pass's buffers, the card experts' buffers, the rope \
             tables, the host boundary, the slot map's copy",
        )?;
        // Last: the machine frees each layer's spare slots, and every piece
        // above sized itself from the load's map, capacity = live.
        body.start_residency(gpu)?;
        Ok(body)
    }

    /// Positions every store holds.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// Each layer's programs, in layer order.
    #[must_use]
    pub fn kinds(&self) -> Vec<Layer> {
        self.cfg.iter().map(|c| c.kind).collect()
    }

    /// The layers the host tier serves.
    #[must_use]
    pub fn host_run(&self) -> Range<usize> {
        let leg = |c: &LayerCfg| c.kind.host_leg();
        let first = self.cfg.iter().position(leg);
        let last = self.cfg.iter().rposition(leg);
        first.zip(last).map_or(0..0, |(f, l)| f..l + 1)
    }

    /// Each layer's block and whether the plan puts experts of it on the
    /// card, as the step counts its launches
    /// ([`model::arch::mimo2::program::step_launches`]).
    #[must_use]
    pub fn blocks(&self) -> Vec<(FfnKind, bool)> {
        let card = self.card.card_layers();
        self.cfg
            .iter()
            .zip(card)
            .map(|(c, on_card)| (c.kind.ffn, on_card))
            .collect()
    }

    /// Each dense layer's block plan, in layer order: the launches a K-quant
    /// block adds are [`BlockPlan::extra_launches`] each.
    #[must_use]
    pub fn block_plans(&self) -> Vec<BlockPlan> {
        self.cfg.iter().filter_map(|c| c.block).collect()
    }

    /// What each layer's attention launches take: its kv heads, window,
    /// sinks and value multiplier, and the base of the rope table the layer
    /// reads (not the description's: the table's own).
    #[must_use]
    pub fn attn_args(&self) -> Vec<AttnArgs> {
        self.cfg
            .iter()
            .map(|c| AttnArgs {
                theta: self.ropes[c.rope].theta,
                ..c.attn
            })
            .collect()
    }

    /// Device bytes of the stores.
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(Store::bytes).sum()
    }

    /// Whether a cut back to `n` leaves every live layer's keys. The depth is
    /// the written end, or `pos` when that is further: a
    /// rollback does not restore rows. A plane keeps any depth. A ring keeps
    /// a depth within [`place::cut_depth_keeps`]. `n` past that end does not.
    #[must_use]
    pub fn cut_keeps(&self, pos: u32, n: u32) -> bool {
        let end = self.at.max(pos);
        if n > end || self.stores.len() != self.cfg.len() {
            return false;
        }
        let depth = u64::from(end - n);
        let ctx = self.ctx as u64;
        self.stores.iter().zip(&self.cfg).all(|(store, c)| {
            place::cut_depth_keeps(depth, store.rows as u64, ctx, c.attn.window as u64)
        })
    }

    /// Raise the written end to `pos`. The session's cut and a prompt's
    /// take-back call this before they roll back, so the depth sees a pass
    /// this record did not, and a lower `pos` does not hide an earlier write.
    pub fn stand_for_cut(&mut self, pos: u32) {
        self.at = self.at.max(pos);
        self.pending = None;
    }

    /// Stand past the position [`ChainBody::decode_input`] accepted. A lower
    /// pending position does not hide an earlier write.
    fn commit_pending(&mut self) {
        if let Some(pos) = self.pending.take() {
            self.at = self.at.max(pos.saturating_add(1));
        }
    }

    /// One sequence of `rows` beside the load's own, for a gate's oracle: a
    /// [`Rows::Plane`] sequence holds the context on every layer, a
    /// [`Rows::Ring`] sequence the plan's ring. It is not one of the
    /// sequences the load's plan counts, so it does not move
    /// [`Slots::new_seq`]'s count. Refused by name when the card has fewer
    /// free bytes than the stores take.
    pub fn new_seq_rows(&self, gpu: &Gpu, choice: Rows) -> Result<Seq, GpuError> {
        let rows: Vec<_> = self
            .cfg
            .iter()
            .map(|c| rows_for(choice, c.attn.window, self.ctx))
            .collect();
        self.new_seq_for(gpu, &rows)
    }

    /// The stores of one sequence, `rows` a layer, and a written end of 0.
    /// Refused by name when the card has fewer free bytes than the stores take.
    fn new_seq_for(&self, gpu: &Gpu, rows: &[usize]) -> Result<Seq, GpuError> {
        let need: usize = rows
            .iter()
            .zip(&self.cfg)
            .map(|(&rows, c)| store_device_bytes(c.attn.kv_heads, rows))
            .sum();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(shape(format!(
                "a sequence of {need} B of stores, and the card has {free} B free"
            )));
        }
        let stream = gpu.stream();
        let stores = rows
            .iter()
            .zip(&self.cfg)
            .map(|(&rows, c)| Store::new(stream, c.attn.kv_heads, rows))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Seq { stores, at: 0 })
    }

    /// Device bytes of the load's scratch, what the plan's card term
    /// `scratch_bytes` sets aside: the step's buffers, a pass of several
    /// slots' buffers on a load of several sequences, the card experts'
    /// buffers, the rope tables, the host boundary and the slot map's card
    /// copy. A load past the term is refused by name.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.s.bytes()
            + self.pass.as_ref().map_or(0, slots::PassBufs::bytes)
            + self.card.bytes()
            + self
                .ropes
                .iter()
                .map(|r| r.rows.table.num_bytes())
                .sum::<usize>()
            + self.shell.hybrid.boundary().device_bytes()
            + self.slots.buf().num_bytes()
            + self.routed.bytes()
    }

    /// Every store's bits on the host, a layer's key plane then its value
    /// plane, in layer order: the live sequence's whole state, for a gate's
    /// digest. Blocking.
    pub fn store_planes(&self, gpu: &Gpu) -> Result<Vec<Vec<u16>>, GpuError> {
        let stream = gpu.stream();
        let mut out = Vec::with_capacity(2 * self.stores.len());
        for s in &self.stores {
            out.push(s.k.to_host_vec(stream)?);
            out.push(s.v.to_host_vec(stream)?);
        }
        Ok(out)
    }

    /// Every store of the live sequence zeroed: the state of a fresh
    /// sequence ([`Slots::new_seq`]), which [`ChainBody::reset`] leaves
    /// stale rows past the position of. A gate's seam; never inside a
    /// capture.
    pub fn clear_stores(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let stream = gpu.stream();
        for s in &mut self.stores {
            s.k.zero_raw(stream)?;
            s.v.zero_raw(stream)?;
        }
        Ok(())
    }

    /// The host tier.
    #[must_use]
    pub fn hybrid(&self) -> &Hybrid<HostRun> {
        self.shell.hybrid()
    }

    /// The host tier, for a gate's instrument or test seam.
    pub fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        self.shell.hybrid_mut()
    }

    /// Keep every residency boundary's report from now on, for
    /// [`Body::take_residency_passes`]: a binary that prints the `residency
    /// pass` records, or a gate that counts flips, asks once, with the
    /// boundaries it takes at most between two takes, `passes`.
    pub fn log_residency(&mut self, passes: usize) {
        self.shell.log_residency(passes);
    }

    /// The residency machine's source, when the load runs one.
    #[must_use]
    pub fn residency_source(&self) -> Option<&FileSwap> {
        self.shell.residency_source()
    }

    /// The residency boundaries' reports since the last take, in order, each
    /// with the kind of the pass it ended.
    pub fn take_residency_passes(&mut self) -> Vec<(PassKind, PassReport)> {
        self.shell.take_residency_passes()
    }

    /// Arm (or disarm) the per-layer taps: after each layer the chain copies
    /// its output into the layer's tap, which [`Body::taps`] reads back. Only
    /// through [`set_taps`], which drops the captured chains first: a capture
    /// holds the tap copies it was taken with.
    pub(crate) fn set_taps(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        self.shell.set_taps(gpu, self.cfg.len(), on)
    }

    /// Every layer's output after the last step, `n_embd` a layer: layer `l`
    /// at `l · n_embd`. Blocking; refused when the taps are not armed.
    pub fn taps(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        self.shell.taps(gpu)
    }

    /// The walk's parts, lent apart from the host tier.
    pub(crate) fn parts(&mut self) -> (Parts<'_>, &mut Hybrid<HostRun>) {
        self.parts_on(None)
    }

    /// [`Body::parts`] over the stores `stores` in place of the live
    /// sequence's: a pass of one row of a slot that is not live.
    pub(crate) fn parts_on<'a>(
        &'a mut self,
        stores: Option<&'a mut [Store]>,
    ) -> (Parts<'a>, &'a mut Hybrid<HostRun>) {
        (
            Parts {
                k: &self.k,
                d: &self.dims,
                cfg: &self.cfg,
                names: &self.names,
                s: &mut self.s,
                card: &mut self.card,
                stores: stores.unwrap_or(self.stores.as_mut_slice()),
                ropes: &self.ropes,
                routed: &self.routed,
                tier: self.tier.as_mut(),
                taps: self.shell.taps.as_deref_mut(),
                ctx: self.ctx,
            },
            &mut self.shell.hybrid,
        )
    }
}

/// Arm (or disarm) `m`'s per-layer taps ([`Body::taps`] reads them back), the
/// model first set to eager steps: a captured chain holds the tap copies it
/// was taken with, so arming under one would leave the taps unwritten and
/// disarming would free buffers its replays write.
pub fn set_taps(m: &mut Mimo2Model, on: bool) -> Result<(), GpuError> {
    m.set_mode(StepMode::Eager);
    let (gpu, _, body) = m.body_parts("mimo2 set_taps")?;
    body.set_taps(gpu, on)
}

impl ChainBody for Body {
    type Input = StepInput;
    type Host = Body;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::Mimo2
    }

    /// The step at `pos`: its embedding row read from the file. A position
    /// past the stores or a token past the vocabulary is refused by name.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepInput, GpuError> {
        if pos as usize >= self.ctx {
            return Err(shape(format!(
                "a step at position {pos} in stores of {}",
                self.ctx
            )));
        }
        self.embd.fill(token)?;
        self.pending = Some(pos);
        // Accepting the step may write through `pos`. A one-row pass of
        // another slot calls this and then puts the end back (that write is
        // not the live sequence's).
        self.at = self.at.max(pos.saturating_add(1));
        Ok(StepInput { pos })
    }

    /// The embedding row into `x`, the position and the live key count: three
    /// async host-to-device writes.
    fn refresh(&mut self, stream: &CudaStream, input: &StepInput) -> Result<(), GpuError> {
        self.embd
            .row
            .upload_into(stream, &mut self.s.x, self.dims.embd)?;
        bloomery_gpu::write_u32_async(stream, &mut self.s.pos, input.pos)?;
        bloomery_gpu::write_u32_async(stream, &mut self.s.n_keys, input.pos + 1)?;
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        let (parts, hybrid) = self.parts();
        program::walk_step(gpu, w, parts, hybrid, head)?;
        // A capture enqueues this with `pending` clear, so it does not stand.
        self.commit_pending();
        Ok(())
    }

    /// The host tier settled. The stores keep their rows: a position is
    /// written before a later one reads it, so a fresh prompt reads only what
    /// it wrote.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.at = 0;
        self.pending = None;
        self.shell.hybrid.settle(gpu.stream())
    }

    /// `attention.layer_norm_rms_epsilon`: every RMS norm's, the head's
    /// included.
    fn head_eps(&self) -> f32 {
        self.dims.rms_eps
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes()
            + self.scratch_bytes()
            + self.prompt.bytes()
            + self
                .shell
                .taps
                .as_ref()
                .map_or(0, |t| t.iter().map(DeviceBuffer::num_bytes).sum())
            + self.k.block.as_ref().map_or(0, KBlockKernels::device_bytes)
    }

    fn layers(&self) -> Range<usize> {
        self.layers.clone()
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

    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        self.shell.residency_parts(&self.slots)
    }

    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        self.shell.hybrid.serve_captured_of(chain)?;
        if chain == Chain::Step {
            self.commit_pending();
        }
        Ok(())
    }
}

impl Drop for Body {
    /// The residency machine stops before any field frees card or pinned
    /// memory ([`Hybrid::stop_swap`]): the host tier is the first field and
    /// stops it in its own drop, and this holds that order as the machine's
    /// rule rather than the field list's.
    fn drop(&mut self) {
        self.shell.hybrid.stop_swap();
    }
}

impl Rollback for Body {
    /// A cut back to `pos` writes nothing when every ring layer still holds
    /// the keys the pass at `pos` reads, and is refused by name past that.
    /// The ring holds `[at - rows, at)`. The pass appends row `pos` and reads
    /// `[pos - window + 1, pos]`. `rows` is at least the window plus one
    /// prompt batch minus one, so a cut of at most `rows - window + 1`
    /// positions leaves those keys. The rows past `pos` stay as they are:
    /// `at` remains the written end, so a second cut is still measured from
    /// that end. A full plane (`rows == ctx`) never refuses.
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        if !self.cut_keeps(self.at, pos) {
            return Err(shape(format!(
                "back to position {pos} from {} drops keys a ring no longer holds",
                self.at
            )));
        }
        self.at = self.at.max(pos);
        self.pending = None;
        Ok(())
    }
}

/// One resident sequence of the load ([`Slots`], what a select exchanges):
/// its layers' stores and the written end those stores may hold. Every step
/// and every prompt call writes the stores and a later call reads them;
/// nothing else outlives a call. The buffer handles and the written end move
/// on a select, and each slot's captured steps keep addressing the stores
/// that were live when they were captured.
pub struct Seq {
    stores: Vec<Store>,
    /// The greatest position this sequence may have written. Parked with the
    /// stores so a cut after a swap still measures from it. A new sequence
    /// has written nothing.
    at: u32,
}

impl Slots for Body {
    type Seq = Seq;

    /// A sequence of the load's shape in the state the load leaves
    /// ([`ChainBody::reset`]'s contract): zeroed stores of the load's rows
    /// and kv heads. Refused by name past the sequences the load's plan
    /// counts ([`Body::open_placed_slots`]), and when the card has fewer free
    /// bytes ([`Gpu::alloc_room`]) than the stores take (the units a prompt group
    /// past one adds come out of the same free bytes).
    /// Load-time allocation.
    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        if self.slots_made >= self.slots_planned {
            return Err(shape(format!(
                "sequence {} of a plan that counts {} resident sequences; plan the load for as \
                 many as it serves (PlanInputs::plan_with_slots, Body::open_placed_slots)",
                self.slots_made + 1,
                self.slots_planned
            )));
        }
        let seq = self.new_seq_for(gpu, &self.seq_rows)?;
        // Last, so a sequence whose allocation failed is not counted.
        self.slots_made += 1;
        Ok(seq)
    }

    /// Exchange the live sequence's stores with `seq`'s: pointer moves, no
    /// device work. Nothing is in flight to drain first: every call ends on
    /// a synchronized readback (the token, the prompt's fault word), and the
    /// host tier keeps no state of a sequence (the rows of a step are
    /// consumed inside it, and a residency machine's map and boundaries are the
    /// load's, counted by passes whichever slot runs them).
    fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        std::mem::swap(&mut self.stores, &mut seq.stores);
        std::mem::swap(&mut self.at, &mut seq.at);
        Ok(())
    }

    /// Device bytes one sequence holds: its stores.
    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }
}
