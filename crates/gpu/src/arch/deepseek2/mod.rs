//! The DeepSeek-V2-Lite chain: the weights it derives at load, the layer
//! bodies [`crate::model::GpuModel`] drives, the KV rows they append to, the
//! load-time arena they run over and the taps a gate reads back.
//!
//! One layer is an MLA attention half over that layer's own latent cache
//! followed by one of two FFN halves — the fused dense FFN for a layer without
//! a router, the routed MoE half (router → six experts through `sel` → shared
//! expert → combine) for a layer with one. Which half a layer takes is read
//! from the file at load, not from its index: a layer routes exactly when its
//! router weight is resident. Block 0 additionally embeds its token in front.
//!
//! Every per-replay quantity — position, live key count, token id, rope
//! cos/sin cache — lives in a device buffer refreshed before the enqueue or
//! replay, so one captured graph serves every position, and the routed expert
//! ids live in a device buffer the expert kernels read per launch, so one
//! captured graph serves every routing.
//!
//! A hybrid load (crate::hybrid) keeps experts `[0, n_l)` of every routed
//! layer on the card and hands the rest to a host tier; its routed layers run
//! the hybrid MoE half, and nothing else in the chain changes.

use crate::DeviceBufferRaw;
mod dispatch;
mod names;
mod pins;
mod scratch;
mod seed;
mod taps;

/// deepseek2's MLA geometry as the CPU model reads it from the file.
pub use model::arch::deepseek2::attn::MlaParams;
pub use names::derived_name;
pub use taps::{Block0Taps, LayerTaps};

use crate::hybrid::{
    Boundary, BoundaryShape, Chain, HostExperts, HostResidency, Hybrid, HybridConfig, HybridStats,
    HybridWords, Refusal, SlotMap,
};
use crate::model::probe::Observer;
use crate::model::{
    ChainBody, GpuModel, HostServed, Instrumented, Probed, StepKernels, StepProbe, block_count,
    one_shard,
};
use crate::tensor::DeviceTensor;
use crate::weights::{DevWeight, Weights, q8_0_planes};
use crate::{Gpu, GpuError, Graph};
use cuda_core::CudaStream;
use gguf::Split;
use model::Tensor2;
use model::arch::Arch;
use model::arch::deepseek2::derived::Derived;
use model::arch::deepseek2::hparams::Hparams;
use model::moe::{HostScratch, experts_into};
use model::placement::{self, ExpertList, ModelTensor, ModelTensors, Role, Row};
use names::LayerNames;
use scratch::{LayerScratch, MoeDims};
use seed::{seed_cache, seed_pattern};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// deepseek2's per-replay host values: the token the chain embeds and the
/// cache row it lands in. Everything else the captured graph reads — the rope
/// cos/sin table, the live key count — is a function of those two.
pub struct DecodeInput {
    token: u32,
    pos: u32,
}

/// Everything deepseek2's chain owns on the device: the attention and MoE
/// geometry read from the file at load, one latent KV cache per resident
/// layer, the weight names each layer looks up, the m = 1 arena every layer
/// shares and this architecture's own step module.
pub struct Body {
    /// The layer graph a block gate captured ([`GpuModel::capture_layer`]),
    /// with what it is a capture of. Declared first: fields drop in
    /// declaration order, and the graph addresses the caches and the arena
    /// below.
    layer_graph: Option<LayerGraph>,
    /// The model layers this load carries, in order: `names[i]` is layer
    /// `layers.start + i`.
    layers: Range<usize>,
    mla: MlaParams,
    /// The MoE shapes — `None` when no resident layer routes.
    moe: Option<MoeDims>,
    /// One `[ctx_max, kv_width]` u16 cache per resident layer, `kvr` row
    /// layout.
    kv: Vec<DeviceTensor<u16>>,
    /// The weight names of each layer of the stage, in layer order.
    names: Vec<LayerNames>,
    scratch: LayerScratch,
    step: StepKernels,
    /// The hybrid boundary and its host tier — `None` on an all-card load.
    hybrid: Option<Hybrid<PlanHost>>,
}

/// One layer's step captured on its own, and what it is a capture OF: the
/// layer and whether it embeds in front. A replay names what it expects, so a
/// graph of another layer is an error, not a silent replay of the wrong
/// chain.
struct LayerGraph {
    graph: Graph,
    of: (usize, bool),
}

/// deepseek2's host tier: the CPU engine's plan of every routed block over
/// the one-shard file, and the scratch its calls write, made at load for the
/// layers' widths.
pub(crate) struct PlanHost {
    plans: Derived,
    file: Split,
    scratch: HostScratch,
}

impl PlanHost {
    /// The tier for lists of up to `n_used` experts that map
    /// `hidden -> ff -> hidden`. Load-time only.
    fn new(
        plans: Derived,
        file: Split,
        hidden: usize,
        ff: usize,
        n_used: usize,
    ) -> Result<PlanHost, GpuError> {
        if file.shard(0).is_none() {
            return Err(GpuError::state("PlanHost::new", "the file has no shard 0"));
        }
        Ok(PlanHost {
            plans,
            file,
            scratch: HostScratch::new(hidden, ff, n_used)?,
        })
    }
}

impl HostExperts for PlanHost {
    fn experts_into(
        &mut self,
        layer: usize,
        x: &Tensor2,
        experts: &[(u32, f32)],
        out: &mut [f32],
        _columns: u64,
    ) -> Result<(), GpuError> {
        let what = "Hybrid::serve";
        let gguf = self
            .file
            .shard(0)
            .ok_or(GpuError::state(what, "the file has no shard 0"))?;
        let plan = self
            .plans
            .block_plan(layer)
            .ok()
            .and_then(|b| b.moe().ok())
            .ok_or(GpuError::state(
                what,
                "a hybrid layer without an expert plan",
            ))?;
        experts_into(gguf, plan, x, experts, out, &mut self.scratch)?;
        Ok(())
    }
}

impl Body {
    /// Enqueue the layer in cache slot `slot` (embedding its token in front
    /// when `embed`). Pure enqueues — no allocation, no synchronization — so
    /// this is both the eager body and what a per-layer capture records. A
    /// hybrid routed layer is refused: it needs its host service, which only
    /// the whole-chain step and [`GpuModel::step_layer_hybrid`] give it.
    fn enqueue_layer_at(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        slot: usize,
        embed: bool,
        obs: &mut Observer<'_>,
    ) -> Result<(), GpuError> {
        if self.hybrid.is_some() && self.names.get(slot).is_some_and(|n| n.routed) {
            return Err(GpuError::state(
                "Body::enqueue_layer_at",
                "a hybrid MoE layer runs only in the whole-chain step or step_layer_hybrid",
            ));
        }
        dispatch::enqueue_layer(
            gpu,
            &self.step,
            w,
            &self.names[slot],
            &mut self.kv[slot],
            &mut self.scratch,
            &self.mla,
            self.moe.as_ref(),
            embed,
            None,
            obs,
        )
    }

    /// Everything [`Body::load`] builds over the resident weights, with
    /// the routed stacks holding `resident_experts` experts each (`None`:
    /// all of them). No hybrid tier yet. The file's hyperparameters are read
    /// here, once per load, and every value the kernels were not built for is
    /// refused before anything is allocated.
    fn assemble(
        gpu: &Gpu,
        gguf: &gguf::Gguf,
        w: &Weights,
        layers: Range<usize>,
        ctx_max: usize,
        resident_experts: Option<usize>,
    ) -> Result<Body, GpuError> {
        let stream = gpu.stream();
        let hp = Hparams::read(gguf).map_err(|e| GpuError::plan("Body::load", e))?;
        let mla = MlaParams::read(gguf, 0)?;
        pins::attention(&hp, mla.latent, &|s| gguf.arch_key(s))?;
        let names: Vec<LayerNames> = layers.clone().map(|l| LayerNames::new(w, l)).collect();
        let moe = MoeDims::read(gguf, &hp, w, &names, resident_experts)?;
        let scratch = LayerScratch::new(
            gpu.context(),
            stream,
            w,
            &mla,
            &names,
            moe.as_ref(),
            ctx_max,
        )?;
        let kv_width = mla.latent + mla.rope_dims;
        let kv = (0..layers.len())
            .map(|_| DeviceTensor::<u16>::zeroed(stream, ctx_max, kv_width))
            .collect::<Result<Vec<_>, _>>()?;
        let step = StepKernels::load(gpu.context())?;
        Ok(Body {
            layer_graph: None,
            layers,
            mla,
            moe,
            kv,
            names,
            scratch,
            step,
            hybrid: None,
        })
    }

    /// Enqueue the hybrid routed layer in slot `slot` on its own and serve
    /// its host share — the single-layer run [`GpuModel::step_layer_hybrid`]
    /// reads back.
    fn enqueue_hybrid_layer(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        slot: usize,
    ) -> Result<(), GpuError> {
        let what = "Body::enqueue_hybrid_layer";
        let h = self
            .hybrid
            .as_mut()
            .ok_or(GpuError::state(what, "not a hybrid load"))?;
        let names = self
            .names
            .get(slot)
            .filter(|n| n.routed)
            .ok_or(GpuError::state(what, "the slot holds no routed layer"))?;
        h.begin_chain(gpu.stream())?;
        dispatch::enqueue_layer(
            gpu,
            &self.step,
            w,
            names,
            &mut self.kv[slot],
            &mut self.scratch,
            &self.mla,
            self.moe.as_ref(),
            false,
            Some(h.boundary_and_slots()),
            &mut |_, _, _| Ok(()),
        )?;
        h.layer_enqueued(names.layer)
    }

    /// The width of one cache row, and the caches themselves — the shape the
    /// seeding paths write whole rows of.
    fn cache_cols(&self, what: &'static str) -> Result<usize, GpuError> {
        self.kv
            .first()
            .map(DeviceTensor::cols)
            .ok_or(GpuError::state(what, "residency carries no cache slots"))
    }
}

// ------------------------------------------------------------ constructors

impl GpuModel<Body> {
    /// Every block of `file` resident, plus the output head: the model
    /// [`GpuModel::step`] needs, normalizing with the file's epsilon.
    ///
    /// The model takes the file: `BLOOMERY_HYBRID_NL` below the file's expert
    /// count makes this the hybrid load of [`GpuModel::open_hybrid`], whose
    /// host tier keeps it for the experts the card does not hold; unset or
    /// equal to the expert count, every weight is on the card and the file is
    /// closed once they are.
    pub fn open(file: Split, ctx_max: usize) -> Result<GpuModel<Body>, GpuError> {
        if let Some(cfg) = HybridConfig::from_levers(&file)? {
            return GpuModel::open_hybrid(file, ctx_max, cfg);
        }
        let n_layers = block_count(&file, "deepseek2 GpuModel::open")?;
        GpuModel::open_range(&file, ctx_max, 0..n_layers, true)
    }

    /// Blocks `layers` of `file` resident with no output head — a block
    /// gate's model: every tensor of that range plus the globals in its
    /// kernels' device format, the derived weights, the caches, the m = 1
    /// arena and the step module. The file is one shard, refused otherwise
    /// before anything is uploaded ([`GpuModel::load_blocks`]).
    pub fn open_blocks(
        file: &Split,
        ctx_max: usize,
        layers: Range<usize>,
    ) -> Result<GpuModel<Body>, GpuError> {
        GpuModel::open_range(file, ctx_max, layers, false)
    }

    /// [`GpuModel::open_blocks`] of `layers`, with the output head when `head`.
    fn open_range(
        file: &Split,
        ctx_max: usize,
        layers: Range<usize>,
        head: bool,
    ) -> Result<GpuModel<Body>, GpuError> {
        let gpu = Gpu::new()?;
        GpuModel::load_blocks(
            gpu,
            file,
            ctx_max,
            layers.clone(),
            head,
            |stream, w| Body::derive(stream, file, layers.clone(), w),
            |gpu, w, ()| Body::load(gpu, file, w, layers.clone(), ctx_max),
        )
    }

    /// Every block of `file` resident, plus the output head, with each MoE
    /// layer's experts `[0, cfg.n_l)` on the card — the V2-Lite prefix cut —
    /// and the rest computed on the host inside the captured step
    /// (crate::hybrid). The model keeps `file` for its host experts.
    pub fn open_hybrid(
        file: Split,
        ctx_max: usize,
        cfg: HybridConfig,
    ) -> Result<GpuModel<Body>, GpuError> {
        let what = "deepseek2 GpuModel::open_hybrid";
        if ctx_max == 0 {
            return Err(GpuError::shape(what, "ctx_max must be >= 1"));
        }
        let n_layers = block_count(&file, what)?;
        let gpu = Gpu::new()?;
        let weights = Body::hybrid_weights(gpu.stream(), &file, 0..n_layers, cfg.n_l)?;
        // One `Derived` serves both the derived weights and the host tier's expert plans.
        let derived = Derived::new(one_shard(&file, what)?)?;
        GpuModel::load_over(
            (gpu, weights),
            ctx_max,
            true,
            |stream, w| {
                derive_blocks(stream, &derived, 0..n_layers, w)?;
                Ok(derived)
            },
            |gpu, w, derived| Body::load_hybrid(gpu, (file, derived), w, 0..n_layers, ctx_max, cfg),
        )
    }
}

impl Body {
    /// The derived q_nope2 weights of every block in `layers`: `wk_b`
    /// requantized to Q8_0 by the CPU crate's [`Derived`] (never re-derived
    /// here), in the q8f32 two-plane layout over `rows = n_head · latent`
    /// rows of `k = nope` (`qs` rows × k/4 words, `d` rows × k/32 scales),
    /// head-major, block (row, b) at `wblocks[row·nope/32 + b]`, each filed
    /// under [`derived_name`]. An empty range derives nothing.
    pub fn derive(
        stream: &CudaStream,
        file: &Split,
        layers: Range<usize>,
        w: &mut Weights,
    ) -> Result<(), GpuError> {
        if !layers.is_empty() {
            let gguf = one_shard(file, "Body::derive")?;
            derive_blocks(stream, &Derived::new(gguf)?, layers, w)?;
        }
        Ok(())
    }

    /// Everything the chain of `layers` needs resident, over the weights
    /// already loaded and derived: the caches, the arena and the step module.
    fn load(
        gpu: &Gpu,
        file: &Split,
        w: &Weights,
        layers: Range<usize>,
        ctx_max: usize,
    ) -> Result<Body, GpuError> {
        let gguf = one_shard(file, "Body::load")?;
        Body::assemble(gpu, gguf, w, layers, ctx_max, None)
    }

    /// The file tensors of a hybrid load of `layers` (crate::hybrid): every
    /// tensor a whole-model load uploads, except that each routed expert
    /// stack keeps only its experts `[0, n_l)` — the leading rows the `_sel`
    /// kernels address.
    fn hybrid_weights(
        stream: &CudaStream,
        file: &Split,
        layers: Range<usize>,
        n_l: usize,
    ) -> Result<Weights, GpuError> {
        let model = hybrid_tensors(file, &layers)?;
        let n_l = u64::try_from(n_l)
            .map_err(|_| GpuError::shape("Body::hybrid_weights", "n_l passes u64"))?;
        let rows = model
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| hybrid_row(i, t, &model, n_l))
            .collect::<Result<Vec<_>, _>>()?;
        Weights::load_rows(stream, file, &model, &rows, 0)
    }

    /// [`Body::load`] of a hybrid load, over the weights already loaded and
    /// derived: a body whose routed layers hand experts `[cfg.n_l, n_expert)`
    /// to a host tier that keeps `file` and takes its expert plans from
    /// `derived`, what the derived weights were made from.
    fn load_hybrid(
        gpu: &Gpu,
        (file, derived): (Split, Derived),
        w: &Weights,
        layers: Range<usize>,
        ctx_max: usize,
        cfg: HybridConfig,
    ) -> Result<Body, GpuError> {
        let what = "Body::load_hybrid";
        let gguf = one_shard(&file, what)?;
        let mut body = Body::assemble(gpu, gguf, w, layers.clone(), ctx_max, Some(cfg.n_l))?;
        let (n_used, n_expert, ff) = body
            .moe
            .as_ref()
            .map(|m| (m.n_used, m.n_expert, m.ff))
            .ok_or(GpuError::state(
                what,
                "no resident layer routes: nothing to split",
            ))?;
        let hidden = body.scratch.dims.hidden;
        let shape = BoundaryShape { hidden, n_used };
        let slots = SlotMap::prefix(layers.clone(), n_expert, cfg.n_l)?;
        let boundary = Boundary::new(gpu.context(), gpu.stream(), shape)?;
        let host = PlanHost::new(derived, file, hidden, ff, n_used)?;
        body.hybrid = Some(Hybrid::new(boundary, slots, host, layers.len())?);
        Ok(body)
    }
}

// --------------------------------------------------------- the chain body

impl ChainBody for Body {
    type Input = DecodeInput;
    type Host = Body;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::Deepseek2
    }

    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        Ok(DecodeInput { token, pos })
    }

    /// The token id, the KV landing row, the live key count and the rope
    /// cos/sin cache (host YaRN math, one position) all share `step_params`,
    /// so the refresh is one async pinned host-to-device copy.
    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        let DecodeInput { token, pos } = *input;
        let s = &mut self.scratch;
        self.mla.rope.cache_into(pos, &mut s.cs_host);
        let len = 3 + s.cs_host.len();
        {
            let host = s.params_stage.host_mut()?;
            host[0] = token;
            host[1] = pos;
            host[2] = pos + 1;
            for (dst, &v) in host[3..len].iter_mut().zip(&s.cs_host) {
                *dst = v.to_bits();
            }
        }
        s.params_stage
            .upload_into(stream, &mut s.step_params, len)?;
        s.pos_host = pos;
        Ok(())
    }

    fn enqueue_chain(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut crate::head::Head,
    ) -> Result<(), GpuError> {
        dispatch::enqueue_chain(
            gpu,
            &self.step,
            w,
            &self.names,
            &mut self.kv,
            &mut self.scratch,
            &self.mla,
            self.moe.as_ref(),
            head,
            self.hybrid.as_mut(),
        )
    }

    /// Every layer's cache is zeroed, because the flash walks whole key
    /// segments and a stale row inside the last segment of a short run is a
    /// real key row, not a skipped one. The host tier's reset comes first
    /// ([`Hybrid::reset`]): a poison it cannot lift fails the reset before
    /// anything is zeroed. On a hybrid load the routed experts' gate/up rows
    /// are zeroed too: a hybrid step quantizes every slot's row and writes
    /// only the card's, so a host slot's row keeps what an earlier step left
    /// there — NaN, after a step that faulted.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        if let Some(h) = self.hybrid.as_mut() {
            h.reset(gpu.stream())?;
            if let Some(m) = self.scratch.moe.as_mut() {
                m.h_exp.zero_raw(gpu.stream())?;
            }
        }
        for cache in self.kv.iter_mut() {
            cache.buf_mut().zero_raw(gpu.stream())?;
        }
        Ok(())
    }

    /// One architecture-wide rms epsilon serves every norm, the head's
    /// included.
    fn head_eps(&self) -> f32 {
        self.mla.eps
    }

    fn resident_bytes(&self) -> usize {
        self.kv.iter().map(|c| c.buf().len() * 2).sum::<usize>()
            + self.scratch.bytes()
            + self
                .hybrid
                .as_ref()
                .map_or(0, |h| h.boundary().device_bytes())
    }

    fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// The body is its own host service; an all-card load serves nothing.
    fn host(&mut self) -> Option<&mut Body> {
        Some(self)
    }
}

impl HostServed for Body {
    /// The host tier's share of the replay, on a hybrid load; nothing on an
    /// all-card one.
    fn serve_captured(&mut self, chain: Chain) -> Result<(), GpuError> {
        match self.hybrid.as_mut() {
            Some(h) => h.serve_captured_of(chain),
            None => Ok(()),
        }
    }

    fn serves(&self, chain: Chain) -> bool {
        self.hybrid.as_ref().is_some_and(|h| h.serves(chain))
    }

    fn watch_launch(&mut self, failed: &Arc<AtomicBool>) {
        if let Some(h) = self.hybrid.as_mut() {
            h.watch_launch(failed);
        }
    }

    fn take_host_refusal(&mut self) -> Option<Refusal> {
        self.hybrid.as_mut().and_then(Hybrid::take_step_refusal)
    }

    /// A V2-Lite load is not placed: its tier holds no host set.
    fn host_residency(&self) -> Option<&HostResidency> {
        self.hybrid.as_ref().and_then(Hybrid::residency)
    }
}

impl Instrumented for Body {
    /// The pattern is deterministic in `rows` alone: the same `rows` gives the
    /// same bytes. Every row differs (a repeated row makes the softmax
    /// uniform, a different path from a real cache) and no value is zero, inf
    /// or NaN by construction.
    fn seed_depth(&mut self, gpu: &Gpu, rows: usize) -> Result<(), GpuError> {
        let block = seed_pattern(rows, self.cache_cols("GpuModel::seed_depth")?);
        for cache in self.kv.iter_mut() {
            seed_cache(gpu, cache, &block, "seed_depth")?;
        }
        Ok(())
    }
}

impl Probed for Body {
    /// The probe changes which launches a layer issues, so the layer graph a
    /// block gate captured goes with it.
    fn set_probe(&mut self, probe: StepProbe) -> Result<(), GpuError> {
        self.scratch.probe_cfg = probe;
        self.layer_graph = None;
        Ok(())
    }
}

/// The derived q_nope2 weights of every block in `layers`, from `derived`,
/// filed into `w` (see [`Body::derive`]).
fn derive_blocks(
    stream: &CudaStream,
    derived: &Derived,
    layers: Range<usize>,
    w: &mut Weights,
) -> Result<(), GpuError> {
    for l in layers {
        let params = &derived.block_plan(l)?.attn.params;
        let (rows, k) = (params.n_head * params.latent, params.nope);
        let blocks = derived.wk_b_all_heads(l)?;
        // The resident shape is the q8f32 kernel's: rows = n_head·
        // latent rows of k = nope. The block count must be exactly
        // rows·k/32 — a disagreement is a load error naming the
        // geometry, never a silent reshape.
        let want = rows * (k / 32);
        if blocks.len() != want {
            return Err(GpuError::shape(
                "Body::derive",
                format!(
                    "block {l}: {} q8 blocks, want rows·k/32 = {rows}·{k}/32 = {want}",
                    blocks.len()
                ),
            ));
        }
        let (qs, d) = q8_0_planes(blocks);
        w.insert_derived(
            derived_name(l),
            DevWeight::Q8_0Derived {
                qs: DeviceTensor::upload(stream, &qs, rows, k / 4)?,
                d: DeviceTensor::upload(stream, &d, rows, k / 32)?,
                k,
            },
        )?;
    }
    Ok(())
}

// ------------------------------------------------------ the hybrid load rows
//
// Load rows, not a fit: `Weights::load_rows` reads their segments and checks
// each upload against the segment's `resident_bytes`; the roles are the
// file's, and no budget is planned.

/// Every tensor of `file` in a block of `layers` or in no block, with its
/// role, and the model's layer and expert counts as [`Hparams`] reads them.
fn hybrid_tensors(file: &Split, layers: &Range<usize>) -> Result<ModelTensors, GpuError> {
    let what = "Body::hybrid_weights";
    let g = file
        .shard(0)
        .ok_or(GpuError::state(what, "the file has no shard 0"))?;
    let hp = Hparams::read(g).map_err(|e| GpuError::plan(what, e))?;
    let as_u64 = |n: usize, key: &str| {
        u64::try_from(n).map_err(|_| GpuError::shape(what, format!("{key} {n} passes u64")))
    };
    let experts = as_u64(hp.experts.n_expert, "expert_count")?;
    let experts_used = as_u64(hp.experts.n_used, "expert_used_count")?;
    let mut tensors = Vec::new();
    for (shard, t) in file.iter_tensors() {
        let layer = block_of(&t.name);
        if layer.is_some_and(|l| !layers.contains(&l)) {
            continue;
        }
        tensors.push(ModelTensor {
            name: t.name.clone(),
            shard,
            layer,
            role: role_of(&t.name),
            ty: t.ty,
            dims: t.dims.clone(),
            file_bytes: t.nbytes,
            gathered_rows: (role_of(&t.name) == Role::TokenEmbedding).then_some(1),
        });
    }
    Ok(ModelTensors {
        tensors,
        layers: hp.n_layer,
        experts,
        experts_used,
        bf16_words: |_| false,
        dense_slab: None,
    })
}

/// Tensor `t`'s load row: whole on card 0 in its card format, or — a routed
/// stack of `model`'s — experts `[0, n_l)` on the card and the rest in the
/// host file (the `_sel` kernels here read an id as its slot, so the card
/// list is the id prefix).
fn hybrid_row(i: usize, t: &ModelTensor, model: &ModelTensors, n_l: u64) -> Result<Row, GpuError> {
    let what = "Body::hybrid_weights";
    if t.role != Role::RoutedExperts {
        return placement::whole_on_card(i, t, 0, model).map_err(|e| GpuError::plan(what, e));
    }
    if t.dims.len() != 3 || n_l > model.experts {
        return Err(GpuError::shape(
            what,
            format!(
                "{} {:?} is not a stack of {} experts to split at {n_l}",
                t.name, t.dims, model.experts
            ),
        ));
    }
    ExpertList::prefix(n_l)
        .and_then(|on_card| placement::routed_row(i, t, 0, on_card, model))
        .map_err(|e| GpuError::plan(what, e))
}

/// `Some(L)` for a `blk.L.*` name.
fn block_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// A deepseek2 tensor's role by name. The block without a router carries a
/// dense FFN, which takes the shared expert's role: both are read whole by
/// every token, which is all a load plan asks of a role.
fn role_of(name: &str) -> Role {
    let Some((_, stem)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return if name.starts_with("token_embd") {
            Role::TokenEmbedding
        } else {
            Role::Head
        };
    };
    if stem.contains("_exps") {
        Role::RoutedExperts
    } else if stem.starts_with("ffn_gate_inp") {
        Role::Router
    } else if stem.starts_with("ffn_norm") {
        Role::FfnNorm
    } else if stem.starts_with("ffn_") {
        Role::SharedExpert
    } else {
        Role::Attention
    }
}

// --------------------------------------------------- the hybrid instruments

/// What one hybrid layer's run leaves, read back for a gate.
pub struct HybridTaps {
    /// The MoE half's input residual.
    pub ffn_inp: Vec<f32>,
    /// The routing as the router wrote it into the handoff.
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
    /// The card's expert outputs by slot, `n_used × hidden`: a host slot's
    /// are the zeros the layer wrote there.
    pub down: Vec<f32>,
    /// The shared expert's output.
    pub shexp: Vec<f32>,
    /// The host experts' weighted sum, as the host wrote it.
    pub hsum: Vec<f32>,
    /// The layer's output residual.
    pub l_out: Vec<f32>,
}

impl GpuModel<Body> {
    /// Eagerly run hybrid routed layer `l` for the input residual `x_in` at
    /// `pos` (rows `0..pos` already in that layer's cache — this call appends
    /// row `pos`), serve its host share, and read the layer back.
    /// Synchronizes; gate/debug use. A fault the call reads back is its
    /// error and poisons the model as a step's fault does
    /// ([`GpuModel::note_fault`]): a later step, and this call, refuse until
    /// [`GpuModel::reset`].
    pub fn step_layer_hybrid(
        &mut self,
        l: usize,
        x_in: &[f32],
        pos: u32,
    ) -> Result<HybridTaps, GpuError> {
        let what = "GpuModel::step_layer_hybrid";
        self.refuse_if_poisoned(what)?;
        self.check_pos(pos, what)?;
        self.set_layer_input(x_in)?;
        self.refresh_params(0, pos)?;
        let slot = self.layer_slot(l, what)?;
        let (gpu, w, body) = self.body_parts(what)?;
        let r = body.enqueue_hybrid_layer(gpu, w, slot);
        let r = self.name_host_refusal(r);
        self.note_fault(what, r)?;
        let (gpu, _, body) = self.body_parts(what)?;
        let stream = gpu.stream();
        let h = body
            .hybrid
            .as_ref()
            .ok_or(GpuError::state(what, "not a hybrid load"))?;
        let s = &body.scratch;
        let m = s
            .moe
            .as_ref()
            .ok_or(GpuError::state(what, "no MoE arena"))?;
        Ok(HybridTaps {
            ffn_inp: s.ffn_inp.to_host_vec(stream)?,
            ids: h.boundary().ids.to_host_vec(stream)?,
            weights: h.boundary().weights.to_host_vec(stream)?,
            down: m.down.to_host_vec(stream)?,
            shexp: m.shexp.to_host_vec(stream)?,
            hsum: h.hsum_copy()?,
            l_out: s.l_out.to_host_vec(stream)?,
        })
    }

    /// The host tier's counters, on a hybrid load.
    pub fn hybrid_stats(&self) -> Option<HybridStats> {
        self.body("GpuModel::hybrid_stats")
            .ok()?
            .hybrid
            .as_ref()
            .map(Hybrid::stats)
    }

    /// The host tier's protocol words, on a hybrid load.
    pub fn hybrid_words(&self) -> Option<HybridWords> {
        self.body("GpuModel::hybrid_words")
            .ok()?
            .hybrid
            .as_ref()
            .map(Hybrid::words)
    }
}
