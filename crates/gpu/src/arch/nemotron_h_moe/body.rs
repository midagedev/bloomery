//! The nemotron_h_moe `ChainBody`: the file's shape read and checked once at
//! load, each layer's weight names, site types and router instance resolved
//! once, the caches, the scan stores and the router results allocated once,
//! and the per-step record refreshed before every enqueue or replay.

use super::moe::{MoeKernels, MoeLayer, MoeScratch, MoeShape, Routing, routed, sel32_words};
use super::placed::{PLACED_ROWS, Placed, PlacedOpen, StepWalk, plan_map};
use super::program::Program;
use crate::DeviceBufferRaw;
use crate::arch::hybrid::{
    self, Acts, Cx, DecodeInput, GqaLayer, Kernels, MambaLayer, Names, Site, Trunk, Words,
    attention_heads, derive_zero_conv_bias, mamba_shape, scan_stores,
};
use crate::card_leg::Relu2Leg;
use crate::checkpoint::Checkpoints;
use crate::flash_gqa::GROUP_16;
use crate::flash_gqa_prefill::FlashGqaPrefill;
use crate::folder::Model;
use crate::head::Head;
use crate::host::StepLeg;
use crate::host::swap::Residency;
use crate::model::fit::FIT_RESERVE;
use crate::model::{ChainBody, GpuModel, Slots, refuse_reserve_past, refuse_scratch_past};
use crate::q38::Q38Kernels;
use crate::quant_sel::QuantSelKernels;
use crate::recur::RecStore;
use crate::site::{Form, SiteTy};
use crate::tensor::Q8ACT_MAX_K;
use crate::weights::Weights;
use crate::{Branch, DeviceTensor, Gpu, GpuError};
use bloomery_levers::HostCfg;
use chain::arch::nemotron_h_moe::plan::MoePlan;
use chain::arch::nemotron_h_moe::read::layer_plans;
use chain::hybrid::plan::LayerPlan;
use chain::hybrid::walk::Walk;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::{GgmlType, Split};
use model::arch::Arch;
use model::arch::names::blk;
use model::arch::nemotron_h_moe::hparams::{Hparams, Kind};
use model::arch::nemotron_h_moe::names;
use model::arch::nemotron_h_moe::place;
use model::arch::nemotron_h_moe::spec;
use model::placement::Plan;
use std::ops::Range;
use std::sync::Arc;

use super::prefill::{PassSizes, Prompt, choose_pass_rows, pass_rows_max};
use super::router::Routers;

const WHAT: &str = "nemotron_h_moe::Body::load";
const STEP: &str = "nemotron_h_moe::Body::enqueue_chain";

// The plan keeps the pass's bytes at the placed load's rows out of the expert budget.
const _: () = assert!(PLACED_ROWS == place::PASS_ROWS);

/// The file types a Mamba-2 or attention projection launches: NVFP4 through
/// its gemv on the q8_1 rows, Q8_0 through the f32 one, Q5_0 through its gemv
/// on the q8 blocks of 32 and Q4_K through its gemv on the q8_1 rows. On the
/// prompt a Q5_0 or Q4_K site is a GEMM at any row count, a Q8_0 or NVFP4 one
/// past [`place::COLS`] rows ([`site::gemm`](crate::site::gemm)).
const SITE_TYPES: &[SiteTy] = &[SiteTy::Nvfp4, SiteTy::Q8_0, SiteTy::Q5_0, SiteTy::Q4K];

/// The token table's file types, each a resident form of
/// [`Q38Kernels::enqueue_embed_lookup`]: Q8_0 planes, Q5_0 packed rows or Q4_K
/// words.
const EMBED_TYPES: &[SiteTy] = &[SiteTy::Q8_0, SiteTy::Q5_0, SiteTy::Q4K];

/// A layer, by the kind the file's per-layer arrays give it.
pub(super) enum Layer {
    Mamba(MambaLayer),
    Attn(GqaLayer),
    Moe(MoeLayer),
}

impl Layer {
    pub(super) fn sites(&self) -> Vec<&Site> {
        match self {
            Layer::Mamba(m) => m.sites().to_vec(),
            Layer::Attn(a) => a.sites(),
            Layer::Moe(m) => m.sites(),
        }
    }
}

/// The nemotron_h_moe chain over one sequence on one card.
pub struct Body {
    /// The token table's name ([`EMBED_TYPES`]).
    pub(super) embed: String,
    pub(super) sh: hybrid::Shape,
    /// The chain's plans, one a layer: the walk's order, from the file's header.
    pub(super) plans: Vec<LayerPlan<MoePlan>>,
    pub(super) moe: MoeShape,
    pub(super) layers: Vec<Layer>,
    pub(super) k: Kernels,
    pub(super) mk: MoeKernels,
    pub(super) q38: Q38Kernels,
    /// The prompt pass's attention: the prefill flash's split entry over the
    /// pass's rows (the step path keeps the trunk's group-16 flash).
    pub(super) prefill: FlashGqaPrefill,
    acts: Acts,
    s: hybrid::Scratch,
    ms: MoeScratch,
    /// The stream the shared expert's chain runs on beside the routed chain ([`Program`]).
    branch: Branch,
    /// The residual stream's second buffer ([`Body::enqueue`]).
    r: DeviceBuffer<f32>,
    /// The step record's host words, rewritten by every refresh.
    words: Words,
    /// The prompt pass's buffers ([`Body::enqueue_pass`]).
    pub(super) prompt: Prompt,
    /// The host tier and the card's side of it; `None` on a whole-card load.
    pub(super) placed: Option<Placed>,
    /// The sequence's checkpoints of the scan stores ([`super::seat`]).
    pub(super) ckpt: Checkpoints,
    ckpt_lens: Vec<usize>,
}

/// How a load holds the routed experts.
enum Open<'a> {
    /// Every expert resident, the prompt pass's rows the user's or the
    /// chooser's.
    Whole { pass_rows: Option<usize> },
    /// The plan's card segment resident and the rest on the host tier.
    Placed(Box<PlacedOpen<'a>>),
}

impl GpuModel<Body> {
    /// The whole model of `file` resident on `gpu`, plus the output head:
    /// every tensor in its kernels' device format (the IQ2_XXS stacks in the
    /// file's blocks), K/V planes of `ctx` rows a key head, the scan stores,
    /// the routers' results and the step scratch. The model takes the file
    /// and closes it once the weights are resident. The prompt pass's rows
    /// are chosen at load from the card's room
    /// ([`choose_pass_rows`](super::prefill)): the largest that fits, at
    /// most [`pass_rows_max`](super::prefill::pass_rows_max) of the model's
    /// picks. A checkpoint
    /// folder has no whole-card open: its card tensors come through a part
    /// source, which only a plan's load reads ([`GpuModel::open_placed`]), and
    /// a plan whose card holds every routed expert is its whole-card load.
    pub fn open(gpu: Gpu, file: Split, ctx: usize) -> Result<GpuModel<Body>, GpuError> {
        Self::open_with_pass_rows(gpu, file, ctx, None)
    }

    /// [`GpuModel::open`](GpuModel::<Body>::open) with the prompt pass's rows
    /// as the user named them: `None` is the chooser's, `Some(rows)` exactly
    /// those or a named refusal (the free bytes, the need, the largest size
    /// that fits), never shrunk.
    pub fn open_with_pass_rows(
        gpu: Gpu,
        file: Split,
        ctx: usize,
        pass_rows: Option<usize>,
    ) -> Result<GpuModel<Body>, GpuError> {
        // The trunk's blocks: the next-token block a file may close with is
        // carried, never loaded.
        let hp = Hparams::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
        GpuModel::load_blocks(
            gpu,
            &file,
            ctx,
            0..hp.n_trunk,
            true,
            |stream, w| {
                Body::derive(stream, &file, w)?;
                sel32_words(stream, &file, w, &hp)
            },
            |gpu, w, ()| Body::load(gpu, &file, w, ctx, Open::Whole { pass_rows }),
        )
    }

    /// Card `card` of `plan` resident: the weights the plan puts on the card
    /// (each routed stack's card experts, in the plan's order), the stores at
    /// the plan's `ctx_max` and the step's buffers, and the host tier over the
    /// layers whose experts the plan leaves on the host, in relu² through the
    /// common host run ([`crate::host`]). The prompt runs as passes of up to
    /// [`PLACED_ROWS`] rows through the host tier's batch port
    /// ([`GpuModel::prefill`](GpuModel::<Body>::prefill)), the pass's buffers
    /// cut from the card's room as a whole-card load's are.
    /// `file` is a GGUF split or a checkpoint folder ([`Model`]): a folder's
    /// card tensors are read through its part source and its host experts
    /// where the folder stores them, and a plan that leaves no expert on the
    /// host is the folder's whole-card load.
    /// Refused by name: a plan of other than one card holding every layer,
    /// with an expert tier, a layer whose card count the file's does not
    /// admit, scratch past the plan's term for it, and a prompt pass past the
    /// plan's reserve for it ([`place::pass_reserve_bytes`]).
    pub fn open_placed(
        file: impl Into<Model>,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
    ) -> Result<GpuModel<Body>, GpuError> {
        let ctx = usize::try_from(plan.ctx_max)
            .ok()
            .filter(|&c| c > 0)
            .ok_or_else(|| GpuError::shape(WHAT, format!("the plan's ctx_max {}", plan.ctx_max)))?;
        let (file, origin) = file.into().into_origin(Residency::Off, plan)?;
        GpuModel::load_placed_bytes(
            file,
            origin.bytes(),
            plan,
            card,
            host,
            |stream, file, _, w| Body::derive(stream, file, w),
            |gpu, file, w, set| {
                let file = Arc::new(file);
                let open = PlacedOpen {
                    plan,
                    file: Arc::clone(&file),
                    host,
                    set,
                };
                let body = Body::load(gpu, &file, w, ctx, Open::Placed(Box::new(open)))?;
                refuse_scratch_past(
                    WHAT,
                    plan,
                    card,
                    body.scratch_bytes(),
                    "the step's buffers, the routers' results, the quantized forms, the host \
                     boundary, the slot map's copy",
                )?;
                Ok(body)
            },
        )
    }
}

impl Body {
    /// Every site's width must be one the form it reads at that width takes
    /// ([`crate::arch::hybrid::Site::reads`]):
    /// a K-quant site's q8_1 blocks of 256 values, a Q8_0 or Q5_0 site's q8
    /// blocks of 32 (the Q8_0 site's gemv reads the f32 rows, its wide GEMM
    /// the blocks of 32), an F32 site's f32 rows (any width). A width no
    /// form takes is refused by name, with the site and the width.
    fn refuse_widths(layers: &[Layer]) -> Result<(), GpuError> {
        for l in layers {
            for s in l.sites() {
                let gran = match s.reads() {
                    Form::Q8x128 => 256,
                    Form::Q8Blocks32 | Form::Q8x32 => 32,
                    Form::F32 => continue,
                };
                if s.k == 0 || !s.k.is_multiple_of(gran) || s.k > Q8ACT_MAX_K {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "{}: a form of {gran} values takes a width that is a positive multiple of \
                             {gran} up to {Q8ACT_MAX_K}, got {}",
                            s.name(),
                            s.k()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The weights a load derives before any name is resolved: the zero conv
    /// bias of a file whose Mamba-2 layers hold none.
    fn derive(stream: &CudaStream, file: &Split, w: &mut Weights) -> Result<(), GpuError> {
        let hp = Hparams::read(file).map_err(|e| GpuError::plan(WHAT, e))?;
        derive_zero_conv_bias(
            w,
            file,
            hp.kinds
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == Kind::Mamba)
                .map(|(l, _)| l),
            hp.ssm.conv_dim,
            stream,
        )
    }

    fn load(
        gpu: &Gpu,
        file: &Split,
        w: &Weights,
        ctx: usize,
        open: Open<'_>,
    ) -> Result<Body, GpuError> {
        let hp = Hparams::read(file).map_err(|e| GpuError::plan(WHAT, e))?;
        let map = match &open {
            Open::Whole { .. } => None,
            Open::Placed(o) => Some(plan_map(o.plan, &hp)?),
        };
        // A companion `.scale` is read for NVFP4 projections only
        // (weights::tensor_scales); a scaled Q8_0 ssm_in/ssm_out would enter
        // the scan unscaled, so the load refuses it by name.
        for (l, kind) in hp.kinds.iter().enumerate() {
            if *kind != Kind::Mamba {
                continue;
            }
            for (stem, scale) in [
                (names::SSM_IN, names::SSM_IN_SCALE),
                (names::SSM_OUT, names::SSM_OUT_SCALE),
            ] {
                let name = blk(l, stem);
                if let Some((_, t)) = file.find(&name)
                    && t.ty != GgmlType::NVFP4
                    && file.find(&blk(l, scale)).is_some()
                {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "{name}: a companion {scale} is read for NVFP4 only, this \
                             projection is {}",
                            t.ty
                        ),
                    ));
                }
            }
        }
        let ssm = hp.ssm;
        let mamba = mamba_shape(WHAT, &ssm)?;
        let n_kv = attention_heads(
            WHAT,
            hp.kinds
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == Kind::Attention)
                .map(|(l, _)| (l, hp.kv[l])),
            (hp.n_head, hp.key_len, hp.value_len),
            GROUP_16,
        )?;
        let hidden = hp.n_embd;
        let stream = gpu.stream();
        let names = Names {
            what: WHAT,
            file,
            w,
            types: SITE_TYPES,
        };
        let read = spec::read(file).map_err(|e| GpuError::plan(WHAT, e))?;
        let plans = layer_plans(file, WHAT, &read.spec.layers, hidden, SITE_TYPES)?;
        let embed = names::token_embd();
        names.site(&embed, (hp.n_vocab, hidden), EMBED_TYPES)?;
        let mut layers = Vec::with_capacity(hp.n_trunk);
        for (l, plan) in plans.iter().enumerate() {
            let n_card = |n_expert: usize| match &map {
                Some((m, _)) => m.on_card(l),
                None => Ok(n_expert),
            };
            layers.push(match plan {
                LayerPlan::Mamba(p) => Layer::Mamba(names.mamba_of(p, hidden, stream)?),
                LayerPlan::Attn(p) => Layer::Attn(names.attn_of(p, (hidden, ctx), stream)?),
                LayerPlan::Ffn(p) => Layer::Moe(MoeLayer::load(
                    &names,
                    p,
                    l,
                    &hp,
                    n_card(p.n_expert)?,
                    stream,
                )?),
            });
        }
        Body::refuse_widths(&layers)?;
        let mut acts = Acts::new(stream, layers.iter().flat_map(Layer::sites))?;
        for layer in &layers {
            if let Layer::Moe(m) = layer {
                for (k, cols) in m.forms(&hp) {
                    acts.add_q8_1(stream, k, cols)?;
                }
            }
        }
        let sh = hybrid::Shape {
            hidden,
            eps: hp.rms_eps,
            mamba,
            n_kv,
            ctx,
        };
        let moe = MoeShape {
            width: hp.experts_width() as usize,
            top_k: hp.top_k_max(),
            shared_ff: hp.shared_ff,
            scale: hp.weights_scale,
        };
        let ff = hp.experts.iter().flatten().map(|x| x.ff).max().unwrap_or(0);
        // A whole-card load's pass rows come from the card's room after the
        // weights, the stores and the acts are resident: the largest pass
        // whose buffers fit what is left, before anything after them
        // allocates; a plan of the card keeps the bytes of [`PLACED_ROWS`] rows of
        // them out of the expert budget. A placed load's passes are at most the
        // host union's columns ([`PLACED_ROWS`]); its host tier is made for them.
        let (prompt, placed) = match open {
            Open::Whole { pass_rows } => {
                let sizes = PassSizes::of((&sh, moe, hp.n_head), &layers, false);
                let free = gpu.alloc_room()?;
                let cap = pass_rows_max(moe.top_k);
                let rows = choose_pass_rows(&sizes, (ctx, pass_rows), free, cap)?;
                (Prompt::new(stream, &sizes, rows)?, None)
            }
            Open::Placed(o) => {
                let map = map.ok_or(GpuError::state(WHAT, "a slot map for a placed load"))?;
                let sizes = PassSizes::of((&sh, moe, hp.n_head), &layers, true);
                // The plan kept the pass's bytes out of the expert budget
                // (`place::pass_reserve_bytes`): the rows are the largest inside that
                // reserve, and the made bytes are held to it.
                let reserve = place::pass_reserve_bytes(&hp, place::forms_of(file, &hp));
                let inside = (reserve as usize).saturating_add(FIT_RESERVE);
                let rows = choose_pass_rows(&sizes, (ctx, None), inside, PLACED_ROWS)?;
                let prompt = Prompt::new(stream, &sizes, rows)?;
                refuse_reserve_past(
                    WHAT,
                    "prompt pass buffers",
                    reserve,
                    prompt.bytes() as u64,
                    "the row buffers, the activation forms, the routes and the scratch",
                )?;
                let placed = Placed::new(gpu, &hp, &layers, map, (*o, rows))?;
                (prompt, Some(placed))
            }
        };
        let ctx_ = gpu.context();
        let lens: Vec<usize> = scan_stores(super::seat::mambas(&mut layers).map(|m| &mut m.store))
            .iter()
            .map(|store| store.len())
            .collect();
        let ckpt = hybrid::sequence(gpu, lens.clone(), ctx)?;
        // The relu² form's buffers, one an expert width of the layers whose
        // card experts are 32-value stacks, and its modules where there is one.
        let mut relu2: Vec<usize> = Vec::new();
        for ff in layers.iter().filter_map(|l| match l {
            Layer::Moe(m) => m.relu2_ff(),
            _ => None,
        }) {
            if !relu2.contains(&ff) {
                relu2.push(ff);
            }
        }
        Ok(Body {
            prompt,
            placed,
            ckpt,
            ckpt_lens: lens,
            plans,
            k: Kernels::load(gpu)?,
            mk: MoeKernels {
                routers: Routers::load(ctx_)?,
                iq: QuantSelKernels::load(ctx_, gpu.fault_word())?,
                relu2: (!relu2.is_empty())
                    .then(|| Relu2Leg::load(gpu))
                    .transpose()?,
            },
            q38: Q38Kernels::load(ctx_)?,
            prefill: FlashGqaPrefill::load(ctx_)?,
            acts,
            s: hybrid::Scratch::new(stream, &sh, hp.n_head, 0)?,
            ms: MoeScratch::new(stream, moe, (hidden, ff), &relu2)?,
            branch: Branch::new(gpu.stream_handle())?,
            r: DeviceBuffer::zeroed(stream, hidden)?,
            words: Words::new(ctx_, n_kv)?,
            sh,
            moe,
            layers,
            embed,
        })
    }

    /// Device bytes the body holds past the weights and the stores: what the
    /// plan sets aside as scratch, the one owner of the term
    /// [`Body::resident_bytes`] adds the stores and the prompt pass's buffers
    /// to (those are the plan's prompt reserve, or on a whole-card load the card's
    /// room, not the plan's scratch).
    fn scratch_bytes(&self) -> usize {
        let routes: usize = self
            .layers
            .iter()
            .map(|l| match l {
                Layer::Moe(m) => m.route.bytes(),
                _ => 0,
            })
            .sum();
        routes
            + self.s.bytes()
            + self.ms.bytes()
            + self.acts.bytes()
            + self.r.num_bytes()
            + self.k.kgemv.device_bytes()
            + self.placed.as_ref().map_or(0, Placed::device_bytes)
    }

    /// The placed side of a placed load (the host tier and the card's side of
    /// it), `None` on a whole-card load: a gate's instrument.
    #[must_use]
    pub fn placed(&self) -> Option<&Placed> {
        self.placed.as_ref()
    }

    /// Layer `layer`'s scan state read back (a gate's instrument; it
    /// synchronizes `stream`). A layer that is not a Mamba-2 layer is refused
    /// by name.
    pub fn scan_state(&self, stream: &CudaStream, layer: usize) -> Result<Vec<f32>, GpuError> {
        match self.layers.get(layer) {
            Some(Layer::Mamba(m)) => Ok(m.store.state.to_host_vec(stream)?),
            _ => Err(GpuError::shape(
                "nemotron_h_moe::Body::scan_state",
                format!("layer {layer} holds no scan state"),
            )),
        }
    }

    /// MoE layer `layer`'s last routing read back ([`Routing`]: the kept
    /// ids in rank order, their weights and every expert's unbiased score; a
    /// gate's instrument, it synchronizes `stream`). A layer that is not a
    /// MoE layer is refused by name.
    pub fn routing(&self, stream: &CudaStream, layer: usize) -> Result<Routing, GpuError> {
        match self.layers.get(layer) {
            Some(Layer::Moe(m)) => routed(m, stream),
            _ => Err(GpuError::shape(
                "nemotron_h_moe::Body::routing",
                format!("layer {layer} routes no experts"),
            )),
        }
    }

    /// The whole chain: the embedding, every layer, then `head`, as the walk of the body's plans
    /// orders the ops of [`Program`]. The residual stream alternates between the head's input and
    /// the body's own buffer ([`Program`]). A placed load walks its layers through the host tier's
    /// step port instead ([`StepWalk`]), which runs the same ops per layer around each host leg.
    fn enqueue(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        let cx = Cx {
            what: STEP,
            gpu,
            w,
            k: &self.k,
            sh: self.sh,
        };
        let in_head = self.layers.len().is_multiple_of(2);
        let mut program = Program {
            t: Trunk {
                cx,
                s: &mut self.s,
                acts: &mut self.acts,
                r: &mut self.r,
                head: &mut *head,
                in_head,
            },
            embed: &self.embed,
            q38: &self.q38,
            mk: &self.mk,
            moe: self.moe,
            layers: &mut self.layers,
            ms: &mut self.ms,
            branch: &mut self.branch,
        };
        if let Some(Placed { hybrid, side }) = self.placed.as_mut() {
            let mut leg = StepLeg::new(gpu.stream(), hybrid);
            StepWalk {
                ops: &mut program,
                plans: &self.plans,
                side,
            }
            .walk(&mut leg)?;
            return head.enqueue(gpu, w);
        }
        Walk::new(&mut program, &self.plans, 1).run(1)
    }
}

impl ChainBody for Body {
    type Input = DecodeInput;
    type Host = Placed;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::NemotronHMoe
    }

    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        Ok(DecodeInput { token, pos })
    }

    /// The step record in one copy ([`Words::refresh`]).
    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        self.words.refresh(
            "nemotron_h_moe::Body::refresh",
            stream,
            &self.sh,
            input,
            &mut self.s.words,
        )
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        self.enqueue(gpu, w, head)
    }

    /// Every scan state and conv ring back to zero, and no checkpoint held. The K/V planes need
    /// nothing: the flash never reads a row at or past the live count, and
    /// every row below it is written by its own step first. The router's
    /// results are written whole by every step before any read. A placed
    /// load's expert up rows are cleared too: the launch that fills them skips
    /// the slots the host serves and the quantize after it reads every slot,
    /// so the non-finite rows a faulted call left would fault the next valid
    /// one.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        for layer in &mut self.layers {
            if let Layer::Mamba(m) = layer {
                m.store.clear(gpu.stream())?;
            }
        }
        self.ckpt.clear();
        if let Some(p) = self.placed.as_mut() {
            self.ms.up.zero_raw(gpu.stream())?;
            self.prompt.clear_expert_up(gpu.stream())?;
            p.reset(gpu.stream())?;
        }
        Ok(())
    }

    fn head_eps(&self) -> f32 {
        self.sh.eps
    }

    fn resident_bytes(&self) -> usize {
        let stores: usize = self
            .layers
            .iter()
            .map(|l| match l {
                Layer::Mamba(m) => m.store.bytes(),
                Layer::Attn(a) => a.bytes(),
                Layer::Moe(_) => 0,
            })
            .sum();
        stores + self.prompt.bytes() + self.scratch_bytes()
    }

    fn layers(&self) -> Range<usize> {
        0..self.layers.len()
    }

    fn host(&mut self) -> Option<&mut Placed> {
        self.placed.as_mut()
    }
}

enum LayerSeq {
    Mamba(RecStore),
    Attn {
        kc: DeviceTensor<u16>,
        vc: DeviceTensor<u16>,
    },
    Moe,
}

/// One resident sequence's Mamba-2 stores, attention K/V planes and host checkpoints.
pub struct Seq {
    layers: Vec<LayerSeq>,
    ckpt: Checkpoints,
}

impl Body {
    fn store_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                Layer::Mamba(m) => m.store.bytes(),
                Layer::Attn(a) => a.bytes(),
                Layer::Moe(_) => 0,
            })
            .sum()
    }
}

impl Slots for Body {
    type Seq = Seq;

    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        let need = self.store_bytes();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(GpuError::shape(
                WHAT,
                format!("sequence needs {need} store bytes, card has {free}"),
            ));
        }
        let stream = gpu.stream();
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Layer::Mamba(m) => Ok(LayerSeq::Mamba(RecStore::new(
                    stream,
                    [m.store.state.len(), m.store.ring.len()],
                    m.store.lanes,
                )?)),
                Layer::Attn(a) => Ok(LayerSeq::Attn {
                    kc: DeviceTensor::zeroed(stream, a.kc.rows(), a.kc.cols())?,
                    vc: DeviceTensor::zeroed(stream, a.vc.rows(), a.vc.cols())?,
                }),
                Layer::Moe(_) => Ok(LayerSeq::Moe),
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let ckpt = hybrid::sequence(gpu, self.ckpt_lens.clone(), self.sh.ctx)?;
        Ok(Seq { layers, ckpt })
    }

    fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        if self.layers.len() != seq.layers.len() {
            return Err(GpuError::shape(
                WHAT,
                "parked nemotron_h_moe sequence has another layer count",
            ));
        }
        for (layer, parked) in self.layers.iter_mut().zip(&mut seq.layers) {
            match (layer, parked) {
                (Layer::Mamba(m), LayerSeq::Mamba(pstore)) => {
                    std::mem::swap(&mut m.store, pstore);
                }
                (Layer::Attn(a), LayerSeq::Attn { kc, vc }) => {
                    std::mem::swap(&mut a.kc, kc);
                    std::mem::swap(&mut a.vc, vc);
                }
                (Layer::Moe(_), LayerSeq::Moe) => {}
                _ => {
                    return Err(GpuError::shape(
                        WHAT,
                        "parked nemotron_h_moe sequence layer kind mismatch",
                    ));
                }
            }
        }
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        Ok(())
    }

    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }
}
