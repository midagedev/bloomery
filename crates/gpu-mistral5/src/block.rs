//! The block program of Mistral 5 on the card: the wide residual's boundaries, the `E` sublayer
//! (shortcut row, router, latent routed experts, shared expert), the dense `-` sublayer, and the
//! mixer as a slot ([`Mixer`]) the attention and GDP rounds fill. The host reference it answers to
//! is `model::arch::mistral5::block::block_step`.
//!
//! A block's launches, in stream order, for `m` tokens (one launch each unless marked):
//!
//! 1. front ([`Program::enqueue_front`]): the boundary — the previous block's pending write
//!    (its FFN output, or a no-FFN block's mixer output; the embedding rows before block 0) fused
//!    with this block's mixer read and, for an `E` block, its shortcut read of the same block-start
//!    streams; then for an `E` block the router on the shortcut row (one launch up to [`ROUTE_ROWS`]
//!    rows, two past them) and the latent down-projection. After the front the routed branch's inputs — the
//!    latent rows, the expert ids and the weights — are complete ([`Program::taps`]):
//!    the routed branch reads nothing the mixer writes;
//! 2. card experts ([`Program::enqueue_card_experts`]): the common relu² card leg with the
//!    clamped square, four launches, over the slots whose expert id is below `n_card`: MXFP4
//!    stacks over the 32-value activation, the i-quants over the 128-value one, a block's form its
//!    stacks'; from [`Relu2Leg::GEMM_ROWS`] tokens its route-GEMM form, six launches that read a
//!    card expert once a 64-slot tile instead of once a slot (`Relu2Leg::enqueue_clamped_gemm`);
//! 3. the mixer ([`Program::enqueue_mixer`]);
//! 4. back ([`Program::enqueue_back`]): the boundary that writes the mixer output and reads the
//!    FFN row, then the shared expert (`E`) or the dense FFN: w1, the clamped square, w2;
//! 5. join ([`Program::enqueue_join`], `E` only): the slots' weighted sum and the routed norm in one
//!    launch over the card's rows and a host tier's rows (by each slot's place), then the latent
//!    up-projection. Its output and the shared expert's are the next front's pending write.
//!
//! So an `E` block is 13 launches at `m` = 1 beside its mixer (1 + 1 + 1 + 4 + 1 + 3 + 1 + 1), a
//! dense block 5, a no-FFN block 1, and the readout 1. An `E` block without a shortcut
//! ([`MoeSites::shortcut`] `None`, a next-token block) runs its router, latent projection and card
//! experts on the FFN row, after the back, in the same launches. A placement with a host expert tier records
//! an event after the front, hands the routed inputs to the host, and makes the stream wait on the
//! host's rows before the join; nothing else in the block waits on it.

#[path = "bulk_block.rs"]
pub(crate) mod bulk;

use crate::lin::Lin;
use crate::moe::{Join, JoinHosted, JoinKernels, MoeSpec, N_EXPERT, N_USED};
use crate::route::{ROUTE_ROWS, RouteKernels, RouteOut};
use crate::wide::{Coef, Read, WideKernels, WideSpec, Write};
use bloomery_gpu::card_leg::{LegShape, Relu2Bufs, Relu2Gemm, Relu2Leg, Relu2Run, Relu2Stacks};
use bloomery_gpu::joined::Joins;
use bloomery_gpu::relu2_clamp::Relu2ClampKernels;
use bloomery_gpu::route_body::sigmoid_keyed_512_10::RouterKernels;
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{Branch, Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use model::placement::kernels::DownForms;

/// What this file's errors name.
const WHAT: &str = "mistral5::Program";

/// A reader's load-time values: its factors `read[streams]` and the norm weight `[dim]` it feeds.
#[derive(Clone, Copy, Debug)]
pub struct ReaderIn<'a> {
    pub read: &'a [f32],
    pub norm: &'a [f32],
}

/// A writer's load-time values: its factors `write[streams]` and `keep[streams]`.
#[derive(Clone, Copy, Debug)]
pub struct WriterIn<'a> {
    pub write: &'a [f32],
    pub keep: &'a [f32],
}

/// An `E` sublayer's sites, by the names of their resident weights, and its small vectors.
#[derive(Clone, Copy, Debug)]
pub struct MoeSites<'a> {
    /// The shortcut pre-norm's reader (`shortcut_reader`, `shortcut_norm`): the routed branch reads
    /// the block-start streams through it, ahead of the mixer. `None`: the block has none, and the
    /// routed branch reads the FFN's normed row, after the block's back.
    pub shortcut: Option<ReaderIn<'a>>,
    /// `gate.weight`, `[N_EXPERT][dim]`, resident as F32.
    pub gate: &'a str,
    /// `router_biases`, [`N_EXPERT`] values (zeros where the checkpoint has none).
    pub bias: &'a [f32],
    /// `routed_expert_down_proj.weight`, `[latent][dim]`.
    pub down_proj: &'a str,
    /// The routed stacks `[up, down]`: the card's experts' `w1` `[ff][latent]` and `w2`
    /// `[latent][ff]`, resident as the card leg reads them.
    pub experts: [&'a str; 2],
    /// The experts the card's stacks hold: [`N_EXPERT`] on a whole-card load, the plan's id
    /// prefix on a placed one (0: no stack on the card, every slot the host tier's).
    pub n_card: usize,
    /// `routed_expert_norm.weight`, `[latent]`.
    pub norm: &'a [f32],
    /// `routed_expert_up_proj.weight`, `[dim][latent]`.
    pub up_proj: &'a str,
    /// The shared expert's `[w1, w2]`: `[shared_ff][dim]`, `[dim][shared_ff]`.
    pub shared: [&'a str; 2],
}

/// An FFN sublayer's sites.
#[derive(Clone, Copy, Debug)]
pub enum FfnSites<'a> {
    /// The dense `-` sublayer: `[w1, w2]` and its width.
    Dense { w: [&'a str; 2], ff: usize },
    /// The latent MoE `E` sublayer.
    Moe(MoeSites<'a>),
}

/// An FFN sublayer: its reader, writer and sites.
#[derive(Clone, Copy, Debug)]
pub struct FfnIn<'a> {
    pub reader: ReaderIn<'a>,
    pub writer: WriterIn<'a>,
    pub sites: FfnSites<'a>,
}

/// One block: the mixer's reader and writer, and its FFN sublayer, if any.
#[derive(Clone, Copy, Debug)]
pub struct BlockIn<'a> {
    pub attn_reader: ReaderIn<'a>,
    pub attn_writer: WriterIn<'a>,
    pub ffn: Option<FfnIn<'a>>,
}

/// What a mixer sees of the pass: the card, the pass's dense projections, the block, the tokens.
pub struct MixCx<'a> {
    pub gpu: &'a Gpu,
    /// The stream the mixer's launches go on: the card's, or a branch of it
    /// ([`Program::enqueue_mixer_on`]).
    pub stream: &'a CudaStream,
    pub lin: &'a Lin,
    pub block: usize,
    pub m: usize,
}

/// A block's mixer: attention, GDP, or a gate's stand-in. It reads the block's normed mixer rows
/// and writes its output rows, both `[m][dim]`, on the context's stream.
pub trait Mixer {
    /// Enqueue the mixer of `cx.block` over `cx.m` rows of `x` into `y`.
    fn enqueue(
        &mut self,
        cx: &MixCx<'_>,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError>;
}

/// A reader resolved at load: its factors' place and its norm on the card.
struct ReadPlan {
    at: usize,
    norm: DeviceBuffer<f32>,
}

impl ReadPlan {
    fn read(&self) -> Read<'_> {
        Read {
            at: self.at,
            norm: &self.norm,
        }
    }
}

struct MoePlan {
    shortcut: Option<ReadPlan>,
    gate: String,
    bias: DeviceBuffer<f32>,
    down_proj: String,
    experts: [String; 2],
    n_card: usize,
    norm: DeviceBuffer<f32>,
    up_proj: String,
    shared: [String; 2],
}

enum KindPlan {
    Dense { w: [String; 2], ff: usize },
    Moe(Box<MoePlan>),
}

struct FfnPlan {
    read: ReadPlan,
    write: usize,
    kind: KindPlan,
}

struct BlockPlan {
    attn_read: ReadPlan,
    attn_write: usize,
    ffn: Option<FfnPlan>,
}

/// The rows the next boundary writes into the streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    /// Before block 0: the embedding rows.
    Embed,
    /// A no-FFN block's mixer output through the writer at `at`.
    MixerOut { at: usize },
    /// An FFN output in the update rows (and the shared expert's in the extra rows) through the
    /// writer at `at`.
    Upd { extra: bool, at: usize },
}

/// Where a block's launches stand: the order a pass keeps ([`Program`] refuses another by name).
#[derive(Clone, Copy, Debug, Default)]
struct Stage {
    block: Option<usize>,
    front: bool,
    /// The routed branch's inputs are enqueued (an `E` block's; another block's at once).
    routed: bool,
    experts: bool,
    mixer: bool,
    back: bool,
    done: bool,
}

/// The pass's device rows, for `cap` tokens.
struct Bufs {
    streams: DeviceBuffer<f32>,
    mixer_in: DeviceBuffer<f32>,
    shortcut: DeviceBuffer<f32>,
    mixer_out: DeviceBuffer<f32>,
    ffn_in: DeviceBuffer<f32>,
    upd: DeviceBuffer<f32>,
    extra: DeviceBuffer<f32>,
    hidden: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    latent: DeviceBuffer<f32>,
    latent_sum: DeviceBuffer<f32>,
    latent_normed: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    leg: Relu2Bufs,
    /// The card leg's route-GEMM form, for runs of [`Relu2Leg::GEMM_ROWS`] tokens or more: on a
    /// program of that many rows whose card stacks all have one.
    gemm: Option<Relu2Gemm>,
    readout: DeviceBuffer<f32>,
}

/// The card taps of a pass, as the launches so far left them: every row a gate compares.
pub struct Taps<'a> {
    pub streams: &'a DeviceBuffer<f32>,
    pub mixer_in: &'a DeviceBuffer<f32>,
    pub shortcut: &'a DeviceBuffer<f32>,
    pub mixer_out: &'a DeviceBuffer<f32>,
    pub ffn_in: &'a DeviceBuffer<f32>,
    /// The router's logits, `[m][N_EXPERT]`.
    pub logits: &'a DeviceBuffer<f32>,
    pub ids: &'a DeviceBuffer<u32>,
    pub weights: &'a DeviceBuffer<f32>,
    pub latent: &'a DeviceBuffer<f32>,
    /// The card experts' rows, slot-major `[m · N_USED][latent]` (the card leg's down rows).
    pub slots: &'a DeviceBuffer<f32>,
    /// The slots' weighted sum, before the routed norm.
    pub latent_sum: &'a DeviceBuffer<f32>,
    /// The summed latent after the routed norm.
    pub latent_normed: &'a DeviceBuffer<f32>,
    /// The routed output (`E`) or the dense output.
    pub upd: &'a DeviceBuffer<f32>,
    /// The shared expert's output.
    pub extra: &'a DeviceBuffer<f32>,
    pub readout: &'a DeviceBuffer<f32>,
}

/// The loaded kernels.
struct Kernels {
    wide: WideKernels,
    join: JoinKernels,
    /// The router of a pass of more than [`ROUTE_ROWS`] rows.
    router: RouterKernels,
    /// The router of a step and of a verify.
    route: RouteKernels,
    leg: Relu2Leg,
    clamp: Relu2ClampKernels,
}

/// A model's blocks on the card: their resolved small vectors, the kernels, the pass's rows.
pub struct Program {
    wide: WideSpec,
    moe: MoeSpec,
    blocks: Vec<BlockPlan>,
    readout: ReadPlan,
    coef: DeviceBuffer<f32>,
    k: Kernels,
    lin: Lin,
    bufs: Bufs,
    cap: usize,
    m: usize,
    pending: Pending,
    stage: Stage,
}

/// The coefficient buffer's builder: each reader's and writer's factors, appended.
struct CoefBuf<'s> {
    spec: &'s WideSpec,
    v: Vec<f32>,
}

impl CoefBuf<'_> {
    fn reader(&mut self, r: ReaderIn<'_>) -> Result<usize, GpuError> {
        let at = self.v.len();
        self.v.extend(Coef::reader(self.spec, r.read)?);
        Ok(at)
    }

    fn writer(&mut self, w: WriterIn<'_>) -> Result<usize, GpuError> {
        let at = self.v.len();
        self.v.extend(Coef::writer(self.spec, w.write, w.keep)?);
        Ok(at)
    }
}

/// A host vector of `n` values on the card, or a named refusal.
fn upload(
    gpu: &Gpu,
    what: &'static str,
    v: &[f32],
    n: usize,
) -> Result<DeviceBuffer<f32>, GpuError> {
    if v.len() != n || v.iter().any(|x| !x.is_finite()) {
        return Err(GpuError::shape(
            WHAT,
            format!("{what}: {} values, want {n} finite ones", v.len()),
        ));
    }
    Ok(DeviceBuffer::from_host(gpu.stream(), v)?)
}

impl Program {
    /// Resolve `blocks` and the readout (`readout_logit`, the final norm) against `w`, load the
    /// kernels and allocate the rows of a pass of up to `cap` tokens. Every resident site and
    /// stack is checked for its shape here, so a pass refuses nothing a load could have. `joins`
    /// are the joined sites `w` holds in several weights ([`Lin`]). Load-time only.
    pub fn load(
        gpu: &Gpu,
        w: &Weights,
        (wide, moe): (WideSpec, MoeSpec),
        blocks: &[BlockIn<'_>],
        readout: ReaderIn<'_>,
        (cap, joins): (usize, Joins),
    ) -> Result<Program, GpuError> {
        wide.check(WHAT)?;
        moe.check(WHAT)?;
        if cap == 0 || blocks.is_empty() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} blocks for passes of {cap} tokens: both above 0",
                    blocks.len()
                ),
            ));
        }
        let d = wide.dim;
        let shape = LegShape {
            cap,
            slots_per_col: N_USED,
            n: moe.latent,
            ff: moe.expert_ff,
        };
        let mut coef = CoefBuf {
            spec: &wide,
            v: Vec::new(),
        };
        let read = |coef: &mut CoefBuf<'_>, what, r: ReaderIn<'_>| -> Result<ReadPlan, GpuError> {
            Ok(ReadPlan {
                at: coef.reader(r)?,
                norm: upload(gpu, what, r.norm, d)?,
            })
        };
        let mut plans = Vec::with_capacity(blocks.len());
        let mut ff_max = 0usize;
        // The card counts of the routed blocks, the activation forms their stacks read, and whether
        // every card stack has a route-GEMM form.
        let (mut card_counts, mut forms, mut gemm_forms) = (Vec::new(), DownForms::NONE, true);
        for blk in blocks {
            let attn_read = read(&mut coef, "attn_norm", blk.attn_reader)?;
            let attn_write = coef.writer(blk.attn_writer)?;
            let ffn = match blk.ffn {
                None => None,
                Some(f) => {
                    let fread = read(&mut coef, "ffn_norm", f.reader)?;
                    let write = coef.writer(f.writer)?;
                    let kind = match f.sites {
                        FfnSites::Dense { w: names, ff } => {
                            dense_site(w, names[0], ff, d)?;
                            dense_site(w, names[1], d, ff)?;
                            ff_max = ff_max.max(ff);
                            KindPlan::Dense {
                                w: names.map(str::to_owned),
                                ff,
                            }
                        }
                        FfnSites::Moe(s) => {
                            let gate = w.f32_tensor(WHAT, s.gate)?;
                            if gate.rows() != N_EXPERT || gate.cols() != d {
                                return Err(GpuError::shape(
                                    WHAT,
                                    format!(
                                        "{}: {} x {}, want {N_EXPERT} x {d}",
                                        s.gate,
                                        gate.rows(),
                                        gate.cols()
                                    ),
                                ));
                            }
                            dense_site(w, s.down_proj, moe.latent, d)?;
                            dense_site(w, s.up_proj, d, moe.latent)?;
                            dense_site(w, s.shared[0], moe.shared_ff, d)?;
                            dense_site(w, s.shared[1], d, moe.shared_ff)?;
                            if s.n_card > N_EXPERT {
                                return Err(GpuError::shape(
                                    WHAT,
                                    format!("{} card experts of {N_EXPERT}", s.n_card),
                                ));
                            }
                            if s.n_card > 0 {
                                let stacks = Relu2Stacks::of_clamped(w, s.experts)?;
                                stacks.check(s.n_card, shape)?;
                                gemm_forms &= stacks.gemm_runs();
                                forms = forms.with(stacks.act());
                                card_counts.push(s.n_card);
                            }
                            ff_max = ff_max.max(moe.shared_ff);
                            KindPlan::Moe(Box::new(MoePlan {
                                shortcut: match s.shortcut {
                                    Some(r) => Some(read(&mut coef, "shortcut_norm", r)?),
                                    None => None,
                                },
                                gate: s.gate.to_owned(),
                                bias: upload(gpu, "router_biases", s.bias, N_EXPERT)?,
                                down_proj: s.down_proj.to_owned(),
                                experts: s.experts.map(str::to_owned),
                                n_card: s.n_card,
                                norm: upload(gpu, "routed_expert_norm", s.norm, moe.latent)?,
                                up_proj: s.up_proj.to_owned(),
                                shared: s.shared.map(str::to_owned),
                            }))
                        }
                    };
                    Some(FfnPlan {
                        read: fread,
                        write,
                        kind,
                    })
                }
            };
            plans.push(BlockPlan {
                attn_read,
                attn_write,
                ffn,
            });
        }
        let readout = read(&mut coef, "final norm", readout)?;
        let stream = gpu.stream();
        let rows = |n: usize| DeviceBuffer::<f32>::zeroed(stream, cap * n);
        let ctx = gpu.context();
        let gemm = if cap >= Relu2Leg::GEMM_ROWS && gemm_forms && !card_counts.is_empty() {
            Some(Relu2Gemm::new(stream, shape, card_counts, forms)?)
        } else {
            None
        };
        // The `_sel` pair runs what the route GEMMs do not.
        let sel_rows = if gemm.is_some() {
            Relu2Leg::GEMM_ROWS - 1
        } else {
            cap
        };
        let bufs = Bufs {
            streams: rows(wide.row_len())?,
            mixer_in: rows(d)?,
            shortcut: rows(d)?,
            mixer_out: rows(d)?,
            ffn_in: rows(d)?,
            upd: rows(d)?,
            extra: rows(d)?,
            hidden: rows(ff_max.max(1))?,
            act: rows(ff_max.max(1))?,
            latent: rows(moe.latent)?,
            latent_sum: rows(moe.latent)?,
            latent_normed: rows(moe.latent)?,
            logits: rows(N_EXPERT)?,
            ids: DeviceBuffer::zeroed(stream, cap * N_USED)?,
            weights: rows(N_USED)?,
            leg: Relu2Bufs::clamped(stream, shape, forms, sel_rows)?,
            gemm,
            readout: rows(d)?,
        };
        Ok(Program {
            coef: DeviceBuffer::from_host(stream, &coef.v)?,
            wide,
            moe,
            blocks: plans,
            readout,
            k: Kernels {
                wide: WideKernels::load(ctx)?,
                join: JoinKernels::load(ctx, stream)?,
                router: RouterKernels::load(ctx)?,
                route: RouteKernels::load(ctx, stream)?,
                leg: Relu2Leg::load(gpu)?,
                clamp: Relu2ClampKernels::load(ctx)?,
            },
            lin: Lin::new(gpu, w, joins, cap)?,
            bufs,
            cap,
            m: 0,
            pending: Pending::Embed,
            stage: Stage::default(),
        })
    }

    /// Blocks the program holds.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Whether block `b` has an `E` sublayer.
    #[must_use]
    pub fn is_moe(&self, b: usize) -> bool {
        self.blocks
            .get(b)
            .and_then(|p| p.ffn.as_ref())
            .is_some_and(|f| matches!(f.kind, KindPlan::Moe(_)))
    }

    /// Device bytes of the pass's rows and the resolved vectors (not the weights).
    #[must_use]
    pub fn bytes(&self) -> usize {
        let b = &self.bufs;
        let rows = [
            &b.streams,
            &b.mixer_in,
            &b.shortcut,
            &b.mixer_out,
            &b.ffn_in,
            &b.upd,
            &b.extra,
            &b.hidden,
            &b.act,
            &b.latent,
            &b.latent_sum,
            &b.latent_normed,
            &b.logits,
            &b.weights,
            &b.readout,
        ];
        rows.iter().map(|r| r.num_bytes()).sum::<usize>()
            + b.ids.num_bytes()
            + self.k.route.bytes()
            + self.k.join.bytes()
            + b.leg.bytes()
            + b.gemm.as_ref().map_or(0, Relu2Gemm::bytes)
            + self.coef.num_bytes()
            + self.lin.bytes()
    }

    /// The boundaries' kernels, which hold the draft's input pack too.
    #[must_use]
    pub fn wide(&self) -> &WideKernels {
        &self.k.wide
    }

    /// The pass's dense projections (a mixer's own sites run through them).
    #[must_use]
    pub fn lin(&self) -> &Lin {
        &self.lin
    }

    /// The taps as the launches so far left them.
    #[must_use]
    pub fn taps(&self) -> Taps<'_> {
        let b = &self.bufs;
        Taps {
            streams: &b.streams,
            mixer_in: &b.mixer_in,
            shortcut: &b.shortcut,
            mixer_out: &b.mixer_out,
            ffn_in: &b.ffn_in,
            logits: &b.logits,
            ids: &b.ids,
            weights: &b.weights,
            latent: &b.latent,
            slots: b.leg.down(),
            latent_sum: &b.latent_sum,
            latent_normed: &b.latent_normed,
            upd: &b.upd,
            extra: &b.extra,
            readout: &b.readout,
        }
    }

    /// Block `b`'s expert ids and weights (`[m][N_USED]` each) after its front and before its card
    /// experts, for a verification side's teacher-forced routes: what it writes here is what the
    /// experts and the join read. Refused for a block without an `E` sublayer and out of order.
    pub fn routes_mut(
        &mut self,
        b: usize,
    ) -> Result<(&mut DeviceBuffer<u32>, &mut DeviceBuffer<f32>), GpuError> {
        if !self.is_moe(b)
            || self.stage.block != Some(b)
            || !self.stage.routed
            || self.stage.experts
        {
            return Err(order(
                b,
                "the routes after an E block's front, before its experts",
            ));
        }
        Ok((&mut self.bufs.ids, &mut self.bufs.weights))
    }

    /// Rows the current pass runs.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.m
    }

    /// Start a pass of `m` tokens (`1..=cap`): the next front is block 0's, which writes the
    /// embedding rows into every stream. Past eight tokens the dense route table is filled (one
    /// launch the first time a count is seen).
    pub fn begin(&mut self, gpu: &Gpu, m: usize) -> Result<(), GpuError> {
        if m == 0 || m > self.cap {
            return Err(GpuError::shape(
                WHAT,
                format!("a pass of {m} tokens on rows of {}", self.cap),
            ));
        }
        self.lin.prepare(gpu, m, gpu.layer_sink(0)?)?;
        self.m = m;
        self.pending = Pending::Embed;
        self.stage = Stage {
            done: true,
            ..Stage::default()
        };
        Ok(())
    }

    /// Enqueue block `b`'s front (module doc): its boundary ([`Program::enqueue_boundary`]), then
    /// the routed branch's inputs ([`Program::enqueue_route`]).
    pub fn enqueue_front(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        embed: Option<&DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        self.enqueue_boundary(gpu, b, embed)?;
        self.enqueue_route(gpu, w, b)
    }

    /// Enqueue the boundary of block `b`'s front: the previous write, the mixer's row and an `E`
    /// block's shortcut row, in one launch. `embed` holds the pass's embedding rows (`[m][dim]`)
    /// for block 0 and is refused for any other. The mixer reads nothing later than this launch.
    pub fn enqueue_boundary(
        &mut self,
        gpu: &Gpu,
        b: usize,
        embed: Option<&DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        let expect = self.stage.block.map_or(0, |p| p + 1);
        if !self.stage.done || b != expect || b >= self.blocks.len() {
            return Err(order(b, "a front after the previous block's last launch"));
        }
        let m = self.m;
        let fault = gpu.layer_sink(b)?;
        let plan = &self.blocks[b];
        let Bufs {
            streams,
            mixer_in,
            shortcut,
            mixer_out,
            upd,
            extra,
            ..
        } = &mut self.bufs;
        let write = match (self.pending, embed) {
            (Pending::Embed, Some(rows)) => Write::Init(rows),
            (Pending::MixerOut { at }, None) => Write::Update {
                upd: mixer_out,
                extra: None,
                at,
            },
            (Pending::Upd { extra: e, at }, None) => Write::Update {
                upd,
                extra: e.then_some(&*extra),
                at,
            },
            _ => {
                return Err(order(
                    b,
                    "the embedding rows at block 0's front and at no other",
                ));
            }
        };
        let moe = match &plan.ffn {
            Some(FfnPlan {
                kind: KindPlan::Moe(p),
                ..
            }) => Some(p.as_ref()),
            _ => None,
        };
        self.k.wide.enqueue(
            gpu.stream(),
            &self.wide,
            (m, &self.coef),
            write,
            streams,
            (plan.attn_read.read(), mixer_in),
            (
                moe.and_then(|p| p.shortcut.as_ref()).map(ReadPlan::read),
                shortcut,
            ),
            fault,
        )?;
        self.stage = Stage {
            block: Some(b),
            front: true,
            routed: moe.is_none(),
            ..Stage::default()
        };
        Ok(())
    }

    /// Enqueue the routed branch's inputs of block `b` after its boundary: for an `E` block the
    /// router on the shortcut row and the latent down-projection, for another nothing. An `E` block
    /// without a shortcut reads the FFN's normed row there, so its routed inputs come after its
    /// back; before it they are refused by name.
    pub fn enqueue_route(&mut self, gpu: &Gpu, w: &Weights, b: usize) -> Result<(), GpuError> {
        if self.stage.block != Some(b) || !self.stage.front {
            return Err(order(b, "the routed inputs after the block's boundary"));
        }
        if self.stage.routed {
            return Ok(());
        }
        let m = self.m;
        let fault = gpu.layer_sink(b)?;
        {
            let p = moe_plan(&self.blocks, b)?;
            if p.shortcut.is_none() && !self.stage.back {
                return Err(order(
                    b,
                    "the routed inputs of a block without a shortcut after its back",
                ));
            }
            let gate = w.f32_tensor(WHAT, &p.gate)?;
            let bias = (&p.bias, self.moe.space);
            let Bufs {
                shortcut,
                ffn_in,
                logits,
                ids,
                weights,
                latent,
                ..
            } = &mut self.bufs;
            let shortcut = if p.shortcut.is_some() {
                &*shortcut
            } else {
                &*ffn_in
            };
            if m <= ROUTE_ROWS {
                self.k.route.enqueue(
                    gpu.stream(),
                    gate,
                    (shortcut, m),
                    bias,
                    self.moe.routed_scale,
                    RouteOut {
                        logits,
                        ids,
                        weights,
                    },
                    fault,
                )?;
            } else {
                self.k.router.enqueue_router_rows(
                    (gpu.stream(), gpu, self.lin.g32()),
                    gate,
                    shortcut,
                    bias,
                    self.moe.routed_scale,
                    m,
                    logits,
                    (ids, weights),
                    fault,
                )?;
            }
            self.lin
                .enqueue(gpu, (w, &p.down_proj), fault, shortcut, m, latent)?;
        }
        self.stage.routed = true;
        Ok(())
    }

    /// Enqueue block `b`'s card experts over the slots whose expert id is below `n_card`
    /// (`N_EXPERT` for an all-card program): four launches. Refused for a block without an `E`
    /// sublayer and out of order.
    pub fn enqueue_card_experts(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        n_card: usize,
    ) -> Result<(), GpuError> {
        self.card_experts(gpu, w, b, None, n_card)
    }

    /// [`Program::enqueue_card_experts`] of a placed load: the slots whose place in the card's
    /// stacks (`sel`, written by the host handoff) is below the block's card count, each read at
    /// that place. Nothing on a block whose experts are all the host tier's. Refused as there,
    /// and for places of other than this program's rows.
    pub fn enqueue_card_experts_at(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        sel: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        if sel.len() < self.m * N_USED {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "block {b}: {} places for {} rows of {N_USED} slots",
                    sel.len(),
                    self.m
                ),
            ));
        }
        let n_card = moe_plan(&self.blocks, b)?.n_card;
        if n_card == 0 {
            if self.stage.block != Some(b) || !self.stage.routed || self.stage.experts {
                return Err(order(b, "the card experts once, after the block's front"));
            }
            return Ok(());
        }
        self.card_experts(gpu, w, b, Some(sel), n_card)
    }

    /// The card leg over block `b`'s slots whose place (`sel`, or the router's ids) is below
    /// `n_card`.
    fn card_experts(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        sel: Option<&DeviceBuffer<u32>>,
        n_card: usize,
    ) -> Result<(), GpuError> {
        if self.stage.block != Some(b) || !self.stage.routed || self.stage.experts {
            return Err(order(b, "the card experts once, after the block's front"));
        }
        let p = moe_plan(&self.blocks, b)?;
        if n_card > p.n_card {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "block {b}: card experts below {n_card}; its stacks hold {}",
                    p.n_card
                ),
            ));
        }
        let stacks = Relu2Stacks::of_clamped(w, [&p.experts[0], &p.experts[1]])?;
        let ids = sel.unwrap_or(&self.bufs.ids);
        let run = Relu2Run {
            layer: b,
            stacks: &stacks,
            normed: &self.bufs.latent,
            m: self.m,
            sel: ids,
            n_card,
        };
        match self.bufs.gemm.as_mut() {
            Some(gemm) if self.m >= Relu2Leg::GEMM_ROWS => self.k.leg.enqueue_clamped_gemm(
                (gpu, self.lin.g32(), self.lin.gemm()),
                (&mut self.bufs.leg, gemm),
                &run,
                self.moe.clamp_scale,
            )?,
            _ => self.k.leg.enqueue_clamped(
                gpu,
                &mut self.bufs.leg,
                &run,
                self.moe.clamp_scale,
                None,
            )?,
        }
        self.stage.experts = true;
        Ok(())
    }

    /// Enqueue block `b`'s mixer over the mixer rows its front read.
    pub fn enqueue_mixer(
        &mut self,
        gpu: &Gpu,
        b: usize,
        mixer: &mut dyn Mixer,
    ) -> Result<(), GpuError> {
        self.enqueue_mixer_on((gpu, gpu.stream()), b, mixer)
    }

    /// [`Program::enqueue_mixer`] on `stream`. The mixer and an `E` block's back read the
    /// boundary's rows and each other's, and share no row with the router, the latent
    /// down-projection and the card's experts: a branch forked after [`Program::enqueue_boundary`]
    /// may carry both beside those, joined before [`Program::enqueue_join_hosted`] or
    /// [`Program::enqueue_join`] and before the next block's boundary.
    pub fn enqueue_mixer_on(
        &mut self,
        (gpu, stream): (&Gpu, &CudaStream),
        b: usize,
        mixer: &mut dyn Mixer,
    ) -> Result<(), GpuError> {
        if self.stage.block != Some(b) || !self.stage.front || self.stage.mixer {
            return Err(order(b, "the mixer once, after the block's front"));
        }
        let cx = MixCx {
            gpu,
            stream,
            lin: &self.lin,
            block: b,
            m: self.m,
        };
        mixer.enqueue(&cx, &self.bufs.mixer_in, &mut self.bufs.mixer_out)?;
        self.stage.mixer = true;
        if self.blocks[b].ffn.is_none() {
            self.pending = Pending::MixerOut {
                at: self.blocks[b].attn_write,
            };
            self.stage.back = true;
            self.stage.done = true;
        }
        Ok(())
    }

    /// Enqueue block `b`'s back (module doc): the boundary that writes the mixer output and reads
    /// the FFN row, then the shared expert or the dense FFN (three launches).
    pub fn enqueue_back(&mut self, gpu: &Gpu, w: &Weights, b: usize) -> Result<(), GpuError> {
        self.enqueue_back_on((gpu, gpu.stream()), w, b)
    }

    /// [`Program::enqueue_back`] on `stream`, the one its block's mixer ran on
    /// ([`Program::enqueue_mixer_on`]).
    pub fn enqueue_back_on(
        &mut self,
        (gpu, stream): (&Gpu, &CudaStream),
        w: &Weights,
        b: usize,
    ) -> Result<(), GpuError> {
        if self.stage.block != Some(b) || !self.stage.mixer || self.stage.back {
            return Err(order(b, "the back once, after the block's mixer"));
        }
        let m = self.m;
        let fault = gpu.layer_sink(b)?;
        let plan = &self.blocks[b];
        let Some(ffn) = &plan.ffn else {
            return Err(order(b, "a back of a block with an FFN sublayer"));
        };
        let Bufs {
            streams,
            mixer_out,
            ffn_in,
            shortcut,
            upd,
            extra,
            hidden,
            act,
            ..
        } = &mut self.bufs;
        self.k.wide.enqueue(
            stream,
            &self.wide,
            (m, &self.coef),
            Write::Update {
                upd: mixer_out,
                extra: None,
                at: plan.attn_write,
            },
            streams,
            (ffn.read.read(), ffn_in),
            (None, shortcut),
            fault,
        )?;
        let (names, ff, out) = match &ffn.kind {
            KindPlan::Dense { w: names, ff } => (names, *ff, upd),
            KindPlan::Moe(p) => (&p.shared, self.moe.shared_ff, extra),
        };
        self.lin
            .enqueue_on((gpu, stream), (w, &names[0]), fault, ffn_in, m, hidden)?;
        self.k
            .clamp
            .enqueue_rows(stream, hidden, m * ff, self.moe.clamp_scale, fault, act)?;
        self.lin
            .enqueue_on((gpu, stream), (w, &names[1]), fault, act, m, out)?;
        self.stage.back = true;
        if let KindPlan::Dense { .. } = ffn.kind {
            self.pending = Pending::Upd {
                extra: false,
                at: ffn.write,
            };
            self.stage.done = true;
        }
        Ok(())
    }

    /// Enqueue block `b`'s join (module doc): the slots' sum and routed norm over the card's rows
    /// and, where a slot's expert id is `n_card` or above, `host`'s rows (slot-major
    /// `[m · N_USED][latent]`; `None` when every expert is on the card, `n_card` = `N_EXPERT`), then
    /// the latent up-projection. Two launches.
    pub fn enqueue_join(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        host: Option<&DeviceBuffer<f32>>,
        n_card: usize,
    ) -> Result<(), GpuError> {
        let all_card = n_card >= N_EXPERT;
        if self.stage.block != Some(b)
            || !self.stage.back
            || self.stage.done
            || !self.stage.routed
            || (n_card > 0 && !self.stage.experts)
        {
            return Err(order(
                b,
                "the join once, after the block's route, its back and its card experts",
            ));
        }
        if host.is_none() && !all_card {
            return Err(GpuError::shape(
                WHAT,
                format!("block {b}: a join with {n_card} card experts and no host rows"),
            ));
        }
        let m = self.m;
        let fault = gpu.layer_sink(b)?;
        let p = moe_plan(&self.blocks, b)?;
        let at = self.blocks[b]
            .ffn
            .as_ref()
            .map(|f| f.write)
            .ok_or_else(|| order(b, "a join of an E block"))?;
        let (sel, weights) = (&self.bufs.ids, &self.bufs.weights);
        let card = self.bufs.leg.down();
        let j = Join {
            card,
            host,
            sel,
            weights,
            gain: &p.norm,
            n_card,
            latent: self.moe.latent,
            m,
            eps: self.moe.eps,
        };
        let (sum, normed) = (&mut self.bufs.latent_sum, &mut self.bufs.latent_normed);
        self.k.join.enqueue(gpu.stream(), &j, sum, normed, fault)?;
        self.lin.enqueue(
            gpu,
            (w, &p.up_proj),
            fault,
            &self.bufs.latent_normed,
            m,
            &mut self.bufs.upd,
        )?;
        self.pending = Pending::Upd { extra: true, at };
        self.stage.done = true;
        Ok(())
    }

    /// Enqueue block `b`'s join of a placed load: the card slots at their places (`sel`, below
    /// the block's card count) and the host tier's weighted sum of the rest (`hsum`, `[m][latent]`)
    /// summed and normed ([`JoinKernels::enqueue_hosted`]), then the latent up-projection. Two
    /// launches. Refused out of order, as [`Program::enqueue_join`] is.
    pub fn enqueue_join_hosted(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        (sel, hsum): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
    ) -> Result<(), GpuError> {
        let p = moe_plan(&self.blocks, b)?;
        let n_card = p.n_card;
        if self.stage.block != Some(b)
            || !self.stage.back
            || self.stage.done
            || !self.stage.routed
            || (n_card > 0 && !self.stage.experts)
        {
            return Err(order(
                b,
                "the join once, after the block's route, its back and its card experts",
            ));
        }
        let m = self.m;
        let fault = gpu.layer_sink(b)?;
        let at = self.blocks[b]
            .ffn
            .as_ref()
            .map(|f| f.write)
            .ok_or_else(|| order(b, "a join of an E block"))?;
        let weights = &self.bufs.weights;
        let j = JoinHosted {
            card: self.bufs.leg.down(),
            hsum,
            sel,
            weights,
            gain: &p.norm,
            n_card,
            latent: self.moe.latent,
            m,
            eps: self.moe.eps,
        };
        let (sum, normed) = (&mut self.bufs.latent_sum, &mut self.bufs.latent_normed);
        self.k
            .join
            .enqueue_hosted(gpu.stream(), &j, sum, normed, fault)?;
        self.lin.enqueue(
            gpu,
            (w, &p.up_proj),
            fault,
            &self.bufs.latent_normed,
            m,
            &mut self.bufs.upd,
        )?;
        self.pending = Pending::Upd { extra: true, at };
        self.stage.done = true;
        Ok(())
    }

    /// The routing of the block whose front ran last over the pass's `m` rows, `[m][N_USED]` ids
    /// and weights: what the card leg, the join and the host handoff read.
    #[must_use]
    pub fn route(&self) -> (&DeviceBuffer<u32>, &DeviceBuffer<f32>) {
        (&self.bufs.ids, &self.bufs.weights)
    }

    /// The latent rows the front's down-projection wrote, `[m][latent]`: the host tier's input.
    #[must_use]
    pub fn latent_rows(&self) -> &DeviceBuffer<f32> {
        &self.bufs.latent
    }

    /// The latent's width.
    #[must_use]
    pub fn latent(&self) -> usize {
        self.moe.latent
    }

    /// Block `b`'s card experts (0 on a block without an `E` sublayer).
    #[must_use]
    pub fn n_card(&self, b: usize) -> usize {
        moe_plan(&self.blocks, b).map_or(0, |p| p.n_card)
    }

    /// Enqueue block `b` whole with every expert on the card: front, card experts, mixer, back,
    /// join.
    pub fn enqueue_block(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        embed: Option<&DeviceBuffer<f32>>,
        mixer: &mut dyn Mixer,
    ) -> Result<(), GpuError> {
        self.enqueue_boundary(gpu, b, embed)?;
        let moe = self.is_moe(b);
        // The routed branch runs ahead of the mixer where a shortcut feeds it, else after the back.
        let ahead = moe && moe_plan(&self.blocks, b)?.shortcut.is_some();
        if ahead {
            self.enqueue_route(gpu, w, b)?;
            self.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
        }
        self.enqueue_mixer(gpu, b, mixer)?;
        if self.blocks[b].ffn.is_some() {
            self.enqueue_back(gpu, w, b)?;
        }
        if moe && !ahead {
            self.enqueue_route(gpu, w, b)?;
            self.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
        }
        if moe {
            self.enqueue_join(gpu, w, b, None, N_EXPERT)?;
        }
        Ok(())
    }

    /// [`Program::enqueue_block`] with the mixer and the back on `branch`, beside the router, the
    /// latent down-projection and the card's experts, joined before the slots' sum
    /// ([`Program::enqueue_mixer_on`] says why the two share no row). A block whose routed branch no
    /// shortcut feeds waits for its own back, so it runs on the card's stream alone, as does one
    /// without an `E` sublayer. At most [`crate::lin::GEMV_COLS`] rows, the most a second stream's sites take.
    pub fn enqueue_block_beside(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        b: usize,
        embed: Option<&DeviceBuffer<f32>>,
        mixer: &mut dyn Mixer,
        branch: &mut Branch,
    ) -> Result<(), GpuError> {
        if !self.is_moe(b) || moe_plan(&self.blocks, b)?.shortcut.is_none() {
            return self.enqueue_block(gpu, w, b, embed, mixer);
        }
        self.enqueue_boundary(gpu, b, embed)?;
        let fork = branch.fork()?;
        self.enqueue_route(gpu, w, b)?;
        self.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
        let side = (gpu, fork.stream());
        self.enqueue_mixer_on(side, b, mixer)?;
        self.enqueue_back_on(side, w, b)?;
        fork.join()?;
        self.enqueue_join(gpu, w, b, None, N_EXPERT)
    }

    /// Enqueue the readout after the last block: its pending write fused with the readout read
    /// and the final norm into the readout rows (`[m][dim]`, [`Taps::readout`]). One launch.
    pub fn enqueue_readout(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let last = self.blocks.len() - 1;
        if self.stage.block != Some(last) || !self.stage.done {
            return Err(order(
                last,
                "the readout after the last block's last launch",
            ));
        }
        let Bufs {
            streams,
            mixer_out,
            upd,
            extra,
            readout,
            shortcut,
            ..
        } = &mut self.bufs;
        let write = match self.pending {
            Pending::MixerOut { at } => Write::Update {
                upd: mixer_out,
                extra: None,
                at,
            },
            Pending::Upd { extra: e, at } => Write::Update {
                upd,
                extra: e.then_some(&*extra),
                at,
            },
            Pending::Embed => return Err(order(last, "a pass with a block")),
        };
        self.k.wide.enqueue(
            gpu.stream(),
            &self.wide,
            (self.m, &self.coef),
            write,
            streams,
            (self.readout.read(), readout),
            (None, shortcut),
            gpu.layer_sink(last)?,
        )?;
        self.stage.block = None;
        self.stage.done = false;
        Ok(())
    }
}

/// A launch out of the pass's order, named.
fn order(b: usize, want: &'static str) -> GpuError {
    GpuError::shape(WHAT, format!("block {b}: the pass's order wants {want}"))
}

/// The resident weight `name` is a dense site of `rows` rows of `k` values (the width read off the
/// resident forms that carry it; another form's width is its site's to refuse at the launch).
fn dense_site(w: &Weights, name: &str, rows: usize, k: usize) -> Result<(), GpuError> {
    let r = w.resident(WHAT, name)?;
    let width = match r {
        DevWeight::F32 { k, .. }
        | DevWeight::Bf16 { k, .. }
        | DevWeight::Mxfp8 { k, .. }
        | DevWeight::Mxfp6 { k, .. }
        | DevWeight::Fp8B128 { k, .. }
        | DevWeight::Q8_0 { k, .. }
        | DevWeight::KQuant { k, .. } => Some(*k),
        _ => None,
    };
    if r.rows() != rows || width.is_some_and(|w| w != k) {
        return Err(GpuError::shape(
            WHAT,
            format!("{name}: {} rows of {width:?}, want {rows} x {k}", r.rows()),
        ));
    }
    Ok(())
}

/// Block `b`'s `E` sublayer plan, or a named refusal.
fn moe_plan(blocks: &[BlockPlan], b: usize) -> Result<&MoePlan, GpuError> {
    match blocks.get(b).and_then(|p| p.ffn.as_ref()) {
        Some(FfnPlan {
            kind: KindPlan::Moe(p),
            ..
        }) => Ok(p),
        _ => Err(order(b, "an E block")),
    }
}
