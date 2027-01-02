//! The Raon-1 `ChainBody` over one sequence on one card: the file's keys read
//! once through [`Hparams`], each layer's sites, router and stores resolved
//! once at load, the step's buffers allocated once, and the token and
//! position refreshed before every enqueue or replay.
//!
//! A step (llama.cpp `src/models/raon1.cpp`): the embedding row repeated into
//! the [`STREAMS`] residual streams; every layer then runs its two
//! sub-layers through Raon_mHC ([`super::mhc`]): the route of the streams,
//! their fold into the sub-layer's input, the sub-layer, the post mix of the
//! streams and its output. The attention sub-layer is an RDA layer
//! ([`super::rda`]) or a latent one ([`super::mla`]), each applying its own
//! `attn_norm`; the feed-forward one is `ffn_norm` then the dense or routed
//! SiTU block ([`crate::arch::routed_ffn`]). The head reads the streams' mean.
//!
//! A pass of `m` rows ([`Run::Rows`]: a verify's or a prompt chunk's,
//! [`super::rows`]) is the same walk over the rows the staging holds: the
//! embedding of their ids, the mHC kernels, norms and SiTU over every row,
//! the RDA and latent layers' row forms and the feed-forward block's
//! ([`ffn::ffn_rows`]), each row the one-row step's bits. A walk of one row
//! runs the step's own launches.

use super::mhc::{self, HC_OUT, MhcKernels, STREAMS, SiteVecs};
use super::mla;
use super::rda::{self, RdaSites, RowKernels, RowsKit};
use super::rows::{RowState, RowViews};
use super::state::{self, PASS_ROWS, Pass};
use super::wide::{self, WIDE_ROWS, Wide, WideDims};
use crate::arch::gated_mla::{self, MlaBufs, MlaSites};
use crate::arch::hybrid::{Acts, DecodeInput, GqaCx, Site};
use crate::arch::routed_ffn::{
    self as ffn, Ffn, FfnKernels, FfnRows, FfnScratch, Glu, Routed, RoutedShape,
};
use crate::checkpoint::{Checkpoints, Marked};
use crate::elem::EmbedRowsArgs;
use crate::flash_gqa::FlashGqaKernels;
use crate::gemm::Gemm32Kernels;
use crate::head::Head;
use crate::kquant::Act;
use crate::latent_gated::{self, MlaDims, MlaKernels};
use crate::linear::mixer_kda::{KdaBufs, KdaDims};
use crate::linear::{HEAD, LinearKernels};
use crate::model::{ChainBody, GpuModel, NoHost, Slots, block_count};
use crate::recur::RecStore;
use crate::site::{self, KGemvKernels, SiteTy};
use crate::tensor::{Window, WindowMut};
use crate::weights::{DevWeight, Weights};
use crate::{DeviceTensor, Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::Arch;
use model::arch::models::KdaGate;
use model::arch::noaux::Experts;
use model::arch::raon1::hparams::{Hparams, Kind};
use model::arch::raon1::names::{self, Sub};
use model::placement::CardFormat;
use model::placement::kernels;
use runtime::seqstate::{Kept, Take};
use std::ops::Range;

const WHAT: &str = "raon1::Body::load";
const STEP: &str = "raon1::Body::enqueue_chain";

/// The spacing of a prompt call's inner checkpoints: none. A call takes a checkpoint at its start
/// and at its end ([`Checkpoints::marks`]), so the sequence holds the two newest points
/// ([`Price::budget`](runtime::seqstate::Price::budget) of a ledger with no spacing: two slots,
/// whatever the context), and a call is one walk of its ids, which a block draft's tapped window
/// is read over. A request that extends the last call's prompt returns to its end.
pub const CHECKPOINT_EVERY: u32 = 0;

/// The types a dense or shared-expert projection may have.
const FFN_TYPES: &[SiteTy] = &[
    SiteTy::Q4K,
    SiteTy::Q5K,
    SiteTy::Q6K,
    SiteTy::Q8_0,
    SiteTy::Q5_0,
];

/// A layer's attention sub-layer and its store.
enum Mixer {
    /// The recurrent state's lanes, their stamps and the conv ring
    /// ([`state::rda_store`]).
    Rda {
        sites: Box<RdaSites>,
        store: Box<RecStore>,
    },
    /// The latent cache, `[ctx][row]` f16.
    Mla {
        sites: Box<MlaSites>,
        cache: DeviceTensor<u16>,
    },
}

/// One layer: its attention sub-layer, its feed-forward block and the names
/// of its two hyper-connection sites' vectors (`fn`, `scale`, `base`).
struct Layer {
    mixer: Mixer,
    ffn: Ffn,
    hc: [[String; 3]; 2],
}

impl Layer {
    /// The attention sub-layer's sites.
    fn mixer_sites(&self) -> Vec<&Site> {
        match &self.mixer {
            Mixer::Rda { sites, .. } => sites.sites().to_vec(),
            Mixer::Mla { sites, .. } => sites.sites().to_vec(),
        }
    }

    fn sites(&self) -> Vec<&Site> {
        let mut out = self.mixer_sites();
        match &self.ffn {
            Ffn::Dense(g) => out.extend(g.sites()),
            Ffn::Routed(r) => out.extend(r.sites()),
        }
        out
    }

    fn store_bytes(&self) -> usize {
        match &self.mixer {
            Mixer::Rda { store, .. } => store.bytes(),
            Mixer::Mla { cache, .. } => cache.buf().num_bytes(),
        }
    }

    /// `Ok` when the wide arm runs layer `l`: neither its mixer's projections
    /// nor its feed-forward block of resident weights `w` meet a refusal the wide
    /// arm raises ([`Body::wide_ok`]).
    fn wide_runs(&self, l: usize, w: &Weights, d: &WideDims) -> Result<(), GpuError> {
        let mixer = match &self.mixer {
            Mixer::Rda { sites, .. } => wide::rda_runs(sites),
            Mixer::Mla { sites, .. } => mla::wide_runs(sites),
        };
        mixer.map_err(|refusal| GpuError::shape(WHAT, format!("layer {l}'s mixer: {refusal}")))?;
        wide::ffn_runs(l, &self.ffn, w, d)
    }
}

/// The first refusal the wide arm raises over `layers` in file order, or `None`
/// when it runs every one ([`Body::wide_ok`]).
fn wide_refusal(layers: &[Layer], w: &Weights, d: &WideDims) -> Option<String> {
    layers
        .iter()
        .enumerate()
        .find_map(|(l, layer)| layer.wide_runs(l, w, d).err())
        .map(|refusal| refusal.to_string())
}

/// The kernels the step launches beyond the `Gpu`'s own.
struct Kernels {
    kgemv: KGemvKernels,
    g32: Gemm32Kernels,
    flash: FlashGqaKernels,
    linear: LinearKernels,
    rows: RowKernels,
    hc: MhcKernels,
    ffn: FfnKernels,
    mla: MlaKernels,
}

impl Kernels {
    fn load(gpu: &Gpu, mla: &MlaDims) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            kgemv: KGemvKernels::load(gpu)?,
            g32: Gemm32Kernels::load(ctx)?,
            flash: FlashGqaKernels::load(ctx)?,
            linear: LinearKernels::load(ctx)?,
            rows: RowKernels::load(ctx)?,
            hc: MhcKernels::load(ctx)?,
            ffn: FfnKernels::load(gpu)?,
            mla: MlaKernels::load(gpu, mla, WIDE_ROWS)?,
        })
    }
}

/// The RDA and latent layers' widths `hp` names, or a named refusal of a
/// shape the card does not run: the softplus decay, a latent row of another
/// width.
fn dims(hp: &Hparams) -> Result<(KdaDims, MlaDims), GpuError> {
    let KdaGate::Sigmoid { lower_bound } = hp.gate else {
        return Err(GpuError::shape(
            WHAT,
            "the RDA layers' decay is the softplus form; the card runs the bounded sigmoid \
             (kda.gate_lower_bound)",
        ));
    };
    let n = hp.n_embd;
    let kda = rda::dims(n, hp.n_head, hp.rms_eps, lower_bound);
    kda.rule.check(WHAT)?;
    let mla = MlaDims {
        embd: n,
        heads: hp.n_head,
        q_lora: hp.mla.q_lora,
        nope: hp.mla.nope(),
        extra: hp.mla.pe,
        v_head: hp.mla.head_v,
        rms_eps: hp.rms_eps,
        latent_eps: hp.latent_eps,
    };
    if mla.row() != hp.mla.row() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "the latent row is {} values in the file; the card's latent layer caches {}",
                hp.mla.row(),
                mla.row()
            ),
        ));
    }
    Ok((kda, mla))
}

/// The widths a wide unit is cut for, or a named refusal of a shape the
/// wide arm's forms do not cover: the two mixers' output projections read
/// one width, the routed block's slots a card sum of the router's pick count.
fn wide_dims(hp: &Hparams, kda: &KdaDims, mla: &MlaDims) -> Result<WideDims, GpuError> {
    let attn = kda.shape.n_v * HEAD;
    if attn != mla.heads * mla.v_head {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "the RDA layers' output projection reads {attn} values, the latent layers' {}: the wide arm holds one form of its input",
                mla.heads * mla.v_head
            ),
        ));
    }
    let e = hp.experts;
    Ok(WideDims {
        embd: hp.n_embd,
        attn,
        q_lora: hp.mla.q_lora,
        heads: mla.heads,
        nope: mla.nope,
        dense_ff: hp.dense_ff,
        shared_ff: e.shared_ff(),
        expert_ff: e.ff,
        ff_rows: wide_ff_rows(hp.dense_ff, &e),
    })
}

/// The width of the widest block the dense forms' buffers hold rows of: the dense
/// layers' and the shared experts' (`n_shared` experts of `ff` run as one block
/// of `ff · n_shared` values).
fn dense_block_ff(dense_ff: usize, e: &Experts) -> usize {
    dense_ff.max(e.shared_ff())
}

/// The gate and up rows' width of a wide unit's feed-forward buffers: the widest
/// dense-form block, or the routed slots' (`N_USED` experts of `ff`).
fn wide_ff_rows(dense_ff: usize, e: &Experts) -> usize {
    dense_block_ff(dense_ff, e).max(ffn::sigmoid_128_6::N_USED * e.ff)
}

/// A walk's buffers, `rows` rows of each width, token-major: the step's
/// one row, or a pass's [`PASS_ROWS`].
pub(super) struct Scratch {
    /// The streams the layer reads and the ones it writes, `STREAMS · n` a
    /// row.
    x: DeviceBuffer<f32>,
    x2: DeviceBuffer<f32>,
    /// The sub-layer's route ([`HC_OUT`] values a row) and its partial sums
    /// ([`mhc::parts_len`] a row).
    hc: DeviceBuffer<f32>,
    part: DeviceBuffer<f32>,
    /// The fold, its norm and the sub-layer's output, `n` a row each.
    u: DeviceBuffer<f32>,
    un: DeviceBuffer<f32>,
    br: DeviceBuffer<f32>,
    /// The RDA mixer's: qkv, fa, ga, beta_raw, write_raw, f, z, conv, beta,
    /// decay, o, gated.
    kda: [DeviceBuffer<f32>; 12],
    /// The latent layer's: qa, qr, kv, gate, q, qabs, att, av, gated,
    /// part_v, part_ms.
    mla: [DeviceBuffer<f32>; 11],
}

/// The f32 lengths of a [`Scratch`]'s buffers, in its fields' order: the
/// streams, the route and the sub-layer's rows, the RDA mixer's twelve, the
/// latent layer's eleven. Each buffer holds at least one value.
type ScratchLens = ([usize; 7], [usize; 12], [usize; 11]);

impl Scratch {
    /// The lengths of a walk's buffers of `rows` rows over a latent cache of
    /// `ctx` rows: the one formula [`Scratch::new`] allocates and
    /// [`Body::pass_reserve`] counts. Refused by name when the streams are
    /// not whole route pieces ([`mhc::parts_len`]).
    fn lens(
        hp: &Hparams,
        (d, m): (&KdaDims, &MlaDims),
        ctx: usize,
        rows: usize,
    ) -> Result<ScratchLens, GpuError> {
        let z = |n: usize| (rows * n).max(1);
        let n = hp.n_embd;
        let parts = mhc::parts_len(n).ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!(
                    "n_embd {n}: the route takes the streams' {} values in {}-value pieces",
                    STREAMS * n,
                    mhc::HC_PIECE
                ),
            )
        })?;
        let lin = d.shape;
        let (channels, v, n_v) = (lin.channels(), lin.n_v * HEAD, lin.n_v);
        // The latent attention takes at most [`mla::ATTN_CHUNK`] rows a launch:
        // a wider unit runs it in chunks that share one set of partials.
        let (part_v, part_ms) = latent_gated::partials_lens_rows(m, ctx, rows.min(mla::ATTN_CHUNK));
        let (heads, row) = (m.heads, m.row());
        Ok((
            [
                z(STREAMS * n),
                z(STREAMS * n),
                z(HC_OUT),
                z(parts),
                z(n),
                z(n),
                z(n),
            ],
            [
                z(channels),
                z(hp.decay_rank),
                z(hp.decay_rank),
                z(n_v),
                z(n_v),
                z(v),
                z(v),
                z(channels),
                z(n_v),
                z(v),
                z(v),
                z(v),
            ],
            [
                z(m.q_lora),
                z(m.q_lora),
                z(row),
                z(heads * m.v_head),
                z(heads * m.head_k()),
                z(heads * row),
                z(heads * hp.mla.kv_lora),
                z(heads * m.v_head),
                z(heads * m.v_head),
                part_v.max(1),
                part_ms.max(1),
            ],
        ))
    }

    /// Card bytes of the buffers [`Scratch::lens`] names, before any load.
    fn bytes_of(lens: &ScratchLens) -> usize {
        let (a, b, c) = lens;
        let values: usize = a.iter().chain(b).chain(c).sum();
        values * std::mem::size_of::<f32>()
    }

    fn new(
        stream: &CudaStream,
        hp: &Hparams,
        dims: (&KdaDims, &MlaDims),
        ctx: usize,
        rows: usize,
    ) -> Result<Scratch, GpuError> {
        fn zeroed<const N: usize>(
            stream: &CudaStream,
            lens: [usize; N],
        ) -> Result<[DeviceBuffer<f32>; N], GpuError> {
            let mut out = Vec::with_capacity(N);
            for n in lens {
                out.push(DeviceBuffer::<f32>::zeroed(stream, n)?);
            }
            Ok(out
                .try_into()
                .unwrap_or_else(|_| unreachable!("{N} buffers made of {N} lengths")))
        }
        let (streams, kda, mla) = Scratch::lens(hp, dims, ctx, rows)?;
        let [x, x2, hc, part, u, un, br] = zeroed(stream, streams)?;
        Ok(Scratch {
            x,
            x2,
            hc,
            part,
            u,
            un,
            br,
            kda: zeroed(stream, kda)?,
            mla: zeroed(stream, mla)?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        [
            &self.x, &self.x2, &self.hc, &self.part, &self.u, &self.un, &self.br,
        ]
        .into_iter()
        .chain(self.kda.iter())
        .chain(self.mla.iter())
        .map(DeviceBuffer::num_bytes)
        .sum()
    }
}

/// The step's input, rewritten by every refresh: the token once a stream
/// (the embedding writes the streams in one launch), the position, and the
/// embedding's per-row position and live key count, row 0's the step's.
struct StepIn {
    ids: DeviceBuffer<u32>,
    pos0: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    n_keys: DeviceBuffer<u32>,
}

impl StepIn {
    fn new(stream: &CudaStream) -> Result<StepIn, GpuError> {
        let u = |n: usize| DeviceBuffer::<u32>::zeroed(stream, n);
        Ok(StepIn {
            ids: u(STREAMS)?,
            pos0: u(1)?,
            pos: u(STREAMS)?,
            n_keys: u(STREAMS)?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.ids, &self.pos0, &self.pos, &self.n_keys]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum()
    }
}

/// What a walk runs: the step's one row from its refreshed input, or `m`
/// rows of the staged pass from staging row `at`
/// ([`RowState`](super::rows::RowState)), their RDA states as `pass` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Run {
    Step,
    Rows { at: usize, m: usize, pass: Pass },
}

/// Where a walk's rows go past the last layer.
pub(super) enum Tail<'h> {
    /// Every row's mean of the streams into `head`, a head of the walk's
    /// rows, then the head.
    Head(&'h mut Head),
    /// The last row's mean into `head`, a head of one row, then the head: a
    /// prompt call's last chunk.
    Last(&'h mut Head),
    /// No head: a prompt chunk before the call's last.
    Open,
}

/// A walk's feed-forward buffers: the step's, or a pass's rows'.
enum FfnBufs<'a> {
    Step(&'a mut FfnScratch),
    Rows(&'a mut FfnRows),
}

/// The Raon-1 chain over one sequence on one card.
pub struct Body {
    hp: Hparams,
    kda: KdaDims,
    mla: MlaDims,
    act: Act,
    layers: Vec<Layer>,
    k: Kernels,
    acts: Acts,
    /// The step's one row.
    s: Scratch,
    step_in: StepIn,
    ffn_s: FfnScratch,
    /// A pass's rows, and the stage a row-major site's columns land in
    /// before their copy into token-major rows ([`RowsKit`]).
    pass: Scratch,
    ffn_rows: FfnRows,
    stage: DeviceBuffer<f32>,
    /// A wide unit's rows, forms and kernels ([`super::wide`]).
    pub(super) wide: Wide,
    /// What keeps the wide arm off this file's prompts, found at load, or `None`
    /// when it runs every layer ([`Body::wide_ok`]).
    wide_off: Option<String>,
    /// The passes' staging, the lane word, the taps and the position the
    /// stores stand at.
    pub(super) rows: RowState,
    /// The token once a stream, rewritten by every refresh.
    ids: [u32; STREAMS],
    ctx: usize,
    /// The RDA layers' committed lane of state and conv ring on the host at chosen positions
    /// ([`copied`]): what a cut goes back to. The latent layers' caches are rows by position and
    /// are no store of a checkpoint.
    ckpt: Checkpoints,
    ckpt_lens: Vec<usize>,
}

impl GpuModel<Body> {
    /// The whole model of `file` resident on `gpu`, plus the output head:
    /// every tensor in its kernels' device format (the F16 ones widened to
    /// f32), the latent layers' caches of `ctx` rows, the RDA layers' stores
    /// of one lane and the walks' buffers. The model takes the file and
    /// closes it once the weights are resident. A verify of drafted rows
    /// takes [`GpuModel::open_verifying`]'s load.
    pub fn open(gpu: Gpu, file: Split, ctx: usize) -> Result<GpuModel<Body>, GpuError> {
        GpuModel::open_lanes(gpu, file, ctx, 1)
    }

    /// [`GpuModel::open`] with [`PASS_ROWS`] lanes an RDA store, so a
    /// verify of up to that many rows keeps any `1..=m` of them
    /// ([`super::state`]); the steps and prompt calls are the plain load's,
    /// bit for bit.
    pub fn open_verifying(gpu: Gpu, file: Split, ctx: usize) -> Result<GpuModel<Body>, GpuError> {
        GpuModel::open_lanes(gpu, file, ctx, PASS_ROWS)
    }

    fn open_lanes(
        gpu: Gpu,
        file: Split,
        ctx: usize,
        lanes: usize,
    ) -> Result<GpuModel<Body>, GpuError> {
        let n_layers = block_count(&file, "raon1 GpuModel::open")?;
        GpuModel::load_blocks(
            gpu,
            &file,
            ctx,
            0..n_layers,
            true,
            |stream, w| {
                let hp = Hparams::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
                for l in (0..hp.n_layer).filter(|&l| hp.kind(l) == Kind::Rda) {
                    rda::derive(stream, w, l)?;
                }
                for l in (0..hp.n_layer).filter(|&l| !hp.dense(l)) {
                    down_words(stream, &file, w, &names::ffn_down_exps(l))?;
                }
                Ok(hp)
            },
            |gpu, w, hp| Body::load(gpu, &file, w, (hp, ctx), lanes),
        )
    }
}

/// The routed down stack `name` in the layout the card leg reads it in
/// ([`LegStacks::of_resident`](crate::card_leg::LegStacks::of_resident)): a
/// type whose down entry reads the file's blocks as words, and which
/// [`Weights::load`] laid out otherwise (Q8_0's planes), is uploaded again
/// as words. Load-time only.
fn down_words(
    stream: &CudaStream,
    file: &Split,
    w: &mut Weights,
    name: &str,
) -> Result<(), GpuError> {
    let (_, t) = file
        .find(name)
        .ok_or_else(|| GpuError::tensor(WHAT, name, "a routed down stack of the file"))?;
    if kernels::card_down_runs(t.ty) && CardFormat::of(t.ty) != Some(CardFormat::KQuant) {
        w.relayout(stream, file, name, CardFormat::KQuant)?;
    }
    Ok(())
}

/// The site of `name` at `(rows, k)`, its type read from the file among
/// `allowed` and held to the resident weight.
fn typed(
    file: &Split,
    w: &Weights,
    name: String,
    (rows, k): (usize, usize),
    allowed: &[SiteTy],
) -> Result<Site, GpuError> {
    let ty = site::file_site(file, WHAT, &name, (rows, k), allowed)?;
    site::site(w, WHAT, &name, (rows, k), ty)?;
    Ok(Site::new(name, ty, k))
}

/// The resident f32 vector or matrix `name`, held to `len` values.
fn exact(w: &Weights, name: String, len: usize) -> Result<String, GpuError> {
    let got = w.f32_buf(WHAT, &name)?.len();
    if got != len {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} holds {got} values; the step reads {len}"),
        ));
    }
    Ok(name)
}

impl Body {
    /// Card bytes of the walk buffers of the rows pass ([`PASS_ROWS`] rows, the
    /// latent layers' attention partials among them) and of a wide unit
    /// ([`WIDE_ROWS`] rows, its forms and feed-forward rows), which every load of
    /// the file `hp` describes makes beside a plan's terms: what its plan
    /// keeps out of the expert budget (`PlanInputs::with_prompt_reserve`).
    /// Counted at a cache taller than one attention segment, the most any
    /// context takes. Refused as the load refuses `hp`.
    pub fn pass_reserve(hp: &Hparams) -> Result<u64, GpuError> {
        let (kda, mla) = dims(hp)?;
        let lens = Scratch::lens(hp, (&kda, &mla), usize::MAX, PASS_ROWS)?;
        let wide_lens = Scratch::lens(hp, (&kda, &mla), usize::MAX, WIDE_ROWS)?;
        let wide = Scratch::bytes_of(&wide_lens) + Wide::bytes_of(&wide_dims(hp, &kda, &mla)?);
        Ok((Scratch::bytes_of(&lens) + wide) as u64)
    }

    /// The last hyper-connection site's route as the step left it: the last
    /// layer's feed-forward site, `pre[4]`, `post[4]`, then `comb[16]` at
    /// `src · 4 + dst` ([`HC_OUT`] values). Synchronizes the stream.
    pub fn last_route(&self, stream: &CudaStream) -> Result<Vec<f32>, GpuError> {
        Ok(self.s.hc.to_host_vec(stream)?)
    }

    /// Whether a prompt of more than [`PASS_ROWS`] ids runs as wide units
    /// ([`super::wide`]), decided once at load over every layer. The wide arm
    /// refuses a weight the loader admits — an output projection or `attn_q_b`
    /// that is not Q8_0, a forget projection that is not F32, a dense block or
    /// shared expert whose down has no form at its width (a K-quant down over
    /// the dense width, a Q8_0 down over the shared width), routed stacks that
    /// are not one grouped K-quant type with a down the 32-value GEMM reads
    /// ([`wide::rda_runs`], [`mla::wide_runs`], [`wide::ffn_runs`]). One
    /// such layer keeps the whole file on the rows pass for prompts of every
    /// length, where a prompt past [`PASS_ROWS`] ids would otherwise stop at
    /// that layer by name.
    #[must_use]
    pub fn wide_ok(&self) -> bool {
        self.wide_off.is_none()
    }

    /// The refusal the load found that keeps the wide arm off this file's
    /// prompts, the first layer's in file order; `None` when
    /// [`Body::wide_ok`].
    #[must_use]
    pub fn wide_off(&self) -> Option<&str> {
        self.wide_off.as_deref()
    }

    fn load(
        gpu: &Gpu,
        file: &Split,
        w: &Weights,
        (hp, ctx): (Hparams, usize),
        lanes: usize,
    ) -> Result<Body, GpuError> {
        let stream = gpu.stream();
        let n = hp.n_embd;
        if hp.hc.streams != STREAMS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "hyper_connection.count is {}; the card's mHC runs {STREAMS} streams",
                    hp.hc.streams
                ),
            ));
        }
        let e = hp.experts;
        if e.n_expert != ffn::sigmoid_128_6::N_EXPERT
            || e.n_used != ffn::sigmoid_128_6::N_USED
            || !e.weights_norm
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the router is {} experts, top {}, renormalized {}; the card's router is \
                     {} experts, top {}, renormalized",
                    e.n_expert,
                    e.n_used,
                    e.weights_norm,
                    ffn::sigmoid_128_6::N_EXPERT,
                    ffn::sigmoid_128_6::N_USED
                ),
            ));
        }
        let (kda, mla) = dims(&hp)?;
        let act = Act::Situ {
            beta: hp.situ.gate_beta,
            linear_beta: hp.situ.value_beta,
        };
        act.code(WHAT)?;
        let glu = |l: usize, (gate, up, down): (String, String, String), ff: usize| {
            Ok::<Glu, GpuError>(Glu {
                gate: typed(file, w, gate, (ff, n), FFN_TYPES)?,
                up: typed(file, w, up, (ff, n), FFN_TYPES)?,
                down: typed(file, w, down, (n, ff), FFN_TYPES)?,
                ff,
            })
            .map_err(|err| GpuError::shape(WHAT, format!("layer {l}'s feed-forward block: {err}")))
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let mixer = match hp.kind(l) {
                Kind::Rda => Mixer::Rda {
                    sites: Box::new(RdaSites::load(file, w, &kda, l)?),
                    store: Box::new(state::rda_store(stream, kda.shape, lanes)?),
                },
                Kind::Mla => Mixer::Mla {
                    sites: Box::new(MlaSites::load(file, w, &mla, l)?),
                    cache: DeviceTensor::zeroed(stream, ctx, mla.row())?,
                },
            };
            let ffn = if hp.dense(l) {
                Ffn::Dense(glu(
                    l,
                    (names::ffn_gate(l), names::ffn_up(l), names::ffn_down(l)),
                    hp.dense_ff,
                )?)
            } else {
                Ffn::Routed(Routed {
                    router: exact(w, names::ffn_gate_inp(l), e.n_expert * n)?,
                    bias: exact(w, names::exp_probs_b(l), e.n_expert)?,
                    stacks: [
                        names::ffn_gate_exps(l),
                        names::ffn_up_exps(l),
                        names::ffn_down_exps(l),
                    ],
                    shared: glu(
                        l,
                        (
                            names::ffn_gate_shexp(l),
                            names::ffn_up_shexp(l),
                            names::ffn_down_shexp(l),
                        ),
                        e.shared_ff(),
                    )?,
                    latent: None,
                    sum_norm: None,
                })
            };
            let hc = [Sub::Attn, Sub::Ffn].map(|sub| {
                [
                    names::hc_fn(l, sub),
                    names::hc_scale(l, sub),
                    names::hc_base(l, sub),
                ]
            });
            for [f, scale, base] in &hc {
                exact(w, f.clone(), hp.hc.mix_dim() * STREAMS * n)?;
                exact(w, scale.clone(), 4)?;
                exact(w, base.clone(), hp.hc.mix_dim())?;
            }
            exact(w, names::ffn_norm(l), n)?;
            layers.push(Layer { mixer, ffn, hc });
        }
        let mut acts = Acts::new(stream, layers.iter().flat_map(Layer::sites))?;
        rda::add_row_forms(
            stream,
            &mut acts,
            layers.iter().flat_map(Layer::mixer_sites),
        )?;
        let ff = (dense_block_ff(hp.dense_ff, &e), e.ff);
        let wd = wide_dims(&hp, &kda, &mla)?;
        let wide_off = wide_refusal(&layers, w, &wd);
        let stage = rda::stage_len(&kda)
            .max(gated_mla::stage_len(&mla))
            .max(ffn::stage_len(ff.0.max(ff.1)));
        let lens: Vec<usize> = copied(&mut layers, 0)?.iter().map(|w| w.len()).collect();
        let ckpt = Checkpoints::sequence(gpu.context(), lens.clone(), ctx, CHECKPOINT_EVERY)?;
        Ok(Body {
            k: Kernels::load(gpu, &mla)?,
            s: Scratch::new(stream, &hp, (&kda, &mla), ctx, 1)?,
            step_in: StepIn::new(stream)?,
            ffn_s: FfnScratch::new(stream, n, ff.0, RoutedShape::plain(ff.1))?,
            pass: Scratch::new(stream, &hp, (&kda, &mla), ctx, PASS_ROWS)?,
            ffn_rows: FfnRows::new(stream, n, (ff.0, RoutedShape::plain(ff.1)), PASS_ROWS)?,
            stage: DeviceBuffer::zeroed(stream, stage)?,
            wide: Wide::new(
                gpu,
                &wd,
                Scratch::new(stream, &hp, (&kda, &mla), ctx, WIDE_ROWS)?,
            )?,
            wide_off,
            rows: RowState::new(stream, lanes)?,
            kda,
            mla,
            act,
            layers,
            acts,
            ids: [0; STREAMS],
            ctx,
            ckpt,
            ckpt_lens: lens,
            hp,
        })
    }

    /// What a cut to at most `n` positions of a model standing at `pos` keeps, and why: every
    /// position, the empty model, or the nearest checkpoint at or below `n`. After a call that
    /// failed part-way the stores hold other positions than `pos`, so only a checkpoint is kept.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        let held = self.rows.held;
        if held == pos {
            self.ckpt.kept(n, pos)
        } else {
            self.ckpt.kept(n.min(pos), held)
        }
    }

    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt
    }

    /// A checkpoint at `pos`, the position the model stands at, after any waiting cut: every RDA
    /// layer's committed lane of state and its conv ring copied to a host slot, or nothing where
    /// one stands. Refused by name while a verify waits and when the stores hold other positions.
    /// Waits for the copies.
    pub fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        self.held_at(pos)?;
        self.apply_cut(gpu.stream())?;
        let lane = self.rows.lanes.committed();
        let Body { layers, ckpt, .. } = self;
        let mut lent = copied(layers, lane)?;
        let mut stores: Vec<&mut DeviceBuffer<f32>> = lent.iter_mut().map(|w| &mut **w).collect();
        ckpt.take(gpu.stream(), pos, &mut stores)
    }

    /// The waiting cut carried out: each store from its checkpoint's slot into the committed
    /// lane, or zeroed for the empty model, and the lane's stamp on the position the cut went to
    /// (the delta step reads the stamp as the position the lane stands at; every other lane was
    /// never written). Nothing, and no allocation, when no cut waits. Waits for the copies; the
    /// first device call after a cut runs it ([`ChainBody::refresh`], a pass of rows, a prompt
    /// call).
    pub(super) fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if !self.ckpt.pending() {
            return Ok(());
        }
        let (lane, at) = (self.rows.lanes.committed(), self.rows.held);
        let Body { layers, ckpt, .. } = self;
        {
            let mut lent = copied(layers, lane)?;
            let mut stores: Vec<&mut DeviceBuffer<f32>> =
                lent.iter_mut().map(|w| &mut **w).collect();
            ckpt.apply(stream, &mut stores)?;
        }
        for layer in layers.iter_mut() {
            if let Mixer::Rda { store, .. } = &mut layer.mixer {
                store.restamp_at(stream, lane, at)?;
            }
        }
        Ok(())
    }

    /// A cut to `pos`: nothing at the position the stores stand at; the empty model at 0; else the
    /// checkpoint at `pos`, copied back at the next device call. Any other position is refused by
    /// name ([`Body::kept`] says what a cut keeps). Not while a verify waits for its commit.
    pub fn cut(&mut self, pos: u32) -> Result<(), GpuError> {
        if self.rows.lanes.waiting().is_some() {
            return Err(GpuError::shape(
                WHAT,
                format!("a cut to position {pos} while a verify waits for its commit"),
            ));
        }
        self.ckpt.cut(pos, self.rows.held)?;
        self.rows.held = pos;
        Ok(())
    }

    /// Refused by name unless the stores hold `pos` positions and no verify waits: a call that
    /// failed part-way left the stores between positions, so a checkpoint of them would hold a
    /// state no position has.
    fn held_at(&self, pos: u32) -> Result<(), GpuError> {
        let held = self.rows.held;
        if held == pos && self.rows.lanes.waiting().is_none() {
            return Ok(());
        }
        Err(GpuError::shape(
            WHAT,
            format!(
                "a checkpoint at position {pos} on stores that hold {held} positions{} (a call \
                 failed part-way: cut back to a checkpoint or reset first)",
                if self.rows.lanes.waiting().is_some() {
                    " with a verify waiting for its commit"
                } else {
                    ""
                }
            ),
        ))
    }

    /// Device bytes the body holds past the weights and the stores.
    fn scratch_bytes(&self) -> usize {
        self.s.bytes()
            + self.step_in.bytes()
            + self.ffn_s.bytes()
            + self.pass.bytes()
            + self.ffn_rows.bytes()
            + self.stage.num_bytes()
            + self.wide.bytes()
            + self.rows.bytes()
            + self.acts.bytes()
            + self.k.kgemv.device_bytes()
    }

    /// Device bytes of the sequence's stores: the RDA layers' lanes and
    /// rings, the latent layers' caches.
    pub(super) fn store_bytes(&self) -> usize {
        self.layers.iter().map(Layer::store_bytes).sum()
    }

    /// The layers a tap may name and the floats of one tapped row of a
    /// layer: the streams, `STREAMS · n`.
    pub(super) fn tap_shape(&self) -> (usize, usize) {
        (self.layers.len(), STREAMS * self.hp.n_embd)
    }

    /// One walk (module doc): the embedding of `run`'s ids into the
    /// streams, every layer — the rows entering a tapped layer laid into the
    /// taps first — then `tail`.
    pub(super) fn walk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        run: Run,
        tail: Tail<'_>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let Body {
            hp,
            kda: kd,
            mla: md,
            act,
            layers,
            k,
            acts,
            s,
            step_in,
            ffn_s,
            pass: ps,
            ffn_rows,
            stage,
            rows,
            wide,
            wide_off,
            ctx,
            ..
        } = self;
        let (n, hcf) = (hp.n_embd, (hp.hc.eps, hp.hc.magnitude));
        let cx = GqaCx {
            what: STEP,
            gpu,
            w,
            kgemv: &k.kgemv,
            g32: &k.g32,
            flash: &k.flash,
            mma: false,
            out_gate: None,
            hidden: n,
            eps: hp.rms_eps,
            n_kv: 1,
            ctx: *ctx,
        };
        let embd = names::token_embd();
        let Some(DevWeight::KQuant { ty, w: table, .. }) = w.get(&embd) else {
            return Err(GpuError::tensor(STEP, &embd, "K-quant rows"));
        };
        let RowState {
            rin, lanes, taps, ..
        } = rows;
        let pos_w: Window<'_, u32>;
        let keys_w: Window<'_, u32>;
        let mut wide_kit = None;
        let (sc, mut ffn_b, pos, keys, (at, m, pass)) = match run {
            Run::Step => {
                gpu.elem().enqueue_embed_rows_kquant(
                    stream,
                    *ty,
                    EmbedRowsArgs {
                        w: table,
                        ids: &step_in.ids,
                        pos0: &step_in.pos0,
                        first: 0,
                        y: &mut s.x,
                        pos: &mut step_in.pos,
                        n_keys: &mut step_in.n_keys,
                    },
                )?;
                let (pos, keys) = (&step_in.pos, &step_in.n_keys);
                (s, FfnBufs::Step(ffn_s), pos, keys, (0, 1, Pass::InPlace))
            }
            Run::Rows { at, m, pass } if m > PASS_ROWS => {
                if pass != Pass::InPlace {
                    return Err(GpuError::shape(
                        STEP,
                        format!("a {pass:?} pass of {m} rows: only a prompt's units run wide"),
                    ));
                }
                if let Some(why) = wide_off {
                    return Err(GpuError::shape(
                        STEP,
                        format!("a wide unit of {m} rows with the wide arm off: {why}"),
                    ));
                }
                wide.route_dense(gpu, m)?;
                let (kit, ws, wrin) = wide.kit(&k.g32, &k.ffn.router);
                let RowViews {
                    ids,
                    pos,
                    keys,
                    epos,
                    ekeys,
                } = wrin.views(at, m)?;
                gpu.elem().enqueue_embed_rows_kquant(
                    stream,
                    *ty,
                    EmbedRowsArgs {
                        w: table,
                        ids: &ids,
                        pos0: &pos,
                        first: 0,
                        y: &mut ws.x,
                        pos: epos,
                        n_keys: ekeys,
                    },
                )?;
                pos_w = pos;
                keys_w = keys;
                wide_kit = Some(kit);
                (
                    ws,
                    FfnBufs::Rows(ffn_rows),
                    &*pos_w,
                    &*keys_w,
                    (at, m, pass),
                )
            }
            Run::Rows { at, m, pass } => {
                let RowViews {
                    ids,
                    pos,
                    keys,
                    epos,
                    ekeys,
                } = rin.views(at, m)?;
                // The embedding's own positions are its rows', a stream each:
                // they land in buffers no layer reads; the layers read the
                // staged ones.
                gpu.elem().enqueue_embed_rows_kquant(
                    stream,
                    *ty,
                    EmbedRowsArgs {
                        w: table,
                        ids: &ids,
                        pos0: &pos,
                        first: 0,
                        y: &mut ps.x,
                        pos: epos,
                        n_keys: ekeys,
                    },
                )?;
                pos_w = pos;
                keys_w = keys;
                (
                    ps,
                    FfnBufs::Rows(ffn_rows),
                    &*pos_w,
                    &*keys_w,
                    (at, m, pass),
                )
            }
        };
        let Scratch {
            x,
            x2,
            hc,
            part,
            u,
            un,
            br,
            kda,
            mla: mla_b,
        } = sc;
        let mhc = &k.hc;
        for (l, layer) in layers.iter_mut().enumerate() {
            if let Some((t, slot)) = taps.as_mut().and_then(|t| t.slot(l).map(|i| (t, i))) {
                t.enter_at(stream, slot, x, (at, m))?;
            }
            let [attn_hc, ffn_hc] = &layer.hc;
            let vecs = |[f, scale, base]: &[String; 3]| -> Result<SiteVecs<'_>, GpuError> {
                Ok(SiteVecs {
                    w: w.f32_buf(STEP, f)?,
                    scale: w.f32_buf(STEP, scale)?,
                    base: w.f32_buf(STEP, base)?,
                })
            };
            mhc.enqueue_route(
                stream,
                &vecs(attn_hc)?,
                x,
                (n, m),
                hcf,
                (&mut *part, &mut *hc),
            )?;
            mhc.enqueue_fold(stream, x, hc, (n, m), u)?;
            match &mut layer.mixer {
                Mixer::Rda { sites, store } => {
                    let [
                        qkv,
                        fa,
                        ga,
                        beta_raw,
                        write_raw,
                        f,
                        z,
                        conv,
                        beta,
                        decay,
                        o,
                        gated,
                    ] = &mut *kda;
                    // The pass's own kind, not the lane book's: a verify's
                    // capture records it before its plan opens it.
                    let mut st = lanes.state(store)?;
                    st.each = pass == Pass::Verify;
                    let bufs = KdaBufs {
                        x: u,
                        pos,
                        xn: un,
                        qkv,
                        fa,
                        ga,
                        beta_raw,
                        write_raw: Some(write_raw),
                        f,
                        z,
                        conv,
                        beta,
                        decay,
                        o,
                        gated,
                        out: br,
                    };
                    if m == 1 {
                        rda::step(&cx, &k.linear, acts, sites, (l, &*kd), st, bufs)?;
                    } else if let Some(kit) = wide_kit.as_mut() {
                        wide::rda_rows(&cx, kit, &k.linear, sites, (l, &*kd, m), st, bufs)?;
                    } else {
                        let kit = RowsKit {
                            linear: &k.linear,
                            rows: &k.rows,
                            stage: &mut *stage,
                        };
                        rda::rows(&cx, kit, acts, sites, (l, &*kd, m), st, bufs)?;
                    }
                }
                Mixer::Mla { sites, cache } => {
                    let [qa, qr, kv, gate, q, qabs, att, av, gated, part_v, part_ms] = &mut *mla_b;
                    let bufs = MlaBufs {
                        x: u,
                        pos,
                        n_keys: keys,
                        xn: un,
                        qa,
                        qr,
                        kv,
                        gate,
                        q,
                        qabs,
                        att,
                        av,
                        gated,
                        part_v,
                        part_ms,
                        out: br,
                        cache,
                    };
                    if m == 1 {
                        gated_mla::step(&cx, &k.mla, acts, (&**sites, &*md), l, bufs)?;
                    } else if let Some(kit) = wide_kit.as_mut() {
                        mla::rows_wide(&cx, &k.mla, kit, (&**sites, &*md), (l, m), bufs)?;
                    } else {
                        let kit = RowsKit {
                            linear: &k.linear,
                            rows: &k.rows,
                            stage: &mut *stage,
                        };
                        gated_mla::rows(&cx, &k.mla, acts, (&**sites, &*md), (l, m), bufs, kit)?;
                    }
                }
            }
            mhc.enqueue_post(stream, (x, br, hc), (n, m), x2)?;
            mhc.enqueue_route(
                stream,
                &vecs(ffn_hc)?,
                x2,
                (n, m),
                hcf,
                (&mut *part, &mut *hc),
            )?;
            mhc.enqueue_fold(stream, x2, hc, (n, m), u)?;
            let gain = w.f32_buf(STEP, &names::ffn_norm(l))?;
            gpu.elem()
                .enqueue_rms_norm(stream, u, gain, hp.rms_eps, n, m, un)?;
            let rule = (*act, hp.experts.weights_scale);
            let at_l = (l, &layer.ffn);
            if let Some(kit) = wide_kit.as_mut() {
                wide::ffn(&cx, kit, rule, at_l, m, un, br)?;
            } else {
                match &mut ffn_b {
                    FfnBufs::Step(f) => ffn::ffn(&cx, &k.ffn, acts, rule, at_l, un, f, br)?,
                    FfnBufs::Rows(f) => {
                        let kit = RowsKit {
                            linear: &k.linear,
                            rows: &k.rows,
                            stage: &mut *stage,
                        };
                        ffn::ffn_rows(&cx, &k.ffn, acts, rule, at_l, m, un, f, br, kit)?
                    }
                }
            }
            mhc.enqueue_post(stream, (x2, br, hc), (n, m), x)?;
        }
        match tail {
            Tail::Head(head) => {
                if head.m() != m {
                    return Err(GpuError::shape(
                        STEP,
                        format!("a walk of {m} rows into a head of {}", head.m()),
                    ));
                }
                mhc.enqueue_mean(stream, x, (n, m), head.input_mut())?;
                head.enqueue(gpu, w)
            }
            Tail::Last(head) => {
                let row = STREAMS * n;
                let last = Window::<f32>::of(&*x, (m - 1) * row * size_of::<f32>(), row)?;
                mhc.enqueue_mean(stream, &last, (n, 1), head.input_mut())?;
                head.enqueue(gpu, w)
            }
            Tail::Open => Ok(()),
        }
    }
}

impl ChainBody for Body {
    type Input = DecodeInput;
    type Host = NoHost;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn card_taps(
        m: &mut GpuModel<Self>,
        rows: usize,
    ) -> Result<Option<crate::draft_taps::CardTaps<'_>>, GpuError> {
        let (gpu, _, body) = m.body_parts("card_taps")?;
        match body.rows.taps.as_mut() {
            Some(t) => t.on_card(gpu.stream(), rows).map(Some),
            None => Ok(None),
        }
    }

    fn arch() -> Arch {
        Arch::Raon1
    }

    /// The step at `pos`; a position past the caches is refused by name.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        if pos as usize >= self.ctx {
            return Err(GpuError::shape(
                "raon1::Body::decode_input",
                format!("a step at position {pos} in caches of {}", self.ctx),
            ));
        }
        Ok(DecodeInput { token, pos })
    }

    /// A waiting cut carried out, then the token once a stream and the
    /// position: two copies. Refused by name, before any, while a verify
    /// waits for its commit or off the position the stores stand at
    /// ([`RowState::step_at`]).
    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        self.rows.step_at(input.pos)?;
        self.apply_cut(stream)?;
        self.ids = [input.token; STREAMS];
        crate::tensor::fill_u32_async(stream, &mut self.step_in.ids, (0, STREAMS), input.token)?;
        crate::tensor::write_u32_async(stream, &mut self.step_in.pos0, input.pos)?;
        self.rows.held = input.pos + 1;
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        self.walk(gpu, w, Run::Step, Tail::Head(head))
    }

    /// Every RDA store back to a fresh one in place (a captured chain keeps
    /// their addresses, [`state::clear_store`]), the lane word at lane 0, any
    /// verify waiting dropped and every checkpoint dropped. The latent caches need nothing: no row at
    /// or past the live count is read, and every row below it is written by
    /// its own walk first.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let stream = gpu.stream();
        for layer in &mut self.layers {
            if let Mixer::Rda { store, .. } = &mut layer.mixer {
                state::clear_store(stream, store)?;
            }
        }
        self.ckpt.clear();
        self.rows.reset(stream)
    }

    /// `attention.layer_norm_rms_epsilon`: every block norm's, the head's
    /// included.
    fn head_eps(&self) -> f32 {
        self.hp.rms_eps
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes() + self.scratch_bytes()
    }

    fn layers(&self) -> Range<usize> {
        0..self.layers.len()
    }

    fn host(&mut self) -> Option<&mut NoHost> {
        None
    }
}

impl Marked for Body {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.ckpt.marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        Body::checkpoint(self, gpu, pos)
    }
}

enum MixerSeq {
    Rda(Box<RecStore>),
    Mla(DeviceTensor<u16>),
}

/// One resident sequence's RDA stores, latent caches, position, lane and host checkpoints.
pub struct Seq {
    layers: Vec<MixerSeq>,
    held: u32,
    committed_lane: u32,
    ckpt: Checkpoints,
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
        let lanes = self.rows.lanes.count();
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Rda { .. } => Ok(MixerSeq::Rda(Box::new(state::rda_store(
                    stream,
                    self.kda.shape,
                    lanes,
                )?))),
                Mixer::Mla { .. } => Ok(MixerSeq::Mla(DeviceTensor::zeroed(
                    stream,
                    self.ctx,
                    self.mla.row(),
                )?)),
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let ckpt = Checkpoints::sequence(
            gpu.context(),
            self.ckpt_lens.clone(),
            self.ctx,
            CHECKPOINT_EVERY,
        )?;
        Ok(Seq {
            layers,
            held: 0,
            committed_lane: 0,
            ckpt,
        })
    }

    fn swap_seq(&mut self, gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        if self.layers.len() != seq.layers.len() {
            return Err(GpuError::shape(
                WHAT,
                "parked raon1 sequence has another layer count",
            ));
        }
        self.rows
            .lanes
            .swap_committed(gpu.stream(), &mut seq.committed_lane)?;
        for (layer, parked) in self.layers.iter_mut().zip(&mut seq.layers) {
            match (&mut layer.mixer, parked) {
                (Mixer::Rda { store, .. }, MixerSeq::Rda(pstore)) => {
                    std::mem::swap(store, pstore);
                }
                (Mixer::Mla { cache, .. }, MixerSeq::Mla(pcache)) => {
                    std::mem::swap(cache, pcache);
                }
                _ => {
                    return Err(GpuError::shape(
                        WHAT,
                        "parked raon1 sequence mixer kind mismatch",
                    ));
                }
            }
        }
        std::mem::swap(&mut self.rows.held, &mut seq.held);
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        Ok(())
    }

    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }
}

/// The stores a checkpoint copies, each RDA layer's lane `lane` of the state (the committed one:
/// the lanes are lane-major, so it is one window), then its conv ring, in layer order. The order
/// is the same on every call, so a slot holds each store at its index; the lane may differ
/// between a take and its restore, since a position's state is the same in any lane. A lane the
/// store does not hold is refused by name.
fn copied(layers: &mut [Layer], lane: u32) -> Result<Vec<WindowMut<'_, f32>>, GpuError> {
    let mut out = Vec::new();
    for layer in layers {
        if let Mixer::Rda { store, .. } = &mut layer.mixer {
            let RecStore {
                state, ring, lanes, ..
            } = &mut **store;
            let each = state.len() / *lanes;
            let at = lane as usize * each * size_of::<f32>();
            out.push(WindowMut::<f32>::of_mut(state, at, each)?);
            let n = ring.len();
            out.push(WindowMut::<f32>::of_mut(ring, 0, n)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::mla::tests::typed_sites;
    use super::{Ffn, Glu, Layer, Mixer, STREAMS, Site, SiteTy, dims, wide_dims, wide_refusal};
    use crate::arch::routed_ffn::sigmoid_128_6::{N_EXPERT, N_USED};
    use crate::weights::Weights;
    use crate::{DeviceTensor, Gpu};
    use model::arch::delta_mla::{Mla, Situ};
    use model::arch::kda::Keys;
    use model::arch::models::KdaGate;
    use model::arch::noaux::Experts;
    use model::arch::raon1::hparams::{Hc, Hparams, Kind};

    /// A header with Raon's widths and a dense width, a routed expert's width and a
    /// count of shared experts of the caller's.
    fn header(dense_ff: usize, ff: usize, n_shared: usize) -> Hparams {
        Hparams {
            n_layer: 3,
            n_embd: 2560,
            n_head: 40,
            kda: Keys {
                conv: 4,
                head_dim: 128,
            },
            decay_rank: 128,
            gate: KdaGate::Sigmoid { lower_bound: -5.0 },
            mla: Mla {
                q_lora: 576,
                kv_lora: 512,
                head_k: 192,
                head_v: 128,
                pe: 64,
            },
            rms_eps: 1e-5,
            latent_eps: 1e-6,
            hc: Hc {
                streams: STREAMS,
                eps: 1e-5,
                magnitude: 2.0,
            },
            situ: Situ {
                gate_beta: 4.0,
                value_beta: 4.0,
            },
            n_vocab: 1024,
            n_ctx_train: 4096,
            dense_lead: 1,
            dense_ff,
            experts: Experts {
                n_expert: N_EXPERT,
                n_used: N_USED,
                ff,
                n_shared,
                shared_width: ff * n_shared,
                weights_scale: 1.0,
                weights_norm: true,
                groups: None,
            },
            kinds: vec![Kind::Rda, Kind::Rda, Kind::Mla],
            defaults: Vec::new(),
        }
    }

    /// A wide unit's gate and up rows hold the widest block that writes them: the
    /// dense layer's, a routed layer's shared experts' (`n_shared` of `ff` run as
    /// one block) and the routed slots' (`N_USED` of `ff`). Seven shared experts of
    /// 256 beside a dense width of 1024 are 1792 values, past the dense width and
    /// the slots' 1536. The buffers' size and the plan's reserve
    /// ([`Body::pass_reserve`]) both read these widths.
    #[test]
    fn a_wide_units_gate_rows_hold_the_shared_block() {
        for (dense_ff, ff, n_shared) in [(1024, 256, 7), (12032, 1088, 1), (512, 128, 1)] {
            let hp = header(dense_ff, ff, n_shared);
            let (kda, mla) = dims(&hp).expect("the header's widths");
            let d = wide_dims(&hp, &kda, &mla).expect("the wide arm's widths");
            for (what, width) in [
                ("dense", dense_ff),
                ("shared", ff * n_shared),
                ("routed slots", N_USED * ff),
            ] {
                assert!(
                    d.ff_rows >= width,
                    "dense {dense_ff}, {n_shared} shared of {ff}: gate rows of {} values hold \
                     the {what} block of {width}",
                    d.ff_rows
                );
            }
        }
    }

    /// One layer the wide arm refuses keeps the whole file off it: a latent layer
    /// whose output projection is Q6_K among Q8_0 ones is the first refusal, named
    /// by its layer, and a file of Raon's types has none.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_one_layer_with_a_q6k_output_keeps_the_file_off_the_wide_arm() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let hp = header(1024, 256, 1);
        let (kda, mla) = dims(&hp).expect("the header's widths");
        let d = wide_dims(&hp, &kda, &mla).expect("the wide arm's widths");
        let site = |name: &str, ty: SiteTy, k: usize| Site::new(name.to_owned(), ty, k);
        let layer = |out: SiteTy| Layer {
            mixer: Mixer::Mla {
                sites: Box::new(typed_sites(SiteTy::Q8_0, out)),
                cache: DeviceTensor::zeroed(gpu.stream(), 1, mla.row()).expect("a cache row"),
            },
            ffn: Ffn::Dense(Glu {
                gate: site("gate", SiteTy::Q4K, hp.n_embd),
                up: site("up", SiteTy::Q4K, hp.n_embd),
                down: site("down", SiteTy::Q6K, hp.dense_ff),
                ff: hp.dense_ff,
            }),
            hc: std::array::from_fn(|_| std::array::from_fn(|_| String::new())),
        };
        let w = Weights::default();
        let raon = [layer(SiteTy::Q8_0), layer(SiteTy::Q8_0)];
        assert_eq!(wide_refusal(&raon, &w, &d), None);
        let mixed = [layer(SiteTy::Q8_0), layer(SiteTy::Q6K), layer(SiteTy::F32)];
        let refusal = wide_refusal(&mixed, &w, &d).expect("a refusal");
        assert!(
            refusal.contains("layer 1's mixer") && refusal.contains("an output projection of Q6_K"),
            "{refusal}"
        );
    }
}
