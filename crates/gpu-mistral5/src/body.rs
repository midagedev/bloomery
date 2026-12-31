//! The whole Mistral 5 model on one card: the load ([`Body::open`]), the decode step and the
//! prompt pass ([`Body::enqueue_pass`]) and the sequence state, as a [`ChainBody`] the shared
//! skeleton captures and replays.
//!
//! The load reads every tensor of the file or folder onto the card, each matrix in the words the
//! folder's map gives it (`model_hf::arch::mistral5`): MXFP6 or MXFP8 planes for the mixers' and
//! attention's projections, the dense and shared feed-forward and, in six bits, the head; the
//! stored BF16 words (`Bf16Raw`: two bytes a weight, which the BF16 site, embedding and head
//! kernels read) for the embedding and what the map does not fit; the router's gate widens to the F32 its
//! launch reads; the routed stacks, MXFP4 or i-quants, in the file's blocks, the common leg's form;
//! a `.gguf`'s block-quantized dense tensors in the file's blocks too. Three joins then stack the
//! projections that read one input into one weight (`q | k | v | z | beta | decay` of a GDP block;
//! `wq | wk | wv` and the indexer's `wk | weights_proj` of an attention block), so each is one
//! launch, over parts of several types too ([`bloomery_gpu::joined`]); the joins move
//! the rows, the resident bytes are unchanged.
//!
//! A pass of `m` rows (`1..=cap`): the host writes the pass's words ([`Mixers::fill_words`]: ids,
//! positions, live and listed key counts) in one upload, then one launch looks the embedding rows
//! up, and every block runs as the block program's pieces in stream order: front, card experts
//! (an `E` block), mixer, back, join (an `E` block); then the readout, and the head on the last
//! row. The experts run before the mixer: their inputs are complete after the front, so a host
//! expert tier that replaces the card leg starts under the mixer. A [`Probe`] (the verification
//! side's) sees the routes after each `E` front, may overwrite them, and sees each sublayer once
//! its write is in the streams.
//!
//! A draft's verify ([`Body::verify`], armed by [`Body::arm_verify`]) is a pass of the `m` rows
//! `[last, draft…]` with the head on every row and each GDP block keeping its row states; the
//! take-back to the rows the draft earned ([`Rollback`]) copies one row state into each GDP
//! block's lane and moves the position. A later pass or step ends the take-back's window. A verify
//! is a captured pass of its rows ([`Rows`]): on a placed load each hosted block's rows are one go,
//! one union call and one wait of the host tier's step port, and the rows the take-back keeps count
//! for the residency rule.

use bloomery_gpu::checkpoint::Checkpoints;
use bloomery_gpu::checkpoint::saved::Identity;
use bloomery_gpu::folder::Model;
use bloomery_gpu::head::{Head, HeadNorm};
use bloomery_gpu::host::PassKind;
use bloomery_gpu::host::placed::PlacedHost;
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu::host::step::Chain;
use bloomery_gpu::host::stream_side::StreamSide;
use bloomery_gpu::joined::Joins;
use bloomery_gpu::model::{CardBytes, ChainBody, HostServed, Resident, Rollback, RowHeads, Rows};
use bloomery_gpu::q38::{EmbedIo, Q38Kernels};
use bloomery_gpu::route_body::sigmoid_keyed_512_10::BiasSpace;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    Branch, Gpu, GpuError, GpuModel, PinnedStage, Pitched, Window, dtod_2d, to_host,
};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::{GgmlType, TensorInfo};
use model::arch::Arch;
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::names;
use model::arch::mistral5::spec::{Ffn, Mixer as MixerKind};
use model::placement::{CardFormat, accepts};
use runtime::swaprule::KeptRows;
use std::ops::Range;

use crate::block::{BlockIn, FfnIn, FfnSites, MoeSites, Program, ReaderIn, WriterIn};
use crate::mixer::{
    ATTN_HEADS, CONV_TAPS, Dims, INDEX_DIM, INDEX_HEADS, LayerIn, MixerCall, Mixers, WordsAt,
    attn_qkv, gdp_in, gdp_shape, indexer_kw,
};
use crate::moe::{MoeSpec, N_EXPERT, N_USED};
use crate::wide::WideSpec;

#[path = "placed.rs"]
pub mod placed;
#[path = "stream.rs"]
mod stream;

#[path = "bulk.rs"]
pub mod bulk;

#[path = "draft.rs"]
pub mod draft;

#[path = "seat.rs"]
pub mod seat;

#[path = "seq.rs"]
pub mod seq;
#[path = "walk.rs"]
pub mod walk;

/// What this file's errors name.
const WHAT: &str = "mistral5::Body";

/// Rows a prompt pass takes at once unless the open names another count. A placed pass's host
/// leg quantizes at most 4096 slots a unit (`Q8Blocks32`), which bounds it at 409 rows of 10
/// picks; 384 rows walked Nano's 4096-id prompt in 4.54 s against 4.74 s at 256 on the 5090
/// (untimed looks, 2026-12-18), the host's union per row falling as more rows share an expert.
pub const PASS_ROWS: usize = 384;

/// The input of one decode step.
#[derive(Clone, Copy, Debug)]
pub struct StepIn {
    pub token: u32,
    pub pos: u32,
}

/// What a verification side sees of a pass: the routes of each `E` block after its front (which
/// it may overwrite, [`Program::routes_mut`]), and each sublayer once its write is in the streams
/// (its update still in its rows, [`Program::taps`]). A blocking read here is the caller's.
pub trait Probe {
    /// Block `b`'s routes, its `E` sublayer `sub`'s, before its card experts read them.
    fn routed(
        &mut self,
        gpu: &Gpu,
        prog: &mut Program,
        b: usize,
        sub: usize,
    ) -> Result<(), GpuError>;
    /// Sublayer `sub`'s write is in the streams; its update rows are `update`.
    fn written(
        &mut self,
        gpu: &Gpu,
        prog: &Program,
        sub: usize,
        update: Update,
    ) -> Result<(), GpuError>;
}

/// Where a sublayer's update stands when its write is in the streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Update {
    /// A mixer's output ([`crate::block::Taps::mixer_out`]).
    Mixer,
    /// The dense FFN's output ([`crate::block::Taps::upd`]).
    Dense,
    /// The routed output plus the shared expert's ([`crate::block::Taps::upd`] + `extra`).
    Moe,
}

/// Rows a draft's verify takes at most: the `m`-column gemv's width (`lin::GEMV_COLS`), inside
/// the conv ring's reach (`Mixers::arm_rows`).
pub const VERIFY_ROWS: usize = 8;

/// The last verify: where its pass started and its rows, while no later pass ran.
#[derive(Clone, Copy, Debug)]
struct Verified {
    pos0: u32,
    m: usize,
}

/// One block as the pass walks it.
#[derive(Clone, Copy, Debug)]
struct Walk {
    moe: bool,
    ffn: bool,
    mixer_at: usize,
    ffn_at: Option<usize>,
}

/// The card's program of the whole model.
pub struct Body {
    prog: Program,
    mixers: Mixers,
    q38: Q38Kernels,
    stage: PinnedStage<u32>,
    emb: DeviceBuffer<f32>,
    emb_pos: DeviceBuffer<u32>,
    emb_nk: DeviceBuffer<u32>,
    walk: Vec<Walk>,
    dim: usize,
    eps: f32,
    /// The position the sequence state stands at.
    held: u32,
    /// A placed load's host tier and the card's side of it ([`placed`]); `None` on a whole-card
    /// load.
    placed: Option<PlacedHost>,
    /// The types of each block's routed stacks as the card holds them, up and down: a placed load's,
    /// whose host experts are streamed to the card in them ([`bulk`]). `None` on a block with no
    /// experts; empty on a whole-card load.
    expert_tys: Vec<Option<[GgmlType; 2]>>,
    /// The token embedding on the host, where a placed load's plan keeps it off the card: the
    /// step's row is looked up there and uploaded ([`ChainBody::refresh`]).
    embed: Option<placed::HostEmbed>,
    /// The stream a placed step's mixers and shared experts run on beside the routed branch.
    branch: Branch,
    /// A placed load's taps, armed by a gate ([`Body::arm_taps`]).
    taps: Option<placed::PlacedTaps>,
    /// A placed load's hosted prompt pass's buffers (a load with passes past one row and a host
    /// share).
    hosted: Option<placed::HostedPass>,
    /// The prompt pass's timing, armed by an instrument ([`Body::set_prompt_stats`]).
    timing: Option<bloomery_gpu::prompt_timing::PromptTiming>,
    /// The heads of a verify of `m` rows, index `m`, made at their first verify.
    vheads: Vec<Option<Head>>,
    /// The last verify, while its take-back may still run ([`Rollback`]).
    verified: Option<Verified>,
    /// The last captured verify on a placed load, until its take-back says which rows it keeps: the
    /// residency pass it opened counts those.
    unkept: Option<Verified>,
    /// The last captured verify's kept rows are said and no boundary was made since: the next drafts
    /// make the residency boundary of the pass after them ([`Body::draft`]).
    boundary_due: bool,
    /// The card bytes the captured verifies made on the model ([`Body::capture_verifies`]).
    captured_heads: usize,
    /// A take-back moves the position only, the row state not copied back: a gate's FAIL-first
    /// ([`Body::skip_take_back`]).
    skip_take_back: bool,
    /// The image rows of the prompt call being walked ([`crate::media`]); `None` outside one.
    media: Option<crate::media::MediaStage>,
    /// The prompt calls' host streaming (`BLOOMERY_XSTREAM`, [`stream`]): off until set.
    xs: StreamSide,
    /// The bulk prompt's buffers and copy lane ([`bulk`]), when made.
    bulk: Option<bulk::Bulk>,
    /// Whether `BLOOMERY_BULK_PROMPT=on` asked for them ([`Body::arm_bulk`]): a load that cannot keep them is refused,
    /// where one no lever asked runs without.
    bulk_asked: bool,
    /// The next-token draft, when armed ([`Body::arm_draft`]).
    draft: Option<draft::Draft>,
    /// The last pass's first position and rows: the readout rows a draft refreshes from.
    last_pass: (u32, usize),
    /// Each GDP block's conv ring and recurrent state on the host at chosen positions
    /// ([`Mixers::copied`]): what a cut goes back to ([`seat`]).
    ckpt: Checkpoints,
    ckpt_lens: Vec<usize>,
    ctx: usize,
    /// A cut restores the position only, the stores left where they stand: a gate's FAIL-first
    /// ([`Body::skip_restore`]).
    skip_restore: bool,
    /// What a sequence state of this load belongs to ([`seq`]): the file's first shard, the card
    /// and the context. `None` where the file names no first shard, which refuses a save by name.
    who: Option<Identity>,
    /// A state's restore leaves the GDP blocks' rings and states as they stand: a gate's
    /// FAIL-first ([`seq::skip_gdp`]).
    skip_gdp: bool,
    /// A state's put-back zeroes the draft's rows it just put: a gate's FAIL-first
    /// ([`seq::skip_draft`]).
    skip_draft: bool,
}

/// The card format of the file tensor `t` (module doc).
fn card_of(t: &TensorInfo) -> Option<CardFormat> {
    if t.name.ends_with("_exps.weight") {
        return Some(accepts::leg_card_format(t.ty));
    }
    if t.ty != GgmlType::BF16 {
        return None;
    }
    let raw = t.name == names::token_embd()
        || t.name == names::output()
        || t.name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(_, stem)| RAW_STEMS.contains(&stem));
    raw.then_some(CardFormat::Bf16Raw)
}

/// The BF16 stems the card reads in their stored words; every other BF16 tensor (the router's
/// gate) widens to F32.
const RAW_STEMS: [&str; 11] = [
    names::GDP_Q,
    names::GDP_K,
    names::GDP_V,
    names::GDP_Z,
    names::GDP_OUT,
    names::GDP_DECAY,
    names::GDP_BETA,
    names::INDEXER_K,
    names::INDEXER_W,
    names::FFN_LATENT_DOWN,
    names::FFN_LATENT_UP,
];

/// One block's host vectors, read back from the card once at load.
struct Vecs {
    attn_norm: Vec<f32>,
    attn_read: Vec<f32>,
    attn_write: Vec<f32>,
    attn_keep: Vec<f32>,
    ffn: Option<FfnVecs>,
}

struct FfnVecs {
    norm: Vec<f32>,
    read: Vec<f32>,
    write: Vec<f32>,
    keep: Vec<f32>,
    moe: Option<MoeVecs>,
}

struct MoeVecs {
    short_norm: Vec<f32>,
    short_read: Vec<f32>,
    bias: Vec<f32>,
    latent_norm: Vec<f32>,
}

/// The header's bias space as the card's routers name it.
pub(crate) fn card_space(space: model::arch::mistral5::moe::BiasSpace) -> BiasSpace {
    match space {
        model::arch::mistral5::moe::BiasSpace::Score => BiasSpace::Score,
        model::arch::mistral5::moe::BiasSpace::Logit => BiasSpace::Logit,
    }
}

/// The block's names of a stem.
fn blk(b: usize, stem: &str) -> String {
    names::block_tensor(b, stem)
}

/// The three joins of the module doc over every block of `hp` in the loaded weights `w`: a GDP
/// block's `q | k | v | z | beta | decay` into [`gdp_in`], an attention block's `wq | wk | wv`
/// into [`attn_qkv`] and its indexer's `wk | weights_proj` into [`indexer_kw`]. A join whose parts
/// the file holds in several types stays several weights, which the [`Joins`] name. Load-time only.
pub(crate) fn join_parts(
    stream: &CudaStream,
    w: &mut Weights,
    hp: &Hparams,
) -> Result<Joins, GpuError> {
    let mut joins = Joins::default();
    for (b, block) in hp.layout.blocks().iter().enumerate() {
        match block.mixer {
            MixerKind::Gdp => {
                let parts = [
                    names::GDP_Q,
                    names::GDP_K,
                    names::GDP_V,
                    names::GDP_Z,
                    names::GDP_BETA,
                    names::GDP_DECAY,
                ]
                .map(|s| blk(b, s));
                let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                joins.join(stream, w, &refs, gdp_in(b))?;
            }
            MixerKind::Dsa => {
                let qkv = [names::ATTN_Q, names::ATTN_K, names::ATTN_V].map(|s| blk(b, s));
                let refs: Vec<&str> = qkv.iter().map(String::as_str).collect();
                joins.join(stream, w, &refs, attn_qkv(b))?;
                let kw = [names::INDEXER_K, names::INDEXER_W].map(|s| blk(b, s));
                let refs: Vec<&str> = kw.iter().map(String::as_str).collect();
                joins.join(stream, w, &refs, indexer_kw(b))?;
            }
        }
    }
    Ok(joins)
}

impl Body {
    /// The model `model` (a GGUF split or a checkpoint folder) whole on `gpu`'s card, with state
    /// for `ctx` positions and prompt passes of up to `rows` rows. Refused by name: a context of
    /// 0 or past the file's, a split of several shards, a geometry the card kernels have none
    /// for, a tensor the header lacks.
    pub fn open(
        gpu: Gpu,
        model: impl Into<Model>,
        ctx: usize,
        rows: usize,
    ) -> Result<GpuModel<Body>, GpuError> {
        let (file, origin) = model.into().into_whole();
        let hp = Hparams::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
        if ctx == 0 || ctx > hp.n_ctx || rows == 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a context of {ctx} positions and passes of {rows} rows; the file trains {}",
                    hp.n_ctx
                ),
            ));
        }
        let stream = gpu.stream();
        let mut w = match origin.bytes() {
            CardBytes::Parts(parts) => parts.load_whole(stream, &card_of)?,
            CardBytes::File => Weights::load_where_as(stream, &file, |_| true, &card_of)?,
        };
        let joins = join_parts(stream, &mut w, &hp)?;
        let n_card = vec![N_EXPERT; hp.layout.blocks().len()];
        let mut body = Body::load(&gpu, (&w, joins), &hp, (ctx, rows), &n_card)?;
        body.who = Identity::of_load(model::arch::mistral5::ARCH, &file, &gpu, ctx).ok();
        let head = Head::of(&gpu, &w, body.eps, HeadNorm::Mixed)?;
        Ok(GpuModel::new(Resident {
            gpu,
            weights: w,
            body,
            head: Some(head),
            ctx_max: ctx,
        }))
    }

    /// The body over the loaded and joined weights `w`, `joins` ([`join_parts`]): the small vectors read
    /// back, the block program (block `b`'s card stacks holding `n_card[b]` experts), the mixers
    /// and the pass's rows. Load-time only.
    fn load(
        gpu: &Gpu,
        (w, joins): (&Weights, Joins),
        hp: &Hparams,
        (ctx, cap): (usize, usize),
        n_card: &[usize],
    ) -> Result<Body, GpuError> {
        let stream = gpu.stream();
        let d = hp.n_embd;
        if hp.gdp.n_qk_heads != hp.gdp.n_v_heads || hp.gdp.conv_kernel != CONV_TAPS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "GDP heads {} / {} and a {}-tap conv; the card runs equal heads and {CONV_TAPS} taps",
                    hp.gdp.n_qk_heads, hp.gdp.n_v_heads, hp.gdp.conv_kernel
                ),
            ));
        }
        if hp.attn.n_kv != 1
            || hp.attn.head_dim != bloomery_gpu::flash_gqa::HEAD_256
            || !ATTN_HEADS.contains(&hp.attn.n_head)
            || hp.attn.indexer.dim != INDEX_DIM
            || !INDEX_HEADS.contains(&hp.attn.indexer.n_head)
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "attention of {} heads of {} on {} key heads, an indexer of {} heads of {}; the \
                     card runs {ATTN_HEADS:?} of 256 on 1, and {INDEX_HEADS:?} of {INDEX_DIM}",
                    hp.attn.n_head,
                    hp.attn.head_dim,
                    hp.attn.n_kv,
                    hp.attn.indexer.n_head,
                    hp.attn.indexer.dim
                ),
            ));
        }
        if hp.moe.n_expert != N_EXPERT || hp.moe.top_k != N_USED {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} experts, {} a token; the router runs {N_EXPERT} and {N_USED}",
                    hp.moe.n_expert, hp.moe.top_k
                ),
            ));
        }
        let shape = gdp_shape(
            hp.gdp.n_v_heads,
            (hp.gdp.qk_dim, hp.gdp.v_dim),
            hp.gdp.steps,
        )?;
        let host = |w: &Weights, name: &str| -> Result<Vec<f32>, GpuError> {
            to_host(stream, w.f32_buf(WHAT, name)?)
        };
        let blocks = hp.layout.blocks();
        let mut vecs = Vec::with_capacity(blocks.len());
        let mut layers = Vec::with_capacity(blocks.len());
        let mut walk = Vec::with_capacity(blocks.len());
        for (b, block) in blocks.iter().enumerate() {
            let layer = match block.mixer {
                MixerKind::Gdp => {
                    let mut conv_w = host(w, &blk(b, names::GDP_Q_CONV))?;
                    conv_w.extend(host(w, &blk(b, names::GDP_K_CONV))?);
                    conv_w.extend(host(w, &blk(b, names::GDP_V_CONV))?);
                    LayerIn::Gdp {
                        w_in: gdp_in(b),
                        w_out: blk(b, names::GDP_OUT),
                        conv_w,
                        dt_bias: host(w, &blk(b, names::GDP_DT_BIAS))?,
                        ssm_a: host(w, &blk(b, names::GDP_RATE))?,
                        gain: host(w, &blk(b, names::GDP_OUT_NORM))?,
                    }
                }
                MixerKind::Dsa => LayerIn::Attn {
                    qkv: attn_qkv(b),
                    ikw: indexer_kw(b),
                    wq_b: blk(b, names::INDEXER_Q_B),
                    wo: blk(b, names::ATTN_OUTPUT),
                    q_norm: [
                        host(w, &blk(b, names::INDEXER_Q_NORM))?,
                        host(w, &blk(b, names::INDEXER_Q_NORM_B))?,
                    ],
                    k_norm: [
                        host(w, &blk(b, names::INDEXER_K_NORM))?,
                        host(w, &blk(b, names::INDEXER_K_NORM_B))?,
                    ],
                },
            };
            layers.push(Some(layer));
            let ffn = match block.ffn {
                Ffn::None => None,
                Ffn::Dense | Ffn::Moe => Some(FfnVecs {
                    norm: host(w, &blk(b, names::FFN_NORM))?,
                    read: host(w, &blk(b, names::FFN_CONN_READ))?,
                    write: host(w, &blk(b, names::FFN_CONN_WRITE))?,
                    keep: host(w, &blk(b, names::FFN_CONN_KEEP))?,
                    moe: if block.ffn == Ffn::Moe {
                        Some(MoeVecs {
                            short_norm: host(w, &blk(b, names::SHORTCUT_NORM))?,
                            short_read: host(w, &blk(b, names::SHORTCUT_CONN_READ))?,
                            bias: host(w, &blk(b, names::EXP_PROBS_B))?,
                            latent_norm: host(w, &blk(b, names::FFN_LATENT_NORM))?,
                        })
                    } else {
                        None
                    },
                }),
            };
            vecs.push(Vecs {
                attn_norm: host(w, &blk(b, names::ATTN_NORM))?,
                attn_read: host(w, &blk(b, names::ATTN_CONN_READ))?,
                attn_write: host(w, &blk(b, names::ATTN_CONN_WRITE))?,
                attn_keep: host(w, &blk(b, names::ATTN_CONN_KEEP))?,
                ffn,
            });
            walk.push(Walk {
                moe: block.ffn == Ffn::Moe,
                ffn: block.ffn != Ffn::None,
                mixer_at: block.mixer_at,
                ffn_at: block.ffn_at,
            });
        }
        let sites: Vec<[String; 8]> = (0..blocks.len())
            .map(|b| {
                [
                    names::FFN_UP,
                    names::FFN_DOWN,
                    names::FFN_GATE_INP,
                    names::FFN_LATENT_DOWN,
                    names::FFN_UP_EXPS,
                    names::FFN_DOWN_EXPS,
                    names::FFN_LATENT_UP,
                    names::FFN_UP_SHEXP,
                ]
                .map(|s| blk(b, s))
            })
            .collect();
        let shexp_down: Vec<String> = (0..blocks.len())
            .map(|b| blk(b, names::FFN_DOWN_SHEXP))
            .collect();
        let block_ins: Vec<BlockIn<'_>> = vecs
            .iter()
            .enumerate()
            .map(|(b, v)| {
                let s = &sites[b];
                BlockIn {
                    attn_reader: ReaderIn {
                        read: &v.attn_read,
                        norm: &v.attn_norm,
                    },
                    attn_writer: WriterIn {
                        write: &v.attn_write,
                        keep: &v.attn_keep,
                    },
                    ffn: v.ffn.as_ref().map(|f| FfnIn {
                        reader: ReaderIn {
                            read: &f.read,
                            norm: &f.norm,
                        },
                        writer: WriterIn {
                            write: &f.write,
                            keep: &f.keep,
                        },
                        sites: match &f.moe {
                            None => FfnSites::Dense {
                                w: [&s[0], &s[1]],
                                ff: hp.dense_ff,
                            },
                            Some(m) => FfnSites::Moe(MoeSites {
                                shortcut: Some(ReaderIn {
                                    read: &m.short_read,
                                    norm: &m.short_norm,
                                }),
                                gate: &s[2],
                                bias: &m.bias,
                                down_proj: &s[3],
                                experts: [&s[4], &s[5]],
                                n_card: n_card.get(b).copied().unwrap_or(0),
                                norm: &m.latent_norm,
                                up_proj: &s[6],
                                shared: [&s[7], &shexp_down[b]],
                            }),
                        },
                    }),
                }
            })
            .collect();
        let out_read = host(w, &names::output_conn_read())?;
        let out_norm = host(w, &names::output_norm())?;
        let wide = WideSpec {
            dim: d,
            streams: hp.wide.streams,
            eps: hp.rms_eps,
            bf16: !hp.wide.fp32,
        };
        let moe = MoeSpec {
            latent: hp.moe.latent,
            expert_ff: hp.moe.ff,
            shared_ff: hp.moe.shared_ff,
            routed_scale: hp.moe.routed_scale,
            clamp_scale: hp.clamp_scale,
            eps: hp.rms_eps,
            space: card_space(hp.moe.bias_space),
        };
        let prog = Program::load(
            gpu,
            w,
            (wide, moe),
            &block_ins,
            ReaderIn {
                read: &out_read,
                norm: &out_norm,
            },
            (cap, joins),
        )?;
        let dims = Dims {
            dim: d,
            gdp: shape,
            gdp_eps: hp.rms_eps,
            gdp_floor: hp.gdp.decay_floor,
            attn_heads: hp.attn.n_head,
            index_heads: hp.attn.indexer.n_head,
            index_eps: hp.attn.indexer.eps,
            top_k: hp.attn.indexer.top_k,
        };
        let mut mixers = Mixers::new(gpu, dims, layers, (cap, ctx))?;
        let lens: Vec<usize> = mixers.copied().iter().map(|b| b.len()).collect();
        let ckpt = Checkpoints::sequence(gpu.context(), lens.clone(), ctx, seat::CHECKPOINT_EVERY)?;
        let at = WordsAt { cap };
        Ok(Body {
            prog,
            mixers,
            q38: Q38Kernels::load(gpu.context())?,
            stage: PinnedStage::new(gpu.context(), at.total())?,
            emb: DeviceBuffer::zeroed(stream, cap * d)?,
            emb_pos: DeviceBuffer::zeroed(stream, cap)?,
            emb_nk: DeviceBuffer::zeroed(stream, cap)?,
            walk,
            dim: d,
            eps: hp.rms_eps,
            held: 0,
            placed: None,
            expert_tys: Vec::new(),
            embed: None,
            branch: Branch::new(gpu.stream_handle())?,
            taps: None,
            hosted: None,
            timing: None,
            vheads: Vec::new(),
            verified: None,
            unkept: None,
            boundary_due: false,
            captured_heads: 0,
            skip_take_back: false,
            media: None,
            xs: StreamSide::default(),
            bulk: None,
            bulk_asked: false,
            draft: None,
            last_pass: (0, 0),
            ckpt,
            ckpt_lens: lens,
            ctx,
            skip_restore: false,
            who: None,
            skip_gdp: false,
            skip_draft: false,
        })
    }

    /// The model's width: the values of an embedding row.
    #[must_use]
    pub fn n_embd(&self) -> usize {
        self.dim
    }

    /// The image rows of the call about to run, or `None` after it ([`crate::media`]).
    pub(crate) fn set_media(&mut self, media: Option<crate::media::MediaStage>) {
        self.media = media;
    }

    /// Whether the embedding rows are looked up on the host and uploaded by [`Body::stage_pass`].
    pub fn host_embed(&self) -> bool {
        self.embed.is_some()
    }

    /// Rows a pass takes at most.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.mixers.cap()
    }

    /// The position the sequence state stands at.
    #[must_use]
    pub fn held(&self) -> u32 {
        self.held
    }

    /// A call of [`Body::prompt`] or [`Body::verify`] failed, having found the state at `held0`.
    /// Until [`Body::stage_pass`] has moved the position no launch has run (a context or position
    /// check, a row count, an id the embedding does not hold refuse before one): the state stands
    /// where it did and the next call goes on from it. Past that a launch may have written state the
    /// position does not stand on, and the next call is refused by name until a reset.
    fn poison_if_staged(&mut self, held0: u32) {
        let after = held_after_failure(self.held, held0);
        if after != self.held {
            self.held = after;
            self.verified = None;
        }
    }

    /// The block program (its taps; a gate's reads).
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.prog
    }

    /// Write the words of a pass of `ids` from position `pos` (one upload) and, where the
    /// embedding is the host's, the pass's embedding rows (one upload), refused by name off the
    /// position the state stands at or past the rows or positions. The state then stands at
    /// `pos + ids.len()`.
    pub fn stage_pass(
        &mut self,
        stream: &CudaStream,
        ids: &[u32],
        pos: u32,
    ) -> Result<(), GpuError> {
        if pos != self.held {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a pass at position {pos}; the state stands at {} (reset after a call that \
                     failed part-way)",
                    self.held
                ),
            ));
        }
        if let Some(d) = self.draft.as_mut() {
            d.note(ids);
        }
        if let Some(e) = self.embed.as_mut() {
            e.upload(stream, ids, &mut self.emb)?;
            // A host embedding's rows are complete here, so the call's image rows go over them now; a card
            // embedding's rows are looked up by the pass, which lays the image rows after its lookup.
            if let Some(media) = self.media.as_ref() {
                media.overlay(stream, &mut self.emb, pos, ids.len())?;
            }
        }
        self.verified = None;
        self.boundary_due = false;
        let len = WordsAt { cap: self.cap() }.total();
        let host = self.stage.host_mut()?;
        self.mixers.fill_words(ids, pos, &mut host[..len])?;
        self.stage
            .upload_into(stream, self.mixers.words_mut(), len)?;
        self.held = pos + ids.len() as u32;
        self.last_pass = (pos, ids.len());
        Ok(())
    }

    /// Enqueue the pass of `m` rows whose words [`Body::stage_pass`] wrote (module doc), and the
    /// head on its last row when `head` is given. Asynchronous; with no probe, allocation-free and
    /// capturable.
    pub fn enqueue_pass(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (head, m): (Option<&mut Head>, usize),
        mut probe: Option<&mut dyn Probe>,
    ) -> Result<(), GpuError> {
        let d = self.dim;
        let at = WordsAt { cap: self.cap() };
        // A host embedding's rows are the staged pass's ([`Body::stage_pass`]).
        if self.embed.is_none() {
            {
                let words = self.mixers.words();
                let ids = Window::<u32>::of(words, at.ids() * 4, m)?;
                let pos0 = Window::<u32>::of(words, at.pos0() * 4, 1)?;
                let mut y = bloomery_gpu::WindowMut::<f32>::of_mut(&mut self.emb, 0, m * d)?;
                let mut pos = bloomery_gpu::WindowMut::<u32>::of_mut(&mut self.emb_pos, 0, m)?;
                let mut nk = bloomery_gpu::WindowMut::<u32>::of_mut(&mut self.emb_nk, 0, m)?;
                self.q38.enqueue_embed_lookup(
                    gpu,
                    WHAT,
                    (w, &names::token_embd()),
                    EmbedIo {
                        ids: &ids,
                        pos0: &pos0,
                        first: 0,
                        width: d,
                        y: &mut y,
                        pos: &mut pos,
                        n_keys: &mut nk,
                    },
                )?;
            }
            if let Some(media) = self.media.as_ref() {
                media.overlay(gpu.stream(), &mut self.emb, self.held - m as u32, m)?;
            }
        }
        self.prog.begin(gpu, m)?;
        // The sublayer whose write the next boundary carries, and where its update stands.
        let mut pending: Option<(usize, Update)> = None;
        for b in 0..self.walk.len() {
            let wk = self.walk[b];
            self.prog
                .enqueue_front(gpu, w, b, (b == 0).then_some(&self.emb))?;
            if let (Some(p), Some((sub, upd))) = (probe.as_deref_mut(), pending.take()) {
                p.written(gpu, &self.prog, sub, upd)?;
            }
            if wk.moe {
                let sub = wk
                    .ffn_at
                    .ok_or_else(|| GpuError::shape(WHAT, "an E block's index"))?;
                if let Some(p) = probe.as_deref_mut() {
                    p.routed(gpu, &mut self.prog, b, sub)?;
                }
                self.prog.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
            }
            self.prog.enqueue_mixer(
                gpu,
                b,
                &mut MixerCall {
                    mixers: &mut self.mixers,
                    w,
                },
            )?;
            if wk.ffn {
                self.prog.enqueue_back(gpu, w, b)?;
                if let Some(p) = probe.as_deref_mut() {
                    p.written(gpu, &self.prog, wk.mixer_at, Update::Mixer)?;
                }
                if wk.moe {
                    self.prog.enqueue_join(gpu, w, b, None, N_EXPERT)?;
                }
                let sub = wk
                    .ffn_at
                    .ok_or_else(|| GpuError::shape(WHAT, "an FFN's index"))?;
                pending = Some((sub, if wk.moe { Update::Moe } else { Update::Dense }));
            } else {
                pending = Some((wk.mixer_at, Update::Mixer));
            }
        }
        self.prog.enqueue_readout(gpu)?;
        if let (Some(p), Some((sub, upd))) = (probe, pending.take()) {
            p.written(gpu, &self.prog, sub, upd)?;
        }
        if let Some(head) = head {
            dtod_2d(
                gpu.stream(),
                (self.prog.taps().readout, (m - 1) * d * 4),
                (head.input_mut(), 0),
                Pitched {
                    width: d * 4,
                    rows: 1,
                    dev_pitch: d * 4,
                    host_pitch: d * 4,
                },
            )?;
            head.enqueue(gpu, w)?;
        }
        Ok(())
    }

    /// The prompt `ids` from the model's position as passes of up to [`Body::cap`] rows, the head
    /// on the last row of the last; the argmax after it. A placed load's unit walks its blocks
    /// around the host tier's batch port ([`placed::walk_pass`]) inside one residency pass
    /// ([`prompt_pass`]); a load opened with passes of one row walks the prompt as steps, and so
    /// does a placed load's one id (the captured step is the walk of one row, and the only walk
    /// that reads the taps' forced routes). A prompt pass on taps armed forced is refused by name:
    /// it would take the router's routes where the gate asked for the forced ones. A call refused
    /// before its first pass (a prompt past the context) leaves the state where it was; one that
    /// fails part-way leaves it where no step continues from: the next call resets.
    pub fn prompt(model: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        const CALL: &str = "mistral5::Body::prompt";
        if ids.is_empty() {
            return Err(GpuError::shape(CALL, "a prompt of no id"));
        }
        let (at, rows) = (model.pos() as usize, model.ctx_max());
        let body = model.body_parts(CALL)?.2;
        let held0 = body.held;
        let steps = body.cap() == 1 || (ids.len() == 1 && body.embed.is_some());
        if !steps
            && body
                .taps
                .as_ref()
                .is_some_and(placed::PlacedTaps::is_forced)
        {
            return Err(GpuError::shape(
                CALL,
                format!(
                    "a prompt pass of {} ids on taps armed forced: the pass walk takes the router's routes, not the \
                     forced rows (walk the prompt as steps)",
                    ids.len()
                ),
            ));
        }
        if steps {
            let mut next = 0;
            for &id in ids {
                next = model.step(&[id])?;
            }
            return Ok(next);
        }
        let bulk = body.bulk_rows(ids.len());
        // The bulk passes take the front of the prompt alone: the whole is refused here, before they run.
        if bulk > 0 && at + ids.len() > rows {
            return Err(GpuError::shape(
                CALL,
                format!(
                    "a prompt of {} ids from position {at} ends past the resident cache's {rows} rows",
                    ids.len()
                ),
            ));
        }
        let token = if bulk > 0 {
            prompt_pass(model, |model| {
                let last = bulk == ids.len();
                let token = model.run_rows(bulk, CALL, |gpu, w, body, head, pos| {
                    body.run_bulk(gpu, w, (ids, bulk, pos), last.then_some(head))?;
                    Ok(last)
                })?;
                if last {
                    return Ok(token);
                }
                model.body_parts(CALL)?.2.settle_bulk()?;
                Body::run_units(model, &ids[bulk..])
            })
        } else if body.placed.is_some() {
            prompt_pass(model, |model| {
                let start = model.pos();
                let history = {
                    let (gpu, _, body) = model.body_parts(CALL)?;
                    body.stream_begin(gpu.stream(), ids.len(), start)?
                };
                let r = Body::run_units(model, ids);
                // The call's own error first: an end refused after a failed call is its echo.
                let (gpu, _, body) = model.body_parts(CALL)?;
                let ended = body.stream_end(gpu.stream(), r.is_ok() && !history);
                let v = r?;
                ended?;
                Ok(v)
            })
        } else {
            Body::run_units(model, ids)
        };
        if token.is_err() {
            let (_, _, body) = model.body_parts(CALL)?;
            body.poison_if_staged(held0);
        }
        token?.ok_or_else(|| GpuError::shape(CALL, "a prompt pass that read no token"))
    }

    /// `ids` as units of up to [`Body::cap`] rows through the card's pass, or a placed load's walk
    /// ([`placed::walk_pass`]), the head on the last unit's last row.
    fn run_units(model: &mut GpuModel<Body>, ids: &[u32]) -> Result<Option<u32>, GpuError> {
        const CALL: &str = "mistral5::Body::prompt";
        model.run_rows(ids.len(), CALL, |gpu, w, body, head, pos| {
            let cap = body.cap();
            let units = ids.len().div_ceil(cap);
            let mut head = Some(head);
            for (i, chunk) in ids.chunks(cap).enumerate() {
                let at = pos
                    + u32::try_from(i * cap)
                        .map_err(|_| GpuError::shape(CALL, "a unit past u32"))?;
                body.stage_pass(gpu.stream(), chunk, at)?;
                let h = if i + 1 == units { head.take() } else { None };
                match body.placed.take() {
                    Some(mut p) => {
                        let walked =
                            placed::walk_pass((gpu, w), body, &mut p, (chunk.len(), at, h));
                        body.placed = Some(p);
                        walked?;
                    }
                    None => body.enqueue_pass(gpu, w, (h, chunk.len()), None)?,
                }
                // The draft's cache rows of the unit (its last row waits for the next unit's first
                // id, or for the first draft).
                body.draft_prefill((gpu, w), chunk, at, ids.get((i + 1) * cap).copied())?;
            }
            Ok(true)
        })
    }

    /// The mixers' state (a gate's mutant of a dropped carry resets it between calls).
    pub fn mixers_mut(&mut self) -> &mut Mixers {
        &mut self.mixers
    }

    /// A gate's FAIL-first: with `skip` a take-back ([`Rollback`]) moves the position and leaves
    /// each GDP block's state where the verify left it (past every row), so the next pass reads
    /// the drafts it did not keep.
    pub fn skip_take_back(&mut self, skip: bool) {
        self.skip_take_back = skip;
    }

    /// Arm verifies of up to `rows` rows (2 ..= [`VERIFY_ROWS`], at most the passes' rows): each
    /// GDP block's room for `rows - 1` row states (`Mixers::arm_rows`). Load-time only, once and before the step's
    /// capture: a second call is refused by name, since the captured passes name the row states the first one made.
    pub fn arm_verify(&mut self, gpu: &Gpu, rows: usize) -> Result<(), GpuError> {
        if !self.vheads.is_empty() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "verifies of {rows} rows armed on a load already armed for {}: the captured \
                     passes name the first arming's row states",
                    self.vheads.len() - 1
                ),
            ));
        }
        if !(2..=VERIFY_ROWS).contains(&rows) || rows > self.cap() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "verifies of {rows} rows: 2 ..= {} (passes of {} rows)",
                    VERIFY_ROWS.min(self.cap()),
                    self.cap()
                ),
            ));
        }
        self.mixers.arm_rows(gpu, rows - 1)?;
        self.vheads.resize_with(rows + 1, || None);
        Ok(())
    }

    /// Make the heads of verifies of 2 ..= `rows` rows over `w`'s head now, not at their first
    /// verify (a drafted decode's load: the step makes nothing). After [`Body::arm_verify`] of
    /// `rows` rows or more. Nothing where a verify is a captured pass, whose heads its capture
    /// makes ([`Body::capture_verifies`]). Load-time only.
    pub fn arm_verify_heads(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        rows: usize,
    ) -> Result<(), GpuError> {
        if self.captures_verify() {
            return Ok(());
        }
        if rows < 2 || rows >= self.vheads.len() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "verify heads of 2 ..= {rows} rows; the verifies are armed for {}",
                    self.vheads.len().saturating_sub(1)
                ),
            ));
        }
        for m in 2..=rows {
            if self.vheads[m].is_none() {
                self.vheads[m] = Some(Head::with_norm(gpu, w, self.eps, m, self.head_norm())?);
            }
        }
        Ok(())
    }

    /// The card bytes of the verify heads ([`Body::arm_verify`]): the body's own, and what the
    /// captured verifies made on the model ([`Body::capture_verifies`]).
    #[must_use]
    pub fn verify_head_bytes(&self) -> usize {
        let own: usize = self.vheads.iter().flatten().map(Head::resident_bytes).sum();
        own + self.captured_heads
    }

    /// Whether a take-back to `pos` reads the last verify's row states: past its first row and
    /// short of the position the state stands at, which lies within its rows, with no pass since
    /// (every pass clears it, [`Body::stage_pass`]).
    #[must_use]
    pub fn verify_keeps(&self, pos: u32) -> bool {
        self.verified.is_some_and(|v| {
            pos > v.pos0 && pos < self.held && self.held as usize <= v.pos0 as usize + v.m
        })
    }

    /// Whether a verify runs as a captured pass ([`Rows`]): where the pass's launches name no
    /// position (a card embedding's image rows are laid at one) and, on a placed load, the host
    /// boundary holds a verify's rows and no taps are armed (they hold one row).
    fn captures_verify(&self) -> bool {
        match self.placed.as_ref() {
            Some(p) => p.hybrid().boundary().layout().cols() > 1 && self.taps.is_none(),
            None => self.embed.is_some() || self.media.is_none(),
        }
    }

    /// Capture the verifies of 2 ..= the armed rows and make their heads now, not at their first
    /// verify. Nothing where a verify is no captured pass. After [`Body::arm_verify`]; load-time
    /// only.
    pub fn capture_verifies(model: &mut GpuModel<Body>) -> Result<(), GpuError> {
        const CALL: &str = "mistral5::Body::capture_verifies";
        let body = model.body_parts(CALL)?.2;
        if !body.captures_verify() {
            return Ok(());
        }
        let rows = body.vheads.len();
        let before = model.resident_bytes();
        for m in 2..rows {
            match m {
                2 => model.capture_rows::<2>(),
                3 => model.capture_rows::<3>(),
                4 => model.capture_rows::<4>(),
                5 => model.capture_rows::<5>(),
                6 => model.capture_rows::<6>(),
                7 => model.capture_rows::<7>(),
                8 => model.capture_rows::<8>(),
                _ => return Err(past_rows(CALL, m)),
            }?;
        }
        let made = model.resident_bytes().saturating_sub(before);
        model.body_parts(CALL)?.2.captured_heads += made;
        Ok(())
    }

    /// The draft's verify (module doc): the rows `ids` (`[last, draft…]`, 2 ..= the armed rows)
    /// from the model's position as one pass, the head on every row; row `r`'s argmax is the
    /// model's next id after `ids[..=r]`. The model then stands past every row; the caller takes
    /// it back to the rows the draft earned (`GpuModel::rollback`). On a placed load the verify is one
    /// captured pass and its take-back tells the residency rule the rows it kept; only a load with
    /// taps armed walks it around the host tier's batch port, as a prompt's pass. A call refused
    /// before its pass (a verify past the context) leaves the state where it was; one that fails
    /// part-way leaves it where no step continues from: the next call resets.
    pub fn verify(model: &mut GpuModel<Body>, ids: &[u32]) -> Result<Vec<u32>, GpuError> {
        const CALL: &str = "mistral5::Body::verify";
        let m = ids.len();
        let body = model.body_parts(CALL)?.2;
        if m < 2 || m >= body.vheads.len() {
            return Err(GpuError::shape(
                CALL,
                format!(
                    "a verify of {m} rows: 2 ..= {} (Body::arm_verify)",
                    body.vheads.len().saturating_sub(1)
                ),
            ));
        }
        let (placed, held0) = (body.placed.is_some(), body.held);
        if body.captures_verify() {
            let out = with_rows(model, ids, CALL);
            if out.is_err() {
                let (_, _, body) = model.body_parts(CALL)?;
                body.poison_if_staged(held0);
            }
            return out;
        }
        // One verify serves a placed load, the captured one: its kept rows reach the residency rule
        // (`rollback_on`), and a second arm that counted none would move other experts, so other ids.
        // Taps are a gate's, and their verify keeps no row.
        if placed && body.taps.is_none() {
            return Err(GpuError::State {
                what: CALL,
                missing: "a host boundary of the verify's rows (a placed load opened for drafts)",
            });
        }
        let mut out = Vec::new();
        let mut run = |model: &mut GpuModel<Body>| {
            model.run_rows(m, CALL, |gpu, w, body, _head, pos| {
                body.stage_pass(gpu.stream(), ids, pos)?;
                body.mixers.set_keep(m - 1)?;
                let walked = match body.placed.take() {
                    Some(mut p) => {
                        let walked = placed::walk_pass((gpu, w), body, &mut p, (m, pos, None));
                        body.placed = Some(p);
                        walked
                    }
                    None => body.enqueue_pass(gpu, w, (None, m), None),
                };
                body.mixers.set_keep(0)?;
                walked?;
                let mut head = match body.vheads[m].take() {
                    Some(h) => h,
                    None => Head::with_norm(gpu, w, body.eps, m, body.head_norm())?,
                };
                let d = body.dim;
                let read = dtod_2d(
                    gpu.stream(),
                    (body.prog.taps().readout, 0),
                    (head.input_mut(), 0),
                    Pitched {
                        width: d * 4,
                        rows: m,
                        dev_pitch: d * 4,
                        host_pitch: d * 4,
                    },
                )
                .and_then(|()| head.enqueue(gpu, w))
                .and_then(|()| head.tokens(gpu));
                body.vheads[m] = Some(head);
                out = read?;
                body.verified = Some(Verified { pos0: pos, m });
                Ok(false)
            })
        };
        let ran = if placed {
            prompt_pass(model, run)
        } else {
            run(model)
        };
        if ran.is_err() {
            let (_, _, body) = model.body_parts(CALL)?;
            body.poison_if_staged(held0);
        }
        ran?;
        if out.len() != m {
            return Err(GpuError::shape(
                CALL,
                format!("the head read {} ids for {m} rows", out.len()),
            ));
        }
        Ok(out)
    }
}

/// A verify of `m` rows past the captured widths.
fn past_rows(call: &'static str, m: usize) -> GpuError {
    GpuError::shape(call, format!("a verify of {m} rows: 2 ..= {VERIFY_ROWS}"))
}

/// The captured verify of `ids` ([`GpuModel::step_rows`] at their count).
fn with_rows(
    model: &mut GpuModel<Body>,
    ids: &[u32],
    call: &'static str,
) -> Result<Vec<u32>, GpuError> {
    fn run<const M: usize>(
        model: &mut GpuModel<Body>,
        ids: &[u32],
        call: &'static str,
    ) -> Result<Vec<u32>, GpuError> {
        let rows = <[u32; M]>::try_from(ids).map_err(|_| past_rows(call, ids.len()))?;
        Ok(model.step_rows::<M>(rows)?.to_vec())
    }
    match ids.len() {
        2 => run::<2>(model, ids, call),
        3 => run::<3>(model, ids, call),
        4 => run::<4>(model, ids, call),
        5 => run::<5>(model, ids, call),
        6 => run::<6>(model, ids, call),
        7 => run::<7>(model, ids, call),
        8 => run::<8>(model, ids, call),
        m => Err(past_rows(call, m)),
    }
}

impl Rows for Body {
    const MAX_ROWS: usize = VERIFY_ROWS;
    /// Unread: the pass's chain is its rows' ([`Rows::chain_of`]).
    const CHAIN: Chain = Chain::Step;
    const HEADS: RowHeads = RowHeads::One;

    /// One go a hosted block, its image the pass's rows as columns.
    fn chain_of(m: usize) -> Chain {
        Chain::Cols(m)
    }

    /// The pass's words, one upload; refused by name off the position the state stands at.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        self.stage_pass(stream, tokens, pos)?;
        let verified = Verified {
            pos0: pos,
            m: tokens.len(),
        };
        self.verified = Some(verified);
        self.unkept = self.placed.is_some().then_some(verified);
        Ok(())
    }

    /// The pass into the one head of its rows, each GDP block keeping the state of every row but
    /// the last ([`Rollback`]).
    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        let [head] = heads else {
            return Err(GpuError::shape(
                WHAT,
                format!("a verify into {} heads: one of its rows", heads.len()),
            ));
        };
        let m = head.m();
        self.mixers.set_keep(m - 1)?;
        let walked = match self.placed.take() {
            Some(mut p) => {
                let walked = placed::step(gpu, w, self, &mut p, (head, m));
                self.placed = Some(p);
                walked
            }
            None => self.enqueue_pass(gpu, w, (None, m), None).and_then(|()| {
                let row = self.dim * 4;
                dtod_2d(
                    gpu.stream(),
                    (self.prog.taps().readout, 0),
                    (head.input_mut(), 0),
                    Pitched {
                        width: row,
                        rows: m,
                        dev_pitch: row,
                        host_pitch: row,
                    },
                )?;
                head.enqueue(gpu, w)
            }),
        };
        self.mixers.set_keep(0)?;
        walked
    }
}

impl Rollback for Body {
    /// Refused by name: a take-back copies row states on the card ([`Rollback::rollback_on`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        Err(GpuError::shape(
            WHAT,
            format!("a take-back to {pos} needs the card: GpuModel::rollback runs rollback_on"),
        ))
    }

    /// Take the positions from `pos` on back: nothing at the position the state stands at; past
    /// the start of the last verify and short of where the state stands (no pass since: a
    /// take-back inside it leaves its row states, so a later one may take back further), each GDP
    /// block's state becomes its row state of row `pos - pos0 - 1` and the position `pos`
    /// ([`Body::verify_keeps`]); anywhere else, the cut to a checkpoint or the empty model
    /// ([`seat`], copied back here). The rows a captured verify keeps on a placed load are said here
    /// (its residency pass counts them), so every verify is followed by its take-back, also one that
    /// keeps every row. Any other position is refused by name (the recurrent state
    /// holds no other).
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        if let (Some(v), Some(p)) = (self.unkept.take(), self.placed.as_mut()) {
            let kept = (pos.saturating_sub(v.pos0) as usize).min(v.m);
            p.keep_rows(KeptRows::prefix(kept), PassKind::Pair)?;
            self.boundary_due = true;
        }
        if pos == self.held {
            return Ok(());
        }
        if !self.verify_keeps(pos) {
            return self.cut_on(gpu, pos);
        }
        let Some(v) = self.verified else {
            return self.cut_on(gpu, pos);
        };
        if !self.skip_take_back {
            self.mixers.rollback(gpu, (pos - v.pos0 - 1) as usize)?;
        }
        self.held = pos;
        Ok(())
    }
}

impl ChainBody for Body {
    type Input = StepIn;
    type Host = PlacedHost;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::Mistral5
    }

    fn capture_seq(&mut self, gpu: &Gpu, w: &Weights) -> Result<usize, GpuError> {
        self.capture_drafts(gpu, w)
    }

    /// The step at `pos`; a position past the state is refused by name.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepIn, GpuError> {
        if pos as usize >= self.mixers.ctx() {
            return Err(GpuError::shape(
                WHAT,
                format!("a step at position {pos} in state of {}", self.mixers.ctx()),
            ));
        }
        Ok(StepIn { token, pos })
    }

    /// The step's words, one upload; refused by name off the position the state stands at.
    fn refresh(&mut self, stream: &CudaStream, input: &StepIn) -> Result<(), GpuError> {
        self.stage_pass(stream, &[input.token], input.pos)
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        match self.placed.take() {
            Some(mut p) => {
                let walked = placed::step(gpu, w, self, &mut p, (head, 1));
                self.placed = Some(p);
                walked
            }
            None => self.enqueue_pass(gpu, w, (Some(head), 1), None),
        }
    }

    /// The GDP rings, states and lanes zeroed and the position to 0. The attention caches need
    /// nothing: a pass reads only rows below its live count, which the sequence wrote.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.mixers.reset(gpu)?;
        self.ckpt.clear();
        self.verified = None;
        self.unkept = None;
        self.boundary_due = false;
        if let Some(p) = self.placed.as_mut() {
            p.reset(gpu.stream())?;
        }
        self.held = 0;
        Ok(())
    }

    /// `norm_eps`: every norm's, the final one included (the readout applies it).
    fn head_eps(&self) -> f32 {
        self.eps
    }

    /// The readout's last launch is the final norm: the head projects its rows as they are.
    fn head_norm(&self) -> HeadNorm {
        HeadNorm::Mixed
    }

    fn resident_bytes(&self) -> usize {
        self.prog.bytes()
            + self.mixers.bytes()
            + self.emb.num_bytes()
            + self.emb_pos.num_bytes()
            + self.emb_nk.num_bytes()
            + self.placed.as_ref().map_or(0, PlacedHost::device_bytes)
            + self.draft.as_ref().map_or(0, draft::Draft::bytes)
            + self.bulk_bytes().0
    }

    fn layers(&self) -> Range<usize> {
        0..self.walk.len()
    }

    fn host(&mut self) -> Option<&mut PlacedHost> {
        self.placed.as_mut()
    }
}

/// One resident sequence's mixer stores, position, checkpoints, and verify state.
pub struct Seq {
    mixers: crate::mixer::MixersSeq,
    held: u32,
    ckpt: Checkpoints,
    verified: Option<Verified>,
    last_pass: (u32, usize),
}

impl bloomery_gpu::model::Slots for Body {
    type Seq = Seq;

    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        let need = self.mixers.store_bytes();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(GpuError::shape(
                WHAT,
                format!("sequence needs {need} store bytes, card has {free}"),
            ));
        }
        let mixers = self.mixers.new_seq(gpu)?;
        let ckpt = Checkpoints::sequence(
            gpu.context(),
            self.ckpt_lens.clone(),
            self.ctx,
            seat::CHECKPOINT_EVERY,
        )?;
        Ok(Seq {
            mixers,
            held: 0,
            ckpt,
            verified: None,
            last_pass: (0, 0),
        })
    }

    fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        self.mixers.swap_seq(&mut seq.mixers)?;
        std::mem::swap(&mut self.held, &mut seq.held);
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        std::mem::swap(&mut self.verified, &mut seq.verified);
        std::mem::swap(&mut self.last_pass, &mut seq.last_pass);
        Ok(())
    }

    fn seq_bytes(&self) -> usize {
        self.mixers.store_bytes()
    }
}

/// The position a failed call leaves, `held` where it stopped, `held0` where it found the state:
/// unmoved while no pass was staged (a refusal before any launch), [`u32::MAX`] once one was.
fn held_after_failure(held: u32, held0: u32) -> u32 {
    if held == held0 { held } else { u32::MAX }
}

#[cfg(test)]
mod tests {
    use super::held_after_failure;

    /// A call refused before its first pass leaves the position where it found it, one that failed
    /// after a pass was staged (a unit of rows, a verify's rows) poisons it, and a state already
    /// poisoned stays so. The card's side is `gate_mistral5_body`'s refusal clauses.
    /// Mutant: the poison unconditional (the position moved to [`u32::MAX`] on any refusal).
    #[test]
    fn only_a_call_that_staged_a_pass_poisons_the_position() {
        assert_eq!(held_after_failure(8, 8), 8, "refused before any pass");
        assert_eq!(held_after_failure(0, 0), 0);
        assert_eq!(held_after_failure(136, 8), u32::MAX, "one unit staged");
        assert_eq!(
            held_after_failure(10, 8),
            u32::MAX,
            "a verify's rows staged"
        );
        assert_eq!(held_after_failure(u32::MAX, u32::MAX), u32::MAX);
    }
}
