//! The whole-card load of a Hy4-flash file and the state one decode step reads and writes: the
//! layers' sites, the stores by layer kind, the step's buffers and words, the host side of the
//! embedding and the engram rows, and the gate's taps.
//!
//! The stores, by layer kind:
//! - a sparse (DSA) layer keeps a 576-wide f16 row `[k_rope | latent]` for every position in a
//!   room ([`bloomery_gpu::RoomTensor`]: the pages the sequence reaches are backed, on the card or,
//!   by the plan's `BLOOMERY_KV_HOST` word, on the host; [`crate::rooms`]), the k-pool selector's
//!   index rows (`[value | gate]`, 256 f16 a position) in a ring of
//!   [`crate::batch::INDEX_RING`] positions (the most a prompt batch's launch appends, and a pool),
//!   its pooled keys (128 f16 a pool of four), its scores and its list of picked rows;
//! - a window (SWA) layer keeps a ring of `W` 576-wide rows, position `p` at slot `p % W`.
//!
//! A cut back to an earlier position goes to a checkpoint ([`Body::cut`]): a window layer's ring and
//! a sparse layer's index ring hold the rows of the positions after the cut over those of the
//! positions it keeps, and the engram history is a host value that moved on with every token, so
//! a checkpoint copies the rings to a host slot ([`Checkpoints`], by the common owner) and clones
//! the history beside it ([`Points`]). The cache rows and the pooled keys are by position: the
//! positions after a cut write them again.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::arch::hybrid::{Acts, GqaCx, Site};
use bloomery_gpu::card_leg::{CardLeg, LegBufs, LegShape, LegStacks};
use bloomery_gpu::checkpoint::{Checkpoints, Closing, Marked};
use bloomery_gpu::dspark::w4a16::{RowInto, bf16_round};
use bloomery_gpu::engram_delta::EngramDeltaKernels;
use bloomery_gpu::flash::{FlashKernels, partials_ms_len, partials_v_len, window_partials_lens};
use bloomery_gpu::flash_chunk::{FlashChunkKernels, ROWS};
use bloomery_gpu::flash_gqa::FlashGqaKernels;
use bloomery_gpu::fused::FusedKernels;
use bloomery_gpu::gemm::{GateUpKernels, Gemm32Kernels};
use bloomery_gpu::hc_ident::{HC, HcIdentKernels, MIX};
use bloomery_gpu::hc_turn::HcTurnKernels;
use bloomery_gpu::head::Head;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::stream_side::StreamSide;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::swap_source::{ResidencySpec, hosted_stacks};
use bloomery_gpu::hybrid::{Chain, Hybrid, SlotMap};
use bloomery_gpu::kpool::KpoolKernels;
use bloomery_gpu::latent::{INDEX_HEAD, INDEX_ROW, LatentKernels, POOL};
use bloomery_gpu::linear::out_gate::{OutGateKernels, OutGateQuantKernels};
use bloomery_gpu::model::{
    ChainBody, HostServed, Resident, Rollback, Slots, StepKernels, refuse_reserve_past, stage_run,
};
use bloomery_gpu::qsa::QsaKernels;
use bloomery_gpu::rope_table::{Direction, RopeRows, RopeSpec, RopeTable};
use bloomery_gpu::route_body::sigmoid_512_16;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::rows::RowRead;
use bloomery_gpu::site::{ByNameKernels, SiteTy};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    Branch, DeviceTensor, GiveBackState, GivePhases, Gpu, GpuError, GpuModel, KvBackings,
    RoomTensor, WindowMut,
};
use bloomery_levers::HostCfg;
use cuda_core::{CudaStream, DeviceBuffer};
use engram::hash::{Hash, History};
use gguf::{GgmlType, Split};
use model::arch::Arch;
use model::arch::hy4::hparams::Hparams;
use model::arch::hy4::names;
use model::arch::hy4::place::{CACHE_ROWS, PlanInputs};
use model::arch::hy4::roles;
use model::arch::hy4::table::TableRows;
use model::arch::place_hybrid;
use model::placement::Plan;
use model::placement::kernels::DownForms;
use runtime::layer::hosted;
use runtime::seqstate::{Kept, Take};
use runtime::stores::PosBuf;

use crate::batch::rows::{MAX_ROWS, RowsPass};
use crate::batch::{BulkPrompt, PassShape, PlacedPass};
use crate::draft_tap::DraftTap;
use crate::placed::{LOAD_ROWS, Open, Placed};

/// What the refusals of this file name.
pub(crate) const WHAT: &str = "hy4::Body";

/// The spacing of a prompt call's inner checkpoints: none. A call takes a checkpoint at its start
/// and at its end ([`Checkpoints::marks`]), so a sequence holds the two newest points
/// ([`Price::budget`](runtime::seqstate::Price::budget) of a ledger with no spacing: two slots,
/// whatever the context). A request that extends the last call's prompt returns to its end.
pub const CHECKPOINT_EVERY: u32 = 0;

// The rings are lent to the checkpoints as the f32 words of their f16 rows.
const _: () = assert!(ROW.is_multiple_of(2) && INDEX_ROW.is_multiple_of(2));

/// The router instance: the file's 512 experts and its top 16 (the fixture keeps both).
pub(crate) type Router = sigmoid_512_16::RouterKernels;

/// The router's output for one token.
pub(crate) type RouteOut = <Router as RouterEntry>::Out;

/// The rotated values of a query head and of a cache row (`rope.dimension_count`).
pub(crate) const ROPE: usize = 64;
/// The latent width of a cache row (`attention.kv_lora_rank`), the flash's value width.
pub(crate) const LATENT: usize = 512;
/// A cache row: the rotated part, then the latent.
pub(crate) const ROW: usize = ROPE + LATENT;
/// Values in one engram table row (`embedding_length_per_layer_input`).
pub(crate) const ENGRAM_W: usize = 96;
/// The most engram rows one read of the table takes ([`RowRead`]'s buffers): a decode step's rows are
/// one read, a prompt call's a run of them, each asked for while the one before it is decoded.
pub(crate) const ENGRAM_READ: usize = 1 << 16;
/// The most rows of every site together a walk reads at once instead of a site at a time: under what
/// the reader splits over its threads (1,024 rows a thread), so the calling thread reads them, and no
/// more than a verify's (8 rows of 4 sites' 16 columns are 512).
pub(crate) const ENGRAM_ONE_READ: usize = 1 << 10;
/// The engram path's norm epsilon: the reference's RMSNorm with eps unset (fp32's epsilon).
pub(crate) const ENGRAM_EPS: f32 = bloomery_gpu::engram_delta::EPS;

/// The stages of a layer the taps copy, in their slot order; each slot holds the four streams'
/// width, a narrower stage its first `hidden` values. The names are the reference graph's
/// `cb()` names (`<stage>-<layer>`); `engram_out` is written on an engram site only.
pub const TAP_STAGES: [&str; 7] = [
    "engram_out",
    "attn_norm",
    "attn_out",
    "hc_attn_out",
    "ffn_norm",
    "ffn_out",
    "l_out",
];

/// The dense sites' file types the step's projections take.
const DENSE: &[SiteTy] = &[
    SiteTy::Q8_0,
    SiteTy::Q6K,
    SiteTy::Q5K,
    SiteTy::Q4K,
    SiteTy::Bf16,
];
/// The indexer's head weights: F32 in the file.
const F32: &[SiteTy] = &[SiteTy::F32];

/// The model's widths, from the file's header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) hidden: usize,
    pub(crate) eps: f32,
    pub(crate) q_lora: usize,
    /// A query head's values before the absorption: nope, then rope.
    pub(crate) head_k: usize,
    pub(crate) nope: usize,
    pub(crate) head_v: usize,
    /// The widest layer's heads (the window layers').
    pub(crate) max_heads: usize,
    /// The widest sparse layer's heads.
    pub(crate) sparse_heads: usize,
    /// The window layers' ring rows (`attention.sliding_window`).
    pub(crate) window: usize,
    /// A sparse layer's list width (`attention.indexer.top_k`) and the pools it keeps beside its
    /// own (`top_k / kpool − 1`).
    pub(crate) top_k: usize,
    pub(crate) kept: usize,
    pub(crate) idx_heads: usize,
    pub(crate) hc_eps: f32,
    pub(crate) hc_mag: f32,
    pub(crate) latent: usize,
    pub(crate) expert_ff: usize,
    pub(crate) weights_scale: f32,
    pub(crate) ctx: usize,
}

impl Shape {
    /// `hp`'s widths at `ctx` positions; a width the composed kernels are not built for is refused
    /// by name (each is an architecture fact of the released file).
    pub(crate) fn of(hp: &Hparams, ctx: usize) -> Result<Shape, GpuError> {
        let m = &hp.mla;
        let fixed = [
            ("rope.dimension_count", m.pe, ROPE),
            ("attention.kv_lora_rank", m.kv_lora, LATENT),
            ("attention.indexer.key_length", hp.indexer.d, INDEX_HEAD),
            ("attention.indexer.kpool", hp.indexer.kpool, POOL),
            ("hc.streams", hp.hc.streams, HC),
        ];
        for (key, have, want) in fixed {
            if have != want {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{key} is {have}; this body is built for {want}"),
                ));
            }
        }
        if let Some(h) = hp.heads.iter().find(|h| !h.is_multiple_of(ROWS)) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "attention.head_count is {h}; the prompt's attention takes heads in blocks of {ROWS}"
                ),
            ));
        }
        let top_k = hp.indexer.top_k;
        if m.head_k <= m.pe || top_k < 2 * POOL || !top_k.is_multiple_of(POOL) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a query head of {} values over {} rotated, a top-k of {top_k}",
                    m.head_k, m.pe
                ),
            ));
        }
        if hp.experts.n_expert != Router::N_EXPERT || hp.experts.n_used != Router::N_USED {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} experts, the top {}; the router is built for {} and {}",
                    hp.experts.n_expert,
                    hp.experts.n_used,
                    Router::N_EXPERT,
                    Router::N_USED
                ),
            ));
        }
        Ok(Shape {
            hidden: hp.n_embd,
            eps: hp.rms_eps,
            q_lora: m.q_lora,
            head_k: m.head_k,
            nope: m.head_k - m.pe,
            head_v: m.head_v,
            max_heads: hp.heads.iter().copied().max().unwrap_or(0),
            sparse_heads: (0..hp.n_layer)
                .filter(|&l| hp.dsa(l))
                .map(|l| hp.heads(l))
                .max()
                .unwrap_or(0),
            window: hp.window,
            top_k,
            kept: top_k / POOL - 1,
            idx_heads: hp.indexer.heads,
            hc_eps: hp.hc.eps,
            hc_mag: hp.hc.magnitude,
            latent: hp.latent,
            expert_ff: hp.experts.ff,
            weights_scale: hp.experts.weights_scale,
            ctx,
        })
    }

    /// The flash's scale: `1/√(nope + rope)`.
    pub(crate) fn kq_scale(&self) -> f32 {
        1.0 / (self.head_k as f32).sqrt()
    }
}

/// A sparse layer's indexer sites.
pub(crate) struct IdxSites {
    /// `indexer.attn_q_b`: the query off the q residual, `heads × 128`.
    pub(crate) q_b: Site,
    /// `indexer.attn_k`: the raw token key off the normed row.
    pub(crate) k: Site,
    /// `indexer.proj`: the heads' weights off the normed row (F32).
    pub(crate) proj: Site,
}

/// A SiLU-gated block's three sites and its width.
pub(crate) struct Glu {
    pub(crate) gate: Site,
    pub(crate) up: Site,
    pub(crate) down: Site,
    pub(crate) ff: usize,
}

impl Glu {
    fn sites(&self) -> [&Site; 3] {
        [&self.gate, &self.up, &self.down]
    }
}

/// A layer's feed-forward block.
pub(crate) enum Ffn {
    /// The dense lead's SiLU block.
    Dense(Glu),
    /// The routed block: the latent pair, the stacks' names, the shared SiLU expert.
    Routed {
        down_lat: Site,
        up_lat: Site,
        stacks: [String; 3],
        shared: Glu,
        /// The routed experts' gate-first clamp (`swiglu_clamp_exp`).
        clamp: f32,
    },
}

/// One layer's sites and facts.
pub(crate) struct Layer {
    pub(crate) dsa: bool,
    pub(crate) heads: usize,
    pub(crate) q_a: Site,
    pub(crate) q_b: Site,
    pub(crate) kv_a: Site,
    pub(crate) gate: Site,
    pub(crate) wo: Site,
    pub(crate) idx: Option<IdxSites>,
    pub(crate) ffn: Ffn,
    /// The engram site's index among the sites and its `engram_kv` site, on a site layer.
    pub(crate) engram: Option<(usize, Site)>,
}

/// A layer's stores.
pub(crate) enum Store {
    Dsa(Box<Sparse>),
    Swa { ring: DeviceTensor<u16> },
}

/// A sparse layer's stores: the cache row of every position (a room), the selector's index ring,
/// pool plane and scores, and the list it hands the flash.
pub(crate) struct Sparse {
    pub(crate) cache: RoomTensor<u16>,
    pub(crate) index: DeviceTensor<u16>,
    pub(crate) pooled: DeviceTensor<u16>,
    pub(crate) scores: DeviceBuffer<f32>,
    pub(crate) list: DeviceBuffer<u32>,
    pub(crate) n_sel: DeviceBuffer<u32>,
}

/// The kernels the step launches beside the `Gpu`'s own.
pub(crate) struct Kernels {
    /// The K-quant sites' gemvs and the copy that turns a row-major one's rows token-major.
    pub(crate) by_name: ByNameKernels,
    pub(crate) g32: Gemm32Kernels,
    pub(crate) flash_gqa: FlashGqaKernels,
    pub(crate) step: StepKernels,
    pub(crate) fused: FusedKernels,
    pub(crate) flash: FlashKernels,
    /// A prompt chunk's attention, whole rows a block.
    pub(crate) flash_chunk: FlashChunkKernels,
    pub(crate) latent: LatentKernels,
    pub(crate) kpool: KpoolKernels,
    pub(crate) qsa: QsaKernels,
    pub(crate) out_gate: OutGateKernels,
    pub(crate) gate_quant: OutGateQuantKernels,
    /// The routed gate and up with the down's activations, in one launch.
    pub(crate) gate_up: GateUpKernels,
    pub(crate) hc: HcIdentKernels,
    /// A sub-layer's end and the next one's start in one launch, the prompt batch's.
    pub(crate) turn: HcTurnKernels,
    pub(crate) engram: EngramDeltaKernels,
    pub(crate) router: Router,
    pub(crate) leg: CardLeg,
}

/// The step's device buffers, one row each.
pub(crate) struct Scratch {
    /// The four streams, ping-ponged: each write goes to the other buffer.
    pub(crate) hs: [DeviceBuffer<f32>; 2],
    pub(crate) mix: DeviceBuffer<f32>,
    pub(crate) y: DeviceBuffer<f32>,
    pub(crate) xn: DeviceBuffer<f32>,
    pub(crate) qa: DeviceBuffer<f32>,
    pub(crate) qr: DeviceBuffer<f32>,
    pub(crate) q: DeviceBuffer<f32>,
    pub(crate) q_rope: DeviceBuffer<f32>,
    pub(crate) q_cur: DeviceBuffer<f32>,
    pub(crate) kv_a: DeviceBuffer<f32>,
    pub(crate) kv_s: DeviceBuffer<f32>,
    pub(crate) kvr: DeviceBuffer<f32>,
    pub(crate) iq: DeviceBuffer<f32>,
    pub(crate) ik: DeviceBuffer<f32>,
    pub(crate) wi: DeviceBuffer<f32>,
    pub(crate) part_v: DeviceBuffer<f32>,
    pub(crate) part_ms: DeviceBuffer<f32>,
    pub(crate) att: DeviceBuffer<f32>,
    pub(crate) av: DeviceBuffer<f32>,
    pub(crate) g: DeviceBuffer<f32>,
    pub(crate) gated: DeviceBuffer<f32>,
    pub(crate) o: DeviceBuffer<f32>,
    pub(crate) out: DeviceBuffer<f32>,
    pub(crate) fg: DeviceBuffer<f32>,
    pub(crate) fu: DeviceBuffer<f32>,
    pub(crate) fa: DeviceBuffer<f32>,
    pub(crate) lat: DeviceBuffer<f32>,
    pub(crate) routed: DeviceBuffer<f32>,
    pub(crate) lat_up: DeviceBuffer<f32>,
    pub(crate) shared: DeviceBuffer<f32>,
    pub(crate) f: DeviceBuffer<f32>,
    pub(crate) leg: LegBufs,
    /// The gather tables of the rotated query parts: head `h`'s value `j` from `q_rope`'s
    /// `h·head_k + nope + j` to `q_cur`'s `h·ROW + j`.
    pub(crate) rope_src: DeviceBuffer<u32>,
    pub(crate) rope_dst: DeviceBuffer<u32>,
    /// The engram path's buffers (one site at a time) and the key norm's unit gain.
    pub(crate) e_norm: DeviceBuffer<f32>,
    pub(crate) e_kv: DeviceBuffer<f32>,
    pub(crate) e_kn: DeviceBuffer<f32>,
    pub(crate) e_gate: DeviceBuffer<f32>,
    pub(crate) e_ones: DeviceBuffer<f32>,
}

/// The stream an integrated device's step runs the output gate's projection on beside the query's
/// chain, and the shared expert beside the routed ones: behind the chain, whose blocks the card
/// places first ([`Branch::behind`]). It has quantized forms of its own, since the chain's
/// projections of the same row write theirs.
pub(crate) struct Side {
    pub(crate) branch: Branch,
    pub(crate) acts: Acts,
}

/// The engram table: how its rows lie in the file, and their reader, which asks the drive for a
/// read's pages together and not one fault at a time.
pub(crate) struct EngramTable {
    pub(crate) lay: TableRows,
    pub(crate) read: RowRead,
    /// The drive the table lies on and the advice its pages took, in a load line's words.
    drive: String,
}

/// The step's words and rows the host writes before every eager enqueue or replay
/// ([`ChainBody::refresh`]).
pub(crate) struct Words {
    /// The position, its window slot, the live key count.
    pub(crate) pos: DeviceBuffer<u32>,
    pub(crate) ring_pos: DeviceBuffer<u32>,
    pub(crate) n_keys: DeviceBuffer<u32>,
    /// The position's cos/sin rows of the sparse and the window rope.
    pub(crate) cs_dsa: DeviceBuffer<f32>,
    pub(crate) cs_swa: DeviceBuffer<f32>,
    /// Each engram site's gathered rows (`cols × 96`) and its mask (`cols`).
    pub(crate) e_rows: Vec<DeviceBuffer<f32>>,
    pub(crate) e_valid: Vec<DeviceBuffer<f32>>,
}

/// The host side of a step's inputs: the file (the embedding and the engram table are read from
/// it), the rope tables and the engram hash with its history.
pub(crate) struct HostIn {
    pub(crate) file: Arc<Split>,
    /// The embedding's type and bytes a row.
    pub(crate) embd: (GgmlType, usize),
    pub(crate) rope: [RopeTable; 2],
    pub(crate) hash: Option<(Hash, History)>,
    /// The engram table's rows; `None` on a file with no engram sites.
    pub(crate) table: Option<EngramTable>,
    /// The engram sites' columns.
    pub(crate) cols: usize,
    streams: bloomery_gpu::PinnedStage<f32>,
    pos: bloomery_gpu::PinnedStage<u32>,
    ring_pos: bloomery_gpu::PinnedStage<u32>,
    n_keys: bloomery_gpu::PinnedStage<u32>,
    cs: [bloomery_gpu::PinnedStage<f32>; 2],
    rows: Vec<u32>,
    e_vals: Vec<bloomery_gpu::PinnedStage<f32>>,
    e_valid: Vec<bloomery_gpu::PinnedStage<f32>>,
}

/// The gate's copies of one step's stages ([`TAP_STAGES`]), every layer, and of the head's fold.
pub(crate) struct Taps {
    pub(crate) stages: Vec<DeviceBuffer<f32>>,
    pub(crate) head: DeviceBuffer<f32>,
}

/// One step's taps read back ([`Body::taps`]).
pub struct TapRows {
    /// Layer-major, [`TAP_STAGES`] a layer, each `4·hidden` values (a narrower stage's first
    /// `hidden` values hold it).
    pub stages: Vec<Vec<f32>>,
    /// Each layer's picked experts and their weights, in the router's slot order; empty on a
    /// dense layer.
    pub picks: Vec<(Vec<u32>, Vec<f32>)>,
    /// The head's fold of the streams (`hc_head`).
    pub head: Vec<f32>,
}

/// The Hy4-flash body: the whole model on one card.
pub struct Body {
    pub(crate) sh: Shape,
    pub(crate) layers: Vec<Layer>,
    pub(crate) k: Kernels,
    pub(crate) acts: Acts,
    /// What runs beside the step's chain on an integrated device ([`Side`]).
    pub(crate) side: Option<Side>,
    pub(crate) s: Scratch,
    /// Each routed layer's router output (`None` on a dense layer), so a step's picks stay
    /// readable.
    pub(crate) routes: Vec<Option<RouteOut>>,
    pub(crate) words: Words,
    pub(crate) stores: Vec<Store>,
    /// Each layer's by-position buffers as the plan declares them ([`Hparams::pos_bufs`]), which a
    /// sequence's rooms are made from, and what the load backs their pages by.
    pub(crate) decl: Vec<Vec<PosBuf>>,
    pub(crate) kv: KvBackings,
    pub(crate) host: HostIn,
    /// Every position's rope row at the sparse layers' base: the selector's table.
    pub(crate) rope_rows: RopeRows,
    pub(crate) taps: Option<Taps>,
    /// The long prompt's walks of whole layers, once armed ([`Body::arm_bulk`]). Before the host tier's
    /// side: its copies end before the slots they fill are freed.
    pub(crate) bulk: Option<Box<BulkPrompt>>,
    /// The position the stores stand at: the next step's.
    pub(crate) held: u32,
    /// The rings and the engram history at chosen positions: what a cut goes back to.
    pub(crate) ckpt: Points,
    /// The host tier's side of a placed load ([`crate::placed`]); `None` on the whole-card load.
    pub(crate) placed: Option<Placed>,
    /// The placed prompt pass's buffers ([`crate::batch::PlacedPass`]), on a placed load opened with
    /// its pass; `None` on a load that steps its prompt and on the whole-card load.
    pub(crate) pass: Option<Box<PlacedPass>>,
    /// The prompt calls' host streaming and its ring pass's buffers (`BLOOMERY_XSTREAM`), off until
    /// set ([`bloomery_gpu::host::xstream::XStreamBody`]).
    pub(crate) xs: StreamSide,
    /// The K/V floor the plan spread experts at (`Plan::kv_floor`), in positions.
    pub(crate) kv_floor: Option<usize>,
    /// The reset K/V give-back's mode, counters, moves ring, and phase wall timings.
    pub(crate) giveback: GiveBackState,
    /// The verify of a load opened with one ([`crate::batch::rows`]).
    pub(crate) rows: Option<Box<RowsPass>>,
    /// What a draft over the stores reads of each pass, once armed ([`crate::draft_tap`]).
    pub(crate) tap: Option<DraftTap>,
}

/// What one resident sequence owns ([`Slots`]): every layer's stores, the engram history, the
/// position the stores stand at and its checkpoints.
pub struct Seq {
    stores: Vec<Store>,
    hist: Option<History>,
    held: u32,
    ckpt: Points,
}

/// A step's host input.
pub struct DecodeInput {
    pub token: u32,
    pub pos: u32,
}

fn z(stream: &CudaStream, n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
    Ok(DeviceBuffer::zeroed(stream, n.max(1))?)
}

impl Glu {
    fn load(
        fw: (&Split, &Weights),
        names: [String; 3],
        n: usize,
        ff: usize,
    ) -> Result<Glu, GpuError> {
        let [gate, up, down] = names;
        Ok(Glu {
            gate: Site::of_file(fw, WHAT, gate, (ff, n), DENSE)?,
            up: Site::of_file(fw, WHAT, up, (ff, n), DENSE)?,
            down: Site::of_file(fw, WHAT, down, (n, ff), DENSE)?,
            ff,
        })
    }
}

impl Layer {
    fn load(file: &Split, w: &Weights, hp: &Hparams, l: usize) -> Result<Layer, GpuError> {
        let fw = (file, w);
        let site = |name: String, rows: usize, k: usize, allowed: &[SiteTy]| {
            Site::of_file(fw, WHAT, name, (rows, k), allowed)
        };
        let n = hp.n_embd;
        let heads = hp.heads(l);
        let m = &hp.mla;
        let dsa = hp.dsa(l);
        let idx = if dsa {
            let ix = &hp.indexer;
            Some(IdxSites {
                q_b: site(names::indexer_attn_q_b(l), ix.heads * ix.d, m.q_lora, DENSE)?,
                k: site(names::indexer_attn_k(l), ix.d, n, DENSE)?,
                proj: site(names::indexer_proj(l), ix.heads, n, F32)?,
            })
        } else {
            None
        };
        let ffn = if hp.dense(l) {
            let names3 = [names::ffn_gate(l), names::ffn_up(l), names::ffn_down(l)];
            Ffn::Dense(Glu::load(fw, names3, n, hp.dense_ff)?)
        } else {
            let shexp = [
                names::ffn_gate_shexp(l),
                names::ffn_up_shexp(l),
                names::ffn_down_shexp(l),
            ];
            Ffn::Routed {
                down_lat: site(names::ffn_routed_down(l), hp.latent, n, DENSE)?,
                up_lat: site(names::ffn_routed_up(l), n, hp.latent, DENSE)?,
                stacks: [
                    names::ffn_gate_exps(l),
                    names::ffn_up_exps(l),
                    names::ffn_down_exps(l),
                ],
                shared: Glu::load(fw, shexp, n, hp.experts.shared_width)?,
                clamp: hp.clamp[l],
            }
        };
        let engram = match &hp.engram {
            Some(e) if e.site(l) => {
                let at = e.layers.iter().position(|&s| s == l).ok_or_else(|| {
                    GpuError::shape(WHAT, format!("layer {l} is a site the sites do not list"))
                })?;
                let k = e.n_cols() * e.key_length;
                Some((at, site(names::engram_kv(l), (HC + 1) * n, k, DENSE)?))
            }
            _ => None,
        };
        Ok(Layer {
            dsa,
            heads,
            q_a: site(names::attn_q_a(l), m.q_lora, n, DENSE)?,
            q_b: site(names::attn_q_b(l), heads * m.head_k, m.q_lora, DENSE)?,
            kv_a: site(names::attn_kv_a_mqa(l), m.kv_lora + m.pe, n, DENSE)?,
            gate: site(names::attn_gate(l), heads * m.head_v, n, DENSE)?,
            wo: site(names::attn_output(l), n, heads * m.head_v, DENSE)?,
            idx,
            ffn,
            engram,
        })
    }

    pub(crate) fn sites(&self) -> Vec<&Site> {
        let mut v = vec![&self.q_a, &self.q_b, &self.kv_a, &self.gate, &self.wo];
        if let Some(ix) = &self.idx {
            v.extend([&ix.q_b, &ix.k, &ix.proj]);
        }
        match &self.ffn {
            Ffn::Dense(g) => v.extend(g.sites()),
            Ffn::Routed {
                down_lat,
                up_lat,
                shared,
                ..
            } => {
                v.extend([down_lat, up_lat]);
                v.extend(shared.sites());
            }
        }
        if let Some((_, s)) = &self.engram {
            v.push(s);
        }
        v
    }
}

/// One sequence's checkpoints: the rings' host copies at chosen positions ([`copied`]) and, beside
/// each, the engram history at its position, a host value no store holds. Every history stands at
/// a position the copies hold a point at.
pub(crate) struct Points {
    pub(crate) copies: Checkpoints,
    hists: Vec<(u32, History)>,
}

impl Points {
    /// The checkpoints of `sh.ctx` positions of rings of `lens` f32 words, none taken.
    fn new(gpu: &Gpu, lens: Vec<usize>, ctx: usize) -> Result<Points, GpuError> {
        Ok(Points {
            copies: Checkpoints::sequence(gpu.context(), lens, ctx, CHECKPOINT_EVERY)?,
            hists: Vec::new(),
        })
    }

    /// Every point dropped: the sequence is empty.
    fn clear(&mut self) {
        self.copies.clear();
        self.hists.clear();
    }

    /// The histories of the points the copies still hold, no others: after a take (it may have
    /// evicted one), a cut (it dropped the points past it) and a clear.
    fn prune(&mut self) {
        let held = self.copies.positions();
        self.hists.retain(|(at, _)| held.contains(at));
    }
}

/// The rings a checkpoint copies, each lent as the f32 words of its f16 rows, in layer order: a
/// window layer's ring, a sparse layer's index ring. The order is the same on every call, so a
/// slot holds each ring at its index.
fn copied(stores: &mut [Store]) -> Result<Vec<WindowMut<'_, f32>>, GpuError> {
    stores
        .iter_mut()
        .map(|store| {
            let buf = match store {
                Store::Dsa(d) => d.index.buf_mut(),
                Store::Swa { ring } => ring.buf_mut(),
            };
            let words = buf.num_bytes() / size_of::<f32>();
            WindowMut::<f32>::of_mut(buf, 0, words)
        })
        .collect()
}

impl Store {
    /// A layer's store of `sh.ctx` positions: a sparse layer's cache is the room `decl` declares,
    /// backed as `kv` says.
    fn new(
        stream: &Arc<CudaStream>,
        sh: &Shape,
        (decl, kv): (&[PosBuf], KvBackings),
        dsa: bool,
    ) -> Result<Store, GpuError> {
        Ok(if dsa {
            let pools = sh.ctx.div_ceil(POOL);
            Store::Dsa(Box::new(Sparse {
                cache: kv.room(stream, decl, CACHE_ROWS, sh.ctx)?,
                index: DeviceTensor::zeroed(stream, crate::batch::INDEX_RING, INDEX_ROW)?,
                pooled: DeviceTensor::zeroed(stream, pools, INDEX_HEAD)?,
                scores: z(stream, pools)?,
                list: DeviceBuffer::zeroed(stream, sh.top_k)?,
                n_sel: DeviceBuffer::zeroed(stream, 1)?,
            }))
        } else {
            Store::Swa {
                ring: DeviceTensor::zeroed(stream, sh.window, ROW)?,
            }
        })
    }

    /// The store's address range in bytes: a room's whole range, backed or not.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Store::Dsa(d) => d.cache.buf().num_bytes() + self.fixed_bytes(),
            Store::Swa { .. } => self.fixed_bytes(),
        }
    }

    /// The bytes the store holds whatever its sequence reaches: every buffer but the cache room.
    pub(crate) fn fixed_bytes(&self) -> usize {
        match self {
            Store::Dsa(d) => {
                let Sparse {
                    cache: _,
                    index,
                    pooled,
                    scores,
                    list,
                    n_sel,
                } = &**d;
                index.buf().num_bytes()
                    + pooled.buf().num_bytes()
                    + scores.num_bytes()
                    + list.num_bytes()
                    + n_sel.num_bytes()
            }
            Store::Swa { ring } => ring.buf().num_bytes(),
        }
    }
}

impl Kernels {
    fn load(gpu: &Gpu) -> Result<Kernels, GpuError> {
        let ctx = gpu.context();
        Ok(Kernels {
            by_name: ByNameKernels::load(gpu)?,
            g32: Gemm32Kernels::load_in_groups(ctx)?,
            flash_gqa: FlashGqaKernels::load(ctx)?,
            step: StepKernels::load(ctx)?,
            fused: FusedKernels::load(ctx)?,
            flash: FlashKernels::load(ctx)?,
            flash_chunk: FlashChunkKernels::load(ctx)?,
            latent: LatentKernels::load(ctx)?,
            kpool: KpoolKernels::load(ctx)?,
            qsa: QsaKernels::load(ctx)?,
            out_gate: OutGateKernels::load(ctx)?,
            gate_quant: OutGateQuantKernels::load(ctx)?,
            gate_up: GateUpKernels::load(ctx)?,
            hc: HcIdentKernels::load(ctx)?,
            turn: HcTurnKernels::load(ctx)?,
            engram: EngramDeltaKernels::load(ctx)?,
            router: Router::load(ctx)?,
            leg: CardLeg::load(gpu)?,
        })
    }
}

impl Scratch {
    fn new(
        stream: &CudaStream,
        sh: &Shape,
        hp: &Hparams,
        leg: LegBufs,
    ) -> Result<Scratch, GpuError> {
        let n = sh.hidden;
        let h = sh.max_heads;
        let ff = hp.dense_ff.max(hp.experts.shared_width);
        // The flash's partials: the wider of a sparse layer's list and a window ring, at the
        // widest head count.
        let (wv, wms) = window_partials_lens(h, sh.window);
        let pv = partials_v_len(h, sh.top_k).max(wv);
        let pms = partials_ms_len(h, sh.top_k).max(wms);
        let index = |v: usize| {
            u32::try_from(v).map_err(|_| GpuError::shape(WHAT, "a query row index past u32"))
        };
        let mut src = Vec::with_capacity(h * ROPE);
        let mut dst = Vec::with_capacity(h * ROPE);
        for hd in 0..h {
            for j in 0..ROPE {
                src.push(index(hd * sh.head_k + sh.nope + j)?);
                dst.push(index(hd * ROW + j)?);
            }
        }
        let cols = hp.engram.as_ref().map_or(1, |e| e.n_cols());
        Ok(Scratch {
            hs: [z(stream, HC * n)?, z(stream, HC * n)?],
            mix: z(stream, MIX)?,
            y: z(stream, n)?,
            xn: z(stream, n)?,
            qa: z(stream, sh.q_lora)?,
            qr: z(stream, sh.q_lora)?,
            q: z(stream, h * sh.head_k)?,
            q_rope: z(stream, h * sh.head_k)?,
            q_cur: z(stream, h * ROW)?,
            kv_a: z(stream, ROW)?,
            kv_s: z(stream, ROW)?,
            kvr: z(stream, ROW)?,
            iq: z(stream, sh.idx_heads * INDEX_HEAD)?,
            ik: z(stream, INDEX_HEAD)?,
            wi: z(stream, sh.idx_heads)?,
            part_v: z(stream, pv)?,
            part_ms: z(stream, pms)?,
            att: z(stream, h * LATENT)?,
            av: z(stream, h * sh.head_v)?,
            g: z(stream, h * sh.head_v)?,
            gated: z(stream, h * sh.head_v)?,
            o: z(stream, n)?,
            out: z(stream, n)?,
            fg: z(stream, ff)?,
            fu: z(stream, ff)?,
            fa: z(stream, ff)?,
            lat: z(stream, sh.latent)?,
            routed: z(stream, sh.latent)?,
            lat_up: z(stream, n)?,
            shared: z(stream, n)?,
            f: z(stream, n)?,
            leg,
            rope_src: DeviceBuffer::from_host(stream, &src)?,
            rope_dst: DeviceBuffer::from_host(stream, &dst)?,
            e_norm: z(stream, cols * ENGRAM_W)?,
            e_kv: z(stream, (HC + 1) * n)?,
            e_kn: z(stream, HC * n)?,
            e_gate: z(stream, HC)?,
            e_ones: DeviceBuffer::from_host(stream, &vec![1.0f32; HC * n])?,
        })
    }
}

impl Body {
    /// The whole model of `file` resident on `gpu` with stores of `ctx` positions, plus the
    /// output head. The embedding and the engram table stay in the file: the step reads a token's
    /// rows on the host. A file whose card tensors exceed the card's free bytes is refused by name
    /// before any is read: the released file does not fit one card. The stores' rooms back their
    /// pages on the card ([`Body::open_rooms`] with [`KvBackings::CARD`]).
    pub fn open(gpu: Gpu, file: Split, ctx: usize) -> Result<GpuModel<Body>, GpuError> {
        Body::open_rooms(gpu, file, ctx, KvBackings::CARD)
    }

    /// [`Body::open`] with the sparse layers' cache rooms backed as `kv` says: the pages a
    /// sequence reaches are backed as it grows ([`Body::fit_through`] backs the rest at once).
    pub fn open_rooms(
        gpu: Gpu,
        file: Split,
        ctx: usize,
        kv: KvBackings,
    ) -> Result<GpuModel<Body>, GpuError> {
        const OPEN: &str = "hy4::Body::open";
        let hp = Hparams::read(&file).map_err(|e| GpuError::plan(OPEN, e))?;
        if ctx == 0 || ctx > hp.n_ctx_train {
            return Err(GpuError::shape(
                OPEN,
                format!(
                    "a context of {ctx} positions; the file trains {}",
                    hp.n_ctx_train
                ),
            ));
        }
        let embd = names::token_embd();
        let host_side =
            |name: &str| name == names::ENGRAM_TABLE || name == embd || nextn(&hp, name);
        // On unified memory the driver's free bytes leave the page cache out; the room counts it.
        let (free, total) = (gpu.alloc_room()?, gpu.mem_info()?.1);
        let bytes: u64 = file
            .iter_tensors()
            .filter(|(_, t)| !host_side(&t.name))
            .map(|(_, t)| t.nbytes)
            .sum();
        if usize::try_from(bytes).map_or(true, |b| b > free) {
            return Err(GpuError::shape(
                OPEN,
                format!(
                    "the file's card tensors are {bytes} B and the card has {free} of {total} B \
                     free: this body holds the whole model on one card"
                ),
            ));
        }
        // Each tensor in the format its role gives it, as a placed plan loads it.
        let weights = Weights::load_where_as(gpu.stream(), &file, |name| !host_side(name), &|t| {
            roles::card_format(&hp, &t.name, t.ty)
        })?;
        let body = Body::load(&gpu, Arc::new(file), &weights, (&hp, ctx), kv)?;
        let head = Head::of(&gpu, &weights, body.head_eps(), body.head_norm())?;
        Ok(GpuModel::new(Resident {
            gpu,
            weights,
            body,
            head: Some(head),
            ctx_max: ctx,
        }))
    }
}

impl Body {
    /// The drive the engram table lies on and the advice its pages took, as a load line; `None` on
    /// a file with no engram sites.
    #[must_use]
    pub fn engram_line(&self) -> Option<String> {
        let table = self.host.table.as_ref()?;
        Some(format!("engram table: {}", table.drive))
    }

    /// The reads of the engram table's rows held ahead for a prompt call: what a call that stopped
    /// left and none after a reset; on a load with experts on the host, a walk of whole layers' alone.
    #[must_use]
    pub fn rows_read_ahead(&self) -> usize {
        self.host.table.as_ref().map_or(0, |t| t.read.held())
    }

    /// The placed load of `file` by `plan` on stage card `card`: every layer's dense part, the
    /// stores and each routed layer's card share of its stacks on the card, the rest of the
    /// routed experts on the host tier ([`crate::placed`]), the embedding and the engram table
    /// read from the file on the host. The load runs no residency machine ([`Residency::Off`];
    /// [`Body::open_placed_with`] takes a word). Refused by name: a plan of another layer range or of more than one
    /// stage card ([`stage_run`]), an expert tier card, a routed run with a gap. The sparse layers'
    /// cache rooms back their pages as the plan's `kv_host` word says, a spill keeping the stage
    /// card's margin free ([`KvBackings::of_plan`]).
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        inputs: &PlanInputs,
        card: usize,
        host: HostCfg,
    ) -> Result<GpuModel<Body>, GpuError> {
        Body::open_placed_with(file, (plan, inputs), card, host, (None, Residency::Off))
    }

    /// [`Body::open_placed`], or with the placed pass of `pass` ([`crate::batch`]'s `PlacedPass`): its
    /// buffers beside the placed side and the host tier's batch sets and union slabs, one set a unit
    /// ([`PlacedHost::prepare_pass_walk`]), so a prompt runs as passes
    /// ([`crate::batch::prompt_placed`]). The plan's prompt reserve holds the pass's bytes
    /// ([`crate::batch::pass_bytes`] at the plan's context); buffers past it are refused. Under
    /// `residency`: a `mid` word runs the common machine over the stage card's routed
    /// stacks, held as rooms, and the slot map's card copy the step and the pass read
    /// ([`bloomery_gpu::host::placed`]), its churn pool hosted beside the plan's host set. Refused
    /// by name as those refuse, and a machine beside a routed layer the card holds whole
    /// ([`PlacedHost::new`]). The plan's ring term ([`model::arch::hy4::place::stream_ring`])
    /// caps the ring a `split` stream makes ([`place_hybrid::planned_room_cap`]: none for a plan
    /// that counts none, whose stream the ring's start refuses by name). Inputs that reserve a
    /// draft's verify ([`PlanInputs::verify_reserve`], [`crate::verify_bytes`]) make it: the
    /// verify's buffers, the host boundary's page as many columns a row as the widest verify, and
    /// the host tier's union slabs for them ([`crate::batch::rows`]).
    ///
    /// [`PlacedHost::new`]: bloomery_gpu::host::placed::PlacedHost::new
    /// [`PlacedHost::prepare_pass_walk`]: bloomery_gpu::host::placed::PlacedHost::prepare_pass_walk
    pub fn open_placed_with(
        file: Split,
        (plan, inputs): (&Plan<'_>, &PlanInputs),
        card: usize,
        host: HostCfg,
        (pass, residency): (Option<PassShape>, Residency),
    ) -> Result<GpuModel<Body>, GpuError> {
        const PLAN: &str = "hy4::Body::open_placed";
        let verify = inputs.verify_reserve > 0;
        let hp = &inputs.hp;
        let (_, ctx) = stage_run(PLAN, plan, card, hp.n_layer)?;
        let run = hosted(&inputs.spec.layers)
            .map_err(|e| GpuError::shape(PLAN, format!("the routed layers: {e}")))?;
        let spec = ResidencySpec::hosted(
            residency,
            hp.experts.n_used,
            // The most rows one pass runs.
            if verify { MAX_ROWS } else { LOAD_ROWS },
            Arc::new(hosted_stacks(&inputs.model, PLAN, (run.len(), true))?),
        );
        GpuModel::load_placed_with(
            file,
            plan,
            card,
            host,
            spec,
            |_, _, _, _| Ok(()),
            |gpu, file, w, set, glue| {
                let kv = KvBackings::of_plan(plan, card, gpu.opened_free());
                let mut body = Body::load(gpu, Arc::clone(file), w, (hp, ctx), kv)?;
                let map = SlotMap::of_plan(plan, card, None, run.clone(), hp.experts.n_expert)?;
                let open = Open {
                    file,
                    plan,
                    hp,
                    host,
                    set,
                    glue,
                    cols: if verify { MAX_ROWS } else { 1 },
                };
                let mut placed = crate::placed::load((gpu, w), &body.layers, map, open)?;
                let mut made_bytes = 0;
                if verify {
                    let rows = RowsPass::new(gpu, w, &body)?;
                    made_bytes += rows.bytes() as u64;
                    body.rows = Some(Box::new(rows));
                }
                match pass {
                    Some(shape) => {
                        // The batch sets and union slabs for the pass's rows, which also serve
                        // the step's one column.
                        // A wider unit is a card-whole load's, which no host union reads.
                        let served = shape.rows.min(crate::PASS_ROWS);
                        placed.prepare_pass_walk(gpu, (served, shape.units))?;
                        let made = PlacedPass::new(gpu, w, &body, &placed.side, shape)?;
                        made_bytes += made.bytes() as u64;
                        body.pass = Some(Box::new(made));
                        body.xs
                            .set_ring_room(place_hybrid::planned_room_cap(plan, inputs));
                    }
                    // The union slabs for the step's one column, or for the verify's: the host
                    // tier's resident path runs only through them.
                    None if verify => placed.prepare_cols_union(MAX_ROWS)?,
                    None => placed.prepare_step_union()?,
                }
                if made_bytes > 0 {
                    let reserve = inputs
                        .prompt_batch_bytes(plan.machine)
                        .map_err(|e| GpuError::plan(PLAN, e))?;
                    refuse_reserve_past(
                        PLAN,
                        "placed pass buffers",
                        reserve,
                        made_bytes,
                        "the prompt batch's rows, the host's sums, the layer's map, the slots' \
                         places, the card slots' route tables, and a draft's verify's rows",
                    )?;
                }
                let staged = body.pass.as_ref().map_or(0, |p| p.host_bytes() as u64);
                if staged > inputs.prompt_host {
                    return Err(GpuError::shape(
                        PLAN,
                        format!(
                            "the load's placed pass stages hold {staged} page-locked host bytes; \
                             the plan counts {} for them",
                            inputs.prompt_host
                        ),
                    ));
                }
                placed.start_residency(gpu)?;
                body.placed = Some(placed);
                body.kv_floor = plan.kv_floor.and_then(|f| usize::try_from(f).ok());
                Ok(body)
            },
        )
    }
}

/// Whether `name` is a tensor of a next-token block (`blk.{l}.*`, `l` from `n_layer`), which this
/// body does not run.
fn nextn(hp: &Hparams, name: &str) -> bool {
    (hp.n_layer..hp.n_block).any(|l| name.starts_with(&format!("blk.{l}.")))
}

impl Body {
    pub(crate) fn load(
        gpu: &Gpu,
        file: Arc<Split>,
        w: &Weights,
        (hp, ctx): (&Hparams, usize),
        kv: KvBackings,
    ) -> Result<Body, GpuError> {
        let stream = gpu.stream();
        let handle = gpu.stream_handle();
        let sh = Shape::of(hp, ctx)?;
        let layers = (0..hp.n_layer)
            .map(|l| Layer::load(&file, w, hp, l))
            .collect::<Result<Vec<_>, _>>()?;
        let acts = Acts::new(stream, layers.iter().flat_map(Layer::sites))?;
        let side = if gpu.row_prefetch() {
            Some(Side {
                branch: Branch::behind(gpu.stream_handle())?,
                acts: Acts::new(stream, layers.iter().flat_map(Layer::sites))?,
            })
        } else {
            None
        };
        // The leg's buffers hold the form each routed layer's down stack reads.
        let mut downs = DownForms::NONE;
        for layer in &layers {
            if let Ffn::Routed { stacks, .. } = &layer.ffn {
                // A placed load's layer whose experts the host serves whole holds no stack here.
                if w.get(&stacks[2]).is_none() {
                    continue;
                }
                // The common leg's arms (`LegStacks::of`): the downs are Q4_K and Q6_K in the
                // file's blocks, both read through the 128-value activation form these buffers hold.
                let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
                let act = st.down_act().ok_or_else(|| {
                    GpuError::tensor(WHAT, stacks[2].clone(), "a down stack the card leg reads")
                })?;
                downs = downs.with(act);
            }
        }
        let shape = LegShape {
            cap: 1,
            slots_per_col: Router::N_USED,
            n: sh.latent,
            ff: sh.expert_ff,
        };
        let leg = LegBufs::for_downs(stream, shape, downs)?;
        let s = Scratch::new(stream, &sh, hp, leg)?;
        let routes = layers
            .iter()
            .map(|layer| match layer.ffn {
                Ffn::Routed { .. } => Router::new_out(stream).map(Some),
                Ffn::Dense(_) => Ok(None),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let decl: Vec<Vec<PosBuf>> = (0..hp.n_layer).map(|l| hp.pos_bufs(l)).collect();
        let mut stores = layers
            .iter()
            .zip(&decl)
            .map(|(layer, d)| Store::new(&handle, &sh, (d, kv), layer.dsa))
            .collect::<Result<Vec<_>, _>>()?;
        let lens: Vec<usize> = copied(&mut stores)?.iter().map(|w| w.len()).collect();
        let ckpt = Points::new(gpu, lens, ctx)?;
        let rope = [
            RopeTable::new(&RopeSpec::window(hp.rope_base, ROPE))?,
            RopeTable::new(&RopeSpec::window(hp.rope_base_swa, ROPE))?,
        ];
        let rope_rows = RopeRows::new(stream, &rope[0], ROPE, ctx)?;
        let embd = embd_rows(&file, sh.hidden, hp.n_vocab)?;
        let (hash, table, cols, sites) = match &hp.engram {
            Some(e) => {
                let lay =
                    TableRows::of(&file, ENGRAM_W, e.rows).map_err(|e| GpuError::plan(WHAT, e))?;
                if e.key_length != ENGRAM_W {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "engram rows of {} values; the table's are {ENGRAM_W}",
                            e.key_length
                        ),
                    ));
                }
                let meta: Vec<_> = file
                    .iter_kv()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect();
                let n_vocab = u32::try_from(hp.n_vocab)
                    .map_err(|_| GpuError::shape(WHAT, "a vocabulary past u32"))?;
                let arch = model::arch::hy4::ARCH;
                let hash = Hash::ple_mapped_from_keys(&meta, arch, n_vocab)
                    .map_err(|e| GpuError::plan(WHAT, e))?;
                let hist = hash
                    .new_mapped_history()
                    .map_err(|e| GpuError::plan(WHAT, e))?;
                let ids: Vec<usize> = hash.layer_ids().iter().map(|&l| l as usize).collect();
                if hash.n_cols() != e.n_cols() || ids != e.layers {
                    return Err(GpuError::shape(
                        WHAT,
                        format!(
                            "the hash's sites {ids:?} of {} columns; the header's {:?} of {}",
                            hash.n_cols(),
                            e.layers,
                            e.n_cols()
                        ),
                    ));
                }
                let step = e.layers.len() * e.n_cols();
                let (read, drive) = RowRead::open_by_drive(
                    &file,
                    names::ENGRAM_TABLE,
                    (ENGRAM_READ.max(step), step),
                )?;
                (
                    Some((hash, hist)),
                    Some(EngramTable { lay, read, drive }),
                    e.n_cols(),
                    e.layers.len(),
                )
            }
            None => (None, None, 1, 0),
        };
        let words = Words {
            pos: DeviceBuffer::zeroed(stream, 1)?,
            ring_pos: DeviceBuffer::zeroed(stream, 1)?,
            n_keys: DeviceBuffer::zeroed(stream, 1)?,
            cs_dsa: z(stream, ROPE)?,
            cs_swa: z(stream, ROPE)?,
            e_rows: (0..sites)
                .map(|_| z(stream, cols * ENGRAM_W))
                .collect::<Result<_, _>>()?,
            e_valid: (0..sites)
                .map(|_| z(stream, cols))
                .collect::<Result<_, _>>()?,
        };
        let k = Kernels::load(gpu)?;
        Ok(Body {
            sh,
            layers,
            k,
            acts,
            side,
            s,
            routes,
            words,
            stores,
            decl,
            kv,
            host: HostIn {
                file,
                embd,
                rope,
                hash,
                table,
                cols,
                streams: bloomery_gpu::PinnedStage::new(gpu.context(), HC * sh.hidden)?,
                pos: bloomery_gpu::PinnedStage::new(gpu.context(), 1)?,
                ring_pos: bloomery_gpu::PinnedStage::new(gpu.context(), 1)?,
                n_keys: bloomery_gpu::PinnedStage::new(gpu.context(), 1)?,
                cs: [
                    bloomery_gpu::PinnedStage::new(gpu.context(), ROPE)?,
                    bloomery_gpu::PinnedStage::new(gpu.context(), ROPE)?,
                ],
                rows: vec![0; sites * cols],
                e_vals: (0..sites)
                    .map(|_| bloomery_gpu::PinnedStage::new(gpu.context(), cols * ENGRAM_W))
                    .collect::<Result<_, _>>()?,
                e_valid: (0..sites)
                    .map(|_| bloomery_gpu::PinnedStage::new(gpu.context(), cols))
                    .collect::<Result<_, _>>()?,
            },
            rope_rows,
            taps: None,
            bulk: None,
            held: 0,
            ckpt,
            placed: None,
            pass: None,
            xs: StreamSide::default(),
            kv_floor: None,
            giveback: GiveBackState::default(),
            rows: None,
            tap: None,
        })
    }

    /// Arm the taps: every later step copies its stages ([`TAP_STAGES`]) and the head's fold. The
    /// copies are launches of the chain, so a graph captured while they are armed holds them.
    pub fn arm_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let n = self.sh.hidden;
        self.taps = Some(Taps {
            stages: (0..self.layers.len() * TAP_STAGES.len())
                .map(|_| z(stream, HC * n))
                .collect::<Result<_, _>>()?,
            head: z(stream, n)?,
        });
        Ok(())
    }

    /// Drop the taps: the chain copies nothing.
    pub fn disarm_taps(&mut self) {
        self.taps = None;
    }

    /// The last step's taps and picks read back. Synchronizes `stream`.
    pub fn taps(&self, stream: &CudaStream) -> Result<TapRows, GpuError> {
        let t = self.taps.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "armed taps",
        })?;
        let picks = self
            .routes
            .iter()
            .map(|r| match r {
                Some(out) => Ok((
                    Router::out_ids(out).to_host_vec(stream)?,
                    Router::out_weights(out).to_host_vec(stream)?,
                )),
                None => Ok((Vec::new(), Vec::new())),
            })
            .collect::<Result<_, GpuError>>()?;
        Ok(TapRows {
            stages: t
                .stages
                .iter()
                .map(|b| b.to_host_vec(stream))
                .collect::<Result<_, _>>()?,
            picks,
            head: t.head.to_host_vec(stream)?,
        })
    }

    /// The model's width.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.sh.hidden
    }

    /// The stores' bytes: every layer's caches, rings and selector state.
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.stores.iter().map(Store::bytes).sum()
    }

    /// Each layer's kind in layer order: whether it is sparse (DSA) and whether it carries an
    /// engram site.
    #[must_use]
    pub fn kinds(&self) -> Vec<(bool, bool)> {
        self.layers
            .iter()
            .map(|l| (l.dsa, l.engram.is_some()))
            .collect()
    }

    /// Position `pos`'s words (the position, its window slot, the live key count) and the cos/sin
    /// rows of both rope bases.
    pub(crate) fn write_position(&mut self, stream: &CudaStream, pos: u32) -> Result<(), GpuError> {
        let window = u32::try_from(self.sh.window)
            .map_err(|_| GpuError::shape(WHAT, "a window past u32"))?;
        let h = &mut self.host;
        h.pos
            .write_and_upload(stream, &mut self.words.pos, &[pos])?;
        h.ring_pos
            .write_and_upload(stream, &mut self.words.ring_pos, &[pos % window])?;
        h.n_keys
            .write_and_upload(stream, &mut self.words.n_keys, &[pos + 1])?;
        for ((table, stage), dst) in h
            .rope
            .iter()
            .zip(&mut h.cs)
            .zip([&mut self.words.cs_dsa, &mut self.words.cs_swa])
        {
            table.write_into(pos, Direction::Forward, stage.host_mut()?);
            stage.upload_into(stream, dst, ROPE)?;
        }
        Ok(())
    }

    /// The host side of step `pos` of `token`: the embedding row into the four streams, the
    /// position's words and cos/sin rows, each engram site's rows and mask.
    fn host_inputs(&mut self, stream: &CudaStream, token: u32, pos: u32) -> Result<(), GpuError> {
        let n = self.sh.hidden;
        let h = &mut self.host;
        // 1. The embedding row, dequantized from the file, repeated into the four streams.
        {
            let HostIn {
                file,
                embd,
                streams,
                ..
            } = &mut *h;
            let streams = streams.host_mut()?;
            embed_row(file, *embd, token, &mut streams[..n])?;
            let (first, rest) = streams.split_at_mut(n);
            for c in rest.chunks_mut(n) {
                c.copy_from_slice(first);
            }
        }
        h.streams.upload_into(stream, &mut self.s.hs[0], HC * n)?;
        // 2. The words and the cos/sin rows of both rope bases.
        self.write_position(stream, pos)?;
        let h = &mut self.host;
        // 3. The engram rows: the hash of the token and its history, each site's rows dequantized
        //    from the table, and the token's mask on every column.
        if let (Some((hash, hist)), Some(table)) = (h.hash.as_mut(), h.table.as_mut()) {
            let mut live = [false];
            hash.mapped_rows_into(hist, u64::from(pos), &[Some(token)], &mut h.rows, &mut live)
                .map_err(|e| GpuError::plan(WHAT, e))?;
            let lay = table.lay;
            table.read.read_now(pos, 1, &h.rows)?;
            let raw = table.read.finish()?;
            let mask_val = if live[0] { 1.0 } else { 0.0 };
            let sites = self
                .words
                .e_rows
                .iter_mut()
                .zip(self.words.e_valid.iter_mut())
                .zip(h.e_vals.iter_mut().zip(h.e_valid.iter_mut()));
            for (e, ((rows, mask), (vals_stage, valid_stage))) in sites.enumerate() {
                let (site, vals) = (h.cols * lay.row_bytes(), h.cols * ENGRAM_W);
                let src = raw
                    .get(e * site..(e + 1) * site)
                    .ok_or_else(|| GpuError::shape(WHAT, "an engram read short of its rows"))?;
                gguf::dequant_row(lay.ty(), src, &mut vals_stage.host_mut()?[..vals])
                    .map_err(|e| GpuError::plan(WHAT, e))?;
                vals_stage.upload_into(stream, rows, vals)?;
                valid_stage.host_mut()?.fill(mask_val);
                valid_stage.upload_into(stream, mask, h.cols)?;
            }
        }
        Ok(())
    }
}

impl HostIn {
    /// Token `token`'s embedding row into `out`, the model's width.
    pub(crate) fn embed_into(&self, token: u32, out: &mut [f32]) -> Result<(), GpuError> {
        embed_row(&self.file, self.embd, token, out)
    }
}

impl Body {
    /// The output norm's gain, the file's `output_norm.weight` read on the host.
    pub(crate) fn output_gain(&self) -> Result<Vec<f32>, GpuError> {
        let (file, name) = (&self.host.file, names::output_norm());
        let Some((_, t)) = file.find(&name) else {
            return Err(GpuError::tensor(WHAT, name, "the output norm"));
        };
        let ty = t.ty;
        let mut gain = vec![0f32; self.sh.hidden];
        gguf::dequant_row(ty, file.data(&name)?, &mut gain).map_err(|e| GpuError::plan(WHAT, e))?;
        Ok(gain)
    }

    /// The file's `output.weight` read a row at a time on the host: its rows, a row's values and the
    /// reader, each value the nearest bf16.
    pub(crate) fn output_rows(&self) -> Result<(usize, usize, Box<RowInto<'_>>), GpuError> {
        let (file, name, k) = (&self.host.file, names::output(), self.sh.hidden);
        let Some((_, t)) = file.find(&name) else {
            return Err(GpuError::tensor(WHAT, name, "the output matrix"));
        };
        let ty = t.ty;
        let raw = file.data(&name)?;
        let rows = usize::try_from(t.dims[1])
            .map_err(|_| GpuError::shape(WHAT, "the output matrix's rows are past usize"))?;
        if rows == 0 || !raw.len().is_multiple_of(rows) {
            return Err(GpuError::tensor(
                WHAT,
                name,
                "an output matrix of whole rows",
            ));
        }
        let bytes = raw.len() / rows;
        let read = move |r: usize, out: &mut [f32]| {
            gguf::dequant_row(ty, &raw[r * bytes..(r + 1) * bytes], out)
                .map_err(|e| GpuError::plan(WHAT, e))?;
            for v in out {
                *v = bf16_round(*v);
            }
            Ok(())
        };
        Ok((rows, k, Box::new(read)))
    }

    /// [`Body::embed_into`] over the file alone, for a load that reads its rows on many threads.
    pub(crate) fn embedding(&self) -> impl Fn(u32, &mut [f32]) -> Result<(), GpuError> + Sync + '_ {
        let (file, embd) = (&*self.host.file, self.host.embd);
        move |token, out| embed_row(file, embd, token, out)
    }
}

/// Row `token` of the embedding of `embd`'s type and bytes a row in `file`, dequantized into `out`.
fn embed_row(
    file: &Split,
    (ty, row_bytes): (GgmlType, usize),
    token: u32,
    out: &mut [f32],
) -> Result<(), GpuError> {
    let embd = file.data(&names::token_embd())?;
    let at = token as usize * row_bytes;
    let src = embd
        .get(at..at + row_bytes)
        .ok_or_else(|| GpuError::shape(WHAT, format!("token {token} past the embedding's rows")))?;
    gguf::dequant_row(ty, src, out).map_err(|e| GpuError::plan(WHAT, e))
}

/// The embedding's type and bytes a row: `[hidden, vocab]`, read on the host; another shape, and a
/// type the host does not decode whole (NVFP4's rows carry a tensor scale `dequant_row` leaves
/// out), are refused by name.
fn embd_rows(file: &Split, hidden: usize, vocab: usize) -> Result<(GgmlType, usize), GpuError> {
    let name = names::token_embd();
    let Some((_, t)) = file.find(&name) else {
        return Err(GpuError::tensor(WHAT, name, "the token embedding"));
    };
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if dims != [hidden, vocab] || !t.ty.dequants_alone() {
        return Err(GpuError::tensor(
            WHAT,
            name,
            "a [hidden, vocab] embedding the host dequantizes with no tensor scale",
        ));
    }
    let bytes = usize::try_from(t.nbytes)
        .map_err(|_| GpuError::shape(WHAT, "an embedding past the address space"))?;
    Ok((t.ty, bytes / vocab))
}

/// The composition context the shared sites take: the gemv kernels and the model's widths.
pub(crate) fn cx<'a>(gpu: &'a Gpu, w: &'a Weights, k: &'a Kernels, sh: &Shape) -> GqaCx<'a> {
    GqaCx {
        what: WHAT,
        gpu,
        w,
        kgemv: k.by_name.kgemv(),
        g32: &k.g32,
        flash: &k.flash_gqa,
        mma: false,
        out_gate: Some(&k.out_gate),
        hidden: sh.hidden,
        eps: sh.eps,
        n_kv: 1,
        ctx: sh.ctx,
    }
}

impl ChainBody for Body {
    type Input = DecodeInput;
    /// The body itself, on a placed load ([`ChainBody::host`]): a boundary waits for the slots a long
    /// prompt lent ([`TierBody::residency_ready`]).
    type Host = Body;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::Hy4
    }

    /// The step at `pos`; a position past the stores is refused by name.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<DecodeInput, GpuError> {
        if pos as usize >= self.sh.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("a step at position {pos} in stores of {}", self.sh.ctx),
            ));
        }
        Ok(DecodeInput { token, pos })
    }

    /// A waiting cut carried out, then the host inputs of the step, after the cache rooms are
    /// fitted through its position ([`Body::fit`]); refused by name off the position the stores
    /// stand at, so the engram history and the stores never part.
    fn refresh(&mut self, stream: &CudaStream, input: &DecodeInput) -> Result<(), GpuError> {
        if input.pos != self.held {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a step at position {}; the stores stand at {} (reset after a call that \
                     failed part-way)",
                    input.pos, self.held
                ),
            ));
        }
        self.apply_cut(stream)?;
        self.fit(input.pos as usize, 1)?;
        self.host_inputs(stream, input.token, input.pos)?;
        self.held = input.pos + 1;
        if let Some(t) = self.tap.as_mut() {
            t.stand(input.pos, 1);
        }
        Ok(())
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        crate::step::enqueue(gpu, w, self, head)
    }

    /// The engram history back to a fresh sequence, the table's rows a stopped call left read ahead
    /// dropped, the position to 0, the slots a long prompt lent holding their experts again, the cache
    /// rooms' pages given back, the host tier settled, a fork a failed step left open joined and every
    /// checkpoint dropped. The other stores need nothing: a window layer's flash
    /// reads only the slots its position reaches, a sparse layer's selector only the pools and
    /// rows before its count, and each row below the count is written by its own step first.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let t0 = Instant::now();
        self.giveback.phases = GivePhases::default();
        if let Some((hash, hist)) = self.host.hash.as_mut() {
            *hist = hash
                .new_mapped_history()
                .map_err(|e| GpuError::plan(WHAT, e))?;
        }
        if let Some(table) = self.host.table.as_mut() {
            table.read.restart();
        }
        self.giveback.phases.clear = t0.elapsed();
        self.join_forks();
        self.settle_bulk()?;
        self.settle_rooms()?;
        if let Some(p) = self.placed.as_mut() {
            let t_settle = Instant::now();
            p.reset(gpu.stream())?;
            self.giveback.phases.settle = t_settle.elapsed();
        }
        self.held = 0;
        self.ckpt.clear();
        self.drop_verify();
        self.untap();
        self.giveback.phases.body = t0.elapsed();
        Ok(())
    }

    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        let t = Instant::now();
        let done = self.give_back_at_reset(gpu, parked_keep);
        self.giveback.phases.body += t.elapsed();
        done
    }

    fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        self.free_card_room_elastic(site, want)
    }

    /// `attention.layer_norm_rms_epsilon`: every block norm's, the head's included.
    fn head_eps(&self) -> f32 {
        self.sh.eps
    }

    fn resident_bytes(&self) -> usize {
        self.store_bytes()
            + self.acts.bytes()
            + self.side.as_ref().map_or(0, |s| s.acts.bytes())
            + self.s.leg.bytes()
            + self.placed.as_ref().map_or(0, Placed::device_bytes)
            + self.pass_device_bytes()
            + self.verify_device_bytes()
            + self.tap.as_ref().map_or(0, DraftTap::bytes)
    }

    fn layers(&self) -> Range<usize> {
        0..self.layers.len()
    }

    fn host(&mut self) -> Option<&mut Body> {
        self.placed.is_some().then_some(self)
    }
}

/// Why a tier accessor of a whole-card load panics: the seat reads the host tier only of the
/// placed load it opened.
const WHOLE_CARD: &str =
    "hy4::Body: a whole-card load has no host tier (the seat opens the placed load)";

impl TierBody for Body {
    type Experts = HostRun;

    fn hybrid(&self) -> &Hybrid<HostRun> {
        self.placed.as_ref().expect(WHOLE_CARD).hybrid()
    }

    fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        self.placed.as_mut().expect(WHOLE_CARD).hybrid_mut()
    }

    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        self.placed.as_mut().and_then(TierBody::residency_parts)
    }

    fn residency_ready(&mut self) -> Result<(), GpuError> {
        self.settle_bulk()
    }

    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        match self.placed.as_mut() {
            Some(placed) => placed.serve_chain(chain),
            None => Err(GpuError::shape(WHAT, WHOLE_CARD)),
        }
    }
}

impl Body {
    /// What a cut to at most `n` positions of a model standing at `pos` keeps, and why: every
    /// position, the empty model, or the nearest checkpoint at or below `n`. After a call that
    /// failed part-way the stores hold other positions than `pos`, so only a checkpoint is kept.
    #[must_use]
    pub fn kept(&self, n: u32, pos: u32) -> Kept {
        if self.held == pos {
            self.ckpt.copies.kept(n, pos)
        } else {
            self.ckpt.copies.kept(n.min(pos), self.held)
        }
    }

    /// The checkpoints: their positions, their slots, what they have done.
    #[must_use]
    pub fn checkpoints(&self) -> &Checkpoints {
        &self.ckpt.copies
    }

    /// A checkpoint at `pos`, the position the model stands at, after any waiting cut: the window
    /// and index rings copied to a host slot and the engram history cloned beside them, or nothing
    /// where one stands. Refused by name when the stores hold other positions. Waits for the
    /// copies.
    pub fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        self.held_at(pos)?;
        self.apply_cut(gpu.stream())?;
        let hist = self.host.hash.as_ref().map(|(_, hist)| hist.clone());
        self.copy_rings(gpu, pos, hist)
    }

    /// The rings copied to a host slot as the checkpoint at `pos`, `hist` the engram history there;
    /// nothing where one stands.
    fn copy_rings(&mut self, gpu: &Gpu, pos: u32, hist: Option<History>) -> Result<Take, GpuError> {
        let Body { stores, ckpt, .. } = self;
        let mut lent = copied(stores)?;
        let mut rings: Vec<&mut DeviceBuffer<f32>> = lent.iter_mut().map(|w| &mut **w).collect();
        let take = ckpt.copies.take(gpu.stream(), pos, &mut rings)?;
        if matches!(take, Take::Copy { .. })
            && let Some(hist) = hist
        {
            ckpt.hists.push((pos, hist));
        }
        ckpt.prune();
        Ok(take)
    }

    /// The waiting cut carried out: each ring from its checkpoint's slot, or zeroed for the empty
    /// model. Nothing, and no allocation, when no cut waits. Waits for the copies; the first
    /// device call after a cut runs it ([`ChainBody::refresh`], a prompt call). A verify that still
    /// waits for its commit is committed whole first: the model stands past every row of it.
    pub(crate) fn apply_cut(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if let Some((_, m)) = self.verify_waits() {
            self.settle_verify(stream, m)?;
        }
        if !self.ckpt.copies.pending() {
            return Ok(());
        }
        let Body { stores, ckpt, .. } = self;
        let mut lent = copied(stores)?;
        let mut rings: Vec<&mut DeviceBuffer<f32>> = lent.iter_mut().map(|w| &mut **w).collect();
        ckpt.copies.apply(stream, &mut rings)
    }

    /// Join the fork a step or a verify left open when an error stopped it between a fork and its
    /// join: the next one could not fork. Nothing, and no driver call, when none is open.
    fn join_forks(&mut self) {
        if let Some(side) = self.side.as_mut() {
            drop(side.branch.walk());
        }
        if let Some(rows) = self.rows.as_deref_mut() {
            rows.join();
        }
    }

    /// A cut to `pos`: nothing at the position the stores stand at; the empty model at 0; else the
    /// checkpoint at `pos`, its rings copied back at the next device call and its engram history
    /// now. Any other position is refused by name ([`Body::kept`] says what a cut keeps).
    pub fn cut(&mut self, pos: u32) -> Result<(), GpuError> {
        self.join_forks();
        self.ckpt.copies.cut(pos, self.held)?;
        let was = std::mem::replace(&mut self.held, pos);
        if pos == was {
            return Ok(());
        }
        // Every ring and the history come from the checkpoint: a verify past it is gone whole.
        self.drop_verify();
        self.untap();
        let back = match self.host.hash.as_ref() {
            None => None,
            Some((hash, _)) if pos == 0 => Some(
                hash.new_mapped_history()
                    .map_err(|e| GpuError::plan(WHAT, e)),
            ),
            Some(_) => Some(
                self.ckpt
                    .hists
                    .iter()
                    .find(|(at, _)| *at == pos)
                    .map(|(_, h)| h.clone())
                    .ok_or_else(|| {
                        GpuError::shape(WHAT, format!("no engram history at the checkpoint {pos}"))
                    }),
            ),
        };
        self.ckpt.prune();
        match (back, self.host.hash.as_mut()) {
            (Some(Ok(h)), Some((_, hist))) => *hist = h,
            (Some(Err(e)), _) => {
                // The stores are planned back and the history is not: no step continues.
                self.held = u32::MAX;
                return Err(e);
            }
            _ => {}
        }
        Ok(())
    }

    /// Refused by name unless the stores hold `pos` positions: a call that failed part-way left
    /// the stores and the engram history between positions, so a checkpoint of them would hold a
    /// state no position has.
    fn held_at(&self, pos: u32) -> Result<(), GpuError> {
        if self.held == pos {
            return Ok(());
        }
        Err(GpuError::shape(
            WHAT,
            format!(
                "a checkpoint at position {pos} on stores that hold {} (a call failed part-way: \
                 cut back to a checkpoint or reset first)",
                if self.held == u32::MAX {
                    "no position".to_string()
                } else {
                    format!("{} positions", self.held)
                }
            ),
        ))
    }
}

impl Marked for Body {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.ckpt.copies.marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.copies.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        Body::checkpoint(self, gpu, pos)
    }
}

/// The last id of a closing call writes one slot of each ring, position `p`'s own. A window layer's
/// ring of `W` rows held `p - W` there, and the next read at `p` takes `p - W + 1 ..= p`; the index
/// ring is longer than the open pool. So the rings still hold position `p`, and the engram history
/// alone has moved on.
impl Closing for Body {
    type Behind = Option<History>;

    fn behind(&self, ids: &[u32]) -> Result<Option<History>, GpuError> {
        Ok(self.host.hash.as_ref().map(|(_, hist)| {
            let mut hist = hist.clone();
            for &id in ids {
                hist.push(id);
            }
            hist
        }))
    }

    fn checkpoint_behind(
        &mut self,
        gpu: &Gpu,
        pos: u32,
        behind: Option<History>,
    ) -> Result<Take, GpuError> {
        self.held_at(pos + 1)?;
        if let Some(hist) = &behind
            && hist.next_pos() != u64::from(pos)
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a checkpoint at position {pos} with the engram history of position {}",
                    hist.next_pos()
                ),
            ));
        }
        self.copy_rings(gpu, pos, behind)
    }
}

impl Rollback for Body {
    /// A cut to `pos` ([`Body::cut`]): a position where a checkpoint stands, refused by name at
    /// any other (a window layer's ring and the engram history hold the position they stand at
    /// alone); the card work waits for the next device call.
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        self.cut(pos)
    }

    /// The commit of the verify that waits when `pos` lies in it: the rows below `pos` kept, the
    /// others taken back ([`Body::settle_verify`]). Any other position is a cut
    /// ([`Rollback::rollback`]).
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        if let Some((pos0, m)) = self.verify_waits()
            && let Some(kept) = pos.checked_sub(pos0)
            && kept as usize <= m
        {
            return self.settle_verify(gpu.stream(), kept as usize);
        }
        self.cut(pos)
    }
}

impl Slots for Body {
    type Seq = Seq;

    /// A sequence of the live one's store shapes at position 0 with a fresh engram history. Load
    /// time only; a card without the stores' bytes that no position's reach decides is refused by
    /// name (the cache rooms back their pages as the sequence grows).
    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        let need: usize = self.stores.iter().map(Store::fixed_bytes).sum();
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(GpuError::shape(
                WHAT,
                format!("a sequence's stores are {need} B and the card has {free} B free"),
            ));
        }
        let handle = gpu.stream_handle();
        let stores = self
            .layers
            .iter()
            .zip(&self.decl)
            .map(|(layer, d)| Store::new(&handle, &self.sh, (d, self.kv), layer.dsa))
            .collect::<Result<Vec<_>, _>>()?;
        let hist = match &self.host.hash {
            Some((hash, _)) => Some(
                hash.new_mapped_history()
                    .map_err(|e| GpuError::plan(WHAT, e))?,
            ),
            None => None,
        };
        let ckpt = Points::new(gpu, self.ckpt.copies.lens().to_vec(), self.sh.ctx)?;
        Ok(Seq {
            stores,
            hist,
            held: 0,
            ckpt,
        })
    }

    /// The stores, the engram history, the position and the checkpoints exchanged: pointer moves
    /// only, after a verify that still waits is committed whole. A parked sequence of another
    /// layout is refused by name.
    fn swap_seq(&mut self, gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        let same = self.stores.len() == seq.stores.len()
            && self
                .stores
                .iter()
                .zip(&seq.stores)
                .all(|(a, b)| a.bytes() == b.bytes())
            && self.host.hash.is_some() == seq.hist.is_some();
        if !same {
            return Err(GpuError::shape(
                WHAT,
                "a parked sequence of another store layout",
            ));
        }
        // The verify's rows are the live sequence's alone.
        if let Some((_, m)) = self.verify_waits() {
            self.settle_verify(gpu.stream(), m)?;
        }
        self.untap();
        std::mem::swap(&mut self.stores, &mut seq.stores);
        if let (Some((_, hist)), Some(other)) = (self.host.hash.as_mut(), seq.hist.as_mut()) {
            std::mem::swap(hist, other);
        }
        std::mem::swap(&mut self.held, &mut seq.held);
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        Ok(())
    }

    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }

    fn parked_unbacked_floor(&self, seq: &Seq) -> u64 {
        let Some(floor) = self.kv_floor else {
            return 0;
        };
        seq.stores
            .iter()
            .filter_map(|store| match store {
                Store::Dsa(d) => Some(d.cache.unbacked_within(floor)),
                Store::Swa { .. } => None,
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::write::{Layout, TensorDecl, Writer};

    /// A file of one `token_embd` of type `ty`, `[hidden, vocab]`, its bytes zero.
    fn embedding_file(ty: GgmlType, hidden: u64, vocab: u64) -> Split {
        let dir =
            std::env::temp_dir().join(format!("bloomery-hy4-embd-{}-{ty}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        let path = dir.join("embd.gguf");
        let dims = vec![hidden, vocab];
        let nbytes = gguf::tensor_bytes(
            ty.blck_size().expect("a block size"),
            ty.type_size().expect("a type size"),
            &dims,
        )
        .expect("the tensor's bytes");
        let decl = TensorDecl {
            name: names::token_embd(),
            dims,
            type_id: ty.as_u32(),
            nbytes,
        };
        let layout = Layout::new(&[], vec![decl]).expect("a layout");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the file"));
        let mut writer = Writer::new(file, layout).expect("a writer");
        writer
            .tensor(&names::token_embd(), &vec![0u8; nbytes as usize])
            .expect("the tensor");
        writer.finish().expect("a finished file");
        let split = Split::open(&path).expect("the file opens");
        std::fs::remove_dir_all(&dir).expect("the temp dir");
        split
    }

    /// An embedding of a type that reads a tensor scale (NVFP4) is refused by name, since the
    /// host's `dequant_row` rows would leave the scale out; a q8_0 one is read as its rows.
    /// Mutant: `embd_rows` asks `has_dequant`.
    #[test]
    fn an_embedding_that_reads_a_tensor_scale_is_refused_by_name() {
        let err = embd_rows(&embedding_file(GgmlType::NVFP4, 64, 2), 64, 2)
            .expect_err("an NVFP4 embedding is refused")
            .to_string();
        assert!(err.contains(&names::token_embd()), "{err}");
        let (ty, row_bytes) =
            embd_rows(&embedding_file(GgmlType::Q8_0, 32, 2), 32, 2).expect("a q8_0 embedding");
        assert_eq!((ty, row_bytes), (GgmlType::Q8_0, 34));
    }
}
