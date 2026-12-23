//! The attention sub-layer of the V4.1 step: HC_PRE, the query and latent
//! paths, the compressor and the index keys where the layer owns them, the
//! attention over the window and the compressed rows, the output projection
//! and HC_POST with the next fold. See [`super`] for the piece contract.
//!
//! One [`AttnChain`] serves every layer of a card: what a layer launches
//! follows from its kind ([`LayerKind`] and the plan's stream of its ratio),
//! never from its number, and the scratch between the launches is shared,
//! since the layers run one after another on one stream. Per layer:
//!
//! 1. HC_PRE of the streams the sub-layer reads — the `pre`, `post` and
//!    `comb` that HC_POST and the ffn's fold take. The body reads the fold
//!    the previous sub-layer left, never this HC_PRE's (the lag), so HC_PRE
//!    runs on the piece's [`Branch`] beside steps 2–8, forked from the
//!    sub-layer's start and joined right before HC_POST;
//! 2. the attention norm of that fold, with its q8_1 form on a layer that
//!    owns a compressor, whose q3_K projections read it, or whose q_a and kv
//!    are K-quants ([`crate::dense`]);
//! 3. on a compressor's layer: its kv projection (and its gate projection
//!    above ratio 1), the pooled row — or, at ratio 1, the token's row — with
//!    its norm, rope and f16 cache row, then the index key of the pre-rope
//!    row. These run every step; the image's group count decides whether a
//!    row and a key are written;
//! 4. the query: q_a, its norm (with its q8_1 form when q_b is a K-quant),
//!    q_b and the tail rope;
//! 5. the latent row: kv, then its norm, tail rope, f16 slot in the ring and
//!    f16 row in the ring's shadow;
//! 6. on a layer that runs the indexer: the query's projection of q_a's norm,
//!    the weights' projection of the normed input (in q8_1, quantized here on
//!    a layer that owns no compressor), the score pass and the top-k pass,
//!    which write the stream's list — around them, on a file with a candidate
//!    mask, the mask's launches (`bloomery_gpu::cand`): the source layer's
//!    block keys and selection into its row's kept lists after its own
//!    top-k, each consumer's compaction over that row's kept lists between
//!    its passes and the remap of its list's slots after them. The kept
//!    lists are the piece's, one set a row of words like the words
//!    themselves, so a row's consumers read what its source wrote this pass
//!    whatever the other rows run between them;
//! 7. the attention over the window ⧺ the stream's compressed rows read
//!    through the list, then the inverse rope of its output;
//! 8. wo_a, its groups in one launch (`q8_0_gemv_heads`, the q8_1 form of
//!    the heads and `dense`'s Q3_K block diagonal, `dense`'s Q5_K one, or
//!    `mxfp8_gemv`'s block diagonal), and wo_b (with its
//!    input's q8_1 form first when it is a K-quant);
//! 9. HC_POST and the ffn's fold in one launch.
//!
//! Projections that read the same q8_1 activation run as one launch where
//! [`join_projections`] joined their Q3_K rows at load: q_a, kv and the
//! indexer's weights projection, launched before step 4 (steps 4, 5 and 6
//! then launch none of theirs); q_b with the indexer's query projection in
//! step 4; a gated compressor's kv and gate in step 3. The launch is the
//! same `q3k_gemv` over the same rows — each output row the bits its own
//! tensor's launch writes — into one buffer of which each projection's
//! output is a part ([`PartedBuffer`]). Any other format keeps the separate
//! launches.
//!
//! A layer attends the rows its stream's source layer writes
//! (`stream.kv_source`) and the list its top-k source layer selected this
//! step (`stream.topk_source`); the caller passes that layer's buffers
//! ([`Compressed`], [`Selection`]). The launches are the same at every
//! depth: while the visible count is at most `top_k`, the score pass does
//! nothing and the list is the identity `0..n_vis`, over which the
//! selected-row attention is the prefix attention bit for bit. `top_k` is a
//! load-time constant — the stride of the list and a word of the piece's own
//! copy, which the indexer reads.
//!
//! The step's integers and rope tables come from the step image, whose
//! layout is not the launches': the attention takes a token's window length
//! and compressed count as one pair, the compressor its [`CompGeom`] words.
//! [`AttnChain::enqueue_step`] gathers them once a step, one
//! `StepKernels::enqueue_gather` launch, into the piece's own words in the
//! layouts the launches read ([`WordsLayout`]); every layer then reads
//! windows of those words. The gather's pairs are fixed at load from the
//! image's layout.

use bloomery_gpu::DeviceBufferRaw;
use std::mem::{ManuallyDrop, size_of};
use std::ops::Range;

use bloomery_gpu::cand::{CandKernels, CandScratch, CandShape, CompactArgs, RemapArgs, SelectArgs};
use bloomery_gpu::fused::FusedKernels;
use bloomery_gpu::host::bulk::Rooms;
use bloomery_gpu::host::rank::Sums;
use bloomery_gpu::index_key;
use bloomery_gpu::indexer::{self, IndexerArgs, IndexerKernels, IndexerScratch};
use bloomery_gpu::model::{Q8_0GemvHeadsArgs, StepKernels};
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{
    Branch, DeviceTensor, FaultSink, Gpu, GpuError, PartedBuffer, Q8Act, Window, capturing,
};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::quant::GgmlType;
use model::arch::deepseek41::hparams::{CandidateRole, Hparams, LayerKind};
use model::arch::deepseek41::names;
use model::arch::deepseek41::plan::Planner;
use model::arch::kv_quant::KvSideFmt;

use crate::attn::{self as attn_op, AttnArgs, AttnKernels, CommitArgs, SelectedRows, Staged};
use crate::chain::join::TRUNK;
use crate::compress::{
    self, CompGeom, CompressKernels, PoolArgs, RowsArgs, W_GROUPS, W_PERSISTS, w_persist, w_read,
    w_row,
};
use crate::dense::{Dense, DenseKernels};
use crate::index_key::{CompIndexKeyKernels, IndexKeyArgs};
use crate::params::{ImageLayout, Table};
use crate::rope::{KvAppendArgs, RopeKernels, TailShape};
use bloomery_gpu::hc::{
    HC_MAX_TOKENS, HC_MIX, HC_PIECE, HC_STREAMS, HcFn, HcFnArgs, HcKernels, HcPostArgs,
    HcPreScratch,
};
use bloomery_gpu::token_major::TokenMajor;

mod batch;

pub use batch::{AttnBatch, BatchIo, ChunkCaches, ChunkSource, SUB_TOKENS, WideProj};

const WHAT: &str = "deepseek41 AttnChain";

/// The compressed rows a layer's attention reads, and what it writes.
pub enum Compressed<'a> {
    /// A window-only layer: no stream.
    None,
    /// A layer that attends a stream another layer's compressor writes: the
    /// rows of `stream.kv_source`, as they stand after that layer ran.
    Read(&'a DeviceTensor<u16>),
    /// A layer that owns its stream's compressor.
    Source(SourceIo<'a>),
}

/// A compressor's buffers: written this step, and the rows read by the same
/// layer's attention.
pub struct SourceIo<'a> {
    /// The stream's compressed rows, `⌈ctx_max / ratio⌉` of the latent width.
    pub rows: &'a mut DeviceTensor<u16>,
    /// The index keys, on a layer that owns them: as many rows of the index
    /// key width.
    pub keys: Option<&'a mut DeviceTensor<u16>>,
    /// Above ratio 1, the compressor's ring: the `ratio` latest projections,
    /// values and scores.
    pub ring: Option<(&'a mut DeviceTensor<f32>, &'a mut DeviceTensor<f32>)>,
}

/// The buffers one layer's attention sub-layer shares with the rest of the
/// step.
pub struct AttnIo<'a> {
    /// The hyper-connection streams the sub-layer reads: `streams · n_embd`.
    pub streams_in: &'a DeviceBuffer<f32>,
    /// The folded input the previous sub-layer left: `n_embd`.
    pub fold_in: &'a DeviceBuffer<f32>,
    /// The streams after HC_POST.
    pub streams_out: &'a mut DeviceBuffer<f32>,
    /// The ffn's folded input.
    pub fold_out: &'a mut DeviceBuffer<f32>,
    /// The layer's raw window ring: `min(ctx_max, window)` latent rows in f16.
    pub ring: &'a mut DeviceTensor<u16>,
    /// The ring's shadow: `ctx_max` latent rows in f16, one per position. The
    /// append writes it; nothing in the step reads it.
    pub shadow: &'a mut DeviceTensor<u16>,
    pub compressed: Compressed<'a>,
    pub selection: Selection<'a>,
}

/// The list a layer's attention reads its compressed rows through:
/// [`AttnChain::list_len`] entries, of which the first `min(n_vis, top_k)`
/// are live.
pub enum Selection<'a> {
    /// A window-only layer.
    None,
    /// A layer that attends the list its stream's top-k source layer wrote
    /// earlier in the step.
    Read(&'a DeviceBuffer<u32>),
    /// A layer that runs the indexer: it scores its key source's index keys
    /// and writes `list`. `keys` are those keys when another layer owns them;
    /// `None` when the layer owns them, and they come in its [`SourceIo`].
    Run {
        keys: Option<&'a DeviceTensor<u16>>,
        list: &'a mut DeviceBuffer<u32>,
    },
}

/// Where a chunk of a prompt batch stages its latent rows
/// ([`AttnChain::enqueue_batch_layer`]): a ring of `rows.rows()` rows — the
/// batch's chunk size — position `p` in row `p % rows.rows()`, which the
/// chunk's append writes and its attention reads beside the window ring
/// until its commit copies them into it.
pub struct StageIo<'a> {
    pub rows: &'a mut DeviceTensor<u16>,
    /// The chunk's first position, as the host planned it: the staging row
    /// of its first token is `first % rows.rows()`, and none of its tokens
    /// passes the staging's last row.
    pub first: usize,
}

/// Where the words the launches read sit in the piece's copy, in u32 words;
/// fixed at load, like the image's own layout.
#[derive(Clone, Debug)]
pub struct WordsLayout {
    /// Each token's position, in order: the latent append's; token 0's is a
    /// staged chunk's first.
    pub pos: usize,
    /// A window-only layer's attention counts, per token: the window length,
    /// then 0.
    pub window_vis: usize,
    /// The rope tables, in [`Table::ALL`] order: each the tokens' tables in
    /// token order.
    pub tables: [usize; 4],
    /// The indexer's `top_k`: written at load, never gathered.
    pub top_k: usize,
    /// Per stream of the plan, in its order.
    pub streams: Vec<StreamWords>,
    /// Words in the copy.
    pub len: usize,
}

/// One stream's words in the piece's copy.
#[derive(Clone, Debug)]
pub struct StreamWords {
    /// The geometry its compressor launches with.
    pub geom: CompGeom,
    /// Its layers' attention counts, per token: the window length, then the
    /// compressed rows visible.
    pub vis: usize,
    /// The compressed rows each token sees, in token order — the indexer's
    /// counts. One token's is the second word of its pair.
    pub nvis: usize,
    /// The compressor's step words, [`CompGeom::words`] of them.
    pub step: usize,
    /// The compressor's rope tables: a row table per group slot above ratio
    /// 1, the token's YaRN table at ratio 1.
    pub cs: usize,
}

/// The piece's intermediate buffers, as the last enqueued layer left them —
/// scratch that the next layer overwrites; what a gate reads node by node.
pub struct AttnTaps<'a> {
    /// HC_PRE's result: `pre`, `post`, then `comb` row-major.
    pub hc: &'a DeviceBuffer<f32>,
    /// The attention norm of the folded input.
    pub normed: &'a DeviceBuffer<f32>,
    /// q_a, then its norm.
    pub q_a: &'a DeviceBuffer<f32>,
    pub q_a_normed: &'a DeviceBuffer<f32>,
    /// The query heads after the tail rope.
    pub q: &'a DeviceBuffer<f32>,
    /// The latent projection, and the row normed and roped in f32.
    pub kv: &'a DeviceBuffer<f32>,
    pub kv_row: &'a DeviceBuffer<f32>,
    /// The attention output after the inverse rope.
    pub y: &'a DeviceBuffer<f32>,
    /// wo_a's output, group `g` at `g · o_lora_rank`, and wo_b's.
    pub wo_a: &'a DeviceBuffer<f32>,
    pub out: &'a DeviceBuffer<f32>,
    /// On a compressor's layer: its projections, the pre-rope row and the
    /// index key's projection.
    pub source: Option<SourceTaps<'a>>,
    /// What the last indexer layer enqueued left.
    pub select: Option<SelectTaps<'a>>,
}

/// The indexer's buffers as the last indexer layer left them.
pub struct SelectTaps<'a> {
    /// The plan stream it scored.
    pub stream: usize,
    /// The query after its rope and transform, `HEADS · HEAD_DIM`.
    pub q: &'a DeviceBuffer<f32>,
    /// The scaled weights, `HEADS`.
    pub w: &'a DeviceBuffer<f32>,
    /// The scores of the rows below `n_vis`, on a layer that selected; on a
    /// consumer of the candidate mask, a selecting token's first `n_c` in
    /// slot order (its compaction's).
    pub scores: &'a DeviceBuffer<f32>,
    /// On a layer the candidate mask gives a role: its row's kept lists,
    /// `blocks` entries a token.
    pub kept: Option<&'a DeviceBuffer<u32>>,
    /// On a consumer, with the tap armed ([`AttnChain::arm_cand_tap`]): its
    /// scores before the compaction.
    pub unmasked: Option<&'a DeviceBuffer<f32>>,
}

/// A compressor layer's intermediate buffers.
pub struct SourceTaps<'a> {
    pub kv: &'a DeviceBuffer<f32>,
    pub score: &'a DeviceBuffer<f32>,
    pub pre: &'a DeviceBuffer<f32>,
    pub key: &'a DeviceBuffer<f32>,
}

/// The gather's pairs while they are laid out: image word → the piece's word.
#[derive(Default)]
struct Pairs {
    src: Vec<u32>,
    dst: Vec<u32>,
    len: usize,
}

impl Pairs {
    /// `n` words of the copy, from a four-word boundary.
    fn alloc(&mut self, n: usize) -> usize {
        let at = self.len.next_multiple_of(4);
        self.len = at + n;
        at
    }

    fn copy(&mut self, from: u32, to: usize) -> Result<(), GpuError> {
        let to = u32::try_from(to).map_err(|_| GpuError::Shape {
            what: WHAT,
            detail: format!("word {to} of the step words passes u32"),
        })?;
        self.src.push(from);
        self.dst.push(to);
        Ok(())
    }

    /// A field of the copy that takes the image words `from`, in order.
    fn field(&mut self, from: &[u32]) -> Result<usize, GpuError> {
        let at = self.alloc(from.len());
        for (i, &w) in from.iter().enumerate() {
            self.copy(w, at + i)?;
        }
        Ok(at)
    }
}

/// The gather's pairs and the copy's layout for images of `layout`, streams
/// of caches sized for `ctx_max` positions. An image whose every word holds
/// its own index, read through the layout's view, names each field's
/// offsets; the image layout keeps its offset arithmetic to itself.
fn plan_words(
    layout: &ImageLayout,
    ctx_max: usize,
) -> Result<(WordsLayout, Vec<u32>, Vec<u32>), GpuError> {
    let n = u32::try_from(layout.words()).map_err(|_| GpuError::Shape {
        what: WHAT,
        detail: format!("an image of {} words", layout.words()),
    })?;
    let probe: Vec<u32> = (0..n).collect();
    let img = layout.view(&probe)?;
    let dims = layout.dims();
    let (nd, m) = (dims.rope_dims, dims.tokens);
    let mut p = Pairs::default();
    let toks: Vec<_> = (0..m).map(|t| img.token(t)).collect();
    let pos = p.field(&toks.iter().map(|t| t.pos).collect::<Vec<_>>())?;
    let window_vis = p.alloc(2 * m);
    for (t, tok) in toks.iter().enumerate() {
        p.copy(tok.len, window_vis + 2 * t)?;
    }
    let mut tables = [0; 4];
    for (at, table) in tables.iter_mut().zip(Table::ALL) {
        *at = p.alloc(m * nd);
        for t in 0..m {
            for (j, &w) in img.table(t, table).iter().enumerate() {
                p.copy(w, *at + t * nd + j)?;
            }
        }
    }
    let top_k = p.alloc(1);
    let yarn = tables[table_index(Table::YarnForward)];
    let mut streams = Vec::with_capacity(layout.streams().len());
    for (s, sl) in layout.streams().iter().enumerate() {
        let f = img.stream(s);
        let (r, gm) = (sl.ratio as usize, sl.group_slots);
        let geom = CompGeom {
            ratio: r,
            max_groups: gm,
            tokens: m,
            rows: ctx_max.div_ceil(r),
        };
        let vis = p.alloc(2 * m);
        for (t, tok) in toks.iter().enumerate() {
            p.copy(tok.len, vis + 2 * t)?;
            p.copy(f.n_visible[t], vis + 2 * t + 1)?;
        }
        // One token's count is its pair's second word; more tokens keep
        // theirs in order too, as the indexer reads them.
        let nvis = if m == 1 {
            vis + 1
        } else {
            p.field(&f.n_visible[..m])?
        };
        let step = p.alloc(geom.words());
        p.copy(f.groups, step + W_GROUPS)?;
        for (g, &w) in f.state_write.iter().enumerate() {
            p.copy(w, step + w_row(g))?;
        }
        for (i, &w) in f.state_read.iter().enumerate() {
            p.copy(w, step + w_read(gm, r, 0, 0) + i)?;
        }
        // A ratio-1 stream keeps no ring: `CompGeom::pack` drops its kept
        // tokens, and so does the copy.
        if r > 1 {
            p.copy(f.persists, step + W_PERSISTS)?;
            for (j, &w) in f.persist_src.iter().enumerate() {
                p.copy(w, step + w_persist(gm, r, j))?;
            }
            for (j, &w) in f.persist_dst.iter().enumerate() {
                p.copy(w, step + w_persist(gm, r, r + j))?;
            }
        }
        let cs = if r > 1 {
            let at = p.alloc(gm * nd);
            for g in 0..gm {
                let t = img.row_table(s, g).ok_or_else(|| GpuError::Shape {
                    what: WHAT,
                    detail: format!("stream {s} of ratio {r} has no row table {g}"),
                })?;
                for (j, &w) in t.iter().enumerate() {
                    p.copy(w, at + g * nd + j)?;
                }
            }
            at
        } else {
            yarn
        };
        streams.push(StreamWords {
            geom,
            vis,
            nvis,
            step,
            cs,
        });
    }
    let len = p.len.next_multiple_of(4);
    let words = WordsLayout {
        pos,
        window_vis,
        tables,
        top_k,
        streams,
        len,
    };
    Ok((words, p.src, p.dst))
}

/// The piece's copy of the step words before any gather: zero, but for the
/// word no gather writes, `top_k`.
fn constant_words(layout: &WordsLayout, top_k: usize) -> Result<Vec<f32>, GpuError> {
    let k = u32::try_from(top_k).map_err(|_| GpuError::Shape {
        what: WHAT,
        detail: format!("a top_k of {top_k} passes u32"),
    })?;
    let mut host = vec![0.0f32; layout.len];
    host[layout.top_k] = f32::from_bits(k);
    Ok(host)
}

/// `t`'s place in [`Table::ALL`]: its declaration order, which the const
/// block below holds equal to the order of `ALL`.
const fn table_index(t: Table) -> usize {
    t as usize
}

const _: () = {
    let mut i = 0;
    while i < Table::ALL.len() {
        assert!(
            table_index(Table::ALL[i]) == i,
            "Table::ALL lists the tables in declaration order"
        );
        i += 1;
    }
};

/// The piece's copies of the step words, one per row, and the gather that
/// fills them. A pass whose rows run one layer apart interleaves the rows'
/// layers, and each layer reads its own row's words.
struct Words {
    layout: WordsLayout,
    /// Per row, the words; u32 fields are read through u32 views.
    bufs: Vec<DeviceBuffer<f32>>,
    src: DeviceBuffer<u32>,
    dst: DeviceBuffer<u32>,
    pairs: usize,
    /// Words of the image the pairs index.
    image_len: usize,
}

impl Words {
    /// Row `row`'s copy with the layout.
    fn of(&self, row: usize) -> Result<RowWords<'_>, GpuError> {
        let buf = self.bufs.get(row).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("row {row} of a piece of {} rows", self.bufs.len()),
        })?;
        Ok(RowWords {
            layout: &self.layout,
            buf,
        })
    }
}

/// One row's copy of the step words, as one layer's launches read it.
#[derive(Clone, Copy)]
struct RowWords<'a> {
    layout: &'a WordsLayout,
    buf: &'a DeviceBuffer<f32>,
}

impl<'a> RowWords<'a> {
    /// `len` `T` of the row's copy from word `off` of its f32 buffer.
    fn view<T>(&self, off: usize, len: usize) -> Result<Window<'a, T>, GpuError> {
        Window::<T>::of(self.buf, off * size_of::<f32>(), len)
    }
}

/// The sizes every layer launches with.
struct Dims {
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    /// wo_a's row width: one group's heads.
    group_k: usize,
    rope_dims: usize,
    /// `attention.layer_norm_rms_epsilon`.
    eps: f32,
    hc_eps: f32,
    hc_iters: u32,
    /// The softmax scale, `1 / sqrt(head_dim)`.
    scale: f32,
    /// Storage format of compressed stream rows (`F16`, `Q8_0`, `Hq4_1`, `Hq4`, or `Hq3`).
    pub(super) comp_kv: KvSideFmt,
}

/// The weight names of one layer's attention, built at load.
struct Names {
    hc_fn: String,
    hc_scale: String,
    hc_base: String,
    norm: String,
    q_a: String,
    q_a_norm: String,
    q_b: String,
    kv: String,
    kv_norm: String,
    sinks: String,
    out_a: String,
    out_b: String,
    /// The derived row join of q_a, kv (and on an indexer layer the
    /// indexer's weights projection) that [`join_projections`] files when
    /// they are Q3_K.
    qkv: String,
    /// The derived row join of q_b and, on an indexer layer, the indexer's
    /// query projection.
    q: String,
}

/// The compressor a layer owns.
struct SourcePlan {
    /// The plan stream it writes.
    stream: usize,
    kv: String,
    /// Its gate projection, above ratio 1.
    gate: Option<String>,
    /// The derived row join of kv and the gate, above ratio 1.
    kv_gate: String,
    norm: String,
    /// The index key's projection and norm, on a layer that owns index keys.
    keys: Option<(String, String)>,
}

/// The indexer a layer runs: its two projections, and whether it owns the
/// index keys it scores.
struct IndexerPlan {
    q_b: String,
    proj: String,
    owns_keys: bool,
}

/// One layer as the piece runs it.
struct LayerPlan {
    names: Names,
    /// The plan stream the layer attends; `None` on a window-only layer.
    stream: Option<usize>,
    source: Option<SourcePlan>,
    indexer: Option<IndexerPlan>,
    /// A bulk load attends its sub-blocks in one launch each
    /// ([`LayerKind::one_launch`]).
    one_launch: bool,
    /// The layer's part in the candidate mask, `None` where the load carries
    /// none or the layer reads no kept list.
    cand: Option<CandidateRole>,
    /// Word offsets of its forward and back rope tables: YaRN on a layer
    /// with a stream, the window rope otherwise.
    forward: usize,
    back: usize,
    /// Those two tables.
    tables: (Table, Table),
}

struct Kernels {
    hc: HcKernels,
    fused: FusedKernels,
    rope: RopeKernels,
    attn: AttnKernels,
    comp: CompressKernels,
    key: CompIndexKeyKernels,
    /// Loaded when a layer of the card runs the indexer.
    index: Option<IndexerKernels>,
    step: StepKernels,
    dense: DenseKernels,
    transpose: TokenMajor,
}

/// The indexer's scratch, present when a layer of the card runs it. Its
/// projections' outputs are parts of the piece's ([`INDEX_W`], [`INDEX_Q`]).
struct SelectScratch {
    /// The step token's normed input in q8_1, on an indexer layer that owns
    /// no compressor (one that does has it in [`SourceScratch::act`]).
    act: Q8Act,
    /// Per token count, per plan stream whose keys a layer scores: the score
    /// and top-k passes' scratch over the stream's rows.
    streams: Vec<Vec<Option<IndexerScratch>>>,
    /// The candidate mask's side, present when a layer of the card carries a
    /// role.
    cand: Option<CandSel>,
    /// The last indexer layer enqueued.
    last: Option<LastSelect>,
}

/// What the last indexer layer enqueued ran over: its token count, plan
/// stream and row, and its part in the candidate mask.
#[derive(Clone, Copy)]
struct LastSelect {
    m: usize,
    stream: usize,
    row: usize,
    role: Option<CandidateRole>,
}

/// The candidate mask's side: the family's kernels, the source's own
/// scratch per token count, the counts view every consumer's compaction
/// writes and its top-k and remap read — one buffer, the passes of a piece
/// running in order on one stream — and per row of words the kept lists the
/// source writes and the consumers of the same row read, which live from the
/// source's layer to the last consumer's.
struct CandSel {
    kernels: CandKernels,
    shape: CandShape,
    /// Per token count 1..=the image's: the source's scratch over the source
    /// stream's rows.
    scratch: Vec<CandScratch>,
    /// `[tokens + 1]`: the counts view [`CandSel::kernels`]'s compaction
    /// writes.
    counts: DeviceBuffer<u32>,
    /// Per row of words: `[tokens × blocks]`, token `t`'s kept blocks at
    /// `t · blocks`.
    kept: Vec<DeviceBuffer<u32>>,
    /// Armed by [`AttnChain::arm_cand_tap`] alone, per token count: a
    /// consumer's scores before its compaction, the last consumer's. Never
    /// in a captured step.
    tap: Option<Vec<DeviceBuffer<f32>>>,
}

/// A compressor layer's scratch.
struct SourceScratch {
    /// The step token's normed input in q8_1, which the q3_K projections
    /// read.
    act: Q8Act,
    /// The kv projection ([`COMP_KV`]) and the gate's ([`COMP_SCORE`]), one
    /// allocation: a joined launch writes both.
    proj: PartedBuffer<f32, 2>,
    /// The pooled row, normed, before the rope: the index key's input.
    pre: DeviceBuffer<f32>,
    act_pre: Q8Act,
    key: DeviceBuffer<f32>,
}

/// The row-major scratch of a piece of more than one token.
struct Raw {
    /// On a card with a compressor layer: the index key's projection over
    /// the geometry's group slots, in the gemv's layout (`y[r·g + c]`),
    /// before its copy group-major ([`bloomery_gpu::token_major`]).
    key: Option<DeviceBuffer<f32>>,
}

struct Scratch {
    hc_pre: HcPreScratch,
    mixes: DeviceBuffer<f32>,
    hc: DeviceBuffer<f32>,
    normed: DeviceBuffer<f32>,
    /// q_a ([`Q_A`]), the latent projection ([`KV`]) and the indexer's
    /// weights projection ([`INDEX_W`], empty on a card without an indexer
    /// layer): the projections of the normed input, one allocation, which a
    /// joined launch writes whole.
    qkv: PartedBuffer<f32, 3>,
    q_a_normed: DeviceBuffer<f32>,
    /// The query heads ([`Q`]) and the indexer's query ([`INDEX_Q`], empty
    /// on a card without an indexer layer): the projections of q_a's norm.
    q: PartedBuffer<f32, 2>,
    /// The latent row in f32, which the append writes beside the ring.
    kv_row: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    wo_a: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    /// The step token's q8_1 forms the K-quant projections read
    /// ([`crate::dense`]): the normed input on a layer that owns no
    /// compressor, q_a's norm, the heads after the inverse rope (one column
    /// per output group) and wo_a.
    acts: Acts,
    /// Present when a layer of the card owns a compressor.
    source: Option<SourceScratch>,
    select: Option<SelectScratch>,
    /// Present on a piece of more than one token.
    raw: Option<Raw>,
}

/// The parts of [`Scratch::qkv`], in row order of its join.
const Q_A: usize = 0;
const KV: usize = 1;
const INDEX_W: usize = 2;
/// The parts of [`Scratch::q`].
const Q: usize = 0;
const INDEX_Q: usize = 1;
/// The parts of [`SourceScratch::proj`].
const COMP_KV: usize = 0;
const COMP_SCORE: usize = 1;

/// [`Scratch::acts`].
struct Acts {
    normed: Q8Act,
    q_a: Q8Act,
    heads: Q8Act,
    wo_a: Q8Act,
}

/// Where the normed input's q8_1 form is, for a layer's K-quant projections.
#[derive(Clone, Copy)]
enum NormedAct {
    /// Nowhere: no projection of the layer reads it.
    None,
    /// The compressor's ([`SourceScratch::act`]).
    Source,
    /// The piece's own ([`Acts::normed`]).
    Own,
}

/// The attention piece of a card's layers: see the module comment.
pub struct AttnChain {
    layers: Range<usize>,
    plans: Vec<LayerPlan>,
    dims: Dims,
    kernels: Kernels,
    words: Words,
    scratch: Scratch,
    /// The stream HC_PRE runs on beside the sub-layer's body. One for the
    /// piece: every fork is joined before the layer's HC_POST, so HC_PRE of
    /// two layers (or rows) never overlap and share [`Scratch::hc_pre`].
    branch: Branch,
    /// The list's stride and the indexer's `top_k`, at most `list_len`.
    top_k: usize,
    /// Entries of a list per token: the file's `top_k`.
    list_len: usize,
    /// Tokens of the image the piece reads: the most a pass runs.
    tokens: usize,
    /// Segments of a query row's attention.
    segs: usize,
    /// Rows of step words made at load, without a call's
    /// ([`AttnChain::open_rows`]).
    own_rows: usize,
}

/// Device bytes of a [`Q8Act`] of `m` columns of `k`: its allocation's
/// formula (`Q8Act::with_k`), which exposes no size of its own.
fn q8act_bytes(m: usize, k: usize) -> usize {
    let n_sb = k / 256;
    m * (64 * n_sb.div_ceil(2) * size_of::<u64>()
        + 256 * n_sb.div_ceil(4) * 4
        + 128 * n_sb.div_ceil(2) * 4
        + 8 * n_sb * 4
        + 2 * n_sb * 4)
}

/// Device bytes of an [`HcPreScratch`] for inputs of `k` values: its
/// allocation's formula, which exposes no size of its own.
fn hc_pre_bytes(k: usize) -> usize {
    let n_pieces = k / HC_PIECE;
    4 * (HC_MIX * n_pieces * HC_MAX_TOKENS + n_pieces * HC_MAX_TOKENS + 1)
}

impl AttnChain {
    /// Zero the source compressor's pooled rows. Every step quantizes all of
    /// them and the index key reads only the groups the step completed, so a
    /// row a faulted step left non-finite would raise on every later step.
    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if let Some(src) = self.scratch.source.as_mut() {
            src.pre.zero_raw(stream)?;
        }
        Ok(())
    }

    /// The piece for `layers` of the model `hp` describes, reading images of
    /// `layout` and caches sized by `planner`'s `ctx_max`: every name,
    /// layer kind, table offset and gather pair resolved, the kernels loaded
    /// and the scratch allocated. One row of step words. Load-time only.
    pub fn new(
        gpu: &Gpu,
        hp: &Hparams,
        layers: Range<usize>,
        layout: &ImageLayout,
        planner: &Planner,
    ) -> Result<AttnChain, GpuError> {
        AttnChain::with_rows(gpu, hp, layers, layout, planner, 1)
    }

    /// [`AttnChain::new`] with `rows` copies of the step words, for a pass
    /// whose rows run one layer apart, or for a prompt group's chunks, a row
    /// each. The scratch is shared: a layer's launches consume it before the
    /// next layer of any row runs.
    pub fn with_rows(
        gpu: &Gpu,
        hp: &Hparams,
        layers: Range<usize>,
        layout: &ImageLayout,
        planner: &Planner,
        rows: usize,
    ) -> Result<AttnChain, GpuError> {
        AttnChain::with_rows_kv(gpu, hp, layers, layout, planner, rows, KvSideFmt::F16)
    }

    /// [`AttnChain::with_rows`] storing compressed stream rows in `comp_kv`.
    pub fn with_rows_kv(
        gpu: &Gpu,
        hp: &Hparams,
        layers: Range<usize>,
        layout: &ImageLayout,
        planner: &Planner,
        rows: usize,
        comp_kv: KvSideFmt,
    ) -> Result<AttnChain, GpuError> {
        let refuse = |detail: String| GpuError::Shape { what: WHAT, detail };
        if rows == 0 {
            return Err(refuse("a piece of no rows".to_string()));
        }
        let dims = layout.dims();
        if !(1..=HC_MAX_TOKENS).contains(&dims.tokens) || dims.rope_dims != hp.rope_dims {
            return Err(refuse(format!(
                "an image of {} tokens and {} rope values; the chain runs 1..={HC_MAX_TOKENS} \
                 tokens a pass and the file's {}",
                dims.tokens, dims.rope_dims, hp.rope_dims
            )));
        }
        if hp.head_dim != attn_op::LATENT
            || hp.head_dim != compress::WIDTH
            || hp.indexer.head_dim != index_key::WIDTH
            || hp.hc.streams != HC_STREAMS
            || hp.o_groups == 0
            || !(hp.n_head * hp.head_dim).is_multiple_of(hp.o_groups)
        {
            return Err(refuse(format!(
                "latent {}, index key {}, {} streams and {} output groups over {} heads: the ops \
                 run a latent of {}, keys of {}, {HC_STREAMS} streams and whole groups",
                hp.head_dim,
                hp.indexer.head_dim,
                hp.hc.streams,
                hp.o_groups,
                hp.n_head,
                attn_op::LATENT,
                index_key::WIDTH
            )));
        }
        if layers.end > hp.n_layer || planner.stream_ratios() != dims.stream_ratios.as_slice() {
            return Err(refuse(format!(
                "layers {layers:?} of {}, streams {:?} planned and {:?} in the image",
                hp.n_layer,
                planner.stream_ratios(),
                dims.stream_ratios
            )));
        }
        let ctx_max = usize::try_from(planner.ctx_max())
            .map_err(|_| refuse(format!("a ctx_max of {} passes usize", planner.ctx_max())))?;
        let (words_layout, src, dst) = plan_words(layout, ctx_max)?;
        let plans = layers
            .clone()
            .map(|l| layer_plan(hp, planner, &words_layout, l))
            .collect::<Result<Vec<_>, _>>()?;

        let list_len = hp.indexer.top_k;
        let any_stream = plans.iter().any(|p| p.stream.is_some());
        let any_indexer = plans.iter().any(|p| p.indexer.is_some());
        if any_stream && list_len == 0 {
            return Err(refuse(
                "an indexer top_k of 0: a stream's rows are read through a list".to_string(),
            ));
        }

        let ctx = gpu.context();
        let stream = gpu.stream();
        let kernels = Kernels {
            hc: HcKernels::load(ctx)?,
            fused: FusedKernels::load(ctx)?,
            rope: RopeKernels::load(ctx)?,
            attn: AttnKernels::load(ctx)?,
            comp: CompressKernels::load(ctx)?,
            key: CompIndexKeyKernels::load(ctx)?,
            index: any_indexer
                .then(|| crate::indexer::kernels(ctx, hp))
                .transpose()?,
            step: StepKernels::load(ctx)?,
            dense: DenseKernels::load(ctx)?,
            transpose: TokenMajor::load(ctx)?,
        };
        let pairs = src.len();
        let constant = constant_words(&words_layout, list_len)?;
        let words = Words {
            bufs: (0..rows)
                .map(|_| DeviceBuffer::from_host(stream, &constant))
                .collect::<Result<Vec<_>, _>>()?,
            src: DeviceBuffer::from_host(stream, &src)?,
            dst: DeviceBuffer::from_host(stream, &dst)?,
            layout: words_layout,
            pairs,
            image_len: layout.words(),
        };

        let m = layout.dims().tokens;
        let q_rows = m * hp.n_head;
        let window_rows = ctx_max.min(hp.window);
        // A stream's rows are read through a list of `top_k` entries: its
        // share of the grid, whatever the stream's height.
        let comp_keys = if any_stream { list_len } else { 0 };
        let segs = attn_op::segments(window_rows, comp_keys);
        let gm = words
            .layout
            .streams
            .iter()
            .map(|s| s.geom.max_groups)
            .max()
            .unwrap_or(1);
        let source = if plans.iter().any(|p| p.source.is_some()) {
            Some(SourceScratch {
                act: Q8Act::with_k(stream, 1, hp.n_embd)?,
                proj: PartedBuffer::zeroed(stream, [m * compress::WIDTH; 2])?,
                pre: DeviceBuffer::zeroed(stream, gm * compress::WIDTH)?,
                act_pre: Q8Act::with_k(stream, gm, compress::WIDTH)?,
                key: DeviceBuffer::zeroed(stream, gm * index_key::WIDTH)?,
            })
        } else {
            None
        };
        let select = if any_indexer {
            let mut indexed = vec![false; words.layout.streams.len()];
            for p in plans.iter().filter(|p| p.indexer.is_some()) {
                let s = p
                    .stream
                    .ok_or_else(|| refuse("an indexer layer that attends no stream".to_string()))?;
                indexed[s] = true;
            }
            // Per token count 1..=m: a prompt batch's chunks run every count
            // up to the image's; a decode piece holds the one count.
            let streams = (1..=m)
                .map(|c| {
                    indexed
                        .iter()
                        .zip(&words.layout.streams)
                        .map(|(&on, sw)| {
                            on.then(|| IndexerScratch::new(stream, c, sw.geom.rows))
                                .transpose()
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            // The candidate mask's side, per token count over the source
            // stream's rows, and the counts view its consumers share.
            let cand = match cand_plan(hp, &plans, layers.start)? {
                None => None,
                Some((shape, st)) => {
                    let n_rows = words.layout.streams[st].geom.rows;
                    Some(CandSel {
                        kernels: CandKernels::load(ctx)?,
                        shape,
                        scratch: (1..=m)
                            .map(|c| CandScratch::new(stream, shape, c, n_rows))
                            .collect::<Result<Vec<_>, _>>()?,
                        counts: DeviceBuffer::zeroed(stream, m + 1)?,
                        kept: (0..rows)
                            .map(|_| DeviceBuffer::zeroed(stream, m * shape.blocks()))
                            .collect::<Result<Vec<_>, _>>()?,
                        tap: None,
                    })
                }
            };
            Some(SelectScratch {
                act: Q8Act::with_k(stream, 1, hp.n_embd)?,
                streams,
                cand,
                last: None,
            })
        } else {
            None
        };
        // The indexer's parts of the joined outputs: a token's on a card
        // with an indexer layer, none otherwise.
        let index_rows = if any_indexer { m } else { 0 };
        let qkv_parts = [
            m * hp.q_lora_rank,
            m * hp.head_dim,
            index_rows * indexer::HEADS,
        ];
        let q_parts = [
            q_rows * hp.head_dim,
            index_rows * indexer::HEADS * indexer::HEAD_DIM,
        ];
        let group_k = hp.n_head * hp.head_dim / hp.o_groups;
        // A heads column per output group: past eight columns only the
        // per-slot allocation takes them.
        let acts = Acts {
            normed: Q8Act::with_k(stream, 1, hp.n_embd)?,
            q_a: Q8Act::with_k(stream, 1, hp.q_lora_rank)?,
            heads: if hp.o_groups <= 8 {
                Q8Act::with_k(stream, hp.o_groups, group_k)?
            } else {
                Q8Act::with_slots(stream, hp.o_groups, group_k)?
            },
            wo_a: Q8Act::with_k(stream, 1, hp.o_groups * hp.o_lora_rank)?,
        };
        let raw = if m > 1 {
            Some(Raw {
                key: source
                    .as_ref()
                    .map(|_| DeviceBuffer::zeroed(stream, gm * index_key::WIDTH))
                    .transpose()?,
            })
        } else {
            None
        };
        let scratch = Scratch {
            hc_pre: HcPreScratch::new(stream, HC_STREAMS * hp.n_embd)?,
            mixes: DeviceBuffer::zeroed(stream, HC_MIX * m)?,
            hc: DeviceBuffer::zeroed(stream, HC_MIX * m)?,
            normed: DeviceBuffer::zeroed(stream, m * hp.n_embd)?,
            qkv: PartedBuffer::zeroed(stream, qkv_parts)?,
            q_a_normed: DeviceBuffer::zeroed(stream, m * hp.q_lora_rank)?,
            q: PartedBuffer::zeroed(stream, q_parts)?,
            kv_row: DeviceBuffer::zeroed(stream, m * hp.head_dim)?,
            part_v: DeviceBuffer::zeroed(stream, attn_op::partials_v_len(q_rows, segs))?,
            part_ms: DeviceBuffer::zeroed(stream, attn_op::partials_ms_len(q_rows, segs))?,
            y: DeviceBuffer::zeroed(stream, q_rows * hp.head_dim)?,
            wo_a: DeviceBuffer::zeroed(stream, m * hp.o_groups * hp.o_lora_rank)?,
            out: DeviceBuffer::zeroed(stream, m * hp.n_embd)?,
            acts,
            source,
            select,
            raw,
        };
        let dims = Dims {
            n_embd: hp.n_embd,
            n_head: hp.n_head,
            head_dim: hp.head_dim,
            q_lora_rank: hp.q_lora_rank,
            o_lora_rank: hp.o_lora_rank,
            group_k: hp.n_head * hp.head_dim / hp.o_groups,
            rope_dims: hp.rope_dims,
            eps: hp.rms_eps,
            hc_eps: hp.hc.eps,
            hc_iters: u32::try_from(hp.hc.sinkhorn_iters)
                .map_err(|_| refuse(format!("{} Sinkhorn iterations", hp.hc.sinkhorn_iters)))?,
            scale: 1.0 / (hp.head_dim as f32).sqrt(),
            comp_kv,
        };
        Ok(AttnChain {
            layers,
            plans,
            dims,
            kernels,
            words,
            scratch,
            branch: Branch::new(gpu.stream_handle())?,
            top_k: list_len,
            list_len,
            tokens: m,
            segs,
            own_rows: rows,
        })
    }

    /// Entries of the list a stream's layers read, per token: the file's
    /// `top_k`. The caller allocates each list of [`AttnChain::tokens`]
    /// times this.
    #[must_use]
    pub fn list_len(&self) -> usize {
        self.list_len
    }

    /// Tokens a pass runs at most: the image's.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The indexer's `top_k` and the list's stride.
    #[must_use]
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Of [`AttnChain::device_bytes`], the kept candidate lists: one set a
    /// row of words, laid out like them.
    #[must_use]
    pub fn kept_bytes(&self) -> usize {
        self.scratch
            .select
            .as_ref()
            .and_then(|s| s.cand.as_ref())
            .map_or(0, |c| c.kept.iter().map(DeviceBuffer::num_bytes).sum())
    }

    /// Arm (`on`) or drop the candidate tap, for a gate: each consumer's
    /// scores copied before its compaction, the last one's shown as
    /// [`SelectTaps::unmasked`]. One copy a consumer layer, so a pass with
    /// the tap armed is not the step's launches, and capturing one is
    /// refused by name. Refused on a piece the mask gives no role.
    /// Allocates: load-time only.
    pub fn arm_cand_tap(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        let sel = self.scratch.select.as_mut();
        let Some(SelectScratch {
            streams,
            cand: Some(c),
            ..
        }) = sel
        else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a layer the candidate mask gives a role, for its tap",
            });
        };
        c.tap = None;
        if on {
            let st = self
                .plans
                .iter()
                .find(|p| p.cand == Some(CandidateRole::Source))
                .and_then(|p| p.stream)
                .ok_or(GpuError::State {
                    what: WHAT,
                    missing: "the candidate mask's source layer on the piece",
                })?;
            c.tap = Some(
                streams
                    .iter()
                    .map(|by_stream| {
                        let n = by_stream
                            .get(st)
                            .and_then(Option::as_ref)
                            .map_or(0, |x| x.scores.len());
                        DeviceBuffer::zeroed(gpu.stream(), n).map_err(GpuError::from)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        Ok(())
    }

    /// Select `top_k` rows instead of the file's, as ik's
    /// `--override-kv <arch>.attention.indexer.top_k` does: at least 1, at
    /// most [`list_len`](Self::list_len). Load-time only — one host-to-device
    /// copy of the step words (the next [`enqueue_step`](Self::enqueue_step)
    /// gathers the rest again); a step captured before it keeps the old
    /// stride and must be captured again.
    pub fn set_top_k(&mut self, gpu: &Gpu, top_k: usize) -> Result<(), GpuError> {
        if top_k == 0 || top_k > self.list_len {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a top_k of {top_k}: at least 1 and at most the lists' {} entries",
                    self.list_len
                ),
            });
        }
        let host = constant_words(&self.words.layout, top_k)?;
        for buf in &mut self.words.bufs {
            buf.copy_from_host(gpu.stream(), &host)?;
        }
        self.top_k = top_k;
        Ok(())
    }

    /// Of [`AttnChain::device_bytes`], the rows of step words: one row a
    /// pass row, or a chunk of each batch a prompt group holds.
    #[must_use]
    pub fn words_bytes(&self) -> usize {
        self.words.bufs.iter().map(DeviceBuffer::num_bytes).sum()
    }

    /// Device bytes the piece holds besides the weights and the buffers it
    /// is passed: its scratch, its copy of the step words and the gather's
    /// pairs ([`AttnChain::part_bytes`] summed).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.part_bytes().iter().sum()
    }

    /// [`AttnChain::device_bytes`] by part, as the prompt batch's parts name
    /// them (`batch::ATTN_WORDS`, `ATTN_SELECT`, `ATTN_SCRATCH`): the rows of
    /// step words and the gather's pairs; the compressor's, the indexer's
    /// and the candidate mask's scratch; the rest of the scratch.
    #[must_use]
    pub fn part_bytes(&self) -> [usize; 3] {
        let s = &self.scratch;
        let d = &self.dims;
        let words = self.words_bytes() + self.words.src.num_bytes() + self.words.dst.num_bytes();
        let plain = [
            &s.mixes,
            &s.hc,
            &s.normed,
            s.qkv.whole(),
            &s.q_a_normed,
            s.q.whole(),
            &s.kv_row,
            &s.part_v,
            &s.part_ms,
            &s.y,
            &s.wo_a,
            &s.out,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>();
        let source = s.source.as_ref().map_or(0, |x| {
            [x.proj.whole(), &x.pre, &x.key]
                .iter()
                .map(|b| b.num_bytes())
                .sum::<usize>()
                + q8act_bytes(x.act.m(), d.n_embd)
                + q8act_bytes(x.act_pre.m(), compress::WIDTH)
        });
        let select = s.select.as_ref().map_or(0, |x| {
            q8act_bytes(x.act.m(), d.n_embd)
                + x.streams
                    .iter()
                    .flatten()
                    .flatten()
                    .map(IndexerScratch::device_bytes)
                    .sum::<usize>()
                + x.cand.as_ref().map_or(0, |c| {
                    c.scratch
                        .iter()
                        .map(CandScratch::device_bytes)
                        .sum::<usize>()
                        + c.counts.num_bytes()
                        + c.kept.iter().map(DeviceBuffer::num_bytes).sum::<usize>()
                        + c.tap
                            .iter()
                            .flatten()
                            .map(DeviceBuffer::num_bytes)
                            .sum::<usize>()
                })
        });
        let a = &s.acts;
        let acts = q8act_bytes(a.normed.m(), d.n_embd)
            + q8act_bytes(a.q_a.m(), d.q_lora_rank)
            + q8act_bytes(a.heads.m(), d.group_k)
            + q8act_bytes(a.wo_a.m(), a.wo_a.n_sb() * 256);
        let raw = s
            .raw
            .as_ref()
            .and_then(|r| r.key.as_ref())
            .map_or(0, DeviceBuffer::num_bytes);
        [
            words,
            source + select,
            plain + acts + raw + hc_pre_bytes(s.hc_pre.k()),
        ]
    }

    /// Where the step words sit in the piece's copy.
    #[must_use]
    pub fn words_layout(&self) -> &WordsLayout {
        &self.words.layout
    }

    /// Row 0's copy of the step words, as the last
    /// [`enqueue_step`](Self::enqueue_step) left it: u32 values in f32
    /// cells, at [`words_layout`](Self::words_layout)'s offsets.
    #[must_use]
    pub fn words(&self) -> &DeviceBuffer<f32> {
        &self.words.bufs[0]
    }

    /// Rows for `rows` chunks in all, the ones past the piece's own cut from
    /// `room` for a call ([`AttnChain::close_rows`] ends it): their step
    /// words, the ones no gather writes copied from row 0 on `stream`, and
    /// their kept candidate lists. On an error the caller closes them.
    pub fn open_rows(
        &mut self,
        stream: &CudaStream,
        room: &mut Rooms,
        rows: usize,
    ) -> Result<(), GpuError> {
        let bufs = &mut self.words.bufs;
        for _ in bufs.len()..rows {
            let mut row = room.take::<f32>(bufs[0].len())?;
            row.copy_from_device_raw(&bufs[0], stream)?;
            bufs.push(row);
        }
        let cand = self.scratch.select.as_mut().and_then(|s| s.cand.as_mut());
        if let Some(c) = cand {
            for _ in c.kept.len()..rows {
                c.kept.push(room.take(c.kept[0].len())?);
            }
        }
        Ok(())
    }

    /// Let go of the rows [`AttnChain::open_rows`] cut: the piece's own are
    /// left. The room's next user follows every launch over them.
    pub fn close_rows(&mut self) {
        self.words.bufs.truncate(self.own_rows);
        if let Some(c) = self.scratch.select.as_mut().and_then(|s| s.cand.as_mut()) {
            c.kept.truncate(self.own_rows);
        }
    }

    /// Rows of step words the piece holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.words.bufs.len()
    }

    /// Device bytes of one row's copy of the step words.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.words.bufs[0].num_bytes()
    }

    /// The intermediate buffers of the last enqueued layer.
    #[must_use]
    pub fn taps(&self) -> AttnTaps<'_> {
        let s = &self.scratch;
        AttnTaps {
            hc: &s.hc,
            normed: &s.normed,
            q_a: s.qkv.part(Q_A),
            q_a_normed: &s.q_a_normed,
            q: s.q.part(Q),
            kv: s.qkv.part(KV),
            kv_row: &s.kv_row,
            y: &s.y,
            wo_a: &s.wo_a,
            out: &s.out,
            source: s.source.as_ref().map(|x| SourceTaps {
                kv: x.proj.part(COMP_KV),
                score: x.proj.part(COMP_SCORE),
                pre: &x.pre,
                key: &x.key,
            }),
            select: s.select.as_ref().and_then(|x| {
                let last = x.last?;
                let scratch = x.streams.get(last.m - 1)?.get(last.stream)?.as_ref()?;
                let cand = last.role.and(x.cand.as_ref());
                Some(SelectTaps {
                    stream: last.stream,
                    q: &scratch.q,
                    w: &scratch.w,
                    scores: &scratch.scores,
                    kept: cand.and_then(|c| c.kept.get(last.row)),
                    unmasked: cand
                        .filter(|_| last.role == Some(CandidateRole::Consumer))
                        .and_then(|c| c.tap.as_ref()?.get(last.m - 1)),
                })
            }),
        }
    }

    /// Enqueue the step's gather: the words the layers read, from `image`,
    /// the step image's device copy, into the piece's own. Once a step,
    /// before the layers. One launch; asynchronous, allocation-free,
    /// capturable. Row 0's copy.
    pub fn enqueue_step(&mut self, gpu: &Gpu, image: &DeviceBuffer<u32>) -> Result<(), GpuError> {
        self.enqueue_step_of(gpu, image, 0)
    }

    /// [`AttnChain::enqueue_step`] into row `row`'s copy, from that row's
    /// image.
    pub fn enqueue_step_of(
        &mut self,
        gpu: &Gpu,
        image: &DeviceBuffer<u32>,
        row: usize,
    ) -> Result<(), GpuError> {
        let w = &mut self.words;
        let rows = w.bufs.len();
        let buf = w.bufs.get_mut(row).ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("row {row} of a piece of {rows} rows"),
        })?;
        if image.len() != w.image_len {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "an image of {} words; the gather was laid out for {}",
                    image.len(),
                    w.image_len
                ),
            });
        }
        let x = Window::<f32>::of(image, 0, image.len())?;
        self.kernels
            .step
            .enqueue_gather(gpu.stream(), &x, &w.src, &w.dst, w.pairs, buf)
    }

    /// Enqueue layer `layer`'s attention sub-layer for one token on `gpu`'s
    /// stream, its weights resident in `w`: the module comment's launches,
    /// reading the words the step's [`enqueue_step`](Self::enqueue_step)
    /// gathered — their first token's. Asynchronous, allocation-free,
    /// capturable. Row 0's words.
    pub fn enqueue_layer(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        layer: usize,
        io: AttnIo<'_>,
    ) -> Result<(), GpuError> {
        self.enqueue_layer_of(gpu, w, layer, 0, io, None)
    }

    /// [`AttnChain::enqueue_layer`] reading row `row`'s words, which its
    /// [`enqueue_step_of`](Self::enqueue_step_of) gathered. On a rank of a
    /// tensor-parallel load the output projection's result is the rank's part,
    /// and `join` sums the ranks' parts before HC_POST reads it.
    pub fn enqueue_layer_of(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        layer: usize,
        row: usize,
        io: AttnIo<'_>,
        join: Option<&mut Sums>,
    ) -> Result<(), GpuError> {
        let lp = layer
            .checked_sub(self.layers.start)
            .and_then(|i| self.plans.get(i))
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("layer {layer} is not one of {:?}", self.layers),
            })?;
        let AttnIo {
            streams_in,
            fold_in,
            streams_out,
            fold_out,
            ring,
            shadow,
            mut compressed,
            selection,
        } = io;
        let top_k = self.top_k;
        let cx = Cx {
            gpu,
            w,
            k: &self.kernels,
            d: &self.dims,
            words: self.words.of(row)?,
            row,
            layer,
            fault: gpu.layer_sink(layer)?,
            m: 1,
        };
        let m = cx.m;
        let s = &mut self.scratch;
        let (d, k, stream, n) = (cx.d, cx.k, gpu.stream(), &lp.names);
        let branch = &mut self.branch;

        let params = HcFn::of(
            w,
            WHAT,
            [&n.hc_fn, &n.hc_scale, &n.hc_base],
            (d.hc_eps, d.hc_iters),
        )?;
        let pre = HcFnArgs {
            params: &params,
            x: streams_in,
            tokens: m,
            rms_eps: d.eps,
            fault: cx.fault,
        };
        // Only HC_POST reads what HC_PRE writes: it runs beside steps 2–8.
        let fork = branch.fork()?;
        k.hc.enqueue_pre_fn(fork.stream(), &pre, &mut s.hc_pre, &mut s.mixes, &mut s.hc)?;

        let qkv = Qkv::of(w, lp, d)?;
        let normed_act = enqueue_norm(&cx, lp, s, fold_in, &mut compressed, qkv.reads_q8_1())?;

        let q_a = match qkv {
            Qkv::Joint(t) => {
                let act = normed_act_of(&s.source, &s.acts, normed_act).ok_or_else(|| {
                    GpuError::Shape {
                        what: WHAT,
                        detail: format!("layer {layer}: a joined q_a·kv without the normed q8_1"),
                    }
                })?;
                gpu.enqueue_gemv_q3k(t, act, s.qkv.whole_mut())?;
                None
            }
            Qkv::Parts { q_a, .. } => Some(q_a),
        };
        enqueue_query(&cx, lp, s, q_a, normed_act)?;
        let pos = cx.words.view::<u32>(cx.words.layout.pos, m)?;
        let table = cx.words.view::<f32>(lp.forward, m * d.rope_dims)?;
        if let Qkv::Parts { kv, .. } = qkv {
            let act = normed_act_of(&s.source, &s.acts, normed_act);
            k.dense
                .enqueue_m(gpu, kv, &s.normed, act, m, s.qkv.part_mut(KV))?;
        }
        k.rope.enqueue_kv_norm_rope_append(
            stream,
            KvAppendArgs {
                kv: s.qkv.part(KV),
                gain: vector(w, &n.kv_norm)?,
                cs: &table,
                pos: &pos,
                eps: d.eps,
                n_dims: d.rope_dims,
                m,
                out: &mut s.kv_row,
                cache: &mut *ring,
                shadow,
                fault: cx.fault,
            },
        )?;

        let (rows, vis_at) = match (&compressed, lp.stream) {
            (Compressed::Read(rows), Some(st)) => (Some(*rows), cx.words.layout.streams[st].vis),
            (Compressed::Source(io), Some(st)) => {
                (Some(&*io.rows), cx.words.layout.streams[st].vis)
            }
            _ => (None, cx.words.layout.window_vis),
        };
        let list: Option<&DeviceBuffer<u32>> = match (&lp.indexer, selection, lp.stream) {
            (None, Selection::None, None) => None,
            (None, Selection::Read(list), Some(_)) => Some(list),
            (Some(ip), Selection::Run { keys, list }, Some(st)) => {
                let keys = match (ip.owns_keys, keys, &compressed) {
                    (true, None, Compressed::Source(io)) => io.keys.as_deref(),
                    (false, Some(keys), _) => Some(keys),
                    _ => None,
                }
                .ok_or_else(|| GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "layer {layer} runs the indexer and owns its keys: {}; the caller passed \
                         them elsewhere",
                        ip.owns_keys
                    ),
                })?;
                enqueue_indexer(
                    &cx,
                    lp,
                    ip,
                    &mut *s,
                    normed_act,
                    Joined {
                        weights: matches!(qkv, Qkv::Joint(_)),
                        query: joint_q3k(w, &n.q)?.is_some(),
                    },
                    IndexerIo {
                        stream: st,
                        keys,
                        list: &mut *list,
                        top_k,
                    },
                )?;
                Some(&*list)
            }
            (ip, sel, st) => {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "layer {layer} attends stream {st:?} and runs the indexer: {}; the caller \
                         passed {}",
                        ip.is_some(),
                        match sel {
                            Selection::None => "no list",
                            Selection::Read(_) => "a list to read",
                            Selection::Run { .. } => "a list to write",
                        }
                    ),
                });
            }
        };
        let vis = cx.words.view::<u32>(vis_at, 2 * m)?;
        let args = AttnArgs {
            q: s.q.part(Q),
            window: ring,
            compressed: rows,
            // A stream's rows are read through the list: while the
            // visible count is at most `top_k`, the identity.
            selected: list.map(|rows| SelectedRows {
                rows,
                stride: top_k,
            }),
            vis: &vis,
            sinks: vector(w, &n.sinks)?,
            scale: d.scale,
            tokens: m,
            heads: d.n_head,
            part_v: &mut s.part_v,
            part_ms: &mut s.part_ms,
            y: &mut s.y,
            fault: cx.fault,
        };
        k.attn.enqueue_fmt(stream, args, d.comp_kv)?;
        enqueue_output(&cx, lp, s)?;
        fork.join()?;
        if let Some(join) = join {
            join.join(gpu, TRUNK, &mut s.out)?;
        }

        let post = HcPostArgs {
            x: &s.out,
            res: streams_in,
            hc: &s.hc,
            n_embd: d.n_embd,
            tokens: m,
        };
        k.hc.enqueue_post(stream, &post, streams_out, fold_out)
    }
}

/// The attention norm of `fold_in` over the pass's tokens, with the q8_1
/// form the layer's projections read when `quantized`: on a compressor's
/// layer into the compressor's scratch, then the compressor and its index
/// key; else into the piece's own. Returns where the q8_1 form sits.
fn enqueue_norm(
    cx: &Cx<'_>,
    lp: &LayerPlan,
    s: &mut Scratch,
    fold_in: &DeviceBuffer<f32>,
    compressed: &mut Compressed<'_>,
    quantized: bool,
) -> Result<NormedAct, GpuError> {
    let (d, k, stream, w, gpu, layer) = (cx.d, cx.k, cx.gpu.stream(), cx.w, cx.gpu, cx.layer);
    let m = cx.m;
    let passed = match &*compressed {
        Compressed::None => "no compressed rows",
        Compressed::Read(_) => "rows to read",
        Compressed::Source(_) => "a compressor's buffers",
    };
    let gain = vector(w, &lp.names.norm)?;
    Ok(match (&lp.source, compressed, s.source.as_mut()) {
        (Some(sp), Compressed::Source(io), Some(src)) => {
            k.fused.enqueue_norm_quant(
                stream,
                fold_in,
                gain,
                d.eps,
                &mut src.act,
                &mut s.normed,
                cx.fault,
            )?;
            let raw_key = s.raw.as_mut().and_then(|r| r.key.as_mut());
            enqueue_source(cx, sp, (src, &s.normed), raw_key, io)?;
            NormedAct::Source
        }
        (None, Compressed::Read(_), _) if lp.stream.is_some() && quantized => {
            k.fused.enqueue_norm_quant(
                stream,
                fold_in,
                gain,
                d.eps,
                &mut s.acts.normed,
                &mut s.normed,
                cx.fault,
            )?;
            NormedAct::Own
        }
        (None, Compressed::None, _) if lp.stream.is_none() && quantized => {
            k.fused.enqueue_norm_quant(
                stream,
                fold_in,
                gain,
                d.eps,
                &mut s.acts.normed,
                &mut s.normed,
                cx.fault,
            )?;
            NormedAct::Own
        }
        (None, Compressed::Read(_), _) if lp.stream.is_some() => {
            gpu.elem().enqueue_rms_norm(
                stream,
                fold_in,
                gain,
                d.eps,
                d.n_embd,
                m,
                &mut s.normed,
            )?;
            NormedAct::None
        }
        (None, Compressed::None, _) if lp.stream.is_none() => {
            gpu.elem().enqueue_rms_norm(
                stream,
                fold_in,
                gain,
                d.eps,
                d.n_embd,
                m,
                &mut s.normed,
            )?;
            NormedAct::None
        }
        _ => {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "layer {layer} attends stream {:?} and owns a compressor: {}; the caller \
                     passed {passed}",
                    lp.stream,
                    lp.source.is_some(),
                ),
            });
        }
    })
}

/// The rows of `st`'s staging a chunk of `m` tokens from `st.first` fills:
/// from row `first % rows` on, which is where the append's slot `p % rows`
/// puts the chunk's first token. A window over the staging's allocation,
/// given back with [`DeviceTensor::release`]; refused when the chunk would
/// pass the staging's last row.
fn staging_view(st: &StageIo<'_>, m: usize) -> Result<ManuallyDrop<DeviceTensor<u16>>, GpuError> {
    let (rows, width) = (st.rows.rows(), st.rows.cols());
    let at = st.first % rows.max(1);
    if rows == 0 || at + m > rows {
        return Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a chunk of {m} tokens from position {} in a staging of {rows} rows: it must not \
                 pass the staging's last row",
                st.first
            ),
        });
    }
    let off = u64::try_from(at * width * size_of::<u16>()).map_err(|_| GpuError::Shape {
        what: WHAT,
        detail: format!("staging row {at} passes u64 bytes"),
    })?;
    // SAFETY: rows at .. rows of the staging's allocation (at + m <= rows,
    // checked above) are borrowed through `st` for the view's use, which ends
    // before the caller's borrow of `st` does; the view frees nothing and is
    // given back by the caller.
    Ok(unsafe {
        DeviceTensor::window(
            st.rows.buf().cu_deviceptr() + off,
            rows - at,
            width,
            st.rows.buf().context(),
        )
    })
}

/// What every launch of one layer reads besides its scratch.
struct Cx<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    k: &'a Kernels,
    d: &'a Dims,
    words: RowWords<'a>,
    /// The row of words, and of the kept candidate lists, the pass reads.
    row: usize,
    /// The model layer the launches belong to, and its fault sink.
    layer: usize,
    fault: FaultSink,
    /// Tokens of the pass: one on the decode step, the chunk's on a prompt
    /// batch.
    m: usize,
}

/// The scratch of token count `m` in `by_count` (index `m − 1`).
fn count_of<T>(by_count: &mut [T], m: usize) -> Result<&mut T, GpuError> {
    let n = by_count.len();
    m.checked_sub(1)
        .and_then(|i| by_count.get_mut(i))
        .ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!("a pass of {m} tokens; the scratch holds 1..={n}"),
        })
}

/// The step token's normed input in q8_1 where `at` says it is: the
/// compressor's scratch `source` or the piece's `acts`.
fn normed_act_of<'a>(
    source: &'a Option<SourceScratch>,
    acts: &'a Acts,
    at: NormedAct,
) -> Option<&'a Q8Act> {
    match at {
        NormedAct::None => None,
        NormedAct::Source => source.as_ref().map(|x| &x.act),
        NormedAct::Own => Some(&acts.normed),
    }
}

/// The query path: q_a (unless the joined launch of the normed input's
/// projections wrote it — `q_a` is `None` then), its norm, q_b (joined with
/// the indexer's query projection when [`join_projections`] filed that) and
/// the tail rope of every head. q_a's norm leaves its q8_1 form too when
/// q_b, or the layer's indexer query, reads one.
fn enqueue_query(
    cx: &Cx<'_>,
    lp: &LayerPlan,
    s: &mut Scratch,
    q_a: Option<Dense<'_>>,
    normed_act: NormedAct,
) -> Result<(), GpuError> {
    let (d, w, n, stream, m) = (cx.d, cx.w, &lp.names, cx.gpu.stream(), cx.m);
    let query = Query::of(w, lp, d)?;
    if let Some(q_a) = q_a {
        let act = normed_act_of(&s.source, &s.acts, normed_act);
        cx.k.dense
            .enqueue_m(cx.gpu, q_a, &s.normed, act, m, s.qkv.part_mut(Q_A))?;
    }
    let gain = vector(w, &n.q_a_norm)?;
    let acts = &mut s.acts;
    if query.reads_q8_1() {
        cx.k.fused.enqueue_norm_quant(
            stream,
            s.qkv.part(Q_A),
            gain,
            d.eps,
            &mut acts.q_a,
            &mut s.q_a_normed,
            cx.fault,
        )?;
    } else {
        cx.gpu.elem().enqueue_rms_norm(
            stream,
            s.qkv.part(Q_A),
            gain,
            d.eps,
            d.q_lora_rank,
            m,
            &mut s.q_a_normed,
        )?;
    }
    match query {
        Query::Joint(t) => cx.gpu.enqueue_gemv_q3k(t, &acts.q_a, s.q.whole_mut())?,
        Query::Parts { q_b, .. } => {
            let act = q_b.reads_q8_1().then_some(&acts.q_a);
            cx.k.dense
                .enqueue_m(cx.gpu, q_b, &s.q_a_normed, act, m, s.q.part_mut(Q))?;
        }
    }
    let table = cx.words.view::<f32>(lp.forward, m * d.rope_dims)?;
    cx.k.rope
        .enqueue_rope_tail(stream, s.q.part_mut(Q), &table, heads(d, m))
}

/// Every query head of the pass's `m` tokens, its tail turned.
fn heads(d: &Dims, m: usize) -> TailShape {
    TailShape {
        width: d.head_dim,
        n_dims: d.rope_dims,
        n_vec: d.n_head,
        m,
    }
}

/// The attention output's inverse rope, wo_a and wo_b.
fn enqueue_output(cx: &Cx<'_>, lp: &LayerPlan, s: &mut Scratch) -> Result<(), GpuError> {
    let (d, w, n, stream, m) = (cx.d, cx.w, &lp.names, cx.gpu.stream(), cx.m);
    let table = cx.words.view::<f32>(lp.back, m * d.rope_dims)?;
    cx.k.rope
        .enqueue_rope_tail(stream, &mut s.y, &table, heads(d, m))?;
    let groups = d.n_head * d.head_dim / d.group_k;
    let acts = &mut s.acts;
    match Dense::of(w, &n.out_a, d.group_k, groups * d.o_lora_rank)? {
        Dense::Q8_0 { qs, d: qd } => cx.k.step.enqueue_q8_0_gemv_heads(
            stream,
            Q8_0GemvHeadsArgs {
                qs,
                d: qd,
                x: &s.y,
                rows_per_head: d.o_lora_rank,
                x_head_stride: d.group_k,
                y_head_stride: d.o_lora_rank,
                y_off: 0,
                y: &mut s.wo_a,
            },
        )?,
        Dense::Q3K(wa) => {
            // The groups' windows of the heads are the columns of one q8_1
            // activation of `groups` columns.
            cx.gpu
                .enqueue_quantize_q8_1_layer(&s.y, &mut acts.heads, cx.layer)?;
            cx.k.dense
                .enqueue_q3k_heads(stream, wa, &acts.heads, d.o_lora_rank, &mut s.wo_a)?;
        }
        Dense::Q5K(wa) => cx.k.dense.enqueue_q5k_heads(
            stream,
            wa,
            &s.y,
            (d.o_lora_rank, d.group_k),
            &mut s.wo_a,
        )?,
        Dense::Mxfp8(wa) => cx.gpu.q8f32().enqueue_mxfp8_gemv_heads(
            stream,
            wa,
            &s.y,
            (d.o_lora_rank, d.group_k),
            &mut s.wo_a,
        )?,
        _ => {
            return Err(GpuError::Tensor {
                what: WHAT,
                name: n.out_a.clone(),
                need: "Q3_K, Q5_K, Q8_0 or MXFP8",
            });
        }
    }
    let out_b = Dense::of(w, &n.out_b, groups * d.o_lora_rank, d.n_embd)?;
    let act = if out_b.reads_q8_1() {
        cx.gpu
            .enqueue_quantize_q8_1_layer(&s.wo_a, &mut acts.wo_a, cx.layer)?;
        Some(&acts.wo_a)
    } else {
        None
    };
    cx.k.dense
        .enqueue_m(cx.gpu, out_b, &s.wo_a, act, m, &mut s.out)
}

/// What an indexer layer's selection reads and writes besides the scratch.
struct IndexerIo<'a> {
    /// The plan stream whose visible rows it scores.
    stream: usize,
    keys: &'a DeviceTensor<u16>,
    list: &'a mut DeviceBuffer<u32>,
    top_k: usize,
}

/// Which of an indexer layer's projections a joined launch already wrote.
#[derive(Clone, Copy)]
struct Joined {
    /// The weights' projection, with q_a and kv.
    weights: bool,
    /// The query's projection, with q_b.
    query: bool,
}

/// The indexer of an indexer layer, after the query path and the norm: the
/// query's projection of q_a's norm, the weights' projection of the normed
/// input in q8_1 (the compressor's on its layer, quantized here elsewhere)
/// — each unless `joined` says a joined launch wrote it — then the score and
/// top-k passes into the list. The visible counts and `top_k` are words of
/// the piece's copy; the rope table is the layer's forward table (YaRN: the
/// layer attends a stream). Both projections are read in the scratch's
/// parts.
fn enqueue_indexer(
    cx: &Cx<'_>,
    lp: &LayerPlan,
    ip: &IndexerPlan,
    s: &mut Scratch,
    normed_act: NormedAct,
    joined: Joined,
    io: IndexerIo<'_>,
) -> Result<(), GpuError> {
    let (d, w, gpu, m) = (cx.d, cx.w, cx.gpu, cx.m);
    let refuse = |detail: &str| GpuError::Shape {
        what: WHAT,
        detail: detail.to_string(),
    };
    let kernels =
        cx.k.index
            .as_ref()
            .ok_or_else(|| refuse("an indexer layer on a piece that loaded no indexer"))?;
    let sel = s
        .select
        .as_mut()
        .ok_or_else(|| refuse("an indexer layer on a piece with no indexer scratch"))?;
    let Scratch {
        qkv,
        q,
        acts,
        source,
        normed,
        q_a_normed,
        ..
    } = s;
    let (w_rows, q_len) = (indexer::HEADS, indexer::HEADS * indexer::HEAD_DIM);
    if !joined.query {
        let q_b = Dense::of(w, &ip.q_b, d.q_lora_rank, q_len)?;
        let q_act = q_b.reads_q8_1().then_some(&acts.q_a);
        cx.k.dense
            .enqueue_m(gpu, q_b, q_a_normed, q_act, m, q.part_mut(INDEX_Q))?;
    }
    if !joined.weights {
        let proj = Dense::of(w, &ip.proj, d.n_embd, w_rows)?;
        let own = &mut sel.act;
        let act = if proj.reads_q8_1() {
            Some(match (lp.source.is_some(), source.as_ref(), normed_act) {
                (true, Some(src), _) => &src.act,
                (_, _, NormedAct::Own) => &acts.normed,
                _ => {
                    gpu.enqueue_quantize_q8_1_layer(normed, own, cx.layer)?;
                    &*own
                }
            })
        } else {
            None
        };
        cx.k.dense
            .enqueue_m(gpu, proj, normed, act, m, qkv.part_mut(INDEX_W))?;
    }
    let q_in = Window::<f32>::of(q.part(INDEX_Q), 0, q_len * m)?;
    let w_in = Window::<f32>::of(qkv.part(INDEX_W), 0, w_rows * m)?;
    enqueue_select(cx, lp, kernels, sel, &q_in, &w_in, io)
}

/// The indexer's score and top-k passes of the pass's tokens into the list,
/// from its two projections in the gemvs' layout, a token per column: `q_in`
/// the query's, `w_in` the weights'. On a layer the candidate mask gives a
/// role ([`CandidateRole`]) the mask's launches go around them, all on the one
/// stream, since the scores are the stream's shared scratch: the source's
/// block keys and selection into its row's kept lists after its own top-k;
/// a consumer's compaction over the kept lists its row's source wrote this
/// pass between the passes, its top-k over the counts view the compaction
/// wrote, and the remap of its list's slots to rows. Below the mask's bound
/// every candidate launch leaves its buffers as it found them and the view
/// holds the step words' counts, so the passes are the plain ones' bit for
/// bit.
fn enqueue_select(
    cx: &Cx<'_>,
    lp: &LayerPlan,
    kernels: &IndexerKernels,
    sel: &mut SelectScratch,
    q_in: &DeviceBuffer<f32>,
    w_in: &DeviceBuffer<f32>,
    io: IndexerIo<'_>,
) -> Result<(), GpuError> {
    let (d, m, stream) = (cx.d, cx.m, cx.gpu.stream());
    let words = cx.words.view::<u32>(0, cx.words.layout.len)?;
    let IndexerIo {
        stream: st,
        keys,
        list,
        top_k,
    } = io;
    let (n_at, top_k_at) = (cx.words.layout.streams[st].nvis, cx.words.layout.top_k);
    let SelectScratch {
        streams,
        cand,
        last,
        ..
    } = sel;
    let scratch = count_of(streams, m)?[st]
        .as_mut()
        .ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: "an indexer layer's stream has no indexer scratch".to_string(),
        })?;
    let rows = keys.rows();
    let mut a = IndexerArgs {
        q: q_in,
        w: w_in,
        ints: &words,
        n_vis_at: n_at,
        top_k_at,
        tables: &words,
        rope_at: lp.forward,
        rope_stride: d.rope_dims,
        keys,
        tokens: m,
        scratch,
        list,
        stride: top_k,
    };
    kernels.enqueue_score(stream, &mut a)?;
    let side = match lp.cand {
        None => None,
        Some(role) => Some((
            role,
            cand.as_mut().ok_or(GpuError::State {
                what: WHAT,
                missing: "the candidate mask's kernels and kept lists on a layer the mask gives \
                          a role",
            })?,
        )),
    };
    let Some((role, side)) = side else {
        kernels.enqueue_topk(stream, &mut a, &words, n_at, top_k_at)?;
        *last = Some(LastSelect {
            m,
            stream: st,
            row: cx.row,
            role: None,
        });
        return Ok(());
    };
    let CandSel {
        kernels: ck,
        shape,
        scratch: by_count,
        counts,
        kept,
        tap,
    } = side;
    let shape = *shape;
    let kstride = shape.blocks();
    let n_kept = kept.len();
    let kept = kept.get_mut(cx.row).ok_or_else(|| GpuError::Shape {
        what: WHAT,
        detail: format!(
            "row {} of a piece whose kept candidate lists serve {n_kept} rows",
            cx.row
        ),
    })?;
    match role {
        CandidateRole::Source => {
            kernels.enqueue_topk(stream, &mut a, &words, n_at, top_k_at)?;
            let source = count_of(by_count, m)?;
            ck.enqueue_select(
                stream,
                SelectArgs {
                    ints: &words,
                    n_at,
                    scores: &a.scratch.scores,
                    score_k: top_k,
                    rows,
                    tokens: m,
                    shape,
                    fault: cx.fault,
                    scratch: source,
                    kept,
                    kstride,
                },
            )?;
        }
        CandidateRole::Consumer => {
            if let Some(tap) = tap.as_mut() {
                if capturing(stream)? {
                    return Err(GpuError::State {
                        what: WHAT,
                        missing: "an eager pass: the candidate tap is armed \
                                  (AttnChain::arm_cand_tap), and a captured step holds no tap",
                    });
                }
                count_of(tap, m)?.copy_from_device_raw(&a.scratch.scores, stream)?;
            }
            ck.enqueue_compact(
                stream,
                CompactArgs {
                    ints: &words,
                    n_at,
                    top_k_at,
                    kept,
                    kstride,
                    rows,
                    tokens: m,
                    stride: top_k,
                    shape,
                    fault: cx.fault,
                    scores: &mut a.scratch.scores,
                    hist: &mut a.scratch.hist,
                    counts,
                    counts_at: 0,
                },
            )?;
            // The counts view: `n_c` (or `n`) per token, `top_k` behind them.
            kernels.enqueue_topk(stream, &mut a, counts, 0, m)?;
            ck.enqueue_remap(
                stream,
                RemapArgs {
                    ints: &words,
                    n_at,
                    kept,
                    kstride,
                    counts,
                    counts_at: 0,
                    rows,
                    tokens: m,
                    shape,
                    fault: cx.fault,
                    list: &mut *a.list,
                    stride: top_k,
                },
            )?;
        }
    }
    *last = Some(LastSelect {
        m,
        stream: st,
        row: cx.row,
        role: Some(role),
    });
    Ok(())
}

/// A compressor layer's own launches, after the norm left the q8_1 input:
/// the projections (kv and the gate in one launch when [`join_projections`]
/// joined them), the pooled (or ratio-1) row into the cache, then the index
/// key — through `raw_key` ([`Raw::key`]) when there is one and the
/// geometry holds more than one group slot.
fn enqueue_source(
    cx: &Cx<'_>,
    sp: &SourcePlan,
    (src, normed): (&mut SourceScratch, &DeviceBuffer<f32>),
    raw_key: Option<&mut DeviceBuffer<f32>>,
    io: &mut SourceIo<'_>,
) -> Result<(), GpuError> {
    let ratio = cx.words.layout.streams[sp.stream].geom.ratio;
    let st = SourceTensors::of(cx.w, sp, (cx.d.n_embd, ratio), io.ring.is_some())?;
    source_project(cx, &st, (normed, &src.act), &mut src.proj)?;
    source_rows(
        cx,
        sp,
        &st,
        SourceRows {
            kv: src.proj.part(COMP_KV),
            score: src.proj.part(COMP_SCORE),
            pre: &mut src.pre,
            act_pre: &mut src.act_pre,
            key: &mut src.key,
            raw_key,
        },
        io,
    )
}

/// A compressor layer's tensors as resident, for its launches.
struct SourceTensors<'w> {
    proj: SourceProj<'w>,
    gain: &'w DeviceBuffer<f32>,
    /// The index key's projection and norm, on a layer that owns index keys.
    keys: Option<(Dense<'w>, &'w DeviceBuffer<f32>)>,
}

/// A compressor's projections of its normed input as resident.
#[derive(Clone, Copy)]
enum SourceProj<'w> {
    /// At ratio 1: kv alone.
    Kv(Dense<'w>),
    /// Above it: kv and the gate as one joined Q3_K row stream …
    Joint(&'w DeviceTensor<u32>),
    /// … or each its own, in the format its file tensor has.
    Split { kv: Dense<'w>, gate: Dense<'w> },
}

impl<'w> SourceTensors<'w> {
    /// `sp`'s, at `ratio`: a gate and a ring go together (above ratio 1), a
    /// join is refused unless it is kv's and the gate's rows.
    fn of(
        w: &'w Weights,
        sp: &SourcePlan,
        (n_embd, ratio): (usize, usize),
        ring: bool,
    ) -> Result<SourceTensors<'w>, GpuError> {
        let width = compress::WIDTH;
        let proj = match (&sp.gate, ring) {
            (Some(gate), true) => match joint_q3k(w, &sp.kv_gate)? {
                Some(t) if t.rows() == 2 * width => SourceProj::Joint(t),
                Some(t) => {
                    return Err(GpuError::Shape {
                        what: WHAT,
                        detail: format!(
                            "{} is {} rows; kv and the gate are {width} each",
                            sp.kv_gate,
                            t.rows(),
                        ),
                    });
                }
                None => SourceProj::Split {
                    kv: Dense::of(w, &sp.kv, n_embd, width)?,
                    gate: Dense::of(w, gate, n_embd, width)?,
                },
            },
            (None, false) => SourceProj::Kv(Dense::of(w, &sp.kv, n_embd, width)?),
            (gate, ring) => {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "a compressor of ratio {ratio} with a gate {} and a ring passed {ring}",
                        gate.is_some(),
                    ),
                });
            }
        };
        let keys = match &sp.keys {
            Some((proj, norm)) => Some((
                Dense::of(w, proj, compress::WIDTH, index_key::WIDTH)?,
                vector(w, norm)?,
            )),
            None => None,
        };
        Ok(SourceTensors {
            proj,
            gain: vector(w, &sp.norm)?,
            keys,
        })
    }
}

/// The compressor's projections of the step token's normed input `act`
/// into `proj`.
fn source_project(
    cx: &Cx<'_>,
    st: &SourceTensors<'_>,
    (normed, act): (&DeviceBuffer<f32>, &Q8Act),
    proj: &mut PartedBuffer<f32, 2>,
) -> Result<(), GpuError> {
    let (gpu, dense, m) = (cx.gpu, &cx.k.dense, cx.m);
    let project = |d: Dense<'_>, out: &mut DeviceBuffer<f32>| {
        dense.enqueue_m(gpu, d, normed, d.reads_q8_1().then_some(act), m, out)
    };
    match st.proj {
        SourceProj::Joint(t) => gpu.enqueue_gemv_q3k(t, act, proj.whole_mut())?,
        SourceProj::Split { kv, gate } => {
            project(kv, proj.part_mut(COMP_KV))?;
            project(gate, proj.part_mut(COMP_SCORE))?;
        }
        SourceProj::Kv(kv) => project(kv, proj.part_mut(COMP_KV))?,
    }
    Ok(())
}

/// What a compressor's rows read and write besides its caches: its
/// projections token-major (`score` read above ratio 1 alone), the pooled
/// row before the rope, the index key's input in q8_1 and its projection,
/// and the key's row-major scratch.
struct SourceRows<'a> {
    kv: &'a DeviceBuffer<f32>,
    score: &'a DeviceBuffer<f32>,
    pre: &'a mut DeviceBuffer<f32>,
    act_pre: &'a mut Q8Act,
    key: &'a mut DeviceBuffer<f32>,
    raw_key: Option<&'a mut DeviceBuffer<f32>>,
}

/// A compressor's state-carrying launches over the pass's tokens, from its
/// projections: the pooled (or ratio-1) row into the cache, then the index
/// key.
fn source_rows(
    cx: &Cx<'_>,
    sp: &SourcePlan,
    st: &SourceTensors<'_>,
    r: SourceRows<'_>,
    io: &mut SourceIo<'_>,
) -> Result<(), GpuError> {
    let (d, gpu, stream) = (cx.d, cx.gpu, cx.gpu.stream());
    let sw = &cx.words.layout.streams[sp.stream];
    let step = cx.words.view::<u32>(sw.step, sw.geom.words())?;
    let cs = cx
        .words
        .view::<f32>(sw.cs, sw.geom.max_groups * d.rope_dims)?;
    let SourceRows {
        kv,
        score,
        pre,
        act_pre,
        key,
        raw_key,
    } = r;
    match (st.proj, io.ring.as_mut()) {
        (SourceProj::Kv(_), None) => {
            cx.k.comp.enqueue_rows_fmt(
                stream,
                RowsArgs {
                    geom: sw.geom,
                    step: &step,
                    kv,
                    gain: st.gain,
                    cs: &cs,
                    eps: d.eps,
                    n_dims: d.rope_dims,
                    pre: &mut *pre,
                    cache: &mut *io.rows,
                    fault: cx.fault,
                },
                d.comp_kv,
            )?;
        }
        (SourceProj::Joint(_) | SourceProj::Split { .. }, Some((values, scores))) => {
            cx.k.comp.enqueue_pool_fmt(
                stream,
                PoolArgs {
                    geom: sw.geom,
                    step: &step,
                    kv,
                    score,
                    gain: st.gain,
                    cs: &cs,
                    eps: d.eps,
                    n_dims: d.rope_dims,
                    ring_kv: values.buf_mut(),
                    ring_score: scores.buf_mut(),
                    pre: &mut *pre,
                    cache: &mut *io.rows,
                    fault: cx.fault,
                },
                d.comp_kv,
            )?;
        }
        (_, ring) => {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a compressor of ratio {} whose projections were resolved {} a ring; it was \
                     passed {}",
                    sw.geom.ratio,
                    if matches!(st.proj, SourceProj::Kv(_)) {
                        "without"
                    } else {
                        "with"
                    },
                    if ring.is_some() { "one" } else { "none" }
                ),
            });
        }
    }
    match (st.keys, io.keys.as_deref_mut()) {
        (Some((proj, norm)), Some(keys)) => {
            let groups = act_pre.m();
            if proj.reads_q8_1() {
                gpu.enqueue_quantize_q8_1_layer(pre, act_pre, cx.layer)?;
            }
            let act = proj.reads_q8_1().then_some(&*act_pre);
            match raw_key {
                // The key's gemv runs the geometry's group slots, a column
                // each: the pooling wrote the pre-rope rows of the groups the
                // pass completes, and the index key reads only those.
                Some(rk) if groups > 1 => {
                    cx.k.dense.enqueue_m(gpu, proj, pre, act, groups, rk)?;
                    cx.k.transpose
                        .enqueue(stream, rk, index_key::WIDTH, groups, key)?;
                }
                _ => cx.k.dense.enqueue_m(gpu, proj, pre, act, groups, key)?,
            }
            cx.k.key.enqueue_index_key(
                stream,
                IndexKeyArgs {
                    geom: sw.geom,
                    step: &step,
                    k: key,
                    gain: norm,
                    cs: &cs,
                    eps: d.eps,
                    n_dims: d.rope_dims,
                    cache: keys,
                    fault: cx.fault,
                },
            )
        }
        (None, None) => Ok(()),
        (keys, passed) => Err(GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a layer that owns index keys: {}; the caller passed a key cache: {}",
                keys.is_some(),
                passed.is_some()
            ),
        }),
    }
}

/// Layer `l` as the piece runs it: its names, its stream and its
/// compressor, checked against the plan and the file's layer table.
fn layer_plan(
    hp: &Hparams,
    planner: &Planner,
    words: &WordsLayout,
    l: usize,
) -> Result<LayerPlan, GpuError> {
    let refuse = |detail: String| GpuError::Shape {
        what: WHAT,
        detail: format!("layer {l}: {detail}"),
    };
    let kind = hp
        .layers
        .get(l)
        .ok_or_else(|| refuse(format!("the file has {} layers", hp.layers.len())))?;
    let stream = planner.layer_stream(l);
    if stream.is_some() != kind.stream.is_some() {
        return Err(refuse(format!(
            "the plan reads stream {stream:?}, the layer table {:?}",
            kind.stream
        )));
    }
    if let Some(st) = kind.stream {
        let reads = hp.layers.get(st.kv_source).and_then(|k| k.compressor);
        if reads.is_none() || planner.layer_stream(st.kv_source) != stream {
            return Err(refuse(format!(
                "its rows come from layer {}, which owns no compressor of its stream",
                st.kv_source
            )));
        }
    }
    let source = match (kind.compressor, kind.stream, stream) {
        (None, ..) if kind.index_keys => {
            return Err(refuse(
                "index keys without a compressor: the key projects the compressor's pre-rope row"
                    .to_string(),
            ));
        }
        (None, ..) => None,
        (Some(c), Some(st), Some(s)) if st.kv_source == l => {
            let ratio = words.streams[s].geom.ratio;
            if c.gated != (ratio > 1) {
                return Err(refuse(format!(
                    "a compressor of ratio {ratio} with a gate: {}",
                    c.gated
                )));
            }
            Some(SourcePlan {
                stream: s,
                kv: names::attn_compressor_kv(l),
                gate: c.gated.then(|| names::attn_compressor_gate(l)),
                kv_gate: joint_name(l, JOINT_KV_GATE),
                norm: names::attn_compressor_norm(l),
                keys: kind
                    .index_keys
                    .then(|| (names::indexer_attn_k(l), names::indexer_k_norm(l))),
            })
        }
        (Some(_), st, _) => {
            return Err(refuse(format!(
                "owns a compressor but attends {st:?}: a compressor writes its own layer's stream"
            )));
        }
    };
    // Every layer of a stream reads the list its top-k source wrote over the
    // same stream; an indexer layer is its own top-k source and scores the
    // keys of a layer of its stream that owns them.
    let of_stream = |src: usize| planner.layer_stream(src) == stream && src <= l;
    if let Some(st) = kind.stream {
        let ts = st.topk_source;
        if !(of_stream(ts) && hp.layers.get(ts).is_some_and(|k| k.indexer)) {
            return Err(refuse(format!(
                "its list comes from layer {ts}, which runs no indexer over its stream before it"
            )));
        }
    }
    let indexer = match kind.stream {
        Some(st) if kind.indexer => {
            let ks = st.index_key_source;
            if st.topk_source != l
                || !(of_stream(ks) && hp.layers.get(ks).is_some_and(|k| k.index_keys))
            {
                return Err(refuse(format!(
                    "runs the indexer as top-k source {} over the keys of layer {ks}, which owns \
                     none of its stream",
                    st.topk_source
                )));
            }
            if ks == l && source.as_ref().is_none_or(|s| s.keys.is_none()) {
                return Err(refuse(
                    "scores its own index keys and writes none".to_string(),
                ));
            }
            Some(IndexerPlan {
                q_b: names::indexer_attn_q_b(l),
                proj: names::indexer_proj(l),
                owns_keys: ks == l,
            })
        }
        None if kind.indexer => {
            return Err(refuse("runs the indexer and attends no stream".to_string()));
        }
        _ => None,
    };
    let cand = cand_role(hp, words, l, kind, stream, source.as_ref())?;
    let tables = match stream {
        Some(_) => (Table::YarnForward, Table::YarnBack),
        None => (Table::WindowForward, Table::WindowBack),
    };
    let t = |table| words.tables[table_index(table)];
    let (forward, back) = (t(tables.0), t(tables.1));
    Ok(LayerPlan {
        names: Names {
            hc_fn: names::hc_attn_fn(l),
            hc_scale: names::hc_attn_scale(l),
            hc_base: names::hc_attn_base(l),
            norm: names::attn_norm(l),
            q_a: names::attn_q_a(l),
            q_a_norm: names::attn_q_a_norm(l),
            q_b: names::attn_q_b(l),
            kv: names::attn_kv(l),
            kv_norm: names::attn_kv_a_norm(l),
            sinks: names::attn_sinks(l),
            out_a: names::attn_output_a(l),
            out_b: names::attn_output_b(l),
            qkv: joint_name(l, JOINT_QKV),
            q: joint_name(l, JOINT_Q),
        },
        stream,
        source,
        indexer,
        one_launch: kind.one_launch(),
        cand,
        forward,
        back,
        tables,
    })
}

/// Layer `l`'s part in the candidate mask ([`Hparams::candidate_role`]),
/// with the load-time invariant the mask's wiring rests on: the source runs
/// the indexer over a ratio-1 stream whose compressor and index keys it owns
/// — the blocks are rows of one position each, and the kept list is made
/// from its own scores — and every consumer reads that stream's rows and
/// keys. A file that breaks it is refused by name: the engine builds the
/// mask or says why it cannot, never another model.
fn cand_role(
    hp: &Hparams,
    words: &WordsLayout,
    l: usize,
    kind: &LayerKind,
    stream: Option<usize>,
    source: Option<&SourcePlan>,
) -> Result<Option<CandidateRole>, GpuError> {
    let Some(role) = hp.candidate_role(l) else {
        return Ok(None);
    };
    let refuse = |detail: String| GpuError::Shape {
        what: WHAT,
        detail: format!("layer {l}: the candidate mask's {role:?}: {detail}"),
    };
    let (true, Some(st), Some(ks)) = (kind.indexer, stream, kind.stream) else {
        return Err(refuse(
            "it runs no indexer over a compressed stream".to_string(),
        ));
    };
    match role {
        CandidateRole::Source => {
            if words.streams[st].geom.ratio != 1 {
                return Err(refuse(format!(
                    "its stream compresses at ratio {}, and a block's rows are one position each",
                    words.streams[st].geom.ratio
                )));
            }
            if ks.kv_source != l || source.is_none_or(|s| s.keys.is_none()) {
                return Err(refuse(
                    "it owns neither its stream's compressor nor its index keys".to_string(),
                ));
            }
        }
        CandidateRole::Consumer => {
            let src = hp.candidates.map_or(l, |c| c.source_layer);
            if ks.kv_source != src || ks.index_key_source != src {
                return Err(refuse(format!(
                    "it reads the rows of layer {} and the keys of layer {}, not those of the \
                     source layer {src}, whose kept blocks it ranks among",
                    ks.kv_source, ks.index_key_source
                )));
            }
        }
    }
    Ok(Some(role))
}

/// The candidate mask over the card's layers: its shape and the plan stream
/// of its source layer, `None` where the load carries no mask or no layer of
/// the card reads a kept list. Every consumer — an indexer layer above the
/// source — must attend the source's own stream: the kept list a consumer
/// reads is the one its source wrote this pass, and a load that cannot
/// promise that is refused by name.
fn cand_plan(
    hp: &Hparams,
    plans: &[LayerPlan],
    first: usize,
) -> Result<Option<(CandShape, usize)>, GpuError> {
    let Some(mask) = hp.candidates else {
        return Ok(None);
    };
    if !plans.iter().any(|p| p.cand.is_some()) {
        return Ok(None);
    }
    let shape = CandShape::new(mask.topk_blocks, mask.block_size).map_err(|e| GpuError::Shape {
        what: WHAT,
        detail: format!(
            "the file's candidate mask (layer {}): {e}",
            mask.source_layer
        ),
    })?;
    let (src_l, src_stream) = plans
        .iter()
        .enumerate()
        .find(|(_, p)| p.cand == Some(CandidateRole::Source))
        .and_then(|(i, p)| Some((first + i, p.stream?)))
        .ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "the card's layers {first}..{} hold an indexer layer the candidate mask of layer \
                 {} serves, and not that layer, whose kept list they read",
                first + plans.len(),
                mask.source_layer
            ),
        })?;
    for (i, p) in plans.iter().enumerate() {
        if p.cand == Some(CandidateRole::Consumer) && p.stream != Some(src_stream) {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "layer {}: its candidate source layer {src_l} attends another stream, and the \
                     kept list it reads is its own stream's source's",
                    first + i
                ),
            });
        }
    }
    Ok(Some((shape, src_stream)))
}

/// The derived names [`join_projections`] files layer `l`'s row joins
/// under: `derived.blk.<l>.<what>`.
fn joint_name(l: usize, what: &str) -> String {
    format!("derived.blk.{l}.{what}")
}

/// q_a, kv and, on an indexer layer, the indexer's weights projection.
const JOINT_QKV: &str = "attn_q_a+kv+indexer.proj";
/// q_b and, on an indexer layer, the indexer's query projection.
const JOINT_Q: &str = "attn_q_b+indexer.attn_q_b";
/// A gated compressor's kv and gate projections.
const JOINT_KV_GATE: &str = "attn_compressor_kv+gate";

/// One row join [`join_projections`] makes on a layer: the derived name it
/// is filed under and its parts in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinGroup {
    /// The derived weight's name (`derived.blk.<l>.<what>`).
    pub joint: String,
    /// The file tensors whose rows the join concatenates, in that order.
    pub parts: Vec<String>,
}

/// The row joins layer `l` of the model `hp` describes would carry — the
/// one owner of which projections read one activation together:
///
/// - q_a, kv and, on an indexer layer, the indexer's weights projection
///   (the normed input);
/// - on an indexer layer, q_b and the indexer's query projection (q_a's
///   norm);
/// - a gated compressor's kv and gate projections (its normed input).
///
/// [`join_projections`] joins a group when every part is resident as Q3_K;
/// a gate that reads the plan against the resident weights folds the same
/// groups.
pub fn join_groups(hp: &Hparams, l: usize) -> Result<Vec<JoinGroup>, GpuError> {
    let kind = hp.layers.get(l).ok_or_else(|| GpuError::Shape {
        what: WHAT,
        detail: format!("layer {l} of a file of {} layers", hp.layers.len()),
    })?;
    let indexer = kind.indexer && kind.stream.is_some();
    let owns_gated =
        kind.compressor.is_some_and(|c| c.gated) && kind.stream.is_some_and(|st| st.kv_source == l);
    let mut groups = Vec::with_capacity(3);
    let mut qkv = vec![names::attn_q_a(l), names::attn_kv(l)];
    if indexer {
        qkv.push(names::indexer_proj(l));
        groups.push(JoinGroup {
            joint: joint_name(l, JOINT_Q),
            parts: vec![names::attn_q_b(l), names::indexer_attn_q_b(l)],
        });
    }
    groups.push(JoinGroup {
        joint: joint_name(l, JOINT_QKV),
        parts: qkv,
    });
    if owns_gated {
        groups.push(JoinGroup {
            joint: joint_name(l, JOINT_KV_GATE),
            parts: vec![names::attn_compressor_kv(l), names::attn_compressor_gate(l)],
        });
    }
    Ok(groups)
}

/// For layers `layers` of the model `hp` describes, move each group of
/// projections that read the same q8_1 activation ([`join_groups`]) into one
/// row stream ([`Weights::join_rows`]), so the chain runs the group as one
/// `q3k_gemv` launch — each row the same kernel on the same bits, only its
/// index moved. A group is joined only when every member is resident as
/// Q3_K; any other format keeps its separate launches. Load-time only.
pub fn join_projections(
    stream: &CudaStream,
    hp: &Hparams,
    layers: Range<usize>,
    w: &mut Weights,
) -> Result<(), GpuError> {
    let is_q3k = |w: &Weights, name: &str| {
        matches!(
            w.get(name),
            Some(DevWeight::KQuant {
                ty: GgmlType::Q3_K,
                ..
            })
        )
    };
    for l in layers {
        for g in join_groups(hp, l)? {
            if g.parts.iter().all(|p| is_q3k(w, p)) {
                let parts: Vec<&str> = g.parts.iter().map(String::as_str).collect();
                w.join_rows(stream, &parts, g.joint)?;
            }
        }
    }
    Ok(())
}

/// A layer's projections of the normed input as resident: one joined Q3_K
/// row stream, or q_a and kv in their own formats.
#[derive(Clone, Copy)]
enum Qkv<'w> {
    Joint(&'w DeviceTensor<u32>),
    Parts { q_a: Dense<'w>, kv: Dense<'w> },
}

impl<'w> Qkv<'w> {
    /// Layer `lp`'s: the join when resident — refused unless its rows are
    /// q_a's, kv's and, on an indexer layer, the indexer weights' — else the
    /// two projections.
    fn of(w: &'w Weights, lp: &LayerPlan, d: &Dims) -> Result<Qkv<'w>, GpuError> {
        let n = &lp.names;
        let index = if lp.indexer.is_some() {
            indexer::HEADS
        } else {
            0
        };
        match joint_q3k(w, &n.qkv)? {
            Some(t) if t.rows() == d.q_lora_rank + d.head_dim + index => Ok(Qkv::Joint(t)),
            Some(t) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{} is {} rows; q_a, kv and the indexer's weights are {}, {} and {index}",
                    n.qkv,
                    t.rows(),
                    d.q_lora_rank,
                    d.head_dim
                ),
            }),
            None => Ok(Qkv::Parts {
                q_a: Dense::of(w, &n.q_a, d.n_embd, d.q_lora_rank)?,
                kv: Dense::of(w, &n.kv, d.n_embd, d.head_dim)?,
            }),
        }
    }

    /// Whether the projections read the normed input in q8_1.
    fn reads_q8_1(&self) -> bool {
        match self {
            Qkv::Joint(_) => true,
            Qkv::Parts { q_a, kv } => q_a.reads_q8_1() || kv.reads_q8_1(),
        }
    }
}

/// A layer's projections of q_a's norm as resident: one joined Q3_K row
/// stream, or q_b and, on an indexer layer, the indexer's query in their own
/// formats.
#[derive(Clone, Copy)]
enum Query<'w> {
    Joint(&'w DeviceTensor<u32>),
    Parts {
        q_b: Dense<'w>,
        index_q: Option<Dense<'w>>,
    },
}

impl<'w> Query<'w> {
    /// Layer `lp`'s: the join when resident — refused unless its rows are
    /// q_b's and the indexer query's — else the projections.
    fn of(w: &'w Weights, lp: &LayerPlan, d: &Dims) -> Result<Query<'w>, GpuError> {
        let n = &lp.names;
        let q_rows = d.n_head * d.head_dim;
        let index_rows = indexer::HEADS * indexer::HEAD_DIM;
        match (joint_q3k(w, &n.q)?, &lp.indexer) {
            (Some(t), Some(_)) if t.rows() == q_rows + index_rows => Ok(Query::Joint(t)),
            (Some(t), _) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "{} is {} rows on a layer that runs the indexer: {}; q_b and the indexer's \
                     query are {q_rows} and {index_rows}",
                    n.q,
                    t.rows(),
                    lp.indexer.is_some()
                ),
            }),
            (None, ip) => Ok(Query::Parts {
                q_b: Dense::of(w, &n.q_b, d.q_lora_rank, q_rows)?,
                index_q: ip
                    .as_ref()
                    .map(|ip| Dense::of(w, &ip.q_b, d.q_lora_rank, index_rows))
                    .transpose()?,
            }),
        }
    }

    /// Whether q_a's norm leaves its q8_1 form for them.
    fn reads_q8_1(&self) -> bool {
        match self {
            Query::Joint(_) => true,
            Query::Parts { q_b, index_q } => {
                q_b.reads_q8_1() || index_q.is_some_and(|q| q.reads_q8_1())
            }
        }
    }
}

/// The derived row join `name` when [`join_projections`] filed it; refused
/// when the name holds anything but a Q3_K row stream.
fn joint_q3k<'w>(w: &'w Weights, name: &str) -> Result<Option<&'w DeviceTensor<u32>>, GpuError> {
    match w.get(name) {
        None => Ok(None),
        Some(DevWeight::KQuant {
            ty: GgmlType::Q3_K,
            w,
            ..
        }) => Ok(Some(w)),
        Some(_) => Err(missing(name, "a Q3_K row join")),
    }
}

/// F32 vector `name`: a gain, the sinks, HC_PRE's scales or offsets.
fn vector<'w>(w: &'w Weights, name: &str) -> Result<&'w DeviceBuffer<f32>, GpuError> {
    match w.get(name) {
        Some(DevWeight::F32 { w, .. }) => Ok(w.buf()),
        _ => Err(missing(name, "resident as F32")),
    }
}

fn missing(name: &str, need: &'static str) -> GpuError {
    GpuError::Tensor {
        what: WHAT,
        name: name.to_string(),
        need,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress::StepInts;
    use crate::params::{ImageDims, StepImage};
    use crate::rope::RopeSpec;
    use model::arch::deepseek41::plan::StepPlan;

    const WINDOW: u32 = 128;
    const CTX: u64 = 4096;
    const ROPE_DIMS: usize = 64;

    /// The gather's pairs applied on the host to the image of every position
    /// through two windows and past the ratios' residues give, per stream,
    /// the attention's pair `[window length, visible rows]` and exactly the
    /// words `CompGeom::pack` writes from the same plan; the window-only pair
    /// and the tables are the image's.
    #[test]
    fn gathered_words_are_the_launch_layouts() {
        let ratios = [0, 0, 2, 2, 1, 1];
        let planner = Planner::new(WINDOW, &ratios, 4, CTX).expect("a planner");
        let layout = ImageLayout::new(ImageDims {
            tokens: 1,
            window: WINDOW,
            stream_ratios: planner.stream_ratios().to_vec(),
            rope_dims: ROPE_DIMS,
            n_embd: 8,
            embd_bytes: 16,
            engram_bytes: 6,
        })
        .expect("a layout");
        let (words, src, dst) = plan_words(&layout, CTX as usize).expect("the pairs");
        let window = RopeSpec::window(10_000.0, ROPE_DIMS);
        let yarn = RopeSpec::yarn(160_000.0, 16.0, 65_536, 32.0, 1.0, ROPE_DIMS);
        let mut image = StepImage::new(layout.clone(), &window, &yarn).expect("an image");
        let mut plan = StepPlan::default();
        let history: Vec<u32> = (0..600).map(|t| t * 7 % 1000).collect();
        for pos in [0u32, 1, 2, 3, 4, 126, 127, 128, 129, 300, 301, 511, 512] {
            let at = pos as usize;
            planner
                .plan_into(&history[at..=at], pos, &history[..at], &mut plan)
                .expect("a plan");
            image
                .build(&plan, &[0u8; 16], &[0u8; 6])
                .expect("an image of the plan");
            let mut got = vec![0u32; words.len];
            for (&s, &d) in src.iter().zip(&dst) {
                got[d as usize] = image.words()[s as usize];
            }
            let len = pos.min(WINDOW - 1) + 1;
            assert_eq!(got[words.pos], pos, "position at {pos}");
            assert_eq!(
                got[words.window_vis..][..2],
                [len, 0],
                "window pair at {pos}"
            );
            let img = layout.view(image.words()).expect("a view");
            for (t, &at) in Table::ALL.iter().zip(&words.tables) {
                assert_eq!(&got[at..][..ROPE_DIMS], img.table(0, *t), "{t:?} at {pos}");
            }
            for (s, (sw, st)) in words.streams.iter().zip(&plan.streams).enumerate() {
                assert_eq!(
                    got[sw.vis..][..2],
                    [len, st.n_visible[0]],
                    "stream {s} pair at {pos}"
                );
                let mut packed = vec![0u32; sw.geom.words()];
                sw.geom
                    .pack(
                        &StepInts {
                            write_row: &st.state_write,
                            read: &st.state_read,
                            persist_src: &st.persist_src,
                            persist_dst: &st.persist_dst,
                        },
                        &mut packed,
                    )
                    .expect("the plan packs");
                assert_eq!(
                    &got[sw.step..][..packed.len()],
                    &packed[..],
                    "stream {s} step words at {pos}"
                );
                let cs = &got[sw.cs..][..ROPE_DIMS];
                match img.row_table(s, 0) {
                    Some(t) => assert_eq!(cs, t, "stream {s} row table at {pos}"),
                    None => assert_eq!(
                        cs,
                        img.table(0, Table::YarnForward),
                        "stream {s} ratio-1 table at {pos}"
                    ),
                }
            }
        }
    }
}
