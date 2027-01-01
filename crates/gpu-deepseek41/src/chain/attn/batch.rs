//! A prompt batch's attention sub-layer with its projections batch-wide
//! ([`AttnChain::enqueue_batch_layer`]; its buffers are an [`AttnBatch`]).
//!
//! The layer's chunks run in position order, each chunk's tokens as that
//! many decode steps ([`AttnChain::enqueue_layer`]) would run them, but a
//! launch that reads the layer's input alone runs once over a sub-block of
//! chunks instead of once a chunk:
//!
//! 1. before the chunks, once over the layer's block: HC_PRE on the piece's
//!    branch, in groups of [`HC_MAX_TOKENS`] tokens in one grid
//!    ([`HcKernels::enqueue_pre_groups`]);
//! 2. per sub-block, before its chunks: the attention norm with the q8_1
//!    form the step's launches of the layer read, the compressor's
//!    projections, the joined q_a·kv (·indexer weights) projection and, in
//!    the block, q_a's norm, the query projection and the tail rope — a
//!    projection in joined Q3_K one launch over the sub-block's chunks as
//!    column groups ([`ColGroups`], a chunk a group), any other format the
//!    step's own m-column launcher a chunk ([`DenseKernels::enqueue_m`],
//!    reading the f32 form of the normed rows), each copy token-major one
//!    launch;
//! 3. in position order, the stages that carry state from a position to the
//!    next. A layer that owns no compressor and runs no indexer runs them in
//!    the block once a sub-block ([`block_rows`]): the latent rows into the
//!    staging, the staged attention over the lists the layer's stream kept
//!    for the batch, and the commit. Elsewhere they run a chunk at a time
//!    ([`chunk_rows`]): the compressor's pooled row and index key, the latent
//!    row into the staging (before the block, into the ring), the indexer,
//!    the staged attention and its commit;
//! 4. per sub-block of the block, after its chunks: the inverse rope, the
//!    heads' q8_1 form, wo_a's block diagonal, wo_a's q8_1 form, wo_b and
//!    its copy token-major into the layer's output;
//! 5. after the chunks, once over the block: the branch's join and HC_POST
//!    with the next fold.
//!
//! Every launch writes, per token, what the decode step's launch writes at
//! that token's position, and the prefill gate holds a prompt to its steps:
//! a column group is the one-column launch on each of its columns, bit for
//! bit (`cores::q3k_row_dot`'s contract; the m-column gemvs' columns are
//! their one-column launches' by the same rule), the norms and the quantizer
//! are column-local, HC_PRE, the ropes and HC_POST token-local, and a
//! chunk's staged attention and commit leave each of its tokens what its
//! step leaves. The projections' tensors are resolved once a layer-batch
//! ([`LayerTensors`]).
//!
//! A sub-block is a chunk shorter than [`HC_MAX_TOKENS`] alone, or a run of
//! 1, 2, 4, 8 or 16 whole chunks ([`SubBlocks`], the prompt batch's sizing's):
//! the fused norm writes the q8_1 form of exactly its tokens, so the batch
//! keeps one per token count a sub-block can have ([`SUB_COUNTS`]). Where a
//! bulk load attends a sub-block in one launch ([`block_rows`]), its rows stage
//! at once, and the cut keeps them inside the staging.

use std::ops::Range;

use bloomery_gpu::q8f32::Q8_0GemvHeadsMcolArgs;
use bloomery_gpu::{ColGroups, FaultSink, Gpu, GpuError, Q8Act};
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, sys};

use super::*;
use crate::dense::{Dense, Q3kHeadsGroupsArgs, Q5kHeadsGroupsArgs, RowsPart};
use crate::params::ImageLayout;
use crate::span::{span, span_mut};
use bloomery_gpu::hc::{HcFn, HcFnArgs};

mod wide;

pub use wide::WideProj;
use wide::WideWeights;

const WHAT_BATCH: &str = "deepseek41 AttnBatch";

/// The rope tables' place in [`AttnBatchLens::f32s`].
const TABLES_AT: usize = 15;

pub use model::arch::deepseek41::batch::SUB_TOKENS;
/// The tokens a sub-block holds at most; its token counts, ascending: a short
/// chunk's, a whole chunk's, and runs of 2, 4, 8 and 16 whole chunks; and the
/// cut itself. The prompt batch's sizing owns them ([`batch41`]), which sizes
/// the buffers by them.
use model::arch::deepseek41::batch::{
    self as batch41, AttnBatchCard, AttnBatchLens, SUB_COUNTS, SubBlocks, WideLens,
};
// The sizing's chunk and HC_PRE piece are the kernels'.
const _: () = assert!(batch41::CHUNK == HC_MAX_TOKENS && batch41::HC_PIECE == HC_PIECE);
const _: () = assert!(batch41::INDEX_HEADS == indexer::HEADS);

/// Events [`AttnBatch`] records around a layer's projection phases at most
/// when timed: a start and an end for each sub-block's phase before its
/// chunks and after them, over a latent part and a block of at most
/// [`SubBlocks::bound`] sub-blocks each (`one_launch`: a bulk load's).
fn phase_events(chunks: usize, one_launch: bool) -> usize {
    2 * 3 * SubBlocks::bound(chunks, one_launch)
}

/// `n`'s place in [`SUB_COUNTS`], refused for a count no sub-block has or
/// one past the `held` counts a batch holds.
fn count_at(n: usize, held: usize) -> Result<usize, GpuError> {
    SUB_COUNTS
        .iter()
        .position(|&c| c == n)
        .filter(|&i| i < held)
        .ok_or_else(|| GpuError::Shape {
            what: WHAT_BATCH,
            detail: format!(
                "a sub-block of {n} tokens; the batch holds q8_1 forms of {:?} tokens",
                &SUB_COUNTS[..held.min(SUB_COUNTS.len())]
            ),
        })
}

/// A layer's caches as a prompt batch reads and writes them: its window ring
/// and shadow, its compressed rows, and the batch's list, an entry run a token
/// of the batch.
pub struct ChunkCaches<'a> {
    pub ring: &'a mut DeviceTensor<u16>,
    pub shadow: &'a mut DeviceTensor<u16>,
    pub compressed: Compressed<'a>,
    pub selection: Selection<'a>,
}

/// Where [`AttnChain::enqueue_batch_layer`] finds the layer's caches, borrowed
/// anew for each run of tokens it enqueues.
pub trait ChunkSource {
    fn caches(&mut self) -> Result<ChunkCaches<'_>, GpuError>;
}

/// What a layer of a prompt batch reads and writes besides its caches.
pub struct BatchIo<'a> {
    /// The batch's place in its group: the set of rope tables it reads
    /// ([`AttnBatch::stage_tables`]).
    pub set: usize,
    /// The batch's chunks, positions cut at multiples of [`HC_MAX_TOKENS`],
    /// chunk `k` reading row `row + k` of the piece's words: the layer runs
    /// its latent rows from chunk `run` on and its block from chunk `full`
    /// on.
    pub cuts: &'a [Range<usize>],
    pub row: usize,
    pub run: usize,
    pub full: usize,
    /// Per token of the batch: the streams and the fold the sub-layer reads,
    /// and the streams and fold it leaves over the block's tokens.
    pub streams_in: &'a DeviceBuffer<f32>,
    pub fold_in: &'a DeviceBuffer<f32>,
    pub streams_out: &'a mut DeviceBuffer<f32>,
    pub fold_out: &'a mut DeviceBuffer<f32>,
    /// A chunk's latent rows before its commit ([`StageIo::rows`]).
    pub staging: &'a mut DeviceTensor<u16>,
    /// The layer-batch's queue entries: the sub-layer adds each entry it
    /// enqueues, where it enqueues it.
    pub entries: &'a mut u64,
    /// In a bulk pass, the buffers a block's projections run batch-wide in,
    /// on the layers that take them ([`WideProj`]).
    pub wide: Option<&'a mut WideProj>,
}

/// The queue entries a layer-batch's sites enqueue — launches, copies, event
/// records, stream waits — counted at each site as it enqueues: one for each
/// launch the site makes itself, and for a call that enqueues several (a
/// fork's record and wait, the compressor's rows, the indexer, the staged
/// attention and its commit) the entries that call makes.
struct Entries<'a>(&'a mut u64);

impl Entries<'_> {
    /// `r`, one launch, counted once it is enqueued.
    fn one<T, E>(&mut self, r: Result<T, E>) -> Result<T, E> {
        self.of(1, r)
    }

    /// `r`, a call that enqueues `n` entries, counted once it has.
    fn of<T, E>(&mut self, n: u64, r: Result<T, E>) -> Result<T, E> {
        let v = r?;
        *self.0 += n;
        Ok(v)
    }
}

/// A layer's tensors as the batch path reads them, resolved once a
/// layer-batch. Every projection runs the step's own launcher for its
/// format ([`DenseKernels::enqueue_m`] and the block diagonal's), so the
/// path reads the formats the step reads and refuses, by name, what the
/// step refuses.
struct LayerTensors<'w> {
    hc: HcFn<'w>,
    norm: &'w DeviceBuffer<f32>,
    /// q_a, kv and, on an indexer layer, the indexer's weights: the joined
    /// Q3_K row stream, or each in its own format.
    qkv: Qkv<'w>,
    /// q_a, kv and, on an indexer layer, the indexer's weights: rows.
    qkv_rows: usize,
    /// The indexer's weights projection when the q_a·kv join did not form
    /// (the join carries it otherwise).
    index_w: Option<Dense<'w>>,
    q_a_norm: &'w DeviceBuffer<f32>,
    /// q_b — joined with the indexer's query on an indexer layer — or each
    /// in its own format, and their rows.
    query: Query<'w>,
    q_rows: usize,
    kv_norm: &'w DeviceBuffer<f32>,
    sinks: &'w DeviceBuffer<f32>,
    /// `attn_output_a`, in one of the step's block-diagonal formats (Q3_K,
    /// Q8_0, Q5_K, MXFP8; [`sub_post`] launches it).
    out_a: Dense<'w>,
    out_b: Dense<'w>,
    source: Option<SourceTensors<'w>>,
}

impl<'w> LayerTensors<'w> {
    fn of(
        w: &'w Weights,
        lp: &LayerPlan,
        d: &Dims,
        words: &WordsLayout,
    ) -> Result<LayerTensors<'w>, GpuError> {
        let n = &lp.names;
        let refuse = |name: &str, need: &'static str| GpuError::Tensor {
            what: WHAT_BATCH,
            name: name.to_string(),
            need,
        };
        let qkv = Qkv::of(w, lp, d)?;
        let query = Query::of(w, lp, d)?;
        let index_w = match (&qkv, &lp.indexer) {
            (Qkv::Parts { .. }, Some(ip)) => {
                Some(Dense::of(w, &ip.proj, d.n_embd, indexer::HEADS)?)
            }
            _ => None,
        };
        let groups = d.n_head * d.head_dim / d.group_k;
        let out_a @ (Dense::Q8_0 { .. } | Dense::Q3K(_) | Dense::Q5K(_) | Dense::Mxfp8(_)) =
            Dense::of(w, &n.out_a, d.group_k, groups * d.o_lora_rank)?
        else {
            return Err(refuse(&n.out_a, "Q3_K, Q5_K, Q8_0 or MXFP8"));
        };
        let out_b = Dense::of(w, &n.out_b, groups * d.o_lora_rank, d.n_embd)?;
        let source = match &lp.source {
            Some(sp) => {
                let ratio = words.streams[sp.stream].geom.ratio;
                Some(SourceTensors::of(w, sp, (d.n_embd, ratio), ratio > 1)?)
            }
            None => None,
        };
        let hc = HcFn::of(
            w,
            WHAT_BATCH,
            [&n.hc_fn, &n.hc_scale, &n.hc_base],
            (d.hc_eps, d.hc_iters),
        )?;
        let index = if lp.indexer.is_some() {
            indexer::HEADS
        } else {
            0
        };
        let index_q = if lp.indexer.is_some() {
            indexer::HEADS * indexer::HEAD_DIM
        } else {
            0
        };
        Ok(LayerTensors {
            hc,
            norm: vector(w, &n.norm)?,
            qkv,
            qkv_rows: d.q_lora_rank + d.head_dim + index,
            index_w,
            q_a_norm: vector(w, &n.q_a_norm)?,
            query,
            q_rows: d.n_head * d.head_dim + index_q,
            kv_norm: vector(w, &n.kv_norm)?,
            sinks: vector(w, &n.sinks)?,
            out_a,
            out_b,
            source,
        })
    }
}

/// The buffers of [`AttnChain::enqueue_batch_layer`] for groups of up to
/// `sets` batches of up to `tokens` positions ([`AttnChain::batch`]): the
/// launches before a sub-block's chunks write them, the chunks and the
/// launches after them read them. Per token of a batch of the group: the
/// rope tables, which the group's prologue stages for every batch at once;
/// per token of the batch: HC_PRE's result and the sub-layer's output; per
/// token of a sub-block ([`SUB_TOKENS`] at most): everything else.
pub struct AttnBatch {
    tokens: usize,
    sets: usize,
    /// Tokens a sub-block's buffers hold.
    sub: usize,
    rope_dims: usize,
    hc_pre: HcPreScratch,
    mixes: DeviceBuffer<f32>,
    hc: DeviceBuffer<f32>,
    /// The attention norm, f32, and its q8_1 form per [`SUB_COUNTS`] count.
    normed: DeviceBuffer<f32>,
    normed_acts: Vec<Q8Act>,
    /// The joined projection of the normed input, as the column groups lay
    /// it out ([`Gpu::enqueue_gemv_q3k_groups`]), then q_a and the latent
    /// projection token-major.
    raw_qkv: DeviceBuffer<f32>,
    q_a: DeviceBuffer<f32>,
    kv: DeviceBuffer<f32>,
    /// q_a's norm, f32, and its q8_1 form per count.
    q_a_normed: DeviceBuffer<f32>,
    q_a_acts: Vec<Q8Act>,
    /// q_a's norm's projections as laid out, then the query heads
    /// token-major after the tail rope.
    raw_q: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    /// On a card with a compressor layer: its projections as laid out — the
    /// gate's from a sub-block's rows of kv on when they are two launches —
    /// then kv ([`COMP_KV`]) and the gate's ([`COMP_SCORE`]) token-major,
    /// each [`HC_MAX_TOKENS`] rows past a sub-block's: the pooling launchers
    /// bound a chunk's reads by the stream geometry's tokens.
    comp_raw: Option<DeviceBuffer<f32>>,
    comp: Option<PartedBuffer<f32, 2>>,
    /// The attention output, token-major.
    y: DeviceBuffer<f32>,
    /// The heads' q8_1 form, a column per output group and token; wo_a
    /// token-major; its q8_1 form; wo_a's per chunk count, the unjoined
    /// wo_b's K-quant launches read; wo_b as laid out.
    heads: Q8Act,
    wo_a: DeviceBuffer<f32>,
    wo_a_act: Q8Act,
    wo_a_acts: Vec<Q8Act>,
    raw_out: DeviceBuffer<f32>,
    /// The sub-layer's output, per token of the batch: HC_POST's input.
    out: DeviceBuffer<f32>,
    /// Per batch of the group, per table of [`Table::ALL`], per token of the
    /// batch, its rope table ([`AttnBatch::stage_tables`]), and the host copy
    /// it is uploaded from.
    tables: DeviceBuffer<f32>,
    tables_host: Vec<f32>,
    /// The buffers of a sub-block's one attention launch, in a bulk pass's
    /// call ([`AttnBatch::open_group`]), and what its tables stand in for.
    whole: Option<WholeRows>,
    own: Option<OwnTables>,
    /// With card timing on: an event pair around each projection phase, the
    /// pairs recorded since the last [`AttnBatch::take_card_ms`].
    marks: Vec<CudaEvent>,
    marked: usize,
    timed: bool,
}

/// A default group's tables while a bulk pass's call runs its own.
struct OwnTables {
    tables: DeviceBuffer<f32>,
    tables_host: Vec<f32>,
    sets: usize,
}

/// What a sub-block's attention runs in as one launch ([`block_rows`]): views
/// of a call's room.
struct WholeRows {
    /// Per token of a sub-block: the latent row in f32 and its heads'
    /// partials.
    kv_row: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    /// Per batch of the group, per token: its position; and per class of
    /// layer — the window's alone, then each stream's — its window keys and
    /// compressed rows ([`AttnArgs::vis`]). Staged and uploaded with the
    /// tables.
    pos: DeviceBuffer<u32>,
    pos_host: Vec<u32>,
    vis: DeviceBuffer<u32>,
    vis_host: Vec<u32>,
    /// Tokens of a batch, and classes of [`WholeRows::vis`].
    tokens: usize,
    classes: usize,
}

impl WholeRows {
    fn cut(
        room: &mut Rooms,
        lens: &WideLens,
        tokens: usize,
        classes: usize,
    ) -> Result<WholeRows, GpuError> {
        Ok(WholeRows {
            kv_row: room.take(lens.kv_row)?,
            part_v: room.take(lens.part_v)?,
            part_ms: room.take(lens.part_ms)?,
            pos: room.take(lens.pos)?,
            pos_host: vec![0; lens.pos],
            vis: room.take(lens.vis)?,
            vis_host: vec![0; lens.vis],
            tokens,
            classes,
        })
    }

    /// Where class `class`'s counts of the group's batch `set` start in
    /// [`WholeRows::vis`].
    fn vis_at(&self, set: usize, class: usize) -> usize {
        (set * self.classes + class) * 2 * self.tokens
    }

    /// The positions and counts of the group's batch `set` from its token `at`
    /// on, `img`'s `m` tokens', into the host copy.
    fn stage(&mut self, img: &crate::params::ImageView<'_>, set: usize, at: usize, m: usize) {
        for t in 0..m {
            let tok = img.token(t);
            self.pos_host[set * self.tokens + at + t] = tok.pos;
            for class in 0..self.classes {
                let rows = match class {
                    0 => 0,
                    s => img.stream(s - 1).n_visible[t],
                };
                let dst = self.vis_at(set, class) + 2 * (at + t);
                self.vis_host[dst..dst + 2].copy_from_slice(&[tok.len, rows]);
            }
        }
    }

    /// The first `sets` batches' host copies to the card, a transfer each.
    fn upload(&mut self, stream: &CudaStream, sets: usize) -> Result<(), GpuError> {
        let (len, vis) = (sets * self.tokens, self.vis_at(sets, 0));
        let mut dst = span_mut(WHAT_BATCH, &mut self.pos, 0, len)?;
        dst.copy_from_host(stream, &self.pos_host[..len])?;
        let mut dst = span_mut(WHAT_BATCH, &mut self.vis, 0, vis)?;
        dst.copy_from_host(stream, &self.vis_host[..vis])?;
        Ok(())
    }
}

/// A q8_1 form of `m` columns of `k` values: past eight columns only the
/// per-slot allocation takes them.
fn act(stream: &CudaStream, m: usize, k: usize) -> Result<Q8Act, GpuError> {
    if m <= 8 {
        Q8Act::with_k(stream, m, k)
    } else {
        Q8Act::with_slots(stream, m, k)
    }
}

impl AttnBatch {
    /// Device bytes of the buffers.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        let f32s = [
            &self.mixes,
            &self.hc,
            &self.normed,
            &self.raw_qkv,
            &self.q_a,
            &self.kv,
            &self.q_a_normed,
            &self.raw_q,
            &self.q,
            &self.y,
            &self.wo_a,
            &self.raw_out,
            &self.out,
            &self.tables,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>()
            + self.comp_raw.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.comp.as_ref().map_or(0, |c| c.whole().num_bytes());
        let acts = self
            .normed_acts
            .iter()
            .chain(&self.q_a_acts)
            .chain([&self.heads, &self.wo_a_act])
            .chain(&self.wo_a_acts)
            .map(|a| q8act_bytes(a.m(), 256 * a.n_sb()))
            .sum::<usize>();
        f32s + acts + self.hc_pre.device_bytes()
    }

    /// Of [`AttnBatch::device_bytes`], the rope tables of every batch of a
    /// group.
    #[must_use]
    pub fn tables_bytes(&self) -> usize {
        self.tables.num_bytes()
    }

    /// Cut from `room` what a group of a bulk pass's `sets` batches takes past
    /// the default's, the call's until [`AttnBatch::close_group`]: the tables
    /// of every batch of it, and the buffers of a sub-block's one attention
    /// launch, which the layers that take it run from then on. `lens` is the
    /// sizing of that group ([`AttnChain::batch_lens`]). On an error the
    /// default's stand.
    pub fn open_group(
        &mut self,
        room: &mut Rooms,
        (lens, streams): (&AttnBatchLens, usize),
        sets: usize,
    ) -> Result<(), GpuError> {
        let (Some(wide), None) = (lens.wide.as_ref(), self.own.as_ref()) else {
            return Err(GpuError::State {
                what: WHAT_BATCH,
                missing: "a bulk pass's sizing, and the end of the call before",
            });
        };
        let tables = room.take(lens.f32s[TABLES_AT])?;
        self.whole = Some(WholeRows::cut(room, wide, self.tokens, 1 + streams)?);
        let host = vec![0.0; lens.f32s[TABLES_AT]];
        self.own = Some(OwnTables {
            tables: std::mem::replace(&mut self.tables, tables),
            tables_host: std::mem::replace(&mut self.tables_host, host),
            sets: std::mem::replace(&mut self.sets, sets),
        });
        Ok(())
    }

    /// The default group's tables back, the call's views gone. The room's next
    /// user follows every launch over them. Nothing without an open group.
    pub fn close_group(&mut self) {
        self.whole = None;
        if let Some(own) = self.own.take() {
            self.tables = own.tables;
            self.tables_host = own.tables_host;
            self.sets = own.sets;
        }
    }

    /// How the tables are laid out ([`batch_table`]).
    fn table_dims(&self) -> TableDims {
        TableDims {
            tokens: self.tokens,
            nd: self.rope_dims,
        }
    }

    /// A chunk's rope tables, positions and visible counts into the host copy
    /// of the group's batch `set` at its batch tokens `tokens`: the chunk's
    /// token `t`'s of the chunk image `words` (of `layout`) as
    /// [`ImageView`](crate::params::ImageView) reads them.
    /// Refused past the group's batches, the batch's tokens or the image's.
    pub fn stage_tables(
        &mut self,
        layout: &ImageLayout,
        words: &[u32],
        set: usize,
        tokens: Range<usize>,
    ) -> Result<(), GpuError> {
        let (at, m) = (tokens.start, tokens.len());
        let img = layout.view(words)?;
        let nd = self.rope_dims;
        if set >= self.sets
            || at + m > self.tokens
            || m > layout.dims().tokens
            || layout.dims().rope_dims != nd
            || self
                .whole
                .as_ref()
                .is_some_and(|w| layout.streams().len() + 1 != w.classes)
        {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "{m} tokens' tables from token {at} of batch {set} of a group of {} batches \
                     of {}, from an image of {} tokens of {} rope values (the batch's {nd})",
                    self.sets,
                    self.tokens,
                    layout.dims().tokens,
                    layout.dims().rope_dims
                ),
            });
        }
        let base = set * Table::ALL.len();
        for (i, table) in Table::ALL.into_iter().enumerate() {
            for t in 0..m {
                let dst = ((base + i) * self.tokens + at + t) * nd;
                for (d, &w) in self.tables_host[dst..dst + nd]
                    .iter_mut()
                    .zip(img.table(t, table))
                {
                    *d = f32::from_bits(w);
                }
            }
        }
        if let Some(whole) = &mut self.whole {
            whole.stage(&img, set, at, m);
        }
        Ok(())
    }

    /// The host copy of the first `sets` batches' tables, positions and
    /// counts to the card, a transfer each; it waits for the stream.
    pub fn upload_tables(&mut self, stream: &CudaStream, sets: usize) -> Result<(), GpuError> {
        let len = sets * Table::ALL.len() * self.tokens * self.rope_dims;
        if sets == 0 || sets > self.sets {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!("the tables of {sets} batches of a group of {}", self.sets),
            });
        }
        let mut dst = span_mut(WHAT_BATCH, &mut self.tables, 0, len)?;
        dst.copy_from_host(stream, &self.tables_host[..len])?;
        match &mut self.whole {
            Some(whole) => whole.upload(stream, sets),
            None => Ok(()),
        }
    }

    /// Time each layer's projection phases with events from the next layer
    /// on: an event pair around each ([`AttnBatch::take_card_ms`]). The
    /// events are made the first time it is turned on, for batches of the
    /// piece's rows of chunks over `layer_batches` layer-batches — a group's
    /// layers times its batches, all read at the group's end.
    pub fn set_card_timing(
        &mut self,
        gpu: &Gpu,
        on: bool,
        layer_batches: usize,
    ) -> Result<(), GpuError> {
        let chunks = self.tokens.div_ceil(HC_MAX_TOKENS) + 1;
        // A bulk pass's call may follow, whose layers run in one launch.
        let bound = phase_events(chunks, true).max(phase_events(chunks, false));
        let want = layer_batches * bound;
        while on && self.marks.len() < want {
            self.marks.push(
                gpu.context()
                    .new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?,
            );
        }
        self.timed = on;
        self.marked = 0;
        Ok(())
    }

    /// The card time of the projection phases timed since the last call, in
    /// ms, summed — which waits for the last of them — and none again.
    pub fn take_card_ms(&mut self) -> Result<f64, GpuError> {
        let (pairs, _) = self.marks[..self.marked].as_chunks::<2>();
        let mut ms = 0.0f64;
        for [e0, e1] in pairs {
            ms += f64::from(e0.elapsed_ms(e1)?);
        }
        self.marked = 0;
        Ok(ms)
    }

    /// With card timing on, the next event recorded on `stream` — a phase's
    /// start or end; the pool is sized for every phase a batch can have, and
    /// running past it is refused.
    fn mark(&mut self, stream: &CudaStream, ent: &mut Entries<'_>) -> Result<(), GpuError> {
        if !self.timed {
            return Ok(());
        }
        let e = self.marks.get(self.marked).ok_or(GpuError::State {
            what: WHAT_BATCH,
            missing: "an event for a projection phase: the pool is sized for a batch",
        })?;
        ent.one(e.record(stream))?;
        self.marked += 1;
        Ok(())
    }
}

/// What every launch of one layer-batch reads besides its buffers.
struct BatchCx<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    k: &'a Kernels,
    d: &'a Dims,
    words: &'a Words,
    lp: &'a LayerPlan,
    t: &'a LayerTensors<'a>,
    layer: usize,
    fault: FaultSink,
    cuts: &'a [Range<usize>],
    /// The batch's first position, its place in its group and its chunk 0's
    /// row of words.
    base: usize,
    set: usize,
    row: usize,
    top_k: usize,
}

impl BatchCx<'_> {
    /// The batch's token chunk `k` starts at, its end past the last chunk.
    fn token(&self, k: usize) -> usize {
        match self.cuts.get(k) {
            Some(r) => r.start - self.base,
            None => self.cuts.last().map_or(0, |r| r.end - self.base),
        }
    }

    /// Chunk `k`'s launch context: its row of words and its tokens.
    fn chunk(&self, k: usize) -> Result<Cx<'_>, GpuError> {
        Ok(Cx {
            gpu: self.gpu,
            w: self.w,
            k: self.k,
            d: self.d,
            words: self.words.of(self.row + k)?,
            row: self.row + k,
            layer: self.layer,
            fault: self.fault,
            m: self.cuts[k].len(),
        })
    }

    /// The column groups of sub-block `sb`'s tokens: a chunk a group.
    fn groups(&self, sb: &Range<usize>) -> Result<ColGroups, GpuError> {
        ColGroups::new(
            0,
            self.cuts[sb.start].len(),
            self.token(sb.end) - self.token(sb.start),
        )
    }

    /// Rows of the joined projection of the normed input, and of q_a's norm.
    fn qkv_rows(&self) -> usize {
        self.t.qkv_rows
    }

    fn q_rows(&self) -> usize {
        self.t.q_rows
    }
}

impl AttnChain {
    /// Whether every layer's tensors are in the formats the prompt batch's
    /// launches read ([`LayerTensors::of`]): `Ok`, or the first layer's
    /// refusal by name. Load-time only.
    pub fn batch_formats(&self, w: &Weights) -> Result<(), GpuError> {
        self.plans
            .iter()
            .try_for_each(|lp| LayerTensors::of(w, lp, &self.dims, &self.words.layout).map(drop))
    }

    /// A tensor a layer whose projections a bulk pass runs in the default
    /// launches, a chunk of eight rows at a time: the first that is in a format
    /// the batch-wide ones do not read. Load-time only.
    pub fn chunked_projections(&self, w: &Weights) -> Result<Vec<String>, GpuError> {
        let mut by_chunk = Vec::new();
        for lp in &self.plans {
            let t = LayerTensors::of(w, lp, &self.dims, &self.words.layout)?;
            if let Err(name) = WideWeights::of(&t, &self.dims) {
                by_chunk.push(name(&lp.names).to_string());
            }
        }
        Ok(by_chunk)
    }

    /// The lengths of the batch-wide buffers for groups of `sets` batches of
    /// up to `tokens` positions; with `whole`, a bulk pass's group, the buffers
    /// of a sub-block's one attention launch too ([`AttnBatch::open_group`]).
    #[must_use]
    pub fn batch_lens(
        &self,
        hp: &Hparams,
        tokens: usize,
        (sets, whole): (usize, bool),
    ) -> AttnBatchLens {
        let card = AttnBatchCard {
            any_source: self.plans.iter().any(|p| p.source.is_some()),
            any_indexer: self.plans.iter().any(|p| p.indexer.is_some()),
            whole,
            segs: self.segs,
            streams: self.streams(),
        };
        AttnBatchLens::of(hp, tokens, sets, card)
    }

    /// The compressed streams of the step words.
    #[must_use]
    pub fn streams(&self) -> usize {
        self.words.layout.streams.len()
    }

    /// The buffers of [`AttnChain::enqueue_batch_layer`] for groups of up to
    /// `sets` batches of up to `tokens` positions, refused by name when they
    /// do not fit the card's free memory ([`Gpu::alloc_room`]). Load-time
    /// only.
    pub fn batch(
        &self,
        gpu: &Gpu,
        hp: &Hparams,
        tokens: usize,
        sets: usize,
    ) -> Result<AttnBatch, GpuError> {
        let d = &self.dims;
        let stream = gpu.stream();
        let any_source = self.plans.iter().any(|p| p.source.is_some());
        let lens = self.batch_lens(hp, tokens, (sets, false));
        let (s, nd) = (lens.sub, d.rope_dims);
        let groups = d.n_head * d.head_dim / d.group_k;
        let counts: Vec<usize> = SUB_COUNTS.iter().copied().filter(|&c| c <= s).collect();
        let need = usize::try_from(lens.bytes()).unwrap_or(usize::MAX);
        let free = gpu.alloc_room()?;
        if tokens == 0 || sets == 0 || need > free {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "the batch-wide attention buffers for groups of {sets} batches of {tokens} \
                     positions in sub-blocks of {s} take {need} B; the card budget left after \
                     the load is {free} B free"
                ),
            });
        }
        let zeroed = |i: usize| DeviceBuffer::zeroed(stream, lens.f32s[i]);
        Ok(AttnBatch {
            tokens,
            sets,
            sub: s,
            rope_dims: nd,
            hc_pre: HcPreScratch::with_groups(stream, lens.hc_k, lens.hc_groups)?,
            mixes: zeroed(0)?,
            hc: zeroed(1)?,
            normed: zeroed(2)?,
            normed_acts: counts
                .iter()
                .map(|&c| act(stream, c, d.n_embd))
                .collect::<Result<_, _>>()?,
            raw_qkv: zeroed(3)?,
            q_a: zeroed(4)?,
            kv: zeroed(5)?,
            q_a_normed: zeroed(6)?,
            q_a_acts: counts
                .iter()
                .map(|&c| act(stream, c, d.q_lora_rank))
                .collect::<Result<_, _>>()?,
            raw_q: zeroed(7)?,
            q: zeroed(8)?,
            comp_raw: any_source.then(|| zeroed(9)).transpose()?,
            comp: any_source
                .then(|| PartedBuffer::zeroed(stream, [lens.f32s[10] / 2; 2]))
                .transpose()?,
            y: zeroed(11)?,
            heads: act(stream, s * groups, d.group_k)?,
            wo_a: zeroed(12)?,
            wo_a_act: act(stream, s, groups * d.o_lora_rank)?,
            wo_a_acts: counts
                .iter()
                .filter(|&&c| c <= HC_MAX_TOKENS)
                .map(|&c| act(stream, c, groups * d.o_lora_rank))
                .collect::<Result<_, _>>()?,
            raw_out: zeroed(13)?,
            out: zeroed(14)?,
            tables: zeroed(TABLES_AT)?,
            tables_host: vec![0.0; lens.f32s[TABLES_AT]],
            whole: None,
            own: None,
            marks: Vec::new(),
            marked: 0,
            timed: false,
        })
    }

    /// The intermediate buffers the last [`AttnChain::enqueue_batch_layer`]
    /// left: HC_PRE's result and the output per token of the batch, the rest
    /// its last sub-block's (the last chunk's where a chunk writes them).
    #[must_use]
    pub fn batch_taps<'a>(&'a self, b: &'a AttnBatch) -> AttnTaps<'a> {
        let mut taps = self.taps();
        taps.hc = &b.hc;
        taps.normed = &b.normed;
        taps.q_a = &b.q_a;
        taps.q_a_normed = &b.q_a_normed;
        taps.q = &b.q;
        taps.kv = &b.kv;
        taps.y = &b.y;
        taps.wo_a = &b.wo_a;
        taps.out = &b.out;
        if let (Some(t), Some(comp)) = (taps.source.as_mut(), b.comp.as_ref()) {
            t.kv = comp.part(COMP_KV);
            t.score = comp.part(COMP_SCORE);
        }
        taps
    }

    /// Layer `layer`'s attention sub-layer over a prompt batch's chunks with
    /// its projections batch-wide (the module doc): the latent rows alone of
    /// the chunks `io.run ..` before `io.full`, and from `io.full` on the
    /// whole block. The caches it writes, and in the block the streams and
    /// the fold, are the bits the decode step ([`AttnChain::enqueue_layer`])
    /// leaves at each of those positions, fed one token at a time. Chunk `k`
    /// reads row `k` of the piece's words and `caches`' chunk `k`.
    /// Asynchronous, allocation-free.
    pub fn enqueue_batch_layer(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        layer: usize,
        b: &mut AttnBatch,
        io: BatchIo<'_>,
        caches: &mut dyn ChunkSource,
    ) -> Result<(), GpuError> {
        let AttnChain {
            layers,
            plans,
            dims,
            kernels,
            words,
            scratch,
            branch,
            top_k,
            ..
        } = self;
        let lp = layer
            .checked_sub(layers.start)
            .and_then(|i| plans.get(i))
            .ok_or_else(|| GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!("layer {layer} is not one of {layers:?}"),
            })?;
        let BatchIo {
            set,
            cuts,
            row,
            run,
            full,
            streams_in,
            fold_in,
            streams_out,
            fold_out,
            staging,
            entries,
            wide,
        } = io;
        let n = cuts.len();
        let base = cuts.first().map_or(0, |r| r.start);
        let tokens = cuts.last().map_or(0, |r| r.end - base);
        let chunked = cuts
            .iter()
            .all(|r| !r.is_empty() && r.end.div_ceil(HC_MAX_TOKENS) - r.start / HC_MAX_TOKENS == 1)
            && cuts.windows(2).all(|p| p[0].end == p[1].start);
        if run > full
            || full > n
            || row + n > words.bufs.len()
            || tokens > b.tokens
            || set >= b.sets
            || !chunked
        {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "chunks {cuts:?} from {run} (block from {full}) of batch {set} (of {}) over \
                     rows {row}.. of {} rows of words and {} batch tokens: consecutive, cut at \
                     multiples of {HC_MAX_TOKENS}",
                    b.sets,
                    words.bufs.len(),
                    b.tokens
                ),
            });
        }
        let t = LayerTensors::of(w, lp, dims, &words.layout)?;
        let cx = BatchCx {
            gpu,
            w,
            k: kernels,
            d: dims,
            words,
            lp,
            t: &t,
            layer,
            fault: gpu.layer_sink(layer)?,
            cuts,
            base,
            set,
            row,
            top_k: *top_k,
        };
        let stream = gpu.stream();
        let (d, s4) = (cx.d, HC_STREAMS * cx.d.n_embd);
        let mut ent = Entries(entries);
        let t_full = cx.token(full);
        let nb = tokens - t_full;
        collect_streams(&cx, streams_in, tokens)?;
        // Step 1: only HC_POST reads what HC_PRE writes.
        let fork = if full < n {
            // The fork: an event record and the branch's wait on it.
            let fork = ent.of(2, branch.fork())?;
            let x = span(WHAT_BATCH, streams_in, t_full * s4, nb * s4)?;
            let mut mixes = span_mut(WHAT_BATCH, &mut b.mixes, t_full * HC_MIX, nb * HC_MIX)?;
            let mut hc = span_mut(WHAT_BATCH, &mut b.hc, t_full * HC_MIX, nb * HC_MIX)?;
            ent.one(cx.k.hc.enqueue_pre_fn_groups(
                fork.stream(),
                &HcFnArgs {
                    params: &t.hc,
                    x: &x,
                    tokens: nb,
                    rms_eps: d.eps,
                    fault: cx.fault,
                },
                cuts[full].len(),
                &mut b.hc_pre,
                &mut mixes,
                &mut hc,
            ))?;
            Some(fork)
        } else {
            None
        };
        for sb in SubBlocks::new(cuts, run, full, false) {
            b.mark(stream, &mut ent)?;
            sub_pre(&cx, b, &sb, fold_in, false, &mut ent)?;
            b.mark(stream, &mut ent)?;
            for k in sb.clone() {
                let o = cx.token(k) - cx.token(sb.start);
                let c = caches.caches()?;
                chunk_rows(&cx, scratch, b, None, k, o, c, None, &mut ent)?;
            }
        }
        // A sub-block's attention is one launch where nothing in it reads
        // what a chunk before it wrote.
        let whole = b.whole.is_some() && lp.one_launch;
        // The importance collector reads the sub-block launches' inputs.
        let wide = wide
            .filter(|_| full < n && bloomery_gpu::imatrix::collector().is_none())
            .zip(WideWeights::of(&t, d).ok());
        // The chunks the sub-block launches below still have to run.
        let rest = if let Some((p, ww)) = wide {
            b.mark(stream, &mut ent)?;
            wide::pre(&cx, b, p, &ww, fold_in, (t_full, tokens), &mut ent)?;
            b.mark(stream, &mut ent)?;
            for sb in SubBlocks::new(cuts, full, n, whole) {
                if whole {
                    let io = Some((&mut *p, t_full));
                    block_rows(&cx, b, io, &sb, caches.caches()?, staging, &mut ent)?;
                    continue;
                }
                b.mark(stream, &mut ent)?;
                wide::side(&cx, b, p, &ww, &sb, t_full, &mut ent)?;
                b.mark(stream, &mut ent)?;
                for k in sb.clone() {
                    let o = cx.token(k) - cx.token(sb.start);
                    let io = Some((&mut *p, cx.token(k) - t_full));
                    let c = caches.caches()?;
                    chunk_rows(&cx, scratch, b, io, k, o, c, Some(&mut *staging), &mut ent)?;
                }
            }
            b.mark(stream, &mut ent)?;
            wide::post(&cx, b, p, &ww, (t_full, tokens), &mut ent)?;
            b.mark(stream, &mut ent)?;
            n
        } else {
            full
        };
        for sb in SubBlocks::new(cuts, rest, n, whole) {
            b.mark(stream, &mut ent)?;
            sub_pre(&cx, b, &sb, fold_in, true, &mut ent)?;
            b.mark(stream, &mut ent)?;
            if whole {
                block_rows(&cx, b, None, &sb, caches.caches()?, staging, &mut ent)?;
            } else {
                for k in sb.clone() {
                    let o = cx.token(k) - cx.token(sb.start);
                    let c = caches.caches()?;
                    chunk_rows(
                        &cx,
                        scratch,
                        b,
                        None,
                        k,
                        o,
                        c,
                        Some(&mut *staging),
                        &mut ent,
                    )?;
                }
            }
            b.mark(stream, &mut ent)?;
            sub_post(&cx, b, &sb, &mut ent)?;
            b.mark(stream, &mut ent)?;
        }
        if let Some(fork) = fork {
            // The join: the branch's event record and the stream's wait on it.
            ent.of(2, fork.join())?;
            let x = span(WHAT_BATCH, &b.out, t_full * d.n_embd, nb * d.n_embd)?;
            let res = span(WHAT_BATCH, streams_in, t_full * s4, nb * s4)?;
            let hc = span(WHAT_BATCH, &b.hc, t_full * HC_MIX, nb * HC_MIX)?;
            let mut so = span_mut(WHAT_BATCH, streams_out, t_full * s4, nb * s4)?;
            let mut fo = span_mut(WHAT_BATCH, fold_out, t_full * d.n_embd, nb * d.n_embd)?;
            ent.one(cx.k.hc.enqueue_post(
                stream,
                &HcPostArgs {
                    x: &x,
                    res: &res,
                    hc: &hc,
                    n_embd: d.n_embd,
                    tokens: nb,
                },
                &mut so,
                &mut fo,
            ))?;
        }
        Ok(())
    }
}

/// One projection of `rows` rows (its K `k`) over a sub-block's input — its
/// f32 rows `x`, a token a row — into the joined rows' grouped layout at
/// [`RowsPart`] `part` of `y`: a chunk a launch, the step's own m-column
/// gemv (`DenseKernels::enqueue_m`) over the chunk's `m` columns of `x` and
/// its q8_1 form — quantized here from those f32 rows, the bytes the fused
/// norm left in them, when the weight reads one — writing the chunk's block
/// `y[total·o + r·m + c]`, exactly the rows the joined launch's column
/// group holds.
#[allow(
    clippy::too_many_arguments,
    reason = "the launch context, the weight, its input and forms, the sub-block and its output (rust-quality R8)"
)]
fn project_chunked(
    cx: &BatchCx<'_>,
    d: Dense<'_>,
    k: usize,
    x: &DeviceBuffer<f32>,
    acts: &mut [Q8Act],
    sb: &Range<usize>,
    part: RowsPart,
    y: &mut DeviceBuffer<f32>,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let RowsPart {
        total_rows,
        r0,
        rows,
    } = part;
    for c in sb.clone() {
        let (o, m) = (cx.token(c) - cx.token(sb.start), cx.cuts[c].len());
        let xc = span(WHAT_BATCH, x, o * k, m * k)?;
        let mut act = None;
        if d.reads_q8_1() {
            let at = count_at(m, acts.len())?;
            let a = &mut acts[at];
            ent.one(cx.gpu.enqueue_quantize_q8_1_cols(&xc, a, m, cx.layer))?;
            act = Some(&*a);
        }
        let mut yc = span_mut(WHAT_BATCH, y, total_rows * o + r0 * m, rows * m)?;
        ent.one(cx.k.dense.enqueue_m(cx.gpu, d, &xc, act, m, &mut yc))?;
    }
    Ok(())
}

/// The importance collector's hooks over a sub-block's projections of the attention norm's `n`
/// f32 rows (`bloomery_gpu::imatrix`): the file's own tensors, whatever the launches joined —
/// q_a, the latent projection, the indexer's weights and the compressor's pair. Nothing when no
/// collector is attached.
fn collect_normed(cx: &BatchCx<'_>, normed: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
    let Some(c) = bloomery_gpu::imatrix::collector() else {
        return Ok(());
    };
    let (names, dims) = (&cx.lp.names, (n, cx.d.n_embd));
    c.feed_dense(cx.gpu, &names.q_a, normed, dims)?;
    c.feed_dense(cx.gpu, &names.kv, normed, dims)?;
    if let Some(ip) = &cx.lp.indexer {
        c.feed_dense(cx.gpu, &ip.proj, normed, dims)?;
    }
    if let Some(st) = &cx.lp.source {
        c.feed_dense(cx.gpu, &st.kv, normed, dims)?;
        if let Some(gate) = &st.gate {
            c.feed_dense(cx.gpu, gate, normed, dims)?;
        }
    }
    Ok(())
}

/// [`collect_normed`] for HC_PRE's mixes over the layer's input streams: every token's `4 * n_embd`
/// row, whichever launch ran its HC_PRE.
fn collect_streams(
    cx: &BatchCx<'_>,
    streams_in: &DeviceBuffer<f32>,
    tokens: usize,
) -> Result<(), GpuError> {
    bloomery_gpu::hc::feed_hc_fn(
        cx.gpu,
        &cx.lp.names.hc_fn,
        streams_in,
        (tokens, cx.d.n_embd, cx.d.eps),
    )
}

/// [`collect_normed`] for the query projections over q_a's norm: q_b and the indexer's query.
fn collect_query(
    cx: &BatchCx<'_>,
    q_a_normed: &DeviceBuffer<f32>,
    n: usize,
) -> Result<(), GpuError> {
    let Some(c) = bloomery_gpu::imatrix::collector() else {
        return Ok(());
    };
    let dims = (n, cx.d.q_lora_rank);
    c.feed_dense(cx.gpu, &cx.lp.names.q_b, q_a_normed, dims)?;
    if let Some(ip) = &cx.lp.indexer {
        c.feed_dense(cx.gpu, &ip.q_b, q_a_normed, dims)?;
    }
    Ok(())
}

/// [`collect_normed`] for wo_a over the attention output `y`: a row a token, the heads' values.
fn collect_out_a(cx: &BatchCx<'_>, y: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
    let Some(c) = bloomery_gpu::imatrix::collector() else {
        return Ok(());
    };
    let d = cx.d;
    c.feed_dense(cx.gpu, &cx.lp.names.out_a, y, (n, d.n_head * d.head_dim))
}

/// [`collect_normed`] for wo_b over wo_a's rows: a row a token, the groups' low-rank rows.
fn collect_out_b(cx: &BatchCx<'_>, wo_a: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
    let Some(c) = bloomery_gpu::imatrix::collector() else {
        return Ok(());
    };
    let d = cx.d;
    let groups = d.n_head * d.head_dim / d.group_k;
    c.feed_dense(
        cx.gpu,
        &cx.lp.names.out_b,
        wo_a,
        (n, groups * d.o_lora_rank),
    )
}

/// Sub-block `sb`'s launches before its chunks (module doc, step 2): the
/// attention norm of `fold_in` — with the q8_1 form the step's launches of
/// the layer read — the compressor's projections, the joined projection with
/// the latent part token-major, and in the block (`query`) q_a token-major,
/// its norm, the query projection and the tail rope. A projection the file
/// did not join runs [`project_chunked`].
fn sub_pre(
    cx: &BatchCx<'_>,
    b: &mut AttnBatch,
    sb: &Range<usize>,
    fold_in: &DeviceBuffer<f32>,
    query: bool,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t, gpu, stream) = (cx.d, cx.t, cx.gpu, cx.gpu.stream());
    let (ts, te) = (cx.token(sb.start), cx.token(sb.end));
    let n = te - ts;
    let groups = cx.groups(sb)?;
    let at = count_at(n, b.normed_acts.len().min(b.q_a_acts.len()))?;
    let x = span(WHAT_BATCH, fold_in, ts * d.n_embd, n * d.n_embd)?;
    // The norm's launches are the step's for the layer: the fused norm with
    // its q8_1 form where one of its projections reads one, the plain norm
    // else (the two write the same f32 rows).
    if t.source.is_some() || t.qkv.reads_q8_1() {
        ent.one(cx.k.fused.enqueue_norm_quant(
            stream,
            &x,
            t.norm,
            d.eps,
            &mut b.normed_acts[at],
            &mut b.normed,
            cx.fault,
        ))?;
    } else {
        ent.one(gpu.elem().enqueue_rms_norm(
            stream,
            &x,
            t.norm,
            d.eps,
            d.n_embd,
            n,
            &mut b.normed,
        ))?;
    }
    collect_normed(cx, &b.normed, n)?;
    if let Some(st) = &t.source {
        let bufs = CompBufs {
            raw: &mut b.comp_raw,
            comp: &mut b.comp,
            acts: &mut b.normed_acts,
            sub: b.sub,
        };
        comp_rows(cx, st, &b.normed, bufs, sb, (groups, at), ent)?;
    }
    match &t.qkv {
        Qkv::Joint(w) => {
            ent.one(gpu.enqueue_gemv_q3k_groups(w, &b.normed_acts[at], groups, &mut b.raw_qkv))?;
        }
        Qkv::Parts { q_a, kv } => {
            let total_rows = t.qkv_rows;
            project_chunked(
                cx,
                *q_a,
                d.n_embd,
                &b.normed,
                &mut b.normed_acts,
                sb,
                RowsPart {
                    total_rows,
                    r0: 0,
                    rows: d.q_lora_rank,
                },
                &mut b.raw_qkv,
                ent,
            )?;
            project_chunked(
                cx,
                *kv,
                d.n_embd,
                &b.normed,
                &mut b.normed_acts,
                sb,
                RowsPart {
                    total_rows,
                    r0: d.q_lora_rank,
                    rows: d.head_dim,
                },
                &mut b.raw_qkv,
                ent,
            )?;
            if let Some(w) = &t.index_w {
                project_chunked(
                    cx,
                    *w,
                    d.n_embd,
                    &b.normed,
                    &mut b.normed_acts,
                    sb,
                    RowsPart {
                        total_rows,
                        r0: d.q_lora_rank + d.head_dim,
                        rows: indexer::HEADS,
                    },
                    &mut b.raw_qkv,
                    ent,
                )?;
            }
        }
    }
    let total_rows = cx.qkv_rows();
    let latent = RowsPart {
        total_rows,
        r0: d.q_lora_rank,
        rows: d.head_dim,
    };
    ent.one(
        cx.k.dense
            .enqueue_groups_to_tokens(stream, &b.raw_qkv, latent, groups, &mut b.kv),
    )?;
    if !query {
        return Ok(());
    }
    let q_a = RowsPart {
        total_rows,
        r0: 0,
        rows: d.q_lora_rank,
    };
    ent.one(
        cx.k.dense
            .enqueue_groups_to_tokens(stream, &b.raw_qkv, q_a, groups, &mut b.q_a),
    )?;
    if t.query.reads_q8_1() {
        ent.one(cx.k.fused.enqueue_norm_quant(
            stream,
            &b.q_a,
            t.q_a_norm,
            d.eps,
            &mut b.q_a_acts[at],
            &mut b.q_a_normed,
            cx.fault,
        ))?;
    } else {
        ent.one(gpu.elem().enqueue_rms_norm(
            stream,
            &b.q_a,
            t.q_a_norm,
            d.eps,
            d.q_lora_rank,
            n,
            &mut b.q_a_normed,
        ))?;
    }
    collect_query(cx, &b.q_a_normed, n)?;
    match &t.query {
        Query::Joint(w) => {
            ent.one(gpu.enqueue_gemv_q3k_groups(w, &b.q_a_acts[at], groups, &mut b.raw_q))?;
        }
        // A Q3_K q_b with no indexer query fills every row of `raw_q`: the
        // joined path's one column-group launch, not a launch a chunk.
        Query::Parts {
            q_b: Dense::Q3K(q_b),
            index_q: None,
        } => {
            ent.one(gpu.enqueue_gemv_q3k_groups(q_b, &b.q_a_acts[at], groups, &mut b.raw_q))?;
        }
        Query::Parts { q_b, index_q } => {
            let total_rows = t.q_rows;
            let q_rows = d.n_head * d.head_dim;
            project_chunked(
                cx,
                *q_b,
                d.q_lora_rank,
                &b.q_a_normed,
                &mut b.q_a_acts,
                sb,
                RowsPart {
                    total_rows,
                    r0: 0,
                    rows: q_rows,
                },
                &mut b.raw_q,
                ent,
            )?;
            if let Some(iq) = index_q {
                project_chunked(
                    cx,
                    *iq,
                    d.q_lora_rank,
                    &b.q_a_normed,
                    &mut b.q_a_acts,
                    sb,
                    RowsPart {
                        total_rows,
                        r0: q_rows,
                        rows: indexer::HEADS * indexer::HEAD_DIM,
                    },
                    &mut b.raw_q,
                    ent,
                )?;
            }
        }
    }
    let heads_part = RowsPart {
        total_rows: cx.q_rows(),
        r0: 0,
        rows: d.n_head * d.head_dim,
    };
    ent.one(
        cx.k.dense
            .enqueue_groups_to_tokens(stream, &b.raw_q, heads_part, groups, &mut b.q),
    )?;
    let table = batch_table(
        &b.tables,
        b.table_dims(),
        cx.set,
        cx.lp.tables.0,
        ts..ts + n,
    )?;
    ent.one(
        cx.k.rope
            .enqueue_rope_tail(stream, &mut b.q, &table, heads(d, n)),
    )?;
    Ok(())
}

/// Where a compressor's projections of a sub-block go ([`AttnBatch`]'s fields
/// of the names), with the q8_1 forms of the normed input per count and the
/// tokens a sub-block's buffers hold.
struct CompBufs<'a> {
    raw: &'a mut Option<DeviceBuffer<f32>>,
    comp: &'a mut Option<PartedBuffer<f32, 2>>,
    acts: &'a mut [Q8Act],
    sub: usize,
}

/// The projections of `st`'s compressor over sub-block `sb`'s normed rows
/// `normed`, whose q8_1 form `b.acts[at]` holds, token-major into `b.comp`.
fn comp_rows(
    cx: &BatchCx<'_>,
    st: &SourceTensors<'_>,
    normed: &DeviceBuffer<f32>,
    b: CompBufs<'_>,
    sb: &Range<usize>,
    (groups, at): (ColGroups, usize),
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, gpu) = (cx.d, cx.gpu);
    let n = cx.token(sb.end) - cx.token(sb.start);
    let missing = GpuError::State {
        what: WHAT_BATCH,
        missing: "the compressor's batch buffers",
    };
    let (Some(raw), Some(comp)) = (b.raw.as_mut(), b.comp.as_mut()) else {
        return Err(missing);
    };
    let width = compress::WIDTH;
    // The gate's rows of a split pair go after a sub-block's kv rows.
    let gate_at = b.sub * width;
    let split_parts = &[(COMP_KV, 0, width, 0), (COMP_SCORE, gate_at, width, 0)];
    let parts: &[(usize, usize, usize, usize)] = match &st.proj {
        SourceProj::Joint(j) => {
            ent.one(gpu.enqueue_gemv_q3k_groups(j, &b.acts[at], groups, raw))?;
            &[
                (COMP_KV, 0, 2 * width, 0),
                (COMP_SCORE, 0, 2 * width, width),
            ]
        }
        SourceProj::Split { kv, gate } => {
            project_chunked(
                cx,
                *kv,
                d.n_embd,
                normed,
                b.acts,
                sb,
                RowsPart {
                    total_rows: width,
                    r0: 0,
                    rows: width,
                },
                raw,
                ent,
            )?;
            let mut gate_rows = span_mut(WHAT_BATCH, raw, gate_at, b.sub * width)?;
            project_chunked(
                cx,
                *gate,
                d.n_embd,
                normed,
                b.acts,
                sb,
                RowsPart {
                    total_rows: width,
                    r0: 0,
                    rows: width,
                },
                &mut gate_rows,
                ent,
            )?;
            split_parts
        }
        // A Q3_K kv is the joined path's one column-group launch over the
        // sub-block's q8_1 form, not a launch a chunk.
        SourceProj::Kv(Dense::Q3K(kv)) => {
            ent.one(gpu.enqueue_gemv_q3k_groups(kv, &b.acts[at], groups, raw))?;
            &[(COMP_KV, 0, width, 0)]
        }
        SourceProj::Kv(kv) => {
            project_chunked(
                cx,
                *kv,
                d.n_embd,
                normed,
                b.acts,
                sb,
                RowsPart {
                    total_rows: width,
                    r0: 0,
                    rows: width,
                },
                raw,
                ent,
            )?;
            &[(COMP_KV, 0, width, 0)]
        }
    };
    for &(part, off, total_rows, r0) in parts {
        let src = span(WHAT_BATCH, raw, off, total_rows * n)?;
        ent.one(cx.k.dense.enqueue_groups_to_tokens(
            gpu.stream(),
            &src,
            RowsPart {
                total_rows,
                r0,
                rows: width,
            },
            groups,
            comp.part_mut(part),
        ))?;
    }
    Ok(())
}

/// How [`AttnBatch::tables`] is laid out: per batch of a group, per table,
/// `tokens` positions of `nd` values each.
#[derive(Clone, Copy)]
struct TableDims {
    tokens: usize,
    nd: usize,
}

/// The batch tokens `rows` of table `table` of the group's batch `set` in
/// `tables`, laid out as `dims` says.
fn batch_table(
    tables: &DeviceBuffer<f32>,
    dims: TableDims,
    set: usize,
    table: Table,
    rows: Range<usize>,
) -> Result<Window<'_, f32>, GpuError> {
    let TableDims { tokens, nd } = dims;
    let t = set * Table::ALL.len() + table_index(table);
    Window::<f32>::of(
        tables,
        (t * tokens + rows.start) * nd * size_of::<f32>(),
        rows.len() * nd,
    )
}

/// Sub-block `sb`'s stages in position order (module doc, step 3) on a layer
/// that owns no compressor and runs no indexer, its tokens at once: the latent
/// rows into the staging, the staged attention of every query into the
/// sub-block's output and the commit to the ring. A token's row of each launch
/// is its own chunk's bit for bit: the append is token-local, and the staged
/// attention's and the commit's contracts hold at any batch length
/// ([`crate::attn`]). The latent rows, the queries and the output are the
/// sub-block's own buffers of `b`, or with `wide` the batch-wide ones, whose
/// first token is the batch's token beside it.
fn block_rows(
    cx: &BatchCx<'_>,
    b: &mut AttnBatch,
    wide: Option<(&mut WideProj, usize)>,
    sb: &Range<usize>,
    caches: ChunkCaches<'_>,
    staging: &mut DeviceTensor<u16>,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t, lp, stream) = (cx.d, cx.t, cx.lp, cx.gpu.stream());
    let (ts, te) = (cx.token(sb.start), cx.token(sb.end));
    let n = te - ts;
    let ChunkCaches {
        ring,
        shadow,
        compressed,
        selection,
    } = caches;
    let (rows, class) = match (&compressed, lp.stream) {
        (Compressed::Read(rows), Some(st)) => (Some(*rows), 1 + st),
        (Compressed::None, None) => (None, 0),
        _ => {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "layer {} attends stream {:?} and owns no compressor; the caller passed \
                     other rows",
                    cx.layer, lp.stream
                ),
            });
        }
    };
    let list = match (selection, lp.stream) {
        (Selection::Read(list), Some(_)) => {
            Some(span(WHAT_BATCH, list, ts * cx.top_k, n * cx.top_k)?)
        }
        (Selection::None, None) => None,
        _ => {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "layer {} attends stream {:?} and runs no indexer; the caller passed another \
                     selection",
                    cx.layer, lp.stream
                ),
            });
        }
    };
    let word = size_of::<u32>();
    let table = batch_table(&b.tables, b.table_dims(), cx.set, lp.tables.0, ts..te)?;
    let whole = b.whole.as_mut().ok_or(GpuError::State {
        what: WHAT_BATCH,
        missing: "the buffers of a sub-block's one attention launch (a bulk load's)",
    })?;
    let vis_at = whole.vis_at(cx.set, class) + 2 * ts;
    let pos = Window::<u32>::of(&whole.pos, (cx.set * whole.tokens + ts) * word, n)?;
    let vis = Window::<u32>::of(&whole.vis, vis_at * word, 2 * n)?;
    let (kv, q, y, o) = match wide {
        None => (&b.kv, &b.q, &mut b.y, 0),
        Some((p, t0)) => {
            let r = p.held()?;
            (&r.kv, &r.q, &mut r.y, ts - t0)
        }
    };
    let (latent, q_w) = (d.head_dim, d.n_head * d.head_dim);
    let kv = span(WHAT_BATCH, kv, o * latent, n * latent)?;
    let q = span(WHAT_BATCH, q, o * q_w, n * q_w)?;
    let mut y = span_mut(WHAT_BATCH, y, o * q_w, n * q_w)?;
    ent.one(cx.k.rope.enqueue_kv_norm_rope_append(
        stream,
        KvAppendArgs {
            kv: &kv,
            gain: t.kv_norm,
            cs: &table,
            pos: &pos,
            eps: d.eps,
            n_dims: d.rope_dims,
            m: n,
            out: &mut whole.kv_row,
            cache: &mut *staging,
            shadow,
            fault: cx.fault,
        },
    ))?;
    let stage = StageIo {
        rows: staging,
        first: cx.cuts[sb.start].start,
    };
    let staged = staging_view(&stage, n)?;
    let args = AttnArgs {
        q: &q,
        window: ring,
        compressed: rows,
        selected: list.as_deref().map(|rows| SelectedRows {
            rows,
            stride: cx.top_k,
        }),
        vis: &vis,
        sinks: t.sinks,
        scale: d.scale,
        tokens: n,
        heads: d.n_head,
        part_v: &mut whole.part_v,
        part_ms: &mut whole.part_ms,
        y: &mut y,
        fault: cx.fault,
    };
    // The staged attention's segment pass and merge, then the commit.
    let attended = ent.of(
        2,
        cx.k.attn.enqueue_staged_fmt(
            stream,
            args,
            Staged {
                rows: &staged,
                base: &pos,
            },
            d.comp_kv,
        ),
    );
    let committed = attended.and_then(|()| {
        ent.one(cx.k.attn.enqueue_commit(
            stream,
            CommitArgs {
                staged: Staged {
                    rows: &staged,
                    base: &pos,
                },
                tokens: n,
                ring: &mut *ring,
            },
        ))
    });
    DeviceTensor::release(staged);
    committed
}

/// Chunk `k`'s launches in position order (module doc, step 3), its tokens
/// from token `o` of its sub-block's buffers: the compressor's rows and key
/// from its projections, the latent row — into `staging` in the block, into
/// the ring before it — and, in the block, the indexer, the staged
/// attention of the chunk's queries into the sub-block's output, and its
/// commit to the ring.
///
/// With `wide`, a bulk pass's projections and the chunk's first token in them,
/// the latent rows and the queries are read there and the output goes there,
/// and the indexer's rows are the ones [`wide::side`] left alone in the
/// grouped layout.
#[allow(
    clippy::too_many_arguments,
    reason = "the chunk's context, buffers, place, caches and staging (rust-quality R8)"
)]
fn chunk_rows(
    cx: &BatchCx<'_>,
    s: &mut Scratch,
    b: &mut AttnBatch,
    wide: Option<(&mut WideProj, usize)>,
    k: usize,
    o: usize,
    caches: ChunkCaches<'_>,
    staging: Option<&mut DeviceTensor<u16>>,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t, lp, stream) = (cx.d, cx.t, cx.lp, cx.gpu.stream());
    let ccx = cx.chunk(k)?;
    let m = ccx.m;
    let ChunkCaches {
        ring,
        shadow,
        mut compressed,
        selection,
    } = caches;
    match (&lp.source, &t.source, &mut compressed) {
        (Some(sp), Some(st), Compressed::Source(io)) => {
            let width = compress::WIDTH;
            let comp = b.comp.as_ref().ok_or(GpuError::State {
                what: WHAT_BATCH,
                missing: "the compressor's batch buffers",
            })?;
            let src = s.source.as_mut().ok_or(GpuError::State {
                what: WHAT_BATCH,
                missing: "the compressor's scratch",
            })?;
            // The pooling launchers bound their reads by the stream
            // geometry's tokens, not the chunk's: the step words name the
            // chunk's rows alone, and the view runs to the geometry's extent.
            let gt = ccx.words.layout.streams[sp.stream].geom.tokens;
            let kv =
                Window::<f32>::of(comp.part(COMP_KV), o * width * size_of::<f32>(), gt * width)?;
            let score = Window::<f32>::of(
                comp.part(COMP_SCORE),
                o * width * size_of::<f32>(),
                gt * width,
            )?;
            let raw_key = s.raw.as_mut().and_then(|r| r.key.as_mut());
            // The pooled rows, one launch; with index keys their quantize,
            // gemv and key, and past one token the gemv's copy token-major.
            let keys = match st.keys {
                Some(_) => 3 + u64::from(raw_key.is_some() && src.act_pre.m() > 1),
                None => 0,
            };
            ent.of(
                1 + keys,
                source_rows(
                    &ccx,
                    sp,
                    st,
                    SourceRows {
                        kv: &kv,
                        score: &score,
                        pre: &mut src.pre,
                        act_pre: &mut src.act_pre,
                        key: &mut src.key,
                        raw_key,
                    },
                    io,
                ),
            )?;
        }
        (None, None, Compressed::None | Compressed::Read(_)) => {}
        (sp, _, passed) => {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "layer {} owns a compressor: {}; chunk {k}'s caches passed {}",
                    cx.layer,
                    sp.is_some(),
                    match passed {
                        Compressed::None => "no compressed rows",
                        Compressed::Read(_) => "rows to read",
                        Compressed::Source(_) => "a compressor's buffers",
                    }
                ),
            });
        }
    }
    // The indexer's rows in the grouped layout: the rows a token has there and
    // the first of them that is the indexer's.
    let (index_w_at, index_q_at) = match &wide {
        None => (
            (cx.qkv_rows(), d.q_lora_rank + d.head_dim),
            (cx.q_rows(), d.n_head * d.head_dim),
        ),
        Some(_) => ((indexer::HEADS, 0), (indexer::HEADS * indexer::HEAD_DIM, 0)),
    };
    let (kv, q_all, y_all, at) = match wide {
        None => (&b.kv, &b.q, &mut b.y, o),
        Some((p, at)) => {
            let r = p.held()?;
            (&r.kv, &r.q, &mut r.y, at)
        }
    };
    let kv = Window::<f32>::of(kv, at * d.head_dim * size_of::<f32>(), m * d.head_dim)?;
    let pos = ccx.words.view::<u32>(ccx.words.layout.pos, m)?;
    let table = ccx.words.view::<f32>(lp.forward, m * d.rope_dims)?;
    let Some(staging) = staging else {
        ent.one(cx.k.rope.enqueue_kv_norm_rope_append(
            stream,
            KvAppendArgs {
                kv: &kv,
                gain: t.kv_norm,
                cs: &table,
                pos: &pos,
                eps: d.eps,
                n_dims: d.rope_dims,
                m,
                out: &mut s.kv_row,
                cache: ring,
                shadow,
                fault: cx.fault,
            },
        ))?;
        return Ok(());
    };
    ent.one(cx.k.rope.enqueue_kv_norm_rope_append(
        stream,
        KvAppendArgs {
            kv: &kv,
            gain: t.kv_norm,
            cs: &table,
            pos: &pos,
            eps: d.eps,
            n_dims: d.rope_dims,
            m,
            out: &mut s.kv_row,
            cache: &mut *staging,
            shadow,
            fault: cx.fault,
        },
    ))?;
    let (rows, vis_at) = match (&compressed, lp.stream) {
        (Compressed::Read(rows), Some(st)) => (Some(*rows), ccx.words.layout.streams[st].vis),
        (Compressed::Source(io), Some(st)) => (Some(&*io.rows), ccx.words.layout.streams[st].vis),
        _ => (None, ccx.words.layout.window_vis),
    };
    // The chunk's entries of the batch's list.
    let (list_at, list_len) = (cx.token(k) * cx.top_k, m * cx.top_k);
    let list = match (&lp.indexer, selection, lp.stream) {
        (None, Selection::None, None) => None,
        (None, Selection::Read(list), Some(_)) => Some(span(WHAT_BATCH, list, list_at, list_len)?),
        (Some(ip), Selection::Run { keys, list }, Some(st)) => {
            let keys = match (ip.owns_keys, keys, &compressed) {
                (true, None, Compressed::Source(io)) => io.keys.as_deref(),
                (false, Some(keys), _) => Some(keys),
                _ => None,
            }
            .ok_or_else(|| GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "layer {} runs the indexer and owns its keys: {}; the caller passed them \
                     elsewhere",
                    cx.layer, ip.owns_keys
                ),
            })?;
            let kernels = cx.k.index.as_ref().ok_or(GpuError::State {
                what: WHAT_BATCH,
                missing: "the indexer's kernels",
            })?;
            let sel = s.select.as_mut().ok_or(GpuError::State {
                what: WHAT_BATCH,
                missing: "the indexer's scratch",
            })?;
            // The chunk is a column group of the sub-block's projections:
            // its block sits at `rows · o`, row-major over its m tokens.
            let ((w_total, w_at), (q_total, q_at)) = (index_w_at, index_q_at);
            let q_in = Window::<f32>::of(
                &b.raw_q,
                (q_total * o + q_at * m) * size_of::<f32>(),
                indexer::HEADS * indexer::HEAD_DIM * m,
            )?;
            let w_in = Window::<f32>::of(
                &b.raw_qkv,
                (w_total * o + w_at * m) * size_of::<f32>(),
                indexer::HEADS * m,
            )?;
            let mut own = span_mut(WHAT_BATCH, list, list_at, list_len)?;
            // The indexer's score and top-k passes, with the candidate
            // mask's two launches around them on a layer that carries a role.
            ent.of(
                2 + 2 * u64::from(lp.cand.is_some()),
                enqueue_select(
                    &ccx,
                    lp,
                    kernels,
                    sel,
                    &q_in,
                    &w_in,
                    IndexerIo {
                        stream: st,
                        keys,
                        list: &mut own,
                        top_k: cx.top_k,
                    },
                ),
            )?;
            drop(own);
            Some(span(WHAT_BATCH, list, list_at, list_len)?)
        }
        (ip, sel, st) => {
            return Err(GpuError::Shape {
                what: WHAT_BATCH,
                detail: format!(
                    "layer {} attends stream {st:?} and runs the indexer: {}; the caller passed {}",
                    cx.layer,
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
    let q_w = d.n_head * d.head_dim;
    let q = Window::<f32>::of(q_all, at * q_w * size_of::<f32>(), m * q_w)?;
    let mut y = span_mut(WHAT_BATCH, y_all, at * q_w, m * q_w)?;
    let vis = ccx.words.view::<u32>(vis_at, 2 * m)?;
    let args = AttnArgs {
        q: &q,
        window: ring,
        compressed: rows,
        selected: list.as_deref().map(|rows| SelectedRows {
            rows,
            stride: cx.top_k,
        }),
        vis: &vis,
        sinks: t.sinks,
        scale: d.scale,
        tokens: m,
        heads: d.n_head,
        part_v: &mut s.part_v,
        part_ms: &mut s.part_ms,
        y: &mut y,
        fault: cx.fault,
    };
    let base = ccx.words.view::<u32>(ccx.words.layout.pos, 1)?;
    let stage = StageIo {
        rows: staging,
        first: cx.cuts[k].start,
    };
    let staged = staging_view(&stage, m)?;
    // The staged attention's segment pass and merge, then the commit.
    let attended = ent.of(
        2,
        cx.k.attn.enqueue_staged_fmt(
            stream,
            args,
            Staged {
                rows: &staged,
                base: &base,
            },
            d.comp_kv,
        ),
    );
    let committed = attended.and_then(|()| {
        ent.one(cx.k.attn.enqueue_commit(
            stream,
            CommitArgs {
                staged: Staged {
                    rows: &staged,
                    base: &base,
                },
                tokens: m,
                ring: &mut *ring,
            },
        ))
    });
    DeviceTensor::release(staged);
    committed
}

/// Sub-block `sb`'s launches after its chunks (module doc, step 4): the
/// inverse rope of the attention output, wo_a's block diagonal in the
/// format the step launches it (the joined Q3_K over the sub-block's
/// chunks, the Q8_0 per-head gemv a chunk, Q5_K and MXFP8 a token), wo_b —
/// the joined Q3_K over the sub-block, [`project_chunked`] else — and wo_b's
/// copy token-major into the layer's output at the sub-block's tokens.
fn sub_post(
    cx: &BatchCx<'_>,
    b: &mut AttnBatch,
    sb: &Range<usize>,
    ent: &mut Entries<'_>,
) -> Result<(), GpuError> {
    let (d, t, gpu, stream) = (cx.d, cx.t, cx.gpu, cx.gpu.stream());
    let (ts, te) = (cx.token(sb.start), cx.token(sb.end));
    let n = te - ts;
    let tokens = cx.groups(sb)?;
    let table = batch_table(
        &b.tables,
        b.table_dims(),
        cx.set,
        cx.lp.tables.1,
        ts..ts + n,
    )?;
    ent.one(
        cx.k.rope
            .enqueue_rope_tail(stream, &mut b.y, &table, heads(d, n)),
    )?;
    drop(table);
    let groups = d.n_head * d.head_dim / d.group_k;
    let q_w = d.n_head * d.head_dim;
    let span_rows = groups * d.o_lora_rank;
    collect_out_a(cx, &b.y, n)?;
    match t.out_a {
        Dense::Q8_0 { qs, d: qd } => {
            // A chunk a launch: the step's m-column per-head gemv over the
            // chunk's tokens' rows of the attention output.
            for c in sb.clone() {
                let (o, m) = (cx.token(c) - cx.token(sb.start), cx.cuts[c].len());
                let x = span(WHAT_BATCH, &b.y, o * q_w, m * q_w)?;
                let mut y = span_mut(WHAT_BATCH, &mut b.wo_a, o * span_rows, m * span_rows)?;
                ent.one(gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
                    stream,
                    Q8_0GemvHeadsMcolArgs {
                        qs,
                        d: qd,
                        x: &x,
                        rows_per_head: d.o_lora_rank,
                        x_head_stride: d.group_k,
                        y_head_stride: d.o_lora_rank,
                        y_off: 0,
                        m,
                        x_col_stride: q_w,
                        y_col_stride: span_rows,
                        y: &mut y,
                    },
                ))?;
            }
        }
        Dense::Q3K(wa) => {
            ent.one(gpu.enqueue_quantize_q8_1_cols(&b.y, &mut b.heads, n * groups, cx.layer))?;
            ent.one(cx.k.dense.enqueue_q3k_heads_groups(
                stream,
                Q3kHeadsGroupsArgs {
                    w: wa,
                    act: &b.heads,
                    groups,
                    rows_per_head: d.o_lora_rank,
                    tokens,
                    y: &mut b.wo_a,
                },
            ))?;
        }
        Dense::Q5K(wa) => {
            ent.one(cx.k.dense.enqueue_q5k_heads_groups(
                stream,
                Q5kHeadsGroupsArgs {
                    w: wa,
                    x: &b.y,
                    rows_per_head: d.o_lora_rank,
                    x_head_stride: d.group_k,
                    x_col_stride: q_w,
                    tokens,
                    y: &mut b.wo_a,
                },
            ))?;
        }
        Dense::Mxfp8(wa) => {
            // A token a launch, as the step's.
            for c in sb.clone() {
                let (o, m) = (cx.token(c) - cx.token(sb.start), cx.cuts[c].len());
                for t_i in 0..m {
                    let x = span(WHAT_BATCH, &b.y, (o + t_i) * q_w, q_w)?;
                    let mut y =
                        span_mut(WHAT_BATCH, &mut b.wo_a, (o + t_i) * span_rows, span_rows)?;
                    ent.one(gpu.q8f32().enqueue_mxfp8_gemv_heads(
                        stream,
                        wa,
                        &x,
                        (d.o_lora_rank, d.group_k),
                        &mut y,
                    ))?;
                }
            }
        }
        _ => {
            return Err(GpuError::Tensor {
                what: WHAT_BATCH,
                name: cx.lp.names.out_a.clone(),
                need: "Q3_K, Q5_K, Q8_0 or MXFP8",
            });
        }
    }
    collect_out_b(cx, &b.wo_a, n)?;
    match t.out_b {
        Dense::Q3K(w) => {
            ent.one(gpu.enqueue_quantize_q8_1_cols(&b.wo_a, &mut b.wo_a_act, n, cx.layer))?;
            ent.one(gpu.enqueue_gemv_q3k_groups(w, &b.wo_a_act, tokens, &mut b.raw_out))?;
        }
        out_b => {
            project_chunked(
                cx,
                out_b,
                span_rows,
                &b.wo_a,
                &mut b.wo_a_acts,
                sb,
                RowsPart {
                    total_rows: d.n_embd,
                    r0: 0,
                    rows: d.n_embd,
                },
                &mut b.raw_out,
                ent,
            )?;
        }
    }
    let mut out = span_mut(WHAT_BATCH, &mut b.out, ts * d.n_embd, n * d.n_embd)?;
    ent.one(cx.k.dense.enqueue_groups_to_tokens(
        stream,
        &b.raw_out,
        RowsPart {
            total_rows: d.n_embd,
            r0: 0,
            rows: d.n_embd,
        },
        tokens,
        &mut out,
    ))?;
    Ok(())
}
