//! The prompt batch: a call of `T` ids walked as one pass per layer over every row, which leaves the
//! stores where `T` decode steps over the same ids leave them (every sparse layer's cache rows, index
//! ring, pooled keys and every window layer's ring at those positions, the engram history, the
//! position) and the logits of the last row.
//!
//! The walk is layer-major over the call's rows, as the expert stream needs it: a layer's experts are
//! read once for the whole call. Per layer:
//! - an engram site, in chunks of [`Cfg::q_rows`] rows;
//! - the attention sub-layer in the same chunks, each chunk after the one before it so its keys are in
//!   the layer's store: the identity mix's pre and the norm, every projection one grouped int8 GEMM
//!   over the chunk's rows ([`project_wide`]), the query's rope and the key's norm, rope and append at
//!   each row's own position and rope row, on a sparse layer the selector over the chunk's rows (the
//!   index rows appended first, then each row's pool, score and list: one launch each) and the flash
//!   over each row's list, on a window layer the chunk's rows staged beside the ring (the flash reads
//!   ring then stage, the ring takes the stage after) and the per-head products of the absorbed
//!   query and of the values, each one grouped GEMM over the chunk with an expert a head
//!   ([`HeadsGemm`]), or on the verify's walk the step's per-head gemv ([`HeadProducts`]);
//! - the feed-forward sub-layer in units of [`Cfg::ffn_rows`] rows: the dense lead's block, or the
//!   routed block, whose experts are one grouped GEMM over the unit's `rows × 16` slots (the common
//!   `RouteBlock`: the route table, the gate and up GEMMs, the gate-first clamp into the down's form
//!   and the down GEMM) summed in slot order by the card sum the decode step uses.
//!
//! The head runs on the call's last row alone. Every other launch is a kernel the decode step runs,
//! over `m` rows, so a row's values differ from the step's where a GEMM takes a gemv's place: a
//! K-quant one accumulates in another order over the same quantized input, a Q8_0 one also reads
//! its input as signed bytes where the step's gemv keeps the f32 values.
//!
//! A unit's expert slots are at most [`GEMM_SLOT_CAP`], so [`Cfg::ffn_rows`] is at most 25,600 at the
//! top 16. A walk over a tier's experts (the host union, the expert stream) is the tier's port on this
//! walk's routed block, which this file does not carry.

use std::ops::Range;

use bloomery_gpu::arch::hybrid::{
    Acts, Site, WideCx, project_wide, project_wide_filled, wide_acts_at,
};
use bloomery_gpu::card_leg::{DownOut, LegShape, LegStacks, RouteBlock, RouteIo, RouteW};
use bloomery_gpu::card_slots::{CardAcc, CardSlotKernels};
use bloomery_gpu::engram_delta::{DeltaArgs, GateOnlyArgs, KeyNormArgs, RowsArgs};
use bloomery_gpu::flash::{
    FlashGeom, FlashSelArgs, FlashWindowArgs, RingCommitArgs, partials_ms_len, partials_v_len,
    window_partials_lens,
};
use bloomery_gpu::flash_chunk::{ChunkOut, ChunkRows, ListedKeys, WindowKeys};
use bloomery_gpu::gemm::{GEMM_SLOT_CAP, GemmAct, GemmAct32, GemmKernels, GemmRoute};
use bloomery_gpu::hc_ident::{HC, HeadArgs, MIX, PostArgs, PreArgs};
use bloomery_gpu::hc_turn::TurnArgs;
use bloomery_gpu::head::Head;
use bloomery_gpu::heads_gemm::{
    HeadCols, HeadInput, HeadOut, HeadRowsCopy, HeadRowsKernels, HeadsGemm, HeadsGemmArgs,
};
use bloomery_gpu::host::xstream::RingLayer;
use bloomery_gpu::kpool::{TailScoreArgs, weights_scale};
use bloomery_gpu::kquant::Act;
use bloomery_gpu::latent::{INDEX_HEAD, IndexKeyRmsArgs, IndexPoolRopeArgs, IndexProj, POOL, Rows};
use bloomery_gpu::linear::out_gate::OutGateArgs;
use bloomery_gpu::media::{CallRows, widen_bf16};
use bloomery_gpu::pass_call::PassCall;
use bloomery_gpu::q8f32::Q8_0GemvHeadsMcolArgs;
use bloomery_gpu::qsa::TopkTailArgs;
use bloomery_gpu::rope_table::{Direction, RopeRows, RopeTable};
use bloomery_gpu::routed_block::{RouteIn, RoutedRows, RouterEntry};
use bloomery_gpu::rows::RowRead;
use bloomery_gpu::site::{self, Form, OnlyForm, WideActs, WideKernels};
use bloomery_gpu::token_major::TokenMajor;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, GpuModel, Q8Act, Window, WindowMut, copy_row};
use bloomery_levers::PromptAttention;
use cuda_core::{CudaStream, DeviceBuffer};
use engram::hash::{Hash, History};
use gguf::quant::half_to_f32;
use model::arch::hy4::names::{self, Sub};
use model::arch::models::OutGate;

use crate::alone::Selection;
use crate::body::{
    Body, ENGRAM_EPS, ENGRAM_ONE_READ, ENGRAM_READ, ENGRAM_W, Ffn, HostIn, Kernels, LATENT, Layer,
    ROPE, ROW, Router, Shape, Store, TAP_STAGES,
};
use crate::draft_tap::DraftTap;
use crate::step::{ATTN_NORM, ATTN_OUT, ENGRAM_OUT, FFN_NORM, FFN_OUT, HC_ATTN_OUT, L_OUT};

mod pass;
pub(crate) mod rows;

use rows::ColSide;

pub(crate) use pass::BulkPrompt;
pub use pass::{
    BulkArm, BulkTook, PASS_ROWS, PassShape, PlacedPass, SHAPES, WALK_UNITS, WHOLE_SHAPE,
    WIDE_SHAPE, pass_bytes, pass_host_bytes, pass_terms, prompt_placed, whole_shapes,
};

/// What this file's refusals name.
const WHAT: &str = "hy4::batch";

/// The most rows an attention chunk holds. A chunk's dense products read their weights once, so a
/// whole-card pass takes it ([`WHOLE_SHAPE`]).
pub const Q_MAX: usize = 1024;
// A slot table holds a chunk's columns of every head (`HeadsGemm`, 64 heads a row at the released
// model's widest layer).
const _: () = assert!(Q_MAX * 64 <= GEMM_SLOT_CAP);

/// The rows of an attention chunk of a pass beside a placement ([`PassShape::of`]), whose every
/// buffer takes the room of card experts.
pub const Q_PLACED: usize = 256;

/// The rows of a sparse layer's index ring: a chunk's appends and the three positions before them,
/// which the pool a chunk's first rows complete reads (`latent::enqueue_index_pool_norm_rope`).
pub(crate) const INDEX_RING: usize = Q_MAX + POOL - 1;

/// The columns of one per-head q8_0 gemv: the launcher's most.
const MCOL: usize = 8;

/// The router's picks a token and its experts.
const N_USED: usize = <Router as RouterEntry>::N_USED;
/// The most rows a feed-forward unit takes: its experts' slots fill [`GEMM_SLOT_CAP`].
pub const FFN_MAX: usize = GEMM_SLOT_CAP / N_USED;
const N_EXPERT: usize = <Router as RouterEntry>::N_EXPERT;

fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}

/// The walk's geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cfg {
    /// The most rows one walk holds: the streams' rows.
    pub cap: usize,
    /// The rows of an engram or attention chunk, at most [`Q_MAX`].
    pub q_rows: usize,
    /// The rows of a feed-forward unit: its experts' slots (`rows × 16`) are at most
    /// [`GEMM_SLOT_CAP`].
    pub ffn_rows: usize,
    /// How a chunk's latent attention runs. A walk of the step's launches ([`Prompt::of_step`]) runs the
    /// step's whatever it says.
    pub attention: PromptAttention,
}

impl Cfg {
    /// The released model's prompt batch: 4,096 rows a walk.
    pub const PROMPT: Cfg = Cfg {
        cap: 4096,
        q_rows: Q_MAX,
        ffn_rows: 4096,
        attention: PromptAttention::Segments,
    };

    fn check(self) -> Result<(), GpuError> {
        let Cfg {
            cap,
            q_rows,
            ffn_rows,
            ..
        } = self;
        if cap == 0 || q_rows == 0 || ffn_rows == 0 {
            return Err(shape(format!("{self:?}: a walk needs rows")));
        }
        if q_rows > Q_MAX {
            return Err(shape(format!(
                "{self:?}: an attention chunk holds at most {Q_MAX} rows (the index ring's)"
            )));
        }
        if ffn_rows > FFN_MAX {
            return Err(shape(format!(
                "{self:?}: {ffn_rows} rows of {N_USED} slots pass the GEMM's {GEMM_SLOT_CAP}"
            )));
        }
        Ok(())
    }
}

/// The input forms the routed block reads, held at the unit's rows.
struct ExpertActs {
    /// The block's input rows (the latent rows) in q8_1 blocks of 128, or in q8 blocks of 32.
    x128: Option<GemmAct>,
    x32: Option<GemmAct32>,
    /// The down GEMM's rows (the SwiGLU of the slots) in the same forms.
    h128: Option<GemmAct>,
    h32: Option<GemmAct32>,
}

/// A walk's device rows. The streams and the per-row words are the call's (`cap` rows); every other
/// buffer is a chunk's or a unit's, its row 0 the chunk's first row.
struct Buf {
    hs: [DeviceBuffer<f32>; 2],
    /// Each row's position, its live key count, and the chunks' first positions.
    pos: DeviceBuffer<u32>,
    keys: DeviceBuffer<u32>,
    bases: DeviceBuffer<u32>,
    /// The rows of a window chunk's stage: row `r` is the chunk's row `r`.
    iota: DeviceBuffer<u32>,
    stage: DeviceTensor<u16>,
    /// Each row's cos/sin pair at the sparse and the window rope base.
    cs: [DeviceBuffer<f32>; 2],
    e_rows: Vec<DeviceBuffer<f32>>,
    e_valid: Vec<DeviceBuffer<f32>>,
    /// The gates and the normed rows of the feed-forward unit, and of the attention chunks: a turn
    /// ([`Turn`]) writes the one while its sub-layer still reads the other.
    mix: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    a_mix: DeviceBuffer<f32>,
    a_xn: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    qa: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    /// Each head's `k_b · q_nope`, the latent part of its query, where the wide form's launch leaves
    /// it under [`PromptAttention::Rows`]; one unread cell under `Segments`.
    q_lat: DeviceBuffer<u16>,
    /// [`PromptAttention::Segments`]' own; `None` under `Rows` and in the walk of the step's launches.
    segments: Option<Segments>,
    kv_a: DeviceBuffer<f32>,
    kv_s: DeviceBuffer<f32>,
    kvr: DeviceBuffer<f32>,
    iq: DeviceBuffer<f32>,
    ik: DeviceBuffer<f32>,
    wi: DeviceBuffer<f32>,
    /// The selector's query and head weights a feature at a time, a token to a column: the layout
    /// the score pass reads (`iq`, `wi` are a token a row, as the projections write them).
    iq_cols: DeviceBuffer<f32>,
    wi_cols: DeviceBuffer<f32>,
    av: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    list: DeviceBuffer<u32>,
    n_sel: DeviceBuffer<u32>,
    scores: DeviceBuffer<f32>,
    fg: DeviceBuffer<f32>,
    fu: DeviceBuffer<f32>,
    fa: DeviceBuffer<f32>,
    lat: DeviceBuffer<f32>,
    routed: DeviceBuffer<f32>,
    lat_up: DeviceBuffer<f32>,
    shared: DeviceBuffer<f32>,
    f: DeviceBuffer<f32>,
    probs: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    /// The routed GEMMs' rows: the gate's and up's, and the down's, a slot each.
    gate_rows: DeviceBuffer<f32>,
    up_rows: DeviceBuffer<f32>,
    down_rows: DeviceBuffer<f32>,
    /// The down's rows in BF16, on a load whose card holds every routed expert and whose blocks all
    /// fuse ([`RouteBlock::fuses`]): `down_rows` is then unwritten and one cell. One cell on any other.
    down_half: DeviceBuffer<u16>,
    e_norm: DeviceBuffer<f32>,
    e_kv: DeviceBuffer<f32>,
    e_kn: DeviceBuffer<f32>,
    e_gate: DeviceBuffer<f32>,
    e_ones: DeviceBuffer<f32>,
}

/// The routed experts' down rows in BF16 where a load can hold them so ([`Buf::down_half`]), on an integrated
/// device alone: half the bytes its DRAM writes and reads back, for a rounding that a card with its own memory
/// has not been shown to be paid for.
const DOWN_BF16: bool = true;

/// The host's buffers of one walk.
struct HostRows {
    streams: Vec<f32>,
    cs: [Vec<f32>; 2],
    pos: Vec<u32>,
    keys: Vec<u32>,
    bases: Vec<u32>,
    tokens: Vec<Option<u32>>,
    ids: Vec<u32>,
    live: Vec<bool>,
    vals: Vec<f32>,
    valid: Vec<f32>,
}

impl HostRows {
    /// The table rows a walk names: every token of `toks` (positions `pos0 ..`) hashed over the
    /// history, its `cols` row ids in each of the `sites` sites, site by site, and whether its columns
    /// are live. A position `media` holds a row for enters the hash as no token, as the reference's
    /// embedding input does.
    fn hash(
        &mut self,
        (hash, hist): (&Hash, &mut History),
        (toks, pos0): (&[u32], u32),
        media: Option<&CallRows<'_>>,
        (sites, cols): (usize, usize),
    ) -> Result<(), GpuError> {
        self.tokens.clear();
        self.tokens.extend(
            (pos0..)
                .zip(toks)
                .map(|(at, &id)| media.and_then(|m| m.row(at)).is_none().then_some(id)),
        );
        self.ids.resize(sites * toks.len() * cols, 0);
        self.live.resize(toks.len(), false);
        hash.mapped_rows_into(
            hist,
            u64::from(pos0),
            &self.tokens,
            &mut self.ids,
            &mut self.live,
        )
        .map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The hashed rows of a walk of `t` rows of `cols` at `pos0` held ahead on `read` in site order, in
    /// reads of at most `most`, itself at most [`ENGRAM_READ`]: the first is on the reader's helper before
    /// this returns, and each read taken sends the next. Whatever a call before left held is dropped first.
    fn read_ahead(
        &self,
        read: &mut RowRead,
        (t, pos0): (usize, u32),
        (cols, most): (usize, usize),
    ) -> Result<(), GpuError> {
        read.restart();
        for ids in self.ids.chunks(t * cols).flat_map(|s| s.chunks(most)) {
            read.read_ahead((pos0, t, ids.len()), |out| {
                out.copy_from_slice(ids);
                true
            });
        }
        read.start_front()
    }

    /// The mask of a site over the hashed walk: every column of a live token 1, of any other 0.
    fn mask(live: &[bool], cols: usize, out: &mut [f32]) {
        for (to, &live) in out.chunks_mut(cols).zip(live) {
            to.fill(if live { 1.0 } else { 0.0 });
        }
    }

    /// The cos/sin rows of both rope bases, `tables`, at the `t` positions from `pos0`.
    fn rope(&mut self, tables: &[RopeTable; 2], (t, pos0): (usize, u32)) {
        for (table, cs) in tables.iter().zip(&mut self.cs) {
            cs.clear();
            for pos in (pos0..).take(t) {
                table.push(pos, Direction::Forward, cs);
            }
        }
    }
}

/// The gate's copies of a walk's stages ([`TAP_STAGES`], every layer) for every row, of the head's
/// fold at the last row, of each routed layer's picked experts for every row (the ids' bits) and of
/// each sparse layer's selection at the last row (the list's rows, their count and the pool scores,
/// bits in that order).
struct Taps {
    stages: Vec<DeviceBuffer<f32>>,
    head: DeviceBuffer<f32>,
    picks: Vec<DeviceBuffer<f32>>,
    sel: Vec<DeviceBuffer<f32>>,
}

/// What a walk's taps hold, read back ([`Prompt::taps`]).
pub struct WalkTaps {
    /// Layer-major, [`TAP_STAGES`] a layer, each `rows × width` ([`stage_width`]).
    pub stages: Vec<Vec<f32>>,
    /// The head's fold at the last row.
    pub head: Vec<f32>,
    /// Each routed layer's picked experts of every row, `16` a row in the router's slot order;
    /// empty on a dense layer.
    pub picks: Vec<Vec<u32>>,
    /// Each sparse layer's selection at the last row; `None` on a window layer.
    pub sel: Vec<Option<Selection>>,
}

/// The key rows (f16 bits, [`ROW`] a row) one attention launch read.
pub enum KeyRows {
    /// A window layer's: the ring before the chunk, the chunk's own rows and its first position.
    Window {
        ring: Vec<u16>,
        stage: Vec<u16>,
        base: u32,
    },
    /// A sparse layer's: the cache, each token's list ([`Shape::top_k`] rows) and its count.
    Listed {
        cache: Vec<u16>,
        list: Vec<u32>,
        counts: Vec<u32>,
    },
}

/// One attention launch as it ran, for a gate that sets its output beside a reference
/// ([`Prompt::hold_attention`]): `tokens` rows of `heads` queries, a query the [`ROPE`] values
/// before the rotation by its token's `cs` and the [`LATENT`] ones, a sink a head, the outputs `y`.
pub struct HeldAttention {
    pub layer: usize,
    pub chunk: usize,
    pub tokens: usize,
    pub heads: usize,
    pub kq_scale: f32,
    pub rope: Vec<f32>,
    pub cs: Vec<f32>,
    pub latent: Vec<f32>,
    pub sinks: Vec<f32>,
    pub y: Vec<f32>,
    pub keys: KeyRows,
}

/// A gate's own attention: the outputs of a launch from what it read ([`Prompt::attend_by`]).
pub type AttentionSource = Box<dyn FnMut(&HeldAttention) -> Vec<f32>>;

/// The launches ([`HeldAttention`]) a gate asked for by layer and chunk, and those that ran; or the
/// source that answers every launch in the kernel's place.
#[derive(Default)]
struct Held {
    asked: Vec<(usize, usize)>,
    ran: Vec<HeldAttention>,
    source: Option<AttentionSource>,
}

impl Held {
    fn wants(&self, at: (usize, usize)) -> bool {
        self.source.is_some() || self.asked.contains(&at)
    }

    /// Keep a launch; with a source, its outputs instead.
    fn take(&mut self, launch: HeldAttention) -> Option<Vec<f32>> {
        match self.source.as_mut() {
            Some(source) => Some(source(&launch)),
            None => {
                self.ran.push(launch);
                None
            }
        }
    }
}

/// The prompt batch's state: its kernels, the route tables, the wide forms and the rows.
pub struct Prompt {
    cfg: Cfg,
    layers: usize,
    hidden: usize,
    /// Each layer's kind (routed, sparse) and the selector's widths.
    kinds: Vec<(bool, bool)>,
    top_k: usize,
    pools: usize,
    gemm: GemmKernels,
    slots: CardSlotKernels,
    cols_of: TokenMajor,
    /// The one-expert table every projection of a chunk runs over, and the routed block's.
    dense: GemmRoute,
    experts: GemmRoute,
    /// The forms the projections read.
    wide: Arms,
    acts: ExpertActs,
    /// The per-head products of a chunk: the query's latent part, the values.
    heads: HeadProducts,
    cols: usize,
    buf: Buf,
    host: HostRows,
    taps: Option<Taps>,
    /// Leave a window chunk's rows in `buf.stage`, the ring as it was: the caller commits them.
    hold_ring: bool,
    /// Leave each sparse layer's list of the walk's last row where the step leaves its own
    /// ([`crate::body::Sparse`]), for an armed draft's tap.
    keep_sel: bool,
    held: Held,
    /// The turns the last walk enqueued ([`Turn`]).
    turns: usize,
    bytes: usize,
    /// Of `bytes`, the forms, route tables and routed rows the file's types decide.
    form_bytes: usize,
}

/// The segment launches' buffers for chunks of `q` rows of `heads` heads.
struct Segments {
    /// `k_b · q_nope`, the latent parts of the queries.
    latent: DeviceBuffer<f32>,
    /// The queries with their tails turned.
    q_rope: DeviceBuffer<f32>,
    /// `[q_rope | k_b · q_nope]`, a cache-width row a head.
    q_cur: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
}

/// The f32 values of [`Segments`]' buffers, in its order.
pub(crate) fn segment_lens(sh: &Shape, q: usize, heads: usize) -> [usize; 6] {
    let (rows, sparse) = (q * heads, q * sh.sparse_heads);
    let (wv, wms) = window_partials_lens(rows, sh.window);
    [
        rows * LATENT,
        rows * sh.head_k,
        rows * ROW,
        partials_v_len(sparse, sh.top_k).max(wv),
        partials_ms_len(sparse, sh.top_k).max(wms),
        rows * LATENT,
    ]
}

impl Segments {
    /// Layer `l`'s attention over a chunk's rows (`a`'s, its f16 latents and its output unread) into `self.y`: the queries turned
    /// and laid beside their latent parts, then the segment launches over the store, a ring as it stood.
    fn run(
        &mut self,
        env: &Env<'_>,
        rows: &HeadRowsKernels,
        a: ChunkRows<'_>,
        store: &Store,
        (list, n_sel): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (stage, base): (&DeviceTensor<u16>, &DeviceBuffer<u32>),
    ) -> Result<(), GpuError> {
        let Env { gpu, sh, k, .. } = *env;
        let stream = gpu.stream();
        let slots = a.tokens * a.heads;
        let runs = u32::try_from(a.heads * a.q_stride / ROPE)
            .map_err(|_| shape("a query past u32 rope runs"))?;
        gpu.elem()
            .enqueue_rope(stream, a.q, a.cs, ROPE, runs, a.tokens, &mut self.q_rope)?;
        for (x, x_stride, x_off, width, y_off) in [
            (&self.latent, LATENT, 0, LATENT, ROPE),
            (&self.q_rope, a.q_stride, a.q_at, ROPE, 0),
        ] {
            rows.enqueue_copy(
                stream,
                HeadRowsCopy {
                    x,
                    x_stride,
                    x_off,
                    width,
                    rows: slots,
                    y_stride: ROW,
                    y_off,
                    y: &mut self.q_cur,
                },
            )?;
        }
        let geom = FlashGeom {
            tokens: a.tokens,
            heads: a.heads,
            rope_dims: ROPE,
            latent_dims: LATENT,
        };
        match store {
            Store::Dsa(d) => k.flash.enqueue_flash_latent_sel_sink(
                stream,
                FlashSelArgs {
                    q: &self.q_cur,
                    kv: &d.cache,
                    list,
                    counts: n_sel,
                    stride: sh.top_k,
                    kq_scale: a.kq_scale,
                    geom,
                    part_v: &mut self.part_v,
                    part_ms: &mut self.part_ms,
                    fault: a.fault,
                },
                a.sinks,
                &mut self.y,
            ),
            Store::Swa { ring } => k.flash.enqueue_flash_window(
                stream,
                FlashWindowArgs {
                    q: &self.q_cur,
                    ring,
                    staged: Some(stage),
                    pos: base,
                    sinks: a.sinks,
                    kq_scale: a.kq_scale,
                    geom,
                    part_v: &mut self.part_v,
                    part_ms: &mut self.part_ms,
                    y: &mut self.y,
                },
            ),
        }
    }
}

struct Alloc<'a> {
    stream: &'a CudaStream,
    bytes: usize,
}

impl Alloc<'_> {
    fn f(&mut self, n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
        let b = DeviceBuffer::<f32>::zeroed(self.stream, n.max(1))?;
        self.bytes += b.num_bytes();
        Ok(b)
    }

    fn h(&mut self, n: usize) -> Result<DeviceBuffer<u16>, GpuError> {
        let b = DeviceBuffer::<u16>::zeroed(self.stream, n.max(1))?;
        self.bytes += b.num_bytes();
        Ok(b)
    }

    fn u(&mut self, n: usize) -> Result<DeviceBuffer<u32>, GpuError> {
        let b = DeviceBuffer::<u32>::zeroed(self.stream, n.max(1))?;
        self.bytes += b.num_bytes();
        Ok(b)
    }
}

impl Prompt {
    /// The batch's buffers for walks of `cfg` over `body`'s layers. Load-time only.
    pub fn new(gpu: &Gpu, w: &Weights, body: &Body, cfg: Cfg) -> Result<Prompt, GpuError> {
        Prompt::make((gpu, w, body), cfg, true)
    }

    /// [`Prompt::new`] for walks of at most [`MCOL`] rows whose projections are the step's
    /// ([`Arms::Cols`]) and whose routed experts are the caller's: no wide form, no routed GEMM's
    /// rows. Load-time only.
    pub(crate) fn of_step(
        gpu: &Gpu,
        w: &Weights,
        body: &Body,
        cfg: Cfg,
    ) -> Result<Prompt, GpuError> {
        if cfg.cap > MCOL {
            return Err(shape(format!(
                "{cfg:?}: the step's gemv takes at most {MCOL} columns"
            )));
        }
        Prompt::make((gpu, w, body), cfg, false)
    }

    fn make(
        (gpu, w, body): (&Gpu, &Weights, &Body),
        cfg: Cfg,
        wide: bool,
    ) -> Result<Prompt, GpuError> {
        cfg.check()?;
        let stream = gpu.stream();
        let sh = &body.sh;
        let (n, q) = (sh.hidden, cfg.q_rows);
        let r = q.max(cfg.ffn_rows);
        let slots = cfg.ffn_rows * N_USED;
        // The slots whose rows the routed GEMMs write here.
        let gemm_slots = if wide { slots } else { 0 };
        let heads = sh.max_heads;
        let cols = body.host.cols;
        let sites_n = body.layers.iter().filter(|l| l.engram.is_some()).count();
        let pools = sh.ctx.div_ceil(POOL);
        let ff = body
            .layers
            .iter()
            .map(|l| match &l.ffn {
                Ffn::Dense(g) => g.ff,
                Ffn::Routed { shared, .. } => shared.ff,
            })
            .max()
            .unwrap_or(1);
        let mut a = Alloc { stream, bytes: 0 };

        // The wide forms at each input width a site reads, at the most rows a unit holds.
        let sites: Vec<&Site> = body.layers.iter().flat_map(Layer::sites).collect();
        let arms = if wide {
            let mut widths: Vec<usize> = sites.iter().map(|s| s.k()).collect();
            widths.sort_unstable();
            widths.dedup();
            let forms = widths
                .into_iter()
                .map(|k| Ok((k, wide_acts_at(stream, sites.iter().copied(), (r, k))?)))
                .collect::<Result<Vec<_>, GpuError>>()?;
            a.bytes += forms.iter().map(|(_, a)| a.bytes()).sum::<usize>();
            Arms::Wide(forms)
        } else {
            let forms = ColForms::new(stream, w, &sites, r)?;
            a.bytes += forms.bytes();
            Arms::Cols(forms, None)
        };

        // The forms the routed blocks of the file's stacks read, where the routed GEMMs write here, and
        // whether one of them leaves its gate and up rows (`expert_rows`).
        let mut forms = [false; 4];
        let mut rows_kept = false;
        let mut whole = true;
        let leg = LegShape {
            cap: 1,
            slots_per_col: N_USED,
            n: sh.latent,
            ff: sh.expert_ff,
        };
        for layer in body.layers.iter().filter(|_| wide) {
            let Ffn::Routed { stacks, .. } = &layer.ffn else {
                continue;
            };
            // A placed load's layer whose experts the host serves whole holds no stack here.
            if w.get(&stacks[2]).is_none() {
                whole = false;
                continue;
            }
            let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
            let blk = st.block(sh.expert_ff, sh.latent)?;
            rows_kept |= !blk.fuses();
            whole &= st.check(N_EXPERT, leg).is_ok();
            match (blk.gate, blk.up) {
                (RouteW::Grouped(..), RouteW::Grouped(..)) => forms[0] = true,
                (RouteW::Blocks32(_), RouteW::Blocks32(_)) => forms[1] = true,
                _ => {
                    return Err(shape(format!(
                        "{}: a gate and an up of two forms",
                        stacks[0]
                    )));
                }
            }
            match blk.down {
                RouteW::Grouped(..) => forms[2] = true,
                RouteW::Blocks32(_) => forms[3] = true,
            }
        }
        let acts = ExpertActs {
            x128: forms[0]
                .then(|| GemmAct::new(stream, cfg.ffn_rows, sh.latent))
                .transpose()?,
            x32: forms[1]
                .then(|| GemmAct32::new(stream, cfg.ffn_rows, sh.latent))
                .transpose()?,
            h128: forms[2]
                .then(|| GemmAct::new(stream, slots, sh.expert_ff))
                .transpose()?,
            h32: forms[3]
                .then(|| GemmAct32::new(stream, slots, sh.expert_ff))
                .transpose()?,
        };
        a.bytes += acts.x128.as_ref().map_or(0, GemmAct::bytes)
            + acts.x32.as_ref().map_or(0, GemmAct32::bytes)
            + acts.h128.as_ref().map_or(0, GemmAct::bytes)
            + acts.h32.as_ref().map_or(0, GemmAct32::bytes);

        let dense = GemmRoute::new(stream, r, 1)?;
        let experts = GemmRoute::new(stream, slots, N_EXPERT)?;
        a.bytes += dense.bytes() + experts.bytes();
        // What the file's types decide: the forms of the rows, the tables beside them and, below, the
        // routed GEMMs' rows.
        let form_bytes = a.bytes;

        let counts: Vec<usize> = body.layers.iter().map(|l| l.heads).collect();
        let per_head = if wide {
            let gemm = HeadsGemm::new(stream, q, &counts, &[sh.nope, LATENT])?;
            a.bytes += gemm.bytes();
            HeadProducts::Wide(gemm, HeadRowsKernels::load(gpu.context())?)
        } else {
            HeadProducts::Cols(Box::new(ColHeads::new(&mut a, sh, &counts, q)?))
        };

        let chunks = cfg.cap.div_ceil(q);
        let kept = if rows_kept { slots * sh.expert_ff } else { 1 };
        let half = DOWN_BF16
            && wide
            && whole
            && !rows_kept
            && bloomery_gpu::device_integrated(gpu.context().ordinal())?;
        let buf = Buf {
            hs: [a.f(cfg.cap * HC * n)?, a.f(cfg.cap * HC * n)?],
            pos: a.u(cfg.cap)?,
            keys: a.u(cfg.cap)?,
            bases: a.u(chunks)?,
            iota: {
                let v: Vec<u32> = (0..q).map(|i| i as u32).collect();
                let b = DeviceBuffer::from_host(stream, &v)?;
                a.bytes += b.num_bytes();
                b
            },
            stage: DeviceTensor::zeroed(stream, q, ROW)?,
            cs: [a.f(cfg.cap * ROPE)?, a.f(cfg.cap * ROPE)?],
            e_rows: (0..sites_n)
                .map(|_| a.f(cfg.cap * cols * ENGRAM_W))
                .collect::<Result<_, _>>()?,
            e_valid: (0..sites_n)
                .map(|_| a.f(cfg.cap * cols))
                .collect::<Result<_, _>>()?,
            mix: a.f(r * MIX)?,
            xn: a.f(r * n)?,
            a_mix: a.f(r * MIX)?,
            a_xn: a.f(r * n)?,
            y: a.f(r * n)?,
            qa: a.f(q * sh.q_lora)?,
            qr: a.f(q * sh.q_lora)?,
            q: a.f(q * heads * sh.head_k)?,
            q_lat: a.h(if wide && cfg.attention == PromptAttention::Rows {
                q * heads * LATENT
            } else {
                0
            })?,
            segments: if wide && cfg.attention == PromptAttention::Segments {
                let [latent, q_rope, q_cur, part_v, part_ms, y] = segment_lens(sh, q, heads);
                Some(Segments {
                    latent: a.f(latent)?,
                    q_rope: a.f(q_rope)?,
                    q_cur: a.f(q_cur)?,
                    part_v: a.f(part_v)?,
                    part_ms: a.f(part_ms)?,
                    y: a.f(y)?,
                })
            } else {
                None
            },
            kv_a: a.f(q * ROW)?,
            kv_s: a.f(q * ROW)?,
            kvr: a.f(q * ROW)?,
            iq: a.f(q * sh.idx_heads * INDEX_HEAD)?,
            ik: a.f(q * INDEX_HEAD)?,
            wi: a.f(q * sh.idx_heads)?,
            iq_cols: a.f(q * sh.idx_heads * INDEX_HEAD)?,
            wi_cols: a.f(q * sh.idx_heads)?,
            av: a.f(q * heads * sh.head_v)?,
            g: a.f(q * heads * sh.head_v)?,
            gated: a.f(q * heads * sh.head_v)?,
            o: a.f(r * n)?,
            out: a.f(r * n)?,
            list: a.u(q * sh.top_k)?,
            n_sel: a.u(q)?,
            scores: a.f(q * pools)?,
            fg: a.f(r * ff)?,
            fu: a.f(r * ff)?,
            fa: a.f(r * ff)?,
            lat: a.f(r * sh.latent)?,
            routed: a.f(r * sh.latent)?,
            lat_up: a.f(r * n)?,
            shared: a.f(r * n)?,
            f: a.f(r * n)?,
            probs: a.f(cfg.ffn_rows * N_EXPERT)?,
            ids: a.u(slots)?,
            weights: a.f(slots)?,
            gate_rows: a.f(kept)?,
            up_rows: a.f(kept)?,
            down_rows: a.f(if half { 0 } else { gemm_slots * sh.latent })?,
            down_half: a.h(if half { gemm_slots * sh.latent } else { 0 })?,
            e_norm: a.f(q * cols * ENGRAM_W)?,
            e_kv: a.f(q * (HC + 1) * n)?,
            e_kn: a.f(q * HC * n)?,
            e_gate: a.f(q * HC)?,
            e_ones: {
                let b = DeviceBuffer::from_host(stream, &vec![1.0f32; HC * n])?;
                a.bytes += b.num_bytes();
                b
            },
        };
        a.bytes += buf.stage.buf().num_bytes();
        let form_bytes = form_bytes
            + [&buf.gate_rows, &buf.up_rows, &buf.down_rows]
                .iter()
                .map(|b| b.num_bytes())
                .sum::<usize>()
            + buf.down_half.num_bytes();
        Ok(Prompt {
            cfg,
            layers: body.layers.len(),
            hidden: n,
            kinds: body
                .layers
                .iter()
                .map(|l| (matches!(l.ffn, Ffn::Routed { .. }), l.dsa))
                .collect(),
            top_k: sh.top_k,
            pools,
            gemm: GemmKernels::load_in_groups(gpu.context())?,
            slots: CardSlotKernels::load(gpu.context())?,
            cols_of: TokenMajor::load(gpu.context())?,
            dense,
            experts,
            wide: arms,
            acts,
            heads: per_head,
            cols,
            buf,
            host: HostRows {
                streams: vec![0.0; q * HC * n],
                cs: [Vec::new(), Vec::new()],
                pos: Vec::new(),
                keys: Vec::new(),
                bases: Vec::new(),
                tokens: Vec::new(),
                ids: Vec::new(),
                live: Vec::new(),
                vals: Vec::new(),
                valid: Vec::new(),
            },
            taps: None,
            hold_ring: false,
            keep_sel: false,
            held: Held::default(),
            turns: 0,
            bytes: a.bytes,
            form_bytes,
        })
    }

    /// The device bytes the batch holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The walk's geometry.
    #[must_use]
    pub fn cfg(&self) -> Cfg {
        self.cfg
    }

    /// Arm the taps: every later walk copies every stage ([`TAP_STAGES`]) of every layer for each
    /// of its rows, the head's fold at its last row, each routed layer's picks and each sparse
    /// layer's selection at the last row.
    pub fn arm_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let (cap, n) = (self.cfg.cap, self.hidden);
        let mut stages = Vec::with_capacity(self.layers * TAP_STAGES.len());
        for _ in 0..self.layers {
            for stage in 0..TAP_STAGES.len() {
                stages.push(DeviceBuffer::zeroed(stream, cap * stage_width(stage, n))?);
            }
        }
        let width = |on: bool, w: usize| if on { w } else { 1 };
        let picks = self
            .kinds
            .iter()
            .map(|&(routed, _)| DeviceBuffer::zeroed(stream, cap * width(routed, N_USED)))
            .collect::<Result<_, _>>()?;
        let sel = self
            .kinds
            .iter()
            .map(|&(_, dsa)| DeviceBuffer::zeroed(stream, width(dsa, self.top_k + 1 + self.pools)))
            .collect::<Result<_, _>>()?;
        self.taps = Some(Taps {
            stages,
            head: DeviceBuffer::zeroed(stream, n)?,
            picks,
            sel,
        });
        Ok(())
    }

    /// Drop the taps.
    pub fn disarm_taps(&mut self) {
        self.taps = None;
    }

    /// The sub-layers the last walk ended in one launch with the next one's start: none under
    /// taps, whose stages that launch does not write, and none in a walk of more rows than a
    /// feed-forward unit.
    pub fn turns(&self) -> usize {
        self.turns
    }

    /// Whether a walk of `t` rows turns ([`Turn`]).
    fn turning(&self, t: usize) -> bool {
        self.taps.is_none() && t <= self.cfg.ffn_rows
    }

    /// Read back the attention launches of `asked`'s (layer, chunk of the walk) in every later
    /// walk, each stopping the walk while it is read; [`Prompt::take_held`] gives them.
    pub fn hold_attention(&mut self, asked: Vec<(usize, usize)>) {
        self.held = Held {
            asked,
            ..Held::default()
        };
    }

    /// Every later walk's values read `source`'s attention outputs in place of the kernel's, each
    /// launch stopping the walk while the source reads it.
    pub fn attend_by(&mut self, source: AttentionSource) {
        self.held = Held {
            source: Some(source),
            ..Held::default()
        };
    }

    /// The launches held since the last call, in the order they ran.
    pub fn take_held(&mut self) -> Vec<HeldAttention> {
        std::mem::take(&mut self.held.ran)
    }

    /// The last walk's taps for its first `rows` rows, read back. Synchronizes `stream`.
    pub fn taps(&self, stream: &CudaStream, rows: usize) -> Result<WalkTaps, GpuError> {
        let t = self.taps.as_ref().ok_or(GpuError::State {
            what: WHAT,
            missing: "armed taps",
        })?;
        let stages = t
            .stages
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let mut v = b.to_host_vec(stream)?;
                v.truncate(rows * stage_width(i % TAP_STAGES.len(), self.hidden));
                Ok(v)
            })
            .collect::<Result<_, GpuError>>()?;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let picks = t
            .picks
            .iter()
            .zip(&self.kinds)
            .map(|(b, &(routed, _))| {
                if !routed {
                    return Ok(Vec::new());
                }
                let mut v = bits(b.to_host_vec(stream)?);
                v.truncate(rows * N_USED);
                Ok(v)
            })
            .collect::<Result<_, GpuError>>()?;
        let sel = t
            .sel
            .iter()
            .zip(&self.kinds)
            .map(|(b, &(_, dsa))| {
                if !dsa {
                    return Ok(None);
                }
                let v = b.to_host_vec(stream)?;
                let count = (v[self.top_k].to_bits() as usize).min(self.top_k);
                let list = bits(v[..count].to_vec());
                Ok(Some((list, v[self.top_k + 1..].to_vec())))
            })
            .collect::<Result<_, GpuError>>()?;
        Ok(WalkTaps {
            stages,
            head: t.head.to_host_vec(stream)?,
            picks,
            sel,
        })
    }
}

/// The values a row of tap stage `stage` holds.
#[must_use]
pub fn stage_width(stage: usize, hidden: usize) -> usize {
    match stage {
        ENGRAM_OUT | HC_ATTN_OUT | L_OUT => HC * hidden,
        _ => hidden,
    }
}

/// `rows` rows of `width` values of `b` from row `r0`.
fn win(
    b: &DeviceBuffer<f32>,
    r0: usize,
    rows: usize,
    width: usize,
) -> Result<Window<'_, f32>, GpuError> {
    Window::<f32>::of(b, 4 * r0 * width, rows * width)
}

fn win_mut(
    b: &mut DeviceBuffer<f32>,
    r0: usize,
    rows: usize,
    width: usize,
) -> Result<WindowMut<'_, f32>, GpuError> {
    WindowMut::<f32>::of_mut(b, 4 * r0 * width, rows * width)
}

fn winu(b: &DeviceBuffer<u32>, r0: usize, rows: usize) -> Result<Window<'_, u32>, GpuError> {
    Window::<u32>::of(b, 4 * r0, rows)
}

/// The consecutive ranges of `len` rows `step` at a time.
fn chunks(len: usize, step: usize) -> impl Iterator<Item = Range<usize>> {
    (0..len)
        .step_by(step)
        .map(move |lo| lo..(lo + step).min(len))
}

/// What the walk reads of the body and does not write.
#[derive(Clone, Copy)]
struct Env<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    sh: Shape,
    layers: &'a [Layer],
    k: &'a Kernels,
    rope_rows: &'a RopeRows,
    /// The position of the walk's first row; `None` where the walk is captured, whose replays stand
    /// at others.
    pos0: Option<usize>,
}

/// One chunk or unit of a layer: the streams' buffer (`cur` holds its input) and the rows.
#[derive(Clone, Copy)]
struct Span {
    cur: usize,
    /// The first row in the call and the chunk's index among a layer's chunks.
    r0: usize,
    index: usize,
    n: usize,
}

/// How a sub-layer's chunk meets the ones around it. A sub-layer ends in its sandwich norm and the
/// mix's post, and the next one starts with the mix's pre and a norm of the same rows: a turn is the
/// four in one launch (`bloomery_gpu::hc_turn`), which leaves the next one's gates and normed rows
/// at the rows' place in the unit.
#[derive(Clone, Copy, Default)]
struct Turn {
    /// The chunk's first row in the gates and the normed rows.
    at: usize,
    /// The turn before wrote them.
    primed: bool,
    /// The sub-layer this one's end turns into.
    next: Option<(usize, Sub)>,
}

/// Whether layer `l`'s attention follows its predecessor's feed-forward block with nothing between
/// (an engram site moves the streams there).
fn follows(layers: &[crate::body::Layer], l: usize) -> bool {
    l > 0 && layers.get(l).is_some_and(|a| a.engram.is_none())
}

/// The forms the projections of a chunk read, and with them the launch.
enum Arms {
    /// One grouped GEMM over the chunk's rows, at each input width a site reads: a row's values
    /// are the step's up to the order the GEMM accumulates in.
    Wide(Vec<(usize, WideActs)>),
    /// The step's own launch over the rows as columns, at most [`MCOL`] of them: a row's values
    /// are the step's bit for bit. A site whose gemv reads the f32 rows or the q8_1 form (a
    /// K-quant) takes every column in one launch and so reads its weight once; one that reads the
    /// q8 blocks of 32 runs the step's launch a row. Beside the chain's forms the verify's second
    /// stream, on a load that runs one.
    Cols(ColForms, Option<Box<ColSide>>),
}

impl Arms {
    /// The second stream, where the layer being walked forks onto it.
    fn side(&mut self) -> Option<&mut ColSide> {
        match self {
            Arms::Cols(_, side) => side.as_deref_mut().filter(|s| s.lent),
            Arms::Wide(_) => None,
        }
    }
}

/// The activation forms the sites of [`Arms::Cols`] read.
struct ColForms {
    /// The step's one-row forms, and the q8_1 form of every width a K-quant site reads at two
    /// columns to the most a chunk holds.
    acts: Acts,
    /// A row-major gemv's rows before their token-major copy.
    stage: DeviceBuffer<f32>,
}

impl ColForms {
    /// The forms `sites`, resident in `w`, read over chunks of at most `cols` rows. Load-time
    /// only.
    fn new(
        stream: &CudaStream,
        w: &Weights,
        sites: &[&Site],
        cols: usize,
    ) -> Result<ColForms, GpuError> {
        let mut acts = Acts::new(stream, sites.iter().copied())?;
        let mut widest = 0;
        for s in sites.iter().filter(|s| s.reads() == Form::Q8x128) {
            widest = widest.max(w.resident(WHAT, s.name())?.rows());
            for m in 2..=cols {
                acts.add_q8_1(stream, s.k(), m)?;
            }
        }
        Ok(ColForms {
            acts,
            stage: DeviceBuffer::zeroed(stream, (widest * cols).max(1))?,
        })
    }

    /// The most device bytes [`ColForms::new`] makes past the one-row forms at chunks of `cols`
    /// rows, whatever the sites' types: every width of `ins` read by a K-quant site, and a site of
    /// `widest` rows among them. The plan's count of the forms before any is made.
    fn bytes_at(ins: &[usize], widest: usize, cols: usize) -> usize {
        let columns = |&k: &usize| (2..=cols).map(|m| Q8Act::bytes_at(m, k)).sum::<usize>();
        ins.iter().map(columns).sum::<usize>() + widest * cols * size_of::<f32>()
    }

    fn bytes(&self) -> usize {
        self.acts.bytes() + self.stage.num_bytes()
    }
}

/// The launches of a chunk's per-head products and of the attention between them, a form with
/// [`Arms`]' own.
enum HeadProducts {
    /// One grouped GEMM over the chunk a product, a table a head count, and its columns' packing;
    /// the chunk's flash writes the values' columns.
    Wide(HeadsGemm, HeadRowsKernels),
    /// The step's own launches with the chunk's rows their columns.
    Cols(Box<ColHeads>),
}

/// A head count and the source and destination of each value of its rotated tails over a chunk.
type TailGather = (usize, DeviceBuffer<u32>, DeviceBuffer<u32>);

/// The rope tail's gather over `q` rows at each head count of `counts`, and their bytes: head `h`'s
/// value `j` of row `t` goes from the rotated query's `(t·heads + h)·head_k + nope + j` to the
/// cache-width query's `(t·heads + h)·ROW + j`.
fn tail_gathers(
    stream: &CudaStream,
    sh: &Shape,
    counts: &[usize],
    q: usize,
) -> Result<(Vec<TailGather>, usize), GpuError> {
    let index = |v: usize| u32::try_from(v).map_err(|_| shape("a query index past u32"));
    let mut counts = counts.to_vec();
    counts.sort_unstable();
    counts.dedup();
    let (mut tables, mut bytes) = (Vec::new(), 0);
    for hd in counts {
        let (mut src, mut dst) = (Vec::new(), Vec::new());
        for slot in 0..q * hd {
            for j in 0..ROPE {
                src.push(index(slot * sh.head_k + sh.nope + j)?);
                dst.push(index(slot * ROW + j)?);
            }
        }
        let table = (
            hd,
            DeviceBuffer::from_host(stream, &src)?,
            DeviceBuffer::from_host(stream, &dst)?,
        );
        bytes += table.1.num_bytes() + table.2.num_bytes();
        tables.push(table);
    }
    Ok((tables, bytes))
}

/// The bytes [`tail_gathers`] makes at the head counts `counts`.
fn tail_gather_bytes(counts: &[usize], q: usize) -> usize {
    let mut counts = counts.to_vec();
    counts.sort_unstable();
    counts.dedup();
    counts
        .iter()
        .map(|hd| 2 * q * hd * ROPE * size_of::<u32>())
        .sum()
}

/// A chunk of layer `l`, for its per-head products.
struct Heads<'a> {
    env: &'a Env<'a>,
    l: usize,
    heads: usize,
    n: usize,
}

/// The step's per-head gemvs and its flash over a chunk's rows as columns: what they read and write
/// beside the walk's rows, which the wide form's launches do not.
struct ColHeads {
    /// The rope tail's tables ([`tail_gathers`]).
    tails: Vec<TailGather>,
    /// The turned queries; the flash's, `[q_rope | k_b · q_nope]` a head at the cache's width; its
    /// partials; its latent rows.
    q_rope: DeviceBuffer<f32>,
    q_cur: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
}

impl ColHeads {
    /// The values of `[q_rope, q_cur, part_v, part_ms, att]` over `q` rows of `heads` heads.
    fn lens(sh: &Shape, heads: usize, q: usize) -> [usize; 5] {
        let slots = q * heads;
        let (wv, wms) = window_partials_lens(slots, sh.window);
        [
            slots * sh.head_k,
            slots * ROW,
            partials_v_len(slots, sh.top_k).max(wv),
            partials_ms_len(slots, sh.top_k).max(wms),
            slots * LATENT,
        ]
    }

    /// The buffers for chunks of `q` rows at the head counts `counts`, counted in `a`.
    fn new(
        a: &mut Alloc<'_>,
        sh: &Shape,
        counts: &[usize],
        q: usize,
    ) -> Result<ColHeads, GpuError> {
        let (tails, bytes) = tail_gathers(a.stream, sh, counts, q)?;
        a.bytes += bytes;
        let [q_rope, q_cur, part_v, part_ms, att] = ColHeads::lens(sh, sh.max_heads, q);
        Ok(ColHeads {
            tails,
            q_rope: a.f(q_rope)?,
            q_cur: a.f(q_cur)?,
            part_v: a.f(part_v)?,
            part_ms: a.f(part_ms)?,
            att: a.f(att)?,
        })
    }

    /// The device bytes [`ColHeads::new`] allocates.
    fn bytes_at(sh: &Shape, counts: &[usize], q: usize) -> usize {
        let f32s: usize = ColHeads::lens(sh, sh.max_heads, q).iter().sum();
        tail_gather_bytes(counts, q) + f32s * size_of::<f32>()
    }

    /// The flash's query a head, `[q_rope | k_b · q_nope]`, into `q_cur`: the queries `q` turned by
    /// their rows' `cs`, the per-head gemv over their leading parts and the turned tails beside it.
    fn query(
        &mut self,
        c: &Heads<'_>,
        q: &DeviceBuffer<f32>,
        cs: &Window<'_, f32>,
    ) -> Result<(), GpuError> {
        let Env { gpu, w, sh, k, .. } = *c.env;
        let (stream, heads, n) = (gpu.stream(), c.heads, c.n);
        let runs = u32::try_from(heads * sh.head_k / ROPE)
            .map_err(|_| shape("a query past u32 rope runs"))?;
        gpu.elem()
            .enqueue_rope(stream, q, cs, ROPE, runs, n, &mut self.q_rope)?;
        let (qs, d) = w.q8_planes(WHAT, &names::attn_k_b(c.l))?;
        let x = win(q, 0, n, heads * sh.head_k)?;
        let mut y = win_mut(&mut self.q_cur, 0, n, heads * ROW)?;
        gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
            stream,
            Q8_0GemvHeadsMcolArgs {
                qs,
                d,
                x: &x,
                rows_per_head: LATENT,
                x_head_stride: sh.head_k,
                y_head_stride: ROW,
                y_off: ROPE,
                m: n,
                x_col_stride: heads * sh.head_k,
                y_col_stride: heads * ROW,
                y: &mut y,
            },
        )?;
        drop(y);
        let (_, src, dst) = self
            .tails
            .iter()
            .find(|g| g.0 == heads)
            .ok_or_else(|| shape(format!("no gather table of {heads} heads")))?;
        let values = n * heads * ROPE;
        k.step
            .enqueue_gather(stream, &self.q_rope, src, dst, values, &mut self.q_cur)
    }

    /// Each head's values of the attention's latent rows, into `av`.
    fn values(&self, c: &Heads<'_>, av: &mut DeviceBuffer<f32>) -> Result<(), GpuError> {
        let Env { gpu, w, sh, .. } = *c.env;
        let (heads, n) = (c.heads, c.n);
        let (qs, d) = w.q8_planes(WHAT, &names::attn_v_b(c.l))?;
        let x = win(&self.att, 0, n, heads * LATENT)?;
        let mut y = win_mut(av, 0, n, heads * sh.head_v)?;
        gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
            gpu.stream(),
            Q8_0GemvHeadsMcolArgs {
                qs,
                d,
                x: &x,
                rows_per_head: sh.head_v,
                x_head_stride: LATENT,
                y_head_stride: sh.head_v,
                y_off: 0,
                m: n,
                x_col_stride: heads * LATENT,
                y_col_stride: heads * sh.head_v,
                y: &mut y,
            },
        )
    }
}

/// The projections' kernels and the one-expert table a wide GEMM runs over.
struct Proj<'a> {
    env: Env<'a>,
    gemm: &'a GemmKernels,
    dense: &'a GemmRoute,
}

impl<'a> Proj<'a> {
    /// The projections of a chunk of `n` rows of layer `l`, the one-expert table laid first where
    /// `arms` reads it.
    fn open(
        env: &Env<'a>,
        (gemm, dense): (&'a GemmKernels, &'a mut GemmRoute),
        arms: &Arms,
        (l, n): (usize, usize),
    ) -> Result<Proj<'a>, GpuError> {
        if let Arms::Wide(_) = arms {
            gemm.enqueue_route_dense(env.gpu.stream(), n, dense, env.gpu.layer_sink(l)?)?;
        }
        Ok(Proj {
            env: *env,
            gemm,
            dense,
        })
    }

    /// The wide projections' context over `m` rows.
    fn cx(&self, m: usize) -> WideCx<'a> {
        WideCx {
            what: WHAT,
            gpu: self.env.gpu,
            w: self.env.w,
            wk: WideKernels {
                gemm: self.gemm,
                g32: Some(&self.env.k.g32),
            },
            m,
        }
    }
}

/// `y = W · x` of each of `sites` over `m` rows of `x`, each site's `usize` the values of a row of
/// its `y`.
fn project(
    pr: &Proj<'_>,
    arms: &mut Arms,
    l: usize,
    m: usize,
    x: &DeviceBuffer<f32>,
    sites: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
) -> Result<(), GpuError> {
    let gpu = pr.env.gpu;
    let wide = match arms {
        Arms::Wide(wide) => wide,
        Arms::Cols(forms, _) => {
            return project_cols((&pr.env, gpu.stream()), forms, (l, m), x, sites);
        }
    };
    let k_in = sites
        .first()
        .map(|s| s.0.k())
        .ok_or_else(|| shape("a projection of no site"))?;
    if let Some(c) = bloomery_gpu::imatrix::collector() {
        for (site, ..) in sites.iter() {
            c.feed_dense(gpu, site.name(), x, (m, k_in))?;
        }
    }
    project_wide(&pr.cx(m), (forms_of(wide, k_in)?, pr.dense), l, x, sites)
}

/// [`project`] by the step's launches over the rows as columns ([`Arms::Cols`]), on `stream` through
/// `forms`, which no launch that may run beside this one on another stream writes.
fn project_cols(
    (env, stream): (&Env<'_>, &CudaStream),
    forms: &mut ColForms,
    (l, m): (usize, usize),
    x: &DeviceBuffer<f32>,
    sites: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
) -> Result<(), GpuError> {
    let Env { gpu, w, sh, k, .. } = *env;
    let ColForms { acts, stage } = forms;
    let cx = crate::body::cx(gpu, w, k, &sh);
    // The width whose q8_1 form holds `x`: the sites of one input share it.
    let mut formed = None;
    for (s, width, y) in sites.iter_mut() {
        let key = (s.ty(), w, s.name());
        match s.reads() {
            Form::F32 | Form::Q8x32 => {
                site::gemv_on(gpu, stream, &k.g32, key, x, m, y)?;
            }
            Form::Q8x128 => {
                let act = acts.q8_1_at(WHAT, s.k(), m)?;
                let fault = gpu.layer_sink(l)?;
                if formed != Some(s.k()) {
                    gpu.enqueue_quantize_q8_1_on(stream, x, act, fault)?;
                    formed = Some(s.k());
                }
                site::kgemv_tokens_on(gpu, stream, &k.by_name, key, act, fault, stage, y)?;
            }
            Form::Q8Blocks32 => {
                for r in 0..m {
                    let xr = win(x, r, 1, s.k())?;
                    let mut yr = win_mut(y, r, 1, *width)?;
                    s.project_on(stream, &cx, acts, l, &xr, &mut yr)?;
                }
            }
        }
    }
    Ok(())
}

/// The wide forms of the width `k` among a walk's.
fn forms_of(wide: &mut [(usize, WideActs)], k: usize) -> Result<&mut WideActs, GpuError> {
    wide.iter_mut()
        .find(|a| a.0 == k)
        .map(|a| &mut a.1)
        .ok_or_else(|| shape(format!("no wide forms of width {k}")))
}

/// Copy the first `n` rows of `src`, from row `src_r0`, into the tap of `stage` of layer `l` at
/// row `dst_r0`.
fn tap(
    gpu: &Gpu,
    taps: &mut Option<Taps>,
    (l, stage): (usize, usize),
    src: (&DeviceBuffer<f32>, usize),
    (dst_r0, n, width): (usize, usize, usize),
) -> Result<(), GpuError> {
    let Some(t) = taps.as_mut() else {
        return Ok(());
    };
    let from = win(src.0, src.1, n, width)?;
    let mut to = win_mut(
        &mut t.stages[l * TAP_STAGES.len() + stage],
        dst_r0,
        n,
        width,
    )?;
    copy_row(gpu.stream(), &from, &mut to, n * width)
}

/// Copy `n` 4-byte words of `src` from word `src_at` into the tap buffer `dst` at word `dst_at`,
/// bits unchanged.
fn tap_words<T>(
    gpu: &Gpu,
    dst: &mut DeviceBuffer<f32>,
    src: &DeviceBuffer<T>,
    (src_at, dst_at, n): (usize, usize, usize),
) -> Result<(), GpuError> {
    let from = Window::<f32>::of(src, 4 * src_at, n)?;
    let mut to = WindowMut::<f32>::of_mut(dst, 4 * dst_at, n)?;
    copy_row(gpu.stream(), &from, &mut to, n)
}

/// Copy `n` words of `src` from word `at` into the front of `dst`.
fn keep_words(
    gpu: &Gpu,
    dst: &mut DeviceBuffer<u32>,
    src: &DeviceBuffer<u32>,
    (at, n): (usize, usize),
) -> Result<(), GpuError> {
    let from = Window::<f32>::of(src, 4 * at, n)?;
    let mut to = WindowMut::<f32>::of_mut(dst, 0, n)?;
    copy_row(gpu.stream(), &from, &mut to, n)
}

/// An armed draft's tap given the last row of a walk that ends at position `end`: each tapped
/// layer's list, which [`Prompt::keep_sel`] left in its store, and the head's input.
fn tap_last(
    gpu: &Gpu,
    tap: &mut DraftTap,
    stores: &[Store],
    (hidden, end): (&DeviceBuffer<f32>, u32),
) -> Result<(), GpuError> {
    for (l, store) in stores.iter().enumerate() {
        if let Store::Dsa(d) = store {
            tap.keep_list(gpu, l, (&d.list, &d.n_sel), 1)?;
        }
    }
    tap.keep_hidden(gpu, hidden, 1)?;
    tap.stand(end - 1, 1);
    Ok(())
}

/// Walk `toks` (positions `pos0 ..`) through the layers; the head runs after the last layer when
/// `last`.
fn walk(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    head: &mut Head,
    p: &mut Prompt,
    (toks, pos0): (&[u32], u32),
    last: bool,
) -> Result<(), GpuError> {
    let Body {
        sh,
        layers,
        k,
        stores,
        host,
        rope_rows,
        tap: draft,
        ..
    } = body;
    let sh = *sh;
    p.keep_sel = draft.is_some();
    let t = toks.len();
    if t == 0 || t > p.cfg.cap {
        return Err(shape(format!(
            "a walk of {t} rows in buffers of {}",
            p.cfg.cap
        )));
    }
    stage(host, p, gpu.stream(), &sh, (toks, pos0), None)?;
    let env = Env {
        gpu,
        w,
        sh,
        layers,
        k,
        rope_rows,
        pos0: Some(pos0 as usize),
    };
    let mut cur = 0usize;
    let turning = p.turning(t);
    p.turns = 0;
    for (l, layer) in layers.iter().enumerate() {
        if layer.engram.is_some() {
            for (index, rows) in chunks(t, p.cfg.q_rows).enumerate() {
                let sp = Span {
                    cur,
                    r0: rows.start,
                    index,
                    n: rows.len(),
                };
                engram(&env, p, l, sp)?;
            }
            cur ^= 1;
        }
        for (index, rows) in chunks(t, p.cfg.q_rows).enumerate() {
            let sp = Span {
                cur,
                r0: rows.start,
                index,
                n: rows.len(),
            };
            let turn = if turning {
                Turn {
                    at: rows.start,
                    primed: follows(layers, l),
                    next: Some((l, Sub::Ffn)),
                }
            } else {
                Turn::default()
            };
            attention(&env, stores, p, l, sp, turn)?;
        }
        cur ^= 1;
        for (index, rows) in chunks(t, p.cfg.ffn_rows).enumerate() {
            let sp = Span {
                cur,
                r0: rows.start,
                index,
                n: rows.len(),
            };
            let turn = Turn {
                at: 0,
                primed: turning,
                next: (turning && follows(layers, l + 1)).then_some((l + 1, Sub::Attn)),
            };
            ffn(&env, p, l, sp, turn, Experts::Stacks)?;
        }
        cur ^= 1;
    }
    if last {
        let n = sh.hidden;
        let x = win(&p.buf.hs[cur], t - 1, 1, HC * n)?;
        k.hc.enqueue_head(
            gpu.stream(),
            HeadArgs {
                x: &x,
                w: w.f32_buf(WHAT, names::OUTPUT_HC_FN)?,
                scale: w.f32_buf(WHAT, names::OUTPUT_HC_SCALE)?,
                base: w.f32_buf(WHAT, names::OUTPUT_HC_BASE)?,
                eps_norm: sh.eps,
                eps_hc: sh.hc_eps,
                n,
                m: 1,
                y: head.input_mut(),
                fault: gpu.unlabelled_sink(),
            },
        )?;
        if let Some(tp) = p.taps.as_mut() {
            copy_row(gpu.stream(), head.input(), &mut tp.head, n)?;
        }
        if let Some(d) = draft.as_mut() {
            tap_last(gpu, d, stores, (head.input(), pos0 + t as u32))?;
        }
        head.enqueue(gpu, w)?;
    }
    Ok(())
}

/// The host side of a walk: the embedding rows into the first stream buffer, every row's
/// position, live count and rope rows, the chunks' first positions, and each engram site's rows and
/// mask. A position `media` holds a row for takes that row in place of its id's embedding (widened
/// from bf16, [`widen_bf16`]) and enters the engram hash as no token, as the reference's embedding
/// input does.
fn stage(
    host: &mut HostIn,
    p: &mut Prompt,
    stream: &CudaStream,
    sh: &Shape,
    (toks, pos0): (&[u32], u32),
    media: Option<&CallRows<'_>>,
) -> Result<(), GpuError> {
    let n = sh.hidden;
    let t = toks.len();
    let q = p.cfg.q_rows;
    if let Some(m) = media
        && m.n_embd() != n
    {
        return Err(shape(format!(
            "media rows of {} values for a model of width {n}",
            m.n_embd()
        )));
    }
    let row_of = |i: usize| media.and_then(|m| m.row(pos0 + i as u32));
    // 1. The embedding rows, dequantized from the file (or a media span's row) and repeated into
    //    the four streams.
    let (ty, row_bytes) = host.embd;
    let embd = host.file.data(&names::token_embd())?;
    for (c, ids) in toks.chunks(q).enumerate() {
        let rows = &mut p.host.streams[..ids.len() * HC * n];
        for (j, (row, &token)) in rows.chunks_mut(HC * n).zip(ids).enumerate() {
            if let Some(m) = row_of(c * q + j) {
                widen_bf16(m, &mut row[..n]);
            } else {
                let at = token as usize * row_bytes;
                let src = embd
                    .get(at..at + row_bytes)
                    .ok_or_else(|| shape(format!("token {token} past the embedding's rows")))?;
                gguf::dequant_row(ty, src, &mut row[..n]).map_err(|e| GpuError::plan(WHAT, e))?;
            }
            let (first, rest) = row.split_at_mut(n);
            for c in rest.chunks_mut(n) {
                c.copy_from_slice(first);
            }
        }
        let mut dst = win_mut(&mut p.buf.hs[0], c * q, ids.len(), HC * n)?;
        dst.copy_from_host(stream, rows)?;
    }
    // 2. The positions, the live key counts and the chunks' first positions.
    let h = &mut p.host;
    h.pos.clear();
    h.pos.extend(pos0..pos0 + t as u32);
    h.keys.clear();
    h.keys.extend(pos0 + 1..=pos0 + t as u32);
    h.bases.clear();
    h.bases.extend((0..t).step_by(q).map(|r| pos0 + r as u32));
    for (dst, v) in [
        (&mut p.buf.pos, &h.pos),
        (&mut p.buf.keys, &h.keys),
        (&mut p.buf.bases, &h.bases),
    ] {
        let mut w = WindowMut::<u32>::of_mut(dst, 0, v.len())?;
        w.copy_from_host(stream, v)?;
    }
    // 3. The cos/sin rows of both rope bases.
    p.host.rope(&host.rope, (t, pos0));
    for (dst, cs) in p.buf.cs.iter_mut().zip(&p.host.cs) {
        let mut w = win_mut(dst, 0, t, ROPE)?;
        w.copy_from_host(stream, cs)?;
    }
    // 4. The engram rows: every token's hash over the history, each site's rows dequantized from
    //    the table, and the token's mask on every column.
    if let (Some((hash, hist)), Some(table)) = (host.hash.as_mut(), host.table.as_mut()) {
        let sites = p.buf.e_rows.len();
        let cols = p.cols;
        let h = &mut p.host;
        h.hash((hash, hist), (toks, pos0), media, (sites, cols))?;
        // Every site's rows in reads of at most ENGRAM_READ, in site order: each read's pages are
        // asked for together, and the next read runs while this one is decoded. The few rows of a
        // verify are one read of every site, as the step's are: a read costs its wait for the drive
        // once, whatever it holds.
        let per_site = t * cols;
        let (lay, table) = (table.lay, &mut table.read);
        let per_read = if h.ids.len() <= ENGRAM_ONE_READ {
            table.restart();
            h.ids.len()
        } else {
            h.read_ahead(table, (t, pos0), (cols, ENGRAM_READ))?;
            per_site
        };
        h.vals.resize(per_read * ENGRAM_W, 0.0);
        h.valid.resize(per_site, 0.0);
        HostRows::mask(&h.live, cols, &mut h.valid);
        let mut site = p.buf.e_rows.iter_mut().zip(&mut p.buf.e_valid);
        for ids in h.ids.chunks(per_read) {
            for (ids, vals) in ids
                .chunks(ENGRAM_READ)
                .zip(h.vals.chunks_mut(ENGRAM_READ * ENGRAM_W))
            {
                table.read_now(pos0, t, ids)?;
                let raw = table.finish()?;
                gguf::dequant_row(lay.ty(), raw, vals).map_err(|e| GpuError::plan(WHAT, e))?;
            }
            for (vals, (rows, mask)) in h.vals.chunks(per_site * ENGRAM_W).zip(site.by_ref()) {
                let mut w = win_mut(rows, 0, t, cols * ENGRAM_W)?;
                w.copy_from_host(stream, vals)?;
                let mut w = win_mut(mask, 0, t, cols)?;
                w.copy_from_host(stream, &h.valid)?;
            }
        }
    }
    Ok(())
}

/// The streams of `hs` as (input, output) for the buffer `cur` holds the input in.
fn io(hs: &mut [DeviceBuffer<f32>; 2], cur: usize) -> (&DeviceBuffer<f32>, &mut DeviceBuffer<f32>) {
    let [a, b] = hs;
    if cur == 0 { (&*a, b) } else { (&*b, a) }
}

/// Layer `l`'s engram site over the chunk `sp` (llama.cpp `build_engram`): the rows normed per row,
/// the key and value projection, the per-stream gate and the masked delta into the other buffer.
fn engram(env: &Env<'_>, p: &mut Prompt, l: usize, sp: Span) -> Result<(), GpuError> {
    let Env {
        gpu,
        w,
        sh,
        layers,
        k,
        ..
    } = *env;
    let Some((e, kv_site)) = layers[l].engram.as_ref() else {
        return Ok(());
    };
    let (stream, fault) = (gpu.stream(), gpu.layer_sink(l)?);
    let (n, hid, cols) = (sp.n, sh.hidden, p.cols);
    let Prompt {
        gemm,
        dense,
        wide,
        buf,
        taps,
        ..
    } = p;
    let wp = Proj::open(env, (&*gemm, dense), wide, (l, n))?;
    let Buf {
        hs,
        e_rows,
        e_valid,
        e_norm,
        e_kv,
        e_kn,
        e_gate,
        e_ones,
        ..
    } = buf;
    let rows = win(&e_rows[*e], sp.r0, n, cols * ENGRAM_W)?;
    let valid = win(&e_valid[*e], sp.r0, n, cols)?;
    k.engram.enqueue_rows_norm(
        stream,
        RowsArgs {
            rows: &rows,
            lookup: w.f32_buf(WHAT, &names::engram_lookup_norm(l))?,
            valid: &valid,
            eps: ENGRAM_EPS,
            width: ENGRAM_W,
            cols,
            m: n,
            out: e_norm,
            fault,
        },
    )?;
    project(
        &wp,
        wide,
        l,
        n,
        e_norm,
        &mut [(kv_site, (HC + 1) * hid, e_kv)],
    )?;
    k.engram
        .enqueue_kv_bias(stream, w.f32_buf(WHAT, &names::engram_kv_b(l))?, n, e_kv)?;
    k.engram.gate.enqueue_key_norm(
        stream,
        KeyNormArgs {
            kv: e_kv,
            gain: e_ones,
            eps: ENGRAM_EPS,
            hc: HC,
            m: n,
            kn: e_kn,
            fault,
        },
    )?;
    let (x, out) = io(hs, sp.cur);
    let xw = win(x, sp.r0, n, HC * hid)?;
    k.engram.gate.enqueue_gate(
        stream,
        GateOnlyArgs {
            x: &xw,
            kn: e_kn,
            gain: w.f32_buf(WHAT, &names::engram_gate(l))?,
            eps: ENGRAM_EPS,
            hc: HC,
            m: n,
            gate: e_gate,
            fault,
        },
    )?;
    let mut ow = win_mut(out, sp.r0, n, HC * hid)?;
    k.engram.enqueue_delta(
        stream,
        DeltaArgs {
            x: &xw,
            kv: e_kv,
            gate: e_gate,
            gamma: w.f32_buf(WHAT, &names::engram_pre_gamma(l))?,
            hc_scale: w.f32_buf(WHAT, &names::engram_hc_scale(l))?,
            valid: &valid,
            eps: ENGRAM_EPS,
            cols,
            m: n,
            out: &mut ow,
            fault,
        },
    )?;
    tap(gpu, taps, (l, ENGRAM_OUT), (&ow, 0), (sp.r0, n, HC * hid))
}

/// The identity mix's pre of sub-layer `sub` of layer `l` over the rows `sp` of the streams: the
/// gates into `mix`, the fold into `y`, and the norm `gain` of the fold into `xn`.
fn pre_norm(
    env: &Env<'_>,
    (l, sub): (usize, Sub),
    sp: Span,
    (hs, mix, y, xn): (
        &DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
    ),
    gain: &str,
) -> Result<(), GpuError> {
    let Env { gpu, w, sh, k, .. } = *env;
    let x = win(hs, sp.r0, sp.n, HC * sh.hidden)?;
    k.hc.enqueue_pre(
        gpu.stream(),
        PreArgs {
            x: &x,
            w: w.f32_buf(WHAT, &names::hc_fn(l, sub))?,
            scale: w.f32_buf(WHAT, &names::hc_scale(l, sub))?,
            base: w.f32_buf(WHAT, &names::hc_base(l, sub))?,
            eps_norm: sh.eps,
            eps_hc: sh.hc_eps,
            magnitude: sh.hc_mag,
            n: sh.hidden,
            m: sp.n,
            mix,
            y,
            fault: gpu.layer_sink(l)?,
        },
    )?;
    gpu.elem().enqueue_rms_norm(
        gpu.stream(),
        y,
        w.f32_buf(WHAT, gain)?,
        sh.eps,
        sh.hidden,
        sp.n,
        xn,
    )
}

/// The identity mix's post over the rows `sp`: the streams plus the sub-layer's output `x` times
/// the mix's post gates, into the other buffer.
fn post(
    env: &Env<'_>,
    hs: &mut [DeviceBuffer<f32>; 2],
    sp: Span,
    (x, mix): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    let Env { gpu, sh, k, .. } = *env;
    let (res, out) = io(hs, sp.cur);
    let res = win(res, sp.r0, sp.n, HC * sh.hidden)?;
    let mut out = win_mut(out, sp.r0, sp.n, HC * sh.hidden)?;
    k.hc.enqueue_post(
        gpu.stream(),
        PostArgs {
            x,
            res: &res,
            mix,
            n: sh.hidden,
            m: sp.n,
            out: &mut out,
        },
    )
}

/// The end of a sub-layer of layer `l` and the start of `next` over the rows `sp` ([`Turn`]): the
/// output `o` through the sandwich norm of gain `gain_out` and the gates `mix` into the streams, and
/// `next`'s gates and normed rows into `mix_next` and `xn`. A fault of either norm names layer `l`, also
/// where `next` is the layer after it: the launch raises into one word.
fn turn_into(
    env: &Env<'_>,
    (l, gain_out): (usize, &str),
    (to, sub): (usize, Sub),
    sp: Span,
    hs: &mut [DeviceBuffer<f32>; 2],
    (o, mix): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    (mix_next, xn): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>),
) -> Result<(), GpuError> {
    let Env { gpu, w, sh, k, .. } = *env;
    let (res, out) = io(hs, sp.cur);
    let res = win(res, sp.r0, sp.n, HC * sh.hidden)?;
    let mut out = win_mut(out, sp.r0, sp.n, HC * sh.hidden)?;
    let gain = match sub {
        Sub::Attn => names::attn_norm(to),
        Sub::Ffn => names::ffn_norm(to),
    };
    k.turn.enqueue(
        gpu.stream(),
        TurnArgs {
            o,
            gain_out: w.f32_buf(WHAT, gain_out)?,
            mix,
            res: &res,
            w: w.f32_buf(WHAT, &names::hc_fn(to, sub))?,
            scale: w.f32_buf(WHAT, &names::hc_scale(to, sub))?,
            base: w.f32_buf(WHAT, &names::hc_base(to, sub))?,
            gain: w.f32_buf(WHAT, &gain)?,
            eps_norm: sh.eps,
            eps_hc: sh.hc_eps,
            magnitude: sh.hc_mag,
            n: sh.hidden,
            m: sp.n,
            out: &mut out,
            mix_next,
            xn,
            fault: gpu.layer_sink(l)?,
        },
    )
}

/// Layer `l`'s attention sub-layer over the chunk `sp` (llama.cpp `build_attention`, then the
/// sandwich norm and the identity mix around it), from and into the sub-layers `turn` names.
fn attention(
    env: &Env<'_>,
    stores: &mut [Store],
    p: &mut Prompt,
    l: usize,
    sp: Span,
    turn: Turn,
) -> Result<(), GpuError> {
    let Env {
        gpu,
        w,
        sh,
        layers,
        k,
        rope_rows,
        pos0,
    } = *env;
    let (stream, elem) = (gpu.stream(), gpu.elem());
    let fault = gpu.layer_sink(l)?;
    let a = &layers[l];
    let (heads, n, hid) = (a.heads, sp.n, sh.hidden);
    let Prompt {
        gemm,
        cols_of,
        dense,
        wide,
        heads: per_head,
        buf,
        taps,
        hold_ring,
        keep_sel,
        held,
        turns,
        ..
    } = p;
    let wp = Proj::open(env, (&*gemm, dense), wide, (l, n))?;
    let Buf {
        hs,
        pos,
        keys,
        bases,
        iota,
        stage,
        cs,
        mix,
        xn,
        a_mix,
        a_xn,
        y,
        qa,
        qr,
        q,
        q_lat,
        segments,
        kv_a,
        kv_s,
        kvr,
        iq,
        ik,
        wi,
        iq_cols,
        wi_cols,
        av,
        g,
        gated,
        o,
        out,
        list,
        n_sel,
        scores,
        ..
    } = buf;
    // 1. The mix's fold and the norm the sub-layer reads, then every projection of the normed
    //    rows: the query's down, the key row, the output gate and a sparse layer's index key and
    //    head weights.
    let mut a_mix = win_mut(a_mix, turn.at, n, MIX)?;
    let mut a_xn = win_mut(a_xn, turn.at, n, hid)?;
    if !turn.primed {
        pre_norm(
            env,
            (l, Sub::Attn),
            sp,
            (&hs[sp.cur], &mut a_mix, y, &mut a_xn),
            &names::attn_norm(l),
        )?;
    }
    tap(gpu, taps, (l, ATTN_NORM), (&a_xn, 0), (sp.r0, n, hid))?;
    //    A verify's second stream takes the gate's, beside the chain to the heads' values.
    let mut sites: Vec<(&Site, usize, &mut DeviceBuffer<f32>)> =
        vec![(&a.q_a, sh.q_lora, qa), (&a.kv_a, ROW, kv_a)];
    let gate = (&a.gate, heads * sh.head_v, &mut *g);
    let beside = match wide.side() {
        Some(side) => {
            side.fork(|stream, forms| {
                project_cols((env, stream), forms, (l, n), &a_xn, &mut [gate])
            })?;
            true
        }
        None => {
            sites.push(gate);
            false
        }
    };
    if let Some(ix) = a.idx.as_ref() {
        sites.push((&ix.k, INDEX_HEAD, ik));
        sites.push((&ix.proj, sh.idx_heads, wi));
    }
    project(&wp, wide, l, n, &a_xn, &mut sites)?;
    drop(sites);
    // 2. The query: the down's norm (the q residual) and the up. Its rope part is turned where the
    //    attention stages it.
    elem.enqueue_rms_norm(
        stream,
        qa,
        w.f32_buf(WHAT, &names::attn_q_a_norm(l))?,
        sh.eps,
        sh.q_lora,
        n,
        qr,
    )?;
    let mut sites: Vec<(&Site, usize, &mut DeviceBuffer<f32>)> =
        vec![(&a.q_b, heads * sh.head_k, q)];
    if let Some(ix) = a.idx.as_ref() {
        sites.push((&ix.q_b, sh.idx_heads * INDEX_HEAD, iq));
    }
    project(&wp, wide, l, n, qr, &mut sites)?;
    drop(sites);
    let kind = usize::from(!a.dsa);
    let cs_rows = win(&cs[kind], sp.r0, n, ROPE)?;
    // 3. The key: the latent and the rotated part, normed, turned and appended as one f16 row
    //    `[k_rope | latent]` per row, at its position on a sparse layer and into the stage on a
    //    window layer.
    let kv_gain = w.f32_buf(WHAT, &names::attn_kv_a_norm(l))?;
    let pos_rows = winu(pos, sp.r0, n)?;
    let key_rows = winu(keys, sp.r0, n)?;
    let (at, cache): (&DeviceBuffer<u32>, &mut DeviceTensor<u16>) = match &mut stores[l] {
        Store::Dsa(d) => (&pos_rows, &mut *d.cache),
        Store::Swa { .. } => (iota, stage),
    };
    k.fused.enqueue_kv_norm_rope_append_rows(
        stream, kv_a, kv_gain, &cs_rows, at, sh.eps, LATENT, ROPE, n, kv_s, kvr, cache, fault,
    )?;
    // 4. A sparse layer's k-pool selector over the rows: the index rows appended, the pools they
    //    complete, each row's scores of its closed pools and its list of the kept pools' rows and
    //    its own pool's.
    if let (Some(ix), Store::Dsa(d)) = (a.idx.as_ref(), &mut stores[l]) {
        let (vq, vd) = w.q8_planes(WHAT, &names::indexer_compressor_value(l))?;
        let (gq, gd) = w.q8_planes(WHAT, &names::indexer_compressor_gate(l))?;
        let _ = ix;
        k.latent.enqueue_index_key_rms_append(
            stream,
            IndexKeyRmsArgs {
                rows: Rows {
                    x: ik,
                    stride: INDEX_HEAD,
                    m: n,
                },
                k_off: 0,
                gain: w.f32_buf(WHAT, &names::indexer_k_norm(l))?,
                value: IndexProj { qs: vq, d: vd },
                gate: IndexProj { qs: gq, d: gd },
                pos: &pos_rows,
                eps: sh.eps,
                ctx: sh.ctx,
                fault,
                cache: &mut d.index,
            },
        )?;
        k.latent.enqueue_index_pool_norm_rope(
            stream,
            IndexPoolRopeArgs {
                cache: &d.index,
                ape: w.f32_buf(WHAT, &names::indexer_compressor_ape(l))?,
                gain: w.f32_buf(WHAT, &names::indexer_compressor_norm(l))?,
                table: &rope_rows.table,
                n_keys: &key_rows,
                eps: sh.eps,
                ctx: sh.ctx,
                m: n,
                fault,
                pooled: &mut d.pooled,
            },
        )?;
        // The score pass reads a token a column; the projections wrote a token a row.
        cols_of.enqueue(stream, iq, n, sh.idx_heads * INDEX_HEAD, iq_cols)?;
        cols_of.enqueue(stream, wi, n, sh.idx_heads, wi_cols)?;
        k.kpool.enqueue_score_tail(
            stream,
            TailScoreArgs {
                q: iq_cols,
                w: wi_cols,
                n_keys: &key_rows,
                table: &rope_rows.table,
                pooled: &d.pooled,
                heads: sh.idx_heads,
                tokens: n,
                ctx: sh.ctx,
                keys: pos0.map_or(sh.ctx, |p| p + sp.r0 + n),
                kept: sh.kept,
                scale: weights_scale(sh.idx_heads, INDEX_HEAD),
                fault,
                scores,
            },
        )?;
        k.qsa.enqueue_topk_tail(
            stream,
            TopkTailArgs {
                n_keys: &key_rows,
                scores,
                ctx: sh.ctx,
                kept: sh.kept,
                width: sh.top_k,
                m: n,
                fault,
                list,
                n_sel,
            },
        )?;
        if *keep_sel {
            let top_k = sh.top_k;
            keep_words(gpu, &mut d.list, list, ((n - 1) * top_k, top_k))?;
            keep_words(gpu, &mut d.n_sel, n_sel, (n - 1, 1))?;
        }
        if let Some(t) = taps.as_mut() {
            let (top_k, pools) = (sh.top_k, sh.ctx.div_ceil(POOL));
            let dst = &mut t.sel[l];
            tap_words(gpu, dst, list, ((n - 1) * top_k, 0, top_k))?;
            tap_words(gpu, dst, n_sel, (n - 1, top_k, 1))?;
            tap_words(gpu, dst, scores, ((n - 1) * pools, top_k + 1, pools))?;
        }
    }
    // 5. The flash's query a head, the latent attention with a sink a head and each head's values:
    //    the attention over each row's list on a sparse layer, over the ring and the stage on a
    //    window layer, the ring taking the stage after. `filled`: the output projection ran too.
    let sinks = w.f32_buf(WHAT, &names::attn_sinks(l))?;
    let filled = match per_head {
        HeadProducts::Wide(per_head, rows) => {
            // The latent part of the flash's query a head, `k_b · q_nope`: each head's column read
            // where it lies in the query's row.
            let (qs, d) = w.q8_planes(WHAT, &names::attn_k_b(l))?;
            per_head.enqueue(
                stream,
                (rows, gemm, &k.g32),
                HeadsGemmArgs {
                    qs,
                    d,
                    heads,
                    rows_per_head: LATENT,
                    m: n,
                    x: HeadInput::Rows(HeadCols {
                        x: q,
                        stride: sh.head_k,
                        off: 0,
                    }),
                    y: match segments.as_mut() {
                        Some(s) => HeadOut::F32(&mut s.latent),
                        None => HeadOut::F16(q_lat),
                    },
                    fault,
                },
            )?;
            // The launch writes the columns the value product reads.
            let chunk = |y| ChunkRows {
                q,
                q_stride: sh.head_k,
                q_at: sh.nope,
                cs: &cs_rows,
                latent: q_lat,
                sinks,
                tokens: n,
                heads,
                kq_scale: sh.kq_scale(),
                y,
                fault,
            };
            let columns = ChunkOut::Blocks32(per_head.columns(LATENT)?);
            // A launch a gate holds runs once more for its rows in f32.
            let mut f32_rows = if held.wants((l, sp.index)) {
                Some(DeviceBuffer::zeroed(stream, n * heads * LATENT)?)
            } else {
                None
            };
            let hold = |y: &DeviceBuffer<f32>, keys: KeyRows| -> Result<HeldAttention, GpuError> {
                let rows = n * heads;
                Ok(HeldAttention {
                    layer: l,
                    chunk: sp.index,
                    tokens: n,
                    heads,
                    kq_scale: sh.kq_scale(),
                    rope: q.to_host_vec(stream)?[..rows * sh.head_k]
                        .chunks_exact(sh.head_k)
                        .flat_map(|r| r[sh.nope..sh.nope + ROPE].iter().copied())
                        .collect(),
                    cs: cs_rows.to_host_vec(stream)?,
                    latent: q_lat.to_host_vec(stream)?[..rows * LATENT]
                        .iter()
                        .map(|&v| half_to_f32(v))
                        .collect(),
                    sinks: sinks.to_host_vec(stream)?,
                    y: y.to_host_vec(stream)?[..rows * LATENT].to_vec(),
                    keys,
                })
            };
            let mut given = None;
            let mut segments = segments.as_mut();
            if let Some(s) = segments.as_mut() {
                if held.wants((l, sp.index)) {
                    return Err(shape("a walk of segments holds no attention for a gate"));
                }
                let base = winu(bases, sp.index, 1)?;
                s.run(
                    env,
                    rows,
                    chunk(columns),
                    &stores[l],
                    (list, n_sel),
                    (stage, &base),
                )?;
                if let Store::Swa { ring } = &mut stores[l]
                    && !*hold_ring
                {
                    k.flash.enqueue_kv_ring_commit(
                        stream,
                        RingCommitArgs {
                            stage,
                            base: &base,
                            tokens: n,
                            ring,
                        },
                    )?;
                }
            } else {
                match &mut stores[l] {
                    Store::Dsa(d) => {
                        let keys = || ListedKeys {
                            kv: &d.cache,
                            list,
                            counts: n_sel,
                            stride: sh.top_k,
                        };
                        k.flash_chunk
                            .enqueue_listed(stream, chunk(columns), keys())?;
                        if let Some(y) = f32_rows.as_mut() {
                            k.flash_chunk.enqueue_listed(
                                stream,
                                chunk(ChunkOut::Rows(y)),
                                keys(),
                            )?;
                            let keys = KeyRows::Listed {
                                cache: d.cache.buf().to_host_vec(stream)?,
                                list: list.to_host_vec(stream)?[..n * sh.top_k].to_vec(),
                                counts: n_sel.to_host_vec(stream)?[..n].to_vec(),
                            };
                            given = held.take(hold(y, keys)?);
                        }
                    }
                    Store::Swa { ring } => {
                        let base = winu(bases, sp.index, 1)?;
                        let keys = || WindowKeys {
                            ring,
                            stage,
                            pos: &base,
                        };
                        k.flash_chunk
                            .enqueue_window(stream, chunk(columns), keys())?;
                        if let Some(y) = f32_rows.as_mut() {
                            k.flash_chunk.enqueue_window(
                                stream,
                                chunk(ChunkOut::Rows(y)),
                                keys(),
                            )?;
                            let keys = KeyRows::Window {
                                ring: ring.buf().to_host_vec(stream)?,
                                stage: stage.buf().to_host_vec(stream)?[..n * ROW].to_vec(),
                                base: base.to_host_vec(stream)?[0],
                            };
                            given = held.take(hold(y, keys)?);
                        }
                        if !*hold_ring {
                            k.flash.enqueue_kv_ring_commit(
                                stream,
                                RingCommitArgs {
                                    stage,
                                    base: &base,
                                    tokens: n,
                                    ring,
                                },
                            )?;
                        }
                    }
                }
            }
            let given = given
                .map(|y| DeviceBuffer::from_host(stream, &y))
                .transpose()?;
            // The gate's launch writes the columns the output projection reads; a projection of
            // another form, or one whose rows an importance collector reads, takes the gated rows
            // below, through `project`.
            let (qs, d) = w.q8_planes(WHAT, &names::attn_v_b(l))?;
            per_head.enqueue(
                stream,
                (rows, gemm, &k.g32),
                HeadsGemmArgs {
                    qs,
                    d,
                    heads,
                    rows_per_head: sh.head_v,
                    m: n,
                    x: match given.as_ref().or(segments.as_deref().map(|s| &s.y)) {
                        Some(y) => HeadInput::Rows(HeadCols {
                            x: y,
                            stride: LATENT,
                            off: 0,
                        }),
                        None => HeadInput::Filled,
                    },
                    y: HeadOut::F32(av),
                    fault,
                },
            )?;
            let Arms::Wide(forms) = &mut *wide else {
                return Err(shape("a chunk's head GEMMs beside the step's projections"));
            };
            project_wide_filled(
                &wp.cx(n),
                (forms_of(forms, a.wo.k())?, wp.dense),
                l,
                |form, fault| match form {
                    OnlyForm::Blocks32(act) => k.gate_quant.enqueue(stream, (av, g), n, act, fault),
                    OnlyForm::Blocks128(act) => {
                        k.gate_quant.enqueue128(stream, (av, g), n, act, fault)
                    }
                },
                &mut [(&a.wo, hid, o)],
            )?
        }
        HeadProducts::Cols(cols) => {
            if held.wants((l, sp.index)) {
                return Err(shape(
                    "a walk of the step's launches holds no attention for a gate",
                ));
            }
            let c = Heads { env, l, heads, n };
            cols.query(&c, q, &cs_rows)?;
            let geom = FlashGeom {
                tokens: n,
                heads,
                rope_dims: ROPE,
                latent_dims: LATENT,
            };
            match &mut stores[l] {
                Store::Dsa(d) => k.flash.enqueue_flash_latent_sel_sink(
                    stream,
                    FlashSelArgs {
                        q: &cols.q_cur,
                        kv: &d.cache,
                        list,
                        counts: n_sel,
                        stride: sh.top_k,
                        kq_scale: sh.kq_scale(),
                        geom,
                        part_v: &mut cols.part_v,
                        part_ms: &mut cols.part_ms,
                        fault,
                    },
                    sinks,
                    &mut cols.att,
                )?,
                Store::Swa { ring } => {
                    let base = winu(bases, sp.index, 1)?;
                    k.flash.enqueue_flash_window(
                        stream,
                        FlashWindowArgs {
                            q: &cols.q_cur,
                            ring,
                            staged: Some(stage),
                            pos: &base,
                            sinks,
                            kq_scale: sh.kq_scale(),
                            geom,
                            part_v: &mut cols.part_v,
                            part_ms: &mut cols.part_ms,
                            y: &mut cols.att,
                        },
                    )?;
                    if !*hold_ring {
                        k.flash.enqueue_kv_ring_commit(
                            stream,
                            RingCommitArgs {
                                stage,
                                base: &base,
                                tokens: n,
                                ring,
                            },
                        )?;
                    }
                }
            }
            cols.values(&c, av)?;
            false
        }
    };
    // 6. The output gate and projection where the launches above left the values, then its sandwich
    //    norm.
    if !filled {
        if beside && let Some(side) = wide.side() {
            side.rejoin()?;
        }
        k.out_gate.enqueue_out_gate_head(
            stream,
            OutGateArgs {
                kind: OutGate::Proj,
                attn: av,
                gate: g,
                n_head: heads,
                m: n,
                fault,
                y: gated,
            },
            sh.head_v,
        )?;
        project(&wp, wide, l, n, gated, &mut [(&a.wo, hid, o)])?;
    }
    let gain_out = names::post_attention_norm(l);
    if let Some(next) = turn.next {
        *turns += 1;
        let mut mix = win_mut(mix, turn.at, n, MIX)?;
        let mut xn = win_mut(xn, turn.at, n, hid)?;
        return turn_into(
            env,
            (l, &gain_out),
            next,
            sp,
            hs,
            (o, &a_mix),
            (&mut mix, &mut xn),
        );
    }
    elem.enqueue_rms_norm(stream, o, w.f32_buf(WHAT, &gain_out)?, sh.eps, hid, n, out)?;
    tap(gpu, taps, (l, ATTN_OUT), (out, 0), (sp.r0, n, hid))?;
    post(env, hs, sp, (out, &a_mix))?;
    let (_, after) = io(hs, sp.cur);
    tap(
        gpu,
        taps,
        (l, HC_ATTN_OUT),
        (after, sp.r0),
        (sp.r0, n, HC * hid),
    )
}

/// The buffers a routed block's experts read and write: the latent rows and the routed ids, and the
/// gate's, the up's and the down's rows a slot each.
struct ExpertIo<'a> {
    lat: &'a DeviceBuffer<f32>,
    ids: &'a DeviceBuffer<u32>,
    gate: &'a mut DeviceBuffer<f32>,
    up: &'a mut DeviceBuffer<f32>,
    down: DownOut<'a>,
}

impl ExpertIo<'_> {
    /// The same buffers for one more pass over them.
    fn again(&mut self) -> ExpertIo<'_> {
        ExpertIo {
            lat: self.lat,
            ids: self.ids,
            gate: &mut *self.gate,
            up: &mut *self.up,
            down: match &mut self.down {
                DownOut::F32(y) => DownOut::F32(y),
                DownOut::Bf16(y) => DownOut::Bf16(y),
            },
        }
    }
}

/// Where a routed layer's experts lie while a unit reads them.
enum Experts<'a> {
    /// Every one in the layer's card stacks.
    Stacks,
    /// Every one on the card: some in slots of the layer's `n_card` card stacks, the rest in the
    /// segment `ring` a bulk call landed them in. `kept` is a route table of `n_card` experts.
    Landed {
        ring: &'a RingLayer,
        n_card: usize,
        kept: &'a mut GemmRoute,
    },
}

/// Layer `l`'s routed experts over `n` rows of the latent: the rows quantized into the forms the
/// stacks read, the slot table over the routed ids (through `map`, each expert's place in the
/// card's stacks or `HOST`, when the card holds a share of the layer: the host's slots get no
/// tile and their down rows stay as they were; the raw ids otherwise), the gate and up GEMMs with the
/// gate-first clamp into the down's form (one launch where the stacks allow it, `io.gate` and `io.up`
/// then unwritten) and the down GEMM, the slots' rows into `io.down`. The
/// slot sum and the rest of the block are the caller's.
fn expert_rows(
    env: &Env<'_>,
    (l, n): (usize, usize),
    (gemm, acts, table): (&GemmKernels, &mut ExpertActs, &mut GemmRoute),
    (map, stacks, clamp): (Option<&DeviceBuffer<u32>>, &[String; 3], f32),
    io: ExpertIo<'_>,
) -> Result<(), GpuError> {
    let Env { w, sh, .. } = *env;
    let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
    let blk = st.block(sh.expert_ff, sh.latent)?;
    quantize_latent(env, (l, n), acts, io.lat)?;
    block_rows(env, (l, n), (gemm, acts, table), (map, &blk, clamp), io)
}

/// [`expert_rows`] over a layer whose experts lie in two places ([`Experts::Landed`]): a pass over
/// the slots of the experts in the card's stacks, then one over the segment's, each leaving the other's
/// down rows as they are. A slot's rows are the ones a pass over whole stacks writes: a GEMM's row reads
/// its expert's weights and its own input alone.
fn landed_rows(
    env: &Env<'_>,
    (l, n): (usize, usize),
    (gemm, acts, segment, kept): (
        &GemmKernels,
        &mut ExpertActs,
        &mut GemmRoute,
        &mut GemmRoute,
    ),
    (ring, n_card, stacks, clamp): (&RingLayer, usize, &[String; 3], f32),
    mut io: ExpertIo<'_>,
) -> Result<(), GpuError> {
    let Env { gpu, w, sh, .. } = *env;
    let (ff, latent) = (sh.expert_ff, sh.latent);
    let st = LegStacks::of(w, stacks.each_ref().map(String::as_str))?;
    let blk = st.block(ff, latent)?;
    quantize_latent(env, (l, n), acts, io.lat)?;
    ring.with_kept(gpu.context(), N_EXPERT, |map| {
        let with = (gemm, &mut *acts, kept);
        block_rows(env, (l, n), with, (Some(map), &blk, clamp), io.again())
    })?;
    let widths = (ff, latent, N_EXPERT);
    ring.with_segment(gpu.context(), (&st, n_card), widths, |blk, map| {
        let with = (gemm, &mut *acts, &mut *segment);
        block_rows(env, (l, n), with, (Some(map), blk, clamp), io.again())
    })
}

/// The latent rows in the forms the layers' expert stacks read.
fn quantize_latent(
    env: &Env<'_>,
    (l, n): (usize, usize),
    acts: &mut ExpertActs,
    lat: &DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let Env { gpu, k, .. } = *env;
    let fault = gpu.layer_sink(l)?;
    if let Some(x) = acts.x128.as_mut() {
        gpu.enqueue_quantize_gemm(lat, n, x, fault)?;
    }
    if let Some(x) = acts.x32.as_mut() {
        k.g32
            .enqueue_quantize_gemm32(gpu.stream(), lat, n, x, fault)?;
    }
    Ok(())
}

/// The slot table of `io`'s ids through `map` and the block `blk` over it, from the rows
/// [`quantize_latent`] left.
fn block_rows(
    env: &Env<'_>,
    (l, n): (usize, usize),
    (gemm, acts, table): (&GemmKernels, &mut ExpertActs, &mut GemmRoute),
    (map, blk, clamp): (Option<&DeviceBuffer<u32>>, &RouteBlock<'_>, f32),
    io: ExpertIo<'_>,
) -> Result<(), GpuError> {
    let Env { gpu, k, .. } = *env;
    let (stream, fault) = (gpu.stream(), gpu.layer_sink(l)?);
    let n_slots = n * N_USED;
    match map {
        None => gemm.enqueue_route(stream, io.ids, n_slots, table, fault)?,
        Some(map) => k
            .g32
            .enqueue_route_remap(stream, io.ids, map, n_slots, table, fault)?,
    }
    let rule = Act::SwigluGateClamp { limit: clamp };
    if blk.fuses()
        && let (Some(x), Some(h)) = (acts.x128.as_ref(), acts.h128.as_mut())
    {
        return blk.enqueue_fused(
            gpu,
            (&k.gate_up, gemm),
            (table, N_USED),
            (x, h, io.down),
            rule,
            fault,
        );
    }
    let DownOut::F32(y) = io.down else {
        return Err(GpuError::shape(
            "gpu-hy4 batch",
            "BF16 down rows of a block the fused launch does not read",
        ));
    };
    blk.enqueue_rule(
        gpu,
        (Some(gemm), &k.g32),
        (table, N_USED),
        n_slots,
        (
            RouteIo {
                x128: acts.x128.as_ref(),
                x32: acts.x32.as_ref(),
                g: io.gate,
                u: io.up,
                h128: acts.h128.as_mut(),
                h32: acts.h32.as_mut(),
                y,
            },
            rule,
        ),
        fault,
    )
}

/// Layer `l`'s feed-forward sub-layer over the unit `sp`: the dense SiLU block, or the routed
/// block through the latent pair plus the shared SiLU expert; then the sandwich norm and the
/// identity mix around it, from and into the sub-layers `turn` names (a unit's rows start at 0). `at`:
/// where a routed layer's experts lie; a dense layer reads it not.
fn ffn(
    env: &Env<'_>,
    p: &mut Prompt,
    l: usize,
    sp: Span,
    turn: Turn,
    at: Experts<'_>,
) -> Result<(), GpuError> {
    let Env {
        gpu,
        w,
        sh,
        layers,
        k,
        ..
    } = *env;
    let (stream, elem) = (gpu.stream(), gpu.elem());
    let fault = gpu.layer_sink(l)?;
    let (n, hid) = (sp.n, sh.hidden);
    let Prompt {
        gemm,
        slots,
        dense,
        experts,
        wide,
        acts,
        buf,
        taps,
        turns,
        ..
    } = p;
    let wp = Proj::open(env, (&*gemm, dense), wide, (l, n))?;
    let Buf {
        hs,
        mix,
        xn,
        a_mix,
        a_xn,
        y,
        out,
        fg,
        fu,
        fa,
        lat,
        routed,
        lat_up,
        shared,
        f,
        probs,
        ids,
        weights,
        gate_rows,
        up_rows,
        down_rows,
        down_half,
        ..
    } = buf;
    if !turn.primed {
        pre_norm(
            env,
            (l, Sub::Ffn),
            sp,
            (&hs[sp.cur], mix, y, xn),
            &names::ffn_norm(l),
        )?;
    }
    tap(gpu, taps, (l, FFN_NORM), (xn, 0), (sp.r0, n, hid))?;
    match &layers[l].ffn {
        Ffn::Dense(glu) => {
            project(
                &wp,
                wide,
                l,
                n,
                xn,
                &mut [(&glu.gate, glu.ff, fg), (&glu.up, glu.ff, fu)],
            )?;
            elem.enqueue_swiglu(stream, fg, fu, n * glu.ff, fa)?;
            project(&wp, wide, l, n, fa, &mut [(&glu.down, hid, f)])?;
        }
        Ffn::Routed {
            down_lat,
            up_lat,
            stacks,
            shared: glu,
            clamp,
        } => {
            // The router over the unit's rows, the latent down and the shared expert's gate and
            // up on the same quantization of them.
            let r = RouteIn {
                w: w.f32_tensor(WHAT, &names::ffn_gate_inp(l))?,
                bias: Some(w.f32_buf(WHAT, &names::exp_probs_b(l))?),
                scale: sh.weights_scale,
                fault,
            };
            k.router.route_rows(
                (stream, gpu, &k.g32),
                xn,
                &r,
                n,
                RoutedRows {
                    probs,
                    logits: None,
                    ids,
                    weights,
                },
            )?;
            if let Some(t) = taps.as_mut() {
                tap_words(gpu, &mut t.picks[l], ids, (0, sp.r0 * N_USED, n * N_USED))?;
            }
            project(
                &wp,
                wide,
                l,
                n,
                xn,
                &mut [
                    (down_lat, sh.latent, lat),
                    (&glu.gate, glu.ff, fg),
                    (&glu.up, glu.ff, fu),
                ],
            )?;
            // The experts: one grouped GEMM over the unit's slots, or one a place they lie in.
            let half = down_half.len() > 1;
            let io = ExpertIo {
                lat: &*lat,
                ids: &*ids,
                gate: gate_rows,
                up: up_rows,
                down: if half {
                    DownOut::Bf16(&mut *down_half)
                } else {
                    DownOut::F32(&mut *down_rows)
                },
            };
            match at {
                Experts::Stacks => expert_rows(
                    env,
                    (l, n),
                    (&*gemm, &mut *acts, &mut *experts),
                    (None, stacks, *clamp),
                    io,
                )?,
                Experts::Landed { ring, n_card, kept } => landed_rows(
                    env,
                    (l, n),
                    (&*gemm, &mut *acts, &mut *experts, kept),
                    (ring, n_card, stacks, *clamp),
                    io,
                )?,
            }
            macro_rules! acc {
                ($down:expr) => {
                    CardAcc {
                        down: $down,
                        w: weights,
                        sel: ids,
                        n: sh.latent,
                        m: n,
                        n_card: N_EXPERT,
                        n_used: N_USED,
                        w_pitch: N_USED,
                        fault,
                    }
                };
            }
            if half {
                slots.enqueue_card_acc_bf16(stream, &acc!(&*down_half), routed)?;
            } else {
                slots.enqueue_card_acc(stream, &acc!(&*down_rows), routed)?;
            }
            project(&wp, wide, l, n, routed, &mut [(up_lat, hid, lat_up)])?;
            elem.enqueue_swiglu(stream, fg, fu, n * glu.ff, fa)?;
            project(&wp, wide, l, n, fa, &mut [(&glu.down, hid, shared)])?;
            elem.enqueue_add(stream, lat_up, shared, n * hid, f)?;
        }
    }
    let gain_out = names::post_ffw_norm(l);
    if let Some(next) = turn.next {
        *turns += 1;
        return turn_into(env, (l, &gain_out), next, sp, hs, (f, mix), (a_mix, a_xn));
    }
    elem.enqueue_rms_norm(stream, f, w.f32_buf(WHAT, &gain_out)?, sh.eps, hid, n, out)?;
    tap(gpu, taps, (l, FFN_OUT), (out, 0), (sp.r0, n, hid))?;
    post(env, hs, sp, (out, mix))?;
    let (_, after) = io(hs, sp.cur);
    tap(gpu, taps, (l, L_OUT), (after, sp.r0), (sp.r0, n, HC * hid))
}

/// The prompt `tokens` through `model` from its position as one batch: the stores, the engram
/// history and the position stand where `tokens.len()` decode steps leave them, and the return is
/// the greedy id after the last row (its logits are the model's, [`GpuModel::logits`]). A call of
/// more rows than [`Cfg::cap`] runs in walks of that many. A position the stores do not stand at,
/// a context the rows pass and a fault are refused by name; a call that fails part-way leaves the
/// stores to a reset.
pub fn prompt(model: &mut GpuModel<Body>, p: &mut Prompt, tokens: &[u32]) -> Result<u32, GpuError> {
    const CALL: &str = "hy4::batch::prompt";
    let call = PassCall::new(CALL, tokens)?;
    let cap = p.cfg.cap;
    let token = call.held(model, cap, |gpu, w, body, head, u| {
        walk(gpu, w, body, head, p, (u.ids, u.at), u.last)
    })?;
    token.ok_or_else(|| GpuError::shape(CALL, "a prompt pass that read no token"))
}
