//! The prompt batch: a prompt fed in units of at most [`T_MAX`] positions ([`prefill`]), which leaves
//! what as many steps leave in everything a later step reads: the cache rows of both walks, the index
//! keys and the last position's logits.
//!
//! The unit walk is the common one ([`bloomery_gpu_deepseek41::prompt_walk`]) over the trunk's visits: its layer is a visit, whose
//! stored layer names the weights, the routed block and the host service, so a looped layer's experts are
//! routed and served once a visit. This file holds the attention over a unit's rows and the loop's edges:
//! - every row's cache row and index key are appended before any list or attention of the visit, so a row
//!   sees the unit's rows below it;
//! - a full layer's lists are kept for the visits that read them. The second walk reads a list of the
//!   first after the layers between wrote theirs, so each list a later walk joins has a buffer of its
//!   own ([`ListSlots`]), and the others share one;
//! - a walk runs its units in turn at every layer ([`prompt_walk::group_sets`]), so what a later layer
//!   reads of a unit is the unit's own ([`UnitState`]): its words, its lists of both walks, and the rows and damp
//!   values the loop's walk started from. The other rows live inside one layer's attention, and the
//!   units share them ([`Rows`]). A unit's rows of a ring are read before the next unit's go in, so the
//!   ring of one unit serves a group;
//! - the second walk's rows go to the ring at [`Ring::row`], which keeps a window behind the widest
//!   unit's first row, and its lists are joined for all of the unit's rows at once;
//! - the attention runs over [`ATTN_ROWS`] rows a launch and the indexer over [`IDX_CHUNK`].
//!
//! The plan's reserve holds the units of the group it was priced for ([`place::configure_group`]).
//!
//! [`Ring::row`]: bloomery_gpu::ring_list::Ring::row

use bloomery_gpu::arch::hybrid::{Site, WideCx, project_wide, wide_acts_at};
use bloomery_gpu::checkpoint::prompt_marked;
use bloomery_gpu::damp_gate::{DampEnterArgs, DampExitArgs};
use bloomery_gpu::flash::{
    FlashGeom, FlashMergeSelArgs, FlashSelArgs, partials_ms_len, partials_v_len,
};
use bloomery_gpu::gemm::{GemmKernels, GemmRoute};
use bloomery_gpu::head::Head;
use bloomery_gpu::head_up::{HeadCols, HeadUp};
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu::index_key::IndexKeyInputArgs;
use bloomery_gpu::indexer::{IndexerArgs, IndexerScratch};
use bloomery_gpu::model::refuse_reserve_past;
use bloomery_gpu::q8f32::Q8_0GemvHeadsMcolArgs;
use bloomery_gpu::ring_list::RingListArgs;
use bloomery_gpu::rope_table::{Direction, RopeTable};
use bloomery_gpu::site::{WideActs, WideKernels};
use bloomery_gpu::token_major::TokenMajor;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, FaultSink, Gpu, GpuError, KvStage, Pitched, dtod_2d, stage_pays};
use bloomery_gpu_deepseek41::prompt_walk::{self, Batch, BatchAttention, UnitRows};
use bloomery_gpu_deepseek41::span::{span, span_mut};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::glm_loop::place;
use models::Visit;
use runtime::layer::{FfnKind, Layer as LayerKind};

use crate::attn::{Kernels, LayerStore};
use crate::body::{Body, GlmLoopModel, LoopParts, Shape};
use crate::collect;
use crate::rooms::{fit_segment, give_back_cut};
use crate::taps::Taps;
use crate::tensors::{Idx, Layer};

const WHAT: &str = "glm_loop prefill";

/// The most positions a unit holds: the plan's prompt rows, one host union call's columns.
pub const T_MAX: usize = place::PROMPT_ROWS;
const _: () = assert!(T_MAX <= model::moe::UNION_MAX_COLS);

/// Rows an indexer launch scores, and rows an attention launch reads.
const IDX_CHUNK: usize = place::IDX_CHUNK;
const ATTN_ROWS: usize = place::ATTN_ROWS;
// A chunk's rows past the unit's stay inside its buffers.
const _: () = assert!(T_MAX.is_multiple_of(IDX_CHUNK));
/// Columns of one per-head q8_0 launch: the launcher's most.
const MCOL: usize = 8;
const _: () = assert!(ATTN_ROWS <= MCOL);

fn missing(what: &'static str) -> GpuError {
    GpuError::State {
        what: WHAT,
        missing: what,
    }
}

/// Which list buffer each stored layer that runs an indexer writes: one of its own where a later walk
/// joins its list, else buffer 0, whose list is read only until the next such layer writes it.
struct ListSlots {
    of: Vec<usize>,
    count: usize,
}

impl ListSlots {
    fn new(layers: usize, listers: &[usize], joins: &[bool]) -> ListSlots {
        let (mut of, mut count) = (vec![0; layers], 1);
        for (&lister, _) in listers.iter().zip(joins).filter(|(_, joins)| **joins) {
            of[lister] = count;
            count += 1;
        }
        ListSlots { of, count }
    }
}

/// The attention's rows of the unit at hand and, past them, of one launch over a part of it.
struct Rows {
    xn: DeviceBuffer<f32>,
    qa: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    q_rope: DeviceBuffer<f32>,
    /// The flash rows, `[q_rope | absorbed]` a head.
    q_cur: DeviceBuffer<f32>,
    kv_a: DeviceBuffer<f32>,
    kv_s: DeviceBuffer<f32>,
    kvr: DeviceBuffer<f32>,
    qi: DeviceBuffer<f32>,
    wi: DeviceBuffer<f32>,
    kidx: DeviceBuffer<f32>,
    av: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    /// An indexer launch's queries and head weights, a token per column.
    qi_cols: DeviceBuffer<f32>,
    wi_cols: DeviceBuffer<f32>,
    /// A sub-block's latent outputs and flash partials.
    att: DeviceBuffer<f32>,
    /// `att` as a stack of the heads reads it ([`Shape::head_stacks`]).
    v_cols: Option<HeadCols>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
}

/// The unit's words, a cell a row: its live count with the list's width after the last, the rows its
/// first-walk list holds, its row of the ring, and its rope row with the row's bits.
struct Words {
    seen: DeviceBuffer<u32>,
    listed: DeviceBuffer<u32>,
    ring_row: DeviceBuffer<u32>,
    cs: DeviceBuffer<f32>,
    cs_bits: DeviceBuffer<u32>,
}

/// The host side of [`Words`]; each copy completes before the staging returns.
#[derive(Default)]
struct HostWords {
    seen: Vec<u32>,
    listed: Vec<u32>,
    ring_row: Vec<u32>,
    cs: Vec<f32>,
    cs_bits: Vec<u32>,
}

/// What a unit of a group holds from one layer of the walk to a later one.
struct UnitState {
    /// The unit's first position.
    at: usize,
    words: Words,
    /// The unit's first-walk lists by [`ListSlots`], `[T_MAX × top_k]` each.
    lists: Vec<DeviceBuffer<u32>>,
    /// The second walk's list and the rows it holds: made at a visit that joins, read by the visits after
    /// it up to the next.
    joined: DeviceBuffer<u32>,
    live: DeviceBuffer<u32>,
    /// The rows a walk of the loop started from, and the walk's damp values.
    kept: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
}

impl UnitState {
    fn new(stream: &CudaStream, sh: &Shape, lists: usize) -> Result<UnitState, GpuError> {
        Ok(UnitState {
            at: 0,
            words: Words::new(stream, sh)?,
            lists: (0..lists)
                .map(|_| DeviceBuffer::zeroed(stream, T_MAX * sh.top_k))
                .collect::<Result<_, _>>()?,
            joined: DeviceBuffer::zeroed(stream, T_MAX * sh.joined())?,
            live: DeviceBuffer::zeroed(stream, T_MAX)?,
            kept: DeviceBuffer::zeroed(stream, T_MAX * sh.hidden)?,
            beta: DeviceBuffer::zeroed(stream, T_MAX)?,
        })
    }

    fn bytes(&self) -> usize {
        self.words.bytes()
            + self
                .lists
                .iter()
                .map(DeviceBuffer::num_bytes)
                .sum::<usize>()
            + self.joined.num_bytes()
            + self.live.num_bytes()
            + self.kept.num_bytes()
            + self.beta.num_bytes()
    }
}

/// The prompt batch's buffers beyond the walk's units. Made once, so that a prompt allocates nothing.
pub(crate) struct Prefill {
    rows: Rows,
    /// The units of a group, in the walk's order.
    units: Vec<UnitState>,
    host: HostWords,
    slots: ListSlots,
    /// The projections' quantized inputs, by width.
    wide: Vec<(usize, WideActs)>,
    gemm: GemmKernels,
    transpose: TokenMajor,
    route: GemmRoute,
    /// The scores of [`IDX_CHUNK`] rows over the context, on the plan's position rows.
    scores: IndexerScratch,
}

impl Rows {
    fn new(stream: &CudaStream, sh: &Shape) -> Result<Rows, GpuError> {
        let z = |n: usize| -> Result<DeviceBuffer<f32>, GpuError> {
            Ok(DeviceBuffer::zeroed(stream, n)?)
        };
        let (t, row, queries) = (T_MAX, sh.latent + sh.rope, sh.heads * sh.head_k);
        let (index, q_rows) = (sh.idx_heads * sh.idx_d, ATTN_ROWS * sh.heads);
        Ok(Rows {
            xn: z(t * sh.hidden)?,
            qa: z(t * sh.q_lora)?,
            qr: z(t * sh.q_lora)?,
            q: z(t * queries)?,
            q_rope: z(t * queries)?,
            q_cur: z(t * sh.heads * row)?,
            kv_a: z(t * row)?,
            kv_s: z(t * row)?,
            kvr: z(t * row)?,
            qi: z(t * index)?,
            wi: z(t * sh.idx_heads)?,
            kidx: z(t * sh.idx_d)?,
            av: z(t * sh.heads * sh.head_v)?,
            out: z(t * sh.hidden)?,
            qi_cols: z(IDX_CHUNK * index)?,
            wi_cols: z(IDX_CHUNK * sh.idx_heads)?,
            att: z(q_rows * sh.latent)?,
            v_cols: sh.head_cols(stream, ATTN_ROWS)?,
            part_v: z(partials_v_len(q_rows, sh.joined()))?,
            part_ms: z(partials_ms_len(q_rows, sh.joined()))?,
        })
    }

    fn bytes(&self) -> usize {
        [
            &self.xn,
            &self.qa,
            &self.qr,
            &self.q,
            &self.q_rope,
            &self.q_cur,
            &self.kv_a,
            &self.kv_s,
            &self.kvr,
            &self.qi,
            &self.wi,
            &self.kidx,
            &self.av,
            &self.out,
            &self.qi_cols,
            &self.wi_cols,
            &self.att,
            &self.part_v,
            &self.part_ms,
        ]
        .into_iter()
        .map(DeviceBuffer::num_bytes)
        .sum::<usize>()
            + self.v_cols.as_ref().map_or(0, HeadCols::device_bytes)
    }
}

impl Words {
    fn new(stream: &CudaStream, sh: &Shape) -> Result<Words, GpuError> {
        let z = |n: usize| DeviceBuffer::zeroed(stream, n);
        Ok(Words {
            seen: z(T_MAX + 1)?,
            listed: z(T_MAX)?,
            ring_row: z(T_MAX)?,
            cs: DeviceBuffer::zeroed(stream, T_MAX * sh.rope)?,
            cs_bits: z(T_MAX * sh.rope)?,
        })
    }

    fn bytes(&self) -> usize {
        [&self.seen, &self.listed, &self.ring_row, &self.cs_bits]
            .into_iter()
            .map(DeviceBuffer::num_bytes)
            .sum::<usize>()
            + self.cs.num_bytes()
    }
}

impl Prefill {
    /// The buffers of a group of one unit over `layers`' sites. Load-time only.
    pub(crate) fn new(
        gpu: &Gpu,
        sh: &Shape,
        layers: &[Layer],
        (listers, joins): (&[usize], &[bool]),
    ) -> Result<Prefill, GpuError> {
        let stream = gpu.stream();
        let mut widths: Vec<usize> = layers.iter().flat_map(Layer::sites).map(Site::k).collect();
        widths.sort_unstable();
        widths.dedup();
        let wide = widths
            .into_iter()
            .map(|k| {
                let sites = layers.iter().flat_map(Layer::sites);
                Ok((k, wide_acts_at(stream, sites, (T_MAX, k))?))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let slots = ListSlots::new(layers.len(), listers, joins);
        Ok(Prefill {
            rows: Rows::new(stream, sh)?,
            units: vec![UnitState::new(stream, sh, slots.count)?],
            host: HostWords::default(),
            slots,
            wide,
            gemm: GemmKernels::load(gpu.context())?,
            transpose: TokenMajor::load(gpu.context())?,
            route: GemmRoute::new(stream, T_MAX, 1)?,
            scores: IndexerScratch::new(stream, IDX_CHUNK, sh.ctx)?,
        })
    }

    /// The units a group of `group` lacks made here, between calls; whether any was.
    fn set_group(&mut self, gpu: &Gpu, sh: &Shape, group: usize) -> Result<bool, GpuError> {
        let (have, sets) = (self.units.len(), prompt_walk::group_sets(group));
        for _ in have..sets {
            let unit = UnitState::new(gpu.stream(), sh, self.slots.count)?;
            self.units.push(unit);
        }
        Ok(sets > have)
    }

    /// The device bytes the plan's prompt reserve holds.
    fn bytes(&self) -> usize {
        self.rows.bytes()
            + self.units.iter().map(UnitState::bytes).sum::<usize>()
            + self.wide.iter().map(|w| w.1.bytes()).sum::<usize>()
            + self.route.bytes()
    }

    /// The device bytes of the indexer's scratch, sized by the context: the plan's scratch and
    /// position rows hold it.
    pub(crate) fn scratch_bytes(&self) -> usize {
        self.scores.device_bytes()
    }
}

impl Body {
    /// The prompt batch's device bytes: the attention's, the walk's unit and the routed block's.
    #[must_use]
    pub fn prompt_bytes(&self) -> usize {
        self.prefill.bytes() + self.units.bytes() + self.ffn.batch_bytes()
    }

    /// Refused by name when they pass the plan's reserve.
    pub(crate) fn check_prompt_reserve(&self, reserve: u64) -> Result<(), GpuError> {
        refuse_reserve_past(
            WHAT,
            "prompt batch buffers",
            reserve,
            self.prompt_bytes() as u64,
            "attention rows, each unit's words, lists and rows, and the routed block's batch, for the \
             group `place::configure_group` prices before the plan",
        )
    }
}

/// Set the units a prompt walk runs to groups of `g` (`BLOOMERY_PREFILL_GROUP`), between calls: the units
/// it lacks are made here. Returns whether it made any.
///
/// # Errors
/// By name: a group outside the lever's range, and units past the plan's prompt reserve.
pub fn set_prefill_group(m: &mut GlmLoopModel, g: usize) -> Result<bool, GpuError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let sh = body.sh;
    let walk = body.units.set_group(gpu, sh.hidden, g)?;
    let own = body.prefill.set_group(gpu, &sh, g)?;
    body.check_prompt_reserve(body.prompt_reserve)?;
    Ok(walk || own)
}

/// Feed `ids` to `m` from its position in units and return the greedy token after the last.
///
/// # Errors
/// By name: no id, ids past the context, and a fault of a unit.
pub fn prompt(m: &mut GlmLoopModel, ids: &[u32]) -> Result<u32, GpuError> {
    let pass = |gpu: &Gpu, w: &Weights, body: &mut Body, head: &mut Head, at: u32| {
        prefill(gpu, w, body, head, ids, at)
    };
    m.run_rows(ids.len(), WHAT, pass)?
        .ok_or_else(|| missing("the head's token after the prompt"))
}

/// A session's prompt call: [`prompt`] over the segments between the call's checkpoints
/// ([`prompt_marked`]), each segment one residency pass ([`prompt_pass`]), without which a load that
/// streams its host experts refuses the call. The cache's rows are fitted a segment at a time, ahead of its
/// pass, so a call that ends too deep for whole layers still streams them up to there; what a cut left of a
/// longer sequence is given back first.
///
/// # Errors
/// As [`prompt`]'s, and a checkpoint or a residency boundary that failed.
pub fn prompt_call(m: &mut GlmLoopModel, ids: &[u32]) -> Result<u32, GpuError> {
    give_back_cut(m, ids.len())?;
    prompt_marked(m, ids, |m, seg| {
        fit_segment(m, seg.len())?;
        prompt_pass(m, |m| prompt(m, seg))
    })
}

/// Feed `ids` from position `at` in units of up to [`T_MAX`] positions, a group of them a walk, and
/// enqueue the head after the last: the pass `GpuModel::run_rows` runs, returning whether the head was
/// enqueued (always, on success). Refused by name before anything runs: no id, and ids past the stores'
/// positions. A group waits for its launches and reads the fault word at its end, so a fault ends the
/// call before the next.
pub fn prefill(
    gpu: &Gpu,
    w: &Weights,
    body: &mut Body,
    head: &mut Head,
    ids: &[u32],
    at: u32,
) -> Result<bool, GpuError> {
    let sh = body.sh;
    body.apply_cut(gpu.stream())?;
    body.fence(at.saturating_add(ids.len() as u32))?;
    // A session's call is fitted already ([`prompt_call`]). Ahead of the batch, which borrows experts'
    // slots the residency machine then frees no page of.
    body.fit(at as usize, ids.len())?;
    if let Some(stage) = &mut body.stage {
        stage.close();
    }
    let mut attention = Attention {
        gpu,
        w,
        sh,
        visits: &body.visits,
        listers: &body.listers,
        joins: &body.joins,
        kinds: &body.kinds,
        layers: &body.layers,
        stores: &mut body.stores,
        stage: body.stage.as_mut(),
        looped: &body.looped,
        k: &body.k,
        table: &body.table,
        p: &mut body.prefill,
        taps: body.unit_taps.as_mut(),
    };
    let mut batch = Batch {
        gpu,
        w,
        bufs: &mut body.units,
        attention: &mut attention,
        ffn: &mut body.ffn,
        hybrid: &mut body.shell.hybrid,
        embed: &body.embed,
        head,
        taps: None,
        embd: sh.hidden,
        ctx: sh.ctx,
        layers: body.visits.len(),
    };
    let mut end = at;
    let headed = batch.prompt(ids, &mut end);
    // A call that failed part of the way may have written rows up to its end.
    body.written = body.written.max(at.saturating_add(ids.len() as u32));
    headed
}

/// The attention over a unit's rows, a layer of the walk a visit.
struct Attention<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    sh: Shape,
    visits: &'a [Visit],
    listers: &'a [usize],
    joins: &'a [bool],
    kinds: &'a [LayerKind],
    layers: &'a [Layer],
    stores: &'a mut [LayerStore],
    /// The card copy the units read a layer's rows from where pages of them lie on the host.
    stage: Option<&'a mut KvStage<u16>>,
    looped: &'a LoopParts,
    k: &'a Kernels,
    table: &'a RopeTable,
    p: &'a mut Prefill,
    taps: Option<&'a mut Taps>,
}

impl BatchAttention for Attention<'_> {
    fn stored(&self, k: usize) -> usize {
        self.visits[k].layer as usize
    }

    fn ffn(&self, k: usize) -> FfnKind {
        self.kinds[self.stored(k)].ffn
    }

    /// The unit's words. The rows of the last indexer launch past the unit's see no position, so they
    /// score and pick nothing.
    fn stage(&mut self, u: usize, at: u32, m: usize) -> Result<(), GpuError> {
        let units = self.p.units.len();
        if u >= units || m == 0 || m > T_MAX {
            return Err(GpuError::shape(
                WHAT,
                format!("unit {u} of {m} rows: {units} units a walk, of 1 to {T_MAX} rows"),
            ));
        }
        self.p.units[u].at = at as usize;
        let (sh, h, words) = (&self.sh, &mut self.p.host, &mut self.p.units[u].words);
        let top_k = sh.top_k as u32;
        for v in [&mut h.seen, &mut h.listed, &mut h.ring_row, &mut h.cs_bits] {
            v.clear();
        }
        h.cs.clear();
        for (t, pos) in (at..).take(T_MAX).enumerate() {
            let seen = if t < m { pos + 1 } else { 0 };
            h.seen.push(seen);
            h.listed.push(seen.min(top_k));
            h.ring_row.push(sh.ring.row(pos));
            if t < m {
                self.table.push(pos, Direction::Forward, &mut h.cs);
            }
        }
        h.seen.push(top_k);
        h.cs_bits.extend(h.cs.iter().map(|v| v.to_bits()));
        let stream = self.gpu.stream();
        words.seen.copy_from_host(stream, &h.seen)?;
        words.listed.copy_from_host(stream, &h.listed)?;
        words.ring_row.copy_from_host(stream, &h.ring_row)?;
        let cells = m * sh.rope;
        span_mut(WHAT, &mut words.cs, 0, cells)?.copy_from_host(stream, &h.cs)?;
        span_mut(WHAT, &mut words.cs_bits, 0, cells)?.copy_from_host(stream, &h.cs_bits)?;
        Ok(())
    }

    fn attend(&mut self, k: usize, u: usize, m: usize, io: UnitRows<'_>) -> Result<(), GpuError> {
        let (v, stream) = (self.visits[k], self.gpu.stream());
        let (l, lister) = (v.layer as usize, self.listers[k]);
        let fault = self.gpu.layer_sink(l)?;
        let table = self.gpu.unlabelled_sink();
        self.p
            .gemm
            .enqueue_route_dense(stream, m, &mut self.p.route, table)?;
        if l == self.looped.layers.start {
            self.enter(v, (u, m), io.x)?;
        }
        let a = &self.layers[l];
        let idx = a.idx.as_ref().filter(|_| v.pass == 0);
        self.project(a, l, idx, m, io.x)?;
        let first = v.pass == 0;
        self.append(a, l, (first, u, m), io.pos, fault)?;
        let staged = self.staged(k, u, m)?;
        if let Some(idx) = idx {
            self.list(idx, l, (u, m), io.pos, fault)?;
            if let Some(taps) = self.taps.as_deref_mut() {
                let lists = &self.p.units[u].lists[self.p.slots.of[l]];
                taps.list(stream, (k, m * self.sh.top_k), lists)?;
            }
        }
        if self.joins[k] {
            self.join(lister, (u, m), io.pos)?;
        }
        self.absorb(a, (u, m))?;
        self.flash(a, l, (first, lister), (u, m), staged, fault)?;
        self.output(a, l, m)?;
        let cells = m * self.sh.hidden;
        let elem = self.gpu.elem();
        elem.enqueue_add(stream, io.x, &self.p.rows.out, cells, io.x1)?;
        match self.taps.as_deref_mut() {
            Some(taps) => taps.block_in(stream, (k, m, self.sh.hidden), io.x1),
            None => Ok(()),
        }
    }

    /// The visit's rows tapped, and the walk committed after its last visit.
    fn left(
        &mut self,
        k: usize,
        u: usize,
        m: usize,
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (v, n, stream) = (self.visits[k], self.sh.hidden, self.gpu.stream());
        if let Some(taps) = self.taps.as_deref_mut() {
            taps.visit(stream, (k, m, n), x, None)?;
        }
        if v.layer as usize + 1 != self.looped.layers.end {
            return Ok(());
        }
        let UnitState { kept, beta, .. } = &self.p.units[u];
        let kept = DampExitArgs {
            x: kept,
            beta,
            n,
            m,
        };
        self.looped.damp.enqueue_exit(stream, kept, x)?;
        match self.taps.as_deref_mut() {
            Some(taps) => taps.exit(stream, (v.pass as usize, m, n), (beta, x)),
            None => Ok(()),
        }
    }

    fn routed(&mut self, k: usize, m: usize, ids: &DeviceBuffer<u32>) -> Result<(), GpuError> {
        match self.taps.as_deref_mut() {
            Some(taps) => taps.picks(self.gpu.stream(), (k, m), ids),
            None => Ok(()),
        }
    }
}

impl Attention<'_> {
    /// The rows a walk starts from kept and their damp values made, ahead of the walk's first visit.
    fn enter(
        &mut self,
        v: Visit,
        (u, m): (usize, usize),
        h: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let gate = &self.looped.gates[v.pass as usize];
        let unit = &mut self.p.units[u];
        let args = DampEnterArgs {
            h,
            w: self.w.f32_buf(WHAT, &gate.w)?,
            b: gate.b,
            n: self.sh.hidden,
            m,
            fault: self.gpu.layer_sink(v.layer as usize)?,
            x: &mut unit.kept,
            beta: &mut unit.beta,
        };
        self.looped.damp.enqueue_enter(self.gpu.stream(), args)
    }

    /// The normed input's projections, the normed query latent and its heads, each input in one
    /// quantization a width.
    fn project(
        &mut self,
        a: &Layer,
        l: usize,
        idx: Option<&Idx>,
        m: usize,
        x: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, w, sh) = (self.gpu, self.w, self.sh);
        let (stream, elem) = (gpu.stream(), gpu.elem());
        let Prefill {
            rows: b,
            wide,
            gemm,
            route,
            ..
        } = &mut *self.p;
        let cx = wide_cx(gpu, w, self.k, gemm, m);
        let gain = w.f32_buf(WHAT, &a.attn_norm)?;
        elem.enqueue_rms_norm(stream, x, gain, sh.eps, sh.hidden, m, &mut b.xn)?;
        let row = sh.latent + sh.rope;
        let mut outs = vec![(&a.q_a, sh.q_lora, &mut b.qa), (&a.kv_a, row, &mut b.kv_a)];
        if let Some(i) = idx {
            outs.push((&i.k, sh.idx_d, &mut b.kidx));
            outs.push((&i.proj, sh.idx_heads, &mut b.wi));
        }
        wide_sites(&cx, (wide, route), l, &b.xn, &mut outs)?;
        let gain = w.f32_buf(WHAT, &a.q_a_norm)?;
        elem.enqueue_rms_norm(stream, &b.qa, gain, sh.eps, sh.q_lora, m, &mut b.qr)?;
        let mut outs = vec![(&a.q_b, sh.heads * sh.head_k, &mut b.q)];
        if let Some(i) = idx {
            outs.push((&i.q_b, sh.idx_heads * sh.idx_d, &mut b.qi));
        }
        wide_sites(&cx, (wide, route), l, &b.qr, &mut outs)
    }

    /// Every row's projected latent normed and its rope part turned, stored at the row's position on
    /// the first walk and at its row of the ring on the second.
    fn append(
        &mut self,
        a: &Layer,
        l: usize,
        (first, u, m): (bool, usize, usize),
        pos: &DeviceBuffer<u32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (sh, b, words) = (&self.sh, &mut self.p.rows, &self.p.units[u].words);
        self.k.fused.enqueue_kv_norm_rope_append_fmt(
            self.gpu.stream(),
            &b.kv_a,
            self.w.f32_buf(WHAT, &a.kv_a_norm)?,
            &words.cs,
            if first { pos } else { &words.ring_row },
            sh.eps,
            sh.latent,
            sh.rope,
            m,
            &mut b.kv_s,
            &mut b.kvr,
            &mut self.stores[l].latent,
            fault,
            sh.kv,
        )
    }

    /// Whether unit `u`'s rows read visit `k`'s store from the card copy: where pages of it lie on the host
    /// and the unit's lists name more rows than the copy brings over. The copy then holds every row they
    /// name: the positions through the unit's end, and on the second walk the ring.
    fn staged(&mut self, k: usize, u: usize, m: usize) -> Result<bool, GpuError> {
        let (v, sh, at) = (self.visits[k], &self.sh, self.p.units[u].at);
        let store = &self.stores[v.layer as usize].latent;
        let Some(stage) = self.stage.as_deref_mut() else {
            return Ok(false);
        };
        let (end, ring) = (at + m, sh.ctx..store.rows());
        let first = v.pass == 0;
        let (listed, live) = if first {
            (sh.top_k, end)
        } else {
            (sh.joined(), end + ring.len())
        };
        if stage.holds(k) {
            // The rows this unit's append wrote.
            let wrote = if first { at..end } else { ring };
            stage.load(store, wrote)?;
            return Ok(true);
        }
        let pays = stage_pays(store, live, m * listed);
        if pays && first {
            stage.open(k, store, std::slice::from_ref(&(0..end)))?;
        } else if pays {
            stage.open(k, store, &[0..end, ring])?;
        }
        Ok(pays)
    }

    /// Every row's index key stored at its position, then each row's list of the positions up to its
    /// own that it scores highest, [`IDX_CHUNK`] rows a launch.
    fn list(
        &mut self,
        idx: &Idx,
        l: usize,
        (u, m): (usize, usize),
        pos: &DeviceBuffer<u32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (stream, sh) = (self.gpu.stream(), self.sh);
        let p = &mut *self.p;
        let UnitState { words, lists, .. } = &mut p.units[u];
        let b = &mut p.rows;
        let store = self.stores[l]
            .index
            .as_mut()
            .ok_or_else(|| missing("a full layer's index store"))?;
        self.k.index_key.enqueue_index_key_input(
            stream,
            IndexKeyInputArgs {
                x: &b.kidx,
                gain: self.w.f32_buf(WHAT, &idx.k_norm_w)?,
                bias: self.w.f32_buf(WHAT, &idx.k_norm_b)?,
                pos,
                cs: &words.cs,
                eps: sh.idx_eps,
                n_dims: sh.rope,
                m,
                cache: &mut store.keys,
                fault,
            },
        )?;
        let lists = &mut lists[p.slots.of[l]];
        let index = sh.idx_heads * sh.idx_d;
        for c0 in (0..m).step_by(IDX_CHUNK) {
            // The indexer reads a token per column, and the projections write a token per row.
            let q = span(WHAT, &b.qi, c0 * index, IDX_CHUNK * index)?;
            p.transpose
                .enqueue(stream, &q, IDX_CHUNK, index, &mut b.qi_cols)?;
            let heads = span(WHAT, &b.wi, c0 * sh.idx_heads, IDX_CHUNK * sh.idx_heads)?;
            p.transpose
                .enqueue(stream, &heads, IDX_CHUNK, sh.idx_heads, &mut b.wi_cols)?;
            let mut list = span_mut(WHAT, lists, c0 * sh.top_k, IDX_CHUNK * sh.top_k)?;
            let args = IndexerArgs {
                q: &b.qi_cols,
                w: &b.wi_cols,
                ints: &words.seen,
                n_vis_at: c0,
                top_k_at: T_MAX,
                tables: &words.cs_bits,
                rope_at: c0 * sh.rope,
                rope_stride: sh.rope,
                keys: &store.keys,
                tokens: IDX_CHUNK,
                scratch: &mut p.scores,
                list: &mut list,
                stride: sh.top_k,
            };
            self.k.indexer.enqueue(stream, args)?;
        }
        Ok(())
    }

    /// The second walk's lists: `lister`'s of the first, each joined with its row's window of the ring.
    fn join(
        &mut self,
        lister: usize,
        (u, m): (usize, usize),
        pos: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let (sh, p) = (&self.sh, &mut *self.p);
        let unit = &mut p.units[u];
        self.looped.ring.enqueue(
            self.gpu.stream(),
            RingListArgs {
                list: &unit.lists[p.slots.of[lister]],
                counts: &unit.words.listed,
                pos,
                m,
                top_k: sh.top_k,
                window: sh.window,
                ring: sh.ring,
                fault: self.gpu.layer_sink(lister)?,
                out: &mut unit.joined,
                live: &mut unit.live,
            },
        )
    }

    /// The flash rows: each head's roped tail, then its unrotated values absorbed into the latent.
    fn absorb(&mut self, a: &Layer, (u, m): (usize, usize)) -> Result<(), GpuError> {
        let (gpu, sh) = (self.gpu, self.sh);
        let stream = gpu.stream();
        let (b, words) = (&mut self.p.rows, &self.p.units[u].words);
        let (queries, row) = (sh.heads * sh.head_k, sh.latent + sh.rope);
        let vectors = (queries / sh.rope) as u32;
        gpu.elem()
            .enqueue_rope(stream, &b.q, &words.cs, sh.rope, vectors, m, &mut b.q_rope)?;
        let (qs, d) = self.w.q8_planes(WHAT, &a.k_b)?;
        for c0 in (0..m).step_by(MCOL) {
            let n = MCOL.min(m - c0);
            let x = span(WHAT, &b.q, c0 * queries, n * queries)?;
            let cells = sh.heads * row;
            let mut y = span_mut(WHAT, &mut b.q_cur, c0 * cells, n * cells)?;
            gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
                stream,
                Q8_0GemvHeadsMcolArgs {
                    qs,
                    d,
                    x: &x,
                    rows_per_head: sh.latent,
                    x_head_stride: sh.head_k,
                    y_head_stride: row,
                    y_off: sh.rope,
                    m: n,
                    x_col_stride: queries,
                    y_col_stride: cells,
                    y: &mut y,
                },
            )?;
        }
        let word = size_of::<f32>();
        dtod_2d(
            stream,
            (&b.q_rope, (sh.head_k - sh.rope) * word),
            (&mut b.q_cur, 0),
            Pitched {
                width: sh.rope * word,
                rows: m * sh.heads,
                dev_pitch: sh.head_k * word,
                host_pitch: row * word,
            },
        )
    }

    /// The latent attention of each row over the cache rows its list names, and each head's latent
    /// output up-projected to its values, [`ATTN_ROWS`] rows a launch.
    fn flash(
        &mut self,
        a: &Layer,
        l: usize,
        (first, lister): (bool, usize),
        (u, m): (usize, usize),
        staged: bool,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (gpu, sh) = (self.gpu, self.sh);
        let stream = gpu.stream();
        let kv: &DeviceTensor<u16> = match self.stage.as_deref().filter(|_| staged) {
            Some(stage) => stage,
            None => &self.stores[l].latent,
        };
        let p = &mut *self.p;
        let (b, unit) = (&mut p.rows, &p.units[u]);
        let (lists, counts, stride) = if first {
            let lists = &unit.lists[p.slots.of[lister]];
            (lists, &unit.words.listed, sh.top_k)
        } else {
            (&unit.joined, &unit.live, sh.joined())
        };
        let q_row = sh.heads * (sh.latent + sh.rope);
        let values = sh.heads * sh.head_v;
        for s0 in (0..m).step_by(ATTN_ROWS) {
            let n = ATTN_ROWS.min(m - s0);
            let q = span(WHAT, &b.q_cur, s0 * q_row, n * q_row)?;
            let list = span(WHAT, lists, s0 * stride, n * stride)?;
            let counts = span(WHAT, counts, s0, n)?;
            self.k.flash.enqueue_flash_latent_mma_sel_fmt(
                stream,
                FlashSelArgs {
                    q: &q,
                    kv,
                    list: &list,
                    counts: &counts,
                    stride,
                    kq_scale: 1.0 / (sh.head_k as f32).sqrt(),
                    geom: FlashGeom {
                        tokens: n,
                        heads: sh.heads,
                        rope_dims: sh.rope,
                        latent_dims: sh.latent,
                    },
                    part_v: &mut b.part_v,
                    part_ms: &mut b.part_ms,
                    fault,
                },
                sh.kv,
            )?;
            self.k.flash.enqueue_flash_merge_sel(
                stream,
                FlashMergeSelArgs {
                    counts: &counts,
                    stride,
                    tokens: n,
                    heads: sh.heads,
                    latent_dims: sh.latent,
                    part_v: &b.part_v,
                    part_ms: &b.part_ms,
                    y: &mut b.att,
                },
            )?;
            let mut y = span_mut(WHAT, &mut b.av, s0 * values, n * values)?;
            let planes = match &a.v_b {
                HeadUp::Planes(name) => name,
                HeadUp::Sel(stack) => {
                    self.k.stack_up(
                        (gpu, self.w, &sh),
                        (stack, l),
                        (&b.att, n, b.v_cols.as_mut()),
                        fault,
                        &mut y,
                    )?;
                    continue;
                }
            };
            let (qs, d) = self.w.q8_planes(WHAT, planes)?;
            gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
                stream,
                Q8_0GemvHeadsMcolArgs {
                    qs,
                    d,
                    x: &b.att,
                    rows_per_head: sh.head_v,
                    x_head_stride: sh.latent,
                    y_head_stride: sh.head_v,
                    y_off: 0,
                    m: n,
                    x_col_stride: sh.heads * sh.latent,
                    y_col_stride: values,
                    y: &mut y,
                },
            )?;
        }
        Ok(())
    }

    /// The heads' values projected to the attention's output.
    fn output(&mut self, a: &Layer, l: usize, m: usize) -> Result<(), GpuError> {
        let Prefill {
            rows: b,
            wide,
            gemm,
            route,
            ..
        } = &mut *self.p;
        let cx = wide_cx(self.gpu, self.w, self.k, gemm, m);
        let mut outs = [(&a.o, self.sh.hidden, &mut b.out)];
        wide_sites(&cx, (wide, route), l, &b.av, &mut outs)
    }
}

fn wide_cx<'a>(
    gpu: &'a Gpu,
    w: &'a Weights,
    k: &'a Kernels,
    gemm: &'a GemmKernels,
    m: usize,
) -> WideCx<'a> {
    WideCx {
        what: WHAT,
        gpu,
        w,
        wk: WideKernels {
            gemm,
            g32: Some(&k.g32),
        },
        m,
    }
}

/// `y = W · x` of every site of `outs`, which read the same rows `x`, the rows fed to the collector
/// under each site's name.
fn wide_sites(
    cx: &WideCx<'_>,
    (wide, route): (&mut [(usize, WideActs)], &GemmRoute),
    l: usize,
    x: &DeviceBuffer<f32>,
    outs: &mut [(&Site, usize, &mut DeviceBuffer<f32>)],
) -> Result<(), GpuError> {
    for (site, ..) in outs.iter() {
        collect::site(cx.gpu, site, x, cx.m)?;
    }
    let k = outs.first().map_or(0, |o| o.0.k());
    let acts = wide
        .iter_mut()
        .find(|w| w.0 == k)
        .ok_or_else(|| GpuError::shape(WHAT, format!("no wide forms of width {k}")))?;
    project_wide(cx, (&mut acts.1, route), l, x, outs)
}
