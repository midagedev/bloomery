//! Mistral 5's prompt as large chunks, layer by layer, its off-card experts split between the
//! copy lane and the host by the pass's own routing ([`bloomery_gpu::host::bulk`],
//! [`bloomery_gpu::host::bulk_share`]).
//!
//! A pass takes thousands of rows as a few chunks ([`runtime::bulk`]). Every chunk goes through
//! block `b` before any goes through block `b + 1`, so an off-card expert crosses the link at most
//! once a pass. On an `E` block the chunks run their fronts and mixers first, the routing on its
//! way to the host meanwhile; then the experts the card holds, over every chunk; then the hottest of
//! the others as their copies land; then, chunk by chunk, the join with what the host summed. An
//! expert no row reaches costs nothing. The experts are MXFP4 blocks, on the MXFP8 tile, or
//! i-quants, on the grouped GEMM.
//!
//! A chunk keeps its carry between blocks ([`Carry`]) and its routed rows inside one ([`Routed`]);
//! the scratch ([`BulkRows`]) is one chunk's. They and the copies' ring lie in the stage card's
//! tail expert slots, lent for the call ([`BulkHost`]): the experts of those slots are copied like
//! the host's, the next `E` block's always ahead of its routing, and are copied back behind the
//! call's last launch, which the next pass waits for, not the call's first id.
//!
//! A copy that fails is the call's error, whatever the card did on its bytes: the split of the next
//! `E` block and the call's end ask the lane once they have waited for the launches that read it,
//! and the end clears a fault those bytes raised ([`BulkLane::end_pass`]). The loan is given back
//! as after any call, so a reset and the prompt again run on whole experts.
//!
//! The recurrent and cache states move exactly as the small passes move them (every chunk's rows
//! in order inside a block), so the next step, pass or cut finds the state it would have found.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use bloomery_gpu::card_slots::CardSlotKernels;
use bloomery_gpu::gemm::{BulkKernels, GEMM_MAX_SLOTS, GemmRoute};
use bloomery_gpu::head::Head;
use bloomery_gpu::host::bulk::{
    BulkCfg, BulkHost, BulkLane, BulkStats, HeldFailure, Loan, LoanLayer, LoanStep, Ring, Rooms,
    Segment,
};
use bloomery_gpu::host::bulk_share::{BulkShare, ShareShape, ShareStats, copy_of};
use bloomery_gpu::host::placed::PlacedHost;
use bloomery_gpu::host::slots::{HOST, Slot};
use bloomery_gpu::host::swap::SwapSource;
use bloomery_gpu::joined::WideSites;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, PinnedStage, Window, is_card_oom};
use cuda_core::DeviceBuffer;
use gguf::GgmlType;
use model::arch::mistral5::names;
use runtime::bulk::{BulkLimits, BulkPass, passes};
use runtime::xsplit::Constants;

use super::Body;
use crate::block::Program;
use crate::block::bulk::{BulkCx, BulkRows, BulkWidths, Carry, Routed, Streamed};
use crate::lin::Lin;
use crate::mixer::WordsAt;
use crate::mixer::bulk::ChunkWords;
use crate::moe::{N_EXPERT, N_USED};

const WHAT: &str = "mistral5 bulk prompt";

/// Rows of a full pass's chunk.
const CHUNK: usize = 4032;

/// The bulk prompt's limits on this family: a chunk's routed slots fill one route table, five
/// chunks of 4,032 rows fill a pass, chunks are cut at multiples of 192 rows (10 slots a row: whole
/// tiles of 64 slots), and the shortest pass is where the copies its rows need still end under the
/// small passes.
pub const BULK_LIMITS: BulkLimits = BulkLimits {
    chunk_rows: GEMM_MAX_SLOTS / N_USED,
    pass_rows: 5 * CHUNK,
    grain: 192,
    least: 768,
};

/// Slots a row the union's slabs have room for: a chunk routes 10 a row, the host takes the
/// coldest of them ([`HostRun::widen_union`]).
///
/// [`HostRun::widen_union`]: bloomery_gpu::host::run::HostRun::widen_union
const SHARE_SLOTS: usize = 2;

/// The bytes of the Nano's expert in MXFP4, which [`SHARE_PRICES`] and [`PART`] are stated for, and
/// its weights.
const NANO_EXPERT: usize = 3_342_336;
const NANO_WEIGHTS: usize = 2 * 768 * 4096;

/// What the split of a pass's host experts prices them at. [derived] the lane's 27.9 GB/s; a host
/// expert's 3.34 MB beside the lane's three passes over the same DRAM, 60 us, or 6.8 us a row at
/// its two products' 6.3 M weights. The card's own products run under the copies, so they weigh
/// nothing here.
const SHARE_PRICES: Constants = Constants {
    lane_b_per_us: 27_900.0,
    host_us_per_col: 6.8,
    host_us_fixed: 60.0,
    card_us_fixed: 0.0,
    card_us_per_col: 0.0,
    union_burst_share: 0.0,
    card_tail_us: 0.0,
    expert_b: 0,
    experts: N_EXPERT,
    top_k: N_USED,
};

/// [`SHARE_PRICES`] for experts of `expert` bytes and `weights` weights: what the host reads of an expert grows with its
/// bytes, what it multiplies a row with its weights, whatever the file spends on one.
fn share_prices(expert: usize, weights: usize) -> Constants {
    let x = expert as f64 / NANO_EXPERT as f64;
    let w = weights as f64 / NANO_WEIGHTS as f64;
    Constants {
        host_us_per_col: SHARE_PRICES.host_us_per_col * w,
        host_us_fixed: SHARE_PRICES.host_us_fixed * x,
        ..SHARE_PRICES
    }
}

/// The most experts a copy holds, the bytes it holds at most, and the copies the ring holds: a block's experts pass in
/// parts, each read by every chunk as soon as it has landed. The bytes are 64 of the Nano's experts (3.34 MB each); of the
/// Flash's (11.70 MB) a copy holds 18, or the ring alone would borrow 2.2 GB.
const PART: usize = 64;
const PART_BYTES: usize = PART * NANO_EXPERT;
const PARTS: usize = 3;

/// Experts of `expert` bytes a copy holds, two at least: a lone expert is copied as two ([`copy_of`]), so a copy's room
/// holds two.
fn part_of(expert: usize) -> usize {
    (PART_BYTES / expert.max(1)).clamp(2, PART)
}

/// Why a load runs no bulk pass where its stacks lend less than the pass borrows.
const NO_ROOM: &str = "too few experts on the card to lend a pass its room";

/// The limits to try where the card's experts cannot lend `l` its room: a pass of one chunk fewer while it takes more
/// than one, then a chunk, and so the pass, `grain` rows shorter, down to the least pass worth running. A chunk is the
/// rows [`runtime::bulk::passes`] cuts, `chunk_rows` in whole grains. `None` where the next chunk would be shorter than
/// the least pass: the load runs no bulk pass.
fn narrower(l: BulkLimits) -> Option<BulkLimits> {
    let grain = l.grain.clamp(1, l.chunk_rows.max(1));
    let chunk = l.chunk_rows / grain * grain;
    if l.pass_rows > chunk {
        let pass_rows = (l.pass_rows - 1) / chunk * chunk;
        return Some(BulkLimits { pass_rows, ..l });
    }
    let next = chunk.checked_sub(grain)?;
    (next >= l.least).then_some(BulkLimits {
        chunk_rows: next,
        pass_rows: next,
        ..l
    })
}

/// The alignment slack of a room's views, past what their own counts hold.
const SLACK: usize = 64 * 256;

/// The bulk prompt's kernels and buffers; the lane and the loan are the placed side's
/// ([`BulkHost`]).
pub(crate) struct Bulk {
    limits: BulkLimits,
    /// The most experts a copy holds ([`part_of`]).
    part: usize,
    widths: BulkWidths,
    tile: BulkKernels,
    lin: Lin,
    slot_places: CardSlotKernels,
    /// The types of each block's routed stacks ([`Body::expert_tys`]).
    tys: Vec<Option<[GgmlType; 2]>>,
    route: GemmRoute,
    words: DeviceBuffer<u32>,
    words_host: PinnedStage<u32>,
    /// Maps of [`N_EXPERT`] places: the residents' of each block, then each lent copy's.
    places: DeviceBuffer<u32>,
    places_host: PinnedStage<u32>,
    /// A chunk's embedding rows, pinned: one a chunk, so a lookup never waits for the card.
    embed_host: Vec<PinnedStage<f32>>,
    share: BulkShare,
    /// The copies a gate has failing, let go behind their block's last one
    /// ([`Body::hold_bulk_failures`]).
    held: Option<Arc<HeldFailure>>,
}

/// One copy of experts under the loan: the slot map says card, so nobody else serves them.
struct Lent {
    block: usize,
    ids: Vec<u32>,
}

/// The call's ring and the lent experts' copies: every pass runs `items` once, in order, each
/// block's ahead of its routing.
struct Feed {
    items: Vec<Lent>,
    /// The pass's `E` blocks, in order.
    blocks: Vec<usize>,
    ring: Ring,
    /// Copies the call makes, copies queued, copies read, and copies read by the end of the pass
    /// that runs: past it a block's next copies are the next pass's.
    total: usize,
    next: usize,
    at: usize,
    pass_end: usize,
}

impl Feed {
    /// The next pass reads `items` from their first again.
    fn begin(&mut self) {
        self.pass_end += self.items.len();
    }

    /// The next copy the pass reads, if it is block `b`'s: its place in `items`.
    fn of(&self, b: usize) -> Option<usize> {
        let i = (self.at < self.pass_end).then(|| self.at % self.items.len())?;
        (self.items[i].block == b).then_some(i)
    }

    /// Queue the next copy.
    fn push(&mut self, lane: &mut BulkLane) -> Result<(), GpuError> {
        let s = &self.items[self.next % self.items.len()];
        self.ring.push(lane, s.block, &s.ids)?;
        self.next += 1;
        Ok(())
    }

    /// The `E` block routed after `b`, the next pass's first after the last.
    fn follows(blocks: &[usize], b: Option<usize>) -> Option<usize> {
        let next = blocks.iter().find(|&&x| b.is_none_or(|b| x > b));
        next.or(blocks.first()).copied()
    }

    /// Queue the copies of the `E` block after `b` that the ring has room for. A block further on
    /// waits: the split of a block between them reads the ring's front as its own copy.
    fn ahead(&mut self, lane: &mut BulkLane, b: Option<usize>) -> Result<(), GpuError> {
        if self.at == self.total {
            return Ok(());
        }
        let b = match Self::follows(&self.blocks, b) {
            Some(next) if self.items[self.at % self.items.len()].block == next => next,
            _ => return Ok(()),
        };
        while self.next < self.total
            && self.ring.free()
            && self.items[self.next % self.items.len()].block == b
            && self.next < self.at + self.items.len()
        {
            self.push(lane)?;
        }
        Ok(())
    }
}

/// A call's views of the lent room.
struct Views {
    carries: Vec<Carry>,
    routed: Vec<Routed>,
    rows: BulkRows,
}

/// One block of a pass, as its launches read it: the chunks' rows and what every one shares.
struct Block<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    tile: &'a BulkKernels,
    lin: &'a Lin,
    slot_places: &'a CardSlotKernels,
    prog: &'a Program,
    b: usize,
    /// The types of the block's routed stacks, up and down.
    tys: [GgmlType; 2],
    /// Rows a chunk, in order.
    rows: &'a [usize],
}

impl Block<'_> {
    fn cx(&self, m: usize) -> Result<BulkCx<'_>, GpuError> {
        Ok(BulkCx {
            gpu: self.gpu,
            w: self.w,
            tile: self.tile,
            lin: self.lin,
            places: self.slot_places,
            b: self.b,
            m,
            fault: self.gpu.layer_sink(self.b)?,
        })
    }

    /// The experts the call leaves on the card, over every chunk's slots.
    fn residents(
        &self,
        v: &mut Views,
        route: &mut GemmRoute,
        places: &DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let n = self.prog.n_card(self.b);
        for (&m, routed) in self.rows.iter().zip(&mut v.routed).filter(|_| n > 0) {
            let rows = (&mut v.rows, routed);
            self.prog
                .bulk_residents(&self.cx(m)?, rows, route, (places, n))?;
        }
        Ok(())
    }

    /// The `n` experts of a landed copy, over every chunk's slots.
    fn copied(
        &self,
        v: &mut Views,
        route: &mut GemmRoute,
        (seg, places, n): (&Segment, &DeviceBuffer<u32>, usize),
    ) -> Result<(), GpuError> {
        let s = Streamed {
            up: seg.stack(self.b, 0)?,
            down: seg.stack(self.b, 1)?,
            tys: self.tys,
            places,
            n,
        };
        for (&m, routed) in self.rows.iter().zip(&mut v.routed) {
            let rows = (&mut v.rows, routed);
            self.prog.bulk_streamed(&self.cx(m)?, rows, route, &s)?;
        }
        Ok(())
    }
}

impl Bulk {
    /// The kernels and buffers for passes under `limits`, and the lane and loan they run on.
    /// Why not, where the card has no bulk kernels, the load runs no residency machine (whose
    /// source the lane reads and whose stacks the loan borrows), or the stacks cannot lend the
    /// room. Load-time only.
    fn new(
        gpu: &Gpu,
        w: &Weights,
        body: &Body,
        placed: &PlacedHost,
        (limits, part): (BulkLimits, Option<usize>),
    ) -> Result<Result<(Bulk, BulkHost), &'static str>, GpuError> {
        let blocks = body.walk.len();
        let Some(tile) = BulkKernels::load(gpu.context())? else {
            return Ok(Err("the card has no MXFP8 tile"));
        };
        let Some(source) = placed.shell.glue.source_shared() else {
            return Ok(Err("no residency machine to borrow slots from"));
        };
        if source.converts() {
            return Ok(Err("the card converts the experts the host stages"));
        }
        let paged = |b: usize| (0..N_EXPERT as u32).any(|id| source.paged(b, id));
        if (0..blocks).filter(|&b| body.walk[b].moe).any(paged) {
            return Ok(Err("experts paged on the drive"));
        }
        // A routed table takes no stack of one expert ([`GemmRoute::over_experts`]).
        if (0..blocks).any(|b| body.walk[b].moe && body.prog.n_card(b) == 1) {
            return Ok(Err("a block with one card expert"));
        }
        if !body.prog.bulk_runs(w, &body.expert_tys) {
            return Ok(Err(
                "a block's experts are neither MXFP4 file blocks nor the grouped GEMM's i-quants",
            ));
        }
        if part.is_some_and(|p| p < 2) {
            return Err(GpuError::shape(
                WHAT,
                "copies of fewer than two experts: a lone expert is copied as two",
            ));
        }
        if limits.chunk_rows == 0 || limits.chunk_rows * N_USED > GEMM_MAX_SLOTS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "chunks of {} rows of {N_USED} slots: a row or more, at most {GEMM_MAX_SLOTS} \
                     slots",
                    limits.chunk_rows
                ),
            ));
        }
        let widths = (body.prog).bulk_widths(w, body.mixers.bulk_widths(), &body.expert_tys);
        let drafted = body.draft.as_ref().and_then(|d| d.lin().wide().cloned());
        let wide = match (body.prog.lin().wide().cloned(), drafted) {
            (Some(trunk), Some(draft)) => Some(trunk.and(draft)),
            (trunk, draft) => trunk.or(draft),
        };
        let widest = BulkPass::of(limits.pass_rows, &limits);
        let lenders: Vec<LoanLayer> = (0..blocks)
            .filter(|&b| body.walk[b].moe && body.prog.n_card(b) > 0)
            .map(|b| LoanLayer {
                layer: b,
                stacks: [names::FFN_UP_EXPS, names::FFN_DOWN_EXPS]
                    .map(|s| names::block_tensor(b, s))
                    .to_vec(),
            })
            .collect();
        let expert = expert_bytes(body, |b| source.part_bytes(b));
        let part = part.unwrap_or_else(|| part_of(expert));
        let need = need(
            body,
            |b| source.part_bytes(b),
            (part, &widest),
            (&widths, wide.as_ref()),
        )?;
        let loan = Loan::new(gpu.stream(), w, &lenders, |l| source.part_bytes(l), need)?;
        let Some(loan) = loan else {
            return Ok(Err(NO_ROOM));
        };
        let lane = BulkLane::new(
            gpu.context(),
            source as Arc<dyn SwapSource>,
            blocks,
            BulkCfg::default(),
        )?;
        let mut host = BulkHost::new(gpu.context(), lane, loan)?;
        let share = ShareShape {
            hidden: body.prog.latent(),
            used: N_USED,
            experts: N_EXPERT,
            part,
        };
        let stream = gpu.stream();
        let words = WordsAt {
            cap: limits.pass_rows,
        }
        .total();
        let maps = blocks * (1 + N_EXPERT.div_ceil(part)) * N_EXPERT;
        let bulk = Bulk {
            limits,
            part,
            widths,
            tile,
            lin: Lin::lent(gpu, wide, limits.chunk_rows)?,
            slot_places: CardSlotKernels::load(gpu.context())?,
            tys: body.expert_tys.clone(),
            route: GemmRoute::new(stream, limits.chunk_rows * N_USED, N_EXPERT)?,
            words: DeviceBuffer::zeroed(stream, words)?,
            words_host: PinnedStage::new(gpu.context(), words)?,
            places: DeviceBuffer::zeroed(stream, maps)?,
            places_host: PinnedStage::new(gpu.context(), maps)?,
            embed_host: (0..widest.chunks())
                .map(|_| PinnedStage::new(gpu.context(), limits.chunk_rows * body.dim))
                .collect::<Result<Vec<_>, _>>()?,
            share: BulkShare::new(
                gpu,
                &mut host.lane,
                share,
                share_prices(expert, 2 * widths.latent * widths.expert_ff),
                (limits.chunk_rows, widest.chunks()),
            )?,
            held: None,
        };
        Ok(Ok((bulk, host)))
    }

    /// Card bytes held between calls: none of them the loan's.
    fn bytes(&self) -> usize {
        self.words.num_bytes() + self.places.num_bytes() + self.route.bytes() + self.share.bytes()
    }

    fn words_at(&self) -> WordsAt {
        WordsAt {
            cap: self.limits.pass_rows,
        }
    }

    /// The call's place maps, uploaded: each block's residents the call leaves in place, and each
    /// lent copy's experts in their segment.
    fn stage_places(
        &mut self,
        gpu: &Gpu,
        (body, placed, loan): (&Body, &PlacedHost, &Loan),
        items: &[Lent],
    ) -> Result<(), GpuError> {
        let blocks = body.walk.len();
        let len = (blocks + items.len()) * N_EXPERT;
        let maps = &mut self.places_host.host_mut()?[..len];
        maps.fill(HOST);
        let slots = placed.shell.hybrid.slots();
        for b in (0..blocks).filter(|&b| body.walk[b].moe) {
            for id in 0..N_EXPERT {
                if let Some(Slot::Card(s)) = slots.slot(b, id as u32)
                    && loan.keeps(b, s)
                {
                    maps[b * N_EXPERT + id] = s;
                }
            }
        }
        for (s, map) in items
            .iter()
            .zip(maps[blocks * N_EXPERT..].as_chunks_mut::<N_EXPERT>().0)
        {
            for (place, &id) in s.ids.iter().enumerate() {
                map[id as usize] = place as u32;
            }
        }
        self.places_host
            .upload_into(gpu.stream(), &mut self.places, len)
    }

    /// The call's views of the lent `room`: the ring's segments, each chunk's carry and routed
    /// rows, one chunk's scratch.
    fn cut(
        &self,
        gpu: &Gpu,
        (body, lane): (&Body, &BulkLane),
        room: &mut Rooms,
        shape: &BulkPass,
    ) -> Result<(Ring, Views), GpuError> {
        let segment = segment_bytes(body, |b| lane.part_bytes(b), self.part);
        let segs = (0..PARTS)
            .map(|_| Segment::new(gpu.context(), room.take::<u32>(segment.div_ceil(4))?))
            .collect::<Result<Vec<_>, _>>()?;
        let ring = Ring::new(lane, gpu.stream(), segs)?;
        let wide = (body.dim, body.prog.streams());
        let (mut carries, mut routed) = (Vec::new(), Vec::new());
        for c in 0..shape.chunks() {
            let rows = shape.chunk.min(shape.rows - c * shape.chunk);
            carries.push(Carry::cut(room, rows, wide)?);
            routed.push(Routed::cut(room, rows, &self.widths)?);
        }
        let rows = BulkRows::cut(room, shape.chunk, &self.widths, self.lin.wide())?;
        let views = Views {
            carries,
            routed,
            rows,
        };
        Ok((ring, views))
    }

    /// `ids` from position `pos` through every block as passes of `shapes`, the head on the last
    /// row when `head` is given. Asynchronous up to its end, which waits for the lane's copies and
    /// returns a staging failure by name.
    fn run(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (body, placed, host): (&mut Body, &mut PlacedHost, &mut BulkHost),
        (ids, pos, shapes): (&[u32], u32, &[BulkPass]),
        mut head: Option<&mut Head>,
        mut room: Rooms,
    ) -> Result<(), GpuError> {
        // What a refused call left down.
        self.share.abandon();
        let items = lent_copies(body, placed, &host.loan, self.part);
        self.stage_places(gpu, (body, placed, &host.loan), &items)?;
        let (ring, mut v) = self.cut(gpu, (body, &host.lane), &mut room, &shapes[0])?;
        let mut feed = Feed {
            total: shapes.len() * items.len(),
            items,
            blocks: (0..body.walk.len()).filter(|&b| body.walk[b].moe).collect(),
            ring,
            next: 0,
            at: 0,
            pass_end: 0,
        };
        feed.ahead(&mut host.lane, None)?;
        let mut from = 0;
        for (i, shape) in shapes.iter().enumerate() {
            let h = if i + 1 == shapes.len() {
                head.take()
            } else {
                None
            };
            self.pass(
                (gpu, w),
                (body, placed, &mut host.lane),
                (&mut v, &mut feed),
                (&ids[from..], pos + from as u32, shape),
                h,
            )?;
            from += shape.rows;
        }
        host.lane.finish()
    }

    /// One pass: the first `shape.rows` of `after`, the prompt's rest, from position `pos`.
    fn pass(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        (body, placed, lane): (&mut Body, &mut PlacedHost, &mut BulkLane),
        (v, feed): (&mut Views, &mut Feed),
        (after, pos, shape): (&[u32], u32, &BulkPass),
        mut head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        // The pass's ids, and past them what the prompt goes on with.
        let ids = &after[..shape.rows];
        let at = self.words_at();
        let words = &mut self.words_host.host_mut()?[..at.total()];
        body.mixers.fill_words_at(at, ids, pos, words)?;
        self.words_host
            .upload_into(stream, &mut self.words, at.total())?;
        let blocks = body.walk.len();
        feed.begin();
        for c in &mut v.carries {
            c.begin();
        }
        let rows: Vec<usize> = ids.chunks(shape.chunk).map(<[u32]>::len).collect();
        for b in 0..blocks {
            let (moe, ffn) = (body.walk[b].moe, body.prog.has_ffn(b));
            for (c, chunk) in ids.chunks(shape.chunk).enumerate() {
                let (m, off) = (chunk.len(), c * shape.chunk);
                let fault = gpu.layer_sink(b)?;
                self.lin.prepare(gpu, m, fault)?;
                if b == 0 {
                    let emb = v.rows.embed_mut();
                    let e = body.embed.as_ref().ok_or(GpuError::State {
                        what: WHAT,
                        missing: "the host's embedding table",
                    })?;
                    e.upload_from(stream, &mut self.embed_host[c], chunk, emb)?;
                    if let Some(media) = body.media.as_ref() {
                        media.overlay(stream, emb, pos + off as u32, m)?;
                    }
                }
                let cx = BulkCx {
                    gpu,
                    w,
                    tile: &self.tile,
                    lin: &self.lin,
                    places: &self.slot_places,
                    b,
                    m,
                    fault,
                };
                let (carry, routed) = (&mut v.carries[c], &mut v.routed[c]);
                body.prog.bulk_front(&cx, &mut v.rows, routed, carry)?;
                if moe {
                    self.share.download(stream, routed.out(), m)?;
                }
                let words = ChunkWords {
                    words: &self.words,
                    at,
                    off,
                };
                let y = if ffn {
                    &mut routed.mixer_out
                } else {
                    carry.mixer_out()
                };
                body.mixers.bulk(&cx, &mut v.rows, words, y)?;
                if !ffn {
                    body.prog.bulk_no_ffn(b, carry);
                } else if !moe {
                    body.prog.bulk_back(&cx, (&mut v.rows, routed), carry)?;
                }
            }
            if !moe {
                continue;
            }
            let hosted = self.experts((gpu, w, b), (&body.prog, placed, lane), (v, feed), &rows)?;
            if let Some(held) = self.held.take_if(|h| h.layer() == Some(b)) {
                held.release();
            }
            for (c, &m) in rows.iter().enumerate() {
                let routed = &mut v.routed[c];
                if hosted {
                    let hy = &mut placed.shell.hybrid;
                    self.share.serve(stream, (hy, b), c, &mut routed.hsum)?;
                    let sides = self.share.sides()?;
                    let (ids, sel) = routed.places();
                    placed.side.places_in_row(gpu, b, &sides, (ids, m), sel)?;
                }
                let fault = gpu.layer_sink(b)?;
                self.lin.prepare(gpu, m, fault)?;
                let cx = BulkCx {
                    gpu,
                    w,
                    tile: &self.tile,
                    lin: &self.lin,
                    places: &self.slot_places,
                    b,
                    m,
                    fault,
                };
                let carry = &mut v.carries[c];
                body.prog
                    .bulk_join(&cx, (&mut v.rows, routed), carry, hosted)?;
                body.prog.bulk_back(&cx, (&mut v.rows, routed), carry)?;
            }
        }
        // The readout: every chunk's where a draft reads it, else the last chunk's last row.
        let drafts = body.draft.is_some();
        for (c, &m) in rows.iter().enumerate() {
            let last = c + 1 == rows.len();
            if !drafts && !last {
                continue;
            }
            // A row of the draft pairs with the id after it; the prompt's last row waits for its own.
            let off = c * shape.chunk;
            let to = after.len().min(off + m + 1);
            let next = &after[(off + 1).min(to)..to];
            self.lin.prepare(gpu, next.len(), gpu.unlabelled_sink())?;
            let cx = BulkCx {
                gpu,
                w,
                tile: &self.tile,
                lin: &self.lin,
                places: &self.slot_places,
                b: blocks - 1,
                m,
                fault: gpu.layer_sink(blocks - 1)?,
            };
            let carry = &mut v.carries[c];
            body.prog.bulk_readout(&cx, &mut v.rows, carry)?;
            if last && (drafts || head.is_some()) {
                let mut head = head.take();
                let to = head.as_mut().map(|h| h.input_mut());
                body.prog.bulk_last(&cx, &v.rows, to)?;
                if let Some(h) = head {
                    h.enqueue(gpu, w)?;
                }
            }
            if let (Some(d), Some(e)) = (body.draft.as_mut(), body.embed.as_ref()) {
                let words = ChunkWords {
                    words: &self.words,
                    at,
                    off,
                };
                let stage = &mut self.embed_host[c];
                d.bulk_rows(&cx, (e, stage), next, (&mut v.rows, carry), words)?;
            }
        }
        Ok(())
    }

    /// Block `b`'s experts over every chunk's slots, the chunks' fronts enqueued: the card's, the
    /// lent ones, then the split of the host's ([`BulkShare::split`]), behind which the lane goes on
    /// with the next `E` block's lent ones. Whether the host has slots to sum.
    fn experts(
        &mut self,
        (gpu, w, b): (&Gpu, &Weights, usize),
        (prog, placed, lane): (&Program, &PlacedHost, &mut BulkLane),
        (v, feed): (&mut Views, &mut Feed),
        rows: &[usize],
    ) -> Result<bool, GpuError> {
        let stream = gpu.stream();
        let Bulk {
            tile,
            lin,
            slot_places,
            tys,
            route,
            places,
            share,
            ..
        } = self;
        let block = Block {
            gpu,
            w,
            tile,
            lin,
            slot_places,
            prog,
            b,
            tys: tys.get(b).copied().flatten().ok_or(GpuError::State {
                what: WHAT,
                missing: "the types of the block's experts",
            })?,
            rows,
        };
        let map = |i: usize| Window::<u32>::of(places, i * N_EXPERT * 4, N_EXPERT);
        block.residents(v, route, &*map(b)?)?;
        while let Some(i) = feed.of(b) {
            if feed.next == feed.at {
                feed.push(lane)?;
            }
            let seg = feed.ring.front()?;
            lane.wait(seg, stream)?;
            let n = feed.items[i].ids.len();
            block.copied(v, route, (seg, &*map(prog.n_blocks() + i)?, n))?;
            feed.ring.pop(lane, stream)?;
            feed.at += 1;
        }
        let hosted = share.split(
            stream,
            (&placed.shell.hybrid, b),
            (&mut *lane, &mut feed.ring),
            |seg, places, n| block.copied(v, route, (seg, places, n)),
        )?;
        feed.ahead(lane, Some(b))?;
        Ok(hosted)
    }
}

/// The error of a call that came to `e`, its launches waited for: a copy of its own that failed
/// ([`BulkLane::end_pass`]) before a fault those bytes raised, and that before `e`. No failure of
/// the call's copies is left for the loan's way back, which would be refused for good over it.
fn failed(gpu: &Gpu, lane: &BulkLane, e: GpuError) -> GpuError {
    let Err(e) = lane.end_pass::<Infallible>(gpu, Err(gpu.fault_behind(WHAT, e)));
    match lane.take_failure() {
        // A fault below every copy that failed is the call's error alone.
        Ok(_) => e,
        Err(s) => GpuError::shape(
            WHAT,
            format!("the call failed ({e}), and its copies did not land ({s})"),
        ),
    }
}

/// Every `E` block's experts under the loan, in block order, as copies of at most `part`.
fn lent_copies(body: &Body, placed: &PlacedHost, loan: &Loan, part: usize) -> Vec<Lent> {
    let slots = placed.shell.hybrid.slots();
    let mut out = Vec::new();
    for b in (0..body.walk.len()).filter(|&b| body.walk[b].moe) {
        let ids: Vec<u32> = (0..N_EXPERT as u32)
            .filter(|&id| match slots.slot(b, id) {
                Some(Slot::Card(s)) => !loan.keeps(b, s),
                _ => false,
            })
            .collect();
        out.extend(ids.chunks(part).map(|ids| Lent {
            block: b,
            ids: copy_of(ids),
        }));
    }
    out
}

/// The bytes of the largest expert of an `E` block, whose parts take `parts(b)` bytes.
fn expert_bytes<'a>(body: &Body, parts: impl Fn(usize) -> &'a [usize]) -> usize {
    (0..body.walk.len())
        .filter(|&b| body.walk[b].moe)
        .map(|b| parts(b).iter().sum())
        .max()
        .unwrap_or(0)
}

/// The bytes of a segment that holds `part` experts of any `E` block, whose parts take
/// `parts(b)` bytes an expert.
fn segment_bytes<'a>(body: &Body, parts: impl Fn(usize) -> &'a [usize], part: usize) -> usize {
    (0..body.walk.len())
        .filter(|&b| body.walk[b].moe)
        .map(|b| Segment::bytes_of(parts(b), part))
        .max()
        .unwrap_or(0)
        .max(4)
}

/// The card bytes a pass of `shape` borrows with copies of `part` experts: the ring's segments, the carries, the routed rows and
/// one chunk's scratch, the rows of the dense sites `wide` among it.
fn need<'a>(
    body: &Body,
    parts: impl Fn(usize) -> &'a [usize],
    (part, shape): (usize, &BulkPass),
    (widths, wide): (&BulkWidths, Option<&WideSites>),
) -> Result<usize, GpuError> {
    let row = Carry::row_bytes(body.dim, body.prog.streams()) + Routed::row_bytes(widths);
    Ok(PARTS * (segment_bytes(body, parts, part) + 256)
        + shape.rows * row
        + shape.chunks() * 12 * 256
        + BulkRows::bytes(shape.chunk, widths, wide)?
        + SLACK)
}

/// `made` ([`Body::fit_bulk`]) for a load whose lever `asked` for the pass or was unset: its limits, or why the load
/// runs without it, after `beside`. One that asked is refused by name.
fn kept(
    asked: bool,
    beside: &str,
    made: Result<Result<BulkLimits, &'static str>, GpuError>,
) -> Result<Result<BulkLimits, String>, GpuError> {
    let why = match made {
        Ok(Ok(limits)) => return Ok(Ok(limits)),
        Err(e) if asked => return Err(e),
        Ok(Err(why)) if asked => {
            let why = format!("BLOOMERY_BULK_PROMPT=on: {beside}{why}");
            return Err(GpuError::shape(WHAT, why));
        }
        Ok(Err(why)) => why.to_owned(),
        Err(e) if is_card_oom(&e) => format!("no memory for it: {e}"),
        Err(e) => e.to_string(),
    };
    Ok(Err(format!("{beside}{why}")))
}

impl Body {
    /// The ids at the front of a prompt of `n` that run in bulk; 0 for one that runs in small
    /// passes: no buffers made, a prompt too short, a draft under a gate's defect
    /// or a gate's taps, which the small passes run.
    pub(crate) fn bulk_rows(&self, n: usize) -> usize {
        match &self.bulk {
            Some(b)
                if self.taps.is_none() && self.draft.as_ref().is_none_or(|d| d.bulk_keeps()) =>
            {
                passes(n, &b.limits).iter().map(|p| p.rows).sum()
            }
            _ => 0,
        }
    }

    /// Whether long prompts run in bulk from here on, as `set` asks (`BLOOMERY_BULK_PROMPT`):
    /// unset, they do where the load can. The load line's words, with why. `on` where the load
    /// cannot is refused by name; unset there, or where making the buffers fails for any reason
    /// (the line names it), every prompt runs in small passes. A pass is [`BULK_LIMITS`]' five chunks where the card's experts
    /// lend them their room, the most chunks they do where not, and one shorter chunk, down to the least pass, where
    /// they lend no full one ([`narrower`]).
    pub fn arm_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        set: Option<bool>,
    ) -> Result<String, GpuError> {
        if set == Some(false) {
            let _ = self.set_bulk(gpu, w, None)?;
            return Ok("bulk_prompt=off (set)".to_owned());
        }
        self.bulk_asked = set.is_some();
        match kept(
            self.bulk_asked,
            "",
            self.fit_bulk(gpu, w, BULK_LIMITS, None),
        )? {
            Ok(limits) => {
                let (held, lent) = self.bulk_bytes();
                let why = if set.is_some() { "set" } else { "default" };
                Ok(format!(
                    "bulk_prompt=on ({why}) least={} pass_rows={} held_bytes={held} \
                     lent_bytes={lent}",
                    limits.least, limits.pass_rows
                ))
            }
            Err(why) => Ok(format!("bulk_prompt=off ({why})")),
        }
    }

    /// Make the bulk prompt's buffers for passes under `from`, narrowed until the card's experts lend their room
    /// ([`narrower`]), with copies of `part` experts (`None`, the family's own, [`part_of`]): the limits they were made
    /// for, or why there are none.
    pub fn fit_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        from: BulkLimits,
        part: Option<usize>,
    ) -> Result<Result<BulkLimits, &'static str>, GpuError> {
        let mut limits = from;
        loop {
            match self.set_bulk_of(gpu, w, Some((limits, part)))? {
                Ok(()) => return Ok(Ok(limits)),
                Err(NO_ROOM) => match narrower(limits) {
                    Some(l) => limits = l,
                    None => return Ok(Err(NO_ROOM)),
                },
                Err(why) => return Ok(Err(why)),
            }
        }
    }

    /// Make the bulk prompt's buffers again where a draft armed after them reads rows of its own: a
    /// chunk's scratch is cut for the dense sites of both ([`Lin::wide`]). Where the card's experts no
    /// longer lend the room, every prompt runs in small passes from here on and the load line's words
    /// say so; refused by name where the lever asked for the pass ([`Body::arm_bulk`]).
    pub(crate) fn refit_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
    ) -> Result<Option<String>, GpuError> {
        let reads = (self.draft.as_ref()).is_some_and(|d| d.lin().wide().is_some());
        let Some(limits) = self.bulk.as_ref().map(|b| b.limits).filter(|_| reads) else {
            return Ok(None);
        };
        let made = self.fit_bulk(gpu, w, limits, None);
        let made = kept(self.bulk_asked, "with the draft's rows, ", made)?;
        Ok(made.err().map(|why| format!("bulk_prompt=off ({why})")))
    }

    /// Make the bulk prompt's buffers for passes under `limits`, or drop them (`None`). Why not,
    /// where the load cannot ([`Bulk::new`]). Between calls only.
    pub fn set_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        limits: Option<BulkLimits>,
    ) -> Result<Result<(), &'static str>, GpuError> {
        self.set_bulk_of(gpu, w, limits.map(|l| (l, None)))
    }

    /// [`Body::set_bulk`], with the copies' experts where given.
    fn set_bulk_of(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        limits: Option<(BulkLimits, Option<usize>)>,
    ) -> Result<Result<(), &'static str>, GpuError> {
        self.bulk = None;
        let Some(mut placed) = self.placed.take() else {
            return Ok(Err("every expert is on the card"));
        };
        let made = (|| {
            if let Some(b) = placed.bulk.as_mut() {
                b.settle()?;
            }
            placed.bulk = None;
            let Some((l, part)) = limits else {
                return Ok(Err("set off"));
            };
            let made = Bulk::new(gpu, w, self, &placed, (l, part))?;
            if made.is_ok() {
                let run = placed.shell.hybrid.host_mut();
                run.widen_union(l.chunk_rows, SHARE_SLOTS)?;
            }
            Ok(made)
        })();
        let made = made.map(|m| {
            m.map(|(bulk, host)| {
                self.bulk = Some(bulk);
                placed.bulk = Some(host);
            })
        });
        self.placed = Some(placed);
        made
    }

    /// Card bytes the bulk prompt holds between calls, and the bytes it borrows at most.
    #[must_use]
    pub fn bulk_bytes(&self) -> (usize, usize) {
        let lent = |p: &PlacedHost| p.bulk.as_ref().map_or(0, |b| b.loan.bytes());
        (
            self.bulk.as_ref().map_or(0, Bulk::bytes),
            self.placed.as_ref().map_or(0, lent),
        )
    }

    /// What the bulk prompts copied, what fitting the lent span cost, and what the host shared since the
    /// last reading; `None` with no buffers made.
    pub fn take_bulk_stats(&mut self) -> Option<(BulkStats, ShareStats)> {
        let share = self.bulk.as_mut()?.share.take_stats();
        let b = self.placed.as_mut()?.bulk.as_mut()?;
        Some((b.take_stats(), share))
    }

    /// Wait until the slots the last bulk prompt borrowed hold their experts again
    /// ([`BulkHost::settle`]): before a launch that no residency boundary precedes.
    pub(crate) fn settle_bulk(&mut self) -> Result<(), GpuError> {
        match self.placed.as_mut().and_then(|p| p.bulk.as_mut()) {
            Some(b) => b.settle(),
            None => Ok(()),
        }
    }

    /// The first `rows` of `ids` from position `pos` as bulk passes, the head on the last of them
    /// when `head` is given; a draft pairs that row with the id after it, when there is one.
    /// Refused by name: another position than the state's, ids no bulk pass takes. A load with
    /// experts paged on the drive has no bulk passes ([`Bulk::new`]).
    pub(super) fn run_bulk(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (ids, rows, pos): (&[u32], usize, u32),
        head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        if pos != self.held {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a pass at position {pos}; the state stands at {}",
                    self.held
                ),
            ));
        }
        let missing = || GpuError::State {
            what: WHAT,
            missing: "a placed load with the bulk prompt's buffers",
        };
        if let Some(d) = self.draft.as_mut() {
            d.note(&ids[..rows.min(ids.len())]);
        }
        let mut bulk = self.bulk.take().ok_or_else(missing)?;
        let Some(mut placed) = self.placed.take() else {
            self.bulk = Some(bulk);
            return Err(missing());
        };
        let ran = match placed.bulk.take() {
            Some(mut host) => {
                let r = self.lent(
                    gpu,
                    w,
                    (&mut bulk, &mut placed, &mut host),
                    (ids, rows, pos),
                    head,
                );
                placed.bulk = Some(host);
                r
            }
            None => Err(missing()),
        };
        self.bulk = Some(bulk);
        self.placed = Some(placed);
        ran
    }

    /// The call inside its loan: opened, run, given back whatever the run returned.
    fn lent(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        (bulk, placed, host): (&mut Bulk, &mut PlacedHost, &mut BulkHost),
        (ids, rows, pos): (&[u32], usize, u32),
        head: Option<&mut Head>,
    ) -> Result<(), GpuError> {
        let shapes = passes(rows, &bulk.limits);
        let machine = placed.shell.hybrid.swap().ok_or(GpuError::State {
            what: WHAT,
            missing: "the residency machine whose slots the call borrows",
        })?;
        if rows > ids.len() || shapes.iter().map(|p| p.rows).sum::<usize>() != rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{rows} of {} ids: no whole number of bulk passes",
                    ids.len()
                ),
            ));
        }
        let bytes = need(
            self,
            |b| host.lane.part_bytes(b),
            (bulk.part, &shapes[0]),
            (&bulk.widths, bulk.lin.wide()),
        )?;
        let room = host.open(machine, gpu.stream(), bytes)?;
        // Launches run from here on: the state is the call's end or a reset's.
        self.verified = None;
        self.held = pos + rows as u32;
        // The last row's readout is where a draft reads the last pass's.
        self.last_pass = (self.held - 1, 1);
        let ran = bulk.run(
            gpu,
            w,
            (self, placed, host),
            (ids, pos, &shapes),
            head,
            room,
        );
        let ran = ran.map_err(|e| failed(gpu, &host.lane, e));
        // Both failed: the call's error is returned, and the loan's stands in every later
        // [`BulkHost::settle`].
        let back = host.give_back(gpu.stream());
        ran.and(back)
    }

    /// A gate's read of the card's experts ([`BulkHost::card_digests`]). Refused by name: a load with no loan.
    pub fn card_digests(&mut self, gpu: &Gpu) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        let missing = || GpuError::State {
            what: WHAT,
            missing: "the bulk prompt's loan",
        };
        let placed = self.placed.as_mut().ok_or_else(missing)?;
        let machine = placed.shell.hybrid.swap().ok_or_else(missing)?;
        let host = placed.bulk.as_mut().ok_or_else(missing)?;
        host.card_digests(machine, gpu.stream())
    }

    /// A gate's: pages of the slots the last bulk prompt lent asked back by their stack, whatever
    /// that prompt still owes them ([`Loan::release_unsettled`]). `None` where the load has no loan.
    pub fn release_lent(&self) -> Option<Result<u64, GpuError>> {
        let host = self.placed.as_ref().and_then(|p| p.bulk.as_ref())?;
        Some(host.loan.release_unsettled())
    }

    /// Every copy of the next bulk prompt's first block from `from` on that has one fails, behind
    /// that block's last copy ([`BulkLane::hold_failures`]): for a gate. `None` where the load has no
    /// bulk prompt.
    pub fn hold_bulk_failures(&mut self, from: usize) -> Option<Arc<HeldFailure>> {
        let host = self.placed.as_mut().and_then(|p| p.bulk.as_mut())?;
        let bulk = self.bulk.as_mut()?;
        let held = host.lane.hold_failures(from);
        bulk.held = Some(Arc::clone(&held));
        Some(held)
    }

    /// A gate's FAIL-first: the next bulk prompt's loan fails in `step` at its lender `at`
    /// ([`BulkHost::fail_next`]). Whether the load has a loan.
    pub fn fail_next_loan(&mut self, step: LoanStep, at: usize) -> bool {
        let host = self.placed.as_mut().and_then(|p| p.bulk.as_mut());
        host.map(|b| b.fail_next(step, at)).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::{BULK_LIMITS, Feed, NO_ROOM, SHARE_PRICES, kept, narrower, part_of, share_prices};
    use bloomery_gpu::GpuError;

    /// A load whose lever is unset runs without a pass it cannot make, with the draft's rows as at the load, and says
    /// why; one whose lever asked is refused by the lever's name. Mutant: `kept` reading no `asked` (the rule of
    /// `refit_bulk` before 2026-12-31): the unset load is refused where its draft leaves the pass no room.
    #[test]
    fn a_pass_no_lever_asked_for_gives_way_to_the_draft() {
        const DRAFT: &str = "with the draft's rows, ";
        let why = kept(false, DRAFT, Ok(Err(NO_ROOM))).expect("no refusal");
        assert_eq!(why.err(), Some(format!("{DRAFT}{NO_ROOM}")));
        let failed = || Err(GpuError::shape("a buffer", "too small"));
        let why = kept(false, DRAFT, failed()).expect("no refusal").err();
        let why = why.expect("no pass");
        assert!(why.starts_with(DRAFT) && why.contains("too small"), "{why}");
        let e = kept(true, DRAFT, Ok(Err(NO_ROOM))).expect_err("the lever asked");
        let e = e.to_string();
        assert!(
            e.contains("BLOOMERY_BULK_PROMPT=on") && e.contains(NO_ROOM),
            "{e}"
        );
        assert!(kept(true, DRAFT, failed()).is_err());
        for asked in [false, true] {
            let made = kept(asked, DRAFT, Ok(Ok(BULK_LIMITS))).expect("a pass");
            assert_eq!(made.map(|l| l.pass_rows), Ok(BULK_LIMITS.pass_rows));
        }
    }

    /// Where no room is lent, a pass loses a chunk at a time, then the one chunk shrinks by the grain to the least pass,
    /// and there the load gives up: the sizes it tries, in order.
    #[test]
    fn a_pass_that_cannot_borrow_loses_chunks_then_rows_down_to_the_least() {
        let mut l = BULK_LIMITS;
        let mut tried = vec![(l.chunk_rows, l.pass_rows)];
        while let Some(next) = narrower(l) {
            l = next;
            tried.push((l.chunk_rows, l.pass_rows));
        }
        // The family's chunk of 4,096 rows is cut at 4,032, the whole grains in it.
        let chunks = [
            (4096, 20160),
            (4096, 16128),
            (4096, 12096),
            (4096, 8064),
            (4096, 4032),
        ];
        let rows = (1..=17).map(|k| (4032 - 192 * k, 4032 - 192 * k));
        assert_eq!(tried, chunks.into_iter().chain(rows).collect::<Vec<_>>());
        assert_eq!(tried.last(), Some(&(768, 768)), "the least pass");
        assert!(
            tried.windows(2).all(|w| w[1].1 < w[0].1),
            "each try is shorter"
        );
    }

    /// A copy holds 64 of the Nano's experts, fewer of a larger one so its bytes stay under theirs, and two at least.
    #[test]
    fn a_copy_holds_the_nanos_bytes_at_most() {
        assert_eq!(part_of(3_342_336), 64, "the Nano's");
        assert_eq!(part_of(1_000_000), 64, "a smaller expert");
        assert_eq!(part_of(11_698_176), 18, "the Flash's");
        assert_eq!(part_of(1 << 30), 2, "a copy holds two at least");
    }

    /// The rows an expert needs before its copy is the cheaper side are the same at every size of one type: both sides
    /// grow with its weights. A type of fewer bits turns at fewer rows, as its copy is shorter and its products are not.
    #[test]
    fn the_split_turns_at_the_same_rows_at_every_expert_of_a_type() {
        let turn = |bytes: usize, weights: usize| {
            let c = share_prices(bytes, weights);
            (bytes as f64 / c.lane_b_per_us - c.host_us_fixed) / c.host_us_per_col
        };
        let (nano, flash) = (6_291_456, 22_020_096);
        assert_eq!(
            share_prices(3_342_336, nano).host_us_per_col,
            SHARE_PRICES.host_us_per_col
        );
        let mxfp4 = turn(3_342_336, nano);
        assert!((turn(11_698_176, flash) - mxfp4).abs() < 1e-9);
        // IQ3_XXS: 98 bytes a 256-value super-block, beside MXFP4's 136.
        let iq3_xxs = turn(nano / 256 * 98, nano);
        assert!(
            (iq3_xxs / mxfp4 - 98.0 / 136.0).abs() < 1e-9,
            "{iq3_xxs} rows beside {mxfp4}"
        );
    }

    /// A block that lent nothing stands between two that did: the copies queued ahead at its turn
    /// are the next block's alone, and the last block's turn is followed by the next pass's first.
    #[test]
    fn the_block_after_is_the_next_e_block_whether_it_lent_or_not() {
        let blocks = [3, 5, 9];
        assert_eq!(Feed::follows(&blocks, None), Some(3));
        assert_eq!(Feed::follows(&blocks, Some(3)), Some(5));
        assert_eq!(Feed::follows(&blocks, Some(5)), Some(9));
        assert_eq!(Feed::follows(&blocks, Some(9)), Some(3));
        assert_eq!(Feed::follows(&[], None), None);
    }
}
