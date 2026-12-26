//! A prompt walk whose routed layers read every expert on the card: whole layers of the experts the
//! card does not hold, a layer ahead of the walk on the copy lane ([`super::bulk`]), so a walk of units
//! leaves the host no slot.
//!
//! The segments the copies land in are the card's own tail expert slots, lent for the call: the experts
//! of the lent slots cross the link like the host's and go back behind the call's last launch. A layer's
//! segment is a ring of the family's card route ([`RingLayer`]) of one landing batch. The route's places
//! are the call's own: the card's kept slots, the segment's, and their union.
//!
//! A walk that visits a layer twice reads its copies twice: the segments hold the layers next to come.
//!
//! **Shared with the host.** A shorter walk uses few experts for many rows and many for a few, so a call's
//! last walks may share each layer ([`super::bulk_share`]): what goes a layer ahead is the lent slots'
//! experts alone, which the slot map gives neither the card nor the host while a call borrows them; the
//! layer's own picks send the hot experts behind them, into the same segment ([`BulkLayers::split`]); and
//! the host sums the rest. An expert no row picks and no lent slot held crosses nowhere. The card reads such
//! a visit in two passes, each over places of its own: the kept slots, the lent ones and the hot run while
//! the balance's copies, which wait for every pick, still land, and those run after them.
//!
//! A load whose experts take less than a page a slot lends nothing; there the segments are card memory
//! of the owner's own ([`Seats::Own`]), and a call streams as many of each layer's last slots as it is
//! told to, as if they were lent.

use std::collections::BTreeMap;
use std::sync::Arc;

use cuda_core::{CudaStream, DeviceBuffer, sys};

use super::bulk::{
    BulkCfg, BulkHost, BulkLane, BulkStats, Loan, LoanLayer, LoanStep, Ring, Rooms, Segment,
    tail_room,
};
use super::bulk_share::{BulkShare, Copier};
use super::slots::{HOST, Slot, SlotMap};
use super::swap::{SwapMachine, SwapSource};
use super::swap_source::FileSwap;
use super::xstream::{LandBatch, MAX_PARTS, PARTS, RingLayer};
use super::{HostExperts, HostTier};
use crate::graph::MappedHost;
use crate::weights::Weights;
use crate::{Gpu, GpuError};

const WHAT: &str = "bulk layers";

/// The rows of places a pass over a layer reads, `experts` words each: the kept card slots, the segment's
/// places, their union.
const PASS: usize = 3;

/// The rows of a layer's places: a whole visit's pass or a shared one's first, then a shared one's second.
const ROWS: usize = 2 * PASS;

/// Where the segments lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seats {
    /// The card's tail expert slots, lent for a call.
    Lent,
    /// The owner's own memory, held between calls; a call streams each layer's last `past` slots.
    Own { past: usize },
}

/// What a family hands the owner.
pub struct LayersCfg {
    pub seats: Seats,
    /// The router's experts.
    pub experts: usize,
    /// The layers of the source's map.
    pub layers: usize,
    /// Layers in flight: segments of a whole layer each.
    pub segments: usize,
    pub lane: BulkCfg,
}

/// The card bytes a call borrows for its segments beside what the card's expert slots lend it: of a plan
/// before the load, and of the load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lending {
    pub need: usize,
    pub lends: usize,
    /// The experts on the card, and how many lend the need where each layer holds as many as the others;
    /// `None` where no count does.
    pub held: usize,
    pub takes: Option<usize>,
}

impl Lending {
    /// `segments` segments of a layer's `experts` experts, over `layers`: each one's bytes an expert, a
    /// part each, and the slots of its stacks. `page` is the card's allocation granularity.
    #[must_use]
    pub fn of(
        (segments, experts): (usize, usize),
        page: usize,
        layers: &[(&[usize], usize)],
    ) -> Lending {
        let room = |slots: &dyn Fn(usize) -> usize| -> usize {
            (layers.iter())
                .flat_map(|&(parts, held)| parts.iter().map(move |&per| (per, held)))
                .map(|(per, held)| tail_room(slots(held) as u32, per, page))
                .sum()
        };
        let widest = (layers.iter())
            .map(|(parts, _)| Segment::bytes_of(parts, experts))
            .max()
            .unwrap_or(0);
        let need = segments * (widest + SEGMENT_PAD);
        Lending {
            need,
            lends: room(&|held| held),
            held: layers.iter().map(|l| l.1).sum(),
            takes: (1..=experts)
                .find(|&n| room(&|_| n) >= need)
                .map(|n| n * layers.len()),
        }
    }

    /// Why the card cannot lend the segments; `None` where it can.
    #[must_use]
    pub fn short(&self) -> Option<String> {
        let takes = match self.takes {
            _ if self.lends >= self.need => return None,
            Some(n) => format!("the room of about {n} card experts"),
            None => "more than whole layers lend".to_owned(),
        };
        Some(format!(
            "a long prompt borrows {} B of the card's expert slots, {takes}; the {} there lend {} B",
            self.need, self.held, self.lends
        ))
    }
}

/// The refusal of a layer with no expert stack.
fn unrouted(l: usize) -> GpuError {
    GpuError::shape(WHAT, format!("layer {l} routes to no expert"))
}

/// The bytes a segment takes past its stacks: the alignment of its start.
const SEGMENT_PAD: usize = 256;

/// The lane with the room its copies land in.
enum Room {
    Lent(BulkHost),
    Own {
        lane: BulkLane,
        held: DeviceBuffer<u32>,
        past: usize,
    },
}

impl Room {
    fn lane(&self) -> &BulkLane {
        match self {
            Room::Lent(h) => &h.lane,
            Room::Own { lane, .. } => lane,
        }
    }

    fn lane_mut(&mut self) -> &mut BulkLane {
        match self {
            Room::Lent(h) => &mut h.lane,
            Room::Own { lane, .. } => lane,
        }
    }

    /// Whether slot `s` of layer `l`'s `n` holds its expert while a call runs.
    fn keeps(&self, l: usize, s: u32, n: usize) -> bool {
        match self {
            Room::Lent(h) => h.loan.keeps(l, s),
            Room::Own { past, .. } => (s as usize) < n.saturating_sub(*past),
        }
    }
}

/// The lane, the segments' room and the places (module doc).
pub struct BulkLayers {
    room: Room,
    cfg: LayersCfg,
    places: Places,
    segment: usize,
}

/// The rows of places the launches read, host memory the card sees.
struct Places {
    /// The routed layers, in order, and each one's place among them.
    at: BTreeMap<usize, usize>,
    /// [`ROWS`] rows a routed layer.
    maps: MappedHost,
    /// Words a row.
    experts: usize,
}

/// Which of a layer's two sets of rows a pass reads.
#[derive(Clone, Copy)]
enum Turn {
    /// A whole visit's, and what a shared one knows before its last picks are down.
    First = 0,
    /// The balance's copies of a shared visit.
    Second = 1,
}

impl Places {
    fn row(&self, l: usize, turn: Turn, row: usize) -> Result<usize, GpuError> {
        let at = self.at.get(&l).ok_or_else(|| unrouted(l))?;
        Ok((at * ROWS + turn as usize * PASS + row) * self.experts * size_of::<u32>())
    }

    /// Layer `l`'s rows of `turn` as its launches read them. Refused by name: rows of another length.
    ///
    /// # Safety
    /// Every launch over the rows there is done.
    unsafe fn write(&self, l: usize, turn: Turn, rows: &[u32]) -> Result<(), GpuError> {
        let at = self.row(l, turn, 0)?;
        if rows.len() != PASS * self.experts {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} words of places for {} experts",
                    rows.len(),
                    self.experts
                ),
            ));
        }
        // SAFETY: the rows lie in the page (`row`), `rows` as long as they are (checked above), and nothing
        // reads them now (this fn's contract).
        unsafe {
            std::ptr::copy_nonoverlapping(
                rows.as_ptr().cast::<u8>(),
                self.maps.host_at(at),
                size_of_val(rows),
            );
        }
        Ok(())
    }

    /// The pass `turn` of layer `l` over the first `n` places of `seg`, for a card route that finds their
    /// copies landed.
    fn ring(&self, seg: &Segment, l: usize, turn: Turn, n: usize) -> Result<RingLayer, GpuError> {
        let dev = |row: usize| Ok::<_, GpuError>(self.maps.dev_at(self.row(l, turn, row)?));
        // A layer whose every expert keeps its slot copies none: no batch, and no launch reads a part.
        let mut parts: [sys::CUdeviceptr; MAX_PARTS] = [dev(1)?; MAX_PARTS];
        if n > 0 {
            for (p, at) in parts.iter_mut().enumerate().take(PARTS) {
                *at = seg.stack(l, p)?.cu_deviceptr();
            }
        }
        let batch = LandBatch {
            map: dev(1)?,
            event: None,
        };
        Ok(RingLayer {
            n,
            half_slots: self.experts,
            ring_map: dev(1)?,
            union_map: dev(2)?,
            card_map: Some(dev(0)?),
            parts,
            planes: 1,
            batches: if n > 0 { vec![batch] } else { Vec::new() },
        })
    }
}

/// One call's copies and the loan's segments.
pub struct BulkCall {
    ring: Ring,
    /// The stored layer of every routed visit of the call, in order.
    visits: Vec<usize>,
    /// The visits whose copies are queued, and those the card has read.
    next: usize,
    read: usize,
    /// The first of the visits the host shares: they and every one behind.
    shared: usize,
    /// The experts of each layer no kept slot holds, which a visit that is not shared copies whole.
    ids: BTreeMap<usize, Vec<u32>>,
    /// What each layer's shared visits begin from, where the call has any.
    opened: BTreeMap<usize, Opened>,
    /// The experts the oldest layer's split sent behind the ones that went ahead.
    sent: usize,
}

/// A layer before a split of its experts: the ones whose copies go a layer ahead, the lent slots', the
/// [`PASS`] rows of places they and the kept slots have, and the slots of its stacks.
struct Opened {
    lent: Vec<u32>,
    rows: Vec<u32>,
    slots: u32,
}

impl BulkCall {
    /// The experts of layer `l` whose copies go ahead of visit `visit`'s card work.
    fn ahead_of(&self, visit: usize, l: usize) -> Result<&[u32], GpuError> {
        let ids = if visit < self.shared {
            self.ids.get(&l)
        } else {
            self.opened.get(&l).map(|o| &o.lent)
        };
        Ok(ids.ok_or_else(|| unrouted(l))?)
    }
}

/// What a layer's split left to do behind its early products.
#[derive(Clone, Copy, Debug)]
pub struct Sides {
    /// The host has slots to sum.
    pub hosted: bool,
    /// The lane has the balance's experts to land.
    pub rest: bool,
}

/// The lane's side of one layer's split.
struct Sending<'a> {
    lane: &'a mut BulkLane,
    ring: &'a mut Ring,
    layer: usize,
    /// The places taken a layer ahead.
    ahead: usize,
    sent: Vec<u32>,
}

impl Copier for Sending<'_> {
    fn lane(&self) -> &BulkLane {
        self.lane
    }

    fn queued(&self) -> usize {
        self.ahead
    }

    fn send(&mut self, ids: &[u32]) -> Result<(), GpuError> {
        let at = self.ahead + self.sent.len();
        self.ring.fill(self.lane, (self.layer, at), ids)?;
        self.sent.extend_from_slice(ids);
        Ok(())
    }
}

impl BulkLayers {
    /// The owner over the residency machine's `source`, whose stacks of `lenders` lend the segments.
    /// Why not, in words, where the load cannot. Load-time only.
    pub fn new(
        gpu: &Gpu,
        w: &Weights,
        source: Arc<FileSwap>,
        lenders: &[LoanLayer],
        cfg: LayersCfg,
    ) -> Result<Result<BulkLayers, String>, GpuError> {
        let no = |why: &str| Ok(Err(why.to_owned()));
        if source.converts() {
            return no("the card converts the experts the host stages");
        }
        let routed: Vec<usize> = lenders.iter().map(|l| l.layer).collect();
        if routed.is_empty() || cfg.segments < 2 {
            return no("no routed layer on the card, or fewer than two segments");
        }
        if routed.iter().any(|&l| source.part_bytes(l).len() != PARTS) {
            return no("experts not held as three whole matrices");
        }
        if routed
            .iter()
            .any(|&l| (0..cfg.experts as u32).any(|id| source.paged(l, id)))
        {
            return no("experts paged on the drive");
        }
        let segment = routed
            .iter()
            .map(|&l| Segment::bytes_of(source.part_bytes(l), cfg.experts))
            .max()
            .unwrap_or(0);
        let need = cfg.segments * (segment + SEGMENT_PAD);
        let loan = match cfg.seats {
            Seats::Own { .. } => None,
            Seats::Lent => {
                let parts = |l| source.part_bytes(l);
                let page = crate::allocation_granularity(gpu.context().ordinal())?;
                let mut stacks = Vec::with_capacity(lenders.len());
                for l in lenders {
                    let (_, len) = w.stack_words(WHAT, &l.stacks[0])?;
                    stacks.push((parts(l.layer), len / parts(l.layer)[0]));
                }
                let lending = Lending::of((cfg.segments, cfg.experts), page, &stacks);
                if let Some(why) = lending.short() {
                    return Ok(Err(why));
                }
                match Loan::new(gpu.stream(), w, lenders, parts, need)? {
                    Some(loan) => Some(loan),
                    None => return no("the card's expert slots did not map the segments"),
                }
            }
        };
        let lane = BulkLane::new(
            gpu.context(),
            source as Arc<dyn SwapSource>,
            cfg.layers,
            cfg.lane,
        )?;
        let maps = MappedHost::new(
            gpu.context(),
            routed.len() * ROWS * cfg.experts * size_of::<u32>(),
            "cuMemHostAlloc (bulk layers' places)",
        )?;
        let room = match (loan, cfg.seats) {
            (Some(loan), _) => Room::Lent(BulkHost::new(gpu.context(), lane, loan)?),
            (None, Seats::Own { past }) => Room::Own {
                lane,
                held: DeviceBuffer::zeroed(gpu.stream(), need.div_ceil(4))?,
                past,
            },
            (None, Seats::Lent) => return no("no loan"),
        };
        Ok(Ok(BulkLayers {
            room,
            places: Places {
                at: routed.into_iter().zip(0..).collect(),
                maps,
                experts: cfg.experts,
            },
            segment,
            cfg,
        }))
    }

    /// Bytes a call borrows of the card's experts.
    #[must_use]
    pub fn need(&self) -> usize {
        self.cfg.segments * (self.segment + SEGMENT_PAD)
    }

    /// Why no call can borrow the segments now, with nothing lent; `None` where one can, its span mapped
    /// for [`BulkLayers::open`]. A cache that grows takes the slots `machine` holds, and a reset gives them
    /// back; and the card may refuse the mapping.
    ///
    /// # Errors
    /// The way back of the call before ([`BulkLayers::settle`]).
    pub fn short(
        &mut self,
        machine: &SwapMachine,
        stream: &CudaStream,
    ) -> Result<Option<String>, GpuError> {
        let need = self.need();
        let Room::Lent(h) = &mut self.room else {
            return Ok(None);
        };
        let lends = h.loan.holds(|l| machine.standing_slots(l));
        if lends < need {
            let held: usize = self
                .places
                .at
                .keys()
                .map(|&l| machine.standing_slots(l))
                .sum();
            return Ok(Some(format!(
                "a long prompt borrows {need} B of the card's expert slots, and the {held} the cache \
                 leaves there lend {lends} B"
            )));
        }
        h.settle()?;
        Ok(match h.fit(machine, stream) {
            Ok(_) => None,
            Err(e) => Some(format!(
                "the card's expert slots map into no span to lend: {e}"
            )),
        })
    }

    /// A gate's FAIL-first: the loan's next `step` fails at its lender `at` ([`BulkHost::fail_next`]).
    /// Whether the segments are lent.
    pub fn fail_next(&mut self, step: LoanStep, at: usize) -> bool {
        let Room::Lent(h) = &mut self.room else {
            return false;
        };
        h.fail_next(step, at);
        true
    }

    /// Wait until the lent slots hold their experts again ([`BulkHost::settle`]).
    pub fn settle(&mut self) -> Result<(), GpuError> {
        match &mut self.room {
            Room::Lent(h) => h.settle(),
            Room::Own { lane, .. } => lane.finish(),
        }
    }

    /// A gate's read of the lending layers' slots ([`BulkHost::card_digests`]). Refused by name where the
    /// segments are the owner's own.
    pub fn card_digests(
        &mut self,
        machine: &SwapMachine,
        stream: &CudaStream,
    ) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        match &mut self.room {
            Room::Lent(h) => h.card_digests(machine, stream),
            Room::Own { .. } => Err(GpuError::state(WHAT, "segments lent of the card's slots")),
        }
    }

    /// What the lane did since the last reading.
    pub fn take_stats(&mut self) -> BulkStats {
        self.room.lane_mut().take_stats()
    }

    /// Borrow the segments and queue the first copies of a call that visits the stored layers
    /// `visits` in order, over the slots `map` names, `n_card(l)` of them in layer `l`'s stacks. The host
    /// shares the visits from `shared` on, each of which the caller splits ([`BulkLayers::split`]) before
    /// it lands.
    pub fn open(
        &mut self,
        machine: &SwapMachine,
        map: &SlotMap,
        stream: &CudaStream,
        (visits, shared): (Vec<usize>, usize),
        n_card: impl Fn(usize) -> usize,
    ) -> Result<BulkCall, GpuError> {
        let need = self.need();
        self.settle()?;
        let room = match &mut self.room {
            Room::Lent(h) => h.open(machine, stream, need)?,
            // SAFETY: the memory lives as long as the owner, past the call's views, and only calls,
            // one at a time, use it.
            Room::Own { held, .. } => unsafe { Rooms::over(held, stream.context()) },
        };
        let made = self.begin(room, map, stream, (visits, shared), n_card);
        // With no call to close, the slots go back here.
        if made.is_err()
            && let Room::Lent(h) = &mut self.room
        {
            h.give_back(stream)?;
        }
        made
    }

    /// [`BulkLayers::open`] over the borrowed `room`.
    fn begin(
        &mut self,
        mut room: Rooms,
        map: &SlotMap,
        stream: &CudaStream,
        (visits, shared): (Vec<usize>, usize),
        n_card: impl Fn(usize) -> usize,
    ) -> Result<BulkCall, GpuError> {
        let segs = (0..self.cfg.segments)
            .map(|_| {
                Segment::new(
                    stream.context(),
                    room.take::<u32>(self.segment.div_ceil(4))?,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ring = Ring::new(self.room.lane(), stream, segs)?;
        let mut ids = BTreeMap::new();
        let mut opened = BTreeMap::new();
        for &l in self.places.at.keys() {
            let slots = n_card(l);
            let (rows, sent) = self.laid(map, (l, slots), |_| true);
            // SAFETY: the call before has ended with its launches, and this one's come after.
            unsafe { self.places.write(l, Turn::First, &rows)? };
            ids.insert(l, sent);
            if shared < visits.len() {
                let (rows, lent) = self.laid(map, (l, slots), |at| at != Some(Slot::Host));
                let slots = slots as u32;
                opened.insert(l, Opened { lent, rows, slots });
            }
        }
        let mut call = BulkCall {
            ring,
            visits,
            next: 0,
            read: 0,
            shared,
            ids,
            opened,
            sent: 0,
        };
        self.ahead(&mut call)?;
        Ok(call)
    }

    /// Layer `l`'s [`PASS`] rows of places over its stacks of `slots`: the kept slots' experts there, and
    /// of the others those `copied` says, by where the slot map has them, in the segment, in the order
    /// returned.
    fn laid(
        &self,
        map: &SlotMap,
        (l, slots): (usize, usize),
        copied: impl Fn(Option<Slot>) -> bool,
    ) -> (Vec<u32>, Vec<u32>) {
        let n = self.cfg.experts;
        let mut rows = vec![HOST; PASS * n];
        let mut sent = Vec::new();
        for id in 0..n {
            match map.slot(l, id as u32) {
                Some(Slot::Card(s)) if self.room.keeps(l, s, slots) => {
                    (rows[id], rows[2 * n + id]) = (s, s);
                }
                at if copied(at) => {
                    let place = sent.len() as u32;
                    rows[n + id] = place;
                    rows[2 * n + id] = slots as u32 + place;
                    sent.push(id as u32);
                }
                _ => {}
            }
        }
        (rows, sent)
    }

    /// Queue the copies the free segments have room for.
    fn ahead(&mut self, call: &mut BulkCall) -> Result<(), GpuError> {
        while call.ring.free()
            && let Some(&l) = call.visits.get(call.next)
        {
            let ids = call.ahead_of(call.next, l)?.to_vec();
            let lane = self.room.lane_mut();
            if call.next < call.shared {
                call.ring.push(lane, l, &ids)?;
            } else {
                call.ring.lay(lane, (l, self.cfg.experts), &ids)?;
            }
            call.next += 1;
        }
        Ok(())
    }

    /// Share layer `l`, the next the card reads, between the lane and the host `hy` over the rows `share`
    /// brought down ([`BulkShare::split_to`]); the lane's go behind the copies that went ahead. `early`
    /// enqueues on `stream` the products over the experts no later pick moves, the kept slots', the lent
    /// ones' and the hot ones', behind their copies; the balance's are a pass of their own
    /// ([`BulkLayers::land_rest`]). Waits for the layer's routing, which follows every launch over the
    /// places an earlier visit left. Refused by name: a visit the call does not share, a layer the oldest
    /// segment is not laid out for.
    pub fn split<H: HostExperts>(
        &mut self,
        call: &mut BulkCall,
        (hy, l): (&HostTier<H>, usize),
        (share, before_us): (&mut BulkShare, f64),
        stream: &CudaStream,
        early: impl FnOnce(&RingLayer) -> Result<(), GpuError>,
    ) -> Result<Sides, GpuError> {
        if call.read < call.shared {
            return Err(GpuError::state(WHAT, "a visit shared with the host"));
        }
        let Opened { lent, rows, slots } = call.opened.get(&l).ok_or_else(|| unrouted(l))?;
        let (places, n, slots) = (&self.places, self.cfg.experts, *slots);
        let mut to = Sending {
            lane: self.room.lane_mut(),
            ring: &mut call.ring,
            layer: l,
            ahead: lent.len(),
            sent: Vec::new(),
        };
        // The places of the experts sent from the `from`th on, over `rows`.
        let place = |rows: &mut [u32], sent: &[u32], from: usize| {
            for (&id, at) in sent.iter().zip(lent.len() as u32..).skip(from) {
                rows[n + id as usize] = at;
                rows[2 * n + id as usize] = slots + at;
            }
        };
        let mut hot = 0;
        let hosted = share.split_to((hy, l), &mut to, before_us, |to, _| {
            hot = to.sent.len();
            let mut rows = rows.clone();
            place(&mut rows, &to.sent, 0);
            // SAFETY: the split has read picks of this visit, which came down behind an earlier visit's
            // launches on the one stream.
            unsafe { places.write(l, Turn::First, &rows)? };
            let seg = to.ring.front()?;
            to.lane.wait(seg, stream)?;
            early(&places.ring(seg, l, Turn::First, lent.len() + hot)?)
        })?;
        let rest = to.sent.len() > hot;
        if rest {
            let mut rows = vec![HOST; PASS * n];
            place(&mut rows, &to.sent, hot);
            // SAFETY: as above.
            unsafe { places.write(l, Turn::Second, &rows)? };
        }
        call.sent = to.sent.len();
        Ok(Sides { hosted, rest })
    }

    /// Layer `l`'s experts as its card route reads them, `stream` waiting for the copies.
    pub fn land(
        &self,
        call: &BulkCall,
        stream: &CudaStream,
        l: usize,
    ) -> Result<RingLayer, GpuError> {
        self.landed(call, stream, (l, Turn::First))
    }

    /// The balance's experts of layer `l`, which [`BulkLayers::split`] shared last and left some of
    /// ([`Sides::rest`]), as [`BulkLayers::land`]: no other expert has a place in the pass.
    pub fn land_rest(
        &self,
        call: &BulkCall,
        stream: &CudaStream,
        l: usize,
    ) -> Result<RingLayer, GpuError> {
        self.landed(call, stream, (l, Turn::Second))
    }

    fn landed(
        &self,
        call: &BulkCall,
        stream: &CudaStream,
        (l, turn): (usize, Turn),
    ) -> Result<RingLayer, GpuError> {
        let seg = call.ring.front()?;
        self.room.lane().wait(seg, stream)?;
        let n = call.ahead_of(call.read, l)?.len() + call.sent;
        self.places.ring(seg, l, turn, n)
    }

    /// Every launch that reads the oldest layer's experts is enqueued: its segment takes the next.
    pub fn read(&mut self, call: &mut BulkCall, stream: &CudaStream) -> Result<(), GpuError> {
        call.ring.pop(self.room.lane(), stream)?;
        (call.read, call.sent) = (call.read + 1, 0);
        self.ahead(call)
    }

    /// End the call: what `ran` came to with the copies' failures told ([`BulkLane::end_pass`]), and
    /// the lent slots' experts on their way back.
    pub fn close<T>(
        &mut self,
        gpu: &Gpu,
        call: BulkCall,
        ran: Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        drop(call);
        let ran = self.room.lane().end_pass(gpu, ran);
        let back = match &mut self.room {
            Room::Lent(h) => h.give_back(gpu.stream()),
            Room::Own { .. } => Ok(()),
        };
        ran.and_then(|t| back.map(|()| t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two segments of 256 experts of 11.9 MB over 75 layers: 14 slots a layer lend 40 pages each and 13 lend
    /// 35, where 39 are asked. Mutant: the lower half's last page counted as lent.
    #[test]
    fn a_plan_lends_the_segments_from_fourteen_experts_a_layer() {
        const PAGE: usize = 2 << 20;
        let parts = [3_244_032, 3_244_032, 5_406_720];
        let at = |n| Lending::of((2, 256), PAGE, &[(&parts[..], n); 75]);
        let holds = at(14);
        assert_eq!(holds.need, 6_090_129_920);
        assert_eq!(
            (holds.lends, holds.held, holds.takes),
            (75 * 40 * PAGE, 1_050, Some(1_050))
        );
        assert_eq!(holds.short(), None);
        let short = at(13);
        assert_eq!(short.lends, 75 * 35 * PAGE);
        let why = short.short().expect("short");
        assert!(
            why.contains("about 1050 card experts; the 975 there"),
            "{why}"
        );
        let none = at(1);
        assert_eq!((none.lends, none.short().is_some()), (0, true));
    }
}
