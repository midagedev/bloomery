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
use super::slots::{HOST, Slot, SlotMap};
use super::swap::{SwapMachine, SwapSource};
use super::swap_source::FileSwap;
use super::xstream::{LandBatch, MAX_PARTS, PARTS, RingLayer};
use crate::graph::MappedHost;
use crate::weights::Weights;
use crate::{Gpu, GpuError};

const WHAT: &str = "bulk layers";

/// The rows of a layer's places, `experts` words each.
const ROWS: usize = 3;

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
    /// The routed layers, in order, and each one's place among them.
    at: BTreeMap<usize, usize>,
    /// [`ROWS`] rows a routed layer: the kept card slots, the segment's places, the union.
    maps: MappedHost,
    segment: usize,
}

/// One call's copies and the loan's segments.
pub struct BulkCall {
    ring: Ring,
    /// The stored layer of every routed visit of the call, in order.
    visits: Vec<usize>,
    next: usize,
    ids: BTreeMap<usize, Vec<u32>>,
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
            at: routed.into_iter().zip(0..).collect(),
            maps,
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
            let held: usize = self.at.keys().map(|&l| machine.standing_slots(l)).sum();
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

    fn row(&self, l: usize, row: usize) -> Result<usize, GpuError> {
        let at = self.at.get(&l).ok_or_else(|| unrouted(l))?;
        Ok((at * ROWS + row) * self.cfg.experts * size_of::<u32>())
    }

    /// Borrow the segments and queue the first copies of a call that visits the stored layers
    /// `visits` in order, over the slots `map` names, `n_card(l)` of them in layer `l`'s stacks.
    pub fn open(
        &mut self,
        machine: &SwapMachine,
        map: &SlotMap,
        stream: &CudaStream,
        visits: Vec<usize>,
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
        let made = self.begin(room, map, stream, visits, n_card);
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
        visits: Vec<usize>,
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
        let n = self.cfg.experts;
        let mut ids = BTreeMap::new();
        for &l in self.at.keys() {
            let slots = n_card(l);
            let mut rows = vec![HOST; ROWS * n];
            let mut sent = Vec::new();
            for id in 0..n {
                match map.slot(l, id as u32) {
                    Some(Slot::Card(s)) if self.room.keeps(l, s, slots) => {
                        (rows[id], rows[2 * n + id]) = (s, s);
                    }
                    _ => {
                        let place = sent.len() as u32;
                        rows[n + id] = place;
                        rows[2 * n + id] = slots as u32 + place;
                        sent.push(id as u32);
                    }
                }
            }
            let at = self.row(l, 0)?;
            // SAFETY: the layer's rows lie in the page (`row`), and no launch reads them: the call
            // before has ended, and this one's launches come after.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rows.as_ptr().cast::<u8>(),
                    self.maps.host_at(at),
                    rows.len() * size_of::<u32>(),
                );
            }
            ids.insert(l, sent);
        }
        let mut call = BulkCall {
            ring,
            visits,
            next: 0,
            ids,
        };
        self.ahead(&mut call)?;
        Ok(call)
    }

    /// Queue the copies the free segments have room for.
    fn ahead(&mut self, call: &mut BulkCall) -> Result<(), GpuError> {
        while call.ring.free()
            && let Some(&l) = call.visits.get(call.next)
        {
            let ids = call.ids.get(&l).ok_or_else(|| unrouted(l))?;
            call.ring.push(self.room.lane_mut(), l, ids)?;
            call.next += 1;
        }
        Ok(())
    }

    /// Layer `l`'s experts as its card route reads them, `stream` waiting for the copies.
    pub fn land(
        &self,
        call: &BulkCall,
        stream: &CudaStream,
        l: usize,
    ) -> Result<RingLayer, GpuError> {
        let seg = call.ring.front()?;
        self.room.lane().wait(seg, stream)?;
        let n = call.ids[&l].len();
        let dev = |row: usize| Ok::<_, GpuError>(self.maps.dev_at(self.row(l, row)?));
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
            half_slots: self.cfg.experts,
            ring_map: dev(1)?,
            union_map: dev(2)?,
            card_map: Some(dev(0)?),
            parts,
            planes: 1,
            batches: if n > 0 { vec![batch] } else { Vec::new() },
        })
    }

    /// Every launch that reads the oldest layer's experts is enqueued: its segment takes the next.
    pub fn read(&mut self, call: &mut BulkCall, stream: &CudaStream) -> Result<(), GpuError> {
        call.ring.pop(self.room.lane(), stream)?;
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
