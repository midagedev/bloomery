//! A card copy of one store's rows, which a prompt pass reads while pages of the store lie on the host.
//!
//! A step reads the rows one list names, which cross the link once. A prompt's rows read a list each, so
//! in place they would cross it again and again. [`KvStage::bring`] brings a store's rows over once, and for
//! a later launch of the same visit those the stage lacks; the pass writes the store itself, so the stage
//! holds nothing of its own. One stage serves every store of its width in turn, so what it has not brought
//! of one is another's; nothing here names a model.
//!
//! [`KvStage`] holds one tensor's rows on card bytes the load gives it. [`RoomStage`] holds the rows of a
//! store of several buffers, on pages it takes only when a pass is about to read rows on the host
//! ([`RoomStage::open`]) and where the card has them past what it keeps free; the store's own last pages,
//! sent to the host, make that room ([`Roomed::move_past`]) for a pass that reads enough to pay for the
//! move ([`pays_moving`]). Without them the pass reads in place. A call that has room of its own for the
//! rows lends it ([`RoomStage::lend`]).

use std::ops::{Deref, Range};
use std::sync::Arc;

use cuda_core::vmm::{self, VirtualReservation};
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};

use super::host::{HostPage, RawMap};
use super::kv::{CardKeep, RoomTensor};
use super::{Owned, Room, Roomed, Views, driver};
use crate::{DeviceTensor, GpuError};

const WHAT: &str = "kv stage";

/// The card copy ([module doc](self)).
pub struct KvStage<T: DeviceCopy> {
    rows: DeviceTensor<T>,
    held: Held,
}

/// Whose rows a stage holds.
#[derive(Debug, Default)]
struct Held {
    /// The visit whose store the rows are, by the pass's own number for it.
    visit: Option<usize>,
    /// The positions of that store whose rows are here, from the first.
    through: usize,
    /// The visits the stage has been opened for since it was made.
    opened: u64,
}

impl Held {
    fn is(&self, visit: usize) -> bool {
        self.visit == Some(visit)
    }

    fn close(&mut self) {
        self.visit = None;
    }

    /// The rows of visit `visit`'s first `through` positions here once `load` has copied those of the
    /// positions it is given: every one of them, or for the visit whose rows are here those past its last.
    /// The rows are no visit's after a failure.
    fn bring(
        &mut self,
        visit: usize,
        through: usize,
        load: impl FnOnce(Range<usize>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let held = self.is(visit).then_some(self.through);
        self.close();
        load(held.map_or(0, |h| h.min(through))..through)?;
        self.visit = Some(visit);
        self.through = held.map_or(through, |h| h.max(through));
        self.opened += u64::from(held.is_none());
        Ok(())
    }
}

/// Whether launches that read `reads` rows of a store with `host` bytes of its pages on the host, repeats
/// counted, move fewer over the link through a stage of its `live` rows than in place.
pub(crate) fn pays(host: usize, live: usize, reads: usize) -> bool {
    pays_moving((host as u64, 0), live, reads)
}

/// [`pays`] for a stage whose room `short` bytes of the store's card pages make by going to the host first.
///
/// In place the launches bring `host` over the link `reads / live` times, the rows read alike. Through a
/// stage they bring `host` and `short` over once, and `short` crossed once before that. The steps after the
/// launches read `short` in place too, which is not counted: how many follow is not known here.
pub(crate) fn pays_moving((host, short): (u64, u64), live: usize, reads: usize) -> bool {
    let [host, short, live, reads] = [host, short, live as u64, reads as u64].map(u128::from);
    host > 0 && reads * host > live * (host + 2 * short)
}

/// Whether launches that read `reads` rows of a store, repeats counted, move fewer over the link through
/// a stage of its `live` rows than in place. A store all on the card needs no stage.
#[must_use]
pub fn stage_pays<T: DeviceCopy>(store: &RoomTensor<T>, live: usize, reads: usize) -> bool {
    pays(store.mapped().1, live, reads)
}

impl<T: DeviceCopy> KvStage<T> {
    /// A stage of `rows` rows of `cols` values, every one of them on the card, holding no store's.
    ///
    /// # Errors
    ///
    /// The allocation's.
    pub fn new(stream: &CudaStream, rows: usize, cols: usize) -> Result<KvStage<T>, GpuError> {
        Ok(KvStage {
            rows: DeviceTensor::zeroed(stream, rows, cols)?,
            held: Held::default(),
        })
    }

    /// The card bytes the stage holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.rows.buf().num_bytes()
    }

    /// The visits the stage has been opened for since it was made.
    #[must_use]
    pub fn opened(&self) -> u64 {
        self.held.opened
    }

    /// Whether the rows here are visit `visit`'s.
    #[must_use]
    pub fn holds(&self, visit: usize) -> bool {
        self.held.is(visit)
    }

    /// The rows here are no visit's from now on: a store's positions may be written again.
    pub fn close(&mut self) {
        self.held.close();
    }

    /// The rows of `store`'s first `through` positions and its rows `again` here for visit `visit`, in the
    /// order of the room's stream. A position's row is written once, so where the rows here are that
    /// visit's already, only those of the positions past them cross; the rows `again` are written anew by
    /// every launch and cross each time.
    ///
    /// # Errors
    ///
    /// By name, after which the rows here are no visit's: a store of another width, rows past either, and
    /// a row no fit backs.
    pub fn bring(
        &mut self,
        visit: usize,
        store: &RoomTensor<T>,
        through: usize,
        again: Range<usize>,
    ) -> Result<(), GpuError> {
        let KvStage { rows, held } = self;
        held.bring(visit, through, |new| {
            KvStage::load(rows, store, new)?;
            KvStage::load(rows, store, again)
        })
    }

    /// Rows `rows` of `store` copied to the same rows of `ours`, in the order of the room's stream.
    fn load(
        ours: &DeviceTensor<T>,
        store: &RoomTensor<T>,
        rows: Range<usize>,
    ) -> Result<(), GpuError> {
        let theirs = &**store;
        let shapes = [(ours.rows(), ours.cols()), (theirs.rows(), theirs.cols())];
        let most = ours.rows().min(theirs.rows());
        if ours.cols() != theirs.cols() || rows.start > rows.end || rows.end > most {
            return Err(GpuError::shape(
                WHAT,
                format!("rows {rows:?} of a stage and a store of {shapes:?}"),
            ));
        }
        let row = ours.cols() * size_of::<T>();
        let (at, bytes) = (rows.start * row, rows.len() * row);
        let to = ours.buf().cu_deviceptr();
        store.room().by_side(at..at + bytes, |room, from| {
            room.copy(
                to + from.start as u64,
                room.va(0) + from.start as u64,
                from.len(),
            )
        })
    }
}

/// What a card has for a spill room's pages and a stage's ([`RoomStage::card`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CardRoom {
    /// Its free bytes, under the keep's budget.
    pub(crate) free: u64,
    /// The bytes of them the keep leaves free.
    pub(crate) kept: u64,
    /// The bytes its card-only rooms may still back, which a stage's pages never take.
    pub(crate) promised: u64,
    /// The bytes of a page of either.
    pub(crate) page: u64,
}

/// Room lent a stage: its buffers there, and where each of its rooms starts.
struct Lent<V> {
    views: V,
    bases: Vec<u64>,
}

/// A card copy of the rows of stores that hold several buffers ([`Roomed`]), laid out as the stores are, so a
/// launch reads either by the same offsets ([module doc](self)).
pub(crate) struct RoomStage<V: Views> {
    rows: Roomed<V>,
    held: Held,
    in_place: u64,
    /// Room a call lends the stage while it has no pages of its own ([`RoomStage::lend`]).
    lent: Option<Lent<V>>,
}

impl<V: Views> RoomStage<V> {
    /// A stage in `rows`, the buffers of a store's own layout in card rooms with no page of memory yet. Its
    /// pages give way to the rooms the load cannot go on without ([`Roomed::defer`]).
    pub(crate) fn new(mut rows: Roomed<V>) -> RoomStage<V> {
        rows.defer();
        RoomStage {
            rows,
            held: Held::default(),
            in_place: 0,
            lent: None,
        }
    }

    /// The stage's rows lie in `span` from now until [`RoomStage::take_back`], [`RoomStage::whole`] bytes the
    /// caller lends it: `build` makes the buffers it holds at the addresses it is given theirs are at. Nothing
    /// is brought over by this.
    ///
    /// # Errors
    ///
    /// By name: a span of fewer bytes.
    ///
    /// # Safety
    /// `span` stays until [`RoomStage::take_back`] and every launch that read the stage is done, and nothing
    /// else uses it meanwhile.
    pub(crate) unsafe fn lend(
        &mut self,
        span: &DeviceBuffer<u32>,
        build: impl FnOnce(&V, &dyn Fn(u64) -> u64) -> V,
    ) -> Result<(), GpuError> {
        if span.num_bytes() < self.whole() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a span of {} bytes for a stage of {}",
                    span.num_bytes(),
                    self.whole()
                ),
            ));
        }
        self.close();
        let mut at = span.cu_deviceptr();
        let mut bases = Vec::with_capacity(self.rows.rooms.len());
        for room in &self.rows.rooms {
            bases.push(at);
            at += room.card_whole() as u64;
        }
        let to = |ptr: u64| {
            let holds = |r: &Room| (r.va(0)..r.va(0) + r.card_whole() as u64).contains(&ptr);
            let rooms = self.rows.rooms.iter().zip(&bases);
            // An empty buffer lies in no room and is read by no launch.
            (rooms.into_iter().find(|(r, _)| holds(r)))
                .map_or(ptr, |(r, base)| base + ptr - r.va(0))
        };
        let views = build(&self.rows, &to);
        self.lent = Some(Lent { views, bases });
        Ok(())
    }

    /// The lent room given back ([`RoomStage::lend`]): the rows there are no visit's.
    pub(crate) fn take_back(&mut self) {
        if self.lent.take().is_some() {
            self.close();
        }
    }

    /// The card bytes the stage takes when it opens.
    pub(crate) fn whole(&self) -> usize {
        self.rows.card_whole()
    }

    /// The card bytes the stage holds: every one of [`RoomStage::whole`] while it is open, else none.
    pub(crate) fn mapped(&self) -> usize {
        self.rows.mapped()
    }

    /// The visits that read their rows here.
    pub(crate) fn opened(&self) -> u64 {
        self.held.opened
    }

    /// The visits a copy would have paid for that read their rows in place, the stage not open.
    pub(crate) fn in_place(&self) -> u64 {
        self.in_place
    }

    /// Whether the stage has its pages.
    pub(crate) fn is_open(&self) -> bool {
        self.asks() == 0
    }

    /// A room of the stage's, all of them on one device.
    fn room(&self) -> Result<&Room, GpuError> {
        self.rows.rooms.first().ok_or(GpuError::State {
            what: WHAT,
            missing: "a room of the stage's buffers",
        })
    }

    /// What the card has under `keep`, as [`RoomStage::lacks`] and [`RoomStage::short`] read it.
    ///
    /// # Errors
    ///
    /// The card's free bytes unreadable.
    pub(crate) fn card(&self, keep: CardKeep) -> Result<CardRoom, GpuError> {
        let room = self.room()?;
        let promised = room.promised.bytes();
        let held = if keep.hold_growth { promised } else { 0 };
        Ok(CardRoom {
            free: keep.free(room.stream.context())?,
            kept: keep.margin.saturating_add(held),
            promised,
            page: room.page as u64,
        })
    }

    /// The card bytes opening the stage takes: 0 while it is open.
    pub(crate) fn asks(&self) -> u64 {
        self.rows.asks(usize::MAX) as u64
    }

    /// The bytes the card lacks to give `bytes` more and still have what `keep` leaves free: 0 where it has
    /// them.
    ///
    /// # Errors
    ///
    /// The card's free bytes unreadable.
    pub(crate) fn lacks(&self, keep: CardKeep, bytes: u64) -> Result<u64, GpuError> {
        let card = self.card(keep)?;
        Ok(bytes.saturating_add(card.kept).saturating_sub(card.free))
    }

    /// The bytes the card lacks for the stage to open ([`RoomStage::open`]), 0 where it has them: for the
    /// stage's pages and `leave` bytes more past what `keep` leaves free, and for the pages alone past what
    /// the rooms they give way to may still back ([`Room::past_promised`]), which a keep that holds nothing
    /// for those rooms leaves out.
    ///
    /// # Errors
    ///
    /// The card's free bytes unreadable.
    pub(crate) fn short(&self, keep: CardKeep, leave: u64) -> Result<u64, GpuError> {
        let asks = self.asks();
        // The first reading binds the context the second one reads on.
        let kept = self.lacks(keep, asks.saturating_add(leave))?;
        Ok(kept.max(self.room()?.past_promised(asks)?))
    }

    /// Every page of the stage backed, where the card has them and `leave` bytes more past what `keep`
    /// leaves free ([`RoomStage::short`]): whether the stage is open after it. A stage that finds no room
    /// holds no page, and nothing on the card is given up for it. Never inside a capture.
    ///
    /// # Errors
    ///
    /// The card's free bytes unreadable, and a page's failure for any cause but memory.
    pub(crate) fn open(&mut self, keep: CardKeep, leave: u64) -> Result<bool, GpuError> {
        if self.is_open() {
            return Ok(true);
        }
        if self.short(keep, leave)? > 0 {
            return Ok(false);
        }
        match self.rows.grow(None, usize::MAX) {
            Ok(()) => Ok(true),
            Err(GpuError::NoRoom { .. }) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Every page given back to the card, after the device has finished with them. Never inside a capture.
    ///
    /// # Errors
    ///
    /// The room's refusal.
    pub(crate) fn release(&mut self) -> Result<(), GpuError> {
        self.close();
        self.rows.settle_within(0)
    }

    /// The rows here are no visit's from now on: a store's positions may be written again.
    pub(crate) fn close(&mut self) {
        self.held.close();
    }

    /// The buffers that visit `visit`'s launches read `reads` rows of `store`'s first `live` positions from,
    /// repeats counted: the stage's, with those positions' rows brought over in the order of the rooms' stream,
    /// where the visit's rows are here already, or some of them lie on the host and the copy moves fewer over
    /// the link; else the store's own.
    ///
    /// # Errors
    ///
    /// By name, after which the rows here are no visit's: a store of another layout, positions past it, and a
    /// row no fit backs.
    pub(crate) fn read<'a>(
        &'a mut self,
        visit: usize,
        store: &'a Roomed<V>,
        live: usize,
        reads: usize,
    ) -> Result<&'a V, GpuError> {
        if !self.held.is(visit) {
            if !pays(store.host_within(live), live, reads) {
                return Ok(store);
            }
            if self.lent.is_none() && !self.is_open() {
                self.in_place += 1;
                return Ok(store);
            }
        }
        let RoomStage {
            rows, held, lent, ..
        } = self;
        let bases = lent.as_ref().map(|l| l.bases.as_slice());
        held.bring(visit, live, |new| copy_rows((rows, bases), store, new))?;
        Ok(match lent {
            Some(lent) => &lent.views,
            None => rows,
        })
    }
}

/// The rows of the positions `positions` of every buffer of `theirs` copied to the same rows of `ours`, in the
/// order of `theirs`' stream, or to the same rows from the addresses `lent`, one a room of `ours`, in place of
/// its own pages. Refused by name for buffers of another layout, positions past them, and rows
/// `ours` has no page for: they would land on the page every unbacked one shares.
fn copy_rows<V: Views>(
    (ours, lent): (&Roomed<V>, Option<&[u64]>),
    theirs: &Roomed<V>,
    positions: Range<usize>,
) -> Result<(), GpuError> {
    let shape = |r: &super::Run| (r.row, r.per, r.rows);
    let shapes = |v: &Roomed<V>| -> Vec<Vec<_>> {
        (v.rooms.iter().map(|r| r.runs.iter().map(shape).collect())).collect()
    };
    let (to, from) = (shapes(ours), shapes(theirs));
    let past =
        (from.iter().flatten()).any(|&(_, per, rows)| positions.end.div_ceil(per.max(1)) > rows);
    if to != from || past || positions.start > positions.end {
        return Err(GpuError::shape(
            WHAT,
            format!("positions {positions:?} of a stage of {to:?} and a store of {from:?}"),
        ));
    }
    for (i, (to, from)) in ours.rooms.iter().zip(&theirs.rooms).enumerate() {
        let base = match lent {
            Some(bases) => bases.get(i).copied(),
            None => (to.fitted >= positions.end).then(|| to.va(0)),
        };
        let base = base.ok_or(GpuError::State {
            what: WHAT,
            missing: "the stage's pages",
        })?;
        for (a, b) in to.runs.iter().zip(&from.runs) {
            let (at, end) = (b.written_from(positions.start), b.span(positions.end).1);
            from.by_side(at..end, |room, bytes| {
                room.copy(
                    base + (a.at + (bytes.start - b.at)) as u64,
                    room.va(0) + bytes.start as u64,
                    bytes.len(),
                )
            })?;
        }
    }
    Ok(())
}

impl<V: Views> Roomed<V> {
    /// The host bytes of the pages the rows of the first `positions` positions lie on.
    pub(crate) fn host_within(&self, positions: usize) -> usize {
        self.rooms.iter().map(|r| r.host_within(positions)).sum()
    }

    /// The bytes of the pages the rows of the first `positions` positions lie on, backed or not, on either side.
    pub(crate) fn pages_within(&self, positions: usize) -> usize {
        let pages = |r: &Room| r.wanted(positions).iter().filter(|&&w| w).count() * r.page;
        self.rooms.iter().map(pages).sum()
    }

    /// The card bytes [`Roomed::move_past`] would give back.
    pub(crate) fn card_past(&self, positions: usize) -> usize {
        let pages = |r: &Room| r.card_past(positions).len() * r.page;
        self.rooms.iter().map(pages).sum()
    }

    /// Every page of the card's that no row of the first `positions` positions lies on and no other room maps
    /// moved to the host with its rows, at the addresses they had, and its card memory given back. False where
    /// the host has no memory for a room's pages, which stay on the card. Never inside a capture.
    ///
    /// # Errors
    ///
    /// The driver's refusal of a mapping or a copy.
    pub(crate) fn move_past(&mut self, positions: usize) -> Result<bool, GpuError> {
        for room in &mut self.rooms {
            let moving = room.card_past(positions);
            if !room.move_pages(&moving)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The host pages of the first `positions` positions given back, for a store that holds no sequence's
    /// rows: the next fit asks for them anew, of the card first in a room that spills. Never inside a
    /// capture.
    ///
    /// # Errors
    ///
    /// The driver's refusal of a mapping.
    pub(crate) fn host_to_spare(&mut self, positions: usize) -> Result<(), GpuError> {
        (self.rooms.iter_mut()).try_for_each(|r| r.host_to_spare(positions))
    }
}

impl Room {
    /// [`Roomed::host_within`] of this room.
    fn host_within(&self, positions: usize) -> usize {
        self.host_pages(positions).len() * self.page
    }

    /// The host pages the rows of the first `positions` positions lie on.
    fn host_pages(&self, positions: usize) -> Vec<usize> {
        if self.hosted == 0 {
            return Vec::new();
        }
        let wanted = self.wanted(positions);
        let on_host = |i: usize| wanted[i] && self.own(i).is_some_and(Owned::is_host);
        (0..wanted.len()).filter(|&i| on_host(i)).collect()
    }

    /// [`Roomed::host_to_spare`] of this room, after the device has finished every call that could read a
    /// page of it.
    fn host_to_spare(&mut self, positions: usize) -> Result<(), GpuError> {
        let give = self.host_pages(positions);
        if give.is_empty() {
            return Ok(());
        }
        crate::capsync::ctx_sync(self.stream.context(), "room host to spare")?;
        self.stream.context().bind_to_thread()?;
        self.fitted = 0;
        give.into_iter().try_for_each(|i| self.back(i, None))
    }

    /// The pages [`Roomed::move_past`] moves of this room.
    fn card_past(&self, positions: usize) -> Vec<usize> {
        let wanted = self.wanted(positions);
        let on_card = |i: usize| self.own(i).is_some_and(|o| !o.is_host());
        (0..wanted.len())
            .filter(|&i| !wanted[i] && on_card(i) && !self.is_shared(i))
            .collect()
    }

    /// Pages `moving` on host memory that holds the same bytes, in the order of [`Room::own_from`]: the new
    /// pages are made and filled through mappings of their own in a scratch range, so a failure leaves every
    /// page as it was; the context is synchronized before the mappings move and the copies are waited for.
    /// False, nothing moved, where the host has no memory for them.
    fn move_pages(&mut self, moving: &[usize]) -> Result<bool, GpuError> {
        if moving.is_empty() {
            return Ok(true);
        }
        crate::capsync::ctx_sync(self.stream.context(), "room to host")?;
        self.stream.context().bind_to_thread()?;
        let device = self.stream.context().cu_device();
        let scratch = VirtualReservation::new(moving.len() * self.page, self.page)
            .map_err(driver("cuMemAddressReserve"))?;
        // Each entry's mapping drops before its memory, and all before the scratch range.
        let mut fresh = Vec::with_capacity(moving.len());
        for (k, &i) in moving.iter().enumerate() {
            let Ok(page) = HostPage::new(device, self.page) else {
                return Ok(false);
            };
            let own = Owned::Host(Arc::new(page));
            let va = scratch.base() + (k * self.page) as u64;
            let map = RawMap::new(va, self.page, own.handle(), 0)?;
            vmm::set_access(va, self.page, &[device]).map_err(driver("cuMemSetAccess"))?;
            fresh.push((i, map, own, va));
        }
        let sent =
            (fresh.iter()).try_for_each(|&(i, _, _, va)| self.copy(va, self.va(i), self.page));
        let waited = self.stream.synchronize();
        sent?;
        waited?;
        for (i, map, own, _) in fresh {
            drop(map);
            self.back(i, Some(own))?;
        }
        Ok(true)
    }

    /// `run` called with each stretch of the bytes `bytes` whose pages lie on one side, the card or the
    /// host, in order. Refused by name for a page no fit backed.
    fn by_side(
        &self,
        bytes: Range<usize>,
        run: impl Fn(&Room, Range<usize>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let side = |i: usize| {
            self.own(i).map(Owned::is_host).ok_or(GpuError::State {
                what: WHAT,
                missing: "a fit through the rows a stage copies",
            })
        };
        self.stream.context().bind_to_thread()?;
        let mut at = bytes.start;
        while at < bytes.end {
            let host = side(at / self.page)?;
            let mut to = (at / self.page + 1) * self.page;
            while to < bytes.end && side(to / self.page)? == host {
                to += self.page;
            }
            let to = to.min(bytes.end);
            run(self, at..to)?;
            at = to;
        }
        Ok(())
    }
}

impl<T: DeviceCopy> Deref for KvStage<T> {
    type Target = DeviceTensor<T>;

    fn deref(&self) -> &DeviceTensor<T> {
        &self.rows
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cuda_core::DeviceBuffer;

    use super::super::{Backing, Promised, Roomed, Run};
    use super::{Held, RoomStage, pays, pays_moving};
    use crate::room::kv::CardKeep;
    use crate::tensor::WindowMut;
    use crate::{GpuError, room};

    /// A copy pays where rows on the host are read more often than there are rows.
    ///
    /// FAIL-first: without `host > 0` a store all on the card is copied and the first row goes red.
    #[test]
    fn a_copy_pays_for_host_rows_read_more_often_than_they_are_many() {
        assert!(!pays(0, 4, 100), "every page on the card");
        assert!(!pays(1, 4, 4), "each row read once");
        assert!(pays(1, 4, 5), "a row read twice");
    }

    /// The least rows of a call that a copy pays for, over the K/V of Qwen4-35B at a context of 262,144 with
    /// 2,048 rows read a query, 40 pages of 2 MiB every 4,096 positions and the card full at 167,936
    /// [derived]: with the copy's 512 MiB free, and with as many bytes of the K/V sent to the host for it.
    ///
    /// FAIL-first: a rule that leaves out the move, or counts it once, reds the third number of every row.
    #[test]
    fn a_copy_that_sends_pages_to_the_host_pays_for_them() {
        const SHORT: u64 = 512 << 20;
        let least = |short, pages: u64, live| {
            let pays = |rows: &usize| pays_moving((pages << 21, short), live, rows * 2_048);
            (1..=4_096).find(pays)
        };
        for (live, pages, free, moved) in [
            (172_000, 40, 84, 1_159),
            (185_000, 200, 91, 322),
            (245_000, 760, 120, 201),
        ] {
            let got = (least(0, pages, live), least(SHORT, pages, live));
            assert_eq!(got, (Some(free), Some(moved)), "a call that ends at {live}");
        }
        assert_eq!(least(SHORT, 0, 172_000), None, "every page on the card");
    }

    /// A visit's next read brings the rows past its last alone; another visit, a closed stage and a failed copy
    /// bring every row.
    ///
    /// FAIL-first: a `close` that keeps the visit reds the fifth ask, a `bring` that does not close before it
    /// loads the last.
    #[test]
    fn a_visit_brings_its_new_rows_alone() {
        let mut held = Held::default();
        let mut asked = Vec::new();
        let mut bring = |held: &mut Held, visit, through| {
            held.bring(visit, through, |new| {
                asked.push(new);
                Ok(())
            })
            .expect("a copy");
        };
        for (visit, through) in [(3, 5), (3, 9), (3, 7), (4, 9)] {
            bring(&mut held, visit, through);
        }
        held.close();
        bring(&mut held, 4, 9);
        assert_eq!(asked, [0..5, 5..9, 7..7, 0..9, 0..9]);
        assert_eq!((held.opened, held.through), (3, 9));
        let failed = held.bring(4, 12, |_| {
            Err(GpuError::shape("a test", "a copy that fails"))
        });
        assert!(failed.is_err() && !held.is(4), "the rows are no visit's");
    }

    /// A stage of a store of two buffers, two runs each, opens where the card has its bytes and what it is told
    /// to leave, and takes no page elsewhere. Over a store whose pages lie all on the card, on both sides, all
    /// on the host and on both sides after its last positions moved there, a visit's launches read the store's
    /// own rows: in place with none on the host, else from the stage, a second unit's rows with the first's, and
    /// rows written again after a close anew. Released, it holds no page and the store is read in place. Runs
    /// alone (`hw_held_`): the keep is counted from the device's free bytes. The bytes the card's other rooms
    /// may still back are counted before a page is asked for, and host pages given back once their rows are
    /// over are backed on the card by the next fit. Mutants: a copy that stops at the first page of the other
    /// side, one run of each buffer copied, a `close` that keeps the visit, an `open` that does not read
    /// `leave`, a `short` without the promised bytes, a move to the host without the pages' bytes, pages
    /// given back that still count as fitted, and a lent room whose second buffer starts where its first does.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_room_stage_reads_as_its_store_wherever_the_pages_lie() {
        const RUNS: usize = 2;
        const POSITIONS: usize = 32;
        const HALF: usize = POSITIONS / 2 + 1;
        type Planes = [DeviceBuffer<u16>; 2];
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        ctx.bind_to_thread().expect("the context binds");
        crate::tensor::settle_retirements(&stream);
        let page = room::host::page_for(ctx.ordinal()).expect("a page both sides back");
        let row = page / 4;
        let cols = row / 2;
        let build = |backing| -> Roomed<Planes> {
            let runs = [0, 1].map(|h| Run {
                at: h * POSITIONS * row,
                row,
                per: 1,
                rows: POSITIONS,
            });
            let len = RUNS * POSITIONS * cols;
            let what = "the tests' rows";
            Roomed::with_backing(Arc::clone(&stream), len, &runs, what, backing, |b| b)
                .expect("rooms of whole pages")
        };
        let values = |turn: usize, buffer: usize, r: usize| -> Vec<u16> {
            let first = turn * 7 + (buffer * RUNS * POSITIONS + r) * 13;
            (0..cols).map(|c| ((first + c) % 65_521) as u16).collect()
        };
        let write = |store: &mut Roomed<Planes>, turn: usize, from: usize| {
            for (buffer, rows) in store.iter_mut().enumerate() {
                for r in (0..RUNS * POSITIONS).filter(|r| r % POSITIONS >= from) {
                    WindowMut::<u16>::of_mut(rows, r * row, cols)
                        .expect("a row")
                        .copy_from_host(&stream, &values(turn, buffer, r))
                        .expect("a write");
                }
            }
        };
        // The rows `read` holds of the first `live` positions: `turn`'s from position `from` on, else the first's.
        let check = |read: &Planes, live: usize, (turn, from): (usize, usize), arm: &str| {
            for (buffer, held) in read.iter().enumerate() {
                let held = held.to_host_vec(&stream).expect("a read");
                for (r, got) in held.chunks(cols).enumerate() {
                    let at = r % POSITIONS;
                    let turn = if at < from { 0 } else { turn };
                    assert!(
                        at >= live || got == values(turn, buffer, r),
                        "{arm}: buffer {buffer} row {r} of a read of {live}"
                    );
                }
            }
        };

        // Holds the device's one spare page through the readings.
        let _spare = build(Backing::Card);
        let mut stage = RoomStage::new(build(Backing::Card));
        let free = crate::current_mem_info().expect("the free bytes").0 as u64;
        let whole = stage.whole() as u64;
        let leaving = |margin: u64| CardKeep {
            margin,
            ..CardKeep::default()
        };
        for (keep, leave) in [(leaving(free), 0), (leaving(free - 2 * whole), 2 * whole)] {
            let opened = stage.open(keep, leave).expect("the card read");
            assert!(!opened && stage.mapped() == 0, "{keep:?} leaving {leave}");
        }
        // The card's other rooms owed all but the stage's last page of what is free.
        let promised = Promised::on(ctx.cu_device());
        let free = crate::current_mem_info().expect("the free bytes").0 as u64;
        let raise = (free + page as u64 - whole - promised.bytes()) as usize;
        promised.add(raise);
        let short = stage.short(leaving(0), 0);
        let opened = stage.open(leaving(0), 0);
        promised.take(raise);
        assert_eq!(short.expect("the card read"), page as u64);
        assert!(!opened.expect("the card read") && stage.mapped() == 0);
        assert!(stage.open(leaving(0), 0).expect("the card read"));
        assert!(stage.is_open() && stage.mapped() == stage.whole());

        let free = crate::current_mem_info().expect("the free bytes").0 as u64;
        let some = Backing::Spill {
            keep: leaving(free - 11 * page as u64),
        };
        let roomy = Backing::Spill { keep: leaving(0) };
        let arms = [
            ("none on the host", Backing::Card, (true, false)),
            ("some on the host", some, (true, true)),
            ("all on the host", Backing::Host, (false, true)),
            ("the last positions moved", roomy, (true, true)),
        ];
        for (visit, (arm, backing, sides)) in arms.into_iter().enumerate() {
            let mut store = build(backing);
            store.fit(POSITIONS).expect("a fit");
            write(&mut store, 0, 0);
            if backing == roomy {
                // Four rows a page: the pages of positions 8 on are 6 of each run's 8.
                let (held, past) = (store.mapped(), 6 * 2 * RUNS * page);
                assert_eq!((store.host_mapped(), store.card_past(8)), (0, past));
                assert!(store.move_past(8).expect("a move"), "host pages");
                assert_eq!((store.mapped(), store.host_mapped()), (held - past, past));
                assert_eq!((store.host_within(8), store.card_past(8)), (0, 0));
                let own: &Planes = &store;
                check(own, POSITIONS, (0, 0), arm);
            }
            let lies = (store.mapped() > 0, store.host_mapped() > 0);
            assert_eq!(lies, sides, "{arm}");
            let opened = stage.opened();
            for live in [HALF, POSITIONS] {
                let read = stage.read(visit, &store, live, 2 * live).expect("a read");
                let own: &Planes = &store;
                assert_eq!(std::ptr::eq(read, own), visit == 0, "{arm}");
                if visit > 0 {
                    check(read, live, (0, 0), arm);
                }
            }
            assert_eq!(stage.opened() - opened, u64::from(visit > 0), "{arm}");
            if visit == 0 {
                continue;
            }
            write(&mut store, 1, HALF);
            stage.close();
            let read = stage.read(visit, &store, POSITIONS, 2 * POSITIONS);
            check(read.expect("a read"), POSITIONS, (1, HALF), arm);
            stage.close();
            let read = stage.read(visit, &store, POSITIONS, POSITIONS);
            let own: &Planes = &store;
            assert!(
                std::ptr::eq(read.expect("a read"), own),
                "{arm}: each row read once"
            );
        }
        assert_eq!(stage.in_place(), 0);

        let mut store = build(roomy);
        store.fit(POSITIONS).expect("a fit");
        let held = store.mapped();
        assert!(store.move_past(8).expect("a move"), "host pages");
        store.settle_within(usize::MAX).expect("a settle");
        let past = store.host_mapped();
        store.host_to_spare(8).expect("a give-back of no page");
        assert_eq!((store.mapped(), store.host_mapped()), (held - past, past));
        store.host_to_spare(POSITIONS).expect("a give-back");
        assert_eq!((store.mapped(), store.host_mapped()), (held - past, 0));
        store.fit(POSITIONS).expect("a fit");
        assert_eq!((store.mapped(), store.host_mapped()), (held, 0));

        let mut store = build(Backing::Host);
        store.fit(1).expect("a fit");
        let unbacked = stage.read(7, &store, POSITIONS, 2 * POSITIONS);
        let unbacked = unbacked.err().expect("rows no fit backs").to_string();
        assert!(unbacked.contains("a fit through"), "{unbacked}");
        stage.release().expect("a release");
        assert!(!stage.is_open() && stage.mapped() == 0);
        let read = stage.read(7, &store, 1, 2).expect("a read");
        let own: &Planes = &store;
        assert!(std::ptr::eq(read, own), "no stage: in place");
        assert_eq!(stage.in_place(), 1);

        // Room a call lends holds the rows as the stage's own pages did, and gives them back with itself.
        let mut store = build(Backing::Host);
        store.fit(POSITIONS).expect("a fit");
        write(&mut store, 0, 0);
        let words = stage.whole() / size_of::<u32>();
        let span = DeviceBuffer::<u32>::zeroed(&stream, words + 64).expect("a span");
        let at = |b: &DeviceBuffer<u16>, to: &dyn Fn(u64) -> u64| {
            // SAFETY: inside the span, which outlives the stage's use of it below.
            unsafe { crate::tensor::borrowed::<u16>(to(b.cu_deviceptr()), b.len(), &ctx) }
        };
        let moved = |own: &Planes, to: &dyn Fn(u64) -> u64| [at(&own[0], to), at(&own[1], to)];
        let narrow = DeviceBuffer::<u32>::zeroed(&stream, words - 1).expect("a span");
        // SAFETY: refused before anything is built over the span.
        let refused = unsafe { stage.lend(&narrow, moved) };
        assert!(refused.is_err(), "a span of fewer bytes");
        // SAFETY: the span is this test's alone, and it is waited for before it drops.
        unsafe { stage.lend(&span, moved) }.expect("a loan");
        for live in [HALF, POSITIONS] {
            let read = stage.read(8, &store, live, 2 * live).expect("a read");
            let own: &Planes = &store;
            assert!(!std::ptr::eq(read, own), "the lent room");
            check(read, live, (0, 0), "lent");
        }
        assert!(!stage.is_open() && stage.mapped() == 0);
        stage.take_back();
        let read = stage.read(8, &store, 1, 2).expect("a read");
        let own: &Planes = &store;
        assert!(std::ptr::eq(read, own), "given back: in place");
        stream.synchronize().expect("the copies are done");
    }
}
