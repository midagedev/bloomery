//! One contiguous range over pages other rooms own: a prompt call writes its scratch through it
//! into memory that expert stacks hold the rest of the time ([`crate::host::bulk`]).
//!
//! The driver maps one allocation at several addresses; a write through one of them is seen
//! through another by work that starts after the writing launch or copy has completed. So the
//! range and the stacks never carry work that overlaps in time over one page: the caller withdraws
//! the stacks' slots first, and orders the hand-over on streams and events, in both directions.
//! A hand-over moves no mapping.
//!
//! The range holds its pages' memory, so a page a stack gives up would stay in use. A [`Lease`]
//! is the range as its stacks can take pages out of it: [`super::StackRoom::release_from`] does
//! before it frees them, and every other place stays mapped. The borrower says at its next call
//! which page lies where ([`Lease::hold`]), and only the places that hold another one are mapped.
//!
//! **What keeps a mapping from going under the card's work** is one record: a call uses the range
//! from [`Lease::begin`] to [`Lease::rest`], and no mapping changes meanwhile. The caller rests it
//! once the copies back into the pages have landed. Those wait for everything the call had the card
//! do in the range, whatever the call came to: its launches, and its copies between the range and the
//! host, which run on streams of their own and which a call that failed leaves on their way
//! ([`crate::host::bulk::BulkHost::give_back`]). So nothing here waits for the card. A stack's release
//! has a second wait of its own: the residency machine drains its copies, behind every launch before
//! them, ahead of any page it frees ([`super::StackRoom::release_from`]'s contract). That one does not
//! reach the copies to and from the host.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cuda_core::sys::CUmemGenericAllocationHandle;
use cuda_core::vmm::{self, PhysicalAllocation, VirtualReservation};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};

use super::host::RawMap;
use super::{WHAT, driver};
use crate::GpuError;

/// A place's mapping, then the hold on the memory under it: dropped in that order.
type Held = (RawMap, Arc<PhysicalAllocation>);

/// The range, a place a page, each empty or a mapping with a hold on its page's memory.
///
/// Field order is drop order: the mappings go before the range.
pub(crate) struct Alias {
    places: Vec<Option<Held>>,
    /// The place of each page mapped, by its memory's handle, which no other memory has meanwhile.
    of: HashMap<CUmemGenericAllocationHandle, usize>,
    page: usize,
    range: VirtualReservation,
    ctx: Arc<CudaContext>,
}

impl Alias {
    /// A range of `places` places on `stream`'s device, each the device's allocation granularity and
    /// empty: addresses, and no memory. Refused by name: no place.
    pub(crate) fn new(stream: &CudaStream, places: usize) -> Result<Alias, GpuError> {
        let ctx = Arc::clone(stream.context());
        ctx.bind_to_thread()?;
        let page = crate::allocation_granularity(ctx.ordinal())?;
        let bytes = (places.checked_mul(page).filter(|&b| b > 0))
            .ok_or_else(|| GpuError::shape(WHAT, format!("an alias of {places} places")))?;
        let range = VirtualReservation::new(bytes, page).map_err(driver("cuMemAddressReserve"))?;
        Ok(Alias {
            places: (0..places).map(|_| None).collect(),
            of: HashMap::new(),
            page,
            range,
            ctx,
        })
    }

    /// `pages`, in order, at the places from `at` on, each empty until now: a mapping call a page and
    /// one grant over all of them. Refused by name: no page, one of another size or mapped here
    /// already, a place past the range or taken. Behind an error the places mapped so far are on the
    /// record, for the caller to clear.
    fn lay(&mut self, at: usize, pages: &[Arc<PhysicalAllocation>]) -> Result<(), GpuError> {
        let n = pages.len();
        let empty = at
            .checked_add(n)
            .and_then(|end| self.places.get(at..end))
            .is_some_and(|places| places.iter().all(Option::is_none));
        let mut named = HashSet::with_capacity(n);
        let mut fits = |p: &Arc<PhysicalAllocation>| {
            let handle = p.handle();
            p.size() == self.page && !self.of.contains_key(&handle) && named.insert(handle)
        };
        if n == 0 || !empty || !pages.iter().all(&mut fits) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{n} pages from place {at} of an alias of {} on: at least one, each of {} bytes \
                     and mapped once, and every place empty",
                    self.places.len(),
                    self.page
                ),
            ));
        }
        self.ctx.bind_to_thread()?;
        let va = |place: usize| self.range.base() + (place * self.page) as u64;
        for (place, p) in (at..).zip(pages) {
            let map = RawMap::new(va(place), self.page, p.handle(), 0)?;
            self.of.insert(p.handle(), place);
            self.places[place] = Some((map, Arc::clone(p)));
        }
        vmm::set_access(va(at), n * self.page, &[self.ctx.cu_device()])
            .map_err(driver("cuMemSetAccess"))
    }

    /// The places that keep `pages` from lying, in order, at those from `at` on: one of these that
    /// holds another page, and one elsewhere that holds one of them.
    fn in_the_way(&self, at: usize, pages: &[Arc<PhysicalAllocation>]) -> Vec<usize> {
        let mut out = Vec::new();
        for (place, p) in (at..).zip(pages) {
            let lies = self.of.get(&p.handle()).copied();
            if lies != Some(place) {
                out.extend(lies);
                out.push(place);
            }
        }
        out
    }

    /// `places` empty. No work runs over them. An error is the driver's, by its call's name: the place
    /// it stopped at and the ones behind it keep their pages, and the hold on their memory.
    fn clear(&mut self, places: impl IntoIterator<Item = usize>) -> Result<(), GpuError> {
        self.ctx.bind_to_thread()?;
        for place in places {
            let Some(at) = self.places.get_mut(place) else {
                continue;
            };
            if let Some((map, memory)) = at {
                map.unmap()?;
                self.of.remove(&memory.handle());
                *at = None;
            }
        }
        Ok(())
    }

    /// The places of `run` that hold no page, as runs of neighbours.
    fn empty(&self, run: Range<usize>) -> Vec<Range<usize>> {
        let mut out: Vec<Range<usize>> = Vec::new();
        for place in run.filter(|&i| self.places.get(i).is_none_or(Option::is_none)) {
            match out.last_mut() {
                Some(r) if r.end == place => r.end += 1,
                _ => out.push(place..place + 1),
            }
        }
        out
    }

    /// The places `run` as one buffer whose drop frees nothing. Refused by name where one of them
    /// holds no page.
    ///
    /// # Safety
    /// The buffer is dropped before the range or any page of `run` leaves it, and two live buffers
    /// that overlap are never used by work that runs at the same time.
    unsafe fn view(&self, run: Range<usize>) -> Result<DeviceBuffer<u32>, GpuError> {
        if run.is_empty() || !self.empty(run.clone()).is_empty() {
            return Err(GpuError::state(
                WHAT,
                "a page at every place a call borrows of the stacks' alias",
            ));
        }
        let words = run.len() * self.page / size_of::<u32>();
        let at = self.range.base() + (run.start * self.page) as u64;
        // SAFETY: every place of the run is mapped (checked above), and the range outlives the buffer
        // (this fn's contract).
        Ok(unsafe { crate::tensor::borrowed(at, words, &self.ctx) })
    }
}

/// An [`Alias`] of stacks' pages that the stacks can take pages out of between a borrower's calls.
pub(crate) struct Lease(Mutex<Leased>);

struct Leased {
    map: Alias,
    /// From a call's [`Lease::begin`] to its [`Lease::rest`], which follows the copies back.
    used: bool,
    /// Why no call borrows the range again: the driver did not unmap a place, and what lies there is
    /// not known.
    stuck: Option<String>,
    /// The places taken out since the last [`Lease::take_gone`].
    gone: usize,
}

impl Leased {
    /// Refused by name: a call uses the range, or a page is stuck in it.
    fn to_lend(&self) -> Result<(), GpuError> {
        if self.used {
            return Err(IN_USE);
        }
        self.stuck.as_ref().map_or(Ok(()), |why| {
            Err(GpuError::protocol(
                WHAT,
                format!(
                    "a page of the experts' slots did not leave the span a prompt call borrows \
                     ({why}); no call borrows it until the model is loaded again"
                ),
            ))
        })
    }

    /// `done`, and no call borrows the range again behind an error in it.
    fn or_stuck<T>(&mut self, done: Result<T, GpuError>) -> Result<T, GpuError> {
        done.inspect_err(|e| self.stuck = Some(e.to_string()))
    }
}

/// A change of the range while a call uses it.
const IN_USE: GpuError = GpuError::State {
    what: WHAT,
    missing: "the settle of a prompt call that borrowed these stacks' pages: it runs, or the \
              experts it lent out have not landed",
};

impl Lease {
    pub(crate) fn new(map: Alias) -> Lease {
        Lease(Mutex::new(Leased {
            map,
            used: false,
            stuck: None,
            gone: 0,
        }))
    }

    fn held(&self) -> MutexGuard<'_, Leased> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether every place of `run` holds a page.
    pub(crate) fn stands(&self, run: Range<usize>) -> bool {
        self.held().map.empty(run).is_empty()
    }

    /// `pages`, in order, at the places from `at` on, and how many of them that mapped: a page that lies
    /// at its place keeps its mapping, and what lies in the way of another is unmapped first. Refused by
    /// name, the range as it was, while a call uses it and behind an unmapping that failed. Behind another
    /// error some of the pages lie at their places, and the next call finds which.
    pub(crate) fn hold(
        &self,
        at: usize,
        pages: &[Arc<PhysicalAllocation>],
    ) -> Result<usize, GpuError> {
        let mut l = self.held();
        l.to_lend()?;
        let out = l.map.in_the_way(at, pages);
        let cleared = l.map.clear(out);
        l.or_stuck(cleared)?;
        let mut mapped = 0;
        for hole in l.map.empty(at..at + pages.len()) {
            let of_hole = &pages[hole.start - at..hole.end - at];
            if let Err(e) = l.map.lay(hole.start, of_hole) {
                let cleared = (l.map.clear(hole))
                    .map_err(|stuck| GpuError::protocol(WHAT, format!("{stuck}, behind {e}")));
                l.or_stuck(cleared)?;
                return Err(e);
            }
            mapped += of_hole.len();
        }
        Ok(mapped)
    }

    /// The places `run` as a buffer whose drop frees nothing, a call's until [`Lease::rest`].
    /// Refused by name: the range a call's already or stuck, or a place of `run` with no page.
    ///
    /// # Safety
    /// The buffer and every view of it are dropped before [`Lease::rest`], and nothing else uses
    /// the pages meanwhile.
    pub(crate) unsafe fn begin(&self, run: Range<usize>) -> Result<DeviceBuffer<u32>, GpuError> {
        let mut l = self.held();
        l.to_lend()?;
        // SAFETY: no page leaves the range until `rest` (`give_up` and `hold` refuse before it), and
        // the rest is this fn's contract.
        let span = unsafe { l.map.view(run)? };
        l.used = true;
        Ok(span)
    }

    /// The call is done with the range: every launch over it and every copy out of it or into it has run,
    /// on whichever stream, and every copy into its pages has landed. From here on mappings change with no
    /// wait for the card.
    pub(crate) fn rest(&self) {
        self.held().used = false;
    }

    /// The pages whose memory `handles` names out of the range: they are their stack's alone, and every
    /// other place stays mapped. Refused by name, the range as it was, while a call uses it, whichever
    /// places it borrowed. Where the driver does not unmap one, its error: the range keeps the memory,
    /// so the stack frees none of `handles`, and no call borrows the range again.
    pub(crate) fn give_up(&self, handles: &[CUmemGenericAllocationHandle]) -> Result<(), GpuError> {
        let mut l = self.held();
        if l.used {
            return Err(IN_USE);
        }
        let places: Vec<usize> = (handles.iter())
            .filter_map(|h| l.map.of.get(h).copied())
            .collect();
        let lay = l.map.of.len();
        let cleared = l.map.clear(places);
        // The places emptied ahead of one the driver did not unmap are gone too.
        l.gone += lay - l.map.of.len();
        l.or_stuck(cleared)
    }

    /// The places [`Lease::give_up`] emptied since the last reading.
    pub(crate) fn take_gone(&self) -> usize {
        std::mem::take(&mut self.held().gone)
    }
}

impl Drop for Alias {
    fn drop(&mut self) {
        // Work over the range ends before its pages unmap; a failed drain stays on the context.
        self.ctx.record_err(crate::capsync::ctx_sync_in_drop(
            &self.ctx,
            "room alias drop",
        ));
        self.places.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::StackRoom;

    /// A stack of four pages lends its last two. While a call's use stands, a release of the last
    /// page is refused by name and frees nothing, the range stands, and no second call begins; once
    /// it rests, the same release takes that page out of the range and frees it. The other place
    /// stays mapped, a call over both is refused by name, and the page backed again takes the empty
    /// place. Asked for in the other order the two pages change places, and both are mapped again.
    /// FAIL-first: a release that skips the lease frees the page at the first ask; a range that
    /// ignores its use loses it there.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_release_waits_for_the_call_that_borrows_the_pages() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        ctx.bind_to_thread().expect("the context binds");
        let page = crate::allocation_granularity(ctx.ordinal()).expect("the granularity");
        let words = 4 * page / size_of::<u32>();
        let (buf, room) =
            StackRoom::new(Arc::clone(&stream), words, "the tests' stack").expect("a room");
        let memory = room.tail_memory(2 * page, 4 * page).expect("two pages");
        let lease = Arc::new(Lease::new(Alias::new(&stream, 3).expect("a range")));
        assert_eq!(lease.hold(0, &memory).expect("two places"), 2);
        drop(memory);
        room.lend(&lease);
        assert!(lease.stands(0..2) && !lease.stands(0..3));

        // SAFETY: dropped before the rest below, and nothing else uses the pages.
        let whole = unsafe { lease.begin(0..2) }.expect("a call's use");
        let refused = room
            .release_from(3 * page)
            .expect_err("a call uses the page");
        assert!(
            refused.to_string().contains("the settle of a prompt call"),
            "{refused}"
        );
        assert_eq!(room.backed().expect("backed"), 4 * page, "nothing freed");
        assert!(lease.stands(0..2), "the range stands");
        // SAFETY: refused.
        assert!(unsafe { lease.begin(0..2) }.is_err(), "one call at a time");

        drop(whole);
        lease.rest();
        let freed = room.release_from(3 * page).expect("no call uses it");
        assert_eq!((freed, lease.take_gone()), (page as u64, 1));
        assert!(
            lease.stands(0..1) && !lease.stands(1..2),
            "the other place stands"
        );
        // SAFETY: refused.
        assert!(unsafe { lease.begin(0..2) }.is_err(), "a place is empty");
        room.restore_from(3 * page, &stream)
            .expect("the page again");
        let mut both = room.tail_memory(2 * page, 4 * page).expect("two pages");
        assert_eq!(lease.hold(0, &both).expect("the empty place"), 1);
        assert!(lease.stands(0..2));
        assert_eq!(lease.hold(0, &both).expect("as they lie"), 0);
        both.reverse();
        assert_eq!(lease.hold(0, &both).expect("the other order"), 2);
        assert_eq!((lease.stands(0..2), lease.take_gone()), (true, 0));
        stream.synchronize().expect("the room's work finished");
        // The view goes before the room.
        drop(buf);
        drop(room);
    }

    /// The driver refuses to unmap the last of a stack's four pages from the range: the release that
    /// asked for the two topmost ones is refused with the call's name and frees neither. The one that
    /// left the range is counted and the range holds the other's memory, and no call borrows the range
    /// again, though every page a smaller one needs is there. Once the driver unmaps it, the same release
    /// frees both. FAIL-first: an unmapping whose failure is printed and no more, one whose place lets go
    /// of the memory ahead of the driver, and a count that an error skips.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_page_that_does_not_unmap_is_not_freed_and_the_span_not_lent_again() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        ctx.bind_to_thread().expect("the context binds");
        let page = crate::allocation_granularity(ctx.ordinal()).expect("the granularity");
        let words = 4 * page / size_of::<u32>();
        let (buf, room) =
            StackRoom::new(Arc::clone(&stream), words, "the tests' stack").expect("a room");
        let memory = room.tail_memory(0, 4 * page).expect("four pages");
        // Who holds the two topmost pages' memory: this test, the stack, the range.
        let holds = || [2, 3].map(|i| Arc::strong_count(&memory[i]));
        let lease = Arc::new(Lease::new(Alias::new(&stream, 4).expect("a range")));
        assert_eq!(lease.hold(0, &memory).expect("four places"), 4);
        room.lend(&lease);
        assert_eq!(holds(), [3, 3]);
        let plant = |bytes: usize| {
            let mut l = lease.held();
            let (map, _) = l.map.places[3].as_mut().expect("the last page's mapping");
            map.plant_bytes(bytes)
        };

        // The driver unmaps no part of a mapping.
        let whole = plant(page / 2);
        let refused = room
            .release_from(2 * page)
            .expect_err("a page stays mapped")
            .to_string();
        assert!(refused.contains("cuMemUnmap"), "{refused}");
        assert_eq!(room.backed().expect("backed"), 4 * page, "nothing freed");
        assert_eq!(holds(), [2, 3], "the range keeps the stuck page's alone");
        assert_eq!(lease.take_gone(), 1, "the page ahead of it left");
        assert!(lease.stands(0..2), "the other pages stand");
        // SAFETY: refused.
        let lent = unsafe { lease.begin(0..2) };
        let why = lent.err().expect("no call borrows the span").to_string();
        assert!(why.contains("did not leave the span"), "{why}");
        assert!(lease.hold(0, &memory[..2]).is_err(), "nor is it fitted");

        assert_eq!(plant(whole), page / 2);
        let bytes = room.release_from(2 * page).expect("the driver unmaps it");
        assert_eq!((bytes, holds()), (2 * page as u64, [1, 1]));
        assert_eq!(lease.take_gone(), 1, "the page that was stuck");
        // SAFETY: refused.
        assert!(unsafe { lease.begin(0..2) }.is_err(), "for good");
        stream.synchronize().expect("the room's work finished");
        // The view goes before the room.
        drop(buf);
        drop(room);
    }
}
