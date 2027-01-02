//! One contiguous range over pages other rooms own: a prompt call writes its scratch through it
//! into memory that expert stacks hold the rest of the time ([`crate::host::bulk`]).
//!
//! The driver maps one allocation at several addresses; a write through one of them is seen
//! through another by work that starts after the writing launch or copy has completed. So the
//! range and the stacks never carry work that overlaps in time over one page: the caller withdraws
//! the stacks' slots first, and orders the hand-over on streams and events, in both directions.
//! A page keeps its place in the range while its stack holds it, so a hand-over moves no mapping.
//!
//! The range holds its pages' memory, so a page a stack gives up would stay in use. A [`Lease`]
//! is the range as its stacks can take pages out of it: [`super::StackRoom::release_from`] does
//! before it frees them, and every other place stays mapped. The borrower fills the empty places it
//! needs at its next call ([`Lease::lay`]).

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
    /// already, a place past the range or taken. An error leaves the range as it was.
    fn lay(&mut self, at: usize, pages: Vec<Arc<PhysicalAllocation>>) -> Result<(), GpuError> {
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
        // Dropped on an error below, which unmaps the ones made.
        let mut made: Vec<Held> = Vec::with_capacity(n);
        for (place, p) in (at..).zip(pages) {
            made.push((RawMap::new(va(place), self.page, p.handle(), 0)?, p));
        }
        vmm::set_access(va(at), n * self.page, &[self.ctx.cu_device()])
            .map_err(driver("cuMemSetAccess"))?;
        for (place, held) in (at..).zip(made) {
            self.of.insert(held.1.handle(), place);
            self.places[place] = Some(held);
        }
        Ok(())
    }

    /// The places that hold the memory of `handles` empty again, and how many there were. No work
    /// runs over them.
    fn take(&mut self, handles: &[CUmemGenericAllocationHandle]) -> Result<usize, GpuError> {
        self.ctx.bind_to_thread()?;
        let places: Vec<usize> = handles.iter().filter_map(|h| self.of.remove(h)).collect();
        for &place in &places {
            self.places[place] = None;
        }
        Ok(places.len())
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
    /// A call has used the range since the device was last waited for here.
    worked: bool,
    /// The places taken out since the last [`Lease::take_gone`].
    gone: usize,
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
            worked: false,
            gone: 0,
        }))
    }

    fn held(&self) -> MutexGuard<'_, Leased> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The places of `run` that hold no page, as runs of neighbours.
    pub(crate) fn empty(&self, run: Range<usize>) -> Vec<Range<usize>> {
        self.held().map.empty(run)
    }

    /// Whether every place of `run` holds a page.
    pub(crate) fn stands(&self, run: Range<usize>) -> bool {
        self.empty(run).is_empty()
    }

    /// `pages`, in order, at the empty places from `at` on: a mapping call a page and one grant over
    /// all of them. Refused by name, the range as it was: while a call uses it, and a page or a place
    /// that does not fit.
    pub(crate) fn lay(
        &self,
        at: usize,
        pages: Vec<Arc<PhysicalAllocation>>,
    ) -> Result<(), GpuError> {
        let mut l = self.held();
        if l.used {
            return Err(IN_USE);
        }
        l.map.lay(at, pages)
    }

    /// The places `run` as a buffer whose drop frees nothing, a call's until [`Lease::rest`].
    /// Refused by name: the range a call's already, or a place of `run` with no page.
    ///
    /// # Safety
    /// The buffer and every view of it are dropped before [`Lease::rest`], and nothing else uses
    /// the pages meanwhile.
    pub(crate) unsafe fn begin(&self, run: Range<usize>) -> Result<DeviceBuffer<u32>, GpuError> {
        let mut l = self.held();
        if l.used {
            return Err(IN_USE);
        }
        // SAFETY: no page leaves the range until `rest` (`give_up` refuses before it), and the rest
        // is this fn's contract.
        let span = unsafe { l.map.view(run)? };
        (l.used, l.worked) = (true, true);
        Ok(span)
    }

    /// The call is done with the range, and every copy into its pages has landed.
    pub(crate) fn rest(&self) {
        self.held().used = false;
    }

    /// The pages whose memory `handles` names out of the range, behind the work over it: they are
    /// their stack's alone, and every other place stays mapped. Refused by name, the range as it was,
    /// while a call uses it, whichever places it borrowed.
    pub(crate) fn give_up(&self, handles: &[CUmemGenericAllocationHandle]) -> Result<(), GpuError> {
        let mut l = self.held();
        if l.used {
            return Err(IN_USE);
        }
        if l.worked {
            crate::capsync::ctx_sync(&l.map.ctx, "room alias release")?;
            l.worked = false;
        }
        l.gone += l.map.take(handles)?;
        Ok(())
    }

    /// Whether a call uses the range.
    pub(crate) fn used(&self) -> bool {
        self.held().used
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
    /// place. FAIL-first: a release that skips the lease frees the page at the first ask; a range
    /// that ignores its use loses it there.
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
        lease.lay(0, memory).expect("two places");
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
        let taken = room.tail_memory(2 * page, 3 * page).expect("a page");
        assert!(lease.lay(1, taken).is_err(), "a page mapped here already");
        let back = room.tail_memory(3 * page, 4 * page).expect("a page");
        lease.lay(1, back).expect("the empty place");
        assert!(lease.stands(0..2));
        stream.synchronize().expect("the room's work finished");
        // The view goes before the room.
        drop(buf);
        drop(room);
    }
}
