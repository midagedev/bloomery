//! One contiguous range over pages other rooms own: a prompt call writes its scratch through it
//! into memory that expert stacks hold the rest of the time ([`crate::host::bulk`]).
//!
//! The driver maps one allocation at several addresses; a write through one of them is seen
//! through another by work that starts after the writing launch or copy has completed. So the
//! range and the stacks never carry work that overlaps in time over one page: the caller withdraws
//! the stacks' slots first, and orders the hand-over on streams and events, in both directions.
//! Each page is mapped once, when the range is made, so a hand-over moves no mapping.
//!
//! The range holds its pages' memory, so a page a stack gives up would stay in use. A [`Lease`]
//! is the range as its stacks can take it down: [`super::StackRoom::release_from`] does before it
//! frees a page, and the borrower maps what the stacks hold then at its next call.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cuda_core::vmm::{self, PhysicalAllocation, VirtualReservation};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};

use super::host::RawMap;
use super::{WHAT, driver};
use crate::GpuError;

/// The range, its mappings and a hold on every page's memory.
///
/// Field order is drop order: the mappings go before the memory and the range.
pub(crate) struct Alias {
    maps: Vec<RawMap>,
    _pages: Vec<Arc<PhysicalAllocation>>,
    bytes: usize,
    range: VirtualReservation,
    ctx: Arc<CudaContext>,
}

impl Alias {
    /// `pages`, in order, each of the device's allocation granularity, at one range on `stream`'s
    /// device. Load-time only: a page costs a mapping call. Refused by name: no page, or a page of
    /// another size.
    pub(crate) fn new(
        stream: &CudaStream,
        pages: Vec<Arc<PhysicalAllocation>>,
    ) -> Result<Alias, GpuError> {
        let ctx = Arc::clone(stream.context());
        ctx.bind_to_thread()?;
        let page = crate::allocation_granularity(ctx.ordinal())?;
        if pages.is_empty() || pages.iter().any(|p| p.size() != page) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "an alias of {} pages: at least one, each of {page} bytes",
                    pages.len()
                ),
            ));
        }
        let bytes = pages.len() * page;
        let range = VirtualReservation::new(bytes, page).map_err(driver("cuMemAddressReserve"))?;
        let mut maps = Vec::with_capacity(pages.len());
        for (i, p) in pages.iter().enumerate() {
            maps.push(RawMap::new(
                range.base() + (i * page) as u64,
                page,
                p.handle(),
                0,
            )?);
        }
        vmm::set_access(range.base(), bytes, &[ctx.cu_device()])
            .map_err(driver("cuMemSetAccess"))?;
        Ok(Alias {
            maps,
            _pages: pages,
            bytes,
            range,
            ctx,
        })
    }

    /// Bytes of the range.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// `len` elements from byte `at` of the range as a buffer whose drop frees nothing. Refused by
    /// name past the range or off `T`'s alignment.
    ///
    /// # Safety
    /// The buffer is dropped before the range, and two live buffers that overlap are never used by
    /// work that runs at the same time.
    pub(crate) unsafe fn view<T>(
        &self,
        at: usize,
        len: usize,
    ) -> Result<DeviceBuffer<T>, GpuError> {
        let end = len
            .checked_mul(size_of::<T>())
            .and_then(|b| b.checked_add(at));
        if end.is_none_or(|e| e > self.bytes) || !at.is_multiple_of(align_of::<T>()) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{len} elements of {} bytes from byte {at} of an alias of {}",
                    size_of::<T>(),
                    self.bytes
                ),
            ));
        }
        // SAFETY: inside the range (checked above), which outlives the buffer (this fn's contract).
        Ok(unsafe { crate::tensor::borrowed(self.range.base() + at as u64, len, &self.ctx) })
    }
}

/// An [`Alias`] of stacks' pages that the stacks can take down between a borrower's calls.
pub(crate) struct Lease(Mutex<Leased>);

struct Leased {
    /// `None` once a stack gave a page back.
    map: Option<Alias>,
    /// From a call's [`Lease::begin`] to its [`Lease::rest`], which follows the copies back.
    used: bool,
}

impl Lease {
    pub(crate) fn new(map: Alias) -> Lease {
        Lease(Mutex::new(Leased {
            map: Some(map),
            used: false,
        }))
    }

    fn held(&self) -> MutexGuard<'_, Leased> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Bytes of the range; 0 once it is taken down.
    pub(crate) fn bytes(&self) -> usize {
        self.held().map.as_ref().map_or(0, Alias::bytes)
    }

    /// The whole range as a buffer whose drop frees nothing, a call's until [`Lease::rest`].
    /// Refused by name: a call's already, or taken down.
    ///
    /// # Safety
    /// The buffer and every view of it are dropped before [`Lease::rest`], and nothing else uses
    /// the pages meanwhile.
    pub(crate) unsafe fn begin(&self) -> Result<DeviceBuffer<u32>, GpuError> {
        let mut l = self.held();
        let Some(map) = l.map.as_ref().filter(|_| !l.used) else {
            return Err(GpuError::state(
                WHAT,
                "a lease of the stacks' pages that stands and no call uses",
            ));
        };
        // SAFETY: the range stands until `rest` (`dissolve` refuses before it), and the rest is
        // this fn's contract.
        let whole = unsafe { map.view::<u32>(0, map.bytes() / size_of::<u32>())? };
        l.used = true;
        Ok(whole)
    }

    /// The call is done with the range, and every copy into its pages has landed.
    pub(crate) fn rest(&self) {
        self.held().used = false;
    }

    /// Take the range down behind the work over it: its pages are their stacks' alone. Nothing
    /// where it is down already. Refused by name, the range standing, while a call uses it.
    pub(crate) fn dissolve(&self) -> Result<(), GpuError> {
        let mut l = self.held();
        if l.used {
            return Err(GpuError::state(
                WHAT,
                "the settle of a prompt call that borrowed these stacks' pages: it runs, or the \
                 experts it lent out have not landed",
            ));
        }
        l.map = None;
        Ok(())
    }
}

impl Drop for Alias {
    fn drop(&mut self) {
        // Work over the range ends before its pages unmap; a failed drain stays on the context.
        self.ctx.record_err(crate::capsync::ctx_sync_in_drop(
            &self.ctx,
            "room alias drop",
        ));
        self.maps.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::StackRoom;

    /// A stack of four pages lends its last two. While a call's use stands, a release of the last
    /// page is refused by name and frees nothing, the range stands, and no second call begins; once
    /// it rests, the same release takes the range down and frees the page, and nothing begins over
    /// a range that is down. FAIL-first: a release that skips the lease frees the page at the first
    /// ask; a range that ignores its use goes down there.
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
        let lease = Arc::new(Lease::new(Alias::new(&stream, memory).expect("a range")));
        room.lend(&lease);
        assert_eq!(lease.bytes(), 2 * page);

        // SAFETY: dropped before the rest below, and nothing else uses the pages.
        let whole = unsafe { lease.begin() }.expect("a call's use");
        let refused = room
            .release_from(3 * page)
            .expect_err("a call uses the page");
        assert!(
            refused.to_string().contains("the settle of a prompt call"),
            "{refused}"
        );
        assert_eq!(room.backed().expect("backed"), 4 * page, "nothing freed");
        assert_eq!(lease.bytes(), 2 * page, "the range stands");
        // SAFETY: refused.
        assert!(unsafe { lease.begin() }.is_err(), "one call at a time");

        drop(whole);
        lease.rest();
        let freed = room.release_from(3 * page).expect("no call uses it");
        assert_eq!((freed, lease.bytes()), (page as u64, 0));
        // SAFETY: refused.
        assert!(unsafe { lease.begin() }.is_err(), "the range is down");
        stream.synchronize().expect("the room's work finished");
        // The view goes before the room.
        drop(buf);
        drop(room);
    }
}
