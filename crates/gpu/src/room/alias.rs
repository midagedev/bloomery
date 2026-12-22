//! One contiguous range over pages other rooms own: a prompt call writes its scratch through it
//! into memory that expert stacks hold the rest of the time ([`crate::host::bulk`]).
//!
//! The driver maps one allocation at several addresses; a write through one of them is seen
//! through another by work that starts after the writing launch or copy has completed. So the
//! range and the stacks never carry work that overlaps in time over one page: the caller withdraws
//! the stacks' slots first, and orders the hand-over on streams and events, in both directions.
//! Each page is mapped once, when the range is made, so a hand-over moves no mapping.

use std::sync::Arc;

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
