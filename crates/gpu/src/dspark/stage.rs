//! The block's staging: the pinned inbox a pass's per-call inputs reach the
//! card through. One pinned host image, one asynchronous copy into its
//! device twin, and typed windows of that twin for the launches ([`Inbox`]).
//! A captured graph reads the twin at fixed addresses; the copy runs on the
//! engine stream right before the launch or the replay, outside any graph.

use std::mem::size_of;

use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, PinnedHostBuffer};

use crate::{Gpu, GpuError, Window, WindowMut};

const WHAT: &str = "dspark::stage";

/// A pass's per-call inputs: `len` elements on the host (pinned) and on the
/// card. The host side is written between calls, one copy moves a prefix of
/// it, and the launches read the device side ([`Inbox::dev`], or typed windows
/// [`Inbox::f32s`], [`Inbox::u32s`] on `Inbox<u32>`).
pub struct Inbox<T: DeviceCopy = u32> {
    host: PinnedHostBuffer<T>,
    dev: DeviceBuffer<T>,
    /// Recorded after each copy: the host side is not written again before
    /// the copy has read it.
    copied: CudaEvent,
}

impl<T: DeviceCopy> Inbox<T> {
    /// A zeroed image of `len` elements on both sides. Load-time only.
    pub fn new(gpu: &Gpu, len: usize) -> Result<Inbox<T>, GpuError> {
        Ok(Inbox {
            host: PinnedHostBuffer::zeroed(gpu.context(), len)?,
            dev: DeviceBuffer::zeroed(gpu.stream(), len)?,
            copied: gpu.context().new_event_with_flags(None)?,
        })
    }

    /// An image whose card side starts with `init` and whose pinned host side
    /// holds `init.len()` zeroed elements for subsequent prefix uploads.
    /// Load-time only.
    pub fn from_host(gpu: &Gpu, init: &[T]) -> Result<Inbox<T>, GpuError> {
        Ok(Inbox {
            host: PinnedHostBuffer::zeroed(gpu.context(), init.len())?,
            dev: DeviceBuffer::from_host(gpu.stream(), init)?,
            copied: gpu.context().new_event_with_flags(None)?,
        })
    }

    /// Device bytes of the image's card side.
    pub fn device_bytes(&self) -> usize {
        self.dev.num_bytes()
    }

    /// The device twin for launches that read the whole buffer.
    pub fn dev(&self) -> &DeviceBuffer<T> {
        &self.dev
    }

    /// The host image, writable once the last copy has read it (blocks until
    /// then; an image never copied is writable at once).
    pub fn host_mut(&mut self) -> Result<&mut [T], GpuError> {
        self.copied.synchronize()?;
        Ok(self.host.as_mut_slice())
    }

    /// Enqueue the copy of host elements `0 .. len` to the same device elements
    /// on `stream`. Asynchronous.
    pub fn upload(&mut self, stream: &CudaStream, len: usize) -> Result<(), GpuError> {
        let shape = || GpuError::Shape {
            what: WHAT,
            detail: format!("an upload of {len} elements of {}", self.host.len()),
        };
        let src = self.host.as_slice().get(..len).ok_or_else(shape)?;
        if len == 0 || len > self.dev.len() {
            return Err(shape());
        }
        let mut dst = WindowMut::of_mut(&mut self.dev, 0, len)?;
        // SAFETY: `src` is pinned memory this inbox owns; it is not written
        // before `copied` (recorded right below, after the copy) has passed
        // ([`Inbox::host_mut`]), nor freed before it ([`Inbox`]'s drop), so
        // the copy reads it whole.
        unsafe { dst.copy_from_host_async_unchecked(stream, src)? };
        self.copied.record(stream)?;
        Ok(())
    }
}

impl Inbox<u32> {
    /// `len` f32 of the device image from word `off`.
    pub fn f32s(&self, off: usize, len: usize) -> Result<Window<'_, f32>, GpuError> {
        Window::of(&self.dev, off * size_of::<u32>(), len)
    }

    /// `len` u32 of the device image from word `off`.
    pub fn u32s(&self, off: usize, len: usize) -> Result<Window<'_, u32>, GpuError> {
        Window::of(&self.dev, off * size_of::<u32>(), len)
    }
}

impl<T: DeviceCopy> Drop for Inbox<T> {
    fn drop(&mut self) {
        // The pinned image outlives any copy still reading it. A failure on
        // the drop path is unreportable and ignored.
        let _ = self.copied.synchronize();
    }
}

/// `v`'s bits into `dst`, then zeros to its end.
pub fn put_f32(dst: &mut [u32], v: &[f32]) {
    let (head, tail) = dst.split_at_mut(v.len().min(dst.len()));
    for (d, x) in head.iter_mut().zip(v) {
        *d = x.to_bits();
    }
    tail.fill(0);
}
