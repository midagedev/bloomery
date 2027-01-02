//! Device-resident buffers with the shapes the kernels' launch contracts
//! speak in, allocated once and reused across steps (docs/gpu-design.md
//! decision 4: nothing is allocated inside `step`, so a captured graph can
//! replay against fixed addresses).

use crate::GpuError;
use crate::graph::cu;
use crate::room::elastic::{no_buffer, no_pinned};
use cuda_core::{
    CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, PinnedHostBuffer, sys,
};
use runtime::words::stream_words;
use std::marker::PhantomData;
use std::mem::{ManuallyDrop, align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Check the base alignment of a buffer read or written as vectors of `V`.
pub fn check_alignment<V, T>(
    what: &'static str,
    name: &'static str,
    buf: &DeviceBuffer<T>,
) -> Result<(), GpuError> {
    let align = align_of::<V>() as u64;
    let at = buf.cu_deviceptr();
    if !at.is_multiple_of(align) {
        return Err(GpuError::shape(
            what,
            format!("{name} at {at:#x} is not {align}-byte aligned"),
        ));
    }
    Ok(())
}

/// A non-owning window of `len` `T` at device address `ptr` in `ctx`. The
/// launches read it exactly as they read a buffer of their own; its storage is
/// borrowed, so dropping it frees nothing, and an access still in flight keeps
/// only the handle alive.
///
/// # Safety
///
/// - `ptr .. ptr + len * size_of::<T>()` must be memory the device reaches in
///   `ctx` — a `cuMemAlloc` allocation or a host-mapped one — aligned for `T`.
/// - That memory must outlive the window and stay in place: a captured graph
///   bakes the address in.
pub unsafe fn window<T>(
    ptr: sys::CUdeviceptr,
    len: usize,
    ctx: &Arc<CudaContext>,
) -> ManuallyDrop<DeviceBuffer<T>> {
    // SAFETY: the range is the caller's contract.
    ManuallyDrop::new(unsafe { borrowed(ptr, len, ctx) })
}

/// A buffer of `len` `T` at device address `ptr` in `ctx` over memory the caller
/// owns: its storage is borrowed (`Owner::Borrowed`), so a drop frees nothing.
/// `DeviceBuffer::from_raw_parts` would own the range and free it, and its
/// `into_raw_parts` refuses an allocation a copy still holds in flight.
///
/// # Safety
///
/// [`window`]'s contract.
pub(crate) unsafe fn borrowed<T>(
    ptr: sys::CUdeviceptr,
    len: usize,
    ctx: &Arc<CudaContext>,
) -> DeviceBuffer<T> {
    let bytes = len.checked_mul(size_of::<T>()).unwrap_or_else(|| {
        panic!(
            "borrowed buffer: {len} × {} B overflows usize",
            size_of::<T>()
        )
    });
    // SAFETY: the range is the caller's contract.
    let storage =
        unsafe { cuda_core::RawDeviceBuffer::borrowed_from_raw_parts(ptr, bytes, ctx.clone()) };
    // SAFETY: the memory is the caller's and initialized before any read;
    // `from_storage` refuses an address not aligned for `T`, and that panics by name.
    unsafe { DeviceBuffer::<T>::from_storage(storage, len) }.unwrap_or_else(|e| {
        panic!(
            "borrowed buffer of {len} × {} B at {ptr:#x} refused: {e}",
            size_of::<T>()
        )
    })
}

/// A non-owning window of `len` `T` at `byte_off` of a live parent buffer,
/// borrowed for the window's lifetime: the launches read it exactly as they
/// read a buffer of its own, and dropping it frees nothing — the parent
/// frees the allocation after the window is gone.
///
/// [`Window::of`] checks the span and the offset, so a window cannot leave
/// its parent or start misaligned for `T`. This is the shared form, over a
/// parent borrowed shared: it derefs to `&DeviceBuffer<T>` only. A window to
/// write through is a [`WindowMut`], from [`WindowMut::of_mut`], which takes
/// the parent exclusively.
pub struct Window<'a, T> {
    buf: ManuallyDrop<DeviceBuffer<T>>,
    _parent: PhantomData<&'a ()>,
}

impl<T> Deref for Window<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.buf
    }
}

impl<T> Drop for Window<'_, T> {
    fn drop(&mut self) {
        // SAFETY: `buf` is taken once, here, and never read again.
        let buf = unsafe { ManuallyDrop::take(&mut self.buf) };
        // The window owns no memory: its storage is borrowed, so the drop
        // releases the handles and frees nothing.
        drop(buf);
    }
}

impl<T> Window<'_, T> {
    /// `len` `T` of `parent` from byte `byte_off`, shared with the parent's
    /// other readers.
    pub fn of<P>(
        parent: &DeviceBuffer<P>,
        byte_off: usize,
        len: usize,
    ) -> Result<Window<'_, T>, GpuError> {
        Ok(Window {
            buf: cut(parent, byte_off, len, "Window::of")?,
            _parent: PhantomData,
        })
    }

    /// The window's buffer as a plain non-owning handle, past its borrow: for
    /// a parent that moves beside its windows rather than staying borrowed
    /// (an arena cut at load).
    ///
    /// # Safety
    ///
    /// - The parent must stay alive and in place — the same allocation, not
    ///   freed — for as long as the handle is used.
    /// - The handle's owner owes it, exactly once, the release this window's
    ///   `Drop` would have done: dropping the buffer, which releases the
    ///   context handle and frees nothing.
    pub(crate) unsafe fn into_handle(mut self) -> ManuallyDrop<DeviceBuffer<T>> {
        // SAFETY: `buf` is taken once, here; `self` is forgotten right below,
        // so its drop cannot take it again.
        let buf = ManuallyDrop::new(unsafe { ManuallyDrop::take(&mut self.buf) });
        std::mem::forget(self);
        buf
    }
}

/// A [`Window`] over a parent held exclusively: the form a staging copy or a
/// launch writes through. Holding the parent's exclusive borrow for the
/// window's lifetime is what makes handing out `&mut DeviceBuffer<T>` sound;
/// the checks and the release on drop are [`Window::of`]'s.
pub struct WindowMut<'a, T> {
    window: Window<'a, T>,
}

impl<T> Deref for WindowMut<'_, T> {
    type Target = DeviceBuffer<T>;

    fn deref(&self) -> &DeviceBuffer<T> {
        &self.window.buf
    }
}

impl<T> DerefMut for WindowMut<'_, T> {
    fn deref_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.window.buf
    }
}

impl<T> WindowMut<'_, T> {
    /// [`Window::of`] over a parent held exclusively: the form a staging copy
    /// writes through.
    pub fn of_mut<P>(
        parent: &mut DeviceBuffer<P>,
        byte_off: usize,
        len: usize,
    ) -> Result<WindowMut<'_, T>, GpuError> {
        Ok(WindowMut {
            window: Window {
                buf: cut(parent, byte_off, len, "WindowMut::of_mut")?,
                _parent: PhantomData,
            },
        })
    }

    /// A window over `len` `T` at device address `ptr` in `ctx`, memory the
    /// caller owns (a mapped page, a buffer it also writes through): the
    /// launches read and write it as [`window`]'s, and dropping it releases
    /// the context handle and frees nothing.
    ///
    /// # Safety
    ///
    /// [`window`]'s contract, and the caller orders every access to the
    /// memory through this window against its other handles to it.
    pub unsafe fn from_raw(ptr: sys::CUdeviceptr, len: usize, ctx: &Arc<CudaContext>) -> Self {
        WindowMut {
            window: Window {
                // SAFETY: the range is the caller's contract.
                buf: unsafe { window(ptr, len, ctx) },
                _parent: PhantomData,
            },
        }
    }
}

/// The checked cut the window constructors share: `len` `T` at `byte_off`,
/// inside `parent` and on `T`'s alignment, as a non-owning buffer of
/// `parent`'s context. Each constructor ties the result to `parent`'s
/// borrow, so the parent stays in place for the window's lifetime.
fn cut<T, P>(
    parent: &DeviceBuffer<P>,
    byte_off: usize,
    len: usize,
    what: &'static str,
) -> Result<ManuallyDrop<DeviceBuffer<T>>, GpuError> {
    let (size, align) = (size_of::<T>(), align_of::<T>());
    let refuse = |detail: String| GpuError::Shape { what, detail };
    if len == 0 {
        return Err(refuse(format!("a window of 0 {size}-byte values")));
    }
    if !byte_off.is_multiple_of(align) {
        return Err(refuse(format!(
            "byte {byte_off}, not a multiple of {align}, a {size}-byte value's alignment"
        )));
    }
    let end = len
        .checked_mul(size)
        .and_then(|bytes| bytes.checked_add(byte_off))
        .ok_or_else(|| refuse(format!("{len} × {size} B at byte {byte_off} overflows")))?;
    let parent_bytes = parent.num_bytes();
    if end > parent_bytes {
        return Err(refuse(format!(
            "{len} × {size} B at byte {byte_off} in a {parent_bytes}-byte parent"
        )));
    }
    let off = u64::try_from(byte_off).map_err(|_| refuse(format!("byte {byte_off} passes u64")))?;
    // SAFETY: the span `off .. off + len × size` lies inside `parent`'s
    // allocation and starts aligned for `T` (each refused above); the
    // constructors tie the window to `parent`'s borrow, so the parent stays
    // in place until the window is gone.
    Ok(unsafe { window::<T>(parent.cu_deviceptr() + off, len, parent.context()) })
}

/// The geometry of one 2-D copy between a device buffer and host memory:
/// `rows` runs of `width` bytes, the device's `dev_pitch` bytes apart and the
/// host's `host_pitch` bytes apart. A strided store (the planes of a KV
/// cache) moves as one call instead of one a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pitched {
    pub width: usize,
    pub rows: usize,
    pub dev_pitch: usize,
    pub host_pitch: usize,
}

impl Pitched {
    /// The bytes a side spans, its first byte to its last: the rows' pitch
    /// times all but the last, and the last's width.
    fn span(&self, pitch: usize) -> Option<usize> {
        self.rows
            .checked_sub(1)?
            .checked_mul(pitch)?
            .checked_add(self.width)
    }

    /// Refused by name unless the copy moves something, the rows do not
    /// overlap, and both spans lie inside the `dev_len` bytes of the device
    /// buffer past `dev_off` and the `host_len` bytes of the host's.
    fn check(
        &self,
        what: &'static str,
        dev_off: usize,
        dev_len: usize,
        host_len: usize,
    ) -> Result<(), GpuError> {
        let refuse = |detail: String| GpuError::Shape { what, detail };
        if self.width == 0 || self.rows == 0 {
            return Err(refuse(format!(
                "{} rows of {} bytes",
                self.rows, self.width
            )));
        }
        if self.rows > 1 && (self.dev_pitch < self.width || self.host_pitch < self.width) {
            return Err(refuse(format!(
                "{} rows of {} bytes at pitches of {} (device) and {} (host) overlap",
                self.rows, self.width, self.dev_pitch, self.host_pitch
            )));
        }
        let dev_span = self.span(self.dev_pitch);
        let host_span = self.span(self.host_pitch);
        let dev_end = dev_span.and_then(|d| d.checked_add(dev_off));
        if dev_end.is_none_or(|e| e > dev_len) || host_span.is_none_or(|h| h > host_len) {
            return Err(refuse(format!(
                "{} rows of {} bytes (device pitch {}, host pitch {}) from byte {dev_off} of a \
                 {dev_len}-byte buffer into {host_len} host bytes",
                self.rows, self.width, self.dev_pitch, self.host_pitch
            )));
        }
        Ok(())
    }

    /// The driver's descriptor of the copy. Device to host when `to_host`.
    fn descriptor(
        &self,
        dev: sys::CUdeviceptr,
        host: *mut u8,
        to_host: bool,
    ) -> sys::CUDA_MEMCPY2D {
        let device = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
        let on_host = sys::CUmemorytype_enum_CU_MEMORYTYPE_HOST;
        sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: if to_host { device } else { on_host },
            srcHost: if to_host {
                std::ptr::null()
            } else {
                host.cast_const().cast()
            },
            srcDevice: if to_host { dev } else { 0 },
            srcArray: std::ptr::null_mut(),
            srcPitch: if to_host {
                self.dev_pitch
            } else {
                self.host_pitch
            },
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: if to_host { on_host } else { device },
            dstHost: if to_host {
                host.cast()
            } else {
                std::ptr::null_mut()
            },
            dstDevice: if to_host { 0 } else { dev },
            dstArray: std::ptr::null_mut(),
            dstPitch: if to_host {
                self.host_pitch
            } else {
                self.dev_pitch
            },
            WidthInBytes: self.width,
            Height: self.rows,
        }
    }
}

/// The value host memory holds before a device-to-host copy lands in it
/// ([`host_filled`]). Never zero: a zero fill comes back from the allocator
/// as pages nothing has written yet. A value no copy overwrote reads as this,
/// not as a plausible zero.
pub trait HostFill: DeviceCopy + Copy {
    const FILL: Self;
}

impl HostFill for f32 {
    const FILL: f32 = f32::NAN;
}

impl HostFill for u16 {
    const FILL: u16 = u16::MAX;
}

impl HostFill for u32 {
    const FILL: u32 = u32::MAX;
}

/// `n` [`HostFill::FILL`] values in host memory whose every page the host has
/// written: the pageable destination of a device-to-host copy. A card that
/// reaches pageable memory through the host's page tables (GB10's unified
/// memory) faults on each page a copy is the first to write, one page at a
/// time; a new allocation nothing has written is such pages. A large one is
/// advised onto huge pages first ([`os::advise_huge_within`]). `h2d_probe --arm readback`
/// (`bloomery-gpu-gates`) times a readback into each kind of destination.
#[must_use]
pub fn host_filled<T: HostFill>(n: usize) -> Vec<T> {
    let mut host = Vec::with_capacity(n);
    os::advise_huge_within(host.spare_capacity_mut());
    host.resize(n, T::FILL);
    host
}

/// [`host_filled`] for a state kept beside a loaded model, where every seat's save copies into: every page is written on
/// either kind of card, and only the advice differs. Such a state is hundreds of MB made anew each time while the
/// model's experts and the page cache hold the host's memory. A card across PCIe copies into base pages
/// here: under the advice the kernel compacts memory for each huge page it has not free, inside the first
/// write (measured on a 251 GiB host with 4.7 GiB free, saves of 0.66 GB: 0.10 s for the first, 1.6 to
/// 2.5 s for the next four, 3,343 compaction stalls). An integrated card keeps the advice, its copies walk
/// the host's page tables.
pub fn host_filled_beside<T: HostFill>(stream: &CudaStream, n: usize) -> Result<Vec<T>, GpuError> {
    if crate::raw_device_integrated(stream.context().cu_device())? {
        return Ok(host_filled(n));
    }
    Ok(vec![T::FILL; n])
}

/// `src` read back into a new [`host_filled`] `Vec`: a readback the caller
/// keeps. Blocking.
pub fn to_host<T: HostFill>(
    stream: &CudaStream,
    src: &DeviceBuffer<T>,
) -> Result<Vec<T>, GpuError> {
    let mut host = host_filled(src.len());
    src.copy_to_host(stream, &mut host)?;
    Ok(host)
}

/// `len` zeroed elements of page-locked host memory in `ctx`, for the buffer `what` names
/// (`cuMemAllocHost (the upload ring)`). The driver refuses it with the code it refuses the
/// card's memory with, so a refusal says it was the host's ([`crate::GpuError::NoBuffer`]).
pub fn pinned_zeroed<T: DeviceCopy>(
    ctx: &Arc<CudaContext>,
    len: usize,
    what: &'static str,
) -> Result<PinnedHostBuffer<T>, GpuError> {
    PinnedHostBuffer::zeroed(ctx, len)
        .map_err(|e| no_pinned(what, len.saturating_mul(size_of::<T>()), e))
}

/// Reusable page-locked host staging buffer paired with a completion event for
/// asynchronous host-to-device uploads without `stream.synchronize()` stalls.
/// This is the single owner of the pinned-host + completion-event invariant
/// across GPU crates (`dspark::stage::Inbox` and `qwen3moe::scratch::Inbox`
/// both compose it with a device twin).
pub struct PinnedStage<T: DeviceCopy> {
    host: PinnedHostBuffer<T>,
    copied: CudaEvent,
}

impl<T: DeviceCopy> PinnedStage<T> {
    /// Allocate a zeroed pinned staging buffer of `len` elements in `ctx`.
    pub fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, GpuError> {
        Ok(Self {
            host: pinned_zeroed(ctx, len, "cuMemAllocHost (PinnedStage)")?,
            copied: ctx.new_event_with_flags(None)?,
        })
    }

    /// Capacity of the pinned host buffer in elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.host.len()
    }

    /// Whether the pinned host buffer has zero capacity.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// Wait for the previous async upload (if any) to finish reading the host
    /// buffer, then return a writable slice of the pinned memory.
    pub fn host_mut(&mut self) -> Result<&mut [T], GpuError> {
        self.copied.synchronize()?;
        Ok(self.host.as_mut_slice())
    }

    /// The pinned bytes as they stand, for a reader: an upload in flight reads them too.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.host.as_slice()
    }

    /// Enqueue an asynchronous copy of `len` elements from `src_off` of the
    /// pinned buffer into `dst` starting at element `dst_off` on `stream` and
    /// record the completion event.
    pub fn upload_range(
        &mut self,
        stream: &CudaStream,
        src_off: usize,
        dst: &mut DeviceBuffer<T>,
        dst_off: usize,
        len: usize,
    ) -> Result<(), GpuError> {
        if len == 0
            || src_off
                .checked_add(len)
                .is_none_or(|end| end > self.host.len())
            || dst_off.checked_add(len).is_none_or(|end| end > dst.len())
        {
            return Err(GpuError::shape(
                "PinnedStage::upload_range",
                format!(
                    "upload of {len} elements from {src_off} into dst({}) at {dst_off} from host({})",
                    dst.len(),
                    self.host.len()
                ),
            ));
        }
        let mut win = WindowMut::of_mut(dst, dst_off * size_of::<T>(), len)?;
        let src = &self.host.as_slice()[src_off..src_off + len];
        // SAFETY: `src` is pinned host memory owned by `self`; `host_mut` and
        // `Drop` both synchronize `self.copied` before overwriting or freeing.
        unsafe { win.copy_from_host_async_unchecked(stream, src)? };
        self.copied.record(stream)?;
        Ok(())
    }

    /// The pinned buffer lent out: its elements, for the caller to deal out to other threads,
    /// and what uploads a part of them handed back, on `stream` alone. Waits for the uploads
    /// before it.
    pub fn lend(
        &mut self,
        stream: &CudaStream,
    ) -> Result<(&mut [T], LentUploads<'_, T>), GpuError> {
        self.copied.synchronize()?;
        let host = self.host.as_mut_slice();
        let span = host.as_ptr_range();
        Ok((
            host,
            LentUploads {
                stream: stream.cu_stream(),
                span,
                copied: &self.copied,
                _loan: PhantomData,
            },
        ))
    }

    /// Enqueue an asynchronous copy of the first `len` elements into `dst`
    /// starting at element `dst_off` on `stream` and record the completion event.
    pub fn upload_at(
        &mut self,
        stream: &CudaStream,
        dst: &mut DeviceBuffer<T>,
        dst_off: usize,
        len: usize,
    ) -> Result<(), GpuError> {
        self.upload_range(stream, 0, dst, dst_off, len)
    }

    /// Enqueue an asynchronous copy of the first `len` elements into the front
    /// of `dst` on `stream` and record the completion event.
    pub fn upload_into(
        &mut self,
        stream: &CudaStream,
        dst: &mut DeviceBuffer<T>,
        len: usize,
    ) -> Result<(), GpuError> {
        self.upload_at(stream, dst, 0, len)
    }

    /// Copy `vals` into the pinned buffer (waiting for any prior upload first)
    /// and enqueue an asynchronous upload into `dst` starting at `dst_off`.
    pub fn write_and_upload_at(
        &mut self,
        stream: &CudaStream,
        dst: &mut DeviceBuffer<T>,
        dst_off: usize,
        vals: &[T],
    ) -> Result<(), GpuError> {
        let len = vals.len();
        let host = self.host_mut()?;
        let Some(slot) = host.get_mut(..len) else {
            return Err(GpuError::shape(
                "PinnedStage::write_and_upload_at",
                format!("upload of {len} elements into host({})", host.len()),
            ));
        };
        slot.copy_from_slice(vals);
        self.upload_at(stream, dst, dst_off, len)
    }

    /// Copy `vals` into the pinned buffer (waiting for any prior upload first)
    /// and enqueue an asynchronous upload into the front of `dst`.
    pub fn write_and_upload(
        &mut self,
        stream: &CudaStream,
        dst: &mut DeviceBuffer<T>,
        vals: &[T],
    ) -> Result<(), GpuError> {
        self.write_and_upload_at(stream, dst, 0, vals)
    }
}

/// The uploads of a [`PinnedStage`] lent out ([`PinnedStage::lend`]).
pub struct LentUploads<'a, T> {
    /// The loan's one stream, compared and never called: `copied` holds the last copy's place in
    /// one stream's order, and says nothing of a copy on another.
    stream: sys::CUstream,
    span: std::ops::Range<*const T>,
    copied: &'a CudaEvent,
    /// The loan's own lifetime and no shorter one: a part lent on for less than the loan could be
    /// written again under its copy.
    _loan: PhantomData<*mut &'a mut [T]>,
}

impl<'a, T: DeviceCopy> LentUploads<'a, T> {
    /// Enqueue an asynchronous copy of `part`, elements of the lent buffer, into `dst` from
    /// element `dst_off` on `stream`, and record the completion event. The part is given up:
    /// nobody writes it until the buffer is asked for again. Refused by name: a stream that is
    /// not the loan's, and elements outside the lent buffer.
    pub fn upload(
        &self,
        stream: &CudaStream,
        part: &'a mut [T],
        dst: &mut DeviceBuffer<T>,
        dst_off: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "LentUploads::upload";
        if stream.cu_stream() != self.stream {
            return Err(GpuError::shape(
                WHAT,
                "a copy on another stream than the buffer was lent for".to_string(),
            ));
        }
        let at = part.as_ptr_range();
        if at.start < self.span.start || at.end > self.span.end {
            return Err(GpuError::shape(
                WHAT,
                format!("{} elements outside the lent buffer", part.len()),
            ));
        }
        let mut win = WindowMut::of_mut(dst, dst_off * size_of::<T>(), part.len())?;
        // SAFETY: `part` lies in the stage's pinned buffer (checked above) and is borrowed for
        // as long as the stage is, so nothing writes it before the stage is free again; and the
        // stage's `host_mut`, `lend` and `Drop` each wait for `copied`, recorded behind the copy
        // on the stream of every copy of the loan (checked above), before they hand out, write or
        // free it.
        unsafe { win.copy_from_host_async_unchecked(stream, part)? };
        self.copied.record(stream)?;
        Ok(())
    }
}

impl<T: DeviceCopy> Drop for PinnedStage<T> {
    fn drop(&mut self) {
        // The pinned image outlives any copy still reading it. A failure on
        // the drop path is unreportable and ignored.
        let _ = self.copied.synchronize();
    }
}

/// Enqueue an asynchronous 32-bit device memset of `count` words of `dst`
/// starting at word `off` to `val` on `stream` (`cuMemsetD32Async`): zero host
/// staging, zero stream wait.
pub fn fill_u32_async(
    stream: &CudaStream,
    dst: &mut DeviceBuffer<u32>,
    (off, count): (usize, usize),
    val: u32,
) -> Result<(), GpuError> {
    if count == 0 || off.checked_add(count).is_none_or(|end| end > dst.len()) {
        return Err(GpuError::shape(
            "tensor::fill_u32_async",
            format!(
                "fill of {count} u32 words at {off} in a {}-word buffer",
                dst.len()
            ),
        ));
    }
    let ptr = dst.cu_deviceptr() + (off * size_of::<u32>()) as u64;
    // SAFETY: `off + count <= dst.len()` and `ptr` is 4-byte aligned on `stream`'s context.
    let rc = unsafe { sys::cuMemsetD32Async(ptr, val, count, stream.cu_stream()) };
    cu(rc, "cuMemsetD32Async")
}

/// Write `val` asynchronously to a single-word `DeviceBuffer<u32>` on `stream`
/// (`cuMemsetD32Async`): refuses a buffer of any length other than 1.
pub fn write_u32_async(
    stream: &CudaStream,
    dst: &mut DeviceBuffer<u32>,
    val: u32,
) -> Result<(), GpuError> {
    if dst.len() != 1 {
        return Err(GpuError::shape(
            "tensor::write_u32_async",
            format!("1-word u32 write into a {}-word buffer", dst.len()),
        ));
    }
    fill_u32_async(stream, dst, (0, 1), val)
}

/// Reusable page-locked host readback buffer paired with a completion event for
/// asynchronous device-to-host copies without pageable bounce copies or per-call
/// heap allocations.
pub struct PinnedRead<T: DeviceCopy> {
    host: PinnedHostBuffer<T>,
    copied: CudaEvent,
}

impl<T: DeviceCopy> PinnedRead<T> {
    /// Allocate a zeroed pinned readback buffer of `len` elements in `ctx`.
    pub fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, GpuError> {
        Ok(Self {
            host: pinned_zeroed(ctx, len, "cuMemAllocHost (PinnedRead)")?,
            copied: ctx.new_event_with_flags(None)?,
        })
    }

    /// Read the whole device buffer `src` asynchronously into the pinned buffer
    /// and wait on the completion event, returning the host slice.
    pub fn read_all(
        &mut self,
        stream: &CudaStream,
        src: &DeviceBuffer<T>,
    ) -> Result<&[T], GpuError> {
        self.start(stream, src)?;
        self.landed()
    }

    /// Enqueue the copy of the whole device buffer `src` into the pinned buffer; its values are
    /// [`PinnedRead::landed`]'s.
    pub fn start(&mut self, stream: &CudaStream, src: &DeviceBuffer<T>) -> Result<(), GpuError> {
        if src.len() != self.host.len() {
            return Err(GpuError::shape(
                "PinnedRead::read_all",
                format!(
                    "device buffer len {} does not match pinned readback len {}",
                    src.len(),
                    self.host.len()
                ),
            ));
        }
        // SAFETY: `self.host` has exact length `src.len()`; its values are read behind
        // `self.copied` alone ([`PinnedRead::landed`]), and `Drop` synchronizes
        // `self.copied` before freeing.
        unsafe { src.copy_to_pinned_host_async(stream, &mut self.host)? };
        Ok(self.copied.record(stream)?)
    }

    /// Wait for the last copy enqueued and return the host slice.
    pub fn landed(&mut self) -> Result<&[T], GpuError> {
        self.copied.synchronize()?;
        Ok(self.host.as_slice())
    }

    /// Read `len` elements starting at element `offset` from `src` into the
    /// front of the pinned buffer via async 2D copy and wait on the event.
    pub fn read_range(
        &mut self,
        stream: &CudaStream,
        src: &DeviceBuffer<T>,
        offset: usize,
        len: usize,
    ) -> Result<&[T], GpuError> {
        if len == 0 || len > self.host.len() || offset + len > src.len() {
            return Err(GpuError::shape(
                "PinnedRead::read_range",
                format!(
                    "read {offset}..{} of device({}) into host({})",
                    offset + len,
                    src.len(),
                    self.host.len()
                ),
            ));
        }
        let bytes = len * size_of::<T>();
        let shape = Pitched {
            width: bytes,
            rows: 1,
            dev_pitch: bytes,
            host_pitch: bytes,
        };
        // SAFETY: `self.host` is pinned memory of at least `bytes` bytes;
        // `self.copied` is synchronized immediately below before reading.
        unsafe {
            dtoh_2d(
                stream,
                src,
                offset * size_of::<T>(),
                self.host.as_mut_slice().as_mut_ptr().cast(),
                bytes,
                shape,
            )?;
        }
        self.copied.record(stream)?;
        self.copied.synchronize()?;
        Ok(&self.host.as_slice()[..len])
    }
}

impl<T: DeviceCopy> Drop for PinnedRead<T> {
    fn drop(&mut self) {
        let _ = self.copied.synchronize();
    }
}

/// Enqueue the 2-D copy `shape` from `dev` (from byte `dev_off`) to the host
/// memory at `host`, `host_len` bytes of it: one call for a strided store.
/// Refused by name, nothing enqueued, when either span leaves its buffer.
///
/// The destination that costs only the copy is page-locked memory of `dev`'s
/// context (a pinned buffer or an extent of one). A pageable one costs its
/// pages too, so it is [`host_filled`] first.
///
/// # Safety
///
/// - `host .. host + host_len` must be writable.
/// - Nothing may read, write or free it until the copy has completed: an
///   event recorded on `stream` after this call and waited for, or a
///   synchronize of `stream`.
pub unsafe fn dtoh_2d<D>(
    stream: &CudaStream,
    dev: &DeviceBuffer<D>,
    dev_off: usize,
    host: *mut u8,
    host_len: usize,
    shape: Pitched,
) -> Result<(), GpuError> {
    shape.check("dtoh_2d", dev_off, dev.num_bytes(), host_len)?;
    let at = dev.cu_deviceptr() + dev_off as u64;
    let copy = shape.descriptor(at, host, true);
    // SAFETY: both spans lie inside their buffers (checked above); the
    // descriptor is read at the call; the host side's contract is the
    // caller's.
    let rc = unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) };
    cu(rc, "cuMemcpy2DAsync_v2 (device to host)")
}

/// Enqueue the 2-D copy `shape` from the host memory at `host`, `host_len`
/// bytes of it, to `dev` (from byte `dev_off`): one call for a strided store.
/// Refused by name, nothing enqueued, when either span leaves its buffer.
///
/// # Safety
///
/// - `host .. host + host_len` must be readable.
/// - It must not be written or freed until the copy has completed: a
///   synchronize of `stream`, or an event recorded on it after this call and
///   waited for. (A pageable source is copied out by the driver before the
///   call returns, but the caller does not rely on it.)
pub unsafe fn htod_2d<D>(
    stream: &CudaStream,
    dev: &mut DeviceBuffer<D>,
    dev_off: usize,
    host: *const u8,
    host_len: usize,
    shape: Pitched,
) -> Result<(), GpuError> {
    shape.check("htod_2d", dev_off, dev.num_bytes(), host_len)?;
    let at = dev.cu_deviceptr() + dev_off as u64;
    let copy = shape.descriptor(at, host.cast_mut(), false);
    // SAFETY: both spans lie inside their buffers (checked above); the
    // descriptor is read at the call; the host side's contract is the
    // caller's.
    let rc = unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) };
    cu(rc, "cuMemcpy2DAsync_v2 (host to device)")
}

/// The 2-D copy `shape` from `src` to the front of `dst`, done when this returns: an upload of
/// rows that leaves out what lies between them.
pub fn upload_2d<T: DeviceCopy>(
    stream: &CudaStream,
    dst: &mut DeviceBuffer<T>,
    src: &[T],
    shape: Pitched,
) -> Result<(), GpuError> {
    let (host, len) = (src.as_ptr().cast(), size_of_val(src));
    // SAFETY: `src` is borrowed until this returns, and the stream has done the copy by then.
    unsafe { htod_2d(stream, dst, 0, host, len, shape)? };
    stream.synchronize()?;
    Ok(())
}

/// The check of a device-to-device 2-D copy ([`dtod_2d`]): `shape` read with
/// `dev_pitch` as the source's pitch and `host_pitch` as the destination's,
/// the source span from byte `src_off` of `src_len` bytes and the destination
/// span from byte `dst_off` of `dst_len`. Refused by name as [`Pitched`]'s own
/// check refuses, and when `dst_off` is past the destination's end.
fn dtod_check(
    shape: &Pitched,
    (src_off, src_len): (usize, usize),
    (dst_off, dst_len): (usize, usize),
) -> Result<(), GpuError> {
    const WHAT: &str = "dtod_2d";
    let dst_room = dst_len
        .checked_sub(dst_off)
        .ok_or_else(|| GpuError::Shape {
            what: WHAT,
            detail: format!(
                "a destination offset of byte {dst_off} past its {dst_len}-byte buffer (pitch {})",
                shape.host_pitch
            ),
        })?;
    shape.check(WHAT, src_off, src_len, dst_room)
}

/// Enqueue the 2-D copy `shape` from device buffer `src` (from byte
/// `src_off`) to device buffer `dst` (from byte `dst_off`): `shape.rows` runs
/// of `shape.width` bytes, `shape.dev_pitch` bytes apart in the source and
/// `shape.host_pitch` bytes apart in the destination. One call regroups a
/// strided layout (token-major rows into head-major runs). Refused by name,
/// nothing enqueued, when either span leaves its buffer ([`dtod_check`]).
/// Asynchronous on `stream`; the two buffers are distinct
/// borrows, so the spans never overlap.
pub fn dtod_2d<S, D>(
    stream: &CudaStream,
    (src, src_off): (&DeviceBuffer<S>, usize),
    (dst, dst_off): (&mut DeviceBuffer<D>, usize),
    shape: Pitched,
) -> Result<(), GpuError> {
    dtod_check(
        &shape,
        (src_off, src.num_bytes()),
        (dst_off, dst.num_bytes()),
    )?;
    let device = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
    let copy = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: device,
        srcHost: std::ptr::null(),
        srcDevice: src.cu_deviceptr() + src_off as u64,
        srcArray: std::ptr::null_mut(),
        srcPitch: shape.dev_pitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: device,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst.cu_deviceptr() + dst_off as u64,
        dstArray: std::ptr::null_mut(),
        dstPitch: shape.host_pitch,
        WidthInBytes: shape.width,
        Height: shape.rows,
    };
    // SAFETY: both spans lie inside their buffers (checked above), the
    // buffers are distinct borrows that outlive the enqueue on `stream`'s
    // order, and the descriptor is read at the call.
    let rc = unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) };
    cu(rc, "cuMemcpy2DAsync_v2 (device to device)")
}

/// `n` f32 of `src` copied into `dst`, one row: a tap's or a checkpoint's
/// copy of a value the step leaves. Asynchronous on `stream`; refused by
/// name, nothing enqueued, when either span leaves its buffer
/// ([`dtod_2d`]'s own check).
pub fn copy_row(
    stream: &CudaStream,
    src: &DeviceBuffer<f32>,
    dst: &mut DeviceBuffer<f32>,
    n: usize,
) -> Result<(), GpuError> {
    let width = n * 4;
    dtod_2d(
        stream,
        (src, 0),
        (dst, 0),
        Pitched {
            width,
            rows: 1,
            dev_pitch: width,
            host_pitch: width,
        },
    )
}

/// One device allocation cut into `N` consecutive parts, each of which the
/// launches read and write as a buffer of its own, while a launch handed the
/// whole writes every part at once — a gemv over row-concatenated weights
/// fills each projection's output in place. The parts are [`window`]s into
/// the whole, which this type owns: they live exactly as long as it does
/// and free nothing.
pub struct PartedBuffer<T, const N: usize> {
    parts: [ManuallyDrop<DeviceBuffer<T>>; N],
    whole: DeviceBuffer<T>,
}

impl<T: DeviceCopy, const N: usize> PartedBuffer<T, N> {
    /// A zero-filled allocation of `lens` summed, part `i` the `lens[i]`
    /// elements after the parts before it. Load-time only.
    pub fn zeroed(stream: &CudaStream, lens: [usize; N]) -> Result<Self, GpuError> {
        let refuse = || GpuError::shape("PartedBuffer::zeroed", format!("parts {lens:?}"));
        // Each part's byte offset, and the total in elements.
        let mut offs = [0u64; N];
        let mut total = 0usize;
        for (off, &len) in offs.iter_mut().zip(&lens) {
            let bytes = total.checked_mul(size_of::<T>()).ok_or_else(refuse)?;
            *off = u64::try_from(bytes).map_err(|_| refuse())?;
            total = total.checked_add(len).ok_or_else(refuse)?;
        }
        let whole = DeviceBuffer::<T>::zeroed(stream, total)?;
        let base = whole.cu_deviceptr();
        let mut i = 0;
        let parts = lens.map(|len| {
            let off = offs[i];
            i += 1;
            // SAFETY: the part spans `len` elements from byte `off` of `whole`,
            // inside its `total` (the sum of `lens`); `whole` is a `cuMemAlloc`
            // allocation aligned for `T`, owned by `self` and freed after the
            // windows, which free nothing.
            unsafe { window::<T>(base + off, len, whole.context()) }
        });
        Ok(PartedBuffer { parts, whole })
    }
}

impl<T, const N: usize> PartedBuffer<T, N> {
    /// The whole allocation, every part in order.
    pub fn whole(&self) -> &DeviceBuffer<T> {
        &self.whole
    }

    /// The whole allocation, for a launch that writes every part.
    pub fn whole_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.whole
    }

    /// Part `i` (`i < N`).
    pub fn part(&self, i: usize) -> &DeviceBuffer<T> {
        &self.parts[i]
    }

    /// Part `i` (`i < N`), for a launch that writes it alone.
    pub fn part_mut(&mut self, i: usize) -> &mut DeviceBuffer<T> {
        &mut self.parts[i]
    }
}

impl<T, const N: usize> Drop for PartedBuffer<T, N> {
    fn drop(&mut self) {
        for part in &mut self.parts {
            // SAFETY: each window is taken once, here, and never read again;
            // it is dropped (the context handle with it) and no memory is
            // freed — `whole` frees the allocation after this.
            let buf = unsafe { ManuallyDrop::take(part) };
            drop(buf);
        }
    }
}

/// A 2-D device tensor: `rows * cols` elements of `T`, row-major, uploaded
/// once. The element type is whatever the consuming kernel loads (`u32`
/// words for the K-quant gemvs, `f32` for activations, `u16` for F16 KV).
/// A window over a quantized stack's bytes alone may hold fewer words
/// ([`DeviceTensor::stack_of`]).
pub struct DeviceTensor<T> {
    buf: DeviceBuffer<T>,
    rows: usize,
    cols: usize,
}

impl<T: DeviceCopy> DeviceTensor<T> {
    /// Upload `data` (exactly `rows * cols` elements) on `stream`. This is a
    /// load-time operation: `from_host` synchronizes, so it must never run
    /// inside a graph capture.
    pub fn upload(
        stream: &CudaStream,
        data: &[T],
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if data.len() != rows * cols {
            return Err(GpuError::shape(
                "DeviceTensor::upload",
                format!("data.len() {} != rows*cols = {}*{}", data.len(), rows, cols),
            ));
        }
        let buf = DeviceBuffer::from_host(stream, data)
            .map_err(|e| no_buffer("DeviceTensor::upload", Some(size_of_val(data)), e))?;
        Ok(DeviceTensor { buf, rows, cols })
    }

    /// Zero-filled tensor (scratch / KV). Load-time only, like `upload`.
    pub fn zeroed(stream: &CudaStream, rows: usize, cols: usize) -> Result<Self, GpuError> {
        let buf = DeviceBuffer::zeroed(stream, rows * cols).map_err(|e| {
            no_buffer(
                "DeviceTensor::zeroed",
                Some(rows * cols * size_of::<T>()),
                e,
            )
        })?;
        Ok(DeviceTensor { buf, rows, cols })
    }

    /// A tensor whose bytes are what the allocation held, for a load-time
    /// buffer a copy writes whole: the memset [`DeviceTensor::zeroed`]
    /// enqueues would only be written over. Load-time only, like `zeroed`;
    /// `stream`'s context must be current.
    ///
    /// # Safety
    ///
    /// Every one of the `rows * cols` elements must be written on `stream`
    /// before anything reads the tensor, and a tensor whose writing failed
    /// must be dropped unread.
    pub(crate) unsafe fn unfilled(
        stream: &CudaStream,
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        let size = rows
            .checked_mul(cols)
            .and_then(|len| Some((len, len.checked_mul(size_of::<T>())?)));
        let Some((len, bytes)) = size else {
            let detail = format!("{rows} rows of {cols} elements pass usize bytes");
            return Err(GpuError::shape("DeviceTensor::unfilled", detail));
        };
        // No allocation is made for no bytes, which the driver refuses: a
        // null pointer the drop skips, as `zeroed` gives.
        let ptr = if bytes == 0 {
            0
        } else {
            // SAFETY: the stream's context is current and `bytes` is positive.
            unsafe { cuda_core::memory::malloc_sync(bytes) }
                .map_err(|e| no_buffer("DeviceTensor::unfilled", Some(bytes), e))?
        };
        // SAFETY: `ptr` owns this context's allocation of `len` elements, or
        // is null for no bytes; the buffer takes it over and frees it on drop.
        let buf = unsafe { DeviceBuffer::from_raw_parts(ptr, len, stream.context().clone()) };
        Ok(DeviceTensor { buf, rows, cols })
    }

    /// A `rows × cols` tensor over memory it does not own, for a launcher
    /// that takes a tensor: [`window`] with a shape. Give it back with
    /// [`DeviceTensor::release`].
    ///
    /// # Panics
    ///
    /// Panics when `rows * cols` overflows `usize`: the window's length is
    /// that product, and a wrapped length must not reach the launches.
    ///
    /// # Safety
    ///
    /// [`window`]'s contract, for the `rows * cols` `T` at `ptr`.
    pub unsafe fn window(
        ptr: sys::CUdeviceptr,
        rows: usize,
        cols: usize,
        ctx: &Arc<CudaContext>,
    ) -> ManuallyDrop<DeviceTensor<T>> {
        let len = rows.checked_mul(cols).unwrap_or_else(|| {
            panic!("DeviceTensor::window: rows {rows} × cols {cols} overflows usize")
        });
        // SAFETY: the span is the caller's, under `window`'s contract.
        let buf = unsafe { window::<T>(ptr, len, ctx) };
        ManuallyDrop::new(DeviceTensor {
            buf: ManuallyDrop::into_inner(buf),
            rows,
            cols,
        })
    }

    /// Give back a [`DeviceTensor::window`]: its handle on the context is
    /// dropped and no memory is freed.
    pub fn release(t: ManuallyDrop<DeviceTensor<T>>) {
        drop(ManuallyDrop::into_inner(t).buf);
    }

    /// A `rows × cols` window of `parent` from byte `byte_off`, for a
    /// launcher that takes a tensor: [`Window::of`]'s checks, with the shape
    /// on top. The window borrows `parent`; dropping it releases the context
    /// handle, as a [`DeviceTensor::window`] caller's
    /// [`DeviceTensor::release`] does.
    pub fn window_of<P>(
        parent: &DeviceBuffer<P>,
        byte_off: usize,
        rows: usize,
        cols: usize,
    ) -> Result<TensorWindow<'_, T>, GpuError> {
        let what = "DeviceTensor::window_of";
        let len = rows
            .checked_mul(cols)
            .filter(|len| *len > 0)
            .ok_or_else(|| GpuError::shape(what, format!("{rows} × {cols} values")))?;
        Ok(TensorWindow {
            tensor: Some(DeviceTensor {
                buf: ManuallyDrop::into_inner(cut(parent, byte_off, len, what)?),
                rows,
                cols,
            }),
            _parent: PhantomData,
        })
    }

    /// A `rows × cols` tensor that owns `buf`, which holds exactly that many
    /// elements: refused by name otherwise.
    pub(crate) fn from_buf(
        buf: DeviceBuffer<T>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if rows.checked_mul(cols) != Some(buf.len()) {
            let detail = format!("a buffer of {} elements for {rows} × {cols}", buf.len());
            return Err(GpuError::shape("DeviceTensor::from_buf", detail));
        }
        Ok(DeviceTensor { buf, rows, cols })
    }

    /// The tensor's buffer, the tensor gone.
    pub(crate) fn into_buf(self) -> DeviceBuffer<T> {
        self.buf
    }

    /// Row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Elements per row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The flat buffer the generated launchers take (`&DeviceBuffer<T>` for
    /// `&[T]` kernel parameters).
    pub fn buf(&self) -> &DeviceBuffer<T> {
        &self.buf
    }

    /// Writable view for `DisjointSlice<T>` / `&mut [T]` kernel parameters.
    pub fn buf_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.buf
    }
}

impl DeviceTensor<u32> {
    /// The first `bytes` of `parent` as a quantized stack of `rows` rows back
    /// to back, for a launcher that takes one: its `cols` are the words a row
    /// of an uploaded stack takes ([`stream_words`]), its buffer the words of
    /// `bytes` and no more. A row that is no whole number of words makes
    /// `rows * cols` larger than that, and the upload pads its buffer up to it
    /// with zeros; behind these bytes stands another stack. The launchers hold
    /// a stack to its bytes, so they read no word past the last row's.
    /// Refused by name: no rows or bytes, and bytes past `parent`.
    pub fn stack_of<P>(
        parent: &DeviceBuffer<P>,
        rows: usize,
        bytes: usize,
    ) -> Result<TensorWindow<'_, u32>, GpuError> {
        let what = "DeviceTensor::stack_of";
        let words = stream_words(bytes as u64, rows as u64)
            .and_then(|words| usize::try_from(words).ok())
            .ok_or_else(|| GpuError::shape(what, format!("{bytes} bytes in {rows} rows")))?;
        Ok(TensorWindow {
            tensor: Some(DeviceTensor {
                buf: ManuallyDrop::into_inner(cut(parent, 0, bytes.div_ceil(4), what)?),
                rows,
                cols: words / rows,
            }),
            _parent: PhantomData,
        })
    }
}

/// A `rows × cols` non-owning window of `parent` from byte `byte_off`,
/// borrowed for the window's lifetime, for a launcher that takes a tensor:
/// [`DeviceTensor::window_of`]'s checked cut with the shape on top. Dropping
/// it frees nothing — the parent frees the allocation after the window is
/// gone.
///
/// Like [`Window::of`], this is the shared form, over a parent borrowed
/// shared: it derefs to `&DeviceTensor<T>` only.
pub struct TensorWindow<'p, T> {
    tensor: Option<DeviceTensor<T>>,
    _parent: PhantomData<&'p ()>,
}

impl<T> Deref for TensorWindow<'_, T> {
    type Target = DeviceTensor<T>;

    fn deref(&self) -> &DeviceTensor<T> {
        // `Some` for the window's whole life; only `Drop` takes it.
        self.tensor.as_ref().expect("a live tensor window")
    }
}

impl<T> Drop for TensorWindow<'_, T> {
    fn drop(&mut self) {
        // The window owns no memory: the tensor is dropped, the context
        // handle with it, and nothing is freed — the parent frees the
        // allocation after the window is gone.
        if let Some(t) = self.tensor.take() {
            drop(t.buf);
        }
    }
}

/// The largest K a [`Q8Act`] takes: the planner's cap on a q8_1 column
/// ([`model::placement::kernels::Q8_ACT_MAX_K`]).
pub(crate) const Q8ACT_MAX_K: usize = model::placement::kernels::Q8_ACT_MAX_K;

/// The values of one q8_1 super-block of a [`Q8Act`] or a `GemmAct` column: two blocks of 128, the
/// unit a K-quant site's width is whole in.
pub(crate) const Q8ACT_SB: usize = 256;

/// The most columns a per-slot [`Q8Act`] takes ([`Q8Act::with_slots`]):
/// every routed slot of a prompt batch — the host union's `UNION_MAX_COLS`
/// tokens at eight slots each, GLM-5.3-Flash's (V4.1 routes six) — the down
/// input of the batch's grouped experts.
pub(crate) const Q8ACT_MAX_SLOTS: usize = 4096;
const _: () = assert!(Q8ACT_MAX_SLOTS == model::moe::UNION_MAX_COLS * 8);

/// The most token columns a tier's staged block activation takes
/// ([`Q8Act::with_tier_cols`]): a block of the widest batch port a body
/// opens, a ubatch of 4,096 positions.
pub(crate) const TIER_ACT_MAX_COLS: usize = 4096;

/// q8_1 activation scratch for up to `m` columns of `k` values each. One
/// set per distinct input site: sites that read the same activation
/// (gate·up, q·kv_a) share one (decision 2, as the CPU engine does).
///
/// `k` is a multiple of 256 with 256 <= k <= [`Q8ACT_MAX_K`]. The cap is a
/// sanity bound, not a layout limit: every index the layout computes stays far
/// inside u32 at the cap, and the one kernel that stages a K-sized array
/// (`swiglu_nvfp4_32`'s dynamic shared Q8 cache) holds its byte count at the
/// cap in its launch contract (`gemm/nvfp4mma.rs`). With
/// n_sb = k/256 super-blocks per row, buffer sizes in elements per column
/// are: q3 `64 * ceil(n_sb/2)` u64, q4 `256 * ceil(n_sb/4)` u32,
/// q6 `128 * ceil(n_sb/2)` u32, s8 `8 * n_sb` i32, d8 `2 * n_sb` f32.
/// The q3/q6 buffers are permuted per 2-super-block group and q4 per
/// 4-super-block group; a partial final group (n_sb odd, or n_sb not a
/// multiple of 4) leaves the group's tail slots allocated but never written
/// or read — hence the ceil. At k = 2048 (n_sb = 8) these are 256 u64 /
/// 512 / 512 / 64 / 16 per column.
pub struct Q8Act {
    pub(crate) q3: DeviceBuffer<u64>,
    pub(crate) q4: DeviceBuffer<u32>,
    pub(crate) q6: DeviceBuffer<u32>,
    pub(crate) s8: DeviceBuffer<i32>,
    pub(crate) d8: DeviceBuffer<f32>,
    m: usize,
    k: usize,
}

impl Q8Act {
    /// Allocate scratch for `m` (1..=8) columns of `k` values. Load-time
    /// only.
    pub fn with_k(stream: &CudaStream, m: usize, k: usize) -> Result<Self, GpuError> {
        if !(1..=8).contains(&m) {
            return Err(GpuError::shape(
                "Q8Act::with_k",
                format!("1 <= m <= 8, got {m}"),
            ));
        }
        Q8Act::alloc("Q8Act::with_k", stream, m, k)
    }

    /// Allocate scratch for `cols` (1..=[`Q8ACT_MAX_SLOTS`]) columns of `k`
    /// values, one per expert slot: the input of a `_sel` down over several
    /// tokens' slots, which reads column `s` for slot `s`, and of the
    /// quantizer that writes it. The multi-column gemvs refuse more than
    /// eight columns by their own check. Load-time only.
    pub fn with_slots(stream: &CudaStream, cols: usize, k: usize) -> Result<Self, GpuError> {
        if !(1..=Q8ACT_MAX_SLOTS).contains(&cols) {
            return Err(GpuError::shape(
                "Q8Act::with_slots",
                format!("1 <= cols <= {Q8ACT_MAX_SLOTS}, got {cols}"),
            ));
        }
        Q8Act::alloc("Q8Act::with_slots", stream, cols, k)
    }

    /// Allocate scratch for `cols` (1..=[`TIER_ACT_MAX_COLS`]) token columns
    /// of `k` values: an expert tier's staged block of a prompt batch, one
    /// column a token, which the batch port's tier leg quantizes on the tier
    /// card. Load-time only.
    pub fn with_tier_cols(stream: &CudaStream, cols: usize, k: usize) -> Result<Self, GpuError> {
        if !(1..=TIER_ACT_MAX_COLS).contains(&cols) {
            return Err(GpuError::shape(
                "Q8Act::with_tier_cols",
                format!("1 <= cols <= {TIER_ACT_MAX_COLS}, got {cols}"),
            ));
        }
        Q8Act::alloc("Q8Act::with_tier_cols", stream, cols, k)
    }

    /// The super-blocks of a column of `k` values, `k` checked as `what`.
    fn super_blocks(what: &'static str, k: usize) -> Result<usize, GpuError> {
        if !k.is_multiple_of(Q8ACT_SB) || !(Q8ACT_SB..=Q8ACT_MAX_K).contains(&k) {
            return Err(GpuError::shape(
                what,
                format!(
                    "k must be a multiple of {Q8ACT_SB} in {Q8ACT_SB}..={Q8ACT_MAX_K}, got {k}"
                ),
            ));
        }
        Ok(k / Q8ACT_SB)
    }

    /// A column's q3 plane words and scales of `k` values, as the planes
    /// hold them column after column ([`Q8Act::q3`], [`Q8Act::d8`]).
    pub(crate) fn q3_d8_words(k: usize) -> Result<(usize, usize), GpuError> {
        let n_sb = Q8Act::super_blocks("Q8Act::q3_d8_words", k)?;
        Ok((64 * n_sb.div_ceil(2), 2 * n_sb))
    }

    /// The planes for `m` columns of `k` values, `k` checked here.
    fn alloc(
        what: &'static str,
        stream: &CudaStream,
        m: usize,
        k: usize,
    ) -> Result<Self, GpuError> {
        let n_sb = Q8Act::super_blocks(what, k)?;
        Ok(Q8Act {
            q3: DeviceBuffer::zeroed(stream, m * 64 * n_sb.div_ceil(2))?,
            q4: DeviceBuffer::zeroed(stream, m * 256 * n_sb.div_ceil(4))?,
            q6: DeviceBuffer::zeroed(stream, m * 128 * n_sb.div_ceil(2))?,
            s8: DeviceBuffer::zeroed(stream, m * 8 * n_sb)?,
            d8: DeviceBuffer::zeroed(stream, m * 2 * n_sb)?,
            m,
            k,
        })
    }

    pub fn m(&self) -> usize {
        self.m
    }

    /// Read as a form of its first `m` columns, 1 to the count it was made with: what the launches
    /// that take their columns from [`Q8Act::m`] run. The planes hold column after column, so those
    /// columns are a form of `m` columns'.
    pub(crate) fn take_cols(&mut self, m: usize) -> Result<(), GpuError> {
        let made = self.d8.len() / (2 * self.n_sb());
        if !(1..=made).contains(&m) {
            return Err(GpuError::shape(
                "Q8Act::take_cols",
                format!("{m} columns of a form made with {made}"),
            ));
        }
        self.m = m;
        Ok(())
    }

    pub(crate) fn k(&self) -> usize {
        self.k
    }

    /// The device bytes of a form of `m` columns of `k` values, as the constructors allocate it
    /// and [`Q8Act::device_bytes`] reads it: a plan's count before any is made. `k` is a whole
    /// number of super-blocks.
    #[must_use]
    pub const fn bytes_at(m: usize, k: usize) -> usize {
        let n_sb = k / Q8ACT_SB;
        m * (64 * n_sb.div_ceil(2) * size_of::<u64>()
            + (256 * n_sb.div_ceil(4) + 128 * n_sb.div_ceil(2)) * size_of::<u32>()
            + 8 * n_sb * size_of::<i32>()
            + 2 * n_sb * size_of::<f32>())
    }

    /// Device bytes of the five planes, as allocated.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.q3.num_bytes()
            + self.q4.num_bytes()
            + self.q6.num_bytes()
            + self.s8.num_bytes()
            + self.d8.num_bytes()
    }

    /// Super-blocks per row (k/256) — the row geometry every K-quant gemv
    /// of this engine launches with.
    #[must_use]
    pub fn n_sb(&self) -> usize {
        self.k / Q8ACT_SB
    }

    /// The codes `cores::q3k_row_dot` reads: `64 * ceil(n_sb/2)` u64 per
    /// column in the quantizer's pair permutation, for a Q3_K kernel outside
    /// this crate.
    #[must_use]
    pub fn q3(&self) -> &DeviceBuffer<u64> {
        &self.q3
    }

    /// The block scales that go with [`Q8Act::q3`]: `2 * n_sb` f32 per
    /// column.
    #[must_use]
    pub fn d8(&self) -> &DeviceBuffer<f32> {
        &self.d8
    }

    /// [`Q8Act::q3`] and [`Q8Act::d8`] to write: a tier node lands a
    /// block's planes, the stage card's bytes, there.
    pub(crate) fn q3_d8_mut(&mut self) -> (&mut DeviceBuffer<u64>, &mut DeviceBuffer<f32>) {
        (&mut self.q3, &mut self.d8)
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static FAIL_ALLOCATION: std::cell::Cell<Option<&'static str>> = const {
        std::cell::Cell::new(None)
    };
}

/// How long one wait for cuda-core's retirement thread may run before it is a hang: each marker
/// of [`try_settle_retirements`] and the count [`settled_handles`] waits for. Tests, gate
/// bins and a load that rewrites its weights (`Weights::owe`, `Weights::derived`); a guarded call's
/// frees gate has its own bound ([`crate::capsync`]'s `FREES_ENTRY`), which this derivation does not
/// cover. The thread is the process's one and runs the ready cleanups in order, each a `cuMemFree`
/// that waits for every stream of the device ([`crate::capsync`]'s module doc), so a wait is as long
/// as the frees ahead of it times the device's queue when each starts.
///
/// PIN(2026-12-08): 10 s; it was 10 s for the settle and 60 s for the handles, two bounds on the
/// one wait. Side readings on the 5090 of `gate-gpu-lib`'s two passes (`[side reading, no lease]`,
/// every wait over 100 ms printed):
/// - The serial pass (`RUST_TEST_THREADS=1`), where every test that waits now runs
///   ([`crate::checkpoint::hold::require_serial_pass`]): the longest wait 0.100 s of a marker,
///   warm and with the driver's JIT cache off (two full passes, 23 tests), but the 3.0 s of
///   `hw_held_settled_handles_outwaits_a_held_retirement_thread`, which holds the thread for
///   exactly that long. 10 s is 3.3 times the one and 100 times the other.
/// - The parallel pass is why no waiter runs there, nor a test that opens a model whose load
///   rewrites weights (`Weights::derived` waits): the thread works through the whole pass's
///   frees, each a drain of the device while `checkpoint::saved`'s tests keep copies queued, and
///   no bound covers it. Its handle waits read 8.0 s, 10.3 s, 14.2 s and, in a first run after a
///   build (a 74 s pass), the 30 s of a bound that ran out
///   (`hw_held_the_views_give_back_their_context_handles`, 7 handles against 6); a settle of its
///   room test read 9.5 s and 2.8 s with the cache off, 0.5 s short of this bound. The same pass
///   without `checkpoint::saved`'s tests waited under 0.2 s, cold or warm.
/// - A serving call makes no settle (a reset's give-back read the card's free bytes behind
///   `Gpu::settle_frees` until 2026-12-08 and measured a lag of 0 B on both resets of its gate,
///   so the call went). The gates that do call it, and a load that rewrites its weights
///   (`Weights::derived`), drain an idle device, which is milliseconds a cleanup; what would
///   outlast the bound is a frees hold of another model's guarded call in the same process
///   (minutes of a prefill), and that is a named [`crate::GpuError::Retirement`] with the hold
///   counted in it. A load that meets one between two rewrites fails by that name, with the last
///   weight it replaced; after the last rewrite it says so on stderr and goes on.
///
/// FAIL-first: the tests that carry the bound as an argument,
/// `hw_held_a_settle_past_its_bound_names_the_marker_the_wait_and_the_hold` (300 ms against a held
/// thread) and `hw_held_settled_handles_outwaits_a_held_retirement_thread` (the count of a free
/// held for three seconds, which a bound under three seconds returns as a leak).
pub(crate) const RETIREMENT_BOUND: std::time::Duration = std::time::Duration::from_secs(10);

/// The strong count of `ctx` once the buffers a test just dropped have given their handles
/// back: `want` as soon as it holds, else the last count after [`RETIREMENT_BOUND`].
/// cuda-core keeps a buffer's allocation alive until its one retirement thread, which polls
/// the events of queued copies every millisecond, retires it, so a count read right after a
/// drop can still hold it; a handle that leaks never goes. The thread is the process's and
/// frees a buffer with `cuMemFree`, which waits for every stream of the device
/// ([`crate::capsync`]'s module doc): when tests run in parallel a test's dozen buffers cost a
/// dozen such waits, each as long as the kernels the other tests have queued, so the last handle
/// comes back after the pass's backlog (`hw_held_boundary_gives_back_its_context_handles` read
/// 4 against 2 after two seconds in one parallel `gate-gpu-lib` run, and the waits of
/// [`RETIREMENT_BOUND`]'s derivation reached 14.2 s and past 30 s). So a test that waits here is
/// named `hw_held_…` and runs in the serial pass, where this refuses by name anywhere else.
/// A wait of more than 100 ms says so on stderr with its length, which a failing test prints.
#[cfg(test)]
pub(crate) fn settled_handles(ctx: &Arc<CudaContext>, want: usize) -> usize {
    crate::checkpoint::hold::require_serial_pass("settled_handles");
    let start = std::time::Instant::now();
    let end = start + RETIREMENT_BOUND;
    loop {
        let held = Arc::strong_count(ctx);
        if held == want || std::time::Instant::now() >= end {
            let waited = start.elapsed();
            if waited > std::time::Duration::from_millis(100) {
                eprintln!("settled_handles: {held} against {want} after {waited:?}");
            }
            return held;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Blocks until cuda-core's retirement thread has run every cleanup that was
/// ready when this was called: the `cuMemFree` of a buffer a test just dropped
/// (a drop frees nothing on its own thread, so the device's free bytes still
/// lack the buffer), a queued copy's lease (whose last drop binds the context,
/// which reads and clears its sticky error), a retired stream. A test that
/// reads the device's free bytes or the context's error settles first, and one
/// that drops a buffer of the card's free bytes settles before it returns, so
/// the next test does not inherit the free; a cleanup still waiting on an
/// event of `stream` is not ready and is not waited for.
///
/// The thread runs the cleanups it finds ready in one pass in an order of its
/// own, so one marker can run before a cleanup queued ahead of it in the same
/// pass; the second marker is queued after the first ran, which puts it in a
/// later pass than everything queued before the first. Two callers: [`crate::Gpu::settle_frees`],
/// which only gate bins call, and a load between the weights it rewrites and after the last
/// ([`crate::weights::OWED`]). No call of a serving engine settles (the inkling2 reset
/// give-back did until 2026-12-08, [`RETIREMENT_BOUND`]'s third reading). Refused by
/// name on a thread with a frees hold up ([`crate::capsync::Frees`]): the thread it
/// would wait for runs nothing until that hold drops.
pub(crate) fn try_settle_retirements(stream: &CudaStream) -> Result<(), crate::GpuError> {
    try_settle_retirements_within(stream, RETIREMENT_BOUND)
}

/// [`try_settle_retirements`] with the bound of each marker's wait an argument, so a test can
/// close it to a few hundred milliseconds. A marker that does not run in `bound` is
/// [`crate::GpuError::Retirement`]: which marker, how long the wait was, and whether a frees hold
/// stood during it, which says in one line whether the thread was held or behind its backlog.
/// A marker that took more than 100 ms says so on stderr in a test build, with the same numbers,
/// which a failing test prints.
pub(crate) fn try_settle_retirements_within(
    stream: &CudaStream,
    bound: std::time::Duration,
) -> Result<(), crate::GpuError> {
    if crate::capsync::holding_frees() {
        return Err(crate::GpuError::state(
            "settle_retirements",
            "refused under this thread's frees hold: cuda-core's retirement thread runs no \
             cleanup until it drops",
        ));
    }
    struct Ran(std::sync::mpsc::Sender<()>);
    impl Drop for Ran {
        fn drop(&mut self) {
            // The receiver is gone only when the wait below gave up.
            let _ = self.0.send(());
        }
    }
    for marker in 1..=2 {
        let (ran, wait) = std::sync::mpsc::channel();
        cuda_core::completion::retain_until_complete(Ran(ran), stream)?;
        let waited = wait_for_marker(&wait, bound);
        #[cfg(test)]
        if waited.elapsed > std::time::Duration::from_millis(100) {
            eprintln!(
                "settle_retirements: marker {marker} of 2 {} after {:?}; a frees hold was up in {} \
                 of {} polls",
                if waited.ran { "ran" } else { "did not run" },
                waited.elapsed,
                waited.held_polls,
                waited.polls
            );
        }
        if !waited.ran {
            return Err(crate::GpuError::Retirement {
                name: None,
                marker,
                waited: waited.elapsed,
                bound,
                polls: waited.polls,
                held_polls: waited.held_polls,
                held_now: crate::capsync::frees_up(),
            });
        }
    }
    Ok(())
}

/// How a marker's wait went: whether it ran, the wait's length, the polls it made (one each 10 ms)
/// and the polls that saw a frees hold up.
struct MarkerWait {
    ran: bool,
    elapsed: std::time::Duration,
    polls: u32,
    held_polls: u32,
}

/// Waits up to `bound` for a marker, in slices so each can note whether a frees hold stands.
fn wait_for_marker(wait: &std::sync::mpsc::Receiver<()>, bound: std::time::Duration) -> MarkerWait {
    use std::sync::mpsc::RecvTimeoutError;
    const SLICE: std::time::Duration = std::time::Duration::from_millis(10);
    let start = std::time::Instant::now();
    let (mut polls, mut held_polls) = (0, 0);
    loop {
        let left = bound.saturating_sub(start.elapsed());
        let ran = match wait.recv_timeout(left.min(SLICE)) {
            Ok(()) => Some(true),
            Err(RecvTimeoutError::Disconnected) => Some(false),
            Err(RecvTimeoutError::Timeout) => None,
        };
        if let Some(ran) = ran {
            return MarkerWait {
                ran,
                elapsed: start.elapsed(),
                polls,
                held_polls,
            };
        }
        polls += 1;
        if crate::capsync::frees_up() > 0 {
            held_polls += 1;
        }
        if start.elapsed() >= bound {
            return MarkerWait {
                ran: false,
                elapsed: start.elapsed(),
                polls,
                held_polls,
            };
        }
    }
}

/// [`try_settle_retirements`] for a test, which panics by name when it fails, and by name in the
/// parallel pass: the thread is the process's one and runs every other test's frees first, so a
/// settle there waits for the whole pass's backlog (9.5 s of the old 10 s bound with the driver's
/// JIT cache off). A test that settles is named `hw_held_…` and runs in the serial
/// pass ([`crate::checkpoint::hold::require_serial_pass`]).
#[cfg(test)]
pub(crate) fn settle_retirements(stream: &CudaStream) {
    crate::checkpoint::hold::require_serial_pass("settle_retirements");
    try_settle_retirements(stream).unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(test)]
pub(crate) fn allocation_failure(what: &'static str) -> Result<(), GpuError> {
    if FAIL_ALLOCATION.get() == Some(what) {
        FAIL_ALLOCATION.set(None);
        return Err(GpuError::state(what, "injected allocation failure"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `DeviceTensor::window` panics by name on a product that wraps, before
    /// the call reaches the driver — but the `ctx` it must be handed exists
    /// only through `CudaContext::new`, so the test runs on the box.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_window_panics_by_name_when_rows_times_cols_wraps() {
        let ctx = crate::capsync::fresh_context(0).expect("CUDA device 0");
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: the product overflows, so the call panics before `ptr`
            // or `ctx` is used.
            unsafe { DeviceTensor::<u32>::window(sys::CUdeviceptr::MAX, usize::MAX, 2, &ctx) };
        }));
        let Err(payload) = panicked else {
            panic!("the overflow must panic, not wrap")
        };
        let msg = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied());
        let msg = msg.unwrap_or_default();
        assert!(
            msg.contains("DeviceTensor::window")
                && msg.contains(&format!("rows {}", usize::MAX))
                && msg.contains("cols 2"),
            "the panic names the constructor and both values: {msg}"
        );
    }

    /// A stack window's shape is the upload's and its buffer the stack's own
    /// words: 16 rows of nine IQ1_S super-blocks (450 bytes, 112.5 words) are
    /// 113 words a row over the 1,800 words of the bytes, in a parent that
    /// holds those and no zero tail; a row of whole words is as wide as it is;
    /// bytes past the parent and no rows are refused. FAIL-first: `cols` cut
    /// to 112 words is red on the first shape, a buffer of `rows * cols` words
    /// refuses it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_stack_window_holds_the_stacks_bytes_alone() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let parent = DeviceBuffer::<u32>::zeroed(&stream, 1800).expect("1,800 words");
        for (row_bytes, rows, cols, words) in [(450, 16, 113, 1800), (504, 14, 126, 1764)] {
            let w = DeviceTensor::stack_of(&parent, rows, rows * row_bytes).expect("a stack");
            assert_eq!((w.rows(), w.cols(), w.buf().len()), (rows, cols, words));
            assert_eq!(w.buf().cu_deviceptr(), parent.cu_deviceptr());
        }
        assert!(DeviceTensor::stack_of(&parent, 16, 7204).is_err());
        assert!(DeviceTensor::stack_of(&parent, 0, 7200).is_err());
    }

    /// A lent stage's part lands where its upload says, on the stream it was lent for; a copy on
    /// another stream is refused by name and copies nothing. FAIL-first: `upload` without the
    /// stream's check takes the second copy.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_lent_stage_uploads_on_its_own_stream_alone() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let other = ctx.new_stream().expect("a second stream");
        let mut stage = PinnedStage::<u32>::new(&ctx, 8).expect("a stage");
        let mut dst = DeviceBuffer::<u32>::zeroed(&stream, 8).expect("8 words");
        let (host, uploads) = stage.lend(&stream).expect("the loan");
        host.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let (a, b) = host.split_at_mut(4);
        uploads
            .upload(&stream, b, &mut dst, 0)
            .expect("the loan's own stream");
        let refused = uploads
            .upload(&other, a, &mut dst, 4)
            .expect_err("another stream");
        assert!(refused.to_string().contains("another stream"), "{refused}");
        assert_eq!(
            dst.to_host_vec(&stream).expect("the words"),
            [5, 6, 7, 8, 0, 0, 0, 0]
        );
    }

    /// `settle_retirements` returns after the retirement thread freed a
    /// buffer dropped before the call: half the device's free bytes taken by
    /// a buffer are free again at once, where a read straight after the drop
    /// still lacks them. Runs alone (`hw_held_`): the free bytes are the
    /// device's, which a parallel test's allocation moves. FAIL-first:
    /// `settle_retirements` returning at once leaves the buffer's bytes taken.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_settle_retirements_returns_after_a_dropped_buffers_free() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        ctx.bind_to_thread().expect("the context binds");
        let page = crate::allocation_granularity(0).expect("the granularity");
        settle_retirements(&stream);
        let (free, _) = crate::current_mem_info().expect("the device's free bytes");
        let len = (free / 2) & !(page - 1);
        let buf = DeviceBuffer::<u8>::zeroed(&stream, len).expect("half the free bytes");
        let (taken, _) = crate::current_mem_info().expect("the device's free bytes");
        assert!(taken + len <= free + page, "the buffer took {len} B");
        drop(buf);
        settle_retirements(&stream);
        let (after, _) = crate::current_mem_info().expect("the device's free bytes");
        assert!(
            after >= taken + len,
            "the free bytes hold the dropped buffer's {len} B again: {taken} B, then {after} B"
        );
    }

    /// A settle that the retirement thread does not answer in its bound is the named
    /// [`crate::GpuError::Retirement`], not a hang and not a panic: with a frees hold up on this
    /// thread, a settle from another thread with a 300 ms bound returns after about 300 ms with
    /// the first marker, a wait of 300 ms or more and under two seconds, the bound it was given,
    /// a hold seen in at least one poll and one hold up at the end, and its text says so in one
    /// line; once the hold drops the same settle returns `Ok` at the full bound. Runs alone
    /// (`hw_held_`): the hold stops every parallel test's cleanups for its length. FAIL-first
    /// (box): a settle that waits `RETIREMENT_BOUND` whatever it is given returns after 30 s with
    /// a wait the assert refuses; one that does not look at the holds reads `held_polls` 0.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_settle_past_its_bound_names_the_marker_the_wait_and_the_hold() {
        use std::time::{Duration, Instant};
        crate::checkpoint::hold::require_serial_pass("tensor::tests (a settle past its bound)");
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let quiet = ctx.new_stream().expect("a stream no work is enqueued on");
        settle_retirements(&stream);
        let frees = crate::capsync::hold_frees(&quiet).expect("the frees hold");
        let bound = Duration::from_millis(300);
        let start = Instant::now();
        let err = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    ctx.bind_to_thread().expect("the context binds");
                    try_settle_retirements_within(&stream, bound)
                })
                .join()
                .expect("the settler")
        })
        .expect_err("a held retirement thread answers no marker");
        let took = start.elapsed();
        let crate::GpuError::Retirement {
            name: None,
            marker,
            waited,
            bound: named,
            polls,
            held_polls,
            held_now,
        } = &err
        else {
            panic!("the refusal is the named Retirement error: {err:?}");
        };
        assert_eq!(*marker, 1, "the first marker never ran: {err}");
        assert_eq!(
            *named, bound,
            "the error names the bound it was given: {err}"
        );
        assert!(
            *waited >= bound && *waited < Duration::from_secs(2) && took < Duration::from_secs(2),
            "the settle gave up at its bound, not at the default's: waited {waited:?}, call {took:?}"
        );
        assert!(
            *held_polls > 0 && held_polls <= polls && *held_now == 1,
            "the error says a hold stood: {held_polls} of {polls} polls, {held_now} up: {err}"
        );
        let line = err.to_string();
        assert!(
            line.contains("marker 1 of 2")
                && line.contains("the thread runs nothing while a hold stands"),
            "one line reads which marker and why: {line}"
        );
        drop(frees);
        ctx.bind_to_thread().expect("the context binds");
        try_settle_retirements_within(&stream, RETIREMENT_BOUND)
            .expect("once the hold dropped the retirement thread answers both markers");
    }

    /// `settled_handles` outwaits a retirement thread that runs nothing for a while: a buffer
    /// dropped under a frees hold ([`crate::capsync::Frees`]) keeps its context handle counted until
    /// the hold opens, three seconds later, and the count then comes back to what it was before the
    /// buffer, where the two seconds `settled_handles` waited before return the handle as a leak
    /// (what a parallel `gate-gpu-lib` run's backlog of other tests' frees did to
    /// `hw_held_boundary_gives_back_its_context_handles`). Runs alone (`hw_held_`): the hold stops every
    /// parallel test's cleanups for its length. FAIL-first: `RETIREMENT_BOUND` at two seconds returns
    /// the count with the buffer's handle in it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_settled_handles_outwaits_a_held_retirement_thread() {
        use std::time::{Duration, Instant};
        crate::checkpoint::hold::require_serial_pass("tensor::tests (a held retirement thread)");
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let quiet = ctx.new_stream().expect("a stream no work is enqueued on");
        let before = Arc::strong_count(&ctx);
        let buf = DeviceBuffer::<u32>::zeroed(&stream, 1024).expect("a buffer");
        assert!(
            Arc::strong_count(&ctx) > before,
            "the buffer holds the context"
        );
        let frees = crate::capsync::hold_frees(&quiet).expect("the frees hold");
        drop(buf);
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            Arc::strong_count(&ctx) > before,
            "the free is held, so the dropped buffer's handle is still counted"
        );
        let (waited, after) = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let start = Instant::now();
                let after = settled_handles(&ctx, before);
                (start.elapsed(), after)
            });
            std::thread::sleep(Duration::from_secs(3));
            drop(frees);
            waiter.join().expect("the waiter")
        });
        assert_eq!(
            after, before,
            "the dropped buffer's handle is back once the hold opens, after {waited:?}"
        );
        assert!(
            waited > Duration::from_millis(2500),
            "the wait spanned the hold: {waited:?}"
        );
    }

    /// A window over raw memory releases the context handle it holds when it
    /// drops and frees nothing: the buffer under it still reads back.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_raw_window_releases_its_context_handle() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let buf = DeviceBuffer::from_host(&stream, &[7u32; 4]).expect("a buffer");
        let held = Arc::strong_count(&ctx);
        // SAFETY: the window covers `buf`'s four values in `ctx`, which
        // outlive it, and nothing is enqueued through it.
        let w = unsafe { WindowMut::<u32>::from_raw(buf.cu_deviceptr(), 4, &ctx) };
        assert_eq!(Arc::strong_count(&ctx), held + 1);
        drop(w);
        assert_eq!(
            Arc::strong_count(&ctx),
            held,
            "the window's context handle released"
        );
        assert_eq!(buf.to_host_vec(&stream).expect("the buffer"), [7; 4]);
    }

    /// Four planes of 64 `u16` (a stride of 128 bytes) with the first 20 of
    /// each carried: one 2-D copy moves the bytes four plane-by-plane copies
    /// move (planes × width, packed at the host's pitch), and its way back
    /// writes those bytes and not one byte of the gap past a plane's width.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_2d_copy_moves_the_bytes_of_the_planes_one_by_one() {
        const PLANES: usize = 4;
        const STRIDE: usize = 64;
        const LEN: usize = 20;
        const GAP: u16 = 0xDEAD;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let on_card: Vec<u16> = (0..PLANES * STRIDE).map(|i| i as u16 + 1).collect();
        let dev = DeviceBuffer::from_host(&stream, &on_card).expect("the device store");
        let width = LEN * 2;
        let shape = Pitched {
            width,
            rows: PLANES,
            dev_pitch: STRIDE * 2,
            host_pitch: width,
        };
        let mut pin =
            cuda_core::PinnedHostBuffer::<u8>::zeroed(&ctx, PLANES * width).expect("pinned");
        // The plane-by-plane bytes, worked out from the values.
        let by_plane: Vec<u8> = (0..PLANES)
            .flat_map(|p| {
                on_card[p * STRIDE..p * STRIDE + LEN]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
            })
            .collect();
        let mut pageable = vec![0xA5u8; PLANES * width];
        for host in [pageable.as_mut_slice(), pin.as_mut_slice()] {
            let len = host.len();
            // SAFETY: `host` holds `len` writable bytes; nothing touches or
            // frees them before the synchronize below.
            unsafe { dtoh_2d(&stream, &dev, 0, host.as_mut_ptr(), len, shape) }
                .expect("a 2-D read");
            stream.synchronize().expect("the read lands");
            assert_eq!(host, &by_plane[..], "the bytes of the planes, one by one");
            let mut back = DeviceBuffer::from_host(&stream, &vec![GAP; PLANES * STRIDE])
                .expect("a poisoned store");
            // SAFETY: `host` holds `len` readable bytes and is neither written
            // nor freed before the synchronize below.
            unsafe { htod_2d(&stream, &mut back, 0, host.as_ptr(), len, shape) }
                .expect("a 2-D write");
            stream.synchronize().expect("the write lands");
            let got = back.to_host_vec(&stream).expect("the store");
            for p in 0..PLANES {
                let plane = &got[p * STRIDE..(p + 1) * STRIDE];
                assert_eq!(
                    &plane[..LEN],
                    &on_card[p * STRIDE..p * STRIDE + LEN],
                    "plane {p}"
                );
                assert!(
                    plane[LEN..].iter().all(|&v| v == GAP),
                    "plane {p} written past its width"
                );
            }
        }
        // From a byte offset: the last two planes only.
        let mut tail = cuda_core::PinnedHostBuffer::<u8>::zeroed(&ctx, 2 * width).expect("pinned");
        let (tail_len, shape) = (tail.len(), Pitched { rows: 2, ..shape });
        // SAFETY: as the first read, into `tail`.
        unsafe {
            dtoh_2d(
                &stream,
                &dev,
                2 * STRIDE * 2,
                tail.as_mut_ptr(),
                tail_len,
                shape,
            )
        }
        .expect("a 2-D read from an offset");
        stream.synchronize().expect("the read lands");
        assert_eq!(tail.as_slice(), &by_plane[2 * width..], "planes 2 and 3");
    }

    /// Host memory a copy lands in holds the fill, not zero: a zero fill comes
    /// back from the allocator as pages nothing has written.
    #[test]
    fn host_filled_memory_holds_the_fill_not_zero() {
        assert!(host_filled::<f32>(5).iter().all(|v| v.is_nan()));
        assert_eq!(host_filled::<u16>(5), [u16::MAX; 5]);
        let advised = host_filled::<u16>(os::ADVISE_FROM / 2 + 3);
        assert_eq!(advised.len(), os::ADVISE_FROM / 2 + 3);
        assert!(advised.iter().all(|&v| v == u16::MAX), "the advised fill");
    }

    /// An owned readback returns every value of the device buffer.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_an_owned_readback_returns_each_read_whole() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let values: Vec<f32> = (0..4096u16).map(f32::from).collect();
        let on_card = DeviceBuffer::from_host(&stream, &values).expect("a buffer");
        assert_eq!(to_host(&stream, &on_card).expect("an owned read"), values);
    }

    /// A 2-D copy leaves by name, with nothing enqueued, when a side's span
    /// leaves its buffer, when the rows overlap, when it moves nothing, or when
    /// the span's arithmetic wraps; it takes a single row at any pitch.
    #[test]
    fn a_2d_copy_refuses_by_name_what_leaves_its_buffers() {
        let shape = Pitched {
            width: 40,
            rows: 4,
            dev_pitch: 128,
            host_pitch: 40,
        };
        // 3 pitches and the last row's width: 424 device bytes, 160 host bytes.
        assert!(shape.check("t", 0, 424, 160).is_ok());
        for (dev_off, dev_len, host_len, why) in [
            (0, 423, 160, "a device span one byte short"),
            (1, 424, 160, "an offset past the device's end"),
            (0, 424, 159, "a host span one byte short"),
        ] {
            let err = shape.check("t", dev_off, dev_len, host_len).expect_err(why);
            assert!(
                err.to_string().starts_with("t: ") && err.to_string().contains("pitch"),
                "{why}: {err}"
            );
        }
        for (shape, why) in [
            (Pitched { rows: 0, ..shape }, "no rows"),
            (Pitched { width: 0, ..shape }, "no width"),
            (
                Pitched {
                    dev_pitch: 32,
                    ..shape
                },
                "device rows overlap",
            ),
            (
                Pitched {
                    host_pitch: 32,
                    ..shape
                },
                "host rows overlap",
            ),
            (
                Pitched {
                    rows: usize::MAX,
                    dev_pitch: 2,
                    host_pitch: 2,
                    ..shape
                },
                "a span that wraps",
            ),
        ] {
            assert!(
                shape.check("t", 0, usize::MAX, usize::MAX).is_err(),
                "{why}"
            );
        }
        let one = Pitched {
            rows: 1,
            dev_pitch: 0,
            host_pitch: 0,
            ..shape
        };
        assert!(
            one.check("t", 0, 40, 40).is_ok(),
            "a single row has no pitch to overlap"
        );
    }

    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_pinned_stage_and_u32_async_writes_and_refusals() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut stage = PinnedStage::<u32>::new(&ctx, 6).expect("pinned stage");
        stage
            .host_mut()
            .unwrap()
            .copy_from_slice(&[10, 20, 30, 40, 50, 60]);
        let mut dst = DeviceBuffer::<u32>::zeroed(&stream, 8).expect("dst");
        stage
            .upload_range(&stream, 2, &mut dst, 3, 4)
            .expect("range upload");
        assert_eq!(
            to_host(&stream, &dst).unwrap(),
            vec![0, 0, 0, 30, 40, 50, 60, 0]
        );
        stage
            .write_and_upload_at(&stream, &mut dst, 1, &[77, 88])
            .expect("write_and_upload_at");
        assert_eq!(
            to_host(&stream, &dst).unwrap(),
            vec![0, 77, 88, 30, 40, 50, 60, 0]
        );
        assert!(stage.upload_range(&stream, 4, &mut dst, 0, 3).is_err());
        assert!(stage.upload_range(&stream, 0, &mut dst, 6, 3).is_err());

        fill_u32_async(&stream, &mut dst, (0, 5), 9).expect("fill 5");
        assert_eq!(
            to_host(&stream, &dst).unwrap(),
            vec![9, 9, 9, 9, 9, 50, 60, 0]
        );
        fill_u32_async(&stream, &mut dst, (6, 2), 11).expect("fill offset");
        assert_eq!(
            to_host(&stream, &dst).unwrap(),
            vec![9, 9, 9, 9, 9, 50, 11, 11]
        );
        assert!(fill_u32_async(&stream, &mut dst, (0, 0), 9).is_err());
        assert!(fill_u32_async(&stream, &mut dst, (0, 9), 9).is_err());
        assert!(fill_u32_async(&stream, &mut dst, (7, 2), 9).is_err());
        assert!(write_u32_async(&stream, &mut dst, 42).is_err());

        let mut word = DeviceBuffer::<u32>::zeroed(&stream, 1).expect("1-word dst");
        write_u32_async(&stream, &mut word, 42).expect("write 1 word");
        assert_eq!(to_host(&stream, &word).unwrap(), vec![42]);
    }

    /// A device-to-device copy checks both spans: four rows of 40 bytes read
    /// 128 bytes apart (424 source bytes) and written 40 apart (160 bytes from
    /// the destination's offset); a span a byte short or an offset past the
    /// destination's end is refused by name.
    #[test]
    fn a_device_to_device_2d_copy_refuses_by_name_what_leaves_its_buffers() {
        let shape = Pitched {
            width: 40,
            rows: 4,
            dev_pitch: 128,
            host_pitch: 40,
        };
        assert!(dtod_check(&shape, (0, 424), (8, 168)).is_ok());
        for (src, dst, why) in [
            ((0, 423), (0, 160), "a source span one byte short"),
            ((1, 424), (0, 160), "a source offset past the span's room"),
            ((0, 424), (1, 160), "a destination span one byte short"),
            ((0, 424), (161, 160), "a destination offset past its end"),
        ] {
            let err = dtod_check(&shape, src, dst).expect_err(why);
            assert!(
                err.to_string().starts_with("dtod_2d: ") && err.to_string().contains("pitch"),
                "{why}: {err}"
            );
        }
    }
}
