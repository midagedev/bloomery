//! The encoding of a kernel: the bindings, the dispatch, the end.
//!
//! A token group is the dispatches between barriers.
//! [`ComputeEncoder::memory_barrier`] is that boundary, not a name for the
//! group. The serial encoder's dispatches run in encode order, so a reader
//! after a writer on that encoder needs no barrier. The concurrent encoder's
//! dispatches overlap until `memory_barrier`.
//!
//! A stream without a residency set uses retained command buffers, so a buffer
//! dropped by the host after its dispatch was encoded still lives until the
//! work is done. A stream with a residency set uses unretained command buffers
//! (skipping per-slot ARC retain/release during encoding): the set retains its
//! buffers and [`MetalStream::drop`](crate::stream::MetalStream) drains the
//! queue before the session's resources drop.

use core::ffi::c_void;
use core::marker::PhantomData;
use core::ptr::NonNull;

use objc2::ffi::NSUInteger;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLDispatchType, MTLSize,
};

use bloomery_device::{Bytes, DeviceError, Elem, Window, WindowMut};

use crate::buffer::MetalRaw;
use crate::device::MetalDevice;
use crate::library::Pipeline;

/// The buffer argument slots a compute function has.
pub const MAX_BINDINGS: usize = 31;

/// The most bytes `setBytes` takes.
pub const MAX_BYTES_BINDING: usize = 4096;

/// A kernel's binding: a buffer at a byte offset, or a value. Made from a
/// window, a whole buffer or a value, so its offset is inside its buffer and
/// aligned for the element it was made for.
#[derive(Clone, Copy)]
pub struct Binding<'w> {
    kind: BindingKind<'w>,
}

#[derive(Clone, Copy)]
enum BindingKind<'w> {
    Buffer {
        buffer: &'w ProtocolObject<dyn MTLBuffer>,
        offset_bytes: Bytes,
    },
    Bytes(&'w [u8]),
}

impl<'w> Binding<'w> {
    /// The whole of a buffer.
    #[must_use]
    pub fn whole(buffer: &'w ProtocolObject<dyn MTLBuffer>) -> Self {
        Self {
            kind: BindingKind::Buffer {
                buffer,
                offset_bytes: Bytes::ZERO,
            },
        }
    }

    /// A read window: the buffer, at the window's byte offset.
    pub fn of<T: Elem>(window: &'w Window<'_, T, MetalDevice>) -> Result<Self, DeviceError> {
        Self::at::<T>(window.raw(), window.byte_range()?.start)
    }

    /// A mutable window: the buffer, at the window's byte offset.
    pub fn of_mut<T: Elem>(window: &'w WindowMut<'_, T, MetalDevice>) -> Result<Self, DeviceError> {
        Self::at::<T>(window.raw(), window.byte_range()?.start)
    }

    /// The buffer of `raw`, `offset` bytes in, refused by name when the
    /// offset is past the buffer or misaligned for `T`.
    fn at<T: Elem>(raw: &'w MetalRaw, offset: Bytes) -> Result<Self, DeviceError> {
        // SAFETY: `raw` is lent by a window of a live buffer, and this
        // binding borrows the window for `'w`.
        let buffer = unsafe { raw.buffer() };
        let length = raw.length();
        if offset.get() > length {
            return Err(DeviceError::Range {
                what: "binding",
                detail: format!(
                    "the offset of {} bytes is past the buffer's {length} bytes",
                    offset.get()
                ),
            });
        }
        let align = core::mem::align_of::<T>();
        if !offset.get().is_multiple_of(align) {
            return Err(DeviceError::Range {
                what: "binding",
                detail: format!(
                    "the offset of {} bytes is not a multiple of the element's alignment {align}",
                    offset.get()
                ),
            });
        }
        Ok(Self {
            kind: BindingKind::Buffer {
                buffer,
                offset_bytes: offset,
            },
        })
    }

    /// A value, as its bytes: one to [`MAX_BYTES_BINDING`] of them.
    pub fn bytes(data: &'w [u8]) -> Result<Self, DeviceError> {
        if data.is_empty() || data.len() > MAX_BYTES_BINDING {
            return Err(DeviceError::Range {
                what: "binding",
                detail: format!(
                    "a value of {} bytes is not between 1 and {MAX_BYTES_BINDING}",
                    data.len()
                ),
            });
        }
        Ok(Self {
            kind: BindingKind::Bytes(data),
        })
    }
}

/// The compute encoder of one command buffer. It ends with
/// [`ComputeEncoder::end`], or when it is dropped; the recording it belongs to
/// cannot be submitted while it lives.
pub struct ComputeEncoder<'r> {
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Address of the `MTLComputePipelineState` currently bound on `encoder`
    /// (`0` before the first non-held-back bind), to skip redundant
    /// `setComputePipelineState:` calls across consecutive dispatches.
    current_pipeline: usize,
    /// The group size the current pipeline allows, once one is set.
    max_threads_per_group: Option<usize>,
    /// What this encoder has encoded so far.
    count: EncodeCount,
    /// A dispatch was encoded since the last barrier.
    group_open: bool,
    /// The groups a barrier has closed: the index of the group the next
    /// dispatch belongs to.
    closed: usize,
    /// What the groups encoded from now on run, in the family's own numbers
    /// (0: unnamed); it stays until the next [`ComputeEncoder::tag`].
    tag: u8,
    /// The profile's hold, when one asked for it.
    probe: Option<Probe>,
    /// What this encoder was asked, for the encode trace.
    #[cfg(feature = "encode-trace")]
    trace: crate::trace::EncoderTrace,
    _recording: PhantomData<&'r ()>,
}

/// What one encoder encoded: its groups (runs of dispatches between
/// barriers, empty runs not counted), its dispatches and its barriers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeCount {
    pub groups: usize,
    pub dispatches: usize,
    pub barriers: usize,
}

/// One group an encoder with a [`ComputeEncoder::probe_only`] hold saw: the
/// tag in force at its first dispatch and the dispatches it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupRecord {
    pub tag: u8,
    pub dispatches: u32,
}

/// A profile's hold on an encoder: the one group it lets reach Metal, and
/// the groups the encode walked past.
struct Probe {
    only: usize,
    log: Vec<GroupRecord>,
}

impl core::ops::AddAssign for EncodeCount {
    fn add_assign(&mut self, other: Self) {
        self.groups += other.groups;
        self.dispatches += other.dispatches;
        self.barriers += other.barriers;
    }
}

impl ComputeEncoder<'_> {
    /// The serial compute encoder of a command buffer.
    pub(crate) fn new(
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<ComputeEncoder<'_>, DeviceError> {
        Self::with_encoder(buffer, |buffer| buffer.computeCommandEncoder())
    }

    /// A compute encoder of a command buffer whose dispatches may overlap.
    pub(crate) fn concurrent(
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<ComputeEncoder<'_>, DeviceError> {
        Self::concurrent_detached(buffer)
    }

    /// [`ComputeEncoder::concurrent`] with no borrow of the buffer: the
    /// holder of the encoder ends it before the buffer is committed, as
    /// [`TokenRecording`](crate::stream::TokenRecording) does.
    pub(crate) fn concurrent_detached(
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<ComputeEncoder<'static>, DeviceError> {
        Self::with_encoder(buffer, |buffer| {
            buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        })
    }

    /// An encoder from `make`, refused by name when the command buffer makes none.
    fn with_encoder<'r>(
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        make: impl FnOnce(
            &ProtocolObject<dyn MTLCommandBuffer>,
        ) -> Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    ) -> Result<ComputeEncoder<'r>, DeviceError> {
        let encoder = make(buffer).ok_or_else(|| {
            DeviceError::backend(
                "compute encoder",
                "the command buffer made no compute encoder".to_string(),
            )
        })?;
        Ok(ComputeEncoder {
            #[cfg(feature = "encode-trace")]
            trace: crate::trace::EncoderTrace::open(buffer, encoder.dispatchType()),
            encoder,
            current_pipeline: 0,
            max_threads_per_group: None,
            count: EncodeCount::default(),
            group_open: false,
            closed: 0,
            tag: 0,
            probe: None,
            _recording: PhantomData,
        })
    }

    /// The pipeline the next dispatches run.
    pub fn set_pipeline(&mut self, pipeline: &Pipeline) {
        self.max_threads_per_group = Some(pipeline.max_threads_per_group());
        if self.held_back() {
            return;
        }
        let state = pipeline.metal();
        let addr = core::ptr::from_ref(state).addr();
        if self.current_pipeline != addr {
            self.encoder.setComputePipelineState(state);
            self.current_pipeline = addr;
        }
        #[cfg(feature = "encode-trace")]
        self.trace.set_pipeline(pipeline);
    }

    /// The binding at `index`; an index past [`MAX_BINDINGS`] is refused by
    /// name.
    pub fn set_binding(&mut self, index: usize, binding: Binding<'_>) -> Result<(), DeviceError> {
        if index >= MAX_BINDINGS {
            return Err(DeviceError::Range {
                what: "binding",
                detail: format!("index {index} is not below the {MAX_BINDINGS} slots"),
            });
        }
        if self.held_back() {
            return Ok(());
        }
        let slot = to_ns(index);
        match binding.kind {
            BindingKind::Buffer {
                buffer,
                offset_bytes,
            } => {
                // SAFETY: the offset was checked against the buffer's length
                // and the element's alignment when the binding was made, and
                // the index is below the slot count (checked above).
                unsafe {
                    self.encoder.setBuffer_offset_atIndex(
                        Some(buffer),
                        to_ns(offset_bytes.get()),
                        slot,
                    );
                }
                #[cfg(feature = "encode-trace")]
                self.trace.set_buffer(index, buffer, offset_bytes.get());
            }
            BindingKind::Bytes(data) => {
                let ptr = NonNull::from(data).cast::<c_void>();
                // SAFETY: the encoder copies the bytes into its own argument
                // buffer before the call returns, `data` outlives the call,
                // and its length is 1..=4096 (checked at construction).
                unsafe {
                    self.encoder
                        .setBytes_length_atIndex(ptr, to_ns(data.len()), slot);
                }
                #[cfg(feature = "encode-trace")]
                self.trace.set_bytes(index, data);
            }
        }
        Ok(())
    }

    /// Bind `bindings` starting at slot `start`, batching contiguous buffer
    /// slots into a single `setBuffers:offsets:withRange:` call.
    pub fn set_bindings(
        &mut self,
        start: usize,
        bindings: &[Binding<'_>],
    ) -> Result<(), DeviceError> {
        let end = start
            .checked_add(bindings.len())
            .ok_or_else(|| DeviceError::Range {
                what: "binding",
                detail: format!(
                    "slot range from {start} of {} bindings wraps",
                    bindings.len()
                ),
            })?;
        if end > MAX_BINDINGS {
            return Err(DeviceError::Range {
                what: "binding",
                detail: format!("index {} is not below the {MAX_BINDINGS} slots", end - 1),
            });
        }
        if self.held_back() {
            return Ok(());
        }
        let mut i = 0usize;
        while i < bindings.len() {
            match bindings[i].kind {
                BindingKind::Buffer { .. } => {
                    let run_start = start + i;
                    let mut bufs =
                        [core::ptr::null::<ProtocolObject<dyn MTLBuffer>>(); MAX_BINDINGS];
                    let mut offsets = [0 as NSUInteger; MAX_BINDINGS];
                    let mut len = 0usize;
                    while i < bindings.len() {
                        let BindingKind::Buffer {
                            buffer,
                            offset_bytes,
                        } = bindings[i].kind
                        else {
                            break;
                        };
                        bufs[len] = core::ptr::from_ref(buffer);
                        offsets[len] = to_ns(offset_bytes.get());
                        #[cfg(feature = "encode-trace")]
                        self.trace
                            .set_buffer(run_start + len, buffer, offset_bytes.get());
                        len += 1;
                        i += 1;
                    }
                    if len == 1 {
                        // SAFETY: `bufs[0]` came from `bindings`, its offset
                        // was validated by `Binding::at`, and
                        // `run_start < MAX_BINDINGS` was checked above.
                        unsafe {
                            let buffer = &*bufs[0];
                            self.encoder.setBuffer_offset_atIndex(
                                Some(buffer),
                                offsets[0],
                                to_ns(run_start),
                            );
                        }
                    } else {
                        let bufs_ptr = NonNull::from(&bufs[0]);
                        let offsets_ptr = NonNull::from(&offsets[0]);
                        let range = NSRange::new(run_start, len);
                        // SAFETY: `bufs[..len]` holds valid pointers to live
                        // `MTLBuffer`s from `bindings`, `offsets[..len]` holds
                        // validated byte offsets, and
                        // `run_start + len <= MAX_BINDINGS` was checked above.
                        unsafe {
                            self.encoder
                                .setBuffers_offsets_withRange(bufs_ptr, offsets_ptr, range);
                        }
                    }
                }
                BindingKind::Bytes(data) => {
                    let slot = to_ns(start + i);
                    let ptr = NonNull::from(data).cast::<c_void>();
                    // SAFETY: the encoder copies the bytes into its own
                    // argument buffer before the call returns, `data` outlives
                    // the call, and its length is 1..=4096 (checked at
                    // construction).
                    unsafe {
                        self.encoder
                            .setBytes_length_atIndex(ptr, to_ns(data.len()), slot);
                    }
                    #[cfg(feature = "encode-trace")]
                    self.trace.set_bytes(start + i, data);
                    i += 1;
                }
            }
        }
        Ok(())
    }

    /// The dispatch: `groups_x` by `groups_y` threadgroups, each of
    /// `threads_per_group` threads. The group's height is one, so the grid's
    /// height is `groups_y` and its width is `groups_x` groups. A pipeline not
    /// set, an empty grid, a group larger than the pipeline allows, or a width
    /// that wraps is refused by name.
    pub fn dispatch_groups(
        &mut self,
        groups_x: usize,
        groups_y: usize,
        threads_per_group: usize,
    ) -> Result<(), DeviceError> {
        self.check_group(groups_x, groups_y, threads_per_group)?;
        let width = groups_x
            .checked_mul(threads_per_group)
            .ok_or_else(|| DeviceError::Range {
                what: "dispatch",
                detail: format!("{groups_x} groups of {threads_per_group} threads wrap"),
            })?;
        if !self.held_back() {
            self.submit(width, groups_y, threads_per_group);
            #[cfg(feature = "encode-trace")]
            self.trace.dispatch(groups_x, groups_y, threads_per_group);
        }
        self.count.dispatches += 1;
        if !self.group_open {
            self.group_open = true;
            self.count.groups += 1;
            if let Some(p) = &mut self.probe {
                p.log.push(GroupRecord {
                    tag: self.tag,
                    dispatches: 0,
                });
            }
        }
        if let Some(g) = self.probe.as_mut().and_then(|p| p.log.last_mut()) {
            g.dispatches += 1;
        }
        Ok(())
    }

    /// Name what the groups encoded from now on run, until the next tag: the
    /// family's own number for it, 0 for none. A walk tags every group it
    /// encodes, so a probe log reads each group's kind.
    pub fn tag(&mut self, tag: impl Into<u8>) {
        self.tag = tag.into();
    }

    /// Hold every group but group `only` (counted from 0, as a barrier
    /// closes them) back from Metal: the walk runs as it does, every
    /// binding checked and every dispatch counted, and the one group's
    /// dispatches are all the command buffer holds. A profile runs the walk
    /// once a group on a command buffer of its own this way.
    pub fn probe_only(&mut self, only: usize) {
        self.probe = Some(Probe {
            only,
            log: Vec::new(),
        });
    }

    /// The groups the encode walked, each with the tag in force at its first
    /// dispatch and its dispatches; empty without a [`ComputeEncoder::probe_only`].
    #[must_use]
    pub fn probe_log(&self) -> &[GroupRecord] {
        self.probe.as_ref().map_or(&[], |p| &p.log)
    }

    /// The probe holds the group being encoded back.
    fn held_back(&self) -> bool {
        self.probe.as_ref().is_some_and(|p| p.only != self.closed)
    }

    /// What this encoder has encoded so far.
    pub fn count(&self) -> EncodeCount {
        self.count
    }

    /// A pipeline is set, the grid is not empty, and the group is within the
    /// pipeline's maximum. The width's wrap is checked by the caller.
    fn check_group(
        &self,
        groups_x: usize,
        groups_y: usize,
        threads_per_group: usize,
    ) -> Result<(), DeviceError> {
        let Some(max) = self.max_threads_per_group else {
            return Err(DeviceError::Range {
                what: "dispatch",
                detail: "no pipeline is set".to_string(),
            });
        };
        if groups_x == 0 || groups_y == 0 || threads_per_group == 0 {
            return Err(DeviceError::Range {
                what: "dispatch",
                detail: format!(
                    "{groups_x} by {groups_y} groups of {threads_per_group} is refused"
                ),
            });
        }
        if threads_per_group > max {
            return Err(DeviceError::Range {
                what: "dispatch",
                detail: format!(
                    "a group of {threads_per_group} threads passes the pipeline's {max}"
                ),
            });
        }
        Ok(())
    }

    /// Record the grid. `width` is the threads across, `height` the
    /// threadgroups down, and every group holds `threads_per_group` threads.
    fn submit(&self, width: usize, height: usize, threads_per_group: usize) {
        self.encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: to_ns(width),
                height: to_ns(height),
                depth: 1,
            },
            MTLSize {
                width: to_ns(threads_per_group),
                height: 1,
                depth: 1,
            },
        );
    }

    /// A barrier on the encoder's buffers: the dispatches before it are one
    /// group, and on a concurrent encoder the dispatches after it see what
    /// that group wrote. On a serial encoder Metal ignores the barrier; the
    /// call is still encoded. The barrier is the group's boundary, not a
    /// name for the group.
    pub fn memory_barrier(&mut self) {
        if !self.held_back() {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
            #[cfg(feature = "encode-trace")]
            self.trace.barrier();
        }
        self.count.barriers += 1;
        if self.group_open {
            self.closed += 1;
        }
        self.group_open = false;
    }

    /// The encoder is done; the recording may be submitted.
    pub fn end(self) {
        // `Drop` ends the encoding.
    }
}

/// Bindings filled from slot 0. The nth call is the kernel's `[[buffer(n)]]`.
pub struct Bindings<'a, 'b> {
    encoder: &'a mut ComputeEncoder<'b>,
    next: usize,
}

impl<'a, 'b> Bindings<'a, 'b> {
    /// Bindings on `encoder`, starting at slot 0.
    pub fn new(encoder: &'a mut ComputeEncoder<'b>) -> Self {
        Self { encoder, next: 0 }
    }

    /// The next slot.
    pub fn set(&mut self, binding: Binding<'_>) -> Result<(), DeviceError> {
        let index = self.next;
        self.next += 1;
        self.encoder.set_binding(index, binding)
    }

    /// Bind a slice of slots starting at the next slot, batching contiguous
    /// buffer slots into one `setBuffers:offsets:withRange:` call.
    pub fn set_all(&mut self, bindings: &[Binding<'_>]) -> Result<(), DeviceError> {
        let start = self.next;
        self.encoder.set_bindings(start, bindings)?;
        self.next += bindings.len();
        Ok(())
    }

    /// [`ComputeEncoder::dispatch_groups`] on the encoder these bindings fill.
    pub fn dispatch_groups(
        &mut self,
        groups_x: usize,
        groups_y: usize,
        threads_per_group: usize,
    ) -> Result<(), DeviceError> {
        self.encoder
            .dispatch_groups(groups_x, groups_y, threads_per_group)
    }
}

impl Drop for ComputeEncoder<'_> {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}

/// A count as Metal's unsigned integer: both are the pointer width on the
/// 64-bit targets Metal runs on.
fn to_ns(n: usize) -> NSUInteger {
    NSUInteger::try_from(n).expect("NSUInteger holds a usize on every Metal target")
}
