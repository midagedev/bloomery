//! The load's staging ring: pinned host slots a weight upload copies
//! through, so the host memcpy of one piece overlaps the device copy of the
//! piece before it, instead of every segment staging its own packing and
//! waiting for its own copy. A slot is reused only once the event recorded
//! after its copy has passed; one stream synchronize at the end of the load
//! covers every copy ([`UploadRing::finish`]), and the drop drains each
//! slot's event, so a load abandoned mid-upload frees nothing a copy still
//! reads.

use crate::GpuError;
use crate::graph::MappedHost;
use crate::planes::{self, Format};
use crate::tensor::window;
use ::model::placement::load_progress;
use cuda_core::{CudaStream, DeviceCopy, PinnedHostBuffer, sys};
use gguf::Split;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

// The staged uploads are the file's bytes read as the device's little-endian
// words; a target of another endianness would need a repacking path, not a
// silent reinterpretation.
#[cfg(not(target_endian = "little"))]
compile_error!(
    "the staged weight uploads treat file bytes as little-endian device words; this target is not little-endian"
);

/// Slots in the ring: one being copied to the device, one being filled, one
/// more so a fault burst on the filling side does not stall the pipe.
const SLOTS: usize = 3;
/// The most bytes one slot holds: pieces of this size amortize the copy
/// enqueue and the event around them, and larger slots would pin host
/// memory the tiers need for little more overlap. A ring whose pieces are read from
/// their files ([`UploadRing::reading`]) takes twice the bytes: each piece's reads end in a
/// barrier of the whole team, and fewer pieces pay it less often.
const SLOT_MAX: usize = 32 << 20;
/// The most bytes one slot of a ring that reads its pieces holds.
const SLOT_MAX_READING: usize = if READ_PIECES { 2 * SLOT_MAX } else { SLOT_MAX };
/// The least bytes one slot holds, so a small load — a gate's few tensors —
/// pins a small ring rather than a maximum one.
const SLOT_MIN: usize = 256 << 10;
/// The least bytes a piece is worth the worker pool for; shorter pieces copy
/// on the calling thread, the dispatch costing more than the copy.
pub(crate) const TEAM_MIN: usize = 1 << 20;

/// One staging slot: its pinned bytes and the event recorded after the copy
/// that last read them.
struct Slot {
    host: PinnedHostBuffer<u8>,
    done: cuda_core::CudaEvent,
}

/// A bounded ring of pinned staging slots, one per load: the uploads copy
/// each piece into the next free slot and enqueue the device copy from it,
/// so at most [`SLOTS`] pieces are in flight and the host side runs ahead of
/// the device by that much. Not sync: a load is one thread's work.
pub(crate) struct UploadRing {
    slots: Vec<Slot>,
    next: usize,
    /// The files whose mappings the pieces are slices of ([`UploadRing::reading`]): a piece of
    /// one is read from its file into the slot rather than copied from its pages.
    origins: Vec<os::MappedFile>,
    /// The load's count of placed bytes ([`UploadRing::report_load`]): `None` for a ring that
    /// reports nothing.
    counted: Option<Counted>,
    /// Mapped host memory a load's tensor lies in ([`UploadRing::writes_on_host`]): a piece whose
    /// place is there is written by the host, not copied by the card.
    on_host: Option<Arc<MappedHost>>,
    /// The tensors this ring's uploads requantized, which [`UploadRing::finish`] says in one line:
    /// one line a ring that requantized something, so one per card on a plan that loads each
    /// card's weights through its own call.
    requants: gguf::requant::Tally,
}

/// What a counting ring told [`load_progress`] it would place, and what it has staged.
struct Counted {
    budget: u64,
    staged: u64,
}

/// Whether a piece of a file mapping is read from the file into its slot instead of copied
/// from the mapping's pages. On Windows the first touch of a mapped page is a soft fault the
/// kernel serves one at a time, so the copy gains nothing from more workers and every touched
/// page must be unmapped afterwards, while positioned reads on handles opened for overlapped
/// I/O run in parallel at the page cache's own pace. Elsewhere the copy from the mapping stays
/// until the reads are measured there.
const READ_PIECES: bool = cfg!(windows);

/// One tensor's staged upload: where its bytes go on the device, the size
/// of the allocation there, and how its refusals name it.
pub(crate) struct Stage<'a> {
    pub(crate) what: &'static str,
    pub(crate) name: &'a str,
    pub(crate) dst: sys::CUdeviceptr,
    pub(crate) dst_bytes: usize,
}

impl UploadRing {
    /// Upper bound on the pinned host bytes of a ring made by [`UploadRing::new`], including
    /// small loads: the one a parts load plans its host room around. A reading ring's slots
    /// reach [`SLOT_MAX_READING`], and no host plan counts them.
    pub(crate) const HOST_MAX: u64 = (SLOTS * SLOT_MAX) as u64;

    /// A ring for a load of `budget` upload bytes: [`SLOTS`] slots of the
    /// budget's share, each between [`SLOT_MIN`] and [`SLOT_MAX`]; a load of
    /// nothing takes no slots. `stream`'s context must be current (the
    /// pinned allocation and the events are made in it).
    pub(crate) fn new(stream: &CudaStream, budget: usize) -> Result<UploadRing, GpuError> {
        UploadRing::sized(stream, budget, SLOT_MAX)
    }

    /// [`UploadRing::new`] with slots up to `slot_max`.
    fn sized(stream: &CudaStream, budget: usize, slot_max: usize) -> Result<UploadRing, GpuError> {
        let ctx = stream.context();
        let n = usize::from(budget != 0) * SLOTS;
        let slot = budget.div_ceil(SLOTS).clamp(SLOT_MIN, slot_max);
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(Slot {
                host: PinnedHostBuffer::zeroed(ctx, slot).map_err(|source| GpuError::Driver {
                    op: Some("cuMemAllocHost (the upload ring)"),
                    source,
                })?,
                done: ctx
                    .new_event_with_flags(None)
                    .map_err(|source| GpuError::Driver {
                        op: Some("cuEventCreate (the upload ring)"),
                        source,
                    })?,
            });
        }
        Ok(UploadRing {
            slots,
            next: 0,
            origins: Vec::new(),
            counted: None,
            on_host: None,
            requants: gguf::requant::Tally::default(),
        })
    }

    /// A ring for a load of `budget` upload bytes that takes the pieces that are slices of
    /// `split`'s file mappings from their files, as [`READ_PIECES`] says, so those pages are
    /// never touched, in slots up to [`SLOT_MAX_READING`]. A file that cannot be opened for
    /// reads is refused by name.
    pub(crate) fn reading(
        stream: &CudaStream,
        budget: usize,
        split: &Split,
    ) -> Result<UploadRing, GpuError> {
        let mut ring = UploadRing::sized(stream, budget, SLOT_MAX_READING)?;
        if READ_PIECES {
            for (map, path) in split.file_maps() {
                let origin = os::MappedFile::new(map, path).map_err(|e| {
                    GpuError::shape("UploadRing::reading", format!("{}: {e}", path.display()))
                })?;
                ring.origins.push(origin);
            }
        }
        Ok(ring)
    }

    /// Count this ring's pieces in the load's progress ([`load_progress`]): the budget it was made
    /// for is the bytes the load expects, each staged piece the bytes it has placed, and the
    /// synchronize that ends the copies settles the rest (a zeroed tail is never staged).
    pub(crate) fn report_load(&mut self, budget: usize) {
        let budget = u64::try_from(budget).unwrap_or(u64::MAX);
        load_progress::expect(budget);
        self.counted = Some(Counted { budget, staged: 0 });
    }

    /// The load's tensor that lies in `page` is written there by the host: its pieces, whose
    /// device addresses fall inside the page, take the host's own copy, which is done when the
    /// call that staged the piece returns. Nothing else writes or reads the page before the load
    /// ends.
    pub(crate) fn writes_on_host(&mut self, page: Option<Arc<MappedHost>>) {
        self.on_host = page;
    }

    /// `bytes` staged: the load's progress moves by them when this ring counts.
    fn staged(&mut self, bytes: usize) {
        if let Some(c) = &mut self.counted {
            let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
            c.staged = c.staged.saturating_add(bytes);
            load_progress::placed(bytes);
        }
    }

    /// Copy the first `take` bytes of `src`'s slices, in order, into the
    /// bytes at `stage.dst` on `stream`, through the ring. The copy stays
    /// inside `stage.dst_bytes` and never touches the bytes past `take`,
    /// which the caller's zeroed buffer owns (a padded format's tail is zero
    /// because nothing was copied over it). Nothing reads the slices once a
    /// piece's host memcpy has returned. A refusal from a piece already
    /// enqueued drains the stream first, so the buffer this error is about
    /// to drop is not freed under a running copy.
    pub(crate) fn copy_bytes(
        &mut self,
        stream: &CudaStream,
        stage: &Stage<'_>,
        src: &[&[u8]],
        take: usize,
    ) -> Result<(), GpuError> {
        let Stage {
            what,
            name,
            dst,
            dst_bytes,
        } = *stage;
        let held: usize = src.iter().map(|s| s.len()).sum();
        if held < take {
            return Err(GpuError::shape(
                what,
                format!("tensor {name} holds {held} bytes, its upload takes {take}"),
            ));
        }
        if take > dst_bytes {
            return Err(GpuError::shape(
                what,
                format!("tensor {name}: an upload of {take} bytes into a {dst_bytes}-byte buffer"),
            ));
        }
        let Some(slot_bytes) = self.slots.first().map(|s| s.host.len()) else {
            return if take == 0 {
                Ok(())
            } else {
                Err(GpuError::shape(
                    what,
                    format!("tensor {name}: the ring holds no slots for {take} bytes"),
                ))
            };
        };
        let mut at = 0usize;
        let mut left = take;
        for slice in src {
            if left == 0 {
                break;
            }
            let mut run = &slice[..slice.len().min(left)];
            while !run.is_empty() {
                let piece = run.len().min(slot_bytes);
                let off = u64::try_from(at).map_err(|_| {
                    GpuError::shape(what, format!("tensor {name}: byte {at} passes u64"))
                })?;
                self.push(stream, dst + off, &run[..piece], (what, name))?;
                at += piece;
                run = &run[piece..];
                left -= piece;
            }
        }
        Ok(())
    }

    /// Split the first `take` bytes of `src`'s slices — whole rows of `row_recs`
    /// records of `format`, a slice a run of rows — into two planes on the
    /// device: the codes into the bytes at `codes.dst`, the scale bytes into
    /// those at `heads.dst` ([`planes`]), a slot's worth of rows a piece. Each
    /// piece's rows are split straight into the slot's two regions, so every
    /// file byte is read once and written once, and one event follows the
    /// piece's two copies. A row a check refuses, a slice that is not whole
    /// rows and planes the rows overrun are refused by name, the stream
    /// drained first when a piece is already enqueued.
    pub(crate) fn copy_split(
        &mut self,
        stream: &CudaStream,
        (codes, heads): (&Stage<'_>, &Stage<'_>),
        (format, row_recs): (Format, usize),
        src: &[&[u8]],
        take: usize,
    ) -> Result<(), GpuError> {
        let (what, name) = (codes.what, codes.name);
        let shape = |detail: String| GpuError::shape(what, format!("tensor {name}: {detail}"));
        let (row, code_row, head_row) = planes::row_widths(format, row_recs).map_err(shape)?;
        let held: usize = src.iter().map(|s| s.len()).sum();
        if held < take || !take.is_multiple_of(row) {
            return Err(shape(format!(
                "{held} bytes held, {take} taken, are not whole rows of {row} bytes"
            )));
        }
        let rows = take / row;
        if rows * code_row != codes.dst_bytes || rows * head_row != heads.dst_bytes {
            let detail = format!(
                "{rows} rows split into {} and {} plane bytes, the buffers hold {} and {}",
                rows * code_row,
                rows * head_row,
                codes.dst_bytes,
                heads.dst_bytes
            );
            return Err(shape(detail));
        }
        let Some(slot_bytes) = self.slots.first().map(|s| s.host.len()) else {
            return if take == 0 {
                Ok(())
            } else {
                Err(shape(format!("the ring holds no slots for {take} bytes")))
            };
        };
        let per_piece = planes::piece_rows(format, row_recs, slot_bytes).ok_or_else(|| {
            shape(format!(
                "a row of {row} bytes does not fit a {slot_bytes}-byte slot"
            ))
        })?;
        let mut first = 0usize;
        let mut left = take;
        for slice in src {
            if left == 0 {
                break;
            }
            let mut run = &slice[..slice.len().min(left)];
            if !run.len().is_multiple_of(row) {
                let detail = format!("a span of {} bytes is not whole rows of {row}", run.len());
                return Err(shape(detail));
            }
            while !run.is_empty() {
                let n = (run.len() / row).min(per_piece);
                let (piece, rest) = run.split_at(n * row);
                let at = |plane: &Stage<'_>, per: usize| {
                    u64::try_from(first * per)
                        .map(|off| plane.dst + off)
                        .map_err(|_| shape(format!("row {first} passes u64")))
                };
                self.push_split(
                    stream,
                    (at(codes, code_row)?, at(heads, head_row)?),
                    (format, row_recs, first),
                    piece,
                    (what, name),
                )?;
                first += n;
                left -= piece.len();
                run = rest;
            }
        }
        Ok(())
    }

    /// Wait for every copy this ring enqueued: the load's one synchronize,
    /// which the caller owes before anything it staged is read or released.
    pub(crate) fn finish(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        stream.synchronize()?;
        if let Some(c) = &mut self.counted {
            load_progress::placed(
                c.budget
                    .saturating_sub(std::mem::replace(&mut c.staged, c.budget)),
            );
        }
        // This ring's one line for the values it changed: a requantized tensor is never silent.
        if let Some(note) = std::mem::take(&mut self.requants).note() {
            eprintln!("{note}");
        }
        Ok(())
    }

    /// One tensor of file type `ty` and `from_bytes` file bytes requantized into `rows` in
    /// `took` of host time, for the line [`UploadRing::finish`] prints.
    pub(crate) fn requantized(
        &mut self,
        ty: gguf::GgmlType,
        from_bytes: usize,
        rows: &gguf::requant::Q8_0Rows,
        took: std::time::Duration,
    ) {
        self.requants.add(ty, from_bytes, rows, took);
    }

    /// One piece: wait the next slot's earlier copy out, memcpy the piece
    /// into it, enqueue the device copy, and record the slot's event after
    /// it — the event is what the next use of the slot and the drop wait.
    /// A read the file cannot give is refused under `name`, the stream drained
    /// first: a piece before this one may still be copying into the caller's
    /// buffer, which this error is about to drop.
    fn push(
        &mut self,
        stream: &CudaStream,
        at: sys::CUdeviceptr,
        piece: &[u8],
        (what, name): (&'static str, &str),
    ) -> Result<(), GpuError> {
        let origin = origin_of(&self.origins, piece);
        let i = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[i];
        slot.done.synchronize().map_err(|source| GpuError::Driver {
            op: Some("cuEventSynchronize (an upload slot)"),
            source,
        })?;
        let len = piece.len();
        let staging = &mut slot.host.as_mut_slice()[..len];
        match origin {
            Some((file, offset)) => {
                if let Err(detail) = read_pool(staging, file, offset) {
                    let _ = stream.synchronize();
                    return Err(GpuError::shape(what, format!("tensor {name}: {detail}")));
                }
            }
            None => memcpy_pool(staging, piece),
        }
        place_from_slot(stream, at, staging, self.on_host.as_deref())?;
        if let Err(source) = slot.done.record(stream) {
            // The copy above sits enqueued without its event: nothing may
            // free the slot before it completes, so the stream is drained
            // here rather than left to the drop's event waits.
            let _ = stream.synchronize();
            return Err(GpuError::Driver {
                op: Some("the upload event of a staged piece"),
                source,
            });
        }
        self.staged(len);
        Ok(())
    }

    /// One split piece: wait the next slot's earlier copy out, split `piece`'s
    /// rows into its two regions ([`planes::fill_piece`], rows from `first` of the
    /// tensor), enqueue the two device copies and record the slot's event after
    /// them.
    fn push_split(
        &mut self,
        stream: &CudaStream,
        (codes_at, heads_at): (sys::CUdeviceptr, sys::CUdeviceptr),
        (format, row_recs, first): (Format, usize, usize),
        piece: &[u8],
        (what, name): (&'static str, &str),
    ) -> Result<(), GpuError> {
        let origin = origin_of(&self.origins, piece);
        let i = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[i];
        slot.done.synchronize().map_err(|source| GpuError::Driver {
            op: Some("cuEventSynchronize (an upload slot)"),
            source,
        })?;
        let (row, code_row, head_row) = planes::row_widths(format, row_recs)
            .map_err(|detail| GpuError::shape(what, format!("tensor {name}: {detail}")))?;
        let rows = piece.len() / row;
        let (code_len, head_len) = (rows * code_row, rows * head_row);
        let staging = &mut slot.host.as_mut_slice()[..code_len + head_len];
        let filled = match origin {
            Some((file, offset)) => planes::fill_piece_read(
                format,
                row_recs,
                first,
                (file, offset, piece.len()),
                staging,
            ),
            None => planes::fill_piece(format, row_recs, first, piece, staging),
        };
        if let Err(detail) = filled {
            // A piece before this one may still be copying into the caller's
            // buffers, which this error is about to drop.
            let _ = stream.synchronize();
            return Err(GpuError::shape(what, format!("tensor {name}: {detail}")));
        }
        let (codes, heads) = staging.split_at(code_len);
        for (at, bytes) in [(codes_at, codes), (heads_at, heads)] {
            place_from_slot(stream, at, bytes, self.on_host.as_deref())?;
        }
        if let Err(source) = slot.done.record(stream) {
            let _ = stream.synchronize();
            return Err(GpuError::Driver {
                op: Some("the upload event of a staged piece"),
                source,
            });
        }
        self.staged(code_len + head_len);
        Ok(())
    }
}

/// `piece`'s file and offset, when it is a slice of one of `origins`' mappings and large enough
/// to be worth the workers' reads ([`TEAM_MIN`]).
fn origin_of<'a>(origins: &'a [os::MappedFile], piece: &[u8]) -> Option<(&'a os::MappedFile, u64)> {
    if piece.len() < TEAM_MIN {
        return None;
    }
    origins
        .iter()
        .find_map(|o| o.offset_of(piece).map(|at| (o, at)))
}

/// `staging`, bytes of a ring slot, into the `staging.len()` bytes at device address `at`: written
/// by the host where they lie in `on_host`, copied by the card otherwise ([`enqueue_from_slot`]).
/// A place that starts inside the page and leaves it is refused by name.
fn place_from_slot(
    stream: &CudaStream,
    at: sys::CUdeviceptr,
    staging: &[u8],
    on_host: Option<&MappedHost>,
) -> Result<(), GpuError> {
    let Some((page, off)) = on_host.and_then(|page| {
        let off = usize::try_from(at.checked_sub(page.dev_at(0))?).ok()?;
        (off < page.bytes()).then_some((page, off))
    }) else {
        return enqueue_from_slot(stream, at, staging);
    };
    if off
        .checked_add(staging.len())
        .is_none_or(|end| end > page.bytes())
    {
        return Err(GpuError::shape(
            "UploadRing::place_from_slot",
            format!(
                "{} bytes at byte {off} of a page of {} on the host",
                staging.len(),
                page.bytes()
            ),
        ));
    }
    // SAFETY: the span is inside the allocation, checked above; the slot is another allocation;
    // and until the load ends nothing else reads or writes the page
    // ([`UploadRing::writes_on_host`]).
    unsafe {
        std::ptr::copy_nonoverlapping(staging.as_ptr(), page.host_at(off), staging.len());
    }
    Ok(())
}

/// Enqueue the copy of `staging`, bytes of a ring slot, to the `staging.len()`
/// bytes at `at` of a caller's allocation, which the caller sized to hold them.
/// A refusal drains the stream first: a piece before this one may still be
/// copying into the buffer the error is about to drop.
fn enqueue_from_slot(
    stream: &CudaStream,
    at: sys::CUdeviceptr,
    staging: &[u8],
) -> Result<(), GpuError> {
    // SAFETY: the window is the `staging.len()` bytes at `at` of the caller's
    // allocation, inside the size its `Stage` states; the allocation is a
    // cuMemAlloc one that outlives this window, which is released below and
    // frees nothing.
    let mut window = unsafe { window::<u8>(at, staging.len(), stream.context()) };
    // SAFETY: `staging` is pinned memory a ring slot owns and nothing rewrites
    // before the slot's event — recorded by the caller after this copy — has
    // passed: the next use of the slot waits it, and the ring's drop waits
    // every slot's. The copy is enqueued, not run, here.
    let enqueue = unsafe { window.copy_from_host_async_unchecked(stream, staging) };
    drop(ManuallyDrop::into_inner(window));
    if let Err(source) = enqueue {
        let _ = stream.synchronize();
        return Err(GpuError::Driver {
            op: Some("the staged copy of an upload piece"),
            source,
        });
    }
    Ok(())
}

impl Drop for UploadRing {
    fn drop(&mut self) {
        // The pinned bytes outlive any copy still reading them: a slot's
        // event was recorded after its last copy, and one whose record
        // failed had its stream drained at once. A failure here is
        // unreportable and ignored — the load that owned this ring is
        // already refusing.
        for slot in &self.slots {
            let _ = slot.done.synchronize();
        }
    }
}

/// `src` into `dst` over the resident worker pool: the host side of the
/// upload is the memcpy of the source pages plus their first faults, which
/// one core serves slower than the device copies drain. The pool's workers
/// run on their own cores; threads spawned here would inherit the calling
/// thread's affinity, which a binary pins to one core before its load. A
/// short piece copies on the calling thread.
fn memcpy_pool(dst: &mut [u8], src: &[u8]) {
    let n = dst.len();
    debug_assert_eq!(n, src.len());
    if n < TEAM_MIN {
        dst.copy_from_slice(src);
        return;
    }
    let out = SharedDst(dst.as_mut_ptr());
    threads::pool().for_each_chunk(n, |r| {
        let out = &out;
        // SAFETY: `for_each_chunk` hands each call a disjoint range inside
        // `0..n`, `src` and `dst` both hold `n` bytes and do not overlap (one
        // is the ring's pinned slot, the other a file mapping or a host
        // buffer), and `dst` stays borrowed until every chunk has returned.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(r.start), out.0.add(r.start), r.len());
        }
    });
}

/// `dst` filled from `file` at `offset` over the resident worker pool, each worker reading its
/// own chunk straight into the slot: the same bytes [`memcpy_pool`] would copy from the
/// file's mapping, without touching its pages. A read that fails is the error, the first chunk's
/// in file order.
fn read_pool(dst: &mut [u8], file: &os::MappedFile, offset: u64) -> Result<(), String> {
    let n = dst.len();
    let out = SharedDst(dst.as_mut_ptr());
    let failed: Mutex<Option<(usize, usize, String)>> = Mutex::new(None);
    threads::pool().for_each_chunk(n, |r| {
        let out = &out;
        // SAFETY: `for_each_chunk` hands each call a disjoint range inside `0..n`, `dst` holds
        // `n` bytes and stays borrowed until every chunk has returned.
        let chunk = unsafe { std::slice::from_raw_parts_mut(out.0.add(r.start), r.len()) };
        if let Err(e) = file.read_exact_at(chunk, offset + r.start as u64) {
            let mut first = failed.lock().unwrap_or_else(PoisonError::into_inner);
            if first.as_ref().is_none_or(|(at, ..)| r.start < *at) {
                *first = Some((r.start, r.len(), e.to_string()));
            }
        }
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        None => Ok(()),
        Some((at, len, e)) => Err(format!(
            "reading {len} file bytes at offset {}: {e}",
            offset + at as u64
        )),
    }
}

/// `f` of each of `items` over the resident worker pool, the results in item
/// order: every thread takes the next item as it finishes one, so items of
/// uneven cost keep every core busy. `f` must not use the pool itself
/// (`for_each_chunk` is not reentrant).
pub(crate) fn pool_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let todo: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let done: Vec<Mutex<Option<R>>> = todo.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let pool = threads::pool();
    pool.for_each_chunk(pool.threads(), |_| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = todo.get(i) else { break };
            let item = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some(item) = item {
                let r = f(item);
                *done[i].lock().unwrap_or_else(PoisonError::into_inner) = Some(r);
            }
        }
    });
    done.into_iter()
        .filter_map(|d| d.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect()
}

/// A host packing of `rows` rows of `row_bytes` bytes each (`src`) into two
/// word planes of `widths[0]` and `widths[1]` words a row, over the resident
/// worker pool ([`pool_map`]): `pack(first, src, qs, e)` packs the run of
/// whole rows from row `first` that its slices hold, into planes zeroed
/// first (new memory on huge pages, [`os::advise_huge_within`]), and its first
/// refusal in row order is `what`'s. A short input packs on the calling
/// thread ([`TEAM_MIN`]).
pub(crate) fn pack_planes(
    what: &'static str,
    src: &[u8],
    (rows, row_bytes): (usize, usize),
    widths: [usize; 2],
    pack: impl Fn(usize, &[u8], &mut [u32], &mut [u32]) -> Result<(), String> + Sync,
) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
    let words = |w: usize| {
        rows.checked_mul(w)
            .ok_or_else(|| GpuError::shape(what, format!("{rows} rows of {w} words pass usize")))
    };
    let (mut qs, mut e) = (vec![0u32; words(widths[0])?], vec![0u32; words(widths[1])?]);
    os::advise_huge_within(&mut qs);
    os::advise_huge_within(&mut e);
    if rows.checked_mul(row_bytes) != Some(src.len()) {
        return Err(GpuError::shape(
            what,
            format!("{} bytes are not {rows} rows of {row_bytes}", src.len()),
        ));
    }
    let refused = if src.len() < TEAM_MIN {
        pack(0, src, &mut qs, &mut e).err()
    } else {
        let run = rows.div_ceil(4 * threads::pool().threads()).max(1);
        let tasks: Vec<_> = src
            .chunks(run * row_bytes)
            .zip(qs.chunks_mut((run * widths[0]).max(1)))
            .zip(e.chunks_mut((run * widths[1]).max(1)))
            .enumerate()
            .map(|(i, ((src, qs), e))| (i * run, src, qs, e))
            .collect();
        pool_map(tasks, |(first, src, qs, e)| pack(first, src, qs, e))
            .into_iter()
            .find_map(Result::err)
    };
    match refused {
        Some(detail) => Err(GpuError::shape(what, detail)),
        None => Ok((qs, e)),
    }
}

/// The destination of [`memcpy_pool`], shared with the pool's workers, each
/// of which writes only its own chunk.
struct SharedDst(*mut u8);

// SAFETY: the pointer is written only through disjoint chunk ranges, each by
// one worker, while the `&mut` it came from is held by `memcpy_pool`.
unsafe impl Sync for SharedDst {}

/// `data` as its bytes, for a copy that treats them as raw: every element of
/// a `DeviceCopy` type is initialized plain bytes (a byte-for-byte copy is
/// the trait's own identity), and u8's alignment divides every alignment.
pub(crate) fn bytes_of<T: DeviceCopy>(data: &[T]) -> &[u8] {
    // SAFETY: the length covers exactly `data`'s initialized bytes and
    // reading bytes through a lower alignment is always sound.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

#[cfg(test)]
mod tests {
    use super::{Stage, TEAM_MIN, UploadRing, origin_of, read_pool};
    use crate::GpuError;
    use crate::mxfp4::{Mxfp4, Nvfp4, repack};
    use crate::q8f32::{E4m3Scales, bf16_mxfp8_planes, e4m3_planes};

    type Packed = Result<(Vec<u32>, Vec<u32>), GpuError>;

    /// The planes `pack` makes of `rows` rows of `src` at once, past [`TEAM_MIN`] so its runs
    /// go to the pool, are those of packing the rows one at a time.
    fn pooled_as_by_rows(rows: usize, src: &[u8], pack: impl Fn(&[u8], usize) -> Packed) {
        assert!(src.len() >= TEAM_MIN);
        let (mut qs, mut e) = (Vec::new(), Vec::new());
        for row in src.chunks(src.len() / rows) {
            let (q, x) = pack(row, 1).unwrap_or_else(|err| panic!("{err}"));
            qs.extend(q);
            e.extend(x);
        }
        let whole = pack(src, rows).unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(whole, (qs, e));
    }

    /// Every host packing over the pool (`pack_planes`) gives the planes of packing its rows one
    /// at a time, and names the first refused row of the tensor, not of a run.
    #[test]
    fn pooled_packings_match_row_by_row_and_name_the_first_refused_row() {
        let bytes = |n: usize, f: fn(usize) -> u8| (0..n).map(f).collect::<Vec<u8>>();
        let fp4 = |i: usize| (i * 7 % 0x7F) as u8;
        let rows = 16384;
        let mut nv = bytes(rows * 72, fp4);
        pooled_as_by_rows(rows, &nv, |b, r| {
            repack::<Nvfp4>(b, r, 128).map(|p| (p.qs, p.e))
        });
        let mx4 = bytes(rows * 68, |i| {
            if i % 17 == 0 {
                127
            } else {
                (i * 7 % 0x7F) as u8
            }
        });
        pooled_as_by_rows(rows, &mx4, |b, r| {
            repack::<Mxfp4>(b, r, 128).map(|p| (p.qs, p.e))
        });
        let mx8 = bytes(
            8192 * 132,
            |i| if i % 33 == 0 { 127 } else { (i % 0x70) as u8 },
        );
        pooled_as_by_rows(8192, &mx8, |b, r| e4m3_planes(E4m3Scales::Mxfp8, b, r, 128));
        let b128 = bytes(8192 * 132, |i| match i % 132 {
            0..4 => 1.0f32.to_le_bytes()[i % 132],
            _ => (i % 0x70) as u8,
        });
        pooled_as_by_rows(8192, &b128, |b, r| {
            e4m3_planes(E4m3Scales::Fp8B128, b, r, 128)
        });
        let bf16 = bytes(4096 * 256, |i| (i % 0x7E) as u8);
        pooled_as_by_rows(4096, &bf16, |b, r| bf16_mxfp8_planes(b, r, 128));
        for row in [rows - 1, rows / 2] {
            nv[row * 72 + 36 + 1] = 0xFF;
        }
        let err = repack::<Nvfp4>(&nv, rows, 128)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("row {} block 1 sub-block 1", rows / 2)),
            "{err}"
        );
    }

    /// `bytes` as a file of its own: its path and its read-only mapping.
    fn mapped(tag: &str, bytes: &[u8]) -> (std::path::PathBuf, memmap2::Mmap) {
        let path = std::env::temp_dir().join(format!("upload-{}-{tag}", std::process::id()));
        std::fs::write(&path, bytes).expect("the file is written");
        let file = std::fs::File::open(&path).expect("the file opens");
        // SAFETY: the file is this test's own and nothing writes it while it is mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.expect("the file maps");
        (path, map)
    }

    /// A piece read from its file by the workers is the piece's bytes the mapping holds, whatever
    /// its length and offset; only a piece of the origin's mapping is found, and a piece under
    /// [`TEAM_MIN`] is not worth the workers' reads.
    #[test]
    fn a_piece_read_by_the_workers_is_the_mappings_bytes() {
        let bytes: Vec<u8> = (0..(9u32 << 20))
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let (path, map) = mapped("pool", &bytes);
        let origins = [os::MappedFile::new(&map, &path).expect("the origin opens")];
        let mut held = Vec::new();
        for (from, len) in [(0, TEAM_MIN), (4097, 5 << 20), (1 << 20, (8 << 20) - 3)] {
            let piece = &map[from..from + len];
            let (file, offset) = origin_of(&origins, piece).expect("a piece of the mapping");
            let mut dst = vec![0xA5u8; len];
            read_pool(&mut dst, file, offset).unwrap_or_else(|e| panic!("{e}"));
            held.push((offset == from as u64, dst == piece));
        }
        let short = origin_of(&origins, &map[..TEAM_MIN - 1]);
        let other = vec![0u8; TEAM_MIN];
        let elsewhere = origin_of(&origins, &other);
        let _ = std::fs::remove_file(&path);
        assert_eq!(held, [(true, true); 3]);
        assert!(short.is_none() && elsewhere.is_none());
    }

    /// A read the file cannot give is the error naming the bytes and offset it was for.
    #[test]
    fn a_piece_the_file_cannot_give_is_refused_by_name() {
        let bytes = vec![7u8; 8 << 20];
        let (path, map) = mapped("pool-long", &bytes);
        let short = std::env::temp_dir().join(format!("upload-{}-short", std::process::id()));
        std::fs::write(&short, &bytes[..4 << 20]).expect("the short file is written");
        let origin = os::MappedFile::new(&map, &short).expect("the origin opens");
        let mut dst = vec![0u8; 6 << 20];
        let err = read_pool(&mut dst, &origin, 1 << 20).expect_err("past the short file's end");
        let _ = (std::fs::remove_file(&path), std::fs::remove_file(&short));
        assert!(
            err.starts_with("reading ")
                && err.contains("file bytes at offset")
                && err.contains("the file ends"),
            "{err}"
        );
    }

    /// A tensor whose file ends inside it is refused under its own name, with the stream drained
    /// first: the first piece of it was already enqueued, and the buffer this error drops is
    /// the one that copy writes.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_failed_read_is_refused_under_its_tensor() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let bytes = vec![7u8; 8 << 20];
        let (path, map) = mapped("push", &bytes);
        let short = std::env::temp_dir().join(format!("upload-{}-push-short", std::process::id()));
        std::fs::write(&short, &bytes[..4 << 20]).expect("the short file is written");
        let mut ring = UploadRing::new(&stream, bytes.len()).expect("a ring");
        ring.origins
            .push(os::MappedFile::new(&map, &short).expect("the origin opens"));
        let dst =
            cuda_core::DeviceBuffer::from_host(&stream, &vec![0u8; bytes.len()]).expect("a buffer");
        let stage = Stage {
            what: "test",
            name: "test_tensor.weight",
            dst: dst.cu_deviceptr(),
            dst_bytes: dst.num_bytes(),
        };
        let err = ring
            .copy_bytes(&stream, &stage, &[&map[..]], bytes.len())
            .expect_err("the file ends inside the tensor");
        let _ = (std::fs::remove_file(&path), std::fs::remove_file(&short));
        let err = err.to_string();
        assert!(
            err.contains("tensor test_tensor.weight") && err.contains("the file ends"),
            "{err}"
        );
    }

    /// A ring that reads no piece from a file pins the slots every platform pins, however large
    /// its budget: the larger slot is the reading ring's alone.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_ring_that_reads_nothing_pins_the_common_slot() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut ring = UploadRing::new(&stream, 1 << 30).expect("a ring");
        let sizes: Vec<usize> = ring
            .slots
            .iter_mut()
            .map(|s| s.host.as_mut_slice().len())
            .collect();
        assert_eq!(sizes, [super::SLOT_MAX; super::SLOTS]);
    }
}
