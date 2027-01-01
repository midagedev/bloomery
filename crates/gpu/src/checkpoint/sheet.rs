//! The copies of a state whose layout is its body's own ([`Sheet`]).
//!
//! [`super::saved::SeqState`] lays every body's stores out by one rule and cuts them by one. A body
//! whose rings are cut by a rule of their own, and a draft's planes beside a body's, list their
//! copies here instead: each host plane is given a place ([`Sheet::plane`]) and each copy off the
//! card fills part of one ([`Sheet::read`]), in the front of the copy or after it
//! ([`super::saved::Front`]). One list serves both ways a state is saved: [`Sheet::take`] runs it on
//! the engine stream into pageable memory and waits, [`Sheet::send`] on a save lane into one extent
//! of its pinned staging and does not; [`Sheet::keep`] is the second where the lane has room, for
//! planes the stream is about to write again. Every way the planes come back as [`HostPlane`]s of
//! the same values, so what puts a state back does not ask how it was saved: a read of a plane waits
//! for the copy that fills it ([`HostPlane::values`]).
//!
//! The stream a save is given is its caller's: what it runs next waits for the copy by the caller's own
//! rule. A plane another stream writes names it ([`Sheet::written_on`]), and the copy keeps the order
//! with that one itself: it reads the plane after what the stream holds and before what it is given next.

use std::marker::PhantomData;
use std::sync::Arc;

use cuda_core::{CudaStream, DeviceBuffer};

use super::saved::{LaneCopy, SaveLane};
use super::staging::{NoRoom, Staged, Staging};
use crate::GpuError;
use crate::tensor::{HostFill, Pitched, dtoh_2d, host_filled_beside};

const WHAT: &str = "saved planes";

/// The bytes a plane's place in an extent is a multiple of: a cache line.
const LINE: usize = 64;

fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}

/// A value a KV store's plane is made of.
pub trait PlaneValue: HostFill {
    fn card(buf: &DeviceBuffer<Self>) -> CardPlane<'_>;
    /// Host memory for `len` values, every page written ([`host_filled_beside`]).
    fn filled(stream: &CudaStream, len: usize) -> Result<Pages, GpuError>;
    /// The values of `pages`, `None` where they are of another kind.
    fn own(pages: Pages) -> Option<Vec<Self>>;
    fn pages(values: Vec<Self>) -> Pages;
}

/// A store's buffer on the card, by the kind of its values.
#[derive(Clone, Copy)]
pub enum CardPlane<'a> {
    U16(&'a DeviceBuffer<u16>),
    U32(&'a DeviceBuffer<u32>),
}

/// A plane's pageable host memory, by the kind of its values.
pub enum Pages {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Pages {
    /// The memory's first byte, for a copy to write.
    fn start(&mut self) -> *mut u8 {
        match self {
            Pages::U16(v) => v.as_mut_ptr().cast(),
            Pages::U32(v) => v.as_mut_ptr().cast(),
        }
    }

    /// Whether these are `slot`'s values in number and kind.
    fn is(&self, slot: &Slot) -> bool {
        let (len, one) = match self {
            Pages::U16(v) => (v.len(), size_of::<u16>()),
            Pages::U32(v) => (v.len(), size_of::<u32>()),
        };
        len == slot.len && len * one == slot.bytes
    }
}

impl PlaneValue for u16 {
    fn card(buf: &DeviceBuffer<u16>) -> CardPlane<'_> {
        CardPlane::U16(buf)
    }

    fn filled(stream: &CudaStream, len: usize) -> Result<Pages, GpuError> {
        Ok(Pages::U16(host_filled_beside(stream, len)?))
    }

    fn own(pages: Pages) -> Option<Vec<u16>> {
        match pages {
            Pages::U16(v) => Some(v),
            Pages::U32(_) => None,
        }
    }

    fn pages(values: Vec<u16>) -> Pages {
        Pages::U16(values)
    }
}

impl PlaneValue for u32 {
    fn card(buf: &DeviceBuffer<u32>) -> CardPlane<'_> {
        CardPlane::U32(buf)
    }

    fn filled(stream: &CudaStream, len: usize) -> Result<Pages, GpuError> {
        Ok(Pages::U32(host_filled_beside(stream, len)?))
    }

    fn own(pages: Pages) -> Option<Vec<u32>> {
        match pages {
            Pages::U32(v) => Some(v),
            Pages::U16(_) => None,
        }
    }

    fn pages(values: Vec<u32>) -> Pages {
        Pages::U32(values)
    }
}

/// A host plane of `len` values in the sheet that gave it out.
pub struct Place<T> {
    index: usize,
    len: usize,
    kind: PhantomData<fn() -> T>,
}

impl<T> Clone for Place<T> {
    fn clone(&self) -> Place<T> {
        *self
    }
}

impl<T> Copy for Place<T> {}

/// One copy off the card in values of its plane: `rows` runs of `width`, the card's from `card_off`
/// and `card_pitch` apart, the host's from `host_off` of the plane and `host_pitch` apart.
#[derive(Clone, Copy, Debug)]
pub struct Runs {
    pub rows: usize,
    pub width: usize,
    pub card_off: usize,
    pub card_pitch: usize,
    pub host_off: usize,
    pub host_pitch: usize,
}

/// Which part of the copy a read is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// What the sequence writes again as it goes on.
    Front,
    /// What it leaves alone while it keeps the front's positions.
    Rest,
}

#[derive(Clone)]
struct Slot {
    /// The plane's first byte in an extent that holds the whole sheet.
    at: usize,
    bytes: usize,
    len: usize,
    filled: fn(&CudaStream, usize) -> Result<Pages, GpuError>,
}

struct Read<'a> {
    card: CardPlane<'a>,
    card_off: usize,
    plane: usize,
    /// Of the plane, in bytes.
    host_off: usize,
    shape: Pitched,
}

impl Read<'_> {
    fn bytes(&self) -> u64 {
        (self.shape.width * self.shape.rows) as u64
    }
}

/// The planes of a state and the copies that fill them (the module doc).
#[derive(Default)]
pub struct Sheet<'a> {
    planes: Vec<Slot>,
    /// The bytes of an extent that holds every plane on its own cache lines.
    extent: usize,
    front: Vec<Read<'a>>,
    rest: Vec<Read<'a>>,
    /// The streams beside the caller's that write planes of the front.
    writers: Vec<&'a CudaStream>,
}

impl<'a> Sheet<'a> {
    /// `stream`, beside the one a save is given, writes planes of the front.
    pub fn written_on(&mut self, stream: &'a CudaStream) {
        self.writers.push(stream);
    }

    /// A host plane of `len` values.
    pub fn plane<T: PlaneValue>(&mut self, len: usize) -> Result<Place<T>, GpuError> {
        let over = || shape(format!("a plane of {len} values passes usize"));
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(over)?;
        let at = self.extent;
        self.extent = bytes
            .checked_next_multiple_of(LINE)
            .and_then(|b| b.checked_add(at))
            .ok_or_else(over)?;
        self.planes.push(Slot {
            at,
            bytes,
            len,
            filled: T::filled,
        });
        Ok(Place {
            index: self.planes.len() - 1,
            len,
            kind: PhantomData,
        })
    }

    /// `runs` of `from` into `to`, in `part` of the copy, after what the part already holds; nothing
    /// for runs of no values. The spans are checked against both buffers as the copy is enqueued.
    pub fn read<T: PlaneValue>(
        &mut self,
        part: Part,
        to: Place<T>,
        from: &'a DeviceBuffer<T>,
        runs: Runs,
    ) {
        if runs.rows == 0 || runs.width == 0 {
            return;
        }
        let z = size_of::<T>();
        // One run has no pitch to speak of: it is the run's own width.
        let pitch = |p: usize| if runs.rows == 1 { runs.width } else { p } * z;
        let read = Read {
            card: T::card(from),
            card_off: runs.card_off * z,
            plane: to.index,
            host_off: runs.host_off * z,
            shape: Pitched {
                width: runs.width * z,
                rows: runs.rows,
                dev_pitch: pitch(runs.card_pitch),
                host_pitch: pitch(runs.host_pitch),
            },
        };
        match part {
            Part::Front => self.front.push(read),
            Part::Rest => self.rest.push(read),
        }
    }

    /// The whole of `from` in the front of the copy, as a plane of its own.
    pub fn whole<T: PlaneValue>(
        &mut self,
        from: &'a DeviceBuffer<T>,
    ) -> Result<Place<T>, GpuError> {
        let to = self.plane(from.len())?;
        let runs = Runs {
            rows: 1,
            width: from.len(),
            card_off: 0,
            card_pitch: 0,
            host_off: 0,
            host_pitch: 0,
        };
        self.read(Part::Front, to, from, runs);
        Ok(to)
    }

    /// The host bytes of the planes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.planes.iter().map(|p| p.bytes).sum()
    }

    /// The pinned bytes the planes take of a save lane's staging ([`Sheet::send`]).
    pub fn staged_bytes(&self) -> Result<u64, GpuError> {
        Staging::takes(self.extent / size_of::<u16>(), 0)
    }

    /// The planes filled on `stream`, waited for here, in pageable memory: that of `pages`, plane by
    /// plane in the order they were given out, where it is as large and of the kind.
    pub fn take(&self, stream: &CudaStream, pages: Vec<Pages>) -> Result<Planes, GpuError> {
        let mut last = pages.into_iter();
        let mut filled = Vec::with_capacity(self.planes.len());
        for slot in &self.planes {
            let kept = last.next().filter(|p| p.is(slot));
            filled.push(match kept {
                Some(pages) => pages,
                None => (slot.filled)(stream, slot.len)?,
            });
        }
        for writer in &self.writers {
            stream.wait(&writer.record_event(None)?)?;
        }
        let at: Vec<*mut u8> = filled.iter_mut().map(Pages::start).collect();
        // SAFETY: each pointer is its plane's memory of the slot's bytes, in `filled`, which is
        // neither read nor freed before the synchronize below, that every path takes.
        let sent = unsafe {
            enqueue(stream, &self.planes, &self.front, |p| at[p])
                .and_then(|_| enqueue(stream, &self.planes, &self.rest, |p| at[p]))
        };
        let waited = stream.synchronize();
        sent?;
        waited?;
        Ok(self.hand_out(Held::Owned(filled.into_iter().map(Some).collect())))
    }

    /// The planes in `held`, for the places given out.
    fn hand_out(&self, held: Held) -> Planes {
        Planes {
            slots: self.planes.clone(),
            held,
        }
    }

    /// The planes filled on `lane` after everything `stream` and the planes' other writers hold so far,
    /// in one extent of its staging, and the copy, still running. With `keeps`, a call that keeps the
    /// sequence's first `keeps` positions waits for the front of it, and any other for all of it; the
    /// other writers are held back on the card until their planes are read. [`NoRoom`], nothing enqueued,
    /// when the staging has no free extent for the planes.
    pub fn send(
        &self,
        lane: &SaveLane,
        stream: &CudaStream,
        keeps: Option<u32>,
    ) -> Result<Result<(Planes, LaneCopy), NoRoom>, GpuError> {
        if keeps == Some(0) && !self.rest.is_empty() {
            return Err(shape(
                "a front for a call that keeps nothing, and rows of the planes read after it",
            ));
        }
        let mut staged = match lane.staging().lend(self.extent / size_of::<u16>(), 0)? {
            Ok(staged) => staged,
            Err(short) => return Ok(Err(short)),
        };
        let base = staged.rows_ptr();
        // SAFETY: every slot lies in the extent, which is lent to these planes alone
        // and neither read nor returned before the copy lands: the end event is held with it below,
        // and a failure in `run` waits for the lane's stream first.
        let at = |p: usize| unsafe { base.add(self.planes[p].at) };
        let after: Vec<&CudaStream> = [stream]
            .into_iter()
            .chain(self.writers.iter().copied())
            .collect();
        let copy = lane.run(
            &after,
            keeps.map(|n| (n, self.front.iter().map(Read::bytes).sum())),
            self.bytes() as u64,
            // SAFETY: `at`'s reasons, for the plane it points into.
            |stream| unsafe { enqueue(stream, &self.planes, &self.front, at) },
            // SAFETY: `at`'s reasons, for the plane it points into.
            |stream| unsafe { enqueue(stream, &self.planes, &self.rest, at) },
            None,
        )?;
        staged.hold(Arc::clone(copy.end()));
        for writer in &self.writers {
            match copy.front() {
                Some(front) => front.hold_back(writer)?,
                None => writer.wait(copy.end())?,
            }
        }
        Ok(Ok((self.hand_out(Held::Staged(Arc::new(staged))), copy)))
    }

    /// The planes as `stream` has written them so far, for a caller about to write them again there: on
    /// `lane` where its staging has room, what `stream` is given next held back on the card until they
    /// are read and nothing waited for here; else on `stream`, waited for ([`Sheet::take`], whose
    /// `pages` they are).
    pub fn keep(
        &self,
        lane: Option<&SaveLane>,
        stream: &CudaStream,
        pages: Vec<Pages>,
    ) -> Result<Planes, GpuError> {
        if let Some(lane) = lane
            && let Ok((planes, copy)) = self.send(lane, stream, None)?
        {
            stream.wait(copy.end())?;
            return Ok(planes);
        }
        self.take(stream, pages)
    }
}

/// `reads` enqueued on `stream`, plane `p`'s memory at `at(p)`. The calls made.
///
/// # Safety
///
/// `at(p)` must be the start of writable memory of `planes[p]`'s bytes that nothing reads, writes or
/// frees until the copies have completed.
unsafe fn enqueue(
    stream: &CudaStream,
    planes: &[Slot],
    reads: &[Read<'_>],
    at: impl Fn(usize) -> *mut u8,
) -> Result<u64, GpuError> {
    for r in reads {
        let bytes = planes[r.plane].bytes;
        let left = bytes.checked_sub(r.host_off).ok_or_else(|| {
            shape(format!(
                "a copy from byte {} of a plane of {bytes}",
                r.host_off
            ))
        })?;
        // SAFETY: `host_off` lies in the plane, whose rest `dtoh_2d` checks the copy against; the
        // memory's contract is this fn's caller's.
        unsafe {
            let host = at(r.plane).add(r.host_off);
            match r.card {
                CardPlane::U16(b) => dtoh_2d(stream, b, r.card_off, host, left, r.shape)?,
                CardPlane::U32(b) => dtoh_2d(stream, b, r.card_off, host, left, r.shape)?,
            }
        }
    }
    Ok(reads.len() as u64)
}

/// The planes a sheet filled, or whose copy still runs, taken one by one by the places it gave out.
pub struct Planes {
    /// The sheet's planes, in the order of its places.
    slots: Vec<Slot>,
    held: Held,
}

/// The memory of a sheet's planes.
enum Held {
    Owned(Vec<Option<Pages>>),
    /// One extent, each plane at its slot's byte.
    Staged(Arc<Staged>),
}

impl Planes {
    /// The plane at `place`. Refused by name where the sheet gave out no such place (past its planes, or
    /// of values another in number or kind than the plane's there), and for a plane of pageable memory
    /// taken before.
    pub fn get<T: PlaneValue>(&mut self, place: Place<T>) -> Result<HostPlane<T>, GpuError> {
        let Place { index, len, .. } = place;
        let slot = self.slots.get(index);
        let slot = slot
            .filter(|s| s.len == len && s.bytes == len * size_of::<T>())
            .ok_or_else(|| {
                let z = size_of::<T>();
                shape(format!("no plane {index} of {len} values of {z} bytes"))
            })?;
        let mem = match &mut self.held {
            Held::Owned(pages) => {
                let pages = pages.get_mut(index).and_then(Option::take);
                let taken = || shape(format!("plane {index} is taken already"));
                Mem::Owned(pages.and_then(T::own).ok_or_else(taken)?)
            }
            Held::Staged(mem) => Mem::Staged {
                mem: Arc::clone(mem),
                at: slot.at,
                len,
            },
        };
        Ok(HostPlane { mem })
    }
}

enum Mem<T> {
    Owned(Vec<T>),
    Staged {
        mem: Arc<Staged>,
        /// Bytes from the extent's start.
        at: usize,
        len: usize,
    },
}

/// One plane of a saved state on the host.
pub struct HostPlane<T> {
    mem: Mem<T>,
}

impl<T: PlaneValue> HostPlane<T> {
    /// `values` as a plane.
    #[must_use]
    pub fn owned(values: Vec<T>) -> HostPlane<T> {
        HostPlane {
            mem: Mem::Owned(values),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match &self.mem {
            Mem::Owned(v) => v.len(),
            Mem::Staged { len, .. } => *len,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values, the copy that fills them waited for where one still runs.
    pub fn values(&self) -> Result<&[T], GpuError> {
        match &self.mem {
            Mem::Owned(v) => Ok(v),
            Mem::Staged { mem, at, len } => mem.values(*at, *len),
        }
    }

    /// The plane's pageable memory for another's ([`Sheet::take`]); `None` of a staged one.
    #[must_use]
    pub fn into_pages(self) -> Option<Pages> {
        match self.mem {
            Mem::Owned(v) => Some(T::pages(v)),
            Mem::Staged { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceBufferRaw;
    use crate::checkpoint::hold::Hold;

    const ROOM: u64 = 2 << 20;

    /// A plane is taken once, and only by a place that is its own in number and
    /// kind: a place of another sheet whose plane there is longer, shorter or of
    /// other values is refused, and the plane stays to be taken.
    #[test]
    fn a_place_of_another_sheet_takes_no_plane() {
        let mut sheet = Sheet::default();
        let place = sheet.plane::<u16>(4).expect("a plane");
        let pages = vec![Some(Pages::U16(vec![7; 4]))];
        let mut planes = sheet.hand_out(Held::Owned(pages));
        let mut other = Sheet::default();
        let longer = other.plane::<u16>(8).expect("a plane");
        let second = other.plane::<u16>(4).expect("a plane");
        let mut wide = Sheet::default();
        let words = wide.plane::<u32>(4).expect("a plane");
        let halves = wide.plane::<u32>(2).expect("a plane");
        assert!(planes.get(longer).is_err(), "8 values of a plane of 4");
        assert!(planes.get(second).is_err(), "a second plane of one");
        assert!(planes.get(words).is_err(), "4 words of a plane of 4 halves");
        assert!(
            planes.get(Place { index: 0, ..halves }).is_err(),
            "2 words of a plane of as many bytes"
        );
        let plane = planes.get(place).expect("its own place");
        assert_eq!(plane.values().expect("owned values"), [7; 4]);
        assert!(planes.get(place).is_err(), "a plane taken twice");
    }

    /// The planes [`Sheet::keep`] makes on a lane are those the stream held at
    /// the call, whatever it is given next: with the lane shut, the plane is
    /// zeroed on the stream right after the call, and the copy still reads what
    /// stood before. Mutant: the stream not held back until the copy has read
    /// (`keep` without its `stream.wait`): the plane comes back as zeros.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_kept_plane_is_read_before_the_streams_next_write() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let stood: Vec<u16> = (1..=4096).collect();
        let mut buf = DeviceBuffer::from_host(&stream, &stood).expect("a plane");
        let lane = SaveLane::new(&ctx, ROOM).expect("a lane");
        stream.synchronize().expect("the plane is in");
        let hold = Hold::on(lane.stream()).expect("a held lane");
        let (place, mut planes) = {
            let mut sheet = Sheet::default();
            let place = sheet.whole(&buf).expect("a place");
            let planes = sheet.keep(Some(&lane), &stream, Vec::new());
            (place, planes.expect("a copy behind the hold"))
        };
        assert!(
            matches!(planes.held, Held::Staged(_)),
            "the lane had room: the plane is on it"
        );
        buf.zero_raw(&stream).expect("the next write");
        // Time for a write nothing holds back to reach the card.
        std::thread::sleep(std::time::Duration::from_millis(50));
        hold.open();
        let plane = planes.get(place).expect("the plane");
        assert_eq!(plane.values().expect("a landed copy"), stood);
        stream.synchronize().expect("the next write ran");
        assert_eq!(
            buf.to_host_vec(&stream).expect("the plane now"),
            vec![0; stood.len()]
        );
    }
}
