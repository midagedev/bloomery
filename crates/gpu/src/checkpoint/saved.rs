//! A recurrent model's sequence state on the host ([`SeqState`]): what a
//! server's prompt cache holds for a session it switches away from, and puts
//! back when the session returns.
//!
//! A state of `n` positions holds three parts, each copied once between the
//! card and the host:
//! - the positional stores' rows of positions `0..n` (the K and V planes,
//!   the keys a selector scores, every f16 store indexed by position), as the
//!   body lists them ([`Spans`]): rows past `n` are never read before a later
//!   position writes them, so they are not carried;
//! - the recurrent stores (the body's checkpoint list,
//!   [`Checkpoints::lens`]) at `n`, read from the card;
//! - the recurrent stores at each point it carries, read from the
//!   checkpoints' host slots ([`Checkpoints::read_point`]): a later request
//!   that shares only a shorter prefix (a resend with the reasoning taken
//!   out of the last turn) cuts to one of them.
//!
//! Each position the state carries has a host value of the body's own `T`
//! beside it (a history the card does not hold), handed back with it.
//!
//! A positional store moves as one 2-D copy ([`crate::tensor::dtoh_2d`]): its
//! planes are the rows of the copy, the card's `stride` apart and the host's
//! `len` apart, so a store of four planes is one call, not four, and a state
//! takes one stream synchronize, not one a plane.
//!
//! A resume ([`SeqState::load`]) puts every part back: the positional rows
//! and the recurrent stores at `n` on the card, each carried point into the
//! checkpoints ([`Checkpoints::adopt`]), which then hold those points and no
//! other. [`SeqState::load_prefix`] puts back only the first `k` positions the
//! state can be cut to (its [`SeqState::keep_point`]): the rows of those
//! positions, the recurrent stores at `k` and the points up to it, moving
//! exactly what a load and a cut to `k` would leave and none of the rows past
//! it. Both are refused by name, nothing copied, for a state of another
//! model, card or context ([`Identity`]), of another store layout, or onto
//! checkpoints that hold a point.
//!
//! A save the request path does not wait for ([`SeqState::save_async`]) copies
//! on a stream of its own ([`SaveLane`]) into pinned staging ([`Staging`])
//! after everything the engine stream ran so far, and returns a [`Pending`];
//! the state is read only once the copy has landed ([`Pending::land`]). The
//! rows the copy reads are not cut, reset or replaced before then. Such a save
//! may read first what its own sequence rewrites as it goes on ([`Front`]): the
//! recurrent stores, the points' slots and the last rows; once that part has
//! landed ([`Pending::front`]) the sequence goes on under the rest.
//!
//! The host memory of a state taken by [`SeqState::save`] is pageable, every
//! page written by the host before the copies ([`crate::tensor::host_filled_beside`]):
//! each copy runs on the engine stream, one synchronize at the end.
//!
//! A body whose every store is a plane of positions has no recurrent store and
//! no point: its state is the positional rows alone ([`SeqState::save_rows`],
//! [`SeqState::save_rows_async`]), made of stores that grow by a rule
//! ([`Spans::by_position`], [`Spans::by_pool`]), and any prefix of it is a valid
//! cut: [`SeqState::keep_point`] is every position up to the state's, and
//! [`SeqState::load_rows`] moves the rows of the first `k` positions.
//!
//! A landed state goes to bytes and back ([`SeqState::put`],
//! [`SeqState::take`], the byte form of [`super::bytes`]), each position's host
//! value by its own [`HostBytes`]; a state read back is the one written, and
//! puts back as it would have. A save to a stream that holds no state on the
//! host ([`SeqState::put_save`], [`SeqState::put_save_rows`]) writes the same
//! bytes straight from the card and the checkpoints' host slots, a bounded
//! chunk of a plane at a time ([`Put::from_card`]), and a state of rows alone
//! reads back the same way ([`SeqState::take_rows_head`], [`RowsHead::take_rows`]):
//! its rows go to the card as they are read, a bounded chunk at a time
//! ([`Take::to_card`]). In order:
//!
//! | part | fields |
//! |---|---|
//! | identity | the architecture, the first shard's path and the card (names); the context (count) |
//! | positions | the positions (u32), the cut rule (u8: 0 at points, 1 anywhere) |
//! | runs | a count; per run its planes, stride and length (counts) and its growth (u8: 0 whole, 1 per position then its values, 2 per pool then its spacing and values) |
//! | stores | the recurrent stores' lengths (a count, then each) |
//! | values | the current position's host value; the points (a count, then each position, u32, and its host value) |
//! | arrays | the rows (a count, then the u16s); the recurrent stores (a count, then the f32s) |
//!
//! A state of another identity is refused by name before any array is read.

pub mod window;

use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer, sys};
use gguf::Split;
use runtime::savemap::{Per, Run, Strip, plan_prefix, plan_whole, split_at};

use super::Checkpoints;
use super::bytes::{Fail, Put, Take, refused};
use super::staging::{NoRoom, Staged, Staging};
use crate::tensor::{Pitched, dtoh_2d, host_filled_beside, htod_2d};
use crate::{Gpu, GpuError};

const WHAT: &str = "sequence state";

/// What a state belongs to: a resume onto anything else is refused by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The architecture's name.
    pub arch: &'static str,
    /// The model file's first shard.
    pub file: PathBuf,
    /// The card the stores live on.
    pub card: String,
    /// The positions every store was sized for.
    pub ctx: usize,
}

impl Identity {
    /// The identity of a load of `arch` from `file` on `gpu`, its stores sized
    /// for `ctx` positions. Refused by name for a file with no shard.
    pub fn of_load(
        arch: &'static str,
        file: &Split,
        gpu: &Gpu,
        ctx: usize,
    ) -> Result<Identity, GpuError> {
        Ok(Identity {
            arch,
            file: file
                .shard_path(0)
                .ok_or(GpuError::state(WHAT, "the file's first shard"))?
                .to_path_buf(),
            card: gpu.device_name()?,
            ctx,
        })
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} on {} at {} positions",
            self.arch,
            self.file.display(),
            self.card,
            self.ctx
        )
    }
}

/// The rows of one positional store a state carries, under one borrow of
/// it: `planes` runs of `len` values, the first at value 0 and each `stride`
/// values past the one before. A store of u32 words (a q8_0 cache's codes
/// plane) is counted in its 16-bit halves, so every run of every store is in
/// one unit, the host rows' u16.
pub struct Spans<'a> {
    buf: Plane<'a>,
    run: Run,
}

/// A positional store's device buffer, of 16-bit values or of u32 words.
pub enum Plane<'a> {
    U16(&'a mut DeviceBuffer<u16>),
    U32(&'a mut DeviceBuffer<u32>),
}

impl<'a> From<&'a mut DeviceBuffer<u16>> for Plane<'a> {
    fn from(b: &'a mut DeviceBuffer<u16>) -> Plane<'a> {
        Plane::U16(b)
    }
}

impl<'a> From<&'a mut DeviceBuffer<u32>> for Plane<'a> {
    fn from(b: &'a mut DeviceBuffer<u32>) -> Plane<'a> {
        Plane::U32(b)
    }
}

impl Plane<'_> {
    /// The 16-bit halves one of the buffer's values holds.
    fn halves(&self) -> usize {
        match self {
            Plane::U16(_) => 1,
            Plane::U32(_) => 2,
        }
    }

    /// The buffer's length in 16-bit halves.
    fn len(&self) -> usize {
        match self {
            Plane::U16(b) => b.len(),
            Plane::U32(b) => 2 * b.len(),
        }
    }
}

impl<'a> Spans<'a> {
    /// The runs of `buf` (the type's doc), of no growth rule: only the whole
    /// runs are ever copied, so a state with such a store cannot be put back
    /// as a prefix ([`SeqState::load_prefix`]). Refused by name when one run
    /// would leave the buffer or overlap the next. `stride` and `len` count
    /// the buffer's own values.
    pub fn planes(
        buf: impl Into<Plane<'a>>,
        planes: usize,
        stride: usize,
        len: usize,
    ) -> Result<Spans<'a>, GpuError> {
        let buf = buf.into();
        let h = buf.halves();
        Spans::of(
            buf,
            Run {
                planes,
                stride: stride * h,
                len: len * h,
                per: Per::Whole,
            },
        )
    }

    /// The runs of `n` positions of a store that holds `values` values a
    /// position in each plane: a prefix of `k` positions is the first
    /// `k · values` of each plane. `stride` and `values` count the buffer's
    /// own values.
    pub fn by_position(
        buf: impl Into<Plane<'a>>,
        planes: usize,
        stride: usize,
        n: usize,
        values: usize,
    ) -> Result<Spans<'a>, GpuError> {
        let buf = buf.into();
        let h = buf.halves();
        let per = Per::Position { values: values * h };
        let len = per.len_at(n).map_err(|e| shape(e.to_string()))?;
        Spans::of(
            buf,
            Run {
                planes,
                stride: stride * h,
                len,
                per,
            },
        )
    }

    /// The runs of `n` positions of a store that holds `values` values a pool
    /// of `every` positions in each plane, the last pool partial: a prefix of
    /// `k` positions is the first `ceil(k / every) · values` of each plane.
    /// `stride` and `values` count the buffer's own values.
    pub fn by_pool(
        buf: impl Into<Plane<'a>>,
        planes: usize,
        stride: usize,
        n: usize,
        pool: (usize, usize),
    ) -> Result<Spans<'a>, GpuError> {
        let buf = buf.into();
        let h = buf.halves();
        let (every, values) = pool;
        let per = Per::Pool {
            every,
            values: values * h,
        };
        let len = per.len_at(n).map_err(|e| shape(e.to_string()))?;
        Spans::of(
            buf,
            Run {
                planes,
                stride: stride * h,
                len,
                per,
            },
        )
    }

    fn of(buf: Plane<'a>, run: Run) -> Result<Spans<'a>, GpuError> {
        let end = run
            .planes
            .checked_sub(1)
            .map_or(Some(0), |p| p.checked_mul(run.stride)?.checked_add(run.len));
        if end.is_none_or(|e| e > buf.len()) || (run.planes > 1 && run.stride < run.len) {
            return Err(shape(format!(
                "{} planes of {} values {} apart in a store of {}",
                run.planes,
                run.len,
                run.stride,
                buf.len()
            )));
        }
        Ok(Spans { buf, run })
    }
}

/// The stores a state is read from or put back into, lent for one call:
/// the positional rows the body lists, and the recurrent stores in the
/// checkpoints' order ([`Checkpoints::lens`]).
pub struct Lent<'s, 'p, 'r> {
    pub positional: &'s mut [Spans<'p>],
    pub recurrent: &'s mut [&'r mut DeviceBuffer<f32>],
}

impl Lent<'_, '_, '_> {
    /// The host array bytes a save with `points` inner checkpoints holds.
    /// Padding between the arrays is not charged to the cache.
    pub fn bytes(&self, points: usize) -> Result<u64, GpuError> {
        let rows = self.positional.iter().try_fold(0usize, |n, s| {
            n.checked_add(s.run.planes.checked_mul(s.run.len)?.checked_mul(2)?)
        });
        let recurrent = self
            .recurrent
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len()));
        rows.and_then(|rows| {
            recurrent?
                .checked_mul(points.checked_add(1)?)?
                .checked_mul(4)?
                .checked_add(rows)
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| shape("a snapshot's host bytes pass the address space".to_owned()))
    }

    fn lens(&self) -> Vec<usize> {
        self.recurrent.iter().map(|s| s.len()).collect()
    }

    fn runs(&self) -> Vec<Run> {
        self.positional.iter().map(|s| s.run).collect()
    }
}

/// The host values a resume hands back: the current position's, and each
/// carried point's with its position.
pub type Hosts<'s, T> = (&'s T, &'s [(u32, T)]);

/// What a resume put back ([`SeqState::load_prefix`]): where the model stands
/// now, the host values to stand there with, and what the copies moved.
pub struct Resumed<'s, T> {
    /// The positions the model holds: the state's, or the point a prefix
    /// was cut to.
    pub at: u32,
    /// The host value of the position `at`.
    pub current: &'s T,
    /// The points the checkpoints adopted, ascending, each at or below `at`
    /// (the one at `at` itself, when `at` is a point), with their host values.
    pub points: &'s [(u32, T)],
    /// The bytes the copies moved to the card, and the calls that moved them.
    pub bytes: u64,
    pub calls: u64,
}

/// The host arrays of a state: pageable, taken on the engine stream, or an
/// extent of pinned staging a copy stream filled.
enum Host {
    Owned { rows: Vec<u16>, recurrent: Vec<f32> },
    Staged(Staged),
}

impl Host {
    fn rows(&self) -> &[u16] {
        match self {
            Host::Owned { rows, .. } => rows,
            Host::Staged(s) => s.rows(),
        }
    }

    fn recurrent(&self) -> &[f32] {
        match self {
            Host::Owned { recurrent, .. } => recurrent,
            Host::Staged(s) => s.recurrent(),
        }
    }
}

/// What a server's prompt cache asks of a body's sequence state, whatever
/// else the body keeps beside it ([`SeqState`] is one, a body's own wrapper of
/// it another): what it holds and what a resume can be cut to.
pub trait SeqView: Send + Sync + 'static {
    /// The positions it holds.
    fn positions(&self) -> u32;
    /// The host bytes it holds.
    fn bytes(&self) -> usize;
    /// [`SeqState::keep_point`].
    fn keep_point(&self, n: u32) -> u32;
}

impl<T: Send + Sync + 'static> SeqView for SeqState<T> {
    fn positions(&self) -> u32 {
        self.positions
    }

    fn bytes(&self) -> usize {
        SeqState::bytes(self)
    }

    fn keep_point(&self, n: u32) -> u32 {
        SeqState::keep_point(self, n)
    }
}

/// A sequence state of `positions` positions on the host (the module doc),
/// with the body's host value `T` beside the current position and each
/// carried point.
pub struct SeqState<T> {
    who: Identity,
    positions: u32,
    /// The positional rows, in the order the body lists them.
    host: Host,
    /// The positional stores' runs, in the order the body lists them.
    runs: Vec<Run>,
    /// f32s of each recurrent store.
    lens: Vec<usize>,
    current: T,
    /// Ascending, each below `positions`.
    points: Vec<(u32, T)>,
    /// Where a prefix of the state can be cut to.
    cuts: Cuts,
    /// What the copy cost, set once the host arrays hold the whole state: at
    /// once for a state taken on the engine stream, by [`Pending::land`] for
    /// one a copy stream fills. A resume reads the arrays only after.
    landed: OnceLock<SaveCost>,
}

/// Where a state can be cut to ([`SeqState::keep_point`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cuts {
    /// At its own position and at the points it carries: a recurrent store
    /// holds one position only.
    AtPoints,
    /// At any position: every store is a plane of positions that grows by a
    /// rule, so the first `k` positions are the first `k` rows of each.
    Anywhere,
}

/// What a save carries beside the rows: the host value of the current
/// position, the points with theirs, the checkpoints those points are read
/// from (none for a state of positional rows alone) and the state's cut rule.
struct Carry<'c, T> {
    current: T,
    points: Vec<(u32, T)>,
    ckpt: Option<&'c Checkpoints>,
    cuts: Cuts,
}

/// The copy stream saves run on and the pinned staging their states are made
/// in. One per model: made at load, beside the engine stream.
pub struct SaveLane {
    stream: Arc<CudaStream>,
    /// The stream of a save's host-to-host copy, beside the card's copies.
    host: Arc<CudaStream>,
    staging: Staging,
    /// Whether a test shuts the next copy after its front ([`SaveLane::shut_rest`]).
    #[cfg(test)]
    rest: std::sync::Mutex<RestHold>,
}

/// A copy held shut between its front and the rest, as a test asked.
#[cfg(test)]
#[derive(Default)]
enum RestHold {
    #[default]
    Open,
    Asked,
    Shut(super::hold::Hold),
}

/// What a save copies from host memory to host memory ([`SaveLane::run`]).
type HostCopy<'a> = Box<dyn FnOnce(&CudaStream) -> Result<(), GpuError> + 'a>;

impl SaveLane {
    /// A lane on `ctx`'s device with `limit` pinned bytes of states, all
    /// pinned now ([`Staging::pinned`]). Load-time only: it pins, and makes
    /// streams, where `ctx` already has its first.
    pub fn new(ctx: &Arc<CudaContext>, limit: u64) -> Result<SaveLane, GpuError> {
        Ok(SaveLane {
            stream: ctx.new_stream()?,
            host: ctx.new_stream()?,
            staging: Staging::pinned(ctx, limit)?,
            #[cfg(test)]
            rest: std::sync::Mutex::default(),
        })
    }

    /// The next copy with a front stays shut once its front is in, until the hold
    /// [`SaveLane::rest_hold`] then gives is opened.
    #[cfg(test)]
    fn shut_rest(&self) {
        *self.rest.lock().expect("the rest's hold") = RestHold::Asked;
    }

    /// The hold of the copy [`SaveLane::shut_rest`] asked for, once it is enqueued.
    #[cfg(test)]
    fn rest_hold(&self) -> Option<super::hold::Hold> {
        match std::mem::take(&mut *self.rest.lock().expect("the rest's hold")) {
            RestHold::Shut(hold) => Some(hold),
            RestHold::Open | RestHold::Asked => None,
        }
    }

    /// The copies `front` and then `rest` enqueue on the lane's stream, after
    /// everything the streams `after` hold so far, between the events a holder
    /// of what they fill waits on; each returns the calls it made, of `bytes` in
    /// all. With `part`, the positions a call keeps to wait for the front alone
    /// and the bytes the front reads, the front is a part to wait for of its own
    /// ([`LaneCopy::front`]). `host` is the part that reads no card memory, the
    /// bytes it copies and what enqueues it: it runs beside the card's copies,
    /// which are then a part to wait for of their own ([`LaneCopy::rows`]), and
    /// the copy ends on its stream, so that the next copy off the card waits for
    /// no host copy of this one. A failed enqueue waits for both streams, so that nothing writes what the
    /// copies were given once it is returned.
    pub(crate) fn run(
        &self,
        after: &[&CudaStream],
        part: Option<(u32, u64)>,
        bytes: u64,
        front: impl FnOnce(&CudaStream) -> Result<u64, GpuError>,
        rest: impl FnOnce(&CudaStream) -> Result<u64, GpuError>,
        host: Option<(u64, HostCopy<'_>)>,
    ) -> Result<LaneCopy, GpuError> {
        let stream = &*self.stream;
        for s in after {
            let so_far = s.record_event(None)?;
            stream.wait(&so_far)?;
            if host.is_some() {
                self.host.wait(&so_far)?;
            }
        }
        let ctx = stream.context();
        let timed = Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
        let start = ctx.new_event_with_flags(timed)?;
        let part = match part {
            Some((keeps, bytes)) => Some(FrontEnd {
                keeps,
                bytes,
                end: Arc::new(ctx.new_event_with_flags(timed)?),
            }),
            None => None,
        };
        let beside = match &host {
            Some((copied, _)) => {
                let rows = FrontEnd {
                    keeps: 0,
                    bytes: bytes - copied,
                    end: Arc::new(ctx.new_event_with_flags(timed)?),
                };
                Some(rows)
            }
            None => None,
        };
        let end = ctx.new_event_with_flags(timed)?;
        start.record(stream)?;
        let sent = (|| {
            if let Some((_, copy)) = host {
                copy(&self.host)?;
            }
            let mut calls = front(stream)?;
            if let Some(part) = &part {
                part.end.record(stream)?;
                #[cfg(test)]
                self.hold_rest(stream)?;
            }
            calls += rest(stream)?;
            match &beside {
                Some(rows) => {
                    rows.end.record(stream)?;
                    self.host.wait(&rows.end)?;
                    end.record(&self.host)?;
                }
                None => end.record(stream)?,
            }
            Ok(calls)
        })();
        let calls = match sent {
            Ok(calls) => calls,
            Err(e) => {
                let card = stream.synchronize();
                self.host.synchronize()?;
                card?;
                return Err(e);
            }
        };
        Ok(LaneCopy {
            start,
            front: part,
            rows: beside,
            end: Arc::new(end),
            cost: SaveCost {
                calls,
                bytes,
                ..SaveCost::default()
            },
            landed: OnceLock::new(),
        })
    }

    /// Shuts `stream` here where a test asked for it ([`SaveLane::shut_rest`]).
    #[cfg(test)]
    fn hold_rest(&self, stream: &CudaStream) -> Result<(), GpuError> {
        let mut rest = self.rest.lock().expect("the rest's hold");
        if matches!(*rest, RestHold::Asked) {
            *rest = RestHold::Shut(super::hold::Hold::on(stream)?);
        }
        Ok(())
    }

    /// The stream of the card's copies, for a test to hold shut.
    #[cfg(test)]
    pub(crate) fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// The pinned staging the lane's states are made in.
    #[must_use]
    pub fn staging(&self) -> &Staging {
        &self.staging
    }
}

/// The two streams of a save the request path does not wait for: the lane's
/// copy stream, which waits for what `engine` ran so far, and the engine's; and
/// what the copy reads first.
#[derive(Clone, Copy)]
pub struct Streams<'a> {
    pub lane: &'a SaveLane,
    pub engine: &'a CudaStream,
    /// The part of the copy its sequence waits for alone as it goes on; `None`
    /// where every call of it waits for the whole copy.
    pub front: Option<Front>,
}

/// What a save's copy reads first ([`Streams::front`]): everything a sequence
/// that keeps its first `keeps` positions writes on the card as it goes on,
/// which is the recurrent stores and the positional rows from `rows` on. The
/// points' slots are the checkpoints' to keep ([`Checkpoints::enqueue_point`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Front {
    /// The positions a call keeps to run under the rest of the copy.
    pub keeps: u32,
    /// The first position whose rows such a call may write: `keeps`, or below
    /// it by the rows the body writes again.
    pub rows: u32,
}

/// A part of a copy on a lane to wait for on its own: its front ([`Front`]),
/// or all it reads of the card ([`LaneCopy::rows`]).
#[derive(Clone)]
pub struct FrontEnd {
    keeps: u32,
    bytes: u64,
    end: Arc<CudaEvent>,
}

impl FrontEnd {
    /// The positions a call keeps to run once the part has landed: 0 when any
    /// call may, one that resets or replaces the sequence too.
    #[must_use]
    pub fn keeps(&self) -> u32 {
        self.keeps
    }

    /// The host bytes the part fills: what such a call can wait for.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether the part has landed; never waits.
    pub fn ready(&self) -> Result<bool, GpuError> {
        Ok(self.end.query()?)
    }

    /// Waits for the part to land.
    pub fn wait(&self) -> Result<(), GpuError> {
        Ok(self.end.synchronize()?)
    }

    /// Holds what `stream` is given from here on back until the part has
    /// landed; the call itself waits for nothing.
    pub fn hold_back(&self, stream: &CudaStream) -> Result<(), GpuError> {
        Ok(stream.wait(&self.end)?)
    }
}

/// A copy on a lane ([`SaveLane::run`]): its parts' ends and, once it has
/// landed, its cost.
pub struct LaneCopy {
    start: CudaEvent,
    front: Option<FrontEnd>,
    rows: Option<FrontEnd>,
    end: Arc<CudaEvent>,
    /// What the copy costs but for its time, which is known once it landed.
    cost: SaveCost,
    landed: OnceLock<SaveCost>,
}

impl LaneCopy {
    /// Whether the copy has landed; never waits.
    pub fn ready(&self) -> Result<bool, GpuError> {
        Ok(self.landed.get().is_some() || self.end.query()?)
    }

    /// Waits for the copy to land; what it cost, the same answer on every
    /// call.
    pub fn land(&self) -> Result<SaveCost, GpuError> {
        if let Some(&cost) = self.landed.get() {
            return Ok(cost);
        }
        self.end.synchronize()?;
        let until = |end: &CudaEvent| self.start.elapsed_ms(end).map(f64::from);
        let read = self.rows.as_ref().map_or(&self.end, |rows| &rows.end);
        let front = self.front.as_ref().map(|front| until(&front.end));
        let cost = SaveCost {
            copy_ms: until(&self.end)?,
            slot_ms: until(read)?,
            front_ms: front.transpose()?,
            ..self.cost
        };
        Ok(*self.landed.get_or_init(|| cost))
    }

    /// Whether [`LaneCopy::land`] returned: what the copy fills may be read.
    #[must_use]
    pub fn landed(&self) -> bool {
        self.landed.get().is_some()
    }

    /// The copy's front, where it has one.
    #[must_use]
    pub fn front(&self) -> Option<&FrontEnd> {
        self.front.as_ref()
    }

    /// All the copy reads of the card, where it reads host memory too: once
    /// that has landed, any call may write the sequence's rows and stores.
    #[must_use]
    pub fn rows(&self) -> Option<&FrontEnd> {
        self.rows.as_ref()
    }

    /// The parts of the copy a call waits for alone.
    pub fn parts(&self) -> impl Iterator<Item = &FrontEnd> {
        self.front.iter().chain(&self.rows)
    }

    /// The event the copy ends with.
    #[must_use]
    pub fn end(&self) -> &Arc<CudaEvent> {
        &self.end
    }
}

/// What a save's copy cost ([`Pending::land`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SaveCost {
    /// The copy's time, from its first byte to its last: the device copies and
    /// the points' host copy beside them.
    pub copy_ms: f64,
    /// Of that, from its first byte to the last it reads of the card
    /// ([`LaneCopy::rows`]): `copy_ms` where it reads nothing else.
    pub slot_ms: f64,
    /// Of that, from its first byte to the last of its front
    /// ([`LaneCopy::front`]), where it has one.
    pub front_ms: Option<f64>,
    /// The copy calls it took: one a positional store, one a recurrent store.
    pub calls: u64,
    /// The ms the staging pool spent pinning memory during the save: 0, the
    /// pool pins at load ([`Staging::pinned`]) and a save only borrows.
    pub alloc_ms: f64,
    /// The bytes copied off the card.
    pub bytes: u64,
}

/// A state whose copy runs on the copy stream ([`SeqState::save_async`]): its
/// positions, bytes and points are known at once, its rows and stores are read
/// only after [`Pending::land`]. The state is shared ([`Pending::shared`]): a
/// holder reads it through `&self` once it has landed, and a resume of it
/// before then is refused by name.
pub struct Pending<T> {
    state: Arc<SeqState<T>>,
    copy: LaneCopy,
}

impl<T> Pending<T> {
    /// The positions it holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.state.positions
    }

    /// The host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.state.bytes()
    }

    /// The positions of the points it carries, ascending.
    #[must_use]
    pub fn points(&self) -> Vec<u32> {
        self.state.points()
    }

    /// [`SeqState::keep_point`].
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        self.state.keep_point(n)
    }

    /// Whether the copy has landed; never waits.
    pub fn ready(&self) -> Result<bool, GpuError> {
        self.copy.ready()
    }

    /// Waits for the copy to land and lets the state's bytes be read; what it
    /// cost. The same answer on every call, from any holder of the state.
    pub fn land(&self) -> Result<SaveCost, GpuError> {
        let cost = self.copy.land()?;
        Ok(*self.state.landed.get_or_init(|| cost))
    }

    /// The copy's front ([`Front`]), where the save asked for one.
    #[must_use]
    pub fn front(&self) -> Option<&FrontEnd> {
        self.copy.front()
    }

    /// [`LaneCopy::parts`].
    pub fn parts(&self) -> impl Iterator<Item = &FrontEnd> {
        self.copy.parts()
    }

    /// The state, whose copy may still run: a holder of it waits for the
    /// copy ([`Pending::land`]) before a resume reads it.
    #[must_use]
    pub fn shared(&self) -> Arc<SeqState<T>> {
        Arc::clone(&self.state)
    }

    /// The state once it has landed; `None` while the copy may still run.
    #[must_use]
    pub fn state(&self) -> Option<&SeqState<T>> {
        self.state.landed.get().is_some().then_some(&*self.state)
    }

    /// Waits for the copy and hands the state over with its cost.
    pub fn into_state(self) -> Result<(Arc<SeqState<T>>, SaveCost), GpuError> {
        let cost = self.land()?;
        Ok((self.state, cost))
    }
}

/// The copies that read `lent`'s stores into the host arrays, enqueued on
/// `stream`: [`read_strips`], then [`read_stores`]. Returns the calls enqueued.
///
/// # Safety
///
/// `rows .. rows + rows_len` and `rec .. rec + rec_len` must be writable
/// memory (pinned, or pageable under a synchronize of `stream`) that nothing
/// reads, writes or frees until the copies have completed.
unsafe fn read_into(
    stream: &CudaStream,
    lent: &Lent<'_, '_, '_>,
    strips: &[Strip],
    rows: (*mut u8, usize),
    rec: (*mut u8, usize),
) -> Result<u64, GpuError> {
    // SAFETY: this fn's own contract.
    unsafe { Ok(read_strips(stream, lent, strips, rows)? + read_stores(stream, lent, rec)?) }
}

/// One 2-D copy a strip of `strips` into the rows at `rows`, enqueued on
/// `stream`. Returns the calls enqueued.
///
/// # Safety
///
/// [`read_into`]'s, of the rows.
unsafe fn read_strips(
    stream: &CudaStream,
    lent: &Lent<'_, '_, '_>,
    strips: &[Strip],
    (rows, rows_len): (*mut u8, usize),
) -> Result<u64, GpuError> {
    let mut calls = 0;
    for s in strips {
        let (shape, dev, at) = pitched(s);
        // SAFETY: the host span `at ..` lies in the rows (checked by
        // `dtoh_2d` against the length given); the memory's contract is this
        // fn's caller's.
        unsafe {
            let (host, len) = (rows.add(at), rows_len - at);
            match &lent.positional[s.run].buf {
                Plane::U16(b) => dtoh_2d(stream, &**b, dev, host, len, shape)?,
                Plane::U32(b) => dtoh_2d(stream, &**b, dev, host, len, shape)?,
            }
        }
        calls += 1;
    }
    Ok(calls)
}

/// One copy a recurrent store into the recurrent array at `rec`, in the
/// stores' order, enqueued on `stream`. Returns the calls enqueued.
///
/// # Safety
///
/// [`read_into`]'s, of the recurrent array.
unsafe fn read_stores(
    stream: &CudaStream,
    lent: &Lent<'_, '_, '_>,
    (rec, rec_len): (*mut u8, usize),
) -> Result<u64, GpuError> {
    let mut calls = 0;
    let mut off = 0;
    for store in lent.recurrent.iter() {
        let bytes = store.len() * size_of::<f32>();
        let one = Pitched {
            width: bytes,
            rows: 1,
            dev_pitch: bytes,
            host_pitch: bytes,
        };
        // SAFETY: as above for the recurrent array.
        unsafe { dtoh_2d(stream, &**store, 0, rec.add(off), rec_len - off, one)? };
        off += bytes;
        calls += 1;
    }
    Ok(calls)
}

/// The copies that put `strips` of the rows at `rows`, and the recurrent
/// stores of `lent` from `rec` (`stores` bytes of each, in order), onto the
/// card, enqueued on `stream`. Returns the calls enqueued.
///
/// # Safety
///
/// `rows .. rows + rows_len` and `rec .. rec + rec_len` must be readable
/// memory that nothing writes or frees until the copies have completed (a
/// synchronize of `stream`).
unsafe fn put_from(
    stream: &CudaStream,
    lent: &mut Lent<'_, '_, '_>,
    strips: &[Strip],
    (rows, rows_len): (*const u8, usize),
    (rec, rec_len): (*const u8, usize),
) -> Result<u64, GpuError> {
    let mut calls = 0;
    for s in strips {
        let (shape, dev, at) = pitched(s);
        // SAFETY: the host span lies in the rows (checked by `htod_2d`); the
        // memory's contract is this fn's caller's.
        unsafe {
            let (host, len) = (rows.add(at), rows_len - at);
            match &mut lent.positional[s.run].buf {
                Plane::U16(b) => htod_2d(stream, &mut **b, dev, host, len, shape)?,
                Plane::U32(b) => htod_2d(stream, &mut **b, dev, host, len, shape)?,
            }
        }
        calls += 1;
    }
    let mut off = 0;
    for store in lent.recurrent.iter_mut() {
        let bytes = store.len() * size_of::<f32>();
        let one = Pitched {
            width: bytes,
            rows: 1,
            dev_pitch: bytes,
            host_pitch: bytes,
        };
        // SAFETY: as above for the recurrent array.
        unsafe { htod_2d(stream, &mut **store, 0, rec.add(off), rec_len - off, one)? };
        off += bytes;
        calls += 1;
    }
    Ok(calls)
}

/// A strip as the bytes of its 2-D copy, and the byte its card side and its host
/// side start at.
fn pitched(s: &Strip) -> (Pitched, usize, usize) {
    let z = size_of::<u16>();
    (
        Pitched {
            width: s.width * z,
            rows: s.rows,
            dev_pitch: s.dev_pitch * z,
            host_pitch: s.host_pitch * z,
        },
        s.dev_off * z,
        s.host_off * z,
    )
}

/// `out.len()` 16-bit halves of the positional store `spans` from half `at`,
/// device to host, blocking.
fn read_halves(
    stream: &CudaStream,
    spans: &Spans<'_>,
    at: usize,
    out: &mut [u16],
) -> Result<(), GpuError> {
    let bytes = size_of_val(out);
    let one = Pitched {
        width: bytes,
        rows: 1,
        dev_pitch: bytes,
        host_pitch: bytes,
    };
    let (host, off) = (out.as_mut_ptr().cast::<u8>(), at * size_of::<u16>());
    // SAFETY: `out` is writable memory that nothing reads until the
    // synchronize below, which runs whether or not the copy was enqueued.
    let sent = unsafe {
        match &spans.buf {
            Plane::U16(b) => dtoh_2d(stream, &**b, off, host, bytes, one),
            Plane::U32(b) => dtoh_2d(stream, &**b, off, host, bytes, one),
        }
    };
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

/// `out.len()` f32s of the recurrent store `store` from word `at`, device to
/// host, blocking.
fn read_words(
    stream: &CudaStream,
    store: &DeviceBuffer<f32>,
    at: usize,
    out: &mut [f32],
) -> Result<(), GpuError> {
    let bytes = size_of_val(out);
    let one = Pitched {
        width: bytes,
        rows: 1,
        dev_pitch: bytes,
        host_pitch: bytes,
    };
    let host = out.as_mut_ptr().cast::<u8>();
    // SAFETY: as `read_halves`.
    let sent = unsafe { dtoh_2d(stream, store, at * size_of::<f32>(), host, bytes, one) };
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

/// `chunk` written to the positional store `spans` from half `at`, host to
/// device, blocking.
fn write_halves(
    stream: &CudaStream,
    spans: &mut Spans<'_>,
    at: usize,
    chunk: &[u16],
) -> Result<(), GpuError> {
    let bytes = size_of_val(chunk);
    let one = Pitched {
        width: bytes,
        rows: 1,
        dev_pitch: bytes,
        host_pitch: bytes,
    };
    let (host, off) = (chunk.as_ptr().cast::<u8>(), at * size_of::<u16>());
    // SAFETY: `chunk` is readable memory that nothing writes until the
    // synchronize below, which runs whether or not the copy was enqueued.
    let sent = unsafe {
        match &mut spans.buf {
            Plane::U16(b) => htod_2d(stream, &mut **b, off, host, bytes, one),
            Plane::U32(b) => htod_2d(stream, &mut **b, off, host, bytes, one),
        }
    };
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

/// `chunk` written to the recurrent store `store` from word `at`, host to
/// device, blocking.
fn write_words(
    stream: &CudaStream,
    store: &mut DeviceBuffer<f32>,
    at: usize,
    chunk: &[f32],
) -> Result<(), GpuError> {
    let bytes = size_of_val(chunk);
    let one = Pitched {
        width: bytes,
        rows: 1,
        dev_pitch: bytes,
        host_pitch: bytes,
    };
    let (host, off) = (chunk.as_ptr().cast::<u8>(), at * size_of::<f32>());
    // SAFETY: as `write_halves`.
    let sent = unsafe { htod_2d(stream, store, off, host, bytes, one) };
    let synced = stream.synchronize();
    sent?;
    synced?;
    Ok(())
}

impl<T> SeqState<T> {
    /// The state of `who`'s model standing at `positions`: `lent`'s
    /// positional rows, its recurrent stores (the checkpoints' list, which
    /// hold `positions`), and the stores of each of `points` from `ckpt`,
    /// each position with its host value. Every copy is ordered after what
    /// the stream ran before. Refused by name when the points are not
    /// ascending from above 0 and below `positions`, `ckpt` holds no such
    /// point, or the stores are not the checkpoints'.
    pub fn save(
        stream: &CudaStream,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        current: T,
        points: Vec<(u32, T)>,
        ckpt: &Checkpoints,
    ) -> Result<SeqState<T>, GpuError> {
        ckpt.plain("a save")?;
        let carry = Carry {
            current,
            points,
            ckpt: Some(ckpt),
            cuts: Cuts::AtPoints,
        };
        Self::save_in(stream, who, positions, lent, carry)
    }

    fn save_in(
        stream: &CudaStream,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        carry: Carry<'_, T>,
    ) -> Result<SeqState<T>, GpuError> {
        let Carry {
            current,
            points,
            ckpt,
            cuts,
        } = carry;
        let lens = Self::checked(lent, positions, &points, ckpt, cuts)?;
        let runs = lent.runs();
        let strips = plan_whole(&runs).map_err(|e| shape(e.to_string()))?;
        let one: usize = lens.iter().sum();
        let mut rows = host_filled_beside::<u16>(stream, runs.iter().map(Run::values).sum())?;
        let mut recurrent = host_filled_beside::<f32>(stream, one * (1 + points.len()))?;
        let (rows_at, rows_len) = (rows.as_mut_ptr().cast::<u8>(), rows.len() * 2);
        let rec_at = recurrent.as_mut_ptr().cast::<u8>();
        // SAFETY: both vectors are neither read nor freed before the
        // synchronize below, which every path takes, whether or not every
        // copy was enqueued; `rec_len` is the current stores' bytes, the
        // first `one` values of the array.
        let sent = unsafe {
            read_into(
                stream,
                lent,
                &strips,
                (rows_at, rows_len),
                (rec_at, one * 4),
            )
        };
        let synced = stream.synchronize();
        sent?;
        synced?;
        if let Some(ckpt) = ckpt {
            for (i, &(at, _)) in points.iter().enumerate() {
                let from = one * (1 + i);
                ckpt.stores_at(at, &mut recurrent[from..from + one])?;
            }
        }
        Ok(SeqState {
            who,
            positions,
            host: Host::Owned { rows, recurrent },
            runs,
            lens,
            current,
            points,
            cuts,
            landed: OnceLock::from(SaveCost::default()),
        })
    }

    /// [`SeqState::save`] whose copies run on `lane`'s stream into pinned
    /// staging, after everything `engine` ran so far, and whose call returns
    /// once they are enqueued: the state is a [`Pending`]. What the call
    /// itself does is one copy call a store and one host copy a point (`ckpt`'s
    /// slots into the staging, run beside the device copies:
    /// [`Checkpoints::enqueue_point`]), nothing waited for. The rows it reads
    /// are not cut, reset or replaced until the device copies have landed
    /// ([`LaneCopy::rows`], the whole copy where it carries no point), nor
    /// written by a call that keeps the positions of a [`Streams::front`]
    /// until that has. A take, an open take or an adopt of `ckpt` that writes a
    /// slot the copy reads waits for that point's copy.
    /// [`NoRoom`], nothing enqueued, when the staging holds no free extent
    /// for the state ([`Staging::lend`]): the caller makes room or saves with
    /// [`SeqState::save`].
    pub fn save_async(
        streams: Streams<'_>,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        current: T,
        points: Vec<(u32, T)>,
        ckpt: &Checkpoints,
    ) -> Result<Result<Pending<T>, NoRoom>, GpuError> {
        ckpt.plain("a save")?;
        let carry = Carry {
            current,
            points,
            ckpt: Some(ckpt),
            cuts: Cuts::AtPoints,
        };
        Self::save_async_in(streams, who, positions, lent, carry)
    }

    fn save_async_in(
        streams: Streams<'_>,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        carry: Carry<'_, T>,
    ) -> Result<Result<Pending<T>, NoRoom>, GpuError> {
        let Carry {
            current,
            points,
            ckpt,
            cuts,
        } = carry;
        let lens = Self::checked(lent, positions, &points, ckpt, cuts)?;
        let runs = lent.runs();
        let strips = plan_whole(&runs).map_err(|e| shape(e.to_string()))?;
        let one: usize = lens.iter().sum();
        let rows_n: usize = runs.iter().map(Run::values).sum();
        let Streams {
            lane,
            engine,
            front,
        } = streams;
        if front.is_some_and(|f| f.keeps > positions || f.rows > f.keeps) {
            return Err(shape(format!(
                "a save of {positions} positions whose copy reads {front:?} first"
            )));
        }
        let pinned = lane.staging.stats().grown_ms;
        let mut staged = match lane.staging.lend(rows_n, one * (1 + points.len()))? {
            Ok(staged) => staged,
            Err(short) => return Ok(Err(short)),
        };
        // What the lend pinned: 0, the pool pins at load.
        let alloc_ms = lane.staging.stats().grown_ms - pinned;
        let (first, rest) = match front {
            Some(f) => split_at(&runs, &strips, f.rows as usize),
            None => (strips, Vec::new()),
        };
        let rows_at = (staged.rows_ptr(), staged.rows_bytes());
        let rec_at = staged.recurrent_ptr();
        let bytes = (staged.rows_bytes() + staged.recurrent_bytes()) as u64;
        let first_rows: usize = first.iter().map(Strip::values).sum();
        let first_bytes = (first_rows * size_of::<u16>() + one * size_of::<f32>()) as u64;
        // What every copy below writes is the staging's extent, lent to this
        // state alone; it is neither read nor returned before the copy lands —
        // the end event is held with it below, and a failure in `run` waits for
        // the lane's streams first.
        let ats: Vec<u32> = points.iter().map(|&(at, _)| at).collect();
        let carried = ckpt.filter(|_| !ats.is_empty());
        let host = carried.map(|ckpt| {
            let copied = (one * ats.len() * size_of::<f32>()) as u64;
            // The last point first: its slot is the first the checkpoints give
            // away once the sequence is cleared.
            let copy: HostCopy<'_> = Box::new(|stream| {
                for (i, &at) in ats.iter().enumerate().rev() {
                    // SAFETY: the extent's reasons above; a point's region is
                    // its own, past the stores' and the other points'.
                    unsafe {
                        let to = rec_at.add(one * (1 + i) * 4).cast::<f32>();
                        ckpt.enqueue_point(stream, at, to, one)
                    }?;
                }
                Ok(())
            });
            (copied, copy)
        });
        let mut copy = lane.run(
            &[engine],
            front.map(|f| (f.keeps, first_bytes)),
            bytes,
            // SAFETY: the extent's reasons above.
            |stream| unsafe { read_into(stream, lent, &first, rows_at, (rec_at, one * 4)) },
            // SAFETY: the extent's reasons above.
            |stream| unsafe { read_strips(stream, lent, &rest, rows_at) },
            host,
        )?;
        copy.cost.alloc_ms = alloc_ms;
        staged.hold(Arc::clone(copy.end()));
        Ok(Ok(Pending {
            state: Arc::new(SeqState {
                who,
                positions,
                host: Host::Staged(staged),
                runs,
                lens,
                current,
                points,
                cuts,
                landed: OnceLock::new(),
            }),
            copy,
        }))
    }

    /// The recurrent stores' lengths, after the checks both saves share:
    /// refused by name when the stores are not the checkpoints', or the points
    /// do not ascend from above 0 and below `positions`; for a state of rows
    /// alone (no checkpoints), when a recurrent store or a point is lent, or
    /// a positional store has no growth rule.
    fn checked(
        lent: &Lent<'_, '_, '_>,
        positions: u32,
        points: &[(u32, T)],
        ckpt: Option<&Checkpoints>,
        cuts: Cuts,
    ) -> Result<Vec<usize>, GpuError> {
        lent.bytes(points.len())?;
        let lens = lent.lens();
        match ckpt {
            Some(ckpt) if lens != ckpt.lens() => {
                return Err(shape(format!(
                    "recurrent stores of {lens:?} f32s; the checkpoints copy {:?}",
                    ckpt.lens()
                )));
            }
            None if !lens.is_empty() || !points.is_empty() => {
                return Err(shape(format!(
                    "recurrent stores of {lens:?} f32s and {} points lent to a state of positional \
                     rows alone",
                    points.len()
                )));
            }
            _ => {}
        }
        if cuts == Cuts::Anywhere && lent.runs().iter().any(|r| matches!(r.per, Per::Whole)) {
            return Err(shape(
                "a positional store of no growth rule in a state that can be cut anywhere"
                    .to_owned(),
            ));
        }
        check_points(positions, points.iter().map(|&(p, _)| p))?;
        Ok(lens)
    }

    /// The state put back on `who`'s model: `lent`'s positional rows and
    /// recurrent stores from the host, each carried point adopted by `ckpt`;
    /// the host values of the current position and of each point returned.
    /// Refused by name, nothing copied, when `who` is another model's, the
    /// runs or the stores are another layout, or `ckpt` holds a point.
    pub fn load(
        &self,
        stream: &CudaStream,
        who: &Identity,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
    ) -> Result<Hosts<'_, T>, GpuError> {
        ckpt.plain("a state put back")?;
        let r = self.resume(stream, who, lent, Some(ckpt), None)?;
        Ok((r.current, r.points))
    }

    /// The prefix of the state a model can be cut to at most `n` put back on
    /// `who`'s model: `k` = [`SeqState::keep_point`] of `n` positions of every
    /// positional store's rows (no row of a position past `k` moves), the
    /// recurrent stores as they stood at `k`, each carried point up to `k`
    /// adopted by `ckpt`. A model that stands at `k` after it is what a load
    /// and a cut to `k` leave, for the stores and the checkpoints alike.
    /// Refused by name, nothing copied, as [`SeqState::load`] refuses, and for
    /// a prefix of no positions (the model is reset instead) and for a state
    /// with a positional store of no growth rule ([`Spans::planes`]) put back
    /// short of whole.
    pub fn load_prefix(
        &self,
        stream: &CudaStream,
        who: &Identity,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
        n: u32,
    ) -> Result<Resumed<'_, T>, GpuError> {
        ckpt.plain("a state put back")?;
        self.resume(stream, who, lent, Some(ckpt), Some(n))
    }

    fn resume(
        &self,
        stream: &CudaStream,
        who: &Identity,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: Option<&mut Checkpoints>,
        prefix: Option<u32>,
    ) -> Result<Resumed<'_, T>, GpuError> {
        if *who != self.who {
            return Err(shape(format!("a state of {} put back on {who}", self.who)));
        }
        if self.landed.get().is_none() {
            return Err(shape(
                "a state whose copy is still running put back: wait for the save to land first",
            ));
        }
        let runs = lent.runs();
        if runs != self.runs {
            return Err(shape(format!(
                "a state of positional runs {:?} put back into {runs:?}",
                self.runs
            )));
        }
        let lens = lent.lens();
        let copied = ckpt.as_deref().map_or(&[][..], Checkpoints::lens);
        if lens != self.lens || lens != copied {
            return Err(shape(format!(
                "a state of recurrent stores of {:?} f32s put back into {lens:?} (the \
                 checkpoints copy {copied:?})",
                self.lens
            )));
        }
        if let Some(ckpt) = ckpt.as_deref()
            && (!ckpt.positions().is_empty() || ckpt.pending())
        {
            return Err(shape(format!(
                "a state put back beside checkpoints at {:?}: resume onto an empty model",
                ckpt.positions()
            )));
        }
        let at = prefix.map_or(self.positions, |n| self.keep_point(n));
        if at == 0 {
            return Err(shape(format!(
                "a prefix of 0 positions (asked {prefix:?}): reset the model instead"
            )));
        }
        let whole = at == self.positions;
        let strips = if whole {
            plan_whole(&self.runs)
        } else {
            plan_prefix(&self.runs, at as usize)
        }
        .map_err(|e| shape(e.to_string()))?;
        // The recurrent stores as they stood at `at`: the state's own, or the
        // point's. A state of rows alone has none, and its one host value
        // stands for every cut.
        let one: usize = self.lens.iter().sum();
        let (from, current) = if whole || self.cuts == Cuts::Anywhere {
            (0, &self.current)
        } else {
            let i = self
                .points
                .iter()
                .position(|&(p, _)| p == at)
                .expect("keep_point names the state's position or a point");
            (one * (1 + i), &self.points[i].1)
        };
        let rows = self.host.rows();
        let recurrent = &self.host.recurrent()[from..from + one];
        // SAFETY: the host arrays are the state's own, which no copy writes
        // (a state is read only once its save has landed) and which outlive
        // the call; the synchronize below ends every copy first, on every
        // path.
        let sent = unsafe {
            put_from(
                stream,
                lent,
                &strips,
                (rows.as_ptr().cast(), rows.len() * 2),
                (recurrent.as_ptr().cast(), one * 4),
            )
        };
        let synced = stream.synchronize();
        let calls = sent?;
        synced?;
        let bytes = strips.iter().map(Strip::values).sum::<usize>() * size_of::<u16>()
            + one * size_of::<f32>();
        let adopted = self.points.partition_point(|&(p, _)| p <= at);
        if let Some(ckpt) = ckpt {
            for (i, &(p, _)) in self.points[..adopted].iter().enumerate() {
                let from = one * (1 + i);
                ckpt.adopt_stores(p, &self.host.recurrent()[from..from + one])?;
            }
        }
        Ok(Resumed {
            at,
            current,
            points: &self.points[..adopted],
            bytes: bytes as u64,
            calls,
        })
    }

    /// The positions it holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.positions
    }

    /// The host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        size_of_val(self.host.rows()) + size_of_val(self.host.recurrent())
    }

    /// The positions of the points it carries, ascending.
    #[must_use]
    pub fn points(&self) -> Vec<u32> {
        self.points.iter().map(|&(p, _)| p).collect()
    }

    /// The host values it carries: the current position's, then each
    /// point's in order.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        std::iter::once(&self.current).chain(self.points.iter().map(|(_, v)| v))
    }

    /// The longest prefix of at most `n` positions a model holds right after
    /// the state is put back: every position when `n` reaches them, else the
    /// nearest carried point at or below `n`, else none; for a state of rows
    /// alone, `n` itself.
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        if n >= self.positions {
            return self.positions;
        }
        if self.cuts == Cuts::Anywhere {
            return n;
        }
        self.points
            .iter()
            .rev()
            .map(|&(p, _)| p)
            .find(|&p| p <= n)
            .unwrap_or(0)
    }
}

/// What a streamed save ([`SeqState::put_save`]) carries beside the rows,
/// borrowed: the host value of the current position, the points with theirs,
/// and the checkpoints those points' stores are read from.
pub struct Live<'a, T> {
    pub current: &'a T,
    pub points: &'a [(u32, T)],
    pub ckpt: &'a Checkpoints,
}

/// [`Carry`] for a save that moves nothing to the host first.
struct Carried<'a, T> {
    current: &'a T,
    points: &'a [(u32, T)],
    ckpt: Option<&'a Checkpoints>,
    cuts: Cuts,
}

/// The byte form's parts before its arrays: the identity, the positions and
/// the cut rule, the runs, the stores' lengths and the host values.
struct Head<'a, T> {
    who: &'a Identity,
    positions: u32,
    cuts: Cuts,
    runs: &'a [Run],
    lens: &'a [usize],
    current: &'a T,
    points: &'a [(u32, T)],
}

/// The byte form's parts before its arrays, read ([`SeqState::take`]).
struct Taken<T> {
    positions: u32,
    cuts: Cuts,
    runs: Vec<Run>,
    lens: Vec<usize>,
    current: T,
    points: Vec<(u32, T)>,
}

impl<T: HostBytes> Head<'_, T> {
    fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
        let who = self.who;
        w.name(who.arch.as_bytes())?;
        w.name(who.file.as_os_str().as_encoded_bytes())?;
        w.name(who.card.as_bytes())?;
        w.count(who.ctx)?;
        w.one(self.positions)?;
        w.one(u8::from(self.cuts == Cuts::Anywhere))?;
        w.count(self.runs.len())?;
        for r in self.runs {
            for v in [r.planes, r.stride, r.len] {
                w.count(v)?;
            }
            match r.per {
                Per::Whole => w.one(0u8)?,
                Per::Position { values } => {
                    w.one(1u8)?;
                    w.count(values)?;
                }
                Per::Pool { every, values } => {
                    w.one(2u8)?;
                    w.count(every)?;
                    w.count(values)?;
                }
            }
        }
        w.count(self.lens.len())?;
        for &l in self.lens {
            w.count(l)?;
        }
        self.current.put(w)?;
        w.count(self.points.len())?;
        for (p, v) in self.points {
            w.one(*p)?;
            v.put(w)?;
        }
        Ok(())
    }
}

/// A host value a state carries beside a position, in the byte form
/// ([`SeqState::put`]).
pub trait HostBytes: Sized {
    fn put(&self, w: &mut Put<'_>) -> Result<(), Fail>;
    fn take(r: &mut Take<'_>) -> Result<Self, Fail>;
}

/// A state with no host value beside its positions (a body whose every store is a plane of
/// positions): nothing to write and nothing to read.
impl HostBytes for () {
    fn put(&self, _w: &mut Put<'_>) -> Result<(), Fail> {
        Ok(())
    }

    fn take(_r: &mut Take<'_>) -> Result<(), Fail> {
        Ok(())
    }
}

impl<T: HostBytes> SeqState<T> {
    /// The state in the byte form (the module doc). Refused by name while
    /// its copy has not landed.
    pub fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
        if self.landed.get().is_none() {
            return Err(refused(
                "a state whose copy is still running written: wait for the save to land first",
            ));
        }
        Head {
            who: &self.who,
            positions: self.positions,
            cuts: self.cuts,
            runs: &self.runs,
            lens: &self.lens,
            current: &self.current,
            points: &self.points,
        }
        .put(w)?;
        w.array(self.host.rows())?;
        w.array(self.host.recurrent())
    }

    /// The byte form of the state `lent` holds now, which [`SeqState::save`]
    /// of the same arguments and [`SeqState::put`] would write, written to `w`
    /// straight from the card and from `live`'s checkpoints' host slots, one
    /// bounded chunk of a plane at a time: no array of the state is held on
    /// the host. Everything that can be refused is refused before the first
    /// byte ([`SeqState::save`]'s refusals, a point whose slot holds another
    /// position); a failure after it leaves the bytes written so far to the
    /// caller, who drops them, and the card as it was. `lead` writes what
    /// precedes the state in the byte form of a larger one (a tag): it runs
    /// after the last refusal, so a refused save has written none of it.
    pub fn put_save(
        w: &mut Put<'_>,
        stream: &CudaStream,
        who: &Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        live: Live<'_, T>,
        lead: impl FnOnce(&mut Put<'_>) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        let Live {
            current,
            points,
            ckpt,
        } = live;
        ckpt.plain("a save").map_err(Fail::Refused)?;
        let carry = Carried {
            current,
            points,
            ckpt: Some(ckpt),
            cuts: Cuts::AtPoints,
        };
        Self::put_live(w, stream, who, positions, lent, carry, lead)
    }

    fn put_live(
        w: &mut Put<'_>,
        stream: &CudaStream,
        who: &Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
        carry: Carried<'_, T>,
        lead: impl FnOnce(&mut Put<'_>) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        let Carried {
            current,
            points,
            ckpt,
            cuts,
        } = carry;
        let lens = Self::checked(lent, positions, points, ckpt, cuts).map_err(Fail::card)?;
        let runs = lent.runs();
        plan_whole(&runs).map_err(|e| Fail::Refused(shape(e.to_string())))?;
        if let Some(ckpt) = ckpt {
            for &(at, _) in points {
                ckpt.slices_at(at).map(drop).map_err(Fail::card)?;
            }
        }
        lead(w)?;
        Head {
            who,
            positions,
            cuts,
            runs: &runs,
            lens: &lens,
            current,
            points,
        }
        .put(w)?;
        w.count(runs.iter().map(Run::values).sum::<usize>())?;
        let mut row_stage = pinned_stage::<u16>(
            stream,
            runs.iter().map(|r| r.len).max().unwrap_or(0),
            w.card_chunk(),
        )?;
        for (run, spans) in runs.iter().zip(lent.positional.iter()) {
            for plane in 0..run.planes {
                let from = plane * run.stride;
                let stage = row_stage
                    .as_mut()
                    .map_or(&mut [][..], PinnedHostBuffer::as_mut_slice);
                w.from_card_with::<u16>(run.len, stage, |at, out| {
                    read_halves(stream, spans, from + at.start, out)
                })?;
            }
        }
        let one: usize = lens.iter().sum();
        w.count(one * (1 + points.len()))?;
        let mut rec_stage = pinned_stage::<f32>(
            stream,
            lent.recurrent.iter().map(|s| s.len()).max().unwrap_or(0),
            w.card_chunk(),
        )?;
        for store in lent.recurrent.iter() {
            let stage = rec_stage
                .as_mut()
                .map_or(&mut [][..], PinnedHostBuffer::as_mut_slice);
            w.from_card_with::<f32>(store.len(), stage, |at, out| {
                read_words(stream, store, at.start, out)
            })?;
        }
        if let Some(ckpt) = ckpt {
            for &(at, _) in points {
                for store in ckpt.slices_at(at).map_err(Fail::card)? {
                    w.vals(store)?;
                }
            }
        }
        Ok(())
    }

    /// The parts of the byte form before its arrays, read and checked: the
    /// refusals of [`SeqState::take`] that need no array.
    fn take_head(r: &mut Take<'_>, who: &Identity) -> Result<Taken<T>, Fail> {
        let (arch, file, card) = (
            r.name("the architecture")?,
            r.name("the model file")?,
            r.name("the card")?,
        );
        let ctx = r.count("the context")?;
        if arch != who.arch.as_bytes()
            || file != who.file.as_os_str().as_encoded_bytes()
            || card != who.card.as_bytes()
            || ctx != who.ctx
        {
            let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            return Err(refused(format!(
                "a state of {} {} on {} at {ctx} positions put back on {who}",
                text(&arch),
                text(&file),
                text(&card)
            )));
        }
        let positions: u32 = r.one("the positions")?;
        if positions as usize > ctx {
            return Err(refused(format!(
                "a state of {positions} positions past its context of {ctx}"
            )));
        }
        let cuts = match r.one::<u8>("the cut rule")? {
            0 => Cuts::AtPoints,
            1 => Cuts::Anywhere,
            c => return Err(refused(format!("a cut rule of code {c}"))),
        };
        let n_runs = r.count("the runs")?;
        let mut runs = Vec::new();
        for _ in 0..n_runs {
            let (planes, stride, len) = (r.count("a run")?, r.count("a run")?, r.count("a run")?);
            let per = match r.one::<u8>("a run's growth")? {
                0 => Per::Whole,
                1 => Per::Position {
                    values: r.count("a run's growth")?,
                },
                2 => Per::Pool {
                    every: r.count("a run's growth")?,
                    values: r.count("a run's growth")?,
                },
                g => return Err(refused(format!("a run's growth of code {g}"))),
            };
            runs.push(Run {
                planes,
                stride,
                len,
                per,
            });
        }
        let n_lens = r.count("the recurrent stores")?;
        let lens = (0..n_lens)
            .map(|_| r.count("the recurrent stores"))
            .collect::<Result<Vec<usize>, Fail>>()?;
        let current = T::take(r)?;
        let n_points = r.count("the points")?;
        let mut points = Vec::new();
        for _ in 0..n_points {
            let p: u32 = r.one("a point")?;
            points.push((p, T::take(r)?));
        }
        check_points(positions, points.iter().map(|&(p, _)| p)).map_err(Fail::Refused)?;
        Ok(Taken {
            positions,
            cuts,
            runs,
            lens,
            current,
            points,
        })
    }

    /// The state [`SeqState::put`] wrote, of `who`'s model: refused by name
    /// for another identity before any array is read, for a position past
    /// the context, points that do not ascend inside the positions, and
    /// arrays whose lengths are not the runs' and the stores'. The layout
    /// against the model's own stores is the put back's to check.
    pub fn take(r: &mut Take<'_>, who: &Identity) -> Result<SeqState<T>, Fail> {
        let Taken {
            positions,
            cuts,
            runs,
            lens,
            current,
            points,
        } = Self::take_head(r, who)?;
        let rows_at = take_rows_count(r, &runs)?;
        let rows = r.vals(rows_at, "the rows")?;
        let rec_at = take_recurrent_count(r, &lens, points.len())?;
        let recurrent = r.vals(rec_at, "the recurrent stores' values")?;
        Ok(SeqState {
            who: who.clone(),
            positions,
            host: Host::Owned { rows, recurrent },
            runs,
            lens,
            current,
            points,
            cuts,
            landed: OnceLock::from(SaveCost::default()),
        })
    }
}

/// The state of a body whose every store is a plane of positions (the module
/// doc): the positional rows alone, no recurrent store and no point, so a
/// prefix of any length is a cut ([`SeqState::keep_point`]).
impl SeqState<()> {
    /// [`SeqState::save`] of `lent`'s positional rows alone, on the engine
    /// stream. Refused by name when `lent` holds a recurrent store or a store
    /// whose runs carry no growth rule ([`Spans::planes`]).
    pub fn save_rows(
        stream: &CudaStream,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
    ) -> Result<SeqState<()>, GpuError> {
        Self::save_in(stream, who, positions, lent, Carry::rows())
    }

    /// [`SeqState::save_async`] of `lent`'s positional rows alone: the copy on
    /// `streams`' lane into pinned staging, [`NoRoom`] when the staging holds
    /// no free extent. Refused by name as [`SeqState::save_rows`] refuses.
    pub fn save_rows_async(
        streams: Streams<'_>,
        who: Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
    ) -> Result<Result<Pending<()>, NoRoom>, GpuError> {
        Self::save_async_in(streams, who, positions, lent, Carry::rows())
    }

    /// The parts of a state of rows alone [`SeqState::put`] or
    /// [`SeqState::put_save_rows`] wrote that come before its rows, and the
    /// rows' count, read for `who`'s model: refused by name, nothing read
    /// past them, for another identity, a position past the context, a state
    /// of no positions, one that carries a recurrent store or a point, and a
    /// count of rows that is not the runs'. The layout against the model's
    /// own stores is [`RowsHead::check`]'s.
    pub fn take_rows_head(r: &mut Take<'_>, who: &Identity) -> Result<RowsHead, Fail> {
        let Taken {
            positions,
            runs,
            lens,
            points,
            ..
        } = Self::take_head(r, who)?;
        if positions == 0 {
            return Err(refused("a state of 0 positions"));
        }
        if !lens.is_empty() || !points.is_empty() {
            return Err(refused(format!(
                "recurrent stores of {lens:?} f32s and {} points in a state of positional rows \
                 alone",
                points.len()
            )));
        }
        take_rows_count(r, &runs)?;
        Ok(RowsHead { positions, runs })
    }

    /// [`SeqState::put_save`] of `lent`'s positional rows alone. Refused by
    /// name as [`SeqState::save_rows`] refuses, before the first byte.
    pub fn put_save_rows(
        w: &mut Put<'_>,
        stream: &CudaStream,
        who: &Identity,
        positions: u32,
        lent: &Lent<'_, '_, '_>,
    ) -> Result<(), Fail> {
        let carry = Carried {
            current: &(),
            points: &[],
            ckpt: None,
            cuts: Cuts::Anywhere,
        };
        Self::put_live(w, stream, who, positions, lent, carry, |_| Ok(()))
    }

    /// The first `n` positions of the state put back on `who`'s model: only
    /// the rows of those positions move ([`SeqState::load_prefix`] of a state
    /// that can be cut anywhere). Refused by name, nothing copied, for another
    /// model's state or layout, an `n` of 0 or past the state's positions, and
    /// a state whose copy is still running.
    pub fn load_rows(
        &self,
        stream: &CudaStream,
        who: &Identity,
        lent: &mut Lent<'_, '_, '_>,
        n: u32,
    ) -> Result<Resumed<'_, ()>, GpuError> {
        if n > self.positions {
            return Err(shape(format!(
                "a prefix of {n} positions of a state of {}",
                self.positions
            )));
        }
        self.resume(stream, who, lent, None, Some(n))
    }
}

/// A state of positional rows alone, read up to its rows
/// ([`SeqState::take_rows_head`]): its positions and the runs its rows are
/// laid out by.
pub struct RowsHead {
    positions: u32,
    runs: Vec<Run>,
}

impl RowsHead {
    /// The positions the state holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.positions
    }

    /// Refused by name, nothing copied, unless `lent` lists the positional
    /// stores this state's runs lay out and no recurrent store.
    pub fn check(&self, lent: &Lent<'_, '_, '_>) -> Result<(), GpuError> {
        let runs = lent.runs();
        if runs != self.runs {
            return Err(shape(format!(
                "a state of positional runs {:?} put back into {runs:?}",
                self.runs
            )));
        }
        let lens = lent.lens();
        if !lens.is_empty() {
            return Err(shape(format!(
                "a state of positional rows alone put back into recurrent stores of {lens:?} f32s"
            )));
        }
        Ok(())
    }

    /// The state's rows from `r`, which stands at them, put on `lent`'s
    /// stores a bounded chunk at a time ([`Take::to_card`]), then the end of
    /// the recurrent array a state of rows alone holds none in. Each chunk
    /// is on the card when the next is read, so a stream that ends or fails
    /// inside the rows leaves the stores written up to it: the caller resets
    /// the model. Refused by name when `lent` is not what [`RowsHead::check`]
    /// takes, before any row moves.
    pub fn take_rows(
        &self,
        r: &mut Take<'_>,
        stream: &CudaStream,
        lent: &mut Lent<'_, '_, '_>,
    ) -> Result<(), Fail> {
        self.check(lent).map_err(Fail::Refused)?;
        take_rows_to_card(r, stream, &self.runs, lent.positional)?;
        let rec_at = r.count("the recurrent stores' values")?;
        if rec_at != 0 {
            return Err(refused(format!(
                "{rec_at} recurrent values in a state of positional rows alone"
            )));
        }
        Ok(())
    }
}

/// A state with recurrent stores and points, read up to its arrays
/// ([`SeqState::take_state_head`]): its positions, the runs its rows are laid
/// out by, the recurrent stores' lengths, and the host values of the current
/// position and of each point.
pub struct StateHead<T> {
    positions: u32,
    runs: Vec<Run>,
    lens: Vec<usize>,
    current: T,
    points: Vec<(u32, T)>,
}

impl<T> StateHead<T> {
    /// The positions the state holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.positions
    }

    /// The host value of the state's own position.
    #[must_use]
    pub fn current(&self) -> &T {
        &self.current
    }

    /// The points the state carries, ascending, each below its positions,
    /// with their host values.
    #[must_use]
    pub fn points(&self) -> &[(u32, T)] {
        &self.points
    }

    /// The host values: of the state's own position and of each point.
    #[must_use]
    pub fn into_host(self) -> (T, Vec<(u32, T)>) {
        (self.current, self.points)
    }

    /// Refused by name, nothing copied, unless `lent` lists the positional
    /// stores this state's runs lay out and the recurrent stores it holds,
    /// which are the checkpoints' `ckpt`.
    pub fn check(&self, lent: &Lent<'_, '_, '_>, ckpt: &Checkpoints) -> Result<(), GpuError> {
        let runs = lent.runs();
        if runs != self.runs {
            return Err(shape(format!(
                "a state of positional runs {:?} put back into {runs:?}",
                self.runs
            )));
        }
        let lens = lent.lens();
        if lens != self.lens || lens != ckpt.lens() {
            return Err(shape(format!(
                "a state of recurrent stores of {:?} f32s put back into {lens:?} (the \
                 checkpoints copy {:?})",
                self.lens,
                ckpt.lens()
            )));
        }
        Ok(())
    }

    /// The state's arrays from `r`, which stands at them, put back on the
    /// empty model `lent` and `ckpt` are of: the rows and the recurrent
    /// stores of the state's own position to the card a bounded chunk at a
    /// time ([`Take::to_card`]), each point's stores adopted by `ckpt` one
    /// checkpoint's f32s at a time (the host holds one point beyond the
    /// slots). A stream that ends or fails inside the arrays leaves the
    /// stores written up to it: the caller resets the model. Refused by name
    /// when `lent` is not what [`StateHead::check`] takes or `ckpt` holds a
    /// point, before any array moves.
    pub fn take_arrays(
        &self,
        r: &mut Take<'_>,
        stream: &CudaStream,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
    ) -> Result<(), Fail> {
        ckpt.plain("a state put back").map_err(Fail::Refused)?;
        self.take_stores(r, stream, lent, ckpt)
    }

    /// [`StateHead::take_arrays`] of any checkpoints: where they hold a window, each point adopted waits for
    /// its rows ([`window`]).
    fn take_stores(
        &self,
        r: &mut Take<'_>,
        stream: &CudaStream,
        lent: &mut Lent<'_, '_, '_>,
        ckpt: &mut Checkpoints,
    ) -> Result<(), Fail> {
        self.check(lent, ckpt).map_err(Fail::Refused)?;
        if !ckpt.positions().is_empty() || ckpt.pending() {
            return Err(refused(format!(
                "a state put back beside checkpoints at {:?}: restore onto an empty model",
                ckpt.positions()
            )));
        }
        take_rows_to_card(r, stream, &self.runs, lent.positional)?;
        let one: usize = self.lens.iter().sum();
        take_recurrent_count(r, &self.lens, self.points.len())?;
        let mut rec_stage = pinned_stage::<f32>(
            stream,
            lent.recurrent.iter().map(|s| s.len()).max().unwrap_or(0),
            r.card_chunk(),
        )?;
        for store in lent.recurrent.iter_mut() {
            let n = store.len();
            let stage = rec_stage
                .as_mut()
                .map_or(&mut [][..], PinnedHostBuffer::as_mut_slice);
            r.to_card_with::<f32>(n, "the recurrent stores' values", stage, |at, chunk| {
                write_words(stream, store, at.start, chunk)
            })?;
        }
        for &(at, _) in &self.points {
            let stores = r.vals::<f32>(one, "a point's stores")?;
            ckpt.adopt_stores(at, &stores).map_err(Fail::card)?;
        }
        Ok(())
    }
}

impl<T: HostBytes> SeqState<T> {
    /// The parts of a state [`SeqState::put`] or [`SeqState::put_save`] wrote
    /// that come before its arrays, and the rows' count, read for `who`'s
    /// model: refused by name, nothing read past them, for another identity,
    /// a position past the context, points that do not ascend inside the
    /// positions, and a count of rows that is not the runs'. The layout
    /// against the model's own stores is [`StateHead::check`]'s.
    pub fn take_state_head(r: &mut Take<'_>, who: &Identity) -> Result<StateHead<T>, Fail> {
        let Taken {
            positions,
            runs,
            lens,
            current,
            points,
            ..
        } = Self::take_head(r, who)?;
        take_rows_count(r, &runs)?;
        Ok(StateHead {
            positions,
            runs,
            lens,
            current,
            points,
        })
    }
}

/// The rows' count a state's byte form holds before its rows, read: refused
/// by name unless it is the values of `runs`. The count.
fn take_rows_count(r: &mut Take<'_>, runs: &[Run]) -> Result<usize, Fail> {
    let rows_n = runs.iter().try_fold(0usize, |n, run| {
        run.planes.checked_mul(run.len)?.checked_add(n)
    });
    let rows_at = r.count("the rows")?;
    if rows_n != Some(rows_at) {
        return Err(refused(format!(
            "{rows_at} rows beside runs of {rows_n:?} values"
        )));
    }
    Ok(rows_at)
}

/// The recurrent array's count a state's byte form holds after its rows,
/// read: refused by name unless it is the stores `lens` of the state's own
/// position and of its `points`. The count.
fn take_recurrent_count(r: &mut Take<'_>, lens: &[usize], points: usize) -> Result<usize, Fail> {
    let rec_n = lens
        .iter()
        .try_fold(0usize, |n, &l| n.checked_add(l))
        .and_then(|one| one.checked_mul(1 + points));
    let rec_at = r.count("the recurrent stores' values")?;
    if rec_n != Some(rec_at) {
        return Err(refused(format!(
            "{rec_at} recurrent values beside stores of {lens:?} f32s at {} positions",
            1 + points
        )));
    }
    Ok(rec_at)
}

/// Allocate one reusable pinned staging buffer for a checkpoint stream pass,
/// capped at `card_chunk / size_of::<T>()` elements (`None` when `max_len == 0`).
fn pinned_stage<T: cuda_core::DeviceCopy>(
    stream: &CudaStream,
    max_len: usize,
    card_chunk: usize,
) -> Result<Option<PinnedHostBuffer<T>>, Fail> {
    let cap = max_len.min(card_chunk / size_of::<T>());
    if cap == 0 {
        return Ok(None);
    }
    crate::tensor::pinned_zeroed(
        stream.context(),
        cap,
        "cuMemAllocHost (a saved state's stage)",
    )
    .map(Some)
    .map_err(Fail::card)
}

/// The rows of `runs` from `r`, which stands at them, put on `positional`'s
/// stores a bounded chunk at a time ([`Take::to_card_with`]).
fn take_rows_to_card(
    r: &mut Take<'_>,
    stream: &CudaStream,
    runs: &[Run],
    positional: &mut [Spans<'_>],
) -> Result<(), Fail> {
    let mut row_stage = pinned_stage::<u16>(
        stream,
        runs.iter().map(|run| run.len).max().unwrap_or(0),
        r.card_chunk(),
    )?;
    for (run, spans) in runs.iter().zip(positional.iter_mut()) {
        for plane in 0..run.planes {
            let from = plane * run.stride;
            let stage = row_stage
                .as_mut()
                .map_or(&mut [][..], PinnedHostBuffer::as_mut_slice);
            r.to_card_with::<u16>(run.len, "the rows", stage, |at, chunk| {
                write_halves(stream, spans, from + at.start, chunk)
            })?;
        }
    }
    Ok(())
}

impl Carry<'_, ()> {
    /// A save of positional rows alone.
    fn rows() -> Self {
        Carry {
            current: (),
            points: Vec::new(),
            ckpt: None,
            cuts: Cuts::Anywhere,
        }
    }
}

/// Refused by name unless `points` ascend, each above 0 and below
/// `positions`.
fn check_points(positions: u32, points: impl Iterator<Item = u32>) -> Result<(), GpuError> {
    let mut last = 0;
    for p in points {
        if p <= last || p >= positions {
            return Err(shape(format!(
                "a point at {p} after {last} in a state of {positions} positions: the points \
                 ascend from above 0 and lie below the positions"
            )));
        }
        last = p;
    }
    Ok(())
}

fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::Shape {
        what: WHAT,
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;
    use crate::checkpoint::{bytes, hold};

    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_failed_end_event_does_not_return_the_extent_under_its_copy() {
        use std::sync::mpsc;
        use std::time::Duration;

        for failure in ["end event creation", "end event recording"] {
            let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0");
            let lane = SaveLane::new(&ctx, 2 << 20).expect("a lane");
            let source = DeviceBuffer::<u16>::zeroed(&stream, 1024).expect("a source");
            stream.synchronize().expect("the source is ready");
            let pool = lane.staging.clone();
            let mut staged = pool.lend(1024, 0).expect("a lend").expect("room");
            let hold = hold::Hold::on(&lane.stream).expect("a held lane");
            let (queued_tx, queued_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let (job, _) = threads::helper::spawn_helper(
                "test-save",
                threads::helper::Placement::Float,
                move || {
                    let send = |stream: &CudaStream| {
                        // SAFETY: the extent is held until the copy's error
                        // boundary finishes waiting for the lane.
                        unsafe {
                            dtoh_2d(
                                stream,
                                &source,
                                0,
                                staged.rows_ptr(),
                                staged.rows_bytes(),
                                Pitched {
                                    width: 2048,
                                    rows: 1,
                                    dev_pitch: 2048,
                                    host_pitch: 2048,
                                },
                            )
                        }?;
                        queued_tx.send(()).expect("the copy is queued");
                        Err(shape(failure.to_owned()))
                    };
                    let result = lane.run(&[], None, 2048, send, |_| Ok(0), None);
                    drop(staged);
                    done_tx.send(result.is_err()).expect("the error returned");
                },
            )
            .expect("the save thread");
            queued_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("a queued copy");
            let early = match done_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(value) => Some(value),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(e) => panic!("the save thread disappeared: {e}"),
            };
            let lent = pool.stats().lent;
            hold.open();
            job.join().expect("the save thread");
            let failed = early.unwrap_or_else(|| done_rx.recv().expect("the save's error"));
            assert!(failed, "{failure} was lost");
            assert!(early.is_none(), "{failure} returned before the copy landed");
            assert_eq!(lent, 2 << 20, "{failure} returned the extent early");
            assert_eq!(pool.stats().lent, 0);
        }
    }

    /// A state of 5 positions carries rows 0..5 of a two-plane store, the
    /// recurrent stores at 5 and the point at 3; put back on an empty model it
    /// restores the rows and the stores, the checkpoints hold exactly the
    /// point, and the host values come back. A state put back on another
    /// model's identity is refused by name, nothing copied.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_state_goes_and_comes_back() {
        let gpu = crate::Gpu::new().expect("CUDA device 0");
        let ctx = Arc::clone(gpu.context());
        let stream = gpu.stream_handle();
        let who = Identity {
            arch: "test",
            file: PathBuf::from("/x"),
            card: "card".to_owned(),
            ctx: 8,
        };
        let mut c = Checkpoints::new(&ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        // Two planes of 8 positions, a row of 2 values.
        let plane: Vec<u16> = (0..32).collect();
        let mut kv = DeviceBuffer::from_host(&stream, &plane).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[3.0f32; 4]).expect("a store");
        assert!(matches!(
            c.take(&stream, 3, &mut [&mut rec]).expect("a take at 3"),
            runtime::seqstate::Take::Copy { .. }
        ));
        let values = [5.0f32, -0.0, 7.0, -2.0];
        rec.copy_from_host(&stream, &values).expect("rec");
        let token = |rec: &DeviceBuffer<f32>| {
            let mut out = DeviceBuffer::<u32>::zeroed(&stream, 3).expect("token and fault");
            gpu.elem()
                .enqueue_argmax_fault(
                    &stream,
                    rec,
                    rec.len(),
                    gpu.fault_sink(crate::LAYER_HEAD),
                    &mut out,
                )
                .expect("the next token");
            out.to_host_vec(&stream).expect("token and fault")
        };
        let next = token(&rec);
        assert_eq!(next[0], 2, "the largest logit");
        let s = {
            let mut spans = [Spans::planes(&mut kv, 2, 16, 10).expect("spans")];
            let lent = Lent {
                positional: &mut spans,
                recurrent: &mut [&mut rec],
            };
            SeqState::save(&stream, who.clone(), 5, &lent, 'c', vec![(3, 'p')], &c).expect("a save")
        };
        assert_eq!(s.bytes(), 2 * 10 * 2 + 2 * 16);
        assert_eq!(
            s.host.recurrent()[..4]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            values.map(f32::to_bits),
            "a save keeps recurrent bits, including signed zero"
        );
        assert_eq!(
            (s.keep_point(4), s.keep_point(2), s.keep_point(9)),
            (3, 0, 5)
        );
        let mut d = Checkpoints::new(&ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        kv.copy_from_host(&stream, &[9u16; 32]).expect("kv");
        rec.copy_from_host(&stream, &[0.0; 4]).expect("rec");
        let other = Identity {
            ctx: 16,
            ..who.clone()
        };
        {
            let mut spans = [Spans::planes(&mut kv, 2, 16, 10).expect("spans")];
            let mut lent = Lent {
                positional: &mut spans,
                recurrent: &mut [&mut rec],
            };
            let err = s
                .load(&stream, &other, &mut lent, &mut d)
                .expect_err("another model's identity refused");
            assert!(
                err.to_string()
                    .contains("put back on test /x on card at 16"),
                "{err}"
            );
        }
        assert_eq!(rec.to_host_vec(&stream).expect("rec"), [0.0; 4]);
        let (cur, pts) = {
            let mut spans = [Spans::planes(&mut kv, 2, 16, 10).expect("spans")];
            let mut lent = Lent {
                positional: &mut spans,
                recurrent: &mut [&mut rec],
            };
            let (cur, pts) = s.load(&stream, &who, &mut lent, &mut d).expect("a load");
            (*cur, pts.to_vec())
        };
        assert_eq!((cur, pts), ('c', vec![(3, 'p')]));
        let back = kv.to_host_vec(&stream).expect("kv");
        assert_eq!(&back[..10], &plane[..10]);
        assert_eq!(&back[16..26], &plane[16..26]);
        assert_eq!(back[10], 9, "a row past the positions is not carried");
        assert_eq!(
            rec.to_host_vec(&stream)
                .expect("rec")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            values.map(f32::to_bits)
        );
        assert_eq!(token(&rec), next, "the resumed next token and fault bits");
        assert_eq!(d.positions(), [3]);
        d.cut(3, 5).expect("a cut to the adopted point");
        d.apply(&stream, &mut [&mut rec]).expect("its restore");
        assert_eq!(rec.to_host_vec(&stream).expect("rec"), [3.0; 4]);
    }

    /// (e) A state of 2,200 positions that carries the points 512, 1,024 and
    /// 2,048 keeps what a request asks to the nearest of them at or below it:
    /// a prefix inside the prompt comes back at a doubling point, one below
    /// the first at none, and a request that holds the whole state keeps it.
    #[test]
    fn a_state_with_several_points_keeps_the_nearest_at_or_below() {
        let state = SeqState::<()> {
            who: who(),
            positions: 2_200,
            host: Host::Owned {
                rows: Vec::new(),
                recurrent: Vec::new(),
            },
            runs: Vec::new(),
            lens: Vec::new(),
            current: (),
            points: [512, 1_024, 2_048].map(|p| (p, ())).to_vec(),
            cuts: Cuts::AtPoints,
            landed: OnceLock::new(),
        };
        let kept = |asks: [u32; 8]| asks.map(|n| state.keep_point(n));
        assert_eq!(
            kept([2_049, 1_500, 1_024, 511, 300, 0, 2_200, 9_000]),
            [2_048, 1_024, 1_024, 0, 0, 0, 2_200, 2_200]
        );
    }

    /// A state of positional rows alone is cut at any position up to its own: the
    /// longest prefix a request asks for, where a state that carries points keeps
    /// only its points.
    #[test]
    fn a_state_of_rows_alone_keeps_every_prefix() {
        let state = SeqState::<()> {
            who: who(),
            positions: 40,
            host: Host::Owned {
                rows: Vec::new(),
                recurrent: Vec::new(),
            },
            runs: Vec::new(),
            lens: Vec::new(),
            current: (),
            points: Vec::new(),
            cuts: Cuts::Anywhere,
            landed: OnceLock::new(),
        };
        assert_eq!(
            [0, 1, 17, 39, 40, 99].map(|n| state.keep_point(n)),
            [0, 1, 17, 39, 40, 40]
        );
    }

    /// A test host value: one u32.
    struct Val(u32);

    impl HostBytes for Val {
        fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
            w.one(self.0)
        }

        fn take(r: &mut Take<'_>) -> Result<Val, Fail> {
            r.one("a value").map(Val)
        }
    }

    fn put_bytes(s: &SeqState<Val>) -> Result<Vec<u8>, Fail> {
        let mut out = Vec::new();
        let mut w = Put::new(&mut out);
        s.put(&mut w)?;
        w.flush()?;
        assert_eq!(w.bytes(), out.len() as u64);
        Ok(out)
    }

    fn take_bytes(mut b: &[u8], who: &Identity) -> Result<SeqState<Val>, Fail> {
        SeqState::take(&mut Take::new(&mut b), who)
    }

    /// `r` is a refusal by name whose words hold `says`.
    fn refused_with<T>(r: Result<T, Fail>, says: &str) {
        match r {
            Err(Fail::Refused(e)) => assert!(e.to_string().contains(says), "{e}: not {says:?}"),
            Err(e) => panic!("{e}: not refused by name ({says:?})"),
            Ok(_) => panic!("read back: not refused ({says:?})"),
        }
    }

    /// A landed state of every growth rule and two points goes to bytes and
    /// back whole: the state read writes the same bytes, holds the same
    /// positions and keeps the same cuts, and a state cut anywhere comes
    /// back cut anywhere. Refused by name: a state of another
    /// identity, before any array is read (its stream cut past the header
    /// names the identity, not a short stream); a stream cut short; arrays
    /// whose lengths are not the runs' and the stores'; a state whose copy has
    /// not landed; points that do not ascend inside the positions; a
    /// position past the context.
    #[test]
    fn a_state_goes_to_bytes_and_back() {
        let runs = vec![
            Run {
                planes: 2,
                stride: 8,
                len: 4,
                per: Per::Position { values: 2 },
            },
            Run {
                planes: 1,
                stride: 2,
                len: 2,
                per: Per::Pool {
                    every: 2,
                    values: 1,
                },
            },
            Run {
                planes: 1,
                stride: 1,
                len: 1,
                per: Per::Whole,
            },
        ];
        let lens = vec![3, 2];
        let state = |rows: usize| SeqState {
            who: who(),
            positions: 4,
            host: Host::Owned {
                rows: (0..rows as u16).collect(),
                recurrent: (0..15).map(|v| v as f32 / 4.0).collect(),
            },
            runs: runs.clone(),
            lens: lens.clone(),
            current: Val(7),
            points: vec![(1, Val(5)), (3, Val(6))],
            cuts: Cuts::AtPoints,
            landed: OnceLock::from(SaveCost::default()),
        };
        let s = state(11);
        let b = put_bytes(&s).expect("a landed state into memory");
        let back = take_bytes(&b, &who()).expect("the state back");
        assert_eq!(put_bytes(&back).expect("the read state"), b);
        assert_eq!(
            (back.positions(), back.points(), back.keep_point(2)),
            (4, vec![1, 3], 1)
        );
        let other = Identity {
            ctx: CTX * 2,
            ..who()
        };
        refused_with(take_bytes(&b, &other), "put back on");
        refused_with(take_bytes(&b[..b.len() / 2], &other), "put back on");
        refused_with(take_bytes(&b[..b.len() - 1], &who()), "a short stream");
        let short = put_bytes(&state(10)).expect("a state of 10 rows into memory");
        refused_with(
            take_bytes(&short, &who()),
            "10 rows beside runs of Some(11)",
        );
        for points in [
            vec![(3, Val(5)), (1, Val(6))],
            vec![(1, Val(5)), (4, Val(6))],
        ] {
            let bad = SeqState {
                points,
                ..state(11)
            };
            let b = put_bytes(&bad).expect("unchecked points into bytes");
            refused_with(take_bytes(&b, &who()), "the points ascend");
        }
        let past = SeqState {
            positions: u32::try_from(CTX).expect("the test context fits a position") + 1,
            ..state(11)
        };
        let b = put_bytes(&past).expect("unchecked position into bytes");
        refused_with(take_bytes(&b, &who()), "positions past its context");
        let running = SeqState {
            landed: OnceLock::new(),
            ..state(11)
        };
        refused_with(put_bytes(&running), "still running");
        let anywhere = SeqState {
            host: Host::Owned {
                rows: (0..11).collect(),
                recurrent: Vec::new(),
            },
            lens: Vec::new(),
            points: Vec::new(),
            cuts: Cuts::Anywhere,
            ..state(11)
        };
        let b = put_bytes(&anywhere).expect("a state cut anywhere into memory");
        let back = take_bytes(&b, &who()).expect("the state back");
        assert_eq!(
            back.keep_point(3),
            3,
            "a state cut anywhere keeps any prefix"
        );
    }

    /// A state of 5 positions of a two-plane store, rows alone: it saves
    /// rows 0..5 of each plane, a recurrent store lent to it is refused by
    /// name, and put back on an empty model it restores exactly the first 3
    /// positions of each plane when asked for 3 (nothing past them moves), and
    /// is refused by name for a prefix past its positions and for stores of
    /// the same lengths laid out apart otherwise.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_state_of_rows_alone_comes_back_at_any_prefix() {
        let gpu = crate::Gpu::new().expect("CUDA device 0");
        let stream = gpu.stream_handle();
        // Two planes of 8 positions, a row of 2 values.
        let plane: Vec<u16> = (0..32).collect();
        let mut kv = DeviceBuffer::from_host(&stream, &plane).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[3.0f32; 4]).expect("a store");
        {
            let mut spans = [Spans::by_position(&mut kv, 2, 16, 5, 2).expect("spans")];
            let lent = Lent {
                positional: &mut spans,
                recurrent: &mut [&mut rec],
            };
            let err = SeqState::save_rows(&stream, who(), 5, &lent)
                .err()
                .expect("a recurrent store lent to rows alone is refused");
            assert!(err.to_string().contains("positional rows alone"), "{err}");
        }
        let s = {
            let mut spans = [Spans::by_position(&mut kv, 2, 16, 5, 2).expect("spans")];
            let lent = Lent {
                positional: &mut spans,
                recurrent: &mut [],
            };
            SeqState::save_rows(&stream, who(), 5, &lent).expect("a save")
        };
        assert_eq!(s.bytes(), 2 * 10 * 2);
        assert_eq!(
            (s.keep_point(3), s.keep_point(9), s.keep_point(0)),
            (3, 5, 0)
        );
        kv.copy_from_host(&stream, &[9u16; 32]).expect("kv");
        {
            // The same values a plane, its planes another distance apart.
            let mut spans = [Spans::by_position(&mut kv, 2, 10, 5, 2).expect("spans")];
            let mut lent = Lent {
                positional: &mut spans,
                recurrent: &mut [],
            };
            let other = s
                .load_rows(&stream, &who(), &mut lent, 3)
                .err()
                .expect("another layout of the same lengths is refused");
            assert!(other.to_string().contains("positional runs"), "{other}");
        }
        let put = {
            let mut spans = [Spans::by_position(&mut kv, 2, 16, 5, 2).expect("spans")];
            let mut lent = Lent {
                positional: &mut spans,
                recurrent: &mut [],
            };
            let past = s
                .load_rows(&stream, &who(), &mut lent, 6)
                .err()
                .expect("a prefix past the state's positions is refused");
            assert!(
                past.to_string()
                    .contains("a prefix of 6 positions of a state of 5"),
                "{past}"
            );
            s.load_rows(&stream, &who(), &mut lent, 3)
                .expect("a prefix load")
                .at
        };
        assert_eq!(put, 3);
        let back = kv.to_host_vec(&stream).expect("kv");
        assert_eq!(&back[..6], &plane[..6]);
        assert!(back[6..16].iter().all(|&v| v == 9), "a row past the prefix");
        assert_eq!(&back[16..22], &plane[16..22]);
        assert!(back[22..].iter().all(|&v| v == 9), "a row past the prefix");
    }

    // ----------------------------------------------------- the synthetic model

    const POS: u32 = 40;
    const CTX: usize = 64;
    /// Values of a K or V row a position, planes (heads), the raw keys' row,
    /// the pool's positions and the values of a pooled key.
    const H: usize = 8;
    const PLANES: usize = 4;
    const RAW: usize = 4;
    const POOL: usize = 8;
    const PV: usize = 2;
    const POISON: u16 = 0xBEEF;
    const LENS: [usize; 2] = [4, 3];

    fn who() -> Identity {
        Identity {
            arch: "test",
            file: PathBuf::from("/x"),
            card: "card".to_owned(),
            ctx: CTX,
        }
    }

    /// One model's buffers: K and V of four planes, the raw keys, the pooled
    /// keys, two recurrent stores and the checkpoints.
    struct Model {
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
        raw: DeviceBuffer<u16>,
        pooled: DeviceBuffer<u16>,
        rec: [DeviceBuffer<f32>; 2],
        ckpt: Checkpoints,
    }

    impl Model {
        /// Every row `fill`: `Some` patterns (each value names its buffer and
        /// place), `None` the poison.
        fn new(ctx: &Arc<CudaContext>, stream: &CudaStream, pattern: bool) -> Model {
            let mk = |id: u16, n: usize| {
                let host: Vec<u16> = (0..n)
                    .map(|i| {
                        if pattern {
                            (id << 12) | i as u16
                        } else {
                            POISON
                        }
                    })
                    .collect();
                DeviceBuffer::from_host(stream, &host).expect("a store")
            };
            Model {
                k: mk(1, PLANES * CTX * H),
                v: mk(2, PLANES * CTX * H),
                raw: mk(3, CTX * RAW),
                pooled: mk(4, CTX / POOL * PV),
                rec: [
                    DeviceBuffer::from_host(stream, &[0.0f32; LENS[0]]).expect("rec"),
                    DeviceBuffer::from_host(stream, &[0.0f32; LENS[1]]).expect("rec"),
                ],
                ckpt: Checkpoints::new(ctx, LENS.to_vec(), 1 << 20, 512).expect("checkpoints"),
            }
        }

        fn fill_rec(&mut self, stream: &CudaStream, v: f32) {
            self.rec[0]
                .copy_from_host(stream, &[v; LENS[0]])
                .expect("rec");
            self.rec[1]
                .copy_from_host(stream, &[v; LENS[1]])
                .expect("rec");
        }
    }

    /// Runs `f` with `m`'s stores lent.
    fn lend<R>(
        m: &mut Model,
        n: usize,
        f: impl FnOnce(&mut Lent<'_, '_, '_>, &mut Checkpoints) -> R,
    ) -> R {
        let Model {
            k,
            v,
            raw,
            pooled,
            rec,
            ckpt,
        } = m;
        let stride = CTX * H;
        let mut spans = [
            Spans::by_position(k, PLANES, stride, n, H).expect("spans"),
            Spans::by_position(v, PLANES, stride, n, H).expect("spans"),
            Spans::by_position(raw, 1, 0, n, RAW).expect("spans"),
            Spans::by_pool(pooled, 1, 0, n, (POOL, PV)).expect("spans"),
        ];
        let [r0, r1] = rec;
        let mut lent = Lent {
            positional: &mut spans,
            recurrent: &mut [r0, r1],
        };
        f(&mut lent, ckpt)
    }

    /// A source model standing at [`POS`]: the pattern in every row, the
    /// recurrent stores 3.0 now, 2.0 at the point 32 and 1.0 at 16.
    fn source(ctx: &Arc<CudaContext>, stream: &CudaStream) -> Model {
        let mut m = Model::new(ctx, stream, true);
        for (at, v) in [(16, 1.0), (32, 2.0)] {
            m.fill_rec(stream, v);
            let Model { rec, ckpt, .. } = &mut m;
            let [r0, r1] = rec;
            ckpt.take(stream, at, &mut [r0, r1]).expect("a take");
        }
        m.fill_rec(stream, 3.0);
        m
    }

    /// The first `n` positions' values of every store of `m`, in order.
    fn rows_below(m: &Model, stream: &CudaStream, n: usize) -> Vec<u16> {
        let mut out = Vec::new();
        for buf in [&m.k, &m.v] {
            let host = buf.to_host_vec(stream).expect("rows");
            for p in 0..PLANES {
                out.extend_from_slice(&host[p * CTX * H..p * CTX * H + n * H]);
            }
        }
        out.extend_from_slice(&m.raw.to_host_vec(stream).expect("raw")[..n * RAW]);
        out.extend_from_slice(
            &m.pooled.to_host_vec(stream).expect("pooled")[..n.div_ceil(POOL) * PV],
        );
        out
    }

    /// The bytes of a resume of `n` positions: worked out from the layout, not
    /// from the code under test.
    fn bytes_of(n: usize) -> u64 {
        let rows = 2 * PLANES * n * H + n * RAW + n.div_ceil(POOL) * PV;
        (rows * 2 + (LENS[0] + LENS[1]) * 4) as u64
    }

    /// `s` as a sync save and as a save off the request path, each from a
    /// source model; the second one landed.
    fn both_saves(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        lane: &SaveLane,
    ) -> (SeqState<char>, Arc<SeqState<char>>, SaveCost) {
        let mut src = source(ctx, stream);
        let points = vec![(16, 'p'), (32, 'q')];
        let sync = lend(&mut src, POS as usize, |lent, ckpt| {
            SeqState::save(stream, who(), POS, lent, 'c', points.clone(), ckpt).expect("a save")
        });
        let pending = lend(&mut src, POS as usize, |lent, ckpt| {
            let streams = Streams {
                lane,
                engine: stream,
                front: None,
            };
            SeqState::save_async(streams, who(), POS, lent, 'c', points.clone(), ckpt)
                .expect("a save off the path")
                .expect("staging room")
        });
        let (state, cost) = pending.into_state().expect("a landed copy");
        (sync, state, cost)
    }

    /// A save off the request path is the sync save's state, bit for bit, in
    /// one copy call a store (the four stores and the two recurrent ones,
    /// where plane by plane takes 12), and the pool lends the second save the
    /// memory the first one's state gave back.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_an_async_save_is_the_sync_saves_state_in_one_call_a_store() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let (sync, state, cost) = both_saves(&ctx, &stream, &lane);
        assert_eq!(sync.host.rows(), state.host.rows());
        assert_eq!(sync.host.recurrent(), state.host.recurrent());
        assert_eq!(sync.bytes(), state.bytes());
        assert_eq!((cost.calls, cost.bytes), (6, sync.bytes() as u64));
        let by_plane = (2 * PLANES + 1 + 1) + 2;
        assert!(
            cost.calls < by_plane as u64,
            "{} calls of {by_plane}",
            cost.calls
        );
        assert_eq!(
            cost.alloc_ms, 0.0,
            "a save pins nothing: the pool pinned at load"
        );
        drop(state);
        let (_, state2, cost2) = both_saves(&ctx, &stream, &lane);
        assert_eq!(cost2.alloc_ms, 0.0, "the pool had the memory");
        assert_eq!(lane.staging().stats().grown, 1, "one slab for both");
        assert_eq!(state2.host.rows(), sync.host.rows());
    }

    /// Whether `part` lands while the test holds other work shut: seen by then
    /// or not within a bound no small copy comes near, so that a part behind the
    /// hold is a failed assert and no endless wait.
    fn lands(part: &FrontEnd) -> Result<bool, GpuError> {
        let from = std::time::Instant::now();
        while !part.ready()? {
            if from.elapsed() > std::time::Duration::from_secs(10) {
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(true)
    }

    /// A sequence that keeps the front's positions goes on once the front has
    /// landed: while the rest of the copy, the rows below, is held shut, the
    /// recurrent store and every row the front holds are written again and the
    /// checkpoints take a point, and the landed state is the one the save began
    /// on. A rest that read a row of the front would hold the new values: the
    /// rows go to the host in position order, those last. A front that lands
    /// with the rest never does under the hold.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_sequence_goes_on_under_the_rest_of_a_copy_whose_front_landed() {
        const AT: usize = 1000;
        const ROW: usize = 8;
        const FRONT: Front = Front {
            keeps: 990,
            rows: 989,
        };
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let mut pos = DeviceBuffer::from_host(&stream, &vec![1u16; AT * ROW]).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let mut ckpt = Checkpoints::new(&ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        ckpt.adopt(8, &[1.0; 4]).expect("a point");
        let save = |pos: &mut DeviceBuffer<u16>, rec: &mut DeviceBuffer<f32>, front, ckpt: &_| {
            let mut spans = [Spans::by_position(pos, 1, 0, AT, ROW).expect("spans")];
            let lent = Lent {
                positional: &mut spans,
                recurrent: &mut [rec],
            };
            let streams = Streams {
                lane: &lane,
                engine: &stream,
                front,
            };
            SeqState::save_async(streams, who(), AT as u32, &lent, 'c', vec![(8, 'p')], ckpt)
        };
        let past = Front {
            keeps: FRONT.keeps,
            rows: AT as u32,
        };
        let refused = save(&mut pos, &mut rec, Some(past), &ckpt).err();
        let refused = refused.expect("a front of rows past the positions it keeps");
        assert!(refused.to_string().contains("first"), "{refused}");
        let again = vec![2u16; (AT - FRONT.rows as usize) * ROW];
        let bytes = size_of_val(&again[..]);
        let one = Pitched {
            width: bytes,
            rows: 1,
            dev_pitch: bytes,
            host_pitch: bytes,
        };
        let from = FRONT.rows as usize * ROW * 2;
        lane.shut_rest();
        let pending = save(&mut pos, &mut rec, Some(FRONT), &ckpt)
            .expect("a save off the path")
            .expect("staging room");
        let hold = lane.rest_hold().expect("the rest held shut");
        let front = pending.front().expect("the front").clone();
        let landed = lands(&front);
        // SAFETY: `again` outlives the synchronize below.
        let rows = unsafe { htod_2d(&stream, &mut pos, from, again.as_ptr().cast(), bytes, one) };
        let stored = rec.copy_from_host(&stream, &[2.0; 4]);
        let taken = ckpt.adopt(12, &[2.0; 4]);
        let written = stream.synchronize();
        let running = !pending.ready().expect("a query");
        hold.open();
        assert_eq!(front.keeps(), FRONT.keeps);
        assert!(landed.expect("a query"), "the front waited for the rest");
        rows.expect("the rows again");
        stored.expect("the store again");
        written.expect("the rows on the card");
        taken.expect("a point taken under the rest");
        assert!(running, "the rest was copied under a held stream");
        let (state, cost) = pending.into_state().expect("a landed copy");
        assert!(
            (cost.front_ms).is_some_and(|ms| ms < cost.slot_ms),
            "{cost:?}: the front was read before the rest"
        );
        assert!(state.host.rows().iter().all(|&v| v == 1), "a row again");
        assert_eq!(state.host.recurrent(), [1.0; 8], "a store again");
        assert_eq!(cost.calls, 3, "the rows in two calls, the store in one");
    }

    /// The positions [`held_save`] saves, and the u16s of a row.
    const HELD: (usize, usize) = (1000, 8);

    /// [`pointed`] checkpoints and a save of ones that carries their points
    /// ([`begun`]), its host-to-host copies held shut until the hold opens.
    fn held_save(
        (ctx, stream): (&Arc<CudaContext>, &CudaStream),
        lane: &SaveLane,
        (pos, rec): (&mut DeviceBuffer<u16>, &mut DeviceBuffer<f32>),
    ) -> (Checkpoints, hold::Hold, Pending<char>) {
        let ckpt = pointed(ctx);
        let hold = hold::Hold::on(&lane.host).expect("a hold");
        let pending = begun(stream, lane, (pos, rec), &ckpt);
        (ckpt, hold, pending)
    }

    /// Checkpoints whose points stand at 8 (3.0) and 10 (5.0) in slots 0 and 1.
    fn pointed(ctx: &Arc<CudaContext>) -> Checkpoints {
        let mut ckpt = Checkpoints::new(ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        ckpt.adopt(8, &[3.0; 4]).expect("a point");
        ckpt.adopt(10, &[5.0; 4]).expect("a point");
        ckpt
    }

    /// A save of [`HELD`] positions that carries [`pointed`]'s points.
    fn begun(
        stream: &CudaStream,
        lane: &SaveLane,
        (pos, rec): (&mut DeviceBuffer<u16>, &mut DeviceBuffer<f32>),
        ckpt: &Checkpoints,
    ) -> Pending<char> {
        let (at, row) = HELD;
        let mut spans = [Spans::by_position(pos, 1, 0, at, row).expect("spans")];
        let lent = Lent {
            positional: &mut spans,
            recurrent: &mut [rec],
        };
        let streams = Streams {
            lane,
            engine: stream,
            front: None,
        };
        let points = vec![(8, 'p'), (10, 'q')];
        SeqState::save_async(streams, who(), at as u32, &lent, 'c', points, ckpt)
            .expect("a save off the path")
            .expect("staging room")
    }

    /// The state [`held_save`] began on, whole.
    fn as_it_was(state: &SeqState<char>) {
        assert!(state.host.rows().iter().all(|&v| v == 1), "a row again");
        assert_eq!(
            state.host.recurrent(),
            [[1.0f32; 4], [3.0; 4], [5.0; 4]].concat(),
            "a store or a point again"
        );
    }

    /// What a save reads of the card lands without its points: with the lane's
    /// host-to-host stream held shut, the rows' part of the copy lands, any
    /// call may write every row and store from then on, a point adopted into a
    /// slot the copy does not read waits for nothing, and a take into the ones
    /// it reads returns at once, its own copy held back on the card. The
    /// landed state is the one the save began on.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_the_rows_of_a_copy_land_without_its_points() {
        let (at, row) = HELD;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let mut pos = DeviceBuffer::from_host(&stream, &vec![1u16; at * row]).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let again = vec![2u16; at * row];
        let (mut ckpt, hold, pending) = held_save((&ctx, &stream), &lane, (&mut pos, &mut rec));
        let parts: Vec<FrontEnd> = pending.parts().cloned().collect();
        let landed = parts.first().map(lands);
        let running = !pending.ready().expect("a query");
        let written = pos.copy_from_host(&stream, &again);
        let stored = rec.copy_from_host(&stream, &[2.0; 4]);
        let adopted = ckpt.adopt(12, &[2.0; 4]);
        // Another conversation: its takes are given the three slots in use.
        ckpt.clear();
        let taken: Vec<_> = [16, 20, 24]
            .map(|at| ckpt.take(&stream, at, &mut [&mut rec]))
            .into();
        hold.open();
        let [rows] = &parts[..] else {
            panic!("{} parts of a copy with a point and no front", parts.len());
        };
        let landed = landed.expect("a part").expect("a query");
        assert!(landed, "the rows waited for the points");
        assert_eq!(
            (rows.keeps(), rows.bytes()),
            (0, (at * row * 2 + 4 * 4) as u64),
            "any call may go on; the rows and the store at the position"
        );
        assert!(running, "the points were read under a held stream");
        written.expect("the rows again");
        stored.expect("the store again");
        adopted.expect("a point beside the copy");
        for take in taken {
            take.expect("a take while the copy reads its slot");
        }
        assert_eq!(
            ckpt.points,
            [(16, 2), (20, 1), (24, 0)],
            "the slots the copy reads, the last point's first"
        );
        let (state, cost) = pending.into_state().expect("a landed copy");
        as_it_was(&state);
        assert_eq!(cost.calls, 2, "the rows in one call, the store in one");
        assert!(
            cost.slot_ms < cost.copy_ms && cost.front_ms.is_none(),
            "{cost:?}: the card was read before the points were, with no front"
        );
        let mut point = [0.0; 4];
        ckpt.stores_at(24, &mut point).expect("the taken point");
        assert_eq!(point, [2.0; 4], "the take's own bytes");
    }

    /// A request that shares only the start of the saved conversation cuts to
    /// a point the save's copy still reads: the cut reads the slot beside the
    /// copy and waits for nothing, and the take after it, given the slot of
    /// the point the cut dropped, leaves the copy that point's bytes. A cut
    /// that waited would never end under the hold, so it runs on a thread of
    /// its own with a bound.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_cut_to_a_point_its_copy_still_reads_waits_for_nothing() {
        use std::time::{Duration, Instant};
        let (at, row) = HELD;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let mut pos = DeviceBuffer::from_host(&stream, &vec![1u16; at * row]).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let (mut ckpt, hold, pending) = held_save((&ctx, &stream), &lane, (&mut pos, &mut rec));
        let rows = pending.parts().next().map(lands);
        let planned = ckpt.cut(8, at as u32);
        let (beside, back) = std::thread::scope(|s| {
            let cut = s.spawn(|| -> Result<Vec<f32>, GpuError> {
                ckpt.apply(&stream, &mut [&mut rec])?;
                Ok(rec.to_host_vec(&stream)?)
            });
            let from = Instant::now();
            while !cut.is_finished() && from.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let beside = cut.is_finished();
            if !beside {
                hold.open();
            }
            (beside, cut.join().expect("the cutting thread"))
        });
        let running = !pending.ready().expect("a query");
        let stored = rec.copy_from_host(&stream, &[2.0; 4]);
        let taken = ckpt.take(&stream, 12, &mut [&mut rec]);
        hold.open();
        let rows = rows.expect("a part").expect("a query");
        assert!(rows, "the rows waited for the points");
        planned.expect("a cut to a point");
        assert!(beside, "the cut waited for the copy of the point it reads");
        assert_eq!(back.expect("the cut"), [3.0; 4], "the point's stores");
        assert!(running, "the points were read under a held stream");
        stored.expect("the store of the next prompt");
        taken.expect("a take after the cut");
        assert_eq!(ckpt.points, [(8, 0), (12, 1)], "the dropped point's slot");
        let (state, _) = pending.into_state().expect("a landed copy");
        as_it_was(&state);
        let mut point = [0.0; 4];
        ckpt.stores_at(12, &mut point).expect("the taken point");
        assert_eq!(point, [2.0; 4], "the take's own bytes");
    }

    /// Two conversations end together: the second's rows are read off the card
    /// while the first's points are not copied yet, so its next request waits for
    /// no host copy of the other's. Both states land whole. Mutant: a copy that
    /// ends on the card's stream after the host's (`SaveLane::run`): the second's
    /// rows stand behind it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_copys_rows_wait_for_no_other_copys_points() {
        let (at, row) = HELD;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let ones = vec![1u16; at * row];
        let mut pos = DeviceBuffer::from_host(&stream, &ones).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let mut pos2 = DeviceBuffer::from_host(&stream, &ones).expect("a store");
        let mut rec2 = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let ckpt2 = pointed(&ctx);
        let (_ckpt, hold, first) = held_save((&ctx, &stream), &lane, (&mut pos, &mut rec));
        let second = begun(&stream, &lane, (&mut pos2, &mut rec2), &ckpt2);
        let rows = second.parts().next().map(lands);
        let running = [&first, &second].map(|p| !p.ready().expect("a query"));
        hold.open();
        let rows = rows.expect("a part").expect("a query");
        assert!(rows, "the rows waited for the other state's points");
        assert_eq!(running, [true; 2], "points read under a held stream");
        for pending in [first, second] {
            let (state, cost) = pending.into_state().expect("a landed copy");
            as_it_was(&state);
            assert!(cost.slot_ms < cost.copy_ms, "{cost:?}");
        }
    }

    /// A prompt call's takes are opened ahead of their stores and copied store by
    /// store ([`Checkpoints::open_take`], [`Checkpoints::copy`]): one given a
    /// slot a save's copy still reads is held back on the card, the calls waiting
    /// for nothing, and the saved state keeps the bytes of the point that stood
    /// there. Mutant: `Checkpoints::copy` without its `unread_on`: the state holds
    /// the other conversation's stores as its own points.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_an_open_take_leaves_a_copy_the_slot_it_reads() {
        let (at, row) = HELD;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let mut pos = DeviceBuffer::from_host(&stream, &vec![1u16; at * row]).expect("a store");
        let mut rec = DeviceBuffer::from_host(&stream, &[1.0f32; 4]).expect("a store");
        let (mut ckpt, hold, pending) = held_save((&ctx, &stream), &lane, (&mut pos, &mut rec));
        let rows = pending.parts().next().map(lands);
        let stored = rec.copy_from_host(&stream, &[2.0; 4]);
        // Another conversation: its takes are given the two slots in use.
        ckpt.clear();
        let mut taken = || -> Result<(), GpuError> {
            for at in [16, 20] {
                let open = ckpt.open_take(&stream, at, &mut [&mut rec])?;
                let mut open = open.ok_or(GpuError::state("the test", "a take to copy"))?;
                ckpt.copy(&stream, &mut open, 0, &rec)?;
                ckpt.seal(&stream, open)?;
            }
            Ok(())
        };
        let taken = taken();
        // Time for a copy nothing holds back to reach the slots.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let running = !pending.ready().expect("a query");
        hold.open();
        let rows = rows.expect("a part").expect("a query");
        assert!(rows, "the rows waited for the points");
        stored.expect("the store of the next prompt");
        taken.expect("the takes while the copy reads their slots");
        assert!(running, "the points were read under a held stream");
        let mut slots: Vec<_> = ckpt.points.iter().map(|&(_, slot)| slot).collect();
        slots.sort_unstable();
        assert_eq!(slots, [0, 1], "the slots the copy reads: {:?}", ckpt.points);
        let (state, _) = pending.into_state().expect("a landed copy");
        as_it_was(&state);
        for at in [16, 20] {
            let mut point = [0.0; 4];
            ckpt.stores_at(at, &mut point).expect("the taken point");
            assert_eq!(point, [2.0; 4], "the take's own bytes at {at}");
        }
    }

    /// A writer that keeps what it is given and the longest write it took.
    #[derive(Default)]
    struct Counting {
        data: Vec<u8>,
        longest: usize,
    }

    impl Write for Counting {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.data.extend_from_slice(b);
            self.longest = self.longest.max(b.len());
            Ok(b.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// What a save's lead writes before the state's own first byte.
    const LEAD: &[u8] = b"LEAD";

    /// The card chunks the streamed saves and restores of a state with f32
    /// stores run at: the owner's, one that cuts every store inside, and one
    /// value of the largest type.
    const CHUNKS: [usize; 4] = [bytes::CARD_CHUNK, 4096, 50, 4];

    /// The same for a state of u16 rows alone: the last chunk is one value.
    const ROW_CHUNKS: [usize; 4] = [bytes::CARD_CHUNK, 4096, 50, 2];

    /// Runs `f` with `m`'s positional stores of `n` positions lent, no
    /// recurrent store.
    fn lend_rows<R>(m: &mut Model, n: usize, f: impl FnOnce(&mut Lent<'_, '_, '_>) -> R) -> R {
        let Model {
            k, v, raw, pooled, ..
        } = m;
        let stride = CTX * H;
        let mut spans = [
            Spans::by_position(k, PLANES, stride, n, H).expect("spans"),
            Spans::by_position(v, PLANES, stride, n, H).expect("spans"),
            Spans::by_position(raw, 1, 0, n, RAW).expect("spans"),
            Spans::by_pool(pooled, 1, 0, n, (POOL, PV)).expect("spans"),
        ];
        let mut lent = Lent {
            positional: &mut spans,
            recurrent: &mut [],
        };
        f(&mut lent)
    }

    /// A save streamed from the card is the byte form of the held state of
    /// the same stores, whatever the card chunk, and no write to the stream is
    /// longer than the writer's buffer; refused by name, before the first
    /// byte, for a point whose slot holds no such position.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_streamed_save_is_the_held_states_bytes_at_every_card_chunk() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut src = source(&ctx, &stream);
        let at = || vec![(16, Val(7)), (32, Val(8))];
        let held = lend(&mut src, POS as usize, |lent, ckpt| {
            SeqState::save(&stream, who(), POS, lent, Val(9), at(), ckpt).expect("a save")
        });
        let oracle = put_bytes(&held).expect("the held state's bytes");
        for chunk in CHUNKS {
            let mut out = Counting::default();
            let points = at();
            let written = lend(&mut src, POS as usize, |lent, ckpt| {
                let mut w = Put::new(&mut out).with_card_chunk(chunk);
                let live = Live {
                    current: &Val(9),
                    points: &points,
                    ckpt,
                };
                SeqState::put_save(&mut w, &stream, &who(), POS, lent, live, |w| w.vals(LEAD))
                    .expect("streamed");
                w.flush().expect("flushed");
                w.bytes()
            });
            assert_eq!(out.data[..LEAD.len()], *LEAD, "card chunk {chunk} B");
            assert_eq!(out.data[LEAD.len()..], oracle, "card chunk {chunk} B");
            assert_eq!(
                written,
                (LEAD.len() + oracle.len()) as u64,
                "card chunk {chunk} B"
            );
            assert!(
                out.longest <= bytes::CHUNK,
                "a write of {} B at card chunk {chunk} B",
                out.longest
            );
        }
        let mut out = Counting::default();
        let nowhere = vec![(20, Val(1))];
        let first = lend(&mut src, POS as usize, |lent, ckpt| {
            let mut w = Put::new(&mut out);
            let live = Live {
                current: &Val(9),
                points: &nowhere,
                ckpt,
            };
            // A lead that wrote before the last refusal would show below.
            let r = SeqState::put_save(&mut w, &stream, &who(), POS, lent, live, |w| w.vals(LEAD));
            // The writer buffers: only a flushed byte reaches the stream.
            w.flush().expect("flushed");
            r
        });
        refused_with(first, "no checkpoint at position 20");
        assert!(
            out.data.is_empty(),
            "a refusal wrote {} bytes",
            out.data.len()
        );
    }

    /// A state with recurrent stores and points streams in onto another
    /// model's stores at every card chunk: the rows below the positions, the
    /// recurrent stores and the points are the source's, the rows past the
    /// positions untouched, the host values come back; refused by name,
    /// nothing written, for another layout and for checkpoints that already
    /// hold a point; a stream cut inside the points and one that goes on past
    /// the state are refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_state_with_recurrent_stores_streams_in_at_every_card_chunk() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut src = source(&ctx, &stream);
        let n = POS as usize;
        let held = lend(&mut src, n, |lent, ckpt| {
            let points = vec![(16, Val(7)), (32, Val(8))];
            SeqState::save(&stream, who(), POS, lent, Val(9), points, ckpt).expect("a save")
        });
        let oracle = put_bytes(&held).expect("the held state's bytes");
        let want = rows_below(&src, &stream, n);
        for chunk in CHUNKS {
            let mut dst = Model::new(&ctx, &stream, false);
            let mut input = oracle.as_slice();
            let mut r = Take::new(&mut input).with_card_chunk(chunk);
            let head = SeqState::<Val>::take_state_head(&mut r, &who()).expect("the head");
            assert_eq!(head.positions(), POS);
            assert_eq!(head.current().0, 9);
            let hosts: Vec<(u32, u32)> = head.points().iter().map(|(p, v)| (*p, v.0)).collect();
            assert_eq!(hosts, [(16, 7), (32, 8)]);
            lend(&mut dst, n, |lent, ckpt| {
                head.check(lent, ckpt).expect("the layout");
                head.take_arrays(&mut r, &stream, lent, ckpt)
                    .expect("the arrays");
            });
            r.end().expect("the stream ended where the state does");
            assert_eq!(rows_below(&dst, &stream, n), want, "card chunk {chunk} B");
            let k = dst.k.to_host_vec(&stream).expect("k");
            for p in 0..PLANES {
                assert!(
                    k[p * CTX * H + n * H..(p + 1) * CTX * H]
                        .iter()
                        .all(|&v| v == POISON),
                    "a row past the positions at card chunk {chunk} B"
                );
            }
            for (rec, len) in dst.rec.iter().zip(LENS) {
                let now = rec.to_host_vec(&stream).expect("rec");
                assert_eq!(now, vec![3.0; len], "card chunk {chunk} B");
            }
            assert_eq!(dst.ckpt.positions(), [16, 32], "card chunk {chunk} B");
            for (at, v) in [(16, 1.0f32), (32, 2.0)] {
                let stores: Vec<Vec<f32>> = dst
                    .ckpt
                    .point_stores(at)
                    .expect("a point")
                    .map(<[f32]>::to_vec)
                    .collect();
                assert_eq!(
                    stores,
                    [vec![v; LENS[0]], vec![v; LENS[1]]],
                    "the point at {at}, card chunk {chunk} B"
                );
            }
        }

        let mut dst = Model::new(&ctx, &stream, false);
        let mut input = oracle.as_slice();
        let mut r = Take::new(&mut input);
        let head = SeqState::<Val>::take_state_head(&mut r, &who()).expect("the head");
        let other = lend(&mut dst, n - 1, |lent, ckpt| head.check(lent, ckpt));
        let other = other.expect_err("another layout is refused");
        assert!(other.to_string().contains("positional runs"), "{other}");
        dst.fill_rec(&stream, 5.0);
        {
            let Model { rec, ckpt, .. } = &mut dst;
            let [r0, r1] = rec;
            ckpt.take(&stream, 16, &mut [r0, r1]).expect("a point");
        }
        let held_point = lend(&mut dst, n, |lent, ckpt| {
            head.take_arrays(&mut r, &stream, lent, ckpt)
        });
        refused_with(held_point, "restore onto an empty model");
        assert_eq!(
            rows_below(&dst, &stream, n),
            vec![POISON; want.len()],
            "a refusal moved no row"
        );
        assert_eq!(dst.rec[0].to_host_vec(&stream).expect("rec"), [5.0; 4]);

        let dst = &mut Model::new(&ctx, &stream, false);
        let cut = &oracle[..oracle.len() - 10];
        let mut input = cut;
        let mut r = Take::new(&mut input);
        let head = SeqState::<Val>::take_state_head(&mut r, &who()).expect("the head");
        let short = lend(dst, n, |lent, ckpt| {
            head.take_arrays(&mut r, &stream, lent, ckpt)
        });
        refused_with(short, "a short stream");

        let mut long = oracle.clone();
        long.push(0);
        let mut input = long.as_slice();
        let mut r = Take::new(&mut input);
        let head = SeqState::<Val>::take_state_head(&mut r, &who()).expect("the head");
        let dst = &mut Model::new(&ctx, &stream, false);
        lend(dst, n, |lent, ckpt| {
            head.take_arrays(&mut r, &stream, lent, ckpt)
        })
        .expect("the arrays");
        refused_with(r.end(), "trailing bytes past the state");
    }

    /// A state of rows alone streams out as the held state's bytes and in
    /// onto another model's stores at every card chunk: the rows below the
    /// positions are the source's, the rows past them untouched; refused by
    /// name, nothing written, for another layout; a stream cut inside the
    /// rows and one that goes on past the state are refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_state_of_rows_alone_streams_out_and_in_at_every_card_chunk() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut src = source(&ctx, &stream);
        let n = POS as usize;
        let held = lend_rows(&mut src, n, |lent| {
            SeqState::save_rows(&stream, who(), POS, lent).expect("a save")
        });
        let mut oracle = Vec::new();
        {
            let mut w = Put::new(&mut oracle);
            held.put(&mut w).expect("the held state's bytes");
            w.flush().expect("flushed");
        }
        let want = rows_below(&src, &stream, n);
        for chunk in ROW_CHUNKS {
            let mut out = Counting::default();
            lend_rows(&mut src, n, |lent| {
                let mut w = Put::new(&mut out).with_card_chunk(chunk);
                SeqState::put_save_rows(&mut w, &stream, &who(), POS, lent).expect("streamed");
                w.flush().expect("flushed");
            });
            assert_eq!(out.data, oracle, "card chunk {chunk} B");
            assert!(out.longest <= bytes::CHUNK, "a write of {} B", out.longest);

            let mut dst = Model::new(&ctx, &stream, false);
            let mut input = oracle.as_slice();
            let mut r = Take::new(&mut input).with_card_chunk(chunk);
            let head = SeqState::<()>::take_rows_head(&mut r, &who()).expect("the head");
            assert_eq!(head.positions(), POS);
            lend_rows(&mut dst, n, |lent| {
                head.check(lent).expect("the layout");
                head.take_rows(&mut r, &stream, lent).expect("the rows");
            });
            r.end().expect("the stream ended where the state does");
            assert_eq!(rows_below(&dst, &stream, n), want, "card chunk {chunk} B");
            let past = dst.k.to_host_vec(&stream).expect("k");
            assert!(
                past[n * H..CTX * H].iter().all(|&v| v == POISON),
                "a row past the positions at card chunk {chunk} B"
            );
        }

        let dst = &mut Model::new(&ctx, &stream, false);
        let mut input = oracle.as_slice();
        let mut r = Take::new(&mut input);
        let head = SeqState::<()>::take_rows_head(&mut r, &who()).expect("the head");
        let other = lend_rows(dst, n - 1, |lent| head.check(lent));
        let other = other.expect_err("another layout is refused");
        assert!(other.to_string().contains("positional runs"), "{other}");
        assert_eq!(
            rows_below(dst, &stream, n - 1),
            vec![POISON; rows_below(dst, &stream, n - 1).len()],
            "a refusal moved no row"
        );

        let cut = &oracle[..oracle.len() - 100];
        let mut input = cut;
        let mut r = Take::new(&mut input);
        let head = SeqState::<()>::take_rows_head(&mut r, &who()).expect("the head");
        let short = lend_rows(dst, n, |lent| head.take_rows(&mut r, &stream, lent));
        refused_with(short, "a short stream");

        let mut long = oracle.clone();
        long.push(0);
        let mut input = long.as_slice();
        let mut r = Take::new(&mut input);
        let head = SeqState::<()>::take_rows_head(&mut r, &who()).expect("the head");
        lend_rows(dst, n, |lent| head.take_rows(&mut r, &stream, lent)).expect("the rows");
        refused_with(r.end(), "trailing bytes past the state");
    }

    /// A prefix of `n` positions leaves the card as a load and a cut to its
    /// point leave it — every row below the point, the recurrent stores, the
    /// points the checkpoints hold, the host values — and moves the bytes of
    /// those positions only: a row past the point is still the poison.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_prefix_load_is_a_load_and_a_cut_and_moves_only_its_positions() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let (state, _, _) = both_saves(&ctx, &stream, &lane);
        // Asked 20 keeps the point 16; asked 35 the point 32; asked 40 all.
        for (asked, k, rec, cur, points) in [
            (20u32, 16u32, 1.0f32, 'p', vec![(16u32, 'p')]),
            (35, 32, 2.0, 'q', vec![(16, 'p'), (32, 'q')]),
            (40, 40, 3.0, 'c', vec![(16, 'p'), (32, 'q')]),
        ] {
            assert_eq!(state.keep_point(asked), k);
            let mut cut = Model::new(&ctx, &stream, false);
            lend(&mut cut, POS as usize, |lent, ckpt| {
                state.load(&stream, &who(), lent, ckpt).expect("a load");
                if k < POS {
                    ckpt.cut(k, POS).expect("a cut");
                    let [r0, r1] = &mut lent.recurrent else {
                        unreachable!()
                    };
                    ckpt.apply(&stream, &mut [r0, r1]).expect("its restore");
                }
            });
            let mut pre = Model::new(&ctx, &stream, false);
            let got = lend(&mut pre, POS as usize, |lent, ckpt| {
                let r = state
                    .load_prefix(&stream, &who(), lent, ckpt, asked)
                    .expect("a prefix load");
                (r.at, *r.current, r.points.to_vec(), r.bytes, r.calls)
            });
            assert_eq!((got.0, got.1, got.2), (k, cur, points), "asked {asked}");
            assert_eq!(got.3, bytes_of(k as usize), "the bytes of {k} positions");
            assert_eq!(got.4, 6, "one call a store");
            let n = k as usize;
            assert_eq!(
                rows_below(&pre, &stream, n),
                rows_below(&cut, &stream, n),
                "rows below {k}"
            );
            assert_eq!(
                rows_below(&pre, &stream, n),
                rows_below(&source(&ctx, &stream), &stream, n)
            );
            for (i, &len) in LENS.iter().enumerate() {
                let (a, b) = (
                    pre.rec[i].to_host_vec(&stream).expect("rec"),
                    cut.rec[i].to_host_vec(&stream).expect("rec"),
                );
                assert_eq!(a, b, "store {i} at {k}");
                assert_eq!(a, vec![rec; len]);
            }
            assert_eq!(pre.ckpt.positions(), cut.ckpt.positions(), "points at {k}");
            // Nothing past the point moved: the K plane's row k is the poison.
            if k < POS {
                let kb = pre.k.to_host_vec(&stream).expect("k");
                for p in 0..PLANES {
                    assert_eq!(
                        kb[p * CTX * H + n * H],
                        POISON,
                        "plane {p} row {k} uploaded"
                    );
                }
                let pooled = pre.pooled.to_host_vec(&stream).expect("pooled");
                assert_eq!(
                    pooled[n.div_ceil(POOL) * PV],
                    POISON,
                    "a pool past {k} uploaded"
                );
            }
        }
    }

    /// Refused by name, nothing copied: a prefix of no positions, a state
    /// whose store has no growth rule put back short, and a state that does
    /// not fit the staging pool.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_prefix_load_and_a_save_refuse_by_name() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 8 << 20).expect("a lane");
        let (state, _, _) = both_saves(&ctx, &stream, &lane);
        let mut m = Model::new(&ctx, &stream, false);
        let err = lend(&mut m, POS as usize, |lent, ckpt| {
            state
                .load_prefix(&stream, &who(), lent, ckpt, 10)
                .err()
                .expect("a prefix below the first point")
        });
        assert!(err.to_string().contains("a prefix of 0 positions"), "{err}");
        assert_eq!(
            rows_below(&m, &stream, 1),
            rows_below(&Model::new(&ctx, &stream, false), &stream, 1)
        );
        // A pool of 1 MiB cannot stage 64 MiB: no room, nothing enqueued.
        let small = SaveLane::new(&ctx, 1 << 20).expect("a lane");
        let mut src = source(&ctx, &stream);
        let short = lend(&mut src, POS as usize, |lent, ckpt| {
            let streams = Streams {
                lane: &small,
                engine: &stream,
                front: None,
            };
            SeqState::save_async(streams, who(), POS, lent, 'c', vec![(16, 'p')], ckpt)
                .expect("a save")
                .err()
        });
        let short = short.expect("a state past the pool is no save off the path");
        assert!(
            short.need > short.held && !short.fragmented(),
            "a state over the whole pool is full, not fragmented: {short:?}"
        );
    }

    /// A Qwen3-30B-shaped state (48 layers' K and V: 96 stores of 4 planes of
    /// 128 values a position, 1024 of 2048 positions) begins its copy in a
    /// call that returns while the copy still runs, takes one copy call a
    /// store, and moves the bytes of those positions; what the copy and the
    /// call cost, alone and beside the same bytes going the other way, is
    /// printed (an observation, not a timing: no lease holds the machine).
    /// `gate-gpu-lib` takes no card lock, so the two sets of stores are kept
    /// to a few hundred MiB of the card: a peer gate may hold most of it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_qwen3_shaped_state_begins_in_a_call_and_copies_in_one_call_a_store() {
        use std::time::Instant;
        const STORES: usize = 96;
        const HEAD: usize = 128;
        const MAX: usize = 2048;
        const AT: usize = 1024;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 256 << 20).expect("a lane");
        let stores = || -> Vec<DeviceBuffer<u16>> {
            (0..STORES)
                .map(|_| DeviceBuffer::zeroed(&stream, PLANES * MAX * HEAD).expect("a store"))
                .collect()
        };
        fn spans(bufs: &mut [DeviceBuffer<u16>]) -> Vec<Spans<'_>> {
            bufs.iter_mut()
                .map(|b| Spans::by_position(b, PLANES, MAX * HEAD, AT, HEAD).expect("spans"))
                .collect()
        }
        let mut from = stores();
        let mut from_spans = spans(&mut from);
        let mut rec = DeviceBuffer::<f32>::zeroed(&stream, 4).expect("a recurrent store");
        let ckpt = Checkpoints::new(&ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        let lent = Lent {
            positional: &mut from_spans,
            recurrent: &mut [&mut rec],
        };
        let at = |lent: &Lent<'_, '_, '_>| {
            let t = Instant::now();
            let streams = Streams {
                lane: &lane,
                engine: &stream,
                front: None,
            };
            let p = SeqState::save_async(streams, who(), AT as u32, lent, 'c', Vec::new(), &ckpt)
                .expect("a save off the path")
                .expect("staging room");
            (p, t.elapsed().as_secs_f64() * 1e3)
        };
        // The engine stream is held shut: the save's copies wait behind it, so
        // they are in flight when the call returns.
        let hold = hold::Hold::on(&stream).expect("a hold");
        let (pending, begin_ms) = at(&lent);
        let ready = pending.ready();
        hold.open();
        let in_flight = !ready.expect("a query");
        let (state, alone) = pending.into_state().expect("a landed copy");
        let want = (STORES * PLANES * AT * HEAD * 2 + 4 * 4) as u64;
        assert!(
            in_flight,
            "the copy had landed when its call returned ({begin_ms:.3} ms)"
        );
        assert_eq!((alone.calls, alone.bytes), (STORES as u64 + 1, want));
        assert_eq!(state.bytes() as u64, want);
        // The same bytes going back, alone, then with a save running beside it.
        let mut to = stores();
        let mut to_spans = spans(&mut to);
        let mut to_rec = DeviceBuffer::<f32>::zeroed(&stream, 4).expect("a recurrent store");
        let mut to_ckpt = Checkpoints::new(&ctx, vec![4], 1 << 20, 512).expect("checkpoints");
        let mut onto = Lent {
            positional: &mut to_spans,
            recurrent: &mut [&mut to_rec],
        };
        let up = |onto: &mut Lent<'_, '_, '_>, ckpt: &mut Checkpoints| {
            let t = Instant::now();
            state.load(&stream, &who(), onto, ckpt).expect("a load");
            t.elapsed().as_secs_f64() * 1e3
        };
        let up_alone = up(&mut onto, &mut to_ckpt);
        let (beside, _) = at(&lent);
        let up_beside = up(&mut onto, &mut to_ckpt);
        let (beside_state, down_beside) = beside.into_state().expect("a landed copy");
        // The pool holds the memory now: a save asks it for nothing, and its
        // call still returns while the copy runs.
        drop(beside_state);
        let hold = hold::Hold::on(&stream).expect("a hold");
        let (warm, begin_warm) = at(&lent);
        let warm_ready = warm.ready();
        hold.open();
        let warm_in_flight = !warm_ready.expect("a query");
        let (_, warm_cost) = warm.into_state().expect("a landed copy");
        assert!(
            warm_in_flight,
            "the copy had landed when its call returned ({begin_warm:.3} ms)"
        );
        assert_eq!(warm_cost.alloc_ms, 0.0, "the pool lent the memory it held");
        let gb = |ms: f64| want as f64 / ms / 1e6;
        eprintln!(
            "qwen3-shaped state {want} bytes, {} calls (plane by plane {}): begin {begin_ms:.3} ms \
             first, {begin_warm:.3} ms warm (pinned at load {:.1} ms); d2h alone {:.2} ms ({:.1} GB/s), h2d alone {up_alone:.2} ms ({:.1} GB/s); \
             together d2h {:.2} ms ({:.1} GB/s), h2d {up_beside:.2} ms ({:.1} GB/s)",
            alone.calls,
            STORES * PLANES + 1,
            lane.staging().stats().grown_ms,
            alone.copy_ms,
            gb(alone.copy_ms),
            gb(up_alone),
            down_beside.copy_ms,
            gb(down_beside.copy_ms),
            gb(up_beside),
        );
    }
    /// A save's host copy of a point runs on the lane, not in its call. With
    /// the engine stream held shut, the call returns while the point's bytes
    /// are not yet in the extent (a copy on the calling thread has written
    /// them by then), and within a bound derived from its enqueues: the one
    /// strip, the one recurrent store, the host function, six events made and
    /// recorded and three stream waits are eighteen driver calls of tens of
    /// microseconds at most, so the bound is a few ms, under what a core takes
    /// to copy 180 MiB even at its fastest. Until the copy has read the slot a
    /// point of another conversation adopted into it waits; the state then
    /// holds the bytes the save began on, whole.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_points_host_copy_runs_on_the_lane_and_its_slot_waits_for_it() {
        use std::time::Instant;
        const ONE: usize = 45 << 20;
        const AT: usize = 16;
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let lane = SaveLane::new(&ctx, 1 << 30).expect("a lane");
        let mut pos = DeviceBuffer::<u16>::zeroed(&stream, PLANES * 64 * 8).expect("a store");
        let mut spans = [Spans::by_position(&mut pos, PLANES, 64 * 8, AT, 8).expect("spans")];
        let mut rec = DeviceBuffer::<f32>::zeroed(&stream, ONE).expect("a recurrent store");
        let mut ckpt =
            Checkpoints::new(&ctx, vec![ONE], 2 * 4 * ONE as u64, 512).expect("checkpoints");
        ckpt.adopt(8, &vec![1.0f32; ONE]).expect("a point");
        let lent = Lent {
            positional: &mut spans,
            recurrent: &mut [&mut rec],
        };
        let mut nothing = Lent {
            positional: &mut [],
            recurrent: &mut [],
        };
        let mut empty =
            Checkpoints::new(&ctx, vec![ONE], 4 * ONE as u64, 512).expect("checkpoints");
        let hold = hold::Hold::on(&stream).expect("a hold");
        let t = Instant::now();
        let streams = Streams {
            lane: &lane,
            engine: &stream,
            front: None,
        };
        let pending =
            SeqState::save_async(streams, who(), AT as u32, &lent, 'c', vec![(8, 'p')], &ckpt)
                .expect("a save off the path")
                .expect("staging room");
        let begin_ms = t.elapsed().as_secs_f64() * 1e3;
        // What the held stream shows is read first and judged after it opens:
        // a failed assert with the stream shut would drop `pending`, whose
        // extent waits for a copy that cannot run.
        let Host::Staged(staged) = &pending.state.host else {
            hold.open();
            panic!("an async save is staged");
        };
        let point_still_zero = staged.recurrent()[ONE..].iter().all(|&v| v == 0.0);
        let ready = pending.ready();
        // A holder of the shared state is refused by name until the copy lands.
        let shared = pending.shared();
        let early = shared.load(&stream, &who(), &mut nothing, &mut empty);
        // Another conversation: the one slot in use is the first it is given.
        ckpt.clear();
        let other = vec![2.0f32; ONE];
        let (waited, adopted) = std::thread::scope(|s| {
            let adopt = s.spawn(|| ckpt.adopt(12, &other));
            std::thread::sleep(std::time::Duration::from_millis(50));
            let waited = !adopt.is_finished();
            hold.open();
            (waited, adopt.join().expect("the adopting thread"))
        });
        assert!(waited, "a slot was written under the point copy");
        adopted.expect("the slot is free once the copy has read it");
        assert!(begin_ms < 4.0, "the call took {begin_ms:.3} ms");
        assert!(
            point_still_zero,
            "the point's bytes were in the extent when the call returned ({begin_ms:.3} ms)"
        );
        assert!(!ready.expect("a query"), "the copy had landed");
        assert!(
            matches!(&early, Err(GpuError::Shape { detail, .. }) if detail.contains("still running")),
            "a state resumed while its copy ran: {:?}",
            early.err().map(|e| e.to_string())
        );
        let (state, cost) = pending.into_state().expect("a landed copy");
        assert_eq!(
            shared.landed.get().copied(),
            Some(cost),
            "the holder sees the landing"
        );
        assert!(
            state.host.recurrent()[ONE..].iter().all(|&v| v == 1.0),
            "the point's bytes did not arrive whole"
        );
        eprintln!(
            "point save: begin {begin_ms:.3} ms, copy {:.2} ms",
            cost.copy_ms
        );
    }
}
