//! The bulk prompt call's copy lane and card room, common to every family whose experts do not
//! fit the card: whole layers' off-card experts copied one layer ahead of the card into segments
//! of borrowed room, for a body that runs a prompt as large chunks, layer by layer.
//!
//! **Why whole layers.** With a chunk of thousands of tokens nearly every expert of a layer is
//! routed, so the copies need no routes: the lane starts a layer's copies before the card
//! reaches it, and the card's work on one layer hides the next one's copies. The prompt's wall is
//! then the larger of the lane's bytes and the card's work, not their sum.
//!
//! **The lane.** An expert's bytes go from its source ([`SwapSource::stage_expert`]) into pinned
//! staging on [`BulkCfg::fill_threads`] threads and to the card on the lane's own copy stream.
//! The staging is a ring of [`BulkCfg::groups`] groups of [`BulkCfg::group`] experts; a group is
//! one 2-D copy a part, behind the group's *staged* word, and writes its *drained* word after
//! itself, which the threads that refill the group wait for. The calling thread only enqueues, so
//! it never waits for a copy.
//!
//! **A segment** ([`Segment`]) holds one layer's experts as a stack a part, expert `i` of the
//! copy's id list at place `i`. Two events order it on the streams: the copy stream records
//! *landed* after a layer's last copy, which the reading stream waits for ([`BulkLane::wait`]),
//! and the reading stream records *read* after its last launch over the segment
//! ([`BulkLane::release`]), which the next copy into it waits for.
//!
//! **No wait without a bound, no cycle.** The copy stream waits for a staged word, which a fill
//! thread writes whatever its staging came to (a failure is recorded first and returned by
//! [`BulkLane::check`]); a fill thread waits for a drained word of an earlier group, within
//! [`BulkCfg::deadline`]; the copy stream waits for a *read* event only of a call already
//! enqueued, and at a loan's way back for copies beside the reading stream ([`BulkLane::beside`])
//! that are enqueued too. A drop joins the threads, lets every waiting copy through and drains the
//! stream.
//!
//! **Pages the host does not hold.** A plan may leave experts to the file's mapping, where a fill
//! thread that meets an absent page sleeps for a read of its own, a read-around at a time, and the
//! link waits behind it. A caller that knows a layer is coming asks for its pages first
//! ([`BulkLane::read_ahead`]): one thread queues what is absent, at the drive's own depth, while the
//! layers before are copied. What the fills still waited is [`BulkStats::asleep_us`].
//!
//! **A copy that fails** lands all the same, as whatever bytes its staging held, and the card runs
//! the layer on them: the calling thread is ahead of both, so [`BulkLane::copy`]'s own check knows
//! only of failures recorded by then, never of its layer's last. What has landed has its failure
//! recorded, so the caller asks again where it has waited for the reading stream anyway: before it
//! reads what a layer's launches wrote ([`BulkLane::behind`]; the split of a layer's experts does),
//! and at a pass's end, before the pass's result or a fault it raised counts
//! ([`BulkLane::end_pass`]). Neither waits for anything more unless a copy failed. A caller that has
//! waited for nothing ends its call by [`BulkLane::end_call`], which waits for the copies itself.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cuda_core::vmm::PhysicalAllocation;
use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, sys};
use runtime::loan::{Owed, Unsettled};
use runtime::span::{PartOf, Places, TailPage, tail_bytes, tail_pages, tail_room};

use super::nvtier::DirectScratch;
use super::page_hint::{self, HintCounts, Hinter};
use super::swap::{SlotState, SwapMachine, SwapSource};
use crate::graph::{MappedHost, cu, mem_batch, op_wait_geq, op_write};
use crate::room::StackRoom;
use crate::room::alias::{Alias, Lease};
use crate::weights::Weights;
use crate::{Gpu, GpuError};

/// Bytes between two words of the lane's word page: a cache line each.
const WORD_STRIDE: usize = 64;

/// Alignment of a stack inside a segment and of a view of the room: past every kernel's operand
/// alignment, and a cache line pair.
const ALIGN: usize = 256;

/// The lane's sizes.
#[derive(Clone, Copy, Debug)]
pub struct BulkCfg {
    /// Experts a staging group holds: one copy a part moves them.
    pub group: usize,
    /// Groups the staging holds at once.
    pub groups: usize,
    /// Threads that fill the staging.
    pub fill_threads: usize,
    /// How long any host wait of the lane may take before it is a named error. A wait for the
    /// copies to land starts it again while the threads stage experts: a slow disk is slow.
    pub deadline: Duration,
    /// A gate's: a thread waits this long before each expert it stages, so that the reader outruns
    /// the copies and a read that does not wait for them shows. Zero in every load that serves.
    pub pace: Duration,
}

impl Default for BulkCfg {
    /// Groups of 16 experts, six of them (321 MB at Mistral 5's 3.34 MB an expert), six threads:
    /// a copy of ~2 ms a group keeps the stream's queue short, and the threads' copies together
    /// pass the link's rate [derived: ~10 GB/s a thread against 27.9].
    fn default() -> BulkCfg {
        BulkCfg {
            group: 16,
            groups: 6,
            fill_threads: 6,
            deadline: Duration::from_secs(30),
            pace: Duration::ZERO,
        }
    }
}

/// A group's use of one staging slot: the last of its experts staged publishes the word.
struct Group {
    slot: usize,
    ticket: u32,
    left: AtomicUsize,
}

impl Group {
    /// One expert of the group is staged, or has `failed`: the failure is recorded, then the last
    /// expert's thread publishes the group's word (`publish`). In that order, so whoever has seen
    /// the word, or a copy behind it, finds the failure.
    fn done(&self, failures: &Failures, failed: Option<(usize, String)>, publish: impl FnOnce()) {
        if let Some((layer, why)) = failed {
            failures.record(layer, why);
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            publish();
        }
    }
}

/// The staging failures no end of a pass or a call ([`BulkLane::end_pass`], [`BulkLane::end_call`]) and
/// no [`BulkLane::take_failure`] has taken: what the first said, and the lowest layer of a copy that
/// failed.
#[derive(Default)]
struct Failures(Mutex<Option<(usize, String)>>);

impl Failures {
    fn lock(&self) -> MutexGuard<'_, Option<(usize, String)>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn record(&self, layer: usize, why: String) {
        let mut f = self.lock();
        match f.as_mut() {
            Some((lowest, _)) => *lowest = layer.min(*lowest),
            None => *f = Some((layer, why)),
        }
    }

    fn check(&self) -> Result<(), GpuError> {
        match self.lock().as_ref() {
            Some((_, why)) => Err(GpuError::protocol("BulkLane", why.clone())),
            None => Ok(()),
        }
    }

    fn take(&self) -> Option<GpuError> {
        let (_, why) = self.lock().take()?;
        Some(GpuError::protocol("BulkLane", why))
    }

    /// `wait`, then the failure among the copies it waited behind.
    fn behind(&self, wait: impl FnOnce() -> Result<(), GpuError>) -> Result<(), GpuError> {
        wait()?;
        self.check()
    }

    /// Whether a failure is the error of a pass that came to `e`: one is recorded, and `e` is no
    /// fault of a layer below every copy that failed, which no such copy's bytes raised.
    fn outrank(&self, e: Option<&GpuError>) -> bool {
        let Some((lowest, _)) = *self.lock() else {
            return false;
        };
        !matches!(e, Some(GpuError::Fault { fault, .. }) if (fault.layer as usize) < lowest)
    }

    /// Take the failure as the error of a pass that came to `e`, which it names behind its own words.
    fn take_over(&self, e: Option<&GpuError>) -> Option<GpuError> {
        let (_, mut why) = self.lock().take()?;
        let others = e.map_or_else(Vec::new, |e| others(&why, e));
        if !others.is_empty() {
            why = format!("{why}; behind it the pass came to: {}", others.join("; "));
        }
        Some(GpuError::protocol("BulkLane", why))
    }

    /// What a call that came to `ran` ends in: `land` waits for its copies to have landed, and `end`
    /// picks the call's error where one of them failed, which is taken whatever `end` picked. `ran` as
    /// it is where none did. Copies that did not land are the error, `ran`'s own beside theirs, and a
    /// failure among them stays.
    fn end_call<T>(
        &self,
        ran: Result<T, GpuError>,
        land: impl FnOnce() -> Result<(), GpuError>,
        end: impl FnOnce(Result<T, GpuError>) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        if let Err(late) = land() {
            return Err(match ran {
                Ok(_) => late,
                Err(e) => GpuError::protocol(
                    "BulkLane",
                    format!("the call failed ({e}), and its copies did not land ({late})"),
                ),
            });
        }
        if self.check().is_ok() {
            return ran;
        }
        let ran = end(ran);
        self.take();
        ran
    }
}

/// What `e` says beside the failure `why`: a fault in its own words, then any error that is not
/// that failure again.
fn others(why: &str, e: &GpuError) -> Vec<String> {
    match e {
        GpuError::Fault {
            what,
            fault,
            behind,
        } => {
            let mut said = vec![GpuError::fault(what, *fault).to_string()];
            said.extend(behind.iter().flat_map(|e| others(why, e)));
            said
        }
        e => {
            let said = e.to_string();
            if said.contains(why) {
                Vec::new()
            } else {
                vec![said]
            }
        }
    }
}

/// The copies of one layer, all failing when a gate says so ([`BulkLane::hold_failures`]): each
/// staging waits for [`HeldFailure::release`], so the failure is recorded after every copy queued
/// before it, and what lands is no number.
pub struct HeldFailure {
    /// The first layer whose copies it takes.
    from: usize,
    /// The layer it took; `usize::MAX` before.
    layer: AtomicUsize,
    released: AtomicBool,
    /// The passes ended with no failure of theirs since ([`BulkLane::end_pass`]).
    ended: AtomicUsize,
}

impl HeldFailure {
    fn new(from: usize) -> HeldFailure {
        HeldFailure {
            from,
            layer: AtomicUsize::new(usize::MAX),
            released: AtomicBool::new(false),
            ended: AtomicUsize::new(0),
        }
    }

    /// The layer whose copies fail, once the first of them is queued.
    #[must_use]
    pub fn layer(&self) -> Option<usize> {
        Some(self.layer.load(Ordering::Acquire)).filter(|&l| l != usize::MAX)
    }

    /// The passes that asked for a failure at their end and found none ([`BulkLane::end_pass`]): none of
    /// them finds the one released behind this reading.
    #[must_use]
    pub fn ended(&self) -> usize {
        self.ended.load(Ordering::Acquire)
    }

    /// Let the held copies fail; no later copy is held.
    pub fn release(&self) {
        self.released.store(true, Ordering::Release);
    }

    /// Whether a copy of `layer`, queued now, is one of them.
    fn takes(&self, layer: usize) -> bool {
        if self.released.load(Ordering::Acquire) {
            return false;
        }
        if self.layer().is_none() && layer >= self.from {
            self.layer.store(layer, Ordering::Release);
        }
        self.layer() == Some(layer)
    }

    /// Wait for the release: `Ok(false)` when `stop` comes first, a named error `within` that long.
    fn wait(&self, stop: &AtomicBool, within: Duration) -> Result<bool, GpuError> {
        let t0 = Instant::now();
        while !self.released.load(Ordering::Acquire) {
            if stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            if t0.elapsed() > within {
                return Err(GpuError::protocol(
                    "BulkLane",
                    format!("a gate's held failure: not released in {within:?}"),
                ));
            }
            std::thread::sleep(Duration::from_micros(20));
        }
        Ok(true)
    }
}

/// One expert to stage.
struct Job {
    layer: usize,
    id: u32,
    /// Its place in the group.
    at: usize,
    group: Arc<Group>,
    /// It fails, once released.
    held: Option<Arc<HeldFailure>>,
}

struct Shared {
    source: Arc<dyn SwapSource>,
    staging: MappedHost,
    /// Bytes an expert takes in the staging: the widest layer's parts.
    expert_bytes: usize,
    cfg: BulkCfg,
    /// Per staging slot the staged ticket at `2k` and the drained one at `2k + 1`.
    words: MappedHost,
    stop: AtomicBool,
    failures: Failures,
    /// The next expert staged counts as failed ([`BulkLane::fail_next_copy`]).
    plant: AtomicBool,
    /// Microseconds the threads spent staging, and the experts they staged.
    fill_us: AtomicU64,
    asleep_us: AtomicU64,
    filled: AtomicU64,
}

impl Shared {
    fn word(&self, i: usize) -> &AtomicU32 {
        self.words
            .atomic_u32(i * WORD_STRIDE)
            .expect("the lane's words hold two a staging slot")
    }

    fn staged(&self, slot: usize) -> &AtomicU32 {
        self.word(2 * slot)
    }

    fn drained(&self, slot: usize) -> &AtomicU32 {
        self.word(2 * slot + 1)
    }

    /// Wait for the slot's last copy to have drained: `Ok(false)` when the lane stops first.
    fn wait_drained(&self, slot: usize, ticket: u32) -> Result<bool, GpuError> {
        let t0 = Instant::now();
        let mut spins = 0u32;
        while self.drained(slot).load(Ordering::Acquire) < ticket {
            if self.stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            if t0.elapsed() > self.cfg.deadline {
                return Err(GpuError::protocol(
                    "BulkLane",
                    format!(
                        "a staging group's last copy: not drained in {:?}",
                        self.cfg.deadline
                    ),
                ));
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::sleep(Duration::from_micros(20));
            }
        }
        Ok(true)
    }

    fn serve(&self, job: &Job, scratch: &mut DirectScratch) -> Result<bool, GpuError> {
        if !self.wait_drained(job.group.slot, job.group.ticket - 1)? {
            return Ok(false);
        }
        if self.plant.swap(false, Ordering::AcqRel) {
            return Err(GpuError::state(
                "BulkLane",
                "the expert's bytes (a gate's planted failure)",
            ));
        }
        let t0 = Instant::now();
        let total: usize = self.source.part_bytes(job.layer).iter().sum();
        if total > self.expert_bytes || job.at >= self.cfg.group {
            return Err(GpuError::shape(
                "BulkLane",
                format!(
                    "layer {} expert {} at place {}: {total} bytes in groups of {} experts of {}",
                    job.layer, job.id, job.at, self.cfg.group, self.expert_bytes
                ),
            ));
        }
        let at = (job.group.slot * self.cfg.group + job.at) * self.expert_bytes;
        // SAFETY: the span lies inside the staging page (checked above, the slot below the ring's
        // groups); no copy reads it until the group's staged word, which waits for this job, and
        // no other job holds this place of this ticket.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.staging.host_at(at), total) };
        if let Some(held) = &job.held {
            if !held.wait(&self.stop, self.cfg.deadline)? {
                return Ok(false);
            }
            // Of what a read that broke off can leave, the bytes no kernel takes for an expert.
            dst.fill(0xff);
            return Err(GpuError::state(
                "BulkLane",
                "the expert's bytes (a gate's planted failure, held)",
            ));
        }
        if !self.cfg.pace.is_zero() {
            std::thread::sleep(self.cfg.pace);
        }
        let ran = os::thread_cpu();
        self.source.stage_expert(job.layer, job.id, dst, scratch)?;
        let wall = t0.elapsed();
        let us = |d: Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        self.fill_us.fetch_add(us(wall), Ordering::Relaxed);
        if let (Some(from), Some(to)) = (ran, os::thread_cpu()) {
            let asleep = wall.saturating_sub(to.saturating_sub(from));
            self.asleep_us.fetch_add(us(asleep), Ordering::Relaxed);
        }
        self.filled.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn run(&self, jobs: &Mutex<mpsc::Receiver<Job>>) {
        let mut scratch = DirectScratch::default();
        loop {
            let Ok(job) = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv() else {
                return;
            };
            let why = match catch_unwind(AssertUnwindSafe(|| self.serve(&job, &mut scratch))) {
                Ok(Ok(true)) => None,
                Ok(Ok(false)) => return,
                Ok(Err(e)) => Some(e.to_string()),
                Err(_) => Some("the fill thread panicked".to_string()),
            };
            let failed = why.map(|why| {
                let why = format!("staging layer {} expert {}: {why}", job.layer, job.id);
                (job.layer, why)
            });
            job.group.done(&self.failures, failed, || {
                self.staged(job.group.slot)
                    .fetch_max(job.group.ticket, Ordering::AcqRel);
            });
        }
    }
}

/// One layer's experts at a time in borrowed card room (module doc).
pub struct Segment {
    /// The segment's bytes as words: the caller's room, a view that frees nothing.
    room: DeviceBuffer<u32>,
    landed: CudaEvent,
    read: CudaEvent,
    /// Whether a reader's event is recorded: the next copy waits for it.
    read_set: bool,
    /// The copy the segment holds: its layer, its experts and each part's first byte.
    holds: Option<(usize, usize, Vec<usize>)>,
}

impl Segment {
    /// A segment over `room`. Load-time, and V4.1's first call.
    pub fn new(ctx: &Arc<CudaContext>, room: DeviceBuffer<u32>) -> Result<Segment, GpuError> {
        Ok(Segment {
            room,
            landed: ctx.new_event_with_flags(None)?,
            read: ctx.new_event_with_flags(None)?,
            read_set: false,
            holds: None,
        })
    }

    /// Bytes a stack a part of `n` experts of `parts` takes.
    #[must_use]
    pub fn bytes_of(parts: &[usize], n: usize) -> usize {
        parts.iter().map(|b| (b * n).next_multiple_of(ALIGN)).sum()
    }

    /// The first word and the words of part `part`'s stack of the copy the segment holds of
    /// `layer`; refused by name when it holds another layer's or none.
    pub fn stack(&self, layer: usize, part: usize) -> Result<StackView<'_>, GpuError> {
        const WHAT: &str = "Segment::stack";
        let (l, n, at) = self
            .holds
            .as_ref()
            .ok_or_else(|| GpuError::state(WHAT, "a copy into the segment (BulkLane::copy)"))?;
        if *l != layer || part + 1 >= at.len() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "part {part} of layer {layer}: the segment holds {n} experts of layer {l} in \
                     {} parts",
                    at.len() - 1
                ),
            ));
        }
        let words = (at[part + 1] - at[part]) / 4;
        crate::tensor::Window::<u32>::of(&self.room, at[part], words)
    }
}

/// Segments taken in turn: copies go in and are read in one order, so the copies run ahead of the
/// readers by as many segments as the ring holds.
pub struct Ring {
    segs: Vec<Segment>,
    put: usize,
    took: usize,
}

impl Ring {
    /// A ring of `segs`, whose first copies follow `stream`'s work so far, which may still use
    /// their memory.
    pub fn new(
        lane: &BulkLane,
        stream: &CudaStream,
        mut segs: Vec<Segment>,
    ) -> Result<Ring, GpuError> {
        for s in &mut segs {
            lane.release(s, stream)?;
        }
        Ok(Ring {
            segs,
            put: 0,
            took: 0,
        })
    }

    /// Whether a segment is free for the next copy.
    #[must_use]
    pub fn free(&self) -> bool {
        self.put - self.took < self.segs.len()
    }

    /// Queue the copies of `layer`'s experts `ids` into the next segment ([`BulkLane::copy`]).
    /// Refused by name with no segment free ([`Ring::free`]).
    pub fn push(&mut self, lane: &mut BulkLane, layer: usize, ids: &[u32]) -> Result<(), GpuError> {
        if !self.free() {
            return Err(GpuError::state(
                "Ring::push",
                "a segment its readers are done with",
            ));
        }
        let at = self.put % self.segs.len();
        lane.copy(&mut self.segs[at], layer, ids)?;
        self.put += 1;
        Ok(())
    }

    /// The next segment laid out for `n` places of `layer`, `ids` on their way to the first
    /// ([`BulkLane::lay`], [`BulkLane::fill`]). Refused by name with no segment free.
    pub fn lay(
        &mut self,
        lane: &mut BulkLane,
        (layer, n): (usize, usize),
        ids: &[u32],
    ) -> Result<(), GpuError> {
        if !self.free() {
            return Err(GpuError::state(
                "Ring::lay",
                "a segment its readers are done with",
            ));
        }
        let at = self.put % self.segs.len();
        lane.lay(&mut self.segs[at], layer, n)?;
        lane.fill(&mut self.segs[at], layer, 0, ids)?;
        self.put += 1;
        Ok(())
    }

    /// Queue the copies of `layer`'s experts `ids` into the places from `from` on of
    /// [`Ring::front`] ([`BulkLane::fill`]).
    pub fn fill(
        &mut self,
        lane: &mut BulkLane,
        (layer, from): (usize, usize),
        ids: &[u32],
    ) -> Result<(), GpuError> {
        self.front()?;
        let at = self.took % self.segs.len();
        lane.fill(&mut self.segs[at], layer, from, ids)
    }

    /// The oldest copy no [`Ring::pop`] has ended. Refused by name when there is none.
    pub fn front(&self) -> Result<&Segment, GpuError> {
        if self.put == self.took {
            return Err(GpuError::state(
                "Ring::front",
                "a copy into the ring (Ring::push)",
            ));
        }
        Ok(&self.segs[self.took % self.segs.len()])
    }

    /// Every launch on `stream` that reads [`Ring::front`] is enqueued: its segment takes the next
    /// copy behind them.
    pub fn pop(&mut self, lane: &BulkLane, stream: &CudaStream) -> Result<(), GpuError> {
        self.front()?;
        let at = self.took % self.segs.len();
        lane.release(&mut self.segs[at], stream)?;
        self.took += 1;
        Ok(())
    }
}

/// A part's stack in a segment.
pub type StackView<'a> = crate::tensor::Window<'a, u32>;

/// What the lane did since its last reading ([`BulkLane::take_stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct BulkStats {
    /// Experts and bytes copied.
    pub experts: u64,
    pub bytes: u64,
    /// The fill threads' time inside the sources, summed over the threads, and how much of it they
    /// were off the CPU: the wait for pages the host did not hold (0 where the platform's thread
    /// clock is not read).
    pub fill_us: u64,
    pub asleep_us: u64,
    /// What the read-ahead asked the drive for and what it found resident.
    pub ahead: HintCounts,
    /// What fitting the lent span cost ([`BulkHost::take_stats`]); 0 from the lane.
    pub maps: LoanMaps,
}

impl std::fmt::Display for BulkStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gb = |b: u64| b as f64 / 1e9;
        write!(
            f,
            "{} experts copied ({:.2} GB; {:.1} ms of fill summed over the lane's threads, {:.1} ms \
             of it asleep for the file's pages), {:.2} GB read ahead of {:.2} GB looked at",
            self.experts,
            gb(self.bytes),
            self.fill_us as f64 / 1e3,
            self.asleep_us as f64 / 1e3,
            gb(self.ahead.queued),
            gb(self.ahead.queued + self.ahead.resident),
        )?;
        for (n, what) in [
            (self.ahead.dropped, "layers' passed over"),
            (self.ahead.failed, "failed"),
        ] {
            if n > 0 {
                write!(f, ", {n} {what}")?;
            }
        }
        Ok(())
    }
}

/// The thread that reads ahead, and its counts at the last reading of the lane's.
struct Ahead {
    thread: Hinter,
    seen: HintCounts,
}

/// The lane (module doc).
pub struct BulkLane {
    shared: Arc<Shared>,
    tx: Option<mpsc::Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
    copy: Arc<CudaStream>,
    /// Groups issued since the load.
    issued: u64,
    stats: BulkStats,
    /// The thread that reads ahead; `None` where the advice is not measured
    /// ([`page_hint::STEP_HINT_DEFAULT`]).
    ahead: Option<Box<Ahead>>,
    /// The copies a gate has failing ([`BulkLane::hold_failures`]).
    held: Option<Arc<HeldFailure>>,
    /// The streams that copy between a call's room and the host ([`BulkLane::beside`]), each with the
    /// event the copy stream waits for at a loan's way back.
    beside: Vec<(Arc<CudaStream>, CudaEvent)>,
}

impl BulkLane {
    /// The lane over `source`, whose map has `layers` layers: the staging, the threads and the
    /// copy stream. Load-time, and V4.1's first call. Refused by name: sizes of zero, a source with no layer to
    /// stream.
    pub fn new(
        ctx: &Arc<CudaContext>,
        source: Arc<dyn SwapSource>,
        layers: usize,
        cfg: BulkCfg,
    ) -> Result<BulkLane, GpuError> {
        const WHAT: &str = "BulkLane::new";
        let expert_bytes = (0..layers)
            .map(|l| source.part_bytes(l).iter().sum::<usize>())
            .max()
            .unwrap_or(0);
        if cfg.group == 0 || cfg.groups < 2 || cfg.fill_threads == 0 || expert_bytes == 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} experts a group, {} groups, {} fill threads, {expert_bytes} bytes an \
                     expert: a group and a thread or more, two groups, a layer with experts",
                    cfg.group, cfg.groups, cfg.fill_threads
                ),
            ));
        }
        let shared = Arc::new(Shared {
            source,
            staging: MappedHost::new(
                ctx,
                cfg.groups * cfg.group * expert_bytes,
                "cuMemHostAlloc (bulk staging)",
            )?,
            expert_bytes,
            cfg,
            words: MappedHost::new(
                ctx,
                2 * cfg.groups * WORD_STRIDE,
                "cuMemHostAlloc (bulk words)",
            )?,
            stop: AtomicBool::new(false),
            failures: Failures::default(),
            plant: AtomicBool::new(false),
            fill_us: AtomicU64::new(0),
            asleep_us: AtomicU64::new(0),
            filled: AtomicU64::new(0),
        });
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let copy = crate::role_stream(ctx, crate::StreamRole::Background)?;
        let mut lane = BulkLane {
            shared,
            tx: Some(tx),
            threads: Vec::with_capacity(cfg.fill_threads),
            copy,
            issued: 0,
            stats: BulkStats::default(),
            ahead: None,
            held: None,
            beside: Vec::new(),
        };
        if page_hint::STEP_HINT_DEFAULT {
            lane.ahead = Some(Box::new(Ahead {
                thread: Hinter::start("bulk-ahead")?,
                seen: HintCounts::default(),
            }));
        }
        for t in 0..cfg.fill_threads {
            let place = match threads::built().and_then(|p| p.worker_cpu(t)) {
                Some(c) => threads::helper::Placement::Sibling(c),
                None => threads::helper::Placement::Float,
            };
            let (shared, jobs) = (Arc::clone(&lane.shared), Arc::clone(&rx));
            let (h, _) =
                threads::helper::spawn_helper("bulk-fill", place, move || shared.run(&jobs))
                    .map_err(|e| GpuError::plan("BulkLane::new: a fill thread", e))?;
            lane.threads.push(h);
        }
        Ok(lane)
    }

    /// `stream`, not the one that reads the segments, copies between the calls' room and the host: a
    /// loan's way back waits for what a call left on it ([`BulkHost::give_back`]). Named again, it is
    /// known already. Load-time, and V4.1's first call.
    pub fn beside(&mut self, stream: &Arc<CudaStream>) -> Result<(), GpuError> {
        // One that nobody else holds was a share's that is gone, which drained it at its drop.
        self.beside.retain(|(s, _)| Arc::strong_count(s) > 1);
        if !self.beside.iter().any(|(s, _)| Arc::ptr_eq(s, stream)) {
            let passed = stream.context().new_event_with_flags(None)?;
            self.beside.push((Arc::clone(stream), passed));
        }
        Ok(())
    }

    /// The copy stream's next work runs behind the copies on their way beside the reading stream
    /// ([`BulkLane::beside`]). Nothing waits longer for it behind a call that succeeded: the host has waited
    /// for every copy out of the room, so that stream has run dry and costs a query, and the reading stream
    /// has waited for every copy into it, which the way back follows already.
    fn wait_beside(&self) -> Result<(), GpuError> {
        for (stream, passed) in &self.beside {
            if !stream.query()? {
                passed.record(stream)?;
                self.copy.wait(passed)?;
            }
        }
        Ok(())
    }

    /// The bytes one expert of `layer` takes in each part.
    #[must_use]
    pub fn part_bytes(&self, layer: usize) -> &[usize] {
        self.shared.source.part_bytes(layer)
    }

    /// Whether every expert of `ids` in `layer` can be streamed: none is paged on the drive, whose
    /// reads the lane's rate does not hold.
    #[must_use]
    pub fn streams(&self, layer: usize, ids: &[u32]) -> bool {
        !ids.iter().any(|&id| self.shared.source.paged(layer, id))
    }

    /// The device bytes the lane holds beside the caller's room: none. Its host bytes are the
    /// staging's.
    #[must_use]
    pub fn staging_bytes(&self) -> usize {
        self.shared.staging.bytes()
    }

    /// Queue the copies of `layer`'s experts `ids` into `seg`, behind the segment's last reader:
    /// expert `ids[i]` at place `i` of each part's stack. Nothing for an empty list. Refused by
    /// name: more experts than the segment holds. Asynchronous: the calling thread waits for
    /// nothing.
    pub fn copy(&mut self, seg: &mut Segment, layer: usize, ids: &[u32]) -> Result<(), GpuError> {
        self.lay(seg, layer, ids.len())?;
        self.fill(seg, layer, 0, ids)
    }

    /// Give `seg` to `layer`, behind the segment's last reader: a stack of `n` places a part, which
    /// [`BulkLane::fill`] fills. Refused by name: more places than the segment holds.
    pub fn lay(&self, seg: &mut Segment, layer: usize, n: usize) -> Result<(), GpuError> {
        const WHAT: &str = "BulkLane::lay";
        self.check()?;
        let parts = self.shared.source.part_bytes(layer);
        let need = Segment::bytes_of(parts, n);
        if parts.is_empty() || need > seg.room.num_bytes() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{n} experts of layer {layer} in {} parts take {need} bytes; the segment holds \
                     {}",
                    parts.len(),
                    seg.room.num_bytes()
                ),
            ));
        }
        let mut at = vec![0usize];
        for b in parts {
            at.push(at[at.len() - 1] + (b * n).next_multiple_of(ALIGN));
        }
        if std::mem::take(&mut seg.read_set) {
            self.copy.wait(&seg.read)?;
        }
        seg.holds = Some((layer, n, at));
        Ok(())
    }

    /// Queue the copies of `layer`'s experts `ids` into the places from `from` on of the stacks
    /// [`BulkLane::lay`] gave the layer: a wait for the segment ([`BulkLane::wait`]) covers the
    /// fills before it. Refused by name: another layer's segment, places past its stacks.
    pub fn fill(
        &mut self,
        seg: &mut Segment,
        layer: usize,
        from: usize,
        ids: &[u32],
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkLane::fill";
        self.check()?;
        let at = match &seg.holds {
            Some((l, n, at)) if *l == layer && from + ids.len() <= *n => at,
            held => {
                let held = held.as_ref().map(|h| (h.0, h.1));
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{} experts of layer {layer} from place {from} on; the segment holds (layer, \
                         places) {held:?}",
                        ids.len()
                    ),
                ));
            }
        };
        let parts = self.shared.source.part_bytes(layer).to_vec();
        let base = seg.room.cu_deviceptr();
        let to: Vec<sys::CUdeviceptr> = at
            .iter()
            .zip(&parts)
            .map(|(&o, &b)| base + (o + from * b) as u64)
            .collect();
        // SAFETY: part `p`'s rows lie in its stack inside the segment (checked here and in `lay`),
        // which no reader holds past the event waited for there.
        unsafe { self.groups(layer, ids, &parts, &to)? };
        Ok(seg.landed.record(&self.copy)?)
    }

    /// Queue `layer`'s experts `ids`, expert `ids[i]`'s part `p` to `to[p] + i · parts[p]`, a
    /// staging group at a time.
    ///
    /// # Safety
    /// Every destination row is card memory that no work outside the copy stream's order uses until
    /// the copies have landed.
    unsafe fn groups(
        &mut self,
        layer: usize,
        ids: &[u32],
        parts: &[usize],
        to: &[sys::CUdeviceptr],
    ) -> Result<(), GpuError> {
        const WHAT: &str = "BulkLane::copy";
        let cfg = self.shared.cfg;
        let held = self.held.clone().filter(|h| h.takes(layer));
        for (g, chunk) in ids.chunks(cfg.group).enumerate() {
            let slot = (self.issued % cfg.groups as u64) as usize;
            let ticket = u32::try_from(self.issued / cfg.groups as u64 + 1)
                .map_err(|_| GpuError::protocol(WHAT, "the staging tickets passed u32"))?;
            let group = Arc::new(Group {
                slot,
                ticket,
                left: AtomicUsize::new(chunk.len()),
            });
            let tx = self
                .tx
                .as_ref()
                .ok_or_else(|| GpuError::protocol(WHAT, "the lane has stopped"))?;
            for (i, &id) in chunk.iter().enumerate() {
                tx.send(Job {
                    layer,
                    id,
                    at: i,
                    group: Arc::clone(&group),
                    held: held.clone(),
                })
                .map_err(|_| GpuError::protocol(WHAT, "the fill threads have stopped"))?;
            }
            // Past this point the drop's release covers the group.
            self.issued += 1;
            let staged = self.shared.words.dev_at(2 * slot * WORD_STRIDE);
            // SAFETY: the slot's words lie in the word page, which stays allocated until the copy
            // stream has drained (the drop drains it, or leaks the page).
            unsafe {
                mem_batch(
                    &self.copy,
                    &mut [op_wait_geq(staged, ticket)],
                    "bulk lane: wait for a staged group",
                )?;
            }
            let mut from = slot * cfg.group * self.shared.expert_bytes;
            for (&bytes, &dst) in parts.iter().zip(to) {
                let copy = sys::CUDA_MEMCPY2D {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: sys::CUmemorytype_enum_CU_MEMORYTYPE_HOST,
                    srcHost: self.shared.staging.host_at(from).cast_const().cast(),
                    srcDevice: 0,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: self.shared.expert_bytes,
                    dstXInBytes: 0,
                    dstY: 0,
                    dstMemoryType: sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: dst + (g * cfg.group * bytes) as u64,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: bytes,
                    WidthInBytes: bytes,
                    Height: chunk.len(),
                };
                // SAFETY: the source rows lie in the slot's staging, which no thread writes again
                // before the drained word below; the destination is the caller's contract; the
                // descriptor is read at the call.
                let rc = unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, self.copy.cu_stream()) };
                cu(rc, "cuMemcpy2DAsync_v2 (a bulk group's part)")?;
                from += bytes;
            }
            let drained = self.shared.words.dev_at((2 * slot + 1) * WORD_STRIDE);
            // SAFETY: as the staged word's.
            unsafe {
                mem_batch(
                    &self.copy,
                    &mut [op_write(drained, ticket)],
                    "bulk lane: a group drained",
                )?;
            }
            self.stats.experts += chunk.len() as u64;
            self.stats.bytes += (chunk.len() * parts.iter().sum::<usize>()) as u64;
        }
        Ok(())
    }

    /// Queue for reading the absent pages of `experts`, a layer and its ids each, which the lane
    /// will be asked to copy a layer's time or more from now (module doc). Never waits: asked again
    /// before the thread took this up, it passes over these for the later ones.
    pub fn read_ahead(&self, experts: Vec<(usize, Vec<u32>)>) {
        let Some(ahead) = &self.ahead else {
            return;
        };
        let source = Arc::clone(&self.shared.source);
        ahead.thread.send(Box::new(move |tally| {
            for (layer, ids) in &experts {
                source.read_ahead(*layer, ids, tally);
            }
        }));
    }

    /// `stream` waits for the segment's last copies to have landed.
    pub fn wait(&self, seg: &Segment, stream: &CudaStream) -> Result<(), GpuError> {
        Ok(stream.wait(&seg.landed)?)
    }

    /// Every launch on `stream` that reads the segment is enqueued: the next copy into it may
    /// follow them.
    pub fn release(&self, seg: &mut Segment, stream: &CudaStream) -> Result<(), GpuError> {
        seg.read.record(stream)?;
        seg.read_set = true;
        Ok(())
    }

    /// The first staging failure recorded and not taken, by name. Of the copies still on their way
    /// it says nothing ([`BulkLane::behind`]).
    pub fn check(&self) -> Result<(), GpuError> {
        self.shared.failures.check()
    }

    /// `wait`, which returns once launches that read some copies are done, then the failure among
    /// those copies, by name: they have landed, so it is recorded. For a caller about to read what
    /// the launches wrote; past its own wait it costs a lock no thread holds.
    pub fn behind(&self, wait: impl FnOnce() -> Result<(), GpuError>) -> Result<(), GpuError> {
        self.shared.failures.behind(wait)
    }

    /// What a pass that came to `ran` ends in, once the caller has waited for the reading stream and
    /// read the fault word of `gpu`: every copy a launch read has landed, so its failure is recorded.
    /// `ran` as it is, with no further wait, where none is.
    ///
    /// A copy that failed is the pass's error, whatever the pass came to on its bytes, which the
    /// error names behind it: the copies still on their way are waited for, the failure is taken, and
    /// a fault is cleared. The caller takes the whole call back, so nothing the bytes reached is read
    /// again. A fault of a layer below every copy that failed is not theirs: it stays the error, and
    /// raised.
    pub fn end_pass<T>(&self, gpu: &Gpu, ran: Result<T, GpuError>) -> Result<T, GpuError> {
        let failures = &self.shared.failures;
        if !failures.outrank(ran.as_ref().err()) {
            if let Some(held) = &self.held {
                held.ended.fetch_add(1, Ordering::AcqRel);
            }
            return ran;
        }
        self.drain("BulkLane::end_pass")?;
        if matches!(ran, Err(GpuError::Fault { .. })) {
            gpu.clear_fault()?;
        }
        match failures.take_over(ran.as_ref().err()) {
            Some(e) => Err(e),
            None => ran,
        }
    }

    /// What the call `what` that came to `ran` ends in, its launches enqueued and nothing waited for:
    /// [`BulkLane::end_pass`] once the copies have landed, the wait made here. No failure of the
    /// call's copies is left on return, so what the lane copies next, a loan's way back above all,
    /// answers for itself alone.
    ///
    /// Where no copy failed `ran` comes back as it is, its last launches still running: the wait ends
    /// with the last copy, before the launches that read it do, and a fault they raise is told by
    /// whoever reads the word. Where one failed, the launches are waited for and the word is read.
    pub(crate) fn end_call<T>(
        &self,
        gpu: &Gpu,
        what: &'static str,
        ran: Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let land = || self.drain("BulkLane::end_call");
        self.shared.failures.end_call(ran, land, |ran| {
            let ran = match ran {
                Ok(t) => match gpu.fault() {
                    Ok(None) => Ok(t),
                    Ok(Some(fault)) => Err(GpuError::fault(what, fault)),
                    Err(e) => Err(e),
                },
                Err(e) => Err(gpu.fault_behind(what, e)),
            };
            self.end_pass(gpu, ran)
        })
    }

    /// The error of a call that came to `e` before it enqueued a launch: [`BulkLane::end_call`] where
    /// there is no launch to wait for and no fault to read.
    #[must_use]
    pub(crate) fn end_unread(&self, e: GpuError) -> GpuError {
        let failures = &self.shared.failures;
        let land = || self.drain("BulkLane::end_unread");
        let Err(e) = failures.end_call::<Infallible>(Err(e), land, |ran| {
            let failed = failures.take_over(ran.as_ref().err());
            failed.map_or(ran, Err)
        });
        e
    }

    /// Wait until every copy issued has landed, then report a staging failure among them, here and
    /// on every later call until [`BulkLane::take_failure`].
    pub fn finish(&self) -> Result<(), GpuError> {
        self.drain("BulkLane::finish")?;
        self.check()
    }

    /// Wait until every copy issued has landed, as long as the threads go on staging experts
    /// ([`BulkCfg::deadline`]).
    fn drain(&self, what: &'static str) -> Result<(), GpuError> {
        let deadline = self.shared.cfg.deadline;
        super::drain_moving(
            || super::poll_drained(&self.copy, deadline),
            || self.shared.filled.load(Ordering::Relaxed),
        )
        .map_err(|e| e.named(deadline, what))
    }

    /// Wait until every copy issued has landed and take the staging failure among them, so that the
    /// copies issued next answer for themselves. For a caller that names the failure as its call's
    /// and reads none of those copies again. Refused by name when the copies do not land within the
    /// deadline, the failure left as it stands.
    pub fn take_failure(&self) -> Result<Option<GpuError>, GpuError> {
        self.drain("BulkLane::take_failure")?;
        Ok(self.shared.failures.take())
    }

    /// The next expert staged counts as failed, as a source that cannot read it: for a gate.
    pub fn fail_next_copy(&self) {
        self.shared.plant.store(true, Ordering::Release);
    }

    /// Every copy of the first layer from `from` on that has one fails, when the gate that holds the
    /// answer releases them: for the order in which a failure is recorded after its layer's last
    /// copy is queued. Unreleased, they fail by another name after [`BulkCfg::deadline`].
    pub fn hold_failures(&mut self, from: usize) -> Arc<HeldFailure> {
        let held = Arc::new(HeldFailure::new(from));
        self.held = Some(Arc::clone(&held));
        held
    }

    /// What the lane copied since the last reading.
    pub fn take_stats(&mut self) -> BulkStats {
        let mut s = std::mem::take(&mut self.stats);
        s.fill_us = self.shared.fill_us.swap(0, Ordering::Relaxed);
        s.asleep_us = self.shared.asleep_us.swap(0, Ordering::Relaxed);
        if let Some(ahead) = &mut self.ahead {
            let now = ahead.thread.counts();
            s.ahead = now.since(&std::mem::replace(&mut ahead.seen, now));
        }
        s
    }
}

impl Drop for BulkLane {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.tx = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        // A copy whose staging a stopped thread never published goes through: nothing reads the
        // segment any more.
        let groups = self.shared.cfg.groups as u64;
        for n in self.issued.saturating_sub(groups)..self.issued {
            if let Ok(ticket) = u32::try_from(n / groups + 1) {
                self.shared
                    .staged((n % groups) as usize)
                    .fetch_max(ticket, Ordering::AcqRel);
            }
        }
        if let Err(e) = self.drain("BulkLane::drop") {
            eprintln!("BulkLane drop: {e}; the staging is leaked");
            std::mem::forget(Arc::clone(&self.shared));
        }
    }
}

/// A routed layer whose stage card stacks a loan may borrow from: its index in the slot map and
/// the names of its stacks, one a part of the source's experts, in part order.
pub struct LoanLayer {
    pub layer: usize,
    pub stacks: Vec<String>,
}

/// One part of a lender's experts: where slot 0 starts, a slot's bytes, and the stack's room.
struct LenderPart {
    base: sys::CUdeviceptr,
    bytes: usize,
    room: Arc<StackRoom>,
}

/// One lender's stacks.
struct Lender {
    layer: usize,
    parts: Vec<LenderPart>,
    /// The first slot the open call borrows; [`Lender::slots`] between calls.
    first: u32,
    /// The slots the layer held at the last [`Loan::fit`].
    slots: u32,
    /// The slots the stacks are made for.
    cap: u32,
}

/// Lower the first lent slot of every lender `pages` name (a lender and a slot a page) and take
/// what `lend(layer, first)` says the lent slots of each hold: all of the lenders, or on an error
/// none of them, whose slots nothing has written yet.
fn borrow_tails(
    lenders: &mut [Lender],
    lent: &mut [Vec<(u32, u32)>],
    pages: &[(usize, u32)],
    mut lend: impl FnMut(usize, u32) -> Result<Vec<(u32, u32)>, GpuError>,
) -> Result<(), GpuError> {
    let mut firsts: Vec<u32> = lenders.iter().map(|l| l.first).collect();
    for &(i, first) in pages {
        firsts[i] = firsts[i].min(first);
    }
    let held = lenders
        .iter()
        .zip(&firsts)
        .map(|(l, &first)| lend(l.layer, first))
        .collect::<Result<Vec<_>, _>>()?;
    for (((l, to), first), held) in lenders.iter_mut().zip(lent).zip(firsts).zip(held) {
        l.first = first;
        *to = held;
    }
    Ok(())
}

/// What the fits of a loan's span cost ([`Loan::take_maps`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoanMaps {
    /// Fits that found other slots than the one before or mapped a page.
    pub fits: u64,
    /// The pages they mapped.
    pub pages: u64,
    /// The pages the stacks took out of the span to free them.
    pub gone: u64,
    /// The host's microseconds in them; the stacks' own are the K/V's that asked for the pages.
    pub us: u64,
}

/// The stage card's tail expert slots, lent to a prompt call as one span of memory.
///
/// A card filled with experts has no room for thousands of rows of scratch, and an expert that
/// leaves the card for the length of one call costs two copies. The span maps the memory of the
/// last slots of every layer's stacks a second time ([`crate::room`]'s alias), the topmost slots
/// of all layers first, so a call that asks for less borrows fewer slots a layer. A call opens the
/// loan ([`BulkHost::open`]), streams the lent slots' experts as it streams every other the card
/// does not hold, and gives the slots back ([`BulkHost::give_back`]): the same experts copied into
/// the same slots, so the slot map and the residency machine never see the loan.
///
/// **Slots that come and go.** A K/V that grows takes pages of the stacks, and a reset gives them
/// back. The span is laid out once a load, a place for every page of the stacks. A page leaves it before
/// its stack frees it ([`StackRoom::release_from`]), and the next call starts behind the pages that left,
/// maps what it needs past those it finds, and fills a place inside them whose page no slot lends now with
/// another that one does ([`Places::fit`], [`Loan::fit`]). Every other page keeps its place and its
/// mapping, whatever counts of slots the layers lost: a mapping costs the driver tens of microseconds a page
/// however many a call grants, and the card waits meanwhile. Nothing grows inside a call: a prompt call backs
/// the K/V of all its positions before it borrows. From a call's open until its way back is settled
/// ([`BulkHost::settle`], which a caller may leave to the next residency boundary) a stack's release
/// is refused by name: the slots' experts are still on their way into the pages it would free.
pub struct Loan {
    /// The span's mapping; `None` before the first [`Loan::fit`].
    lease: Option<Arc<Lease>>,
    places: Places,
    /// The places the last fit found for a call, each with its page mapped then; none behind a fit that
    /// failed.
    run: Range<usize>,
    page: usize,
    /// The most a call borrows: the bytes the span maps where the slots hold them.
    want: usize,
    lenders: Vec<Lender>,
    /// Per lender the open call's lent slots that hold an expert.
    lent: Vec<Vec<(u32, u32)>>,
    maps: LoanMaps,
}

impl Loan {
    /// A loan of `bytes` (rounded up to whole pages) of the stacks of `layers`, whose slots
    /// take `part_bytes(layer)`, every one of them backed, mapped now. `None` where the lenders
    /// hold less past their lower halves. Load-time, and V4.1's first call: a page is one mapping call. Refused by
    /// name as [`Loan::up_to`].
    pub fn new<'a>(
        stream: &CudaStream,
        w: &Weights,
        layers: &[LoanLayer],
        part_bytes: impl Fn(usize) -> &'a [usize],
        bytes: usize,
    ) -> Result<Option<Loan>, GpuError> {
        Loan::between(stream, w, layers, part_bytes, (bytes, bytes))
    }

    /// [`Loan::new`] of up to `most` bytes where the lenders hold `least`: a call borrows what
    /// [`Loan::fit`] says of it.
    pub fn between<'a>(
        stream: &CudaStream,
        w: &Weights,
        layers: &[LoanLayer],
        part_bytes: impl Fn(usize) -> &'a [usize],
        (least, most): (usize, usize),
    ) -> Result<Option<Loan>, GpuError> {
        let mut loan = Loan::up_to(stream, w, layers, part_bytes, most)?;
        let slots: Vec<u32> = loan.lenders.iter().map(|l| l.slots).collect();
        let held = loan.fit_slots(stream, &slots, most)?;
        // The load's, no call's.
        loan.maps = LoanMaps::default();
        Ok((least > 0 && held >= least).then_some(loan))
    }

    /// A loan of up to `bytes` of the stacks of `layers`, whose slots take `part_bytes(layer)`:
    /// nothing is mapped before [`Loan::fit`], which says how much a call can borrow. Refused by
    /// name: a stack that is no room of the residency machine's, one part of another size.
    pub fn up_to<'a>(
        stream: &CudaStream,
        w: &Weights,
        layers: &[LoanLayer],
        part_bytes: impl Fn(usize) -> &'a [usize],
        bytes: usize,
    ) -> Result<Loan, GpuError> {
        const WHAT: &str = "Loan::up_to";
        let page = crate::allocation_granularity(stream.context().ordinal())?;
        let mut lenders = Vec::with_capacity(layers.len());
        for l in layers {
            let per = part_bytes(l.layer);
            if per.len() != l.stacks.len() || per.contains(&0) {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "layer {}: {} stacks for {} parts of the source",
                        l.layer,
                        l.stacks.len(),
                        per.len()
                    ),
                ));
            }
            let mut parts = Vec::with_capacity(per.len());
            let mut slots = u32::MAX;
            for (name, &bytes) in l.stacks.iter().zip(per) {
                let (base, len) = w.stack_words(WHAT, name)?;
                let room = w.stack_room(name).ok_or_else(|| {
                    GpuError::shape(
                        WHAT,
                        format!("{name} is no stack of the residency machine's"),
                    )
                })?;
                slots = slots.min((len / bytes) as u32);
                parts.push(LenderPart {
                    base,
                    bytes,
                    room: Arc::clone(room),
                });
            }
            lenders.push(Lender {
                layer: l.layer,
                parts,
                first: slots,
                slots,
                cap: slots,
            });
        }
        Ok(Loan::over(lenders, page, bytes))
    }

    /// A loan of up to `want` bytes of `lenders`, whose stacks' pages are `page` bytes each.
    fn over(lenders: Vec<Lender>, page: usize, want: usize) -> Loan {
        let mut loan = Loan {
            lease: None,
            places: Places::default(),
            run: 0..0,
            page,
            want,
            lent: lenders.iter().map(|_| Vec::new()).collect(),
            lenders,
            maps: LoanMaps::default(),
        };
        let slots: Vec<u32> = loan.lenders.iter().map(|l| l.slots).collect();
        loan.places = Places::over(loan.parts(&slots), page);
        loan
    }

    /// Bytes [`Loan::fit`] would map with `slots(layer)` slots a layer, mapping none.
    #[must_use]
    pub fn holds(&self, slots: impl Fn(usize) -> usize) -> usize {
        let room: usize = self
            .lenders
            .iter()
            .flat_map(|l| l.parts.iter().map(|p| (slots(l.layer) as u32, p.bytes)))
            .map(|(n, per)| tail_room(n, per, self.page))
            .sum();
        room.min(self.want.next_multiple_of(self.page))
    }

    /// Bytes a call that asks for `ask` (rounded up to whole pages) can borrow now, `slots(layer)` the slots
    /// each layer's stacks hold: at most what the loan was made for, less where their upper halves hold less, 0
    /// where they hold no page. The pages of the span that hold `ask` are mapped where they are not, and no
    /// mapping call is made where they are; the bytes are more than `ask` where the fit before found more.
    /// Refused by name while a call borrows. After an error the next fit finds what it can use of the span.
    pub fn fit(
        &mut self,
        stream: &CudaStream,
        slots: impl Fn(usize) -> usize,
        ask: usize,
    ) -> Result<usize, GpuError> {
        if self.lent() != 0 {
            return Err(GpuError::state("Loan::fit", "the open call's end"));
        }
        let ask = ask.next_multiple_of(self.page).min(self.holds(&slots));
        let now: Vec<u32> = self.lenders.iter().map(|l| slots(l.layer) as u32).collect();
        let bytes = self.bytes();
        if bytes >= ask.max(1) && self.lenders.iter().map(|l| l.slots).eq(now.iter().copied()) {
            return Ok(bytes);
        }
        self.fit_slots(stream, &now, ask)
    }

    /// Every part, for [`tail_pages`] and [`Places::over`], with `slots` slots a lender.
    fn parts<'a>(&'a self, slots: &'a [u32]) -> impl Iterator<Item = PartOf> + 'a {
        let each = self.lenders.iter().zip(slots).enumerate();
        each.flat_map(|(lender, (l, &slots))| {
            l.parts.iter().enumerate().map(move |(part, p)| PartOf {
                lender,
                part,
                slots,
                cap: l.cap,
                per: p.bytes,
            })
        })
    }

    /// The first slot with a byte on page `p`.
    fn first_slot(&self, p: TailPage) -> u32 {
        (p.page * self.page / self.lenders[p.lender].parts[p.part].bytes) as u32
    }

    /// The span's run over `ask` bytes of the tails of `slots` slots a lender, every page of it mapped, and
    /// its bytes. Refused by name while a call uses the span ([`Lease::hold`]).
    fn fit_slots(
        &mut self,
        stream: &CudaStream,
        slots: &[u32],
        ask: usize,
    ) -> Result<usize, GpuError> {
        let t0 = Instant::now();
        let moved = !(self.lenders.iter().map(|l| l.slots)).eq(slots.iter().copied());
        let tails = tail_pages(self.parts(slots), self.page);
        let ask = ask.min(self.want).div_ceil(self.page);
        // Nothing to borrow until every page of it lies at its place.
        self.run = 0..0;
        let run = self.places.fit(&tails, ask);
        if self.lease.is_none() && !run.is_empty() {
            let lease = Arc::new(Lease::new(Alias::new(stream, self.places.count())?));
            for p in self.lenders.iter().flat_map(|l| &l.parts) {
                p.room.lend(&lease);
            }
            self.lease = Some(lease);
        }
        let mut mapped = 0;
        if let Some(lease) = &self.lease {
            let memory = (self.places.pages(run.clone()).iter())
                .map(|&p| self.memory(p))
                .collect::<Result<Vec<_>, _>>()?;
            mapped = lease.hold(run.start, &memory)?;
        }
        self.run = run;
        for (l, &n) in self.lenders.iter_mut().zip(slots) {
            (l.first, l.slots) = (n, n);
        }
        self.maps.fits += u64::from(moved || mapped > 0);
        self.maps.pages += mapped as u64;
        self.maps.us += t0.elapsed().as_micros() as u64;
        Ok(self.bytes())
    }

    /// The lender and the first lent slot of every page under the run's first `bytes`.
    fn borrowed(&self, bytes: usize) -> Vec<(usize, u32)> {
        let run = self.places.pages(self.run.clone());
        (run.iter().take(bytes.div_ceil(self.page)))
            .map(|&p| (p.lender, self.first_slot(p)))
            .collect()
    }

    /// The memory of page `p` of its stack.
    fn memory(&self, p: TailPage) -> Result<Arc<PhysicalAllocation>, GpuError> {
        let room = &self.lenders[p.lender].parts[p.part].room;
        let at = p.page * self.page;
        room.tail_memory(at, at + 1)?
            .pop()
            .ok_or_else(|| GpuError::state("Loan::fit", "a page of a lender's stack"))
    }

    /// Bytes the last fit found for a call: 0 where nothing is mapped, or a stack took a page of them.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match &self.lease {
            Some(l) if l.stands(self.run.clone()) => self.run.len() * self.page,
            _ => 0,
        }
    }

    /// A gate's: the first lender's tail asked back from its stack as a growing K/V asks for it
    /// ([`StackRoom::release_from`]), with no [`BulkHost::settle`] before it. Refused by name from
    /// a call's open until its way back is settled; the pages of a release that runs held experts,
    /// which nothing copies again.
    pub fn release_unsettled(&self) -> Result<u64, GpuError> {
        let first = self
            .lenders
            .first()
            .and_then(|l| Some((l, l.parts.first()?)));
        let Some((l, p)) = first else {
            return Err(GpuError::state(
                "Loan::release_unsettled",
                "a stack that lends",
            ));
        };
        p.room
            .release_from(tail_bytes(l.slots, p.bytes, self.page).0)
    }

    /// What the fits cost since the last reading, the load's own aside.
    pub fn take_maps(&mut self) -> LoanMaps {
        let mut maps = std::mem::take(&mut self.maps);
        maps.gone += self.lease.as_ref().map_or(0, |l| l.take_gone() as u64);
        maps
    }

    /// Whether a call that borrows leaves slot `slot` of `layer` alone.
    #[must_use]
    pub fn keeps(&self, layer: usize, slot: u32) -> bool {
        self.lenders
            .iter()
            .find(|l| l.layer == layer)
            .is_none_or(|l| slot < l.first)
    }

    /// The slots the open call borrows, over every layer; 0 between calls.
    #[must_use]
    pub fn lent(&self) -> usize {
        self.lenders
            .iter()
            .map(|l| (l.slots - l.first) as usize)
            .sum()
    }

    /// What [`BulkHost::give_back`] copies back into the open call's slots, by layer, slots
    /// ascending: the experts live in them and the ones a residency flip is still landing, which
    /// the slot map gives to the host until then. The copies are the bytes the source stages, so a
    /// source that stages another layout than the card's converts these slots, all of them. Empty
    /// between calls.
    pub fn held(&self) -> impl Iterator<Item = (usize, &[(u32, u32)])> {
        self.lenders
            .iter()
            .zip(&self.lent)
            .map(|(l, held)| (l.layer, held.as_slice()))
    }
}

/// A placed load's bulk prompt on the host side: the copy lane, and the loan it fills again.
pub struct BulkHost {
    /// Dropped first: its copies fill the loan's lenders.
    pub lane: BulkLane,
    pub loan: Loan,
    /// Recorded on the engine stream after a call's last use of the span.
    read: CudaEvent,
    owed: Owed,
    /// The gate's planted failure ([`BulkHost::fail_next`]).
    plant: Option<(LoanStep, usize)>,
}

/// Where a loan can stop: its span's mapping, and the two walks over its lenders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoanStep {
    /// [`BulkHost::fit`], ahead of the first lender.
    Fit,
    /// [`BulkHost::open`].
    Open,
    /// [`BulkHost::give_back`].
    GiveBack,
}

impl BulkHost {
    /// The lane and the loan as one. Load-time, and V4.1's first call.
    pub fn new(ctx: &Arc<CudaContext>, lane: BulkLane, loan: Loan) -> Result<BulkHost, GpuError> {
        Ok(BulkHost {
            lane,
            loan,
            read: ctx.new_event_with_flags(None)?,
            owed: Owed::default(),
            plant: None,
        })
    }

    /// Bytes a call that asks for `ask` can borrow now of the slots `machine` holds ([`Loan::fit`]): the
    /// span mapped for the next [`BulkHost::open`], behind the way back of the call before
    /// ([`BulkHost::settle`]).
    pub fn fit(
        &mut self,
        machine: &SwapMachine,
        stream: &CudaStream,
        ask: usize,
    ) -> Result<usize, GpuError> {
        self.settle()?;
        if let Some(at) = self.planted(LoanStep::Fit) {
            return Err(planted("BulkHost::fit", at));
        }
        (self.loan).fit(stream, |l| machine.standing_slots(l), ask)
    }

    /// What the lane did since the last reading, and what fitting the lent span cost.
    pub fn take_stats(&mut self) -> BulkStats {
        BulkStats {
            maps: self.loan.take_maps(),
            ..self.lane.take_stats()
        }
    }

    /// A gate's FAIL-first: the next `step` fails at the loan's lender `at` (0 the first), once.
    pub fn fail_next(&mut self, step: LoanStep, at: usize) {
        self.plant = Some((step, at));
    }

    /// The planted failure, taken when it is `step`'s.
    fn planted(&mut self, step: LoanStep) -> Option<usize> {
        self.plant.take_if(|p| p.0 == step).map(|p| p.1)
    }

    /// Borrow the first `bytes` of the span for a call on the engine stream `stream`: the slots
    /// under them stop counting as resident ([`Loan::keeps`]) until [`BulkHost::give_back`], and
    /// the stream waits for a residency flip still landing in one. The views of the returned room
    /// are the call's alone. Refused by name: more than the slots hold now ([`BulkHost::fit`]), a
    /// loan open already, a layer whose slots the machine does not lend now; an error lends no
    /// slot.
    pub fn open(
        &mut self,
        machine: &SwapMachine,
        stream: &CudaStream,
        bytes: usize,
    ) -> Result<Rooms, GpuError> {
        const WHAT: &str = "BulkHost::open";
        let holds = self.fit(machine, stream, bytes)?;
        if bytes > holds {
            return Err(GpuError::shape(
                WHAT,
                format!("{bytes} bytes of the {holds} the experts' slots lend now"),
            ));
        }
        self.lend(stream, bytes, |layer, first| {
            machine.lend_tail(stream, layer, first)
        })
    }

    /// [`BulkHost::open`] of a span fitted for `bytes`: `tail(layer, first)` lends the slots of `layer`
    /// from `first` on, and says what they hold.
    fn lend(
        &mut self,
        stream: &CudaStream,
        bytes: usize,
        mut tail: impl FnMut(usize, u32) -> Result<Vec<(u32, u32)>, GpuError>,
    ) -> Result<Rooms, GpuError> {
        const WHAT: &str = "BulkHost::open";
        let plant = self.planted(LoanStep::Open);
        let pages = self.loan.borrowed(bytes);
        let Loan {
            lease: Some(lease),
            run,
            lenders,
            lent,
            ..
        } = &mut self.loan
        else {
            return Err(GpuError::state(WHAT, "a span over the experts' slots"));
        };
        // SAFETY: the caller drops the views before it gives the loan back, and nothing but the
        // call uses the lent slots meanwhile (the machine makes no boundary inside a pass).
        let span = unsafe { lease.begin(run.clone())? };
        let mut asked = 0;
        let lending = borrow_tails(lenders, lent, &pages, |layer, first| {
            let at = asked;
            asked += 1;
            if plant == Some(at) {
                return Err(planted(WHAT, at));
            }
            tail(layer, first)
        });
        if let Err(e) = lending {
            lease.rest();
            return Err(e);
        }
        self.owed.borrowed();
        // SAFETY: as `begin`'s.
        let mut rooms = unsafe { Rooms::over(&span, stream.context()) };
        // Past `bytes` the span is slots this call did not borrow.
        rooms.bytes = bytes;
        Ok(rooms)
    }

    /// Every launch that uses the span is enqueued on `stream`: copy the lent slots' experts back
    /// behind them, and behind the copies between the span and the host on the streams beside it
    /// ([`BulkLane::beside`]), which a call that failed leaves on their way. So once the way back is
    /// settled nothing on the card uses the span, whatever the call came to, and its pages may go.
    /// Asynchronous; [`BulkHost::settle`] waits for the copies. The caller has dropped the room's
    /// views. After an error the experts are owed for good: every later [`BulkHost::settle`] refuses
    /// by name.
    pub fn give_back(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let plant = self.planted(LoanStep::GiveBack);
        let queued = self.queue_back(stream, plant);
        self.owed.gave_back(&queued);
        queued
    }

    /// Queue every lender's copies behind the engine stream's work and the streams' beside it.
    fn queue_back(&mut self, stream: &CudaStream, plant: Option<usize>) -> Result<(), GpuError> {
        self.read.record(stream)?;
        self.lane.copy.wait(&self.read)?;
        self.lane.wait_beside()?;
        let lenders = self.loan.lenders.iter_mut().zip(&mut self.loan.lent);
        for (i, (l, held)) in lenders.enumerate() {
            if plant == Some(i) {
                return Err(planted("BulkHost::give_back", i));
            }
            l.first = l.slots;
            let bytes: Vec<usize> = l.parts.iter().map(|p| p.bytes).collect();
            // A run of neighbouring slots is one destination.
            for run in held.chunk_by(|a, b| a.0 + 1 == b.0) {
                let to: Vec<sys::CUdeviceptr> = l
                    .parts
                    .iter()
                    .map(|p| p.base + u64::from(run[0].0) * p.bytes as u64)
                    .collect();
                let ids: Vec<u32> = run.iter().map(|&(_, e)| e).collect();
                // SAFETY: the rows are the lent slots' own bytes; the span's users precede them
                // through the waits above, and every later reader follows [`BulkHost::settle`].
                unsafe { self.lane.groups(l.layer, &ids, &bytes, &to)? };
            }
            held.clear();
        }
        Ok(())
    }

    /// A gate's read of the lending layers: a digest of the bytes in the slot of every expert the map names, by (layer,
    /// expert), after the work on the engine stream `stream`. An expert whose slot holds another's bytes, or a call's
    /// scratch, reads another digest whether or not anything routes to it. Refused by name: experts owed, a slot with a copy
    /// on its way.
    pub fn card_digests(
        &mut self,
        machine: &SwapMachine,
        stream: &CudaStream,
    ) -> Result<BTreeMap<(usize, u32), u64>, GpuError> {
        const WHAT: &str = "BulkHost::card_digests";
        self.settle()?;
        stream.synchronize()?;
        stream.context().bind_to_thread()?;
        let mut out = BTreeMap::new();
        let mut words: Vec<u64> = Vec::new();
        for l in &self.loan.lenders {
            let row = (machine.ledger().row(l.layer))
                .ok_or_else(|| GpuError::state(WHAT, "the layer's slots in the ledger"))?;
            for (s, state) in (0u64..).zip(row) {
                let e = match *state {
                    SlotState::Live(e) => e,
                    SlotState::Spare | SlotState::Withdrawn => continue,
                    _ => {
                        return Err(GpuError::protocol(
                            WHAT,
                            format!("layer {} slot {s} is {state:?}", l.layer),
                        ));
                    }
                };
                let mut digest = 0u64;
                for (base, b) in l.parts.iter().map(|p| (p.base, p.bytes)) {
                    words.clear();
                    words.resize(b.div_ceil(8), 0);
                    // SAFETY: the source is slot `s`'s `b` bytes of a live stack, whose writers are done (the settle, the
                    // stream's wait and the state above); the destination holds at least `b` bytes; the context is current.
                    let rc = unsafe {
                        sys::cuMemcpyDtoH_v2(words.as_mut_ptr().cast(), base + s * b as u64, b)
                    };
                    cu(rc, "cuMemcpyDtoH_v2 (BulkHost::card_digests)")?;
                    for w in &words {
                        digest = (digest.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
                    }
                }
                out.insert((l.layer, e), digest);
            }
        }
        Ok(out)
    }

    /// Wait until the lent slots hold their experts again; nothing when none is owed. A copy that
    /// failed and a way back that stopped are returned by name, on this call and every later one:
    /// the map names experts whose slots hold the call's scratch, and no reset puts that right. The
    /// lane does not tell a copy of the pass before from one of the way back; a caller that does
    /// takes the pass's failure before [`BulkHost::give_back`] ([`BulkLane::end_call`],
    /// [`BulkLane::take_failure`]).
    pub fn settle(&mut self) -> Result<(), GpuError> {
        const WHAT: &str = "BulkHost::settle";
        match self.owed.settle(|| self.lane.finish()) {
            Ok(waited) => {
                if let (true, Some(lease)) = (waited, &self.loan.lease) {
                    lease.rest();
                }
                Ok(())
            }
            Err(Unsettled::Open) => Err(GpuError::state(
                WHAT,
                "the end of the prompt call that borrows the slots",
            )),
            Err(Unsettled::Copies(e)) => Err(e),
            Err(Unsettled::Lost(why)) => Err(GpuError::protocol(
                WHAT,
                format!(
                    "the experts of the slots a prompt call lent: their way back failed ({why}), \
                     nothing retries it and a reset does not clear it; load the model again (a \
                     server: restart it)"
                ),
            )),
        }
    }
}

/// The error of a planted failure at lender `at`.
fn planted(what: &'static str, at: usize) -> GpuError {
    GpuError::protocol(what, format!("lender {at}: the planted failure"))
}

/// A span of card memory cut into views, first to last: a prompt call's room.
///
/// The views free nothing; the owner of the span drops them first.
pub struct Rooms {
    base: sys::CUdeviceptr,
    bytes: usize,
    at: usize,
    views: usize,
    ctx: Arc<CudaContext>,
}

impl Rooms {
    /// Views of `span`.
    ///
    /// # Safety
    /// `span` outlives every view cut here, and nothing else uses it while one is in use.
    pub unsafe fn over(span: &DeviceBuffer<u32>, ctx: &Arc<CudaContext>) -> Rooms {
        Rooms {
            base: span.cu_deviceptr(),
            bytes: span.num_bytes(),
            at: 0,
            views: 0,
            ctx: Arc::clone(ctx),
        }
    }

    /// The next `len` elements, at the room's alignment; refused by name past the span.
    pub fn take<T>(&mut self, len: usize) -> Result<DeviceBuffer<T>, GpuError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| GpuError::shape("Rooms::take", format!("{len} elements pass usize")))?;
        if len == 0 || bytes > self.bytes - self.at {
            return Err(GpuError::shape(
                "Rooms::take",
                format!(
                    "{len} elements of {} bytes: {} of the room's {} bytes are left",
                    size_of::<T>(),
                    self.bytes - self.at,
                    self.bytes
                ),
            ));
        }
        let at = self.base + self.at as u64;
        self.at = (self.at + bytes.next_multiple_of(ALIGN)).min(self.bytes);
        self.views += bytes;
        // SAFETY: inside the span, which outlives the view ([`Rooms::over`]'s contract).
        Ok(unsafe { crate::tensor::borrowed(at, len, &self.ctx) })
    }

    /// The bytes a view of `len` elements takes of a room, its alignment with it.
    #[must_use]
    pub const fn taken<T>(len: usize) -> usize {
        (len * size_of::<T>()).next_multiple_of(ALIGN)
    }

    /// The bytes `cut` takes of a room, by cutting one of no memory.
    ///
    /// # Safety
    /// `cut` enqueues nothing over its views and keeps none.
    pub(crate) unsafe fn bytes_of<T>(
        ctx: &Arc<CudaContext>,
        cut: impl FnOnce(&mut Rooms) -> Result<T, GpuError>,
    ) -> Result<usize, GpuError> {
        let mut room = Rooms {
            base: ALIGN as u64,
            bytes: usize::MAX >> 1,
            at: 0,
            views: 0,
            ctx: Arc::clone(ctx),
        };
        drop(cut(&mut room)?);
        Ok(room.at)
    }

    /// Bytes left.
    #[must_use]
    pub fn left(&self) -> usize {
        self.bytes - self.at
    }

    /// The bytes of every view cut so far, those cut again from a mark each time: what the views'
    /// holders report as theirs and the span holds once.
    #[must_use]
    pub fn views(&self) -> usize {
        self.views
    }

    /// Where the next view starts, to cut the same bytes again ([`Rooms::back_to`]).
    #[must_use]
    pub fn mark(&self) -> usize {
        self.at
    }

    /// Cut again from `mark`: the views taken since and the ones taken next share bytes, and the
    /// caller never uses both in work that overlaps.
    pub fn back_to(&mut self, mark: usize) {
        self.at = mark.min(self.bytes);
    }

    /// Move on to byte `mark` at least.
    pub fn past(&mut self, mark: usize) {
        self.at = self.at.max(mark.min(self.bytes));
    }
}

/// Where a scratch's buffers come from: allocations of their own, zeroed, or views of a room that
/// other scratches cut too, holding whatever was last written there.
pub struct Cells<'a> {
    stream: &'a CudaStream,
    room: Option<&'a mut Rooms>,
}

impl<'a> Cells<'a> {
    /// Allocations of their own.
    pub fn own(stream: &'a CudaStream) -> Cells<'a> {
        Cells { stream, room: None }
    }

    /// Views of `room`.
    pub fn of(stream: &'a CudaStream, room: &'a mut Rooms) -> Cells<'a> {
        Cells {
            stream,
            room: Some(room),
        }
    }

    /// The next buffer of `len` elements; an empty one takes nothing of a room.
    pub fn take<T: DeviceCopy>(&mut self, len: usize) -> Result<DeviceBuffer<T>, GpuError> {
        match &mut self.room {
            Some(room) if len > 0 => room.take(len),
            _ => Ok(DeviceBuffer::zeroed(self.stream, len)?),
        }
    }

    /// The room to cut from; `None` for allocations.
    pub fn room(&mut self) -> Option<&mut Rooms> {
        self.room.as_deref_mut()
    }

    /// Where the room's next view starts ([`Rooms::mark`]); 0 for allocations.
    #[must_use]
    pub fn mark(&self) -> usize {
        self.room.as_deref().map_or(0, Rooms::mark)
    }

    /// Cut the room again from `mark` ([`Rooms::back_to`]); nothing for allocations.
    pub fn back_to(&mut self, mark: usize) {
        if let Some(room) = &mut self.room {
            room.back_to(mark);
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::checkpoint::hold::Hold;
    use crate::fault::{Fault, FaultSite};
    use crate::host::bulk_share::{BulkShare, ShareShape};
    use crate::host::swap::{Piece, Transform};
    use crate::tensor::{Window, WindowMut};
    use runtime::xsplit::Constants;

    /// The order the card cannot be asked for: the last copy of a layer is queued with no failure
    /// recorded, then its staging fails while the caller waits for what the layer wrote. The wait's
    /// end finds the failure, by name; the word a copy waits for is published with the failure
    /// already there, by the last expert of the group alone.
    #[test]
    fn a_failure_after_the_layers_last_copy_is_found_behind_the_wait() {
        let (failures, held) = (Failures::default(), HeldFailure::new(2));
        let (stop, landed) = (AtomicBool::new(false), AtomicBool::new(false));
        assert!(!held.takes(1), "a layer before the first it takes");
        assert!(held.takes(3) && held.takes(3) && !held.takes(4));
        assert_eq!(held.layer(), Some(3));
        let group = Group {
            slot: 0,
            ticket: 1,
            left: AtomicUsize::new(2),
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                group.done(&failures, None, || panic!("an expert is still to stage"));
                let released = held.wait(&stop, Duration::from_secs(30));
                assert!(released.expect("released in time"));
                let failed = Some((3, "expert 7".to_string()));
                group.done(&failures, failed, || {
                    assert!(failures.check().is_err(), "published before it is recorded");
                    landed.store(true, Ordering::Release);
                });
            });
            failures.check().expect("nothing failed at the last copy");
            let found = failures.behind(|| {
                held.release();
                while !landed.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                Ok(())
            });
            assert!(
                matches!(&found, Err(GpuError::Protocol { what: "BulkLane", detail }) if detail == "expert 7"),
                "{found:?}"
            );
        });
        assert!(!held.takes(3), "released, it takes no later copy");
    }

    /// A pass's end over a failed copy of layers 5 and 3, 5's recorded first: the failure is the
    /// error over a clean pass, over an error of the pass and over a fault from layer 3 on, each
    /// named behind it once; a fault of layer 2 stays the error. Taken once.
    #[test]
    fn a_failed_copy_ends_the_pass_over_what_its_bytes_did() {
        let failures = Failures::default();
        let fault = |layer| GpuError::fault("pass", Fault::at(layer, FaultSite::ExpertId));
        assert!(!failures.outrank(None) && !failures.outrank(Some(&fault(3))));
        let fail = || {
            failures.record(5, "expert 7".to_string());
            failures.record(3, "expert 9".to_string());
        };
        fail();
        assert!(
            !failures.outrank(Some(&fault(2))),
            "a fault below the copies"
        );
        let own = GpuError::protocol("BulkLane", "expert 7");
        let split = GpuError::shape("split", "a pick of expert 11298");
        let over = |behind: GpuError| GpuError::Fault {
            what: "pass",
            fault: Fault::at(3, FaultSite::ExpertId),
            behind: Some(Box::new(behind)),
        };
        let cause = FaultSite::ExpertId.cause();
        for (e, said) in [
            (None, [0, 0]),
            (Some(fault(3)), [1, 0]),
            (Some(over(own)), [1, 0]),
            (Some(over(split)), [1, 1]),
        ] {
            fail();
            assert!(failures.outrank(e.as_ref()));
            let Some(GpuError::Protocol { what, detail }) = failures.take_over(e.as_ref()) else {
                panic!("no failure over {e:?}");
            };
            assert_eq!(what, "BulkLane");
            let count = |of: &str| detail.matches(of).count();
            assert_eq!(count("expert 7"), 1, "{detail}");
            assert_eq!([count(cause), count("a pick")], said, "{detail}");
            assert!(failures.take().is_none(), "taken once");
        }
    }

    /// The end of a call whose launches are only enqueued: a copy that fails while the end waits for
    /// the copies is the call's error, nothing more is read where none fails, and none is left to the
    /// loan's way back, not where a fault below the copies stays the error either. Mutants of
    /// `Failures::end_call`: the check made ahead of `land` returns the clean call over the failed copy;
    /// without the `take` the fault's case leaves the failure behind.
    #[test]
    fn a_calls_end_waits_for_the_copies_before_it_asks() {
        let failures = Failures::default();
        let fail = || {
            failures.record(3, "expert 9".to_string());
            Ok(())
        };
        let clean = failures.end_call(Ok(7), || Ok(()), |_| panic!("no copy failed"));
        assert_eq!(clean.expect("the call's own answer"), 7);

        let named = failures.end_call(Ok(7), fail, |ran| {
            assert!(failures.outrank(ran.as_ref().err()));
            failures.take_over(None).map_or(ran, Err)
        });
        assert!(
            matches!(&named, Err(GpuError::Protocol { detail, .. }) if detail == "expert 9"),
            "{named:?}"
        );
        assert!(failures.take().is_none(), "taken by the end");

        let below = || GpuError::fault("pass", Fault::at(2, FaultSite::ExpertId));
        let fault = failures.end_call(Ok(7), fail, |_| Err(below()));
        assert!(matches!(fault, Err(GpuError::Fault { .. })), "{fault:?}");
        assert!(failures.take().is_none(), "left to the way back");

        let late = || Err(GpuError::protocol("drain", "not in time"));
        let own = failures.end_call::<u32>(Err(below()), late, |_| panic!("not landed"));
        let said = own.expect_err("copies on their way").to_string();
        assert!(
            said.contains("not in time") && said.contains(FaultSite::ExpertId.cause()),
            "{said}"
        );
    }

    fn lender(layer: usize, slots: u32) -> Lender {
        Lender {
            layer,
            parts: Vec::new(),
            first: slots,
            slots,
            cap: slots,
        }
    }

    /// A borrow whose second lender is refused leaves every lender's first
    /// lent slot and its held list as they were, so the next one is not
    /// refused as a loan open already; the same borrow with every lender
    /// granted lowers the first slots to their lowest page's and keeps what
    /// each lender said its slots hold.
    #[test]
    fn a_borrow_that_fails_lends_no_slot() {
        let mut lenders = [lender(3, 24), lender(4, 24), lender(5, 16)];
        let mut lent = vec![Vec::new(); 3];
        let pages = [(0, 22), (1, 21), (0, 20), (1, 23)];
        let firsts = |lenders: &[Lender]| lenders.iter().map(|l| l.first).collect::<Vec<_>>();
        let mut asked = Vec::new();
        let refused = borrow_tails(&mut lenders, &mut lent, &pages, |layer, first| {
            asked.push((layer, first));
            if layer == 4 {
                return Err(GpuError::state("lend", "a boundary before the loan"));
            }
            Ok(vec![(first, 7)])
        });
        assert!(matches!(refused, Err(GpuError::State { what: "lend", .. })));
        assert_eq!(asked, [(3, 20), (4, 21)]);
        assert_eq!(firsts(&lenders), [24, 24, 16]);
        assert!(lent.iter().all(Vec::is_empty), "{lent:?}");

        borrow_tails(&mut lenders, &mut lent, &pages, |_, first| {
            Ok(vec![(first, 7)])
        })
        .expect("every lender lends");
        assert_eq!(firsts(&lenders), [20, 21, 16]);
        assert_eq!(lent, [vec![(20, 7)], vec![(21, 7)], vec![(16, 7)]]);
    }

    /// The slots of a toy loan's stacks, and the bytes of a slot of each of its parts.
    const SLOTS: u32 = 24;
    const PER: [usize; 2] = [921_600, 307_200];

    /// Two layers of two stacks on a card, their loan, and what each slot holds: a word of its own, over
    /// and over.
    struct Stacks {
        stream: Arc<CudaStream>,
        /// By lender, then part.
        bufs: Vec<Vec<DeviceBuffer<u32>>>,
        loan: Loan,
    }

    fn word(lender: usize, part: usize, slot: u32) -> u32 {
        (lender as u32 + 1) << 24 | (part as u32 + 1) << 16 | slot
    }

    /// What a call writes over page `i` of its span: no slot's word.
    fn scratch(i: usize) -> u32 {
        u32::MAX - i as u32
    }

    impl Stacks {
        fn new(stream: &Arc<CudaStream>) -> Stacks {
            let page = crate::allocation_granularity(stream.context().ordinal()).expect("the page");
            let mut bufs = Vec::new();
            let mut lenders = Vec::new();
            for layer in 0..2 {
                let (held, parts) = PER
                    .iter()
                    .map(|&bytes| {
                        let words = SLOTS as usize * bytes / size_of::<u32>();
                        let (buf, room) =
                            StackRoom::new(Arc::clone(stream), words, "the tests' stack")
                                .expect("a stack");
                        let (base, room) = (buf.cu_deviceptr(), Arc::new(room));
                        (buf, LenderPart { base, bytes, room })
                    })
                    .unzip();
                bufs.push(held);
                lenders.push(Lender {
                    layer,
                    parts,
                    first: SLOTS,
                    slots: SLOTS,
                    cap: SLOTS,
                });
            }
            let mut made = Stacks {
                stream: Arc::clone(stream),
                bufs,
                loan: Loan::over(lenders, page, usize::MAX / 2),
            };
            made.fill(|_| 0..SLOTS);
            made
        }

        fn fill(&mut self, slots: impl Fn(usize) -> Range<u32>) {
            for (l, bufs) in self.bufs.iter_mut().enumerate() {
                for (p, buf) in bufs.iter_mut().enumerate() {
                    for s in slots(l) {
                        let words = vec![word(l, p, s); PER[p] / size_of::<u32>()];
                        WindowMut::<u32>::of_mut(buf, s as usize * PER[p], words.len())
                            .expect("a slot")
                            .copy_from_host(&self.stream, &words)
                            .expect("a write");
                    }
                }
            }
            self.stream.synchronize().expect("the writes");
        }

        /// Every slot below `slots` holds its own word.
        fn hold(&self, slots: impl Fn(usize) -> u32, when: &str) {
            for (l, bufs) in self.bufs.iter().enumerate() {
                for (p, buf) in bufs.iter().enumerate() {
                    for s in 0..slots(l) {
                        let words = PER[p] / size_of::<u32>();
                        let read = Window::<u32>::of(buf, s as usize * PER[p], words)
                            .expect("a slot")
                            .to_host_vec(&self.stream)
                            .expect("a read");
                        let wrong = read.iter().filter(|&&w| w != word(l, p, s)).count();
                        assert_eq!(wrong, 0, "{when}: layer {l} part {p} slot {s}");
                    }
                }
            }
        }

        fn fit(&mut self, slots: [u32; 2], ask: usize) -> (usize, LoanMaps) {
            let stream = Arc::clone(&self.stream);
            let held = (self.loan)
                .fit(&stream, |l| slots[l] as usize, ask)
                .expect("a span");
            let maps = self.loan.take_maps();
            (held, LoanMaps { us: 0, ..maps })
        }

        /// A call that borrows `bytes` of a fitted span and writes the first `wrote` of them, whole pages, up to
        /// its way back: each page of them is its stack's own, and the slots it left alone hold.
        fn borrow(&mut self, bytes: usize, wrote: usize) {
            let pages = self.loan.borrowed(bytes);
            let Loan {
                lease,
                run,
                lenders,
                lent,
                page,
                ..
            } = &mut self.loan;
            let (lease, page) = (lease.as_ref().expect("a span"), *page);
            // SAFETY: dropped below, ahead of the rest, and nothing else uses the pages.
            let mut span = unsafe { lease.begin(run.clone()) }.expect("a call's use");
            borrow_tails(lenders, lent, &pages, |_, first| Ok(vec![(first, 0)])).expect("lent");
            let words: Vec<u32> = (0..wrote / size_of::<u32>())
                .map(|w| scratch(w * size_of::<u32>() / page))
                .collect();
            WindowMut::<u32>::of_mut(&mut span, 0, words.len())
                .expect("the scratch")
                .copy_from_host(&self.stream, &words)
                .expect("the call's writes");
            self.stream.synchronize().expect("the call");
            drop(span);
            let firsts: Vec<u32> = lenders.iter().map(|l| l.first).collect();
            assert!(firsts.iter().all(|&f| f >= SLOTS / 4), "{firsts:?}");
            self.hold(|l| firsts[l], "beside an open loan");
            // The span is the stacks' own memory: every page lent reads what the call wrote at its place.
            let run = self.loan.places.pages(self.loan.run.clone());
            for (i, at) in run.iter().take(wrote / page).enumerate() {
                let read = Window::<u32>::of(
                    &self.bufs[at.lender][at.part],
                    at.page * page,
                    page.min(SLOTS as usize * PER[at.part] - at.page * page) / size_of::<u32>(),
                )
                .expect("the page")
                .to_host_vec(&self.stream)
                .expect("a read");
                assert!(read.iter().all(|&w| w == scratch(i)), "{at:?} at {i}");
            }
        }

        /// The borrowed slots hold their words again, up to `slots`.
        fn give_back(&mut self, slots: [u32; 2]) {
            let firsts: Vec<u32> = self.loan.lenders.iter().map(|l| l.first).collect();
            self.fill(|l| firsts[l]..slots[l]);
            for (l, held) in self.loan.lenders.iter_mut().zip(&mut self.loan.lent) {
                l.first = l.slots;
                held.clear();
            }
            self.loan.lease.as_ref().expect("a span").rest();
            self.hold(|l| slots[l], "behind the way back");
        }

        /// [`take`] of the stacks' loan.
        fn take(&self, from: [u32; 2]) -> Result<usize, GpuError> {
            take(&self.loan, from)
        }

        /// A reset gives back the slots from `from` on, each with its expert.
        fn reset(&mut self, from: [u32; 2]) {
            for (l, from) in self.loan.lenders.iter().zip(from) {
                for p in &l.parts {
                    p.room
                        .restore_from(from as usize * p.bytes, &self.stream)
                        .expect("a restore");
                }
            }
            self.fill(|l| from[l]..SLOTS);
        }
    }

    impl Drop for Stacks {
        fn drop(&mut self) {
            // The views go before their rooms.
            self.bufs.clear();
        }
    }

    /// A K/V takes the slots from `from` on of those the last fit of `loan` found: how many pages went, all
    /// of whose memory is freed.
    fn take(loan: &Loan, from: [u32; 2]) -> Result<usize, GpuError> {
        let mut gone = 0;
        for (l, from) in loan.lenders.iter().zip(from) {
            for p in &l.parts {
                let at = from as usize * p.bytes;
                let memory = p.room.tail_memory(at, l.slots as usize * p.bytes)?;
                let weak: Vec<_> = memory.iter().map(Arc::downgrade).collect();
                drop(memory);
                p.room.release_from(at)?;
                assert!(weak.iter().all(|w| w.upgrade().is_none()), "memory kept");
                gone += weak.len();
            }
        }
        Ok(gone)
    }

    /// The toy loan's experts on the host: expert `e` of a layer is what its slot `e` holds
    /// ([`Stacks::hold`]), a part's experts one after another.
    struct Experts([[Vec<u8>; 2]; 2]);

    impl Experts {
        fn new() -> Experts {
            let part = |l: usize, p: usize| {
                let of = |s| {
                    word(l, p, s)
                        .to_le_bytes()
                        .repeat(PER[p] / size_of::<u32>())
                };
                (0..SLOTS).flat_map(of).collect()
            };
            Experts([[part(0, 0), part(0, 1)], [part(1, 0), part(1, 1)]])
        }
    }

    /// No residency machine moves these.
    const NO_MACHINE: GpuError = GpuError::State {
        what: "the toy experts",
        missing: "a residency machine",
    };

    impl SwapSource for Experts {
        fn part_bytes(&self, _: usize) -> &[usize] {
            &PER
        }

        fn union_tag(&self) -> Result<String, GpuError> {
            Err(NO_MACHINE)
        }

        fn source(&self, layer: usize, id: u32, part: usize) -> Result<Piece<'_>, GpuError> {
            let at = id as usize * PER[part];
            Ok(Piece {
                bytes: &self.0[layer][part][at..at + PER[part]],
                transform: Transform::Identity,
                with: &[],
            })
        }

        fn dest(&self, _: usize, _: usize, _: u32) -> Result<sys::CUdeviceptr, GpuError> {
            Err(NO_MACHINE)
        }

        fn prepare_victim(&self, _: usize, _: u32) -> Result<(), GpuError> {
            Err(NO_MACHINE)
        }

        fn host_resident(&self, _: usize, _: u32) -> Result<bool, GpuError> {
            Ok(true)
        }

        fn release_host(&self, _: usize, _: u32) -> Result<u64, GpuError> {
            Err(NO_MACHINE)
        }
    }

    /// Two loans in a row, one behind a K/V that took slots, one behind a reset that gave them back: every
    /// slot holds its bits behind each, a fit maps nothing where nothing moved, the K/V's pages leave the
    /// span and are freed with every other still mapped, and those that come back are mapped alone.
    /// FAIL-first: a release that takes the whole span down, one that leaves its pages in the span, and a
    /// fit that maps all of it again.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_loans_span_stands_while_a_cache_takes_slots_and_gives_them_back() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut on = Stacks::new(&stream);
        const ALL: [u32; 2] = [SLOTS; 2];
        let (all, maps) = on.fit(ALL, usize::MAX / 2);
        let pages = all / on.loan.page;
        assert_eq!((maps.fits, maps.pages, maps.gone), (1, pages as u64, 0));
        for _ in 0..2 {
            on.borrow(all, all);
            on.give_back(ALL);
            assert_eq!(on.fit(ALL, usize::MAX / 2), (all, LoanMaps::default()));
        }

        const LEFT: [u32; 2] = [SLOTS - 6; 2];
        let gone = on.take(LEFT).expect("no call uses the span");
        assert!(0 < gone && gone < pages, "{gone} of {pages}");
        assert_eq!(on.loan.bytes(), 0, "its first pages are gone");
        // What a smaller call asks stands.
        let ask = on.loan.page * 2;
        let (held, maps) = on.fit(LEFT, ask);
        assert_eq!((held, maps.pages, maps.gone), (ask, 0, gone as u64));
        on.borrow(ask, ask);
        on.give_back(LEFT);
        let (held, maps) = on.fit(LEFT, usize::MAX / 2);
        let more = held / on.loan.page - (pages - gone);
        assert_eq!(maps.pages, more as u64, "the pages lent now alone");
        on.borrow(held, held);
        on.give_back(LEFT);

        on.reset(LEFT);
        let (held, maps) = on.fit(ALL, usize::MAX / 2);
        assert_eq!(
            (held, maps.pages),
            (all, gone as u64),
            "what came back alone"
        );
        on.borrow(all, all);
        on.give_back(ALL);
    }

    /// Layers that lost different counts of slots, as a release that failed part way leaves them, then the
    /// same count, deeper, then none: each time pages leave holes in the run, over nothing, over a page that
    /// stays mapped there and over one mapped elsewhere. Every call finds its stacks' own pages at the places
    /// it borrows, every slot holds its bits behind it, what a K/V takes next is freed, and behind the reset
    /// the pages that came back are mapped and no other. FAIL-first: stacks that know of no span to take their
    /// pages out of, a hole filled over the page that lies there, and one filled with a page that stays mapped
    /// where it lay.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_layers_that_lost_different_counts_of_slots_fill_the_holes_of_one_span() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut on = Stacks::new(&stream);
        let (all, _) = on.fit([SLOTS; 2], usize::MAX / 2);
        let mut gone = 0;
        for left in [[SLOTS - 6, SLOTS - 2], [SLOTS - 10, SLOTS - 10]] {
            let went = on.take(left).expect("no call uses the span");
            let (held, maps) = on.fit(left, usize::MAX / 2);
            assert_eq!((maps.fits, maps.gone), (1, went as u64));
            let run = (held / on.loan.page) as u64;
            assert!(0 < maps.pages && maps.pages < run, "{maps:?} of {run}");
            on.borrow(held, held);
            on.give_back(left);
            gone += went;
        }
        on.reset([SLOTS - 10; 2]);
        let (held, maps) = on.fit([SLOTS; 2], usize::MAX / 2);
        assert_eq!((held, maps.pages), (all, gone as u64), "what came back");
        on.borrow(all, all);
        on.give_back([SLOTS; 2]);
        assert!(on.take([SLOTS - 2, SLOTS - 6]).expect("no call uses it") > 0);
        on.hold(|l| [SLOTS - 2, SLOTS - 6][l], "behind the K/V's growth");
    }

    /// A loan cut short behind part of its writes: until its slots are back the span is the call's, a K/V
    /// that asks for a page is refused by name and nothing is freed, and neither a fit nor a second call
    /// goes on over it; then every slot holds its bits and the same page goes. FAIL-first: a release, or a
    /// fit, that does not ask whether a call uses the span.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_loan_cut_short_keeps_its_pages_until_its_slots_are_back() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let mut on = Stacks::new(&stream);
        let (all, _) = on.fit([SLOTS; 2], usize::MAX / 2);
        on.borrow(all, on.loan.page);
        let refused = on
            .take([SLOTS - 6; 2])
            .expect_err("a call uses the span")
            .to_string();
        assert!(refused.contains("the settle of a prompt call"), "{refused}");
        assert!(
            on.loan.fit(&stream, |_| SLOTS as usize, all).is_err(),
            "an open loan"
        );
        let lease = on.loan.lease.as_ref().expect("a span");
        // SAFETY: refused.
        let second = unsafe { lease.begin(on.loan.run.clone()) };
        assert!(second.is_err(), "one call at a time");
        on.give_back([SLOTS; 2]);
        assert!(on.take([SLOTS - 6; 2]).expect("no call uses it") > 0);
        on.hold(|_| SLOTS - 6, "behind the K/V's growth");
    }

    /// A call over a loan, and the host's half of it. Dropped in this order: the stacks' views, the share's
    /// copies down, the rooms.
    struct Call {
        on: Stacks,
        share: BulkShare,
        host: BulkHost,
    }

    /// A call fails with its rows still on their way out of the span, on the stream beside the engine's: the
    /// loan's way back ends behind them, and a K/V's growth takes the span's pages after that. The rows come
    /// down as the call left them, not as the experts that took their place, and every slot left holds its
    /// bits. The copy waits behind a hold that opens [`HELD`] into the settle, many times what the way back
    /// takes, and the order is asked for ahead of the growth, so a loan that ends too early is this test's
    /// failure and not the card's fault. FAIL-first: a way back that waits for the engine's stream alone,
    /// and a share whose lane does not know its stream.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_failed_calls_rows_leave_the_span_before_its_pages_do() {
        const HELD: Duration = Duration::from_millis(500);
        const ROWS: usize = 64;
        const SHAPE: ShareShape = ShareShape {
            hidden: 1024,
            used: 2,
            experts: SLOTS as usize,
            part: 1,
        };
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream_handle();
        let mut on = Stacks::new(&stream);
        let none = Loan::over(Vec::new(), on.loan.page, 0);
        let loan = std::mem::replace(&mut on.loan, none);
        let cfg = BulkCfg {
            group: 4,
            groups: 2,
            fill_threads: 2,
            ..BulkCfg::default()
        };
        let experts = Arc::new(Experts::new());
        let mut lane = BulkLane::new(gpu.context(), experts, 2, cfg).expect("a lane");
        // No split of this test reads the prices.
        let prices = Constants {
            lane_b_per_us: 1.0,
            host_us_per_col: 1.0,
            host_us_fixed: 0.0,
            card_us_fixed: 0.0,
            card_us_per_col: 0.0,
            union_burst_share: 0.0,
            card_tail_us: 0.0,
            expert_b: 0,
            experts: SHAPE.experts,
            top_k: SHAPE.used,
        };
        let share = BulkShare::new(&gpu, &mut lane, SHAPE, prices, (ROWS, 1)).expect("a share");
        let host = BulkHost::new(gpu.context(), lane, loan).expect("a lane and its loan");
        let mut call = Call { on, share, host };

        let all = (call.host.loan)
            .fit(&stream, |_| SLOTS as usize, usize::MAX / 2)
            .expect("a span");
        let held = |_, first| Ok((first..SLOTS).map(|s| (s, s)).collect());
        let mut room = call.host.lend(&stream, all, held).expect("a loan");
        let mut x = (room.take::<f32>(ROWS * SHAPE.hidden)).expect("the activations");
        let picks = ROWS * SHAPE.used;
        let ids = room.take::<u32>(picks).expect("the picks");
        let weights = room.take::<f32>(picks).expect("their weights");
        let rows: Vec<f32> = (0..x.len()).map(|i| i as f32).collect();
        WindowMut::<f32>::of_mut(&mut x, 0, rows.len())
            .expect("the activations")
            .copy_from_host(&stream, &rows)
            .expect("the call's writes");
        stream.synchronize().expect("the call");

        let hold = Hold::on(call.share.down()).expect("a hold");
        (call.share.download(&stream, (&x, &ids, &weights), ROWS)).expect("the rows, on their way");
        // The call fails here.
        call.share.abandon();
        drop((x, ids, weights, room));
        (call.host.give_back(&stream)).expect("the experts, on their way");
        let refused = take(&call.host.loan, [SLOTS - 6; 2]).expect_err("the loan stands");
        assert!(
            refused.to_string().contains("the settle of a prompt call"),
            "{refused}"
        );
        let opened = Arc::new(AtomicBool::new(false));
        let opener = std::thread::spawn({
            let opened = Arc::clone(&opened);
            move || {
                std::thread::sleep(HELD);
                opened.store(true, Ordering::Release);
                hold.open();
            }
        });
        call.host.settle().expect("the experts are back");
        assert!(
            opened.load(Ordering::Acquire),
            "the loan ended under a copy out of its span"
        );
        opener.join().expect("the hold's thread");

        let went = take(&call.host.loan, [SLOTS - 6; 2]).expect("no call uses the span");
        assert!(went > 0, "the K/V took pages of the span");
        let down = call.share.came_down(0).expect("the rows on the host");
        let wrong = down.iter().zip(&rows).filter(|(a, b)| a != b).count();
        assert_eq!((down.len(), wrong), (rows.len(), 0), "the call's rows");
        (call.on).hold(|_| SLOTS - 6, "behind the K/V's growth");
    }
}
