//! Read-ahead hints off the reading threads: the bytes a call is about to
//! read through a file mapping, handed to the page cache before the reads
//! fault on them ([`Hinter`]).
//!
//! **Why.** A host call that reads an expert the page cache let go faults its
//! pages in one read-around at a time, on the threads that compute it, and a
//! layer's computation waits for those reads in turn. A paged plan (the
//! routed experts a room cannot hold, read through the mapping) and a host
//! under memory pressure (a cgroup's `memory.max`) both evict host-expert
//! pages between uses. Queueing a call's whole read at its start puts its
//! reads in flight together; the threads that fault on them then wait for
//! reads already issued.
//!
//! **Where.** One thread a hinter, fed through one slot: the caller never
//! waits for a hint, and a job sent while the slot still holds an older one
//! replaces it (counted `dropped`). A job is sent at the start of its layer's
//! call, so every job older than the newest is for a layer whose reads have
//! already faulted: serving it would only displace the fresh one. A job is a
//! closure; it owns what keeps its bytes mapped, or runs on a thread its
//! owner joins before the mapping goes ([`Hinter`]'s drop). The resident
//! pages of a span cost a `mincore` walk alone ([`os::advise_absent`]); only
//! absent runs are queued. The thread's counts ([`HintCounts`]) are read by
//! the host tier's census ([`super::census::HostReads`]), a record a call.
//!
//! **The lever.** `BLOOMERY_HINT_STEP`: a decode step's host experts, read
//! by the host run of a plan that pages them through the mapping
//! ([`super::run::HostRun::start_hints`]); on by default where it is measured
//! (Linux, [`STEP_HINT_DEFAULT`]), off elsewhere until it is, `0` off and `1`
//! on, read once a process; any other value is refused by name. A prompt call
//! is not hinted: its reads are the whole paged set at the drive's queue
//! already, and a hint of its layers moved the prompt rate by less than the
//! ruler (round q4page, `docs/cards/q4page-prompt-ko.card`). A prompt in bulk
//! is, without the lever: its copy lane reads a paged layer on a few threads,
//! each a read-around at a time ([`super::bulk::BulkLane::read_ahead`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::GpuError;

/// The step hint's lever: a decode step's host experts hinted at the call.
pub const HINT_STEP: &str = "BLOOMERY_HINT_STEP";

/// What the step hint does when its lever is unset: on where the advice was
/// measured (Linux: `mincore` and `madvise`), off elsewhere. Windows runs
/// `PrefetchVirtualMemory` over every span, which no sitting has priced.
pub const STEP_HINT_DEFAULT: bool = cfg!(target_os = "linux");

/// A flag lever's reading of `value`, the process's environment entry for
/// `name`: `1` on, `0` off, unset `default`; any other value is a named panic
/// (a lever set to a word no reading takes never runs as either).
pub(crate) fn parse_flag(
    name: &str,
    value: Result<String, std::env::VarError>,
    default: bool,
) -> bool {
    match value {
        Err(std::env::VarError::NotPresent) => default,
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        Ok(v) => panic!("{name}={v:?}: expected 1 (on) or 0 (off)"),
        Err(e) => panic!("{name}: {e}"),
    }
}

/// Whether a decode step's host call hints its experts (`BLOOMERY_HINT_STEP`,
/// read once; unset, [`STEP_HINT_DEFAULT`]).
#[must_use]
pub fn step_hint() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| parse_flag(HINT_STEP, std::env::var(HINT_STEP), STEP_HINT_DEFAULT))
}

/// What a hinter's thread did, counted as it runs.
#[derive(Default)]
pub struct Tally {
    jobs: AtomicU64,
    dropped: AtomicU64,
    queued: AtomicU64,
    resident: AtomicU64,
    failed: AtomicU64,
    busy_ns: AtomicU64,
}

impl Tally {
    /// One span's advice: its queued and resident bytes, or a failure, the
    /// first of which is printed (a hint never stops the reads it serves).
    pub fn note(&self, what: &str, r: Result<os::Absent, os::OsError>) {
        match r {
            Ok(a) => {
                self.queued.fetch_add(a.queued, Ordering::Relaxed);
                self.resident.fetch_add(a.resident, Ordering::Relaxed);
            }
            Err(e) => self.fail(what, &e),
        }
    }

    /// A failed hint: counted, the first printed.
    pub fn fail(&self, what: &str, e: &dyn std::fmt::Display) {
        if self.failed.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!(
                "page hint {what}: a read-ahead hint failed, the reads go on without it: {e}"
            );
        }
    }

    /// The counts now.
    #[must_use]
    pub fn read(&self) -> HintCounts {
        HintCounts {
            jobs: self.jobs.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            queued: self.queued.load(Ordering::Relaxed),
            resident: self.resident.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            busy_ns: self.busy_ns.load(Ordering::Relaxed),
        }
    }
}

/// A hinter's counts: jobs run, jobs dropped unrun (replaced in the slot by a
/// newer one), bytes queued for reading, bytes found resident, failures, and
/// the thread's busy time (wall, inside jobs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HintCounts {
    pub jobs: u64,
    pub dropped: u64,
    pub queued: u64,
    pub resident: u64,
    pub failed: u64,
    pub busy_ns: u64,
}

impl HintCounts {
    /// What was counted since `then`, an earlier reading of the same hinter.
    #[must_use]
    pub fn since(&self, then: &HintCounts) -> HintCounts {
        HintCounts {
            jobs: self.jobs - then.jobs,
            dropped: self.dropped - then.dropped,
            queued: self.queued - then.queued,
            resident: self.resident - then.resident,
            failed: self.failed - then.failed,
            busy_ns: self.busy_ns - then.busy_ns,
        }
    }
}

/// One hint job: run on the hinter's thread with its tally.
pub type Job = Box<dyn FnOnce(&Tally) + Send>;

/// The slot a hinter's thread waits on: the newest job not yet taken, and
/// whether the hinter is closed.
struct Slot {
    job: Option<Job>,
    closed: bool,
}

/// What the caller and the thread share.
struct Shared {
    slot: Mutex<Slot>,
    wake: Condvar,
    tally: Tally,
}

impl Shared {
    /// The slot, its lock taken through a poisoned state (a job runs outside
    /// the lock, so the slot is whole whenever the lock is free).
    fn slot(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One hint thread and its slot. Dropping it closes the slot, joins the
/// thread (a job still in the slot runs first: at most one) and prints the
/// counts once, when it ran any job.
pub struct Hinter {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    name: &'static str,
}

impl Hinter {
    /// A hinter whose thread is named `name` (`/proc/<pid>/task/*/comm`, at
    /// most 15 bytes): the runners read the thread's own I/O by it.
    pub fn start(name: &'static str) -> Result<Hinter, GpuError> {
        let shared = Arc::new(Shared {
            slot: Mutex::new(Slot {
                job: None,
                closed: false,
            }),
            wake: Condvar::new(),
            tally: Tally::default(),
        });
        let s = Arc::clone(&shared);
        // Floating: a hinter may be started on a thread pinned to one cpu (a
        // seat's dispatcher), whose mask a plain spawn would hand it.
        let (thread, _) =
            threads::helper::spawn_helper(name, threads::helper::Placement::Float, move || {
                loop {
                    let job = {
                        let mut slot = s.slot();
                        loop {
                            if let Some(job) = slot.job.take() {
                                break job;
                            }
                            if slot.closed {
                                return;
                            }
                            slot = s.wake.wait(slot).unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    let t0 = Instant::now();
                    job(&s.tally);
                    s.tally.jobs.fetch_add(1, Ordering::Relaxed);
                    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    s.tally.busy_ns.fetch_add(ns, Ordering::Relaxed);
                }
            })
            .map_err(|e| GpuError::plan("Hinter::start", e))?;
        Ok(Hinter {
            shared,
            thread: Some(thread),
            name,
        })
    }

    /// Put `job` in the slot, replacing the one still there (counted
    /// dropped); never waits for the thread.
    pub fn send(&self, job: Job) {
        if self.thread.as_ref().is_none_or(JoinHandle::is_finished) {
            self.shared
                .tally
                .fail(self.name, &"the hint thread has stopped");
            return;
        }
        let replaced = self.shared.slot().job.replace(job).is_some();
        if replaced {
            self.shared.tally.dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.shared.wake.notify_one();
    }

    /// The counts now.
    #[must_use]
    pub fn counts(&self) -> HintCounts {
        self.shared.tally.read()
    }

    /// Close the slot, join the thread (a job still in the slot runs first)
    /// and return the counts: every job sent is in them, run or dropped.
    #[must_use]
    pub fn finish(mut self) -> HintCounts {
        self.join(true);
        self.shared.tally.read()
    }

    /// Close the slot and join the thread. A job still in the slot runs when
    /// `run_pending`; otherwise it is dropped and counted, since it names
    /// pages of a model that is going away.
    fn join(&mut self, run_pending: bool) {
        {
            let mut slot = self.shared.slot();
            slot.closed = true;
            if !run_pending && slot.job.take().is_some() {
                self.shared.tally.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.shared.wake.notify_one();
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            self.shared
                .tally
                .fail(self.name, &"the hint thread panicked");
        }
    }
}

impl Drop for Hinter {
    fn drop(&mut self) {
        self.join(false);
        let c = self.shared.tally.read();
        if c.jobs + c.dropped > 0 {
            eprintln!(
                "page hint {}: jobs={} dropped={} queued_bytes={} resident_bytes={} failed={} \
                 busy_ms={:.1}",
                self.name,
                c.jobs,
                c.dropped,
                c.queued,
                c.resident,
                c.failed,
                c.busy_ns as f64 / 1e6
            );
        }
    }
}

/// An address range inside a mapping a hint job keeps alive, which the
/// advice walks and never reads.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    at: *const u8,
    len: usize,
}

// SAFETY: a span is an address and a length. The hint reads no byte of it
// (mincore and madvise take the range, the kernel reads the page tables), and
// the job that carries it keeps the mapping alive.
unsafe impl Send for Span {}

impl Span {
    /// The range `bytes` covers; the caller keeps the mapping alive for as
    /// long as the span is hinted.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Span {
        Span {
            at: bytes.as_ptr(),
            len: bytes.len(),
        }
    }
}

/// Hint `spans`, each inside a mapping its job keeps alive, with
/// [`os::advise_absent`]: the absent runs queued.
pub fn hint_spans(what: &str, spans: &[Span], tally: &Tally) {
    for &Span { at, len } in spans {
        // SAFETY: the job that carries the spans keeps their mapping alive
        // (it owns the mapping's `Arc`, or runs on a thread joined before the
        // mapping drops), and the advice reads no byte of them.
        let span = unsafe { std::slice::from_raw_parts(at, len) };
        tally.note(what, os::advise_absent(span));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    /// A hinter runs its jobs on its own thread, counts them and what they
    /// queued; a job sent while an older one waits in the slot replaces it
    /// (counted dropped, never run), and its finish joins what is left. The
    /// first job holds the thread until nine more have been sent behind it:
    /// the nine replace one another, the newest runs. Mutant (FAIL-first,
    /// round q4pagefix): a send that keeps the older job (the newest's bytes
    /// are not counted), a replacement not counted (`dropped` reads 0), or a
    /// finish that does not join (the count reads fewer jobs).
    #[test]
    fn a_hinter_runs_the_newest_job_and_drops_the_ones_it_replaced() {
        let h = Hinter::start("hint-test").expect("the thread starts");
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (taken_tx, taken_rx) = mpsc::channel::<()>();
        let queued = |n| {
            Ok(os::Absent {
                queued: n,
                resident: 0,
            })
        };
        h.send(Box::new(move |t: &Tally| {
            taken_tx.send(()).expect("the test waits");
            go_rx.recv().expect("the go");
            t.note("test", queued(5));
        }));
        taken_rx.recv().expect("the thread took the first job");
        for _ in 0..8 {
            h.send(Box::new(move |t: &Tally| t.note("test", queued(1))));
        }
        h.send(Box::new(move |t: &Tally| t.note("test", queued(7))));
        assert_eq!(
            h.counts().dropped,
            8,
            "each of the nine replaced the one before"
        );
        go_tx.send(()).expect("the thread waits");
        let c = h.finish();
        assert_eq!((c.jobs, c.dropped), (2, 8), "{c:?}");
        assert_eq!(c.queued, 5 + 7, "the first job and the newest ran: {c:?}");
    }

    /// A hinter dropped with a job in its slot does not run it (the job names
    /// pages of a model that is going away): it is counted dropped. The job
    /// running at the drop ends; a helper releases it once the slot is closed,
    /// so the order is the same every run. Mutant: the drop joins with the
    /// pending job run (`ran` reads true, `dropped` 0).
    #[test]
    fn a_dropped_hinter_does_not_run_the_job_left_in_its_slot() {
        use std::sync::atomic::AtomicBool;
        let h = Hinter::start("hint-test").expect("the thread starts");
        let shared = Arc::clone(&h.shared);
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let (taken_tx, taken_rx) = mpsc::channel::<()>();
        h.send(Box::new(move |_: &Tally| {
            taken_tx.send(()).expect("the test waits");
            go_rx.recv().expect("the go");
        }));
        taken_rx.recv().expect("the thread took the first job");
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        h.send(Box::new(move |_: &Tally| {
            flag.store(true, Ordering::SeqCst)
        }));
        let watch = Arc::clone(&shared);
        let release = std::thread::spawn(move || {
            while !watch.slot().closed {
                std::thread::yield_now();
            }
            go_tx.send(()).expect("the first job waits");
        });
        drop(h);
        release.join().expect("the helper ends");
        let c = shared.tally.read();
        assert!(!ran.load(Ordering::SeqCst), "the pending job ran: {c:?}");
        assert_eq!((c.jobs, c.dropped), (1, 1), "{c:?}");
    }

    /// The spans of a warm mapping are counted resident and queue nothing
    /// (a unix `mincore` answer; Windows has none, its advice queues every
    /// span).
    #[cfg(unix)]
    #[test]
    fn warm_spans_are_resident() {
        let buf = vec![3u8; 1 << 16];
        let tally = Tally::default();
        hint_spans("test", &[Span::of(&buf)], &tally);
        let c = tally.read();
        assert_eq!(c.queued, 0, "{c:?}");
        assert!(c.resident >= buf.len() as u64, "{c:?}");
        assert_eq!(c.failed, 0, "{c:?}");
    }

    /// The lever's default is [`STEP_HINT_DEFAULT`]; `1` and `0` set it and
    /// any other value is refused by name (a bad value read as either would
    /// run the thread the user turned off, or not run what they turned on).
    /// Mutant: the default read as `true` on every platform, or a bad value
    /// taken as on.
    #[test]
    fn the_step_hint_lever_reads_unset_one_and_zero_and_refuses_the_rest() {
        let unset = || Err(std::env::VarError::NotPresent);
        for default in [false, true] {
            assert_eq!(parse_flag(HINT_STEP, unset(), default), default);
            assert!(parse_flag(HINT_STEP, Ok("1".into()), default));
            assert!(!parse_flag(HINT_STEP, Ok("0".into()), default));
        }
        assert_eq!(STEP_HINT_DEFAULT, cfg!(target_os = "linux"));
        let bad = std::panic::catch_unwind(|| parse_flag(HINT_STEP, Ok("yes".into()), true));
        let msg = *bad
            .expect_err("a bad value panics")
            .downcast::<String>()
            .unwrap();
        assert!(msg.contains("BLOOMERY_HINT_STEP=\"yes\""), "{msg}");
    }
}
