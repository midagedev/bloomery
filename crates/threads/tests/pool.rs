//! Gate tests for the resident pool: partition exactness, coverage,
//! repeated-call barrier health, panic propagation, the park and wake
//! handshake on both sides, concurrent callers with panicking jobs, the count
//! of a contended dispatch's wait, and (hw_) topology.
//!
//! The pure tests (everything but `hw_topology`) run in the default loop:
//! they need no pinning to be correct — an unpinned pool must produce
//! identical partitions and coverage. `hw_` is `#[ignore]`d per the repo
//! convention (`cargo nextest` is not installed on the box, so run this file
//! with `cargo test -p bloomery-threads --test pool -- --include-ignored
//! --nocapture` via `tools/box.sh`, i.e. `just gate-threads`).

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use threads::{CcdMap, chunks, pool};

/// Exhaustive partition check: every `n` in 0..=257 against every `threads`
/// in 1..=64 — chunks are contiguous, ascending, non-overlapping, their union
/// is exactly `0..n`, the count is exactly `threads`, and lengths differ by at
/// most 1. Also: the same `(n, threads)` yields the identical Vec twice.
#[test]
fn chunks_partition_exhaustive() {
    for n in 0..=257usize {
        for t in 1..=64usize {
            let cs = chunks(n, t);
            assert_eq!(cs.len(), t, "n={n} t={t}: chunk count");
            assert_eq!(cs[0].start, 0, "n={n} t={t}: first chunk starts at 0");
            for w in cs.windows(2) {
                assert_eq!(
                    w[0].end, w[1].start,
                    "n={n} t={t}: chunks must be contiguous, non-overlapping, ascending"
                );
            }
            assert_eq!(cs[t - 1].end, n, "n={n} t={t}: union must be exactly 0..n");
            let maxlen = cs.iter().map(Range::len).max().unwrap();
            let minlen = cs.iter().map(Range::len).min().unwrap();
            assert!(
                maxlen - minlen <= 1,
                "n={n} t={t}: lengths {minlen}..{maxlen} differ by more than 1"
            );
            assert_eq!(
                cs,
                chunks(n, t),
                "n={n} t={t}: partition must be deterministic"
            );
        }
    }
}

/// Every index of `0..n` is visited exactly once. 10944 is this model's
/// `ffn_up` row count; 31/32/33 straddle the thread count on the box.
#[test]
fn for_each_chunk_covers() {
    for &n in &[0usize, 1, 31, 32, 33, 10944] {
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        pool().for_each_chunk(n, |c: Range<usize>| {
            for i in c {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(
                h.load(Ordering::Relaxed),
                1,
                "n={n}: index {i} must be visited exactly once"
            );
        }
    }
}

/// 10000 consecutive dispatches on the same pool, coverage checked every
/// time — a barrier that drifts out of step (missed wake, double arrival)
/// fails here, not just once at the end.
#[test]
fn repeated_calls_stay_correct() {
    let p = pool();
    for it in 0..10000usize {
        let n = 33 + it % 7;
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        p.for_each_chunk(n, |c: Range<usize>| {
            for i in c {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), 1, "iter {it}: index {i}");
        }
    }
}

/// A panicking chunk must (a) reach the caller and (b) leave the pool
/// usable. The body runs in a helper thread with a 30 s channel timeout so a
/// stranded barrier fails the test instead of hanging it.
#[test]
fn panic_propagates_and_pool_survives() {
    let (tx, rx) = mpsc::channel();
    let body = std::thread::spawn(move || {
        let p = pool();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            p.for_each_chunk(64, |c: Range<usize>| {
                if c.contains(&7) {
                    panic!("boom in chunk {c:?}");
                }
            });
        }));
        assert!(r.is_err(), "the worker's panic must reach the caller");
        // The very next dispatch must work — the barrier survived the panic.
        let hits: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
        p.for_each_chunk(64, |c: Range<usize>| {
            for i in c {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), 1, "post-panic: index {i}");
        }
        tx.send(()).unwrap();
    });
    match rx.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(()) => body.join().expect("panic-test body"),
        Err(_) => panic!("pool stuck for 30 s after a chunk panic (barrier deadlock?)"),
    }
}

/// Nesting `for_each_chunk` inside a chunk closure deadlocks — from a worker on
/// the dispatch mutex the caller holds, from the calling thread (which runs the
/// last chunk itself) on the mutex it holds already. Either way a hang with no
/// message. The pool asserts instead, and this proves the assertion fires — on
/// the caller's own chunk too, not just the resident workers.
///
/// The watchdog matters here more than anywhere: if the assertion is ever removed,
/// this test does not fail, it hangs — so the 30 s channel is the actual gate.
#[test]
fn nested_dispatch_asserts_instead_of_hanging() {
    let (tx, rx) = mpsc::channel();
    let body = std::thread::spawn(move || {
        let p = pool();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            p.for_each_chunk(64, |_c: Range<usize>| {
                p.for_each_chunk(8, |_: Range<usize>| {});
            });
        }));
        tx.send(r.is_err()).unwrap();
    });
    match rx.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(fired) => {
            body.join().expect("nested-dispatch body");
            assert!(
                fired,
                "a nested for_each_chunk must panic, not succeed silently"
            );
        }
        Err(_) => {
            panic!("nested for_each_chunk deadlocked for 30 s — the reentrancy assert is gone")
        }
    }
}

/// Runs `body` on a thread of its own and fails the test, naming `what`, if
/// it has not returned within `secs`: a lost wake-up in the pool hangs rather
/// than fails, and this timeout is what turns the hang into a failure. A
/// panic in `body` is rethrown here as it was.
fn within(secs: u64, what: &'static str, body: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        body();
        tx.send(()).expect("the watchdog waits for this send");
    });
    match rx.recv_timeout(Duration::from_secs(secs)) {
        Ok(()) => handle.join().expect(what),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{what}: no return within {secs} s (a lost wake-up in the pool?)")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let p = handle
                .join()
                .expect_err("the body drops its sender unsent only by panicking");
            std::panic::resume_unwind(p)
        }
    }
}

/// One dispatch of `n` on the process pool that counts every index it
/// visits; the counts, index by index.
fn visit(n: usize) -> Vec<u32> {
    let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    pool().for_each_chunk(n, |c: Range<usize>| {
        for i in c {
            hits[i].fetch_add(1, Ordering::Relaxed);
        }
    });
    hits.into_iter().map(AtomicU32::into_inner).collect()
}

/// Whether the workers park when idle under this environment: a pool with
/// workers and the default `BLOOMERY_SPIN` (20000 spin iterations, far
/// shorter than these tests' idle gaps and sleeps). A spin the environment
/// set may be long enough that nothing parks within a test.
fn parks_expected() -> bool {
    pool().threads() > 1 && std::env::var_os("BLOOMERY_SPIN").is_none()
}

/// The reentrancy assertion holds on every nested call, not only the first:
/// a resident worker keeps its mark for its whole life, so after a caught
/// nested-dispatch panic a second nested call asserts again instead of
/// deadlocking, and a plain dispatch after both still covers its range.
#[test]
fn nested_dispatch_asserts_again_after_a_caught_one() {
    within(30, "nested dispatch, twice", || {
        let p = pool();
        for round in 0..2 {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.for_each_chunk(64, |_c: Range<usize>| {
                    p.for_each_chunk(8, |_: Range<usize>| {});
                });
            }));
            assert!(
                r.is_err(),
                "round {round}: a nested for_each_chunk must panic, not succeed silently"
            );
        }
        let hits = visit(64);
        assert!(
            hits.iter().all(|&h| h == 1),
            "after two caught nested panics every index is visited once: {hits:?}"
        );
    });
}

/// Workers that ran out of spin and parked on the condvar are woken by the
/// next dispatch, every time: the dispatcher bumps `seq` THEN reads
/// `parked`, a parking worker raises `parked` THEN rechecks `seq`, and a
/// pairing that misses hangs here. Each round idles until the park counter
/// moves (the other tests of this binary may keep the pool warm a while)
/// and then dispatches; a round whose park the counter did not show within
/// two seconds still checks coverage, and at least one round must have
/// dispatched onto parked workers.
#[test]
fn parked_workers_wake_for_every_dispatch() {
    within(120, "dispatch to parked workers", || {
        let p = pool();
        let mut onto_parked = 0usize;
        for round in 0..5usize {
            if parks_expected() {
                let before = p.stats().worker_parks;
                let deadline = Instant::now() + Duration::from_secs(2);
                while p.stats().worker_parks == before && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if p.stats().worker_parks > before {
                    onto_parked += 1;
                }
            }
            let hits = visit(33 + round);
            assert!(
                hits.iter().all(|&h| h == 1),
                "round {round}: every index once after an idle gap: {hits:?}"
            );
        }
        if parks_expected() {
            assert!(
                onto_parked > 0,
                "no round saw a worker park first, so none tested the wake path"
            );
        }
    });
}

/// A dispatcher whose workers outlast its spin parks on `cv_done`, and the
/// worker that finishes wakes it: the dispatcher raises `dispatcher_parked`
/// THEN rechecks every mark, a worker stores its mark THEN reads the flag.
/// Worker 0's chunk (index 0 of a range one index per participant) sleeps
/// far past the spin budget while the caller's own chunk returns at once,
/// so the dispatcher must park; a pairing that misses hangs here.
#[test]
fn a_slow_worker_chunk_parks_the_dispatcher_and_wakes_it() {
    within(60, "dispatcher parked behind a slow chunk", || {
        let p = pool();
        let before = p.stats().dispatcher_parks;
        let n = p.threads();
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        p.for_each_chunk(n, |c: Range<usize>| {
            if c.start == 0 && !c.is_empty() && n > 1 {
                std::thread::sleep(Duration::from_millis(50));
            }
            for i in c {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(
            hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
            "every participant's index is visited once"
        );
        if parks_expected() {
            assert!(
                p.stats().dispatcher_parks > before,
                "50 ms of worker 0 outlasts the default spin, so the dispatcher parked"
            );
        }
    });
}

/// Claiming jobs mixed with chunk jobs, from parked workers and from spinning ones: every unit
/// once, no call of a job after the job has returned (its closure and counters are the caller's
/// stack, and the next job reuses it), and a panic in a claimed unit reaches the caller.
/// FAIL-first: a worker that begins a job without its mark runs a later job's closure, or this
/// one's after it is gone.
#[test]
fn claiming_jobs_run_each_unit_once_and_nothing_late() {
    within(60, "mixed claiming and chunk jobs", || {
        let p = pool();
        for it in 0..20_000usize {
            if it % 4000 == 0 {
                // Long enough for the workers to park.
                std::thread::sleep(Duration::from_millis(5));
            }
            let units = it % 97;
            let live = AtomicU32::new(0xA11E);
            let next = AtomicU32::new(0);
            let hits: [AtomicU32; 97] = std::array::from_fn(|_| AtomicU32::new(0));
            p.for_each_claiming(p.threads(), |c| {
                assert_eq!(live.load(Ordering::SeqCst), 0xA11E, "a call after its job");
                assert_eq!(c.len(), 1);
                loop {
                    let u = next.fetch_add(1, Ordering::Relaxed) as usize;
                    if u >= units {
                        break;
                    }
                    hits[u].fetch_add(1, Ordering::Relaxed);
                }
            });
            live.store(0xDEAD, Ordering::SeqCst);
            for (u, h) in hits.iter().enumerate() {
                let want = u32::from(u < units);
                assert_eq!(h.load(Ordering::Relaxed), want, "iter {it}: unit {u}");
            }
            if it % 3 == 0 {
                let hits = visit(33 + it % 7);
                assert!(hits.iter().all(|&h| h == 1), "iter {it}: a chunk job after");
            }
            if it % 1000 == 999 {
                let next = AtomicU32::new(0);
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    p.for_each_claiming(p.threads(), |_| {
                        loop {
                            let u = next.fetch_add(1, Ordering::Relaxed);
                            if u >= 50 {
                                break;
                            }
                            assert_ne!(u, 25, "the planted unit");
                        }
                    });
                }));
                assert!(caught.is_err(), "iter {it}: the planted panic was lost");
            }
        }
    });
}

/// A claiming job's join waits for every worker inside its call when a call panics, one of
/// theirs or the calling thread's own: the closure they run is the caller's stack. The panic then
/// reaches the caller, no worker enters later, and the pool runs the next jobs. FAIL-first: a
/// join that shuts out a worker that has begun returns while it is inside; a worker's panic that
/// is not recorded is lost.
#[test]
fn a_claiming_job_that_panics_waits_for_the_workers_inside_it() {
    within(60, "claiming jobs with a panicking call", || {
        let p = pool();
        if p.threads() < 2 {
            return;
        }
        let own = p.threads() - 1;
        for it in 0..200usize {
            let planted = ["a worker's call", "the caller's call"][it % 2];
            let (inside, left) = (AtomicU32::new(0), AtomicU32::new(0));
            let go = AtomicU32::new(0);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.for_each_claiming(p.threads(), |c| {
                    if c.start == own {
                        while inside.load(Ordering::SeqCst) == 0 {
                            std::hint::spin_loop();
                        }
                        go.store(1, Ordering::SeqCst);
                        assert!(it % 2 == 0, "{planted}");
                        return;
                    }
                    let first = inside.fetch_add(1, Ordering::SeqCst) == 0;
                    while go.load(Ordering::SeqCst) == 0 {
                        std::hint::spin_loop();
                    }
                    // The calling thread is in its join by now.
                    std::thread::sleep(Duration::from_micros(200));
                    left.fetch_add(1, Ordering::SeqCst);
                    assert!(it % 2 == 1 || !first, "{planted}");
                });
            }));
            let (entered, gone) = (inside.load(Ordering::SeqCst), left.load(Ordering::SeqCst));
            assert_eq!(gone, entered, "iter {it}: {planted} left workers inside");
            let payload = caught.expect_err("the planted panic was lost");
            let said = payload.downcast_ref::<String>().map(String::as_str);
            assert_eq!(said, Some(planted), "iter {it}");
            let hits = visit(61);
            assert!(hits.iter().all(|&h| h == 1), "iter {it}: a chunk job after");
            let next = AtomicU32::new(0);
            p.for_each_claiming(p.threads(), |_| {
                while next.fetch_add(1, Ordering::Relaxed) < 40 {}
            });
            assert!(
                next.load(Ordering::Relaxed) >= 40,
                "iter {it}: a claiming job after"
            );
            assert_eq!(
                inside.load(Ordering::SeqCst),
                entered,
                "iter {it}: a late call"
            );
        }
    });
}

/// Callers on four threads dispatch back to back while some of their jobs
/// panic in one chunk, and every dispatch sees exactly its own outcome: a
/// planned panic reaches its caller, a dispatch that planned none never
/// replays another job's panic (the dispatch that replays one clears its
/// flag before the next dispatch can start), and every index of a panic-free
/// dispatch is visited once.
#[test]
fn concurrent_callers_and_panics_keep_each_dispatch_its_own() {
    within(120, "concurrent callers with panicking jobs", || {
        let callers: Vec<_> = (0..4usize)
            .map(|j| {
                std::thread::spawn(move || {
                    let p = pool();
                    for i in 0..150usize {
                        let n = 40 + (i + j) % 9;
                        let boom = (i + j) % 15 == 7;
                        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            p.for_each_chunk(n, |c: Range<usize>| {
                                for k in c {
                                    if boom && k == n / 2 {
                                        panic!("caller {j} dispatch {i}: the planned panic");
                                    }
                                    hits[k].fetch_add(1, Ordering::Relaxed);
                                }
                            });
                        }));
                        assert_eq!(
                            r.is_err(),
                            boom,
                            "caller {j} dispatch {i}: a dispatch panics exactly when it planned to"
                        );
                        if !boom {
                            assert!(
                                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                                "caller {j} dispatch {i}: every index once"
                            );
                        }
                    }
                })
            })
            .collect();
        for c in callers {
            c.join().expect("a caller thread");
        }
    });
}

/// A dispatch that finds another caller's job holding the pool is counted
/// with its wait: a job on another thread holds the dispatch for its chunks'
/// sleep, and this thread's dispatch, started once that job is inside its
/// chunks, waits for it — `dispatch_waits` moves by at least one and
/// `dispatch_wait_ns` by at least part of the sleep. A pool of one thread
/// takes no lock and counts nothing.
#[test]
fn a_contended_dispatch_counts_its_wait() {
    let p = pool();
    let before = p.stats();
    let (inside, entered) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        pool().for_each_chunk(pool().threads(), |c: Range<usize>| {
            if c.start == 0 {
                inside.send(()).unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        });
    });
    entered
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("the holding job entered its chunks");
    p.for_each_chunk(1, |_: Range<usize>| {});
    holder.join().expect("the holding job");
    let after = p.stats();
    if p.threads() == 1 {
        assert_eq!(
            after.dispatch_waits, before.dispatch_waits,
            "one thread: no lock"
        );
        return;
    }
    assert!(
        after.dispatch_waits > before.dispatch_waits,
        "the contended dispatch was counted: {before:?} -> {after:?}"
    );
    assert!(
        after.dispatch_wait_ns - before.dispatch_wait_ns >= 10_000_000,
        "its wait covers part of the holder's 50 ms: {before:?} -> {after:?}"
    );
}

/// Reads the real /sys topology. Asserted strongly but portably: at least one
/// CCD group, every group non-empty, no duplicate cpu ids. On the box this
/// prints 4 groups of 8 primaries + 8 siblings and threads=32 — that shape is
/// verified by eye in the gate output (`--nocapture`), not asserted, so the
/// gate also runs on other machines.
#[test]
#[ignore = "hw: reads /sys/devices/system/cpu topology, meaningful on the box"]
fn hw_topology() {
    let p = pool();
    println!(
        "hw_topology: threads={} pin_failed={}",
        p.threads(),
        p.pin_failed()
    );
    let topo = p.topology();
    for (i, g) in topo.iter().enumerate() {
        println!("hw_topology: ccd{i} cpus={g:?}");
    }
    assert!(!topo.is_empty(), "at least one CCD group");
    for (i, g) in topo.iter().enumerate() {
        assert!(!g.is_empty(), "ccd{i} must be non-empty");
    }
    let mut all: Vec<u32> = topo.iter().flatten().copied().collect();
    let n = all.len();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), n, "no duplicate cpu ids across CCD groups");
    assert!(!p.pin_failed(), "pinning must succeed on the box");
}

/// The map's rule, restated: participant `t` is on CCD `t % ccds` as that
/// CCD's `t / ccds`-th participant. Over every thread and CCD count up to
/// 64 the participants fill each CCD's ranks exactly once, a CCD holds
/// `threads / ccds` participants (the first `threads % ccds` CCDs one more),
/// the CCD-major lanes run CCD 0's ranks first, and the lane's CCD is the
/// participant's.
#[test]
fn ccd_map_places_participants_by_the_pinning_rule() {
    for threads in 1..=64usize {
        for ccds in 1..=16usize {
            let m = CcdMap::new(threads, ccds, 0);
            let mut seen = vec![false; threads];
            for t in 0..threads {
                assert_eq!(m.ccd_of(t), t % ccds, "threads={threads} ccds={ccds} t={t}");
                assert_eq!(
                    m.rank_of(t),
                    t / ccds,
                    "threads={threads} ccds={ccds} t={t}"
                );
                assert!(m.rank_of(t) < m.width(m.ccd_of(t)));
                let lane = m.lane_of(t);
                assert!(
                    !std::mem::replace(&mut seen[lane], true),
                    "lane {lane} twice"
                );
                assert_eq!(m.lane_ccd(lane), m.ccd_of(t));
            }
            let widths: Vec<usize> = (0..ccds).map(|c| m.width(c)).collect();
            assert_eq!(widths.iter().sum::<usize>(), threads);
            for (c, &w) in widths.iter().enumerate() {
                let want = threads / ccds + usize::from(c < threads % ccds);
                assert_eq!(w, want, "threads={threads} ccds={ccds} ccd {c}");
                assert_eq!(m.first_lane(c), widths[..c].iter().sum::<usize>());
            }
            assert_eq!(m.first_lane(ccds), threads);
            assert_eq!(m.active(), ccds.min(threads));
        }
    }
}

/// A CCD's share of a matrix's units is as wide as its participants are
/// many: 30 threads on four CCDs are 8/8/7/7, so 300 units cut 80/80/70/70
/// (four equal quarters would give every CCD 75), 8 threads on three CCDs
/// are 3/3/2, so 80 units cut 30/30/20. Every span count partitions `0..n`
/// in CCD order, its edges at `n · first_lane(c) / threads` rounded down.
///
/// PIN(2026-10-10): the share was the sum of the pool's own chunks of the
/// CCD's lanes, which hands the `n % threads` remainder units to the first
/// lanes — CCD 0's, then CCD 1's — of every matrix of a dispatch: 80 units on
/// 32 threads and four CCDs were 24/24/16/16 (3/3/2/2 a participant, CCD 0 and
/// 1 +50 % of the least), 80 on 30 threads 24/24/18/14. A floor of a
/// proportional edge is within one unit of the ideal: for `x = n · w / T`,
/// `floor(a + x) − floor(a)` is `floor(x)` or `ceil(x)`, so a CCD of `w` of
/// the `T` participants holds `len` units with `|len · T − n · w| < T`, and a
/// participant `len / w` units within `1 / w` of the mean `n / T`. FAIL-first:
/// the chunk-sum share reads 24 units for CCD 0 at `n = 80`, `T = 32`, where
/// the bound allows 20 ± 1.
#[test]
fn ccd_spans_follow_the_participants_per_ccd() {
    let lens =
        |m: CcdMap, n: usize| -> Vec<usize> { (0..m.ccds()).map(|c| m.span(n, c).len()).collect() };
    assert_eq!(lens(CcdMap::new(30, 4, 0), 300), [80, 80, 70, 70]);
    assert_eq!(lens(CcdMap::new(8, 3, 0), 80), [30, 30, 20]);
    assert_eq!(lens(CcdMap::new(32, 4, 0), 2048), [512; 4]);
    assert_eq!(lens(CcdMap::new(3, 4, 0), 30), [10, 10, 10, 0]);
    // The shapes of a routed expert's matrices that no thread count divides:
    // 80 row-lane groups (640 rows of Q3_K gates and ups) on 32 threads are
    // 2.5 groups a participant on every CCD, not 3/3/2/2; 640 rows, 256 and 80
    // groups on 30 threads stay within the bound.
    assert_eq!(lens(CcdMap::new(32, 4, 0), 80), [20; 4]);
    assert_eq!(lens(CcdMap::new(30, 4, 0), 640), [170, 171, 149, 150]);
    assert_eq!(lens(CcdMap::new(30, 4, 0), 256), [68, 68, 60, 60]);
    assert_eq!(lens(CcdMap::new(30, 4, 0), 80), [21, 21, 19, 19]);
    for (threads, ccds) in [
        (1, 1),
        (8, 3),
        (24, 4),
        (30, 4),
        (32, 4),
        (7, 5),
        (64, 16),
        (3, 8),
    ] {
        let m = CcdMap::new(threads, ccds, 0);
        for n in 0..=700usize {
            let mut at = 0;
            for c in 0..ccds {
                let s = m.span(n, c);
                assert_eq!(
                    s.start, at,
                    "threads={threads} ccds={ccds} n={n} ccd {c}: contiguous"
                );
                at = s.end;
                assert_eq!(
                    s.start,
                    n * m.first_lane(c) / threads,
                    "threads={threads} ccds={ccds} n={n} ccd {c}: the proportional edge"
                );
                let w = m.width(c);
                assert!(
                    (s.len() * threads).abs_diff(n * w) < threads,
                    "threads={threads} ccds={ccds} n={n} ccd {c}: {} units for {w} of {threads} participants",
                    s.len()
                );
            }
            assert_eq!(
                at, n,
                "threads={threads} ccds={ccds} n={n}: the spans cover 0..n"
            );
        }
    }
}

/// The map against the machine: on the box every worker's pinned cpu is in
/// the L3 group of the CCD the map names for it, the caller's too once it is
/// pinned, no core holds two participants while an allowed core is free and
/// no cpu while the topology has a cpu for each (also under a mask that
/// leaves its groups unequal in cores or cpus), the L3 bytes are
/// read, and a spread over the pool's own groups is what the pool reports.
/// An independent path from the rule's restatement above: the cpus come from
/// `sched_setaffinity`'s arguments.
#[test]
#[ignore = "hw: pins the calling thread and reads /sys/devices/system/cpu topology, meaningful on the box"]
fn hw_ccd_map_matches_the_pins() {
    let p = pool();
    assert!(p.pin_caller(), "pinning must succeed on the box");
    let map = p.ccd_map().expect("every participant is pinned");
    let topo = p.topology();
    assert_eq!(map.threads(), p.threads());
    assert_eq!(map.ccds(), topo.len());
    let mut pins = Vec::new();
    for t in 0..p.threads() {
        let cpu = if t + 1 < p.threads() {
            p.worker_cpu(t).expect("a pinned worker has a cpu") as u32
        } else {
            u32::try_from(p.caller_cpu()).unwrap()
        };
        pins.push(cpu);
        assert!(
            topo[map.ccd_of(t)].contains(&cpu),
            "participant {t} is pinned to cpu {cpu}, outside CCD {} {:?}",
            map.ccd_of(t),
            topo[map.ccd_of(t)]
        );
    }
    println!("hw_ccd_map: pins={pins:?} groups={topo:?}");
    // A core by its lowest cpu, its SMT sibling's or its own.
    let core = |c: &u32| {
        let c = *c as usize;
        threads::helper::sibling_of(c).map_or(c, |s| s.min(c))
    };
    let distinct = |cpus: &[u32]| {
        let mut cores: Vec<usize> = cpus.iter().map(core).collect();
        cores.sort_unstable();
        cores.dedup();
        cores.len()
    };
    assert_eq!(
        distinct(&pins),
        p.threads().min(distinct(&p.plan().allowed)),
        "a core holds two participants while an allowed core is free"
    );
    let cpus: usize = topo.iter().map(Vec::len).sum();
    pins.sort_unstable();
    pins.dedup();
    assert_eq!(
        pins.len(),
        p.threads().min(cpus),
        "a cpu holds two participants"
    );
    println!(
        "hw_ccd_map: threads={} ccds={} widths={:?} l3_bytes={}",
        map.threads(),
        map.ccds(),
        (0..map.ccds()).map(|c| map.width(c)).collect::<Vec<_>>(),
        map.l3_bytes()
    );
    assert!(map.l3_bytes() > 0, "the box's sysfs names its L3 size");
}
