//! The workers under [`threads::Pool::keep_hot`]: a test binary of its own, because the guard
//! holds for the process's one pool and the parks it counts are the process's.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use threads::pool;

/// Wait up to `secs` for `done`; whether it came.
fn comes(secs: u64, done: impl Fn() -> bool) -> bool {
    let until = Instant::now() + Duration::from_secs(secs);
    while !done() {
        if Instant::now() > until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Under a guard no worker parks however long the pool idles, the ones parked before it are
/// woken, a dispatch in the stretch reaches every participant, and after the last guard the
/// workers park again. FAIL-first: a worker that does not read `hot` when its budget runs out
/// parks in the idle stretch, and a guard that wakes nobody leaves the parked ones parked, so
/// none is there to park again after a guard with no dispatch under it.
#[test]
fn a_guard_keeps_the_workers_from_parking_and_wakes_the_parked() {
    let p = pool();
    let workers = p.threads() - 1;
    if workers == 0 {
        return;
    }
    let parks = || p.stats().worker_parks as usize;
    assert!(
        comes(20, || parks() >= workers),
        "{} of {workers} idle workers parked",
        parks()
    );
    assert!(!p.hot());

    let woken = parks();
    let guard = p.keep_hot();
    std::thread::sleep(Duration::from_millis(50));
    drop(guard);
    assert!(
        comes(20, || parks() >= woken + workers),
        "{} of {workers} parked workers woke for the guard and parked after it",
        parks() - woken
    );

    let outer = p.keep_hot();
    let inner = p.keep_hot();
    // A worker on its way to park when the guard went up may still count one.
    std::thread::sleep(Duration::from_millis(50));
    let before = parks();
    std::thread::sleep(Duration::from_millis(200));
    assert!(p.hot());
    assert_eq!(parks(), before, "a worker parked under the guard");

    let ran = AtomicUsize::new(0);
    p.for_each_chunk(p.threads(), |c| {
        ran.fetch_add(c.len(), Ordering::Relaxed);
    });
    assert_eq!(ran.load(Ordering::Relaxed), p.threads());

    drop(inner);
    assert!(p.hot(), "one guard of two still holds");
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(parks(), before, "a worker parked under the outer guard");

    drop(outer);
    assert!(!p.hot());
    assert!(
        comes(20, || parks() >= before + workers),
        "{} of {workers} workers parked after the guard",
        parks() - before
    );
}
