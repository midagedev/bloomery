//! A resident helper that makes one call at a time while its owner goes on with other work ([`Beside::run`]).
//!
//! The owner hands a pointer over and runs its own work at once; the helper makes the call with the pointer; the owner
//! has the call's answer before it returns. The helper parks between calls: one on the SMT sibling of a thread that
//! computes takes nothing of their core while it has no call to make, and a call starts with a thread's wake.

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::helper::{HelperError, Placement, spawn_helper};

/// The states of a helper: the owner moves it from [`RESTING`] to [`HANDED`] and, the answer read, back; the helper moves
/// it from [`HANDED`] to [`ANSWERED`].
const RESTING: u32 = 0;
const HANDED: u32 = 1;
const ANSWERED: u32 = 2;
const EXIT: u32 = 3;

/// How long the owner, its own work done, waits for an answer before it gives the helper up.
const ANSWER: Duration = Duration::from_secs(10);

/// What the owner and the helper share.
struct Shared {
    state: AtomicU32,
    /// The call's argument, valid in [`HANDED`].
    arg: AtomicPtr<()>,
    /// The call's answer, valid in [`ANSWERED`].
    answer: AtomicU32,
}

/// Why a [`Beside`] was not made.
#[derive(Debug)]
pub enum BesideError<E> {
    /// The helper was not placed.
    Helper(HelperError),
    /// What the helper runs first failed.
    Setup(E),
}

/// A call that was handed over and not answered.
struct Silent {
    /// The helper's thread has ended, its call with it; else the call may still run.
    ended: bool,
    waited: Duration,
}

impl std::fmt::Display for Silent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Silent { ended, waited } = self;
        write!(
            f,
            "a helper did not answer the call handed to it (ended: {ended}, waited {waited:?})"
        )
    }
}

/// A helper thread and the one call it makes, joined on drop.
pub struct Beside {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    cpu: Option<usize>,
    /// [`ANSWER`], but for the tests.
    patience: Duration,
    /// A call was not answered: no other is handed over, and the drop does not wait for the one that may still run.
    lost: bool,
}

impl Beside {
    /// A helper `name` placed as `at` ([`spawn_helper`]) that runs `setup` on itself and then makes the call `setup`
    /// returned, whenever one is handed over.
    pub fn spawn<E, C>(
        name: &str,
        at: Placement,
        setup: impl FnOnce() -> Result<C, E> + Send + 'static,
    ) -> Result<Beside, BesideError<E>>
    where
        E: Send + 'static,
        C: FnMut(*mut ()) -> u32,
    {
        let shared = Arc::new(Shared {
            state: AtomicU32::new(RESTING),
            arg: AtomicPtr::new(std::ptr::null_mut()),
            answer: AtomicU32::new(0),
        });
        let own = Arc::clone(&shared);
        let (ready_tx, ready_rx) = mpsc::channel();
        let (thread, cpu) = spawn_helper(name, at, move || match setup() {
            Ok(call) => {
                if ready_tx.send(Ok(())).is_ok() {
                    serve(&own, call);
                }
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        })
        .map_err(BesideError::Helper)?;
        let beside = Beside {
            shared,
            thread: Some(thread),
            cpu,
            patience: ANSWER,
            lost: false,
        };
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(beside),
            Ok(Err(e)) => Err(BesideError::Setup(e)),
            Err(_) => Err(BesideError::Helper(HelperError::Exited)),
        }
    }

    /// The cpu the helper is pinned to; `None` when it floats.
    #[must_use]
    pub fn cpu(&self) -> Option<usize> {
        self.cpu
    }

    /// Whether a call was not answered ([`Beside::run`]): this helper makes no other.
    #[must_use]
    pub fn lost(&self) -> bool {
        self.lost
    }

    /// Have the helper make its call with `arg` and run `own` meanwhile: what `own` returned and the call's answer,
    /// once both are done. The call is over when this returns and when `own` unwinds through it, so `arg` may point at
    /// what the caller holds across it; a helper that does not answer in [`ANSWER`] is the one exception.
    ///
    /// One call at a time: `&mut self` is what says so.
    ///
    /// # Panics
    ///
    /// Panics by name when the helper has ended or does not answer, whose call may then still hold `arg`, and on a helper
    /// lost that way before ([`Beside::lost`]). Where `own` unwound, its panic is the one that comes out, and a helper
    /// that did not answer is named on stderr.
    pub fn run<R>(&mut self, arg: *mut (), own: impl FnOnce() -> R) -> (R, u32) {
        assert!(
            !self.lost,
            "a helper lost to an earlier call makes no other"
        );
        self.shared.arg.store(arg, Ordering::Relaxed);
        self.shared.state.store(HANDED, Ordering::Release);
        self.wake();
        let call = Handed { beside: self };
        let own = own();
        let answer = call.beside.answer();
        // Before the panic below: the call is given up, and the guard's drop would wait for it again.
        std::mem::forget(call);
        match answer {
            Ok(answer) => (own, answer),
            Err(silent) => panic!("{silent}"),
        }
    }

    fn wake(&self) {
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }

    /// The answer of the call handed over, waited for; a helper that has ended or gives none in time is lost.
    fn answer(&mut self) -> Result<u32, Silent> {
        let from = Instant::now();
        let mut spins = 0u32;
        while self.shared.state.load(Ordering::Acquire) != ANSWERED {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1 << 12) {
                let ended = self.thread.as_ref().is_none_or(JoinHandle::is_finished);
                let waited = from.elapsed();
                if ended || waited >= self.patience {
                    self.lost = true;
                    return Err(Silent { ended, waited });
                }
            }
            std::hint::spin_loop();
        }
        let answer = self.shared.answer.load(Ordering::Relaxed);
        self.shared.state.store(RESTING, Ordering::Relaxed);
        Ok(answer)
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.shared.state.store(EXIT, Ordering::Release);
        self.wake();
        if let Some(t) = self.thread.take()
            && (!self.lost || t.is_finished())
        {
            // A call that panicked has said so; the join is for the thread's end. A lost helper whose call still runs
            // ends behind it, on its own.
            let _ = t.join();
        }
    }
}

/// A call handed over whose answer is not read yet: dropped by an unwinding owner, it waits for the call's end.
struct Handed<'a> {
    beside: &'a mut Beside,
}

impl Drop for Handed<'_> {
    fn drop(&mut self) {
        // The owner's panic is on its way out, and a second one here would end the process.
        if let Err(silent) = self.beside.answer() {
            eprintln!("{silent}, and its owner unwound");
        }
    }
}

/// The helper's loop.
fn serve(shared: &Shared, mut call: impl FnMut(*mut ()) -> u32) {
    loop {
        match shared.state.load(Ordering::Acquire) {
            HANDED => {
                let answer = call(shared.arg.load(Ordering::Relaxed));
                shared.answer.store(answer, Ordering::Relaxed);
                // An owner that gave the answer up and dropped the helper has written `EXIT` over the call: it stays.
                let _ = shared.state.compare_exchange(
                    HANDED,
                    ANSWERED,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
            EXIT => return,
            // The owner's store comes before its unpark, so a store this load missed ends the park.
            _ => std::thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Beside, BesideError};
    use crate::helper::Placement;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    /// Wait for `w`, for at most a second.
    fn sees(w: &AtomicBool) -> bool {
        let from = Instant::now();
        while !w.load(Ordering::Acquire) {
            if from.elapsed() > Duration::from_secs(1) {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    /// The owner's work runs while the call is being made: the call here ends only once that work has begun, so a
    /// helper whose owner waits for the answer first never sees it. Each call's answer is its own, over calls that
    /// follow at once and calls the helper has parked before. Mutants: `own` run behind the answer (the call's wait fails);
    /// the answer read without waiting (the last call's is returned); a call handed over without a wake.
    #[test]
    fn the_owner_works_while_the_call_runs() {
        let begun = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&begun);
        let mut beside = Beside::spawn("beside-test", Placement::Float, move || {
            Ok::<_, ()>(move |arg: *mut ()| {
                let met = sees(&seen);
                seen.store(false, Ordering::Release);
                // SAFETY: `arg` is the owner's word, held across `run`.
                let word = unsafe { &*arg.cast::<AtomicU32>() };
                u32::from(met) * word.fetch_add(1, Ordering::Relaxed)
            })
        })
        .expect("a helper");
        let word = AtomicU32::new(7);
        for i in 0..6 {
            if i > 3 {
                std::thread::sleep(Duration::from_millis(10));
            }
            let (own, answer) = beside.run((&raw const word).cast_mut().cast(), || {
                begun.store(true, Ordering::Release);
                i
            });
            assert_eq!((own, answer), (i, 7 + i), "call {i}");
        }
        assert_eq!(word.load(Ordering::Relaxed), 13);
    }

    /// An owner that unwinds leaves no call behind it: the word the call writes stands written once the panic is
    /// caught, and the helper takes the next call. Mutant: `Handed`'s drop without its wait.
    #[test]
    fn a_call_is_over_when_its_owner_unwinds() {
        let mut beside = Beside::spawn("beside-test", Placement::Float, || {
            Ok::<_, ()>(|arg: *mut ()| {
                std::thread::sleep(Duration::from_millis(30));
                // SAFETY: `arg` is the owner's word, held across `run`.
                unsafe { &*arg.cast::<AtomicU32>() }.fetch_add(1, Ordering::Relaxed)
            })
        })
        .expect("a helper");
        let word = AtomicU32::new(0);
        let arg = (&raw const word).cast_mut().cast();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            beside.run(arg, || std::panic::resume_unwind(Box::new("the owner's")))
        }));
        assert!(unwound.is_err());
        assert_eq!(word.load(Ordering::Relaxed), 1, "the call had ended");
        assert_eq!(beside.run(arg, || ()), ((), 1));
    }

    /// What `run` unwound with: a formatted panic's text, or the word a test threw.
    fn thrown(r: std::thread::Result<((), u32)>) -> String {
        let p = r.expect_err("the run unwinds");
        match p.downcast::<String>() {
            Ok(s) => *s,
            Err(p) => (*p.downcast::<&str>().expect("a word")).to_owned(),
        }
    }

    /// A helper that gives no answer, its thread ended by a call that panicked or its call still running past the owner's
    /// patience, is one panic with its name; where the owner's own work unwound, that panic comes out. Either way the
    /// helper is lost: the next call is refused by name, and the drop does not wait for the call that still runs.
    /// Mutants: a panic in the guard's drop (the process aborts); the loss not kept (the next call is handed over, and the
    /// drop waits for the one that runs).
    #[test]
    fn a_helper_without_an_answer_is_one_named_panic() {
        for (dies, unwinds) in [(true, false), (true, true), (false, false), (false, true)] {
            let case = format!("dies: {dies}, unwinds: {unwinds}");
            let go_on = Arc::new(AtomicBool::new(false));
            let left = Arc::new(AtomicBool::new(false));
            let (until, leaves) = (Arc::clone(&go_on), Arc::clone(&left));
            let mut beside = Beside::spawn("beside-test", Placement::Float, move || {
                Ok::<_, ()>(move |_: *mut ()| {
                    assert!(!dies, "the call's own panic");
                    let met = sees(&until);
                    leaves.store(true, Ordering::Release);
                    u32::from(met)
                })
            })
            .expect("a helper");
            if !dies {
                beside.patience = Duration::from_millis(30);
            }
            let run = |beside: &mut Beside, unwinds: bool| {
                thrown(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || {
                        beside.run(std::ptr::null_mut(), || {
                            if unwinds {
                                std::panic::resume_unwind(Box::new("the owner's"));
                            }
                        })
                    },
                )))
            };
            let first = run(&mut beside, unwinds);
            if unwinds {
                assert_eq!(first, "the owner's", "{case}");
            } else {
                let name = format!("a helper did not answer the call handed to it (ended: {dies}");
                assert!(first.starts_with(&name), "{case}: {first}");
            }
            assert!(beside.lost(), "{case}");
            let again = run(&mut beside, false);
            assert!(
                again.starts_with("a helper lost to an earlier call"),
                "{case}: {again}"
            );
            drop(beside);
            assert!(!left.load(Ordering::Acquire), "{case}: the drop waited");
            go_on.store(true, Ordering::Release);
        }
    }

    /// What the helper runs first can fail, by its own error, and no helper is left.
    #[test]
    fn a_setup_that_fails_is_the_spawns_error() {
        let made = Beside::spawn("beside-test", Placement::Float, || {
            Err::<fn(*mut ()) -> u32, _>("no context")
        });
        assert!(matches!(made, Err(BesideError::Setup("no context"))));
    }
}
