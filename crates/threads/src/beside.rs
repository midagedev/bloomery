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

/// How long the owner, its own work done, waits for an answer before it ends the process.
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

/// The helper's thread has ended, its call with it: that call gave no answer, and this helper makes no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ended;

impl std::fmt::Display for Ended {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the helper's thread has ended: its call panicked")
    }
}

impl std::error::Error for Ended {}

/// A helper thread and the one call it makes, joined on drop.
pub struct Beside {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    cpu: Option<usize>,
    /// [`ANSWER`], but for the tests.
    patience: Duration,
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

    /// Have the helper make its call with `arg` and run `own` meanwhile: what `own` returned and the call's answer,
    /// once both are done. The call is over when this returns and when `own` unwinds through it, so `arg` may point at
    /// what the caller holds across it.
    ///
    /// A call that panics ends the helper's thread: [`Ended`], for it and for every later one, which runs no `own`. What
    /// the call holds is dropped as the thread ends, so a guard in it can tell `own` at once.
    ///
    /// One call at a time: `&mut self` is what says so.
    ///
    /// # Aborts
    ///
    /// Ends the process, naming the helper on stderr, when the call has not returned [`ANSWER`] after `own` has,
    /// returned or unwound: the call may still read what `arg` points at, and no caller could free that.
    pub fn run<R>(&mut self, arg: *mut (), own: impl FnOnce() -> R) -> Result<(R, u32), Ended> {
        if self.ended() {
            return Err(Ended);
        }
        self.shared.arg.store(arg, Ordering::Relaxed);
        self.shared.state.store(HANDED, Ordering::Release);
        self.wake();
        let call = Handed { beside: self };
        let own = own();
        let answer = call.beside.answer();
        // The answer is read: the guard's drop would wait for it again.
        std::mem::forget(call);
        Ok((own, answer?))
    }

    fn ended(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    fn wake(&self) {
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }

    /// The answer of the call handed over, waited for.
    fn answer(&mut self) -> Result<u32, Ended> {
        let from = Instant::now();
        let mut spins = 0u32;
        while self.shared.state.load(Ordering::Acquire) != ANSWERED {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1 << 12) {
                if self.ended() {
                    return Err(Ended);
                }
                if from.elapsed() >= self.patience {
                    self.end_over_a_silent_call(from.elapsed());
                }
            }
            std::hint::spin_loop();
        }
        let answer = self.shared.answer.load(Ordering::Relaxed);
        self.shared.state.store(RESTING, Ordering::Relaxed);
        Ok(answer)
    }

    /// The process ended by name over a call that does not return ([`Beside::run`]).
    fn end_over_a_silent_call(&self, waited: Duration) -> ! {
        let name = self.thread.as_ref().and_then(|t| t.thread().name());
        eprintln!(
            "{}: the call handed to this helper has not returned {waited:?} after its owner's work, and what it reads \
             cannot be freed under it: the process ends here",
            name.unwrap_or("a helper")
        );
        std::process::abort()
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.shared.state.store(EXIT, Ordering::Release);
        self.wake();
        if let Some(t) = self.thread.take() {
            // A call that panicked has said so; the join is for the thread's end.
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
        // The owner's panic is on its way out and is the one reported.
        if let Err(ended) = self.beside.answer() {
            eprintln!("{ended}, and its owner unwound");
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
                shared.state.store(ANSWERED, Ordering::Release);
            }
            EXIT => return,
            // The owner's store comes before its unpark, so a store this load missed ends the park.
            _ => std::thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Beside, BesideError, Ended};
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
            let done = beside.run((&raw const word).cast_mut().cast(), || {
                begun.store(true, Ordering::Release);
                i
            });
            assert_eq!(done, Ok((i, 7 + i)), "call {i}");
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
        assert_eq!(beside.run(arg, || ()), Ok(((), 1)));
    }

    /// Raises its word when it is dropped: what a call holds to tell the owner's work that its thread has ended.
    struct Raise(Arc<AtomicBool>);

    impl Drop for Raise {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// A call that panics is told at once, to the owner's work by what the call held and to the owner by [`Ended`], and so
    /// is every later call; where the owner's work unwound, that panic comes out. Mutant: an `answer` that does not ask
    /// whether the thread has ended ends this process ten seconds later.
    #[test]
    fn a_helper_whose_call_panics_is_told_at_once() {
        for unwinds in [false, true] {
            let gone = Arc::new(AtomicBool::new(false));
            let raise = Raise(Arc::clone(&gone));
            let mut beside = Beside::spawn("beside-test", Placement::Float, move || {
                Ok::<_, ()>(move |_: *mut ()| {
                    let _held = &raise;
                    panic!("the call's own panic")
                })
            })
            .expect("a helper");
            let from = Instant::now();
            let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                beside.run(std::ptr::null_mut(), || {
                    assert!(sees(&gone), "the owner's work was not told");
                    if unwinds {
                        std::panic::resume_unwind(Box::new("the owner's"));
                    }
                })
            }));
            match first {
                Ok(r) => assert!(!unwinds && r == Err(Ended), "{r:?}"),
                Err(p) => assert_eq!(p.downcast_ref::<&str>(), Some(&"the owner's")),
            }
            assert_eq!(beside.run(std::ptr::null_mut(), || ()), Err(Ended));
            drop(beside);
            let took = from.elapsed();
            assert!(took < Duration::from_secs(2), "unwinds {unwinds}: {took:?}");
        }
    }

    /// A call that does not return ends the process by the helper's name, whether its owner's work returned or unwound:
    /// each in a process of its own. Mutant: an `answer` that waits without end leaves the child standing, which this test
    /// ends after twenty seconds.
    #[test]
    fn a_call_that_does_not_return_ends_the_process_by_name() {
        const CASE: &str = "BESIDE_TEST_SILENT";
        if let Some(case) = std::env::var_os(CASE) {
            let mut beside = Beside::spawn("beside-silent", Placement::Float, || {
                Ok::<_, ()>(|_: *mut ()| {
                    loop {
                        std::thread::park();
                    }
                })
            })
            .expect("a helper");
            beside.patience = Duration::from_millis(30);
            let _ = beside.run(std::ptr::null_mut(), || {
                assert!(case != "unwinds", "the owner's");
            });
            unreachable!("the run came back over a call that runs");
        }
        for case in ["returns", "unwinds"] {
            let mut child = std::process::Command::new(std::env::current_exe().expect("this test"))
                .args([
                    "--exact",
                    "beside::tests::a_call_that_does_not_return_ends_the_process_by_name",
                    "--nocapture",
                ])
                .env(CASE, case)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("the child starts");
            let from = Instant::now();
            while child.try_wait().expect("the child's state").is_none() {
                if from.elapsed() > Duration::from_secs(20) {
                    child.kill().expect("the child ends");
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let out = child.wait_with_output().expect("the child's output");
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{case}: {said}");
            assert!(
                said.contains("beside-silent: the call handed to this helper has not returned"),
                "{case}: {said}"
            );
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
