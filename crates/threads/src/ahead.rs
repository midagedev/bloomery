//! Work in a fixed order that threads of its own do ahead of the one reader that takes it, a part
//! at a time ([`Ahead`]): the reader waits for the part it needs next and for no other.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// Why [`Ahead::take`] has no part to give.
#[derive(Debug)]
pub enum AheadError<E> {
    /// A part failed: the first failure, given to the first taker it fails.
    Failed(E),
    /// No thread will do the part: a failure that was already given, a thread that panicked, or
    /// [`Ahead::stop`].
    Ended,
    /// The part was taken before, or is past the last.
    Taken,
}

/// Parts done in order by the threads in [`Ahead::work`], and taken in any order by
/// [`Ahead::take`]. A part is one thread's at a time: the worker's while it is done, then the
/// taker's.
pub struct Ahead<T, E> {
    parts: Vec<Mutex<Option<T>>>,
    next: AtomicUsize,
    state: Mutex<State<E>>,
    changed: Condvar,
}

struct State<E> {
    done: Vec<bool>,
    /// Set once no part that is not done will be: the first failure until it is given.
    ended: Option<Option<E>>,
}

/// The lock whatever a thread that held it did: every write under these locks is one assignment.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ends the work when it is dropped ([`Ahead::stop`]), whatever its holder does: a worker's, over a
/// part it may unwind from, so the reader does not wait for good; and the reader's
/// ([`Ahead::ends`]).
pub struct Ends<'a, T, E>(&'a Ahead<T, E>);

impl<T, E> Drop for Ends<'_, T, E> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

impl<T, E> Ahead<T, E> {
    #[must_use]
    pub fn new(parts: Vec<T>) -> Ahead<T, E> {
        Ahead {
            next: AtomicUsize::new(0),
            state: Mutex::new(State {
                done: vec![false; parts.len()],
                ended: None,
            }),
            changed: Condvar::new(),
            parts: parts.into_iter().map(|p| Mutex::new(Some(p))).collect(),
        }
    }

    /// Do parts with `f`, the first one no thread has started and then the next, until none is
    /// left or the work ended. A failure ends the work for every thread.
    pub fn work(&self, mut f: impl FnMut(&mut T) -> Result<(), E>) {
        while lock(&self.state).ended.is_none() {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = self.parts.get(i) else {
                return;
            };
            let Some(mut part) = lock(slot).take() else {
                continue;
            };
            let unwound = self.ends();
            let ran = f(&mut part);
            std::mem::forget(unwound);
            *lock(slot) = Some(part);
            let mut state = lock(&self.state);
            match ran {
                Ok(()) => state.done[i] = true,
                Err(e) => {
                    state.ended.get_or_insert(Some(e));
                }
            }
            self.changed.notify_all();
        }
    }

    /// Part `i` once it is done. A part done before the work ended is still given.
    pub fn take(&self, i: usize) -> Result<T, AheadError<E>> {
        let slot = self.parts.get(i).ok_or(AheadError::Taken)?;
        let mut state = lock(&self.state);
        while !state.done[i] {
            if let Some(failed) = &mut state.ended {
                return Err(failed.take().map_or(AheadError::Ended, AheadError::Failed));
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        lock(slot).take().ok_or(AheadError::Taken)
    }

    /// Start no further part: for a reader that will take no more.
    pub fn stop(&self) {
        lock(&self.state).ended.get_or_insert(None);
        self.changed.notify_all();
    }

    /// The work's end tied to the reader's: it ends when this is dropped, as the reader returns,
    /// fails or unwinds.
    #[must_use]
    pub fn ends(&self) -> Ends<'_, T, E> {
        Ends(self)
    }

    /// End the work for a thread that can do no part of it: `e` is given as a part's own failure
    /// is, to the first taker it fails, and to none where every part was done.
    pub fn fail(&self, e: E) {
        lock(&self.state).ended.get_or_insert(Some(e));
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::{Ahead, AheadError};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Every part reaches its taker done, once, whatever thread did it and in whatever order they
    /// are taken; a second take and one past the last are refused by name.
    #[test]
    fn a_taken_part_is_its_own_and_done() {
        let mut words = [0u32; 40];
        let ahead: Ahead<(usize, &mut [u32]), ()> =
            Ahead::new(words.chunks_mut(4).enumerate().collect());
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    ahead.work(|(i, w)| {
                        w.fill(*i as u32 + 1);
                        Ok(())
                    });
                });
            }
            for i in [9, 0, 5, 1, 2, 3, 4, 6, 7, 8] {
                let (at, w) = ahead.take(i).expect("a part done");
                assert_eq!((at, &*w), (i, &[i as u32 + 1; 4][..]));
            }
        });
        assert!(matches!(ahead.take(3), Err(AheadError::Taken)));
        assert!(matches!(ahead.take(10), Err(AheadError::Taken)));
    }

    /// A failure ends the work: the taker that waits for a part gets it, later ones find the work
    /// ended, a part done before stays to be taken, and no thread starts another.
    #[test]
    fn a_failure_reaches_the_taker_and_ends_the_work() {
        let started = AtomicUsize::new(0);
        let ahead: Ahead<usize, String> = Ahead::new((0..8).collect());
        ahead.work(|i| {
            started.fetch_add(1, Ordering::Relaxed);
            match *i {
                2 => Err("part 2".to_string()),
                _ => Ok(()),
            }
        });
        ahead.work(|_| Ok(()));
        assert_eq!(started.load(Ordering::Relaxed), 3);
        assert!(matches!(ahead.take(5), Err(AheadError::Failed(e)) if e == "part 2"));
        assert!(matches!(ahead.take(2), Err(AheadError::Ended)));
        assert_eq!(ahead.take(1).expect("done before the failure"), 1);
    }

    /// A reader that unwinds ends the work as one that returns does: the part under way is done and
    /// no other is started.
    #[test]
    fn a_reader_that_unwinds_ends_the_work() {
        struct Left<'a>(&'a std::sync::Barrier);
        impl Drop for Left<'_> {
            fn drop(&mut self) {
                self.0.wait();
            }
        }
        let (started, left) = (AtomicUsize::new(0), std::sync::Barrier::new(2));
        let ahead: Ahead<usize, ()> = Ahead::new((0..8).collect());
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            std::thread::scope(|s| {
                // Dropped behind the work's end, which the worker's second part waits for.
                let _left = Left(&left);
                let _ends = ahead.ends();
                s.spawn(|| {
                    ahead.work(|i| {
                        started.fetch_add(1, Ordering::Relaxed);
                        if *i == 1 {
                            left.wait();
                        }
                        Ok(())
                    });
                });
                ahead.take(0).expect("the first part");
                panic!("the reader's own panic");
            });
        }));
        assert!(ran.is_err());
        assert_eq!(started.load(Ordering::Relaxed), 2);
    }

    /// A thread that can do no part fails the taker of a part that is not done, with its reason and
    /// once; a reader whose parts were all done never hears of it.
    #[test]
    fn a_thread_that_can_do_nothing_fails_only_a_part_not_done() {
        let ahead: Ahead<usize, &str> = Ahead::new(vec![0, 1]);
        ahead.fail("no cpu to run on");
        assert!(matches!(
            ahead.take(1),
            Err(AheadError::Failed("no cpu to run on"))
        ));
        assert!(matches!(ahead.take(0), Err(AheadError::Ended)));
        let done: Ahead<usize, &str> = Ahead::new(vec![0, 1]);
        done.work(|_| Ok(()));
        done.fail("no cpu to run on");
        assert_eq!(
            [done.take(0), done.take(1)].map(|p| p.expect("done")),
            [0, 1]
        );
    }

    /// A taker that waits when the last worker unwinds, or when the work is stopped, is told so.
    #[test]
    fn a_waiting_taker_is_told_when_the_work_ends() {
        let ahead: Ahead<usize, ()> = Ahead::new(vec![0, 1]);
        std::thread::scope(|s| {
            let waits = s.spawn(|| ahead.take(1));
            let dies = s.spawn(|| ahead.work(|_| panic!("a part's own panic")));
            assert!(dies.join().is_err());
            assert!(matches!(waits.join().unwrap(), Err(AheadError::Ended)));
        });
        let idle: Ahead<usize, ()> = Ahead::new(vec![0]);
        std::thread::scope(|s| {
            let waits = s.spawn(|| idle.take(0));
            std::thread::sleep(Duration::from_millis(20));
            idle.stop();
            assert!(matches!(waits.join().unwrap(), Err(AheadError::Ended)));
        });
    }
}
