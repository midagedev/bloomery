//! What a load tells the start that runs it: how many bytes it has placed of how many it will,
//! and which step of the load it is in.
//!
//! The loader owns the count. Its staging ring says how many bytes it will place when it is made
//! ([`expect`]) and how many it has staged as each piece goes ([`placed`]); the load's own steps
//! say where it is ([`step`]). The start that answers `/health` meanwhile installs one hook
//! ([`on_change`]), which every change calls with the whole count, so what the answer says is what
//! the loader counted, never a clock's estimate. The hook runs under the count's lock, so it sees
//! the counts in the order they were made; it must not call back in here.

use std::sync::{Mutex, OnceLock, PoisonError};

/// What a load is doing now: the word `/health` carries as `step`. An allocation has no progress
/// to count, so only [`Step::Weights`] moves the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The weights are being uploaded.
    Weights,
    /// The KV cache and the buffers beside it are being allocated.
    Kv,
    /// The step's graphs are being captured.
    Graphs,
}

impl Step {
    /// The word `/health` carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Step::Weights => "weights",
            Step::Kv => "kv",
            Step::Graphs => "graphs",
        }
    }
}

/// A load's count: the bytes placed of the bytes expected, and the step it is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// Bytes placed so far; never more than `total`.
    pub done: u64,
    /// Bytes the loads that began so far will place.
    pub total: u64,
    /// The step the load is in; `None` before any load began.
    pub step: Option<Step>,
}

type Hook = Box<dyn Fn(Count) + Send + Sync>;

/// A load's count and the hook that follows it.
pub struct Tally {
    count: Mutex<Count>,
    hook: OnceLock<Hook>,
}

impl Tally {
    /// An empty tally with no hook.
    #[must_use]
    pub const fn new() -> Tally {
        Tally {
            count: Mutex::new(Count {
                done: 0,
                total: 0,
                step: None,
            }),
            hook: OnceLock::new(),
        }
    }

    /// Installs what runs at every change (once; a second call is ignored), first with the count
    /// held now.
    pub fn on_change(&self, hook: impl Fn(Count) + Send + Sync + 'static) {
        let held = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        if self.hook.set(Box::new(hook)).is_ok()
            && let Some(hook) = self.hook.get()
        {
            hook(*held);
        }
    }

    /// A load that will place `bytes` more begins: the total grows by them, and the step is
    /// [`Step::Weights`].
    pub fn expect(&self, bytes: u64) {
        self.change(|c| {
            c.total = c.total.saturating_add(bytes);
            c.step = Some(Step::Weights);
        });
    }

    /// The loader placed `bytes`: the count of placed bytes grows by them, up to the total, so a
    /// ring that stages more than it said it would never reads past the end.
    pub fn placed(&self, bytes: u64) {
        self.change(|c| c.done = c.done.saturating_add(bytes).min(c.total));
    }

    /// The load is in `step` now.
    pub fn step(&self, step: Step) {
        self.change(|c| c.step = Some(step));
    }

    /// The count now.
    #[must_use]
    pub fn count(&self) -> Count {
        *self.count.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, f: impl FnOnce(&mut Count)) {
        let mut held = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        let before = *held;
        f(&mut held);
        if *held != before
            && let Some(hook) = self.hook.get()
        {
            hook(*held);
        }
    }
}

impl Default for Tally {
    fn default() -> Tally {
        Tally::new()
    }
}

/// The process's load count: the one the loaders write and the start follows.
pub static LOAD: Tally = Tally::new();

/// [`Tally::on_change`] of the process's count.
pub fn on_change(hook: impl Fn(Count) + Send + Sync + 'static) {
    LOAD.on_change(hook);
}

/// [`Tally::expect`] of the process's count.
pub fn expect(bytes: u64) {
    LOAD.expect(bytes);
}

/// [`Tally::placed`] of the process's count.
pub fn placed(bytes: u64) {
    LOAD.placed(bytes);
}

/// [`Tally::step`] of the process's count.
pub fn step(step: Step) {
    LOAD.step(step);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A tally's hook sees every change, in order, with the whole count; a change that moves
    /// nothing (a read past the total) is not announced; the placed bytes stop at the total; the
    /// step follows the load.
    #[test]
    fn a_tallys_hook_sees_each_change_in_order_and_done_stops_at_total() {
        let tally = Tally::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        tally.on_change(move |c| log.lock().unwrap().push(c));
        tally.expect(100);
        tally.placed(40);
        tally.placed(40);
        tally.placed(40);
        tally.placed(10);
        tally.step(Step::Kv);
        tally.step(Step::Graphs);
        tally.expect(50);
        let at = |done, total, step| Count {
            done,
            total,
            step: Some(step),
        };
        let first = Count::default();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                first,
                at(0, 100, Step::Weights),
                at(40, 100, Step::Weights),
                at(80, 100, Step::Weights),
                at(100, 100, Step::Weights),
                at(100, 100, Step::Kv),
                at(100, 100, Step::Graphs),
                at(100, 150, Step::Weights),
            ]
        );
        assert_eq!(tally.count(), at(100, 150, Step::Weights));
    }

    /// A hook installed after the load began is called at once with the count held, so a start
    /// that follows late does not read an empty count; a second hook is ignored.
    #[test]
    fn a_hook_installed_late_starts_from_the_count_held() {
        let tally = Tally::new();
        tally.expect(10);
        tally.placed(4);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        tally.on_change(move |c| log.lock().unwrap().push((c.done, c.total)));
        tally.on_change(|_| panic!("a second hook is ignored"));
        tally.placed(2);
        assert_eq!(*seen.lock().unwrap(), [(4, 10), (6, 10)]);
    }
}
