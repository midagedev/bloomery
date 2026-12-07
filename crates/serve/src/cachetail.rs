//! The tail rule: a finished request's state is not copied when the copy
//! would only be in the way.
//!
//! A bulk job sends one long prefix and many short items over it. The slot
//! restores the prefix from its own checkpoint, so the state the cache would
//! save at each item's end (hundreds of MB to GB, copied on the engine's copy
//! stream) is read by nobody, yet the next item waits for the copy before it
//! may cut the slot. The cache already holds a state that restores all but the
//! item's rows, so the copy buys at most those rows, and the rule does not
//! take it: the rows lost ([`crate::promptcache::PromptCache::lost_tail`]) are
//! at most `tail`, the state is long enough for a copy to cost (at least
//! [`FLOOR`] positions), and where a copy runs off the request path the next
//! request is predicted to arrive before it would land.
//!
//! What this file owns is the pure part: the bound's lever, the arrival gaps,
//! and the decision on numbers ([`skips`]). The slot asks it where it copies
//! (`Slot::seal`, `Slot::save_held`, `Slot::offer`), and a clause the slot's
//! history adds goes into [`skips`]'s arguments, not around it.

use std::time::{Duration, Instant};

/// The lever that sets the bound: rows, `0` is off (a state is copied whenever
/// the cache does not keep all of it). Registered in `bloomery-levers`.
pub(crate) const LEVER: &str = "BLOOMERY_CACHE_TAIL";

/// The bound when the lever is unset: the rows a later request may have to
/// read again for a state that was not copied. Reading 512 rows is one
/// prompt call, about as long as the copy it saves a request of 9k positions
/// waits for, and less at any depth where that wait is longer.
pub(crate) const DEFAULT_TAIL: usize = 512;

/// The positions below which a state is always copied: a copy of fewer costs
/// less than the rows it would save reading again.
pub(crate) const FLOOR: usize = 8192;

/// The bound as the process's environment holds it: [`DEFAULT_TAIL`] unset.
///
/// # Panics
///
/// When the variable is set to anything but a whole number in base 10 (the
/// lever's own grammar: no sign, no leading zero), by name. A binary that
/// checks its levers at its start refuses the value before this read.
pub(crate) fn from_env() -> usize {
    match std::env::var(LEVER) {
        Err(std::env::VarError::NotPresent) => DEFAULT_TAIL,
        Ok(v) => parse(&v).unwrap_or_else(|e| panic!("{e}")),
        Err(e) => panic!("{LEVER}: {e}"),
    }
}

/// `v` as the bound, refused by name.
pub(crate) fn parse(v: &str) -> Result<usize, String> {
    let digits = !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit());
    if !digits || (v.len() > 1 && v.starts_with('0')) {
        return Err(format!(
            "{LEVER}={v:?}: expected a whole number of rows in base 10, with no sign and no leading zero"
        ));
    }
    v.parse::<usize>()
        .map_err(|_| format!("{LEVER}={v:?}: more rows than a usize holds"))
}

/// One slot's request ends and the arrivals that followed them.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Gap {
    /// When the slot's last request ended, until the next arrives.
    ended: Option<Instant>,
    /// The exponential mean of the gaps from an end to the next arrival, in
    /// ms, with weight 1/2 on the newest: a span of the last three, which a
    /// run of short gaps pulls down in three arrivals and one long one pushes
    /// up at once. `None` before any arrival.
    mean_ms: Option<f64>,
}

impl Gap {
    /// The slot's request ended at `now`.
    pub(crate) fn ended(&mut self, now: Instant) {
        self.ended = Some(now);
    }

    /// A request arrived on the slot at `now`: the time since the last end,
    /// if one is waiting, joins the mean.
    pub(crate) fn arrived(&mut self, now: Instant) {
        if let Some(end) = self.ended.take() {
            self.add(now.saturating_duration_since(end));
        }
    }

    /// A gap of `gap` joins the mean.
    pub(crate) fn add(&mut self, gap: Duration) {
        let ms = gap.as_secs_f64() * 1e3;
        self.mean_ms = Some(self.mean_ms.map_or(ms, |m| (m + ms) / 2.0));
    }

    /// The gap the next arrival is predicted after, in ms: 0 when requests
    /// are queued (`queued`, one that waits for the slot arrives the moment
    /// this one ends), else the mean, `None` with no history.
    pub(crate) fn predicted_ms(&self, queued: usize) -> Option<f64> {
        if queued > 0 {
            return Some(0.0);
        }
        self.mean_ms
    }
}

/// The copy stream's rate, the last copy that landed: bytes a ms.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rate(Option<f64>);

impl Rate {
    /// A copy of `bytes` landed in `copy_ms` on the copy stream. A copy the
    /// engine did not time (0 ms) says nothing.
    pub(crate) fn landed(&mut self, bytes: u64, copy_ms: f64) {
        if copy_ms > 0.0 && bytes > 0 {
            self.0 = Some(bytes as f64 / copy_ms);
        }
    }

    /// How long a copy of `bytes` takes at the last rate, in ms; `None` before
    /// any copy landed.
    pub(crate) fn estimate_ms(&self, bytes: u64) -> Option<f64> {
        self.0.map(|r| bytes as f64 / r)
    }
}

/// The next request's arrival and the copy it would wait for, in ms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wait {
    pub gap_ms: f64,
    pub copy_est_ms: f64,
}

/// Whether the rule looks at a state of `held` positions at all: the bound is
/// on (`tail` above 0) and the state is at least [`FLOOR`] positions.
pub(crate) fn applies(tail: usize, held: usize) -> bool {
    tail > 0 && held >= FLOOR
}

/// Whether a state of `held` positions, of which the cache cannot restore
/// `rows`, is not copied under the bound `tail`.
///
/// All of these hold: the rule applies ([`applies`]), the cache restores all
/// but `rows <= tail`, and, where a copy would run off the request path
/// (`wait` given), the next request is predicted to arrive before it lands
/// (`gap_ms < copy_est_ms`). Where the copy is taken on the request path, or
/// already taken, `wait` is `None` and the rows decide.
pub(crate) fn skips(tail: usize, held: usize, rows: usize, wait: Option<Wait>) -> bool {
    applies(tail, held) && rows <= tail && wait.is_none_or(|w| w.gap_ms < w.copy_est_ms)
}
