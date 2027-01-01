//! The tail rule: a finished request's state is not copied when the copy would
//! only be in the way and the rows it saves cost less to read again.
//!
//! A bulk job sends one long prefix and many short items over it. The slot
//! restores the prefix from its own checkpoint, so the state the cache would
//! save at each item's end (hundreds of MB to GB, copied on the engine's copy
//! stream) is read by nobody, yet the next item waits for the copy before it
//! may cut the slot. The cache already holds a state that restores all but the
//! item's rows, so the copy buys at most those rows.
//!
//! # The trade
//!
//! A skip avoids a wait and risks a re-read, and is taken only when the wait
//! is the larger by a margin:
//!
//! ```text
//! avoided  >  MARGIN × reread
//!
//! avoided  = copy_est − gap      a copy that runs on the engine's copy stream
//!                                (`Slot::seal`): the next request arrives `gap`
//!                                after the end and waits for what is left
//!          = copy_est            a copy taken on the request path
//!                                (`Slot::save_held`): the request is here and
//!                                waits for all of it
//! copy_est = bytes ÷ rate        the bytes the snapshot would hold, at the rate
//!                                the last copy took them whole (on the request
//!                                path), or the last one on the copy stream as far
//!                                as the next request waits for it
//!                                (`Pending::with_front`): until it had read the
//!                                slot, or, where the slot's last request went on
//!                                with its conversation and so the next is expected
//!                                to, at most the last copy's front
//! reread   = rows × per_row      `rows` the cache cannot restore of the state;
//!                                `per_row` the slot's own prompt rate, ms a row
//!                                over its last prompts
//! ```
//!
//! `gap` is the median of the slot's last three gaps from an end to the next
//! arrival (one long pause among short gaps is not a trend, two are), 0 with a
//! request queued. `reread` is priced as certain, as if the state were wanted
//! again: any chance below 1 only favours the skip. The prompt rate carries a
//! call's fixed cost, so it is an upper bound of what a few more rows in a call
//! that runs anyway cost, and it errs toward the copy. `MARGIN` covers the two
//! rates' own error.
//!
//! A state whose sequence started from a named cache and whose request did not
//! ask to keep its end is not copied, without the trade: the named cache is
//! what the next item starts from ([`Ask::from_named`]).
//!
//! The state is copied as it always was when any term is unknown (no gap yet,
//! no copy landed, no prompt measured, no size for the snapshot), when the
//! copy rate is older than [`STALE`] skips (a skip ends the copies that would
//! renew it, so a rate read once by a slow copy would otherwise decide for
//! good), when the state is under [`FLOOR`] positions, when the rows lost pass
//! the lever's bound, and when they hold an image span (the read runs the image
//! encoder again, which rows do not show).
//!
//! # Where it is asked
//!
//! Where a skip avoids a copy: `Slot::seal` (a copy begun on the copy stream;
//! the gap is predicted) and `Slot::save_held` for a state the engine would
//! snapshot on the request path (the copy is all wait, no gap). Never for a
//! state handed over without a copy (`Slot::save_held` with `away`) or already
//! snapshotted (`Slot::offer`): there a skip saves nothing and only loses rows.
//! A state judged at its seal and again at `save_held` counts and logs once.
//!
//! What this file owns is the pure part: the lever, the gaps, the rates and the
//! decision on numbers ([`skips`]). A clause the slot's history adds goes into
//! [`Ask`], not around [`skips`].

use std::time::{Duration, Instant};

use crate::engine::Landed;

/// The lever that sets the bound: rows, `0` is off (a state is copied whenever
/// the cache does not keep all of it). Registered in `bloomery-levers`.
pub(crate) const LEVER: &str = "BLOOMERY_CACHE_TAIL";

/// The bound when the lever is unset: the most rows a later request may have to
/// read again for a state that was not copied.
pub(crate) const DEFAULT_TAIL: usize = 512;

/// The positions below which a state is always copied: a copy of fewer costs
/// less than the rows it would save reading again.
pub(crate) const FLOOR: usize = 8192;

/// How much larger than the re-read the wait a skip avoids must be: 1.1, a
/// choice (not a fit). The copy time's residual against its linear model was
/// -1.8 to +2.5 ms (p5 to p95) on copies of about 61 ms, over 3,133 saves
/// (one RTX 5090, Qwen4-35B-A3B UD-Q4_K_XL; `cache046/bulkdesign` section 1,
/// derived), and the prompt rate is read off a few prompts: a ratio inside both
/// errors can be on the other side of 1.
pub(crate) const MARGIN: f64 = 1.1;

/// The skips a copy rate stays good for: after this many the state is copied
/// once and the rate read again (0.8 copies in 100 skips).
pub(crate) const STALE: u32 = 128;

/// The rows below which a prompt says nothing about the rate a row costs: a
/// call's fixed cost is most of it.
pub(crate) const MIN_ROWS: usize = 32;

/// The prompts the rate reads.
const PROMPT_PHASES: usize = 8;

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
    /// The last three gaps from an end to the next arrival, in ms, oldest
    /// first; `seen` of them are set.
    recent: [f64; 3],
    seen: usize,
}

impl Gap {
    /// The slot's request ended at `now`.
    pub(crate) fn ended(&mut self, now: Instant) {
        self.ended = Some(now);
    }

    /// A request arrived on the slot at `now`: the time since the last end,
    /// if one is waiting, joins the gaps.
    pub(crate) fn arrived(&mut self, now: Instant) {
        if let Some(end) = self.ended.take() {
            self.add(now.saturating_duration_since(end));
        }
    }

    /// A gap of `gap` joins the last three.
    pub(crate) fn add(&mut self, gap: Duration) {
        let ms = gap.as_secs_f64() * 1e3;
        if self.seen < self.recent.len() {
            self.recent[self.seen] = ms;
            self.seen += 1;
        } else {
            self.recent.rotate_left(1);
            self.recent[self.recent.len() - 1] = ms;
        }
    }

    /// The gap the next arrival is predicted after, in ms: 0 when requests
    /// are queued (`queued`, one that waits for the slot arrives the moment
    /// this one ends), else the median of the last three, so that one gap
    /// cannot move it alone; with two known the longer, `None` with none.
    pub(crate) fn predicted_ms(&self, queued: usize) -> Option<f64> {
        if queued > 0 {
            return Some(0.0);
        }
        match self.seen {
            0 => None,
            1 => Some(self.recent[0]),
            2 => Some(self.recent[0].max(self.recent[1])),
            _ => {
                let mut s = self.recent;
                s.sort_by(f64::total_cmp);
                Some(s[1])
            }
        }
    }
}

/// What a copy costs who waits for it, by the last copies. A request that takes
/// one on its own path waits for all of it, one that finds it on the copy stream
/// for a part: two rates, each read off the copies it is asked about.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rate {
    /// Of the whole copy, wherever the last one ran.
    copy: Option<Reading>,
    /// Of a copy off the request path, until it had read the slot.
    slot: Option<Reading>,
    /// How long the last copy with a front kept a call that goes on with the
    /// conversation waiting. A front is what such a call writes again, so a
    /// longer state has no longer one.
    front_ms: Option<f64>,
}

/// A rate as one copy gave it, and the skips since.
#[derive(Clone, Copy, Debug)]
struct Reading {
    bytes_per_ms: f64,
    skips: u32,
}

impl Reading {
    /// Of `bytes` in `ms`; `None` for a copy the engine did not time (0 ms).
    fn of(bytes: u64, ms: f64) -> Option<Reading> {
        (ms > 0.0 && bytes > 0).then(|| Reading {
            bytes_per_ms: bytes as f64 / ms,
            skips: 0,
        })
    }

    /// `bytes` at this rate, in ms; `None` once it is [`STALE`] skips old.
    fn ms(self, bytes: u64) -> Option<f64> {
        (self.skips < STALE).then(|| bytes as f64 / self.bytes_per_ms)
    }
}

impl Rate {
    /// A copy of `bytes` took `ms` of a request's path: nothing about one beside
    /// it. A copy the engine did not time says nothing at all.
    pub(crate) fn landed(&mut self, bytes: u64, ms: f64) {
        self.copy = Reading::of(bytes, ms).or(self.copy);
    }

    /// A copy of `bytes` landed off the request path.
    pub(crate) fn landed_beside(&mut self, bytes: u64, landed: &Landed) {
        self.landed(bytes, landed.copy_ms);
        self.slot = Reading::of(bytes, landed.slot_ms).or(self.slot);
        self.front_ms = landed.front_ms.or(self.front_ms);
    }

    /// A state was not copied: the rates are a skip older.
    pub(crate) fn skipped(&mut self) {
        for r in [&mut self.copy, &mut self.slot].into_iter().flatten() {
            r.skips = r.skips.saturating_add(1);
        }
    }

    /// How long a copy of `bytes` takes at the last rate, in ms: what a request
    /// that takes it on its own path waits for. `None` before any copy was
    /// timed, and once the rate is [`STALE`] skips old.
    pub(crate) fn estimate_ms(&self, bytes: u64) -> Option<f64> {
        self.copy?.ms(bytes)
    }

    /// How long a copy of `bytes` off the request path keeps the slot's next
    /// request waiting: until the slot is read (all of the copy, before one ran
    /// there), or for a request that `goes_on` with the conversation at most the
    /// copy's front.
    pub(crate) fn wait_ms(&self, bytes: u64, goes_on: bool) -> Option<f64> {
        let slot = self.slot.or(self.copy)?.ms(bytes)?;
        let front = self.front_ms.filter(|_| goes_on);
        Some(front.map_or(slot, |front| front.min(slot)))
    }
}

/// What a row of prompt costs on this engine, read off the last prompts: their
/// engine time over their rows.
#[derive(Clone, Debug, Default)]
pub(crate) struct PromptRate {
    /// `(rows, ms)` of the last [`PROMPT_PHASES`] prompts of at least
    /// [`MIN_ROWS`] rows, oldest first.
    phases: Vec<(f64, f64)>,
    /// A test's own rate, `Some(None)` for none: calls are not read.
    pinned: Option<Option<f64>>,
}

impl PromptRate {
    /// A prompt of `rows` rows took `ms` of engine time, all its calls.
    pub(crate) fn observe(&mut self, rows: usize, ms: f64) {
        if self.pinned.is_some() || rows < MIN_ROWS || !(ms.is_finite() && ms > 0.0) {
            return;
        }
        if self.phases.len() == PROMPT_PHASES {
            self.phases.remove(0);
        }
        self.phases.push((rows as f64, ms));
    }

    /// The ms a prompt row costs, the last prompts' time over their rows;
    /// `None` before one was measured.
    pub(crate) fn ms_per_row(&self) -> Option<f64> {
        if let Some(pinned) = self.pinned {
            return pinned;
        }
        let (rows, ms) = self
            .phases
            .iter()
            .fold((0.0, 0.0), |(r, m), (pr, pm)| (r + pr, m + pm));
        (rows > 0.0).then(|| ms / rows)
    }

    /// The rate a test names, or none, whatever the calls take.
    #[cfg(test)]
    pub(crate) fn pinned(ms_per_row: Option<f64>) -> PromptRate {
        PromptRate {
            phases: Vec::new(),
            pinned: Some(ms_per_row),
        }
    }
}

/// The wait a skip avoids and the read it risks, in ms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wait {
    /// The gap the next arrival is predicted after, for a copy that would run
    /// off the request path; `None` where the copy is taken on it.
    pub gap_ms: Option<f64>,
    /// How long the copy would take.
    pub copy_est_ms: f64,
    /// What the rows lost cost to read again.
    pub reread_ms: f64,
}

impl Wait {
    /// What the next request no longer waits for.
    pub(crate) fn avoided_ms(&self) -> f64 {
        (self.copy_est_ms - self.gap_ms.unwrap_or(0.0)).max(0.0)
    }
}

/// What the rule is asked about one state: what the slot knows of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    /// The lever's bound, rows; 0 is off.
    pub tail: usize,
    /// The state's positions.
    pub held: usize,
    /// The rows of it the cache cannot restore.
    pub rows: usize,
    /// Whether an image span lies among those rows.
    pub media: bool,
    /// The trade, `None` when a term of it is unknown.
    pub wait: Option<Wait>,
    /// The slot's sequence started from a named (pinned) cache and the request
    /// did not ask to keep its own end (`cache.keep`): the state is not copied
    /// whatever the bound, the size and the trade say, since the named cache
    /// is the state the next item starts from and the item's own rows are
    /// what a bulk job throws away. The caller asks only where a cache
    /// restores the rest of the state; without one the state is copied as it
    /// always was.
    pub from_named: bool,
}

/// Whether the rule looks at a state of `held` positions at all: the bound is
/// on (`tail` above 0) and the state is at least [`FLOOR`] positions.
pub(crate) fn applies(tail: usize, held: usize) -> bool {
    tail > 0 && held >= FLOOR
}

/// Whether the state `ask` describes is not copied.
///
/// All of these hold: the rule applies ([`applies`]), the rows lost are at most
/// the bound and hold no image span, and the wait the skip avoids is more than
/// [`MARGIN`] times what reading the rows again costs (`wait` known, see the
/// module's trade).
///
/// Or the state's sequence started from a named cache and the request did not
/// ask to keep its own end ([`Ask::from_named`]): then none of that is read.
pub(crate) fn skips(ask: &Ask) -> bool {
    ask.from_named
        || (applies(ask.tail, ask.held)
            && ask.rows <= ask.tail
            && !ask.media
            && ask
                .wait
                .is_some_and(|w| w.avoided_ms() > MARGIN * w.reread_ms))
}
