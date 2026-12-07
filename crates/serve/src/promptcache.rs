//! The host prompt cache: saved engine states ([`Saved`]) keyed by what they
//! cover — the ids and the image spans among them ([`Held`]) — least recently
//! used first, within a byte budget ([`crate::Engine::cache_ram`]).
//!
//! A state is ranked by what it would keep of a request — its own
//! [`Saved::keepable`] of the positions it shares with the request, all but
//! the request's last — not by the shared positions alone: an engine may keep
//! less of a prefix than it holds, and a shared prefix never covers an image
//! the request does not carry ([`common_prefix`]). Taking a state back
//! leaves it in the cache (it becomes the most recent), so two requests that
//! branch from one saved state both find it. A new state removes every older
//! one it keeps all of, and the oldest states leave until the new one fits; a
//! state larger than the whole budget is not kept.
//!
//! A state may be held while its copy still runs ([`Pending`]): it counts
//! against the budget and ranks like any other, but it never leaves before
//! its copy has landed ([`PromptCache::settle`]) — not for the budget, not
//! because a newer state keeps all of it, not for the time below — since its
//! staging may not be freed or lent again while the copy writes it. A state
//! that fits only by one leaving is not kept, and the cache is then as it was.
//!
//! With a time to live ([`PromptCache::with_ttl`]) a state also leaves once it
//! has idled that long ([`PromptCache::expire`]): idle is the time since it
//! was saved or last taken back. The clock is the caller's, passed to
//! `expire` and read by [`PromptCache::next_expiry`], so a test never sleeps.
//! With none (the default) nothing leaves for its age and the cache is the
//! byte LRU alone.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crate::engine::{CacheNote, Pending, Saved};
use crate::media::{Held, common_prefix, keep_whole_spans};

struct Entry {
    held: Held,
    state: Arc<dyn Saved>,
    /// The copy of `state` while it may still run.
    pending: Option<Pending>,
    /// When the state was saved or last taken back: its idle time counts from
    /// here ([`PromptCache::expire`]).
    used: Instant,
}

/// Why [`PromptCache::expire`] drops a state, as its [`CacheNote::Evict`]
/// names it.
pub(crate) const EXPIRED: &str = "idle past the cache's time to live";

/// How soon [`PromptCache::next_expiry`] asks again about a state whose copy
/// still runs past its time to live: it cannot leave before its copy lands,
/// and nothing wakes the engine thread when it does.
const PENDING_RECHECK: Duration = Duration::from_secs(1);

/// What [`PromptCache::take`] hands back: a state, the ids it holds, and its
/// copy while it may still run — to wait for before the state is read.
pub(crate) struct Taken {
    pub held: Held,
    pub state: Arc<dyn Saved>,
    pub pending: Option<Pending>,
}

/// The cached state a request is best served by ([`PromptCache::best`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pick {
    index: usize,
    /// The ids the state and the request share.
    pub common: usize,
    /// What the state keeps of them, the request's last id left out.
    pub kept: usize,
}

pub(crate) struct PromptCache {
    budget: u64,
    /// How long a state may idle; `None` never drops one for its age.
    ttl: Option<Duration>,
    /// Least recently used first.
    entries: Vec<Entry>,
    /// The states [`PromptCache::expire`] dropped, over the cache's life.
    expired: u64,
}

impl PromptCache {
    pub(crate) fn new(budget: u64) -> PromptCache {
        PromptCache {
            budget,
            ttl: None,
            entries: Vec::new(),
            expired: 0,
        }
    }

    /// The cache that drops a state idle for `ttl`; `None` and a zero
    /// duration (`--cache-ttl 0`) both mean never.
    pub(crate) fn with_ttl(mut self, ttl: Option<Duration>) -> PromptCache {
        self.ttl = ttl.filter(|t| !t.is_zero());
        self
    }

    /// How long a state may idle, `None` for ever.
    pub(crate) fn ttl(&self) -> Option<Duration> {
        self.ttl
    }

    /// The states [`PromptCache::expire`] dropped so far.
    pub(crate) fn expired(&self) -> u64 {
        self.expired
    }

    pub(crate) fn enabled(&self) -> bool {
        self.budget > 0
    }

    pub(crate) fn contains(&self, state: &Weak<dyn Saved>, held: &Held) -> bool {
        self.entries
            .iter()
            .any(|e| e.held == *held && state.ptr_eq(&Arc::downgrade(&e.state)))
    }

    pub(crate) fn admission(&self, positions: usize, bytes: u64) -> Option<CacheNote> {
        (bytes > self.budget).then(|| CacheNote::Skip {
            positions,
            why: format!(
                "its {bytes} bytes pass the cache's budget of {}",
                self.budget
            ),
        })
    }

    /// The host bytes the states hold.
    pub(crate) fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.state.n_bytes()).sum()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// The `i`-th entry's stamp, least recently used first.
    #[cfg(test)]
    pub(crate) fn stamp(&self, i: usize) -> Instant {
        self.entries[i].used
    }

    /// The `i`-th entry stamped `at`: a test sets the idle time it wants.
    #[cfg(test)]
    pub(crate) fn restamp(&mut self, i: usize, at: Instant) {
        self.entries[i].used = at;
    }

    /// The state that keeps the most of `req` (a request of at least one id),
    /// if it keeps more than `floor`; of equals, a landed state, then the
    /// most recent.
    pub(crate) fn best(&self, req: &Held, floor: usize) -> Option<Pick> {
        let last = req.ids.len().checked_sub(1)?;
        let mut best: Option<Pick> = None;
        for (index, e) in self.entries.iter().enumerate().rev() {
            let common = common_prefix(&e.held, req);
            let kept = keep_whole_spans(req, common.min(last), |n| e.state.keepable(n));
            if kept > best.map_or(floor, |b| b.kept)
                || best.is_some_and(|b| {
                    kept == b.kept && e.pending.is_none() && self.entries[b.index].pending.is_some()
                })
            {
                best = Some(Pick {
                    index,
                    common,
                    kept,
                });
            }
        }
        best
    }

    /// `pick`'s held sequence and state, the entry made the most recent and
    /// its idle time begun again.
    pub(crate) fn take(&mut self, pick: Pick) -> Taken {
        let mut e = self.entries.remove(pick.index);
        e.used = Instant::now();
        let got = Taken {
            held: e.held.clone(),
            state: Arc::clone(&e.state),
            pending: e.pending.clone(),
        };
        self.entries.push(e);
        got
    }

    /// The copies that may still run, oldest entry first.
    pub(crate) fn in_flight(&self) -> Vec<Pending> {
        self.entries
            .iter()
            .filter_map(|e| e.pending.clone())
            .collect()
    }

    /// `pending`'s copy landed: its entry may leave from here on. False when
    /// the cache no longer holds the entry.
    pub(crate) fn settle(&mut self, pending: &Pending) -> bool {
        let mut found = false;
        for e in &mut self.entries {
            if e.pending.as_ref().is_some_and(|p| p.is(pending)) {
                e.pending = None;
                found = true;
            }
        }
        found
    }

    /// Drops the entry that holds `state`, if the cache still does: a state
    /// the engine refused to take back.
    pub(crate) fn remove(&mut self, state: &Arc<dyn Saved>) {
        self.entries.retain(|e| !Arc::ptr_eq(&e.state, state));
    }

    /// Whether a state already keeps all of `req`: its held sequence extends
    /// `req`'s and it keeps every prefix of it.
    pub(crate) fn covers(&self, req: &Held) -> bool {
        self.entries
            .iter()
            .any(|e| e.held.starts_with(req) && keeps_prefixes(&*e.state, req.ids.len(), |n| n))
    }

    /// Keeps `state` of `held` (as many ids as it holds positions): the
    /// states it keeps all of leave, then the oldest until it fits. Returns
    /// what happened, in order, the `Save` carrying `ms` and `copied`
    /// ([`CacheNote::Save`]); a state over the whole budget is refused (a
    /// `Skip`), and the cache is then as it was.
    pub(crate) fn insert(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        ms: f64,
        copied: bool,
    ) -> Vec<CacheNote> {
        self.place(held, state, None, ms, copied, None)
    }

    /// Keeps `state` of `held` as [`PromptCache::insert`] does, a snapshot
    /// taken on the request path because the engine's staging pool had no
    /// room for a copy off it: the `Save` names why (`fallback`,
    /// [`CacheNote::Save`]).
    pub(crate) fn insert_fallback(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        ms: f64,
        fallback: &'static str,
    ) -> Vec<CacheNote> {
        self.place(held, state, None, ms, true, Some(fallback))
    }

    /// Every state idle for the time to live by `now` leaves, one
    /// [`CacheNote::Evict`] each, oldest first. A state whose copy still runs
    /// stays, as it does for the budget; it is dropped by the first `expire`
    /// after it has landed. Nothing happens with no time to live. Idle is
    /// `now` less the state's stamp, a `now` before the stamp being no time at
    /// all, and a state is due once that reaches the time to live.
    pub(crate) fn expire(&mut self, now: Instant) -> Vec<CacheNote> {
        let Some(ttl) = self.ttl else {
            return Vec::new();
        };
        let mut notes = Vec::new();
        self.entries.retain(|e| {
            let due = e.pending.is_none() && now.saturating_duration_since(e.used) >= ttl;
            if due {
                notes.push(CacheNote::Evict {
                    positions: e.held.ids.len(),
                    bytes: e.state.n_bytes(),
                    why: EXPIRED,
                });
            }
            !due
        });
        self.expired += notes.len() as u64;
        notes
    }

    /// Whether a state is idle for the time to live by `now`, one whose copy
    /// still runs included: the caller settles the copies that landed
    /// before [`PromptCache::expire`] can drop it.
    pub(crate) fn due(&self, now: Instant) -> bool {
        self.ttl.is_some_and(|ttl| {
            self.entries
                .iter()
                .any(|e| e.used.checked_add(ttl).is_some_and(|at| at <= now))
        })
    }

    /// The first time [`PromptCache::expire`] has a state to drop, as of
    /// `now`: `None` with no time to live or no state. A state whose copy
    /// still runs counts at its own time while that is ahead, and a second
    /// from `now` once it has passed ([`PENDING_RECHECK`]).
    pub(crate) fn next_expiry(&self, now: Instant) -> Option<Instant> {
        let ttl = self.ttl?;
        self.entries
            .iter()
            .filter_map(|e| {
                let at = e.used.checked_add(ttl)?;
                Some(if e.pending.is_some() && at <= now {
                    now.checked_add(PENDING_RECHECK)?
                } else {
                    at
                })
            })
            .min()
    }

    /// The oldest entry whose copy has landed leaves, for the room its
    /// staging gives back: an entry whose copy still runs never does, since
    /// that copy writes the staging. `None`, the cache as it was, when every
    /// entry's copy still runs or the cache holds none.
    pub(crate) fn evict_oldest_landed(&mut self) -> Option<CacheNote> {
        let i = self.entries.iter().position(|e| e.pending.is_none())?;
        let e = self.entries.remove(i);
        Some(CacheNote::Evict {
            positions: e.held.ids.len(),
            bytes: e.state.n_bytes(),
            why: "the engine's staging pool had no room",
        })
    }

    /// Keeps `pending`'s state of `held` as [`PromptCache::insert`] does,
    /// the copy still running: the entry stays until it is
    /// [settled](PromptCache::settle). A state that fits only by an entry
    /// whose copy still runs leaving is refused (a `Skip`), the cache as it
    /// was. `ms` is the call that began the copy.
    pub(crate) fn insert_pending(
        &mut self,
        held: Held,
        pending: Pending,
        ms: f64,
    ) -> Vec<CacheNote> {
        let state = Arc::clone(pending.state());
        self.place(held, state, Some(pending), ms, true, None)
    }

    fn place(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        pending: Option<Pending>,
        ms: f64,
        copied: bool,
        fallback: Option<&'static str>,
    ) -> Vec<CacheNote> {
        let bytes = state.n_bytes();
        let positions = held.ids.len();
        if let Some(note) = self.admission(positions, bytes) {
            return vec![note];
        }
        // What leaves, decided before anything does: the entries the new
        // state keeps all of, then the oldest, none of them one whose copy
        // still runs.
        let mut gone: Vec<(usize, &'static str)> = Vec::new();
        let mut held_bytes = self.bytes();
        for (i, e) in self.entries.iter().enumerate() {
            let covered = e.pending.is_none()
                && held.starts_with(&e.held)
                && keeps_prefixes(&*state, e.held.ids.len(), |n| e.state.keepable(n));
            if covered {
                gone.push((i, "a newer state keeps all of it"));
                held_bytes -= e.state.n_bytes();
            }
        }
        for (i, e) in self.entries.iter().enumerate() {
            if held_bytes + bytes <= self.budget {
                break;
            }
            if e.pending.is_none() && !gone.iter().any(|&(g, _)| g == i) {
                gone.push((i, "the budget"));
                held_bytes -= e.state.n_bytes();
            }
        }
        if held_bytes + bytes > self.budget {
            return vec![CacheNote::Skip {
                positions,
                why: format!(
                    "its {bytes} bytes fit the cache's budget of {} only past the states \
                     whose copies still run",
                    self.budget
                ),
            }];
        }
        let mut notes = Vec::new();
        for &(i, why) in &gone {
            let e = &self.entries[i];
            notes.push(CacheNote::Evict {
                positions: e.held.ids.len(),
                bytes: e.state.n_bytes(),
                why,
            });
        }
        let mut leaving: Vec<usize> = gone.iter().map(|&(i, _)| i).collect();
        leaving.sort_unstable_by(|a, b| b.cmp(a));
        for i in leaving {
            self.entries.remove(i);
        }
        let off_path = pending.is_some();
        self.entries.push(Entry {
            held,
            state,
            pending,
            used: Instant::now(),
        });
        notes.push(CacheNote::Save {
            positions,
            bytes,
            ms,
            entries: self.entries.len(),
            cache_bytes: self.bytes(),
            copied,
            off_path,
            fallback,
        });
        notes
    }
}

fn keeps_prefixes(state: &dyn Saved, positions: usize, kept: impl Fn(usize) -> usize) -> bool {
    (1..=positions).rev().all(|n| state.keepable(n) >= kept(n))
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::{EXPIRED, PromptCache};
    use crate::engine::{CacheNote, Flight, Landed, Pending, Saved, StateError};
    use crate::media::{Held, ImageKey, MediaSpan};

    /// A state of `n` positions and `bytes` bytes that keeps every position
    /// up to it except those at or past `hole` (when set), where it falls to 0.
    struct Fake {
        n: usize,
        bytes: u64,
        hole: Option<usize>,
    }

    impl Saved for Fake {
        fn n_tokens(&self) -> usize {
            self.n
        }
        fn n_bytes(&self) -> u64 {
            self.bytes
        }
        fn keepable(&self, n: usize) -> usize {
            match self.hole {
                Some(h) if n >= h && n < self.n => 0,
                _ => n.min(self.n),
            }
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn state(n: usize, bytes: u64, hole: Option<usize>) -> Arc<dyn Saved> {
        Arc::new(Fake { n, bytes, hole })
    }

    /// A state of `n` positions that keeps multiples of four.
    struct Fours(usize);

    impl Saved for Fours {
        fn n_tokens(&self) -> usize {
            self.0
        }
        fn n_bytes(&self) -> u64 {
            1
        }
        fn keepable(&self, n: usize) -> usize {
            n.min(self.0) / 4 * 4
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn ids(n: usize, seed: u32) -> Held {
        Held::from((0..n as u32).map(|i| i * 7 + seed).collect::<Vec<_>>())
    }

    /// The first `n` positions of `h`.
    fn head(h: &Held, n: usize) -> Held {
        let mut h = h.clone();
        h.truncate(n);
        h
    }

    /// Ten text ids, an image of four positions and the key `[key; 32]`, then
    /// `tail`.
    fn imaged(key: u8, tail: &[u32]) -> Held {
        let mut ids: Vec<u32> = (0..10).collect();
        ids.extend([7; 4]);
        ids.extend_from_slice(tail);
        Held {
            ids,
            media: vec![MediaSpan {
                at: 10,
                len: 4,
                key: ImageKey([key; 32]),
            }],
        }
    }

    /// The pick is by what a state keeps, not by what it shares: a state
    /// sharing more ids inside its hole loses to one sharing fewer it keeps;
    /// the request's last id is never counted; `floor` must be beaten.
    #[test]
    fn best_ranks_by_the_kept_prefix() {
        let mut c = PromptCache::new(1 << 20);
        let a = ids(100, 1);
        let mut b = head(&a, 60);
        b.ids.extend(ids(40, 1000).ids);
        c.insert(a.clone(), state(100, 10, Some(10)), 0.0, true);
        c.insert(b.clone(), state(100, 10, None), 0.0, true);
        let mut req = head(&a, 80);
        req.push(5);
        let p = c.best(&req, 0).expect("a pick");
        assert_eq!((p.common, p.kept), (60, 60), "{p:?}");
        assert_eq!(c.best(&req, 60), None, "the floor is not beaten");
        let p = c.best(&a, 0).expect("a pick of the whole of a");
        assert_eq!((p.common, p.kept), (60, 60), "a keeps 0 of its own 99");
    }

    /// Two states of one prompt with two images of one size: the request's
    /// image picks the state that holds it whole, another image keeps up to
    /// the span's start, and a state whose keep would end inside the span
    /// keeps none of it.
    #[test]
    fn best_needs_the_same_image_whole() {
        let mut c = PromptCache::new(1 << 20);
        let tail: Vec<u32> = (100..116).collect();
        let a = imaged(1, &tail);
        c.insert(a.clone(), state(30, 10, None), 0.0, true);
        c.insert(imaged(2, &tail), state(30, 10, None), 0.0, true);
        let mut req = a.clone();
        req.push(5);
        let p = c.best(&req, 0).expect("a pick");
        assert_eq!((p.common, p.kept), (30, 30), "{p:?}");
        assert_eq!(c.take(p).held, a, "the state of the request's image");
        let p = c.best(&imaged(3, &tail), 0).expect("a pick");
        assert_eq!(
            (p.common, p.kept),
            (10, 10),
            "another image: the span's start"
        );
        assert!(c.covers(&a));
        assert!(!c.covers(&imaged(3, &tail)), "another image is not covered");
        let mut c = PromptCache::new(1 << 20);
        c.insert(a, Arc::new(Fours(30)), 0.0, true);
        let p = c.best(&imaged(1, &[200, 201]), 0).expect("a pick");
        assert_eq!(
            (p.common, p.kept),
            (14, 8),
            "14 rounds to 12 inside 10..14; 10 rounds to 8"
        );
    }

    /// A new state removes the older ones it keeps all of, then the oldest
    /// until it fits; one over the budget is refused and changes nothing.
    #[test]
    fn insert_prunes_then_evicts_the_oldest() {
        let mut c = PromptCache::new(100);
        let a = ids(50, 1);
        c.insert(head(&a, 20), state(20, 30, None), 0.0, true);
        c.insert(ids(30, 9), state(30, 30, None), 0.0, true);
        let notes = c.insert(a, state(50, 30, None), 0.0, true);
        assert!(
            matches!(notes[0], CacheNote::Evict { positions: 20, why, .. }
                if why == "a newer state keeps all of it")
        );
        assert_eq!(c.len(), 2);
        let notes = c.insert(ids(40, 77), state(40, 60, None), 0.0, true);
        assert!(
            matches!(
                notes[0],
                CacheNote::Evict {
                    positions: 30,
                    why: "the budget",
                    ..
                }
            ),
            "{notes:?}"
        );
        assert_eq!((c.len(), c.bytes()), (2, 90));
        let notes = c.insert(ids(10, 5), state(10, 101, None), 0.0, true);
        assert!(matches!(notes[..], [CacheNote::Skip { positions: 10, .. }]));
        assert_eq!((c.len(), c.bytes()), (2, 90));
    }

    /// A shorter state inside a newer one's hole stays: the newer one keeps
    /// less of it.
    #[test]
    fn insert_keeps_what_the_newer_state_cannot_keep() {
        let mut c = PromptCache::new(1 << 20);
        let a = ids(100, 3);
        c.insert(head(&a, 40), state(40, 1, None), 0.0, true);
        c.insert(a.clone(), state(100, 1, Some(10)), 0.0, true);
        assert_eq!(c.len(), 2);
        assert!(c.covers(&head(&a, 40)));
        assert!(!c.covers(&head(&a, 60)), "the newer state keeps 0 of 60");
    }

    #[test]
    fn an_end_position_does_not_cover_the_inner_prefixes() {
        let mut c = PromptCache::new(100);
        let a = ids(24, 1);
        c.insert(head(&a, 20), state(20, 1, None), 0.0, true);
        c.insert(a.clone(), Arc::new(Fours(24)), 0.0, true);
        let mut req = head(&a, 11);
        req.push(999);
        assert_eq!(c.best(&req, 0).expect("an inner prefix").kept, 11);
        let mut sparse = PromptCache::new(100);
        sparse.insert(a.clone(), Arc::new(Fours(24)), 0.0, true);
        assert!(
            !sparse.covers(&head(&a, 20)),
            "the inner prefixes are missing"
        );
    }

    #[test]
    fn equal_prefixes_prefer_a_landed_state_before_recency() {
        let mut c = PromptCache::new(100);
        let a = ids(12, 1);
        let mut b = head(&a, 10);
        b.ids.extend([888, 889]);
        let mut req = head(&a, 10);
        req.push(999);
        c.insert(a.clone(), state(12, 1, None), 0.0, true);
        c.insert_pending(b.clone(), running(12, 1), 0.0);
        let pick = c.best(&req, 0).expect("a shared prefix");
        let taken = c.take(pick);
        assert_eq!(taken.held, a);
        assert!(taken.pending.is_none());
        let pick = c.best(&b, 0).expect("the longer pending prefix");
        assert_eq!(pick.kept, 11);
        assert!(c.take(pick).pending.is_some());
    }

    /// A copy that runs until `land` is called.
    #[derive(Default)]
    struct Lands(std::sync::atomic::AtomicBool);

    impl Flight for Lands {
        fn poll(&self) -> Result<Option<Landed>, StateError> {
            let done = self.0.load(std::sync::atomic::Ordering::SeqCst);
            Ok(done.then(Landed::default))
        }
        fn wait(&self) -> Result<Landed, StateError> {
            Ok(Landed::default())
        }
    }

    /// A state of `n` positions and `bytes` bytes whose copy runs.
    fn running(n: usize, bytes: u64) -> Pending {
        Pending::new(state(n, bytes, None), Arc::new(Lands::default()))
    }

    /// A state whose copy still runs is never evicted — not for the budget,
    /// not because a newer state keeps all of it — and a state that fits only
    /// by its leaving is refused with the cache as it was; once the copy has
    /// landed it leaves like any other.
    #[test]
    fn a_state_in_flight_never_leaves_before_its_copy_lands() {
        let mut c = PromptCache::new(100);
        let a = ids(50, 1);
        let p = running(50, 60);
        let notes = c.insert_pending(a.clone(), p.clone(), 0.0);
        assert!(
            matches!(
                notes[..],
                [CacheNote::Save {
                    off_path: true,
                    entries: 1,
                    ..
                }]
            ),
            "{notes:?}"
        );
        // The budget needs its bytes: 60 + 60 > 100, and the only state is in flight.
        let notes = c.insert(ids(30, 9), state(30, 60, None), 0.0, true);
        assert!(
            matches!(&notes[..], [CacheNote::Skip { positions: 30, why }] if why.contains("copies still run")),
            "{notes:?}"
        );
        assert_eq!((c.len(), c.bytes()), (1, 60), "the cache is as it was");
        // A newer state that keeps all of it: it stays while the copy runs.
        let mut longer = a;
        longer.ids.extend(ids(10, 5).ids);
        let notes = c.insert(longer.clone(), state(60, 30, None), 0.0, true);
        assert!(
            notes.iter().all(|n| !matches!(n, CacheNote::Evict { .. })),
            "the in-flight state was pruned: {notes:?}"
        );
        assert_eq!(c.len(), 2);
        assert_eq!(c.in_flight().len(), 1);
        // Landed, it leaves for the budget like any other.
        assert!(c.settle(&p));
        assert!(c.in_flight().is_empty());
        let notes = c.insert(ids(30, 9), state(30, 60, None), 0.0, true);
        assert!(
            matches!(
                notes[0],
                CacheNote::Evict {
                    positions: 50,
                    why: "the budget",
                    ..
                }
            ),
            "{notes:?}"
        );
    }

    /// The state that leaves for the staging pool's room is the oldest one
    /// whose copy has landed: never one whose copy still runs, even when it is
    /// the oldest; with none landed, nothing leaves.
    #[test]
    fn the_room_made_for_a_copy_is_the_oldest_landed_state_never_one_in_flight() {
        let mut c = PromptCache::new(1000);
        assert!(c.evict_oldest_landed().is_none(), "an empty cache");
        let p = running(10, 20);
        c.insert_pending(ids(10, 1), p.clone(), 0.0);
        c.insert(ids(11, 2), state(11, 20, None), 0.0, true);
        c.insert(ids(12, 3), state(12, 20, None), 0.0, true);
        for positions in [11, 12] {
            assert!(
                matches!(
                    c.evict_oldest_landed(),
                    Some(CacheNote::Evict { positions: n, bytes: 20, .. }) if n == positions
                ),
                "the oldest landed state is next ({positions} positions)"
            );
        }
        assert_eq!(c.len(), 1, "the state in flight stayed");
        assert!(
            c.evict_oldest_landed().is_none(),
            "only a copy in flight is left"
        );
        assert_eq!((c.len(), c.in_flight().len()), (1, 1));
        assert!(c.settle(&p));
        assert!(
            matches!(
                c.evict_oldest_landed(),
                Some(CacheNote::Evict { positions: 10, .. })
            ),
            "landed, it leaves like any other"
        );
    }

    /// A pick of a state in flight hands its copy back, to wait for before
    /// the state is read; a state that landed hands none.
    #[test]
    fn a_pick_hands_back_the_copy_still_running() {
        let mut c = PromptCache::new(100);
        let p = running(10, 20);
        c.insert_pending(ids(10, 1), p.clone(), 0.0);
        c.insert(ids(10, 2), state(10, 20, None), 0.0, true);
        let pick = c.best(&ids(10, 1), 0).expect("the first state");
        let taken = c.take(pick);
        assert!(taken.pending.as_ref().is_some_and(|q| q.is(&p)));
        let pick = c.best(&ids(10, 2), 0).expect("the second state");
        assert!(c.take(pick).pending.is_none());
    }

    /// Taking a state back leaves it in the cache as the most recent.
    #[test]
    fn take_makes_the_state_the_most_recent() {
        let mut c = PromptCache::new(60);
        c.insert(ids(10, 1), state(10, 20, None), 0.0, true);
        c.insert(ids(10, 2), state(10, 20, None), 0.0, true);
        let p = c.best(&ids(10, 1), 0).expect("the first state");
        let got = c.take(p).held;
        assert_eq!(got, ids(10, 1));
        c.insert(ids(10, 3), state(10, 30, None), 0.0, true);
        assert!(
            c.best(&ids(10, 1), 0).is_some(),
            "the taken state was evicted"
        );
        assert!(c.best(&ids(10, 2), 0).is_none(), "the oldest state stayed");
    }
    /// A reading of the clock strictly past `t`, to stamp an entry after it.
    fn past(t: Instant) -> Instant {
        loop {
            let now = Instant::now();
            if now > t {
                return now;
            }
        }
    }

    const TTL: Duration = Duration::from_secs(10);
    const NS: Duration = Duration::from_nanos(1);

    /// A cache of one state stamped `at`, with a time to live of [`TTL`].
    fn stamped(at: Instant) -> PromptCache {
        let mut c = PromptCache::new(100).with_ttl(Some(TTL));
        c.insert(ids(5, 1), state(5, 20, None), 0.0, true);
        c.restamp(0, at);
        c
    }

    /// A state leaves exactly when it has idled the time to live: one
    /// nanosecond before, it stays; at it and after it, it is dropped and the
    /// note says why. Mutants: `>` for `>=`, `expire` not looking at the age.
    #[test]
    fn a_state_leaves_at_its_time_to_live_and_not_before() {
        let base = Instant::now();
        let mut c = stamped(base);
        assert!(c.expire(base + TTL - NS).is_empty(), "a nanosecond early");
        assert_eq!((c.len(), c.expired()), (1, 0));
        let notes = c.expire(base + TTL);
        assert!(
            matches!(&notes[..], [CacheNote::Evict { positions: 5, bytes: 20, why }] if *why == EXPIRED),
            "{notes:?}"
        );
        assert_eq!((c.len(), c.expired()), (0, 1), "at the time to live");
        let mut c = stamped(base);
        assert_eq!(c.expire(base + TTL + NS).len(), 1, "a nanosecond late");
        assert_eq!(c.expire(base + TTL + NS).len(), 0, "a state leaves once");
        assert_eq!(c.expired(), 1);
    }

    /// With no time to live, or a zero one, nothing leaves for its age, and
    /// the cache says there is nothing to wake for.
    #[test]
    fn without_a_time_to_live_nothing_expires() {
        let base = Instant::now();
        for ttl in [None, Some(Duration::ZERO)] {
            let mut c = PromptCache::new(100).with_ttl(ttl);
            c.insert(ids(5, 1), state(5, 20, None), 0.0, true);
            c.restamp(0, base);
            let far = base + Duration::from_secs(86_400 * 365);
            assert_eq!(c.ttl(), None, "{ttl:?}");
            assert!(c.expire(far).is_empty(), "{ttl:?}");
            assert!(!c.due(far), "{ttl:?}");
            assert_eq!(c.next_expiry(far), None, "{ttl:?}");
            assert_eq!((c.len(), c.expired()), (1, 0));
        }
    }

    /// A state taken back idles from the take, not from its save: the older
    /// one leaves at the time to live after the save, the taken one stays
    /// until the time to live after the take.
    #[test]
    fn a_state_taken_back_idles_from_the_take() {
        let base = Instant::now();
        let mut c = PromptCache::new(100).with_ttl(Some(TTL));
        c.insert(ids(5, 1), state(5, 20, None), 0.0, true);
        c.insert(ids(5, 2), state(5, 20, None), 0.0, true);
        c.restamp(0, base);
        c.restamp(1, base);
        past(base);
        let pick = c.best(&ids(5, 1), 0).expect("the first state");
        let held = c.take(pick).held;
        assert_eq!(held, ids(5, 1));
        let taken_at = c.stamp(1);
        assert!(taken_at > base, "the take stamped the entry");
        let notes = c.expire(taken_at + TTL - NS);
        assert!(
            matches!(&notes[..], [CacheNote::Evict { why, .. }] if *why == EXPIRED),
            "the untouched state left: {notes:?}"
        );
        assert_eq!(c.len(), 1);
        assert!(c.best(&ids(5, 1), 0).is_some(), "the taken state stayed");
        assert_eq!(
            c.expire(taken_at + TTL).len(),
            1,
            "and leaves at its own time"
        );
    }

    /// The time to live and the byte budget act on one cache in either order,
    /// each state leaving once and for one reason. Expiry first: the room an
    /// expired state gives back means the new state evicts nothing for the
    /// budget. Budget first: the evicted state is gone, and the later expiry
    /// counts only the states still there.
    #[test]
    fn expiry_and_the_byte_budget_act_in_either_order() {
        let base = Instant::now();
        let fill = || {
            let mut c = PromptCache::new(100).with_ttl(Some(TTL));
            c.insert(ids(5, 1), state(5, 60, None), 0.0, true);
            c.insert(ids(6, 2), state(6, 30, None), 0.0, true);
            c.restamp(0, base);
            c.restamp(1, base + Duration::from_secs(5));
            c
        };
        let mut c = fill();
        let notes = c.expire(base + TTL);
        assert!(
            matches!(&notes[..], [CacheNote::Evict { positions: 5, why, .. }] if *why == EXPIRED),
            "the older state is idle, the newer is not: {notes:?}"
        );
        let notes = c.insert(ids(7, 3), state(7, 60, None), 0.0, true);
        assert!(
            matches!(&notes[..], [CacheNote::Save { entries: 2, .. }]),
            "nothing is evicted for the budget: {notes:?}"
        );
        assert_eq!((c.len(), c.bytes(), c.expired()), (2, 90, 1));

        let mut c = fill();
        let notes = c.insert(ids(7, 3), state(7, 60, None), 0.0, true);
        assert!(
            matches!(
                &notes[0],
                CacheNote::Evict {
                    positions: 5,
                    why: "the budget",
                    ..
                }
            ),
            "{notes:?}"
        );
        assert_eq!((c.len(), c.bytes()), (2, 90));
        c.restamp(1, base + Duration::from_secs(5));
        c.restamp(0, base + Duration::from_secs(5));
        let notes = c.expire(base + TTL);
        assert!(
            notes.is_empty(),
            "the state the budget evicted is not counted: {notes:?}"
        );
        assert_eq!(c.expire(base + Duration::from_secs(15)).len(), 2);
        assert_eq!((c.len(), c.expired()), (0, 2));
    }

    /// A state whose copy still runs is never dropped for its age, as for the
    /// budget: it is due, so the caller settles what landed, and it leaves
    /// with the first expiry after its copy has. Until then the cache asks
    /// again a second on, not at once.
    #[test]
    fn a_state_in_flight_outlives_its_time_to_live_until_it_lands() {
        let base = Instant::now();
        let mut c = PromptCache::new(100).with_ttl(Some(TTL));
        let p = running(5, 20);
        c.insert_pending(ids(5, 1), p.clone(), 0.0);
        c.restamp(0, base);
        let late = base + TTL;
        assert!(c.due(late), "due, so the caller settles first");
        assert!(c.expire(late).is_empty(), "its copy still runs");
        assert_eq!(c.len(), 1);
        assert_eq!(
            c.next_expiry(late),
            Some(late + Duration::from_secs(1)),
            "asked again a second on"
        );
        assert_eq!(
            c.next_expiry(base),
            Some(late),
            "ahead of its time: its time"
        );
        assert!(c.settle(&p));
        assert_eq!(c.expire(late).len(), 1, "landed, it leaves");
        assert_eq!(c.next_expiry(late), None, "nothing is left to wake for");
    }

    /// The next expiry is the first idle end among the states, and it moves
    /// on as they leave.
    #[test]
    fn the_next_expiry_is_the_first_idle_end() {
        let base = Instant::now();
        let mut c = PromptCache::new(100).with_ttl(Some(TTL));
        assert_eq!(c.next_expiry(base), None, "an empty cache");
        c.insert(ids(5, 1), state(5, 20, None), 0.0, true);
        c.insert(ids(6, 2), state(6, 20, None), 0.0, true);
        c.restamp(0, base + Duration::from_secs(3));
        c.restamp(1, base);
        assert!(!c.due(base + TTL - NS) && c.due(base + TTL));
        assert_eq!(c.next_expiry(base), Some(base + TTL));
        c.expire(base + TTL);
        assert_eq!(
            c.next_expiry(base),
            Some(base + TTL + Duration::from_secs(3))
        );
    }
}
