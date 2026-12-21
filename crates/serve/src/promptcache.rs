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
//!
//! A named cache is a pinned state ([`PromptCache::insert_named`]), not a
//! store of its own: it has a name unique in the cache, may name the state it
//! was made from (its parent; a self-contained copy that does not lean on the
//! parent's bytes), and is exempt from every way a state leaves by itself: the
//! byte budget's LRU, the time to live, a newer state that keeps all of it, and
//! the room the engine's staging pool asks for. It leaves only when a caller
//! selects it by name or id ([`Which::Ids`]) or drops everything
//! ([`Which::Everything`]). Its bytes count against the budget like any other,
//! so a pinned state that does not fit beside the pinned ones is refused
//! ([`Refused::OverBudget`]) and never makes another pinned state leave.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use crate::engine::{CacheNote, Pending, Saved};
use crate::media::{Held, common_prefix, keep_whole_spans};
use crate::slotfile::{NameError, cache_name_key, valid_cache_name};

struct Entry {
    /// Names the state for `GET /cache` and `POST /cache/clear` (`p<id>`):
    /// drawn when the state enters the cache and kept until it leaves.
    id: u64,
    held: Held,
    state: Arc<dyn Saved>,
    /// The copy of `state` while it may still run.
    pending: Option<Pending>,
    /// When the state was saved or last taken back: its idle time counts from
    /// here ([`PromptCache::expire`]).
    used: Instant,
    /// The name of a named cache, unique in the cache.
    name: Option<String>,
    /// What the state was made from, for a named cache.
    parent: Option<Parent>,
    /// Exempt from every way the cache drops a state by itself.
    pinned: bool,
    /// What a request that starts from the name needs of it ([`NamedMeta`]),
    /// set by [`PromptCache::annotate`] once a fork made the entry.
    meta: Option<Arc<NamedMeta>>,
    /// The digest of the cache file's entry this state was loaded from
    /// ([`Incoming::digest`]); `None` for a state a request or a fork made. A
    /// file's child names its parent by name and this digest, so a child
    /// loaded after its parent finds it ([`PromptCache::link_filed_parent`]).
    filed: Option<String>,
    /// Session cache keys (`cache_key`) claiming this unpinned state: `None`
    /// means unclaimed (a keyless request wrote or touched it, a named/pinned
    /// cache, or a promoted shared-prefix trunk) and `POST /cache/release`
    /// never drops it; `Some(set)` drops once the last claiming key releases
    /// it unless promoted as the sole trunk for its prefix.
    claims: Option<HashSet<String>>,
}

/// What the HTTP threads read of a named cache to start a request from it by
/// name (the `cache` field): the ids and image spans the state holds, to check
/// that a request's prompt starts with them before any engine work, and the
/// conversation that made them, which the request's own messages follow.
/// Shared by [`Arc`], so the listing the engine thread publishes
/// ([`Listed::meta`]) carries a pointer, never a copy of the messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NamedMeta {
    /// What the state holds.
    pub held: Held,
    /// The conversation the cache was made from, as the OpenAI chat route
    /// takes it (a fork's parent's messages and its own); `None` for a cache
    /// made from a slot's sequence or a raw prompt, which no conversation
    /// renders.
    pub messages: Option<Arc<[Value]>>,
    /// The bytes of the messages' JSON text, which the messages' bound counts.
    pub messages_bytes: usize,
    pub label: Option<String>,
    /// The positions the fork that made it appended to its parent's.
    pub appended: usize,
    /// The request fields that change how the template renders the prefix
    /// (`tools`, `chat_template_kwargs`) the fork was made with, which a child
    /// fork renders with too.
    pub render: Option<Arc<Map<String, Value>>>,
}

/// What a named cache was made from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Parent {
    /// The parent's name when it was made.
    pub name: String,
    /// The parent entry, while the cache holds it: `None` for a parent that
    /// was not in the cache when this one entered (a state loaded from a file).
    /// A new entry of the parent's name is another entry, so the child's parent
    /// is gone and the child lists it so.
    pub id: Option<u64>,
}

/// How a named cache is made ([`PromptCache::insert_named`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Naming {
    pub name: String,
    pub parent: Option<Parent>,
    /// A cache of this name already in the cache is replaced (its children
    /// are then orphaned); without it the name is taken ([`Refused::Exists`]).
    pub overwrite: bool,
}

/// Why a named cache is not made, each with the name a client reads it by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The name is not one (`cache_name_invalid`), and which clause of the
    /// one name rule ([`valid_cache_name`]) says so.
    BadName(NameError),
    /// The name is taken (`cache_exists`), by the entry `id`; names that
    /// differ only in letter case are one name.
    Exists { id: u64 },
    /// The pinned states, with this one, would pass the budget
    /// (`cache_over_budget`): nothing is evicted for it, a pinned state never.
    OverBudget {
        pinned: u64,
        bytes: u64,
        budget: u64,
    },
    /// The room it needs is held by states whose copies still run
    /// (`cache_busy`): it fits once they land.
    Busy,
}

impl Refused {
    /// The name a client reads the refusal by.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Refused::BadName(_) => "cache_name_invalid",
            Refused::Exists { .. } => "cache_exists",
            Refused::OverBudget { .. } => "cache_over_budget",
            Refused::Busy => "cache_busy",
        }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::BadName(why) => write!(f, "{}: {why}", self.code()),
            Refused::Exists { id } => write!(
                f,
                "{}: the name is taken by p{id}; to replace it, say so (overwrite)",
                self.code()
            ),
            Refused::OverBudget {
                pinned,
                bytes,
                budget,
            } => write!(
                f,
                "{}: {bytes} bytes beside the {pinned} bytes already pinned pass the cache's \
                 budget of {budget}; nothing was evicted, and a pinned cache never is: clear one \
                 by name or raise --cache-ram",
                self.code()
            ),
            Refused::Busy => write!(
                f,
                "{}: the room it needs is held by states whose copies still run; try again",
                self.code()
            ),
        }
    }
}

/// Why [`PromptCache::expire`] drops a state, as its [`CacheNote::Evict`]
/// names it.
pub(crate) const EXPIRED: &str = "idle past the cache's time to live";

/// How soon [`PromptCache::next_expiry`] asks again about a state whose copy
/// still runs past its time to live: it cannot leave before its copy lands,
/// and nothing wakes the engine thread when it does.
const PENDING_RECHECK: Duration = Duration::from_secs(1);

/// Minimum shared keepable prefix positions for another remaining cache entry
/// to count as covering a session's shared prefix (for example a system prompt
/// and tool definitions inside a long conversation). Shorter conversations also
/// qualify past the scheduler's 10 % similarity floor (`kept * 10 > len`).
const TRUNK_PREFIX_MIN: usize = 64;

/// Whether `other` preserves enough of `target`'s prefix to serve as a shared
/// trunk for later sessions starting with the same head.
fn shares_trunk(other: &Entry, target: &Held) -> bool {
    let Some(last) = target.ids.len().checked_sub(1) else {
        return false;
    };
    let common = common_prefix(&other.held, target);
    let kept = keep_whole_spans(target, common.min(last), |n| other.state.keepable(n));
    kept >= TRUNK_PREFIX_MIN || (kept > 0 && kept * 10 > target.ids.len())
}

/// What [`PromptCache::take`] hands back: a state, the ids it holds, and its
/// copy while it may still run — to wait for before the state is read.
pub(crate) struct Taken {
    pub held: Held,
    pub state: Arc<dyn Saved>,
    pub pending: Option<Pending>,
    /// The id and name of the named cache the state is, when it is pinned: a
    /// state the user named is not dropped without a word naming it.
    pub pinned: Option<(u64, String)>,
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

/// What a state would lose by not being copied ([`PromptCache::lost_tail`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lost {
    /// The rows of the state the cache cannot restore.
    pub rows: usize,
    /// Whether an image span lies among those rows: reading them again runs
    /// the image encoder, which a count of rows does not show.
    pub media: bool,
    /// The id and host bytes of the state that restores the rest, `None` when
    /// none restores any.
    cover: Option<(u64, u64)>,
}

impl Lost {
    /// The host bytes of the state that covers the rest: what a copy of the
    /// state would hold, near enough, for an engine that cannot size it.
    pub(crate) fn cover_bytes(&self) -> Option<u64> {
        self.cover.map(|(_, bytes)| bytes)
    }
}

pub(crate) struct PromptCache {
    budget: u64,
    /// How long a state may idle; `None` never drops one for its age.
    ttl: Option<Duration>,
    /// Least recently used first.
    entries: Vec<Entry>,
    /// The states [`PromptCache::expire`] dropped, over the cache's life.
    expired: u64,
    /// The id the next state takes ([`Entry::id`]).
    next_id: u64,
    /// Counts the changes to what [`PromptCache::list`] shows (a state
    /// entering, leaving or taken back), so a reader that kept the last count
    /// knows its list is still current.
    changes: u64,
}

/// A state the cache holds, as [`PromptCache::list`] shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Listed {
    pub id: u64,
    /// The positions it holds.
    pub tokens: usize,
    /// The host bytes it holds.
    pub bytes: u64,
    /// When it was saved or last taken back: its idle time counts from here.
    pub used: Instant,
    pub name: Option<String>,
    pub parent: Option<Parent>,
    /// For an entry with a parent: whether the cache still holds it.
    pub parent_alive: Option<bool>,
    pub pinned: bool,
    /// The bytes it shares with its parent, `None` where no engine says so:
    /// a host state is a flat copy, no [`Saved`] reports sharing, and a 0 here
    /// would claim a fact nobody measured.
    pub shared_bytes: Option<u64>,
    /// What a request starting from the name reads ([`NamedMeta`]); `None` for
    /// an unnamed state and for a name nothing annotated.
    pub meta: Option<Arc<NamedMeta>>,
}

/// A state that left the cache by name ([`PromptCache::drain`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dropped {
    pub id: u64,
    pub tokens: usize,
    pub bytes: u64,
    pub name: Option<String>,
    pub pinned: bool,
}

/// What a clear selects ([`PromptCache::drain`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Which<'a> {
    /// The states of these ids, pinned or not: a pinned state leaves by being
    /// named.
    Ids(&'a [u64]),
    /// Every state that is not pinned.
    Unpinned,
    /// Every state, the pinned ones too.
    Everything,
}

impl Which<'_> {
    /// Whether a state is selected, as a test built once: ids are looked up in
    /// a set, so a clear of many ids costs one pass over the entries.
    fn taking(&self) -> impl Fn(&Entry) -> bool + '_ {
        let ids: HashSet<u64> = match self {
            Which::Ids(ids) => ids.iter().copied().collect(),
            _ => HashSet::new(),
        };
        move |e| match self {
            Which::Ids(_) => ids.contains(&e.id),
            Which::Unpinned => !e.pinned,
            Which::Everything => true,
        }
    }
}

/// What a clear took ([`PromptCache::drain`]).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Drained {
    /// The states that left, oldest first.
    pub dropped: Vec<Dropped>,
    /// The pinned states the selection spared ([`Which::Unpinned`]).
    pub spared_pinned: usize,
    /// The names of the states that stay and whose parent is among the
    /// dropped: they hold their own copies and stay, their parent gone.
    pub orphaned: Vec<String>,
}

/// A state kept ([`PromptCache::insert_named`]).
#[derive(Debug, PartialEq)]
pub(crate) struct Placed {
    /// The new entry's id, `None` when the state was not kept (a `Skip`).
    pub id: Option<u64>,
    pub notes: Vec<CacheNote>,
}

impl PromptCache {
    pub(crate) fn new(budget: u64) -> PromptCache {
        PromptCache {
            budget,
            ttl: None,
            entries: Vec::new(),
            expired: 0,
            next_id: 0,
            changes: 0,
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

    /// The most host bytes the states may hold.
    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }

    /// The count of changes to [`PromptCache::list`]: a state entering,
    /// leaving or taken back moves it, a copy landing does not.
    pub(crate) fn changes(&self) -> u64 {
        self.changes
    }

    /// The states, least recently used first.
    pub(crate) fn list(&self) -> Vec<Listed> {
        let alive: HashSet<u64> = self.entries.iter().map(|e| e.id).collect();
        self.entries
            .iter()
            .map(|e| Listed {
                id: e.id,
                tokens: e.held.ids.len(),
                bytes: e.state.n_bytes(),
                used: e.used,
                name: e.name.clone(),
                parent: e.parent.clone(),
                parent_alive: e
                    .parent
                    .as_ref()
                    .map(|p| p.id.is_some_and(|id| alive.contains(&id))),
                pinned: e.pinned,
                shared_bytes: None,
                meta: e.meta.clone(),
            })
            .collect()
    }

    /// Whether the cache holds the state named `id`.
    #[cfg(test)]
    pub(crate) fn has(&self, id: u64) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    /// The id of the named cache `name`.
    #[cfg(test)]
    pub(crate) fn id_of_name(&self, name: &str) -> Option<u64> {
        self.entries
            .iter()
            .find(|e| e.name.as_deref() == Some(name))
            .map(|e| e.id)
    }

    /// The first of `ids`, in the order given, that the cache does not hold:
    /// one pass over the entries, not one per id.
    pub(crate) fn first_missing(&self, ids: &[u64]) -> Option<u64> {
        let held: HashSet<u64> = self.entries.iter().map(|e| e.id).collect();
        ids.iter().copied().find(|id| !held.contains(id))
    }

    /// The ids of the named caches `names`, in the order given, or the first
    /// name no cache has: one pass over the entries, not one per name.
    pub(crate) fn ids_of_names<'n>(&self, names: &'n [String]) -> Result<Vec<u64>, &'n str> {
        let by: HashMap<&str, u64> = self
            .entries
            .iter()
            .filter_map(|e| Some((e.name.as_deref()?, e.id)))
            .collect();
        names
            .iter()
            .map(|n| by.get(n.as_str()).copied().ok_or(n.as_str()))
            .collect()
    }

    /// The host bytes the pinned states hold.
    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.pinned)
            .map(|e| e.state.n_bytes())
            .sum()
    }

    /// The copies that may still run of the states `which` selects: what a
    /// caller lands before it can drop them.
    pub(crate) fn in_flight_of(&self, which: Which<'_>) -> Vec<Pending> {
        let takes = which.taking();
        self.entries
            .iter()
            .filter(|e| takes(e))
            .filter_map(|e| e.pending.clone())
            .collect()
    }

    /// The copies that may still run of unpinned entries whose claim set holds
    /// `key`: what a caller lands before [`PromptCache::release_key`] runs.
    pub(crate) fn in_flight_for_key(&self, key: &str) -> Vec<Pending> {
        self.entries
            .iter()
            .filter(|e| !e.pinned && e.claims.as_ref().is_some_and(|c| c.contains(key)))
            .filter_map(|e| e.pending.clone())
            .collect()
    }

    /// Whether any entry currently in the cache shares at least the trunk
    /// restore floor with `held` ([`shares_trunk`]).
    pub(crate) fn has_trunk_for(&self, held: &Held) -> bool {
        self.entries.iter().any(|e| shares_trunk(e, held))
    }

    /// Releases `key` from every unpinned state's claim set ("claims + one
    /// trunk"). Any unpinned, landed state whose claim set becomes empty is
    /// dropped, except the shortest such state when no remaining entry shares
    /// at least the restore floor of prefix with it ([`shares_trunk`]), which is
    /// promoted to an unclaimed trunk (`claims = None`) so the next session
    /// with the same prefix still restores it. Pinned states and unclaimed
    /// states are never touched.
    pub(crate) fn release_key(&mut self, key: &str) -> Vec<Dropped> {
        let mut candidates: Vec<usize> = Vec::new();
        for (i, e) in self.entries.iter_mut().enumerate() {
            if e.pinned {
                continue;
            }
            if let Some(claims) = &mut e.claims
                && claims.remove(key)
                && claims.is_empty()
                && e.pending.is_none()
            {
                candidates.push(i);
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        let drop_set: HashSet<usize> = candidates.iter().copied().collect();
        let shortest = candidates
            .iter()
            .copied()
            .min_by_key(|&i| (self.entries[i].held.ids.len(), self.entries[i].id))
            .expect("candidates is non-empty");
        let covered = self
            .entries
            .iter()
            .enumerate()
            .filter(|(i, _)| !drop_set.contains(i))
            .any(|(_, other)| shares_trunk(other, &self.entries[shortest].held));
        if !covered {
            self.entries[shortest].claims = None;
            candidates.retain(|&i| i != shortest);
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut dropped = Vec::with_capacity(candidates.len());
        let drop_final: HashSet<usize> = candidates.into_iter().collect();
        let mut idx = 0usize;
        self.entries.retain(|e| {
            let keep = !drop_final.contains(&idx);
            idx += 1;
            if !keep {
                dropped.push(Dropped {
                    id: e.id,
                    tokens: e.held.ids.len(),
                    bytes: e.state.n_bytes(),
                    name: e.name.clone(),
                    pinned: e.pinned,
                });
            }
            keep
        });
        self.changes += u64::from(!dropped.is_empty());
        dropped
    }

    /// The states `which` selects leave, oldest first, and are returned with
    /// how many pinned states the selection spared and which states stay with
    /// their parent among the dropped. A state whose copy still runs stays, as
    /// it does for the budget and the time to live: the caller lands the
    /// copies first ([`PromptCache::in_flight_of`]).
    pub(crate) fn drain(&mut self, which: Which<'_>) -> Drained {
        let mut out = Drained::default();
        let takes = which.taking();
        self.entries.retain(|e| {
            if !takes(e) {
                out.spared_pinned += usize::from(e.pinned && matches!(which, Which::Unpinned));
                return true;
            }
            if e.pending.is_some() {
                return true;
            }
            out.dropped.push(Dropped {
                id: e.id,
                tokens: e.held.ids.len(),
                bytes: e.state.n_bytes(),
                name: e.name.clone(),
                pinned: e.pinned,
            });
            false
        });
        // `Which::Unpinned` leaves pinned states alone, so the count above
        // only sees them there; it is what the selection spared, not all it left.
        let gone: HashSet<u64> = out.dropped.iter().map(|d| d.id).collect();
        out.orphaned = self
            .entries
            .iter()
            .filter(|e| {
                e.parent
                    .as_ref()
                    .and_then(|p| p.id)
                    .is_some_and(|pid| gone.contains(&pid))
            })
            .filter_map(|e| e.name.clone())
            .collect();
        self.changes += u64::from(!out.dropped.is_empty());
        out
    }

    pub(crate) fn contains(&self, state: &Weak<dyn Saved>, held: &Held) -> bool {
        self.entries
            .iter()
            .any(|e| e.held == *held && state.ptr_eq(&Arc::downgrade(&e.state)))
    }

    /// The `Skip` an unpinned state of `positions` and `bytes` bytes is
    /// refused with before any copy of it is taken, `None` when it may be
    /// kept: its bytes beside the pinned states' pass the budget, since a
    /// pinned state never leaves for it ([`PromptCache::place`] would skip it
    /// after the copy was paid for). One check with the one `place` makes.
    pub(crate) fn admission(&self, positions: usize, bytes: u64) -> Option<CacheNote> {
        let pinned = self.pinned_bytes();
        (bytes.saturating_add(pinned) > self.budget).then(|| CacheNote::Skip {
            positions,
            why: if pinned == 0 {
                format!(
                    "its {bytes} bytes pass the cache's budget of {}",
                    self.budget
                )
            } else {
                format!(
                    "its {bytes} bytes pass the cache's budget of {} beside the {pinned} bytes \
                     of pinned states, which leave only by name",
                    self.budget
                )
            },
        })
    }

    /// The `Skip` a state of any size is refused with when the pinned states
    /// alone fill the budget, `None` otherwise: for an engine that cannot say
    /// how big its snapshot is before the copy ([`PromptCache::admission`]
    /// needs the bytes), a state of one byte or more does not fit beside them
    /// either, so the copy is not taken.
    pub(crate) fn pinned_full(&self, positions: usize) -> Option<CacheNote> {
        let pinned = self.pinned_bytes();
        (pinned >= self.budget).then(|| CacheNote::Skip {
            positions,
            why: format!(
                "the {pinned} bytes of pinned states fill the cache's budget of {}, and they \
                 leave only by name",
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
                    let held = &self.entries[b.index];
                    kept == b.kept
                        && ((e.pending.is_none() && held.pending.is_some())
                            // Of equals that both landed (or both run), a named
                            // cache is the pick, whatever is more recent: the
                            // one the user made stays what a request starts from.
                            || (e.pending.is_some() == held.pending.is_some()
                                && e.pinned
                                && !held.pinned))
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
    #[cfg(test)]
    pub(crate) fn take(&mut self, pick: Pick) -> Taken {
        self.take_for(pick, None)
    }

    /// [`PromptCache::take`] recording the restoring request's session key: an
    /// unpinned entry claimed by keys adds `key` to its claim set, and a
    /// keyless restore (`None`) marks it unclaimed for good.
    pub(crate) fn take_for(&mut self, pick: Pick, key: Option<&str>) -> Taken {
        let mut e = self.entries.remove(pick.index);
        e.used = Instant::now();
        if !e.pinned {
            match key {
                Some(k) => {
                    if let Some(claims) = &mut e.claims {
                        claims.insert(k.to_owned());
                    }
                }
                None => e.claims = None,
            }
        }
        self.changes += 1;
        let got = Taken {
            held: e.held.clone(),
            state: Arc::clone(&e.state),
            pending: e.pending.clone(),
            pinned: Self::named(&e),
        };
        self.entries.push(e);
        got
    }

    /// The id and name of `e` when it is a pinned, named cache.
    fn named(e: &Entry) -> Option<(u64, String)> {
        e.pinned.then(|| (e.id, e.name.clone().unwrap_or_default()))
    }

    /// The id and name of the pinned cache that holds `state`, if the cache
    /// still holds it.
    pub(crate) fn pinned_holding(&self, state: &Arc<dyn Saved>) -> Option<(u64, String)> {
        self.entries
            .iter()
            .find(|e| Arc::ptr_eq(&e.state, state))
            .and_then(Self::named)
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
        let before = self.entries.len();
        self.entries.retain(|e| !Arc::ptr_eq(&e.state, state));
        self.changes += u64::from(self.entries.len() != before);
    }

    /// Whether a state already keeps all of `req`: its held sequence extends
    /// `req`'s and it keeps every prefix of it.
    pub(crate) fn covers(&self, req: &Held) -> bool {
        self.entries
            .iter()
            .any(|e| e.held.starts_with(req) && keeps_prefixes(&*e.state, req.ids.len(), |n| n))
    }

    /// What a state of `held` would lose by not being copied: the rows of it
    /// the cache cannot restore, which is `held` less what the state that
    /// keeps the most of it ([`PromptCache::best`], the rule `take` ranks by)
    /// keeps, so for a hybrid state it is the rows past the nearest carried
    /// checkpoint. With no state that keeps any of it, all of `held`.
    pub(crate) fn lost_tail(&self, held: &Held) -> Lost {
        let pick = self.best(held, 0);
        let kept = pick.map_or(0, |p| p.kept);
        Lost {
            rows: held.ids.len() - kept,
            media: held.media.iter().any(|s| s.end() > kept),
            cover: pick.map(|p| {
                let e = &self.entries[p.index];
                (e.id, e.state.n_bytes())
            }),
        }
    }

    /// The state `lost` names as the one that covers the rest is made the
    /// most recent and its idle time begun again at `now`, as
    /// [`PromptCache::take`] does for a state taken back: a state the cache
    /// did not copy again stands for the one the slot holds, so it must not
    /// age, or leave the byte budget before, or expire under `--cache-ttl`
    /// while it is in use. A pinned state is left as it is: it never ages or
    /// leaves, and a listing shows it where it was.
    #[cfg(test)]
    pub(crate) fn touch(&mut self, lost: &Lost, now: Instant) {
        self.touch_for(lost, now, None);
    }

    /// [`PromptCache::touch`] recording the touching slot's session key, with
    /// the same claim semantics as [`PromptCache::take_for`].
    pub(crate) fn touch_for(&mut self, lost: &Lost, now: Instant, key: Option<&str>) {
        let Some((id, _)) = lost.cover else { return };
        let Some(i) = self.entries.iter().position(|e| e.id == id && !e.pinned) else {
            return;
        };
        let mut e = self.entries.remove(i);
        e.used = now;
        match key {
            Some(k) => {
                if let Some(claims) = &mut e.claims {
                    claims.insert(k.to_owned());
                }
            }
            None => e.claims = None,
        }
        self.changes += 1;
        self.entries.push(e);
    }

    /// Keeps `state` of `held` (as many ids as it holds positions): the
    /// states it keeps all of leave, then the oldest until it fits. Returns
    /// what happened, in order, the `Save` carrying `ms` and `copied`
    /// ([`CacheNote::Save`]); a state over the whole budget is refused (a
    /// `Skip`), and the cache is then as it was.
    #[cfg(test)]
    pub(crate) fn insert(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        ms: f64,
        copied: bool,
    ) -> Vec<CacheNote> {
        self.insert_keyed(held, state, ms, copied, None)
    }

    /// [`PromptCache::insert`] tagged with an optional session `key`.
    pub(crate) fn insert_keyed(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        ms: f64,
        copied: bool,
        key: Option<&str>,
    ) -> Vec<CacheNote> {
        let positions = held.ids.len();
        Self::kept(
            positions,
            self.place(held, state, None, ms, copied, None, None, key),
        )
    }

    /// Keeps `state` of `held` as [`PromptCache::insert`] does, a snapshot
    /// taken on the request path because the engine's staging pool had no
    /// room for a copy off it, tagged with an optional session `key`: the
    /// `Save` names why (`fallback`, [`CacheNote::Save`]).
    pub(crate) fn insert_fallback_keyed(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        ms: f64,
        fallback: &'static str,
        key: Option<&str>,
    ) -> Vec<CacheNote> {
        let positions = held.ids.len();
        Self::kept(
            positions,
            self.place(held, state, None, ms, true, Some(fallback), None, key),
        )
    }

    /// The notes of an unnamed state's placing. Only a named state is
    /// refused ([`Refused`]); were one ever to be here, it is a `Skip`
    /// naming the refusal, never a state kept or dropped without a word.
    fn kept(positions: usize, placed: Result<Placed, Refused>) -> Vec<CacheNote> {
        match placed {
            Ok(p) => p.notes,
            Err(r) => vec![CacheNote::Skip {
                positions,
                why: r.to_string(),
            }],
        }
    }

    /// Keeps `state` of `held` as a named, pinned cache: it leaves only by
    /// being selected by name or id ([`Which`]), is never evicted for the
    /// budget or the staging room, never expires and is not replaced by a
    /// newer state that keeps all of it. Its bytes count against the budget;
    /// when they and the pinned states' pass it, it is refused
    /// ([`Refused::OverBudget`]) and the cache is as it was. Unpinned states
    /// leave for it as they do for any state. A name already in the cache is
    /// refused ([`Refused::Exists`]) unless `naming.overwrite` is set, which
    /// replaces that cache (its children keep their copies and list their
    /// parent as gone).
    pub(crate) fn insert_named(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        naming: Naming,
        ms: f64,
        copied: bool,
    ) -> Result<Placed, Refused> {
        self.place(held, state, None, ms, copied, None, Some(naming), None)
    }

    /// [`PromptCache::insert_named`] of a state whose copy still runs.
    pub(crate) fn insert_named_pending(
        &mut self,
        held: Held,
        pending: Pending,
        naming: Naming,
        ms: f64,
    ) -> Result<Placed, Refused> {
        let state = Arc::clone(pending.state());
        self.place(
            held,
            state,
            Some(pending),
            ms,
            true,
            None,
            Some(naming),
            None,
        )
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
            let due =
                !e.pinned && e.pending.is_none() && now.saturating_duration_since(e.used) >= ttl;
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
        self.changes += u64::from(!notes.is_empty());
        notes
    }

    /// Whether a state is idle for the time to live by `now`, one whose copy
    /// still runs included: the caller settles the copies that landed
    /// before [`PromptCache::expire`] can drop it.
    pub(crate) fn due(&self, now: Instant) -> bool {
        self.ttl.is_some_and(|ttl| {
            self.entries
                .iter()
                .any(|e| !e.pinned && e.used.checked_add(ttl).is_some_and(|at| at <= now))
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
            .filter(|e| !e.pinned)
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
    /// that copy writes the staging, and a pinned one never does. `None`, the
    /// cache as it was, when every entry's copy still runs or is pinned, or
    /// the cache holds none.
    pub(crate) fn evict_oldest_landed(&mut self) -> Option<CacheNote> {
        let i = self
            .entries
            .iter()
            .position(|e| e.pending.is_none() && !e.pinned)?;
        let e = self.entries.remove(i);
        self.changes += 1;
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
    #[cfg(test)]
    pub(crate) fn insert_pending(
        &mut self,
        held: Held,
        pending: Pending,
        ms: f64,
    ) -> Vec<CacheNote> {
        self.insert_pending_keyed(held, pending, ms, None)
    }

    /// [`PromptCache::insert_pending`] tagged with an optional session `key`.
    pub(crate) fn insert_pending_keyed(
        &mut self,
        held: Held,
        pending: Pending,
        ms: f64,
        key: Option<&str>,
    ) -> Vec<CacheNote> {
        let state = Arc::clone(pending.state());
        let positions = held.ids.len();
        Self::kept(
            positions,
            self.place(held, state, Some(pending), ms, true, None, None, key),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        pending: Option<Pending>,
        ms: f64,
        copied: bool,
        fallback: Option<&'static str>,
        naming: Option<Naming>,
        session_key: Option<&str>,
    ) -> Result<Placed, Refused> {
        let bytes = state.n_bytes();
        let positions = held.ids.len();
        // A named cache is refused by name before anything else, and one
        // that replaces another by name needs that one's copy landed.
        let mut replaced = None;
        if let Some(n) = &naming {
            valid_cache_name(&n.name).map_err(Refused::BadName)?;
            // Two names that differ only in letter case are one name: they are
            // one file on macOS and Windows ([`cache_name_key`]).
            let key = cache_name_key(&n.name);
            if let Some(i) = self
                .entries
                .iter()
                .position(|e| e.name.as_ref().is_some_and(|x| cache_name_key(x) == key))
            {
                if !n.overwrite {
                    return Err(Refused::Exists {
                        id: self.entries[i].id,
                    });
                }
                if self.entries[i].pending.is_some() {
                    return Err(Refused::Busy);
                }
                replaced = Some(i);
            }
            // Pinned states are never evicted, so what the pinned states and
            // this one hold must fit the budget by themselves.
            let pinned: u64 = self
                .entries
                .iter()
                .enumerate()
                .filter(|&(i, e)| e.pinned && Some(i) != replaced)
                .map(|(_, e)| e.state.n_bytes())
                .sum();
            if pinned + bytes > self.budget {
                return Err(Refused::OverBudget {
                    pinned,
                    bytes,
                    budget: self.budget,
                });
            }
        } else if let Some(note) = self.admission(positions, bytes) {
            return Ok(Placed {
                id: None,
                notes: vec![note],
            });
        }
        // What leaves, decided before anything does: the cache the new name
        // replaces, the entries the new state keeps all of, then the oldest,
        // none of them one whose copy still runs and none of them pinned.
        let mut gone: Vec<(usize, &'static str)> = Vec::new();
        let mut held_bytes = self.bytes();
        if let Some(i) = replaced {
            gone.push((i, "a cache of the same name replaced it"));
            held_bytes -= self.entries[i].state.n_bytes();
        }
        for (i, e) in self.entries.iter().enumerate() {
            // A keyed state subsumes only an older state owned exclusively by
            // that same key, never an unclaimed trunk or another session's
            // state, so releasing the key later drops its own growth without
            // losing the shared trunk.
            let same_owner = match session_key {
                None => true,
                Some(k) => e
                    .claims
                    .as_ref()
                    .is_some_and(|c| c.len() == 1 && c.contains(k)),
            };
            let covered = !e.pinned
                && e.pending.is_none()
                && same_owner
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
            if !e.pinned && e.pending.is_none() && !gone.iter().any(|&(g, _)| g == i) {
                gone.push((i, "the budget"));
                held_bytes -= e.state.n_bytes();
            }
        }
        if held_bytes + bytes > self.budget {
            if naming.is_some() {
                return Err(Refused::Busy);
            }
            // The pinned states fit beside it ([`PromptCache::admission`]),
            // so the room it needs is held by states whose copies still run.
            let why = format!(
                "its {bytes} bytes fit the cache's budget of {} only past the states whose \
                 copies still run",
                self.budget
            );
            return Ok(Placed {
                id: None,
                notes: vec![CacheNote::Skip { positions, why }],
            });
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
        let id = self.next_id;
        self.next_id += 1;
        self.changes += 1;
        let (name, parent, pinned) = match naming {
            Some(n) => (Some(n.name), n.parent, true),
            None => (None, None, false),
        };
        let claims = if pinned {
            None
        } else {
            session_key.map(|k| HashSet::from([k.to_owned()]))
        };
        self.entries.push(Entry {
            id,
            held,
            state,
            pending,
            used: Instant::now(),
            name,
            parent,
            pinned,
            meta: None,
            filed: None,
            claims,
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
        Ok(Placed {
            id: Some(id),
            notes,
        })
    }
}

/// What the fork route and the `cache` field ask of the named caches.
impl PromptCache {
    /// Attaches `meta` to the entry `id`, which a fork just made: false when
    /// the cache no longer holds it. The listing changes, so the view is
    /// published again.
    pub(crate) fn annotate(&mut self, id: u64, meta: NamedMeta) -> bool {
        let Some(e) = self.entries.iter_mut().find(|e| e.id == id) else {
            return false;
        };
        e.meta = Some(Arc::new(meta));
        self.changes += 1;
        true
    }

    /// Records that the entry `id`, which a load just placed, is the file entry of `digest`
    /// ([`Incoming::digest`]).
    pub(crate) fn file_in(&mut self, id: u64, digest: String) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.filed = Some(digest);
            self.changes += 1;
        }
    }

    /// Makes the entry `child`, which a load just placed with a parent that the cache did not hold
    /// ([`Parent::id`] `None`), the child of the entry named `parent` that was loaded from the file entry of
    /// `digest`: the one this file's child was made from, whether it came in the same load or an earlier
    /// one. False (the parent stays gone) when no entry of that name and digest is held, so a parent
    /// replaced by another entry of the name is not taken for the one the child was made from.
    pub(crate) fn link_filed_parent(&mut self, child: u64, parent: &str, digest: &str) -> bool {
        let Some(found) = self
            .entries
            .iter()
            .find(|e| e.name.as_deref() == Some(parent) && e.filed.as_deref() == Some(digest))
            .map(|e| e.id)
        else {
            return false;
        };
        let Some(e) = self.entries.iter_mut().find(|e| e.id == child) else {
            return false;
        };
        let Some(p) = e.parent.as_mut() else {
            return false;
        };
        p.id = Some(found);
        self.changes += 1;
        true
    }

    /// The positions of the pinned entry `id`, `None` when the cache holds no
    /// pinned entry of that id (it was cleared, replaced or never pinned).
    pub(crate) fn pinned_tokens(&self, id: u64) -> Option<usize> {
        self.entries
            .iter()
            .find(|e| e.id == id && e.pinned)
            .map(|e| e.held.ids.len())
    }

    /// The bytes of JSON text the named caches' messages hold, which a fork's
    /// bound counts; `without`: the entry of this name (case folded), the one
    /// a fork that overwrites it replaces, is left out.
    pub(crate) fn messages_bytes(&self, without: Option<&str>) -> usize {
        let key = without.map(cache_name_key);
        self.entries
            .iter()
            .filter(|e| {
                key.as_deref()
                    .is_none_or(|k| e.name.as_ref().is_none_or(|n| cache_name_key(n) != k))
            })
            .filter_map(|e| e.meta.as_ref())
            .map(|m| m.messages_bytes)
            .sum()
    }

    /// The bytes of JSON text the named caches' messages hold but for the caches whose names (as
    /// [`cache_name_key`] folds them) are in `keys`: what stays beside the caches a load replaces.
    pub(crate) fn messages_bytes_but(&self, keys: &HashSet<String>) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                e.name
                    .as_ref()
                    .is_none_or(|n| !keys.contains(&cache_name_key(n)))
            })
            .filter_map(|e| e.meta.as_ref())
            .map(|m| m.messages_bytes)
            .sum()
    }

    /// The host bytes of the cache named `name` (case folded), 0 when none is.
    pub(crate) fn bytes_named(&self, name: &str) -> u64 {
        let key = cache_name_key(name);
        self.entries
            .iter()
            .find(|e| e.name.as_ref().is_some_and(|n| cache_name_key(n) == key))
            .map_or(0, |e| e.state.n_bytes())
    }

    /// The id of the cache named `name`, letter case folded as names are
    /// ([`PromptCache::insert_named`]): the one a fork of that name would
    /// find taken.
    pub(crate) fn id_named(&self, name: &str) -> Option<u64> {
        let key = cache_name_key(name);
        self.entries
            .iter()
            .find(|e| e.name.as_ref().is_some_and(|n| cache_name_key(n) == key))
            .map(|e| e.id)
    }
}

pub(crate) fn keeps_prefixes(
    state: &dyn Saved,
    positions: usize,
    kept: impl Fn(usize) -> usize,
) -> bool {
    (1..=positions).rev().all(|n| state.keepable(n) >= kept(n))
}

// ------------------------------------------------------------ cache files
//
// What `POST /cache/save` reads of the cache and `POST /cache/load` puts into it (`cachestore`): new
// functions beside the cache's own, none of them changing how a state enters, ranks or leaves.

/// A state of the cache (or a slot's, snapshotted) for a cache file to keep: its host copy, shared and
/// never duplicated, with what the file's manifest records of it.
pub(crate) struct Saveable {
    /// The slot a snapshot is of.
    pub slot: Option<usize>,
    /// The cache entry this is, `None` for a slot's snapshot: a child's `parent.id` names the entry a file's
    /// parent link is made to.
    pub id: Option<u64>,
    pub name: Option<String>,
    pub held: Held,
    pub state: Arc<dyn Saved>,
    pub parent: Option<Parent>,
    /// What a fork kept beside the state ([`NamedMeta`]): the file keeps it, so that the entry loaded back is
    /// the one the fork made.
    pub meta: Option<Arc<NamedMeta>>,
    /// The state's copy, when it may still run ([`Engine::snapshot_begin`]): its bytes are read only after
    /// the copy's flight has landed (`Flight::wait`, which any thread may call).
    pub copy: Option<Pending>,
}

/// A state a cache file kept, read whole into host memory off the engine thread, to be taken by the
/// engine and kept as a named cache ([`PromptCache::load_named`]).
pub(crate) struct Incoming {
    pub name: String,
    pub held: Held,
    /// The engine's bytes of the state (`Saved::write_state`'s), the entry's header not among them.
    pub bytes: Vec<u8>,
    /// The entry's own digest in the file ([`crate::cachefile::Entry::digest`]): what a child's `parent_digest`
    /// names.
    pub digest: String,
    /// The parent the file names (its `id` is `None`: the cache has not placed it), and the digest it gives
    /// for the parent entry; `""` where the file's parent was not in the file when it was saved.
    pub parent: Option<Parent>,
    pub parent_digest: String,
    /// What the fork that made the entry kept beside its state, when the file says a fork made it.
    pub meta: Option<NamedMeta>,
}

/// A state a cache file's load put into the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Filed {
    pub id: u64,
    pub name: String,
    pub tokens: usize,
    pub bytes: u64,
    /// Whether a request that shares only the first `n` ids of the entry is served from them (the engine's
    /// state keeps every prefix, [`keeps_prefixes`]); `false` for a seat that takes a state whole, which a
    /// request must match to the last id.
    pub prefixes: bool,
    /// The parent the file's entry names and whether the load linked to it ([`PromptCache::link_filed_parent`]):
    /// `false` when the cache holds no entry of that name made from that entry's digest, so the child is
    /// listed without a live parent. `None` for an entry that names none.
    pub parent: Option<(String, bool)>,
}

impl PromptCache {
    /// The named states of `names` (or of every name, `None`), least recently used first within the
    /// order given, shared not copied, and how many states have no name (a cache file keeps named
    /// states alone). A name the cache does not hold is the `Err`.
    pub(crate) fn saveables<'n>(
        &self,
        names: Option<&'n [String]>,
    ) -> Result<(Vec<Saveable>, usize), &'n str> {
        let make = |e: &Entry| Saveable {
            slot: None,
            id: Some(e.id),
            name: e.name.clone(),
            held: e.held.clone(),
            state: Arc::clone(&e.state),
            parent: e.parent.clone(),
            meta: e.meta.clone(),
            copy: e.pending.clone(),
        };
        match names {
            Some(names) => {
                let mut out = Vec::with_capacity(names.len());
                for n in names {
                    let e = self
                        .entries
                        .iter()
                        .find(|e| e.name.as_deref() == Some(n.as_str()))
                        .ok_or(n.as_str())?;
                    out.push(make(e));
                }
                Ok((out, 0))
            }
            None => {
                let named: Vec<Saveable> = self
                    .entries
                    .iter()
                    .filter(|e| e.name.is_some())
                    .map(make)
                    .collect();
                let unnamed = self.entries.len() - named.len();
                Ok((named, unnamed))
            }
        }
    }

    /// The host bytes the pinned states hold but for the caches whose names (as [`cache_name_key`] folds them)
    /// are in `keys`, which a load replaces.
    pub(crate) fn pinned_bytes_but(&self, keys: &HashSet<String>) -> u64 {
        self.entries
            .iter()
            .filter(|e| {
                e.pinned
                    && !e
                        .name
                        .as_deref()
                        .is_some_and(|n| keys.contains(&cache_name_key(n)))
            })
            .map(|e| e.state.n_bytes())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::{
        Dropped, EXPIRED, NameError, Naming, Parent, PromptCache, Refused, Which, valid_cache_name,
    };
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

    pub(super) fn state(n: usize, bytes: u64, hole: Option<usize>) -> Arc<dyn Saved> {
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

    pub(super) fn ids(n: usize, seed: u32) -> Held {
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
    /// What the list shows of a state: a state is named when it enters the
    /// cache, keeps its name through a take (which only makes it the most
    /// recent) and never gives it to another once it leaves, and each change
    /// of the list moves the count a reader keeps. Mutants: the id drawn at
    /// the take, the id reused after a leave, a take that moves no count.
    #[test]
    fn a_state_keeps_its_id_and_the_list_says_what_it_holds() {
        let mut c = PromptCache::new(1 << 20);
        assert_eq!(c.changes(), 0);
        let a = ids(10, 1);
        c.insert(a.clone(), state(10, 100, None), 0.0, true);
        c.insert(ids(20, 2), state(20, 200, None), 0.0, true);
        let listed = |c: &PromptCache| {
            c.list()
                .iter()
                .map(|e| (e.id, e.tokens, e.bytes))
                .collect::<Vec<_>>()
        };
        assert_eq!(listed(&c), [(0, 10, 100), (1, 20, 200)]);
        assert_eq!(c.budget(), 1 << 20);
        let saved = c.changes();
        assert!(saved >= 2, "two inserts moved the count: {saved}");
        // A request that continues the first state takes it back: still p0,
        // now the most recent.
        let mut req = a;
        req.ids.push(9_999);
        let pick = c.best(&req, 0).expect("the first state serves it");
        c.take(pick);
        assert_eq!(listed(&c), [(1, 20, 200), (0, 10, 100)]);
        assert!(c.changes() > saved, "a take changes the list");
        assert!(c.has(0) && c.has(1) && !c.has(2));
        // Named states leave, oldest first; ids are never given again.
        let before = c.changes();
        let gone = c.drain(Which::Ids(&[1, 7]));
        assert_eq!(
            gone.dropped,
            [Dropped {
                id: 1,
                tokens: 20,
                bytes: 200,
                name: None,
                pinned: false,
            }]
        );
        assert_eq!(listed(&c), [(0, 10, 100)]);
        assert!(c.changes() > before);
        let quiet = c.changes();
        assert!(
            c.drain(Which::Ids(&[1])).dropped.is_empty(),
            "nothing named is left"
        );
        assert_eq!(
            c.changes(),
            quiet,
            "a drain that took nothing changes nothing"
        );
        c.insert(ids(30, 3), state(30, 300, None), 0.0, true);
        assert_eq!(listed(&c), [(0, 10, 100), (2, 30, 300)]);
        let all = c.drain(Which::Unpinned);
        assert_eq!(all.dropped.iter().map(|d| d.bytes).sum::<u64>(), 400);
        assert!(c.list().is_empty() && c.bytes() == 0);
    }

    /// A drain never takes a state whose copy still runs: the staging it
    /// fills is not freed while it writes it, so the caller lands the copies
    /// of the states it names first ([`PromptCache::in_flight_of`]) and the
    /// state leaves with the next drain. Mutants: the drain taking a state in
    /// flight, `in_flight_of` ignoring the names.
    #[test]
    fn a_drain_leaves_the_state_whose_copy_runs() {
        let mut c = PromptCache::new(1 << 20);
        let p = running(5, 40);
        c.insert_pending(ids(5, 1), p.clone(), 0.0);
        c.insert(ids(6, 2), state(6, 50, None), 0.0, true);
        assert_eq!(c.in_flight_of(Which::Unpinned).len(), 1);
        assert_eq!(c.in_flight_of(Which::Ids(&[0])).len(), 1);
        assert!(
            c.in_flight_of(Which::Ids(&[1])).is_empty(),
            "named another state"
        );
        let gone = c.drain(Which::Unpinned);
        assert_eq!(gone.dropped.iter().map(|d| d.id).collect::<Vec<_>>(), [1]);
        assert_eq!(c.len(), 1, "the state in flight stays");
        assert!(c.settle(&p));
        let rest = c.drain(Which::Unpinned);
        assert_eq!(rest.dropped.iter().map(|d| d.id).collect::<Vec<_>>(), [0]);
    }
    pub(super) fn named(name: &str) -> Naming {
        Naming {
            name: name.to_owned(),
            parent: None,
            overwrite: false,
        }
    }

    /// The ids of the entries, least recently used first.
    fn entry_ids(c: &PromptCache) -> Vec<u64> {
        c.list().iter().map(|e| e.id).collect()
    }

    /// A pinned state is exempt from the byte budget's LRU: a state that needs
    /// room makes the oldest unpinned state leave, though the pinned one is
    /// older. Mutant: the budget loop not looking at `pinned`.
    #[test]
    fn a_pinned_state_is_not_evicted_for_the_budget() {
        let mut c = PromptCache::new(100);
        let a = c
            .insert_named(ids(10, 1), state(10, 40, None), named("a"), 0.0, true)
            .expect("fits");
        assert_eq!(a.id, Some(0));
        c.insert(ids(10, 2), state(10, 40, None), 0.0, true);
        assert_eq!(entry_ids(&c), [0, 1]);
        // 40 + 40 + 40 > 100: one leaves, and it is the unpinned p1.
        let notes = c.insert(ids(10, 3), state(10, 40, None), 0.0, true);
        assert!(
            matches!(
                &notes[..],
                [
                    CacheNote::Evict {
                        bytes: 40,
                        why: "the budget",
                        ..
                    },
                    CacheNote::Save { .. }
                ]
            ),
            "{notes:?}"
        );
        assert_eq!(entry_ids(&c), [0, 2], "the oldest, pinned, state stays");
        assert_eq!(c.bytes(), 80, "pinned bytes count against the budget");
        assert_eq!(c.pinned_bytes(), 40);
    }

    /// A pinned state never expires, wakes nothing and is not counted by
    /// `due` or `next_expiry`, so the engine thread does not loop on a state
    /// that cannot leave. Mutants: `expire`, `due` and `next_expiry` each
    /// ignoring `pinned`.
    #[test]
    fn a_pinned_state_does_not_expire_and_wakes_nothing() {
        let base = Instant::now();
        let mut c = PromptCache::new(1000).with_ttl(Some(TTL));
        c.insert_named(ids(5, 1), state(5, 20, None), named("a"), 0.0, true)
            .expect("fits");
        c.insert(ids(5, 2), state(5, 20, None), 0.0, true);
        c.restamp(0, base);
        c.restamp(1, base);
        let far = base + TTL * 100;
        let notes = c.expire(far);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(entry_ids(&c), [0], "only the pinned state is left");
        assert_eq!(c.expired(), 1);
        assert!(!c.due(far), "a pinned state is never due");
        assert_eq!(c.next_expiry(far), None, "and sets no timer");
        assert!(c.expire(far).is_empty());
        // Taking it back changes nothing of that.
        let mut req = ids(5, 1);
        req.push(9_999);
        let pick = c.best(&req, 0).expect("the pinned state serves it");
        c.take(pick);
        assert!(!c.due(far + TTL * 100));
        assert!(c.expire(far + TTL * 100).is_empty());
    }

    /// A newer state that keeps all of a pinned one does not replace it, as it
    /// replaces an unpinned one; both stay, the pinned state's bytes counted.
    /// A named state that extends an unpinned one replaces that one as any
    /// newer state does. Mutant: `covered` not looking at `pinned`.
    #[test]
    fn a_newer_state_does_not_replace_a_pinned_one() {
        let mut c = PromptCache::new(1000);
        let base = ids(10, 1);
        c.insert_named(base.clone(), state(10, 40, None), named("base"), 0.0, true)
            .expect("fits");
        let mut longer = base.clone();
        longer.ids.extend(ids(10, 500).ids);
        let notes = c.insert(longer.clone(), state(20, 60, None), 0.0, true);
        assert!(
            notes.iter().all(|n| !matches!(n, CacheNote::Evict { .. })),
            "{notes:?}"
        );
        assert_eq!(entry_ids(&c), [0, 1], "the pinned base and its extension");
        // The same extension, unpinned base: replaced.
        let mut d = PromptCache::new(1000);
        d.insert(base.clone(), state(10, 40, None), 0.0, true);
        let notes = d.insert(longer.clone(), state(20, 60, None), 0.0, true);
        assert!(
            matches!(
                &notes[..],
                [
                    CacheNote::Evict {
                        why: "a newer state keeps all of it",
                        ..
                    },
                    CacheNote::Save { .. }
                ]
            ),
            "{notes:?}"
        );
        // A named extension of an unpinned base replaces the base.
        let mut e = PromptCache::new(1000);
        e.insert(base, state(10, 40, None), 0.0, true);
        e.insert_named(longer, state(20, 60, None), named("ex"), 0.0, true)
            .expect("fits");
        assert_eq!(entry_ids(&e), [1]);
    }

    /// The room the engine's staging pool asks for is not made of a pinned
    /// state: the oldest unpinned state leaves, and with only pinned states
    /// left nothing does. Mutant: `evict_oldest_landed` not looking at `pinned`.
    #[test]
    fn a_pinned_state_does_not_leave_for_the_staging_room() {
        let mut c = PromptCache::new(1000);
        c.insert_named(ids(5, 1), state(5, 20, None), named("a"), 0.0, true)
            .expect("fits");
        c.insert(ids(5, 2), state(5, 20, None), 0.0, true);
        assert!(c.evict_oldest_landed().is_some());
        assert_eq!(entry_ids(&c), [0], "the unpinned state left");
        let changes = c.changes();
        assert!(c.evict_oldest_landed().is_none(), "only the pinned remains");
        assert_eq!(c.changes(), changes);
        assert_eq!(c.len(), 1);
    }

    /// A pinned state that does not fit beside the pinned ones is refused by
    /// name with what held it, the cache as it was: no pinned state is
    /// evicted for it, and an unpinned one leaves only when that makes it
    /// fit. Mutants: the check removed (the refusal then reads as a busy
    /// cache), pinned states counted as evictable.
    #[test]
    fn a_pinned_state_over_the_budget_is_refused_and_evicts_no_pinned_state() {
        let mut c = PromptCache::new(100);
        c.insert_named(ids(5, 1), state(5, 60, None), named("a"), 0.0, true)
            .expect("fits");
        let changes = c.changes();
        let refused = c
            .insert_named(ids(5, 2), state(5, 50, None), named("b"), 0.0, true)
            .expect_err("60 + 50 pass 100");
        assert_eq!(
            refused,
            Refused::OverBudget {
                pinned: 60,
                bytes: 50,
                budget: 100
            }
        );
        assert_eq!(refused.code(), "cache_over_budget");
        assert!(
            refused.to_string().contains("nothing was evicted"),
            "{refused}"
        );
        assert_eq!(
            (entry_ids(&c), c.changes()),
            (vec![0], changes),
            "as it was"
        );
        // A state of its own over the whole budget is the same refusal.
        let refused = c
            .insert_named(ids(5, 3), state(5, 101, None), named("c"), 0.0, true)
            .expect_err("over the whole budget");
        assert!(
            matches!(refused, Refused::OverBudget { pinned: 60, .. }),
            "{refused:?}"
        );
        // An unpinned state leaves for a pinned one that then fits.
        c.insert(ids(5, 4), state(5, 30, None), 0.0, true);
        let placed = c
            .insert_named(ids(5, 5), state(5, 40, None), named("d"), 0.0, true)
            .expect("60 + 40 fit; the unpinned 30 leaves");
        assert!(placed.notes.iter().any(|n| matches!(
            n,
            CacheNote::Evict {
                why: "the budget",
                ..
            }
        )));
        assert_eq!(c.pinned_bytes(), 100);
        assert_eq!(c.bytes(), 100);
    }

    /// An unpinned state that fits only by a pinned one leaving is skipped,
    /// the note saying the pinned bytes are why, and the cache is as it was.
    #[test]
    fn an_unpinned_state_that_does_not_fit_beside_the_pins_is_skipped_by_name() {
        let mut c = PromptCache::new(100);
        c.insert_named(ids(5, 1), state(5, 80, None), named("a"), 0.0, true)
            .expect("fits");
        let changes = c.changes();
        let notes = c.insert(ids(5, 2), state(5, 30, None), 0.0, true);
        assert!(
            matches!(&notes[..], [CacheNote::Skip { why, .. }] if why.contains("80 bytes of pinned states")),
            "{notes:?}"
        );
        assert_eq!((entry_ids(&c), c.changes()), (vec![0], changes));
    }

    /// A name is unique and takes no id's spelling, and `overwrite` replaces
    /// the cache of that name by name, the old entry noted and its children
    /// listing their parent as gone: the new cache is another entry. Mutants:
    /// the uniqueness check removed, a parent kept alive by name alone.
    #[test]
    fn a_name_is_unique_and_overwriting_orphans_the_children() {
        let mut c = PromptCache::new(1000);
        let base = c
            .insert_named(ids(5, 1), state(5, 20, None), named("base"), 0.0, true)
            .expect("fits")
            .id
            .expect("an id");
        let child = Naming {
            parent: Some(Parent {
                name: "base".to_owned(),
                id: Some(base),
            }),
            ..named("child")
        };
        c.insert_named(ids(5, 2), state(5, 20, None), child, 0.0, true)
            .expect("fits");
        let listed = c.list();
        assert_eq!(listed[1].parent_alive, Some(true), "{listed:?}");
        assert_eq!(
            listed[0].parent_alive, None,
            "a root has no parent to be alive"
        );
        assert_eq!(c.id_of_name("child"), Some(1));
        let refused = c
            .insert_named(ids(5, 3), state(5, 20, None), named("base"), 0.0, true)
            .expect_err("the name is taken");
        assert_eq!(refused, Refused::Exists { id: base });
        assert_eq!(refused.code(), "cache_exists");
        assert_eq!(c.len(), 2, "refused, nothing changed");
        let again = Naming {
            overwrite: true,
            ..named("base")
        };
        let placed = c
            .insert_named(ids(5, 4), state(5, 20, None), again, 0.0, true)
            .expect("replaces");
        assert!(
            placed
                .notes
                .iter()
                .any(|n| matches!(n, CacheNote::Evict { why, .. } if why.contains("same name"))),
            "{:?}",
            placed.notes
        );
        assert_eq!(c.id_of_name("base"), placed.id);
        assert_ne!(placed.id, Some(base));
        let by = |c: &PromptCache, n: &str| {
            c.list()
                .into_iter()
                .find(|e| e.name.as_deref() == Some(n))
                .expect("listed")
        };
        assert_eq!(
            by(&c, "child").parent_alive,
            Some(false),
            "orphaned by the overwrite"
        );
        assert_eq!(
            by(&c, "child").parent.as_ref().map(|p| p.name.as_str()),
            Some("base")
        );
        // A cache loaded with its parent not in the cache lists it as gone.
        let loaded = Naming {
            parent: Some(Parent {
                name: "elsewhere".to_owned(),
                id: None,
            }),
            ..named("loaded")
        };
        c.insert_named(ids(5, 5), state(5, 20, None), loaded, 0.0, true)
            .expect("fits");
        assert_eq!(by(&c, "loaded").parent_alive, Some(false));
    }

    /// A named cache's name follows the one name rule ([`valid_cache_name`],
    /// each clause tested in `slotfile`): a name that is not one is refused
    /// before anything else, whatever else would have refused it, with the
    /// clause that failed; a name that is, any script included, is kept.
    /// Mutant: the rule not called on the way in.
    #[test]
    fn a_name_that_is_not_one_is_refused_by_name() {
        for (bad, why) in [
            ("", NameError::Length),
            ("x".repeat(129).as_str(), NameError::Length),
            ("p3", NameError::IdLike),
            ("s0", NameError::IdLike),
            (" base", NameError::Space),
            ("base ", NameError::Space),
            (".base", NameError::LeadingDot),
            ("a/b", NameError::Filename),
            ("a..b", NameError::Filename),
            ("a\nb", NameError::Filename),
            ("a\u{200B}b", NameError::Format),
        ] {
            assert_eq!(valid_cache_name(bad), Err(why), "{bad:?}");
            let mut c = PromptCache::new(10);
            let refused = c
                .insert_named(ids(5, 1), state(5, 20, None), named(bad), 0.0, true)
                .expect_err("not a name");
            assert_eq!(refused, Refused::BadName(why), "{bad:?}");
            assert_eq!(refused.code(), "cache_name_invalid");
            assert!(refused.to_string().contains(&why.to_string()), "{refused}");
        }
        for ok in [
            "base",
            "p",
            "px",
            "s1x",
            "base+ex 2",
            "한글",
            &"x".repeat(128),
        ] {
            let mut c = PromptCache::new(100);
            c.insert_named(ids(5, 1), state(5, 20, None), named(ok), 0.0, true)
                .unwrap_or_else(|r| panic!("{ok:?}: {r}"));
        }
    }

    /// What a clear selects: `Unpinned` leaves the pinned states and counts
    /// them, `Ids` takes a pinned state named, `Everything` takes all. The
    /// children of a dropped parent stay and are named as orphaned. Mutants:
    /// `Unpinned` taking pinned states, the spared count dropped, the
    /// orphans not listed.
    #[test]
    fn a_clear_spares_pinned_states_unless_they_are_selected() {
        let build = || {
            let mut c = PromptCache::new(1000);
            let base = c
                .insert_named(ids(5, 1), state(5, 20, None), named("base"), 0.0, true)
                .expect("fits")
                .id
                .expect("id");
            let child = Naming {
                parent: Some(Parent {
                    name: "base".to_owned(),
                    id: Some(base),
                }),
                ..named("child")
            };
            c.insert_named(ids(5, 2), state(5, 30, None), child, 0.0, true)
                .expect("fits");
            c.insert(ids(5, 3), state(5, 40, None), 0.0, true);
            c
        };
        let mut c = build();
        let d = c.drain(Which::Unpinned);
        assert_eq!(d.dropped.iter().map(|d| d.id).collect::<Vec<_>>(), [2]);
        assert_eq!((d.spared_pinned, d.orphaned.is_empty()), (2, true));
        assert_eq!(entry_ids(&c), [0, 1]);
        assert!(!d.dropped[0].pinned && d.dropped[0].name.is_none());

        let mut c = build();
        let d = c.drain(Which::Ids(&[0]));
        assert_eq!(d.dropped.len(), 1);
        assert_eq!(d.dropped[0].name.as_deref(), Some("base"));
        assert!(d.dropped[0].pinned);
        assert_eq!(d.spared_pinned, 0, "named, not spared");
        assert_eq!(d.orphaned, ["child"], "the child stays, its parent gone");
        assert_eq!(entry_ids(&c), [1, 2]);
        assert_eq!(c.list()[0].parent_alive, Some(false));

        let mut c = build();
        let d = c.drain(Which::Everything);
        assert_eq!(d.dropped.len(), 3);
        assert_eq!(d.spared_pinned, 0);
        assert!(d.orphaned.is_empty(), "nothing stays to be orphaned");
        assert_eq!(c.len(), 0);
    }
    /// A named state whose copy still runs is pinned and counted from the
    /// insert, stays when a clear selects it until its copy lands (the caller
    /// lands the copies of the states it names first), and then leaves by its
    /// name like any pinned state. Mutants: the pending entry unpinned, the
    /// pinned bytes not counted in flight.
    #[test]
    fn a_named_state_in_flight_is_pinned_and_counted_from_the_insert() {
        let mut c = PromptCache::new(100);
        let p = running(5, 70);
        let placed = c
            .insert_named_pending(ids(5, 1), p.clone(), named("a"), 0.0)
            .expect("fits");
        assert_eq!(placed.id, Some(0));
        assert_eq!((c.bytes(), c.pinned_bytes()), (70, 70));
        let refused = c
            .insert_named(ids(5, 2), state(5, 40, None), named("b"), 0.0, true)
            .expect_err("70 + 40 pass 100");
        assert!(
            matches!(refused, Refused::OverBudget { pinned: 70, .. }),
            "{refused:?}"
        );
        assert_eq!(c.in_flight_of(Which::Ids(&[0])).len(), 1);
        let d = c.drain(Which::Ids(&[0]));
        assert!(d.dropped.is_empty(), "the copy still runs: the state stays");
        assert!(c.settle(&p));
        let d = c.drain(Which::Ids(&[0]));
        assert_eq!(d.dropped.len(), 1);
        assert_eq!(d.dropped[0].name.as_deref(), Some("a"));
        assert_eq!(c.pinned_bytes(), 0);
    }

    /// A named cache that replaces another by its name needs that one's copy
    /// landed, and one whose room is held by copies still running waits for
    /// them: both are `cache_busy` by that name, nothing evicted, and both go
    /// through once the copies land. An unnamed state in the same spot is
    /// skipped, saying why. Mutants: `Refused::Busy` at the overwrite of an
    /// entry in flight; `Refused::Busy` at the room held by copies in flight
    /// (the cache would evict an entry whose copy runs, or insert past the
    /// budget).
    #[test]
    fn a_named_cache_is_busy_while_the_copies_it_waits_for_run() {
        // Overwrite of a named cache whose copy still runs.
        let mut c = PromptCache::new(1000);
        let p = running(5, 70);
        c.insert_named_pending(ids(5, 1), p.clone(), named("a"), 0.0)
            .expect("fits");
        let overwrite = Naming {
            overwrite: true,
            ..named("a")
        };
        let refused = c
            .insert_named(ids(5, 2), state(5, 40, None), overwrite.clone(), 0.0, true)
            .expect_err("the copy of `a` runs");
        assert_eq!(refused, Refused::Busy);
        assert_eq!(refused.code(), "cache_busy");
        assert_eq!(entry_ids(&c), [0], "nothing left, nothing came");
        assert!(c.settle(&p));
        let placed = c
            .insert_named(ids(5, 2), state(5, 40, None), overwrite, 0.0, true)
            .expect("the copy landed");
        assert_eq!(placed.id, Some(1));
        assert_eq!(entry_ids(&c), [1], "the replaced cache left");

        // Room held by an unnamed state whose copy runs.
        let mut c = PromptCache::new(100);
        let q = running(5, 60);
        c.insert_pending(ids(5, 1), q.clone(), 0.0);
        let refused = c
            .insert_named(ids(5, 2), state(5, 60, None), named("b"), 0.0, true)
            .expect_err("60 + 60 pass 100 while the first runs");
        assert_eq!(refused, Refused::Busy);
        assert_eq!(entry_ids(&c), [0], "the running copy was not evicted");
        // The same bytes unnamed are skipped, saying why.
        let placed = c
            .insert_pending(ids(5, 3), running(5, 60), 0.0)
            .into_iter()
            .find_map(|n| match n {
                CacheNote::Skip { why, .. } => Some(why),
                _ => None,
            })
            .expect("a skip");
        assert!(placed.contains("copies still run"), "{placed}");
        assert!(c.settle(&q));
        let placed = c
            .insert_named(ids(5, 2), state(5, 60, None), named("b"), 0.0, true)
            .expect("the copy landed: the unnamed state gives way");
        assert_eq!(placed.id, Some(1));
        assert_eq!(entry_ids(&c), [1]);
    }

    /// A state is admitted by what the pinned states leave of the budget:
    /// its bytes beside theirs, since a pinned state never leaves for it, and
    /// the pinned states filling the budget refuse a state of any size, which
    /// an engine that cannot size its snapshot is asked as well. Mutants:
    /// `admission` not counting the pinned bytes; `pinned_full` off by one
    /// (the budget exactly filled).
    #[test]
    fn a_state_is_admitted_beside_the_pinned_bytes() {
        let mut c = PromptCache::new(100);
        assert!(c.admission(5, 100).is_none(), "the whole budget fits");
        assert!(c.admission(5, 101).is_some());
        assert!(c.pinned_full(5).is_none());
        c.insert_named(ids(5, 1), state(5, 70, None), named("a"), 0.0, true)
            .expect("fits");
        assert!(c.admission(5, 30).is_none(), "70 + 30 fit");
        let Some(CacheNote::Skip { why, .. }) = c.admission(5, 31) else {
            panic!("70 + 31 pass the budget");
        };
        assert!(
            why.contains("70 bytes") && why.contains("pinned") && why.contains("by name"),
            "{why}"
        );
        assert!(c.pinned_full(5).is_none(), "30 bytes of room are left");
        // The place agrees with the admission: nothing kept, nothing evicted.
        let notes = c.insert(ids(5, 2), state(5, 31, None), 0.0, true);
        assert!(matches!(&notes[..], [CacheNote::Skip { .. }]), "{notes:?}");
        assert_eq!(entry_ids(&c), [0]);
        c.insert_named(ids(5, 3), state(5, 30, None), named("b"), 0.0, true)
            .expect("fills the budget exactly");
        let Some(CacheNote::Skip { why, .. }) = c.pinned_full(5) else {
            panic!("the pinned states fill the budget");
        };
        assert!(
            why.contains("100 bytes") && why.contains("by name"),
            "{why}"
        );
    }

    /// A taken state says whether it is a named cache's, and whose: the
    /// caller that cannot put it back must not drop a user's cache as it
    /// drops a state of its own.
    #[test]
    fn a_taken_state_names_the_cache_it_belongs_to() {
        let mut c = PromptCache::new(1000);
        let a = ids(10, 1);
        let b = ids(10, 500);
        c.insert_named(a.clone(), state(10, 40, None), named("keep"), 0.0, true)
            .expect("fits");
        c.insert(b.clone(), state(10, 40, None), 0.0, true);
        let pick = c.best(&head(&a, 10), 0).expect("a is a prefix");
        let taken = c.take(pick);
        assert_eq!(taken.pinned, Some((0, "keep".to_owned())));
        assert_eq!(c.pinned_holding(&taken.state), Some((0, "keep".to_owned())));
        let pick = c.best(&head(&b, 10), 0).expect("b is a prefix");
        let taken = c.take(pick);
        assert_eq!(taken.pinned, None);
        assert_eq!(c.pinned_holding(&taken.state), None);
    }

    /// The listing says whether a child's parent is still there, by the
    /// parent's id and not its name, for every entry in one pass: a parent
    /// replaced under its name (a new id) is gone for the child that named
    /// the old one.
    #[test]
    fn the_listing_says_which_parents_are_alive() {
        let mut c = PromptCache::new(10_000);
        c.insert_named(ids(5, 1), state(5, 10, None), named("base"), 0.0, true)
            .expect("fits");
        for (i, name) in ["c1", "c2", "c3"].into_iter().enumerate() {
            let child = Naming {
                name: name.to_owned(),
                parent: Some(Parent {
                    name: "base".to_owned(),
                    id: Some(0),
                }),
                overwrite: false,
            };
            c.insert_named(ids(5, 10 + i as u32), state(5, 10, None), child, 0.0, true)
                .expect("fits");
        }
        let alive = |c: &PromptCache| -> Vec<Option<bool>> {
            c.list().iter().map(|e| e.parent_alive).collect()
        };
        assert_eq!(
            alive(&c),
            [None, Some(true), Some(true), Some(true)],
            "a cache with no parent says nothing of one"
        );
        let overwrite = Naming {
            overwrite: true,
            ..named("base")
        };
        c.insert_named(ids(5, 99), state(5, 10, None), overwrite, 0.0, true)
            .expect("replaces base");
        let listed = c.list();
        assert_eq!(
            listed
                .iter()
                .map(|e| (e.name.as_deref().unwrap_or(""), e.parent_alive))
                .collect::<Vec<_>>(),
            [
                ("c1", Some(false)),
                ("c2", Some(false)),
                ("c3", Some(false)),
                ("base", None)
            ]
        );
    }

    /// "Claims + one trunk": a lone session's shortest state becomes an
    /// unclaimed trunk when no remaining state shares its prefix; a second
    /// session sharing that prefix drops completely on release; parallel
    /// sessions keep a shared state until the last claiming key releases; a
    /// keyless touch/take marks a state unclaimed for good; pinned states are
    /// never touched; and two distinct prefixes each keep one trunk.
    #[test]
    fn release_key_follows_claims_plus_one_trunk() {
        let mut c = PromptCache::new(10_000);
        // Shared prefix: 1..=10; session A turn 1 has 1..=10 + [101, 102].
        let prefix: Vec<u32> = (1..=10).collect();
        let make = |tail: &[u32]| {
            let mut v = prefix.clone();
            v.extend_from_slice(tail);
            Held::from(v)
        };
        let a1 = make(&[101, 102]);
        let a2 = make(&[101, 102, 103, 104]);
        let b1 = make(&[201, 202, 203]);
        let other_head = Held::from((500..512).collect::<Vec<u32>>());

        // Pinned named state and keyless state must never be dropped.
        c.insert_named(
            Held::from((900..910).collect::<Vec<u32>>()),
            state(10, 50, None),
            named("pinned"),
            0.0,
            true,
        )
        .expect("fits");
        c.insert_keyed(
            Held::from((800..810).collect::<Vec<u32>>()),
            state(10, 50, None),
            0.0,
            true,
            None,
        );

        // Session A inserts a1; turn 2 (a2) extends a1 under the same sole key
        // and subsumes a1 cleanly.
        c.insert_keyed(a1.clone(), state(a1.len(), 100, None), 0.0, true, Some("A"));
        c.insert_keyed(a2.clone(), state(a2.len(), 120, None), 0.0, true, Some("A"));
        assert_eq!(c.len(), 3, "pinned + keyless + A's subsumed a2");

        // Release A with no other state sharing prefix 1..=10: a2 is promoted
        // to an unclaimed trunk, so 0 states drop.
        assert!(c.release_key("A").is_empty());
        assert_eq!(c.len(), 3, "a2 stayed as unclaimed trunk");
        // Idempotent second release of A drops nothing.
        assert!(c.release_key("A").is_empty());
        assert_eq!(c.len(), 3);

        // Session B inserts b1 (shares 1..=10 with the unclaimed trunk) AND
        // extends a2 (does NOT subsume the unclaimed trunk!).
        let b_ext = make(&[101, 102, 103, 104, 299]);
        c.insert_keyed(
            b_ext.clone(),
            state(b_ext.len(), 140, None),
            0.0,
            true,
            Some("B"),
        );
        c.insert_keyed(b1.clone(), state(b1.len(), 110, None), 0.0, true, Some("B"));
        assert_eq!(
            c.len(),
            5,
            "unclaimed trunk was not subsumed by keyed B, both B states present"
        );
        // Releasing B drops BOTH of B's states because the unclaimed trunk
        // covers the shared prefix.
        let dropped = c.release_key("B");
        assert_eq!(dropped.len(), 2, "{dropped:?}");
        assert_eq!(dropped.iter().map(|d| d.bytes).sum::<u64>(), 250);
        assert_eq!(c.len(), 3, "pinned + keyless + trunk remain");

        // Distinct system+tools head (500..512) under parallel keys C and D:
        // C writes it, D restores from it (both claim it), D also writes a
        // longer state with the same head.
        let d_long = Held::from((500..516).collect::<Vec<u32>>());
        c.insert_keyed(
            other_head.clone(),
            state(other_head.len(), 80, None),
            0.0,
            true,
            Some("C"),
        );
        let pick = c.best(&d_long, 0).expect("C's entry matches D");
        let _ = c.take_for(pick, Some("D"));
        c.insert_keyed(
            d_long.clone(),
            state(d_long.len(), 90, None),
            0.0,
            true,
            Some("D"),
        );
        // C releases first: other_head is still claimed by D -> nothing drops.
        assert!(c.release_key("C").is_empty());
        // D releases next: both other_head (len 12) and d_long (len 16) lose
        // their last claim. No remaining state shares 500..512, so shortest
        // (other_head) becomes the 1 trunk for that head and d_long drops!
        let dropped = c.release_key("D");
        assert_eq!(dropped.len(), 1, "{dropped:?}");
        assert_eq!(dropped[0].tokens, 16);
        assert_eq!(dropped[0].bytes, 90);
        assert_eq!(c.len(), 4, "pinned + keyless + trunk1 + trunk2");

        // A keyless restore (`take_for(..., None)`) marks a keyed state
        // unclaimed for good, so releasing its original key drops nothing.
        let e1 = Held::from((600..612).collect::<Vec<u32>>());
        let e2 = Held::from((600..615).collect::<Vec<u32>>());
        c.insert_keyed(e1.clone(), state(e1.len(), 70, None), 0.0, true, Some("E"));
        c.insert_keyed(e2.clone(), state(e2.len(), 75, None), 0.0, true, Some("E"));
        // e2 subsumed e1 under E; now a keyless request takes e2.
        let pick = c
            .best(&Held::from((600..616).collect::<Vec<u32>>()), 0)
            .unwrap();
        let _ = c.take_for(pick, None);
        assert!(
            c.release_key("E").is_empty(),
            "keyless take made E's state unclaimed for good"
        );
        assert_eq!(c.len(), 5);
    }
}

/// The names of the prompt cache's entries compare by their lower-case forms.
#[cfg(test)]
#[path = "promptcache_name_tests.rs"]
mod name_tests;

/// What a fork keeps beside a named state, and the pick of a pinned state among equals.
#[cfg(test)]
#[path = "promptcache_fork_tests.rs"]
mod fork_tests;
