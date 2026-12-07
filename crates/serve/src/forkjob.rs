//! The engine thread's side of named caches: the fork that makes one, and the
//! check of a request that starts from one.
//!
//! A fork is one request with nothing generated on one reserved slot
//! ([`Slot::fork`]): the parent is restored through the same reuse a request
//! runs ([`Gen::open`]), the appended ids are fed through the same prompt
//! calls ([`Gen::prompt_whole`]), the slot's state is snapshotted and kept as
//! a pinned, named cache ([`Slot::keep_named`]) that carries what a request
//! by name needs ([`NamedMeta`]). Every refusal that can be known before the
//! engine moves is made before it does ([`Slot::fork`]'s first steps); one
//! met later (the parent would not come back, the cache has no room for the
//! state) leaves the slot holding nothing, so no half state is left behind.
//!
//! A request that names its cache carries a [`CacheAsk`]: after reuse the
//! engine thread checks that the cache's rows came back ([`Slot::check_named`])
//! and ends the request by name before any prompt call when they did not, so a
//! named request is never a silent full prefill.

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;

use super::{Gen, GenParams, Kept, NAMED_DROPPED, NAMED_KEPT, Slot, ms_since};
use crate::engine::{EngineError, Sampler, StateError};
use crate::media::{Held, MediaFeed};
use crate::promptcache::{NamedMeta, Naming, Parent, Refused};
use crate::slotfile::valid_cache_name;

/// The most bytes of JSON text one named cache's messages may hold (about
/// four 8-megapixel photographs as data URLs).
pub(crate) const MESSAGES_MAX_BYTES: usize = 64 << 20;

/// The most bytes of JSON text every named cache's messages hold together, as
/// many as `response_store.rs` keeps of the responses it holds.
pub(crate) const MESSAGES_TOTAL_BYTES: usize = 256 << 20;

/// What a request that names its cache carries to the engine thread.
#[derive(Clone, Debug)]
pub(crate) struct CacheAsk {
    pub name: String,
    /// The entry the name was read as when the request was checked.
    pub id: u64,
    /// The positions the entry holds: what reuse must bring back.
    pub tokens: usize,
    /// The request asked to keep its own end (`cache.keep`).
    pub keep: bool,
}

/// A named refusal: the status and code a client reads it by, and the text.
#[derive(Clone, Debug)]
pub(crate) struct Refusal {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    /// The request may succeed later as it is: the answer carries `Retry-After`.
    pub retry_after: bool,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl Refusal {
    fn new(status: u16, code: &'static str, message: String) -> Refusal {
        Refusal {
            status,
            code,
            message,
            retry_after: false,
        }
    }

    /// A refusal that a later try may not meet.
    fn transient(status: u16, code: &'static str, message: String) -> Refusal {
        Refusal {
            retry_after: true,
            ..Refusal::new(status, code, message)
        }
    }

    /// A named cache's refusal ([`Refused`]) as the answer it is: the status
    /// each code reads by, the text the cache wrote.
    pub(crate) fn of(r: &Refused) -> Refusal {
        match r {
            Refused::BadName(_) => Refusal::new(400, r.code(), r.to_string()),
            Refused::Exists { .. } => Refusal::new(409, r.code(), r.to_string()),
            Refused::OverBudget { .. } => Refusal::new(413, r.code(), r.to_string()),
            Refused::Busy => Refusal::transient(503, r.code(), r.to_string()),
        }
    }
}

/// Where a fork's parent is.
#[derive(Clone, Debug)]
pub(crate) enum ForkFrom {
    /// No parent: the whole prompt is fed, whatever the cache holds of it.
    Nothing,
    /// A named cache, by the name, entry and positions the request was
    /// checked against.
    Named {
        name: String,
        id: u64,
        tokens: usize,
    },
    /// The sequence of `slot`, cut at its prompt's end; `tail` is fed after it.
    Slot { slot: usize, tail: Vec<u32> },
}

/// A fork, as the HTTP thread prepared it.
#[derive(Clone, Debug)]
pub(crate) struct ForkJob {
    pub name: String,
    pub overwrite: bool,
    pub label: Option<String>,
    pub from: ForkFrom,
    /// The whole prompt (the parent's ids and the appended ones) with its
    /// images' spans, and the feeds of those images; empty for a slot parent,
    /// whose own sequence is the prompt.
    pub held: Held,
    pub feeds: Vec<MediaFeed>,
    /// The generation's parameters: nothing is generated, the prompt is run.
    pub p: GenParams,
    /// The conversation that made the prompt, kept with the cache.
    pub messages: Option<Arc<[Value]>>,
    pub messages_bytes: usize,
    pub render: Option<Arc<serde_json::Map<String, Value>>>,
}

/// What a fork made.
#[derive(Clone, Debug)]
pub(crate) struct Forked {
    pub id: u64,
    pub tokens: usize,
    pub appended: usize,
    pub bytes: u64,
    pub restore_ms: f64,
    pub encode_ms: f64,
    pub prefill_ms: f64,
    pub snapshot_ms: f64,
}

/// Why a fork made nothing.
pub(crate) enum ForkFail {
    Refused(Refusal),
    /// The engine failed: fatal, as in any engine call.
    Engine(EngineError),
}

impl From<EngineError> for ForkFail {
    fn from(e: EngineError) -> ForkFail {
        ForkFail::Engine(e)
    }
}

impl From<Refusal> for ForkFail {
    fn from(r: Refusal) -> ForkFail {
        ForkFail::Refused(r)
    }
}

impl From<super::GenError> for ForkFail {
    fn from(e: super::GenError) -> ForkFail {
        match e {
            super::GenError::Engine(e) => ForkFail::Engine(e),
            super::GenError::Named(r) => ForkFail::Refused(r),
            other => ForkFail::Engine(EngineError(format!("the fork's prompt failed: {other}"))),
        }
    }
}

/// The refusal of a server whose engine keeps no prompt cache.
fn no_cache() -> Refusal {
    Refusal::new(
        501,
        "cache_unsupported",
        "this server holds no prompt cache: the seat runs no prompt_cache (docs/support.tsv: \
         prompt_cache missing), or --cache-ram is 0"
            .to_owned(),
    )
}

impl Slot {
    /// Notes of `slot`'s request that it started from a named cache and did not
    /// ask to keep its own end: its state is not copied at the request's end
    /// ([`super::cachetail::Ask::from_named`]), and the state it held before is judged
    /// by the last request's own flag, which this replaces.
    pub(crate) fn set_from_named(&mut self, slot: usize, on: bool) {
        self.from_named[slot] = on;
    }

    /// The time the prompt calls that fed an image spent in the engine since
    /// the last call of this, in ms.
    pub(crate) fn take_media_ms(&mut self) -> f64 {
        std::mem::take(&mut self.media_ms)
    }

    /// What a request that named `ask` found after its reuse (`kept`): `Ok`
    /// when the entry's rows came back, else why they did not, by name. A
    /// refusal of the engine to take the cache back ([`NAMED_KEPT`],
    /// [`NAMED_DROPPED`]) is told apart from a cache that is gone and from
    /// one the reuse could not bring whole.
    pub(crate) fn check_named(&self, ask: &CacheAsk, kept: &Kept) -> Result<(), Refusal> {
        if kept.cache_n >= ask.tokens {
            return Ok(());
        }
        let name = &ask.name;
        let why = self
            .refused_why
            .as_deref()
            .unwrap_or("the engine gave no reason");
        match kept.refused {
            Some(NAMED_DROPPED) => Err(Refusal::new(
                410,
                "cache_lost",
                format!(
                    "the cache {name:?} is lost for good, and no request ran: {why}; it is \
                     dropped, fork it again"
                ),
            )),
            Some(NAMED_KEPT) => Err(Refusal::transient(
                503,
                "cache_unavailable",
                format!(
                    "the cache {name:?} could not be taken back now, and no request ran: {why}; \
                     it is kept, try again"
                ),
            )),
            _ if self.cache.pinned_tokens(ask.id).is_none() => Err(Refusal::new(
                404,
                "cache_not_found",
                format!("the cache {name:?} was cleared or replaced since the request was read"),
            )),
            _ => Err(Refusal::new(
                409,
                "cache_miss",
                format!(
                    "the request kept {} of the {} positions of the cache {name:?}: no request ran",
                    kept.cache_n, ask.tokens
                ),
            )),
        }
    }

    /// The slot holding nothing again, a fork's failure as it ends: the rows
    /// the failed fork fed are dropped, so no half state is left in the slot.
    fn forgotten(&mut self, fail: ForkFail) -> ForkFail {
        match self.erase() {
            Ok(_) => fail,
            Err(e) => ForkFail::Engine(e),
        }
    }

    /// Makes the named cache `job` says on the selected slot, which is idle
    /// and reserved: see the module's text. The refusals known before the
    /// engine moves come first (the cache is off, the name is taken or not a
    /// name, the parent is gone or changed, the messages' bounds, the pinned
    /// states leave no room at all); a fork that fails after that leaves the
    /// slot holding nothing and the cache as it was.
    pub(crate) fn fork(
        &mut self,
        job: &ForkJob,
        sampler: Option<Sampler>,
    ) -> Result<Forked, ForkFail> {
        if !self.cache.enabled() {
            return Err(no_cache().into());
        }
        valid_cache_name(&job.name)
            .map_err(|e| Refusal::of(&Refused::BadName(e)))
            .map_err(ForkFail::Refused)?;
        if !job.overwrite
            && let Some(id) = self.cache.id_named(&job.name)
        {
            return Err(Refusal::of(&Refused::Exists { id }).into());
        }
        let parent_name = match &job.from {
            ForkFrom::Named { name, id, tokens } => {
                if self.cache.pinned_tokens(*id) != Some(*tokens) {
                    return Err(Refusal::new(
                        404,
                        "cache_not_found",
                        format!(
                            "the parent {name:?} was cleared or replaced while the fork waited; \
                             nothing was made"
                        ),
                    )
                    .into());
                }
                Some(name.clone())
            }
            _ => None,
        };
        let others = self
            .cache
            .messages_bytes(job.overwrite.then_some(job.name.as_str()));
        if others + job.messages_bytes > MESSAGES_TOTAL_BYTES {
            return Err(Refusal::new(
                413,
                "cache_messages_too_large",
                format!(
                    "the named caches keep {others} bytes of messages and this one's {} pass \
                     the {MESSAGES_TOTAL_BYTES} they may keep together; clear one by name",
                    job.messages_bytes
                ),
            )
            .into());
        }
        if self.cache.pinned_bytes() >= self.cache.budget() {
            return Err(Refusal::of(&Refused::OverBudget {
                pinned: self.cache.pinned_bytes(),
                bytes: 0,
                budget: self.cache.budget(),
            })
            .into());
        }
        let cur = self.cur;
        self.settle(cur)?;
        self.media_ms = 0.0;
        let (restore_ms, prompt_ms, held, parent_tokens) = match self.feed(job, sampler) {
            Ok(fed) => fed,
            Err(fail) => return Err(self.forgotten(fail)),
        };
        let encode_ms = self.take_media_ms().min(prompt_ms);
        let t = Instant::now();
        match self.keep_fork(job, parent_name, held) {
            Ok((id, tokens, bytes)) => Ok(Forked {
                id,
                tokens,
                appended: tokens - parent_tokens,
                bytes,
                restore_ms,
                encode_ms,
                prefill_ms: prompt_ms - encode_ms,
                snapshot_ms: ms_since(t),
            }),
            Err(fail) => Err(self.forgotten(fail)),
        }
    }

    /// The prompt of a fork on the selected slot: the parent restored, the rest
    /// fed. The cache work's ms, the prompt calls' ms, the positions the slot
    /// holds and the positions of the parent.
    fn feed(
        &mut self,
        job: &ForkJob,
        sampler: Option<Sampler>,
    ) -> Result<(f64, f64, Held, usize), ForkFail> {
        let parent_tokens = match &job.from {
            ForkFrom::Named { tokens, .. } => *tokens,
            ForkFrom::Nothing => 0,
            ForkFrom::Slot { .. } => self.prompt_end()?,
        };
        let held = match &job.from {
            ForkFrom::Slot { tail, .. } => {
                let mut held = self.held.clone();
                held.truncate(parent_tokens);
                held.ids.extend_from_slice(tail);
                held
            }
            _ => job.held.clone(),
        };
        if held.ids.is_empty() {
            return Err(Refusal::new(
                400,
                "invalid_request_error",
                "the fork holds nothing: give a parent, or something to append".to_owned(),
            )
            .into());
        }
        if matches!(job.from, ForkFrom::Slot { .. }) {
            // The sequence is the parent: cut to the prompt's end, then the
            // tail (if any) is fed by the request's own steps.
            self.cut_to(parent_tokens)?;
            if held.ids.len() == parent_tokens {
                return Ok((0.0, 0.0, self.held.clone(), parent_tokens));
            }
        }
        let mut run = Gen::new(self, sampler, held.ids.len(), &job.p);
        let kept = run.open(self, &held, &job.p)?;
        if let ForkFrom::Named { name, id, tokens } = &job.from {
            let ask = CacheAsk {
                name: name.clone(),
                id: *id,
                tokens: *tokens,
                keep: true,
            };
            self.check_named(&ask, &kept)?;
        }
        let t = Instant::now();
        run.prompt_whole(self, &held.ids, &job.feeds, kept, &job.p, &mut |_| Ok(()))?;
        let ms = ms_since(t);
        Ok((kept.cache_ms, ms, self.held.clone(), parent_tokens))
    }

    /// The positions of the selected slot's last prompt: where a fork of the
    /// slot's sequence cuts, refused by name when the slot holds none or the
    /// engine cannot cut back to it.
    fn prompt_end(&self) -> Result<usize, Refusal> {
        let end = self.prompts[self.cur];
        if end == 0 || self.held.len() < end {
            return Err(Refusal::new(
                409,
                "cache_slot_empty",
                format!(
                    "slot {} holds no prompt to fork from: it holds {} positions and its last \
                     prompt was {end}",
                    self.cur,
                    self.held.len()
                ),
            ));
        }
        let kept = self.engine.keepable(end);
        if kept < end {
            return Err(Refusal::new(
                409,
                "cache_slot_unavailable",
                format!(
                    "the engine cannot cut slot {} back to its prompt's end: it keeps {kept} of \
                     the {end} positions",
                    self.cur
                ),
            ));
        }
        Ok(end)
    }

    /// The selected slot cut back to its first `n` positions.
    fn cut_to(&mut self, n: usize) -> Result<(), EngineError> {
        if n < self.held.len() {
            self.rows()?.cut(n)?;
            self.held.truncate(n);
        }
        Ok(())
    }

    /// The selected slot's state, snapshotted and kept as the named cache of
    /// `job`, with what a request by name needs of it; its id, positions and
    /// bytes.
    fn keep_fork(
        &mut self,
        job: &ForkJob,
        parent_name: Option<String>,
        held: Held,
    ) -> Result<(u64, usize, u64), ForkFail> {
        let tokens = held.len();
        match self.engine.snapshot_size() {
            Ok(Some(bytes)) => {
                let pinned = self.cache.pinned_bytes();
                let replaced = if job.overwrite {
                    self.cache.bytes_named(&job.name)
                } else {
                    0
                };
                if pinned - replaced + bytes > self.cache.budget() {
                    return Err(Refusal::of(&Refused::OverBudget {
                        pinned: pinned - replaced,
                        bytes,
                        budget: self.cache.budget(),
                    })
                    .into());
                }
            }
            Ok(None) => {}
            Err(StateError::Engine(e)) => return Err(e.into()),
            Err(e) => {
                return Err(Refusal::transient(
                    503,
                    "cache_unavailable",
                    format!("the engine could not size its snapshot: {e}"),
                )
                .into());
            }
        }
        let t = Instant::now();
        let state = match self.engine.snapshot() {
            Ok(s) => s,
            Err(StateError::Engine(e)) => return Err(e.into()),
            Err(e) => {
                return Err(Refusal::transient(
                    503,
                    "cache_unavailable",
                    format!("the engine took no snapshot: {e}"),
                )
                .into());
            }
        };
        let bytes = state.n_bytes();
        let parent = match (&parent_name, &job.from) {
            (Some(name), ForkFrom::Named { id, .. }) => Some(Parent {
                name: name.clone(),
                id: Some(*id),
            }),
            _ => None,
        };
        let appended = tokens
            - match &job.from {
                ForkFrom::Named { tokens, .. } => *tokens,
                _ => 0,
            };
        let meta = NamedMeta {
            held: held.clone(),
            messages: job.messages.clone(),
            messages_bytes: job.messages_bytes,
            label: job.label.clone(),
            appended,
            render: job.render.clone(),
        };
        let naming = Naming {
            name: job.name.clone(),
            parent,
            overwrite: job.overwrite,
        };
        let id = self
            .keep_named(held, state, naming, ms_since(t), true)
            .map_err(|r| ForkFail::Refused(Refusal::of(&r)))?;
        self.cache.annotate(id, meta);
        Ok((id, tokens, bytes))
    }
}
