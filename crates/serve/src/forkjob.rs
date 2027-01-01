//! The engine thread's side of named caches: the fork that makes one, and the
//! check of a request that starts from one.
//!
//! A fork is one request with nothing generated on one reserved slot
//! ([`Slot::fork`]): the parent is restored through the same reuse a request
//! runs ([`Gen::open`]), the appended ids are fed through the same prompt
//! calls (the whole in one go, or, while another slot is busy and the
//! engine names a cut, in parts, in turn with the other prompts in parts and
//! with a decode round of the busy slots between any two:
//! [`Slot::fork_call`], the pieces [`crate::worker`] runs), the slot's state
//! is snapshotted and kept as
//! a pinned, named cache ([`Slot::keep_named`]) that carries what a request
//! by name needs ([`NamedMeta`]). Every refusal that can be known before the
//! engine moves is made before it does ([`Slot::fork`]'s first steps, the
//! context's bound among them, read from the slot's own prompt end), and
//! leaves the slot as it was; one met later (the parent would not come back,
//! the cache has no room for the state, the client left) leaves the slot
//! holding nothing, so no half state is left behind.
//!
//! Which engine errors stay fatal: every one the engine gives a call the fork
//! made. [`EngineError`] carries no kind, so the server cannot tell a device
//! fault from a call the engine declined, and a faulted device must not go on
//! serving. What a fork can foresee, the server refuses itself before the
//! engine is asked (the context, the parent, the name, the budget); an engine
//! error past that is the engine's, as in any request.
//!
//! A request that names its cache carries a [`CacheAsk`]: after reuse the
//! engine thread checks that the cache's rows came back ([`Slot::check_named`])
//! and ends the request by name before any prompt call when they did not, so a
//! named request is never a silent full prefill.

use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;

use super::{
    Gen, GenParams, Kept, NAMED_DROPPED, NAMED_KEPT, Prompt as Calls, Slot, interleaves, ms_since,
};
use crate::api::Client;
use crate::engine::{EngineError, Sampler, StateError};
use crate::media::{Held, MediaFeed};
use crate::promptcache::{NamedMeta, Naming, Parent, Refused};
use crate::slotfile::valid_cache_name;

/// The most bytes of JSON text one named cache's messages may hold: the cap a cache file's entry holds
/// ([`crate::cachefile::MESSAGES_MAX`], 4 MiB), the one cap for a fork and for a save, so a cache a fork made
/// can always be saved. A fork past it is refused at fork time by name. The container keeps its `messages`
/// inside a manifest that every listing reads whole ([`crate::cachefile::MANIFEST_MAX`]), which is what the
/// bound serves: raising it for forks alone would make caches that cannot be saved, and raising the
/// container's would make a listing read what no listing is sized for.
pub(crate) const MESSAGES_MAX_BYTES: usize = crate::cachefile::MESSAGES_MAX;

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
    /// Fields of the error object beside the message, as the numbers a client reads (`tokens`, `ctx_max`).
    pub extra: Vec<(&'static str, Value)>,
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
            extra: Vec::new(),
        }
    }

    /// The same refusal with one more field in its error object.
    fn with(mut self, key: &'static str, v: impl Into<Value>) -> Refusal {
        self.extra.push((key, v.into()));
        self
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
#[derive(Clone)]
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
    /// The fork's connection: a fork whose client has left stops between its prompt's calls
    /// ([`Slot::fork_call`]).
    pub client: Arc<Client>,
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

/// Where a fork is after a piece of its work: made, or going on as calls the engine thread runs a round each.
pub(crate) enum Forking {
    Done(Forked),
    /// Boxed: the run holds a generation and its plan, far larger than the answer of a made fork.
    More(Box<ForkRun>),
}

/// A fork whose prompt goes on as calls ([`Slot::fork_call`]): what the engine thread holds between them. The
/// slot stays reserved and holds the rows fed so far.
pub(crate) struct ForkRun {
    job: Arc<ForkJob>,
    parent_name: Option<String>,
    /// The positions of the parent: what the fork appends to.
    parent_tokens: usize,
    /// For a slot parent: what the engine keeps of its prompt's end ([`Slot::prompt_end`]), where the
    /// fork cuts the slot to and feeds the rest again from; `parent_tokens` for any other parent.
    kept: usize,
    restore_ms: f64,
    /// The engine time of the calls that fed an image, so far.
    encode_ms: f64,
    /// The prompt's engine time; read from the generation when its last call has run.
    prompt_ms: f64,
    /// The generation that runs the prompt and the calls left of it, while any are.
    calls: Option<(Gen, Calls)>,
}

impl ForkRun {
    /// The fork this run is of.
    pub(crate) fn job(&self) -> &Arc<ForkJob> {
        &self.job
    }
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
            // No `Retry-After`: the slot is emptied, and a slot parent is gone with it.
            e @ super::GenError::Full(_) => {
                ForkFail::Refused(Refusal::new(503, "cache_unavailable", e.to_string()))
            }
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

/// A fork that would not leave room in the context for the items that follow it: `tokens` positions, `parent_tokens`
/// of them its parent's, in a context of `ctx_max` (`cache_too_long`). The one owner of the bound and its words:
/// the HTTP thread asks it of what it knows (the whole prompt, or the tail a slot parent gets), the engine thread
/// of the whole, with the slot parent's own prompt end.
pub(crate) fn too_long(tokens: usize, ctx_max: usize, parent_tokens: usize) -> Refusal {
    Refusal::new(
        400,
        "cache_too_long",
        format!(
            "the fork holds {tokens} positions ({parent_tokens} of its parent and {} appended) and the \
             context holds {ctx_max}; it must leave room for the items that follow it",
            tokens - parent_tokens
        ),
    )
    .with("tokens", tokens)
    .with("ctx_max", ctx_max)
    .with("parent_tokens", parent_tokens)
    .with("appended_tokens", tokens - parent_tokens)
}

/// The parent a fork was checked against is not there any more: cleared or replaced while the fork `when` (waited
/// or ran).
fn parent_gone(name: &str, when: &str) -> Refusal {
    Refusal::new(
        404,
        "cache_not_found",
        format!(
            "the parent {name:?} was cleared or replaced while the fork {when}; nothing was made"
        ),
    )
}

/// The client of a fork left before it was made: nobody reads the answer, the slot is reset and nothing is kept.
fn cancelled() -> Refusal {
    Refusal::new(
        499,
        "cache_fork_cancelled",
        "the client left before the fork was made; its rows were dropped and nothing was kept"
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
    pub(crate) fn check_named(
        &self,
        ask: &CacheAsk,
        kept: &Kept,
        reuse: bool,
    ) -> Result<(), Refusal> {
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
            _ if !reuse => Err(Refusal::new(
                409,
                "cache_miss",
                format!(
                    "the request set cache_prompt to false, which turns the reuse of cached rows off, so it \
                     kept {} of the {} positions of the cache {name:?}: no request ran; a request that \
                     names a cache leaves cache_prompt unset",
                    kept.cache_n, ask.tokens
                ),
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
    /// states leave no room at all, the slot holds no prompt to fork from or the
    /// whole would pass the context, the client has left): the slot is as it was. A fork
    /// that fails after that leaves the slot holding nothing and the cache as it
    /// was. The prompt runs in one go or, when it is to interleave
    /// ([`Slot::pace`]), as the calls of a [`ForkRun`] that [`Slot::fork_call`]
    /// goes on with.
    pub(crate) fn fork(
        &mut self,
        job: &Arc<ForkJob>,
        sampler: Option<Sampler>,
    ) -> Result<Forking, ForkFail> {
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
                    return Err(parent_gone(name, "waited").into());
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
        let (parent_tokens, kept, held) = self.fork_prompt(job)?;
        if job.client.check().is_err() {
            return Err(cancelled().into());
        }
        let cur = self.cur;
        self.settle(cur)?;
        self.media_ms = 0.0;
        let mut run = ForkRun {
            job: Arc::clone(job),
            parent_name,
            parent_tokens,
            kept,
            restore_ms: 0.0,
            encode_ms: 0.0,
            prompt_ms: 0.0,
            calls: None,
        };
        if let Err(fail) = self.open_prompt(&mut run, held, sampler) {
            return Err(self.forgotten(fail));
        }
        if run.calls.is_some() {
            return Ok(Forking::More(Box::new(run)));
        }
        self.finish(run)
    }

    /// The next call of a fork that goes on as calls, on the selected slot: the client is asked
    /// first (a fork whose client has left ends here, its slot reset, nothing kept), then the call runs, and
    /// the fork is made when it was the last. The calls are the ones a request's prompt runs
    /// ([`Gen::prompt_call`]), so the fork advances in the units the busy slots' requests do.
    pub(crate) fn fork_call(&mut self, mut run: Box<ForkRun>) -> Result<Forking, ForkFail> {
        if run.job.client.check().is_err() {
            return Err(self.forgotten(cancelled().into()));
        }
        let (mut walk, mut plan) = run.calls.take().expect(
            "a fork goes on only while it holds calls: Slot::fork hands on a run with calls alone",
        );
        // What other slots' prompts added to the image clock since the last call is not this fork's.
        self.take_media_ms();
        let more = match walk.prompt_call(self, &mut plan, &mut |_| Ok(())) {
            Ok(more) => more,
            Err(e) => return Err(self.forgotten(e.into())),
        };
        run.encode_ms += self.take_media_ms();
        if more {
            run.calls = Some((walk, plan));
            return Ok(Forking::More(run));
        }
        run.prompt_ms = walk.timings().prompt_ms;
        self.finish(*run)
    }

    /// The fork made from the slot's state: the parent still what the fork was checked against (a load or a clear
    /// that ran while the calls did may have replaced it), the state snapshotted and kept as the named cache.
    fn finish(&mut self, run: ForkRun) -> Result<Forking, ForkFail> {
        let ForkRun {
            job,
            parent_name,
            parent_tokens,
            restore_ms,
            encode_ms,
            prompt_ms,
            ..
        } = run;
        if let ForkFrom::Named { name, id, tokens } = &job.from
            && self.cache.pinned_tokens(*id) != Some(*tokens)
        {
            return Err(self.forgotten(parent_gone(name, "ran").into()));
        }
        let encode_ms = encode_ms.min(prompt_ms);
        let t = Instant::now();
        let held = self.held.clone();
        match self.keep_fork(&job, parent_name, held, parent_tokens) {
            Ok((id, tokens, bytes)) => Ok(Forking::Done(Forked {
                id,
                tokens,
                appended: tokens - parent_tokens,
                bytes,
                restore_ms,
                encode_ms,
                prefill_ms: prompt_ms - encode_ms,
                snapshot_ms: ms_since(t),
            })),
            Err(fail) => Err(self.forgotten(fail)),
        }
    }

    /// The positions of the fork's parent, what the engine keeps of them (a slot parent's alone; the
    /// parent's positions for any other) and the whole prompt the slot is to hold, read before the engine
    /// moves: the refusals that leave the slot as it was. The whole is held to the context here, on
    /// the engine thread, where a slot parent's prompt end is known: the HTTP thread can only
    /// see the tail it appends.
    fn fork_prompt(&mut self, job: &ForkJob) -> Result<(usize, usize, Held), ForkFail> {
        let (parent_tokens, kept) = match &job.from {
            ForkFrom::Named { tokens, .. } => (*tokens, *tokens),
            ForkFrom::Nothing => (0, 0),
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
        let ctx_max = self.engine.ctx_max();
        if held.ids.len() >= ctx_max {
            return Err(too_long(held.ids.len(), ctx_max, parent_tokens).into());
        }
        Ok((parent_tokens, kept, held))
    }

    /// The prompt of a fork on the selected slot: the parent restored, the rest fed in one go, or planned as
    /// the calls of `run` when it is to interleave ([`interleaves`] with [`Slot::pace`], the rule a request's
    /// prompt follows). The engine moves from here.
    fn open_prompt(
        &mut self,
        run: &mut ForkRun,
        held: Held,
        sampler: Option<Sampler>,
    ) -> Result<(), ForkFail> {
        let job = Arc::clone(&run.job);
        let slot_parent = matches!(job.from, ForkFrom::Slot { .. });
        if slot_parent {
            // The sequence is the parent: cut to what the engine keeps of the
            // prompt's end ([`Slot::prompt_end`]), then the prompt's ids past
            // it and the tail (if any) are fed by the request's own steps.
            self.cut_to(run.kept)?;
            if held.ids.len() == run.kept {
                return Ok(());
            }
        }
        let mut walk = Gen::new(self, sampler, held.ids.len(), &job.p);
        let kept = walk.open(self, &held, &job.p)?;
        if slot_parent {
            self.refeed_holds_no_image(&held, run.kept, kept.cache_n)?;
        }
        if let ForkFrom::Named { name, id, tokens } = &job.from {
            let ask = CacheAsk {
                name: name.clone(),
                id: *id,
                tokens: *tokens,
                keep: true,
            };
            self.check_named(&ask, &kept, job.p.cache_prompt)?;
        }
        run.restore_ms = kept.cache_ms;
        match interleaves(self.pace, held.ids.len() + walk.lead_len(), kept.cache_n) {
            Some(pace) => {
                let (ids, feeds) = (held.ids.clone(), job.feeds.clone());
                let plan = walk.plan(self, ids, feeds, kept, pace, false)?;
                run.calls = Some((walk, plan));
            }
            None => {
                let t = Instant::now();
                walk.prompt_whole(self, &held.ids, &job.feeds, kept, &job.p, &mut |_| Ok(()))?;
                run.prompt_ms = ms_since(t);
                run.encode_ms = self.take_media_ms();
            }
        }
        Ok(())
    }

    /// The positions of the selected slot's last prompt: where a fork of the
    /// slot's sequence ends, and what the engine keeps of them
    /// ([`Engine::keepable`], asked for a fork's own reply: nothing is
    /// generated, so the reply the last request told is stale). The engine is
    /// cut back to what it keeps and the fork feeds the rest again from the
    /// slot's own ids. A dense seat keeps the end whole and feeds nothing; an
    /// engine with a recurrent store keeps a position only at a checkpoint,
    /// and the prompt call takes its last one a position before the prompt's
    /// end, whose id is then stepped ([`Engine::prefill_next`]; on CUDA the
    /// closing call's checkpoints are those of the call less that id), so
    /// such an engine keeps the end less one and the fork feeds that id
    /// again. Refused by name when the slot holds no prompt; when the engine
    /// keeps none of it (the whole prompt would be fed again on the engine
    /// thread in one call no client can cancel, which is what a request of
    /// the client's own does); or when the positions to feed again hold an
    /// image, whose feed a slot does not keep.
    fn prompt_end(&mut self) -> Result<(usize, usize), Refusal> {
        let end = self.prompts[self.cur];
        if end == 0 || self.held.len() < end {
            return Err(Refusal::new(
                409,
                "cache_slot_empty",
                format!(
                    "slot {} holds no prompt to fork from: it holds {} positions, and its last \
                     prompt that ran to its end was {end}",
                    self.cur,
                    self.held.len()
                ),
            ));
        }
        self.engine.will_reply(Some(0));
        let kept = self.engine.keepable(end);
        if kept == 0 {
            return Err(Refusal::new(
                409,
                "cache_slot_unavailable",
                format!(
                    "the engine cannot cut slot {} back to its prompt's end: it keeps {kept} of \
                     the {end} positions, and a fork would feed all of them again, as a request \
                     of its own does",
                    self.cur
                ),
            ));
        }
        if let Some(s) = self
            .held
            .media
            .iter()
            .find(|s| s.at < end && s.end() > kept)
        {
            return Err(Refusal::new(
                409,
                "cache_slot_unavailable",
                format!(
                    "the engine cannot cut slot {} back to its prompt's end: it keeps {kept} of \
                     the {end} positions, and the image at positions {}..{} past them is not fed \
                     again from a slot",
                    self.cur,
                    s.at,
                    s.end()
                ),
            ));
        }
        Ok((end, kept))
    }

    /// A slot fork whose reuse kept less than the fork cut the slot to (`kept`; the cache a reuse took the
    /// rows from failed to come back and the slot was reset, say) feeds the slot's own ids from `cache_n`
    /// again, and an image among them has no feed there: refused by name, the image's positions in the
    /// text, before a call is made.
    fn refeed_holds_no_image(
        &self,
        held: &Held,
        kept: usize,
        cache_n: usize,
    ) -> Result<(), Refusal> {
        if cache_n >= kept {
            return Ok(());
        }
        match held.media.iter().find(|s| s.end() > cache_n) {
            None => Ok(()),
            Some(s) => Err(Refusal::new(
                409,
                "cache_slot_unavailable",
                format!(
                    "the engine kept {cache_n} of the {kept} positions slot {} was cut back to, and \
                     the image at positions {}..{} past them is not fed again from a slot",
                    self.cur,
                    s.at,
                    s.end()
                ),
            )),
        }
    }

    /// The selected slot cut back to its first `n` positions; a cut to none is a reset, as the reuse
    /// makes it ([`Slot::reuse`]), which an engine without `cut` takes too.
    pub(super) fn cut_to(&mut self, n: usize) -> Result<(), EngineError> {
        if n < self.held.len() {
            if n == 0 {
                self.rows()?.reset()?;
            } else {
                self.rows_past(n)?.cut(n)?;
            }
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
        parent_tokens: usize,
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
        if state.n_tokens() != tokens {
            // No `Retry-After`: the slot is erased, and a slot parent is gone with it.
            return Err(Refusal::new(
                503,
                "cache_unavailable",
                format!(
                    "the engine's snapshot holds {} positions; the fork holds {tokens}: nothing was kept",
                    state.n_tokens()
                ),
            )
            .into());
        }
        let bytes = state.n_bytes();
        let parent = match (&parent_name, &job.from) {
            (Some(name), ForkFrom::Named { id, .. }) => Some(Parent {
                name: name.clone(),
                id: Some(*id),
            }),
            _ => None,
        };
        // What the answer says and what `GET /cache` lists: one number.
        let appended = tokens - parent_tokens;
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

#[cfg(test)]
#[path = "forkjob_tests.rs"]
mod tests;
