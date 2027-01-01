//! The fork on the engine thread, one `Slot` at a time: the refusals made before the engine moves, the
//! bound on the conversations the named caches keep together (checked with a claimed number of bytes, so no
//! test holds 256 MiB), a fork whose prompt runs as calls and is ended between two of them (its client
//! leaves, its parent is cleared), and the tail rule's question about a slot that started from a named
//! cache.

use std::any::Any;
use std::io;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use super::{ForkFail, ForkFrom, ForkJob, Forked, Forking, MESSAGES_TOTAL_BYTES, Refusal, Slot};
use crate::api::Client;
use crate::engine::{Engine, EngineError, SamplingParams, Saved, StateError, Tokenizer};
use crate::genloop::{Gen, GenError, GenParams, LoadRefused, Pace, Timings, generate};
use crate::media::{Held, ImageKey, MediaSpan};
use crate::mock::MockEngine;
use crate::promptcache::{Incoming, NamedMeta, Which};
use crate::reasoning::{ThinkEntry, ThinkTags};
use crate::sampling;

/// The quantum a fork's calls are cut on.
const Q: usize = 4;

fn params() -> GenParams {
    GenParams {
        n_predict: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        stop: Vec::new(),
        ignore_eos: false,
        stream: false,
        timings_per_token: false,
        return_progress: false,
        include_usage: false,
        cache_prompt: true,
        cache_key: None,
        reasoning_budget: None,
        reasoning_loop: false,
        think_entry: ThinkEntry::Closed,
        think: ThinkTags::THINK,
        think_split: None,
        logprobs: None,
        constraint: None,
        unheld: None,
        logit_bias: Vec::new(),
        script: None,
    }
}

/// A slot of two on a mock that names [`Q`], its slot 0 selected, and the prompt rows the engine ran.
fn rig() -> (Slot, Arc<AtomicUsize>) {
    let (engine, rows) = MockEngine::new(4096)
        .with_slots(2)
        .with_cache_ram(1 << 20)
        .with_prompt_quantum(Q)
        .with_rows();
    let mut slot = Slot::with_slots(Box::new(engine), 2);
    slot.select(0).expect("slot 0");
    (slot, rows)
}

/// `n` ids of the vocabulary's letters, `seed` the first.
fn ids(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 97 + (seed + i) % 20).collect()
}

fn job(name: &str, from: ForkFrom, held: Vec<u32>, client: &Arc<Client>) -> Arc<ForkJob> {
    Arc::new(ForkJob {
        name: name.to_owned(),
        overwrite: false,
        label: None,
        from,
        held: Held::from(held),
        feeds: Vec::new(),
        p: params(),
        messages: None,
        messages_bytes: 0,
        render: None,
        client: Arc::clone(client),
    })
}

fn detached() -> Arc<Client> {
    Arc::new(Client::detached())
}

/// A fork of slot 0's last prompt and `tail`.
fn from_slot(name: &str, tail: Vec<u32>, client: &Arc<Client>) -> Arc<ForkJob> {
    job(name, ForkFrom::Slot { slot: 0, tail }, Vec::new(), client)
}

/// An image of three positions at `at`.
fn image(at: usize) -> MediaSpan {
    MediaSpan {
        at,
        len: 3,
        key: ImageKey([1; 32]),
    }
}

/// The fork made at once, or the test's failure.
fn made(r: Result<Forking, ForkFail>) -> Forked {
    match r {
        Ok(Forking::Done(f)) => f,
        Ok(Forking::More(_)) => panic!("the fork went on as calls"),
        Err(ForkFail::Refused(r)) => panic!("refused: {r}"),
        Err(ForkFail::Engine(e)) => panic!("engine: {e}"),
    }
}

/// The fork's calls run to the end: made, or refused.
fn finished(mut r: Result<Forking, ForkFail>, slot: &mut Slot) -> Result<Forked, Refusal> {
    loop {
        match r {
            Ok(Forking::Done(f)) => return Ok(f),
            Ok(Forking::More(run)) => r = slot.fork_call(run),
            Err(ForkFail::Refused(r)) => return Err(r),
            Err(ForkFail::Engine(e)) => panic!("engine: {e}"),
        }
    }
}

/// The refusal the fork met, or the test's failure.
fn refusal(r: Result<Forking, ForkFail>) -> Refusal {
    match r {
        Err(ForkFail::Refused(r)) => r,
        Err(ForkFail::Engine(e)) => panic!("engine: {e}"),
        Ok(_) => panic!("the fork was made"),
    }
}

/// A parent that was replaced while the fork waited for its slot is refused before the engine moves, by the
/// words of the wait (`cache_not_found`, "waited"): nothing is fed, and the slot holds what it held. Mutant:
/// the check of the parent's entry and positions removed from [`Slot::fork`] (the later check says the cache
/// was gone, in other words, after the engine restored and cut).
#[test]
fn a_parent_replaced_while_the_fork_waited_is_refused_before_the_engine_moves() {
    let (mut slot, rows) = rig();
    let client = detached();
    let base = made(slot.fork(&job("base", ForkFrom::Nothing, ids(12, 0), &client), None));
    let mut again = job("base", ForkFrom::Nothing, ids(10, 5), &client);
    Arc::get_mut(&mut again).expect("one holder").overwrite = true;
    made(slot.fork(&again, None));
    assert!(
        slot.cache.pinned_tokens(base.id).is_none(),
        "the parent the fork was checked against is gone"
    );
    let (held, run) = (slot.held_of(0).len(), rows.load(SeqCst));
    let child = job(
        "child",
        ForkFrom::Named {
            name: "base".to_owned(),
            id: base.id,
            tokens: base.tokens,
        },
        ids(16, 0),
        &client,
    );
    let r = refusal(slot.fork(&child, None));
    assert_eq!(r.code, "cache_not_found", "{r}");
    assert!(r.message.contains("waited"), "{r}");
    assert_eq!(rows.load(SeqCst), run, "no row was fed");
    assert_eq!(slot.held_of(0).len(), held, "the slot was not touched");
    assert!(slot.cache.id_named("child").is_none());
}

/// The conversations the named caches keep are bounded together: a fork whose own bytes and the others'
/// pass [`MESSAGES_TOTAL_BYTES`] is a 413 `cache_messages_too_large` before the engine moves, and the name
/// it replaces is not counted among the others'. The bytes are the job's claim, so no test holds the
/// bound's 256 MiB. Mutant: the sum's check removed from [`Slot::fork`].
#[test]
fn the_total_of_the_conversations_a_fork_keeps_is_bounded() {
    let (mut slot, rows) = rig();
    let client = detached();
    let claim = |name: &str, bytes: usize, overwrite: bool, held: Vec<u32>| {
        let mut j = job(name, ForkFrom::Nothing, held, &client);
        let m = Arc::get_mut(&mut j).expect("one holder");
        m.messages_bytes = bytes;
        m.overwrite = overwrite;
        m.messages = Some(Arc::from(Vec::new()));
        j
    };
    // Alone, past the bound.
    let r = refusal(slot.fork(
        &claim("big", MESSAGES_TOTAL_BYTES + 1, false, ids(8, 0)),
        None,
    ));
    assert_eq!(r.status, 413, "{r}");
    assert_eq!(r.code, "cache_messages_too_large", "{r}");
    assert_eq!(rows.load(SeqCst), 0, "refused before a row ran");
    assert!(slot.cache.id_named("big").is_none());
    // At the bound, then one byte more beside it.
    made(slot.fork(&claim("full", MESSAGES_TOTAL_BYTES, false, ids(8, 1)), None));
    let r = refusal(slot.fork(&claim("one", 1, false, ids(8, 2)), None));
    assert_eq!(r.code, "cache_messages_too_large", "{r}");
    // Replacing the name that holds them is not beside it.
    made(slot.fork(&claim("full", MESSAGES_TOTAL_BYTES, true, ids(8, 3)), None));
}

fn incoming(name: &str, messages_bytes: usize) -> Incoming {
    Incoming {
        name: name.to_owned(),
        held: Held::from(ids(8, 0)),
        bytes: Vec::new(),
        digest: String::new(),
        parent: None,
        parent_digest: String::new(),
        meta: Some(NamedMeta {
            held: Held::default(),
            messages: Some(Arc::from(Vec::new())),
            messages_bytes,
            label: None,
            appended: 0,
            render: None,
        }),
    }
}

/// A file load whose conversations and the held caches' pass [`MESSAGES_TOTAL_BYTES`] is
/// [`LoadRefused::MessagesTooLarge`] before the engine is asked to read a byte (the entries carry no bytes
/// here: a load that went on would be the engine's refusal of them), and the cache is as it was. Mutant: the
/// sum's check removed from [`Slot::cache_load`].
#[test]
fn a_load_past_the_total_of_the_conversations_is_refused_before_the_engine_reads() {
    let (mut slot, _) = rig();
    match slot.cache_load(vec![incoming("big", MESSAGES_TOTAL_BYTES + 1)], false) {
        Err(LoadRefused::MessagesTooLarge { kept, loading }) => {
            assert_eq!((kept, loading), (0, MESSAGES_TOTAL_BYTES + 1));
        }
        Err(_) => panic!("refused, but not by the bound"),
        Ok(_) => panic!("the load was admitted"),
    }
    assert_eq!(slot.cache.len(), 0, "the cache is as it was");
}

/// A fork whose prompt runs as calls and whose client leaves between two of them is ended there: refused by
/// name (`cache_fork_cancelled`), the slot reset, no entry made, no pin kept, the cache's bytes as before.
/// Mutant: the client not asked between the calls (the fork is made for nobody).
#[test]
fn a_fork_whose_client_leaves_between_its_calls_leaves_nothing() {
    let (mut slot, rows) = rig();
    slot.pace = NonZeroUsize::new(Q).map(Pace::Grid);
    let client = detached();
    let before = (slot.cache.len(), slot.cache.pinned_bytes());
    let Ok(Forking::More(run)) = slot.fork(&job("f", ForkFrom::Nothing, ids(21, 0), &client), None)
    else {
        panic!("the fork was to go on as calls")
    };
    let Ok(Forking::More(run)) = slot.fork_call(run) else {
        panic!("a second call remains")
    };
    let fed = rows.load(SeqCst);
    assert!(fed > 0 && fed < 20, "some of the prompt ran: {fed}");
    client.cancel();
    let r = refusal(slot.fork_call(run));
    assert_eq!(r.code, "cache_fork_cancelled", "{r}");
    assert_eq!(rows.load(SeqCst), fed, "no call ran after the client left");
    assert_eq!(slot.held_of(0).len(), 0, "the slot was reset");
    assert!(slot.cache.id_named("f").is_none(), "no entry");
    assert_eq!(
        (slot.cache.len(), slot.cache.pinned_bytes()),
        before,
        "no pin, the bytes as before"
    );
}

/// A fork whose parent is cleared while its prompt runs as calls ends in a named refusal when its last call
/// has run (`cache_not_found`, "ran"): nothing is kept, the slot is reset. Mutant: the parent's entry not
/// checked again where the fork is made (a child is kept that names a parent which is gone).
#[test]
fn a_fork_whose_parent_is_cleared_while_it_runs_is_refused_and_leaves_nothing() {
    let (mut slot, _) = rig();
    let client = detached();
    let base = made(slot.fork(&job("base", ForkFrom::Nothing, ids(12, 0), &client), None));
    slot.pace = NonZeroUsize::new(Q).map(Pace::Grid);
    let child = job(
        "child",
        ForkFrom::Named {
            name: "base".to_owned(),
            id: base.id,
            tokens: base.tokens,
        },
        ids(33, 0),
        &client,
    );
    let Ok(Forking::More(run)) = slot.fork(&child, None) else {
        panic!("the fork was to go on as calls")
    };
    slot.clear_cache(Which::Ids(&[base.id])).expect("clear");
    let r = finished(Ok(Forking::More(run)), &mut slot).expect_err("the parent is gone");
    assert_eq!(r.code, "cache_not_found", "{r}");
    assert!(r.message.contains("ran"), "{r}");
    assert_eq!(slot.held_of(0).len(), 0, "the slot was reset");
    assert!(slot.cache.id_named("child").is_none(), "no entry");
    assert_eq!(slot.cache.len(), 0, "nothing is kept");
}

/// The tail rule's question about a slot that started from a named cache reads the cache for a state that
/// restores the rest, and a slot whose origin is no longer in the cache (cleared while the request ran) is
/// not asked about: its end is copied, since nothing covers it. Mutant: the guard on the cover removed from
/// [`Slot::tail_ask`] (the state is skipped and no copy of it exists anywhere).
#[test]
fn a_slot_from_a_named_cache_is_skipped_only_while_the_cache_covers_it() {
    let (mut slot, _) = rig();
    let client = detached();
    let base = made(slot.fork(&job("base", ForkFrom::Nothing, ids(12, 0), &client), None));
    slot.set_from_named(0, true);
    let asked = slot.tail_ask(0, None).expect("no engine error");
    assert!(asked.is_some(), "the origin covers the slot's state");
    slot.clear_cache(Which::Ids(&[base.id])).expect("clear");
    let asked = slot.tail_ask(0, None).expect("no engine error");
    assert!(asked.is_none(), "nothing covers it: it is copied");
}

/// The mock under the cut rule of an engine with a recurrent store: it keeps the position it stands
/// at, or a point a prompt call took at its end, and nothing between. The server's prompt call is
/// all of a prompt but its last id, which [`Engine::prefill_next`]'s default then steps, so the
/// prompt's own end is never a point (as on the Metal sessions and the CUDA closing call, whose
/// checkpoints are those of the call less its last id). A restored state keeps its end alone.
/// `fed` counts every id the engine runs: a prompt call's and a step's.
struct Pointed {
    inner: MockEngine,
    points: Vec<usize>,
    fed: Arc<AtomicUsize>,
    knobs: Knobs,
    /// The reply the engine was last told ([`Engine::will_reply`]).
    reply: Option<usize>,
}

/// What a [`Pointed`] does besides keeping its points.
#[derive(Clone, Default)]
struct Knobs {
    /// A state from the cache is refused when the engine is asked to take it back (a load that fails).
    refuse_resume: Arc<AtomicBool>,
    /// A point is kept only for a request that takes no pass: the reply told is `Some(0)` (the engine
    /// whose break-even weighs a kept prefix against the reply, as the Qwen3.8 seat's draft rule does).
    breakeven: bool,
    /// The engine has no `cut` (and keeps nothing below its position: the defaults).
    no_cut: bool,
    /// Positions more than the engine holds that its snapshots claim.
    skew: usize,
    /// Every position is kept, not the points alone.
    dense: bool,
    /// The ids of a part, on an engine asked for its parts ([`Engine::prompt_part`]).
    part: Option<usize>,
}

/// A state of [`Pointed`]: its end alone, as a restore leaves no point below it. `skew` positions more
/// than the engine held are what its count claims (an engine whose snapshot is not the sequence it
/// holds).
struct Whole(Arc<dyn Saved>, usize);

impl Saved for Whole {
    fn n_tokens(&self) -> usize {
        self.0.n_tokens() + self.1
    }
    fn n_bytes(&self) -> u64 {
        self.0.n_bytes()
    }
    fn keepable(&self, n: usize) -> usize {
        if n >= self.n_tokens() {
            self.n_tokens()
        } else {
            0
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Pointed {
    /// The position the engine stands at.
    fn at(&self) -> usize {
        self.inner.keepable(usize::MAX)
    }
}

impl Engine for Pointed {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        if ids.is_empty() {
            return Ok(());
        }
        self.fed.fetch_add(ids.len(), SeqCst);
        self.inner.prefill(ids)?;
        let at = self.at();
        self.points.push(at);
        Ok(())
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.fed.fetch_add(1, SeqCst);
        self.inner.next(last, out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.points.clear();
        self.inner.reset()
    }
    fn will_reply(&mut self, tokens: Option<usize>) {
        self.reply = tokens;
    }
    fn keepable(&self, n: usize) -> usize {
        let at = self.at();
        if n >= at {
            return at;
        }
        if self.knobs.dense {
            return n;
        }
        if self.knobs.no_cut || (self.knobs.breakeven && self.reply != Some(0)) {
            return 0;
        }
        self.points
            .iter()
            .copied()
            .filter(|&p| p <= n)
            .max()
            .unwrap_or(0)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        if self.knobs.no_cut {
            return Err(EngineError("pointed: cut is not supported".to_owned()));
        }
        let kept = self.keepable(n);
        if kept != n {
            return Err(EngineError(format!(
                "pointed: a cut to {n}, of which it keeps {kept}"
            )));
        }
        self.points.retain(|&p| p <= n);
        self.inner.cut(n)
    }
    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        _marks: &[usize],
    ) -> Result<usize, EngineError> {
        Ok((self.knobs.part).map_or(call.end, |ids| call.end.min(at + ids)))
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        self.inner.snapshot_size()
    }
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        Ok(Arc::new(Whole(self.inner.snapshot()?, self.knobs.skew)))
    }
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        if self.knobs.refuse_resume.load(SeqCst) {
            return Err(StateError::Format("pointed: a state refused".to_owned()));
        }
        let Some(whole) = state.as_any().downcast_ref::<Whole>() else {
            return Err(StateError::Format(
                "a state this engine did not take".to_owned(),
            ));
        };
        self.points.clear();
        self.inner.resume(&whole.0)
    }
}

/// One slot of a [`Pointed`] mock after a greedy request of `prompt` and an answer of 4 ids: the
/// slot holds the prompt and the answer's fed ids, its prompt's end at `prompt.len()`, a point a
/// position below it. Returns the slot and the count of ids the engine ran.
fn answered(prompt: &[u32]) -> (Slot, Arc<AtomicUsize>) {
    answered_with(prompt, Knobs::default())
}

/// [`answered`] on an engine that does what `knobs` say.
fn answered_with(prompt: &[u32], knobs: Knobs) -> (Slot, Arc<AtomicUsize>) {
    // The knobs that move what the engine keeps are the test's to read: the check below is the default's.
    let plain_cut = knobs.breakeven || knobs.no_cut;
    let fed = Arc::new(AtomicUsize::new(0));
    let engine = Pointed {
        inner: MockEngine::new(4096).with_cache_ram(1 << 20),
        points: Vec::new(),
        fed: Arc::clone(&fed),
        knobs,
        reply: None,
    };
    let mut slot = Slot::with_slots(Box::new(engine), 1);
    slot.select(0).expect("slot 0");
    let p = GenParams {
        n_predict: 4,
        ignore_eos: true,
        ..params()
    };
    generate(
        &mut slot,
        &sampling::reference_factory(),
        prompt,
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a request");
    assert!(
        slot.held_of(0).len() > prompt.len(),
        "the slot holds the answer past the prompt: {} of {}",
        slot.held_of(0).len(),
        prompt.len()
    );
    if !plain_cut {
        assert_eq!(
            slot.engine.keepable(prompt.len()),
            prompt.len() - 1,
            "the engine keeps the prompt's end less its last id"
        );
    }
    (slot, fed)
}

/// A fork from a slot on an engine that keeps the prompt's end less its last id (every engine with a
/// recurrent store, as the server's prompt call steps that id) is made: the slot is cut to what the
/// engine keeps and the prompt's last id is fed again from the slot's own ids, one id, then the tail.
/// The cache holds the prompt's positions and the tail's. Mutant: the refusal when the engine keeps
/// less than the prompt's end (before 2026-12-08: 409 `cache_slot_unavailable`, "it keeps 11 of the 12
/// positions", the Inkling 2 Mac server's 566 of 567 on every slot fork).
#[test]
fn a_fork_from_a_slot_feeds_again_what_the_engine_cannot_keep_of_its_prompt() {
    let prompt = ids(12, 0);
    let client = detached();
    let (mut slot, fed) = answered(&prompt);
    let before = fed.load(SeqCst);
    let f = made(slot.fork(
        &job(
            "p",
            ForkFrom::Slot {
                slot: 0,
                tail: Vec::new(),
            },
            Vec::new(),
            &client,
        ),
        None,
    ));
    assert_eq!((f.tokens, f.appended), (12, 0), "{f:?}");
    assert_eq!(
        fed.load(SeqCst) - before,
        1,
        "the prompt's last id, fed again"
    );
    assert_eq!(slot.held_of(0).ids, prompt, "the slot holds the prompt");

    let (mut slot, fed) = answered(&prompt);
    let before = fed.load(SeqCst);
    let tail = ids(3, 7);
    let f = made(slot.fork(
        &job(
            "p+",
            ForkFrom::Slot {
                slot: 0,
                tail: tail.clone(),
            },
            Vec::new(),
            &client,
        ),
        None,
    ));
    assert_eq!((f.tokens, f.appended), (15, 3), "{f:?}");
    assert_eq!(
        fed.load(SeqCst) - before,
        4,
        "the prompt's last id again, then the tail"
    );
    assert_eq!(slot.held_of(0).ids, [prompt, tail].concat());
}

/// A slot whose engine keeps nothing of its prompt (its state taken and given back whole, as a restore
/// leaves it: no point below the end) is refused by name before the engine moves, with what the engine
/// keeps: feeding the whole prompt again is a fresh request's work, run here on the engine thread in
/// one call no client can cancel. The refusal is the same with an image among the positions. Mutant: the
/// refusal removed (the fork feeds all 12 ids again, as the version of 2026-12-08 did).
#[test]
fn a_fork_from_a_slot_that_keeps_none_of_its_prompt_is_refused_by_name() {
    let prompt = ids(12, 0);
    let client = detached();
    for image in [false, true] {
        let (mut slot, fed) = answered(&prompt);
        let state = slot.engine.snapshot().expect("a state of the slot");
        slot.engine.resume(&state).expect("the state taken back");
        assert_eq!(
            slot.engine.keepable(prompt.len()),
            0,
            "no point below the end"
        );
        if image {
            slot.held.media.push(MediaSpan {
                at: 4,
                len: 3,
                key: ImageKey([1; 32]),
            });
        }
        let (held, before) = (slot.held_of(0).len(), fed.load(SeqCst));
        let r = refusal(slot.fork(&from_slot("p", Vec::new(), &client), None));
        assert_eq!((r.status, r.code), (409, "cache_slot_unavailable"), "{r}");
        assert!(
            r.message.contains("keeps 0 of the 12"),
            "image {image}: {r}"
        );
        assert_eq!(fed.load(SeqCst), before, "nothing was fed");
        assert_eq!(slot.held_of(0).len(), held, "the slot holds what it held");
        assert!(slot.cache.id_named("p").is_none(), "no entry");
    }
}

/// The positions a fork from a slot would feed again are the slot's own ids, and an image among them
/// has no feed there: such a fork is refused by name before the engine moves, with what the engine
/// keeps and where the image lies. Mutant: the image check removed (the fork feeds the image's
/// placeholder ids as text, which the mock takes and a real engine computes wrong rows from).
#[test]
fn a_fork_from_a_slot_that_would_feed_an_image_again_is_refused() {
    let prompt = ids(12, 0);
    let client = detached();
    let (mut slot, fed) = answered(&prompt);
    slot.held.media.push(MediaSpan {
        at: 9,
        len: 3,
        key: ImageKey([1; 32]),
    });
    let (held, before) = (slot.held_of(0).len(), fed.load(SeqCst));
    let r = refusal(slot.fork(
        &job(
            "p",
            ForkFrom::Slot {
                slot: 0,
                tail: Vec::new(),
            },
            Vec::new(),
            &client,
        ),
        None,
    ));
    assert_eq!((r.status, r.code), (409, "cache_slot_unavailable"), "{r}");
    assert!(
        r.message.contains("keeps 11 of the 12") && r.message.contains("9..12"),
        "{r}"
    );
    assert_eq!(fed.load(SeqCst), before, "nothing was fed");
    assert_eq!(slot.held_of(0).len(), held, "the slot holds what it held");
}

/// An engine that keeps a point only for a request that takes no pass (the reply told is `Some(0)`) is
/// asked about the fork's reply, not the last request's: the reply the slot's last request told (3 ids
/// past its first) is stale for a fork, which generates nothing. The fork is made
/// and feeds the one id past the engine's point. Mutant: the reply not told before the slot's prompt
/// end is read (the engine keeps 0 of the 12 positions, and the fork is refused though it would keep
/// 11).
#[test]
fn a_fork_asks_what_the_engine_keeps_for_its_own_reply_not_the_last_requests() {
    let prompt = ids(12, 0);
    let client = detached();
    let (mut slot, fed) = answered_with(
        &prompt,
        Knobs {
            breakeven: true,
            ..Knobs::default()
        },
    );
    // What the slot's last request told its engine: a reply of 3 more ids past the first.
    slot.engine.will_reply(Some(3));
    assert_eq!(
        slot.engine.keepable(prompt.len()),
        0,
        "the last request's reply is stale for the break-even"
    );
    let before = fed.load(SeqCst);
    let f = made(slot.fork(&from_slot("p", Vec::new(), &client), None));
    assert_eq!((f.tokens, f.appended), (12, 0), "{f:?}");
    assert_eq!(
        fed.load(SeqCst) - before,
        1,
        "the prompt's last id, fed again"
    );
}

/// A cut to position 0 is a reset, as the reuse makes it at 0 positions: an engine without `cut` is
/// reset, not asked. Mutant: `Engine::cut(0)` called (the engine's error).
#[test]
fn a_cut_to_nothing_is_a_reset() {
    let (mut slot, _) = answered_with(
        &ids(12, 0),
        Knobs {
            no_cut: true,
            ..Knobs::default()
        },
    );
    slot.cut_to(0).expect("a cut to 0 is a reset");
    assert_eq!(slot.held_of(0).len(), 0, "the slot holds nothing");
    assert_eq!(
        slot.engine.keepable(usize::MAX),
        0,
        "the engine stands at 0"
    );
}

/// A fork whose snapshot holds other positions than the fork says it holds is refused by name, as a
/// slot's save is: the cache would be labelled with ids its state is not. Nothing is kept and the slot
/// holds nothing. Mutant: the count not compared (the entry is made, 13 positions of state under 12
/// ids).
#[test]
fn a_snapshot_of_other_positions_than_the_fork_holds_is_refused() {
    let prompt = ids(12, 0);
    let client = detached();
    let (mut slot, _) = answered_with(
        &prompt,
        Knobs {
            skew: 1,
            ..Knobs::default()
        },
    );
    let r = refusal(slot.fork(&from_slot("p", Vec::new(), &client), None));
    assert_eq!((r.status, r.code), (503, "cache_unavailable"), "{r}");
    assert!(
        !r.retry_after,
        "the slot is erased: a retry has no parent: {r}"
    );
    assert!(
        r.message.contains("13 positions") && r.message.contains("12"),
        "{r}"
    );
    assert!(slot.cache.id_named("p").is_none(), "no entry");
    assert_eq!(slot.held_of(0).len(), 0, "the slot holds nothing");
}

/// The cache a reuse takes the slot's rows from may fail to come back (a load the engine refuses): the
/// reuse then resets the slot and keeps 0 positions, below the keep the fork was checked against. The
/// positions to feed are then the slot's own ids, an image's among them: refused by name with what the
/// reuse kept, what the fork cut to and where the image lies, the slot holding nothing. Mutant: the
/// check after the reuse removed (the fork feeds the image's 3 placeholder ids as text and keeps a
/// cache labelled with an image it never computed).
#[test]
fn a_reuse_that_falls_below_the_keep_never_feeds_an_image_as_text() {
    let prompt = ids(12, 0);
    let client = detached();
    let refuse = Arc::new(AtomicBool::new(false));
    let (mut slot, fed) = answered_with(
        &prompt,
        Knobs {
            refuse_resume: Arc::clone(&refuse),
            ..Knobs::default()
        },
    );
    // The image lies below what the engine keeps of the prompt (11 of 12).
    slot.held.media.push(image(4));
    assert_eq!(slot.engine.keepable(prompt.len()), prompt.len() - 1);
    // The slot's whole sequence (the prompt, its answer and the image) goes into the cache; a fork whose
    // tail is that answer and one id more shares all 15 of them, so the reuse prefers that state to the
    // 11 positions the slot keeps, and the engine then refuses to take it back.
    slot.save_held(None, false)
        .expect("the slot's state is kept");
    let tail = [slot.held_of(0).ids[prompt.len()..].to_vec(), ids(1, 7)].concat();
    refuse.store(true, SeqCst);
    let before = fed.load(SeqCst);
    let r = refusal(slot.fork(&from_slot("p", tail, &client), None));
    assert_eq!((r.status, r.code), (409, "cache_slot_unavailable"), "{r}");
    assert!(
        r.message.contains("kept 0") && r.message.contains("11") && r.message.contains("4..7"),
        "{r}"
    );
    assert_eq!(fed.load(SeqCst), before, "no id was fed");
    assert_eq!(slot.held_of(0).len(), 0, "the slot holds nothing");
    assert!(slot.cache.id_named("p").is_none(), "no entry");
}

/// An image wholly below what the engine keeps is no obstacle: the fork is made, feeds the one id past
/// the engine's point, and the slot still holds the image's span, so the cache it keeps is the
/// prompt's with the image. Mutants: a refusal on any image among the slot's positions; one on an
/// image that starts before the prompt's end.
#[test]
fn an_image_below_what_the_engine_keeps_is_kept_by_a_fork_from_a_slot() {
    let prompt = ids(12, 0);
    let client = detached();
    let (mut slot, fed) = answered(&prompt);
    slot.held.media.push(image(4));
    let before = fed.load(SeqCst);
    let f = made(slot.fork(&from_slot("p", Vec::new(), &client), None));
    assert_eq!((f.tokens, f.appended), (12, 0), "{f:?}");
    assert_eq!(fed.load(SeqCst) - before, 1, "the prompt's last id again");
    assert_eq!(slot.held_of(0).ids, prompt);
    assert_eq!(slot.held_of(0).media, [image(4)], "the span is kept");
}

/// A seat that keeps every position (a dense K/V cache) forks from its slot with nothing fed again, an
/// image at the prompt's end among them: nothing is cut back that has to be fed. Mutant: a refusal on
/// an image that ends at the prompt's end.
#[test]
fn a_dense_seat_forks_its_slot_with_an_image_and_feeds_nothing() {
    let prompt = ids(12, 0);
    let client = detached();
    let (engine, rows) = MockEngine::new(4096).with_cache_ram(1 << 20).with_rows();
    let mut slot = Slot::with_slots(Box::new(engine), 1);
    slot.select(0).expect("slot 0");
    let p = GenParams {
        n_predict: 4,
        ignore_eos: true,
        ..params()
    };
    generate(
        &mut slot,
        &sampling::reference_factory(),
        &prompt,
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )
    .expect("a request");
    assert_eq!(slot.engine.keepable(prompt.len()), prompt.len());
    slot.held.media.push(image(9));
    let before = rows.load(SeqCst);
    let f = made(slot.fork(&from_slot("p", Vec::new(), &client), None));
    assert_eq!((f.tokens, f.appended), (12, 0), "{f:?}");
    assert_eq!(rows.load(SeqCst), before, "nothing was fed");
    assert_eq!(slot.held_of(0).ids, prompt);
    assert_eq!(slot.held_of(0).media, [image(9)], "the span is kept");
}

/// A fork from a slot whose prompt goes on as calls (another slot is generating) and whose engine keeps
/// less than the prompt's end: the one id past the point and the tail run as the calls of the
/// quantum, the fork is made when the last has run, and the cache holds the prompt and the tail.
/// Mutant: the plan made from the prompt's end instead of what the reuse kept (the call's first id is
/// the wrong one, or the ids past the point are not fed).
#[test]
fn a_fork_from_a_slot_that_feeds_again_goes_on_as_calls() {
    let prompt = ids(12, 0);
    let tail = ids(20, 7);
    let client = detached();
    let (mut slot, fed) = answered(&prompt);
    slot.pace = NonZeroUsize::new(Q).map(Pace::Grid);
    let before = fed.load(SeqCst);
    let r = slot.fork(&from_slot("p", tail.clone(), &client), None);
    assert!(
        matches!(r, Ok(Forking::More(_))),
        "the fork went on as calls"
    );
    let f = finished(r, &mut slot).expect("the fork is made");
    assert_eq!((f.tokens, f.appended), (32, 20), "{f:?}");
    assert_eq!(
        fed.load(SeqCst) - before,
        21,
        "the prompt's last id again, then the tail"
    );
    assert_eq!(slot.held_of(0).ids, [prompt, tail].concat());
}

/// A greedy request of `prompt` and an answer of 4 ids on the selected slot: its timings.
fn asked(slot: &mut Slot, prompt: &[u32]) -> Timings {
    let p = GenParams {
        n_predict: 4,
        ignore_eos: true,
        ..params()
    };
    let mut timings = Timings::default();
    generate(
        slot,
        &sampling::reference_factory(),
        prompt,
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut timings,
    )
    .expect("a request");
    timings
}

/// A prompt of 40,000 ids whose client leaves after two parts of 16,384, on a slot that answered a prompt of
/// 5,000 others, leaves no prompt's length: the slot holds 32,768 ids of a prompt that never ran to its end.
/// So a fork from the slot is refused by name (409 `cache_slot_empty`), and a request that shares 10,000 of
/// those ids saves the slot's state before it cuts the slot, which the prompt sent again then reads. On the
/// quantum's grid and at an engine's own passes, on an engine that keeps every position fed. Mutant: the
/// length left as it was ([`Gen::prompt_call`] not zeroing it before a part): the fork is made of the
/// first 5,000 ids of the wrong prompt, and the 10,000 shared read as a conversation that goes on, unsaved.
#[test]
fn a_prompt_left_between_two_parts_leaves_no_length_of_the_one_before() {
    const PART: usize = 16_384;
    let part = NonZeroUsize::new(PART).expect("a part");
    let (first, long) = (ids(5_000, 0), ids(40_000, 7));
    for pace in [Pace::Grid(part), Pace::Passes(part)] {
        let left = || {
            let engine = Pointed {
                inner: MockEngine::new(65_536).with_cache_ram(1 << 20),
                points: Vec::new(),
                fed: Arc::default(),
                knobs: Knobs {
                    dense: true,
                    part: Some(PART),
                    ..Knobs::default()
                },
                reply: None,
            };
            let mut slot = Slot::with_slots(Box::new(engine), 1);
            slot.select(0).expect("slot 0");
            asked(&mut slot, &first);
            // The prompt as the engine thread runs it, its client gone before the third part.
            let (held, p) = (Held::from(long.clone()), params());
            let mut walk = Gen::new(&slot, None, long.len(), &p);
            let kept = walk.open(&mut slot, &held, &p).expect("the slot opened");
            let mut plan = walk
                .plan(&mut slot, long.clone(), Vec::new(), kept, pace, false)
                .expect("a plan");
            for _ in 0..2 {
                let more = walk.prompt_call(&mut slot, &mut plan, &mut |_| Ok(()));
                assert!(more.expect("a part"), "parts remain");
            }
            let gone = walk.prompt_call(&mut slot, &mut plan, &mut |_| {
                Err(io::ErrorKind::BrokenPipe.into())
            });
            assert!(matches!(gone, Err(GenError::Client(_))), "{gone:?}");
            if plan.in_parts() {
                slot.end_parts().expect("the slot's end");
            }
            assert_eq!(slot.held_of(0).ids, long[..2 * PART], "{pace:?}");
            slot
        };
        let mut slot = left();
        let r = refusal(slot.fork(&from_slot("f", Vec::new(), &detached()), None));
        assert_eq!((r.status, r.code), (409, "cache_slot_empty"), "{r}");

        let mut slot = left();
        let other = [&long[..10_000], &ids(50, 3)[..]].concat();
        assert_eq!(asked(&mut slot, &other).cache_n, 10_000, "{pace:?}");
        assert_eq!(asked(&mut slot, &long).cache_n, 2 * PART, "{pace:?}: saved");
    }
}
