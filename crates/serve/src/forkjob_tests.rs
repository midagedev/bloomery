//! The fork on the engine thread, one `Slot` at a time: the refusals made before the engine moves, the
//! bound on the conversations the named caches keep together (checked with a claimed number of bytes, so no
//! test holds 256 MiB), a fork whose prompt runs as calls and is ended between two of them (its client
//! leaves, its parent is cleared), and the tail rule's question about a slot that started from a named
//! cache.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use super::{ForkFail, ForkFrom, ForkJob, Forked, Forking, MESSAGES_TOTAL_BYTES, Refusal, Slot};
use crate::api::Client;
use crate::engine::SamplingParams;
use crate::genloop::{GenParams, LoadRefused};
use crate::media::Held;
use crate::mock::MockEngine;
use crate::promptcache::{Incoming, NamedMeta, Which};
use crate::reasoning::{ThinkEntry, ThinkTags};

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
        reasoning_budget: None,
        reasoning_loop: false,
        think_entry: ThinkEntry::Closed,
        think: ThinkTags::THINK,
        think_split: None,
        logprobs: None,
        constraint: None,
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
    slot.pace = NonZeroUsize::new(Q);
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
    slot.pace = NonZeroUsize::new(Q);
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
