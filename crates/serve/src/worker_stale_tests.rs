//! The cache time to live's stale flag, through the worker's own steps. A slot whose sequence fell due
//! while it could not be reserved is left to the request that takes it, which drops the sequence before
//! its prompt ([`Idle::defer`], [`Worker::drop_stale`]): nothing is served from a sequence past the time
//! to live. The flag is the slot's release count at the deferral, so it outlives only what does not
//! release the slot: a request admitted to the slot and waiting its turn on an engine whose slots take
//! turns, and a request that took the slot and was cancelled before it ran.

use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{
    Acted, Action, Events, Idle, Msg, ParkTable, Pending, ReqName, Seen, Shared, Submit, Turns,
    Worker,
};
use crate::api::{Client, relock};
use crate::engine::{SamplingParams, Waits};
use crate::genloop::{GenParams, Slot};
use crate::media::Held;
use crate::reasoning::{ThinkEntry, ThinkTags};
use crate::sched::{Board, FifoPicker, Reserve, Use};
use crate::{MockEngine, Park, SwapEngine, sampling};

const TTL: Duration = Duration::from_secs(10);

/// A conversation, and the one that continues it.
const FIRST: &[u32] = &[97, 98, 99, 97, 98, 99];
const SECOND: &[u32] = &[97, 98, 99, 97, 98, 99, 97, 98, 98];
/// Another conversation, which takes the other slot.
const OTHER: &[u32] = &[122, 122, 122, 122, 122, 122];

pub(super) fn params(n_predict: i64) -> GenParams {
    GenParams {
        n_predict,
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

/// A request of `n_predict` tokens whose events `rx` reads: dropped, the client has left.
pub(super) fn submit(n_predict: i64) -> (Submit, mpsc::Receiver<(usize, Msg)>) {
    let (tx, rx) = mpsc::channel();
    let sub = Submit {
        p: params(n_predict),
        prompt: Value::Null,
        settings: Value::Null,
        media: Vec::new(),
        sampler: None,
        events: Events::new(tx, 0, None),
        client: Arc::new(Client::detached()),
        name: ReqName {
            id: 0,
            route: "/completion".to_owned(),
            choice: 0,
            choices: 1,
        },
        cache: None,
    };
    (sub, rx)
}

/// The engine thread's worker over two slots with a time to live of [`TTL`], and the clock the
/// passes read.
struct Rig {
    w: Worker,
    base: Instant,
}

impl Rig {
    fn worker(slot: Slot, turns: Option<Turns>) -> Worker {
        let sh = Arc::new(Shared::new(
            Board::new(2, 4, Box::new(FifoPicker)),
            mpsc::channel().0,
            sampling::reference_factory(),
        ));
        Worker {
            slot: slot.with_cache_ttl(Some(TTL)),
            sh,
            active: Vec::new(),
            prompting: Vec::new(),
            resuming: Vec::new(),
            mid_prompt: Vec::new(),
            yields: None,
            turns,
            ended: Vec::new(),
            waits_from: Waits::default(),
            idle: Some(Idle::new(TTL, 2)),
            seen: Seen::new(2),
            view_at: 0,
        }
    }

    /// Two slots on an engine of two slots.
    fn flat() -> Rig {
        let engine = MockEngine::new(256).with_slots(2).with_cache_ram(1 << 20);
        Rig {
            w: Rig::worker(Slot::with_slots(Box::new(engine), 2), None),
            base: Instant::now(),
        }
    }

    /// Two slots that take one engine in turns, an idle slot's state parked.
    fn turns() -> Rig {
        let park = Park::States { budget: 1 << 20 };
        let inner = MockEngine::new(256).with_cache_ram(1 << 20);
        let swap = SwapEngine::new(Box::new(inner), 2, park).expect("a swap engine");
        let turns = Turns {
            table: ParkTable::new(park, 2),
            on: 0,
            running: None,
            turn_from: 0,
            pending: Vec::new(),
            deferred: Vec::new(),
            stuck: false,
            clock: 0,
            batches: 0,
        };
        Rig {
            w: Rig::worker(Slot::with_slots(Box::new(swap), 2), Some(turns)),
            base: Instant::now(),
        }
    }

    fn at(&self, secs: u64) -> Instant {
        self.base + Duration::from_secs(secs)
    }

    /// One pass of the loop's reading of the slots at `at`, as `run` makes it (`defer` false) or
    /// `run_turns` makes it while a turn runs (`defer` true).
    fn pass(&mut self, at: Instant, defer: bool) {
        let mut b = relock(&self.w.sh.board);
        Worker::reserve_stale(
            &mut self.w.idle,
            |i| self.w.slot.held_of(i).len(),
            &self.w.sh,
            &mut b,
            || at,
            defer,
        );
    }

    /// `ids` queued; its events, which a client that leaves drops.
    fn queue(&mut self, ids: &[u32], n_predict: i64) -> mpsc::Receiver<(usize, Msg)> {
        let (sub, rx) = submit(n_predict);
        relock(&self.w.sh.board)
            .enqueue(Held::from(ids.to_vec()), sub)
            .unwrap_or_else(|_| panic!("the queue refused"));
        rx
    }

    /// What the board gives the waiting requests: each one's slot, prompt and request.
    fn admit(&mut self) -> Vec<(usize, Held, Submit)> {
        let on = self.w.turns.as_ref().map(|t| t.on);
        relock(&self.w.sh.board).admit(|i| self.w.slot.held_of(i), on)
    }

    /// The one request the board admits, started as `run` starts it.
    fn start_one(&mut self) -> bool {
        let mut got = self.admit();
        assert_eq!(got.len(), 1, "one request was admitted");
        let (slot, held, sub) = got.remove(0);
        self.w.start(slot, &held, sub).is_ok_and(|ran| ran)
    }

    /// The rounds of `run` until nothing is running.
    fn run_flat(&mut self) {
        while !self.w.active.is_empty() || !self.w.prompting.is_empty() {
            assert!(self.w.part().is_ok());
            assert!(self.w.step().is_ok());
            self.w.pump_ready();
            assert!(self.w.seal_ended().is_ok());
        }
    }

    /// A whole request of `ids` on a flat engine, its slot's sequence left behind.
    fn converse(&mut self, ids: &[u32]) {
        let _events = self.queue(ids, 1);
        assert!(self.start_one(), "the request ran");
        self.run_flat();
    }

    /// The admitted request `ids` waits its prompt's turn ([`Turns::pending`]).
    fn pend(&mut self, ids: &[u32], n_predict: i64) -> mpsc::Receiver<(usize, Msg)> {
        let rx = self.queue(ids, n_predict);
        let mut got = self.admit();
        assert_eq!(got.len(), 1, "one request was admitted");
        let (slot, held, sub) = got.remove(0);
        let t = self.w.t_mut();
        t.batches += 1;
        let batch = t.batches;
        t.pending.push(Pending {
            slot,
            held,
            sub,
            batch,
        });
        rx
    }

    /// The whole request `ids` on a turn-taking engine, its slot's sequence left behind.
    fn converse_turns(&mut self, ids: &[u32]) {
        let _events = self.pend(ids, 1);
        assert!(self.w.begin().is_ok());
        while !self.w.active.is_empty() {
            assert!(self.w.turn().is_ok());
        }
    }

    fn expired(&self) -> u64 {
        relock(&self.w.sh.stats).n_seq_expired_total
    }

    /// The prompt positions the last started request found already held.
    fn kept(&self) -> usize {
        self.w
            .active
            .last()
            .expect("a running request")
            .job
            .timings()
            .cache_n
    }
}

/// A request admitted to a slot whose sequence is due waits its turn behind another slot's, the board
/// showing the slot running; the loop reads the board in the meantime. The expired sequence is not what
/// the request is served from when its turn begins: it is dropped, once, and the request prefills.
/// Mutant: the reading that finds the slot busy clearing the flag, as the first fix did.
#[test]
fn a_pending_request_on_a_due_slot_is_not_served_the_expired_sequence() {
    let mut rig = Rig::turns();
    rig.converse_turns(FIRST);
    assert!(
        rig.w.slot.held_of(0).len() >= FIRST.len(),
        "slot 0 holds its conversation"
    );
    let first = rig.at(0);
    rig.pass(first, false);
    // Another slot's request runs, parking slot 0's state.
    let _other = rig.pend(OTHER, 400);
    assert!(rig.w.begin().is_ok());
    assert_eq!(relock(&rig.w.sh.board).slots()[1].state, Use::Running);
    // The time to live passes with a turn running: the due slot is left free, flagged.
    let due = rig.at(10);
    rig.pass(due, true);
    assert_eq!(
        relock(&rig.w.sh.board).slots()[0].state,
        Use::Free,
        "left free"
    );
    // A request for it is admitted and waits behind the running turn; the loop reads on.
    let _asked = rig.pend(SECOND, 1);
    assert_eq!(relock(&rig.w.sh.board).slots()[0].state, Use::Running);
    for secs in [11, 12] {
        let now = rig.at(secs);
        rig.pass(now, true);
    }
    assert_eq!(rig.expired(), 0, "nothing was dropped while it waited");
    // Its turn begins.
    assert!(rig.w.begin().is_ok());
    assert_eq!(
        rig.kept(),
        0,
        "the request was served from a sequence past its time to live"
    );
    assert_eq!(rig.expired(), 1, "the expiry is counted once");
    let said = rig
        .w
        .sh
        .notes()
        .iter()
        .filter(|n| n.contains("idled"))
        .count();
    assert_eq!(said, 1, "{:?}", rig.w.sh.notes());
}

/// A request that took the due slot and whose client left before it ran is released without running;
/// the sequence it never read is still dropped, once, and the next request that takes the slot is not
/// served from it. Mutant: the cancelled branch releasing without the drop, which restarts the slot's
/// clock and clears the flag with it.
#[test]
fn a_cancelled_request_on_a_due_slot_leaves_no_expired_sequence_to_the_next() {
    let mut rig = Rig::flat();
    rig.converse(FIRST);
    let first = rig.at(0);
    rig.pass(first, false);
    // A request waits when the sequence falls due: nothing is reserved ahead of it.
    let left = rig.queue(SECOND, 1);
    let due = rig.at(10);
    rig.pass(due, false);
    assert!(
        relock(&rig.w.sh.board).take_actions().is_empty(),
        "nothing reserved"
    );
    // Its client leaves before the engine thread starts it.
    drop(left);
    assert!(
        !rig.start_one(),
        "the request was cancelled before its prompt"
    );
    assert_eq!(
        relock(&rig.w.sh.board).slots()[0].state,
        Use::Free,
        "released"
    );
    let later = rig.at(11);
    rig.pass(later, false);
    // The next request continues the conversation.
    let _asked = rig.queue(SECOND, 1);
    assert!(rig.start_one());
    assert_eq!(
        rig.kept(),
        0,
        "the request was served from a sequence past its time to live"
    );
    assert_eq!(rig.expired(), 1, "the expiry is counted once");
}

/// The same on an engine whose slots take turns: a pending request whose client left is cancelled in
/// `begin`, before the engine moves; the sequence stays flagged for the next request that takes the slot.
/// Mutant: that release not carrying the flag to the slot's new release count.
#[test]
fn a_pending_request_that_left_keeps_the_flag_for_the_next() {
    let mut rig = Rig::turns();
    rig.converse_turns(FIRST);
    let first = rig.at(0);
    rig.pass(first, false);
    let _other = rig.pend(OTHER, 400);
    assert!(rig.w.begin().is_ok());
    let due = rig.at(10);
    rig.pass(due, true);
    let left = rig.pend(SECOND, 1);
    drop(left);
    assert!(rig.w.begin().is_ok(), "the cancelled request");
    assert_eq!(relock(&rig.w.sh.stats).n_cancelled_before_prompt_total, 1);
    assert_eq!(
        relock(&rig.w.sh.board).slots()[0].state,
        Use::Free,
        "released"
    );
    let later = rig.at(11);
    rig.pass(later, true);
    let _asked = rig.pend(SECOND, 1);
    assert!(rig.w.begin().is_ok());
    assert_eq!(
        rig.kept(),
        0,
        "the request was served from a sequence past its time to live"
    );
    assert_eq!(rig.expired(), 1, "the expiry is counted once");
}

/// What the first fix closed stays closed: a slot that ran an action between the deferral and the
/// request that takes it (a restore, an erase or a clear, each released through [`Worker::act`]) holds
/// what the action left, and the request keeps it: no drop, no expiry counted, nothing said.
#[test]
fn an_action_between_the_deferral_and_the_request_keeps_what_it_left() {
    for (what, erases) in [
        ("a restore, which leaves a sequence", false),
        ("an erase", true),
    ] {
        let mut rig = Rig::flat();
        rig.converse(FIRST);
        let first = rig.at(0);
        rig.pass(first, false);
        // The sequence falls due with a turn running elsewhere: flagged, the slot left free.
        let due = rig.at(10);
        rig.pass(due, true);
        // An action runs on the slot and releases it.
        let (tx, rx) = mpsc::channel();
        let action = Action::new(
            Box::new(move |slot: &mut Slot| Acted {
                failure: if erases { slot.erase().err() } else { None },
                reply: Box::new(move || {
                    let _ = tx.send(());
                }),
                more: None,
            }),
            erases,
        );
        assert!(
            relock(&rig.w.sh.board)
                .reserve(Reserve::One(0), action)
                .is_ok()
        );
        let (what_slot, action) = relock(&rig.w.sh.board).take_actions().remove(0);
        assert!(rig.w.act(what_slot, action, false).is_ok());
        rx.recv().expect("the answer was sent");
        let later = rig.at(11);
        rig.pass(later, true);
        let _asked = rig.queue(SECOND, 1);
        assert!(rig.start_one());
        assert_eq!(
            rig.kept() > 0,
            !erases,
            "{what}: the request lost what the action left"
        );
        assert_eq!(rig.expired(), 0, "{what}: an expiry was counted");
        assert!(
            rig.w.sh.notes().iter().all(|n| !n.contains("idled")),
            "{what}: an expiry was said: {:?}",
            rig.w.sh.notes()
        );
    }
}
