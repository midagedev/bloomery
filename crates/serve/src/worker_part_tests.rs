//! The prompts that run in parts, through the worker's own steps: a stop between two parts of a prompt's
//! call keeps what its slot held before the call, and the parts of a request's prompt and of an action's
//! take turns, one a round ([`Worker::part`]).

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, Mutex, mpsc};

use super::stale_tests::{params, submit};
use super::{Acted, Action, Msg, Resume, Seen, Shared, Worker};
use crate::api::{Stop, relock};
use crate::engine::{EngineError, Tokenizer, Waits};
use crate::genloop::{Gen, Pace, Prompt, Slot};
use crate::media::Held;
use crate::sched::{Board, FifoPicker, Reserve, Use};
use crate::{Engine, MockEngine, sampling};

/// The ids of a part.
const Q: usize = 4;
/// A prompt whose answer, the mock's echo of it, never ends.
const STREAM: &[u32] = &[120, 121, 122, 120, 121, 122, 120, 121];
/// Room for every state of these tests.
const ROOM: u64 = 1 << 20;

/// A worker of `slots` slots over `engine`, as [`super::serve`] makes one for an engine of that many.
fn worker(engine: MockEngine, slots: usize) -> Worker {
    worker_over(
        Box::new(engine.with_slots(slots).with_cache_ram(ROOM)),
        slots,
    )
}

/// A worker of `slots` slots over `engine`, which serves that many.
pub(super) fn worker_over(engine: Box<dyn Engine>, slots: usize) -> Worker {
    let mut slot = Slot::with_slots(engine, slots);
    let yields = slot.engine_pace();
    let sh = Arc::new(Shared::new(
        Board::new(slots, 4, Box::new(FifoPicker)),
        mpsc::channel().0,
        sampling::reference_factory(),
    ));
    slot.idle = Some(super::idle_of(&sh));
    Worker {
        slot,
        sh,
        active: Vec::new(),
        prompting: Vec::new(),
        resuming: Vec::new(),
        mid_prompt: Vec::new(),
        yields,
        turns: None,
        ended: Vec::new(),
        waits_from: Waits::default(),
        idle: None,
        seen: Seen::new(slots),
        view_at: 0,
    }
}

/// `n` ids of the vocabulary's letters, `seed` the first.
fn ids(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 97 + (seed + i) % 20).collect()
}

/// A request of `ids` started as the loop starts it: its slot, and its events, which a client that stays holds.
fn start(w: &mut Worker, ids: &[u32], n_predict: i64) -> (usize, mpsc::Receiver<(usize, Msg)>) {
    let (sub, rx) = submit(n_predict);
    relock(&w.sh.board)
        .enqueue(Held::from(ids.to_vec()), sub)
        .unwrap_or_else(|_| panic!("the queue refused"));
    let mut got = relock(&w.sh.board).admit(|i| w.slot.held_of(i), None);
    assert_eq!(got.len(), 1, "one request was admitted");
    let (slot, held, sub) = got.remove(0);
    assert!(w.start(slot, &held, sub).is_ok_and(|ran| ran), "it runs");
    (slot, rx)
}

/// A round of the loop, no work arriving.
pub(super) fn round(w: &mut Worker) {
    assert!(w.part().is_ok());
    assert!(w.step().is_ok());
    w.pump_ready();
    assert!(w.seal_ended().is_ok());
}

/// The parts of a planned prompt as an action's pieces, which is how a fork's run.
fn pieces(mut walk: Gen, mut plan: Prompt) -> Resume {
    Box::new(move |slot: &mut Slot| {
        let more = walk
            .prompt_call(slot, &mut plan, &mut |_| Ok(()))
            .expect("a part");
        Acted {
            failure: None,
            reply: Box::new(|| ()),
            more: more.then(|| pieces(walk, plan)),
        }
    })
}

/// An action on the free slot `i` that feeds `ids` in parts, taken as the loop takes it.
fn act(w: &mut Worker, i: usize, ids: Vec<u32>) {
    let action = Action::new(
        Box::new(move |slot: &mut Slot| {
            let (p, held) = (params(0), Held::from(ids));
            let mut walk = Gen::new(slot, None, held.len(), &p);
            let kept = walk.open(slot, &held, &p).expect("the slot opened");
            let pace = slot.pace.expect("another slot is busy");
            let plan = walk
                .plan(slot, held.ids, Vec::new(), kept, pace, false)
                .expect("a plan");
            Acted {
                failure: None,
                reply: Box::new(|| ()),
                more: Some(pieces(walk, plan)),
            }
        }),
        false,
    );
    relock(&w.sh.board)
        .reserve(Reserve::One(i), action)
        .expect("the slot is free");
    let (what, action) = relock(&w.sh.board).take_actions().remove(0);
    assert!(w.act(what, action, false).is_ok(), "the action began");
}

/// On an engine whose slot holds nothing of a call between two of its parts (the mock's
/// [`MockEngine::with_prompt_passes`], as V4.1), an orderly stop there keeps the nine ids the slot held before
/// the call, for a request's prompt and for an action's, and the stream's slot beside it whole. Mutant: the
/// halt not noting the slot ([`Worker::halt`]) or the keep not ending its parts ([`Slot::keep_snapshot`]):
/// the engine refuses the snapshot, and the slot is left out of the file.
#[test]
fn a_stop_between_two_parts_keeps_what_the_slot_held_before_the_call() {
    let (head, long) = (ids(9, 0), ids(35, 0));
    for action in [false, true] {
        let mut w = worker(MockEngine::new(4096).with_prompt_passes(Q), 2);
        let (stream, _streams) = start(&mut w, STREAM, 400);
        let (slot, _done) = start(&mut w, &head, 1);
        while relock(&w.sh.board).slots()[slot].state != Use::Free {
            round(&mut w);
        }
        assert_eq!(w.slot.held_of(slot).ids, head, "the slot before the call");
        let _reads = if action {
            act(&mut w, slot, long.clone());
            None
        } else {
            let (on, rx) = start(&mut w, &long, 1);
            assert_eq!(on, slot, "the one free slot");
            Some(rx)
        };
        round(&mut w);
        round(&mut w);
        assert_eq!(w.slot.held_of(slot).len(), 9 + 2 * Q, "between two parts");

        assert!(w.sh.begin_stop(&Stop::Sigterm), "the first stop");
        w.halt();
        assert!(w.prompting.is_empty() && w.resuming.is_empty(), "halted");
        let g = w.keep_gather(ROOM);
        assert_eq!(g.failed, None, "action {action}");
        assert_eq!(g.left_out, Vec::<String>::new(), "action {action}");
        let kept = |i: usize| {
            let of = g.slots.iter().find(|(slot, _)| *slot == i);
            of.map(|(_, state)| state.held.ids.clone())
        };
        assert_eq!(kept(slot), Some(head.clone()), "action {action}");
        assert_eq!(
            kept(stream),
            Some(w.slot.held_of(stream).ids.clone()),
            "the stream's slot"
        );
    }
}

/// A prompt call as its engine took it: the slot, the call's positions and where the prompt was told to end.
type Call = (usize, Range<usize>, Option<usize>);

/// An engine that logs its prompt calls, each taking the end told before it ([`Engine::prompt_ends`]).
struct Ends {
    inner: MockEngine,
    at: Vec<usize>,
    cur: usize,
    told: Option<usize>,
    log: Arc<Mutex<Vec<Call>>>,
}

impl Ends {
    fn new(inner: MockEngine, slots: usize) -> (Ends, Arc<Mutex<Vec<Call>>>) {
        let log = Arc::default();
        let ends = Ends {
            inner: inner.with_slots(slots),
            at: vec![0; slots],
            cur: 0,
            told: None,
            log: Arc::clone(&log),
        };
        (ends, log)
    }
}

impl Engine for Ends {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        let from = self.at[self.cur];
        let to = from + ids.len();
        relock(&self.log).push((self.cur, from..to, self.told.take()));
        self.at[self.cur] = to;
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.at[self.cur] += 1;
        self.inner.next(last, out)
    }
    fn prompt_ends(&mut self, end: usize) -> Result<(), EngineError> {
        self.told = Some(end);
        Ok(())
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.at[self.cur] = 0;
        self.inner.reset()
    }
    fn keepable(&self, n: usize) -> usize {
        self.inner.keepable(n)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.at[self.cur] = n;
        self.inner.cut(n)
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn slots(&self) -> usize {
        self.inner.slots()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.cur = slot;
        self.inner.select_slot(slot)
    }
    fn prompt_quantum(&self) -> Option<NonZeroUsize> {
        self.inner.prompt_quantum()
    }
    fn prompt_passes(&self) -> Option<NonZeroUsize> {
        self.inner.prompt_passes()
    }
    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        marks: &[usize],
    ) -> Result<usize, EngineError> {
        self.inner.prompt_part(call, at, marks)
    }
}

/// Every call of a prompt is told where the whole prompt ends, its last id's step counted: the one call of a prompt
/// that runs in one go, each part of one that runs beside a stream, on a grid and as passes, and the calls of a later
/// turn, which ends further on than the ids it feeds. Mutants: the part's own end told ([`Slot::prefill_range`]); the
/// closing call told nothing ([`Slot::close_call`]), which then ends its prompt one id short.
#[test]
fn every_call_of_a_prompt_is_told_where_the_prompt_ends() {
    for grid in [true, false] {
        let engine = MockEngine::new(4096);
        let (engine, log) = Ends::new(
            if grid {
                engine.with_prompt_quantum(Q)
            } else {
                engine.with_prompt_passes(Q)
            },
            2,
        );
        let mut w = worker_over(Box::new(engine), 2);
        let (stream, _streams) = start(&mut w, STREAM, 400);
        let whole = STREAM.len();
        assert_eq!(
            *relock(&log),
            [(stream, 0..whole - 1, Some(whole))],
            "in one go"
        );
        let mut turn = ids(35, 0);
        for first in [true, false] {
            relock(&log).clear();
            let (slot, _reads) = start(&mut w, &turn, 1);
            while relock(&w.sh.board).slots()[slot].state != Use::Free {
                round(&mut w);
            }
            let ran = std::mem::take(&mut *relock(&log));
            assert!(ran.len() > 1, "grid {grid}: it ran in parts: {ran:?}");
            assert_eq!(
                ran[0].1.start == 0,
                first,
                "the turn before is kept: {ran:?}"
            );
            assert_eq!(ran[ran.len() - 1].1.end, turn.len() - 1, "{ran:?}");
            assert!(
                ran.iter()
                    .all(|(s, _, told)| (*s, *told) == (slot, Some(turn.len()))),
                "grid {grid}, {} ids: {ran:?}",
                turn.len()
            );
            turn.extend(ids(30, 7));
        }
    }
}

/// A round runs one part, and a request's prompt and an action's take turns at it, on an engine that names a
/// grid and on one that names its passes. While either is in parts a new prompt is cut too, with no slot
/// generating. Mutants: the request's prompt first whatever the turns (`Worker::part` without its guard: the
/// action waits for the request's end); [`Worker::pace`] not reading the actions in parts.
#[test]
fn a_requests_prompt_and_an_actions_take_turns() {
    for grid in [true, false] {
        let engine = MockEngine::new(4096);
        let engine = if grid {
            engine.with_prompt_quantum(Q)
        } else {
            engine.with_prompt_passes(Q)
        };
        let mut w = worker(engine, 3);
        let (stream, _streams) = start(&mut w, STREAM, 400);
        assert!(w.prompting.is_empty(), "alone it runs in one go");
        let (asked, _reads) = start(&mut w, &ids(35, 0), 1);
        let acted = 3 - stream - asked;
        act(&mut w, acted, ids(35, 5));
        let mut ran = Vec::new();
        for _ in 0..6 {
            let held = |w: &Worker| [asked, acted].map(|i| w.slot.held_of(i).len());
            let before = held(&w);
            assert!(w.part().is_ok());
            let after = held(&w);
            for (k, slot) in [asked, acted].into_iter().enumerate() {
                if after[k] > before[k] {
                    assert_eq!(after[k] - before[k], Q, "a part");
                    ran.push(slot);
                }
            }
            assert!(w.step().is_ok());
        }
        assert_eq!(
            ran,
            [asked, acted, asked, acted, asked, acted],
            "grid {grid}: a part a round, in turn"
        );
        w.active.clear();
        w.prompting.clear();
        assert!(w.yields.is_some());
        assert_eq!(w.pace(), w.yields, "the action alone is in parts");
        w.resuming.clear();
        assert_eq!(w.pace(), None::<Pace>, "nothing else is busy");
    }
}
