//! A prompt that would read its cache from host memory ([`crate::Engine::host_reads`]), through the worker's own
//! steps: slots nothing runs on leave the device ahead of it, their conversations in the prompt cache, where that
//! saves the prompt more than moving them costs, and no slot leaves for a short prompt or a step. What is worth it
//! is written here in the rows and positions of each test, not read back from the engine.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use super::full_tests::{
    ANSWER, Did, Ended, HostMemory, PROMPTS, Paged, Q, Saw, admitted, ended, holds, kept_of,
    prompt, ran_on, resets, run_out, start,
};
use super::part_tests::{round, worker_over};
use super::stale_tests::submit;
use super::{Action, Msg, Worker};
use crate::MockEngine;
use crate::api::relock;
use crate::engine::{Engine, Saved};
use crate::genloop::Slot;
use crate::genloop::forkjob::CacheAsk;
use crate::media::Held;
use crate::promptcache::Naming;
use crate::sched::{Reserve, Use};

/// What the tests hold of an engine beside its worker.
struct Card {
    pool: Arc<AtomicUsize>,
    log: Arc<Mutex<Vec<Did>>>,
    saw: Arc<Mutex<Saw>>,
}

/// A worker over `engine` with room for `pool` positions on the card and the rest in host memory, each position
/// there `link` bytes to a row that reads it, a position's state one byte. `lay` changes the engine first.
fn hosting(
    engine: Box<dyn Engine>,
    pool: usize,
    link: u64,
    lay: impl FnOnce(&mut Paged),
) -> (Worker, Card) {
    let slots = engine.slots();
    let (mut paged, pool, log) = Paged::new(engine, pool);
    let host = HostMemory::new(slots, link, 1);
    let saw = Arc::clone(&host.saw);
    paged.host = Some(host);
    lay(&mut paged);
    (worker_over(Box::new(paged), slots), Card { pool, log, saw })
}

/// An engine of `slots` slots whose states the prompt cache keeps.
fn cached(slots: usize) -> MockEngine {
    MockEngine::new(4096)
        .with_slots(slots)
        .with_cache_ram(1 << 30)
}

/// The positions a conversation of `ids` holds once its request ended: the last id of an answer is never fed.
const fn held(ids: usize) -> usize {
    ids + ANSWER - 1
}

/// A long prompt beside an idle conversation that leaves the card no room for it runs from the card: the idle one
/// goes to the prompt cache first, and its next turn starts from there. In one call, or in parts beside a stream;
/// each with the ids of a run that had the card to itself, and nothing refused.
///
/// Mutants: `Slot::idle_first` not called by `Gen::prompt_whole` or by `Gen::prompt_call` (rows read from host
/// memory); a part of a prompt asking for its own rows alone (four are worth no conversation).
#[test]
fn an_idle_conversation_leaves_the_card_ahead_of_a_long_prompt() {
    let (talk, long) = (prompt(100, 0), prompt(80, 7));
    let stream = PROMPTS[0];
    // The prompt, its answer and the stream fit. Beside the conversation 75 of the prompt's positions do not: its
    // 80 rows read 6,000 bytes there, and 123 positions of state count 3,936 at 32 each.
    let pool = stream.len() + ANSWER + long.len() + ANSWER;
    let there = held(talk.len()) + stream.len() + long.len() - pool;
    assert_eq!(
        (there, 80 * there, 32 * held(talk.len())),
        (75, 6_000, 3_936)
    );
    let engines = [
        ("whole", cached(3)),
        ("in parts", cached(3).with_prompt_quantum(Q)),
        ("in passes", cached(3).with_prompt_passes(Q)),
    ];
    for (what, engine) in engines {
        let (_, free) = ran_on(&mut worker_over(Box::new(cached(3)), 3), &long);
        let (mut w, card) = hosting(Box::new(engine), pool, 1, |_| ());
        let (idle, end) = ran_on(&mut w, &talk);
        assert!(matches!(end, Ended::Whole(_)), "{what}");

        let (_, client, _) = start(&mut w, stream, false);
        let (slot, end) = ran_on(&mut w, &long);
        assert_ne!(slot, idle, "{what}");
        assert_eq!(end, free, "{what}: the ids of a run with room");
        assert!(matches!(ended(&client), Some(Ended::Whole(_))), "{what}");
        let saw = relock(&card.saw).clone();
        assert_eq!(saw.reads, 0, "{what}: bytes read from host memory");
        assert_eq!(saw.rooms, [(idle, slot, Some(6_000))], "{what}");
        let refused = |d: &Did| matches!(d, Did::Refused(..));
        assert!(!relock(&card.log).iter().any(refused), "{what}");
        assert_eq!(holds(&w)[idle], (0, 0), "{what}: the slot gave");
        assert_eq!(relock(&w.sh.board).slots()[idle].state, Use::Free);
        assert_eq!(kept_of(&mut w, &talk), talk.len(), "{what}: from the cache");
    }
}

/// The mock's state of `ids`.
fn state_of(ids: &[u32]) -> Arc<dyn Saved> {
    let mut engine = MockEngine::new(4096);
    engine.prefill(ids).expect("the ids");
    engine.snapshot().expect("a state")
}

/// `state` of `ids` in the prompt cache under a name, and what a request that starts from it asks.
fn name_it(w: &mut Worker, ids: &[u32], state: Arc<dyn Saved>, keep: bool) -> CacheAsk {
    let naming = Naming {
        name: "base".to_owned(),
        parent: None,
        overwrite: false,
    };
    let held = Held::from(ids.to_vec());
    let id = (w.slot).keep_named(held, state, naming, 0.0, true);
    CacheAsk {
        name: "base".to_owned(),
        id: id.unwrap_or_else(|r| panic!("{r}")),
        tokens: ids.len(),
        keep,
    }
}

/// A conversation the prompt cache does not keep, with the cache off or smaller than its state, leaves only for
/// four times what one it keeps leaves for. Mutants: `LOST` 1 (it leaves in the first round); `Slot::moving`
/// reading `enabled` alone (the small cache's leaves).
#[test]
fn a_conversation_the_cache_does_not_keep_leaves_for_a_larger_gain() {
    let (talk, long) = (prompt(100, 0), prompt(80, 7));
    let there = 75;
    // 6,000 bytes a unit of `link`; 123 positions of state count 3,936 kept and 15,744 lost.
    for (link, ram, leaves) in [
        (1, 1 << 30, true),
        (1, 0, false),
        (1, 100, false),
        (3, 0, true),
        (3, 100, true),
    ] {
        let engine = MockEngine::new(4096).with_slots(2).with_cache_ram(ram);
        let pool = held(talk.len()) + long.len() - there;
        let (mut w, card) = hosting(Box::new(engine), pool, link, |_| ());
        let (idle, _) = ran_on(&mut w, &talk);
        let before = holds(&w)[idle];
        ran_on(&mut w, &long);
        let what = format!("link {link}, cache {ram}");
        assert_eq!(relock(&card.saw).rooms.len(), usize::from(leaves), "{what}");
        let now = if leaves { (0, 0) } else { before };
        assert_eq!(holds(&w)[idle], now, "{what}");
    }
}

/// Named states never leave the cache for a conversation, so one that finds no room beside them is lost as one is
/// the cache is too small for: it leaves for four times the gain and no less. Of two that fit one at a time the
/// second is lost, not both. Mutants: `Slot::moving` asking the budget and not
/// [`crate::promptcache::PromptCache::admission`] (it leaves in the first round, and the next turn of the
/// conversation starts from nothing); the refusal of the two together counted for each (the second stays).
#[test]
fn a_conversation_named_states_leave_no_room_for_counts_as_lost() {
    let (talk, long) = (prompt(100, 0), prompt(80, 7));
    let base = prompt(200, 13);
    // 75 positions short: 6,000 bytes a unit of `link`, against 3,936 for 123 positions kept, 15,744 lost.
    let pool = held(talk.len()) + long.len() - 75;
    for (link, leaves) in [(1, false), (3, true)] {
        let state = state_of(&base);
        let ram = state.n_bytes() + 100;
        let engine = cached(2).with_cache_ram(ram);
        let (mut w, card) = hosting(Box::new(engine), pool, link, |_| ());
        name_it(&mut w, &base, state, false);
        let (idle, _) = ran_on(&mut w, &talk);
        ran_on(&mut w, &long);
        let rooms = relock(&card.saw).rooms.len();
        assert_eq!(rooms, usize::from(leaves), "link {link}");
        assert_eq!(holds(&w)[idle].0 > 0, !leaves, "link {link}");
        if !leaves {
            assert_eq!(kept_of(&mut w, &talk), talk.len(), "its next turn");
        }
    }

    // Two of 53 positions beside a cache of 100 bytes: 1,696 for the first and 6,784 for the second, whose 53
    // positions spare the prompt 320 bytes each.
    for (short, gone) in [(60, 1), (80, 2)] {
        let engine = cached(3).with_cache_ram(100);
        let pool = 2 * held(30) + long.len() - short;
        let (mut w, card) = hosting(Box::new(engine), pool, 4, |_| ());
        ran_on(&mut w, &prompt(30, 0));
        ran_on(&mut w, &prompt(30, 4));
        ran_on(&mut w, &long);
        assert_eq!(relock(&card.saw).rooms.len(), gone, "{short} short");
    }
}

/// A conversation that started from a named cache and did not ask to keep its end is not saved when it leaves, so
/// the rows past what the cache restores count as lost: it stays where one that is saved leaves, or one the named
/// cache holds most of. Mutant: `Slot::unsaved` 0 (each leaves for the first gain past 32 bytes a byte, and the
/// next turn of the first starts from the named cache's 30 positions).
#[test]
fn a_conversation_that_is_not_saved_counts_as_lost() {
    let (talk, long) = (prompt(100, 0), prompt(80, 7));
    let pool = held(talk.len()) + long.len() - 75;
    // 6,000 bytes a unit of `link`, against 32 for each of 123 positions and 96 more for each lost: 3,936 with
    // none lost, 12,864 past a named 30, 7,104 past a named 90.
    for (link, base, keep, leaves) in [
        (1, 30, true, true),
        (1, 30, false, false),
        (2, 30, false, false),
        (3, 30, false, true),
        (1, 90, false, false),
        (2, 90, false, true),
    ] {
        let what = format!("link {link}, from {base}, keep {keep}");
        let (mut w, card) = hosting(Box::new(cached(2)), pool, link, |_| ());
        let base = &talk[..base];
        let (mut sub, rx) = submit(i64::try_from(ANSWER).expect("a count"));
        sub.cache = Some(name_it(&mut w, base, state_of(base), keep));
        let (idle, ids, sub) = admitted(&mut w, &talk, sub);
        assert!(w.start(idle, &ids, sub).is_ok_and(|ran| ran), "{what}");
        run_out(&mut w, &rx);
        assert_eq!(w.slot.held_of(idle).len(), held(talk.len()), "{what}");

        ran_on(&mut w, &long);
        assert_eq!(relock(&card.saw).rooms.len(), usize::from(leaves), "{what}");
        let kept = if leaves && !keep {
            base.len()
        } else {
            talk.len()
        };
        assert_eq!(kept_of(&mut w, &talk), kept, "{what}: its next turn");
    }
}

/// Beside a prompt in parts a conversation that takes a turn whenever it is idle leaves each slot once at most,
/// not ahead of every part after a turn, and the two cost no more than with none leaving but for those moves; one
/// that stays idle leaves ahead of the first part, for all the prompt reads. Mutants: `Prompt::emptied` made anew
/// for each part (fourteen moves); a part asking for its own rows alone (the idle one stays).
#[test]
fn a_prompt_in_parts_empties_a_slot_once() {
    let (long, q) = (prompt(400, 7), 8);
    // The bytes read and moved, and the slots emptied, over the prompt's parts beside a stream that outlasts them.
    let run = |turns: bool, mute: bool| {
        let lay = |engine: &mut Paged| engine.host.as_mut().expect("it hosts").mute = mute;
        let engine = Box::new(cached(3).with_prompt_quantum(q));
        // The conversation, the stream and a third of the prompt.
        let (mut w, card) = hosting(engine, 100 + 80 + 130, 1, lay);
        let ask = |w: &mut Worker, ids: &[u32], n| {
            let (sub, rx) = submit(n);
            let (slot, ids, sub) = admitted(w, ids, sub);
            assert!(w.start(slot, &ids, sub).is_ok_and(|ran| ran));
            rx
        };
        let mut talk = prompt(100, 0);
        let first = ask(&mut w, &talk, 3);
        let Ended::Whole(ids) = run_out(&mut w, &first) else {
            panic!("a whole answer");
        };
        talk.extend(ids);
        let _stream = ask(&mut w, PROMPTS[0], 70);
        let _long = ask(&mut w, &long, 1);
        let mut turn: Option<mpsc::Receiver<(usize, Msg)>> = None;
        while !w.prompting.is_empty() {
            round(&mut w);
            if let Some(end) = turn.as_ref().and_then(ended) {
                let Ended::Whole(ids) = end else {
                    panic!("{end:?}");
                };
                talk.extend(ids);
                turn = None;
            } else if turns && turn.is_none() {
                talk.extend(prompt(3, 3));
                turn = Some(ask(&mut w, &talk, 3));
            }
        }
        let saw = relock(&card.saw).clone();
        let gone: Vec<usize> = saw.rooms.iter().map(|&(slot, ..)| slot).collect();
        (saw.reads + 9 * saw.moved, gone, talk.len() as u64)
    };
    let ((today, ..), (now, gone, most)) = (run(true, true), run(true, false));
    let slots: BTreeSet<usize> = gone.iter().copied().collect();
    assert!(!gone.is_empty() && slots.len() == gone.len(), "{gone:?}");
    let moves = 18 * most * gone.len() as u64;
    assert!(now <= today + moves, "{now} against {today} and {moves}");

    let ((today, ..), (now, gone, _)) = (run(false, true), run(false, false));
    assert_eq!(gone.len(), 1);
    assert!(2 * now < today, "{now} against {today}");
}

/// Saving a conversation ahead of a prompt is the prompt cache's work: in the request's `cache_ms` and not in its
/// `prompt_ms`, whose time over its rows is what the tail rule takes a row to cost. In one call, or in parts.
/// Mutant: `Slot::idle_first` timed with the prompt's calls.
#[test]
fn emptying_a_slot_is_not_the_prompts_time() {
    const TAKES: Duration = Duration::from_millis(150);
    let (talk, long) = (prompt(100, 0), prompt(80, 7));
    for engine in [cached(3), cached(3).with_prompt_quantum(Q)] {
        let parts = engine.prompt_quantum().is_some();
        let pool = PROMPTS[0].len() + ANSWER + long.len() + ANSWER;
        let lay = |engine: &mut Paged| engine.host.as_mut().expect("it hosts").takes = TAKES;
        let (mut w, card) = hosting(Box::new(engine), pool, 1, lay);
        ran_on(&mut w, &talk);
        let _stream = start(&mut w, PROMPTS[0], false);
        let (_, rx, _) = start(&mut w, &long, false);
        while !w.active.is_empty() || !w.prompting.is_empty() {
            round(&mut w);
        }
        assert_eq!(relock(&card.saw).rooms.len(), 1, "in parts {parts}");
        let done = rx.try_iter().find_map(|(_, m)| match m {
            Msg::Done(Ok(o)) => Some(o.timings),
            _ => None,
        });
        let t = done.expect("an end");
        let takes = TAKES.as_secs_f64() * 1e3;
        let (cache, own) = (t.cache_ms, t.prompt_ms);
        assert!(
            cache >= takes && own < takes,
            "in parts {parts}: {cache}, {own}"
        );
    }
}

/// A short prompt and the steps after it move no conversation, whatever lies in host memory: a prompt call asks
/// once where it is worth nothing or the card has room, and not at all with every other slot at work; a step
/// never asks. Mutants: `Slot::call` asking ahead of a call of one row; `Slot::worth_of` asking on after a first
/// answer of no reads, or taking a slot for any reads it saves; `IDLE_BYTE` 0.
#[test]
fn a_short_prompt_or_a_step_moves_no_conversation() {
    let talk = prompt(100, 0);
    let short = PROMPTS[2];
    for (what, room, asks) in [("no room", 0, 2), ("room", 200, 1)] {
        let (mut w, card) = hosting(Box::new(cached(2)), held(talk.len()) + room, 1, |_| ());
        let (idle, _) = ran_on(&mut w, &talk);
        let before = holds(&w)[idle];
        let asked = relock(&card.saw).asked;
        let (_, end) = ran_on(&mut w, short);
        assert!(matches!(end, Ended::Whole(ids) if ids.len() == ANSWER));
        let saw = relock(&card.saw).clone();
        assert_eq!(saw.asked - asked, asks, "{what}: one prompt call's");
        assert_eq!(saw.rooms, [], "{what}");
        assert_eq!(saw.reads > 0, room == 0, "{what}: {}", saw.reads);
        assert_eq!(holds(&w)[idle], before, "{what}");
    }

    let (mut w, card) = hosting(Box::new(cached(2)), 20, 1, |_| ());
    let (_, first, _) = start(&mut w, PROMPTS[0], false);
    let asked = relock(&card.saw).asked;
    let (_, second, _) = start(&mut w, &talk, false);
    assert!(matches!(run_out(&mut w, &second), Ended::Whole(_)));
    assert!(matches!(ended(&first), Some(Ended::Whole(_))));
    assert_eq!(relock(&card.saw).asked, asked, "no slot is idle");
}

/// Of the idle slots no more leave than the prompt gains by: one that holds nothing first, then the one left
/// longest ago, not one whose going would save less than it holds, not one a larger makes needless, and never
/// one an action holds or one with nothing to give.
///
/// Mutants: `Slot::worth_of` without its second pass (the small one leaves too) or taking the first set that
/// gains (one where two pay); the order of `Board::longest_free` turned round (the newest leaves).
#[test]
fn the_fewest_idle_slots_leave_and_the_longest_idle_first() {
    let long = prompt(80, 9);
    // The conversations of `talks`, then a prompt 320 bytes of whose reads lie in each of `short` positions the
    // card has no room for; a conversation of 53 positions counts 1,696.
    let full = |talks: &[usize], short: usize, lay: fn(&mut Paged)| {
        let engine = Box::new(cached(talks.len() + 1));
        let (mut w, card) = hosting(engine, usize::MAX, 4, lay);
        for (i, &n) in talks.iter().enumerate() {
            assert_eq!(ran_on(&mut w, &prompt(n, 4 * i)).0, i);
            assert_eq!(w.slot.held_of(i).len(), held(n));
        }
        let all: usize = talks.iter().map(|&n| held(n)).sum();
        card.pool.store(all + long.len() - short, SeqCst);
        resets(&card.log);
        (w, card)
    };
    let gave = |w: &mut Worker, card: &Card| {
        let own = holds(w).len() - 1;
        let (slot, end) = ran_on(w, &long);
        assert!(matches!(end, Ended::Whole(_)), "{end:?}");
        assert_eq!(slot, own, "the slot never used");
        let mut of = resets(&card.log);
        assert_eq!(of.remove(0), slot, "the request's own start");
        of
    };
    let four = [30; 4];
    let (mut w, card) = full(&four, 20, |_| ());
    assert_eq!(gave(&mut w, &card), [0], "the oldest alone");
    let (mut w, card) = full(&four, 60, |_| ());
    assert_eq!(
        gave(&mut w, &card),
        [0, 1],
        "2,240 bytes left are worth one"
    );
    let (mut w, card) = full(&four, 55, |_| ());
    assert_eq!(gave(&mut w, &card), [0], "640 bytes left are not");

    let (mut w, card) = full(&[30, 100, 30], 100, |_| ());
    assert_eq!(gave(&mut w, &card), [1], "the large one alone");

    let (mut w, card) = full(&four, 20, |_| ());
    w.slot.select(2).expect("a slot");
    w.slot.erase().expect("the reset");
    resets(&card.log);
    assert_eq!(gave(&mut w, &card), [2], "a slot that holds nothing first");

    let (mut w, card) = full(&four, 20, |_| ());
    let action = Action::new(Box::new(|_: &mut Slot| unreachable!("it waits")), false);
    let taken = relock(&w.sh.board).reserve(Reserve::One(0), action);
    assert!(taken.is_ok(), "an action takes slot 0");
    assert_eq!(gave(&mut w, &card), [1], "not the slot an action holds");
    assert_eq!(w.slot.held_of(0).len(), held(30));

    let (mut w, card) = full(&four, 20, |engine| engine.floor = held(30));
    assert!(gave(&mut w, &card).is_empty(), "none has anything to give");
}

/// Two conversations that take turns and do not both fit cost no more than they do where none ever leaves, by the
/// reads from host memory and 9 bytes for each byte of state a copy takes out or puts back, whatever the length of
/// a turn; short turns move nothing once both are there. Mutant: `IDLE_BYTE` 1 (a turn of a few rows moves the
/// other conversation every time: above).
#[test]
fn turns_of_two_conversations_cost_no_more_than_none_leaving() {
    // The cost of `cycles` turns of each, and the bytes of state the turns after the first two moved.
    let run = |rows: usize, mute: bool| {
        let lay = |engine: &mut Paged| engine.host.as_mut().expect("it hosts").mute = mute;
        let (mut w, card) = hosting(Box::new(cached(2)), 200, 1, lay);
        let mut talks = [prompt(100, 0), prompt(100, 10)];
        let mut settled = 0;
        for cycle in 0..8 {
            for talk in &mut talks {
                if cycle > 0 {
                    talk.extend(prompt(rows, 3));
                }
                let (_, end) = ran_on(&mut w, talk);
                let Ended::Whole(ids) = end else {
                    panic!("{end:?}");
                };
                talk.extend(ids);
            }
            if cycle == 1 {
                settled = relock(&card.saw).moved;
            }
        }
        let saw = relock(&card.saw).clone();
        (saw.reads + 9 * saw.moved, saw.moved - settled)
    };
    for rows in [1, 8, 40, 160] {
        let ((today, _), (now, moved)) = (run(rows, true), run(rows, false));
        assert!(now <= today, "{rows} rows a turn: {now} against {today}");
        assert_eq!(moved > 0, rows > 40, "{rows} rows a turn: {moved} bytes");
    }
}

/// An engine that says every slot saves the prompt something, whatever it gave, is asked a bounded number of
/// times: once, then twice for each idle slot. Mutant: `Slot::idle_first` asking until nothing is read there
/// (asked more than that before a call: the mock's own bound).
#[test]
fn an_engine_that_always_gains_is_asked_a_bounded_number_of_times() {
    let (mut w, card) = hosting(Box::new(cached(4)), 4_096, 1, |engine| engine.lies = true);
    let (slot, end) = ran_on(&mut w, PROMPTS[0]);
    assert!(matches!(end, Ended::Whole(_)), "{end:?}");
    let saw = relock(&card.saw).clone();
    assert_eq!(saw.asked, 1 + 2 * 3);
    let all = [1, 2, 3].map(|i| (i, slot, Some(u64::MAX - (u64::MAX >> 3))));
    assert_eq!(saw.rooms, all);
}
