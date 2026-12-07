//! An action on every slot that finds them busy waits ([`Board::reserve_or_wait`]): no request is
//! admitted from then on, the requests queued stay queued in their order, the running ones finish,
//! and the action takes the slots as they all fall idle; the admissions go on after it. A caller that
//! gives up takes it back ([`Board::withdraw`]) and the admissions go on at once.

use super::{Board, FifoPicker, Refusal, Reserve, Reserved, Use};
use crate::media::Held;

type Rig = Board<u32, &'static str>;

fn board(n: usize) -> Rig {
    Board::new(n, 64, Box::new(FifoPicker))
}

static NOTHING: Held = Held {
    ids: Vec::new(),
    media: Vec::new(),
};

fn nothing(_: usize) -> &'static Held {
    &NOTHING
}

/// The requests `ids` queued, in that order.
fn queue(b: &mut Rig, ids: impl IntoIterator<Item = u32>) {
    for r in ids {
        b.enqueue(Held::from(vec![r]), r).expect("room");
    }
}

/// The requests the board admits now, in the order they took slots.
fn admitted(b: &mut Rig) -> Vec<u32> {
    b.admit(nothing, None)
        .into_iter()
        .map(|(_, _, r)| r)
        .collect()
}

/// With every slot idle the action is reserved at once; with a request running it waits, and the
/// requests queued behind it are admitted only after it, in their order, none lost. Mutants:
/// `admit` not held back while an action waits (the traffic keeps the slots busy for ever, as
/// before); the action taking its slots with one still running.
#[test]
fn an_action_on_every_slot_goes_ahead_of_the_queue_and_the_queue_keeps_its_order() {
    let mut b = board(2);
    assert_eq!(
        b.reserve_or_wait(Reserve::All, "idle"),
        Ok(Reserved::Now),
        "every slot idle and nothing waits: reserved at once"
    );
    assert_eq!(b.take_actions(), [(Reserve::All, "idle")]);
    b.release(0);
    b.release(1);

    queue(&mut b, 0..2);
    assert_eq!(admitted(&mut b), [0, 1], "both slots run");
    queue(&mut b, 2..6);
    let Ok(Reserved::Waiting(id)) = b.reserve_or_wait(Reserve::All, "clear") else {
        panic!("busy slots: the action waits");
    };
    // A slot falls idle while the action waits: the queue does not take it.
    b.release(0);
    assert!(
        admitted(&mut b).is_empty(),
        "a request was admitted ahead of the waiting action"
    );
    assert!(
        b.take_actions().is_empty(),
        "the action took its slots with one still running"
    );
    assert_eq!(b.slots()[0].state, Use::Free, "a free slot is left free");
    // New requests may still queue behind it.
    queue(&mut b, 6..8);
    assert_eq!(b.waiting(), 6);
    b.release(1);
    let acts = b.take_actions();
    assert_eq!(acts, [(Reserve::All, "clear")], "the action has its turn");
    assert!(b.slots().iter().all(|s| s.state == Use::Held));
    assert!(admitted(&mut b).is_empty(), "the slots are the action's");
    assert_eq!(
        b.withdraw(id),
        None,
        "it has the slots: nothing to take back"
    );
    // It ends; the admissions go on in arrival order, none lost.
    b.release(0);
    b.release(1);
    let mut order = admitted(&mut b);
    for slot in [0, 1, 0, 1] {
        b.release(slot);
        order.extend(admitted(&mut b));
    }
    b.release(0);
    b.release(1);
    assert_eq!(order, [2, 3, 4, 5, 6, 7], "no request lost or reordered");
    assert_eq!(b.waiting(), 0);
}

/// A caller that gives up takes its action back; the admissions it held go on at once, and the
/// requests queued are not refused or reordered. Mutant: the withdrawal leaving the hold.
#[test]
fn a_withdrawn_action_leaves_the_admissions_open() {
    let mut b = board(2);
    queue(&mut b, 0..2);
    assert_eq!(admitted(&mut b), [0, 1]);
    queue(&mut b, 2..4);
    let Ok(Reserved::Waiting(id)) = b.reserve_or_wait(Reserve::All, "clear") else {
        panic!("busy slots: the action waits");
    };
    b.release(0);
    assert!(admitted(&mut b).is_empty(), "held back while it waits");
    assert_eq!(b.withdraw(id), Some("clear"), "not taken yet: handed back");
    assert_eq!(b.withdraw(id), None, "once");
    assert_eq!(admitted(&mut b), [2], "the admissions go on, in order");
    assert!(b.take_actions().is_empty(), "nothing is left to run");
}

/// Waiting actions take the slots one at a time in the order they came, and an action that comes
/// while another waits does not pass it even when every slot is idle. Mutant: the second taking the
/// slots first.
#[test]
fn waiting_actions_take_the_slots_in_arrival_order() {
    let mut b = board(2);
    queue(&mut b, 0..1);
    assert_eq!(admitted(&mut b), [0]);
    let Ok(Reserved::Waiting(first)) = b.reserve_or_wait(Reserve::All, "first") else {
        panic!("a slot runs: the action waits");
    };
    b.release(0);
    // Every slot idle, but the first has not yet been given them: the second queues behind it.
    let Ok(Reserved::Waiting(second)) = b.reserve_or_wait(Reserve::All, "second") else {
        panic!("an action waits ahead: this one waits");
    };
    assert_ne!(first, second);
    assert_eq!(b.take_actions(), [(Reserve::All, "first")]);
    assert!(b.take_actions().is_empty(), "the slots are the first's");
    b.release(0);
    b.release(1);
    assert_eq!(b.take_actions(), [(Reserve::All, "second")]);
}

/// An action on one slot is not made to wait, and an action that has the slots does not turn the
/// board's refusals into waits; a dead board refuses, and what waits is handed back with the rest.
#[test]
fn one_slot_is_refused_at_once_and_a_dead_board_hands_back_what_waits() {
    let mut b = board(2);
    queue(&mut b, 0..1);
    assert_eq!(admitted(&mut b), [0]);
    assert_eq!(
        b.reserve_or_wait(Reserve::One(0), "save"),
        Err(Refusal::Busy),
        "one slot: busy at once"
    );
    assert_eq!(
        b.reserve_or_wait(Reserve::One(1), "erase"),
        Ok(Reserved::Now)
    );
    assert!(matches!(
        b.reserve_or_wait(Reserve::All, "reset"),
        Ok(Reserved::Waiting(_))
    ));
    queue(&mut b, 1..3);
    let (waiting, actions) = b.kill("down");
    assert_eq!(waiting, [1, 2]);
    assert_eq!(
        actions,
        ["erase", "reset"],
        "the waiting action is handed back too"
    );
    assert_eq!(
        b.reserve_or_wait(Reserve::All, "late"),
        Err(Refusal::Dead("down".to_owned()))
    );
}
