//! A warp of 32 lanes on the host: a test compiles a kernel's own source file against this crate in place of
//! `cuda_device` (`extern crate warp_sim as cuda_device;` and a `#[path]` module) and runs it with no card.
//!
//! One lane runs at a time, from one meeting of the warp to the next: a shuffle, a vote, a `redux.sync` or a
//! `bar.warp.sync` is a meeting, which every lane comes to with the same operation before any goes on. Between two
//! meetings the lanes are independent on the card, so the run takes them in an order of its choice ([`Order`]), and a
//! lane's stores to the shared memory are seen by the others at once or not before the next `bar.warp.sync` ([`Seen`]),
//! the one operation here that orders memory: a vote or a shuffle does not. [`SCHEDULES`] are the ones a test holds a
//! source to. A run is the same every time.
//!
//! What a run finds, besides a wrong result: a lane that comes to another operation than the rest, or ends while the
//! rest go on; two lanes that leave different values in one word with no barrier between; a store past the shared
//! memory; two lanes that take one entry of an output ([`Output`]).
//!
//! What it leaves out:
//!
//! - interleavings finer than a whole stretch between two meetings, and a lane whose stores are seen one by one;
//! - everything outside one warp: the block's barrier, other warps, other blocks, the launch before;
//! - the card's memory order of its global memory, and a load the compiler makes `ld.global.nc`;
//! - what the compiler makes of the source, and the card's own `exp`, which is not the host's: a result here is held to
//!   the same functions on the host;
//! - a word a lane stores the value it already holds: under [`Seen::AtBarrier`] that is no store.

use std::any::Any;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Lanes of a warp.
pub const LANES: usize = 32;
/// Words past the shared memory that no lane may change, and what they hold.
const GUARD: usize = 1024;
const GUARD_WORD: u32 = 0x7fa5_c3e1;

/// The order the lanes run in between two meetings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Up,
    Down,
    /// Another one behind every meeting, drawn from the seed.
    Drawn(u64),
}

/// When a lane's stores to the shared memory are there for the other lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    AtOnce,
    /// Behind the next `bar.warp.sync` and not before.
    AtBarrier,
}

/// One way the card may run a warp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub order: Order,
    pub seen: Seen,
}

/// The ways a test holds a source to: the lanes in order, against it and in drawn orders with stores seen at once, and
/// stores that wait for the barrier, where the order changes nothing.
pub const SCHEDULES: [Schedule; 4] = [
    Schedule {
        order: Order::Up,
        seen: Seen::AtOnce,
    },
    Schedule {
        order: Order::Down,
        seen: Seen::AtOnce,
    },
    Schedule {
        order: Order::Drawn(0x9e37_79b9_7f4a_7c15),
        seen: Seen::AtOnce,
    },
    Schedule {
        order: Order::Up,
        seen: Seen::AtBarrier,
    },
];

/// What a lane comes to a meeting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Shuffle,
    Vote,
    Max,
    Min,
    Barrier,
    End,
}

struct State {
    /// The lanes in this stretch's order, and the place of the one that runs.
    order: [usize; LANES],
    at: usize,
    /// What each lane that has run this stretch came to, and what it brought.
    met: [Option<(Op, u64)>; LANES],
    /// What the lanes brought to the last meeting.
    brought: [u64; LANES],
    /// The memory as the last barrier left it, and each lane's words that are not what it holds there.
    settled: Vec<u32>,
    own: Vec<Vec<(usize, u32)>>,
    draw: u64,
    failed: Option<String>,
}

/// A warp in a run.
struct Warp {
    schedule: Schedule,
    memory: *mut u32,
    words: usize,
    state: Mutex<State>,
    turn: [Condvar; LANES],
}

// SAFETY: `memory` is read and written by the lane whose turn it is alone, and the turn passes under `state`'s lock.
unsafe impl Send for Warp {}
// SAFETY: as above.
unsafe impl Sync for Warp {}

/// What unwinds a lane once the run has failed.
struct Stopped;

thread_local! {
    static LANE: Cell<usize> = const { Cell::new(usize::MAX) };
    static WARP: RefCell<Option<Arc<Warp>>> = const { RefCell::new(None) };
}

fn lane() -> usize {
    let l = LANE.get();
    assert!(l < LANES, "a warp operation outside a run");
    l
}

fn meet(op: Op, value: u64) -> [u64; LANES] {
    let warp = WARP.with_borrow(Clone::clone);
    let warp = warp.expect("a warp operation outside a run");
    let l = lane();
    warp.pass(l, op, value);
    warp.wait(l).brought
}

impl Warp {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fail(&self, state: &mut State, why: String) {
        state.failed.get_or_insert(why);
        self.turn.iter().for_each(Condvar::notify_all);
    }

    /// Lane `l` has run to `op`: what it stored is put by, and the turn is the next lane's.
    fn pass(&self, l: usize, op: Op, value: u64) {
        let mut state = self.lock();
        let s = &mut *state;
        if s.failed.is_some() {
            return;
        }
        if self.schedule.seen == Seen::AtBarrier {
            // SAFETY: the memory is `words` long, and it is lane `l`'s turn: no other thread touches it.
            let memory = unsafe { std::slice::from_raw_parts_mut(self.memory, self.words) };
            s.own[l].clear();
            for (i, (now, was)) in memory.iter_mut().zip(&s.settled).enumerate() {
                if now != was {
                    s.own[l].push((i, *now));
                    *now = *was;
                }
            }
        }
        s.met[l] = Some((op, value));
        s.at += 1;
        if s.at == LANES
            && let Err(why) = self.close(s)
        {
            return self.fail(s, why);
        }
        let next = s.order[s.at];
        // The lane that wakes takes the lock.
        drop(state);
        self.turn[next].notify_all();
    }

    /// Every lane has come: the meeting is held, and the next stretch has its order.
    fn close(&self, s: &mut State) -> Result<(), String> {
        let met = s.met.map(|m| m.expect("every lane has come").0);
        if let Some(l) = met.iter().position(|op| *op != met[0]) {
            return Err(format!(
                "lane 0 comes to {:?} and lane {l} to {:?}",
                met[0], met[l]
            ));
        }
        s.brought = s.met.map(|m| m.expect("every lane has come").1);
        s.at = 0;
        if met[0] == Op::End {
            return Ok(());
        }
        s.met = [None; LANES];
        if met[0] == Op::Barrier && self.schedule.seen == Seen::AtBarrier {
            let mut by = vec![usize::MAX; self.words];
            for (l, own) in s.own.iter_mut().enumerate() {
                for (i, v) in own.drain(..) {
                    if by[i] != usize::MAX && s.settled[i] != v {
                        return Err(format!(
                            "lanes {} and {l} store to word {i} with no barrier between",
                            by[i]
                        ));
                    }
                    (by[i], s.settled[i]) = (l, v);
                }
            }
            // SAFETY: the memory is `words` long, and every lane waits for its turn.
            unsafe { std::slice::from_raw_parts_mut(self.memory, self.words) }
                .copy_from_slice(&s.settled);
        }
        if let Order::Drawn(_) = self.schedule.order {
            for i in (1..LANES).rev() {
                s.draw ^= s.draw << 13;
                s.draw ^= s.draw >> 7;
                s.draw ^= s.draw << 17;
                s.order.swap(i, (s.draw >> 32) as usize % (i + 1));
            }
        }
        Ok(())
    }

    /// Holds lane `l` until its turn, and lays what it stored since the last barrier over the memory.
    fn wait(&self, l: usize) -> MutexGuard<'_, State> {
        let mut state = self.lock();
        while state.failed.is_none() && (state.order[state.at] != l || state.met[l].is_some()) {
            state = self.turn[l]
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.failed.is_some() {
            drop(state);
            resume_unwind(Box::new(Stopped));
        }
        for (i, v) in &state.own[l] {
            // SAFETY: i < words: an index of the memory; it is lane `l`'s turn.
            unsafe { *self.memory.add(*i) = *v };
        }
        state
    }
}

fn said(panic: &(dyn Any + Send)) -> String {
    let text = panic.downcast_ref::<String>().cloned();
    text.or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "a panic without a text".to_owned())
}

/// Run `body` on the 32 lanes of a warp, over the shared memory `shared`, whose address each lane is handed. An error is
/// what the run found that no result shows; the memory is then as the lanes left it.
pub fn run(
    schedule: Schedule,
    shared: &mut [u32],
    body: impl Fn(*mut u32) + Sync,
) -> Result<(), String> {
    let words = shared.len();
    let mut memory = shared.to_vec();
    memory.resize(words + GUARD, GUARD_WORD);
    let mut order: [usize; LANES] = std::array::from_fn(|l| l);
    if schedule.order == Order::Down {
        order.reverse();
    }
    let warp = Arc::new(Warp {
        schedule,
        memory: memory.as_mut_ptr(),
        words,
        state: Mutex::new(State {
            order,
            at: 0,
            met: [None; LANES],
            brought: [0; LANES],
            settled: shared.to_vec(),
            own: vec![Vec::new(); LANES],
            draw: match schedule.order {
                Order::Drawn(seed) => seed.max(1),
                Order::Up | Order::Down => 1,
            },
            failed: None,
        }),
        turn: std::array::from_fn(|_| Condvar::new()),
    });
    std::thread::scope(|scope| {
        for l in 0..LANES {
            let (warp, body) = (&warp, &body);
            scope.spawn(move || {
                LANE.set(l);
                WARP.set(Some(Arc::clone(warp)));
                let ran = catch_unwind(AssertUnwindSafe(|| {
                    drop(warp.wait(l));
                    body(warp.memory);
                    warp.pass(l, Op::End, 0);
                }));
                if let Err(panic) = ran
                    && !panic.is::<Stopped>()
                {
                    warp.fail(&mut warp.lock(), format!("lane {l}: {}", said(&*panic)));
                }
            });
        }
    });
    let mut state = warp.lock();
    // What was stored behind the last barrier.
    for own in &state.own {
        for (i, v) in own {
            memory[*i] = *v;
        }
    }
    shared.copy_from_slice(&memory[..words]);
    if let Some(i) = memory[words..].iter().position(|w| *w != GUARD_WORD) {
        return Err(format!("a store {i} words past the shared memory"));
    }
    state.failed.take().map_or(Ok(()), Err)
}

/// Memory of the card the lanes write their results to, each entry by one lane.
pub struct Output<T> {
    values: Vec<UnsafeCell<T>>,
    /// The lane that took an entry, plus one; 0 where none has.
    by: Vec<AtomicU32>,
}

// SAFETY: an entry is handed to one lane alone (`DisjointSlice::get_unchecked_mut` refuses a second), which its `&mut`
// then belongs to.
unsafe impl<T: Send> Sync for Output<T> {}

impl<T: Copy> Output<T> {
    /// `n` entries that hold `fill`.
    #[must_use]
    pub fn new(n: usize, fill: T) -> Output<T> {
        Output {
            values: (0..n).map(|_| UnsafeCell::new(fill)).collect(),
            by: (0..n).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    /// The entries as a lane takes them.
    #[must_use]
    pub fn slice(&self) -> DisjointSlice<'_, T> {
        DisjointSlice {
            of: self,
            _lane: PhantomData,
        }
    }

    /// What the run left.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.values
            .into_iter()
            .map(UnsafeCell::into_inner)
            .collect()
    }
}

/// `cuda_device::DisjointSlice` over an [`Output`].
pub struct DisjointSlice<'a, T> {
    of: &'a Output<T>,
    /// One lane's: a view does not go to another thread.
    _lane: PhantomData<*mut T>,
}

impl<T> DisjointSlice<'_, T> {
    /// Entry `i`, this lane's from here on.
    ///
    /// # Safety
    /// The caller holds no other reference to the entry.
    pub unsafe fn get_unchecked_mut(&mut self, i: usize) -> &mut T {
        let n = self.of.values.len();
        assert!(i < n, "entry {i} of an output of {n}");
        let me = lane() as u32 + 1;
        let by = self.of.by[i].swap(me, Ordering::Relaxed);
        assert!(
            by == 0 || by == me,
            "entry {i} of an output is lane {}'s",
            by.wrapping_sub(1)
        );
        // SAFETY: i is in bounds, and the entry is this lane's alone (above), which holds no other reference to it.
        unsafe { &mut *self.of.values[i].get() }
    }
}

/// `cuda_device::thread`.
pub mod thread {
    /// The loop's unrolling, which is the compiler's.
    #[inline(always)]
    pub fn __unroll_config<const FACTOR: u32>() {}
}

/// `cuda_device::warp`, the operations of a whole warp.
pub mod warp {
    use super::{LANES, Op, lane, meet};

    #[must_use]
    pub fn lane_id() -> u32 {
        lane() as u32
    }

    /// The bits of the lanes below this one.
    #[must_use]
    pub fn lanemask_lt() -> u32 {
        (1 << lane()) - 1
    }

    #[must_use]
    pub fn shuffle(v: u32, from: u32) -> u32 {
        meet(Op::Shuffle, u64::from(v))[from as usize % LANES] as u32
    }

    #[must_use]
    pub fn shuffle_xor(v: u32, by: u32) -> u32 {
        meet(Op::Shuffle, u64::from(v))[lane() ^ by as usize] as u32
    }

    #[must_use]
    pub fn shuffle_xor_f32(v: f32, by: u32) -> f32 {
        f32::from_bits(meet(Op::Shuffle, u64::from(v.to_bits()))[lane() ^ by as usize] as u32)
    }

    #[must_use]
    pub fn shuffle_xor_f64(v: f64, by: u32) -> f64 {
        f64::from_bits(meet(Op::Shuffle, v.to_bits())[lane() ^ by as usize])
    }

    #[must_use]
    pub fn ballot(p: bool) -> u32 {
        let votes = meet(Op::Vote, u64::from(p));
        (0..LANES).fold(0, |m, l| m | (votes[l] as u32) << l)
    }

    pub fn any(p: bool) -> bool {
        ballot(p) != 0
    }

    /// The whole warp, the one mask a run knows.
    fn whole(mask: u32) {
        assert_eq!(mask, u32::MAX, "an operation of a part of the warp");
    }

    #[must_use]
    pub fn redux_sync_max_u32(mask: u32, v: u32) -> u32 {
        whole(mask);
        meet(Op::Max, u64::from(v)).into_iter().fold(0, u64::max) as u32
    }

    #[must_use]
    pub fn redux_sync_min_u32(mask: u32, v: u32) -> u32 {
        whole(mask);
        meet(Op::Min, u64::from(v))
            .into_iter()
            .fold(u64::MAX, u64::min) as u32
    }

    /// `bar.warp.sync`: what any lane stored before it, every lane sees behind it.
    pub fn sync_mask(mask: u32) {
        whole(mask);
        meet(Op::Barrier, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::{LANES, Op, Output, SCHEDULES, Seen, run, warp};

    /// The lanes each store a word and read the one beside it, behind a barrier or not: behind it every schedule reads
    /// what was stored; without it some schedule reads the old word, and the one whose stores wait for the barrier reads
    /// no other. A vote between the two is no barrier. Mutant: the vote's meeting taken for a barrier in `close`.
    #[test]
    fn a_store_is_seen_behind_a_barrier_and_not_behind_a_vote() {
        let beside = |schedule, meeting: fn()| {
            let got = Output::new(LANES, 0);
            let mut shared = [7u32; LANES];
            let body = |p: *mut u32| {
                let l = warp::lane_id() as usize;
                // SAFETY: l < LANES, the memory's words; entry l is this lane's.
                unsafe {
                    *p.add(l) = 100 + l as u32;
                    meeting();
                    *got.slice().get_unchecked_mut(l) = *p.add((l + 1) % LANES);
                }
            };
            run(schedule, &mut shared, body).expect("a run");
            got.into_vec()
        };
        let new: Vec<u32> = (0..LANES as u32).map(|l| 100 + (l + 1) % 32).collect();
        for s in SCHEDULES {
            assert_eq!(beside(s, || warp::sync_mask(u32::MAX)), new, "{s:?}");
            let late = beside(s, || ());
            assert_ne!(late, new, "{s:?}");
            let voted = beside(s, || {
                warp::any(true);
            });
            match s.seen {
                Seen::AtOnce => assert_eq!(voted, new, "{s:?}"),
                Seen::AtBarrier => {
                    assert_eq!((voted, late), ([7; LANES].into(), [7; LANES].into()))
                }
            }
        }
    }

    /// What a run finds beside its results, each in every schedule but the double store, which takes stores that wait: a
    /// lane at another operation, a lane that ends early, two lanes' values in one word between two barriers (and none
    /// where a barrier parts them), a store past the memory, a second lane at an output's entry, a lane's own panic.
    /// Mutants: `close` without its comparison of the operations; the conflict of two stores left out; the guard left
    /// unread; `get_unchecked_mut` without its second assertion.
    #[test]
    fn what_no_result_shows_is_an_error() {
        let out = Output::new(1, 0u32);
        for s in SCHEDULES {
            let fails = |body: &(dyn Fn(*mut u32) + Sync)| {
                run(s, &mut [0; 4], body).expect_err("a run that fails")
            };
            let e = fails(&|_| {
                if warp::lane_id() == 5 {
                    warp::sync_mask(u32::MAX);
                } else {
                    warp::any(true);
                }
            });
            assert_eq!(
                e,
                format!(
                    "lane 0 comes to {:?} and lane 5 to {:?}",
                    Op::Vote,
                    Op::Barrier
                )
            );
            let e = fails(&|_| {
                if warp::lane_id() != 0 {
                    warp::any(true);
                }
            });
            assert_eq!(
                e,
                format!("lane 0 comes to {:?} and lane 1 to {:?}", Op::End, Op::Vote)
            );
            let twice = |between: bool| {
                move |p: *mut u32| {
                    for l in [3, 9] {
                        if warp::lane_id() == l {
                            // SAFETY: a word of the memory.
                            unsafe { *p.add(2) = l };
                        }
                        if between {
                            warp::sync_mask(u32::MAX);
                        }
                    }
                    warp::sync_mask(u32::MAX);
                }
            };
            assert_eq!(run(s, &mut [0; 4], twice(true)), Ok(()));
            let e = run(s, &mut [0; 4], twice(false));
            if s.seen == Seen::AtBarrier {
                let why = "lanes 3 and 9 store to word 2 with no barrier between";
                assert_eq!(e, Err(why.to_owned()));
            }
            // SAFETY: the words behind the memory are the run's own.
            let e = fails(&|p| unsafe { *p.add(4 + 6) = 1 });
            assert_eq!(e, "a store 6 words past the shared memory");
            let e = fails(&|_| {
                // SAFETY: entry 0, which the second lane is refused.
                unsafe { *out.slice().get_unchecked_mut(0) = 1 };
            });
            assert!(e.contains("entry 0 of an output is lane"), "{e}");
            let e = fails(&|_| assert!(warp::lane_id() != 4, "said by lane 4"));
            assert_eq!(e, "lane 4: said by lane 4");
        }
    }

    /// The warp's operations by their definitions, in every schedule.
    #[test]
    fn the_operations_are_their_definitions() {
        for s in SCHEDULES {
            let got = Output::new(LANES, [0u64; 8]);
            let body = |_: *mut u32| {
                let l = warp::lane_id();
                let one = [
                    u64::from(warp::shuffle(l * 3, 7)),
                    u64::from(warp::shuffle_xor_f32(l as f32, 16).to_bits()),
                    warp::shuffle_xor_f64(f64::from(l), 1).to_bits(),
                    u64::from(warp::ballot(l.is_multiple_of(5))),
                    u64::from(warp::any(l == 31)),
                    u64::from(warp::redux_sync_max_u32(u32::MAX, l ^ 0xff)),
                    u64::from(warp::redux_sync_min_u32(u32::MAX, l + 9)),
                    u64::from(warp::lanemask_lt()),
                ];
                // SAFETY: this lane's entry.
                unsafe { *got.slice().get_unchecked_mut(l as usize) = one };
            };
            run(s, &mut [], body).expect("a run");
            for (l, one) in got.into_vec().into_iter().enumerate() {
                let want = [
                    21,
                    u64::from(((l ^ 16) as f32).to_bits()),
                    ((l ^ 1) as f64).to_bits(),
                    0b0100_0010_0001_0000_1000_0100_0010_0001,
                    1,
                    0xff,
                    9,
                    (1 << l) - 1,
                ];
                assert_eq!(one, want, "{s:?}, lane {l}");
            }
        }
    }
}
