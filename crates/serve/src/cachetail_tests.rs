//! The tail rule ([`super::cachetail`], `Slot::seal`, `Slot::save_held`,
//! `Slot::offer`) on the mock engine under async snapshots and under
//! request-path snapshots, with the keep rule of a hybrid state: a position
//! is kept whole at a state's end, and otherwise at the checkpoint below it,
//! every [`STRIDE`] positions. A bulk job is then one long prefix, which is a
//! checkpoint, and short items over it, each of which leaves a state that the
//! cache restores all but the item's rows of.
//!
//! Time is the test's: the arrivals' gaps are read off a clock the test moves
//! ([`tick`]), and only the copies run on real time (the mock's copy sleeps).

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::cachetail::{self, Wait};
use super::{GenParams, Outcome, Slot, Timings, generate};
use crate::engine::{
    CacheNote, Engine, EngineError, Pending, SamplingParams, Saved, StateError, Tokenizer,
};
use crate::media::Held;
use crate::mock::{MockEngine, SaveStats};
use crate::promptcache::Naming;
use crate::reasoning::{ThinkEntry, ThinkTags};
use crate::sampling;

/// The positions between a hybrid state's checkpoints.
const STRIDE: usize = 256;

/// The shared prefix of a bulk job: a checkpoint, over the rule's floor.
const PREFIX: usize = 33 * STRIDE;

/// The rows of one item.
const ITEM: usize = 200;

/// How long the mock's copy runs.
const COPY: Duration = Duration::from_millis(20);

/// The bound the rule has when its lever is unset.
const TAIL: usize = cachetail::DEFAULT_TAIL;

thread_local! {
    static BASE: Instant = Instant::now();
    static MOVED: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// The test's clock: the time this thread's test has moved.
fn clock() -> Instant {
    BASE.with(|b| *b) + MOVED.get()
}

/// Moves the test's clock on by `by`.
fn tick(by: Duration) {
    MOVED.set(MOVED.get() + by);
}

/// `n` ids from `seed`, from the mock's byte ids below 200.
fn ids(seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            6 + ((x >> 33) % 200) as u32
        })
        .collect()
}

/// The prefix of bulk job `job`, then item `i` of `rows` rows: the item's
/// first two ids are specials of the mock's byte range above the prefix's, so
/// two items share the prefix and no more.
fn item(job: u64, i: usize, rows: usize) -> Vec<u32> {
    let mut v = ids(job, PREFIX);
    v.push(206 + (i % 50) as u32);
    v.push(206 + (i / 50 % 50) as u32);
    v.extend(ids(job * 1000 + i as u64 + 1, rows - 2));
    v
}

/// A state of a hybrid engine: it keeps all of its positions at its end, and
/// below that at the checkpoint under the cut.
struct HybridSaved {
    inner: Arc<dyn Saved>,
}

fn hybrid_keep(n: usize, len: usize) -> usize {
    if n >= len { len } else { n - n % STRIDE }
}

impl Saved for HybridSaved {
    fn n_tokens(&self) -> usize {
        self.inner.n_tokens()
    }
    fn n_bytes(&self) -> u64 {
        self.inner.n_bytes()
    }
    fn keepable(&self, n: usize) -> usize {
        hybrid_keep(n, self.inner.n_tokens())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The mock under [`MockEngine::with_async_snapshots`] with a hybrid state's
/// keep rule, its notes kept; `sync` takes it off the copy stream, so every
/// snapshot is taken on the request path.
struct Hybrid {
    inner: MockEngine,
    notes: Arc<Mutex<Vec<CacheNote>>>,
    sync: bool,
}

impl Hybrid {
    fn wrap(state: &Arc<dyn Saved>) -> Arc<dyn Saved> {
        Arc::new(HybridSaved {
            inner: Arc::clone(state),
        })
    }

    fn unwrap(state: &Arc<dyn Saved>) -> Result<Arc<dyn Saved>, StateError> {
        state
            .as_any()
            .downcast_ref::<HybridSaved>()
            .map(|h| Arc::clone(&h.inner))
            .ok_or_else(|| StateError::Format("a state this engine did not take".to_owned()))
    }
}

impl Engine for Hybrid {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.inner.next(last, out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.inner.reset()
    }
    fn keepable(&self, n: usize) -> usize {
        hybrid_keep(n, self.inner.keepable(usize::MAX))
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.inner.cut(n)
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
    fn slots(&self) -> usize {
        self.inner.slots()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.select_slot(slot)
    }
    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        self.inner.snapshot_size()
    }
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        self.inner.snapshot().map(|s| Hybrid::wrap(&s))
    }
    fn snapshots_async(&self) -> bool {
        !self.sync && self.inner.snapshots_async()
    }
    fn snapshot_begin(&self) -> Result<Pending, StateError> {
        let p = self.inner.snapshot_begin()?;
        Ok(Pending::new(
            Hybrid::wrap(p.state()),
            Arc::clone(p.flight()),
        ))
    }
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        self.inner.resume(&Hybrid::unwrap(state)?)
    }
    fn resume_prefix(&mut self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
        self.inner.resume_prefix(&Hybrid::unwrap(state)?, n)
    }
    fn note(&self, note: &CacheNote) {
        self.notes.lock().expect("the notes").push(note.clone());
    }
}

/// A slot of the [`Hybrid`] mock under the test's clock, and what the engine
/// saw.
struct Rig {
    slot: Slot,
    stats: Arc<SaveStats>,
    notes: Arc<Mutex<Vec<CacheNote>>>,
}

impl Rig {
    /// `slots` slots, the tail rule's bound `tail`, copies of [`COPY`], and a
    /// cache of `cache_ram` bytes.
    fn with(slots: usize, tail: usize, sync: bool, cache_ram: u64) -> Rig {
        MOVED.set(Duration::ZERO);
        let (mock, stats) = MockEngine::new(32768)
            .with_slots(slots)
            .with_cache_ram(cache_ram)
            .with_async_snapshots(COPY);
        let notes = Arc::new(Mutex::new(Vec::new()));
        let engine = Hybrid {
            inner: mock,
            notes: Arc::clone(&notes),
            sync,
        };
        let slot = Slot::with_slots(Box::new(engine), slots)
            .with_cache_tail(tail)
            .with_gap_clock(clock);
        Rig { slot, stats, notes }
    }

    /// One slot, async snapshots, a cache that holds many states.
    fn new(tail: usize) -> Rig {
        Rig::with(1, tail, false, 1 << 26)
    }

    /// One request on `slot` and its end as the worker books it.
    fn serve(&mut self, slot: usize, ids: &[u32]) -> Outcome {
        self.slot.select(slot).expect("a select");
        let o = outcome(&mut self.slot, ids);
        self.slot.seal(slot).expect("a seal");
        o
    }

    /// The copies taken, off the request path and on it.
    fn copies(&self) -> usize {
        self.stats.begun.load(SeqCst) + self.stats.sync_snapshots.load(SeqCst)
    }

    /// The `tail=` skips the engine was told of.
    fn skips(&self) -> Vec<String> {
        self.notes
            .lock()
            .expect("notes")
            .iter()
            .filter_map(|n| match n {
                CacheNote::Skip { why, .. } if why.starts_with("tail=") => Some(why.clone()),
                _ => None,
            })
            .collect()
    }

    /// What the wait for copies cost the requests: the `waited_ms` of every
    /// copy that landed.
    fn waited(&self) -> Vec<f64> {
        self.notes
            .lock()
            .expect("notes")
            .iter()
            .filter_map(|n| match n {
                CacheNote::Landed { waited_ms, .. } => Some(*waited_ms),
                _ => None,
            })
            .collect()
    }

    /// No call rewrote rows a copy read, and the staging never ran out.
    fn sound(&self) {
        assert_eq!(self.stats.hazards.load(SeqCst), 0, "a cut under a copy");
        assert_eq!(self.stats.no_room.load(SeqCst), 0, "a copy with no room");
    }
}

/// One greedy request of at most 8 tokens.
fn outcome(slot: &mut Slot, ids: &[u32]) -> Outcome {
    let p = GenParams {
        n_predict: 8,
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
    };
    let factory = sampling::reference_factory();
    let mut tim = Timings::default();
    generate(
        slot,
        &factory,
        ids,
        &p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut tim,
    )
    .expect("a generation")
}

/// Waits for the copies to land, as a request that comes much later would
/// find them.
fn idle() {
    std::thread::sleep(COPY * 2);
}

const MS: Duration = Duration::from_millis(1);

// ---- the decision, on numbers --------------------------------------------

/// The rows at the bound are skipped and one more is copied; the floor is
/// the state's length, and a bound of 0 is today's behaviour.
#[test]
fn a_tail_over_the_bound_is_copied_and_at_the_bound_is_not() {
    let held = cachetail::FLOOR + 1000;
    assert!(cachetail::skips(TAIL, held, TAIL, None), "at the bound");
    assert!(!cachetail::skips(TAIL, held, TAIL + 1, None), "one over");
    assert!(
        cachetail::skips(cachetail::FLOOR, held, cachetail::FLOOR, None),
        "the bound is a lever, not 512"
    );
    assert!(!cachetail::skips(0, held, 0, None), "0 is off");
    assert!(
        !cachetail::skips(TAIL, cachetail::FLOOR - 1, 1, None),
        "a state under the floor is copied"
    );
    assert!(
        cachetail::skips(TAIL, cachetail::FLOOR, 1, None),
        "a state at the floor is not"
    );
}

/// With a copy that runs off the request path the next request must be
/// predicted before it lands: a gap at the copy's length is not.
#[test]
fn a_copy_off_the_path_is_skipped_only_before_it_would_land() {
    let held = cachetail::FLOOR + 1000;
    let w = |gap_ms, copy_est_ms| {
        Some(Wait {
            gap_ms,
            copy_est_ms,
        })
    };
    assert!(cachetail::skips(TAIL, held, 100, w(1.0, 60.0)));
    assert!(cachetail::skips(TAIL, held, 100, w(0.0, 60.0)), "queued");
    assert!(
        !cachetail::skips(TAIL, held, 100, w(60.0, 60.0)),
        "at the copy"
    );
    assert!(
        !cachetail::skips(TAIL, held, 100, w(500.0, 60.0)),
        "long gap"
    );
}

/// The lever's grammar is the registry's: whole base-10 numbers, refused by
/// name otherwise.
#[test]
fn the_lever_takes_whole_numbers_and_names_the_rest() {
    if std::env::var_os(cachetail::LEVER).is_none() {
        assert_eq!(cachetail::from_env(), TAIL, "unset: 512");
    }
    for (v, rows) in [("0", 0), ("1", 1), ("512", 512), ("4096", 4096)] {
        assert_eq!(cachetail::parse(v), Ok(rows), "{v}");
    }
    for v in ["", "00", "01", "+5", "-1", "5 ", " 5", "1e3", "five"] {
        let e = cachetail::parse(v).expect_err(v);
        assert!(e.contains("BLOOMERY_CACHE_TAIL"), "{v}: {e}");
    }
}

/// The gaps are an exponential mean with weight 1/2 on the newest, 0 with a
/// request queued, and unknown before an arrival.
#[test]
fn the_predicted_gap_is_the_mean_of_the_last_few_and_zero_when_queued() {
    let mut g = cachetail::Gap::default();
    assert_eq!(g.predicted_ms(0), None, "no history");
    assert_eq!(g.predicted_ms(1), Some(0.0), "a queued request needs none");
    g.add(Duration::from_millis(8));
    assert_eq!(g.predicted_ms(0), Some(8.0));
    g.add(Duration::from_millis(4));
    g.add(Duration::from_millis(2));
    assert_eq!(g.predicted_ms(0), Some(4.0), "(((8 + 4) / 2) + 2) / 2");
    let t = Instant::now();
    g.ended(t);
    g.arrived(t + Duration::from_millis(1000));
    assert_eq!(g.predicted_ms(0), Some(502.0), "one long gap pulls it up");
    g.arrived(t + Duration::from_millis(9000));
    assert_eq!(
        g.predicted_ms(0),
        Some(502.0),
        "an arrival with no end adds nothing"
    );
}

/// A copy's rate is the last that landed, and one the engine did not time says
/// nothing.
#[test]
fn the_copy_rate_is_the_last_timed_copy() {
    let mut r = cachetail::Rate::default();
    assert_eq!(r.estimate_ms(100), None);
    r.landed(1000, 0.0);
    assert_eq!(r.estimate_ms(100), None, "an untimed copy");
    r.landed(1000, 10.0);
    assert_eq!(r.estimate_ms(500), Some(5.0));
    r.landed(1000, 0.0);
    assert_eq!(
        r.estimate_ms(500),
        Some(5.0),
        "an untimed copy keeps the last"
    );
}

// ---- the seal -------------------------------------------------------------

/// Items over a cached prefix: the first copy is taken (no history), the
/// rest are not, and no request waits for one. With the rule off every item
/// copies and the next waits.
#[test]
fn a_bulk_tail_over_a_cached_prefix_is_not_sealed() {
    let mut on = Rig::new(TAIL);
    let mut off = Rig::new(0);
    for rig in [&mut on, &mut off] {
        rig.serve(0, &item(1, 0, ITEM));
        tick(MS);
        idle();
        let a = rig.serve(0, &item(1, 1, ITEM));
        tick(MS);
        let b = rig.serve(0, &item(1, 2, ITEM));
        assert_eq!(a.timings.cache_n, PREFIX, "the prefix, from the slot");
        assert_eq!(b.timings.cache_n, PREFIX);
        rig.sound();
    }
    assert_eq!(on.stats.begun.load(SeqCst), 1, "only the first item's copy");
    assert_eq!(on.slot.snapshots_skipped(), 2);
    assert_eq!(on.skips().len(), 2);
    assert_eq!(
        on.waited(),
        [0.0],
        "its copy landed unwaited: {:?}",
        on.notes
    );
    assert_eq!(off.stats.begun.load(SeqCst), 3, "a copy at each end");
    assert_eq!(off.slot.snapshots_skipped(), 0);
    assert!(
        off.waited().iter().any(|&w| w > 0.0),
        "the third item waited for the second's copy: {:?}",
        off.waited()
    );
}

/// The skip says what it did on one line, and counts.
#[test]
fn a_skip_prints_one_line_and_counts() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(2, 0, ITEM));
    tick(MS);
    r.serve(0, &item(2, 1, ITEM));
    let skips = r.skips();
    assert_eq!(skips.len(), 1, "{skips:?}");
    let why = &skips[0];
    assert!(
        why.starts_with("tail=") && why.contains("limit=512 at=seal gap_ms=1.0 copy_est_ms="),
        "{why}"
    );
    assert!(!why.contains('\n'));
    assert_eq!(r.slot.snapshots_skipped(), 1);
    let line = r
        .notes
        .lock()
        .expect("notes")
        .iter()
        .find(|n| matches!(n, CacheNote::Skip { why, .. } if why.starts_with("tail=")))
        .map(ToString::to_string)
        .expect("the skip's note");
    assert!(line.starts_with("cache skip positions="), "{line}");
    assert_eq!(line.lines().count(), 1, "{line}");
    r.sound();
}

/// A state whose tail is one row past the bound is copied, and at the bound
/// is not: the same item, the bound moved by one.
#[test]
fn the_bound_is_in_rows_and_at_the_bound_is_skipped() {
    let mut probe = Rig::new(0);
    probe.serve(0, &item(3, 0, ITEM));
    tick(MS);
    probe.serve(0, &item(3, 1, ITEM));
    let held = probe.slot.held_of(0).clone();
    let rows = probe.slot.cache.lost_tail(&held).rows;
    assert!(
        (ITEM..ITEM + 9).contains(&rows),
        "the item and what it said: {rows}"
    );
    for (bound, copies) in [(rows, 1), (rows - 1, 2)] {
        let mut r = Rig::new(bound);
        r.serve(0, &item(3, 0, ITEM));
        tick(MS);
        r.serve(0, &item(3, 1, ITEM));
        assert_eq!(r.copies(), copies, "the bound {bound} of a tail of {rows}");
        r.sound();
    }
}

/// Items that arrive after the copy would have landed are copied, as they
/// were: the gap decides, with the test's clock past the copy's length.
#[test]
fn a_long_gap_still_seals() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(4, 0, ITEM));
    for i in 1..=6 {
        tick(Duration::from_millis(500));
        r.serve(0, &item(4, i, ITEM));
    }
    assert_eq!(r.copies(), 7, "a copy at each end");
    assert_eq!(r.slot.snapshots_skipped(), 0);
    r.sound();
}

/// A request queued at the seal arrives at once: the long gaps before it do
/// not keep the copy.
#[test]
fn a_queued_request_arrives_at_once() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(5, 0, ITEM));
    for i in 1..=2 {
        tick(Duration::from_millis(500));
        r.serve(0, &item(5, i, ITEM));
    }
    assert_eq!(r.copies(), 3);
    tick(Duration::from_millis(500));
    r.slot.select(0).expect("a select");
    outcome(&mut r.slot, &item(5, 3, ITEM));
    r.slot.set_queued(1);
    r.slot.seal(0).expect("a seal");
    assert_eq!(r.copies(), 3, "a request waits: no copy");
    assert_eq!(r.slot.snapshots_skipped(), 1);
    r.sound();
}

/// A state under the floor is copied whatever its tail.
#[test]
fn a_short_state_is_always_copied() {
    let mut r = Rig::new(TAIL);
    let short = |i: usize| {
        let mut v = ids(6, 2 * STRIDE);
        v.push(206 + i as u32);
        v.extend(ids(60 + i as u64, ITEM));
        v
    };
    r.serve(0, &short(0));
    tick(MS);
    r.serve(0, &short(1));
    tick(MS);
    r.serve(0, &short(2));
    assert_eq!(r.copies(), 3);
    assert_eq!(r.slot.snapshots_skipped(), 0);
}

/// 100 bulk items: the rule does not flap. After the first copy it copies
/// at most once more, and every item is either copied or skipped and counted.
#[test]
fn the_predicate_does_not_flap() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(7, 0, ITEM));
    for i in 1..=100 {
        tick(MS);
        let o = r.serve(0, &item(7, i, ITEM));
        assert_eq!(o.timings.cache_n, PREFIX, "item {i}");
    }
    let begun = r.stats.begun.load(SeqCst);
    assert!(
        begun <= 2,
        "{begun} copies in 101 items: the predicate flaps"
    );
    assert_eq!(
        r.slot.snapshots_skipped() as usize + begun,
        101,
        "each item copied or skipped"
    );
    assert_eq!(r.skips().len() as u64, r.slot.snapshots_skipped());
    r.sound();
}

/// A state that holds `n` positions and `bytes` bytes and nothing else the
/// cache could tell from it: what another conversation leaves.
struct Blob {
    n: usize,
    bytes: u64,
}

impl Saved for Blob {
    fn n_tokens(&self) -> usize {
        self.n
    }
    fn n_bytes(&self) -> u64 {
        self.bytes
    }
    fn keepable(&self, n: usize) -> usize {
        n.min(self.n)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The covering state is made the most recent by a skip: with a second
/// conversation's state in the cache and a third pressing the budget, the
/// state the bulk job keeps in use survives and the other leaves. Two slots,
/// so no take refreshes it on the way.
#[test]
fn a_skip_refreshes_the_covering_entry() {
    let state = 16 + 4 * (PREFIX + ITEM + 8) as u64;
    // Room for two states and not three.
    let mut r = Rig::with(2, TAIL, false, 2 * state + state / 2);
    r.serve(0, &item(8, 0, ITEM));
    tick(MS);
    idle();
    r.serve(1, &ids(81, PREFIX + ITEM));
    idle();
    tick(MS);
    let before: Vec<u64> = r.slot.cache_states().2.iter().map(|l| l.id).collect();
    assert_eq!(before.len(), 2, "the bulk job's state and the other's");
    r.serve(0, &item(8, 1, ITEM));
    assert!(r.slot.snapshots_skipped() >= 1, "{:?}", r.skips());
    let after: Vec<u64> = r.slot.cache_states().2.iter().map(|l| l.id).collect();
    assert_eq!(
        after,
        [before[1], before[0]],
        "the covering state, which was the older, is now the most recent"
    );
    // A third conversation's state does not fit beside both: the oldest
    // leaves, which is no longer the bulk job's.
    r.slot.seed_cache(
        Held::from(ids(99, PREFIX)),
        Arc::new(Blob {
            n: PREFIX,
            bytes: state,
        }),
    );
    let kept: Vec<u64> = r.slot.cache_states().2.iter().map(|l| l.id).collect();
    assert!(
        kept.contains(&before[0]),
        "the bulk prefix's state left: {kept:?}"
    );
    assert!(
        !kept.contains(&before[1]),
        "the other conversation's stayed: {kept:?}"
    );
    r.sound();
}

/// A pinned state that covers the rest is left as it is by a skip: it never
/// ages, and its place in the listing is not moved. Two slots, so no take
/// refreshes it on the way.
#[test]
fn a_pinned_covering_entry_is_unaffected() {
    let mut r = Rig::with(2, TAIL, false, 1 << 26);
    r.serve(0, &item(9, 0, ITEM));
    idle();
    let held = r.slot.held_of(0).clone();
    let state = r.slot.engine.snapshot().expect("a snapshot");
    r.slot
        .keep_named(
            held,
            state,
            Naming {
                name: "bulk".to_owned(),
                parent: None,
                overwrite: false,
            },
            0.0,
            true,
        )
        .expect("a named cache");
    r.serve(1, &ids(91, PREFIX + ITEM));
    idle();
    let listed = |r: &Rig| -> Vec<(u64, bool)> {
        r.slot
            .cache_states()
            .2
            .iter()
            .map(|l| (l.id, l.pinned))
            .collect()
    };
    let before = listed(&r);
    let at = before.iter().position(|e| e.1).expect("a pin");
    let pinned_at = r.slot.cache.stamp(at);
    tick(MS);
    r.serve(0, &item(9, 1, ITEM));
    assert!(r.slot.snapshots_skipped() >= 1, "{:?}", r.skips());
    assert_eq!(listed(&r), before, "the pinned state stays where it was");
    assert_eq!(
        r.slot.cache.stamp(at),
        pinned_at,
        "its clock is not touched"
    );
    r.sound();
}

/// The covering state leaves (cleared, evicted): the next end has nothing the
/// cache restores and copies.
#[test]
fn an_evicted_cover_is_copied_again() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(10, 0, ITEM));
    for i in 1..=3 {
        tick(MS);
        r.serve(0, &item(10, i, ITEM));
    }
    assert_eq!(r.stats.begun.load(SeqCst), 1);
    assert_eq!(r.slot.snapshots_skipped(), 3);
    idle();
    let gone = r
        .slot
        .clear_cache(crate::promptcache::Which::Everything)
        .expect("a clear");
    assert_eq!(gone.dropped.len(), 1);
    tick(MS);
    r.serve(0, &item(10, 4, ITEM));
    assert_eq!(r.stats.begun.load(SeqCst), 2, "the cover is gone: copied");
    tick(MS);
    r.serve(0, &item(10, 5, ITEM));
    assert_eq!(r.stats.begun.load(SeqCst), 2, "and covers again");
    r.sound();
}

// ---- the request path -----------------------------------------------------

/// With several slots the next conversation that cuts a slot saves its state
/// on the request path; the rule asks the same question there, so a bulk job
/// on a server that takes no snapshot off the path takes at most the one that
/// establishes the cover.
#[test]
fn the_request_path_save_asks_the_same_question() {
    let mut on = Rig::with(2, TAIL, true, 1 << 26);
    let mut off = Rig::with(2, 0, true, 1 << 26);
    for rig in [&mut on, &mut off] {
        for i in 0..12 {
            tick(MS);
            let o = rig.serve(0, &item(11, i, ITEM));
            if i > 0 {
                assert_eq!(o.timings.cache_n, PREFIX, "item {i}");
            }
        }
        rig.sound();
    }
    let (n_on, n_off) = (
        on.stats.sync_snapshots.load(SeqCst),
        off.stats.sync_snapshots.load(SeqCst),
    );
    assert!(n_on <= 1, "{n_on} snapshots on the path under the rule");
    assert_eq!(n_off, 11, "one for each item the next one cuts");
    assert_eq!(on.slot.snapshots_skipped(), 10);
    assert!(
        on.skips().iter().all(|w| w.contains("at=save_held")),
        "{:?}",
        on.skips()
    );
    assert_eq!(on.stats.begun.load(SeqCst), 0, "a seat with no copy stream");
}

/// A state a swap lets go of goes to the cache as a state is saved, and the
/// rule asks there too.
#[test]
fn an_offered_state_is_asked_the_same_question() {
    for (tail, kept) in [(TAIL, 1), (0, 2)] {
        let mut r = Rig::new(tail);
        r.serve(0, &item(12, 0, ITEM));
        idle();
        tick(MS);
        r.serve(0, &item(12, 1, ITEM));
        idle();
        r.slot.select(0).expect("a select");
        r.slot.refresh().expect("the landed copies settled");
        let state = r.slot.engine.snapshot().expect("a snapshot");
        r.slot.offer(0, state, true);
        let entries = r.slot.cache_states().2.len();
        // Without the rule every item's state is one the cache keeps all of
        // only once it is newer: the one the first item left, and the offer.
        assert_eq!(entries, kept, "tail {tail}: {:?}", r.slot.cache_states().2);
    }
}

// ---- what a request reuses --------------------------------------------------

/// The same requests under the bound and without it reuse the same rows and
/// give the same ids, but one: the conversation that comes back to the state
/// the rule did not copy re-reads its short tail, and exactly that.
#[test]
fn a_skip_never_changes_what_a_request_reuses() {
    struct Seen {
        cache_n: Vec<usize>,
        tokens: Vec<Vec<u32>>,
        lens: Vec<usize>,
    }
    let run = |tail: usize| -> (Seen, Rig) {
        let mut r = Rig::new(tail);
        let mut seen = Seen {
            cache_n: Vec::new(),
            tokens: Vec::new(),
            lens: Vec::new(),
        };
        let mut serve = |r: &mut Rig, v: &[u32]| {
            tick(MS);
            let o = r.serve(0, v);
            seen.cache_n.push(o.timings.cache_n);
            seen.tokens.push(o.tokens.clone());
            seen.lens.push(v.len());
            o
        };
        let mut last = Vec::new();
        for i in 0..6 {
            let v = item(13, i, ITEM);
            let o = serve(&mut r, &v);
            last = [v, o.tokens].concat();
        }
        // Another conversation takes the slot.
        let first = ids(130, PREFIX + ITEM);
        let other = serve(&mut r, &first);
        // The bulk job's next item: the slot restores the prefix from the cache.
        serve(&mut r, &item(13, 6, ITEM));
        // The bulk job's fifth item continues: all its rows, which the cache
        // holds only if the state was copied.
        let mut cont = last;
        cont.extend(ids(131, 40));
        serve(&mut r, &cont);
        // So does the other conversation, whose state had nothing to be
        // skipped for: the cache held none of it.
        let mut back = [first, other.tokens].concat();
        back.extend(ids(132, 40));
        serve(&mut r, &back);
        r.sound();
        (seen, r)
    };
    let (on, r_on) = run(TAIL);
    let (off, _) = run(0);
    assert_eq!(on.tokens, off.tokens, "the ids differ");
    let mut differ = Vec::new();
    for (i, (a, b)) in on.cache_n.iter().zip(&off.cache_n).enumerate() {
        if a != b {
            differ.push((i, *a, *b));
        }
    }
    let fifth = on.cache_n.len() - 2;
    assert_eq!(
        differ.len(),
        1,
        "only the request that continues: {differ:?}"
    );
    let (i, a, b) = differ[0];
    assert_eq!(i, fifth);
    assert_eq!(
        b,
        on.lens[fifth] - 40 - 1,
        "off: every row but the new ones"
    );
    let back = on.cache_n.len() - 1;
    assert_eq!(
        on.cache_n[back],
        on.lens[back] - 40 - 1,
        "the other conversation comes back whole, rule or no"
    );
    assert!(a < b, "on: the state was not copied");
    assert_eq!(a, PREFIX, "on: the cache restores the prefix");
    let reread = b - a;
    assert!(
        reread <= TAIL,
        "{reread} rows re-read, over the bound {TAIL}"
    );
    assert!(r_on.slot.snapshots_skipped() >= 5);
}

// ---- traffic ---------------------------------------------------------------

/// What a tape cost: copies, rows prefilled and the ids it answered.
#[derive(Debug, PartialEq)]
struct Tape {
    copies: usize,
    skipped: u64,
    prefilled: usize,
    tokens: Vec<Vec<u32>>,
}

/// A conversation: a prompt that grows by its replies and its user turns.
struct Chat {
    ids: Vec<u32>,
    seed: u64,
}

impl Chat {
    fn new(seed: u64, rows: usize) -> Chat {
        Chat {
            ids: ids(seed, rows),
            seed,
        }
    }

    /// The prompt of the next turn: the last reply and `user` new rows.
    fn turn(&mut self, reply: &[u32], user: usize) -> Vec<u32> {
        self.ids.extend_from_slice(reply);
        self.seed += 1000;
        self.ids.extend(ids(self.seed, user));
        self.ids.clone()
    }
}

/// `turns` rounds over `chats`, each a turn of each in order, `gap` between
/// the end of a request and the next arrival, `user` rows a turn.
fn tape(
    tail: usize,
    slots: usize,
    chats: &mut [Chat],
    turns: usize,
    gap: Duration,
    user: usize,
) -> Tape {
    let mut r = Rig::with(slots, tail, false, 1 << 28);
    let mut t = Tape {
        copies: 0,
        skipped: 0,
        prefilled: 0,
        tokens: Vec::new(),
    };
    let mut replies: Vec<Vec<u32>> = vec![Vec::new(); chats.len()];
    for turn in 0..turns {
        for (c, chat) in chats.iter_mut().enumerate() {
            tick(gap);
            let prompt = if turn == 0 {
                chat.ids.clone()
            } else {
                chat.turn(&replies[c], user)
            };
            let o = r.serve(c % slots, &prompt);
            t.prefilled += prompt.len() - o.timings.cache_n;
            replies[c] = o.tokens.clone();
            t.tokens.push(o.tokens);
        }
    }
    r.sound();
    t.copies = r.copies();
    t.skipped = r.slot.snapshots_skipped();
    t
}

/// What the rule does to chat-shaped traffic, in a table; and the cases the
/// design says cannot get worse do not: a human's gaps, and tails past the
/// bound, copy and re-read what they always did.
#[test]
fn the_rule_leaves_chat_shaped_traffic_where_it_was() {
    let human = Duration::from_secs(3);
    let tight = MS;
    let rows = PREFIX + 52;
    let cases: [(&str, usize, usize, usize, Duration, usize); 6] = [
        ("one chat, human gaps, 300-row turns", 1, 1, 8, human, 300),
        ("one chat, tight gaps, 300-row turns", 1, 1, 8, tight, 300),
        (
            "two chats alternating, tight, 300-row turns",
            2,
            1,
            4,
            tight,
            300,
        ),
        (
            "two chats alternating, long gaps, 300-row turns",
            2,
            1,
            4,
            human,
            300,
        ),
        ("agent, 2000-row tool turns, tight", 1, 1, 6, tight, 2000),
        (
            "two slots, two chats, tight, 300-row turns",
            2,
            2,
            4,
            tight,
            300,
        ),
    ];
    eprintln!(
        "{:<48} {:>8} {:>8} {:>10} {:>10} {:>8}",
        "traffic (lever 512 against 0)", "copies", "(off)", "prefilled", "(off)", "skipped"
    );
    let mut got = Vec::new();
    for (name, chats, slots, turns, gap, user) in cases {
        let mk = || -> Vec<Chat> {
            (0..chats)
                .map(|c| Chat::new(500 + c as u64, rows))
                .collect()
        };
        let on = tape(TAIL, slots, &mut mk(), turns, gap, user);
        let off = tape(0, slots, &mut mk(), turns, gap, user);
        eprintln!(
            "{name:<48} {:>8} {:>8} {:>10} {:>10} {:>8}",
            on.copies, off.copies, on.prefilled, off.prefilled, on.skipped
        );
        assert_eq!(on.tokens, off.tokens, "{name}: the ids differ");
        got.push((name, on, off, chats * turns));
    }
    let by = |name: &str| got.iter().find(|g| g.0 == name).expect("a case");
    // Cannot get worse: copies and rows read are what they were.
    for name in [
        "one chat, human gaps, 300-row turns",
        "two chats alternating, long gaps, 300-row turns",
        "agent, 2000-row tool turns, tight",
    ] {
        let (_, on, off, _) = by(name);
        assert_eq!(
            (on.copies, on.prefilled, on.skipped),
            (off.copies, off.prefilled, 0),
            "{name}"
        );
    }
    // A chat that keeps its slot reads nothing the cache would have saved it.
    let (_, on, off, _) = by("one chat, tight gaps, 300-row turns");
    assert_eq!(on.prefilled, off.prefilled);
    assert!(on.copies < off.copies, "{on:?} {off:?}");
    // Alternating tails of 300 rows: fewer copies, and every return re-reads
    // at most the bound more than it did.
    for name in [
        "two chats alternating, tight, 300-row turns",
        "two slots, two chats, tight, 300-row turns",
    ] {
        let (_, on, off, requests) = by(name);
        assert!(on.copies < off.copies, "{name}: {on:?} {off:?}");
        assert!(on.prefilled >= off.prefilled, "{name}");
        assert!(
            on.prefilled - off.prefilled <= TAIL * requests,
            "{name}: {} rows more over {requests} returns",
            on.prefilled - off.prefilled
        );
    }
}
