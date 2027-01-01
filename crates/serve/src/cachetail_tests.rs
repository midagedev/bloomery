//! The tail rule ([`super::cachetail`], `Slot::seal`, `Slot::save_held`,
//! `Slot::offer`) on the mock engine under async snapshots and under
//! request-path snapshots, with the keep rule of a hybrid state: a position
//! is kept whole at a state's end, and otherwise at the checkpoint below it,
//! every [`STRIDE`] positions. A bulk job is then one long prefix, which is a
//! checkpoint, and short items over it, each of which leaves a state that the
//! cache restores all but the item's rows of.
//!
//! Time is the test's: the arrivals' gaps are read off a clock the test moves
//! ([`tick`]), and a copy runs until the test lands it ([`Rig::land`]) or a
//! request waits for it.

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vision::{GridPlan, Patches};

use super::cachetail::{self, Ask, Wait};
use super::{Gen, GenParams, Outcome, Slot, Timings, generate, sampler_of};
use crate::engine::{
    CacheNote, Engine, EngineError, Landed, Pending, SamplingParams, Saved, StateError, Tokenizer,
};
use crate::media::{Held, ImageKey, MediaFeed, Prepared};
use crate::mock::{IMAGE_ID, MockEngine, SaveStats};
use crate::promptcache::Naming;
use crate::reasoning::{ThinkEntry, ThinkTags};
use crate::sampling;

/// The positions between a hybrid state's checkpoints.
const STRIDE: usize = 256;

/// The shared prefix of a bulk job: a checkpoint, over the rule's floor.
const PREFIX: usize = 33 * STRIDE;

/// The rows of one item.
const ITEM: usize = 200;

/// What the mock's copy takes: the time it says it cost, and the time a
/// request that waits for it is held.
const COPY: Duration = Duration::from_millis(20);

/// The bound the rule has when its lever is unset.
const TAIL: usize = cachetail::DEFAULT_TAIL;

/// What a row of prompt costs in the tests that pin it, ms: about the marginal
/// cost of a row at 9k positions on the item ladder (55 to 65 us a row,
/// `cache046/bulkdesign` section 1, derived), not the mock's own time.
const PER_ROW: f64 = 0.05;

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
    /// A test sets it: the engine cannot size a snapshot before it takes it.
    unsized_snapshots: Arc<AtomicBool>,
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
    fn prefill_media(&mut self, ids: &[u32], media: &[MediaFeed]) -> Result<(), EngineError> {
        self.inner.prefill_media(ids, media)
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
        if self.unsized_snapshots.load(SeqCst) {
            return Ok(None);
        }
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
        let wrapped = Pending::new(Hybrid::wrap(p.state()), Arc::clone(p.flight()));
        Ok(match p.front(usize::MAX) {
            Some((from, front)) => wrapped.with_front(from, Arc::clone(front.flight())),
            None => wrapped,
        })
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
    unsized_snapshots: Arc<AtomicBool>,
}

impl Rig {
    /// `slots` slots, the tail rule's bound `tail`, copies of [`COPY`], a cache
    /// of `cache_ram` bytes and a prompt that costs [`PER_ROW`] a row.
    fn with(slots: usize, tail: usize, sync: bool, cache_ram: u64) -> Rig {
        Rig::build(slots, tail, sync, cache_ram, false).prompt(Some(PER_ROW))
    }

    /// [`Rig::with`], the mock taking images.
    fn build(slots: usize, tail: usize, sync: bool, cache_ram: u64, media: bool) -> Rig {
        Rig::of((slots, tail, sync, cache_ram), media, None)
    }

    /// One slot, async snapshots whose first `front` a turn that goes on waits
    /// for alone, a cache that holds many states.
    fn fronted(tail: usize, front: Duration) -> Rig {
        let parts = Some((front, COPY));
        Rig::of((1, tail, false, 1 << 26), false, parts).prompt(Some(PER_ROW))
    }

    /// `parts`: how long a copy's front takes, and the slot's rows with it.
    fn of(
        (slots, tail, sync, cache_ram): (usize, usize, bool, u64),
        media: bool,
        parts: Option<(Duration, Duration)>,
    ) -> Rig {
        MOVED.set(Duration::ZERO);
        let mock = MockEngine::new(32768)
            .with_slots(slots)
            .with_cache_ram(cache_ram);
        let mock = if media { mock.with_media().0 } else { mock };
        let (mock, stats) = mock.with_async_snapshots(COPY);
        let mock = match parts {
            Some((front, rows)) => mock.with_front(front, 2 * ITEM).with_rows_first(rows),
            None => mock,
        };
        let notes = Arc::new(Mutex::new(Vec::new()));
        let unsized_snapshots = Arc::new(AtomicBool::new(false));
        let engine = Hybrid {
            inner: mock,
            notes: Arc::clone(&notes),
            sync,
            unsized_snapshots: Arc::clone(&unsized_snapshots),
        };
        let slot = Slot::with_slots(Box::new(engine), slots)
            .with_cache_tail(tail)
            .with_gap_clock(clock);
        Rig {
            slot,
            stats,
            notes,
            unsized_snapshots,
        }
    }

    /// One slot, async snapshots, a cache that holds many states.
    fn new(tail: usize) -> Rig {
        Rig::with(1, tail, false, 1 << 26)
    }

    /// The rig whose prompt costs `ms_per_row` a row, `None`: not measured.
    fn prompt(mut self, ms_per_row: Option<f64>) -> Rig {
        self.slot = self.slot.with_prompt_rate(ms_per_row);
        self
    }

    /// The rig whose cache drops a state idle for `ttl`.
    fn ttl(mut self, ttl: Duration) -> Rig {
        self.slot = self.slot.with_cache_ttl(Some(ttl));
        self
    }

    /// One request on `slot` and its end as the worker books it.
    fn serve(&mut self, slot: usize, ids: &[u32]) -> Outcome {
        self.slot.select(slot).expect("a select");
        let o = outcome(&mut self.slot, ids);
        self.slot.seal(slot).expect("a seal");
        o
    }

    /// [`Rig::serve`] of a request with an image.
    fn serve_media(&mut self, slot: usize, req: &(Held, Vec<MediaFeed>)) -> Outcome {
        self.slot.select(slot).expect("a select");
        let o = outcome_held(&mut self.slot, &req.0, &req.1);
        self.slot.seal(slot).expect("a seal");
        o
    }

    /// The copies begun so far have landed, as a request that comes much
    /// later would find them.
    fn land(&self) {
        self.stats.land_copies();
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

/// The greedy request of at most 8 tokens the tests send.
fn params() -> GenParams {
    GenParams {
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

/// One greedy request of at most 8 tokens.
fn outcome(slot: &mut Slot, ids: &[u32]) -> Outcome {
    let factory = sampling::reference_factory();
    let mut tim = Timings::default();
    generate(
        slot,
        &factory,
        ids,
        &params(),
        &mut |_| Ok(()),
        &mut |_| {},
        &mut tim,
    )
    .expect("a generation")
}

/// [`outcome`] of a prompt that carries images.
fn outcome_held(slot: &mut Slot, held: &Held, feeds: &[MediaFeed]) -> Outcome {
    let p = params();
    let factory = sampling::reference_factory();
    let sampler = sampler_of(&factory, &p).expect("the reference refuses none");
    let mut g = Gen::new(slot, sampler, held.len(), &p);
    g.run(slot, held, feeds, &p, None, &mut |_| Ok(()), &mut |_| {})
        .expect("a generation")
}

const MS: Duration = Duration::from_millis(1);

// ---- the decision, on numbers --------------------------------------------

/// The state of `held` positions, `rows` of them lost, asked about with `wait`.
fn ask(tail: usize, held: usize, rows: usize, wait: Option<Wait>) -> Ask {
    Ask {
        tail,
        held,
        rows,
        media: false,
        wait,
        from_named: false,
    }
}

/// A copy of `copy_est_ms` that runs off the request path, the next request
/// predicted `gap_ms` after the end, against a read of `reread_ms`.
fn off_path(gap_ms: f64, copy_est_ms: f64, reread_ms: f64) -> Option<Wait> {
    Some(Wait {
        gap_ms: Some(gap_ms),
        copy_est_ms,
        reread_ms,
    })
}

/// A copy of `copy_est_ms` the request waits for whole.
fn on_path(copy_est_ms: f64, reread_ms: f64) -> Option<Wait> {
    Some(Wait {
        gap_ms: None,
        copy_est_ms,
        reread_ms,
    })
}

/// The rows at the bound are skipped and one more is copied; the floor is
/// the state's length, and a bound of 0 is today's behaviour.
#[test]
fn a_tail_over_the_bound_is_copied_and_at_the_bound_is_not() {
    let held = cachetail::FLOOR + 1000;
    let w = on_path(60.0, 10.0);
    assert!(cachetail::skips(&ask(TAIL, held, TAIL, w)), "at the bound");
    assert!(!cachetail::skips(&ask(TAIL, held, TAIL + 1, w)), "one over");
    assert!(
        cachetail::skips(&ask(cachetail::FLOOR, held, cachetail::FLOOR, w)),
        "the bound is a lever, not 512"
    );
    assert!(!cachetail::skips(&ask(0, held, 0, w)), "0 is off");
    assert!(
        !cachetail::skips(&ask(TAIL, cachetail::FLOOR - 1, 1, w)),
        "a state under the floor is copied"
    );
    assert!(
        cachetail::skips(&ask(TAIL, cachetail::FLOOR, 1, w)),
        "a state at the floor is not"
    );
}

/// The wait a skip avoids must be more than the margin times the read it
/// risks, for a copy off the request path (`copy - gap`) and for one the
/// request waits for whole (`copy`); a gap at or past the copy avoids nothing,
/// and a term unknown copies.
#[test]
fn a_skip_must_avoid_more_wait_than_the_read_it_risks() {
    let held = cachetail::FLOOR + 1000;
    let skips = |w| cachetail::skips(&ask(TAIL, held, 100, w));
    // The review's alternating chats: a copy of 20 ms, the next request 18 ms
    // after, 100 rows to read at 0.05 ms a row: 2 ms avoided for 5 ms risked.
    assert!(!skips(off_path(18.0, 20.0, 5.0)), "2 ms for 5 ms");
    assert!(skips(off_path(1.0, 60.0, 5.0)), "59 ms for 5 ms");
    assert!(skips(off_path(0.0, 60.0, 5.0)), "queued");
    assert!(!skips(off_path(60.0, 60.0, 0.0)), "at the copy: nothing");
    assert!(!skips(off_path(500.0, 60.0, 0.0)), "long gap");
    // The line is the margin: 60 ms against 60 / 1.1 of read.
    let line = 60.0 / cachetail::MARGIN;
    assert!(!skips(on_path(60.0, line)), "on the line is not past it");
    assert!(skips(on_path(60.0, line - 0.01)), "just under it");
    assert!(
        !skips(on_path(60.0, 61.0)),
        "the read costs more than the copy"
    );
    assert!(!skips(None), "no copy rate, gap or prompt rate: copied");
}

/// The bulk shape the item ladder measured (`cache046/bulkdesign` F3A, one RTX
/// 5090, Qwen4-35B-A3B UD-Q4_K_XL): a 256-row item whose state loses 260 rows
/// over a cached prefix. At 9,221 positions a copy took 61.0 ms, the next
/// request came 1.6 ms after the end and the item's prompt took 49.36 ms; at
/// 132,101 the copy took 206.4 ms, the request 13.4 ms after, the prompt 58.28
/// ms. Both skip, at 9k by 1.18 against the 1.1 margin, at 132k by 3.3 (the
/// ratios are derived).
#[test]
fn the_measured_bulk_items_are_skipped() {
    let held = 9_221 + 256;
    let rows = 260;
    let reread = |prompt_ms: f64| rows as f64 * prompt_ms / 256.0;
    let skips = |w| cachetail::skips(&ask(TAIL, held, rows, w));
    assert!(
        skips(off_path(1.6, 61.0, reread(49.36))),
        "9k, off the path"
    );
    assert!(skips(on_path(61.0, reread(49.36))), "9k, on the path");
    assert!(
        skips(off_path(13.4, 206.4, reread(58.28))),
        "132k, off the path"
    );
    assert!(skips(on_path(206.4, reread(58.28))), "132k, on the path");
    // And the margin is what the 9k cell has to spare: a prompt a tenth
    // dearer than measured is copied, which is the rule erring toward the copy.
    assert!(
        !skips(off_path(1.6, 61.0, reread(49.36 * 1.1))),
        "9k with a read 10 % dearer"
    );
}

/// A tail that holds an image span is never skipped: its read runs the image
/// encoder, which a count of rows does not show.
#[test]
fn a_tail_with_an_image_is_never_skipped() {
    let held = cachetail::FLOOR + 1000;
    let mut a = ask(TAIL, held, 100, on_path(60.0, 1.0));
    assert!(cachetail::skips(&a));
    a.media = true;
    assert!(!cachetail::skips(&a));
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

/// The predicted gap is the median of the last three, so one long pause among
/// short gaps cannot move it and two can; with two known the longer, with none
/// unknown, and 0 with a request queued.
#[test]
fn the_predicted_gap_is_the_median_of_the_last_three_and_zero_when_queued() {
    let ms = Duration::from_millis;
    let mut g = cachetail::Gap::default();
    assert_eq!(g.predicted_ms(0), None, "no history");
    assert_eq!(g.predicted_ms(1), Some(0.0), "a queued request needs none");
    g.add(ms(8));
    assert_eq!(g.predicted_ms(0), Some(8.0), "one known");
    g.add(ms(4));
    assert_eq!(g.predicted_ms(0), Some(8.0), "two known: the longer");
    g.add(ms(2));
    assert_eq!(g.predicted_ms(0), Some(4.0), "the median of 8, 4, 2");
    g.add(ms(1));
    g.add(ms(1));
    assert_eq!(g.predicted_ms(0), Some(1.0), "the last three: 2, 1, 1");
    g.add(ms(5000));
    assert_eq!(g.predicted_ms(0), Some(1.0), "one long pause: not a trend");
    g.add(ms(5000));
    assert_eq!(g.predicted_ms(0), Some(5000.0), "two are");
    let t = Instant::now();
    g.ended(t);
    g.arrived(t + ms(3));
    assert_eq!(
        g.predicted_ms(0),
        Some(5000.0),
        "the last three: 5000, 5000, 3"
    );
    g.arrived(t + ms(9000));
    assert_eq!(
        g.predicted_ms(0),
        Some(5000.0),
        "an arrival with no end adds nothing"
    );
}

/// A copy's rate is the last copy timed, one the engine did not time says
/// nothing, and a rate [`cachetail::STALE`] skips old is not trusted: the
/// state is copied once and the rate read again.
#[test]
fn the_copy_rate_is_the_last_timed_copy_and_goes_stale() {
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
    for _ in 0..cachetail::STALE - 1 {
        r.skipped();
    }
    assert_eq!(r.estimate_ms(500), Some(5.0), "one skip short of stale");
    r.skipped();
    assert_eq!(r.estimate_ms(500), None, "stale");
    r.landed(1000, 20.0);
    assert_eq!(
        r.estimate_ms(500),
        Some(10.0),
        "a copy that landed renews it"
    );
}

/// A copy on a request's path and one on the copy stream keep a request waiting
/// for different parts of it: each renews the rate of its own wait, a landing
/// beside the requests both, and each ages by itself.
#[test]
fn a_copy_on_the_path_says_nothing_of_the_wait_beside_it() {
    let beside = |copy_ms, slot_ms| Landed {
        copy_ms,
        slot_ms,
        front_ms: None,
        calls: 1,
        alloc_ms: 0.0,
    };
    let mut r = cachetail::Rate::default();
    r.landed(1000, 10.0);
    assert_eq!(r.wait_ms(1000, false), Some(10.0), "none ran beside yet");
    r.landed_beside(1000, &beside(8.0, 2.0));
    assert_eq!(
        (r.estimate_ms(1000), r.wait_ms(1000, false)),
        (Some(8.0), Some(2.0))
    );
    r.landed(1000, 40.0);
    assert_eq!(
        (r.estimate_ms(1000), r.wait_ms(1000, false)),
        (Some(40.0), Some(2.0)),
        "a slow copy on the path"
    );
    for _ in 0..cachetail::STALE {
        r.skipped();
    }
    r.landed(1000, 40.0);
    assert_eq!(
        (r.estimate_ms(1000), r.wait_ms(1000, false)),
        (Some(40.0), None),
        "the wait beside is read again by a copy there"
    );
}

/// The prompt rate is the time over the rows of the last calls of at least
/// [`cachetail::MIN_ROWS`] rows; a short call says nothing, and none measured
/// is none.
#[test]
fn the_prompt_rate_is_the_last_calls_time_over_their_rows() {
    let near = |p: &cachetail::PromptRate, want: f64| {
        let got = p.ms_per_row().expect("a rate");
        assert!((got - want).abs() < 1e-9, "{got} against {want}");
    };
    let mut p = cachetail::PromptRate::default();
    assert_eq!(p.ms_per_row(), None, "none measured");
    p.observe(cachetail::MIN_ROWS - 1, 100.0);
    assert_eq!(p.ms_per_row(), None, "a short call says nothing");
    p.observe(100, 10.0);
    p.observe(300, 50.0);
    near(&p, 0.15); // 60 ms over 400 rows
    for _ in 0..8 {
        p.observe(256, 51.2);
    }
    near(&p, 0.2); // only the last eight are read
    p.observe(256, 0.0);
    p.observe(256, f64::NAN);
    near(&p, 0.2); // a call with no time says nothing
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
        rig.land();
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
    let waited = off.waited();
    assert!(
        matches!(waited[..], [first, second] if first == 0.0 && second > 0.0),
        "the second item found the first's copy landed, the third waited for the second's: {waited:?}"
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
        why.starts_with("tail=")
            && why.contains("limit=512 at=seal avoided_ms=19.0 reread_ms=")
            && why.contains(" copy_est_ms=20.0 gap_ms=1.0:"),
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
    r.land();
    r.serve(1, &ids(81, PREFIX + ITEM));
    r.land();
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
    r.land();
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
    r.land();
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
    r.land();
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

/// A copy the request waits for whole is taken when the rows it would save
/// cost more to read than the copy does to wait for: the rows alone do not
/// decide.
#[test]
fn a_copy_the_request_waits_for_is_taken_when_the_read_costs_more() {
    // A row costs 1 ms: some 200 rows are 200 ms against a copy of 20.
    let mut r = Rig::with(2, TAIL, true, 1 << 26).prompt(Some(1.0));
    for i in 0..6 {
        tick(MS);
        r.serve(0, &item(14, i, ITEM));
    }
    assert_eq!(r.slot.snapshots_skipped(), 0, "{:?}", r.skips());
    assert_eq!(
        r.stats.sync_snapshots.load(SeqCst),
        5,
        "each state the next cuts"
    );
    r.sound();
}

/// With no prompt call measured the state is copied, whatever its rows.
#[test]
fn a_state_is_copied_before_any_prompt_call_is_measured() {
    let mut r = Rig::with(2, TAIL, true, 1 << 26).prompt(None);
    for i in 0..4 {
        tick(MS);
        r.serve(0, &item(15, i, ITEM));
    }
    assert_eq!(r.slot.snapshots_skipped(), 0);
    assert_eq!(r.stats.sync_snapshots.load(SeqCst), 3);
}

/// A state the engine cannot size before it takes it is sized by the state
/// that covers the rest, near enough.
#[test]
fn a_snapshot_the_engine_cannot_size_is_sized_by_its_cover() {
    let mut r = Rig::new(TAIL);
    r.unsized_snapshots.store(true, SeqCst);
    r.serve(0, &item(16, 0, ITEM));
    tick(MS);
    r.serve(0, &item(16, 1, ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1, "{:?}", r.skips());
    assert_eq!(r.copies(), 1);
}

/// A state a swap lets go of goes to the cache as it is, copied already: a
/// skip would avoid no copy, so the rule is not asked and the state is kept,
/// whatever its tail. The seal's verdict that did not stand is uncounted.
#[test]
fn an_offered_state_is_kept_whole() {
    for tail in [TAIL, 0] {
        let mut r = Rig::new(tail);
        r.serve(0, &item(12, 0, ITEM));
        r.land();
        tick(MS);
        r.serve(0, &item(12, 1, ITEM));
        r.land();
        r.slot.select(0).expect("a select");
        r.slot.refresh().expect("the landed copies settled");
        let state = r.slot.engine.snapshot().expect("a snapshot");
        r.slot.offer(0, state, true);
        let entries = r.slot.cache_states().2.len();
        assert_eq!(entries, 2, "tail {tail}: {:?}", r.slot.cache_states().2);
        assert_eq!(
            r.slot.snapshots_skipped(),
            0,
            "tail {tail}: kept, not skipped"
        );
    }
}

/// A slot handed its parked state back for a request that cuts it puts the
/// state into the cache as it is, no copy: a skip would avoid nothing, so the
/// rule is not asked.
#[test]
fn a_state_handed_over_without_a_copy_is_kept_whole() {
    let mut r = Rig::with(2, TAIL, false, 1 << 26);
    r.serve(0, &item(17, 0, ITEM));
    r.land();
    tick(MS);
    r.serve(0, &item(17, 1, ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1, "the seal skipped item 1");
    assert_eq!(r.slot.cache_states().2.len(), 1);
    r.land();
    r.slot.select(0).expect("a select");
    r.slot.refresh().expect("the landed copies settled");
    let parked = r.slot.engine.snapshot().expect("the slot's state, parked");
    r.slot.hand_back(parked);
    tick(MS);
    outcome(&mut r.slot, &item(17, 2, ITEM));
    assert_eq!(
        r.slot.cache_states().2.len(),
        2,
        "the handed-over state is kept: {:?}",
        r.slot.cache_states().2
    );
    assert_eq!(
        r.slot.snapshots_skipped(),
        0,
        "the seal's verdict did not stand"
    );
    r.sound();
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

// ---- what the slot remembers --------------------------------------------------

/// One long pause among a bulk job's requests does not force a run of copies:
/// the gaps' median does not move for it.
#[test]
fn one_long_pause_forces_no_run_of_copies() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(21, 0, ITEM));
    r.land();
    let mut after = Vec::new();
    for i in 1..=100 {
        tick(MS);
        if i == 51 {
            tick(Duration::from_secs(5));
        }
        let before = r.copies();
        r.serve(0, &item(21, i, ITEM));
        if i > 50 && r.copies() > before {
            after.push(i);
        }
    }
    assert!(
        after.is_empty(),
        "copies after the pause, at items {after:?}"
    );
    assert_eq!(r.copies(), 1, "the first item's only");
    assert_eq!(r.slot.snapshots_skipped(), 100);
    r.sound();
}

/// The gaps keep moving through a run of skips: a bulk job that slows to a
/// request every 500 ms is copied again within two of them.
#[test]
fn the_gaps_keep_moving_through_a_run_of_skips() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(22, 0, ITEM));
    r.land();
    for i in 1..=10 {
        tick(MS);
        r.serve(0, &item(22, i, ITEM));
    }
    assert_eq!(r.copies(), 1, "a run of skips");
    for i in 11..=14 {
        tick(Duration::from_millis(500));
        r.serve(0, &item(22, i, ITEM));
    }
    assert!(
        r.copies() >= 2,
        "{} copies: the slot still predicts the gaps of the run",
        r.copies()
    );
    r.sound();
}

/// A copy rate that is [`cachetail::STALE`] skips old is not trusted: one copy
/// reads it again, then the skips go on. (A skip ends the copies that would
/// renew the rate, so one slow copy would otherwise decide for good.)
#[test]
fn a_stale_copy_rate_is_read_again_by_one_copy() {
    let mut r = Rig::new(TAIL);
    r.serve(0, &item(26, 0, ITEM));
    r.land();
    let n = 2 * cachetail::STALE as usize + 10;
    for i in 1..=n {
        tick(MS);
        let before = r.stats.begun.load(SeqCst);
        r.serve(0, &item(26, i, ITEM));
        if r.stats.begun.load(SeqCst) > before {
            r.land();
        }
    }
    assert_eq!(
        r.stats.begun.load(SeqCst),
        3,
        "the first item's, and one after each {} skips",
        cachetail::STALE
    );
    assert_eq!(r.slot.snapshots_skipped() as usize, n - 2);
    r.sound();
}

/// A request's prompt calls give the slot the rate the rule reads: none is
/// known before the first.
#[test]
fn a_request_measures_the_prompt_rate() {
    let mut r = Rig::build(1, TAIL, false, 1 << 26, false);
    assert_eq!(r.slot.prompt.ms_per_row(), None);
    r.serve(0, &item(27, 0, ITEM));
    let rate = r.slot.prompt.ms_per_row().expect("a measured rate");
    assert!(rate > 0.0 && rate < 1.0, "{rate} ms a row");
}

/// A state judged a skip at its seal and asked again when another conversation
/// takes the slot counts and logs once.
#[test]
fn a_state_judged_twice_counts_once() {
    let mut r = Rig::with(2, TAIL, false, 1 << 26);
    r.serve(0, &item(31, 0, ITEM));
    r.land();
    tick(MS);
    r.serve(0, &item(31, 1, ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1, "the seal's skip");
    tick(MS);
    // Another conversation takes the slot: the state is asked about again.
    r.serve(0, &ids(32, PREFIX + ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1, "{:?}", r.skips());
    assert_eq!(r.skips().len(), 1, "one line");
    assert_eq!(
        r.stats.sync_snapshots.load(SeqCst),
        0,
        "no copy on the path"
    );
    r.sound();
}

/// A conversation that goes on waits for the front of its copy alone, which is
/// what a skip would avoid: less than its last turn costs to read again, so
/// the state is copied. A bulk job's items on the same engine wait for the
/// copy to have read the slot, and are skipped.
#[test]
fn a_turn_that_goes_on_is_judged_by_the_front_it_waits_for() {
    let mut r = Rig::fronted(TAIL, 2 * MS);
    let mut chat = Chat::new(35, PREFIX);
    let mut ids = chat.ids.clone();
    for turn in 1..=4 {
        let o = r.serve(0, &ids);
        assert_eq!(r.copies(), turn, "turn {turn}: {:?}", r.skips());
        r.land();
        tick(MS);
        ids = chat.turn(&o.tokens, ITEM);
    }
    assert_eq!(r.slot.snapshots_skipped(), 0);
    for i in 0..3 {
        r.serve(0, &item(36, i, ITEM));
        r.land();
        tick(MS);
    }
    assert_eq!(r.copies(), 5, "the first item's prefix");
    assert_eq!(r.slot.snapshots_skipped(), 2, "{:?}", r.skips());
    r.sound();
}

/// The one copy is priced by who waits for it: a request that takes it on its
/// own path waits for all of it; off the path, another conversation waits until
/// the slot is read, and a turn that goes on for the front.
#[test]
fn a_copy_is_priced_by_what_its_waiter_waits_for() {
    let front = 2 * MS;
    let mut r = Rig::of((1, TAIL, false, 1 << 26), false, Some((front, 8 * MS)));
    r = r.prompt(Some(PER_ROW));
    let mut chat = Chat::new(37, PREFIX);
    let first = chat.ids.clone();
    let o = r.serve(0, &first);
    r.land();
    tick(MS);
    // The next turn, not copied at its end yet.
    r.slot.select(0).expect("a select");
    outcome(&mut r.slot, &chat.turn(&o.tokens, ITEM));
    let est = |r: &Rig, gap_ms| {
        let asked = r.slot.tail_ask(0, gap_ms).expect("no fault");
        let (ask, _) = asked.expect("a covered state and every rate");
        ask.wait.expect("the trade").copy_est_ms
    };
    // The state grew by the turn since the copy the rate is of.
    let grown = est(&r, None) / (COPY.as_secs_f64() * 1e3);
    assert!((1.0..1.2).contains(&grown), "{grown} copies on the path");
    let goes_on = est(&r, Some(0.0));
    assert!((goes_on - 2.0).abs() < 1e-6, "{goes_on} ms goes on");
    r.slot.goes_on[0] = false;
    let other = est(&r, Some(0.0));
    assert!((other - 8.0 * grown).abs() < 1e-6, "{other} ms another");
}

/// A skip at the seal that does not stand (the cover left the cache before the
/// slot was taken) is copied on the path and uncounted.
#[test]
fn a_skip_that_does_not_stand_is_not_counted() {
    let mut r = Rig::with(2, TAIL, false, 1 << 26);
    r.serve(0, &item(33, 0, ITEM));
    r.land();
    tick(MS);
    r.serve(0, &item(33, 1, ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1);
    r.land();
    r.slot
        .clear_cache(crate::promptcache::Which::Everything)
        .expect("a clear");
    tick(MS);
    r.serve(0, &ids(34, PREFIX + ITEM));
    assert_eq!(
        r.slot.snapshots_skipped(),
        0,
        "the state was copied after all"
    );
    assert_eq!(r.stats.sync_snapshots.load(SeqCst), 1, "on the path");
    r.sound();
}

/// A skip begins the covering state's idle time again, so `--cache-ttl` does
/// not drop a prefix a bulk job keeps in use.
#[test]
fn a_skip_restarts_the_ttl_clock_of_the_covering_state() {
    let ttl = Duration::from_secs(3600);
    let mut r = Rig::new(TAIL).ttl(ttl);
    r.serve(0, &item(23, 0, ITEM));
    r.land();
    let base = Instant::now();
    r.slot.cache.restamp(0, base);
    tick(MS);
    r.serve(0, &item(23, 1, ITEM));
    assert_eq!(r.slot.snapshots_skipped(), 1);
    assert!(
        r.slot.cache.stamp(0) > base,
        "the covering state's idle time did not begin again"
    );
    assert!(
        r.slot.cache.expire(base + ttl).is_empty(),
        "a state in use expired"
    );
    // And the cache's own call, with a time the test names.
    let held = r.slot.held_of(0).clone();
    let lost = r.slot.cache.lost_tail(&held);
    let at = base + Duration::from_secs(7);
    r.slot.cache.touch(&lost, at);
    assert_eq!(r.slot.cache.stamp(0), at);
}

// ---- images -----------------------------------------------------------------

/// The positions of the image the media items carry.
const IMG: usize = 16;

/// A media item over the shared prefix: an image of [`IMG`] positions of its
/// own at the item's start (`in_tail`), or one shared by every item inside the
/// prefix, then text.
fn media_item(job: u64, i: usize, in_tail: bool) -> (Held, Vec<MediaFeed>) {
    let mut v = ids(job, PREFIX);
    let (at, key) = if in_tail {
        v.push(206 + (i % 50) as u32);
        let at = v.len();
        v.extend(std::iter::repeat_n(IMAGE_ID, IMG));
        (at, ImageKey([i as u8 + 1; 32]))
    } else {
        v[100..100 + IMG].fill(IMAGE_ID);
        v.push(206 + (i % 50) as u32);
        (100, ImageKey([200; 32]))
    };
    v.extend(ids(job * 1000 + i as u64 + 1, ITEM - IMG - 1));
    let feed = MediaFeed {
        at,
        key,
        prepared: Arc::new(Prepared::of_grid(
            IMG,
            Patches {
                plan: GridPlan {
                    n_llm_h: 1,
                    n_llm_w: IMG,
                    best_h: 1,
                    best_w: IMG,
                },
                n_vit_h: 0,
                n_vit_w: 0,
                patch_len: 0,
                bf16: Vec::new(),
            },
        )),
    };
    (
        Held {
            ids: v,
            media: vec![feed.span()],
        },
        vec![feed],
    )
}

/// A tail that holds an image is copied, however few its rows; the same items
/// with the image in the shared prefix are skipped as text is.
#[test]
fn an_image_in_the_tail_is_copied_and_one_in_the_prefix_is_not() {
    let mut tail = Rig::build(1, TAIL, false, 1 << 26, true).prompt(Some(PER_ROW));
    let mut prefix = Rig::build(1, TAIL, false, 1 << 26, true).prompt(Some(PER_ROW));
    for i in 0..4 {
        tick(MS);
        tail.serve_media(0, &media_item(24, i, true));
        prefix.serve_media(0, &media_item(25, i, false));
        if i == 0 {
            tail.land();
            prefix.land();
        }
    }
    assert_eq!(tail.slot.snapshots_skipped(), 0, "{:?}", tail.skips());
    assert_eq!(tail.copies(), 4, "each end copied");
    assert_eq!(prefix.slot.snapshots_skipped(), 3, "{:?}", prefix.skips());
    assert_eq!(prefix.copies(), 1);
    tail.sound();
    prefix.sound();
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

/// A bulk job: `items` items over one prefix on one slot, a request every
/// millisecond after the first item's copy landed.
fn bulk(tail: usize, items: usize) -> Tape {
    let mut r = Rig::new(tail);
    let mut t = Tape {
        copies: 0,
        skipped: 0,
        prefilled: 0,
        tokens: Vec::new(),
    };
    for i in 0..items {
        tick(MS);
        let prompt = item(40, i, ITEM);
        let o = r.serve(0, &prompt);
        t.prefilled += prompt.len() - o.timings.cache_n;
        t.tokens.push(o.tokens);
        if i == 0 {
            r.land();
        }
    }
    r.sound();
    t.copies = r.copies();
    t.skipped = r.slot.snapshots_skipped();
    t
}

/// What the rule does to traffic, in a table (copies and the rows prefilled
/// with the lever at 512 and at 0, and the answers); and the rule must not
/// read more rows than it saves wait for in any row of it: the rows read again
/// at [`PER_ROW`] a row against the wait the avoided copies would have cost
/// the next request, a copy of [`COPY`] less the slot's gap to its next
/// arrival (a lower bound where a copy on the request path was avoided).
#[test]
fn the_rule_reads_no_more_than_it_saves_wait_for_in_any_row() {
    let human = Duration::from_secs(3);
    let tight = MS;
    let rows = PREFIX + 52;
    let copy_ms = COPY.as_secs_f64() * 1e3;
    // name, chats, slots, turns, gap between requests, user rows a turn, and
    // the gap from a slot's end to its next arrival, ms.
    let cases: [(&str, usize, usize, usize, Duration, usize, f64); 8] = [
        (
            "one chat, human gaps, 300-row turns",
            1,
            1,
            8,
            human,
            300,
            3000.0,
        ),
        (
            "one chat, tight gaps, 300-row turns",
            1,
            1,
            8,
            tight,
            300,
            1.0,
        ),
        (
            "two chats alternating, tight, 300-row turns",
            2,
            1,
            4,
            tight,
            300,
            1.0,
        ),
        (
            "two chats alternating, tight, 100-row turns",
            2,
            1,
            10,
            tight,
            100,
            1.0,
        ),
        (
            "two chats alternating, gap 18 ms, 100-row turns",
            2,
            1,
            10,
            Duration::from_millis(18),
            100,
            18.0,
        ),
        (
            "two chats alternating, long gaps, 300-row turns",
            2,
            1,
            4,
            human,
            300,
            3000.0,
        ),
        (
            "agent, 2000-row tool turns, tight",
            1,
            1,
            6,
            tight,
            2000,
            1.0,
        ),
        (
            "two slots, two chats, tight, 300-row turns",
            2,
            2,
            4,
            tight,
            300,
            2.0,
        ),
    ];
    eprintln!(
        "{:<50} {:>7} {:>6} {:>10} {:>9} {:>7} {:>9} {:>9}",
        "traffic (lever 512 against 0)",
        "copies",
        "(off)",
        "prefilled",
        "(off)",
        "skipped",
        "read ms",
        "saved ms"
    );
    let mut got = Vec::new();
    for (name, chats, slots, turns, gap, user, arrival_ms) in cases {
        let mk = || -> Vec<Chat> {
            (0..chats)
                .map(|c| Chat::new(500 + c as u64, rows))
                .collect()
        };
        let on = tape(TAIL, slots, &mut mk(), turns, gap, user);
        let off = tape(0, slots, &mut mk(), turns, gap, user);
        got.push((name.to_owned(), on, off, chats * turns, arrival_ms));
    }
    let on = bulk(TAIL, 40);
    let off = bulk(0, 40);
    got.push((
        "bulk, 256-row items over one prefix".to_owned(),
        on,
        off,
        40,
        1.0,
    ));
    for (name, on, off, requests, arrival_ms) in &got {
        let read_ms = on.prefilled.saturating_sub(off.prefilled) as f64 * PER_ROW;
        let saved_ms =
            off.copies.saturating_sub(on.copies) as f64 * (copy_ms - arrival_ms).max(0.0);
        eprintln!(
            "{name:<50} {:>7} {:>6} {:>10} {:>9} {:>7} {read_ms:>9.1} {saved_ms:>9.1}",
            on.copies, off.copies, on.prefilled, off.prefilled, on.skipped
        );
        assert_eq!(on.tokens, off.tokens, "{name}: the ids differ");
        assert!(
            read_ms <= saved_ms,
            "{name}: {read_ms:.1} ms of rows read again for {saved_ms:.1} ms of wait saved"
        );
        assert!(
            on.prefilled.saturating_sub(off.prefilled) <= TAIL * requests,
            "{name}: more than the bound a request"
        );
    }
    let by = |name: &str| got.iter().find(|g| g.0 == name).expect("a case");
    // Cannot get worse: copies and rows read are what they were, where the
    // gap is a human's, a copy lands before the next request, or the tails
    // are past the bound.
    for name in [
        "one chat, human gaps, 300-row turns",
        "two chats alternating, long gaps, 300-row turns",
        "agent, 2000-row tool turns, tight",
        "two chats alternating, gap 18 ms, 100-row turns",
    ] {
        let (_, on, off, _, _) = by(name);
        assert_eq!(
            (on.copies, on.prefilled, on.skipped),
            (off.copies, off.prefilled, 0),
            "{name}"
        );
    }
    // A chat that keeps its slot reads nothing the cache would have saved it.
    let (_, on, off, _, _) = by("one chat, tight gaps, 300-row turns");
    assert_eq!(on.prefilled, off.prefilled);
    assert!(on.copies < off.copies, "{on:?} {off:?}");
    // Alternating tails the wait pays for: fewer copies, and every return
    // re-reads at most the bound more than it did.
    for name in [
        "two chats alternating, tight, 300-row turns",
        "two chats alternating, tight, 100-row turns",
        "two slots, two chats, tight, 300-row turns",
    ] {
        let (_, on, off, _, _) = by(name);
        assert!(on.copies < off.copies, "{name}: {on:?} {off:?}");
        assert!(on.prefilled >= off.prefilled, "{name}");
    }
    // A bulk job: every item after the first is skipped and none is read again.
    let (_, on, off, _, _) = by("bulk, 256-row items over one prefix");
    assert_eq!((on.copies, on.skipped), (1, 39));
    assert_eq!(off.copies, 40);
    assert_eq!(on.prefilled, off.prefilled);
}

/// A request that started from a named cache skips its end state whatever the numbers say: with the
/// bound off, a state under the floor, rows past the bound, an image among them and a copy that
/// would be waited for, and without the origin the same numbers decide as they did. Mutants: the
/// clause removed; the clause ignoring its flag.
#[test]
fn a_named_origin_skips_whatever_the_numbers_say() {
    // A copy that costs nothing against rows that cost a lot: the trade alone would copy.
    let wait = on_path(1.0, 1e9);
    let named = |tail, held, rows, media, wait| Ask {
        media,
        from_named: true,
        ..ask(tail, held, rows, wait)
    };
    for (tail, held, rows, media, wait) in [
        (0, 100, 5000, false, wait),
        (TAIL, 100, 5000, false, wait),
        (TAIL, cachetail::FLOOR + 10, 10 * TAIL, false, wait),
        (TAIL, cachetail::FLOOR + 10, 1, true, wait),
        (TAIL, cachetail::FLOOR + 10, 1, false, None),
    ] {
        assert!(
            cachetail::skips(&named(tail, held, rows, media, wait)),
            "tail {tail}, held {held}, rows {rows}, media {media}, wait {wait:?}: the origin skips"
        );
    }
    // Without it the rule decides: under the floor, over the bound, with the bound off or with a
    // term unknown, nothing is skipped.
    assert!(!cachetail::skips(&ask(0, 100, 5000, wait)));
    assert!(!cachetail::skips(&ask(TAIL, 100, 5000, wait)));
    assert!(!cachetail::skips(&ask(
        TAIL,
        cachetail::FLOOR + 10,
        10 * TAIL,
        wait
    )));
    assert!(!cachetail::skips(&ask(
        TAIL,
        cachetail::FLOOR + 10,
        1,
        None
    )));
}
