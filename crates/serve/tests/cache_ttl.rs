//! Gate: the cache time to live (`SlotConfig::cache_ttl`, `--cache-ttl`) over the mock engine, end to
//! end through the engine thread's idle wait: with one set, a prompt-cache state and the sequence a
//! free slot holds are dropped once they have idled that long, with no request to wake the thread, the
//! next request prefills again, and `/metrics` counts both; with none, nothing is dropped however long
//! the server idles. The edges of the clock itself (the exact instant, the order against the byte
//! budget, a copy still running) are pinned with an injected clock in the unit tests of
//! `src/promptcache.rs` and `src/worker.rs`; this gate runs the real timer.
//!
//! Then the three places the clock met the scheduler: the time to live is published before the engine
//! thread runs (`/metrics` and `GET /cache` read it with the thread still blocked at its first call);
//! a request queued in the pass its slot's sequence falls due is served after the drop, as the prompt
//! cache's states are; and a slot whose sequence falls due while a turn runs on a turn-taking engine
//! stays free for a request, which drops the sequence itself.

mod common;

use std::net::SocketAddr;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, sleep};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use serve::{
    Engine, EngineError, FATAL_LINGER, MockEngine, Park, SavedState, Server, ServerConfig,
    SlotConfig, SlotRow, StateError, SwapEngine, Tokenizer,
};

use common::{V41_TEMPLATE, get, post};

/// Short enough that a gate waits on it, long enough that a loaded machine does not expire a state
/// between two requests of one clause.
const TTL: Duration = Duration::from_millis(400);

/// How long a clause waits for something the timer must do before it calls it not done.
const BOUND: Duration = Duration::from_secs(10);

/// A server on `engine` of `parallel` slots with `ttl` as its cache time to live.
fn start_on(engine: Box<dyn Engine>, parallel: usize, ttl: Option<Duration>) -> SocketAddr {
    let config = ServerConfig {
        model_alias: "mock".to_owned(),
        model_path: "mock.gguf".to_owned(),
        chat_template: V41_TEMPLATE.to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let slots = SlotConfig {
        parallel,
        cache_ttl: ttl,
        ..SlotConfig::default()
    };
    Server::bind_with("127.0.0.1:0", engine, config, slots)
        .unwrap_or_else(|e| panic!("bind: {e}"))
        .spawn()
        .expect("spawn")
}

/// A server on the mock engine with a prompt cache of 1 MiB and `ttl` as its cache time to live.
fn start_ttl(ttl: Option<Duration>) -> SocketAddr {
    let engine = MockEngine::new(4096).with_cache_ram(1 << 20);
    start_on(Box::new(engine), 1, ttl)
}

fn metric(addr: SocketAddr, name: &str) -> f64 {
    let body = get(addr, "/metrics").body;
    body.lines()
        .find_map(|l| l.strip_prefix(&format!("llamacpp:{name} ")))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("no value for {name}:\n{body}"))
}

/// Polls `cond` until it holds; panics naming `what` after [`BOUND`].
fn until(what: &str, mut cond: impl FnMut() -> bool) {
    let end = Instant::now() + BOUND;
    while !cond() {
        assert!(Instant::now() < end, "never: {what}");
        sleep(Duration::from_millis(20));
    }
}

/// One greedy `/completion` of `prompt`: the ids the cache kept of it.
fn kept(addr: SocketAddr, prompt: &str) -> u64 {
    let r = post(
        addr,
        "/completion",
        &json!({"prompt": prompt, "n_predict": 5, "temperature": 0}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["timings"]["cache_n"].as_u64().expect("cache_n")
}

/// The positions slot 0 holds, as `/slots` shows them.
fn held(addr: SocketAddr) -> u64 {
    let slots: Value = get(addr, "/slots").json();
    slots[0]["n_past"].as_u64().expect("n_past")
}

/// How many times a clause starts over on a fresh server when the machine stalled past the time to
/// live inside it (see [`stalled`]).
const TRIES: usize = 4;

/// Runs `clause` on a fresh server until it ends without the machine having stalled past the time
/// to live between two of its steps: a clause that reads a state it has just made fails on a loaded
/// machine, not on the server, when 400 ms pass between the request and the read. The clause
/// returns `false` for that (never for a wrong answer), and the gate fails only after [`TRIES`]
/// stalls, naming it.
fn unstalled(what: &str, clause: impl Fn() -> bool) {
    for _ in 0..TRIES {
        if clause() {
            return;
        }
    }
    panic!("{what}: the machine stalled past the {TTL:?} time to live in {TRIES} tries in a row");
}

/// A free slot's sequence is dropped once it has idled the time to live, with nothing to wake the
/// thread but its timer: the slot shows no positions, the drop is counted once however long the
/// server idles on, and the request that follows prefills the prompt again. Mutants: the idle wait
/// untimed, the drop not reaching the slot's reset, a slot that is dropped again while empty.
#[test]
#[ignore = "gate: just gate-serve"]
fn an_idle_slots_sequence_is_dropped_after_the_ttl() {
    unstalled("the sequence is held before it idles out", || {
        let addr = start_ttl(Some(TTL));
        assert_eq!(metric(addr, "cache_ttl_seconds"), TTL.as_secs_f64());
        assert_eq!(kept(addr, "abcabc"), 0);
        if held(addr) == 0 {
            // Dropped already: the counter says it was the timer's, not a lost sequence.
            assert!(
                metric(addr, "slot_sequences_expired_total") >= 1.0,
                "the slot holds nothing after its request and no drop was counted"
            );
            return false;
        }
        until("the sequence is dropped", || {
            metric(addr, "slot_sequences_expired_total") >= 1.0
        });
        assert_eq!(held(addr), 0, "the reset emptied the slot");
        // A negative: more waiting cannot make it fail except by a second drop.
        sleep(3 * TTL);
        assert_eq!(
            metric(addr, "slot_sequences_expired_total"),
            1.0,
            "dropped once, not again while empty"
        );
        assert_eq!(
            kept(addr, "abcabcabb"),
            0,
            "the prefix was lost with the sequence"
        );
        true
    });
}

/// A prompt-cache state is dropped once it has idled the time to live, and a request that would have
/// been served from it prefills instead. The same script with no time to live is served from the
/// cache: that is what the drop cost. Mutants: the entries' age ignored, the timer not set for an
/// entry alone (the slot's own sequence is dropped by the same wake, so the clause waits on both).
#[test]
#[ignore = "gate: just gate-serve"]
fn a_cached_state_is_dropped_after_the_ttl() {
    let warm = start_ttl(None);
    assert_eq!(kept(warm, "abcabc"), 0);
    assert_eq!(
        kept(warm, "xyzxyz"),
        0,
        "a second conversation cuts the slot"
    );
    let served = kept(warm, "abcabcabb");
    assert!(served > 0, "no time to live: the first state is served");

    unstalled("the first state reaches the cache", || {
        let addr = start_ttl(Some(TTL));
        assert_eq!(kept(addr, "abcabc"), 0);
        assert_eq!(kept(addr, "xyzxyz"), 0);
        // The cut saved the first conversation's state, unless 400 ms passed between the two
        // requests and the slot's sequence idled out before there was anything to save.
        if metric(addr, "slot_sequences_expired_total") >= 1.0
            && metric(addr, "prompt_cache_entries") == 0.0
            && metric(addr, "prompt_cache_expired_total") == 0.0
        {
            return false;
        }
        until("the cached state is dropped", || {
            metric(addr, "prompt_cache_expired_total") >= 1.0
                && metric(addr, "slot_sequences_expired_total") >= 1.0
        });
        assert_eq!(
            metric(addr, "prompt_cache_entries"),
            0.0,
            "the gauge follows the drop"
        );
        assert_eq!(
            kept(addr, "abcabcabb"),
            0,
            "the first conversation's state expired"
        );
        true
    });
}

/// With no time to live nothing idles out: after a wait that is several of the other clauses' times to
/// live, the slot still holds its sequence, no counter moved, the gauge says never, and the next
/// request is served from the sequence as before the option. The wait is a fixed one by nature (it
/// proves a drop that never comes); a longer one on a loaded machine only proves more.
#[test]
#[ignore = "gate: just gate-serve"]
fn without_a_ttl_nothing_idles_out() {
    let addr = start_ttl(None);
    assert_eq!(kept(addr, "abcabc"), 0);
    let held_before = held(addr);
    sleep(3 * TTL);
    assert_eq!(held(addr), held_before);
    assert_eq!(metric(addr, "cache_ttl_seconds"), 0.0);
    assert_eq!(metric(addr, "prompt_cache_expired_total"), 0.0);
    assert_eq!(metric(addr, "slot_sequences_expired_total"), 0.0);
    assert!(kept(addr, "abcabcabb") > 0, "served from the held sequence");
}

/// Where an engine thread waits for the test: it enters [`Gate::hold`] and stays until
/// [`Gate::release`], which any later hold passes through.
#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>,
    cv: Condvar,
}

impl Gate {
    fn hold(&self) {
        let mut g = self.state.lock().expect("gate");
        g.0 = true;
        self.cv.notify_all();
        while !g.1 {
            g = self.cv.wait(g).expect("gate");
        }
    }

    fn wait_entered(&self, bound: Duration) -> bool {
        let g = self.state.lock().expect("gate");
        let (g, _) = self
            .cv
            .wait_timeout_while(g, bound, |s| !s.0)
            .expect("gate");
        g.0
    }

    fn release(&self) {
        self.state.lock().expect("gate").1 = true;
        self.cv.notify_all();
    }
}

/// The mock with the three places a clause needs the engine thread held or slowed: `prompt_quantum`,
/// the first call the engine thread makes of a one-sequence engine; a step after a prefill of a
/// prompt holding `marker`; and every step slowed by `pace`.
struct Hooked {
    inner: MockEngine,
    quantum: Option<Arc<Gate>>,
    stall: Option<(&'static str, Arc<Gate>)>,
    armed: bool,
    pace: Duration,
}

impl Hooked {
    fn new(inner: MockEngine) -> Hooked {
        Hooked {
            inner,
            quantum: None,
            stall: None,
            armed: false,
            pace: Duration::ZERO,
        }
    }

    /// One step: held where an armed stall says (once), then slowed.
    fn step(&mut self) {
        if let (true, Some((_, gate))) = (self.armed, &self.stall) {
            self.armed = false;
            gate.hold();
        }
        sleep(self.pace);
    }
}

impl Engine for Hooked {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        if let Some((marker, _)) = &self.stall {
            self.armed |= self.inner.tokenizer().decode(ids).contains(marker);
        }
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.step();
        self.inner.next(last, out)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.inner.reset()
    }
    fn keepable(&self, n: usize) -> usize {
        self.inner.keepable(n)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.inner.cut(n)
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn prompt_quantum(&self) -> Option<std::num::NonZeroUsize> {
        if let Some(gate) = &self.quantum {
            gate.hold();
        }
        self.inner.prompt_quantum()
    }
    fn slots(&self) -> usize {
        self.inner.slots()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.select_slot(slot)
    }
    fn step_slots(&mut self, rows: &mut [SlotRow<'_>]) -> Result<(), EngineError> {
        self.step();
        self.inner.step_slots(rows)
    }
    fn save_state(&self, out: &mut dyn std::io::Write) -> Result<SavedState, StateError> {
        self.inner.save_state(out)
    }
    fn restore_state(&mut self, input: &mut dyn std::io::Read) -> Result<SavedState, StateError> {
        self.inner.restore_state(input)
    }
}

/// The time to live and the cache's policy are in `/metrics` and `GET /cache` from the moment the
/// server answers, before its engine thread has made its first call: the thread here is held in
/// `prompt_quantum`, the first thing it asks of the engine, for the whole clause. Mutant: the
/// policy published by the thread, which reads `cache_ttl_seconds` 0 and `ttl_s` null here.
#[test]
#[ignore = "gate: just gate-serve"]
fn the_policy_is_published_before_the_engine_thread_runs() {
    let gate = Arc::new(Gate::default());
    let mut engine = Hooked::new(MockEngine::new(4096).with_cache_ram(1 << 20));
    engine.quantum = Some(Arc::clone(&gate));
    let addr = start_on(Box::new(engine), 1, Some(TTL));
    assert!(
        gate.wait_entered(BOUND),
        "the engine thread never reached its first call"
    );
    let seen = (
        metric(addr, "cache_ttl_seconds"),
        metric(addr, "prompt_cache_limit_bytes"),
        get(addr, "/cache").json(),
    );
    gate.release();
    assert_eq!(seen.0, TTL.as_secs_f64(), "/metrics before the thread ran");
    assert_eq!(
        seen.1,
        f64::from(1u32 << 20),
        "the budget before the thread ran"
    );
    assert_eq!(seen.2["ttl_s"], TTL.as_secs_f64(), "{}", seen.2);
    assert_eq!(seen.2["ram"]["limit_bytes"], 1 << 20, "{}", seen.2);
    assert_eq!(
        seen.2["entries"][0]["id"], "s0",
        "a slot's place: {}",
        seen.2
    );
}

/// `/completion` of `prompt` on a thread of its own, with the instant its answer arrived.
fn post_bg(
    addr: SocketAddr,
    prompt: &str,
    n_predict: usize,
) -> thread::JoinHandle<(Value, Instant)> {
    let body = json!({"prompt": prompt, "n_predict": n_predict, "temperature": 0});
    thread::spawn(move || {
        let r = post(addr, "/completion", &body);
        let done = Instant::now();
        assert_eq!(r.status, 200, "{}", r.body);
        (r.json(), done)
    })
}

/// A request queued in the pass its slot's sequence falls due is served after the drop, as the prompt
/// cache's states are before every pick, not from the sequence the slot kept past its time to live.
/// Two slots; slot 0 holds a finished conversation, slot 1 runs a request held in a step, so the
/// engine thread cannot pass while the time to live runs out and a request that continues the
/// conversation queues; when the thread passes again both are there. Mutant: the refused reserve
/// restarting the slot's clock (the request then reads the sequence).
#[test]
#[ignore = "gate: just gate-serve"]
fn a_request_queued_as_a_sequence_falls_due_does_not_read_it() {
    unstalled("the sequence is held until its request queues", || {
        let gate = Arc::new(Gate::default());
        let mut engine = Hooked::new(MockEngine::new(4096).with_slots(2));
        engine.stall = Some(("zzzz", Arc::clone(&gate)));
        let addr = start_on(Box::new(engine), 2, Some(TTL));
        assert_eq!(kept(addr, "abcabc"), 0);
        let held_by_a = Instant::now();
        let long = post_bg(addr, "zzzzzzzz", 3);
        assert!(gate.wait_entered(BOUND), "the second request never stepped");
        let slots: Value = get(addr, "/slots").json();
        assert_eq!(slots[0]["is_processing"], false, "{slots}");
        assert!(slots[0]["n_past"].as_u64().unwrap_or(0) > 0, "{slots}");
        // The sequence is due once the time to live has passed since it was last read.
        sleep(2 * TTL);
        let late = held_by_a.elapsed() > TTL;
        let queued = post_bg(addr, "abcabcabb", 3);
        until("the request queues behind the held engine thread", || {
            metric(addr, "requests_deferred") >= 1.0
        });
        gate.release();
        let (reply, _) = queued.join().expect("the queued request");
        long.join().expect("the held request");
        assert!(late, "the clause did not wait out the time to live");
        assert_eq!(
            reply["timings"]["cache_n"], 0,
            "the request read a sequence its slot held past the time to live: {reply}"
        );
        assert!(metric(addr, "slot_sequences_expired_total") >= 1.0);
        true
    });
}

/// On an engine whose slots take turns, a slot whose sequence falls due while a turn runs stays free:
/// a request that arrives then runs on it, between the turns of the long request, and finds the
/// sequence dropped. Slot 1 runs a long, slowed request; slot 0's conversation is a finished one. The
/// short request ends while the long one still runs. Mutants: the due slot reserved `Held` during a
/// turn (the short request then waits for the long one to end, which a later instant shows), the
/// request not dropping the sequence it takes.
#[test]
#[ignore = "gate: just gate-serve"]
fn a_slot_that_falls_due_during_a_turn_stays_usable() {
    unstalled("the sequence is held until the turn begins", || {
        let mut engine = Hooked::new(MockEngine::new(4096).with_cache_ram(1 << 20));
        engine.pace = Duration::from_millis(5);
        let swap = SwapEngine::new(Box::new(engine), 2, Park::States { budget: 1 << 20 })
            .unwrap_or_else(|e| panic!("swap engine: {e}"));
        let addr = start_on(Box::new(swap), 2, Some(TTL));
        assert_eq!(kept(addr, "qrsqrsqr"), 0);
        if metric(addr, "slot_sequences_expired_total") >= 1.0 {
            return false;
        }
        let long = post_bg(addr, "abcabcab", 600);
        until("the long request is running", || {
            get(addr, "/slots").json().as_array().is_some_and(|slots| {
                slots
                    .iter()
                    .any(|s| s["is_processing"] == true && s["n_past"].as_u64() > Some(8))
            })
        });
        // Past the time to live of the finished conversation, a turn running throughout.
        sleep(2 * TTL);
        let (short, short_done) = post_bg(addr, "qrsqrsqrs", 3)
            .join()
            .expect("the short request");
        // The short request's own sequence idles out too, while the long one runs on.
        assert!(metric(addr, "slot_sequences_expired_total") >= 1.0);
        let (_, long_done) = long.join().expect("the long request");
        assert!(
            short_done < long_done,
            "the short request waited for the long one to end"
        );
        assert_eq!(
            short["timings"]["cache_n"], 0,
            "the request read the sequence past its time to live: {short}"
        );
        true
    });
}
