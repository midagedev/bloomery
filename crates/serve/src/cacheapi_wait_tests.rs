//! The bound on the wait of an action on every slot ([`super::super::on_engine_within`]): past it the
//! action is taken back with a 503 that says what still ran, nothing of it runs afterwards, and the
//! requests queued behind it are neither failed nor left held back: they run when the slots free.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use super::super::testserve;
use super::super::{on_engine_within, relock};
use crate::MockEngine;
use crate::engine::{Engine, EngineError, Tokenizer};
use crate::genloop::Slot;
use crate::sched::Reserve;

const BOUND: Duration = Duration::from_secs(10);

/// Where the engine thread waits for the test: `.0` entered, `.1` released.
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

    fn wait_entered(&self) -> bool {
        let g = self.state.lock().expect("gate");
        let (g, _) = self
            .cv
            .wait_timeout_while(g, BOUND, |s| !s.0)
            .expect("gate");
        g.0
    }

    fn release(&self) {
        self.state.lock().expect("gate").1 = true;
        self.cv.notify_all();
    }
}

/// The mock held in the first step after a prefill of a prompt holding `zzzz`.
struct Held {
    inner: MockEngine,
    gate: Arc<Gate>,
    armed: bool,
}

impl Engine for Held {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.armed |= self.inner.tokenizer().decode(ids).contains("zzzz");
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        if std::mem::take(&mut self.armed) {
            self.gate.hold();
        }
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
    fn describe(&self) -> String {
        self.inner.describe()
    }
}

/// An action on every slot that waits past its bound while a request runs is a 503 with `Retry-After`
/// saying the bound and what still ran, and nothing of it runs afterwards; the request that queued
/// behind it, held back while it waited, runs once the slot frees, the board keeps no trace of the
/// action, and the next such action finds the slots idle and runs at once. Mutants: the timeout
/// leaving the action on the board (the queued request never runs, or the action runs late); the
/// timeout answering without the notice that lets the held requests go.
#[test]
fn an_action_that_waits_past_its_bound_is_a_503_and_leaves_the_admissions_open() {
    let gate = Arc::new(Gate::default());
    let engine = Held {
        inner: MockEngine::new(4096),
        gate: Arc::clone(&gate),
        armed: false,
    };
    let (addr, state, _ended) = testserve::spawn(Box::new(engine), testserve::mock_config());
    let post = |prompt: &'static str| {
        std::thread::spawn(move || {
            testserve::roundtrip(
                addr,
                "POST",
                "/completion",
                &[],
                &json!({"prompt": prompt, "n_predict": 3, "temperature": 0}).to_string(),
            )
        })
    };
    let first = post("zzzzzzzz");
    assert!(gate.wait_entered(), "the engine thread never stepped");
    let queued = post("abcabc");
    let t0 = Instant::now();
    while relock(&state.shared.board).waiting() == 0 {
        assert!(t0.elapsed() < BOUND, "the request never queued");
        std::thread::sleep(Duration::from_millis(10));
    }

    let ran = Arc::new(AtomicBool::new(false));
    let marked = Arc::clone(&ran);
    let wait = Duration::from_millis(300);
    let t0 = Instant::now();
    let e = on_engine_within(&state, wait, Reserve::All, false, move |_: &mut Slot| {
        marked.store(true, Ordering::SeqCst);
        (Ok(json!({})), None)
    })
    .expect_err("the slot was held the whole bound");
    assert!(t0.elapsed() >= wait, "answered at {:?}", t0.elapsed());
    assert_eq!((e.code, e.retry_after), (503, true));
    assert!(
        e.message.contains("did not fall idle within 0.3 s")
            && e.message.contains("slot 0 is processing a request"),
        "{}",
        e.message
    );

    gate.release();
    let (status, body) = first.join().expect("the held request");
    assert_eq!(status, 200, "{body}");
    let (status, body) = queued.join().expect("the queued request");
    assert_eq!(
        status, 200,
        "the request behind the action was failed: {body}"
    );
    assert!(!ran.load(Ordering::SeqCst), "the action ran after its 503");
    {
        let mut b = relock(&state.shared.board);
        assert!(b.take_actions().is_empty(), "the board kept the action");
        assert_eq!(b.waiting(), 0);
    }
    let done = on_engine_within(&state, wait, Reserve::All, false, |_: &mut Slot| {
        (Ok(json!({"ran": true})), None)
    });
    assert_eq!(
        done.map_err(|e| e.message).ok(),
        Some(json!({"ran": true})),
        "every slot idle: it runs at once"
    );
}
