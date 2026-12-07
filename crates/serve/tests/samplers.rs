//! Gate: the samplers beyond top-k, top-p, min-p, temperature and the penalties (typical-p,
//! mirostat 1 and 2, DRY, XTC, top-n-sigma, dynamic temperature), `penalize_nl` and the
//! `samplers` order, over the mock engine.
//!
//! - Every field that was a 400 before is served on every route, with the production sampler
//!   chain ([`serve::sampling::sampler_factory`]) and with the reference one the mock servers
//!   default to ([`serve::sampling::reference_factory`]), which hands them to the same chain.
//! - A request at the off values draws the ids a request that sets none of them draws, and a
//!   sampler that is on moves the ids under one seed, so the field reaches the draw.
//! - What reaches the factory is what llama-server's schema says: its clamps, the newline's id
//!   for `penalize_nl` false beside a penalty, DRY's breakers as ids, the order as stages.
//! - A drafted run of a request with a stateful sampler (mirostat's `mu`, XTC's stream, DRY's
//!   window) takes the ids of a plain run of the same seed: the sampler is called once per kept
//!   id, in order, so its state advances over accepted ids only.
//!
//! The formulas themselves are held by `crates/sampler/tests/samplers.rs`.

mod common;

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use common::{Reply, post, start, start_sampling};
use sampler::{Extras, Mirostat, Stage};
use serde_json::{Value, json};
use serve::mock::MockCall;
use serve::{DraftMock, MockEngine, Sampler, SamplerFactory, SamplerRefused, SamplingParams};

const N_CTX: usize = 4096;

/// A prompt whose `a` has four followers, so a draw branches at every `a` the model echoes.
const BRANCHY: &str = "abacadaeabacada";

/// The mock vocabulary's first byte token: the six specials come first.
const BYTE0: u32 = 6;

/// The routes whose generation is built in `gen_params`, with a body of one token each.
fn routes() -> [(&'static str, Value); 4] {
    [
        ("/completion", json!({"prompt": "ab", "n_predict": 1})),
        ("/v1/completions", json!({"prompt": "ab", "max_tokens": 1})),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        ),
        (
            "/v1/responses",
            json!({"input": "hi", "max_output_tokens": 1}),
        ),
    ]
}

/// `base` with `extra`'s keys set over it.
fn with(mut base: Value, extra: &Value) -> Value {
    for (k, v) in extra.as_object().expect("an object") {
        base[k] = v.clone();
    }
    base
}

/// Each route's answer to its body with `extra` set.
fn every_route(addr: SocketAddr, extra: &Value) -> Vec<(&'static str, Reply)> {
    routes()
        .into_iter()
        .map(|(path, base)| (path, post(addr, path, &with(base, extra))))
        .collect()
}

/// The production chain over the mock, which keeps the `SamplingParams` of every request.
fn recording() -> (SamplerFactory, Arc<Mutex<Vec<SamplingParams>>>) {
    let seen: Arc<Mutex<Vec<SamplingParams>>> = Arc::new(Mutex::new(Vec::new()));
    let inner = serve::sampling::sampler_factory();
    let log = Arc::clone(&seen);
    let factory: SamplerFactory = Arc::new(
        move |p: &SamplingParams| -> Result<Sampler, SamplerRefused> {
            log.lock().expect("the log").push(p.clone());
            inner(p)
        },
    );
    (factory, seen)
}

/// The last `SamplingParams` the factory was asked for, after a request of `extra` on
/// `/completion` (a prompt of one token, one token out).
fn sampling_of(
    addr: SocketAddr,
    seen: &Mutex<Vec<SamplingParams>>,
    extra: &Value,
) -> SamplingParams {
    seen.lock().expect("the log").clear();
    let r = post(
        addr,
        "/completion",
        &with(json!({"prompt": "ab", "n_predict": 1}), extra),
    );
    assert_eq!(r.status, 200, "{extra}: {}", r.body);
    let mut got = seen.lock().expect("the log");
    got.pop()
        .unwrap_or_else(|| panic!("{extra}: the request never reached the sampler factory"))
}

/// The fields that were a 400 until this change, each at a value that turns its sampler on.
fn formerly_refused() -> Vec<(&'static str, Value)> {
    vec![
        ("typical_p", json!(0.5)),
        ("mirostat", json!(1)),
        ("mirostat", json!(2)),
        ("dry_multiplier", json!(0.8)),
        ("xtc_probability", json!(0.5)),
        ("top_n_sigma", json!(1.0)),
        ("dynatemp_range", json!(0.5)),
    ]
}

#[test]
#[ignore = "gate: just gate-serve"]
fn each_field_that_was_a_400_is_served_on_every_route() {
    let (factory, _) = recording();
    let production = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    let reference = start(N_CTX);
    for addr in [production, reference] {
        for (field, v) in formerly_refused() {
            for (path, r) in every_route(addr, &json!({ field: v })) {
                assert_eq!(r.status, 200, "{path} {field} {v}: {}", r.body);
            }
        }
        // `penalize_nl` false beside a penalty was refused, and so was every `samplers` order
        // but one.
        for extra in [
            json!({"penalize_nl": false, "repeat_penalty": 1.1}),
            json!({"penalize_nl": false, "frequency_penalty": 0.5}),
            json!({"penalize_nl": true, "repeat_penalty": 1.1}),
            json!({"samplers": ["top_p", "top_k", "temperature"]}),
            json!({"samplers": "kpmt"}),
            json!({"samplers": []}),
        ] {
            for (path, r) in every_route(addr, &extra) {
                assert_eq!(r.status, 200, "{path} {extra}: {}", r.body);
            }
        }
        // At a temperature of 0 a sampler that moves the best candidate still draws.
        for (field, v) in formerly_refused() {
            for (path, r) in every_route(addr, &json!({ field: v, "temperature": 0 })) {
                assert_eq!(r.status, 200, "{path} {field} {v} at T 0: {}", r.body);
            }
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn tfs_z_and_the_samplers_this_server_lacks_stay_named_400s() {
    let addr = start(N_CTX);
    for (path, r) in every_route(addr, &json!({"tfs_z": 0.9})) {
        assert_eq!(r.status, 400, "{path}: {}", r.body);
        let e = &r.json()["error"];
        assert_eq!(e["param"], "tfs_z", "{path}: {e}");
        let message = e["message"].as_str().expect("a message");
        assert!(
            message.contains("removed from llama.cpp"),
            "{path}: the message says why: {message}"
        );
    }
    for name in ["adaptive_p", "infill"] {
        for (path, r) in every_route(addr, &json!({"samplers": [name, "temperature"]})) {
            assert_eq!(r.status, 400, "{path} {name}: {}", r.body);
            assert_eq!(r.json()["error"]["param"], "samplers", "{path} {name}");
        }
    }
    for (path, r) in every_route(addr, &json!({"samplers": ["top_k", "warmth"]})) {
        assert_eq!(r.status, 400, "{path}: {}", r.body);
        assert_eq!(r.json()["error"]["param"], "samplers", "{path}");
    }
}

/// The ids of a `/completion` of `body` with `return_tokens`, which must be served.
fn ids_of(addr: SocketAddr, body: &Value) -> Vec<u64> {
    let mut b = body.clone();
    b["return_tokens"] = json!(true);
    let r = post(addr, "/completion", &b);
    assert_eq!(r.status, 200, "{b}: {}", r.body);
    r.json()["tokens"]
        .as_array()
        .unwrap_or_else(|| panic!("no tokens: {b}"))
        .iter()
        .map(|t| t.as_u64().expect("an id"))
        .collect()
}

/// A sampled `/completion` of `BRANCHY`.
fn sampled(n_predict: usize, temperature: f64, seed: u64) -> Value {
    json!({"prompt": BRANCHY, "n_predict": n_predict, "temperature": temperature, "seed": seed})
}

#[test]
#[ignore = "gate: just gate-serve"]
fn the_off_values_draw_what_a_request_without_them_draws() {
    let (factory, _) = recording();
    let addr = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    let off = json!({
        "typical_p": 1.0, "mirostat": 0, "mirostat_tau": 5.0, "mirostat_eta": 0.1,
        "dry_multiplier": 0.0, "dry_base": 1.75, "dry_allowed_length": 2,
        "dry_penalty_last_n": 64, "dry_sequence_breakers": ["\n", ":", "\"", "*"],
        "xtc_probability": 0.0, "xtc_threshold": 0.1, "top_n_sigma": -1.0,
        "dynatemp_range": 0.0, "dynatemp_exponent": 1.0, "penalize_nl": true,
        "samplers": ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p",
                     "xtc", "temperature"],
    });
    for temperature in [0.8, 1.2] {
        for seed in 1..=6u64 {
            let body = sampled(24, temperature, seed);
            let plain = ids_of(addr, &body);
            let with_off = ids_of(addr, &with(body.clone(), &off));
            assert_eq!(with_off, plain, "T {temperature}, seed {seed}");
        }
    }
}

#[test]
#[ignore = "gate: just gate-serve"]
fn a_sampler_that_is_on_moves_the_draws_under_one_seed() {
    let (factory, _) = recording();
    let addr = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    // Each at a value that cuts or reshapes the mock's rows, at a temperature that spreads them.
    let on = [
        json!({"typical_p": 0.05}),
        json!({"top_n_sigma": 0.5}),
        json!({"xtc_probability": 1.0, "xtc_threshold": 0.05}),
        json!({"dynatemp_range": 1.5, "dynatemp_exponent": 2.0}),
        json!({"mirostat": 1, "mirostat_tau": 1.0}),
        json!({"mirostat": 2, "mirostat_tau": 0.5}),
        json!({"dry_multiplier": 5.0, "dry_allowed_length": 1}),
        json!({"samplers": ["temperature", "top_k"], "top_k": 2}),
    ];
    for extra in on {
        let mut moved = None;
        for seed in 1..=12u64 {
            let body = sampled(32, 1.3, seed);
            let plain = ids_of(addr, &body);
            let got = ids_of(addr, &with(body, &extra));
            if got != plain {
                moved = Some(seed);
                break;
            }
        }
        assert!(moved.is_some(), "{extra} moved no draw over 12 seeds");
    }
}

/// A sampler that moves the best candidate draws at a temperature of 0 too, where an unpenalized
/// request is the engine's argmax: DRY and XTC change the greedy ids, and a request that sets
/// none of them still takes the argmax (it is the plain ids, whatever the seed).
#[test]
#[ignore = "gate: just gate-serve"]
fn a_sampler_that_moves_the_best_candidate_draws_at_temperature_zero() {
    let (factory, seen) = recording();
    let addr = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    let greedy = |seed: u64| sampled(32, 0.0, seed);
    let plain = ids_of(addr, &greedy(1));
    assert_eq!(
        plain,
        ids_of(addr, &greedy(2)),
        "greedy ids do not depend on the seed"
    );
    assert!(
        seen.lock().expect("the log").is_empty(),
        "a plain greedy request built a sampler"
    );
    for extra in [
        json!({"dry_multiplier": 50.0, "dry_allowed_length": 1}),
        json!({"xtc_probability": 1.0, "xtc_threshold": 0.05}),
    ] {
        let got = ids_of(addr, &with(greedy(1), &extra));
        assert_ne!(got, plain, "{extra} left the greedy ids as they were");
        assert!(
            !seen.lock().expect("the log").is_empty(),
            "{extra}: no sampler was built"
        );
        seen.lock().expect("the log").clear();
    }
}

/// The history a draw is handed is the prompt's last `max(repeat_last_n, dry_penalty_last_n)`
/// ids (the penalties' window, or DRY's when it is on and longer), cached part included.
#[test]
#[ignore = "gate: just gate-serve"]
fn a_draw_reads_the_longer_of_the_penalty_and_dry_windows() {
    let lens: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&lens);
    let inner = serve::sampling::sampler_factory();
    let factory: SamplerFactory = Arc::new(
        move |p: &SamplingParams| -> Result<Sampler, SamplerRefused> {
            let mut draw = inner(p)?;
            let log = Arc::clone(&log);
            Ok(Box::new(move |logits: &[f32], history: &[u32]| {
                log.lock().expect("the log").push(history.len());
                draw(logits, history)
            }))
        },
    );
    let addr = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    let prompt = "ab".repeat(150);
    let first_history = |extra: Value| -> usize {
        lens.lock().expect("the log").clear();
        let body = with(
            json!({"prompt": prompt, "n_predict": 1, "temperature": 0.8, "seed": 3}),
            &extra,
        );
        let r = post(addr, "/completion", &body);
        assert_eq!(r.status, 200, "{extra}: {}", r.body);
        let got = lens.lock().expect("the log");
        *got.first()
            .unwrap_or_else(|| panic!("{extra}: the sampler drew nothing"))
    };
    // The penalties' window alone.
    assert_eq!(first_history(json!({})), 64);
    assert_eq!(
        first_history(json!({"repeat_last_n": 20, "repeat_penalty": 1.1})),
        20
    );
    // DRY's, when it is longer, and the penalties', when that is.
    assert_eq!(
        first_history(json!({"dry_multiplier": 0.8, "dry_penalty_last_n": 200})),
        200
    );
    assert_eq!(
        first_history(json!({"dry_multiplier": 0.8, "dry_penalty_last_n": 10})),
        64
    );
    // DRY off (multiplier 0) leaves the window as it was.
    assert_eq!(
        first_history(json!({"dry_multiplier": 0.0, "dry_penalty_last_n": 200})),
        64
    );
}

#[test]
#[ignore = "gate: just gate-serve"]
fn the_fields_reach_the_sampler_as_llama_server_reads_them() {
    let (factory, seen) = recording();
    let addr = start_sampling(Box::new(MockEngine::new(N_CTX)), 1, factory);
    let at = |extra: Value| sampling_of(addr, &seen, &extra).extras;

    // A request that sets none: every sampler off, the default order.
    assert_eq!(at(json!({})), Extras::default());

    let x = at(json!({
        "typical_p": 0.7, "top_n_sigma": 1.5, "xtc_probability": 0.4, "xtc_threshold": 0.2,
        "dynatemp_range": 0.5, "dynatemp_exponent": 2.0, "mirostat": 2, "mirostat_tau": 4.0,
        "mirostat_eta": 0.3,
    }));
    assert_eq!(x.typical_p, 0.7);
    assert_eq!(x.top_n_sigma, 1.5);
    assert_eq!(x.xtc_probability, 0.4);
    assert_eq!(x.xtc_threshold, 0.2);
    assert_eq!(x.dynatemp_range, 0.5);
    assert_eq!(x.dynatemp_exponent, 2.0);
    assert_eq!(x.mirostat, Mirostat::V2);
    assert_eq!(x.mirostat_tau, 4.0);
    assert_eq!(x.mirostat_eta, 0.3);

    // llama-server's clamps: mirostat to 0..=2, XTC to 0..=1.
    let x = at(json!({"mirostat": 9, "xtc_probability": 3.0, "xtc_threshold": -1.0}));
    assert_eq!(x.mirostat, Mirostat::V2);
    assert_eq!(x.xtc_probability, 1.0);
    assert_eq!(x.xtc_threshold, 0.0);
    assert_eq!(at(json!({"mirostat": -4})).mirostat, Mirostat::Off);

    // DRY: on at a multiplier and a window, with llama-server's defaults for the rest and its
    // four default breakers as the vocabulary's one-byte tokens.
    let dry = at(json!({"dry_multiplier": 0.8})).dry.expect("DRY is on");
    assert_eq!(dry.multiplier, 0.8);
    assert_eq!(dry.base, 1.75);
    assert_eq!(dry.allowed_length, 2);
    assert_eq!(dry.penalty_last_n, 64);
    for byte in *b"\n:\"*" {
        assert!(
            dry.breakers.is_single(BYTE0 + u32::from(byte)),
            "the default breaker {byte:#x} is a one-token breaker"
        );
    }
    assert!(!dry.breakers.is_single(BYTE0 + u32::from(b'a')));
    // A base below 1 is the default; a multiplier or window of 0, or mirostat, turns it off.
    assert_eq!(
        at(json!({"dry_multiplier": 0.8, "dry_base": 0.5}))
            .dry
            .expect("on")
            .base,
        1.75
    );
    assert!(at(json!({"dry_multiplier": 0.0})).dry.is_none());
    assert!(
        at(json!({"dry_multiplier": 0.8, "dry_penalty_last_n": 0}))
            .dry
            .is_none()
    );
    assert!(
        at(json!({"dry_multiplier": 0.8, "mirostat": 1}))
            .dry
            .is_none()
    );
    // A custom breaker is the token that holds it.
    let custom = at(json!({"dry_multiplier": 0.8, "dry_sequence_breakers": ["b"]}))
        .dry
        .expect("on");
    assert!(custom.breakers.is_single(BYTE0 + u32::from(b'b')));
    assert!(!custom.breakers.is_single(BYTE0 + u32::from(b'\n')));

    // `penalize_nl` false exempts the newline token only while a penalty changes a logit.
    let newline = BYTE0 + u32::from(b'\n');
    assert_eq!(
        at(json!({"penalize_nl": false, "repeat_penalty": 1.1})).penalty_exempt,
        Some(newline)
    );
    assert_eq!(
        at(json!({"penalize_nl": false, "presence_penalty": 0.3})).penalty_exempt,
        Some(newline)
    );
    assert_eq!(at(json!({"penalize_nl": false})).penalty_exempt, None);
    assert_eq!(
        at(json!({"penalize_nl": true, "repeat_penalty": 1.1})).penalty_exempt,
        None
    );
    assert_eq!(at(json!({"repeat_penalty": 1.1})).penalty_exempt, None);

    // The order: the request's stages, in its order, as the chain gets them.
    assert_eq!(
        at(json!({"samplers": ["top_p", "top_k", "temperature"]})).order,
        Some(vec![Stage::TopP, Stage::TopK, Stage::Temperature])
    );
    assert_eq!(
        at(json!({"samplers": "edskypmxt"})).order,
        Some(vec![
            Stage::Penalties,
            Stage::Dry,
            Stage::TopNSigma,
            Stage::TopK,
            Stage::TypicalP,
            Stage::TopP,
            Stage::MinP,
            Stage::Xtc,
            Stage::Temperature,
        ])
    );
    assert_eq!(at(json!({"samplers": []})).order, Some(Vec::new()));
}

/// A draft that is right two of every three ids, three ids a pass.
fn drafting() -> DraftMock {
    DraftMock::new(N_CTX).with_sampled_draft(3, 2, 3)
}

#[test]
#[ignore = "gate: just gate-serve"]
fn a_stateful_sampler_takes_the_same_ids_drafted_as_plain() {
    let dlog = Arc::new(Mutex::new(Vec::new()));
    let plog = Arc::new(Mutex::new(Vec::new()));
    let drafted = start_sampling(
        Box::new(drafting().logged(Arc::clone(&dlog))),
        1,
        serve::sampling::sampler_factory(),
    );
    let plain = start_sampling(
        Box::new(drafting().without_sampled().logged(Arc::clone(&plog))),
        1,
        serve::sampling::sampler_factory(),
    );
    // Mirostat 1 and 2 (`mu` moves with every kept id), XTC (its own stream), DRY (a window over
    // the ids kept so far, the prompt's tail included), and the rest of the chain beside them.
    let cases = [
        json!({"mirostat": 1, "mirostat_tau": 2.0}),
        json!({"mirostat": 2, "mirostat_tau": 1.0, "mirostat_eta": 0.3}),
        json!({"xtc_probability": 0.7, "xtc_threshold": 0.05}),
        json!({"dry_multiplier": 4.0, "dry_allowed_length": 1, "dry_penalty_last_n": 32}),
        json!({"typical_p": 0.6, "top_n_sigma": 2.0, "dynatemp_range": 1.0}),
        json!({"penalize_nl": false, "repeat_penalty": 1.2, "top_k": 3,
               "samplers": ["top_k", "penalties", "temperature"]}),
    ];
    let passes = |log: &Mutex<Vec<MockCall>>| {
        let calls = std::mem::take(&mut *log.lock().expect("the call log"));
        calls.iter().filter(|&&c| c == MockCall::Sampled).count()
    };
    for extra in cases {
        let mut moved = false;
        for seed in 1..=6u64 {
            let body = with(sampled(40, 1.0, seed), &extra);
            let want = ids_of(plain, &body);
            let got = ids_of(drafted, &body);
            assert_eq!(got, want, "{extra}, seed {seed}");
            moved |= got != ids_of(plain, &sampled(40, 1.0, seed));
        }
        assert!(
            passes(&dlog) > 0,
            "{extra}: no drafted pass ran, nothing was compared"
        );
        assert_eq!(passes(&plog), 0, "{extra}: the plain twin ran a pass");
        assert!(moved, "{extra}: the sampler moved no id off the plain draw");
    }
}
