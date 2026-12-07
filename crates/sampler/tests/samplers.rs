//! Gate for the samplers beyond the five of the plain path (typical-p, mirostat 1 and 2, DRY, XTC,
//! top-n-sigma, dynamic temperature), the newline exemption of the penalties and the chain order:
//! each against numbers worked out by hand from llama.cpp's definition (`src/llama-sampler.cpp`,
//! commit 610149b69, 2026-12-07), its off value against the untouched row, its edge cases, and
//! the chain against the plain path where the two must agree.
//!
//! The rows are `ln` of a probability list, so the softmax of a row is that list: `P4` is
//! `[0.5, 0.3, 0.15, 0.05]`, whose entropy is
//! `H = 0.5*0.6931 + 0.3*1.2040 + 0.15*1.8971 + 0.05*2.9957 = 1.14212` nats.
//!
//! Pure host code — no box resources, so no `hw_` prefix and no `#[ignore]`.

use sampler::{Breakers, Dry, Extras, Mirostat, Sampler, SamplerParams, Stage};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// ---------------------------------------------------------------- allocator

static CALLS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

struct Counting;

fn count() {
    if COUNTING.with(Cell::get) {
        CALLS.fetch_add(1, Relaxed);
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller meets `alloc`'s contract for `l`, and `System` receives it unchanged.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller meets `alloc_zeroed`'s contract for `l`, and `System` receives it
        // unchanged.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: `p` came from this allocator with layout `l` — so from `System` — and the caller
        // meets `realloc`'s contract for `new_size`; `System` receives all three unchanged.
        unsafe { System.realloc(p, l, new_size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from this allocator with layout `l`, so from `System`.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

// ---------------------------------------------------------------- inputs

const P4: [f64; 4] = [0.5, 0.3, 0.15, 0.05];

fn ln(ps: &[f64]) -> Vec<f32> {
    ps.iter().map(|p| p.ln() as f32).collect()
}

/// Temperature 1 and every filter and penalty off.
fn open(seed: u64) -> SamplerParams {
    SamplerParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        repeat_last_n: 0,
        seed,
    }
}

fn build(p: SamplerParams, e: Extras) -> Sampler {
    Sampler::with_extras(p, e).expect("the gate's parameters are valid")
}

/// The ids the last draw chose among, ascending.
fn kept(s: &Sampler) -> Vec<u32> {
    let mut v: Vec<u32> = s.candidates().iter().map(|c| c.id).collect();
    v.sort_unstable();
    v
}

/// The ids among them whose logit is not `-inf`, ascending.
fn finite_kept(s: &Sampler) -> Vec<u32> {
    let mut v: Vec<u32> = s
        .candidates()
        .iter()
        .filter(|c| c.logit > f32::NEG_INFINITY)
        .map(|c| c.id)
        .collect();
    v.sort_unstable();
    v
}

fn logit_of(s: &Sampler, id: u32) -> f32 {
    s.candidates()
        .iter()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("id {id} is not a candidate: {:?}", s.candidates()))
        .logit
}

struct Gen(u64);

impl Gen {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self, sd: f64) -> f32 {
        let s: f64 = (0..4).map(|_| self.unit()).sum::<f64>() - 2.0;
        (s * sd * 3f64.sqrt()) as f32
    }
    fn below(&mut self, n: u64) -> u64 {
        self.u64() % n
    }
}

// ---------------------------------------------------------------- typical-p

/// Scores `|-ln p - H|` for `P4`: p = 0.3 -> |1.2040 - 1.1421| = 0.0619; p = 0.5 -> 0.4490;
/// p = 0.15 -> 0.7550; p = 0.05 -> 1.8536. In that order the mass adds to 0.3, 0.8, 0.95, 1.0, and
/// the set stops at the first prefix whose mass is strictly above `typical_p`.
#[test]
fn typical_p_keeps_the_most_typical_until_the_mass_passes_p() {
    let row = ln(&P4);
    let cases: [(f32, &[u32]); 5] = [
        (0.25, &[1]),          // 0.3 > 0.25 after one
        (0.7, &[0, 1]),        // 0.3 <= 0.7, 0.8 > 0.7
        (0.9, &[0, 1, 2]),     // 0.8 <= 0.9, 0.95 > 0.9
        (0.99, &[0, 1, 2, 3]), // 0.95 <= 0.99, 1.0 > 0.99
        (0.0, &[1]),           // the first one always passes 0
    ];
    for (typical_p, want) in cases {
        let e = Extras {
            typical_p,
            ..Extras::default()
        };
        let mut s = build(open(1), e);
        let id = s.sample(&row, &[]);
        assert_eq!(kept(&s), want, "typical_p {typical_p}");
        assert!(want.contains(&id));
    }
}

/// Four equal logits give four shares of exactly 0.25, so the running mass is exactly 0.25, 0.5,
/// 0.75, 1.0 and meets `typical_p` exactly at 0.25, 0.5 and 0.75: llama.cpp stops only when the
/// mass is strictly above (`cum_sum > p`), so the candidate that makes it equal is not yet enough.
/// The scores tie, and ties keep the lower id first.
#[test]
fn typical_p_stops_only_when_the_mass_is_strictly_above_p() {
    let row = [0.0f32; 4];
    for (typical_p, want) in [
        (0.25, &[0, 1][..]),
        (0.5, &[0, 1, 2][..]),
        (0.75, &[0, 1, 2, 3][..]),
        (0.74, &[0, 1, 2][..]),
    ] {
        let e = Extras {
            typical_p,
            ..Extras::default()
        };
        let mut s = build(open(1), e);
        let _ = s.sample(&row, &[]);
        assert_eq!(kept(&s), want, "typical_p {typical_p}");
    }
}

/// The score, not the probability, orders the set: with `typical_p` 0.25 the 0.3 is kept and the
/// best (0.5) is not.
#[test]
fn typical_p_can_drop_the_best_token() {
    let e = Extras {
        typical_p: 0.25,
        ..Extras::default()
    };
    let mut s = build(open(1), e);
    assert_eq!(s.sample(&ln(&P4), &[]), 1);
    assert!(e_alters_greedy(&s));
}

fn e_alters_greedy(s: &Sampler) -> bool {
    s.extras().alters_greedy(&s.params())
}

// ---------------------------------------------------------------- top-n-sigma

/// Logits `[4, 3, 0, -1, -inf]`: over the four that are not `-inf`, mean = 6/4 = 1.5, squares of
/// the deviations 6.25 + 2.25 + 2.25 + 6.25 = 17, sigma = sqrt(17/4) = 2.0616, max = 4. `n` = 1
/// cuts at 4 - 2.0616 = 1.938 (keeps 4 and 3); `n` = 2 at 4 - 4.123 = -0.123 (keeps 4, 3, 0);
/// `n` = 0.4 at 4 - 0.825 = 3.175 (keeps 4 alone).
/// The cut is on logits: on the softmax (0.717, 0.264, 0.013, 0.005) the same rule would keep
/// only the best.
#[test]
fn top_n_sigma_cuts_the_logits_at_max_minus_n_sigma() {
    let row = [4.0, 3.0, 0.0, -1.0, f32::NEG_INFINITY];
    for (n, want) in [
        (1.0f32, vec![0u32, 1]),
        (2.0, vec![0, 1, 2]),
        (0.4, vec![0]),
    ] {
        let e = Extras {
            top_n_sigma: n,
            ..Extras::default()
        };
        let mut s = build(open(1), e);
        let _ = s.sample(&row, &[]);
        assert_eq!(finite_kept(&s), want, "n {n}");
    }
}

/// `n` of 0 or below, and a row of one candidate, change nothing.
#[test]
fn top_n_sigma_off_and_one_candidate() {
    let row = [4.0, 3.0, 0.0, -1.0];
    for n in [0.0f32, -1.0] {
        let e = Extras {
            top_n_sigma: n,
            ..Extras::default()
        };
        let mut s = build(open(1), e);
        assert!(s.stages().is_none(), "n {n} is off: the plain path");
        let _ = s.sample(&row, &[]);
    }
    let e = Extras {
        top_n_sigma: 1.0,
        ..Extras::default()
    };
    let mut s = build(open(1), e);
    assert_eq!(s.sample(&[7.0], &[]), 0);
}

// ---------------------------------------------------------------- XTC

/// `P4` with `xtc_probability` 1: the tokens at or above the threshold, best first, are removed
/// but the last of them. Threshold 0.1: 0.5, 0.3 and 0.15 are above, the 0.5 and 0.3 go.
/// Threshold 0.25: 0.5 and 0.3 are above, the 0.5 goes. Threshold 0.4: only the best is above;
/// llama.cpp removes nothing then (it needs two above the threshold).
#[test]
fn xtc_removes_all_but_the_last_token_above_the_threshold() {
    let row = ln(&P4);
    for (threshold, want) in [
        (0.1f32, vec![2u32, 3]),
        (0.25, vec![1, 2, 3]),
        (0.4, vec![0, 1, 2, 3]),
    ] {
        let e = Extras {
            xtc_probability: 1.0,
            xtc_threshold: threshold,
            ..Extras::default()
        };
        let mut s = build(open(1), e);
        let _ = s.sample(&row, &[]);
        assert_eq!(kept(&s), want, "threshold {threshold}");
    }
}

/// XTC acts with its probability: over 4000 draws of one seed at 0.5 it fires about half the
/// time (the band is 5 sigma wide of 2000), and at probability 0 or a threshold above 0.5 never.
#[test]
fn xtc_fires_with_its_probability() {
    let row = ln(&P4);
    let fires = |probability: f32, threshold: f32| {
        let e = Extras {
            xtc_probability: probability,
            xtc_threshold: threshold,
            ..Extras::default()
        };
        let mut s = build(open(7), e);
        (0..4000)
            .filter(|_| {
                let _ = s.sample(&row, &[]);
                s.candidates().len() < 4
            })
            .count()
    };
    let half = fires(0.5, 0.1);
    assert!((1920..=2080).contains(&half), "fired {half} of 4000");
    assert_eq!(fires(0.0, 0.1), 0);
    assert_eq!(fires(1.0, 0.6), 0, "a threshold above 0.5 switches XTC off");
    assert_eq!(fires(1.0, 0.1), 4000);
}

/// One candidate is never removed, and a row whose best is below the threshold has nothing above it.
#[test]
fn xtc_needs_two_candidates() {
    let e = Extras {
        xtc_probability: 1.0,
        xtc_threshold: 0.1,
        ..Extras::default()
    };
    let mut s = build(open(1), e);
    assert_eq!(s.sample(&[3.0], &[]), 0);
    // 20 equal logits: each is 0.05, below the threshold 0.1: nothing is above it.
    let _ = s.sample(&[1.0; 20], &[]);
    assert_eq!(s.candidates().len(), 20);
}

// ---------------------------------------------------------------- dynamic temperature

/// Normalized entropy of `P4`: H / ln 4 = 1.14212 / 1.38629 = 0.82386. With temperature 1 and
/// range 0.5 the temperature is `0.5 + (1.5 - 0.5) * 0.82386^exponent`: 1.32386 at exponent 1,
/// `0.5 + 0.67877 = 1.17877` at exponent 2. The chain's order `[temperature, top_k]` leaves the
/// divided logits in the candidates (a temperature that is the last stage is left to the draw).
#[test]
fn dynamic_temperature_follows_the_entropy() {
    let row = ln(&P4);
    for (exponent, want_t) in [(1.0f32, 1.32386f32), (2.0, 1.17877)] {
        let e = Extras {
            dynatemp_range: 0.5,
            dynatemp_exponent: exponent,
            order: Some(vec![Stage::Temperature, Stage::TopK]),
            ..Extras::default()
        };
        let p = SamplerParams {
            top_k: 4,
            ..open(1)
        };
        let mut s = build(p, e);
        let _ = s.sample(&row, &[]);
        for (id, pr) in P4.iter().enumerate() {
            let got = logit_of(&s, id as u32);
            let want = (pr.ln() as f32) / want_t;
            assert!(
                (got - want).abs() < 2e-4,
                "exponent {exponent} id {id}: {got} vs {want}"
            );
        }
    }
}

/// A flat row has the entropy `ln N`: the temperature is `max_temp` (1.5); a row with one
/// candidate left is not touched; at temperature 0 a range still draws (`min_temp` 0).
#[test]
fn dynamic_temperature_edges() {
    let flat = [0.0f32; 8];
    let e = Extras {
        dynatemp_range: 0.5,
        order: Some(vec![Stage::Temperature, Stage::TopK]),
        ..Extras::default()
    };
    let p = SamplerParams {
        top_k: 8,
        ..open(1)
    };
    let mut s = build(p, e.clone());
    let _ = s.sample(&flat, &[]);
    assert!(s.candidates().iter().all(|c| c.logit == 0.0));
    // N = 4, the row [ln .5 ...] at temperature 0, range 0.5: 0 + 0.5 * 0.82386 = 0.41193.
    let p = SamplerParams {
        temperature: 0.0,
        top_k: 4,
        ..open(1)
    };
    let mut s = build(p, e);
    let _ = s.sample(&ln(&P4), &[]);
    let got = logit_of(&s, 0);
    assert!((got - (0.5f64.ln() as f32) / 0.41193).abs() < 3e-4, "{got}");
    assert!(
        s.extras().alters_greedy(&s.params()),
        "a range at temperature 0 samples"
    );
}

// ---------------------------------------------------------------- DRY

fn dry(multiplier: f32, base: f32, allowed: usize, last_n: usize, b: Breakers) -> Extras {
    Extras {
        dry: Some(Dry {
            multiplier,
            base,
            allowed_length: allowed,
            penalty_last_n: last_n,
            breakers: Arc::new(b),
        }),
        order: Some(vec![Stage::Dry]),
        ..Extras::default()
    }
}

/// History `1 2 3 4 1 2 3`: the suffix `1 2 3` recurs, so a 4 would extend a repeat of 3:
/// `0.8 * 1.75^(3 - 2)` = 1.4 off token 4's logit 2.0 (to 0.6, below token 5's 1.0). Everything
/// else keeps its logit.
#[test]
fn dry_lowers_the_token_that_extends_a_repeat() {
    let mut row = vec![0.0f32; 6];
    row[4] = 2.0;
    row[5] = 1.0;
    let history = [1, 2, 3, 4, 1, 2, 3];
    let mut s = build(open(1), dry(0.8, 1.75, 2, 64, Breakers::none()));
    let _ = s.sample(&row, &history);
    assert!((logit_of(&s, 4) - 0.6).abs() < 1e-6, "{}", logit_of(&s, 4));
    for id in [0, 1, 2, 3, 5] {
        assert_eq!(logit_of(&s, id), row[id as usize], "id {id}");
    }
    // Greedy: the best after DRY is token 5; without DRY it is token 4.
    let p = SamplerParams {
        temperature: 0.0,
        ..open(1)
    };
    let mut greedy = Sampler::with_extras(
        p,
        Extras {
            order: None,
            ..dry(0.8, 1.75, 2, 64, Breakers::none())
        },
    )
    .expect("valid");
    assert_eq!(greedy.sample(&row, &history), 5);
    assert_eq!(Sampler::new(p).expect("valid").sample(&row, &history), 4);
}

/// `1 2 3 1 2 3 1 2`: 3 would extend a repeat of 5, `0.8 * 1.75^3` = 4.2875.
#[test]
fn dry_penalty_grows_with_the_repeat() {
    let mut row = vec![0.0f32; 4];
    row[3] = 5.0;
    let mut s = build(open(1), dry(0.8, 1.75, 2, 64, Breakers::none()));
    let _ = s.sample(&row, &[1, 2, 3, 1, 2, 3, 1, 2]);
    assert!((logit_of(&s, 3) - (5.0 - 4.2875)).abs() < 1e-5);
}

/// The off values leave the row: multiplier 0, base below 1, a window of 0, and a history no
/// longer than `allowed_length`; an empty breaker list is a DRY with no breaker.
#[test]
fn dry_off_values_and_edges() {
    let row = [1.0f32, 2.0, 3.0, 4.0];
    let history = [1, 2, 3, 1, 2, 3, 1, 2];
    for (name, e) in [
        ("multiplier 0", dry(0.0, 1.75, 2, 64, Breakers::none())),
        ("base below 1", dry(0.8, 0.5, 2, 64, Breakers::none())),
        ("window 0", dry(0.8, 1.75, 2, 0, Breakers::none())),
    ] {
        let mut s = build(open(1), Extras { order: None, ..e });
        assert!(s.stages().is_none(), "{name}: the plain path");
        let _ = s.sample(&row, &history);
    }
    let mut s = build(open(1), dry(0.8, 1.75, 2, 64, Breakers::none()));
    let _ = s.sample(&row, &[1, 2]);
    for (id, &l) in row.iter().enumerate() {
        assert_eq!(logit_of(&s, id as u32), l, "a history of 2 <= allowed 2");
    }
    let _ = s.sample(&row, &[]);
    assert_eq!(s.candidates().len(), 4, "an empty history");
}

/// A breaker keeps a repeat from running through it, and is not penalized itself.
#[test]
fn dry_breakers_end_a_repeat() {
    let mut row = vec![0.0f32; 4];
    row[3] = 5.0;
    let history = [1, 2, 3, 1, 2, 3, 1, 2];
    let mut b = Breakers::none();
    b.add(3, Vec::new());
    let mut s = build(open(1), dry(0.8, 1.75, 2, 64, b));
    let _ = s.sample(&row, &history);
    assert_eq!(logit_of(&s, 3), 5.0, "the breaker itself is not penalized");
    let mut b = Breakers::none();
    b.add(1, Vec::new());
    let mut s = build(open(1), dry(0.8, 1.75, 2, 64, b));
    let _ = s.sample(&row, &history);
    assert_eq!(
        logit_of(&s, 3),
        5.0,
        "a breaker one token back leaves no repeat"
    );
}

/// DRY on a candidate list (a custom order that cut the row first) lowers the same logit.
#[test]
fn dry_on_a_list_equals_dry_on_the_row() {
    let mut row = vec![0.0f32; 6];
    row[4] = 2.0;
    row[5] = 1.0;
    let history = [1, 2, 3, 4, 1, 2, 3];
    let p = SamplerParams {
        top_k: 5,
        ..open(1)
    };
    let e = Extras {
        order: Some(vec![Stage::TopK, Stage::Dry]),
        ..dry(0.8, 1.75, 2, 64, Breakers::none())
    };
    let mut s = build(p, e);
    let _ = s.sample(&row, &history);
    assert!((logit_of(&s, 4) - 0.6).abs() < 1e-6);
}

// ---------------------------------------------------------------- mirostat

fn miro(version: Mirostat, tau: f32, eta: f32) -> Extras {
    Extras {
        mirostat: version,
        mirostat_tau: tau,
        mirostat_eta: eta,
        ..Extras::default()
    }
}

/// Mirostat 2 with tau 1 and eta 0.5 over `P4` (surprises 1.0, 1.737, 2.737, 4.322 bits),
/// `mu` 2: a token whose surprise is above `mu` goes, so the 0.15 and 0.05 go and the kept two
/// renormalize to 0.625 and 0.375. Drawing the first: `mu = 2 - 0.5 * (0.678 - 1) = 2.161`; the
/// second: `mu = 2 - 0.5 * (1.415 - 1) = 1.7925`. The test walks 40 steps with its own copy of
/// those two rules (kept count from the surprises and `mu`, `mu` from the drawn token's share).
#[test]
fn mirostat_two_moves_mu_by_the_surprise_of_the_draw() {
    let row = ln(&P4);
    let (tau, eta) = (1.0f64, 0.5f64);
    let mut s = build(open(3), miro(Mirostat::V2, tau as f32, eta as f32));
    assert_eq!(s.mirostat_mu(), Some(2.0));
    let mut mu = 2.0f64;
    for step in 0..40 {
        let id = s.sample(&row, &[]);
        let keep = P4.iter().position(|p| -p.log2() > mu).unwrap_or(4).max(1);
        assert_eq!(s.candidates().len(), keep, "step {step}, mu {mu}");
        let share = P4[id as usize] / P4[..keep].iter().sum::<f64>();
        mu -= eta * (-share.log2() - tau);
        let got = s.mirostat_mu().expect("mirostat");
        assert!((got - mu).abs() < 1e-5, "step {step}: mu {got} vs {mu}");
    }
}

/// Mirostat 1, tau 0.5, eta 0.1, `mu` 1, over `P4` (V = 4): the Zipf fit over the three steps
/// i = 0, 1, 2 has `t_i` = ln 2, ln 1.5, ln(4/3) = 0.6931, 0.4055, 0.2877 and `b_i` = ln(p_i/p_i+1)
/// = 0.5108, 0.6931, 1.0986: `sum t b` = 0.9512, `sum t^2` = 0.7276, `s` = 1.3072, `eps` = 0.3072.
/// `k = (0.3072 * 2^1 / (1 - 4^-0.3072))^(1/1.3072)` = (0.6144 / 0.3468)^0.7650 = 1.549: one
/// candidate, the best, with a share of 1 (0 bits): `mu = 1 - 0.1 * (0 - 0.5) = 1.05`. At tau 2
/// (`mu` 4): `k = (0.3072 * 16 / 0.3468)^0.7650` = 7.6: every candidate is kept.
#[test]
fn mirostat_one_estimates_k_from_the_fit() {
    let row = ln(&P4);
    let mut s = build(open(3), miro(Mirostat::V1, 0.5, 0.1));
    assert_eq!(s.sample(&row, &[]), 0);
    assert_eq!(s.candidates().len(), 1);
    let mu = s.mirostat_mu().expect("mirostat");
    assert!((mu - 1.05).abs() < 1e-6, "{mu}");
    let mut s = build(open(3), miro(Mirostat::V1, 2.0, 0.1));
    let _ = s.sample(&row, &[]);
    assert_eq!(s.candidates().len(), 4);
}

/// Mirostat ignores the penalties, top-k and the rest of the chain (llama.cpp builds a chain of
/// temperature and mirostat when it is on): `top_k` 1 and `min_p` 0.9 keep two candidates here.
#[test]
fn mirostat_ignores_the_other_samplers() {
    let p = SamplerParams {
        top_k: 1,
        min_p: 0.9,
        ..open(3)
    };
    let mut s = build(p, miro(Mirostat::V2, 1.0, 0.5));
    let _ = s.sample(&ln(&P4), &[]);
    assert_eq!(s.candidates().len(), 2);
}

/// At temperature 0 the candidates are the best alone, and mirostat answers the argmax.
#[test]
fn mirostat_at_temperature_zero_is_greedy() {
    let p = SamplerParams {
        temperature: 0.0,
        ..open(3)
    };
    for v in [Mirostat::V1, Mirostat::V2] {
        let mut s = build(p, miro(v, 5.0, 0.1));
        assert_eq!(s.sample(&[1.0, 4.0, 2.0], &[]), 1);
        assert!(!s.extras().alters_greedy(&p));
    }
}

// ---------------------------------------------------------------- penalize_nl

/// Row `[2.0, 1.4, 1.8]`, history `[0, 2]`, repeat penalty 2: tokens 0 and 2 become 1.0 and 0.9,
/// the best is token 1 (1.4). With token 2 exempt (the newline) it keeps 1.8 and is the best.
#[test]
fn the_exempt_token_keeps_its_logit_through_the_penalties() {
    let row = [2.0f32, 1.4, 1.8];
    let p = SamplerParams {
        temperature: 0.0,
        repeat_penalty: 2.0,
        repeat_last_n: 8,
        ..open(1)
    };
    let mut s = build(p, Extras::default());
    assert_eq!(s.sample(&row, &[0, 2]), 1);
    let mut s = build(
        p,
        Extras {
            penalty_exempt: Some(2),
            ..Extras::default()
        },
    );
    assert_eq!(s.sample(&row, &[0, 2]), 2);
    assert!(
        s.stages().is_none(),
        "the exemption stays on the plain path"
    );
}

/// The same on a candidate list: `[top_k, penalties]` cuts the row first.
#[test]
fn the_exempt_token_keeps_its_logit_on_a_list() {
    let row = [2.0f32, 1.4, 1.8, -5.0];
    let p = SamplerParams {
        temperature: 0.0,
        top_k: 3,
        repeat_penalty: 2.0,
        repeat_last_n: 8,
        ..open(1)
    };
    let order = Some(vec![Stage::TopK, Stage::Penalties, Stage::Temperature]);
    let mut s = build(
        p,
        Extras {
            order: order.clone(),
            ..Extras::default()
        },
    );
    assert_eq!(s.sample(&row, &[0, 2]), 1);
    let mut s = build(
        p,
        Extras {
            penalty_exempt: Some(2),
            order,
            ..Extras::default()
        },
    );
    assert_eq!(s.sample(&row, &[0, 2]), 2);
}

// ---------------------------------------------------------------- order

/// `P4`, `top_k` 2, `top_p` 0.55. Top-k first keeps ids 0 and 1, whose shares renormalize to 0.625
/// and 0.375: the 0.625 passes 0.55 alone, one candidate. Top-p first over all four: 0.5 < 0.55,
/// 0.8 >= 0.55, two candidates, and top-k 2 keeps both.
#[test]
fn the_order_of_the_chain_is_the_requests() {
    let p = SamplerParams {
        top_k: 2,
        top_p: 0.55,
        ..open(1)
    };
    let row = ln(&P4);
    let run = |order: Vec<Stage>| {
        let mut s = build(
            p,
            Extras {
                order: Some(order),
                ..Extras::default()
            },
        );
        let _ = s.sample(&row, &[]);
        kept(&s)
    };
    assert_eq!(run(vec![Stage::TopK, Stage::TopP]), vec![0]);
    assert_eq!(run(vec![Stage::TopP, Stage::TopK]), vec![0, 1]);
    // A stage the list does not name does not run: top-p alone keeps two, top-k's cut is absent.
    assert_eq!(run(vec![Stage::TopP]), vec![0, 1]);
    assert_eq!(run(vec![Stage::TopK]), vec![0, 1]);
    assert_eq!(run(vec![]), vec![0, 1, 2, 3], "an empty list runs nothing");
}

/// Temperature before top-p changes the mass: `P4` at temperature 0.5 has shares proportional to
/// `p^2` = 0.25, 0.09, 0.0225, 0.0025 over 0.365: 0.685, 0.247, 0.062, 0.007. Top-p 0.9 after it
/// keeps ids 0 and 1 (0.685, 0.932); before it (shares of `P4`: 0.5, 0.8, 0.95) it keeps 0, 1, 2.
#[test]
fn temperature_before_top_p_sharpens_what_top_p_sees() {
    let p = SamplerParams {
        temperature: 0.5,
        top_p: 0.9,
        ..open(1)
    };
    let row = ln(&P4);
    let run = |order: Vec<Stage>| {
        let mut s = build(
            p,
            Extras {
                order: Some(order),
                ..Extras::default()
            },
        );
        let _ = s.sample(&row, &[]);
        kept(&s)
    };
    assert_eq!(run(vec![Stage::Temperature, Stage::TopP]), vec![0, 1]);
    assert_eq!(run(vec![Stage::TopP, Stage::Temperature]), vec![0, 1, 2]);
}

/// A chain that is the default order with a sampler that cannot fire draws the plain path's ids:
/// XTC at a probability of `f32::MIN_POSITIVE` is on (so the chain runs) and almost never acts,
/// and the order is llama-server's default. Over 40 parameter sets and 200 draws each.
#[test]
fn the_default_order_chain_equals_the_plain_path() {
    let mut g = Gen(0xC0FFEE);
    for case in 0..40 {
        let n = 20 + g.below(300) as usize;
        let p = SamplerParams {
            temperature: [0.0, 0.3, 0.8, 1.0, 1.7][g.below(5) as usize],
            top_k: [0, 1, 5, 40][g.below(4) as usize],
            top_p: [1.0, 0.95, 0.5][g.below(3) as usize],
            min_p: [0.0, 0.05, 0.3][g.below(3) as usize],
            repeat_penalty: [1.0, 1.2, 0.9][g.below(3) as usize],
            frequency_penalty: [0.0, 0.1][g.below(2) as usize],
            presence_penalty: [0.0, 0.2][g.below(2) as usize],
            repeat_last_n: [0, 8, 64][g.below(3) as usize],
            seed: case,
        };
        let mut plain = Sampler::new(p).expect("valid");
        let e = Extras {
            xtc_probability: f32::MIN_POSITIVE,
            xtc_threshold: 0.1,
            ..Extras::default()
        };
        let mut chain = build(p, e);
        assert!(plain.stages().is_none() && chain.stages().is_some());
        let mut history: Vec<u32> = (0..10).map(|i| i * 3 % 17).collect();
        for step in 0..200 {
            let row: Vec<f32> = (0..n)
                .map(|i| match (i + step) % 23 {
                    0 => f32::NEG_INFINITY,
                    1 => 0.5,
                    2 => 0.5,
                    _ => g.normal(2.0),
                })
                .collect();
            let a = plain.sample(&row, &history);
            let b = chain.sample(&row, &history);
            assert_eq!(a, b, "case {case} step {step} params {p:?}");
            history.push(a);
        }
    }
}

// ---------------------------------------------------------------- off values and edges

/// Each sampler at its off value is the plain path: the same draws as `Sampler::new`, no stages.
#[test]
fn off_values_take_the_plain_path_and_draw_what_it_draws() {
    let p = SamplerParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        seed: 5,
        ..open(5)
    };
    let row: Vec<f32> = (0..200).map(|i| ((i * 37 % 101) as f32) / 20.0).collect();
    let offs = [
        Extras::default(),
        Extras {
            typical_p: 1.0,
            ..Extras::default()
        },
        Extras {
            typical_p: 1.5,
            ..Extras::default()
        },
        Extras {
            top_n_sigma: 0.0,
            ..Extras::default()
        },
        Extras {
            top_n_sigma: -1.0,
            ..Extras::default()
        },
        Extras {
            xtc_probability: 0.0,
            ..Extras::default()
        },
        Extras {
            xtc_probability: 1.0,
            xtc_threshold: 0.6,
            ..Extras::default()
        },
        Extras {
            dynatemp_range: 0.0,
            ..Extras::default()
        },
        Extras {
            mirostat: Mirostat::Off,
            ..Extras::default()
        },
        Extras {
            order: Some(Stage::DEFAULT_ORDER.to_vec()),
            ..Extras::default()
        },
        Extras {
            order: Some(vec![
                Stage::TopK,
                Stage::TopP,
                Stage::MinP,
                Stage::Temperature,
            ]),
            ..Extras::default()
        },
    ];
    let mut base = Sampler::new(p).expect("valid");
    let want: Vec<u32> = (0..64).map(|_| base.sample(&row, &[])).collect();
    for (i, e) in offs.into_iter().enumerate() {
        let mut s = build(p, e);
        assert!(s.stages().is_none(), "off value {i} is the plain path");
        let got: Vec<u32> = (0..64).map(|_| s.sample(&row, &[])).collect();
        assert_eq!(got, want, "off value {i}");
    }
}

/// Every sampler on, over rows of 0, 1 and 2 candidates, `-inf` and NaN rows, and ties: no
/// panic, an id inside the row.
#[test]
fn every_sampler_survives_degenerate_rows() {
    let rows: Vec<Vec<f32>> = vec![
        vec![],
        vec![1.0],
        vec![f32::NEG_INFINITY],
        vec![f32::NAN],
        vec![1.0, 1.0],
        vec![f32::NEG_INFINITY; 5],
        vec![f32::NAN; 5],
        vec![f32::INFINITY, 1.0, 2.0],
        vec![0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, 3.0],
        vec![2.0; 50],
    ];
    let mut b = Breakers::none();
    b.add(1, Vec::new());
    let all = || Extras {
        typical_p: 0.7,
        top_n_sigma: 1.0,
        xtc_probability: 1.0,
        xtc_threshold: 0.1,
        dynatemp_range: 0.5,
        dry: Some(Dry {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 1,
            penalty_last_n: 16,
            breakers: Arc::new(b.clone()),
        }),
        ..Extras::default()
    };
    let p = SamplerParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        repeat_penalty: 1.1,
        repeat_last_n: 8,
        ..open(9)
    };
    let history = [0, 1, 0, 1, 0, 1];
    for (r, row) in rows.iter().enumerate() {
        for (what, e) in [
            ("all", all()),
            ("mirostat 1", miro(Mirostat::V1, 5.0, 0.1)),
            ("mirostat 2", miro(Mirostat::V2, 5.0, 0.1)),
            (
                "reversed",
                Extras {
                    order: Some(Stage::DEFAULT_ORDER.iter().rev().copied().collect()),
                    ..all()
                },
            ),
        ] {
            let mut s = build(p, e);
            for _ in 0..3 {
                let id = s.sample(row, &history);
                assert!(
                    (id as usize) < row.len().max(1),
                    "{what} row {r}: id {id} of {}",
                    row.len()
                );
            }
        }
    }
}

/// What the request's own values make of the chain, for the server's gates.
#[test]
fn the_predicates_the_server_reads() {
    let p = SamplerParams {
        temperature: 0.0,
        ..open(1)
    };
    let none = Extras::default();
    assert!(none.reads_best_only(&p));
    assert!(!none.alters_greedy(&p));
    assert_eq!(none.dry_window(), 0);
    for (name, e, greedy_altered) in [
        (
            "typical_p",
            Extras {
                typical_p: 0.9,
                ..Extras::default()
            },
            true,
        ),
        (
            "top_n_sigma",
            Extras {
                top_n_sigma: 1.0,
                ..Extras::default()
            },
            false,
        ),
        (
            "xtc",
            Extras {
                xtc_probability: 0.5,
                ..Extras::default()
            },
            true,
        ),
        (
            "dynatemp",
            Extras {
                dynatemp_range: 0.5,
                ..Extras::default()
            },
            true,
        ),
        ("dry", dry(1.0, 1.75, 2, 128, Breakers::none()), true),
        ("mirostat", miro(Mirostat::V2, 5.0, 0.1), false),
    ] {
        assert!(!e.reads_best_only(&p), "{name} reads the whole row");
        assert_eq!(e.alters_greedy(&p), greedy_altered, "{name}");
    }
    assert_eq!(dry(1.0, 1.75, 2, 128, Breakers::none()).dry_window(), 128);
    assert_eq!(dry(0.0, 1.75, 2, 128, Breakers::none()).dry_window(), 0);
    // An order of the same five samplers in another order reads the whole row; one without
    // temperature draws at 1, also at a temperature of 0.
    let reordered = Extras {
        order: Some(vec![Stage::TopP, Stage::TopK, Stage::Temperature]),
        ..Extras::default()
    };
    let hot = SamplerParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        ..open(1)
    };
    assert!(!reordered.reads_best_only(&hot));
    assert!(Extras::default().reads_best_only(&hot));
    let no_temperature = Extras {
        order: Some(vec![Stage::TopK]),
        ..Extras::default()
    };
    assert!(no_temperature.alters_greedy(&p));
}

// ---------------------------------------------------------------- cost

/// After the first call (which sizes the scratch) a call allocates nothing, with every sampler on.
#[test]
fn the_chain_allocates_nothing_after_the_first_call() {
    let mut g = Gen(77);
    let n = 5000;
    let row: Vec<f32> = (0..n).map(|_| g.normal(2.0)).collect();
    let history: Vec<u32> = (0..200).map(|i| (i * 7 % 50) as u32).collect();
    let mut b = Breakers::none();
    b.add(3, Vec::new());
    b.add(9, vec![4, 5]);
    let p = SamplerParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        repeat_penalty: 1.1,
        frequency_penalty: 0.1,
        presence_penalty: 0.1,
        repeat_last_n: 64,
        seed: 11,
    };
    let e = Extras {
        typical_p: 0.95,
        top_n_sigma: 3.0,
        xtc_probability: 0.5,
        xtc_threshold: 0.1,
        dynatemp_range: 0.3,
        dry: Some(Dry {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: 128,
            breakers: Arc::new(b),
        }),
        penalty_exempt: Some(10),
        ..Extras::default()
    };
    for (what, e) in [
        ("chain", e),
        ("mirostat 1", miro(Mirostat::V1, 5.0, 0.1)),
        ("mirostat 2", miro(Mirostat::V2, 5.0, 0.1)),
        (
            "reordered",
            Extras {
                order: Some(vec![Stage::TopP, Stage::TopK, Stage::Temperature]),
                ..Extras::default()
            },
        ),
    ] {
        let mut s = build(p, e);
        for _ in 0..4 {
            let _ = s.sample(&row, &history);
        }
        CALLS.store(0, Relaxed);
        COUNTING.with(|c| c.set(true));
        for _ in 0..50 {
            let _ = s.sample(&row, &history);
        }
        COUNTING.with(|c| c.set(false));
        assert_eq!(CALLS.load(Relaxed), 0, "{what} allocated after warm-up");
    }
}

/// The draw is a function of the logits, the history, the seed and the extras alone.
#[test]
fn same_seed_same_ids_with_every_sampler_on() {
    let mut g = Gen(5);
    let row: Vec<f32> = (0..300).map(|_| g.normal(2.0)).collect();
    let mk = || {
        build(
            SamplerParams {
                temperature: 0.9,
                top_k: 50,
                ..open(21)
            },
            Extras {
                typical_p: 0.9,
                top_n_sigma: 2.5,
                xtc_probability: 0.3,
                dynatemp_range: 0.2,
                ..Extras::default()
            },
        )
    };
    let (mut a, mut b) = (mk(), mk());
    let ids = |s: &mut Sampler| -> Vec<u32> { (0..64).map(|_| s.sample(&row, &[])).collect() };
    let first = ids(&mut a);
    assert_eq!(first, ids(&mut b));
    assert!(
        first.iter().any(|&i| i != first[0]),
        "the draws vary: {first:?}"
    );
}

/// Non-finite knobs are refused by name.
#[test]
fn non_finite_knobs_are_named_errors() {
    for (name, e) in [
        (
            "typical_p",
            Extras {
                typical_p: f32::NAN,
                ..Extras::default()
            },
        ),
        (
            "top_n_sigma",
            Extras {
                top_n_sigma: f32::INFINITY,
                ..Extras::default()
            },
        ),
        (
            "mirostat_tau",
            Extras {
                mirostat_tau: f32::NAN,
                ..Extras::default()
            },
        ),
        (
            "dynatemp_exponent",
            Extras {
                dynatemp_exponent: f32::NEG_INFINITY,
                ..Extras::default()
            },
        ),
        ("dry_base", dry(1.0, f32::NAN, 2, 64, Breakers::none())),
    ] {
        let Err(err) = Sampler::with_extras(open(1), e) else {
            panic!("{name} built a sampler");
        };
        assert_eq!(err.param, name);
    }
}
