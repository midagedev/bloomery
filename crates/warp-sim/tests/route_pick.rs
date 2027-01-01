//! The routers' picks without a card: `crates/gpu/src/route_pick.rs`, the file the kernels are compiled from, run on a
//! host warp ([`warp_sim`]) and held to its contract written out as a serial scan, bit for bit, in every schedule of
//! [`warp_sim::SCHEDULES`]. The same cases run over copies of that file with one defect planted in each (`build.rs`), and
//! every copy must turn red.
//!
//! Covered: what one warp does with a token's logits or selection values, in the lane orders and the two orders of
//! stores the schedules name; the barriers of the warp, by what goes wrong without one. Not covered: what `warp_sim`
//! leaves out, which is the card's own finer interleavings, its compiler and its `exp`; the kernels around the pick (their
//! block barrier, tickets and logits); how long a pick takes.

// The source names its warp `cuda_device`, and the modules of its crate it takes from by these paths.
extern crate warp_sim as cuda_device;

#[path = "../../gpu/src/route_core.rs"]
#[allow(dead_code, reason = "the pick takes three functions of it")]
mod route_core;
#[path = "../../gpu/src/route_pick.rs"]
mod route_pick;
include!(concat!(env!("OUT_DIR"), "/planted.rs"));

mod elem {
    pub(crate) fn argmax_take(_: f32, _: u32, _: f32, _: u32) -> bool {
        unreachable!("the pick orders by keys")
    }
}

mod fault {
    use std::sync::atomic::{AtomicU32, Ordering};

    #[derive(Clone, Copy, PartialEq)]
    pub enum FaultSite {
        Router,
    }

    /// A count of the faults raised.
    #[derive(Clone, Copy)]
    pub struct FaultSink(&'static AtomicU32);

    impl FaultSink {
        pub fn counting() -> FaultSink {
            FaultSink(Box::leak(Box::new(AtomicU32::new(0))))
        }

        pub fn raise(&self, site: FaultSite) {
            assert!(site == FaultSite::Router);
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        pub fn raised(&self) -> bool {
            self.0.load(Ordering::Relaxed) > 0
        }
    }
}

pub use fault::{FaultSink, FaultSite};

use std::sync::atomic::{AtomicUsize, Ordering};
use warp_sim::{LANES, Output, SCHEDULES, Schedule};

/// What an output holds where nothing was written.
const UNTOUCHED: u32 = 0xdead_0000;

/// Seeded values in `0 .. 1`.
struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A float's bits, every NaN one value.
fn bits(v: f32) -> u32 {
    if v.is_nan() { u32::MAX } else { v.to_bits() }
}

/// What a pick leaves, as bits, and whether it raised the fault.
#[derive(PartialEq)]
struct Left {
    probs: Vec<u32>,
    ids: Vec<u32>,
    weights: Vec<u32>,
    raised: bool,
}

impl Left {
    /// The first part that is not `want`'s.
    fn parts_from(&self, want: &Left) -> Option<&'static str> {
        [
            ("probabilities", self.probs != want.probs),
            ("ids", self.ids != want.ids),
            ("weights", self.weights != want.weights),
            ("fault", self.raised != want.raised),
        ]
        .into_iter()
        .find_map(|(part, off)| off.then_some(part))
    }
}

/// The ids of `v`'s entries that `there` holds, the greatest value first, of equal ones the smaller id or the larger.
fn ranked(v: &[f32], larger: bool, there: impl Fn(f32) -> bool) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..v.len() as u32)
        .filter(|&e| there(v[e as usize]))
        .collect();
    ids.sort_by(|&a, &b| {
        let by_value = v[b as usize].partial_cmp(&v[a as usize]);
        let by_id = if larger { b.cmp(&a) } else { a.cmp(&b) };
        by_value.expect("numbers").then(by_id)
    });
    ids
}

/// A token's routing by a softmax, as [`route_core`]'s users state it: `exp(x − max)`, its f64 sum a lane's entries in
/// order and then the lanes by halves, the quotients; the greatest `used`, equal ones by the smaller id; each over their
/// f64 sum in slot order; the gate's slot behind them. A logit that is not finite leaves NaN and the ids as they were.
fn routed(x: &[f32], gate: Option<f32>, used: usize) -> Left {
    let n = x.len();
    let slots = used + usize::from(gate.is_some());
    if !x.iter().chain(&gate).all(|v| v.is_finite()) {
        return Left {
            probs: vec![u32::MAX; n],
            ids: vec![UNTOUCHED; slots],
            weights: vec![u32::MAX; slots],
            raised: true,
        };
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let mut sums = [0.0f64; LANES];
    for (i, v) in e.iter().enumerate() {
        sums[i % LANES] += f64::from(*v);
    }
    for off in [16, 8, 4, 2, 1] {
        sums = std::array::from_fn(|l| sums[l] + sums[l ^ off]);
    }
    let sum = sums[0] as f32;
    let p: Vec<f32> = e.iter().map(|v| v / sum).collect();
    let mut ids = ranked(&p, false, |_| true);
    ids.truncate(used);
    let chosen = ids
        .iter()
        .fold(0.0f64, |s, &e| s + f64::from(p[e as usize]));
    let of = |e: &u32| bits(p[*e as usize] / chosen as f32);
    let mut weights: Vec<u32> = ids.iter().map(of).collect();
    if let Some(g) = gate {
        ids.push(n as u32);
        weights.push(bits(route_core::sigmoid(g)));
    }
    Left {
        probs: p.into_iter().map(bits).collect(),
        ids,
        weights,
        raised: false,
    }
}

/// What a selection's instance holds fixed, beside its experts and picks.
#[derive(Clone, Copy)]
struct Rule {
    refuse: bool,
    floor: bool,
    larger: bool,
}

/// The factor of a selection's weights.
const SCALE: f32 = 2.5;

/// A selection of the greatest `used` of `sel` and the weights of their `score`s, as `select_ord_n` states it.
fn selected(score: &[f32], sel: &[f32], used: usize, rule: Rule) -> Left {
    let there = |v: f32| !v.is_nan() && (rule.larger || v != f32::NEG_INFINITY);
    let mut ids = ranked(sel, rule.larger, there);
    ids.resize(used, 0);
    let kept = ids.iter().map(|&e| score[e as usize]);
    let sum = kept.clone().fold(0.0f64, |s, v| s + f64::from(v)) as f32;
    let by = if rule.floor {
        sum.max(1.0 / 16384.0)
    } else {
        sum + 1e-20
    };
    let refused = rule.refuse && sel.iter().any(|v| !v.is_finite());
    let weights = kept.map(|v| if refused { f32::NAN } else { v / by * SCALE });
    let weights: Vec<u32> = weights.map(bits).collect();
    Left {
        probs: Vec::new(),
        raised: weights.iter().any(|w| !f32::from_bits(*w).is_finite()),
        ids,
        weights,
    }
}

/// Logits by family, each where another part of the softmax or of the pick decides.
type Family = (&'static str, fn(&mut Draw, usize, usize) -> f32);
const LOGITS: [Family; 7] = [
    ("random", |d, _, _| 12.0 * d.unit() - 6.0),
    // Nine values: equal ones in every pick.
    ("tied", |d, _, _| (9.0 * d.unit()).floor() * 0.0625),
    // The greatest 48 in the first lanes' places: a list past the warp's.
    ("crowded", |d, e, _| {
        if e % 32 < 3 { 5.0 + d.unit() } else { d.unit() }
    }),
    // Exps whose quotient is not a normal number, beside a few that are 0.4 to 1.
    ("denormal", |d, e, _| {
        if e % 32 == 7 {
            -d.unit()
        } else {
            -87.0 - 17.0 * d.unit()
        }
    }),
    // Half the range of an f32: the differences to the greatest overflow.
    ("huge", |d, _, _| 3.0e38 * (2.0 * d.unit() - 1.0)),
    ("level", |_, _, _| 0.25),
    ("one not finite", |d, e, n| {
        if e == n / 2 + 5 {
            f32::INFINITY
        } else {
            d.unit()
        }
    }),
];

/// Selection values by family.
const VALUES: [Family; 7] = [
    ("signed", |d, _, _| 4.0 * d.unit() - 2.0),
    ("tied", |d, _, _| 0.5 * (3.0 * d.unit()).floor() - 0.5),
    ("level", |_, _, _| -0.5),
    ("some NaN", |d, _, _| {
        if d.unit() < 0.3 {
            f32::NAN
        } else {
            d.unit() - 0.5
        }
    }),
    // Two a token can take, fewer than the picks.
    (
        "two",
        |d, e, n| {
            if e % (n / 2) == 1 { d.unit() } else { f32::NAN }
        },
    ),
    ("masked", |d, e, n| {
        if e % (n / 3) == 1 {
            -1.5 - d.unit()
        } else {
            f32::NEG_INFINITY
        }
    }),
    ("infinite", |d, _, _| {
        [f32::INFINITY, f32::NEG_INFINITY, -1.0, 1.0][(4.0 * d.unit()) as usize]
    }),
];

/// The picks a token of the softmax cases; at 32 the list mostly falls back to the rounds.
const PICKS: [usize; 4] = [1, 2, 10, 32];

/// The cases over one copy of the source, `$m`: [`Cases::first_red`] of each.
macro_rules! cases {
    ($m:ident) => {{
        /// `route_token` of a token, a pick of fewer than `FROM` by rounds.
        fn route<const PER_LANE: usize, const FROM: usize>(
            at: Schedule,
            (x, gate, used): (&[f32], Option<f32>, usize),
        ) -> Result<Left, String> {
            let slots = used + usize::from(gate.is_some());
            let (probs, ids, weights) = (
                Output::new(x.len(), f32::from_bits(UNTOUCHED)),
                Output::new(slots, UNTOUCHED),
                Output::new(slots, f32::from_bits(UNTOUCHED)),
            );
            let fault = FaultSink::counting();
            let mut shared = vec![UNTOUCHED; x.len()];
            warp_sim::run(at, &mut shared, |p| {
                let lane = cuda_device::warp::lane_id() as usize;
                let (mut probs, mut ids, mut weights) = (probs.slice(), ids.slice(), weights.slice());
                let mut out = $m::TokenRoute {
                    t: 0,
                    n: x.len(),
                    slots,
                    probs: &mut probs,
                    ids: &mut ids,
                    weights: &mut weights,
                };
                let own = std::array::from_fn(|j| x[lane + 32 * j]);
                // SAFETY: the run's 32 lanes, over 32·PER_LANE words and outputs of the token's sizes; used is 1 to 32.
                unsafe {
                    $m::route_token::<PER_LANE, FROM>(own, gate, p.cast(), used, &mut out, fault)
                };
            })?;
            Ok(Left {
                probs: probs.into_vec().into_iter().map(bits).collect(),
                ids: ids.into_vec(),
                weights: weights.into_vec().into_iter().map(bits).collect(),
                raised: fault.raised(),
            })
        }

        /// The families of logits at `32 · PER_LANE` experts in both forms of the pick, with a gate and without.
        fn routes<const PER_LANE: usize>(red: &mut Cases) {
            let n = 32 * PER_LANE;
            let mut draw = Draw(0x5bd1_e995 + n as u64);
            for (family, of) in LOGITS {
                let x: Vec<f32> = (0..n).map(|e| of(&mut draw, e, n)).collect();
                for (i, used) in PICKS.into_iter().enumerate() {
                    let gate = (i % 2 == 0).then(|| draw.unit() - 0.5);
                    let want = routed(&x, gate, used);
                    let case = |form: &str| format!("{n} experts, {family}, {used} by {form}");
                    let token = (&x[..], gate, used);
                    red.hold(&case("rounds"), &want, |at| route::<PER_LANE, 33>(at, token));
                    red.hold(&case("list"), &want, |at| route::<PER_LANE, 1>(at, token));
                }
            }
            let x: Vec<f32> = (0..n).map(|_| draw.unit()).collect();
            let want = routed(&x, Some(f32::NAN), 9);
            red.hold(&format!("{n} experts, a gate that is NaN"), &want, |at| {
                route::<PER_LANE, { $m::LIST_FROM }>(at, (&x, Some(f32::NAN), 9))
            });
        }

        /// The families of selection values over an instance of `select_ord_n`.
        fn selects<
            const E: usize,
            const U: usize,
            const REFUSE: bool,
            const FLOOR: bool,
            const LARGER: bool,
        >(
            red: &mut Cases,
        ) {
            let rule = Rule {
                refuse: REFUSE,
                floor: FLOOR,
                larger: LARGER,
            };
            let mut draw = Draw(0x5bd1_e995 + E as u64);
            // The experts' scores, their selection values and the slots' scores, in this order.
            let score: Vec<f32> = (0..E).map(|_| draw.unit()).collect();
            for (family, of) in VALUES {
                let sel: Vec<f32> = (0..E).map(|e| of(&mut draw, e, E)).collect();
                let want = selected(&score, &sel, U, rule);
                red.hold(&format!("{U} of {E} selected, {family}"), &want, |at| {
                    let (ids, weights) = (
                        Output::new(U, UNTOUCHED),
                        Output::new(U, f32::from_bits(UNTOUCHED)),
                    );
                    let fault = FaultSink::counting();
                    let words = score.iter().chain(&sel).map(|v| v.to_bits());
                    // A lane that reads past the values finds a slot's word, greater than every key.
                    let mut shared: Vec<u32> = words.chain([f32::INFINITY.to_bits(); 32]).collect();
                    warp_sim::run(at, &mut shared, |p| {
                        let lane = cuda_device::warp::lane_id() as usize;
                        let (mut ids, mut weights) = (ids.slice(), weights.slice());
                        let p = p.cast::<f32>();
                        // SAFETY: the run's 32 lanes, over E scores, E values and 32 >= U slots; outputs of U.
                        unsafe {
                            $m::select_ord_n::<E, U, REFUSE, FLOOR, LARGER>(
                                p,
                                p.add(E),
                                p.add(2 * E),
                                lane,
                                SCALE,
                                fault,
                                &mut ids,
                                &mut weights,
                                0,
                            )
                        };
                    })?;
                    Ok(Left {
                        probs: Vec::new(),
                        ids: ids.into_vec(),
                        weights: weights.into_vec().into_iter().map(bits).collect(),
                        raised: fault.raised(),
                    })
                });
            }
        }

        // The instances of the routers that score by sigmoid, whole warps of experts and not, both tie rules and
        // divisors, with the refusal and without; and 128, 256 and 512 experts by a softmax.
        let all: [Group; 9] = [
            selects::<16, 8, true, false, true>,
            selects::<128, 6, false, false, true>,
            selects::<240, 9, false, false, true>,
            selects::<256, 6, true, true, true>,
            selects::<512, 10, true, false, false>,
            selects::<896, 16, true, false, true>,
            routes::<4>,
            routes::<8>,
            routes::<16>,
        ];
        all
    }};
}

/// Cases that share a shape.
type Group = fn(&mut Cases);

/// A walk over the cases of group `group`, which ends at its first red one, or where a group before it has one.
struct Cases<'a> {
    group: usize,
    /// The first group that has a red case.
    first: &'a AtomicUsize,
    ran: usize,
    red: Option<String>,
}

impl Cases<'_> {
    fn hold(&mut self, case: &str, want: &Left, run: impl Fn(Schedule) -> Result<Left, String>) {
        for (i, at) in SCHEDULES.into_iter().enumerate() {
            if self.first.load(Ordering::Relaxed) <= self.group {
                return;
            }
            self.ran += 1;
            self.red = match run(at) {
                Ok(left) => left.parts_from(want).map(str::to_owned),
                Err(why) => Some(why),
            }
            .map(|what| format!("{case}, schedule {i}: {what}"));
            if self.red.is_some() {
                self.first.fetch_min(self.group, Ordering::Relaxed);
            }
        }
    }

    /// The first red case of the first group that has one, and how many runs the walk took.
    fn first_red(groups: &[Group]) -> (Option<String>, usize) {
        let first = AtomicUsize::new(usize::MAX);
        let walk = |(group, cases): (usize, &Group)| {
            let (first, ran, red) = (&first, 0, None);
            let mut walked = Cases {
                group,
                first,
                ran,
                red,
            };
            cases(&mut walked);
            (walked.red, walked.ran)
        };
        let walked: Vec<(Option<String>, usize)> = std::thread::scope(|s| {
            let walks: Vec<_> = (groups.iter().enumerate())
                .map(|g| s.spawn(move || walk(g)))
                .collect();
            let join = |w: std::thread::ScopedJoinHandle<'_, _>| w.join().expect("a group");
            walks.into_iter().map(join).collect()
        });
        let ran = walked.iter().map(|w| w.1).sum();
        (walked.into_iter().find_map(|w| w.0), ran)
    }
}

/// The source as it is leaves the serial scan's bits in every case and every schedule.
#[test]
fn the_picks_are_the_serial_scans_in_every_schedule() {
    let (red, ran) = Cases::first_red(&cases!(route_pick));
    assert_eq!(red, None);
    println!("the picks: {ran} runs of a warp are the scan's");
}

/// A copy of the source with one defect turns red, every one of them, and each first at the case `build.rs` names.
#[test]
fn every_planted_defect_turns_red() {
    assert_eq!(
        NO_PLACE, [""; 0],
        "defects whose place is not in the source"
    );
    let (mut wrong, mut planted) = (Vec::new(), 0);
    macro_rules! plant {
        ($m:ident, $name:literal, $red:expr) => {{
            planted += 1;
            let (red, _) = Cases::first_red(&cases!($m));
            let first = red.as_deref().unwrap_or("no case");
            if !$red.iter().all(|part| first.contains(part)) {
                wrong.push(format!("{}: red at {first}, not {:?}", $name, $red));
            }
        }};
    }
    planted!(plant);
    assert!(wrong.is_empty(), "of {planted}:\n{}", wrong.join("\n"));
}
