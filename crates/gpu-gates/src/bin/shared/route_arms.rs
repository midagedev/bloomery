//! `bench_picks`' `router_<model>_<part>_u<used>_m<m>` rows: what is still open about the gated router
//! (`bloomery_gpu::arch::qwen3moe::route_probe`), at the shapes Qwen3.8-Flash-Next (`fnext`: 512 experts, 10 picks, a BF16
//! weight of 2,560) and Qwen4-35B-A3B (`qwen4`: 256, 8, an F32 weight of 2,048 and BF16 pairs) serve, and one, three, four
//! and eight rows.
//!
//! `route` is the routing launch alone over the rows' logits, `fused` the launch that also computes them. Each of a graph's
//! [`N`] launches has inputs of its own, and a fused one a weight of its own, which it reads from memory. The arms, each for
//! the constant or the launcher's rule it decides on a card:
//! - `rounds` and `list`, the pick's two forms (`route_pick::LIST_FROM` is the count from which the engine lists; the two
//!   models stand on its two sides).
//! - `unrouted`, the same launch without the routing, so the engine's form less it is the routing's time; with the weight's
//!   rows over other counts of blocks too, `unrouted_r<rows>` (the launcher's `rows_a_block`).
//! - `aa`, the engine's form captured again (the instrument's own spread).
//! - `engine`, in `fused`: the engine's entry, at its launcher's rows a block and set up while the launch before it runs
//!   (`bloomery_gpu::overlap`), which the probe's is not. In a graph that launch is one of its own kind, which lets it
//!   start. So where the two have one row count (`fnext` on a card of more than 64 multiprocessors) the engine's form less
//!   this arm is the set-up and the weights' way that the overlap hides.
//!
//! Every arm leaves the contract's bits ([`Arm::Contract`], which is not timed), its logits' among them, over the first
//! [`CHECKED`] launches, or the run ends.
//!
//! Rows, µs a launch over [`ROUNDS`] rounds of [`GREPS`] replays, the arms taking turns in rotating order:
//! - `kcal router`: each arm's median and tenth percentile.
//! - `kcal routed`: the engine's form less the arm, round by round, its median; `routing_us` is that form less `unrouted`.
//! - `kcal spread` (`fused`): `logits_r<rows>_us`, the median without the routing at each row count.

use crate::bench_arm::{GREPS, N};
use bloomery_gpu::arch::qwen3moe::route_probe::{Arm, RouteProbe, Routed};
use bloomery_gpu::arch::qwen3moe::router::gated::{RouterKernels, RouterWeight};
use bloomery_gpu::route_softmax::{RouterBufs, RouterDims};
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, Graph};
use bloomery_gpu_gates::{GateError, GateRng};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::models::shape::{MoeShape, rules};
use std::fmt::Write as _;
use std::time::Instant;

/// Rounds of the timing, and the launches whose bits are compared.
const ROUNDS: usize = 31;
const CHECKED: usize = 4;
const ROWS: [usize; 4] = [1, 3, 4, 8];

/// A served model's router.
struct Served {
    name: &'static str,
    experts: usize,
    used: usize,
    hidden: usize,
    /// A BF16 weight, else F32.
    bf16: bool,
    /// The weight's rows a block that the arms share, and the other counts.
    rows: usize,
    spread: &'static [usize],
}

impl Served {
    /// The form the engine routes the model with, at that count.
    fn shipped(&self) -> Way {
        Way::Probe(Arm::shipped(self.used), self.rows)
    }

    fn name(&self, way: Way) -> String {
        match way {
            Way::Probe(arm, per) if per == self.rows => arm.name().to_owned(),
            Way::Probe(arm, per) => format!("{}_r{per}", arm.name()),
            Way::Again => "aa".to_owned(),
            Way::Engine => "engine".to_owned(),
        }
    }
}

const SERVED: [Served; 2] = [
    Served {
        name: "fnext",
        experts: 512,
        used: 10,
        hidden: 2560,
        bf16: true,
        rows: 8,
        spread: &[16, 4],
    },
    Served {
        name: "qwen4",
        experts: 256,
        used: 8,
        hidden: 2048,
        bf16: false,
        rows: 16,
        spread: &[8, 4, 2, 1],
    },
];

/// What runs an arm's launch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    /// The probe's launch in a form, a fused one of so many rows a block.
    Probe(Arm, usize),
    /// The engine's form, captured a second time.
    Again,
    Engine,
}

/// A router weight as the card holds it.
enum Weight {
    F32(DeviceTensor<f32>),
    Bf16(DeviceTensor<u32>),
}

impl Weight {
    fn of(&self) -> RouterWeight<'_> {
        match self {
            Weight::F32(w) => RouterWeight::F32(w),
            Weight::Bf16(w) => RouterWeight::Bf16 { w },
        }
    }
}

/// The inputs of a graph's launches, one of each a launch.
enum Inputs {
    Route(Vec<DeviceBuffer<f32>>),
    Fused(Vec<(Weight, DeviceBuffer<f32>)>),
}

/// An arm's outputs.
enum Out {
    Route(Routed),
    Fused(RouterBufs),
}

impl Out {
    /// The bits of the logits the launch wrote, and of its ids, probabilities and weights.
    fn bits(&self, s: &CudaStream) -> Result<[Vec<u32>; 2], GpuError> {
        let (probs, ids, weights) = match self {
            Out::Route(r) => (&r.probs, &r.ids, &r.weights),
            Out::Fused(r) => (&r.probs, &r.ids, &r.weights),
        };
        let bits = |v: &DeviceBuffer<f32>| -> Result<Vec<u32>, GpuError> {
            Ok(v.to_host_vec(s)?.iter().map(|v| v.to_bits()).collect())
        };
        let logits = match self {
            Out::Route(_) => Vec::new(),
            Out::Fused(r) => bits(&r.logits)?,
        };
        let routed = [ids.to_host_vec(s)?, bits(probs)?, bits(weights)?].concat();
        Ok([logits, routed])
    }
}

/// Values two a word, as BF16 cut from the f32's high half.
fn bf16_words(v: &[f32]) -> Vec<u32> {
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| a.to_bits() >> 16 | b.to_bits() & 0xFFFF_0000)
        .collect()
}

fn noise(rng: &mut GateRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.uni(-scale, scale)).collect()
}

/// The `q`-th part of `v` from below.
fn part(v: &[f64], q: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// One row's shape.
struct Case<'a> {
    of: &'a Served,
    fused: bool,
    m: usize,
}

impl Case<'_> {
    fn label(&self) -> String {
        let part = if self.fused { "fused" } else { "route" };
        format!(
            "router_{}_{part}_u{}_m{}",
            self.of.name, self.of.used, self.m
        )
    }

    /// The row's arms.
    fn ways(&self) -> Vec<Way> {
        let forms = Arm::FORMS.into_iter().chain([Arm::Unrouted]);
        let mut ways: Vec<Way> = forms.map(|arm| Way::Probe(arm, self.of.rows)).collect();
        ways.push(Way::Again);
        if self.fused {
            ways.push(Way::Engine);
            let spread = self.of.spread.iter();
            ways.extend(spread.map(|&per| Way::Probe(Arm::Unrouted, per)));
        }
        ways
    }

    fn inputs(&self, s: &CudaStream, rng: &mut GateRng) -> Result<Inputs, GpuError> {
        let (rows, k) = (self.of.experts + 1, self.of.hidden);
        if !self.fused {
            let logits = |_| DeviceBuffer::from_host(s, &noise(rng, self.m * rows, 4.0));
            return Ok(Inputs::Route((0..N).map(logits).collect::<Result<_, _>>()?));
        }
        // Logits a few apart, as a router's are.
        let w = noise(rng, rows * k, 0.05);
        let words = bf16_words(&w);
        let mut all = Vec::with_capacity(N);
        for _ in 0..N {
            let x = noise(rng, self.m * k, 1.0);
            all.push(if self.of.bf16 {
                let w = DeviceTensor::upload(s, &words, rows, k / 2)?;
                (Weight::Bf16(w), DeviceBuffer::from_host(s, &x)?)
            } else {
                let pairs: Vec<f32> = bf16_words(&x).into_iter().map(f32::from_bits).collect();
                let w = DeviceTensor::upload(s, &w, rows, k)?;
                (Weight::F32(w), DeviceBuffer::from_host(s, &pairs)?)
            });
        }
        Ok(Inputs::Fused(all))
    }

    fn out(&self, s: &CudaStream) -> Result<Out, GpuError> {
        if !self.fused {
            return Ok(Out::Route(Routed::new(
                s,
                self.of.experts,
                self.of.used,
                self.m,
            )?));
        }
        let dims = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: self.of.experts as u32,
            top_k: self.of.used as u32,
        })?;
        Ok(Out::Fused(RouterBufs::with_tokens(s, dims, self.m)?))
    }
}

/// The loaded modules and the sink the launches raise on.
struct Kernels<'a> {
    gpu: &'a Gpu,
    probe: RouteProbe,
    engine: RouterKernels,
}

impl Kernels<'_> {
    /// Launch `n` of a graph the way `way`.
    fn launch(
        &self,
        s: &CudaStream,
        (case, inputs): (&Case<'_>, &Inputs),
        way: Way,
        n: usize,
        out: &mut Out,
    ) -> Result<(), GpuError> {
        let sink = self.gpu.unlabelled_sink();
        let form = match (way, case.of.shipped()) {
            (Way::Probe(arm, per), _) | (Way::Again, Way::Probe(arm, per)) => Some((arm, per)),
            _ => None,
        };
        match (inputs, out, form) {
            (Inputs::Route(logits), Out::Route(out), Some((arm, _))) => {
                self.probe.enqueue_route(s, arm, &logits[n], out, sink)
            }
            (Inputs::Fused(all), Out::Fused(out), Some(form)) => {
                let (w, x) = &all[n];
                self.probe
                    .enqueue_fused(s, form, w.of(), x, case.m, sink, out)
            }
            (Inputs::Fused(all), Out::Fused(out), None) => match &all[n] {
                (w @ Weight::Bf16(_), x) => {
                    self.engine.enqueue_fused(s, w.of(), x, case.m, sink, out)
                }
                (w @ Weight::F32(_), x) => {
                    self.engine.enqueue_pairs(s, w.of(), x, case.m, sink, out)
                }
            },
            _ => Err(GpuError::state(
                "bench_picks: router",
                "an arm of the other part",
            )),
        }
    }

    /// Every way's first launches against the contract's, bit for bit, and the contract's weights against their sum of one.
    fn check(
        &self,
        at: (&Case<'_>, &Inputs),
        ways: &[Way],
        outs: &mut [Out],
    ) -> Result<(), GateError> {
        let (s, case) = (self.gpu.stream(), at.0);
        let mut contract = case.out(s)?;
        for n in 0..CHECKED {
            let way = Way::Probe(Arm::Contract, case.of.rows);
            self.launch(s, at, way, n, &mut contract)?;
            s.synchronize()?;
            let contract = contract.bits(s)?;
            let weights = &contract[1][contract[1].len() - case.m * (case.of.used + 1)..];
            for (row, w) in weights.chunks_exact(case.of.used + 1).enumerate() {
                let sum: f32 = w[..case.of.used].iter().map(|&b| f32::from_bits(b)).sum();
                // A NaN is off too, so the test is what lies within.
                let one = (sum - 1.0).abs() < 1e-5;
                if !one {
                    return Err(format!(
                        "bench_picks: {}: launch {n}'s row {row} has weights of sum {sum}",
                        case.label()
                    )
                    .into());
                }
            }
            for (&way, out) in ways.iter().zip(outs.iter_mut()) {
                self.launch(s, at, way, n, out)?;
                s.synchronize()?;
                let got = out.bits(s)?;
                let name = case.of.name(way);
                let unrouted = matches!(way, Way::Probe(Arm::Unrouted, _));
                for (part, want, got) in [
                    ("logits", &contract[0], &got[0]),
                    ("ids, probabilities, weights", &contract[1], &got[1]),
                ] {
                    if unrouted && part != "logits" {
                        continue;
                    }
                    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
                        return Err(format!(
                            "bench_picks: {}: launch {n}: the contract and {name} differ at word {i} of {part}: {:#010x} \
                             against {:#010x}",
                            case.label(),
                            want[i],
                            got[i]
                        )
                        .into());
                    }
                }
            }
        }
        if let Some(f) = self.gpu.take_fault()? {
            return Err(format!("bench_picks: {}: {f:?}", case.label()).into());
        }
        Ok(())
    }

    /// µs a launch of each way, a value a round.
    fn time(
        &self,
        at: (&Case<'_>, &Inputs),
        ways: &[Way],
        outs: &mut [Out],
    ) -> Result<Vec<Vec<f64>>, GateError> {
        let s = self.gpu.stream();
        let graphs = (ways.iter().zip(outs.iter_mut()))
            .map(|(&way, out)| {
                (self.gpu).capture(|s| (0..N).try_for_each(|n| self.launch(s, at, way, n, out)))
            })
            .collect::<Result<Vec<Graph>, GpuError>>()?;
        for g in &graphs {
            for _ in 0..2 {
                g.launch(s)?;
            }
        }
        s.synchronize()?;
        let mut us = vec![Vec::with_capacity(ROUNDS); graphs.len()];
        for r in 0..ROUNDS {
            for j in 0..graphs.len() {
                let a = (r + j) % graphs.len();
                let t0 = Instant::now();
                for _ in 0..GREPS {
                    graphs[a].launch(s)?;
                }
                s.synchronize()?;
                us[a].push(t0.elapsed().as_secs_f64() * 1e6 / (N * GREPS) as f64);
            }
        }
        Ok(us)
    }
}

/// Check, and under `time` time, every row whose label `keeps` takes.
pub fn run(gpu: &Gpu, time: bool, keeps: &dyn Fn(&str) -> bool) -> Result<(), GateError> {
    let mut cases = Vec::new();
    for of in &SERVED {
        for fused in [false, true] {
            for m in ROWS {
                let case = Case { of, fused, m };
                if keeps(&case.label()) {
                    cases.push(case);
                }
            }
        }
    }
    if cases.is_empty() {
        return Ok(());
    }
    let kernels = Kernels {
        gpu,
        probe: RouteProbe::load(gpu.context())?,
        engine: RouterKernels::load(gpu.context())?,
    };
    for case in &cases {
        let (s, of) = (gpu.stream(), case.of);
        let label = case.label();
        let ways = case.ways();
        let inputs = case.inputs(s, &mut GateRng(0x9E37_79B9 + case.m as u64))?;
        let mut outs = (ways.iter().map(|_| case.out(s))).collect::<Result<Vec<_>, _>>()?;
        let at = (case, &inputs);
        kernels.check(at, &ways, &mut outs)?;
        let head = format!(
            "label={label} model={} experts={} used={} m={}",
            of.name, of.experts, of.used, case.m
        );
        if !time {
            let names: Vec<String> = ways.iter().map(|&w| of.name(w)).collect();
            println!("kcal check {head} cands={} bits=equal", names.join(","));
            continue;
        }
        let us = kernels.time(at, &ways, &mut outs)?;
        let Some(shipped) = ways.iter().position(|&w| w == of.shipped()) else {
            return Err(format!("bench_picks: {label}: no arm of the engine's form").into());
        };
        // The engine's form less a way, round by round: its median.
        let less = |v: &[f64]| {
            let less: Vec<f64> = us[shipped].iter().zip(v).map(|(all, x)| all - x).collect();
            part(&less, 0.5)
        };
        let (mut times, mut saved, mut logits) = (String::new(), String::new(), String::new());
        for (i, (&way, v)) in ways.iter().zip(&us).enumerate() {
            let (name, less, median) = (of.name(way), less(v), part(v, 0.5));
            let _ = write!(
                times,
                " {name}_us_p50={median:.3} {name}_us_p10={:.3}",
                part(v, 0.1)
            );
            if let Way::Probe(Arm::Unrouted, per) = way {
                if per == of.rows {
                    let _ = write!(saved, " routing_us={less:.3}");
                }
                let _ = write!(logits, " logits_r{per}_us={median:.3}");
            } else if i != shipped {
                let _ = write!(saved, " {name}_saved_us={less:.3}");
            }
        }
        println!("kcal router {head} launches={N} rounds={ROUNDS} reps={GREPS}{times}");
        println!("kcal routed {head}{saved}");
        if case.fused {
            println!("kcal spread {head}{logits}");
        }
    }
    Ok(())
}
