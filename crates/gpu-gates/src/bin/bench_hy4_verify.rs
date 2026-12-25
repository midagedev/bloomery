//! `bench_hy4_verify` — what one verify pass of `k` rows costs against one decode step on a placed Hy4-flash load: the
//! wall of the pass and its commit, the host leg's share of it, and how many distinct host experts the rows read.
//!
//!     bench_hy4_verify --model PATH [--ctx 8192] [--depth 512] [--ids 240] [--ks 2,4,6,8] [--text README.md] [--rounds 3]
//!         [--second-stream off|on]
//!
//! The load is the seat's: the prompt pass of the widest shape the plan holds (`hy4_pass::pick`) beside the verify's
//! buffers, under `BLOOMERY_RESIDENCY` (unset, the serving word). The rows are real text's: the first `--depth` ids of
//! `--text` are the prompt, and `--ids` greedy ids after it are what every arm runs, so all rows are accepted and a
//! pass's picks are those of the tokens a draft would have to guess. Arm `k = 1` steps them, arm `k` verifies them `k`
//! at a time and commits all `k`. Each arm stands at the prompt's end again (its prompt call untimed); the arms are
//! interleaved over [`ROUNDS`] rounds after one untimed round, which captures the graphs and holds every row of the
//! first [`CHECKED`] ids to the step's bits: a pass that differs is not timed. `--second-stream` sets the verify's
//! second stream (`Body::set_verify_stream`); unset, the pass runs as the load made it.
//!
//! It prints a `verify rows` record an arm (the median, least and greatest wall of one pass in ms, `c_v` = its median
//! over the step's) and a `hy4 verify` line an arm: the host leg's ms a pass, the host picks of a pass and the distinct
//! host experts among them, whose ratio says what the union saves. The distinct count comes from one more untimed
//! pass over the same ids with the picks tapped.
//!
//! `--rounds 0` times nothing: it prints a `hy4 picks` line a width, the experts the rows of a pass pick wherever they
//! sit and the distinct ones among them, whose share is what a pass that reads each expert once would read.
//!
//! The timing lease and the prediction card belong to `tools/ref/bench-verify-rows.sh` (`just bench-hy4-verify`); a run
//! with no lease is a functional run, not a measurement.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::record::at_main(
        "bench_hy4_verify",
        bloomery_gpu_gates::record::BENCH_VERIFY_ROWS,
    );
    bloomery_gpu_gates::exit_with("bench_hy4_verify", bench::run())
}

#[allow(
    dead_code,
    reason = "the gates' card module; this bench reads the card's own room"
)]
#[path = "shared/gate_card.rs"]
mod gate_card;

mod bench {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::time::Instant;

    use app::Session;
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::hybrid::HOST;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::hy4_pass::{self, Picked};
    use bloomery_gpu_gates::record::{Record, VERIFY_ROWS};
    use bloomery_gpu_gates::{GateError, ref_model_path};
    use bloomery_gpu_hy4::{Body, MAX_ROWS, SecondStream, verify_bytes};
    use gguf::Split;
    use model::arch::hy4::place::PlanInputs;
    use model::placement::{PlanLevers, workstation};
    use runtime::prompt::CallEnd;
    use runtime::{RowLogits as _, Target, Verify, Want};
    use tokenizer::Tokenizer;

    use crate::gate_card;

    const NAME: &str = "bench_hy4_verify";
    /// The timed rounds of every arm, unset.
    const ROUNDS: usize = 3;
    /// The ids whose rows are compared with the steps' bits before the timed rounds.
    const CHECKED: usize = 24;

    type S = Session<Body>;

    struct Args {
        model: Option<PathBuf>,
        ctx: usize,
        depth: usize,
        ids: usize,
        ks: Vec<usize>,
        text: PathBuf,
        rounds: usize,
        second: Option<SecondStream>,
    }

    fn parse() -> Result<Args, GateError> {
        let mut args = Args {
            model: None,
            ctx: 8192,
            depth: 512,
            ids: 240,
            ks: vec![2, 4, 6, 8],
            text: PathBuf::from("README.md"),
            rounds: ROUNDS,
            second: None,
        };
        let mut a = std::env::args().skip(1);
        while let Some(flag) = a.next() {
            let v = a.next().ok_or_else(|| format!("{flag}: no value"))?;
            let n = || -> Result<usize, GateError> {
                v.parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a whole number").into())
            };
            match flag.as_str() {
                "--model" => args.model = Some(PathBuf::from(&v)),
                "--ctx" => args.ctx = n()?,
                "--depth" => args.depth = n()?,
                "--ids" => args.ids = n()?,
                "--rounds" => args.rounds = n()?,
                "--text" => args.text = PathBuf::from(&v),
                "--second-stream" => {
                    args.second = Some(match v.as_str() {
                        "off" => SecondStream::Off,
                        "on" => SecondStream::On,
                        _ => return Err(format!("--second-stream {v:?}: off or on").into()),
                    });
                }
                "--ks" => {
                    args.ks = v
                        .split(',')
                        .map(|k| {
                            k.parse::<usize>()
                                .ok()
                                .filter(|k| (2..=MAX_ROWS).contains(k))
                                .ok_or_else(|| {
                                    format!("--ks {k:?}: a verify runs 2 to {MAX_ROWS} rows")
                                })
                        })
                        .collect::<Result<_, _>>()?;
                }
                other => return Err(format!("{NAME}: no flag {other:?}").into()),
            }
        }
        if args.depth == 0 || args.ids < MAX_ROWS || args.depth + args.ids + MAX_ROWS > args.ctx {
            return Err(format!(
                "a prompt of {} ids and {} after it: a prompt of one id at least, {MAX_ROWS} ids \
                 after it at least, and room for both inside --ctx {}",
                args.depth, args.ids, args.ctx
            )
            .into());
        }
        Ok(args)
    }

    fn stand(s: &mut S, prompt: &[u32]) -> Result<u32, GateError> {
        s.reset()?;
        s.prompt_call(prompt, CallEnd::Close)?
            .ok_or_else(|| "the prompt call left no argmax".into())
    }

    /// One pass over `rows`, all of them committed: a step for one row, else the verify.
    fn pass(s: &mut S, rows: &[u32]) -> Result<(), GateError> {
        run_rows(s, rows)?;
        match rows.len() {
            1 => Ok(()),
            m => Ok(s.commit(m)?),
        }
    }

    /// [`pass`] up to the commit, its rows' logits still to be read.
    fn run_rows(s: &mut S, rows: &[u32]) -> Result<(), GateError> {
        fn of<const M: usize>(s: &mut S, rows: &[u32]) -> Result<(), GateError> {
            s.verify::<M>(rows.try_into()?)?;
            Ok(())
        }
        match rows.len() {
            1 => s
                .step(rows[0], Want::Argmax)
                .map(|_| ())
                .map_err(Into::into),
            2 => of::<2>(s, rows),
            3 => of::<3>(s, rows),
            4 => of::<4>(s, rows),
            5 => of::<5>(s, rows),
            6 => of::<6>(s, rows),
            7 => of::<7>(s, rows),
            8 => of::<8>(s, rows),
            m => Err(format!("a pass of {m} rows").into()),
        }
    }

    /// Holds every row of the passes of `k` over `ids` to the steps' argmax and logits, bit for bit. `want` is the
    /// steps' logits, a row an id.
    fn rows_are_steps(
        s: &mut S,
        prompt: &[u32],
        (ids, want): (&[u32], &[Vec<f32>]),
        k: usize,
    ) -> Result<(), GateError> {
        stand(s, prompt)?;
        for (at, rows) in ids.chunks_exact(k).enumerate() {
            run_rows(s, rows)?;
            for r in 0..k {
                let (got, want) = (s.row_logits(r)?, &want[at * k + r]);
                let off = got
                    .iter()
                    .zip(want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if off > 0 || got.len() != want.len() {
                    return Err(format!(
                        "a pass of {k} rows, id {}: {off} of {} logits are not the step's",
                        at * k + r,
                        want.len()
                    )
                    .into());
                }
            }
            s.commit(k)?;
        }
        println!(
            "hy4 verify bits k={k}: {} rows, each the step's logits bit for bit",
            ids.len() / k * k
        );
        Ok(())
    }

    /// The host leg's nanoseconds and host slots since load.
    fn host(s: &S) -> Result<(u64, u64), GateError> {
        let h = s.model().body(NAME)?.host_stats();
        Ok(h.map_or((0, 0), |h| (h.leg_ns, h.host_slots)))
    }

    /// One arm of one round: each whole pass's ms, the host leg's ms and the host slots a pass.
    fn arm(s: &mut S, prompt: &[u32], ids: &[u32], k: usize) -> Result<Arm, GateError> {
        stand(s, prompt)?;
        let before = host(s)?;
        let mut ms = Vec::with_capacity(ids.len() / k);
        for rows in ids.chunks_exact(k) {
            let t = Instant::now();
            pass(s, rows)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let after = host(s)?;
        let n = ms.len() as f64;
        Ok(Arm {
            leg_ms: (after.0 - before.0) as f64 / 1e6 / n,
            slots: (after.1 - before.1) as f64 / n,
            ms,
        })
    }

    struct Arm {
        ms: Vec<f64>,
        leg_ms: f64,
        slots: f64,
    }

    /// The picks of a pass of `k` rows and the distinct experts among them, the mean over `ids`, of
    /// the host's experts (`on_host`) or of all: an untimed eager walk with the picks tapped, each
    /// layer read against the slot map after it.
    fn distinct(
        s: &mut S,
        prompt: &[u32],
        (ids, k): (&[u32], usize),
        on_host: bool,
    ) -> Result<(f64, f64), GateError> {
        stand(s, prompt)?;
        let (mut picks, mut apart, mut passes) = (0usize, 0usize, 0usize);
        for rows in ids.chunks_exact(k) {
            pass(s, rows)?;
            let (gpu, body) = (s.model().gpu(), s.model().body(NAME)?);
            let taps = body
                .verify()
                .ok_or("the load holds its verify")?
                .taps(gpu.stream(), k)?;
            let slots = on_host.then(|| TierBody::hybrid(body).slots());
            for (l, ids) in taps.picks.iter().enumerate() {
                let places = match &slots {
                    Some(slots) => match slots.row(l) {
                        Some(places) => Some(places),
                        None => continue,
                    },
                    None => None,
                };
                let read = ids
                    .iter()
                    .filter(|&&e| places.is_none_or(|p| p[e as usize] == HOST));
                picks += read.clone().count();
                apart += read.collect::<BTreeSet<_>>().len();
            }
            passes += 1;
        }
        Ok((picks as f64 / passes as f64, apart as f64 / passes as f64))
    }

    /// The session the bench times: the seat's plan and load, with the verify.
    fn open(path: &std::path::Path, ctx: usize) -> Result<S, GateError> {
        let levers = bloomery_levers::at_main(&[
            bloomery_levers::CARD_BUDGET,
            bloomery_levers::CARD_MARGIN,
            bloomery_levers::RESIDENCY,
            bloomery_levers::HOST_POPULATE,
            bloomery_levers::HOST_LOCK,
            bloomery_levers::CARD_DONTNEED,
            bloomery_levers::R8,
            bloomery_levers::PIN_MAIN,
        ])?;
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let read = PlanInputs::read(&split)?;
        let verify = verify_bytes(&read.hp, ctx)?;
        let read = read.with_verify_reserve(verify);
        let machine = workstation::plan_on(gate_card::room()?, read.hp.n_layer);
        let place = PlanLevers::from_levers(&levers)?;
        let at = u64::try_from(ctx)?;
        let picked = hy4_pass::pick(&read, ctx, &machine, &|i, m| {
            i.plan(m, at, &place).map(|_| ())
        })?;
        let Picked { shape, .. } = picked.map_err(|no| no.to_string())?;
        let inputs = hy4_pass::inputs_for(&read, ctx, shape)?;
        let plan = inputs.plan(&machine, at, &place)?;
        let word = levers
            .residency()
            .unwrap_or(bloomery_levers::RESIDENCY_SERVING);
        let t = Instant::now();
        let mut m: GpuModel<Body> = Body::open_placed_with(
            split,
            (&plan, &inputs),
            0,
            levers.host(),
            (Some(shape), Residency::parse(word)?),
        )?;
        m.set_mode(StepMode::Graph);
        println!(
            "load ctx={ctx} pass={} residency={word} card_experts={} host_experts={} \
             verify_reserve={verify} made={} in {:.1} s",
            hy4_pass::shape_name(shape),
            plan.n_l.iter().sum::<u64>(),
            plan.host.experts,
            m.body(NAME)?.verify_device_bytes(),
            t.elapsed().as_secs_f64()
        );
        Ok(Session::from_model(m, u32::try_from(ctx)?))
    }

    pub fn run() -> Result<(), GateError> {
        let args = parse()?;
        let path = match args.model {
            Some(p) => p,
            None => ref_model_path()?,
        };
        let text = std::fs::read_to_string(&args.text)
            .map_err(|e| format!("--text {}: {e}", args.text.display()))?;
        let mut prompt = Tokenizer::from_gguf(&path)?.encode(&text, true, false);
        if prompt.len() < args.depth {
            return Err(format!(
                "--text {}: {} ids, the prompt takes {}",
                args.text.display(),
                prompt.len(),
                args.depth
            )
            .into());
        }
        prompt.truncate(args.depth);
        let mut s = open(&path, args.ctx)?;
        if let Some(how) = args.second {
            let (gpu, w, body) = s.model_mut().body_parts(NAME)?;
            body.set_verify_stream(gpu, w, how)?;
            println!("the verify's second stream: {how:?}");
        }
        let card = s.model().gpu().device_name()?;
        let mut ids = vec![stand(&mut s, &prompt)?];
        while ids.len() < args.ids {
            let last = ids[ids.len() - 1];
            ids.push(s.step(last, Want::Argmax)?.argmax());
        }
        let ks: Vec<usize> = std::iter::once(1).chain(args.ks).collect();
        let checked = &ids[..CHECKED.min(ids.len())];
        stand(&mut s, &prompt)?;
        let mut want = Vec::with_capacity(checked.len());
        for &id in checked {
            pass(&mut s, &[id])?;
            want.push(s.row_logits(0)?.to_vec());
        }
        for &k in &ks[1..] {
            rows_are_steps(&mut s, &prompt, (checked, &want), k)?;
        }
        let mut arms: Vec<Vec<Arm>> = ks.iter().map(|_| Vec::new()).collect();
        for _ in 0..args.rounds {
            for (i, &k) in ks.iter().enumerate() {
                arms[i].push(arm(&mut s, &prompt, &ids, k)?);
            }
        }
        s.reset()?;
        s.model_mut().set_mode(StepMode::Eager);
        {
            let (gpu, _, body) = s.model_mut().body_parts(NAME)?;
            body.verify_mut()
                .ok_or("the load holds its verify")?
                .arm_taps(gpu)?;
        }
        if args.rounds == 0 {
            for &k in &ks[1..] {
                let (picks, apart) = distinct(&mut s, &prompt, (&ids, k), false)?;
                println!(
                    "hy4 picks k={k}: picks={picks:.1} distinct={apart:.1} share={:.3} a pass over {} ids of {}",
                    apart / picks,
                    ids.len(),
                    args.text.display()
                );
            }
            return Ok(());
        }
        let mut step_ms = None;
        for (&k, rounds) in ks.iter().zip(&arms) {
            let mut ms: Vec<f64> = rounds.iter().flat_map(|a| a.ms.iter().copied()).collect();
            let passes = ms.len();
            ms.sort_by(f64::total_cmp);
            let (least, mid, most) = (ms[0], ms[passes / 2], ms[passes - 1]);
            let step = *step_ms.get_or_insert(mid);
            Record::new(&VERIFY_ROWS)
                .w("arm", if k == 1 { "step" } else { "pass" })
                .u("depth", args.depth as u64)
                .u("k", k as u64)
                .u("repeats", passes as u64)
                .f("median_ms", mid)
                .f("min_ms", least)
                .f("max_ms", most)
                .f("spread_pct", (most - least) / mid * 100.0)
                .f("c_v", mid / step)
                .w("card", &card)
                .print();
            let mean =
                |f: &dyn Fn(&Arm) -> f64| rounds.iter().map(f).sum::<f64>() / rounds.len() as f64;
            // The step's own picks are one row's, all distinct.
            let (picks, apart) = match k {
                1 => (mean(&|a| a.slots), mean(&|a| a.slots)),
                _ => distinct(&mut s, &prompt, (&ids, k), true)?,
            };
            println!(
                "hy4 verify k={k}: host_leg_ms={:.3} host_slots={:.1} host_picks={picks:.1} \
                 distinct_host_experts={apart:.1} distinct_share={:.3} a pass",
                mean(&|a| a.leg_ms),
                mean(&|a| a.slots),
                apart / picks
            );
        }
        Ok(())
    }
}
