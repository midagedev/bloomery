//! `bench_verify_rows` — what one verify pass of `k` rows costs against one plain step, on the dense Qwen3.8-27B
//! (`qwen35`, `Body35`) at batch 1: `c_v(k)` = the unit's wall / the step's wall at the same seeded depth.
//!
//!     bench_verify_rows [--model PATH] [--depths 6,1024,4096] [--ks 2,3,..,64] [--ctx N]
//!
//! The model is `--model`, else `BLOOMERY_REF_MODEL`; a file whose `general.architecture` is not `qwen35` is refused by
//! name. Every depth is seeded with `seed_depth` (the cache rows a prompt of that length leaves, not its values: no
//! kernel's cost reads them). The units, all at batch 1:
//!
//! - `step`: one plain decode step through the captured graph (k = 1), the denominator of `c_v`;
//! - `pass`, k = 2..=8: `step_rows::<k>`, the captured pass of k rows with every row's argmax read back;
//! - `wide`, k = 9..=64: a call of k ids through the wide (GEMM) arm, eager, one ubatch (`PrefillPath::Wide`). The
//!   call reads the argmax of its last row only, so it leaves out the per-row heads a verify of k rows would add.
//!
//! Each unit gets one discarded warm-up (it captures the pass's graph), then `REPEATS` samples; the units are
//! interleaved inside every repeat, and every sample re-seeds its depth before the timed region. The `verify rows`
//! record carries the median, least and greatest wall, the spread, `c_v` and the card's name; the `verify witness`
//! record before and after each depth carries the card's SM clock and clock-event mask, so a run states its conditions.
//!
//! `--ks` takes values in 2..=64, `--depths` positions of at least 1, `--ctx` the cache rows (default: the deepest
//! depth plus the widest unit); a depth that leaves no room for the widest requested unit in `--ctx` is refused by
//! name. The timing lease belongs to `tools/ref/bench-verify-rows.sh` (`just bench-verify-rows`); a run
//! with no lease is a functional run, not a measurement. A number from another machine carries `CONTRIBUTING.md`'s
//! evidence list (docs/evaluating.md, "Verify cost").

use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::record::{self, BENCH_VERIFY_ROWS, Record, VERIFY_ROWS, VERIFY_WITNESS};

#[path = "shared/qwen35_open.rs"]
#[allow(
    dead_code,
    reason = "the loader serves several bins; this one reads the open"
)]
mod qwen35_open;

fn main() -> std::process::ExitCode {
    record::at_main("bench_verify_rows", BENCH_VERIFY_ROWS);
    bloomery_gpu_gates::exit_with("bench_verify_rows", bench::run())
}

mod bench {
    use super::qwen35_open;
    use super::{GateError, Record, VERIFY_ROWS, VERIFY_WITNESS};
    use bloomery_gpu::arch::qwen3moe::{PrefillPath, Qwen35moeModel, WIDE_FROM};
    use bloomery_gpu::model::{MAX_PASS_ROWS, StepMode};
    use runtime::autotune::{REPEATS, median};
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    /// The widest unit: the wide arm's most rows here (a 32-row verify and a 32-row draft packed in one pass).
    pub const MAX_K: usize = 64;
    /// The first token of a unit; row `r` is `TOKEN + r`, below every vocabulary the body runs.
    const TOKEN: u32 = 1000;
    const USAGE: &str = "bench_verify_rows [--model PATH] [--depths 6,1024,4096] [--ks 2,3,..,64] [--ctx N]\n\
        times one verify unit of k rows (2..=64; k <= 8 the captured pass, k >= 9 the wide arm, eager) against one plain\n\
        step at seeded depths on the dense Qwen3.8-27B (architecture qwen35): c_v(k) = unit median / step median.\n\
        the model is --model, else BLOOMERY_REF_MODEL. A measurement runs under `just bench-verify-rows` (the timing\n\
        lease and a prediction card); a number from another machine carries CONTRIBUTING.md's evidence list.";
    const DEFAULT_DEPTHS: [usize; 3] = [6, 1024, 4096];

    /// One timed unit.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Unit {
        Step,
        Pass(usize),
        Wide(usize),
    }

    impl Unit {
        pub fn of(k: usize) -> Unit {
            match k {
                1 => Unit::Step,
                k if k <= MAX_PASS_ROWS => Unit::Pass(k),
                k => Unit::Wide(k),
            }
        }

        fn arm(self) -> &'static str {
            match self {
                Unit::Step => "step",
                Unit::Pass(_) => "pass",
                Unit::Wide(_) => "wide",
            }
        }

        fn rows(self) -> usize {
            match self {
                Unit::Step => 1,
                Unit::Pass(k) | Unit::Wide(k) => k,
            }
        }
    }

    struct Args {
        model: Option<PathBuf>,
        depths: Vec<usize>,
        ks: Vec<usize>,
        ctx: Option<usize>,
    }

    /// `text` as a comma list of whole numbers.
    fn list(flag: &str, text: &str) -> Result<Vec<usize>, GateError> {
        text.split(',')
            .map(|w| {
                w.trim().parse::<usize>().map_err(|_| {
                    GateError::from(format!(
                        "{flag}: {w:?} is not a whole number (a comma list)"
                    ))
                })
            })
            .collect()
    }

    /// The row counts to time: every `k` in 2..=[`MAX_K`], by name otherwise; sorted, once each.
    pub fn check_ks(ks: &[usize]) -> Result<Vec<usize>, GateError> {
        if ks.is_empty() {
            return Err("--ks names no row count".into());
        }
        if let Some(k) = ks.iter().find(|&&k| !(2..=MAX_K).contains(&k)) {
            return Err(format!(
                "--ks {k}: a verify unit holds 2 to {MAX_K} rows (the captured pass takes 2..={MAX_PASS_ROWS}, \
                 the wide arm {WIDE_FROM}..={MAX_K})"
            )
            .into());
        }
        let mut ks = ks.to_vec();
        ks.sort_unstable();
        ks.dedup();
        Ok(ks)
    }

    /// The cache rows the run opens: `ctx` when named, else the deepest depth and the widest unit. A depth with no room
    /// for the widest unit in it is refused by name.
    pub fn plan_ctx(
        depths: &[usize],
        widest: usize,
        ctx: Option<usize>,
    ) -> Result<usize, GateError> {
        if depths.is_empty() {
            return Err("--depths names no depth".into());
        }
        if depths.contains(&0) {
            return Err("--depths 0: a depth is at least 1 position".into());
        }
        let deepest = depths.iter().copied().max().unwrap_or(0);
        let ctx = ctx.unwrap_or(deepest + widest);
        match depths.iter().find(|&&d| d + widest > ctx) {
            Some(d) => Err(format!(
                "depth {d} plus a unit of {widest} rows is {} positions, past the plan's context of {ctx}; \
                 raise --ctx or drop the depth",
                d + widest
            )
            .into()),
            None => Ok(ctx),
        }
    }

    /// Refused by name unless the file's `general.architecture` is `qwen35`.
    pub fn refuse_unless_qwen35(arch: Option<&str>) -> Result<(), GateError> {
        match arch {
            Some("qwen35") => Ok(()),
            other => Err(format!(
                "the model is {:?}; the verify-cost bench times the dense Qwen3.8 file, architecture \"qwen35\"",
                other.unwrap_or("<missing>")
            )
            .into()),
        }
    }

    fn parse() -> Result<Args, GateError> {
        let mut a = std::env::args().skip(1);
        let mut args = Args {
            model: None,
            depths: DEFAULT_DEPTHS.to_vec(),
            ks: (2..=16).collect(),
            ctx: None,
        };
        while let Some(flag) = a.next() {
            let value = a
                .next()
                .ok_or_else(|| format!("{flag}: a value is due after it"))?;
            match flag.as_str() {
                "--model" => args.model = Some(PathBuf::from(value)),
                "--depths" => args.depths = list(&flag, &value)?,
                "--ks" => args.ks = list(&flag, &value)?,
                "--ctx" => {
                    let n = value.parse::<usize>();
                    args.ctx =
                        Some(n.map_err(|_| format!("--ctx: {value:?} is not a whole number"))?);
                }
                _ => return Err(format!("unknown flag {flag:?}").into()),
            }
        }
        args.ks = check_ks(&args.ks)?;
        Ok(args)
    }

    /// `step_rows::<K>` over `TOKEN..`, its last row's token.
    fn pass_of<const K: usize>(m: &mut Qwen35moeModel) -> Result<u32, GateError> {
        let tokens: [u32; K] = std::array::from_fn(|r| TOKEN + r as u32);
        Ok(m.step_rows::<K>(tokens)?[K - 1])
    }

    /// One run of `unit` from where the model stands, to the token the unit read back.
    fn run_unit(m: &mut Qwen35moeModel, unit: Unit) -> Result<u32, GateError> {
        match unit {
            Unit::Step => Ok(m.step(&[TOKEN])?),
            Unit::Pass(2) => pass_of::<2>(m),
            Unit::Pass(3) => pass_of::<3>(m),
            Unit::Pass(4) => pass_of::<4>(m),
            Unit::Pass(5) => pass_of::<5>(m),
            Unit::Pass(6) => pass_of::<6>(m),
            Unit::Pass(7) => pass_of::<7>(m),
            Unit::Pass(8) => pass_of::<8>(m),
            Unit::Pass(k) => Err(format!(
                "a pass of {k} rows: the captured pass takes 2..={MAX_PASS_ROWS}"
            )
            .into()),
            Unit::Wide(k) => {
                let ids: Vec<u32> = (0..k).map(|r| TOKEN + r as u32).collect();
                Ok(m.prefill_with(&ids, PrefillPath::Wide)?)
            }
        }
    }

    /// One sample: the depth seeded (untimed), then the unit's wall in ms.
    fn sample(m: &mut Qwen35moeModel, depth: usize, unit: Unit) -> Result<f64, GateError> {
        m.seed_depth(depth)?;
        let t = Instant::now();
        run_unit(m, unit)?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }

    /// The `REPEATS` samples a unit took, in ms.
    type Samples = [f64; REPEATS];

    /// (median, least, greatest) of `s`.
    pub fn summary(s: &Samples) -> (f64, f64, f64) {
        let lo = s.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = s.iter().copied().fold(0.0f64, f64::max);
        (median(s), lo, hi)
    }

    /// `c_v`: the unit's median over the step's.
    pub fn cost_ratio(unit_ms: f64, step_ms: f64) -> f64 {
        unit_ms / step_ms
    }

    /// The driver's clocks for every card named `card`: `index:mhz:mask` words, comma-joined; the named reason when it
    /// could not be asked.
    fn clocks_of(card: &str) -> String {
        let asked = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,clocks.sm,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ])
            .output();
        let out = match asked {
            Ok(o) if o.status.success() => o.stdout,
            Ok(o) => {
                let code = o
                    .status
                    .code()
                    .map_or_else(|| "signal".to_string(), |c| c.to_string());
                return format!("unavailable-nvidia-smi-exit-{code}");
            }
            Err(e) => {
                return format!(
                    "unavailable-{}",
                    e.to_string().replace(char::is_whitespace, "_")
                );
            }
        };
        let text = String::from_utf8_lossy(&out);
        let words: Vec<String> = text
            .lines()
            .filter_map(|l| {
                let f: Vec<&str> = l.split(',').map(str::trim).collect();
                match f.as_slice() {
                    [i, name, mhz, mask] if *name == card => Some(format!("{i}:{mhz}:{mask}")),
                    _ => None,
                }
            })
            .collect();
        if words.is_empty() {
            format!(
                "unavailable-no-card-named-{}",
                card.replace(char::is_whitespace, "_")
            )
        } else {
            words.join(",")
        }
    }

    fn witness(phase: &str, depth: usize, card: &str) -> Result<(), GateError> {
        Record::new(&VERIFY_WITNESS)
            .w("phase", phase)
            .u("depth", depth)
            .w("clocks", clocks_of(card))
            .w("card", card)
            .print();
        Ok(())
    }

    /// Every unit at one depth: a discarded warm-up each, then `REPEATS` repeats with the units interleaved.
    fn at_depth(
        m: &mut Qwen35moeModel,
        depth: usize,
        units: &[Unit],
        card: &str,
    ) -> Result<(), GateError> {
        for &u in units {
            sample(m, depth, u)?;
        }
        let mut times = vec![[0.0f64; REPEATS]; units.len()];
        for r in 0..REPEATS {
            for (t, &u) in times.iter_mut().zip(units) {
                t[r] = sample(m, depth, u)?;
            }
        }
        let step_ms = median(&times[0]);
        for (&u, t) in units.iter().zip(&times) {
            let (med, lo, hi) = summary(t);
            Record::new(&VERIFY_ROWS)
                .w("arm", u.arm())
                .u("depth", depth)
                .u("k", u.rows())
                .u("repeats", REPEATS)
                .f("median_ms", med)
                .f("min_ms", lo)
                .f("max_ms", hi)
                .f("spread_pct", (hi - lo) / med * 100.0)
                .f("c_v", cost_ratio(med, step_ms))
                .w("card", card)
                .print();
        }
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[])?;
        if std::env::args().any(|a| a == "--help" || a == "-h") {
            println!("{USAGE}");
            return Ok(());
        }
        let a = parse()?;
        let widest = a.ks.last().copied().unwrap_or(2);
        let ctx = plan_ctx(&a.depths, widest, a.ctx)?;
        let path = match a.model {
            Some(p) => p,
            None => bloomery_gpu_gates::ref_model_path()?,
        };
        let split =
            gguf::Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        refuse_unless_qwen35(split.architecture())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        drop(split);
        // One ubatch holds the widest unit, so the wide arm runs it whole and the arena stays small.
        let (mut m, _) = qwen35_open::open(&path, ctx, widest.max(WIDE_FROM))?;
        m.set_mode(StepMode::Graph);
        let card = m.gpu().device_name()?;
        let mut units = vec![Unit::Step];
        units.extend(a.ks.iter().map(|&k| Unit::of(k)));
        for &depth in &a.depths {
            witness("pre", depth, &card)?;
            at_depth(&mut m, depth, &units, &card)?;
            witness("post", depth, &card)?;
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ks_outside_two_to_sixty_four_are_refused_by_name() {
            for bad in [vec![1], vec![65], vec![2, 0], vec![]] {
                assert!(check_ks(&bad).is_err(), "{bad:?}");
            }
            assert_eq!(check_ks(&[16, 2, 2, 9]).unwrap(), vec![2, 9, 16]);
        }

        #[test]
        fn a_depth_past_the_plans_context_is_refused_by_name() {
            assert_eq!(plan_ctx(&[6, 4096], 16, None).unwrap(), 4112);
            assert!(plan_ctx(&[6, 4096], 16, Some(4100)).is_err());
            assert!(plan_ctx(&[0], 16, None).is_err());
        }

        #[test]
        fn a_file_that_is_not_qwen35_is_refused_by_name() {
            assert!(refuse_unless_qwen35(Some("qwen35")).is_ok());
            for bad in [Some("qwen35moe"), Some("clef"), Some("llama"), None] {
                assert!(refuse_unless_qwen35(bad).is_err(), "{bad:?}");
            }
        }

        #[test]
        fn a_row_count_picks_its_arm_and_c_v_is_the_median_ratio() {
            assert_eq!(Unit::of(8), Unit::Pass(8));
            assert_eq!(Unit::of(9), Unit::Wide(9));
            let (med, lo, hi) = summary(&[3.0, 1.0, 2.0, 5.0, 4.0]);
            assert_eq!((med, lo, hi), (3.0, 1.0, 5.0));
            assert_eq!(cost_ratio(24.0, 20.0), 1.2);
        }
    }
}
