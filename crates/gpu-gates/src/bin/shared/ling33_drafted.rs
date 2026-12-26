//! `gate_ling33_dspark real`: the publisher's DSpark draft beside the whole Ling 3.3 file, on texts.
//!
//!     gate_ling33_dspark real --target T.gguf --draft D.gguf --text NAME=FILE [--text …]
//!         [--ids 256] [--ctx 8192] [--rounds 2] [--bonus L]… [--no-plain-load] [--dump DIR]
//!
//! A text is a prompt as the model reads it, its template's markup spelled out; the answer is greedy. Two
//! loads: the target as a server with no draft opens it, then the target planned with the draft's room. It
//! prints, a line each:
//!
//! - `plain`: the steps' median and mean ms and the ids a second, of each load;
//! - `rows`: a verify of 2, 3 and 4 of the answer's own ids, all kept: its median ms, and that over the
//!   step's. What a further row costs, whatever the draft;
//! - `profile`: at every position of the answer, the share of blocks right in their first 1, 2 and 3 ids,
//!   the block's median ms, and by the confidence the draft gave an id the share that were right among those
//!   whose block was right before them. Twice: the draft over the whole prompt, then over its last [`LATE`]
//!   ids alone, as behind a conversation put back from a saved state;
//! - `drafted`: the answer under the draft behind the width chooser, as the server runs it: ids a second,
//!   ids a pass, the passes by the rows they kept and by the ids they verified, and the gain over each
//!   load's plain steps.
//!
//! `--bonus L` (as often as wanted) runs the last two once more a round on the same load with the resident
//! bonus L on every decode row's picks (`BLOOMERY_ROUTE_RESIDENT_BONUS`'s value), the steps' and the verify's
//! alike; every line names its bonus, and the arms' order turns round each round. `over_plain` is the gain over
//! the best steps of that text with no bonus. An arm's captures are dropped and made again before its first
//! timed pass.
//!
//! `BLOOMERY_STEP_STATS=1` prints on stderr, for each timed answer, the host tier's `stat step` a pass and its
//! `stat summary` behind a line that names the answer: `wall_us` the pass, `leg_us` the host's experts in it.
//!
//! The answers' ids are compared with the plain run's of the same load and bonus. `BLOOMERY_RESIDENCY=off` fixes where
//! every expert lies, so the drafted ids are the steps' own and a difference fails the run; under the serving
//! word the machine moves experts between the two arms' passes and the count of equal ids is a reading.
//!
//! `--dump DIR` writes what each text's first block read and gave, for the publisher's own weights to be run
//! on the same rows (`tools/ref/ling33-dspark-ref.py`): `NAME.taps.f32`, the window's tapped rows, and
//! `NAME.json`.
//!
//! The timing lease belongs to the caller; without one the times are no measurement.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use app::Session;
use app::arch::Batch;
use app::arch::ling33::dspark::{DraftFile, LingDspark};
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu_gates::host_stats::SeatStats;
use bloomery_gpu_gates::{GateError, checks_failed, verdict};
use bloomery_gpu_ling33::draft::pass::MAX_ROWS;
use bloomery_gpu_ling33::{Body, Released};
use model::arch::ling33::batch::LATENT_KV;
use model::placement::PlanLevers;
use runtime::width::{Choosing, Chosen, Mode, Rule, Seed, Wall};
use runtime::{Advance, Draft, Speculative, TappedPrompt, Target, Verify, Want};
use tokenizer::Tokenizer;

use crate::gate_card;
use crate::ling33_open::{Ask, draft_file, drafted, plain};
use crate::quiet::Quiet;

/// The ids a proposal holds.
const WIDTH: usize = MAX_ROWS - 1;
/// A verify's cost before it is read, in plain steps: 1.35, 1.65 and 1.95 at 2, 3 and 4 rows [derived: the
/// middle of the round's two cost models].
const SEED: Seed = Seed {
    pass: 0.05,
    row: 0.30,
};
/// The prompt's last ids the draft reads in the second `profile` of a text.
const LATE: usize = 32;
/// The ids of the untimed answer behind an arm's captures.
const WARM: usize = 32;
const WHAT: &str = "gate_ling33_dspark real";
/// The confidence bins of `profile`.
const BINS: usize = 5;

type S = Session<Body<Released>>;
type Spec = Speculative<Choosing<LingDspark>, MAX_ROWS>;

struct Args {
    target: PathBuf,
    draft: PathBuf,
    texts: Vec<(String, PathBuf)>,
    ids: usize,
    ctx: usize,
    rounds: usize,
    bonus: Vec<f32>,
    plain_load: bool,
    dump: Option<PathBuf>,
}

fn parse(mut a: impl Iterator<Item = String>) -> Result<Args, GateError> {
    let (mut target, mut draft) = (None, None);
    let mut args = Args {
        target: PathBuf::new(),
        draft: PathBuf::new(),
        texts: Vec::new(),
        ids: 256,
        ctx: 8192,
        rounds: 2,
        bonus: Vec::new(),
        plain_load: true,
        dump: None,
    };
    while let Some(flag) = a.next() {
        if flag == "--no-plain-load" {
            args.plain_load = false;
            continue;
        }
        let v = a.next().ok_or_else(|| format!("{flag}: no value"))?;
        let n = || -> Result<usize, GateError> {
            v.parse()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("{flag}: {v:?} is not a count").into())
        };
        match flag.as_str() {
            "--target" => target = Some(PathBuf::from(&v)),
            "--draft" => draft = Some(PathBuf::from(&v)),
            "--text" => {
                let (name, path) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--text {v:?}: NAME=FILE"))?;
                args.texts.push((name.to_owned(), PathBuf::from(path)));
            }
            "--ids" => args.ids = n()?,
            "--ctx" => args.ctx = n()?,
            "--rounds" => args.rounds = n()?,
            "--bonus" => args.bonus.push(
                v.parse()
                    .ok()
                    .filter(|b: &f32| b.is_finite() && *b > 0.0)
                    .ok_or_else(|| format!("--bonus {v:?} is not a bonus above 0"))?,
            ),
            "--dump" => args.dump = Some(PathBuf::from(&v)),
            other => return Err(format!("real: no flag {other:?}").into()),
        }
    }
    args.target = target.ok_or("--target <the model's GGUF>")?;
    args.draft = draft.ok_or("--draft <the draft's GGUF>")?;
    if args.texts.is_empty() {
        return Err("--text NAME=FILE: one text at least".into());
    }
    Ok(args)
}

struct Text {
    name: String,
    prompt: Vec<u32>,
}

/// The ids an answer took and the ms of each pass that took them; the prompt's own argmax is the first id
/// and in no pass.
struct Run {
    ids: Vec<u32>,
    ms: Vec<f64>,
}

impl Run {
    /// The mean ms an id.
    fn per_id(&self) -> f64 {
        self.ms.iter().sum::<f64>() / (self.ids.len() - 1) as f64
    }
}

fn median(ms: &[f64]) -> f64 {
    let mut v = ms.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The step statistics of the timed answers under `BLOOMERY_STEP_STATS`; none reads nothing.
struct Parts(Option<SeatStats>);

impl Parts {
    fn open(s: &S, on: bool) -> Result<Parts, GateError> {
        let m = s.model();
        let stats = match on {
            true => Some(SeatStats::open(m.body(WHAT)?.host_tier(), m.gpu())?),
            false => None,
        };
        Ok(Parts(stats))
    }

    /// Behind a prompt call: the answer's passes count from here.
    fn prompted(&mut self, s: &S) -> Result<(), GateError> {
        let m = s.model();
        match &mut self.0 {
            Some(stats) => stats.rebase(m.body(WHAT)?.host_tier(), m.gpu()),
            None => Ok(()),
        }
    }

    fn pass(&mut self, s: &S, ms: f64) -> Result<(), GateError> {
        let m = s.model();
        let wall = Duration::from_secs_f64(ms / 1e3);
        match &mut self.0 {
            Some(stats) => stats.step(m.body(WHAT)?.host_tier(), m.gpu(), wall),
            None => Ok(()),
        }
    }

    /// The summary of the passes since the last, behind the answer's name.
    fn say(&mut self, what: std::fmt::Arguments<'_>) {
        if let Some(stats) = &mut self.0 {
            eprintln!("answer {what}");
            stats.flush();
        }
    }
}

fn named(bonus: Option<f32>) -> String {
    bonus.map_or_else(|| "none".to_owned(), |b| b.to_string())
}

/// The load's decode rows under `bonus` from here on: every capture dropped, the dial set as a load sets it,
/// and the step and each width of a verify captured again over `ids`, the first of an answer to `prompt`.
fn arm(s: &mut S, bonus: Option<f32>, (prompt, ids): (&[u32], &[u32])) -> Result<(), GateError> {
    let m = s.model_mut();
    m.set_mode(StepMode::Eager);
    m.set_mode(StepMode::Graph);
    <Body<Released> as Batch>::set_route_dials(m, &RouteDials::of(bonus, None), true)?;
    let ids = &ids[..WARM.min(ids.len())];
    verified::<2>(s, prompt, ids)?;
    verified::<3>(s, prompt, ids)?;
    verified::<4>(s, prompt, ids)?;
    steps(s, prompt, WARM, &mut Parts(None))?;
    Ok(())
}

fn steps(s: &mut S, prompt: &[u32], n: usize, parts: &mut Parts) -> Result<Run, GateError> {
    s.reset()?;
    let mut ids = vec![s.prompt(prompt, Want::Argmax)?.argmax()];
    parts.prompted(s)?;
    let mut ms = Vec::with_capacity(n);
    for i in 0..n {
        let t = Instant::now();
        ids.push(s.step(ids[i], Want::Argmax)?.argmax());
        ms.push(since(t));
        parts.pass(s, ms[i])?;
    }
    Ok(Run { ids, ms })
}

fn print_plain((load, bonus): (&str, Option<f32>), text: &Text, round: usize, r: &Run) {
    println!(
        "plain load={load} bonus={} text={} round={round} prompt={} ids={} median_ms={:.2} mean_ms={:.2} \
         ids_s={:.2}",
        named(bonus),
        text.name,
        text.prompt.len(),
        r.ids.len(),
        median(&r.ms),
        r.per_id(),
        1e3 / r.per_id()
    );
}

/// The median ms of verifies of `M` of `ids`, every row kept.
fn verified<const M: usize>(s: &mut S, prompt: &[u32], ids: &[u32]) -> Result<f64, GateError> {
    s.reset()?;
    s.prompt(prompt, Want::Argmax)?;
    let mut ms = Vec::new();
    for rows in ids.as_chunks::<M>().0 {
        let t = Instant::now();
        s.verify::<M>(*rows)?;
        s.commit(M)?;
        ms.push(since(t));
    }
    // The first pass captures its graph.
    Ok(median(&ms[1.min(ms.len())..]))
}

/// How many of `block`'s ids are `after`'s, from the first.
fn right(block: &[u32], after: &[u32]) -> usize {
    block.iter().zip(after).take_while(|(a, b)| a == b).count()
}

/// Every position's block against what the target then took ([module doc](self)), untimed but for the block.
/// The draft reads the prompt's last `context` rows alone, as behind a conversation put back.
fn profile(
    s: &mut S,
    d: &mut LingDspark,
    text: &Text,
    (n, context): (usize, usize),
) -> Result<(), GateError> {
    s.reset()?;
    let (before, read) = text.prompt.split_at(text.prompt.len() - context);
    if !before.is_empty() {
        s.prompt(before, Want::Argmax)?;
    }
    let mut last = Draft::prompt(d, s, read)?;
    let mut ids = vec![last];
    let mut blocks: Vec<([u32; WIDTH], [f32; WIDTH])> = Vec::with_capacity(n);
    let mut ms = Vec::with_capacity(n);
    for _ in 0..n {
        let (mut out, mut p) = ([0u32; WIDTH], [0f32; WIDTH]);
        let t = Instant::now();
        Draft::propose_p(d, s, last, &mut out, &mut p)?;
        ms.push(since(t));
        blocks.push((out, p));
        let next = s.step(last, Want::Argmax)?.argmax();
        Draft::stepped(d, s, last, next)?;
        ids.push(next);
        last = next;
    }
    let mut by_len = [0usize; WIDTH];
    let (mut seen, mut held) = ([0usize; BINS], [0usize; BINS]);
    // The blocks whose every id the run reached.
    let scored = n.saturating_sub(WIDTH - 1);
    for (i, (out, p)) in blocks.iter().take(scored).enumerate() {
        let k = right(out, &ids[i + 1..]);
        by_len.iter_mut().take(k).for_each(|c| *c += 1);
        for (j, &p) in p.iter().enumerate().take(k + 1) {
            let bin = ((p * BINS as f32) as usize).min(BINS - 1);
            seen[bin] += 1;
            held[bin] += usize::from(j < k);
        }
    }
    let share = |c: usize, of: usize| match of {
        0 => "-".to_owned(),
        of => format!("{:.3}", c as f64 / of as f64),
    };
    println!(
        "profile text={} context={context} of {} blocks={scored} right_1_2_3={:?} \
         rows_kept_at_4={:.2} draft_ms={:.2} confidence_bins={BINS} asked={seen:?} right={:?}",
        text.name,
        text.prompt.len(),
        by_len.map(|c| share(c, scored)),
        1.0 + by_len.iter().sum::<usize>() as f64 / scored.max(1) as f64,
        median(&ms),
        std::array::from_fn::<_, BINS, _>(|b| share(held[b], seen[b])),
    );
    Ok(())
}

/// The rows, the anchor and the answer of `text`'s first block, in `dir`.
fn dump(
    s: &mut S,
    d: &mut LingDspark,
    file: &DraftFile,
    text: &Text,
    dir: &Path,
) -> Result<(), GateError> {
    let window = file.hp().window;
    s.reset()?;
    let (mut from, mut rows) = (None, Vec::<u8>::new());
    s.prompt_tapped(&text.prompt, window, &mut |first, got| {
        from.get_or_insert(first);
        rows.extend(got.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    })?;
    s.reset()?;
    let last = Draft::prompt(d, s, &text.prompt)?;
    let (mut out, mut p) = ([0u32; WIDTH], [0f32; WIDTH]);
    Draft::propose_p(d, s, last, &mut out, &mut p)?;
    std::fs::create_dir_all(dir)?;
    let of = |end: &str| dir.join(format!("{}.{end}", text.name));
    std::fs::write(of("taps.f32"), rows)?;
    let json = format!(
        "{{\"text\": \"{}\", \"first\": {}, \"pos\": {}, \"last\": {last}, \"ids\": {out:?}, \"p\": \
         {p:?}}}\n",
        text.name,
        from.ok_or("the prompt call handed over no row")?,
        text.prompt.len(),
    );
    std::fs::write(of("json"), json)?;
    println!("dump text={} dir={}", text.name, dir.display());
    Ok(())
}

fn answer(
    s: &mut S,
    spec: &mut Spec,
    (prompt, n): (&[u32], usize),
    parts: &mut Parts,
) -> Result<Run, GateError> {
    s.reset()?;
    let first = Advance::prompt(spec, s, prompt)?;
    Advance::begin(spec, s, prompt, first)?;
    parts.prompted(s)?;
    let (mut ids, mut ms) = (vec![first], Vec::with_capacity(n));
    while ids.len() <= n {
        let last = ids[ids.len() - 1];
        let t = Instant::now();
        Advance::pass(spec, s, last, &mut ids)?;
        ms.push(since(t));
        parts.pass(s, ms[ms.len() - 1])?;
    }
    Ok(Run { ids, ms })
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), GateError> {
    let args = parse(args)?;
    let levers = bloomery_levers::at_main(&[
        bloomery_levers::CARD_BUDGET,
        bloomery_levers::CARD_MARGIN,
        bloomery_levers::RESIDENCY,
        bloomery_levers::HOST_POPULATE,
        bloomery_levers::HOST_LOCK,
        bloomery_levers::CARD_DONTNEED,
        bloomery_levers::R8,
        bloomery_levers::PIN_MAIN,
        bloomery_levers::RESEAT,
        bloomery_levers::STEP_STATS,
    ])?;
    let word = levers
        .residency()
        .unwrap_or(bloomery_levers::RESIDENCY_SERVING);
    let residency = Residency::parse(word)?;
    let fixed = matches!(residency, Residency::Off);
    let tokenizer = Tokenizer::from_gguf(&args.target)?;
    let mut texts = Vec::new();
    for (name, path) in &args.texts {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("--text {name}: {}: {e}", path.display()))?;
        let prompt = tokenizer.encode(&text, false, true);
        if prompt.len() + args.ids + MAX_ROWS > args.ctx {
            return Err(format!(
                "--text {name}: {} ids and {} after them pass --ctx {}",
                prompt.len(),
                args.ids,
                args.ctx
            )
            .into());
        }
        texts.push(Text {
            name: name.clone(),
            prompt,
        });
    }
    let file = draft_file(&args.target, &args.draft)?;
    let ask = Ask {
        card: gate_card::room()?,
        ctx: args.ctx,
        place: PlanLevers::from_levers(&levers)?,
        host: levers.host(),
        residency,
        kv: LATENT_KV,
        route: RouteDials::OFF,
        reseat: levers.reseat(),
    };
    let mut quiet = Parts(None);
    let mut alone = vec![f64::INFINITY; texts.len()];
    if args.plain_load {
        let t = Instant::now();
        let mut s: S = plain(&args.target, ask.clone())?;
        println!("load=alone residency={word} in {:.1} s", since(t) / 1e3);
        for round in 0..args.rounds {
            for (text, best) in texts.iter().zip(&mut alone) {
                let r = steps(&mut s, &text.prompt, args.ids, &mut quiet)?;
                print_plain(("alone", None), text, round, &r);
                *best = best.min(r.per_id());
            }
        }
    }
    let t = Instant::now();
    // SAFETY: `d` moves into `spec`, declared after `s` and dropped before it.
    let (mut d, mut s) = unsafe { drafted::<Released>(&args.target, &file, ask) }?;
    println!(
        "load=beside residency={word} draft_bytes={} in {:.1} s",
        d.resident_bytes(),
        since(t) / 1e3
    );
    let mut firsts = Vec::with_capacity(texts.len());
    for text in &texts {
        if let Some(dir) = &args.dump {
            dump(&mut s, &mut d, &file, text, dir)?;
        }
        let whole = text.prompt.len();
        for context in [whole, LATE.min(whole)] {
            profile(&mut s, &mut d, text, (args.ids, context))?;
        }
        let r = steps(&mut s, &text.prompt, args.ids, &mut quiet)?;
        let step = median(&r.ms);
        let ms = [
            verified::<2>(&mut s, &text.prompt, &r.ids)?,
            verified::<3>(&mut s, &text.prompt, &r.ids)?,
            verified::<4>(&mut s, &text.prompt, &r.ids)?,
        ];
        println!(
            "rows text={} step_ms={step:.2} rows_2_3_4_ms={:?} over_step={:?}",
            text.name,
            ms.map(|v| format!("{v:.2}")),
            ms.map(|v| format!("{:.3}", v / step))
        );
        firsts.push(r.ids);
    }
    let rule = Rule {
        seed: Some(SEED),
        cut_to_step: true,
        follow_step: true,
        ..Rule::DEFAULT
    };
    let choosing =
        Chosen::<S>::choosing_by(d, Mode::Cost, rule, Wall::new())?.on_window::<MAX_ROWS>()?;
    let mut spec: Spec = s.with_draft(choosing, &mut Quiet)?;
    let mut parts = Parts::open(&s, levers.step_stats())?;
    let arms: Vec<Option<f32>> = std::iter::once(None)
        .chain(args.bonus.iter().copied().map(Some))
        .collect();
    let mut ok = true;
    let mut plain_best = vec![f64::INFINITY; texts.len()];
    for round in 0..args.rounds {
        let mut order = arms.clone();
        if round % 2 == 1 {
            order.reverse();
        }
        for bonus in order {
            if arms.len() > 1 {
                arm(&mut s, bonus, (&texts[0].prompt, &firsts[0]))?;
                answer(&mut s, &mut spec, (&texts[0].prompt, WARM), &mut quiet)?;
                spec.draft_mut().take_tally();
            }
            let word = named(bonus);
            for (t, text) in texts.iter().enumerate() {
                let base = steps(&mut s, &text.prompt, args.ids, &mut parts)?;
                print_plain(("beside", bonus), text, round, &base);
                parts.say(format_args!(
                    "plain bonus={word} text={} round={round}",
                    text.name
                ));
                if bonus.is_none() {
                    plain_best[t] = plain_best[t].min(base.per_id());
                }
                let r = answer(&mut s, &mut spec, (&text.prompt, args.ids), &mut parts)?;
                parts.say(format_args!(
                    "drafted bonus={word} text={} round={round}",
                    text.name
                ));
                let tally = spec.draft_mut().take_tally();
                let same = right(&r.ids, &base.ids);
                let held = same == r.ids.len().min(base.ids.len());
                println!(
                    "drafted bonus={word} text={} round={round} ids={} mean_ms={:.2} ids_s={:.2} \
                     ids_a_pass={:.2} passes_by_kept={:?} passes_by_drafted_ids={:?} \
                     over_plain_beside={:.3} over_plain={:.3} over_plain_alone={:.3} \
                     ids_as_plain={same} of {} {}",
                    text.name,
                    r.ids.len(),
                    r.per_id(),
                    1e3 / r.per_id(),
                    (r.ids.len() - 1) as f64 / r.ms.len() as f64,
                    tally.kept,
                    tally.widths,
                    base.per_id() / r.per_id(),
                    plain_best[t] / r.per_id(),
                    alone[t] / r.per_id(),
                    base.ids.len(),
                    if fixed {
                        verdict(held).to_string()
                    } else {
                        "(a reading: the residency machine moves experts)".to_owned()
                    }
                );
                ok &= held || !fixed;
            }
        }
    }
    drop(spec);
    if !ok {
        return Err(checks_failed());
    }
    println!("PASSED: gate_ling33_dspark real");
    Ok(())
}
