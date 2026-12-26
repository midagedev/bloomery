//! The greedy command line of a placed family (`generate_glmloop`, `generate_ling33`), its routes file and
//! its importance collector. The binary's own doc says what a family's flags mean. A tool includes it by
//! `#[path]` beside `shared/hybrid_tool.rs`.
//!
//! Three things read a run's lines: a person (`text`, `look`), `tools/` (`load`, `capture`, `stat step`,
//! `stat summary`: the host tier's records, `record::groups::host_stats::STATS`) and a replay of the
//! router's picks (`routes`: the file's name, the positions in it, how many of them were the prompt's, and
//! the stored layer of each routed visit; the file is `[positions][visits][8]`, u16 little-endian).

use std::path::Path;
use std::time::Instant;

use app::Session;
use app::arch::Batch;
use bloomery_gpu::GpuModel;
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::host_stats::{Probe, print_stats};
use bloomery_gpu_gates::{GateError, imatrix_walk, record, ref_model_path};
use bloomery_levers::{RESIDENCY, STEP_STATS};
use gguf::{Split, Value};
use runtime::{Target, Want};
use tokenizer::Tokenizer;

use crate::hybrid_tool::{Ask, OPEN_LEVERS, Tool, cache_type, open};

/// What a family gives its command line beside the open.
pub trait Family: Tool {
    /// The most rows a prompt unit holds, and the experts a routed row picks.
    const UNIT: usize;
    const PICKS: usize;

    /// The flag that asks the file's chat template for its own switch, and the words it takes.
    const FLAG: &'static str;
    const WORDS: &'static str;
    /// The template's variable `word` sets and its value; `None` for a word the flag does not take.
    fn switch(word: &str) -> Option<(&'static str, serde_json::Value)>;

    /// Keep the router's picks of every step and prompt unit from here on.
    fn arm_picks(m: &mut GpuModel<Self::Body>) -> Result<(), GateError>;
    /// Those of the last step or, with `unit`, of the last prompt unit: [`Family::PICKS`] a row, each
    /// routed visit's rows in the walk's order.
    fn picks(m: &GpuModel<Self::Body>, unit: bool) -> Result<Vec<Vec<u32>>, GateError>;
    /// The stored layer of each routed visit, in that order.
    fn visits(m: &GpuModel<Self::Body>) -> Result<Vec<usize>, GateError>;

    /// The family's importance collector attached to a load with no routed expert on the card; `None` for a
    /// family that has none, whose `--imatrix` is refused before the load.
    const COLLECT: Option<Attach<Self::Body>>;
}

/// Attaches a family's importance collector.
pub type Attach<B> = fn(&mut GpuModel<B>) -> Result<(), GateError>;

const NAME: &str = "a generation tool";

/// The flags every family reads that take a value, then those that take none.
const VALUED: [&str; 10] = [
    "--chat",
    "--tokens",
    "-n",
    "--ctx",
    "--imatrix",
    "--text",
    "--chunks",
    "--save-every",
    "--routes",
    "--cache-type-k",
];
const SWITCHES: [&str; 3] = ["--host-only", "--plan", "--resume"];

/// The binary's exit prefixes its name to what a run returns.
fn refuse(what: impl std::fmt::Display) -> GateError {
    what.to_string().into()
}

/// The command line as (flag, value) pairs in order, a switch's value empty.
struct Args(Vec<(String, String)>);

impl Args {
    /// The process's arguments, `own` the family's flag beside [`VALUED`].
    fn read(own: &'static str) -> Result<Args, GateError> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut words = std::env::args().skip(1);
        while let Some(flag) = words.next() {
            let value = if SWITCHES.contains(&flag.as_str()) {
                String::new()
            } else if flag == own || VALUED.contains(&flag.as_str()) {
                let value = words.next();
                value.ok_or_else(|| refuse(format!("{flag} needs a value")))?
            } else {
                return Err(refuse(format!(
                    "{flag}: the flags are {}, {own}, {}",
                    VALUED.join(", "),
                    SWITCHES.join(", ")
                )));
            };
            if flag != "--chat" && out.iter().any(|(f, _)| *f == flag) {
                return Err(refuse(format!("{flag} is given once")));
            }
            out.push((flag, value));
        }
        Ok(Args(out))
    }

    fn has(&self, flag: &str) -> bool {
        self.0.iter().any(|(f, _)| f == flag)
    }

    fn text(&self, flag: &str) -> Option<&str> {
        let found = self.0.iter().find(|(f, _)| f == flag);
        found.map(|(_, v)| v.as_str())
    }

    fn count(&self, flag: &str) -> Result<Option<usize>, GateError> {
        let Some(v) = self.text(flag) else {
            return Ok(None);
        };
        match v.parse() {
            Ok(n) if n > 0 => Ok(Some(n)),
            _ => Err(refuse(format!("{flag} {v:?} is no count of at least 1"))),
        }
    }

    /// Refused by name: a flag given that `mode` does not read.
    fn only(&self, mode: &str, reads: &[&str]) -> Result<(), GateError> {
        match self.0.iter().find(|(f, _)| !reads.contains(&f.as_str())) {
            Some((f, _)) => Err(refuse(format!("{mode} does not read {f}"))),
            None => Ok(()),
        }
    }
}

/// The run of a family's binary.
pub fn run<F: Family>() -> Result<(), GateError> {
    let acts_on: Vec<&str> = OPEN_LEVERS.into_iter().chain([STEP_STATS]).collect();
    let levers = bloomery_levers::at_main(&acts_on)?;
    let args = Args::read(F::FLAG)?;
    let path = ref_model_path()?;
    let mut ask = Ask {
        ctx: args.count("--ctx")?.unwrap_or(4096),
        mode: StepMode::Graph,
        host_only: args.has("--host-only"),
        plan_only: args.has("--plan"),
        kv: cache_type(args.text("--cache-type-k"))?,
    };
    if ask.plan_only {
        args.only(
            "--plan",
            &["--plan", "--ctx", "--host-only", "--cache-type-k"],
        )?;
        open::<F>(&path, &levers, &ask)?;
        return Ok(());
    }
    let tok = Tokenizer::from_gguf(&path)?;
    let opened = |ask: &Ask| {
        let s = open::<F>(&path, &levers, ask)?;
        s.ok_or_else(|| refuse("the open stopped at its plan"))
    };
    if let Some(out) = args.text("--imatrix") {
        let attach = F::COLLECT
            .ok_or_else(|| refuse("--imatrix: the family has no importance collector"))?;
        args.only(
            "--imatrix",
            &[
                "--imatrix",
                "--text",
                "--ctx",
                "--chunks",
                "--save-every",
                "--resume",
            ],
        )?;
        if levers.step_stats() || levers.residency().is_some_and(|word| word != "off") {
            return Err(refuse(format!(
                "--imatrix reads neither {STEP_STATS} nor {RESIDENCY}"
            )));
        }
        let text = args
            .text("--text")
            .ok_or_else(|| refuse("--imatrix needs --text FILE"))?;
        let cut = (args.count("--chunks")?, args.count("--save-every")?);
        (ask.host_only, ask.mode) = (true, StepMode::Eager);
        let mut s = opened(&ask)?;
        attach(s.model_mut())?;
        return walk::<F>(
            &mut s,
            &tok,
            (text, out),
            (ask.ctx, cut),
            args.has("--resume"),
        );
    }
    args.only(
        "a generation",
        &[
            "--chat",
            "--tokens",
            "-n",
            "--ctx",
            F::FLAG,
            "--host-only",
            "--routes",
            "--cache-type-k",
        ],
    )?;
    let n = args.count("-n")?.unwrap_or(64);
    let prompts = prompts::<F>(&args, &path, &tok)?;
    for ids in &prompts {
        if ids.is_empty() || ids.len() + n > ask.ctx {
            return Err(refuse(format!(
                "a prompt of {} ids and {n} more: at least one id, and at most --ctx {}",
                ids.len(),
                ask.ctx
            )));
        }
    }
    let Some(dir) = args.text("--routes").map(Path::new) else {
        let mut s = opened(&ask)?;
        for ids in &prompts {
            greedy::<F>(&mut s, &tok, ids, n, levers.step_stats())?;
        }
        return Ok(());
    };
    if levers.step_stats() {
        return Err(refuse(format!(
            "{STEP_STATS} beside --routes: such a run copies picks between its launches, so its steps are \
             not the ones the statistics are read for"
        )));
    }
    // A replayed step writes no tap.
    ask.mode = StepMode::Eager;
    let mut s = opened(&ask)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    F::arm_picks(s.model_mut())?;
    for (k, ids) in prompts.iter().enumerate() {
        routes::<F>(&mut s, &tok, ids, n, &dir.join(format!("{k}.u16")))?;
    }
    Ok(())
}

/// `n` greedy ids after `ids` from an empty model, every position's picks into `out`.
fn routes<F: Family>(
    s: &mut Session<F::Body>,
    tok: &Tokenizer,
    ids: &[u32],
    n: usize,
    out: &Path,
) -> Result<(), GateError> {
    let m = s.model_mut();
    m.reset()?;
    let visits = F::visits(m)?;
    // Positions, then visits, then ranks.
    let mut rows: Vec<u16> = Vec::new();
    let mut keep = |m: &GpuModel<F::Body>, unit: bool| -> Result<usize, GateError> {
        let picks = F::picks(m, unit)?;
        let held = picks.first().map_or(0, |p| p.len() / F::PICKS);
        if picks.len() != visits.len() || picks.iter().any(|p| p.len() != held * F::PICKS) {
            return Err(refuse(format!(
                "the picks of {} visits, not {} of {held} rows",
                picks.len(),
                visits.len()
            )));
        }
        for row in 0..held {
            for visit in &picks {
                for &id in &visit[row * F::PICKS..][..F::PICKS] {
                    rows.push(u16::try_from(id)?);
                }
            }
        }
        Ok(held)
    };
    let (mut next, mut fed) = (0, 0);
    for unit in ids.chunks(F::UNIT) {
        next = F::feed(m, unit)?;
        fed += keep(m, true)?;
    }
    if fed != ids.len() {
        return Err(refuse(format!("{fed} rows of picks for {} ids", ids.len())));
    }
    let (mut said, mut row) = (vec![next], vec![0.0; m.n_vocab()?]);
    while said.len() < n && !tok.eog().contains(&next) {
        m.step(&[next])?;
        fed += keep(m, false)?;
        m.logits_into(&mut row)?;
        next = argmax(&row)?;
        said.push(next);
    }
    let bytes: Vec<u8> = rows.iter().flat_map(|id| id.to_le_bytes()).collect();
    std::fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("text {:?}", tok.decode(&said));
    println!(
        "routes {} positions={fed} prompt={} visits={visits:?}",
        out.display(),
        ids.len()
    );
    Ok(())
}

/// The first of the largest logits; a row with one that is no number is refused by name.
fn argmax(row: &[f32]) -> Result<u32, GateError> {
    if let Some(i) = row.iter().position(|v| v.is_nan()) {
        return Err(refuse(format!("logit {i} is not a number")));
    }
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    Ok(u32::try_from(best)?)
}

/// The runs' ids: `--tokens`, or each `--chat` as the file's template renders it.
fn prompts<F: Family>(
    args: &Args,
    path: &Path,
    tok: &Tokenizer,
) -> Result<Vec<Vec<u32>>, GateError> {
    if let Some(ids) = args.text("--tokens") {
        args.only(
            "--tokens",
            &[
                "--tokens",
                "-n",
                "--ctx",
                "--host-only",
                "--routes",
                "--cache-type-k",
            ],
        )?;
        let ids = ids.split(',').map(|id| id.trim().parse());
        return Ok(vec![ids.collect::<Result<_, _>>()?]);
    }
    let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let source = split
        .value("tokenizer.chat_template")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("the file holds no tokenizer.chat_template"))?;
    let template = jinja::ChatTemplate::parse(source)
        .map_err(|e| refuse(format!("the file's chat template: {e}")))?;
    let mut out = Vec::new();
    for (_, text) in args.0.iter().filter(|(f, _)| f == "--chat") {
        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": text}],
            "add_generation_prompt": true,
        });
        if let Some(word) = args.text(F::FLAG) {
            // The template reads any other word as its own default.
            let (variable, value) = F::switch(word)
                .ok_or_else(|| refuse(format!("{} {word:?} is not {}", F::FLAG, F::WORDS)))?;
            request[variable] = value;
        }
        let vars = request.as_object().ok_or("a request object")?;
        let text = template
            .render(vars)
            .map_err(|e| refuse(format!("the file's chat template: {e}")))?;
        out.push(tok.encode(&text, false, true));
    }
    if out.is_empty() {
        return Err(refuse("one of --chat, --tokens, --plan and --imatrix"));
    }
    Ok(out)
}

/// `n` greedy ids after `ids` from an empty model, or as many as come before an end-of-generation id. With
/// `stats` the host tier is read before the first step and after each, and the steps' records printed.
fn greedy<F: Family>(
    s: &mut Session<F::Body>,
    tok: &Tokenizer,
    ids: &[u32],
    n: usize,
    stats: bool,
) -> Result<(), GateError> {
    s.reset()?;
    println!("prompt_ids {ids:?}");
    let t = Instant::now();
    let mut out = vec![s.prompt(ids, Want::Argmax)?.argmax()];
    let prompt = t.elapsed();
    if let Some(did) = F::Body::take_reseat(s.model_mut()) {
        record::reseat(&did).print();
    }
    let mut probes = Vec::new();
    if stats {
        probes.push(probe::<F>(s, None)?);
    }
    let t = Instant::now();
    while out.len() < n && !tok.eog().contains(&out[out.len() - 1]) {
        let step = Instant::now();
        let next = s.step(out[out.len() - 1], Want::Argmax)?.argmax();
        let wall = step.elapsed();
        if stats {
            let read = probe::<F>(s, probes.last())?;
            probes.push(read.timed(wall));
        }
        eprintln!("token {} id={next} {:?}", out.len(), tok.decode(&[next]));
        out.push(next);
    }
    let steps = t.elapsed();
    println!("tokens {out:?}");
    println!("text {:?}", tok.decode(&out));
    println!(
        "look: {} prompt ids in {:.1} s, {} steps in {:.1} s (host wall, not a measurement)",
        ids.len(),
        prompt.as_secs_f64(),
        out.len() - 1,
        steps.as_secs_f64()
    );
    print_stats(&probes, 0);
    let tier = s.model().body(NAME)?.host_tier();
    if let Some(t) = tier.and_then(|tier| tier.nvme_tier()) {
        let t = t.stats();
        println!(
            "tier slots_per_layer={} misses={} fills={} fill_bytes={} evictions={}",
            t.slots_per_layer, t.misses, t.fills, t.fill_bytes, t.evictions
        );
    }
    Ok(())
}

/// One read of the host tier's counters, or of the process's alone on a load that holds none.
fn probe<F: Family>(s: &Session<F::Body>, prev: Option<&Probe>) -> Result<Probe, GateError> {
    let (m, gpu) = (s.model(), s.model().gpu());
    match m.body(NAME)?.host_tier() {
        Some(tier) => Probe::read(tier, gpu, prev),
        None => Probe::bare(gpu),
    }
}

/// The collecting walk of `text` into `out`.
fn walk<F: Family>(
    s: &mut Session<F::Body>,
    tok: &Tokenizer,
    files: (&str, &str),
    (ctx, (chunks, save_every)): (usize, (Option<usize>, Option<usize>)),
    resume: bool,
) -> Result<(), GateError> {
    let m = s.model_mut();
    let done = if resume {
        imatrix_walk::resume(m.gpu(), files.1)?
    } else {
        0
    };
    let cut = (ctx, chunks);
    imatrix_walk::collect(m, tok, files, cut, save_every, done, |m, chunk| {
        m.reset()?;
        let t = Instant::now();
        let mut fed = 0;
        for unit in chunk.chunks(F::UNIT) {
            F::feed(m, unit)?;
            fed += unit.len();
            let s = t.elapsed().as_secs_f64();
            eprintln!(
                "imatrix row {fed}/{} wall_s={s:.1} chunk_projected_s={:.0}",
                chunk.len(),
                s / fed as f64 * chunk.len() as f64
            );
        }
        Ok(())
    })
}
