//! `generate_glmloop` — GLM-5.4's greedy CLI, and the collector of its importance matrix, over the app's
//! session of the `glm_loop` body (`crates/gpu-glmloop`).
//!
//!     generate_glmloop (--chat TEXT)... | --tokens a,b,c [-n N] [--ctx C] [--effort low|high] [--host-only]
//!                      [--routes DIR] [--cache-type-k FMT]
//!     generate_glmloop --plan [--ctx C] [--host-only] [--cache-type-k FMT]
//!     generate_glmloop --imatrix OUT --text FILE [--ctx C] [--chunks N] [--save-every K] [--resume]
//!
//! Defaults: N 64, C 4096. The model is `$BLOOMERY_REF_MODEL` (its first shard), planned on the one card in
//! view beside the host at the bytes this machine has available (`BLOOMERY_HOST_ROOM` gives another room);
//! the experts that room cannot hold are read from the file through the NVMe tier.
//!
//! `--chat` renders its text as one user turn by the file's own chat template, `--effort` the template's
//! `reasoning_effort` (its own default without it), and each `--chat` runs from an empty model on one load.
//! `--tokens` feeds ids as they are. A run is greedy and stops after N ids or at an end-of-generation id.
//! `--routes` also writes what the router picked, a file a prompt: `DIR/<k>.u16`, for every position run
//! the 8 experts of each routed visit in the walk's order, little-endian (`[positions][visits][8]`); its
//! `routes` line on stdout names the file, its positions, how many of them were the prompt's and the
//! stored layer of each visit. The copies cost a launch a visit, so such a run's `look` times nothing.
//! `--cache-type-k` stores the cached latents in the form the server's flag of that name takes (`f16`
//! without it), and `BLOOMERY_KV_FLOOR` and `BLOOMERY_KV_HOST` place them as on the server (unset, the
//! whole context's on the card).
//! `--plan` prints the plan's lines and ends before the load: it reads the shards' headers alone.
//!
//! `--imatrix` collects instead of generating (`bloomery_gpu_gates::imatrix_walk`): FILE cut into chunks of
//! C ids, each run from an empty model in units of rows, the collector attached
//! (`bloomery_gpu_glmloop::collect`), on a plan with no routed expert on the card. `--save-every K` writes
//! the collection so far every K chunks and `--resume` goes on from OUT at the chunk it names.
//!
//! The lines on stdout: `load`, `capture`, then for each prompt `prompt_ids`, `tokens`, `text` and a `look`
//! (the host wall of its steps: a look, no measurement), and `tier` where experts are paged. A flag the
//! run would not read is refused by name.

#[cfg(feature = "glmloop")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_glmloop", cli::run())
}

#[cfg(feature = "glmloop")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glmloop")]
#[path = "shared/glmloop_open.rs"]
mod glmloop_open;

#[cfg(feature = "glmloop")]
mod cli {
    use std::path::Path;
    use std::time::Instant;

    use app::arch::glmloop::GlmLoopSession;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::{GateError, imatrix_walk, ref_model_path};
    use bloomery_gpu_glmloop::prefill::{T_MAX, prompt};
    use bloomery_gpu_glmloop::{Body, GlmLoopModel, N_USED, collect};
    use bloomery_levers::{CARD_BUDGET, HOST_LOCK, HOST_POPULATE, KV_FLOOR, KV_HOST};
    use gguf::{Split, Value};
    use runtime::{Target, Want};
    use tokenizer::Tokenizer;

    use crate::glmloop_open::{Ask, cache_type, open};

    const NAME: &str = "generate_glmloop";

    /// The flags that take a value, then those that take none.
    const VALUED: [&str; 11] = [
        "--chat",
        "--tokens",
        "-n",
        "--ctx",
        "--effort",
        "--imatrix",
        "--text",
        "--chunks",
        "--save-every",
        "--routes",
        "--cache-type-k",
    ];
    const SWITCHES: [&str; 3] = ["--host-only", "--plan", "--resume"];

    fn refuse(what: impl std::fmt::Display) -> GateError {
        format!("{NAME}: {what}").into()
    }

    /// The command line as (flag, value) pairs in order, a switch's value empty.
    struct Args(Vec<(String, String)>);

    impl Args {
        fn read() -> Result<Args, GateError> {
            let mut out: Vec<(String, String)> = Vec::new();
            let mut words = std::env::args().skip(1);
            while let Some(flag) = words.next() {
                let value = if SWITCHES.contains(&flag.as_str()) {
                    String::new()
                } else if VALUED.contains(&flag.as_str()) {
                    let value = words.next();
                    value.ok_or_else(|| refuse(format!("{flag} needs a value")))?
                } else {
                    return Err(refuse(format!(
                        "{flag}: the flags are {}, {}",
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

    pub fn run() -> Result<(), GateError> {
        let acts_on = [CARD_BUDGET, HOST_POPULATE, HOST_LOCK, KV_FLOOR, KV_HOST];
        let levers = bloomery_levers::at_main(&acts_on)?;
        let args = Args::read()?;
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
            open(&path, &levers, &ask)?;
            return Ok(());
        }
        let tok = Tokenizer::from_gguf(&path)?;
        let opened = |ask: &Ask| {
            let s = open(&path, &levers, ask)?;
            s.ok_or_else(|| refuse("the open stopped at its plan"))
        };
        if let Some(out) = args.text("--imatrix") {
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
            let text = args
                .text("--text")
                .ok_or_else(|| refuse("--imatrix needs --text FILE"))?;
            let cut = (args.count("--chunks")?, args.count("--save-every")?);
            (ask.host_only, ask.mode) = (true, StepMode::Eager);
            let mut s = opened(&ask)?;
            return walk(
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
                "--effort",
                "--host-only",
                "--routes",
                "--cache-type-k",
            ],
        )?;
        let n = args.count("-n")?.unwrap_or(64);
        let prompts = prompts(&args, &path, &tok)?;
        for ids in &prompts {
            if ids.is_empty() || ids.len() + n > ask.ctx {
                return Err(refuse(format!(
                    "a prompt of {} ids and {n} more: at least one id, and at most --ctx {}",
                    ids.len(),
                    ask.ctx
                )));
            }
        }
        let dir = args.text("--routes").map(Path::new);
        if dir.is_some() {
            // A replayed step writes no tap.
            ask.mode = StepMode::Eager;
        }
        let mut s = opened(&ask)?;
        let Some(dir) = dir else {
            for ids in &prompts {
                greedy(&mut s, &tok, ids, n)?;
            }
            return Ok(());
        };
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Body::arm_taps(s.model_mut(), true)?;
        Body::arm_unit_taps(s.model_mut(), true)?;
        for (k, ids) in prompts.iter().enumerate() {
            routes(&mut s, &tok, ids, n, &dir.join(format!("{k}.u16")))?;
        }
        Ok(())
    }

    /// `n` greedy ids after `ids` from an empty model, every position's picks into `out`.
    fn routes(
        s: &mut GlmLoopSession,
        tok: &Tokenizer,
        ids: &[u32],
        n: usize,
        out: &Path,
    ) -> Result<(), GateError> {
        let m = s.model_mut();
        m.reset()?;
        // Positions, then visits, then ranks.
        let mut rows: Vec<u16> = Vec::new();
        let mut keep = |m: &GlmLoopModel, unit: bool| -> Result<usize, GateError> {
            let picks = m.body(NAME)?.picks(m.gpu(), unit)?;
            let held = picks.first().map_or(0, |p| p.len() / N_USED);
            for row in 0..held {
                for visit in &picks {
                    let of = &visit[row * N_USED..][..N_USED];
                    for &id in of {
                        rows.push(u16::try_from(id)?);
                    }
                }
            }
            Ok(held)
        };
        let (mut next, mut fed) = (0, 0);
        for unit in ids.chunks(T_MAX) {
            next = prompt(m, unit)?;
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
        let layers = m.body(NAME)?.routed_visits();
        println!(
            "routes {} positions={fed} prompt={} visits={layers:?}",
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
    fn prompts(args: &Args, path: &Path, tok: &Tokenizer) -> Result<Vec<Vec<u32>>, GateError> {
        if let Some(ids) = args.text("--tokens") {
            args.only(
                "--tokens",
                &["--tokens", "-n", "--ctx", "--host-only", "--routes"],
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
            if let Some(effort) = args.text("--effort") {
                // The template reads any other word as its own default.
                if !["low", "high"].contains(&effort) {
                    return Err(refuse(format!("--effort {effort:?} is not low or high")));
                }
                request["reasoning_effort"] = effort.into();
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

    /// `n` greedy ids after `ids` from an empty model, or as many as come before an end-of-generation id.
    fn greedy(
        s: &mut GlmLoopSession,
        tok: &Tokenizer,
        ids: &[u32],
        n: usize,
    ) -> Result<(), GateError> {
        s.reset()?;
        println!("prompt_ids {ids:?}");
        let t = Instant::now();
        let mut out = vec![s.prompt(ids, Want::Argmax)?.argmax()];
        let prompt = t.elapsed();
        let t = Instant::now();
        while out.len() < n && !tok.eog().contains(&out[out.len() - 1]) {
            let next = s.step(out[out.len() - 1], Want::Argmax)?.argmax();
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
        if let Some(t) = s.model().body(NAME)?.hybrid().nvme_tier() {
            let t = t.stats();
            println!(
                "tier slots_per_layer={} misses={} fills={} fill_bytes={} evictions={}",
                t.slots_per_layer, t.misses, t.fills, t.fill_bytes, t.evictions
            );
        }
        Ok(())
    }

    /// The collecting walk of `text` into `out`.
    fn walk(
        s: &mut GlmLoopSession,
        tok: &Tokenizer,
        files: (&str, &str),
        (ctx, (chunks, save_every)): (usize, (Option<usize>, Option<usize>)),
        resume: bool,
    ) -> Result<(), GateError> {
        let m = s.model_mut();
        collect::attach(m)?;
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
            for unit in chunk.chunks(T_MAX) {
                prompt(m, unit)?;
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
}

#[cfg(not(feature = "glmloop"))]
fn main() {
    eprintln!("generate_glmloop: built without the `glmloop` feature");
    std::process::exit(2);
}
