//! `generate_glmloop` — GLM-5.4's greedy CLI, and the collector of its importance matrix, over the app's
//! session of the `glm_loop` body (`crates/gpu-glmloop`).
//!
//!     generate_glmloop (--chat TEXT)... | --tokens a,b,c [-n N] [--ctx C] [--effort low|high] [--host-only]
//!     generate_glmloop --plan [--ctx C] [--host-only]
//!     generate_glmloop --imatrix OUT --text FILE [--ctx C] [--chunks N] [--save-every K] [--resume]
//!
//! Defaults: N 64, C 4096. The model is `$BLOOMERY_REF_MODEL` (its first shard), planned on the one card in
//! view beside the host at the bytes this machine has available (`BLOOMERY_HOST_ROOM` gives another room);
//! the experts that room cannot hold are read from the file through the NVMe tier.
//!
//! `--chat` renders its text as one user turn by the file's own chat template, `--effort` the template's
//! `reasoning_effort` (its own default without it), and each `--chat` runs from an empty model on one load.
//! `--tokens` feeds ids as they are. A run is greedy and stops after N ids or at an end-of-generation id.
//! `--plan` prints the plan's lines and ends before the load: it reads the shards' headers alone.
//!
//! `--imatrix` collects instead of generating (`bloomery_gpu_gates::imatrix_walk`): FILE cut into chunks of
//! C ids, each run from an empty model a step an id, the collector attached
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
    use bloomery_gpu_glmloop::collect;
    use bloomery_levers::{CARD_BUDGET, HOST_LOCK, HOST_POPULATE};
    use gguf::{Split, Value};
    use runtime::{Target, Want};
    use tokenizer::Tokenizer;

    use crate::glmloop_open::{Ask, open};

    const NAME: &str = "generate_glmloop";

    /// The flags that take a value, then those that take none.
    const VALUED: [&str; 9] = [
        "--chat",
        "--tokens",
        "-n",
        "--ctx",
        "--effort",
        "--imatrix",
        "--text",
        "--chunks",
        "--save-every",
    ];
    const SWITCHES: [&str; 3] = ["--host-only", "--plan", "--resume"];

    /// A collecting walk's step line comes every this many steps of a chunk.
    const PROGRESS_EVERY: usize = 128;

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
        let levers = bloomery_levers::at_main(&[CARD_BUDGET, HOST_POPULATE, HOST_LOCK])?;
        let args = Args::read()?;
        let path = ref_model_path()?;
        let mut ask = Ask {
            ctx: args.count("--ctx")?.unwrap_or(4096),
            mode: StepMode::Graph,
            host_only: args.has("--host-only"),
            plan_only: args.has("--plan"),
        };
        if ask.plan_only {
            args.only("--plan", &["--plan", "--ctx", "--host-only"])?;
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
        let mut s = opened(&ask)?;
        for ids in &prompts {
            greedy(&mut s, &tok, ids, n)?;
        }
        Ok(())
    }

    /// The runs' ids: `--tokens`, or each `--chat` as the file's template renders it.
    fn prompts(args: &Args, path: &Path, tok: &Tokenizer) -> Result<Vec<Vec<u32>>, GateError> {
        if let Some(ids) = args.text("--tokens") {
            args.only("--tokens", &["--tokens", "-n", "--ctx", "--host-only"])?;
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
            for (i, &id) in chunk.iter().enumerate() {
                m.step(&[id])?;
                if (i + 1) % PROGRESS_EVERY == 0 {
                    let s = t.elapsed().as_secs_f64();
                    eprintln!(
                        "imatrix step {}/{} wall_s={s:.1} chunk_projected_s={:.0}",
                        i + 1,
                        chunk.len(),
                        s / (i + 1) as f64 * chunk.len() as f64
                    );
                }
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
