//! `ppl_glmloop` — GLM-5.4's loss tool: the engine's own run of a GGUF over a fixed id file, written as an
//! ik KL-divergence base file (`bloomery_gpu_gates::kld`), so that `kld_diff` prints how far one
//! quantization of the model sits from another on the same text.
//!
//!     BLOOMERY_REF_MODEL=<first shard> ppl_glmloop (--ids FILE | --ids-of BASE.kld) --run CTX[xCHUNKS]=OUT.kld ...
//!                            [--plan-ctx C] [--host-only] [--units [--ahead FILE]] [--cache-type-k FMT]
//!     kld_diff A.kld B.kld                    mean KLD ± SE, p50/p99/max, same top, PPL of A and of B
//!
//! The command line is `bloomery_gpu_gates::kld::cli`'s, and so is what a run scores: a chunk runs from an
//! empty model one id a step, and each position from `CTX/2` through `CTX-2` is scored against the id after
//! it. The `kld_base` line's `ppl` is the exponential of the mean loss over those positions. The model is
//! planned as `generate_glmloop` plans it, at `--plan-ctx` positions, `--host-only` with no routed expert
//! on the card. `--cache-type-k` stores the cached latents in another form than f16 (the server's words):
//! `kld_diff` of a base with it and one without reads what the form costs. `BLOOMERY_KV_FLOOR` and
//! `BLOOMERY_KV_HOST` place the caches as on the server; unset, the whole of `--plan-ctx` is on the card.
//!
//! `--units` feeds a chunk's ids through the first scored one in the prompt batch's units and steps the
//! rest: `kld_diff` of that base and the same file's without it reads how far a prompt's rows sit from the
//! steps' at the whole depth of a file.
//!
//! `--ahead` scores windows deep in a text without a scored step for every position before them. Line `i` of
//! its file holds the ids that the `i`-th chunk walked follows, spaces between them: they are fed in units
//! with the chunk's own, so `CTX` is the window (its second half is scored) and `--plan-ctx` holds the
//! longest line and a chunk. The base file holds the chunk's ids alone.

#[cfg(feature = "glmloop")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("ppl_glmloop", cli::run())
}

#[cfg(feature = "glmloop")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glmloop")]
#[path = "shared/glmloop_open.rs"]
mod glmloop_open;

#[cfg(feature = "glmloop")]
mod cli {
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::kld::PplModel;
    use bloomery_gpu_gates::kld::cli::{Args, Spec};
    use bloomery_gpu_gates::{GateError, ref_model_path};
    use bloomery_gpu_glmloop::GlmLoopModel;
    use bloomery_gpu_glmloop::prefill::prompt;
    use bloomery_levers::{CARD_BUDGET, HOST_LOCK, HOST_POPULATE, KV_FLOOR, KV_HOST};

    use crate::glmloop_open::{Ask, cache_type, open};

    const CACHE_TYPE: &str = "--cache-type-k";
    const AHEAD: &str = "--ahead";

    const SPEC: Spec = Spec {
        tool: "ppl_glmloop",
        own: &[CACHE_TYPE, AHEAD],
        switches: &["--host-only", "--units"],
        plan_only: None,
    };

    struct Walked {
        m: GlmLoopModel,
        vocab: usize,
        /// Under `--units`, the ids asked for and not fed: they run at the next read of the logits, more
        /// than one of them as a prompt.
        held: Option<Vec<u32>>,
        /// Under `--ahead`, the ids each chunk still to walk follows, in the order of the walk.
        ahead: Option<std::vec::IntoIter<Vec<u32>>>,
    }

    /// The lines of an `--ahead` file; a line of no id and a word that is no id are errors naming the line.
    fn read_ahead(path: &str) -> Result<Vec<Vec<u32>>, GateError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("ppl_glmloop: cannot read {AHEAD} {path}: {e}"))?;
        let line = |(n, line): (usize, &str)| {
            let ids: Result<Vec<u32>, _> = line.split_whitespace().map(str::parse).collect();
            match ids {
                Ok(ids) if !ids.is_empty() => Ok(ids),
                _ => Err(format!("ppl_glmloop: {path}:{}: not a line of ids", n + 1).into()),
            }
        };
        text.lines().enumerate().map(line).collect()
    }

    impl PplModel for Walked {
        fn reset(&mut self) -> Result<(), GateError> {
            if let Some(held) = &mut self.held {
                held.clear();
                if let Some(ahead) = &mut self.ahead {
                    let ids = ahead.next().ok_or_else(|| {
                        format!("ppl_glmloop: {AHEAD} has fewer lines than the runs have chunks")
                    })?;
                    held.extend(ids);
                }
            }
            Ok(self.m.reset()?)
        }

        fn step(&mut self, token: u32) -> Result<(), GateError> {
            match &mut self.held {
                Some(held) => held.push(token),
                None => {
                    self.m.step(&[token])?;
                }
            }
            Ok(())
        }

        fn logits(&mut self) -> Result<Vec<f32>, GateError> {
            if let Some(held) = &mut self.held {
                match held.as_slice() {
                    [] => {}
                    [one] => {
                        self.m.step(&[*one])?;
                    }
                    ids => {
                        prompt(&mut self.m, ids)?;
                    }
                }
                held.clear();
            }
            let mut row = vec![0.0; self.vocab];
            self.m.logits_into(&mut row)?;
            Ok(row)
        }
    }

    pub fn run() -> Result<(), GateError> {
        let acts_on = [CARD_BUDGET, HOST_POPULATE, HOST_LOCK, KV_FLOOR, KV_HOST];
        let levers = bloomery_levers::at_main(&acts_on)?;
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let args = Args::parse(&SPEC, &raw)?;
        let ids = args.ids()?;
        let ahead = args.value(AHEAD).map(read_ahead).transpose()?;
        if ahead.is_some() && !args.switch("--units") {
            return Err(
                format!("ppl_glmloop: {AHEAD} is fed in units: give --units with it").into(),
            );
        }
        let ask = Ask {
            ctx: args.plan_ctx(),
            mode: StepMode::Graph,
            host_only: args.switch("--host-only"),
            plan_only: false,
            kv: cache_type(args.value(CACHE_TYPE))?,
        };
        let m = open(&ref_model_path()?, &levers, &ask)?
            .ok_or("ppl_glmloop: the open stopped at its plan")?
            .into_model();
        let vocab = m.n_vocab()?;
        let held = args.switch("--units").then(Vec::new);
        let ids = ids.for_vocab(vocab)?;
        let past = |&&id: &&u32| id as usize >= vocab;
        if let Some(id) = ahead.iter().flatten().flatten().find(past) {
            return Err(format!("ppl_glmloop: {AHEAD}: id {id} is outside 0..{vocab}").into());
        }
        let mut walked = Walked {
            m,
            vocab,
            held,
            ahead: ahead.map(Vec::into_iter),
        };
        args.walk(&mut walked, &ids, vocab)?;
        match walked.ahead.map_or(0, |left| left.len()) {
            0 => Ok(()),
            n => Err(format!("ppl_glmloop: {n} lines of {AHEAD} have no chunk").into()),
        }
    }
}

#[cfg(not(feature = "glmloop"))]
fn main() {
    eprintln!("ppl_glmloop: built without the `glmloop` feature");
    std::process::exit(2);
}
