//! `ppl_glmloop` — GLM-5.4's loss tool: the engine's own run of a GGUF over a fixed id file, written as an
//! ik KL-divergence base file (`bloomery_gpu_gates::kld`), so that `kld_diff` prints how far one
//! quantization of the model sits from another on the same text.
//!
//!     BLOOMERY_REF_MODEL=<first shard> ppl_glmloop (--ids FILE | --ids-of BASE.kld) --run CTX[xCHUNKS]=OUT.kld ...
//!                            [--plan-ctx C] [--host-only] [--units]
//!     kld_diff A.kld B.kld                    mean KLD ± SE, p50/p99/max, same top, PPL of A and of B
//!
//! The command line is `bloomery_gpu_gates::kld::cli`'s, and so is what a run scores: a chunk runs from an
//! empty model one id a step, and each position from `CTX/2` through `CTX-2` is scored against the id after
//! it. The `kld_base` line's `ppl` is the exponential of the mean loss over those positions. The model is
//! planned as `generate_glmloop` plans it, at `--plan-ctx` positions, `--host-only` with no routed expert
//! on the card.
//!
//! `--units` feeds a chunk's ids through the first scored one in the prompt batch's units and steps the
//! rest: `kld_diff` of that base and the same file's without it reads how far a prompt's rows sit from the
//! steps' at the whole depth of a file.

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
    use bloomery_levers::{CARD_BUDGET, HOST_LOCK, HOST_POPULATE};

    use crate::glmloop_open::{Ask, open};

    const SPEC: Spec = Spec {
        tool: "ppl_glmloop",
        own: &[],
        switches: &["--host-only", "--units"],
        plan_only: None,
    };

    struct Walked {
        m: GlmLoopModel,
        vocab: usize,
        /// Under `--units`, the ids asked for and not fed: they run at the next read of the logits, more
        /// than one of them as a prompt.
        held: Option<Vec<u32>>,
    }

    impl PplModel for Walked {
        fn reset(&mut self) -> Result<(), GateError> {
            if let Some(held) = &mut self.held {
                held.clear();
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
        let levers = bloomery_levers::at_main(&[CARD_BUDGET, HOST_POPULATE, HOST_LOCK])?;
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let args = Args::parse(&SPEC, &raw)?;
        let ids = args.ids()?;
        let ask = Ask {
            ctx: args.plan_ctx(),
            mode: StepMode::Graph,
            host_only: args.switch("--host-only"),
            plan_only: false,
        };
        let m = open(&ref_model_path()?, &levers, &ask)?
            .ok_or("ppl_glmloop: the open stopped at its plan")?
            .into_model();
        let vocab = m.n_vocab()?;
        let held = args.switch("--units").then(Vec::new);
        let ids = ids.for_vocab(vocab)?;
        args.walk(&mut Walked { m, vocab, held }, &ids, vocab)
    }
}

#[cfg(not(feature = "glmloop"))]
fn main() {
    eprintln!("ppl_glmloop: built without the `glmloop` feature");
    std::process::exit(2);
}
