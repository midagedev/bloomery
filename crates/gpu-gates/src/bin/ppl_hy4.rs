//! `ppl_hy4` — Hy4-flash's loss tool: the engine's own run of a GGUF over a fixed id file, written as an ik
//! KL-divergence base file (`bloomery_gpu_gates::kld`), so that `kld_diff` prints how far one quantization
//! of the model sits from another on the same text.
//!
//!     BLOOMERY_REF_MODEL=<first shard> ppl_hy4 (--ids FILE | --ids-of BASE.kld) --run CTX[xCHUNKS]=OUT.kld ...
//!                            [--plan-ctx C] [--host-only] [--units]
//!     kld_diff A.kld B.kld                    mean KLD ± SE, p50/p99/max, same top, PPL of A and of B
//!
//! The command line is `bloomery_gpu_gates::kld::cli`'s, and so is what a run scores: a chunk runs from an
//! empty model, and each position from `CTX/2` through `CTX-2` is scored against the id after it. A chunk
//! is stepped one id at a time; `--units` feeds its ids through the first scored one by the placed prompt
//! pass and steps the rest. The pass reads its activations in int8 where a Q8_0 step reads f32, so a run
//! with it is compared with another run with it, and a small loss is read from two runs without it.
//! The plan runs no residency machine, `--host-only` with no routed expert on the card.

#[cfg(feature = "hy4")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("ppl_hy4", cli::run())
}

#[cfg(feature = "hy4")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "hy4")]
#[path = "shared/hy4_open.rs"]
mod hy4_open;

#[cfg(feature = "hy4")]
mod cli {
    use bloomery_gpu::GpuModel;
    use bloomery_gpu_gates::kld::PplModel;
    use bloomery_gpu_gates::kld::cli::{Args, Spec};
    use bloomery_gpu_gates::{GateError, ref_model_path};
    use bloomery_gpu_hy4::{Body, prompt_placed};
    use bloomery_levers::{CARD_BUDGET, CARD_EXPERTS_CAP, HOST_LOCK, HOST_POPULATE};

    use crate::hy4_open::{Ask, open};

    const SPEC: Spec = Spec {
        tool: "ppl_hy4",
        own: &[],
        switches: &["--host-only", "--units"],
        plan_only: None,
    };

    struct Walked {
        m: GpuModel<Body>,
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
                        prompt_placed(&mut self.m, ids)?;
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
        let levers =
            bloomery_levers::at_main(&[CARD_BUDGET, CARD_EXPERTS_CAP, HOST_POPULATE, HOST_LOCK])?;
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let args = Args::parse(&SPEC, &raw)?;
        let ids = args.ids()?;
        let units = args.switch("--units");
        let ask = Ask {
            ctx: args.plan_ctx(),
            host_only: args.switch("--host-only"),
            pass: units,
            plan_only: false,
        };
        let m = open(&ref_model_path()?, &levers, &ask)?
            .ok_or("ppl_hy4: the open stopped at its plan")?;
        let vocab = m.n_vocab()?;
        let held = units.then(Vec::new);
        let ids = ids.for_vocab(vocab)?;
        args.walk(&mut Walked { m, vocab, held }, &ids, vocab)
    }
}

#[cfg(not(feature = "hy4"))]
fn main() {
    eprintln!("ppl_hy4: built without the `hy4` feature");
    std::process::exit(2);
}
