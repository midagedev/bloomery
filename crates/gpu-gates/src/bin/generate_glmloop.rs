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
//! (the host wall of its steps: a look, no measurement), under `BLOOMERY_STEP_STATS` the host tier's
//! `stat step` a step and `stat summary`, and `tier` where experts are paged. The card's experts stay where
//! the plan put them unless `BLOOMERY_RESIDENCY` names a rule. A flag the run would not read is refused by
//! name.

#[cfg(feature = "glmloop")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_glmloop", greedy_cli::run::<glmloop::GlmLoop>())
}

#[cfg(feature = "glmloop")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glmloop")]
#[path = "shared/hybrid_tool.rs"]
mod hybrid_tool;

#[cfg(feature = "glmloop")]
#[path = "shared/greedy_cli.rs"]
mod greedy_cli;

#[cfg(feature = "glmloop")]
#[path = "shared/tool_glmloop.rs"]
mod glmloop;

#[cfg(feature = "glmloop")]
mod family {
    use bloomery_gpu_gates::GateError;
    use bloomery_gpu_glmloop::prefill::T_MAX;
    use bloomery_gpu_glmloop::{Body, GlmLoopModel, N_USED, collect};

    use crate::glmloop::GlmLoop;
    use crate::greedy_cli::{Attach, Family};

    const NAME: &str = "generate_glmloop";

    impl Family for GlmLoop {
        const UNIT: usize = T_MAX;
        const PICKS: usize = N_USED;
        const FLAG: &'static str = "--effort";
        const WORDS: &'static str = "low or high";
        const COLLECT: Option<Attach<Body>> = Some(|m| {
            collect::attach(m)?;
            Ok(())
        });

        fn switch(word: &str) -> Option<(&'static str, serde_json::Value)> {
            let taken = ["low", "high"].contains(&word);
            taken.then(|| ("reasoning_effort", word.into()))
        }

        fn arm_picks(m: &mut GlmLoopModel) -> Result<(), GateError> {
            Body::arm_taps(m, true)?;
            Ok(Body::arm_unit_taps(m, true)?)
        }

        fn picks(m: &GlmLoopModel, unit: bool) -> Result<Vec<Vec<u32>>, GateError> {
            Ok(m.body(NAME)?.picks(m.gpu(), unit)?)
        }

        fn visits(m: &GlmLoopModel) -> Result<Vec<usize>, GateError> {
            Ok(m.body(NAME)?.routed_visits())
        }
    }
}

#[cfg(not(feature = "glmloop"))]
fn main() {
    eprintln!("generate_glmloop: built without the `glmloop` feature");
    std::process::exit(2);
}
