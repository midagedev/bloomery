//! `generate_ling33` — Ling 3.3 Flash's greedy CLI over the app's session of the `bailingmoe3` body
//! (`crates/gpu-ling33`).
//!
//!     generate_ling33 (--chat TEXT)... | --tokens a,b,c [-n N] [--ctx C] [--thinking on|off] [--host-only]
//!                     [--routes DIR] [--cache-type-k FMT]
//!     generate_ling33 --plan [--ctx C] [--host-only] [--cache-type-k FMT]
//!
//! Defaults: N 64, C 4096. The model is `$BLOOMERY_REF_MODEL` (its first shard), planned on the one card in
//! view beside the host at the bytes this machine has available (`BLOOMERY_HOST_ROOM` gives another room);
//! the experts that room cannot hold are read from the file through the NVMe tier. The command line and what
//! it prints are the ones of `generate_glmloop` (`shared/greedy_cli.rs`), but for the chat template's switch
//! and the importance collector, which this body has none of.
//!
//! `--chat` renders its text as one user turn by the file's own chat template, `--thinking` the template's
//! `enable_thinking` (on without it), and each `--chat` runs from an empty model on one load.
//! `--tokens` feeds ids as they are. A run is greedy and stops after N ids or at an end-of-generation id.
//! `BLOOMERY_STEP_STATS=1` prints the host tier's `stat step` a step and `stat summary` after a prompt's
//! last. `BLOOMERY_RESIDENCY` names the rule the card's experts move by, as on the server; without it they
//! stay where the plan put them.
//! `--routes` writes what the router picked, a file a prompt: `DIR/<k>.u16`, for every position run the 8
//! experts of each routed layer, ascending layers, little-endian (`[positions][visits][8]`); its `routes`
//! line on stdout names the file, its positions, how many of them were the prompt's and the stored layer of
//! each visit. The copies cost a launch a layer, so such a run times nothing and takes no
//! `BLOOMERY_STEP_STATS`.
//! `--plan` prints the plan's lines and ends before the load: it reads the shards' headers alone.
//!
//! The lines on stdout: `load` (with the routed experts the plan put on the card), `capture` (the step
//! graph's nodes), then for each prompt `prompt_ids`, `tokens`, `text` and a `look` (the host wall of its
//! steps: a look, no measurement), and `tier` where experts are paged. A flag the run would not read is
//! refused by name.

#[cfg(feature = "ling33")]
fn main() -> std::process::ExitCode {
    use bloomery_gpu_ling33::{Cut, Released};
    use ling33::{Ling, routes_as_the_cut};

    let run = routes_as_the_cut().and_then(|cut| {
        if cut {
            greedy_cli::run::<Ling<Cut>>()
        } else {
            greedy_cli::run::<Ling<Released>>()
        }
    });
    bloomery_gpu_gates::exit_with("generate_ling33", run)
}

#[cfg(feature = "ling33")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "ling33")]
#[path = "shared/hybrid_tool.rs"]
mod hybrid_tool;

#[cfg(feature = "ling33")]
#[path = "shared/greedy_cli.rs"]
mod greedy_cli;

#[cfg(feature = "ling33")]
#[path = "shared/tool_ling33.rs"]
mod ling33;

#[cfg(feature = "ling33")]
mod family {
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::routed_block::RouterEntry;
    use bloomery_gpu_gates::GateError;
    use bloomery_gpu_ling33::Body;
    use bloomery_gpu_ling33::prefill::T_MAX;

    use crate::greedy_cli::{Attach, Family};
    use crate::ling33::Ling;

    const NAME: &str = "generate_ling33";

    impl<R: RouterEntry + 'static> Family for Ling<R> {
        const UNIT: usize = T_MAX;
        const PICKS: usize = R::N_USED;
        const FLAG: &'static str = "--thinking";
        const WORDS: &'static str = "on or off";
        const COLLECT: Option<Attach<Body<R>>> = None;

        fn switch(word: &str) -> Option<(&'static str, serde_json::Value)> {
            let on = match word {
                "on" => true,
                "off" => false,
                _ => return None,
            };
            Some(("enable_thinking", on.into()))
        }

        fn arm_picks(m: &mut GpuModel<Body<R>>) -> Result<(), GateError> {
            Ok(Body::arm_picks(m)?)
        }

        fn picks(m: &GpuModel<Body<R>>, unit: bool) -> Result<Vec<Vec<u32>>, GateError> {
            Ok(m.body(NAME)?.picks(m.gpu(), unit)?)
        }

        fn visits(m: &GpuModel<Body<R>>) -> Result<Vec<usize>, GateError> {
            Ok(m.body(NAME)?.routed_layers())
        }
    }
}

#[cfg(not(feature = "ling33"))]
fn main() {
    eprintln!("generate_ling33: built without the `ling33` feature");
    std::process::exit(2);
}
