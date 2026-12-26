//! `ppl_ling33` — Ling 3.3 Flash's loss tool: the engine's own run of a GGUF over a fixed id file, written as
//! an ik KL-divergence base file (`bloomery_gpu_gates::kld`), so that `kld_diff` prints how far one
//! quantization, or one router setting, of the model sits from another on the same text.
//!
//!     BLOOMERY_REF_MODEL=<first shard> ppl_ling33 (--ids FILE | --ids-of BASE.kld) --run CTX[xCHUNKS]=OUT.kld ...
//!                            [--plan-ctx C] [--host-only] [--units [--ahead FILE]] [--cache-type-k FMT]
//!     kld_diff A.kld B.kld                    mean KLD ± SE, p50/p99/max, same top, PPL of A and of B
//!
//! The command line is `bloomery_gpu_gates::kld::cli`'s and the walk `ppl_glmloop`'s (`shared/unit_ppl.rs`),
//! where each flag is told; the model is planned as `generate_ling33` plans it. `BLOOMERY_RESIDENCY` names
//! the rule the card's experts move by, as on the server: a setting that reads which experts are on the card
//! is scored under the rule it is served with.

#[cfg(feature = "ling33")]
fn main() -> std::process::ExitCode {
    use bloomery_gpu_ling33::{Cut, Released};
    use ling33::{Ling, routes_as_the_cut};

    const NAME: &str = "ppl_ling33";
    let run = routes_as_the_cut().and_then(|cut| {
        if cut {
            unit_ppl::run::<Ling<Cut>>(NAME)
        } else {
            unit_ppl::run::<Ling<Released>>(NAME)
        }
    });
    bloomery_gpu_gates::exit_with(NAME, run)
}

#[cfg(feature = "ling33")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "ling33")]
#[path = "shared/hybrid_tool.rs"]
mod hybrid_tool;

#[cfg(feature = "ling33")]
#[path = "shared/unit_ppl.rs"]
mod unit_ppl;

#[cfg(feature = "ling33")]
#[path = "shared/tool_ling33.rs"]
mod ling33;

#[cfg(not(feature = "ling33"))]
fn main() {
    eprintln!("ppl_ling33: built without the `ling33` feature");
    std::process::exit(2);
}
