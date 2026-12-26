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
    const NAME: &str = "ppl_glmloop";
    bloomery_gpu_gates::exit_with(NAME, unit_ppl::run::<glmloop::GlmLoop>(NAME))
}

#[cfg(feature = "glmloop")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glmloop")]
#[path = "shared/hybrid_tool.rs"]
mod hybrid_tool;

#[cfg(feature = "glmloop")]
#[path = "shared/unit_ppl.rs"]
mod unit_ppl;

#[cfg(feature = "glmloop")]
#[path = "shared/tool_glmloop.rs"]
mod glmloop;

#[cfg(not(feature = "glmloop"))]
fn main() {
    eprintln!("ppl_glmloop: built without the `glmloop` feature");
    std::process::exit(2);
}
