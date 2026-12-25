//! `bloomery-serve --model glmloop`: the llama-server-compatible HTTP API on the `glm_loop` engine
//! (GLM-5.4), its trunk on one card, the routed experts the plan puts there beside it and the rest on
//! the host and, where the room is short, the NVMe tier (`bloomery_gpu_glmloop::Body::open_placed`).
//!
//! What this file holds is what the architecture forces:
//! - one sequence: a second walk's rows lie in a ring that holds the end of one sequence, so
//!   `--parallel` above 1 is refused by name;
//! - a request keeps the prefix it shares with the slot where the ring still holds the window, else
//!   back to the nearest checkpoint a prompt call took (`app::arch::glmloop`);
//! - `BLOOMERY_PREFILL_GROUP` is refused by name: a prompt runs one unit of rows a walk;
//! - no draft: the file's next-token layer is not run.
//!
//! The chat surface is the file's own template: its calls are GLM's key/value markup
//! (`serve::glmxml::KvSpelling::Glm`, which the server picks from the template), and its description
//! names the think span.
//!
//! The seat itself is the common owner's ([`super::hybrid`]), its records the common hybrid seat's
//! (`record::BLOOMERY_SERVE_HYBRID`).

use bloomery_gpu_gates::{GateError, bind, llama_launch, record, side_seat};
use gguf::Split;
use model::arch::Arch;
use model::arch::glm_loop::hparams::Hparams;
use model::arch::glm_loop::place::PlanInputs;
use model::placement::PlacementError;
use serve::ServeError;

use super::hybrid::Family;

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-glmloop";

const USAGE: &str = "usage: bloomery-serve --model glmloop [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] \
                     [--output-lang-gloss on|off] [--cache-ttl SECONDS] [--checkpoint-budget SIZE] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget, the expert residency (unset, the common serving
/// word), the host set's load settings, the engine
/// thread's pin, the host legs' lane rule, the start screen, the schema jump and the step statistics
/// (`BLOOMERY_STEP_STATS`: the common hybrid seat's `stat step` a pass).
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::RESIDENCY,
    bloomery_levers::HOST_POPULATE,
    bloomery_levers::HOST_LOCK,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::R8,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_LANES,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
    bloomery_levers::STEP_STATS,
];

/// Architecture-specific facts; the common owner plans and serves the slot.
pub struct GlmLoop;

impl Family for GlmLoop {
    type Body = bloomery_gpu_glmloop::Body;
    type H = Hparams;

    const NAME: &'static str = self::NAME;
    const USAGE: &'static str = self::USAGE;
    const ACTS_ON: &'static [&'static str] = self::ACTS_ON;
    const ALIAS: &'static str = "glm-5.4";
    const FAMILY: &'static str = "glmloop";
    const SERVES: &'static str = "glm_loop";
    /// Seven eighths. A policy: a position costs the card what 1/126 of an expert does, and the
    /// experts on the card are what the residency moves.
    const CTX_KEEPS: Option<(u64, u64)> = Some((7, 8));

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::GlmLoop)
    }

    fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::read(split)
    }

    fn register(args: &[String]) {
        record::at_main_with_flags(NAME, record::BLOOMERY_SERVE_HYBRID, |flag| {
            llama_launch::serve_option(args, flag)
        });
    }

    fn listening() -> record::Record {
        record::Record::new(&record::LISTENING_HYBRID)
    }

    fn load_record() -> record::Record {
        record::Record::new(&record::LOAD_HYBRID)
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener or
/// the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    super::hybrid::run::<GlmLoop>(args, side)
}

/// The seat's levers (unless `read_levers` is false) and flags, checked before the model is fetched
/// ([`super::hybrid::check`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<bind::CheckedSeat<impl bind::HoldsCache>, GateError> {
    super::hybrid::check::<GlmLoop>(args, read_levers)
}
