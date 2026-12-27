//! `bloomery-serve --model glmloop`: the llama-server-compatible HTTP API on the `glm_loop` engine
//! (GLM-5.4), its trunk on one card, the routed experts the plan puts there beside it and the rest on
//! the host and, where the room is short, the NVMe tier (`bloomery_gpu_glmloop::Body::open_placed`).
//!
//! What this file holds is what the architecture forces:
//! - one sequence: a second walk's rows lie in a ring that holds the end of one sequence, so
//!   `--parallel` above 1 is refused by name;
//! - a request keeps the prefix it shares with the slot where the ring still holds the window, else, or
//!   where it shares it with a session in the prompt cache, back to the nearest checkpoint a prompt call took:
//!   at its ends, inside it and where the server says a user's message opens (`app::arch::glmloop`). What a
//!   saved session holds is listed by its owner (`bloomery_gpu_glmloop::seq`);
//! - a prompt walk reads a looped layer's experts at both of its visits, each a pick of its own;
//! - no draft: the file's next-token layer is not run.
//!
//! The chat surface is the file's own template: its calls are GLM's key/value markup
//! (`serve::glmxml::KvSpelling::Glm`, which the server picks from the template), and its description
//! names the think span.
//!
//! The seat itself is the common owner's ([`super::hybrid`]), its prompt walk's and its rooms' hooks the
//! ones of every body on them ([`super::prompted`]), its records the common hybrid seat's
//! (`record::BLOOMERY_SERVE_HYBRID`).

use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Duration;

use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::{GpuModel, KvGiveback};
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::{GateError, bind, llama_launch, record, side_seat};
use bloomery_gpu_glmloop::seq::SeqBytes;
use bloomery_gpu_glmloop::{Body, WALK_UNITS, plan_short};
use bloomery_levers::Levers;
use gguf::Split;
use model::arch::Arch;
use model::arch::glm_loop::hparams::Hparams;
use model::arch::glm_loop::place::{self, PlanInputs};
use model::arch::kv_quant::KvPair;
use model::placement::{PlacementError, Plan};
use serve::{Saved, ServeError, StateError};

use super::hybrid::Family;
use super::prompted;
use super::tiered::{self, PromptKeep};

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-glmloop";

const USAGE: &str = "usage: bloomery-serve --model glmloop [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--cache-ram MiB] [--slot-save-path DIR] \
                     [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] \
                     [--output-lang-gloss on|off] [--cache-type-k TYPE] [--kv-floor POSITIONS|off] \
                     [--kv-giveback off|reset] [--cache-ttl SECONDS] [--checkpoint-budget SIZE] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget and margin, the cache's floor, the expert
/// residency (unset, the common serving word), the host set's load settings, the engine thread's pin, the
/// host legs' lane rule, the start screen, the schema jump and the step statistics
/// (`BLOOMERY_STEP_STATS`: the common hybrid seat's `stat step` a pass), the units a prompt walk runs,
/// the expert stream's word (the common rule), the bulk prompt, the resident bonus on the router's picks and
/// the pick of the card's experts behind a prompt (unset, off).
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::CARD_MARGIN,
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
    bloomery_levers::KV_FLOOR,
    bloomery_levers::PREFILL_GROUP,
    bloomery_levers::XSTREAM,
    bloomery_levers::BULK_PROMPT,
    bloomery_levers::ROUTE_RESIDENT_BONUS,
    bloomery_levers::RESEAT,
];

/// Architecture-specific facts; the common owner plans and serves the slot.
pub struct GlmLoop;

impl Family for GlmLoop {
    type Body = Body;
    type H = Hparams;

    const NAME: &'static str = self::NAME;
    const USAGE: &'static str = self::USAGE;
    const ACTS_ON: &'static [&'static str] = self::ACTS_ON;
    const ALIAS: &'static str = "glm-5.4";
    const FAMILY: &'static str = "glmloop";
    const SERVES: &'static str = "glm_loop";
    /// The body takes a point where a user's message opens ([`Body::turns_of`]).
    const TURNS: bool = true;
    /// The stores and the points of `bloomery_gpu_glmloop::seq`, in the common point state's byte form.
    const CACHE_FORMAT: Option<&'static str> = Some("glmloop-seq-1");
    const KV_QUANT: bool = true;
    const KV_UNSET: KvPair = place::LATENT_KV;
    /// Seven eighths. A policy: a position costs the card what 1/126 of an expert does, and the experts on
    /// the card are what the residency moves and what a long prompt borrows, which takes about 1,050.
    const CTX_KEEPS: Option<(u64, u64)> = Some((7, 8));
    /// A long chat takes the experts a long prompt borrows, so the next chat starts with them again.
    const GIVES_BACK: bool = true;

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::GlmLoop)
    }

    fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::read(split)
    }

    fn group(levers: &Levers) -> usize {
        prompted::group(levers, WALK_UNITS)
    }

    fn narrower<'a>(
        levers: &Levers,
        now: PromptKeep,
        inputs: &'a PlanInputs,
        plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    ) -> Result<Option<(PromptKeep, String)>, GateError> {
        prompted::narrower(levers, now, plan, |plan| plan_short(plan, inputs))
    }

    /// The prompt group's units and the sequence's checkpoints priced into the plan
    /// ([`app::arch::glmloop::configure`]), before the context probes.
    fn configure(inputs: &mut PlanInputs, group: usize) -> Result<(), GateError> {
        Ok(app::arch::glmloop::configure(inputs, group)?)
    }

    /// The form of the cached latents (`--cache-type-k`): the file's bytes do not show it, and a state in one
    /// form is no state of a server in another.
    fn identity_word(inputs: &PlanInputs) -> Option<&'static str> {
        Some(inputs.kv.latent_kv().name())
    }

    fn turns(m: &mut GpuModel<Body>, starts: &[usize], n: usize) -> Result<(), GateError> {
        let at = |p: usize| u32::try_from(p).map_err(|_| "a message start past u32");
        let starts = starts
            .iter()
            .map(|&p| at(p))
            .collect::<Result<Vec<_>, _>>()?;
        let call = (m.pos(), at(n)?);
        m.body_parts(NAME)?.2.turns_of(&starts, call);
        Ok(())
    }

    /// Over the state's host bytes with the points a save of that many positions carries
    /// ([`SeqBytes::at`]).
    fn cache_budget(
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs,
    ) -> Result<u64, GateError> {
        let state = SeqBytes::of(inputs)?;
        let beside = (pool, (inputs.checkpoints, inputs.prompt_host));
        tiered::cache_budget_beside(ram, plan, beside, slot_ctx, |n| state.at(n))
    }

    fn snapshot_size(m: &mut GpuModel<Body>) -> Result<Option<u64>, GateError> {
        prompted::snapshot_size(m)
    }

    fn snapshot(m: &mut GpuModel<Body>) -> Result<Arc<dyn Saved>, GateError> {
        prompted::snapshot(m)
    }

    fn resume(m: &mut GpuModel<Body>, state: &dyn Saved) -> Result<(), GateError> {
        prompted::resume_prefix(m, state, state.n_tokens()).map(drop)
    }

    fn resume_prefix(
        m: &mut GpuModel<Body>,
        state: &dyn Saved,
        n: usize,
    ) -> Result<usize, GateError> {
        prompted::resume_prefix(m, state, n)
    }

    fn read_saved(
        m: &mut GpuModel<Body>,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        prompted::read_saved(m, state, n_tokens)
    }

    fn save_state(m: &mut GpuModel<Body>, out: &mut dyn Write) -> Result<u64, StateError> {
        prompted::save_state(m, out)
    }

    fn restore_state(m: &mut GpuModel<Body>, input: &mut dyn Read) -> Result<usize, StateError> {
        prompted::restore_state(m, input)
    }

    fn ring(levers: &Levers, place: Place) -> bool {
        prompted::ring(levers, place)
    }

    fn with_ring(inputs: PlanInputs) -> Result<PlanInputs, GateError> {
        Ok(inputs.with_stream()?)
    }

    fn xstream(
        m: &mut GpuModel<Body>,
        set: Option<&str>,
        place: Place,
        residency: Residency,
    ) -> Result<Option<String>, GateError> {
        prompted::stream(m, NAME, set, (place, residency))
    }

    fn prompt_note(m: &mut GpuModel<Body>) -> Result<Option<String>, GateError> {
        prompted::prompt_note(m, NAME)
    }

    fn prompt_stat(m: &mut GpuModel<Body>) -> Result<Option<record::Record>, GateError> {
        prompted::prompt_stat(m, NAME)
    }

    fn set_kv_giveback(m: &mut GpuModel<Body>, mode: KvGiveback) -> Result<(), GateError> {
        prompted::set_kv_giveback(m, NAME, mode)
    }

    fn gave_back_bytes(m: &GpuModel<Body>) -> Option<u64> {
        prompted::gave_back_bytes(m, NAME)
    }

    fn note_giveback(m: &mut GpuModel<Body>, wall: Duration) -> Result<(), GateError> {
        prompted::note_giveback(m, NAME, wall)
    }

    fn rooms(b: &Body) -> Option<(usize, usize, usize)> {
        let (card, host) = b.room_mapped();
        Some((card, host, b.store_bytes()))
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
