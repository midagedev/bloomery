//! `bloomery-serve --model glmloop`: the llama-server-compatible HTTP API on the `glm_loop` engine
//! (GLM-5.4), its trunk on one card, the routed experts the plan puts there beside it and the rest on
//! the host and, where the room is short, the NVMe tier (`bloomery_gpu_glmloop::Body::open_placed`).
//!
//! What this file holds is what the architecture forces:
//! - one sequence: a second walk's rows lie in a ring that holds the end of one sequence, so
//!   `--parallel` above 1 is refused by name;
//! - a request keeps the prefix it shares with the slot where the ring still holds the window, else
//!   back to the nearest checkpoint a prompt call took (`app::arch::glmloop`);
//! - a prompt walk reads a looped layer's experts at both of its visits, each a pick of its own;
//! - no draft: the file's next-token layer is not run.
//!
//! The chat surface is the file's own template: its calls are GLM's key/value markup
//! (`serve::glmxml::KvSpelling::Glm`, which the server picks from the template), and its description
//! names the think span.
//!
//! The seat itself is the common owner's ([`super::hybrid`]), its records the common hybrid seat's
//! (`record::BLOOMERY_SERVE_HYBRID`).

use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::{ElasticBody as _, GpuModel, KvGiveback};
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::{GateError, bind, llama_launch, record, side_seat};
use bloomery_levers::Levers;
use gguf::Split;
use model::arch::Arch;
use model::arch::glm_loop::hparams::Hparams;
use model::arch::glm_loop::place::{self, PlanInputs};
use model::arch::kv_quant::KvPair;
use model::placement::{PlacementError, Plan};
use serve::ServeError;

use super::hybrid::Family;
use super::tiered::PromptKeep;
use super::xstream_rule::{Stage, plans_ring, xstream_rule};

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-glmloop";

const USAGE: &str = "usage: bloomery-serve --model glmloop [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] \
                     [--output-lang-gloss on|off] [--cache-type-k TYPE] [--kv-floor POSITIONS|off] \
                     [--kv-giveback off|reset] [--cache-ttl SECONDS] [--checkpoint-budget SIZE] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget and margin, the cache's floor and host backing,
/// the expert residency (unset, the common serving
/// word), the host set's load settings, the engine
/// thread's pin, the host legs' lane rule, the start screen, the schema jump and the step statistics
/// (`BLOOMERY_STEP_STATS`: the common hybrid seat's `stat step` a pass), the units a prompt walk runs and
/// the expert stream's word (the common rule).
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
    bloomery_levers::KV_HOST,
    bloomery_levers::PREFILL_GROUP,
    bloomery_levers::XSTREAM,
    bloomery_levers::BULK_PROMPT,
];

/// The units a walk runs in a load with no bulk prompt: one, whose host pass more would not speed, or the
/// lever's under the expert stream, which copies less a row the more rows share a copy.
fn without_bulk(levers: &Levers) -> usize {
    match levers.xstream() {
        Some("split") => levers.prefill_group(),
        _ => 1,
    }
}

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

    /// `BLOOMERY_PREFILL_GROUP`; unset, the bulk prompt's walk, or [`without_bulk`]'s where a lever keeps
    /// the bulk prompt off (its own, or a residency of `off`, whose slots it borrows).
    fn group(levers: &Levers) -> usize {
        let off = levers.bulk_prompt() == Some(false) || levers.residency() == Some("off");
        match levers.prefill_group_set() {
            Some(g) => g,
            None if off => without_bulk(levers),
            None => bloomery_gpu_glmloop::WALK_UNITS,
        }
    }

    /// Where the plan's card experts cannot lend a bulk prompt its segments, the units reserved for its
    /// walk are experts instead, but [`without_bulk`]'s; the load line says whether that load runs it. A set
    /// lever keeps its reserve.
    fn narrower<'a>(
        levers: &Levers,
        now: PromptKeep,
        inputs: &'a PlanInputs,
        plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    ) -> Result<Option<(PromptKeep, String)>, GateError> {
        let group = without_bulk(levers);
        let set = levers.prefill_group_set().is_some() || levers.bulk_prompt().is_some();
        if set || now.group <= group {
            return Ok(None);
        }
        let why = match plan() {
            Some((_, false)) => Some("no residency machine to borrow slots from".to_owned()),
            Some((plan, true)) => bloomery_gpu_glmloop::plan_short(&plan, inputs)?,
            None => Some("no plan holds them".to_owned()),
        };
        Ok(why.map(|why| {
            let why = format!(
                "bulk prompt: planned without its walk of {} units: {why}",
                now.group
            );
            (PromptKeep { group, ..now }, why)
        }))
    }

    /// The prompt group's units priced into the plan's prompt reserve, before the context probes.
    fn configure(inputs: &mut PlanInputs, group: usize) -> Result<(), GateError> {
        Ok(place::configure_group(inputs, group)?)
    }

    /// The ring is kept out of the expert budget where the lever asks for the stream: unset, its 1.5 GB hold
    /// experts, which a step reads.
    fn ring(levers: &Levers, place: Place) -> bool {
        let off = levers.residency() == Some("off");
        levers.xstream().is_some() && plans_ring(levers.xstream(), Stage::of(place), off)
    }

    fn with_ring(inputs: PlanInputs) -> Result<PlanInputs, GateError> {
        Ok(inputs.with_stream()?)
    }

    fn xstream(
        m: &mut GpuModel<bloomery_gpu_glmloop::Body>,
        set: Option<&str>,
        place: Place,
        residency: Residency,
    ) -> Result<Option<String>, GateError> {
        let (gpu, w, body) = m.body_parts(NAME)?;
        let levers = Levers::from_env().map_err(|e| e.to_string())?;
        // First, so that the ring pass's buffers are made once, at the larger of the two rings.
        let bulk = body.arm_bulk(gpu, w, levers.bulk_prompt())?;
        let line = match set {
            Some(_) => xstream_rule(gpu, body, set, Stage::of(place), residency)?,
            None => format!(
                "xstream={} (unset: its ring's room holds experts)",
                body.xstream_word()
            ),
        };
        let least = body.bulk_least().map(|n| format!(" least={n}"));
        Ok(Some(format!("{line} {bulk}{}", least.unwrap_or_default())))
    }

    fn prompt_note(
        m: &mut GpuModel<bloomery_gpu_glmloop::Body>,
    ) -> Result<Option<String>, GateError> {
        let went = m.body_parts(NAME)?.2.bulk_went();
        Ok(went.map(|why| {
            format!("bulk prompt: long prompts share the experts with the host from here: {why}")
        }))
    }

    /// The call's bulk walks (`stat bulk`).
    fn prompt_stat(
        m: &mut GpuModel<bloomery_gpu_glmloop::Body>,
    ) -> Result<Option<record::Record>, GateError> {
        let took = m.body_parts(NAME)?.2.take_bulk();
        Ok(took.map(|t| {
            let us = |d: std::time::Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
            record::Record::new(&record::STAT_BULK)
                .u("ids", t.ids as u64)
                .u("experts", t.lane.experts)
                .u("bytes", t.lane.bytes)
                .u("fill_us", t.lane.fill_us)
                .u("asleep_us", t.lane.asleep_us)
                .u("open_us", us(t.open))
                .u("walk_us", us(t.walk))
                .u("back_us", us(t.back))
        }))
    }

    fn set_kv_giveback(
        m: &mut GpuModel<bloomery_gpu_glmloop::Body>,
        mode: KvGiveback,
    ) -> Result<(), GateError> {
        m.body_parts(NAME)?
            .2
            .set_kv_giveback(mode)
            .map_err(|e| format!("--kv-giveback reset: {e}").into())
    }

    fn gave_back_bytes(m: &GpuModel<bloomery_gpu_glmloop::Body>) -> Option<u64> {
        Some(m.body(NAME).ok()?.kv_giveback_stats().fill_bytes)
    }

    fn note_giveback(
        m: &mut GpuModel<bloomery_gpu_glmloop::Body>,
        wall: std::time::Duration,
    ) -> Result<(), GateError> {
        let (_, _, body) = m.body_parts(NAME)?;
        let moves = body.take_moves();
        super::elastic::note_giveback(
            wall,
            &moves,
            &body.kv_giveback_stats(),
            &body.kv_giveback_phases(),
        );
        Ok(())
    }

    fn rooms(b: &bloomery_gpu_glmloop::Body) -> Option<(usize, usize, usize)> {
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
