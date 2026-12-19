//! `bloomery-serve --model glimmer` — the llama-server-compatible HTTP API on Muse Glimmer 1.5's
//! body (`crates/gpu-glimmer`): a `muse-glimmer` GGUF file (Meta's Q4_K) or the NVFP4 checkpoint
//! folder, its whole trunk on one card, serving one sequence. The load is `GlimmerBody::open_placed`;
//! the prompt is the body's pass (units of up to [`PASS_ROWS`] rows over the by-name gemvs) and the
//! decode the captured step.
//!
//!     bloomery-serve --model glimmer [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH]
//!                    [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache]
//!                    [--api-key KEY] [--api-key-file FNAME]
//!
//! The server takes `-m`/`--hf` out before this seat parses (the one-binary server's module doc);
//! `--ctx-size` and `-c` are `--ctx` under llama-server's spellings. A path that is a directory is
//! the checkpoint folder, read as stored (`serve_seats::folder::open`: its located header takes the
//! first shard's place in every rule and plan, its tokenizer is the vocabulary and its chat template
//! the template), and a file is the GGUF; each is held to the `muse-glimmer` architecture by name.
//! `general.name` is the alias (`--alias` replaces it; `muse-glimmer` for a file that names none).
//! Sampling is the server's own: the sampler crate's chain over the request's parameters, and a
//! request at `temperature <= 0` the engine's argmax.
//!
//! Four facts of the body set this seat's shape, and nothing else does:
//!
//! - The body holds one sequence: `--parallel` above 1 is refused by name before any plan.
//! - The prompt is the body's pass ([`bloomery_gpu_glimmer::pass`]), under `BLOOMERY_PREFILL` as
//!   `generate` reads it: unset or `batch`, the pass's bytes of [`PASS_ROWS`] rows are the plan's
//!   prompt reserve ([`bloomery_gpu_glimmer::prefill_inputs`]), so the context is chosen on a plan
//!   that holds them; `steps`, one decode step an id and no reserve. The `prompt_pass` record or the
//!   line `prompt steps: BLOOMERY_PREFILL=steps` says which.
//! - A prompt call ends on its last id: the pass (the steps feed alike) leaves the stores and the
//!   head's row where that id's step would, so [`Seat::prefill_row`] and [`Seat::prefill_next`] are
//!   one closing call and the row is read after it ([`bloomery_gpu_gates::bind::prefill_closing`]).
//! - The window layers' rings keep a prefix only within their reach: a cut keeps the keys below it
//!   where every layer still holds them ([`bloomery_gpu_glimmer::GlimmerBody::cut_keeps`],
//!   `runtime::stores::cut_depth_keeps`). A request keeps the prefix it shares with the slot down to
//!   that reach below the greatest written end; a deeper one keeps nothing, the slot is reset and
//!   the prompt fed again ([`NO_STEP_BACK`]), and a rollback the rings cannot serve is refused by
//!   name. The seat runs no prompt cache: a snapshot and a resume are refused by name.
//!
//! `--place W` is the shared placement word (`generate::Place`); unset, the common rule every
//! serving seat takes decides (`Place::choose_untiered`: the body serves no tier card). `--ctx` is
//! the one slot's context (`--ctx 0` is refused), chosen as every serving seat's is
//! (`generate::choose_ctx`): a set value past the file's trained context stops by name; unset, the
//! least of that context and `generate::CTX_BAR`, and under it the largest the plan holds with the
//! pass's reserve.
//!
//! The records on stderr are the common hybrid seat's (`record::BLOOMERY_SERVE_HYBRID`): `place
//! unset`, one `ctx` line, the `plan` record, the `prompt_pass` record or the `prompt steps` line,
//! the `need` record, the `parallel` line, then the `load` record (the routed experts it names are
//! 0: the model has none) and the `listening` record. `--plan` ends the process after the `parallel`
//! line, nothing loaded. The levers this seat acts on ([`ACTS_ON`]) are parsed once at the seat's
//! start. The seat sits behind the `deepseek41` feature, as every seat the server surface binds
//! through does, and behind `glimmer` for its body. The run is the tiered seats' ([`super::tiered`]);
//! the open is this module's.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::GpuError;
use bloomery_gpu::folder::Model;
use bloomery_gpu::model::{ChainBody, StepMode};
use bloomery_gpu_gates::bind::{Seat, note_line, prefill_closing};
use bloomery_gpu_gates::generate::{DraftSeat, Place, TierRule};
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::{GateError, llama_launch};
use bloomery_gpu_glimmer::pass::Pass;
use bloomery_gpu_glimmer::{
    GlimmerBody, GlimmerModel, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prefill_mode,
    prompt, unit_rows,
};
use bloomery_levers::{Levers, ResidencyPick};
use gguf::Split;
use model::arch::Arch;
use model::arch::glimmer::hparams::Hparams;
use model::arch::glimmer::place;
use model::arch::place_hybrid::PlanInputs;
use model::placement::workstation::TierBatchBytes;
use model::placement::{Machine, PlacementError, Plan};
use serve::reasoning::ThinkTags;
use serve::{CacheNote, Saved, ServeError};

use super::tiered::{self, BuildMachine, Open, PassAttempt, PassPlan, Read, Tiered, Walk};

// The engine thread's pin, the seats' one owner, by path: this seat's open runs on the `engine`
// thread `SeatEngine::spawn` starts, and pins it first ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-glimmer";

const USAGE: &str = "usage: bloomery-serve --model glimmer [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget; how a prompt is fed (`BLOOMERY_PREFILL`);
/// the placed load's page-cache drops (`BLOOMERY_CARD_DONTNEED`); the engine thread's pin
/// ([`pin::engine`]); the host legs' lane rule, which the common run sets; the start screen and the
/// schema jump. The host set's load (populate, lock, `BLOOMERY_R8`) is not among them: the model has
/// no host expert set.
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::PREFILL,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_LANES,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
];

/// The family's input to the common unset rule (`Place::choose`): the body hangs no expert tier
/// card, so an unset `--place` runs `a` and a placement that names one is refused by name.
pub const TIER_RULE: TierRule = TierRule::UNTIERED;

/// Why the seat takes no sequence state: it runs no prompt cache.
const NO_CACHE: &str = "the glimmer seat runs no prompt cache";

/// Why a prefix deeper than the window rings' reach is not kept.
const NO_STEP_BACK: &str =
    "the window rings take back at most their reach below the written end; reset and refeed";

/// Why the load steps its prompt: the lever's word.
const STEPS_WHY: &str = "BLOOMERY_PREFILL=steps";

/// The seat's flags beside the common ones ([`bloomery_gpu_gates::bind::SeatFlags`]): none.
#[derive(Default)]
pub struct Flags;

/// `BLOOMERY_PREFILL` as this seat reads it ([`prefill_mode`]): read again from the process's
/// levers where a hook of [`Tiered`] is handed none, the words `batch` and `steps`.
fn feed_of() -> Result<PrefillMode, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    Ok(prefill_mode(&levers)?)
}

/// The seat: the body and the positions its stores were sized for.
struct Glimmer {
    m: GlimmerModel,
    ctx: usize,
}

impl Glimmer {
    /// The model at `a.path` (or the folder the common run opened) on the placement's card, planned
    /// as the run planned it, the pass made under `batch`, the step captured, the `load` record on
    /// stderr, on the calling thread, pinned to the dispatcher's cpu slot when asked.
    ///
    /// The plan is the run's: the header's inputs read and priced again ([`Tiered::read`],
    /// [`Tiered::configure`]), planned at `a.ctx` on `a.machine` with the run's levers and slots,
    /// the same calls the run's probe made.
    fn open(mut a: Open<Flags>) -> Result<Glimmer, GateError> {
        record::require(record::groups::hybrid::GROUP, "glimmer seat");
        let pinned = pin::engine(a.pin_main);
        let t = Instant::now();
        let (mut inputs, file): (PlanInputs<Hparams>, Model) = match a.folder.take() {
            Some(f) => {
                let inputs =
                    Glimmer::read(&f.header).map_err(|e| format!("{}: {e}", a.path.display()))?;
                (inputs, super::folder::model(f.header, f.source)?)
            }
            None => {
                let split =
                    Split::open(&a.path).map_err(|e| format!("open {}: {e}", a.path.display()))?;
                let inputs =
                    Glimmer::read(&split).map_err(|e| format!("{}: {e}", a.path.display()))?;
                (inputs, split.into())
            }
        };
        Glimmer::configure(&mut inputs, a.group)?;
        inputs.set_room_pages(a.room_pages);
        let ctx = u64::try_from(a.ctx)
            .map_err(|_| format!("a context of {} positions passes u64", a.ctx))?;
        let plan = inputs
            .plan_with_slots(&a.machine, ctx, &a.plan, a.slots)
            .map_err(|e| GpuError::plan("glimmer seat", e))?;
        if plan.ctx_max != ctx {
            return Err(format!(
                "the plan serves {} positions; the slot asked for {ctx}",
                plan.ctx_max
            )
            .into());
        }
        let opened = t.elapsed();
        let mut m = GlimmerBody::open_placed(file, &plan, &inputs, 0, a.host)?;
        // The pass before the capture: its buffers are the body's, and a capture records the body
        // as it then stands.
        let passed = feed_of()? == PrefillMode::Batch;
        if passed {
            attach_pass(&mut m, &inputs)?;
        }
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        let pass_rows = if passed {
            m.body(NAME)?.pass().map(Pass::rows)
        } else {
            None
        };
        if let Some((card, rate)) = &a.lane {
            record::lane(card, rate).eprint();
        }
        let total = t.elapsed();
        let r = Record::new(&record::LOAD_HYBRID)
            .w("arch", <GlimmerBody as ChainBody>::arch().name())
            .u("resident_bytes", m.resident_bytes())
            .u("ctx", a.ctx)
            .u("slots", a.slots.get())
            .u("layers", m.layers().len())
            .u("host_experts", 0)
            .u("card_experts", 0)
            .u("graph_nodes", nodes)
            .u("group", a.group)
            .w("pin_main", if a.pin_main { "on" } else { "off" })
            .w("pinned", pinned);
        let r = match pass_rows {
            Some(rows) => r.u("pass_rows", rows),
            None => r,
        };
        r.f("load_s", total.as_secs_f64()).eprint();
        record::eprint_load_phases(&m, total, opened);
        Ok(Glimmer { m, ctx: a.ctx })
    }
}

impl Seat for Glimmer {
    fn pos(&self) -> usize {
        self.m.pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    /// The body's prompt ([`bloomery_gpu_glimmer::prompt`]: the pass on a load that made one, one
    /// step an id on one that did not), the argmax after the last.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        Ok(prompt(&mut self.m, ids)?)
    }

    /// A prompt's last call with its last id the call's last row ([`prefill_closing`]): the pass
    /// or the steps leave the stores and the head's row where that id's step would, so the call
    /// closes and the row is read after it.
    fn prefill_row(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        prefill_closing(self, ids, row, true)
    }

    /// [`Seat::prefill_row`]: the body folds a prompt's last id into its call.
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        prefill_closing(self, ids, row, true)
    }

    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        Ok(self.m.step(&[last])?)
    }

    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        Ok(self.m.logits_into(row)?)
    }

    /// The model's reset ([`bloomery_gpu::GpuModel::reset`]): every ring and plane back to empty,
    /// the position and the written end to 0.
    fn reset(&mut self) -> Result<(), GateError> {
        Ok(self.m.reset()?)
    }

    /// Asked only for a position [`Seat::keep`] granted: the body's take-back
    /// ([`bloomery_gpu::GpuModel::rollback`]), refused by name where a ring lost keys.
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        Ok(self.m.rollback(pos)?)
    }

    /// The body's rule ([`GlimmerBody::cut_keeps`]): `n` where every layer still holds the keys the
    /// prompt at `n` reads, else nothing, with the sentence that kept less.
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        let pos = self.m.pos();
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        if self.m.body(NAME).is_ok_and(|b| b.cut_keeps(pos, n)) {
            (n as usize, None)
        } else {
            (0, Some(NO_STEP_BACK.to_owned()))
        }
    }

    /// Nowhere: no prompt call is cut for a prefix a later request keeps.
    fn splits(&self, _first: usize, _end: usize, _marks: &[usize]) -> Vec<usize> {
        Vec::new()
    }

    /// Never asked: the seat's prompt cache budget is 0.
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
        Err(format!("a snapshot: {NO_CACHE}").into())
    }

    fn resume(&mut self, _state: &dyn Saved) -> Result<(), GateError> {
        Err(format!("a resume: {NO_CACHE}").into())
    }

    fn note(note: &CacheNote) {
        note_line(NAME, note);
    }
}

impl Tiered for Glimmer {
    type H = Hparams;
    type Flags = Flags;

    const NAME: &'static str = NAME;
    const USAGE: &'static str = USAGE;
    const ACTS_ON: &'static [&'static str] = ACTS_ON;
    const ALIAS: &'static str = "muse-glimmer";
    const FAMILY: &'static str = "glimmer";
    const SERVES: &'static str = "muse-glimmer";

    /// The body holds one sequence and no resident slots: `--parallel` above 1 is refused by name
    /// before any plan.
    const RESIDENT: bool = false;

    const TIER_RULE: TierRule = TIER_RULE;

    /// The body has no host tier: a folder's part reads change nothing of its plan, so its prompt
    /// pass is planned beside them and a folder's prompt runs the pass as a file's does.
    const PASS_BESIDE_PART_READS: bool = true;

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::MuseGlimmer)
    }

    /// The model at `path`: the checkpoint folder a directory is (`serve_seats::folder::open`, held
    /// to the `muse-glimmer` architecture), or the GGUF split.
    fn read_model(path: &Path) -> Result<Read, GateError> {
        if path.is_dir() {
            let f = super::folder::open(path, model::arch::glimmer::ARCH)?;
            return Ok(Read {
                split: f.header,
                tokenizer: Some(f.tokenizer),
                source: Some(f.source),
            });
        }
        tiered::read_file(path)
    }

    /// A placed load's machine: the body reads its token embedding from the table on its card (the
    /// card-side lookup, a part source holding every tensor whole on card 0), so the plan puts the
    /// table on the stage card ([`Place::machine_placed`]). The model has no expert tier, so a
    /// placement that names a tier card is refused by name there.
    fn machine(
        place: Place,
        _tier_batch: Option<TierBatchBytes>,
        draft: Option<DraftSeat>,
        layers: usize,
    ) -> Result<Machine, GateError> {
        if draft.is_some() {
            return Err(
                "the glimmer seat serves no draft: its plan was handed a seat for one".into(),
            );
        }
        Ok(place.machine_placed()?(layers))
    }

    /// The file as the body runs it ([`place::read_plan`]): every feature no program runs is
    /// refused, each named.
    fn read(split: &Split) -> Result<PlanInputs<Self::H>, PlacementError> {
        place::read_plan(split)
    }

    /// The prompt schedule's price, before any context probe: under `batch` the pass's bytes of
    /// [`PASS_ROWS`] rows are the plan's prompt reserve ([`prefill_inputs`]), so every plan the run
    /// makes holds them; under `steps` none. The prompt group is not this body's: its pass is one
    /// walk of a unit.
    fn configure(inputs: &mut PlanInputs<Self::H>, _group: usize) -> Result<(), GateError> {
        if feed_of()? == PrefillMode::Batch {
            *inputs = prefill_inputs(inputs.clone(), PrefillMode::Batch, PASS_ROWS)?;
        }
        Ok(())
    }

    /// The seat takes no flag beside the common ones.
    fn flags(_flag: &str, _value: &str, _out: &mut Flags) -> Result<bool, GateError> {
        Ok(false)
    }

    /// How the load runs a prompt ([`feed_of`]): under `batch` the run's own plan, whose inputs
    /// carry the pass's reserve, is the pass's plan ([`Walk::Pass`]) and the `prompt_pass` record
    /// names the rows its units hold at `ctx` positions ([`unit_rows`]: [`PASS_ROWS`], or the less
    /// a window layer's ring keeps); under `steps` the step's plan, and the run says why.
    fn pass_plan(
        _flags: &mut Flags,
        inputs: &PlanInputs<Self::H>,
        _ring: Option<&PlanInputs<Self::H>>,
        _place: Place,
        ctx: usize,
        build: &BuildMachine<'_>,
        attempt: &PassAttempt<'_, Self::H>,
    ) -> Result<Option<Walk<Self::H>>, GateError> {
        if feed_of()? == PrefillMode::Steps {
            return Ok(Some(Walk::Steps(STEPS_WHY.to_owned())));
        }
        let machine = build(None)?;
        attempt(inputs, &machine)?;
        // The pass has one width; it has no narrower inner run to name beside its rows.
        let rows = unit_rows(inputs, ctx);
        Ok(Some(Walk::Pass(Box::new(PassPlan {
            inputs: inputs.clone(),
            machine,
            rows: (rows, rows),
            wider: None,
        }))))
    }

    /// The file's description names no think span of its own, and its template (the folder's and Meta's GGUF's are the same
    /// text) spells `to=commentary` and `<|eom|>`, so the server reads it as Muse Spark's recipient protocol: a reply's `to=self`
    /// message is the reasoning and the others the content, whether or not the request carries tools. The server's default
    /// `<think>` tags then split nothing.
    fn think(_inputs: &PlanInputs<Self::H>) -> Result<Option<ThinkTags>, GateError> {
        Ok(None)
    }

    /// The model has no experts to keep on the host: no residency word is resolved and none is
    /// recorded.
    fn residency(
        _levers: &Levers,
        _flags: &Flags,
        _place: Place,
        _plan: &Plan<'_>,
    ) -> Result<Option<ResidencyPick>, GateError> {
        Ok(None)
    }

    fn register(args: &[String]) {
        record::at_main_with_flags(NAME, record::BLOOMERY_SERVE_HYBRID, |flag| {
            llama_launch::serve_option(args, flag)
        });
    }

    fn listening() -> Record {
        Record::new(&record::LISTENING_HYBRID)
    }

    fn open(a: Open<Self::Flags>) -> Result<Self, GateError> {
        Glimmer::open(a)
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    tiered::run::<Glimmer>(args, side)
}

/// The seat's levers (unless `read_levers` is false) and flags, checked before the model is fetched
/// ([`tiered::check`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<
    bloomery_gpu_gates::bind::CheckedSeat<impl bloomery_gpu_gates::bind::HoldsCache>,
    GateError,
> {
    tiered::check::<Glimmer>(args, read_levers)
}
