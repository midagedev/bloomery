//! `bloomery-serve --model ergo` — the llama-server-compatible HTTP API on Amazon Ergo's body
//! (`crates/gpu-ergo`): an `ergo` GGUF file, its trunk on one card, each routed layer's experts
//! split by the plan between the card and the host tier and the host's overflow on the NVMe expert
//! tier, serving one sequence. The load is `generate_ergo`'s: `ErgoBody::open_placed`, the plan's
//! expert residency for the model's life; the prompt is the body's batched pass and the decode the
//! captured step.
//!
//!     bloomery-serve --model ergo [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH]
//!                    [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache]
//!                    [--api-key KEY] [--api-key-file FNAME]
//!
//! The server takes `-m`/`--hf` out before this seat parses (the one-binary server's module doc);
//! `--ctx-size` and `-c` are `--ctx` under llama-server's spellings. The model's first shard gives
//! the vocabulary and `tokenizer.chat_template` the chat template, which `--chat-template-file`
//! replaces; a file that carries none and names no file is refused by name, for the seat serves
//! no template of its own. `general.name` is the alias (`--alias` replaces it; `ergo` for a file
//! that names none). Sampling is the server's own (`bind_server`'s factory): the sampler crate's
//! chain over the request's parameters, and a request at `temperature <= 0` the engine's argmax.
//!
//! Four facts of the body set this seat's shape, and nothing else does:
//!
//! - The body holds one sequence: `--parallel` above 1 is refused by name before any plan.
//! - The prompt is the body's pass ([`bloomery_gpu_ergo::pass`]: units of up to [`PASS_ROWS`]
//!   rows, each through every layer at once over the host tier's batch port). Under
//!   `BLOOMERY_PREFILL` as `generate_ergo` reads it: unset or `batch`, the pass's bytes of
//!   [`PASS_ROWS`] rows are the plan's prompt reserve ([`Tiered::configure`],
//!   [`bloomery_gpu_ergo::prefill_inputs`]), so the context is chosen on a plan that holds them
//!   and the load makes the pass; `steps`, one decode step an id and no reserve. The
//!   `prompt_pass` record (under `batch`: the rows its units hold ([`bloomery_gpu_ergo::unit_rows`]:
//!   [`PASS_ROWS`], or the less a window layer's ring keeps; `mla_rows` the same, the pass having
//!   no narrower inner run) and its reserve) or the line `prompt steps: BLOOMERY_PREFILL=steps`
//!   says which, and the `listening` record's `prompt` word.
//! - A prompt call ends on its last id: the pass (the steps feed alike) leaves the stores and the
//!   head's row where that id's step would, so [`Seat::prefill_row`] and [`Seat::prefill_next`]
//!   are one closing call and the row is read after it
//!   ([`bloomery_gpu_gates::bind::prefill_closing`]). A completion's first id is the argmax after
//!   the last prompt id, as `generate_ergo`'s is.
//! - The window layers' rings keep a prefix only within their reach: a rollback moves the position
//!   and a later prompt writes its rows over the ones it took back, so a cut keeps the keys below
//!   it where every layer still holds them ([`bloomery_gpu_ergo::ErgoBody::cut_keeps`],
//!   `runtime::stores::cut_depth_keeps`). A request keeps the prefix it shares with the slot down
//!   to that reach below the greatest written end; a deeper one keeps nothing, the slot is reset
//!   and the prompt fed again ([`NO_STEP_BACK`]), and a rollback the rings cannot serve is refused
//!   by name ([`bloomery_gpu::model::Rollback::rollback`]). The seat runs no prompt cache: a
//!   snapshot and a resume are refused by name.
//!
//! `--place W` is the shared placement word (`generate::Place`): `a` (the largest visible card),
//! `gate`, or one card of the census by name or ordinal. Unset, the common rule every serving seat
//! takes decides (`Place::choose_untiered`: the body serves no tier card), on one census reading.
//! A placement with a tier card is refused before any plan by name. The plan is the file's
//! ([`Tiered::read`]: every feature no program runs is refused, each named, but the template's
//! tool-call parser, which the server owns now: `serve::ergocall` reads the template's `<ctrl3>` JSON calls)
//! over the host's room (`BLOOMERY_HOST_ROOM` replaces the reading); the routed experts the room
//! cannot hold go to the NVMe expert tier.
//!
//! `--ctx` is the one slot's context (`--ctx 0` is refused), chosen as every serving seat's is
//! (`generate::choose_ctx`): a set value past the file's trained context stops by name; unset, the
//! least of that context and `generate::CTX_BAR`, and under it the largest the plan holds with the
//! pass's reserve.
//!
//! The records on stderr, in order: `place unset` (word and why), the `embedding_seat` record when
//! one is named, one `ctx` line, the `plan` record, the `prompt_pass` record or the `prompt steps`
//! line, the `need` record, the `parallel` line (`rule=slots slots=1 slot_ctx=C total=C
//! from=<word> pass=one`); then the `load` record (`record::LOAD_HYBRID`: the architecture,
//! resident bytes, the slot's context, slots, layers, the routed experts the plan keeps on the host
//! and on the card, the step graph's nodes, `BLOOMERY_PIN_MAIN`'s ask (`pin_main`) and whether the
//! engine thread's pin took (`pinned`), the pass's rows under `batch`, and the load's wall), the
//! load's phases, the `nvtier` record on a plan that paged routed experts, and once the port is
//! bound the `listening` record (`record::LISTENING_HYBRID`). `--plan` ends the process after the
//! `parallel` line, nothing loaded. The records are the common hybrid seat's
//! (`record::BLOOMERY_SERVE_HYBRID`): the `load` record's `group` is the prompt group's row
//! default, which this body does not read (its pass is one walk of a unit).
//!
//! The levers this seat acts on ([`ACTS_ON`]) are parsed once at the seat's start. The seat sits
//! behind the `deepseek41` feature, as every seat the
//! server surface binds through does, and behind `ergo` for its body. The run is the tiered seats'
//! ([`super::tiered`]); the open is this module's.

use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::GpuError;
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::model::{ChainBody, StepMode};
use bloomery_gpu_ergo::pass::Pass;
use bloomery_gpu_ergo::{
    ErgoBody, ErgoModel, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prefill_mode, prompt,
    unit_rows,
};
use bloomery_gpu_gates::bind::{Seat, note_line, prefill_closing};
use bloomery_gpu_gates::generate::{Place, TierRule};
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::{GateError, llama_launch};
use bloomery_levers::{Levers, ResidencyPick};
use gguf::Split;
use model::arch::Arch;
use model::arch::ergo::place;
use model::arch::flint::place::MoeWidths;
use model::arch::kv_quant::{KvPair, KvSideFmt};
use model::arch::place_hybrid::PlanInputs;
use model::placement::{PlacementError, Plan};
use serve::reasoning::ThinkTags;
use serve::{CacheNote, Saved, ServeError};

use super::tiered::{self, BuildMachine, Open, PassAttempt, PassPlan, Tiered, Walk, think_tags_of};

// The engine thread's pin, the seats' one owner, by path: this seat's open runs on the `engine`
// thread `SeatEngine::spawn` starts, and pins it first ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-ergo";

const USAGE: &str = "usage: bloomery-serve --model ergo [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--parallel N|auto] [--slot-ctx S] [--alias NAME] \
                     [--chat-template-file PATH] [--cache-type-k|-ctk f16|q8_0|hq4_1|hq4|hq3] \
                     [--cache-type-v|-ctv f16|q8_0|hq4_1|hq4|hq3] [--place W] [--plan] [--queue-depth Q] \
                     [--slot-save-path DIR] [--no-keep-cache] [--output-lang LANG] [--output-lang-bias BIAS] \
                     [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget; how a prompt is fed (`BLOOMERY_PREFILL`,
/// as `generate_ergo` reads it); the host set's load, which the open reads (`Levers::host`:
/// populate, lock, the placed load's page-cache drops, and `BLOOMERY_R8`, whose sidecar beside an
/// Ergo file is the load's named refusal); the engine thread's pin ([`pin::engine`]); the host
/// legs' lane rule, which the common run sets for the host tier; the start screen and the schema
/// jump. The residency word is not among them: the body keeps the experts where the plan put them
/// for its life, and serves no draft.
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::PREFILL,
    bloomery_levers::HOST_POPULATE,
    bloomery_levers::HOST_LOCK,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::R8,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_LANES,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
];

/// The family's input to the common unset rule (`Place::choose`): the body hangs no expert tier
/// card, so an unset `--place` runs `a` and a placement that names one is refused by name.
pub const TIER_RULE: TierRule = TierRule::UNTIERED;

/// Why the seat takes no sequence state: it runs no prompt cache.
const NO_CACHE: &str = "the ergo seat runs no prompt cache";

/// Why a prefix deeper than the window rings' reach is not kept.
const NO_STEP_BACK: &str =
    "the window rings take back at most their reach below the written end; reset and refeed";

/// Why the load steps its prompt: the lever's word.
const STEPS_WHY: &str = "BLOOMERY_PREFILL=steps";

/// The seat's flags beside the common ones ([`bloomery_gpu_gates::bind::SeatFlags`]): optional
/// full-attention K and V cache formats (`--cache-type-k` / `-ctk`, `--cache-type-v` / `-ctv`).
#[derive(Default)]
pub struct Flags {
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
}

impl Flags {
    fn kv_pair(&self) -> Result<KvPair, GateError> {
        KvPair::from_flags(self.cache_type_k.as_deref(), self.cache_type_v.as_deref())
            .map_err(GateError::from)
    }
}

/// `BLOOMERY_PREFILL` as this seat reads it ([`prefill_mode`]): read again from the process's
/// levers where a hook of [`Tiered`] is handed none (as the hybrid seats read the draft word), the
/// words `batch` and `steps`.
fn feed_of() -> Result<PrefillMode, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    Ok(prefill_mode(&levers)?)
}

/// The seat: the body and the positions its stores were sized for.
struct Ergo {
    m: ErgoModel,
    ctx: usize,
    /// The `tier census` records' span start ([`record::host_tier::CensusSpan`]): each prompt
    /// prints the steps since the last one's, then its own.
    census: record::host_tier::CensusSpan,
}

impl Ergo {
    /// The model at `a.path` on the placement's card, planned as the run planned it, the pass made
    /// under `batch`, the step captured, the `load` record on stderr, on the calling thread, pinned
    /// to the dispatcher's cpu slot when asked.
    ///
    /// The plan is the run's: the file's inputs read and priced again ([`Tiered::read`],
    /// [`Tiered::configure`]), the pages the run read set on them, planned at `a.ctx` on
    /// `a.machine` with the run's levers and slots, the same calls the run's probe made.
    fn open(a: Open<Flags>) -> Result<Ergo, GateError> {
        record::require(record::groups::hybrid::GROUP, "ergo seat");
        let pinned = pin::engine(a.pin_main);
        let t = Instant::now();
        let file = Split::open(&a.path).map_err(|e| format!("open {}: {e}", a.path.display()))?;
        let mut inputs = Ergo::read(&file).map_err(|e| format!("{}: {e}", a.path.display()))?;
        Ergo::configure_flags(&mut inputs, &a.flags, a.group)?;
        inputs.set_room_pages(a.room_pages);
        let full_kv = inputs.kv.full_kv();
        if !full_kv.is_f16() {
            eprintln!("kv cache: full_layers={full_kv}");
        }
        let ctx = u64::try_from(a.ctx)
            .map_err(|_| format!("a context of {} positions passes u64", a.ctx))?;
        let plan = inputs
            .plan_with_slots(&a.machine, ctx, &a.plan, a.slots)
            .map_err(|e| GpuError::plan("ergo seat", e))?;
        if plan.ctx_max != ctx {
            return Err(format!(
                "the plan serves {} positions; the slot asked for {ctx}",
                plan.ctx_max
            )
            .into());
        }
        let host_experts = plan.host.experts;
        let card_experts = plan
            .cards
            .first()
            .map(|c| c.experts)
            .ok_or("the plan has no card")?;
        let opened = t.elapsed();
        let mut m = ErgoBody::open_placed(file, &plan, &inputs, 0, a.host)?;
        // The pass before the capture: its buffers are the body's, and a capture records the body
        // as it then stands (`generate_ergo`'s first step captures after its prompt).
        let passed = feed_of()? == PrefillMode::Batch;
        if passed {
            attach_pass(&mut m, &inputs)?;
        }
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        if a.slots.get() > 1 {
            m.add_slots(a.slots.get())?;
        }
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
            .w("arch", <ErgoBody as ChainBody>::arch().name())
            .u("resident_bytes", m.resident_bytes())
            .u("ctx", a.ctx)
            .u("slots", a.slots.get())
            .u("layers", m.layers().len())
            .u("host_experts", host_experts)
            .u("card_experts", card_experts)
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
        let hybrid = m.body(NAME)?.host_tier();
        record::host_tier::eprint_nvtier(hybrid.and_then(|h| h.nvme_tier()));
        let mut census = record::host_tier::CensusSpan::default();
        census.mark("load", hybrid.and_then(record::census_of));
        Ok(Ergo {
            m,
            ctx: a.ctx,
            census,
        })
    }
}

impl Seat for Ergo {
    fn pos(&self) -> usize {
        self.m.pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    fn slots(&self) -> usize {
        self.m.slots()
    }

    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        Ok(self.m.select_slot(slot)?)
    }

    /// The body's prompt ([`bloomery_gpu_ergo::prompt`]: the pass on a load that made one, one
    /// step an id on one that did not), the argmax after the last; the `tier census` records of the
    /// steps since the last prompt and of this one, then the `nvtier` record.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        self.census.steps(self.m.body(NAME)?.host_tier());
        let next = prompt(&mut self.m, ids)?;
        self.census.prompt(self.m.body(NAME)?.host_tier());
        Ok(next)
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

    /// The body's rule ([`bloomery_gpu_ergo::ErgoBody::cut_keeps`]): `n` where every layer still
    /// holds the keys the prompt at `n` reads, else nothing, with the sentence that kept less.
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

impl Tiered for Ergo {
    type H = MoeWidths;
    type Flags = Flags;

    const NAME: &'static str = NAME;
    const USAGE: &'static str = USAGE;
    const ACTS_ON: &'static [&'static str] = ACTS_ON;
    const ALIAS: &'static str = "ergo";
    const FAMILY: &'static str = "ergo";
    const SERVES: &'static str = "ergo";

    /// The body holds `N` resident sequences (`--parallel N|auto`), stepped in turns.
    const RESIDENT: bool = true;
    const ONE_PASS: bool = false;

    const TIER_RULE: TierRule = TIER_RULE;

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::Ergo)
    }

    /// The file as it is ([`model::arch::ergo::place::plan_inputs`], `generate_ergo`'s read) with
    /// the start's refusals kept for all but one feature: the tool-call parser. The server reads
    /// this template's markup itself (`serve::ergocall`, found from the rendered template at
    /// start), while the file's description still lists the parser as a need
    /// (`models::Need::ToolParser`, pinned in `crates/model/tests/ergo_meta.rs`), so the seat
    /// filters it out. Every other feature no program runs is refused, each named.
    fn read(split: &Split) -> Result<PlanInputs<Self::H>, PlacementError> {
        let inputs = place::plan_inputs(split)?;
        let parser = model::arch::models::Need::ToolParser.to_string();
        let missing: Vec<_> = inputs
            .unimplemented()
            .into_iter()
            .filter(|u| u.feature != parser)
            .collect();
        if missing.is_empty() {
            Ok(inputs)
        } else {
            Err(PlacementError::Unimplemented(missing))
        }
    }

    /// The prompt schedule's price, before any context probe: under `batch` the pass's bytes of
    /// [`PASS_ROWS`] rows are the plan's prompt reserve, as `generate_ergo` plans it
    /// ([`bloomery_gpu_ergo::prefill_inputs`]), so every plan the run makes holds them; under
    /// `steps` none. The prompt group is not this body's: its pass is one walk of a unit.
    fn configure(inputs: &mut PlanInputs<Self::H>, _group: usize) -> Result<(), GateError> {
        if feed_of()? == PrefillMode::Batch {
            *inputs = prefill_inputs(inputs.clone(), PrefillMode::Batch, PASS_ROWS)?;
        }
        Ok(())
    }

    fn configure_flags(
        inputs: &mut PlanInputs<Self::H>,
        flags: &Flags,
        group: usize,
    ) -> Result<(), GateError> {
        let kv = flags.kv_pair()?;
        if !kv.is_f16() {
            inputs.kv = inputs.kv.clone().with_full_kv(kv)?;
        }
        Self::configure(inputs, group)
    }

    /// Optional full-attention KV cache format flags (`--cache-type-k`/`-ctk`, `--cache-type-v`/`-ctv`).
    fn flags(flag: &str, value: &str, out: &mut Flags) -> Result<bool, GateError> {
        match flag {
            "--cache-type-k" | "-ctk" => {
                KvSideFmt::parse(value).ok_or_else(|| {
                    format!(
                        "--cache-type-k takes {}, not {value:?}",
                        KvSideFmt::VALID_WORDS
                    )
                })?;
                out.cache_type_k = Some(value.to_owned());
                Ok(true)
            }
            "--cache-type-v" | "-ctv" => {
                KvSideFmt::parse(value).ok_or_else(|| {
                    format!(
                        "--cache-type-v takes {}, not {value:?}",
                        KvSideFmt::VALID_WORDS
                    )
                })?;
                out.cache_type_v = Some(value.to_owned());
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// How the load runs a prompt ([`feed_of`]): under `batch` the run's own plan, whose inputs
    /// carry the pass's reserve, is the pass's plan ([`Walk::Pass`]) and the `prompt_pass` record
    /// names the rows its units hold at `ctx` positions ([`bloomery_gpu_ergo::unit_rows`]:
    /// [`PASS_ROWS`], or the less a window layer's ring keeps); under `steps` the step's plan,
    /// and the run says why.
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

    /// The think tags the file's description names; `None` serves the reply unsplit.
    fn think(inputs: &PlanInputs<Self::H>) -> Result<Option<ThinkTags>, GateError> {
        Ok(inputs.spec.chat.reasoning.map(think_tags_of))
    }

    /// The body keeps the experts where the plan put them for its life
    /// ([`ErgoBody::open_placed`]): no residency word is resolved and none is recorded.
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
        Ergo::open(a)
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    tiered::run::<Ergo>(args, side)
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
    tiered::check::<Ergo>(args, read_levers)
}
