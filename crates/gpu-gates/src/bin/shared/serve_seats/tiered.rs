//! The tiered seats' run: one owner of the flags, the placement, the context, the plan's records,
//! the engine thread and the bind, for a model whose file one architecture names and whose routed
//! experts the plan keeps on the card and on the host. A seat gives its family's facts — the
//! architectures it accepts, its plan inputs, its own flags, its `--parallel` rule, its residency
//! machine, its think tags and its load (on the engine thread, with its records). A seat of
//! resident slots takes `--parallel auto`, counted over the plan once the placement is chosen
//! at one slot (`bind::AutoSlots::count`).
//!
//! [`mimo2`](super::mimo2), [`minimaxm3`](super::minimaxm3) and [`musespark`](super::musespark) run here.
//! [`solar2`](super::solar2) keeps the hybrid seat's run. A seat
//! whose body is opened whole on the card ([`nemotron`](super::nemotron)) plans a placed load of
//! its own and keeps its run. A seat may name a prompt-cache budget
//! ([`Tiered::cache_budget`]; [`takes_cache_ram`] is the seat's word that it saves states in host
//! RAM, [`cache_budget`] the budget over the plan, from the figure `--cache-ram` gave
//! ([`SeatFlags::cache`]), whose copy lane the open makes of [`Open::cache_ram`] bytes); the
//! default is 0 and prints nothing.
//!
//! A seat that takes images ([`Tiered::vision`]) has its `--mmproj` encoder held against the text
//! model and seated before the plan ([`vision_seat::open_seat`], [`vision_seat::kept`]): a tower on
//! the stage card is a reserve of the plan's machine, the opened encoder goes to the engine thread
//! ([`Open::vision`]), and the `vision_seat` record follows the `plan` record.
//!
//! A model path is a GGUF split, or a checkpoint folder where the seat reads one
//! ([`Tiered::read_model`]): the common run opens the folder once, plans by its located header,
//! serves its tokenizer and hands the header and the part source to the engine thread
//! ([`Folder`]). A folder's residency is a file's ([`Tiered::residency`]): the machine stages a
//! located folder's routed experts from its parts.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu_gates::beside::{self, Beside};
use bloomery_gpu_gates::bind::{
    CacheRam, ChatSurface, Pass, Seat, SeatEngine, SeatFlags, SlotsFrom, Vocab, arm_screen,
    eprint_noted, model_props, parallel_line, placement_of, slots_given, slots_of,
};
use bloomery_gpu_gates::generate::{
    DraftSeat, Lane, Place, SEAT_STEPS, TierRule, choose_ctx, lane_at, noting, stage_host_page,
    stage_page,
};
use bloomery_gpu_gates::need;
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::residency;
use bloomery_gpu_gates::residency38::{
    checkpoints_reserved, churn_bytes, residency_room, residency_set,
};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::vision_seat::{self, Cost, Opened, TextFacts};
use bloomery_gpu_gates::{GateError, gpu_census, ref_model_path};
use bloomery_levers::{
    ChurnHosting, HostCfg, KvHost, Levers, ResidencyAt, ResidencyPick, ResidencyWhy, UnhostedPool,
};
use gguf::Split;
use model::arch::Arch;
use model::arch::dspark::DraftCardBytes;
use model::arch::kv_quant::{KvPair, KvSideFmt};
use model::arch::models::ReasoningFormat;
use model::arch::place_hybrid::{CheckpointHost, PlaceError, PlanInputs, RoomPages, reserve_room};
use model::placement::ctx_ask::{
    Chosen, DEFAULT_SLOTS, Rule, card_experts_floor, experts_share, probe_of,
};
use model::placement::workstation::{self, BlockDraftBytes, HostNeed, HostRead, TierBatchBytes};
use model::placement::{Machine, PlacementError, Plan, PlanLevers};
use runtime::width::Mode as WidthMode;
use serve::reasoning::{ResponseTags, ThinkTags};
use serve::{EngineProps, PromptRule, ServeError};
use tokenizer::Tokenizer;

use super::served;
use crate::draft::Draft;

/// The draft a seat serves and the width chooser behind it ([`Tiered::DRAFTS`]): `BLOOMERY_DRAFT`
/// as `lookup` or `dspark`, and `BLOOMERY_MTP_WIDTH`'s mode.
#[derive(Clone, Copy)]
pub struct Drafting {
    /// The served draft; never [`Draft::Off`].
    pub word: Draft,
    /// The width a drafted window verifies.
    pub width: WidthMode,
}

/// `BLOOMERY_DRAFT` and `BLOOMERY_MTP_WIDTH` as a drafting seat reads them: `None` for the plain
/// path (`off`, or unset with no draft found, `found` being [`Tiered::unset_draft`]'s). A width set
/// beside no draft is refused by name, as the V4.1 seat refuses it.
fn drafting_of(levers: &Levers, found: Option<Draft>) -> Result<Option<Drafting>, GateError> {
    let word = match found {
        Some(found) if levers.draft().is_none() => found,
        _ => Draft::check_levers(levers)?,
    };
    let width = WidthMode::of(levers.mtp_width())?;
    bloomery_gpu_gates::bind::refuse_plain_width(
        levers,
        (word == Draft::Off).then_some(match levers.draft() {
            None => "BLOOMERY_DRAFT is unset",
            Some(_) => "BLOOMERY_DRAFT=off",
        }),
    )?;
    Ok((word != Draft::Off).then_some(Drafting { word, width }))
}

/// The resident slots and what named the count: the DSpark draft's one sequence
/// ([`served::draft_slots`], which refuses `--parallel` above 1 under it by name), else
/// `given`, the seat's own rule.
fn slots_under(
    drafting: Option<Drafting>,
    parallel: Option<usize>,
    given: impl FnOnce() -> Result<(usize, SlotsFrom), GateError>,
) -> Result<(usize, SlotsFrom), GateError> {
    let decided = match drafting {
        Some(d) => served::draft_slots(parallel, d.word == Draft::Dspark, true)?,
        None => None,
    };
    match decided {
        Some(decided) => Ok(decided),
        None => given(),
    }
}

/// What the common run hands the engine thread: the placement and the plan's levers, the
/// context, the file, the side model's reserve, the plan's residency and the seat's own flags.
pub struct Open<F> {
    /// The planned card or placement word.
    pub place: Place,
    /// The lane's rate probed before the plan, and the card it ran on: the `lane` line beside
    /// the `load` record. `None` under `--plan`.
    pub lane: Option<Lane>,
    /// A slot's positions.
    pub ctx: usize,
    /// The resident slots the plan counted; the body of a seat that holds one sequence reads 1.
    pub slots: NonZeroUsize,
    /// How a round of several slots runs ([`Tiered::one_pass`]): the `parallel` line's `pass=` word,
    /// which a seat that reads it here runs by.
    pub pass: Pass,
    /// The machine the run's plan was made on, with every reserve the run set on it (the side
    /// model's, a folder's part reads, the expert stream's staging): the open plans on it.
    pub machine: Machine,
    pub path: PathBuf,
    pub plan: PlanLevers,
    pub host: HostCfg,
    /// The router dials of the seats that act on them (`BLOOMERY_ROUTE_RESIDENT_BONUS`).
    pub route: RouteDials,
    /// The pick of the card's experts behind a prompt (`BLOOMERY_RESEAT`), of the seats that make one.
    pub reseat: Option<u32>,
    /// `BLOOMERY_PIN_MAIN`.
    pub pin_main: bool,
    /// The batches a prompt group runs layer by layer (`BLOOMERY_PREFILL_GROUP`).
    pub group: usize,
    /// The pages the run read from the stage card for the K/V levers ([`room_pages`]): a load that
    /// reads the file's headers again plans with them, as the run's plan did.
    pub room_pages: RoomPages,
    /// The residency the plan chose, `Off` where the body keeps the experts the plan placed.
    pub residency: Residency,
    /// The prompt cache's byte budget ([`Tiered::cache_budget`]): the pinned staging a seat's save
    /// lane is made of at the open; 0, the cache off, makes none.
    pub cache_ram: u64,
    /// `BLOOMERY_XSTREAM` as set ([`Levers::xstream`]), `None` unset: the seat whose prompt calls
    /// stream host experts resolves it by the common rule (`shared/xstream_rule.rs`).
    pub xstream: Option<&'static str>,
    /// The plan kept the expert stream's ring out of the expert budget ([`Tiered::ring`]): the
    /// open plans the same inputs ([`Tiered::with_ring`]).
    pub ring: bool,
    /// The checkpoint folder `path` is, opened once by the common run ([`Tiered::read_model`]);
    /// `None` for a file, which the engine thread opens again.
    pub folder: Option<Folder>,
    /// The image encoder `--mmproj` seated for the plan ([`Tiered::vision`]); `None` serves no
    /// image.
    pub vision: Option<Opened>,
    /// The draft the seat serves ([`Tiered::DRAFTS`]); `None` the plain path.
    pub draft: Option<Drafting>,
    /// The seat's flags beside the common ones ([`SeatFlags`]).
    pub flags: F,
    /// `--kv-giveback`: [`bloomery_gpu::KvGiveback::Reset`] has a reset restore experts demoted
    /// for K/V pages past the floor.
    pub giveback: bloomery_gpu::KvGiveback,
}

/// What a checkpoint folder's load reads card tensors through (`model_hf::folder::Opened::source`).
/// A build without the `checkpoint` feature opens no folder, so it has none.
#[cfg(feature = "checkpoint")]
pub type FolderSource = model_hf::part::Checkpoint;
#[cfg(not(feature = "checkpoint"))]
pub type FolderSource = ();

/// A checkpoint folder as the engine thread loads it: the located header the plan was made from and
/// the part source its card tensors are read through.
pub struct Folder {
    pub header: Split,
    pub source: FolderSource,
}

/// Whether `flag` is `--cache-ram`, for a seat's own flag ([`Tiered::flags`]) that keeps saved
/// sequence states in host RAM: `Ok(true)` tells the common parser the seat has a prompt cache
/// ([`SeatFlags::parse`]), which holds the budget in MiB as given in [`SeatFlags::cache`] (one
/// grammar, [`serve::cachepolicy`]'s), unset the default ([`CacheRam`]). A seat that answers
/// `Ok(false)` has its `--cache-ram` refused by name.
#[must_use]
pub fn takes_cache_ram(flag: &str) -> bool {
    flag == serve::cachepolicy::CACHE_RAM
}

/// The budget in bytes ([`Tiered::cache_budget`]), its `cache` line printed: `ram`, the figure
/// `--cache-ram` gave ([`SeatFlags::cache`]), as given, else the default over the plan's host
/// need and the residency's `pool`; a default under one saved state is off, and so is one of a plan
/// that reads experts from the drive ([`budget_at`]). `state` is the host bytes a saved state of that
/// many positions holds. A budget that holds no full session at the slot's context `slot_ctx` stays on
/// for the shorter ones and says so.
pub fn cache_budget(
    ram: Option<u64>,
    plan: &Plan<'_>,
    pool: u64,
    slot_ctx: usize,
    state: impl Fn(usize) -> u64,
) -> Result<u64, GateError> {
    cache_budget_beside(ram, plan, (pool, (None, 0)), slot_ctx, state)
}

/// [`cache_budget`] of a family whose plan inputs count the checkpoints its sequences pin: `counted` the
/// inputs' [`PlanInputs::checkpoints`] and [`PlanInputs::prompt_host`], whose bytes the line prints
/// ([`points_counted`]).
pub fn cache_budget_beside(
    ram: Option<u64>,
    plan: &Plan<'_>,
    (pool, counted): (u64, (Option<CheckpointHost>, u64)),
    slot_ctx: usize,
    state: impl Fn(usize) -> u64,
) -> Result<u64, GateError> {
    let points = points_counted(plan, counted)?;
    let reading = workstation::host_available_read()?;
    let cache = budget_at(ram, reading, plan, (pool, points))?
        .holding(state(1))
        .short_of(slot_ctx, state(slot_ctx));
    eprint_noted(&cache.line());
    Ok(cache.ram)
}

/// The prompt cache's budget over `plan` at a `reading` of the host: the arena of the plan's NVMe expert tier
/// and the experts it reads from the drive told, so that the default is 0 where there are any
/// ([`CacheRam::of_tier`]), and as its checkpoints those the machine reserves and the `points` the family's
/// inputs count.
fn budget_at(
    ram: Option<u64>,
    reading: (u64, HostRead),
    plan: &Plan<'_>,
    (pool, points): (u64, u64),
) -> Result<CacheRam, GateError> {
    CacheRam::at(
        ram,
        reading,
        HostNeed::of(plan, 0).bytes(),
        pool,
        (plan.host.nvme_arena_bytes, plan.host.nvme_expert_bytes),
        checkpoints_reserved(plan.machine).saturating_add(points),
    )
}

/// The host bytes `plan` counts for the checkpoints of inputs that price them (`checkpoints`, a sequence's):
/// what its prompt term holds past the inputs' own `prompt_host` bytes, every sequence's of the load. 0 for
/// inputs that price none. Refused by name where that is no whole number of sequences': other inputs made the
/// plan.
fn points_counted(
    plan: &Plan<'_>,
    (checkpoints, prompt_host): (Option<CheckpointHost>, u64),
) -> Result<u64, GateError> {
    let Some(one) = checkpoints else {
        return Ok(0);
    };
    let one = one.bytes(plan.ctx_max, NonZeroUsize::MIN)?;
    let held = plan.host.prompt_bytes;
    match held.checked_sub(prompt_host) {
        Some(points) if points > 0 && points.is_multiple_of(one) => Ok(points),
        _ => Err(format!(
            "the plan's host prompt term {held} B is not its inputs' {prompt_host} B and whole sequences' \
             checkpoints of {one} B: other inputs made the plan"
        )
        .into()),
    }
}

/// The served vocabulary: the model's, with the ids its program does not read ([`Tiered::unread`]) and the
/// marker its template opens a user's message with where the seat keeps those ([`Tiered::TURNS`]).
fn vocab_of<S: Tiered>(
    tokenizer: Tokenizer,
    chat: &ChatSurface,
    unread: Vec<u32>,
) -> Result<Arc<Vocab>, GateError> {
    let vocab = Vocab::new(tokenizer)?.with_unread(unread);
    Ok(Arc::new(if S::TURNS {
        vocab.with_chat_template(&chat.template)?
    } else {
        vocab
    }))
}

/// The model at a path as the common run reads it ([`Tiered::read_model`]): the header it plans
/// by, which is a split's first shard or a folder's located header, and, for a folder, its
/// tokenizer and its part source.
pub struct Read {
    pub split: Split,
    /// The folder's tokenizer; `None` for a file, whose vocabulary is built after the plan.
    pub tokenizer: Option<Tokenizer>,
    /// The folder's part source; `None` for a file.
    pub source: Option<FolderSource>,
}

/// What the start asks of the card a seat fits its model to ([`Tiered::fit`]).
pub struct Fit<'a> {
    pub path: &'a Path,
    pub levers: &'a Levers,
    /// One slot's context (its share of a `--ctx-size` total), where the command line gives it.
    pub ctx: Option<usize>,
    pub place: Option<Place>,
    /// The slots the command line gives, one where it gives none or `auto`.
    pub slots: NonZeroUsize,
    /// `--parallel auto`.
    pub auto: bool,
}

/// The GGUF split at `path` ([`read_file`]) for the seat `family`, which serves `serves` files: a
/// directory is refused by name. The model a seat that reads no checkpoint folder takes
/// ([`Tiered::read_model`]).
pub fn read_split(path: &Path, family: &str, serves: &str) -> Result<Read, GateError> {
    if path.is_dir() {
        return Err(format!(
            "{} is a directory: the {family} seat serves {serves} files",
            path.display()
        )
        .into());
    }
    read_file(path)
}

/// The GGUF split at `path`, which the engine thread opens again for its load.
pub fn read_file(path: &Path) -> Result<Read, GateError> {
    let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    Ok(Read {
        split,
        tokenizer: None,
        source: None,
    })
}

/// The plan of a load that runs its prompt as passes: the inputs and the machine the load plans
/// on (the prompt reserve the pass's bytes, the expert tier's batch at its rows), and the
/// `prompt_pass` record's facts: the pass's rows and its inner run's, and the narrowest wider pass
/// refused with the bytes it fell short by.
pub struct PassPlan<H> {
    pub inputs: PlanInputs<H>,
    pub machine: Machine,
    pub rows: (usize, usize),
    pub wider: Option<((usize, usize), u64)>,
}

/// The plan a seat's pass is tried by ([`Tiered::pass_plan`]'s `attempt`): the run's plan of the
/// inputs on the machine, at the chosen context and slots.
pub type PassAttempt<'a, H> = dyn Fn(&PlanInputs<H>, &Machine) -> Result<(), PlaceError> + 'a;

/// The run's machine at a tier batch of the seat's choice ([`Tiered::pass_plan`]'s `build`).
pub type BuildMachine<'a> = dyn Fn(Option<TierBatchBytes>) -> Result<Machine, GateError> + 'a;

/// How a seat's load runs a prompt, for a body that has a prompt pass ([`Tiered::pass_plan`]).
pub enum Walk<H> {
    /// The plan holds a pass.
    Pass(Box<PassPlan<H>>),
    /// The load steps the prompt, one id a decode step, for the reason given. A load that takes
    /// images by name is refused there, and an encoder nobody named is left out.
    Steps(String),
}

impl<H> Walk<H> {
    /// The word the `listening` record's `prompt` part prints.
    fn word(&self) -> &'static str {
        match self {
            Walk::Pass(_) => "pass",
            Walk::Steps(_) => "steps",
        }
    }
}

/// A serving seat whose file one architecture (or one set of them) names and whose routed experts
/// the plan keeps on the card and on the host: what its family owns, and the load that opens it.
pub trait Tiered: Seat + Sized + 'static {
    /// The family's hyperparameters: what its plan inputs are read for.
    type H: Clone;
    /// The flags this seat takes beside the common ones ([`SeatFlags`]).
    type Flags: Default + Send;

    /// The binary's name, its records' owner and the `note` line's.
    const NAME: &'static str;
    /// The name of the byte form this seat's cached states are written in ([`Seat::read_saved`]), which
    /// a cache file's identity carries beside [`Self::FAMILY`]; `None` for a seat whose cached state
    /// has no byte form.
    const CACHE_FORMAT: Option<&'static str> = None;
    const USAGE: &'static str;

    /// The levers this seat acts on, parsed once at `main`.
    const ACTS_ON: &'static [&'static str];

    /// The alias a file that names none serves under.
    const ALIAS: &'static str;

    /// The served id of the file `inputs` were read from: [`Tiered::ALIAS`], unless the family's files are releases of
    /// more than one size.
    fn alias(_inputs: &PlanInputs<Self::H>) -> &'static str {
        Self::ALIAS
    }

    /// What the config of the files `inputs` were read from sets that their bytes do not show, for a cache file's
    /// identity ([`serve::cachefile::Identity::with_config`]); `None` where it sets nothing, the files' own.
    fn identity_word(_inputs: &PlanInputs<Self::H>) -> Option<&'static str> {
        None
    }

    /// The seat word a foreign file's refusal names, and the files it serves.
    const FAMILY: &'static str;
    const SERVES: &'static str;

    /// `--parallel N` resident slots, which the plan counts, and `--parallel auto`: false where
    /// the body holds one sequence and `--parallel` above 1 or `auto` is refused by name.
    const RESIDENT: bool;

    /// Whether a round of several slots is one pass of the body ([`Pass::of`]). The default is
    /// one pass: a load of one slot prints `pass=one` either way, and a seat that already runs
    /// one pass keeps the word. A seat whose body serves the slots by a select and a step
    /// overrides false, and a load of several slots prints `pass=turns`.
    const ONE_PASS: bool = true;

    /// [`Tiered::ONE_PASS`] of this load: a seat whose body runs the pass on some loads alone reads
    /// it off its flags and levers here. The run asks once, for the `parallel` line and the open
    /// ([`Open::pass`]) alike.
    fn one_pass(_flags: &Self::Flags) -> Result<bool, GateError> {
        Ok(Self::ONE_PASS)
    }

    /// Whether the body serves its expert tier card beside several resident slots. The default
    /// does; a body whose pass of several slots runs their rows as the columns of one row, which
    /// the tier's handoff does not write, overrides false: with several slots an unset `--place`
    /// does not offer the tier card, a set placement with one is refused by name before the
    /// plan, and `--parallel auto` on a placement with one serves one slot.
    const TIER_SLOTS: bool = true;

    /// The slots a server with neither `--parallel` nor `--ctx` serves: [`DEFAULT_SLOTS`], or the
    /// one a seat's draft holds (the hybrid seat under a draft). A `--parallel` that
    /// names more is the draft's own refusal.
    fn default_slots(_flags: &Self::Flags) -> Result<usize, GateError> {
        Ok(DEFAULT_SLOTS)
    }

    /// The pool support of the body this seat loads.
    const UNHOSTED_POOL: UnhostedPool = UnhostedPool::NotCarried;

    /// Whether the seat serves a draft (`BLOOMERY_DRAFT` `lookup` or `dspark`, behind
    /// `BLOOMERY_MTP_WIDTH`'s width chooser): the run then parses the two levers, which the seat's
    /// [`Tiered::ACTS_ON`] names, hands the word to the open ([`Open::draft`]) and gives the DSpark
    /// draft its one slot. The default serves none, and the levers are refused by name as
    /// unacted.
    const DRAFTS: bool = false;

    /// The draft an unset `BLOOMERY_DRAFT` serves: one the seat found beside the model in
    /// [`Tiered::fit`]. The default finds none, and unset is the plain path.
    fn unset_draft(_flags: &Self::Flags) -> Option<Draft> {
        None
    }

    /// The share (a numerator and a denominator) of the card's experts an unset `--ctx-size` keeps
    /// where the load runs a residency word: of the experts the plan at the least context tried
    /// gives its fewest layer ([`experts_share`]). A default that fits under it stops at the
    /// largest context that leaves them, and says so ([`gave_way`]). `None`, the default, spends
    /// the card's room on context first.
    const CTX_KEEPS: Option<(u64, u64)> = None;

    /// Whether an unset `--kv-giveback` restores at a reset the experts a long sequence took room from,
    /// on a load that can.
    const GIVES_BACK: bool = false;

    /// Whether the seat's prompt pass is planned beside a checkpoint folder's part reads: its
    /// machine then carries the same host reserve for them as the step's plan does. The default
    /// refuses a pass beside them by name (a seat whose `pass_plan` falls back to steps on that
    /// refusal keeps doing so); a body with no host tier, whose plan the reads change nothing of,
    /// sets it.
    const PASS_BESIDE_PART_READS: bool = false;

    /// Whether `arch` is a file this seat serves.
    fn accepts(arch: Arch) -> bool;

    /// The model at `path`. The default is a GGUF split and refuses a directory by name
    /// ([`read_split`]); a seat that reads a checkpoint folder overrides it, opening the folder
    /// once ([`Read`]).
    fn read_model(path: &Path) -> Result<Read, GateError> {
        read_split(path, Self::FAMILY, Self::SERVES)
    }

    /// The part of `read` the card runs, for a seat whose host runs the rest: asked once, right after
    /// the read, with the start's own flags, slots and placement (`to`), so what it leaves the card is
    /// what [`run`] then plans. What it settles stays in `flags`. The default is the whole model.
    fn fit(read: Read, _flags: &mut Self::Flags, _to: &Fit<'_>) -> Result<Read, GateError> {
        Ok(read)
    }

    /// Whether this seat's explicit flags select the one-token prompt feed.
    fn prefill_steps(_flags: &Self::Flags) -> bool {
        false
    }

    /// How the load runs a prompt, for a body that has a prompt pass: asked once the context
    /// (`ctx`) and the step's plan are chosen, with the run's machine at a tier batch of the
    /// seat's choice (`build`: the placement's, the side model's and the image encoder's reserves
    /// on it, and the stream's lane staging where the step's plan holds it) and the plan the run
    /// makes (`attempt`, at `ctx` and the slots). `ring` is the inputs of a plan that keeps the
    /// expert stream's ring ([`Tiered::with_ring`]) where the load keeps it, `None` where it keeps
    /// none; the pass plans on them, then on `inputs` where the ring leaves it no room.
    /// [`Walk::Pass`] is the plan the load runs instead of the step's, its `prompt_pass` record
    /// after the plan's; [`Walk::Steps`] keeps the step's plan and prints why. Either names the
    /// walk in the `listening` record. `None` (the default) is a body with no pass, which prints
    /// neither.
    fn pass_plan(
        _flags: &mut Self::Flags,
        _inputs: &PlanInputs<Self::H>,
        _ring: Option<&PlanInputs<Self::H>>,
        _place: Place,
        _ctx: usize,
        _build: &BuildMachine<'_>,
        _attempt: &PassAttempt<'_, Self::H>,
    ) -> Result<Option<Walk<Self::H>>, GateError> {
        Ok(None)
    }

    /// The file's plan inputs, its own `place::read`.
    fn read(split: &Split) -> Result<PlanInputs<Self::H>, PlacementError>;

    /// The units a prompt walk of the seat runs: `BLOOMERY_PREFILL_GROUP`, whose unset value a family
    /// may hold for itself.
    fn group(levers: &Levers) -> usize {
        levers.prefill_group()
    }

    /// The prompt reserve to plan in place of `now`, with why, where the load of `plan` (`None`: refused;
    /// beside it whether its residency moves experts) does not run what `now` holds room for; `None` where
    /// `now` stands. Asked again of each it names.
    fn narrower<'a>(
        _levers: &Levers,
        _now: PromptKeep,
        _inputs: &'a PlanInputs<Self::H>,
        _plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    ) -> Result<Option<(PromptKeep, String)>, GateError> {
        Ok(None)
    }

    /// Price the selected prompt schedule before any context probe or allocation.
    /// A family whose schedule has fixed buffers keeps its header-derived inputs.
    fn configure(_inputs: &mut PlanInputs<Self::H>, _group: usize) -> Result<(), GateError> {
        Ok(())
    }

    /// What an unset `BLOOMERY_DRAFT` drafts with, settled before [`Tiered::configure_flags`] from the file `split` (its
    /// `inputs`), the `--parallel` count and whether `--parallel auto` was asked: a seat whose unset draft serves one slot
    /// turns it off here, and one whose draft is a folder of its own looks for it. The default does nothing.
    fn settle_unset_draft(
        _flags: &mut Self::Flags,
        _split: &Split,
        _inputs: &PlanInputs<Self::H>,
        _slots: (Option<usize>, bool),
    ) {
    }

    /// [`Tiered::configure_flags`] with no draft: what the draft's own inputs are held against. The default is a seat whose
    /// flags name no draft of its own.
    fn configure_undrafted(
        inputs: &mut PlanInputs<Self::H>,
        flags: &Self::Flags,
        group: usize,
    ) -> Result<(), GateError> {
        Self::configure_flags(inputs, flags, group)
    }

    /// Whether the plan's refusal `why` met a draft the unset word turned on: the seat turns it off, a pass planned beside it too, and the caller reads and
    /// configures the inputs again, gives a block draft's bytes back and plans once more. The default is false: every refusal
    /// stands.
    fn drop_unset_draft(_flags: &mut Self::Flags, _why: &dyn std::fmt::Display) -> bool {
        false
    }

    /// Whether this run's draft is a block draft the seat itself found ([`Tiered::settle_unset_draft`]): it yields to a prompt
    /// pass the plan holds only without it. The default is a seat that finds none.
    fn found_draft(_flags: &Self::Flags) -> bool {
        false
    }

    /// The cache formats that take less a position than the flags', the largest first, for a family whose
    /// flags name one.
    fn tighter(_flags: &Self::Flags) -> Vec<KvSideFmt> {
        Vec::new()
    }

    /// What a refused context says after its words of the flags that hold more positions.
    fn ctx_note(_flags: &Self::Flags) -> Option<&'static str> {
        None
    }

    /// Like [`Tiered::configure`], with access to the seat's parsed flags (for example,
    /// `--cache-type-k` / `--cache-type-v` sizing full-attention KV stores before planning).
    /// Defaults to forwarding to [`Tiered::configure`].
    fn configure_flags(
        inputs: &mut PlanInputs<Self::H>,
        _flags: &Self::Flags,
        group: usize,
    ) -> Result<(), GateError> {
        Self::configure(inputs, group)
    }

    /// `ctx` positions refused by name when the body cannot serve that many, which the plan knows
    /// no family's bound of. [`run`] asks it of `--ctx` as given, before any plan, and of the
    /// context the plan chose, so an unset `--ctx` is held to the bound too. The default has none.
    fn check_ctx(_inputs: &PlanInputs<Self::H>, _ctx: usize) -> Result<(), GateError> {
        Ok(())
    }

    /// One of the seat's own flags (`SeatFlags::parse`'s `own`): `Ok(true)` took it.
    fn flags(flag: &str, value: &str, out: &mut Self::Flags) -> Result<bool, GateError>;

    /// The machine the plan of a file of `layers` layers runs over on `place`, the run's, which
    /// the open plans on ([`Open::machine`]): the placement's ([`Place::machine`]: the token
    /// embedding on the host, a row gathered a token, `tier_batch` on a tier card and `draft`,
    /// the DSpark draft's seat, reserved on the card it sits on) by default. A body that reads its
    /// token embedding from a table on its card plans a placed load's machine instead
    /// ([`Place::machine_placed`]), and a seat that serves no draft ([`Tiered::DRAFTS`]) is handed
    /// none.
    fn machine(
        place: Place,
        tier_batch: Option<TierBatchBytes>,
        draft: Option<DraftSeat>,
        layers: usize,
    ) -> Result<Machine, GateError> {
        Ok(place.machine(draft, tier_batch)?(layers))
    }

    /// The DSpark draft's card bytes beside the target `path`/`split`, from the two files' headers
    /// (`$BLOOMERY_DSPARK_MODEL` names the draft's): what the plan of every placement reserves on
    /// the draft's card before it fits the context, so the draft loads into room the plan left
    /// ([`Tiered::machine`]). A seat that serves the DSpark draft ([`Tiered::DRAFTS`]) overrides
    /// it; the default refuses by name.
    fn dspark_bytes(
        _path: &Path,
        _split: &Split,
        _flags: &Self::Flags,
    ) -> Result<DraftCardBytes, GateError> {
        Err(format!("the {} seat serves no DSpark draft", Self::FAMILY).into())
    }

    /// The block draft the seat's flags name (`--draft-model`) or [`Tiered::settle_unset_draft`] found, its file opened, held
    /// to the target `split` and `inputs` state and kept in `flags` for the open: what it takes beside the plan's own tensors. Every machine the run plans on sets that aside
    /// ([`workstation::reserve_block_draft`]), so a load with the draft holds it. `None` (the
    /// default) is a seat, or a start, with none.
    fn block_draft(
        _flags: &mut Self::Flags,
        _split: &Split,
        _inputs: &PlanInputs<Self::H>,
    ) -> Result<Option<BlockDraftBytes>, GateError> {
        Ok(None)
    }

    /// The seat of the DSpark draft of card bytes `spark` on `place`'s plan: by default on the
    /// card the common placement rule names ([`draft_seat`]). A seat whose draft reads the
    /// target's output head in place on the stage card overrides this to reserve on card 0.
    fn draft_seat(
        place: Place,
        spark: Option<&DraftCardBytes>,
    ) -> Result<Option<DraftSeat>, GateError> {
        draft_seat(place, spark)
    }

    /// The family's input to the common unset rule ([`Place::choose`]): the tier cards its body
    /// serves and the tier experts that keep the tier card. The default, [`TierRule::UNTIERED`],
    /// is a body that serves none: an unset `--place` runs `a`, the plan never asked.
    const TIER_RULE: TierRule = TierRule::UNTIERED;

    /// The expert tier's prompt-batch bytes the plan reserves on `place`'s tier card, for the file
    /// `inputs` describes; `None` under a placement with no tier card. A body that serves no tier
    /// card reserves none (the default), and its plan refuses the card by name.
    fn tier_batch(
        place: Place,
        _inputs: &PlanInputs<Self::H>,
    ) -> Result<Option<TierBatchBytes>, GateError> {
        Ok((!place.tier_cards().is_empty()).then_some(TierBatchBytes {
            staging: 0,
            scratch: 0,
            host: 0,
            leg: None,
        }))
    }

    /// Whether the plan of a load on `place` keeps the expert stream's ring out of the expert budget
    /// ([`Tiered::with_ring`]): the body's prompt calls stream host experts there (`BLOOMERY_XSTREAM`
    /// by the common rule, `shared/xstream_rule.rs`). Asked before the plan, and not of a prompt
    /// fed one id a step ([`Tiered::prefill_steps`]), which streams nothing; the run keeps the ring
    /// only where the rule would start the stream on the plan (a residency pick other than `off`,
    /// and, unset, host experts to stream and room for the ring), and the open plans what the run
    /// kept ([`Open::ring`]). False by default: a body that streams none.
    fn ring(_levers: &Levers, _place: Place) -> bool {
        false
    }

    /// `inputs` for a plan that keeps the ring out of the expert budget; asked where [`Tiered::ring`]
    /// is true. A seat that answers true without this is refused by name.
    fn with_ring(_inputs: PlanInputs<Self::H>) -> Result<PlanInputs<Self::H>, GateError> {
        Err(format!(
            "the {} seat answered a stream ring and reserves none (Tiered::with_ring)",
            Self::FAMILY
        )
        .into())
    }

    /// The seat's image-input flags; `None` (the default) is a seat that takes no image.
    fn vision(_flags: &Self::Flags) -> Option<&vision_seat::Flags> {
        None
    }

    /// The projector types the text model can run (`clip.projector_type`), for a seat that takes
    /// images.
    const PROJECTORS: &'static [&'static str] = &[];

    /// What the projector is held against: the text model's width and rope, for a seat that
    /// takes images ([`Tiered::vision`]).
    fn text_facts(_inputs: &PlanInputs<Self::H>) -> Result<TextFacts, GateError> {
        Err(format!("the {} seat takes no image", Self::FAMILY).into())
    }

    /// The think tags the model's description names, if the family splits its reasoning on them.
    fn think(_inputs: &PlanInputs<Self::H>) -> Result<Option<ThinkTags>, GateError> {
        Ok(None)
    }

    /// What a prompt's ids are held to beside the vocabulary ([`serve::Server::with_prompt_rule`]),
    /// read off the file's header. `None` (the default) holds them to nothing more.
    fn prompt_rule(_split: &Split) -> Result<Option<PromptRule>, GateError> {
        Ok(None)
    }

    /// The ids the file's vocabulary holds and the seat's program does not read
    /// ([`serve::Tokenizer::unread`]), read off its header: a generation ends on one. None by default.
    fn unread(_split: &Split) -> Result<Vec<u32>, GateError> {
        Ok(Vec::new())
    }

    /// The chat template the seat serves where the model carries none (`tokenizer.chat_template`)
    /// and no `--chat-template-file` names one: the server's port of a renderer a checkpoint ships
    /// as code. `None` (the default) serves the model's own, and a model with none is refused by
    /// name.
    const TEMPLATE: Option<&'static str> = None;

    /// Whether the seat's prompt calls keep a point where a user's message opens, so that its vocabulary
    /// registers the marker the served template opens one with ([`Vocab::with_chat_template`]). `false`
    /// (the default) registers none: the server marks no prompt call.
    const TURNS: bool = false;

    /// Registers the record kinds the seat's server prints (`record::at_main_with_flags` with its
    /// `record::BLOOMERY_SERVE_*` list), before the run checks its arguments.
    fn register(args: &[String]);

    /// The seat's `listening` record, which the run fills once the port is bound.
    fn listening() -> Record;

    /// The plan levers every plan of the run takes, past the levers' reading
    /// ([`PlanInputs::plan_levers`]): a family that ships an order of its experts sets it where
    /// the levers name none. The default changes nothing.
    fn plan_levers(
        _inputs: &PlanInputs<Self::H>,
        _levers: &mut PlanLevers,
    ) -> Result<(), GateError> {
        Ok(())
    }

    /// The residency the seat opens with, resolved without reporting: [`run`] prints the
    /// selected load's `residency lever` record and plan-side detail after slot selection.
    /// `None` where the body keeps the experts the plan placed, which records nothing. The default
    /// is the common machine ([`residency_pick`]): set as given, else the serving word on every
    /// placement but `gate`, for a body that hosts its churn pool and feeds no step prompt.
    fn residency(
        levers: &Levers,
        _flags: &Self::Flags,
        place: Place,
        plan: &Plan<'_>,
    ) -> Result<Option<ResidencyPick>, GateError> {
        // The hybrid bodies host every churn pool and feed the prompt in batches.
        let feed = (false, bloomery_levers::RESIDENCY_SERVING);
        residency_pick(levers, place, plan, feed, Self::UNHOSTED_POOL).map(Some)
    }

    /// After the plan's record: the room check of a set word, the host pool's record under
    /// `mid`, and the load's word. The default is [`settle_pick`].
    fn settle(plan: &Plan<'_>, pick: ResidencyPick) -> Result<(Residency, u64), GateError> {
        settle_pick(plan, pick)
    }

    /// The prompt-cache budget in bytes, printed on the seat's `cache` line when the seat has one.
    /// The default is 0 and prints nothing: a seat with no saved state serves every request from
    /// the slot it holds. `ram` is `--cache-ram`'s figure in bytes ([`SeatFlags::cache`]), `None`
    /// unset; `pool` is the host bytes [`Tiered::settle`] counted beside the plan, `inputs` those the plan was
    /// made from.
    fn cache_budget(
        _flags: &Self::Flags,
        _ram: Option<u64>,
        _plan: &Plan<'_>,
        _pool: u64,
        _slot_ctx: usize,
        _inputs: &PlanInputs<Self::H>,
    ) -> Result<u64, GateError> {
        Ok(0)
    }

    /// The seat on the engine thread: the session of the file at `a.path` on `a.place`, the step
    /// captured, its slots resident where the family has them, the `load` record on stderr.
    fn open(a: Open<Self::Flags>) -> Result<Self, GateError>;
}

/// Checks an explicit residency against the body's pool support and prompt feed.
pub fn check_residency_feed(
    levers: &Levers,
    prefill_steps: bool,
    carry: UnhostedPool,
) -> Result<(), GateError> {
    if let Some(word) = levers.residency() {
        match carry {
            UnhostedPool::NotCarried => Residency::parse(word)?,
            UnhostedPool::Carried => Residency::parse_asking(word)?,
        };
        if word != "off" && prefill_steps {
            return Err(format!(
                "BLOOMERY_RESIDENCY={word} is refused beside --prefill steps (each prompt id would \
                 end a pass the rule counts)"
            )
            .into());
        }
    }
    Ok(())
}

/// `BLOOMERY_RESIDENCY` for a tiered seat, resolved without reporting: [`run`] prints only
/// the selected load's pick. Set, as given; unset, the family's serving word `serving` on a serving
/// placement (`place` other than `gate`), which the plan keeps, moves or turns `off`. `prefill_steps`
/// is the seat's step feed, which the rule counts and which refuses a set word other than `off`.
/// `carry` is the loading body's `ChainBody::UNHOSTED_POOL`.
pub fn residency_pick(
    levers: &Levers,
    place: Place,
    plan: &Plan<'_>,
    (prefill_steps, serving): (bool, &'static str),
    carry: UnhostedPool,
) -> Result<ResidencyPick, GateError> {
    let at = ResidencyAt {
        serving_place: place != Place::Gate,
        check_finite: false,
        route_trace: false,
        prefill_steps,
    };
    let pick = levers.residency_at(at).serving(serving);
    check_residency_feed(levers, prefill_steps, carry)?;
    residency::at_plan(carry, plan, 0, pick)
}

/// The word a load runs: `chosen`, the word its stream was chosen under, unless that word is unset
/// and `pass`, the plan with a prompt pass the load runs, keeps a layer fewer card slots than the
/// word needs ([`residency_room`]), which the machine refuses at the open: then `at_load` resolves it
/// again on that plan. A word the plan's slots hold is kept whatever else the pass's bytes moved, and
/// an `off` stays: the load keeps no ring for a machine.
fn loaded_pick(
    chosen: Option<ResidencyPick>,
    pass: Option<&Plan<'_>>,
    at_load: impl FnOnce() -> Result<Option<ResidencyPick>, GateError>,
) -> Result<Option<ResidencyPick>, GateError> {
    let (Some(pick), Some(plan)) = (chosen, pass) else {
        return Ok(chosen);
    };
    if pick.why == ResidencyWhy::Set
        || residency_room(plan, Residency::parse(pick.word)?, pick.word).is_ok()
    {
        return Ok(chosen);
    }
    at_load()
}

/// After the plan's record: a set word's room check, the hosted churn pool's `residency host`
/// record under `mid`, and the load's word with the pool's host bytes.
pub fn settle_pick(plan: &Plan<'_>, pick: ResidencyPick) -> Result<(Residency, u64), GateError> {
    let residency = Residency::parse(pick.word)?;
    if pick.why == ResidencyWhy::Set {
        residency_room(plan, residency, pick.word)?;
    }
    residency_set(
        plan,
        0,
        residency,
        ChurnHosting::Hosted,
        pick.word,
        0,
        Record::eprint,
    )?;
    // The hosted churn pool is host bytes the load holds beside the plan.
    Ok((
        residency,
        churn_bytes(plan, 0, (residency, ChurnHosting::Hosted))?,
    ))
}

/// The pages a load whose stores declare rooms plans by, read once from `place`'s stage card where
/// a K/V lever acts (a floor, set or a default, or a `BLOOMERY_KV_HOST` backing other than `off`):
/// the card's allocation granularity for the rooms' page rounding ([`PlanInputs::room_page`]) and,
/// under a host backing, the page a host-capable room takes ([`PlanInputs::kv_host_page`]). A
/// host backing the device cannot page is the refusal when the lever is set, and for an unset
/// lever (the family's default) the planes stay on the card (`kv_host=off`), named on stderr.
/// With no lever acting the plan counts no rounding and reads as it did before the levers.
fn room_pages<H>(
    inputs: &mut PlanInputs<H>,
    plan: &mut PlanLevers,
    place: Place,
    set: &Levers,
) -> Result<(), GateError> {
    let acts =
        plan.kv_floor.is_some() || plan.kv_floor_default.is_some() || plan.kv_host != KvHost::Off;
    if inputs.rooms().is_none() || !acts {
        return Ok(());
    }
    let stage = place.card_specs()?[0];
    inputs.room_page = Some(stage_page(stage)?);
    if plan.kv_host != KvHost::Off {
        match stage_host_page(stage) {
            Ok(page) => inputs.kv_host_page = Some(page),
            Err(e) if set.kv_host_set().is_none() => {
                eprintln!(
                    "{}: BLOOMERY_KV_HOST is unset and {} cannot back a K/V page on the host \
                     ({e}); the planes stay on the card (kv_host=off)",
                    inputs.engine(),
                    stage.name
                );
                plan.kv_host = KvHost::Off;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The routed experts `offer`'s plan holds on its expert tier cards, which the common unset rule
/// weighs ([`Place::choose`] by [`Tiered::TIER_RULE`]): one slot's plan at the asked context, or
/// at one position unset — a tier card holds no store, so its experts do not move with the
/// context.
fn tier_experts<S: Tiered>(
    offer: Place,
    inputs: &PlanInputs<S::H>,
    levers: &PlanLevers,
    set: &Levers,
    ctx: Option<usize>,
    spark: Option<&DraftCardBytes>,
) -> Result<u64, GateError> {
    let draft = S::draft_seat(offer, spark)?;
    let machine = S::machine(
        offer,
        S::tier_batch(offer, inputs)?,
        draft,
        inputs.model.layers,
    )?;
    let ctx = ctx.map_or(Ok(1), u64::try_from)?;
    let (mut inputs, mut levers) = (PlanInputs::clone(inputs), levers.clone());
    room_pages(&mut inputs, &mut levers, offer, set)?;
    let plan = inputs.plan(&machine, ctx, &levers)?;
    Ok(plan.tier_n_l.iter().flatten().sum())
}

/// The seat of the DSpark draft of card bytes `spark` on `place`'s plan, on the card the
/// placement rule names ([`crate::dspark::draft_card`]); `None` where no DSpark draft is served.
fn draft_seat(
    place: Place,
    spark: Option<&DraftCardBytes>,
) -> Result<Option<DraftSeat>, GateError> {
    spark
        .map(|bytes| Ok(crate::dspark::draft_card(place)?.seat(bytes.total())))
        .transpose()
}

/// `place` beside `slots` resident slots, refused by name when it names a tier card and the body
/// serves its tier beside one sequence ([`Tiered::TIER_SLOTS`]).
fn refuse_tier_slots<S: Tiered>(place: Place, slots: usize) -> Result<(), GateError> {
    if S::TIER_SLOTS || slots <= 1 || place.tier_cards().is_empty() {
        return Ok(());
    }
    Err(format!(
        "--place {} with --parallel {slots}: the {} body serves its expert tier card beside one \
         sequence; serve --parallel 1 there, or a placement with no tier card",
        place.name(),
        S::FAMILY
    )
    .into())
}

/// What a plan of a seat is made on: the machine, the plan's levers, the slots it counts and the
/// placement its refusals name.
type On<'a, 'b> = (&'a Machine, &'b PlanLevers, NonZeroUsize, Place);

/// The residency word a load of `plan` would run ([`Tiered::residency`]), `off` for a seat with none.
fn word_at<S: Tiered>(
    (levers, flags): (&Levers, &S::Flags),
    place: Place,
    plan: &Plan<'_>,
) -> Result<&'static str, GateError> {
    Ok(S::residency(levers, flags, place, plan)?.map_or("off", |pick| pick.word))
}

/// The context and the plan of every slot around it over `inputs` ([`choose_ctx`], every seat's), `asked`
/// the context and slots the flags asked. An unset context keeps the card the experts of
/// [`Asking::keeps`]. A plan at a K/V floor whose rooms have only the card stands where the load reaches
/// its context under the residency `run` (the levers and the seat's flags) picks on it
/// ([`PlanInputs::served`]).
fn plan_at<'a, S: Tiered>(
    split: &Split,
    asked: Asking,
    inputs: &'a PlanInputs<S::H>,
    (machine, levers, slots, place): On<'a, '_>,
    run: (&Levers, &S::Flags),
) -> Result<Chosen<Plan<'a>>, GateError> {
    let plan = |c| inputs.plan_with_slots(machine, c, levers, slots);
    let least = asked.least(|| plan(SEAT_STEPS.floor).ok());
    let named = |e: &dyn std::fmt::Display| format!("--place {}: {e}", place.name());
    choose_ctx(split, (asked.ctx, asked.slots), (None, None), |c| {
        let planned = match plan(c) {
            Ok(p) if inputs.grows_on_card(&p) => {
                let word = word_at::<S>(run, place, &p).map_err(|e| named(&e))?;
                inputs.served(p, (levers, slots), asked.ctx.is_some(), word)
            }
            planned => planned,
        };
        let planned = planned.and_then(|p| {
            if let Some(least) = least {
                card_experts_floor(&p, 0, least)?;
            }
            Ok(p)
        });
        probe_of(planned).map_err(|e| named(&e))
    })
}

/// The line of a start whose card could not reach the context asked from the plan's K/V floor
/// ([`PlanInputs::grows`]): why, what it serves instead, and which cache format or `--ctx-size` serves the
/// whole of it. `None` where the floor's plan reaches it, or no plan at the floor holds.
fn growth_note<S: Tiered>(
    inputs: &PlanInputs<S::H>,
    (machine, levers, slots, _): On<'_, '_>,
    chosen: &Chosen<Plan<'_>>,
    flags: &S::Flags,
    word: &str,
) -> Result<Option<String>, GateError> {
    let fitted = match chosen.rule {
        Rule::Fitted { from, .. } => Some(from),
        _ => None,
    };
    let target = fitted.unwrap_or(chosen.slot_ctx);
    let Ok(at_floor) = inputs.plan_with_slots(machine, target, levers, slots) else {
        return Ok(None);
    };
    let short = match inputs.grows(&at_floor, slots, word) {
        Err(e @ PlacementError::CardGrowth { .. }) => e,
        other => return other.map(|()| None).map_err(Into::into),
    };
    let experts = |p: &Plan<'_>| p.n_l.iter().sum::<u64>();
    let total = target.saturating_mul(chosen.slots as u64);
    let mut note = format!(
        "ctx note: {short}; so {} positions are served with {} experts on the card, {}",
        chosen.total,
        experts(&chosen.plan),
        if chosen.plan.kv_floor.is_some() {
            "whose room a chat takes as it grows"
        } else {
            "their rows laid out at the start"
        }
    );
    for form in S::tighter(flags) {
        let kv = KvPair { k: form, v: form };
        let packed = PlanInputs::clone(inputs).with_cache_kv(kv)?;
        if let Ok(p) = packed.plan_with_slots(machine, target, levers, slots)
            && packed.grows(&p, slots, word).is_ok()
        {
            note += &format!("; --cache-type-k {} serves {total}", form.name());
            break;
        }
    }
    if fitted.is_some()
        && let Ok(p) = inputs.plan_with_slots(machine, target, &levers.whole(), slots)
    {
        // This plan still keeps the prompt calls' reserve, which a start may give back to the experts.
        note += &format!(
            "; --ctx-size {total} lays all its rows out at the start, with {} experts or more",
            experts(&p)
        );
    }
    Ok(Some(note))
}

/// What a plan keeps out of the card's experts for prompt calls: the units a walk runs
/// ([`Tiered::group`]) and whether the expert stream's ring is beside them ([`Tiered::ring`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptKeep {
    pub group: usize,
    pub ring: bool,
}

/// What the flags ask of the context: `--ctx-size`, the total over `slots`, and what an unset one
/// keeps of the card's experts.
#[derive(Clone, Copy)]
struct Asking {
    ctx: Option<usize>,
    slots: usize,
    keeps: Option<Keeps>,
}

/// The card's experts an unset context keeps: [`Tiered::CTX_KEEPS`]'s share, never under `fewest`,
/// the experts a layer the load's residency word runs on.
#[derive(Clone, Copy)]
struct Keeps {
    share: (u64, u64),
    fewest: u64,
}

impl Keeps {
    /// What the load keeps: nothing where it runs no residency word to keep them for.
    fn of<S: Tiered>(levers: &Levers, place: Place) -> Option<Keeps> {
        let word = match levers.residency() {
            Some(word) => word,
            None if place == Place::Gate => return None,
            None => bloomery_levers::RESIDENCY_SERVING,
        };
        Some(Keeps {
            share: S::CTX_KEEPS?,
            fewest: bloomery_levers::residency_word_least_fewest(word)?,
        })
    }
}

impl Asking {
    /// The experts a layer the default leaves the card, read of the plan `at_floor`; `None` for a
    /// set context and for a floor no context can meet.
    fn least<'a>(&self, at_floor: impl FnOnce() -> Option<Plan<'a>>) -> Option<u64> {
        let keeps = self.keeps.filter(|_| self.ctx.is_none())?;
        experts_share(&at_floor()?, 0, keeps.share, keeps.fewest)
    }
}

/// The line that says a default context stopped for the card's experts, and how to ask for more:
/// `kept` the total it serves and the fewest experts a layer it leaves, `free` the total the
/// default would serve with none kept. `None` where they are one context.
fn gave_way((kept, fewest): (u64, u64), free: u64) -> Option<String> {
    (free > kept).then(|| {
        format!(
            "ctx note: --ctx-size unset keeps at least {fewest} experts a layer on the card for \
             speed and serves at {kept} positions; --ctx-size N asks for more, and at {free} the \
             card's room goes to context"
        )
    })
}

/// The plan a streaming seat loads on its staged machine, with whether it keeps the ring: the
/// ring's plan `with_ring` where `set` (the lever asks the stream) or the plain plan `hosts`
/// experts, `None` (the plain plan) where it holds every expert on the card, the ring's plan
/// refused or not: nothing streams there. Where the ring does not fit, the lever is unset and the
/// plain plan hosts experts, the plan `without` it on the same machine, its refusal the seat's:
/// that plan counts no ring term, so the open's stream rule finds the ring no room and admits
/// (a ring never takes card bytes past the plan), and the plain plan holds no staging.
fn ringed<P>(
    set: bool,
    hosts: bool,
    with_ring: impl FnOnce() -> Result<P, GateError>,
    without: impl FnOnce() -> Result<P, GateError>,
) -> Result<Option<(P, bool)>, GateError> {
    match with_ring() {
        Ok(p) if set || hosts => Ok(Some((p, true))),
        Ok(_) => Ok(None),
        Err(_) if !set && !hosts => Ok(None),
        Err(e) if !set => {
            eprintln!("xstream ring: the plan cannot hold it, so it plans without: {e}");
            Ok(Some((without()?, false)))
        }
        Err(e) => Err(e),
    }
}

/// The plan a streaming seat loads, whether it keeps the ring, and the residency pick it opens
/// with, `pick` of the plan (the seat's `Tiered::residency`, asked once without reporting):
/// the staged plan of `attempt` ([`ringed`]), or the `plain` plan where the attempt keeps none.
/// A pick that streams nothing (`off`, or none) ends the stream rule at `off`: the load runs the
/// plain plan, which holds no staging, so the card keeps the ring's bytes for experts and context
/// and the host for its set; the pick holds there, for `off` reads no room. A refused attempt under
/// an unset lever (`set` false) is the seat's refusal only where the plain plan's pick streams.
fn picked<P, K>(
    attempt: Result<Option<(P, bool)>, GateError>,
    set: bool,
    plain: P,
    pick: impl Fn(&P) -> Result<Option<K>, GateError>,
    off: impl Fn(&K) -> bool,
) -> Result<(P, bool, Option<K>), GateError> {
    let streams = |k: &Option<K>| k.as_ref().is_some_and(|k| !off(k));
    let (p, ring) = match attempt {
        Ok(Some(staged)) => staged,
        Ok(None) => {
            let k = pick(&plain)?;
            return Ok((plain, false, k));
        }
        Err(e) if !set => {
            let k = pick(&plain)?;
            return if streams(&k) {
                Err(e)
            } else {
                Ok((plain, false, k))
            };
        }
        Err(e) => return Err(e),
    };
    let k = pick(&p)?;
    Ok(if streams(&k) {
        (p, ring, k)
    } else {
        (plain, false, k)
    })
}

/// Selects the load's plan for both the slot probe and the final context choice. Staging
/// carries whether the plain plan hosts experts and the plans with and without the ring.
fn streamed<P, K>(
    set: bool,
    plain: P,
    staging: Option<(
        bool,
        impl FnOnce() -> Result<P, GateError>,
        impl FnOnce() -> Result<P, GateError>,
    )>,
    pick: impl Fn(&P) -> Result<Option<K>, GateError>,
    off: impl Fn(&K) -> bool,
) -> Result<(P, bool, Option<K>), GateError> {
    let attempt = match staging {
        Some((hosts, with_ring, without)) => ringed(set, hosts, with_ring, without),
        None => Ok(None),
    };
    picked(attempt, set, plain, pick, off)
}

/// The common flags of `args` and the seat's own; `--parallel` above one is refused by name on a
/// body that holds one sequence.
fn parse_args<S: Tiered>(args: &[String]) -> Result<(SeatFlags, S::Flags), GateError> {
    let mut flags = S::Flags::default();
    let a = SeatFlags::parse(args, S::USAGE, |f, v| S::flags(f, v, &mut flags))?;
    if !S::RESIDENT {
        a.one_sequence(S::FAMILY)?;
    }
    Ok((a, flags))
}

/// The levers (unless `read_levers` is false) and flags [`run`] reads first, checked before the
/// model is fetched ([`bloomery_gpu_gates::bind::check_seat`]).
pub fn check<S: Tiered>(
    args: &[String],
    read_levers: bool,
) -> Result<bloomery_gpu_gates::bind::CheckedSeat<(SeatFlags, S::Flags)>, GateError> {
    bloomery_gpu_gates::bind::check_seat(read_levers.then_some(S::ACTS_ON), args, |args, levers| {
        let a = parse_args::<S>(args)?;

        if let Some(place) = a.0.place {
            place.serves(S::FAMILY, S::TIER_RULE.tiers)?;
            refuse_tier_slots::<S>(place, a.0.parallel.unwrap_or(1))?;
        }
        if let Some(levers) = levers {
            check_residency_feed(levers, S::prefill_steps(&a.1), S::UNHOSTED_POOL)?;
            if S::DRAFTS
                && let Some(d) = drafting_of(levers, None)?
            {
                served::draft_slots(a.0.parallel, d.word == Draft::Dspark, true)?;
            }
        }
        // The check before the fetch cannot know whether an `--hf` repo will supply the
        // projector a limit bounds: it assumes one does, and the start holds the flags to the
        // real source ([`vision_seat::open_seat`]).
        if let Some(vision) = S::vision(&a.1) {
            vision.check_before_model(true)?;
        }
        Ok(a)
    })
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run<S: Tiered>(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    bloomery_gpu_gates::start::stage("read");
    S::register(args);
    let (a, levers) = check::<S>(args, true)?.run();
    model::ops::set_host_lanes(levers.host_lanes());
    record::require(record::groups::tiered::RUN, "tiered::run");
    arm_screen(levers.screen());
    let (a, mut flags) = a;
    let side = side.read()?;
    let path = ref_model_path()?;
    let fit_slots = a
        .parallel
        .and_then(NonZeroUsize::new)
        .unwrap_or(NonZeroUsize::MIN);
    let Read {
        split,
        mut tokenizer,
        source,
    } = S::fit(
        S::read_model(&path)?,
        &mut flags,
        &Fit {
            path: &path,
            levers: &levers,
            // `a.ctx` is the slots' total: each takes its floor share, as the plan splits it.
            ctx: a.ctx.map(|total| total / fit_slots),
            place: a.place,
            slots: fit_slots,
            auto: a.auto.is_some(),
        },
    )?;
    let first = split
        .shard(0)
        .ok_or_else(|| format!("{} opened with no shard", path.display()))?;
    let arch = Arch::detect(first).map_err(|e| format!("{}: {e}", path.display()))?;
    if !S::accepts(arch) {
        return Err(format!(
            "{} is a {} file; the {} seat serves {} files",
            path.display(),
            arch.name(),
            S::FAMILY,
            S::SERVES
        )
        .into());
    }
    // A model that carries no template is served the seat's own where it has one.
    let own = S::TEMPLATE.map(|t| gguf::Value::String(t.to_owned()));
    let mut inputs = S::read(&split)?;
    let chat = ChatSurface::read(
        &path,
        split.value("tokenizer.chat_template").or(own.as_ref()),
        split.value("general.name"),
        a.template_file.path(),
        S::alias(&inputs),
    )?;
    S::settle_unset_draft(&mut flags, &split, &inputs, (a.parallel, a.auto.is_some()));
    if let Err(e) = S::configure_flags(&mut inputs, &flags, S::group(&levers)) {
        if !S::drop_unset_draft(&mut flags, &e) {
            return Err(e);
        }
        inputs = S::read(&split)?;
        S::configure_undrafted(&mut inputs, &flags, S::group(&levers))?;
    }
    if let Some(ctx) = a.ctx {
        S::check_ctx(&inputs, ctx)?;
    }
    let think = S::think(&inputs)?;
    let prompt_rule = S::prompt_rule(&split)?;
    let unread = S::unread(&split)?;
    // The K/V levers a load leaves unset take the common server default where its stores are rooms,
    // the type's default otherwise ([`PlanInputs::plan_levers`]); the levers still act where the
    // family's [`Tiered::ACTS_ON`] names them and its stores declare rooms.
    let mut plan_levers = inputs.plan_levers(&levers)?;
    S::plan_levers(&inputs, &mut plan_levers)?;
    // The slot count and what named it (`from` on the `parallel` line); a seat of one sequence
    // reads `--parallel` as the one slot it holds, with no note about a count it cannot offer.
    let draft = if S::DRAFTS {
        drafting_of(&levers, S::unset_draft(&flags))?
    } else {
        None
    };
    // Under `--parallel auto` the placement is chosen at one slot, and the count below.
    let default_slots = S::default_slots(&flags)?;
    let (slots, from) = slots_under(draft, a.parallel, || {
        if S::RESIDENT {
            slots_given(a.parallel, a.ctx, a.auto.is_some(), default_slots)
        } else {
            Ok(slots_of(a.parallel, a.ctx.is_some(), default_slots)?)
        }
    })?;
    // The DSpark draft's bytes, read from its file's header beside the target's, before the
    // placement is chosen: every plan below reserves them on the card the draft sits on, so the
    // context the plan fits leaves the draft its room.
    let spark = match draft {
        Some(Drafting {
            word: Draft::Dspark,
            ..
        }) => Some(S::dspark_bytes(&path, &split, &flags)?),
        _ => None,
    };
    // A block draft's bytes, from its own file's header: every machine below sets them aside.
    let mut block = S::block_draft(&mut flags, &split, &inputs)?;
    bloomery_gpu_gates::start::stage("plan");
    // The common unset rule, once, on one census reading.
    let census = gpu_census::census()?;
    let chosen = if S::TIER_RULE.tiers == 0 {
        Place::choose_untiered(a.place, &census, S::FAMILY)?
    } else {
        Place::choose(a.place, &census, S::TIER_RULE, |offer| {
            refuse_tier_slots::<S>(offer, slots)?;
            tier_experts::<S>(offer, &inputs, &plan_levers, &levers, a.ctx, spark.as_ref())
        })?
    };
    refuse_tier_slots::<S>(chosen.place, slots)?;
    chosen.record().eprint();
    let place = chosen.place;
    // The pages the K/V levers plan by, on the placement's stage card: every plan below counts
    // them, and the ring's inputs read next take them too.
    room_pages(&mut inputs, &mut plan_levers, place, &levers)?;
    let pages = inputs.room_pages();
    // The plan's inputs on this placement where the seat streams, read again from the headers and
    // priced for the prompt group as `inputs` are (the ring's bytes join the group's reserve): the
    // stream's ring out of the expert budget. Whether the load keeps them is settled below.
    let mut prompt = PromptKeep {
        group: S::group(&levers),
        ring: S::ring(&levers, place),
    };
    let ring_of =
        |flags: &S::Flags, plan_levers: &PlanLevers, prompt: PromptKeep| -> Result<_, GateError> {
            if !prompt.ring || S::prefill_steps(flags) {
                return Ok(None);
            }
            let mut read = S::read(&split)?;
            S::configure_flags(&mut read, flags, prompt.group)?;
            let mut read = S::with_ring(read)?;
            room_pages(&mut read, &mut plan_levers.clone(), place, &levers)?;
            Ok(Some(read))
        };
    let mut ring_inputs = ring_of(&flags, &plan_levers, prompt)?;
    // The side model's seat before the plan, which holds its bytes when it sits on the stage card.
    let side_seat = side.as_ref().map(|s| s.seat(place)).transpose()?;
    let embedding = side_seat.as_ref().and_then(|s| s.reserve);
    // The stage card's first open (`Gpu::hold_card`), a stage of its own: a build whose kernels the
    // driver has not compiled for this card yet compiles them here, for tens of seconds, once.
    bloomery_gpu_gates::start::stage("card");
    if !a.plan_only {
        let stage = place.card_specs()?[0];
        bloomery_gpu::Gpu::hold_card(stage.name, stage.device)?;
    }
    // The lane's rate, taken before the plan reads the room (`lane_of`).
    bloomery_gpu_gates::start::stage("lane");
    let lane = if a.plan_only {
        None
    } else {
        Some(lane_at(place)?)
    };
    bloomery_gpu_gates::start::stage("plan");
    let tier_batch = S::tier_batch(place, &inputs)?;
    let mut machine = S::machine(
        place,
        tier_batch,
        S::draft_seat(place, spark.as_ref())?,
        inputs.model.layers,
    )?;
    if let Some(bytes) = block {
        workstation::reserve_block_draft(&mut machine, bytes)?;
    }
    beside::reserve_on(
        &mut machine,
        Beside {
            image: None,
            embedding,
        },
    );
    let n = NonZeroUsize::new(slots).ok_or("--parallel 0: the server serves no slot")?;
    let keeps = Keeps::of::<S>(&levers, place);
    let asking = Asking {
        ctx: a.ctx,
        slots,
        keeps,
    };
    // A reserve whose prompt calls the load would not run goes back to the experts, before any plan
    // that counts them ([`Tiered::narrower`]).
    let mut narrowed = None;
    loop {
        let reserved = ring_inputs.as_ref().unwrap_or(&inputs);
        let mut at = machine.clone();
        if ring_inputs.is_some() {
            workstation::reserve_stream_staging(&mut at, reserved.stream_slot);
        }
        let planned = || {
            let on = (&at, &plan_levers, n, place);
            let plan = plan_at::<S>(&split, asking, reserved, on, (&levers, &flags))
                .ok()?
                .plan;
            let pick = S::residency(&levers, &flags, place, &plan).ok().flatten();
            Some((plan, pick.is_some_and(|k| k.word != "off")))
        };
        let Some((next, why)) = S::narrower(&levers, prompt, reserved, planned)? else {
            break;
        };
        (prompt, narrowed) = (next, Some(why));
        inputs = S::read(&split)?;
        S::configure_flags(&mut inputs, &flags, prompt.group)?;
        inputs.set_room_pages(pages);
        ring_inputs = ring_of(&flags, &plan_levers, prompt)?;
    }
    if let Some(why) = narrowed {
        eprintln!("{why}");
    }
    // What a block draft takes from the model, stated once before anything else is seated: the card
    // experts and the context of the plan with it and of the one without. One the start found yields
    // here to a plan that does not hold it; one a flag named is refused by the plan below.
    if let Some(bytes) = block {
        let mut bare = S::read(&split)?;
        S::configure_undrafted(&mut bare, &flags, prompt.group)?;
        bare.set_room_pages(pages);
        let mut free = machine.clone();
        workstation::free_block_draft(&mut free);
        let run = (&levers, &flags);
        let with = plan_at::<S>(
            &split,
            asking,
            &inputs,
            (&machine, &plan_levers, n, place),
            run,
        )
        .map(|c| Cost::of(&c.plan, c.slot_ctx));
        match with {
            Err(e) if S::drop_unset_draft(&mut flags, &e) => {
                (block, inputs, machine) = (None, bare, free);
                ring_inputs = ring_of(&flags, &plan_levers, prompt)?;
            }
            // The refusal below counts the whole load; whether the draft is what does not fit is said here.
            Err(_) => {
                let on = (&free, &plan_levers, n, place);
                if plan_at::<S>(&split, asking, &bare, on, (&levers, &flags)).is_ok() {
                    eprintln!(
                        "draft: this load fits without the block draft (BLOOMERY_DRAFT=off), which takes {} card and {} \
                         host bytes of the plan refused next",
                        bytes.card + inputs.verify_reserve,
                        bytes.host
                    );
                }
            }
            Ok(with) => {
                let on = (&free, &plan_levers, n, place);
                let c = plan_at::<S>(&split, asking, &bare, on, (&levers, &flags))?;
                let without = Cost::of(&c.plan, c.slot_ctx);
                record::require(record::groups::tiered::DRAFT, "tiered::run");
                Record::new(&record::DRAFT_COST)
                    .u("card", bytes.card + inputs.verify_reserve)
                    .u("host", bytes.host)
                    .u("card_experts", with.card_experts)
                    .u("card_experts_without", without.card_experts)
                    .u("ctx", with.ctx)
                    .u("ctx_without", without.ctx)
                    .eprint();
            }
        }
    }
    // The encoder `--mmproj` names, or the `--hf` repo's projector, held against the text model's
    // width and vocabulary and seated for this placement, before anything is planned: its refusal
    // is read here by name, not as the plan's. The vocabulary is built here only for a start that
    // has an encoder.
    let image_facts = match S::vision(&flags) {
        Some(_) => Some(S::text_facts(&inputs)?),
        None => None,
    };
    let image_file = match (S::vision(&flags), image_facts.as_ref()) {
        // A projector nobody named is looked for only where a span's rows can enter.
        (Some(v), Some(facts)) => v.encoder_for(
            !S::prefill_steps(&flags),
            &path,
            facts.n_embd,
            S::PROJECTORS,
        )?,
        _ => None,
    };
    let early_vocab = if image_file.is_some() {
        bloomery_gpu_gates::start::stage("tokenizer");
        let tokenizer = match tokenizer.take() {
            Some(tokenizer) => tokenizer,
            None => Tokenizer::from_gguf(&path)?,
        };
        let vocab = vocab_of::<S>(tokenizer, &chat, unread.clone())?;
        bloomery_gpu_gates::start::stage("plan");
        Some(vocab)
    } else {
        None
    };
    let mut image = match (S::vision(&flags), image_facts) {
        (Some(v), Some(facts)) => {
            let token = |id: u32| {
                early_vocab
                    .as_ref()
                    .and_then(|vocab| vocab.tokenizer().text(id))
                    .map(str::to_owned)
            };
            let seat = vision_seat::open_seat(
                v,
                image_file.as_deref(),
                place,
                S::PROJECTORS,
                &facts,
                &token,
            )?;
            // A projector the `--hf` repo picked stays only where the plan gives the text model
            // the same experts and context with its reserve as without ([`vision_seat::kept`]).
            let cost = |o: Option<&Opened>| -> Result<Cost, GateError> {
                let mut m = machine.clone();
                beside::reserve_on(
                    &mut m,
                    Beside {
                        image: o.and_then(|o| o.seat.reserve),
                        embedding: None,
                    },
                );
                let on = (&m, &plan_levers, n, place);
                let chosen = plan_at::<S>(&split, asking, &inputs, on, (&levers, &flags))?;
                Ok(Cost::of(&chosen.plan, chosen.slot_ctx))
            };
            vision_seat::kept(seat, v, cost)?
        }
        _ => None,
    };
    beside::reserve_on(
        &mut machine,
        Beside {
            image: image.as_ref().and_then(|o| o.seat.reserve),
            embedding: None,
        },
    );
    // A folder's load reads its card's parts before its host set: the plan reserves the least of
    // those reads on the host, read from the plan at the least context a seat asks (the most
    // card tensors any context holds), so the NVMe expert tier's split leaves them room and the
    // load holds the plan's need. A plan the floor cannot make is refused by the choice below.
    #[cfg(feature = "checkpoint")]
    let part_reads = match &source {
        Some(source) => workstation::least_part_reads(|ctx| {
            let probe = inputs
                .plan_with_slots(&machine, ctx, &plan_levers, n)
                .ok()?;
            Some(super::folder::least_reads(&split, source, &probe, 0))
        })?,
        None => None,
    };
    #[cfg(not(feature = "checkpoint"))]
    let part_reads: Option<u64> = None;
    if let Some(reads) = part_reads {
        workstation::reserve_part_reads(&mut machine, reads);
    }
    // A load that streams pins the stream's lane staging for its life: its plan reserves it on
    // the host (`workstation::reserve_stream_staging`).
    let staged_of = |machine: &Machine, ring: &Option<PlanInputs<S::H>>| {
        ring.as_ref().map(|r| {
            let mut staged = machine.clone();
            workstation::reserve_stream_staging(&mut staged, r.stream_slot);
            staged
        })
    };
    let mut staged = staged_of(&machine, &ring_inputs);
    let set = levers.xstream().is_some();
    // `--parallel auto`'s count ([`AutoSlots::count`]) over the plans the load runs: the plain
    // plan and the staged plans chosen by the same stream and residency rules as the load. A body
    // that serves its tier card beside one sequence serves one slot there.
    let (slots, ctx) = match a.auto {
        None => (slots, a.ctx),
        Some(auto) if !S::TIER_SLOTS && !place.tier_cards().is_empty() => auto.one(&format!(
            "the {} body serves its expert tier card beside one sequence",
            S::FAMILY
        )),
        Some(auto) => auto.count::<PlaceError, _>(
            false,
            |set| {
                let one = (&machine, &plan_levers, NonZeroUsize::MIN, place);
                let ask = Asking {
                    ctx: set,
                    slots: 1,
                    keeps,
                };
                let chosen = plan_at::<S>(&split, ask, &inputs, one, (&levers, &flags))?;
                Ok((usize::try_from(chosen.slot_ctx)?, chosen.rule, ()))
            },
            |(), n, ctx| {
                let n = NonZeroUsize::new(n).ok_or("--parallel 0: the server serves no slot")?;
                let ctx = u64::try_from(ctx)?;
                let plain = inputs.plan_with_slots(&machine, ctx, &plan_levers, n)?;
                let Some((r, staged)) = ring_inputs.as_ref().zip(staged.as_ref()) else {
                    return Ok(true);
                };
                let staging = Some((
                    workstation::plan_streams(&plain),
                    || Ok(r.plan_with_slots(staged, ctx, &plan_levers, n)?),
                    || Ok(inputs.plan_with_slots(staged, ctx, &plan_levers, n)?),
                ));
                streamed(
                    set,
                    plain,
                    staging,
                    |p| S::residency(&levers, &flags, place, p),
                    |pick| pick.word == "off",
                )
                .map(|_| true)
            },
        )?,
    };
    let n = NonZeroUsize::new(slots).ok_or("--parallel 0: the server serves no slot")?;
    // The context, then the plan of every slot around it (`choose_ctx`, every seat's): a tier
    // card, a second card, a context the card cannot hold, a host room that cannot hold the host
    // experts and a budget that binds are refused here by name, before any load; the load plans
    // the same.
    let asking = Asking { ctx, slots, keeps };
    // The inputs of a plan with no draft. The pages `room_pages` found stand: the placement and the levers are the first plan's.
    let pages_found = (inputs.room_page, inputs.kv_host_page);
    let undrafted = |flags: &S::Flags| -> Result<PlanInputs<S::H>, GateError> {
        let mut bare = S::read(&split)?;
        S::configure_undrafted(&mut bare, flags, prompt.group)?;
        (bare.room_page, bare.kv_host_page) = pages_found;
        Ok(bare)
    };
    // A draft the unset word turned on yields to the load: where the plan with its reserve is refused, or holds the step and no
    // prompt pass that the plan without it holds, its reserve goes, from the ring's inputs and machine too, and the plan is
    // made again, once.
    // Then an encoder nobody named, for a load that has no pass ([`vision_seat::without_a_pass`]).
    let (mut yielded, mut blind) = (false, false);
    // The context of the plan a draft left no pass, for the plan without the draft where the larger context it chooses
    // leaves the pass none either.
    let (mut asking, mut passed_at) = (asking, None);
    // The levers the seat asked, for the line that says what a plan laid out whole gave up.
    let floored = plan_levers.clone();
    let (asked, ring, pick, walk) = loop {
        if std::mem::take(&mut yielded) {
            if block.take().is_some() {
                workstation::free_block_draft(&mut machine);
            }
            inputs = undrafted(&flags)?;
            ring_inputs = ring_of(&flags, &plan_levers, prompt)?;
            staged = staged_of(&machine, &ring_inputs);
        }
        if std::mem::take(&mut blind) {
            image = None;
            beside::free_image(&mut machine);
            staged = staged_of(&machine, &ring_inputs);
        }
        // The context a default that keeps nothing would take, for the line that says what gave way;
        // asked first, for the start screen notes the last context chosen.
        let on = (&machine, &plan_levers, n, place);
        let free = match (asking.ctx, asking.keeps) {
            (None, Some(_)) => {
                let bare = Asking {
                    keeps: None,
                    ..asking
                };
                plan_at::<S>(&split, bare, &inputs, on, (&levers, &flags))
                    .ok()
                    .map(|c| c.total)
            }
            _ => None,
        };
        let plain = match plan_at::<S>(&split, asking, &inputs, on, (&levers, &flags)) {
            Err(e) if S::drop_unset_draft(&mut flags, &e) => {
                yielded = true;
                continue;
            }
            r => r.map_err(|e| match S::ctx_note(&flags) {
                Some(note) => noting(e, note),
                None => e,
            })?,
        };
        // Where the seat streams, the ring's plan on the staged machine beside it, and the pick is
        // fitted to the plan the load runs. An unset `BLOOMERY_XSTREAM` keeps no ring where the plan
        // without it holds every expert on the card (the rule then ends at `off`: nothing to stream).
        // Where the plan cannot hold the ring, it counts no ring term and the load's stream rule admits
        // (the ring's start gives a ring no card bytes past the plan), so that plan keeps the staging on
        // the host.
        let staging = ring_inputs
            .as_ref()
            .zip(staged.as_ref())
            .map(|(r, staged)| {
                let on = (staged, &plan_levers, n, place);
                let run = (&levers, &flags);
                let split = &split;
                let inputs = &inputs;
                (
                    workstation::plan_streams(&plain.plan),
                    move || plan_at::<S>(split, asking, r, on, run),
                    move || plan_at::<S>(split, asking, inputs, on, run),
                )
            });
        let chosen = streamed(
            set,
            plain,
            staging,
            |p| S::residency(&levers, &flags, place, &p.plan),
            |pick| pick.word == "off",
        );
        let (asked, ring, pick) = match chosen {
            Err(e) if S::found_draft(&flags) && S::drop_unset_draft(&mut flags, &e) => {
                yielded = true;
                continue;
            }
            r => r?,
        };
        // The pick the load runs reads the host again: a plan it cannot grow under is laid out whole.
        let word = pick.as_ref().map_or("off", |pick| pick.word);
        if inputs.grows(&asked.plan, n, word).is_err() {
            plan_levers = plan_levers.whole();
            continue;
        }
        eprintln!("{}", asked.line());
        let fewest = asked.plan.n_l.iter().copied().filter(|&n| n > 0).min();
        let kept = (asked.total, fewest.unwrap_or(0));
        let on = (asked.plan.machine, &floored, n, place);
        let note = growth_note::<S>(&inputs, on, &asked, &flags, word)?;
        if let Some(note) = note.or_else(|| free.and_then(|free| gave_way(kept, free))) {
            eprintln!("{note}");
        }
        let slot_ctx = usize::try_from(asked.slot_ctx)?;
        S::check_ctx(&inputs, slot_ctx)?;
        // The prompt walk of a body that has a pass, at the context the step's plan chose: the run's
        // machine at the tier batch the seat names, its plan the run's at that context and slots. A
        // folder's part reads are a reserve this machine carries only for a seat that says its pass is
        // planned beside them ([`Tiered::PASS_BESIDE_PART_READS`]); any other seat's pass beside them is
        // refused by name. The stream's lane staging stays on it where the step's plan holds it, and
        // the pass plans on the ring's inputs where the load keeps the ring (`ring`).
        let on_staging = workstation::stages_stream(asked.plan.machine);
        let image_reserve = image.as_ref().and_then(|o| o.seat.reserve);
        let build = |tier_batch: Option<TierBatchBytes>| -> Result<Machine, GateError> {
            if source.is_some() && !S::PASS_BESIDE_PART_READS {
                return Err(format!(
                    "the {} seat's prompt pass is planned on a machine with no folder part reads",
                    S::FAMILY
                )
                .into());
            }
            let mut m = S::machine(
                place,
                tier_batch,
                S::draft_seat(place, spark.as_ref())?,
                inputs.model.layers,
            )?;
            if let Some(bytes) = block {
                workstation::reserve_block_draft(&mut m, bytes)?;
            }
            beside::reserve_on(
                &mut m,
                Beside {
                    image: image_reserve,
                    embedding,
                },
            );
            if let Some(reads) = part_reads {
                workstation::reserve_part_reads(&mut m, reads);
            }
            if let Some(r) = ring_inputs.as_ref().filter(|_| on_staging) {
                workstation::reserve_stream_staging(&mut m, r.stream_slot);
            }
            Ok(m)
        };
        let at = asked.slot_ctx;
        let laid = plan_levers.laid_as(&asked.plan);
        let attempt = |pass: &PlanInputs<S::H>, m: &Machine| -> Result<(), PlaceError> {
            pass.plan_with_slots(m, at, &laid, n).map(drop)
        };
        let kept = ring_inputs.as_ref().filter(|_| ring);
        let walk = match S::pass_plan(&mut flags, &inputs, kept, place, slot_ctx, &build, &attempt)
        {
            Err(e) if S::found_draft(&flags) && S::drop_unset_draft(&mut flags, &e) => {
                (yielded, passed_at) = (true, Some(slot_ctx * slots));
                continue;
            }
            r => r,
        };
        if !matches!(walk, Ok(None | Some(Walk::Pass(_))))
            && let Some(ctx) = passed_at.take()
        {
            asking.ctx = Some(ctx);
            continue;
        }
        let walk = walk?;
        if let (Some(Walk::Steps(why)), true) = (&walk, block.is_some() && S::found_draft(&flags)) {
            let bare = undrafted(&flags)?;
            let freed = |tier_batch| {
                let mut m = build(tier_batch)?;
                workstation::free_block_draft(&mut m);
                Ok(m)
            };
            let alone = S::pass_plan(&mut flags, &bare, None, place, slot_ctx, &freed, &attempt)?;
            let holds = matches!(alone, Some(Walk::Pass(_)));
            let why = format!("it holds no prompt pass ({why})");
            if holds && S::drop_unset_draft(&mut flags, &why) {
                (yielded, passed_at) = (true, Some(slot_ctx * slots));
                continue;
            }
        }
        // The draft went first: an image a load can take is worth more than a draft nobody named.
        if let (Some(Walk::Steps(why)), Some(v), Some(asks)) = (&walk, &image, S::vision(&flags))
            && !asks.named()?
        {
            vision_seat::without_a_pass(v, asks, why, &[])?;
            blind = true;
            continue;
        }
        break (asked, ring, pick, walk);
    };
    let at = asked.slot_ctx;
    let slot_ctx = usize::try_from(at)?;
    let walk_word = walk.as_ref().map(Walk::word);
    let (passed, stepped) = match walk {
        Some(Walk::Pass(p)) => {
            let PassPlan {
                inputs,
                machine,
                rows,
                wider,
            } = *p;
            (Some((inputs, machine, rows, wider)), None)
        }
        Some(Walk::Steps(why)) => {
            // An image's rows are staged in a pass: a load that takes images and steps its prompt would refuse each one at
            // its request.
            if let (Some(v), Some(asks)) = (&image, S::vision(&flags)) {
                let others: &[&str] = match (S::prefill_steps(&flags), block.is_some()) {
                    (true, _) => &["--prefill steps"],
                    (false, true) => &["the draft (BLOOMERY_DRAFT=off)", "context (--ctx-size)"],
                    (false, false) => &["context (--ctx-size)"],
                };
                vision_seat::without_a_pass(v, asks, &why, others)?;
            }
            (None, Some(why))
        }
        None => (None, None),
    };
    let plan = match &passed {
        Some((pass, on, ..)) => pass
            .plan_with_slots(on, at, &plan_levers.laid_as(&asked.plan), n)
            .map_err(|e| format!("--place {}: the prompt pass's plan: {e}", place.name()))?,
        None => asked.plan,
    };
    let pick = loaded_pick(pick, passed.is_some().then_some(&plan), || {
        S::residency(&levers, &flags, place, &plan)
    })?;
    if let Some(pick) = pick {
        record::require(record::groups::tiered::LEVER, "tiered::run");
        record::residency_lever(pick).eprint();
        if let Some(detail) = pick.why.detail() {
            eprintln!("{detail}");
        }
    }
    record::plan(place.name(), plan.machine, &plan).eprint();
    if let Some((pass, _, rows, wider)) = &passed {
        record::require(record::groups::tiered::PASS, "tiered::run");
        record::prompt_pass(*rows, (pass.prompt_reserve, reserve_room(&plan, 0)), *wider).eprint();
    }
    if let Some(why) = &stepped {
        eprintln!("prompt steps: {why}");
    }
    if let Some(v) = &image {
        vision_seat::seat_record(v).eprint();
    }
    let (residency, extra) = match pick {
        Some(pick) => S::settle(&plan, pick)?,
        None => (Residency::Off, 0),
    };
    let able = plan.kv_floor.is_some() && residency != Residency::Off;
    let giveback = match a.cache.giveback_set() {
        None if S::GIVES_BACK && able => bloomery_gpu::KvGiveback::Reset,
        None | Some(serve::cachepolicy::Giveback::Off) => bloomery_gpu::KvGiveback::Off,
        Some(serve::cachepolicy::Giveback::Reset) => {
            if !able {
                return Err(format!(
                    "--kv-giveback reset: the {} seat gives card experts back only on a placed \
                     load whose residency machine runs and that plans its experts at a K/V floor \
                     (kv_floor={:?}, residency={residency:?})",
                    S::FAMILY,
                    plan.kv_floor
                )
                .into());
            }
            bloomery_gpu::KvGiveback::Reset
        }
    };
    // The inputs that made `plan`: the pass's name the host bytes it stages.
    let made = passed.as_ref().map_or(&inputs, |(pass, ..)| pass);
    let cache_ram = S::cache_budget(&flags, a.cache.ram, &plan, extra, slot_ctx, made)?;
    need::print(&plan, extra, cache_ram, true)?;
    let pass = Pass::of(slots, S::one_pass(&flags)?);
    parallel_line(slots, slot_ctx, from, pass);
    if a.plan_only {
        // The records before the load are out; nothing was opened on a card.
        bloomery_gpu_gates::start::plan_exit();
    }
    bloomery_gpu_gates::start::plan_made()?;
    let model = model_props(&split, &inputs.model);
    // What a cache file of this seat belongs to, when the seat writes its cached state as bytes.
    let cache_identity = match S::CACHE_FORMAT {
        Some(format) => {
            let shards: Vec<PathBuf> = (0..split.shard_count())
                .filter_map(|i| split.shard_path(i).map(Path::to_path_buf))
                .collect();
            let identity = bloomery_gpu_gates::bind::cache_identity(
                S::FAMILY,
                &shards,
                &model,
                (inputs.spec.vocab as u64, slot_ctx as u64),
                format,
            )?;
            Some(match S::identity_word(&inputs) {
                Some(word) => identity.with_config(word),
                None => identity,
            })
        }
        None => None,
    };
    let props = EngineProps {
        cache_identity,
        model: Some(model),
        placement: placement_of(S::NAME, plan.machine, &plan),
        ..EngineProps::default()
    };
    let card = machine.cards[0].name.clone();
    let machine = plan.machine.clone();
    drop(plan);
    // A folder's header goes to the engine thread with its parts; a file's is reopened there.
    let folder = match source {
        Some(source) => Some(Folder {
            header: split,
            source,
        }),
        None => {
            drop(split);
            None
        }
    };
    bloomery_gpu_gates::start::stage("tokenizer");
    let vocab = match early_vocab {
        Some(vocab) => vocab,
        None => {
            let tokenizer = match tokenizer {
                Some(tokenizer) => tokenizer,
                None => Tokenizer::from_gguf(&path)?,
            };
            vocab_of::<S>(tokenizer, &chat, unread)?
        }
    };
    let open = Open {
        place,
        lane,
        ctx: slot_ctx,
        slots: n,
        pass,
        machine,
        path: path.clone(),
        plan: plan_levers,
        host: levers.host(),
        route: RouteDials::from_levers(&levers),
        reseat: levers.reseat(),
        pin_main: levers.pin_main(),
        group: prompt.group,
        room_pages: pages,
        residency,
        cache_ram,
        xstream: levers.xstream(),
        ring,
        folder,
        vision: image,
        draft,
        flags,
        giveback,
    };
    bloomery_gpu_gates::start::stage("open");
    let engine = SeatEngine::spawn(
        move || S::open(open),
        slot_ctx,
        vocab,
        card,
        props,
        cache_ram,
    )?;
    bloomery_gpu_gates::start::stage("bind");
    let side = side_seat::Side::start(side.zip(side_seat))?;
    let server = a.bind(engine, chat, &path, slots, &levers, side)?;
    let server = match think {
        Some(tags) => server.with_think_tags(tags),
        None => server,
    };
    let server = match prompt_rule {
        Some(rule) => server.with_prompt_rule(rule),
        None => server,
    };
    let listening = S::listening()
        .w("place", place.name())
        .u("ctx", slot_ctx)
        .u("slots", slots);
    match walk_word {
        Some(word) => listening.w("prompt", word),
        None => listening,
    }
    .w("addr", server.local_addr()?)
    .eprint();
    Ok(server.run())
}

/// The tags the server splits the reply on, from the format a model's description names: the
/// think span's, and the answer's section where the format has one.
pub fn think_tags_of(format: ReasoningFormat) -> ThinkTags {
    let (open, close) = format.think();
    ThinkTags {
        open,
        close,
        response: format
            .response()
            .map(|(open, close)| ResponseTags { open, close }),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use bloomery_gpu_gates::GateError;
    use model::arch::place_hybrid::CheckpointHost;
    use model::placement::workstation::{HostNeed, HostRead};
    use model::placement::{Host, HostGrow, HostTotals, Machine, ModelTensors, Node, Plan};
    use runtime::seqstate::Price;

    /// A model of no tensor.
    fn bare_model() -> ModelTensors {
        ModelTensors {
            tensors: Vec::new(),
            layers: 1,
            experts: 4,
            experts_used: 1,
            bf16_words: |_| false,
            dense_slab: None,
        }
    }

    /// A host with no card.
    fn bare_machine() -> Machine {
        Machine {
            cards: Vec::new(),
            tiers: Vec::new(),
            nodes: vec![Node {
                host: Host {
                    usable_bytes: 1 << 30,
                    reserves: Vec::new(),
                },
                unified: None,
            }],
        }
    }

    /// A plan of two card experts and one host expert, its host terms 0: no tensor is loaded.
    fn bare_plan<'a>(model: &'a ModelTensors, machine: &'a Machine) -> Plan<'a> {
        Plan {
            model,
            machine,
            ctx_max: 1024,
            rows: Vec::new(),
            cards: Vec::new(),
            host: HostTotals {
                expert_bytes: 0,
                experts: 1,
                nvme_expert_bytes: 0,
                nvme_arena_bytes: 0,
                arena_columns: 1,
                table_bytes: 0,
                shadow_bytes: 0,
                kv_host_bytes: 0,
                stage_kv_bytes: 0,
                prompt_bytes: 0,
                reserve_bytes: 0,
                row_reserve_bytes: 0,
                pool_card_bytes: 0,
                headroom_bytes: 1 << 30,
                room: None,
                grow: HostGrow::default(),
            },
            nvme_bytes: 0,
            n_l: vec![2],
            tier_n_l: Vec::new(),
            card_budget: model::placement::card_budget::CardBudget::default(),
            budget_from_pool: false,
            expert_rank: None,
            kv_floor: None,
            kv_host: bloomery_levers::KvHost::Off,
            card_experts_cap: None,
        }
    }

    /// A plan that reads experts from the drive takes no prompt cache by default, whatever the reading leaves
    /// past its need, and keeps one that is asked for; the same plan with every expert in RAM takes half of
    /// what is left. Mutant: `(0, 0)` for the plan's arena and paged bytes in [`super::budget_at`].
    #[test]
    fn a_plan_that_reads_experts_from_the_drive_keeps_no_cache_by_default() {
        const LEFT: u64 = 2 << 30;
        let (model, machine) = (bare_model(), bare_machine());
        let budget = |ram, (arena, paged)| {
            let mut plan = bare_plan(&model, &machine);
            plan.host.expert_bytes = 100 << 30;
            (plan.host.nvme_arena_bytes, plan.host.nvme_expert_bytes) = (arena, paged);
            let need = HostNeed::of(&plan, 0).bytes();
            super::budget_at(ram, (need + LEFT, HostRead::Given), &plan, (0, 0)).expect("a budget")
        };
        assert_eq!(budget(None, (0, 0)).ram, LEFT / 2);
        // With the tier's arena, and paged through the file's mapping, which has none.
        for split in [(4 << 30, 60 << 30), (0, 60 << 30)] {
            let none = budget(None, split);
            assert_eq!(none.ram, 0, "{split:?}");
            let line = none.line();
            let terms = format!(" tier={} paged={} ", split.0, split.1);
            assert!(line.contains(&terms) && line.contains(" why="), "{line}");
            assert_eq!(budget(Some(5 << 30), split).ram, 5 << 30, "{split:?}");
        }
    }

    /// The `cache` line prints the checkpoints a family's inputs count, of every sequence of the plan, and none
    /// for inputs that price none; the budget reads them once, inside the need. A plan other inputs made is
    /// refused by name. Mutant: [`super::points_counted`] as `Ok(0)`.
    #[test]
    fn the_cache_line_prints_the_checkpoints_the_inputs_count() {
        const LEFT: u64 = 2 << 30;
        const STAGING: u64 = 5;
        let (model, machine) = (bare_model(), bare_machine());
        let host = CheckpointHost {
            price: Price {
                point_bytes: 1_000,
                every: 16_384,
            },
            past: 81_920,
        };
        let mut plan = bare_plan(&model, &machine);
        let points = host
            .bytes(plan.ctx_max, NonZeroUsize::new(3).expect("three"))
            .expect("three sequences' ledgers");
        plan.host.prompt_bytes = STAGING + points;
        let counted = super::points_counted(&plan, (Some(host), STAGING)).expect("whole ledgers");
        assert_eq!(counted, points);
        let reading = (HostNeed::of(&plan, 0).bytes() + LEFT, HostRead::Given);
        let cache = super::budget_at(None, reading, &plan, (0, counted)).expect("a budget");
        let line = cache.line();
        assert!(line.ends_with(&format!(" checkpoints={points}")), "{line}");
        assert_eq!(cache.ram, LEFT / 2);
        assert_eq!(
            super::points_counted(&plan, (None, STAGING)).expect("none"),
            0
        );
        for other in [STAGING + 1, STAGING + points, STAGING + points + 1] {
            let e = super::points_counted(&plan, (Some(host), other)).expect_err("other inputs");
            assert!(e.to_string().contains("other inputs made the plan"), "{e}");
        }
    }

    /// The fixed-context count holds the staging of an unset stream as the final load does.
    /// The plain eight-slot plan fits, both staged seven-slot plans refuse, and six fits only
    /// without the ring. A set stream needs its ring; an off residency needs no staging.
    #[test]
    fn auto_slots_hold_default_stream_staging() {
        use bloomery_gpu_gates::bind::AutoSlots;
        use model::arch::place_hybrid::PlaceError;
        use model::placement::PlacementError;
        use model::placement::ctx_ask::Rule;

        let plan = |n: usize, ctx: usize, reserve: usize| -> Result<usize, GateError> {
            let need = n * ctx + reserve;
            if need > 8192 {
                return Err(PlacementError::DraftHostRoom {
                    room: 8192,
                    draft: u64::try_from(need)?,
                }
                .into());
            }
            Ok(n)
        };
        let select = |set, off, staging: bool, n, ctx| {
            super::streamed(
                set,
                plan(n, ctx, 0)?,
                staging.then_some((true, || plan(n, ctx, 2560), || plan(n, ctx, 2048))),
                |_| Ok(Some(off)),
                |off| *off,
            )
        };
        assert!(plan(8, 1024, 0).is_ok(), "the plain maximum fits");
        assert!(plan(7, 1024, 2560).is_err(), "staging and ring exceed room");
        assert!(plan(7, 1024, 2048).is_err(), "staging alone exceeds room");
        assert_eq!(
            select(false, false, true, 6, 1024).unwrap(),
            (6, false, Some(false)),
            "the smaller staged plan fits without its ring"
        );
        for (set, off, staging, expected) in [
            (false, false, true, 6),
            (true, false, true, 5),
            (false, true, true, 8),
            (false, false, false, 8),
        ] {
            let chosen = AutoSlots {
                slot_ctx: Some(1024),
            }
            .count::<PlaceError, _>(
                false,
                |_| Ok((1024, Rule::Set, ())),
                |(), n, ctx| select(set, off, staging, n, ctx).map(|_| true),
            )
            .unwrap();
            assert_eq!(
                chosen,
                (expected, Some(expected * 1024)),
                "the count follows the selected load: set={set} off={off} staging={staging}"
            );
            select(set, off, staging, chosen.0, 1024).expect("the final load fits");
        }
    }

    /// Auto's one-slot probe resolves to a churn pool, but the selected larger load resolves
    /// to off. Only the selected residency reaches the record reader.
    #[test]
    fn auto_slots_report_only_the_selected_residency() {
        use std::cell::RefCell;

        use bloomery_gpu_gates::bind::AutoSlots;
        use bloomery_gpu_gates::record::{self, Log};
        use bloomery_levers::{Levers, ResidencyWhy, UnhostedPool};
        use model::arch::place_hybrid::PlaceError;
        use model::placement::ctx_ask::Rule;

        thread_local! {
            static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        }
        record::tee(|line| LINES.with_borrow_mut(|lines| lines.push(line.to_owned())));
        let levers = Levers::from_env().unwrap();
        assert!(levers.residency().is_none(), "the test asks the unset rule");
        // Only the residency's occupancy and host-room inputs matter.
        let (model, machine) = (bare_model(), bare_machine());
        let plan = bare_plan(&model, &machine);
        // The word chosen on two card experts a layer is `off` on a load whose prompt pass leaves
        // one; a load without a pass keeps it, one whose pass leaves the slots keeps it though the
        // host has no room for its pool, and an `off` is not asked again. Mutant: the word resolved
        // again on every pass's plan (the pool case turns `off`).
        let at = |card_experts, headroom_bytes| {
            let mut plan = plan.clone();
            plan.n_l[0] = card_experts;
            plan.host.headroom_bytes = headroom_bytes;
            plan
        };
        let on = |plan: &model::placement::Plan<'_>| {
            super::residency_pick(
                &levers,
                super::Place::A,
                plan,
                (false, bloomery_levers::RESIDENCY_SERVING),
                UnhostedPool::NotCarried,
            )
            .map(Some)
        };
        const ROOM: i128 = 1 << 30;
        let word = |chosen, passed, plan: &model::placement::Plan<'_>| {
            let chosen = on(&at(chosen, ROOM)).unwrap();
            super::loaded_pick(chosen, bool::then_some(passed, plan), || on(plan))
                .unwrap()
                .map(|pick| (pick.word, pick.why))
        };
        let no_room = Some(("off", ResidencyWhy::NoRoom { fewest: 1 }));
        let kept = Some(("mid-p0-s1", ResidencyWhy::Place));
        assert_eq!(word(2, true, &at(1, ROOM)), no_room);
        assert_eq!(word(2, false, &at(1, ROOM)), kept);
        assert_eq!(word(1, true, &at(2, ROOM)), no_room);
        let poor = at(2, -1);
        assert_eq!(on(&poor).unwrap().map(|p| p.word), Some("off"));
        assert_eq!(word(2, true, &poor), kept);
        let select = |n| {
            let mut plan = plan.clone();
            plan.n_l[0] = if n == 1 { 2 } else { 1 };
            super::streamed(
                false,
                plan.clone(),
                Some((true, || Ok(plan.clone()), || Ok(plan.clone()))),
                |p| {
                    super::residency_pick(
                        &levers,
                        super::Place::A,
                        p,
                        (false, bloomery_levers::RESIDENCY_SERVING),
                        UnhostedPool::NotCarried,
                    )
                    .map(Some)
                },
                |pick| pick.word == "off",
            )
        };
        assert_eq!(select(1).unwrap().2.unwrap().word, "mid-p0-s1");
        let chosen = AutoSlots {
            slot_ctx: Some(1024),
        }
        .count::<PlaceError, _>(
            false,
            |_| Ok((1024, Rule::Set, ())),
            |(), n, _| select(n).map(|_| true),
        )
        .unwrap();
        assert_eq!(chosen, (8, Some(8192)));
        let (_, ring, pick) = select(chosen.0).unwrap();
        assert!(!ring, "off loads without the stream ring");
        record::residency_lever(pick.unwrap()).eprint();
        let lines = LINES.with_borrow(|lines| lines.join("\n"));
        let records = Log::of(&lines, &[&record::RESIDENCY_LEVER])
            .all(&record::RESIDENCY_LEVER)
            .unwrap();
        assert_eq!(
            records.len(),
            1,
            "only the selected load is reported: {lines}"
        );
        assert_eq!(records[0].word("residency").unwrap(), "off");
    }

    /// The note names both contexts and the experts kept, and is absent where keeping them cost no
    /// context. Mutant: `>=` in [`super::gave_way`] prints it for one context.
    #[test]
    fn a_default_that_stops_for_experts_says_what_gave_way() {
        let note = super::gave_way((32_768, 13), 196_608).expect("context gave way");
        for part in [
            "at least 13 experts",
            "at 32768",
            "--ctx-size N",
            "at 196608",
        ] {
            assert!(note.contains(part), "{part}: {note}");
        }
        assert_eq!(super::gave_way((262_144, 40), 262_144), None);
    }

    /// A streaming seat's refused staged plans under an unset lever load the plain plan where its
    /// residency pick is `off` (a plain plan of no card expert streams nothing), with that one
    /// pick; a pick that streams keeps the refusal, as does a set lever. A staged plan whose pick
    /// is `off` loads the plain plan. FAIL-first: the refusal returned before the pick, and a
    /// fitting plain plan of no card expert did not load.
    #[test]
    fn a_plain_plan_that_streams_nothing_loads_past_refused_staging() {
        let refused = || Err::<Option<(u8, bool)>, GateError>("the host room".into());
        let off = |w: &&str| *w == "off";
        let picks = |w: &'static str| move |_: &u8| Ok(Some(w));
        assert_eq!(
            super::picked(refused(), false, 1, picks("off"), off).unwrap(),
            (1, false, Some("off"))
        );
        let e = super::picked(refused(), false, 1, picks("mid"), off).expect_err("streams");
        assert!(e.to_string().contains("the host room"), "{e}");
        assert!(super::picked(refused(), true, 1, picks("off"), off).is_err());
        assert_eq!(
            super::picked(Ok(Some((2, true))), false, 1, picks("mid"), off).unwrap(),
            (2, true, Some("mid"))
        );
        assert_eq!(
            super::picked(Ok(Some((2, true))), false, 1, picks("off"), off).unwrap(),
            (1, false, Some("off"))
        );
        assert_eq!(
            super::picked(Ok(None), false, 1, picks("mid"), off).unwrap(),
            (1, false, Some("mid"))
        );
    }

    /// A streaming seat whose ring does not fit under an unset lever plans without it on the
    /// staged machine, and that plan's refusal is the seat's; where the plain plan hosts no
    /// expert, nothing streams and the seat loads the plain plan. FAIL-first: the second refusal
    /// was dropped and the seat loaded the plain plan, which holds no staging (`None`); then a
    /// plain plan that hosts no expert was refused by the staged plans' room.
    #[test]
    fn a_refused_plan_without_the_ring_is_the_seats_refusal() {
        let refused = || Err::<u8, GateError>("the host room".into());
        let e = super::ringed(false, true, refused, refused).expect_err("the refusal");
        assert!(e.to_string().contains("the host room"), "{e}");
        assert_eq!(
            super::ringed(false, true, refused, || Ok(1)).unwrap(),
            Some((1, false))
        );
        assert!(
            super::ringed(true, true, refused, || Ok(1)).is_err(),
            "a set lever's refusal"
        );
        assert_eq!(
            super::ringed(false, false, || Ok(2), || Ok(1)).unwrap(),
            None
        );
        assert_eq!(
            super::ringed(false, false, refused, refused).unwrap(),
            None,
            "a plain plan that hosts no expert streams nothing"
        );
    }
}
