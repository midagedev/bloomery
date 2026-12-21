//! `bloomery-serve --model nemotron` — the llama-server-compatible HTTP API on
//! the nemotron engine, serving `nemotron_h` and `nemotron_h_moe` files with
//! one sequence: a Nemotron 3 Nano file (Mamba-2, attention and squared-ReLU
//! MLP layers, dense) or a Nemotron 3.5 Bolt file (Mamba-2, attention and
//! latent MoE layers), the whole model on one card, each opened as its gate
//! opens it (`NemotronHModel::open` as `gate_nemotron_e2e` opens the Nano,
//! `NemotronHMoeModel::open` as `gate_nemotron_h_moe_e2e` opens the Bolt; the
//! step captured in graph mode). The file's architecture picks the body once,
//! at `run`; everything else is one path over both.
//!
//!     bloomery-serve --model nemotron [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host 127.0.0.1] [--port 8080] [--ctx C] [--alias NAME]
//!                    [--chat-template-file PATH] [--place W] [--plan]
//!                    [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache]
//!                    [--checkpoint-budget SIZE] [--api-key KEY] [--api-key-file FNAME]
//!
//! The server takes `-m`/`--hf` out before this seat parses (its module
//! doc); `--ctx-size` and `-c` are `--ctx` under llama-server's spellings. The
//! model's first shard gives the vocabulary, `tokenizer.chat_template` the chat
//! template (`--chat-template-file` replaces it) and `general.name` the alias
//! (`--alias` replaces it; `nemotron` for a file that names none). Sampling is
//! the sampler crate's chain with no repetition penalty, `temperature <= 0`
//! the engine's argmax. Any other flag is refused as an unknown argument.
//!
//! Three facts of the architecture set this seat's shape, and nothing else
//! does:
//!
//! - The body holds one sequence: its attention layers' K and V planes of one
//!   context and its Mamba-2 layers' scan state and conv ring (a Bolt file's
//!   latent MoE layers hold nothing). It has no slot rows, so `--parallel`
//!   above 1 is refused by name before any plan.
//! - The prompt path is the body's batched one (`GpuModel::prefill`, passes
//!   of many rows); one id is a step.
//! - A Mamba-2 state cannot step back, so the body keeps its history in checkpoints: a copy of
//!   every Mamba-2 layer's scan state and conv ring in host memory (`checkpoint::Checkpoints`,
//!   the one owner every hybrid family takes its points from). A prompt call takes one at each
//!   of its marks: its end, every 16384 positions inside it, and the message starts the server
//!   cuts it at ([`Seat::splits`]: the server hands the seat the call's first message start and
//!   its last three, which for a ChatML prompt are the generation header it ends on, that no
//!   cut keeps, and the two messages before it; the call's runs keep at least [`CUT_RUN`] ids
//!   either side, so a run is the pass the uncut call runs). A request keeps the prefix it shares with what
//!   the slot holds as far as the whole held sequence, or the nearest checkpoint at or below
//!   the shared prefix, and feeds the rest; with none below it the slot is reset and the
//!   prompt fed again. The K/V planes are by position and are not copied. The checkpoints pin
//!   host memory the plan reserves at the slot's context (`Price::budget`; `--checkpoint-budget`
//!   sets the bytes a sequence may pin), and the seat runs no prompt cache: a snapshot and a
//!   resume are refused by name.
//!
//! `--place W` is the shared placement word (`generate::Place`): `a` (the
//! largest visible card), `gate`, or one card of the census by name or
//! ordinal. Unset, the common rule every serving seat takes decides
//! (`Place::choose_untiered`: the body serves no tier card), on one census
//! reading. A placement of more than one card or with a tier card is refused
//! before any load by the plan's own refusal (`PlaceError`).
//!
//! A Bolt file the card cannot hold whole (the whole-card plan refused at the
//! least context a seat asks, [`SEAT_STEPS`]) loads placed: the plan keeps the
//! routed experts the card's room holds resident and puts the rest on the
//! host tier (`Experts::Placed` over `Place::machine_placed`; the host set is
//! read in and locked as the host levers say), the prompt runs in passes of
//! up to the host union's columns through the tier's batch port, and the
//! card's room is the plan's, `BLOOMERY_CARD_BUDGET` included.
//! A file the card holds whole loads whole, as before.
//!
//! A model path that is a directory is a checkpoint folder of a Bolt-family
//! model (Nemotron 3.5 Lightning's ModelOpt NVFP4/FP8 checkpoint), served as
//! stored (`folder::open`, no prepare step): its located header takes the
//! first shard's place in every rule and plan, its tokenizer is the
//! vocabulary and its `chat_template.jinja` the template. A folder has no
//! whole-card open: it always loads placed, the engine reading its card
//! tensors through the folder's parts ([`Model`]) and its host experts where
//! the folder stores them, and a card that holds every expert is the folder's
//! whole-card load. A folder of any other architecture is refused by name.
//!
//! `--ctx` is the one slot's context (`--ctx 0` is refused). The context
//! comes first and the plan fills the machine around it
//! (`generate::choose_ctx`, every seat's): a set value past the file's trained
//! context stops by name, and one the card cannot hold stops with the largest
//! it would hold. Unset, the slot asks the trained context and, where the card
//! cannot hold the stores and the resident bytes there, the largest context
//! under it that it holds.
//!
//! `--embd-model` is taken before this seat parses. The side model is seated
//! before the plan, and the plan's stage card holds its bytes
//! (`beside::reserve_on`, the reserve every seat counts). It loads after the
//! chat model, and the server answers its embeddings routes from it.
//!
//! The records on stderr, in order: `place unset` (word and why), the
//! `embedding_seat` record when one is named, one `ctx` line
//! (`placement::ctx_ask::Chosen::line`, plus the stage card's reserve note
//! when it holds the embedding model), the `plan` record (its `ctx_max` the
//! slot's), the `parallel` line (`rule=slots slots=1 slot_ctx=C total=C
//! from=<word> pass=one`); then the `load` record (architecture, resident
//! bytes, the slot's context, slots, layers, the step graph's nodes,
//! `BLOOMERY_PIN_MAIN`'s ask (`pin_main`) and whether the engine thread's
//! pin took (`pinned`), and the load's wall), on a placed load whose plan
//! paged routed experts the
//! `nvtier` record (the arena's budget, the paged bytes and its counters),
//! at load and again after each prompt call, and, once the port is bound,
//! the `listening` record (`record::BLOOMERY_SERVE_NEMOTRON`). `--plan` ends
//! the process after the `parallel` line, nothing loaded. An engine error ends
//! the process with the crash block and exit code 70, as every seat's.
//!
//! The levers this seat acts on ([`ACTS_ON`]) are parsed once, at `main`
//! (`bloomery_levers::at_main`), which refuses by name a lever set outside
//! them: the plan's card budget, the start screen, how a structured-output
//! request's fixed runs are fed, a placed load's page-cache drops
//! (`BLOOMERY_CARD_DONTNEED`), the engine thread's pin (`BLOOMERY_PIN_MAIN`:
//! the thread the seat opens and steps on, which a placed load's host legs and
//! the load's own reads call the pool from, is pinned to the dispatcher's cpu
//! slot first) and the host set's load a placed Bolt
//! load reads. The seat sits behind
//! the `deepseek41` feature: the server surface it binds through (`bind`, the
//! `serve` and `sampler` crates) is scoped to it; it runs no V4.1 code.

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use app::arch::cut_checkpointed;
use bloomery_gpu::arch::hybrid::Scans;
use bloomery_gpu::checkpoint::{self, Marked, prompt_marked};
use bloomery_gpu::folder::Model;
use bloomery_gpu::host::served::{TierBody, prompt_pass};
use bloomery_gpu::model::{ChainBody, Rollback, Slots, StepMode};
use bloomery_gpu::{Gpu, GpuError, GpuModel, NemotronHModel, NemotronHMoeModel};
use bloomery_gpu_gates::beside::{self, Beside};
use bloomery_gpu_gates::bind::{
    AutoSlots, ChatSurface, Pass, Seat, SeatEngine, SeatFlags, Vocab, arm_screen, model_props,
    note_line, parallel_line, placement_of, slots_given,
};
use bloomery_gpu_gates::generate::{Place, SEAT_STEPS, choose_ctx};
use bloomery_gpu_gates::need;
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::residency38::{Seqs, check_reserve, reserve_checkpoints};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::{GateError, gpu_census, model_file, ref_model_path};
use bloomery_levers::HostCfg;
use gguf::Split;
use model::arch::Arch;
use model::arch::nemotron_h::place as nemotron_place;
use model::arch::nemotron_h_moe::place::{self as moe_place, Experts, PlaceError, PlanInputs};
use model::placement::ctx_ask::{DEFAULT_SLOTS, probe_of};
use model::placement::workstation::{self, DeviceId};
use model::placement::{Machine, PlanLevers};
use runtime::seqstate::Price;
use serve::{CacheNote, EngineProps, Saved, ServeError};
use tokenizer::Tokenizer;

// The engine thread's pin, the seats' one owner, by path: this seat's open
// runs on the `engine` thread `SeatEngine::spawn` starts, and pins it first
// ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

use super::folder;

const NAME: &str = "bloomery-serve-nemotron";

const USAGE: &str = "usage: bloomery-serve --model nemotron [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--parallel N|auto] [--slot-ctx S] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] \
                     [--checkpoint-budget SIZE] [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget, the start screen, how a
/// structured-output request's fixed runs are fed, the engine thread's pin
/// ([`pin::engine`]) and the host set's load a placed Bolt load reads (a
/// whole-card load takes none).
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_POPULATE,
    bloomery_levers::HOST_LOCK,
    bloomery_levers::CARD_DONTNEED,
];

/// Why the seat takes no sequence state: it runs no prompt cache.
const NO_CACHE: &str = "the nemotron seat runs no prompt cache";

/// The fewest ids a cut prompt call's run keeps on either side of a cut: the Bolt's passes run a
/// GEMM past [`moe_place::COLS`] rows and the multi-column gemv at or below, so a run of fewer is
/// another arithmetic than the uncut call's rows ([`prompt_cuts`]).
const CUT_RUN: usize = moe_place::COLS + 1;

/// Where the seat's model is read from, decided once by the path: a directory is a checkpoint
/// folder, anything else a GGUF file. Each is opened on the main thread for its header, which the
/// plan is made from.
enum Weights {
    /// A checkpoint folder: its located header, tokenizer and part source (boxed: the tokenizer
    /// outweighs a header).
    Folder(Box<folder::Opened>),
    /// A GGUF file's header; the engine thread opens the file again.
    File(Split),
}

/// The model's open on the engine thread ([`Weights::hand_over`]).
type OpenModel = Box<dyn FnOnce() -> Result<Model, GateError> + Send>;

impl Weights {
    /// The weights at `path`: the checkpoint folder a directory is (held to this family's
    /// architecture), or the GGUF file.
    fn open(path: &Path) -> Result<Weights, GateError> {
        if path.is_dir() {
            let f = folder::open(path, refset::arch::nemotron_h_moe::ARCH)?;
            return Ok(Weights::Folder(Box::new(f)));
        }
        Ok(Weights::File(model_file::header(path)?))
    }

    /// The header the plan is made from: a split's first shard's, a folder's located header.
    fn header(&self) -> &Split {
        match self {
            Weights::Folder(f) => &f.header,
            Weights::File(header) => header,
        }
    }

    /// Whether the weights load only through a plan: a checkpoint folder has no whole-card open.
    fn is_folder(&self) -> bool {
        matches!(self, Weights::Folder(_))
    }

    /// The tokenizer the vocabulary is built from at `path`, and the model's open on the engine
    /// thread: a folder's header and part source go with it, a file is opened again there.
    fn hand_over(self, path: &Path) -> Result<(Tokenizer, OpenModel), GateError> {
        match self {
            Weights::Folder(f) => {
                let folder::Opened {
                    header,
                    tokenizer,
                    source,
                } = *f;
                let open: OpenModel = Box::new(move || folder::model(header, source));
                Ok((tokenizer, open))
            }
            Weights::File(header) => {
                drop(header);
                let tokenizer = Tokenizer::from_gguf(path)?;
                let file = path.to_path_buf();
                let open: OpenModel = Box::new(move || -> Result<Model, GateError> {
                    Ok(model_file::header(&file)?.into())
                });
                Ok((tokenizer, open))
            }
        }
    }
}

/// What the engine thread opens the seat with.
struct OpenSeat {
    /// The planned card, by name and device: the open takes the device the
    /// plan resolved.
    card: String,
    device: Option<DeviceId>,
    /// The model's open ([`Weights::hand_over`]).
    model: OpenModel,
    /// The slot's positions the K/V planes are sized for.
    ctx: usize,
    /// Resident sequences planned and allocated on the card.
    slots: NonZeroUsize,
    /// `BLOOMERY_PIN_MAIN`'s ask: the engine thread this open runs on is
    /// pinned to the pool's dispatcher slot under it ([`pin::engine`]).
    pin_main: bool,
    /// What the plan's machine reserved a point of the body's checkpoints at: the body's own
    /// sequence is held to it ([`Nemotron::open`]).
    price: Price,
}

/// What a placed Bolt load is opened from on the engine thread: the plan's
/// inputs, machine and levers, which make the plan again at the slot's
/// context (the plan borrows them, so the seat's own is dropped before the
/// spawn), and the host set's load.
struct PlacedSeat {
    inputs: PlanInputs,
    machine: Machine,
    levers: PlanLevers,
    host: HostCfg,
    slots: NonZeroUsize,
}

impl PlacedSeat {
    /// The placed load of `file`, a split or a checkpoint folder, at `ctx` positions (the plan
    /// the seat printed, made again here).
    fn open(self, file: Model, ctx: usize) -> Result<NemotronHMoeModel, GpuError> {
        let plan = self
            .inputs
            .plan_with_slots(
                &self.machine,
                u64::try_from(ctx).unwrap_or(u64::MAX),
                &self.levers,
                Experts::Placed,
                self.slots,
            )
            .map_err(|e| GpuError::plan("the nemotron seat's placed load", e))?;
        NemotronHMoeModel::open_placed(file, &plan, 0, self.host)
    }
}

/// The model on the engine thread: either family's body, the seat's one path
/// over both, with the body's prompt path.
struct Nemotron<B: ChainBody> {
    m: GpuModel<B>,
    prefill: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
}

/// The Nano's prompt call: the batched [`GpuModel::prefill`] (passes of many rows) for several
/// ids, a step for one, cut at the body's checkpoints ([`prompt_marked`]).
fn prefill_nano(m: &mut NemotronHModel, ids: &[u32]) -> Result<u32, GpuError> {
    prompt_marked(m, ids, |m, run| {
        if run.len() > 1 {
            m.prefill(run)
        } else {
            m.step(run)
        }
    })
}

/// The Bolt's prompt call, the Nano's split: several ids the batched
/// [`GpuModel::prefill`], one id a step, cut at the body's checkpoints ([`prompt_marked`]), as
/// one prompt call of the host tier ([`prompt_pass`]: a placed load's passes run through the
/// tier's batch port; a whole-card load has no tier and the call adds nothing).
fn prefill_bolt(m: &mut NemotronHMoeModel, ids: &[u32]) -> Result<u32, GpuError> {
    let next = prompt_pass(m, |m| {
        prompt_marked(m, ids, |m, run| {
            if run.len() > 1 {
                m.prefill(run)
            } else {
                m.step(run)
            }
        })
    })?;
    print_nvtier(m)?;
    Ok(next)
}

/// The load's cumulative `nvtier` record on stderr, on a placed load whose
/// plan paged routed experts; nothing on any other load.
fn print_nvtier(m: &NemotronHMoeModel) -> Result<(), GpuError> {
    record::host_tier::eprint_nvtier(m.body(NAME)?.placed().and_then(|p| p.hybrid().nvme_tier()));
    Ok(())
}

/// The split a whole-card load opens: a checkpoint folder has no whole-card open, its card
/// tensors come through a plan's load, which the seat always makes for one.
fn whole_card_file(model: Model) -> Result<Split, GpuError> {
    match model {
        Model::Split(file) => Ok(file),
        Model::Folder(_) => Err(GpuError::shape(
            "the nemotron seat's whole-card load",
            "a checkpoint folder loads through a plan",
        )),
    }
}

impl<B: ChainBody + Scans + Slots<Seq: 'static> + 'static> Nemotron<B> {
    /// The model `a.model` opens (the file, or the folder the seat opened), built by
    /// `open` (the family's `GpuModel::open` on the planned card, or a placed load, which opens
    /// the card its plan names) and carrying its prompt path `prefill`,
    /// in graph mode with its step captured, the `load` record on stderr
    /// naming the body's architecture, on the calling thread, pinned to the
    /// dispatcher's cpu slot when asked ([`pin::engine`]: a placed load's host legs and the
    /// load's own reads call the pool from this thread).
    fn open(
        a: OpenSeat,
        open: impl FnOnce(Model) -> Result<GpuModel<B>, GpuError>,
        prefill: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
    ) -> Result<Nemotron<B>, GateError> {
        let pinned = pin::engine(a.pin_main);
        let t = Instant::now();
        let model = (a.model)()?;
        let opened = t.elapsed();
        let mut m = open(model)?;
        let made = m.body(NAME)?.checkpoints_of().bytes();
        if made != a.price.point_bytes {
            return Err(format!(
                "the body's checkpoint copies {made} B of stores; the plan's machine priced \
                 {} B a point",
                a.price.point_bytes
            )
            .into());
        }
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        if a.slots.get() > 1 {
            m.add_slots(a.slots.get())?;
        }
        let ctx = m.ctx_max();
        let total = t.elapsed();
        Record::new(&record::LOAD_NEMOTRON)
            .w("arch", B::arch().name())
            .u("resident_bytes", m.resident_bytes())
            .u("ctx", ctx)
            .u("slots", m.slots())
            .u("layers", m.layers().len())
            .u("graph_nodes", nodes)
            .w("pin_main", if a.pin_main { "on" } else { "off" })
            .w("pinned", pinned)
            .f("load_s", total.as_secs_f64())
            .eprint();
        record::eprint_load_phases(&m, total, opened);
        Ok(Nemotron { m, prefill })
    }
}

impl<B: Marked + Rollback + Scans + Slots<Seq: 'static> + 'static> Seat for Nemotron<B> {
    fn pos(&self) -> usize {
        self.m.pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.m.ctx_max()
    }

    fn slots(&self) -> usize {
        self.m.slots()
    }

    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        Ok(self.m.select_slot(slot)?)
    }

    /// The body's prompt path, the `prefill` its `open` chose: the call's checkpoints taken at
    /// its marks.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        Ok((self.prefill)(&mut self.m, ids)?)
    }

    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        Ok(self.m.step(&[last])?)
    }

    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        Ok(self.m.logits_into(row)?)
    }

    /// The model's reset ([`bloomery_gpu::GpuModel::reset`]): the scan state
    /// and the conv rings back to zero, the position to 0, no checkpoint held.
    fn reset(&mut self) -> Result<(), GateError> {
        Ok(self.m.reset()?)
    }

    /// The model's cut to a position [`Seat::keep`] granted: nothing at the position it stands
    /// at, the empty model at 0, else the checkpoint there ([`cut_checkpointed`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        Ok(cut_checkpointed(&mut self.m, pos)?)
    }

    /// The longest prefix of at most `n` positions a cut keeps: the whole held sequence when `n`
    /// reaches it, else the nearest checkpoint at or below `n`, else nothing (the slot is reset
    /// and the prompt fed again). The sentence that kept less is the ledger's own.
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        let held = self.m.pos();
        let body = match self.m.body(NAME) {
            Ok(body) => body,
            Err(e) => return (0, Some(e.to_string())),
        };
        let kept = body
            .checkpoints_of()
            .kept(u32::try_from(n).unwrap_or(u32::MAX), held);
        let at = kept.at as usize;
        (at, (at < n.min(held as usize)).then(|| kept.to_string()))
    }

    /// The call's cuts ([`prompt_cuts`]): the message starts the server marked (the call's first
    /// and its last three), so a conversation resumed from the last message's turn or from the
    /// one before it restarts from that message's start.
    fn splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
        prompt_cuts(first, end, marks)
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

/// The cuts of a prompt call of the positions `first..end`: the message starts (`marks`) inside
/// the call where both runs keep at least [`CUT_RUN`] ids, so each run is a pass of the arithmetic
/// the uncut call's rows run, and each cut ends a prompt call that takes a checkpoint at its end.
fn prompt_cuts(first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut last = first;
    for &mark in marks {
        if mark >= last + CUT_RUN && mark + CUT_RUN <= end {
            cuts.push(mark);
            last = mark;
        }
    }
    cuts
}

/// The levers (unless `read_levers` is false) and flags [`run`] reads first, checked before the
/// model is fetched ([`bloomery_gpu_gates::bind::check_seat`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<bloomery_gpu_gates::bind::CheckedSeat<SeatFlags>, GateError> {
    bloomery_gpu_gates::bind::check_seat(read_levers.then_some(ACTS_ON), args, |args, _| {
        let a = SeatFlags::parse(args, USAGE, |_, _| Ok(false))?;
        if let Some(place) = a.place {
            place.serves("nemotron", 0)?;
        }
        Ok(a)
    })
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    record::at_main_with_flags(NAME, record::BLOOMERY_SERVE_NEMOTRON, |flag| {
        bloomery_gpu_gates::llama_launch::serve_option(args, flag)
    });
    let (a, levers) = check(args, true)?.run();

    arm_screen(levers.screen());
    let path = ref_model_path()?;
    // A directory is a checkpoint folder, opened once here: its located header plans as a split's
    // first shard does, and the header and part source go to the engine thread.
    let weights = Weights::open(&path)?;
    let split = weights.header();
    let first = split
        .shard(0)
        .ok_or_else(|| format!("{} opened with no shard", path.display()))?;
    let arch = Arch::detect(first).map_err(|e| format!("{}: {e}", path.display()))?;
    if !matches!(arch, Arch::NemotronH | Arch::NemotronHMoe) {
        return Err(format!(
            "{} is a {} file; the nemotron seat serves nemotron_h and nemotron_h_moe files",
            path.display(),
            arch.name()
        )
        .into());
    }
    let chat = ChatSurface::read(
        &path,
        split.value("tokenizer.chat_template"),
        split.value("general.name"),
        a.template_file.path(),
        "nemotron",
    )?;
    // The family's `place::read`, the first of the two branches the
    // architecture takes (the other the open, at the spawn below).
    let inputs = match arch {
        Arch::NemotronH => nemotron_place::read(split)?,
        Arch::NemotronHMoe => moe_place::read(split)?,
        _ => unreachable!("the arch check above refused every other architecture"),
    };
    let plan_levers = PlanLevers::from_levers(&levers)?;
    let (slots, from) = slots_given(a.parallel, a.ctx, a.auto.is_some(), DEFAULT_SLOTS)?;
    // The common unset rule, once, on one census reading.
    let census = gpu_census::census()?;
    let chosen = Place::choose_untiered(a.place, &census, "nemotron")?;
    chosen.record().eprint();
    let place = chosen.place;
    // The side model's seat before the plan, which holds its bytes when it sits on the stage card.
    let side = side.read()?;
    let side_seat = side.as_ref().map(|s| s.seat(place)).transpose()?;
    let held = Beside {
        image: None,
        embedding: side_seat.as_ref().and_then(|s| s.reserve),
    };
    let layers = inputs.model.layers;
    // The sequence's checkpoints pin host bytes (`Price::budget` of the plan's price at the slot's
    // context), which every machine reserves at the context it is laid for: each probe of the
    // context choice at its own, the load's at the context it is granted.
    let price = inputs.checkpoint_price();
    // A Bolt file the card cannot hold whole at the least context a seat asks
    // loads placed: the plan keeps the experts the card's room holds and the
    // host tier serves the rest. A checkpoint folder always loads placed (it has no
    // whole-card open). Everything else loads whole, as before. The
    // probe and the placed machine both carry the side seat's reserve. The whole-card load uploads
    // the token table with every other tensor, so its plan counts it on the card
    // ([`Place::machine_whole`]); the placed machine counts it there too.
    let whole_of = place.machine_whole()?;
    let whole_at = |ctx: u64, n_slots: usize| -> Result<Machine, GateError> {
        let mut machine = whole_of(layers);
        beside::reserve_on(&mut machine, held);
        reserve_checkpoints(&mut machine, Seqs::priced(n_slots, price), ctx)?;
        Ok(machine)
    };
    let placed = weights.is_folder()
        || (arch == Arch::NemotronHMoe
            && inputs
                .plan(
                    &whole_at(SEAT_STEPS.floor, 1)?,
                    SEAT_STEPS.floor,
                    &plan_levers,
                )
                .is_err());
    let placed_of = placed.then(|| place.machine_placed()).transpose()?;
    let experts = if placed {
        Experts::Placed
    } else {
        Experts::Card
    };
    let machine_with =
        |ctx: u64, n_slots: usize, reads: Option<u64>| -> Result<Machine, GateError> {
            let Some(placed_of) = &placed_of else {
                return whole_at(ctx, n_slots);
            };
            let mut machine = placed_of(layers);
            beside::reserve_on(&mut machine, held);
            reserve_checkpoints(&mut machine, Seqs::priced(n_slots, price), ctx)?;
            if let Some(reads) = reads {
                workstation::reserve_part_reads(&mut machine, reads);
            }
            Ok(machine)
        };
    let reads_for = |n_slots: NonZeroUsize| -> Result<Option<u64>, GateError> {
        match &weights {
            Weights::Folder(f) => workstation::least_part_reads(|ctx| {
                let machine = machine_with(ctx, n_slots.get(), None).ok()?;
                let probe = inputs
                    .plan_with_slots(&machine, ctx, &plan_levers, experts, n_slots)
                    .ok()?;
                Some(folder::least_reads(&f.header, &f.source, &probe, 0))
            })
            .map_err(Into::into),
            Weights::File(_) => Ok(None),
        }
    };
    let (slots, ctx_ask) = match a.auto {
        None => (slots, a.ctx),
        Some(auto) => {
            let reads_one = reads_for(NonZeroUsize::MIN)?;
            let auto: AutoSlots = auto;
            auto.count::<PlaceError, _>(
                false,
                |set| {
                    let chosen = choose_ctx(split, (set, 1), (None, None), |c| {
                        let machine = machine_with(c, 1, reads_one)?;
                        let planned = inputs
                            .plan_with_slots(&machine, c, &plan_levers, experts, NonZeroUsize::MIN)
                            .map(|_| ());
                        probe_of(planned).map_err(|e| {
                            beside::refusal(held, format!("--place {}: {e}", place.name()))
                        })
                    })?;
                    Ok((usize::try_from(chosen.slot_ctx)?, chosen.rule, ()))
                },
                |(), n, ctx| {
                    let n_slots =
                        NonZeroUsize::new(n).ok_or("--parallel 0: the server serves no slot")?;
                    let c = u64::try_from(ctx)?;
                    let reads = reads_for(n_slots)?;
                    let machine = machine_with(c, n, reads)?;
                    inputs
                        .plan_with_slots(&machine, c, &plan_levers, experts, n_slots)
                        .map(|_| true)
                        .map_err(Into::into)
                },
            )?
        }
    };
    let n_slots = NonZeroUsize::new(slots).ok_or("--parallel 0: the server serves no slot")?;
    // A folder's load reads its card's parts before its host set: the plan reserves the least of
    // those reads on the host, read from the plan at the least context a seat asks (the most
    // card tensors any context holds), so the NVMe expert tier's split leaves them room and the
    // load holds the plan's need. A plan the floor cannot make is refused by the choice below.
    let reads = reads_for(n_slots)?;
    // The context, then the plan around it (`choose_ctx`, every seat's): a
    // tier card, a second card, a context the card cannot hold and a budget
    // that binds are refused here by name, before any load.
    let asked = choose_ctx(split, (ctx_ask, slots), (None, None), |c| {
        let machine = machine_with(c, slots, reads)?;
        let planned = inputs
            .plan_with_slots(&machine, c, &plan_levers, experts, n_slots)
            .map(|_| ());
        probe_of(planned)
            .map_err(|e| beside::refusal(held, format!("--place {}: {e}", place.name())))
    })?;
    let machine = machine_with(asked.slot_ctx, slots, reads)?;
    // The sequence the load makes pins the body's budget at this context; the plan's machine must
    // reserve at least that.
    check_reserve(&machine, slots, checkpoint::budget(price, asked.slot_ctx)?)?;
    eprintln!("{}{}", asked.line(), beside::note(&machine.cards[0]));
    let slot_ctx = usize::try_from(asked.slot_ctx)?;
    let plan = inputs
        .plan_with_slots(&machine, asked.slot_ctx, &plan_levers, experts, n_slots)
        .map_err(|e| beside::refusal(held, format!("--place {}: {e}", place.name())))?;
    record::plan(place.name(), &machine, &plan).eprint();
    need::print(&plan, 0, 0, true)?;
    parallel_line(slots, slot_ctx, from, Pass::of(slots, false));
    if a.plan_only {
        // The records before the load are out; nothing was opened on a card.
        bloomery_gpu_gates::start::plan_exit();
    }
    bloomery_gpu_gates::start::plan_made()?;
    let props = EngineProps {
        model: Some(model_props(split, &inputs.model)),
        placement: placement_of(NAME, &machine, &plan),
        ..EngineProps::default()
    };
    let card = &machine.cards[0];
    let device = card.name.clone();
    let (card_name, card_device) = (card.name.clone(), card.device);
    let host = levers.host();
    drop(plan);
    // A folder's header goes to the engine thread with its parts; a file's is reopened there.
    let (tokenizer, model) = weights.hand_over(&path)?;
    let open = OpenSeat {
        card: card_name,
        device: card_device,
        model,
        ctx: slot_ctx,
        slots: n_slots,
        pin_main: levers.pin_main(),
        price,
    };
    // The chat template's message marker names the starts the server cuts a prompt call at, so a
    // checkpoint stands at the last message's start ([`Seat::splits`]).
    let vocab = Arc::new(Vocab::new(tokenizer)?.with_chat_template(&chat.template)?);
    // The family's `GpuModel::open` and prompt path, the engine thread's body.
    let engine = match arch {
        Arch::NemotronH => SeatEngine::spawn(
            move || {
                let (card, device, ctx) = (open.card.clone(), open.device, open.ctx);
                Nemotron::open(
                    open,
                    |file| {
                        NemotronHModel::open(
                            Gpu::open_card_after_hook(&card, device)?,
                            whole_card_file(file)?,
                            ctx,
                        )
                    },
                    prefill_nano,
                )
            },
            slot_ctx,
            vocab,
            device,
            props,
            0,
        )?,
        Arch::NemotronHMoe if placed => {
            let seat = PlacedSeat {
                inputs,
                machine,
                levers: plan_levers,
                host,
                slots: n_slots,
            };
            SeatEngine::spawn(
                move || {
                    let ctx = open.ctx;
                    let n = Nemotron::open(open, |file| seat.open(file, ctx), prefill_bolt)?;
                    print_nvtier(&n.m)?;
                    Ok(n)
                },
                slot_ctx,
                vocab,
                device,
                props,
                0,
            )?
        }
        Arch::NemotronHMoe => SeatEngine::spawn(
            move || {
                let (card, device, ctx) = (open.card.clone(), open.device, open.ctx);
                Nemotron::open(
                    open,
                    |file| {
                        NemotronHMoeModel::open(
                            Gpu::open_card_after_hook(&card, device)?,
                            whole_card_file(file)?,
                            ctx,
                        )
                    },
                    prefill_bolt,
                )
            },
            slot_ctx,
            vocab,
            device,
            props,
            0,
        )?,
        _ => unreachable!("the arch check above refused every other architecture"),
    };
    let side = side_seat::Side::start(side.zip(side_seat))?;
    let server = a.bind(engine, chat, &path, slots, &levers, side)?;
    Record::new(&record::LISTENING_NEMOTRON)
        .w("place", place.name())
        .u("ctx", slot_ctx)
        .u("slots", slots)
        .w("addr", server.local_addr()?)
        .eprint();
    Ok(server.run())
}

#[cfg(test)]
mod tests {
    use runtime::seqstate::{self, Ledger};
    use serde_json::{Value, json};
    use serve::{ChatTemplate, agent_messages, message_starts, render_messages, word_ids};

    use super::prompt_cuts;

    /// The chat templates the seat serves an agent with: Nemotron 3.5 Cascade's own (a `<think>`
    /// generation header, tool results under the role `tool`) and the Nano's.
    const TEMPLATES: [(&str, &str); 2] = [
        (
            "cascade",
            include_str!(
                "../../../../../serve/tests/fixtures/nemotron-cascade-chat-template.jinja"
            ),
        ),
        (
            "nano",
            include_str!("../../../../../serve/tests/fixtures/nemotron-chat-template.jinja"),
        ),
    ];

    /// The spacing of a prompt call's inner points: past every prompt here.
    const EVERY: u32 = 4096;

    /// Every mark `message_starts` hands back.
    fn all(marks: Vec<usize>) -> Vec<usize> {
        marks
    }

    /// The marks a prompt call got when the server handed back a call's first and last message
    /// start only: the ends of `message_starts`'s answer.
    fn first_and_last(marks: Vec<usize>) -> Vec<usize> {
        let mut ends: Vec<usize> = marks
            .first()
            .into_iter()
            .chain(marks.last())
            .copied()
            .collect();
        ends.dedup();
        ends
    }

    /// The seat's slot as the server drives it: the ids it holds and the ledger of its
    /// checkpoints, which `marks` of a prompt call feed.
    #[derive(Clone)]
    struct Slot {
        held: Vec<u32>,
        ledger: Ledger,
        marks: fn(Vec<usize>) -> Vec<usize>,
    }

    impl Slot {
        fn new(marks: fn(Vec<usize>) -> Vec<usize>) -> Slot {
            Slot {
                held: Vec::new(),
                ledger: Ledger::new(8, EVERY).expect("a ledger"),
                marks,
            }
        }

        /// One request for the prompt `ids`: the held sequence cut back to the checkpoint at or
        /// below what it shares with `ids` (one position short of them, the last id being
        /// stepped), the rest fed as prompt calls cut where [`prompt_cuts`] says, a point at each
        /// call's end, and a reply of `reply` ids stepped. The position the request restarted at.
        fn request(&mut self, ids: &[u32], marker: &[u32], reply: usize) -> usize {
            let held = u32::try_from(self.held.len()).expect("positions");
            let shared = self
                .held
                .iter()
                .zip(ids)
                .take_while(|(a, b)| a == b)
                .count();
            let to = ids.len() - 1;
            let kept = self
                .ledger
                .keep(u32::try_from(shared.min(to)).expect("positions"), held);
            let at = kept.at as usize;
            if kept.at < held {
                self.ledger.cut(kept.at, held).expect("the cut");
                self.ledger.applied();
                self.held.truncate(at);
            }
            let marks = (self.marks)(message_starts(&ids[..to], marker, at));
            let mut from = at;
            for end in prompt_cuts(at, to, &marks).into_iter().chain([to]) {
                self.ledger.call(u32::try_from(from).expect("positions"));
                let call = (from, end);
                for p in seqstate::marks(
                    u32::try_from(call.0).expect("positions"),
                    u32::try_from(call.1).expect("positions"),
                    EVERY,
                ) {
                    self.ledger.take(p).expect("a take");
                }
                from = end;
            }
            self.held = ids.to_vec();
            self.held
                .extend((0..reply).map(|i| (1 << 30) | u32::try_from(i).expect("a few")));
            at
        }

        fn points(&self) -> Vec<usize> {
            self.ledger
                .positions()
                .into_iter()
                .map(|p| p as usize)
                .collect()
        }
    }

    /// A prompt call's cut rule on marks: a mark keeps [`super::CUT_RUN`] ids either side, within
    /// the call and past the last cut.
    #[test]
    fn a_cut_keeps_a_pass_of_ids_either_side() {
        assert_eq!(prompt_cuts(0, 100, &[3, 9, 40, 91, 92]), [9, 40, 91]);
        assert_eq!(prompt_cuts(0, 100, &[9, 17, 18, 26]), [9, 18]);
        assert_eq!(prompt_cuts(50, 100, &[49, 50, 58, 59, 91, 92]), [59, 91]);
    }

    /// An agent turn's restart on the Cascade and Nano chat templates' prompts of two tool
    /// rounds, the marks the server hands the seat and the cuts it makes of them: a cold prompt
    /// call takes a checkpoint at the user's message, at the assistant's call, at the tool's
    /// result and at its end (the generation header, five ids from the end, is a mark no cut
    /// keeps); the next turn of the conversation restarts from the end of the prompt it extends;
    /// a retry of the tool call (another result) restarts from the result's start, and a
    /// regenerated call from the call's start, where the first-and-last rule restarted from the
    /// user's message for both. Mutant: `LAST_STARTS` of 1 in `message_starts`.
    #[test]
    fn a_retry_of_the_last_turn_restarts_from_its_message() {
        for (name, source) in TEMPLATES {
            let t = ChatTemplate::parse(source).expect("the template parses");
            let ids = |messages: &[Value]| word_ids(&render_messages(&t, messages, true));
            let marker = word_ids("<|im_start|>");
            let messages = agent_messages(2, "tool");
            let start = |k: usize| word_ids(&render_messages(&t, &messages[..k], false)).len();
            let a = ids(&messages);
            let to = a.len() - 1;
            let (user, call, result) = (start(1), start(4), start(5));
            assert!(
                user >= super::CUT_RUN && result + super::CUT_RUN <= to,
                "{name}: the prompt's shape"
            );

            // A retry: the tool's last result is another one. A regenerated call: the assistant's
            // last message reasons another way.
            let mut retried = messages.clone();
            retried[5]["content"] = json!("fn f2() { another body of file 2 }");
            let mut regenerated = messages[..4].to_vec();
            regenerated.push(json!({
                "role": "assistant",
                "content": "Opening file 2.",
                "reasoning_content": "The bug is in file 2.",
                "tool_calls": messages[4]["tool_calls"],
            }));
            // The next turn: the held prompt, then ids the reply did not make.
            let next: Vec<u32> = a.iter().copied().chain([7, 8, 9]).collect();

            type Rule = (&'static str, fn(Vec<usize>) -> Vec<usize>, [usize; 3]);
            let rules: [Rule; 2] = [
                ("the last three starts", all, [to, result, call]),
                (
                    "the first and the last start",
                    first_and_last,
                    [to, user, user],
                ),
            ];
            for (rule, marks, restarts) in rules {
                let mut cold = Slot::new(marks);
                assert_eq!(
                    cold.request(&a, &marker, 6),
                    0,
                    "{name} {rule}: a cold request"
                );
                let points = if rule == "the first and the last start" {
                    vec![user, to]
                } else {
                    vec![user, call, result, to]
                };
                assert_eq!(
                    cold.points(),
                    points,
                    "{name} {rule}: the points of a cold prompt"
                );
                for (what, prompt, want) in [
                    ("the next turn", next.clone(), restarts[0]),
                    ("a retried result", ids(&retried), restarts[1]),
                    ("a regenerated call", ids(&regenerated), restarts[2]),
                ] {
                    assert_eq!(
                        cold.clone().request(&prompt, &marker, 6),
                        want,
                        "{name} {rule}: {what}"
                    );
                }
            }
        }
    }
}
