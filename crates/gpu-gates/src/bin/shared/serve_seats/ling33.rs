//! `bloomery-serve --model ling33`: the llama-server-compatible HTTP API on the `bailingmoe3` engine
//! (Ling 3.3 Flash), its trunk on one card, the routed experts the plan puts there beside it and the rest
//! on the host and, where the room is short, the NVMe tier (`bloomery_gpu_ling33::Body::open_placed_with`).
//!
//! What this file holds is what the architecture forces:
//! - a slot is a sequence of its own stores and checkpoints: `--parallel N` serves N of them, which the plan
//!   counts before the load ([`bloomery_gpu_ling33::slots`]), and a round steps up to four busy slots in one
//!   pass of the layers, the later ones in the next ([`super::rounds`]). A draft serves one slot: one asked for
//!   by name with more is refused, and a DSpark file found beside the model gives way;
//! - a request keeps the prefix it shares with the slot, or with a session in the prompt cache, at the
//!   nearest checkpoint a prompt call took: a delta layer's state stands at one position and is not cut back
//!   to another. A call takes one where a user's message opens, so a request that edits the last message, or
//!   opens another conversation under the same system prompt, starts there;
//! - the router is compiled for its expert count, so the body is picked by the file's
//!   ([`routes_as_the_cut`]);
//! - the draft is the publisher's DSpark checkpoint as a GGUF of its own (`tools/quant-rules/ling33-dspark.rules`),
//!   which stands on the card beside the trunk. `--draft-model` names it, or it lies beside the model as
//!   `dspark-*.gguf` and an unset `BLOOMERY_DRAFT` drafts with it. Its context goes back with the slot's
//!   ([`super::spark_draft`]), and each window verifies as many ids as their confidence pays for;
//! - `BLOOMERY_DRAFT=lookup` drafts one id a window from the prompt's and the answer's own ids instead
//!   ([`super::hybrid_draft::LookupDraft`]), over the same verify and on one slot, with no file and no card room
//!   but the verify's;
//! - a media placeholder is never fed: the checkpoint's image and video rows enter where those ids stand,
//!   and this server runs its text decoder alone. A prompt that holds one is refused by name, a chat's
//!   spelling of one is text, and an answer ends where the model chooses one.
//!
//! The chat surface is the file's own template: its calls are GLM's key/value markup with a line feed after
//! each tag (`serve::glmxml::KvSpelling::GlmLines`, which the server tells from a rendered call).
//!
//! The seat itself is the common owner's ([`super::hybrid`]), its prompt walk's and its rooms' hooks the
//! ones of every body on them ([`super::prompted`]), its records the common hybrid seat's
//! (`record::BLOOMERY_SERVE_HYBRID`).

use std::io::{Read, Write};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::TierRooms as _;
use bloomery_gpu::{GpuModel, KvGiveback};
use bloomery_gpu_gates::bind::SlotStep;
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::{GateError, bind, llama_launch, record, side_seat};
use bloomery_gpu_ling33::draft::pass::MAX_ROWS;
use bloomery_gpu_ling33::{Body, Cut, Released, WALK_UNITS, plan_short, seq, seq_bytes};
use bloomery_levers::{DraftWord, Levers};
use gguf::Split;
use model::arch::Arch;
use model::arch::kv_quant::KvPair;
use model::arch::ling33::batch::LATENT_KV;
use model::arch::ling33::hparams::Hparams;
use model::arch::ling33::media::MediaTokens;
use model::arch::ling33::place::PlanInputs;
use model::placement::workstation::BlockDraftBytes;
use model::placement::{PlacementError, Plan};
use refset::arch::draft::{DsparkBeside, dspark_beside};
use runtime::width::{Mode as WidthMode, Seed};
use serve::{PromptRule, Saved, ServeError, StateError};

use super::hybrid::{Family, NamedBy, PartAsk};
use super::hybrid_draft::{BlockName, DraftFile, LookupDraft, SeatDraft};
use super::prompted;
use super::rounds;
use super::spark_draft::SparkDraft;
use super::tiered::{self, PromptKeep};

#[path = "../ling33_router.rs"]
mod router;
use router::routes_as_the_cut;

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-ling33";

/// Where the draft's width costs start, in plain steps: a block and a verify of `k` drafted ids cost
/// `1.05 + 0.30 k`, the target's two units running one layer apart.
/// PIN(2026-12-26): [derived] the middle of the round's two cost models (docs/cards/ling33-dspark.card);
/// each width's own measured wall replaces it as the first request runs.
const VERIFY_LINE: Seed = Seed {
    pass: 0.05,
    row: 0.30,
};

const USAGE: &str = "usage: bloomery-serve --model ling33 [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--parallel N] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--cache-ram MiB] [--slot-save-path DIR] \
                     [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] \
                     [--output-lang-gloss on|off] [--cache-type-k TYPE] [--kv-floor POSITIONS|off] \
                     [--kv-giveback off|reset] [--cache-ttl SECONDS] [--checkpoint-budget SIZE] \
                     [--draft-model PATH] [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget and margin, the cache's floor, the expert
/// residency (unset, the common serving word), the host set's load settings, the engine thread's pin, the
/// host legs' lane rule, the start screen, the schema jump, whether a long prompt yields to the other slots,
/// and the step statistics
/// (`BLOOMERY_STEP_STATS`: the common hybrid seat's `stat step` a pass), the units a prompt walk runs, the
/// expert stream's word (the common rule), the bulk prompt, the resident bonus on the router's picks, a
/// draft's verify rows with them, the pick of the card's experts behind a prompt (unset, on:
/// [`PromptBody::RESEAT`]), and the draft with its width mode: unset, the DSpark file found beside the model
/// drafts on the one slot; `off` runs plain steps.
///
/// [`PromptBody::RESEAT`]: bloomery_gpu_ling33::PromptBody::RESEAT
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
    bloomery_levers::PROMPT_YIELD,
    bloomery_levers::STEP_STATS,
    bloomery_levers::KV_FLOOR,
    bloomery_levers::PREFILL_GROUP,
    bloomery_levers::XSTREAM,
    bloomery_levers::BULK_PROMPT,
    bloomery_levers::BULK_SHARE,
    bloomery_levers::ROUTE_RESIDENT_BONUS,
    bloomery_levers::RESEAT,
    bloomery_levers::DRAFT,
    bloomery_levers::MTP_WIDTH,
];

/// Architecture-specific facts; the common owner plans and serves the slot. `R` is the router of the file's
/// expert count.
pub struct Ling33<R>(PhantomData<R>);

impl<R: RouterEntry + 'static> Family for Ling33<R> {
    type Body = Body<R>;
    type H = Hparams;

    const NAME: &'static str = self::NAME;
    const USAGE: &'static str = self::USAGE;
    const ACTS_ON: &'static [&'static str] = self::ACTS_ON;
    const ALIAS: &'static str = "ling-3.3-flash";
    const FAMILY: &'static str = "ling33";
    const SERVES: &'static str = "bailingmoe3";
    const TURNS: bool = true;
    /// The byte form of a cached state: the common one's (`checkpoint::saved`) over this body's stores
    /// (`gpu-ling33`'s `state`).
    const CACHE_FORMAT: Option<&'static str> = Some("ling33-seq-1");
    /// Neither draft is in the state: behind one put back the block draft starts over on the ids read after it
    /// ([`super::spark_draft`]), and the lookup waits for the next prompt from position 0.
    const DRAFT_IN_STATE: bool = true;
    const KV_QUANT: bool = true;
    const KV_UNSET: KvPair = LATENT_KV;
    /// A long chat takes the experts a long prompt borrows, so the next chat starts with them again.
    const GIVES_BACK: bool = true;
    /// Up to four slots' rows a pass ([`bloomery_gpu_ling33::slots`]).
    const ONE_PASS: bool = true;

    fn step_rows(s: &mut app::Session<Body<R>>, rows: &mut [SlotStep]) -> Result<usize, GateError> {
        rounds::step_rows_one_pass(s, rows)
    }

    const DRAFT_WORDS: &'static [DraftWord] =
        &[DraftWord::Lookup, DraftWord::Dspark, DraftWord::Off];
    const BLOCK_DRAFT: bool = true;
    const BLOCK_DRAFT_UNSET: bool = true;
    const BLOCK_DRAFT_FILES: &'static str = "Ling-3.3-flash's is inclusionAI/Ling-3.3-flash-dspark as a GGUF \
         (docs/quantize.md), dspark-*.gguf beside the model file";

    fn lookup(
        s: &mut app::Session<Body<R>>,
        width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<Body<R>>>, GateError> {
        Ok(Box::new(LookupDraft::open(s, width)?))
    }

    /// The form of the cached latents (`--cache-type-k`): the files' bytes do not show it, and a state in one form
    /// is no state of a server in another.
    fn identity_word(inputs: &PlanInputs) -> Option<&'static str> {
        Some(inputs.kv.latent_kv().name())
    }

    /// The `dspark-*.gguf` beside the model file ([`dspark_beside`]). Of two, each is tried by name, and the
    /// first that drafts for this target is the one the start names.
    fn block_drafts_beside(split: &Split) -> Vec<PathBuf> {
        let Some(target) = split.shard_path(0) else {
            return Vec::new();
        };
        match dspark_beside(target) {
            Ok(found) => found.into_iter().collect(),
            Err(DsparkBeside::Two { first, second, .. }) => vec![first, second],
            Err(e) => {
                eprintln!("draft: {e}");
                Vec::new()
            }
        }
    }

    /// The file states its target's name and shape, which are held to this one's, so a pair the search found
    /// needs no word of the user's.
    fn block_draft(
        path: &Path,
        _by: NamedBy,
        _split: &Split,
        inputs: &PlanInputs,
    ) -> Result<Box<dyn DraftFile<Body<R>>>, GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file = app::arch::ling33::dspark::DraftFile::read(split, &inputs.hp)?;
        Ok(Box::new(HeldDraft {
            // The widest walk a load may take: the room is set aside before the walk's units are chosen.
            room: file.room(WALK_UNITS)?,
            path: path.to_path_buf(),
            file,
        }))
    }

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::Ling33)
    }

    fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::read(split)
    }

    /// The vocabulary's media placeholders, refused in a prompt by the token's name.
    fn prompt_rule(split: &Split) -> Result<Option<PromptRule>, GateError> {
        let media = MediaTokens::read(split)?;
        Ok(Some(Box::new(move |ids| {
            media.check(ids).map_err(|e| e.to_string())
        })))
    }

    /// The same placeholders, which the body refuses.
    fn unread(split: &Split) -> Result<Vec<u32>, GateError> {
        Ok(MediaTokens::read(split)?.ids().collect())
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

    /// The session's own pricing, before the context probes: the prompt group's units and the checkpoints.
    fn configure(inputs: &mut PlanInputs, group: usize) -> Result<(), GateError> {
        Ok(app::arch::ling33::configure(inputs, group)?)
    }

    fn ring(levers: &Levers, place: Place) -> bool {
        prompted::ring(levers, place)
    }

    fn with_ring(inputs: PlanInputs) -> Result<PlanInputs, GateError> {
        Ok(inputs.with_stream()?)
    }

    fn xstream(
        m: &mut GpuModel<Body<R>>,
        set: Option<&str>,
        place: Place,
        residency: Residency,
    ) -> Result<Option<String>, GateError> {
        prompted::stream(m, NAME, set, (place, residency))
    }

    fn prompt_note(m: &mut GpuModel<Body<R>>) -> Result<Option<String>, GateError> {
        prompted::prompt_note(m, NAME)
    }

    fn prompt_stat(m: &mut GpuModel<Body<R>>) -> Result<Option<record::Record>, GateError> {
        prompted::prompt_stat(m, NAME)
    }

    fn set_kv_giveback(m: &mut GpuModel<Body<R>>, mode: KvGiveback) -> Result<(), GateError> {
        prompted::set_kv_giveback(m, NAME, mode)
    }

    fn gave_back_bytes(m: &GpuModel<Body<R>>) -> Option<u64> {
        prompted::gave_back_bytes(m, NAME)
    }

    fn note_giveback(m: &mut GpuModel<Body<R>>, wall: Duration) -> Result<(), GateError> {
        prompted::note_giveback(m, NAME, wall)
    }

    fn turns(m: &mut GpuModel<Body<R>>, starts: &[usize], n: usize) -> Result<(), GateError> {
        let n = u32::try_from(n).map_err(|_| "a prompt call past u32")?;
        let (starts, call) = (positions(starts)?, (m.pos(), n));
        m.body_parts(NAME)?.2.turns_of(&starts, call);
        Ok(())
    }

    fn prompt_passes(m: &GpuModel<Body<R>>) -> Option<NonZeroUsize> {
        prompted::prompt_passes(m, NAME)
    }

    /// The whole call's turns are told ahead of every part ([`Body::turns_of`]): each part finds the points
    /// the one call takes, the tail's among them.
    fn prompt_part(m: &mut GpuModel<Body<R>>, ask: &PartAsk<'_>) -> Result<usize, GateError> {
        let (call, at) = ask.positions()?;
        let starts = positions(ask.marks)?;
        let n = call.end - call.start;
        m.body_parts(NAME)?.2.turns_of(&starts, (call.start, n));
        prompted::prompt_part(m, ask.slot, (call, at))
    }

    /// Over the state's host bytes ([`seq_bytes`]) with the points a save of that many positions
    /// carries.
    fn cache_budget(
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs,
    ) -> Result<u64, GateError> {
        let point = seq::price(&inputs.hp)?.point_bytes;
        let beside = (pool, (inputs.checkpoints, inputs.prompt_host));
        tiered::cache_budget_beside(ram, plan, beside, slot_ctx, |n| seq_bytes(inputs, point, n))
    }

    fn snapshot_size(m: &mut GpuModel<Body<R>>) -> Result<Option<u64>, GateError> {
        prompted::snapshot_size(m)
    }

    fn snapshot(m: &mut GpuModel<Body<R>>) -> Result<Arc<dyn Saved>, GateError> {
        prompted::snapshot(m)
    }

    fn resume(m: &mut GpuModel<Body<R>>, state: &dyn Saved) -> Result<(), GateError> {
        prompted::resume_prefix(m, state, state.n_tokens()).map(drop)
    }

    fn resume_prefix(
        m: &mut GpuModel<Body<R>>,
        state: &dyn Saved,
        n: usize,
    ) -> Result<usize, GateError> {
        prompted::resume_prefix(m, state, n)
    }

    fn read_saved(
        m: &mut GpuModel<Body<R>>,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        prompted::read_saved(m, state, n_tokens)
    }

    fn save_state(m: &mut GpuModel<Body<R>>, out: &mut dyn Write) -> Result<u64, StateError> {
        prompted::save_state(m, out)
    }

    fn restore_state(m: &mut GpuModel<Body<R>>, input: &mut dyn Read) -> Result<usize, StateError> {
        prompted::restore_state(m, input)
    }

    fn rooms(b: &Body<R>) -> Option<(usize, usize, usize)> {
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

/// The positions `at` as the body counts them.
fn positions(at: &[usize]) -> Result<Vec<u32>, GateError> {
    let pos = |&p: &usize| u32::try_from(p).map_err(|_| "a message start past u32");
    Ok(at.iter().map(pos).collect::<Result<_, _>>()?)
}

/// The DSpark file `--draft-model` names, or the one beside the model, held to the target.
struct HeldDraft {
    file: app::arch::ling33::dspark::DraftFile,
    path: PathBuf,
    room: BlockDraftBytes,
}

impl<R: RouterEntry + 'static> DraftFile<Body<R>> for HeldDraft {
    fn room(&self) -> BlockDraftBytes {
        self.room
    }

    fn arm(&self, m: &mut GpuModel<Body<R>>) -> Result<(), GateError> {
        Ok(self.file.arm(m)?)
    }

    fn open(
        self: Box<Self>,
        s: &mut app::Session<Body<R>>,
        width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<Body<R>>>, GateError> {
        let HeldDraft { file, path, .. } = *self;
        let target = Split::open(bloomery_gpu_gates::ref_model_path()?)?;
        // SAFETY: the seat's every call of the draft is beside a call of this session, whose model is loaded
        // once, and dropping the draft launches nothing.
        let draft = unsafe { file.open(s, Arc::new(target)) }?;
        let name = BlockName {
            kind: "dspark",
            file: path,
        };
        Ok(Box::new(SparkDraft::<_, MAX_ROWS>::open(
            s,
            draft,
            (width, VERIFY_LINE),
            name,
        )?))
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener or
/// the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    if routes_as_the_cut()? {
        super::hybrid::run::<Ling33<Cut>>(args, side)
    } else {
        super::hybrid::run::<Ling33<Released>>(args, side)
    }
}

/// The seat's levers (unless `read_levers` is false) and flags, checked before the model is fetched
/// ([`super::hybrid::check`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<bind::CheckedSeat<impl bind::HoldsCache>, GateError> {
    super::hybrid::check::<Ling33<Released>>(args, read_levers)
}
