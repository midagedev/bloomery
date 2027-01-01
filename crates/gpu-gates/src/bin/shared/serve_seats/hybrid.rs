//! A common hybrid HTTP seat over one chain on one card: opening, planning,
//! resident sequence selection, load records and prompt calls. Its body's
//! sequence capability preserves named refusals for single-sequence families.
//!
//! A seat gives its family the facts the run needs — the architectures it
//! accepts, its plan inputs, the words its refusals name and the records it
//! prints — and this module holds what two families already do
//! the same way: the load on the engine thread, the `load` record, the
//! prompt call, the step, the keep rule and the tags the model's own
//! description names.
//!
//! A family whose body has a prompt pass ([`Family::PASS`]) names the pass its plan holds
//! ([`Family::pass`]); the seat plans the load at it and opens it, or steps the prompt where the
//! plan holds none or `--prefill steps` asks it, and names the walk in its records.
//!
//! A family whose prompt calls stream host experts names the ring its plan keeps out of the
//! expert budget ([`Family::ring`], [`Family::with_ring`]) and resolves the stream once the load
//! is open ([`Family::xstream`]); the seat plans the pass beside the ring, the ring's bytes after
//! the pass's, or without it where the ring leaves the pass no room.

use std::io::{Read, Write};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use app::arch::{Batch, HybridCfg, SequenceSlots};
use app::{Loaded, OpenArgs, OpenLog, Prompt, Session, SessionError};
use bloomery_gpu::checkpoint::saved::SaveLane;
use bloomery_gpu::folder::Model;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::TierBody;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::{ChainBody, StepMode};
use bloomery_gpu::{GpuError, GpuModel, HostYieldMove, KvGiveback};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::bind::{Seat, SlotStep, call_token, note_line, prefill_closing};
use bloomery_gpu_gates::generate::{Lane, Place, TierRule};
use bloomery_gpu_gates::host_stats::SeatStats;
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::vision_seat::{self, PleImage, TextFacts};
use bloomery_levers::{DraftWord, HostCfg, Levers, ResidencyPick};
use gguf::Split;
use model::arch::Arch;
use model::arch::kv_quant::{KvPair, KvSideFmt};
use model::arch::place_hybrid::PlanInputs;
use model::placement::ctx_ask::DEFAULT_SLOTS;
use model::placement::workstation::{BlockDraftBytes, TierBatchBytes};
use model::placement::{Machine, PlacementError, Plan, PlanLevers};
use runtime::Target as _;
use runtime::prompt::CallEnd;
use runtime::width::Mode as WidthMode;
use serve::StateError;
use serve::reasoning::ThinkTags;
use serve::{CacheNote, Drafted, EngineProps, Pending, PromptRule, Saved, ServeError};
#[cfg(feature = "vision")]
use {
    bloomery_gpu::media::{MediaBody, MediaSpan},
    serve::media::{MediaFeed, SharedMediaModel},
};

use super::hybrid_draft::{DraftFile, SeatDraft};
use super::rounds;
use super::tiered::{self, BuildMachine, Open, PassAttempt, PassPlan, PromptKeep, Tiered, Walk};

// The engine thread's pin, the seats' one owner, by path: every seat that pins includes it the
// same way, the per-model seat binaries' root modules among them ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

/// The open of a family's prompt pass ([`Family::pass`]): the body by the plan its pass inputs
/// made, with the pass's buffers beside it, under the seat's residency word.
pub type PassOpen<F> = Box<
    dyn FnOnce(
            Model,
            &Plan<'_>,
            &PlanInputs<<F as Family>::H>,
            HostCfg,
            Residency,
        ) -> Result<GpuModel<<F as Family>::Body>, GpuError>
        + Send,
>;

/// The pass a family's plan holds and its open, or why the plan holds none.
pub type Passed<F> = Result<(PassPlan<<F as Family>::H>, PassOpen<F>), String>;

/// What an unset `BLOOMERY_DRAFT` does on a seat ([`Family::unset_draft`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsetDraft {
    /// Unset runs the plain path.
    Plain,
    /// Unset drafts with the file's MTP layer on one slot; a `--parallel` above 1, `auto` or a refused reserve runs plain,
    /// with a `draft unset` record naming why ([`Hybrid::settle_unset_draft`]).
    Layer,
    /// The family drafts unset and this file carries no MTP layer: the plain path, with that record.
    NoLayer,
}

/// What named a block draft's path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamedBy {
    /// `--draft-model`: the user's word for the pair.
    Flag,
    /// The seat's search beside the model ([`Family::block_drafts_beside`]).
    Search,
}

/// What a hybrid seat's family gives the common owner: its body, its plan
/// inputs, and the words its refusals and its records name.
pub trait Family: Sized + 'static {
    /// The body the seat serves: one chain on one card, fed in prompt
    /// batches.
    type Body: Batch<Inputs = PlanInputs<Self::H>> + TierBody<Experts = HostRun>;

    /// The family's hyperparameters: what its plan inputs are read for.
    type H: Clone + Send + 'static;

    /// The binary's name, its records' owner and the `note` line's.
    const NAME: &'static str;
    /// The usage line the seat's flag refusals print.
    const USAGE: &'static str;
    /// The levers this seat acts on, parsed once at `main`.
    const ACTS_ON: &'static [&'static str];
    /// The alias a file that names none serves under.
    const ALIAS: &'static str;

    /// [`tiered::Tiered::alias`].
    fn alias(_inputs: &PlanInputs<Self::H>) -> &'static str {
        Self::ALIAS
    }
    /// [`tiered::Tiered::identity_word`].
    fn identity_word(_inputs: &PlanInputs<Self::H>) -> Option<&'static str> {
        None
    }
    /// The seat word a foreign file's refusal names.
    const FAMILY: &'static str;
    /// The files the seat serves.
    const SERVES: &'static str;

    /// The family's input to the common unset rule and the tier cards its body serves
    /// ([`Tiered::TIER_RULE`]). The default serves none, and a placement that names a tier card is
    /// refused by name.
    const TIER_RULE: TierRule = TierRule::UNTIERED;

    /// Whether the body has a prompt pass ([`Family::pass`]): the seat then takes
    /// `--prefill pass|steps`, which a family with none refuses by name.
    const PASS: bool = false;

    /// Whether the body's layers that keep every position take a quantized cache
    /// (`--cache-type-k`/`-ctk`, `--cache-type-v`/`-ctv`): full attention's K and V over
    /// `attention_h128::Cache::new_with`, or a latent row in one form
    /// ([`model::arch::place_hybrid::KvLayout::with_cache_kv`]).
    const KV_QUANT: bool = false;
    /// The cache's form with neither flag.
    const KV_UNSET: KvPair = KvPair::F16;

    /// The pass the plan at `ctx` holds on `place` and its open ([`Tiered::pass_plan`]'s
    /// `build` and `attempt`), or why it holds none; asked only of a family with
    /// [`Family::PASS`]. A family that says it has a pass and names none is refused by name.
    /// `inputs` carry the stream's ring ([`Family::with_ring`]) where the load keeps it, and the
    /// pass's inputs keep it beside the pass's bytes ([`PlanInputs::with_pass_reserve`]).
    fn pass(
        _inputs: &PlanInputs<Self::H>,
        _place: Place,
        _ctx: usize,
        _build: &BuildMachine<'_>,
        _attempt: &PassAttempt<'_, Self::H>,
    ) -> Result<Passed<Self>, GateError> {
        Err(format!(
            "the {} family says it has a prompt pass and names none (Family::pass)",
            Self::FAMILY
        )
        .into())
    }

    /// The host experts' yields to the host K/V's growth since the last take, oldest first
    /// (`KvRoomBody::host_grow`): the seat prints each as a `host yield` record after the call
    /// that asked for it. None for a body whose loads yield nothing (the default).
    fn host_yields(_m: &mut GpuModel<Self::Body>) -> Result<Vec<HostYieldMove>, GateError> {
        Ok(Vec::new())
    }

    /// Whether the plan of a load on `place` keeps the expert stream's ring out of the expert
    /// budget ([`Family::with_ring`]): the body's prompt calls stream host experts there
    /// (`BLOOMERY_XSTREAM` by the common rule, `shared/xstream_rule.rs`; [`Tiered::ring`]). False
    /// by default: a body that streams none.
    fn ring(_levers: &Levers, _place: Place) -> bool {
        false
    }

    /// `inputs` for a plan that keeps the ring out of the expert budget; asked where
    /// [`Family::ring`] is true. A family that answers true without this is refused by name.
    fn with_ring(_inputs: PlanInputs<Self::H>) -> Result<PlanInputs<Self::H>, GateError> {
        Err(format!(
            "the {} seat answered a stream ring and reserves none (Family::with_ring)",
            Self::FAMILY
        )
        .into())
    }

    /// The expert stream of the opened load `m` under `BLOOMERY_XSTREAM` as `set` (`None` unset) on
    /// `place` and the residency the plan chose, by the common rule (`shared/xstream_rule.rs`), the
    /// `xstream=` line it prints; asked once every buffer the open makes is made, for a started
    /// ring takes the card's free bytes past its keep. `None` (the default) is a body whose prompt
    /// calls stream nothing.
    fn xstream(
        _m: &mut GpuModel<Self::Body>,
        _set: Option<&str>,
        _place: Place,
        _residency: Residency,
    ) -> Result<Option<String>, GateError> {
        Ok(None)
    }

    /// The rows of the prompt pass the loaded body holds, which its prompt runs by; `None` for a
    /// body loaded with none (the default).
    fn pass_rows(_m: &GpuModel<Self::Body>) -> Result<Option<usize>, GateError> {
        Ok(None)
    }

    /// Whether the family's body carries an in-file MTP layer the seat drafts with under
    /// `BLOOMERY_DRAFT=mtp` ([`Family::mtp`]); the lever is refused by name where this is false.
    const MTP: bool = false;

    /// Whether a drafting seat keeps the prompt cache, the slot files and the cache files: the sequence
    /// state carries the draft's store too, or the draft starts over behind a state put back
    /// ([`SeatDraft::resumed`]). False (the default): a state taken or put back under a draft is refused by
    /// name.
    const DRAFT_IN_STATE: bool = false;

    /// The words `BLOOMERY_DRAFT` takes on the seat. `lookup` ([`DraftWord::Lookup`]) is the common
    /// history draft over the body's verify, which the family's [`Batch::configure_draft`] reserves
    /// and [`Family::lookup`] opens.
    const DRAFT_WORDS: &'static [DraftWord] = &[DraftWord::Mtp, DraftWord::Off];

    /// What an unset `BLOOMERY_DRAFT` does on the seat. Asked only after [`Family::read_model`]. The default is the plain
    /// path.
    fn unset_draft() -> UnsetDraft {
        UnsetDraft::Plain
    }

    /// What a prompt call did beside the host tier's counters, printed after it under
    /// `BLOOMERY_STEP_STATS`; `None` for a family that says nothing.
    fn prompt_stat(_m: &mut GpuModel<Self::Body>) -> Result<Option<Record>, GateError> {
        Ok(None)
    }

    /// What a prompt call has to say of the way it ran, said once; none on most families.
    fn prompt_note(_m: &mut GpuModel<Self::Body>) -> Result<Option<String>, GateError> {
        Ok(None)
    }

    /// What the body's rooms hold for its sequence: the bytes of their pages on the card and on the host,
    /// and the bytes the plan counts the stores at over the whole context. `None` for a family that prints
    /// no `kv room` line.
    fn rooms(_b: &Self::Body) -> Option<(usize, usize, usize)> {
        None
    }

    /// The `load draft=mtp` record of the loaded model `m`, `took` the draft window's open. Asked
    /// only of a family with [`Family::MTP`].
    fn draft_record(_m: &GpuModel<Self::Body>, _took: Duration) -> Result<Record, GateError> {
        Err(format!("the {} seat has no in-file MTP draft", Self::FAMILY).into())
    }

    /// The in-file MTP draft of the session `s` (the body loaded with its layer: the seat sets
    /// [`app::arch::HybridCfg::draft`]), its window opened over one sequence behind the width
    /// chooser `width`. Asked only of a family with [`Family::MTP`].
    fn mtp(
        _s: &mut Session<Self::Body>,
        _width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<Self::Body>>, GateError> {
        Err(format!("the {} seat has no in-file MTP draft", Self::FAMILY).into())
    }

    /// The lookup draft of the session `s` ([`super::hybrid_draft::LookupDraft`], over a body with a
    /// verify), behind the width chooser `width`. Asked only of a family whose
    /// [`Family::DRAFT_WORDS`] hold [`DraftWord::Lookup`].
    fn lookup(
        _s: &mut Session<Self::Body>,
        _width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<Self::Body>>, GateError> {
        Err(format!("the {} seat has no lookup draft", Self::FAMILY).into())
    }

    /// Whether the family's body has a block draft, a checkpoint of its own that `--draft-model`
    /// names or that lies beside the model ([`Family::block_draft`]); the flag is refused by name
    /// where this is false.
    const BLOCK_DRAFT: bool = false;

    /// Whether an unset `BLOOMERY_DRAFT` drafts with the block draft found beside the model. False
    /// (the default): `BLOOMERY_DRAFT=dspark` or `--draft-model` asks for it, and an unset lever names
    /// one that lies there and runs plain steps.
    const BLOCK_DRAFT_UNSET: bool = false;

    /// What the family's block draft is and where its files go, for the line a load prints when an unset
    /// `BLOOMERY_DRAFT` finds none ([`Family::BLOCK_DRAFT_UNSET`]).
    const BLOCK_DRAFT_FILES: &'static str = "--draft-model names one";

    /// The paths around the model file `split` that go by the family's block draft, in the order the
    /// seat tries them.
    fn block_drafts_beside(_split: &Split) -> Vec<PathBuf> {
        Vec::new()
    }

    /// The block draft at `path`, opened and held to the target `split` and `inputs` state, before
    /// the plan that sets its bytes aside. A draft of another target is refused by what differs, and
    /// one the seat came by itself (`by` [`NamedBy::Search`]) also where nothing says whose it is.
    /// Asked only of a family with [`Family::BLOCK_DRAFT`].
    fn block_draft(
        _path: &Path,
        _by: NamedBy,
        _split: &Split,
        _inputs: &PlanInputs<Self::H>,
    ) -> Result<Box<dyn DraftFile<Self::Body>>, GateError> {
        Err(format!("the {} seat has no block draft", Self::FAMILY).into())
    }

    /// Whether `arch` is a file this seat serves.
    fn accepts(arch: Arch) -> bool;

    /// The file's plan inputs, its own reading.
    fn read(split: &Split) -> Result<PlanInputs<Self::H>, PlacementError>;

    /// The model at `path` ([`Tiered::read_model`]): by default a GGUF split, a directory refused
    /// by name ([`tiered::read_split`]); a family whose body reads a checkpoint folder opens it
    /// here, once, and the seat loads it from its header and part source.
    fn read_model(path: &Path) -> Result<tiered::Read, GateError> {
        tiered::read_split(path, Self::FAMILY, Self::SERVES)
    }

    /// The chat template the seat serves where the model carries none ([`Tiered::TEMPLATE`]);
    /// `None` (the default) serves the model's own.
    const TEMPLATE: Option<&'static str> = None;

    /// `ctx` positions refused by name when the body cannot serve that many; asked of the context
    /// as given, before any plan, and of the context the plan chose ([`Tiered::check_ctx`]).
    fn check_ctx(_inputs: &PlanInputs<Self::H>, _ctx: usize) -> Result<(), GateError> {
        Ok(())
    }

    /// The units a prompt walk runs ([`Tiered::group`]).
    fn group(levers: &Levers) -> usize {
        levers.prefill_group()
    }

    /// The prompt reserve to plan in place of `now` ([`Tiered::narrower`]).
    fn narrower<'a>(
        _levers: &Levers,
        _now: PromptKeep,
        _inputs: &'a PlanInputs<Self::H>,
        _plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    ) -> Result<Option<(PromptKeep, String)>, GateError> {
        Ok(None)
    }

    /// Price the chosen prompt group before the common context probes.
    fn configure(_inputs: &mut PlanInputs<Self::H>, _group: usize) -> Result<(), GateError> {
        Ok(())
    }

    /// The plan levers past the levers' reading ([`Tiered::plan_levers`]): a family that ships an
    /// order of its experts sets it where the levers name none. The default changes nothing.
    fn plan_levers(
        _inputs: &PlanInputs<Self::H>,
        _levers: &mut PlanLevers,
    ) -> Result<(), GateError> {
        Ok(())
    }

    /// Whether the body runs the common residency machine over its placement. A body that keeps
    /// every expert where the plan put it for its life says `false`: the seat resolves no word and
    /// records none ([`Tiered::residency`] `None`), and leaves `BLOOMERY_RESIDENCY` out of its
    /// [`Family::ACTS_ON`], so a set word is refused by name.
    const RESIDENCY: bool = true;

    /// Whether an unset `BLOOMERY_RESIDENCY` runs the machine by the common rule
    /// ([`tiered::residency_pick`]'s serving word, the default). A family whose machine is asked
    /// for and never a default says `false`: unset records no `residency lever` and the load is
    /// `off`, as under [`Family::RESIDENCY`] false; a set word runs as given. Read only where
    /// [`Family::RESIDENCY`].
    const RESIDENCY_UNSET_RUNS: bool = true;

    /// The word that unset lever runs where the machine serves
    /// ([`bloomery_levers::ResidencyPick::serving`]).
    const RESIDENCY_SERVING: &'static str = bloomery_levers::RESIDENCY_SERVING;

    /// [`Tiered::CTX_KEEPS`]; read only by a family that runs a residency word unset.
    const CTX_KEEPS: Option<(u64, u64)> = None;

    /// [`Tiered::GIVES_BACK`].
    const GIVES_BACK: bool = false;

    /// Whether the body runs a round of several slots' steps as passes of their rows together
    /// ([`Family::step_rows`]); false, a slot's step after another's.
    const ONE_PASS: bool = false;

    /// The rows of a round as passes of the body, how many it ran ([`rounds::step_rows_one_pass`]). Refused
    /// by name for a family whose body has none, which no round reaches.
    fn step_rows(_s: &mut Session<Self::Body>, rows: &mut [SlotStep]) -> Result<usize, GateError> {
        Err(format!(
            "the {} seat's body runs no pass of {} slots' rows",
            Self::FAMILY,
            rows.len()
        )
        .into())
    }

    /// The records the seat prints, registered once at `main`.
    fn register(args: &[String]);

    /// The seat's listening record, the one the run fills once the port is
    /// bound.
    fn listening() -> Record;

    /// Enable `--kv-giveback reset` on the body before serving; default refuses by name.
    fn set_kv_giveback(_m: &mut GpuModel<Self::Body>, mode: KvGiveback) -> Result<(), GateError> {
        if mode == KvGiveback::Reset {
            return Err(format!(
                "--kv-giveback reset: the {} seat runs no giveback",
                Self::FAMILY
            )
            .into());
        }
        Ok(())
    }

    /// Cumulative bytes restored by `--kv-giveback reset` (`Seat::gave_back_bytes`); `None` for
    /// families without give-back.
    fn gave_back_bytes(_m: &GpuModel<Self::Body>) -> Option<u64> {
        None
    }

    /// Log the reset's give-back moves and phase wall line; no-op for families without give-back.
    fn note_giveback(_m: &mut GpuModel<Self::Body>, _wall: Duration) -> Result<(), GateError> {
        Ok(())
    }

    /// The seat's load record: the family names its kind, the common owner
    /// fills the fields every seat's load prints.
    fn load_record() -> Record;

    /// The expert tier's prompt-batch bytes the plan reserves on `place`'s
    /// tier card ([`Tiered::tier_batch`]); a body that serves no tier card
    /// reserves none (the default), and its plan refuses the card by name.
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

    /// The tags the model's description names for its think span, which the
    /// server splits the reasoning on ([`serve::Server::with_think_tags`]); the
    /// description of every file of the family names them. A family whose
    /// description names none and serves plain text says `None`.
    fn think_tags(inputs: &PlanInputs<Self::H>) -> Result<Option<ThinkTags>, GateError> {
        match inputs.spec.chat.reasoning {
            Some(format) => Ok(Some(tiered::think_tags_of(format))),
            None => Err(format!("the {} description names no reasoning tags", Self::FAMILY).into()),
        }
    }

    /// [`Tiered::prompt_rule`].
    fn prompt_rule(_split: &Split) -> Result<Option<PromptRule>, GateError> {
        Ok(None)
    }

    /// [`Tiered::unread`].
    fn unread(_split: &Split) -> Result<Vec<u32>, GateError> {
        Ok(Vec::new())
    }

    /// The projector types the family's text model runs (`clip.projector_type`): a family that
    /// names one takes `--mmproj` ([`Tiered::vision`]); none (the default) takes no image.
    const PROJECTORS: &'static [&'static str] = &[];

    /// What the projector is held against ([`Tiered::text_facts`]): the text model's width, and,
    /// by default, ordinary positions and no per-layer image input. A family whose rope or input
    /// the projector must agree with says so.
    fn text_facts(inputs: &PlanInputs<Self::H>) -> Result<TextFacts, GateError> {
        Ok(TextFacts {
            n_embd: inputs.spec.hidden as usize,
            imrope: None,
            ple: PleImage::Absent,
        })
    }

    /// One media prompt call of `ids` with `feeds`' images encoded on the resident encoder `v`;
    /// a family that names [`Family::PROJECTORS`] answers [`media_prompt`] over its body. The
    /// default refuses by name.
    #[cfg(feature = "vision")]
    fn prompt_media(
        _s: &mut Session<Self::Body>,
        _v: &mut vision_seat::Resident,
        _ids: &[u32],
        _feeds: &[MediaFeed],
    ) -> Result<u32, GateError> {
        Err(format!("the {} seat takes no image", Self::FAMILY).into())
    }

    /// Why this load runs no media prompt ([`Family::prompt_media`]) though it holds an encoder,
    /// `None` (the default) where every load of the family runs one.
    #[cfg(feature = "vision")]
    fn media_refusal(_s: &Session<Self::Body>) -> Option<String> {
        None
    }

    /// Whether the family's body keeps a point where a user's message opens ([`Family::turns`]): the seat
    /// then registers the template's marker ([`Tiered::TURNS`]) and tells the body each call's. `false`
    /// (the default) marks nothing.
    const TURNS: bool = false;

    /// The next prompt call, of `n` ids from the model's position, opens a user's message at each of
    /// `starts` (absolute, ascending). Told before every prompt call of a family that keeps them
    /// ([`Family::TURNS`]), with none too.
    fn turns(_m: &mut GpuModel<Self::Body>, _starts: &[usize], _n: usize) -> Result<(), GateError> {
        Ok(())
    }

    /// The fewest ids of a prompt call the load may run as parts ([`Seat::prompt_passes`]), read once at the
    /// load; `None` (the default) for a family whose calls run whole.
    fn prompt_passes(_m: &GpuModel<Self::Body>) -> Option<NonZeroUsize> {
        None
    }

    /// Where the next part of the prompt call `ask` names ends ([`Seat::prompt_part`]), the next prompt call
    /// being that part. Told in place of [`Family::turns`]: the call's message starts are in `ask`. The
    /// default runs what is left in one.
    fn prompt_part(_m: &mut GpuModel<Self::Body>, ask: &PartAsk<'_>) -> Result<usize, GateError> {
        Ok(ask.call.end)
    }

    /// Whether a file of this family may keep its row tables in a file of their own
    /// ([`gguf::engram::Companion`]): the seat then takes [`gguf::engram::COMPANION_FLAG`], which the
    /// start has named before it opened the model. `false` (the default) refuses the flag as unknown.
    const TABLES_FILE: bool = false;

    /// The name of the byte form this family's cached states are written in ([`Tiered::CACHE_FORMAT`]);
    /// a family that names one keeps a prompt cache and takes the slot and cache files through the
    /// hooks below, and the seat takes `--cache-ram`. `None` (the default): the seat keeps no
    /// saved state, its cache budget is 0 and every hook below refuses by name.
    const CACHE_FORMAT: Option<&'static str> = None;

    /// The prompt cache's byte budget ([`Tiered::cache_budget`]), 0 by default: nothing is saved.
    /// `ram` is `--cache-ram`'s figure in bytes, `pool` the host bytes the residency counted.
    fn cache_budget(
        _ram: Option<u64>,
        _plan: &Plan<'_>,
        _pool: u64,
        _slot_ctx: usize,
        _inputs: &PlanInputs<Self::H>,
    ) -> Result<u64, GateError> {
        Ok(0)
    }

    /// The host bytes a snapshot of the model's sequence would hold, without reading the card
    /// ([`Seat::snapshot_size`]); `None` (the default) names none.
    fn snapshot_size(_m: &mut GpuModel<Self::Body>) -> Result<Option<u64>, GateError> {
        Ok(None)
    }

    /// The model's sequence state as the prompt cache holds it ([`Seat::snapshot`]): a refusal by
    /// name, a [`GpuError`] of kind `State` or `Shape`, is the request's. The default refuses.
    fn snapshot(_m: &mut GpuModel<Self::Body>) -> Result<Arc<dyn Saved>, GateError> {
        Err(format!("a snapshot: {}", no_cache::<Self>()).into())
    }

    /// The lane the family's snapshots are copied on off the request path ([`Seat::snapshots_async`]),
    /// `limit` pinned bytes of states, made at the open of a seat whose prompt cache is on. `None` (the
    /// default): a snapshot is taken on the request path.
    fn save_lane(
        _m: &mut GpuModel<Self::Body>,
        _limit: u64,
    ) -> Result<Option<SaveLane>, GateError> {
        Ok(None)
    }

    /// [`Family::snapshot`]'s state copied on `lane`, which [`Family::save_lane`] made
    /// ([`Seat::snapshot_begin`]). The default is the snapshot, taken on the call.
    fn snapshot_begin(
        m: &mut GpuModel<Self::Body>,
        _lane: &SaveLane,
    ) -> Result<Pending, GateError> {
        Ok(Pending::landed(Self::snapshot(m)?))
    }

    /// `state`, which [`Family::snapshot`] took of this load, put back on the model after its
    /// reset ([`Seat::resume`]). The default refuses.
    fn resume(_m: &mut GpuModel<Self::Body>, _state: &dyn Saved) -> Result<(), GateError> {
        Err(format!("a resume: {}", no_cache::<Self>()).into())
    }

    /// The first `n` positions `state` can be cut to put back ([`Seat::resume_prefix`]); the
    /// positions the model holds after. The default is the whole state's [`Family::resume`].
    fn resume_prefix(
        m: &mut GpuModel<Self::Body>,
        state: &dyn Saved,
        _n: usize,
    ) -> Result<usize, GateError> {
        Self::resume(m, state)?;
        Ok(state.n_tokens())
    }

    /// The bytes of a cache file entry held as a state [`Family::resume`] puts back
    /// ([`Seat::read_saved`]). The default refuses with `Unsupported`.
    fn read_saved(
        _m: &mut GpuModel<Self::Body>,
        _state: Vec<u8>,
        _n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        Err(StateError::Unsupported("a cache file entry"))
    }

    /// The model's sequence state written to `out` ([`Seat::save_state`]). The default refuses
    /// with `Unsupported`.
    fn save_state(_m: &mut GpuModel<Self::Body>, _out: &mut dyn Write) -> Result<u64, StateError> {
        Err(StateError::Unsupported("slot save/restore"))
    }

    /// The state [`Family::save_state`] wrote, read from `input` and put into the model
    /// ([`Seat::restore_state`]); the positions restored. The default refuses with `Unsupported`.
    fn restore_state(
        _m: &mut GpuModel<Self::Body>,
        _input: &mut dyn Read,
    ) -> Result<usize, StateError> {
        Err(StateError::Unsupported("slot save/restore"))
    }
}

/// A hybrid family's media prompt call ([`Family::prompt_media`]): each feed's image encoded on the
/// resident encoder and read back as bf16, one row a position of its span, the rows the tower writes
/// between its grid rows included ([`vision_seat::Resident::encode_whole`]), then one prompt call
/// with the rows in place of their positions' embeddings ([`vision_seat::Encoded::prompt`]). The
/// encode binds the model's card back before the prompt call.
#[cfg(feature = "vision")]
pub fn media_prompt<B>(
    s: &mut Session<B>,
    v: &mut vision_seat::Resident,
    ids: &[u32],
    feeds: &[MediaFeed],
) -> Result<u32, GateError>
where
    B: Batch + for<'a> MediaBody<Span<'a> = MediaSpan<'a>>,
{
    let encoded = v.encode_whole(
        s.model().gpu().context(),
        feeds
            .iter()
            .map(|f| vision_seat::Image::of(f.at, &f.prepared)),
    )?;
    encoded.prompt::<B, _>(s, ids, |rows| rows.media_spans())
}

/// The block draft's checkpoint, as this server and as llama-server spell the flag.
const DRAFT_MODEL: [&str; 3] = ["--draft-model", "--model-draft", "-md"];

/// `--prefill`: how a family with a prompt pass runs a prompt.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prefill {
    /// As passes; the plan must hold one.
    Pass,
    /// One id a decode step, the stepped load.
    Steps,
}

/// The hybrid seat's own flags and what its plan hands the open: `--prefill` as given, the pass
/// the plan holds with its open ([`Family::pass`]), `--draft-model` with the draft opened from it
/// ([`Family::block_draft`]), and the image input's flags for a family that takes images
/// ([`Family::PROJECTORS`]).
pub struct Flags<F: Family> {
    draft_model: Option<PathBuf>,
    /// `draft_model` is the seat's own find ([`find_block_draft`]), which yields where the plan
    /// cannot hold it.
    found: bool,
    block: Option<Box<dyn DraftFile<F::Body>>>,
    prefill: Option<Prefill>,
    pass: Option<(PlanInputs<F::H>, PassOpen<F>)>,
    vision: vision_seat::Flags,
    cache_type_k: Option<String>,
    cache_type_v: Option<String>,
}

impl<F: Family> Flags<F> {
    fn kv_pair(&self) -> Result<KvPair, GateError> {
        if self.cache_type_k.is_none() && self.cache_type_v.is_none() {
            return Ok(F::KV_UNSET);
        }
        KvPair::from_flags(self.cache_type_k.as_deref(), self.cache_type_v.as_deref())
            .map_err(GateError::from)
    }
}

impl<F: Family> Default for Flags<F> {
    fn default() -> Self {
        Flags {
            draft_model: None,
            found: false,
            block: None,
            prefill: None,
            pass: None,
            vision: vision_seat::Flags::default(),
            cache_type_k: None,
            cache_type_v: None,
        }
    }
}

/// The seat of a hybrid family: the session and the positions its stores were
/// sized for.
pub struct Hybrid<F: Family> {
    s: Session<F::Body>,
    ctx: usize,
    /// The draft the run asks for ([`draft_asked`]); `None` the plain path.
    drafted: Option<Box<dyn SeatDraft<F::Body>>>,
    /// The model file, which `/props`' `engine.draft` names under a draft of its own layer.
    path: std::path::PathBuf,
    /// The `tier census` records' span start ([`record::host_tier::CensusSpan`]): each
    /// prompt prints the steps since the last one's, then its own.
    census: record::host_tier::CensusSpan,
    /// The step statistics under `BLOOMERY_STEP_STATS` ([`SeatStats`]); `None` the lever off,
    /// where a pass reads no clock and no counter.
    stats: Option<SeatStats>,
    /// The resident image encoder under `--mmproj`.
    #[cfg(feature = "vision")]
    vision: Option<vision_seat::Resident>,
    /// `--kv-giveback` setting: with `Reset`, resets log give-back moves and wall phases.
    giveback: KvGiveback,
    /// The card and host bytes of the last `kv room` line.
    room: Option<(usize, usize)>,
    /// The slot the calls act on.
    slot: usize,
    /// The next prompt call's message starts ([`Seat::marks`]), taken by the call.
    starts: Vec<usize>,
    /// The next prompt call is a part ([`Seat::prompt_part`]), whose whole call's starts the body was told.
    parted: bool,
    /// The lane the snapshots off the request path are copied on ([`Family::save_lane`]); none with the
    /// cache off, and none under a draft whose store the state does not carry.
    lane: Option<SaveLane>,
}

/// A question where the next part of a prompt call ends ([`Seat::prompt_part`]).
pub struct PartAsk<'a> {
    /// The slot whose call it is.
    pub slot: usize,
    /// The whole call's positions.
    pub call: Range<usize>,
    /// Where the parts so far ended.
    pub at: usize,
    /// The whole call's message starts, absolute, ascending.
    pub marks: &'a [usize],
}

impl PartAsk<'_> {
    /// The call and where its parts so far ended, as a body counts positions.
    pub fn positions(&self) -> Result<(Range<u32>, u32), GateError> {
        let pos = |p: usize| u32::try_from(p).map_err(|_| "a prompt call past u32");
        Ok((pos(self.call.start)?..pos(self.call.end)?, pos(self.at)?))
    }
}

/// The open's records: the plan's expert counts are kept until the step is
/// captured, where the model's size and the step graph's nodes complete the
/// `load` record.
struct Log<F> {
    t: Instant,
    /// The wall from `t` to the load, once the plan is made: the phases
    /// record's `open_s`.
    opened: Duration,
    ctx: usize,
    group: usize,
    slots: usize,
    host_experts: u64,
    card_experts: u64,
    graph_nodes: usize,
    /// `BLOOMERY_PIN_MAIN`'s ask and whether the pin took.
    pin_main: bool,
    pinned: bool,
    /// The lane's rate probed before the plan, and the card it ran on: the
    /// `lane` line beside the `load` record.
    lane: Option<Lane>,
    /// The family the log records for.
    _family: PhantomData<F>,
}

impl<F: Family> OpenLog<F::Body> for Log<F> {
    fn plan(
        &mut self,
        _place: &'static str,
        _inputs: &PlanInputs<F::H>,
        _machine: &Machine,
        plan: &Plan<'_>,
    ) -> Result<bool, SessionError> {
        self.host_experts = plan.host.experts;
        self.card_experts = plan.cards[0].experts;
        self.opened = self.t.elapsed();
        Ok(true)
    }

    fn load(&mut self, _m: &GpuModel<F::Body>) -> Result<(), SessionError> {
        Ok(())
    }

    fn capture(&mut self, nodes: usize) -> Result<(), SessionError> {
        self.graph_nodes = nodes;
        Ok(())
    }

    fn prompt_buffers(&mut self, _m: &GpuModel<F::Body>) -> Result<(), SessionError> {
        Ok(())
    }

    /// The card-byte invariant's readings, printed and refused as this process's
    /// card hold says ([`bloomery_gpu_gates::card_bytes::watch`]).
    fn card_watch(&mut self) -> Result<Box<dyn app::CardWatch>, SessionError> {
        bloomery_gpu_gates::card_bytes::watch()
    }
}

impl<F: Family> Log<F> {
    /// The `load` record of `m`, with every planned slot ready.
    fn record(&self, m: &GpuModel<F::Body>) -> Result<(), GateError> {
        if let Some((card, rate)) = &self.lane {
            record::lane(card, rate).eprint();
        }
        let total = self.t.elapsed();
        let r = F::load_record()
            .w("arch", <F::Body as ChainBody>::arch().name())
            .u("resident_bytes", m.resident_bytes())
            .u("ctx", self.ctx)
            .u("slots", self.slots)
            .u("layers", m.layers().len())
            .u("host_experts", self.host_experts)
            .u("card_experts", self.card_experts)
            .u("graph_nodes", self.graph_nodes)
            .u("group", self.group)
            .w("pin_main", if self.pin_main { "on" } else { "off" })
            .w("pinned", self.pinned);
        let r = match F::pass_rows(m)? {
            Some(rows) => r.u("pass_rows", rows),
            None => r,
        };
        r.f("load_s", total.as_secs_f64()).eprint();
        if let Some(pick) = <F::Body as Batch>::route_bonus(m) {
            record::route_bonus(pick).eprint();
        }
        if let Some(word) = <F::Body as Batch>::reseat_word(m) {
            eprintln!("{}: {word}", F::NAME);
        }
        record::eprint_load_phases(m, total, self.opened);
        record::host_tier::eprint_nvtier(
            m.body(F::NAME)
                .ok()
                .and_then(|b| b.host_tier())
                .and_then(|h| h.nvme_tier()),
        );
        Ok(())
    }
}

/// Set where this run's unset draft, taken by the family's default, is off: before a plan that would reserve for it is made
/// ([`Tiered::settle_unset_draft`]) or after that plan was refused ([`Tiered::drop_unset_draft`]). One seat runs in a process.
static UNSET_DRAFT_OFF: OnceLock<()> = OnceLock::new();

/// Turns the unset draft off and prints why, once, and that a width set for it acts on nothing.
fn unset_draft_off(why: &str) {
    if UNSET_DRAFT_OFF.set(()).is_ok() {
        Record::new(&record::DRAFT_UNSET_HYBRID)
            .w("draft", "off")
            .w("why", why)
            .eprint();
        if Levers::from_env().is_ok_and(|l| l.mtp_width().is_some()) {
            eprintln!("draft: BLOOMERY_MTP_WIDTH has no drafted window to act on");
        }
    }
}

/// The first block draft beside the model that is the target's, or why each that lies there is not.
#[allow(clippy::type_complexity)]
fn block_draft_beside<F: Family>(
    split: &Split,
    inputs: &PlanInputs<F::H>,
) -> Result<(PathBuf, Box<dyn DraftFile<F::Body>>), Vec<String>> {
    let mut refused = Vec::new();
    for path in F::block_drafts_beside(split) {
        match F::block_draft(&path, NamedBy::Search, split, inputs) {
            Ok(draft) => return Ok((path, draft)),
            Err(e) => refused.push(format!("{}: {e}", path.display())),
        }
    }
    Err(refused)
}

/// Under an unset `BLOOMERY_DRAFT`, drafts with the block draft found beside the model
/// ([`block_draft_beside`]) on one slot, a pair the draft refuses, or no draft there, named and run plain; on a family that
/// leaves it to be asked for ([`Family::BLOCK_DRAFT_UNSET`]), names the first that lies there.
fn find_block_draft<F: Family>(
    flags: &mut Flags<F>,
    (split, inputs): (&Split, &PlanInputs<F::H>),
    (parallel, auto): (Option<usize>, bool),
) {
    if !F::BLOCK_DRAFT_UNSET {
        if let Some(path) = F::block_drafts_beside(split).first() {
            eprintln!(
                "draft: {} lies beside the model (BLOOMERY_DRAFT=dspark drafts with it)",
                path.display()
            );
        }
        return;
    }
    match block_draft_beside::<F>(split, inputs) {
        Ok((path, draft)) => match parallel.filter(|&n| n > 1) {
            Some(n) => unset_draft_off(&format!("--parallel {n}: the draft serves one slot")),
            None if auto => unset_draft_off("--parallel auto: the draft serves one slot"),
            None => {
                eprintln!(
                    "draft: {} found beside the model (BLOOMERY_DRAFT=off runs plain steps)",
                    path.display()
                );
                (flags.found, flags.draft_model, flags.block) = (true, Some(path), Some(draft));
            }
        },
        Err(refused) if !refused.is_empty() => unset_draft_off(&refused.join("; ")),
        Err(_) => unset_draft_off(&format!(
            "no draft lies beside the model ({})",
            F::BLOCK_DRAFT_FILES
        )),
    }
}

/// The draft a run of a hybrid seat serves, behind the width chooser `BLOOMERY_MTP_WIDTH` names.
enum Asked {
    /// The file's in-file MTP layer.
    Mtp(WidthMode),
    /// The lookup draft.
    Lookup(WidthMode),
    /// The block draft `--draft-model` names, or the one found beside the model.
    Block(WidthMode),
}

/// Whether `BLOOMERY_DRAFT` is unset (a word it refuses is [`draft_asked`]'s).
fn draft_unset() -> bool {
    Levers::from_env().is_ok_and(|l| matches!(l.draft_word(&DraftWord::ALL), Ok(None)))
}

/// Whether this run drafts because the family does so unset.
fn unset_draft_on<F: Family>() -> bool {
    draft_unset()
        && F::MTP
        && F::unset_draft() == UnsetDraft::Layer
        && UNSET_DRAFT_OFF.get().is_none()
}

/// The draft `flags` and `BLOOMERY_DRAFT` ask of a hybrid seat. `--draft-model`, or the draft found
/// beside the model ([`find_block_draft`]), drafts with that checkpoint unless the lever says `off`;
/// another draft's word beside it is refused by name. Without the flag, `BLOOMERY_DRAFT`: `dspark`
/// drafts with the block draft beside the model on a family that has one ([`Family::BLOCK_DRAFT`]);
/// `mtp` (with the width mode `BLOOMERY_MTP_WIDTH`
/// names) drafts with the file's MTP layer, `off` runs the plain path, and unset drafts where the
/// family drafts by default ([`Family::unset_draft`]), else runs the plain path; `lookup` drafts
/// from the sequence's own ids on a family that takes it ([`Family::DRAFT_WORDS`]). Any other word,
/// `mtp` on a family with no MTP layer, and a width beside no draft on a family of the lookup are
/// refused by name; a width whose block draft the seat itself turned off is not
/// ([`unset_draft_off`]), for a draft nobody named stops no start.
fn draft_asked<F: Family>(flags: &Flags<F>) -> Result<Option<Asked>, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    let word = levers.draft_word(F::DRAFT_WORDS);
    if let Some(path) = &flags.draft_model {
        match word {
            Ok(None | Some(DraftWord::Dspark)) => {
                return Ok(Some(Asked::Block(
                    WidthMode::of(levers.mtp_width()).map_err(|e| e.to_string())?,
                )));
            }
            Ok(Some(DraftWord::Off)) | Err(_) => {}
            Ok(Some(word)) => {
                return Err(format!(
                    "--draft-model {} beside BLOOMERY_DRAFT={}: a load serves one draft (unset the \
                     lever, or drop the flag)",
                    path.display(),
                    word.as_str()
                )
                .into());
            }
        }
    }
    match word {
        Ok(Some(DraftWord::Mtp)) if F::MTP => Ok(Some(Asked::Mtp(
            WidthMode::of(levers.mtp_width()).map_err(|e| e.to_string())?,
        ))),
        Ok(Some(DraftWord::Lookup)) => Ok(Some(Asked::Lookup(
            WidthMode::of(levers.mtp_width()).map_err(|e| e.to_string())?,
        ))),
        Ok(Some(DraftWord::Dspark)) if F::BLOCK_DRAFT => Ok(Some(Asked::Block(
            WidthMode::of(levers.mtp_width()).map_err(|e| e.to_string())?,
        ))),
        Ok(None)
            if F::MTP
                && F::unset_draft() == UnsetDraft::Layer
                && UNSET_DRAFT_OFF.get().is_none() =>
        {
            Ok(Some(Asked::Mtp(
                WidthMode::of(levers.mtp_width()).map_err(|e| e.to_string())?,
            )))
        }
        Ok(Some(DraftWord::Mtp)) => Err(format!(
            "BLOOMERY_DRAFT=mtp: the {} seat has no in-file MTP layer to draft with",
            F::FAMILY
        )
        .into()),
        Ok(_) => {
            let yielded = F::BLOCK_DRAFT && UNSET_DRAFT_OFF.get().is_some();
            if F::DRAFT_WORDS.contains(&DraftWord::Lookup) && !yielded {
                let why = "BLOOMERY_DRAFT is unset or off";
                bloomery_gpu_gates::bind::refuse_plain_width(&levers, Some(why))?;
            }
            Ok(None)
        }
        Err(e) => {
            let words: Vec<&str> = F::DRAFT_WORDS.iter().map(|w| w.as_str()).collect();
            Err(format!(
                "BLOOMERY_DRAFT is {} on the {} seat, not {:?}",
                words.join(" or "),
                F::FAMILY,
                e.word.as_str()
            )
            .into())
        }
    }
}

/// Whether this run drafts ([`draft_asked`]); a word it refuses, which the open names, drafts nothing.
#[cfg(feature = "mistral5")]
pub(super) fn drafting<F: Family>() -> bool {
    draft_asked::<F>(&Flags::default()).is_ok_and(|w| w.is_some())
}

/// The session of the model at `a.path` (a file, or the folder `a.folder` the common run opened)
/// on `a.place`, the step captured, the `load` record on stderr, on the calling thread, pinned to
/// the dispatcher's cpu slot when asked.
fn open_session<F: Family>(mut a: Open<Flags<F>>) -> Result<Hybrid<F>, GateError> {
    record::require(record::groups::hybrid::GROUP, "hybrid seat");
    let pinned = pin::engine(a.pin_main);
    let file: Model = match a.folder.take() {
        Some(f) => super::folder::model(f.header, f.source)?,
        None => {
            let split =
                Split::open(&a.path).map_err(|e| format!("open {}: {e}", a.path.display()))?;
            if let Some(line) = gguf::engram::companion_line(&split)? {
                eprintln!("{line}");
            }
            split.into()
        }
    };
    let mut log = Log::<F> {
        t: Instant::now(),
        opened: Duration::ZERO,
        ctx: a.ctx,
        group: a.group,
        slots: a.slots.get(),
        pin_main: a.pin_main,
        pinned,
        host_experts: 0,
        card_experts: 0,
        graph_nodes: 0,
        lane: a.lane,
        _family: PhantomData,
    };
    let machine = a.machine;
    let mut asked = draft_asked(&a.flags)?;
    if let Some(asked) = &asked
        && a.slots.get() != 1
    {
        let draft = match asked {
            Asked::Mtp(_) => format!(
                "the MTP draft (BLOOMERY_DRAFT=mtp, or unset where the {} seat drafts by default)",
                F::FAMILY
            ),
            Asked::Lookup(_) => "the lookup draft (BLOOMERY_DRAFT=lookup)".to_owned(),
            Asked::Block(_) => "the block draft (--draft-model)".to_owned(),
        };
        return Err(format!(
            "{draft} drafts one slot: --parallel {} is refused (--parallel 1, or \
             BLOOMERY_DRAFT=off)",
            a.slots
        )
        .into());
    }
    let full_kv = a.flags.kv_pair()?;
    let cfg = HybridCfg {
        place: a.plan,
        host: a.host,
        residency: a.residency,
        group: a.group,
        slots: a.slots,
        pages: a.room_pages,
        draft: asked.is_some(),
        full_kv,
        route: a.route,
        reseat: a.reseat,
    };
    if !full_kv.is_f16() {
        let unset = a.flags.cache_type_k.is_none() && a.flags.cache_type_v.is_none();
        let why = if unset {
            " (default; --cache-type-k f16 keeps every bit)"
        } else {
            ""
        };
        eprintln!("kv cache: full_layers={full_kv}{why}");
    }
    let mut block = a.flags.block.take();
    let mut loaded = match a.flags.pass.take() {
        Some((inputs, open)) => open_pass(file, (&inputs, open), &machine, (a.ctx, cfg), &mut log)?,
        None if a.ring => open_stepped_ring(file, &machine, (a.ctx, cfg), &mut log)?,
        None => {
            let args = OpenArgs {
                place: a.place.name(),
                machine: move |_| machine.clone(),
                ctx: a.ctx,
                mode: StepMode::Graph,
                cfg,
            };
            Loaded::<F::Body>::open(file, args, &mut log)?.ok_or("the open stopped at its plan")?
        }
    };
    // A draft nobody named stops no start: its failure is stated and the seat steps.
    let found = a.flags.found;
    let yielded = |what: &str, e: GateError| -> Result<(), GateError> {
        if !found {
            return Err(e);
        }
        unset_draft_off(&format!("the draft found beside the model, {what}: {e}"));
        Ok(())
    };
    if let Some(d) = &block
        && let Err(e) = d.arm(loaded.model_mut())
    {
        yielded("its tap on the model", e)?;
        (block, asked) = (None, None);
    }
    bloomery_gpu_gates::start::stage("capture");
    let mut s = loaded.ready(&mut log)?;
    if a.giveback == KvGiveback::Reset {
        F::set_kv_giveback(s.model_mut(), KvGiveback::Reset)?;
    }
    <F::Body as Batch>::Sequences::add(&mut s, a.slots)?;
    bloomery_gpu_gates::start::stage("draft");
    // The block draft's own buffers, like the slots', before the ring.
    let block = match (&asked, block) {
        (Some(Asked::Block(width)), Some(d)) => {
            let t = Instant::now();
            match d.open(&mut s, *width) {
                Ok(d) => Some((d, t.elapsed())),
                Err(e) => {
                    yielded("its open", e)?;
                    None
                }
            }
        }
        (Some(Asked::Block(_)), None) => {
            return Err("--draft-model: the start opened no draft before its plan".into());
        }
        _ => None,
    };
    bloomery_gpu_gates::start::stage("stream");
    // The expert stream after every buffer the open makes: a started ring takes the card's free
    // bytes past its keep.
    if let Some(line) = F::xstream(s.model_mut(), a.xstream, a.place, a.residency)? {
        eprintln!("{line}");
    }
    log.record(s.model())?;
    bloomery_gpu_gates::start::stage("draft");
    let drafted: Option<Box<dyn SeatDraft<F::Body>>> = match asked {
        Some(Asked::Lookup(width)) => {
            let d = F::lookup(&mut s, width)?;
            eprintln!(
                "draft: lookup, {} id a window from the prompt's and the answer's own ids \
                 (BLOOMERY_DRAFT=off runs plain steps)",
                d.width()
            );
            Some(d)
        }
        Some(Asked::Mtp(width)) => {
            let t = Instant::now();
            let d = F::mtp(&mut s, width)?;
            F::draft_record(s.model(), t.elapsed())?.eprint();
            Some(d)
        }
        Some(Asked::Block(_)) => block.map(|(d, took)| {
            eprintln!(
                "draft: {}, up to {} ids a window, opened in {:.1} s (BLOOMERY_DRAFT=off runs \
                 plain steps)",
                a.flags
                    .draft_model
                    .as_ref()
                    .map_or_else(String::new, |p| p.display().to_string()),
                d.width(),
                took.as_secs_f64()
            );
            d
        }),
        None => None,
    };
    let lane = match a.cache_ram {
        0 => None,
        _ if drafted.is_some() && !F::DRAFT_IN_STATE => None,
        ram => F::save_lane(s.model_mut(), ram)?,
    };
    bloomery_gpu_gates::start::stage("stats");
    let mut census = record::host_tier::CensusSpan::default();
    census.mark(
        "load",
        s.model()
            .body(F::NAME)?
            .host_tier()
            .and_then(record::census_of),
    );
    // The lever's value is read here, once: off, the seat keeps no statistics.
    let stats = if Levers::from_env().map_err(|e| e.to_string())?.step_stats() {
        if let Some(r) = s.model_mut().body_parts(F::NAME)?.2.residency_parts() {
            r.glue.log_passes(0);
        }
        Some(SeatStats::open(
            s.model().body(F::NAME)?.host_tier(),
            s.model().gpu(),
        )?)
    } else {
        None
    };
    bloomery_gpu_gates::start::stage("vision");
    // The encoder after the model's captures: its tower loads on the card the plan seated.
    #[cfg(feature = "vision")]
    let vision = vision_seat::open_resident(s.model().gpu().context(), a.vision.take())?;
    #[cfg(not(feature = "vision"))]
    if a.vision.is_some() {
        return Err(format!(
            "--mmproj: the {} seat is built without image input",
            F::FAMILY
        )
        .into());
    }
    Ok(Hybrid {
        s,
        ctx: a.ctx,
        drafted,
        path: a.path,
        census,
        stats,
        #[cfg(feature = "vision")]
        vision,
        giveback: a.giveback,
        room: None,
        slot: 0,
        starts: Vec::new(),
        parted: false,
        lane,
    })
}

/// The load of a family's prompt pass: the plan of the pass's `inputs` on the run's `machine` at
/// `ctx` (`app::Open::plan`, as [`Loaded::open`] plans), handed to `log`, then the body by `open`
/// with the pass's buffers under the configuration's residency, in graph mode.
fn open_pass<F: Family>(
    file: Model,
    (inputs, open): (&PlanInputs<F::H>, PassOpen<F>),
    machine: &Machine,
    (ctx, cfg): (usize, HybridCfg),
    log: &mut Log<F>,
) -> Result<Loaded<F::Body>, GateError> {
    let plan = <F::Body as app::Open>::plan(inputs, machine, ctx, &cfg)?;
    log.plan("", inputs, machine, &plan)?;
    let held = u32::try_from(plan.ctx_max)
        .map_err(|_| format!("the plan's ctx_max {} passes u32", plan.ctx_max))?;
    let mut m = open(file, &plan, inputs, cfg.host, cfg.residency)?;
    m.set_mode(StepMode::Graph);
    Ok(Loaded::from_model(m, cfg, held).watched(log.card_watch()?)?)
}

/// The stepped load of a plan that keeps the stream's ring ([`Open::ring`]): the file's inputs
/// with the ring ([`Family::with_ring`]) planned on the run's `machine` at `ctx`, as the run's plan
/// of the same inputs was, and loaded by the body's own open ([`app::Open::open`]).
fn open_stepped_ring<F: Family>(
    file: Model,
    machine: &Machine,
    (ctx, cfg): (usize, HybridCfg),
    log: &mut Log<F>,
) -> Result<Loaded<F::Body>, GateError> {
    let mut inputs = <F::Body as app::Open>::inputs(file.header())?;
    <F::Body as app::Open>::configure_inputs(&mut inputs, &cfg)?;
    let inputs = F::with_ring(inputs)?;
    let by = cfg.clone();
    let open: PassOpen<F> = Box::new(move |file, plan, inputs, _, _| {
        <F::Body as app::Open>::open(file, inputs, plan, &by)
    });
    open_pass(file, (&inputs, open), machine, (ctx, cfg), log)
}

impl<F: Family> Hybrid<F> {
    /// The `host yield` records of the host K/V's growth the call asked for, on stderr; nothing
    /// (and no allocation) on a call that yielded none.
    fn print_host_yields(&mut self) -> Result<(), GateError> {
        for m in F::host_yields(self.s.model_mut())? {
            record::host_yield(&m).eprint();
        }
        Ok(())
    }

    /// The `kv room` line of the family's rooms ([`Family::rooms`]) when the bytes their pages hold moved
    /// since the last one, behind the family's word on a prompt call ([`Family::prompt_note`]); a hybrid
    /// body's slots share no page.
    fn print_room(&mut self) -> Result<(), GateError> {
        if let Some(note) = F::prompt_note(self.s.model_mut())? {
            eprintln!("{}: {note}", F::NAME);
        }
        let Some((card, host, layout)) = F::rooms(self.s.model().body(F::NAME)?) else {
            return Ok(());
        };
        if self.room.replace((card, host)) != Some((card, host)) {
            Record::new(&record::KV_ROOM)
                .u("slot", self.slot)
                .u("positions", self.s.pos())
                .u("mapped_bytes", card)
                .u("shared_bytes", 0u64)
                .u("kv_host_bytes", host)
                .u("layout_bytes", layout)
                .eprint();
        }
        Ok(())
    }

    /// The start of a pass the statistics time: the clock where `BLOOMERY_STEP_STATS` is on,
    /// none where it is off.
    fn clock(&self) -> Option<Instant> {
        self.stats.is_some().then(Instant::now)
    }

    /// The `residency pass` records of the boundaries the last call made, on stderr; nothing on a
    /// load with no machine, or with `BLOOMERY_STEP_STATS` off, which keeps no report.
    fn print_passes(&mut self) -> Result<(), GateError> {
        if let Some(r) = (self.s.model_mut().body_parts(F::NAME)?.2).residency_parts() {
            for (kind, report) in r.glue.take_passes() {
                record::residency_pass_of(kind, &report).eprint();
            }
        }
        Ok(())
    }

    /// The `stat step` record of the pass that began at `began` ([`Hybrid::clock`]) and its
    /// residency boundaries; nothing with the lever off.
    fn counted(&mut self, began: Option<Instant>) -> Result<(), GateError> {
        if self.stats.is_some() {
            self.print_passes()?;
        }
        let (Some(stats), Some(began)) = (self.stats.as_mut(), began) else {
            return Ok(());
        };
        let wall = began.elapsed();
        let m = self.s.model();
        stats.step(m.body(F::NAME)?.host_tier(), m.gpu(), wall)
    }

    /// The `stat summary` of the passes since the last one, on stderr: before a prompt call and
    /// at the close.
    fn flush_stats(&mut self) {
        if let Some(stats) = self.stats.as_mut() {
            stats.flush();
        }
    }

    /// After a prompt call: the statistics read again, so the next pass's deltas leave the
    /// call's counters out; the call's residency boundaries first.
    fn rebase_stats(&mut self) -> Result<(), GateError> {
        if self.stats.is_some() {
            self.print_passes()?;
        }
        let Some(stats) = self.stats.as_mut() else {
            return Ok(());
        };
        if let Some(said) = F::prompt_stat(self.s.model_mut())? {
            said.eprint();
        }
        if let Some(did) = <F::Body as Batch>::take_reseat(self.s.model_mut()) {
            record::reseat(&did).eprint();
        }
        let m = self.s.model();
        stats.rebase(m.body(F::NAME)?.host_tier(), m.gpu())
    }
}

impl<F: Family> Seat for Hybrid<F> {
    fn slots(&self) -> usize {
        <F::Body as Batch>::Sequences::count(&self.s)
    }

    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        <F::Body as Batch>::Sequences::select(&mut self.s, slot)?;
        self.slot = slot;
        Ok(())
    }

    fn pos(&self) -> usize {
        self.s.model().pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    /// The prompt in batches (`app::Prompt for Body`), the argmax after the
    /// last;
    /// the `tier census` records of the steps since the last prompt and of
    /// this one, then the `nvtier` record.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        self.prompt_call(ids, CallEnd::Argmax)
    }

    /// [`Seat::prefill`] ending as `end` asks: a closing call is the body's own, any other runs
    /// the head and reads its argmax.
    fn prompt_call(&mut self, ids: &[u32], end: CallEnd) -> Result<u32, GateError> {
        let end = match end {
            CallEnd::Close => end,
            CallEnd::Unread | CallEnd::Argmax => CallEnd::Argmax,
        };
        self.census.steps(self.s.model().body(F::NAME)?.host_tier());
        self.flush_stats();
        let parted = std::mem::take(&mut self.parted);
        if F::TURNS {
            let starts = std::mem::take(&mut self.starts);
            if !parted {
                F::turns(self.s.model_mut(), &starts, ids.len())?;
            }
        }
        let next = match self.drafted.as_mut() {
            Some(d) => d.prompt_call(&mut self.s, ids, end)?,
            None => call_token(
                end,
                <F::Body as Prompt>::prompt_call(self.s.model_mut(), ids, end)?,
            )?,
        };
        self.s
            .card_check(model::placement::card_made::CardPhase::FirstPrompt)?;
        self.census
            .prompt(self.s.model().body(F::NAME)?.host_tier());
        self.print_host_yields()?;
        self.print_room()?;
        self.rebase_stats()?;
        Ok(next)
    }

    /// A prompt's last call with its last id the call's last row where the body folds it
    /// ([`Prompt::closes`]), the target's row read after it; else the call less that id and its
    /// step ([`prefill_closing`]).
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        let closes = <F::Body as Prompt>::closes(self.s.model(), ids.len())?;
        prefill_closing(self, ids, row, closes)
    }

    /// The resident encoder's media description ([`vision_seat::Resident::media`]); `None`
    /// without `--mmproj`, a seat that takes no image.
    #[cfg(feature = "vision")]
    fn media_model(&self) -> Option<SharedMediaModel> {
        self.vision.as_ref().map(vision_seat::Resident::media)
    }

    /// The draft that has no media call ([`SeatDraft::takes_media`]), else the family's word on its
    /// load ([`Family::media_refusal`]).
    #[cfg(feature = "vision")]
    fn media_refusal(&self) -> Option<String> {
        self.vision.as_ref()?;
        if self.drafted.as_ref().is_some_and(|d| !d.takes_media()) {
            return Some(format!(
                "the {} seat's draft has no media call; start with BLOOMERY_DRAFT=off",
                F::FAMILY
            ));
        }
        F::media_refusal(&self.s)
    }

    /// The family's media prompt call ([`Family::prompt_media`]) with the records and the card
    /// check of [`Seat::prefill`]. Refused by name: no `--mmproj`, and the in-file draft, whose
    /// window has no media call.
    #[cfg(feature = "vision")]
    fn prefill_media(&mut self, ids: &[u32], feeds: &[MediaFeed]) -> Result<u32, GateError> {
        if feeds.is_empty() {
            return self.prefill(ids);
        }
        if let Some(why) = self.media_refusal() {
            return Err(why.into());
        }
        let Some(v) = self.vision.as_mut() else {
            return Err("no --mmproj: this seat serves no image".into());
        };
        self.census.steps(self.s.model().body(F::NAME)?.host_tier());
        if let Some(stats) = self.stats.as_mut() {
            stats.flush();
        }
        let next = F::prompt_media(&mut self.s, v, ids, feeds)?;
        if let Some(d) = self.drafted.as_mut() {
            d.media_prompted();
        }
        self.s
            .card_check(model::placement::card_made::CardPhase::FirstPrompt)?;
        self.census
            .prompt(self.s.model().body(F::NAME)?.host_tier());
        self.print_host_yields()?;
        self.print_room()?;
        self.rebase_stats()?;
        Ok(next)
    }

    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        let began = self.clock();
        let next = match self.drafted.as_mut() {
            Some(d) => d.step(&mut self.s, last)?,
            None => self.s.model_mut().step(&[last])?,
        };
        self.s
            .card_check(model::placement::card_made::CardPhase::FirstStep)?;
        self.print_host_yields()?;
        self.counted(began)?;
        Ok(next)
    }

    /// A round of several slots' steps, each row the bits of its slot's own step: passes of the body where it
    /// runs their rows together ([`Family::ONE_PASS`]), else a slot after another
    /// ([`rounds::step_round`]). A drafted load serves one slot, so its one row is its draft's step.
    fn step_slots(&mut self, rows: &mut [SlotStep]) -> Result<(), String> {
        let one_pass = F::ONE_PASS && self.drafted.is_none();
        rounds::step_round(
            self,
            one_pass,
            rows,
            |h, rows| {
                let began = h.clock();
                let passes = F::step_rows(&mut h.s, rows)?;
                // A pass leaves slot 0 selected.
                h.slot = 0;
                h.s.card_check(model::placement::card_made::CardPhase::FirstStep)?;
                h.counted(began)?;
                Ok(passes)
            },
            Hybrid::print_host_yields,
        )
    }

    fn step_row(&mut self, last: u32, row: &mut [f32]) -> Result<u32, GateError> {
        match self.drafted.as_mut() {
            Some(d) => {
                let began = self.stats.is_some().then(Instant::now);
                let arg = d.step_row(&mut self.s, last, row)?;
                self.counted(began)?;
                Ok(arg)
            }
            None => {
                let arg = self.step(last)?;
                self.logits_into(row)
                    .map_err(|e| format!("logits of the step: {e}"))?;
                Ok(arg)
            }
        }
    }

    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        Ok(self.s.model().logits_into(row)?)
    }

    fn slot_drafts(&self) -> bool {
        self.drafted.as_ref().is_some_and(|d| d.drafts())
    }

    fn drafts_sampled(&self) -> bool {
        self.drafted.as_ref().is_some_and(|d| d.drafts_sampled())
    }

    /// The draft's declaration ([`SeatDraft::steps_answer_tail`]); false on the plain path.
    fn steps_answer_tail(&self) -> bool {
        self.drafted.as_ref().is_some_and(|d| d.steps_answer_tail())
    }

    /// The vocabulary's end ids into the session, whose windows keep no row past one they take
    /// (`app::Session::set_answer_ends`), and to a draft that walks its own
    /// ([`SeatDraft::answer_ends`]): a drafted answer that ends on one leaves its steps' sequence.
    fn answer_ends(&mut self, ids: &[u32]) {
        self.s.set_answer_ends(ids);
        if let Some(d) = self.drafted.as_mut() {
            d.answer_ends(ids);
        }
    }

    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, GateError> {
        match self.drafted.as_mut() {
            Some(d) => {
                let began = self.stats.is_some().then(Instant::now);
                let drafted = d.pass(&mut self.s, last, out)?;
                self.counted(began)?;
                Ok(drafted)
            }
            None => {
                out.push(self.step(last)?);
                Ok(Drafted::default())
            }
        }
    }

    fn pass_rows(&self) -> usize {
        self.drafted.as_ref().map_or(1, |d| d.pass_rows(&self.s))
    }

    fn pass_sampled(
        &mut self,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        match self.drafted.as_mut() {
            Some(d) => {
                let began = self.stats.is_some().then(Instant::now);
                let drafted = d.pass_sampled(&mut self.s, last, history, sampler, best, out)?;
                self.counted(began)?;
                Ok(drafted)
            }
            None => Err("this seat does not draft a sampled request".into()),
        }
    }

    fn gave_back_bytes(&self) -> Option<u64> {
        F::gave_back_bytes(self.s.model())
    }

    /// The model's reset ([`GpuModel::reset`]), the draft started over with it under a draft.
    fn reset(&mut self) -> Result<(), GateError> {
        let t = Instant::now();
        match self.drafted.as_mut() {
            Some(d) => d.reset(&mut self.s)?,
            None => self.s.model_mut().reset()?,
        }
        if self.giveback == KvGiveback::Reset {
            F::note_giveback(self.s.model_mut(), t.elapsed())?;
        }
        self.print_room()
    }

    /// The session's cut (`app::Keep`), which takes only a position
    /// [`Seat::keep`] granted; any other is refused by name. Under a draft the draft's store
    /// stays through the cut's own position ([`SeatDraft::cut`]).
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        match self.drafted.as_mut() {
            Some(d) => d.cut(&mut self.s, pos),
            None => Ok(self.s.cut(pos)?),
        }
    }

    /// `/props`' `engine.draft` under a draft ([`SeatDraft::props`]), and whether a request that
    /// samples drafts too (`sampled`, [`SeatDraft::drafts_sampled`]).
    fn props(&self, mut p: EngineProps) -> EngineProps {
        if let Some(d) = &self.drafted {
            p = d.props(p, &self.path);
            p.draft_sampled = Some(d.drafts_sampled());
        }
        p
    }

    /// The model's rule (`app::Keep for Body`) and the sentence that kept
    /// less: every held position, the empty model, or a checkpoint; under a draft, the draft's
    /// own cut rule over it ([`SeatDraft::keep`]).
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        let body = |m| self.s.keep_query(m);
        match self.drafted.as_ref() {
            Some(d) => d.keep(&self.s, n, &body),
            None => body(n),
        }
    }

    /// Nowhere: no prompt call is cut for a prefix a later request keeps. A body that keeps one takes its
    /// checkpoint inside the call ([`Family::TURNS`]).
    fn splits(&self, _first: usize, _end: usize, _marks: &[usize]) -> Vec<usize> {
        Vec::new()
    }

    /// The family's ([`Family::prompt_passes`]) on a load that drafts nothing: a draft's prompt call lays
    /// its own rows beside the target's, over the whole call.
    fn prompt_passes(&self) -> Option<NonZeroUsize> {
        if self.drafted.is_some() {
            return None;
        }
        F::prompt_passes(self.s.model())
    }

    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        marks: &[usize],
    ) -> Result<usize, GateError> {
        if self.drafted.is_some() {
            return Ok(call.end);
        }
        let ask = PartAsk {
            slot: self.slot,
            call,
            at,
            marks,
        };
        let end = F::prompt_part(self.s.model_mut(), &ask)?;
        self.parted = true;
        Ok(end)
    }

    fn takes_marks(&self) -> bool {
        F::TURNS
    }

    fn marks(&mut self, marks: &[usize]) {
        marks.clone_into(&mut self.starts);
    }

    /// The family's host bytes of a snapshot ([`Family::snapshot_size`]); none under a draft whose
    /// store the state does not carry.
    fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
        if self.drafted.is_some() && !F::DRAFT_IN_STATE {
            return Ok(None);
        }
        F::snapshot_size(self.s.model_mut())
    }

    /// The family's sequence state ([`Family::snapshot`]), refused by name under a draft whose
    /// store the state does not carry ([`Family::DRAFT_IN_STATE`]); a family with no prompt cache never reaches it (budget 0).
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
        self.no_draft("a snapshot")?;
        F::snapshot(self.s.model_mut())
    }

    /// Whether the snapshots copy on the lane: the seat holds one.
    fn snapshots_async(&self) -> bool {
        self.lane.is_some()
    }

    /// The family's state copied on the lane ([`Family::snapshot_begin`]); without a lane, the snapshot
    /// on the call.
    fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
        self.no_draft("a snapshot")?;
        match &self.lane {
            Some(lane) => F::snapshot_begin(self.s.model_mut(), lane),
            None => Ok(Pending::landed(F::snapshot(self.s.model_mut())?)),
        }
    }

    fn resume(&mut self, state: &dyn Saved) -> Result<(), GateError> {
        self.no_draft("a resume")?;
        F::resume(self.s.model_mut(), state)?;
        self.resumed();
        Ok(())
    }

    fn resume_prefix(&mut self, state: &dyn Saved, n: usize) -> Result<usize, GateError> {
        self.no_draft("a resume")?;
        let at = F::resume_prefix(self.s.model_mut(), state, n)?;
        self.resumed();
        Ok(at)
    }

    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        self.no_draft("a cache file entry").map_err(draft_refusal)?;
        F::read_saved(self.s.model_mut(), state, n_tokens)
    }

    fn save_state(&mut self, out: &mut dyn Write) -> Result<u64, StateError> {
        self.no_draft("a slot save").map_err(draft_refusal)?;
        F::save_state(self.s.model_mut(), out)
    }

    fn restore_state(&mut self, input: &mut dyn Read) -> Result<usize, StateError> {
        self.no_draft("a slot restore").map_err(draft_refusal)?;
        let n = F::restore_state(self.s.model_mut(), input)?;
        self.resumed();
        Ok(n)
    }

    /// Whether the seat counts its rounds of several slots and prints its `stat step` records:
    /// `BLOOMERY_STEP_STATS`, read at the load ([`open_session`]).
    fn step_stats(&self) -> bool {
        self.stats.is_some()
    }

    fn close(&mut self) -> Result<(), GateError> {
        if let Some(d) = self.drafted.as_mut() {
            d.close();
        }
        self.flush_stats();
        Ok(self.s.model_mut().close_nodes()?)
    }

    fn note(note: &CacheNote) {
        note_line(F::NAME, note);
    }
}

/// Why the seat takes no sequence state: it runs no prompt cache.
fn no_cache<F: Family>() -> String {
    format!("the {} seat runs no prompt cache", F::FAMILY)
}

impl<F: Family> Hybrid<F> {
    /// Tell the draft the sequence was put back under it ([`SeatDraft::resumed`]).
    fn resumed(&mut self) {
        if let Some(d) = self.drafted.as_mut() {
            d.resumed();
        }
    }

    /// Refused by name under a draft, unless the state carries it ([`Family::DRAFT_IN_STATE`]): a sequence state does not carry the draft's
    /// store, so a state taken or put back beside a draft would leave it standing elsewhere. A
    /// family with no cache format is the family's own refusal's ([`Family::snapshot`] and the
    /// other hooks refuse by name), so its drafted seat answers as it always has.
    fn no_draft(&self, what: &str) -> Result<(), GateError> {
        if F::CACHE_FORMAT.is_some() && self.drafted.is_some() && !F::DRAFT_IN_STATE {
            return Err(GpuError::shape(
                F::NAME,
                format!(
                    "{what} under BLOOMERY_DRAFT=mtp: the {} seat's state does not carry the \
                     draft's store",
                    F::FAMILY
                ),
            )
            .into());
        }
        Ok(())
    }
}

/// A refusal of [`Hybrid::no_draft`] as the slot and cache files carry it: the request's.
fn draft_refusal(e: GateError) -> StateError {
    StateError::Format(e.to_string())
}

impl<F: Family> Tiered for Hybrid<F> {
    type H = F::H;
    type Flags = Flags<F>;

    const NAME: &'static str = F::NAME;
    const USAGE: &'static str = F::USAGE;
    const ACTS_ON: &'static [&'static str] = F::ACTS_ON;
    const ALIAS: &'static str = F::ALIAS;

    fn alias(inputs: &PlanInputs<F::H>) -> &'static str {
        F::alias(inputs)
    }
    fn identity_word(inputs: &PlanInputs<F::H>) -> Option<&'static str> {
        F::identity_word(inputs)
    }
    const FAMILY: &'static str = F::FAMILY;
    const SERVES: &'static str = F::SERVES;
    const TIER_RULE: TierRule = F::TIER_RULE;
    const CACHE_FORMAT: Option<&'static str> = F::CACHE_FORMAT;
    const CTX_KEEPS: Option<(u64, u64)> = F::CTX_KEEPS;
    const GIVES_BACK: bool = F::GIVES_BACK;
    const RESIDENT: bool = <<F::Body as Batch>::Sequences as SequenceSlots<F::Body>>::RESIDENT;
    const ONE_PASS: bool = F::ONE_PASS;

    fn accepts(arch: Arch) -> bool {
        F::accepts(arch)
    }

    fn read(split: &Split) -> Result<PlanInputs<F::H>, PlacementError> {
        F::read(split)
    }

    fn read_model(path: &Path) -> Result<tiered::Read, GateError> {
        F::read_model(path)
    }

    const TEMPLATE: Option<&'static str> = F::TEMPLATE;
    const TURNS: bool = F::TURNS;

    fn group(levers: &Levers) -> usize {
        F::group(levers)
    }

    fn narrower<'a>(
        levers: &Levers,
        now: PromptKeep,
        inputs: &'a PlanInputs<Self::H>,
        plan: impl FnOnce() -> Option<(Plan<'a>, bool)>,
    ) -> Result<Option<(PromptKeep, String)>, GateError> {
        F::narrower(levers, now, inputs, plan)
    }

    fn configure(inputs: &mut PlanInputs<Self::H>, group: usize) -> Result<(), GateError> {
        F::configure(inputs, group)
    }

    fn configure_undrafted(
        inputs: &mut PlanInputs<Self::H>,
        flags: &Flags<F>,
        group: usize,
    ) -> Result<(), GateError> {
        let kv = flags.kv_pair()?;
        if !kv.is_f16() {
            inputs.kv = inputs.kv.clone().with_cache_kv(kv)?;
        }
        Self::configure(inputs, group)
    }

    fn tighter(flags: &Flags<F>) -> Vec<KvSideFmt> {
        match flags.kv_pair().map(|kv| kv.k) {
            Ok(KvSideFmt::F16) if F::KV_QUANT => vec![KvSideFmt::Q8_0, KvSideFmt::Hq4],
            Ok(KvSideFmt::Q8_0) if F::KV_QUANT => vec![KvSideFmt::Hq4],
            _ => Vec::new(),
        }
    }

    fn ctx_note(flags: &Flags<F>) -> Option<&'static str> {
        if !F::KV_QUANT {
            return None;
        }
        match flags.kv_pair().ok()?.k {
            KvSideFmt::F16 => Some(
                "; the same card holds more positions with --cache-type-k q8_0, and more still with hq4",
            ),
            KvSideFmt::Q8_0 => Some("; the same card holds more positions with --cache-type-k hq4"),
            _ => None,
        }
    }

    fn configure_flags(
        inputs: &mut PlanInputs<Self::H>,
        flags: &Flags<F>,
        group: usize,
    ) -> Result<(), GateError> {
        Self::configure_undrafted(inputs, flags, group)?;
        if draft_asked(flags)?.is_some() {
            match <F::Body as Batch>::configure_draft(inputs) {
                Err(e) if unset_draft_on::<F>() => {
                    unset_draft_off(&format!("the draft's reserve is refused: {e}"));
                }
                r => r?,
            }
        }
        Ok(())
    }

    fn block_draft(
        flags: &mut Flags<F>,
        split: &Split,
        inputs: &PlanInputs<F::H>,
    ) -> Result<Option<BlockDraftBytes>, GateError> {
        let Some(Asked::Block(_)) = draft_asked(flags)? else {
            return Ok(None);
        };
        match (&flags.block, &flags.draft_model) {
            (Some(_), _) => {}
            (None, Some(path)) => {
                let d = F::block_draft(path, NamedBy::Flag, split, inputs)
                    .map_err(|e| format!("--draft-model {}: {e}", path.display()))?;
                flags.block = Some(d);
            }
            (None, None) => {
                let (path, d) = block_draft_beside::<F>(split, inputs).map_err(|refused| {
                    let why = match refused.is_empty() {
                        true => "no draft lies beside the model".to_owned(),
                        false => refused.join("; "),
                    };
                    format!("BLOOMERY_DRAFT=dspark: {why} (--draft-model names one)")
                })?;
                eprintln!("draft: {} found beside the model", path.display());
                (flags.draft_model, flags.block) = (Some(path), Some(d));
            }
        }
        Ok(flags.block.as_ref().map(|d| d.room()))
    }

    fn check_ctx(inputs: &PlanInputs<Self::H>, ctx: usize) -> Result<(), GateError> {
        F::check_ctx(inputs, ctx)
    }

    fn settle_unset_draft(
        flags: &mut Flags<F>,
        split: &Split,
        inputs: &PlanInputs<F::H>,
        (parallel, auto): (Option<usize>, bool),
    ) {
        if !draft_unset() {
            return;
        }
        if F::BLOCK_DRAFT && flags.draft_model.is_none() {
            find_block_draft(flags, (split, inputs), (parallel, auto));
        }
        match F::unset_draft() {
            UnsetDraft::Plain => {}
            UnsetDraft::NoLayer => unset_draft_off("the file carries no MTP layer"),
            UnsetDraft::Layer if auto => {
                unset_draft_off("--parallel auto: the draft serves one slot");
            }
            UnsetDraft::Layer => {
                if let Some(n) = parallel.filter(|&n| n > 1) {
                    unset_draft_off(&format!("--parallel {n}: the draft serves one slot"));
                }
            }
        }
    }

    fn drop_unset_draft(flags: &mut Flags<F>, why: &dyn std::fmt::Display) -> bool {
        let found = flags.found;
        if found {
            (flags.found, flags.draft_model, flags.block) = (false, None, None);
            // A pass planned while the draft held its room is not the next plan's.
            flags.pass = None;
        }
        let on = found || unset_draft_on::<F>();
        if on {
            unset_draft_off(&format!(
                "the plan with the draft's reserve is refused: {why}"
            ));
        }
        on
    }

    fn found_draft(flags: &Flags<F>) -> bool {
        flags.found
    }

    /// One slot under a draft: it follows one sequence.
    fn default_slots(flags: &Flags<F>) -> Result<usize, GateError> {
        Ok(if draft_asked(flags)?.is_some() {
            1
        } else {
            DEFAULT_SLOTS
        })
    }

    fn prefill_steps(flags: &Flags<F>) -> bool {
        flags.prefill == Some(Prefill::Steps)
    }

    /// The common machine's pick ([`tiered::residency_pick`]) with the seat's prompt feed: a
    /// step-fed body is `off` unset and refuses any other word by name.
    fn residency(
        levers: &Levers,
        flags: &Flags<F>,
        place: Place,
        plan: &Plan<'_>,
    ) -> Result<Option<ResidencyPick>, GateError> {
        if !F::RESIDENCY || (!F::RESIDENCY_UNSET_RUNS && levers.residency().is_none()) {
            return Ok(None);
        }
        let steps = Self::prefill_steps(flags);
        let feed = (steps, F::RESIDENCY_SERVING);
        tiered::residency_pick(levers, place, plan, feed, Self::UNHOSTED_POOL).map(Some)
    }

    /// `--prefill pass|steps`, for a family whose body has a prompt pass, and `--draft-model`
    /// ([`DRAFT_MODEL`]) for one with a block draft; any other word, and either flag on a family
    /// without its part, refused by name.
    fn flags(flag: &str, value: &str, out: &mut Flags<F>) -> Result<bool, GateError> {
        // A family that keeps a prompt cache takes `--cache-ram`, the common parser's to hold.
        if F::CACHE_FORMAT.is_some() && tiered::takes_cache_ram(flag) {
            return Ok(true);
        }
        if F::TABLES_FILE && flag == gguf::engram::COMPANION_FLAG {
            return Ok(true);
        }
        if F::KV_QUANT {
            match flag {
                "--cache-type-k" | "-ctk" => {
                    KvSideFmt::parse(value).ok_or_else(|| {
                        format!(
                            "--cache-type-k takes {}, not {value:?}",
                            KvSideFmt::VALID_WORDS
                        )
                    })?;
                    out.cache_type_k = Some(value.to_owned());
                    return Ok(true);
                }
                "--cache-type-v" | "-ctv" => {
                    KvSideFmt::parse(value).ok_or_else(|| {
                        format!(
                            "--cache-type-v takes {}, not {value:?}",
                            KvSideFmt::VALID_WORDS
                        )
                    })?;
                    out.cache_type_v = Some(value.to_owned());
                    return Ok(true);
                }
                _ => {}
            }
        }
        if DRAFT_MODEL.contains(&flag) {
            if !F::BLOCK_DRAFT {
                return Err(
                    format!("{flag}: the {} seat takes no draft checkpoint", F::FAMILY).into(),
                );
            }
            out.draft_model = Some(value.into());
            return Ok(true);
        }
        if flag != "--prefill" {
            // The image flags are llama-server's; a family with no projector takes none of them.
            if F::PROJECTORS.is_empty() {
                return Ok(false);
            }
            return out.vision.take(flag, &mut std::iter::once(value));
        }
        if !F::PASS {
            return Err(format!("--prefill: the {} body has no prompt pass", F::FAMILY).into());
        }
        out.prefill = Some(match value {
            "pass" => Prefill::Pass,
            "steps" => Prefill::Steps,
            other => return Err(format!("--prefill is pass or steps, not {other}").into()),
        });
        Ok(true)
    }

    /// The family's prompt-cache budget ([`Family::cache_budget`]), 0 for a family with none.
    fn cache_budget(
        _flags: &Flags<F>,
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs<F::H>,
    ) -> Result<u64, GateError> {
        F::cache_budget(ram, plan, pool, slot_ctx, inputs)
    }

    /// The family's pass at `ctx` ([`Family::pass`]), its open kept in `flags` for the engine
    /// thread: unless `--prefill steps` asks the stepped load, which plans nothing more. A plan
    /// that holds no pass steps the prompt and says why, refused by name under `--prefill pass`.
    fn pass_plan(
        flags: &mut Flags<F>,
        inputs: &PlanInputs<F::H>,
        ring: Option<&PlanInputs<F::H>>,
        place: Place,
        ctx: usize,
        build: &BuildMachine<'_>,
        attempt: &PassAttempt<'_, F::H>,
    ) -> Result<Option<Walk<F::H>>, GateError> {
        if !F::PASS {
            return Ok(None);
        }
        if flags.prefill == Some(Prefill::Steps) {
            return Ok(Some(Walk::Steps("--prefill steps".to_owned())));
        }
        match beside_ring((ring, inputs), |i| F::pass(i, place, ctx, build, attempt))? {
            Ok((plan, open)) => {
                flags.pass = Some((plan.inputs.clone(), open));
                Ok(Some(Walk::Pass(Box::new(plan))))
            }
            Err(why) if flags.prefill == Some(Prefill::Pass) => {
                Err(format!("--place {} --prefill pass: {why}", place.name()).into())
            }
            Err(why) => Ok(Some(Walk::Steps(why))),
        }
    }

    fn think(inputs: &PlanInputs<Self::H>) -> Result<Option<ThinkTags>, GateError> {
        F::think_tags(inputs)
    }

    fn prompt_rule(split: &Split) -> Result<Option<PromptRule>, GateError> {
        F::prompt_rule(split)
    }

    fn unread(split: &Split) -> Result<Vec<u32>, GateError> {
        F::unread(split)
    }

    const PROJECTORS: &'static [&'static str] = F::PROJECTORS;

    /// The image flags of a family that takes images ([`Family::PROJECTORS`]); `None` otherwise.
    fn vision(flags: &Flags<F>) -> Option<&vision_seat::Flags> {
        (!F::PROJECTORS.is_empty()).then_some(&flags.vision)
    }

    fn text_facts(inputs: &PlanInputs<Self::H>) -> Result<TextFacts, GateError> {
        F::text_facts(inputs)
    }

    fn ring(levers: &Levers, place: Place) -> bool {
        F::ring(levers, place)
    }

    fn with_ring(inputs: PlanInputs<Self::H>) -> Result<PlanInputs<Self::H>, GateError> {
        F::with_ring(inputs)
    }

    fn tier_batch(
        place: Place,
        inputs: &PlanInputs<Self::H>,
    ) -> Result<Option<TierBatchBytes>, GateError> {
        F::tier_batch(place, inputs)
    }

    fn register(args: &[String]) {
        F::register(args);
    }

    fn listening() -> Record {
        F::listening()
    }

    fn plan_levers(inputs: &PlanInputs<F::H>, levers: &mut PlanLevers) -> Result<(), GateError> {
        F::plan_levers(inputs, levers)
    }

    fn open(a: Open<Self::Flags>) -> Result<Self, GateError> {
        open_session(a)
    }
}

/// What `ask` answers of the inputs that keep the stream's ring (`ring`, where the load keeps it),
/// else of the `plain` inputs: a pass the ring leaves no room is asked again without it, the ring's
/// refusal printed, and the plain answer is the seat's.
fn beside_ring<I, P>(
    (ring, plain): (Option<&I>, &I),
    mut ask: impl FnMut(&I) -> Result<Result<P, String>, GateError>,
) -> Result<Result<P, String>, GateError> {
    if let Some(ring) = ring {
        match ask(ring)? {
            Ok(pass) => return Ok(Ok(pass)),
            Err(why) => eprintln!(
                "xstream ring: the pass has no room beside it, so it plans without: {why}"
            ),
        }
    }
    ask(plain)
}

/// Loads the model, and the embedding model `side` names beside it, and serves
/// until the listener or the engine fails; `Ok` carries why the server ended.
pub fn run<F: Family>(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    tiered::run::<Hybrid<F>>(args, side)
}

/// The seat's levers (unless `read_levers` is false) and flags, checked before the model is fetched
/// ([`tiered::check`]).
pub fn check<F: Family>(
    args: &[String],
    read_levers: bool,
) -> Result<
    bloomery_gpu_gates::bind::CheckedSeat<impl bloomery_gpu_gates::bind::HoldsCache>,
    GateError,
> {
    tiered::check::<Hybrid<F>>(args, read_levers)
}

#[cfg(test)]
mod tests {
    use bloomery_gpu_gates::GateError;

    use super::beside_ring;

    /// The pass of a load that keeps the stream's ring is asked of the ring's inputs first (the
    /// pass's bytes, the ring's after them), and where the ring leaves it no room of the plain
    /// ones; a load that keeps no ring asks the plain inputs alone, and no room anywhere is the
    /// plain inputs' reason. An error is the seat's, not a rung to step down from. Mutants: the
    /// plain inputs asked first (the ring never wins), the ring's refusal returned in the plain's
    /// place.
    #[test]
    fn a_pass_beside_the_ring_steps_down_to_the_plain_pass() {
        let fits = |held: &'static [&'static str]| {
            move |i: &&'static str| -> Result<Result<&'static str, String>, GateError> {
                Ok(if held.contains(i) {
                    Ok(*i)
                } else {
                    Err(format!("{i} has no room"))
                })
            }
        };
        let (ring, plain) = ("ring", "plain");
        let ask = |kept: Option<&&'static str>, held| beside_ring((kept, &plain), fits(held));
        assert_eq!(ask(Some(&ring), &["ring", "plain"]).unwrap(), Ok("ring"));
        assert_eq!(ask(Some(&ring), &["plain"]).unwrap(), Ok("plain"));
        assert_eq!(ask(None, &["ring", "plain"]).unwrap(), Ok("plain"));
        assert_eq!(
            ask(Some(&ring), &[]).unwrap(),
            Err("plain has no room".to_owned()),
            "the plain inputs' reason is the seat's"
        );
        let mut asked = Vec::new();
        let _ = beside_ring((None, &plain), |i: &&str| {
            asked.push(*i);
            Ok(Ok::<&str, String>(*i))
        });
        assert_eq!(asked, ["plain"], "no ring kept, none asked");
        let e = beside_ring((Some(&ring), &plain), |_: &&str| {
            Err::<Result<&str, String>, GateError>("a refusal".into())
        })
        .expect_err("an error ends the ask");
        assert!(e.to_string().contains("a refusal"), "{e}");
    }
}
