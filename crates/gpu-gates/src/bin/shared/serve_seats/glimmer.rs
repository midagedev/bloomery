//! `bloomery-serve --model glimmer` — the llama-server-compatible HTTP API on Muse Glimmer 1.5's
//! body (`crates/gpu-glimmer`): a `muse-glimmer` GGUF file (Meta's Q4_K) or the NVFP4 checkpoint
//! folder, its whole trunk on one card, or for a GGUF file the card does not hold its first layers on
//! the host ([`bloomery_gpu_glimmer::host`], `--host-layers N|auto`) and the rest on the card, serving one or more resident sequences (`--parallel N|auto`)
//! with optional host-RAM prompt caching (`--cache-ram`). The load is
//! `GlimmerBody::open_placed_slots`; the prompt is the body's pass (units of up to `BLOOMERY_PASS_ROWS`
//! rows over the by-name gemvs) and the decode the captured step.
//!
//!     bloomery-serve --model glimmer [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host H] [--port P] [--ctx C] [--alias NAME] [--chat-template-file PATH]
//!                    [--place W] [--plan] [--parallel N|auto] [--slot-ctx S] [--cache-ram MIB]
//!                    [--cache-type-k|-ctk FMT] [--cache-type-v|-ctv FMT] [--host-layers N|auto]
//!                    [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache]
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
//! - The body holds `N` resident sequences (`--parallel N|auto`, switched by pointer swap in
//!   [`GlimmerBody`]'s `Slots` impl; `BLOOMERY_DRAFT=dspark` serves one slot as its window is one
//!   sequence's, while plain and `BLOOMERY_DRAFT=lookup` serve every resident slot). A round of
//!   several busy slots is one pass of their rows ([`bloomery_gpu_glimmer::slots`]), cut at eight,
//!   on a load that runs it ([`rounds_one_pass`]): the whole trunk on the card, `BLOOMERY_PREFILL`
//!   unset or `batch`, no draft. Every other load steps a slot after another. The pass's rows take
//!   the arms a verify's do, whose rounding differs from the step's, so a chat's reply can part from
//!   the one it gets alone; under `BLOOMERY_SLOT_ROWS=exact` each row is its step's.
//! - The prompt is the body's pass ([`bloomery_gpu_glimmer::pass`]), under `BLOOMERY_PREFILL` as
//!   `generate` reads it: unset or `batch`, the bytes of the pass ([`shape_of`]) are the plan's
//!   prompt reserve ([`bloomery_gpu_glimmer::prefill_inputs_shaped`]), so the context is chosen on a plan
//!   that holds them; `steps`, one decode step an id and no reserve. The `prompt_pass` record or the
//!   line `prompt steps: BLOOMERY_PREFILL=steps` says which. A low-bit file's units read NVFP4 made of its
//!   matrices on the card where `BLOOMERY_PASS_WEIGHTS` is unset and the card holds all the start asks for beside
//!   that ([`give_way`]); the `load` record says which (`pass_weights`) and why not (`pass_weights_why`).
//! - A prompt call ends on its last id: the pass (the steps feed alike) leaves the stores and the
//!   head's row where that id's step would, so [`Seat::prefill_row`] and [`Seat::prefill_next`] are
//!   one closing call and the row is read after it ([`bloomery_gpu_gates::bind::prefill_closing`]).
//! - The window layers' rings keep a prefix only within their reach: a cut keeps the keys below it
//!   where every layer still holds them ([`bloomery_gpu_glimmer::GlimmerBody::cut_keeps`],
//!   `runtime::stores::cut_depth_keeps`). A request keeps the prefix it shares with the slot down to
//!   that reach below the greatest written end, or down to the mark where the last prompt ended
//!   ([`seq_mark`]: the rings, and a DFlash2 draft's context beside them, as they stood there), which
//!   the next prompt of a chat whose reply ran past the reach goes back to; a deeper one keeps
//!   nothing, the slot is reset and the prompt fed again ([`NO_STEP_BACK`]), and a rollback neither
//!   can serve is refused by name. `--cache-ram` snapshots and restores sequences in host RAM ([`seq_save`], [`seq_resume`],
//!   [`seq_resume_prefix`]), the draft's context beside them. The whole trunk on the card, a snapshot is
//!   copied on a lane of its own into the budget's pinned memory, begun as a request ends
//!   ([`seq_save_async`]): the conversation's next request waits for the copy's front alone (the rings,
//!   the draft's context, the reply's rows), and one that starts another for all of it. Under
//!   `--host-layers` it is taken on the request's path: the host's rows are appended to in place.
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

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use app::Session;
use bloomery_gpu::checkpoint::saved::SaveLane;
use bloomery_gpu::checkpoint::sheet::Pages;
use bloomery_gpu::dspark::DraftMark;
use bloomery_gpu::folder::Model;
use bloomery_gpu::model::{ChainBody, StepMode};
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_gates::bind::{
    Cached, PutBack, Seat, SlotStep, begin, note_line, prefill_closing, put_back,
};
use bloomery_gpu_gates::generate::{DraftSeat, Place, TierRule};
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::{GateError, llama_launch};
use bloomery_gpu_glimmer::pass::Pass;
use bloomery_gpu_glimmer::{
    DenseArm, GlimmerBody, GlimmerSeq, HostHead, HostSeq, HostShape, PASS_ROWS, PassShape,
    PrefillMode, VERIFY_ROWS, attach_host, attach_pass_shaped, attach_stream, dense_fallback,
    pass_shape, prefill_inputs_shaped, prefill_mode, price_slots, prompt, seq_bytes, seq_lane,
    seq_mark, seq_prompt_end, seq_resume, seq_resume_prefix, seq_save, seq_save_async,
    seq_save_bytes, set_draft_taps, set_prompt_arms, set_slots_exact, stream_bytes, unit_rows,
};
use bloomery_levers::{Levers, ResidencyPick};
use gguf::Split;
use model::arch::Arch;
use model::arch::dspark::DraftCardBytes;
use model::arch::glimmer::hparams::Hparams;
use model::arch::glimmer::place;
use model::arch::kv_quant::{KvPair, KvSideFmt};
use model::arch::place_hybrid::PlanInputs;
use model::placement::workstation::{self, TierBatchBytes};
use model::placement::{Device, Machine, PlacementError, Plan};
use refset::arch::draft::{dflash_beside_unset, dspark_pick};
use runtime::Target as _;
use runtime::endmark::{EndMark, SavedMark};
use runtime::width::Rule;
use serve::reasoning::ThinkTags;
use serve::{CacheNote, Drafted, EngineProps, Pending, Saved, ServeError};

use super::rounds;
use super::served::ServedDraft;
use super::tiered::{
    self, BuildMachine, Drafting, Fit, Open, PassAttempt, PassPlan, Read, Tiered, Walk,
};
use crate::draft::Draft;
use crate::quiet::Quiet;

#[path = "../dflash2_open.rs"]
#[allow(
    clippy::duplicate_mod,
    dead_code,
    reason = "the qwen38 and glimmer seats and the glimmer dflash gate share the DFlash2 opener by path"
)]
mod dflash2_open;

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
                     [--place W] [--plan] [--parallel N|auto] [--slot-ctx S] [--cache-ram MIB] \
                     [--cache-type-k|-ctk f16|q8_0|hq4_1|hq4|hq3] [--cache-type-v|-ctv f16|q8_0|hq4_1|hq4|hq3] \
                     [--host-layers N|auto] \
                     [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the draft (`BLOOMERY_DRAFT`, `BLOOMERY_MTP_WIDTH`), the plan's
/// card budget; how a prompt is fed (`BLOOMERY_PREFILL`) and the rows its attention
/// projections read (`BLOOMERY_PROJ_ACT`), its attention walks (`BLOOMERY_PASS_ATTN`), the rows of its units
/// (`BLOOMERY_PASS_ROWS`), the launches of its dense blocks and joins (`BLOOMERY_PASS_MLP`, `BLOOMERY_PASS_JOIN`) and what
/// their products read of a low-bit matrix (`BLOOMERY_PASS_WEIGHTS`);
/// the rows of a pass of several busy slots (`BLOOMERY_SLOT_ROWS`); the placed load's page-cache drops
/// (`BLOOMERY_CARD_DONTNEED`); the engine thread's pin ([`pin::engine`]); the host legs' lane
/// rule, which the common run sets; the start screen and the schema jump. The host set's load
/// (populate, lock, `BLOOMERY_R8`) is not among them: the model has no host expert set.
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::DRAFT,
    bloomery_levers::MTP_WIDTH,
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::PREFILL,
    bloomery_levers::PROJ_ACT,
    bloomery_levers::PASS_ATTN,
    bloomery_levers::PASS_JOIN,
    bloomery_levers::PASS_MLP,
    bloomery_levers::PASS_WEIGHTS,
    bloomery_levers::PASS_ROWS,
    bloomery_levers::SLOT_ROWS,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_LANES,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
];

/// The family's input to the common unset rule (`Place::choose`): the body hangs no expert tier
/// card, so an unset `--place` runs `a` and a placement that names one is refused by name.
pub const TIER_RULE: TierRule = TierRule::UNTIERED;

/// The seat's name in prompt-cache type-mismatch refusals.
const WHOSE: &str = "glimmer";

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
    /// `--host-layers N`; `None` is `auto`, the unset flag's.
    host_asked: Option<usize>,
    /// The host's part of the trunk, settled before the plan ([`Tiered::fit`]).
    host: HostSide,
    /// `BLOOMERY_DRAFT` is unset and the DFlash2 draft beside the model is served ([`find_draft`]).
    found: bool,
    /// The card holds the start's trunk, draft and context only with a prompt pass over the file's values
    /// ([`give_way`]).
    no_room: bool,
}

/// The first layers of the trunk the host runs, and what they take.
#[derive(Default)]
struct HostSide {
    /// 0 where the card holds the whole trunk.
    layers: usize,
    /// The positions the layers' card side is made for. A prompt unit past them runs the layers on the
    /// host.
    ctx: usize,
    /// The card bytes of that side ([`stream_bytes`]), beside the pass's in the plan's prompt reserve.
    stream: u64,
    /// The layers' host bytes.
    shape: HostShape,
}

impl HostSide {
    fn of(whole: &Split, layers: usize, ctx: usize) -> Result<HostSide, GateError> {
        Ok(HostSide {
            layers,
            ctx,
            stream: stream_bytes(whole, layers, ctx)?,
            shape: HostShape::read(whole, layers)?,
        })
    }
}

impl Flags {
    /// Resolved full-attention `(K, V)` cache format (`KvPair::F16` when unset).
    fn kv_pair(&self) -> Result<KvPair, GateError> {
        KvPair::from_flags(self.cache_type_k.as_deref(), self.cache_type_v.as_deref())
            .map_err(GateError::from)
    }

    /// What the start has against the NVFP4 an unset `BLOOMERY_PASS_WEIGHTS` makes of a low-bit file's matrices, one word:
    /// host layers, whose streamed matrices have no twin, or a card with no room beside what is asked for.
    fn weights_held(&self) -> Option<&'static str> {
        if self.host.layers > 0 {
            Some("host-layers")
        } else {
            self.no_room.then_some("no-room")
        }
    }
}

/// The positions an auto split holds room for where the command line asks for none.
const HOST_CTX: usize = 32768;

/// The positions at which a trunk the card holds whole stays whole where the command line asks for
/// none: a context the plan then grows into the room there is, and no layer leaves the card for it.
const WHOLE_CTX: usize = 8192;

/// `split` past its first `layers` layers; refused by name where it has no more than those.
fn tail_of(split: Split, layers: usize) -> Result<Split, GateError> {
    if layers == 0 {
        return Ok(split);
    }
    split
        .tail(layers as u64)
        .map_err(|e| format!("--host-layers {layers}: {e}").into())
}

/// Prints why the draft that lies beside the model is not served: the start goes on with plain steps.
fn draft_gives_way(why: &str) {
    Record::new(&record::DRAFT_UNSET_HYBRID)
        .w("draft", "off")
        .w("why", why)
        .eprint();
}

/// Whether a start with `BLOOMERY_DRAFT` unset serves the DFlash2 draft beside its model file
/// ([`dflash_beside_unset`]), or the one `$BLOOMERY_DSPARK_MODEL` names. A draft found so gives way,
/// by name, to what it cannot serve beside: several slots, a prompt fed by steps, and layers on the
/// host.
fn find_draft(whole: &Split, flags: &Flags, to: &Fit<'_>) -> Result<bool, GateError> {
    if to.levers.draft().is_some() {
        return Ok(false);
    }
    if refset::arch::draft::dspark_lever().is_none() {
        match dflash_beside_unset(to.path, whole) {
            Ok(None) => return Ok(false),
            Ok(Some(_)) => {}
            Err(why) => {
                draft_gives_way(&why);
                return Ok(false);
            }
        }
    }
    let why = if to.auto {
        "--parallel auto: the draft serves one slot".to_owned()
    } else if to.slots.get() > 1 {
        format!("--parallel {}: the draft serves one slot", to.slots)
    } else if prefill_mode(to.levers)? != PrefillMode::Batch {
        "BLOOMERY_PREFILL=steps: the verify pass walks the prompt pass's buffers".to_owned()
    } else if let Some(n) = flags.host_asked.filter(|&n| n > 0) {
        format!("--host-layers {n}: the draft is served beside a trunk the card holds whole")
    } else {
        return Ok(true);
    };
    draft_gives_way(&why);
    Ok(false)
}

/// Whether the card holds `whole` past its first `layers` layers at `ctx` positions, as the start asks
/// for it, beside the DFlash2 draft it serves; `flags` is left with that split's host side.
fn fits(
    whole: &Split,
    flags: &mut Flags,
    to: &Fit<'_>,
    place: Place,
    (layers, ctx): (usize, usize),
) -> Result<bool, GateError> {
    flags.host = HostSide::of(whole, layers, ctx)?;
    let spark = if flags.found || Draft::check_levers(to.levers)? == Draft::Dspark {
        Some(Glimmer::dspark_bytes(to.path, whole, flags)?)
    } else {
        None
    };
    let split = Split::open(to.path).map_err(|e| format!("open {}: {e}", to.path.display()))?;
    let mut inputs = Glimmer::read(&tail_of(split, layers)?)?;
    Glimmer::configure_flags(&mut inputs, flags, to.levers.prefill_group())?;
    let plan_levers = inputs.plan_levers(to.levers)?;
    let draft = Glimmer::draft_seat(place, spark.as_ref())?;
    let machine = Glimmer::machine(place, None, draft, inputs.model.layers)?;
    Ok(inputs
        .plan_with_slots(&machine, ctx as u64, &plan_levers, to.slots)
        .is_ok())
}

/// What a start asks its card to hold of what it may give up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Share {
    /// The NVFP4 an unset `BLOOMERY_PASS_WEIGHTS` settles on; without it the pass over the file's values
    /// ([`Flags::no_room`]).
    nvfp4: bool,
    /// The draft found beside the model ([`Flags::found`]).
    draft: bool,
    /// The first layers the host runs.
    layers: usize,
}

/// The share a start of a trunk of `layers` layers takes of its card, `holds` saying of one whether the card does. What no
/// word asked for gives way first and one at a time: the NVFP4 weights, then the `draft`, where one was found, with the
/// weights asked about again in its room. Only then a layer, where `split` lets one: the fewest the card holds the rest
/// without. A trunk no share of which it holds is left whole.
fn give_way<E>(
    draft: bool,
    (layers, split): (usize, bool),
    mut holds: impl FnMut(Share) -> Result<bool, E>,
) -> Result<Share, E> {
    let drafts: &[bool] = if draft { &[true, false] } else { &[false] };
    for &draft in drafts {
        for nvfp4 in [true, false] {
            let whole = Share {
                nvfp4,
                draft,
                layers: 0,
            };
            if holds(whole)? {
                return Ok(whole);
            }
        }
    }
    let rest = |layers| Share {
        nvfp4: false,
        draft: false,
        layers,
    };
    // More layers on the host leave the card less: the least that fits, by bisection.
    let (mut no, mut yes) = (0, layers);
    while split && yes - no > 1 {
        let mid = no + (yes - no) / 2;
        if holds(rest(mid))? {
            yes = mid;
        } else {
            no = mid;
        }
    }
    Ok(rest(if yes == layers { 0 } else { yes }))
}

/// Settles what the stage card holds of the start (`to`: its context, slots and placement; `flags`: its K/V formats) in
/// `flags`, by [`give_way`]: the draft and the weights the start keeps, and the first layers the host runs, none for a file
/// the card holds whole and none under `--host-layers 0`. A file no split of which fits is left whole, so the run's own
/// plan refuses it with its figures.
fn fit_host(whole: &Split, flags: &mut Flags, to: &Fit<'_>) -> Result<(), GateError> {
    let layers = whole
        .arch_get_u64("block_count")
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("{}: no block_count", to.path.display()))?;
    let census = bloomery_gpu_gates::gpu_census::census()?;
    let place = Place::choose_untiered(to.place, &census, "glimmer")?.place;
    let whole_ctx = to.ctx.unwrap_or(WHOLE_CTX);
    let ctx = to.ctx.unwrap_or(HOST_CTX);
    let split = flags.host_asked != Some(0);
    let share = give_way(flags.found, (layers, split), |share| {
        if flags.found && !share.draft {
            flags.found = false;
            draft_gives_way(&format!(
                "the card does not hold the whole trunk at {whole_ctx} positions beside it"
            ));
        }
        flags.no_room = !share.nvfp4;
        let at = if share.layers == 0 { whole_ctx } else { ctx };
        fits(whole, flags, to, place, (share.layers, at))
    })?;
    if !share.draft {
        flags.host = HostSide::of(whole, share.layers, ctx)?;
    }
    Ok(())
}

/// `BLOOMERY_PREFILL` as this seat reads it ([`prefill_mode`]): read again from the process's
/// levers where a hook of [`Tiered`] is handed none, the words `batch` and `steps`.
fn feed_of() -> Result<PrefillMode, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    Ok(prefill_mode(&levers)?)
}

/// Whether this load runs a round of several slots as one pass ([`bloomery_gpu_glimmer::slots`]):
/// its walk is the prompt pass's, so not under `BLOOMERY_PREFILL=steps`; the host's layers run one
/// sequence at a time; and a draft's rows are its own slot's window.
fn rounds_one_pass(flags: &Flags) -> Result<bool, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    Ok(flags.host.layers == 0
        && prefill_mode(&levers)? == PrefillMode::Batch
        && !flags.found
        && Draft::check_levers(&levers)? == Draft::Off)
}

/// The prompt pass a load of `inputs` under `flags` serves, and why an unset `BLOOMERY_PASS_WEIGHTS` reads the file's values
/// ([`bloomery_gpu_glimmer::pass_shape`]): the process's levers, read again where a hook of [`Tiered`] is handed none.
fn shape_of(
    inputs: &PlanInputs<<Glimmer as Tiered>::H>,
    flags: &Flags,
) -> Result<(PassShape, Option<&'static str>), GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    Ok(pass_shape(&levers, inputs, flags.weights_held())?)
}

/// Refuse `BLOOMERY_PREFILL=steps` beside a lever that needs the prompt pass: a draft, whose verify pass walks the pass's
/// buffers, a named `BLOOMERY_PASS_ROWS`, `BLOOMERY_PASS_MLP`, `BLOOMERY_PASS_JOIN` or `BLOOMERY_PASS_WEIGHTS` (any word), and a named
/// `BLOOMERY_PROJ_ACT=fp4` or `BLOOMERY_PASS_ATTN=tiles`, which only a pass's units read (unset, both levers fall back to the
/// steps' arms).
fn refuse_beside_steps() -> Result<(), GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    if prefill_mode(&levers)? != PrefillMode::Steps {
        return Ok(());
    }
    if levers.proj_act_fp4() == Some(true) {
        return Err(
            "BLOOMERY_PREFILL=steps with BLOOMERY_PROJ_ACT=fp4: only the prompt pass's units read FP4 \
             rows; serve BLOOMERY_PREFILL=batch (default) or unset BLOOMERY_PROJ_ACT"
                .into(),
        );
    }
    if levers.pass_rows().is_some()
        || levers.pass_mlp().is_some()
        || levers.pass_join_fused().is_some()
        || levers.pass_weights().is_some()
    {
        return Err(
            "BLOOMERY_PREFILL=steps with BLOOMERY_PASS_ROWS, BLOOMERY_PASS_MLP, BLOOMERY_PASS_JOIN or BLOOMERY_PASS_WEIGHTS: they shape \
             the prompt pass, which this load makes none of; serve BLOOMERY_PREFILL=batch (default) or unset them"
                .into(),
        );
    }
    if levers.pass_attn_tiles() == Some(true) {
        return Err(
            "BLOOMERY_PREFILL=steps with BLOOMERY_PASS_ATTN=tiles: only the prompt pass's units \
             attend on the tensor cores; serve BLOOMERY_PREFILL=batch (default) or unset \
             BLOOMERY_PASS_ATTN"
                .into(),
        );
    }
    if Draft::check_levers(&levers)? != Draft::Off {
        return Err(
            "BLOOMERY_PREFILL=steps with BLOOMERY_DRAFT: the verify pass walks the prompt pass's \
             buffers; serve BLOOMERY_PREFILL=batch (default) or unset BLOOMERY_DRAFT"
                .into(),
        );
    }
    Ok(())
}

/// The DFlash2 draft of the model at `target`: `$BLOOMERY_DSPARK_MODEL`, a GGUF file or an NVFP4
/// assistant folder, else the one DFlash file beside it ([`dspark_pick`]).
fn dflash2_path(target: &Path) -> Result<PathBuf, GateError> {
    let set = refset::arch::draft::dspark_lever();
    let picked = dspark_pick(set.as_deref().map(Path::new), target).map_err(|e| e.to_string())?;
    let Some((p, _)) = picked else {
        return Err(format!(
            "BLOOMERY_DRAFT=dspark: no DFlash2 draft beside {}; set BLOOMERY_DSPARK_MODEL to a DFlash2 \
             GGUF file or NVFP4 assistant folder",
            target.display()
        )
        .into());
    };
    if !p.is_file() && !p.is_dir() {
        return Err(format!(
            "BLOOMERY_DRAFT=dspark: BLOOMERY_DSPARK_MODEL={} is neither a file nor a folder",
            p.display()
        )
        .into());
    }
    Ok(p)
}

/// The seat: the session, the positions its stores were sized for, and any attached draft.
struct Glimmer {
    s: Session<GlimmerBody>,
    ctx: usize,
    draft: ServedDraft<GlimmerBody>,
    /// The DFlash2 draft's context, holding a cut to where the last prompt ended, beside the body's own
    /// mark ([`Glimmer::before`]).
    draft_mark: EndMark<DraftMark>,
    /// The pageable memory of a mark no longer wanted, for the next one: a mark on the lane leaves none.
    spare: Vec<Pages>,
    /// Whether a round of several slots is one pass of the body ([`rounds_one_pass`]).
    one_pass: bool,
    /// The copy stream and the pinned staging the saves off the request path and the marks are made on
    /// ([`Seat::snapshots_async`]); none with the cache off or layers on the host.
    lane: Option<SaveLane>,
}

impl Glimmer {
    /// The model at `a.path` (or the folder the common run opened) on the placement's card, planned
    /// as the run planned it, the pass made under `batch`, any DFlash2 draft opened and its taps
    /// armed before the step capture, the `load` record on stderr, on the calling thread, pinned to
    /// the dispatcher's cpu slot when asked.
    ///
    /// The plan is the run's: the header's inputs read and priced again ([`Tiered::read`],
    /// [`Tiered::configure_flags`]), planned at `a.ctx` on `a.machine` with the run's levers and slots,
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
                let split = tail_of(split, a.flags.host.layers)?;
                let inputs =
                    Glimmer::read(&split).map_err(|e| format!("{}: {e}", a.path.display()))?;
                (inputs, split.into())
            }
        };
        Glimmer::configure_flags(&mut inputs, &a.flags, a.group)?;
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
        let mut m = GlimmerBody::open_placed_slots(file, &plan, &inputs, 0, a.host, a.slots)?;
        // The host layers before the capture, which records the copy of their rows.
        let host_layers = a.flags.host.layers;
        if host_layers > 0 {
            let whole =
                Split::open(&a.path).map_err(|e| format!("open {}: {e}", a.path.display()))?;
            attach_host(&mut m, HostHead::open(whole, host_layers)?)?;
        }
        // The pass before the capture: its buffers are the body's, and a capture records the body
        // as it then stands.
        let passed = feed_of()? == PrefillMode::Batch;
        let (shape, weights_why) = shape_of(&inputs, &a.flags)?;
        if passed {
            attach_pass_shaped(&mut m, &inputs, shape)?;
            if host_layers > 0 && !attach_stream(&mut m, &inputs, a.flags.host.ctx)? {
                eprintln!("host layers: prompts run them on the host (mixed weight formats)");
            }
        } else if a.draft.is_some() {
            return Err(
                "BLOOMERY_PREFILL=steps with BLOOMERY_DRAFT: the verify pass walks the prompt \
                 pass's buffers"
                    .into(),
            );
        }
        // The pass's arms: a named word refused where the load cannot run it, an unset one the faster arm the load can run.
        let levers = Levers::from_env().map_err(|e| e.to_string())?;
        let arms = set_prompt_arms(
            &mut m,
            levers.proj_act_fp4(),
            levers.pass_attn_tiles(),
            levers.pass_join_fused(),
        )?;
        set_slots_exact(&mut m, levers.slot_rows_exact())?;
        // Why an unset `BLOOMERY_PASS_MLP` runs `split`, one word for the load line.
        let mlp_why = match levers.pass_mlp() {
            None if shape.dense == DenseArm::Split => dense_fallback(&inputs)?,
            _ => None,
        };
        // Open the DFlash2 draft and arm the target's feature taps BEFORE capturing the step graph
        // so the captured step and verify graphs record the tap copies.
        let dspark = match a.draft {
            Some(Drafting {
                word: Draft::Dspark,
                ..
            }) => {
                let dt = Instant::now();
                let dpath = dflash2_path(&a.path)?;
                let spec = a.place.card_specs()?[0];
                let card: &'static str = spec.name;
                let dgpu = Gpu::open_card(card, spec.device)?;
                let (hp, spark) = dflash2_open::open(dgpu, &dpath, &a.path, &m, a.ctx, card)?;
                m.gpu().context().bind_to_thread()?;
                set_draft_taps(&mut m, &hp.target_layers)?;
                Some((dpath, hp, spark, dt))
            }
            _ => None,
        };
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        let pass_rows = if passed {
            m.body(NAME)?.pass().map(Pass::rows)
        } else {
            None
        };
        let ctx_u32 = u32::try_from(plan.ctx_max)
            .map_err(|_| format!("the plan's ctx_max {} passes u32", plan.ctx_max))?;
        let mut s = Session::from_model(m, ctx_u32);
        let mut draft = match (a.draft, dspark) {
            (None, _) => ServedDraft::off(),
            (
                Some(Drafting {
                    word: Draft::Lookup,
                    width,
                }),
                _,
            ) => ServedDraft::lookup(&mut s, a.slots.get(), width, &mut Quiet, None)?,
            (
                Some(Drafting {
                    word: Draft::Dspark,
                    width,
                }),
                Some((dpath, hp, mut spark, dt)),
            ) => {
                let (free, total) = spark.mem_info()?;
                let (append, append_rows) = spark.append_path();
                let reserve = a
                    .machine
                    .cards
                    .first()
                    .and_then(|c| {
                        c.reserves
                            .iter()
                            .find(|(n, _)| n == workstation::DRAFT_RESERVE)
                            .map(|&(_, b)| b)
                    })
                    .unwrap_or(0);
                Record::new(&record::LOAD_DRAFT)
                    .w("draft", "dspark")
                    .w("card", spark.card())
                    .u(
                        "width",
                        (hp.block_size.saturating_sub(1))
                            .min(runtime::Draft::<Session<GlimmerBody>>::widest(&spark)),
                    )
                    .list("target_layers", &hp.target_layers)
                    .u("feature_width", hp.fc_in())
                    .w("append", append)
                    .u("append_rows", append_rows)
                    .u("resident", spark.resident_bytes())
                    .u("working", spark.held().working)
                    .u("reserve", reserve)
                    .u("taken", spark.taken_bytes())
                    .u("draft_card_free", free)
                    .u("draft_card_total", total)
                    .f("load_s", dt.elapsed().as_secs_f64())
                    .eprint();
                ServedDraft::dspark_by::<dflash2_open::Dflash2Draft, VERIFY_ROWS>(
                    &mut s,
                    spark.with_cuts(),
                    (width, Rule::READ_ONCE),
                    &mut Quiet,
                    Some(dpath),
                )?
            }
            (Some(_), _) => {
                return Err("the draft the run parsed has no file to open".into());
            }
        };
        if a.slots.get() > 1 {
            s.add_slots(a.slots.get())?;
        }
        let lane = match a.cache_ram {
            0 => None,
            _ if host_layers > 0 => None,
            ram => Some(seq_lane(s.model_mut(), ram, draft.context()?)?),
        };
        if let Some((card, rate)) = &a.lane {
            record::lane(card, rate).eprint();
        }
        let total = t.elapsed();
        let r = Record::new(&record::LOAD_HYBRID)
            .w("arch", <GlimmerBody as ChainBody>::arch().name())
            .u("resident_bytes", s.model().resident_bytes())
            .u("ctx", a.ctx)
            .u("slots", a.slots.get())
            .u("layers", s.model().layers().len())
            .u("host_experts", 0)
            .u("card_experts", 0)
            .u("graph_nodes", nodes)
            .u("group", a.group)
            .w("pin_main", if a.pin_main { "on" } else { "off" })
            .w("pinned", pinned);
        let r = match pass_rows {
            Some(rows) => {
                let mut r = r.u("pass_rows", rows).w("proj_act", arms.proj_act());
                if let Some(why) = arms.fp4_fallback {
                    r = r.w("proj_act_why", why);
                }
                r = r.w("pass_attn", arms.pass_attn());
                if let Some(why) = arms.tiles_fallback {
                    r = r.w("pass_attn_why", why);
                }
                r = r.w("pass_mlp", shape.dense.word());
                if let Some(why) = mlp_why {
                    r = r.w("pass_mlp_why", why);
                }
                r = r.w("pass_join", arms.pass_join());
                if let Some(why) = arms.join_fallback {
                    r = r.w("pass_join_why", why);
                }
                r = r.w("pass_weights", shape.weights.as_str());
                if let Some(why) = weights_why {
                    r = r.w("pass_weights_why", why);
                }
                r
            }
            None => r,
        };
        let r = if a.slots.get() > 1 && rounds_one_pass(&a.flags)? {
            r.w(
                "slot_rows",
                if levers.slot_rows_exact() {
                    "exact"
                } else {
                    "fast"
                },
            )
        } else {
            r
        };
        r.f("load_s", total.as_secs_f64()).eprint();
        record::eprint_load_phases(s.model(), total, opened);
        Ok(Glimmer {
            s,
            ctx: a.ctx,
            draft,
            draft_mark: EndMark::default(),
            spare: Vec::new(),
            one_pass: a.pass.together(a.slots.get()),
            lane,
        })
    }
}

impl Seat for Glimmer {
    fn pos(&self) -> usize {
        self.s.model().pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    /// The resident sequences the seat made at its open (`app::Session::slots`).
    fn slots(&self) -> usize {
        self.s.slots()
    }

    /// Switch the live sequence to `slot` (`app::Session::select_slot`): pointer swap, no device
    /// work. Notifies any attached draft that the target moved (`ServedDraft::moved`).
    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        if slot == self.s.selected() {
            return Ok(());
        }
        self.s.select_slot(slot)?;
        self.draft.moved();
        Ok(())
    }

    /// The body's prompt ([`bloomery_gpu_glimmer::prompt`]: the pass on a load that made one, one
    /// step an id on one that did not), routed through any attached draft ([`ServedDraft::prefill`]:
    /// under DFlash2 the tapped prompt feeds the draft's window; under lookup the context takes the
    /// ids), returning the argmax after the last.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        self.draft
            .prefill(&mut self.s, ids, |s| Ok(prompt(s.model_mut(), ids)?))
    }

    /// A run of ids inside a reply (a schema's jump) with its last id the call's last row
    /// ([`prefill_closing`]): the pass or the steps leave the stores and the head's row where that id's
    /// step would, so the call closes and the row is read after it. The last prompt still ends where it
    /// did, so its marks are taken before the run outruns them, as before a step.
    fn prefill_row(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        self.before(ids.len())?;
        prefill_closing(self, ids, row, true)
    }

    /// A prompt's last call, closed as [`Seat::prefill_row`]'s: the prompt ends here
    /// ([`Glimmer::prompt_ended`]).
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        let next = prefill_closing(self, ids, row, true)?;
        self.prompt_ended()?;
        Ok(next)
    }

    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        self.before(1)?;
        // A step feeds the draft nothing: past it, only the mark goes back.
        self.mark_draft()?;
        let next = self.s.model_mut().step(&[last])?;
        self.draft.stepped(&mut self.s, last, next)?;
        Ok(next)
    }

    /// One round of several slots' steps ([`rounds::step_round`]): the busy rows as one pass of the
    /// body ([`rounds::step_rows_one_pass`]) where the load runs it, each slot's marks taken first
    /// as before its step; else a select and a step a row.
    fn step_slots(&mut self, rows: &mut [SlotStep]) -> Result<(), String> {
        let one_pass = self.one_pass;
        rounds::step_round(
            self,
            one_pass,
            rows,
            |g, rows| {
                for row in rows.iter() {
                    g.select(row.slot)?;
                    g.before(1)?;
                }
                rounds::step_rows_one_pass(&mut g.s, rows)
            },
            |_| Ok(()),
        )
    }

    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, GateError> {
        self.before(VERIFY_ROWS)?;
        match self.draft.pass(&mut self.s, last, out)? {
            Some(counts) => Ok(counts),
            None => {
                out.push(self.step(last)?);
                Ok(Drafted::default())
            }
        }
    }

    fn pass_rows(&self) -> usize {
        self.draft.rows()
    }

    fn pass_sampled(
        &mut self,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        self.before(VERIFY_ROWS)?;
        self.draft
            .pass_sampled(&mut self.s, last, history, sampler, best, out)
    }

    fn drafts_sampled(&self) -> bool {
        self.draft.drafts()
    }

    fn slot_drafts(&self) -> bool {
        self.draft.slot_drafts()
    }

    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        Ok(self.s.model().logits_into(row)?)
    }

    /// The session's reset ([`bloomery_gpu::GpuModel::reset`]): every ring and plane back to empty,
    /// the position and the written end to 0, and any attached draft restarted with it.
    fn reset(&mut self) -> Result<(), GateError> {
        self.s.reset()?;
        let mark = self.draft_mark.clear();
        self.spare_pages(mark);
        self.draft.reset(self.s.selected())
    }

    /// Asked only for a position [`Seat::keep`] granted: the session's cut, refused by name where
    /// a ring lost keys, forgetting any draft state past the cut.
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        self.s.cut(pos)?;
        self.draft.go_back(self.draft_mark.get(), pos)?;
        if self.draft_mark.get().is_some_and(|m| pos < m.at()) {
            let mark = self.draft_mark.clear();
            self.spare_pages(mark);
        }
        Ok(())
    }

    /// The body's rule ([`GlimmerBody::cut_keeps`]) composed with [`ServedDraft::keep`]: under
    /// DFlash2, a cut neither the draft nor its mark goes back to leaves the request's prompt call the
    /// draft's window; then `n` where every layer still holds the keys the prompt reads. Where that
    /// keeps less than the last prompt's mark, the mark's position.
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        let pos = self.s.pos();
        if let Some(at) = self.returns(n) {
            let why = (at < n).then(|| "the mark where the last prompt ended".to_owned());
            return (at, why);
        }
        self.draft.keep(n, pos, |m| {
            let m_u32 = u32::try_from(m).unwrap_or(u32::MAX);
            if self
                .s
                .model()
                .body(NAME)
                .is_ok_and(|b| b.cut_keeps(pos, m_u32))
            {
                (m, None)
            } else {
                (0, Some(NO_STEP_BACK.to_owned()))
            }
        })
    }

    /// Nowhere: no prompt call is cut for a prefix a later request keeps.
    fn splits(&self, _first: usize, _end: usize, _marks: &[usize]) -> Vec<usize> {
        Vec::new()
    }

    /// The host bytes a snapshot of the sequence as it stands would hold ([`seq_save_bytes`]), of a seat
    /// that asks for one as every request ends.
    fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
        if self.lane.is_none() {
            return Ok(None);
        }
        let marked = self.draft_mark.get().map_or(0, |m| m.bytes());
        let context = match self.draft_mark.is_due() {
            true => self.draft.context()?,
            false => None,
        };
        let state = seq_save_bytes(self.s.model_mut(), context)?;
        Ok(Some(state + marked as u64))
    }

    /// The sequence state ([`seq_save`]), as the host-RAM prompt cache holds it.
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
        if self.s.model().body(NAME)?.host_layers() > 0 {
            self.mark_draft()?;
            if self.draft_mark.get().is_some() {
                // The saved draft goes on from its mark alone, which the host layers' keys then have to
                // reach.
                seq_mark(self.s.model_mut(), None)?;
            }
        }
        let context = match self.draft_mark.is_due() {
            true => self.draft.context()?,
            false => None,
        };
        let (state, taken) = seq_save(self.s.model_mut(), context)?;
        let host = bloomery_gpu_glimmer::host::save(self.s.model())?;
        let (state, side) = self.beside(state, taken, host);
        Ok(Arc::new(Cached::landed(state, side)))
    }

    /// Whether the saves copy on the lane: the seat holds one.
    fn snapshots_async(&self) -> bool {
        self.lane.is_some()
    }

    /// [`Seat::snapshot`]'s state copied on the lane ([`seq_save_async`]); a staging with no room is the
    /// server's `NoRoom`. Without a lane, the snapshot on the call.
    fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
        let Some(lane) = &self.lane else {
            return Ok(Pending::landed(self.snapshot()?));
        };
        let context = match self.draft_mark.is_due() {
            true => self.draft.context()?,
            false => None,
        };
        let ((state, taken), copy) = seq_save_async(self.s.model_mut(), lane, context)??;
        let (state, side) = self.beside(state, taken, None);
        begin(Ok((state, Arc::new(copy))), || Ok(side))
    }

    /// Put `state` back ([`seq_resume`]) after resetting the live sequence.
    fn resume(&mut self, state: &dyn Saved) -> Result<(), GateError> {
        put_back(self, state, WHOSE, |g, body| {
            seq_resume(g.s.model_mut(), body).map(|()| body.positions())
        })
        .map(drop)
    }

    /// Put back the first `n` positions of `state` ([`seq_resume_prefix`]) within the sliding-window
    /// rings' reach; returns the position the model stands at after restoration.
    fn resume_prefix(&mut self, state: &dyn Saved, n: usize) -> Result<usize, GateError> {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        put_back(self, state, WHOSE, |g, body| {
            seq_resume_prefix(g.s.model_mut(), body, n)
        })
    }

    fn props(&self, p: EngineProps) -> EngineProps {
        self.draft.props(p)
    }

    fn close(&mut self) -> Result<(), GateError> {
        self.draft.close();
        Ok(())
    }

    fn note(note: &CacheNote) {
        note_line(NAME, note);
    }
}

impl PutBack for Glimmer {
    type Body = GlimmerSeq;
    type Side = Beside;

    fn takes(&self, side: &Beside) -> Result<(), GateError> {
        if side.host.is_some() != (self.s.model().body(NAME)?.host_layers() > 0) {
            return Err("a saved state of another split of the trunk".into());
        }
        Ok(())
    }

    fn reset_selected(&mut self) -> Result<(), GateError> {
        Ok(self.s.model_mut().reset()?)
    }

    fn unpark(&mut self, side: &Beside) -> Result<(), GateError> {
        if let Some(side) = &side.host {
            bloomery_gpu_glimmer::host::restore(self.s.model_mut(), side)?;
        }
        // The target now stands at the restored prefix; any attached draft forgets its prior
        // state on the selected slot so the next prompt call resumes cleanly.
        self.draft.replaced(self.s.selected())?;
        // Its own from the save's mark, where the prefix is one that goes back to it.
        self.draft.go_back(side.draft.get(), self.s.model().pos())?;
        self.draft_mark.resume(&side.draft);
        Ok(())
    }
}

/// What a saved state holds beside the body's: the host layers' state (`None` on a whole-card load)
/// and the DFlash2 draft's mark, which the save copied with the state's rows where it was due.
struct Beside {
    host: Option<HostSeq>,
    draft: SavedMark<DraftMark>,
}

impl Glimmer {
    /// A prompt ended here, where the chat's next prompt goes back to. The rings and the draft hold such
    /// a cut until the reply outruns them, so nothing is copied yet ([`Glimmer::before`]).
    fn prompt_ended(&mut self) -> Result<(), GateError> {
        seq_prompt_end(self.s.model_mut())?;
        let mark = self.draft_mark.end();
        self.spare_pages(mark);
        Ok(())
    }

    /// `state` and the seat's side of it: `taken`, the draft's mark where the save took it, else the one
    /// taken before.
    fn beside(
        &self,
        state: GlimmerSeq,
        taken: Option<DraftMark>,
        host: Option<HostSeq>,
    ) -> (GlimmerSeq, Beside) {
        let draft = self.draft_mark.save(taken);
        let marked = draft.get();
        let bytes = host.as_ref().map_or(0, HostSeq::bytes) + marked.map_or(0, DraftMark::bytes);
        let state = state.beside(bytes, marked.is_some());
        (state, Beside { host, draft })
    }

    /// Before a walk of up to `rows` rows of a reply: the marks, where the rings and the draft still
    /// hold the last prompt's end and will not after it.
    fn before(&mut self, rows: usize) -> Result<(), GateError> {
        if self.s.model().body(NAME)?.mark_due(self.s.pos(), rows) {
            self.mark_draft()?;
            seq_mark(self.s.model_mut(), self.lane.as_ref())?;
        }
        Ok(())
    }

    /// The draft's mark, where the last prompt's is not taken.
    fn mark_draft(&mut self) -> Result<(), GateError> {
        if self.draft_mark.is_due() {
            let pages = std::mem::take(&mut self.spare);
            self.draft_mark
                .take(self.draft.mark(self.lane.as_ref(), pages)?);
        }
        Ok(())
    }

    /// Keep the pages of `mark`, one given up that no saved state holds, for the next.
    fn spare_pages(&mut self, mark: Option<DraftMark>) {
        if let Some(mark) = mark {
            self.spare = mark.into_pages();
        }
    }

    /// The most of `n` positions a cut keeps with the draft going on: `n`, or the last prompt's mark
    /// below it.
    fn returns(&self, n: usize) -> Option<usize> {
        let body = self.s.model().body(NAME).ok()?;
        let n = u32::try_from(n).ok()?;
        [Some(n), body.mark_at().filter(|&at| at < n)]
            .into_iter()
            .flatten()
            .find(|&to| {
                to > 0
                    && body.cut_keeps(self.s.pos(), to)
                    && self.draft.returns(self.draft_mark.get(), to)
            })
            .map(|to| to as usize)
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

    /// The body holds `N` resident sequences (`--parallel N|auto`).
    const RESIDENT: bool = true;

    /// `pass=one` above one slot where the load runs a round so ([`rounds_one_pass`]), else
    /// `pass=turns`.
    fn one_pass(flags: &Flags) -> Result<bool, GateError> {
        rounds_one_pass(flags)
    }

    /// The seat serves the lookup and DFlash2 drafts ([`ServedDraft`]).
    const DRAFTS: bool = true;

    /// The DFlash2 draft beside the model file, where the start found one it can serve ([`find_draft`]).
    fn unset_draft(flags: &Flags) -> Option<Draft> {
        flags.found.then_some(Draft::Dspark)
    }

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

    /// The trunk's tail past the layers the host runs: `--host-layers N`'s, or the fewest that leave
    /// the card a tail it holds ([`fit_host`]). A checkpoint folder runs whole on the card, and a set
    /// count beside one is refused by name.
    fn fit(mut read: Read, flags: &mut Flags, to: &Fit<'_>) -> Result<Read, GateError> {
        if read.source.is_some() {
            return match flags.host_asked {
                Some(n) if n > 0 => Err(format!(
                    "--host-layers {n}: a checkpoint folder's layers run on the card alone; the host \
                     runs a GGUF file's"
                )
                .into()),
                _ => Ok(read),
            };
        }
        flags.found = find_draft(&read.split, flags, to)?;
        match flags.host_asked {
            Some(n) if n > 0 => {
                flags.host = HostSide::of(&read.split, n, to.ctx.unwrap_or(HOST_CTX))?;
            }
            _ => fit_host(&read.split, flags, to)?,
        }
        let layers = flags.host.layers;
        read.split = tail_of(read.split, layers)?;
        if layers > 0 {
            eprintln!(
                "host layers: {layers} on the host, {} on the card",
                read.split.arch_get_u64("block_count").unwrap_or(0)
            );
        }
        Ok(read)
    }

    /// The DFlash2 draft's card bytes beside `path` ([`dflash2_path`]), reserved on the stage card before the context is fitted, with the
    /// target's taps a prompt unit wider than [`PASS_ROWS`] lays beyond them (`split`: the target).
    fn dspark_bytes(
        path: &Path,
        split: &Split,
        flags: &Flags,
    ) -> Result<DraftCardBytes, GateError> {
        let dpath = dflash2_path(path)?;
        let (hp, bytes) = dflash2_open::reserve_path(&dpath, path.is_dir())?;
        // The taps' buffer holds a unit's rows of every tapped layer (`set_draft_taps`); the draft's
        // reserve was sized with [`PASS_ROWS`] of them, so the rows past that are counted here, from
        // the pass's asked rows, a load cutting them to its context.
        let (shape, _) = shape_of(&Self::read(split)?, flags)?;
        let past = shape.rows.saturating_sub(PASS_ROWS);
        let taps = (past * hp.fc_in() * size_of::<f32>()) as u64;
        Ok(DraftCardBytes {
            weights: bytes + taps,
            kv: 0,
            rounding: 0,
            scratch: 0,
        })
    }

    /// The DFlash2 draft reads the target's output head in place on the stage card's context
    /// (`dflash2_open::open`), so its reserve always sits on card 0.
    fn draft_seat(
        _place: Place,
        spark: Option<&DraftCardBytes>,
    ) -> Result<Option<DraftSeat>, GateError> {
        Ok(spark.map(|bytes| DraftSeat {
            reserve: workstation::draft_reserve(Device::Card(0), bytes.total()),
            holder: None,
        }))
    }

    /// A placed load's machine: the body reads its token embedding from the table on its card (the
    /// card-side lookup, a part source holding every tensor whole on card 0), so the plan puts the
    /// table on the stage card ([`Place::machine_placed`]), with any DFlash2 draft reserve on card
    /// 0 beside it. The model has no expert tier, so a placement that names a tier card is refused
    /// by name there.
    fn machine(
        place: Place,
        _tier_batch: Option<TierBatchBytes>,
        draft: Option<DraftSeat>,
        layers: usize,
    ) -> Result<Machine, GateError> {
        let mut machine = place.machine_placed()?(layers);
        if let Some(draft) = draft {
            if draft.holder.is_some() || draft.reserve.on != Device::Card(0) {
                return Err(
                    "the glimmer DFlash2 draft reads the target's output head in place on card 0; \
                     its reserve cannot sit on another card"
                        .into(),
                );
            }
            machine
                .reserve(draft.reserve)
                .map_err(|e| format!("glimmer draft reserve: {e}"))?;
        }
        Ok(machine)
    }

    /// The file as the body runs it ([`place::read_plan`]): every feature no program runs is
    /// refused, each named.
    fn read(split: &Split) -> Result<PlanInputs<Self::H>, PlacementError> {
        place::read_plan(split)
    }

    /// The prompt schedule's price, before any context probe: under `batch` the pass's bytes of
    /// [`shape_of`] and the host layers' card side are the plan's prompt reserve ([`prefill_inputs_shaped`]), so
    /// every plan the run makes holds them; under `steps` none (refused beside a draft). Then the
    /// pass of several slots where the load runs one ([`price_slots`], which a plan of one slot does
    /// not count), and the full-attention layers' K/V formats. The prompt group is not this
    /// body's: its pass is one walk of a unit.
    fn configure_flags(
        inputs: &mut PlanInputs<Self::H>,
        flags: &Self::Flags,
        _group: usize,
    ) -> Result<(), GateError> {
        refuse_beside_steps()?;
        if feed_of()? == PrefillMode::Batch {
            let (shape, _) = shape_of(inputs, flags)?;
            let priced = prefill_inputs_shaped(inputs.clone(), shape)?;
            let reserve = priced.prompt_reserve + flags.host.stream;
            *inputs = priced.with_prompt_reserve(reserve);
        }
        if rounds_one_pass(flags)? {
            price_slots(inputs)?;
        }
        let kv = flags.kv_pair()?;
        if !kv.is_f16() {
            inputs.kv = inputs
                .kv
                .clone()
                .with_full_kv(kv)
                .map_err(|e| GateError::from(e.to_string()))?;
        }
        Ok(())
    }

    /// The seat takes `--cache-ram`, `--cache-type-k`/`-ctk`, and `--cache-type-v`/`-ctv` beside
    /// the common flags. Invalid format words are refused immediately before any model opens.
    fn flags(flag: &str, value: &str, out: &mut Flags) -> Result<bool, GateError> {
        match flag {
            "--cache-type-k" | "-ctk" => {
                if KvSideFmt::parse(value).is_none() {
                    return Err(
                        format!("{flag} takes {}, not {value:?}", KvSideFmt::VALID_WORDS).into(),
                    );
                }
                out.cache_type_k = Some(value.to_owned());
                Ok(true)
            }
            "--cache-type-v" | "-ctv" => {
                if KvSideFmt::parse(value).is_none() {
                    return Err(
                        format!("{flag} takes {}, not {value:?}", KvSideFmt::VALID_WORDS).into(),
                    );
                }
                out.cache_type_v = Some(value.to_owned());
                Ok(true)
            }
            "--host-layers" => {
                out.host_asked =
                    match value {
                        "auto" => None,
                        n => Some(n.parse().map_err(|_| {
                            format!("--host-layers takes a count or auto, not {n:?}")
                        })?),
                    };
                Ok(true)
            }
            _ => Ok(tiered::takes_cache_ram(flag)),
        }
    }

    /// Host-RAM prompt cache budget ([`tiered::cache_budget`] over [`seq_bytes`]).
    fn cache_budget(
        flags: &Self::Flags,
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs<Self::H>,
    ) -> Result<u64, GateError> {
        let kv = flags.kv_pair()?;
        if !kv.is_f16() {
            eprintln!(
                "kv cache: full_layers={kv} (k={} v={}), window_layers=f16",
                kv.k, kv.v
            );
        }
        // A saved state holds the card's rows, the rings again where its mark was taken before the save,
        // and the host layers' rows;
        // the host layers' weights are memory the cache leaves alone.
        let host = &flags.host.shape;
        let mark = seq_bytes(inputs, slot_ctx, 1);
        tiered::cache_budget(ram, plan, pool + host.weights(), slot_ctx, |n| {
            seq_bytes(inputs, slot_ctx, n) + mark + host.seq_bytes(n)
        })
    }

    /// How the load runs a prompt ([`feed_of`]): under `batch` the run's own plan, whose inputs
    /// carry the pass's reserve, is the pass's plan ([`Walk::Pass`]) and the `prompt_pass` record
    /// names the rows its units hold at `ctx` positions ([`unit_rows`]: `BLOOMERY_PASS_ROWS`, or the less
    /// a window layer's ring keeps); under `steps` the step's plan, and the run says why.
    fn pass_plan(
        flags: &mut Flags,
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
        let rows = unit_rows(inputs, shape_of(inputs, flags)?.0.rows, ctx);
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

#[cfg(test)]
mod tests {
    use super::{Flags, HostSide, Share, give_way};

    /// The share a start takes of a card of `room`, and every one it asked about in order: a trunk of ten layers of 10 each,
    /// the NVFP4 weights 5 and a draft 20 beside it.
    fn taken(room: usize, draft: bool, split: bool) -> (Share, Vec<Share>) {
        let mut asked = Vec::new();
        let share = give_way(draft, (10, split), |s: Share| {
            asked.push(s);
            let need = 10 * (10 - s.layers) + 5 * usize::from(s.nvfp4) + 20 * usize::from(s.draft);
            Ok::<_, std::convert::Infallible>(need <= room)
        });
        let Ok(share) = share;
        (share, asked)
    }

    /// The order a start gives way in as its card shrinks: the NVFP4 weights no word asked for, then the draft found beside
    /// the model, the weights back in its room, then neither, and only then layers, the fewest; and a trunk no share of
    /// which fits, or one `--host-layers 0` keeps whole, stays whole.
    #[test]
    fn the_weights_give_way_before_the_draft_and_the_draft_before_a_layer() {
        let share = |nvfp4, draft, layers| Share {
            nvfp4,
            draft,
            layers,
        };
        for (room, takes) in [
            (125, share(true, true, 0)),
            (124, share(false, true, 0)),
            (120, share(false, true, 0)),
            (119, share(true, false, 0)),
            (105, share(true, false, 0)),
            (104, share(false, false, 0)),
            (100, share(false, false, 0)),
            (99, share(false, false, 1)),
            (75, share(false, false, 3)),
            (10, share(false, false, 9)),
            (9, share(false, false, 0)),
        ] {
            assert_eq!(taken(room, true, true).0, takes, "room {room}");
        }
        let (kept, asked) = taken(99, true, false);
        assert_eq!(kept, share(false, false, 0));
        assert_eq!(
            asked,
            [(true, true), (false, true), (true, false), (false, false)]
                .map(|(nvfp4, draft)| share(nvfp4, draft, 0))
        );
        // No draft found: none is asked about.
        let (kept, asked) = taken(100, false, true);
        assert_eq!(kept, share(false, false, 0));
        assert_eq!(asked, [share(true, false, 0), share(false, false, 0)]);
    }

    /// The word a start hands the pass against NVFP4: the host's layers first, whatever the room, then the room.
    #[test]
    fn host_layers_say_why_before_the_room_does() {
        let word = |layers, no_room| {
            Flags {
                host: HostSide {
                    layers,
                    ..HostSide::default()
                },
                no_room,
                ..Flags::default()
            }
            .weights_held()
        };
        assert_eq!(word(0, false), None);
        assert_eq!(word(0, true), Some("no-room"));
        assert_eq!(word(3, true), Some("host-layers"));
        assert_eq!(word(3, false), Some("host-layers"));
    }
}
