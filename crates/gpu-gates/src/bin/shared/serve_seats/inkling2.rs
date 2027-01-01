//! `bloomery-serve --model inkling2` — the llama-server-compatible HTTP API on the Inkling 2
//! engine with one sequence: an Inkling 2 Mini file (a looped trunk of stored layers walked as
//! more visits, 128 routed experts a layer), the whole model on one card, opened as
//! `gate_inkling2_e2e` opens it (`GpuModel::<inkling2::Body>::open`; the step captured in graph
//! mode), its prompt fed by the session's rule (`app::Prompt`).
//!
//!     bloomery-serve --model inkling2 [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host 127.0.0.1] [--port 8080] [--ctx C] [--alias NAME]
//!                    [--chat-template-file PATH] [--place W] [--plan]
//!                    [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache]
//!                    [--mmproj FILE] [--image-min-tokens N] [--image-max-tokens N]
//!                    [--api-key KEY] [--api-key-file FNAME]
//!
//! The flags are the nemotron seat's, read the same way: the model's first shard gives the
//! vocabulary, `tokenizer.chat_template` the chat template (`--chat-template-file` replaces it)
//! and `general.name` the alias (`--alias` replaces it; `inkling2` for a file that names none).
//! The template's block protocol is the server's own scan (`serve::inkling`): thinking blocks
//! are the reply's `reasoning_content`, text blocks its `content`, and a block headed by a
//! function's name a call, read only where the request asks for calls.
//!
//! Four facts of the architecture set this seat's shape:
//!
//! - The body holds one sequence: its visits' stores of one context and their convolution
//!   rings. It has no slot rows, so `--parallel` above 1 is refused by name before any plan.
//! - Every store of the body is positional but its conv rings, so it takes positions back as
//!   far as its conv ring holds them: a rollback is at most [`Body::rollback_reach`] positions
//!   below the end the body has written to, and `Rollback for Body` refuses a deeper one by
//!   name. A request keeps the prefix it shares with what the slot holds down to that floor
//!   ([`Body::rollback_floor`]); below it, the nearest checkpoint ([`Body::kept`]): a copy of
//!   the conv rings and of each windowed visit's K/V rows of the 1,023 keys a pass at the point
//!   reads, taken where a prompt call ends. The server's marks (where a user message opens) cut
//!   a call ([`Seat::splits`]), so a point stands at each mark, and a request that shares a
//!   conversation up to one restarts there instead of at 0, however long the tail (the prompt
//!   after it and the reply) grew: the restore puts the window rows back, so no written end
//!   passes a point (the `overrun` word of the keep sentence is a body's whose points hold the
//!   conv rings alone). A shorter shared prefix with no point is kept 0, the slot reset and the
//!   prompt fed again. The draft
//!   is the other path that asks a body for a rollback: a verify writes its rows' end, and the
//!   commit of its kept rows takes back at most a draft block's rows less one, inside the
//!   reach. The seat runs no prompt cache and takes no snapshot.
//! - The prompt runs by the body's prompt rule (`app::Prompt`): whatever the session does
//!   with the ids, the seat does the same, and the first id of the answer is a step of the
//!   last prompt id.
//! - The load is the whole model on one card (`GpuModel::open`) when the card leg runs every
//!   routed stack of the file and the card holds all of them at the floor context: no routed
//!   expert sits on the host. The plan is the body's ([`Inputs::plan`], every routed stack of a
//!   type the body's card leg runs on the card beside the dense weights), and a plan that would
//!   leave experts off the card at the asked context is refused by name, a short card at that
//!   context ([`card_experts_floor`]). A file the card leg runs but the card cannot hold whole
//!   even at the floor context (a 12 GB card and the Mini's IQ3_XXS file; the Small, whose
//!   IQ2_XS gate·up and IQ3_XXS and IQ4_XS downs the leg reads at the expert width 2,304) takes
//!   the mixed load (`GpuModel::open_placed`): the plan's card share of each layer's experts (the
//!   id prefix `[0, n_l)`, the same count on every layer give or take one) beside the dense
//!   weights and the stores, the host tier serving the rest, a pick's slot on the card or the
//!   host as the handoff places it; the plan line is followed by a `mixed` line with every
//!   layer's `n_l`. A file whose stacks the card leg does not run, or whose 128-value downs fill
//!   no whole 256-value super-block at their width (the Mini's IQ3_XXS downs), takes the same
//!   load with every routed expert on the host. The prompt runs as the pass over the host tier's
//!   batch when the card holds the pass's buffers ([`Body::pass_rows`]), one id at a time where
//!   it holds none.
//! - The unset `--ctx` is the largest context the plan holds, up to the file's trained context,
//!   and for a mixed load the largest that leaves the card leg its share: at least, in every
//!   layer the plan gives card slots, the experts the plan holds at the floor context divided by [`MIXED_KEEP`] (a plan
//!   under it is short on the card, [`card_experts_floor`]), so the card's room is not all spent
//!   on the context. A set `--ctx` is the user's: the experts it leaves room for are the plan's.
//! - `BLOOMERY_RESIDENCY` acts on the mixed load only ([`placed_residency`]): unset, the common
//!   machine's serving word `mid-p0-s1` runs over the card's routed stacks
//!   (`GpuModel::open_placed_with`; the churn pool hosted beside the plan's host set, its
//!   `residency lever` record ahead of the plan and its `residency host` record after it), and
//!   `off` where the load cannot run it, the record's why naming what holds it off: a card
//!   share the machine cannot move, a host set not read in (`BLOOMERY_HOST_POPULATE=0`), no room for the prompt pass's
//!   buffers. A set `mid` word on the whole-card or host-only load, or on a held one, is refused
//!   by name; `BLOOMERY_RESIDENCY=off` keeps every expert where the plan placed it,
//!   the card's share spread evenly over the layers; otherwise a looped trunk's mixed plan gives a
//!   layer card slots by its visits a token ([`PlanLevers::layer_weights`]).
//! - `BLOOMERY_XSTREAM` by the common rule's set path ([`xstream_word`]): unset, `admit` on a
//!   mixed load that walks its prompt as the pass under a residency machine (each pass's pick moves
//!   the machine's pool toward the pass's hottest host experts before the card route), `off`
//!   otherwise; the `xstream=` line names the word and why. `split` is refused by name (the pass
//!   runs no ring), as `admit` is on a load with no machine or no pass.
//!
//! `--place W` is the shared placement word (`generate::Place`); unset, the common untiered
//! rule decides on one census reading. A placement the plan refuses (more than one card, a tier
//! card, a card the file does not fit) stops before any load by the plan's own refusal.
//! `--ctx` is the slot's context, chosen by `generate::choose_ctx` as every seat's is.
//!
//! `BLOOMERY_DRAFT` serves a draft behind the width chooser `BLOOMERY_MTP_WIDTH` names
//! ([`ServedDraft`], the serve seats' one owner of it), each verified by the body's pass
//! ([`Rows`]: 2 to 8 rows, a step's bits at every row) and kept by a rollback inside the conv
//! ring's reach: `lookup` is the common n-gram draft, one context for the one sequence, and
//! `dspark` the DSpark draft, in either form: the official checkpoint folder (`config.json`'s
//! `mtp_config` and `mtp.safetensors`) or llama.cpp's `dspark-*.gguf` file, found by
//! `refset::arch::draft`'s discovery (`$BLOOMERY_DSPARK_MODEL` naming either, else the target's
//! own folder when `-m` names one, else the one `dspark-*.gguf` beside a GGUF target; none, or two
//! files, refused by name before any plan), both opened by the one opener, its head reading the target's resident
//! output matrix in place on the target's card. The draft's taps (the rows entering the visits
//! its config names and the final normed row) are attached to the body before the first
//! capture, so the step, the verify and the prompt pass lay them; the plan sets the draft's
//! bytes aside on the card before the context is fitted. A draft asks for the whole-card load:
//! a file that takes the mixed or the hosted one is refused by name under a draft word.
//! Unset, the seat serves the DSpark draft under the width chooser where the draft is
//! found as `dspark` finds it and the whole-card plan holds it ([`UNSET_SERVES_DSPARK`]), and
//! the recall draft where it is not; the plain path where the load is not the whole-card
//! one or the plan does not hold a draft beside the context; `off` serves the plain path.
//! The `draft rule` record names which and why ([`draft_of`]). A request that samples runs plain steps under a draft. Under a
//! DSpark draft a cut anywhere but where the draft stands keeps nothing and the prompt is fed
//! again through the draft ([`ServedDraft::keep`]).
//!
//! `--mmproj FILE` gives the seat image input (behind the `vision` feature): the `inkling2v`
//! tower, held against the text model's width and its image ids (`[content_image]` and the pad
//! id, `vision_seat::rules`) before anything is planned ([`vision_seat::open_seat`]), seated
//! where the placement leaves room (a card the plan leaves off, else a reserve of the stage
//! card). An image's rows are one position a row of its span, no delimiter between them: the
//! prompt call takes them over the stream after the embedding norm, which they never pass
//! ([`Seat::prefill_media`], `Body::prefill_media`). The load is a media load
//! (`GpuModel::enable_media`) and holds the images' positions, so a cut or a keep inside an image
//! is the body's named refusal or its fall back to the image's first row. An image with a draft
//! is refused by name: `--mmproj` beside `BLOOMERY_DRAFT=lookup|recall|dspark` stops before any
//! plan. A media load takes no DSpark draft, whose taps the body refuses on it, so under
//! `--mmproj` the unset word serves the recall draft for the requests that carry no image, and
//! a request that carries one runs plain steps, its draft told of each ([`Inkling2::pass`]);
//! where the recall draft's plan does not hold, the plain path (the `draft rule` record says
//! which and why). `--no-mmproj` is refused: this seat picks no `--hf` repo's projector, so
//! `--mmproj` is the one source.
//!
//! `--embd-model` is taken before this seat parses. The side model is seated before the plan;
//! the stage card holds its bytes. It loads after the chat model, and the server answers its
//! embeddings routes from it.
//!
//! The records on stderr, in order: `place unset`, the `embedding_seat` record when one is
//! named, the `draft rule` record (`record::DRAFT_RULE`), one `ctx` line (plus the stage
//! card's reserve note when it holds the embedding
//! model), the `plan` record, the `vision_seat` record under `--mmproj`, the `parallel` line,
//! then the `load` record
//! (`record::LOAD_INKLING2`), the load's phases, the DSpark draft's `load draft=dspark` record
//! (`record::LOAD_DRAFT`) when one loads, the `vision` record under `--mmproj`, the width
//! chooser's `mtp width` record at each
//! drafted request's end (`record::MTP_WIDTH`), under `--kv-giveback reset` the `elastic` records
//! of a reset's restore and `stat elastic` after them (a reset that moved nothing prints none), and
//! one `kv_giveback reset wall_ms=<ms> moves=<n> <phases>` line a reset, its whole wall and where it went
//! (`bloomery_gpu::arch::inkling2::GivePhases::words`)
//! and, once the port is bound, the `listening`
//! record (`record::BLOOMERY_SERVE_INKLING2`). `--plan` ends the process after the `parallel`
//! line, nothing loaded.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use super::elastic;
use super::folder;
use super::recalled::{RECALL_ROWS, RECALL_WIDTH};
use super::served::{self, ServedDraft};
use super::tiered;
use super::xstream_rule::{Stage, xstream_rule};
use app::{Prompt, Session};
use bloomery_gpu::arch::inkling2::{Body, KvGiveback, checkpoint_price};
use bloomery_gpu::folder::Model;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::{ChainBody, Rows, StepMode};
use bloomery_gpu::{ElasticBody, Gpu, GpuModel};
use bloomery_gpu_gates::beside::{self, Beside};
use bloomery_gpu_gates::bind::{
    AutoSlots, CardNames, ChatSurface, Helper, Pass, Seat, SeatEngine, SeatFlags, Vocab,
    arm_screen, model_props, note_line, parallel_line, placement_and_tiers, prefill_closing,
    refuse_plain_width, slots_given,
};
use bloomery_gpu_gates::generate::{self, Place, SEAT_STEPS, choose_ctx};
use bloomery_gpu_gates::need;
use bloomery_gpu_gates::record::{self, Record};
use bloomery_gpu_gates::residency38::{Seqs, check_reserve, reserve_checkpoints};
use bloomery_gpu_gates::side_seat;
use bloomery_gpu_gates::start;
use bloomery_gpu_gates::vision_seat::{self, PleImage, TextFacts};
use bloomery_gpu_gates::{GateError, gpu_census, ref_model_path};
use bloomery_levers::{
    DraftWord, HostCfg, Ink2PassAct, KvFloor, KvHost, Levers, RECALL_WIDE_MAX, RecallWide,
    ResidencyPick, UnhostedPool,
};
use gguf::{GgmlType, Split};
use model::arch::Arch;
use model::arch::inkling2::hparams::{Hparams, PASSES_OVERRIDE, trained_passes};
use model::arch::inkling2::place::{self, Inputs};
use model::arch::names::output;
use model::arch::place_hybrid::PlaceError;
use model::placement::accepts::fused_w13_runs;
use model::placement::ctx_ask::{Chosen, DEFAULT_SLOTS, Probe, card_experts_floor, probe_of};
use model::placement::workstation::{DeviceId, draft_reserve};
use model::placement::{Device, KvDefault, Machine, PlacementError, Plan, PlanLevers, Role};
use runtime::Target as _;
use runtime::width::Mode as WidthMode;
use serve::cachepolicy::Giveback;
#[cfg(feature = "vision")]
use serve::media::{MediaFeed, SharedMediaModel};
use serve::{CacheNote, Drafted, EngineProps, Saved, ServeError};
use tokenizer::Tokenizer;
use vision::arch::inkling2v;

// The open's and the verify capture's log ([`Quiet`]), by path as the seats of binaries whose
// root holds no `quiet` module read it; a binary whose root holds it too reaches the file twice.
#[path = "../quiet.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each binary includes the shared log by path; a seat binary may reach it twice"
)]
mod quiet;

// The DSpark draft's one opener, shared with `gate_inkling2_draft`: its statement, its reserve
// and its load over the target's resident output matrix.
#[cfg(feature = "dspark-hf")]
#[path = "../inkling2_draft.rs"]
#[allow(
    dead_code,
    reason = "the gate and this seat share the opener; each takes the parts it reads"
)]
mod draft_open;

// The engine thread's pin, the seats' one owner, by path: this seat's open runs on the `engine`
// thread `SeatEngine::spawn` starts, and pins it first ([`pin::engine`]).
#[path = "pin.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "each seat that pins includes the seats' one owner by path; the one-binary server holds several"
)]
mod pin;

use quiet::Quiet;
use refset::arch::draft::DsparkForm;

const NAME: &str = "bloomery-serve-inkling2";

const USAGE: &str = "usage: bloomery-serve --model inkling2 [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--parallel N|auto] [--slot-ctx S] [--alias NAME] [--chat-template-file PATH] \
                     [--place W] [--plan] [--queue-depth Q] [--slot-save-path DIR] [--no-keep-cache] \
                     [--mmproj FILE] [--image-min-tokens N] [--image-max-tokens N] \
                     [--output-lang LANG] [--output-lang-bias BIAS] [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] [--kv-floor POSITIONS|off] [--kv-giveback off|reset] [--checkpoint-budget SIZE] \
                     [--api-key KEY] [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget, the start screen, how a
/// structured-output request's fixed runs are fed, the draft word ([`draft_asked`]) and the
/// width chooser's mode, which a drafted window reads, the recall draft's verify window
/// (`BLOOMERY_RECALL_WIDE`: the load's conv rings and the draft's window both), the engine
/// thread's pin ([`pin::engine`]), the host set's load a mixed or hosted load reads and the K/V
/// floor a mixed load under the residency machine plans its experts at ([`ctx_floor`]).
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
    bloomery_levers::DRAFT,
    bloomery_levers::MTP_WIDTH,
    bloomery_levers::INK2_DENSE,
    bloomery_levers::INK2_PASSES,
    bloomery_levers::INK2_LOOPCD,
    bloomery_levers::INK2_LOOPCD_REF,
    bloomery_levers::INK2_PASS_ACT,
    bloomery_levers::RECALL_WIDE,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_POPULATE,
    bloomery_levers::HOST_LOCK,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::R8,
    bloomery_levers::RESIDENCY,
    bloomery_levers::XSTREAM,
    bloomery_levers::KV_FLOOR,
];

/// Why the seat takes no sequence state: it runs no prompt cache.
const NO_CACHE: &str = "the inkling2 seat runs no prompt cache";

/// A verify of a proposal: the token at the target's position, then the draft's 7 ids.
const VERIFY_ROWS: usize = 8;
const _: () = assert!(VERIFY_ROWS == <Body as Rows>::MAX_ROWS);

/// The unset `--ctx` of a mixed load leaves the card leg, in every layer, at least the experts
/// of the seat's floor context divided by this ([`card_experts_floor`]): a policy, not a
/// reading. The context and the card's experts share the card's room past the dense weights, the
/// stores and the reserves, and half each is the split; a set `--ctx` is the user's and is not
/// read this way.
const MIXED_KEEP: u64 = 2;

/// The draft words this seat serves. `dspark` needs the DSpark draft's reader (`dspark-hf`).
#[cfg(feature = "dspark-hf")]
const DRAFT_WORDS: [DraftWord; 4] = [
    DraftWord::Lookup,
    DraftWord::Recall,
    DraftWord::Dspark,
    DraftWord::Off,
];
#[cfg(not(feature = "dspark-hf"))]
const DRAFT_WORDS: [DraftWord; 3] = [DraftWord::Lookup, DraftWord::Recall, DraftWord::Off];

/// The draft words this seat serves, as a refusal names them.
#[cfg(feature = "dspark-hf")]
const DRAFT_WORDS_DOC: &str = "the lookup draft (lookup), the recall draft (recall) and the DSpark draft of the official checkpoint folder (dspark), off or unset";
#[cfg(not(feature = "dspark-hf"))]
const DRAFT_WORDS_DOC: &str = "the lookup draft (lookup), the recall draft (recall), off or unset";

/// `BLOOMERY_DRAFT` with `BLOOMERY_MTP_WIDTH`'s mode: `off` serves the plain path, `lookup`,
/// `recall` and `dspark` a draft behind the width chooser, unset one of them ([`draft_of`]); any
/// other word is refused by name.
fn draft_asked(levers: &Levers) -> Result<(Option<DraftWord>, WidthMode), GateError> {
    let width = WidthMode::of(levers.mtp_width())?;
    let word = levers.draft_word(&DRAFT_WORDS).map_err(|e| {
        format!(
            "BLOOMERY_DRAFT={}: the inkling2 seat serves {DRAFT_WORDS_DOC}",
            e.word
        )
    })?;
    if let RecallWide::Rows(rows) = levers.recall_wide()
        && word != Some(DraftWord::Recall)
    {
        return Err(format!(
            "BLOOMERY_RECALL_WIDE={rows} sets the recall draft's verify window, and the draft is \
             {}: set BLOOMERY_DRAFT=recall, or unset BLOOMERY_RECALL_WIDE",
            word.map_or_else(|| "unset".to_owned(), |w| format!("BLOOMERY_DRAFT={w}"))
        )
        .into());
    }
    Ok((word, width))
}

/// The verify window the recall draft the load serves opens, and the inputs the plan reads: the
/// window `asked` names (`BLOOMERY_RECALL_WIDE`), and for the unset word the widest
/// ([`RECALL_WIDE_MAX`] rows) where the whole-card plan holds its conv rings at the floor
/// context, else the captured verify's rows; `run` plans again on the captured verify's rows where
/// the plan at the context asked does not hold the widest window's rings. A draft that is not
/// recall opens no window. The `draft rule` record's why names the window and where it came from.
fn recall_window(
    asked: RecallWide,
    (window, inputs): (Option<place::WideVerify>, Inputs),
    rule: &mut DraftRule,
    (split, machine, levers, mixed): (&Split, &Machine, &PlanLevers, bool),
) -> Result<(Option<place::WideVerify>, Inputs), GateError> {
    if !rule
        .draft
        .as_ref()
        .is_some_and(|d| d.word == DraftWord::Recall)
    {
        return Ok((window, inputs));
    }
    let (window, inputs, how) = match asked {
        RecallWide::Rows(rows) => (window, inputs, format!("BLOOMERY_RECALL_WIDE={rows}")),
        RecallWide::Off => (None, inputs, "BLOOMERY_RECALL_WIDE=off".to_owned()),
        RecallWide::Unset => {
            let wide = place::WideVerify::new(RECALL_WIDE_MAX)?;
            let wider = Inputs::read(split)?.with_verify_window(wide)?;
            if Shape::of(&wider, machine, levers, mixed) == Shape::Whole {
                (Some(wide), wider, "BLOOMERY_RECALL_WIDE unset".to_owned())
            } else {
                (
                    None,
                    inputs,
                    "BLOOMERY_RECALL_WIDE unset, but the whole-card plan does not hold the \
                     widest window's conv rings"
                        .to_owned(),
                )
            }
        }
    };
    rule.why.push_str(&format!(
        "; verify window {} rows ({how})",
        window.map_or(VERIFY_ROWS, place::WideVerify::rows)
    ));
    Ok((window, inputs))
}

/// `e`, the refusal of a plan that carries the verify window a set `BLOOMERY_RECALL_WIDE` names,
/// with that window named: its conv rings are card bytes the captured verify's plan does not count.
fn name_window(e: GateError, rows: usize) -> GateError {
    generate::noting(
        e,
        &format!(
            "; BLOOMERY_RECALL_WIDE={rows} plans the verify window's conv rings beside the \
             context: ask a smaller --ctx, or set BLOOMERY_RECALL_WIDE=off for the captured \
             verify's {VERIFY_ROWS} rows"
        ),
    )
}

/// The plan of `inputs` on `machine` at `ctx` positions that holds the whole model on the card:
/// the body's plan ([`Inputs::plan`]) refused where its terms break the card's bound, and where
/// any layer leaves a routed expert off the card (the body's load is the whole model's, so the
/// experts the plan would host are a short card by their bytes).
fn whole_card_plan<'a>(
    inputs: &'a Inputs,
    machine: &'a Machine,
    ctx: u64,
    levers: &PlanLevers,
    slots: NonZeroUsize,
) -> Result<Plan<'a>, PlaceError> {
    let plan = inputs.plan_with_slots(machine, ctx, levers, bloomery_gpu::NATIVE_FP4, slots)?;
    let broken = plan.violations();
    if !broken.is_empty() {
        return Err(PlaceError::Broken(broken));
    }
    card_experts_floor(&plan, 0, inputs.model.experts).map_err(PlaceError::Placement)?;
    Ok(plan)
}

/// Whether the body's card leg runs every routed stack of `inputs`' file: the whole-card load
/// serves it, or the mixed one where the card cannot hold them whole. A file with a stack of
/// another type, or a down off the 256-value unit, takes the hosted load.
fn card_runs_the_experts(inputs: &Inputs) -> bool {
    inputs
        .model
        .tensors
        .iter()
        .filter(|t| t.role == Role::RoutedExperts)
        .all(|t| fused_w13_runs(&t.name, t.ty, t.dims.first().copied().unwrap_or(0)))
}

/// The plan of `inputs` on `machine` at `ctx` positions that leaves routed experts on the host:
/// the body's plan ([`Inputs::plan`], the card share of the stacks its leg runs, the rest on the
/// host, the dense weights and the stores on the card) refused where its terms break a bound.
fn hosted_plan<'a>(
    inputs: &'a Inputs,
    machine: &'a Machine,
    ctx: u64,
    levers: &PlanLevers,
    slots: NonZeroUsize,
) -> Result<Plan<'a>, PlaceError> {
    let plan = inputs.plan_with_slots(machine, ctx, levers, bloomery_gpu::NATIVE_FP4, slots)?;
    let broken = plan.violations();
    if !broken.is_empty() {
        return Err(PlaceError::Broken(broken));
    }
    Ok(plan)
}

/// The levers a mixed load under the residency machine plans its experts by: the common K/V
/// floor ([`KvDefault::of`] the inputs' rooms, the windowless visits' K and V planes; unset the
/// server's 8,192 positions, `BLOOMERY_KV_FLOOR` as set, `off` the whole context), so every card
/// byte the cache does not hold at the floor goes to experts, and a session past it demotes card
/// experts for its planes' pages (`Body::fit`, the machine's give-back): dense attention gives up
/// experts first. The context was chosen on the plans at the context, so at the cap the
/// machine's pool is the plan's at the context. `None`, the plan at the context, for every other
/// load: a whole-card or host-only load, a mixed one with the machine `off`, or one whose card
/// counts `n_l` give no page back as a session grows ([`Inputs::gives_back`]: NVFP4 stacks, or a
/// looped trunk's spread), has no card expert to give, and a floor set there is refused by name.
fn ctx_floor(
    levers: &Levers,
    base: &PlanLevers,
    inputs: &Inputs,
    shape: Shape,
    (pick, n_l): (Option<ResidencyPick>, &[u64]),
) -> Result<Option<PlanLevers>, GateError> {
    let runs = shape == Shape::Mixed
        && pick.is_some_and(|p| p.word != "off")
        && inputs.gives_back(n_l, base);
    let set = levers.kv_floor_set();
    let default = KvDefault::of(&inputs.kv).filter(|_| runs);
    match (default, set) {
        (Some(default), set) => {
            let host = levers.kv_host_set().and_then(KvHost::parse);
            Ok(Some(base.clone().resolve_kv(set, host, default)))
        }
        (None, KvFloor::At(n)) => Err(format!(
            "{}={n}: the inkling2 seat plans its experts at a K/V floor only on a mixed load              whose residency machine runs (it gives card experts back as the planes grow); this              load is {}",
            bloomery_levers::KV_FLOOR,
            match (shape, pick) {
                (Shape::Whole, _) => "whole on the card".to_owned(),
                (Shape::Hosted, _) => "host-only".to_owned(),
                (Shape::Mixed, Some(p)) if p.word != "off" =>
                    "mixed with card experts that give no page back (NVFP4 stacks, or a looped \
                     trunk's spread)"
                        .to_owned(),
                (Shape::Mixed, _) => "mixed with BLOOMERY_RESIDENCY=off".to_owned(),
            }
        )
        .into()),
        (None, KvFloor::Unset | KvFloor::Off) => Ok(None),
    }
}

/// Which plan shape the seat loads by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// The whole model on the card: a file the card leg runs, held whole at the floor context.
    Whole,
    /// The plan's card share of each layer's experts beside the host's: a file the card leg runs
    /// and the card cannot hold whole at the floor context.
    Mixed,
    /// Every routed expert on the host: a file whose stacks the card leg does not run, or whose
    /// downs fill no whole 256-value super-block at their width.
    Hosted,
}

impl Shape {
    /// The shape of `inputs`' file on `machine`: [`Shape::Hosted`] for a file the card leg does
    /// not run; for one it runs, [`Shape::Whole`] when the whole-card plan holds at the seat's
    /// floor context ([`SEAT_STEPS`]), else [`Shape::Mixed`] when `mixed` allows it (a GGUF file:
    /// a checkpoint folder is served whole on the card only, so its short card stays a refusal).
    fn of(inputs: &Inputs, machine: &Machine, levers: &PlanLevers, mixed: bool) -> Shape {
        if !card_runs_the_experts(inputs) {
            Shape::Hosted
        } else if !mixed
            || whole_card_plan(inputs, machine, SEAT_STEPS.floor, levers, NonZeroUsize::MIN).is_ok()
        {
            Shape::Whole
        } else {
            Shape::Mixed
        }
    }

    /// Whether the load is the placed one (experts on the host).
    fn placed(self) -> bool {
        self != Shape::Whole
    }

    /// The refusal of a plan that does not hold at a context, in this shape's words (what the
    /// seat holds), the side model's own note before it ([`beside::refusal`]).
    fn refusal(self, held: Beside, place: Place, e: PlaceError) -> GateError {
        beside::refusal(
            held,
            format!(
                "--place {}: the inkling2 seat {}: {e}",
                place.name(),
                match self {
                    Shape::Whole => "holds the whole model on the card",
                    Shape::Mixed => {
                        "holds the dense trunk, the stores and a share of each layer's experts on \
                         the card and the rest on the host"
                    }
                    Shape::Hosted => {
                        "holds the dense trunk and the stores on the card and every routed expert \
                         on the host"
                    }
                }
            ),
        )
    }
}

/// The plan the seat loads by in `shape`: the whole-card plan, or the plan as it falls (the card
/// share and the host's) refused where its terms break a bound.
fn seat_plan<'a>(
    inputs: &'a Inputs,
    machine: &'a Machine,
    ctx: u64,
    levers: &PlanLevers,
    shape: Shape,
    slots: NonZeroUsize,
) -> Result<Plan<'a>, PlaceError> {
    match shape {
        Shape::Whole => whole_card_plan(inputs, machine, ctx, levers, slots),
        Shape::Mixed | Shape::Hosted => hosted_plan(inputs, machine, ctx, levers, slots),
    }
}

/// What a placed load is made from beside the plan's card: everything the engine thread needs to
/// plan again (the plan borrows the machine and the inputs) and the host tier's settings.
struct PlacedOpen {
    inputs: Inputs,
    machine: Machine,
    levers: PlanLevers,
    host: HostCfg,
    slots: NonZeroUsize,
    /// The residency machine's word the load runs ([`placed_residency`], settled over the plan).
    residency: Residency,
}

/// The pass's stream word a mixed load runs: `BLOOMERY_XSTREAM` as set; unset, `admit` on a load
/// that walks its prompt as the pass under a residency machine, `off` otherwise (the pick moves the
/// machine's pool). Inkling 2's pass walks one unit and streams no ring, so the unset word is
/// `admit`, not the common rule's `split` (`docs/cards/ink2pp-admit.card`).
fn xstream_word(set: Option<&'static str>, residency: Residency, pass: bool) -> &'static str {
    set.unwrap_or(if residency == Residency::Off || !pass {
        "off"
    } else {
        "admit"
    })
}

/// The residency word the placed load runs, resolved over `plan`: `None` where the load keeps the
/// experts the plan placed (the whole-card load, and a load whose plan holds no routed expert on
/// the card), which records nothing. A mixed load takes the common machine's pick
/// ([`tiered::residency_pick`]: set as given, else the serving word where the plan has room), its
/// host hosting every churn pool and the prompt a pass that keeps no row
/// ([`UnhostedPool::NotCarried`]). Unset, that word is `mid-p0-s1` since the `inkres` A/B
/// (`docs/cards/inkres-ab.card`: `mid-p0-s1` +30.0 % ± 3.9 % over `off` at base 10.07 tok/s on
/// the Small, D=512, ctx 32768, RTX 5090, 2026-12-06, a host running at half its earlier rate that
/// day for an unknown cause; the card's own derivation at the earlier 21.03 tok/s base is +23.7 %
/// [derived]). A mixed load the machine cannot run over is `off` before any load, its first such
/// fact named ([`GpuModel::<Body>::residency_hold`]: a card share the machine cannot move, a host set not read in, no
/// room for the prompt pass's buffers), and a set word other than `off` there, as on a load with
/// no expert to move, is refused by name. `mid`'s bits differ from `off`'s: the load's spare slots
/// a layer begin without an expert, and the host and the card sum one expert in different orders;
/// `gate_inkling2_small` holds the `mid` load to set d's logits band and argmax pin.
fn placed_residency(
    levers: &Levers,
    place: Place,
    inputs: &Inputs,
    plan: &Plan<'_>,
    shape: Shape,
) -> Result<Option<ResidencyPick>, GateError> {
    let set = levers.residency();
    if shape != Shape::Mixed {
        return match set {
            Some(word) if word != "off" => Err(format!(
                "BLOOMERY_RESIDENCY={word}: the inkling2 seat's {} load has no routed expert on \
                 both the card and the host to move (a mixed load, the plan's card share beside \
                 the host's, runs the machine)",
                match shape {
                    Shape::Whole => "whole-card",
                    Shape::Mixed | Shape::Hosted => "host-only",
                }
            )
            .into()),
            _ => Ok(None),
        };
    }
    if let Some(hold) = GpuModel::<Body>::residency_hold(inputs, plan, &levers.host())? {
        return levers
            .residency_held(hold)
            .map(Some)
            .map_err(GateError::from);
    }
    let feed = (false, bloomery_levers::RESIDENCY_SERVING);
    tiered::residency_pick(levers, place, plan, feed, UnhostedPool::NotCarried).map(Some)
}

/// The weights a seat serves: the official checkpoint folder a directory is, or a GGUF file.
enum Weights {
    /// The folder's located header, tokenizer and part source (boxed: the tokenizer outweighs a
    /// header).
    Folder(Box<folder::Opened>),
    /// A GGUF file's header, which the engine thread takes over, and the vocabulary's tokenizer
    /// being built from the file beside the plan.
    File(Box<Split>, Vocabulary),
}

/// A file's tokenizer: being built beside the plan, or built before it where the plan's inputs
/// read tokens (`--mmproj` holds the projector's image ids against the vocabulary,
/// [`Weights::with_vocabulary`]).
enum Vocabulary {
    Building(TokenizerBuild),
    Built(Box<Tokenizer>),
}

/// The tokenizer a file's vocabulary is built into, on a thread of its own: its build reads the
/// header's vocabulary again and touches nothing the plan reads, so it runs under the plan.
type TokenizerBuild = Helper<Result<Tokenizer, String>>;

/// The model's open on the engine thread ([`Weights::hand_over`]).
type OpenModel = Box<dyn FnOnce() -> Result<Model, GateError> + Send>;

/// The checkpoint folder `path` held to this architecture, its dense matrices written as Q8_0 at
/// load where `q8` asks and its loop run at `passes` passes where one is asked
/// (`model_hf::arch::inkling2::open_passes`, which sets the count in the folder's config before the
/// map reads it); a count other than the folder's own is noted on stderr.
#[cfg(feature = "checkpoint")]
fn open_folder(path: &Path, q8: bool, passes: Option<usize>) -> Result<folder::Opened, GateError> {
    let arch = refset::arch::inkling2::ARCH;
    match passes {
        None => folder::open_with(path, arch, q8),
        Some(p) => {
            if let Ok(trained) = model_hf::arch::inkling2::trained_passes(path) {
                note_passes(p, trained);
            }
            folder::adopt(
                path,
                arch,
                model_hf::arch::inkling2::open_passes(path, q8, passes),
            )
        }
    }
}

/// A checkpoint folder in a build without the `checkpoint` feature, refused by name.
#[cfg(not(feature = "checkpoint"))]
fn open_folder(
    path: &Path,
    _q8: bool,
    _passes: Option<usize>,
) -> Result<folder::Opened, GateError> {
    Err(folder::without_checkpoint(path))
}

/// The stderr line for a pass count that differs from the checkpoint's own: the lever is an
/// experiment, so the change is never silent.
fn note_passes(asked: usize, trained: usize) {
    if asked != trained {
        eprintln!(
            "passes override={asked} trained={trained} lever={}: the checkpoint was trained at \
             {trained} passes; the output at another count is not guaranteed",
            bloomery_levers::INK2_PASSES
        );
    }
}

impl Weights {
    /// The weights at `path`: a directory is the checkpoint folder, its dense matrices written as
    /// Q8_0 at load where `q8` asks (`BLOOMERY_INK2_DENSE`); anything else is the GGUF file. Both
    /// run their loop at `passes` passes where one is asked (`BLOOMERY_INK2_PASSES`).
    fn open(path: &Path, q8: bool, passes: Option<usize>) -> Result<Weights, GateError> {
        if path.is_dir() {
            let f = open_folder(path, q8, passes).map_err(|e| match passes {
                Some(p) => format!("{}={p}: {e}", bloomery_levers::INK2_PASSES).into(),
                None => e,
            })?;
            return Ok(Weights::Folder(Box::new(f)));
        }
        let header = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let header = match passes {
            Some(p) => {
                let trained = trained_passes(&header).ok_or_else(|| {
                    format!(
                        "{}={p}: {} carries no pass count: it holds no loop to run at another count",
                        bloomery_levers::INK2_PASSES,
                        path.display()
                    )
                })?;
                note_passes(p, usize::try_from(trained)?);
                header.with_overlay(PASSES_OVERRIDE, gguf::Value::U32(u32::try_from(p)?))
            }
            None => header,
        };
        let file = path.to_path_buf();
        let tokenizer = Helper::start("tokenizer", move || {
            Tokenizer::from_gguf(&file).map_err(|e| e.to_string())
        })?;
        Ok(Weights::File(
            Box::new(header),
            Vocabulary::Building(tokenizer),
        ))
    }

    /// The weights with a file's vocabulary built now, which [`Weights::token_text`] reads; a
    /// folder's is built at its open.
    fn with_vocabulary(self) -> Result<Weights, GateError> {
        match self {
            Weights::File(header, Vocabulary::Building(build)) => Ok(Weights::File(
                header,
                Vocabulary::Built(Box::new(build.wait()??)),
            )),
            built => Ok(built),
        }
    }

    /// Token `id`'s text in the vocabulary; `None` for an id outside it, and for a file's
    /// vocabulary that is still being built ([`Weights::with_vocabulary`]).
    fn token_text(&self, id: u32) -> Option<String> {
        let tokenizer = match self {
            Weights::Folder(f) => &f.tokenizer,
            Weights::File(_, Vocabulary::Built(t)) => t,
            Weights::File(_, Vocabulary::Building(_)) => return None,
        };
        tokenizer.text(id).map(str::to_owned)
    }

    /// The header the plan is made from: a split's, a folder's located header.
    fn header(&self) -> &Split {
        match self {
            Weights::Folder(f) => &f.header,
            Weights::File(header, _) => header,
        }
    }

    /// The tokenizer the vocabulary is built from, and the model's open on the engine thread: a
    /// folder's header and part source go with it, and so does a file's header.
    fn hand_over(self) -> Result<(Tokenizer, OpenModel), GateError> {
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
            Weights::File(header, vocabulary) => {
                let tokenizer = match vocabulary {
                    Vocabulary::Building(build) => build.wait()??,
                    Vocabulary::Built(tokenizer) => *tokenizer,
                };
                let open: OpenModel = Box::new(move || Ok((*header).into()));
                Ok((tokenizer, open))
            }
        }
    }
}

/// The largest slot context, a multiple of [`FOLDER_STEP`] up to [`FOLDER_LIMIT`], at which
/// `holds` says the whole-card plan holds, its line on stderr; a context no step holds is refused
/// by name.
fn folder_fit<E>(mut holds: impl FnMut(u64) -> Result<bool, E>) -> Result<usize, GateError>
where
    E: std::fmt::Display,
{
    let mut probe = |c: u64| holds(c).map_err(|e| GateError::from(e.to_string()));
    let (mut lo, mut hi) = (0u64, FOLDER_LIMIT / FOLDER_STEP + 1);
    if probe(FOLDER_LIMIT)? {
        lo = FOLDER_LIMIT / FOLDER_STEP;
    }
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if probe(mid * FOLDER_STEP)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return Err(format!(
            "no context of {FOLDER_STEP} positions or more holds the folder's whole model on the card"
        )
        .into());
    }
    let ctx = lo * FOLDER_STEP;
    eprintln!("ctx rule=folder-fit ctx={ctx} step={FOLDER_STEP} limit={FOLDER_LIMIT}");
    Ok(usize::try_from(ctx)?)
}

/// The folder fit's context unit and its upper bound (the Mini's trained context).
const FOLDER_STEP: u64 = 1024;
const FOLDER_LIMIT: u64 = 1 << 20;

/// The draft the engine thread opens beside the model, as `BLOOMERY_DRAFT` and the files
/// decided before the plan.
#[derive(Clone)]
struct OpenDraft {
    /// The draft word: `lookup` or `recall`, or `dspark` with its folder.
    word: DraftWord,
    /// The width chooser's mode.
    width: WidthMode,
    /// The form the DSpark draft was found in, a checkpoint folder or a GGUF file.
    source: Option<DsparkForm>,
    /// The target's visits the draft taps, read from its statement before the plan.
    taps: Vec<usize>,
    /// What the plan sets aside for a DSpark draft beside its context planes, and the bytes a
    /// position of context adds to it, computed from the opened draft's own file and shape in
    /// either form ([`draft_open::Draft::reserve_fixed`], [`draft_open::Draft::reserve_per_pos`]);
    /// 0 for the lookup and the recall draft.
    reserve_fixed: u64,
    reserve_per_pos: u64,
    /// The folder target's dense setting and pass count, read again for the draft's anchor.
    dense: (bool, Option<usize>),
}

/// What the engine thread opens the model with.
struct OpenSeat {
    card: String,
    device: Option<DeviceId>,
    /// The target's path, opened again for the draft's anchor rows.
    path: PathBuf,
    /// The model's open ([`Weights::hand_over`]).
    model: OpenModel,
    /// The slot's positions the visits' stores are sized for.
    ctx: usize,
    /// Resident sequences planned and allocated on the card.
    slots: NonZeroUsize,
    /// The draft the load serves, `None` for the plain path.
    draft: Option<OpenDraft>,
    /// LoopCD-Hidden's strength and reference pass, where the strength is set and not 0
    /// (`GpuModel::set_loopcd`, applied before the step is captured).
    loopcd: Option<(f32, u32)>,
    /// The rows the prompt pass's routed GEMMs read (`BLOOMERY_INK2_PASS_ACT`).
    pass_act: Ink2PassAct,
    /// The wide verify window the conv rings are built for (`BLOOMERY_RECALL_WIDE`), `None` the
    /// captured verify's. A placed load builds for the window its inputs carry, which is this one.
    window: Option<place::WideVerify>,
    /// The placed load's inputs, for a file whose experts the card leg does not run.
    placed: Option<PlacedOpen>,
    /// `BLOOMERY_XSTREAM` as set; unset, [`xstream_word`]'s.
    xstream: Option<&'static str>,
    /// `BLOOMERY_PIN_MAIN`'s ask: the engine thread this open runs on is pinned to the pool's
    /// dispatcher slot under it ([`pin::engine`]).
    pin_main: bool,
    /// `--kv-giveback`: [`KvGiveback::Reset`] has a reset restore the card experts the K/V floor's
    /// fits demoted ([`Body::set_kv_giveback`], set before the first capture); the default
    /// [`KvGiveback::Off`] leaves the pool demoted until the load ends.
    giveback: KvGiveback,
    /// The image encoder `--mmproj` seated for the plan: its presence makes the load a media
    /// load, and its tower loads after the model's captures.
    #[cfg(feature = "vision")]
    vision: Option<vision_seat::Opened>,
}

/// Per-slot decode/media tracking on [`Inkling2`].
#[derive(Clone, Copy, Default)]
struct SlotFlags {
    /// The request being served carries an image in its prompt: its steps are plain
    /// ([`Inkling2::pass`]) while the draft is told of each.
    plain: bool,
    /// Whether a step or a pass ran since the last prompt call: the next prompt call opens a
    /// request.
    decoded: bool,
}

/// The model's session, in graph mode with its step captured, and the draft beside it.
struct Inkling2 {
    /// Declared first: the DSpark draft reads the target's output matrix in place, so it is
    /// dropped before the session that owns the target.
    draft: ServedDraft<Body>,
    s: Session<Body>,
    ctx: usize,
    /// The buffer the head's padded logits row is read into.
    row: std::cell::RefCell<Vec<f32>>,
    /// Per-slot media/decode flags, indexed by `self.s.selected()`.
    slot_flags: Vec<SlotFlags>,
    /// `--kv-giveback`: with [`KvGiveback::Reset`] a reset prints its own wall
    /// ([`Inkling2::note_giveback`]).
    giveback: KvGiveback,
    /// The resident image encoder under `--mmproj`.
    #[cfg(feature = "vision")]
    vision: Option<vision_seat::Resident>,
}

impl Inkling2 {
    /// The model `a.model` opens on the planned card, the step graph captured, the `load`
    /// record on stderr, then the draft beside it: the lookup's verify captured, the DSpark
    /// draft loaded on the target's card with its `load draft=dspark` record and its verifies
    /// captured. The calling thread, the engine thread, pinned to the
    /// dispatcher's cpu slot first ([`pin::engine`]), whatever the shape: a placed load's
    /// host legs call the pool from it, and a whole-card load reads its file on the pool.
    fn open(a: OpenSeat) -> Result<Inkling2, GateError> {
        let pinned = pin::engine(a.pin_main);
        let t = Instant::now();
        let file = (a.model)()?;
        let opened = t.elapsed();
        let (placed, residency) = a
            .placed
            .as_ref()
            .map_or((false, Residency::Off), |p| (true, p.residency));
        let mut m = match a.placed {
            None => {
                let gpu = Gpu::open_card_after_hook(&a.card, a.device)?;
                GpuModel::<Body>::open_with(gpu, file, a.ctx, a.window)?
            }
            Some(p) => {
                let (split, _) = file.into_whole();
                let plan = p.inputs.plan_with_slots(
                    &p.machine,
                    a.ctx as u64,
                    &p.levers,
                    bloomery_gpu::NATIVE_FP4,
                    p.slots,
                )?;
                GpuModel::<Body>::open_placed_with(split, &plan, &p.inputs, 0, p.host, p.residency)?
            }
        };
        // The pass's stream by the common rule's set path, the word then why: a mixed load's
        // unset word is [`xstream_word`]'s; a whole-card load streams nothing, and a set `admit`
        // or `split` is refused on it by name.
        if placed || a.xstream.is_some() {
            let (gpu, _, body) = m.body_parts(NAME)?;
            let word = xstream_word(a.xstream, residency, body.pass_rows() > 0);
            let line = xstream_rule(gpu, body, Some(word), Stage::A, residency)?;
            let why = match (a.xstream, word) {
                (Some(_), _) => "(set)",
                (None, "admit") => "(unset: the pass's pick under a residency)",
                (None, _) => "(unset: no residency machine or no prompt pass)",
            };
            eprintln!("{}", line.replace("(set)", why));
        }
        if let Some((omega, reference)) = a.loopcd {
            m.set_loopcd(omega, reference)?;
        }
        m.set_pass_act(a.pass_act)?;
        // The K/V give-back before the first capture: refused by name on a load that holds no
        // rooms or runs no residency machine, which [`run`] has refused earlier where the plan
        // says so.
        if a.giveback == KvGiveback::Reset {
            m.body_parts(NAME)?
                .2
                .set_kv_giveback(KvGiveback::Reset)
                .map_err(|e| format!("--kv-giveback reset: {e}"))?;
        }
        // An image input makes the load a media load before the first capture: its staging and
        // its record of the images are the body's, and a draft's taps are refused on it, so the
        // seat opens no DSpark draft beside an encoder ([`draft_of`]); the recall draft, which
        // taps nothing, it may.
        #[cfg(feature = "vision")]
        if a.vision.is_some() {
            m.enable_media()?;
        }
        // The draft's taps before the first capture: a capture made before them would not write
        // them.
        let taps = match &a.draft {
            Some(d) if d.word == DraftWord::Dspark => Some(dspark_taps(d)?),
            _ => None,
        };
        if let Some(taps) = taps {
            m.set_draft_taps(&taps)?;
        }
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        let padded = m.n_vocab()?;
        let mut s = Session::from_model(m, u32::try_from(a.ctx)?);
        if a.slots.get() > 1 {
            s.add_slots(a.slots.get())?;
        }
        let total = t.elapsed();
        {
            let m = s.model();
            Record::new(&record::LOAD_INKLING2)
                .w("arch", Body::arch().name())
                .u("resident_bytes", m.resident_bytes())
                .u("ctx", m.ctx_max())
                .u("slots", s.slots())
                .u("layers", m.layers().len())
                .u("passes", m.body(NAME)?.passes())
                .u("visits", m.body(NAME)?.visit_table().len())
                .u("graph_nodes", nodes)
                .w("pin_main", if a.pin_main { "on" } else { "off" })
                .w("pinned", pinned)
                .f("load_s", total.as_secs_f64())
                .eprint();
            record::eprint_load_phases(m, total, opened);
        }
        // The encoder after the model's captures: its tower loads on the card the plan seated.
        #[cfg(feature = "vision")]
        let vision = vision_seat::open_resident(s.model().gpu().context(), a.vision)?;
        let n_slots = s.slots();
        let draft = match a.draft.as_ref() {
            None => ServedDraft::off(),
            Some(d) if d.word == DraftWord::Lookup => {
                ServedDraft::lookup(&mut s, n_slots, d.width, &mut Quiet, None)?
            }
            Some(d) if d.word == DraftWord::Recall => match a.window.map(place::WideVerify::rows) {
                None => ServedDraft::recall::<RECALL_WIDTH, RECALL_ROWS>(
                    &mut s, n_slots, d.width, &mut Quiet, None,
                )?,
                Some(24) => {
                    ServedDraft::recall::<23, 24>(&mut s, n_slots, d.width, &mut Quiet, None)?
                }
                Some(32) => {
                    ServedDraft::recall::<31, 32>(&mut s, n_slots, d.width, &mut Quiet, None)?
                }
                Some(rows) => {
                    return Err(format!(
                        "BLOOMERY_RECALL_WIDE={rows}: the recall draft's wide window is 24 or 32 rows"
                    )
                    .into());
                }
            },
            Some(d) => open_dspark(&mut s, (&a.path, &a.card, a.device, a.ctx), d)?,
        };
        Ok(Inkling2 {
            draft,
            s,
            ctx: a.ctx,
            row: std::cell::RefCell::new(vec![0.0; padded]),
            slot_flags: vec![SlotFlags::default(); n_slots],
            giveback: a.giveback,
            #[cfg(feature = "vision")]
            vision,
        })
    }

    /// What the reset's K/V give-back did, as `elastic` records: each move it made or held
    /// (`site=reset`) and `stat elastic` after them, and the reset's own wall (`wall` of
    /// [`Session::reset`], the give-back's fill and seed inside it) in one line. Nothing on a load
    /// with the give-back off, and at a reset that moved nothing (the give-back is due only past
    /// the floor) the wall line alone.
    fn note_giveback(&mut self, wall: std::time::Duration) -> Result<(), GateError> {
        if self.giveback != KvGiveback::Reset {
            return Ok(());
        }
        let (_, _, body) = self.s.model_mut().body_parts(NAME)?;
        let moves = body.take_moves();
        elastic::note_giveback(
            wall,
            &moves,
            &body.kv_giveback_stats(),
            &body.kv_giveback_phases(),
        );
        Ok(())
    }

    /// The body's keep rule ([`Session::keep_query`]): `n` from the body's floor up to the held
    /// sequence, else the nearest checkpoint at or below `n`, else nothing; the sentence names
    /// the rule that kept less.
    fn body_keep(&self, n: usize) -> (usize, Option<String>) {
        self.s.keep_query(n)
    }
}

/// The DSpark draft's taps, read from its statement before the plan and handed to the target's
/// first capture.
#[cfg(feature = "dspark-hf")]
fn dspark_taps(d: &OpenDraft) -> Result<Vec<usize>, GateError> {
    dspark_form(d)?;
    Ok(d.taps.clone())
}

/// The DSpark draft beside the session `s`'s target, on the target's card: its anchor's rows
/// from the target at `a.path` (a GGUF file's header, or a checkpoint folder's part source),
/// the common owner loaded ([`draft_open::open`]) and set behind the width chooser
/// ([`ServedDraft::dspark`]), its verifies captured. The `load draft=dspark` record is printed
/// between the two.
#[cfg(feature = "dspark-hf")]
fn open_dspark(
    s: &mut Session<Body>,
    (path, card_name, device, ctx): (&Path, &str, Option<DeviceId>, usize),
    d: &OpenDraft,
) -> Result<ServedDraft<Body>, GateError> {
    let t = Instant::now();
    let form = dspark_form(d)?;
    let (anchor, hp) = anchor_of(path, d.dense)?;
    let draft = draft_open::Draft::open(form, &hp)?;
    // The common loop names its card for the life of the process.
    let card: &'static str = Box::leak(card_name.to_owned().into_boxed_str());
    let gpu = Gpu::open_card(card, device)?;
    let mut spark = draft_open::open(s.model(), gpu, card, anchor, &draft, ctx)?;
    let (free, total) = spark.mem_info()?;
    Record::new(&record::LOAD_DRAFT)
        .w("draft", "dspark")
        .w("card", spark.card())
        .u("width", VERIFY_ROWS - 1)
        .list("target_layers", draft.taps())
        .u("feature_width", (draft.taps().len() * hp.n_embd) as u64)
        .u("resident", spark.resident_bytes() as u64)
        .u("working", spark.held().working)
        .u("reserve", d.reserve_at(ctx as u64))
        .u("taken", spark.taken_bytes() as u64)
        .u("draft_card_free", free as u64)
        .u("draft_card_total", total as u64)
        .f("load_s", t.elapsed().as_secs_f64())
        .eprint();
    // The draft's load left its own context current; the verify captures read the stream's.
    s.model().gpu().context().bind_to_thread()?;
    ServedDraft::dspark::<draft_open::Ink2Dspark, VERIFY_ROWS>(
        s,
        spark,
        d.width,
        &mut Quiet,
        Some(draft.file),
    )
    .map_err(Into::into)
}

/// `BLOOMERY_DRAFT=dspark` in a build without the draft's reader: the word is refused at
/// `check` ([`draft_asked`]); a start that reached the load with it is refused again here.
#[cfg(not(feature = "dspark-hf"))]
fn dspark_taps(_d: &OpenDraft) -> Result<Vec<usize>, GateError> {
    Err(no_dspark_reader())
}

/// As [`dspark_taps`].
#[cfg(not(feature = "dspark-hf"))]
fn open_dspark(
    _s: &mut Session<Body>,
    _open: (&Path, &str, Option<DeviceId>, usize),
    _d: &OpenDraft,
) -> Result<ServedDraft<Body>, GateError> {
    Err(no_dspark_reader())
}

/// The refusal of `dspark` in a build without the DSpark draft's reader.
#[cfg(not(feature = "dspark-hf"))]
fn no_dspark_reader() -> GateError {
    "BLOOMERY_DRAFT=dspark: this build reads no DSpark draft (the dspark-hf feature)".into()
}

/// The form the DSpark draft was found in, as the plan was told it.
#[cfg(feature = "dspark-hf")]
fn dspark_form(d: &OpenDraft) -> Result<&DsparkForm, GateError> {
    Ok(d.source
        .as_ref()
        .ok_or_else(|| "BLOOMERY_DRAFT=dspark: nothing states the draft".to_owned())?)
}

/// The block's anchor rows from the target at `path`: a GGUF file's header, or a checkpoint
/// folder's part source read as the target's load reads it (`dense`, `passes`).
#[cfg(feature = "dspark-hf")]
fn anchor_of(
    path: &Path,
    (q8, passes): (bool, Option<usize>),
) -> Result<(bloomery_gpu::dspark::ctx_dense::AnchorEmbed, Hparams), GateError> {
    if path.is_dir() {
        #[cfg(feature = "checkpoint")]
        {
            let f = open_folder(path, q8, passes)?;
            let hp = Hparams::read(&f.header).map_err(|e| format!("{}: {e}", path.display()))?;
            let anchor = draft_open::anchor_of_folder(&f.source, &hp)?;
            return Ok((anchor, hp));
        }
        #[cfg(not(feature = "checkpoint"))]
        {
            let _ = (q8, passes);
            return Err(folder::without_checkpoint(path));
        }
    }
    let target = Arc::new(Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?);
    let hp = Hparams::read(&target).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((draft_open::anchor_of_file(&target, &hp)?, hp))
}

impl Seat for Inkling2 {
    fn pos(&self) -> usize {
        self.s.model().pos() as usize
    }

    fn ctx_max(&self) -> usize {
        self.ctx
    }

    fn slots(&self) -> usize {
        self.s.slots()
    }

    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        if slot == self.s.selected() {
            return Ok(());
        }
        self.s.select_slot(slot)?;
        self.draft.moved();
        Ok(())
    }

    /// The body's prompt rule ([`Prompt::prompt`]) over `ids`, through the draft
    /// ([`ServedDraft::prefill`]: the DSpark draft's own call takes the call's tapped rows, the
    /// lookup the call's ids).
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
        let slot = self.s.selected();
        if self.slot_flags[slot].decoded {
            self.slot_flags[slot].plain = false;
            self.slot_flags[slot].decoded = false;
        }
        // The sequence this call extends holds an image: the request carries it, though its own
        // call feeds none (the cache kept the image's rows with the prefix).
        if !self.s.model().image_rows()?.is_empty() {
            self.slot_flags[slot].plain = true;
        }
        self.draft.prefill(&mut self.s, ids, |s| {
            Ok(<Body as Prompt>::prompt(s.model_mut(), ids)?)
        })
    }

    /// A prompt's last call with its last id the pass's last row ([`prefill_closing`]): the pass
    /// leaves the stores and the head's row where that id's step would, so the call closes and the
    /// row is read after it. The body's prompt rule is this one call, the gate's seat answer too.
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        let closes = self.s.model().body(NAME)?.pass_rows() > 0;
        prefill_closing(self, ids, row, closes)
    }

    /// The resident encoder's media description ([`vision_seat::Resident::media`]); `None`
    /// without `--mmproj`, a seat that takes no image.
    #[cfg(feature = "vision")]
    fn media_model(&self) -> Option<SharedMediaModel> {
        self.vision.as_ref().map(vision_seat::Resident::media)
    }

    /// Each feed's image encoded on the resident encoder and read back as bf16, one row a
    /// position of its span ([`vision_seat::Resident::encode_whole`]), then one prompt call with
    /// the rows in place of their positions' embeddings ([`vision_seat::Encoded::prompt`],
    /// `Body::prefill_media`). The encode binds the model's card back before the prompt call.
    /// The request runs plain steps from here ([`Inkling2::plain`]): an image is never drafted,
    /// and the recall draft is fed the call's ids beside the plain call
    /// ([`ServedDraft::prefill_media`]).
    #[cfg(feature = "vision")]
    fn prefill_media(&mut self, ids: &[u32], feeds: &[MediaFeed]) -> Result<u32, GateError> {
        let slot = self.s.selected();
        self.slot_flags[slot].plain = !feeds.is_empty();
        self.slot_flags[slot].decoded = false;
        let Inkling2 {
            s, vision, draft, ..
        } = self;
        let Some(v) = vision.as_mut() else {
            return Err("no --mmproj: this seat serves no image".into());
        };
        draft.prefill_media(s, ids, |s| {
            let encoded = v.encode_whole(
                s.model().gpu().context(),
                feeds
                    .iter()
                    .map(|f| vision_seat::Image::of(f.at, &f.prepared)),
            )?;
            encoded.prompt::<Body, _>(s, ids, |rows| rows.media_spans())
        })
    }

    /// One plain step, which the draft takes in ([`ServedDraft::stepped`]: the lookup's context
    /// gains the position, the DSpark draft the step's tapped row).
    fn step(&mut self, last: u32) -> Result<u32, GateError> {
        let slot = self.s.selected();
        self.slot_flags[slot].decoded = true;
        let next = self.s.model_mut().step(&[last])?;
        self.draft.stepped(&mut self.s, last, next)?;
        Ok(next)
    }

    /// One pass from `last` through the draft ([`ServedDraft::pass`]): the proposal verified by
    /// the body's pass, the rows the target agrees with kept and the rest taken back; the plain
    /// step without one, and the plain step for a request that carries an image, whose positions
    /// a draft is never given.
    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, GateError> {
        let slot = self.s.selected();
        self.slot_flags[slot].decoded = true;
        if self.slot_flags[slot].plain {
            out.push(self.step(last)?);
            return Ok(Drafted::default());
        }
        match self.draft.pass(&mut self.s, last, out)? {
            Some(counts) => Ok(counts),
            None => {
                out.push(self.step(last)?);
                Ok(Drafted::default())
            }
        }
    }

    /// The most rows a pass verifies ([`ServedDraft::rows`]): the draft's window.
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
        let slot = self.s.selected();
        self.slot_flags[slot].decoded = true;
        if self.slot_flags[slot].plain {
            let argmax = self.step(last)?;
            return super::served::sample_after_step(
                &mut self.s,
                argmax,
                history,
                sampler,
                best,
                out,
            );
        }
        self.draft
            .pass_sampled(&mut self.s, last, history, sampler, best, out)
    }

    /// The recall draft's wide window (`BLOOMERY_RECALL_WIDE`: the default where the whole-card
    /// plan holds its conv rings, else the eight-row window) takes only argmax rows, so a sampled
    /// request runs as plain steps there, its `timings.draft_off` naming `sampling`; the DSpark
    /// draft and the recall draft's eight-row window draft it ([`ServedDraft::drafts_sampled`]).
    fn drafts_sampled(&self) -> bool {
        self.draft.drafts_sampled()
    }

    /// The lookup's state is a context a slot ([`ServedDraft::slot_drafts`]); the DSpark draft
    /// serves the one sequence.
    fn slot_drafts(&self) -> bool {
        self.draft.slot_drafts()
    }

    /// The leading columns of the head's row: the head is wider than the vocabulary by its
    /// padded columns, which the server never reads and are cut here. A row wider than the head
    /// is refused by name.
    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
        let mut padded = self.row.borrow_mut();
        if row.len() > padded.len() {
            return Err(format!(
                "a logits row of {} columns for a head of {}",
                row.len(),
                padded.len()
            )
            .into());
        }
        self.s.model().logits_into(&mut padded)?;
        row.copy_from_slice(&padded[..row.len()]);
        Ok(())
    }

    /// What the K/V give-back's resets have restored over the load's life
    /// ([`bloomery_gpu::arch::inkling2::Body::kv_giveback_stats`]'s `fill_bytes`): this seat's
    /// row attaches the give-back, so the answer is `Some` whatever the flag says (0 with it off,
    /// where no reset restores anything).
    fn gave_back_bytes(&self) -> Option<u64> {
        let body = self.s.model().body(NAME).ok()?;
        Some(body.kv_giveback_stats().fill_bytes)
    }

    /// The model's reset: every ring and store back to empty, the position to 0; the draft
    /// starts over with it ([`ServedDraft::reset`]).
    fn reset(&mut self) -> Result<(), GateError> {
        let t = Instant::now();
        self.s.reset()?;
        self.note_giveback(t.elapsed())?;
        let slot = self.s.selected();
        self.slot_flags[slot] = SlotFlags::default();
        self.draft.reset(slot)
    }

    /// Asked only for a position [`Seat::keep`] granted: the draft no longer follows the
    /// sequence ([`ServedDraft::moved`]), and the session's cut is the body's rollback, by
    /// position from its floor up or from the checkpoint at `pos`, refused by name elsewhere
    /// (`inkling2::Body::rollback`).
    fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
        self.draft.moved();
        Ok(self.s.cut(pos)?)
    }

    /// The body's rule ([`Inkling2::body_keep`]) and the sentence that kept less; under the
    /// DSpark draft a cut anywhere but where the draft stands keeps nothing, since its prompt
    /// call starts the draft over ([`ServedDraft::keep`]).
    fn keep(&self, n: usize) -> (usize, Option<String>) {
        self.draft
            .keep(n, self.s.model().pos(), |m| self.body_keep(m))
    }

    /// How far past the checkpoint a cut to `n` restores the window rings were written
    /// ([`Session::keep_past`]), where the body's rule is what kept the prefix: under the DSpark
    /// draft a cut anywhere but where the draft stands keeps nothing, and no checkpoint is
    /// restored.
    fn keep_past(&self, n: usize) -> Option<usize> {
        if self.keep(n).0 != self.body_keep(n).0 {
            return None;
        }
        self.s.keep_past(n)
    }

    /// At every mark inside the call: the body takes a checkpoint where a prompt call ends
    /// ([`app::Prompt`]), so a call cut at a mark leaves the point a later request that shares
    /// the conversation up to it restarts from. The body keeps two points (its budget at no
    /// inner spacing): the newest mark and the call's end.
    fn splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
        marks
            .iter()
            .copied()
            .filter(|&mark| first < mark && mark < end)
            .collect()
    }

    /// Never asked: the seat's prompt cache budget is 0.
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
        Err(format!("a snapshot: {NO_CACHE}").into())
    }

    fn resume(&mut self, _state: &dyn Saved) -> Result<(), GateError> {
        Err(format!("a resume: {NO_CACHE}").into())
    }

    /// `engine.draft` and the draft's resident bytes, when one is served
    /// ([`ServedDraft::props`]).
    fn props(&self, p: EngineProps) -> EngineProps {
        self.draft.props(p)
    }

    /// The draft's width record of the last request printed ([`ServedDraft::close`]).
    fn close(&mut self) -> Result<(), GateError> {
        self.draft.close();
        Ok(())
    }

    fn note(note: &CacheNote) {
        note_line(NAME, note);
    }
}

/// What the unset `BLOOMERY_DRAFT` serves: the DSpark draft under the width chooser where its
/// folder is found and the whole-card plan holds it beside the context, else the recall draft, else
/// the plain path ([`draft_of`]). The serving default; false serves the plain path unset, as `off`
/// does.
const UNSET_SERVES_DSPARK: bool = true;

/// Why the unset word serves the recall draft under `--mmproj` ([`draft_of`]).
#[cfg(feature = "dspark-hf")]
const UNSET_UNDER_MMPROJ: &str = "unset: --mmproj serves the recall draft for the requests \
     without an image and the plain path for those with one (a media load takes no DSpark \
     draft: its taps are refused on it, and a media call hands it no features)";

/// What `BLOOMERY_DRAFT` resolved to before the plan ([`draft_of`]): the draft the load opens,
/// `None` for the plain path, and the `draft rule` record's why.
struct DraftRule {
    draft: Option<OpenDraft>,
    why: String,
    /// The draft is the unset word's: where a plan the draft's reserve (or the whole-card plan
    /// the verify needs) leaves short, the DSpark draft yields to the recall draft and either to
    /// the plain path ([`DraftRule::plain`]); a set word's is the plan's refusal.
    unset: bool,
}

impl DraftRule {
    /// The recall draft the unset word serves where it finds no DSpark draft to serve, `why`
    /// the record's reason: the draft reads no file and sets no bytes aside, and a plan that does not
    /// hold the verify beside the context serves the plain path instead ([`DraftRule::unset`]).
    fn unset_recall(width: WidthMode, dense: (bool, Option<usize>), why: String) -> DraftRule {
        DraftRule {
            draft: Some(OpenDraft {
                word: DraftWord::Recall,
                width,
                source: None,
                taps: Vec::new(),
                reserve_fixed: 0,
                reserve_per_pos: 0,
                dense,
            }),
            why,
            unset: true,
        }
    }

    /// The plain path for `why`; a set width lever is refused by name, since nothing drafts.
    fn plain(levers: &Levers, why: String) -> Result<DraftRule, GateError> {
        refuse_plain_width(levers, Some(&why))?;
        Ok(DraftRule {
            draft: None,
            why,
            unset: false,
        })
    }

    /// The `draft rule` record on stderr.
    fn eprint(&self) {
        let drafts = self.draft.as_ref().map_or("off", |d| match d.word {
            DraftWord::Lookup => "lookup",
            DraftWord::Recall => "recall",
            _ => "dspark",
        });
        Record::new(&record::DRAFT_RULE)
            .w("drafts", drafts)
            .w("why", &self.why)
            .eprint();
    }
}

/// `word` with an image input: a draft word is refused by name (an image's rows stand in for the
/// ids and the features of their positions, which a draft would read), and `off` and the unset
/// word pass ([`draft_of`]).
fn images_refuse_draft(word: Option<DraftWord>, images: bool) -> Result<(), GateError> {
    match word {
        Some(w @ (DraftWord::Lookup | DraftWord::Recall | DraftWord::Dspark)) if images => {
            Err(format!(
                "BLOOMERY_DRAFT={w} with --mmproj: an image with a draft is refused (an image's \
                 rows stand in for the ids and the features of their positions, which a draft \
                 reads); unset BLOOMERY_DRAFT or set it to off, or serve no image"
            )
            .into())
        }
        _ => Ok(()),
    }
}

/// The draft the seat serves, as `BLOOMERY_DRAFT`, the width chooser's mode and the files decide
/// before any plan. `lookup` and `recall` need no file; `dspark` reads its folder or GGUF file
/// ([`dspark_source_of`]) and holds the draft's taps against the target's visits ([`visits_of`])
/// and its head against the type of a file's output matrix (`head`; `None` for a folder's); a draft
/// word asks for a whole-card load, each miss refused by name. Unset takes the DSpark draft as
/// `dspark` would ([`UNSET_SERVES_DSPARK`]), and each miss — no folder or file, two candidates, a
/// GGUF draft of another model, a build without the draft's reader, taps past the visits, an output
/// matrix the draft's head does not read — is the recall draft with its why instead of a refusal; a
/// load the verify does not run on is the plain path with its why. With an image input (`images`) a
/// set draft word is refused by name ([`images_refuse_draft`]), and the unset word serves the
/// recall draft: a DSpark draft is never opened beside an encoder.
fn draft_of(
    levers: &Levers,
    (path, hp, head): (&Path, &Hparams, Option<GgmlType>),
    (shape, dense): (Shape, (bool, Option<usize>)),
    images: bool,
    multi_slot: bool,
) -> Result<DraftRule, GateError> {
    let (word, width) = draft_asked(levers)?;
    images_refuse_draft(word, images)?;
    let word = match word {
        Some(DraftWord::Off) => return DraftRule::plain(levers, "BLOOMERY_DRAFT=off".to_owned()),
        None if !UNSET_SERVES_DSPARK => {
            return DraftRule::plain(levers, "unset: the plain path".to_owned());
        }
        Some(DraftWord::Mtp) => unreachable!("draft_asked refused the word"),
        w => w,
    };
    let unset = word.is_none();
    let named = word.map_or_else(|| "unset".to_owned(), |w| format!("BLOOMERY_DRAFT={w}"));
    if let Some(passes) = levers.ink2_passes() {
        let why = format!(
            "a draft's taps name the visits of the checkpoint's own pass count; \
             BLOOMERY_INK2_PASSES={passes} walks another count"
        );
        if unset {
            return DraftRule::plain(levers, format!("unset: {why}"));
        }
        return Err(format!("{named}: {why}. Unset one of the two").into());
    }
    let load = match shape {
        Shape::Whole => None,
        Shape::Mixed => Some("mixed"),
        Shape::Hosted => Some("hosted"),
    };
    if let Some(load) = load {
        let why = format!(
            "a draft verifies its rows by the body's whole-card pass and reads its taps from the \
             whole-card walk; {} takes the {load} load",
            path.display()
        );
        if unset {
            return DraftRule::plain(levers, format!("unset: {why}"));
        }
        return Err(format!(
            "{named}: {why}. Serve the whole model on one card (a larger --place card, or the \
             Mini's file), or unset the draft"
        )
        .into());
    }
    if let Some(history @ (DraftWord::Lookup | DraftWord::Recall)) = word {
        return Ok(DraftRule {
            draft: Some(OpenDraft {
                word: history,
                width,
                source: None,
                taps: Vec::new(),
                reserve_fixed: 0,
                reserve_per_pos: 0,
                dense,
            }),
            why: named,
            unset: false,
        });
    }
    // A media load takes no DSpark draft: the body refuses its taps on one
    // (`GpuModel::enable_media`), and a media call hands that draft no features
    // ([`ServedDraft::prefill_media`]). So under `--mmproj` the unset word, the only one left
    // there, serves the recall draft.
    #[cfg(feature = "dspark-hf")]
    if images {
        return Ok(DraftRule::unset_recall(
            width,
            dense,
            UNSET_UNDER_MMPROJ.to_owned(),
        ));
    }
    if unset && multi_slot {
        return Ok(DraftRule::unset_recall(
            width,
            dense,
            "unset: --parallel serves multiple slots (DSpark drafts one slot; recall drafts every \
             slot)"
                .to_owned(),
        ));
    }
    #[cfg(feature = "dspark-hf")]
    {
        // A miss the unset word serves recall with its why; a set word's is the refusal.
        let missed = |why: String, hint: &str| -> Result<DraftRule, GateError> {
            if unset {
                return Ok(DraftRule::unset_recall(
                    width,
                    dense,
                    format!("unset: {why}"),
                ));
            }
            Err(format!("{named}: {why}{hint}").into())
        };
        let found = match dspark_source_of(path) {
            Ok(found) => found,
            Err(why) => return missed(why, ""),
        };
        let Some((form, from)) = found else {
            let why = if path.is_dir() {
                format!("{} holds no mtp.safetensors", path.display())
            } else {
                format!(
                    "no dspark-*.gguf beside {} and BLOOMERY_DSPARK_MODEL is unset",
                    path.display()
                )
            };
            return missed(
                format!("no DSpark draft folder or file: {why}"),
                "; set BLOOMERY_DSPARK_MODEL to the official checkpoint folder (config.json and \
                 mtp.safetensors) or to the draft's GGUF file, or set BLOOMERY_DRAFT=off",
            );
        };
        let at = match &form {
            DsparkForm::Folder(p) | DsparkForm::Gguf(p) => p.clone(),
        };
        let draft = match draft_open::Draft::open(&form, hp) {
            Ok(draft) => draft,
            // A folder's refusal stays one for the unset word too; a GGUF's is a plain path with
            // its why (a draft of another model, a type the load does not read, a missing tensor).
            Err(e) if unset && matches!(form, DsparkForm::Gguf(_)) => {
                return Ok(DraftRule::unset_recall(width, dense, format!("unset: {e}")));
            }
            Err(e) => return Err(e),
        };
        let visits = visits_of(hp);
        if draft.taps().iter().any(|&t| t > visits) {
            let why = format!(
                "the draft at {} taps the visits {:?}, and {} walks {visits} visits: the draft is \
                 the Mini's (48 visits)",
                at.display(),
                draft.taps(),
                path.display()
            );
            return missed(why, "");
        }
        if let Some(Err(e)) = head.map(|ty| draft.takes_head(ty)) {
            return missed(format!("{}: {e}", path.display()), "");
        }
        Ok(DraftRule {
            why: format!(
                "{named}, {} ({from}, {})",
                draft.file.display(),
                form_name(&form)
            ),
            draft: Some(OpenDraft {
                word: DraftWord::Dspark,
                width,
                taps: draft.taps().to_vec(),
                source: Some(form),
                reserve_fixed: draft.reserve_fixed((place::PASS_ROWS, hp.n_embd)),
                reserve_per_pos: draft.reserve_per_pos(),
                dense,
            }),
            unset,
        })
    }
    #[cfg(not(feature = "dspark-hf"))]
    {
        let _ = (hp, head);
        if unset {
            return Ok(DraftRule::unset_recall(
                width,
                dense,
                "unset: this build reads no DSpark draft (the dspark-hf feature)".to_owned(),
            ));
        }
        Err(no_dspark_reader())
    }
}

/// The DSpark draft and where it was found, through the common discovery
/// ([`refset::arch::draft`]): `$BLOOMERY_DSPARK_MODEL` (a checkpoint folder or a GGUF file, refused
/// by name in neither form), else what sits beside the target ([`dspark_beside`]: its own
/// `mtp.safetensors` for a folder, the one `dspark-*.gguf` for a GGUF file); `None` for neither. Two
/// candidates beside the target, and a path in neither form, are the common function's error text.
#[cfg(feature = "dspark-hf")]
fn dspark_source_of(target: &Path) -> Result<Option<(DsparkForm, &'static str)>, String> {
    use refset::arch::draft::{DraftFrom, dspark_lever, dspark_pick};

    let lever = dspark_lever();
    let set = lever.as_deref().map(Path::new);
    let Some((path, from)) = dspark_pick(set, target).map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    let form = DsparkForm::of(&path).map_err(|e| match set {
        Some(_) => format!("BLOOMERY_DSPARK_MODEL: {e}"),
        None => e.to_string(),
    })?;
    let from = match from {
        DraftFrom::Lever(_) => "BLOOMERY_DSPARK_MODEL",
        DraftFrom::Folder => "the target's folder",
        DraftFrom::Beside | DraftFrom::Family(_) => "beside the target",
    };
    Ok(Some((form, from)))
}

/// The form's name for the `draft rule` record.
#[cfg(feature = "dspark-hf")]
fn form_name(form: &DsparkForm) -> &'static str {
    match form {
        DsparkForm::Folder(_) => "checkpoint folder",
        DsparkForm::Gguf(_) => "GGUF file",
    }
}

/// The visits a file walks: its stored layers, the core's once more a pass past the first.
fn visits_of(hp: &Hparams) -> usize {
    match hp.loop_ {
        Some(lp) if lp.passes > 1 => {
            hp.n_layer + (lp.core_end.saturating_sub(lp.core_start)) * (lp.passes - 1)
        }
        _ => hp.n_layer,
    }
}

/// A probe that carries no plan: the context is chosen on each plan's outcome alone, and the
/// plan at the chosen context is made once more, by the machine that holds the draft's reserve
/// there ([`machine_at`]).
fn unit<P>(probe: Probe<P>) -> Probe<()> {
    match probe {
        Probe::Holds(_) => Probe::Holds(()),
        Probe::Short(short) => Probe::Short(short),
    }
}

/// The machine the seat plans over at `ctx` positions: the placement's, the side model's bytes
/// set aside ([`beside::reserve_on`]), the sequence's checkpoints ([`checkpoints_of`]: the host
/// bytes its points pin) and, under a DSpark draft, the draft's reserve
/// ([`OpenDraft::reserve_at`]). Nothing of the lookup's: its verify runs on the body's own pass.
/// The one place that says where the token table sits: a whole-card plan (the whole shape's, and
/// every plan under a draft, which asks for the whole-card load) plans over `make_whole`'s
/// machine, whose stage card counts the table the load uploads; the placed shapes plan over
/// `make_host_table`'s, whose table stays on the host, where the placed body gathers
/// its rows.
fn machine_at(
    (make_host_table, make_whole): (impl Fn(usize) -> Machine, impl Fn(usize) -> Machine),
    (layers, held): (usize, Beside),
    (shape, draft): (Shape, Option<&OpenDraft>),
    (inputs, ctx, slots): (&Inputs, u64, usize),
) -> Result<Machine, PlaceError> {
    let mut machine = if shape == Shape::Whole || draft.is_some() {
        make_whole(layers)
    } else {
        make_host_table(layers)
    };
    beside::reserve_on(&mut machine, held);
    reserve_checkpoints_of(&mut machine, (&inputs.hp, inputs.verify_window), ctx, slots)?;
    if let Some(bytes) = draft.map(|d| d.reserve_at(ctx)) {
        machine.reserve(draft_reserve(Device::Card(0), bytes))?;
    }
    Ok(machine)
}

/// The host bytes one sequence's checkpoints pin at most in a load of `ctx` positions: the
/// body's budget of its price ([`checkpoint_price`]), refused by name as the rule refuses.
fn checkpoint_budget(
    (hp, window): (&Hparams, Option<place::WideVerify>),
    ctx: u64,
) -> Result<u64, GateError> {
    let price = checkpoint_price(hp, usize::try_from(ctx)?, window)?;
    Ok(bloomery_gpu::checkpoint::budget(price, ctx)?)
}

/// `machine`'s host with `slots` sequences' checkpoints reserved
/// ([`reserve_checkpoints`]) for a load of `ctx` positions: `slots` sequences of the body's price
/// ([`checkpoint_price`]: the conv rings and the windowed visits' window rows of a point, two
/// points a sequence), the figure the body's `Checkpoints` is made with, so the plan's host need
/// holds the host slots the load pins. A price or reserve the rule refuses is refused by name.
fn reserve_checkpoints_of(
    machine: &mut Machine,
    (hp, window): (&Hparams, Option<place::WideVerify>),
    ctx: u64,
    slots: usize,
) -> Result<(), PlaceError> {
    let refused = |what: &str, e: &dyn std::fmt::Display| PlacementError::Metadata {
        key: "attention.sliding_window".to_owned(),
        detail: format!("the checkpoint {what} at {ctx} positions: {e}"),
    };
    let at = usize::try_from(ctx).unwrap_or(usize::MAX);
    let price = checkpoint_price(hp, at, window).map_err(|e| refused("price", &e))?;
    reserve_checkpoints(machine, Seqs::priced(slots, price), ctx)
        .map_err(|e| refused("reserve", &e))?;
    Ok(())
}

/// The plan of `inputs` on `machine` at `ctx` positions: under a draft the whole-card plan (a
/// draft asks for the whole-card load), else the seat's shape's.
fn plan_on<'a>(
    machine: &'a Machine,
    (inputs, plan_levers): (&'a Inputs, &'a PlanLevers),
    (shape, drafted): (Shape, bool),
    ctx: u64,
    slots: NonZeroUsize,
) -> Result<Plan<'a>, PlaceError> {
    if drafted {
        whole_card_plan(inputs, machine, ctx, plan_levers, slots)
    } else {
        seat_plan(inputs, machine, ctx, plan_levers, shape, slots)
    }
}

impl OpenDraft {
    /// What the plan sets aside for the draft at `ctx` positions: a DSpark draft's
    /// ([`draft_open::Draft::reserve`]), nothing for the lookup.
    fn reserve_at(&self, ctx: u64) -> u64 {
        self.reserve_fixed + self.reserve_per_pos * ctx
    }
}

/// The seat's flags: the common set ([`SeatFlags`]) and the image input's.
pub struct Args {
    seat: SeatFlags,
    vision: vision_seat::Flags,
}

impl bloomery_gpu_gates::bind::HoldsCache for Args {
    fn cache(&self) -> &serve::cachepolicy::CachePolicy {
        &self.seat.cache
    }
}

/// What `--no-mmproj` is told: the seat picks no `--hf` repo's projector for it to turn off.
const NO_MMPROJ: &str = "--no-mmproj: the inkling2 seat picks no --hf repo's projector, so it takes images \
                         only by --mmproj FILE; drop the flag";

/// The flags of `args`: the common set for a one-sequence body ([`SeatFlags::parse`], its
/// `--parallel` and `--place` rules of [`SeatFlags::parse_one_sequence`]) and the image input's
/// ([`vision_seat::Flags`]).
fn parse_args(args: &[String]) -> Result<Args, GateError> {
    let mut vision = vision_seat::Flags::default();
    let seat = SeatFlags::parse(args, USAGE, |flag, value| {
        if flag == "--no-mmproj" {
            return Err(NO_MMPROJ.into());
        }
        vision.take(flag, &mut std::iter::once(value))
    })?;
    if let Some(place) = seat.place {
        place.serves("inkling2", 0)?;
    }
    Ok(Args { seat, vision })
}

/// The levers (unless `read_levers` is false) and flags [`run`] reads first, checked before the
/// model is fetched ([`bloomery_gpu_gates::bind::check_seat`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<bloomery_gpu_gates::bind::CheckedSeat<Args>, GateError> {
    bloomery_gpu_gates::bind::check_seat(read_levers.then_some(ACTS_ON), args, |args, levers| {
        let a = parse_args(args)?;
        // The seat's only encoder source is `--mmproj`: no `--hf` repo's projector is picked.
        a.vision.check_before_model(false)?;
        if let Some(levers) = levers {
            let (word, _) = draft_asked(levers)?;
            images_refuse_draft(word, a.vision.mmproj()?.is_some())?;
            served::draft_slots(a.seat.parallel, word == Some(DraftWord::Dspark), true)?;
        }
        Ok(a)
    })
}

/// What `--mmproj` opened for the plan ([`vision_seat::open_seat`]): the encoder file held
/// against the text model's width and the image ids of its projector type in the vocabulary
/// (`weights` built, [`Weights::with_vocabulary`]), seated for `place`. `None` serves no image.
/// A build without the `vision` feature refuses the flag by name before this
/// ([`vision_seat::Flags::check_before_model`]).
fn vision_of(
    vision: &vision_seat::Flags,
    place: bloomery_gpu_gates::generate::Place,
    n_embd: usize,
    weights: &Weights,
) -> Result<Option<vision_seat::Opened>, GateError> {
    vision_seat::open_seat(
        vision,
        vision.encoder(false)?.as_deref(),
        place,
        &[inkling2v::PROJECTOR_TYPE],
        &TextFacts {
            n_embd,
            imrope: None,
            ple: PleImage::Absent,
        },
        &|id| weights.token_text(id),
    )
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    record::at_main_with_flags(NAME, record::BLOOMERY_SERVE_INKLING2, |flag| {
        bloomery_gpu_gates::llama_launch::serve_option(args, flag)
    });
    let (
        Args {
            seat: a,
            vision: vision_flags,
        },
        levers,
    ) = check(args, true)?.run();

    arm_screen(levers.screen());
    let path = ref_model_path()?;
    // A directory is the official checkpoint folder, opened once here: its located header plans as
    // a split does, and the header and part source go to the engine thread.
    let weights = Weights::open(&path, levers.ink2_dense_q8(), levers.ink2_passes())?;
    // `--mmproj` holds the projector's image ids against the vocabulary before the plan, so a
    // file's tokenizer is built now rather than beside the plan.
    let weights = if vision_flags.mmproj()?.is_some() {
        weights.with_vocabulary()?
    } else {
        weights
    };
    let split = weights.header();
    let first = split
        .shard(0)
        .ok_or_else(|| format!("{} opened with no shard", path.display()))?;
    let arch = Arch::detect(first).map_err(|e| format!("{}: {e}", path.display()))?;
    if arch != Arch::Inkling2 {
        return Err(format!(
            "{} is a {} file; the inkling2 seat serves inkling2 files",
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
        "inkling2",
    )?;
    let asked_window = match levers.recall_wide() {
        RecallWide::Rows(rows) => Some(place::WideVerify::new(rows)?),
        RecallWide::Off | RecallWide::Unset => None,
    };
    let inputs = match asked_window {
        Some(w) => Inputs::read(split)?.with_verify_window(w)?,
        None => Inputs::read(split)?,
    };
    let hp = Hparams::read(split).map_err(|e| format!("{}: {e}", path.display()))?;
    // The shape and the context are read off plans at the context; a mixed load under the
    // residency machine plans its experts at the K/V floor once both are chosen ([`ctx_floor`]).
    let mut plan_levers = PlanLevers {
        kv_floor: None,
        ..PlanLevers::from_levers(&levers)?
    };
    let (slots, from) = slots_given(a.parallel, a.ctx, a.auto.is_some(), DEFAULT_SLOTS)?;
    let census = gpu_census::census()?;
    let chosen = Place::choose_untiered(a.place, &census, "inkling2")?;
    chosen.record().eprint();
    let place = chosen.place;
    // The image encoder before the plan: its bytes are a reserve of the stage card unless it sits
    // on a card the placement leaves off the plan or offloads to host CPU (`vision_seat::kept`).
    let vision = vision_of(&vision_flags, place, hp.n_embd, &weights)?;
    // The side model's seat before the plan, which holds its bytes when it sits on the stage card.
    let side = side.read()?;
    let side_seat = side.as_ref().map(|s| s.seat(place)).transpose()?;
    let makers = (place.machine_untiered()?, place.machine_whole()?);
    let vision = vision_seat::kept(vision, &vision_flags, |v| {
        let probe_held = Beside {
            image: v.and_then(|o| o.seat.reserve),
            embedding: side_seat.as_ref().and_then(|s| s.reserve),
        };
        let mut m = (makers.1)(inputs.model.layers);
        beside::reserve_on(&mut m, probe_held);
        let s = Shape::of(
            &inputs,
            &m,
            &plan_levers,
            matches!(weights, Weights::File(..)),
        );
        let c = a.ctx.map_or(SEAT_STEPS.floor, |n| n as u64);
        let at_m = machine_at(
            makers,
            (inputs.model.layers, probe_held),
            (s, None),
            (&inputs, c, 1),
        )
        .map_err(|e| s.refusal(probe_held, place, e))?;
        let plan = plan_on(
            &at_m,
            (&inputs, &plan_levers),
            (s, false),
            c,
            NonZeroUsize::MIN,
        )
        .map_err(|e| s.refusal(probe_held, place, e))?;
        if s == Shape::Whole {
            Ok(vision_seat::Cost::whole(c))
        } else {
            Ok(vision_seat::Cost::of(&plan, c))
        }
    })?;
    let held = Beside {
        image: vision.as_ref().and_then(|v| v.seat.reserve),
        embedding: side_seat.as_ref().and_then(|s| s.reserve),
    };
    // The whole-card machine: the shape is read by whether the whole-card plan holds, and the
    // card's names do not depend on where the table sits.
    let mut machine = (makers.1)(inputs.model.layers);
    beside::reserve_on(&mut machine, held);
    // The cards' names `/props` and the plan's tiers carry are read while the plan is made.
    let card_names = CardNames::start(&machine);
    let shape = Shape::of(
        &inputs,
        &machine,
        &plan_levers,
        matches!(weights, Weights::File(..)),
    );
    // Only a mixed load spreads a looped trunk's experts by their visits, and not with the machine
    // set off: the whole-card and the host-only plans are made without a weight.
    if shape == Shape::Mixed && levers.residency() != Some("off") {
        plan_levers.layer_weights = inputs.loop_weights();
    }
    // The draft before the plan: its word decides the load the plan must hold (a draft asks for
    // the whole-card one), and a DSpark draft's bytes are set aside on the card at every context
    // the choice probes.
    let multi_slot = a.parallel.is_some_and(|n| n > 1) || a.auto.is_some();
    let head = match &weights {
        Weights::File(split, _) => split.find(&output()).map(|(_, t)| t.ty),
        Weights::Folder(_) => None,
    };
    let mut rule = draft_of(
        &levers,
        (&path, &hp, head),
        (shape, (levers.ink2_dense_q8(), levers.ink2_passes())),
        vision.is_some(),
        multi_slot,
    )?;
    let dspark_active = rule
        .draft
        .as_ref()
        .is_some_and(|d| d.word == DraftWord::Dspark);
    let (slots, from) = match served::draft_slots(a.parallel, dspark_active, true)? {
        Some(decided) => decided,
        None => (slots, from),
    };
    let why_base = rule.why.len();
    let (mut window, mut inputs) = recall_window(
        levers.recall_wide(),
        (asked_window, inputs),
        &mut rule,
        (
            split,
            &machine,
            &plan_levers,
            matches!(weights, Weights::File(..)),
        ),
    )?;
    let layers = inputs.model.layers;
    // Whether the plan of `at` holds at a context, on the machine of that context
    // ([`machine_at`]): under a draft the whole-card plan, else the seat's shape's. The plan itself
    // is made once more at the chosen context, on the machine the seat keeps.
    let plan_at = |at: &Inputs,
                   draft: Option<&OpenDraft>,
                   (c, least): (u64, Option<u64>),
                   n_slots: NonZeroUsize|
     -> Result<(), PlaceError> {
        let machine = machine_at(
            makers,
            (layers, held),
            (shape, draft),
            (at, c, n_slots.get()),
        )?;
        let plan = plan_on(
            &machine,
            (at, &plan_levers),
            (shape, draft.is_some()),
            c,
            n_slots,
        )?;
        // A mixed load's default context leaves the card leg its share ([`mixed_least`]): under
        // it the plan is short on the card, and the default searches below.
        if let Some(least) = least {
            // A layer the plan keeps off the card by its weight (a looped trunk's MXFP8 layers)
            // has no share to hold.
            let short = plan.n_l.iter().any(|&n| n > 0 && n < least);
            if short || plan.n_l.iter().all(|&n| n == 0) {
                card_experts_floor(&plan, 0, least).map_err(PlaceError::Placement)?;
            }
        }
        Ok(())
    };
    // The least card experts a layer the unset context of a mixed load leaves ([`MIXED_KEEP`]):
    // `None` for a set `--ctx` and for the other shapes, whose plans are not read that way.
    let mixed_least = |at: &Inputs,
                       draft: Option<&OpenDraft>,
                       ctx_set: bool,
                       n_slots: NonZeroUsize|
     -> Result<Option<u64>, PlaceError> {
        if ctx_set || shape != Shape::Mixed {
            return Ok(None);
        }
        let machine = machine_at(
            makers,
            (layers, held),
            (shape, draft),
            (at, SEAT_STEPS.floor, n_slots.get()),
        )?;
        let plan = plan_on(
            &machine,
            (at, &plan_levers),
            (shape, draft.is_some()),
            SEAT_STEPS.floor,
            n_slots,
        )?;
        let fewest = plan
            .n_l
            .iter()
            .copied()
            .filter(|&n| n > 0)
            .min()
            .unwrap_or(0);
        Ok(Some(fewest / MIXED_KEEP))
    };
    // The context the slots serve under `draft`. A folder is served whole on the card only, so with
    // no context asked the seat takes the largest the card holds it at: a context that leaves an
    // expert off the card is a short card ([`whole_card_plan`]), or the plan's refusal where the
    // expert's type has no host kernel.
    let folder_ask =
        |at: &Inputs, draft: Option<&OpenDraft>, least: Option<u64>, n_slots: NonZeroUsize| {
            folder_fit(|c| match plan_at(at, draft, (c, least), n_slots) {
                Ok(_) => Ok(true),
                Err(PlaceError::Placement(PlacementError::NoHostKernel { .. })) => Ok(false),
                Err(e) => probe_of(Err::<(), _>(e)).map(|_| false),
            })
            .map_err(|e| {
                format!(
                    "--place {}: the inkling2 seat holds the whole model on the card (there is no \
                 placed load): {e}",
                    place.name()
                )
            })
        };
    let choose = |at: &Inputs,
                  draft: Option<&OpenDraft>,
                  ctx_given: Option<usize>,
                  n_slots: NonZeroUsize|
     -> Result<Chosen<()>, GateError> {
        let least = mixed_least(at, draft, ctx_given.is_some(), n_slots)?;
        let ctx_ask = match (ctx_given, matches!(weights, Weights::Folder(_))) {
            (None, true) => Some(folder_ask(at, draft, least, n_slots)?),
            (c, _) => c,
        };
        choose_ctx(split, (ctx_ask, n_slots.get()), (None, None), |c| {
            probe_of(plan_at(at, draft, (c, least), n_slots))
                .map(unit)
                .map_err(|e| shape.refusal(held, place, e))
        })
    };
    let (slots, ctx_ask) = match a.auto {
        None => (slots, a.ctx),
        Some(auto) if dspark_active => auto.one("BLOOMERY_DRAFT=dspark serves one sequence"),
        Some(auto) => {
            let auto: AutoSlots = auto;
            auto.count::<PlaceError, _>(
                rule.draft.is_some(),
                |set| {
                    let chosen = choose(&inputs, rule.draft.as_ref(), set, NonZeroUsize::MIN)?;
                    Ok((usize::try_from(chosen.slot_ctx)?, chosen.rule, ()))
                },
                |(), n, ctx| {
                    let n_slots =
                        NonZeroUsize::new(n).ok_or("--parallel 0: the server serves no slot")?;
                    let c = u64::try_from(ctx)?;
                    let least = mixed_least(&inputs, rule.draft.as_ref(), true, n_slots)?;
                    plan_at(&inputs, rule.draft.as_ref(), (c, least), n_slots)
                        .map(|()| true)
                        .map_err(Into::into)
                },
            )?
        }
    };
    let n_slots = NonZeroUsize::new(slots).ok_or("--parallel 0: the server serves no slot")?;
    let mut tried = choose(&inputs, rule.draft.as_ref(), ctx_ask, n_slots);
    // A window the seat took by default is not a reason to refuse: where the plan at the context
    // asked does not hold its conv rings, the recall draft is planned again on the captured
    // verify's rows, with inputs that count no window, before anything yields. A set window keeps
    // the refusal.
    if tried.is_err() && window.is_some() && levers.recall_wide() == RecallWide::Unset {
        inputs = Inputs::read(split)?;
        window = None;
        rule.why.truncate(why_base);
        rule.why.push_str(&format!(
            "; verify window {VERIFY_ROWS} rows (the plan at this context does not hold the \
             window's rings)"
        ));
        tried = choose(&inputs, rule.draft.as_ref(), ctx_ask, n_slots);
    }
    // The unset word's draft yields where its reserve leaves the card short: the DSpark draft to
    // the recall draft, which sets nothing aside, and either to the plain path.
    let asked = match tried {
        Err(e) if rule.unset => {
            let why = format!(
                "{}: the plan does not hold the draft beside the context: {e}",
                rule.why
            );
            let recall = rule
                .draft
                .as_ref()
                .filter(|d| d.word == DraftWord::Dspark)
                .map(|d| DraftRule::unset_recall(d.width, d.dense, why.clone()));
            match recall.and_then(|r| {
                choose(&inputs, r.draft.as_ref(), ctx_ask, n_slots)
                    .ok()
                    .map(|a| (a, r))
            }) {
                Some((asked, recalled)) => {
                    rule = recalled;
                    rule.why.push_str(&format!(
                        "; verify window {VERIFY_ROWS} rows (the load was planned beside the \
                         DSpark draft, with no wide window)"
                    ));
                    asked
                }
                None => {
                    let plain = choose(&inputs, None, ctx_ask, n_slots)?;
                    rule = DraftRule::plain(&levers, why)?;
                    plain
                }
            }
        }
        tried => tried.map_err(|e| match levers.recall_wide() {
            RecallWide::Rows(rows) => name_window(e, rows),
            RecallWide::Unset | RecallWide::Off => e,
        })?,
    };
    rule.eprint();
    let draft = rule.draft;
    let drafted = draft.is_some();
    eprintln!("{}{}", asked.line(), beside::note(&machine.cards[0]));
    let slot_ctx = usize::try_from(asked.slot_ctx)?;
    // The plan at the chosen context, on the machine the seat keeps for the load's records.
    let machine = machine_at(
        makers,
        (layers, held),
        (shape, draft.as_ref()),
        (&inputs, asked.slot_ctx, slots),
    )?;
    // The load's sequences pin what the plan's machine reserved for their checkpoints
    // ([`machine_at`]): the body's budget at the context it is opened with.
    check_reserve(
        &machine,
        slots,
        checkpoint_budget((&inputs.hp, inputs.verify_window), asked.slot_ctx)?,
    )?;
    let plan = plan_on(
        &machine,
        (&inputs, &plan_levers),
        (shape, drafted),
        asked.slot_ctx,
        n_slots,
    )?;
    // The residency word of a placed load, before the plan's record as the other seats print it:
    // the word and why, the plan-side detail when the plan moved or refused it, and under `mid`
    // the churn pool's `residency host` record after the plan, its host bytes in the need.
    let pick = placed_residency(&levers, place, &inputs, &plan, shape)?;
    if let Some(pick) = pick {
        record::require(record::groups::tiered::LEVER, "inkling2::run");
        record::residency_lever(pick).eprint();
        if let Some(detail) = pick.why.detail() {
            eprintln!("{detail}");
        }
    }
    // A machine the load cannot run leaves the spread by visits no use: the experts stay where the
    // plan puts them, so the layers share the card evenly, as under a set `off`.
    let mut spread = plan_levers.clone();
    let off = pick.is_none_or(|p| p.word == "off");
    let plan = if off && spread.layer_weights.take().is_some() {
        plan_on(
            &machine,
            (&inputs, &spread),
            (shape, drafted),
            asked.slot_ctx,
            n_slots,
        )?
    } else {
        plan
    };
    // A draft asks for the whole-card load ([`plan_on`]), which gives no expert back.
    let floored = ctx_floor(
        &levers,
        &spread,
        &inputs,
        shape,
        (pick.filter(|_| !drafted), &plan.n_l),
    )?;
    // `--kv-giveback reset` restores the experts a K/V floor's fits demoted: a load that plans none
    // at a floor demotes none, so the flag is refused by name before anything loads.
    if a.cache.giveback() == Giveback::Reset && floored.is_none() {
        return Err(format!(
            "--kv-giveback reset: the inkling2 seat gives card experts back only on a mixed load \
             whose residency machine runs and that plans its experts at a K/V floor; this load \
             is {}",
            match (shape, pick.filter(|_| !drafted)) {
                (Shape::Whole, _) if drafted =>
                    "whole on the card (a draft asks for it)".to_owned(),
                (Shape::Whole, _) => "whole on the card".to_owned(),
                (Shape::Hosted, _) => "host-only".to_owned(),
                (Shape::Mixed, p) => format!(
                    "mixed with BLOOMERY_RESIDENCY={}",
                    p.map_or("off", |p| p.word)
                ),
            }
        )
        .into());
    }
    let plan = match &floored {
        Some(at) => plan_on(
            &machine,
            (&inputs, at),
            (shape, drafted),
            asked.slot_ctx,
            n_slots,
        )?,
        None => plan,
    };
    record::plan(place.name(), &machine, &plan).eprint();
    vision_seat::print_seat(vision.as_ref());
    if shape == Shape::Mixed {
        let least = mixed_least(&inputs, draft.as_ref(), ctx_ask.is_some(), n_slots)?;
        eprintln!(
            "mixed n_l={:?} of {} experts a layer, host_expert_bytes={}, kv_floor={}{}",
            plan.n_l,
            inputs.hp.n_expert,
            plan.host.expert_bytes,
            plan.kv_floor
                .map_or_else(|| "off".to_owned(), |f| f.to_string()),
            if let Some(least @ 1..) = least {
                format!(
                    "; --ctx unset keeps the card at least {least} of them a layer (the floor \
                     context's fewest / {MIXED_KEEP})"
                )
            } else {
                String::new()
            }
        );
    }
    // The plan's tiers, which a planned pick and the `plan` event say, are read from the plan the
    // `/props` placement is made from: it holds the token table where the load puts it
    // ([`machine_at`]).
    let (placement, tiers) = placement_and_tiers(NAME, &plan, card_names);
    if let Some(tiers) = &tiers {
        start::note_tiers(tiers);
    }
    let (residency, pool) = match pick {
        Some(pick) => tiered::settle_pick(&plan, pick)?,
        None => (Residency::Off, 0),
    };
    need::print(&plan, pool, 0, true)?;
    parallel_line(slots, slot_ctx, from, Pass::of(slots, false));
    if a.plan_only {
        start::plan_exit();
    }
    start::plan_made()?;
    start::announce_plan(place.name());
    let props = EngineProps {
        model: Some(model_props(split, &inputs.model)),
        placement,
        ..EngineProps::default()
    };
    let card = &machine.cards[0];
    let host_experts = shape.placed();
    drop(plan);
    let (tok, model) = weights.hand_over()?;
    let open = OpenSeat {
        card: card.name.clone(),
        device: card.device,
        path: path.clone(),
        model,
        ctx: slot_ctx,
        slots: n_slots,
        draft,
        loopcd: levers
            .ink2_loopcd()
            .map(|omega| (omega, levers.ink2_loopcd_ref())),
        pass_act: levers.ink2_pass_act(),
        window,
        placed: host_experts.then(|| PlacedOpen {
            inputs,
            machine: machine.clone(),
            levers: floored.unwrap_or(spread),
            host: levers.host(),
            slots: n_slots,
            residency,
        }),
        xstream: levers.xstream(),
        pin_main: levers.pin_main(),
        giveback: match a.cache.giveback() {
            Giveback::Reset => KvGiveback::Reset,
            Giveback::Off => KvGiveback::Off,
        },
        #[cfg(feature = "vision")]
        vision,
    };
    let device = card.name.clone();
    let vocab = Arc::new(Vocab::new(tok)?.with_chat_template(&chat.template)?);
    let engine = SeatEngine::spawn(
        move || Inkling2::open(open),
        slot_ctx,
        vocab,
        device,
        props,
        0,
    )?;
    let side = side_seat::Side::start(side.zip(side_seat))?;
    let server = a.bind(engine, chat, &path, slots, &levers, side)?;
    Record::new(&record::LISTENING_INKLING2)
        .w("place", place.name())
        .u("ctx", slot_ctx)
        .u("slots", slots)
        .w("addr", server.local_addr()?)
        .eprint();
    Ok(server.run())
}

#[cfg(test)]
mod tests {
    use super::{
        Args, DraftWord, checkpoint_budget, images_refuse_draft, parse_args, reserve_checkpoints_of,
    };
    use bloomery_gpu_gates::residency38::{check_reserve, checkpoints_reserved};
    use model::arch::delta_mla::Situ;
    use model::arch::inkling2::hparams::{Dialect, Hparams, Loop};
    use model::placement::{Host, Machine, Node};

    /// A looped file of three stored layers (windowed, windowless, windowed) whose last two run
    /// twice: five visits (layers 0, 1, 2, 1, 2), three of them windowed (0, 2, 2); two key heads
    /// of 128 values under a window of 1,024.
    fn looped() -> Hparams {
        Hparams {
            dialect: Dialect::Unsloth,
            n_blocks: 5,
            n_layer: 3,
            n_embd: 256,
            n_head: vec![8; 3],
            n_head_kv: vec![2; 3],
            head_dim: 128,
            rms_eps: 1e-6,
            n_ctx_train: 8192,
            n_vocab: 512,
            n_vocab_unpadded: 500,
            n_expert: 8,
            n_used: vec![4; 3],
            expert_ff: vec![64; 3],
            weights_scale: 1.0,
            softcap: 30.0,
            situ: Situ {
                gate_beta: 1.0,
                value_beta: 1.0,
            },
            d_rel: 8,
            extent: 4096,
            qk_clip: 100.0,
            rel_clip: 100.0,
            log_floor: 8192,
            log_alpha: 0.1,
            conv: 4,
            swa: 1024,
            windowed: vec![true, false, true],
            block: 4,
            loop_: Some(Loop {
                core_start: 1,
                core_end: 3,
                passes: 2,
                gate_rank: 4,
            }),
            defaults: Vec::new(),
        }
    }

    /// A machine with a host and no card: the reserve's row is all these tests read.
    fn bare() -> Machine {
        Machine {
            cards: Vec::new(),
            tiers: Vec::new(),
            nodes: vec![Node {
                host: Host {
                    usable_bytes: 0,
                    reserves: Vec::new(),
                },
                unified: None,
            }],
        }
    }

    /// The plan's machine counts the host slots the load's sequence pins for its checkpoints: two
    /// points of the body's price (the conv rings of five visits, the K and V window rows of
    /// three, 1,023 keys of two key heads), at a context the rings exist in. Under the rings'
    /// rows nothing of the planes is copied, so a plan made at a short context reserves less,
    /// and the load's check at a longer one refuses it by name. Mutants: no reserve declared
    /// (the first assertion reads 0); the price without the window rows (the point is the conv
    /// rings alone); the reserve priced at a context other than the load's (the check passes
    /// where it must refuse).
    #[test]
    fn the_plan_counts_the_host_slots_a_sequence_pins_for_its_checkpoints() {
        let hp = looped();
        let conv_per_visit = chain::linear::Ring::with_pass(4, runtime::stores::PASS_ROWS)
            .values(2 * 2 * 128 + 2 * 256) as u64
            * 4;
        let window = 3 * 2 * 2 * 1023 * 128 * 2;
        let point = 5 * conv_per_visit + window;
        let mut machine = bare();
        reserve_checkpoints_of(&mut machine, (&hp, None), 4096, 1).expect("a reserve");
        assert_eq!(checkpoints_reserved(&machine), 2 * point);
        assert_eq!(
            checkpoint_budget((&hp, None), 4096).expect("a budget"),
            2 * point
        );
        check_reserve(&machine, 1, 2 * point).expect("the load pins what the plan counted");
        // At 1,536 positions no visit rings: a point is the conv rings alone.
        let mut short = bare();
        reserve_checkpoints_of(&mut short, (&hp, None), 1536, 1).expect("a reserve");
        assert_eq!(checkpoints_reserved(&short), 2 * 5 * conv_per_visit);
        let e = check_reserve(&short, 1, 2 * point).expect_err("a plan made for a smaller context");
        assert!(e.to_string().contains("the plan's machine reserves"), "{e}");
    }

    fn args(flags: &[&str]) -> Vec<String> {
        flags.iter().map(|f| (*f).to_owned()).collect()
    }

    fn parsed(flags: &[&str]) -> Result<Args, String> {
        parse_args(&args(flags)).map_err(|e| e.to_string())
    }

    /// An image with a draft is refused by name for each draft word the seat serves, and a load
    /// with no image takes every word. `off` and the unset word pass with an image: the plain
    /// path, and the recall draft for the requests without one. Mutants: leave one word out of
    /// the refused set, or refuse without `images`.
    #[test]
    fn an_image_with_a_draft_word_is_refused_by_name() {
        for word in [DraftWord::Lookup, DraftWord::Recall, DraftWord::Dspark] {
            let e = images_refuse_draft(Some(word), true).expect_err("a draft beside an image");
            assert!(
                e.to_string()
                    .starts_with(&format!("BLOOMERY_DRAFT={word} with --mmproj: ")),
                "{e}"
            );
            assert!(images_refuse_draft(Some(word), false).is_ok(), "{word}");
        }
        for word in [None, Some(DraftWord::Off)] {
            assert!(images_refuse_draft(word, true).is_ok(), "{word:?}");
            assert!(images_refuse_draft(word, false).is_ok(), "{word:?}");
        }
    }

    /// The image flags ride the common parser as flags with a value: `--mmproj FILE` and the
    /// token limits are taken beside the common set, and `--no-mmproj`, which has no projector to turn off
    /// here, is refused by name. Mutant: take `--no-mmproj` in `own`.
    #[test]
    fn the_image_flags_are_taken_beside_the_common_set_and_no_mmproj_is_refused() {
        let a = parsed(&[
            "--port",
            "8099",
            "--mmproj",
            "/m/mmproj.gguf",
            "--image-max-tokens",
            "1024",
            "--ctx",
            "4096",
        ])
        .expect("the image flags beside the common ones");
        assert_eq!((a.seat.port, a.seat.ctx), (8099, Some(4096)));
        assert_eq!(
            a.vision.mmproj().expect("one source").map(|p| p.to_owned()),
            Some("/m/mmproj.gguf".into())
        );
        assert!(a.vision.sets_limits());
        let e = parsed(&["--no-mmproj", "--port", "8099"])
            .err()
            .expect("refused");
        assert!(
            e.starts_with("--no-mmproj: the inkling2 seat picks no --hf repo's projector"),
            "{e}"
        );
        let plain = parsed(&["--port", "8099"]).expect("no image flag");
        assert!(plain.vision.mmproj().expect("no conflict").is_none());
    }
}
