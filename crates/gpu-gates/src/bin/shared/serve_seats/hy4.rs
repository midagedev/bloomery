//! `bloomery-serve --model hy4` — the llama-server-compatible HTTP API on the Hy4-flash engine: a
//! hy-v4-flash file, every layer's dense part and the stores on one card, each routed layer's
//! card share of its experts beside them and the rest on the host tier (the common hybrid
//! planner through `PlanInputs::plan_at`), opened by the body's placed constructor
//! (`bloomery_gpu_hy4::Body::open_placed`).
//!
//!     bloomery-serve --model hy4 [-m PATH | --hf <repo>[:<quant>]]
//!                    [--host 127.0.0.1] [--port 8080] [--ctx C] [--parallel N] [--alias NAME]
//!                    [--chat-template-file PATH] [--place W] [--plan]
//!                    [--queue-depth Q] [--cache-ram MiB] [--slot-save-path DIR]
//!                    [--no-keep-cache] [--api-key KEY] [--api-key-file FNAME]
//!                    [--mmproj FILE [--image-min-tokens N] [--image-max-tokens N]]
//!                    [--draft-model FOLDER] [--ple FILE]
//!
//! `--ple FILE` names the file a set keeps its n-gram table in (Hy4.1-flash's GSQ-RCO files); without
//! it the file the header names is looked for beside the model (`gguf::engram`).
//!
//! What this file holds is what Hy4-flash's architecture forces. A window layer's ring, a sparse
//! layer's index ring and the engram history hold the position they stand at alone, so the body
//! takes a checkpoint of them at each prompt call's start and end and where the server says a user's
//! message opens in it, and a request keeps the prefix it shares with its slot, or with a session in
//! the prompt cache, up to the newest checkpoint at or below it (`app::arch::hy4`). What a saved session holds
//! is listed by its owner (`bloomery_gpu_hy4::seq`): nothing of a draft, so a session saved with one
//! goes back without it and the other way round. The body runs the common residency
//! machine under the seat's word (unset, the serving word on a serving placement, which the plan
//! keeps, moves or turns `off`), and it hangs no expert tier card ([`TierRule::UNTIERED`], the
//! default). Each resident sequence owns
//! its stores and its engram history, so `--parallel N` serves N slots by a select and a step a
//! slot. The body has a placed prompt pass ([`Family::pass`]): the widest pass shape the plan
//! holds at the seat's context ([`hy4_pass::pick`]), planned with the shape's bytes as the prompt
//! reserve and loaded by `Body::open_placed_with`; each request's prompt then runs through
//! `Batch::prompt`, which takes the pass. A plan that holds no shape loads the stepped body (one id
//! a decode step), and `--prefill steps` asks it; the `listening` record names the walk.
//!
//! The prompt pass streams host experts under the common stream rule (`shared/xstream_rule.rs`,
//! `BLOOMERY_XSTREAM`): the plan keeps the stream's ring out of the expert budget where the rule
//! would start it ([`Family::ring`]), the pass's inputs keep it beside the pass's bytes
//! ([`hy4_pass::inputs_for`]) and the rule resolves the stream once the load is open
//! ([`Family::xstream`]); a load that runs its prompt stepped streams nothing.
//!
//! The sparse layers' cache rows are rooms, so the seat takes the common K/V default
//! ([`PlanInputs::plan_levers`]): an unset `BLOOMERY_KV_FLOOR` plans the experts' spread at 8,192
//! positions and an unset `BLOOMERY_KV_HOST` spills the rows' pages to the host once the card's
//! margin is reached. The pooled keys are no room and stay counted at the context.
//!
//! The chat surface is the model's own template: its tool-call markup is the key/value one with
//! the template's suffix in every tag (`serve::glmxml::KvSpelling::Hy4` or `Hy41`, which the
//! server picks from the template), and its description names the think span under the same suffix
//! (`hy4::spec::read`), so the server splits the span into `reasoning_content`.
//!
//! `--mmproj FILE` gives the seat image input (behind the `vision` feature): the `hy_v4_flash`
//! tower (`vision::arch::hy4v`), held against the text model's width and vocabulary and seated
//! where the placement leaves room by the common owner (`vision_seat::open_seat`). An image's
//! rows, a newline row after each grid row the tower's own, stand in place of the embeddings of
//! its pad positions between the start and end marks, at the sequence's ordinary positions; the
//! prompt runs through the placed pass ([`super::hybrid::media_prompt`], `Body::prefill_media`),
//! and a load without the pass refuses an image by name. A text file that writes rope sections (a
//! Hy4.1-flash file of llama.cpp's converter) places an image's rows by grid, which this seat does
//! not: `--mmproj` is refused with it, and a projector found beside it leaves the text served.
//!
//! `BLOOMERY_DRAFT=lookup` drafts one id a window from the prompt's and the answer's own ids and
//! verifies it beside the last id in one pass of two rows (`bloomery_gpu_hy4::batch::rows`), one
//! slot; the plan then keeps the verify's buffers out of the expert budget
//! (`PlanInputs::verify_reserve`).
//!
//! `--draft-model FOLDER` drafts with Hy4.1-flash's DFly2.1 checkpoint (`bloomery_gpu_hy4::dfly`):
//! up to seven ids a window from the caches, the lists and the hidden row the last pass left on the
//! card, a confidence each, the rows a window verifies chosen by the common width chooser from the
//! windows' measured walls (`BLOOMERY_MTP_WIDTH`). One slot; its weights, its tap and its embedding
//! rows are set aside before the experts are placed. `BLOOMERY_DRAFT=off` runs plain steps. Without
//! the flag and with `BLOOMERY_DRAFT` unset the seat looks for the checkpoint beside the model
//! ([`dfly_set::BESIDE`]): one that is the model's drafts the same, one that is not is named on a
//! `draft unset` record and the seat steps, as it does where there is none.
//!
//! The seat itself is the common owner's ([`super::hybrid`]); its records are the common hybrid
//! seat's (`record::BLOOMERY_SERVE_HYBRID`).

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::host::xstream::{XMode, XStreamBody};
use bloomery_gpu::{ElasticBody as _, GpuModel, KvGiveback};
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::hy4_pass::{self, Picked};
use bloomery_gpu_gates::vision_seat::{PleImage, TextFacts};
use bloomery_gpu_gates::{GateError, record, side_seat};
use bloomery_gpu_hy4::dfly::{self, Dfly};
use bloomery_gpu_hy4::{MAX_ROWS, arm_draft, draft_tap_bytes, seq};
use bloomery_levers::{DraftWord, Levers};
use gguf::Split;
use model::arch::Arch;
use model::arch::hy4::hparams::Hparams;
use model::arch::hy4::place::PlanInputs;
use model::placement::workstation::BlockDraftBytes;
use model::placement::{PlacementError, Plan};
use refset::arch::hy4::dfly as dfly_set;
use runtime::width::{Mode as WidthMode, Seed};
use serve::{Saved, ServeError, StateError};

use super::hybrid::{Family, NamedBy, Passed};
use super::hybrid_draft::{BlockDraft, BlockName, DraftFile, LookupDraft, SeatDraft};
use super::prompted;
use super::tiered::{self, BuildMachine, PassAttempt, PassPlan};
use super::xstream_rule::{Stage, plans_ring, xstream_rule};

#[path = "../hy4_draft.rs"]
mod hy4_draft;

/// Where the DFly2.1 draft's width costs start, in plain steps: a block and a verify of `k` drafted
/// ids cost `1.11 + 0.32 k`.
/// PIN(2026-12-24): [derived] from one untimed look at the community Q4_K_M file on an RTX 5090, most
/// experts on the host: a step of 21.8 ms, a block of 2.44 and a verify of 8 rows of 61 to 79.
const VERIFY_LINE: Seed = Seed {
    pass: 0.11,
    row: 0.32,
};

/// The binary's name, its records' owner and the `note` line's.
const NAME: &str = "bloomery-serve-hy4";
const USAGE: &str = "usage: bloomery-serve --model hy4 [-m PATH | --hf <repo>[:<quant>]] \
                     [--host H] [--port P] [--ctx C] [--parallel N] [--alias NAME] \
                     [--chat-template-file PATH] [--place W] [--plan] [--prefill pass|steps] \
                     [--queue-depth Q] [--cache-ram MiB] [--slot-save-path DIR] [--no-keep-cache] [--output-lang LANG] \
                     [--output-lang-bias BIAS] [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--draft-model FOLDER] [--ple FILE] [--cache-ttl SECONDS] [--kv-floor POSITIONS|off] [--kv-giveback off|reset] [--checkpoint-budget SIZE] [--api-key KEY] \
                     [--api-key-file FNAME]";

/// The levers this seat acts on: the plan's card budget and margin, the residency machine's word,
/// the host set's load settings, the engine thread's pin, the host legs' lane
/// rule, the start screen, the schema jump and the K/V's floor and host backing. There is no prompt
/// group: a prompt runs as passes of the plan's shape, or stepped. `BLOOMERY_XSTREAM` is the
/// expert stream's word (the common rule), `BLOOMERY_BULK_PROMPT` the long prompt's walks of whole
/// layers ([`bloomery_gpu_hy4::Body::arm_bulk`]). `BLOOMERY_DRAFT=lookup` drafts from the sequence's own
/// ids on one slot, unset from the DFly2.1 checkpoint found beside the model, `BLOOMERY_MTP_WIDTH`
/// the width chooser's mode of either.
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
    bloomery_levers::KV_FLOOR,
    bloomery_levers::KV_HOST,
    bloomery_levers::XSTREAM,
    bloomery_levers::BULK_PROMPT,
    bloomery_levers::DRAFT,
    bloomery_levers::MTP_WIDTH,
];

/// Architecture-specific facts; the common owner plans and serves the slots.
pub struct Hy4;

impl Family for Hy4 {
    type Body = bloomery_gpu_hy4::Body;
    type H = Hparams;

    const NAME: &'static str = self::NAME;
    const USAGE: &'static str = self::USAGE;
    const ACTS_ON: &'static [&'static str] = self::ACTS_ON;
    const ALIAS: &'static str = "hy4-flash";
    const FAMILY: &'static str = "hy4";
    const SERVES: &'static str = "hy-v4-flash";
    const PASS: bool = true;
    const TABLES_FILE: bool = true;
    /// The body keeps a point where a user's message opens ([`bloomery_gpu_hy4::Body::turns_of`]).
    const TURNS: bool = true;
    /// The stores and the points of `bloomery_gpu_hy4::seq`, in the common point state's byte form.
    const CACHE_FORMAT: Option<&'static str> = Some("hy4-seq-1");
    /// No draft here has a store a state would carry: the DFly2.1 draft reads the target's own and the tap
    /// the prompt call behind a put-back fills, and the lookup proposes nothing behind one until a prompt
    /// starts its slot over.
    const DRAFT_IN_STATE: bool = true;
    /// The lookup draft over the body's verify (`bloomery_gpu_hy4::batch::rows`); the file has no
    /// next-token layer.
    const DRAFT_WORDS: &'static [DraftWord] =
        &[DraftWord::Lookup, DraftWord::Dspark, DraftWord::Off];

    /// The widest pass shape the seat's plan holds at `ctx` ([`hy4_pass::pick`]) on the seat's
    /// machine (no expert tier card hangs, so one machine serves every shape), and its open
    /// ([`Body::open_placed_with`] on stage card 0 with the shape, under the seat's residency); or
    /// why no shape fits.
    ///
    /// [`Body::open_placed_with`]: bloomery_gpu_hy4::Body::open_placed_with
    fn pass(
        inputs: &PlanInputs,
        _place: Place,
        ctx: usize,
        build: &BuildMachine<'_>,
        attempt: &PassAttempt<'_, Hparams>,
    ) -> Result<Passed<Self>, GateError> {
        let machine = build(None)?;
        let Picked {
            shape,
            wider,
            given_up,
        } = match hy4_pass::pick(inputs, ctx, &machine, attempt)? {
            Ok(picked) => picked,
            Err(no) => return Ok(Err(no.to_string())),
        };
        if let Some(why) = given_up {
            eprintln!("{why}");
        }
        eprintln!("prompt pass shape: {}", hy4_pass::shape_name(shape));
        let plan = PassPlan {
            inputs: hy4_pass::inputs_for(inputs, ctx, shape)?,
            machine,
            rows: (shape.walk_rows(), shape.q_rows),
            wider: wider.map(|(w, short)| ((w.walk_rows(), w.q_rows), short)),
        };
        Ok(Ok((
            plan,
            Box::new(move |file, plan, inputs, host, residency| {
                bloomery_gpu_hy4::Body::open_placed_with(
                    app::split_of(file, NAME)?,
                    (plan, inputs),
                    0,
                    host,
                    (Some(shape), residency),
                )
            }),
        )))
    }

    /// The ring is kept out of the expert budget where the stream starts at `split` ([`plans_ring`]
    /// over [`unset_word`]'s word).
    fn ring(levers: &Levers, place: Place) -> bool {
        plans_ring(
            Some(unset_word(
                levers.xstream(),
                levers.residency() == Some("off"),
            )),
            Stage::of(place),
            levers.residency() == Some("off"),
        )
    }

    /// The inputs of a plan that keeps the stream's ring beside the pass's bytes
    /// ([`hy4_pass::with_ring`]).
    fn with_ring(inputs: PlanInputs) -> Result<PlanInputs, GateError> {
        hy4_pass::with_ring(inputs)
    }

    /// The stream by the common rule once the load is open. A load that runs its prompt stepped
    /// has no pass to stream: unset, it streams nothing and says so; a word `BLOOMERY_XSTREAM`
    /// sets goes to the rule, which the body refuses by name where it needs the pass. The long prompt's
    /// walks of whole layers are armed last, and the line has both words.
    fn xstream(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        set: Option<&str>,
        place: Place,
        residency: Residency,
    ) -> Result<Option<String>, GateError> {
        let (gpu, w, body) = m.body_parts(NAME)?;
        // Every load of the seat, stepped or by the pass, ends here.
        if let Some(line) = body.engram_line() {
            eprintln!("{line}");
        }
        let line = if set.is_none() && body.pass_rows().is_none() {
            body.set_xstream(gpu, XMode::Off)?;
            let word = body.xstream_word();
            format!("xstream={word} (unset: the load runs its prompt stepped)")
        } else {
            let line = xstream_rule(
                gpu,
                body,
                Some(unset_word(set, residency == Residency::Off)),
                Stage::of(place),
                residency,
            )?;
            if set.is_none() {
                line.replace("(set)", "(unset: admit, Hy4's pass streams by admission)")
            } else {
                line
            }
        };
        let levers = Levers::from_env().map_err(|e| e.to_string())?;
        let bulk = body.arm_bulk(gpu, w, levers.bulk_prompt())?;
        Ok(Some(format!("{line} {bulk}")))
    }

    /// Why long prompts stopped running as the widest walks of whole layers, said once.
    fn prompt_note(m: &mut GpuModel<bloomery_gpu_hy4::Body>) -> Result<Option<String>, GateError> {
        let went = m.body_parts(NAME)?.2.bulk_went();
        Ok(went.map(|why| format!("bulk prompt: {why}")))
    }

    /// The call's walks of whole layers (`stat bulk`); the host shares none of their layers.
    fn prompt_stat(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
    ) -> Result<Option<record::Record>, GateError> {
        let took = m.body_parts(NAME)?.2.take_bulk();
        Ok(took.map(|t| {
            let us = |d: std::time::Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
            let row = record::Record::new(&record::STAT_BULK)
                .u("ids", t.ids as u64)
                .u("experts", t.lane.experts)
                .u("bytes", t.lane.bytes)
                .u("fill_us", t.lane.fill_us)
                .u("asleep_us", t.lane.asleep_us)
                .u("open_us", us(t.open))
                .u("walk_us", us(t.walk))
                .u("back_us", us(t.back));
            [
                "split_layers",
                "idle",
                "hosted",
                "host_slots",
                "wait_us",
                "split_us",
                "serve_us",
            ]
            .into_iter()
            .fold(row, |row, share| row.u(share, 0))
        }))
    }

    /// The rows of the pass the placed load holds ([`bloomery_gpu_hy4::Body::pass_rows`]), which
    /// `Batch::prompt` runs a prompt by.
    fn pass_rows(m: &GpuModel<bloomery_gpu_hy4::Body>) -> Result<Option<usize>, GateError> {
        Ok(m.body(NAME)?.pass_rows())
    }

    fn lookup(
        s: &mut app::Session<bloomery_gpu_hy4::Body>,
        width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<bloomery_gpu_hy4::Body>>, GateError> {
        Ok(Box::new(LookupDraft::open(s, width)?))
    }

    /// Hy4.1-flash's DFly2.1 checkpoint ([`HeldDraft`]).
    const BLOCK_DRAFT: bool = true;
    const BLOCK_DRAFT_UNSET: bool = true;
    const BLOCK_DRAFT_FILES: &'static str = "Hy4.1-flash's is config.json and model-00132-of-00132.safetensors \
         of tencent/Hy4.1-flash, in a folder Hy4.1-flash-DFly2.1 beside the model file";

    /// The DFly2.1 folders beside the model file ([`dfly_set::BESIDE`]).
    fn block_drafts_beside(split: &Split) -> Vec<PathBuf> {
        split
            .shard_path(0)
            .map(|p| dfly_set::BESIDE.places(p))
            .unwrap_or_default()
    }

    fn block_draft(
        path: &Path,
        by: NamedBy,
        split: &Split,
        inputs: &PlanInputs,
    ) -> Result<Box<dyn DraftFile<bloomery_gpu_hy4::Body>>, GateError> {
        let hp = &inputs.hp;
        let arch = split
            .value("general.architecture")
            .and_then(gguf::Value::as_str)
            .ok_or("the target states no general.architecture")?;
        let sparse: Vec<bool> = (0..hp.n_layer).map(|l| hp.dsa(l)).collect();
        let shard = split.shard_path(0);
        let stated: Vec<&str> = split
            .value("general.name")
            .and_then(gguf::Value::as_str)
            .into_iter()
            .chain(shard.and_then(Path::file_name).and_then(OsStr::to_str))
            .chain(
                shard
                    .and_then(Path::parent)
                    .and_then(Path::file_name)
                    .and_then(OsStr::to_str),
            )
            .collect();
        let target = hy4_draft::Target {
            arch,
            hidden: hp.n_embd,
            vocab: inputs.spec.vocab as usize,
            top_k: hp.indexer.top_k,
            sparse: &sparse,
            names: &stated,
        };
        let unpaired = target.unpaired();
        let file = hy4_draft::open(path, &target)?;
        if let Some(why) = unpaired {
            match by {
                NamedBy::Flag => eprintln!("warning: --draft-model: {why}"),
                NamedBy::Search => return Err(format!("{why} (--draft-model takes it)").into()),
            }
        }
        let (card, host) = dfly::weight_bytes(&file.d, &dfly::dims(&file.d)?);
        let tap = draft_tap_bytes(hp, file.d.layers.len());
        Ok(Box::new(HeldDraft {
            room: BlockDraftBytes {
                card: card + tap + dfly::SCRATCH_ALLOWANCE,
                host,
            },
            file,
        }))
    }

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::Hy4)
    }

    /// The checkpoints each slot pins, into the plan's host term ([`app::arch::hy4::configure`]). No
    /// prompt group is priced: the pass's shape is the plan's own ([`Family::pass`]).
    fn configure(inputs: &mut PlanInputs, _group: usize) -> Result<(), GateError> {
        app::arch::hy4::configure(inputs);
        Ok(())
    }

    fn turns(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        starts: &[usize],
        n: usize,
    ) -> Result<(), GateError> {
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
    /// ([`seq::seq_bytes`]).
    fn cache_budget(
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs,
    ) -> Result<u64, GateError> {
        let beside = (pool, (inputs.checkpoints, inputs.prompt_host));
        tiered::cache_budget_beside(ram, plan, beside, slot_ctx, |n| {
            seq::seq_bytes(&inputs.hp, n)
        })
    }

    fn snapshot_size(m: &mut GpuModel<bloomery_gpu_hy4::Body>) -> Result<Option<u64>, GateError> {
        prompted::snapshot_size(m)
    }

    fn snapshot(m: &mut GpuModel<bloomery_gpu_hy4::Body>) -> Result<Arc<dyn Saved>, GateError> {
        prompted::snapshot(m)
    }

    fn resume(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        state: &dyn Saved,
    ) -> Result<(), GateError> {
        prompted::resume_prefix(m, state, state.n_tokens()).map(drop)
    }

    fn resume_prefix(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        state: &dyn Saved,
        n: usize,
    ) -> Result<usize, GateError> {
        prompted::resume_prefix(m, state, n)
    }

    fn read_saved(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        prompted::read_saved(m, state, n_tokens)
    }

    fn save_state(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        out: &mut dyn Write,
    ) -> Result<u64, StateError> {
        prompted::save_state(m, out)
    }

    fn restore_state(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        input: &mut dyn Read,
    ) -> Result<usize, StateError> {
        prompted::restore_state(m, input)
    }

    fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::read(split)
    }

    /// A context the file trains past, or none, is refused by name ([`PlanInputs::check_ctx`]).
    fn check_ctx(inputs: &PlanInputs, ctx: usize) -> Result<(), GateError> {
        Ok(inputs.check_ctx(u64::try_from(ctx)?)?)
    }

    fn register(args: &[String]) {
        record::at_main_with_flags(NAME, record::BLOOMERY_SERVE_HYBRID, |flag| {
            bloomery_gpu_gates::llama_launch::serve_option(args, flag)
        });
    }

    fn listening() -> record::Record {
        record::Record::new(&record::LISTENING_HYBRID)
    }

    fn load_record() -> record::Record {
        record::Record::new(&record::LOAD_HYBRID)
    }

    fn set_kv_giveback(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
        mode: KvGiveback,
    ) -> Result<(), GateError> {
        m.body_parts(NAME)?
            .2
            .set_kv_giveback(mode)
            .map_err(|e| format!("--kv-giveback reset: {e}").into())
    }

    fn gave_back_bytes(m: &GpuModel<bloomery_gpu_hy4::Body>) -> Option<u64> {
        Some(m.body(NAME).ok()?.kv_giveback_stats().fill_bytes)
    }

    fn note_giveback(
        m: &mut GpuModel<bloomery_gpu_hy4::Body>,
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

    #[cfg(feature = "vision")]
    const PROJECTORS: &'static [&'static str] = &[vision::arch::hy4v::PROJECTOR_TYPE];

    /// The text model's width and the rope sections its file writes, which the projector's rows do
    /// not follow: a file that holds them (llama.cpp's conversion) serves text and no image.
    fn text_facts(inputs: &PlanInputs) -> Result<TextFacts, GateError> {
        Ok(TextFacts {
            n_embd: inputs.hp.n_embd,
            imrope: inputs.hp.sections,
            ple: PleImage::Absent,
        })
    }

    /// The image rows at their pad positions through the placed pass
    /// ([`super::hybrid::media_prompt`]).
    #[cfg(feature = "vision")]
    fn prompt_media(
        s: &mut app::Session<bloomery_gpu_hy4::Body>,
        v: &mut bloomery_gpu_gates::vision_seat::Resident,
        ids: &[u32],
        feeds: &[serve::media::MediaFeed],
    ) -> Result<u32, GateError> {
        super::hybrid::media_prompt(s, v, ids, feeds)
    }

    /// The body's word on a load made without the placed pass, which has no place for the rows.
    #[cfg(feature = "vision")]
    fn media_refusal(s: &app::Session<bloomery_gpu_hy4::Body>) -> Option<String> {
        use bloomery_gpu::media::MediaBody;
        bloomery_gpu_hy4::Body::media_refusal(s.model(), 1)
    }
}

/// The DFly2.1 checkpoint `--draft-model` names, held to the target.
struct HeldDraft {
    file: hy4_draft::DflyFile,
    room: BlockDraftBytes,
}

impl DraftFile<bloomery_gpu_hy4::Body> for HeldDraft {
    fn room(&self) -> BlockDraftBytes {
        self.room
    }

    fn arm(&self, m: &mut GpuModel<bloomery_gpu_hy4::Body>) -> Result<(), GateError> {
        Ok(arm_draft(m, &self.file.d.layers)?)
    }

    fn open(
        self: Box<Self>,
        s: &mut app::Session<bloomery_gpu_hy4::Body>,
        width: WidthMode,
    ) -> Result<Box<dyn SeatDraft<bloomery_gpu_hy4::Body>>, GateError> {
        let HeldDraft { file, .. } = *self;
        let (gpu, _, body) = s.model_mut().body_parts(NAME)?;
        let draft = Dfly::beside((gpu, body), &file.d, &file)?;
        let name = BlockName {
            kind: "dfly",
            file: file.file,
        };
        const { assert!(MAX_ROWS == dfly::WIDTH + 1) };
        Ok(Box::new(BlockDraft::<_, MAX_ROWS>::open(
            s,
            draft,
            (width, VERIFY_LINE),
            name,
        )?))
    }
}

/// Loads the model, and the embedding model `side` names beside it, and serves until the listener
/// or the engine fails; `Ok` carries why the server ended.
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    super::hybrid::run::<Hy4>(args, side)
}

/// The seat's levers (unless `read_levers` is false) and flags, checked before the model is fetched
/// ([`super::hybrid::check`]).
pub fn check(
    args: &[String],
    read_levers: bool,
) -> Result<
    bloomery_gpu_gates::bind::CheckedSeat<impl bloomery_gpu_gates::bind::HoldsCache>,
    GateError,
> {
    super::hybrid::check::<Hy4>(args, read_levers)
}

/// The stream word a Hy4 load runs: `BLOOMERY_XSTREAM` as set; unset, `admit` with a residency
/// and `off` without one (the stream needs the residency machine). Hy4 decodes faster at `admit`
/// than at `split` and runs its short prompts as fast (docs/cards/hy4-pp4096-diag.card), so its
/// seat keeps this one deviation from the common rule's unset `split`.
fn unset_word(set: Option<&str>, residency_off: bool) -> &str {
    set.unwrap_or(if residency_off { "off" } else { "admit" })
}
