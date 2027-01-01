//! Mistral 5's placed body behind the common hybrid HTTP seat: the dense part of every block and
//! the stores on the stage card, each routed block's card experts beside them, the host tier
//! behind them, serving one sequence.
//!
//! What this file holds is what Mistral 5's architecture forces. The model ships as a checkpoint
//! folder (bf16 dense weights, MXFP4 experts read in place, a `tekken.json` tokenizer), so the seat
//! opens a folder once on the main thread ([`Family::read_model`], `serve_seats::folder::open`) and
//! the common owner loads it from its located header and part source; the folder's header carries
//! the row's chat template (`models::mistral5::CHAT_TEMPLATE`), which a GGUF without one is served
//! too ([`Family::TEMPLATE`]). The plan takes the family's shipped router rank where the levers
//! name none and it fits the model ([`Family::plan_levers`]), as `generate_mistral5` does. With
//! `BLOOMERY_RESIDENCY` unset the seat runs the common machine as `generate_mistral5 --placed`
//! does (`shared/mistral5_levers.rs`; the body's own unset rule is
//! `gpu_mistral5::body::placed::{residency_at, xstream_word}`): the family's serving word
//! (`placed::RESIDENCY_SERVING`, the quick rule) by the common pair rule (`tiered::residency_pick`,
//! which ends in the same `residency::at_plan` the CLI's pick does: no host expert to move, no room
//! on the card, no churn pool the host holds turn it `off`), on the folder in place and on a
//! `.gguf`, the `residency lever` record saying `place` where the plan keeps the word. `BLOOMERY_RESIDENCY=off` keeps every expert where the
//! plan put it for the load's life, and a word set is the word set. `BLOOMERY_XSTREAM` reads by the common rule
//! (`shared/xstream_rule.rs`, [`Family::xstream`]): each prompt unit's pick moves the host
//! experts its rows route most into the card's stacks (`admit`), `split` is refused by name (the
//! ring pass has no form for the family's clamped relu² experts) and the unset rule falls back to
//! `admit` beside a machine and ends at `off` beside none. The seat has no `--prefill` and loads
//! passes of `PASS_ROWS` rows (`Body::open_placed`), so the CLI's `off` at passes of one row and
//! beside its bit-for-bit checks has no seat counterpart. A prompt runs as the pass's units
//! (`app::arch::mistral5`), and each call takes a checkpoint of every GDP block's conv ring and
//! recurrent state at its start and its end, so a request that extends the last prompt goes back
//! to its end and feeds the rest (`bloomery_gpu_mistral5::body::seat`).
//!
//! Images: the folder holds the Pixtral tower (`params.json`'s `vision_encoder`, 3.34 GB of
//! consolidated bf16 weights), so `--mmproj <folder>` (or the folder of `-m` itself, which the seat
//! drops by name while the tower costs the plan card experts, `vision_seat::kept`) seats it as a
//! stage-card reserve the plan counts, loaded after the model's captures (`vision_seat::Resident`).
//! A phased load cannot do it: the placed model holds all but ~2 GB of the card, so the tower and
//! the model never share the card unless the plan leaves the tower's bytes. The image rule is
//! mistral-common's (`vision::arch::pixtral::mistral_common`): the server writes one `[IMG]` per
//! image part (the template's block) and expands it to every position of the image's ids, the
//! tower's rows and the `[IMG_END]` whose row the text embedding gives
//! (`vision_seat::Resident::encode_closed`).
//!
//! The file's next-token block drafts where it is found with the model (unset and
//! `BLOOMERY_DRAFT=mtp`; `off` runs plain steps, and so do several slots): windows of
//! `model::arch::mistral5::place::DEFAULT_DRAFT_DEPTH` drafts verified by the trunk and taken back
//! to the rows they earned ([`Drafts`], `bloomery_gpu_mistral5::body::walk::MtpWalk`), so a
//! greedy answer is the plain one id for id while no expert moves (`BLOOMERY_RESIDENCY=off`, one count of
//! card experts), and a request that samples takes each id as its own draw from its verified row. A window keeps no row past an end id, a bounded
//! answer's last ids are stepped, and the rows of a window past an answer a stop string ended are
//! taken back when the next request cuts there (`Body::kept`). A saved state carries the draft's
//! rows, and a request with an image runs plain steps.
//!
//! The reply's think span is `[THINK]`/`[/THINK]` ([`Family::think_tags`]); the server parses
//! the model's `[TOOL_CALLS]name[ARGS]{...}` calls by the template's tool format and gives the row's
//! template its preparation (`serve::mistral5`). A `--chat-template-file` that is not the row's
//! template loses both silently, so the seat names it on stderr before it loads ([`run`]).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use app::{Prompt, Session};
use bloomery_gpu::checkpoint::bytes::{Put, Take};
use bloomery_gpu::checkpoint::saved::SaveLane;
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::{GpuModel, best};
use bloomery_gpu_gates::bind::{Cached, Landing, PutBack, begin_with, byte_failure, put_back};
use bloomery_gpu_gates::generate::Place;
use bloomery_gpu_gates::{GateError, model_file, record, side_seat};
use bloomery_gpu_mistral5::body::Body;
use bloomery_gpu_mistral5::body::seq::{
    SAVED_POINTS, Seq5, seq_bytes, seq_lane, seq_put, seq_restore, seq_resume, seq_resume_prefix,
    seq_save, seq_save_async, seq_save_bytes, seq_take,
};
use bloomery_gpu_mistral5::body::walk::{self, MtpWalk};
use bloomery_levers::DraftWord;
use gguf::arch::nemochonk;
use gguf::{GgmlType, Split};
use model::arch::Arch;
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::place::{
    DEFAULT_DRAFT_DEPTH, PlanInputs, draft_depth, plan_inputs, plan_inputs_drafted, ship,
};
use model::arch::models::ReasoningFormat;
use model::arch::models::mistral5::{CHAT_TEMPLATE, is_llama_cpp_template, owns_template};
use model::placement::{PlacementError, Plan, PlanLevers};
use runtime::BestPick as _;
use runtime::Target as _;
use runtime::prompt::CallEnd;
use runtime::width::Mode as WidthMode;
use serve::Drafted;
use serve::reasoning::ThinkTags;
use serve::{Pending, Saved, ServeError, StateError};

use super::drafted::{SampleRow, reads_best};
use super::hybrid::{Family, UnsetDraft, drafting};
use super::hybrid_draft::SeatDraft;
use super::tiered::{self, Read};
use super::xstream_rule::{Stage, xstream_rule};

const NAME: &str = "bloomery-serve-mistral5";
const FAMILY: &str = "mistral5";
const USAGE: &str = "usage: bloomery-serve --model mistral5 [-m PATH | --hf <repo>] [--host H] \
                     [--port P] [--ctx C] [--parallel N|auto] [--slot-ctx S] [--alias NAME] \
                     [--chat-template-file PATH] [--place W] [--plan] [--queue-depth Q] [--cache-ram MiB] \
                     [--slot-save-path DIR] [--no-keep-cache] [--output-lang LANG] [--output-lang-bias BIAS] \
                     [--output-lang-scope SCOPE] [--output-lang-gloss on|off] [--cache-ttl SECONDS] [--checkpoint-budget SIZE] [--api-key KEY] [--api-key-file FNAME] \
                     [--mmproj FOLDER]";

/// The placement, host load, residency, caller and start settings the seat acts on, and `BLOOMERY_DRAFT`
/// (`mtp`, `off`; unset drafts where the block is found). There is no prompt group (a prompt runs
/// as the pass's units, a long one as bulk passes) and no K/V lever (the stores declare no rooms); the expert stream is acted
/// on as `off` and `admit`; no draft width (the depth is `DEFAULT_DRAFT_DEPTH`).
pub const ACTS_ON: &[&str] = &[
    bloomery_levers::DRAFT,
    bloomery_levers::CARD_BUDGET,
    bloomery_levers::CARD_MARGIN,
    bloomery_levers::CARD_EXPERTS_CAP,
    bloomery_levers::EXPERT_RANK,
    bloomery_levers::RESIDENCY,
    bloomery_levers::XSTREAM,
    bloomery_levers::BULK_PROMPT,
    bloomery_levers::MXFP6,
    bloomery_levers::HOST_POPULATE,
    bloomery_levers::HOST_LOCK,
    bloomery_levers::CARD_DONTNEED,
    bloomery_levers::R8,
    bloomery_levers::PIN_MAIN,
    bloomery_levers::HOST_LANES,
    bloomery_levers::SCREEN,
    bloomery_levers::SCHEMAJUMP,
];

/// Architecture-specific facts; the common owner plans and serves the slot.
pub struct Mistral5;

/// The next-token block the model [`Family::read_model`] read carries, read once there: where its
/// source was found and what arming it needs. `None` inside: the model carries none.
static FOUND: OnceLock<Option<Found>> = OnceLock::new();

/// What arming the next-token block of the model read needs ([`FOUND`]).
struct Found {
    /// The model's path, which the block's source is found from (`walk::draft_source`).
    path: PathBuf,
    /// What the trunk's load asked of the folder's map, which the block is asked too.
    ask: model_hf::folder::Ask,
    /// The trunk's header facts the block is read by.
    hp: Hparams,
    /// The card bytes the drafted plan reserves beside its terms
    /// (`model::arch::mistral5::place::add_draft`), which the armed block stays within.
    reserve: u64,
    /// The drafts a window (`place::draft_depth`).
    depth: usize,
}

/// The model at `path` read for its next-token block ([`FOUND`]): the drafts a window by
/// `place::draft_depth` (under `BLOOMERY_DRAFT=mtp` refused by name where no block is found, which
/// unset is a plain load), the block's source found (`walk::draft_source`, not looked for under `off` or a header of no next-token
/// block) and the drafted plan's reserve at passes of `PASS_ROWS` rows and verifies of
/// `depth + 1` rows; `None` where the seat runs plain steps.
fn found_of(path: &Path, header: &Split) -> Result<Option<Found>, GateError> {
    let levers = bloomery_levers::Levers::from_env().map_err(|e| e.to_string())?;
    let word = levers
        .draft_word(&[DraftWord::Mtp, DraftWord::Off])
        .map_err(|e| e.to_string())?;
    let ask = model_file::ask(levers.mxfp6());
    let found = word != Some(DraftWord::Off)
        && Hparams::read(header)?.n_nextn == 1
        && walk::draft_source(path, ask)?.is_some();
    let Some(depth) = draft_depth(word, None, found).map_err(|e| format!("BLOOMERY_DRAFT: {e}"))?
    else {
        return Ok(None);
    };
    let inputs = plan_inputs_drafted(header, bloomery_gpu_mistral5::body::PASS_ROWS, depth + 1)?;
    Ok(Some(Found {
        path: path.to_owned(),
        ask,
        hp: inputs.hp.clone(),
        reserve: inputs.prompt_reserve,
        depth,
    }))
}

/// The GGUF model `read` as this seat serves it. A file that carries the chat template llama.cpp's converter
/// writes is served the row's ([`CHAT_TEMPLATE`]), as a folder is; any other template is the file's own word. A
/// `nemochonk` file's lines say so once, with the checkpoint's facts the file does not hold.
fn of_file(path: &Path, mut read: Read) -> Read {
    let theirs = read
        .split
        .value("tokenizer.chat_template")
        .and_then(gguf::Value::as_str)
        .is_some_and(is_llama_cpp_template);
    if FOUND.get().is_none() {
        let word = read.split.file_architecture();
        if word == Some(nemochonk::ARCH) {
            eprintln!(
                "{FAMILY}: {} is a {} file: {}",
                path.display(),
                nemochonk::ARCH,
                nemochonk::stated_line(&read.split)
            );
        }
        if theirs {
            eprintln!(
                "{FAMILY}: the file's chat template is llama.cpp's own; prompts are rendered by the \
                 model's (mistral-common's), as for a checkpoint folder"
            );
        }
    }
    if theirs {
        let own = gguf::Value::String(CHAT_TEMPLATE.to_owned());
        read.split = read.split.with_overlay("tokenizer.chat_template", own);
    }
    read
}

/// The types of the tensors `header` holds.
fn types_of(header: &Split) -> impl Iterator<Item = GgmlType> {
    header.iter_tensors().map(|(_, t)| t.ty)
}

/// The word a load of tensors of `types` adds to its cache files' identity: a state of a stream in f32
/// (`residual_in_fp32`), or one that six-bit words wrote (`mxfp6`), continues under neither the other stream nor the other
/// words. Eight-bit words add none, as the releases that held no others wrote their files.
fn config_word(types: impl IntoIterator<Item = GgmlType>, fp32: bool) -> Option<&'static str> {
    match (model_file::six_held(types), fp32) {
        (false, false) => None,
        (false, true) => Some("residual_in_fp32"),
        (true, false) => Some("mxfp6"),
        (true, true) => Some("mxfp6 residual_in_fp32"),
    }
}

impl Family for Mistral5 {
    type Body = Body;
    type H = Hparams;

    const NAME: &'static str = self::NAME;
    const USAGE: &'static str = self::USAGE;
    const ACTS_ON: &'static [&'static str] = self::ACTS_ON;
    const ALIAS: &'static str = "mistral-5";
    const FAMILY: &'static str = self::FAMILY;
    const SERVES: &'static str = model::arch::mistral5::ARCH;

    const MTP: bool = true;

    const RESIDENCY_SERVING: &'static str = bloomery_gpu_mistral5::body::placed::RESIDENCY_SERVING;

    /// The state carries the next-token block's rows (`gpu-mistral5`'s `seq`).
    const DRAFT_IN_STATE: bool = true;

    /// The next-token block drafts where it was found with the model ([`FOUND`]).
    fn unset_draft() -> UnsetDraft {
        match FOUND.get() {
            Some(Some(_)) => UnsetDraft::Layer,
            _ => UnsetDraft::NoLayer,
        }
    }

    /// The row's chat template, for a model that carries none: a folder's header carries it.
    const TEMPLATE: Option<&'static str> = Some(CHAT_TEMPLATE);

    /// A checkpoint folder of a `mistral5` model ([`super::folder::open`]): its located header
    /// (the tokenizer's keys, the chat template and the sampling defaults among them), tokenizer
    /// and part source; a path that is not a directory is a GGUF split ([`of_file`]). The model's next-token
    /// block is looked for once here ([`FOUND`]), which the draft's default reads.
    fn read_model(path: &Path) -> Result<Read, GateError> {
        let read = if path.is_dir() {
            let f = super::folder::open(path, model::arch::mistral5::ARCH)?;
            Read {
                split: f.header,
                tokenizer: Some(f.tokenizer),
                source: Some(f.source),
            }
        } else {
            of_file(path, tiered::read_file(path)?)
        };
        if FOUND.get().is_none() {
            let found = found_of(path, &read.split)?;
            let levers = bloomery_levers::Levers::from_env().map_err(|e| e.to_string())?;
            let six = model_file::six_held(types_of(&read.split));
            eprintln!(
                "{}: {}",
                self::FAMILY,
                model_file::step_words_line(six, path.is_dir(), levers.mxfp6())
            );
            // A second read of the same run finds the cell set: the first read's answer stands.
            let _ = FOUND.set(found);
        }
        Ok(read)
    }

    /// The next-token block armed from its source on the loaded model (the open armed the
    /// verifies, `app::arch::mistral5`), behind [`Drafts`]. Refused by name: no block found with
    /// the model, a width mode other than the default (the depth is `place::draft_depth`'s).
    fn mtp(s: &mut Session<Body>, width: WidthMode) -> Result<Box<dyn SeatDraft<Body>>, GateError> {
        if width != WidthMode::Cost {
            return Err(format!(
                "BLOOMERY_MTP_WIDTH={}: the {} draft takes {DEFAULT_DRAFT_DEPTH} drafts a window",
                width.word(),
                FAMILY
            )
            .into());
        }
        // `place::draft_depth` refused `mtp` with no block found at the read; `None` here is a
        // read that was not this seat's.
        let Some(Some(found)) = FOUND.get() else {
            return Err(format!(
                "BLOOMERY_DRAFT=mtp: the {FAMILY} model read carries no next-token block the \
                 draft reads (bloomery_gpu_mistral5::body::walk::draft_source)"
            )
            .into());
        };
        let source = walk::draft_source(&found.path, found.ask)?.ok_or_else(|| {
            format!(
                "the next-token block of {} was found at the read and is gone now",
                found.path.display()
            )
        })?;
        if let Some(line) = walk::arm_source(s.model_mut(), &source, &found.hp, found.reserve)? {
            println!("{line}");
        }
        eprintln!(
            "draft: the next-token block of {} from {}, {} drafts a window (BLOOMERY_DRAFT=off \
             runs plain steps)",
            found.path.display(),
            source.describe(),
            found.depth
        );
        Ok(Box::new(Drafts {
            walk: MtpWalk::new(found.depth),
            plain: false,
            read: RowRead::default(),
            k: found.depth,
        }))
    }

    fn draft_record(m: &GpuModel<Body>, took: Duration) -> Result<record::Record, GateError> {
        let (layer, depth) = FOUND
            .get()
            .and_then(Option::as_ref)
            .map_or((0, 0), |f| (f.hp.n_trunk, f.depth));
        Ok(record::Record::new(&record::LOAD_DRAFT_HYBRID)
            .u("layer", layer as u64)
            .u("resident", walk::draft_bytes(m)? as u64)
            .u("width", depth as u64)
            .w("head", walk::draft_head(m)?)
            .f("load_s", took.as_secs_f64()))
    }

    /// The stream by the common rule once the load is open: `BLOOMERY_XSTREAM` as set, unset what
    /// the rule picks for the plan (`admit` at `--place a` beside a residency, which the unset
    /// `BLOOMERY_RESIDENCY` resolves to the serving word where the plan keeps it, and `off`
    /// where the plan turned the word `off`), the `xstream=` line naming why. The same words as
    /// `shared/mistral5_levers.rs`'s `xstream_word` at passes of more than one row. The body
    /// refuses `split` in the form refusal the rule answers with `admit`, and refuses `admit` or
    /// `split` with no residency machine by name.
    fn xstream(
        m: &mut GpuModel<Body>,
        set: Option<&str>,
        place: Place,
        residency: Residency,
    ) -> Result<Option<String>, GateError> {
        let (gpu, w, body) = m.body_parts(NAME)?;
        let line = xstream_rule(gpu, body, set, Stage::of(place), residency)?;
        let levers = bloomery_levers::Levers::from_env().map_err(|e| e.to_string())?;
        let bulk = body.arm_bulk(gpu, w, levers.bulk_prompt())?;
        Ok(Some(format!("{line} {bulk}")))
    }

    /// The rows of the prompt pass the load holds (`Body::cap`); `None` for a load that steps.
    fn pass_rows(m: &GpuModel<Body>) -> Result<Option<usize>, GateError> {
        let rows = m.body(NAME)?.cap();
        Ok((rows > 1).then_some(rows))
    }

    fn accepts(arch: Arch) -> bool {
        matches!(arch, Arch::Mistral5)
    }

    /// The model as the plan reads it at the session's pass rows (`app::arch::mistral5`): every
    /// part the program does not run is refused by name.
    fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        let inputs = plan_inputs(split, bloomery_gpu_mistral5::body::PASS_ROWS)?;
        if let Some(note) = inputs.hp.floor_note() {
            eprintln!("{}: {note}", Self::FAMILY);
        }
        Ok(inputs)
    }

    /// The Nano and the Flash answer under their own names.
    fn alias(inputs: &PlanInputs) -> &'static str {
        inputs.hp.release_name()
    }

    /// What the files' bytes do not show of the state a load writes ([`config_word`]).
    fn identity_word(inputs: &PlanInputs) -> Option<&'static str> {
        config_word(
            inputs.model.tensors.iter().map(|t| t.ty),
            inputs.hp.wide.fp32,
        )
    }

    /// A context of no position or past the one the file trains is refused by name.
    fn check_ctx(inputs: &PlanInputs, ctx: usize) -> Result<(), GateError> {
        if ctx == 0 || ctx > inputs.hp.n_ctx {
            return Err(format!(
                "a context of {ctx} positions: the {} file trains {}",
                Self::FAMILY,
                inputs.hp.n_ctx
            )
            .into());
        }
        Ok(())
    }

    /// The shipped router rank and card slots by block (`model::arch::mistral5::place::ship`) where
    /// the levers name none and the rank orders exactly this model's routed blocks; the plan record's
    /// `expert_rank` names the rank.
    fn plan_levers(inputs: &PlanInputs, levers: &mut PlanLevers) -> Result<(), GateError> {
        Ok(ship(&inputs.model, levers)?)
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

    /// The row's think span (`[THINK]`/`[/THINK]`): the description reads no reasoning format
    /// from the file, so the seat names the one the row's template writes.
    fn think_tags(_inputs: &PlanInputs) -> Result<Option<ThinkTags>, GateError> {
        Ok(Some(tiered::think_tags_of(ReasoningFormat::MISTRAL)))
    }

    #[cfg(feature = "vision")]
    const PROJECTORS: &'static [&'static str] = &[vision::arch::pixtral::PROJECTOR_TYPE];

    /// The image rows at the positions of their span, the tower's rows and the closing `[IMG_END]`
    /// row, through the placed pass (`vision_seat::Resident::encode_closed`).
    #[cfg(feature = "vision")]
    fn prompt_media(
        s: &mut app::Session<Body>,
        v: &mut bloomery_gpu_gates::vision_seat::Resident,
        ids: &[u32],
        feeds: &[serve::media::MediaFeed],
    ) -> Result<u32, GateError> {
        let encoded = v.encode_closed(
            s.model().gpu().context(),
            feeds
                .iter()
                .map(|f| bloomery_gpu_gates::vision_seat::Image::of(f.at, &f.prepared)),
        )?;
        // The body's own media call opens the residency pass (`Session::prompt_media` would open a
        // second one inside it), under the prompt call's checkpoints.
        encoded.prompt_by::<Body, _, _>(
            |rows| rows.media_spans(),
            |spans| {
                if let Some(why) =
                    <Body as bloomery_gpu::media::MediaBody>::media_refusal(s.model(), spans.len())
                {
                    return Err(why.into());
                }
                Ok(Body::prompt_media_kept(s.model_mut(), ids, spans)?)
            },
        )
    }
    /// The byte form of a cached state (`gpu-mistral5`'s `seq`), version 2 of the module's rows (a
    /// drafting load's carry the next-token block's): the cache files' identity carries it beside
    /// the family.
    const CACHE_FORMAT: Option<&'static str> = Some("mistral5-seq-2");

    /// [`tiered::cache_budget`] over the state's host bytes ([`seq_bytes`]: the DSA rows of the
    /// positions and the GDP stores at the state's position and at the [`SAVED_POINTS`] a save
    /// carries): a default under one saved state (one position) is off. A slot's context is the
    /// state's most.
    fn cache_budget(
        ram: Option<u64>,
        plan: &Plan<'_>,
        pool: u64,
        slot_ctx: usize,
        inputs: &PlanInputs,
    ) -> Result<u64, GateError> {
        // The shape the card runs is the header's alone, so one position names a refusal for all.
        let of = (SAVED_POINTS, drafting::<Mistral5>());
        seq_bytes(&inputs.hp, 1, of)?;
        tiered::cache_budget(ram, plan, pool, slot_ctx, |n| {
            seq_bytes(&inputs.hp, n, of).unwrap_or(u64::MAX)
        })
    }

    fn snapshot_size(m: &mut GpuModel<Body>) -> Result<Option<u64>, GateError> {
        Ok(Some(seq_save_bytes(m)?))
    }

    /// The sequence state ([`seq_save`]) as the prompt cache holds it, taken on the request path.
    fn snapshot(m: &mut GpuModel<Body>) -> Result<Arc<dyn Saved>, GateError> {
        Ok(Arc::new(
            Cached::<Seq5, ()>::landed(seq_save(m)?, ()).with_put(put_seq),
        ))
    }

    fn save_lane(m: &mut GpuModel<Body>, limit: u64) -> Result<Option<SaveLane>, GateError> {
        Ok(Some(seq_lane(m, limit)?))
    }

    /// The same state copied on the lane ([`seq_save_async`]); a staging with no room is the server's
    /// `NoRoom`.
    fn snapshot_begin(m: &mut GpuModel<Body>, lane: &SaveLane) -> Result<Pending, GateError> {
        let copy = seq_save_async(m, lane)?
            .map(|(state, copy)| (state, Arc::new(copy) as Arc<dyn Landing>));
        begin_with(copy, || Ok(()), Some(put_seq))
    }

    /// The state put back ([`seq_resume`]) after the model's reset.
    fn resume(m: &mut GpuModel<Body>, state: &dyn Saved) -> Result<(), GateError> {
        put_back(&mut Selected(m), state, WHOSE, |g, body| {
            seq_resume(g.0, body).map(|()| body.positions())
        })
        .map(drop)
    }

    /// The first `n` positions the state can be cut to put back after the model's reset
    /// ([`seq_resume_prefix`]): the next call runs as it would have after the whole state's
    /// resume and a rollback to the returned position.
    fn resume_prefix(
        m: &mut GpuModel<Body>,
        state: &dyn Saved,
        n: usize,
    ) -> Result<usize, GateError> {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        put_back(&mut Selected(m), state, WHOSE, |g, body| {
            seq_resume_prefix(g.0, body, n)
        })
    }

    /// A cache file entry's bytes ([`put_seq`]'s form) read for this load as a cached state, the
    /// model and the card untouched ([`Cached::read_entry`]): refused by name for a state of
    /// another model, card or context too.
    fn read_saved(
        m: &mut GpuModel<Body>,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        Cached::<Seq5, ()>::read_entry(&state, n_tokens, |r| seq_take(m, r), put_seq)
    }

    /// The model's state written to `out` straight from the card and the checkpoints' host slots
    /// ([`seq_put`]), the model unchanged; the bytes written.
    fn save_state(m: &mut GpuModel<Body>, out: &mut dyn Write) -> Result<u64, StateError> {
        let mut w = Put::new(out);
        seq_put(m, &mut w).map_err(byte_failure)?;
        w.flush().map_err(byte_failure)?;
        Ok(w.bytes())
    }

    /// The state [`Family::save_state`] wrote, put into the model as it is read
    /// ([`seq_restore`]); the positions restored.
    fn restore_state(
        m: &mut GpuModel<Body>,
        input: &mut dyn std::io::Read,
    ) -> Result<usize, StateError> {
        let mut r = Take::new(input);
        let n = seq_restore(m, &mut r).map_err(byte_failure)?;
        Ok(n as usize)
    }
}

/// What a refusal names for a saved state another seat took.
const WHOSE: &str = "a mistral5 sequence state";

/// The model a state is put back on: the selected sequence is the model's live one, reset before
/// the put.
struct Selected<'m>(&'m mut GpuModel<Body>);

impl PutBack for Selected<'_> {
    type Body = Seq5;
    type Side = ();

    fn takes(&self, _side: &()) -> Result<(), GateError> {
        Ok(())
    }

    fn reset_selected(&mut self) -> Result<(), GateError> {
        Ok(self.0.reset()?)
    }

    fn unpark(&mut self, _side: &()) -> Result<(), GateError> {
        Ok(())
    }
}

/// A cached state in its byte form, which [`Family::read_saved`] reads back ([`Seq5::put`]).
fn put_seq(body: &Seq5, _side: &(), out: &mut dyn Write) -> Result<u64, StateError> {
    let mut w = Put::new(out);
    body.put(&mut w).map_err(byte_failure)?;
    w.flush().map_err(byte_failure)?;
    Ok(w.bytes())
}

/// The next-token draft of the seat's one sequence: windows of `k` drafts ([`MtpWalk`]). Every trunk call goes through it, so the
/// walk knows which rows the draft refreshes from; after a cut or a reset it has none until the
/// next trunk call, and a pass asked then is a plain step. The draft only proposes: a stale row of
/// its cache lowers what a window earns, never what it keeps.
struct Drafts {
    walk: MtpWalk,
    /// Drafts a window.
    k: usize,
    /// The sequence holds an image prompt, whose rows the draft's store does not: plain steps
    /// until the reset.
    plain: bool,
    read: RowRead,
}

/// A pass's row as a sampler reads it: not at all where the draw takes its argmax, its best logits
/// from the card where the draw takes them ([`reads_best`]), else the whole row. The buffers are
/// grown once and reused.
#[derive(Default)]
struct RowRead {
    /// Whether `stage` holds the best logits of the pass's rows, all read at the first row asked for.
    staged: bool,
    stage: Vec<u32>,
    words: Vec<u32>,
    pairs: Vec<(u32, f32)>,
    pass: Vec<f32>,
    row: Vec<f32>,
}

impl RowRead {
    /// `draw`'s id at row `r` of the pass of `m` rows the model just ran (`m` 1: a step's), whose
    /// argmax is `argmax`, and whether the pass ends with it (`runtime::BestPick::ends_pass`).
    fn take(
        &mut self,
        model: &mut GpuModel<Body>,
        at: (usize, usize),
        argmax: u32,
        draw: &mut SampleRow<'_>,
        best: Option<usize>,
    ) -> Result<(u32, bool), GateError> {
        let (m, r) = at;
        let mut row = PassRow {
            read: self,
            model,
            m,
            r,
        };
        let id = runtime::take_row(draw, reads_best(best), argmax, &mut row)?;
        Ok((id, draw.ends_pass()))
    }
}

/// Row `r` of the pass of `m` rows the model just ran (`m` 1: a step's), read into `read`'s buffers.
/// Each read is refused by name for a row that holds a NaN.
struct PassRow<'a> {
    read: &'a mut RowRead,
    model: &'a mut GpuModel<Body>,
    m: usize,
    r: usize,
}

impl runtime::RowReads for PassRow<'_> {
    type Error = GateError;

    fn whole(&mut self) -> Result<&[f32], GateError> {
        let row = &mut self.read.row;
        row.resize(self.model.n_vocab()?, 0.0);
        if self.m == 1 {
            self.model.logits_into(row)?;
        } else {
            // A row the best read answered left the whole rows unfetched: the first row, and any row
            // after one, fetches them again, which costs a copy and no wrong row.
            let pass = &mut self.read.pass;
            self.model.pass_row_into(self.m, self.r, pass, false, row)?;
        }
        if let Some(i) = row.iter().position(|v| v.is_nan()) {
            return Err(format!("row {}'s logit {i} is NaN", self.r).into());
        }
        Ok(row)
    }

    fn best(&mut self) -> Result<&[f32], GateError> {
        self.whole()
    }

    fn pairs(&mut self) -> Result<Option<&[(u32, f32)]>, GateError> {
        let read = &mut *self.read;
        read.words.resize(best::ROW_WORDS, 0);
        read.staged = if self.m == 1 {
            self.model.step_best_into(&mut read.words)?
        } else {
            let (stage, words) = (&mut read.stage, &mut read.words);
            self.model
                .pass_best_into(self.m, self.r, stage, read.staged, words)?
        };
        if !read.staged {
            return Ok(None);
        }
        if let Some(i) = best::row_nan(&read.words) {
            return Err(format!("row {}'s logit {i} is NaN", self.r).into());
        }
        read.pairs.clear();
        read.pairs.extend(best::row_pairs(&read.words));
        Ok(Some(&read.pairs))
    }
}

/// A request that samples drafts too: each row's id is its own draw from the verified row
/// ([`MtpWalk::window_by`]).
impl SeatDraft<Body> for Drafts {
    fn drafts(&self) -> bool {
        true
    }

    /// A bounded answer's last ids are stepped, so its sequence is the one its steps leave.
    fn steps_answer_tail(&self) -> bool {
        true
    }

    fn drafts_sampled(&self) -> bool {
        true
    }

    fn answer_ends(&mut self, ids: &[u32]) {
        self.walk.set_ends(ids);
    }

    fn width(&self) -> u64 {
        self.k as u64
    }

    /// The prompt as the plain seat runs it (`app::arch::mistral5`: the pass's units, the draft's
    /// rows of its positions filled beside them, and the call's checkpoints); the call's last row
    /// waits for its argmax. Every call ends on its argmax.
    fn prompt_call(
        &mut self,
        s: &mut Session<Body>,
        ids: &[u32],
        _end: CallEnd,
    ) -> Result<u32, GateError> {
        let first = <Body as Prompt>::prompt(s.model_mut(), ids)?;
        self.walk.prompted(s.model(), first);
        Ok(first)
    }

    fn takes_media(&self) -> bool {
        true
    }

    fn media_prompted(&mut self) {
        self.walk.forget();
        self.plain = true;
    }

    /// No row to refresh from: the next trunk call gives one.
    fn resumed(&mut self) {
        self.walk.forget();
        self.plain = false;
    }

    fn step(&mut self, s: &mut Session<Body>, last: u32) -> Result<u32, GateError> {
        let pos = s.model().pos();
        let next = s.model_mut().step(&[last])?;
        self.walk.stepped(pos, next);
        Ok(next)
    }

    fn step_row(
        &mut self,
        s: &mut Session<Body>,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError> {
        let next = self.step(s, last)?;
        s.model().logits_into(row)?;
        Ok(next)
    }

    /// One window ([`MtpWalk::window`]); a plain step where the walk has no row to refresh
    /// ([`MtpWalk::ready`]: a cut or a resume since the last trunk call) and on a sequence with an
    /// image prompt.
    fn pass(
        &mut self,
        s: &mut Session<Body>,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        if self.plain || !self.walk.ready(s.model()) {
            out.push(self.step(s, last)?);
            return Ok(Drafted::default());
        }
        let kept = self
            .walk
            .window(s.model_mut(), last, (self.k, usize::MAX))?;
        let accepted = kept.len() - 1;
        out.extend_from_slice(&kept);
        Ok(Drafted {
            proposed: self.walk.verified,
            accepted,
        })
    }

    fn pass_rows(&self, _s: &Session<Body>) -> usize {
        self.k + 1
    }

    /// [`SeatDraft::pass`] whose ids are `sampler`'s ([`RowRead::take`]); `history` comes back as it was
    /// given.
    fn pass_sampled(
        &mut self,
        s: &mut Session<Body>,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let from = history.len();
        let read = &mut self.read;
        read.staged = false;
        let mut row = SampleRow { sampler, history };
        let took = if self.plain || !self.walk.ready(s.model()) {
            let pos = s.model().pos();
            let argmax = s.model_mut().step(&[last])?;
            read.take(s.model_mut(), (1, 0), argmax, &mut row, best)
                .map(|(id, _)| {
                    self.walk.stepped(pos, id);
                    out.push(id);
                    Drafted::default()
                })
        } else {
            let pick = |m: &mut GpuModel<Body>, at: (usize, usize), argmax: u32| {
                read.take(m, at, argmax, &mut row, best)
            };
            self.walk
                .window_by(s.model_mut(), last, (self.k, usize::MAX), Some(pick))
                .map(|ids| {
                    out.extend_from_slice(&ids);
                    Drafted {
                        proposed: self.walk.verified,
                        accepted: ids.len() - 1,
                    }
                })
        };
        history.truncate(from);
        took
    }

    fn reset(&mut self, s: &mut Session<Body>) -> Result<(), GateError> {
        s.model_mut().reset()?;
        self.walk.forget();
        self.plain = false;
        Ok(())
    }

    fn cut(&mut self, s: &mut Session<Body>, pos: u32) -> Result<(), GateError> {
        s.cut(pos)?;
        self.walk.forget();
        Ok(())
    }

    /// The body's rule: the draft's cache is position-indexed and refilled by the calls after
    /// the cut, so it keeps whatever the body keeps.
    fn keep(
        &self,
        _s: &Session<Body>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        body(n)
    }

    fn close(&mut self) {}
}

/// The warning a `--chat-template-file` that is not the row's own template gets, `None` for the
/// row's own: the server keeps typed content parts and runs Mistral 5's request preparation only
/// for the row's template (`serve::mistral5`), so another one would lose both with no error.
fn template_warning(path: &str, source: &str) -> Option<String> {
    (!owns_template(source)).then(|| {
        format!(
            "warning: --chat-template-file {path} is not the mistral5 row's template \
             (models::mistral5::CHAT_TEMPLATE): the server flattens typed content parts, writes no \
             response_format into [MODEL_SETTINGS] and sends tool-call arguments as text, a \
             prompt the model was not trained on"
        )
    })
}

/// The `--chat-template-file` value in `args` (`--chat-template-file PATH` or `=PATH`).
fn template_file(args: &[String]) -> Option<&str> {
    const FLAG: &str = "--chat-template-file";
    args.iter().enumerate().find_map(|(i, a)| {
        if a == FLAG {
            args.get(i + 1).map(String::as_str)
        } else {
            a.strip_prefix(FLAG).and_then(|v| v.strip_prefix('='))
        }
    })
}

/// Opens the Mistral 5 session and serves its one sequence by select and step; a chat template
/// file that is not the row's own is named on stderr first ([`template_warning`]).
pub fn run(args: &[String], side: &side_seat::Flags) -> Result<ServeError, GateError> {
    if let Some(path) = template_file(args) {
        let source = std::fs::read_to_string(path)
            .map_err(|e| format!("--chat-template-file {path}: {e}"))?;
        if let Some(warning) = template_warning(path, &source) {
            eprintln!("{warning}");
        }
    }
    super::hybrid::run::<Mistral5>(args, side)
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
    super::hybrid::check::<Mistral5>(args, read_levers)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache file's identity names six-bit words, so a file of eight-bit ones is another model's to a six-bit server and
    /// the reverse, by the digest alone; an eight-bit load and the Flash (no six-bit tensor, an f32 stream) keep the word
    /// they had, so files written before six-bit words load still. Mutant: the types not read.
    #[test]
    fn a_cache_file_names_the_words_that_wrote_it() {
        use GgmlType::{BF16, F32, MXFP4_ROWS, MXFP6, MXFP8};
        let eight = [BF16, MXFP8, MXFP4_ROWS, F32];
        let six = [BF16, MXFP6, MXFP4_ROWS, F32];
        assert_eq!(config_word(eight, false), None);
        assert_eq!(config_word(eight, true), Some("residual_in_fp32"));
        let id = |types: [GgmlType; 4], fp32| {
            let files = serve::cachefile::Identity {
                family: FAMILY.to_owned(),
                arch: FAMILY.to_owned(),
                quant: "MXFP4".to_owned(),
                n_vocab: 262_144,
                digest: "sha256:0".to_owned(),
                shards: vec![1],
                ctx: 8192,
                ctx_grows: false,
                encoder: None,
                state_format: "mistral5-seq-2".to_owned(),
            };
            match config_word(types, fp32) {
                Some(word) => files.with_config(word),
                None => files,
            }
        };
        let loads = [
            id(eight, false),
            id(six, false),
            id(eight, true),
            id(six, true),
        ];
        for (i, file) in loads.iter().enumerate() {
            for (j, server) in loads.iter().enumerate() {
                let fields: Vec<_> = file
                    .differs(server, false)
                    .iter()
                    .map(|d| d.field)
                    .collect();
                assert_eq!(
                    fields,
                    if i == j { vec![] } else { vec!["digest"] },
                    "{i} {j}"
                );
            }
        }
    }

    /// The row's own template passes silent; another is named, with the path.
    #[test]
    fn a_template_file_not_the_rows_is_named() {
        assert_eq!(template_warning("own.jinja", CHAT_TEMPLATE), None);
        let w = template_warning("other.jinja", "{{ messages }}").expect("named");
        assert!(w.contains("--chat-template-file other.jinja"), "{w}");
    }

    /// Both spellings of the flag are read; none is `None`.
    #[test]
    fn the_template_file_flag_is_read_in_both_spellings() {
        let args = |s: &str| s.split(' ').map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(
            template_file(&args("-m x --chat-template-file t.jinja")),
            Some("t.jinja")
        );
        assert_eq!(
            template_file(&args("-m x --chat-template-file=t.jinja")),
            Some("t.jinja")
        );
        assert_eq!(template_file(&args("-m x")), None);
    }
}
