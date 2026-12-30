//! `bloomery-serve-metal` — the llama-server-compatible HTTP API on this
//! Mac's Metal device: a model opened as `generate_metal` opens it, served
//! by `serve::TargetEngine`.
//!
//!     bloomery-serve-metal [--model NAME[:VARIANT] | -m PATH | --hf REPO]
//!                          [--recommend | --dry-run] [--json]
//!                          [--host 127.0.0.1] [--port 8080] [--ctx C]
//!                          [--chat-template-file PATH] [--alias NAME]
//!                          [--queue-depth Q] [--parallel N] [--api-key KEY] [--api-key-file F]
//!                          [--draft lookup | --draft mtp --mtp SIDECAR]
//!                          [--mmproj FILE | --no-mmproj]
//!                          [--image-min-tokens N] [--image-max-tokens N]
//!
//! The start contract is the CUDA server's (`bloomery_metal::agent`, docs/agents.md):
//! `--model NAME` picks the first verified row of the catalog's Mac table that
//! fits this Mac's memory and fetches it; `--recommend` and `--dry-run` print the
//! pick and stop with nothing downloaded; `bound`, `pick`, `ready` and `error`
//! events (`serve::event`) go to stdout, `/health` answers 503 with its `phase`
//! until the model is open, and the exit status is the refusal's class
//! (`serve::exit::Code`).
//! `--place` and `-ngl` are refused with 64, as an `error` event too: the Mac has
//! one pool of memory. `--parallel N` (`-np`) serves N slots that take the one
//! session in turns, the slot the session leaves parked on the host as a saved
//! state (`serve::SwapEngine`): concurrency, not more tokens a second.
//!
//! The model of `-m` is a GGUF file's first shard or a checkpoint folder (an
//! MLX folder as downloaded, no `prepare`); `--hf REPO` fetches a repo into the
//! cache and opens it (`bloomery_metal::model_arg`). `--ctx-size` and `-c`
//! are `--ctx` under llama-server's spellings; unset, the cache holds the
//! smaller of 32768 rows and the file's `context_length`, cut to the largest
//! cache whose session, and the parked states of `--parallel`'s slots, fit the
//! device's free bytes (a line on stderr names the cut); an asked count that
//! does not fit is refused by name. The file
//! gives the vocabulary, `tokenizer.chat_template` the chat template
//! (`--chat-template-file` replaces it) and the alias (`--alias` replaces
//! it): the catalog name of a start by name, else `general.name`, else the
//! folder's name, else the repo's, else the architecture's.
//! Sampling is the sampler crate's chain; `temperature <= 0` is the
//! session's argmax, the ids `generate_metal --tokens` picks for the same
//! prompt ids.
//!
//! One session, one sequence on the device. A request keeps a prefix back to a
//! checkpoint of the delta layers' recurrent state: a prompt call takes one
//! at its start, every `CHECKPOINT_EVERY` positions, at each message start
//! the server marks inside it (`Target::prompt_marked`: a copy the pass
//! leaves at that row, the call uncut) and at its end. Any other prefix runs
//! from position 0. A prompt span of more than a step's window runs in passes
//! of up to `Session::pass_rows` ids, a shorter one a host-fed step an id. The
//! session opens the copies a marked pass leaves with its rows arena
//! (`MarkCopies::AtOpen`), so the first request pays nothing the later ones
//! do not. No embeddings side model: the 501 of `/v1/embeddings` says the
//! server has none and names no flag, since the server takes none (`STARTS`).
//!
//! `--cache-ram MIB` gives an Inkling 2 file a prompt cache: when a request needs the slot
//! for another sequence, the one it held is saved whole to host RAM
//! (`runtime::seqbytes::SeqBytes`, the session's K/V rows and conv rings as bytes), and a
//! request that shares a saved sequence restores it into the slot instead of prompting its
//! rows again
//! (`timings.cache_n` counts the restored positions); `GET /cache`, `POST /cache/clear`
//! and `--cache-ttl` act on it as on the CUDA seats, and `--slot-save-path DIR` adds
//! `POST /cache/save`, `/cache/load` and the slot actions, which keep and read the same
//! bytes in a file. A saved sequence is restored whole: the cache holds no point to cut
//! it back to. The other families' sessions keep no byte form of their sequence yet, so
//! `--cache-ram` and `--slot-save-path` on their files are refused by name (64) by the start's
//! fit check, before a model picked by name is fetched (`agent::fit::of_path`, the family's
//! `Takes::cache`; a file named by `--hf` is read after its download, as for `--draft`), and
//! again at the open; their servers answer the slot and cache file routes 501 saying they keep no
//! saved sequence state. A `--slot-save-path` that is no directory is refused (64) before
//! anything is fetched or loaded (`agent::flags::check_files`).
//!
//! `--mmproj FILE` takes images with a Qwen4 (`qwen4exp`) file and with an
//! Inkling 2 file (an `inkling2v` encoder; with no `--mmproj` and no
//! `--no-mmproj`, the one such file in the model's folder or beside it is
//! taken, else the Inkling 2 MLX folder's own `model.vision_tower.*` tensors,
//! and a line names which): the encoder
//! file's seat is held against the text model (`vision::seat`,
//! `vision::inkling2v::seat`), its tower opens
//! beside the session (its bytes taken from the device's room before the
//! session is fitted), and the engine's image calls run through
//! `session::media::TowerMedia`: an OpenAI `image_url` part or an Anthropic
//! `image` block becomes the image's span in the prompt, the tower encodes an
//! image it has not kept, and the session splices its rows in. A request that
//! shares an image with the slot's cached prefix keeps the prompt through the
//! image's block (the prefix rule keys an image by its file's sha256, and a
//! keep never ends inside a span), so it runs no encoder; another image at the
//! same place resumes at the image's start. `--image-min-tokens` and
//! `--image-max-tokens` bound an image's merged tokens (8 and 1024 unset, 4096
//! at most; an Inkling 2 tower found with no `--mmproj` opens at 1 and 1024),
//! the tower a start finds as well as `--mmproj`'s, and are refused by name
//! where the start opens no image tower; another family's file is refused by
//! name, and an image sent to a server with no image input (`--no-mmproj`, or
//! no file and no tower found) gets the server's own 400. An Inkling 2 image's rows take the
//! sequence's next positions (no rotation table), and a sequence that holds an
//! image has no byte form: the prompt cache skips it (a line names why) and a
//! slot or cache file save of it is refused by name; the slot's own prefix is
//! kept as for text.
//!
//! `--draft mtp [--mtp SIDECAR]` serves with the MTP draft of a Qwen3.5-family
//! file (`generate_metal`'s flags and sidecar, `mlx-community/Qwen3.8-27B-MTP-4bit`,
//! or an unambiguous sibling MTP sidecar discovered by header/config when `--mtp`
//! is omitted):
//! `serve::TargetEngine::drafted` over `runtime::mtp::MtpDraft` with the session
//! as its host behind the width chooser (`BLOOMERY_MTP_WIDTH`, `cost` unset), two
//! rows a pass. A greedy request is verified in passes and keeps the ids the
//! plain server picks, bit for bit. The draft joins a sequence from position 0 or
//! rejoins it at a checkpoint: a prompt call keeps the target's hidden row of the
//! position before each point it takes, so a request that cuts back to a
//! checkpoint keeps drafting (`runtime::mtp::PointRows`, written to the step arena
//! by the cut), and it goes on past the steps of a held tool call, each of which
//! walks one row of its store. In a request that takes no pass (one that samples), a
//! step that reads the logits row leaves the draft off until the next
//! reset, and a cut to a position whose checkpoint holds no row does too; a line
//! on stderr names why.
//!
//! `--draft lookup` serves with the n-gram lookup draft (`runtime::Lookup`, the
//! one `generate_metal --draft lookup` runs) behind the same chooser and rows: no
//! sidecar, no weights, no device bytes. Its context follows the target by
//! position, so a cut back and a request that samples leave it drafting. The ids
//! are the plain server's, bit for bit.
//!
//! A draft keeps the prompt cache and the cache files like any other start: every start path
//! takes `--cache-ram` (or the default's budget), and a state a drafting engine saves carries the
//! draft's side (`serve::target_seq`), so the draft proposes again after a restore.
//!
//! `/props`' `engine.draft` names the draft; each request's passes are one
//! `draft:` line when the next request opens.
//!
//! `/props`' `engine.model` names the model every seat serves (`bloomery_metal::agent::props`):
//! the architecture, the quant (a GGUF's dominant type, a folder's MLX bits and group), the bytes
//! and files on disk, the layer and expert counts and the training context; a fact the file does
//! not state is left out and named on one stderr line.
//!
//! `--draft mtp` without `--mtp`
//! discovers an unambiguous sibling MTP sidecar by header/config and refuses at
//! open when none exists; `--mtp` without `--draft mtp`, a `--draft` that is
//! neither, and `BLOOMERY_MTP_WIDTH` beside no draft are refused by name, and so
//! is a file the verify pass does not serve (at open, before the server listens).
//! DSpark has no Metal draft model: `--draft dspark` is refused like any other word.
//!
//! An Inkling 2 file (architecture `inkling2`, the MLX folder) opens the
//! family's own session: a prompt span runs in passes of up to its
//! `pass_rows` ids, a short one a step an id; no checkpoint (its conv rings
//! keep only the last inputs, so a request keeps the whole cache or starts
//! over) and no draft (`--draft` and `--mtp` are refused by name).
//!
//! `BLOOMERY_SCREEN` (on unset) lets `d` open the server's live view on a
//! terminal (`serve::live`); the start screen is the CUDA seats' alone.
//!
//! Every refusal is a named error whose exit status is its class: 64 a flag,
//! value or name it refuses, 65 a file it does not serve, 66 no model, 69 no
//! device, 74 the hub unreachable, 78 a `BLOOMERY_*` value, 80 a model that
//! does not fit, 82 a cache short of disk, 83 a taken port, 70 an engine
//! failure while serving, 1 any other refusal. The body is macOS only;
//! elsewhere it refuses and exits 78.

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    cli::run()
}

#[cfg(target_os = "macos")]
mod cli {
    use std::process::ExitCode;
    use std::sync::Arc;
    use std::time::Instant;

    use bloomery_metal::MetalDevice;
    use bloomery_metal::agent::cacheid;
    use bloomery_metal::agent::cacheram::start_ram;
    use bloomery_metal::agent::drive::{self, Env};
    use bloomery_metal::agent::fit::{self, CTX_DEFAULT, Parked};
    use bloomery_metal::agent::flags::{Args, Draft};
    use bloomery_metal::agent::local::Local;
    use bloomery_metal::agent::props;
    use bloomery_metal::agent::refuse::{self, Refusal, Terminal};
    use bloomery_metal::arch::qwen3moe::session::{
        CHECKPOINT_EVERY, MarkCopies, Session, StepMode,
    };
    use bloomery_metal::model_arg::{self, Model};
    use model_hf::ModelFile;
    use runtime::mtp::MtpDraft;
    use runtime::width::{Chosen, Mode as WidthMode, Wall};
    use runtime::{Choosing, Lookup, Speculative};
    use serve::exit::Code;
    use serve::listener::Listener;
    use serve::sampling::sampler_factory;
    use serve::vocab::{ChatSurface, Vocab};
    use serve::{
        DraftProps, DraftWindow, EngineProps, FATAL_LINGER, Park, Server, ServerConfig, SlotConfig,
        SwapEngine, TargetEngine,
    };

    /// What a family that keeps a byte form of its sequence starts the optional parts with: no
    /// embedding model (`parse` takes no flag for one), and the slot save directory
    /// `--slot-save-path` names, so the 501 of a slot or cache file route says that flag.
    const STARTS: serve::flag::Starts = serve::flag::Starts {
        side_model: &[],
        slot_save: Some("--slot-save-path"),
    };

    /// Why the other families' servers have no slot save directory: their start refuses
    /// `--slot-save-path` (and `--cache-ram`) by name, so the 501 of a slot or cache file route
    /// says this and names no flag to start one with.
    const NO_SAVED_STATE: &str = "this model family keeps no saved sequence state on the Mac \
        server yet, so there is nothing to put in a file";

    pub(super) fn run() -> ExitCode {
        serve::event::enable();
        let levers = match bloomery_levers::at_main(&[
            bloomery_levers::SCREEN,
            bloomery_levers::MTP_WIDTH,
            bloomery_levers::METAL_MX8,
        ]) {
            Ok(l) => l,
            Err(e) => {
                let refusal = Refusal::new(Code::Lever, e.to_string());
                return ExitCode::from(refuse::refuse(&mut Terminal, &refusal));
            }
        };
        serve::live::enable(levers.screen());
        let env = Env {
            width: levers.mtp_width(),
            mx8: levers.metal_mx8(),
        };
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let mut world = Local::new(open);
        ExitCode::from(drive::run(&mut world, &mut Terminal, &argv, &env))
    }

    /// The window of two rows an MTP draft serves through, behind the width chooser.
    type MtpWindow = Speculative<runtime::Choosing<MtpDraft<Session>>, 2>;

    /// The MTP draft layer of the sidecar at `path` opened beside `session`, as
    /// the window of two rows behind the width chooser the server drafts with, and the bytes of
    /// the draft layer's K/V planes (the most a draft's side takes in a parked state).
    /// The draft reads the step's residual, which a token running ahead of the
    /// step would hold, so the session steps host-fed from here on.
    fn open_draft(
        device: &MetalDevice,
        session: &mut Session,
        path: &std::path::Path,
        width: WidthMode,
    ) -> Result<(MtpWindow, u64), String> {
        session.verify_serves().map_err(|e| e.to_string())?;
        let opened = session.open_mtp(path).map_err(|e| e.to_string())?;
        let with = device.allocated_bytes().map_err(|e| e.to_string())?;
        eprintln!(
            "bloomery-serve-metal: mtp_open weight_bytes={} kv_bytes={} allocated_bytes={with}",
            opened.weight_bytes, opened.kv_bytes
        );
        session
            .set_argmax_mode(StepMode::HostFed)
            .map_err(|e| e.to_string())?;
        let draft = session
            .mtp_draft()
            .and_then(|d| d.choosing(width).map_err(Into::into))
            .map_err(|e| e.to_string())?;
        Ok((Speculative::new(draft), opened.kv_bytes))
    }

    /// Build the n-gram lookup draft window of two rows behind the width chooser
    /// (`Lookup::RULE`) for any [`runtime::Verify`] session.
    fn lookup_window<S: runtime::Verify>(
        width: WidthMode,
    ) -> Result<Speculative<Choosing<Lookup>, 2>, String>
    where
        S::Error: From<runtime::width::WidthError>,
    {
        let draft =
            <Lookup as Chosen<S>>::choosing_by(Lookup::new(), width, Lookup::RULE, Wall::new())
                .map_err(|e| e.to_string())?;
        Ok(Speculative::new(draft))
    }

    /// The n-gram lookup draft opened beside `session`, as the window of two
    /// rows behind the width chooser by the lookup's own rule
    /// ([`Lookup::RULE`]), as `generate_metal --draft lookup` runs it. The
    /// session steps host-fed from here on: the chooser reads those walls as
    /// the plain step's cost, and a verify drops a token a chained step ran
    /// ahead.
    fn open_lookup(
        session: &mut Session,
        width: WidthMode,
    ) -> Result<Speculative<Choosing<Lookup>, 2>, String> {
        session.verify_serves().map_err(|e| e.to_string())?;
        session
            .set_argmax_mode(StepMode::HostFed)
            .map_err(|e| e.to_string())?;
        lookup_window::<Session>(width)
    }

    /// The session served through `window`, which drafts as `draft` names.
    fn drafted<W: DraftWindow<Session> + Send + 'static>(
        session: Session,
        window: W,
        vocab: Arc<Vocab>,
        what: String,
        ram: u64,
        mut props: EngineProps,
        draft: DraftProps,
    ) -> Result<Box<dyn serve::Engine>, String> {
        let head_rows = session.vocab();
        props.draft = Some(draft);
        Ok(Box::new(
            TargetEngine::drafted(session, window, head_rows, vocab, what, props)?
                .with_cache_ram(ram)?,
        ))
    }

    /// The engine of a start of `--parallel N`: `engine`, which holds one sequence, as N slots that
    /// take it in turns (`serve::SwapEngine`, the common owner of turns: a slot the engine leaves
    /// parks as the engine's saved state, under the budget the start took out of the room before
    /// the prompt cache, `parked`). One slot is the engine as it is. A draft is the engine's own,
    /// so it keeps drafting under turns, and so does an image tower. A turn parks the state as the
    /// byte form of the sequence, so a family of `arch` whose session keeps none serves one slot:
    /// `--parallel N` of it is refused by name ([`fit::refuse_turns`], which the plan's check of
    /// the start makes before the fetch too).
    fn turns(
        engine: Box<dyn serve::Engine>,
        parked: &Parked,
        arch: &str,
    ) -> Result<Box<dyn serve::Engine>, Refusal> {
        fit::refuse_turns(arch, bloomery_metal::arch::takes(Some(arch)), parked.slots)
            .map_err(|why| Refusal::new(Code::Usage, why))?;
        if parked.slots <= 1 {
            return Ok(engine);
        }
        eprintln!("{}", parked.line());
        let swap = SwapEngine::new(
            engine,
            parked.slots,
            Park::States {
                budget: parked.budget,
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::new(swap))
    }

    /// The server over `engine` on the `listener` the start bound first. Its 501 answers for a slot
    /// or cache file route name the flag that starts them ([`STARTS`]) only where the file's
    /// `family` takes it ([`bloomery_metal::arch::Takes::cache`]); any other family's say they have
    /// nothing to keep ([`NO_SAVED_STATE`]), since its start refuses that flag.
    fn bind(
        engine: Box<dyn serve::Engine>,
        config: ServerConfig,
        slots: SlotConfig,
        listener: Listener,
        script_filter: Option<serve::script::ScriptFilter>,
        family: &str,
    ) -> Result<Server, String> {
        // The model file's `general.sampling.*` keys are the sampling defaults, read once here.
        let sampling =
            serve::SamplingDefaults::of_model_file(std::path::Path::new(&config.model_path))
                .map_err(|e| e.to_string())?;
        let server =
            Server::bind_listener(listener, engine, config, slots).map_err(|e| e.to_string())?;
        let server = server.with_sampling_defaults(sampling);
        let server = if bloomery_metal::arch::takes(Some(family)).cache {
            server.with_starts(STARTS)
        } else {
            server.with_no_slot_files(NO_SAVED_STATE)
        };
        Ok(match script_filter {
            Some(f) => server.with_script_filter(f),
            None => server,
        })
    }

    /// The server over the model `model` names, on `listener`. The classes the flags and the file
    /// can refuse in are named by the start's fit check before the download; they are named
    /// here too, for a file that reaches the open another way. A refusal of the session itself
    /// is the unnamed class.
    pub(super) fn open(a: Args, model: &Model, listener: Listener) -> Result<Server, Refusal> {
        let path = &model.path;
        let file = ModelFile::open(path).map_err(|e| e.to_string())?;
        let split = file.header();
        if split.architecture() == Some(qwen4::ARCH) {
            return qwen4::open(a, model, file, listener);
        }
        if ink2::is_arch(split.architecture()) {
            return ink2::open(a, model, file, listener);
        }
        if a.image.is_some() {
            return Err(Refusal::new(
                Code::Usage,
                format!(
                    "--mmproj: a {} file takes no image input on Metal; a {} or an {} file does",
                    split.architecture().unwrap_or("unnamed"),
                    qwen4::ARCH,
                    ink2::ARCH
                ),
            ));
        }
        if let Some(w) = a.mx8 {
            return Err(Refusal::new(
                Code::Lever,
                format!(
                    "{}={w}: it picks the layout of an MXFP8 coda; this file is another family's",
                    bloomery_levers::METAL_MX8
                ),
            ));
        }
        let arch = split.architecture().unwrap_or("unnamed");
        bloomery_metal::agent::flags::hold_cache(arch, &a.cache)?;
        a.refuse_slot_files(arch)?;
        let judged = fit::at_open_beside(split, path, a.ctx, CTX_DEFAULT, 0, a.slot_count())?;
        if let Some(note) = judged.note() {
            eprintln!("bloomery-serve-metal: {note}");
        }
        let ctx = judged.ctx();
        let arch = split
            .architecture()
            .ok_or_else(|| format!("{}: the header names no architecture", path.display()))?
            .to_owned();
        // The slots' parked states take their room first: slots the room cannot hold are refused
        // before the load (a draft's side is counted once the draft is open, below).
        judged.parked(0)?;
        // Every family whose session keeps a byte form of its sequence opens its prompt cache at
        // the budget its flag or the default's rule gives, of the room the parked states left; a
        // family that keeps none starts with it off and says so; a draft beside it changes
        // nothing (every engine below takes `ram`). The identity of a cache file is read off the
        // file's header and shards while it is in hand.
        let keeps = bloomery_metal::arch::takes(Some(&arch)).cache;
        let ChatSurface { template, name } = ChatSurface::read(
            path,
            split.value("tokenizer.chat_template"),
            split.value("general.name"),
            a.template_file.path(),
            &model_arg::default_alias(file.name(), model.repo.as_deref(), &arch),
        )?;
        let tok = file.tokenizer().map_err(|e| e.to_string())?;
        let vocab = Arc::new(Vocab::new(tok)?.with_chat_template(&template)?);
        let instance = Session::instance_of_model(&file, ctx).map_err(|e| e.to_string())?;
        if let Some(note) = bloomery_metal::instance::shape_note(instance) {
            eprintln!("{note}");
        }
        if let Some(note) = file.left_out() {
            eprintln!("metal: {note}");
        }
        let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let mut session = Session::open_judged(
            &device,
            device.library(),
            &file,
            CHECKPOINT_EVERY,
            MarkCopies::AtOpen,
            &judged,
        )
        .map_err(|e| e.to_string())?;
        if session.trust_tier() == model::arch::TrustTier::CapabilityMatched {
            eprintln!(
                "metal: trust=capability-matched (arch={arch} admitted by GGUF capabilities; no family gate verified its output)"
            );
        }
        let head_rows = session.vocab();
        let identity = match (&a.slot_save_path, keeps) {
            (Some(_), true) => Some(cacheid::identity_of_model(
                path,
                file.header(),
                &arch,
                ctx,
                head_rows,
                &session,
            )?),
            _ => None,
        };
        let discovered_mtp = if matches!(a.draft, Some(Draft::Mtp)) && a.mtp.is_none() {
            file.discover_mtp().inspect(|p| {
                eprintln!(
                    "bloomery-serve-metal: discovered MTP sidecar {}",
                    p.display()
                );
            })
        } else {
            None
        };
        // What `/props` says of the model is read off the file while it is in hand.
        let model_props = props::model_props(&file, path, session.trust_tier());
        // The session holds its own buffers: the file's mapping is not kept for the run.
        drop(file);
        let checkpoints = match session.checkpoint_every() {
            Some(every) => format!(
                "checkpoints every {every} ({} bytes a point, capacity {})",
                session.checkpoint_bytes(),
                session.checkpoint_capacity()
            ),
            None => "no checkpoints (no recurrent store)".to_owned(),
        };
        eprintln!(
            "bloomery-serve-metal: opened {} in {:.1} s, ctx {ctx}, {checkpoints}",
            path.display(),
            t0.elapsed().as_secs_f64(),
        );
        let what = format!("metal {arch} session");
        if a.draft.is_some() {
            // A drafting engine's states are larger than a plain one's by the draft's side; the
            // budget counts them whole.
            eprintln!(
                "bloomery-serve-metal: --draft: every state this server saves (a prompt cache entry, a \
                 slot file, a cache file) carries the draft's side after the target's bytes, and a \
                 restore puts it back"
            );
        }
        let engine_props = props::engine_props(model_props, identity);
        // The parked states and the prompt cache's budget, once the draft is open: its side rides
        // in every state a slot parks, so it is counted in each ([`fit::PARK_SLACK`]'s headroom is
        // the rest). The cache's rule reads what the parked states left.
        let room = |side: u64| -> Result<(Parked, bloomery_metal::agent::cacheram::Ram), Refusal> {
            let parked = judged.parked(side)?;
            let ram = start_ram(a.cache.ram, keeps, parked.left);
            eprintln!("{}", ram.line(&arch));
            Ok((parked, ram))
        };
        let (engine, parked): (Box<dyn serve::Engine>, Parked) = match a.draft {
            None => {
                let (parked, ram) = room(0)?;
                let engine = TargetEngine::new(session, head_rows, vocab, what, engine_props)?
                    .with_cache_ram(ram.bytes())?;
                (Box::new(engine), parked)
            }
            Some(Draft::Mtp) => {
                let path = a
                    .mtp
                    .as_deref()
                    .or(discovered_mtp.as_deref())
                    .ok_or_else(|| {
                        Refusal::new(
                            Code::Usage,
                            "--draft mtp: no --mtp SIDECAR given and no unambiguous sibling MTP sidecar found",
                        )
                    })?;
                if !path.exists() {
                    return Err(Refusal::new(
                        Code::NoModel,
                        format!("--mtp {}: no such file or folder", path.display()),
                    ));
                }
                let (window, draft_kv) = open_draft(&device, &mut session, path, a.width)?;
                // The draft's side is at most its layer's K/V planes at these rows, which
                // `mtp_open` counted [derived].
                let (parked, ram) = room(draft_kv)?;
                let engine = drafted(
                    session,
                    window,
                    vocab,
                    what,
                    ram.bytes(),
                    engine_props,
                    DraftProps {
                        model: "mtp".to_owned(),
                        n_max: Some(1),
                        kind: Some("mtp".to_owned()),
                        path: Some(path.display().to_string()),
                        device: None,
                    },
                )?;
                (engine, parked)
            }
            Some(Draft::Lookup) => {
                let window = open_lookup(&mut session, a.width)?;
                // The lookup's side is the context's ids through the position: four bytes an id
                // and the kind and count words ([`serve::target_engine`]'s lookup side).
                let (parked, ram) = room(4 * ctx as u64 + 5)?;
                let engine = drafted(
                    session,
                    window,
                    vocab,
                    what,
                    ram.bytes(),
                    engine_props,
                    DraftProps {
                        model: "lookup".to_owned(),
                        n_max: Some(1),
                        kind: Some("lookup".to_owned()),
                        path: None,
                        device: None,
                    },
                )?;
                (engine, parked)
            }
        };
        let engine = turns(engine, &parked, &arch)?;
        let slots = a.slots();
        let config = ServerConfig {
            model_alias: a.alias.unwrap_or(name),
            model_path: path.display().to_string(),
            chat_template: template,
            chat_preparation: None,
            sampler: Some(sampler_factory()),
            fatal_linger: FATAL_LINGER,
            slot_save_path: a.slot_save_path,
            api_keys: a.api_keys,
        };
        let server = bind(engine, config, slots, listener, a.script_filter, &arch)?
            .with_cache_keep(a.cache.keeps());
        let addr = server.local_addr().map_err(|e| e.to_string())?;
        eprintln!("bloomery-serve-metal: listening on http://{addr}");
        Ok(server)
    }

    /// The Inkling 2 family's server: its own session (`arch::inkling2`), a
    /// prompt in passes of rows, a prompt cache of whole saved sequences,
    /// n-gram lookup speculative decoding (`--draft lookup`), and images
    /// through an `inkling2v` encoder file (`--mmproj`, or the one sole such file beside the
    /// model).
    mod ink2 {
        use std::sync::Arc;
        use std::time::Instant;

        use bloomery_metal::MetalDevice;
        use bloomery_metal::agent::cacheid;
        use bloomery_metal::agent::cacheram::start_ram;
        use bloomery_metal::agent::flags::{ImageBounds, ImageInput};
        use bloomery_metal::agent::props;
        use bloomery_metal::agent::refuse::Refusal;
        use bloomery_metal::arch::inkling2::Session;
        pub use bloomery_metal::arch::inkling2::{ARCH, is_arch};
        use bloomery_metal::kernels::NvfpLayout;
        use bloomery_metal::model_arg::{self, Model};
        use bloomery_metal::session::media::{Tower, TowerMedia};
        use bloomery_metal::vision::ImageEncoder;
        use bloomery_metal::vision::inkling2v::{self as tower, seat};
        use model_hf::ModelFile;
        use serve::exit::Code;
        use serve::listener::Listener;
        use serve::sampling::sampler_factory;
        use serve::vocab::{ChatSurface, Vocab};
        use serve::{DraftProps, FATAL_LINGER, Server, ServerConfig, TargetEngine};
        use vision::arch::inkling2v::PROJECTOR_TYPE;
        use vision::arch::inkling2v::media::{END_MESSAGE_ID, IMAGE_PAD_ID};

        use super::{Args, CTX_DEFAULT, Draft, bind, fit, lookup_window, turns};

        /// What a cache file of this server belongs to ([`cacheid::identity_of`]). A
        /// `--slot-save-path` that is no directory was refused before the fetch
        /// (`flags::check_files`).
        fn cache_identity(
            model: &std::path::Path,
            ctx: usize,
            n_vocab: usize,
            session: &Session,
        ) -> Result<serve::cachefile::Identity, Refusal> {
            Ok(cacheid::identity_of(model, ctx, n_vocab, session)?)
        }

        /// Where a server's image tower comes from.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Found {
            /// `--mmproj FILE`.
            Flag,
            /// The one `inkling2v` file in the model's folder or beside it.
            Beside,
            /// The model's own folder: an Inkling 2 MLX folder's `model.vision_tower.*` tensors.
            Folder,
        }

        /// The image input of a server on the model at `path`: `given` (`--mmproj`) when set;
        /// none under `no_mmproj` (`--no-mmproj`); else the one `inkling2v` file `beside` finds,
        /// else the model folder itself when `holds_tower` says it holds an image tower, else
        /// none. `beside` and `holds_tower` read the disk, so each runs only when the rule
        /// reaches it. A found input takes the tower's default limits moved by `bounds`
        /// (`--image-min-tokens`, `--image-max-tokens`), refused by name where the pair is out of
        /// order against that default; `given` carries its own limits, the parse's. Bounds with
        /// no tower to take them are refused by name ([`ImageBounds::unused`]).
        fn image_input(
            given: Option<&ImageInput>,
            no_mmproj: bool,
            bounds: &ImageBounds,
            path: &std::path::Path,
            beside: impl FnOnce() -> Option<std::path::PathBuf>,
            holds_tower: impl FnOnce(&std::path::Path) -> bool,
        ) -> Result<Option<(ImageInput, Found)>, Refusal> {
            if let Some(given) = given {
                return Ok(Some((given.clone(), Found::Flag)));
            }
            if no_mmproj {
                return Ok(None);
            }
            let found = |mmproj, from| {
                let limits = bounds
                    .over(tower::default_limits())
                    .map_err(|e| Refusal::new(Code::Usage, e))?;
                Ok(Some((ImageInput { mmproj, limits }, from)))
            };
            if let Some(file) = beside() {
                return found(file, Found::Beside);
            }
            if holds_tower(path) {
                return found(path.to_path_buf(), Found::Folder);
            }
            bounds.unused()?;
            Ok(None)
        }

        /// A refusal of the image tower `from` names, with the way out where the start found the
        /// tower itself: a sibling file or the model folder's own tower is one the user did not
        /// ask for, so its refusal names `--no-mmproj` as the fit refusal does. `--mmproj`'s file
        /// was asked for, and a start with no tower has nothing to say.
        fn tower_refusal(from: Option<Found>, mut refusal: Refusal) -> Refusal {
            match from {
                Some(Found::Beside) => refusal.message.push_str(
                    " (the tower is the auto-discovered sibling mmproj; pass --no-mmproj to open text-only)",
                ),
                Some(Found::Folder) => refusal.message.push_str(
                    " (the tower is the model folder's own; pass --no-mmproj to open text-only)",
                ),
                Some(Found::Flag) | None => {}
            }
            refusal
        }

        /// The server over `file`, the model `model` resolved, as `a` asks, on `listener`.
        pub fn open(
            a: Args,
            model: &Model,
            file: ModelFile,
            listener: Listener,
        ) -> Result<Server, Refusal> {
            if matches!(a.draft, Some(Draft::Mtp)) || a.mtp.is_some() {
                return Err(Refusal::new(
                    Code::Usage,
                    format!(
                        "an {ARCH} file serves no MTP draft: --draft mtp and --mtp are the qwen3.5 family's"
                    ),
                ));
            }
            bloomery_metal::agent::flags::hold_cache(ARCH, &a.cache)?;
            a.refuse_slot_files(ARCH)?;
            let path = &model.path;
            let found = image_input(
                a.image.as_ref(),
                a.no_mmproj,
                &a.image_bounds,
                path,
                || file.discover_mmproj(PROJECTOR_TYPE),
                |dir| dir.is_dir() && tower::folder_has_tower(dir),
            )?;
            let from = found.as_ref().map(|(_, from)| *from);
            match &found {
                Some((image, Found::Beside)) => eprintln!(
                    "bloomery-serve-metal: discovered mmproj {}",
                    image.mmproj.display()
                ),
                Some((image, Found::Folder)) => eprintln!(
                    "bloomery-serve-metal: image tower read from the model folder {} (its \
                     model.vision_tower.* tensors; --no-mmproj opens text only)",
                    image.mmproj.display()
                ),
                Some((_, Found::Flag)) | None => {}
            }
            let image = found.as_ref().map(|(image, _)| image);
            let split = file.header();
            let beside = match image {
                None => 0,
                Some(image) => seat::device_bytes(&image.mmproj, image.limits)
                    .map_err(|e| tower_refusal(from, Refusal::new(Code::Unsupported, e)))?,
            };
            let judged = fit::at_open_beside(split, path, a.ctx, CTX_DEFAULT, beside, a.slot_count()).map_err(
                |mut r| {
                    match from.as_ref() {
                        Some(Found::Beside) => r.message.push_str(
                            " (includes auto-discovered sibling mmproj; pass --no-mmproj to open text-only)",
                        ),
                        Some(Found::Folder) => r.message.push_str(
                            " (includes the model folder's own image tower; pass --no-mmproj to open text-only)",
                        ),
                        Some(Found::Flag) | None => {}
                    }
                    r
                },
            )?;
            if let Some(note) = judged.note() {
                eprintln!("bloomery-serve-metal: {note}");
            }
            let ctx = judged.ctx();
            // The slots' parked states take their room first, before the load and before the
            // prompt cache's share of what is left. A lookup draft's side is counted once open.
            judged.parked(0)?;
            let ChatSurface { template, name } = ChatSurface::read(
                path,
                split.value("tokenizer.chat_template"),
                split.value("general.name"),
                a.template_file.path(),
                &model_arg::default_alias(file.name(), model.repo.as_deref(), ARCH),
            )?;
            let tok = file.tokenizer().map_err(|e| e.to_string())?;
            let pieces = file.tokenizer().map_err(|e| e.to_string())?;
            let vocab = Arc::new(Vocab::new(tok)?.with_chat_template(&template)?);
            let instance = Session::instance_of(&file, ctx).map_err(|e| e.to_string())?;
            let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
            let mx8 = NvfpLayout::mx8_of(a.mx8)
                .map_err(|e| format!("{}={e}", bloomery_levers::METAL_MX8))?;
            let t0 = Instant::now();
            let mut session = Session::open_judged(&device, device.library(), &file, mx8, &judged)
                .map_err(|e| e.to_string())?;
            // What `/props` says of the model is read off the file while it is in hand.
            let model_props = props::model_props(&file, path, model::arch::TrustTier::Verified);
            drop(file);
            eprintln!(
                "bloomery-serve-metal: opened {} in {:.1} s, ctx {ctx}, prompt passes of up to \
                 {} rows, checkpoints every {} ({} bytes a point, capacity {})",
                path.display(),
                t0.elapsed().as_secs_f64(),
                session.pass_rows(),
                session.checkpoint_every(),
                session.checkpoint_bytes(),
                session.checkpoint_capacity()
            );
            let media = match image {
                None => None,
                Some(image) => Some(
                    open_media(device, &mut session, &pieces, image, beside)
                        .map_err(|r| tower_refusal(from, r))?,
                ),
            };
            let head_rows = session.vocab_cut();
            let identity = match &a.slot_save_path {
                None => None,
                Some(_) => Some(cache_identity(path, ctx, head_rows, &session)?),
            };
            let what = format!("metal {ARCH} session");
            let mut engine_props = props::engine_props(model_props, identity);
            if a.draft.is_some() {
                eprintln!(
                    "bloomery-serve-metal: --draft: every state this server saves (a prompt cache entry, a \
                     slot file, a cache file) carries the draft's side after the target's bytes, and a \
                     restore puts it back"
                );
            }
            let (engine, parked): (Box<dyn serve::Engine>, fit::Parked) = match a.draft {
                None => {
                    let parked = judged.parked(0)?;
                    let ram = start_ram(a.cache.ram, true, parked.left);
                    eprintln!("{}", ram.line(ARCH));
                    let engine = TargetEngine::new(session, head_rows, vocab, what, engine_props)?
                        .with_cache_ram(ram.bytes())?;
                    let engine: Box<dyn serve::Engine> = match media {
                        None => Box::new(engine),
                        Some(media) => Box::new(engine.with_media(Box::new(media))),
                    };
                    (engine, parked)
                }
                Some(Draft::Lookup) => {
                    session.verify_serves().map_err(|e| e.to_string())?;
                    let window = lookup_window::<Session>(a.width)?;
                    let parked = judged.parked(4 * ctx as u64 + 5)?;
                    let ram = start_ram(a.cache.ram, true, parked.left);
                    eprintln!("{}", ram.line(ARCH));
                    engine_props.draft = Some(DraftProps {
                        model: "lookup".to_owned(),
                        n_max: Some(1),
                        kind: Some("lookup".to_owned()),
                        path: None,
                        device: None,
                    });
                    let engine = TargetEngine::drafted(
                        session,
                        window,
                        head_rows,
                        vocab,
                        what,
                        engine_props,
                    )?
                    .with_cache_ram(ram.bytes())?;
                    let engine: Box<dyn serve::Engine> = match media {
                        None => Box::new(engine),
                        Some(media) => Box::new(engine.with_media(Box::new(media))),
                    };
                    (engine, parked)
                }
                Some(Draft::Mtp) => unreachable!("refused above"),
            };
            let engine = turns(engine, &parked, ARCH)?;
            let slots = a.slots();
            let config = ServerConfig {
                model_alias: a.alias.unwrap_or(name),
                model_path: path.display().to_string(),
                chat_template: template,
                chat_preparation: None,
                sampler: Some(sampler_factory()),
                fatal_linger: FATAL_LINGER,
                slot_save_path: a.slot_save_path,
                api_keys: a.api_keys,
            };
            let server = bind(engine, config, slots, listener, a.script_filter, ARCH)?
                .with_cache_keep(a.cache.keeps());
            let addr = server.local_addr().map_err(|e| e.to_string())?;
            eprintln!("bloomery-serve-metal: listening on http://{addr}");
            Ok(server)
        }

        /// The image input `image` asks for on `session`: the session made to take images (an
        /// image's rows over its pad ids, `<|end_message|>` closing its block), the `inkling2v`
        /// seat of the encoder file held against the text model (`pieces` spells its ids), and
        /// the tower the engine's image calls run on `device`. One line names the seat, its
        /// limits and the bytes it was fitted beside the session with.
        fn open_media(
            device: MetalDevice,
            session: &mut Session,
            pieces: &tokenizer::Tokenizer,
            image: &ImageInput,
            beside: u64,
        ) -> Result<TowerMedia, Refusal> {
            let unsupported = |e: String| Refusal::new(Code::Unsupported, e);
            session
                .enable_media(IMAGE_PAD_ID, Some(END_MESSAGE_ID))
                .map_err(|e| unsupported(format!("image input {}: {e}", image.mmproj.display())))?;
            let token =
                |id: u32| Some(String::from_utf8_lossy(pieces.piece(id, true)).into_owned());
            let t0 = Instant::now();
            let seat = seat::open(
                &device,
                &image.mmproj,
                image.limits,
                session.checked().hidden,
                &token,
            )
            .map_err(unsupported)?;
            eprintln!(
                "bloomery-serve-metal: image input {} opened in {:.1} s: {} to {} tokens an \
                 image, {beside} bytes fitted beside the session",
                image.mmproj.display(),
                t0.elapsed().as_secs_f64(),
                image.limits.min(),
                image.limits.max()
            );
            let tower = Tower::new(device, ImageEncoder::Inkling2v(seat.encoder));
            Ok(TowerMedia::new(tower, seat.media))
        }

        #[cfg(test)]
        mod tests {
            use std::cell::Cell;
            use std::path::{Path, PathBuf};

            use bloomery_metal::agent::flags::ImageBounds;
            use bloomery_metal::agent::refuse::Refusal;
            use serve::exit::Code;

            use super::{Found, ImageInput, image_input, tower, tower_refusal};

            /// The rule's order: `--mmproj` first, `--no-mmproj` next (no file and no folder),
            /// then the one file beside the model, then the folder's own tower; a folder with no
            /// tower is no input. A disk probe runs only when the rule reaches it. Mutants: the
            /// folder before the file beside it, `--no-mmproj` not stopping the folder, the
            /// folder taken without its tower.
            #[test]
            fn the_tower_comes_from_the_flag_the_file_beside_then_the_folder() {
                let dir = Path::new("/m/Inkling-2-Mini-4bit");
                let file = PathBuf::from("/m/mmproj-BF16.gguf");
                let given = ImageInput {
                    mmproj: PathBuf::from("/x/given.gguf"),
                    limits: tower::default_limits(),
                };
                let none = ImageBounds::default();
                let probes = Cell::new(0);
                let beside = |found: Option<PathBuf>| {
                    let probes = &probes;
                    move || {
                        probes.set(probes.get() + 1);
                        found
                    }
                };
                let holds = |holds: bool| {
                    let probes = &probes;
                    move |_: &Path| {
                        probes.set(probes.get() + 1);
                        holds
                    }
                };
                let input = |p: &Path, from| {
                    Ok(Some((
                        ImageInput {
                            mmproj: p.to_path_buf(),
                            limits: tower::default_limits(),
                        },
                        from,
                    )))
                };
                assert_eq!(
                    image_input(
                        Some(&given),
                        false,
                        &none,
                        dir,
                        beside(Some(file.clone())),
                        holds(true)
                    ),
                    Ok(Some((given.clone(), Found::Flag)))
                );
                assert_eq!(probes.get(), 0, "--mmproj reads no disk");
                assert_eq!(
                    image_input(
                        None,
                        true,
                        &none,
                        dir,
                        beside(Some(file.clone())),
                        holds(true)
                    ),
                    Ok(None),
                    "--no-mmproj takes neither the file beside nor the folder"
                );
                assert_eq!(probes.get(), 0, "--no-mmproj reads no disk");
                assert_eq!(
                    image_input(
                        None,
                        false,
                        &none,
                        dir,
                        beside(Some(file.clone())),
                        holds(true)
                    ),
                    input(&file, Found::Beside),
                    "the file beside the model comes before the folder"
                );
                assert_eq!(
                    probes.get(),
                    1,
                    "the folder is not read past a file beside it"
                );
                assert_eq!(
                    image_input(None, false, &none, dir, beside(None), holds(true)),
                    input(dir, Found::Folder)
                );
                assert_eq!(
                    image_input(None, false, &none, dir, beside(None), holds(false)),
                    Ok(None),
                    "a folder with no tower is no image input"
                );
            }

            /// Bounds with no tower to take them (no file beside the model, a folder with no
            /// tower) are a usage refusal naming the flags, not an ignored flag; with no bounds
            /// the same start opens as text. Mutant: the refusal left out, so a start that was
            /// asked to bound an image's tokens opens with no image input in silence.
            #[test]
            fn bounds_with_no_tower_are_refused_by_name() {
                let dir = Path::new("/m/Inkling-2-Mini-4bit");
                let max = ImageBounds {
                    min: None,
                    max: Some(512),
                };
                let e = image_input(None, false, &max, dir, || None, |_| false).unwrap_err();
                assert_eq!(e.code, Code::Usage, "{}", e.message);
                assert!(
                    e.message.starts_with("--image-max-tokens")
                        && e.message.contains("no image tower"),
                    "{}",
                    e.message
                );
                assert_eq!(
                    image_input(
                        None,
                        false,
                        &ImageBounds::default(),
                        dir,
                        || None,
                        |_| false
                    ),
                    Ok(None)
                );
            }

            /// `--image-min-tokens` and `--image-max-tokens` bound a tower the start found as they
            /// bound `--mmproj`'s: the flags over the tower's default (1 and 1,024), for the file
            /// beside the model and for the folder's own tower; a pair out of order against that
            /// default is a usage refusal naming the flags; the file `--mmproj` names keeps the
            /// limits the parse gave it. Mutant: a found tower that opens at the default whatever
            /// the flags say.
            #[test]
            fn a_found_tower_takes_the_flags_limits() {
                let dir = Path::new("/m/Inkling-2-Mini-4bit");
                let file = PathBuf::from("/m/mmproj-BF16.gguf");
                let bounds = ImageBounds {
                    min: Some(2),
                    max: Some(256),
                };
                let limits = |found: Result<Option<(ImageInput, Found)>, Refusal>| {
                    let (image, from) = found.expect("no refusal").expect("a tower");
                    (image.limits.min(), image.limits.max(), from)
                };
                assert_eq!(
                    limits(image_input(
                        None,
                        false,
                        &bounds,
                        dir,
                        || Some(file.clone()),
                        |_| true
                    )),
                    (2, 256, Found::Beside)
                );
                assert_eq!(
                    limits(image_input(None, false, &bounds, dir, || None, |_| true)),
                    (2, 256, Found::Folder)
                );
                let max = ImageBounds {
                    min: None,
                    max: Some(512),
                };
                assert_eq!(
                    limits(image_input(None, false, &max, dir, || None, |_| true)),
                    (1, 512, Found::Folder),
                    "a flag moves only the limit it names, over the tower's own default"
                );
                let past = ImageBounds {
                    min: Some(2000),
                    max: None,
                };
                let e = image_input(None, false, &past, dir, || None, |_| true).unwrap_err();
                assert_eq!(e.code, Code::Usage, "{}", e.message);
                assert!(e.message.contains("--image-min-tokens"), "{}", e.message);
                let given = ImageInput {
                    mmproj: PathBuf::from("/x/given.gguf"),
                    limits: tower::default_limits(),
                };
                assert_eq!(
                    image_input(Some(&given), false, &bounds, dir, || None, |_| true),
                    Ok(Some((given, Found::Flag))),
                    "the file --mmproj names keeps its parse's limits"
                );
            }

            /// A refusal of a tower the start found on its own (a sibling file, the model folder's
            /// own: Inkling 2 Small's, or a folder of another width, are refused at the open)
            /// names `--no-mmproj` as the fit refusal does; one of `--mmproj`'s file, or of a
            /// start with no tower, does not, and the refusal's class and text stay. Mutant: the
            /// hint left off, so a start that used to open as text fails with no way out named.
            #[test]
            fn a_refused_tower_the_start_found_names_the_way_out() {
                let refused = || Refusal::new(Code::Unsupported, "the tower is refused");
                for from in [Found::Beside, Found::Folder] {
                    let r = tower_refusal(Some(from), refused());
                    assert_eq!(r.code, Code::Unsupported);
                    assert!(
                        r.message.starts_with("the tower is refused")
                            && r.message.contains("--no-mmproj"),
                        "{from:?}: {}",
                        r.message
                    );
                }
                for from in [Some(Found::Flag), None] {
                    assert_eq!(tower_refusal(from, refused()), refused(), "{from:?}");
                }
            }
        }
    }

    /// The Qwen4 (`qwen4exp`) family's server on Metal: batched prompt prefill,
    /// KV cache + recurrent/PLE checkpoints for prefix reuse, host-resident PLE.
    mod qwen4 {
        use std::sync::Arc;
        use std::time::Instant;

        use bloomery_metal::MetalDevice;
        use bloomery_metal::agent::cacheid;
        use bloomery_metal::agent::cacheram::start_ram;
        use bloomery_metal::agent::flags::{Draft, ImageBounds, ImageInput};
        use bloomery_metal::agent::props;
        use bloomery_metal::agent::refuse::Refusal;
        pub use bloomery_metal::arch::qwen4exp::ARCH;
        use bloomery_metal::arch::qwen4exp::Session;
        use bloomery_metal::arch::qwen4exp::check::{MTP_WIDTH, VERIFY_ROWS};
        use bloomery_metal::model_arg::{self, Model};
        use bloomery_metal::session::media::TowerMedia;
        use bloomery_metal::vision::seat::{self, TextSide};
        use model_hf::ModelFile;
        use runtime::{Chosen, Speculative};
        use serve::exit::Code;
        use serve::listener::Listener;
        use serve::sampling::sampler_factory;
        use serve::vocab::{ChatSurface, Vocab};
        use serve::{DraftProps, FATAL_LINGER, Server, ServerConfig, TargetEngine};
        use vision::arch::qwen3vl::media::{IMAGE_TOKEN_ID, VISION_END_ID};

        use super::{Args, CTX_DEFAULT, bind, fit, lookup_window, turns};

        /// The image input of a server on a Qwen4 file: `given` (`--mmproj`) when set; none under
        /// `no_mmproj`; else the one sibling projector `discover` finds, at the default limits
        /// moved by `bounds` (`--image-min-tokens`, `--image-max-tokens`), refused by name where
        /// the pair is out of order against that default; bounds with no projector to take them
        /// are refused by name ([`ImageBounds::unused`]). The flag is whether the start found the
        /// file itself.
        fn image_input(
            given: Option<&ImageInput>,
            no_mmproj: bool,
            bounds: &ImageBounds,
            discover: impl FnOnce() -> Option<std::path::PathBuf>,
        ) -> Result<Option<(ImageInput, bool)>, Refusal> {
            if let Some(given) = given {
                return Ok(Some((given.clone(), false)));
            }
            if no_mmproj {
                return Ok(None);
            }
            let Some(mmproj) = discover() else {
                bounds.unused()?;
                return Ok(None);
            };
            let limits = bounds
                .over(seat::default_limits())
                .map_err(|e| Refusal::new(Code::Usage, e))?;
            Ok(Some((ImageInput { mmproj, limits }, true)))
        }

        /// A refusal of the image tower, with the way out where the start found the projector
        /// itself: a sibling file is one the user did not ask for, so its refusal names
        /// `--no-mmproj` as the fit refusal does.
        fn tower_refusal(discovered: bool, mut refusal: Refusal) -> Refusal {
            if discovered {
                refusal.message.push_str(
                    " (the tower is the auto-discovered sibling mmproj; pass --no-mmproj to open text-only)",
                );
            }
            refusal
        }

        pub fn open(
            a: Args,
            model: &Model,
            file: ModelFile,
            listener: Listener,
        ) -> Result<Server, Refusal> {
            bloomery_metal::agent::flags::hold_cache(ARCH, &a.cache)?;
            a.refuse_slot_files(ARCH)?;
            if let Some(mtp_path) = a.mtp.as_deref()
                && !mtp_path.exists()
            {
                return Err(Refusal::new(
                    Code::NoModel,
                    format!("--mtp {}: no such file or folder", mtp_path.display()),
                ));
            }
            let path = &model.path;
            let found = image_input(a.image.as_ref(), a.no_mmproj, &a.image_bounds, || {
                file.discover_mmproj(vision::arch::qwen3vl::PROJECTOR_TYPE)
            })?;
            let discovered = matches!(found, Some((_, true)));
            let image = found.as_ref().map(|(image, _)| image);
            if let (Some(image), true) = (image, discovered) {
                eprintln!(
                    "bloomery-serve-metal: discovered mmproj {}",
                    image.mmproj.display()
                );
            }
            let split = file.header();
            let beside = match image {
                None => 0,
                Some(image) => seat::device_bytes(&image.mmproj, image.limits)
                    .map_err(|e| tower_refusal(discovered, Refusal::new(Code::Unsupported, e)))?,
            };
            let judged = fit::at_open_beside(split, path, a.ctx, CTX_DEFAULT, beside, a.slot_count()).map_err(
                |mut r| {
                    if discovered {
                        r.message.push_str(
                            " (includes auto-discovered sibling mmproj; pass --no-mmproj to open text-only)",
                        );
                    }
                    r
                },
            )?;
            if let Some(note) = judged.note() {
                eprintln!("bloomery-serve-metal: {note}");
            }
            let ctx = judged.ctx();
            // The slots' parked states take their room first, before the load and before the
            // prompt cache's share of what is left. A draft's side is counted once open.
            judged.parked(0)?;
            let ChatSurface { template, name } = ChatSurface::read(
                path,
                split.value("tokenizer.chat_template"),
                split.value("general.name"),
                a.template_file.path(),
                &model_arg::default_alias(file.name(), model.repo.as_deref(), ARCH),
            )?;
            let tok = file.tokenizer().map_err(|e| e.to_string())?;
            let pieces = file.tokenizer().map_err(|e| e.to_string())?;
            let vocab = Arc::new(Vocab::new(tok)?.with_chat_template(&template)?);
            let instance = Session::instance_of(&file, ctx).map_err(|e| e.to_string())?;
            let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
            let t0 = Instant::now();
            let mut session = Session::open(&device, device.library(), path, ctx, Some(&judged))
                .map_err(|e| e.to_string())?;
            // What a cache file of this server belongs to is read off the file's header and
            // shards, so it is made before the file is let go. A `--slot-save-path` that is no
            // directory was refused before the fetch (`flags::check_files`).
            let identity = match &a.slot_save_path {
                None => None,
                Some(_) => Some(cacheid::identity_of_model(
                    path,
                    file.header(),
                    ARCH,
                    ctx,
                    session.vocab_cut(),
                    &session,
                )?),
            };
            // What `/props` says of the model is read off the file while it is in hand.
            let model_props = props::model_props(&file, path, model::arch::TrustTier::Verified);
            drop(file);
            eprintln!(
                "bloomery-serve-metal: opened {} in {:.1} s, ctx {ctx}, prompt passes of up to \
                 {} rows, checkpoints every {} ({} bytes a point, capacity {})",
                path.display(),
                t0.elapsed().as_secs_f64(),
                session.pass_rows(),
                session.checkpoint_every(),
                session.checkpoint_bytes(),
                session.checkpoint_capacity()
            );
            let mtp_kv = if a.draft == Some(Draft::Mtp) {
                let opened = session
                    .open_mtp(a.mtp.as_deref())
                    .map_err(|e| e.to_string())?;
                let with = device.allocated_bytes().map_err(|e| e.to_string())?;
                eprintln!(
                    "bloomery-serve-metal: mtp_open weight_bytes={} kv_bytes={} allocated_bytes={with}",
                    opened.weight_bytes, opened.kv_bytes
                );
                opened.kv_bytes
            } else {
                0
            };
            let media = match image {
                None => None,
                Some(image) => Some(
                    open_media(device, &mut session, &pieces, image, beside)
                        .map_err(|r| tower_refusal(discovered, r))?,
                ),
            };
            let head_rows = session.vocab_cut();
            let what = format!("metal {ARCH} session");
            let mut engine_props = props::engine_props(model_props, identity);
            if a.draft.is_some() {
                eprintln!(
                    "bloomery-serve-metal: --draft: every state this server saves (a prompt cache entry, a \
                     slot file, a cache file) carries the draft's side after the target's bytes, and a \
                     restore puts it back"
                );
            }
            let (engine, parked): (Box<dyn serve::Engine>, fit::Parked) = match a.draft {
                None => {
                    let parked = judged.parked(0)?;
                    let ram = start_ram(a.cache.ram, true, parked.left);
                    eprintln!("{}", ram.line(ARCH));
                    let engine = TargetEngine::new(session, head_rows, vocab, what, engine_props)?
                        .with_cache_ram(ram.bytes())?;
                    let engine: Box<dyn serve::Engine> = match media {
                        None => Box::new(engine),
                        Some(media) => Box::new(engine.with_media(Box::new(media))),
                    };
                    (engine, parked)
                }
                Some(Draft::Mtp) => {
                    let parked = judged.parked(mtp_kv)?;
                    let ram = start_ram(a.cache.ram, true, parked.left);
                    eprintln!("{}", ram.line(ARCH));
                    let draft = session
                        .mtp_draft()
                        .and_then(|d| d.choosing(a.width).map_err(Into::into))
                        .map_err(|e| e.to_string())?;
                    let window = Speculative::<_, VERIFY_ROWS>::new(draft);
                    engine_props.draft = Some(DraftProps {
                        model: "mtp".to_owned(),
                        n_max: Some(MTP_WIDTH as u64),
                        kind: Some("mtp".to_owned()),
                        path: a.mtp.as_ref().map(|p| p.display().to_string()),
                        device: None,
                    });
                    let engine = TargetEngine::drafted(
                        session,
                        window,
                        head_rows,
                        vocab,
                        what,
                        engine_props,
                    )?
                    .with_cache_ram(ram.bytes())?;
                    let engine: Box<dyn serve::Engine> = match media {
                        None => Box::new(engine),
                        Some(media) => Box::new(engine.with_media(Box::new(media))),
                    };
                    (engine, parked)
                }
                Some(Draft::Lookup) => {
                    let window = lookup_window::<Session>(a.width)?;
                    let parked = judged.parked(4 * ctx as u64 + 5)?;
                    let ram = start_ram(a.cache.ram, true, parked.left);
                    eprintln!("{}", ram.line(ARCH));
                    engine_props.draft = Some(DraftProps {
                        model: "lookup".to_owned(),
                        n_max: Some(1),
                        kind: Some("lookup".to_owned()),
                        path: None,
                        device: None,
                    });
                    let engine = TargetEngine::drafted(
                        session,
                        window,
                        head_rows,
                        vocab,
                        what,
                        engine_props,
                    )?
                    .with_cache_ram(ram.bytes())?;
                    let engine: Box<dyn serve::Engine> = match media {
                        None => Box::new(engine),
                        Some(media) => Box::new(engine.with_media(Box::new(media))),
                    };
                    (engine, parked)
                }
            };
            let engine = turns(engine, &parked, ARCH)?;
            let slots = a.slots();
            let config = ServerConfig {
                model_alias: a.alias.unwrap_or(name),
                model_path: path.display().to_string(),
                chat_template: template,
                chat_preparation: None,
                sampler: Some(sampler_factory()),
                fatal_linger: FATAL_LINGER,
                slot_save_path: a.slot_save_path,
                api_keys: a.api_keys,
            };
            let server = bind(engine, config, slots, listener, a.script_filter, ARCH)?
                .with_cache_keep(a.cache.keeps());
            let addr = server.local_addr().map_err(|e| e.to_string())?;
            eprintln!("bloomery-serve-metal: listening on http://{addr}");
            Ok(server)
        }

        /// The image input `image` asks for on `session`: the session made to take images, the
        /// seat of the encoder file held against the text model (`pieces` spells its ids), and
        /// the tower the engine's image calls run on `device`. One line names the seat, its
        /// limits and the bytes it was fitted beside the session with.
        fn open_media(
            device: MetalDevice,
            session: &mut Session,
            pieces: &tokenizer::Tokenizer,
            image: &ImageInput,
            beside: u64,
        ) -> Result<TowerMedia, Refusal> {
            let unsupported = |e: String| Refusal::new(Code::Unsupported, e);
            session
                .enable_media(IMAGE_TOKEN_ID, Some(VISION_END_ID))
                .map_err(|e| unsupported(format!("--mmproj: {e}")))?;
            let c = session.checked();
            let text = TextSide {
                n_embd: c.hidden,
                sections: c.rope_sections,
                ple_image: Some(c.ple_image),
            };
            let token =
                |id: u32| Some(String::from_utf8_lossy(pieces.piece(id, true)).into_owned());
            let t0 = Instant::now();
            let seat = seat::open(device, &image.mmproj, image.limits, &text, &token)
                .map_err(unsupported)?;
            eprintln!(
                "bloomery-serve-metal: image input {} opened in {:.1} s: {} to {} tokens an \
                 image, {beside} bytes fitted beside the session",
                image.mmproj.display(),
                t0.elapsed().as_secs_f64(),
                image.limits.min(),
                image.limits.max()
            );
            Ok(TowerMedia::new(seat.tower, seat.media))
        }

        #[cfg(test)]
        mod tests {
            use std::path::PathBuf;

            use bloomery_metal::agent::flags::{ImageBounds, ImageInput};
            use bloomery_metal::agent::refuse::Refusal;
            use bloomery_metal::vision::seat;
            use serve::exit::Code;

            use super::{image_input, tower_refusal};

            /// A Qwen4 server's image input: `--mmproj` first, `--no-mmproj` none (the sibling
            /// is not looked for), else the sibling projector at the default limits (8 and 1,024)
            /// moved by `--image-min-tokens` and `--image-max-tokens`: a flag moves only the limit
            /// it names, and a pair out of order against the default is a usage refusal naming
            /// the flags. Mutant: a discovered projector that opens at the default whatever the
            /// flags say.
            #[test]
            fn a_discovered_projector_takes_the_flags_limits() {
                let sibling = PathBuf::from("/m/mmproj-BF16.gguf");
                let none = ImageBounds::default();
                let found = |bounds: &ImageBounds| {
                    let (image, discovered) =
                        image_input(None, false, bounds, || Some(sibling.clone()))
                            .expect("no refusal")
                            .expect("a sibling");
                    (image.limits.min(), image.limits.max(), discovered)
                };
                assert_eq!(found(&none), (8, 1024, true));
                let max = ImageBounds {
                    min: None,
                    max: Some(512),
                };
                assert_eq!(found(&max), (8, 512, true));
                let both = ImageBounds {
                    min: Some(16),
                    max: Some(2048),
                };
                assert_eq!(found(&both), (16, 2048, true));
                let small = ImageBounds {
                    min: None,
                    max: Some(4),
                };
                let e = image_input(None, false, &small, || Some(sibling.clone())).unwrap_err();
                assert_eq!(e.code, Code::Usage, "{}", e.message);
                assert!(e.message.contains("--image-min-tokens"), "{}", e.message);
                let given = ImageInput {
                    mmproj: PathBuf::from("/x/given.gguf"),
                    limits: seat::default_limits(),
                };
                assert_eq!(
                    image_input(Some(&given), false, &max, || panic!(
                        "--mmproj looks for none"
                    )),
                    Ok(Some((given, false)))
                );
                assert_eq!(
                    image_input(None, true, &max, || panic!("--no-mmproj looks for none")),
                    Ok(None)
                );
                assert_eq!(
                    image_input(None, false, &none, || None),
                    Ok(None),
                    "no sibling, no bound: a text start"
                );
                let e = image_input(None, false, &max, || None).unwrap_err();
                assert_eq!(e.code, Code::Usage, "{}", e.message);
                assert!(
                    e.message.starts_with("--image-max-tokens")
                        && e.message.contains("no image tower"),
                    "{}",
                    e.message
                );
            }

            /// The way out of a refused sibling projector is `--no-mmproj`; a refusal of the
            /// file `--mmproj` names has none to add. Mutant: the hint left off.
            #[test]
            fn a_refused_sibling_projector_names_the_way_out() {
                let refused = || Refusal::new(Code::Unsupported, "the tower is refused");
                let hinted = tower_refusal(true, refused());
                assert!(
                    hinted.message.starts_with("the tower is refused")
                        && hinted.message.contains("--no-mmproj"),
                    "{}",
                    hinted.message
                );
                assert_eq!(tower_refusal(false, refused()), refused());
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use std::io::{Read, Write};
        use std::net::{SocketAddr, TcpStream};

        use bloomery_metal::agent::flags;
        use serve::MockEngine;
        use serve::flag::ApiKeys;

        use super::*;

        fn parsed(args: &[&str]) -> Result<Args, Refusal> {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            flags::parse(None, &args)
        }

        /// The server's answer to `method path` with `body`, whole: its status and body.
        fn ask(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
            let mut s = TcpStream::connect(addr).expect("connect");
            let request = format!(
                "{method} {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\n\r\n{body}",
                body.len()
            );
            s.write_all(request.as_bytes()).expect("write");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("read");
            let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
            let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok());
            (status.expect("a status line"), body.to_owned())
        }

        /// Each of the server's three starts takes its slots from [`Args::slots`], which carries
        /// `--cache-ttl` with the queue depth: no start builds a `SlotConfig` of its own. Read as
        /// text, since a start needs a model. Mutants: a start with `SlotConfig::default()` or a
        /// literal of its own.
        #[test]
        fn every_start_takes_its_slots_from_the_flags() {
            let src = include_str!("bloomery_serve_metal.rs");
            // The test's own text must not hold the spellings it counts.
            let call = ["a.", "slots()"].concat();
            let literal = ["SlotConfig", " {"].concat();
            assert_eq!(
                src.matches(&call).count(),
                3,
                "the three starts read {call}"
            );
            assert_eq!(
                src.matches(&literal).count(),
                0,
                "no start builds its own slots"
            );
        }

        /// Each of the three starts binds its server with its own family, which decides what the 501
        /// of a slot or cache file route says, and holds the cache flags against that same family
        /// (`hold_cache` and `refuse_slot_files`). Read as text, since a start needs a model.
        /// Mutants: a start that binds with another start's family, or none.
        #[test]
        fn every_start_binds_and_holds_the_cache_flags_with_its_own_family() {
            let src = include_str!("bloomery_serve_metal.rs");
            let bound = |family: &str| {
                [
                    "bind(engine, config, slots, listener, a.script_filter, ",
                    family,
                    ")?",
                ]
                .concat()
            };
            let held = |family: &str| ["flags::hold_cache(", family, ", &a.cache)?"].concat();
            let refused = |family: &str| ["a.refuse_slot_files(", family, ")?"].concat();
            for (family, binds) in [("&arch", 1), ("ARCH", 2)] {
                assert_eq!(src.matches(&bound(family)).count(), binds, "{family}");
            }
            assert_eq!(src.matches(&held("arch")).count(), 1, "the generic start");
            assert_eq!(src.matches(&held("ARCH")).count(), 2, "the two families");
            assert_eq!(src.matches(&refused("arch")).count(), 1);
            assert_eq!(src.matches(&refused("ARCH")).count(), 2);
        }

        /// Each of the three starts hands the cache policy's keep to its server (`--no-keep-cache`).
        /// Read as text, since a start needs a model. Mutant: a start that leaves it out.
        #[test]
        fn every_start_hands_the_cache_keep_to_its_server() {
            let src = include_str!("bloomery_serve_metal.rs");
            let call = [".with_cache_keep(a.", "cache.keeps())"].concat();
            assert_eq!(
                src.matches(&call).count(),
                3,
                "the three starts read {call}"
            );
        }

        /// A server over the mock engine bound as the start of `family` binds it.
        fn served_as(family: &str) -> SocketAddr {
            let config = ServerConfig {
                model_alias: "mock".to_owned(),
                model_path: "mock.gguf".to_owned(),
                chat_template: "{%- for m in messages %}{{- m.content }}{%- endfor %}".to_owned(),
                chat_preparation: None,
                sampler: None,
                fatal_linger: FATAL_LINGER,
                slot_save_path: None,
                api_keys: ApiKeys::default(),
            };
            let listener = Listener::early(("127.0.0.1", 0)).expect("a listener");
            bind(
                Box::new(MockEngine::new(64)),
                config,
                SlotConfig::default(),
                listener,
                None,
                family,
            )
            .expect("bind")
            .spawn()
            .expect("spawn")
        }

        /// The Metal server's 501 answers name no flag its start refuses, for each of the three
        /// starts: it takes no embedding model and says it has none; a slot or cache file route of
        /// the family that keeps a byte form of its sequence (Inkling 2) names the one flag that
        /// starts it, which `parse` takes and its start does not refuse; the routes of every other
        /// family say it keeps no saved sequence state and name no flag, since its start refuses
        /// `--slot-save-path` by name. Mutants: [`STARTS`] naming `--embd-model`, which the server
        /// ends 64 on; a `bind` that gives every family the flag (the dead-end advice).
        #[test]
        fn the_501_answers_name_no_flag_the_server_refuses() {
            for flag in ["--embd-model", "--embd-hf"] {
                let e = parsed(&["-m", "x", flag, "y"]).expect_err(flag);
                assert!(
                    e.message.starts_with(&format!("unknown flag {flag}")),
                    "{}",
                    e.message
                );
            }
            let with_dir = parsed(&["-m", "x", "--slot-save-path", "/d"]).expect("parses");
            // The three starts: the generic one (any family but the two below), qwen4exp, inkling2.
            for family in ["qwen35moe", qwen4::ARCH, ink2::ARCH] {
                let keeps = bloomery_metal::arch::takes(Some(family)).cache;
                assert_eq!(
                    with_dir.refuse_slot_files(family).is_ok(),
                    keeps,
                    "{family}: the start takes the flag exactly where the family keeps a state"
                );
                let addr = served_as(family);
                for (method, path, body) in [
                    ("POST", "/v1/embeddings", "{}"),
                    ("POST", "/embedding", "{}"),
                ] {
                    let (status, text) = ask(addr, method, path, body);
                    assert_eq!(status, 501, "{family} {path}: {text}");
                    assert!(
                        text.contains("it has no embeddings side model"),
                        "{family} {path}: {text}"
                    );
                }
                for (method, path, body) in [
                    ("POST", "/slots/0?action=save", "{}"),
                    ("POST", "/slots/0?action=restore", "{}"),
                    ("GET", "/cache/files", "{}"),
                    ("POST", "/cache/save", r#"{"file":"x","all":true}"#),
                    ("POST", "/cache/load", r#"{"file":"x"}"#),
                    ("POST", "/cache/files/delete", r#"{"file":"x"}"#),
                ] {
                    let (status, text) = ask(addr, method, path, body);
                    assert_eq!(status, 501, "{family} {path}: {text}");
                    let named: Vec<&str> = text.split('`').skip(1).step_by(2).collect();
                    if keeps {
                        assert!(
                            text.contains("Start it with `--slot-save-path`"),
                            "{family} {path}: {text}"
                        );
                        for flag in named {
                            let taken = parsed(&["-m", "x", flag, "y"]);
                            assert!(
                                taken.is_ok()
                                    || !taken.err().unwrap().message.contains("unknown flag"),
                                "{family} {path} names {flag}, which the server refuses: {text}"
                            );
                        }
                    } else {
                        assert!(
                            text.contains("keeps no saved sequence state on the Mac server yet"),
                            "{family} {path}: {text}"
                        );
                        assert!(
                            named.is_empty() && !text.contains("--slot-save-path"),
                            "{family} {path} names a flag its start refuses: {text}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("bloomery-serve-metal: refused: the Metal server runs on macOS only");
    std::process::ExitCode::from(78)
}

/// A seat's engine takes its props from `bloomery_metal::agent::props` and nowhere else: a seat that
/// built its engine's props by hand (a struct literal with a default for the rest) would state no
/// model, and the desktop app keeps no conversation's engine state against a server that names none.
/// A seat's constructor needs a `MetalDevice` and a loaded session, so no host-only test can open
/// one; the closure is the one owner and this check of the source that no seat goes round it.
#[cfg(all(test, target_os = "macos"))]
mod seat_props {
    /// The source above this module.
    fn seats() -> &'static str {
        let source = include_str!("bloomery_serve_metal.rs");
        let marker = [
            "#[cfg(all(test, target_os = ",
            "\"macos\"))]\nmod seat_props",
        ]
        .concat();
        source
            .split(marker.as_str())
            .next()
            .expect("the source holds the seats before this module")
    }

    /// No seat builds `EngineProps` by hand, and every `TargetEngine::new` takes the owner's props.
    /// Mutant: one seat's props left as `EngineProps { .., ..EngineProps::default() }`.
    #[test]
    fn every_seat_builds_its_props_through_the_owner() {
        let source = seats();
        let by_hand = ["EngineProps", " {"].concat();
        let by_default = ["EngineProps", "::default"].concat();
        assert!(
            !source.contains(&by_hand) && !source.contains(&by_default),
            "a seat builds its EngineProps by hand; it states no model that way (use \
             bloomery_metal::agent::props::engine_props)"
        );
        let engines = source.matches("TargetEngine::new(").count();
        let props = source.matches("props::engine_props(").count();
        assert!(engines > 0, "no seat found");
        assert_eq!(
            props, engines,
            "{engines} seats open a TargetEngine and {props} take their props from the owner"
        );
    }
}
