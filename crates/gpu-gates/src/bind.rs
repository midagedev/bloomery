//! The server's engine over a [`Seat`]: [`SeatEngine`] implements
//! `serve::Engine`. The file's vocabulary ([`Vocab`]), its chat surface
//! ([`ChatSurface`]) and the sampler factory ([`sampler_factory`]) are the
//! serve crate's, every backend's, and re-exported here for the seats.
//!
//! The seat — the model, its draft if one runs, and the body's rules — lives
//! on one thread of its own, for the whole run. The server calls its engine
//! from whichever connection thread holds the slot; the model's device state
//! and the pinned dispatcher slot belong to the thread that opened them, so
//! every step runs on that thread and the engine is a handle that sends it
//! commands. The opener comes in as a closure, and the seat as a trait this
//! library leaves open (the serve binaries' seat tree, `shared/serve_seats/`,
//! holds its implementers, the device crates' seats), because this module
//! names no device crate (see [`crate::generate`]) or the session crate.
//!
//! How long a prefix of the cache can be kept, and why no longer, is the
//! seat's rule, which the engine thread answers ([`SeatEngine`]'s `keepable`
//! and `keep_limit`); so are the prompt feed, a pass of the draft
//! ([`Seat::pass`]), where a prompt call is cut, and the state the server's
//! prompt cache saves and puts back ([`Seat::snapshot`], [`Seat::resume`]; a
//! seat that copies on a stream of its own begins a save that does not stop the
//! slots, [`Seat::snapshot_begin`], and puts back a prefix,
//! [`Seat::resume_prefix`]). How
//! far the positions go is the lesser of the cache and the positions the body
//! computes the model at (`spawn`'s `defined`): the server refuses a request
//! past it, so a client's long prompt or `max_tokens` never reaches the body's
//! refusal, which is fatal.
//!
//! The seats whose state is a `bloomery_gpu` `SeqView` share one owner of what
//! the prompt cache holds and waits for: [`Cached`] is their [`Saved`] (the
//! body's state with the seat's own side), [`begin`] their
//! [`Seat::snapshot_begin`] over the body's save on its lane (a pool with no
//! room is the server's `NoRoom`, [`seat_failure`]), and [`Cached::body`] the
//! one way to read a state, which waits for its copy to land first.
//!
//! A sampled token's logits cross to the calling thread in one buffer the
//! engine owns: lent with each `Next` that wants them, filled on the engine
//! thread, and handed back with the reply, so no token allocates a row.
//!
//! A slot file's state ([`Seat::save_state`], [`Seat::restore_state`])
//! crosses between the server's thread and the engine thread through a pipe
//! of chunks of `PIPE_CHUNK` bytes, at most `PIPE_DEPTH` of them waiting,
//! never staged whole: past the seat's own copy the host holds a few chunks.
//! The seat's error kind crosses with the answer, so only an engine failure
//! ends the server.
//!
//! What `/props` says about the engine ([`model_props`], [`placement_props`])
//! is read from the file's header and the placement plan the engine loads by,
//! once, before the load; the engine hands it back unchanged.

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use bloomery_gpu::GpuError;
use bloomery_gpu::checkpoint::bytes::{Fail, Take};
use bloomery_gpu::checkpoint::saved::{FrontEnd, LaneCopy, Pending as Saving, SaveCost, SeqView};
use bloomery_gpu::checkpoint::staging::NoRoom;
use bloomery_gpu::model::{SlotRows, slots_a_pass};
use bloomery_levers::Levers;
use gguf::Split;
use model::placement::workstation::{self, DeviceId, HostRead};
use model::placement::{Device, Machine, ModelTensors, Plan, Role, ctx_ask};
use runtime::prompt::CallEnd;
use serve::event::Tier;
use serve::media::{MediaFeed, SharedMediaModel};
use serve::{
    Ahead, CacheNote, DeviceProps, Drafted, Engine, EngineError, EngineProps, FATAL_LINGER, Flight,
    HostReads, Landed, ModelProps, Pending, PlacementProps, RefusedGrowth, ResidencyReset, RoomAsk,
    Saved, SavedState, ServeError, Server, ServerConfig, SharedPrefix, SlotConfig, StateError,
    Tokenizer, Waits,
};

use crate::GateError;
use crate::generate::{FloorShort, holds_no_ctx, short_in};
use crate::record::Record;
use crate::side_seat::SideEngine;

pub use serve::sampling::{sampler_factory, sampler_params};
pub use serve::vocab::{ChatSurface, TemplateFile, Vocab};

/// The flag that names the directory the slot actions answer from ([`SeatFlags::parse`]).
const SLOT_SAVE_FLAG: &str = "--slot-save-path";

/// The flags that name an embedding model in this build: the side seat's, which the hub's
/// feature carries ([`crate::side_seat::NAMING`]); a build without it takes none.
#[cfg(feature = "hf")]
const SIDE_MODEL_FLAGS: &[&str] = crate::side_seat::NAMING;
#[cfg(not(feature = "hf"))]
const SIDE_MODEL_FLAGS: &[&str] = &[];

/// What a seat's command line starts the optional parts with: the embedding model by
/// `--embd-model` or `--embd-hf` and the slot actions' directory by `--slot-save-path`, which the
/// server's 501 answers for an absent part name.
pub const STARTS: serve::flag::Starts = serve::flag::Starts {
    side_model: SIDE_MODEL_FLAGS,
    slot_save: Some(SLOT_SAVE_FLAG),
};

/// What a seat's server binds with, past its engine.
pub struct Listen<'a> {
    pub host: &'a str,
    pub port: u16,
    /// `model` in responses and the `/v1/models` id.
    pub alias: String,
    /// The model file, `/props`' `model_path`.
    pub path: &'a Path,
    pub template: String,
    /// The family's request preparation; `None` renders the request as the
    /// template reads it.
    pub preparation: Option<serve::ChatPreparation>,
    /// `--slot-save-path`; `None` refuses every slot action.
    pub slot_save_path: Option<PathBuf>,
    pub api_keys: serve::flag::ApiKeys,
    /// The slots the engine made at its open, which the server steps together.
    pub parallel: usize,
    pub queue_depth: Option<usize>,
    /// Whether a request that follows a program feeds each run of ids the program fixes as one
    /// prompt call (`Levers::schema_jump`).
    pub schema_jump: bool,
    /// Whether a long prompt that starts beside a slot that is generating or reading one runs as
    /// several calls, where the seat names a cut (`Levers::prompt_yield`).
    pub prompt_yield: bool,
    /// The embedding model the server holds beside the engine (`--embd-model`), which its
    /// embeddings routes answer from; `None` answers them with a 501.
    pub side: Option<SideEngine>,
    /// Default output-language script filter (`--output-lang`), `None` when disabled.
    pub script_filter: Option<serve::script::ScriptFilter>,
    /// `--cache-ttl`: how long a cached state may idle before the server drops it
    /// ([`serve::SlotConfig::cache_ttl`]); `None` is never. Every seat gives it from the cache
    /// policy its flags were held against ([`HoldsCache::cache_ttl`]), so a seat that parses the
    /// flag cannot leave it out.
    pub cache_ttl: Option<std::time::Duration>,
    /// Whether a server with `--slot-save-path` keeps its cache across a restart (off by
    /// `--no-keep-cache`, [`serve::cachepolicy::CachePolicy::keeps`]). Every seat gives it from
    /// the cache policy its flags were held against ([`HoldsCache::cache_keep`]), as it gives the
    /// time to live; with no folder it keeps nothing either way.
    pub cache_keep: bool,
}

/// The server over a seat's `engine` (a [`SeatEngine`], or any other
/// `serve::Engine` a seat holds — the host seat's `TargetEngine`): the sampler
/// crate's chain, the fatal
/// linger every seat keeps, the seat's own slots as the server's, and the side
/// model beside it. The seat prints its own `listening` record from the bound
/// server and runs it. Every seat passes here once, right before its `ready`: a start by name
/// whose seat made no plan for the pick to wait for ends here by name
/// ([`crate::start::plan_was_made`]).
pub fn bind_server<E: Engine + 'static>(engine: E, l: Listen<'_>) -> Result<Server, GateError> {
    crate::start::plan_was_made()?;
    // The model file's `general.sampling.*` keys are the sampling defaults of every seat: read
    // here once, before the listener, and a key of the wrong type ends the start by name.
    let sampling = serve::SamplingDefaults::of_model_file(l.path)?;
    let slots = slot_config(&l);
    let config = ServerConfig {
        model_alias: l.alias,
        model_path: l.path.display().to_string(),
        chat_template: l.template,
        chat_preparation: l.preparation,
        sampler: Some(sampler_factory()),
        fatal_linger: FATAL_LINGER,
        slot_save_path: l.slot_save_path,
        api_keys: l.api_keys,
    };
    // A start by an agent bound its listener before the fetch ([`crate::start::bind_early`]);
    // the server takes that socket over, so the port never unbinds.
    let server = match crate::start::take_early(l.host, l.port).map_err(ServeError::Io)? {
        Some(listener) => Server::bind_listener(listener, Box::new(engine), config, slots)?,
        None => Server::bind_with((l.host, l.port), Box::new(engine), config, slots)?,
    };
    let server = match crate::start::noted_place() {
        Some(place) => server.with_place(place),
        None => server,
    }
    .with_host_resident(model::placement::load_progress::host_share())
    .with_starts(STARTS)
    .with_cache_keep(l.cache_keep)
    .with_sampling_defaults(sampling);
    let server = match l.script_filter {
        Some(f) => server.with_script_filter(f),
        None => server,
    };
    Ok(match l.side {
        Some(side) => server.with_side(Box::new(side)),
        None => server,
    })
}

/// The server's slots over a seat's [`Listen`]: its count and queue depth, whether a request
/// that follows a program feeds each run of ids the program fixes as one prompt call
/// (`BLOOMERY_SCHEMAJUMP`), whether a long prompt yields to the other slots' decode rounds
/// (`BLOOMERY_PROMPT_YIELD`), and the cache time to live (`--cache-ttl`).
fn slot_config(l: &Listen<'_>) -> SlotConfig {
    SlotConfig {
        parallel: l.parallel,
        queue_depth: l.queue_depth,
        schema_jump: l.schema_jump,
        prompt_yield: l.prompt_yield,
        cache_ttl: l.cache_ttl,
        ..SlotConfig::default()
    }
}

/// What set a seat's slot count, the word its `parallel` line's `from=` names:
/// the one owner of those words, which the gates read as text. A seat holds the
/// type, never the word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotsFrom {
    /// `--parallel` as given.
    Flag,
    /// No `--parallel` beside a set `--ctx`: one slot at the whole context.
    Ctx,
    /// Neither flag: the seat's own default count over its automatic context.
    Default,
    /// A route trace records one sequence's steps, so one slot is served.
    RouteTrace,
    /// The DSpark draft's window is one sequence's, so one slot is served.
    Dspark,
    /// `--parallel auto`: the most slots the plan holds at one request's context.
    Auto,
}

impl SlotsFrom {
    /// The `from=` word.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            SlotsFrom::Flag => "flag",
            SlotsFrom::Ctx => "ctx",
            SlotsFrom::Default => "default",
            SlotsFrom::RouteTrace => "route-trace",
            SlotsFrom::Dspark => "dspark",
            SlotsFrom::Auto => "auto",
        }
    }
}

impl std::fmt::Display for SlotsFrom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.word())
    }
}

/// `--parallel` (`-np`: a count, or `auto`) and `--slot-ctx` (one request's context) as a
/// seat's parse takes them ([`SlotFlags::take`]), read beside `--ctx` once the parse ends
/// ([`SlotFlags::ask`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotFlags {
    parallel: Option<Parallel>,
    slot_ctx: Option<usize>,
}

/// `--parallel`'s value.
#[derive(Clone, Copy, Debug)]
enum Parallel {
    Count(usize),
    Auto,
}

/// What the slot flags ask beside `--ctx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotAsk {
    /// The `--ctx` total the slots split and the `--parallel` count, each `None` where unset:
    /// `--slot-ctx S` asks a total of `S × N` over `--parallel N`, one slot when it names none.
    Given {
        ctx: Option<usize>,
        parallel: Option<usize>,
    },
    /// `--parallel auto`.
    Auto(AutoSlots),
}

/// `--parallel auto`: the most slots, up to `ctx_ask::AUTO_MOST`, whose plan holds one
/// request's context ([`AutoSlots::count`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoSlots {
    /// `--slot-ctx`; unset, the context one slot's default takes.
    pub slot_ctx: Option<usize>,
}

impl AutoSlots {
    /// `--parallel auto`'s count over a seat's plans and the `--ctx-size` total it asks, the one
    /// owner every seat of resident slots calls once it chose its placement and draft at one
    /// slot: the most slots, up to [`ctx_ask::AUTO_MOST`], whose plan holds one request's
    /// context ([`ctx_ask::most_slots`]; `holds` is the seat's plan of `n` slots at a slot's
    /// context, given what its one-slot ask `T` keeps).
    /// `one` is that ask, at `--slot-ctx` or at the seat's default: the context a slot takes, the
    /// rule that set it and `T`. At `--slot-ctx` the total is that times the count, and one slot
    /// short of it serves one, whose ask the seat refuses by name as a set context. Unset, the
    /// count runs at the default's context where that is the target (the model's limit), with no
    /// total, so the default asks the target again over every slot. A default fitted under the
    /// target serves one, as does one short at its floor ([`FloorShort`]), or a `drafted` one
    /// that holds no context ([`holds_no_ctx`]): the default's draft yield answers both, and a
    /// draft that cannot yield keeps the refusal. A refusal of `holds` that the family's `E`
    /// reads as short ([`short_in`]), or one that holds no context ([`holds_no_ctx`]: a host or
    /// arena floor a slot count raises), is a count that does not hold.
    ///
    /// # Errors
    /// `one`'s refusal of any other kind, a refusal of `holds` that is not short, and a total
    /// past `usize`.
    pub fn count<E, T>(
        self,
        drafted: bool,
        one: impl FnOnce(Option<usize>) -> Result<(usize, ctx_ask::Rule, T), GateError>,
        mut holds: impl FnMut(&T, usize, usize) -> Result<bool, GateError>,
    ) -> Result<(usize, Option<usize>), GateError>
    where
        E: ctx_ask::PlanRefusal + std::error::Error + 'static,
    {
        let no_ctx = |e: &GateError| match self.slot_ctx {
            Some(_) => holds_no_ctx::<E>(e),
            None => e.is::<FloorShort>() || drafted && holds_no_ctx::<E>(e),
        };
        let (ctx, kept) = match one(self.slot_ctx) {
            Ok((ctx, ctx_ask::Rule::Set | ctx_ask::Rule::Target, kept)) => (ctx, kept),
            Ok((ctx, _, _)) => {
                eprintln!(
                    "parallel auto slots=1: the default context is fitted below the model limit (ctx={ctx})"
                );
                return Ok((1, None));
            }
            Err(e) if no_ctx(&e) => {
                eprintln!("parallel auto slots=1: one slot does not hold ({e})");
                return Ok((1, self.slot_ctx));
            }
            Err(e) => return Err(e),
        };
        let n = ctx_ask::most_slots(ctx_ask::AUTO_MOST, |n| match holds(&kept, n, ctx) {
            Err(e) if short_in::<E>(&e).is_some() || holds_no_ctx::<E>(&e) => Ok(false),
            held => held,
        })?
        .unwrap_or(1);
        let total = self
            .slot_ctx
            .map(|s| {
                s.checked_mul(n)
                    .ok_or_else(|| format!("--slot-ctx {s} over {n} slots: the total passes usize"))
            })
            .transpose()?;
        Ok((n, total))
    }

    /// `--parallel auto` on a load that serves one sequence (`why`, a seat's fact: a draft or
    /// a tier card that serves one), one line on stderr: one slot at `--slot-ctx`.
    #[must_use]
    pub fn one(self, why: &str) -> (usize, Option<usize>) {
        eprintln!("parallel auto slots=1: {why}");
        (1, self.slot_ctx)
    }
}

/// [`SlotFlags::asked`]: the `--ctx` total (or `--slot-ctx` under auto), the `--parallel`
/// count and `--parallel auto`.
pub type Asked = (Option<usize>, Option<usize>, Option<AutoSlots>);

impl SlotFlags {
    /// Takes `flag` with its value `v` when it is a slot flag (`Ok(true)`); `Ok(false)` leaves
    /// it to the caller.
    pub fn take(&mut self, flag: &str, v: &str) -> Result<bool, GateError> {
        match flag {
            "--parallel" | "-np" if v == "auto" => self.parallel = Some(Parallel::Auto),
            "--parallel" | "-np" => {
                self.parallel = Some(Parallel::Count(serve::flag::number(flag, v)?));
            }
            serve::flag::SLOT_CTX => self.slot_ctx = Some(serve::flag::number(flag, v)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The ask beside `ctx` (`--ctx`, the slots' total). Refused by name: `--parallel 0`,
    /// `--slot-ctx 0`, `--slot-ctx` beside `--ctx`, `--parallel auto` beside `--ctx`, and a
    /// total past `usize`. Notes whether `--slot-ctx` was given for the start's refusals
    /// ([`crate::start::note_slot_ctx`]); each call overwrites the note.
    pub fn ask(self, ctx: Option<usize>) -> Result<SlotAsk, GateError> {
        crate::start::note_slot_ctx(self.slot_ctx.is_some());
        let parallel = match self.parallel {
            Some(Parallel::Count(0)) => return Err(NoSlot.into()),
            Some(Parallel::Count(n)) => Some(n),
            Some(Parallel::Auto) | None => None,
        };
        let auto = matches!(self.parallel, Some(Parallel::Auto));
        match (self.slot_ctx, ctx) {
            (Some(0), _) => Err("--slot-ctx 0: a slot holds no position".into()),
            (Some(s), Some(c)) => Err(format!(
                "--slot-ctx {s} beside --ctx-size {c}: --slot-ctx is one request's context and \
                 --ctx-size the total the slots split; give one of them"
            )
            .into()),
            (None, Some(c)) if auto => Err(format!(
                "--parallel auto beside --ctx-size {c}: auto counts the slots one request's \
                 context leaves room for; give that context as --slot-ctx, not the slots' total"
            )
            .into()),
            (slot_ctx, _) if auto => Ok(SlotAsk::Auto(AutoSlots { slot_ctx })),
            (Some(s), None) => {
                let n = parallel.unwrap_or(1);
                let total = s.checked_mul(n).ok_or_else(|| {
                    format!("--slot-ctx {s} over --parallel {n}: the total passes usize")
                })?;
                Ok(SlotAsk::Given {
                    ctx: Some(total),
                    parallel,
                })
            }
            (None, ctx) => Ok(SlotAsk::Given { ctx, parallel }),
        }
    }

    /// [`SlotFlags::ask`] as a seat keeps it: the `--ctx` total, the `--parallel` count, and
    /// `--parallel auto`, beside which the context is `--slot-ctx` and the count unset: the
    /// one-slot ask the seat chooses its placement and draft at before auto counts the slots
    /// ([`AutoSlots::count`]).
    pub fn asked(self, ctx: Option<usize>) -> Result<Asked, GateError> {
        Ok(match self.ask(ctx)? {
            SlotAsk::Given { ctx, parallel } => (ctx, parallel, None),
            SlotAsk::Auto(auto) => (auto.slot_ctx, None, Some(auto)),
        })
    }
}

/// A slot count of none: a seat's own parse refuses `--parallel 0` before
/// [`slots_of`], which refuses it too, so no call serves a count of no slot.
#[derive(Debug, PartialEq, Eq)]
pub struct NoSlot;

impl std::fmt::Display for NoSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("--parallel 0: the server serves no slot")
    }
}

impl std::error::Error for NoSlot {}

/// The resident sequences a seat serves and what set the count
/// ([`SlotsFrom`]): `parallel` (`--parallel`) as given
/// ([`SlotsFrom::Flag`]); unset beside a set `--ctx`, one slot at the whole
/// context — a `--ctx-size` is what one request gets, as llama-server reads it
/// ([`SlotsFrom::Ctx`]); unset with no context named, the seat's own default
/// (`seat_default`) over its automatic context ([`SlotsFrom::Default`]).
///
/// # Errors
/// [`NoSlot`] when the count comes out as zero.
pub fn slots_of(
    parallel: Option<usize>,
    ctx_set: bool,
    seat_default: usize,
) -> Result<(usize, SlotsFrom), NoSlot> {
    let (slots, from) = match parallel {
        Some(n) => (n, SlotsFrom::Flag),
        None if ctx_set => (1, SlotsFrom::Ctx),
        None => (seat_default, SlotsFrom::Default),
    };
    if slots == 0 {
        return Err(NoSlot);
    }
    Ok((slots, from))
}

/// The slots a seat serves and what set the count (`from`, as [`slots_of`]
/// returns it); a set `--ctx` with no
/// `--parallel` prints the one line that says the flag is one request's
/// context ([`one_request_line`]). Under `--parallel auto` (`auto`) it is one
/// slot at `ctx`, the one-slot ask the seat counts the slots from
/// ([`AutoSlots::count`], [`SlotsFrom::Auto`]).
pub fn slots_given(
    parallel: Option<usize>,
    ctx: Option<usize>,
    auto: bool,
    default: usize,
) -> Result<(usize, SlotsFrom), GateError> {
    if auto {
        return Ok((1, SlotsFrom::Auto));
    }
    let (slots, from) = slots_of(parallel, ctx.is_some(), default)?;
    if from == SlotsFrom::Ctx {
        eprintln!(
            "{}",
            one_request_line(ctx.unwrap_or_default(), crate::start::slot_ctx_noted())
        );
    }
    Ok((slots, from))
}

/// The line a count of one from a set context ([`SlotsFrom::Ctx`]) prints, naming the context
/// flag the slot parser read (`per_slot`, as [`crate::start::slot_ctx_noted`] keeps it): N slots
/// split a `--ctx-size` total, and each takes a whole `--slot-ctx`.
#[must_use]
pub fn one_request_line(ctx: usize, per_slot: bool) -> String {
    if per_slot {
        format!(
            "--slot-ctx {ctx} is one request's context; add --parallel N to serve N requests at \
             once (each takes it)"
        )
    } else {
        format!(
            "--ctx-size {ctx} is one request's context; add --parallel N to serve N requests at \
             once (they split it)"
        )
    }
}

/// Checks that an explicit context leaves at least one position in each requested slot.
/// An unset slot count can serve one slot, and an unset context is sized by the plan.
pub fn check_slot_ctx(ctx: Option<usize>, parallel: Option<usize>) -> Result<(), GateError> {
    if let Some(total) = ctx {
        model::placement::slots::split_ctx(
            u64::try_from(total)?,
            u64::try_from(parallel.unwrap_or(1))?,
            std::num::NonZeroU64::MIN,
        )
        .map_err(|e| {
            format!(
                "--ctx-size {total} --parallel {}: {e}",
                parallel.unwrap_or(1)
            )
        })?;
    }
    Ok(())
}

/// A serving seat's `--place` word, the one reader of the placement grammar:
/// [`Place::parse`](crate::generate::Place::parse) (`a`, `gate`, `bp`, `tp`, or a card
/// list `<stage>[+<tier>…]` of card names and device ordinals). `serves` is the
/// `(body, tiers)` of a body that serves a fixed count of expert tier cards: a
/// list of more is refused by name here, before any plan. `None` leaves the
/// count to the seat's plan, which refuses a tier its body cannot serve.
pub fn place_word(
    v: &str,
    serves: Option<(&str, usize)>,
) -> Result<crate::generate::Place, GateError> {
    let place = crate::generate::Place::parse(v)?;
    if let Some((body, tiers)) = serves {
        place.serves(body, tiers)?;
    }
    Ok(place)
}

/// The address a serving seat listens on unless `--host` and `--port` say another: the one
/// owner of the default, which the start's early listener ([`crate::start::bind_early`]) shares.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// See [`DEFAULT_HOST`].
pub const DEFAULT_PORT: u16 = 8080;

/// The flags every serving seat takes beside its own: the listener (`--host`,
/// `--port`, `--queue-depth`), the keys (`--api-key`, `--api-key-file`), the
/// context (`--ctx`, under every spelling `serve::flag::CTX` lists), the
/// placement word (`--place`, read by [`place_word`]), the alias, the chat
/// template file, the slot actions' directory (`--slot-save-path`),
/// `--parallel` (and `-np`) with `--slot-ctx` ([`SlotFlags`]), and `--plan`.
pub struct SeatFlags {
    pub host: String,
    pub port: u16,
    pub ctx: Option<usize>,
    pub place: Option<crate::generate::Place>,
    pub alias: Option<String>,
    /// `--chat-template-file`, replacing the file's own template.
    pub template_file: TemplateFile,
    /// `--plan`: the records before the load, then exit.
    pub plan_only: bool,
    pub parallel: Option<usize>,
    /// `--parallel auto` ([`SlotFlags::asked`]): `parallel` is unset beside it and `ctx` is
    /// `--slot-ctx`.
    pub auto: Option<AutoSlots>,
    pub queue_depth: Option<usize>,
    /// `--api-key`/`--api-key-file`: the keys every request is checked
    /// against ([`serve::flag::ApiKeys`]).
    pub api_keys: serve::flag::ApiKeys,
    /// `--slot-save-path`: the directory the slot actions answer from; `None`
    /// refuses every one.
    pub slot_save_path: Option<PathBuf>,
    /// `--output-lang`, `--output-lang-bias`, `--output-lang-scope`: default script filter.
    pub script_filter: Option<serve::script::ScriptFilter>,
    /// The cache options (`--cache-ram`, `--cache-ttl`, `--kv-floor`, `--kv-giveback`,
    /// `--checkpoint-budget`: [`serve::cachepolicy::CachePolicy`]), held against what the seat
    /// attaches before `parse` returns; `--checkpoint-budget` is fixed for the process there.
    pub cache: serve::cachepolicy::CachePolicy,
}

/// What a seat's checked arguments hold of the cache options: the policy its flags were parsed
/// into and held against the seat ([`SeatFlags::parse`], [`hold_cache`]). The one way a seat's
/// parse reaches its server's slots: [`HoldsCache::cache_ttl`] is what `--cache-ttl` asks, and a
/// seat gives it to its [`Listen`] and to the walk of the seats' flags alike.
pub trait HoldsCache {
    /// The cache options the seat's flags gave.
    fn cache(&self) -> &serve::cachepolicy::CachePolicy;

    /// The expiry `--cache-ttl` gave, `None` for never (unset or 0): what the seat's slots start
    /// with ([`Listen::cache_ttl`]).
    fn cache_ttl(&self) -> Option<std::time::Duration> {
        self.cache().ttl()
    }

    /// Whether the seat's server keeps its cache across a restart: `false` under
    /// `--no-keep-cache` ([`Listen::cache_keep`]).
    fn cache_keep(&self) -> bool {
        self.cache().keeps()
    }
}

impl HoldsCache for SeatFlags {
    fn cache(&self) -> &serve::cachepolicy::CachePolicy {
        &self.cache
    }
}

/// A seat that holds its common flags beside its own (`(SeatFlags, S::Flags)`, `(Args, Option<Place>)`)
/// holds the cache policy of its first.
impl<A: HoldsCache, B> HoldsCache for (A, B) {
    fn cache(&self) -> &serve::cachepolicy::CachePolicy {
        self.0.cache()
    }
}

/// What the seat `seat` (the word after `--model` in its usage) attaches of the owners the cache
/// flags stand on, from the support table's rows of the families the seat serves
/// ([`crate::llama_place::support_of`]: `ds41` is `deepseek41`'s, `kimik3` is `kimi-k3`'s); a seat
/// with no row attaches none. The prompt cache is the table's `prompt_cache` cell, and `took_ram`
/// is whether the seat's own flags took `--cache-ram`, which it does where it keeps one: a cell
/// that says attached beside a parser that took no flag is `missing`, so the flag is refused
/// rather than taken and ignored (`serve_seats`' cache-flag test names the disagreement).
pub fn cache_owns(seat: &str, took_ram: bool) -> serve::cachepolicy::Owns {
    use crate::llama_place::{support_any, support_of};
    use model::placement::support::Owner;
    use serve::cachepolicy::{Has, Owns};
    Owns {
        prompt_cache: match has_of(support_of(seat, Owner::PromptCache)) {
            Has::Yes if !took_ram => Has::Missing,
            held => held,
        },
        ctx_floor: has_of(support_of(seat, Owner::CtxFloor)),
        kv_giveback: has_of(support_of(seat, Owner::Giveback)),
        // A seat that serves several families takes `--checkpoint-budget` when one attaches
        // checkpoints; its open holds the file's own ([`hold_family`]).
        checkpoint: has_of(support_any(seat, Owner::Checkpoint)),
    }
}

/// A support cell as the cache policy reads it.
fn has_of(cell: crate::llama_place::Support) -> serve::cachepolicy::Has {
    use crate::llama_place::Support;
    use serve::cachepolicy::Has;
    match cell {
        Support::Attached => Has::Yes,
        Support::NotApplicable => Has::Na,
        Support::Missing | Support::NoRow => Has::Missing,
    }
}

/// The seat `seat`'s open, with the file's `family` known: `--checkpoint-budget` on a family of the
/// support table that runs no checkpoint is refused by name. A seat that serves one family has
/// this held at its flags already ([`hold_cache`]); the qwen3 seat serves two with different
/// cells, so the flag waits for the file.
pub fn hold_family(
    seat: &str,
    family: &str,
    cache: &serve::cachepolicy::CachePolicy,
) -> Result<(), GateError> {
    use crate::llama_place::{Support, support_in};
    use model::placement::support::Owner;
    let cell = support_in(family, Owner::Checkpoint);
    if cache.checkpoint_budget().is_some() && cell != Support::Attached {
        return Err(format!(
            "{}: the {seat} seat serves this file as {family}, which runs no checkpoint \
             (docs/support.tsv: checkpoint {})",
            serve::cachepolicy::CHECKPOINT_BUDGET,
            cell.state()
        )
        .into());
    }
    Ok(())
}

/// The cache flags `cache` an own-loop seat's parser took (`f if serve::flag::CACHE.contains(&f) =>
/// cache.add(f, v)?`), held against `seat` as [`SeatFlags::parse`] holds a common one: a flag the
/// seat's support row says it cannot honour is refused by name, and `--checkpoint-budget` (or the
/// variable it stands for) is fixed for the process. `keeps_prompt_cache` is whether the seat
/// reads `--cache-ram` (its saved states live in host RAM). `seat` is the `--model` word, which
/// the support table's rows are looked up by ([`crate::llama_place::SEAT_FAMILIES`]).
pub fn hold_cache(
    seat: &str,
    cache: &serve::cachepolicy::CachePolicy,
    keeps_prompt_cache: bool,
) -> Result<(), GateError> {
    let owns = cache_owns(seat, keeps_prompt_cache);
    cache.refuse(seat, owns)?;
    cache.apply_budget_for(seat, owns)?;
    Ok(())
}

impl SeatFlags {
    /// The flags of `args`. A flag that is not one of the common set goes to
    /// `own` with its value: `Ok(true)` took it, `Ok(false)` is an unknown
    /// argument, refused by name with `usage`. `--help` returns `usage` as
    /// the error; `--ctx 0` and `--parallel 0` are refused by name ([`SlotFlags::asked`]).
    /// The cache flags ([`serve::flag::CACHE`]) are the common set's, held against the seat the
    /// usage names (`--model <seat>`): `--cache-ram` is offered to `own` as well, which takes it
    /// where the seat keeps a prompt cache, and a flag the seat cannot honour is refused by name
    /// ([`serve::cachepolicy::CachePolicy::refuse`]).
    pub fn parse(
        args: &[String],
        usage: &str,
        mut own: impl FnMut(&str, &str) -> Result<bool, GateError>,
    ) -> Result<SeatFlags, GateError> {
        let mut a = SeatFlags {
            host: DEFAULT_HOST.to_owned(),
            port: DEFAULT_PORT,
            ctx: None,
            place: None,
            alias: None,
            template_file: TemplateFile::default(),
            plan_only: false,
            parallel: None,
            auto: None,
            queue_depth: None,
            api_keys: serve::flag::ApiKeys::default(),
            slot_save_path: None,
            script_filter: None,
            cache: serve::cachepolicy::CachePolicy::default(),
        };
        let mut slots = SlotFlags::default();
        let mut script = serve::flag::ScriptFlags::default();
        let mut took_ram = false;
        let mut it = args.iter().map(String::as_str);
        while let Some(flag) = it.next() {
            if flag == "--help" || flag == "-h" {
                return Err(usage.into());
            }
            if flag == "--plan" {
                a.plan_only = true;
                continue;
            }
            // `--no-keep-cache` has no value.
            if a.cache.take_keep(flag) {
                continue;
            }
            // The two image flags that have no value: handed the next argument, `--no-mmproj --plan` would take
            // the `--plan` with it and load.
            if ["--no-mmproj", "--no-mmproj-offload"].contains(&flag) {
                if !own(flag, "")? {
                    return Err(format!("unknown argument {flag}: {usage}").into());
                }
                continue;
            }
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value, or is unknown: {usage}"))?;
            match flag {
                "--host" => a.host = v.to_owned(),
                "--port" => a.port = serve::flag::number(flag, v)?,
                f if serve::flag::CTX.contains(&f) => a.ctx = Some(serve::flag::number(flag, v)?),
                "--place" => a.place = Some(place_word(v, None)?),
                "--alias" => a.alias = Some(v.to_owned()),
                TemplateFile::FLAG => a.template_file.set(v),
                "--queue-depth" => a.queue_depth = Some(serve::flag::number(flag, v)?),
                SLOT_SAVE_FLAG => a.slot_save_path = Some(PathBuf::from(v)),
                f if serve::flag::KEYS.contains(&f) => a.api_keys.add(f, v)?,
                f if serve::flag::SCRIPT.contains(&f) => script.add(f, v)?,
                f if serve::flag::CACHE.contains(&f) => {
                    a.cache.add(f, v)?;
                    // A seat that keeps a prompt cache says so by taking `--cache-ram` as its own;
                    // the figure is `a.cache.ram`, parsed once by the cache flags' owner.
                    if f == serve::cachepolicy::CACHE_RAM {
                        took_ram = own(f, v)?;
                    }
                }
                f if slots.take(f, v)? => {}
                other => {
                    if !own(other, v)? {
                        return Err(format!("unknown argument {other:?}: {usage}").into());
                    }
                }
            }
        }
        (a.ctx, a.parallel, a.auto) = slots.asked(a.ctx)?;
        if a.ctx == Some(0) {
            return Err("--ctx 0: the stores hold no position".into());
        }
        crate::start::check_template(&a.template_file)?;
        a.script_filter = script.finish()?;
        check_slot_ctx(a.ctx, a.parallel)?;
        a.cache.hold_keep(a.slot_save_path.is_some())?;
        let seat = serve::cachepolicy::seat_word(usage).unwrap_or("this");
        hold_cache(seat, &a.cache, took_ram)?;
        Ok(a)
    }

    /// The common flags of `args` alone ([`SeatFlags::parse`]) for a seat whose `body` holds one
    /// sequence and serves no expert tier card: `--parallel` above one or `auto`
    /// ([`SeatFlags::one_sequence`]) and a `--place` list with tier cards are refused by name.
    pub fn parse_one_sequence(
        args: &[String],
        usage: &str,
        body: &str,
    ) -> Result<SeatFlags, GateError> {
        let a = SeatFlags::parse(args, usage, |_, _| Ok(false))?;
        a.one_sequence(body)?;
        if let Some(place) = a.place {
            place.serves(body, 0)?;
        }
        Ok(a)
    }

    /// `--parallel` above one or `auto`, refused by name for a seat whose `body` holds one
    /// sequence and no resident slots.
    pub fn one_sequence(&self, body: &str) -> Result<(), GateError> {
        if self.auto.is_some() {
            return Err(format!(
                "--parallel auto: the {body} body holds one sequence and no resident slots; the \
                 seat serves --parallel 1"
            )
            .into());
        }
        match self.parallel.filter(|&n| n > 1) {
            Some(n) => Err(format!(
                "--parallel {n}: the {body} body holds one sequence and no resident slots; the \
                 seat serves --parallel 1"
            )
            .into()),
            None => Ok(()),
        }
    }

    /// [`bind_server`] over `engine` with these flags: the alias the flag
    /// gave or `chat`'s, `chat`'s template, no request preparation, the slot
    /// file path the flag gave, `slots` slots the seat made at its open, the
    /// server settings from `levers`, and the side model beside it.
    pub fn bind(
        self,
        engine: SeatEngine,
        chat: ChatSurface,
        path: &Path,
        slots: usize,
        levers: &Levers,
        side: Option<SideEngine>,
    ) -> Result<Server, GateError> {
        let cache_ttl = self.cache_ttl();
        let cache_keep = self.cache_keep();
        let SeatFlags {
            host,
            port,
            alias,
            api_keys,
            queue_depth,
            slot_save_path,
            script_filter,
            ..
        } = self;
        bind_server(
            engine,
            Listen {
                host: &host,
                port,
                alias: alias.unwrap_or(chat.name),
                path,
                template: chat.template,
                preparation: None,
                slot_save_path,
                api_keys,
                parallel: slots,
                queue_depth,
                schema_jump: levers.schema_jump(),
                prompt_yield: levers.prompt_yield(),
                side,
                script_filter,
                cache_ttl,
                cache_keep,
            },
        )
    }
}

/// The shape a seat's round of several slots runs in, decided once at the
/// open: the busy slots' rows as one pass of the body, or a select and a
/// step (a pass, drafted) a slot in turn ([`step_rows_in_turn`],
/// [`pass_rows_in_turn`]). The one owner of the `parallel` line's `pass=`
/// word; every seat passes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// One pass of the busy rows (or a load of one slot, which runs no round
    /// of several).
    One,
    /// A select and a step a slot.
    Turns,
}

impl Pass {
    /// The shape of a load of `slots` slots whose body runs a round of
    /// several as one pass when `one_pass`; one slot is [`Pass::One`]
    /// whatever the body does.
    pub fn of(slots: usize, one_pass: bool) -> Pass {
        if slots > 1 && !one_pass {
            Pass::Turns
        } else {
            Pass::One
        }
    }

    /// The shape of a load of `slots` slots on body `B`, by what the body
    /// and the load can run, never by the draft's name: one pass of the busy
    /// rows when the load leaves the body its pass of several slots
    /// (`resident`: no expert tier card beside it, the seat's placement
    /// fact) and, under a draft whose window verifies up to `window` rows,
    /// the body verifies several slots' windows together
    /// ([`verifies_slots`]); else [`Pass::Turns`]. `None` is a load that
    /// drafts nothing.
    pub fn of_body<B: SlotRows>(slots: usize, resident: bool, window: Option<usize>) -> Pass {
        Pass::of(
            slots,
            resident && window.is_none_or(|rows| verifies_slots::<B>(rows)),
        )
    }

    /// Whether a round of `slots` slots runs as one pass of the busy rows:
    /// several slots, and the shape [`Pass::One`].
    pub fn together(self, slots: usize) -> bool {
        slots > 1 && self == Pass::One
    }

    /// The `parallel` line's `pass=` word.
    pub fn word(self) -> &'static str {
        match self {
            Pass::One => "one",
            Pass::Turns => "turns",
        }
    }
}

/// Whether body `B` verifies several slots' drafted windows of `rows` rows
/// in one pass (`app::Session::verify_rounds`): it settles a partial keep
/// of a pass's rows at the commit ([`SlotRows::SETTLES_PARTIAL_KEEP`],
/// without which `GpuModel::verify_slots` refuses by name), and its pass
/// holds two such windows ([`slots_a_pass`]). The one owner of the
/// capability every seat's open reads ([`Pass::of_body`]), whatever draft
/// fills the windows.
pub const fn verifies_slots<B: SlotRows>(rows: usize) -> bool {
    B::SETTLES_PARTIAL_KEEP && slots_a_pass::<B>(rows) > 1
}

/// The text of [`parallel_line`].
fn parallel_text(slots: usize, slot_ctx: usize, from: SlotsFrom, pass: Pass) -> String {
    format!(
        "parallel rule=slots slots={slots} slot_ctx={slot_ctx} total={} from={from} pass={}",
        slots * slot_ctx,
        pass.word()
    )
}

/// The `parallel` line a seat prints before its load: the slots, a slot's
/// context, the total, what set the count (`from`), and the shape of a round
/// of several slots (`pass`).
pub fn parallel_line(slots: usize, slot_ctx: usize, from: SlotsFrom, pass: Pass) {
    eprint_noted(&parallel_text(slots, slot_ctx, from, pass));
}

/// A seat's start line that is no [`crate::record::Record`] (the
/// `parallel`, `cache` and Qwen3.8 `load` lines) on stderr as it is, and to
/// the start screen (`serve::screen::note`), which keeps it only when armed.
pub fn eprint_noted(line: &str) {
    eprintln!("{line}");
    serve::screen::note(line);
}

/// Arms the start screen (`serve::screen`) when `on` (the seat's
/// `BLOOMERY_SCREEN`) and stderr is a terminal, and then hands it every
/// record line the seat prints; a seat calls it right after its levers and
/// records are registered, and the server draws the screen once it listens.
pub fn arm_screen(on: bool) {
    if serve::screen::arm(on) {
        crate::record::tee(serve::screen::note);
    }
}

/// A plain path has no drafted window whose width could be configured.
pub fn refuse_plain_width(
    levers: &bloomery_levers::Levers,
    why: Option<impl std::fmt::Display>,
) -> Result<(), GateError> {
    if let Some(why) = why
        && levers.mtp_width().is_some()
    {
        return Err(format!(
            "BLOOMERY_MTP_WIDTH picks the width a drafted window verifies; the server drafts nothing ({why})"
        ).into());
    }
    Ok(())
}

/// The arguments and optional lever reading shared by a seat's preflight and actual start, with
/// the lines of the levers set but not applied, which only the start prints ([`Self::run`]).
pub struct CheckedSeat<T> {
    args: T,
    levers: Option<bloomery_levers::Levers>,
    unapplied: Vec<String>,
}

impl<T> CheckedSeat<T> {
    /// The start's arguments and levers, once it prints the lines of the levers it does not apply.
    pub fn run(self) -> (T, bloomery_levers::Levers) {
        for line in &self.unapplied {
            eprintln!("{line}");
        }
        (self.args, self.levers.expect("the run reads its levers"))
    }
}

impl<T: HoldsCache> CheckedSeat<T> {
    /// The cache time to live the checked flags ask ([`HoldsCache::cache_ttl`]): what the seat's
    /// slots start with, read before the model is fetched.
    pub fn cache_ttl(&self) -> Option<std::time::Duration> {
        self.args.cache_ttl()
    }

    /// Whether the checked flags keep the cache across a restart ([`HoldsCache::cache_keep`]):
    /// what the seat's server starts with, read before the model is fetched.
    pub fn cache_keep(&self) -> bool {
        self.args.cache_keep()
    }
}

/// Reads a seat's levers, unless placement still has to supply them, and checks its arguments
/// through the same parser and model-independent rules its run uses. A check before the fetch
/// drops the result, so it prints no line for a lever another seat may apply.
pub fn check_seat<T>(
    acts_on: Option<&[&str]>,
    args: &[String],
    parse: impl FnOnce(&[String], Option<&bloomery_levers::Levers>) -> Result<T, GateError>,
) -> Result<CheckedSeat<T>, GateError> {
    let (levers, unapplied) = acts_on
        .map(|acts_on| {
            bloomery_levers::at_main_held(acts_on, |flag| {
                crate::llama_launch::serve_option(args, flag)
            })
        })
        .transpose()?
        .unzip();
    let parsed = parse(args, levers.as_ref())?;
    Ok(CheckedSeat {
        args: parsed,
        levers,
        unapplied: unapplied.unwrap_or_default(),
    })
}

/// `/props`' placement of `plan` on `machine`: its cards by nvidia-smi
/// index. A placement that cannot be named prints one line under `name` and
/// is left out.
pub fn placement_of(name: &str, machine: &Machine, plan: &Plan<'_>) -> Option<PlacementProps> {
    placement_and_tiers(name, plan, CardNames::start(machine)).0
}

/// A value computed on a helper thread that floats off any one-cpu mask its spawner holds
/// ([`threads::helper::spawn_helper`]), beside the work its starter does meanwhile.
pub struct Helper<T> {
    name: &'static str,
    thread: JoinHandle<()>,
    value: Receiver<T>,
}

impl<T: Send + 'static> Helper<T> {
    /// Starts `body` on a thread named `name`.
    pub fn start(
        name: &'static str,
        body: impl FnOnce() -> T + Send + 'static,
    ) -> Result<Helper<T>, String> {
        let (tx, value) = mpsc::sync_channel(1);
        let (thread, _) =
            threads::helper::spawn_helper(name, threads::helper::Placement::Float, move || {
                let _ = tx.send(body());
            })
            .map_err(|e| format!("starting the {name} thread: {e}"))?;
        Ok(Helper {
            name,
            thread,
            value,
        })
    }

    /// What `body` returned; a thread that panicked is named.
    pub fn wait(self) -> Result<T, String> {
        let value = self
            .value
            .recv()
            .map_err(|_| format!("the {} thread panicked", self.name))?;
        let _ = self.thread.join();
        Ok(value)
    }
}

/// The nvidia-smi names of a machine's cards, the stage cards then the expert tier cards
/// (`GPU<n>`, [`nvidia_smi_index`]), read on a thread of their own: the reading needs the cards
/// and not the plan, so a seat starts it before the plan and waits for it after.
pub struct CardNames(Result<Helper<Result<Vec<String>, String>>, String>);

impl CardNames {
    /// Starts reading the names of `machine`'s cards.
    #[must_use]
    pub fn start(machine: &Machine) -> CardNames {
        let cards: Vec<(String, Option<DeviceId>)> = machine
            .all_cards()
            .map(|c| (c.name.clone(), c.device))
            .collect();
        CardNames(Helper::start("card-names", move || {
            cards
                .iter()
                .map(|(name, device)| nvidia_smi_index(name, *device).map(|i| format!("GPU{i}")))
                .collect()
        }))
    }

    /// The names, or why they could not be read.
    pub fn wait(self) -> Result<Vec<String>, String> {
        self.0.and_then(Helper::wait)?
    }
}

/// [`placement_of`] and the tiers of the same plan ([`plan_tiers`]), by one reading of the card
/// names. A placement that cannot be named prints one line under `name` and leaves both out.
pub fn placement_and_tiers(
    name: &str,
    plan: &Plan<'_>,
    names: CardNames,
) -> (Option<PlacementProps>, Option<Vec<Tier>>) {
    let named = names
        .wait()
        .and_then(|g| Ok((placement_props(plan, &g)?, plan_tiers(plan, &g)?)));
    match named {
        Ok((placement, tiers)) => (Some(placement), Some(tiers)),
        Err(e) => {
            eprintln!("{name}: /props and the plan's tiers leave the placement out: {e}");
            (None, None)
        }
    }
}

/// One card of a plan as its tier says it.
pub struct CardFacts {
    /// The card's name as `/props` names it (`GPU<n>`).
    pub device: String,
    /// The weights the load places on it: its dense bytes and its routed experts'.
    pub bytes: u64,
    /// Its KV cache.
    pub kv: u64,
    /// The routed experts it holds, summed over layers.
    pub experts: u64,
}

/// The host's side of a plan as its tiers say it.
pub struct HostFacts {
    /// The weights resident on the host: its routed experts' and the tables the plan leaves
    /// there (the token embedding of a load that gathers its rows on the host).
    pub bytes: u64,
    /// The routed experts the host leg serves, summed over layers, those paged from the NVMe
    /// tier among them.
    pub experts: u64,
    /// The routed-expert bytes the host leg reads from the NVMe tier.
    pub paged: u64,
}

/// The tiers of a plan, as the `plan` event and a planned pick say them: a `card` per stage card
/// and a `tier-card` per expert tier card, in the plan's order, each with its device, weight bytes,
/// KV bytes and experts; a `host` tier where the host holds weights, its experts stated only when
/// none of them lie on the NVMe tier (the plan counts the two together); an `nvme` tier where the
/// host leg pages experts, with the bytes alone. A split the plan does not make is not stated.
#[must_use]
pub fn tiers_of(cards: &[CardFacts], stages: usize, host: &HostFacts) -> Vec<Tier> {
    let mut tiers: Vec<Tier> = cards
        .iter()
        .enumerate()
        .map(|(i, c)| Tier {
            tier: if i < stages { "card" } else { "tier-card" },
            device: Some(c.device.clone()),
            bytes: Some(c.bytes),
            kv: Some(c.kv),
            experts: Some(c.experts),
        })
        .collect();
    if host.bytes > 0 {
        tiers.push(Tier {
            tier: "host",
            device: None,
            bytes: Some(host.bytes),
            kv: None,
            experts: (host.paged == 0).then_some(host.experts),
        });
    }
    if host.paged > 0 {
        tiers.push(Tier {
            tier: "nvme",
            device: None,
            bytes: Some(host.paged),
            kv: None,
            experts: None,
        });
    }
    tiers
}

/// [`tiers_of`] of `plan`, its cards named `gpus` ([`CardNames`]): the totals `/props` sums its
/// placement from ([`placement_props`]), so a card tier's `bytes` and `kv` are the placement's
/// card bytes and `vram_kv_bytes`. The plan's host tables are the host's `bytes`: a load that
/// uploads its token embedding plans over a card that counts it (`Card::token_embedding`), so
/// there the table is the card's.
pub fn plan_tiers(plan: &Plan<'_>, gpus: &[String]) -> Result<Vec<Tier>, String> {
    if gpus.len() != plan.cards.len() {
        return Err(format!(
            "{} card names for a plan of {} cards",
            gpus.len(),
            plan.cards.len()
        ));
    }
    let cards: Vec<CardFacts> = plan
        .cards
        .iter()
        .zip(gpus)
        .map(|(c, gpu)| CardFacts {
            device: gpu.clone(),
            bytes: c.dense_bytes + c.expert_bytes,
            kv: c.kv_bytes,
            experts: c.experts,
        })
        .collect();
    let host = HostFacts {
        bytes: plan.host.expert_bytes + plan.host.table_bytes,
        experts: plan.host.experts,
        paged: plan.host.nvme_expert_bytes,
    };
    Ok(tiers_of(&cards, plan.machine.cards.len(), &host))
}

/// The `cache reuse` record of a request that shared `common` ids with the slot, asked to keep
/// `ask` and was kept `kept` of, the slot holding `held`: with `past` (how far past the kept
/// checkpoint the stores were written) where the engine says it.
pub fn reuse_record(
    (common, ask, kept, held): (usize, usize, usize, usize),
    past: Option<usize>,
    reason: Option<&str>,
) -> Record {
    let r = Record::new(&crate::record::CACHE_REUSE)
        .u("common", common)
        .u("ask", ask)
        .u("kept", kept)
        .u("held", held);
    let r = match past {
        Some(p) => r.u("past", p),
        None => r,
    };
    r.w("reason", reason.unwrap_or("unstated"))
}

/// A seat's [`Seat::note`]: a prefix kept less of than shared is a `cache
/// reuse` record; every other note prints as `name`'s line.
pub fn note_line(name: &str, note: &CacheNote) {
    if let CacheNote::Reuse {
        common,
        ask,
        kept,
        held,
        past,
        reason,
    } = note
    {
        reuse_record((*common, *ask, *kept, *held), *past, reason.as_deref()).eprint();
        return;
    }
    eprintln!("{name}: {note}");
}

/// The class toktape files a placement role's bytes under: the buckets of its
/// GGUF classifier, which puts the router and the shared expert with the
/// routed experts and every engram tensor with the n-gram tables.
fn class_of(role: Role) -> &'static str {
    match role {
        Role::Attention | Role::IndexPool | Role::LatentHeads | Role::DampGate => "attention",
        Role::Router | Role::HashTable | Role::SharedExpert | Role::RoutedExperts => "experts",
        Role::FfnNorm | Role::DenseFfn => "ffn",
        Role::EngramDense | Role::EngramGain | Role::EngramTable | Role::EngramHash => "ngram",
        Role::TokenEmbedding => "embeddings",
        Role::Head => "output",
        Role::HyperConnection | Role::HyperBottleneck | Role::Unread | Role::Unused => "other",
    }
}

/// A stage's layers as `first-last`.
fn layer_range(layers: &Range<usize>) -> String {
    match layers.end.checked_sub(1) {
        Some(last) if last >= layers.start => format!("{}-{last}", layers.start),
        _ => "none".to_owned(),
    }
}

/// What a cache file made by a seat of `family` belongs to ([`serve::cachefile::Identity`]): the model's
/// shards by their sampled digest (a few MiB read), the quantization, vocabulary and slot context the
/// seat serves, and `state_format`, the name of the byte form its cached states are written in. The
/// engine's own check of the bytes ([`Seat::read_saved`]) is the authority on a state; this is what the
/// server compares before it reads one. No image encoder is named: an entry with images is refused by
/// name on these seats.
///
/// # Errors
/// A shard that cannot be read.
pub fn cache_identity(
    family: &str,
    shards: &[std::path::PathBuf],
    model: &ModelProps,
    (n_vocab, ctx): (u64, u64),
    state_format: &str,
) -> Result<serve::cachefile::Identity, GateError> {
    let d = serve::cachefile::model_digest(shards).map_err(|e| e.to_string())?;
    Ok(serve::cachefile::Identity {
        family: family.to_owned(),
        arch: model.arch.clone().unwrap_or_default(),
        quant: model.quant.clone().unwrap_or_default(),
        n_vocab,
        digest: d.digest,
        shards: d.shard_bytes,
        ctx,
        ctx_grows: false,
        encoder: None,
        state_format: state_format.to_owned(),
    })
}

/// `/props`' `engine.model` of the file `split`, whose tensors its
/// architecture classified as `model`: the architecture, the type that holds
/// the most bytes of the tensors a step reads (the row-gathered tables — the
/// token embedding and the engram tables — and the never-read tensors left
/// out), the bytes of every shard on disk, the layer and expert counts, and the
/// training context. A fact the header does not state is left out.
pub fn model_props(split: &Split, model: &ModelTensors) -> ModelProps {
    let mut by_type: BTreeMap<&'static str, u64> = BTreeMap::new();
    for t in &model.tensors {
        let gathered_or_unread = matches!(
            t.role,
            Role::TokenEmbedding
                | Role::EngramTable
                | Role::EngramHash
                | Role::Unread
                | Role::Unused
        );
        if let (false, Some(name)) = (gathered_or_unread, t.ty.name()) {
            *by_type.entry(name).or_default() += t.file_bytes;
        }
    }
    let quant = by_type
        .iter()
        .max_by_key(|&(_, &bytes)| bytes)
        .map(|(&name, _)| name.to_owned());
    let bytes = (0..split.shard_count())
        .map(|i| {
            split
                .shard_path(i)
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
        })
        .sum();
    let trust = model::arch::spec(split)
        .ok()
        .map(|read| read.trust.as_str().to_owned());
    ModelProps {
        format: Some("gguf".to_owned()),
        arch: split.architecture().map(str::to_owned),
        quant,
        bytes,
        files: u64::try_from(split.shard_count()).ok(),
        n_layers: u64::try_from(model.layers).ok(),
        n_experts: Some(model.experts),
        n_experts_used: Some(model.experts_used),
        ctx_train: split.arch_get_u64("context_length"),
        trust,
    }
}

/// `/props`' `engine.placement` of `plan`, the plan the engine loads by: per
/// card of the machine — the stage cards, then the expert tier cards — named
/// `gpus[c]` (`GPU<n>`, see [`nvidia_smi_index`]), the resident bytes of its
/// segments by class and a stage card's layers (a tier card runs none, and
/// its row has no `layers`); then the host's (`CPU`) the same way; and the
/// cards' KV bytes, cache and shadow. Only the plan's own rows are summed, so
/// a card's classes add up to its `dense_bytes + expert_bytes` and the host's
/// to its `expert_bytes + table_bytes`: a load that uploads its token embedding plans over a
/// card that counts it (`Card::token_embedding`), so the table is in that card's classes. The
/// NVMe tier holds no resident bytes and is no device here.
pub fn placement_props(plan: &Plan<'_>, gpus: &[String]) -> Result<PlacementProps, String> {
    let machine: Vec<_> = plan.machine.all_cards().collect();
    if gpus.len() != plan.cards.len() || machine.len() != plan.cards.len() {
        return Err(format!(
            "{} card names for a plan of {} cards on a machine of {}",
            gpus.len(),
            plan.cards.len(),
            machine.len()
        ));
    }
    let mut cards = vec![BTreeMap::<String, u64>::new(); plan.cards.len()];
    let mut host = BTreeMap::<String, u64>::new();
    for r in &plan.rows {
        let t = plan
            .model
            .tensors
            .get(r.tensor)
            .ok_or_else(|| format!("a plan row names tensor {}, past the model", r.tensor))?;
        for seg in &r.segments {
            let device = match seg.device {
                Device::Card(c) => cards.get_mut(c),
                Device::Host => Some(&mut host),
                Device::Nvme | Device::Unused => None,
            };
            if let Some(classes) = device {
                *classes.entry(class_of(t.role).to_owned()).or_default() += seg.resident_bytes;
            }
        }
    }
    let stages = plan.machine.cards.len();
    let mut devices: Vec<DeviceProps> = cards
        .into_iter()
        .zip(gpus)
        .zip(machine)
        .enumerate()
        .map(|(i, ((class_bytes, gpu), card))| DeviceProps {
            device: gpu.clone(),
            class_bytes,
            layers: (i < stages).then(|| layer_range(&card.layers)),
        })
        .collect();
    devices.push(DeviceProps {
        device: "CPU".to_owned(),
        class_bytes: host,
        layers: None,
    });
    Ok(PlacementProps {
        devices,
        vram_kv_bytes: Some(plan.cards.iter().map(|c| c.kv_bytes).sum()),
    })
}

/// The nvidia-smi index of the card a plan's card `name` (resolved to
/// `device` when the plan was, else found by `name`) opens on: the one
/// visible device of this process's census, matched to nvidia-smi's list by
/// its PCI bus id ([`workstation::listed_index`]).
/// Two cards of one name are two buses, so each plan card names its own
/// index; a card not in view, or a bus nvidia-smi does not list once, is an
/// error that says what was listed.
pub fn nvidia_smi_index(name: &str, device: Option<DeviceId>) -> Result<u32, String> {
    let census = bloomery_gpu::census().map_err(|e| format!("the device census: {e}"))?;
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi: {}", out.status));
    }
    workstation::listed_index(name, device, &census, &String::from_utf8_lossy(&out.stdout))
}

/// The most the prompt cache takes by default: llama-server's `--cache-ram`
/// default.
pub const CACHE_RAM_CAP: u64 = 8192 << 20;

/// The prompt cache's budget of a seat whose saved states live in host RAM
/// beside a load's host set (llama-server's `--cache-ram`, in MiB; 0 turns
/// it off), and its terms: set, as given; else the lesser of
/// [`CACHE_RAM_CAP`] and half of what the host's available bytes —
/// `MemAvailable`, or the smaller room under a cgroup v2 limit
/// (`workstation::host_available_read`) — leave past the plan's host need
/// and the residency's churn pool, the need holding the NVMe expert tier's
/// arena ([`CacheRam::of_tier`]) and the checkpoints the load's sequences
/// pin (`residency38::reserve_checkpoints`, the machine's host reserve), 0
/// when nothing is left — a zero the line's `why` names ([`CacheRam::why`]),
/// since a load with no prompt cache still serves correctly, every state
/// recomputed. A plan the NVMe expert tier split defaults to 0 too: the
/// split fills the room past the tier's floor with its arena and the host
/// experts it keeps, so what the reading leaves past the need is the split's
/// rounding or the reading's drift, never room the plan left. A default too
/// small for one saved state is 0 ([`CacheRam::holding`]).
pub struct CacheRam {
    pub ram: u64,
    /// `--cache-ram` given, or the default's terms.
    pub set: bool,
    /// The host's available bytes before the load.
    pub available: u64,
    /// Which reading gave `available` ([`HostRead`]).
    pub reading: HostRead,
    /// The plan's host need.
    pub need: u64,
    /// The residency's churn pool, 0 without one.
    pub pool: u64,
    /// The plan's NVMe expert tier arena, 0 without one: the anonymous
    /// bytes the tier's slots fill beside the plan's own host terms. Inside
    /// `need` already ([`HostNeed::bytes`] counts the arena); kept here for
    /// the line.
    pub tier: u64,
    /// The routed-expert bytes the plan's host leg reads from the NVMe
    /// tier (`HostTotals::nvme_expert_bytes`), 0 on a plan the tier did not
    /// split; above 0 the default budget is 0 (the type's doc).
    pub paged: u64,
    /// The checkpoint bytes the plan counts, those its machine reserves
    /// (`residency38::checkpoints_reserved`) or those its family's inputs
    /// price (`PlanInputs::checkpoints`), 0 for a load that pins none.
    /// Inside `need` already; kept here for the line.
    pub checkpoints: u64,
    /// Why the default budget is 0, named for the line's `why=` term: the
    /// reading left nothing past the need and the pool; the NVMe tier's
    /// split took the room; or the budget was under one saved state. `None`
    /// for a set one (`--cache-ram 0` is the caller's own ask) and for a
    /// budget above 0, except one that holds no session at the context the
    /// load serves ([`CacheRam::short_of`]).
    pub why: Option<String>,
}

impl CacheRam {
    /// The `flag`'s value (`--cache-ram`, `--park-ram`), `mib` MiB, in
    /// bytes; refused by name past u64. The grammar is the cache flags' one owner's
    /// ([`serve::cachepolicy::mib_bytes`]).
    pub fn parse_mib(flag: &str, mib: &str) -> Result<u64, GateError> {
        Ok(serve::cachepolicy::mib_bytes(flag, mib)?)
    }

    /// The budget (the type's doc): `set` in bytes as given, else the
    /// default over `need` and `pool`, `need` holding the `checkpoints` the
    /// plan's machine reserves (`residency38::checkpoints_reserved`) —
    /// [`CacheRam::of_tier`] with no NVMe expert tier.
    pub fn of(
        set: Option<u64>,
        need: u64,
        pool: u64,
        checkpoints: u64,
    ) -> Result<CacheRam, GateError> {
        Self::of_tier(set, need, pool, (0, 0), checkpoints)
    }

    /// [`CacheRam::of`] on a plan the NVMe expert tier split: `(tier,
    /// paged)` its arena's bytes — inside `need` already ([`HostNeed::bytes`]
    /// counts the arena) — and the routed-expert bytes its host leg reads
    /// from the tier. A split plan's default is 0 (the type's doc): the
    /// arena's pages are anonymous, so a cache beside the room the split
    /// filled is the kernel's OOM or swap, not a page it reclaims.
    pub fn of_tier(
        set: Option<u64>,
        need: u64,
        pool: u64,
        (tier, paged): (u64, u64),
        checkpoints: u64,
    ) -> Result<CacheRam, GateError> {
        let (available, reading) = workstation::host_available_read()?;
        Self::at(
            set,
            (available, reading),
            need,
            pool,
            (tier, paged),
            checkpoints,
        )
    }

    /// [`CacheRam::of_tier`] at a host reading already taken: a caller that
    /// reads the budget at several needs (the default context's bound) takes
    /// one reading for all of them. A `need` under the `tier` and
    /// `checkpoints` it holds is refused by name: it is a need read without
    /// the arena or of a machine with no checkpoint reserve, and the budget
    /// would take their bytes.
    pub fn at(
        set: Option<u64>,
        (available, reading): (u64, HostRead),
        need: u64,
        pool: u64,
        (tier, paged): (u64, u64),
        checkpoints: u64,
    ) -> Result<CacheRam, GateError> {
        if tier > need {
            return Err(format!(
                "the prompt cache's need {need} B is under the NVMe tier arena {tier} B it holds: \
                 a need read without the arena (HostNeed::bytes counts it)"
            )
            .into());
        }
        if tier > 0 && paged == 0 {
            return Err(format!(
                "the prompt cache's plan holds an NVMe tier arena of {tier} B and pages no routed \
                 expert: the arena exists only on a plan the tier split"
            )
            .into());
        }
        if checkpoints > need - tier {
            return Err(format!(
                "the prompt cache's need {need} B is under the NVMe tier arena {tier} B and the \
                 checkpoints {checkpoints} B it holds: a need read of a machine with no \
                 checkpoint reserve (residency38::reserve_checkpoints)"
            )
            .into());
        }
        let (ram, why) = match set {
            Some(ram) => (ram, None),
            None if paged > 0 => (
                0,
                Some(format!(
                    "the NVMe tier's split fills the room past its floor: arena {tier} B and the \
                     host experts it keeps inside need {need} B, {paged} B read from the drive; \
                     no prompt cache, every state recomputed"
                )),
            ),
            None => Self::default_of(available, need, pool),
        };
        Ok(CacheRam {
            ram,
            set: set.is_some(),
            available,
            reading,
            need,
            pool,
            tier,
            paged,
            checkpoints,
            why,
        })
    }

    /// This budget, a default under `entry` bytes — the least one state the
    /// seat's cache saves holds (one position, its fixed terms whole) — made
    /// 0 with a `why` naming both: the cache would refuse every state it is
    /// handed (`serve`'s `PromptCache::insert`), so it is off. A set budget
    /// keeps its value: it is the caller's ask, and the seat refuses one too
    /// small by name where its rule reads it.
    #[must_use]
    pub fn holding(self, entry: u64) -> CacheRam {
        if self.set || self.ram == 0 || self.ram >= entry {
            return self;
        }
        CacheRam {
            ram: 0,
            why: Some(format!(
                "the default budget {} B is under one saved state's {entry} B: no prompt cache, \
                 every state recomputed",
                self.ram
            )),
            ..self
        }
    }

    /// This budget, one sequence state of `state` bytes at the `ctx` positions
    /// a slot serves over it: kept, with a `why` naming both. The default
    /// context never falls under the base for the budget's sake, and the cache
    /// refuses a state over its whole budget and keeps the shorter ones it
    /// holds, so a budget that holds no session at the base stays on for the
    /// sessions it holds. A budget of 0 has its own `why`.
    #[must_use]
    pub fn short_of(self, ctx: usize, state: u64) -> CacheRam {
        if self.ram == 0 || self.ram >= state {
            return self;
        }
        CacheRam {
            why: Some(format!(
                "the budget {} B is under one session's state of {state} B at the {ctx} positions \
                 a slot serves: the cache keeps the shorter sessions it holds and refuses the \
                 longer ones",
                self.ram
            )),
            ..self
        }
    }

    /// The default budget ([`CacheRam`]'s doc): half of what `available`
    /// leaves past `need` and `pool`, capped at [`CACHE_RAM_CAP`]. A
    /// leftover of nothing is a named record, not a silent zero: the seat
    /// serves correctly without a prompt cache (every state recomputed), so
    /// the line states the arithmetic that left nothing instead of the load
    /// refusing.
    fn default_of(available: u64, need: u64, pool: u64) -> (u64, Option<String>) {
        let left = i128::from(available) - i128::from(need) - i128::from(pool);
        if left / 2 <= 0 {
            return (
                0,
                Some(format!(
                    "the reading {available} B leaves {left} B past need {need} B + pool {pool} B: \
                     no prompt cache, every state recomputed"
                )),
            );
        }
        (
            u64::try_from(left / 2).map_or(CACHE_RAM_CAP, |h| h.min(CACHE_RAM_CAP)),
            None,
        )
    }

    /// The `cache` line's terms, the seat's own fields to follow: `cache
    /// ram=… rule=set|default available=… read=… need=… pool=… tier=…
    /// paged=… checkpoints=…`, `read` the reading that gave `available`
    /// ([`HostRead::word`]); a default budget of 0 carries `why=…`
    /// ([`CacheRam::why`]).
    #[must_use]
    pub fn line(&self) -> String {
        let line = format!(
            "cache ram={} rule={} available={} read={} need={} pool={} tier={} paged={} \
             checkpoints={}",
            self.ram,
            if self.set { "set" } else { "default" },
            self.available,
            self.reading.word(),
            self.need,
            self.pool,
            self.tier,
            self.paged,
            self.checkpoints
        );
        match &self.why {
            Some(why) => format!("{line} why={why}"),
            None => line,
        }
    }
}

/// The bytes of one chunk of a slot file's pipe (the module doc).
const PIPE_CHUNK: usize = 4 << 20;

/// The chunks a slot file's pipe holds waiting: with the one each thread
/// holds in hand, the host peak past the seat's own copy is
/// `(PIPE_DEPTH + 2) · PIPE_CHUNK`.
const PIPE_DEPTH: usize = 2;

/// What the engine thread is asked to do.
enum Cmd {
    Prefill(Vec<u32>),
    /// [`Seat::prefill_media`]: `ids` with the images they carry, one feed a
    /// span, every span whole inside the call ([`Engine::prefill_media`]'s
    /// contract).
    PrefillMedia(Vec<u32>, Vec<MediaFeed>),
    /// With the engine's logits buffer when the caller wants the row.
    Next {
        last: u32,
        logits: Option<Vec<f32>>,
    },
    /// Deferred readback of the last step's logits into the lent buffer
    /// ([`Seat::logits_into`]).
    LastLogits {
        logits: Option<Vec<f32>>,
    },
    /// A greedy step whose answer the caller feeds back unless it stops
    /// ([`Seat::step_ahead`]): `ahead` when the answer's step may be launched
    /// before it is read back.
    NextAhead {
        last: u32,
        ahead: bool,
    },
    /// `ids` and the step of the last ([`Seat::prefill_row`]), the logits
    /// buffer lent as a `Next`'s.
    NextAfter {
        ids: Vec<u32>,
        logits: Option<Vec<f32>>,
    },
    /// A prompt's last call and the step of its last id
    /// ([`Seat::prefill_next`]), the logits buffer lent as a `Next`'s.
    PrefillNext {
        ids: Vec<u32>,
        logits: Option<Vec<f32>>,
    },
    /// A pass from `last`, its kept tokens into the caller's buffer.
    Pass {
        last: u32,
        out: Vec<u32>,
    },
    /// A sampled pass from `last` ([`Seat::pass_sampled`]): the request's
    /// ids so far and its sampler cross to the thread and back with the
    /// reply, the sampler's state with it.
    PassSampled {
        last: u32,
        history: Vec<u32>,
        sampler: serve::Sampler,
        best: Option<usize>,
        out: Vec<u32>,
    },
    Reset,
    /// Read the seat's give-back total ([`Seat::gave_back_bytes`]): a read of the seat's own
    /// counter, answered ahead of everything the thread tracks between two calls
    /// ([`gave_back_reply`]).
    GaveBack,
    /// Take back the positions from this one on.
    Rollback(u32),
    /// The longest prefix of at most this many positions a rollback keeps
    /// for a reply of at most this many tokens through passes
    /// ([`Seat::keep_for`]), and the rule that kept less.
    Keep(usize, Option<usize>),
    /// Where to cut a prompt call of `first .. end` at `marks`.
    Splits {
        first: usize,
        end: usize,
        marks: Vec<usize>,
    },
    /// The next prompt call's marks ([`Seat::marks`]).
    Marks(Vec<usize>),
    /// Where the prompt of the next prompt call ends ([`Seat::prompt_ends`]).
    PromptEnds(usize),
    /// Where the next part, from `at`, of a prompt call of positions `call` told `marks` ends
    /// ([`Seat::prompt_part`]).
    Part {
        call: Range<usize>,
        at: usize,
        marks: Vec<usize>,
    },
    /// The sequence state, as a value.
    Save,
    SaveSize,
    /// The sequence state, as a value whose copy may still run
    /// ([`Seat::snapshot_begin`]).
    SaveBegin,
    /// What a begun copy cost if it has landed, `None` if it runs
    /// ([`serve::Flight::poll`]), asked on the engine thread.
    SavePoll(Pending),
    /// The wait for a begun copy ([`serve::Flight::wait`]), on the engine
    /// thread.
    SaveWait(Pending),
    /// A cache file entry's state bytes and positions, checked by the seat and held as a
    /// state ([`Seat::read_saved`]); the card is not touched.
    ReadSaved(Vec<u8>, usize),
    /// Replace the sequence state with a saved one.
    Resume(Arc<dyn Saved>),
    /// Replace the sequence state with the first positions of a saved one
    /// ([`Seat::resume_prefix`]).
    ResumePrefix(Arc<dyn Saved>, usize),
    /// What the selected slot can take of this many positions of that slot
    /// ([`Seat::share_keep`]).
    ShareKeep(usize, usize),
    /// Give the selected slot the first positions of that slot, at most this
    /// many ([`Seat::share_prefix`]).
    Share(usize, usize),
    /// The selected slot's state written into the pipe ([`save_into`]).
    SaveState(SyncSender<Vec<u8>>),
    /// The selected slot's state read from the pipe ([`restore_from`]).
    RestoreState(Receiver<Vec<u8>>),
    /// Nothing: the reply carries the position the model stands at.
    Pos,
    /// The residency back to its seed.
    ResidencyReset,
    /// The seat's last command ([`Seat::close`]).
    Close,
    /// Make `slot` the one every later command acts on ([`Seat::select`]).
    Select(usize),
    /// A step of several slots in one command ([`SeatEngine`]'s
    /// `step_slots`): each row's `last` on its own slot, in row order, the
    /// answers and lent rows back with the one reply.
    StepSlots(Vec<SlotStep>),
    /// A drafted pass of several slots in one command ([`SeatEngine`]'s
    /// `advance_slots`): each row's `last` passed on its own slot, in row
    /// order, the kept ids and what each pass drafted back with the one
    /// reply.
    PassSlots(Vec<SlotPassRow>),
    /// What the selected slot's next reset gives back of its memory
    /// ([`Seat::yield_room`]).
    YieldRoom,
    /// Whether what those slots' resets give back covers the call that was
    /// refused ([`Seat::idle_covers`]).
    IdleCovers(RoomAsk, Vec<usize>),
    /// What the prompt call reads of its cache from host memory once those
    /// slots are reset ([`Seat::host_reads`]).
    HostReads(RoomAsk, Vec<usize>),
    /// Whether that slot's passes run one row from here on
    /// ([`Seat::plain_passes`]).
    PlainPasses(usize),
}

/// One row of a [`Cmd::StepSlots`] and of a [`Seat::step_slots`] round: the
/// slot, the id it evaluates, the engine's logits row lent for it
/// (`n_vocab` f32, filled only when the row asked), and the engine's
/// answer, which the seat sets.
pub struct SlotStep {
    pub slot: usize,
    pub last: u32,
    pub logits: Option<Vec<f32>>,
    pub next: u32,
}

/// One row of a [`Cmd::PassSlots`] and of a [`Seat::pass_slots`] round: the
/// slot, the id its pass runs, the caller's buffer of the pass's kept ids,
/// what the pass drafted, which the seat sets, and the draw of a request
/// that draws (`serve::SlotDraw`), whose pass is [`Seat::pass_sampled`]'s.
pub struct SlotPassRow {
    pub slot: usize,
    pub last: u32,
    pub out: Vec<u32>,
    pub drafted: Drafted,
    pub draw: Option<RowDraw>,
}

/// What a sampled row of a [`Cmd::PassSlots`] draws with, crossing to the
/// engine thread and back with the row: the request's history, handed back
/// as it was given, its sampler, its state moved one draw a kept id, and the
/// most of a row's best logits the sampler reads (`serve::SlotDraw`'s
/// `best`) ([`Seat::pass_sampled`]'s).
pub struct RowDraw {
    pub history: Vec<u32>,
    pub sampler: serve::Sampler,
    pub best: Option<usize>,
}

/// What a [`Seat::grow`] makes room for: the call each of its slots runs next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upcoming {
    /// One plain step.
    Step,
    /// One drafted pass ([`Seat::pass`]), at most its rows.
    Pass,
    /// A prompt call of this many rows, the step of its last id one of them,
    /// on the one slot asked for, the selected one.
    Rows(usize),
}

/// What a reply carries besides its result.
enum Extra {
    None,
    /// A `Keep`'s rule, and how far past the kept checkpoint the stores were written
    /// ([`Seat::keep_past`]; asked only when a rule kept less).
    Why(Option<String>, Option<usize>),
    /// A `Splits`' cuts.
    Splits(Vec<usize>),
    /// A `Save`'s state, or its failure with its kind ([`snapshot_of`]).
    Saved(Result<Arc<dyn Saved>, StateError>),
    SaveSize(Result<Option<u64>, StateError>),
    /// A `ReadSaved`'s state, or its failure with its kind ([`read_saved_of`]).
    Read(Result<Arc<dyn Saved>, StateError>),
    /// A `SaveBegin`'s state with its copy in flight, or its failure with its
    /// kind ([`begin_of`]).
    Begun(Result<Pending, StateError>),
    /// A `SavePoll`'s or `SaveWait`'s answer: what the copy cost once it has
    /// landed, `None` while it runs (a wait never answers `None`).
    Polled(Result<Option<Landed>, StateError>),
    /// A `Resume`'s outcome with its kind ([`resume_of`]).
    Resumed(Result<(), StateError>),
    /// A `ResumePrefix`' positions put back, or its failure with its kind
    /// ([`resume_prefix_of`]).
    Prefix(Result<usize, StateError>),
    /// A `Share`'s outcome, or its failure with its kind ([`share_of`]).
    Shared(Result<SharedPrefix, StateError>),
    /// A `SaveState`'s or `RestoreState`'s outcome, its kind as the seat
    /// gave it.
    State(Result<SavedState, StateError>),
    /// A `Pass`'s buffer, holding its kept tokens on success, and what its
    /// draft proposed and kept.
    Pass(Vec<u32>, Drafted),
    /// What a `NextAhead` did besides answering.
    Ahead(Ahead),
    /// A `PassSampled`'s buffer, holding its taken ids on success, what its
    /// draft proposed and kept, and the history and sampler it was sent.
    PassSampled {
        out: Vec<u32>,
        drafted: Drafted,
        history: Vec<u32>,
        sampler: serve::Sampler,
    },
    /// A `ResidencyReset`'s report; `None` for a seat with no residency.
    Residency(Option<ResidencyReset>),
    /// A `GaveBack`'s answer: the seat's give-back total as it stands
    /// ([`Seat::gave_back_bytes`]).
    GaveBack(Option<u64>),
    /// A `StepSlots`' rows, their answers set and their lent rows filled.
    StepSlots(Vec<SlotStep>),
    /// A `PassSlots`' rows, their kept ids and drafted counts set.
    PassSlots(Vec<SlotPassRow>),
    /// A `YieldRoom`'s bytes.
    Yielded(u64),
    /// A `HostReads`' answer.
    HostReads(HostReads),
}

/// Its answer: the argmax of a `Next` (the kept length of a `Keep`), the
/// logits buffer a `Next` was lent (filled unless the result is an error),
/// the position it stands at afterwards (the position it failed at, on an
/// error), and what a `Keep` or `Splits` returns besides. A `Save`,
/// `Resume`, `SaveState` or `RestoreState` answers in its extra alone, with
/// its kind.
struct Reply {
    result: Result<u32, String>,
    /// On an error, the slot whose growth was refused before anything of another slot ran
    /// ([`refused_slot`]), and whether anything of its own did; `None` for every other failure.
    refused: Option<RefusedGrowth>,
    logits: Option<Vec<f32>>,
    pos: usize,
    extra: Extra,
}

/// What the engine thread runs every command on: the model standing at a
/// position, the draft that follows it if one runs, and the body's rules
/// ([`SeatEngine::spawn`] opens it on the thread). A failed call says what
/// failed; the thread adds the command and the position.
pub trait Seat: 'static {
    /// The position the next fed id lands in.
    fn pos(&self) -> usize;
    /// The positions the caches were sized for: `pos` never passes it.
    fn ctx_max(&self) -> usize;
    /// The body's prompt feed of `ids` from `pos` (a batched body's batch, or
    /// one step per id), the draft fed as the call hands its rows over; the
    /// argmax after the last.
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError>;
    /// The body's prompt call of `ids` from `pos` ending as `end` asks
    /// ([`CallEnd`]): the server's one prompt call plan, which
    /// [`Seat::prefill_next`] and the parts before it (`Cmd::Prefill`) read.
    /// The argmax after the last when the call runs the head; an
    /// [`CallEnd::Unread`] call's value is unread. [`CallEnd::Close`] is asked
    /// only by a seat's own [`Seat::prefill_next`] whose body folds the last
    /// id. The default is [`Seat::prefill`], its head run whatever the end: a seat
    /// whose body runs a prompt call with no head overrides it.
    fn prompt_call(&mut self, ids: &[u32], end: CallEnd) -> Result<u32, GateError> {
        let _ = end;
        self.prefill(ids)
    }
    /// [`Seat::prefill`] where the slice carries images
    /// ([`Engine::prefill_media`]'s contract): each feed's `at` is its span's
    /// first position in `ids`, every span lies whole inside the slice, and
    /// every position of a span carries the model's image token. The default
    /// is [`Seat::prefill`] when the slice carries no image, and a named
    /// refusal when it does.
    fn prefill_media(&mut self, ids: &[u32], feeds: &[MediaFeed]) -> Result<u32, GateError> {
        if feeds.is_empty() {
            return self.prefill(ids);
        }
        Err("this seat takes no image input".into())
    }
    /// The seat's image input, `None` for a seat that takes none
    /// ([`Engine::media_model`]): read once, at the load. The default is
    /// `None`.
    fn media_model(&self) -> Option<SharedMediaModel> {
        None
    }
    /// Why this load runs no prompt with images though it holds an encoder
    /// ([`Engine::media_refusal`]): read once, at the load. The default is
    /// `None`, for a seat whose every load with an encoder runs them.
    fn media_refusal(&self) -> Option<String> {
        None
    }
    /// One step on `last` at `pos`, the draft fed its row; the argmax after it.
    fn step(&mut self, last: u32) -> Result<u32, GateError>;
    /// [`Seat::step`] of a greedy request that feeds the answer back unless
    /// it stops there ([`Engine::next_ahead`]): the answer and what the seat
    /// did besides, the answer's step launched (only when `ahead`) before it
    /// was read back leaving the seat past it. The default launches none.
    fn step_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, Ahead), GateError> {
        let _ = ahead;
        Ok((self.step(last)?, Ahead::default()))
    }
    /// The head's logits after the last step into `row` (`n_vocab` f32).
    fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError>;
    /// One step on `last` at `pos` ([`Seat::step`]) and, into `row`, the
    /// target's logits of that step ([`Seat::logits_into`]). A seat whose step
    /// runs a draft after the target's step overrides it to read the row
    /// between the two, so the row is the target's whatever the draft writes.
    fn step_row(&mut self, last: u32, row: &mut [f32]) -> Result<u32, GateError> {
        let arg = self.step(last)?;
        self.logits_into(row)
            .map_err(|e| format!("logits of the step: {e}"))?;
        Ok(arg)
    }
    /// `ids` (at least one) from `pos` and the step of the last
    /// (`serve::Engine::next_after`): the argmax after the last and, into
    /// `row`, that position's logits. The default is [`Seat::prefill`] of all
    /// but the last id and [`Seat::step`] (or [`Seat::step_row`]) of the
    /// last; a seat whose prefill already ran the head on its last row
    /// overrides it to read that row.
    fn prefill_row(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        prefill_then_step(self, ids, row)
    }
    /// A prompt's last call `ids` (at least one) from the slot's position and
    /// the step of its last id (`serve::Engine::prefill_next`): the argmax after the last
    /// and, into `row`, that position's logits. The prompt call takes its
    /// checkpoints as the unread call of all but the last id does. The
    /// default is that unread call and [`Seat::step`] (or [`Seat::step_row`])
    /// of the last; a seat whose body folds the last id into its call
    /// overrides it with one closing call ([`CallEnd::Close`]).
    fn prefill_next(&mut self, ids: &[u32], row: Option<&mut [f32]>) -> Result<u32, GateError> {
        prefill_then_step(self, ids, row)
    }
    /// The position grid on which the seat's prompt calls are bit-neutral to
    /// cut (`serve::Engine::prompt_quantum`), read once at the load. The
    /// default is `None`: every prompt call runs in one go.
    fn prompt_quantum(&self) -> Option<NonZeroUsize> {
        None
    }
    /// The fewest ids of a prompt call the server may run as parts at the seat's own passes
    /// (`serve::Engine::prompt_passes`), read once at the load. The default is `None`: no call runs
    /// in parts.
    fn prompt_passes(&self) -> Option<NonZeroUsize> {
        None
    }
    /// The end of the next part, from `at`, of the prompt call of positions `call`, whose marks are
    /// `marks` (`serve::Engine::prompt_part`): the seat's next prompt call on the slot is that part,
    /// run as the passes the one call runs there. Asked before every part, the last one too, of a
    /// seat that names [`Seat::prompt_passes`]. The default ends no part before the call's end.
    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        marks: &[usize],
    ) -> Result<usize, GateError> {
        let _ = (at, marks);
        Ok(call.end)
    }
    /// The caches of each of `slots` backed for the rows its `next` call
    /// writes, asked before anything of that call or round runs: a drafted
    /// pass walks its draft before the target's rows, and a round of several
    /// slots runs some of them before others, so a refusal met inside either
    /// would cost a slot that can go on. A slot that cannot grow is a
    /// `bloomery_gpu::GpuError::SlotRoom` in the error's chain: nothing of the
    /// call ran, so the server makes it again once an idle slot gave its memory
    /// ([`Seat::yield_room`]), or ends that slot's request alone
    /// (`serve::Engine::refused_growth`); any other error ends the server. The
    /// slot selected before stays selected. The default asks nothing: a seat
    /// whose caches are whole from the load, or whose calls still meet a
    /// refusal inside, where it ends the server.
    fn grow(&mut self, _slots: &[usize], _next: Upcoming) -> Result<(), GateError> {
        Ok(())
    }
    /// `serve::Engine::yield_room`: the selected slot's next reset gives the
    /// card back all the slot holds past the seat's floor, whatever its
    /// give-back rule keeps, and this is how many bytes that is (a page it
    /// shares with another slot counted as its own). 0 marks nothing. The
    /// default is 0: a seat whose slots hold the same memory from the load on.
    fn yield_room(&mut self) -> Result<u64, GateError> {
        Ok(0)
    }
    /// `serve::Engine::idle_covers`: whether the slots `idle`, reset after a
    /// [`Seat::yield_room`], give the card back what the call of `ask` was
    /// refused for. The default is false: a seat that cannot tell, whose idle
    /// slots then keep their sequences.
    fn idle_covers(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<bool, GateError> {
        let _ = (ask, idle);
        Ok(false)
    }
    /// `serve::Engine::host_reads`: what the prompt call of `ask` reads of its
    /// cache from host memory, were the slots `idle` reset first after a
    /// [`Seat::yield_room`], and what their states take. The default is none: a
    /// seat whose caches stay on the card, or that cannot tell.
    fn host_reads(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<HostReads, GateError> {
        let _ = (ask, idle);
        Ok(HostReads::default())
    }
    /// Whether a state the card had no memory for (`StateError::Full` of
    /// [`Seat::resume`], [`Seat::resume_prefix`], [`Seat::share_prefix`] or
    /// [`Seat::restore_state`]) leaves nothing of itself in use: the reset the
    /// server makes of the slot after it clears all the put wrote, of the
    /// model, the draft and the seat's own record of the slot, and no other
    /// slot was written. True for a seat whose every such path was read for it;
    /// the default is false, and the refusal ends the server ([`kept_fatal`]).
    fn refused_put_resets(&self) -> bool {
        false
    }
    /// `serve::Engine::plain_passes`: whether `slot`, whose pass
    /// [`Seat::grow`] just refused, has room for a pass of one row, which its
    /// passes are from then to its next prompt call or its next reset, as its
    /// draft can come back. The default is false: a seat that has no such pass.
    fn plain_passes(&mut self, slot: usize) -> Result<bool, GateError> {
        let _ = slot;
        Ok(false)
    }
    /// One pass from `last` (`serve::Engine::advance`): the kept tokens into
    /// `out`, and what the draft proposed and kept. Without a draft, one step.
    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, GateError> {
        out.push(self.step(last)?);
        Ok(Drafted::default())
    }
    /// The most positions [`Seat::pass`] runs.
    fn pass_rows(&self) -> usize {
        1
    }
    /// One sampled pass from `last` (`serve::Engine::advance_sampled`): the
    /// draft's proposal verified, each row's id drawn by `sampler` from that
    /// row's logits given `history` and the ids this pass took before it,
    /// up to the first that is not the proposal's next; the taken ids into
    /// `out`, and what the draft proposed and kept. `history` comes back as
    /// it was given, the sampler with its state moved one draw a taken id.
    /// `best` is the most of a row's best logits the sampler reads
    /// (`serve::Engine::advance_sampled`'s). A sampler that takes a row's
    /// argmax is told it, the row unread, and one that ends the pass keeps
    /// nothing past its id (`serve::SamplerDraw`). Asked only of a seat that
    /// [`Seat::drafts_sampled`]; the default refuses by name.
    fn pass_sampled(
        &mut self,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let _ = (last, history, sampler, best, out);
        Err("this seat does not draft a sampled request".into())
    }
    /// Whether the seat runs [`Seat::pass_sampled`]: it drafts and reads its
    /// verify rows' logits (`serve::Engine::drafts_sampled`). The default is
    /// false.
    fn drafts_sampled(&self) -> bool {
        false
    }
    /// Whether a bounded answer's last ids are stepped, not passed
    /// (`serve::Engine::steps_answer_tail`, which names the fact that forces
    /// it and the gate that proves it). The default is false.
    fn steps_answer_tail(&self) -> bool {
        false
    }
    /// The sequences this seat serves at once, each a sequence of its own
    /// the seat keeps resident (the server steps them together, one
    /// [`Seat::step`] each in one round). The default is 1: the seat serves
    /// one sequence, and several slots take it in turns (`serve::SwapEngine`).
    fn slots(&self) -> usize {
        1
    }
    /// Make `slot` (below [`Seat::slots`]) the one every later call acts on
    /// until the next select, exchanging the seat's resident sequences. The
    /// default serves slot 0 alone: selecting it is a no-op, any other slot
    /// refused by name.
    fn select(&mut self, slot: usize) -> Result<(), GateError> {
        if slot == 0 {
            Ok(())
        } else {
            Err(format!("slot {slot}: this seat serves slot 0 alone").into())
        }
    }
    /// Whether the seat keeps its draft's state per slot — parked on a
    /// [`Seat::select`], put back with the slot — so a slot's drafted passes
    /// are the passes it would run alone whatever the other slots run
    /// (`serve::Engine::slot_drafts`); the server serves several slots of a
    /// drafting seat only when it declares this. A seat that drafts nothing
    /// needs no declaration. The default is false.
    fn slot_drafts(&self) -> bool {
        false
    }
    /// Whether the seat counts its rounds of several slots — a `slots round`
    /// record a round (`record::slots_round`), and while it serves several
    /// a `slot call` record a call of one (`record::slot_call`, the engine
    /// thread's) — under `BLOOMERY_STEP_STATS`: the lever's value the
    /// binary's `main` parsed, carried by a seat whose binary names the
    /// lever among those it acts on. The default counts
    /// nothing: a binary that does not name the lever refuses it set, so its
    /// seats never count.
    fn step_stats(&self) -> bool {
        false
    }
    /// One round of several slots' steps (`serve::Engine::step_slots` through
    /// [`SeatEngine`]): each row's `last` stepped on its own slot, in row
    /// order, the answers written to `next` and each lent logits row filled.
    /// A row that fails ends the round there; the error is the server's to
    /// die on, and the rows cross back with the reply whole whatever the
    /// result, their lent rows included.
    ///
    /// The default is the fallback for a seat with no one-pass override
    /// ([`step_rows_in_turn`]: a select and a step a row). The seats that
    /// override it, or will: the qwen3moe whole-card seat (`serve_seats::qwen3`,
    /// one pass of the busy rows over the session); Qwen3.6 (round O3b, once
    /// its body serves resident slots); V4.1 (round T3 `stgseat`); GLM
    /// (line3's `glmseatpass`).
    fn step_slots(&mut self, rows: &mut [SlotStep]) -> Result<(), String> {
        step_rows_in_turn(self, rows)
    }
    /// One round of several slots' drafted passes (`serve::Engine::advance_slots`
    /// through [`SeatEngine`]): each row's `last` passed on its own slot, in
    /// row order, the kept ids into `out` and what the draft proposed and
    /// kept into `drafted`. A row that fails ends the round there; the error
    /// is the server's to die on.
    ///
    /// The default is the fallback for a seat with no one-pass override
    /// ([`pass_rows_in_turn`]: a select and a pass a row). The seats that
    /// override it, or will: the Qwen3.8 drafted seat (round O3c, through
    /// `app::mtp::pass_slots`); V4.1 (round T3 `stgseat`); GLM (line3's
    /// `glmseatpass`).
    fn pass_slots(&mut self, rows: &mut [SlotPassRow]) -> Result<(), String> {
        pass_rows_in_turn(self, rows)
    }
    /// Empty caches at position 0.
    fn reset(&mut self) -> Result<(), GateError>;
    /// The device bytes this seat's resets have given back to the card's pool over its life, a
    /// total that only grows (`serve::Engine::gave_back_bytes`): `None` for a seat with no K/V
    /// give-back, the default; `Some(0)` for one that has it and has given nothing back (the flag
    /// is off, or no reset owed any).
    fn gave_back_bytes(&self) -> Option<u64> {
        None
    }
    /// Take back the positions from `pos` on; `pos` is one [`Seat::keep`]
    /// granted.
    fn rollback(&mut self, pos: u32) -> Result<(), GateError>;
    /// The longest prefix of at most `n` positions (no more than the model
    /// holds) a rollback keeps and the next request can run from, and the
    /// rule that kept less.
    fn keep(&self, n: usize) -> (usize, Option<String>);
    /// How many positions past the checkpoint a cut to at most `n` restores the seat's stores
    /// were written, where [`Seat::keep`] keeps a checkpoint and the body has a written end
    /// that can stand beyond it (`serve::Engine::keep_past`); the default names none.
    fn keep_past(&self, n: usize) -> Option<usize> {
        let _ = n;
        None
    }
    /// [`Seat::keep`] for a request whose reply makes at most `reply` tokens
    /// through passes (`serve::Engine::will_reply`): a seat whose kept prefix
    /// costs its draft weighs one against the other. The default is `keep`'s.
    fn keep_for(&self, n: usize, reply: Option<usize>) -> (usize, Option<String>) {
        let _ = reply;
        self.keep(n)
    }
    /// The ids an answer ends on (the vocabulary's end-of-generation ids),
    /// handed once after the open ([`SeatEngine::spawn`]): a seat whose passes
    /// verify drafted windows keeps no row past one a window takes
    /// (`app::Session::set_answer_ends`), so a drafted answer that ends on one
    /// leaves the sequence its steps leave. The default keeps every row a
    /// window accepts.
    fn answer_ends(&mut self, ids: &[u32]) {
        let _ = ids;
    }
    /// Where to cut a prompt call of `first .. end` (from where the model
    /// stands) so the `marks` stay keepable (`serve::Engine::prefill_splits`).
    fn splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize>;
    /// The fewest ids a cut at a message start keeps for a later request
    /// (`serve::Engine::least_run`), read once at the load: what one call more
    /// costs the seat's prompt, in ids of a longer call. The default is 0:
    /// [`Seat::splits`] is asked for every start.
    fn least_run(&self) -> usize {
        0
    }
    /// Whether the seat's prompt calls are told their marks ([`Seat::marks`]), read once at the load. The
    /// default is no: the seat keeps a mark by a cut ([`Seat::splits`]) or keeps every position.
    fn takes_marks(&self) -> bool {
        false
    }
    /// The next prompt call's marks (`serve::Engine::prefill_marked`): where it opens a message, absolute
    /// positions, ascending. Told before every such call of a seat that takes them, with none too.
    fn marks(&mut self, _marks: &[usize]) {}
    /// Whether the seat's prompt calls are told where their prompt ends ([`Seat::prompt_ends`]), read once at the load. The
    /// default is no: no row the seat's prompt writes depends on how long the prompt is.
    fn takes_prompt_end(&self) -> bool {
        false
    }
    /// Where the prompt of the next prompt call ends (`serve::Engine::prompt_ends`). Told before every such call of a seat
    /// that takes it, a call made again included.
    fn prompt_ends(&mut self, _end: usize) -> Result<(), GateError> {
        Ok(())
    }
    /// The sequence state as a value the server's prompt cache holds. A
    /// refusal by name — a `bloomery_gpu::GpuError` of kind `State` (the
    /// model does not hold what the call needs) or `Shape` (a call or a
    /// state it does not take), anywhere in the error's chain — is the
    /// request's: the server keeps no state and serves on. Any other error is
    /// the engine's, which ends the server.
    fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError>;
    /// The host array bytes of a snapshot, without reading its stores.
    fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
        Ok(None)
    }
    /// Whether [`Seat::snapshot_begin`] copies the state on a stream of the
    /// seat's own, so the server may ask for it when a request ends without
    /// stopping the slots (`serve::Engine::snapshots_async`). The default is
    /// false: the snapshot is taken on the request path.
    fn snapshots_async(&self) -> bool {
        false
    }
    /// [`Seat::snapshot`] whose copy may still run when the call returns:
    /// the state's positions, bytes and rules are known at once, its bytes
    /// are read only after the [`Pending`]'s flight has landed, and the
    /// slot's rows are not cut, reset or replaced before then, but by a call
    /// that keeps what the copy's front leaves to it ([`Landing::front`],
    /// `serve::Engine::snapshot_begin`). The default is the snapshot, landed
    /// already.
    fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
        Ok(Pending::landed(self.snapshot()?))
    }
    /// Replace the sequence state with `state`, which [`Seat::snapshot`] took
    /// of this seat. A refusal by name ([`Seat::snapshot`]'s kinds) is the
    /// request's: the server drops the state and resets the slot.
    fn resume(&mut self, state: &dyn Saved) -> Result<(), GateError>;
    /// Replace the sequence state with the first `n` positions of `state`
    /// (`serve::Engine::resume_prefix`): only the rows and the stores of those
    /// positions go to the card; returns the positions the seat holds after.
    /// The default is [`Seat::resume`] of the whole state.
    fn resume_prefix(&mut self, state: &dyn Saved, n: usize) -> Result<usize, GateError> {
        let _ = n;
        self.resume(state)?;
        Ok(state.n_tokens())
    }
    /// The bytes of a cache file entry (`serve::Saved::write_state`'s form, `n_tokens` positions)
    /// checked against this seat's load and kept as a state [`Seat::resume`] puts back
    /// (`serve::Engine::read_saved`): refused by name, the card untouched, for a state of another
    /// model, layout or format. A seat whose cached state has no byte form refuses with
    /// `Unsupported` (the default): the server answers 501 `cache_unsupported`.
    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        let _ = (state, n_tokens);
        Err(StateError::Unsupported("a cache file entry"))
    }
    /// The most of the first `n` positions slot `from` holds that the
    /// selected slot can take from it (`serve::Engine::share_keepable`). The
    /// default is 0: the seat shares nothing between its slots, and
    /// [`Seat::share_prefix`] is never asked.
    fn share_keep(&self, from: usize, n: usize) -> usize {
        let _ = (from, n);
        0
    }
    /// The selected slot given the first positions slot `from` holds, at
    /// most `n`, as [`Seat::share_keep`] granted
    /// (`serve::Engine::share_prefix`). A refusal by name
    /// ([`Seat::snapshot`]'s kinds) is the request's: the server resets the
    /// slot. The default refuses by name.
    fn share_prefix(&mut self, from: usize, n: usize) -> Result<SharedPrefix, GateError> {
        Err(format!("this seat shares no prefix between slots (slot {from}, {n} positions)").into())
    }
    /// The selected slot's sequence state written to `out` in a form
    /// [`Seat::restore_state`] reads back (`serve::Engine::save_state`), the
    /// state unchanged; the bytes written. A refusal is `Format`, an error
    /// of `out` is the stream's (`Io`), never the model's; only a failure
    /// that leaves the model in no defined state is `Engine`, which ends the
    /// server. The default writes nothing and refuses with `Unsupported`: the
    /// server answers 501. The seats that override it: V4.1
    /// (`serve_seats::ds41`) and Qwen3.8 (`serve_seats::qwen38`, its state
    /// through `SeqState`'s byte form); GLM once its sequence state has one.
    fn save_state(&mut self, out: &mut dyn Write) -> Result<u64, StateError> {
        let _ = out;
        Err(StateError::Unsupported("slot save/restore"))
    }
    /// The selected slot's sequence state replaced with the one `input`
    /// carries, which runs to its end (`serve::Engine::restore_state`); the
    /// positions restored, where the seat then stands. The kinds are
    /// [`Seat::save_state`]'s: a refusal after the seat has started to read
    /// leaves the slot to the server, which resets it. The default reads
    /// nothing and refuses with `Unsupported`; the seats that override it are
    /// [`Seat::save_state`]'s.
    fn restore_state(&mut self, input: &mut dyn Read) -> Result<usize, StateError> {
        let _ = input;
        Err(StateError::Unsupported("slot save/restore"))
    }
    /// `/props`' `engine` object: `p`, the opener's, with what only the load
    /// learned (a draft's device and resident bytes). The default adds
    /// nothing.
    fn props(&self, p: EngineProps) -> EngineProps {
        p
    }
    /// The residency back to its seed, the sequence where it stands, and
    /// its report (the seat prints its record); `None`, the default, for a
    /// seat with no residency.
    fn residency_reset(&mut self) -> Result<Option<ResidencyReset>, GateError> {
        Ok(None)
    }
    /// The server's last call (`serve::Engine::close`), nothing freed: the
    /// records the seat still holds of its slots' last requests printed (a
    /// draft's `mtp width`), then the load ended on every expert tier's
    /// node. The default, for a seat that holds no record and whose model
    /// runs no tier on a node, does nothing.
    fn close(&mut self) -> Result<(), GateError> {
        Ok(())
    }
    /// Prints what the server's prompt cache did, as the binary's records.
    fn note(note: &CacheNote)
    where
        Self: Sized;
}

/// `serve::Engine` over a [`Seat`] that lives on its own thread. The
/// position is the model's alone: every question about it goes to the thread.
pub struct SeatEngine {
    link: Link,
    worker: Option<JoinHandle<()>>,
    vocab: Arc<Vocab>,
    ctx_max: usize,
    /// [`Seat::pass_rows`].
    rows: usize,
    /// [`Seat::slots`], the opened seat's.
    slots: usize,
    /// [`Seat::slot_drafts`], the opened seat's.
    slot_drafts: bool,
    /// [`Seat::drafts_sampled`], the opened seat's.
    drafts_sampled: bool,
    /// [`Seat::snapshots_async`], the opened seat's.
    snapshots_async: bool,
    /// [`Seat::steps_answer_tail`], the opened seat's.
    steps_answer_tail: bool,
    /// [`Seat::media_model`], the opened seat's.
    media: Option<SharedMediaModel>,
    /// [`Seat::media_refusal`], the opened seat's.
    media_refusal: Option<String>,
    /// [`Seat::prompt_quantum`], the opened seat's.
    quantum: Option<NonZeroUsize>,
    /// [`Seat::prompt_passes`], the opened seat's.
    passes: Option<NonZeroUsize>,
    /// [`Seat::least_run`], the opened seat's.
    least_run: usize,
    card: String,
    props: EngineProps,
    cache_ram: u64,
    note: fn(&CacheNote),
    /// The request's reply (`serve::Engine::will_reply`), which each keep
    /// query carries.
    reply: Option<usize>,
    /// Whether the opened seat has a K/V give-back at all ([`Seat::gave_back_bytes`] is `Some`):
    /// a seat with none answers every read `None` and is never asked.
    has_giveback: bool,
    /// The seat's prompt calls are told their marks ([`Seat::takes_marks`]).
    takes_marks: bool,
    /// The seat's prompt calls are told where their prompt ends ([`Seat::takes_prompt_end`]).
    takes_prompt_end: bool,
}

/// The handle's side of the engine thread: its channels and the logits buffer
/// a sampled step borrows. It keeps no position; the thread's replies carry it.
struct Link {
    tx: Option<Sender<Cmd>>,
    rx: Receiver<Reply>,
    /// The last reply's [`Reply::refused`], until it is read
    /// ([`serve::Engine::refused_growth`]).
    refused: Cell<Option<RefusedGrowth>>,
    /// The logits row a sampled `next` reads (`n_vocab` f32), lent to the
    /// engine thread for the call; empty while lent or when it never came back.
    logits: Vec<f32>,
    /// The logits rows a step of several slots reads, one a row of the round
    /// (`n_vocab` f32, grown once and reused every round): lent with the
    /// command, filled on the engine thread, handed back with the reply.
    scratch: Vec<Vec<f32>>,
}

impl SeatEngine {
    /// Start the engine thread, open the seat on it with `open` (which
    /// writes the load lines), and wait until it is loaded. `defined` is how
    /// many positions the body computes the model at; the engine serves the
    /// lesser of it and the cache. `card` names the device in a crash report;
    /// `props` is what `/props` reports about the engine ([`model_props`],
    /// [`placement_props`]), which the seat completes ([`Seat::props`]);
    /// `cache_ram` is the server's prompt cache budget
    /// (`serve::Engine::cache_ram`). The seat's whole-load capabilities —
    /// [`Seat::pass_rows`], [`Seat::slots`], [`Seat::slot_drafts`],
    /// [`Seat::drafts_sampled`] — cross with the load.
    pub fn spawn<S, F>(
        open: F,
        defined: usize,
        vocab: Arc<Vocab>,
        card: String,
        props: EngineProps,
        cache_ram: u64,
    ) -> Result<SeatEngine, GateError>
    where
        S: Seat,
        F: FnOnce() -> Result<S, GateError> + Send + 'static,
    {
        crate::record::require(crate::record::groups::bind::CACHE, "bind::spawn");
        let (tx, cmds) = mpsc::channel::<Cmd>();
        let (replies, rx) = mpsc::channel::<Reply>();
        let (opened, loaded) = mpsc::channel::<
            Result<
                (
                    usize,
                    usize,
                    usize,
                    bool,
                    bool,
                    bool,
                    bool,
                    bool,
                    Option<SharedMediaModel>,
                    Option<String>,
                    (Option<NonZeroUsize>, Option<NonZeroUsize>, usize),
                    EngineProps,
                    (bool, bool, bool),
                ),
                String,
            >,
        >();
        let n_vocab = vocab.n_vocab();
        let ends = vocab.stops();
        let worker = std::thread::Builder::new()
            .name("engine".to_owned())
            .spawn(move || {
                let mut g = match open() {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = opened.send(Err(e.to_string()));
                        return;
                    }
                };
                g.answer_ends(&ends);
                if opened
                    .send(Ok((
                        g.ctx_max(),
                        g.pass_rows(),
                        g.slots(),
                        g.slot_drafts(),
                        g.drafts_sampled(),
                        g.snapshots_async(),
                        g.steps_answer_tail(),
                        g.step_stats() && g.slots() >= 2,
                        g.media_model(),
                        g.media_refusal(),
                        (g.prompt_quantum(), g.prompt_passes(), g.least_run()),
                        g.props(props),
                        (
                            g.gave_back_bytes().is_some(),
                            g.takes_marks(),
                            g.takes_prompt_end(),
                        ),
                    )))
                    .is_err()
                {
                    return;
                }
                // The slot the server's last select named: slot 0 from the
                // start, none after a round of several, which leaves the
                // seat's selection unspecified until the server selects again
                // (`serve::Engine::step_slots`).
                let mut selected = Some(0);
                // The answer whose step the last call launched ahead: the
                // seat stands past it.
                let mut launched = None;
                while let Ok(cmd) = receive_command(&cmds) {
                    // A read of the seat's own counter moves nothing the loop tracks: it does not
                    // end a step launched ahead and it is no call.
                    if matches!(cmd, Cmd::GaveBack) {
                        if replies.send(gave_back_reply(&g)).is_err() {
                            return;
                        }
                        continue;
                    }
                    let ran_ahead = launched.take();
                    let call = one_slot_call(&cmd);
                    let select = match &cmd {
                        Cmd::Select(slot) => Some(*slot),
                        _ => None,
                    };
                    let round = matches!(cmd, Cmd::StepSlots(_) | Cmd::PassSlots(_));
                    let (result, logits, extra): (Result<u32, Failed>, _, _) = match cmd {
                        Cmd::Keep(n, reply) => {
                            let (k, why) = g.keep_for(n.min(g.pos()), reply);
                            let past = why.as_ref().and_then(|_| g.keep_past(n.min(g.pos())));
                            (
                                u32::try_from(k).map_err(|_| {
                                    Failed::from(format!("a kept prefix of at most {n} passes u32"))
                                }),
                                None,
                                Extra::Why(why, past),
                            )
                        }
                        Cmd::Splits { first, end, marks } => {
                            (Ok(0), None, Extra::Splits(g.splits(first, end, &marks)))
                        }
                        Cmd::NextAhead { last, ahead } => {
                            let ran = ran_ahead == Some(last);
                            let at = g.pos() - usize::from(ran);
                            let refuse = |e: String| format!("step at position {at}: {e}");
                            let r = if at >= g.ctx_max() {
                                let full = format!("step: the context {} is full", g.ctx_max());
                                Err(Failed::from(refuse(full)))
                            } else {
                                // The rows of a step that ran ahead are there.
                                let own = selected.as_slice();
                                let room = if ran {
                                    Ok(())
                                } else {
                                    grown(&mut g, own, Upcoming::Step)
                                };
                                room.and_then(|()| {
                                    g.step_ahead(last, ahead)
                                        .map_err(|e| Failed::of(&*e, refuse))
                                })
                            };
                            let (next, did) = match r {
                                Ok((next, did)) => (Ok(next), did),
                                Err(e) => (Err(e), Ahead::default()),
                            };
                            launched = next.as_ref().ok().copied().filter(|_| did.launched);
                            (next, None, Extra::Ahead(did))
                        }
                        Cmd::Pass { last, mut out } => {
                            let at = g.pos();
                            out.clear();
                            let r =
                                grown(&mut g, selected.as_slice(), Upcoming::Pass).and_then(|()| {
                                    pass(&mut g, last, &mut out)
                                        .map_err(|e| format!("pass at position {at}: {e}").into())
                                });
                            match r {
                                Ok(d) => (Ok(0), None, Extra::Pass(out, d)),
                                Err(e) => (Err(e), None, Extra::Pass(out, Drafted::default())),
                            }
                        }
                        Cmd::PassSampled {
                            last,
                            mut history,
                            mut sampler,
                            best,
                            mut out,
                        } => {
                            let at = g.pos();
                            out.clear();
                            let r =
                                grown(&mut g, selected.as_slice(), Upcoming::Pass).and_then(|()| {
                                    pass_sampled(
                                        &mut g,
                                        last,
                                        &mut history,
                                        &mut sampler,
                                        best,
                                        &mut out,
                                    )
                                    .map_err(|e| {
                                        format!("sampled pass at position {at}: {e}").into()
                                    })
                                });
                            let (result, drafted) = match r {
                                Ok(d) => (Ok(0), d),
                                Err(e) => (Err(e), Drafted::default()),
                            };
                            let extra = Extra::PassSampled {
                                out,
                                drafted,
                                history,
                                sampler,
                            };
                            (result, None, extra)
                        }
                        Cmd::Save => (Ok(0), None, Extra::Saved(snapshot_of(&mut g))),
                        Cmd::SaveSize => (Ok(0), None, Extra::SaveSize(snapshot_size_of(&mut g))),
                        Cmd::ReadSaved(bytes, n) => {
                            (Ok(0), None, Extra::Read(read_saved_of(&mut g, bytes, n)))
                        }
                        Cmd::SaveBegin => (Ok(0), None, Extra::Begun(begin_of(&mut g))),
                        Cmd::SavePoll(p) => (Ok(0), None, Extra::Polled(p.flight().poll())),
                        Cmd::SaveWait(p) => {
                            (Ok(0), None, Extra::Polled(p.flight().wait().map(Some)))
                        }
                        Cmd::ResidencyReset => match g.residency_reset() {
                            Ok(r) => (Ok(0), None, Extra::Residency(r)),
                            Err(e) => {
                                let why = format!("residency reset at position {}: {e}", g.pos());
                                (Err(why.into()), None, Extra::None)
                            }
                        },
                        Cmd::Close => (
                            g.close()
                                .map(|()| 0)
                                .map_err(|e| format!("closing the seat: {e}").into()),
                            None,
                            Extra::None,
                        ),
                        Cmd::Resume(state) => {
                            (Ok(0), None, Extra::Resumed(resume_of(&mut g, &*state)))
                        }
                        Cmd::ResumePrefix(state, n) => (
                            Ok(0),
                            None,
                            Extra::Prefix(resume_prefix_of(&mut g, &*state, n)),
                        ),
                        Cmd::ShareKeep(from, n) => (
                            u32::try_from(g.share_keep(from, n)).map_err(|_| {
                                format!("a shared prefix of at most {n} passes u32").into()
                            }),
                            None,
                            Extra::None,
                        ),
                        Cmd::Share(from, n) => {
                            (Ok(0), None, Extra::Shared(share_of(&mut g, from, n)))
                        }
                        Cmd::SaveState(chunks) => {
                            (Ok(0), None, Extra::State(save_into(&mut g, chunks)))
                        }
                        Cmd::RestoreState(chunks) => {
                            (Ok(0), None, Extra::State(restore_from(&mut g, chunks)))
                        }
                        Cmd::StepSlots(mut rows) => {
                            // The seat's round ([`Seat::step_slots`]): one
                            // command on the thread, its rows back with the
                            // one reply — not two round trips a row.
                            let slots: Vec<usize> = rows.iter().map(|r| r.slot).collect();
                            let r = grown(&mut g, &slots, Upcoming::Step).and_then(|()| {
                                g.step_slots(&mut rows).map(|()| 0).map_err(Failed::from)
                            });
                            (r, None, Extra::StepSlots(rows))
                        }
                        Cmd::PassSlots(mut rows) => {
                            // The seat's round ([`Seat::pass_slots`]): one
                            // command on the thread, its rows back with the
                            // one reply — not two round trips a row.
                            let slots: Vec<usize> = rows.iter().map(|r| r.slot).collect();
                            let r = grown(&mut g, &slots, Upcoming::Pass).and_then(|()| {
                                g.pass_slots(&mut rows).map(|()| 0).map_err(Failed::from)
                            });
                            (r, None, Extra::PassSlots(rows))
                        }
                        Cmd::YieldRoom => match g.yield_room() {
                            Ok(bytes) => (Ok(0), None, Extra::Yielded(bytes)),
                            Err(e) => {
                                let why = format!("yield of a slot's memory: {e}");
                                (Err(why.into()), None, Extra::None)
                            }
                        },
                        Cmd::IdleCovers(ask, idle) => {
                            let r = g.idle_covers(ask, &idle).map(u32::from);
                            let why = |e| format!("what slots {idle:?} give back: {e}").into();
                            (r.map_err(why), None, Extra::None)
                        }
                        Cmd::HostReads(ask, idle) => match g.host_reads(ask, &idle) {
                            Ok(reads) => (Ok(0), None, Extra::HostReads(reads)),
                            Err(e) => {
                                let why = format!("host reads beside slots {idle:?}: {e}");
                                (Err(why.into()), None, Extra::None)
                            }
                        },
                        Cmd::PlainPasses(slot) => {
                            let r = g.plain_passes(slot).map(u32::from);
                            let why = |e| format!("plain passes of slot {slot}: {e}").into();
                            (r.map_err(why), None, Extra::None)
                        }
                        cmd => {
                            let (result, logits) = match room_for(&mut g, selected, &cmd) {
                                Ok(()) => serve_cmd(&mut g, cmd, n_vocab),
                                Err(e) => (Err(e), lent_row(cmd)),
                            };
                            (result, logits, Extra::None)
                        }
                    };
                    let (mut result, refused) = match result {
                        Ok(v) => (Ok(v), None),
                        Err(Failed { why, refused }) => (Err(why), refused),
                    };
                    if let Some(slot) = select {
                        selected = result.is_ok().then_some(slot);
                    }
                    if round {
                        selected = None;
                    }
                    if let Some(call) = call
                        && result.is_ok()
                        && let Err(e) = count_call(&g, call, selected)
                    {
                        result = Err(e);
                    }
                    if replies
                        .send(Reply {
                            result,
                            refused,
                            logits,
                            pos: g.pos(),
                            extra,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
            })?;
        let (ctx_max, rows, slots, drafts, (media, refusal), cuts, props, counts, more) =
            match loaded.recv() {
                Ok(Ok((c, rows, n, d, ds, sa, st, counts, m, why, q, props, more))) => (
                    c.min(defined),
                    rows,
                    n,
                    [d, ds, sa, st],
                    (m, why),
                    q,
                    props,
                    counts,
                    more,
                ),
                Ok(Err(e)) => return Err(e.into()),
                Err(mpsc::RecvError) => {
                    return Err("the engine thread ended during the load".into());
                }
            };
        let (has_giveback, takes_marks, takes_prompt_end) = more;
        let (quantum, passes, least_run) = cuts;
        // The seat counts its rounds and serves several slots: its `slots round` and `slot call`
        // records print from now on.
        if counts {
            crate::record::require(crate::record::groups::bind::SLOTS, "bind::spawn");
        }
        Ok(SeatEngine {
            link: Link {
                tx: Some(tx),
                rx,
                refused: Cell::new(None),
                logits: bloomery_gpu::host_filled(n_vocab),
                scratch: Vec::new(),
            },
            worker: Some(worker),
            vocab,
            ctx_max,
            rows,
            slots,
            slot_drafts: drafts[0],
            drafts_sampled: drafts[1],
            snapshots_async: drafts[2],
            steps_answer_tail: drafts[3],
            media,
            media_refusal: refusal,
            quantum,
            passes,
            least_run,
            card,
            props,
            cache_ram,
            note: S::note,
            reply: None,
            has_giveback,
            takes_marks,
            takes_prompt_end,
        })
    }

    /// The marks of the prompt call that follows, where the seat takes them.
    fn tell_marks(&mut self, marks: &[usize]) -> Result<(), EngineError> {
        if !self.takes_marks {
            return Ok(());
        }
        self.link.call(Cmd::Marks(marks.to_vec())).map(|_| ())
    }

    /// The sequences the engine serves at once, the opened seat's answer
    /// ([`Seat::slots`]): one until the seat made resident slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots
    }
}

/// The engine thread's answer to [`Cmd::GaveBack`]: the seat's total now, with the position it
/// stands at, and nothing else moved.
fn gave_back_reply<S: Seat>(g: &S) -> Reply {
    Reply {
        result: Ok(0),
        refused: None,
        logits: None,
        pos: g.pos(),
        extra: Extra::GaveBack(g.gave_back_bytes()),
    }
}

/// How long the engine thread polls for the next command before it parks:
/// a decode step's reply and the server's next call cross in less, and a
/// parked thread's wake-up would sit on every token's path.
const RECEIVE_SPIN: Duration = Duration::from_millis(1);

/// The engine thread's next command: polled for until [`RECEIVE_SPIN`] has
/// passed since the call, then waited for parked. Commands sent before the
/// server's end are all received before the end is.
fn receive_command(rx: &Receiver<Cmd>) -> Result<Cmd, mpsc::RecvError> {
    let started = Instant::now();
    while started.elapsed() < RECEIVE_SPIN {
        match rx.try_recv() {
            Ok(cmd) => return Ok(cmd),
            Err(mpsc::TryRecvError::Disconnected) => return Err(mpsc::RecvError),
            Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
        }
    }
    rx.recv()
}

impl Link {
    /// One command; a lent logits buffer comes back to the link.
    fn call(&mut self, cmd: Cmd) -> Result<u32, EngineError> {
        let reply = self.ask(cmd)?;
        if let Some(row) = reply.logits {
            self.logits = row;
        }
        reply.result.map_err(EngineError)
    }

    /// One command and its reply, the position left to the caller.
    fn ask(&self, cmd: Cmd) -> Result<Reply, EngineError> {
        self.send(cmd)?;
        self.reply()
    }

    /// One command sent; [`Link::reply`] waits for its answer.
    fn send(&self, cmd: Cmd) -> Result<(), EngineError> {
        match self.tx.as_ref().map(|tx| tx.send(cmd)) {
            Some(Ok(())) => Ok(()),
            _ => Err(EngineError("the engine thread is gone".to_owned())),
        }
    }

    /// The answer to the command sent last, what it refused kept beside it.
    fn reply(&self) -> Result<Reply, EngineError> {
        self.refused.set(None);
        let reply = self
            .rx
            .recv()
            .map_err(|_| EngineError("the engine thread ended mid-call".to_owned()))?;
        self.refused.set(reply.refused);
        Ok(reply)
    }

    /// The seat's give-back total ([`Seat::gave_back_bytes`]) as the engine thread reads it now.
    /// A thread that does not answer reads `None`, as the keep queries read none: the next call
    /// reports the thread.
    fn gave_back(&self) -> Option<u64> {
        match self.ask(Cmd::GaveBack) {
            Ok(Reply {
                extra: Extra::GaveBack(total),
                ..
            }) => total,
            _ => None,
        }
    }

    /// The selected slot's state as a value ([`Seat::snapshot`]), its
    /// failure's kind as [`snapshot_of`] read it.
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        let reply = self.ask(Cmd::Save)?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Saved(s)) => s,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a save with no state".to_owned(),
            ))),
        }
    }

    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        let reply = self.ask(Cmd::SaveSize)?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::SaveSize(size)) => size,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a snapshot size with no size".to_owned(),
            ))),
        }
    }

    /// `state` back into the selected slot ([`Seat::resume`]), its failure's
    /// kind as [`resume_of`] read it.
    fn resume(&self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        let reply = self.ask(Cmd::Resume(Arc::clone(state)))?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Resumed(r)) => r,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a resume with no outcome".to_owned(),
            ))),
        }
    }

    /// A cache file entry's bytes held as a state ([`Seat::read_saved`]): the seat thread checks
    /// them against its load, the card untouched.
    fn read_saved(&self, state: Vec<u8>, n_tokens: usize) -> Result<Arc<dyn Saved>, StateError> {
        let reply = self.ask(Cmd::ReadSaved(state, n_tokens))?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Read(r)) => r,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a cache file read with no state".to_owned(),
            ))),
        }
    }

    /// The selected slot's state as a value whose copy may still run
    /// ([`Seat::snapshot_begin`]), its failure's kind as [`begin_of`] read it.
    fn snapshot_begin(&self) -> Result<Pending, StateError> {
        let reply = self.ask(Cmd::SaveBegin)?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Begun(p)) => p,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a begun save with no state".to_owned(),
            ))),
        }
    }

    /// A begun copy's answer from the engine thread: `wait` waits for it,
    /// else it is asked without waiting.
    fn flight(&self, p: &Pending, wait: bool) -> Result<Option<Landed>, StateError> {
        let cmd = if wait {
            Cmd::SaveWait(p.clone())
        } else {
            Cmd::SavePoll(p.clone())
        };
        let reply = self.ask(cmd)?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Polled(l)) => l,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a copy's flight with no outcome".to_owned(),
            ))),
        }
    }

    /// The first `n` positions of `state` back into the selected slot
    /// ([`Seat::resume_prefix`]), its failure's kind as [`resume_prefix_of`]
    /// read it.
    fn resume_prefix(&self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
        let reply = self.ask(Cmd::ResumePrefix(Arc::clone(state), n))?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Prefix(r)) => r,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a prefix resume with no outcome".to_owned(),
            ))),
        }
    }

    /// The first `n` positions of slot `from` onto the selected slot
    /// ([`Seat::share_prefix`]), its failure's kind as [`share_of`] read it.
    fn share_prefix(&self, from: usize, n: usize) -> Result<SharedPrefix, StateError> {
        let reply = self.ask(Cmd::Share(from, n))?;
        match (reply.result, reply.extra) {
            (Ok(_), Extra::Shared(r)) => r,
            (Err(e), _) => Err(StateError::Engine(EngineError(e))),
            (Ok(_), _) => Err(StateError::Engine(EngineError(
                "the engine thread answered a share with no outcome".to_owned(),
            ))),
        }
    }

    /// The selected slot's state ([`Seat::save_state`]) into `out` through
    /// the pipe: the engine thread writes the chunks, this thread writes
    /// each to `out` as it comes. An error of `out` closes the pipe — the
    /// seat's next write fails — and is the answer ([`settle`]).
    fn save_state(&self, out: &mut dyn Write) -> Result<SavedState, StateError> {
        let (tx, chunks) = mpsc::sync_channel(PIPE_DEPTH);
        self.send(Cmd::SaveState(tx))?;
        let written = drain(chunks, out);
        let saved = state_of(self.reply()?, "save");
        settle(saved, written)
    }

    /// The selected slot's state replaced with the one `input` carries
    /// ([`Seat::restore_state`]), through the pipe: this thread reads `input`
    /// to its end a chunk at a time, the engine thread reads the chunks. The
    /// bytes the answer counts are the ones the seat read; the server holds
    /// them to the file's.
    fn restore_state(&self, input: &mut dyn Read) -> Result<SavedState, StateError> {
        let (chunks, rx) = mpsc::sync_channel(PIPE_DEPTH);
        self.send(Cmd::RestoreState(rx))?;
        let read = pump(input, chunks);
        let restored = state_of(self.reply()?, "restore");
        settle(restored, read)
    }

    /// A step; with `logits_out`, the engine's buffer is lent for it and
    /// copied out once it is back.
    fn next(&mut self, last: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.call_lent(|logits| Cmd::Next { last, logits }, logits_out)
    }

    /// Deferred readback of the last step's logits ([`Cmd::LastLogits`]).
    fn last_logits(&mut self, logits_out: &mut [f32]) -> Result<(), EngineError> {
        self.call_lent(|logits| Cmd::LastLogits { logits }, Some(logits_out))?;
        Ok(())
    }

    /// A greedy step on the engine thread ([`Cmd::NextAhead`]): the answer
    /// and what the seat did besides. A reply with no account of the step is
    /// refused by name: a default would book no step launched ahead while
    /// one may stand.
    fn next_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, Ahead), EngineError> {
        let reply = self.ask(Cmd::NextAhead { last, ahead })?;
        let Extra::Ahead(did) = reply.extra else {
            return Err(EngineError(
                "the engine thread answered a step ahead with no account of its step".to_owned(),
            ));
        };
        reply.result.map(|g| (g, did)).map_err(EngineError)
    }

    /// `ids` and the step of the last ([`Cmd::NextAfter`]); with
    /// `logits_out`, the engine's buffer is lent as a step's is.
    fn next_after(
        &mut self,
        ids: &[u32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let ids = ids.to_vec();
        self.call_lent(|logits| Cmd::NextAfter { ids, logits }, logits_out)
    }

    /// A prompt's last call and the step of its last id
    /// ([`Cmd::PrefillNext`]); with `logits_out`, the engine's buffer is lent
    /// as a step's is.
    fn prefill_next(
        &mut self,
        ids: &[u32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let ids = ids.to_vec();
        self.call_lent(|logits| Cmd::PrefillNext { ids, logits }, logits_out)
    }

    /// The command `cmd` makes of the engine's logits buffer, lent when the
    /// caller wants the row (`logits_out`) and copied out once it is back.
    fn call_lent(
        &mut self,
        cmd: impl FnOnce(Option<Vec<f32>>) -> Cmd,
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let lent = logits_out
            .is_some()
            .then(|| std::mem::take(&mut self.logits));
        let arg = self.call(cmd(lent))?;
        if let Some(out) = logits_out {
            if out.len() != self.logits.len() {
                return Err(EngineError(format!(
                    "the caller's logits buffer holds {}, the engine's {}",
                    out.len(),
                    self.logits.len()
                )));
            }
            out.copy_from_slice(&self.logits);
        }
        Ok(arg)
    }

    /// A pass into the caller's `out`, which crosses to the engine thread and
    /// back; it holds the kept tokens on success.
    fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        let reply = self.ask(Cmd::Pass {
            last,
            out: std::mem::take(out),
        })?;
        match reply.extra {
            Extra::Pass(kept, d) => {
                *out = kept;
                reply.result.map(|_| d).map_err(EngineError)
            }
            _ => Err(EngineError(
                "the engine thread answered a pass with no tokens".to_owned(),
            )),
        }
    }

    /// A sampled pass into the caller's `out` ([`Cmd::PassSampled`]): the
    /// history and the sampler cross to the engine thread and come back with
    /// the reply, or with the command when the thread is gone before it took
    /// it. Only a thread that ended mid-call keeps the sampler: a stand-in
    /// that refuses by name comes back beside the error.
    fn pass_sampled(
        &mut self,
        last: u32,
        history: Vec<u32>,
        sampler: serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, serve::Sampler) {
        let gone = |why: &str| EngineError(why.to_owned());
        let cmd = Cmd::PassSampled {
            last,
            history,
            sampler,
            best,
            out: std::mem::take(out),
        };
        let sent = match self.tx.as_ref() {
            Some(tx) => tx.send(cmd).map_err(|mpsc::SendError(cmd)| cmd),
            None => Err(cmd),
        };
        if let Err(cmd) = sent {
            let Cmd::PassSampled {
                history,
                sampler,
                out: back,
                ..
            } = cmd
            else {
                unreachable!("the command that did not cross is the sampled pass built here")
            };
            *out = back;
            return (Err(gone("the engine thread is gone")), history, sampler);
        }
        let reply = match self.reply() {
            Ok(r) => r,
            Err(e) => return (Err(e), Vec::new(), lost_sampler()),
        };
        match reply.extra {
            Extra::PassSampled {
                out: taken,
                drafted,
                history,
                sampler,
            } => {
                *out = taken;
                (
                    reply.result.map(|_| drafted).map_err(EngineError),
                    history,
                    sampler,
                )
            }
            _ => (
                Err(gone(
                    "the engine thread answered a sampled pass with no ids",
                )),
                Vec::new(),
                lost_sampler(),
            ),
        }
    }

    /// A step of several slots in one command
    /// ([`SeatEngine`]'s `step_slots`): the engine thread selects and steps
    /// each row in order on the seat, and the answers and lent rows come
    /// back with the one reply — not two round trips a row. The rows' logits
    /// travel as the link's own scratch, one row a round, grown once and
    /// reused: no token allocates a row.
    fn step_slots(&mut self, rows: &mut [serve::SlotRow<'_>]) -> Result<(), EngineError> {
        let n_vocab = self.logits.len();
        // Two rows of one slot would step its sequence twice in the round,
        // the second on the first's answer: named before anything crosses.
        if let Some((i, r)) = rows
            .iter()
            .enumerate()
            .find(|(i, r)| rows[..*i].iter().any(|p| p.slot == r.slot))
        {
            return Err(EngineError(format!(
                "a round of {} rows names slot {} twice (row {i} again)",
                rows.len(),
                r.slot
            )));
        }
        // Grown, never shrunk: a shorter round keeps the rows it grew.
        if self.scratch.len() < rows.len() {
            self.scratch.resize_with(rows.len(), Vec::new);
        }
        let mut steps = Vec::with_capacity(rows.len());
        let mut refused = None;
        for (i, row) in rows.iter().enumerate() {
            // A row that wants the logits row borrows the link's scratch for
            // it; a caller buffer of another length is a named error before
            // anything crosses.
            let lent = row.logits.as_ref().map_or(Ok(None), |b| {
                if b.len() != n_vocab {
                    Err(EngineError(format!(
                        "a row's logits buffer holds {}, the vocabulary has {n_vocab}",
                        b.len()
                    )))
                } else {
                    let mut v = std::mem::take(&mut self.scratch[i]);
                    v.resize(n_vocab, 0.0);
                    Ok(Some(v))
                }
            });
            match lent {
                Ok(logits) => steps.push(SlotStep {
                    slot: row.slot,
                    last: row.last,
                    logits,
                    next: 0,
                }),
                Err(e) => {
                    refused = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = refused {
            self.take_back(&mut steps);
            return Err(e);
        }
        let reply = self.ask(Cmd::StepSlots(steps))?;
        let Extra::StepSlots(mut back) = reply.extra else {
            return Err(EngineError(
                "the engine thread answered a step of several slots with no rows".to_owned(),
            ));
        };
        for (i, (row, step)) in rows.iter_mut().zip(back.iter_mut()).enumerate() {
            row.next = step.next;
            if let (Some(v), Some(out)) = (step.logits.as_ref(), row.logits.as_deref_mut()) {
                out.copy_from_slice(v);
            }
            self.scratch[i] = step.logits.take().unwrap_or_default();
        }
        reply.result.map(|_| ()).map_err(EngineError)
    }

    /// The scratch rows `steps` hold back into the link, after a call that
    /// did not cross (a refused buffer length): what was taken out goes home.
    fn take_back(&mut self, steps: &mut [SlotStep]) {
        for (i, s) in steps.iter_mut().enumerate() {
            if s.logits.is_some() {
                self.scratch[i] = s.logits.take().unwrap_or_default();
            }
        }
    }

    /// One command for a round of several drafted passes
    /// ([`SeatEngine`]'s `advance_slots`): the engine thread selects and
    /// passes each row in order, on the seat, and each row's kept ids and
    /// drafted counts come back with the one reply — not a select and a pass
    /// round trip a row. The rows' kept-id buffers cross to the thread and
    /// back as the command's own rows.
    fn pass_slots(&mut self, rows: &mut [serve::SlotPass<'_>]) -> Result<(), EngineError> {
        // Two rows of one slot would pass its sequence twice in the round,
        // the second on the first's answer: named before anything crosses.
        if let Some((i, r)) = rows
            .iter()
            .enumerate()
            .find(|(i, r)| rows[..*i].iter().any(|p| p.slot == r.slot))
        {
            return Err(EngineError(format!(
                "a round of {} rows names slot {} twice (row {i} again)",
                rows.len(),
                r.slot
            )));
        }
        let mut sent = Vec::with_capacity(rows.len());
        for r in rows.iter_mut() {
            let draw = match r.draw.as_mut() {
                Some(d) => Some(RowDraw {
                    history: d.history.to_vec(),
                    sampler: d.sampler.take().ok_or_else(|| {
                        EngineError(format!(
                            "slot {}: a sampled row without its sampler",
                            r.slot
                        ))
                    })?,
                    best: d.best,
                }),
                None => None,
            };
            sent.push(SlotPassRow {
                slot: r.slot,
                last: r.last,
                out: std::mem::take(r.out),
                drafted: Drafted::default(),
                draw,
            });
        }
        let reply = self.ask(Cmd::PassSlots(sent))?;
        let Extra::PassSlots(mut back) = reply.extra else {
            return Err(EngineError(
                "the engine thread answered a pass of several slots with no rows".to_owned(),
            ));
        };
        let mut changed = None;
        for (row, back) in rows.iter_mut().zip(back.iter_mut()) {
            row.drafted = back.drafted;
            *row.out = std::mem::take(&mut back.out);
            if let (Some(to), Some(from)) = (row.draw.as_mut(), back.draw.take()) {
                if from.history != to.history {
                    changed = Some(row.slot);
                }
                *to.sampler = Some(from.sampler);
            }
        }
        reply.result.map_err(EngineError)?;
        if let Some(slot) = changed {
            return Err(EngineError(format!(
                "slot {slot}: a sampled pass handed back another history"
            )));
        }
        Ok(())
    }
}

/// A command that failed on the engine thread: its words, and the slot whose
/// growth was refused before anything of another slot ran ([`refused_slot`]).
#[derive(Debug, PartialEq, Eq)]
struct Failed {
    why: String,
    refused: Option<RefusedGrowth>,
}

impl Failed {
    /// `e`, met inside a call, in the words `say` puts around it, its kind
    /// kept. Part of the call may have run.
    fn of(e: &(dyn std::error::Error + 'static), say: impl FnOnce(String) -> String) -> Failed {
        Failed {
            why: say(e.to_string()),
            refused: refused_slot(e).map(|slot| RefusedGrowth { slot, unrun: false }),
        }
    }
}

/// A failure of no kind the server answers by itself.
impl From<String> for Failed {
    fn from(why: String) -> Failed {
        Failed { why, refused: None }
    }
}

/// The card's error in the chain of `e` that comes first, a session's error
/// read as the card's it is (`app::SessionError::card`, which its source
/// skips): what the call failed with, not that error's own cause.
fn card_error<'e>(e: &'e (dyn std::error::Error + 'static)) -> Option<&'e GpuError> {
    std::iter::successors(Some(e), |e| e.source()).find_map(|e| {
        let session = || e.downcast_ref::<app::SessionError>()?.card();
        e.downcast_ref::<GpuError>().or_else(session)
    })
}

/// The slot whose growth `e` says was refused (`GpuError::SlotRoom`), read off
/// [`card_error`]: a refusal the fault word was read behind
/// (`GpuError::Fault`) is the fault's.
fn refused_slot(e: &(dyn std::error::Error + 'static)) -> Option<usize> {
    match card_error(e) {
        Some(GpuError::SlotRoom { slot, .. }) => Some(*slot),
        _ => None,
    }
}

/// [`Seat::grow`] of `slots` for their `next` call, a refusal with its slot,
/// which ran nothing.
fn grown<S: Seat + ?Sized>(g: &mut S, slots: &[usize], next: Upcoming) -> Result<(), Failed> {
    g.grow(slots, next).map_err(|e| {
        let f = Failed::of(&*e, |e| {
            format!("before a {next:?} of slots {slots:?}: {e}")
        });
        let refused = f.refused.map(|r| RefusedGrowth { unrun: true, ..r });
        Failed { refused, ..f }
    })
}

/// [`grown`] for every row the call `cmd` writes on the slot `selected`, so
/// that a refusal finds nothing of it run; a command that writes none, or more
/// than the context has left (which the call refuses by name), asks nothing.
fn room_for<S: Seat>(g: &mut S, selected: Option<usize>, cmd: &Cmd) -> Result<(), Failed> {
    let next = match cmd {
        Cmd::Next { .. } => Upcoming::Step,
        Cmd::Prefill(ids)
        | Cmd::PrefillMedia(ids, _)
        | Cmd::NextAfter { ids, .. }
        | Cmd::PrefillNext { ids, .. } => Upcoming::Rows(ids.len()),
        _ => return Ok(()),
    };
    let rows = match next {
        Upcoming::Rows(n) => n,
        Upcoming::Step | Upcoming::Pass => 1,
    };
    if rows == 0 || g.pos() + rows > g.ctx_max() {
        return Ok(());
    }
    grown(g, selected.as_slice(), next)
}

/// The logits buffer lent with a `cmd` that does not run, which goes back with
/// its reply.
fn lent_row(cmd: Cmd) -> Option<Vec<f32>> {
    match cmd {
        Cmd::Next { logits, .. }
        | Cmd::NextAfter { logits, .. }
        | Cmd::PrefillNext { logits, .. } => logits,
        _ => None,
    }
}

/// Whether a feed of `n` ids may start at `g`'s position: at least one, and
/// all inside the context.
fn check_feed<S: Seat>(g: &S, n: usize) -> Result<(), String> {
    if n == 0 {
        return Err("prefill: no ids to feed".into());
    }
    if g.pos() + n > g.ctx_max() {
        return Err(format!(
            "prefill: position {} + {n} ids exceed the context {}",
            g.pos(),
            g.ctx_max()
        ));
    }
    Ok(())
}

/// A pass on `g`, refused before it runs when its rows do not fit the
/// context; one that keeps no token or more than its rows is the seat's
/// defect, named.
fn pass<S: Seat + ?Sized>(g: &mut S, last: u32, out: &mut Vec<u32>) -> Result<Drafted, String> {
    let rows = g.pass_rows();
    if g.pos() + rows > g.ctx_max() {
        return Err(format!(
            "a pass of {rows} rows from position {} passes the context {}",
            g.pos(),
            g.ctx_max()
        ));
    }
    let d = g.pass(last, out).map_err(|e| e.to_string())?;
    if out.is_empty() || out.len() > rows {
        return Err(format!("a pass of {rows} rows kept {} tokens", out.len()));
    }
    Ok(d)
}

/// A sampled pass on `g` ([`Seat::pass_sampled`]), refused before it runs as
/// [`pass`] refuses one; a seat that keeps no id or more than its rows, or
/// hands `history` back changed, is the seat's defect, named.
fn pass_sampled<S: Seat + ?Sized>(
    g: &mut S,
    last: u32,
    history: &mut Vec<u32>,
    sampler: &mut serve::Sampler,
    best: Option<usize>,
    out: &mut Vec<u32>,
) -> Result<Drafted, String> {
    let rows = g.pass_rows();
    if g.pos() + rows > g.ctx_max() {
        return Err(format!(
            "a pass of {rows} rows from position {} passes the context {}",
            g.pos(),
            g.ctx_max()
        ));
    }
    let given = history.len();
    let d = g
        .pass_sampled(last, history, sampler, best, out)
        .map_err(|e| e.to_string())?;
    if out.is_empty() || out.len() > rows {
        return Err(format!("a pass of {rows} rows kept {} tokens", out.len()));
    }
    if history.len() != given {
        return Err(format!(
            "a sampled pass handed back a history of {} ids, given {given}",
            history.len()
        ));
    }
    Ok(d)
}

/// The sampler a [`Link::pass_sampled`] hands back when the engine thread
/// ended holding the request's own: it refuses by name if anything draws
/// from it.
fn lost_sampler() -> serve::Sampler {
    Box::new(|_: &[f32], _: &[u32]| -> u32 {
        panic!("this request's sampler ended with the engine thread")
    })
}

/// One command on the engine thread, and the logits buffer a `Next` was lent,
/// handed back whatever the result.
fn serve_cmd<S: Seat>(
    g: &mut S,
    cmd: Cmd,
    n_vocab: usize,
) -> (Result<u32, Failed>, Option<Vec<f32>>) {
    let at = g.pos();
    let result = match cmd {
        Cmd::Prefill(ids) => {
            let refuse =
                |e: String| format!("prefill of {} ids from position {at}: {e}", ids.len());
            check_feed(g, ids.len())
                .map_err(|e| refuse(e).into())
                .and_then(|()| {
                    g.prompt_call(&ids, CallEnd::Unread)
                        .map(|_| 0)
                        .map_err(|e| Failed::of(&*e, refuse))
                })
        }
        Cmd::PrefillMedia(ids, feeds) => {
            let refuse = |e: String| {
                format!(
                    "prefill of {} ids with {} image(s) from position {at}: {e}",
                    ids.len(),
                    feeds.len()
                )
            };
            check_feed(g, ids.len())
                .map_err(|e| refuse(e).into())
                .and_then(|()| {
                    g.prefill_media(&ids, &feeds)
                        .map_err(|e| Failed::of(&*e, refuse))
                })
        }
        Cmd::Next { last, mut logits } => {
            let arg = next_row(g, last, logits.as_deref_mut(), n_vocab);
            return (arg, logits);
        }
        Cmd::LastLogits { mut logits } => {
            let res = match logits.as_deref_mut() {
                Some(row) if row.len() == n_vocab => g
                    .logits_into(row)
                    .map(|()| 0)
                    .map_err(|e| format!("last logits at position {at}: {e}").into()),
                Some(row) => Err(format!(
                    "last logits at position {at}: buffer holds {}, vocab is {n_vocab}",
                    row.len()
                )
                .into()),
                None => Err(format!("last logits at position {at}: no logits buffer lent").into()),
            };
            return (res, logits);
        }
        Cmd::NextAfter { ids, mut logits } => {
            let arg = prefill_row(g, &ids, logits.as_deref_mut(), n_vocab, S::prefill_row);
            return (arg, logits);
        }
        Cmd::PrefillNext { ids, mut logits } => {
            let arg = prefill_row(g, &ids, logits.as_deref_mut(), n_vocab, S::prefill_next);
            return (arg, logits);
        }
        Cmd::Marks(marks) => {
            g.marks(&marks);
            Ok(0)
        }
        Cmd::PromptEnds(end) => g
            .prompt_ends(end)
            .map(|()| 0)
            .map_err(|e| format!("the end {end} of the prompt at position {at}: {e}").into()),
        Cmd::Part {
            call,
            at: from,
            marks,
        } => {
            let refuse = |e: String| {
                let (first, end) = (call.start, call.end);
                format!("the part from {from} of the prompt call {first}..{end}: {e}")
            };
            g.prompt_part(call.clone(), from, &marks)
                .map_err(|e| refuse(e.to_string()).into())
                .and_then(|end| {
                    u32::try_from(end)
                        .map_err(|_| refuse(format!("its end {end} passes u32")).into())
                })
        }
        Cmd::Reset => g
            .reset()
            .map(|()| 0)
            .map_err(|e| format!("reset at position {at}: {e}").into()),
        Cmd::Select(slot) => g
            .select(slot)
            .map(|()| 0)
            .map_err(|e| format!("select of slot {slot}: {e}").into()),
        Cmd::Rollback(pos) if pos as usize == at => Ok(0),
        Cmd::Rollback(pos) => g
            .rollback(pos)
            .map(|()| 0)
            .map_err(|e| format!("rollback to position {pos} from {at}: {e}").into()),
        Cmd::Keep(..)
        | Cmd::Splits { .. }
        | Cmd::Save
        | Cmd::SaveSize
        | Cmd::ReadSaved(..)
        | Cmd::SaveBegin
        | Cmd::SavePoll(_)
        | Cmd::SaveWait(_)
        | Cmd::Resume(_)
        | Cmd::ResumePrefix(..)
        | Cmd::ShareKeep(..)
        | Cmd::Share(..)
        | Cmd::SaveState(_)
        | Cmd::RestoreState(_)
        | Cmd::NextAhead { .. }
        | Cmd::Pass { .. }
        | Cmd::PassSampled { .. }
        | Cmd::StepSlots(..)
        | Cmd::PassSlots(..)
        | Cmd::YieldRoom
        | Cmd::IdleCovers(..)
        | Cmd::HostReads(..)
        | Cmd::PlainPasses(_)
        | Cmd::ResidencyReset
        | Cmd::GaveBack
        | Cmd::Close => Err(
            "a keep, split, pass, step or pass of several slots, save, resume, slot file's save \
             or restore, give-back read, yield, host-read question, plain-pass switch, residency \
             reset or close of \
             the seat reached the step loop; the engine thread answers it"
                .to_owned()
                .into(),
        ),
        Cmd::Pos => Ok(0),
    };
    (result, None)
}

/// One step and, into `row`, the target's logits of it ([`Seat::step_row`]).
/// The row is checked here: one of the wrong length is refused before the
/// step runs, and one holding a NaN is the step's error, not the sampler's to
/// absorb.
fn next_row<S: Seat>(
    g: &mut S,
    last: u32,
    row: Option<&mut [f32]>,
    n_vocab: usize,
) -> Result<u32, Failed> {
    if let Some(row) = row.as_ref()
        && row.len() != n_vocab
    {
        let at = g.pos();
        return Err(format!(
            "a logits buffer of {} at position {at}, the vocabulary has {n_vocab}",
            row.len()
        )
        .into());
    }
    next_lent_row(g, last, row)
}

/// The token a prompt call ending as `end` gives the server: the argmax it
/// read, 0 for an unread call (whose value nothing reads), refused by name
/// when a call that runs the head read none.
pub fn call_token(end: CallEnd, next: Option<u32>) -> Result<u32, GateError> {
    match (next, end.head()) {
        (Some(t), _) => Ok(t),
        (None, false) => Ok(0),
        (None, true) => {
            Err(format!("a {end:?} prompt call read no token after its last id").into())
        }
    }
}

/// Where a prompt call may end a part, for a seat whose body leaves one call's bits and checkpoints
/// however the call is cut on a grid of positions: [`Seat::prompt_passes`] is [`PartGrid::every`],
/// [`Seat::prompt_part`] is [`PartGrid::end`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartGrid {
    /// A cut falls on a multiple of this.
    pub every: usize,
    /// The fewest ids on either side of a cut.
    pub least: usize,
}

impl PartGrid {
    /// The end of the part from `at` of a call that ends at `to`: the first position of the grid
    /// with [`PartGrid::least`] ids of the call or more on either side, else `to`.
    #[must_use]
    pub fn end(self, at: usize, to: usize) -> usize {
        let cut = (at + self.least).next_multiple_of(self.every.max(1));
        if cut + self.least <= to { cut } else { to }
    }
}

/// [`Seat::prefill_row`]'s default: the unread call ([`CallEnd::Unread`]) of all but the last of
/// `ids` (none for one id) and [`Seat::step`], or [`Seat::step_row`] into
/// `row`, of the last.
pub fn prefill_then_step<S: Seat + ?Sized>(
    g: &mut S,
    ids: &[u32],
    row: Option<&mut [f32]>,
) -> Result<u32, GateError> {
    let Some((&last, run)) = ids.split_last() else {
        return Err("a prefill and its step of no ids".into());
    };
    if !run.is_empty() {
        g.prompt_call(run, CallEnd::Unread)?;
    }
    match row {
        Some(row) => g.step_row(last, row),
        None => g.step(last),
    }
}

/// [`Seat::prefill_next`] of a seat whose body may fold a prompt's last id
/// into its call: where `closes`, one closing call ([`CallEnd::Close`]) with
/// the row read after it ([`Seat::logits_into`]); else
/// [`prefill_then_step`].
pub fn prefill_closing<S: Seat + ?Sized>(
    g: &mut S,
    ids: &[u32],
    row: Option<&mut [f32]>,
    closes: bool,
) -> Result<u32, GateError> {
    if !closes {
        return prefill_then_step(g, ids, row);
    }
    let next = g.prompt_call(ids, CallEnd::Close)?;
    if let Some(row) = row {
        g.logits_into(row)?;
    }
    Ok(next)
}

/// `ids` and the step of the last by `call` ([`Seat::prefill_row`] or
/// [`Seat::prefill_next`]), checked as a prefill's feed and a step's row are:
/// a row of the wrong length or a feed past the context is refused before the
/// call runs, and a row holding a NaN is the call's error.
fn prefill_row<S: Seat>(
    g: &mut S,
    ids: &[u32],
    row: Option<&mut [f32]>,
    n_vocab: usize,
    call: impl FnOnce(&mut S, &[u32], Option<&mut [f32]>) -> Result<u32, GateError>,
) -> Result<u32, Failed> {
    let at = g.pos();
    let refuse = |e: String| format!("{} ids and a step from position {at}: {e}", ids.len());
    if let Some(row) = row.as_ref()
        && row.len() != n_vocab
    {
        return Err(refuse(format!(
            "a logits buffer of {}, the vocabulary has {n_vocab}",
            row.len()
        ))
        .into());
    }
    check_feed(g, ids.len()).map_err(refuse)?;
    let Some(row) = row else {
        return call(g, ids, None).map_err(|e| Failed::of(&*e, refuse));
    };
    let arg = call(g, ids, Some(&mut *row)).map_err(|e| Failed::of(&*e, refuse))?;
    if let Some(i) = row.iter().position(|v| v.is_nan()) {
        return Err(refuse(format!("logit {i} is NaN")).into());
    }
    Ok(arg)
}

/// [`next_row`] over a row the link already checked against the vocabulary
/// and lent as its own scratch, so the length guard there cannot fire: the
/// ctx-full and NaN guards stay, as a round's rows need them too
/// ([`step_rows_in_turn`]).
fn next_lent_row<S: Seat + ?Sized>(
    g: &mut S,
    last: u32,
    row: Option<&mut [f32]>,
) -> Result<u32, Failed> {
    let at = g.pos();
    let refuse = |e: String| format!("step at position {at}: {e}");
    if at >= g.ctx_max() {
        return Err(refuse(format!("step: the context {} is full", g.ctx_max())).into());
    }
    let Some(row) = row else {
        return g.step(last).map_err(|e| Failed::of(&*e, refuse));
    };
    let arg = g.step_row(last, row).map_err(|e| Failed::of(&*e, refuse))?;
    if let Some(i) = row.iter().position(|v| v.is_nan()) {
        return Err(format!("logit {i} is NaN after position {at}").into());
    }
    Ok(arg)
}

/// The fallback round of several slots' steps ([`Seat::step_slots`]'s
/// default): a select and a step a row, in row order — one command, not two
/// round trips a row. A row that fails ends the round there; the error is
/// the server's to die on. A seat that counts its rounds
/// ([`Seat::step_stats`]) prints the `slots round` record: the fallback's
/// passes are its rows.
pub fn step_rows_in_turn<S: Seat + ?Sized>(g: &mut S, rows: &mut [SlotStep]) -> Result<(), String> {
    let mut failed = None;
    for r in rows.iter_mut() {
        let run = g
            .select(r.slot)
            .map_err(|e| e.to_string())
            .and_then(|()| next_lent_row(g, r.last, r.logits.as_deref_mut()).map_err(|f| f.why));
        match run {
            Ok(next) => r.next = next,
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    if failed.is_none() && g.step_stats() {
        crate::record::slots_round("step", rows.len(), rows.len(), g.slots()).eprint();
    }
    failed.map_or(Ok(()), Err)
}

/// The fallback round of several slots' drafted passes ([`Seat::pass_slots`]'s
/// default): a select and a pass a row, in row order. A row that fails ends
/// the round there; the error is the server's to die on. A seat that counts
/// its rounds ([`Seat::step_stats`]) prints the `slots round` record: the
/// fallback's passes are its rows.
pub fn pass_rows_in_turn<S: Seat + ?Sized>(
    g: &mut S,
    rows: &mut [SlotPassRow],
) -> Result<(), String> {
    let mut failed = None;
    for r in rows.iter_mut() {
        let at = g.pos();
        let run = g.select(r.slot).map_err(|e| e.to_string()).and_then(|()| {
            r.out.clear();
            match r.draw.as_mut() {
                None => pass(g, r.last, &mut r.out),
                Some(d) => pass_sampled(
                    g,
                    r.last,
                    &mut d.history,
                    &mut d.sampler,
                    d.best,
                    &mut r.out,
                ),
            }
            .map_err(|e| format!("pass at position {at}: {e}"))
        });
        match run {
            Ok(d) => r.drafted = d,
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    if failed.is_none() && g.step_stats() {
        crate::record::slots_round("pass", rows.len(), rows.len(), g.slots()).eprint();
    }
    failed.map_or(Ok(()), Err)
}

/// The server's call of one slot `cmd` is, as its `slot call` record names
/// it ([`crate::record::slot_call`]): `step` its `next`, `pass` its
/// `advance`, `sampled` its `advance_sampled`; `None` for every other
/// command.
fn one_slot_call(cmd: &Cmd) -> Option<&'static str> {
    match cmd {
        Cmd::Next { .. } | Cmd::NextAhead { .. } | Cmd::PrefillNext { .. } => Some("step"),
        Cmd::Pass { .. } => Some("pass"),
        Cmd::PassSampled { .. } => Some("sampled"),
        _ => None,
    }
}

/// A seat that counts its rounds ([`Seat::step_stats`]) and serves several
/// slots prints the `slot call` record of each call of one slot it ran,
/// `call` ([`one_slot_call`]), on `selected`, the slot the server's last
/// select named: beside the `slots round` record of a round of several, the
/// log shows how each of the server's rows ran. A call with no slot named
/// since a round of several breaks the server's select contract
/// (`serve::Engine::step_slots`) and is refused by name: the record would
/// guess its slot.
fn count_call<S: Seat + ?Sized>(g: &S, call: &str, selected: Option<usize>) -> Result<(), String> {
    if !g.step_stats() || g.slots() < 2 {
        return Ok(());
    }
    let slot = selected.ok_or_else(|| {
        format!(
            "a {call} of one slot after a round of several slots with no select since: the \
             server selects before its next call of one slot"
        )
    })?;
    crate::record::slot_call(call, slot, g.slots()).eprint();
    Ok(())
}

/// The selected slot's state as a value ([`Seat::snapshot`]), on the engine
/// thread; a failure with its kind ([`seat_failure`]).
fn snapshot_of<S: Seat + ?Sized>(g: &mut S) -> Result<Arc<dyn Saved>, StateError> {
    let at = g.pos();
    g.snapshot()
        .map_err(|e| seat_failure(&*e, format!("snapshot at position {at}")))
}

/// A cache file entry's bytes ([`Seat::read_saved`]), on the engine thread; a failure with its kind
/// ([`seat_failure`]).
fn read_saved_of<S: Seat + ?Sized>(
    g: &mut S,
    bytes: Vec<u8>,
    n_tokens: usize,
) -> Result<Arc<dyn Saved>, StateError> {
    g.read_saved(bytes, n_tokens)
}

fn snapshot_size_of<S: Seat + ?Sized>(g: &mut S) -> Result<Option<u64>, StateError> {
    let at = g.pos();
    g.snapshot_size()
        .map_err(|e| seat_failure(&*e, format!("snapshot size at position {at}")))
}

/// `state` back into the selected slot ([`Seat::resume`]), on the engine
/// thread; a failure with its kind ([`seat_failure`]).
fn resume_of<S: Seat + ?Sized>(g: &mut S, state: &dyn Saved) -> Result<(), StateError> {
    g.resume(state).map_err(|e| {
        let what = format!("resume of a state of {} positions", state.n_tokens());
        kept_fatal(g, seat_failure(&*e, what))
    })
}

/// The selected slot's state as a value whose copy may still run
/// ([`Seat::snapshot_begin`]), on the engine thread; a failure with its kind
/// ([`seat_failure`]).
fn begin_of<S: Seat + ?Sized>(g: &mut S) -> Result<Pending, StateError> {
    let at = g.pos();
    g.snapshot_begin()
        .map_err(|e| seat_failure(&*e, format!("snapshot begun at position {at}")))
}

/// The first `n` positions of `state` back into the selected slot
/// ([`Seat::resume_prefix`]), on the engine thread; a failure with its kind
/// ([`seat_failure`]).
fn resume_prefix_of<S: Seat + ?Sized>(
    g: &mut S,
    state: &dyn Saved,
    n: usize,
) -> Result<usize, StateError> {
    g.resume_prefix(state, n).map_err(|e| {
        let what = format!(
            "resume of the first {n} positions of a state of {} positions",
            state.n_tokens()
        );
        kept_fatal(g, seat_failure(&*e, what))
    })
}

/// The first `n` positions of slot `from` onto the selected slot
/// ([`Seat::share_prefix`]), on the engine thread; a failure with its kind
/// ([`seat_failure`]).
fn share_of<S: Seat + ?Sized>(
    g: &mut S,
    from: usize,
    n: usize,
) -> Result<SharedPrefix, StateError> {
    g.share_prefix(from, n).map_err(|e| {
        let what = format!("share of the first {n} positions of slot {from}");
        kept_fatal(g, seat_failure(&*e, what))
    })
}

/// `e`, the failure of a state put on a slot of `g`: a card with no memory for
/// it (`StateError::Full`) ends the server unless the seat says that the slot's
/// reset leaves nothing of the state ([`Seat::refused_put_resets`]).
fn kept_fatal<S: Seat + ?Sized>(g: &S, e: StateError) -> StateError {
    match e {
        StateError::Full(why) if !g.refused_put_resets() => StateError::Engine(EngineError(why)),
        e => e,
    }
}

/// A seat's failure of a prompt-cache state with `what` before it, as the
/// server's kind: a staging pool with no room for the state
/// (`bloomery_gpu::checkpoint::staging::NoRoom` anywhere in the chain) is
/// `NoRoom`, its three numbers one to one, which the server answers by giving
/// up its landed states, oldest first, until the copy fits; a refusal by name
/// (the chain's [`card_error`] of kind `State` or `Shape`, [`Seat::snapshot`])
/// is `Format`, the request's, which the server answers by keeping no state or
/// by resetting the slot; a card with no page for the state's rows (one of kind
/// `NoRoom` or `SlotRoom`) is `Full`, the request's too, which a later try may
/// pass where the seat is one a refused put leaves whole ([`kept_fatal`]), and
/// so is a `StateError::Full` that a seat's byte form answered; any other
/// failure — the card's, the driver's, a fault, an error of no known kind — is
/// `Engine`, which ends it.
pub fn seat_failure(e: &(dyn std::error::Error + 'static), what: String) -> StateError {
    let mut chain = std::iter::successors(Some(e), |e| e.source());
    if let Some(short) = chain.find_map(|e| e.downcast_ref::<NoRoom>()) {
        return StateError::NoRoom {
            need: short.need,
            held: short.held,
            lent: short.lent,
        };
    }
    let why = format!("{what}: {e}");
    if let Some(StateError::Full(_)) = e.downcast_ref::<StateError>() {
        return StateError::Full(why);
    }
    match card_error(e) {
        Some(GpuError::State { .. } | GpuError::Shape { .. }) => StateError::Format(why),
        Some(GpuError::NoRoom { .. } | GpuError::SlotRoom { .. }) => StateError::Full(why),
        _ => StateError::Engine(EngineError(why)),
    }
}

/// A failure of a slot file's byte form (`bloomery_gpu::checkpoint::bytes`) as
/// the server's kind: a refusal by name is the request's (`Format`), a failure
/// of the stream the file's (`Io`), a failure of the card's copy the engine's
/// ([`seat_failure`]) but for a page it had none of, and so is a restore whose
/// reset failed too: what the model holds is unknown.
pub fn byte_failure(e: Fail) -> StateError {
    match e {
        Fail::Refused(e) => StateError::Format(e.to_string()),
        Fail::Io(e) => StateError::Io(e),
        Fail::Card(e) => seat_failure(&e, "a slot file's card copy".to_owned()),
        e @ Fail::Reset { .. } => {
            StateError::Engine(EngineError(format!("a slot file's restore: {e}")))
        }
    }
}

/// A copy on a seat's save lane, as the cache's entry for its state waits for
/// it ([`Cached`]) and the server's [`Flight`] polls it.
pub trait Landing: Send + Sync {
    /// Whether the copy has landed; never waits.
    fn ready(&self) -> Result<bool, GpuError>;
    /// Waits for the copy to land and returns what it cost; the same answer
    /// on every call.
    fn land(&self) -> Result<Landed, GpuError>;
    /// The parts of the copy a call waits for alone, where it has any
    /// ([`Pending::with_front`]).
    fn parts(&self) -> Vec<FrontEnd> {
        Vec::new()
    }
}

/// What a copy on a lane cost, as the server notes it.
fn landed_of(c: SaveCost) -> Landed {
    Landed {
        copy_ms: c.copy_ms,
        slot_ms: c.slot_ms,
        front_ms: c.front_ms,
        calls: c.calls,
        alloc_ms: c.alloc_ms,
    }
}

impl<T: Send + Sync> Landing for Saving<T> {
    fn ready(&self) -> Result<bool, GpuError> {
        Saving::ready(self)
    }

    fn land(&self) -> Result<Landed, GpuError> {
        Saving::land(self).map(landed_of)
    }

    fn parts(&self) -> Vec<FrontEnd> {
        Saving::parts(self).cloned().collect()
    }
}

impl Landing for LaneCopy {
    fn ready(&self) -> Result<bool, GpuError> {
        LaneCopy::ready(self)
    }

    fn land(&self) -> Result<Landed, GpuError> {
        LaneCopy::land(self).map(landed_of)
    }

    fn parts(&self) -> Vec<FrontEnd> {
        LaneCopy::parts(self).cloned().collect()
    }
}

/// The server's flight of a copy on a seat's lane: its failure's kind as
/// [`seat_failure`] reads it.
struct Flying(Arc<dyn Landing>);

impl Flying {
    fn failed(e: &GpuError) -> StateError {
        seat_failure(e, "the copy of a saved state".to_owned())
    }
}

impl Flight for Flying {
    fn poll(&self) -> Result<Option<Landed>, StateError> {
        if self.0.ready().map_err(|e| Flying::failed(&e))? {
            self.0.land().map(Some).map_err(|e| Flying::failed(&e))
        } else {
            Ok(None)
        }
    }

    fn wait(&self) -> Result<Landed, StateError> {
        self.0.land().map_err(|e| Flying::failed(&e))
    }
}

/// A part of a [`Flying`] copy, whose cost is the whole copy's.
struct FlyingFront(FrontEnd);

impl Flight for FlyingFront {
    fn poll(&self) -> Result<Option<Landed>, StateError> {
        let ready = self.0.ready().map_err(|e| Flying::failed(&e))?;
        Ok(ready.then(Landed::default))
    }

    fn wait(&self) -> Result<Landed, StateError> {
        self.0.wait().map_err(|e| Flying::failed(&e))?;
        Ok(Landed::default())
    }
}

/// A body's sequence state `S` as the server's prompt cache holds it, with the
/// seat's own side `D` of it (the draft's parked side, or `()`): the one
/// [`Saved`] of every seat whose state sits on `bloomery_gpu`'s `SeqView`.
/// The cache ranks it by the body's rule, every position it holds or the
/// point it carries at or below the shared prefix. A state taken on a save
/// lane ([`begin`]) may still be copying: the body's side is reached only
/// through [`Cached::body`], which waits for the copy first, so no resume
/// reads a state the lane is writing.
pub struct Cached<S, D> {
    body: S,
    /// The seat's side of the state, taken on the engine thread at the save.
    pub draft: D,
    landing: Option<Arc<dyn Landing>>,
    /// The state's byte form for a cache file ([`Saved::write_state`]), when the seat has one.
    put: Option<PutBytes<S, D>>,
}

/// A seat's byte form of its cached state (`serve::Saved::write_state`): the body's state and the
/// seat's side of it written to `out`; the bytes written. The form is the one the seat's
/// [`Seat::read_saved`] reads.
pub type PutBytes<S, D> = fn(&S, &D, &mut dyn Write) -> Result<u64, StateError>;

impl<S: SeqView> Cached<S, ()> {
    /// A cache file entry's bytes as a state of `n_tokens` positions, `take` the body's reader of them
    /// and `put` its byte form: refused by name where `take` refuses them, for bytes that run on past
    /// the state or end short, and for a state of other positions than the entry's.
    pub fn read_entry(
        mut bytes: &[u8],
        n_tokens: usize,
        take: impl FnOnce(&mut Take<'_>) -> Result<S, Fail>,
        put: PutBytes<S, ()>,
    ) -> Result<Arc<dyn Saved>, StateError> {
        let mut r = Take::new(&mut bytes);
        let seq = take(&mut r).map_err(byte_failure)?;
        r.end().map_err(byte_failure)?;
        if seq.positions() as usize != n_tokens {
            return Err(StateError::Format(format!(
                "the state holds {} positions; the entry says {n_tokens}",
                seq.positions()
            )));
        }
        Ok(Arc::new(Cached::landed(seq, ()).with_put(put)))
    }
}

impl<S: SeqView, D: Send + Sync + 'static> Cached<S, D> {
    /// A state taken on the request path: landed already.
    pub fn landed(body: S, draft: D) -> Cached<S, D> {
        Cached {
            body,
            draft,
            landing: None,
            put: None,
        }
    }

    /// This state with its byte form, so a cache file can keep it ([`Saved::write_state`]).
    #[must_use]
    pub fn with_put(mut self, put: PutBytes<S, D>) -> Cached<S, D> {
        self.put = Some(put);
        self
    }

    /// `state` as this seat's, refused by name for a state another seat took
    /// (`whose` names the seat's body).
    pub fn of<'a>(state: &'a dyn Saved, whose: &str) -> Result<&'a Cached<S, D>, GateError> {
        state
            .as_any()
            .downcast_ref::<Cached<S, D>>()
            .ok_or_else(|| format!("a saved state that is not {whose}").into())
    }

    /// The body's state once its copy has landed, waited for here: the one
    /// way to read it.
    pub fn body(&self) -> Result<&S, GateError> {
        if let Some(l) = &self.landing {
            l.land()?;
        }
        Ok(&self.body)
    }
}

impl<S: SeqView, D: Send + Sync + 'static> Saved for Cached<S, D> {
    fn n_tokens(&self) -> usize {
        self.body.positions() as usize
    }

    fn n_bytes(&self) -> u64 {
        self.body.bytes() as u64
    }

    fn keepable(&self, n: usize) -> usize {
        self.body.keep_point(u32::try_from(n).unwrap_or(u32::MAX)) as usize
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    /// The seat's byte form of the state, the copy waited for first; a seat with none refuses with
    /// `Unsupported`.
    fn write_state(&self, out: &mut dyn Write) -> Result<u64, StateError> {
        let Some(put) = self.put else {
            return Err(StateError::Unsupported("a cache file entry"));
        };
        let body = self.body().map_err(|e| {
            StateError::Engine(EngineError(format!("the state's copy failed: {e}")))
        })?;
        put(body, &self.draft, out)
    }
}

/// [`Seat::snapshot_begin`] over a body's save on its lane: `copy` is what the
/// body's async save answered, its state and the copy's [`Landing`] or the
/// pool's [`NoRoom`], which goes up as the seat's error for the server to
/// read ([`seat_failure`]: evict, retry, then the request path); `side` is
/// the seat's part of the state, taken once the copy is begun. A request goes
/// on once the parts of the copy that read what it writes have landed
/// ([`Landing::parts`]).
pub fn begin<S: SeqView, D: Send + Sync + 'static>(
    copy: Result<(S, Arc<dyn Landing>), NoRoom>,
    side: impl FnOnce() -> Result<D, GateError>,
) -> Result<Pending, GateError> {
    begin_with(copy, side, None)
}

/// [`begin`] whose state carries its byte form `put` ([`Cached::with_put`]).
pub fn begin_with<S: SeqView, D: Send + Sync + 'static>(
    copy: Result<(S, Arc<dyn Landing>), NoRoom>,
    side: impl FnOnce() -> Result<D, GateError>,
    put: Option<PutBytes<S, D>>,
) -> Result<Pending, GateError> {
    let (body, landing) = copy.map_err(GateError::from)?;
    let cached = Cached {
        body,
        draft: side()?,
        landing: Some(Arc::clone(&landing)),
        put,
    };
    let parts = landing.parts();
    let pending = Pending::new(Arc::new(cached), Arc::new(Flying(landing)));
    Ok(parts.into_iter().fold(pending, |p, part| {
        p.with_front(part.keeps() as usize, Arc::new(FlyingFront(part)))
    }))
}

/// What a seat gives [`put_back`]: the body's state and the seat's side of
/// it as [`Cached`] holds them, and the three steps of the seat's draft that
/// go around the body's restore.
pub trait PutBack {
    /// The body's sequence state, as [`Cached`] holds it.
    type Body: SeqView;
    /// The seat's side of a saved state (the draft's parked side, or `()`).
    type Side: Send + Sync + 'static;

    /// Refused by name unless a state whose side is `side` fits this seat: a
    /// state saved with the draft on put back with it off, or the other way.
    fn takes(&self, side: &Self::Side) -> Result<(), GateError>;
    /// The session reset, and the selected slot's draft started over.
    fn reset_selected(&mut self) -> Result<(), GateError>;
    /// `side` back in the selected slot's draft: it joins the slot's next
    /// call where it left, or stays off for its parked why.
    fn unpark(&mut self, side: &Self::Side) -> Result<(), GateError>;
}

/// `state`, which a seat's [`Cached`] took (`whose` names its body), put back
/// into the selected slot: the state's copy waited for ([`Cached::body`]), the
/// seat's side checked ([`PutBack::takes`]), the session reset
/// ([`PutBack::reset_selected`]), `put` run on the seat with the body's state
/// (the model's whole or prefix restore, the positions it leaves the model
/// at), then the seat's side put back ([`PutBack::unpark`]). Refused by name
/// before the reset for a state another seat took or a side this seat does not
/// take; the body's own refusals come from `put`. The positions `put` left.
pub fn put_back<P: PutBack>(
    seat: &mut P,
    state: &dyn Saved,
    whose: &str,
    put: impl FnOnce(&mut P, &P::Body) -> Result<u32, GpuError>,
) -> Result<usize, GateError> {
    let saved = Cached::<P::Body, P::Side>::of(state, whose)?;
    let body = saved.body()?;
    seat.takes(&saved.draft)?;
    seat.reset_selected()?;
    let at = put(seat, body)?;
    seat.unpark(&saved.draft)?;
    Ok(at as usize)
}

/// The selected slot's state ([`Seat::save_state`]) written into the pipe
/// `chunks`, on the engine thread: its last chunk sent and its end dropped
/// before the reply, so the server's thread holds every byte when the
/// answer reaches it. The positions the seat stands at and the bytes it
/// wrote.
fn save_into<S: Seat + ?Sized>(
    g: &mut S,
    chunks: SyncSender<Vec<u8>>,
) -> Result<SavedState, StateError> {
    let at = g.pos();
    let mut w = PipeWriter {
        chunks,
        chunk: Vec::new(),
    };
    let n_bytes = g
        .save_state(&mut w)
        .map_err(|e| at_position(e, "save", at))?;
    w.flush()?;
    Ok(SavedState {
        n_tokens: at,
        n_bytes,
    })
}

/// The selected slot's state replaced from the pipe `chunks`
/// ([`Seat::restore_state`]), on the engine thread, the pipe's end dropped
/// before the reply: the positions restored and the bytes the seat read.
fn restore_from<S: Seat + ?Sized>(
    g: &mut S,
    chunks: Receiver<Vec<u8>>,
) -> Result<SavedState, StateError> {
    let at = g.pos();
    let mut r = PipeReader {
        chunks,
        chunk: Vec::new(),
        at: 0,
        bytes: 0,
    };
    let n_tokens = g
        .restore_state(&mut r)
        .map_err(|e| at_position(kept_fatal(g, e), "restore", at))?;
    Ok(SavedState {
        n_tokens,
        n_bytes: r.bytes,
    })
}

/// `e` with the command and the position the seat stood at when it is the
/// engine's; a refusal or a stream's error is the request's answer as the
/// seat gave it.
fn at_position(e: StateError, what: &str, at: usize) -> StateError {
    match e {
        StateError::Engine(EngineError(m)) => {
            StateError::Engine(EngineError(format!("{what} at position {at}: {m}")))
        }
        other => other,
    }
}

/// A `SaveState` or `RestoreState` reply's outcome, its kind as the seat
/// gave it; a reply without one is the engine thread's defect, named.
fn state_of(reply: Reply, what: &str) -> Result<SavedState, StateError> {
    match (reply.result, reply.extra) {
        (Ok(_), Extra::State(r)) => r,
        (Err(e), _) => Err(StateError::Engine(EngineError(e))),
        (Ok(_), _) => Err(StateError::Engine(EngineError(format!(
            "the engine thread answered a slot file's {what} with no outcome"
        )))),
    }
}

/// The answer of a slot file's state that crossed the pipe: the seat's
/// engine failure first (a failed model is never hidden behind the file),
/// then this thread's error of the stream (which closed the pipe, and so
/// caused whatever the seat answered after it), then the seat's answer.
fn settle(
    seat: Result<SavedState, StateError>,
    stream: io::Result<()>,
) -> Result<SavedState, StateError> {
    match (seat, stream) {
        (Err(e @ StateError::Engine(_)), _) => Err(e),
        (_, Err(e)) => Err(StateError::Io(e)),
        (r, Ok(())) => r,
    }
}

/// Every chunk of a save's pipe into `out`, until the engine thread drops
/// its end; the first error of `out` drops this end (the seat's next write
/// fails) and is returned.
fn drain(chunks: Receiver<Vec<u8>>, out: &mut dyn Write) -> io::Result<()> {
    for chunk in &chunks {
        out.write_all(&chunk)?;
    }
    Ok(())
}

/// `input` to its end into a restore's pipe, [`PIPE_CHUNK`] bytes a chunk,
/// this end dropped after it: the end of `input` reaches the seat as the
/// pipe's. A seat that stops reading drops its end, and the pump stops
/// there. An error of `input` is returned.
fn pump(input: &mut dyn Read, chunks: SyncSender<Vec<u8>>) -> io::Result<()> {
    loop {
        let mut chunk = Vec::with_capacity(PIPE_CHUNK);
        if (&mut *input)
            .take(PIPE_CHUNK as u64)
            .read_to_end(&mut chunk)?
            == 0
        {
            return Ok(());
        }
        if chunks.send(chunk).is_err() {
            return Ok(());
        }
    }
}

/// The engine thread's side of a save's pipe: bytes gathered into a chunk
/// of [`PIPE_CHUNK`], each full chunk sent, the last one by `flush`. A pipe
/// the server's thread closed is `BrokenPipe`.
struct PipeWriter {
    chunks: SyncSender<Vec<u8>>,
    chunk: Vec<u8>,
}

impl PipeWriter {
    fn send(&mut self) -> io::Result<()> {
        let chunk = std::mem::take(&mut self.chunk);
        self.chunks.send(chunk).map_err(|_| {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the server stopped taking the slot's state",
            )
        })
    }
}

impl Write for PipeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.chunk.capacity() == 0 {
            self.chunk.reserve_exact(PIPE_CHUNK);
        }
        let n = buf.len().min(PIPE_CHUNK - self.chunk.len());
        self.chunk.extend_from_slice(&buf[..n]);
        if self.chunk.len() == PIPE_CHUNK {
            self.send()?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.chunk.is_empty() {
            Ok(())
        } else {
            self.send()
        }
    }
}

/// The engine thread's side of a restore's pipe: the chunks the server's
/// thread read, in order, and the pipe's end as the stream's. `bytes`
/// counts what the seat read.
struct PipeReader {
    chunks: Receiver<Vec<u8>>,
    chunk: Vec<u8>,
    at: usize,
    bytes: u64,
}

impl Read for PipeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.at == self.chunk.len() {
            match self.chunks.recv() {
                Ok(c) => {
                    self.chunk = c;
                    self.at = 0;
                }
                Err(mpsc::RecvError) => return Ok(0),
            }
        }
        let n = buf.len().min(self.chunk.len() - self.at);
        buf[..n].copy_from_slice(&self.chunk[self.at..self.at + n]);
        self.at += n;
        self.bytes += n as u64;
        Ok(n)
    }
}

impl Engine for SeatEngine {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.vocab.clone()
    }

    /// The seat's ([`Seat::media_model`]), read once at the load: a shared
    /// handle, the same one every request thread prepares images on.
    fn media_model(&self) -> Option<SharedMediaModel> {
        self.media.clone()
    }

    /// The seat's ([`Seat::media_refusal`]), read once at the load.
    fn media_refusal(&self) -> Option<String> {
        self.media_refusal.clone()
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        if ids.is_empty() {
            return Ok(());
        }
        self.link.call(Cmd::Prefill(ids.to_vec())).map(|_| ())
    }

    /// The seat's ([`Seat::prefill_media`]) as one command on the engine
    /// thread; an empty feed takes [`Engine::prefill`]'s plain command.
    fn prefill_media(&mut self, ids: &[u32], media: &[MediaFeed]) -> Result<(), EngineError> {
        if ids.is_empty() {
            return Ok(());
        }
        if media.is_empty() {
            return self.prefill(ids);
        }
        self.link
            .call(Cmd::PrefillMedia(ids.to_vec(), media.to_vec()))
            .map(|_| ())
    }

    /// One command on the engine thread, for a seat that takes it ([`Seat::takes_prompt_end`]).
    fn prompt_ends(&mut self, end: usize) -> Result<(), EngineError> {
        if !self.takes_prompt_end {
            return Ok(());
        }
        self.link.call(Cmd::PromptEnds(end)).map(|_| ())
    }

    /// [`Engine::prefill`] or [`Engine::prefill_media`], the seat told the marks first where it takes them
    /// ([`Seat::takes_marks`]).
    fn prefill_marked(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
    ) -> Result<(), EngineError> {
        if ids.is_empty() {
            return Ok(());
        }
        self.tell_marks(marks)?;
        self.prefill_media(ids, media)
    }

    fn next(&mut self, last: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.link.next(last, logits_out)
    }

    /// Deferred logits readback is sound whenever `self.rows == 1`: every seat
    /// whose `step_row` differs from `step` followed by `logits_into` (`qwen3`,
    /// `glm`, `qwen38`, `hybrid`) does so only because an attached draft runs
    /// after the target's step, which sets `Seat::pass_rows() > 1` at load time.
    fn supports_deferred_logits(&self) -> bool {
        self.rows == 1
    }

    fn last_logits(&mut self, out: &mut [f32]) -> Result<(), EngineError> {
        self.link.last_logits(out)
    }

    fn next_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, Ahead), EngineError> {
        self.link.next_ahead(last, ahead)
    }

    /// One command on the engine thread ([`Seat::prefill_next`]) for a call
    /// that carries no image; one that does is [`Engine::prefill_media`] of
    /// all but the last id and [`Engine::next`] of the last.
    fn prefill_next(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let Some((&last, run)) = ids.split_last() else {
            return Err(EngineError("prefill_next of no ids".to_owned()));
        };
        if media.is_empty() {
            self.tell_marks(marks)?;
            return self.link.prefill_next(ids, logits_out);
        }
        self.prefill_marked(run, media, marks)?;
        let next = self.next(last, logits_out);
        // The rows before the step ran.
        let refused = self.link.refused.take();
        let part = refused.map(|r| RefusedGrowth { unrun: false, ..r });
        self.link.refused.set(part);
        next
    }

    /// The seat's ([`Seat::prompt_quantum`]), read once at the load.
    fn prompt_quantum(&self) -> Option<NonZeroUsize> {
        self.quantum
    }

    /// The seat's ([`Seat::prompt_passes`]), read once at the load.
    fn prompt_passes(&self) -> Option<NonZeroUsize> {
        self.passes
    }

    /// One command on the engine thread ([`Seat::prompt_part`]).
    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        marks: &[usize],
    ) -> Result<usize, EngineError> {
        let marks = marks.to_vec();
        let end = self.link.call(Cmd::Part { call, at, marks })?;
        Ok(end as usize)
    }

    /// One command on the engine thread ([`Seat::prefill_row`]).
    fn next_after(
        &mut self,
        ids: &[u32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        if ids.is_empty() {
            return Err(EngineError("next_after of no ids".to_owned()));
        }
        self.link.next_after(ids, logits_out)
    }

    fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        self.link.pass(last, out)
    }

    fn advance_rows(&self) -> usize {
        self.rows
    }

    /// One command ([`Cmd::PassSampled`]): the seat's sampled pass on the
    /// engine thread, the history and sampler back with the reply.
    fn advance_sampled(
        &mut self,
        last: u32,
        history: Vec<u32>,
        sampler: serve::Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, serve::Sampler) {
        self.link.pass_sampled(last, history, sampler, best, out)
    }

    /// The seat's declaration ([`Seat::drafts_sampled`]), read once at the
    /// spawn.
    fn drafts_sampled(&self) -> bool {
        self.drafts_sampled
    }

    /// The seat's declaration ([`Seat::snapshots_async`]), read once at the
    /// spawn.
    fn snapshots_async(&self) -> bool {
        self.snapshots_async
    }

    /// The seat's declaration ([`Seat::steps_answer_tail`]), read once at the
    /// spawn.
    fn steps_answer_tail(&self) -> bool {
        self.steps_answer_tail
    }

    /// The seat's slots ([`Seat::slots`]), read once at the spawn: the
    /// server serves this many sequences at once and steps them together.
    fn slots(&self) -> usize {
        self.slots
    }

    /// The seat's slot ([`Seat::select`]), forwarded to the thread: the
    /// exchange happens there, with every other call the seat runs.
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.link.call(Cmd::Select(slot)).map(|_| ())
    }

    /// What the last reply named ([`Reply::refused`]).
    fn refused_growth(&mut self) -> Option<RefusedGrowth> {
        self.link.refused.take()
    }

    fn yield_room(&mut self) -> Result<u64, EngineError> {
        let reply = self.link.ask(Cmd::YieldRoom)?;
        reply.result.map_err(EngineError)?;
        match reply.extra {
            Extra::Yielded(bytes) => Ok(bytes),
            _ => Err(EngineError(
                "the engine thread answered a yield with no bytes".to_owned(),
            )),
        }
    }

    fn idle_covers(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<bool, EngineError> {
        let cmd = Cmd::IdleCovers(ask, idle.to_vec());
        self.link.call(cmd).map(|covers| covers != 0)
    }

    fn host_reads(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<HostReads, EngineError> {
        let reply = self.link.ask(Cmd::HostReads(ask, idle.to_vec()))?;
        reply.result.map_err(EngineError)?;
        match reply.extra {
            Extra::HostReads(reads) => Ok(reads),
            _ => Err(EngineError(
                "the engine thread answered a host-read question with no bytes".to_owned(),
            )),
        }
    }

    fn plain_passes(&mut self, slot: usize) -> Result<bool, EngineError> {
        self.link.call(Cmd::PlainPasses(slot)).map(|on| on != 0)
    }

    /// One command for a round of several rows ([`serve::Engine`'s
    /// `step_slots`]): the thread selects and steps each row in order, on
    /// the seat, and the answers and requested logits rows come back with
    /// the one reply — not a select and a step round trip a row.
    fn step_slots(&mut self, rows: &mut [serve::SlotRow<'_>]) -> Result<(), EngineError> {
        self.link.step_slots(rows)
    }

    /// One command for a round of several drafted passes
    /// ([`serve::Engine`]'s `advance_slots`): the thread selects and passes
    /// each row in order, on the seat, and each row's kept ids and drafted
    /// counts come back with the one reply — not a select and a pass round
    /// trip a row.
    fn advance_slots(&mut self, rows: &mut [serve::SlotPass<'_>]) -> Result<(), EngineError> {
        self.link.pass_slots(rows)
    }

    /// The seat's declaration ([`Seat::slot_drafts`]), read once at the
    /// spawn: the server serves several slots of a drafting engine only when
    /// it holds.
    fn slot_drafts(&self) -> bool {
        self.slot_drafts
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        self.link.call(Cmd::Reset).map(|_| ())
    }

    /// The seat's total as it stands, asked of the engine thread each time: a reset reaches the
    /// seat through more than one command (a cut to 0, a restore from a slot file, a reset), so
    /// no total kept on this side stays right. A seat with no give-back is never asked.
    fn gave_back_bytes(&self) -> Option<u64> {
        if self.has_giveback {
            self.link.gave_back()
        } else {
            None
        }
    }

    fn residency_reset(&mut self) -> Result<Option<ResidencyReset>, EngineError> {
        let reply = self.link.ask(Cmd::ResidencyReset)?;
        reply.result.map_err(EngineError)?;
        match reply.extra {
            Extra::Residency(r) => Ok(r),
            _ => Err(EngineError(
                "the engine thread answered a residency reset with no report".to_owned(),
            )),
        }
    }

    fn close(&mut self) -> Result<(), EngineError> {
        self.link.call(Cmd::Close).map(|_| ())
    }

    /// The body's rule for the request's reply, asked on the engine thread
    /// (`spawn`'s `keep_for`). A
    /// thread that does not answer grants nothing: the caller resets, and the
    /// next call reports the thread.
    fn will_reply(&mut self, tokens: Option<usize>) {
        self.reply = tokens;
    }

    fn keepable(&self, n: usize) -> usize {
        match self.link.ask(Cmd::Keep(n, self.reply)).map(|r| r.result) {
            Ok(Ok(k)) => (k as usize).min(n),
            _ => 0,
        }
    }

    /// The body's rule, as `keepable` asks it; a thread that does not answer
    /// is named as the reason.
    fn keep_limit(&self, n: usize) -> Option<String> {
        match self.link.ask(Cmd::Keep(n, self.reply)) {
            Ok(Reply {
                extra: Extra::Why(why, _),
                ..
            }) => why,
            Ok(_) => Some("the engine thread answered a keep query with no rule".to_owned()),
            Err(e) => Some(e.0),
        }
    }

    /// The seat's [`Seat::keep_past`], asked beside the rule: none when the thread does not
    /// answer (the reason says why).
    fn keep_past(&self, n: usize) -> Option<usize> {
        match self.link.ask(Cmd::Keep(n, self.reply)) {
            Ok(Reply {
                extra: Extra::Why(_, past),
                ..
            }) => past,
            _ => None,
        }
    }

    fn cache_ram(&self) -> u64 {
        self.cache_ram
    }

    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        self.link.snapshot_size()
    }

    /// The seat's state ([`Link::snapshot`]): a refusal by name is the
    /// request's (the server keeps no state), any other failure fatal.
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        self.link.snapshot()
    }

    /// The state back into the seat ([`Link::resume`]): a refusal by name
    /// is the request's (the server drops the state and resets the slot),
    /// any other failure fatal.
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        self.link.resume(state)
    }

    /// A cache file entry's bytes held as a state ([`Link::read_saved`]): refused by name for a
    /// state of another model, layout or format, or `Unsupported` for a seat with no byte form.
    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        self.link.read_saved(state, n_tokens)
    }

    /// The seat's state with its copy in flight ([`Link::snapshot_begin`]).
    fn snapshot_begin(&self) -> Result<Pending, StateError> {
        self.link.snapshot_begin()
    }

    /// Whether `pending`'s copy has landed, asked on the engine thread.
    fn snapshot_poll(&self, pending: &Pending) -> Result<Option<Landed>, StateError> {
        self.link.flight(pending, false)
    }

    /// The wait for `pending`'s copy, on the engine thread.
    fn snapshot_wait(&self, pending: &Pending) -> Result<Landed, StateError> {
        self.link.flight(pending, true)?.ok_or_else(|| {
            StateError::Engine(EngineError(
                "the engine thread answered a wait for a copy with none landed".to_owned(),
            ))
        })
    }

    /// The first `n` positions of the state back into the seat
    /// ([`Link::resume_prefix`]).
    fn resume_prefix(&mut self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
        self.link.resume_prefix(state, n)
    }

    /// The seat's share rule ([`Seat::share_keep`]), asked on the engine
    /// thread; a thread that does not answer grants nothing.
    fn share_keepable(&self, from: usize, n: usize) -> usize {
        match self.link.ask(Cmd::ShareKeep(from, n)).map(|r| r.result) {
            Ok(Ok(k)) => (k as usize).min(n),
            _ => 0,
        }
    }

    /// Slot `from`'s prefix onto the selected slot ([`Link::share_prefix`]).
    fn share_prefix(&mut self, from: usize, n: usize) -> Result<SharedPrefix, StateError> {
        self.link.share_prefix(from, n)
    }

    /// The selected slot's state through the pipe ([`Seat::save_state`]),
    /// its kind carried: `Unsupported` is the server's 501, a refusal or
    /// the file's error the request's, an engine failure fatal.
    fn save_state(&self, out: &mut dyn Write) -> Result<SavedState, StateError> {
        self.link.save_state(out)
    }

    /// [`Engine::save_state`]'s way back ([`Seat::restore_state`]); a
    /// refusal leaves the slot to the server, which resets it.
    fn restore_state(&mut self, input: &mut dyn Read) -> Result<SavedState, StateError> {
        self.link.restore_state(input)
    }

    /// The body's cuts; a thread that does not answer cuts nowhere, and the
    /// next call reports the thread.
    fn prefill_splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
        let cmd = Cmd::Splits {
            first,
            end,
            marks: marks.to_vec(),
        };
        match self.link.ask(cmd) {
            Ok(Reply {
                extra: Extra::Splits(at),
                ..
            }) => at,
            _ => Vec::new(),
        }
    }

    /// The seat's ([`Seat::least_run`]), read once at the load.
    fn least_run(&self) -> usize {
        self.least_run
    }

    fn note(&self, note: &CacheNote) {
        (self.note)(note);
    }

    /// A cut to where the model stands is nothing to do: the thread answers
    /// it without a rollback.
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        let pos =
            u32::try_from(n).map_err(|_| EngineError(format!("cut to position {n}: past u32")))?;
        self.link.call(Cmd::Rollback(pos)).map(|_| ())
    }

    fn ctx_max(&self) -> usize {
        self.ctx_max
    }

    fn describe(&self) -> String {
        match self.link.ask(Cmd::Pos) {
            Ok(r) => format!("card={} position={}", self.card, r.pos),
            Err(e) => format!("card={} position unknown ({})", self.card, e.0),
        }
    }

    fn props_engine(&self) -> EngineProps {
        self.props.clone()
    }

    /// The process's engine waits ([`bloomery_gpu::waits`]), read here with
    /// no call to the seat's thread: the seat is the process's one engine.
    fn waits(&self) -> Waits {
        Waits {
            card: bloomery_gpu::waits::card_waited(),
            ple: bloomery_gpu::waits::ple_waited(),
        }
    }
}

impl Drop for SeatEngine {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop; the model is dropped there.
        self.link.tx = None;
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CardFacts, Cmd, Helper, HostFacts, Link, Machine, Reply, placement_props, plan_tiers,
        tiers_of,
    };
    use gguf::GgmlType;
    use model::placement::{KvBytes, ModelTensor, ModelTensors, Role, plan_with, workstation};
    use std::sync::mpsc;

    struct NoKv;
    impl KvBytes for NoKv {
        fn layer_bytes(&self, _: usize, _: u64) -> u64 {
            0
        }
    }

    /// `--no-mmproj` and `--no-mmproj-offload` have no value: the flag after either is read as itself, wherever the two
    /// stand, and a seat that takes no image flags refuses them by name. FAIL-first: a flag handed the next argument
    /// loses the `--plan` behind it, and last on the line it needs a value.
    #[test]
    fn a_flag_without_a_value_leaves_the_next_one_alone() {
        use super::SeatFlags;
        let parse = |args: &[&str], takes: bool| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            let mut own = Vec::new();
            SeatFlags::parse(&args, "usage", |f, v| {
                own.push((f.to_owned(), v.to_owned()));
                Ok(takes)
            })
            .map(|a| (a.plan_only, a.port, own))
            .map_err(|e| e.to_string())
        };
        for flag in ["--no-mmproj", "--no-mmproj-offload"] {
            for args in [
                [flag, "--plan", "--port", "8099"],
                ["--port", "8099", "--plan", flag],
            ] {
                let own = vec![(flag.to_owned(), String::new())];
                assert_eq!(parse(&args, true), Ok((true, 8099, own)), "{args:?}");
            }
            let refused = parse(&[flag, "--plan"], false).expect_err("no image flags");
            assert!(refused.contains(flag), "{refused}");
        }
    }

    /// A `cache reuse` record of a checkpoint restore says how far past the point the stores were
    /// written, between `held` and `reason`, and reads back by name: `past` is optional, so the
    /// line of an engine that names none (every other body) is the line it always was, and the
    /// record's reader gives `None` for it. Mutants: `past` left out of the line; the part placed
    /// after `reason`, which is text to the line's end.
    #[test]
    fn a_reuse_record_names_how_far_past_the_point_the_stores_were_written() {
        use super::reuse_record;
        use crate::record::{BLOOMERY_SERVE_INKLING2, CACHE_REUSE};
        use bloomery_record::Log;
        let with = reuse_record(
            (1_636, 4_119, 1_636, 4_120),
            Some(2_484),
            Some("checkpoint: back"),
        )
        .line();
        assert_eq!(
            with,
            "cache reuse common=1636 ask=4119 kept=1636 held=4120 past=2484 reason=checkpoint: back"
        );
        let without = reuse_record((40, 40, 38, 46), None, None).line();
        assert_eq!(
            without,
            "cache reuse common=40 ask=40 kept=38 held=46 reason=unstated"
        );
        let log = Log::of(&format!("{with}\n{without}"), BLOOMERY_SERVE_INKLING2);
        let rows = log.all(&CACHE_REUSE).expect("both records read whole");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].opt_u64("past"), Ok(Some(2_484)));
        assert_eq!(rows[0].text("reason"), Ok("checkpoint: back"));
        assert_eq!(rows[1].opt_u64("past"), Ok(None));
    }

    /// A one-layer model on the A6000 of a token table (64 × 100 f32, 25,600 B, the bytes a card
    /// holds of it as the file does), which the plan leaves on the host while the card holds no
    /// embedding, and an attention matrix and a norm on the card.
    fn table_model() -> (ModelTensors, Machine) {
        let tensor = |name: &str, layer, role, dims: Vec<u64>, file_bytes, gathered| ModelTensor {
            name: name.to_owned(),
            shard: 0,
            layer,
            role,
            ty: GgmlType::F32,
            dims,
            file_bytes,
            gathered_rows: gathered,
        };
        let model = ModelTensors {
            tensors: vec![
                tensor(
                    "table.weight",
                    None,
                    Role::TokenEmbedding,
                    vec![64, 100],
                    25_600,
                    Some(1),
                ),
                tensor(
                    "matrix.weight",
                    Some(0),
                    Role::Attention,
                    vec![64, 8],
                    2_048,
                    None,
                ),
                tensor("norm.weight", Some(0), Role::FfnNorm, vec![64], 256, None),
            ],
            layers: 1,
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        (model, workstation::plan_on(workstation::A6000, 1))
    }

    fn card(device: &str, bytes: u64) -> CardFacts {
        CardFacts {
            device: device.to_owned(),
            bytes,
            kv: bytes / 4,
            experts: 7,
        }
    }

    /// A helper hands back what its body returned, and a body that panicked is named by the
    /// thread it ran on, not by a lost channel.
    #[test]
    fn a_helper_returns_its_value_and_names_a_panic() {
        assert_eq!(Helper::start("sum", || 3 + 4).and_then(Helper::wait), Ok(7));
        let lost = Helper::<u8>::start("lost-body", || panic!("the body fails"))
            .and_then(Helper::wait)
            .expect_err("a panic ends the wait");
        assert_eq!(lost, "the lost-body thread panicked");
    }

    /// A plan's tiers are what its totals say and no more: a card tier per card, each with its
    /// device, bytes, KV and experts, a tier card after the stage cards; a host tier only where
    /// the host holds weights, its experts stated only when none lie on the NVMe tier; an `nvme`
    /// tier only where experts are paged, with its bytes alone; the plan's host tables on the
    /// device the load puts them on.
    #[test]
    fn a_plans_tiers_state_what_its_totals_hold() {
        let whole = HostFacts {
            bytes: 0,
            experts: 0,
            paged: 0,
        };
        let one = tiers_of(&[card("GPU0", 400)], 1, &whole);
        assert_eq!(
            one.len(),
            1,
            "a whole-card plan has the card tier alone: {one:?}"
        );
        assert_eq!(
            (
                one[0].tier,
                one[0].device.as_deref(),
                one[0].bytes,
                one[0].kv,
                one[0].experts
            ),
            ("card", Some("GPU0"), Some(400), Some(100), Some(7))
        );
        let hosted = HostFacts {
            bytes: 90,
            experts: 5,
            paged: 0,
        };
        let two = tiers_of(&[card("GPU1", 400), card("GPU0", 300)], 1, &hosted);
        let names: Vec<_> = two.iter().map(|t| t.tier).collect();
        assert_eq!(names, ["card", "tier-card", "host"]);
        assert_eq!(two[2].bytes, Some(90));
        assert_eq!(two[2].experts, Some(5));
        let paged = HostFacts {
            bytes: 90,
            experts: 9,
            paged: 60,
        };
        let three = tiers_of(&[card("GPU0", 400)], 1, &paged);
        let names: Vec<_> = three.iter().map(|t| t.tier).collect();
        assert_eq!(names, ["card", "host", "nvme"]);
        assert_eq!(
            three[1].experts, None,
            "the plan counts hosted and paged experts together"
        );
        assert_eq!((three[2].bytes, three[2].experts), (Some(60), None));

        // The tables a plan holds are said where the plan holds them, in the tiers and in the
        // `/props` classes alike, each byte once: a plan over a card that counts the token
        // embedding (a load that uploads it) says it on the card and states no host tier; a plan
        // that leaves it on the host (a load that gathers its rows there) says it on the host.
        // Mutant: `plan_tiers` or `placement_props` counting the table on the host for every plan.
        let (model, machine) = table_model();
        let names = ["GPU0".to_owned()];
        let says = |machine: &Machine| {
            let plan = plan_with(&model, machine, 1, &NoKv, None).expect("a plan");
            let (rest, table) = (plan.cards[0].dense_bytes, plan.host.table_bytes);
            let props = placement_props(&plan, &names).expect("a placement");
            let devices: Vec<u64> = props
                .devices
                .iter()
                .map(|d| d.class_bytes.values().sum())
                .collect();
            let tiers: Vec<_> = plan_tiers(&plan, &names)
                .expect("tiers")
                .iter()
                .map(|t| (t.tier, t.bytes))
                .collect();
            ((rest, table), devices, tiers)
        };
        let ((rest, table), devices, tiers) = says(&machine);
        assert!(rest > 0 && table > 0, "{rest} {table}");
        assert_eq!(tiers, [("card", Some(rest)), ("host", Some(table))]);
        assert_eq!(devices, [rest, table]);
        let mut on_card = machine.clone();
        workstation::token_on_stage(&mut on_card);
        let ((held, left), devices, tiers) = says(&on_card);
        assert_eq!(
            left, 0,
            "a card that counts the table leaves none on the host"
        );
        assert_eq!(held, rest + table);
        assert_eq!(tiers, [("card", Some(rest + table))]);
        assert_eq!(devices, [rest + table, 0]);
    }

    const N_VOCAB: usize = 8;

    // PIN(2026-10-21): Removed seat-source/copy wiring assertions; the shared binder reads parsed levers.

    /// A link to a thread that answers every `Next` as the engine thread does:
    /// it fills the lent row and hands it back with the argmax. A
    /// `StepSlots` it answers the same way, a row at a time in row order, and
    /// a `PassSlots` keeps `last` and one drafted id a row, a sampled row's
    /// its sampler's draw given its history.
    fn echo_link(alter_history: Option<usize>) -> (Link, std::thread::JoinHandle<()>) {
        let (tx, cmds) = mpsc::channel::<Cmd>();
        let (replies, rx) = mpsc::channel::<Reply>();
        let worker = std::thread::spawn(move || {
            let received = std::iter::from_fn(|| super::receive_command(&cmds).ok());
            for (at, cmd) in received.enumerate() {
                let reply = match cmd {
                    Cmd::Next { last, mut logits } => {
                        if let Some(row) = logits.as_deref_mut() {
                            row.fill(last as f32);
                        }
                        Reply {
                            result: Ok(last + 1),
                            refused: None,
                            logits,
                            pos: at + 1,
                            extra: super::Extra::None,
                        }
                    }
                    Cmd::StepSlots(mut rows) => {
                        for r in rows.iter_mut() {
                            if let Some(row) = r.logits.as_deref_mut() {
                                row.fill(r.last as f32);
                            }
                            r.next = r.last + 1;
                        }
                        Reply {
                            result: Ok(0),
                            refused: None,
                            logits: None,
                            pos: at + 1,
                            extra: super::Extra::StepSlots(rows),
                        }
                    }
                    Cmd::PassSlots(mut rows) => {
                        for r in rows.iter_mut() {
                            let next = match r.draw.as_mut() {
                                Some(d) => d.sampler.sample(&[], &d.history),
                                None => r.last + 1,
                            };
                            if alter_history == Some(r.slot) {
                                let d = r.draw.as_mut().expect("the altered row samples");
                                d.history[0] += 1;
                            }
                            r.out = vec![r.last, next];
                            r.drafted = serve::Drafted {
                                proposed: 1,
                                accepted: 1,
                            };
                        }
                        Reply {
                            result: Ok(0),
                            refused: None,
                            logits: None,
                            pos: at + 1,
                            extra: super::Extra::PassSlots(rows),
                        }
                    }
                    _ => panic!("the echo thread answers Next, StepSlots and PassSlots only"),
                };
                if replies.send(reply).is_err() {
                    return;
                }
            }
        });
        let link = Link {
            tx: Some(tx),
            rx,
            refused: std::cell::Cell::new(None),
            logits: vec![0.0; N_VOCAB],
            scratch: Vec::new(),
        };
        (link, worker)
    }

    /// The engine thread's receiver ([`super::receive_command`]) takes a
    /// command that arrives long after its poll has ended, parked meanwhile
    /// (its thread's CPU time over a wait far longer than the poll stays
    /// near the poll's), and every command sent before the sender's end
    /// before it reports the end.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_command_receiver_parks_and_takes_every_command_before_the_end() {
        let thread_cpu = || {
            let stat = std::fs::read_to_string("/proc/thread-self/schedstat")
                .expect("the thread's schedstat");
            let ns = stat.split_whitespace().next().expect("its run time");
            std::time::Duration::from_nanos(ns.parse().expect("a count of ns"))
        };
        let idle = std::time::Duration::from_millis(200);
        let (tx, cmds) = mpsc::channel::<Cmd>();
        let (done, ended) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let before = thread_cpu();
            let mut taken = 0usize;
            while let Ok(cmd) = super::receive_command(&cmds) {
                assert!(matches!(cmd, Cmd::Reset), "the commands as sent");
                taken += 1;
            }
            done.send((taken, thread_cpu() - before))
                .expect("the test waits");
        });
        tx.send(Cmd::Reset).expect("the receiver runs");
        std::thread::sleep(idle);
        tx.send(Cmd::Reset).expect("the receiver runs");
        tx.send(Cmd::Reset).expect("the receiver runs");
        drop(tx);
        let (taken, cpu) = ended
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the receiver reports the end");
        worker.join().expect("the receiver thread");
        assert_eq!(taken, 3, "every command before the end");
        assert!(
            cpu < idle / 4,
            "the receiver parked through the wait: {cpu:?} of CPU over {idle:?}"
        );
    }

    /// A round of several slots is one command whose reply sets each row's
    /// answer in row order ([`Link::step_slots`]), the rows' logits reading
    /// into the link's own scratch — grown once on the first round, reused
    /// every round, so no token allocates a row; a caller buffer of another
    /// length and a slot named twice are named errors.
    #[test]
    fn a_round_of_slots_answers_in_row_order() {
        use serve::SlotRow;
        let (mut link, worker) = echo_link(None);
        let mut a = [0.0f32; N_VOCAB];
        let mut b = [0.0f32; N_VOCAB];
        let mut rows = vec![
            SlotRow {
                slot: 0,
                last: 3,
                logits: Some(&mut a),
                next: 0,
            },
            SlotRow {
                slot: 1,
                last: 5,
                logits: None,
                next: 0,
            },
            SlotRow {
                slot: 2,
                last: 9,
                logits: Some(&mut b),
                next: 0,
            },
        ];
        link.step_slots(&mut rows).expect("a round of three slots");
        assert_eq!(
            rows.iter().map(|r| r.next).collect::<Vec<_>>(),
            vec![4, 6, 10],
            "each row its own answer, in row order"
        );
        assert_eq!(a, [3.0f32; N_VOCAB]);
        assert_eq!(b, [9.0f32; N_VOCAB]);
        assert_eq!(link.scratch.len(), 3, "the scratch came home");
        let first = link.scratch[0].as_ptr();
        let third = link.scratch[2].as_ptr();
        let mut c = [0.0f32; N_VOCAB];
        let mut rows = vec![
            SlotRow {
                slot: 1,
                last: 7,
                logits: Some(&mut c),
                next: 0,
            },
            SlotRow {
                slot: 0,
                last: 1,
                logits: None,
                next: 0,
            },
        ];
        link.step_slots(&mut rows).expect("a second, shorter round");
        assert_eq!(rows[0].next, 8);
        assert_eq!(rows[1].next, 2);
        assert_eq!(c, [7.0f32; N_VOCAB]);
        assert_eq!(link.scratch[0].as_ptr(), first, "the scratch reused");
        assert_eq!(
            link.scratch[2].as_ptr(),
            third,
            "an untouched row kept its row"
        );
        // A caller buffer of another length is a named error, and the
        // scratch it had lent comes home for the next round.
        let mut short = [0.0f32; N_VOCAB - 1];
        let mut rows = vec![
            SlotRow {
                slot: 0,
                last: 2,
                logits: Some(&mut short),
                next: 0,
            },
            SlotRow {
                slot: 1,
                last: 4,
                logits: None,
                next: 0,
            },
        ];
        let e = link
            .step_slots(&mut rows)
            .expect_err("a short buffer among the rows");
        assert!(e.0.contains("holds 7"), "{e}");
        // Two rows of one slot are a named error before anything crosses.
        let mut rows = vec![
            SlotRow {
                slot: 1,
                last: 2,
                logits: None,
                next: 0,
            },
            SlotRow {
                slot: 1,
                last: 4,
                logits: None,
                next: 0,
            },
        ];
        let e = link
            .step_slots(&mut rows)
            .expect_err("one slot twice in a round");
        assert!(e.0.contains("names slot 1 twice"), "{e}");
        link.tx = None;
        worker.join().expect("the echo thread");
    }

    /// A round of several drafted passes is one command whose reply gives
    /// each row its own kept ids and drafted counts in row order
    /// ([`Link::pass_slots`]), the caller's buffers crossing with the
    /// command; a sampled row's history crosses with it and its sampler comes
    /// back with its state moved; a slot named twice is a named error.
    #[test]
    fn a_round_of_passes_answers_in_row_order() {
        use serve::SlotPass;
        let (mut link, worker) = echo_link(None);
        let mut a = Vec::new();
        let mut b = Vec::new();
        let history = [7u32, 7, 7];
        let mut draws = 0;
        let mut sampler: Option<serve::Sampler> = Some(Box::new(move |_: &[f32], h: &[u32]| {
            draws += 1;
            100 * draws + h.len() as u32
        }));
        let mut rows = vec![
            SlotPass {
                slot: 1,
                last: 3,
                out: &mut a,
                drafted: serve::Drafted::default(),
                draw: None,
            },
            SlotPass {
                slot: 0,
                last: 5,
                out: &mut b,
                drafted: serve::Drafted::default(),
                draw: Some(serve::SlotDraw {
                    history: &history,
                    sampler: &mut sampler,
                    best: None,
                }),
            },
        ];
        link.pass_slots(&mut rows).expect("a round of two passes");
        let counts = rows.iter().map(|r| r.drafted).collect::<Vec<_>>();
        drop(rows);
        assert_eq!(a, vec![3, 4], "the first row's kept ids");
        assert_eq!(b, vec![5, 103], "the sampled row's draw, given its history");
        let mut back = sampler.expect("the sampled row's sampler came back");
        assert_eq!(
            back.sample(&[], &[]),
            200,
            "the sampler's state moved one draw"
        );
        assert_eq!(
            counts,
            vec![
                serve::Drafted {
                    proposed: 1,
                    accepted: 1
                };
                2
            ],
            "each row its own counts, in row order"
        );
        // Two rows of one slot are a named error before anything crosses.
        let mut c = Vec::new();
        let mut d = Vec::new();
        let mut rows = vec![
            SlotPass {
                slot: 2,
                last: 2,
                out: &mut c,
                drafted: serve::Drafted::default(),
                draw: None,
            },
            SlotPass {
                slot: 2,
                last: 4,
                out: &mut d,
                drafted: serve::Drafted::default(),
                draw: None,
            },
        ];
        let e = link
            .pass_slots(&mut rows)
            .expect_err("one slot twice in a round of passes");
        assert!(e.0.contains("names slot 2 twice"), "{e}");
        link.tx = None;
        worker.join().expect("the echo thread");
    }

    /// A same-length history edit in a successful round reply is refused
    /// after every row's sampler and output have come home.
    #[test]
    fn a_round_rejects_a_changed_history_and_restores_every_sampler() {
        let (mut link, worker) = echo_link(Some(1));
        let histories = [[7, 7, 7], [9, 9, 9]];
        let mut samplers: [Option<serve::Sampler>; 2] = std::array::from_fn(|_| {
            let mut draws = 0u32;
            Some(Box::new(move |_: &[f32], _: &[u32]| {
                draws += 1;
                draws
            }) as serve::Sampler)
        });
        let mut outputs = [Vec::new(), Vec::new()];
        let mut rows: Vec<_> = outputs
            .iter_mut()
            .zip(&mut samplers)
            .zip(&histories)
            .enumerate()
            .map(|(i, ((out, sampler), history))| serve::SlotPass {
                slot: 1 - i,
                last: 3,
                out,
                drafted: serve::Drafted::default(),
                draw: Some(serve::SlotDraw {
                    history,
                    sampler,
                    best: None,
                }),
            })
            .collect();
        let result = link.pass_slots(&mut rows);
        drop(rows);
        link.tx = None;
        worker.join().expect("the echo thread");
        let e = result.expect_err("a same-length history edit must fail");
        assert_eq!(e.0, "slot 1: a sampled pass handed back another history");
        assert_eq!(outputs, [vec![3, 1], vec![3, 1]]);
        for sampler in samplers {
            assert_eq!(
                sampler.expect("every sampler comes back").sample(&[], &[]),
                2
            );
        }
    }

    /// Every sampled step reads into the buffer the link was built with: the
    /// row crosses to the engine thread and back, and no token allocates one.
    #[test]
    fn sampled_steps_reuse_one_logits_buffer() {
        let (mut link, worker) = echo_link(None);
        let built = link.logits.as_ptr();
        let mut out = [0.0f32; N_VOCAB];
        for last in [3u32, 5, 9] {
            let arg = link.next(last, Some(&mut out)).expect("a step");
            assert_eq!(arg, last + 1);
            assert_eq!(out, [last as f32; N_VOCAB], "the row of step {last}");
            assert_eq!(
                link.logits.as_ptr(),
                built,
                "step {last} read into another allocation than the link's"
            );
            assert_eq!(link.logits.len(), N_VOCAB);
        }
        let greedy = link.next(11, None).expect("a greedy step");
        assert_eq!(greedy, 12);
        assert_eq!(link.logits.as_ptr(), built, "a greedy step kept the buffer");
        link.tx = None;
        worker.join().expect("the echo thread");
    }

    /// A caller's buffer of another length is a named error, not a partial copy.
    #[test]
    fn a_short_caller_buffer_is_refused() {
        let (mut link, worker) = echo_link(None);
        let mut short = [0.0f32; N_VOCAB - 1];
        let e = link.next(3, Some(&mut short)).expect_err("a short buffer");
        assert!(e.0.contains("holds 7, the engine's 8"), "{e}");
        link.tx = None;
        worker.join().expect("the echo thread");
    }

    /// A MiB value past u64 bytes names the flag it parsed
    /// ([`CacheRam::parse_mib`]): the park flag's, not the cache's.
    #[test]
    fn a_mib_value_past_u64_names_the_flag_it_parsed() {
        let e = super::CacheRam::parse_mib("--park-ram", &(1u64 << 44).to_string())
            .expect_err("2^44 MiB passes u64 bytes");
        let e = e.to_string();
        assert!(e.contains("--park-ram 17592186044416 MiB"), "{e}");
        assert!(!e.contains("--cache-ram"), "{e}");
    }

    /// The `parallel` line names the shape a round of several slots runs
    /// in: one slot is `one` whatever the body does, several slots are `one`
    /// where the body runs one pass of the busy rows and `turns` where it
    /// does not, and `together` is the several-slots one-pass fact the seats
    /// size their rounds by.
    #[test]
    fn the_parallel_line_names_the_shape_of_a_round() {
        use super::{Pass, SlotsFrom, parallel_text};
        for (slots, one_pass, want) in [
            (1, true, Pass::One),
            (1, false, Pass::One),
            (2, true, Pass::One),
            (2, false, Pass::Turns),
        ] {
            assert_eq!(Pass::of(slots, one_pass), want, "slots {slots} {one_pass}");
        }
        assert!(!Pass::One.together(1));
        assert!(Pass::One.together(2));
        assert!(!Pass::Turns.together(2));
        assert_eq!(Pass::One.word(), "one");
        assert_eq!(Pass::Turns.word(), "turns");
        // Every `from=` word the seats print, as the gates read it.
        for (from, word) in [
            (SlotsFrom::Flag, "flag"),
            (SlotsFrom::Ctx, "ctx"),
            (SlotsFrom::Default, "default"),
            (SlotsFrom::RouteTrace, "route-trace"),
            (SlotsFrom::Dspark, "dspark"),
        ] {
            assert_eq!(
                parallel_text(2, 7, from, Pass::Turns),
                format!("parallel rule=slots slots=2 slot_ctx=7 total=14 from={word} pass=turns")
            );
        }
        assert_eq!(
            parallel_text(2, 4096, SlotsFrom::Flag, Pass::One),
            "parallel rule=slots slots=2 slot_ctx=4096 total=8192 from=flag pass=one"
        );
        // The line is no record kind; the start screen (`serve::screen`)
        // reads it by key, and its fixed starts carry it as printed.
        for (start, line) in [
            (
                include_str!("../../serve/tests/fixtures/screen-start.log"),
                parallel_text(2, 16384, SlotsFrom::Default, Pass::One),
            ),
            (
                include_str!("../../serve/tests/fixtures/screen-start-qwen38.log"),
                parallel_text(1, 8192, SlotsFrom::Ctx, Pass::One),
            ),
        ] {
            assert!(
                start.lines().any(|l| l == line),
                "the screen's fixed start lacks `{line}`"
            );
        }
    }

    /// The slot count and its word: `--parallel` as given, one slot at the
    /// whole context beside a set `--ctx` (the flag is one request's
    /// context, not a total the seat's slots split), the seat's own default
    /// with neither, and a count of none refused by name.
    #[test]
    fn slots_of_rows() {
        use super::{NoSlot, SlotsFrom, slots_of};
        type Row = (Option<usize>, bool, usize, (usize, SlotsFrom));
        let rows: [Row; 6] = [
            (Some(3), false, 2, (3, SlotsFrom::Flag)),
            (Some(3), true, 2, (3, SlotsFrom::Flag)),
            (Some(1), true, 2, (1, SlotsFrom::Flag)),
            (None, true, 2, (1, SlotsFrom::Ctx)),
            (None, false, 2, (2, SlotsFrom::Default)),
            (None, false, 1, (1, SlotsFrom::Default)),
        ];
        for (parallel, ctx_set, seat, want) in rows {
            let got = slots_of(parallel, ctx_set, seat).expect("a count");
            assert_eq!(got, want, "parallel {parallel:?}, ctx set {ctx_set}");
        }
        for (parallel, ctx_set, seat) in [(Some(0), false, 2), (Some(0), true, 2), (None, false, 0)]
        {
            let refused = slots_of(parallel, ctx_set, seat).expect_err("no slot");
            assert_eq!(refused, NoSlot);
            assert_eq!(
                refused.to_string(),
                "--parallel 0: the server serves no slot"
            );
        }
    }

    /// The slot flags beside `--ctx`: `--slot-ctx S` asks `S x N` over `--parallel N` (one
    /// slot with no count), `--parallel auto` keeps its slot context for the seat as the
    /// one-slot ask's context, and each conflict or zero is refused by name; a seat of one
    /// sequence refuses auto. Mutants: `--slot-ctx` read as the total, auto beside
    /// `--ctx-size` taken as a total, auto's context dropped or its count kept.
    #[test]
    fn slot_flags_ask_rows() {
        use super::{AutoSlots, SlotAsk, SlotFlags};
        let _note = crate::start::slot_note_tests();
        let ask = |flags: &[(&str, &str)], ctx: Option<usize>| {
            let mut slots = SlotFlags::default();
            for (f, v) in flags {
                assert!(slots.take(f, v).expect("a value"), "{f} is a slot flag");
            }
            slots.ask(ctx).map_err(|e| e.to_string())
        };
        let given = |ctx, parallel| Ok(SlotAsk::Given { ctx, parallel });
        let auto = |slot_ctx| Ok(SlotAsk::Auto(AutoSlots { slot_ctx }));
        assert_eq!(ask(&[], None), given(None, None));
        assert_eq!(
            ask(&[("-np", "4")], Some(32_768)),
            given(Some(32_768), Some(4))
        );
        assert_eq!(
            ask(&[("--parallel", "4"), ("--slot-ctx", "8192")], None),
            given(Some(32_768), Some(4))
        );
        assert_eq!(
            ask(&[("--slot-ctx", "8192")], None),
            given(Some(8192), None)
        );
        assert_eq!(ask(&[("--parallel", "auto")], None), auto(None));
        assert_eq!(
            ask(&[("--slot-ctx", "8192"), ("-np", "auto")], None),
            auto(Some(8192))
        );
        for (flags, ctx, named) in [
            (&[("--parallel", "0")][..], None, "--parallel 0"),
            (&[("--slot-ctx", "0")][..], None, "--slot-ctx 0"),
            (
                &[("--slot-ctx", "4096")][..],
                Some(4096),
                "--slot-ctx 4096 beside --ctx-size",
            ),
            (
                &[("--parallel", "auto")][..],
                Some(4096),
                "--parallel auto beside --ctx-size",
            ),
            (
                &[("--parallel", "2"), ("--slot-ctx", &usize::MAX.to_string())][..],
                None,
                "passes usize",
            ),
        ] {
            let e = ask(flags, ctx).expect_err("refused");
            assert!(e.contains(named), "{flags:?}: {e}");
        }
        let mut slots = SlotFlags::default();
        assert!(!slots.take("--ctx-size", "8").expect("not a slot flag"));
        assert!(slots.take("--parallel", "two").is_err());
        slots.take("--parallel", "auto").expect("auto");
        slots.take("--slot-ctx", "8192").expect("a slot's context");
        let auto = Some(AutoSlots {
            slot_ctx: Some(8192),
        });
        assert_eq!(slots.asked(None).expect("auto"), (Some(8192), None, auto));
        let args = ["-np", "auto"].map(str::to_owned);
        let flags = super::SeatFlags::parse(&args, "usage", |_, _| Ok(false)).expect("auto");
        assert_eq!(flags.auto, Some(AutoSlots { slot_ctx: None }));
        let e = flags.one_sequence("nemotron").expect_err("auto refused");
        assert!(
            e.to_string()
                .starts_with("--parallel auto: the nemotron body holds one sequence"),
            "{e}"
        );
    }

    /// `--parallel auto`'s count over a seat's plans ([`super::AutoSlots::count`]), on a card
    /// that holds `fits` slots: at `--slot-ctx` the most that hold up to `AUTO_MOST` and the
    /// total over them, one slot short of it serving one; unset, the count at the default's
    /// target with no total, and one slot where the default is fitted, short at its floor or,
    /// drafted, holds no context. A host floor a count raises is short; a refusal of any other
    /// kind is the error, from the ask or the count. Mutants: a fitted default counted, the
    /// one-slot ask's `T` not handed to the count, a host floor read as the error, the total
    /// left at a slot's context.
    #[test]
    fn auto_counts_the_seats_slots_from_the_one_slot_ask() {
        use model::placement::ctx_ask::{Probe, Rule, Short, Side};

        use model::arch::place_hybrid::PlaceError as Family;

        use model::placement::PlacementError;

        use super::AutoSlots;
        use crate::GateError;
        let short = Short {
            on: Side::Card,
            need: 2,
            room: 1,
        };
        let floor =
            || -> GateError { Box::new(PlacementError::DraftHostRoom { room: 1, draft: 2 }) };
        let count = |slot_ctx, drafted, one: Result<(usize, Rule), GateError>, fits| {
            AutoSlots { slot_ctx }
                .count::<Family, _>(
                    drafted,
                    |set| {
                        assert_eq!(set, slot_ctx, "the ask is the flag's");
                        one.map(|(ctx, rule)| (ctx, rule, ctx))
                    },
                    |&kept, n, ctx| {
                        assert_eq!(kept, ctx, "the count runs at the ask's context");
                        match n {
                            n if n <= fits => Ok(true),
                            5 => Err(floor()),
                            _ => Ok(false),
                        }
                    },
                )
                .map_err(|e| e.to_string())
        };
        let set = || Ok((8192, Rule::Set));
        assert_eq!(count(Some(8192), false, set(), 4), Ok((4, Some(32_768))));
        assert_eq!(count(Some(8192), false, set(), 9), Ok((8, Some(65_536))));
        assert_eq!(
            count(None, false, Ok((65_536, Rule::Target)), 2),
            Ok((2, None))
        );
        let fitted = Rule::Fitted {
            from: 65_536,
            short,
        };
        assert_eq!(count(None, true, Ok((32_768, fitted)), 8), Ok((1, None)));
        assert_eq!(
            count(Some(8192), false, Err(floor()), 8),
            Ok((1, Some(8192)))
        );
        let floor_short = crate::generate::choose_ctx_of(65_536, (None, 1), (None, None), |_| {
            Ok::<_, GateError>(Probe::<()>::Short(short))
        });
        let floor_short = floor_short.err().expect("short at the floor");
        assert_eq!(count(None, false, Err(floor_short), 8), Ok((1, None)));
        assert_eq!(count(None, true, Err(floor()), 8), Ok((1, None)));
        assert!(count(None, false, Err(floor()), 8).is_err());
        assert!(count(None, true, Err("a seat's error".into()), 8).is_err());
        let refused = AutoSlots { slot_ctx: None }.count::<Family, _>(
            false,
            |_| Ok((65_536, Rule::Target, ())),
            |(), n, _| match n {
                1 => Ok(true),
                _ => Err("a seat's error".into()),
            },
        );
        assert_eq!(
            refused.map_err(|e| e.to_string()),
            Err("a seat's error".to_owned())
        );
        let past = AutoSlots {
            slot_ctx: Some(usize::MAX),
        }
        .count::<Family, _>(
            false,
            |s| Ok((s.unwrap_or(1), Rule::Set, ())),
            |_, _, _| Ok(true),
        );
        assert!(past.is_err_and(|e| e.to_string().contains("passes usize")));
    }

    /// The context flag the parser reads, settings-file values included, is the one
    /// [`SlotFlags::ask`] notes and the one-request line names; replaying the retry through the
    /// parser asks the offered context.
    #[test]
    fn effective_context_flag_names_the_line_and_replays_the_retry() {
        use super::{SlotAsk, SlotFlags, one_request_line};
        let parse = |args: &[String]| {
            let mut flags = SlotFlags::default();
            let mut ctx = None;
            for (flag, value) in crate::llama_launch::serve_args(args) {
                let value = value.expect("a flag value");
                if flag == "--ctx-size" {
                    ctx = Some(value.parse::<usize>().expect("context"));
                } else {
                    assert!(flags.take(flag, value).expect("a valid flag"), "{flag}");
                }
            }
            let asked = flags.ask(ctx).expect("compatible slot flags");
            (crate::start::slot_ctx_noted(), asked)
        };
        let _note = crate::start::slot_note_tests();
        let settings = |args: &[String], json: &str| {
            crate::serve_config::joined(args, |_| Ok(json.to_owned()))
                .expect("settings")
                .0
        };
        for (raw, json, flag, offered, asked) in [
            (
                &["--config", "retry.json"][..],
                r#"{"parallel":"auto","slot-ctx":16384}"#,
                "--slot-ctx",
                8192,
                SlotAsk::Auto(super::AutoSlots {
                    slot_ctx: Some(8192),
                }),
            ),
            (
                &["--parallel", "auto", "--slot-ctx", "16384"][..],
                "{}",
                "--slot-ctx",
                8192,
                SlotAsk::Auto(super::AutoSlots {
                    slot_ctx: Some(8192),
                }),
            ),
            (
                &["--parallel", "4", "--ctx-size", "65536"][..],
                "{}",
                "--ctx-size",
                32_768,
                SlotAsk::Given {
                    ctx: Some(32_768),
                    parallel: Some(4),
                },
            ),
            (
                &["--parallel", "4", "--slot-ctx", "16384"][..],
                "{}",
                "--slot-ctx",
                8192,
                SlotAsk::Given {
                    ctx: Some(32_768),
                    parallel: Some(4),
                },
            ),
        ] {
            let raw: Vec<String> = raw.iter().map(|&a| a.to_owned()).collect();
            let (per_slot, _) = parse(&settings(&raw, json));
            assert_eq!(per_slot, flag == "--slot-ctx", "{raw:?}");
            assert!(
                one_request_line(offered, per_slot).starts_with(flag),
                "{raw:?}"
            );
            let (_, mut retried) = crate::llama_launch::take_serve_args(&raw, &[flag]);
            retried.extend([flag.to_owned(), offered.to_string()]);
            assert_eq!(parse(&settings(&retried, json)).1, asked, "{raw:?}");
        }
    }

    /// The `from=` words are read as text by the gates: each variant prints
    /// its word, `Display` and [`SlotsFrom::word`] alike, and no two are one.
    #[test]
    fn slots_from_words() {
        use super::SlotsFrom;
        let words = [
            (SlotsFrom::Flag, "flag"),
            (SlotsFrom::Ctx, "ctx"),
            (SlotsFrom::Default, "default"),
            (SlotsFrom::RouteTrace, "route-trace"),
            (SlotsFrom::Dspark, "dspark"),
            (SlotsFrom::Auto, "auto"),
        ];
        for (from, word) in words {
            assert_eq!(from.word(), word);
            assert_eq!(from.to_string(), word);
        }
        for (i, (_, a)) in words.iter().enumerate() {
            for (_, b) in &words[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    /// The checkpoints a load's sequences pin grow one budget a sequence
    /// ([`checkpoints_pinned`]), the bytes the machine's checkpoint reserve
    /// carries: a point of 1 MiB spaced 512 apart takes 9 points over a slot
    /// of 4,096 positions (a whole call's 8 and the previous call's end), and
    /// sequences that take none pin none.
    #[test]
    fn checkpoints_pinned_grow_a_budget_a_sequence() {
        use crate::residency38::{Seqs, checkpoints_pinned};
        use runtime::seqstate::Price;
        let price = Price {
            point_bytes: 1 << 20,
            every: 512,
        };
        let budget = 9 << 20;
        let pinned = |slots| checkpoints_pinned(Seqs::priced(slots, price), 4_096);
        assert_eq!(pinned(0).expect("a reserve"), 0);
        assert_eq!(pinned(1).expect("a reserve"), budget);
        assert_eq!(pinned(3).expect("a reserve"), 3 * budget);
        assert_eq!(pinned(usize::MAX).expect("a reserve"), u64::MAX);
        assert_eq!(
            checkpoints_pinned(Seqs::none(3), 4_096).expect("a reserve"),
            0
        );
        let past = u64::from(u32::MAX) + 1;
        let e = checkpoints_pinned(Seqs::priced(1, price), past).expect_err("a context past u32");
        assert!(e.to_string().contains("passes the u32 positions"), "{e}");
    }

    /// The unset residency rule's room is what the reading leaves past the
    /// plan's host need ([`HostNeed::room_left`]), the need holding the checkpoints
    /// the load's machine reserves ([`reserve_checkpoints`]) once: a churn
    /// pool that fits past the need of a load that declares none does not
    /// fit past the same plan's need on a machine that reserves two slots',
    /// and the pick is `off`, naming the room the reserve leaves: an unset
    /// word climbs on every body, and this pool fits at no P.
    #[test]
    fn the_residency38_room_reads_the_reserved_need() {
        use crate::residency38::{Seqs, checkpoints_reserved, reserve_checkpoints};
        use model::placement::workstation::{HostNeed, HostRead};
        use model::placement::{Host, Machine, Node};
        use runtime::seqstate::Price;
        // Points of 1 GiB spaced 512 apart: a slot of 4,096 positions takes
        // eight and the host budget fits four, 4 GiB a slot.
        let price = Price {
            point_bytes: 1 << 30,
            every: 512,
        };
        let slot = price.budget(4_096).expect("a budget");
        assert_eq!(slot, 4 << 30);
        // A plan of one card layer of 100 experts, its host the rest: the
        // unset rule pins none (P 0), the pool a fixed 10 GiB whatever P is, on
        // the Qwen3.8 body (`Body38::UNHOSTED_POOL`).
        let pick = |mem_left: i128| {
            bloomery_levers::residency38_at_plan(
                bloomery_levers::UnhostedPool::Carried,
                [100u64],
                384,
                |_pinned: usize| Ok::<u64, std::convert::Infallible>(10u64 << 30),
                i128::MAX,
                mem_left,
            )
            .expect("the pick")
        };
        let declared = |seqs: Seqs| {
            let mut machine = Machine {
                cards: Vec::new(),
                tiers: Vec::new(),
                nodes: vec![Node {
                    host: Host {
                        usable_bytes: 0,
                        reserves: Vec::new(),
                    },
                    unified: None,
                }],
            };
            reserve_checkpoints(&mut machine, seqs, 4_096).expect("a reserve");
            checkpoints_reserved(&machine)
        };
        // The plan's own terms, 12 GiB, and the reserve the need adds; the
        // reading is a given room, which the climb holds as given.
        let (available, terms) = (24u64 << 30, 12u64 << 30);
        let mem_left = |bytes: u64| {
            HostNeed {
                experts: bytes,
                tables: 0,
                shadows: 0,
                reserves: 0,
                extra: 0,
                read_ahead: 0,
                arena: 0,
                cards: 0,
                os: 0,
                card_budget: false,
            }
            .room_left(&(available, HostRead::Given))
        };
        let none = terms + declared(Seqs::none(2));
        assert_eq!(pick(mem_left(none)).pinned, Some(0));
        let two = terms + declared(Seqs::priced(2, price));
        assert_eq!(two - none, 2 * slot);
        // PIN(2026-10-13): the pool past the reserved need turns the word
        // `off` (`PoolUnhostable`): the pool is the same at every P here, so
        // the climb finds no count that fits. An unset word that kept P 0
        // with the pool unhosted decoded far slower than the climb.
        let short = pick(mem_left(two));
        assert_eq!(short.pinned, None);
        assert_eq!(short.pool(), bloomery_levers::ChurnHosting::Hosted);
        let bloomery_levers::Residency38Why::PoolUnhostable(pool) = short.why else {
            panic!(
                "the pool past the reserved need fits no count: {:?}",
                short.why
            );
        };
        assert_eq!(pool.needs, 10u64 << 30);
        assert_eq!(
            pool.mem_left,
            i128::from(available) - i128::from(terms) - i128::from(2 * slot)
        );
        assert_eq!(pool.mem_left, i128::from(available) - i128::from(two));
    }

    /// The nemotron, raon1 and tiered seats read `--place` through
    /// [`SeatFlags`], which reads it as [`place_word`] does: every word
    /// `Place::parse` takes parses to the placement it names, a list of tier
    /// cards stays the seat's plan to refuse (`None`), a body that serves a
    /// count refuses more by name, and a word no card or ordinal spells is
    /// refused.
    #[test]
    fn the_seats_read_the_place_word_as_one_grammar() {
        use super::{SeatFlags, place_word};
        use model::placement::workstation::{A6000, RTX_3090};
        let _note = crate::start::slot_note_tests();
        let usage = "usage";
        let seat = |word: &str| {
            let args = ["--place".to_owned(), word.to_owned()];
            SeatFlags::parse(&args, usage, |_, _| Ok(false))
        };
        for (word, name, cards) in [
            ("a", "a", vec![A6000.name]),
            ("gate", "gate", vec![RTX_3090.name]),
            ("bp", "bp", vec![A6000.name, RTX_3090.name]),
            ("a6000+3090", "bp", vec![A6000.name, RTX_3090.name]),
            ("3090+a6000", "3090+a6000", vec![RTX_3090.name, A6000.name]),
            ("cuda1+0", "cuda1+0", vec!["cuda1", "cuda0"]),
            ("tp", "tp", vec![A6000.name]),
        ] {
            let p = place_word(word, None).unwrap_or_else(|e| panic!("{word}: {e}"));
            assert_eq!((p.name(), p.cards()), (name, cards), "{word}");
            let flags = seat(word).unwrap_or_else(|e| panic!("{word}: {e}"));
            assert_eq!(flags.place, Some(p), "{word}");
        }
        let many = "cuda0+cuda1+cuda2";
        assert_eq!(place_word(many, None).expect(many).tier_cards().len(), 2);
        assert_eq!(
            seat(many).expect(many).place.map(|p| p.tier_cards().len()),
            Some(2)
        );
        place_word("bp", Some(("body", 1))).expect("one tier card");
        let e = place_word(many, Some(("body", 1)))
            .expect_err(many)
            .to_string();
        assert_eq!(
            e,
            "--place cuda0+cuda1+cuda2: 2 expert tier cards, and the body body serves 1 at most"
        );
        for refused in [place_word("b2", None).map(|_| ()), seat("b2").map(|_| ())] {
            let e = refused.expect_err("b2").to_string();
            assert!(e.starts_with("--place is a, gate, bp"), "{e}");
        }
    }

    /// The seats that read their flags through [`SeatFlags`] take `--slot-save-path` as one flag:
    /// unset it is `None`, which refuses every slot action, and given it is the directory; with no
    /// value the flag is refused by name.
    #[test]
    fn the_seats_take_the_slot_save_path_through_the_common_flags() {
        use super::SeatFlags;
        let _note = crate::start::slot_note_tests();
        let parse = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            SeatFlags::parse(&args, "usage", |_, _| Ok(false))
        };
        assert_eq!(parse(&[]).expect("unset").slot_save_path, None);
        assert_eq!(
            parse(&["--slot-save-path", "/slots"])
                .expect("given")
                .slot_save_path,
            Some(std::path::PathBuf::from("/slots"))
        );
        let Err(e) = parse(&["--slot-save-path"]) else {
            panic!("a --slot-save-path with no value was taken");
        };
        assert!(
            e.to_string().starts_with("--slot-save-path needs a value"),
            "{e}"
        );
    }

    /// `--no-keep-cache` is one flag of the common parse, with no value: the keep is on unless it is given and
    /// `--slot-save-path` is, the flag with no folder is refused by name (a flag that did nothing), and the
    /// next argument after it is the next flag. Mutants: the flag read as a value-taking one (`--cache-ttl` taken
    /// as its value), the folder check dropped, the keep read from the wrong field.
    #[test]
    fn the_common_flags_take_no_keep_cache_with_no_value_and_hold_it_against_the_folder() {
        use super::{HoldsCache, SeatFlags};
        let _note = crate::start::slot_note_tests();
        let parse = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            SeatFlags::parse(&args, "usage", |_, _| Ok(false))
        };
        assert!(
            parse(&[]).expect("unset").cache_keep(),
            "no folder, no flag"
        );
        assert!(
            parse(&["--slot-save-path", "/slots"])
                .expect("a folder")
                .cache_keep(),
            "a folder keeps by default"
        );
        let off = parse(&[
            "--slot-save-path",
            "/slots",
            "--no-keep-cache",
            "--cache-ttl",
            "5",
        ])
        .expect("the flag with a folder");
        assert!(!off.cache_keep());
        assert_eq!(
            off.cache_ttl(),
            Some(std::time::Duration::from_secs(5)),
            "the flag took no value"
        );
        let Err(e) = parse(&["--no-keep-cache"]) else {
            panic!("--no-keep-cache with no folder was taken");
        };
        assert!(
            e.to_string()
                .starts_with("--no-keep-cache: there is no --slot-save-path"),
            "{e}"
        );
    }

    /// `--checkpoint-budget` and `BLOOMERY_CKPT_BUDGET` read bytes as the lever's kind does, the
    /// grammar the start checks the variable by (`bloomery_levers::parse_bytes`, `Kind::Bytes`): a
    /// value the kind takes and the budget's own read does not ends the first price read, not the
    /// start (`BLOOMERY_CKPT_BUDGET=1_024M` was one). A 0 is the one value the budget refuses that
    /// the kind takes; it is refused by name at the start ([`runtime::seqstate::check_lever`]).
    /// Mutants: `_` dropped from the budget's digits, a unit's factor changed.
    #[test]
    fn the_checkpoint_budget_reads_bytes_as_the_lever_does() {
        for v in [
            "1G",
            "512M",
            "4096",
            "1_024M",
            "4_096",
            "1_0G",
            "0",
            "0G",
            "0_0",
            "",
            "G",
            "_",
            "_M",
            "1.5G",
            "-1G",
            "1T",
            "12k",
            "1 G",
            "99999999999999999999",
            "18446744073709551615G",
        ] {
            let lever = bloomery_levers::parse_bytes(v).ok().filter(|&b| b > 0);
            assert_eq!(
                runtime::seqstate::budget_bytes(v),
                lever,
                "{v:?}: the budget's read against the lever kind's"
            );
        }
    }

    /// The cache flags are the common set's, held against the seat the usage names: a seat whose
    /// own flags take `--cache-ram` keeps a prompt cache and one that does not refuses the flag
    /// in the support table's words, `--kv-floor` and `--checkpoint-budget` go by the seat's
    /// `ctx_floor` and `checkpoint` cells (`nemotron` is `nemotron_h`'s row), and `--kv-giveback
    /// reset` goes by the seat's `giveback` cell (taken where it is attached, refused in the
    /// cell's state elsewhere). `--checkpoint-budget` is left out of the accepted lines: it fixes a
    /// process-wide figure other tests read.
    #[test]
    fn the_seats_hold_the_cache_flags_against_their_support_row() {
        use super::SeatFlags;
        let _note = crate::start::slot_note_tests();
        let parse = |usage: &str, ram: bool, args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            SeatFlags::parse(&args, usage, |f, _| Ok(ram && f == "--cache-ram"))
                .map(|a| a.cache)
                .map_err(|e| e.to_string())
        };
        let mimo2 = "usage: bloomery-serve --model mimo2 [--cache-ram MIB]";
        let nemotron = "usage: bloomery-serve --model nemotron [--place W]";
        let inkling2 = "usage: bloomery-serve --model inkling2 [--place W]";
        let ram = parse(mimo2, true, &["--cache-ram", "256"]).expect("a seat with a prompt cache");
        assert_eq!(ram.ram, Some(256 << 20));
        assert!(parse(mimo2, true, &[]).expect("none").is_default());
        for (usage, flags, said) in [
            (
                nemotron,
                &["--cache-ram", "256"][..],
                "--cache-ram: the nemotron seat runs no prompt_cache (docs/support.tsv: prompt_cache missing)",
            ),
            (
                nemotron,
                &["--kv-floor", "off"][..],
                "--kv-floor: the nemotron seat runs no ctx_floor (docs/support.tsv: ctx_floor na)",
            ),
            (
                mimo2,
                &["--checkpoint-budget", "1G"][..],
                "--checkpoint-budget: the mimo2 seat runs no checkpoint (docs/support.tsv: checkpoint missing)",
            ),
            (
                mimo2,
                &["--kv-floor", "8192"][..],
                "--kv-floor: the mimo2 seat runs no ctx_floor (docs/support.tsv: ctx_floor missing)",
            ),
            (
                mimo2,
                &["--cache-ram", "x"][..],
                "--cache-ram \"x\": invalid digit found in string",
            ),
            (
                nemotron,
                &["--kv-giveback", "reset"][..],
                "--kv-giveback: the nemotron seat runs no giveback (docs/support.tsv: giveback na)",
            ),
            (
                mimo2,
                &["--kv-giveback", "reset"][..],
                "--kv-giveback: the mimo2 seat runs no giveback (docs/support.tsv: giveback na)",
            ),
        ] {
            assert_eq!(
                parse(usage, usage == mimo2, flags),
                Err(said.to_owned()),
                "{flags:?}"
            );
        }
        // The launcher takes `--kv-floor` out of a start's arguments before any seat parses them,
        // so a seat that attaches a floor and is handed the flag anyway is refused by name; a seat
        // that attaches none says so in the support table's words, as the launcher's own refusal
        // does ([`crate::llama_place::Flags::levers`]): the two texts are one.
        assert_eq!(
            parse(inkling2, false, &["--kv-floor", "8192"]),
            Err(
                "--kv-floor: the inkling2 seat's parser was handed it past the launcher, which \
                 takes it as BLOOMERY_KV_FLOOR before any seat reads its arguments; set \
                 BLOOMERY_KV_FLOOR"
                    .to_owned()
            )
        );
        for seat in ["mimo2", "nemotron", "raon1", "glm", "qwen3", "ergo", "host"] {
            let usage = format!("usage: bloomery-serve --model {seat} [--place W]");
            let args = ["--kv-floor".to_owned(), "8192".to_owned()];
            let (taken, _) = crate::llama_place::take(&args).expect("a floor");
            let target = crate::llama_place::Target {
                seat,
                layers: None,
                ctx_floor: 4096,
            };
            assert_eq!(
                parse(&usage, false, &["--kv-floor", "8192"]).map(drop),
                taken.levers(&target).map(drop).map_err(|e| e.to_string()),
                "{seat}: the seat parser and the launcher refuse in one text"
            );
        }
        // The seats that attach a K/V floor or a checkpoint under a word that is no family name
        // (`ds41`, `kimik3`) are read through the table of words, not refused as unknown.
        for seat in ["ds41", "kimik3", "qwen38", "hy4", "inkling2"] {
            let usage = format!("usage: bloomery-serve --model {seat} [--place W]");
            let e = parse(&usage, false, &["--kv-floor", "8192"]).expect_err(seat);
            assert!(e.contains("handed it past the launcher"), "{seat}: {e}");
        }
        // The launcher's grammar for the value is the pure servers' ([`serve::cachepolicy::Floor`]),
        // values and refusal text.
        for value in [
            "off",
            "1",
            "8192",
            "4294967295",
            "0",
            "-1",
            "+5",
            "007",
            "1e3",
            "",
            "4294967296",
            "Off",
            "8k",
            "all",
        ] {
            let mut policy = serve::cachepolicy::CachePolicy::default();
            let pure = policy.add(serve::cachepolicy::KV_FLOOR, value);
            let launcher =
                crate::llama_place::kv_floor_value("--kv-floor", value).map_err(|e| e.to_string());
            // The value taken and, where refused, the text: the two grammars are written apart
            // (the launcher's module has no edge to the serve crate) and read as one.
            assert_eq!(pure.is_ok(), launcher.is_ok(), "{value:?}");
            assert_eq!(
                pure.err(),
                launcher.err(),
                "{value:?}: the refusal's text is one text"
            );
        }
        // `--cache-ttl` is acted on by every seat's slots: taken wherever the seat sits.
        for usage in [mimo2, nemotron, inkling2] {
            let held = parse(usage, usage == mimo2, &["--cache-ttl", "60"]).expect("taken");
            assert_eq!(
                held.ttl(),
                Some(std::time::Duration::from_secs(60)),
                "{usage}"
            );
        }
        // The seats whose rows attach the give-back take it; the others are refused above.
        for seat in ["ds41", "kimik3", "qwen38", "hy4", "inkling2"] {
            let usage = format!("usage: bloomery-serve --model {seat} [--place W]");
            assert_eq!(
                parse(&usage, false, &["--kv-giveback", "reset"]).map(|p| p.giveback()),
                Ok(serve::cachepolicy::Giveback::Reset),
                "the {seat} row attaches the give-back, so its seat takes the flag"
            );
        }
        assert!(
            parse(
                inkling2,
                false,
                &["--cache-ttl", "0", "--kv-giveback", "off"]
            )
            .is_ok()
        );
        assert_eq!(
            bloomery_levers::KV_FLOOR,
            serve::cachepolicy::KV_FLOOR_LEVER
        );
    }

    /// A slot file's byte-form failures reach the server as their kinds: a refusal by name the
    /// request's, the stream's error the file's, a card with no page for the state's rows the
    /// request's too, any other failure of the card the engine's, and a restore whose
    /// reset failed too the engine's, whatever the restore's own kind was, with both named: only
    /// the engine's ends the server. Mutants: the `Reset` arm of [`byte_failure`] as `Format`; its
    /// `Card` arm as `Engine` for every error.
    #[test]
    fn a_slot_files_failures_reach_the_server_as_their_kinds() {
        use super::byte_failure;
        use bloomery_gpu::GpuError;
        use bloomery_gpu::checkpoint::bytes::Fail;
        use serve::StateError;
        let driver = || GpuError::Protocol {
            what: "a test copy",
            detail: "the card went".to_owned(),
        };
        let refusal = || Fail::Refused(GpuError::shape("a test state", "a short stream"));
        assert!(matches!(byte_failure(refusal()), StateError::Format(_)));
        let closed = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "the pipe closed");
        assert!(matches!(byte_failure(Fail::Io(closed)), StateError::Io(_)));
        assert!(matches!(
            byte_failure(Fail::Card(driver())),
            StateError::Engine(_)
        ));
        let full = || GpuError::NoRoom {
            what: "a test room",
            detail: "2097152 B of new pages".to_owned(),
            source: Box::new(driver()),
            asked: 2 << 20,
            free: Some(0),
            page: 2 << 20,
            spill: false,
        };
        assert!(matches!(
            byte_failure(Fail::Card(full())),
            StateError::Full(_)
        ));
        let StateError::Engine(_) = byte_failure(Fail::Card(full()).with_reset(Err(driver())))
        else {
            panic!("a failed reset after a full card is not the engine's");
        };
        let StateError::Engine(e) = byte_failure(refusal().with_reset(Err(driver()))) else {
            panic!("a failed reset after a refusal is not the engine's");
        };
        assert!(
            e.0.contains("a short stream") && e.0.contains("the card went"),
            "{}",
            e.0
        );
    }

    /// The 501 answers of a seat's server name the flags its command line takes: every flag of
    /// [`STARTS`] is one the seats' parsers take (`--embd-model` and `--embd-hf` the side seat's,
    /// `--slot-save-path` [`SeatFlags`]'s), and a server [`bind_server`] binds without a side
    /// model or slot directory names exactly those. Mutant: [`bind_server`] without
    /// `with_starts`.
    #[test]
    fn the_501_answers_name_the_flags_the_seats_take() {
        use std::io::{Read, Write};
        use std::path::PathBuf;

        use super::{Listen, STARTS, SeatFlags, bind_server};

        let _note = crate::start::slot_note_tests();
        let args = |a: &[&str]| a.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        #[cfg(feature = "hf")]
        for flag in STARTS.side_model {
            let (taken, rest) = crate::side_seat::Flags::take(&args(&[flag, "x"]))
                .unwrap_or_else(|e| panic!("{flag}: {e}"));
            assert!(taken.names() && rest.is_empty(), "{flag} names no model");
        }
        let slot = STARTS.slot_save.expect("the seats take a slot directory");
        let seat = SeatFlags::parse(&args(&[slot, "/slots"]), "usage", |_, _| Ok(false))
            .unwrap_or_else(|e| panic!("{slot}: {e}"));
        assert_eq!(seat.slot_save_path, Some(PathBuf::from("/slots")));

        let path = PathBuf::from("mock.gguf");
        let addr = bind_server(
            serve::MockEngine::new(64),
            Listen {
                host: "127.0.0.1",
                port: 0,
                alias: "mock".to_owned(),
                path: &path,
                template: "{%- for m in messages %}{{- m.content }}{%- endfor %}".to_owned(),
                preparation: None,
                slot_save_path: None,
                api_keys: serve::flag::ApiKeys::default(),
                parallel: 1,
                queue_depth: None,
                schema_jump: false,
                prompt_yield: true,
                side: None,
                script_filter: None,
                cache_ttl: None,
                cache_keep: true,
            },
        )
        .expect("bind")
        .spawn()
        .expect("spawn");
        let ask = |path: &str| {
            let mut s = std::net::TcpStream::connect(addr).expect("connect");
            let request = format!(
                "POST {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
                 Content-Length: 2\r\n\r\n{{}}"
            );
            s.write_all(request.as_bytes()).expect("write");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("read");
            raw
        };
        let embeddings = ask("/v1/embeddings");
        assert!(embeddings.contains(" 501 "), "{embeddings}");
        let named = if cfg!(feature = "hf") {
            "Start it with `--embd-model` or `--embd-hf`"
        } else {
            "it has no embeddings side model"
        };
        assert!(embeddings.contains(named), "{embeddings}");
        let slots = ask("/slots/0?action=save");
        assert!(slots.contains(" 501 "), "{slots}");
        assert!(
            slots.contains("Start it with `--slot-save-path`"),
            "{slots}"
        );
    }

    /// `--cache-ttl` reaches the server's slots through the one common bind: a seat's [`Listen`]
    /// carries it ([`SeatFlags::cache_ttl`] is its source), [`bind_server`] hands it to the slots,
    /// and `/metrics` says it as `cache_ttl_seconds`; none, or 0, says never. Mutants: `slot_config`
    /// without the field, `Listen::cache_ttl` ignored by `bind_server`, [`HoldsCache::cache_ttl`]
    /// reading the raw seconds (0 would be an instant expiry).
    #[test]
    fn the_cache_ttl_reaches_the_slots_of_the_server() {
        use std::io::{Read, Write};
        use std::path::PathBuf;
        use std::time::Duration;

        use super::{HoldsCache, Listen, SeatFlags, bind_server};

        let _note = crate::start::slot_note_tests();
        let seat = |ttl: &[&str]| {
            let args: Vec<String> = ttl.iter().map(|a| (*a).to_owned()).collect();
            SeatFlags::parse(&args, "usage: bloomery-serve --model nemotron", |_, _| {
                Ok(false)
            })
            .unwrap_or_else(|e| panic!("{ttl:?}: {e}"))
        };
        let path = PathBuf::from("mock.gguf");
        let metric = |flags: &[&str]| -> String {
            let flags = seat(flags);
            let addr = bind_server(
                serve::MockEngine::new(64),
                Listen {
                    host: "127.0.0.1",
                    port: 0,
                    alias: "mock".to_owned(),
                    path: &path,
                    template: "{%- for m in messages %}{{- m.content }}{%- endfor %}".to_owned(),
                    preparation: None,
                    slot_save_path: None,
                    api_keys: serve::flag::ApiKeys::default(),
                    parallel: 1,
                    queue_depth: None,
                    schema_jump: false,
                    prompt_yield: true,
                    side: None,
                    script_filter: None,
                    cache_ttl: flags.cache_ttl(),
                    cache_keep: flags.cache_keep(),
                },
            )
            .expect("bind")
            .spawn()
            .expect("spawn");
            let mut s = std::net::TcpStream::connect(addr).expect("connect");
            s.write_all(format!("GET /metrics HTTP/1.0\r\nHost: {addr}\r\n\r\n").as_bytes())
                .expect("write");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("read");
            raw.lines()
                .find(|l| l.starts_with("llamacpp:cache_ttl_seconds "))
                .unwrap_or_else(|| panic!("no cache_ttl_seconds row:\n{raw}"))
                .to_owned()
        };
        assert_eq!(
            seat(&["--cache-ttl", "60"]).cache_ttl(),
            Some(Duration::from_secs(60))
        );
        assert_eq!(seat(&["--cache-ttl", "0"]).cache_ttl(), None, "0 is never");
        assert_eq!(seat(&[]).cache_ttl(), None);
        assert_eq!(
            metric(&["--cache-ttl", "60"]),
            "llamacpp:cache_ttl_seconds 60"
        );
        assert_eq!(
            metric(&["--cache-ttl", "0"]),
            "llamacpp:cache_ttl_seconds 0"
        );
        assert_eq!(metric(&[]), "llamacpp:cache_ttl_seconds 0");
    }

    /// [`SeatFlags::bind`] gives its server's slots the time to live its flags took, from the one
    /// accessor ([`HoldsCache::cache_ttl`]) every seat's `check` reads for the walk of the seats
    /// ([`CheckedSeat::cache_ttl`]); the bind itself needs an engine and a tokenizer no host test
    /// has, so the line is read as text. Mutants: the line replaced by `None`, dropped.
    #[test]
    fn the_seat_flags_bind_reads_the_ttl_from_the_one_accessor() {
        let text = include_str!("bind.rs");
        // Spelled in two pieces so this test's own text does not hold the line it counts.
        let read = ["let cache_ttl = ", "self.cache_ttl();"].concat();
        assert_eq!(text.matches(&read).count(), 1, "{read} in SeatFlags::bind");
        let bind = text
            .split("pub fn bind(\n        self,")
            .nth(1)
            .expect("SeatFlags::bind");
        let bind = bind.split("\n    }\n").next().expect("its body");
        assert!(
            bind.contains(&read) && bind.contains("                cache_ttl,\n"),
            "{bind}"
        );
    }

    /// The server's prompt call plan through the seat's defaults: a part
    /// before the last is the unread call, and the last call is the unread
    /// call less its last id, then that id's step; a call that runs its head
    /// and reads no token is refused by name.
    mod prompt_plan {
        use std::sync::Arc;

        use runtime::prompt::CallEnd;

        use std::num::NonZeroUsize;
        use std::ops::Range;

        use super::super::{Cmd, PartGrid, Seat, call_token, serve_cmd};
        use crate::GateError;

        /// A seat that records each prompt call's ids and end and each step,
        /// its logits row filled with the position it stands at, and cuts a
        /// call into parts on `grid`.
        struct Ends {
            pos: usize,
            took: Vec<(Vec<u32>, CallEnd)>,
            steps: Vec<u32>,
            grid: Option<PartGrid>,
        }

        impl Seat for Ends {
            fn pos(&self) -> usize {
                self.pos
            }
            fn ctx_max(&self) -> usize {
                1 << 10
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
                self.prompt_call(ids, CallEnd::Argmax)
            }
            fn prompt_call(&mut self, ids: &[u32], end: CallEnd) -> Result<u32, GateError> {
                self.took.push((ids.to_vec(), end));
                self.pos += ids.len();
                Ok(5)
            }
            fn step(&mut self, last: u32) -> Result<u32, GateError> {
                self.steps.push(last);
                self.pos += 1;
                Ok(6)
            }
            fn prompt_passes(&self) -> Option<NonZeroUsize> {
                NonZeroUsize::new(self.grid?.every)
            }
            fn prompt_part(
                &mut self,
                call: Range<usize>,
                at: usize,
                _: &[usize],
            ) -> Result<usize, GateError> {
                if at < call.start {
                    return Err("a part that starts before its call".into());
                }
                Ok(self.grid.map_or(call.end, |g| g.end(at, call.end)))
            }
            fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
                row.fill(self.pos as f32);
                Ok(())
            }
            fn reset(&mut self) -> Result<(), GateError> {
                Ok(())
            }
            fn rollback(&mut self, _: u32) -> Result<(), GateError> {
                Ok(())
            }
            fn keep(&self, _: usize) -> (usize, Option<String>) {
                (0, None)
            }
            fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                Vec::new()
            }
            fn snapshot(&mut self) -> Result<Arc<dyn serve::Saved>, GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn resume(&mut self, _: &dyn serve::Saved) -> Result<(), GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn note(_: &serve::CacheNote) {}
        }

        #[test]
        fn a_prompt_call_reads_the_plan() {
            let mut g = Ends {
                pos: 0,
                took: Vec::new(),
                steps: Vec::new(),
                grid: None,
            };
            let (r, _) = serve_cmd(&mut g, Cmd::Prefill(vec![1, 2]), 4);
            assert_eq!(r.expect("the part"), 0);
            assert_eq!(
                g.took,
                vec![(vec![1, 2], CallEnd::Unread)],
                "a part runs no head"
            );
            let cmd = Cmd::PrefillNext {
                ids: vec![3, 4, 7],
                logits: Some(vec![0.0; 4]),
            };
            let (r, row) = serve_cmd(&mut g, cmd, 4);
            let (arg, row) = (r.expect("the last call"), row.expect("the lent row"));
            assert_eq!((arg, row[0]), (6, 5.0), "the step's answer and row");
            assert_eq!(g.took[1], (vec![3, 4], CallEnd::Unread));
            assert_eq!(g.steps, vec![7], "the last id stepped");
            assert_eq!(call_token(CallEnd::Unread, None).expect("unread"), 0);
            assert_eq!(call_token(CallEnd::Close, Some(9)).expect("read"), 9);
            let e = call_token(CallEnd::Argmax, None).expect_err("a headed call with no token");
            assert!(e.to_string().contains("read no token"), "{e}");
        }

        /// A part ends where the seat says, and a refusal names the call and
        /// the part.
        /// Mutant: `Cmd::Part` answering `call.end` without asking the seat.
        #[test]
        fn a_part_ends_where_the_seat_says() {
            let mut g = Ends {
                pos: 0,
                took: Vec::new(),
                steps: Vec::new(),
                grid: Some(PartGrid {
                    every: 100,
                    least: 10,
                }),
            };
            let part = |at| Cmd::Part {
                call: 5..230,
                at,
                marks: Vec::new(),
            };
            for (at, end) in [(5, 100), (100, 200), (200, 230)] {
                let (r, _) = serve_cmd(&mut g, part(at), 4);
                assert_eq!(r, Ok(end), "the part from {at}");
            }
            let (r, _) = serve_cmd(&mut g, part(4), 4);
            let e = r.expect_err("a part before its call");
            assert!(
                e.why.contains("part from 4 of the prompt call 5..230"),
                "{e:?}"
            );
            assert!(g.took.is_empty(), "asking runs nothing");
        }

        /// A cut falls on the grid, with the fewest ids or more on either side
        /// of it.
        /// Mutant: `PartGrid::end` without its `least`, on either side.
        #[test]
        fn a_grid_cuts_no_short_run() {
            let g = PartGrid {
                every: 1024,
                least: 512,
            };
            assert_eq!(g.end(0, 4096), 1024);
            assert_eq!(g.end(1024, 4096), 2048);
            assert_eq!(g.end(700, 4096), 2048, "324 ids before the grid's next");
            assert_eq!(g.end(512, 4096), 1024);
            assert_eq!(g.end(1024, 2559), 2559, "511 ids after the grid's next");
            assert_eq!(g.end(1024, 2560), 2048);
            assert_eq!(g.end(0, 900), 900);
        }
    }

    mod growth {
        use std::sync::{Arc, Mutex};

        use bloomery_gpu::GpuError;
        use gguf::Value;
        use serve::media::MediaFeed;
        use serve::{
            CacheNote, Engine, HostReads, RefusedGrowth, RoomAsk, Saved, SlotPass, SlotRow,
            StateError,
        };

        use super::super::{
            Failed, Seat, SeatEngine, SlotPassRow, SlotStep, Upcoming, Vocab, refused_slot,
            seat_failure,
        };
        use crate::GateError;

        /// The driver's refusal of one page.
        fn no_room() -> GpuError {
            GpuError::NoRoom {
                what: "a pooled key room",
                detail: "2097152 B of new pages".to_owned(),
                source: Box::new(GpuError::state("a page", "card bytes")),
                asked: 2 << 20,
                free: Some(0),
                page: 2 << 20,
                spill: false,
            }
        }

        /// [`no_room`] as the refusal of slot `slot`'s growth.
        fn slot_room(slot: usize) -> GpuError {
            GpuError::SlotRoom {
                slot,
                source: Box::new(no_room()),
            }
        }

        /// The refused slot is read through a session's error, whose source skips the card's error
        /// it holds, and never from an error that ends the engine: a page refused inside a call,
        /// and a fault word. A state whose rows have no page is the request's refusal that a later
        /// try may pass, a broken contract the one that no try passes.
        /// Mutants: `card_error` reading the error's sources without its `SessionError` arm (a
        /// session's refusal names no slot, and a state's reads as `Format`, the page's own cause);
        /// `seat_failure` with no `Full` arm.
        #[test]
        fn a_refused_growth_names_its_slot_through_the_sessions_error() {
            let session = |e: GpuError| app::SessionError::from(e);
            assert_eq!(refused_slot(&slot_room(2)), Some(2));
            assert_eq!(refused_slot(&session(slot_room(2))), Some(2));
            assert_eq!(refused_slot(&session(no_room())), None);
            let poisoned = GpuError::state("a step", "a sound model");
            assert_eq!(refused_slot(&session(poisoned)), None);
            for e in [slot_room(1), no_room()] {
                let e = session(e);
                assert!(
                    matches!(seat_failure(&e, "a resume".to_owned()), StateError::Full(why)
                        if why.starts_with("a resume: ") && why.contains("a pooled key room")),
                    "{e}"
                );
            }
            let shape = session(GpuError::shape("a resume", "another layout"));
            assert!(matches!(
                seat_failure(&shape, "a resume".to_owned()),
                StateError::Format(_)
            ));
        }

        /// What the seat was asked, in order.
        #[derive(Clone, Debug, PartialEq, Eq)]
        enum Did {
            Grow(Vec<usize>, Upcoming),
            Steps(Vec<usize>),
            Passes(Vec<usize>),
            Pass,
            /// A prompt call of this many ids.
            Prompt(usize),
            /// Where the next prompt call's prompt ends.
            Ends(usize),
            Step,
            Yield(usize),
            Covers(RoomAsk, Vec<usize>),
            Reads(RoomAsk, Vec<usize>),
            Plain(usize),
            Resume,
        }

        /// A seat of three slots, one of which (`short`) has no page for its next row until it is
        /// reset, or its passes are one row. A resume finds no page for the state's rows, which
        /// the seat says its reset clears (`resets`) or does not.
        struct Short {
            short: Option<usize>,
            resets: bool,
            /// Whether its prompt calls are told where their prompt ends.
            takes_end: bool,
            selected: usize,
            did: Arc<Mutex<Vec<Did>>>,
        }

        impl Short {
            fn note(&self, did: Did) {
                self.did.lock().expect("the record").push(did);
            }
        }

        impl Seat for Short {
            fn pos(&self) -> usize {
                1
            }
            fn ctx_max(&self) -> usize {
                1 << 10
            }
            fn pass_rows(&self) -> usize {
                2
            }
            fn slots(&self) -> usize {
                3
            }
            fn slot_drafts(&self) -> bool {
                true
            }
            fn select(&mut self, slot: usize) -> Result<(), GateError> {
                self.selected = slot;
                Ok(())
            }
            fn grow(&mut self, slots: &[usize], next: Upcoming) -> Result<(), GateError> {
                self.note(Did::Grow(slots.to_vec(), next));
                match self.short.filter(|s| slots.contains(s)) {
                    Some(slot) => Err(app::SessionError::from(slot_room(slot)).into()),
                    None => Ok(()),
                }
            }
            fn yield_room(&mut self) -> Result<u64, GateError> {
                self.note(Did::Yield(self.selected));
                Ok(4096)
            }
            fn idle_covers(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<bool, GateError> {
                self.note(Did::Covers(ask, idle.to_vec()));
                Ok(idle.contains(&2))
            }
            fn host_reads(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<HostReads, GateError> {
                self.note(Did::Reads(ask, idle.to_vec()));
                Ok(HostReads {
                    reads: 1 << 40,
                    held: idle.len() as u64,
                })
            }
            fn plain_passes(&mut self, slot: usize) -> Result<bool, GateError> {
                self.note(Did::Plain(slot));
                Ok(self.short.take_if(|s| *s == slot).is_some())
            }
            fn refused_put_resets(&self) -> bool {
                self.resets
            }
            fn takes_prompt_end(&self) -> bool {
                self.takes_end
            }
            fn prompt_ends(&mut self, end: usize) -> Result<(), GateError> {
                self.note(Did::Ends(end));
                Ok(())
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
                self.note(Did::Prompt(ids.len()));
                Ok(ids[ids.len() - 1] + 1)
            }
            fn prefill_media(&mut self, ids: &[u32], _: &[MediaFeed]) -> Result<u32, GateError> {
                self.prefill(ids)
            }
            fn step(&mut self, last: u32) -> Result<u32, GateError> {
                self.note(Did::Step);
                Ok(last + 1)
            }
            fn step_slots(&mut self, rows: &mut [SlotStep]) -> Result<(), String> {
                self.note(Did::Steps(rows.iter().map(|r| r.slot).collect()));
                for r in rows {
                    r.next = r.last + 1;
                }
                Ok(())
            }
            fn pass(&mut self, last: u32, out: &mut Vec<u32>) -> Result<serve::Drafted, GateError> {
                self.note(Did::Pass);
                out.push(last + 1);
                Ok(serve::Drafted::default())
            }
            fn pass_slots(&mut self, rows: &mut [SlotPassRow]) -> Result<(), String> {
                self.note(Did::Passes(rows.iter().map(|r| r.slot).collect()));
                for r in rows {
                    r.out.push(r.last + 1);
                }
                Ok(())
            }
            fn logits_into(&self, row: &mut [f32]) -> Result<(), GateError> {
                row.fill(0.5);
                Ok(())
            }
            fn reset(&mut self) -> Result<(), GateError> {
                if self.short == Some(self.selected) {
                    self.short = None;
                }
                Ok(())
            }
            fn rollback(&mut self, _: u32) -> Result<(), GateError> {
                Ok(())
            }
            fn keep(&self, _: usize) -> (usize, Option<String>) {
                (0, None)
            }
            fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                Vec::new()
            }
            fn least_run(&self) -> usize {
                400
            }
            fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
                Err("this seat serves rounds alone".into())
            }
            fn resume(&mut self, _: &dyn Saved) -> Result<(), GateError> {
                self.note(Did::Resume);
                Err(app::SessionError::from(no_room()).into())
            }
            fn note(_: &CacheNote) {}
        }

        /// The engine over [`Short`] with slot `short` out of pages, and its record.
        fn engine(short: usize) -> (SeatEngine, Arc<Mutex<Vec<Did>>>) {
            engine_of(short, true)
        }

        /// The fewest ids the seat asks of a cut reach the server's engine: the seat's own number, read
        /// at its open. Mutant: [`SeatEngine`] left to the trait's 0, which cuts at every message start.
        #[test]
        fn the_seats_least_run_is_the_engines() {
            let (e, _) = engine(1);
            assert_eq!(Engine::least_run(&e), 400);
        }

        /// [`engine`] over a seat whose refused resume its reset clears, or not (`resets`).
        fn engine_of(short: usize, resets: bool) -> (SeatEngine, Arc<Mutex<Vec<Did>>>) {
            engine_that(short, resets, false)
        }

        /// [`engine_of`] over a seat whose prompt calls are told where their prompt ends, or not (`takes_end`).
        fn engine_that(
            short: usize,
            resets: bool,
            takes_end: bool,
        ) -> (SeatEngine, Arc<Mutex<Vec<Did>>>) {
            let s = |t: &str| Value::String(t.to_owned());
            let k = |k: &str, v: Value| (format!("tokenizer.ggml.{k}"), v);
            let keys = [
                k("model", s("gpt2")),
                k("pre", s("qwen2")),
                k("tokens", Value::Array(["a", "b", "<end>"].map(s).to_vec())),
                k(
                    "token_type",
                    Value::Array([1, 1, 3].map(Value::I32).to_vec()),
                ),
                k("merges", Value::Array(vec![s("a b")])),
                k("eos_token_id", Value::U32(2)),
            ];
            let tok = tokenizer::Tokenizer::from_keys(&keys).expect("three tokens");
            let vocab = Arc::new(Vocab::new(tok).expect("a vocabulary with an end"));
            let did = Arc::new(Mutex::new(Vec::new()));
            let seat = Short {
                short: Some(short),
                resets,
                takes_end,
                selected: 0,
                did: Arc::clone(&did),
            };
            let engine = SeatEngine::spawn(
                move || Ok(seat),
                1 << 10,
                vocab,
                "no card".to_owned(),
                serve::EngineProps::default(),
                0,
            )
            .expect("the engine");
            (engine, did)
        }

        /// One step each of `slots`.
        fn steps(engine: &mut SeatEngine, slots: &[usize]) -> Result<Vec<u32>, String> {
            let mut rows: Vec<SlotRow<'_>> = (slots.iter())
                .map(|&slot| SlotRow {
                    slot,
                    last: 10 * slot as u32,
                    logits: None,
                    next: 0,
                })
                .collect();
            engine.step_slots(&mut rows).map_err(|e| e.to_string())?;
            Ok(rows.iter().map(|r| r.next).collect())
        }

        /// One pass each of `slots`.
        fn passes(engine: &mut SeatEngine, slots: &[usize]) -> Result<Vec<Vec<u32>>, String> {
            let mut outs = vec![Vec::new(); slots.len()];
            let mut rows: Vec<SlotPass<'_>> = (slots.iter().zip(&mut outs))
                .map(|(&slot, out)| SlotPass {
                    slot,
                    last: 10 * slot as u32,
                    out,
                    drafted: serve::Drafted::default(),
                    draw: None,
                })
                .collect();
            engine.advance_slots(&mut rows).map_err(|e| e.to_string())?;
            Ok(outs)
        }

        /// Where a prompt ends reaches the seat ahead of the prompt call it is told for, and only a seat that takes it.
        /// Mutants: [`SeatEngine`] left to the trait's own `prompt_ends`, which tells nobody; the command sent whether the
        /// seat takes it or not.
        #[test]
        fn a_prompts_end_reaches_a_seat_that_takes_it() {
            let grow = Did::Grow(vec![0], Upcoming::Rows(3));
            for takes in [true, false] {
                let (mut e, did) = engine_that(1, true, takes);
                e.prompt_ends(40).expect("the end");
                e.prefill_marked(&[7, 8, 9], &[], &[])
                    .expect("a prompt call");
                let told = takes.then_some(Did::Ends(40));
                let ran: Vec<Did> = (told.into_iter())
                    .chain([grow.clone(), Did::Prompt(3)])
                    .collect();
                assert_eq!(taken(&did), ran, "takes {takes}");
            }
        }

        /// The refusal of slot 1's growth before anything of the call ran.
        const UNRUN: Option<RefusedGrowth> = Some(RefusedGrowth {
            slot: 1,
            unrun: true,
        });

        /// The record so far, taken.
        fn taken(did: &Mutex<Vec<Did>>) -> Vec<Did> {
            std::mem::take(&mut *did.lock().expect("the record"))
        }

        /// A round, of steps or of passes, asks for every slot's pages before its first row: the
        /// slot that has none is named once, no row of the round runs, and the same round without
        /// it answers. The refusal is the last call's: a call that ran names no slot. After its
        /// reset the slot runs again.
        /// Mutants: either `grown` before a round removed (the round runs, `Steps`/`Passes` of
        /// three slots in the record); [`Link::reply`] leaving an older refusal in place.
        ///
        /// [`Link::reply`]: super::super::Link::reply
        #[test]
        fn a_round_runs_no_row_when_one_slot_cannot_grow() {
            let (mut e, did) = engine(1);
            let why = steps(&mut e, &[0, 1, 2]).expect_err("slot 1 has no page");
            assert!(why.contains("slot 1 cannot grow"), "{why}");
            assert_eq!(taken(&did), [Did::Grow(vec![0, 1, 2], Upcoming::Step)]);
            assert_eq!(e.refused_growth(), UNRUN);
            assert_eq!(e.refused_growth(), None, "a refusal is read once");

            assert_eq!(steps(&mut e, &[0, 2]), Ok(vec![1, 21]));
            passes(&mut e, &[0, 1, 2]).expect_err("slot 1 has no page");
            assert_eq!(
                taken(&did),
                [
                    Did::Grow(vec![0, 2], Upcoming::Step),
                    Did::Steps(vec![0, 2]),
                    Did::Grow(vec![0, 1, 2], Upcoming::Pass),
                ]
            );
            // Unread, the refusal is not the next call's.
            assert_eq!(passes(&mut e, &[0, 2]), Ok(vec![vec![1], vec![21]]));
            assert_eq!(e.refused_growth(), None);

            e.select_slot(1).expect("the slot");
            let mut out = Vec::new();
            e.advance(10, &mut out).expect_err("slot 1 has no page");
            assert_eq!(e.refused_growth(), UNRUN);
            e.reset().expect("the reset");
            taken(&did);
            e.advance(10, &mut out).expect("the slot has its page");
            assert_eq!(out, [11]);
            assert_eq!(taken(&did), [Did::Grow(vec![1], Upcoming::Pass), Did::Pass]);
        }

        /// Every call of one slot asks for all its rows' pages before it runs one, so that the
        /// server may make a refused call again: a step, a prompt call, a prompt call and the step
        /// after it. The logits buffer lent with a call that did not run is there for the next. A
        /// call of more rows than the context has left asks for none and is refused by its own
        /// name.
        /// Mutants: `room_for` answering at once (the calls run, `Step`/`Prompt` in the record);
        /// `lent_row` answering `None` (the last call has no buffer to fill).
        #[test]
        fn a_call_of_one_slot_runs_nothing_when_its_rows_have_no_page() {
            let (mut e, did) = engine(1);
            e.select_slot(1).expect("the slot");
            let mut row = [0.0; 3];
            let ask = |rows| vec![Did::Grow(vec![1], rows)];

            e.next(10, Some(&mut row)).expect_err("no page");
            assert_eq!(
                (e.refused_growth(), taken(&did)),
                (UNRUN, ask(Upcoming::Step))
            );
            e.prefill(&[7, 8, 9]).expect_err("no page");
            assert_eq!(
                (e.refused_growth(), taken(&did)),
                (UNRUN, ask(Upcoming::Rows(3)))
            );
            e.next_after(&[7, 8], Some(&mut row)).expect_err("no page");
            assert_eq!(
                (e.refused_growth(), taken(&did)),
                (UNRUN, ask(Upcoming::Rows(2)))
            );
            e.prefill(&vec![7; 1 << 10]).expect_err("past the context");
            assert_eq!((e.refused_growth(), taken(&did)), (None, Vec::new()));

            e.reset().expect("the reset");
            assert_eq!(e.next(10, Some(&mut row)).expect("a step"), 11);
            assert_eq!(row, [0.5; 3]);
        }

        /// What the server asks of a refused slot and of an idle one reaches the seat on the slot
        /// it names, and the passes after a yes run.
        /// Mutants: any of the commands answering the trait's default in the thread.
        #[test]
        fn an_idle_slots_memory_and_a_one_row_pass_are_the_seats_answers() {
            let (mut e, did) = engine(1);
            e.select_slot(2).expect("the slot");
            assert_eq!(e.yield_room().expect("the bytes"), 4096);
            let ask = RoomAsk {
                slot: 1,
                rows: 7,
                shares: true,
            };
            assert!(!e.idle_covers(ask, &[0]).expect("an answer"));
            assert!(e.idle_covers(ask, &[0, 2]).expect("an answer"));
            let reads = HostReads {
                reads: 1 << 40,
                held: 2,
            };
            assert_eq!(e.host_reads(ask, &[0, 2]).expect("an answer"), reads);
            assert_eq!(
                taken(&did),
                [
                    Did::Yield(2),
                    Did::Covers(ask, vec![0]),
                    Did::Covers(ask, vec![0, 2]),
                    Did::Reads(ask, vec![0, 2])
                ]
            );
            assert!(!e.plain_passes(0).expect("slot 0 was not refused"));
            assert!(e.plain_passes(1).expect("slot 1 has a page for a row"));
            assert_eq!(taken(&did), [Did::Plain(0), Did::Plain(1)]);
            assert_eq!(passes(&mut e, &[1]), Ok(vec![vec![11]]));
        }

        /// A state the card has no page for is the request's refusal on a seat whose reset clears
        /// what the put wrote, and ends the server on one that does not say so, with the card's
        /// words in both.
        /// Mutants: `kept_fatal` passing `Full` through for every seat; its condition turned.
        #[test]
        fn a_state_with_no_page_is_refused_only_where_the_reset_clears_it() {
            struct State;
            impl Saved for State {
                fn n_tokens(&self) -> usize {
                    4
                }
                fn n_bytes(&self) -> u64 {
                    0
                }
                fn keepable(&self, n: usize) -> usize {
                    n
                }
                fn as_any(&self) -> &dyn std::any::Any {
                    self
                }
            }
            for resets in [true, false] {
                let (mut e, did) = engine_of(1, resets);
                let refused = e.resume(&(Arc::new(State) as Arc<dyn Saved>));
                let full = match refused.expect_err("no page for the state") {
                    StateError::Full(why) => Some(why),
                    StateError::Engine(why) => {
                        assert!(why.0.contains("a pooled key room"), "{why}");
                        None
                    }
                    e => panic!("{e}"),
                };
                assert_eq!(full.is_some(), resets, "{full:?}");
                assert!(full.is_none_or(|why| why.contains("a pooled key room")));
                assert_eq!(taken(&did), [Did::Resume]);
            }
        }

        /// A failure with no kind keeps its words and names no slot.
        #[test]
        fn a_failure_in_words_names_no_slot() {
            let f = Failed::from("a refused call".to_owned());
            assert_eq!((f.why.as_str(), f.refused), ("a refused call", None));
        }
    }

    mod media {
        use std::sync::Arc;

        use serve::media::{ImageKey, MediaFeed};

        use super::super::{Cmd, Seat, serve_cmd};
        use crate::GateError;

        /// One recorded call: the ids it took, each feed's position and key.
        type Took = Vec<(Vec<u32>, Vec<(usize, u8)>)>;

        /// A feed of a two-position span whose image is keyed `key`, at `at`.
        fn feed(at: usize, key: u8) -> MediaFeed {
            MediaFeed {
                at,
                key: ImageKey([key; 32]),
                prepared: Arc::new(vision::Prepared::of_grid(
                    2,
                    vision::Patches {
                        plan: vision::GridPlan {
                            n_llm_h: 1,
                            n_llm_w: 1,
                            best_h: 14,
                            best_w: 14,
                        },
                        n_vit_h: 1,
                        n_vit_w: 1,
                        patch_len: 3,
                        bf16: vec![0; 3],
                    },
                )),
            }
        }

        /// A seat that takes images: its `prefill_media` records the call it
        /// took (the ids and each feed's position and key) and answers 7; its
        /// `prefill` answers 5; each call advances `pos` past its ids, as a
        /// seat does. Without the override, [`NoImages`] holds the trait's
        /// defaults over the same two.
        struct Images {
            pos: usize,
            took: Took,
        }

        impl Seat for Images {
            fn pos(&self) -> usize {
                self.pos
            }
            fn ctx_max(&self) -> usize {
                1 << 10
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
                self.took.push((ids.to_vec(), Vec::new()));
                self.pos += ids.len();
                Ok(5)
            }
            fn prefill_media(
                &mut self,
                ids: &[u32],
                feeds: &[MediaFeed],
            ) -> Result<u32, GateError> {
                self.took.push((
                    ids.to_vec(),
                    feeds.iter().map(|f| (f.at, f.key.0[0])).collect::<Vec<_>>(),
                ));
                self.pos += ids.len();
                Ok(7)
            }
            fn step(&mut self, _: u32) -> Result<u32, GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn logits_into(&self, _: &mut [f32]) -> Result<(), GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn reset(&mut self) -> Result<(), GateError> {
                Ok(())
            }
            fn rollback(&mut self, _: u32) -> Result<(), GateError> {
                Ok(())
            }
            fn keep(&self, _: usize) -> (usize, Option<String>) {
                (0, None)
            }
            fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                Vec::new()
            }
            fn snapshot(&mut self) -> Result<Arc<dyn serve::Saved>, GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn resume(&mut self, _: &dyn serve::Saved) -> Result<(), GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn note(_: &serve::CacheNote) {}
        }

        /// [`Images`] with the trait's `prefill_media` default: the same
        /// record shape tells which path each call took.
        struct NoImages {
            took: Took,
        }

        impl NoImages {
            /// The seat over a fresh record.
            fn new() -> NoImages {
                NoImages { took: Vec::new() }
            }
        }

        impl Seat for NoImages {
            fn pos(&self) -> usize {
                0
            }
            fn ctx_max(&self) -> usize {
                1 << 10
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<u32, GateError> {
                self.took.push((ids.to_vec(), Vec::new()));
                Ok(5)
            }
            fn step(&mut self, _: u32) -> Result<u32, GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn logits_into(&self, _: &mut [f32]) -> Result<(), GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn reset(&mut self) -> Result<(), GateError> {
                Ok(())
            }
            fn rollback(&mut self, _: u32) -> Result<(), GateError> {
                Ok(())
            }
            fn keep(&self, _: usize) -> (usize, Option<String>) {
                (0, None)
            }
            fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                Vec::new()
            }
            fn snapshot(&mut self) -> Result<Arc<dyn serve::Saved>, GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn resume(&mut self, _: &dyn serve::Saved) -> Result<(), GateError> {
                Err("this seat serves prompt calls alone".into())
            }
            fn note(_: &serve::CacheNote) {}
        }

        /// A `PrefillMedia` command is the seat's own `prefill_media` with
        /// its ids and each feed's position and key, and the seat's answer is
        /// the reply's; a call past the context is refused before it runs,
        /// naming the call and the position.
        #[test]
        fn a_prefill_media_command_reaches_the_seat() {
            let mut g = Images {
                pos: 3,
                took: Vec::new(),
            };
            let ids = vec![9u32, 4, 4, 8];
            let feeds = vec![feed(1, 2), feed(4, 3)];
            let (r, logits) = serve_cmd(&mut g, Cmd::PrefillMedia(ids.clone(), feeds), 8);
            assert_eq!(r.expect("the call"), 7);
            assert!(logits.is_none());
            assert_eq!(
                g.took,
                vec![(ids, vec![(1, 2u8), (4, 3)])],
                "one call, the ids and both feeds as the seat took them"
            );
            let long = vec![0u32; 1 << 10];
            let e = serve_cmd(&mut g, Cmd::PrefillMedia(long, vec![feed(0, 1)]), 8)
                .0
                .expect_err("a call past the context");
            assert!(
                e.why
                    .contains("prefill of 1024 ids with 1 image(s) from position 7"),
                "{e:?}"
            );
            assert_eq!(g.took.len(), 1, "the refused call reached no seat");
        }

        /// The trait's default ([`Seat::prefill_media`]): a call that carries
        /// no image is the seat's plain `prefill`, one that carries any is a
        /// named refusal — the engine that took no [`Seat::media_model`]
        /// never answers an image with text.
        #[test]
        fn the_default_seat_refuses_an_image_by_name() {
            let mut g = NoImages::new();
            let (r, _) = serve_cmd(&mut g, Cmd::PrefillMedia(vec![1, 2], Vec::new()), 8);
            assert_eq!(r.expect("the plain call"), 5);
            assert_eq!(g.took, vec![(vec![1, 2], Vec::new())]);
            let e = serve_cmd(
                &mut g,
                Cmd::PrefillMedia(vec![1, 2, 3], vec![feed(0, 1)]),
                8,
            )
            .0
            .expect_err("an image the default refuses");
            assert!(e.why.contains("this seat takes no image input"), "{e:?}");
            assert_eq!(g.took.len(), 1, "the refused call reached no prefill");
        }
    }

    mod give_back {
        use std::sync::Arc;
        use std::sync::mpsc;
        use std::thread::JoinHandle;

        use serve::{CacheNote, Saved};

        use super::super::{Cmd, Link, Reply, Seat, gave_back_reply};
        use crate::GateError;

        /// A seat with a K/V give-back: a reset gives back `each` bytes, and so does a cut to
        /// position 0 (a session's cut to 0 is a reset); a cut anywhere else gives nothing back.
        struct Gives {
            pos: usize,
            total: u64,
            each: u64,
        }

        impl Seat for Gives {
            fn pos(&self) -> usize {
                self.pos
            }
            fn ctx_max(&self) -> usize {
                1 << 10
            }
            fn prefill(&mut self, _: &[u32]) -> Result<u32, GateError> {
                Err("this seat serves resets alone".into())
            }
            fn step(&mut self, _: u32) -> Result<u32, GateError> {
                Err("this seat serves resets alone".into())
            }
            fn logits_into(&self, _: &mut [f32]) -> Result<(), GateError> {
                Err("this seat serves resets alone".into())
            }
            fn reset(&mut self) -> Result<(), GateError> {
                self.total += self.each;
                self.pos = 0;
                Ok(())
            }
            fn gave_back_bytes(&self) -> Option<u64> {
                Some(self.total)
            }
            fn rollback(&mut self, pos: u32) -> Result<(), GateError> {
                if pos == 0 {
                    return self.reset();
                }
                self.pos = pos as usize;
                Ok(())
            }
            fn keep(&self, _: usize) -> (usize, Option<String>) {
                (0, None)
            }
            fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                Vec::new()
            }
            fn note(_: &CacheNote) {}
            fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
                Err("this seat serves resets alone".into())
            }
            fn resume(&mut self, _: &dyn Saved) -> Result<(), GateError> {
                Err("this seat serves resets alone".into())
            }
        }

        /// A link to a thread that answers the commands that reach a seat's counter as the engine
        /// thread does (a reset and a cut through the seat, a read through
        /// [`gave_back_reply`]); joining it hands the seat back.
        fn give_link(seat: Gives) -> (Link, JoinHandle<Gives>) {
            let (tx, cmds) = mpsc::channel::<Cmd>();
            let (replies, rx) = mpsc::channel::<Reply>();
            let worker = std::thread::spawn(move || {
                let mut seat = seat;
                for cmd in cmds {
                    let reply = match cmd {
                        Cmd::GaveBack => gave_back_reply(&seat),
                        Cmd::Reset => {
                            seat.reset().expect("the seat resets");
                            answered(&seat)
                        }
                        Cmd::Rollback(pos) => {
                            seat.rollback(pos).expect("the seat cuts");
                            answered(&seat)
                        }
                        _ => panic!("the give-back thread answers resets, cuts and reads only"),
                    };
                    if replies.send(reply).is_err() {
                        break;
                    }
                }
                seat
            });
            let link = Link {
                tx: Some(tx),
                rx,
                refused: std::cell::Cell::new(None),
                logits: Vec::new(),
                scratch: Vec::new(),
            };
            (link, worker)
        }

        /// The reply of a command that carries no give-back total.
        fn answered(seat: &Gives) -> Reply {
            Reply {
                result: Ok(0),
                refused: None,
                logits: None,
                pos: seat.pos(),
                extra: super::super::Extra::None,
            }
        }

        /// The seat's total is read where it stands, whichever command moved it: after a reset,
        /// after a cut to 0 (the session's reset by another command) and after a cut that is no
        /// reset. A total kept on the handle's side and refreshed by the reset command alone
        /// reads 0 after the cut to 0, and the next clear then reports that cut's bytes as its
        /// own. Mutants: the read answered from a value cached at the last `Reset`; the reply's
        /// total left `None`.
        #[test]
        fn the_give_back_total_is_read_from_the_seat_after_any_command_that_moved_it() {
            let (mut link, worker) = give_link(Gives {
                pos: 40,
                total: 0,
                each: 4096,
            });
            assert_eq!(link.gave_back(), Some(0), "the opened seat's total");
            link.call(Cmd::Reset).expect("a reset");
            assert_eq!(link.gave_back(), Some(4096), "after a reset");
            link.call(Cmd::Rollback(0)).expect("a cut to 0");
            assert_eq!(
                link.gave_back(),
                Some(8192),
                "after a cut to 0, which no reset command answered"
            );
            link.call(Cmd::Rollback(10)).expect("a cut to 10");
            assert_eq!(link.gave_back(), Some(8192), "a cut that is no reset");
            drop(link);
            let seat = worker.join().expect("the seat's thread");
            assert_eq!(seat.total, 8192);
        }
    }

    mod slot_files {
        use std::io::{self, Read, Write};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::thread::JoinHandle;

        use serve::{
            CacheNote, EngineError, Flight, Landed, Pending, Saved, SavedState, StateError,
        };

        use bloomery_gpu::GpuError;
        use bloomery_gpu::checkpoint::saved::SeqView;
        use bloomery_gpu::checkpoint::staging::NoRoom;

        use super::super::{
            Cached, Cmd, Extra, Landing, Link, PIPE_CHUNK, PutBack, Reply, Seat, begin, begin_of,
            put_back, read_saved_of, restore_from, resume_of, resume_prefix_of, save_into, settle,
            snapshot_of, snapshot_size_of,
        };
        use crate::GateError;

        /// The [`Seat`] methods a slot file's command never calls.
        macro_rules! no_steps {
            () => {
                fn pos(&self) -> usize {
                    self.pos
                }
                fn ctx_max(&self) -> usize {
                    1 << 10
                }
                fn prefill(&mut self, _: &[u32]) -> Result<u32, GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn step(&mut self, _: u32) -> Result<u32, GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn logits_into(&self, _: &mut [f32]) -> Result<(), GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn reset(&mut self) -> Result<(), GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn rollback(&mut self, _: u32) -> Result<(), GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn keep(&self, _: usize) -> (usize, Option<String>) {
                    (0, None)
                }
                fn splits(&self, _: usize, _: usize, _: &[usize]) -> Vec<usize> {
                    Vec::new()
                }
                fn note(_: &CacheNote) {}
            };
        }

        /// The prompt-cache methods of a seat that serves slot files alone.
        macro_rules! no_cache {
            () => {
                fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
                    Err("this seat serves slot files alone".into())
                }
                fn resume(&mut self, _: &dyn Saved) -> Result<(), GateError> {
                    Err("this seat serves slot files alone".into())
                }
            };
        }

        /// A seat that keeps the trait's slot-file defaults.
        struct NoFiles {
            pos: usize,
        }

        impl Seat for NoFiles {
            no_steps!();
            no_cache!();
        }

        /// The positions [`Files`] stands at after a restore.
        const RESTORED: usize = 5;

        /// A seat whose state is `state`, which a restore replaces with what
        /// it read; `fail` makes both refuse with that kind instead.
        struct Files {
            pos: usize,
            state: Vec<u8>,
            fail: Option<Fail>,
        }

        #[derive(Clone, Copy)]
        enum Fail {
            Format,
            Engine,
        }

        impl Fail {
            fn error(self) -> StateError {
                match self {
                    Fail::Format => StateError::Format("a state of another model".to_owned()),
                    Fail::Engine => StateError::Engine(EngineError("the card fell off".to_owned())),
                }
            }
        }

        impl Seat for Files {
            no_steps!();
            no_cache!();

            fn save_state(&mut self, out: &mut dyn Write) -> Result<u64, StateError> {
                if let Some(f) = self.fail {
                    return Err(f.error());
                }
                out.write_all(&self.state)?;
                Ok(self.state.len() as u64)
            }

            fn restore_state(&mut self, input: &mut dyn Read) -> Result<usize, StateError> {
                if let Some(f) = self.fail {
                    return Err(f.error());
                }
                self.state.clear();
                input.read_to_end(&mut self.state)?;
                self.pos = RESTORED;
                Ok(RESTORED)
            }
        }

        /// A seat whose prompt-cache calls fail with `fail`'s error.
        struct Caches {
            pos: usize,
            fail: fn() -> GateError,
        }

        impl Seat for Caches {
            no_steps!();

            fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
                Err((self.fail)())
            }

            fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
                Err((self.fail)())
            }

            fn resume(&mut self, _: &dyn Saved) -> Result<(), GateError> {
                Err((self.fail)())
            }
        }

        /// A prompt-cache state of the positions it names, which no seat here
        /// takes back.
        struct Held(usize);

        impl Saved for Held {
            fn n_tokens(&self) -> usize {
                self.0
            }

            fn n_bytes(&self) -> u64 {
                0
            }

            fn keepable(&self, n: usize) -> usize {
                n.min(self.0)
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        /// What a landed copy cost.
        const COST: Landed = Landed {
            copy_ms: 1.5,
            slot_ms: 1.5,
            front_ms: None,
            calls: 6,
            alloc_ms: 0.0,
        };

        /// A copy that lands on its `at`-th poll; a wait lands it at once.
        struct Slow {
            polls: AtomicUsize,
            at: usize,
        }

        impl Flight for Slow {
            fn poll(&self) -> Result<Option<Landed>, StateError> {
                Ok((self.polls.fetch_add(1, Ordering::SeqCst) + 1 >= self.at).then_some(COST))
            }

            fn wait(&self) -> Result<Landed, StateError> {
                Ok(COST)
            }
        }

        /// A seat that copies its snapshots on a stream of its own and puts
        /// back the prefix it is asked for.
        struct Lazy {
            pos: usize,
            flight: Arc<Slow>,
            resumed: Vec<usize>,
        }

        impl Seat for Lazy {
            no_steps!();
            no_cache!();

            fn snapshots_async(&self) -> bool {
                true
            }

            fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
                Ok(Pending::new(Arc::new(Held(30)), self.flight.clone()))
            }

            fn resume_prefix(&mut self, _: &dyn Saved, n: usize) -> Result<usize, GateError> {
                self.resumed.push(n);
                Ok(n)
            }
        }

        /// A seat that keeps the trait's defaults for a begun copy and a
        /// prefix: its snapshot is taken on the call, its resume is the whole
        /// state's.
        struct Whole {
            pos: usize,
            resumes: usize,
            snapshots: usize,
        }

        impl Seat for Whole {
            no_steps!();

            fn snapshot_size(&mut self) -> Result<Option<u64>, GateError> {
                Ok(Some(0))
            }

            fn snapshot(&mut self) -> Result<Arc<dyn Saved>, GateError> {
                self.snapshots += 1;
                Ok(Arc::new(Held(30)))
            }

            fn resume(&mut self, _: &dyn Saved) -> Result<(), GateError> {
                self.resumes += 1;
                Ok(())
            }
        }

        /// An error whose source is the one it wraps, as a seat's own error
        /// wraps the body's.
        #[derive(Debug)]
        struct Wrapped(GpuError);

        impl std::fmt::Display for Wrapped {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "the session refused")
            }
        }

        impl std::error::Error for Wrapped {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }

        /// A link to a thread that answers a seat's state commands as the
        /// engine thread does ([`save_into`], [`restore_from`],
        /// [`snapshot_of`], [`resume_of`]); joining it hands the seat back.
        fn file_link<S: Seat + Send>(mut seat: S) -> (Link, JoinHandle<S>) {
            let (tx, cmds) = mpsc::channel::<Cmd>();
            let (replies, rx) = mpsc::channel::<Reply>();
            let worker = std::thread::spawn(move || {
                for cmd in cmds {
                    let extra = match cmd {
                        Cmd::SaveState(chunks) => Extra::State(save_into(&mut seat, chunks)),
                        Cmd::RestoreState(chunks) => Extra::State(restore_from(&mut seat, chunks)),
                        Cmd::Save => Extra::Saved(snapshot_of(&mut seat)),
                        Cmd::SaveSize => Extra::SaveSize(snapshot_size_of(&mut seat)),
                        Cmd::ReadSaved(bytes, n) => Extra::Read(read_saved_of(&mut seat, bytes, n)),
                        Cmd::Resume(state) => Extra::Resumed(resume_of(&mut seat, &*state)),
                        Cmd::SaveBegin => Extra::Begun(begin_of(&mut seat)),
                        Cmd::SavePoll(p) => Extra::Polled(p.flight().poll()),
                        Cmd::SaveWait(p) => Extra::Polled(p.flight().wait().map(Some)),
                        Cmd::ResumePrefix(state, n) => {
                            Extra::Prefix(resume_prefix_of(&mut seat, &*state, n))
                        }
                        _ => panic!("the file thread answers a seat's state commands only"),
                    };
                    let reply = Reply {
                        result: Ok(0),
                        refused: None,
                        logits: None,
                        pos: seat.pos(),
                        extra,
                    };
                    if replies.send(reply).is_err() {
                        break;
                    }
                }
                seat
            });
            let link = Link {
                tx: Some(tx),
                rx,
                refused: std::cell::Cell::new(None),
                logits: Vec::new(),
                scratch: Vec::new(),
            };
            (link, worker)
        }

        /// A copy begun on the engine thread is asked and waited for there: the
        /// begun state reaches the link at once, a poll answers nothing while
        /// the copy runs and its cost once it has landed, a wait answers the
        /// cost, and a prefix goes back through the seat's own call; a seat
        /// that keeps the defaults takes its snapshot on the call (landed
        /// already, its `snapshots_async` false) and puts the whole state back,
        /// saying so.
        #[test]
        fn a_begun_copy_is_asked_and_waited_for_on_the_engine_thread() {
            let flight = Arc::new(Slow {
                polls: AtomicUsize::new(0),
                at: 2,
            });
            let lazy = Lazy {
                pos: 30,
                flight: Arc::clone(&flight),
                resumed: Vec::new(),
            };
            assert!(lazy.snapshots_async());
            let (mut link, worker) = file_link(lazy);
            let p = link.snapshot_begin().expect("a begun copy");
            assert_eq!(p.state().n_tokens(), 30);
            assert_eq!(
                link.flight(&p, false).expect("a poll"),
                None,
                "still running"
            );
            assert_eq!(
                link.flight(&p, false).expect("a poll"),
                Some(COST),
                "landed"
            );
            assert_eq!(link.flight(&p, true).expect("a wait"), Some(COST));
            assert_eq!(link.resume_prefix(p.state(), 12).expect("a prefix"), 12);
            link.tx = None;
            let seat = worker.join().expect("the file thread");
            assert_eq!(seat.resumed, vec![12]);
            assert_eq!(
                flight.polls.load(Ordering::SeqCst),
                2,
                "a wait is not a poll"
            );

            let whole = Whole {
                pos: 30,
                resumes: 0,
                snapshots: 0,
            };
            assert!(!whole.snapshots_async());
            let (mut link, worker) = file_link(whole);
            let p = link.snapshot_begin().expect("a snapshot on the call");
            assert_eq!(
                link.flight(&p, false).expect("a poll"),
                Some(Landed::default())
            );
            assert_eq!(
                link.resume_prefix(p.state(), 12).expect("a whole resume"),
                30
            );
            link.tx = None;
            assert_eq!(worker.join().expect("the file thread").resumes, 1);
        }

        #[test]
        fn a_snapshot_size_crosses_the_link_without_copying() {
            let (mut link, worker) = file_link(Whole {
                pos: 30,
                resumes: 0,
                snapshots: 0,
            });
            assert_eq!(link.snapshot_size().expect("a size query"), Some(0));
            link.tx = None;
            let seat = worker.join().expect("the file thread");
            assert_eq!(seat.snapshots, 0);
            assert_eq!(seat.pos, 30);
        }

        /// A body's sequence state of `.0` positions, every one a point.
        struct Rows(u32);

        impl SeqView for Rows {
            fn positions(&self) -> u32 {
                self.0
            }

            fn bytes(&self) -> usize {
                self.0 as usize * 8
            }

            fn keep_point(&self, n: u32) -> u32 {
                n.min(self.0)
            }
        }

        /// A copy on a lane that has landed once `ready` is set; `lands`
        /// counts the waits for it.
        struct Copy {
            ready: AtomicBool,
            lands: AtomicUsize,
        }

        impl Landing for Copy {
            fn ready(&self) -> Result<bool, GpuError> {
                Ok(self.ready.load(Ordering::SeqCst))
            }

            fn land(&self) -> Result<Landed, GpuError> {
                self.lands.fetch_add(1, Ordering::SeqCst);
                self.ready.store(true, Ordering::SeqCst);
                Ok(COST)
            }
        }

        fn copy() -> Arc<Copy> {
            Arc::new(Copy {
                ready: AtomicBool::new(false),
                lands: AtomicUsize::new(0),
            })
        }

        /// A seat whose staging pool has no room for the state it was asked
        /// to begin, and says so as the body's [`NoRoom`] under its own error.
        struct Short {
            pos: usize,
            wrapped: bool,
        }

        impl Seat for Short {
            no_steps!();
            no_cache!();

            fn snapshots_async(&self) -> bool {
                true
            }

            fn snapshot_begin(&mut self) -> Result<Pending, GateError> {
                let short = NoRoom {
                    need: 4096,
                    held: 8192,
                    lent: 6144,
                };
                if self.wrapped {
                    return Err(Box::new(Pooled(short)));
                }
                begin::<Rows, ()>(Err(short), || Ok(()))
            }
        }

        /// An error whose source is a pool's refusal, as a seat's own error
        /// wraps the body's.
        #[derive(Debug)]
        struct Pooled(NoRoom);

        impl std::fmt::Display for Pooled {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "the save failed")
            }
        }

        impl std::error::Error for Pooled {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }

        /// A pool with no room for a save is the server's `NoRoom` with the
        /// pool's three numbers (which it answers by evicting and asking
        /// again), whether the seat hands the refusal up as it is or wrapped
        /// in its own error — never `Engine`, which ends the server.
        #[test]
        fn a_full_pool_is_the_servers_no_room_not_an_engine_failure() {
            for wrapped in [false, true] {
                let (mut link, worker) = file_link(Short { pos: 30, wrapped });
                let Err(e) = link.snapshot_begin() else {
                    panic!("wrapped {wrapped}: a pool with no room began a copy");
                };
                match e {
                    StateError::NoRoom { need, held, lent } => {
                        assert_eq!((need, held, lent), (4096, 8192, 6144), "wrapped {wrapped}");
                    }
                    other => panic!("wrapped {wrapped}: {other:?} is not NoRoom"),
                }
                assert_eq!(e.fallback(), Some("full"));
                link.tx = None;
                worker.join().expect("the file thread");
            }
        }

        /// The body's state of a begun copy is read only after the copy has
        /// landed: [`Cached::body`] waits for it, once for every reader, and
        /// the server's flight answers nothing while the copy runs and its
        /// cost after. A state taken on the request path waits for nothing.
        #[test]
        fn a_cached_state_is_read_only_after_its_copy_landed() {
            let lane = copy();
            let landing: Arc<dyn Landing> = lane.clone();
            let p = begin(Ok((Rows(30), landing)), || Ok(7_u8)).expect("a begun state");
            assert_eq!(p.state().n_tokens(), 30);
            assert_eq!(p.state().n_bytes(), 240);
            assert_eq!(p.state().keepable(12), 12);
            assert_eq!(p.flight().poll().expect("a poll"), None, "still running");
            assert_eq!(lane.lands.load(Ordering::SeqCst), 0, "a poll does not wait");

            let saved = Cached::<Rows, u8>::of(&**p.state(), "a test body's").expect("this seat's");
            assert_eq!(saved.draft, 7);
            assert_eq!(saved.body().expect("the body").positions(), 30);
            assert_eq!(
                lane.lands.load(Ordering::SeqCst),
                1,
                "the body is read before its copy landed"
            );
            assert_eq!(p.flight().poll().expect("a poll"), Some(COST));
            assert_eq!(p.flight().wait().expect("a wait"), COST);

            let Err(e) = Cached::<Rows, u16>::of(&**p.state(), "a test body's") else {
                panic!("a state of another seat's draft side was taken");
            };
            assert!(e.to_string().contains("not a test body's"), "{e}");

            let own = Cached::landed(Rows(5), ());
            assert_eq!(own.body().expect("the body").positions(), 5);
        }

        /// A seat whose draft steps [`put_back`] drives, each recorded; one
        /// of them may refuse.
        struct Steps {
            calls: Vec<&'static str>,
            refuse: Option<&'static str>,
        }

        impl Steps {
            fn step(&mut self, name: &'static str) -> Result<(), GateError> {
                self.calls.push(name);
                match self.refuse {
                    Some(r) if r == name => Err(format!("{name} refused").into()),
                    _ => Ok(()),
                }
            }
        }

        impl PutBack for Steps {
            type Body = Rows;
            type Side = u8;

            fn takes(&self, _: &u8) -> Result<(), GateError> {
                match self.refuse {
                    Some("takes") => Err("takes refused".into()),
                    _ => Ok(()),
                }
            }

            fn reset_selected(&mut self) -> Result<(), GateError> {
                self.step("reset")
            }

            fn unpark(&mut self, _: &u8) -> Result<(), GateError> {
                self.step("unpark")
            }
        }

        /// A put-back is the side's check, the reset, the body's restore on
        /// the copy that landed, then the side put back, in that order; a
        /// state of another seat, a side refused or a body refused stops it
        /// before the next step, and the unpark is the last step of every
        /// whole run.
        #[test]
        fn a_put_back_runs_its_steps_in_order_and_stops_at_a_refusal() {
            let lane = copy();
            let landing: Arc<dyn Landing> = lane.clone();
            let p = begin(Ok((Rows(30), landing)), || Ok(7_u8)).expect("a begun state");
            let run = |refuse: Option<&'static str>, put: Result<u32, GpuError>| {
                let mut seat = Steps {
                    calls: Vec::new(),
                    refuse,
                };
                let r = put_back(&mut seat, &**p.state(), "a test body's", |s, body| {
                    assert_eq!(body.positions(), 30);
                    s.calls.push("put");
                    put
                });
                (r, seat.calls)
            };
            let (r, calls) = run(None, Ok(12));
            assert_eq!(r.expect("a put-back"), 12);
            assert_eq!(calls, ["reset", "put", "unpark"]);
            assert_eq!(
                lane.lands.load(Ordering::SeqCst),
                1,
                "the copy is waited for"
            );

            let (r, calls) = run(Some("takes"), Ok(12));
            assert!(r.is_err());
            assert!(calls.is_empty(), "a refused side reached {calls:?}");

            let (r, calls) = run(Some("reset"), Ok(12));
            assert!(r.is_err());
            assert_eq!(calls, ["reset"], "a refused reset reached the restore");

            let (r, calls) = run(
                None,
                Err(GpuError::Shape {
                    what: "test",
                    detail: "no".to_owned(),
                }),
            );
            assert!(r.is_err());
            assert_eq!(
                calls,
                ["reset", "put"],
                "a refused restore reached the unpark"
            );

            let (r, calls) = run(Some("unpark"), Ok(12));
            assert!(r.is_err());
            assert_eq!(calls, ["reset", "put", "unpark"]);

            let mut seat = Steps {
                calls: Vec::new(),
                refuse: None,
            };
            let other = Cached::landed(Rows(5), 1_u16);
            let Err(e) = put_back(&mut seat, &other, "a test body's", |_, _| Ok(5)) else {
                panic!("a state of another seat's side was put back");
            };
            assert!(e.to_string().contains("not a test body's"), "{e}");
            assert!(seat.calls.is_empty(), "{:?}", seat.calls);
        }

        /// `n` bytes of a pattern that repeats past no chunk boundary.
        fn pattern(n: usize, salt: u8) -> Vec<u8> {
            (0..n).map(|i| (i % 251) as u8 ^ salt).collect()
        }

        /// A writer whose every write fails, as a full disk does.
        struct Full;

        impl Write for Full {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("no space left on the device"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        /// A state of several chunks and a partial one crosses the pipe byte
        /// for byte, each way: the seat's bytes reach the server's `out`, the
        /// file's bytes reach the seat, and the answers count them.
        #[test]
        fn a_slot_state_crosses_the_pipe_byte_for_byte() {
            let n = 3 * PIPE_CHUNK + 17;
            let state = pattern(n, 0);
            let (mut link, worker) = file_link(Files {
                pos: 9,
                state: state.clone(),
                fail: None,
            });
            let mut out = Vec::new();
            let saved = link.save_state(&mut out).expect("a save");
            assert_eq!(
                saved,
                SavedState {
                    n_tokens: 9,
                    n_bytes: n as u64
                }
            );
            assert!(out == state, "the saved bytes differ from the seat's");
            let file = pattern(n, 0x5a);
            let restored = link.restore_state(&mut file.as_slice()).expect("a restore");
            assert_eq!(
                restored,
                SavedState {
                    n_tokens: RESTORED,
                    n_bytes: n as u64
                }
            );
            link.tx = None;
            let seat = worker.join().expect("the file thread");
            assert!(
                seat.state == file,
                "the seat read other bytes than the file's"
            );
        }

        /// A seat that keeps the trait's defaults answers `Unsupported` both
        /// ways (the server's 501), and a save writes nothing.
        #[test]
        fn the_default_seat_answers_unsupported() {
            let (mut link, worker) = file_link(NoFiles { pos: 3 });
            let mut out = Vec::new();
            let e = link.save_state(&mut out).expect_err("the default save");
            assert!(
                matches!(e, StateError::Unsupported("slot save/restore")),
                "{e:?}"
            );
            assert!(out.is_empty(), "the default save wrote {} bytes", out.len());
            let file = pattern(PIPE_CHUNK + 1, 0);
            let e = link
                .restore_state(&mut file.as_slice())
                .expect_err("the default restore");
            assert!(
                matches!(e, StateError::Unsupported("slot save/restore")),
                "{e:?}"
            );
            link.tx = None;
            worker.join().expect("the file thread");
        }

        /// The kind crosses the thread: a refusal stays `Format` (its words
        /// as the seat gave them), an engine failure stays `Engine` (with the
        /// command and the position), and an error of the server's `out` is
        /// `Io`. An engine failure is never hidden behind the stream's error.
        #[test]
        fn a_state_error_keeps_its_kind() {
            let (mut link, worker) = file_link(Files {
                pos: 9,
                state: Vec::new(),
                fail: Some(Fail::Format),
            });
            let e = link
                .restore_state(&mut [1u8, 2, 3].as_slice())
                .expect_err("a refused restore");
            assert!(
                matches!(&e, StateError::Format(m) if m == "a state of another model"),
                "{e:?}"
            );
            link.tx = None;
            worker.join().expect("the file thread");

            let (mut link, worker) = file_link(Files {
                pos: 9,
                state: Vec::new(),
                fail: Some(Fail::Engine),
            });
            let e = link.save_state(&mut Vec::new()).expect_err("a failed save");
            assert!(
                matches!(&e, StateError::Engine(EngineError(m))
                    if m == "save at position 9: the card fell off"),
                "{e:?}"
            );
            link.tx = None;
            worker.join().expect("the file thread");

            let (mut link, worker) = file_link(Files {
                pos: 9,
                state: pattern(3 * PIPE_CHUNK, 0),
                fail: None,
            });
            let e = link
                .save_state(&mut Full)
                .expect_err("a save to a full disk");
            assert!(
                matches!(&e, StateError::Io(io) if io.to_string() == "no space left on the device"),
                "{e:?}"
            );
            link.tx = None;
            worker.join().expect("the file thread");

            let stream = || Err(io::Error::other("no space left on the device"));
            let engine = Err(StateError::Engine(EngineError(
                "the card fell off".to_owned(),
            )));
            assert!(matches!(
                settle(engine, stream()),
                Err(StateError::Engine(_))
            ));
            let format = Err(StateError::Format("a broken pipe".to_owned()));
            assert!(matches!(settle(format, stream()), Err(StateError::Io(_))));
        }

        /// A prompt-cache state the seat refuses by name — a `GpuError` of
        /// kind `Shape` or `State`, itself or in the chain — reaches the
        /// server as `Format`, the request's (the server keeps no state or
        /// resets the slot), not `Engine`, which would end it. Any other
        /// failure stays the engine's.
        #[test]
        fn a_refused_cache_state_is_the_requests() {
            fn waits() -> GateError {
                Box::new(GpuError::Shape {
                    what: "deepseek41 sequence state",
                    detail: "a call while the pass of slots [0, 1] waits for its commit".to_owned(),
                })
            }
            fn missing() -> GateError {
                Box::new(Wrapped(GpuError::State {
                    what: "deepseek41 sequence state",
                    missing: "a reset",
                }))
            }
            fn lost() -> GateError {
                Box::new(GpuError::Protocol {
                    what: "the host tier",
                    detail: "a go that did not land".to_owned(),
                })
            }
            fn unnamed() -> GateError {
                "a saved state that is not this body's".into()
            }
            let held: Arc<dyn Saved> = Arc::new(Held(4));
            let cases: [(fn() -> GateError, bool); 4] = [
                (waits, true),
                (missing, true),
                (lost, false),
                (unnamed, false),
            ];
            for (fail, refused) in cases {
                let (mut link, worker) = file_link(Caches { pos: 7, fail });
                let size = link.snapshot_size().expect_err("a failed size query");
                let saved = link.snapshot().map(|_| ()).expect_err("a failed snapshot");
                let resumed = link.resume(&held).expect_err("a failed resume");
                let begun = link
                    .snapshot_begin()
                    .map(|_| ())
                    .expect_err("a failed begin");
                let prefix = link.resume_prefix(&held, 3).expect_err("a failed prefix");
                let want = fail().to_string();
                for (e, head) in [
                    (&size, "snapshot size at position 7: "),
                    (&saved, "snapshot at position 7: "),
                    (&resumed, "resume of a state of 4 positions: "),
                    (&begun, "snapshot begun at position 7: "),
                    (
                        &prefix,
                        "resume of the first 3 positions of a state of 4 positions: ",
                    ),
                ] {
                    let m = match e {
                        StateError::Format(m) if refused => m,
                        StateError::Engine(EngineError(m)) if !refused => m,
                        other => panic!("{want}: {other:?}"),
                    };
                    assert_eq!(*m, format!("{head}{want}"));
                }
                link.tx = None;
                worker.join().expect("the file thread");
            }
        }
    }

    mod cache_ram {
        use super::super::{CacheRam, HostRead};
        use crate::generate::Place;
        use crate::residency38::{
            CHECKPOINTS_RESERVE, Seqs, check_reserve, checkpoints_pinned, checkpoints_reserved,
            glm_machine, reserve_checkpoints,
        };
        use model::placement::{Host, Machine, Node};
        use runtime::seqstate::{HOST_BUDGET, Price};

        /// One GLM checkpoint's bytes: 34 KDA layers' recurrent state and
        /// conv ring (5,275,648 B a layer).
        const GLM_POINT: u64 = 34 * 5_275_648;
        /// The spacing of a GLM prompt call's inner checkpoints.
        const GLM_EVERY: u32 = 512;
        /// GLM's price: its point and its spacing.
        const GLM_PRICE: Price = Price {
            point_bytes: GLM_POINT,
            every: GLM_EVERY,
        };
        /// A price whose slot of 4,096 positions takes the four points of 1 GiB
        /// the host budget fits: 4 GiB a slot.
        const FOUR_GIB: Price = Price {
            point_bytes: 1 << 30,
            every: 512,
        };

        /// A machine of `os` reserved bytes on the host and nothing else.
        fn machine(os: u64) -> Machine {
            Machine {
                cards: Vec::new(),
                tiers: Vec::new(),
                nodes: vec![Node {
                    host: Host {
                        usable_bytes: 0,
                        reserves: vec![("os".to_owned(), os)],
                    },
                    unified: None,
                }],
            }
        }

        /// The default budget's zero is a named record, not a silent one: a
        /// reading that leaves nothing past the need and the pool gives
        /// `ram=0` with a `why=` naming the arithmetic, and the `cache` line
        /// carries it; a leftover halves under the cap with no why, and one
        /// byte left halves to a named zero too.
        #[test]
        fn a_default_budget_of_zero_names_its_terms() {
            let (ram, why) = CacheRam::default_of(10_000, 6_000, 1_000);
            assert_eq!((ram, why.is_none()), (1_500, true));
            for available in [6_000 + 1_000, 6_000 + 1_000 + 1] {
                let (ram, why) = CacheRam::default_of(available, 6_000, 1_000);
                assert_eq!(ram, 0, "nothing left at {available} B");
                let why = why.expect("the zero is named");
                for part in [
                    format!("the reading {available} B leaves"),
                    "past need 6000 B + pool 1000 B".to_owned(),
                    "no prompt cache".to_owned(),
                ] {
                    assert!(why.contains(&part), "{part:?} in {why}");
                }
            }
            let (_, why) = CacheRam::default_of(6_000, 6_000, 1_000);
            let line = CacheRam {
                ram: 0,
                set: false,
                available: 6_000,
                reading: HostRead::Given,
                need: 6_000,
                pool: 1_000,
                tier: 0,
                paged: 0,
                checkpoints: 0,
                why,
            }
            .line();
            assert!(line.contains("ram=0"), "{line}");
            assert!(line.contains(" why=the reading 6000 B leaves"), "{line}");
        }

        /// A plan the NVMe tier split takes no default budget: the split
        /// fills the room past the tier's floor (its arena and the host
        /// experts it keeps, inside the need), so a reading past the need is
        /// rounding or drift — on a split with an arena and on one without
        /// (the mapping path), the budget is 0 and `why=` names the split, and
        /// the line prints the arena as `tier` and the drive's bytes as
        /// `paged`. A set budget keeps its value. A need under the arena it
        /// holds, read without it, and an arena on a plan that pages nothing
        /// are refused by name.
        #[test]
        fn a_split_plan_takes_no_default_budget() {
            let checkpoints =
                checkpoints_pinned(Seqs::priced(1, FOUR_GIB), 4_096).expect("a reserve");
            let (plan, pool, arena, paged) = (6_000u64, 1_000u64, 2_000u64, 3_000u64);
            let available = 100_000 + checkpoints;
            for (tier, paged) in [(arena, paged), (0, paged)] {
                let c = CacheRam::at(
                    None,
                    (available, HostRead::Given),
                    plan + tier + checkpoints,
                    pool,
                    (tier, paged),
                    checkpoints,
                )
                .expect("the budget");
                assert_eq!((c.ram, c.tier, c.paged), (0, tier, paged));
                let why = c.why.as_deref().expect("the zero is named");
                for part in [
                    "the NVMe tier's split fills the room past its floor".to_owned(),
                    format!("arena {tier} B"),
                    format!("{paged} B read from the drive"),
                    "no prompt cache".to_owned(),
                ] {
                    assert!(why.contains(&part), "{part:?} in {why}");
                }
                let line = c.line();
                assert!(
                    line.contains(&format!(" tier={tier} paged={paged} ")),
                    "{line}"
                );
                let set = CacheRam::at(
                    Some(4_096),
                    (available, HostRead::Given),
                    plan + tier + checkpoints,
                    pool,
                    (tier, paged),
                    checkpoints,
                )
                .expect("the set budget");
                assert_eq!((set.ram, set.why.as_deref()), (4_096, None));
            }
            let Err(e) = CacheRam::at(
                None,
                (available, HostRead::Given),
                plan - 5_000,
                pool,
                (arena, paged),
                checkpoints,
            ) else {
                panic!("a need without its arena is refused");
            };
            let e = e.to_string();
            assert!(e.contains("under the NVMe tier arena 2000 B"), "{e}");
            let Err(e) = CacheRam::at(
                None,
                (available, HostRead::Given),
                plan + arena,
                pool,
                (arena, 0),
                checkpoints,
            ) else {
                panic!("an arena on a plan that pages nothing is refused");
            };
            let e = e.to_string();
            assert!(
                e.contains("arena of 2000 B and pages no routed expert"),
                "{e}"
            );
        }

        /// A default budget too small for one saved state is off: `holding`
        /// at one byte over it gives 0 with a `why=` naming both, at the
        /// state's own bytes it keeps the budget, a zero stays the zero it
        /// was, and a set budget keeps its value at any state size.
        #[test]
        fn a_default_under_one_saved_state_is_off() {
            let (need, pool) = (6_000u64, 1_000u64);
            let available = need + pool + 100_000;
            let at = |set: Option<u64>| {
                CacheRam::at(set, (available, HostRead::Given), need, pool, (0, 0), 0)
                    .expect("the budget")
            };
            assert_eq!(at(None).ram, 50_000);
            let off = at(None).holding(50_001);
            assert_eq!(off.ram, 0);
            let why = off.why.as_deref().expect("the zero is named");
            assert!(
                why.contains("the default budget 50000 B is under one saved state's 50001 B"),
                "{why}"
            );
            assert!(off.line().contains("ram=0 rule=default"), "{}", off.line());
            let kept = at(None).holding(50_000);
            assert_eq!((kept.ram, kept.why.as_deref()), (50_000, None));
            let set = at(Some(10)).holding(11);
            assert_eq!((set.ram, set.set, set.why.as_deref()), (10, true, None));
            let none = CacheRam::at(None, (need, HostRead::Given), need, pool, (0, 0), 0)
                .expect("the budget");
            let why = none.why.clone();
            let still = none.holding(u64::MAX);
            assert_eq!((still.ram, still.why), (0, why));
        }

        /// A budget under the one session's state the load serves at is kept
        /// and says so: `short_of` at one byte over the budget gives the same
        /// budget with a `why=` naming both and the context, at the state's
        /// own bytes (and for a budget of 0, which has its own `why`) it
        /// changes nothing, and a set budget keeps its value with the `why`.
        #[test]
        fn a_budget_under_one_session_is_kept_and_named() {
            let (need, pool) = (6_000u64, 1_000u64);
            let available = need + pool + 100_000;
            let at = |set: Option<u64>| {
                CacheRam::at(set, (available, HostRead::Given), need, pool, (0, 0), 0)
                    .expect("the budget")
            };
            let short = at(None).short_of(4096, 50_001);
            assert_eq!(short.ram, 50_000, "the budget stays on");
            let why = short.why.as_deref().expect("the shortfall is named");
            assert!(
                why.contains("budget 50000 B is under one session's state of 50001 B at the 4096"),
                "{why}"
            );
            assert!(short.line().contains(" why="), "{}", short.line());
            let held = at(None).short_of(4096, 50_000);
            assert_eq!((held.ram, held.why.as_deref()), (50_000, None));
            let set = at(Some(10)).short_of(4096, 11);
            assert_eq!((set.ram, set.set), (10, true));
            assert!(set.why.is_some(), "a set budget is named too");
            let none = CacheRam::at(None, (need, HostRead::Given), need, pool, (0, 0), 0)
                .expect("the budget");
            let why = none.why.clone();
            let still = none.short_of(4096, u64::MAX);
            assert_eq!((still.ram, still.why), (0, why));
        }

        /// The default budget counts a load's checkpoint reserve once: the
        /// plan's need holds the machine's `checkpoints` row, so the room
        /// past the need is the reading less the plan's own terms less that
        /// row, the budget half of it, and `checkpoints` is the term the
        /// `cache` line prints, not a second subtraction. One example slot
        /// at a context of 16,384 positions pins five points of 148,065,344
        /// B spaced 4,096 apart (740,326,720 B) inside the need of
        /// 27,721,043,264 B: the same plan with no reserve leaves that much
        /// more room, and half of it more budget. The line's own terms
        /// (`available`, `need`, `pool`) reproduce the budget it prints.
        #[test]
        fn a_default_budget_counts_the_checkpoint_reserve_once() {
            const EXAMPLE: Price = Price {
                point_bytes: 148_065_344,
                every: 4_096,
            };
            let mut m = machine(0);
            reserve_checkpoints(&mut m, Seqs::priced(1, EXAMPLE), 16_384).expect("a reserve");
            let reserved = checkpoints_reserved(&m);
            assert_eq!(reserved, 5 * 148_065_344);
            let (terms, pool, available) = (26_980_716_544u64, 0u64, 40_000_000_000u64);
            let need = terms + reserved;
            assert_eq!(need, 27_721_043_264);
            let at = |need: u64, checkpoints: u64| {
                CacheRam::at(
                    None,
                    (available, HostRead::Given),
                    need,
                    pool,
                    (0, 0),
                    checkpoints,
                )
                .expect("the budget")
            };
            let (with, without) = (at(need, reserved), at(terms, 0));
            assert_eq!(with.ram, (available - need - pool) / 2);
            assert_eq!(without.ram, (available - terms - pool) / 2);
            assert_eq!(without.ram - with.ram, reserved / 2);
            assert_eq!(with.why, None);
            let line = with.line();
            let term = |key: &str| -> u64 {
                line.split(' ')
                    .find_map(|w| w.strip_prefix(&format!("{key}=")))
                    .unwrap_or_else(|| panic!("{key} in {line}"))
                    .parse()
                    .unwrap_or_else(|_| panic!("{key} is a number in {line}"))
            };
            assert_eq!(term("checkpoints"), reserved, "{line}");
            assert_eq!(term("need"), need, "{line}");
            assert_eq!(
                term("ram"),
                (term("available") - term("need") - term("pool")) / 2,
                "{line}"
            );
        }

        /// The checkpoint reserve is each load's declaration
        /// (`reserve_checkpoints`): V4.1's body makes no checkpoints, so its
        /// seat declares none and its machine carries no row and reserves 0;
        /// the Qwen3.8 seat's two slots, taking them, carry one row of the
        /// price's budget at the slot's context a slot; a second declaration on
        /// one machine is a panic by name.
        #[test]
        fn the_checkpoint_reserve_is_each_loads_declaration() {
            let declared = |seqs: Seqs| {
                let mut m = machine(1_000);
                reserve_checkpoints(&mut m, seqs, 4_096).expect("a reserve");
                m
            };
            let v41 = declared(Seqs::none(2));
            assert_eq!(v41.host().reserves, vec![("os".to_owned(), 1_000)]);
            assert_eq!(checkpoints_reserved(&v41), 0);
            let slot = FOUR_GIB.budget(4_096).expect("a budget");
            let q38 = declared(Seqs::priced(2, FOUR_GIB));
            assert_eq!(
                q38.host().reserves,
                vec![
                    ("os".to_owned(), 1_000),
                    (CHECKPOINTS_RESERVE.to_owned(), 2 * slot)
                ]
            );
            assert_eq!(checkpoints_reserved(&q38), 2 * slot);
            let twice = std::panic::catch_unwind(|| {
                let mut m = declared(Seqs::priced(2, FOUR_GIB));
                reserve_checkpoints(&mut m, Seqs::ONE, 4_096).expect("a reserve");
            })
            .expect_err("a second declaration panics");
            let said = twice
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| twice.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(said.contains("reserves its checkpoints already"), "{said}");
        }

        /// A qwen35moe or Qwen3.8 machine's checkpoint row at a total context
        /// `C` split across `N` slots is `N` of the family's budget at a
        /// slot's `C / N` positions: the family's price is its point and its
        /// spacing (`checkpoint_price35`, `checkpoint_price38`, pinned where
        /// they are made: `gate-gpu-lib`) and the budget one sequence's
        /// `Checkpoints` is made with is the price's at the slot's context.
        /// The example prices of 73,728,000 B and 148,065,344 B, spaced
        /// 4,096 apart, take two points in a slot
        /// of 2,048 positions and four in 10,240 (a whole call's points and
        /// the previous call's end) — not the 4 GiB of the default a slot.
        #[test]
        fn a_qwen_machine_reserves_its_familys_budget_at_each_context() {
            for point_bytes in [73_728_000u64, 148_065_344] {
                let price = Price {
                    point_bytes,
                    every: 4_096,
                };
                for (total, slots, points) in [
                    (4_096u64, 2usize, 2u64),
                    (20_480, 2, 4),
                    (10_240, 1, 4),
                    (81_920, 4, 6),
                ] {
                    let slot = total / slots as u64;
                    let mut m = machine(1_000);
                    reserve_checkpoints(&mut m, Seqs::priced(slots, price), slot)
                        .expect("a reserve");
                    let each = price.budget(slot).expect("a budget");
                    assert_eq!(each, points * point_bytes, "{total} over {slots}");
                    assert_eq!(
                        checkpoints_reserved(&m),
                        slots as u64 * each,
                        "{total} over {slots}"
                    );
                    assert_ne!(checkpoints_reserved(&m), slots as u64 * HOST_BUDGET);
                }
            }
        }

        /// A deeper probe never reserves less: the machine's checkpoint row
        /// at each context a search can probe holds at the row of every
        /// shallower one, for an example recurrent price and GLM's, so a search's probes
        /// never reserve under the load they bound.
        #[test]
        fn a_deeper_probe_never_reserves_less() {
            let recurrent = Price {
                point_bytes: 148_065_344,
                every: 4_096,
            };
            for price in [recurrent, GLM_PRICE] {
                let mut last = 0;
                for ctx in (1..=140_000u64).step_by(7) {
                    let mut m = machine(1_000);
                    reserve_checkpoints(&mut m, Seqs::priced(2, price), ctx).expect("a reserve");
                    let reserved = checkpoints_reserved(&m);
                    assert!(reserved >= last, "ctx {ctx}: {reserved} B under {last} B");
                    last = reserved;
                }
            }
        }

        /// A GLM load's machine (`glm_machine`, the one its offer, plans and
        /// open take) reserves every slot's checkpoints at the body's budget
        /// for the load's context: at 4,096 positions that is the 9 points
        /// one prompt call over it takes (the marks 512 to 3,584 and its
        /// end) and the previous call's end, not the 4 GiB of the default, one budget at one slot and
        /// three at three. At one slot the prompt cache's default budget is
        /// the one the load's single sequence left when the term sat beside
        /// the need (half of the reading past need, pool and one budget); at
        /// three the two further slots' come off it too.
        #[test]
        fn a_glm_load_reserves_every_slots_checkpoints() {
            let layers = 4;
            let (need, pool) = (6_000u64, 1_000u64);
            let available = need + pool + 4 * HOST_BUDGET + 100_000;
            for slots in [1usize, 3] {
                let slots_u64 = u64::try_from(slots).expect("a slot count fits u64");
                let m = glm_machine(Place::A, None, slots, GLM_PRICE, 4_096)
                    .expect("plan (a)'s machine")(layers);
                let reserved = checkpoints_reserved(&m);
                assert_eq!(reserved, slots_u64 * 9 * GLM_POINT, "{slots} slots");
                assert_ne!(reserved, slots_u64 * HOST_BUDGET, "{slots} slots");
                let c = CacheRam::at(
                    None,
                    (available, HostRead::Given),
                    need + reserved,
                    pool,
                    (0, 0),
                    reserved,
                )
                .expect("the budget");
                let beside_one = (available - need - pool - 9 * GLM_POINT) / 2;
                assert_eq!(
                    c.ram,
                    beside_one - (slots_u64 - 1) * 9 * GLM_POINT / 2,
                    "{slots} slots"
                );
            }
        }

        /// A GLM load's reserve follows the context it is granted: a slot
        /// holds the points one prompt call over its context takes and the
        /// previous call's end, 2 at 512 positions, 9 at 4,096, and past
        /// 10,752 positions the 23 that
        /// `HOST_BUDGET` fits — less than `HOST_BUDGET` itself, which is not a
        /// multiple of a checkpoint. A second declaration on a machine, by
        /// either owner, is a panic by name.
        #[test]
        fn a_glm_reserve_follows_the_granted_context() {
            for (ctx, points) in [(512u64, 2u64), (4_096, 9), (10_753, 23), (16_384, 23)] {
                let m =
                    glm_machine(Place::A, None, 2, GLM_PRICE, ctx).expect("plan (a)'s machine")(4);
                assert_eq!(
                    checkpoints_reserved(&m),
                    2 * points * GLM_POINT,
                    "ctx {ctx}"
                );
            }
            assert_eq!(23 * GLM_POINT, 4_125_556_736);
            const { assert!(23 * GLM_POINT < HOST_BUDGET) };
            let twice = std::panic::catch_unwind(|| {
                let mut m = machine(1_000);
                reserve_checkpoints(&mut m, Seqs::priced(1, GLM_PRICE), 4_096).expect("a reserve");
                reserve_checkpoints(&mut m, Seqs::ONE, 4_096).expect("a reserve");
            })
            .expect_err("a second declaration panics");
            let said = twice
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| twice.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(said.contains("reserves its checkpoints already"), "{said}");
        }

        /// The plan's reserve must cover what the load's sequences pin: a
        /// machine reserved for a context of 512 positions does not cover a
        /// load of 16,384, refused by name with both figures; the machine
        /// reserved for the load's own context covers it, and a deeper one
        /// does too.
        #[test]
        fn a_glm_reserve_short_of_the_load_is_refused_by_name() {
            let at = |ctx: u64| GLM_PRICE.budget(ctx).expect("a budget");
            let load = at(16_384);
            let reserved = |ctx: u64| {
                glm_machine(Place::A, None, 2, GLM_PRICE, ctx).expect("plan (a)'s machine")(4)
            };
            let Err(e) = check_reserve(&reserved(512), 2, load) else {
                panic!("a reserve of 512 positions covers a load of 16,384");
            };
            let e = e.to_string();
            assert!(
                e.contains(&format!("reserves {} B of checkpoints", 2 * 2 * GLM_POINT))
                    && e.contains(&format!("pin up to {} B", 2 * 23 * GLM_POINT)),
                "{e}"
            );
            assert!(check_reserve(&reserved(16_384), 2, load).is_ok());
            assert!(check_reserve(&reserved(16_384), 2, at(4_096)).is_ok());
        }

        /// The default budget reads the checkpoints once, inside the need:
        /// a machine that reserves two slots' has them in the plan's need,
        /// so the budget is half of what the reading leaves past that need
        /// and the pool alone, the line printing the reserve as
        /// `checkpoints`; a need under the checkpoints it says it holds (a
        /// need of a machine with no reserve) is refused by name.
        #[test]
        fn a_default_budget_takes_the_reserved_checkpoints_once() {
            let mut m = machine(1_000);
            reserve_checkpoints(&mut m, Seqs::priced(2, FOUR_GIB), 4_096).expect("a reserve");
            let checkpoints = checkpoints_reserved(&m);
            let (need, pool) = (6_000 + checkpoints, 1_000u64);
            let available = need + pool + 100_000;
            let c = CacheRam::at(
                None,
                (available, HostRead::Given),
                need,
                pool,
                (0, 0),
                checkpoints,
            )
            .expect("the budget");
            assert_eq!((c.ram, c.why.as_deref()), (50_000, None));
            assert!(
                c.line().ends_with(&format!(" checkpoints={checkpoints}")),
                "{}",
                c.line()
            );
            let Err(e) = CacheRam::at(
                None,
                (available, HostRead::Given),
                6_000,
                pool,
                (0, 0),
                checkpoints,
            ) else {
                panic!("a need without its machine's checkpoints is refused");
            };
            let e = e.to_string();
            assert!(
                e.contains(&format!("and the checkpoints {checkpoints} B it holds")),
                "{e}"
            );
        }
    }
}
