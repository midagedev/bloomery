//! Routes and JSON shapes. The field names, defaults and stream framing follow
//! llama-server (ik_llama.cpp `examples/server`) so its clients work unchanged.
//!
//! N slots (`--parallel N`, [`SlotConfig`]): the engine runs on an engine
//! thread of its own ([`crate::worker`]), and an HTTP thread hands it a
//! request through the board ([`crate::sched`]), which gives the requests
//! slots in arrival order, then waits for the request's events on a channel.
//! A request that would wait past the queue's depth is a 503 with
//! `Retry-After` at once. `/health`, `/props`, `/slots`, `/metrics`,
//! `/v1/models` and the tokenizer endpoints never wait for the engine.
//!
//! No request takes the engine past [`Engine::ctx_max`], as llama-server's
//! slots do not pass `n_ctx`: a prompt of `ctx_max` tokens or more is a 400
//! before it reaches the engine, naming the one `--ctx-size` that would hold
//! it ([`ctx_hint`]), and generation stops at `ctx_max` with `truncated`,
//! whatever `max_tokens` asked. Every slot has the whole `ctx_max`; it is not
//! split among them.
//!
//! At most [`MAX_CONNECTIONS`] connections are served at once, one thread each;
//! one connection past them gets a 503 with `Retry-After` on a separate thread;
//! further arrivals close at once while that refusal is being written. A
//! connection that sends nothing of a next request for [`KEEP_ALIVE_IDLE`] is
//! closed, and one whose request's head is not whole [`REQUEST_HEAD`] after its
//! first byte is answered a 408 and closed, so neither an idle client nor one
//! that never finishes a request keeps its place. An `accept` that fails
//! while the listener still stands is a named line on stderr and the loop goes
//! on; a listener that no longer stands ends [`Server::run`].
//!
//! An engine error is fatal: the requests that met it get a 500 carrying the
//! engine's message, every later generation and `/health` a 503 with the reason,
//! and after [`ServerConfig::fatal_linger`] [`Server::run`] returns
//! [`ServeError::Engine`] so the process exits instead of holding the port with a
//! dead engine behind it.
//!
//! `POST /slots/{id}?action=save|restore|erase` answers as llama-server's
//! handlers do, with one difference: an action on a slot that is running a
//! request, or while a request waits for a slot, is a 503 at once where
//! llama-server defers it until the slot is free. Save and restore take
//! `{"filename": "<base name>"}` under [`ServerConfig::slot_save_path`]; the
//! file is [`crate::slotfile`]'s.
//!
//! A field sent with a type it does not take is a 400 naming the field and the
//! type it takes, never read as unset (`null` is the one unset spelling beside
//! absence; the typed getters `get_i`, `get_f32`, `get_b` and `stop_list` own
//! the reads): llama-server falls back to the field's default on a wrong type
//! in its OpenAI pre-parse and ignores a `stop` that is neither a string nor
//! an array, and this server does neither.
//!
//! `POST /residency/reset` is bloomery's own: the engine's adaptive expert
//! residency back to its load's placement ([`Engine::residency_reset`]), the
//! one call that does it — a request never resets it. It runs once every slot
//! is free, which it waits for ([`RESERVE_WAIT`]) with no request admitted
//! meanwhile.
//!
//! The server stops the orderly way llama-server does: the first `SIGINT` or
//! `SIGTERM`, or a loopback `POST /shutdown` (bloomery's own), stops admitting
//! work, ends the engine thread between its engine calls, and exits 0 after
//! one stderr line naming the cause; a second signal terminates at once. The
//! stop's one owner is [`End::Shutdown`]'s path through [`wait_end`]. With a cache folder
//! (`--slot-save-path`) the engine thread first writes the slots' states and the named caches to the one file the
//! next start reads back before `ready` ([`restartcache`]).

use std::borrow::Cow;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use jinja::{ChatTemplate, TemplateError};
use serde::de::{Deserialize, Deserializer, Error, IgnoredAny, MapAccess, Visitor};
use serde_json::{Map, Value, json};

use crate::admit;
use crate::cachefile;
use crate::callstream::CallPiece;
use crate::caps::TemplateCaps;
use crate::constrain;
use crate::dsml::{ChatParser, MarkupError, Message, ToolCall, ToolFormat, Tools, parses_tools};
use crate::embed::Embed;
use crate::engine::{
    AutotuneProps, DraftProps, Engine, EngineError, EngineProps, ModelProps, PlacementProps,
    SamplerFactory, SamplingParams, StateError, Tokenizer,
};
use crate::event;
use crate::exit::Code;
use crate::flag::{self, ApiKeys, Denied};
use crate::genloop::forkjob::CacheAsk;
use crate::genloop::{self, Depth, Event, GenError, GenParams, Outcome, Slot, Timings, ms_since};
use crate::glmxml::ArgTypes;
use crate::guard::{Guard, GuardError, Guarded};
use crate::http::{self, EventStream, Request};
use crate::inkling;
use crate::media::{self, ExpandError, MediaError, Medium, Prompt, SharedMediaModel, VideoCtx};
use crate::models::Listed;
use crate::qwenxml::{ParamKinds, ParamUnread};
use crate::reasoning::{ReasoningFormat, ThinkEntry, ThinkTags};
use crate::sampling;
use crate::sched::{
    Board, RESERVE_WAIT, Refusal, Reserve, Reserved, SlotConfig, Use, default_depth,
};
use crate::script;
use crate::slotfile;
use crate::swap::Park;
use crate::video::{self, VideoSupport};
use crate::worker::{self, Acted, Action, Events, Msg, ReqName, Round, Shared, Stats, Submit};

use self::listener::{Accepted, Listener};

/// Anthropic's Messages API, a child of this module so it runs the chat path's
/// own steps.
#[path = "anthropic.rs"]
mod anthropic;
/// `GET /cache` and `POST /cache/clear`, a child of this module so they run
/// the slot actions' own steps.
#[path = "cacheapi.rs"]
mod cacheapi;
/// `POST /cache/save`, `POST /cache/load`, `GET /cache/files` and `POST /cache/files/delete`, a child of
/// this module so they run the cache routes' own steps.
#[path = "cachestore.rs"]
mod cachestore;
/// The embeddings endpoints over the side model, a child of this module so
/// they read a prompt as the completion path does.
#[path = "embeddings.rs"]
pub mod embeddings;
/// `POST /cache/fork` and the chat routes' `cache` field: named caches made
/// from a prompt and requests that start from them by name; a child of this
/// module so it runs the chat path's own steps.
#[path = "fork.rs"]
mod fork;
#[cfg(test)]
#[path = "fork_tests.rs"]
mod fork_tests;
/// The listening socket bound before the model loads, which answers `loading`
/// until a server takes it over; a child of this module so it serves through
/// the accept loop and the refusal written here.
#[path = "listener.rs"]
pub mod listener;
/// Per-token log-probabilities, which the generation loop collects and the
/// completion and chat answers render.
#[path = "logprobs.rs"]
pub(crate) mod logprobs;
/// OpenAI's text completion API and the chat token counts, a child of this
/// module so they run the completion and chat paths' own steps.
#[path = "oaicompl.rs"]
mod oaicompl;
/// The responses the Responses API keeps, a child of this module so it holds
/// a background response's client.
#[path = "response_store.rs"]
mod response_store;
/// OpenAI's Responses API, a child of this module so it runs the chat path's
/// own steps.
#[path = "responses.rs"]
mod responses;
/// The cache kept across a restart: written at the orderly stop and read before `ready`, a child of this module
/// so it runs the cache routes' own steps ([`cachestore`]).
#[path = "restartcache.rs"]
pub(crate) mod restartcache;
/// `"scores": true` on the chat routes: the probability of each option at an enum decision, and
/// `/v1/systemone`'s shared owner of them.
#[path = "scores.rs"]
mod scores;
/// The decision models' `POST /v1/systemone`, answered by the generative model
/// through the chat path's structured output, a child of this module so it runs
/// the chat path's own steps.
#[path = "systemone.rs"]
mod systemone;
#[cfg(test)]
#[path = "testserve.rs"]
mod testserve;

/// What the server says about itself and how it samples.
pub struct ServerConfig {
    /// `model` in responses and the `/v1/models` id.
    pub model_alias: String,
    /// `model_path` in `/props`.
    pub model_path: String,
    /// Jinja chat template source (GGUF `tokenizer.chat_template`).
    pub chat_template: String,
    /// The family's request preparation, which shapes a request before the
    /// template renders it; `None` renders the request as the template reads
    /// it.
    pub chat_preparation: Option<ChatPreparation>,
    /// Per-request sampler builder; `None` uses [`sampling::reference_factory`].
    pub sampler: Option<SamplerFactory>,
    /// How long `/health` keeps answering 503 after an engine error before
    /// [`Server::run`] returns.
    pub fatal_linger: Duration,
    /// The directory slot saves go to and restores read from
    /// (`--slot-save-path`); it must exist. `None` answers every slot action
    /// with 501.
    pub slot_save_path: Option<PathBuf>,
    /// The API keys the request check asks for (`--api-key`,
    /// `--api-key-file`); an empty set checks nothing.
    pub api_keys: ApiKeys,
}

/// A family's request preparation: it shapes a request before the template
/// renders it, and refuses it by name when it cannot, a 400 about the
/// request's `messages`.
///
/// The family supplies one with its chat template; `None` renders the request
/// as the template reads it.
pub type ChatPreparation = fn(&mut ChatRequest<'_>) -> Result<(), String>;

/// The caller's check of a prompt's ids, `Err` with why it takes none of it: the ids a model's
/// vocabulary holds and its program does not read as text ([`Server::with_prompt_rule`]).
pub type PromptRule = Box<dyn Fn(&[u32]) -> Result<(), String> + Send + Sync>;

/// What a request preparation reads and writes: the messages as the template
/// will see them, the request body, the template's variables, and the guard
/// that marks client text.
pub struct ChatRequest<'a> {
    /// The messages, flattened, as the template will see them.
    pub messages: &'a mut Vec<Value>,
    /// The request body.
    pub body: &'a Map<String, Value>,
    /// The template's variables; the preparation adds the ones the template
    /// reads and the request body holds.
    pub vars: &'a mut Map<String, Value>,
    /// Marks a client text the way the request's other texts are marked.
    marker: &'a dyn Fn(&mut Value),
}

impl ChatRequest<'_> {
    /// Mark a client text: a special token's spelling in it stays text in the
    /// prompt, as in every other text the client sends.
    pub fn mark(&self, value: &mut Value) {
        (self.marker)(value);
    }
}

/// Connections served at once, each on a thread of its own. Past the requests
/// generating, these hold requests waiting for a slot, streams, keep-alive
/// clients and the cheap endpoints' pollers; a connection past them is
/// refused, never queued. An idle connection keeps its place for
/// [`KEEP_ALIVE_IDLE`] at most.
pub const MAX_CONNECTIONS: usize = 64;

/// What a refused connection's or request's 503 tells the client to wait, in
/// seconds: a place frees when any request ends.
const RETRY_AFTER_SECS: &str = "1";

/// How long a connection may send nothing of its next request (its first one
/// too) before it is closed: cpp-httplib's keep-alive timeout, which
/// llama-server keeps.
pub const KEEP_ALIVE_IDLE: Duration = Duration::from_secs(5);

/// How long a request's head (the blank lines before it, its request line and
/// its headers) may take from its first byte, however the bytes are spaced, and
/// a chunked body's trailers from the last chunk. The head comes before the key
/// check, so this is how long a peer with no key can hold a place.
const REQUEST_HEAD: Duration = Duration::from_secs(30);

/// How long one read inside a request's body may wait (llama-server's
/// `--timeout`); the body is read once the request's key has passed.
const REQUEST_READ: Duration = Duration::from_secs(600);

/// What a connection's reads wait for ([`keep_alive_within`]).
#[derive(Clone, Copy)]
struct Waits {
    /// The first byte of the next request.
    idle: Duration,
    /// The whole head, and a chunked body's trailers.
    head: Duration,
    /// One read inside a body.
    body: Duration,
}

/// Every server's waits.
const WAITS: Waits = Waits {
    idle: KEEP_ALIVE_IDLE,
    head: REQUEST_HEAD,
    body: REQUEST_READ,
};

/// The longest a response write may make no progress.
const RESPONSE_WRITE: Duration = Duration::from_secs(10);

/// How long the accept loop waits after a failed `accept` that will fail again
/// at once: out of descriptors or memory, or the same failure twice in a row.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(100);

/// `EMFILE` and `ENFILE`, the same numbers on Linux and the BSDs; std gives
/// them no `ErrorKind` of their own.
const EMFILE: i32 = 24;
const ENFILE: i32 = 23;
/// `EBADF`, `EFAULT` and `EINVAL` (also the same numbers): the listening socket
/// itself is wrong, so the next `accept` fails the same way.
const EBADF: i32 = 9;
const EFAULT: i32 = 14;
const EINVAL: i32 = 22;

/// How long a refused connection is written to, and how long a connection closed
/// after its answer is read from ([`linger_close`]).
const REFUSE_DRAIN: Duration = Duration::from_millis(200);

/// The default [`ServerConfig::fatal_linger`]: long enough for a client or a
/// supervisor to read the 503, short enough that the port frees promptly.
pub const FATAL_LINGER: Duration = Duration::from_secs(2);

/// An engine error that ended the server: the error and what the engine said
/// about itself when it happened. Its `Display` is the crash block.
#[derive(Debug, Clone)]
pub struct EngineFailure {
    /// [`Engine::describe`] at the failure.
    pub engine: String,
    /// The engine's message.
    pub error: String,
}

impl fmt::Display for EngineFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the engine failed; the server stops instead of serving it\n  engine: {}\n  error: {}",
            self.engine, self.error
        )
    }
}

/// Why the server could not start.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("listener: {0}")]
    Io(#[from] io::Error),
    #[error(transparent)]
    Template(#[from] TemplateError),
    #[error("{0}")]
    Engine(EngineFailure),
    #[error("--slot-save-path {}: not a directory", .0.display())]
    SlotSavePath(PathBuf),
    /// The engine's vocabulary names no id that ends a generation.
    #[error("the engine's vocabulary names no stop id")]
    NoStops,
    /// A slot count or queue depth the server or the engine cannot serve.
    #[error("{0}")]
    Slots(String),
}

/// Why the accept loop ended.
pub(crate) enum End {
    Io(io::Error),
    Engine(EngineFailure),
    /// An orderly stop was asked of the server ([`Stop`]): [`wait_end`]
    /// performs it, the one owner of the stop.
    Shutdown(Stop),
}

/// What asked for the server's orderly stop: the one name its stderr line and
/// every refusal it causes carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Stop {
    /// The first `SIGINT`.
    Sigint,
    /// The first `SIGTERM`.
    Sigterm,
    /// A `POST /shutdown`, from this peer.
    Posted(SocketAddr),
}

impl Stop {
    /// The cause the `stopped` event names.
    fn cause(&self) -> event::Cause {
        match self {
            Stop::Sigint | Stop::Sigterm => event::Cause::Signal,
            Stop::Posted(_) => event::Cause::Shutdown,
        }
    }
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stop::Sigint => write!(f, "SIGINT"),
            Stop::Sigterm => write!(f, "SIGTERM"),
            Stop::Posted(peer) => write!(f, "POST /shutdown from {peer}"),
        }
    }
}

/// A bound, not yet running server.
pub struct Server {
    listener: Listener,
    state: Arc<State>,
    /// The engine and its slots, until [`Server::run`] starts their thread.
    slot: Slot,
    /// The placement's word the `ready` event names, when a seat says one
    /// ([`Server::with_place`]).
    place: Option<String>,
    /// The share of the host set the page cache holds, in whole percent, which the `ready` event names
    /// ([`Server::with_host_resident`]).
    host_resident_pct: Option<u64>,
    /// Whether a server with a cache folder keeps its cache across a restart ([`restartcache`]); on unless
    /// [`Server::with_cache_keep`] turns it off.
    keep: bool,
}

/// The slot count `slots` asks of `engine`, or why it cannot be served.
fn check_slots(engine: &dyn Engine, slots: &SlotConfig) -> Result<usize, ServeError> {
    let n = slots.parallel;
    let refuse = |why: String| Err(ServeError::Slots(why));
    if n == 0 {
        return refuse("--parallel 0: the server needs one slot".to_owned());
    }
    if n > MAX_CONNECTIONS {
        return refuse(format!(
            "--parallel {n}: past the {MAX_CONNECTIONS} connections the server serves at once, \
             each running request holds one"
        ));
    }
    let declared = engine.slots();
    if n > declared {
        return refuse(format!(
            "--parallel {n}: this engine serves {declared} slot(s) at once"
        ));
    }
    if n > 1 && engine.turns() == Some(Park::Ids) && engine.media_model().is_some() {
        return refuse(format!(
            "--parallel {n}: this engine takes images and its slots take it in turns parked as \
             their ids, which carry no image to feed again"
        ));
    }
    let rows = engine.advance_rows();
    if n > 1 && rows > 1 && engine.turns().is_none() && !engine.slot_drafts() {
        return refuse(format!(
            "--parallel {n}: this engine drafts ({rows} rows a pass) and keeps no draft state \
             per slot (slot_drafts), so one slot's pass is not its own"
        ));
    }
    let most = default_depth(MAX_CONNECTIONS, n);
    let depth = slots.queue_depth.unwrap_or(most);
    if depth > most {
        return refuse(format!(
            "--queue-depth {depth}: past the {most} requests that can wait at once beside {n} \
             running under the {MAX_CONNECTIONS}-connection limit"
        ));
    }
    Ok(depth)
}

impl Server {
    /// Binds `addr` and takes ownership of the engine: one slot, the queue at
    /// its default depth.
    pub fn bind(
        addr: impl ToSocketAddrs,
        engine: Box<dyn Engine>,
        config: ServerConfig,
    ) -> Result<Self, ServeError> {
        Server::bind_with(addr, engine, config, SlotConfig::default())
    }

    /// Binds `addr` and takes ownership of the engine, serving the slots
    /// `slots` asks for. A slot count the engine does not declare
    /// ([`Engine::slots`]), several slots on an engine that drafts unless they
    /// take it in turns ([`Engine::turns`]) or it keeps its draft per slot
    /// ([`Engine::slot_drafts`]), several slots that take an engine of images
    /// ([`Engine::media_model`]) in turns parked as ids, and a depth no queue
    /// can reach are refused by name ([`ServeError::Slots`]), as is a chat
    /// template that does not parse or whose thinking probe does not render
    /// ([`ServeError::Template`]). The socket is bound after those checks and
    /// accepts nothing until the server runs.
    pub fn bind_with(
        addr: impl ToSocketAddrs,
        engine: Box<dyn Engine>,
        config: ServerConfig,
        slots: SlotConfig,
    ) -> Result<Self, ServeError> {
        Server::assemble(|| Listener::bind(addr), engine, config, slots)
    }

    /// [`bind_with`](Server::bind_with) on a listener bound earlier
    /// ([`Listener::early`]): it keeps answering `loading` until the server
    /// runs, then serves from the same socket. The refusals are
    /// `bind_with`'s, made before the listener is handed over.
    pub fn bind_listener(
        listener: Listener,
        engine: Box<dyn Engine>,
        config: ServerConfig,
        slots: SlotConfig,
    ) -> Result<Self, ServeError> {
        Server::assemble(|| Ok(listener), engine, config, slots)
    }

    /// The checks both binds make, then the server over the listener `open`
    /// yields at the point the socket used to be bound.
    fn assemble(
        open: impl FnOnce() -> io::Result<Listener>,
        engine: Box<dyn Engine>,
        config: ServerConfig,
        slots: SlotConfig,
    ) -> Result<Self, ServeError> {
        let template = ChatTemplate::parse(&config.chat_template)?;
        let thinking_off = probe_thinking_off(&template)?;
        let effort_aliases = probe_effort_aliases(&template);
        let tool_format = ToolFormat::of_chat_template(&template);
        let answer_open = probe_answer_open(&template, tool_format);
        let object_arguments = needs_object_arguments(&template);
        let caps = TemplateCaps::probe(&template, tool_format, object_arguments);
        if let Some(dir) = config.slot_save_path.as_ref().filter(|d| !d.is_dir()) {
            return Err(ServeError::SlotSavePath(dir.clone()));
        }
        let depth = check_slots(&*engine, &slots)?;
        let listener = open()?;
        let tok = engine.tokenizer();
        if tok.stops().is_empty() {
            return Err(ServeError::NoStops);
        }
        // A server with no prompt cache (`--cache-ram 0`, or a seat whose default is none) keeps no
        // copy of past requests' text in the tokenizer either.
        if engine.cache_ram() == 0 {
            tok.memo_limit(0);
        }
        let props = engine.props_engine();
        let cache_identity = props.cache_identity.clone();
        let engine_props = engine_object(&props);
        let media = engine.media_model();
        let no_media_prompt = media.as_ref().and_then(|_| engine.media_refusal());
        let (video, video_line) = VideoSupport::detect();
        if media.as_ref().is_some_and(|m| m.video_rule().is_some()) {
            eprintln!("bloomery-serve: {video_line}");
        }
        let info = ModelInfo {
            n_vocab: tok.n_vocab(),
            ctx_max: engine.ctx_max(),
            // A vocabulary with no BOS renders `bos_token` as empty text.
            bos_text: tok.bos().map(|id| tok.decode(&[id])).unwrap_or_default(),
            eos_text: tok.decode(&[tok.eos()]),
        };
        let parallel = slots.parallel;
        let shared = Shared::new(
            Board::new(parallel, depth, slots.picker),
            listener.end(),
            config.sampler.unwrap_or_else(sampling::reference_factory),
        );
        if let Some(note) = thinking_off.note() {
            eprintln!("bloomery-serve: {note}");
        }
        if let Some(note) = effort_aliases.note() {
            eprintln!("bloomery-serve: {note}");
        }
        if let Some(open) = answer_open {
            eprintln!(
                "bloomery-serve: chat template: no generation prompt; reasoning_effort \"none\", \
                 enable_thinking false and reasoning_budget 0 end the prompt with {open}, the \
                 answer block, and so does a JSON response_format whatever the thinking choice \
                 and the tools beside it (the document is the whole reply), except on a request \
                 whose output is scanned for tool calls and whose reply is free text: the answer \
                 block takes the slot where the model opens a call, so that prompt is the \
                 template's own effort-0 render, the model may think before it calls and its \
                 thinking comes back as reasoning_content (/props thinking_off_with_tools: \
                 may_think)"
            );
        } else if tool_format == ToolFormat::Inkling {
            eprintln!(
                "bloomery-serve: chat template: no generation prompt and an assistant turn that is \
                 not an answer block; reasoning_effort \"none\", enable_thinking false, \
                 reasoning_budget 0 and a JSON response_format are refused, except on a request \
                 whose output is scanned for tool calls and whose reply is free text: that \
                 prompt is the template's own effort-0 render, the model may think before it \
                 calls and its thinking comes back as reasoning_content (/props \
                 thinking_off_with_tools: may_think)"
            );
        }
        let vocab = Arc::new(constrain::Vocab::read(&*tok));
        constrain::Vocab::read_for(&constrain::Ask {
            tok: &*tok,
            vocab: &vocab,
            format: tool_format,
            think: ThinkTags::THINK,
        });
        let state = State {
            shared: Arc::new(shared),
            parallel,
            depth,
            tok,
            vocab,
            programs: constrain::Kept::new(constrain::KEPT_BYTES),
            script_filter: None,
            sampling: crate::defaults::SamplingDefaults::built_in(),
            script_cache: script::FilterCache::default(),
            breakers: sampling::BreakerCache::default(),
            unknown: crate::fields::Unknown::default(),
            fatal_linger: config.fatal_linger,
            tool_format,
            caps,
            object_arguments,
            typed_content: keeps_typed_content(template.source()),
            thinking_off,
            effort_aliases,
            answer_open,
            preparation: config
                .chat_preparation
                .or_else(|| crate::mistral5::default_preparation(template.source())),
            think: ThinkTags::THINK,
            template,
            alias: config.model_alias,
            model_path: config.model_path,
            engine_props,
            cache_identity,
            media,
            no_media_prompt,
            images: media::PreparedImages::new(media::PREPARED_IMAGE_BYTES),
            video,
            slot_save_path: config.slot_save_path,
            side: None,
            starts: flag::Starts::default(),
            no_slot_files: None,
            prompt_rule: None,
            api_keys: config.api_keys,
            info,
            start_unix: unix_now(),
            responses: response_store::Store::default(),
        };
        Ok(Server {
            listener,
            state: Arc::new(state),
            slot: Slot::with_slots(engine, parallel)
                .schema_jump(slots.schema_jump)
                .prompt_yield(slots.prompt_yield)
                .with_cache_ttl(slots.cache_ttl),
            place: None,
            host_resident_pct: None,
            keep: true,
        })
    }

    /// The bound address (the real port when bound to port 0).
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        Ok(self.listener.local_addr())
    }

    /// The server with `place` as the placement word its `ready` event names
    /// (`a`, `bp`, …), which only the seat that planned the placement knows.
    #[must_use]
    pub fn with_place(mut self, place: impl Into<String>) -> Server {
        self.place = Some(place.into());
        self
    }

    /// The server with `pct` as the share of its host set the page cache holds, which its `ready` event
    /// names; `None` where the load has no host set, or cannot say.
    #[must_use]
    pub fn with_host_resident(mut self, pct: Option<u64>) -> Server {
        self.host_resident_pct = pct;
        self
    }

    /// The server with the keep of its cache across a restart on (`true`, what a server with a cache folder
    /// does unless told otherwise) or off: on, the orderly stop writes every slot's state and every named cache
    /// to the model's restart file in the cache folder, and the start reads it back before `ready`
    /// ([`restartcache`]); off, neither happens and one line says so. A server with no cache folder keeps
    /// nothing either way.
    #[must_use]
    pub fn with_cache_keep(mut self, on: bool) -> Server {
        self.keep = on;
        self
    }

    /// The server with `embed` beside its engine: the embeddings routes'
    /// model ([`crate::embed`]), listed second in `/v1/models`. Its facts are
    /// read here, once.
    #[must_use]
    pub fn with_side(mut self, embed: Box<dyn Embed>) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .side = Some(embeddings::Side::new(embed));
        self
    }

    /// The server with `starts` as the flags its 501 answers name for a part it does not hold (the
    /// embeddings routes and the slot actions): the caller's own, since a flag its command line
    /// refuses is no way to start the part. Unset, the answers name none.
    #[must_use]
    pub fn with_starts(mut self, starts: flag::Starts) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .starts = starts;
        self
    }

    /// The server with `why` as the reason its slot and cache file routes answer 501 when it has
    /// no slot save directory: a caller whose engine keeps no saved state to put in a file says so
    /// (`This server does not support <route>: <why>`) instead of naming a flag that start refuses
    /// ([`Server::with_starts`]'s `slot_save`). Unset, the answer names the flag the caller's
    /// [`flag::Starts`] gives, or that the server has no slot save directory.
    #[must_use]
    pub fn with_no_slot_files(mut self, why: &'static str) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .no_slot_files = Some(why);
        self
    }

    /// The server with `video` as what decodes a clip, in place of the ffmpeg
    /// and ffprobe it found on `PATH` when it bound: a seat names the threads
    /// its engine's pool leaves ([`VideoSupport::threads`]), a test a decoder
    /// that makes frames from their indices.
    #[must_use]
    pub fn with_video(mut self, video: VideoSupport) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .video = video;
        self
    }

    /// The server with `think` as the tags of the model's think span, in place
    /// of `<think>` and `</think>`: a seat gives the pair its model's
    /// description names (`models::ReasoningFormat::ThinkSpan`). The reasoning
    /// split, the budget's start state and forced close, and the close a
    /// structured-output request writes first read them.
    #[must_use]
    pub fn with_think_tags(mut self, think: ThinkTags) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .think = think;
        self
    }

    /// The server with `rule` over the ids of every raw prompt (`/completion`, `/v1/completions`, the
    /// `prompt` a cache fork appends) and, on an engine that takes no image, of every chat: a prompt it
    /// refuses is a 400 with its words. A chat's strings carry none of the ids the vocabulary names unread
    /// ([`crate::guard`]), so what the rule refuses there is a spelling the template joined from pieces.
    #[must_use]
    pub fn with_prompt_rule(mut self, rule: PromptRule) -> Server {
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .prompt_rule = Some(rule);
        self
    }

    /// The server with `defaults` as what a request that sets no sampling field is sampled with
    /// ([`SamplingDefaults::of_model_file`] reads them from the model file), stated once on stderr
    /// with where each came from. A request field still wins.
    #[must_use]
    pub fn with_sampling_defaults(mut self, defaults: crate::defaults::SamplingDefaults) -> Server {
        eprintln!("bloomery-serve: {}", defaults.line());
        Arc::get_mut(&mut self.state)
            .expect("the state is shared only once the server starts")
            .sampling = defaults;
        self
    }

    /// The server with `filter` as its default output-language script filter
    /// (`--output-lang`), inherited by requests that do not override it. The
    /// vocabulary classification is compiled once here so requests pay no
    /// load-time scan.
    #[must_use]
    pub fn with_script_filter(mut self, filter: script::ScriptFilter) -> Server {
        {
            let s = Arc::get_mut(&mut self.state)
                .expect("the state is shared only once the server starts");
            let _ = s.script_cache.get(&*s.tok, filter.scripts);
            s.script_filter = Some(filter);
        }
        self
    }

    /// Starts the engine thread and the accept loop, which serves connections,
    /// one thread each and at most [`MAX_CONNECTIONS`] at once, until the
    /// listener fails; returns the server's state and what ends it. The
    /// engine thread owns the engine from here and runs detached (its handle
    /// dropped): an orderly stop waits for the loop it leaves and then for
    /// every answer a connection is writing ([`Shared::wait_stop`]), never
    /// for the thread's end.
    fn start(self) -> io::Result<(Arc<State>, mpsc::Receiver<End>)> {
        let Server {
            listener,
            state,
            slot,
            place: _,
            host_resident_pct: _,
            keep,
        } = self;
        let shared = Arc::clone(&state.shared);
        // Stated before the thread runs: a read the moment the server is
        // spawned (`/metrics`' `cache_ttl_seconds`, `GET /cache`) finds the
        // policy, not the zero the counters start at.
        worker::announce(&slot, &shared);
        // Set before the engine thread runs: the stop's keep reads it there.
        if let Some(plan) = restartcache::Plan::of(&state, keep) {
            let _ = shared.keep.set(plan);
        }
        thread::Builder::new()
            .name("serve-engine".to_owned())
            .spawn(move || worker::serve(slot, shared))
            .map_err(|e| {
                io::Error::new(e.kind(), format!("cannot start the engine thread: {e}"))
            })?;
        // The cache the last stop kept is put back before the listener serves a request, so `ready`
        // (printed after) means the restart's state is in. A refusal is a line and an empty cache.
        if let Some(plan) = state.shared.keep.get() {
            restartcache::restore(&state, plan);
        }
        let conn_state = Arc::clone(&state);
        #[cfg(test)]
        testserve::end_with_thread(listener.stopper());
        let ended = listener.serve(move |stream| {
            keep_alive(
                stream,
                &conn_state.shared.answers,
                &conn_state.api_keys,
                |req, w| route(&conn_state, req, w),
            );
        });
        Ok((state, ended))
    }

    /// Serves until the listener fails, the engine does, or the server is
    /// asked to stop, and returns why. An orderly stop never returns: it ends
    /// the process inside [`exit_shutdown`], so every seat's
    /// `Ok(server.run())` is the error paths' alone. Once the listener
    /// serves, the `ready` event is printed ([`crate::event`]), the start
    /// screen is drawn when a seat armed it ([`crate::screen`]), and the live
    /// view takes its keys where it can ([`crate::live`]); the `stopped` event
    /// is printed before `run` returns or the process exits.
    pub fn run(mut self) -> ServeError {
        // The stop requests are this server's before the listener serves:
        // from the first answer on, Ctrl+C or a kill stops the server the
        // orderly way.
        install_signals({
            let shared = Arc::clone(&self.state.shared);
            move |stop| {
                if shared.begin_stop(&stop) {
                    let _ = shared.end.send(End::Shutdown(stop));
                }
            }
        });
        let addr = self.local_addr();
        let url = event::url(self.listener.local_addr());
        let place = self.place.take();
        let host_resident_pct = self.host_resident_pct;
        let (state, ended) = match self.start() {
            Ok(s) => s,
            Err(e) => return ServeError::Io(e),
        };
        // A stop request that came while the start ran (the signals are this server's from before it) has begun
        // the orderly stop already, and the engine thread is leaving: a server that is ending says no `ready`.
        if relock(&state.shared.stopping).is_none() {
            event::emit(&event::Event::Ready {
                url: &url,
                model: &state.alias,
                ctx: state.info.ctx_max as u64,
                slots: state.parallel as u64,
                place: place.as_deref(),
                host_resident_pct,
            });
            let live = match addr {
                Ok(addr) => crate::live::keys().then_some(addr),
                Err(e) => {
                    eprintln!("bloomery-serve: live view: the address: {e}");
                    None
                }
            };
            if !crate::screen::draw(live.is_some()) && live.is_some() {
                crate::screen::live_hint();
            }
            if let Some(addr) = live {
                start_live(&state, addr);
            }
        }
        // `state` holds a sender, so the channel cannot close while we wait.
        match wait_end(&ended, state.fatal_linger) {
            Ended::Error(e) => {
                crate::live::restore();
                emit_stopped(&e);
                e
            }
            Ended::Stop(cause) => {
                let keeps = state.shared.keep.get().map(|p| p.file_name());
                exit_shutdown(&cause, keeps.as_deref(), |bound| {
                    state.shared.wait_stop(bound)
                })
            }
        }
    }

    /// Serves in the background and returns the address. What ends the
    /// server is not waited for: after an engine failure it answers 503 for
    /// as long as the process lives.
    pub fn spawn(self) -> io::Result<SocketAddr> {
        let addr = self.local_addr()?;
        self.start()?;
        Ok(addr)
    }
}

/// Starts the live view of the server `state` listening on `addr`
/// ([`crate::live`]); a failure is one line on stderr and the server serves on
/// without it.
fn start_live(state: &Arc<State>, addr: SocketAddr) {
    let routes = LISTED
        .into_iter()
        .filter(|&(_, p)| p != path::EMBEDDINGS || state.side.is_some())
        .collect();
    let now = {
        let state = Arc::clone(state);
        Box::new(move || live_now(&state))
    };
    let keyed = !state.api_keys.is_empty();
    if let Err(e) = crate::live::start(addr, state.alias.clone(), routes, keyed, now) {
        eprintln!("bloomery-serve: live view: {e}; the server serves on without it");
    }
}

/// A copy of what the live view shows of `state`, each lock held only to
/// copy.
fn live_now(state: &State) -> crate::live::Now {
    use crate::live::{Phase, Slot, Status};
    let (slots, queued) = {
        let b = relock(&state.shared.board);
        let slots = b
            .slots()
            .iter()
            .map(|s| {
                let phase = match s.state {
                    Use::Free => Phase::Idle,
                    Use::Held => Phase::Held,
                    Use::Running if s.view.n_decoded == 0 => Phase::Prefill,
                    Use::Running => Phase::Decode,
                };
                Slot {
                    phase,
                    n_past: s.view.n_past,
                    task: s.view.id_task,
                    n_decoded: s.view.n_decoded,
                }
            })
            .collect();
        (slots, b.waiting())
    };
    let (prompt_rate, decode_rate, cached, evaluated) = {
        let s = relock(&state.shared.stats);
        (
            s.prompt_rate(),
            s.decode_rate(),
            s.n_prompt_cached_total,
            s.n_prompt_total,
        )
    };
    let status = if relock(&state.shared.fatal).is_some() {
        Status::Failed
    } else if relock(&state.shared.stopping).is_some() {
        Status::Stopping
    } else {
        Status::Ready
    };
    crate::live::Now {
        status,
        slots,
        rates: Vec::new(),
        queued,
        room: state.room(),
        prompt_rate,
        decode_rate,
        cached,
        evaluated,
        requests: relock(&state.shared.done).newest_first(),
    }
}

struct ModelInfo {
    n_vocab: usize,
    ctx_max: usize,
    bos_text: String,
    eos_text: String,
}

struct State {
    /// The board, the counters and the engine's failure, which the engine
    /// thread shares.
    shared: Arc<Shared>,
    /// Slots.
    parallel: usize,
    /// The requests that may wait past the free slots: with the slots, the
    /// most choices one request may ask for ([`take_choices`]).
    depth: usize,
    /// The engine's vocabulary, read without the engine.
    tok: Arc<dyn Tokenizer>,
    /// What structured output needs of the vocabulary, read once when the
    /// server binds ([`crate::constrain::Vocab`]).
    vocab: Arc<constrain::Vocab>,
    /// The programs of the tools the last requests brought ([`constrain::Kept`]).
    programs: constrain::Kept,
    /// Default output-language script filter (`--output-lang`), inherited by
    /// requests that do not override `output_lang`.
    script_filter: Option<script::ScriptFilter>,
    /// What a request that sets no sampling field is sampled with, resolved once at the bind
    /// ([`crate::defaults`]).
    sampling: crate::defaults::SamplingDefaults,
    /// Lazily compiled per-vocabulary script tables, keyed by script set.
    script_cache: script::FilterCache,
    /// DRY's sequence breakers resolved against the vocabulary, by the list a request sends.
    breakers: sampling::BreakerCache,
    /// The request fields no list names, logged once each ([`fields::Unknown`]).
    unknown: crate::fields::Unknown,
    fatal_linger: Duration,
    template: ChatTemplate,
    /// The tool-call markup the template teaches, read from its source once.
    tool_format: ToolFormat,
    /// What the template takes ([`TemplateCaps::probe`]), decided once: `/props`'
    /// `chat_template_caps` and `/api/show`'s `capabilities` both state it.
    caps: TemplateCaps,
    /// Whether the template reads a tool call's `arguments` as an object
    /// ([`needs_object_arguments`]), decided once.
    object_arguments: bool,
    /// Whether the template reads a message's content parts one by one
    /// ([`keeps_typed_content`]), decided once: its text parts reach it as the array
    /// the request sent, not joined into one text.
    typed_content: bool,
    /// How the template answers `reasoning_effort: "none"`
    /// ([`probe_thinking_off`]), decided once.
    thinking_off: ThinkingOff,
    /// OpenAI effort words rejected by this template mapped to its nearest supported word
    /// ([`probe_effort_aliases`]), e.g. `"max" -> "xhigh"` and `"minimal" -> "low"` on Glimmer,
    /// `"medium" -> "high"` on Qwen4.
    effort_aliases: EffortAliases,
    /// What a request for no thinking appends to the prompt on a template that writes no
    /// generation prompt and leaves the model to open its own block ([`probe_answer_open`]),
    /// decided once; `None` on every other template.
    answer_open: Option<&'static str>,
    /// The family's request preparation, which shapes a request before the
    /// template renders it; `None` renders the request as the template reads
    /// it.
    preparation: Option<ChatPreparation>,
    /// The tags of the model's think span, `<think>` and `</think>` until a
    /// seat names others ([`Server::with_think_tags`]).
    think: ThinkTags,
    alias: String,
    model_path: String,
    /// `/props`' `engine` object, built when the server binds.
    engine_props: Value,
    /// What this server's cache files belong to ([`crate::cachefile::Identity`]); `None` for an engine that
    /// writes no state bytes a file can hold.
    cache_identity: Option<cachefile::Identity>,
    /// The model's image input, `None` for an engine that takes none: an
    /// image part is rendered as the model's placeholder only when it exists,
    /// and refused by name otherwise. Read without the engine.
    media: Option<SharedMediaModel>,
    /// Why the load runs no prompt with media though the engine holds an image input
    /// ([`crate::Engine::media_refusal`]).
    no_media_prompt: Option<String>,
    /// The images this server has already prepared for its model
    /// ([`media::PreparedImages`]): a request's already-sent images it still
    /// holds are served without a decode or a prepare and draw on none of the
    /// decode budget.
    images: media::PreparedImages,
    /// What decodes a clip: ffmpeg found at startup, a decoder a caller set
    /// ([`Server::with_video`]), or the reason there is none. A clip is taken
    /// when this and the model's video rule are both there ([`State::takes_video`]).
    video: VideoSupport,
    /// Where slot files live; `None` refuses slot actions.
    slot_save_path: Option<PathBuf>,
    /// The embedding model beside the engine ([`Server::with_side`]); `None`
    /// answers the embeddings routes with a 501.
    side: Option<embeddings::Side>,
    /// The flags the caller starts the optional parts with, which the 501 answers name
    /// ([`Server::with_starts`]).
    starts: flag::Starts,
    /// Why the server has no slot save directory and can have none ([`Server::with_no_slot_files`]),
    /// which the 501 of a slot or cache file route says in place of a flag to start it with.
    no_slot_files: Option<&'static str>,
    /// What a prompt's ids are held to beside the vocabulary ([`Server::with_prompt_rule`],
    /// [`State::hold_to_rule`]).
    prompt_rule: Option<PromptRule>,
    /// The API keys every request is checked against before it dispatches;
    /// an empty set checks nothing.
    api_keys: ApiKeys,
    info: ModelInfo,
    start_unix: u64,
    /// The responses `/v1/responses` keeps.
    responses: response_store::Store,
}

pub(crate) fn relock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A caught panic's message, as the failure it ends the server with names it (a model run beside
/// the engine names its own the same way).
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_owned())
}

/// The arrival tickets of the board ([`crate::sched::Board`]): drawn in
/// arrival order, the turn passed on as each takes its slot.
///
/// `serving` is the oldest ticket whose turn has not come, `next` the next
/// ticket to hand out. `serving == next` is the idle state: every ticket
/// handed out has been served and nothing is queued. A poisoned lock is
/// recovered as everywhere here: a panic in one run must not wedge the queue.
#[derive(Default)]
pub(crate) struct SlotQueue {
    state: Mutex<QueueState>,
}

#[derive(Default)]
struct QueueState {
    /// The next ticket to hand out. Arrival order is the order tickets are
    /// drawn; a u64 cannot run out in a process's life.
    next: u64,
    /// The ticket whose turn it is.
    serving: u64,
}

impl SlotQueue {
    /// Draws the next ticket.
    pub(crate) fn draw(&self) -> u64 {
        let mut q = relock(&self.state);
        let ticket = q.next;
        q.next = ticket + 1;
        ticket
    }

    /// The ticket whose turn it is.
    pub(crate) fn serving(&self) -> u64 {
        relock(&self.state).serving
    }

    /// Passes the turn to the ticket after `ticket`.
    pub(crate) fn pass(&self, ticket: u64) {
        relock(&self.state).serving = ticket + 1;
    }

    /// Draws a ticket only when the queue is idle (`serving == next`: no
    /// ticket waits), so a caller that never waits cannot jump ahead of
    /// queued requests; `None` is that refusal.
    pub(crate) fn try_draw(&self) -> Option<u64> {
        let mut q = relock(&self.state);
        (q.serving == q.next).then(|| {
            let ticket = q.next;
            q.next = ticket + 1;
            ticket
        })
    }
}

impl State {
    /// Whether a prompt may carry an image: the engine holds an image input and its load runs it.
    fn takes_media(&self) -> bool {
        self.media.is_some() && self.no_media_prompt.is_none()
    }

    /// `ids` held to the caller's rule ([`Server::with_prompt_rule`]): what it refuses is the request's 400
    /// about `field`, in the rule's words.
    fn hold_to_rule(&self, ids: &[u32], field: &str) -> Result<(), ApiError> {
        match &self.prompt_rule {
            Some(rule) => rule(ids).map_err(|why| invalid(why).at(field)),
            None => Ok(()),
        }
    }

    /// The 501 text of a route that needs the slot save directory (`what`, held by `part`) the
    /// server has none of: the caller's reason it can have none ([`Server::with_no_slot_files`]),
    /// else the flag its command line starts one with, else that it has none.
    pub(crate) fn no_slot_dir(&self, what: &str, part: &str) -> String {
        match self.no_slot_files {
            Some(why) => format!("This server does not support {what}: {why}"),
            None => flag::Starts::not_served(what, part, self.starts.slot_save.as_slice()),
        }
    }

    /// The positions the slots can hold in all, every slot the whole
    /// `ctx_max`: the KV cache's room `/metrics`' usage ratio is read against.
    fn room(&self) -> usize {
        self.info.ctx_max * self.parallel
    }

    /// Whether a clip can be served: a decoder is there, and the chat model or
    /// the embedding model has a video rule ([`MediaModel::video_rule`]). The
    /// chat path also needs the model's video token, the embedding path its
    /// delimiters; a model without them refuses a clip by name.
    fn takes_video(&self) -> bool {
        let rule = |m: &SharedMediaModel| m.video_rule().is_some();
        self.video.is_ready()
            && (self.media.as_ref().is_some_and(rule)
                || self.side.as_ref().is_some_and(|s| s.takes_video()))
    }

    fn next_id(&self) -> u64 {
        self.shared.next_id()
    }

    /// A 32-hex-digit id, its 128 bits all from the operating system's random source: a stored
    /// response's id is what reads it back ([`responses`]), so it is no other request's to guess.
    ///
    /// # Panics
    ///
    /// When the random source gives nothing: an id drawn from anything else could be guessed.
    fn random_id(&self) -> String {
        let mut bytes = [0; 16];
        if let Err(e) = os::random_bytes(&mut bytes) {
            panic!("cannot draw a request's id from the system's random source: {e}");
        }
        format!("{:032x}", u128::from_be_bytes(bytes))
    }

    fn fatal(&self) -> Option<String> {
        relock(&self.shared.fatal).clone()
    }

    /// The orderly stop's cause, once it began ([`Shared::begin_stop`]).
    fn stopping(&self) -> Option<String> {
        relock(&self.shared.stopping).clone()
    }
}

/// SplitMix64's next value from the state `z`: the sampling seed of a request that sends none, which is
/// reported back to it and no secret.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------- connection

/// What the accept loop does after `accept` failed with `e` for the
/// `repeats + 1`-th time in a row: `None` ends the server (the listener no
/// longer stands, or the error is the listening socket's own), else the wait
/// before the next `accept`. A connection that failed before it was taken
/// (aborted, reset, a network error it carried) is that client's; the loop goes
/// on at once, and waits only when the failure repeats or cannot clear by
/// itself (out of descriptors or memory).
fn after_accept_error(e: &io::Error, listener_stands: bool, repeats: u32) -> Option<Duration> {
    if !listener_stands || matches!(e.raw_os_error(), Some(EBADF | EFAULT | EINVAL)) {
        return None;
    }
    let exhausted =
        matches!(e.raw_os_error(), Some(EMFILE | ENFILE)) || e.kind() == io::ErrorKind::OutOfMemory;
    Some(if exhausted || repeats > 0 {
        ACCEPT_BACKOFF
    } else {
        Duration::ZERO
    })
}

/// One live connection's place under its limit, given back when its
/// thread ends, by a return or a panic.
struct Permit(Arc<AtomicUsize>);

impl Permit {
    /// A place, or `None` when `limit` connections are live.
    fn take(live: &Arc<AtomicUsize>, limit: usize) -> Option<Permit> {
        let held = live.fetch_add(1, Ordering::SeqCst);
        let permit = Permit(Arc::clone(live));
        (held < limit).then_some(permit)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Accepts connections on `listener` on a thread of its own and serves each
/// through `serve` ([`admit`]). An `accept` that fails while the listener
/// stands is a named line on stderr and the loop goes on
/// ([`after_accept_error`]); a listener that no longer stands is sent on `end`
/// and ends the loop, and so does `stop` once it is set: the loop returns at
/// the next connection it takes, serves none after and drops the socket
/// (`crate::listener::AcceptStop`). Every server of the crate accepts here.
pub(crate) fn accept<F>(
    listener: TcpListener,
    end: mpsc::Sender<End>,
    stop: Arc<AtomicBool>,
    serve: F,
) where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    let port = listener.local_addr().map_or(0, |a| a.port());
    let live = Arc::new(AtomicUsize::new(0));
    let refusing = Arc::new(AtomicUsize::new(0));
    let serve = Arc::new(serve);
    thread::spawn(move || {
        let mut repeats = 0;
        for conn in listener.incoming() {
            if stop.load(Ordering::SeqCst) {
                return;
            }
            match conn {
                Ok(stream) => {
                    repeats = 0;
                    admit(&serve, &live, &refusing, port, stream);
                }
                Err(e) => {
                    let stands = listener.local_addr().is_ok();
                    let Some(wait) = after_accept_error(&e, stands, repeats) else {
                        let gone = io::Error::new(
                            e.kind(),
                            format!(
                                "accept failed ({e}); the listener cannot accept again \
                                 (it stands: {stands})"
                            ),
                        );
                        let _ = end.send(End::Io(gone));
                        return;
                    };
                    eprintln!(
                        "bloomery-serve: accept failed ({e}); the listener stands, next accept in {} ms",
                        wait.as_millis()
                    );
                    repeats = repeats.saturating_add(1);
                    thread::sleep(wait);
                }
            }
        }
    });
}

/// What `wait_end` heard: the error `run` returns, or the orderly stop it
/// performs instead of returning.
pub(crate) enum Ended {
    Error(ServeError),
    Stop(Stop),
}

/// What ends a server, waited for on `ended`: the listener's failure at once,
/// an engine's after `linger`, during which `/health` answers it
/// ([`fatal_health`]), an orderly stop at once ([`exit_shutdown`]). The caller
/// holds a sender, so the channel cannot close while it waits.
pub(crate) fn wait_end(ended: &mpsc::Receiver<End>, linger: Duration) -> Ended {
    match ended.recv() {
        Ok(End::Io(e)) => Ended::Error(ServeError::Io(e)),
        Ok(End::Engine(f)) => {
            thread::sleep(linger);
            Ended::Error(ServeError::Engine(f))
        }
        Ok(End::Shutdown(stop)) => Ended::Stop(stop),
        Err(mpsc::RecvError) => {
            Ended::Error(ServeError::Io(io::Error::other("accept loop vanished")))
        }
    }
}

/// Prints the `stopped` event of a run that ended in `e`, before the run
/// returns it: the engine's failure or the listener's, with the status the
/// process then exits with ([`Code::of`]). Both servers call it.
pub(crate) fn emit_stopped(e: &ServeError) {
    let cause = if matches!(e, ServeError::Engine(_)) {
        event::Cause::Engine
    } else {
        event::Cause::Listener
    };
    event::emit(&event::Event::Stopped {
        cause,
        exit: Code::of(e),
    });
}

// ---------------------------------------------------------------- orderly stop

/// How long an orderly stop waits, in all, before the process exits: on the
/// generative server for the engine thread to leave its loop and then for
/// every answer in flight to be written ([`Shared::wait_stop`]), on the
/// decision server for its answers in flight ([`Answers::wait`]). The worker
/// reads the stop before each action, start, planned prompt call and decode
/// round of its rounds (when its slots take turns, at each round's top and
/// before the running request's step), so the wait covers the one it is in
/// when the stop arrives, then the halted requests' booking and their last
/// messages written. A decode step sits far under the bound; a prompt run as
/// one engine call has none of its own, so a long one can outlast it, and
/// the process then exits with the engine thread still inside the call, its
/// stop line saying so, as it says when answers were still being written.
/// The loop's end comes after the engine is closed ([`crate::Engine::close`]),
/// and nothing after it is waited for: the engine thread leaves the engine to the
/// process exit ([`crate::worker::serve`]).
const ENGINE_STOP: Duration = Duration::from_secs(5);

/// Whether the stop handlers were installed: once a process. `Once` makes
/// concurrent callers wait until [`os::on_stop`] finishes installing them.
static SIGNALS_ARMED: std::sync::Once = std::sync::Once::new();

/// What a running server does with the first stop request.
type OnStop = Box<dyn Fn(Stop) + Send>;

/// The running server's orderly stop, which the first stop request is handed
/// to; none while the process is still in its start. The first server to
/// `run` takes the requests; a later one's `run` leaves them with it, so its
/// own stop is not asked for by them. Held while a request is handed on, and
/// so through a start's end ([`stop_start`]): no server takes the requests,
/// and prints its `ready`, after a start's `stopped`.
static STOP_TAKER: Mutex<Option<OnStop>> = Mutex::new(None);

/// What the second stop request writes before the process ends at once.
const SECOND_INTERRUPT: &[u8] =
    b"bloomery-serve: Received second interrupt, terminating immediately.\n";

/// Installs the stop handlers, llama-server's shape: the first stop request
/// (`SIGINT` or `SIGTERM`; on Windows Ctrl-C, Ctrl-Break, the console closing
/// or a shutdown) becomes the running server's orderly stop
/// ([`install_signals`]) or, before one runs, the start's end
/// ([`stop_start`]); a second one terminates the process at once, in case the
/// stop hangs. The first request is acted on from a thread of its own, never
/// inside a handler ([`os::on_stop`]).
pub(crate) fn arm_signals() {
    SIGNALS_ARMED.call_once(|| {
        let second = os::SecondStop {
            before: crate::live::restore_from_signal,
            line: SECOND_INTERRUPT,
            code: 1,
        };
        let installed = os::on_stop(
            move |cause| {
                let stop = match cause {
                    os::StopCause::Interrupt => Stop::Sigint,
                    os::StopCause::Terminate => Stop::Sigterm,
                };
                take_stop(stop);
            },
            second,
        );
        if let Err(e) = installed {
            panic!("cannot install the stop handlers: {e}");
        }
    });
}

/// Hands the first stop request to the running server's orderly stop or, before
/// one runs, ends the start with it. The taker stays locked through either arm
/// ([`STOP_TAKER`]).
fn take_stop(stop: Stop) {
    match &*relock(&STOP_TAKER) {
        Some(on_first) => on_first(stop),
        None => stop_start(&stop),
    }
}

/// Makes `on_first` the running server's orderly stop, unless an earlier
/// server's already is, and installs the stop handlers ([`arm_signals`]) if
/// the start did not.
pub(crate) fn install_signals(on_first: impl Fn(Stop) + Send + 'static) {
    relock(&STOP_TAKER).get_or_insert_with(|| Box::new(on_first));
    arm_signals();
}

/// How long the end of a start waits on a blocked stdout or stderr write
/// before the watchdog ends the process without them ([`stop_start`]).
const START_STOP: Duration = Duration::from_secs(2);

/// The end of a start a stop request reached before a server ran: the
/// `stopped` event with the request's cause, one stderr line, and the process
/// ends at once with success. Nothing is torn down, as after an orderly
/// stop's wait that ran out ([`exit_shutdown`]): the start's thread can be
/// inside a device driver call, the load's, and the driver torn down beside it
/// can corrupt the heap. A start that already printed its `error` event is
/// ending with that refusal: the watchdog is cancelled so its teardown runs
/// to completion, and no `stopped` is printed.
///
/// The end does not hang on the lines: a reader that went away fails the
/// writes, which is ignored, and one that stopped reading blocks them, so a
/// signal-masked watchdog thread ends the process once [`START_STOP`] runs
/// out, with the refusal's status if one was printed or 0 otherwise. Once
/// `stopped` is written, [`os::commit_stop_exit`] keeps a second signal from
/// overwriting exit 0 with exit 1 while stderr is being written.
fn stop_start(cause: &Stop) {
    use std::io::Write as _;
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let bound = thread::Builder::new()
        .name("serve-stop-bound".to_owned())
        .spawn(move || {
            os::block_stop_signals();
            if done_rx.recv_timeout(START_STOP) == Err(mpsc::RecvTimeoutError::Timeout) {
                os::exit_now(event::refused().map_or(0, i32::from));
            }
        });
    if let Err(e) = bound {
        // With no bound the end still comes when the writes return.
        let _ = writeln!(io::stderr(), "bloomery-serve: the stop's bound: {e}");
    }
    let stopped = event::Event::Stopped {
        cause: cause.cause(),
        exit: Code::Ok,
    };
    let Some(_stdout) = event::emit_last(&stopped) else {
        drop(done_tx);
        return;
    };
    os::commit_stop_exit(0);
    let _ = writeln!(
        io::stderr(),
        "bloomery-serve: shutdown ({cause}) before the server was ready"
    );
    let _ = done_tx;
    os::exit_now(0)
}

/// How the orderly stop's wait ended ([`Shared::wait_stop`],
/// [`Answers::wait`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Waited {
    /// Every answer in flight was written, the engine thread's loop left
    /// first where there is one.
    Done,
    /// The bound ran out with the engine thread still in its loop, inside
    /// the work the stop arrived in, the requests it holds not yet answered.
    Loop,
    /// This many answers were still being written when the bound ran out.
    Answers(usize),
    /// The engine thread's loop left in time and the save of the cache the next start reads
    /// ([`restartcache`]) was still being written when its own bound ran out.
    Keep,
}

/// The orderly stop's last act, the one owner of the process's exit: the
/// server's `wait` inside [`ENGINE_STOP`] — the generative server's engine
/// loop and answers ([`Shared::wait_stop`]), the decision server's answers
/// ([`Answers::wait`]) — then one stderr line ([`stop_line`]) and success.
/// Called from `run`, after the stop's initiator already refused new work
/// and told the engine thread to end, so no seat's `Ok(server.run())` return
/// is reached by it. The exit tears the process down (its exit handlers and
/// the loaded libraries' destructors, the device driver's among them) only
/// after a wait that ended: past its loop the engine thread calls the driver
/// no more ([`crate::worker::serve`]), and no answer is left running. After a
/// wait that ran out, the engine thread or an answer can still be inside a
/// driver call, and the driver torn down beside it can corrupt the heap: the
/// process then ends at once, stdout flushed first.
pub(crate) fn exit_shutdown(
    cause: &Stop,
    keeps: Option<&str>,
    wait: impl FnOnce(Duration) -> Waited,
) -> ! {
    crate::live::restore();
    let waited = wait(ENGINE_STOP);
    let ended = waited == Waited::Done;
    eprintln!("{}", stop_line(cause, waited, keeps));
    event::emit(&event::Event::Stopped {
        cause: cause.cause(),
        exit: Code::Ok,
    });
    if !ended {
        if let Err(e) = io::Write::flush(&mut io::stdout()) {
            eprintln!("bloomery-serve: stdout: {e}");
        }
        os::exit_now(0)
    }
    std::process::exit(0)
}

/// The stop's stderr line: its cause, and what the wait left undone when
/// [`ENGINE_STOP`] ran out first.
///
/// `keeps` is the name of the file the server keeps its cache in across a restart ([`restartcache`]), `None` where it
/// keeps none: a wait that ran out then says that the cache was not kept, and that the file of the stop before it stays.
pub(crate) fn stop_line(cause: &Stop, waited: Waited, keeps: Option<&str>) -> String {
    let s = ENGINE_STOP.as_secs();
    let tail = match waited {
        Waited::Loop => match keeps {
            Some(file) => format!(
                "; the engine thread did not end within {s} s; cache not kept: no slot's state was read, \
                 and {file} stays as the stop before it left it"
            ),
            None => format!("; the engine thread did not end within {s} s"),
        },
        Waited::Answers(n) => {
            format!("; {n} answer(s) were still being written at the {s} s bound")
        }
        Waited::Keep => format!(
            "; cache not kept: the save was still running at its {} s bound, and {} stays as the \
             stop before it left it",
            restartcache::SAVE_BOUND.as_secs(),
            keeps.unwrap_or("the kept file")
        ),
        Waited::Done => String::new(),
    };
    format!("bloomery-serve: shutdown ({cause}){tail}")
}

/// The message of the 503 every request that needs the engine gets once the
/// server's orderly stop began, whichever server of the crate it asked.
pub(crate) fn stopping_message(cause: &str) -> String {
    format!("the server is shutting down ({cause}); no new request is admitted")
}

/// `/health`'s 503 body once an engine failure ends the server.
pub(crate) fn fatal_health(reason: &str) -> Value {
    let mut v = error_body(503, "unavailable_error", reason);
    v["status"] = json!("error");
    v["reason"] = json!(reason);
    v
}

/// The message of the 503 every request that needs the engine gets once an
/// engine failure ends the server.
pub(crate) fn stopping(reason: &str) -> String {
    format!("the engine failed and the server is stopping: {reason}")
}

/// Serves `stream` on a thread named `serve:<port>`, or writes a 503 on the
/// listener's one refusal thread when [`MAX_CONNECTIONS`] are live. A busy
/// refusal thread or a failed spawn closes the connection at once.
fn admit<F>(
    serve: &Arc<F>,
    live: &Arc<AtomicUsize>,
    refusing: &Arc<AtomicUsize>,
    port: u16,
    stream: TcpStream,
) where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    let (permit, full) = match Permit::take(live, MAX_CONNECTIONS) {
        Some(permit) => (permit, false),
        None => {
            let Some(permit) = Permit::take(refusing, 1) else {
                return;
            };
            (permit, true)
        }
    };
    let serve = Arc::clone(serve);
    let spawned = thread::Builder::new()
        .name(if full {
            format!("refuse:{port}")
        } else {
            format!("serve:{port}")
        })
        .spawn(move || {
            let _permit = permit;
            if full {
                refuse(
                    stream,
                    &format!("the server is serving {MAX_CONNECTIONS} connections, its limit"),
                );
            } else {
                serve(stream);
            }
        });
    if let Err(e) = spawned {
        eprintln!("bloomery-serve: cannot start a connection thread: {e}");
    }
}

/// Answers a connection the server does not serve with a 503 carrying
/// `message`, as [`refuse_with`] does.
fn refuse(stream: TcpStream, message: &str) {
    refuse_with(stream, &error_body(503, "unavailable_error", message));
}

/// Answers a connection the server does not serve with a 503 carrying `body`
/// and `Retry-After`, then closes it through [`linger_close`]. Runs on the
/// connection's thread, never the listener's accept loop.
fn refuse_with(mut stream: TcpStream, body: &Value) {
    if stream.set_write_timeout(Some(REFUSE_DRAIN)).is_err() {
        return;
    }
    let sent = http::respond(
        &mut stream,
        &closing(),
        503,
        JSON,
        &[("Retry-After", RETRY_AFTER_SECS.to_owned())],
        body.to_string().as_bytes(),
    );
    if sent.is_ok() {
        linger_close(&stream);
    }
}

/// How long a connection of a start that serves nothing yet has for its request's
/// head, whose method and path say whether it asks for the start's end.
const START_HEAD: Duration = Duration::from_secs(2);

/// Answers one connection of a start no server has taken over: a `POST
/// /shutdown` that passes a running server's gates (`keys`, then
/// [`foreign_host_write_gate`] of the address the listener is `bound` to and
/// [`shutdown_gates`]) ends the start ([`take_stop`]), its 200 sent first; any
/// other request, a head not there within [`START_HEAD`], and every request of
/// another machine, whose head is not waited for, gets `loading`, the start's 503.
pub(crate) fn answer_start(stream: TcpStream, keys: &ApiKeys, bound: SocketAddr, loading: &Value) {
    let Some(mut req) = asks_for_the_end(&stream) else {
        return refuse_with(stream, loading);
    };
    req.keep_alive = false;
    let mut w = stream;
    if w.set_write_timeout(Some(REFUSE_DRAIN)).is_err() {
        return;
    }
    let checked = keys.check(
        &req.method,
        &req.path,
        req.header("Authorization"),
        req.header("X-Api-Key"),
    );
    // An answer that cannot be written changes nothing here: the start goes on, or ends all the same.
    if let Err(denied) = checked {
        let _ = refuse_key(denied, &mut req, &mut w);
        return linger_close(&w);
    }
    let keyed = !keys.is_empty();
    match foreign_host_write_gate(keyed, bound, &req).and_then(|()| shutdown_gates(keyed, &req, &w))
    {
        Err(e) => {
            let _ = send_error(&mut w, &req, &e);
            linger_close(&w);
        }
        Ok(peer) => {
            let _ = send_json(&mut w, &req, 200, &json!({ "status": "shutting down" }));
            linger_close(&w);
            take_stop(Stop::Posted(peer));
        }
    }
}

/// The request of `stream` when it is this machine's `POST /shutdown`, its body
/// unread.
fn asks_for_the_end(stream: &TcpStream) -> Option<Request> {
    if !shutdown_allowed(stream.peer_addr().ok()?.ip()) {
        return None;
    }
    let mut r = BufReader::new(os::try_clone(stream).ok()?);
    let mut head = http::Deadline::new(&mut r, START_HEAD, "the request's headers");
    let req = http::read_head(&mut head).ok()??;
    (req.method == "POST" && req.path == "/shutdown").then_some(req)
}

/// Ends a connection whose answer is written while request bytes may still be
/// arriving: shuts the write side, then reads and drops what the client sends
/// for at most about [`REFUSE_DRAIN`] twice and [`http::MAX_BODY`] bytes, so the
/// close does not reset the connection before the client reads the answer
/// (RFC 9112 9.6). The caller drops the stream afterwards.
fn linger_close(stream: &TcpStream) {
    if stream.shutdown(Shutdown::Write).is_err()
        || stream.set_read_timeout(Some(REFUSE_DRAIN)).is_err()
    {
        return;
    }
    let until = Instant::now() + REFUSE_DRAIN;
    let mut sink = [0u8; 4096];
    let mut left = http::MAX_BODY;
    let mut r = stream;
    while left > 0 && Instant::now() < until {
        match r.read(&mut sink) {
            Ok(0) | Err(_) => return,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}

/// The request an answer stands on when none was read: HTTP/1.1, closing.
pub(crate) fn closing() -> Request {
    Request {
        method: String::new(),
        path: String::new(),
        query: Vec::new(),
        http10: false,
        headers: Vec::new(),
        body: Vec::new(),
        keep_alive: false,
        lease: Mutex::default(),
    }
}

/// Waits at most `idle` for the first byte of the connection's next request (a
/// byte already buffered counts). `false` when nothing came: the peer closed,
/// the wait ran out or the read failed, and the connection closes.
fn next_request_arrives(r: &mut BufReader<TcpStream>, idle: Duration) -> bool {
    if !r.buffer().is_empty() {
        return true;
    }
    r.get_ref().set_read_timeout(Some(idle)).is_ok() && r.fill_buf().is_ok_and(|b| !b.is_empty())
}

/// The answers a server's connections are writing: each request
/// [`keep_alive`] dispatches counts from its dispatch until its answer is
/// written, its client gone or its thread panicked. What every server's
/// orderly stop waits for before the process exits ([`exit_shutdown`]).
#[derive(Default)]
pub(crate) struct Answers {
    n: Mutex<usize>,
    /// Wakes [`Answers::wait`] when the last answer in flight is written.
    written: Condvar,
}

impl Answers {
    /// One answer in flight until the guard drops.
    fn answering(&self) -> Answering<'_> {
        *relock(&self.n) += 1;
        Answering(self)
    }

    /// Waits until no answer is in flight, at most until `until`.
    pub(crate) fn wait(&self, until: Instant) -> Waited {
        let n = relock(&self.n);
        let left = until.saturating_duration_since(Instant::now());
        let (n, _) = self
            .written
            .wait_timeout_while(n, left, |n| *n > 0)
            .unwrap_or_else(|e| e.into_inner());
        match *n {
            0 => Waited::Done,
            n => Waited::Answers(n),
        }
    }

    /// The answers in flight now.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        *relock(&self.n)
    }
}

/// An answer in flight ([`Answers`]); its drop counts it written.
struct Answering<'a>(&'a Answers);

impl Drop for Answering<'_> {
    fn drop(&mut self) {
        let mut n = relock(&self.0.n);
        *n -= 1;
        if *n == 0 {
            self.0.written.notify_all();
        }
    }
}

/// Answers the requests of `conn` in order through `route` while the client keeps
/// the connection alive ([`next_request_arrives`]); `route` answers one
/// request, `Ok(true)` when the connection may carry another, counted in
/// `answers` until it returns. Headers are authorized against `keys` before
/// continuing or reading the body, and with no key a foreign page is refused the
/// reads that show the server's state ([`cross_origin_read_gate`]), and a page of another name the
/// routes that change it on a loopback server ([`foreign_host_write_gate`]); a denied, late or unreadable
/// request closes the connection, as does an answer that left the request's body unread, each
/// through [`linger_close`].
pub(crate) fn keep_alive(
    conn: impl Into<Accepted>,
    answers: &Answers,
    keys: &ApiKeys,
    route: impl FnMut(&Request, &mut TcpStream) -> io::Result<bool>,
) {
    keep_alive_within(conn.into(), answers, keys, WAITS, route);
}

/// [`keep_alive`] whose reads wait as `waits` says.
fn keep_alive_within(
    conn: Accepted,
    answers: &Answers,
    keys: &ApiKeys,
    waits: Waits,
    mut route: impl FnMut(&Request, &mut TcpStream) -> io::Result<bool>,
) {
    let Accepted { stream, bound } = conn;
    let _ = stream.set_nodelay(true);
    if stream.set_write_timeout(Some(RESPONSE_WRITE)).is_err() {
        return;
    }
    let Ok(mut w) = os::try_clone(&stream) else {
        return;
    };
    let mut r = BufReader::new(stream);
    loop {
        if !next_request_arrives(&mut r, waits.idle) {
            return;
        }
        let (req, unread, meter) = match (|| -> io::Result<Option<(Request, bool, _)>> {
            let mut head = http::Deadline::new(&mut r, waits.head, "the request's headers");
            let Some(mut req) = http::read_head(&mut head)? else {
                return Ok(None);
            };
            let meter = match keys.check(
                &req.method,
                &req.path,
                req.header("Authorization"),
                req.header("X-Api-Key"),
            ) {
                Ok(meter) => meter,
                Err(denied) => {
                    refuse_key(denied, &mut req, &mut w)?;
                    linger_close(r.get_ref());
                    return Ok(None);
                }
            };
            let keyed = !keys.is_empty();
            let gated = cross_origin_read_gate(keyed, bound, &req)
                .and_then(|()| foreign_host_write_gate(keyed, bound, &req));
            if let Err(e) = gated {
                req.keep_alive = false;
                let body = e.body().to_string();
                http::respond_cors(&mut w, &req, e.code, JSON, &[], body.as_bytes(), false)?;
                linger_close(r.get_ref());
                return Ok(None);
            }
            let mut unread = false;
            if req.method == "OPTIONS" || matches!(req.path.as_str(), "/health" | "/v1/health") {
                // These public handlers ignore bodies; unread framing cannot carry a next request.
                unread = req.header("transfer-encoding").is_some()
                    || http::content_length(&req)?.is_some_and(|len| len > 0);
                req.keep_alive &= !unread;
            } else {
                r.get_ref().set_read_timeout(Some(waits.body))?;
                http::read_body(&mut r, &mut w, &mut req, waits.head)?;
            }
            Ok(Some((req, unread, meter)))
        })() {
            Ok(Some(read)) => read,
            Ok(None) => return,
            Err(e) => {
                let (status, headers) = match e.kind() {
                    io::ErrorKind::InvalidData => (400, Vec::new()),
                    // A body's content coding the server does not read.
                    io::ErrorKind::Unsupported => (
                        415,
                        vec![("Accept-Encoding", http::BODY_CODINGS.to_owned())],
                    ),
                    // The head or the trailers past their deadline ([`http::Deadline`]); a body's
                    // read that the system timed out carries no error of ours and closes unanswered.
                    io::ErrorKind::TimedOut if e.get_ref().is_some() => (408, Vec::new()),
                    _ => return,
                };
                let body = error_body(status, "invalid_request_error", &e.to_string());
                let sent = http::respond(
                    &mut w,
                    &closing(),
                    status,
                    JSON,
                    &headers,
                    body.to_string().as_bytes(),
                );
                if sent.is_ok() {
                    linger_close(r.get_ref());
                }
                return;
            }
        };
        let answered = {
            let _answering = answers.answering();
            // A decide server's seated route is a decision, whatever its path.
            let takes_place = keys.inference_routes.contains(&req.path.as_str())
                || !responses::store_call(&req.method, &req.path);
            match meter
                .map(|m| m.admit(Instant::now(), takes_place))
                .transpose()
            {
                Ok(lease) => {
                    *relock(&req.lease) = lease.flatten();
                    route(&req, &mut w)
                }
                Err(refusal) => send_refusal(&mut w, &req, &refusal),
            }
        };
        match answered {
            Ok(true) if req.keep_alive => {}
            Ok(_) if unread => return linger_close(r.get_ref()),
            _ => return,
        }
    }
}

pub(crate) const JSON: &str = "application/json; charset=utf-8";

/// An error that becomes an OpenAI-style error object.
struct ApiError {
    code: u16,
    kind: &'static str,
    message: String,
    /// Sent with `Retry-After`: the request may succeed later as it is.
    retry_after: bool,
    /// The top-level request field the error is about, sent as `param`.
    param: Option<String>,
}

impl ApiError {
    /// This error as one about the request field `path` names (`top_k`,
    /// `messages[0].content`, `text.format`): its `param` is the path's
    /// top-level key.
    fn at(mut self, path: &str) -> Self {
        let end = path.find(['.', '[']).unwrap_or(path.len());
        self.param = Some(path[..end].to_owned());
        self
    }

    /// The error object: [`error_body`], with `param` when the error is about
    /// a request field.
    fn body(&self) -> Value {
        let mut v = error_body(self.code, self.kind, &self.message);
        if let Some(p) = &self.param {
            v["error"]["param"] = json!(p);
        }
        v
    }
}

impl From<::embed::request::Error> for ApiError {
    fn from(error: ::embed::request::Error) -> Self {
        use ::embed::request::Error;
        let e = ApiError {
            retry_after: false,
            param: None,
            code: 400,
            kind: match &error {
                Error::Context { .. } => "exceed_context_size_error",
                Error::Invalid(_) | Error::Field { .. } => "invalid_request_error",
            },
            message: error.to_string(),
        };
        match &error {
            Error::Field { field, .. } => e.at(field),
            _ => e,
        }
    }
}

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 400,
        kind: "invalid_request_error",
        message: message.into(),
    }
}

/// The 404 of a route, model or stored response the server does not have.
fn not_found(message: impl Into<String>) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 404,
        kind: "not_found_error",
        message: message.into(),
    }
}

pub(crate) fn error_body(code: u16, kind: &str, message: &str) -> Value {
    json!({ "error": { "code": code, "message": message, "type": kind } })
}

fn send_json(w: &mut TcpStream, req: &Request, status: u16, v: &Value) -> io::Result<bool> {
    http::respond(w, req, status, JSON, &[], v.to_string().as_bytes())?;
    Ok(true)
}

fn send_error(w: &mut TcpStream, req: &Request, e: &ApiError) -> io::Result<bool> {
    let body = e.body().to_string();
    let retry = [("Retry-After", RETRY_AFTER_SECS.to_owned())];
    let headers: &[(&str, String)] = if e.retry_after { &retry } else { &[] };
    http::respond(w, req, e.code, JSON, headers, body.as_bytes())?;
    Ok(true)
}

/// The headers of the 204 an `OPTIONS` request gets: any origin may send
/// `GET`, `POST`, `DELETE` and `OPTIONS` with any header.
pub(crate) fn cors_preflight() -> [(&'static str, String); 2] {
    [
        (
            "Access-Control-Allow-Methods",
            "GET, POST, DELETE, OPTIONS".to_owned(),
        ),
        ("Access-Control-Allow-Headers", "*".to_owned()),
    ]
}

/// The answer to an `OPTIONS` request: the 204 that lets any origin send
/// `GET`, `POST`, `DELETE` and `OPTIONS` with any header, except for a route
/// that changes state when the server has no key and the asking page is not
/// local ([`cross_origin_gate`]): that gets the 403 the request itself would
/// get, without `Access-Control-Allow-Origin`, so the browser sends nothing. A
/// route that shows state is refused before it comes here
/// ([`cross_origin_read_gate`]).
fn preflight(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    if writes_state(&req.path)
        && let Err(e) = cross_origin_gate(!state.api_keys.is_empty(), req)
    {
        let body = e.body().to_string();
        http::respond_cors(w, req, e.code, JSON, &[], body.as_bytes(), false)?;
        return Ok(true);
    }
    http::respond(w, req, 204, "text/plain", &cors_preflight(), b"")?;
    Ok(true)
}

/// The one stderr line a request the key check refuses writes: its method,
/// path, peer and why, and never the key it sent.
fn deny_line(method: &str, path: &str, peer: &str, denied: Denied) -> String {
    let why = match denied {
        Denied::Key => "no valid API key",
        Denied::Scope => "the API key's scope does not reach the route",
    };
    format!("{method} {path} from {peer}: refused, {why}")
}

/// Answers a denied request's headers and marks the connection closed: an
/// unknown key with llama-server's 401, a key whose scope does not reach the
/// route with a 403. The unread body is never drained or interpreted as
/// another request.
fn refuse_key(denied: Denied, req: &mut Request, w: &mut TcpStream) -> io::Result<()> {
    let peer = w
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|e| format!("a peer that cannot be read: {e}"));
    eprintln!("{}", deny_line(&req.method, &req.path, &peer, denied));
    req.keep_alive = false;
    let (code, kind, message) = match denied {
        Denied::Key => (401, "authentication_error", "Invalid API Key".to_owned()),
        Denied::Scope => (
            403,
            "permission_error",
            format!(
                "this API key's scope does not reach {} {}",
                req.method, req.path
            ),
        ),
    };
    send_error(
        w,
        req,
        &ApiError {
            retry_after: false,
            param: None,
            code,
            kind,
            message,
        },
    )?;
    Ok(())
}

/// Answers a request its key's limits refused ([`crate::admit`]) with a 429
/// whose `Retry-After` is the refusal's wait; the body was read, so the
/// connection may carry another request.
fn send_refusal(w: &mut TcpStream, req: &Request, refusal: &admit::Refusal) -> io::Result<bool> {
    let body = error_body(429, "rate_limit_error", &refusal.message()).to_string();
    let retry = [("Retry-After", refusal.retry_after().to_string())];
    http::respond(w, req, 429, JSON, &retry, body.as_bytes())?;
    Ok(true)
}

/// The paths of the routes the live view's Connect tab lists
/// ([`crate::live`]): each is the first path its arm in [`route`] matches.
pub(crate) mod path {
    pub(crate) const HEALTH: &str = "/health";
    pub(crate) const MODELS: &str = "/v1/models";
    pub(crate) const PROPS: &str = "/props";
    pub(crate) const SLOTS: &str = "/slots";
    pub(crate) const METRICS: &str = "/metrics";
    pub(crate) const COMPLETION: &str = "/completion";
    pub(crate) const COMPLETIONS: &str = "/v1/completions";
    pub(crate) const CHAT: &str = "/v1/chat/completions";
    pub(crate) const MESSAGES: &str = "/v1/messages";
    pub(crate) const RESPONSES: &str = "/v1/responses";
    pub(crate) const EMBEDDINGS: &str = "/v1/embeddings";
    pub(crate) const TOKENIZE: &str = "/tokenize";
    pub(crate) const DETOKENIZE: &str = "/detokenize";
}

/// The routes the live view lists, by method and [`path`].
pub(crate) const LISTED: [(&str, &str); 13] = [
    ("GET", path::HEALTH),
    ("GET", path::MODELS),
    ("GET", path::PROPS),
    ("GET", path::SLOTS),
    ("GET", path::METRICS),
    ("POST", path::COMPLETION),
    ("POST", path::COMPLETIONS),
    ("POST", path::CHAT),
    ("POST", path::MESSAGES),
    ("POST", path::RESPONSES),
    ("POST", path::EMBEDDINGS),
    ("POST", path::TOKENIZE),
    ("POST", path::DETOKENIZE),
];

/// Dispatches one request; `Ok(true)` when the connection may carry another.
/// A new model route or alias also belongs in `Scope::of`'s `MODEL_ROUTES`
/// and the route list in `a_key_scope_reaches_its_routes_and_no_other`.
fn route(state: &Arc<State>, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = match (req.method.as_str(), req.path.as_str()) {
        ("GET", path::HEALTH | "/v1/health") => return health(state, req, w),
        ("GET", path::MODELS | "/models" | "/api/tags") => Ok(models(state)),
        ("GET", p) if let Some(id) = crate::models::named(p) => id
            .map_err(invalid)
            .and_then(|id| crate::models::lookup(&models(state), &id).map_err(not_found)),
        ("POST", "/api/show") => body(req).and_then(|b| show(state, &b)),
        ("GET", path::PROPS) => Ok(props(state)),
        ("GET", path::SLOTS) => Ok(slots(state)),
        ("GET", "/cache") => Ok(cacheapi::get(state)),
        ("GET", "/cache/files") => return cachestore::files(state, req, w),
        ("GET", path::METRICS) => return metrics(state, req, w),
        ("POST", p) if p.starts_with("/slots/") => {
            return slot_action(state, req, w, &p["/slots/".len()..]);
        }
        ("POST", "/cache/clear") => return cacheapi::clear(state, req, w),
        ("POST", "/cache/release") => return cacheapi::release(state, req, w),
        ("POST", "/cache/save") => return cachestore::save(state, req, w),
        ("POST", "/cache/load") => return cachestore::load(state, req, w),
        ("POST", "/cache/files/delete") => return cachestore::delete(state, req, w),
        ("POST", "/cache/fork") => return fork::post(state, req, w),
        ("POST", p) if let Err(e) = fork::route_refusal(p, req) => Err(e),
        ("POST", "/residency/reset") => return residency_reset(state, req, w),
        ("POST", "/shutdown") => return post_shutdown(state, req, w),
        ("POST", p) if let Err(e) = scores::route_refusal(p, req) => Err(e),
        ("POST", path::COMPLETION | "/completions") => return completion(state, req, w),
        ("POST", path::COMPLETIONS) => return oaicompl::completions(state, req, w),
        ("POST", path::CHAT | "/chat/completions") => return chat(state, req, w),
        ("POST", "/v1/chat/completions/input_tokens" | "/chat/completions/input_tokens") => {
            return oaicompl::count_tokens(state, req, w);
        }
        ("POST", p) if systemone::ROUTES.contains(&p) => return systemone::post(state, req, w),
        ("POST", path::MESSAGES) => return anthropic::messages(state, req, w),
        ("POST", "/v1/messages/count_tokens") => return anthropic::count_tokens(state, req, w),
        ("POST", path::RESPONSES | "/responses") => return responses::create(state, req, w),
        ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
            return responses::input_tokens(state, req, w);
        }
        ("GET" | "DELETE" | "POST", p) if responses::stored_id(p).is_some() => {
            return responses::stored(state, req, w);
        }
        ("POST", path::EMBEDDINGS) => return embeddings::post(state, req, w, true),
        ("POST", "/embeddings" | "/embedding") => return embeddings::post(state, req, w, false),
        ("POST", path::TOKENIZE) => body(req).and_then(|b| tokenize(state, &b)),
        ("POST", path::DETOKENIZE) => body(req).and_then(|b| detokenize(state, &b)),
        ("POST", "/apply-template") => body(req).and_then(|b| apply_template(state, &b)),
        ("OPTIONS", _) => return preflight(state, req, w),
        _ => Err(not_found(format!(
            "{}; POST {} answers a SystemOne decision request",
            req.not_found(),
            systemone::ROUTES.join(", POST ")
        ))),
    };
    match r {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

fn body(req: &Request) -> Result<Map<String, Value>, ApiError> {
    match serde_json::from_slice::<Value>(&req.body) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(invalid("the request body must be a JSON object")),
        Err(e) => Err(invalid(format!("invalid JSON body: {e}"))),
    }
}

/// A JSON object with each key named once, discarding its values.
pub struct Keys;
impl<'de> Visitor<'de> for Keys {
    type Value = Keys;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Keys, A::Error> {
        let mut seen = std::collections::HashSet::new();
        while let Some(k) = m.next_key::<String>()? {
            m.next_value::<IgnoredAny>()?;
            if seen.contains(&k) {
                return Err(A::Error::custom(format!("{k} is named twice")));
            }
            seen.insert(k);
        }
        Ok(Keys)
    }
}
impl<'de> Deserialize<'de> for Keys {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Keys, D::Error> {
        d.deserialize_map(Keys)
    }
}

/// The body of a route that reads [`logit_bias`]: [`body`], and a 400 for a
/// `logit_bias` key named twice, which the parse into a map keeps only the
/// last of.
fn gen_body(req: &Request) -> Result<Map<String, Value>, ApiError> {
    /// The body's top level, which reads only its `logit_bias`.
    struct Top;
    impl<'de> Visitor<'de> for Top {
        type Value = ();
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<(), A::Error> {
            while let Some(k) = m.next_key::<String>()? {
                if k == "logit_bias" {
                    m.next_value::<Keys>()
                        .map_err(|e| A::Error::custom(format!("logit_bias: {e}")))?;
                } else {
                    m.next_value::<IgnoredAny>()?;
                }
            }
            Ok(())
        }
    }

    let b = body(req)?;
    if matches!(b.get("logit_bias"), Some(Value::Object(_))) {
        serde_json::Deserializer::from_slice(&req.body)
            .deserialize_map(Top)
            .map_err(|e| invalid(format!("invalid JSON body: {e}")).at("logit_bias"))?;
    }
    Ok(b)
}

// ---------------------------------------------------------------- field helpers

/// A field of another type than it takes: a 400 naming the field, the type it
/// takes and the type it got.
fn wrong_type(k: &str, takes: &str, v: &Value) -> ApiError {
    ::embed::request::wrong_type(k, takes, v).into()
}

/// A real field as `f32`. Absent or `null` is `None`, any other type than a
/// number a 400; a number whose `f32` is not finite (`1e39`, or `1e999` past
/// `f64`) is a 400 naming the field, as a penalty's is, where the sampler
/// would refuse it and the request would run greedy.
fn get_f32(o: &Map<String, Value>, k: &str) -> Result<Option<f32>, ApiError> {
    let Some(v) = o.get(k).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if !v.is_number() {
        return Err(wrong_type(k, "a number", v));
    }
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .map(Some)
        .ok_or_else(|| invalid(format!("{k} must be a finite number, not {v}")).at(k))
}

/// An integer field. Absent or `null` is `None`, any other type than a number
/// a 400; a number that is not an integer (`2.5`, or past `i64`) is a 400
/// naming the field, where llama-server would truncate it. An integer-valued
/// float (`2.0`) passes.
fn get_i(o: &Map<String, Value>, k: &str) -> Result<Option<i64>, ApiError> {
    ::embed::request::integer(o, k).map_err(ApiError::from)
}

/// An integer field within llama-server's hard limits `lo..=i32::MAX` (its
/// counts and token limit): absent or `null` is `None`; out of range is a 400
/// naming the field and the range, as a wrong type is.
fn get_i_in(o: &Map<String, Value>, k: &str, lo: i64) -> Result<Option<i64>, ApiError> {
    get_i(o, k)?.map(|n| in_limits(k, n, lo)).transpose()
}

/// `n` held to `lo..=i32::MAX` for the field `k`, else a 400 naming both.
fn in_limits(k: &str, n: i64, lo: i64) -> Result<i64, ApiError> {
    if (lo..=i64::from(i32::MAX)).contains(&n) {
        return Ok(n);
    }
    Err(invalid(format!(
        "{k} must be an integer in {lo}..={}, as llama-server takes it, not {n}",
        i32::MAX
    ))
    .at(k))
}

/// A boolean field. Absent or `null` is `None`, any other type than a boolean
/// a 400.
fn get_b(o: &Map<String, Value>, k: &str) -> Result<Option<bool>, ApiError> {
    match o.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(wrong_type(k, "a boolean", v)),
    }
}

/// The stop strings a request may name, and their bytes in all. The thread that steps every request
/// reads each token's text once for each of them ([`crate::stop::StopScan`]), so they are what bounds
/// that work: OpenAI takes 4 strings, a client that lists a chat's role markers a dozen or so, and 64
/// of 64 bytes each leave room past both.
const STOP_STRINGS: usize = 64;
const STOP_BYTES: usize = 4096;

/// `stop` as a string or an array of strings; absent or `null` holds none, an
/// array element that is not a string, any other type, and more than
/// [`STOP_STRINGS`] strings or [`STOP_BYTES`] bytes of them are a 400 naming
/// the field. `/v1/messages` sends its `stop_sequences` through here.
fn stop_list(v: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let past = |limit: String, got: usize| {
        invalid(format!(
            "stop (stop_sequences on /v1/messages) takes at most {limit}, not {got}"
        ))
        .at("stop")
    };
    let bytes: usize = match v {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(a)) if a.len() > STOP_STRINGS => {
            return Err(past(format!("{STOP_STRINGS} strings"), a.len()));
        }
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::len).sum(),
        _ => 0,
    };
    if bytes > STOP_BYTES {
        return Err(past(format!("{STOP_BYTES} bytes in all"), bytes));
    }
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid(format!("stop must hold strings, not {x}")).at("stop"))
            })
            .collect(),
        Some(other) => Err(wrong_type("stop", "a string or an array of strings", other)),
    }
}

/// The request's fields for the samplers beyond top-k, top-p, min-p, temperature and the
/// penalties, typed for [`sampling::extras`], which clamps them as llama-server's schema does:
/// `typical_p`, `mirostat` (with `mirostat_tau`, `mirostat_eta`), DRY (`dry_multiplier`,
/// `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`), XTC
/// (`xtc_probability`, `xtc_threshold`), `top_n_sigma`, `dynatemp_range` and
/// `dynatemp_exponent`, `penalize_nl`, and the order in `samplers` ([`sampler_order`]). A value
/// of another type, or a number that is not finite, is a 400 naming the field, and so are the
/// values llama-server's schema refuses: `dry_allowed_length` or `dry_penalty_last_n` below 0,
/// and a `dry_sequence_breakers` that is not a non-empty array of strings. `null` is unset.
fn sampler_fields(o: &Map<String, Value>) -> Result<sampling::Fields, ApiError> {
    let takes = "a non-empty array of strings";
    let breakers = match o.get("dry_sequence_breakers") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(Value::is_string) => Some(
            a.iter()
                .filter_map(|s| s.as_str().map(str::to_owned))
                .collect(),
        ),
        Some(Value::Array(_)) => {
            return Err(invalid(format!(
                "dry_sequence_breakers must be {takes}, as llama-server takes it"
            ))
            .at("dry_sequence_breakers"));
        }
        Some(v) => return Err(wrong_type("dry_sequence_breakers", takes, v)),
    };
    Ok(sampling::Fields {
        typical_p: get_f32(o, "typical_p")?,
        mirostat: get_i(o, "mirostat")?,
        mirostat_tau: get_f32(o, "mirostat_tau")?,
        mirostat_eta: get_f32(o, "mirostat_eta")?,
        dry_multiplier: get_f32(o, "dry_multiplier")?,
        dry_base: get_f32(o, "dry_base")?,
        dry_allowed_length: get_i_in(o, "dry_allowed_length", 0)?,
        dry_penalty_last_n: get_i_in(o, "dry_penalty_last_n", 0)?,
        dry_sequence_breakers: breakers,
        xtc_probability: get_f32(o, "xtc_probability")?,
        xtc_threshold: get_f32(o, "xtc_threshold")?,
        top_n_sigma: get_f32(o, "top_n_sigma")?,
        dynatemp_range: get_f32(o, "dynatemp_range")?,
        dynatemp_exponent: get_f32(o, "dynatemp_exponent")?,
        penalize_nl: get_b(o, "penalize_nl")?,
        samplers: sampler_order(o)?,
    })
}

/// The order this server samples in by default, by llama-server's sampler names
/// (`common_params_sampling::samplers`); `/props` and `generation_settings` report it.
const SAMPLERS: [&str; 9] = [
    "penalties",
    "dry",
    "top_n_sigma",
    "top_k",
    "typ_p",
    "top_p",
    "min_p",
    "xtc",
    "temperature",
];

/// The chain `names` order, by the rules of a request's `samplers` ([`sampler_order`]): the model
/// file's `general.sampling.sequence` is read the same way, and a name this server lacks is refused
/// by the same words.
pub(crate) fn sampler_stages(names: &[&str]) -> Result<Option<Vec<sampler::Stage>>, String> {
    let mut o = Map::new();
    o.insert("samplers".to_owned(), json!(names));
    sampler_order(&o).map_err(|e| e.message)
}

/// A request's `samplers`, which llama-server reads as the order its samplers run in: an
/// array of names (any ASCII case; its aliases `top-k`, `topk`, `nucleus`, `temp`, `typ` and the
/// like) or a string of one character a sampler. The chain runs exactly the samplers it names, in
/// that order (a sampler it leaves out does not run, whatever its field says; an empty list draws
/// from the plain softmax). llama-server adds one sampler per entry, repeats included, and so does
/// this chain; a list of more than [`sampling::MAX_SAMPLERS`] entries is a 400, since the chain
/// runs on the engine thread for every token. A name or character no sampler has (llama-server
/// skips those with a warning) and `infill`, which this server lacks, are a 400 naming
/// `samplers`. `adaptive_p` is accepted while `adaptive_target` is negative or absent (llama.cpp's
/// default, -1, and SillyTavern's -0.01): there llama.cpp moves it to the chain's end in place of
/// its plain draw (`common_sampler_init`) and it samples from the softmax unchanged
/// (`llama_sampler_adaptive_p_apply`), so it is dropped here; with an `adaptive_target` of 0 or
/// more it is a 400, the sampler not being implemented. `null` is unset: the default order
/// ([`SAMPLERS`]).
fn sampler_order(o: &Map<String, Value>) -> Result<Option<Vec<sampler::Stage>>, ApiError> {
    const NAMES: [(&str, char); 11] = [
        ("dry", 'd'),
        ("top_k", 'k'),
        ("typ_p", 'y'),
        ("top_p", 'p'),
        ("top_n_sigma", 's'),
        ("min_p", 'm'),
        ("temperature", 't'),
        ("xtc", 'x'),
        ("infill", 'i'),
        ("penalties", 'e'),
        ("adaptive_p", 'a'),
    ];
    let by_name = |name: &str| {
        let name = name.to_ascii_lowercase();
        let alias = match name.as_str() {
            "nucleus" => "top_p",
            "temp" => "temperature",
            "typ" => "typ_p",
            other => other,
        };
        NAMES
            .iter()
            .map(|(canonical, _)| *canonical)
            .find(|canonical| {
                *canonical == alias
                    || canonical.replace('_', "-") == alias
                    || canonical.replace('_', "") == alias
            })
    };
    let by_char = |c: char| NAMES.iter().find(|(_, x)| *x == c).map(|(name, _)| *name);
    let too_many = |n: usize| {
        invalid(format!(
            "samplers names {n} samplers, more than the {} this server runs: llama-server adds one \
             sampler for every entry, repeats included, and the chain runs on every token",
            sampling::MAX_SAMPLERS
        ))
        .at("samplers")
    };
    // What a 400 shows of the list: the client's own text, cut.
    let shown = || {
        let text = o["samplers"].to_string();
        match text.char_indices().nth(120) {
            Some((at, _)) => format!("{}...", &text[..at]),
            None => text,
        }
    };
    let names: Vec<Option<&str>> = match o.get("samplers") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(a)) if a.len() > sampling::MAX_SAMPLERS => return Err(too_many(a.len())),
        Some(Value::Array(a)) => a.iter().map(|x| x.as_str().and_then(by_name)).collect(),
        Some(Value::String(s)) if s.chars().nth(sampling::MAX_SAMPLERS).is_some() => {
            return Err(too_many(s.chars().count()));
        }
        Some(Value::String(s)) => s.chars().map(by_char).collect(),
        Some(v) => {
            return Err(wrong_type(
                "samplers",
                "an array of sampler names or a string of sampler characters",
                v,
            ));
        }
    };
    let target = o.get("adaptive_target").filter(|v| !v.is_null());
    let adaptive_is_the_draw = target.is_none_or(|v| v.as_f64().is_some_and(|t| t < 0.0));
    let mut stages = Vec::with_capacity(names.len());
    for name in names {
        stages.push(match name {
            Some("adaptive_p") if adaptive_is_the_draw => continue,
            Some("dry") => sampler::Stage::Dry,
            Some("top_k") => sampler::Stage::TopK,
            Some("typ_p") => sampler::Stage::TypicalP,
            Some("top_p") => sampler::Stage::TopP,
            Some("top_n_sigma") => sampler::Stage::TopNSigma,
            Some("min_p") => sampler::Stage::MinP,
            Some("temperature") => sampler::Stage::Temperature,
            Some("xtc") => sampler::Stage::Xtc,
            Some("penalties") => sampler::Stage::Penalties,
            Some("adaptive_p") => {
                return Err(invalid(format!(
                    "samplers names adaptive_p with an adaptive_target of 0 or more, a sampler \
                     this server does not have: {} (adaptive_p with a negative adaptive_target, \
                     llama.cpp's default, is the plain draw and is accepted)",
                    shown()
                ))
                .at("samplers"));
            }
            Some(lacking) => {
                return Err(invalid(format!(
                    "samplers names {lacking}, a sampler this server does not have: {}",
                    shown()
                ))
                .at("samplers"));
            }
            None => {
                return Err(invalid(format!(
                    "samplers names a sampler that does not exist (llama-server skips it; \
                     this server refuses it): {}",
                    shown()
                ))
                .at("samplers"));
            }
        });
    }
    Ok(Some(stages))
}

/// Knobs shared by both generation endpoints. The token limit is the first set
/// of `n_predict`, `max_completion_tokens` and `max_tokens`, llama-server's
/// order on both routes (`n_predict` first, the OpenAI names its aliases in that
/// order); every one that is set must be an integer, the shadowed ones too, and
/// the one taken must be in `-1..=i32::MAX` (`-1` no limit), llama-server's hard
/// limits on `n_predict`; outside them it is a 400 naming that field.
/// `cache_prompt` (default `true`, as llama-server) keeps the longest prefix the
/// engine's cache already holds; `false` resets it first.
///
/// A field this server cannot honor is a 400 naming it, never a 200 that ignores it:
/// `n_probs > 0`, a non-empty `grammar`, `logprobs` other than `false` (a bool, or
/// OpenAI's text completion count), `top_logprobs > 0`, `n > 1` (the OpenAI
/// chat and text completion routes take it out first, [`take_choices`]). The samplers beyond
/// top-k, top-p, min-p, temperature and the penalties are read by [`sampler_fields`], and a
/// `samplers` order by [`sampler_order`]. `null` counts as absent. Other
/// unknown fields are ignored, and logged once each per process
/// ([`crate::fields::Unknown`]). `logit_bias` is read by [`logit_bias`].
///
/// Structured output ([`constrain::Kept::request`]) is served for a `response_format`
/// of type `json_object`, or `json_schema` in the subset it reads, and for
/// `tool_choice` `"required"` or a named function over the request's tools;
/// any other `response_format`, `json_schema`, `tool_choice` or schema keyword
/// is a 400 naming it. Such a request's `temperature` defaults to 0 (greedy); a
/// positive one and the penalties draw with the sampler among the ids the
/// program allows, and `ignore_eos` and `reasoning_budget` are 400s. A
/// `tool_choice` `"auto"` request with tools waits in free text for the model's
/// own call opener ([`constrain::Constraint::waits_for_call`]) and is not such
/// a request: it keeps the free-text default `temperature` and both fields. The
/// two routes whose answers render probabilities take their fields out of the
/// body before this runs
/// ([`completion_plan_logprobs`], [`chat_plan_logprobs`]); every other route
/// keeps the refusal.
///
/// The penalties take llama-server's names and defaults (`repeat_penalty` 1,
/// `frequency_penalty` 0, `presence_penalty` 0, `repeat_last_n` 64) and
/// llama.cpp's checks (`common_sampler_init`): a non-finite penalty, or a
/// `repeat_penalty` that is not `> 0` with a finite reciprocal, is a 400
/// naming it. `repeat_last_n` outside llama-server's `0..=i32::MAX` is a 400. A
/// greedy request takes the engine's argmax, which no penalty reaches, so
/// penalties that change a logit with `temperature <= 0` are a 400. A
/// `temperature`, `top_p` or `min_p` whose `f32` is not finite (`1e39`) is a
/// 400 naming it; the sampler's other ranges stay as it takes them.
fn gen_params(state: &State, o: &Map<String, Value>) -> Result<GenParams, ApiError> {
    let set = |k: &str| o.get(k).filter(|v| !v.is_null());
    let refused = [
        ("n_probs", get_i(o, "n_probs")?.is_some_and(|n| n > 0)),
        (
            "grammar",
            set("grammar").is_some_and(|v| v.as_str() != Some("")),
        ),
        // A bool on the chat path, a count on OpenAI's text completion path:
        // any value but `false` asks for probabilities.
        (
            "logprobs",
            set("logprobs").is_some_and(|v| v.as_bool() != Some(false)),
        ),
        (
            "top_logprobs",
            get_i(o, "top_logprobs")?.is_some_and(|n| n > 0),
        ),
        ("n", get_i(o, "n")?.is_some_and(|n| n > 1)),
    ];
    if let Some((field, _)) = refused.iter().find(|(_, hit)| *hit) {
        return Err(invalid(format!("{field} is not supported by this server")).at(field));
    }
    let sampler_fields = sampler_fields(o)?;
    let ask = constrain::Ask {
        tok: &*state.tok,
        vocab: &state.vocab,
        format: state.tool_format,
        think: state.think,
    };
    let asked = state.programs.request(o, &ask);
    let constrain::Asked { constraint, unheld } = asked.map_err(|r| {
        if r.unsupported {
            ApiError {
                retry_after: false,
                param: None,
                code: 501,
                kind: "not_supported_error",
                message: r.message,
            }
        } else {
            let e = invalid(r.message);
            match &r.field {
                Some(f) => e.at(f),
                None => e,
            }
        }
    })?;
    // A constraint that waits for the model's call opener leaves the request
    // free text until it comes: it keeps the free-text defaults and controls.
    let starts_at_once = constraint.as_ref().is_some_and(|c| !c.waits_for_call());
    // The request's temperature: its own, else 0 for a program that starts at once, else the
    // file's. A request at 0 is greedy and starts from the defaults that leave it greedy
    // ([`crate::defaults::SamplingDefaults::params_for`]); one above 0 from the file's whole set.
    let temperature = get_f32(o, "temperature")?.unwrap_or(if starts_at_once {
        0.0
    } else {
        state.sampling.params().temperature
    });
    let d = state.sampling.params_for(temperature);
    let seed = match get_i(o, "seed")? {
        Some(s) if s >= 0 => s as u64,
        _ => mix(state.next_id() ^ unix_now().rotate_left(17)) & u64::from(u32::MAX),
    };
    let limits = [
        ("n_predict", get_i(o, "n_predict")?),
        ("max_completion_tokens", get_i(o, "max_completion_tokens")?),
        ("max_tokens", get_i(o, "max_tokens")?),
    ];
    let n_predict = match limits.into_iter().find_map(|(k, n)| n.map(|n| (k, n))) {
        None => -1,
        Some((k, n)) => in_limits(k, n, -1)?,
    };
    let top_k = get_i(o, "top_k")?;
    let penalty = |k: &str, d: f32, ok: fn(f32) -> bool, rule: &str| match set(k) {
        None => Ok(d),
        Some(v) => v
            .as_f64()
            .map(|x| x as f32)
            .filter(|&x| ok(x))
            .ok_or_else(|| invalid(format!("{k} must be {rule}, not {v}")).at(k)),
    };
    let finite = "a finite number";
    let repeat_last_n = get_i_in(o, "repeat_last_n", 0)?.map_or(d.repeat_last_n, |n| {
        usize::try_from(n).expect("a count in 0..=i32::MAX fits usize")
    });
    let mut sampling = SamplingParams {
        temperature,
        top_k: top_k.map_or(d.top_k, |k| i32::try_from(k).unwrap_or(i32::MAX)),
        top_p: get_f32(o, "top_p")?.unwrap_or(d.top_p),
        min_p: get_f32(o, "min_p")?.unwrap_or(d.min_p),
        repeat_penalty: penalty(
            "repeat_penalty",
            d.repeat_penalty,
            |r| r.is_finite() && r > 0.0 && (1.0 / r).is_finite(),
            "a finite number > 0 with a finite reciprocal",
        )?,
        frequency_penalty: penalty(
            "frequency_penalty",
            d.frequency_penalty,
            f32::is_finite,
            finite,
        )?,
        presence_penalty: penalty(
            "presence_penalty",
            d.presence_penalty,
            f32::is_finite,
            finite,
        )?,
        repeat_last_n,
        seed,
        extras: sampler::Extras::default(),
        dry_breakers: sampler_fields.dry_sequence_breakers.clone(),
    };
    sampling.extras = sampling::extras(
        sampler_fields,
        &*state.tok,
        &state.breakers,
        sampling.penalizes(),
        &d.extras,
    )
    .map_err(|r| invalid(r.message).at(r.param))?;
    crate::fields::refuse(o, state.parallel).map_err(|r| invalid(r.message).at(r.param))?;
    state.unknown.note(o);
    let ignore_eos = get_b(o, "ignore_eos")?.unwrap_or(false);
    let reasoning_budget = reasoning_budget(o)?;
    let logit_bias = logit_bias(o, state.info.n_vocab)?;
    let script = script_filter(state, o)?;
    if starts_at_once {
        program_ends_itself(ignore_eos, reasoning_budget)?;
    }
    // A program that closes the span writes the close it was compiled with, the seat's tags'.
    let think = if constraint.is_none() {
        span_tags(state)
    } else {
        state.think
    };
    let p = GenParams {
        n_predict,
        sampling,
        stop: stop_list(o.get("stop"))?,
        ignore_eos,
        stream: get_b(o, "stream")?.unwrap_or(false),
        timings_per_token: get_b(o, "timings_per_token")?.unwrap_or(false),
        return_progress: get_b(o, "return_progress")?.unwrap_or(false),
        include_usage: o
            .get("stream_options")
            .and_then(|s| s.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        cache_prompt: get_b(o, "cache_prompt")?.unwrap_or(true),
        cache_key: parse_cache_key(o.get("cache_key"))?,
        reasoning_budget,
        reasoning_loop: get_b(o, "reasoning_loop")?.unwrap_or(false),
        think_entry: ThinkEntry::Closed,
        think,
        think_split: None,
        logprobs: None,
        constraint,
        unheld,
        logit_bias,
        script,
    };
    Ok(p)
}

/// Maximum length of a session `cache_key` in bytes.
const CACHE_KEY_MAX: usize = 128;

/// Validates an optional `cache_key` field: absent or `null` is `None`;
/// otherwise a string of 1 to 128 ASCII bytes from `[A-Za-z0-9_-]`.
fn parse_cache_key(v: Option<&Value>) -> Result<Option<String>, ApiError> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => validate_cache_key(s).map(|()| Some(s.clone())),
        Some(other) => Err(wrong_type("cache_key", "a string", other)),
    }
}

/// Validates a required `cache_key` string: 1 to 128 ASCII bytes from
/// `[A-Za-z0-9_-]`, else a 400 naming `cache_key`.
fn validate_cache_key(s: &str) -> Result<(), ApiError> {
    if (1..=CACHE_KEY_MAX).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Ok(())
    } else {
        Err(invalid(format!(
            "cache_key must be 1 to {CACHE_KEY_MAX} bytes of [A-Za-z0-9_-]"
        ))
        .at("cache_key"))
    }
}

/// OpenAI's `logit_bias`: an object from token ids (decimal strings) to
/// numbers in `-100..=100`, each added to its id's logit before every pick,
/// on greedy, sampled and structured requests alike. Absent, `null`, `{}`
/// and `[]` change nothing, and a zero bias is dropped. llama-server's other
/// forms (an array of pairs, `false` or a token's text), a key that is not an
/// id below `n_vocab`, a value out of range and one id named twice (`"7"`
/// and `"07"`, or `"7"` twice, which [`gen_body`] finds) are 400s naming the
/// field.
fn logit_bias(o: &Map<String, Value>, n_vocab: usize) -> Result<Vec<(u32, f32)>, ApiError> {
    let m = match o.get("logit_bias") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(a)) if a.is_empty() => return Ok(Vec::new()),
        Some(Value::Object(m)) => m,
        Some(v) => {
            return Err(invalid(format!(
                "logit_bias must be an object of token ids to numbers in -100..=100, not {v}"
            ))
            .at("logit_bias"));
        }
    };
    let mut bias = std::collections::BTreeMap::new();
    for (k, v) in m {
        let id = k
            .parse::<u32>()
            .ok()
            .filter(|&id| {
                k.bytes().all(|c| c.is_ascii_digit())
                    && usize::try_from(id).is_ok_and(|i| i < n_vocab)
            })
            .ok_or_else(|| {
                invalid(format!(
                    "logit_bias key {k:?} is not a token id below the vocabulary's {n_vocab}"
                ))
                .at("logit_bias")
            })?;
        let b = v
            .as_f64()
            .filter(|b| (-100.0..=100.0).contains(b))
            .ok_or_else(|| {
                invalid(format!(
                    "logit_bias[{k:?}] must be a number in -100..=100, not {v}"
                ))
                .at("logit_bias")
            })?;
        if bias.insert(id, b as f32).is_some() {
            return Err(invalid(format!("logit_bias names token id {id} twice")).at("logit_bias"));
        }
    }
    Ok(bias.into_iter().filter(|&(_, b)| b != 0.0).collect())
}

/// Whether the reply is one program's from the think span's own close (a
/// forced call), so the parser's span ends only there and a call opener
/// inside it is reasoning; a watched call (`tool_choice: auto`) keeps the
/// parser's own end rule, which a call opener may end (Qwen3-Coder's).
fn follows_reasoning(p: &GenParams) -> bool {
    p.constraint
        .as_ref()
        .is_some_and(constrain::Constraint::forced)
}

/// What a structured-output request that starts its program at once leaves
/// out: `ignore_eos` would ban the id its program ends on, and a think budget
/// would force a close that competes with the program for the span's end: a
/// JSON document closes an open span itself, and a forced tool call starts at
/// the model's own close.
fn program_ends_itself(ignore_eos: bool, budget: Option<usize>) -> Result<(), ApiError> {
    let (field, why) = if ignore_eos {
        (
            "ignore_eos",
            "ignore_eos is not supported with structured output: its program ends on an \
             end-of-generation id",
        )
    } else if budget.is_some() {
        (
            "reasoning_budget",
            "reasoning_budget is not supported with structured output: a JSON response closes \
             an open think span itself, and a forced tool call starts at the model's own close",
        )
    } else {
        return Ok(());
    };
    Err(invalid(why).at(field))
}

/// Per-request output-language script filter (`output_lang`,
/// `output_lang_bias`, `output_lang_scope`, `output_lang_gloss`), inheriting `state.script_filter`
/// when `output_lang` is absent and explicitly disabling it on `null`, `false`,
/// `""`, `"off"`, or `"none"`.
fn script_filter(
    state: &State,
    o: &Map<String, Value>,
) -> Result<Option<script::ActiveScript>, ApiError> {
    let scripts = match o.get("output_lang") {
        None => state.script_filter.map(|f| f.scripts),
        Some(Value::Null | Value::Bool(false)) => None,
        Some(Value::String(s)) => {
            script::ScriptSet::parse_opt(s).map_err(|e| invalid(e).at("output_lang"))?
        }
        Some(v) => {
            return Err(invalid(format!(
                "output_lang must be a language string (e.g. \"ko\", \"off\") or false/null, \
                 not {v}"
            ))
            .at("output_lang"));
        }
    };
    let req_bias = match o.get("output_lang_bias") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(script::Strength::parse(s).map_err(|e| invalid(e).at("output_lang_bias"))?)
        }
        Some(Value::Number(n)) => {
            let v = n.as_f64().map(|x| x as f32).ok_or_else(|| {
                invalid(format!("output_lang_bias is not a number: {n}")).at("output_lang_bias")
            })?;
            Some(script::Strength::soft(v).map_err(|e| invalid(e).at("output_lang_bias"))?)
        }
        Some(v) => {
            return Err(invalid(format!(
                "output_lang_bias must be \"hard\" or a finite negative number, not {v}"
            ))
            .at("output_lang_bias"));
        }
    };
    let req_scope = match o.get("output_lang_scope") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(script::Scope::parse(s).map_err(|e| invalid(e).at("output_lang_scope"))?)
        }
        Some(v) => {
            return Err(invalid(format!(
                "output_lang_scope must be \"answer\" or \"all\", not {v}"
            ))
            .at("output_lang_scope"));
        }
    };
    let req_gloss = match o.get("output_lang_gloss") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => {
            return Err(
                invalid(format!("output_lang_gloss must be true or false, not {v}"))
                    .at("output_lang_gloss"),
            );
        }
    };
    let Some(scripts) = scripts else {
        if req_bias.is_some() {
            return Err(invalid(
                "output_lang_bias requires output_lang to be active (set output_lang or start the \
                 server with --output-lang)",
            )
            .at("output_lang_bias"));
        }
        if req_scope.is_some() {
            return Err(invalid(
                "output_lang_scope requires output_lang to be active (set output_lang or start \
                 the server with --output-lang)",
            )
            .at("output_lang_scope"));
        }
        if req_gloss.is_some() {
            return Err(invalid(
                "output_lang_gloss requires output_lang to be active (set output_lang or start \
                 the server with --output-lang)",
            )
            .at("output_lang_gloss"));
        }
        return Ok(None);
    };
    let default = state.script_filter;
    let strength = req_bias.unwrap_or_else(|| default.map_or_default(|f| f.strength));
    let scope = req_scope.unwrap_or_else(|| default.map_or_default(|f| f.scope));
    let gloss = req_gloss.unwrap_or_else(|| default.is_none_or(|f| f.gloss));
    let compiled = state.script_cache.get(&*state.tok, scripts);
    Ok(Some(script::ActiveScript {
        compiled,
        strength,
        scope,
        gloss,
    }))
}

/// `reasoning_budget`: absent or `null` unrestricted, `-1` unrestricted
/// (llama-server's spelling), an integer `N >= 0` the think span's budget in
/// generated ids, any other integer a 400 naming it, a non-integer a 400
/// naming its type. An integer-valued float (`8.0`) passes, as every integer
/// field's does.
fn reasoning_budget(o: &Map<String, Value>) -> Result<Option<usize>, ApiError> {
    let Some(v) = o.get("reasoning_budget").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let n = match v {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64().and_then(|f| {
                (f.fract() == 0.0 && f >= 0.0 && f <= i64::MAX as f64).then_some(f as i64)
            })
        }),
        _ => None,
    };
    match n {
        Some(-1) => Ok(None),
        Some(n) if n >= 0 => Ok(Some(usize::try_from(n).unwrap_or(usize::MAX))),
        Some(n) => Err(invalid(format!(
            "reasoning_budget {n} is not -1 (unrestricted) or an integer >= 0"
        ))
        .at("reasoning_budget")),
        None => Err(invalid(format!(
            "reasoning_budget must be an integer, not {}",
            json_type(v)
        ))
        .at("reasoning_budget")),
    }
}

/// A JSON value's type, for a field's refusal naming what it got.
use ::embed::request::json_type;

/// The think-span budget and the loop guard live only where a span can open,
/// `p.think`'s span ([`span_tags`]): a prompt that ends with the start tag
/// starts the model inside it, one that ends with the closed span (the
/// template with thinking off) has no reasoning to cap or guard, so both are
/// silently ignored there — llama-server ignores `--reasoning-budget` when
/// thinking is already off by other means — and one that ends with neither
/// leaves the span to the model, where the budget starts counting and the
/// guard starts reading at the start tag, as llama-server's sampler does. The
/// entry lands in `p` for the generation's tracker whatever the budget: the
/// ids before a model-opened span spend nothing, and its close ids are not
/// forced until the span opens.
fn gate_think_span(p: &mut GenParams, prompt: &str) {
    p.think_entry = ThinkEntry::of_prompt_with(prompt, p.think);
    if p.think_entry == ThinkEntry::Closed {
        p.reasoning_budget = None;
        p.reasoning_loop = false;
    }
}

/// llama-server's `generation_settings`, with the values this server applies.
/// Knobs it does not implement are reported at their neutral setting.
/// Its f32 values are widened to f64 before JSON serialization. The samplers beyond top-k,
/// top-p, min-p and the penalties are reported as the request set them, DRY at its off value
/// (`dry_multiplier` 0) when a window of 0, mirostat or a multiplier of 0 turned it off.
fn generation_settings(state: &State, p: &GenParams) -> Value {
    let x = &p.sampling.extras;
    let order: Vec<&str> = match &x.order {
        Some(stages) => stages.iter().map(|s| s.name()).collect(),
        None => SAMPLERS.to_vec(),
    };
    let logit_bias: Vec<Value> = p
        .logit_bias
        .iter()
        .map(|&(token, bias)| json!({"bias": f64::from(bias), "token": token}))
        .collect();
    let mut v = json!({
        "n_ctx": state.info.ctx_max,
        "n_predict": p.n_predict,
        "model": state.alias,
        "seed": p.sampling.seed,
        "temperature": f64::from(p.sampling.temperature),
        "dynatemp_range": f64::from(x.dynatemp_range),
        "dynatemp_exponent": f64::from(x.dynatemp_exponent),
        "top_k": p.sampling.top_k,
        "top_p": f64::from(p.sampling.top_p),
        "min_p": f64::from(p.sampling.min_p),
        "tfs_z": 1.0,
        "typical_p": f64::from(x.typical_p),
        "repeat_last_n": p.sampling.repeat_last_n,
        "repeat_penalty": f64::from(p.sampling.repeat_penalty),
        "presence_penalty": f64::from(p.sampling.presence_penalty),
        "frequency_penalty": f64::from(p.sampling.frequency_penalty),
        "penalty_prompt_tokens": [],
        "use_penalty_prompt_tokens": false,
        "mirostat": x.mirostat as u8,
        "mirostat_tau": f64::from(x.mirostat_tau),
        "mirostat_eta": f64::from(x.mirostat_eta),
        "penalize_nl": x.penalty_exempt.is_none(),
        "stop": p.stop,
        "max_tokens": p.n_predict,
        "n_keep": 0,
        "n_discard": 0,
        "ignore_eos": p.ignore_eos,
        "stream": p.stream,
        "logit_bias": logit_bias,
        "n_probs": p.logprobs.as_ref().map_or(0, logprobs::Ask::asked),
        "min_keep": 0,
        "grammar": "",
        "samplers": order,
    });
    // One `json!` over every key passes the macro's recursion limit.
    let dry = x.dry.as_ref();
    let breakers: Vec<&str> = match &p.sampling.dry_breakers {
        Some(b) => b.iter().map(String::as_str).collect(),
        None => sampling::DEFAULT_BREAKERS.to_vec(),
    };
    for (k, value) in [
        ("top_n_sigma", json!(f64::from(x.top_n_sigma))),
        ("xtc_probability", json!(f64::from(x.xtc_probability))),
        ("xtc_threshold", json!(f64::from(x.xtc_threshold))),
        (
            "dry_multiplier",
            json!(dry.map_or(0.0, |d| f64::from(d.multiplier))),
        ),
        ("dry_base", json!(dry.map_or(1.75, |d| f64::from(d.base)))),
        (
            "dry_allowed_length",
            json!(dry.map_or(2, |d| d.allowed_length)),
        ),
        (
            "dry_penalty_last_n",
            json!(dry.map_or(64, |d| d.penalty_last_n)),
        ),
        ("dry_sequence_breakers", json!(breakers)),
    ] {
        v[k] = value;
    }
    v
}

/// The settings a request with an empty body would get (seed shown as llama-server's default).
fn default_params(state: &State) -> GenParams {
    GenParams {
        n_predict: -1,
        sampling: state.sampling.params().clone(),
        stop: Vec::new(),
        ignore_eos: false,
        stream: false,
        timings_per_token: false,
        return_progress: false,
        include_usage: false,
        cache_prompt: true,
        cache_key: None,
        reasoning_budget: None,
        reasoning_loop: false,
        think_entry: ThinkEntry::Closed,
        think: state.think,
        think_split: None,
        logprobs: None,
        constraint: None,
        unheld: None,
        logit_bias: Vec::new(),
        script: None,
    }
}

// ---------------------------------------------------------------- read-only endpoints

fn health(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    if let Some(reason) = state.fatal() {
        return send_json(w, req, 503, &fatal_health(&reason));
    }
    let idle = relock(&state.shared.board).free();
    let v = json!({
        "status": if idle == 0 { "no slot available" } else { "ok" },
        "slots_idle": idle,
        "slots_processing": state.parallel - idle,
    });
    let status = if idle == 0 && req.has_query("fail_on_no_slot") {
        503
    } else {
        200
    };
    send_json(w, req, status, &v)
}

/// The engine's model, then the side model when the server holds one.
fn models(state: &State) -> Value {
    let mut models = vec![Listed {
        id: &state.alias,
        meta: json!({ "n_vocab": state.info.n_vocab, "n_ctx_train": state.info.ctx_max }),
        max_model_len: Some(state.info.ctx_max),
    }];
    if let Some(side) = &state.side {
        models.push(Listed {
            id: &side.name,
            meta: json!({ "n_ctx": side.ctx, "n_embd": side.width(), "prompt_names": side.prompts.keys().collect::<Vec<_>>() }),
            max_model_len: Some(side.ctx),
        });
    }
    crate::models::listing(models, state.start_unix)
}

/// Ollama's `POST /api/show` of a model [`models`] lists, named by `model` (or Ollama's older
/// `name`); another name is the lookup's 404. The engine's model answers its chat template,
/// what the file states of its format, architecture and quant, the served context as
/// `<arch>.context_length`, and its `capabilities`: `completion`, `tools` when the template
/// teaches a tool-call markup the server parses, `vision` with an image input. The side model
/// answers `embedding` alone.
fn show(state: &State, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let field = |k| b.get(k).filter(|v| !v.is_null());
    let id = match field("model").or_else(|| field("name")) {
        Some(Value::String(s)) => s,
        Some(v) => return Err(wrong_type("model", "a string", v)),
        None => return Err(invalid("model is required: a name /api/tags lists")),
    };
    let entry = crate::models::lookup(&models(state), id).map_err(not_found)?;
    if entry["id"] != state.alias.as_str() {
        return Ok(json!({ "details": {}, "model_info": {}, "capabilities": ["embedding"] }));
    }
    let file = &state.engine_props["model"];
    let (mut details, mut info) = (Map::new(), Map::new());
    put(&mut details, "format", file["format"].as_str());
    put(&mut details, "quantization_level", file["quant"].as_str());
    if let Some(arch) = file["arch"].as_str() {
        details.insert("family".into(), json!(arch));
        details.insert("families".into(), json!([arch]));
        info.insert(gguf::GENERAL_ARCHITECTURE.into(), json!(arch));
        info.insert(format!("{arch}.context_length"), json!(state.info.ctx_max));
    }
    let mut capabilities = vec!["completion"];
    if state.caps.tools() {
        capabilities.push("tools");
    }
    if state.takes_media() {
        capabilities.push("vision");
    }
    Ok(json!({
        "template": state.template.source(),
        "details": details,
        "model_info": info,
        "capabilities": capabilities,
    }))
}

fn props(state: &State) -> Value {
    let mut props = json!({
        "system_prompt": "",
        "model_alias": state.alias,
        "model_path": state.model_path,
        "model_name": state.alias,
        "default_generation_settings": generation_settings(state, &default_params(state)),
        "sampling_defaults": state.sampling.props(),
        "total_slots": state.parallel,
        "chat_template": state.template.source(),
        "thinking_off": state.thinking_off.word(),
        "thinking_off_with_tools": thinking_off_with_tools(state.tool_format),
        "chat_template_caps": state.caps.props(),
        "bos_token": state.info.bos_text,
        "eos_token": state.info.eos_text,
        "modalities": {
            "vision": state.takes_media(),
            "audio": false,
            "video": state.takes_video(),
        },
        "n_ctx": state.info.ctx_max,
        "cache_release": 1,
        "routes": systemone::ROUTES,
        "build_info": format!("bloomery-serve {VERSION}"),
        "engine": state.engine_props,
    });
    if let Some(side) = &state.side {
        props["embedding_model"] = json!({ "alias": side.name, "path": side.path });
    }
    // Declared where a request's `reasoning_budget` caps a think span, and left out where the
    // field is refused or the template has no span to cap: a client reads the one key and value.
    if declares_reasoning_budget(state) {
        props["reasoning_budget"] = json!("request");
    }
    if let Some(f) = state.script_filter {
        let bias = match f.strength {
            script::Strength::Hard => json!("hard"),
            script::Strength::Soft(b) => json!(f64::from(b)),
        };
        props["output_lang"] = json!({
            "lang": f.scripts.describe(),
            "bias": bias,
            "scope": f.scope.as_str(),
            "gloss": f.gloss,
        });
    }
    props
}

/// The commit this build names, set by `build.rs`. `--version` reads it too.
pub const COMMIT: &str = env!("BLOOMERY_SERVE_COMMIT");

/// `engine.version`: the crate version and [`COMMIT`].
pub const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("BLOOMERY_SERVE_COMMIT"),
    ")"
);

/// Inserts `key` when `v` is `Some`: an unknown is left out, never guessed.
fn put<T: Into<Value>>(o: &mut Map<String, Value>, key: &str, v: Option<T>) {
    if let Some(v) = v {
        o.insert(key.to_owned(), v.into());
    }
}

/// The process's argv as `/props`' `engine.args` gives it: verbatim but for
/// the token after `--api-key` — the key itself, which no answer may carry —
/// replaced by `<redacted>`. The seats take the two-token spelling (a flag,
/// its value), so that is the one replaced; `--api-key-file`'s token names a
/// file, not a key, and stays.
fn argv_redacted(args: impl Iterator<Item = String>) -> Vec<String> {
    let mut redact = false;
    args.map(|a| {
        let out = if redact {
            "<redacted>".to_owned()
        } else {
            a.clone()
        };
        redact = a == "--api-key";
        out
    })
    .collect()
}

/// `/props`' `engine` object in toktape's shape: the server's own `name`,
/// `version` (with the engine's note), `args` (this process's argv, verbatim
/// but for the key [`argv_redacted`] holds back) and `server_pid`, and the
/// model, placement, draft and verified context the engine reports.
pub(crate) fn engine_object(p: &EngineProps) -> Value {
    let mut o = Map::new();
    o.insert("name".into(), json!("bloomery"));
    let version = match &p.version_note {
        Some(note) => format!("{VERSION} {note}"),
        None => VERSION.to_owned(),
    };
    o.insert("version".into(), Value::String(version));
    let args = argv_redacted(std::env::args_os().map(|a| a.to_string_lossy().into_owned()))
        .into_iter()
        .map(Value::String)
        .collect();
    o.insert("args".into(), Value::Array(args));
    put(&mut o, "model", p.model.as_ref().map(model_object));
    put(
        &mut o,
        "placement",
        p.placement.as_ref().map(placement_object),
    );
    put(
        &mut o,
        "draft",
        p.draft.as_ref().map(|d| draft_object(d, p.draft_sampled)),
    );
    put(&mut o, "ctx_verified", p.ctx_verified);
    put(&mut o, "autotune", p.autotune.as_ref().map(autotune_object));
    o.insert("server_pid".into(), json!(std::process::id()));
    Value::Object(o)
}

fn autotune_object(a: &AutotuneProps) -> Value {
    let picks: Vec<Value> = a
        .picks
        .iter()
        .map(|p| {
            json!({
                "kernel": p.kernel,
                "signature": p.signature,
                "way": p.way,
                "from": p.from,
                "rule_ns": p.rule_ns,
                "way_ns": p.way_ns,
            })
        })
        .collect();
    json!({ "mode": a.mode, "ms": a.ms, "picks": picks })
}

fn model_object(m: &ModelProps) -> Value {
    let mut o = Map::new();
    put(&mut o, "format", m.format.clone());
    put(&mut o, "arch", m.arch.clone());
    put(&mut o, "quant", m.quant.clone());
    put(&mut o, "bytes", m.bytes);
    put(&mut o, "files", m.files);
    put(&mut o, "n_layers", m.n_layers);
    put(&mut o, "n_experts", m.n_experts);
    put(&mut o, "n_experts_used", m.n_experts_used);
    put(&mut o, "ctx_train", m.ctx_train);
    put(&mut o, "trust", m.trust.clone());
    Value::Object(o)
}

/// Each device's `bytes` is the sum of its classes, here and nowhere else.
fn placement_object(p: &PlacementProps) -> Value {
    let devices = p
        .devices
        .iter()
        .map(|d| {
            let mut o = Map::new();
            o.insert("device".into(), Value::String(d.device.clone()));
            let bytes = d
                .class_bytes
                .values()
                .fold(0u64, |sum, &b| sum.saturating_add(b));
            o.insert("bytes".into(), json!(bytes));
            let classes = d
                .class_bytes
                .iter()
                .map(|(k, &b)| (k.clone(), json!(b)))
                .collect();
            o.insert("classes".into(), Value::Object(classes));
            put(&mut o, "layers", d.layers.clone());
            Value::Object(o)
        })
        .collect();
    let mut o = Map::new();
    o.insert("devices".into(), Value::Array(devices));
    put(&mut o, "vram_kv_bytes", p.vram_kv_bytes);
    Value::Object(o)
}

/// `engine.draft`: the drafter's props and, where the engine says, `sampled`
/// ([`EngineProps::draft_sampled`]).
fn draft_object(d: &DraftProps, sampled: Option<bool>) -> Value {
    let mut o = Map::new();
    o.insert("model".into(), Value::String(d.model.clone()));
    put(&mut o, "n_max", d.n_max);
    put(&mut o, "kind", d.kind.clone());
    put(&mut o, "path", d.path.clone());
    put(&mut o, "device", d.device.clone());
    put(&mut o, "sampled", sampled);
    Value::Object(o)
}

fn slots(state: &State) -> Value {
    let turns = relock(&state.shared.turns).clone();
    let b = relock(&state.shared.board);
    let list = b
        .slots()
        .iter()
        .enumerate()
        .map(|(id, slot)| {
            let busy = slot.state != Use::Free;
            let s = &slot.view;
            // llama-server's count of tokens left: only a bounded request that is running has one.
            let n_remain = if busy && s.n_predict >= 0 {
                let done = i64::try_from(s.n_decoded).unwrap_or(i64::MAX);
                s.n_predict.saturating_sub(done).max(0)
            } else {
                -1
            };
            let mut v = match &s.settings {
                Value::Object(_) => s.settings.clone(),
                _ => generation_settings(state, &default_params(state)),
            };
            if let Value::Object(m) = &mut v {
                m.insert("id".into(), json!(id));
                m.insert("id_task".into(), json!(s.id_task));
                m.insert("task_id".into(), json!(s.id_task));
                m.insert("state".into(), json!(i32::from(busy)));
                m.insert("is_processing".into(), json!(busy));
                m.insert("n_past".into(), json!(s.n_past));
                if let Some(why) = s.draft_why {
                    // The engine's draft is off for what the slot holds (ours): until a request
                    // that starts at position 0, and on in every state a save writes from it.
                    m.insert("draft".into(), json!("off"));
                    m.insert("draft_why".into(), json!(why));
                }
                if let Some(t) = turns.as_ref().and_then(|t| t.get(id)) {
                    m.insert("turn".into(), json!(t.as_str()));
                }
                m.insert("prompt".into(), s.prompt.clone());
                m.insert(
                    "next_token".into(),
                    json!({
                        "has_next_token": busy,
                        "n_remain": n_remain,
                        "n_decoded": s.n_decoded,
                        "stopped_eos": s.stopped_eos,
                        "stopped_word": s.stopped_word,
                        "stopped_limit": s.stopped_limit,
                        "stopping_word": s.stopping_word,
                    }),
                );
            }
            v
        })
        .collect();
    Value::Array(list)
}

fn metrics(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let (busy, deferred, n_past) = {
        let b = relock(&state.shared.board);
        (state.parallel - b.free(), b.waiting(), b.n_past())
    };
    let room = state.room();
    let kv_ratio = if room > 0 {
        n_past as f64 / room as f64
    } else {
        0.0
    };
    let turns = relock(&state.shared.turns).is_some();
    let text = {
        let s = relock(&state.shared.stats);
        let per_decode = if s.n_decode_total > 0 {
            s.n_busy_slots_total as f64 / s.n_decode_total as f64
        } else {
            0.0
        };
        let rows: [(&str, &str, &str, String); 33] = [
            (
                "counter",
                "prompt_tokens_total",
                "Number of prompt tokens processed, excluding cached tokens",
                s.n_prompt_total.to_string(),
            ),
            (
                "counter",
                "prompt_tokens_cached_total",
                "Number of prompt tokens reused from the cache",
                s.n_prompt_cached_total.to_string(),
            ),
            (
                "counter",
                "prompt_seconds_total",
                "Prompt process time",
                (s.t_prompt_ms_total / 1e3).to_string(),
            ),
            (
                "counter",
                "prompt_cache_seconds_total",
                "Prompt cache time before the prompts (the requests' cache_ms: a slot state saved, \
                 a cached state put back, the cut); bloomery's own, llama-server has no such counter",
                (s.t_cache_ms_total / 1e3).to_string(),
            ),
            (
                "counter",
                "tokens_predicted_total",
                "Number of generation tokens processed.",
                s.n_predicted_total.to_string(),
            ),
            (
                "counter",
                "tokens_predicted_seconds_total",
                "Predict process time",
                (s.t_predicted_ms_total / 1e3).to_string(),
            ),
            (
                "counter",
                "n_decode_total",
                "Total number of llama_decode() calls",
                s.n_decode_total.to_string(),
            ),
            (
                "counter",
                "card_wait_seconds_total",
                "Time the engine waited for the card's work, every call's; bloomery's own",
                s.waits.card.as_secs_f64().to_string(),
            ),
            (
                "counter",
                "ple_wait_seconds_total",
                "Time the engine waited for PLE table rows read from storage, every call's; \
                 bloomery's own",
                s.waits.ple.as_secs_f64().to_string(),
            ),
            (
                "counter",
                "n_tokens_max",
                "Largest observed sequence length (prompt + generation)",
                s.n_tokens_max.to_string(),
            ),
            (
                "counter",
                "spec_decode_num_draft_tokens_total",
                "Speculative: Total draft tokens generated",
                s.n_draft_total.to_string(),
            ),
            (
                "counter",
                "spec_decode_num_accepted_tokens_total",
                "Speculative: Total draft tokens accepted by the target model",
                s.n_draft_accepted_total.to_string(),
            ),
            (
                "counter",
                "spec_decode_num_drafts_total",
                "Speculative: Total speculative decoding verification steps",
                s.n_draft_passes_total.to_string(),
            ),
            (
                "gauge",
                "n_busy_slots_per_decode",
                "Average number of busy slots per llama_decode() call",
                per_decode.to_string(),
            ),
            (
                "gauge",
                "prompt_tokens_seconds",
                "Average prompt throughput in tokens/s.",
                s.prompt_rate().to_string(),
            ),
            (
                "gauge",
                "predicted_tokens_seconds",
                "Average generation throughput in tokens/s.",
                s.decode_rate().to_string(),
            ),
            (
                "gauge",
                "kv_cache_usage_ratio",
                "KV-cache usage. 1 means 100 percent usage.",
                kv_ratio.to_string(),
            ),
            (
                "gauge",
                "kv_cache_tokens",
                "KV-cache tokens.",
                n_past.to_string(),
            ),
            (
                "gauge",
                "requests_processing",
                "Number of request processing.",
                busy.to_string(),
            ),
            (
                "counter",
                "requests_cancelled_before_prompt_total",
                "Requests cancelled before their prompt started",
                s.n_cancelled_before_prompt_total.to_string(),
            ),
            (
                "gauge",
                "requests_deferred",
                "Number of request deferred.",
                deferred.to_string(),
            ),
            (
                "gauge",
                "cache_ttl_seconds",
                "How long cached state may idle before it is dropped (0: never); bloomery's own",
                s.cache_ttl_s.to_string(),
            ),
            (
                "counter",
                "prompt_cache_expired_total",
                "Prompt-cache states dropped for idling past the cache time to live; bloomery's own",
                s.n_cache_expired_total.to_string(),
            ),
            (
                "counter",
                "prompt_cache_snapshots_skipped_total",
                "States of finished requests the cache did not copy, because it restores all but \
                 a short tail of them (BLOOMERY_CACHE_TAIL); bloomery's own",
                s.n_snapshots_skipped_total.to_string(),
            ),
            (
                "counter",
                "slot_sequences_expired_total",
                "Sequences a free slot held, dropped for idling past the cache time to live; \
                 bloomery's own",
                s.n_seq_expired_total.to_string(),
            ),
            (
                "gauge",
                "prompt_cache_bytes",
                "Host bytes the prompt cache's states hold, as GET /cache lists them; bloomery's own",
                s.cache.used_bytes.to_string(),
            ),
            (
                "gauge",
                "prompt_cache_entries",
                "States the prompt cache holds, as GET /cache lists them; bloomery's own",
                s.cache.entries.len().to_string(),
            ),
            (
                "gauge",
                "prompt_cache_limit_bytes",
                "Host bytes the prompt cache may hold, --cache-ram (0: it is off); bloomery's own",
                s.cache.limit_bytes.to_string(),
            ),
            (
                "counter",
                "cache_releases_total",
                "POST /cache/release requests served; bloomery's own",
                s.n_cache_releases_total.to_string(),
            ),
            (
                "counter",
                "prompt_cache_released_states_total",
                "Prompt-cache states dropped by POST /cache/release; bloomery's own",
                s.n_cache_released_states_total.to_string(),
            ),
            (
                "counter",
                "prompt_cache_released_bytes_total",
                "Host bytes freed from the prompt cache by POST /cache/release; bloomery's own",
                s.n_cache_released_bytes_total.to_string(),
            ),
            (
                "counter",
                "slot_sequences_released_total",
                "Slot sequences erased by POST /cache/release (immediate and deferred); bloomery's own",
                s.n_slot_released_total.to_string(),
            ),
            (
                "counter",
                "slot_positions_released_total",
                "Slot positions erased by POST /cache/release (immediate and deferred); bloomery's own",
                s.n_slot_positions_released_total.to_string(),
            ),
        ];
        let swap: [(&str, &str, &str, String); 7] = [
            (
                "counter",
                "swaps_total",
                "Slots that take the engine in turns: switches that moved a state",
                s.n_swaps_total.to_string(),
            ),
            (
                "counter",
                "swap_seconds_total",
                "Slots that take the engine in turns: time spent parking and putting back states",
                (s.t_swap_ms_total / 1e3).to_string(),
            ),
            (
                "counter",
                "swap_refusals_total",
                "Requests refused because the running request's state could not be parked",
                s.n_swap_refused_total.to_string(),
            ),
            (
                "counter",
                "swap_reprefill_tokens_total",
                "Positions a parked request's turn fed again (an engine that cannot snapshot)",
                s.n_reprefill_total.to_string(),
            ),
            (
                "counter",
                "swap_reprefill_seconds_total",
                "Time spent feeding parked requests' positions again",
                (s.t_reprefill_ms_total / 1e3).to_string(),
            ),
            (
                "gauge",
                "swap_parked_bytes",
                "Bytes of the parked states",
                s.parked_bytes.to_string(),
            ),
            (
                "gauge",
                "swap_park_budget_bytes",
                "The most bytes the parked states may hold (0: the engine parks ids, no state)",
                s.park_budget.to_string(),
            ),
        ];
        let held = state.images.stats();
        let images: [(&str, &str, &str, String); 4] = [
            (
                "counter",
                "prepared_image_hits_total",
                "Request images served from the prepared-image cache, without a decode or a prepare",
                held.hits.to_string(),
            ),
            (
                "counter",
                "prepared_image_misses_total",
                "Request images the prepared-image cache did not hold: decoded and prepared",
                held.misses.to_string(),
            ),
            (
                "gauge",
                "prepared_image_bytes",
                "Bytes the prepared-image cache retains",
                held.bytes.to_string(),
            ),
            (
                "gauge",
                "prepared_images",
                "Images the prepared-image cache retains",
                held.entries.to_string(),
            ),
        ];
        let vision = state.media.is_some();
        let mut out = String::new();
        for (kind, name, help, value) in rows
            .into_iter()
            .chain(swap.into_iter().filter(|_| turns))
            .chain(images.into_iter().filter(|_| vision))
        {
            out.push_str(&format!(
                "# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {value}\n"
            ));
        }
        labelled_metrics(&mut out, &s, &state.engine_props);
        out
    };
    http::respond(
        w,
        req,
        200,
        "text/plain; version=0.0.4",
        &[("Process-Start-Time-Unix", state.start_unix.to_string())],
        text.as_bytes(),
    )?;
    Ok(true)
}

/// `/metrics`' counters split by a label, bloomery's own: the decode rounds
/// by width (their time and the engine's waits inside
/// them), and the draft's counts by depth and source (the drafter's kind,
/// `/props`' `engine.draft.kind`), written to `out`. A width no round ran
/// has no row.
fn labelled_metrics(out: &mut String, s: &Stats, engine_props: &Value) {
    let source = engine_props["draft"]["kind"].as_str().unwrap_or("unknown");
    let source = source
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    let rounds: Vec<(String, &Round)> = (1..)
        .zip(&s.rounds)
        .filter(|(_, r)| r.n > 0)
        .map(|(w, r)| (format!("width=\"{w}\""), r))
        .collect();
    let by_width = |value: fn(&Round) -> String| -> Vec<(String, String)> {
        rounds.iter().map(|(l, r)| (l.clone(), value(r))).collect()
    };
    let by_depth = |value: fn(&Depth) -> u64| -> Vec<(String, String)> {
        (1..)
            .zip(&s.draft_depths)
            .map(|(d, at)| {
                (
                    format!("source=\"{source}\",depth=\"{d}\""),
                    value(at).to_string(),
                )
            })
            .collect()
    };
    let families = [
        (
            "rounds_total",
            "Decode rounds by width, the slots a round stepped or passed; bloomery's own",
            by_width(|r| r.n.to_string()),
        ),
        (
            "round_seconds_total",
            "Decode round wall time by width: the engine's calls and the server's work \
             between them; bloomery's own",
            by_width(|r| (r.ms / 1e3).to_string()),
        ),
        (
            "round_card_wait_seconds_total",
            "Time the engine waited for the card's work inside decode rounds, by width; \
             bloomery's own",
            by_width(|r| r.waits.card.as_secs_f64().to_string()),
        ),
        (
            "round_ple_wait_seconds_total",
            "Time the engine waited for PLE table rows inside decode rounds, by width; \
             bloomery's own",
            by_width(|r| r.waits.ple.as_secs_f64().to_string()),
        ),
        (
            "spec_decode_num_draft_tokens_by_depth_total",
            "Speculative: draft tokens proposed at each depth of a draft; bloomery's own",
            by_depth(|d| d.proposed),
        ),
        (
            "spec_decode_num_accepted_tokens_by_depth_total",
            "Speculative: draft tokens accepted at each depth of a draft; bloomery's own",
            by_depth(|d| d.accepted),
        ),
    ];
    for (name, help, samples) in families {
        out.push_str(&format!(
            "# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} counter\n"
        ));
        for (labels, value) in samples {
            out.push_str(&format!("llamacpp:{name}{{{labels}}} {value}\n"));
        }
    }
}

// ---------------------------------------------------------------- tokenizer endpoints

/// `/tokenize`. `content` is a string or an array of strings and token ids,
/// read as a `/completion` prompt is ([`prompt_ids`]); `add_special` gives it
/// the tokenizer's special tokens where it starts with text, as llama-server's
/// `tokenize_mixed`. An absent `content` is a 400
/// naming it (llama-server answers no tokens; an undefined input is an error
/// here), and so is any other type, `null` included.
fn tokenize(state: &State, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let add_special = get_b(b, "add_special")?.unwrap_or(false);
    let with_pieces = get_b(b, "with_pieces")?.unwrap_or(false);
    let t = &*state.tok;
    let ids = match b.get("content") {
        None => return Err(invalid("'content' is required").at("content")),
        Some(v) => prompt_ids(t, "content", v, add_special)?,
    };
    let tokens: Vec<Value> = if with_pieces {
        ids.iter()
            .map(|&id| json!({ "id": id, "piece": t.decode(&[id]) }))
            .collect()
    } else {
        ids.iter().map(|&id| json!(id)).collect()
    };
    Ok(json!({ "tokens": tokens }))
}

/// `/detokenize`: `tokens` is an array of token ids; an absent one is a 400
/// naming it.
fn detokenize(state: &State, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let ids = match b.get("tokens") {
        None => return Err(invalid("'tokens' is required").at("tokens")),
        Some(v) => token_ids(&*state.tok, v).map_err(|e| e.at("tokens"))?,
    };
    Ok(json!({ "content": state.tok.decode(&ids) }))
}

fn token_ids(tok: &dyn Tokenizer, v: &Value) -> Result<Vec<u32>, ApiError> {
    ::embed::input::token_ids(tok.n_vocab(), v).map_err(ApiError::from)
}

/// `/apply-template`: the rendered text, with its guarded token ids when requested.
/// Media placeholders stay unexpanded, as they do in the text.
fn apply_template(state: &State, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let return_ids = get_b(b, "return_prompt_ids")?.unwrap_or(false);
    let rendered = render_chat(state, b)?;
    let ids = return_ids.then(|| rendered.ids(&*state.tok));
    let mut reply = json!({ "prompt": rendered.text });
    if let Some(ids) = ids {
        reply["prompt_ids"] = json!(ids);
    }
    Ok(reply)
}

/// A chat template's render: its text, each image as the model's
/// placeholder and each clip as its text with a placeholder a group, and the
/// media in the order of their placeholders. The text is what the client sent
/// and the template wrote; `guarded` is the render the tokenizer reads when a
/// client string carried a special-token spelling ([`crate::guard`]).
struct Rendered {
    text: String,
    guarded: Option<Guarded>,
    media: Vec<Medium>,
}

impl Rendered {
    fn ids(&self, tok: &dyn Tokenizer) -> Vec<u32> {
        match &self.guarded {
            Some(guarded) => guarded.encode(tok),
            None => tok.encode(&self.text),
        }
    }
}

/// Renders the chat template for an OpenAI `messages` body. An array content
/// becomes one text, or stays the list sent where the template renders each
/// part as a block of its own ([`keeps_typed_content`]): on an engine that takes no image, its
/// text parts one block each; on one whose image input is such blocks too
/// ([`media::PartJoin::Blocks`]), the list as [`media::typed_parts`] makes it, each image the
/// block the template writes for its part. On an engine that takes images any
/// other way, the parts are flattened by the model's rule ([`media::flatten`]), each image the model's placeholder,
/// numbered by its place among the request's images, across messages
/// (`media`, in the order of the placeholders, holds them), and each clip
/// probed and planned under the context the request's text leaves
/// ([`clip_budget`]); on one that
/// takes none, its text parts joined, any other part refused by
/// name ([`content_text`]); a content that is neither a string, an array nor
/// `null` is refused too, as is a `tools` that is not an array. Nothing is
/// dropped. A `developer` message reaches the template as `system`, as
/// llama-server maps it, a tool call's string `arguments` reach a template
/// that reads them as an object parsed ([`tool_call_arguments`]), and the
/// thinking vars ([`thinking_vars`]) reach it in llama-server's order. A
/// special-token spelling in the client's text (a message, a tool call, a tool,
/// a `chat_template_kwargs` value; of an assistant message's content and
/// reasoning, which the model wrote, only a tag of the template's call markup,
/// [`ToolFormat::tags`], and one the model's program does not read,
/// [`Tokenizer::unread`]) reaches the template marked
/// ([`crate::guard`]) and is text in the prompt. How the prompt ends is [`prompt_ending`]: a
/// request for no thinking or for a JSON reply on a template that writes no generation prompt
/// ends it in the template's answer block, and a JSON reply on a template with a think span ends
/// it with the tail that template writes for no thinking, both after the guarded render.
fn render_chat(state: &State, b: &Map<String, Value>) -> Result<Rendered, ApiError> {
    let Some(Value::Array(msgs)) = b.get("messages") else {
        return Err(invalid("'messages' is required and must be an array").at("messages"));
    };
    // The media part refuses a typed placeholder by name; the guard leaves such a string to it.
    let markers: Vec<&str> = state
        .media
        .iter()
        .flat_map(|m| std::iter::once(m.image_marker()).chain(m.video_marker()))
        .collect();
    let guard = Guard::new(
        &*state.tok,
        b,
        &[
            state.template.source(),
            &state.info.bos_text,
            &state.info.eos_text,
        ],
    )
    .except(&markers)
    .keeping(&state.tool_format.tags());
    // GPT-OSS's template is the one that renders the `developer` role itself,
    // named by the `<|channel|>` marker in its source.
    let gpt_oss = state.template.source().contains("<|channel|>");
    let mut messages = Vec::with_capacity(msgs.len());
    let mut media: Vec<Medium> = Vec::new();
    let mut video = VideoCtx::new(
        state.video.clone(),
        if carries_video(msgs) {
            clip_budget(state, msgs)
        } else {
            0
        },
    );
    for (i, m) in msgs.iter().enumerate() {
        let Value::Object(m) = m else {
            return Err(invalid("each message must be an object").at("messages"));
        };
        let Some(role) = m.get("role").and_then(Value::as_str) else {
            return Err(invalid("each message needs a string 'role'").at("messages"));
        };
        // llama-server maps `developer` to `system` before the template: a
        // template without a branch for the role drops the message, and
        // OpenAI clients send one every turn. The mapped role is what the
        // content flattening and the template both see, as there the mapping
        // also runs before anything reads a role.
        let role = if role == "developer" && !gpt_oss {
            "system"
        } else {
            role
        };
        let mut flat = m.clone();
        flat.insert("role".into(), Value::String(role.to_owned()));
        // An assistant message's content is the model's own output, sent back as it came: its
        // special tokens' spellings are their tokens, but the call markup's tags and those the
        // program does not read.
        let client = role != "assistant";
        // The template that renders each part as a block of its own reads the parts as the list
        // sent ([`keeps_typed_content`]): an engine that takes no image leaves each a text part,
        // and one whose image input is such a list of blocks too ([`media::PartJoin::Blocks`])
        // leaves an image its part ([`media::typed_parts`]). Any other image input joins the
        // parts into one text, as a template that reads one text does.
        match m.get("content") {
            Some(Value::Array(parts))
                if state.typed_content
                    && state
                        .media
                        .as_ref()
                        .is_none_or(|m| m.part_join() == media::PartJoin::Blocks) =>
            {
                match &state.media {
                    None => {
                        // The same refusals as the joined text, [`content_text`].
                        content_text(parts).map_err(|e| e.at("messages"))?;
                        let typed = parts
                            .iter()
                            .map(|p| {
                                let text =
                                    p.get("text").and_then(Value::as_str).unwrap_or_default();
                                json!({"type": "text", "text": guard.text_if(client, text)})
                            })
                            .collect();
                        flat.insert("content".into(), Value::Array(typed));
                    }
                    Some(model) => {
                        let typed = media::typed_parts(role, parts, &**model, &|t| {
                            guard.text_if(client, t)
                        })
                        .map_err(|e| media_error(&e, "messages"))?;
                        media.extend(typed.media);
                        flat.insert("content".into(), Value::Array(typed.parts));
                    }
                }
            }
            Some(Value::Array(parts)) => {
                let text = match &state.media {
                    None => guard
                        .text_if(client, &content_text(parts).map_err(|e| e.at("messages"))?)
                        .into_owned(),
                    Some(model) => {
                        let first = media
                            .iter()
                            .filter(|m| matches!(m, Medium::Image(_)))
                            .count();
                        let f =
                            media::flatten_with(role, parts, &**model, first, &mut video, &|t| {
                                guard.text_if(client, t)
                            })
                            .map_err(|e| media_error(&e, "messages"))?;
                        media.extend(f.media);
                        f.text
                    }
                };
                flat.insert("content".into(), Value::String(text));
            }
            Some(Value::String(text)) => {
                if let Cow::Owned(g) = guard.text_if(client, text) {
                    flat.insert("content".into(), Value::String(g));
                }
            }
            None | Some(Value::Null) => {}
            Some(other) => {
                return Err(wrong_type(
                    &format!("messages[{i}].content"),
                    "a string or an array of parts",
                    other,
                ));
            }
        }
        if state.object_arguments {
            tool_call_arguments(i, &mut flat)?;
        }
        guard.message(role, &mut flat);
        messages.push(Value::Object(flat));
    }
    let generating = get_b(b, "add_generation_prompt")?.unwrap_or(true);
    let mut base = Map::new();
    base.insert(
        "bos_token".into(),
        Value::String(state.info.bos_text.clone()),
    );
    base.insert(
        "eos_token".into(),
        Value::String(state.info.eos_text.clone()),
    );
    match b.get("tools") {
        None | Some(Value::Null) => {}
        Some(v @ Value::Array(_)) => {
            let mut tools = v.clone();
            guard.value(&mut tools);
            base.insert("tools".into(), tools);
        }
        Some(other) => return Err(wrong_type("tools", "an array", other)),
    }
    // What `body` asks of the thinking, read into the template's variables, and whether the
    // template now reads a request for no thinking.
    let thinking = |body: &Map<String, Value>,
                    generation_prompt: bool|
     -> Result<(Map<String, Value>, bool), ApiError> {
        let mut vars = base.clone();
        vars.insert(
            "add_generation_prompt".into(),
            Value::Bool(generation_prompt),
        );
        let mut off = thinking_vars(body, &mut vars, state.thinking_off, state.effort_aliases)?;
        if state.tool_format == ToolFormat::Inkling && reasoning_budget(body)? == Some(0) {
            // A budget of 0 is the request for no thinking: the effort the client did not name is
            // the template's word for it, so the prompt is the one `"none"` makes.
            if let (ThinkingOff::OffWord(word), false) =
                (state.thinking_off, vars.contains_key("reasoning_effort"))
            {
                vars.insert("reasoning_effort".into(), Value::String(word.to_owned()));
            }
            off = true;
        }
        Ok((vars, off))
    };
    // The template's render of `messages` with `vars`: the family's preparation first, which
    // shapes the request before the template renders it (it rewrites the messages and adds the
    // variables its template reads).
    let render = |body: &Map<String, Value>,
                  mut messages: Vec<Value>,
                  mut vars: Map<String, Value>|
     -> Result<(String, Option<Guarded>), ApiError> {
        if let Some(preparation) = state.preparation {
            let mut request = ChatRequest {
                messages: &mut messages,
                body,
                vars: &mut vars,
                marker: &|value| guard.value(value),
            };
            preparation(&mut request).map_err(|e| invalid(e).at("messages"))?;
        }
        // The messages go in last: a preparation may have rewritten them.
        vars.insert("messages".into(), Value::Array(messages));
        if let Some(Value::Object(kwargs)) = body.get("chat_template_kwargs") {
            // What the kwargs put into the vars as they came is the client's text.
            for (k, v) in kwargs {
                if let Some(var) = vars.get_mut(k)
                    && var == v
                {
                    guard.value(var);
                }
            }
        }
        let marked = state.template.render(&vars).map_err(template_error)?;
        guard
            .finish(marked, &state.template, &vars)
            .map_err(guard_error)
    };
    let (vars, off) = thinking(b, generating)?;
    // What the server writes after the template's render, which holds no client string.
    let (mut text, mut guarded, appended) = match prompt_ending(state, b, off)? {
        Ending::Own => {
            let (text, guarded) = render(b, messages, vars)?;
            (text, guarded, None)
        }
        Ending::Answer(open) => {
            let (text, guarded) = render(b, messages, vars)?;
            (text, guarded, Some(open.to_owned()))
        }
        Ending::NoThinking => {
            // The conversation's own render with no generation prompt, then the tail the template
            // writes for no thinking: the render for no thinking past its own render with no
            // generation prompt. What the template writes earlier for no thinking (a system text,
            // an effort line) is not taken: only the tail is the generation prompt's.
            let off_body = asking_no_thinking(b);
            let (off_vars, _) = thinking(&off_body, true)?;
            let (generated, _) = render(&off_body, messages.clone(), off_vars.clone())?;
            let mut off_bare = off_vars;
            off_bare.insert("add_generation_prompt".into(), Value::Bool(false));
            let (off_bare, _) = render(&off_body, messages.clone(), off_bare)?;
            let tail = generated.strip_prefix(&off_bare).ok_or_else(|| ApiError {
                retry_after: false,
                param: None,
                code: 500,
                kind: "server_error",
                message: "this chat template's render for no thinking does not continue its \
                          render with no generation prompt: a JSON reply has no tail to start \
                          from"
                    .to_owned(),
            })?;
            let mut bare = vars;
            bare.insert("add_generation_prompt".into(), Value::Bool(false));
            let (text, guarded) = render(b, messages, bare)?;
            (text, guarded, Some(tail.to_owned()))
        }
    };
    if let Some(tail) = appended {
        text.push_str(&tail);
        if let Some(g) = &mut guarded {
            g.push_template_text(&tail);
        }
    }
    Ok(Rendered {
        text,
        guarded,
        media,
    })
}

/// A template that refused the request (`raise_exception`) names the client's
/// request, which is a 400; any other render error is the template's own,
/// which is a 500.
fn template_error(e: TemplateError) -> ApiError {
    match e.refusal() {
        Some(refusal) => invalid(refusal.to_owned()),
        None => ApiError {
            retry_after: false,
            param: None,
            code: 500,
            kind: "server_error",
            message: e.to_string(),
        },
    }
}

/// A template that cut a guarded text apart is the request's 400 naming it.
fn guard_error(e: GuardError) -> ApiError {
    invalid(e.to_string())
}

/// Whether a message of `msgs` carries a clip part.
fn carries_video(msgs: &[Value]) -> bool {
    msgs.iter()
        .filter_map(|m| m.get("content")?.as_array())
        .flatten()
        .any(|p| {
            matches!(
                p.get("type").and_then(Value::as_str),
                Some("input_video" | "video_url")
            )
        })
}

/// The positions of context the request's clips may take together: the engine's
/// context less the tokens of the request's text parts and the template's own
/// ([`video::clip_budget`]). The text is counted by the model's tokenizer, so a
/// long prompt leaves a short clip its due.
fn clip_budget(state: &State, msgs: &[Value]) -> usize {
    let text_tokens: usize = msgs
        .iter()
        .map(|m| match m.get("content") {
            Some(Value::String(s)) => state.tok.encode(s).len(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text")?.as_str())
                .map(|t| state.tok.encode(t).len())
                .sum(),
            _ => 0,
        })
        .sum();
    video::clip_budget(state.info.ctx_max, text_tokens)
}

/// The argument a template's probe call carries.
const PROBE_ARGUMENT: &str = "argument_needle";

/// Whether the template wants a message's content parts as the list the request sent, not as
/// one text: Inkling 2's, which writes a block for each part, and Mistral 5's, whose chunks
/// are written one after another with nothing between them (mistral-common concatenates a
/// message's text chunks; a newline joined into them would be text the reference does not
/// have). llama-server keeps the typed list for Inkling's by the same two spellings
/// (`is_inkling_template`, `common/parsers/inkling.cpp`). Mistral 5's is the one its row states
/// ([`::models::mistral5::owns_template`]): the template's text, not a marker spelling, since
/// Mistral Large 4's template holds the same `[MODEL_SETTINGS]` and `[IMG]` markers and reads
/// one text.
fn keeps_typed_content(source: &str) -> bool {
    (source.contains("<|message_user|>") && source.contains("<|content_image|>"))
        || ::models::mistral5::owns_template(source)
}

/// Whether the chat template needs a tool call's `arguments` as an object
/// rather than the JSON string the OpenAI API carries: a probe call renders
/// with its arguments as an object and as that object's JSON string, and the
/// template needs the object when the object's render shows the argument and
/// the string's does not — it fails on the string (`.items()`, a
/// `raise_exception`), drops it, or prints it as a quoted JSON string. That is
/// minja's `requires_object_arguments`; llama-server now decides by what the
/// template touches of the object (`supports_object_arguments`,
/// `common/jinja/caps.cpp`), which this engine cannot observe, and parses as
/// well for a template that takes a string and an object alike but renders an
/// object through `tojson`, which this server passes as it came.
fn needs_object_arguments(t: &ChatTemplate) -> bool {
    let object = json!({ PROBE_ARGUMENT: "print('Hello, World!')" });
    let render = |arguments: Value| {
        let mut vars = Map::new();
        vars.insert(
            "messages".into(),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {
                        "name": "probe", "arguments": arguments,
                    }},
                ]},
            ]),
        );
        vars.insert("add_generation_prompt".into(), json!(false));
        vars.insert("bos_token".into(), json!(""));
        vars.insert("eos_token".into(), json!(""));
        vars.insert(
            "tools".into(),
            json!([{"type": "function", "function": {
                "name": "probe", "parameters": {"type": "object"},
            }}]),
        );
        t.render(&vars).unwrap_or_default()
    };
    let escaped = format!("\\\"{PROBE_ARGUMENT}");
    let as_string = render(Value::String(object.to_string()));
    render(object).contains(PROBE_ARGUMENT)
        && !(as_string.contains(PROBE_ARGUMENT) && !as_string.contains(&escaped))
}

/// How a chat template answers a request for no thinking
/// (`reasoning_effort: "none"`), read from its renders once at bind
/// ([`probe_thinking_off`]), never from its name or the model's family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkingOff {
    /// `enable_thinking` changes the generation prompt: `"none"` sets it
    /// `false`, as llama-server does. With `opt_in` the template renders no
    /// thinking until it is `true` (V4.1's), so any other effort sets it
    /// `true` unless the request set it. `off_word` names a template's own
    /// no-thinking effort word (Qwen4's `"off"`) when it also refuses unknown
    /// effort words and renders that word identically to `enable_thinking: false`.
    Switch {
        opt_in: bool,
        off_word: Option<&'static str>,
    },
    /// The template has no switch but `reasoning_effort` changes the
    /// generation prompt: `"none"`, and `enable_thinking: false`, are sent as
    /// the template's lowest effort, `"low"`, the closest to no thinking it
    /// has.
    LowEffort,
    /// The template has no switch, names the effort words it takes (it
    /// refuses a word it does not know) and takes one of [`OFF_WORDS`] as its
    /// own word for no thinking (Hy4-flash's `no_think`): `"none"`, and
    /// `enable_thinking: false`, are sent as that word, and a request may name
    /// the word itself.
    OffWord(&'static str),
    /// Neither knob changes the prompt: `"none"` sets `enable_thinking`
    /// `false`, as llama-server does, and there is nothing to map it to. The generation
    /// prompt opens no think span either (a template may name the tags only to strip a
    /// history turn's reasoning), so the template has no thinking to turn off.
    Neither,
    /// Neither knob changes the prompt and the generation prompt itself leaves a think span
    /// open: the model always thinks, and a request for no thinking is a 400, not a request
    /// the template would drop.
    Fixed,
}

impl ThinkingOff {
    /// The template's own effort word for no thinking, if it names one.
    fn off_word(self) -> Option<&'static str> {
        match self {
            ThinkingOff::Switch { off_word, .. } => off_word,
            ThinkingOff::OffWord(word) => Some(word),
            ThinkingOff::LowEffort | ThinkingOff::Neither | ThinkingOff::Fixed => None,
        }
    }

    /// The word `/props`' `thinking_off` carries.
    fn word(self) -> &'static str {
        match self {
            ThinkingOff::Switch { .. } => "switch",
            ThinkingOff::LowEffort => "low_effort",
            ThinkingOff::OffWord(_) => "off_word",
            ThinkingOff::Neither => "neither",
            ThinkingOff::Fixed => "fixed",
        }
    }

    /// The line the server prints at bind when `"none"` is not what the
    /// client asked for; `None` for the two ways that keep llama-server's
    /// meaning.
    fn note(self) -> Option<&'static str> {
        match self {
            // The request's own word reaches the template, which reads it as no thinking.
            ThinkingOff::OffWord("none") => None,
            ThinkingOff::LowEffort => Some(
                "chat template: no thinking switch; reasoning_effort \"none\" and \
                 enable_thinking false are sent as \"low\"",
            ),
            ThinkingOff::OffWord("no_think") => Some(
                "chat template: no thinking switch; reasoning_effort \"none\" and \
                 enable_thinking false are sent as the template's own \"no_think\"",
            ),
            ThinkingOff::OffWord(_) => Some(
                "chat template: no thinking switch; reasoning_effort \"none\" and \
                 enable_thinking false are sent as the template's own word for no thinking",
            ),
            ThinkingOff::Fixed => Some(
                "chat template: no thinking switch and the model always thinks; \
                 reasoning_effort \"none\" and enable_thinking false are refused",
            ),
            ThinkingOff::Switch { .. } | ThinkingOff::Neither => None,
        }
    }
}

/// What `/props`' `thinking_off_with_tools` says of a request for no thinking whose output is
/// scanned for tool calls ([`parses_tools`]): `"same"` when it gets what `thinking_off` names,
/// and `"may_think"` on Inkling 2's template, where the request keeps the template's own effort-0
/// prompt (the answer block [`prompt_ending`] ends the other requests' prompts with takes
/// the slot where the model opens its call) and the model, which opens a thinking block at effort
/// 0 whatever the prompt, may think before it calls: its thinking comes back as
/// `reasoning_content`. A prompt that makes it write no thinking before a call does not exist
/// for that model: a banned thinking opener leaves it writing broken blocks, and a closed empty
/// thinking block in the prompt is followed by one it opens itself.
fn thinking_off_with_tools(format: ToolFormat) -> &'static str {
    match format {
        ToolFormat::Inkling => "may_think",
        _ => "same",
    }
}

/// The effort words a template may take as its own for no thinking
/// ([`ThinkingOff::OffWord`] or [`ThinkingOff::Switch`]'s `off_word`): OpenAI's
/// `"none"` where the template reads it as itself (Inkling 2's maps it to effort
/// 0), Hy4-flash's `"no_think"`, and Qwen4's `"off"`.
const OFF_WORDS: [&str; 3] = ["none", "no_think", "off"];

/// An effort word no template takes: a template that refuses it names the
/// words it takes ([`probe_thinking_off`]).
const PROBE_EFFORT: &str = "bloomery-probe-effort";

/// Reads the template's [`ThinkingOff`] from the generation prompt of one
/// user message `"hi"`: a template where `enable_thinking: false` and `true`
/// render differently has a [`Switch`](ThinkingOff::Switch), opt-in when
/// the prompt with no `enable_thinking` is not the `true` one; otherwise one
/// that refuses an effort word it does not know ([`PROBE_EFFORT`]) and renders
/// one of [`OFF_WORDS`] apart from no effort is
/// [`OffWord`](ThinkingOff::OffWord) of that word; otherwise one
/// where `reasoning_effort: "low"` renders differently from no effort is
/// [`LowEffort`](ThinkingOff::LowEffort); otherwise one whose generation prompt
/// (the render's text past the same conversation's render with no generation
/// prompt) ends inside an open think span is [`Fixed`](ThinkingOff::Fixed) and
/// any other [`Neither`](ThinkingOff::Neither): a source that names the span's
/// tags is not the prompt that opens it. A render that fails is the bind's
/// error, naming the probe: the answer is never guessed.
fn probe_thinking_off(t: &ChatTemplate) -> Result<ThinkingOff, TemplateError> {
    let render_with = |generation_prompt: bool, extra: Option<(&str, Value)>| {
        let mut vars = Map::new();
        vars.insert(
            "messages".into(),
            json!([{"role": "user", "content": "hi"}]),
        );
        vars.insert("add_generation_prompt".into(), json!(generation_prompt));
        vars.insert("bos_token".into(), json!(""));
        vars.insert("eos_token".into(), json!(""));
        if let Some((k, v)) = extra {
            vars.insert(k.into(), v);
        }
        t.render(&vars)
            .map_err(|e| TemplateError(format!("thinking probe: {}", e.0)))
    };
    let render = |extra: Option<(&str, Value)>| render_with(true, extra);
    let off = render(Some(("enable_thinking", json!(false))))?;
    let on = render(Some(("enable_thinking", json!(true))))?;
    if off != on {
        let opt_in = render(None)? != on;
        let off_word = if render(Some(("reasoning_effort", json!(PROBE_EFFORT)))).is_err() {
            OFF_WORDS.into_iter().find(|&word| {
                render(Some(("reasoning_effort", json!(word))))
                    .ok()
                    .as_deref()
                    == Some(off.as_str())
            })
        } else {
            None
        };
        return Ok(ThinkingOff::Switch { opt_in, off_word });
    }
    let unset = render(None)?;
    if render(Some(("reasoning_effort", json!(PROBE_EFFORT)))).is_err() {
        for word in OFF_WORDS {
            if render(Some(("reasoning_effort", json!(word)))).is_ok_and(|r| r != unset) {
                return Ok(ThinkingOff::OffWord(word));
            }
        }
    }
    let low = render(Some(("reasoning_effort", json!("low"))))?;
    if low != unset {
        return Ok(ThinkingOff::LowEffort);
    }
    let bare = render_with(false, None)?;
    let generation_prompt = unset.strip_prefix(bare.as_str()).unwrap_or(&unset);
    let leaves_span_open = ::models::ReasoningFormat::of_template(t.source()).is_some_and(|f| {
        let (open, close) = f.think();
        generation_prompt
            .rfind(open)
            .is_some_and(|at| !generation_prompt[at + open.len()..].contains(close))
    });
    Ok(if leaves_span_open {
        ThinkingOff::Fixed
    } else {
        ThinkingOff::Neither
    })
}

/// Template-specific effort aliases discovered once at bind ([`probe_effort_aliases`]): when a
/// template explicitly rejects `"max"`, `"medium"` or `"minimal"` (via `raise_exception`, e.g. Muse
/// Glimmer's `low/medium/high/xhigh` table, Qwen4's `xhigh/high/low/off`) and accepts the nearest
/// supported word (`"xhigh"` / `"high"` / `"low"`), requests using those OpenAI words are
/// translated cleanly instead of failing with 400.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EffortAliases {
    max_as: Option<&'static str>,
    medium_as: Option<&'static str>,
    minimal_as: Option<&'static str>,
}

impl EffortAliases {
    fn resolve(self, effort: &str) -> &str {
        match effort {
            "max" => self.max_as.unwrap_or("max"),
            "medium" => self.medium_as.unwrap_or("medium"),
            "minimal" => self.minimal_as.unwrap_or("minimal"),
            other => other,
        }
    }

    fn note(self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(to) = self.max_as {
            parts.push(format!("reasoning_effort \"max\" is sent as \"{to}\""));
        }
        if let Some(to) = self.medium_as {
            parts.push(format!("reasoning_effort \"medium\" is sent as \"{to}\""));
        }
        if let Some(to) = self.minimal_as {
            parts.push(format!("reasoning_effort \"minimal\" is sent as \"{to}\""));
        }
        (!parts.is_empty()).then(|| format!("chat template: {}", parts.join("; ")))
    }
}

fn probe_effort_aliases(t: &ChatTemplate) -> EffortAliases {
    let render = |effort: Option<&str>| {
        let mut vars = Map::new();
        vars.insert(
            "messages".into(),
            json!([{"role": "user", "content": "hi"}]),
        );
        vars.insert("add_generation_prompt".into(), json!(true));
        vars.insert("bos_token".into(), json!(""));
        vars.insert("eos_token".into(), json!(""));
        if let Some(e) = effort {
            vars.insert("reasoning_effort".into(), json!(e));
        }
        t.render(&vars)
    };
    let Ok(unset) = render(None) else {
        return EffortAliases::default();
    };
    let max_as = if render(Some("max")).is_err() {
        ["xhigh", "high"]
            .into_iter()
            .find(|&cand| render(Some(cand)).is_ok())
    } else {
        None
    };
    // The word above before the one below: a request gets no less thinking than it asked for, and
    // where that word is the template's default the prompt stays the one its cache already holds.
    let medium_as = if render(Some("medium")).is_err() {
        ["high", "low"]
            .into_iter()
            .find(|&cand| render(Some(cand)).is_ok())
    } else {
        None
    };
    let minimal_as = if render(Some("minimal")).is_err() {
        ["low"]
            .into_iter()
            .find(|&cand| render(Some(cand)).is_ok_and(|r| r != unset))
    } else {
        None
    };
    EffortAliases {
        max_as,
        medium_as,
        minimal_as,
    }
}

/// An assistant turn's text no template writes: [`probe_answer_open`] finds where the turn's
/// text starts by it.
const PROBE_ANSWER: &str = "bloomery-probe-answer";

/// The generation prompt of a request for no thinking, for a template that writes none: Inkling
/// 2's ends the prompt at the last message and the model writes its own block header, thinking
/// being the block it opens. The text that puts the model in its answer is what the template
/// itself writes before the text of an assistant turn that is only text, read here from its
/// render of `[user, assistant]` after that of `[user]`; it is taken only where it is
/// [`inkling::ANSWER`], the text the parser starts inside ([`ChatParser`]). `None` on every other
/// template, and on an Inkling one whose assistant turn is not that: a request for no thinking is
/// then a 400, never a prompt the parser would misread.
fn probe_answer_open(t: &ChatTemplate, format: ToolFormat) -> Option<&'static str> {
    if format != ToolFormat::Inkling {
        return None;
    }
    let render = |messages: Value| {
        let mut vars = Map::new();
        vars.insert("messages".into(), messages);
        vars.insert("add_generation_prompt".into(), json!(true));
        vars.insert("bos_token".into(), json!(""));
        vars.insert("eos_token".into(), json!(""));
        t.render(&vars).ok()
    };
    let user = json!({"role": "user", "content": "hi"});
    let asked = render(json!([user]))?;
    let turn = render(json!([user, {"role": "assistant", "content": PROBE_ANSWER}]))?;
    let head = turn.strip_prefix(&asked)?.split_once(PROBE_ANSWER)?.0;
    (head == inkling::ANSWER).then_some(inkling::ANSWER)
}

/// How a chat request's prompt ends: what the server writes after the template's render of the
/// conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ending {
    /// The template's own generation prompt, nothing after it.
    Own,
    /// [`State::answer_open`], on a template whose model opens its own block (it writes no
    /// generation prompt), so that the reply starts inside its answer.
    Answer(&'static str),
    /// The conversation's render with no generation prompt, then what the template writes after
    /// it for a request for no thinking ([`asking_no_thinking`]), on a template that can be asked
    /// for no thinking: the reply starts where a no-thinking answer does.
    NoThinking,
}

/// How a chat request's prompt ends. A JSON document ([`constrain::ReplyKind::Document`]) is
/// written where a no-thinking answer is, whatever the thinking choice and the tools beside it
/// (its program is the whole reply, so no call opens in it, and it does not think): on a template
/// whose model opens its own block that is inside its answer block ([`Ending::Answer`]), on a
/// template that can be asked for no thinking ([`ThinkingOff`]) it is the tail that request
/// renders ([`Ending::NoThinking`]), and on any other the template's own generation prompt, where
/// the program closes a think span the prompt left open ([`constrain::Constraint`]). A request
/// for no thinking (`off`: the thinking vars, [`thinking_vars`], and a `reasoning_budget` of 0)
/// on a block template is [`Ending::Answer`] too. A forced call writes its own header, so it has
/// the template's. Nor does a request whose output is scanned for calls ([`parses_tools`]) and
/// whose reply is free text take the answer block: the block is a text block and takes the slot
/// where the model opens its call, so such a request keeps the template's own effort-0 render and
/// the model opens the block it needs, a thinking block before its call among them
/// ([`thinking_off_calls`]). Nor does a request that asks for no generation prompt. A request that
/// needs the answer block on a template of that kind with no such prompt is a 400.
fn prompt_ending(state: &State, b: &Map<String, Value>, off: bool) -> Result<Ending, ApiError> {
    if !get_b(b, "add_generation_prompt")?.unwrap_or(true) {
        return Ok(Ending::Own);
    }
    let kind = constrain::reply_kind(b);
    if state.tool_format != ToolFormat::Inkling {
        let asked = matches!(
            state.thinking_off,
            ThinkingOff::Switch { .. } | ThinkingOff::OffWord(_) | ThinkingOff::LowEffort
        );
        return Ok(if kind == constrain::ReplyKind::Document && !off && asked {
            Ending::NoThinking
        } else {
            Ending::Own
        });
    }
    let in_answer = match kind {
        constrain::ReplyKind::Call => false,
        constrain::ReplyKind::Document => true,
        constrain::ReplyKind::Free => off && !parses_tools(b),
    };
    if !in_answer {
        return Ok(Ending::Own);
    }
    state.answer_open.map(Ending::Answer).ok_or_else(|| {
        let refused = invalid(format!(
            "this chat template's assistant turn is not a block that opens with {}: a request \
             for no thinking or for a JSON reply has no prompt to end in",
            inkling::ANSWER
        ));
        // A JSON reply is the request's field; a request for no thinking is one of three.
        if kind == constrain::ReplyKind::Document {
            refused.at("response_format")
        } else {
            refused
        }
    })
}

/// `b` asking for no thinking in place of what it asked: `reasoning_effort` `"none"`, which every
/// template that can be asked for no thinking reads ([`thinking_vars`]), and no switch of its own
/// (`enable_thinking`, top-level or in the kwargs, or a kwargs `reasoning_effort`). Everything else
/// the request sent stays: it is the same conversation.
fn asking_no_thinking(b: &Map<String, Value>) -> Map<String, Value> {
    let mut off = b.clone();
    off.remove("enable_thinking");
    off.insert("reasoning_effort".into(), Value::String("none".to_owned()));
    if let Some(Value::Object(kwargs)) = off.get_mut("chat_template_kwargs") {
        kwargs.remove("enable_thinking");
        kwargs.remove("reasoning_effort");
    }
    off
}

/// The span the generation reads as reasoning on Muse Spark's protocol ([`crate::museatem`]), which
/// writes no think tag: the message to `self` that opens the reply, from its header (the space
/// before `to=` is skipped, as before any span the model opens) to its end. Its close ends the
/// message alone, and the model names the recipient of the next: the user, a tool, or itself again.
const MESSAGE_TO_SELF: ThinkTags = ThinkTags {
    open: "to=self<|message|>",
    close: "<|eom|>",
    response: None,
};

/// The tags of the span a request's budget and loop guard are spent in, and its script filter's
/// answer starts past: the seat's think tags ([`State::think`]), or [`MESSAGE_TO_SELF`].
fn span_tags(state: &State) -> ThinkTags {
    match state.tool_format {
        ToolFormat::MuseSpark => MESSAGE_TO_SELF,
        _ => state.think,
    }
}

/// Whether `/props` declares `"reasoning_budget": "request"`: the field is taken on the seat
/// ([`budgets_reasoning`]) and its template names the span's start ([`span_tags`]), so a span exists
/// for the budget to be spent in. A template without it (a model whose span the template never writes
/// or opens) has no span to cap: a budget sent to it is accepted as before and nothing is spent,
/// so the server does not claim it.
fn declares_reasoning_budget(state: &State) -> bool {
    budgets_reasoning(state.tool_format) && state.template.source().contains(span_tags(state).open)
}

/// Whether a request's `reasoning_budget` is taken on a template of this tool format: every format
/// whose reasoning is a span the generation loop counts ids of ([`span_tags`]). Inkling 2's thinking
/// is a block, and closing one does not end the thinking: after a closed empty block the model
/// opened another on 11 of 11 prompts (docs/serving.md section 11.3), so it refuses the field
/// ([`scanned_reasoning_budget`]). The one owner of that refusal, with no wildcard: a new
/// format decides here. Whether `/props` declares the field is the narrower
/// [`declares_reasoning_budget`], which also wants the template's span.
fn budgets_reasoning(format: ToolFormat) -> bool {
    match format {
        ToolFormat::Inkling => false,
        ToolFormat::MuseSpark
        | ToolFormat::Dsml(_)
        | ToolFormat::KvMarkup(_)
        | ToolFormat::Hermes
        | ToolFormat::QwenXml(_)
        | ToolFormat::Mistral
        | ToolFormat::ErnieXml
        | ToolFormat::ErgoCall
        | ToolFormat::Unparsed => true,
    }
}

/// `reasoning_budget` on a template whose reasoning only the family's own scan reads. Muse Spark's
/// message to `self` is a span a budget above 0 closes ([`MESSAGE_TO_SELF`]); a budget of 0 is the
/// request for no thinking, which its template cannot ask for, and is a 400. Inkling 2's thinking
/// block is one the budget's tracker does not read, so a budget would be accepted and never spent.
/// A prompt that ends in Inkling 2's answer block has no reasoning to cap, and the budget is moot
/// as a closed `<think>` span makes it ([`gate_think_span`]); so is a budget of 0 on a request for
/// no thinking that carries tools (`off_calls`, [`thinking_off_calls`]), which is the effort-0
/// switch and nothing more; any other budget is a 400.
fn scanned_reasoning_budget(
    state: &State,
    p: &mut GenParams,
    prompt: &str,
    off_calls: bool,
) -> Result<(), ApiError> {
    let Some(budget) = p.reasoning_budget else {
        return Ok(());
    };
    let muse_off = state.tool_format == ToolFormat::MuseSpark && budget == 0;
    if budgets_reasoning(state.tool_format) && !muse_off {
        return Ok(());
    }
    let why = match state.tool_format {
        ToolFormat::Inkling if prompt.ends_with(inkling::ANSWER) || (budget == 0 && off_calls) => {
            p.reasoning_budget = None;
            return Ok(());
        }
        ToolFormat::Inkling => format!(
            "its thinking is a block no budget closes: a chat request that asks for a generation \
             prompt ends it with {} for reasoning_budget 0, reasoning_effort \"none\" or \
             enable_thinking false (the template's own effort-0 prompt when the request carries \
             tools), which turns it off; send -1 to leave it",
            inkling::ANSWER
        ),
        ToolFormat::MuseSpark => {
            "it has no prompt for no thinking, and the model may open any reply with a message to \
             self: send a budget of 1 or more to end that message there, or reasoning_effort \
             \"low\", or -1 to leave it"
                .to_owned()
        }
        format => unreachable!("{format:?} budgets reasoning: the early return took it"),
    };
    Err(invalid(format!(
        "reasoning_budget {budget} is not supported by this chat template: {why}"
    ))
    .at("reasoning_budget"))
}

/// Whether the chat request asks for a generation prompt and has its output scanned for calls
/// ([`parses_tools`]): when it also asks for no thinking, [`prompt_ending`] ends its prompt
/// where the template does and the model may think before it calls.
fn thinking_off_calls(b: &Map<String, Value>) -> Result<bool, ApiError> {
    Ok(parses_tools(b) && get_b(b, "add_generation_prompt")?.unwrap_or(true))
}

/// A chat request whose prompt ends in Inkling 2's answer block (a request for no thinking,
/// [`prompt_ending`]) ends its generation where the answer block ends: the model's next block
/// being a thinking or a text one ([`inkling::after_answer_stops`]) is the model going on past its
/// answer, and what it wrote there would join the answer in `content` or leak as reasoning. A
/// call block after the answer is not stopped, as the model wrote it. A JSON document sets no
/// stop, though its prompt ends in the block: its program is the whole reply and ends it, and a
/// string of the document that spells a stop would cut the document short and break the schema's
/// guarantee. A prompt that does not end in the answer block (a forced call, a request scanned
/// for calls) sets no stop: its thinking block is the reasoning and its call block the call.
fn stop_after_answer(state: &State, b: &Map<String, Value>, p: &mut GenParams, prompt: &str) {
    if state.tool_format == ToolFormat::Inkling
        && prompt.ends_with(inkling::ANSWER)
        && constrain::reply_kind(b) != constrain::ReplyKind::Document
    {
        p.stop.extend(inkling::after_answer_stops());
    }
}

/// The tool calls of message `at` with each string `arguments` parsed as JSON,
/// as llama-server's template application does for a template that reads
/// objects (`func_args_not_string`, `common/chat.cpp`); a string that is not
/// JSON is a 400 naming the message, the call and the field.
fn tool_call_arguments(at: usize, message: &mut Map<String, Value>) -> Result<(), ApiError> {
    let Some(Value::Array(calls)) = message.get_mut("tool_calls") else {
        return Ok(());
    };
    for (j, call) in calls.iter_mut().enumerate() {
        let Some(Value::String(text)) = call.get("function").and_then(|f| f.get("arguments"))
        else {
            continue;
        };
        let parsed = serde_json::from_str::<Value>(text).map_err(|e| {
            invalid(format!(
                "messages[{at}].tool_calls[{j}].function.arguments is not valid JSON: {e}"
            ))
            .at("messages")
        })?;
        call["function"]["arguments"] = parsed;
    }
    Ok(())
}

/// The values OpenAI's `reasoning_effort` takes (the `ReasoningEffort` type of
/// its SDK), and so the Responses API's `reasoning.effort`. A template takes
/// the ones it knows; `max` is V4.1's maximum-effort header and `xhigh`,
/// `minimal` and `none` are OpenAI's own words.
const REASONING_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// An effort that is none of [`REASONING_EFFORTS`] and not the template's own
/// word for no thinking (`how`, [`ThinkingOff::OffWord`]) is a 400 naming the
/// field, the value and the accepted ones: a template would render a word it
/// does not know as itself, or not at all, and the request would run as if it
/// had named none.
fn check_effort(field: &str, effort: &str, how: ThinkingOff) -> Result<(), ApiError> {
    if REASONING_EFFORTS.contains(&effort) || how.off_word() == Some(effort) {
        return Ok(());
    }
    Err(invalid(format!(
        "invalid value for \"{field}\": {effort:?} (expected one of {})",
        REASONING_EFFORTS.join(", ")
    ))
    .at(field))
}

/// The thinking vars a chat body carries, in llama-server's order: the kwargs
/// (`chat_template_kwargs`, an object) `enable_thinking` first — a bool sets
/// it, a string is a 400 naming it —
/// then the OpenAI `reasoning_effort`, whose `"none"` turns thinking off and
/// does not reach the template as itself (a kwargs `reasoning_effort` is
/// erased with it). The resolved `enable_thinking` replaces the kwargs entry,
/// as llama-server's template application writes the resolved value over it,
/// so `"none"` wins over a kwargs `true`. It lands in `vars` only when
/// something asked: a template that tells an undefined `enable_thinking` from
/// `true` (V4.1's takes its `thinking` from it) keeps its own default when
/// nothing did.
///
/// Any other effort asks for reasoning: it reaches the template as itself,
/// and a template that renders no thinking until `enable_thinking` is `true`
/// ([`ThinkingOff::Switch`] with `opt_in`) gets it `true` from the effort
/// unless the kwargs set it, which wins either way. (llama-server's own
/// default is thinking on for a template that has the switch; this server
/// keeps the template's default, so the effort is what turns it on.)
///
/// A template with no thinking switch but an effort knob
/// ([`ThinkingOff::LowEffort`], [`ThinkingOff::OffWord`]) has nothing
/// `enable_thinking: false` could turn off, so there the kwargs
/// `enable_thinking: false` is read as `"none"` (the effort `"low"`, or the
/// template's own word): it sets no `enable_thinking` of its own and replaces a
/// kwargs `reasoning_effort`. A request whose `enable_thinking` and
/// `reasoning_effort` ask for opposite thinking (`false` with an effort that is
/// not `"none"` or the template's own word, `true` with one) is a 400 naming
/// both: neither is picked. `true` leaves the template's default.
///
/// A top-level `enable_thinking` (a bool; `null` is absent; another type is a 400) is the kwargs
/// one, and a request whose two disagree is a 400. A template that always thinks
/// ([`ThinkingOff::Fixed`]) has nothing a request for no thinking could turn off: `"none"` and
/// `enable_thinking: false` are a 400 naming the field there, never a request the template drops.
/// The result is whether the template now reads a request for no thinking, which
/// [`prompt_ending`] turns into the prompt's end.
fn thinking_vars(
    b: &Map<String, Value>,
    vars: &mut Map<String, Value>,
    how: ThinkingOff,
    aliases: EffortAliases,
) -> Result<bool, ApiError> {
    let kwargs = match b.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(Value::Object(kw)) => Some(kw),
        Some(other) => return Err(wrong_type("chat_template_kwargs", "an object", other)),
    };
    let mut thinking: Option<bool> = None;
    // Where the switch was sent: its name for the refusals, and the field they point at.
    let mut sent = (
        "chat_template_kwargs.enable_thinking",
        "chat_template_kwargs",
    );
    if let Some(kw) = kwargs {
        match kw.get("enable_thinking") {
            Some(Value::Bool(on)) => thinking = Some(*on),
            Some(Value::String(_)) => {
                return Err(invalid(
                    "invalid type for \"enable_thinking\" (expected boolean, got string)",
                )
                .at("chat_template_kwargs"));
            }
            _ => {}
        }
    }
    // The same switch as a top-level field, as Qwen's and Alibaba's clients send it: read as the
    // kwargs one, and a request whose two disagree is a 400.
    match b.get("enable_thinking") {
        None | Some(Value::Null) => {}
        Some(Value::Bool(on)) => {
            if let Some(kw) = thinking.filter(|kw| kw != on) {
                return Err(invalid(format!(
                    "\"enable_thinking\" is {on} but \"chat_template_kwargs.enable_thinking\" is \
                     {kw}: they ask for opposite thinking, send one of them"
                ))
                .at("enable_thinking"));
            }
            if thinking.is_none() {
                sent = ("enable_thinking", "enable_thinking");
            }
            thinking = Some(*on);
        }
        Some(other) => return Err(wrong_type("enable_thinking", "a boolean", other)),
    }
    let effort = match b.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(v @ Value::String(e)) => {
            check_effort("reasoning_effort", e, how)?;
            Some(v)
        }
        Some(other) => return Err(wrong_type("reasoning_effort", "a string", other)),
    };
    let by_effort = matches!(how, ThinkingOff::LowEffort | ThinkingOff::OffWord(_));
    if let (Some(on), Some(Value::String(e))) = (thinking, effort) {
        let own_off = how.off_word() == Some(e.as_str());
        let effort_off = e == "none" || own_off;
        if (by_effort && effort_off == on) || (own_off && on) {
            return Err(invalid(format!(
                "\"{}\" is {on} but \"reasoning_effort\" \
                 (\"reasoning.effort\" on /v1/responses) is {e:?}: they ask for opposite \
                 thinking, send one of them",
                sent.0
            ))
            .at(sent.1));
        }
    }
    let effort_none = effort
        .and_then(Value::as_str)
        .is_some_and(|e| e == "none" || how.off_word() == Some(e));
    // A model that always thinks has nothing a request for no thinking could turn off.
    if how == ThinkingOff::Fixed && (effort_none || thinking == Some(false)) {
        let (what, field) = if effort_none {
            ("reasoning_effort \"none\"".to_owned(), "reasoning_effort")
        } else {
            (format!("{} false", sent.0), sent.1)
        };
        return Err(invalid(format!(
            "{what} cannot be honoured: this chat template has no thinking switch and its \
             model always thinks, send neither"
        ))
        .at(field));
    }
    // A template with no thinking switch has nothing `enable_thinking: false`
    // could turn off, so the request for no thinking is the effort that stands
    // for it: the same as `"none"`.
    let none = effort_none || (by_effort && thinking == Some(false));
    match (none, how) {
        (true, ThinkingOff::LowEffort) => {
            vars.insert("reasoning_effort".into(), Value::String("low".to_owned()));
        }
        (true, ThinkingOff::OffWord(word)) => {
            vars.insert("reasoning_effort".into(), Value::String(word.to_owned()));
        }
        (true, ThinkingOff::Switch { .. } | ThinkingOff::Neither | ThinkingOff::Fixed) => {
            thinking = Some(false);
        }
        (false, how) => {
            if let Some(v) = effort {
                let mapped = match v.as_str() {
                    Some(s) => Value::String(aliases.resolve(s).to_owned()),
                    None => v.clone(),
                };
                vars.insert("reasoning_effort".into(), mapped);
                if thinking.is_none() && matches!(how, ThinkingOff::Switch { opt_in: true, .. }) {
                    thinking = Some(true);
                }
            }
        }
    }
    if let Some(on) = thinking {
        vars.insert("enable_thinking".into(), Value::Bool(on));
    }
    if let Some(kw) = kwargs {
        // The resolved bool replaces a kwargs `enable_thinking`; any other
        // value of it passes through as it came, as llama-server's resolution
        // leaves it alone.
        vars.extend(
            kw.iter()
                .filter(|(k, _)| {
                    !(thinking.is_some() && k.as_str() == "enable_thinking")
                        && !(none && k.as_str() == "reasoning_effort")
                })
                .map(|(k, v)| (k.clone(), v.clone())),
        );
    }
    // Whether the template now reads a request for no thinking: its own word for it, a kwargs
    // `reasoning_effort` that is that word included.
    Ok(match how {
        ThinkingOff::OffWord(word) => {
            vars.get("reasoning_effort").and_then(Value::as_str) == Some(word)
        }
        _ => none || thinking == Some(false),
    })
}

/// The text of an array `content` on an engine that takes no images: its text
/// parts joined by newlines. A media part is a 400 naming its kind in
/// llama-server's words, and any other part a 400 too: nothing is dropped.
fn content_text(parts: &[Value]) -> Result<String, ApiError> {
    let no_media = |kind: &str| {
        invalid(format!(
            "{kind} input is not supported: this server reads text only"
        ))
    };
    let mut text = Vec::with_capacity(parts.len());
    for p in parts {
        match p.get("type").and_then(Value::as_str) {
            Some("text") => match p.get("text") {
                Some(Value::String(s)) => text.push(s.as_str()),
                _ => return Err(invalid("content[].text must be a string")),
            },
            Some("image_url") => return Err(no_media("image")),
            Some("input_audio") => return Err(no_media("audio")),
            Some("input_video" | "video_url") => return Err(no_media("video")),
            _ => return Err(invalid("unsupported content[].type")),
        }
    }
    Ok(text.join("\n"))
}

// ---------------------------------------------------------------- generation endpoints

fn dead_engine(reason: &str) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 503,
        kind: "unavailable_error",
        message: stopping(reason),
    }
}

/// The 503 a request that needs the engine gets once the server's orderly
/// stop began: it names the stop's cause and asks for no retry — the process
/// is ending.
fn stopping_gate(cause: &str) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 503,
        kind: "unavailable_error",
        message: stopping_message(cause),
    }
}

/// The answer to a request the board did not take, or an action it refused
/// for a reason other than busy slots ([`busy`] says who holds those).
fn refused(state: &State, r: Refusal) -> ApiError {
    match r {
        Refusal::Full { depth } => ApiError {
            retry_after: true,
            param: None,
            code: 503,
            kind: "unavailable_error",
            message: format!(
                "every one of the {} slots is busy and {depth} requests wait, the queue's depth",
                state.parallel
            ),
        },
        Refusal::Busy => unreachable!(
            "a request is never refused as busy, and an action's busy is answered by `busy`"
        ),
        // The board dies with the stop's cause too: a request that passed
        // the stop's check before the halt killed the board names the stop.
        Refusal::Dead(reason) => match state.stopping() {
            Some(cause) => stopping_gate(&cause),
            None => dead_engine(&reason),
        },
    }
}

/// What a request's HTTP thread hears when the engine thread closed its
/// channel without a last message: the orderly stop's 503, when the stop
/// closed it; else the failure that ended it, a 500 for a request that had
/// started, a 503 otherwise.
fn engine_gone(state: &State, started: bool) -> ApiError {
    if let Some(cause) = state.stopping() {
        return stopping_gate(&cause);
    }
    let reason = state
        .fatal()
        .unwrap_or_else(|| "the engine thread ended".to_owned());
    if started {
        engine_error(&reason)
    } else {
        dead_engine(&reason)
    }
}

/// A refusal of the media part: the request's 400. An empty span is the model's
/// 500, because message text that carries the marker is refused before the
/// prompt is tokenized; the clip's temp file that cannot be written is the
/// server's 500. A numbered placeholder whose ids are not its image's
/// position is the request's 400, with the placeholder-count and image-last faults.
fn media_error(e: &MediaError, field: &str) -> ApiError {
    match e {
        MediaError::Expand(ExpandError::EmptySpan(_))
        | MediaError::Clip(video::VideoError::Temp(_)) => engine_error(e),
        _ => invalid(e.to_string()).at(field),
    }
}

/// The prompt of a rendered chat: its ids, and on an engine that takes images
/// each image expanded to its span with its feed ([`media::expand_prompt_with`]
/// over the server's prepared images), which also refuses a placeholder no
/// image part made; on one that takes none the ids are held to the caller's rule
/// ([`Server::with_prompt_rule`]). A load that runs no such prompt
/// ([`State::no_media_prompt`]) answers one 501 here, before the engine.
fn chat_prompt(state: &State, rendered: &Rendered) -> Result<Prompt, ApiError> {
    if let (Some(why), false) = (&state.no_media_prompt, rendered.media.is_empty()) {
        return Err(ApiError {
            retry_after: false,
            param: None,
            code: 501,
            kind: "not_supported_error",
            message: format!("This server does not support an image in a prompt: {why}"),
        }
        .at("messages"));
    }
    let ids = rendered.ids(&*state.tok);
    let Some(model) = &state.media else {
        state.hold_to_rule(&ids, "messages")?;
        return Ok(Prompt::from(ids));
    };
    media::expand_prompt_with(&ids, &rendered.media, &**model, &state.images)
        .map_err(|e| media_error(&e, "messages"))
}

/// What the 400 for a prompt past the context adds to its two numbers: the
/// one flag that serves it, `--ctx-size` of the smallest power of two that
/// holds the prompt and what the request asks to generate (`n_predict`, when
/// it is positive; one token when it sets none or `0`, the least a prompt that
/// fits can still produce). With more than one slot the flag is also given for
/// a seat whose slots split it under `--parallel` (the others give each slot
/// the whole flag, and the clause says where it applies). Empty when no power
/// of two fits a `usize`.
fn ctx_hint(prompt_tokens: usize, n_predict: i64, slots: usize) -> String {
    let generated = usize::try_from(n_predict)
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let Some(size) = prompt_tokens
        .saturating_add(generated)
        .checked_next_power_of_two()
    else {
        return String::new();
    };
    let mut hint = format!("; serve it with --ctx-size {size}");
    if slots > 1 {
        hint.push_str(&format!(
            " (under --parallel {slots}, where the slots split the flag: --ctx-size {})",
            size.saturating_mul(slots)
        ));
    }
    hint
}

/// [`run_choices`] of a request of one choice: its outcome and the slot it
/// took.
fn run_gen(
    state: &State,
    route: &str,
    input: &Prompt,
    prompt: Value,
    p: &GenParams,
    client: Arc<Client>,
    sink: &mut dyn FnMut(Event<'_>, usize) -> io::Result<()>,
) -> Result<Result<(Outcome, usize), GenError>, ApiError> {
    let ran = run_choices(
        state,
        route,
        input,
        prompt,
        std::slice::from_ref(p),
        client,
        &mut |ev, _, slot| sink(ev, slot),
    )?;
    Ok(ran.map(|mut all| all.swap_remove(0)))
}

/// Validates the prompt and builds each choice's sampler (a factory's
/// refusal is a 400), hands the choices to the engine thread together (the
/// board queues all of them or refuses the request, [`Board::admits`]), and
/// passes their events to `sink` with the choice (its index in `ps`, one
/// `GenParams` a choice) and the slot it took. `input` is what the engine is
/// fed: the ids, and the images' spans and feeds of a chat that carries any.
/// Returns every choice's outcome and slot, in the choices' order, once each
/// one is done; an error before any event is the request's answer. The first
/// choice that fails, a sink that fails, and a `client` gone end the
/// request: the choices still queued leave the queue, and the running ones
/// end at their next event, the channel they send on closed.
fn run_choices(
    state: &State,
    route: &str,
    input: &Prompt,
    prompt: Value,
    ps: &[GenParams],
    client: Arc<Client>,
    sink: &mut dyn FnMut(Event<'_>, usize, usize) -> io::Result<()>,
) -> Result<Result<Vec<(Outcome, usize)>, GenError>, ApiError> {
    if let Some(reason) = state.fatal() {
        return Err(dead_engine(&reason));
    }
    if let Some(cause) = state.stopping() {
        return Err(stopping_gate(&cause));
    }
    let ids = &input.held.ids;
    if ids.is_empty() {
        return Err(invalid("the prompt is empty"));
    }
    let n_predict = ps.first().map_or(-1, |p| p.n_predict);
    if ids.len() >= state.info.ctx_max {
        return Err(ApiError {
            retry_after: false,
            param: None,
            code: 400,
            kind: "exceed_context_size_error",
            message: format!(
                "the prompt has {} tokens and the context holds {}{}",
                ids.len(),
                state.info.ctx_max,
                ctx_hint(ids.len(), n_predict, state.parallel)
            ),
        });
    }
    let (events, rx) = mpsc::channel();
    // A sampler its factory refuses ends the request here, before it takes a
    // slot, as any refused sampling field does.
    let subs = ps
        .iter()
        .enumerate()
        .map(|(choice, p)| {
            let sampler = genloop::sampler_of(&state.shared.sampler, p).map_err(|e| {
                invalid(format!("the sampler refuses the sampling parameters: {e}"))
            })?;
            Ok(Submit {
                p: p.clone(),
                prompt: prompt.clone(),
                settings: generation_settings(state, p),
                media: input.feeds.clone(),
                sampler,
                events: Events::new(events.clone(), choice, client.place.upgrade()),
                client: Arc::clone(&client),
                name: ReqName {
                    id: state.next_id(),
                    route: route.to_owned(),
                    choice,
                    choices: ps.len(),
                },
                cache: client.ask.clone(),
            })
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    drop(events);
    let tags = subs
        .iter()
        .map(|sub| worker::req_tag(&sub.name))
        .collect::<Vec<_>>()
        .join(", ");
    {
        let mut board = relock(&state.shared.board);
        board.admits(subs.len()).map_err(|r| refused(state, r))?;
        for sub in subs {
            board
                .enqueue(input.held.clone(), sub)
                .map_err(|r| refused(state, r))?;
        }
    }
    state.shared.work.notify_one();
    // The choices are one request's, with one set of tools.
    if let Some(unheld) = ps.first().and_then(|p| p.unheld.as_deref()) {
        state.shared.note(unheld_calls_line(&tags, unheld));
    }
    // The request ends before every choice took a slot: the ones still
    // queued leave it, each counted as cancelled before its prompt.
    let leave = || {
        let mut board = relock(&state.shared.board);
        let mut left = 0;
        while board.cancel(|sub| Arc::ptr_eq(&sub.client, &client)) {
            left += 1;
        }
        drop(board);
        if left > 0 {
            relock(&state.shared.stats).n_cancelled_before_prompt_total += left;
        }
    };
    let stream = ps.first().is_some_and(|p| p.stream);
    let mut slots: Vec<Option<usize>> = vec![None; ps.len()];
    let mut done: Vec<Option<Outcome>> = ps.iter().map(|_| None).collect();
    // A client gone ends the request with one cancel line, whether the wait sees it first or a worker's pre-start
    // check dropped the request's last submit (the channel then reads as an engine gone, which it is not).
    let gone = |e: io::Error| {
        leave();
        state.shared.note(format!(
            "bloomery-serve: request {tags}: {e}; the request is cancelled"
        ));
        Ok(Err(GenError::Client(e)))
    };
    loop {
        let started = slots.iter().all(Option::is_some);
        if (!started || !stream)
            && let Err(e) = client.check()
        {
            return gone(e);
        }
        let received = if stream && started {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        } else {
            rx.recv_timeout(Duration::from_millis(100))
        };
        let (choice, m) = match received {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Err(e) = client.check() {
                    return gone(e);
                }
                return Err(engine_gone(state, slots.iter().any(Option::is_some)));
            }
        };
        let at = slots[choice].unwrap_or(0);
        let sent = match m {
            Msg::Started(s) => {
                slots[choice] = Some(s);
                Ok(())
            }
            Msg::Prompt(t) => sink(Event::Prompt(&t), choice, at),
            Msg::Text(text, specials, t) => sink(Event::Text(&text, &specials, &t), choice, at),
            Msg::Done(Ok(o)) => {
                done[choice] = Some(o);
                if done.iter().all(Option::is_some) {
                    let slots = slots.iter().map(|s| s.unwrap_or(0));
                    return Ok(Ok(done.into_iter().flatten().zip(slots).collect()));
                }
                Ok(())
            }
            Msg::Done(Err(GenError::Named(r))) => {
                leave();
                return Err(fork::named_refusal(r));
            }
            Msg::Done(Err(e @ GenError::Full(_))) => {
                leave();
                return Err(not_now(e.to_string()));
            }
            Msg::Done(Err(e)) => {
                leave();
                return Ok(Err(e));
            }
            Msg::Refused(why) => {
                leave();
                return Err(not_now(why));
            }
        };
        if let Err(e) = sent {
            leave();
            return Ok(Err(GenError::Client(e)));
        }
    }
}

/// The answer to a request the server cannot hold now, `why` naming what stands
/// in its way: the 503 of a full queue, with its `Retry-After`.
fn not_now(why: String) -> ApiError {
    ApiError {
        retry_after: true,
        param: None,
        code: 503,
        kind: "unavailable_error",
        message: why,
    }
}

/// What a request's generation fails with once its client is gone: the sink's
/// error, the one the engine thread's channel send fails with as well.
pub(crate) fn client_gone() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "the client went away")
}

/// What a request fails with once its client closed its connection in order
/// ([`probe_client`]).
fn client_closed() -> io::Error {
    io::Error::new(
        io::ErrorKind::BrokenPipe,
        "the client closed its connection",
    )
}

/// The response side's failure shared by the HTTP and engine threads. A socket
/// error is consumed by `take_error`, so the first observer remembers it.
pub(crate) struct Client {
    /// The request's connection; `None` for a background response, which no
    /// connection waits on.
    stream: Option<TcpStream>,
    gone: Mutex<bool>,
    /// The request's key place: each of its engine jobs holds a share until
    /// it ends ([`Events`]). Weak, so the client itself holds none.
    place: Weak<admit::Place>,
    /// The named cache the request starts from, which each of its engine jobs
    /// carries ([`Submit::cache`]); `None` for a request that names none.
    ask: Option<CacheAsk>,
}

impl Client {
    /// The client of `req` on the request's connection `stream`.
    fn of(stream: TcpStream, req: &Request) -> Arc<Client> {
        Client::asking(stream, req, None)
    }

    /// [`Client::of`] for a request that names the cache `ask`.
    fn asking(stream: TcpStream, req: &Request, ask: Option<CacheAsk>) -> Arc<Client> {
        Arc::new(Client {
            stream: Some(stream),
            place: Client::place(req),
            ask,
            ..Client::detached()
        })
    }

    /// A client with no connection, which only [`Client::cancel`] ends.
    pub(crate) fn detached() -> Client {
        Client {
            stream: None,
            gone: Mutex::new(false),
            place: Weak::new(),
            ask: None,
        }
    }

    /// `req`'s place, weak.
    fn place(req: &Request) -> Weak<admit::Place> {
        relock(&req.lease)
            .as_ref()
            .map_or_else(Weak::new, Arc::downgrade)
    }

    /// Ends the request at its next check, as a client that went away does.
    pub(crate) fn cancel(&self) {
        *relock(&self.gone) = true;
    }

    pub(crate) fn check(&self) -> io::Result<()> {
        let mut gone = relock(&self.gone);
        if *gone {
            return Err(client_gone());
        }
        let Some(stream) = &self.stream else {
            return Ok(());
        };
        let result = probe_client(stream);
        #[cfg(test)]
        if result.is_err() {
            testserve::CLIENT_PROBE.with_borrow_mut(|pause| {
                if let Some((probed, resume)) = pause.take() {
                    probed.send(()).expect("the probe observer");
                    resume
                        .recv_timeout(Duration::from_secs(10))
                        .expect("the probe resumes");
                }
            });
        }
        *gone = result.is_err();
        result
    }
}

/// A transport error ends a request, and so does the client's orderly close:
/// a client that quit or timed out closes in order, which a write-side shutdown
/// by a client that still reads cannot be told from, and an answer nobody reads
/// would hold the slot to the generation's end.
fn probe_client(w: &TcpStream) -> io::Result<()> {
    match os::peer(w)? {
        os::Peer::Present => Ok(()),
        os::Peer::Closed => Err(client_closed()),
        os::Peer::Failed(e) => match e.kind() {
            io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::NotConnected => Err(client_gone()),
            _ => Err(e),
        },
    }
}

/// [`run_whole_choices`] of a request of one choice.
fn run_whole(
    state: &State,
    input: &Prompt,
    prompt: Value,
    p: &GenParams,
    req: &Request,
    w: &TcpStream,
) -> io::Result<Result<(Outcome, usize), ApiError>> {
    run_whole_asking(state, input, prompt, p, req, w, None)
}

/// [`run_whole`] of a request that names the cache `ask`.
fn run_whole_asking(
    state: &State,
    input: &Prompt,
    prompt: Value,
    p: &GenParams,
    req: &Request,
    w: &TcpStream,
    ask: Option<CacheAsk>,
) -> io::Result<Result<(Outcome, usize), ApiError>> {
    let ran = run_whole_choices_asking(state, input, prompt, std::slice::from_ref(p), req, w, ask)?;
    Ok(ran.map(|mut all| all.swap_remove(0)))
}

/// [`run_choices`] for a request that answers once every generation is
/// whole: it sends nothing while they run. The shared transport check
/// ([`probe_client`]) ends a connection the client closed or that failed, within
/// its 100 ms tick, and the running generation ends at its next event. The
/// outer error is that client's, whose connection ends with no answer; the
/// inner one is the request's answer, an engine error a 500.
fn run_whole_choices(
    state: &State,
    input: &Prompt,
    prompt: Value,
    ps: &[GenParams],
    req: &Request,
    w: &TcpStream,
) -> io::Result<Result<Vec<(Outcome, usize)>, ApiError>> {
    run_whole_choices_asking(state, input, prompt, ps, req, w, None)
}

/// [`run_whole_choices`] of a request that names the cache `ask`.
fn run_whole_choices_asking(
    state: &State,
    input: &Prompt,
    prompt: Value,
    ps: &[GenParams],
    req: &Request,
    w: &TcpStream,
    ask: Option<CacheAsk>,
) -> io::Result<Result<Vec<(Outcome, usize)>, ApiError>> {
    match run_choices(
        state,
        &req.path,
        input,
        prompt,
        ps,
        Client::asking(os::try_clone(w)?, req, ask),
        &mut |_, _, _| Ok(()),
    ) {
        Err(e) => Ok(Err(e)),
        Ok(Err(GenError::Client(e))) => Err(e),
        Ok(Err(e)) => Ok(Err(engine_error(&e))),
        Ok(Ok(all)) => Ok(Ok(all)),
    }
}

// ---------------------------------------------------------------- slot actions

enum SlotAction {
    Save(String),
    Restore(String),
    Erase,
}

/// Runs `run` on the engine thread once the board reserves `what`, and answers
/// with what it returns. An action on one slot needs the slot free and no
/// request waiting, else a 503 at once with `Retry-After` that says what holds
/// it ([`busy`]). An action on every slot waits up to [`RESERVE_WAIT`] for
/// them: no request is admitted meanwhile, the running ones finish, and it
/// runs when every slot is idle; past the bound it is taken back, the
/// admissions go on and the 503 says what still ran.
fn on_engine(
    state: &State,
    what: Reserve,
    drops: bool,
    run: impl FnOnce(&mut Slot) -> (Result<Value, ApiError>, Option<EngineError>) + Send + 'static,
) -> Result<Value, ApiError> {
    on_engine_within(state, RESERVE_WAIT, what, drops, run)
}

/// [`on_engine`] with the bound `wait` an action on every slot waits for them.
fn on_engine_within(
    state: &State,
    wait: Duration,
    what: Reserve,
    drops: bool,
    run: impl FnOnce(&mut Slot) -> (Result<Value, ApiError>, Option<EngineError>) + Send + 'static,
) -> Result<Value, ApiError> {
    on_engine_steps(state, wait, what, drops, move |slot| {
        let (answer, failure) = run(slot);
        Step::Done(answer, failure)
    })
}

/// What an action's run on the engine thread comes to: its answer and the engine's failure, if any (the
/// action's end), or the next piece of it ([`Acted::more`]): the engine thread runs the pieces a round each, the
/// slots still reserved, and the answer is the last piece's.
enum Step<E> {
    Done(Result<Value, E>, Option<EngineError>),
    More(NextStep<E>),
}

/// The next piece of an action that goes on over rounds ([`Step::More`]).
type NextStep<E> = Box<dyn FnOnce(&mut Slot) -> Step<E> + Send>;

/// `step` as the board's [`Acted`]: its answer sent to `tx` at the end, its next piece handed on.
fn acted_of<E: Send + 'static>(step: Step<E>, tx: mpsc::Sender<Result<Value, E>>) -> Acted {
    match step {
        Step::Done(answer, failure) => Acted {
            failure,
            reply: Box::new(move || {
                let _ = tx.send(answer);
            }),
            more: None,
        },
        Step::More(next) => Acted {
            failure: None,
            reply: Box::new(|| ()),
            more: Some(Box::new(move |slot: &mut Slot| acted_of(next(slot), tx))),
        },
    }
}

/// [`on_engine_within`] for an action that may go on over rounds ([`Step::More`]); the board's refusals are
/// `E`'s too.
fn on_engine_steps<E: From<ApiError> + Send + 'static>(
    state: &State,
    wait: Duration,
    what: Reserve,
    drops: bool,
    run: impl FnOnce(&mut Slot) -> Step<E> + Send + 'static,
) -> Result<Value, E> {
    if let Some(reason) = state.fatal() {
        return Err(dead_engine(&reason).into());
    }
    if let Some(cause) = state.stopping() {
        return Err(stopping_gate(&cause).into());
    }
    let (tx, rx) = mpsc::channel();
    let action = Action::new(
        Box::new(move |slot: &mut Slot| acted_of(run(slot), tx)),
        drops,
    );
    let reserved = {
        let mut b = relock(&state.shared.board);
        match b.reserve_or_wait(what, action) {
            Ok(Reserved::Now) => Ok(None),
            Ok(Reserved::Waiting(id)) => Ok(Some(id)),
            Err(Refusal::Busy) => Err(busy(&b, what)),
            Err(r) => Err(refused(state, r)),
        }
    };
    let waiting = reserved?;
    state.shared.work.notify_one();
    let Some(id) = waiting else {
        return rx
            .recv()
            .unwrap_or_else(|_| Err(engine_gone(state, true).into()));
    };
    match rx.recv_timeout(wait) {
        Ok(answer) => answer,
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(engine_gone(state, true).into()),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            let mut b = relock(&state.shared.board);
            if b.withdraw(id).is_none() {
                // The slots were taken as the bound ran out: the action runs.
                drop(b);
                return rx
                    .recv()
                    .unwrap_or_else(|_| Err(engine_gone(state, true).into()));
            }
            let mut e = busy(&b, what);
            drop(b);
            // The requests held back go on.
            state.shared.work.notify_one();
            e.message = format!(
                "the slots did not fall idle within {} s, and nothing ran: {}",
                wait.as_secs_f64(),
                e.message
            );
            Err(e.into())
        }
    }
}

/// Runs a session cache release (`POST /cache/release`) on the engine thread
/// via `Reserve::Cache`: never waits for busy slots and never returns 503 for
/// a busy slot of this key.
fn release_on_engine(state: &State, key: String) -> Result<Value, ApiError> {
    if let Some(reason) = state.fatal() {
        return Err(dead_engine(&reason));
    }
    if let Some(cause) = state.stopping() {
        return Err(stopping_gate(&cause));
    }
    let (tx, rx) = mpsc::channel();
    let action = Action::release(key, tx);
    {
        let mut b = relock(&state.shared.board);
        b.reserve(Reserve::Cache, action)
            .map_err(|r| refused(state, r))?;
    }
    state.shared.work.notify_one();
    rx.recv().map_or_else(
        |_| Err(engine_gone(state, true)),
        |r| r.map_err(|e| engine_error(&e)),
    )
}

/// The 503 of an action the board would not reserve `what` for, saying what
/// holds it: a request running on a slot the action needs, an action still
/// running on one, or requests queued for a slot (the board reserves nothing
/// ahead of a waiter). It carries `Retry-After`: the slots free as requests
/// end.
fn busy<R, A>(b: &Board<R, A>, what: Reserve) -> ApiError {
    let wanted: Vec<usize> = match what {
        Reserve::One(i) => vec![i],
        Reserve::All => (0..b.slots().len()).collect(),
        Reserve::Cache => Vec::new(),
    };
    let on = |u: Use| -> Vec<usize> {
        wanted
            .iter()
            .copied()
            .filter(|&i| b.slots()[i].state == u)
            .collect()
    };
    let list = |slots: &[usize]| -> String {
        match slots {
            [one] => format!("slot {one}"),
            [init @ .., last] => format!(
                "slots {} and {last}",
                init.iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            [] => String::new(),
        }
    };
    let (running, held) = (on(Use::Running), on(Use::Held));
    let message = if !running.is_empty() {
        let (verb, noun) = if running.len() == 1 {
            ("is", "a request")
        } else {
            ("are", "requests")
        };
        format!("{} {verb} processing {noun}", list(&running))
    } else if !held.is_empty() {
        let verb = if held.len() == 1 { "is" } else { "are" };
        format!(
            "{} {verb} held by another cache or slot action that is still running",
            list(&held)
        )
    } else if b.waiting() == 1 {
        "a request waits for a slot, and an action does not go ahead of it".to_owned()
    } else {
        format!(
            "{} requests wait for a slot, and an action does not go ahead of them",
            b.waiting()
        )
    };
    ApiError {
        retry_after: true,
        param: None,
        code: 503,
        kind: "unavailable_error",
        message,
    }
}

/// `POST /residency/reset`: the engine's adaptive expert residency back to
/// its load's placement ([`Engine::residency_reset`]), once every slot is
/// free: it waits for them up to [`RESERVE_WAIT`] with no request admitted
/// meanwhile (else a 503 that says what still ran). An engine with no
/// residency is a 501; an engine that fails is fatal, as any engine error.
fn residency_reset(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    if let Err(e) = cross_origin_gate(!state.api_keys.is_empty(), req) {
        return send_error(w, req, &e);
    }
    let r = on_engine(state, Reserve::All, false, |slot| {
        let t0 = Instant::now();
        match slot.engine.residency_reset() {
            Ok(Some(r)) => (
                Ok(json!({
                    "cancelled": r.cancelled,
                    "copies": r.copies,
                    "diff": r.diff,
                    "dropped_bytes": r.dropped_bytes,
                    "timings": { "reset_ms": ms_since(t0) },
                })),
                None,
            ),
            Ok(None) => (
                Err(ApiError {
                    retry_after: false,
                    param: None,
                    code: 501,
                    kind: "not_supported_error",
                    message: "this engine runs no adaptive expert residency".to_owned(),
                }),
                None,
            ),
            Err(e) => (Err(engine_error(&e)), Some(e)),
        }
    });
    match r {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

/// Whether `peer` may ask the server to stop over `POST /shutdown`: only a
/// loopback peer — IPv4 loopback, `::1`, or an IPv4-mapped loopback address —
/// so a request from another machine cannot stop a server bound wider than
/// its operator meant. The signals need no check: the OS delivers them to
/// this process.
pub(crate) fn shutdown_allowed(peer: IpAddr) -> bool {
    match peer {
        IpAddr::V4(ip) => ip.is_loopback(),
        IpAddr::V6(ip) => {
            ip.is_loopback() || matches!(ip.to_ipv4_mapped(), Some(v4) if v4.is_loopback())
        }
    }
}

/// The 403 a route that is accepted only from this machine gives any other
/// peer: `what` is the route's act, `tail` what else makes the rule hold.
fn loopback_only(peer: IpAddr, what: &str, tail: &str) -> Result<(), ApiError> {
    if shutdown_allowed(peer) {
        return Ok(());
    }
    Err(ApiError {
        retry_after: false,
        param: None,
        code: 403,
        kind: "permission_error",
        message: format!("{what} is accepted only from this machine (a loopback peer){tail}"),
    })
}

/// The peer of a connection that cannot be read, as a 500.
fn peer_unread(e: &io::Error) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 500,
        kind: "server_error",
        message: format!("cannot read the connection's peer: {e}"),
    }
}

/// The gate of the routes that change what the server keeps of past requests
/// (`POST /cache/clear`, and the routes that make named caches): with no API
/// key a loopback peer alone passes, as for `POST /shutdown`, since a server
/// bound wider than its operator meant would otherwise let any machine on the
/// network drop a user's named caches; with keys the key's scope is the gate
/// ([`flag::ApiKeys::check`]) and any peer may pass. `keyed`: the server has
/// keys; `peer`: the connection's.
fn cache_write_gate(keyed: bool, peer: io::Result<SocketAddr>) -> Result<(), ApiError> {
    if keyed {
        return Ok(());
    }
    let peer = peer.map_err(|e| peer_unread(&e))?;
    loopback_only(
        peer.ip(),
        "changing the cache",
        " while the server has no API key (--api-key)",
    )
}

/// The routes that change the cache's own contents or its files: the clear, the fork of a named cache
/// and the cache files' save, load and delete. They take the same gates in the same order
/// ([`cache_write_gates`]).
const CACHE_WRITES: [&str; 5] = [
    "/cache/clear",
    "/cache/fork",
    "/cache/save",
    "/cache/load",
    "/cache/files/delete",
];

/// The gates of every route in [`CACHE_WRITES`], in their one order and run by their one owner: first
/// against a web page ([`cross_origin_gate`]: a foreign `Origin` is a 403 `cross_origin_write`, whatever
/// the peer), then against another machine ([`cache_write_gate`]: with no API key, a loopback peer
/// alone). With keys the key's scope is the gate (`admin`, [`flag::ApiKeys::check`]) and neither reads
/// anything. `keyed`: the server has keys; `peer`: the connection's.
fn cache_write_gates(
    keyed: bool,
    req: &Request,
    peer: io::Result<SocketAddr>,
) -> Result<(), ApiError> {
    cross_origin_gate(keyed, req)?;
    cache_write_gate(keyed, peer)
}

/// Whether `path` is a route that changes what the server keeps: the cache's
/// clear, fork, save, load and file delete ([`CACHE_WRITES`]), session cache
/// release (`/cache/release`), the slots' actions and the residency reset
/// ([`cross_origin_gate`]). `POST /shutdown` is among them for the origin rule,
/// and answers a loopback peer alone besides.
fn writes_state(path: &str) -> bool {
    CACHE_WRITES.contains(&path)
        || matches!(path, "/cache/release" | "/residency/reset" | "/shutdown")
        || path.starts_with("/slots/")
}

/// The first `Origin` of `req` that is neither this machine's nor this server's
/// own ([`http::origin_is_local`]): the web page a browser sent it for. `None`
/// for a local page, and for a client that is no browser and sends none.
fn foreign_origin(req: &Request) -> Option<&str> {
    let host = req.header("Host");
    req.headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("Origin"))
        .map(|(_, v)| v.as_str())
        .find(|origin| !http::origin_is_local(origin, host))
}

/// The first `Host` of `req` that a public DNS could answer for
/// ([`http::is_no_public_name`]), on a server `bound` to a loopback address,
/// which only this machine reaches. `None` for a request with no `Host`, and
/// on a server bound wider, which the network reaches by names of its own.
fn foreign_host(bound: SocketAddr, req: &Request) -> Option<&str> {
    if !shutdown_allowed(bound.ip()) {
        return None;
    }
    req.headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("Host"))
        .map(|(_, v)| v.as_str())
        .find(|host| !http::is_no_public_name(host))
}

/// The gate of the routes that show what the server holds or how it was started
/// ([`flag::shows_state`]: the slots' prompts, the engine's settings and the
/// model's path, the cache's names and counts) against a web page: with no API key, a
/// `GET` that carries a foreign `Origin` ([`foreign_origin`]) is refused (403,
/// `cross_origin_read`), and so is its preflight, where the browser asks for
/// one. A browser sends a page's `GET` to the page's own server with no
/// `Origin` and that server's name as the `Host`, so on a server `bound` to a
/// loopback address a `Host` that a public DNS could answer for is refused as well
/// (403, `foreign_host`; [`foreign_host`]). With keys the key's scope is the
/// gate, and a request with neither header passes. The connection loop runs it
/// ([`keep_alive`]), so every server on that loop has it, and its refusal
/// carries no `Access-Control-Allow-Origin`. Open to any page: the health
/// check, which a keyed server leaves public too; the model list and lookup,
/// which name a model and its context and no path, and which a chat page reads
/// to use the generating routes; and a stored response, whose id only the page
/// that made it was given: it is drawn from the system's random source
/// ([`State::random_id`]) and no route lists the ids.
fn cross_origin_read_gate(keyed: bool, bound: SocketAddr, req: &Request) -> Result<(), ApiError> {
    let reads = match req.method.as_str() {
        "GET" => true,
        // The preflight of a route that changes state is refused by `preflight`.
        "OPTIONS" => !writes_state(&req.path),
        _ => false,
    };
    if keyed || !reads || !flag::shows_state(&req.path) {
        return Ok(());
    }
    let refused = |kind, message| {
        Err(ApiError {
            retry_after: false,
            param: None,
            code: 403,
            kind,
            message,
        })
    };
    if let Some(origin) = foreign_origin(req) {
        return refused(
            "cross_origin_read",
            format!(
                "a request from the web page {origin:?} cannot read {} while the server has no \
                 API key (--api-key): it shows what the server holds or how it was started, and \
                 the page's origin is not this machine or this server; send the request from a \
                 client that sets no Origin, or set a key",
                req.path
            ),
        );
    }
    if let Some(host) = foreign_host(bound, req) {
        return refused(
            "foreign_host",
            format!(
                "a request for the host {host:?} cannot read {} while the server has no API key \
                 (--api-key) and is bound to {}: it shows what the server holds or how it was \
                 started, and is answered there under an IP address, localhost or a name under \
                 .localhost or .docker.internal; set a key, have a reverse proxy send such a Host, or bind \
                 another address (--host)",
                req.path,
                bound.ip()
            ),
        );
    }
    Ok(())
}

/// The gate of the routes that change state ([`writes_state`]) against a page whose own name resolves
/// to this machine: its `POST` carries that name as both `Origin` and `Host`, which
/// [`cross_origin_gate`] takes for the server's own page. With no API key, on a server `bound` to a
/// loopback address, a `Host` that a public DNS could answer for is refused (403, `foreign_host`;
/// [`foreign_host`]), its body unread. The connection loop runs it ([`keep_alive`]), and a start for
/// its `POST /shutdown` ([`answer_start`]). The generating routes are open to every page by design, so
/// the rule would keep nothing there.
fn foreign_host_write_gate(keyed: bool, bound: SocketAddr, req: &Request) -> Result<(), ApiError> {
    if keyed || req.method != "POST" || !writes_state(&req.path) {
        return Ok(());
    }
    match foreign_host(bound, req) {
        None => Ok(()),
        Some(host) => Err(ApiError {
            retry_after: false,
            param: None,
            code: 403,
            kind: "foreign_host",
            message: format!(
                "a request for the host {host:?} cannot change the cache, a slot or the server \
                 ({}) while the server has no API key (--api-key) and is bound to {}: it is \
                 answered there under an IP address, localhost or a name under .localhost or \
                 .docker.internal; set a key, have a reverse proxy send such a Host, or bind another address (--host)",
                req.path,
                bound.ip()
            ),
        }),
    }
}

/// The gate of the routes that change state ([`writes_state`]) against a web
/// page: with no API key, a request that carries an `Origin` header is a
/// browser's, sent for whatever page the operator has open, and is refused
/// (403, `cross_origin_write`) unless the origin is local
/// ([`http::origin_is_local`]). A request with no `Origin` is no browser's and
/// is not read further, so a client on the network keeps what it has; with
/// keys the key's scope is the gate and the header is not read. `keyed`: the
/// server has keys.
fn cross_origin_gate(keyed: bool, req: &Request) -> Result<(), ApiError> {
    if keyed {
        return Ok(());
    }
    match foreign_origin(req) {
        None => Ok(()),
        Some(origin) => Err(ApiError {
            retry_after: false,
            param: None,
            code: 403,
            kind: "cross_origin_write",
            message: format!(
                "a request from the web page {origin:?} cannot change the cache, a slot or the \
                 server while the server has no API key (--api-key): its origin is not this \
                 machine or this server; send the request from a client that sets no Origin, \
                 or set a key"
            ),
        }),
    }
}

/// The gates of `POST /shutdown` past the key check: a loopback peer alone
/// ([`loopback_only`]) and, with no key, no foreign page ([`cross_origin_gate`]).
/// The peer that passed them.
fn shutdown_gates(keyed: bool, req: &Request, w: &TcpStream) -> Result<SocketAddr, ApiError> {
    let peer = w.peer_addr().map_err(|e| peer_unread(&e))?;
    loopback_only(peer.ip(), "shutdown", "")?;
    cross_origin_gate(keyed, req)?;
    Ok(peer)
}

/// `POST /shutdown`, bloomery's own: the same orderly stop the first
/// `SIGINT`/`SIGTERM` begins, asked over HTTP — accepted only from a loopback
/// peer ([`shutdown_allowed`]), else a 403 saying so. The 200 reaches the
/// client before the stop does: the answer is sent first, then the end. A
/// `POST /shutdown` while a stop is already under way answers 200 again and
/// changes nothing.
fn post_shutdown(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let peer = match shutdown_gates(!state.api_keys.is_empty(), req, w) {
        Ok(peer) => peer,
        Err(e) => return send_error(w, req, &e),
    };
    let stop = Stop::Posted(peer);
    let began = state.shared.begin_stop(&stop);
    send_json(w, req, 200, &json!({ "status": "shutting down" }))?;
    if began {
        let _ = state.shared.end.send(End::Shutdown(stop));
    }
    Ok(true)
}

/// `POST /slots/{id}?action=…`, checked in llama-server's order: a save
/// directory, an integer id, the action, the file name, then that the id is
/// one of the slots'; last the slot itself, which must be free.
fn slot_action(state: &State, req: &Request, w: &mut TcpStream, id: &str) -> io::Result<bool> {
    if let Err(e) = cross_origin_gate(!state.api_keys.is_empty(), req) {
        return send_error(w, req, &e);
    }
    let Some(dir) = state.slot_save_path.clone() else {
        return send_error(
            w,
            req,
            &ApiError {
                retry_after: false,
                param: None,
                code: 501,
                kind: "not_supported_error",
                message: state.no_slot_dir("slots action", "slot save directory"),
            },
        );
    };
    let (id, action) = match slot_request(req, id, state.parallel) {
        Ok(a) => a,
        Err(e) => return send_error(w, req, &e),
    };
    let drops = matches!(action, SlotAction::Erase);
    let r = on_engine(state, Reserve::One(id), drops, move |slot| {
        slot_job(slot, id, &dir, action)
    });
    match r {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

/// Whether a slot action may name `f`: a plain file name ([`slotfile::valid_filename`]); on
/// `windows` none that may be another file's short name ([`slotfile::may_be_a_short_name`]); and, for
/// an action that `saves`, none that is a cache file's ([`slotfile::names_a_cache_file`]).
fn slot_file_name(f: &str, saves: bool, windows: bool) -> Result<(), ApiError> {
    if !slotfile::valid_filename(f) {
        return Err(invalid("Invalid filename").at("filename"));
    }
    if windows && slotfile::may_be_a_short_name(f) {
        return Err(invalid(format!(
            "Invalid filename: {f:?} has a \"~\" and a digit, as the short names Windows gives \
             other files do; name the slot's file without them"
        ))
        .at("filename"));
    }
    if saves && slotfile::names_a_cache_file(f) {
        return Err(invalid(format!(
            "Invalid filename: {f:?} is a cache file's name ({} ends every one, the restart \
             file's too) and the save would replace the cache; name the slot's file otherwise",
            cachefile::SUFFIX
        ))
        .at("filename"));
    }
    Ok(())
}

/// The slot id and the action with its file name; every refusal is a 400.
fn slot_request(req: &Request, id: &str, slots: usize) -> Result<(usize, SlotAction), ApiError> {
    let id: i64 = id.parse().map_err(|_| invalid("Invalid slot ID"))?;
    let action = req.query_value("action").unwrap_or_default();
    let filename = || -> Result<String, ApiError> {
        let b = body(req)?;
        let f = b
            .get("filename")
            .ok_or_else(|| invalid("'filename' is required").at("filename"))?
            .as_str()
            .ok_or_else(|| invalid("'filename' must be a string").at("filename"))?;
        slot_file_name(f, action == "save", cfg!(windows))?;
        Ok(f.to_owned())
    };
    let a = match action {
        "save" => SlotAction::Save(filename()?),
        "restore" => SlotAction::Restore(filename()?),
        "erase" => SlotAction::Erase,
        _ => return Err(invalid("Invalid action")),
    };
    match usize::try_from(id) {
        Ok(i) if i < slots => Ok((i, a)),
        _ => Err(invalid(format!(
            "Invalid slot ID {id}: the server runs slots 0 to {}",
            slots - 1
        ))),
    }
}

/// Runs a slot action on the selected slot and answers with llama-server's
/// object for it, and the engine error it met, which is fatal.
fn slot_job(
    slot: &mut Slot,
    id: usize,
    dir: &Path,
    action: SlotAction,
) -> (Result<Value, ApiError>, Option<EngineError>) {
    let t0 = Instant::now();
    match action {
        SlotAction::Erase => match slot.erase() {
            Ok(n) => {
                // llama-server's erase drops the slot's sequence and nothing else; so
                // does this one. The prompt cache stays, and the answer says so
                // (`POST /cache/clear` drops it).
                let (_, bytes, states) = slot.cache_states();
                let kept = json!({ "touched": false, "entries": states.len(), "bytes": bytes });
                (
                    Ok(json!({ "id_slot": id, "n_erased": n, "prompt_cache": kept })),
                    None,
                )
            }
            Err(e) => (Err(engine_error(&e)), Some(e)),
        },
        SlotAction::Save(f) => match slot.save(&dir.join(&f)) {
            Ok((n, bytes)) => (
                Ok(json!({
                    "id_slot": id,
                    "filename": f,
                    "n_saved": n,
                    "n_written": bytes,
                    "timings": { "save_ms": ms_since(t0) },
                })),
                None,
            ),
            // The slot's sequence cannot be written (it holds nothing, or the engine has no byte form
            // for it: an image): the request's, a 409 in the engine's words, the server up. A failure
            // of the file is the server's 500, and only the engine's own failure is fatal.
            Err(StateError::Format(why)) => (
                Err(ApiError {
                    retry_after: false,
                    param: None,
                    code: 409,
                    kind: "invalid_request_error",
                    message: format!("Unable to save slot: {why}"),
                }),
                None,
            ),
            Err(e) => state_error(e, "Unable to save slot", 500, "server_error"),
        },
        SlotAction::Restore(f) => match slot.restore(&dir.join(&f)) {
            Ok((n, bytes)) => (
                Ok(json!({
                    "id_slot": id,
                    "filename": f,
                    "n_restored": n,
                    "n_read": bytes,
                    "timings": { "restore_ms": ms_since(t0) },
                })),
                None,
            ),
            Err(e) => state_error(e, "Unable to restore slot", 400, "invalid_request_error"),
        },
    }
}

/// A refused engine is a 501, a failed one fatal (500), anything else `code`
/// with `what` before the reason. Only [`StateError::Engine`] ends the server: it is the
/// engine's own failure, which leaves its session in no defined state. What a request can
/// cause (a sequence with no byte form, a file the engine refuses or that ends short, a
/// slot that holds nothing) is [`StateError::Format`] or [`StateError::Io`] and leaves it up.
fn state_error(
    e: StateError,
    what: &str,
    code: u16,
    kind: &'static str,
) -> (Result<Value, ApiError>, Option<EngineError>) {
    match e {
        StateError::Unsupported(_) => (
            Err(ApiError {
                retry_after: false,
                param: None,
                code: 501,
                kind: "not_supported_error",
                message: e.to_string(),
            }),
            None,
        ),
        StateError::Engine(e) => (Err(engine_error(&e)), Some(e)),
        StateError::Full(_) => (Err(not_now(format!("{what}: {e}"))), None),
        StateError::Format(_) | StateError::Io(_) | StateError::NoRoom { .. } => (
            Err(ApiError {
                retry_after: false,
                param: None,
                code,
                kind,
                message: format!("{what}: {e}"),
            }),
            None,
        ),
    }
}

/// The prompt of `/completion`: text (BOS per `add_bos_token`), an id array, or a
/// mixed array whose strings are tokenized in place. A prompt object carrying
/// media, alone or in the array, is refused by that name in llama-server's words;
/// on an engine that takes images, so is the image token, which only a chat's
/// image part makes; and so is what the caller's rule refuses ([`Server::with_prompt_rule`]).
fn completion_prompt(state: &State, v: Option<&Value>) -> Result<Vec<u32>, ApiError> {
    let ids = completion_ids(state, v)?;
    if ids.is_empty() {
        return Err(invalid("the prompt is empty").at("prompt"));
    }
    if let Some(model) = &state.media {
        media::expand_prompt(&ids, &[], &**model).map_err(|e| media_error(&e, "prompt"))?;
    }
    state.hold_to_rule(&ids, "prompt")?;
    Ok(ids)
}

fn completion_ids(state: &State, v: Option<&Value>) -> Result<Vec<u32>, ApiError> {
    match v {
        Some(o) if carries_media(o) => Err(no_media().at("prompt")),
        Some(v @ (Value::String(_) | Value::Array(_))) => {
            prompt_ids(&*state.tok, "prompt", v, true)
        }
        _ => Err(invalid("'prompt' must be a string or an array of tokens").at("prompt")),
    }
}

fn no_media() -> ApiError {
    ::embed::input::no_media().into()
}

/// The field `k`, a string or an array of strings and token ids, as `tok`'s token ids, as
/// llama-server's `tokenize_mixed` reads it: each string encoded, each id checked against the
/// vocabulary. `special` gives the input's first element, when it is text, the vocabulary's
/// special tokens: its BOS first ([`Tokenizer::add_bos`]) and its EOS after it
/// ([`Tokenizer::add_eos`]). Any other type is a 400 naming `k` and the type it got.
fn prompt_ids(
    tok: &dyn Tokenizer,
    k: &str,
    v: &Value,
    special: bool,
) -> Result<Vec<u32>, ApiError> {
    let bos = if special {
        tok.bos_to_prepend().map_err(|e| engine_error(&e))?
    } else {
        None
    };
    ::embed::input::prompt_ids(
        k,
        v,
        |text| tok.encode(text),
        bos,
        (special && tok.add_eos()).then(|| tok.eos()),
        tok.n_vocab(),
    )
    .map_err(|e| ApiError::from(e).at(k))
}

/// Whether a prompt object carries media: a `multimodal_data` that holds
/// anything (`null` or an empty array, string or object holds nothing).
use ::embed::input::carries_media;

/// The last `/completion` object. `tokens` (the generated ids, the
/// end-of-generation one included) is llama.cpp's `return_tokens` field. A
/// whole answer that asked for probabilities carries every generated token's
/// entry in `completion_probabilities`; a stream's came with its chunks.
fn completion_final(
    state: &State,
    o: &Outcome,
    p: &GenParams,
    prompt: &Value,
    return_tokens: bool,
    slot: usize,
) -> Value {
    let mut v = json!({
        "content": if p.stream { "" } else { o.content.as_str() },
        "generated_text": o.content,
        "id_slot": slot,
        "stop": true,
        "model": state.alias,
        "tokens_predicted": o.timings.predicted_n,
        "tokens_evaluated": o.timings.n_prompt,
        "generation_settings": generation_settings(state, p),
        "prompt": prompt,
        "truncated": o.truncated,
        "stopped_eos": o.stop == genloop::StopKind::Eos,
        "stopped_word": o.stop == genloop::StopKind::Word,
        "stopped_limit": o.stop == genloop::StopKind::Limit,
        "stopping_word": o.stopping_word,
        "stop_type": o.stop.as_str(),
        "tokens_cached": o.timings.n_past,
        "timings": o.timings.to_json(),
    });
    if return_tokens {
        v["tokens"] = json!(o.tokens);
    }
    if !p.stream
        && let Some(ask) = &p.logprobs
    {
        v["completion_probabilities"] = Value::Array(ask.whole(&*state.tok));
    }
    v
}

fn sse(s: &mut EventStream<'_>, v: &Value) -> io::Result<()> {
    s.send(format!("data: {v}\n\n").as_bytes())
}

/// A 500 carrying `e`'s message.
fn engine_error(e: &dyn fmt::Display) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 500,
        kind: "server_error",
        message: e.to_string(),
    }
}

/// What a completion request runs, built by [`completion_plan`].
struct CompletionPlan {
    p: GenParams,
    /// The prompt as the engine is fed it.
    input: Prompt,
    /// The request's `prompt`, as the answer echoes it.
    prompt: Value,
    /// `return_tokens`: the answer carries the generated ids.
    return_tokens: bool,
}

/// The completion path's steps on a completion body: the sampling fields,
/// the prompt's ids ([`completion_prompt`]) and the think-span steps: the
/// budget, the loop guard and a call program (forced or watched), which
/// starts where the span ends. The span check reads the prompt's text (a
/// string prompt is its own, an id array's its decode) and the span ends
/// where the chat parser's does (a Qwen3-Coder call ends it too). Every
/// route that runs a completion builds its generation here.
fn completion_plan(state: &State, b: &Map<String, Value>) -> Result<CompletionPlan, ApiError> {
    let mut p = gen_params(state, b)?;
    let ids = completion_prompt(state, b.get("prompt"))?;
    let call = follows_reasoning(&p);
    let after_span = p
        .constraint
        .as_ref()
        .is_some_and(constrain::Constraint::follows_reasoning);
    let script_after_span = p
        .script
        .as_ref()
        .is_some_and(|s| s.scope == script::Scope::Answer);
    if p.reasoning_budget.is_some() || p.reasoning_loop || after_span || script_after_span {
        let text = match b.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            _ => state.tok.decode(&ids),
        };
        // A raw completion is no chat request for no thinking that carries tools.
        let off_calls = false;
        scanned_reasoning_budget(state, &mut p, &text, off_calls)?;
        gate_think_span(&mut p, &text);
        // A forced call's span ends at its close alone ([`ChatParser::following_reasoning`]).
        if let (ToolFormat::QwenXml(framing), false) = (state.tool_format, call) {
            p.think_split = ChatParser::with_tags(
                &text,
                ReasoningFormat::None,
                Some(Tools::QwenXml(framing, ParamKinds::default())),
                state.think,
            )
            .reading_specials(&*state.tok)
            .think;
        }
    }
    Ok(CompletionPlan {
        p,
        input: Prompt::from(ids),
        prompt: b.get("prompt").cloned().unwrap_or(Value::Null),
        return_tokens: get_b(b, "return_tokens")?.unwrap_or(false),
    })
}

/// [`completion_plan`] with the probabilities `/completion` renders:
/// `n_probs`, taken out of `b` first ([`logprobs::completion_ask`]) so the
/// shared steps' refusal stays every other route's; the plan's generation
/// carries what was asked.
fn completion_plan_logprobs(
    state: &State,
    b: &mut Map<String, Value>,
) -> Result<CompletionPlan, ApiError> {
    let ask = logprobs::completion_ask(b, state.info.n_vocab)?;
    let mut plan = completion_plan(state, b)?;
    plan.p.logprobs = ask;
    Ok(plan)
}

fn completion(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let plan = match gen_body(req).and_then(|mut b| completion_plan_logprobs(state, &mut b)) {
        Ok(x) => x,
        Err(e) => return send_error(w, req, &e),
    };
    let CompletionPlan {
        p,
        input,
        prompt,
        return_tokens,
    } = plan;
    if !p.stream {
        return match run_whole(state, &input, prompt.clone(), &p, req, w)? {
            Err(e) => send_error(w, req, &e),
            Ok((o, slot)) => send_json(
                w,
                req,
                200,
                &completion_final(state, &o, &p, &prompt, return_tokens, slot),
            ),
        };
    }
    let peer = os::try_clone(w)?;
    let mut stream: Option<EventStream<'_>> = None;
    let mut w_opt = Some(w);
    let tpt = p.timings_per_token;
    // The tokens whose entries went out with a chunk: each chunk carries the
    // tokens its event counts past them.
    let mut sent = 0;
    let r = {
        let mut sink = |ev: Event<'_>, slot: usize| -> io::Result<()> {
            if stream.is_none() {
                let w = w_opt
                    .take()
                    .ok_or_else(|| io::Error::other("stream writer taken"))?;
                stream = Some(EventStream::start(w, req, 200, "text/event-stream")?);
            }
            let s = stream
                .as_mut()
                .ok_or_else(|| io::Error::other("no stream"))?;
            let v = match ev {
                Event::Prompt(t) => json!({
                    "content": "", "stop": false, "id_slot": slot, "multimodal": false,
                    "prompt_progress": progress(t),
                }),
                Event::Text(text, _, t) => {
                    let mut v = json!({ "content": text, "stop": false, "id_slot": slot, "multimodal": false });
                    if tpt {
                        v["timings"] = t.to_json();
                    }
                    if let Some(ask) = &p.logprobs {
                        let entries = ask.entries(sent, t.predicted_n, &*state.tok);
                        sent = t.predicted_n;
                        if !entries.is_empty() {
                            v["completion_probabilities"] = Value::Array(entries);
                        }
                    }
                    v
                }
            };
            sse(s, &v)
        };
        run_gen(
            state,
            &req.path,
            &input,
            prompt.clone(),
            &p,
            Client::of(peer, req),
            &mut sink,
        )
    };
    finish_stream(req, stream, w_opt, r, |s, (o, slot)| {
        sse(
            s,
            &completion_final(state, o, &p, &prompt, return_tokens, *slot),
        )
    })
}

/// The one `prompt_progress` this server sends, once the prompt is evaluated:
/// `processed` is then what the cache holds of the prompt, all of it, as
/// llama-server's last progress event counts it (`slot.prompt.tokens.size()`).
/// `time_ms` is `prompt_ms`, which leaves the prompt cache's work
/// (`cache_ms`) out, as llama-server's progress clock starts after its slot's
/// cache work.
fn progress(t: &Timings) -> Value {
    json!({ "total": t.n_prompt, "cache": t.cache_n, "processed": t.n_prompt, "time_ms": t.prompt_ms })
}

/// Ends a stream: validation errors before the first byte go out as a plain
/// error response; an engine error mid-stream as an `error` event.
fn finish_stream<T>(
    req: &Request,
    stream: Option<EventStream<'_>>,
    w_opt: Option<&mut TcpStream>,
    r: Result<Result<T, GenError>, ApiError>,
    last: impl FnOnce(&mut EventStream<'_>, &T) -> io::Result<()>,
) -> io::Result<bool> {
    let mut stream = match (stream, w_opt) {
        (Some(s), _) => s,
        (None, Some(w)) => match &r {
            Err(e) => return send_error(w, req, e),
            Ok(Err(e)) => return send_error(w, req, &engine_error(e)),
            Ok(Ok(_)) => EventStream::start(w, req, 200, "text/event-stream")?,
        },
        (None, None) => return Ok(false),
    };
    match r {
        Ok(Ok(o)) => last(&mut stream, &o)?,
        Ok(Err(GenError::Client(e))) => return Err(e),
        Ok(Err(e)) => {
            let err = engine_error(&e);
            sse(&mut stream, &err.body())?;
        }
        Err(e) => sse(&mut stream, &e.body())?,
    }
    let reusable = stream.reusable();
    stream.finish()?;
    Ok(reusable)
}

struct ChatIds {
    id: String,
    created: u64,
    model: String,
}

impl ChatIds {
    /// `call_<index>_<request nonce>`: unique per call and per request, the same
    /// in every chunk that names the call.
    fn call_id(&self, index: usize) -> String {
        let nonce = self.id.strip_prefix("chatcmpl-").unwrap_or(&self.id);
        format!("call_{index}_{}", nonce.get(..16).unwrap_or(nonce))
    }

    fn tool_call(&self, c: &ToolCall) -> Value {
        json!({
            "id": self.call_id(c.index),
            "type": "function",
            "function": { "name": c.name, "arguments": c.arguments },
        })
    }

    /// The stream deltas for one parser step, in llama-server's order: reasoning,
    /// content, then the tool calls' pieces ([`CallPiece`]): a call's first
    /// delta carries its `index`, `id`, `type` and `function.name`, the next
    /// ones its `function.arguments` fragments.
    fn deltas(&self, d: &Message, pieces: &[CallPiece]) -> Vec<Value> {
        let mut out = Vec::new();
        if !d.reasoning.is_empty() {
            out.push(json!({ "reasoning_content": d.reasoning }));
        }
        if !d.content.is_empty() {
            out.push(json!({ "content": d.content }));
        }
        for piece in pieces {
            let call = match piece {
                CallPiece::Open { index, name } => json!({
                    "index": index,
                    "id": self.call_id(*index),
                    "type": "function",
                    "function": { "name": name, "arguments": "" },
                }),
                CallPiece::Args { index, text } => json!({
                    "index": index,
                    "function": { "arguments": text },
                }),
            };
            out.push(json!({ "tool_calls": [call] }));
        }
        out
    }

    fn chunk(&self, choices: Value) -> Value {
        json!({
            "choices": choices,
            "created": self.created,
            "id": self.id,
            "model": self.model,
            "object": "chat.completion.chunk",
        })
    }
}

/// OpenAI `finish_reason`: `tool_calls` when a call parsed and the generation
/// ended on EOS or a stop word (llama-server's rule), unless the stop word cut
/// the last call: that one is not the client's to run.
fn chat_finish_reason(o: &Outcome, parser: &ChatParser) -> &'static str {
    match o.stop.finish_reason() {
        "stop" if !parser.message().calls.is_empty() && !parser.ends_in_cut_call() => "tool_calls",
        r => r,
    }
}

/// The scan a chat request's output gets: none, or the markup of the
/// server's template (Muse Spark's, which also splits its reasoning, on every
/// turn); a request that asks for tool calls under a template
/// whose markup no parser reads is refused, never answered with the calls
/// left in `content`.
fn tool_scan(state: &State, b: &Map<String, Value>) -> Result<Option<Tools>, ApiError> {
    if !parses_tools(b) {
        // Muse Spark's reasoning is a message to `self`, which only its recipient scan splits out
        // (the template names no think tag), so a turn with no tools is scanned too.
        return Ok(match state.tool_format {
            ToolFormat::MuseSpark => Some(Tools::MuseSpark(crate::museatem::ToolNames::default())),
            // Inkling 2's thinking is a block of its own, which only its scan splits out; a
            // request that asks for no call gets the scan that reads none.
            ToolFormat::Inkling => Some(Tools::InklingText),
            _ => None,
        });
    }
    let tools = b.get("tools");
    // A parameter's schema past the bounds the scans read one within is refused by name.
    let unread = |e: ParamUnread| invalid(e.to_string()).at("tools");
    Ok(Some(match state.tool_format {
        ToolFormat::Dsml(spelling) => Tools::Dsml(spelling),
        ToolFormat::KvMarkup(spelling) => {
            Tools::KvMarkup(spelling, ArgTypes::try_of_tools(tools).map_err(unread)?)
        }
        ToolFormat::Hermes => Tools::Hermes,
        ToolFormat::QwenXml(framing) => {
            Tools::QwenXml(framing, ParamKinds::try_of_tools(tools).map_err(unread)?)
        }
        ToolFormat::MuseSpark => {
            Tools::MuseSpark(crate::museatem::ToolNames::try_of_tools(tools).map_err(unread)?)
        }
        ToolFormat::Mistral => Tools::Mistral,
        ToolFormat::Inkling => Tools::Inkling,
        ToolFormat::ErnieXml => Tools::ErnieXml(ArgTypes::try_of_tools(tools).map_err(unread)?),
        ToolFormat::ErgoCall => Tools::ErgoCall,
        ToolFormat::Unparsed => {
            return Err(ApiError {
                retry_after: false,
                param: None,
                code: 501,
                kind: "not_supported_error",
                message: "the chat template's tool-call markup has no parser in this server \
                          (DSML, GLM's and Solar's key/value markup, Hermes' and Qwen's XML, \
                          Muse's recipient markup, Mistral's [TOOL_CALLS], Inkling's blocks, ERNIE 5.5's \
                          XML and Amazon Ergo's <ctrl3> JSON are parsed): send \
                          the request without tools or with tool_choice \"none\""
                    .to_owned(),
            });
        }
    }))
}

/// A generation whose tool-call markup does not parse: the server's error,
/// as llama-server answers output its chat parser refuses.
fn tool_markup_error(e: &MarkupError) -> ApiError {
    ApiError {
        retry_after: false,
        param: None,
        code: 500,
        kind: "server_error",
        message: format!("tool-call markup: {e}"),
    }
}

/// The stderr line of a request whose tool calls are not held to its tools' schemas: how far
/// they are and why, as [`constrain::Asked::unheld`] says it. `tags` name the request's choices
/// as their other lines do ([`worker::req_tag`]). The answer has no field that says so. What it
/// quotes is the client's text: the characters that would end the line or show as another
/// text are escaped ([`crate::cachefile::plain`]) and it ends at [`UNHELD_CHARS`], so it is one
/// short line whatever the tools are.
fn unheld_calls_line(tags: &str, unheld: &str) -> String {
    let kept: String = unheld.chars().take(UNHELD_CHARS).collect();
    let mut said = crate::cachefile::plain(&kept);
    if unheld.chars().nth(UNHELD_CHARS).is_some() {
        said.push('…');
    }
    format!("bloomery-serve: request {tags}: {said}")
}

/// The most characters of a request's own note [`unheld_calls_line`] prints.
const UNHELD_CHARS: usize = 400;

/// The stderr line naming the blocks of an Inkling 2 reply that opened like a tool call and
/// named no function ([`ChatParser::unnamed_blocks`]), once per request, after the id the answer
/// carries. The answer holds them as `content`, as the model wrote them, and has no field that
/// says so.
fn unnamed_blocks_line(id: &str, path: &str, n: usize) -> String {
    format!(
        "bloomery-serve: request {id} {path}: {n} reply block(s) opened like a tool call but \
         named no function: sent as content as the model wrote them, not as calls"
    )
}

/// Prints [`unnamed_blocks_line`] for a request whose parsers read `n` such blocks in all; no
/// line for a clean reply.
fn note_unnamed_blocks(state: &State, id: &str, path: &str, n: usize) {
    if n > 0 {
        state.shared.note(unnamed_blocks_line(id, path, n));
    }
}

/// OpenAI's `usage` of a request's choices (each outcome and its slot): the
/// prompt once, as the first choice evaluated it, and every choice's
/// completion tokens.
fn usage(all: &[(Outcome, usize)]) -> Value {
    let completion: usize = all.iter().map(|(o, _)| o.timings.predicted_n).sum();
    let prompt = all.first().map(|(o, _)| &o.timings);
    let n_prompt = prompt.map_or(0, |t| t.n_prompt);
    json!({
        "completion_tokens": completion,
        "prompt_tokens": n_prompt,
        "total_tokens": completion + n_prompt,
        "prompt_tokens_details": { "cached_tokens": prompt.map_or(0, |t| t.cache_n) },
    })
}

/// The choices an OpenAI request asks for, its `n` (1 when unset), taken out
/// of `b` first so the shared steps' refusal of `n > 1` stays every other
/// route's. A request's choices queue together ([`Board::admits`]), so they
/// are at most the slots and the requests that may wait beside them; a count
/// below 1 or past that is a 400 naming `n`.
fn take_choices(state: &State, b: &mut Map<String, Value>) -> Result<usize, ApiError> {
    let most = state.parallel + state.depth;
    let n = get_i(b, "n")?.unwrap_or(1);
    b.remove("n");
    usize::try_from(n)
        .ok()
        .filter(|n| (1..=most).contains(n))
        .ok_or_else(|| {
            invalid(format!(
                "n must be between 1 and {most}, the {} slots and the {} requests that may wait \
                 beside them, not {n}",
                state.parallel, state.depth
            ))
            .at("n")
        })
}

/// The generation of each of `n` choices of `p`: choice `i` samples with
/// `p`'s seed plus `i`, so choice 0 is the request of one choice and a
/// seeded request repeats choice by choice, and logs its own probabilities.
fn choice_params(state: &State, p: &GenParams, n: usize) -> Vec<GenParams> {
    (0..n as u64)
        .map(|i| {
            let mut c = p.clone();
            c.sampling.seed = p.sampling.seed.wrapping_add(i);
            c.logprobs = p
                .logprobs
                .as_ref()
                .map(|a| logprobs::Ask::new(a.asked(), state.info.n_vocab));
            c
        })
        .collect()
}

/// What a chat request runs, built by [`chat_plan`].
struct ChatPlan {
    p: GenParams,
    /// The prompt as the engine is fed it.
    input: Prompt,
    /// The rendered prompt's text, as the answer's `prompt` echoes it.
    prompt: Value,
    /// The parser the output goes through.
    parser: ChatParser,
}

/// The prompt a chat body renders, by the chat template, and what the engine
/// is fed: its ids, each image expanded to its span ([`chat_prompt`]). Every
/// route that counts a chat request's input tokens counts these ids.
fn chat_input(state: &State, b: &Map<String, Value>) -> Result<(String, Prompt), ApiError> {
    let rendered = render_chat(state, b)?;
    let prompt = chat_prompt(state, &rendered)?;
    Ok((rendered.text, prompt))
}

/// The chat path's steps on a chat body, in one order, so the first error is
/// the same whichever API sent the request: the sampling fields, the
/// reasoning format (`format`, the request's `reasoning_format` on the chat
/// path; `None` takes the default), the prompt ([`chat_input`]), the
/// tool-call scan and the think-span budget and loop guard. The chat path and every API
/// converted onto it build their generation here.
fn chat_plan(
    state: &State,
    b: &Map<String, Value>,
    format: Option<&Value>,
) -> Result<ChatPlan, ApiError> {
    let mut p = gen_params(state, b)?;
    let format =
        ReasoningFormat::from_request(format).map_err(|e| invalid(e).at("reasoning_format"))?;
    let (text, input) = chat_input(state, b)?;
    let tools = tool_scan(state, b)?;
    scanned_reasoning_budget(state, &mut p, &text, thinking_off_calls(b)?)?;
    stop_after_answer(state, b, &mut p, &text);
    gate_think_span(&mut p, &text);
    let mut parser =
        ChatParser::with_tags(&text, format, tools, state.think).for_template(state.tool_format);
    if follows_reasoning(&p) {
        parser = parser.following_reasoning();
    }
    let mut parser = parser.reading_specials(&*state.tok);
    // A JSON document written inside Inkling 2's answer block is the whole reply: its program ends
    // it, so every byte is the document's, and a string of it that spells a block's end or header
    // is text.
    if state.tool_format == ToolFormat::Inkling
        && constrain::reply_kind(b) == constrain::ReplyKind::Document
        && text.ends_with(inkling::ANSWER)
    {
        parser = parser.verbatim_document();
    }
    // Without a reasoning split or tool scan, the guard still tracks the server's think tags.
    p.think_split.clone_from(&parser.think);
    Ok(ChatPlan {
        p,
        input,
        prompt: Value::String(text),
        parser,
    })
}

/// [`chat_plan`] with the probabilities the chat path renders: `logprobs` and
/// `top_logprobs`, taken out of `b` first ([`logprobs::chat_ask`]) so the
/// shared steps' refusal stays every other route's; the request's own
/// `reasoning_format`; the plan's generation carries what was asked.
fn chat_plan_logprobs(state: &State, b: &mut Map<String, Value>) -> Result<ChatPlan, ApiError> {
    let ask = logprobs::chat_ask(b, state.info.n_vocab)?;
    let b: &Map<String, Value> = b;
    let mut plan = chat_plan(state, b, b.get("reasoning_format"))?;
    plan.p.logprobs = ask;
    Ok(plan)
}

fn chat(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let parsed = gen_body(req)
        .map_err(fork::CacheError::from)
        .and_then(|mut b| {
            // A request that names a cache (`cache`) is the item after the
            // cache's conversation, or the whole conversation ([`fork`]).
            let cache = b.remove("cache");
            let asked = fork::resolve(state, cache.as_ref(), &mut b)?;
            let n = take_choices(state, &mut b)?;
            let plan = chat_plan_logprobs(state, &mut b)?;
            fork::check_prefix(asked.as_ref(), &plan.input)?;
            Ok((b, n, plan, asked.map(|a| a.ask())))
        });
    let (b, n, plan, ask) = match parsed {
        Ok(x) => x,
        Err(e) => return fork::send(w, req, &e),
    };
    let ChatPlan {
        p,
        input,
        prompt,
        parser,
    } = plan;
    let parser = if p.stream {
        parser.streaming_calls()
    } else {
        parser.keeping_cut_call()
    };
    // Each choice parses its own output.
    let mut parsers = vec![parser; n];
    let mut ps = choice_params(state, &p, n);
    if let Err(e) = scores::attach(&b, &mut ps) {
        return send_error(w, req, &e);
    }
    let ids_meta = ChatIds {
        id: format!("chatcmpl-{}", state.random_id()),
        created: unix_now(),
        model: b
            .get("model")
            .and_then(Value::as_str)
            .map_or_else(|| state.alias.clone(), str::to_owned),
    };
    let vocab = &*state.tok;
    if !p.stream {
        let all = match run_whole_choices_asking(state, &input, prompt, &ps, req, w, ask)? {
            Ok(all) => all,
            Err(e) => return send_error(w, req, &e),
        };
        let mut choices = Vec::with_capacity(n);
        for (i, ((o, _), parser)) in all.iter().zip(&mut parsers).enumerate() {
            if let Err(e) = parser
                .try_push(&o.content, &o.specials)
                .and_then(|_| parser.try_finish_at(o.cut()))
            {
                return send_error(w, req, &tool_markup_error(&e));
            }
            let lp = ps[i]
                .logprobs
                .as_ref()
                .map(|a| logprobs::chat_object(a.whole(vocab)));
            let mut choice = chat_choice(&ids_meta, i, o, parser, lp);
            if let Err(e) = scores::add(&ps[i], o, &mut choice) {
                return send_error(w, req, &e);
            }
            choices.push(choice);
        }
        let unnamed = parsers.iter().map(ChatParser::unnamed_blocks).sum();
        note_unnamed_blocks(state, &ids_meta.id, &req.path, unnamed);
        return send_json(w, req, 200, &chat_final(&ids_meta, choices, &all));
    }
    let peer = os::try_clone(w)?;
    let mut stream: Option<EventStream<'_>> = None;
    let mut w_opt = Some(w);
    let tpt = p.timings_per_token;
    // Markup that does not parse stops the generation (the sink fails) and
    // ends the stream with an error event instead of a dropped connection.
    let mut markup: Option<MarkupError> = None;
    // The tokens whose entries went out, a choice's own: a chunk's last delta
    // carries the tokens its event counts past them; an event that makes no
    // delta leaves its tokens to the next chunk that has one, the last chunk
    // what is left.
    let mut sent = vec![0; n];
    let r = {
        let meta = &ids_meta;
        let parsers = &mut parsers;
        let ps = &ps;
        let mut sink = |ev: Event<'_>, i: usize, _slot: usize| -> io::Result<()> {
            if stream.is_none() {
                let w = w_opt
                    .take()
                    .ok_or_else(|| io::Error::other("stream writer taken"))?;
                let mut s = EventStream::start(w, req, 200, "text/event-stream")?;
                open_choices(&mut s, meta, n)?;
                stream = Some(s);
            }
            let s = stream
                .as_mut()
                .ok_or_else(|| io::Error::other("no stream"))?;
            match ev {
                Event::Prompt(t) => {
                    let mut v = meta.chunk(json!([]));
                    v["prompt_progress"] = progress(t);
                    sse(s, &v)
                }
                Event::Text(text, specials, t) => {
                    let parser = &mut parsers[i];
                    let d = match parser.try_push(text, specials) {
                        Ok(d) => d,
                        Err(e) => {
                            markup = Some(e);
                            return Err(io::Error::other("tool-call markup does not parse"));
                        }
                    };
                    let deltas = meta.deltas(&d, &parser.take_pieces());
                    let last = deltas.len();
                    for (k, delta) in deltas.into_iter().enumerate() {
                        let mut v = meta.chunk(json!([{
                            "finish_reason": null, "index": i, "delta": delta,
                        }]));
                        if k + 1 == last
                            && let Some(ask) = &ps[i].logprobs
                        {
                            let entries = ask.entries(sent[i], t.predicted_n, vocab);
                            sent[i] = t.predicted_n;
                            if !entries.is_empty() {
                                v["choices"][0]["logprobs"] = logprobs::chat_object(entries);
                            }
                        }
                        if tpt {
                            v["timings"] = t.to_json();
                        }
                        sse(s, &v)?;
                    }
                    Ok(())
                }
            }
        };
        run_choices(
            state,
            &req.path,
            &input,
            prompt,
            ps,
            Client::asking(peer, req, ask),
            &mut sink,
        )
    };
    let r = match markup {
        Some(e) => Err(tool_markup_error(&e)),
        None => r,
    };
    let include_usage = p.include_usage;
    let opened = stream.is_some();
    finish_stream(req, stream, w_opt, r, |s, all| {
        if !opened {
            open_choices(s, &ids_meta, n)?;
        }
        let mut last = Value::Null;
        for (i, ((o, _), parser)) in all.iter().zip(&mut parsers).enumerate() {
            // The choice before this one finishes first.
            if !last.is_null() {
                sse(s, &last)?;
            }
            let d = match parser.try_finish_at(o.cut()) {
                Ok(d) => d,
                Err(e) => {
                    let e = tool_markup_error(&e);
                    return sse(s, &e.body());
                }
            };
            // The tokens no chunk carried yet go with the last delta, or with
            // the finishing chunk when the parser releases none.
            let mut left = ps[i]
                .logprobs
                .as_ref()
                .map(|a| a.entries(sent[i], o.timings.predicted_n, vocab))
                .filter(|e| !e.is_empty());
            let deltas = ids_meta.deltas(&d, &parser.take_pieces());
            let count = deltas.len();
            for (k, delta) in deltas.into_iter().enumerate() {
                let mut v =
                    ids_meta.chunk(json!([{ "finish_reason": null, "index": i, "delta": delta }]));
                if k + 1 == count
                    && let Some(e) = left.take()
                {
                    v["choices"][0]["logprobs"] = logprobs::chat_object(e);
                }
                sse(s, &v)?;
            }
            last = ids_meta.chunk(json!([{
                "finish_reason": chat_finish_reason(o, parser), "index": i, "delta": {},
            }]));
            if let Some(e) = left.take() {
                last["choices"][0]["logprobs"] = logprobs::chat_object(e);
            }
            if let Err(e) = scores::add(&ps[i], o, &mut last["choices"][0]) {
                return sse(s, &e.body());
            }
        }
        let unnamed = parsers.iter().map(ChatParser::unnamed_blocks).sum();
        note_unnamed_blocks(state, &ids_meta.id, &req.path, unnamed);
        if include_usage {
            sse(s, &last)?;
            last = ids_meta.chunk(json!([]));
            last["usage"] = usage(all);
        }
        if let Some((o, _)) = all.first() {
            last["timings"] = o.timings.to_json();
        }
        sse(s, &last)?;
        s.send(b"data: [DONE]\n\n")
    })
}

/// The chunks that open a chat stream: OpenAI opens each choice with its role.
fn open_choices(s: &mut EventStream<'_>, meta: &ChatIds, n: usize) -> io::Result<()> {
    for i in 0..n {
        sse(
            s,
            &meta.chunk(json!([{
                "finish_reason": null, "index": i,
                "delta": { "role": "assistant", "content": null },
            }])),
        )?;
    }
    Ok(())
}

/// One choice of the non-stream response, `index` its place among the
/// request's. `reasoning_content` and `tool_calls` appear only when
/// non-empty, as llama-server writes them; `logprobs`, the chat path's
/// probabilities object, only when the request asked for it.
fn chat_choice(
    meta: &ChatIds,
    index: usize,
    o: &Outcome,
    parser: &ChatParser,
    probs: Option<Value>,
) -> Value {
    let m = parser.message();
    let mut message = json!({ "role": "assistant", "content": m.content });
    if !m.reasoning.is_empty() {
        message["reasoning_content"] = json!(m.reasoning);
    }
    if !m.calls.is_empty() {
        message["tool_calls"] = m.calls.iter().map(|c| meta.tool_call(c)).collect();
    }
    let mut choice = json!({
        "finish_reason": chat_finish_reason(o, parser),
        "index": index,
        "message": message,
    });
    if let Some(lp) = probs {
        choice["logprobs"] = lp;
    }
    choice
}

/// The non-stream response: its `choices`, the `usage` of all of them
/// ([`usage`]) and the first choice's `timings`.
fn chat_final(meta: &ChatIds, choices: Vec<Value>, all: &[(Outcome, usize)]) -> Value {
    json!({
        "choices": choices,
        "created": meta.created,
        "model": meta.model,
        "object": "chat.completion",
        "usage": usage(all),
        "id": meta.id,
        "timings": all.first().map(|(o, _)| o.timings.to_json()),
    })
}

/// The fixture chat templates the tests below read, shared with `tests/qwenxml.rs`.
#[cfg(test)]
#[path = "../tests/common/fixture_templates.rs"]
mod fixture_templates;

/// The chat path's control-string gates: client text tokenizes as text on every fixture family.
#[cfg(test)]
#[path = "ctl_tests.rs"]
mod ctl_tests;

#[cfg(test)]
#[path = "jsonstart_tests.rs"]
mod jsonstart_tests;

/// What a client reads when the engine has no memory for its slot.
#[cfg(test)]
#[path = "slotfull_tests.rs"]
mod slotfull_tests;

/// Which templates take a message's text parts as the list the request sent, and the preparation the
/// Mistral 5 row's template is served with.
#[cfg(test)]
#[path = "typed_content_tests.rs"]
mod typed_content_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{
        ACCEPT_BACKOFF, EBADF, EFAULT, EINVAL, EMFILE, ENFILE, End, Engine, EngineProps, Park,
        Refusal, Reserve, ServeError, Server, SlotConfig, SlotQueue, Stop, ThinkingOff, Use,
        after_accept_error, argv_redacted, busy, cache_write_gate, carries_media, check_slots,
        content_text, deny_line, engine_object, loopback_only, media_error, needs_object_arguments,
        probe_thinking_off, shutdown_allowed,
    };
    use crate::caps::TemplateCaps;
    use crate::dsml::ToolFormat;
    use crate::engine::{
        AutotuneProps, DeviceProps, PickProps, PlacementProps, SamplerRefused, SamplingParams,
    };
    use crate::flag::{ApiKeys, Denied};
    use crate::inkling;
    use crate::media::{ExpandError, MediaError};
    use crate::reasoning::ThinkTags;
    use jinja::ChatTemplate;
    use serde_json::{Value, json};
    use std::io::{self, Read};
    use std::net::SocketAddr;
    use std::time::{Duration, Instant};

    /// The 400 for a prompt past the context names the `--ctx-size` that
    /// holds the prompt and the generation asked [FAIL-first: the message
    /// ends at the context's number]: the smallest power of two at least the
    /// prompt plus the request's positive `n_predict` (one token when it sets
    /// none or 0), and under several slots the flag a seat that splits it
    /// needs.
    #[test]
    fn the_over_context_hint_names_the_flag_that_holds_the_request() {
        use super::ctx_hint;
        let rows: [(usize, i64, usize, &str); 8] = [
            (5600, -1, 1, "; serve it with --ctx-size 8192"),
            (5600, 4000, 1, "; serve it with --ctx-size 16384"),
            (4096, -1, 1, "; serve it with --ctx-size 8192"),
            (4096, 0, 1, "; serve it with --ctx-size 8192"),
            (4095, -1, 1, "; serve it with --ctx-size 4096"),
            (4095, 1, 1, "; serve it with --ctx-size 4096"),
            (4095, 2, 1, "; serve it with --ctx-size 8192"),
            (
                5600,
                -1,
                2,
                "; serve it with --ctx-size 8192 (under --parallel 2, where the slots split the \
                 flag: --ctx-size 16384)",
            ),
        ];
        for (prompt, n_predict, slots, want) in rows {
            assert_eq!(
                ctx_hint(prompt, n_predict, slots),
                want,
                "{prompt} tokens, n_predict {n_predict}, {slots} slots"
            );
        }
        assert_eq!(
            ctx_hint(usize::MAX, i64::MAX, 1),
            "",
            "no power of two fits"
        );
    }

    /// Text parts join by newline, as one string `content` would carry them.
    /// Every other part is refused by name, wherever it stands in the array:
    /// a media part by its kind in llama-server's words, a part of any other
    /// type (or none) as an unsupported type, a text part whose `text` is not
    /// a string as such. Nothing is dropped.
    #[test]
    fn content_parts_join_text_and_refuse_the_rest_by_name() {
        let text = |t: &str| json!({"type": "text", "text": t});
        assert_eq!(
            content_text(&[text("a"), text("b")]).ok().as_deref(),
            Some("a\nb")
        );
        assert_eq!(content_text(&[text("hi")]).ok().as_deref(), Some("hi"));
        assert_eq!(content_text(&[]).ok().as_deref(), Some(""));
        let image = "image input is not supported: this server reads text only";
        let audio = "audio input is not supported: this server reads text only";
        let video = "video input is not supported: this server reads text only";
        let unsupported = "unsupported content[].type";
        let not_string = "content[].text must be a string";
        let refused = [
            (
                json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
                image,
            ),
            (
                json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}),
                audio,
            ),
            (
                json!({"type": "input_video", "input_video": {"url": "file:///v.mp4"}}),
                video,
            ),
            (
                json!({"type": "video_url", "video_url": {"url": "file:///v.mp4"}}),
                video,
            ),
            (json!({"type": "bogus"}), unsupported),
            (json!({"type": ""}), unsupported),
            (json!({"type": 7}), unsupported),
            (json!({"text": "a"}), unsupported),
            (json!("a"), unsupported),
            (json!({"type": "text", "text": 3}), not_string),
            (json!({"type": "text", "text": null}), not_string),
            (json!({"type": "text"}), not_string),
        ];
        for (part, message) in refused {
            for parts in [vec![part.clone()], vec![text("a"), part.clone(), text("b")]] {
                match content_text(&parts) {
                    Ok(t) => panic!("{part} accepted as {t:?}"),
                    Err(e) => {
                        assert_eq!((e.code, e.kind), (400, "invalid_request_error"), "{part}");
                        assert_eq!(e.message, message, "{part}");
                    }
                }
            }
        }
    }

    /// A `/completion` prompt object carries media when its `multimodal_data`
    /// holds anything; `null`, empty or absent carries none, and a prompt that
    /// is not an object carries none.
    #[test]
    fn prompt_media_is_a_non_empty_multimodal_data() {
        let with = |d: Value| json!({"prompt_string": "ab", "multimodal_data": d});
        for d in [json!(["AAAA"]), json!("AAAA"), json!({"a": 1}), json!(0)] {
            assert!(carries_media(&with(d.clone())), "{d}");
        }
        for d in [json!([]), json!(""), json!({}), Value::Null] {
            assert!(!carries_media(&with(d.clone())), "{d}");
        }
        for v in [
            json!({"prompt_string": "ab"}),
            json!("ab"),
            json!([1, 2]),
            json!(7),
        ] {
            assert!(!carries_media(&v), "{v}");
        }
    }

    /// Ollama's `/api/show` of the chat model: its template, what the file
    /// states (format, arch, quant), the served context under the arch, and
    /// `tools` and `vision` for a template whose tool markup the server parses
    /// and an engine that takes images.
    #[test]
    fn show_names_the_files_facts_and_capabilities() {
        struct Filed(crate::MockEngine);
        impl Engine for Filed {
            fn tokenizer(&self) -> Arc<dyn crate::Tokenizer> {
                self.0.tokenizer()
            }
            fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
                self.0.media_model()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), crate::EngineError> {
                self.0.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                out: Option<&mut [f32]>,
            ) -> Result<u32, crate::EngineError> {
                self.0.next(last, out)
            }
            fn reset(&mut self) -> Result<(), crate::EngineError> {
                self.0.reset()
            }
            fn ctx_max(&self) -> usize {
                self.0.ctx_max()
            }
            fn describe(&self) -> String {
                self.0.describe()
            }
            fn props_engine(&self) -> EngineProps {
                let model = crate::ModelProps {
                    format: Some("gguf".to_owned()),
                    arch: Some("qwen38".to_owned()),
                    quant: Some("q4_0".to_owned()),
                    ..crate::ModelProps::default()
                };
                EngineProps {
                    model: Some(model),
                    ..EngineProps::default()
                }
            }
        }
        let mut config = super::testserve::mock_config();
        config.chat_template = format!("{}{{#- to=commentary <|eom|> #}}", config.chat_template);
        let template = config.chat_template.clone();
        let engine = Filed(crate::MockEngine::new(64).with_media().0);
        let (addr, _state, _end) = super::testserve::spawn(Box::new(engine), config);
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/api/show", &[], r#"{"model":"mock"}"#);
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!({
                "template": template,
                "details": {
                    "format": "gguf",
                    "family": "qwen38",
                    "families": ["qwen38"],
                    "quantization_level": "q4_0",
                },
                "model_info": { (gguf::GENERAL_ARCHITECTURE): "qwen38", "qwen38.context_length": 64 },
                "capabilities": ["completion", "tools", "vision"],
            })
        );
    }

    /// `engine.ctx_verified` is the engine's verified context when it
    /// reports one, and absent when it does not: nothing is guessed.
    #[test]
    fn engine_object_carries_the_verified_context_only_when_reported() {
        let with = engine_object(&EngineProps {
            ctx_verified: Some(3001),
            ..EngineProps::default()
        });
        assert_eq!(with["ctx_verified"], 3001, "{with}");
        let without = engine_object(&EngineProps::default());
        assert!(without.get("ctx_verified").is_none(), "{without}");
    }

    /// `engine.autotune` lists the load's picks when the engine made them
    /// and is absent when it did not.
    #[test]
    fn engine_object_lists_the_autotune_picks() {
        let pick = PickProps {
            kernel: "mxfp8_gemv_mcol".to_owned(),
            signature: "rows=640 k=2560 m=5".to_owned(),
            way: "plain".to_owned(),
            from: "measured".to_owned(),
            rule_ns: 8060,
            way_ns: 7130,
        };
        let engine = engine_object(&EngineProps {
            autotune: Some(AutotuneProps {
                mode: "on".to_owned(),
                ms: 1500,
                picks: vec![pick],
            }),
            ..EngineProps::default()
        });
        assert_eq!(
            engine["autotune"],
            json!({"mode": "on", "ms": 1500, "picks": [{
                "kernel": "mxfp8_gemv_mcol", "signature": "rows=640 k=2560 m=5", "way": "plain",
                "from": "measured", "rule_ns": 8060, "way_ns": 7130,
            }]}),
            "{engine}"
        );
        assert!(
            engine_object(&EngineProps::default())
                .get("autotune")
                .is_none()
        );
    }

    /// Each device's `bytes` is the sum of its classes, a device with none
    /// sums to 0, and the classes and the cards' KV bytes stand beside it:
    /// the one place the `/props` placement renders its totals.
    #[test]
    fn placement_bytes_are_the_class_sums() {
        let device = |name: &str, classes: &[(&str, u64)]| DeviceProps {
            device: name.to_owned(),
            class_bytes: classes.iter().map(|&(k, b)| (k.to_owned(), b)).collect(),
            ..DeviceProps::default()
        };
        let engine = engine_object(&EngineProps {
            placement: Some(PlacementProps {
                devices: vec![
                    device("GPU0", &[("dense", 7), ("experts", 30), ("kv", 5)]),
                    device("CPU", &[("experts", 100)]),
                    device("GPU1", &[]),
                ],
                vram_kv_bytes: Some(5),
            }),
            ..EngineProps::default()
        });
        let devices = engine["placement"]["devices"].as_array().expect("devices");
        let bytes: Vec<(&str, u64)> = devices
            .iter()
            .map(|d| {
                (
                    d["device"].as_str().expect("a name"),
                    d["bytes"].as_u64().expect("bytes"),
                )
            })
            .collect();
        assert_eq!(bytes, [("GPU0", 42), ("CPU", 100), ("GPU1", 0)], "{engine}");
        assert_eq!(
            devices[0]["classes"],
            json!({"dense": 7, "experts": 30, "kv": 5})
        );
        assert_eq!(engine["placement"]["vram_kv_bytes"], 5);
        assert!(
            engine_object(&EngineProps::default())
                .get("placement")
                .is_none()
        );
    }

    /// A failed `accept` ends the server only when the listener no longer
    /// stands or the error is the listening socket's own; a client's aborted
    /// connection retries at once, running out of descriptors or memory, or
    /// failing twice in a row, backs off.
    #[test]
    fn accept_failures_end_the_server_only_with_the_listener() {
        let aborted = io::Error::from(io::ErrorKind::ConnectionAborted);
        assert_eq!(after_accept_error(&aborted, true, 0), Some(Duration::ZERO));
        assert_eq!(after_accept_error(&aborted, true, 1), Some(ACCEPT_BACKOFF));
        for raw in [EMFILE, ENFILE] {
            let e = io::Error::from_raw_os_error(raw);
            assert_eq!(after_accept_error(&e, true, 0), Some(ACCEPT_BACKOFF), "{e}");
        }
        let oom = io::Error::from(io::ErrorKind::OutOfMemory);
        assert_eq!(after_accept_error(&oom, true, 0), Some(ACCEPT_BACKOFF));
        assert_eq!(after_accept_error(&aborted, false, 0), None);
        for raw in [EBADF, EFAULT, EINVAL] {
            let e = io::Error::from_raw_os_error(raw);
            assert_eq!(after_accept_error(&e, true, 0), None, "{e}");
        }
    }

    /// A try-draw never jumps ahead of queued tickets: while any handed-out
    /// ticket is unserved the queue answers `None`; idle, it answers the
    /// ticket a waiting caller would have drawn.
    #[test]
    fn try_draw_refuses_while_a_ticket_waits() {
        let q = SlotQueue::default();
        assert_eq!(q.try_draw(), Some(0), "idle: the ticket is the holder's");
        assert_eq!(q.draw(), 1, "drawn after the try-drawn ticket");
        assert_eq!(q.draw(), 2);
        assert_eq!(
            q.try_draw(),
            None,
            "two tickets wait: a try must not jump ahead"
        );
        q.pass(1);
        assert_eq!(q.try_draw(), None, "one ticket still waits");
        q.pass(2);
        assert_eq!(q.try_draw(), Some(3), "idle again after every turn passed");
    }

    /// An answer's id is 32 hex digits, both halves of them new at each draw. Mutant: half the bytes
    /// drawn (`&mut bytes[..8]`).
    #[test]
    fn an_id_is_drawn_whole_at_each_request() {
        let (_addr, state, _ended) = super::testserve::spawn_keyed(crate::flag::ApiKeys::default());
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let id = state.random_id();
            assert!(
                id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()),
                "{id}"
            );
            let (first, second) = id.split_at(16);
            assert!(seen.insert(first.to_owned()), "{id}: a half came twice");
            assert!(seen.insert(second.to_owned()), "{id}: a half came twice");
        }
    }

    /// `POST /shutdown` is accepted only from a loopback peer: IPv4 loopback,
    /// `::1` and an IPv4-mapped loopback address pass; a LAN address, a
    /// public one and a mapped LAN one do not.
    #[test]
    fn shutdown_is_looped_back_only() {
        for ok in ["127.0.0.1", "127.255.255.254", "::1", "::ffff:127.0.0.1"] {
            let ip: std::net::IpAddr = ok.parse().unwrap();
            assert!(shutdown_allowed(ip), "{ip} is a loopback peer");
        }
        for no in [
            "192.168.1.5",
            "10.0.0.2",
            "172.16.0.9",
            "8.8.8.8",
            "2001:4860:4860::8888",
            "::ffff:192.168.1.5",
        ] {
            let ip: std::net::IpAddr = no.parse().unwrap();
            assert!(!shutdown_allowed(ip), "{ip} is not a loopback peer");
        }
    }

    /// The routes that change the cache take the loopback rule `/shutdown`
    /// has when the server has no API key, with the same refusal: a loopback
    /// peer passes, any other is a 403 saying the route is accepted only from
    /// this machine, an unreadable peer is a 500; with keys any peer passes
    /// (the key's scope is the gate). Mutants: the gate passing a LAN peer, the
    /// keyed server gated by its peer, the refusal naming another code.
    #[test]
    fn cache_changes_are_looped_back_without_a_key() {
        let at =
            |ip: &str| -> io::Result<SocketAddr> { Ok(SocketAddr::new(ip.parse().unwrap(), 5)) };
        for ok in ["127.0.0.1", "::1", "::ffff:127.0.0.1"] {
            assert!(cache_write_gate(false, at(ok)).is_ok(), "{ok}");
        }
        for no in ["192.168.1.5", "10.0.0.2", "8.8.8.8", "::ffff:192.168.1.5"] {
            let e = cache_write_gate(false, at(no)).expect_err(no);
            assert_eq!((e.code, e.kind), (403, "permission_error"), "{no}");
            assert!(
                e.message
                    .contains("accepted only from this machine (a loopback peer)"),
                "{no}: {}",
                e.message
            );
            assert!(
                cache_write_gate(true, at(no)).is_ok(),
                "{no}: a key opens it"
            );
        }
        let gone = || Err(io::Error::from(io::ErrorKind::NotConnected));
        let e = cache_write_gate(false, gone()).expect_err("no peer");
        assert_eq!(e.code, 500);
        assert!(cache_write_gate(true, gone()).is_ok(), "keys need no peer");
        // /shutdown's own refusal is the same sentence for the same peer.
        let e = loopback_only("192.168.1.5".parse().unwrap(), "shutdown", "").expect_err("LAN");
        assert_eq!(
            e.message,
            "shutdown is accepted only from this machine (a loopback peer)"
        );
    }

    /// What a refused reservation says holds the slots: a request running on
    /// a slot it wants (a count of them when several), an action still
    /// running on one, or requests queued for a slot, which the board
    /// serves first; and the 503 asks the client to retry. Mutants: the one
    /// message for every cause; `retry_after` false.
    #[test]
    fn a_busy_reservation_says_what_holds_the_slots() {
        use crate::media::Held;
        use crate::sched::{Board, FifoPicker};
        let none = Held::default();
        let board = || -> Board<u32, u32> { Board::new(2, 4, Box::new(FifoPicker)) };

        let mut b = board();
        b.enqueue(none.clone(), 1).expect("queues");
        assert_eq!(b.admit(|_| &none, None).len(), 1, "slot 0 runs it");
        let e = busy(&b, Reserve::One(0));
        assert_eq!(
            (e.code, e.retry_after, e.message.as_str()),
            (503, true, "slot 0 is processing a request")
        );
        let e = busy(&b, Reserve::All);
        assert_eq!(
            e.message, "slot 0 is processing a request",
            "slot 1 is free"
        );
        b.enqueue(none.clone(), 2).expect("queues");
        assert_eq!(b.admit(|_| &none, None).len(), 1, "slot 1 runs it");
        assert_eq!(
            busy(&b, Reserve::All).message,
            "slots 0 and 1 are processing requests"
        );

        // An action holds slot 1; another wants it.
        let mut b = board();
        b.reserve(Reserve::One(1), 9).expect("free");
        let e = busy(&b, Reserve::One(1));
        assert!(
            e.message
                .starts_with("slot 1 is held by another cache or slot action"),
            "{}",
            e.message
        );
        assert!(e.retry_after);

        // Requests wait for the free slot a reservation wants: they go first.
        let mut b = board();
        for ticket in 0..4 {
            b.enqueue(none.clone(), ticket).expect("queues");
        }
        assert_eq!(b.admit(|_| &none, None).len(), 2, "two slots, two run");
        b.release(1);
        assert_eq!(b.reserve(Reserve::One(1), 5), Err(Refusal::Busy));
        let e = busy(&b, Reserve::One(1));
        assert_eq!(b.slots()[1].state, Use::Free);
        assert_eq!(
            (e.code, e.retry_after, e.message.as_str()),
            (
                503,
                true,
                "2 requests wait for a slot, and an action does not go ahead of them"
            )
        );
        let mut b = board();
        b.enqueue(none.clone(), 1).expect("queues");
        assert_eq!(b.reserve(Reserve::One(0), 5), Err(Refusal::Busy));
        assert_eq!(
            busy(&b, Reserve::One(0)).message,
            "a request waits for a slot, and an action does not go ahead of it"
        );
    }

    /// One HTTP/1.0 request over a fresh connection, the integration
    /// harness's client shape copied in (a unit test cannot reach
    /// `tests/common`): the server closes after its answer, so the body is
    /// whatever arrives before that.
    fn roundtrip(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
        super::testserve::roundtrip(addr, method, path, &[], body)
    }

    /// The live view's copy of a server (`live_now`): a request that ended
    /// is listed with how it ended and its counts, its slot is idle again,
    /// the throughput is the `/metrics` totals', and a stop shows as one.
    #[test]
    fn the_live_view_copies_the_server() {
        use crate::live::{Ending, Phase, Status};
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let now = super::live_now(&state);
        assert_eq!(now.status, Status::Ready);
        assert!(now.requests.is_empty());
        assert_eq!(now.room, state.room());

        let (status, body) = roundtrip(
            addr,
            "POST",
            super::path::COMPLETION,
            r#"{"prompt":"ab","n_predict":3}"#,
        );
        assert_eq!(status, 200, "{body}");
        let now = super::live_now(&state);
        assert_eq!(now.slots.len(), 1);
        assert_eq!(now.slots[0].phase, Phase::Idle);
        assert_eq!(now.requests.len(), 1, "the request that ended");
        let done = &now.requests[0];
        assert!(matches!(done.ending, Ending::Done(_)), "{:?}", done.ending);
        assert!(done.timings.predicted_n > 0 && done.timings.n_prompt > 0);
        let stats = super::relock(&state.shared.stats);
        assert!(now.decode_rate > 0.0);
        assert_eq!(now.decode_rate.to_bits(), stats.decode_rate().to_bits());
        assert_eq!(now.prompt_rate.to_bits(), stats.prompt_rate().to_bits());
        assert_eq!(
            (now.cached, now.evaluated),
            (stats.n_prompt_cached_total, stats.n_prompt_total)
        );
        drop(stats);

        let (status, body) = roundtrip(addr, "POST", "/shutdown", "");
        assert_eq!(status, 200, "{body}");
        assert_eq!(super::live_now(&state).status, Status::Stopping);
    }

    /// `POST /shutdown` over a real socket: the 200 with its body reaches the
    /// client first, the end channel carries the shutdown naming a loopback
    /// peer, a second post answers 200 and changes nothing, and a generation
    /// request after it is a 503 naming the shutdown (pinned: the listener
    /// stands while the stop runs — the exit belongs to `run`, which no test
    /// enters — so the refusal the client reads is the gate's 503, not a
    /// refused connection). The engine thread leaves its loop on its own; the
    /// engine it leaves is the process exit's.
    #[test]
    fn posted_shutdown_stops_the_server() {
        let (addr, state, ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );

        let (status, body) = roundtrip(addr, "POST", "/shutdown", "");
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, r#"{"status":"shutting down"}"#, "the 200's body");

        match ended.recv_timeout(Duration::from_secs(5)) {
            Ok(End::Shutdown(Stop::Posted(peer))) => {
                assert!(peer.ip().is_loopback(), "the stop names its peer: {peer}")
            }
            Ok(_) => panic!("the end channel carried another end"),
            Err(e) => panic!("the end channel carries no shutdown: {e}"),
        }

        let (status, body) = roundtrip(addr, "POST", "/shutdown", "");
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, r#"{"status":"shutting down"}"#);
        assert!(
            ended.recv_timeout(Duration::from_millis(200)).is_err(),
            "a second post changes nothing: no second end"
        );

        let chat = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":4}"#;
        let (status, body) = roundtrip(addr, "POST", "/v1/chat/completions", chat);
        assert_eq!(status, 503, "{body}");
        let v: Value = serde_json::from_str(&body).expect("the 503's body is JSON");
        let message = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("shutting down") && message.contains("no new request is admitted"),
            "the 503 names the shutdown: {message}"
        );

        assert!(
            state.shared.wait_loop_end(Duration::from_secs(5)),
            "the engine thread leaves its loop once the stop reaches it"
        );
    }

    /// `logprobs` asks for probabilities as a bool on the chat path and as a
    /// count on OpenAI's text completion path. `/completion` reads its
    /// probabilities from `n_probs`, so any `logprobs` but `false` is a 400
    /// naming the field there; the chat path serves the bool
    /// ([`super::logprobs`]'s tests) and refuses the count form by name;
    /// `false` and `null` are absent.
    #[test]
    fn logprobs_in_either_form_is_refused_by_name() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let chat = |lp: &str| {
            format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":1,"logprobs":{lp}}}"#
            )
        };
        let completion = |lp: &str| format!(r#"{{"prompt":"ab","max_tokens":1,"logprobs":{lp}}}"#);
        for (lp, path, body) in [
            ("true", "/completion", completion("true")),
            ("5", "/completion", completion("5")),
            ("0", "/completion", completion("0")),
            ("5", "/v1/chat/completions", chat("5")),
            ("0", "/v1/chat/completions", chat("0")),
        ] {
            let (status, text) = roundtrip(addr, "POST", path, &body);
            assert_eq!(status, 400, "{path} logprobs {lp}: {text}");
            assert!(
                text.contains("logprobs"),
                "{path} logprobs {lp}: the 400 names the field: {text}"
            );
        }
        for (path, body) in [
            ("/completion", completion("false")),
            ("/completion", completion("null")),
            ("/v1/chat/completions", chat("false")),
        ] {
            let (status, text) = roundtrip(addr, "POST", path, &body);
            assert_eq!(status, 200, "{path}: {text}");
        }
    }

    /// A vocabulary that names no BOS serves where it adds none: `/tokenize` puts nothing before a
    /// text and `bos_token` is empty text. Where it adds a BOS and names none, a text prompt is
    /// refused by name, not started with another id.
    #[test]
    fn a_vocabulary_with_no_bos_serves_only_where_it_adds_none() {
        for add_bos in [false, true] {
            let (addr, _state, _ended) = super::testserve::spawn(
                Box::new(crate::MockEngine::new(64).with_no_bos(add_bos)),
                super::testserve::mock_config(),
            );
            let (status, props) = roundtrip(addr, "GET", "/props", "");
            assert_eq!(status, 200, "{props}");
            let props: Value = serde_json::from_str(&props).expect("JSON");
            assert_eq!(props["bos_token"], "", "add_bos {add_bos}");
            let ids = |body: &str| roundtrip(addr, "POST", "/tokenize", body);
            let (status, plain) = ids(r#"{"content": "ab"}"#);
            assert_eq!(status, 200, "{plain}");
            let (status, special) = ids(r#"{"content": "ab", "add_special": true}"#);
            if add_bos {
                assert_eq!(status, 500, "{special}");
                assert!(special.contains("adds a BOS"), "{special}");
                assert!(special.contains("names no BOS token"), "{special}");
            } else {
                assert_eq!(status, 200, "{special}");
                assert_eq!(special, plain);
            }
        }
    }

    /// `/tokenize` takes `content` as a string or an array of strings and
    /// token ids, read as a `/completion` prompt is, with the BOS only under
    /// `add_special` and only before text; an absent `content` and any other
    /// type (`null` included) are a 400 naming it. `/detokenize` without
    /// `tokens` is a 400 naming it.
    #[test]
    fn tokenize_content_is_a_prompt_and_absent_is_a_400() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64).with_bos()),
            super::testserve::mock_config(),
        );
        let tokens = |body: Value| {
            let (status, text) = roundtrip(addr, "POST", "/tokenize", &body.to_string());
            assert_eq!(status, 200, "{body}: {text}");
            serde_json::from_str::<Value>(&text).expect("JSON")["tokens"].clone()
        };
        let bos = crate::engine::Tokenizer::bos(&crate::mock::BosTokenizer).expect("a BOS");
        let ab = tokens(json!({"content": "ab"}));
        let ab_ids: Vec<u64> = ab
            .as_array()
            .expect("tokens")
            .iter()
            .map(|x| x.as_u64().expect("an id"))
            .collect();
        assert!(!ab_ids.is_empty(), "{ab}");
        assert_eq!(tokens(json!({"content": ["ab"]})), ab);
        assert_eq!(tokens(json!({"content": ab_ids})), ab);
        assert_eq!(tokens(json!({"content": ["a", ab_ids[1]]})), ab);
        let mut with_bos = vec![bos as u64];
        with_bos.extend(&ab_ids);
        assert_eq!(
            tokens(json!({"content": "ab", "add_special": true})),
            json!(with_bos)
        );
        assert_eq!(
            tokens(json!({"content": ["ab"], "add_special": true})),
            json!(with_bos)
        );
        assert_eq!(
            tokens(json!({"content": ab_ids.clone(), "add_special": true})),
            ab,
            "no BOS before a prompt that starts with an id"
        );
        assert_eq!(
            tokens(json!({"content": "", "add_special": true})),
            json!([bos])
        );
        let refused = [
            ("/tokenize", json!({}), "'content' is required".to_string()),
            (
                "/tokenize",
                json!({"add_special": true}),
                "'content' is required".to_string(),
            ),
            ("/detokenize", json!({}), "'tokens' is required".to_string()),
            (
                "/tokenize",
                json!({"content": ["ab", {"multimodal_data": ["x"]}]}),
                "Multimodal data provided, but model does not support multimodal requests."
                    .to_string(),
            ),
        ]
        .into_iter()
        .chain(
            [
                (json!(5), "a number"),
                (json!({"text": "ab"}), "an object"),
                (json!(true), "a boolean"),
                (Value::Null, "null"),
            ]
            .into_iter()
            .map(|(content, got)| {
                (
                    "/tokenize",
                    json!({ "content": content }),
                    format!(
                        "content must be a string or an array of strings and token ids, not {got}"
                    ),
                )
            }),
        );
        for (path, body, want) in refused {
            let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
            assert_eq!(status, 400, "{path} {body}: {text}");
            assert_eq!(message_of(&text), want, "{path} {body}");
        }
    }

    #[test]
    fn generation_settings_keep_widened_f32_json_text() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let body = json!({
            "prompt": "ab", "n_predict": 1,
            "temperature": 0.8, "top_p": 0.9, "min_p": 0.1,
            "repeat_penalty": 1.1, "presence_penalty": -0.3, "frequency_penalty": 0.7,
            "logit_bias": {"7": 0.8, "8": -0.3},
        });
        let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
        assert_eq!(status, 200, "{text}");
        let reply: Value = serde_json::from_str(&text).expect("the completion is JSON");
        for (field, want) in [
            ("temperature", "0.800000011920929"),
            ("top_p", "0.8999999761581421"),
            ("min_p", "0.10000000149011612"),
            ("repeat_penalty", "1.100000023841858"),
            ("presence_penalty", "-0.30000001192092896"),
            ("frequency_penalty", "0.699999988079071"),
        ] {
            assert_eq!(
                reply["generation_settings"][field].to_string(),
                want,
                "{field}"
            );
        }
        assert_eq!(
            reply["generation_settings"]["logit_bias"].to_string(),
            r#"[{"bias":0.800000011920929,"token":7},{"bias":-0.30000001192092896,"token":8}]"#,
        );
    }

    /// A `temperature`, `top_p` or `min_p` whose `f32` is not finite (`1e39`
    /// is a finite JSON number and an infinite `f32`) is a 400 naming the
    /// field and "a finite number", where the sampler would refuse it and the
    /// request would run greedy. A finite value, whatever its range, is taken
    /// as it was, and a field of another type is a 400 naming it
    /// ([`a_field_of_another_type_is_a_400_naming_the_type_it_takes`]).
    #[test]
    fn non_finite_sampling_fields_are_refused_by_name() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let ask = |field: &str, value: &str| {
            let body = format!(r#"{{"prompt":"ab","n_predict":1,"{field}":{value}}}"#);
            roundtrip(addr, "POST", "/completion", &body)
        };
        for field in ["temperature", "top_p", "min_p"] {
            for value in ["1e39", "-1e39", "1e999"] {
                let (status, text) = ask(field, value);
                assert_eq!(status, 400, "{field} {value}: {text}");
                let v: Value = serde_json::from_str(&text).expect("the 400's body is JSON");
                let message = v["error"]["message"].as_str().unwrap_or_default();
                assert!(
                    message.contains(field) && message.contains("a finite number"),
                    "{field} {value}: the 400 names the field and the rule: {message}"
                );
            }
            // PIN(2026-10-09): a field of another type (`"hot"`) is a 400, no longer read as absent.
            for value in ["0.5", "-1", "3e38", "null"] {
                let (status, text) = ask(field, value);
                assert_eq!(status, 200, "{field} {value}: {text}");
            }
        }
    }

    /// The samplers beyond top-k, top-p, min-p, temperature and the penalties take their fields
    /// at any value of their type, clamped as llama-server's schema does (`mirostat` to 0..=2,
    /// `xtc_probability` and `xtc_threshold` to 0..=1, `dry_base` below 1 its default), echo them
    /// in `generation_settings` as the sampler gets them, and refuse what llama-server's schema
    /// refuses: `dry_allowed_length` or `dry_penalty_last_n` below 0, a `dry_sequence_breakers`
    /// that is not a non-empty array of strings, a field of another type.
    #[test]
    fn the_new_samplers_take_their_fields_as_llama_server_does() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let ask = |extra: Value| {
            let mut body = json!({"prompt": "ab", "n_predict": 1});
            for (k, v) in extra.as_object().expect("an object") {
                body[k] = v.clone();
            }
            roundtrip(addr, "POST", "/completion", &body.to_string())
        };
        let settings = |extra: Value| -> Value {
            let (status, text) = ask(extra.clone());
            assert_eq!(status, 200, "{extra}: {text}");
            let v: Value = serde_json::from_str(&text).expect("JSON");
            v["generation_settings"].clone()
        };
        // The settings carry the f32 the sampler gets, widened (see
        // `generation_settings_keep_widened_f32_json_text`).
        let widen = |v: &Value| match v.as_f64() {
            Some(x) if v.is_f64() => json!(f64::from(x as f32)),
            _ => v.clone(),
        };
        // What was refused until now: each is a 200, and the settings carry what was sent.
        for (k, v) in [
            ("typical_p", json!(0.9)),
            ("mirostat", json!(1)),
            ("mirostat", json!(2)),
            ("dry_multiplier", json!(0.8)),
            ("dry_multiplier", json!(-0.5)),
            ("xtc_probability", json!(0.5)),
            ("top_n_sigma", json!(1.0)),
            ("dynatemp_range", json!(0.5)),
        ] {
            let g = settings(json!({ k: v }));
            if k != "dry_multiplier" {
                assert_eq!(g[k], widen(&v), "{k}");
            }
        }
        let chat = json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 1,
            "typical_p": 0.9});
        let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &chat.to_string());
        assert_eq!(status, 200, "{text}");
        let off = json!({
            "typical_p": 1.0, "mirostat": 0, "mirostat_tau": 5.0, "mirostat_eta": 0.1,
            "dry_multiplier": 0.0, "dry_base": 1.75, "dry_allowed_length": 2,
            "dry_penalty_last_n": 64, "dry_sequence_breakers": ["\n", ":", "\"", "*"],
            "xtc_probability": 0.0, "xtc_threshold": 0.1, "top_n_sigma": -1.0,
            "dynatemp_range": 0.0, "dynatemp_exponent": 1.0,
        });
        let g = settings(off.clone());
        for (k, want) in off.as_object().expect("an object") {
            assert_eq!(g[k], widen(want), "{k}");
        }
        // DRY on reports its values and the breakers as sent; mirostat turns it off.
        let g = settings(json!({
            "dry_multiplier": 0.8, "dry_base": 2.0, "dry_allowed_length": 3,
            "dry_penalty_last_n": 128, "dry_sequence_breakers": ["abc", "x"],
        }));
        assert_eq!(g["dry_multiplier"], json!(0.800000011920929));
        assert_eq!(g["dry_base"], json!(2.0));
        assert_eq!(g["dry_allowed_length"], json!(3));
        assert_eq!(g["dry_penalty_last_n"], json!(128));
        assert_eq!(g["dry_sequence_breakers"], json!(["abc", "x"]));
        let g = settings(json!({"dry_multiplier": 0.8, "mirostat": 2}));
        assert_eq!(g["dry_multiplier"], json!(0.0));
        assert_eq!(g["mirostat"], json!(2));
        // The clamps: mirostat to 0..=2, XTC to 0..=1, DRY's base below 1 its default.
        let g = settings(json!({"mirostat": 7, "xtc_probability": 2.5, "xtc_threshold": -3.0}));
        assert_eq!(g["mirostat"], json!(2));
        assert_eq!(g["xtc_probability"], json!(1.0));
        assert_eq!(g["xtc_threshold"], json!(0.0));
        let g = settings(json!({"mirostat": -1, "dry_multiplier": 1.0, "dry_base": 0.5}));
        assert_eq!(g["mirostat"], json!(0));
        assert_eq!(g["dry_base"], json!(1.75));
        // Values outside the neutral range, null, and the secondary fields at any value.
        for extra in [
            json!({"typical_p": 1.5}),
            json!({"top_n_sigma": 0.0}),
            json!({"dynatemp_range": -1.0}),
            json!({"mirostat_tau": 9.0, "dry_base": 0.5, "xtc_threshold": 0.9}),
            json!({"typical_p": null, "dry_sequence_breakers": null}),
        ] {
            let (status, text) = ask(extra.clone());
            assert_eq!(status, 200, "{extra}: {text}");
        }
        for (extra, want) in [
            (
                json!({"dry_allowed_length": -1}),
                format!(
                    "dry_allowed_length must be an integer in 0..={}, as llama-server takes it, not -1",
                    i32::MAX
                ),
            ),
            (
                json!({"dry_penalty_last_n": -1}),
                format!(
                    "dry_penalty_last_n must be an integer in 0..={}, as llama-server takes it, not -1",
                    i32::MAX
                ),
            ),
            (
                json!({"dry_sequence_breakers": []}),
                "dry_sequence_breakers must be a non-empty array of strings, as llama-server takes it".to_string(),
            ),
            (
                json!({"dry_sequence_breakers": ["a", 1]}),
                "dry_sequence_breakers must be a non-empty array of strings, as llama-server takes it".to_string(),
            ),
            (
                json!({"dynatemp_exponent": "1"}),
                "dynatemp_exponent must be a number, not a string".to_string(),
            ),
            (
                json!({"typical_p": "0.9"}),
                "typical_p must be a number, not a string".to_string(),
            ),
        ] {
            let (status, text) = ask(extra.clone());
            assert_eq!(status, 400, "{extra}: {text}");
            assert_eq!(message_of(&text), want, "{extra}");
        }
    }

    /// The error message of a 400 answer.
    fn message_of(text: &str) -> String {
        serde_json::from_str::<Value>(text).expect("the answer is JSON")["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// A field sent with a type it does not take is a 400 naming the field,
    /// the type it takes and the type it got, on every route that reads it; a
    /// `null` is unset and a value of the right type is read, never refused.
    /// The cases are the fields `gen_params`, the completion and chat
    /// halves, `/apply-template` and `/tokenize` read through the typed
    /// getters.
    #[test]
    fn a_field_of_another_type_is_a_400_naming_the_type_it_takes() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let completion = json!({"prompt": "ab", "n_predict": 1});
        let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1});
        let tokenize = json!({"content": "ab"});
        let cases = [
            (
                "/completion",
                &completion,
                "stop",
                json!(5),
                "a string or an array of strings",
                "a number",
            ),
            (
                "/completion",
                &completion,
                "stop",
                json!({"a": 1}),
                "a string or an array of strings",
                "an object",
            ),
            (
                "/completion",
                &completion,
                "stream",
                json!("true"),
                "a boolean",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "stream",
                json!(1),
                "a boolean",
                "a number",
            ),
            (
                "/completion",
                &completion,
                "ignore_eos",
                json!("yes"),
                "a boolean",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "timings_per_token",
                json!(0),
                "a boolean",
                "a number",
            ),
            (
                "/completion",
                &completion,
                "return_progress",
                json!([]),
                "a boolean",
                "an array",
            ),
            (
                "/completion",
                &completion,
                "cache_prompt",
                json!("no"),
                "a boolean",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "return_tokens",
                json!(1),
                "a boolean",
                "a number",
            ),
            (
                "/completion",
                &completion,
                "n_predict",
                json!("8"),
                "an integer",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "max_tokens",
                json!(true),
                "an integer",
                "a boolean",
            ),
            (
                "/completion",
                &completion,
                "max_completion_tokens",
                json!({}),
                "an integer",
                "an object",
            ),
            (
                "/completion",
                &completion,
                "top_k",
                json!("40"),
                "an integer",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "seed",
                json!("1"),
                "an integer",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "temperature",
                json!("hot"),
                "a number",
                "a string",
            ),
            (
                "/completion",
                &completion,
                "top_p",
                json!([]),
                "a number",
                "an array",
            ),
            (
                "/completion",
                &completion,
                "min_p",
                json!(false),
                "a number",
                "a boolean",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "stop",
                json!(false),
                "a string or an array of strings",
                "a boolean",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "stream",
                json!("true"),
                "a boolean",
                "a string",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "n",
                json!("2"),
                "an integer",
                "a string",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "tools",
                json!({"type": "function"}),
                "an array",
                "an object",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "chat_template_kwargs",
                json!(5),
                "an object",
                "a number",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "reasoning_effort",
                json!(5),
                "a string",
                "a number",
            ),
            (
                "/v1/chat/completions",
                &chat,
                "add_generation_prompt",
                json!("yes"),
                "a boolean",
                "a string",
            ),
            (
                "/apply-template",
                &chat,
                "add_generation_prompt",
                json!(0),
                "a boolean",
                "a number",
            ),
            (
                "/apply-template",
                &chat,
                "return_prompt_ids",
                json!("true"),
                "a boolean",
                "a string",
            ),
            (
                "/tokenize",
                &tokenize,
                "add_special",
                json!("true"),
                "a boolean",
                "a string",
            ),
            (
                "/tokenize",
                &tokenize,
                "with_pieces",
                json!(1),
                "a boolean",
                "a number",
            ),
        ];
        for (path, base, field, value, takes, got) in cases {
            let mut body = base.clone();
            body[field] = value.clone();
            let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
            assert_eq!(status, 400, "{path} {field} {value}: {text}");
            assert_eq!(
                message_of(&text),
                format!("{field} must be {takes}, not {got}"),
                "{path} {field} {value}"
            );
            // The same field `null` is unset.
            body[field] = Value::Null;
            let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
            assert_eq!(status, 200, "{path} {field} null: {text}");
        }
        // A message content that is no string, array or `null` names its place.
        let body = json!({"messages": [{"role": "user", "content": 5}], "max_tokens": 1});
        let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 400, "{text}");
        assert_eq!(
            message_of(&text),
            "messages[0].content must be a string or an array of parts, not a number"
        );
        // Values of the types the fields take are read.
        let ok = json!({
            "prompt": "ab", "n_predict": 1, "stop": ["zz"], "stream": false, "ignore_eos": false,
            "cache_prompt": true, "return_tokens": true, "top_k": 40, "seed": 7,
            "temperature": 0.5, "top_p": 0.9, "min_p": 0.1,
        });
        let (status, text) = roundtrip(addr, "POST", "/completion", &ok.to_string());
        assert_eq!(status, 200, "{text}");
    }

    /// `stop` takes 64 strings and 4,096 bytes in all, counted as bytes and in one string or many; a
    /// request past either is a 400 that names the field and the limit, on `/completion`, the chat route
    /// and `/v1/messages`, whose field is `stop_sequences`. Mutants: `STOP_STRINGS` or `STOP_BYTES` one
    /// higher; `str::len` counting characters.
    #[test]
    fn a_request_past_the_stop_limits_is_refused() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let turns = json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 1});
        let routes = [
            (
                "/completion",
                "stop",
                json!({"prompt": "ab", "n_predict": 1}),
            ),
            ("/v1/chat/completions", "stop", turns.clone()),
            ("/v1/messages", "stop_sequences", turns),
        ];
        let strings = "takes at most 64 strings, not 65";
        let bytes = "takes at most 4096 bytes in all, not 4097";
        let half = "\u{e9}".repeat(1024);
        let long = |n: usize| "x".repeat(n);
        for (stop, refusal) in [
            (json!(vec!["x"; 64]), None),
            (json!(vec!["x"; 65]), Some(strings)),
            (json!(vec![long(64); 64]), None),
            (json!([half, half]), None),
            (json!([half, half, "x"]), Some(bytes)),
            (json!([long(4096)]), None),
            (json!([long(4097)]), Some(bytes)),
        ] {
            for (path, field, body) in &routes {
                let mut body = body.clone();
                body[*field] = stop.clone();
                let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
                match refusal {
                    None => assert_eq!(status, 200, "{path}: {text}"),
                    Some(why) => {
                        assert_eq!(status, 400, "{path}: {text}");
                        let message = message_of(&text);
                        assert!(
                            message.contains(field) && message.contains(why),
                            "{path}: {message}"
                        );
                    }
                }
            }
        }
        // The other form of the field, one string.
        let body = json!({"prompt": "ab", "n_predict": 1, "stop": long(4097)});
        let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
        assert_eq!(status, 400, "{text}");
        assert!(message_of(&text).contains(bytes), "{text}");
    }

    /// The token limit is the first set of `n_predict`, `max_completion_tokens`
    /// and `max_tokens`, on the completion and the chat routes alike, as
    /// llama-server's task parameters read them (`n_predict` with the other two
    /// as aliases in that order); `null` is unset, and a shadowed alias of the
    /// wrong type is still a 400.
    #[test]
    fn the_token_limit_is_the_first_set_of_llama_servers_names() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let cases = [
            (
                json!({"n_predict": 2, "max_completion_tokens": 3, "max_tokens": 4}),
                2,
            ),
            (json!({"max_completion_tokens": 3, "max_tokens": 4}), 3),
            (json!({"max_tokens": 4}), 4),
            (json!({"n_predict": null, "max_tokens": 4}), 4),
            (json!({"max_completion_tokens": null, "max_tokens": 4}), 4),
            (json!({"max_tokens": 4, "max_completion_tokens": 3}), 3),
        ];
        for (limits, want) in cases {
            let mut completion = json!({"prompt": "abcabc", "temperature": 0});
            let mut chat =
                json!({"messages": [{"role": "user", "content": "abcabc"}], "temperature": 0});
            for (k, v) in limits.as_object().expect("an object") {
                completion[k] = v.clone();
                chat[k] = v.clone();
            }
            let (status, text) = roundtrip(addr, "POST", "/completion", &completion.to_string());
            assert_eq!(status, 200, "{limits}: {text}");
            let v: Value = serde_json::from_str(&text).expect("JSON");
            assert_eq!(v["generation_settings"]["n_predict"], want, "{limits}: {v}");
            assert_eq!(v["tokens_predicted"], want, "{limits}: {v}");
            let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &chat.to_string());
            assert_eq!(status, 200, "{limits}: {text}");
            let v: Value = serde_json::from_str(&text).expect("JSON");
            assert_eq!(v["usage"]["completion_tokens"], want, "{limits}: {v}");
        }
        let shadowed = json!({"prompt": "ab", "n_predict": 2, "max_tokens": "4"});
        let (status, text) = roundtrip(addr, "POST", "/completion", &shadowed.to_string());
        assert_eq!(status, 400, "{text}");
        assert_eq!(
            message_of(&text),
            "max_tokens must be an integer, not a string"
        );
    }

    /// The token limit is an integer in `-1..=i32::MAX`, as llama-server's
    /// hard limits take `n_predict` (`-1` is no limit, `0` generates nothing);
    /// below or above is a 400 naming the name that carried it, on both routes,
    /// never a silent "no limit".
    #[test]
    fn a_token_limit_outside_minus_one_to_i32_max_is_a_400_naming_the_field() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        for (k, n) in [
            ("n_predict", -1),
            ("max_tokens", 0),
            ("max_completion_tokens", i64::from(i32::MAX)),
        ] {
            let body = json!({"prompt": "abcabc", "temperature": 0, k: n});
            let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
            assert_eq!(status, 200, "{k}={n}: {text}");
            let v: Value = serde_json::from_str(&text).expect("JSON");
            assert_eq!(v["generation_settings"]["n_predict"], n, "{k}={n}: {v}");
        }
        let over = i64::from(i32::MAX) + 1;
        for (k, n) in [
            ("n_predict", -2),
            ("max_completion_tokens", -3),
            ("max_tokens", i64::MIN),
            ("n_predict", over),
        ] {
            let want = format!(
                "{k} must be an integer in -1..={}, as llama-server takes it, not {n}",
                i32::MAX
            );
            let completion = json!({"prompt": "ab", k: n});
            let (status, text) = roundtrip(addr, "POST", "/completion", &completion.to_string());
            assert_eq!(status, 400, "{k}={n}: {text}");
            assert_eq!(message_of(&text), want);
            let chat = json!({"messages": [{"role": "user", "content": "ab"}], k: n});
            let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &chat.to_string());
            assert_eq!(status, 400, "{k}={n}: {text}");
            assert_eq!(message_of(&text), want);
        }
        // The Responses route checks its own name before it becomes the chat
        // half's `max_tokens`.
        let responses = json!({"input": "ab", "max_output_tokens": -2});
        let (status, text) = roundtrip(addr, "POST", "/v1/responses", &responses.to_string());
        assert_eq!(status, 400, "{text}");
        assert_eq!(
            message_of(&text),
            format!(
                "max_output_tokens must be an integer in -1..={}, as llama-server takes it, not -2",
                i32::MAX
            )
        );
        // The range holds the name taken: a shadowed alias out of range is not
        // read, and a null one is unset, so the next name is taken.
        let shadowed = json!({"prompt": "ab", "n_predict": 1, "max_tokens": -2});
        let (status, text) = roundtrip(addr, "POST", "/completion", &shadowed.to_string());
        assert_eq!(status, 200, "{text}");
        let unset = json!({"prompt": "ab", "n_predict": null, "max_tokens": -2});
        let (status, text) = roundtrip(addr, "POST", "/completion", &unset.to_string());
        assert_eq!(status, 400, "{text}");
        assert_eq!(
            message_of(&text),
            format!(
                "max_tokens must be an integer in -1..={}, as llama-server takes it, not -2",
                i32::MAX
            )
        );
    }

    /// The address of a mock server whose chat template is `template`.
    fn served_with(template: &str) -> SocketAddr {
        super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template)).0
    }

    /// A body whose assistant message calls `get_weather` with `arguments`.
    fn tool_call_body(arguments: Value) -> Value {
        json!({"messages": [
            {"role": "user", "content": "w?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "get_weather", "arguments": arguments}},
            ]},
        ]})
    }

    /// Templates that read a tool call's `arguments` three ways: walking it as
    /// an object, printing `tojson` of it, and printing it as it came.
    const WALKS_ARGUMENTS: &str = concat!(
        "{%- for m in messages %}<{{ m.role }}>{{ m.content }}",
        "{%- for tc in m.tool_calls or [] %}[{{ tc.function.name }}",
        "{%- for k, v in tc.function.arguments.items() %} {{ k }}={{ v }}{%- endfor %}]",
        "{%- endfor %}{%- endfor %}",
    );
    const TOJSONS_ARGUMENTS: &str = concat!(
        "{%- for m in messages %}<{{ m.role }}>{{ m.content }}",
        "{%- for tc in m.tool_calls or [] %}[{{ tc.function.name }} ",
        "{{ tc.function.arguments | tojson }}]{%- endfor %}{%- endfor %}",
    );
    const PRINTS_ARGUMENTS: &str = concat!(
        "{%- for m in messages %}<{{ m.role }}>{{ m.content }}",
        "{%- for tc in m.tool_calls or [] %}[{{ tc.function.name }} ",
        "{{ tc.function.arguments }}]{%- endfor %}{%- endfor %}",
    );

    /// An assistant tool call's `arguments` is a JSON string in the OpenAI
    /// API. A template that needs it as an object (it walks it with
    /// `.items()`, or prints `tojson` of it, which a string would quote twice)
    /// gets it parsed, so the string renders as the object does; a string
    /// that is not JSON is a 400 naming the message, the call and the field. A
    /// template that takes the string as it came gets it so, whatever it
    /// holds.
    #[test]
    fn tool_call_arguments_reach_a_template_that_needs_objects_as_objects() {
        let args = json!({"city": "Seoul", "n": 3});
        for template in [WALKS_ARGUMENTS, TOJSONS_ARGUMENTS] {
            let addr = served_with(template);
            let (status, as_object) = applied(addr, &tool_call_body(args.clone()));
            assert_eq!(status, 200, "{as_object}");
            let want = applied_prompt(&as_object);
            assert!(want.contains("get_weather"), "{want}");
            let (status, as_string) =
                applied(addr, &tool_call_body(Value::String(args.to_string())));
            assert_eq!(status, 200, "{as_string}");
            assert_eq!(applied_prompt(&as_string), want, "{template}");
            for bad in ["not json", "", "{\"city\":"] {
                let (status, text) = applied(addr, &tool_call_body(json!(bad)));
                assert_eq!(status, 400, "{bad:?}: {text}");
                assert!(
                    message_of(&text).starts_with(
                        "messages[1].tool_calls[0].function.arguments is not valid JSON: "
                    ),
                    "{bad:?}: {text}"
                );
            }
        }
        let want = "<user>w?<assistant>[get_weather city=Seoul n=3]";
        let (_, text) = applied(served_with(WALKS_ARGUMENTS), &tool_call_body(args));
        assert_eq!(applied_prompt(&text), want);
        // A template that prints the string takes it as it came, valid JSON or not.
        let addr = served_with(PRINTS_ARGUMENTS);
        let (status, text) = applied(addr, &tool_call_body(json!("{\"city\":\"Seoul\"}")));
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            applied_prompt(&text),
            "<user>w?<assistant>[get_weather {\"city\":\"Seoul\"}]"
        );
        let (status, text) = applied(addr, &tool_call_body(json!("not json")));
        assert_eq!(status, 200, "{text}");
    }

    /// Parsed `arguments` keep their numbers in the next prompt: a float
    /// prints as Python's `json.dumps` does, integers keep their decimal
    /// digits, a number past `f64` (`1e999`,
    /// which `arbitrary_precision` lets serde_json read) prints as it came,
    /// and reads as an infinity, not as zero or a missing number.
    #[test]
    fn tool_call_arguments_keep_their_numbers_in_the_prompt() {
        let args = json!(
            r#"{"n":1e999,"x":2.5,"y":1e2,"p":18446744073709551617,"m":-18446744073709551617}"#
        );
        let (status, text) = applied(
            served_with(TOJSONS_ARGUMENTS),
            &tool_call_body(args.clone()),
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            applied_prompt(&text),
            r#"<user>w?<assistant>[get_weather {"n": 1e+999, "x": 2.5, "y": 100.0, "p": 18446744073709551617, "m": -18446744073709551617}]"#
        );
        let reads = concat!(
            "{%- for m in messages %}{%- for tc in m.tool_calls or [] %}",
            "{%- for k, v in tc.function.arguments.items() %} {{ k }}",
            "{%- if v is number %}={{ v > 1 }},{{ v and 1 }}{%- endif %}",
            "{%- endfor %}{%- endfor %}{%- endfor %}",
        );
        let (status, text) = applied(served_with(reads), &tool_call_body(args.clone()));
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            applied_prompt(&text),
            " n=True,1 x=True,1 y=True,1 p=True,1 m=False,1"
        );
        let negates = concat!(
            "{%- for m in messages %}{%- for tc in m.tool_calls or [] %}",
            "{%- for k, v in tc.function.arguments.items() %} {{ k }}",
            "{%- if v is number %}={{ -v }}{%- endif %}",
            "{%- endfor %}{%- endfor %}{%- endfor %}",
        );
        let (status, text) = applied(served_with(negates), &tool_call_body(args));
        assert_ne!(status, 200, "{text}");
        assert!(message_of(&text).contains("not a finite number"), "{text}");
    }

    /// Integer expressions either keep the exact value or name the existing
    /// arithmetic range limit instead of converting the operands to floats.
    #[test]
    fn tool_call_argument_integer_expressions_keep_their_values() {
        let vars = serde_json::from_str::<serde_json::Map<String, Value>>(
            r#"{"p":18446744073709551617,"q":18446744073709551616,"m":-18446744073709551617,"u":18446744073709551615,"f":18446744073709551616.0}"#,
        )
        .unwrap();
        let mut failures = Vec::new();
        for (source, want) in [
            (
                "{{ p }}|{{ m }}|{{ [p, m] }}",
                "18446744073709551617|-18446744073709551617|[18446744073709551617, -18446744073709551617]",
            ),
            (
                "{{ -p }}|{{ -m }}|{{ -u }}",
                "-18446744073709551617|18446744073709551617|-18446744073709551615",
            ),
            ("{{ p == q }}|{{ p > q }}|{{ m < -q }}", "False|True|True"),
            (
                "{{ p == f }}|{{ p > f }}|{{ q == f }}|{{ f < p }}",
                "False|True|True|True",
            ),
            ("{{ [p] == [q] }}|{{ p in [q] }}", "False|False"),
            ("{{ p and 1 }}|{{ m and 1 }}|{{ u and 1 }}", "1|1|1"),
        ] {
            let got = ChatTemplate::parse(source).unwrap().render(&vars);
            if !got.as_deref().is_ok_and(|text| text == want) {
                failures.push(format!("{source}: {got:?}, expected {want}"));
            }
        }
        for source in [
            "{{ p + 1 }}",
            "{{ p - 1 }}",
            "{{ p * 2 }}",
            "{{ p // 2 }}",
            "{{ p % 2 }}",
        ] {
            let got = ChatTemplate::parse(source).unwrap().render(&vars);
            if !got
                .as_ref()
                .is_err_and(|e| e.0.contains("integer overflow"))
            {
                failures.push(format!("{source}: {got:?}, expected integer overflow"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    use super::fixture_templates::FIXTURE_TEMPLATES;

    /// Which of the fixture chat templates need a tool call's `arguments` as
    /// an object ([`needs_object_arguments`]): the ones that walk it
    /// (Qwen3.6's, Qwen3.8's, Nemotron's, Bolt's and Super-VL's `|items`, GLM's
    /// `.items()`) do, and the ones that take a string (Qwen3's `is string`
    /// branch, V4.1's `from_json`) do not, nor does a template that prints no
    /// arguments. The mock's inline template prints none.
    #[test]
    fn the_fixture_templates_that_need_object_arguments_are_named() {
        let parsed = |source: &str| ChatTemplate::parse(source).expect("a template");
        let want = |name: &str| match name {
            "qwen3" | "v41" => false,
            "qwen36" | "qwen38" | "glm5" | "nemotron" | "nemotron-bolt" | "nemotron-super" => true,
            other => panic!("{other} is not in the object-arguments table"),
        };
        for (name, source) in FIXTURE_TEMPLATES {
            assert_eq!(
                needs_object_arguments(&parsed(source)),
                want(name),
                "{name}"
            );
        }
        assert!(
            !needs_object_arguments(&parsed(super::testserve::TEMPLATE)),
            "mock"
        );
    }

    /// How each fixture chat template answers `reasoning_effort: "none"`
    /// ([`probe_thinking_off`]), read from its renders: Qwen3's, Qwen3.6's,
    /// Qwen3.8's, V4.1's, Nemotron's, Bolt's and Super-VL's generation prompts change with
    /// `enable_thinking` ([`ThinkingOff::Switch`]); GLM's always opens
    /// `<think>` and changes only its effort header
    /// ([`ThinkingOff::LowEffort`]); the mock's reads neither
    /// ([`ThinkingOff::Neither`]). Only the second prints a line at bind.
    #[test]
    fn the_fixture_templates_name_how_they_turn_thinking_off() {
        let parsed = |source: &str| ChatTemplate::parse(source).expect("a template");
        let want = |name: &str| match name {
            "qwen3" | "qwen36" | "qwen38" | "nemotron" | "nemotron-bolt" | "nemotron-super" => {
                ThinkingOff::Switch {
                    opt_in: false,
                    off_word: None,
                }
            }
            "v41" => ThinkingOff::Switch {
                opt_in: true,
                off_word: None,
            },
            "glm5" => ThinkingOff::LowEffort,
            other => panic!("{other} is not in the thinking-off table"),
        };
        for (name, source) in FIXTURE_TEMPLATES {
            let got = probe_thinking_off(&parsed(source)).expect("the probe renders");
            assert_eq!(got, want(name), "{name}");
            assert_eq!(
                got.note().is_some(),
                want(name) == ThinkingOff::LowEffort,
                "{name}: the bind line"
            );
        }
        let got =
            probe_thinking_off(&parsed(super::testserve::TEMPLATE)).expect("the probe renders");
        assert_eq!(got, ThinkingOff::Neither, "mock");
        assert!(!got.note().is_some(), "mock: the bind line");
    }

    /// A template that cannot render the probe's one-message conversation is
    /// the bind's error naming the probe, never a guess: the probe and
    /// [`Server::bind`] both end in [`ServeError::Template`].
    #[test]
    fn a_template_the_thinking_probe_cannot_render_refuses_the_bind() {
        let refuses = "{{- raise_exception('nothing renders') }}";
        let e = probe_thinking_off(&ChatTemplate::parse(refuses).expect("a template"))
            .expect_err("the probe fails");
        assert!(
            e.to_string().contains("thinking probe") && e.to_string().contains("nothing renders"),
            "{e}"
        );
        match super::Server::bind(
            "127.0.0.1:0",
            Box::new(crate::MockEngine::new(64)),
            templated(refuses),
        ) {
            Err(ServeError::Template(e)) => {
                assert!(e.to_string().contains("thinking probe"), "{e}");
            }
            Err(other) => panic!("not a template error: {other}"),
            Ok(_) => panic!("the bind served a template nothing renders"),
        }
    }

    /// A request field no list names is ignored but logged once per process, over the real parse
    /// of every generation route: a typo is the one line, a known field (and every field of
    /// SillyTavern's llama.cpp payload that the server reads) is none, and a second request that
    /// carries the typo adds none. The response carries nothing of it.
    #[test]
    fn an_unknown_request_field_is_logged_once() {
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let post = |path: &str, body: Value| roundtrip(addr, "POST", path, &body.to_string());
        let (status, plain) = post(
            "/completion",
            json!({"prompt": "ab", "n_predict": 1, "seed": 3}),
        );
        assert_eq!(status, 200, "{plain}");
        assert!(state.unknown.logged_keys().is_empty(), "no typo, no line");
        let typo = json!({"prompt": "ab", "n_predict": 1, "seed": 3, "temprature": 0});
        let (status, with_typo) = post("/completion", typo);
        assert_eq!(status, 200, "{with_typo}");
        assert_eq!(state.unknown.logged_keys(), vec!["temprature".to_owned()]);
        // The answer is the one the request without the typo gets, bar the clock leaves.
        let keys = |t: &str| -> Vec<String> {
            let v: Value = serde_json::from_str(t).expect("JSON");
            v.as_object().expect("an object").keys().cloned().collect()
        };
        assert_eq!(
            keys(&plain),
            keys(&with_typo),
            "the response carries nothing new"
        );
        // The same typo again, on the other routes, is not a second line; another typo is.
        for (path, body) in [
            (
                "/v1/completions",
                json!({"prompt": "ab", "max_tokens": 1, "temprature": 0}),
            ),
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "temprature": 0}),
            ),
        ] {
            let (status, text) = post(path, body);
            assert_eq!(status, 200, "{path}: {text}");
            assert_eq!(
                state.unknown.logged_keys(),
                vec!["temprature".to_owned()],
                "{path}"
            );
        }
        let (status, text) = post(
            "/completion",
            json!({"prompt": "ab", "n_predict": 1, "top_pp": 0.5, "n_keep": 0, "top_p": 0.9}),
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            state.unknown.logged_keys(),
            vec!["temprature".to_owned(), "top_pp".to_owned()]
        );
    }

    /// A model file's `general.sampling.*` keys are the defaults of a request that sets no field:
    /// `/props` and `generation_settings` report them (and where each came from), a request field
    /// still wins, the keys the file lacks stay llama-server's, and a request whose program starts
    /// at once keeps its temperature of 0. Mutants: the defaults read from `SamplingParams::default()`
    /// again (the file's values vanish from every reply); the request's field ignored for the
    /// file's value.
    #[test]
    fn a_model_files_sampling_keys_are_the_defaults_a_request_gets() {
        use gguf::sampling::General;
        let file = General {
            temp: Some(1.0),
            top_k: Some(20),
            top_p: Some(0.95),
            mirostat: Some(2),
            xtc_probability: Some(0.25),
            sequence: Some("top_k;top_p;temperature".to_owned()),
            ..General::default()
        };
        let defaults = crate::defaults::SamplingDefaults::resolve(&file).expect("the keys resolve");
        let (addr, _state, _ended) = super::testserve::spawn_defaults(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
            defaults,
        );
        let settings = |extra: Value| {
            let mut body = json!({"prompt": "ab", "n_predict": 1});
            body.as_object_mut()
                .expect("a body")
                .extend(extra.as_object().expect("extra").clone());
            let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
            assert_eq!(status, 200, "{extra}: {text}");
            let reply: Value = serde_json::from_str(&text).expect("JSON");
            reply["generation_settings"].clone()
        };
        let g = settings(json!({}));
        assert_eq!(g["temperature"], 1.0);
        assert_eq!(g["top_k"], 20);
        assert_eq!(g["top_p"].to_string(), "0.949999988079071");
        // the keys the file lacks stay llama-server's
        assert_eq!(g["min_p"].to_string(), "0.05000000074505806");
        assert_eq!(g["repeat_last_n"], 64);
        assert_eq!(g["mirostat"], 2);
        assert_eq!(g["xtc_probability"], 0.25);
        assert_eq!(g["samplers"], json!(["top_k", "top_p", "temperature"]));
        // a request field wins, one at a time, and `null` is unset
        let g = settings(json!({"temperature": 0.3, "top_k": 5, "mirostat": 0, "samplers": null}));
        assert_eq!(g["temperature"].to_string(), "0.30000001192092896");
        assert_eq!(g["top_k"], 5);
        assert_eq!(g["mirostat"], 0);
        assert_eq!(g["top_p"].to_string(), "0.949999988079071");
        assert_eq!(g["samplers"], json!(["top_k", "top_p", "temperature"]));
        assert_eq!(
            settings(json!({"samplers": ["min_p"]}))["samplers"],
            json!(["min_p"])
        );
        // `/props` shows the defaults and where each came from
        let (status, text) = roundtrip(addr, "GET", "/props", "");
        assert_eq!(status, 200, "{text}");
        let props: Value = serde_json::from_str(&text).expect("JSON");
        let d = &props["default_generation_settings"];
        assert_eq!(
            (d["temperature"].as_f64(), d["top_k"].as_i64()),
            (Some(1.0), Some(20))
        );
        assert_eq!(props["sampling_defaults"]["temperature"]["from"], "file");
        assert_eq!(
            props["sampling_defaults"]["temperature"]["key"],
            "general.sampling.temp"
        );
        assert_eq!(props["sampling_defaults"]["min_p"]["from"], "built-in");
    }

    /// A server with no model-file defaults reports llama-server's own as built-in, and a request
    /// whose program starts at once keeps its temperature of 0 over a file's, while a
    /// `temperature` it gives still wins. Mutant: the file's temperature taken by a forced call.
    #[test]
    fn a_program_that_starts_at_once_keeps_a_temperature_of_zero_over_the_files() {
        use gguf::sampling::General;
        let file = General {
            temp: Some(1.0),
            ..General::default()
        };
        let defaults = crate::defaults::SamplingDefaults::resolve(&file).expect("the keys resolve");
        let (addr, _state, _ended) = super::testserve::spawn_defaults(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
            defaults,
        );
        let temperature = |extra: Value| {
            let mut body = json!({"prompt": "ab", "n_predict": 1,
                "response_format": {"type": "json_object"}});
            body.as_object_mut()
                .expect("a body")
                .extend(extra.as_object().expect("extra").clone());
            let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
            assert_eq!(status, 200, "{extra}: {text}");
            let reply: Value = serde_json::from_str(&text).expect("JSON");
            reply["generation_settings"]["temperature"].clone()
        };
        assert_eq!(temperature(json!({})), 0.0);
        assert_eq!(temperature(json!({"temperature": 0.5})), 0.5);
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let (_, text) = roundtrip(addr, "GET", "/props", "");
        let props: Value = serde_json::from_str(&text).expect("JSON");
        assert_eq!(
            props["sampling_defaults"]["temperature"]["from"],
            "built-in"
        );
        assert_eq!(
            props["default_generation_settings"]["temperature"].to_string(),
            "0.800000011920929"
        );
    }

    /// A request at a temperature of 0 stays greedy whatever the model file names: a file's
    /// `penalty_repeat`, XTC and a `sequence` without `temperature` would make it a sampler's draw
    /// and take it off the jump arm of a constrained call, so a greedy request (its own
    /// `temperature` 0, or a program that starts at once with none set) starts from the built-in
    /// values of those and keeps the arm, while a request that names one of them itself still gets
    /// it and a request that samples gets the file's. The file's keys that do not move the argmax
    /// (`top_k`, `top_p`) still reach it. Mutant: `params_for` answering the file's whole set at 0
    /// goes red on the first assertions (the request draws and the arm is `step`).
    #[test]
    fn a_greedy_request_stays_greedy_over_the_files_penalties_and_keeps_the_jump_arm() {
        use gguf::sampling::General;
        let file = General {
            temp: Some(0.7),
            top_k: Some(20),
            penalty_repeat: Some(1.1),
            xtc_probability: Some(0.5),
            sequence: Some("top_k;top_p".to_owned()),
            ..General::default()
        };
        let defaults = crate::defaults::SamplingDefaults::resolve(&file).expect("the keys resolve");
        // the file's own set samples; a greedy request's does not and reads no history
        assert!(defaults.params().draws() && defaults.params().reads_history());
        let greedy = SamplingParams {
            temperature: 0.0,
            ..defaults.params_for(0.0).clone()
        };
        assert!(!greedy.draws() && !greedy.reads_history(), "{greedy:?}");
        assert_eq!(greedy.top_k, 20, "the keys that leave the argmax stay");
        assert_eq!(defaults.params_for(0.5), defaults.params());
        let (addr, _state, _ended) = super::testserve::spawn_defaults(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
            defaults,
        );
        let ask = |extra: Value| {
            let mut body = json!({"prompt": "ab", "n_predict": 1,
                "response_format": {"type": "json_object"}});
            body.as_object().expect("a body");
            body.as_object_mut()
                .expect("a body")
                .extend(extra.as_object().expect("extra").clone());
            let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
            assert_eq!(status, 200, "{extra}: {text}");
            let reply: Value = serde_json::from_str(&text).expect("JSON");
            let arm = reply["timings"]["constrained"]["arm"].clone();
            (reply["generation_settings"].clone(), arm)
        };
        // a program that starts at once, none of the fields set: greedy, and on the jump arm
        let (g, arm) = ask(json!({}));
        assert_eq!(
            (g["temperature"].as_f64(), g["repeat_penalty"].as_f64()),
            (Some(0.0), Some(1.0))
        );
        assert_eq!(g["xtc_probability"].as_f64(), Some(0.0));
        assert_eq!(arm, "jump", "{g}");
        // its own temperature 0: the same
        let (g, arm) = ask(json!({"temperature": 0}));
        assert_eq!(g["repeat_penalty"].as_f64(), Some(1.0));
        assert_eq!(arm, "jump", "{g}");
        // a field the request names itself still does what it did: the penalty reads the ids
        let (g, arm) = ask(json!({"temperature": 0, "repeat_penalty": 1.3}));
        assert_eq!(g["repeat_penalty"].to_string(), "1.2999999523162842");
        assert_eq!(arm, "step", "{g}");
        // a request that samples gets the file's penalties, and so steps
        let (g, arm) = ask(json!({"temperature": 0.8}));
        assert_eq!(g["repeat_penalty"].to_string(), "1.100000023841858");
        assert_eq!(g["xtc_probability"].as_f64(), Some(0.5));
        assert_eq!(arm, "step", "{g}");
    }

    /// `samplers` is the order the chain runs in: llama-server's names, their aliases or its
    /// characters, in any order (a sampler left out does not run, an empty list is the plain
    /// softmax), echoed in `generation_settings`; a name or character no sampler has, a name of
    /// a sampler this server lacks (`infill`, `adaptive_p` beside an `adaptive_target` of 0 or
    /// more), more than [`sampling::MAX_SAMPLERS`] entries and a value of another type are a 400,
    /// on every generation route. `adaptive_p` beside a negative or absent `adaptive_target` is
    /// llama.cpp's plain draw and is accepted.
    #[test]
    fn samplers_are_the_order_the_chain_runs_in() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let ask = |path: &str, samplers: &Value| {
            let mut body = if path == "/completion" || path == "/v1/completions" {
                json!({"prompt": "ab", "max_tokens": 1})
            } else {
                json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 1})
            };
            body["repeat_penalty"] = json!(1.1);
            body["samplers"] = samplers.clone();
            roundtrip(addr, "POST", path, &body.to_string())
        };
        let default_order = json!([
            "penalties",
            "dry",
            "top_n_sigma",
            "top_k",
            "typ_p",
            "top_p",
            "min_p",
            "xtc",
            "temperature"
        ]);
        for path in ["/completion", "/v1/completions", "/v1/chat/completions"] {
            for ok in [
                default_order.clone(),
                json!("edskypmxt"),
                json!(["penalties", "top_k", "top_p", "min_p", "temperature"]),
                json!([
                    "Penalties",
                    "top-k",
                    "nucleus",
                    "minp",
                    "temp",
                    "typ",
                    "top-n-sigma"
                ]),
                json!("ekpmt"),
                json!(["dry", "top_k", "penalties", "top_p", "min_p", "temperature"]),
                json!(["top_k", "penalties", "top_p", "min_p", "temperature"]),
                json!([]),
                json!(""),
                json!(["penalties", "penalties", "top_k", "temperature"]),
                // `adaptive_p` with no `adaptive_target` is the plain draw (llama.cpp's -1).
                json!([
                    "penalties",
                    "top_k",
                    "top_p",
                    "min_p",
                    "temperature",
                    "adaptive_p"
                ]),
                json!("ekpmta"),
                json!(["adaptive-p"]),
                json!(vec!["top_k"; crate::sampling::MAX_SAMPLERS]),
                Value::Null,
            ] {
                let (status, text) = ask(path, &ok);
                assert_eq!(status, 200, "{path} {ok}: {text}");
            }
            for (bad, want) in [
                (
                    json!(["penalties", "top_k", "top_p", "min_p", "warmth"]),
                    "samplers names a sampler that does not exist",
                ),
                (
                    json!("ekpmtz"),
                    "samplers names a sampler that does not exist",
                ),
                (
                    json!("EKPMT"),
                    "samplers names a sampler that does not exist",
                ),
                (
                    json!(["penalties", 1, "top_p", "min_p", "temperature"]),
                    "samplers names a sampler that does not exist",
                ),
                (
                    json!(["penalties", "top_\u{212A}", "top_p", "min_p", "temperature"]),
                    "samplers names a sampler that does not exist",
                ),
                (
                    json!(["infill", "temperature"]),
                    "samplers names infill, a sampler this server does not have",
                ),
                (
                    json!(vec!["top_k"; crate::sampling::MAX_SAMPLERS + 1]),
                    "samplers names 17 samplers, more than the 16 this server runs",
                ),
                (
                    json!("k".repeat(100_000)),
                    "samplers names 100000 samplers, more than the 16 this server runs",
                ),
                (
                    json!(vec!["top_k"; 100_000]),
                    "samplers names 100000 samplers, more than the 16 this server runs",
                ),
            ] {
                let (status, text) = ask(path, &bad);
                assert_eq!(status, 400, "{path} {bad}: {text}");
                assert!(message_of(&text).starts_with(want), "{path} {bad}: {text}");
            }
            let (status, text) = ask(path, &json!(5));
            assert_eq!(status, 400, "{text}");
            assert_eq!(
                message_of(&text),
                "samplers must be an array of sampler names or a string of sampler characters, \
                 not a number"
            );
        }
        // `adaptive_p` beside an `adaptive_target` of 0 or more is the sampler this server lacks;
        // beside a negative one it is accepted; the client's text is cut in the message.
        for (target, status_want) in [(json!(0.0), 400), (json!(0.6), 400), (json!(-0.01), 200)] {
            let body = json!({"prompt": "ab", "max_tokens": 1, "adaptive_target": target,
                              "samplers": ["top_k", "adaptive_p"]});
            let (status, text) = roundtrip(addr, "POST", "/completion", &body.to_string());
            assert_eq!(status, status_want, "adaptive_target {target}: {text}");
            if status == 400 {
                assert!(
                    message_of(&text).starts_with(
                        "samplers names adaptive_p with an adaptive_target of 0 or more"
                    ),
                    "{text}"
                );
            }
        }
        let long = "x".repeat(100_000);
        let (status, text) = ask("/completion", &json!(["top_k", long]));
        assert_eq!(status, 400, "{}", &text[..text.len().min(200)]);
        assert!(
            text.len() < 600,
            "a 400 echoes a cut of the list: {} bytes",
            text.len()
        );
        // The order is reported back: the request's, or llama-server's default.
        let (status, text) = ask("/completion", &json!("ptk"));
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).expect("JSON");
        assert_eq!(
            v["generation_settings"]["samplers"],
            json!(["top_p", "temperature", "top_k"])
        );
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/completion",
            r#"{"prompt":"ab","n_predict":1}"#,
        );
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).expect("JSON");
        assert_eq!(v["generation_settings"]["samplers"], default_order);
    }

    #[test]
    fn props_model_reports_trust_only_when_set() {
        let plain = super::model_object(&crate::ModelProps {
            arch: Some("qwen35moe".to_owned()),
            ..crate::ModelProps::default()
        });
        assert!(plain.get("trust").is_none());

        let matched = super::model_object(&crate::ModelProps {
            arch: Some("mistral".to_owned()),
            trust: Some("capability-matched".to_owned()),
            ..crate::ModelProps::default()
        });
        assert_eq!(matched["trust"], json!("capability-matched"));
    }

    /// `/props` names how the template turns thinking off, in the words of
    /// [`ThinkingOff::word`].
    #[test]
    fn props_names_how_the_template_turns_thinking_off() {
        let cases = [
            (
                include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
                "switch",
            ),
            (
                include_str!("../tests/fixtures/glm5-chat-template.jinja"),
                "low_effort",
            ),
            (
                include_str!("../../jinja/tests/fixtures/glm54-chat-template.jinja"),
                "low_effort",
            ),
            (
                include_str!("../../jinja/tests/fixtures/ling33-chat-template.jinja"),
                "switch",
            ),
            (
                include_str!("../tests/fixtures/hy4-chat-template.jinja"),
                "off_word",
            ),
            (
                include_str!("../tests/fixtures/qwen3-instruct-2507-chat-template.jinja"),
                "neither",
            ),
            (super::testserve::TEMPLATE, "neither"),
        ];
        for (template, want) in cases {
            let (addr, _state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let (status, body) = roundtrip(addr, "GET", "/props", "");
            assert_eq!(status, 200, "{body}");
            let props: Value = serde_json::from_str(&body).expect("/props is JSON");
            assert_eq!(props["thinking_off"], want, "{body}");
        }
    }

    /// What each chat template takes ([`TemplateCaps::probe`]), read from its renders with the
    /// object-argument flag the server derives for it: every template whose markup the server
    /// parses renders a history call, two calls and a system message, and Minimax's, whose markup
    /// no scan reads, is refused its tools and so its parallel calls.
    #[test]
    fn the_templates_name_what_they_take() {
        macro_rules! template {
            ($name:literal) => {
                (
                    $name,
                    include_str!(concat!("../tests/fixtures/", $name, "-chat-template.jinja")),
                )
            };
        }
        let more = [
            template!("inkling2-mini"),
            template!("musespark"),
            template!("mistral-large4"),
            template!("hy4"),
            template!("minimaxm31"),
            (
                "ling33",
                include_str!("../../jinja/tests/fixtures/ling33-chat-template.jinja"),
            ),
        ];
        for (name, source) in FIXTURE_TEMPLATES.iter().chain(&more) {
            let t = ChatTemplate::parse(source).expect("a template");
            let format = ToolFormat::of_chat_template(&t);
            let caps = TemplateCaps::probe(&t, format, needs_object_arguments(&t));
            let parsed = *name != "minimaxm31";
            assert_eq!(
                caps.props(),
                json!({
                    "supports_tools": parsed,
                    "supports_tool_calls": true,
                    "supports_parallel_tool_calls": parsed,
                    "supports_system_role": true,
                }),
                "{name}: {format:?}"
            );
            assert_eq!(caps.tools(), parsed, "{name}");
        }
        let mock = ChatTemplate::parse(super::testserve::TEMPLATE).expect("a template");
        assert_eq!(
            TemplateCaps::probe(&mock, ToolFormat::Unparsed, false).props(),
            json!({
                "supports_tools": false,
                "supports_tool_calls": false,
                "supports_parallel_tool_calls": false,
                "supports_system_role": true,
            }),
            "mock: its template prints a message's content and nothing of a call"
        );
    }

    /// Each key is false where the template does not take what it names, and no other key moves
    /// with it: a template that drops the system message, one that writes only a message's first
    /// call, one that refuses the `tool` role, and one whose calls are not a markup the server
    /// reads.
    #[test]
    fn a_key_is_false_where_the_template_does_not_take_it() {
        // A Hermes template: each call a `<tool_call>` around a JSON object.
        let template = |system: &str, calls: &str, tool: &str| {
            format!(
                "{{%- for m in messages -%}}{system}{tool}{{{{ '<' ~ m.role ~ '>' ~ m.content }}}}\
                 {{%- for c in m.tool_calls or [] -%}}{calls}{{%- endfor -%}}{{%- endfor -%}}\
                 {{%- for f in tools or [] -%}}{{{{ f.function.name }}}}{{%- endfor -%}}"
            )
        };
        let call = r#"<tool_call>{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}</tool_call>"#;
        let first = format!("{{%- if loop.first -%}}{call}{{%- endif -%}}");
        let system = "{%- if m.role == 'system' -%}{%- continue -%}{%- endif -%}";
        let tool = "{%- if m.role == 'tool' -%}{{ raise_exception('no tool role') }}{%- endif -%}";
        let plain_call = "{{ c.function.name }} {{ c.function.arguments | tojson }}";
        let cases = [
            ("all four", template("", call, ""), [true, true, true, true]),
            (
                "no system",
                template(system, call, ""),
                [true, true, true, false],
            ),
            (
                "one call",
                template("", &first, ""),
                [true, true, false, true],
            ),
            (
                "no tool role",
                template("", call, tool),
                [true, false, false, true],
            ),
            (
                "no markup",
                template("", plain_call, ""),
                [false, true, false, true],
            ),
        ];
        for (name, source, [tools, tool_calls, parallel, system_role]) in cases {
            let t = ChatTemplate::parse(&source).expect("a template");
            let format = ToolFormat::of_chat_template(&t);
            assert_eq!(
                format == ToolFormat::Hermes,
                name != "no markup",
                "{name}: {format:?}"
            );
            let caps = TemplateCaps::probe(&t, format, needs_object_arguments(&t));
            assert_eq!(
                caps.props(),
                json!({
                    "supports_tools": tools,
                    "supports_tool_calls": tool_calls,
                    "supports_parallel_tool_calls": parallel,
                    "supports_system_role": system_role,
                }),
                "{name}"
            );
        }
    }

    /// `/props`' `chat_template_caps` and `/api/show`'s `capabilities` state one answer: a
    /// template whose markup the server reads lists `tools` there and `supports_tools` here, and
    /// one it does not read, neither, which is the request's 501 told before the request.
    #[test]
    fn props_and_show_state_one_answer_about_tools() {
        for (template, tools) in [
            (
                include_str!("../tests/fixtures/qwen3-chat-template.jinja"),
                true,
            ),
            (super::testserve::TEMPLATE, false),
        ] {
            let (addr, state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let (status, body) = roundtrip(addr, "GET", "/props", "");
            assert_eq!(status, 200, "{body}");
            let props: Value = serde_json::from_str(&body).expect("/props is JSON");
            assert_eq!(props["chat_template_caps"], state.caps.props(), "{body}");
            assert_eq!(
                props["chat_template_caps"]["supports_tools"], tools,
                "{body}"
            );
            let (status, body) = roundtrip(addr, "POST", "/api/show", r#"{"model":"mock"}"#);
            assert_eq!(status, 200, "{body}");
            let show: Value = serde_json::from_str(&body).expect("/api/show is JSON");
            let listed = show["capabilities"]
                .as_array()
                .is_some_and(|c| c.iter().any(|v| v == "tools"));
            assert_eq!(listed, tools, "{body}");
            let tool_request = roundtrip(
                addr,
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,
                    "tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}"#,
            );
            assert_eq!(tool_request.0 != 501, tools, "{}", tool_request.1);
        }
    }

    /// A coding agent's tools under `tool_choice: auto`, with schemas outside the subset among
    /// them, are held: a model that leaves out the markup which ends a call's value answers the
    /// call it was writing, and one that writes a value only a widened schema takes answers that
    /// value, streamed and not. One stderr line a request, whatever its choices, names the first
    /// tool and path that is not held to its schema; a request whose tools are all held prints
    /// none, and one whose tools cannot be told apart says its calls are not held. Mutants: the
    /// first schema outside the subset drops the watch, and the broken call is a 500; the line
    /// printed for each choice; the client's text printed as it is, or with its control
    /// characters alone escaped.
    #[test]
    fn an_agents_tools_are_held_and_the_request_says_how_far() {
        let agent: Value = serde_json::from_str(include_str!("../tests/fixtures/agent-tools.json"))
            .expect("the fixture is JSON");
        let hermes = include_str!("../tests/fixtures/qwen3-chat-template.jinja");
        let qwen = include_str!("../tests/fixtures/qwen38-chat-template.jinja");
        let env = json!({"command": "make", "env": {"CC": "clang", "V": "1"}});
        let ask = |template: &str, script: &str, more: Value| {
            let (addr, state, _ended) = super::testserve::spawn(
                Box::new(crate::ScriptedEngine::new(65536, script)),
                templated(template),
            );
            let mut body = json!({"messages": [{"role": "user", "content": "q"}],
                "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": false}});
            let o = body.as_object_mut().expect("a body");
            o.extend(more.as_object().expect("fields").clone());
            let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
            assert_eq!(status, 200, "{script}: {text}");
            let lines: Vec<String> = state
                .shared
                .notes()
                .into_iter()
                .filter(|l| l.contains("tool calls are"))
                .collect();
            (text, lines)
        };
        let calls = [
            // The call's JSON and its element left open where the value ends.
            (
                hermes,
                "<tool_call>\n{\"name\": \"TaskStop\", \"arguments\": {\"task_id\": \"7\"\n</tool_call>",
                "TaskStop",
                json!({"task_id": "7"}),
            ),
            (
                qwen,
                "<tool_call>\n<function=TaskStop>\n<parameter=task_id>\n7\n</parameter>\n</tool_call>",
                "TaskStop",
                json!({"task_id": "7"}),
            ),
            (
                hermes,
                "<tool_call>\n{\"name\": \"Shell\", \"arguments\": {\"command\": \"make\", \"env\": \
                 {\"CC\": \"clang\", \"V\": \"1\"}}}\n</tool_call>",
                "Shell",
                env.clone(),
            ),
            (
                qwen,
                "<tool_call>\n<function=Shell>\n<parameter=command>\nmake\n</parameter>\n\
                 <parameter=env>\n{\"CC\": \"clang\", \"V\": \"1\"}\n</parameter>\n</function>\n\
                 </tool_call>",
                "Shell",
                env,
            ),
        ];
        for (template, script, name, args) in &calls {
            for stream in [false, true] {
                let (text, lines) =
                    ask(template, script, json!({"tools": agent, "stream": stream}));
                let parts: Vec<Value> = if stream {
                    text.lines()
                        .filter_map(|l| l.strip_prefix("data: "))
                        .filter(|d| *d != "[DONE]")
                        .map(|d| serde_json::from_str::<Value>(d).expect("a chunk"))
                        .map(|c| c["choices"][0].clone())
                        .collect()
                } else {
                    let v: Value = serde_json::from_str(&text).expect("JSON");
                    vec![v["choices"][0].clone()]
                };
                let of = if stream { "delta" } else { "message" };
                let pieces: Vec<&Value> = parts
                    .iter()
                    .filter_map(|c| c[of]["tool_calls"].as_array())
                    .flatten()
                    .collect();
                let head = &pieces[0]["function"]["name"];
                assert_eq!(head, name, "{script}: {text}");
                let written: String = pieces
                    .iter()
                    .filter_map(|p| p["function"]["arguments"].as_str())
                    .collect();
                let read: Value = serde_json::from_str(&written).expect("JSON arguments");
                assert_eq!(read, *args, "{script}: {text}");
                assert!(text.contains("\"finish_reason\":\"tool_calls\""), "{text}");
                let [line] = &lines[..] else {
                    panic!("one line a request: {lines:?}");
                };
                assert!(
                    line.starts_with("bloomery-serve: request ")
                        && line.contains(
                            " /v1/chat/completions: its tool calls are held to a wider schema than \
                             its tools', first at tools[0].Shell.parameters.properties.command: the \
                             keyword \"minLength\" is not supported by this server"
                        ),
                    "{line}"
                );
            }
        }
        let stop = agent.as_array().expect("tools").iter();
        let stop = stop.filter(|t| t["function"]["name"] == "TaskStop");
        let stop: Vec<&Value> = stop.collect();
        // A name of the client's own, with a line feed and of any length, is one short line.
        let long = format!("a\nb{}", "c".repeat(5000));
        let odd = json!({"type": "function", "function": {"name": "f", "parameters":
            {"type": "object", "properties": {"o": {"type": "object",
                "properties": {long: {"type": "string", "pattern": "x"}}}}}}});
        // One that would end the line or turn it around where a terminal reads Unicode.
        let turned = "a\u{2028}b\u{202e}c";
        let shown = "properties.a\\u{2028}b\\u{202e}c";
        let turned = json!({"type": "function", "function": {"name": "f", "parameters":
            {"type": "object", "properties": {turned: {"type": "string", "pattern": "x"}}}}});
        for (tools, choices, says) in [
            (json!([odd]), 1, Some("properties.o.properties.a\\nbccc")),
            (json!([turned]), 1, Some(shown)),
            (json!([stop[0]]), 1, None),
            (json!(agent), 2, Some("held to a wider schema")),
            (
                json!([stop[0], stop[0]]),
                2,
                Some(
                    "not held to its tools' names or schemas: tools[1]: the tool TaskStop is listed twice",
                ),
            ),
        ] {
            let (_, lines) = ask(hermes, "Done.", json!({"tools": tools, "n": choices}));
            assert_eq!(lines.len(), usize::from(says.is_some()), "{lines:?}");
            assert!(
                lines.iter().all(|l| {
                    l.contains(says.unwrap_or_default())
                        && !l.contains(['\n', '\u{2028}', '\u{202e}'])
                        && l.chars().count() < 500
                }),
                "{lines:?}"
            );
        }
    }

    /// A tool request in `tool_choice` auto whose model ends its sequence inside the think span
    /// gets what it always got, an HTTP 200 with `finish_reason` `stop`, no content and no call,
    /// and now the fact: `timings.think_open` (with `think_chars`, the reasoning's characters as
    /// the reply carries them) on a non-streamed answer and on a stream's final chunk, and one
    /// stderr line with the request's slot, its generated ids and the span's characters. It holds
    /// for a call the server watches for and for one it leaves to the model (a tool listed
    /// twice), on a template that leaves the span for the model to open and on one
    /// whose prompt opens it. A reply that closed the span, one that answered with no span, and
    /// one that called a tool carry none of it. Mutants: the booking at the end of the sequence
    /// dropped (no field, no line); the field booked for a reply whose span closed; the booking
    /// kept to a watched call (the unwatched cases fail).
    #[test]
    fn a_tool_request_that_ends_inside_the_think_span_says_so() {
        // (template, whether its prompt opens the span, a call's markup)
        let templates = [
            (
                include_str!("../tests/fixtures/qwen3-chat-template.jinja"),
                false,
                "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>",
            ),
            (
                include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
                true,
                "<tool_call>\n<function=get_time>\n</function>\n</tool_call>",
            ),
        ];
        let watched = json!([{"type": "function", "function": {"name": "get_time",
            "parameters": {"type": "object", "properties": {}}}}]);
        // The tool listed twice, which no call can tell apart: the reply is left to the model,
        // no watch.
        let unwatched = json!([watched[0], watched[0]]);
        let ask = |template: &str, tools: &Value, script: &str, stream: bool| {
            let (addr, state, _ended) = super::testserve::spawn(
                Box::new(crate::ScriptedEngine::new(4096, script)),
                templated(template),
            );
            let body = json!({"messages": [{"role": "user", "content": "q"}], "tools": tools,
                "stream": stream, "max_tokens": 200});
            let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
            assert_eq!(status, 200, "{text}");
            let (timings, reasoning) = if stream {
                let chunks: Vec<Value> = text
                    .lines()
                    .filter_map(|l| l.strip_prefix("data: "))
                    .filter(|d| *d != "[DONE]")
                    .map(|d| serde_json::from_str::<Value>(d).expect("a chunk"))
                    .collect();
                let last = chunks
                    .iter()
                    .rfind(|c| c.get("timings").is_some())
                    .expect("a chunk with the timings");
                let reasoning: String = chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
                    .collect();
                (last["timings"].clone(), reasoning)
            } else {
                let v: Value = serde_json::from_str(&text).expect("JSON");
                let reasoning = v["choices"][0]["message"]["reasoning_content"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                (v["timings"].clone(), reasoning)
            };
            let lines: Vec<String> = state
                .shared
                .notes()
                .into_iter()
                .filter(|l| l.contains("ended inside the think span"))
                .collect();
            (timings, reasoning, lines, text)
        };
        // A server a request is a socket and a thread that live until the test binary ends, and
        // the gate's process holds a limited number of descriptors: each template, tool set and
        // transport is met by the open cases below, in a half fraction of their product, and each
        // reply that must carry nothing by one case of its own.
        let open_cases = [
            (0, "watched", false),
            (0, "unwatched", true),
            (1, "watched", true),
            (1, "unwatched", false),
        ];
        for (which_template, set, stream) in open_cases {
            let (template, in_prompt, _) = templates[which_template];
            let tools = if set == "watched" {
                &watched
            } else {
                &unwatched
            };
            let which = format!("template {which_template}, {set} tools, stream {stream}");
            let opener = if in_prompt { "" } else { "<think>\n" };
            let open = format!("{opener}Need the time. Let me think about it for a while");
            let (t, reasoning, lines, text) = ask(template, tools, &open, stream);
            assert_eq!(t["think_open"], true, "{which}: {t}");
            let chars = t["think_chars"].as_u64().expect("think_chars");
            assert!(chars > 0, "{which}: {t}");
            assert_eq!(
                chars as usize,
                reasoning.chars().count(),
                "{which}: the characters are the reply's own reasoning: {t}"
            );
            assert!(
                text.contains("\"finish_reason\":\"stop\""),
                "{which}: the finish reason stays stop: {text}"
            );
            assert!(!text.contains("tool_calls"), "{which}: {text}");
            let [line] = &lines[..] else {
                panic!("{which}: one line a request: {lines:?}");
            };
            assert!(
                line.contains(": slot 0: the sequence ended inside the think span")
                    && line.contains(&format!("{chars} characters of reasoning")),
                "{which}: {line}"
            );
        }
        let (qwen3, _, qwen3_call) = templates[0];
        let (qwen38, _, qwen38_call) = templates[1];
        for (template, tools, stream, script, why) in [
            (
                qwen3,
                &watched,
                false,
                "<think>\nNeed the time.\n</think>\n\nHi.".to_owned(),
                "a closed span and an answer",
            ),
            (
                qwen3,
                &unwatched,
                true,
                "Hi.".to_owned(),
                "an answer with no span",
            ),
            (
                qwen38,
                &unwatched,
                false,
                format!("Need.\n</think>\n\n{qwen38_call}"),
                "a call",
            ),
            (
                qwen3,
                &watched,
                true,
                format!("<think>\nNeed.\n</think>\n\n{qwen3_call}"),
                "a call",
            ),
        ] {
            let (t, _, lines, _) = ask(template, tools, &script, stream);
            assert!(t.get("think_open").is_none(), "{why}, stream {stream}: {t}");
            assert!(lines.is_empty(), "{why}, stream {stream}: {lines:?}");
        }
    }

    /// `/props` declares `"reasoning_budget": "request"` where a request's `reasoning_budget` caps a
    /// think span: the seat takes the field and the template names its think tags. Three classes:
    /// a template with the span declares it and takes a budget of 5; a template without the span
    /// (the test server's) does not declare it, and a budget sent to it is accepted as before
    /// (nothing is spent: no span opens); a template whose family refuses the field (Inkling 2,
    /// whose thinking no budget closes) does not declare it and answers a 400 naming the field.
    /// Muse Spark's templates name no think tag and declare it for the message to `self`. Mutants:
    /// the key written on every seat that takes the field (the span-less template's case goes red),
    /// and on every seat (the refusing template's case); `span_tags` answering `state.think` for
    /// Muse Spark (its declaration goes).
    #[test]
    fn props_declares_the_per_request_reasoning_budget_where_it_is_taken() {
        // (template, declared in /props, a budget of 5 is refused)
        for (template, declared, refused) in [
            (
                include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
                true,
                false,
            ),
            (
                include_str!("../tests/fixtures/qwen3-chat-template.jinja"),
                true,
                false,
            ),
            (super::testserve::TEMPLATE, false, false),
            (
                include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja"),
                false,
                true,
            ),
            // PIN(2026-12-27): Muse Spark declares the field and takes a budget of 5 where it refused
            // it: the tracker reads the message to `self`, whose start its template names
            // (`a_budget_ends_muse_sparks_message_to_self` counts the ids). With `span_tags`
            // answering `state.think` the declaration is gone.
            (
                include_str!("../tests/fixtures/musespark-chat-template.jinja"),
                true,
                false,
            ),
            (
                include_str!("../tests/fixtures/glimmer-chat-template.jinja"),
                true,
                false,
            ),
        ] {
            let (addr, _state, _ended) = super::testserve::spawn(
                Box::new(crate::MockEngine::new(4096)),
                templated(template),
            );
            let (status, body) = roundtrip(addr, "GET", "/props", "");
            assert_eq!(status, 200, "{body}");
            let props: Value = serde_json::from_str(&body).expect("/props is JSON");
            if declared {
                assert_eq!(props["reasoning_budget"], "request", "{body}");
            } else {
                assert!(props.get("reasoning_budget").is_none(), "{body}");
            }
            let (status, answer) = roundtrip(
                addr,
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"reasoning_budget":5}"#,
            );
            assert_eq!(
                status == 200,
                !refused,
                "a budget is refused where the family refuses the field and taken everywhere else, \
                 the declaration or not: {answer}"
            );
            if refused {
                assert!(
                    answer.contains("\"param\":\"reasoning_budget\""),
                    "{answer}"
                );
            }
        }
    }

    /// `/props`' `thinking_off_with_tools` says what a request for no thinking gets when its
    /// output is scanned for tool calls: `"may_think"` on Inkling 2's template, whose such
    /// request keeps the template's effort-0 prompt where the same request with no tools ends
    /// its prompt in the answer block, and `"same"` on every other.
    #[test]
    fn props_names_what_thinking_off_does_with_tools() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
        for (template, want) in [
            (
                include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja"),
                "may_think",
            ),
            (
                include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
                "same",
            ),
            (
                include_str!("../tests/fixtures/musespark-chat-template.jinja"),
                "same",
            ),
            (super::testserve::TEMPLATE, "same"),
        ] {
            let (addr, _state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let (status, body) = roundtrip(addr, "GET", "/props", "");
            assert_eq!(status, 200, "{body}");
            let props: Value = serde_json::from_str(&body).expect("/props is JSON");
            assert_eq!(props["thinking_off_with_tools"], want, "{body}");
            let prompt = |extra: Value| {
                let mut body = json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "none",
                });
                body.as_object_mut()
                    .expect("an object")
                    .extend(extra.as_object().expect("an object").clone());
                let (status, answer) = applied(addr, &body);
                assert_eq!(status, 200, "{answer}");
                applied_prompt(&answer)
            };
            let answer_block = |p: &str| p.ends_with(inkling::ANSWER);
            if want == "may_think" {
                assert!(answer_block(&prompt(json!({}))), "{template:.40}");
                assert!(
                    !answer_block(&prompt(json!({"tools": tools}))),
                    "a request that scans for calls keeps the template's own prompt"
                );
            } else {
                assert!(!answer_block(&prompt(json!({}))));
            }
        }
    }

    /// A slot save never takes a cache file's name, the restart file's among them, in any letter
    /// case: the 400 names the field and the reason, and the file in the folder keeps its bytes. A
    /// name with the ending inside it is a slot file's and saves. Mutants: the check dropped from
    /// `slot_request` (the save answers 200 and the file is the slot's); its case kept (the last name
    /// saves, over the first file where the file system folds case).
    #[test]
    fn a_slot_save_does_not_replace_a_cache_file() {
        let dir = std::env::temp_dir().join(format!("bloomery-slotname-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the slot files' directory");
        let mut config = super::testserve::mock_config();
        config.slot_save_path = Some(dir.clone());
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), config);
        let (status, body) = roundtrip(
            addr,
            "POST",
            "/completion",
            r#"{"prompt":"ab","n_predict":1}"#,
        );
        assert_eq!(status, 200, "{body}");
        let save = |name: &str| {
            let body = json!({ "filename": name }).to_string();
            roundtrip(addr, "POST", "/slots/0?action=save", &body)
        };
        let held = ["work.bcache", "restart-0123456789ab.bcache"];
        for name in held {
            std::fs::write(dir.join(name), b"a cache").expect("a cache file");
        }
        for name in held.into_iter().chain(["WORK.BCACHE"]) {
            let (status, body) = save(name);
            assert_eq!(status, 400, "{name}: {body}");
            assert!(
                body.contains("\"param\":\"filename\"")
                    && body.contains("is a cache file's name (.bcache ends every one"),
                "{name}: {body}"
            );
        }
        for name in held {
            let bytes = std::fs::read(dir.join(name)).expect("the cache file");
            assert_eq!(bytes, b"a cache", "{name} was replaced");
        }
        let (status, body) = save("work.bcache.bin");
        assert_eq!(status, 200, "a slot file's name: {body}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The rules a slot action's file name is held to, on Windows and elsewhere: a name with a `~` and
    /// a digit is refused on Windows for a save and a restore alike and is a plain name elsewhere, a
    /// cache file's name is refused for a save everywhere, and each refusal names the field and its
    /// reason. The server asks with the system it runs on. Mutants: the short-name rule dropped, asked
    /// of a save alone, or asked on every system; `cfg!(windows)` in `slot_request` written `false` (on
    /// Windows the last request is no 400).
    #[test]
    fn a_slot_file_name_is_no_short_name_on_windows() {
        let refusal = |f: &str, saves, windows| -> Option<String> {
            super::slot_file_name(f, saves, windows)
                .err()
                .map(|e| format!("{} {:?} {}", e.code, e.param, e.message))
        };
        for name in ["WORK~1.BCA", "WORK~1.BIN", "restar~2.bca", "a~3"] {
            for saves in [true, false] {
                let said = refusal(name, saves, true).expect(name);
                assert!(
                    said.starts_with("400 Some(\"filename\") Invalid filename: ")
                        && said.contains("short names Windows gives"),
                    "{said}"
                );
                assert_eq!(refusal(name, saves, false), None, "{name} elsewhere");
            }
        }
        for windows in [true, false] {
            for name in ["work~.bin", "work-1.bin", "~backup"] {
                assert_eq!(refusal(name, true, windows), None, "{name}");
            }
            let said = refusal("work.bcache", true, windows).expect("a cache file's name");
            assert!(said.contains("is a cache file's name"), "{said}");
            assert_eq!(refusal("work.bcache", false, windows), None);
            assert!(refusal("a/b", false, windows).is_some());
        }
        let mut req = super::closing();
        req.query = vec![("action".to_owned(), "save".to_owned())];
        req.body = br#"{"filename":"WORK~1.BCA"}"#.to_vec();
        assert_eq!(super::slot_request(&req, "0", 1).is_err(), cfg!(windows));
    }

    /// A sampler factory that refuses a request's parameters ends that request
    /// with a 400 carrying the refusal, on every route and stream or not, before
    /// the request takes a slot: a greedy request builds no sampler and runs, a
    /// sampled one that is not refused runs, and the one slot is free after
    /// each.
    #[test]
    fn a_refusing_sampler_factory_is_the_requests_400() {
        let inner = crate::sampling::reference_factory();
        let asked = Arc::new(AtomicUsize::new(0));
        let mut config = super::testserve::mock_config();
        config.sampler = Some({
            let asked = Arc::clone(&asked);
            Arc::new(move |p: &SamplingParams| {
                asked.fetch_add(1, Ordering::SeqCst);
                if p.top_k == 7 {
                    return Err(SamplerRefused("top_k 7 is not takeable".to_owned()));
                }
                inner(p)
            })
        });
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), config);
        let completion = |extra: Value| {
            let mut b = json!({"prompt": "ab", "n_predict": 1});
            b.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            b
        };
        let chat = |extra: Value| {
            let mut b = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1});
            b.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            b
        };
        let refusal = "the sampler refuses the sampling parameters: top_k 7 is not takeable";
        for (path, body) in [
            ("/completion", completion(json!({"top_k": 7}))),
            (
                "/completion",
                completion(json!({"top_k": 7, "stream": true})),
            ),
            ("/v1/chat/completions", chat(json!({"top_k": 7}))),
            (
                "/v1/chat/completions",
                chat(json!({"top_k": 7, "stream": true})),
            ),
            ("/v1/completions", completion(json!({"top_k": 7}))),
        ] {
            let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
            assert_eq!(status, 400, "{path} {body}: {text}");
            assert_eq!(message_of(&text), refusal, "{path} {body}");
        }
        assert_eq!(
            asked.load(Ordering::SeqCst),
            5,
            "each refused request asked once"
        );
        // Greedy: no sampler is built, so the factory is not asked.
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/completion",
            &completion(json!({"top_k": 7, "temperature": 0})).to_string(),
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!(
            asked.load(Ordering::SeqCst),
            5,
            "a greedy request asks nothing"
        );
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/completion",
            &completion(json!({})).to_string(),
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!(asked.load(Ordering::SeqCst), 6);
        let (status, text) = roundtrip(addr, "GET", "/health", "");
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).expect("JSON");
        assert_eq!(v["slots_idle"], 1, "{v}");
    }

    /// A round of two slots whose rows split into one step and one drafted
    /// pass — a request that asks for probabilities steps beside a greedy
    /// one that passes — runs the pass as the engine's
    /// `advance`, the call a request alone makes, not as a round of one row
    /// ([`crate::Engine::advance_slots`] is called with two rows or more). The
    /// long greedy request holds the engine thread in its prompt call until
    /// the short stepping one waits behind it, so the two share rounds, which
    /// the call log shows as a pass, a step and a pass in a row.
    #[test]
    fn a_mixed_rounds_single_pass_is_an_advance() {
        use crate::mock::{DraftMock, Hold, MockCall};
        use std::sync::Mutex;
        let log = Arc::new(Mutex::new(Vec::new()));
        let hold = Arc::new(Hold::default());
        let mock = DraftMock::new(4096)
            .with_slots(2)
            .logged(Arc::clone(&log))
            .holding(Arc::clone(&hold));
        let server = super::Server::bind_with(
            "127.0.0.1:0",
            Box::new(mock),
            super::testserve::mock_config(),
            SlotConfig {
                parallel: 2,
                ..SlotConfig::default()
            },
        )
        .expect("bind");
        let addr = server.local_addr().expect("addr");
        let (_state, _ended) = server.start().expect("start");
        // Each request is written and its answer read once the engine thread
        // is free, so the two share rounds without a thread of the test's own.
        let ask = |body: Value| {
            super::testserve::send_request(addr, "POST", "/completion", &[], &body.to_string())
        };
        let long = ask(
            json!({"prompt": "abcabcabc", "n_predict": 60, "temperature": 0,
                   "cache_prompt": false}),
        );
        assert!(
            hold.reached(1, Duration::from_secs(10)),
            "the long prompt never reached the engine"
        );
        let short = ask(
            json!({"prompt": "abacadae", "n_predict": 12, "temperature": 0,
                   "n_probs": 1, "cache_prompt": false}),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !roundtrip(addr, "GET", "/metrics", "")
            .1
            .contains("llamacpp:requests_deferred 1")
        {
            assert!(Instant::now() < deadline, "the short request never queued");
            std::thread::sleep(Duration::from_millis(20));
        }
        hold.open();
        for (name, mut stream) in [("long", long), ("short", short)] {
            let mut answer = String::new();
            stream.read_to_string(&mut answer).expect(name);
            assert_eq!(
                answer.split_whitespace().nth(1),
                Some("200"),
                "{name}: {answer}"
            );
        }
        let calls = log.lock().expect("the call log").clone();
        assert!(
            !calls.contains(&MockCall::AdvanceSlots(1)),
            "a pass of one row went through advance_slots: {calls:?}"
        );
        assert!(
            calls
                .windows(3)
                .any(|w| w == [MockCall::Advance, MockCall::Next, MockCall::Advance]),
            "no round carried a step and a pass: {calls:?}"
        );
    }

    // ---------------------------------------------------------------- API keys

    /// The key every key test sets: known bytes, so a leak is a named string.
    const KEY: &str = "sk-this-is-the-secret-key";
    /// `KEY` as the `Authorization` header carries it; the assert pins the
    /// two spellings together.
    const BEARER: &str = "Bearer sk-this-is-the-secret-key";

    fn auth(v: &'static str) -> [(&'static str, &'static str); 1] {
        [("Authorization", v)]
    }

    fn xkey(v: &'static str) -> [(&'static str, &'static str); 1] {
        [("X-Api-Key", v)]
    }

    /// The key check over a real socket, as llama-server's security tests
    /// drive it: the public paths answer without a key; a generation request
    /// without one, or with a wrong one — `Bearer`-prefixed or bare — is
    /// llama-server's 401 (`Invalid API Key`, `authentication_error`, the
    /// JSON content type); a valid key answers 200 from either header, with
    /// or without the `Bearer ` prefix; `OPTIONS` passes with no key at all,
    /// as llama-server's pre-routing handler answers it before the check, and
    /// allows every method a route takes, `DELETE` included.
    #[test]
    fn the_key_check_answers_llama_servers_401_and_lets_the_keyed_through() {
        assert_eq!(BEARER, format!("Bearer {KEY}"));
        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let (addr, _state, _ended) = super::testserve::spawn_keyed(keys);

        for path in ["/health", "/v1/health"] {
            let (status, _head, body) =
                super::testserve::roundtrip_head(addr, "GET", path, &[], "");
            assert_eq!(status, 200, "{path}: {body}");
        }
        let (status, head, _body) =
            super::testserve::roundtrip_head(addr, "OPTIONS", "/completion", &[], "");
        assert_eq!(status, 204, "OPTIONS passes with no key: {head}");
        assert!(
            head.contains("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS"),
            "the preflight allows every routed method: {head}"
        );

        let ask = r#"{"prompt":"I believe the meaning of life is","max_tokens":4}"#;
        let (status, head, body) =
            super::testserve::roundtrip_head(addr, "POST", "/completion", &[], ask);
        assert_eq!(status, 401, "no key: {body}");
        assert!(
            head.contains("Content-Type: application/json; charset=utf-8"),
            "llama-server's content type: {head}"
        );
        let v: Value = serde_json::from_str(&body).expect("the 401's body is JSON");
        assert_eq!(v["error"]["type"], "authentication_error");
        assert_eq!(v["error"]["message"], "Invalid API Key");
        assert_eq!(v["error"]["code"], 401);

        for wrong in ["Bearer sk-wrong", "sk-wrong", ""] {
            let (status, body) =
                super::testserve::roundtrip(addr, "POST", "/completion", &auth(wrong), ask);
            assert_eq!(status, 401, "Authorization {wrong:?}: {body}");
        }
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/completion", &xkey("sk-wrong"), ask);
        assert_eq!(status, 401, "X-Api-Key wrong: {body}");

        for right in [BEARER, KEY] {
            let (status, body) =
                super::testserve::roundtrip(addr, "POST", "/completion", &auth(right), ask);
            assert_eq!(status, 200, "Authorization {right:?}: {body}");
        }
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/completion", &xkey(KEY), ask);
        assert_eq!(status, 200, "X-Api-Key: {body}");
        assert!(body.contains("content"), "the generation answered: {body}");
    }

    /// A key file line's scope and limits over a real socket: a key whose
    /// `scope=` does not reach the route is a 403 (`permission_error`) and a
    /// route it reaches answers; `inflight=1` refuses a second request with a
    /// 429 and `Retry-After: 1` while a background response the key started
    /// still generates (a call on the stored response passes), and admits
    /// again once it ends, and at once after each answer; `rate=1/m` refuses
    /// the second request with the remaining wait rounded up in `Retry-After` on
    /// the same keep-alive connection, which carries the next request after it.
    #[test]
    fn a_key_files_scope_and_limits_answer_403_and_429() {
        use crate::mock::{DraftMock, Hold};
        use std::io::{BufReader, Write};
        use std::sync::Arc;
        let (keys, _) = crate::flag::key_file(
            "admit",
            "sk-gen scope=inference inflight=1\nsk-look scope=read\nsk-slow rate=1/m\n",
        );
        let hold = Arc::new(Hold::default());
        let mut config = super::testserve::mock_config();
        config.api_keys = keys.expect("the key file");
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(DraftMock::new(4096).holding(Arc::clone(&hold))),
            config,
        );
        // Each answer is bounded: a request the limits should refuse would
        // otherwise wait for the held engine.
        let call = |key: &str, method: &str, path: &str, body: &str| {
            let bearer = format!("Bearer {key}");
            let auth = [("Authorization", bearer.as_str())];
            let mut s = super::testserve::send_request(addr, method, path, &auth, body);
            s.set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            let mut read = BufReader::new(&mut s);
            let (status, head, body) = crate::http::read_test_response(&mut read);
            assert_eq!(read.read(&mut [0]).expect("the connection closes"), 0);
            (
                status,
                head,
                String::from_utf8(body).expect("a UTF-8 response"),
            )
        };
        let ask = r#"{"prompt":"abab","n_predict":2}"#;

        let (status, head, body) = call("sk-look", "POST", "/completion", ask);
        assert_eq!(status, 403, "{body}");
        assert!(head.starts_with("HTTP/1.0 403 Forbidden\r\n"), "{head}");
        let v: Value = serde_json::from_str(&body).expect("the 403's JSON");
        assert_eq!(v["error"]["type"], "permission_error");
        assert_eq!(
            v["error"]["message"],
            "this API key's scope does not reach POST /completion"
        );
        assert_eq!(call("sk-look", "GET", "/props", "").0, 200);
        assert_eq!(call("sk-gen", "GET", "/props", "").0, 403);

        let background = r#"{"input":"abab","background":true,"max_output_tokens":2}"#;
        let (status, _, body) = call("sk-gen", "POST", "/v1/responses", background);
        assert_eq!(status, 200, "{body}");
        let id = serde_json::from_str::<Value>(&body).unwrap()["id"]
            .as_str()
            .expect("the response's id")
            .to_owned();
        assert!(
            hold.reached(1, Duration::from_secs(10)),
            "the background generation never reached the engine"
        );
        let (status, head, body) = call("sk-gen", "POST", "/completion", ask);
        assert_eq!(status, 429, "{body}");
        assert!(
            head.starts_with("HTTP/1.0 429 Too Many Requests\r\n"),
            "{head}"
        );
        assert!(head.contains("Retry-After: 1\r\n"), "{head}");
        let v: Value = serde_json::from_str(&body).expect("the 429's JSON");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("in-flight limit (inflight=1)")),
            "{body}"
        );
        assert_eq!(
            call("sk-slow", "GET", "/props", "").0,
            200,
            "another key's room"
        );
        // A stored-response call runs no generation: it takes no place, so
        // the key can read (or cancel) the response that holds its one.
        let stored = format!("/v1/responses/{id}");
        let (status, _, body) = call("sk-gen", "GET", &stored, "");
        assert_eq!(status, 200, "{body}");
        assert!(super::responses::store_call(
            "POST",
            &format!("{stored}/cancel")
        ));
        assert!(super::responses::store_call("DELETE", &stored));
        assert!(!super::responses::store_call(
            "POST",
            "/v1/responses/input_tokens"
        ));
        hold.open();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (status, _, body) = call("sk-gen", "GET", &stored, "");
            if status == 200 && body.contains(r#""status":"completed""#) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the background response never ended: {body}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(call("sk-gen", "POST", "/completion", ask).0, 200);
        // The place is given back once the answer is written, before its
        // connection closes, so a client that asks again at once is never
        // refused.
        for _ in 0..50 {
            let (status, _, body) = call("sk-gen", "POST", "/tokenize", r#"{"content":"ab"}"#);
            assert_eq!(status, 200, "{body}");
        }

        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        let mut read = BufReader::new(os::try_clone(&client).expect("clone"));
        let mut next = || {
            write!(
                client,
                "POST /tokenize HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-slow\r\n\
                 Content-Length: 16\r\n\r\n{{\"content\":\"ab\"}}"
            )
            .expect("write");
            crate::http::read_test_response(&mut read)
        };
        let (status, head, _) = next();
        assert_eq!(status, 429, "the /props above spent sk-slow's one: {head}");
        // PIN(2026-10-30): wall-clock requests accept elapsed time; admit's unit test pins exact rounding.
        assert!(
            (1..=60).any(|s| head.contains(&format!("Retry-After: {s}\r\n"))),
            "{head}"
        );
        assert!(!head.contains("Connection: close"), "{head}");
        assert_eq!(next().0, 429, "the connection carries the next request");
    }

    /// An answer holds its key's in-flight place while its write is blocked:
    /// with `inflight=1`, a client that reads a large answer's head and then
    /// stops reading keeps the key's one place, so another request of the
    /// key is a 429 until that connection ends.
    #[test]
    fn a_blocked_answer_write_keeps_its_place() {
        use crate::mock::{DraftMock, Hold};
        use std::io::{BufRead, BufReader, Write};
        use std::sync::Arc;

        // Windows completes one large send at once and keeps the data pending
        // for the peer, so the background answer's single 8 MiB write never
        // blocks there; the other answer is written in pieces and does.
        let modes: &[bool] = if cfg!(windows) {
            &[false]
        } else {
            &[false, true]
        };
        for &background in modes {
            let (keys, _) = crate::flag::key_file("blocked", "sk-one inflight=1\n");
            let mut config = super::testserve::mock_config();
            config.api_keys = keys.expect("the key file");
            let hold = Arc::new(Hold::default());
            let (addr, state, _ended) = super::testserve::spawn(
                Box::new(DraftMock::new(64).holding(Arc::clone(&hold))),
                config,
            );
            let auth = [("Authorization", "Bearer sk-one")];
            let small = r#"{"content":"ab"}"#;
            // Both answers exceed the socket buffers, so a reader that
            // stops after the head leaves the writer blocked.
            let (path, large) = if background {
                (
                    "/v1/responses",
                    json!({"input": "abab", "model": "m".repeat(8 << 20),
                        "background": true, "max_output_tokens": 2})
                    .to_string(),
                )
            } else {
                (
                    "/tokenize",
                    json!({"content": "a".repeat(1 << 20), "with_pieces": true}).to_string(),
                )
            };
            let mut big = std::net::TcpStream::connect(addr).expect("connect");
            // PIN(2026-12-08): a guard against a hang, not a claim about speed. The large answer's head takes
            // 7 to 11 s with the machine idle and passed 15 s (WouldBlock) three times under other builds.
            big.set_read_timeout(Some(Duration::from_secs(120)))
                .expect("timeout");
            write!(
                big,
                "POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-one\r\n\
                 Content-Length: {}\r\n\r\n{large}",
                large.len()
            )
            .expect("write");
            let mut read = BufReader::new(big);
            let mut status_line = String::new();
            read.read_line(&mut status_line)
                .expect("the large answer's head");
            assert!(status_line.starts_with("HTTP/1.1 200"), "{status_line}");
            if background {
                loop {
                    let mut line = String::new();
                    assert_ne!(read.read_line(&mut line).expect("queued response head"), 0);
                    if line == "\r\n" {
                        break;
                    }
                }
                // The queued object's first field is its id. Read just
                // that field, leaving the large model string unread.
                let mut first = Vec::new();
                read.read_until(b',', &mut first).expect("the response id");
                assert_eq!(first.pop(), Some(b','));
                first.push(b'}');
                let first: Value = serde_json::from_slice(&first).expect("the id field");
                let id = first["id"].as_str().expect("a response id");
                assert!(hold.reached(1, Duration::from_secs(10)));
                hold.open();
                let holder = state.api_keys.holder(Some("Bearer sk-one"), None);
                let deadline = Instant::now() + Duration::from_secs(15);
                loop {
                    let stored = state
                        .responses
                        .get(holder, id)
                        .expect("the stored response");
                    if matches!(stored["status"].as_str(), Some("completed" | "incomplete")) {
                        break;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "the background generation never ended"
                    );
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            let (status, head, body) =
                super::testserve::roundtrip_head(addr, "POST", "/tokenize", &auth, small);
            assert_eq!(
                status, 429,
                "the blocked write holds the place (background={background}): {head}{body}"
            );
            drop(read);
            let deadline = Instant::now() + Duration::from_secs(15);
            while super::testserve::roundtrip(addr, "POST", "/tokenize", &auth, small).0 != 200 {
                assert!(Instant::now() < deadline, "the place never came back");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    /// Sends `head`, then a body in pieces the server reads after it answered from the head,
    /// and returns the answer's status once the connection ends with EOF: an answer that
    /// closes with request bytes unread still reaches the client.
    fn answer_before_the_body(addr: SocketAddr, head: &str) -> u16 {
        use std::io::{BufReader, Write};
        use std::net::{Shutdown, TcpStream};

        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream.write_all(head.as_bytes()).unwrap();
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(20));
            stream
                .write_all(&[b'x'; 256])
                .expect("the server reads the rest of the request");
        }
        stream.shutdown(Shutdown::Write).unwrap();
        let mut reader = BufReader::new(stream);
        let (status, _, _) = crate::http::read_test_response(&mut reader);
        let mut byte = [0];
        assert_eq!(
            reader
                .read(&mut byte)
                .expect("the connection ends with EOF"),
            0,
            "{head:?}"
        );
        status
    }

    /// Refusals and public bodyless handlers answer headers without `100 Continue` or a body;
    /// authorized requests retain both body framings, the handshake and the next keyed request.
    #[test]
    fn authorization_precedes_bodies_and_preserves_authorized_keep_alive() {
        use crate::http::read_test_response as response;
        use std::io::{BufReader, Write};
        use std::net::TcpStream;

        fn connect(addr: SocketAddr) -> BufReader<TcpStream> {
            let stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            BufReader::new(stream)
        }

        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let (addr, _state, _ended) = super::testserve::spawn_keyed(keys);
        for key in [
            "",
            "Authorization: Bearer sk-wrong\r\n",
            "X-Api-Key: sk-wrong\r\n",
        ] {
            for framing in ["Content-Length: 1024\r\n", "Transfer-Encoding: chunked\r\n"] {
                for expect in ["", "Expect: 100-continue\r\n"] {
                    let mut r = connect(addr);
                    write!(
                        r.get_mut(),
                        "POST /completion HTTP/1.1\r\nConnection: keep-alive\r\n\
                         {key}{framing}{expect}\r\n"
                    )
                    .expect("headers without a body");
                    let (status, head, body) = response(&mut r);
                    assert_eq!(status, 401, "{head}");
                    assert!(head.contains("Connection: close"), "{head}");
                    let v: Value = serde_json::from_slice(&body).expect("the 401's JSON");
                    assert_eq!(v["error"]["type"], "authentication_error");
                    let mut byte = [0];
                    assert_eq!(r.read(&mut byte).expect("the denied connection closes"), 0);
                }
            }
        }

        for (method, path, framing, status) in [
            ("GET", "/health", "Content-Length: 1024\r\n", 200),
            ("GET", "/v1/health", "Transfer-Encoding: chunked\r\n", 200),
            (
                "OPTIONS",
                "/completion",
                "Transfer-Encoding: chunked\r\n",
                204,
            ),
        ] {
            let mut r = connect(addr);
            write!(
                r.get_mut(),
                "{method} {path} HTTP/1.1\r\nConnection: keep-alive\r\n\
                 {framing}Expect: 100-continue\r\n\r\n"
            )
            .expect("public headers without the ignored body");
            let (got, head, _) = response(&mut r);
            assert_eq!(got, status, "{head}");
            assert!(head.contains("Connection: close"), "{head}");
            let mut byte = [0];
            assert_eq!(r.read(&mut byte).expect("the unread public body closes"), 0);
        }
        let denied = "POST /completion HTTP/1.1\r\nContent-Length: 1024\r\n\r\n";
        assert_eq!(answer_before_the_body(addr, denied), 401);

        let ask = r#"{"prompt":"hello","max_tokens":1}"#;
        for chunked in [false, true] {
            let mut r = connect(addr);
            let framing = if chunked {
                "Transfer-Encoding: chunked\r\n".to_owned()
            } else {
                format!("Content-Length: {}\r\n", ask.len())
            };
            write!(
                r.get_mut(),
                "POST /completion HTTP/1.1\r\nAuthorization: {BEARER}\r\n\
                 {framing}Expect: 100-continue\r\n\r\n"
            )
            .expect("authorized headers");
            let (status, _, body) = response(&mut r);
            assert_eq!(status, 100, "continue before sending the body");
            assert!(body.is_empty());
            if chunked {
                write!(r.get_mut(), "{:x}\r\n{ask}\r\n0\r\n\r\n", ask.len()).unwrap();
            } else {
                r.get_mut().write_all(ask.as_bytes()).unwrap();
            }
            let (status, head, body) = response(&mut r);
            assert_eq!(status, 200, "{head}");
            assert!(head.contains("Connection: keep-alive"), "{head}");
            let v: Value = serde_json::from_slice(&body).expect("completion JSON");
            assert!(v.get("content").is_some(), "{v}");

            write!(
                r.get_mut(),
                "GET /props HTTP/1.1\r\nAuthorization: {BEARER}\r\nConnection: close\r\n\r\n"
            )
            .expect("the next keyed request");
            let (status, head, body) = response(&mut r);
            assert_eq!(status, 200, "{head}");
            let v: Value = serde_json::from_slice(&body).expect("props JSON");
            assert!(v.is_object(), "{v}");
            let mut byte = [0];
            assert_eq!(r.read(&mut byte).expect("the final connection closes"), 0);
        }
    }

    /// Ambiguous lengths and broken chunk boundaries are refused before another request can run.
    #[test]
    fn malformed_request_framing_closes_the_connection() {
        use crate::http::read_test_response as response;
        use std::io::{BufReader, Write};
        use std::net::{Shutdown, TcpStream};

        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let mut accepted = Vec::new();
        let next = "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
        let smuggled = format!("Content-Length: 0\r\ncontent-length: {}\r\n", next.len());
        let body = r#"{"content":"x"}"#;
        let whitespace_frames = ["\u{b}", "\u{c}", "\u{85}", "\u{a0}", "\u{2003}", "\r"]
            .into_iter()
            .flat_map(|space| {
                let n = body.len();
                [
                    (
                        "POST /tokenize",
                        format!("Content-Length: {space}{n}\r\n"),
                        format!("{body}{next}"),
                    ),
                    (
                        "POST /tokenize",
                        format!("Content-Length: {n}{space}\r\n"),
                        format!("{body}{next}"),
                    ),
                    (
                        "POST /tokenize",
                        format!("Content-Length: {n},{space}{n}\r\n"),
                        format!("{body}{next}"),
                    ),
                    (
                        "POST /tokenize",
                        "Transfer-Encoding: chunked\r\n".to_owned(),
                        format!("{n:x}{space}\r\n{body}\r\n0\r\n\r\n{next}"),
                    ),
                    (
                        "POST /tokenize",
                        "Transfer-Encoding: chunked\r\n".to_owned(),
                        format!("{n:x}{space};x=y\r\n{body}\r\n0\r\n\r\n{next}"),
                    ),
                    (
                        "POST /tokenize",
                        "Transfer-Encoding: chunked\r\n".to_owned(),
                        format!("{n:x}\r\n{body}\r\n0{space}\r\n\r\n{next}"),
                    ),
                    (
                        "GET /health",
                        format!("Content-Length: {space}0\r\n"),
                        next.to_owned(),
                    ),
                    (
                        "GET /v1/health",
                        format!("Content-Length: 0,{space}0\r\n"),
                        next.to_owned(),
                    ),
                    (
                        "OPTIONS /tokenize",
                        format!("Content-Length: 0{space}\r\n"),
                        next.to_owned(),
                    ),
                ]
            });
        for (start, headers, body) in [
            (
                "POST /tokenize",
                "Content-Length: 2\r\ncontent-length: 3\r\n",
                "{}",
            ),
            ("POST /tokenize", "Content-Length: 2, 3\r\n", "{}"),
            ("POST /tokenize", "Content-Length: 3\r\n", "{}"),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "2\r\n{}JUNK\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "2\r\n{}\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "2\r\n{}XX0\r\n\r\n",
            ),
            ("POST /tokenize", "Transfer-Encoding: chunked\r\n", "2\r\n{"),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "2\r\n{}",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "2\r\n{}\r",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "0\r\nTrailer: value\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "0\r\n\r",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: gzip\r\n",
                "2\r\n{}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n",
                "2\r\n{}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked, gzip\r\n",
                "2\r\n{}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: xchunked\r\n",
                "2\r\n{}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding : chunked\r\n",
                "2\r\n{}\r\n0\r\n\r\n",
            ),
            ("POST /tokenize", "X-Folded\r\nContent-Length: 2\r\n", "{}"),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "+2\r\n{}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                " 2\r\n{}\r\n0\r\n\r\n",
            ),
            ("GET /health", &smuggled, next),
            ("GET /v1/health", &smuggled, next),
            ("OPTIONS /tokenize", &smuggled, next),
            ("GET /health", "Content-Length: +0\r\n", ""),
            ("GET /health", "Content-Length\u{00a0}: 24\r\n", next),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "f \r\n{\"content\":\"x\"}\r\n0\r\n\r\n",
            ),
            (
                "POST /tokenize",
                "Transfer-Encoding: chunked\r\n",
                "f\t\r\n{\"content\":\"x\"}\r\n0\r\n\r\n",
            ),
        ]
        .into_iter()
        .map(|(start, headers, body)| (start, headers.to_owned(), body.to_owned()))
        .chain(whitespace_frames)
        {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
                .write_all(format!("{start} HTTP/1.1\r\n{headers}\r\n{body}").as_bytes())
                .unwrap();
            stream.shutdown(Shutdown::Write).unwrap();
            let mut reader = BufReader::new(stream);
            let (status, head, _) = response(&mut reader);
            if status != 400 || !head.contains("Connection: close") {
                accepted.push(format!("{start} {headers:?} {body:?}: {head}"));
            }
            let mut byte = [0];
            assert_eq!(
                reader
                    .read(&mut byte)
                    .expect("the refused connection closes"),
                0,
                "no next request after malformed framing: {start} {headers:?}"
            );
        }
        assert!(
            accepted.is_empty(),
            "malformed framing accepted: {accepted:?}"
        );
        for (head, status) in [
            (
                "POST /tokenize HTTP/1.1\r\nContent-Length: 2, 3\r\n\r\n",
                400,
            ),
            ("GET /health HTTP/1.1\r\nContent-Length: 1024\r\n\r\n", 200),
        ] {
            assert_eq!(answer_before_the_body(addr, head), status);
        }

        for (headers, body) in [
            (
                format!("Content-Length: {0}\r\ncontent-length: {0}\r\n", body.len()),
                body.to_owned(),
            ),
            (
                format!("Content-Length: {0}, {0}\r\n", body.len()),
                body.to_owned(),
            ),
            (
                format!("Content-Length: \t{0} \t,\t {0}\t \r\n", body.len()),
                body.to_owned(),
            ),
            (
                "Transfer-Encoding: chunked\r\n".to_owned(),
                format!(
                    "{:x};x=y\r\n{body}\r\n0\r\nTrailer: value\r\n\r\n",
                    body.len()
                ),
            ),
            (
                "Transfer-Encoding: chunked\r\n".to_owned(),
                format!(
                    "{:x} \t;x=y\r\n{body}\r\n0\r\nTrailer: value\r\n\r\n",
                    body.len()
                ),
            ),
        ] {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream.write_all(format!("POST /tokenize HTTP/1.1\r\n{headers}\r\n{body}GET /health HTTP/1.1\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
            let mut reader = BufReader::new(stream);
            let (status, head, _) = response(&mut reader);
            assert_eq!(status, 200, "valid framing: {headers:?}");
            assert!(head.contains("Connection: keep-alive"));
            assert_eq!(response(&mut reader).0, 200, "the next request survives");
        }

        for (path, body) in [
            ("/tokenize", r#"{"content":"x"}"#),
            (
                "/completion",
                r#"{"prompt":"x","n_predict":1,"stream":true}"#,
            ),
        ] {
            for length in [
                "Content-Length: 1\r\n",
                "Content-Length: 1\r\nContent-Length: 2\r\n",
                "content-length: 1, 2\r\n",
                "cOnTeNt-LeNgTh: invalid\r\n",
                "Content-Length: \r\n",
            ] {
                let mut stream = TcpStream::connect(addr).expect("connect");
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                stream.write_all(format!("POST {path} HTTP/1.1\r\n{length}Transfer-Encoding: ChUnKeD\r\nExpect: 100-continue\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n{next}", body.len()).as_bytes()).unwrap();
                let mut reader = BufReader::new(stream);
                assert_eq!(response(&mut reader).0, 100, "chunked takes precedence");
                let mut raw = String::new();
                reader
                    .read_to_string(&mut raw)
                    .expect("the response ends with EOF");
                let (head, _) = raw.split_once("\r\n\r\n").expect("response head");
                assert!(
                    head.starts_with("HTTP/1.1 200 "),
                    "{path} {length:?}: {head}"
                );
                assert!(
                    head.contains("Connection: close"),
                    "{path} {length:?}: {head}"
                );
                assert_eq!(
                    raw.matches("HTTP/1.1 ").count(),
                    1,
                    "no pipelined response: {raw}"
                );
                if path == "/completion" {
                    assert!(raw.ends_with("0\r\n\r\n"), "the stream finishes: {raw}");
                }
            }
        }
    }

    /// A body sent gzip or deflate is answered as the bytes it decodes to. A body that does not
    /// decode, carries bytes past its stream or decodes past the body limit is a 400; another
    /// coding, or two, is a 415 whose `Accept-Encoding` names the ones the server reads, sent
    /// before the body is asked for. A request with no body reads as sent.
    #[test]
    fn compressed_request_bodies_are_read_decoded() {
        use crate::http::{MAX_BODY, read_test_response as response};
        use flate2::Compression;
        use flate2::write::{GzEncoder, ZlibEncoder};
        use std::io::{BufReader, Write};
        use std::net::TcpStream;

        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let send = |head: &str, body: &[u8]| {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(60)))
                .unwrap();
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
            let (status, head, body) = response(&mut BufReader::new(stream));
            (
                status,
                head,
                String::from_utf8(body).expect("a UTF-8 answer"),
            )
        };
        let post = |coding: &str, body: &[u8]| {
            let head = format!(
                "POST /tokenize HTTP/1.1\r\nConnection: close\r\nContent-Encoding: {coding}\r\n\
                 Content-Length: {}\r\n\r\n",
                body.len()
            );
            send(&head, body)
        };
        let gzip = |b: &[u8]| {
            let mut e = GzEncoder::new(Vec::new(), Compression::fast());
            e.write_all(b).unwrap();
            e.finish().unwrap()
        };
        let deflate = |b: &[u8]| {
            let mut e = ZlibEncoder::new(Vec::new(), Compression::fast());
            e.write_all(b).unwrap();
            e.finish().unwrap()
        };

        let json = br#"{"content":"hello"}"#;
        let (status, _, plain) = post("identity", json);
        assert_eq!(status, 200, "{plain}");
        for (coding, body) in [
            ("gzip", gzip(json)),
            ("X-GZIP", gzip(json)),
            ("deflate", deflate(json)),
            ("gzip,, identity", gzip(json)),
            (
                "gzip",
                [gzip(br#"{"content":"#), gzip(br#""hello"}"#)].concat(),
            ),
        ] {
            let (status, _, answer) = post(coding, &body);
            assert_eq!((status, answer.as_str()), (200, plain.as_str()), "{coding}");
        }
        let body = gzip(json);
        let chunked = [
            format!("{:x}\r\n", body.len()).as_bytes(),
            &body,
            b"\r\n0\r\n\r\n",
        ]
        .concat();
        let (status, _, answer) = send(
            "POST /tokenize HTTP/1.1\r\nConnection: close\r\nContent-Encoding: gzip\r\n\
             Transfer-Encoding: chunked\r\n\r\n",
            &chunked,
        );
        assert_eq!((status, answer.as_str()), (200, plain.as_str()), "chunked");

        let stream = deflate(json);
        let mebibyte = gzip(&vec![0; 1 << 20]);
        let mut past_deflate = deflate(&vec![0; MAX_BODY + (1 << 20)]);
        *past_deflate.last_mut().expect("a checksum") ^= 1;
        let past = |name: &str| {
            format!(
                "body too large: the {name} body decodes past the limit of {MAX_BODY} bytes ({} MiB)",
                MAX_BODY >> 20
            )
        };
        for (coding, body, says) in [
            (
                "gzip",
                json.to_vec(),
                "the body does not decode as gzip: ".to_owned(),
            ),
            (
                "deflate",
                stream[..stream.len() - 1].to_vec(),
                "the body does not decode as deflate: ".to_owned(),
            ),
            (
                "deflate",
                [&stream[..], b"{}"].concat(),
                "2 bytes follow the body's deflate stream".to_owned(),
            ),
            // A body that decodes to the limit itself is read: the JSON reader refuses its zeros.
            (
                "gzip",
                mebibyte.repeat(MAX_BODY >> 20),
                "invalid JSON body: ".to_owned(),
            ),
            // Decoding stops past the limit, before the bytes that do not decode (a gzip member
            // that is not one, a deflate checksum that is wrong).
            (
                "gzip",
                [mebibyte.repeat((MAX_BODY >> 20) + 1), b"invalid".to_vec()].concat(),
                past("gzip"),
            ),
            ("deflate", past_deflate, past("deflate")),
        ] {
            let (status, _, answer) = post(coding, &body);
            let v: Value = serde_json::from_str(&answer).expect("an error object");
            let message = v["error"]["message"].as_str().expect("a message");
            assert_eq!(status, 400, "{coding}: {answer}");
            assert!(message.starts_with(&says), "{coding}: {message}");
        }

        for coding in ["br", "deflate, gzip"] {
            let (status, head, answer) = send(
                &format!(
                    "POST /tokenize HTTP/1.1\r\nContent-Encoding: {coding}\r\n\
                     Expect: 100-continue\r\nContent-Length: 20\r\n\r\n"
                ),
                b"",
            );
            assert_eq!(status, 415, "refused before 100 Continue: {head}");
            assert!(
                head.contains("\r\nAccept-Encoding: gzip, deflate\r\n"),
                "{head}"
            );
            let v: Value = serde_json::from_str(&answer).expect("an error object");
            assert_eq!(
                v["error"]["message"],
                format!(
                    "unsupported content-encoding {coding:?}: the server reads a body in one coding, \
                     gzip, deflate or identity"
                )
            );
        }

        for length in ["", "Content-Length: 0\r\n"] {
            let (status, _, answer) = send(
                &format!(
                    "GET /v1/models HTTP/1.1\r\nConnection: close\r\nContent-Encoding: br\r\n\
                     {length}\r\n"
                ),
                b"",
            );
            assert_eq!(status, 200, "{length:?}: {answer}");
        }
    }

    /// `POST /shutdown` needs the key even from a loopback peer: without one
    /// it is the 401 and the server keeps serving; with one it is the 200
    /// and the stop, as without keys.
    #[test]
    fn shutdown_needs_the_key_even_from_loopback() {
        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let (addr, state, ended) = super::testserve::spawn_keyed(keys);

        let (status, body) = super::testserve::roundtrip(addr, "POST", "/shutdown", &[], "");
        assert_eq!(status, 401, "no key: {body}");
        assert!(
            ended.recv_timeout(Duration::from_millis(200)).is_err(),
            "the 401 stops nothing"
        );

        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/shutdown", &auth(BEARER), "");
        assert_eq!(status, 200, "the keyed post: {body}");
        match ended.recv_timeout(Duration::from_secs(5)) {
            Ok(End::Shutdown(Stop::Posted(peer))) => {
                assert!(peer.ip().is_loopback(), "the stop names its peer: {peer}")
            }
            Ok(_) => panic!("the end channel carried another end"),
            Err(e) => panic!("the end channel carries no shutdown: {e}"),
        }
        assert!(
            state.shared.wait_loop_end(Duration::from_secs(5)),
            "the engine thread leaves its loop once the stop reaches it"
        );
    }

    /// The Anthropic Messages route takes the key the way Claude Code sends
    /// it: `x-api-key` on both `/v1/messages` and its `count_tokens`.
    #[test]
    fn the_anthropic_messages_route_takes_the_x_api_key_header() {
        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let (addr, _state, _ended) = super::testserve::spawn_keyed(keys);
        let messages = r#"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
        let counting = r#"{"messages":[{"role":"user","content":"hi"}]}"#;

        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/v1/messages", &[], messages);
        assert_eq!(status, 401, "no key: {body}");
        for (path, body_of) in [
            ("/v1/messages", messages),
            ("/v1/messages/count_tokens", counting),
        ] {
            let (status, text) =
                super::testserve::roundtrip(addr, "POST", path, &xkey(KEY), body_of);
            assert_eq!(status, 200, "{path} with x-api-key: {text}");
        }
    }

    /// A key never reaches an answer: with a known key set, a 401 (its head
    /// and body), `/props`, `/slots`, `/metrics`, `/health` and a 400 error
    /// body carry none of the key's bytes, and the one stderr line a
    /// refusal writes (composed by [`deny_line`], pinned below) names the
    /// method, path and peer only.
    #[test]
    fn a_key_never_reaches_an_answer() {
        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let (addr, _state, _ended) = super::testserve::spawn_keyed(keys);

        let ask = r#"{"prompt":"I believe the meaning of life is","max_tokens":4}"#;
        let (status, head, body) =
            super::testserve::roundtrip_head(addr, "POST", "/completion", &[], ask);
        assert_eq!(status, 401, "{body}");
        for text in [&head, &body] {
            assert!(!text.contains(KEY), "the 401 carries no key: {text}");
        }
        for path in ["/props", "/slots", "/metrics", "/health"] {
            let (status, _head, body) =
                super::testserve::roundtrip_head(addr, "GET", path, &auth(BEARER), "");
            assert_eq!(status, 200, "{path}: {body}");
            assert!(!body.contains(KEY), "{path} carries no key: {body}");
        }
        let (status, _head, body) = super::testserve::roundtrip_head(
            addr,
            "POST",
            "/tokenize",
            &auth(BEARER),
            "{ not json",
        );
        assert_eq!(status, 400, "an error body to read: {body}");
        assert!(!body.contains(KEY), "the error body carries no key: {body}");

        let line = deny_line("POST", "/completion", "127.0.0.1:54094", Denied::Key);
        assert!(
            line.contains("POST /completion") && line.contains("127.0.0.1:54094"),
            "{line}"
        );
        assert!(
            !line.contains(KEY),
            "the refusal's line carries no key: {line}"
        );
    }

    /// `/props`' `engine.args` holds back the key: the token after
    /// `--api-key` is `<redacted>`, `--api-key-file`'s token (a file name,
    /// not a key) and every other token stay verbatim, and an argv with no
    /// key flag is unchanged.
    #[test]
    fn argv_redacted_holds_the_key_back() {
        let argv = [
            "bloomery-serve",
            "--host",
            "0.0.0.0",
            "--api-key",
            KEY,
            "--api-key-file",
            "/etc/bloomery/keys",
            "--port",
            "8080",
        ];
        assert_eq!(
            argv_redacted(argv.into_iter().map(str::to_owned)),
            [
                "bloomery-serve",
                "--host",
                "0.0.0.0",
                "--api-key",
                "<redacted>",
                "--api-key-file",
                "/etc/bloomery/keys",
                "--port",
                "8080",
            ]
        );
        let plain = ["bloomery-serve", "--port", "8080"];
        let redacted = argv_redacted(plain.into_iter().map(str::to_owned));
        assert_eq!(redacted, plain, "no key flag, nothing held back");
        assert!(!redacted.join(" ").contains(KEY));
    }

    /// With no key set, every route answers exactly as it does with the
    /// check passed: a server with no keys and a keyed server asked with the
    /// valid key answer the same fixed set — every route the server has —
    /// with the same status, content type and body. The bodies are compared
    /// as JSON with the two leaves two server instances cannot share pinned
    /// to a constant (`created`, the bind time) or dropped (`timings`, the
    /// measured walls); `/metrics` is scraped before any generation for the
    /// same reason (its counters would hold measured seconds). The stream
    /// and `OPTIONS` bodies are text, compared whole.
    #[test]
    fn with_no_keys_set_every_route_answers_as_it_does_with_the_check_passed() {
        let plain = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let mut keys = ApiKeys::default();
        keys.add("--api-key", KEY).unwrap();
        let keyed = super::testserve::spawn_keyed(keys);
        let bearer = auth(BEARER);

        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        let completion = r#"{"prompt":"ab","max_tokens":2}"#;
        let stream = r#"{"prompt":"ab","max_tokens":2,"stream":true}"#;
        let tokenize = r#"{"content":"hello"}"#;
        // `/metrics` first: its counters hold measured seconds once a
        // generation has run.
        let set: &[(&str, &str, &str)] = &[
            ("GET", "/metrics", ""),
            ("GET", "/health", ""),
            ("GET", "/v1/models", ""),
            ("GET", "/props", ""),
            ("GET", "/slots", ""),
            ("POST", "/tokenize", tokenize),
            ("POST", "/completion", completion),
            ("POST", "/v1/chat/completions", chat),
            ("POST", "/completion", stream),
            ("OPTIONS", "/v1/chat/completions", ""),
        ];
        for (method, path, body) in set {
            let (s0, h0, b0) = super::testserve::roundtrip_head(plain.0, method, path, &[], body);
            let (s1, h1, b1) =
                super::testserve::roundtrip_head(keyed.0, method, path, &bearer, body);
            assert_eq!(
                s0, s1,
                "{method} {path}: the check must not change the status"
            );
            let ctype = |h: &str| {
                h.lines()
                    .find(|l| l.starts_with("Content-Type:"))
                    .unwrap_or("no content type")
                    .to_owned()
            };
            assert_eq!(ctype(&h0), ctype(&h1), "{method} {path}: the content type");
            let norm = |b: &str| normalize(b);
            assert_eq!(norm(&b0), norm(&b1), "{method} {path}: the body");
            assert_ne!(s0, 401, "{method} {path}: no key set, no 401");
        }

        /// One body as the comparison takes it: JSON with `created`, `id`
        /// and `seed` (the bind time, the wall-clock-mixed request id, and
        /// the default seed drawn from both) pinned and `timings` dropped; a
        /// stream the same, chunk by chunk;
        /// anything else (`OPTIONS`' empty body) whole.
        fn normalize(body: &str) -> String {
            if let Ok(v) = serde_json::from_str::<Value>(body) {
                return pinned(v).to_string();
            }
            body.lines()
                .map(|l| {
                    let Some(payload) = l.strip_prefix("data: ") else {
                        return l.to_owned();
                    };
                    let v = serde_json::from_str::<Value>(payload).expect("a stream chunk is JSON");
                    format!("data: {v}", v = pinned(v))
                })
                .collect::<Vec<_>>()
                .join("\n")
        }

        /// [`normalize`]'s one JSON value: the clock-bound leaves pinned, the
        /// measured walls dropped.
        fn pinned(mut v: Value) -> Value {
            fn walk(v: &mut Value) {
                // An array's objects carry their own clock leaves (/v1/models' `data[].created`).
                if let Value::Array(a) = v {
                    a.iter_mut().for_each(walk);
                    return;
                }
                let Value::Object(o) = v else { return };
                o.remove("timings");
                for leaf in ["created", "id", "seed"] {
                    if let Some(c) = o.get_mut(leaf) {
                        *c = Value::from(0);
                    }
                }
                for (_k, x) in o.iter_mut() {
                    walk(x);
                }
            }
            walk(&mut v);
            v
        }
    }

    /// The media mock whose two slots take it in turns, parked as `park`.
    struct Turned(crate::MockEngine, Park);

    impl Engine for Turned {
        fn tokenizer(&self) -> Arc<dyn crate::Tokenizer> {
            self.0.tokenizer()
        }
        fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
            self.0.media_model()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), crate::EngineError> {
            self.0.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, crate::EngineError> {
            self.0.next(last, out)
        }
        fn slots(&self) -> usize {
            2
        }
        fn turns(&self) -> Option<Park> {
            Some(self.1)
        }
        fn reset(&mut self) -> Result<(), crate::EngineError> {
            self.0.reset()
        }
        fn ctx_max(&self) -> usize {
            self.0.ctx_max()
        }
        fn describe(&self) -> String {
            self.0.describe()
        }
    }

    /// Slots that park a request as its ids cannot feed its image again, so
    /// an engine of images whose slots take it in turns so is refused by name
    /// at two slots; one slot parks nothing, and slots that park states, or an
    /// engine of no images, serve.
    #[test]
    fn images_refuse_slots_parked_as_ids() {
        let media = || crate::MockEngine::new(64).with_media().0;
        let slots = |n: usize| SlotConfig {
            parallel: n,
            ..SlotConfig::default()
        };
        match check_slots(&Turned(media(), Park::Ids), &slots(2)) {
            Err(ServeError::Slots(why)) => assert!(why.contains("takes images"), "{why}"),
            other => panic!("{:?}", other.map_err(|e| e.to_string())),
        }
        assert!(check_slots(&Turned(media(), Park::Ids), &slots(1)).is_ok());
        let states = Park::States { budget: 1 << 20 };
        assert!(check_slots(&Turned(media(), states), &slots(2)).is_ok());
        let text = Turned(crate::MockEngine::new(64), Park::Ids);
        assert!(check_slots(&text, &slots(2)).is_ok());
    }

    /// A request that answers once the generation is whole sends nothing while
    /// it runs, so a client that left is found by the probe its sink runs at
    /// each event ([`probe_client`], [`run_whole`]): over real sockets, and
    /// with an engine the test paces a step at a time.
    mod gone_client {
        use std::io::{self, Read, Write};
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        use crate::api::{probe_client, relock, testserve};
        use crate::sched::Use;
        use crate::{Engine, EngineError, MockEngine, SavedState, StateError, Tokenizer};

        /// The mock engine with every `next` and every snapshot held at a
        /// gate: the call is counted, then waits for a permit the test sends,
        /// so the test decides how many steps the generation takes and where
        /// a move between slots that take it in turns stands.
        struct Gated {
            inner: MockEngine,
            calls: Arc<AtomicUsize>,
            permits: mpsc::Receiver<()>,
            prefilled: Arc<AtomicUsize>,
        }

        impl Gated {
            fn gate(&self) -> Result<(), EngineError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.permits
                    .recv()
                    .map_err(|_| EngineError("the test's gate closed".to_owned()))
            }
        }

        impl Engine for Gated {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                self.inner.tokenizer()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
                self.prefilled.fetch_add(1, Ordering::SeqCst);
                self.inner.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                logits_out: Option<&mut [f32]>,
            ) -> Result<u32, EngineError> {
                self.gate()?;
                self.inner.next(last, logits_out)
            }
            fn reset(&mut self) -> Result<(), EngineError> {
                self.inner.reset()
            }
            fn ctx_max(&self) -> usize {
                self.inner.ctx_max()
            }
            fn describe(&self) -> String {
                "the gated mock".to_owned()
            }
            fn save_state(&self, out: &mut dyn Write) -> Result<SavedState, StateError> {
                self.gate()?;
                self.inner.save_state(out)
            }
            fn restore_state(&mut self, input: &mut dyn Read) -> Result<SavedState, StateError> {
                self.inner.restore_state(input)
            }
        }

        fn reset(client: TcpStream) {
            os::reset_on_close(&client).expect("the linger option");
            drop(client);
        }

        /// A greedy `/completion` of `prompt` for `n_predict` tokens, its answer unread.
        fn complete(addr: SocketAddr, prompt: &str, n_predict: usize) -> TcpStream {
            let body =
                format!(r#"{{"prompt":"{prompt}","temperature":0,"n_predict":{n_predict}}}"#);
            testserve::send_request(addr, "POST", "/completion", &[], &body)
        }

        /// The whole answer `s` reads, a 200: its JSON body.
        fn answer(mut s: TcpStream) -> serde_json::Value {
            s.set_read_timeout(Some(Duration::from_secs(3)))
                .expect("timeout");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("answer");
            assert!(raw.starts_with("HTTP/1.0 200"), "{raw}");
            serde_json::from_str(raw.split_once("\r\n\r\n").expect("head").1).expect("JSON")
        }

        /// An opened SSE stream holds its key's one place until completion
        /// or disconnect, including while the next engine step is blocked.
        #[test]
        fn a_stream_keeps_its_key_place_until_completion_or_disconnect() {
            use std::io::{BufRead, BufReader};

            for disconnect in [false, true] {
                let calls = Arc::new(AtomicUsize::new(0));
                let (permit, permits) = mpsc::channel();
                let (keys, _) = crate::flag::key_file("stream", "sk-stream inflight=1\n");
                let mut config = testserve::mock_config();
                config.api_keys = keys.expect("the key file");
                let (addr, _state, _ended) = testserve::spawn(
                    Box::new(Gated {
                        inner: MockEngine::new(1024),
                        calls: Arc::clone(&calls),
                        permits,
                        prefilled: Arc::new(AtomicUsize::new(0)),
                    }),
                    config,
                );
                let auth = [("Authorization", "Bearer sk-stream")];
                let client = testserve::send_request(
                    addr,
                    "POST",
                    "/completion",
                    &auth,
                    r#"{"prompt":"abab","temperature":0,"n_predict":2,"stream":true}"#,
                );
                client
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .expect("timeout");
                wait_for("the stream's first step", || {
                    calls.load(Ordering::SeqCst) == 1
                });
                permit.send(()).expect("release the first token");
                wait_for("the stream's next step", || {
                    calls.load(Ordering::SeqCst) == 2
                });
                let mut read = BufReader::new(client);
                loop {
                    let mut line = String::new();
                    assert_ne!(read.read_line(&mut line).expect("stream head or event"), 0);
                    if line.starts_with("data: ") {
                        break;
                    }
                }
                let probe = || {
                    testserve::roundtrip_head(
                        addr,
                        "POST",
                        "/tokenize",
                        &auth,
                        r#"{"content":"ab"}"#,
                    )
                };
                let (status, head, body) = probe();
                assert_eq!(
                    status, 429,
                    "the opened stream holds its place: {head}{body}"
                );
                assert!(head.contains("Retry-After: 1\r\n"), "{head}");
                if disconnect {
                    reset(read.into_inner());
                } else {
                    permit.send(()).expect("finish the stream");
                    let mut rest = String::new();
                    read.read_to_string(&mut rest).expect("the stream ends");
                    assert!(rest.contains(r#""stop":true"#), "{rest}");
                    assert_eq!(probe().0, 200, "completion returns the place before EOF");
                    continue;
                }
                permit
                    .send(())
                    .expect("let the engine observe the disconnect");
                wait_for("the disconnected stream's place", || probe().0 == 200);
            }
        }

        /// A request its client leaves while the engine is in its prefill
        /// holds its key's one place until the engine leaves that prefill:
        /// a cancelled background response and a whole request whose
        /// connection resets both keep it while the prefill is held, though
        /// their request side ends at its next disconnect check, and give it back
        /// once the prefill ends.
        #[test]
        fn a_left_request_keeps_its_key_place_until_the_engine_leaves_it() {
            use crate::mock::{DraftMock, Hold};

            for background in [true, false] {
                let (keys, _) = crate::flag::key_file("left", "sk-left inflight=1\n");
                let mut config = testserve::mock_config();
                config.api_keys = keys.expect("the key file");
                let hold = Arc::new(Hold::default());
                let (addr, _state, _ended) = testserve::spawn(
                    Box::new(DraftMock::new(64).holding(Arc::clone(&hold))),
                    config,
                );
                let auth = [("Authorization", "Bearer sk-left")];
                let probe = || {
                    testserve::roundtrip(addr, "POST", "/tokenize", &auth, r#"{"content":"ab"}"#).0
                };
                if background {
                    let (status, body) = testserve::roundtrip(
                        addr,
                        "POST",
                        "/v1/responses",
                        &auth,
                        r#"{"input":"abab","background":true,"max_output_tokens":2}"#,
                    );
                    assert_eq!(status, 200, "{body}");
                    let v: serde_json::Value = serde_json::from_str(&body).expect("JSON");
                    let id = v["id"].as_str().expect("the response's id");
                    assert!(hold.reached(1, Duration::from_secs(10)));
                    let cancel = format!("/v1/responses/{id}/cancel");
                    let (status, body) = testserve::roundtrip(addr, "POST", &cancel, &auth, "");
                    assert_eq!(status, 200, "{body}");
                } else {
                    let client = testserve::send_request(
                        addr,
                        "POST",
                        "/completion",
                        &auth,
                        r#"{"prompt":"abab","n_predict":2}"#,
                    );
                    assert!(hold.reached(1, Duration::from_secs(10)));
                    reset(client);
                }
                let until = Instant::now() + Duration::from_secs(1);
                while Instant::now() < until {
                    assert_eq!(
                        probe(),
                        429,
                        "the held prefill keeps the place (background={background})"
                    );
                    std::thread::sleep(Duration::from_millis(50));
                }
                hold.open();
                wait_for("the place after the prefill", || probe() == 200);
            }
        }

        /// A client that shut its write side mid-generation is a client that
        /// closed ([`probe_client`]): the request ends at the engine's next
        /// event, the connection ends with no answer, and the slot is free.
        #[test]
        fn lifecycle_half_closed_request_is_cancelled_as_a_closed_one() {
            let calls = Arc::new(AtomicUsize::new(0));
            let (permit, permits) = mpsc::channel();
            let (addr, state, _ended) = testserve::spawn(
                Box::new(Gated {
                    inner: MockEngine::new(1024),
                    calls: Arc::clone(&calls),
                    permits,
                    prefilled: Arc::new(AtomicUsize::new(0)),
                }),
                testserve::mock_config(),
            );
            let mut client = complete(addr, "abab", 4);
            wait_for("the first step", || calls.load(Ordering::SeqCst) == 1);
            client
                .shutdown(std::net::Shutdown::Write)
                .expect("half close");
            wait_for("the HTTP handler to observe the half close", || {
                state.shared.answers.in_flight() == 0
            });
            permit.send(()).expect("release");
            client
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            let mut raw = String::new();
            client
                .read_to_string(&mut raw)
                .expect("the connection ends");
            // PIN(2026-12-20): a half-closed request is cancelled and answers nothing (#1392); it reversed #742's 2026-10-23
            // test that answered it, for the reason the probe test's 2026-12-20 pin gives. FAIL-first: with EOF a
            // client again the handler never observes the half close and the wait above is the red line.
            assert_eq!(raw, "", "the cancelled request answers nothing");
            wait_for("the slot's release", || {
                relock(&state.shared.board).slots()[0].state == Use::Free
            });
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "the request took another engine step"
            );
            assert_eq!(
                relock(&state.shared.stats).n_cancelled_before_prompt_total,
                0
            );
        }

        #[test]
        fn lifecycle_reset_while_queued_never_prefills() {
            let calls = Arc::new(AtomicUsize::new(0));
            let prefilled = Arc::new(AtomicUsize::new(0));
            let (permit, permits) = mpsc::channel();
            let server = super::super::Server::bind_with(
                "127.0.0.1:0",
                Box::new(Gated {
                    inner: MockEngine::new(1024),
                    calls: Arc::clone(&calls),
                    permits,
                    prefilled: Arc::clone(&prefilled),
                }),
                testserve::mock_config(),
                crate::SlotConfig {
                    queue_depth: Some(1),
                    ..crate::SlotConfig::default()
                },
            )
            .expect("bind");
            let addr = server.local_addr().expect("addr");
            let (state, _ended) = server.start().expect("start");
            let first = complete(addr, "abab", 1);
            wait_for("the first request", || calls.load(Ordering::SeqCst) == 1);
            let second = complete(addr, "cdcd", 1);
            wait_for("the queued request", || {
                relock(&state.shared.board).waiting() == 1
            });
            reset(second);
            wait_for("the queued connection's release", || {
                state.shared.answers.in_flight() == 1
            });
            assert_eq!(
                relock(&state.shared.board).waiting(),
                0,
                "the reset connection still occupies the queue"
            );
            let third = complete(addr, "efef", 1);
            wait_for(
                "the next live request queued before the engine returns",
                || relock(&state.shared.board).waiting() == 1,
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            permit.send(()).expect("release first");
            answer(first);
            wait_for("the next live request", || {
                calls.load(Ordering::SeqCst) == 2
            });
            permit.send(()).expect("release next");
            answer(third);
            assert_eq!(
                prefilled.load(Ordering::SeqCst),
                2,
                "a reset request reached prefill"
            );
            let (status, metrics) = testserve::roundtrip(addr, "GET", "/metrics", &[], "");
            assert_eq!(status, 200, "{metrics}");
            assert!(
                metrics.contains("llamacpp:requests_cancelled_before_prompt_total 1\n"),
                "{metrics}"
            );
        }

        #[test]
        fn lifecycle_concurrent_reset_never_starts_a_prompt() {
            use crate::api::Client;
            use crate::genloop::GenParams;
            use crate::media::Held;
            use crate::worker::{ReqName, Submit};
            use std::sync::Mutex;

            let prefilled = Arc::new(AtomicUsize::new(0));
            let (permit, permits) = mpsc::channel();
            let (addr, state, _ended) = testserve::spawn(
                Box::new(Gated {
                    inner: MockEngine::new(1024),
                    calls: Arc::new(AtomicUsize::new(0)),
                    permits,
                    prefilled: Arc::clone(&prefilled),
                }),
                testserve::mock_config(),
            );
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let peer = TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
            let (stream, _) = listener.accept().expect("accept");
            let client = Client::of(stream, &super::super::closing());
            let (probed, consumed) = mpsc::channel();
            let (resume, resumed) = mpsc::channel();
            reset(peer);
            let observer = Arc::clone(&client);
            let pause = Mutex::new(Some((probed, resumed)));
            let (checked, checking) = mpsc::channel();
            let live = Arc::new(AtomicUsize::new(0));
            super::super::admit(
                &Arc::new(move |_: TcpStream| {
                    testserve::CLIENT_PROBE.with_borrow_mut(|hook| *hook = relock(&pause).take());
                    wait_for("the reset error", || observer.check().is_err());
                    checked.send(()).expect("the checker finished");
                }),
                &live,
                &Arc::new(AtomicUsize::new(0)),
                0,
                client
                    .stream
                    .as_ref()
                    .and_then(|s| os::try_clone(s).ok())
                    .expect("the checker's connection"),
            );
            consumed
                .recv_timeout(Duration::from_secs(3))
                .expect("the first observer consumed the reset");
            let (events, received) = mpsc::channel();
            relock(&state.shared.board)
                .enqueue(
                    Held::from(vec![97, 98, 97, 98]),
                    Submit {
                        p: GenParams {
                            n_predict: 1,
                            ..super::super::default_params(&state)
                        },
                        prompt: serde_json::Value::Null,
                        settings: serde_json::Value::Null,
                        media: Vec::new(),
                        sampler: None,
                        events: crate::worker::Events::new(events, 0, None),
                        name: ReqName {
                            id: 0,
                            route: "/completion".to_owned(),
                            choice: 0,
                            choices: 1,
                        },
                        client,
                        cache: None,
                    },
                )
                .unwrap_or_else(|_| panic!("queue refused"));
            state.shared.work.notify_one();
            wait_for("the worker's admission", || {
                let board = relock(&state.shared.board);
                board.waiting() == 0 && board.free() == 0
            });
            let admitted = received.recv_timeout(Duration::from_millis(200));
            permit.send(()).expect("release any incorrect prefill");
            resume.send(()).expect("publish the reset");
            checking
                .recv_timeout(Duration::from_secs(3))
                .expect("the first checker");
            wait_for("the checker's connection release", || {
                live.load(Ordering::SeqCst) == 0
            });
            assert!(
                matches!(admitted, Err(mpsc::RecvTimeoutError::Timeout)),
                "the worker admitted a request while its reset was being observed"
            );
            assert!(
                matches!(
                    received.recv_timeout(Duration::from_secs(3)),
                    Err(mpsc::RecvTimeoutError::Disconnected)
                ),
                "the reset request sent an event"
            );
            wait_for("the cancelled slot's release", || {
                relock(&state.shared.board).free() == 1
            });
            assert_eq!(prefilled.load(Ordering::SeqCst), 0);
            let (status, metrics) = testserve::roundtrip(addr, "GET", "/metrics", &[], "");
            assert_eq!(status, 200, "{metrics}");
            assert!(
                metrics.contains("llamacpp:requests_cancelled_before_prompt_total 1\n"),
                "{metrics}"
            );
        }

        /// Two slots that take the engine in turns, A running on slot 0 and
        /// B's ended state parked idle on slot 1: a request for slot 1 whose
        /// client left while it waited is cancelled before the engine moves,
        /// and one whose client resets while A's snapshot is taken for the
        /// move takes B's handed-back state with its prompt. A completes and
        /// the server serves on.
        #[test]
        fn lifecycle_resets_around_a_turn_switch_leave_the_turns_serving() {
            use crate::api::Server;
            use crate::swap::Turn;
            use crate::{Park, SlotConfig, SwapEngine};

            let calls = Arc::new(AtomicUsize::new(0));
            let prefilled = Arc::new(AtomicUsize::new(0));
            let (permit, permits) = mpsc::channel();
            let gated = Gated {
                inner: MockEngine::new(1024),
                calls: Arc::clone(&calls),
                permits,
                prefilled: Arc::clone(&prefilled),
            };
            let swap = SwapEngine::new(Box::new(gated), 2, Park::States { budget: 1 << 20 })
                .unwrap_or_else(|e| panic!("swap engine: {e}"));
            let slots = SlotConfig {
                parallel: 2,
                ..SlotConfig::default()
            };
            let server = Server::bind_with(
                "127.0.0.1:0",
                Box::new(swap),
                testserve::mock_config(),
                slots,
            )
            .expect("bind");
            let addr = server.local_addr().expect("addr");
            let (state, _ended) = server.start().expect("start");
            // Lets the `k`-th gated call run once it waits.
            let release = |k: usize, what: &str| {
                wait_for(what, || calls.load(Ordering::SeqCst) == k);
                permit.send(()).expect(what);
            };
            let queued = |what: &str| wait_for(what, || relock(&state.shared.board).waiting() == 1);
            let a = complete(addr, "abab", 40);
            wait_for("A's prompt step", || calls.load(Ordering::SeqCst) == 1);
            let b = complete(addr, "cdcd", 1);
            queued("B queued");
            release(1, "A's prompt step");
            release(2, "A's second step");
            release(3, "A parked for B");
            release(4, "B's prompt step");
            assert_eq!(answer(b)["content"], "c");
            release(5, "B parked idle for A");
            wait_for("A's third step", || calls.load(Ordering::SeqCst) == 6);
            assert_eq!(
                relock(&state.shared.turns).as_deref(),
                Some(&[Turn::Running, Turn::Idle][..]),
                "the fixture: A runs on slot 0 and slot 1 is idle"
            );
            assert_eq!(
                relock(&state.shared.stats).parked_bytes,
                16 + 4 * 4,
                "the fixture: B's four positions parked"
            );

            let gone = complete(addr, "efef", 1);
            queued("the request that leaves queued");
            reset(gone);
            wait_for("its connection's release", || {
                state.shared.answers.in_flight() == 1
            });
            release(6, "A's third step");
            wait_for("A's fourth step", || calls.load(Ordering::SeqCst) == 7);
            assert_eq!(prefilled.load(Ordering::SeqCst), 2, "A's and B's prompts");
            assert_eq!(
                relock(&state.shared.stats).n_cancelled_before_prompt_total,
                1,
                "the request that left was cancelled before the engine moved"
            );

            let reset_in_move = complete(addr, "ghgh", 1);
            queued("the request that resets queued");
            release(7, "A's fourth step");
            wait_for("A parked for the move", || {
                calls.load(Ordering::SeqCst) == 8
            });
            reset(reset_in_move);
            wait_for("its connection's release", || {
                state.shared.answers.in_flight() == 1
            });
            // Permits ahead for the rest: the move, the reset request's
            // prompt, A's remaining steps and one more request.
            for _ in 0..64 {
                permit.send(()).expect("release the rest");
            }
            assert_eq!(answer(a)["tokens_predicted"], 40);
            assert_eq!(answer(complete(addr, "ijij", 1))["content"], "i");
        }

        #[test]
        fn lifecycle_stalled_writers_release_their_connection() {
            // A single large send completes at once on Windows (the data stays
            // pending for the peer), so only the answer written in pieces can
            // stall there.
            let modes: &[bool] = if cfg!(windows) {
                &[true]
            } else {
                &[false, true]
            };
            for &streaming in modes {
                let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
                let mut client =
                    TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
                let (server, _) = listener.accept().expect("accept");
                let live = Arc::new(AtomicUsize::new(0));
                let (done, completed) = mpsc::channel();
                let serve = Arc::new(move |server: TcpStream| {
                    super::super::keep_alive(
                        server,
                        &super::super::Answers::default(),
                        &crate::flag::ApiKeys::default(),
                        |req, w| {
                            assert!(
                                w.write_timeout()? == Some(Duration::from_secs(10)),
                                "response writes must time out after ten seconds"
                            );
                            w.set_write_timeout(Some(Duration::from_millis(100)))?;
                            let body = vec![b'x'; 16 << 20];
                            let result = if streaming {
                                let mut stream = super::super::http::EventStream::start(
                                    w,
                                    req,
                                    200,
                                    "text/event-stream",
                                )?;
                                body.chunks(1 << 20)
                                    .try_for_each(|piece| stream.send(piece))
                            } else {
                                super::super::http::respond(w, req, 200, "text/plain", &[], &body)
                            };
                            let kind = result.expect_err("the reader made no progress").kind();
                            // A write that waited out its timeout is `TimedOut` on Windows
                            // and `WouldBlock` on Unix.
                            let want = if cfg!(windows) {
                                io::ErrorKind::TimedOut
                            } else {
                                io::ErrorKind::WouldBlock
                            };
                            assert_eq!(kind, want, "{kind:?}");
                            Ok(false)
                        },
                    );
                    done.send(()).expect("done");
                });
                super::super::admit(&serve, &live, &Arc::new(AtomicUsize::new(0)), 0, server);
                client
                    .write_all(b"GET /health HTTP/1.0\r\n\r\n")
                    .expect("request");
                let result = completed.recv_timeout(Duration::from_secs(3));
                drop(client);
                result.expect("the stalled writer did not finish");
                wait_for("the writer's connection release", || {
                    live.load(Ordering::SeqCst) == 0
                });
            }
        }

        /// A connection served under `waits` on a thread of its own, every request answered with
        /// its own body: the client's side of it, and what says that the thread gave it back.
        fn served(waits: super::super::Waits) -> (TcpStream, mpsc::Receiver<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let client = TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
            client.set_nodelay(true).expect("nodelay");
            let (server, _) = listener.accept().expect("accept");
            let (done, ended) = mpsc::channel();
            std::thread::spawn(move || {
                super::super::keep_alive_within(
                    server.into(),
                    &super::super::Answers::default(),
                    &crate::flag::ApiKeys::default(),
                    waits,
                    |req, w| {
                        crate::http::respond(w, req, 200, "text/plain", &[], &req.body)?;
                        Ok(true)
                    },
                );
                done.send(()).ok();
            });
            (client, ended)
        }

        /// Sends `first`, then `piece` every 50 ms until the answer's first bytes come, for ten
        /// seconds at most: the whole answer, to the connection's end.
        fn drip(client: &mut TcpStream, first: &str, piece: &str) -> String {
            client
                .set_read_timeout(Some(Duration::from_millis(50)))
                .expect("timeout");
            client.write_all(first.as_bytes()).expect("the start");
            for _ in 0..200 {
                client.write_all(piece.as_bytes()).expect("a piece");
                let mut raw = vec![0u8; 4096];
                match client.read(&mut raw) {
                    Ok(n) => {
                        raw.truncate(n);
                        client
                            .set_read_timeout(Some(Duration::from_secs(5)))
                            .expect("timeout");
                        client.read_to_end(&mut raw).expect("the rest");
                        return String::from_utf8(raw).expect("text");
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                    Err(e) => panic!("the connection failed under the drip: {e}"),
                }
            }
            panic!("a request that never ends held its connection for ten seconds")
        }

        /// The head has one deadline and a chunked body's trailers another, whatever the pace of
        /// their bytes: a peer that sends one every 50 ms, each well inside the wait, is answered a
        /// 408 that names what is late, and its connection is given back. A peer that sends nothing
        /// is closed at the idle wait with no answer. Mutants: `Deadline::fill_buf` arming the whole
        /// wait for each read (the drip runs its ten seconds); `read_head` handed the reader itself;
        /// the trailers read outside a `Deadline`; the 408 arm dropped (the connection closes
        /// unanswered).
        #[test]
        fn a_head_or_trailers_sent_by_the_byte_end_at_their_deadline() {
            let mut waits = super::super::Waits {
                idle: Duration::from_secs(10),
                head: Duration::from_millis(400),
                body: Duration::from_secs(60),
            };
            let chunks = "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n0\r\n";
            for (first, piece, what) in [
                ("GET /health HTTP/1.1\r\nX-Slow: ", "a", "headers"),
                ("\r\nGE", "T", "headers"),
                (chunks, "T: v\r\n", "trailers"),
            ] {
                let (mut client, ended) = served(waits);
                let answer = drip(&mut client, first, piece);
                assert!(
                    answer.starts_with("HTTP/1.1 408 Request Timeout\r\n"),
                    "{what}: {answer}"
                );
                assert!(
                    answer.contains(&format!("the request's {what} did not arrive within 400ms")),
                    "{what}: {answer}"
                );
                ended
                    .recv_timeout(Duration::from_secs(5))
                    .expect("the connection was not given back");
            }

            waits.idle = Duration::from_millis(200);
            let (mut client, ended) = served(waits);
            let mut raw = Vec::new();
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("timeout");
            client.read_to_end(&mut raw).expect("a close");
            assert!(raw.is_empty(), "a silent peer was answered: {raw:?}");
            ended
                .recv_timeout(Duration::from_secs(5))
                .expect("the connection was not given back");
        }

        /// The head's deadline ends with the head: a body whose bytes come after it is read, on its
        /// own wait, and the connection carries the next request. A body that stops for that wait
        /// closes the connection with no answer. Mutants: the socket's wait not set again before the
        /// body (the head's remainder ends it); the body read under the head's `Deadline`; a read the
        /// system timed out answered a 408.
        #[test]
        fn a_bodys_bytes_have_their_own_wait() {
            let mut waits = super::super::Waits {
                idle: Duration::from_secs(60),
                head: Duration::from_millis(200),
                body: Duration::from_secs(60),
            };
            let (mut client, _ended) = served(waits);
            client
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            for last in [false, true] {
                let close = if last { "Connection: close\r\n" } else { "" };
                let head = format!("POST /x HTTP/1.1\r\nContent-Length: 6\r\n{close}\r\nabc");
                client.write_all(head.as_bytes()).expect("the head");
                std::thread::sleep(waits.head * 3);
                client.write_all(b"def").expect("the rest");
                if !last {
                    let mut raw = Vec::new();
                    while !raw.ends_with(b"abcdef") {
                        let mut some = [0u8; 256];
                        let n = client.read(&mut some).expect("an answer");
                        assert_ne!(n, 0, "closed: {}", String::from_utf8_lossy(&raw));
                        raw.extend_from_slice(&some[..n]);
                    }
                    assert!(raw.starts_with(b"HTTP/1.1 200 "));
                }
            }
            let mut answer = String::new();
            client.read_to_string(&mut answer).expect("an answer");
            assert!(
                answer.starts_with("HTTP/1.1 200 ") && answer.ends_with("abcdef"),
                "{answer}"
            );

            waits.body = Duration::from_millis(200);
            let (mut client, ended) = served(waits);
            client
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            client
                .write_all(b"POST /x HTTP/1.1\r\nContent-Length: 6\r\n\r\nabc")
                .expect("half a body");
            let mut raw = Vec::new();
            client.read_to_end(&mut raw).expect("a close");
            assert!(raw.is_empty(), "a stalled body was answered: {raw:?}");
            ended
                .recv_timeout(Duration::from_secs(5))
                .expect("the connection was not given back");
        }

        #[test]
        fn lifecycle_refusal_does_not_block_admission() {
            use super::super::MAX_CONNECTIONS;

            for (held, rejecting) in [
                (MAX_CONNECTIONS, 0),
                (MAX_CONNECTIONS, 1),
                (MAX_CONNECTIONS - 1, 1),
            ] {
                let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
                let mut client =
                    TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
                client
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .expect("timeout");
                let (server, _) = listener.accept().expect("accept");
                let live = Arc::new(AtomicUsize::new(held));
                let refusing = Arc::new(AtomicUsize::new(rejecting));
                let serve = Arc::new(|mut stream: TcpStream| {
                    stream.write_all(b"admitted").expect("answer")
                });
                let start = Instant::now();
                super::super::admit(&serve, &live, &refusing, 0, server);
                assert!(
                    start.elapsed() < super::super::REFUSE_DRAIN / 2,
                    "accept waited {:?} for a refusal",
                    start.elapsed()
                );
                let mut answer = String::new();
                client.read_to_string(&mut answer).expect("answer");
                if held < MAX_CONNECTIONS {
                    assert_eq!(answer, "admitted", "a refusal blocked a free place");
                } else if rejecting == 0 {
                    assert!(answer.starts_with("HTTP/1.1 503"), "{answer}");
                    assert!(answer.contains("Retry-After: 1\r\n"), "{answer}");
                } else {
                    assert!(answer.is_empty(), "an extra refusal was admitted: {answer}");
                }
                drop(client);
                wait_for("the connection's permit release", || {
                    live.load(Ordering::SeqCst) == held
                        && refusing.load(Ordering::SeqCst) == rejecting
                });
            }
        }

        /// Polls `ok` until it holds; a test that waits on a thread that never
        /// answers fails by name instead of hanging.
        fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
            let until = Instant::now() + Duration::from_secs(10);
            while !ok() {
                assert!(Instant::now() < until, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// Whether `s`, which has nothing to read, is in blocking mode: a peek
        /// waits out the read timeout there and fails at once in non-blocking
        /// mode. A correct socket never answers early, so this does not flake.
        fn blocking(s: &TcpStream) -> bool {
            let wait = Duration::from_millis(100);
            s.set_read_timeout(Some(wait)).expect("timeout");
            let t = Instant::now();
            let e = s.peek(&mut [0u8; 1]).expect_err("nothing to read");
            let waited = t.elapsed() >= wait / 2;
            // A read that waited out its timeout is `TimedOut` on Windows and
            // `WouldBlock` on Unix; a non-blocking one is `WouldBlock` on both.
            let want = if cfg!(windows) && waited {
                io::ErrorKind::TimedOut
            } else {
                io::ErrorKind::WouldBlock
            };
            assert_eq!(e.kind(), want, "{e}");
            waited
        }

        /// The probe over a real socket pair: a quiet peer and a peer with
        /// bytes pending are clients (the bytes are still there to read, the
        /// next request's among them), read EOF is a client that closed, and
        /// the socket stays blocking after a probe that found a client — the
        /// connection's reader shares it.
        #[test]
        fn the_probe_tells_a_client_from_a_gone_one_and_leaves_the_socket_blocking() {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let mut client =
                TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
            let (mut server, _) = listener.accept().expect("accept");
            server
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("timeout");

            probe_client(&server).expect("a quiet client is present");
            assert!(blocking(&server), "blocking after a quiet probe");

            client.write_all(b"hi").expect("write");
            server.peek(&mut [0u8; 1]).expect("the bytes arrive");
            probe_client(&server).expect("pending bytes are a client");
            let mut got = [0u8; 2];
            server.read_exact(&mut got).expect("read");
            assert_eq!(&got, b"hi", "the probe consumed nothing");
            assert!(blocking(&server), "blocking after a probe that saw bytes");

            drop(client);
            assert_eq!(server.read(&mut got).expect("the end of the stream"), 0);
            // PIN(2026-12-20): EOF ends the request (#1392); it reversed #742's 2026-10-23 pin that let EOF permit a
            // response to a write-side shutdown. A client that quit or timed out closes in order, as one that
            // shut its write side does, and no socket call tells them apart; of the two an answer nobody reads
            // is the costly one (a non-streamed generation ran on to its end, the next requests waiting behind
            // it). FAIL-first: with EOF a client again, this expect_err is the red line.
            let e = probe_client(&server).expect_err("EOF is a client that closed");
            assert_eq!(e.kind(), io::ErrorKind::BrokenPipe, "{e}");
        }

        /// A whole-answer request whose client leaves after the generation
        /// started, by a reset or by closing in order (a client that quit or
        /// timed out), ends at the next event and frees its slot, and the next
        /// request takes that slot at once. The engine is held at a gate and
        /// given one step at a time: a generation that is not cancelled takes
        /// every step the test gives, to a context the mock never ends, and
        /// the slot is still running.
        #[test]
        fn a_whole_answer_whose_client_left_ends_at_the_next_event() {
            for in_order in [false, true] {
                let calls = Arc::new(AtomicUsize::new(0));
                let (permit, permits) = mpsc::channel();
                let engine = Gated {
                    inner: MockEngine::new(1 << 16),
                    calls: Arc::clone(&calls),
                    permits,
                    prefilled: Arc::new(AtomicUsize::new(0)),
                };
                let (addr, state, _ended) =
                    testserve::spawn(Box::new(engine), testserve::mock_config());
                let free = || relock(&state.shared.board).slots()[0].state == Use::Free;
                let called = || calls.load(Ordering::SeqCst);

                // The mock continues "abab" as `a`, `b`, `a`, `b` and never ends.
                let client = testserve::send_request(
                    addr,
                    "POST",
                    "/completion",
                    &[],
                    r#"{"prompt":"abab","temperature":0}"#,
                );
                wait_for("the generation's first step", || called() >= 1);
                assert!(!free(), "the request holds the slot");
                if in_order {
                    drop(client);
                } else {
                    reset(client);
                }

                wait_for("the HTTP handler to observe the departure", || {
                    state.shared.answers.in_flight() == 0
                });
                permit.send(()).expect("the engine holds its gate");
                wait_for("the slot's release at the next event", free);
                // PIN(2026-10-24): reset detection precedes release, so only the already blocked engine call may run.
                assert_eq!(called(), 1, "the request took another engine step");
                let lines = state.shared.notes();
                let why = if in_order {
                    "the client closed its connection"
                } else {
                    "the client went away"
                };
                assert!(
                    lines
                        .iter()
                        .any(|l| l.starts_with("bloomery-serve: request ")
                            && l.contains(" /completion: ")
                            && l.ends_with(&format!(": {why}; the request is cancelled"))),
                    "the cancel is logged with its cause: {lines:?}"
                );
                assert!(
                    lines.iter().any(|l| l.contains(" /completion: prompt ")
                        && l.contains("; generated ")
                        && l.contains("; stop cancel;")),
                    "the finish line counts the ids generated: {lines:?}"
                );

                // The orphan is gone: the next request is the engine's, at its first step.
                let next = complete(addr, "cdcd", 1);
                wait_for("the next request's first step", || called() == 2);
                permit.send(()).expect("release the next request");
                assert_eq!(answer(next)["tokens_predicted"], 1);
            }
        }

        /// A greedy answer on an engine that launches each answer's step
        /// before reading it back ([`Engine::next_ahead`]) is the plain
        /// engine's at every end of a request: the end of text, a stop
        /// string, the token limit, and a client that closes mid-stream (a
        /// count the close's timing sets, so only its follow-up is compared).
        /// After each, the slot's save holds what the engine holds (the save
        /// refuses a count that differs) and a request that keeps the slot's
        /// prefix and adds to it answers as on the plain engine.
        #[test]
        fn an_answer_stepped_ahead_ends_as_a_plain_one() {
            use std::io::{BufRead, BufReader};

            let eos = crate::mock::SPECIALS[1];
            let ended = [
                (format!("abcd{eos}xabc"), r#""n_predict":16"#),
                ("abcdefabc".to_owned(), r#""n_predict":16,"stop":["e"]"#),
                ("abcabc".to_owned(), r#""n_predict":4"#),
            ];
            let dir = std::env::temp_dir().join(format!("bloomery-ahead-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("the slot files' directory");
            let run = |engine: MockEngine| {
                let mut config = testserve::mock_config();
                config.slot_save_path = Some(dir.clone());
                let (addr, state, _ended) = testserve::spawn(Box::new(engine), config);
                let free = || relock(&state.shared.board).slots()[0].state == Use::Free;
                let ask = |prompt: &str, rest: &str| {
                    let body = format!(r#"{{"prompt":"{prompt}","temperature":0,{rest}}}"#);
                    let (status, out) =
                        testserve::roundtrip(addr, "POST", "/completion", &[], &body);
                    assert_eq!(status, 200, "{out}");
                    let v: serde_json::Value = serde_json::from_str(&out).expect("JSON");
                    (
                        v["content"].clone(),
                        v["tokens_predicted"].clone(),
                        v["stop_type"].clone(),
                    )
                };
                let saved = |n: usize| {
                    let body = format!(r#"{{"filename":"ahead-{n}.bin"}}"#);
                    let (status, out) =
                        testserve::roundtrip(addr, "POST", "/slots/0?action=save", &[], &body);
                    assert_eq!(status, 200, "the slot holds what the engine holds: {out}");
                    let v: serde_json::Value = serde_json::from_str(&out).expect("JSON");
                    v["n_saved"].as_u64().expect("n_saved")
                };
                let (mut answers, mut held) = (Vec::new(), Vec::new());
                for (n, (prompt, rest)) in ended.iter().enumerate() {
                    let first = ask(prompt, rest);
                    held.push(saved(n));
                    let more = format!("{prompt}{}zy", first.0.as_str().expect("content"));
                    answers.push((first, ask(&more, r#""n_predict":6"#)));
                }
                let client = testserve::send_request(
                    addr,
                    "POST",
                    "/completion",
                    &[],
                    r#"{"prompt":"abab","temperature":0,"stream":true}"#,
                );
                let mut read = BufReader::new(os::try_clone(&client).expect("the stream's reader"));
                loop {
                    let mut line = String::new();
                    assert_ne!(read.read_line(&mut line).expect("stream head or event"), 0);
                    if line.starts_with("data: ") {
                        break;
                    }
                }
                drop(read);
                reset(client);
                wait_for("the closed stream's end", free);
                saved(ended.len());
                ((answers, ask("ababzy", r#""n_predict":6"#)), held)
            };
            let (plain, plain_held) = run(MockEngine::new(1 << 16));
            let (ahead, ahead_held) = run(MockEngine::new(1 << 16).with_ahead());
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(ahead, plain);
            // The answer an end of text or a stop string ends on was stepped
            // ahead and is held; the limit's last answer was not.
            let more = |(p, a): (u64, u64)| a - p;
            let held: Vec<u64> = plain_held.into_iter().zip(ahead_held).map(more).collect();
            assert_eq!(held, [1, 1, 0]);
            assert_eq!(plain.0[0].0.0, "d", "{plain:?}");
            assert_eq!(plain.0[1].0.2, "word", "{plain:?}");
            assert_eq!(plain.0[2].0.1, 4, "{plain:?}");
        }
    }

    /// The orderly stop's wait on the engine thread — what it waits for (the
    /// loop's end, between engine calls, every request the thread held
    /// answered and the engine closed by then, and the answers in
    /// flight written), and that the thread leaves the engine to the process
    /// exit — pinned at a small scale: [`ENGINE_STOP`]'s policy without
    /// spending its seconds. The servers start the way `run` starts them
    /// ([`Server::start`]); the engines are mocks owned by these gates alone.
    mod stop_wait {
        use std::io::{BufRead, BufReader, Read};
        use std::net::{SocketAddr, TcpStream};
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex, mpsc};
        use std::time::{Duration, Instant};

        use serde_json::{Value, json};

        use crate::api::{
            FATAL_LINGER, Server, ServerConfig, Shared, State, Stop, Waited, exit_shutdown,
            refused, relock, stop_line, stopping, stopping_message, testserve,
        };
        use crate::exit::Code;
        use crate::genloop::Slot;
        use crate::sched::{Reserve, Use};
        use crate::swap::Turn;
        use crate::worker::{Acted, Action};
        use crate::{
            Engine, EngineError, MockEngine, MockTokenizer, Park, SlotConfig, SwapEngine, Tokenizer,
        };

        /// The waits' bound in these gates: past it, a call the stop arrives
        /// in is reported.
        const BOUND: Duration = Duration::from_millis(400);

        /// How long the witness takes to close: a close made after
        /// the loop's end is published still runs when the stop's wait wakes.
        const CLOSING: Duration = Duration::from_millis(100);

        /// An engine whose Drop notes that it ran, and which counts its
        /// closes, each [`CLOSING`] long.
        struct Witness {
            dropped: Arc<AtomicBool>,
            closed: Arc<AtomicUsize>,
        }

        impl Engine for Witness {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                Arc::new(MockTokenizer)
            }
            fn prefill(&mut self, _ids: &[u32]) -> Result<(), crate::EngineError> {
                Ok(())
            }
            fn next(
                &mut self,
                _last: u32,
                _out: Option<&mut [f32]>,
            ) -> Result<u32, crate::EngineError> {
                Ok(7)
            }
            fn reset(&mut self) -> Result<(), crate::EngineError> {
                Ok(())
            }
            fn ctx_max(&self) -> usize {
                4096
            }
            fn describe(&self) -> String {
                "the witness mock".to_owned()
            }
            fn close(&mut self) -> Result<(), crate::EngineError> {
                std::thread::sleep(CLOSING);
                self.closed.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        impl Drop for Witness {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        /// An engine whose prompt call blocks until its `go` channel opens:
        /// the call a stop arrives inside.
        struct Blocked {
            go: mpsc::Receiver<()>,
        }

        impl Engine for Blocked {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                Arc::new(MockTokenizer)
            }
            fn prefill(&mut self, _ids: &[u32]) -> Result<(), crate::EngineError> {
                let _ = self.go.recv();
                Ok(())
            }
            fn next(
                &mut self,
                _last: u32,
                _out: Option<&mut [f32]>,
            ) -> Result<u32, crate::EngineError> {
                Ok(7)
            }
            fn reset(&mut self) -> Result<(), crate::EngineError> {
                Ok(())
            }
            fn ctx_max(&self) -> usize {
                4096
            }
            fn describe(&self) -> String {
                "the blocked mock".to_owned()
            }
        }

        /// A server on `engine`, its engine thread started the way `run`
        /// starts it; the shared its stop waits on. Nothing is asked of the
        /// listener, and the engine thread ends detached, as there.
        fn started(engine: Box<dyn Engine>) -> Arc<Shared> {
            let config = ServerConfig {
                model_alias: "mock".to_owned(),
                model_path: "mock.gguf".to_owned(),
                chat_preparation: None,
                chat_template: concat!(
                    "{%- for message in messages %}",
                    "{{- '<' + message.role + '>\\n' + message.content }}",
                    "{%- endfor %}",
                    "{%- if add_generation_prompt %}{{- '<assistant>\\n' }}{%- endif %}",
                )
                .to_owned(),
                sampler: None,
                fatal_linger: FATAL_LINGER,
                slot_save_path: None,
                api_keys: crate::flag::ApiKeys::default(),
            };
            let server = Server::bind("127.0.0.1:0", engine, config).expect("bind");
            let (state, _ended) = server.start().expect("start");
            Arc::clone(&state.shared)
        }

        /// Whatever ends the engine thread's loop ends the server, and the
        /// process exit reclaims the engine: the thread never drops it, so
        /// no driver call of the engine's Drop runs beside the exit's
        /// teardown of the driver's libraries. The thread closes the engine
        /// once, before the loop's end is published, so the stop's wait
        /// covers it. Pinned for each way
        /// the loop ends: the stop, which an idle thread leaves at once (the
        /// wait wakes on the loop's own leaving, not on the bound), an engine
        /// failure and a panic; and for the stop of slots that take the
        /// engine in turns, whose [`SwapEngine`] passes the close on.
        // PIN(2026-10-23): the engine is no longer dropped after the loop; the check that the
        // engine thread finished its Drop became the check that the Drop never runs.
        #[test]
        fn the_engine_is_left_to_the_process_exit() {
            let mut dropped_after = Vec::new();
            let mut closes = Vec::new();
            for end in ["stop", "failure", "panic", "stop of turns"] {
                let dropped = Arc::new(AtomicBool::new(false));
                let closed = Arc::new(AtomicUsize::new(0));
                let witness = Box::new(Witness {
                    dropped: Arc::clone(&dropped),
                    closed: Arc::clone(&closed),
                });
                let sh = started(if end == "stop of turns" {
                    Box::new(SwapEngine::new(witness, 2, Park::Ids).expect("the swap engine"))
                } else {
                    witness
                });
                if end.starts_with("stop") {
                    sh.begin_stop(&Stop::Sigint);
                } else {
                    let fails = end == "failure";
                    let action = Action::new(
                        Box::new(move |_: &mut Slot| {
                            if !fails {
                                panic!("the test's panic on the engine thread");
                            }
                            Acted {
                                failure: Some(EngineError("the test's failure".to_owned())),
                                reply: Box::new(|| ()),
                                more: None,
                            }
                        }),
                        false,
                    );
                    relock(&sh.board)
                        .reserve(Reserve::One(0), action)
                        .expect("the slot is free");
                    sh.work.notify_one();
                }
                assert!(sh.wait_loop_end(BOUND), "{end}: the loop left");
                let at_end = closed.load(Ordering::SeqCst);
                std::thread::sleep(BOUND);
                if dropped.load(Ordering::SeqCst) {
                    dropped_after.push(end);
                }
                closes.push((end, at_end, closed.load(Ordering::SeqCst)));
            }
            assert!(
                dropped_after.is_empty(),
                "the engine thread dropped its engine after its loop ended by {dropped_after:?}"
            );
            assert!(
                closes
                    .iter()
                    .all(|&(_, at_end, after)| at_end == 1 && after == 1),
                "the engine is closed once before the loop's end is published; \
                 (loop ended by, closes at its end, closes after) {closes:?}"
            );
        }

        /// The stop is stored and signalled under the board lock, the lock the
        /// engine thread reads it and waits on its condvar with. Stored
        /// outside the lock, it could land between the thread's read and its
        /// wait and be lost, the stop then waiting out [`ENGINE_STOP`]. An
        /// action holds the board lock on the engine thread for a window while
        /// the stop begins from this thread: it must not be published within
        /// the window, and is published once the lock is released, the engine
        /// thread then leaving its loop.
        #[test]
        fn the_stop_is_published_under_the_board_lock() {
            let sh = started(Box::new(Witness {
                dropped: Arc::new(AtomicBool::new(false)),
                closed: Arc::new(AtomicUsize::new(0)),
            }));
            let (locked, door) = mpsc::channel();
            let (seen, verdict) = mpsc::channel();
            let held = Arc::clone(&sh);
            let action = Action::new(
                Box::new(move |_: &mut Slot| {
                    let board = relock(&held.board);
                    let _ = locked.send(());
                    std::thread::sleep(Duration::from_millis(100));
                    let _ = seen.send(held.stopped());
                    drop(board);
                    Acted {
                        failure: None,
                        reply: Box::new(|| ()),
                        more: None,
                    }
                }),
                false,
            );
            relock(&sh.board)
                .reserve(Reserve::One(0), action)
                .expect("the slot is free");
            sh.work.notify_one();
            door.recv_timeout(Duration::from_secs(5))
                .expect("the engine thread holds the board lock");
            assert!(sh.begin_stop(&Stop::Sigint), "first cause");
            let stored = verdict
                .recv_timeout(Duration::from_secs(5))
                .expect("the engine thread read the stop");
            assert!(
                !stored,
                "the stop was stored with the board lock held: a check and wait of the \
                 engine thread under that lock can miss it"
            );
            assert!(
                sh.stopped(),
                "the stop was published once the lock was free"
            );
            assert!(
                sh.wait_loop_end(BOUND),
                "the engine thread left its loop on the stop"
            );
        }

        /// The call the stop arrives inside is waited for: the loop cannot
        /// leave until its call ends, so the bound runs out and the stop's
        /// line reports it; released, the loop leaves at its next check
        /// between calls.
        #[test]
        fn the_stop_waits_out_the_call_it_arrives_in() {
            let (go, gate) = mpsc::channel();
            let (entered, door) = mpsc::channel();
            let sh = started(Box::new(Blocked { go: gate }));
            // The action whose run makes the prompt call the stop arrives in.
            let action = Action::new(
                Box::new(move |slot: &mut Slot| {
                    let _ = entered.send(());
                    let called = slot.engine.prefill(&[1]);
                    Acted {
                        failure: called.err(),
                        reply: Box::new(|| ()),
                        more: None,
                    }
                }),
                false,
            );
            relock(&sh.board)
                .reserve(Reserve::One(0), action)
                .expect("the slot is free");
            sh.work.notify_one();
            door.recv_timeout(Duration::from_secs(5))
                .expect("the engine thread began its call");
            sh.begin_stop(&Stop::Sigint);
            let waited = sh.wait_stop(BOUND);
            assert_eq!(
                waited,
                Waited::Loop,
                "the loop was inside the call the stop arrived in"
            );
            assert_eq!(
                stop_line(&Stop::Sigint, waited, None),
                "bloomery-serve: shutdown (SIGINT); the engine thread did not end within 5 s"
            );
            drop(go);
            let until = Instant::now() + Duration::from_secs(5);
            while !sh.wait_loop_end(Duration::from_millis(50)) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                sh.wait_loop_end(Duration::from_millis(50)),
                "the loop left at the first check after its call"
            );
        }

        /// How long a halted request's answer may take to reach its client.
        const READ: Duration = Duration::from_secs(2);
        /// The longest a wait for the engine thread waits: a test that fails
        /// ends without hanging.
        const HOLD: Duration = Duration::from_secs(10);
        /// The quantum of the planned prompts.
        const Q: usize = 4;
        /// 21 ids, so a prompt call of 20: five quanta.
        const LONG: &str = "bcdefghijklmnopqrstub";

        /// An engine call as [`Paced`] logs it, on the slot it was made on.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Call {
            Pre(usize),
            Next(usize),
            Reset(usize),
        }

        /// The mock as built (its slots, its quantum), every call logged in
        /// order, each call in `hold` waiting once logged for a permit the
        /// test sends. Its Drop notes that it ran.
        struct Paced {
            inner: MockEngine,
            cur: usize,
            log: Arc<Mutex<Vec<Call>>>,
            hold: Vec<Call>,
            permits: mpsc::Receiver<()>,
            dropped: Arc<AtomicBool>,
        }

        impl Paced {
            fn call(&mut self, c: Call) -> Result<(), EngineError> {
                relock(&self.log).push(c);
                if self.hold.contains(&c) {
                    self.permits
                        .recv()
                        .map_err(|_| EngineError("the test's gate closed".to_owned()))?;
                }
                Ok(())
            }
        }

        impl Engine for Paced {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                self.inner.tokenizer()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
                self.call(Call::Pre(self.cur))?;
                self.inner.prefill(ids)
            }
            fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
                self.call(Call::Next(self.cur))?;
                self.inner.next(last, out)
            }
            fn reset(&mut self) -> Result<(), EngineError> {
                self.call(Call::Reset(self.cur))?;
                self.inner.reset()
            }
            fn keepable(&self, n: usize) -> usize {
                self.inner.keepable(n)
            }
            fn cut(&mut self, n: usize) -> Result<(), EngineError> {
                self.inner.cut(n)
            }
            fn ctx_max(&self) -> usize {
                self.inner.ctx_max()
            }
            fn describe(&self) -> String {
                "the paced mock".to_owned()
            }
            fn slots(&self) -> usize {
                self.inner.slots()
            }
            fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
                self.inner.select_slot(slot)?;
                self.cur = slot;
                Ok(())
            }
            fn prompt_quantum(&self) -> Option<std::num::NonZeroUsize> {
                self.inner.prompt_quantum()
            }
        }

        impl Drop for Paced {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        /// A served [`Paced`] mock and the test's handles on it: its call
        /// log, its permits, and whether it was dropped.
        struct Rig {
            addr: SocketAddr,
            state: Arc<State>,
            log: Arc<Mutex<Vec<Call>>>,
            permit: mpsc::Sender<()>,
            dropped: Arc<AtomicBool>,
        }

        impl Rig {
            /// `inner` paced, the calls in `hold` held, served on `parallel`
            /// slots — its own, or taking it in turns parked as ids
            /// (`turns`) — with slot files in `save`, if any.
            fn new(
                inner: MockEngine,
                hold: &[Call],
                parallel: usize,
                turns: bool,
                save: Option<PathBuf>,
            ) -> Rig {
                let log = Arc::new(Mutex::new(Vec::new()));
                let (permit, permits) = mpsc::channel();
                let dropped = Arc::new(AtomicBool::new(false));
                let paced = Paced {
                    inner,
                    cur: 0,
                    log: Arc::clone(&log),
                    hold: hold.to_vec(),
                    permits,
                    dropped: Arc::clone(&dropped),
                };
                let engine: Box<dyn Engine> = if turns {
                    Box::new(
                        SwapEngine::new(Box::new(paced), parallel, Park::Ids)
                            .unwrap_or_else(|e| panic!("swap engine: {e}")),
                    )
                } else {
                    Box::new(paced)
                };
                let config = ServerConfig {
                    slot_save_path: save,
                    ..testserve::mock_config()
                };
                let slots = SlotConfig {
                    parallel,
                    ..SlotConfig::default()
                };
                let server = Server::bind_with("127.0.0.1:0", engine, config, slots).expect("bind");
                let addr = server.local_addr().expect("addr");
                let (state, _ended) = server.start().expect("start");
                Rig {
                    addr,
                    state,
                    log,
                    permit,
                    dropped,
                }
            }

            fn sh(&self) -> &Shared {
                &self.state.shared
            }

            /// How many times `c` was called.
            fn count(&self, c: Call) -> usize {
                relock(&self.log).iter().filter(|&&x| x == c).count()
            }

            /// Waits until `c` was called `k` times: a held `c` then stands
            /// at its `k`-th call.
            fn reach(&self, c: Call, k: usize) {
                until(&format!("{c:?} #{k}: {:?}", relock(&self.log)), || {
                    self.count(c) >= k
                });
            }

            /// Lets the held call run.
            fn permit(&self) {
                self.permit.send(()).expect("the engine holds its gate");
            }

            /// `body` posted to `path` on a connection of its own, its answer
            /// unread.
            fn post(&self, path: &str, body: &str) -> TcpStream {
                testserve::send_request(self.addr, "POST", path, &[], body)
            }

            /// Waits until `n` requests wait for a slot.
            fn queued(&self, n: usize) {
                until(&format!("{n} requests waiting"), || {
                    relock(&self.sh().board).waiting() == n
                });
            }

            /// Waits until an action holds slot `i`.
            fn reserved(&self, i: usize) {
                until(&format!("an action on slot {i}"), || {
                    relock(&self.sh().board).slots()[i].state == Use::Held
                });
            }
        }

        /// Polls `ok` until it holds; a wait that never ends fails by name.
        fn until(what: &str, mut ok: impl FnMut() -> bool) {
            let deadline = Instant::now() + HOLD;
            while !ok() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// The answer `s` reads to its connection's end, which must come
        /// within [`READ`]: its status and body.
        fn answer(mut s: TcpStream) -> (u16, String) {
            s.set_read_timeout(Some(READ)).expect("timeout");
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match s.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => raw.extend_from_slice(&buf[..n]),
                    Err(e) => panic!(
                        "the answer did not end within {READ:?} ({e}); so far: {}",
                        String::from_utf8_lossy(&raw)
                    ),
                }
            }
            let raw = String::from_utf8(raw).expect("the answer is UTF-8");
            let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
            let status = head
                .split_whitespace()
                .nth(1)
                .and_then(|c| c.parse().ok())
                .expect("a status line");
            (status, body.to_owned())
        }

        /// What the stop answers a request it ended, the queued requests'
        /// 503 naming its cause: a whole answer's body, a stream's last
        /// event.
        fn stop_answer() -> Value {
            json!({ "error": {
                "code": 503,
                "message": stopping_message("SIGINT"),
                "type": "unavailable_error",
            } })
        }

        fn json_of(body: &str) -> Value {
            serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
        }

        /// The last event of a stream's body.
        fn last_event(body: &str) -> Value {
            let ev = body
                .split("\n\n")
                .filter(|e| !e.is_empty())
                .last()
                .unwrap_or_else(|| panic!("no event: {body}"));
            json_of(
                ev.strip_prefix("data: ")
                    .unwrap_or_else(|| panic!("not a data event: {ev}")),
            )
        }

        /// A directory of its own for a test's slot files.
        fn fresh_dir(name: &str) -> PathBuf {
            let dir = std::env::temp_dir()
                .join(format!("bloomery-stop-wait-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("the slot files' directory");
            dir
        }

        /// Every request the worker holds when the stop arrives is answered
        /// before the loop's end, the engine left to the process exit: a
        /// stream mid-generation ends with the stop's error event and its end,
        /// no `[DONE]` (the end an engine failure gives a stream); a request
        /// between its prompt's calls — a quantum's plan beside the busy
        /// stream — gets the stop's 503, the queued requests' answer. Both
        /// are answers in flight, and the stop's wait ends once they are
        /// written. The stop is read before the next planned call and before
        /// the decode round: neither runs after it. The halted requests'
        /// counters are booked; their slots stay as the stop found them, so
        /// `/slots` and `/health` show what they showed before it.
        #[test]
        fn the_halt_answers_every_request_it_holds_before_the_loop_ends() {
            let rig = Rig::new(
                MockEngine::new(4096).with_slots(2).with_prompt_quantum(Q),
                &[Call::Next(0)],
                2,
                false,
                None,
            );
            // A streams on slot 0: its prompt's step, then its first decode
            // step held, its first token's event sent.
            let a = rig.post(
                "/completion",
                r#"{"prompt":"abab","temperature":0,"stream":true}"#,
            );
            rig.reach(Call::Next(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 2);
            // B takes slot 1 beside the busy stream: its prompt is planned as
            // five calls, one a round; two run.
            let b = rig.post(
                "/completion",
                &format!(r#"{{"prompt":"{LONG}","temperature":0,"n_predict":4}}"#),
            );
            rig.queued(1);
            rig.permit();
            rig.reach(Call::Next(0), 3);
            rig.permit();
            rig.reach(Call::Next(0), 4);
            assert_eq!(rig.count(Call::Pre(1)), 2, "B is between its calls");
            assert_eq!(rig.sh().answers.in_flight(), 2, "A's and B's answers");

            rig.sh().begin_stop(&Stop::Sigint);
            rig.permit();
            assert_eq!(
                rig.sh().wait_stop(BOUND),
                Waited::Done,
                "the loop left and both answers were written"
            );
            assert!(
                !rig.dropped.load(Ordering::SeqCst),
                "the engine thread dropped its engine after the loop"
            );
            let (status, body) = answer(a);
            assert_eq!(status, 200, "{body}");
            assert!(body.contains(r#""content":"#), "A was generating: {body}");
            assert_eq!(last_event(&body), stop_answer(), "{body}");
            assert!(!body.contains("[DONE]"), "{body}");
            let (status, body) = answer(b);
            assert_eq!(status, 503, "{body}");
            assert_eq!(json_of(&body), stop_answer());

            assert_eq!(
                rig.count(Call::Pre(1)),
                2,
                "a planned call ran after the stop"
            );
            assert_eq!(
                rig.count(Call::Next(0)),
                4,
                "a decode round ran after the stop"
            );
            assert_eq!(
                relock(&rig.sh().stats).n_prompt_total,
                (4 + 2 * Q) as u64,
                "A's prompt and B's two calls are booked"
            );
            let (status, slots) = testserve::roundtrip(rig.addr, "GET", "/slots", &[], "");
            assert_eq!(status, 200, "{slots}");
            let slots = json_of(&slots);
            for s in 0..2 {
                assert_eq!(slots[s]["is_processing"], true, "slot {s}: {slots}");
            }
            let (status, health) = testserve::roundtrip(rig.addr, "GET", "/health", &[], "");
            assert_eq!(status, 200, "{health}");
            assert_eq!(json_of(&health)["slots_processing"], 2, "{health}");
        }

        /// The stop's wait covers the answers in flight: with the loop left
        /// and an answer still being written, the wait runs out on it and the
        /// stop line says so; once it is written, the wait ends and the line
        /// names the cause alone.
        #[test]
        fn the_stop_waits_for_the_answers_in_flight() {
            let sh = started(Box::new(Witness {
                dropped: Arc::new(AtomicBool::new(false)),
                closed: Arc::new(AtomicUsize::new(0)),
            }));
            let writing = sh.answers.answering();
            sh.begin_stop(&Stop::Sigint);
            let waited = sh.wait_stop(BOUND);
            assert_eq!(waited, Waited::Answers(1), "an answer was being written");
            assert_eq!(
                stop_line(&Stop::Sigint, waited, None),
                "bloomery-serve: shutdown (SIGINT); 1 answer(s) were still being written at \
                 the 5 s bound"
            );
            drop(writing);
            let waited = sh.wait_stop(BOUND);
            assert_eq!(waited, Waited::Done, "the answer was written");
            assert_eq!(
                stop_line(&Stop::Sigint, waited, None),
                "bloomery-serve: shutdown (SIGINT)"
            );
        }

        /// The stop's exit tears the process down (its exit handlers, the
        /// loaded libraries' destructors) only after a wait that ended: after
        /// one that ran out, a device driver call can still be running, and
        /// the process ends without the teardown. Each way the wait ends
        /// exits a process of its own, which notes whether an exit handler
        /// ran.
        #[test]
        fn the_stop_tears_the_process_down_only_after_a_wait_that_ended() {
            const NAME: &str = "api::tests::stop_wait::\
                                the_stop_tears_the_process_down_only_after_a_wait_that_ended";
            // The fresh process's own argument: a filter no test's name is.
            const FRESH: &str = "a-fresh-process-for-the-stop-exit";
            const TORN: &str = "an exit handler ran";
            extern "C" fn torn() {
                eprintln!("{TORN}");
            }
            if let Some(case) = std::env::args().skip_while(|a| a != FRESH).nth(1) {
                os::at_exit(torn).expect("the exit handler");
                let waited = match case.as_str() {
                    "done" => Waited::Done,
                    "loop" => Waited::Loop,
                    "answers" => Waited::Answers(1),
                    other => panic!("no wait ends as {other}"),
                };
                exit_shutdown(&Stop::Sigterm, None, |_| waited);
            }
            let exe = std::env::current_exe().expect("the test binary");
            for (case, torn_down) in [("done", true), ("loop", false), ("answers", false)] {
                // The process is created through `os::spawn`: a plain `output()`
                // here can start while another test duplicates a socket.
                let mut command = std::process::Command::new(&exe);
                command
                    .args(["--exact", NAME, FRESH, case, "--nocapture"])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                let out = os::spawn(&mut command)
                    .and_then(std::process::Child::wait_with_output)
                    .expect("the fresh process");
                let err = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success() && err.contains("bloomery-serve: shutdown (SIGTERM)"),
                    "{case}: {}\n{err}",
                    out.status
                );
                assert_eq!(err.contains(TORN), torn_down, "{case}: {err}");
            }
        }

        /// A stop request that reaches a start, its listener bound early and
        /// no server running yet, ends the process at once: the `stopped`
        /// event naming the cause `signal`, the stop's stderr line, success,
        /// and no teardown (no exit handler runs). A start that printed its
        /// `error` event first ends with that refusal: no `stopped` follows
        /// it and the status is the refusal's. A start whose stdout and
        /// stderr lost their reader ends with success all the same. Each
        /// case is a process of its own that asks itself to stop. Unix only:
        /// Windows' request goes to a group on a console, which the contract
        /// gate's server has.
        #[cfg(unix)]
        #[test]
        fn a_stop_during_the_start_ends_it_with_the_stopped_event_unless_it_was_refused() {
            const NAME: &str = "api::tests::stop_wait::\
                                a_stop_during_the_start_ends_it_with_the_stopped_event_unless_it_was_refused";
            // The fresh process's own argument: a filter no test's name is.
            const FRESH: &str = "a-fresh-process-for-the-start-stop";
            const TORN: &str = "an exit handler ran";
            const STARTED: &str = "the start is under way";
            const REFUSAL: Code = Code::NoModel;
            extern "C" fn torn() {
                eprintln!("{TORN}");
            }
            if let Some(case) = std::env::args().skip_while(|a| a != FRESH).nth(1) {
                os::at_exit(torn).expect("the exit handler");
                crate::event::enable();
                let _listener =
                    crate::listener::Listener::early("127.0.0.1:0").expect("the early listener");
                let wait = match case.as_str() {
                    // The stop ends this process long before the wait runs out.
                    "loading" => Duration::from_secs(30),
                    "refused" => {
                        let _ = crate::exit::refused(REFUSAL, "the start's refusal", &[]);
                        Duration::from_millis(500)
                    }
                    "unread" => {
                        // The parent closes its ends of the two pipes on this line.
                        println!("{STARTED}");
                        std::thread::sleep(Duration::from_millis(500));
                        Duration::from_secs(30)
                    }
                    other => panic!("no start ends as {other}"),
                };
                os::request_stop(std::process::id(), os::StopCause::Terminate)
                    .expect("the stop request");
                std::thread::sleep(wait);
                std::process::exit(i32::from(REFUSAL.status()));
            }
            let exe = std::env::current_exe().expect("the test binary");
            let fresh = |case: &str| {
                let mut command = std::process::Command::new(&exe);
                command
                    .args(["--exact", NAME, FRESH, case, "--nocapture"])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                os::spawn(&mut command).expect("the fresh process")
            };
            for (case, status, event, torn_down) in [
                ("loading", 0, "stopped", false),
                ("refused", i32::from(REFUSAL.status()), "error", true),
            ] {
                let out = fresh(case)
                    .wait_with_output()
                    .expect("the fresh process's end");
                let err = String::from_utf8_lossy(&out.stderr);
                assert_eq!(out.status.code(), Some(status), "{case}: {err}");
                let text = String::from_utf8_lossy(&out.stdout);
                let events: Vec<Value> = text
                    .lines()
                    .filter(|l| l.starts_with('{'))
                    .map(json_of)
                    .collect();
                assert_eq!(events.len(), 1, "{case}: one event: {text}");
                assert_eq!(events[0]["event"], event, "{case}: {text}");
                assert_eq!(
                    err.contains("bloomery-serve: shutdown (SIGTERM) before the server was ready"),
                    !torn_down,
                    "{case}: {err}"
                );
                assert_eq!(err.contains(TORN), torn_down, "{case}: {err}");
                if !torn_down {
                    assert_eq!(
                        (&events[0]["cause"], &events[0]["exit"]),
                        (&json!("signal"), &json!(0)),
                        "{case}: {text}"
                    );
                }
            }
            let mut unread = fresh("unread");
            let stdout = unread.stdout.take().expect("the piped stdout");
            let started = BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
                .any(|line| line == STARTED);
            assert!(started, "unread: the start's line never came");
            drop(unread.stderr.take());
            let until = Instant::now() + Duration::from_secs(10);
            let status = loop {
                if let Some(status) = unread.try_wait().expect("wait on the fresh process") {
                    break status;
                }
                if Instant::now() >= until {
                    let _ = unread.kill();
                    let _ = unread.wait();
                    panic!("unread: the start still ran 10 s after its stop");
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            assert_eq!(status.code(), Some(0), "unread: {status:?}");
        }

        /// Regression tests for start-stop edge cases:
        /// - a second `SIGTERM` after `stopped` (`exit: 0`) is printed (while
        ///   stderr is full) still exits 0, agreeing with the event;
        /// - a non-blocking stdout pipe that is full when `SIGTERM` arrives and
        ///   drained shortly after still delivers `stopped` (`exit: 0`) intact;
        /// - a permanently full blocking stdout pipe still ends within the
        ///   watchdog bound instead of hanging;
        /// - a refused start whose teardown outlasts `START_STOP` is not killed
        ///   by the watchdog when a `SIGTERM` arrives after its `error` event.
        #[cfg(unix)]
        #[test]
        fn a_start_stop_handles_full_pipes_repeated_signals_and_slow_refusal() {
            use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
            use std::process::Stdio;

            const NAME: &str = "api::tests::stop_wait::\
                                a_start_stop_handles_full_pipes_repeated_signals_and_slow_refusal";
            const FRESH: &str = "a-fresh-process-for-start-stop-edges";
            const TORN: &str = "an exit handler ran";
            const READY_LINE: &str = "armed-for-edge-test";
            const REFUSAL: Code = Code::NoModel;

            extern "C" fn torn() {
                eprintln!("{TORN}");
            }

            if let Some(case) = std::env::args().skip_while(|a| a != FRESH).nth(1) {
                os::at_exit(torn).expect("the exit handler");
                crate::event::enable();
                let _listener =
                    crate::listener::Listener::early("127.0.0.1:0").expect("the early listener");
                match case.as_str() {
                    "wait-on-stdout" => {
                        println!("{READY_LINE}");
                        std::thread::sleep(Duration::from_secs(30));
                    }
                    "wait-on-stderr" => {
                        eprintln!("{READY_LINE}");
                        std::thread::sleep(Duration::from_secs(30));
                    }
                    "refused-slow" => {
                        let _ = crate::exit::refused(REFUSAL, "the start's refusal", &[]);
                        os::request_stop(std::process::id(), os::StopCause::Terminate)
                            .expect("the stop request");
                        std::thread::sleep(Duration::from_millis(2500));
                        std::process::exit(i32::from(REFUSAL.status()));
                    }
                    other => panic!("no edge case {other}"),
                }
                return;
            }

            let set_nonblocking = |fd: libc::c_int, nonblock: bool| {
                // SAFETY: `fd` is a valid open pipe descriptor owned by this test.
                let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
                assert!(flags >= 0, "F_GETFL failed");
                let next = if nonblock {
                    flags | libc::O_NONBLOCK
                } else {
                    flags & !libc::O_NONBLOCK
                };
                // SAFETY: `fd` is valid and `next` preserves existing status flags.
                assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFL, next) }, 0);
            };
            let make_pipe = || -> (OwnedFd, OwnedFd) {
                let mut fds = [0 as libc::c_int; 2];
                // SAFETY: `fds` is a valid two-int array.
                assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
                for fd in fds {
                    // SAFETY: `fd` is an open pipe descriptor returned by `pipe`.
                    let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
                    assert_eq!(rc, 0);
                }
                // SAFETY: `pipe` returned two fresh owned descriptors.
                unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
            };
            let fill_pipe = |w: &OwnedFd, keep_nonblocking: bool| -> usize {
                set_nonblocking(w.as_raw_fd(), true);
                let chunk = [b'\n'; 4096];
                let mut total = 0usize;
                loop {
                    // SAFETY: `w` is open and `chunk` is a live buffer.
                    let n =
                        unsafe { libc::write(w.as_raw_fd(), chunk.as_ptr().cast(), chunk.len()) };
                    if n > 0 {
                        total += usize::try_from(n).unwrap_or(0);
                    } else {
                        break;
                    }
                }
                loop {
                    let b = b'\n';
                    // SAFETY: `w` is open and `b` is a live 1-byte buffer.
                    let n = unsafe { libc::write(w.as_raw_fd(), std::ptr::from_ref(&b).cast(), 1) };
                    if n == 1 {
                        total += 1;
                    } else {
                        break;
                    }
                }
                if !keep_nonblocking {
                    set_nonblocking(w.as_raw_fd(), false);
                }
                total
            };
            let drain_nonblocking = |r: &OwnedFd| -> Vec<u8> {
                set_nonblocking(r.as_raw_fd(), true);
                let mut out = Vec::new();
                let mut buf = [0u8; 8192];
                loop {
                    // SAFETY: `r` is open and `buf` is a live mutable buffer.
                    let n =
                        unsafe { libc::read(r.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
                    if n > 0 {
                        out.extend_from_slice(&buf[..usize::try_from(n).unwrap_or(0)]);
                    } else {
                        break;
                    }
                }
                out
            };
            let wait_child = |child: &mut std::process::Child, bound: Duration, label: &str| {
                let until = Instant::now() + bound;
                loop {
                    if let Some(status) = child.try_wait().expect("try_wait") {
                        return status;
                    }
                    if Instant::now() >= until {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!("{label}: still alive after {bound:?}");
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            };

            let exe = std::env::current_exe().expect("the test binary");

            // 1. Repeated SIGTERM after `stopped` (exit: 0) with full stderr:
            //    exit status must agree with the event (0, never 1).
            for round in 0..10 {
                let (err_r, err_w) = make_pipe();
                fill_pipe(&err_w, false);
                let mut cmd = std::process::Command::new(&exe);
                cmd.args(["--exact", NAME, FRESH, "wait-on-stdout", "--nocapture"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::from(err_w));
                let mut child = os::spawn(&mut cmd).expect("spawn double-signal");
                drop(cmd);
                let mut out = BufReader::new(child.stdout.take().expect("stdout"));
                let mut line = String::new();
                loop {
                    line.clear();
                    assert!(out.read_line(&mut line).expect("read") > 0, "no ready line");
                    if line.trim() == READY_LINE {
                        break;
                    }
                }
                os::request_stop(child.id(), os::StopCause::Terminate).expect("1st SIGTERM");
                line.clear();
                loop {
                    line.clear();
                    assert!(
                        out.read_line(&mut line).expect("read stopped") > 0,
                        "round {round}: no stopped line"
                    );
                    if line.starts_with('{') {
                        break;
                    }
                }
                let ev = json_of(line.trim());
                assert_eq!(
                    (&ev["event"], &ev["cause"], &ev["exit"]),
                    (&json!("stopped"), &json!("signal"), &json!(0)),
                    "round {round}: {ev}"
                );
                std::thread::sleep(Duration::from_millis(10));
                let _ = os::request_stop(child.id(), os::StopCause::Terminate);
                std::thread::sleep(Duration::from_millis(10));
                let _ = drain_nonblocking(&err_r);
                let status = wait_child(&mut child, Duration::from_secs(5), "double-signal");
                assert_eq!(
                    status.code(),
                    Some(0),
                    "round {round}: event said exit 0, process exited {status:?}"
                );
            }

            // 2. Non-blocking full stdout drained after 100 ms: `stopped` must
            //    not be dropped on WouldBlock.
            {
                let (out_r, out_w) = make_pipe();
                let child_out = out_w.try_clone().expect("clone stdout write end");
                let mut cmd = std::process::Command::new(&exe);
                cmd.args(["--exact", NAME, FRESH, "wait-on-stderr", "--nocapture"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::from(child_out))
                    .stderr(Stdio::piped());
                let mut child = os::spawn(&mut cmd).expect("spawn nonblocking-full-stdout");
                drop(cmd);
                let mut err = BufReader::new(child.stderr.take().expect("stderr"));
                let mut line = String::new();
                loop {
                    line.clear();
                    assert!(err.read_line(&mut line).expect("read") > 0, "no ready line");
                    if line.trim() == READY_LINE {
                        break;
                    }
                }
                // Fill stdout after libtest's startup banner and arming are done.
                let pad = fill_pipe(&out_w, true);
                drop(out_w);
                os::request_stop(child.id(), os::StopCause::Terminate).expect("SIGTERM");
                std::thread::sleep(Duration::from_millis(100));
                // Drain in a thread while child finishes writing `stopped` and exits.
                let drain = std::thread::spawn(move || {
                    let mut all = Vec::new();
                    let mut file = std::fs::File::from(out_r);
                    let _ = file.read_to_end(&mut all);
                    all
                });
                let status = wait_child(
                    &mut child,
                    Duration::from_secs(5),
                    "nonblocking-full-stdout",
                );
                let raw = drain.join().expect("drain stdout");
                assert_eq!(
                    status.code(),
                    Some(0),
                    "nonblocking-full-stdout: {status:?}"
                );
                assert!(raw.len() >= pad, "missing pad bytes");
                let text = String::from_utf8_lossy(&raw);
                let events: Vec<Value> = text
                    .lines()
                    .filter(|l| l.starts_with('{'))
                    .map(json_of)
                    .collect();
                assert_eq!(
                    events.len(),
                    1,
                    "nonblocking-full-stdout: expected stopped event, got tail {:?}",
                    &text[text.len().saturating_sub(200)..]
                );
                assert_eq!(
                    (&events[0]["event"], &events[0]["cause"], &events[0]["exit"]),
                    (&json!("stopped"), &json!("signal"), &json!(0)),
                    "nonblocking-full-stdout: {events:?}"
                );
            }

            // 3. Permanently full blocking stdout: must still terminate within
            //    the watchdog bound instead of hanging.
            {
                let (_out_r, out_w) = make_pipe();
                let child_out = out_w.try_clone().expect("clone stdout write end");
                let mut cmd = std::process::Command::new(&exe);
                cmd.args(["--exact", NAME, FRESH, "wait-on-stderr", "--nocapture"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::from(child_out))
                    .stderr(Stdio::piped());
                let mut child = os::spawn(&mut cmd).expect("spawn blocking-full-stdout");
                drop(cmd);
                let mut err = BufReader::new(child.stderr.take().expect("stderr"));
                let mut line = String::new();
                loop {
                    line.clear();
                    assert!(err.read_line(&mut line).expect("read") > 0, "no ready line");
                    if line.trim() == READY_LINE {
                        break;
                    }
                }
                fill_pipe(&out_w, false);
                drop(out_w);
                os::request_stop(child.id(), os::StopCause::Terminate).expect("SIGTERM");
                let status = wait_child(&mut child, Duration::from_secs(6), "blocking-full-stdout");
                assert_eq!(status.code(), Some(0), "blocking-full-stdout: {status:?}");
            }

            // 4. Slow refusal teardown (> START_STOP) after SIGTERM: watchdog
            //    must not kill teardown before exit handlers run.
            {
                let mut cmd = std::process::Command::new(&exe);
                cmd.args(["--exact", NAME, FRESH, "refused-slow", "--nocapture"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                let out = os::spawn(&mut cmd)
                    .expect("spawn refused-slow")
                    .wait_with_output()
                    .expect("wait refused-slow");
                let err = String::from_utf8_lossy(&out.stderr);
                let text = String::from_utf8_lossy(&out.stdout);
                assert_eq!(
                    out.status.code(),
                    Some(i32::from(REFUSAL.status())),
                    "refused-slow: {err}"
                );
                let events: Vec<Value> = text
                    .lines()
                    .filter(|l| l.starts_with('{'))
                    .map(json_of)
                    .collect();
                assert_eq!(events.len(), 1, "refused-slow: {text}");
                assert_eq!(events[0]["event"], "error", "refused-slow: {text}");
                assert!(
                    err.contains(TORN),
                    "refused-slow: watchdog killed teardown before exit handlers ran: {err}"
                );
            }
        }

        /// The stop is read before each action and each start of a round:
        /// two actions the round took together, the stop arriving inside the
        /// first, leave the second unrun, its client answered with the stop;
        /// two requests the round admitted together, the stop arriving inside
        /// the first's prompt, leave the second unstarted, answered the same.
        /// The round's decode step runs neither time.
        #[test]
        fn the_stop_is_read_before_each_action_and_start_of_a_round() {
            let dir = fresh_dir("actions");
            let rig = Rig::new(
                MockEngine::new(4096).with_slots(3),
                &[Call::Next(0), Call::Reset(1)],
                3,
                false,
                Some(dir.clone()),
            );
            let a = rig.post("/completion", r#"{"prompt":"abab","temperature":0}"#);
            rig.reach(Call::Next(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 2);
            let first = rig.post("/slots/1?action=erase", "");
            rig.reserved(1);
            let second = rig.post("/slots/2?action=erase", "");
            rig.reserved(2);
            rig.permit();
            rig.reach(Call::Reset(1), 1);
            rig.sh().begin_stop(&Stop::Sigint);
            rig.permit();
            assert_eq!(rig.sh().wait_stop(BOUND), Waited::Done);
            let (status, body) = answer(first);
            assert_eq!(status, 200, "the action the stop arrived in: {body}");
            let (status, body) = answer(second);
            assert_eq!((status, json_of(&body)), (503, stop_answer()), "{body}");
            assert_eq!(
                rig.count(Call::Reset(2)),
                0,
                "the second action ran after the stop"
            );
            assert_eq!(
                rig.count(Call::Next(0)),
                2,
                "a decode round ran after the stop"
            );
            let (status, body) = answer(a);
            assert_eq!((status, json_of(&body)), (503, stop_answer()), "{body}");
            let _ = std::fs::remove_dir_all(&dir);

            let rig = Rig::new(
                MockEngine::new(4096).with_slots(3),
                &[Call::Next(0), Call::Pre(1)],
                3,
                false,
                None,
            );
            let a = rig.post("/completion", r#"{"prompt":"abab","temperature":0}"#);
            rig.reach(Call::Next(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 2);
            let b = rig.post("/completion", r#"{"prompt":"bcbc","temperature":0}"#);
            rig.queued(1);
            let c = rig.post("/completion", r#"{"prompt":"cdcd","temperature":0}"#);
            rig.queued(2);
            rig.permit();
            rig.reach(Call::Pre(1), 1);
            rig.sh().begin_stop(&Stop::Sigint);
            rig.permit();
            assert_eq!(rig.sh().wait_stop(BOUND), Waited::Done);
            let log = relock(&rig.log).clone();
            assert!(
                !log.contains(&Call::Pre(2)) && !log.contains(&Call::Next(2)),
                "the second start ran after the stop: {log:?}"
            );
            assert_eq!(
                rig.count(Call::Next(0)),
                2,
                "a decode round ran after the stop"
            );
            for (name, s) in [("A", a), ("B", b), ("C", c)] {
                let (status, body) = answer(s);
                assert_eq!(
                    (status, json_of(&body)),
                    (503, stop_answer()),
                    "{name}: {body}"
                );
            }
        }

        /// A request that passed the stop's check before the stop began and
        /// reached the board after the halt killed it is refused with the
        /// stop's 503, as every request the halt ended is, not with an engine
        /// failure's; a board an engine failure killed, no stop begun, still
        /// names the failure.
        #[test]
        fn a_refusal_by_the_board_the_halt_killed_names_the_stop() {
            let action = || {
                Action::new(
                    Box::new(|_: &mut Slot| Acted {
                        failure: None,
                        reply: Box::new(|| ()),
                        more: None,
                    }),
                    false,
                )
            };
            let (_addr, state, _ended) =
                testserve::spawn(Box::new(MockEngine::new(64)), testserve::mock_config());
            assert!(state.shared.begin_stop(&Stop::Sigint), "first cause");
            assert!(
                state.shared.wait_loop_end(HOLD),
                "the halt killed the board"
            );
            let r = relock(&state.shared.board)
                .reserve(Reserve::One(0), action())
                .expect_err("the board the halt killed refuses");
            let e = refused(&state, r);
            assert_eq!(
                (e.code, e.kind, e.message),
                (503, "unavailable_error", stopping_message("SIGINT"))
            );

            let (_addr, state, _ended) =
                testserve::spawn(Box::new(MockEngine::new(64)), testserve::mock_config());
            drop(relock(&state.shared.board).kill("the mock failed"));
            let r = relock(&state.shared.board)
                .reserve(Reserve::One(0), action())
                .expect_err("the board an engine failure killed refuses");
            let e = refused(&state, r);
            assert_eq!(
                (e.code, e.kind, e.message),
                (503, "unavailable_error", stopping("the mock failed"))
            );
        }

        /// Under turns the stop is read before the running request's step: a
        /// stop that arrives inside a newcomer's prompt, after the engine
        /// changed hands, ends the loop before that request's first step,
        /// and both requests get the stop's 503.
        #[test]
        fn under_turns_the_stop_is_read_before_the_running_requests_step() {
            let rig = Rig::new(
                MockEngine::new(4096),
                &[Call::Pre(0), Call::Next(0)],
                2,
                true,
                None,
            );
            let a = rig.post("/completion", r#"{"prompt":"abab","temperature":0}"#);
            rig.reach(Call::Pre(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 2);
            // B preempts A at A's next step: A parks and B's prompt runs.
            let b = rig.post("/completion", r#"{"prompt":"bcbc","temperature":0}"#);
            rig.queued(1);
            rig.permit();
            rig.reach(Call::Pre(0), 2);
            rig.sh().begin_stop(&Stop::Sigint);
            rig.permit();
            // B's prompt's own step, inside the start the stop arrived in.
            rig.reach(Call::Next(0), 3);
            rig.permit();
            assert_eq!(
                rig.sh().wait_stop(BOUND),
                Waited::Done,
                "the loop left: {:?}",
                relock(&rig.log)
            );
            assert_eq!(rig.count(Call::Next(0)), 3, "B stepped after the stop");
            for (name, s) in [("A", a), ("B", b)] {
                let (status, body) = answer(s);
                assert_eq!(
                    (status, json_of(&body)),
                    (503, stop_answer()),
                    "{name}: {body}"
                );
            }
        }

        /// Under turns the halt answers every request it holds too, before
        /// the loop's end and with the engine left to the process exit: the
        /// parked stream ends with the stop's error event, and the running
        /// request, the one waiting for its prompt's turn and the slot action
        /// deferred while they live each get the stop's 503.
        #[test]
        fn under_turns_the_halt_answers_the_parked_the_pending_and_the_deferred() {
            let dir = fresh_dir("turns");
            let rig = Rig::new(
                MockEngine::new(4096),
                &[Call::Next(0)],
                4,
                true,
                Some(dir.clone()),
            );
            let a = rig.post(
                "/completion",
                r#"{"prompt":"abab","temperature":0,"stream":true}"#,
            );
            rig.reach(Call::Next(0), 1);
            rig.permit();
            rig.reach(Call::Next(0), 2);
            // B and C take slots together: B preempts A, whose state parks;
            // C waits for B's turn to end.
            let b = rig.post("/completion", r#"{"prompt":"bcbc","temperature":0}"#);
            rig.queued(1);
            let c = rig.post("/completion", r#"{"prompt":"cdcd","temperature":0}"#);
            rig.queued(2);
            rig.permit();
            rig.reach(Call::Next(0), 3);
            rig.permit();
            rig.reach(Call::Next(0), 4);
            // An action on the free slot waits while requests live.
            let erase = rig.post("/slots/3?action=erase", "");
            rig.reserved(3);
            rig.permit();
            rig.reach(Call::Next(0), 5);
            assert_eq!(
                relock(&rig.sh().turns).clone(),
                Some(vec![Turn::Parked, Turn::Running, Turn::Queued, Turn::Idle]),
                "A parked, B running, C pending"
            );

            rig.sh().begin_stop(&Stop::Sigint);
            rig.permit();
            assert_eq!(rig.sh().wait_stop(BOUND), Waited::Done);
            assert!(
                !rig.dropped.load(Ordering::SeqCst),
                "the engine thread dropped its engine after the loop"
            );
            let (status, body) = answer(a);
            assert_eq!(status, 200, "{body}");
            assert_eq!(last_event(&body), stop_answer(), "{body}");
            for (name, s) in [("B", b), ("C", c), ("the erase", erase)] {
                let (status, body) = answer(s);
                assert_eq!(
                    (status, json_of(&body)),
                    (503, stop_answer()),
                    "{name}: {body}"
                );
            }
            assert_eq!(rig.count(Call::Next(0)), 5, "a step ran after the stop");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // -------------------------------------------------- chat template rendering

    /// The mock configuration serving `template`'s source.
    fn templated(template: &str) -> super::ServerConfig {
        super::ServerConfig {
            chat_template: template.to_owned(),
            ..super::testserve::mock_config()
        }
    }

    /// `/apply-template`'s status and body for `body`.
    fn applied(addr: SocketAddr, body: &Value) -> (u16, String) {
        roundtrip(addr, "POST", "/apply-template", &body.to_string())
    }

    /// The `prompt` an `/apply-template` answer carries.
    fn applied_prompt(body: &str) -> String {
        serde_json::from_str::<Value>(body).expect("the answer is JSON")["prompt"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// A `developer` message renders exactly as the same message with its
    /// role set to `system`, on every fixture template
    /// ([`FIXTURE_TEMPLATES`]): llama-server's mapping, which every template
    /// but GPT-OSS's gets. Each template renders the system message — none
    /// drops or refuses it — so the mapped role lands in the prompt's text.
    #[test]
    fn developer_messages_render_as_system_on_every_fixture_template() {
        for (name, template) in FIXTURE_TEMPLATES {
            let (addr, _state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let with_role = |role: &str| {
                json!({
                    "messages": [
                        { "role": role, "content": "You are terse." },
                        { "role": "user", "content": "Hi" },
                    ]
                })
            };
            let (status, developer) = applied(addr, &with_role("developer"));
            assert_eq!(status, 200, "{name}: {developer}");
            let (status, system) = applied(addr, &with_role("system"));
            assert_eq!(status, 200, "{name}: {system}");
            assert_eq!(developer, system, "{name}: developer renders as system");
            let prompt = applied_prompt(&developer);
            assert!(
                prompt.contains("You are terse."),
                "{name}: the system message renders: {prompt}"
            );
        }
    }

    /// The Bolt template's two renders that differ from the Nano's, on one
    /// conversation (system, user, assistant with `reasoning_content`, user):
    /// a `chat_template_kwargs` `medium_effort` appends
    /// `\n\n{reasoning effort: efficient}` to the last user turn alone, and
    /// the history's reasoning joins as `<think>\n…</think>…` with no newline
    /// before the close (the Nano's template puts one on each side of it).
    /// `truncate_history_thinking: false` keeps the history's reasoning at
    /// all: both templates default it to truncating the turns before the last
    /// user turn, and serve passes each kwarg through unchanged.
    #[test]
    fn the_bolt_template_renders_medium_effort_and_its_reasoning_join() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(include_str!(
                "../tests/fixtures/nemotron-bolt-chat-template.jinja"
            )),
        );
        let body = json!({
            "messages": [
                { "role": "system", "content": "You are terse." },
                { "role": "user", "content": "First." },
                { "role": "assistant", "content": "Hi", "reasoning_content": "Thought." },
                { "role": "user", "content": "Second." },
            ],
            "chat_template_kwargs": {
                "medium_effort": true,
                "truncate_history_thinking": false,
            },
        });
        let (status, answer) = applied(addr, &body);
        assert_eq!(status, 200, "{answer}");
        let prompt = applied_prompt(&answer);
        assert_eq!(
            prompt.matches("{reasoning effort: efficient}").count(),
            1,
            "the effort suffix lands on one turn: {prompt}"
        );
        assert!(
            prompt.contains("<|im_start|>user\nFirst.<|im_end|>\n"),
            "the earlier user turn carries no effort suffix: {prompt}"
        );
        assert!(
            prompt
                .contains("<|im_start|>user\nSecond.\n\n{reasoning effort: efficient}<|im_end|>\n"),
            "the last user turn ends with the effort suffix: {prompt}"
        );
        assert!(
            prompt.contains("<|im_start|>assistant\n<think>\nThought.</think>Hi<|im_end|>\n"),
            "the history's reasoning joins with no newline before </think>: {prompt}"
        );
    }

    /// A template whose source carries `<|channel|>` — GPT-OSS's marker —
    /// keeps the `developer` role: the mapping is every template's but its.
    #[test]
    fn a_channel_template_keeps_the_developer_role() {
        let template = concat!(
            "{%- for m in messages %}",
            "{%- if m.role == 'developer' %}{{- '<|channel|>developer|>' ~ m.content }}",
            "{%- elif m.role == 'system' %}{{- 'system|' ~ m.content }}",
            "{%- else %}{{- m.role ~ '|' ~ m.content }}",
            "{%- endif %}",
            "{%- endfor %}",
        );
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
        let with_role = |role: &str| {
            json!({
                "messages": [
                    { "role": role, "content": "You are terse." },
                    { "role": "user", "content": "Hi" },
                ]
            })
        };
        let (status, developer) = applied(addr, &with_role("developer"));
        assert_eq!(status, 200, "{developer}");
        assert_eq!(
            applied_prompt(&developer),
            "<|channel|>developer|>You are terse.user|Hi"
        );
        let (status, system) = applied(addr, &with_role("system"));
        assert_eq!(status, 200, "{system}");
        assert_eq!(applied_prompt(&system), "system|You are terse.user|Hi");
    }

    /// `reasoning_effort: "none"` on Qwen3.8's template turns thinking off:
    /// it renders as `chat_template_kwargs: {"enable_thinking": false}` does
    /// — the prompt ends with the closed empty span — it wins over a kwargs
    /// `enable_thinking: true`, and it erases a kwargs `reasoning_effort`.
    /// Another effort reaches the template as today, in its own words.
    #[test]
    fn reasoning_effort_none_turns_thinking_off_on_qwen38() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(include_str!("../tests/fixtures/qwen38-chat-template.jinja")),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let (status, off) = applied(
            addr,
            &json!({ "messages": messages(), "chat_template_kwargs": { "enable_thinking": false } }),
        );
        assert_eq!(status, 200, "{off}");
        for body in [
            json!({ "messages": messages(), "reasoning_effort": "none" }),
            json!({
                "messages": messages(),
                "reasoning_effort": "none",
                "chat_template_kwargs": { "enable_thinking": true },
            }),
            json!({
                "messages": messages(),
                "reasoning_effort": "none",
                "chat_template_kwargs": { "reasoning_effort": "high" },
            }),
        ] {
            let (status, prompt) = applied(addr, &body);
            assert_eq!(status, 200, "{prompt}");
            assert_eq!(prompt, off, "none turns thinking off");
            let p = applied_prompt(&prompt);
            assert!(
                p.ends_with("<think>\n\n</think>\n\n"),
                "the span is closed: {p}"
            );
        }
        let (status, high) = applied(
            addr,
            &json!({ "messages": messages(), "reasoning_effort": "high" }),
        );
        assert_eq!(status, 200, "{high}");
        let p = applied_prompt(&high);
        assert!(
            p.contains("Reasoning effort is set to xhigh."),
            "another effort reaches the template: {p}"
        );
        assert!(p.ends_with("<think>\n"), "its span stays open: {p}");
    }

    /// `enable_thinking` as a top-level field is the same switch as the one in
    /// `chat_template_kwargs`, not an unknown field the server drops: on Qwen3.8's
    /// template it renders the prompt the kwargs one does; the two together
    /// must agree, and a field that is not a boolean is a 400 naming it.
    #[test]
    fn a_top_level_enable_thinking_is_the_kwargs_one() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(include_str!("../tests/fixtures/qwen38-chat-template.jinja")),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        for on in [false, true] {
            let (status, kwargs) = applied(
                addr,
                &json!({ "messages": messages(), "chat_template_kwargs": { "enable_thinking": on } }),
            );
            assert_eq!(status, 200, "{kwargs}");
            let (status, top) = applied(
                addr,
                &json!({ "messages": messages(), "enable_thinking": on }),
            );
            assert_eq!(status, 200, "{top}");
            assert_eq!(top, kwargs, "top-level {on}");
            let (status, both) = applied(
                addr,
                &json!({
                    "messages": messages(),
                    "enable_thinking": on,
                    "chat_template_kwargs": { "enable_thinking": on },
                }),
            );
            assert_eq!(status, 200, "{both}");
            assert_eq!(both, kwargs, "both {on}");
        }
        let (_, off) = applied(
            addr,
            &json!({ "messages": messages(), "enable_thinking": false }),
        );
        assert!(
            applied_prompt(&off).ends_with("<think>\n\n</think>\n\n"),
            "the span is closed: {off}"
        );
        let (status, body) = applied(
            addr,
            &json!({
                "messages": messages(),
                "enable_thinking": false,
                "chat_template_kwargs": { "enable_thinking": true },
            }),
        );
        assert_eq!(status, 400, "{body}");
        assert!(
            body.contains("opposite thinking") && body.contains("\"param\":\"enable_thinking\""),
            "{body}"
        );
        let (status, body) = applied(
            addr,
            &json!({ "messages": messages(), "enable_thinking": "no" }),
        );
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("enable_thinking"), "{body}");
    }

    /// A template whose generation prompt leaves a think span open and that has
    /// neither switch ([`ThinkingOff::Fixed`]) belongs to a model that always
    /// thinks: a request for no thinking, in any of its spellings, is a 400 naming
    /// it, and a request that asks for thinking or for nothing renders. A template
    /// whose generation prompt opens no span ([`ThinkingOff::Neither`]) has no
    /// thinking to turn off, and the same requests render: one that never names
    /// the tags, one that names them only to strip a history turn's reasoning (a
    /// Qwen3-2507 GGUF's) and one that closes the span it opens.
    #[test]
    fn a_model_that_always_thinks_refuses_a_request_to_stop() {
        const ALWAYS: &str = "{% for m in messages %}{{ m.content }}\n{% endfor %}\
                              {% if add_generation_prompt %}<think>\n{% endif %}";
        const NEVER: &str = "{% for m in messages %}{{ m.content }}\n{% endfor %}";
        const CLOSED: &str = "{% for m in messages %}{{ m.content }}\n{% endfor %}\
                              {% if add_generation_prompt %}<think>\n\n</think>\n\n{% endif %}";
        const HISTORY: &str =
            include_str!("../tests/fixtures/qwen3-instruct-2507-chat-template.jinja");
        let parsed = |source: &str| ChatTemplate::parse(source).expect("a template");
        assert_eq!(
            probe_thinking_off(&parsed(ALWAYS)).expect("renders"),
            ThinkingOff::Fixed
        );
        for (name, source) in [("never", NEVER), ("closed", CLOSED), ("history", HISTORY)] {
            assert_eq!(
                probe_thinking_off(&parsed(source)).expect("renders"),
                ThinkingOff::Neither,
                "{name}"
            );
        }
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let stops = [
            ("reasoning_effort", json!({ "reasoning_effort": "none" })),
            (
                "chat_template_kwargs",
                json!({ "chat_template_kwargs": { "enable_thinking": false } }),
            ),
            ("enable_thinking", json!({ "enable_thinking": false })),
        ];
        let (always, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(ALWAYS));
        let quiet = [NEVER, CLOSED, HISTORY].map(|source| {
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(source))
        });
        for (param, extra) in stops {
            let mut body = json!({ "messages": messages() });
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            let (status, answer) = applied(always, &body);
            assert_eq!(status, 400, "{param}: {answer}");
            assert!(
                answer.contains("always thinks")
                    && answer.contains(&format!("\"param\":\"{param}\"")),
                "{param}: {answer}"
            );
            for &(addr, _, _) in &quiet {
                let (status, answer) = applied(addr, &body);
                assert_eq!(status, 200, "{param}: {answer}");
            }
        }
        for body in [
            json!({ "messages": messages() }),
            json!({ "messages": messages(), "enable_thinking": true }),
        ] {
            let (status, answer) = applied(always, &body);
            assert_eq!(status, 200, "{answer}");
            assert!(applied_prompt(&answer).ends_with("<think>\n"), "{answer}");
        }
    }

    /// A template that teaches Inkling 2's blocks but whose assistant turn is not a block that opens
    /// with `<|message_model|><|content_text|>` has no prompt a request for no thinking or for a
    /// JSON reply could end in: the request is a 400 naming that, never a prompt the parser would
    /// misread, and a request that asks for no such thing renders.
    #[test]
    fn an_inkling_template_with_no_answer_block_refuses_a_request_for_no_thinking() {
        const ODD: &str = "{% for m in messages %}<|message_model|>{{ m.content }}\
                           <|content_invoke_tool_json|>{% endfor %}";
        let (addr, state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(ODD));
        assert_eq!(state.tool_format, super::ToolFormat::Inkling);
        assert_eq!(state.answer_open, None);
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        for extra in [
            json!({ "reasoning_effort": "none" }),
            json!({ "enable_thinking": false }),
            json!({ "reasoning_budget": 0 }),
            json!({ "response_format": { "type": "json_object" } }),
        ] {
            let mut body = json!({ "messages": messages() });
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            let (status, answer) = applied(addr, &body);
            assert_eq!(status, 400, "{extra}: {answer}");
            assert!(answer.contains("no prompt to end in"), "{extra}: {answer}");
            // A JSON reply is the field `response_format`; a request for no thinking is one of
            // three fields, so its refusal names none.
            assert_eq!(
                answer.contains("\"param\":\"response_format\""),
                extra.get("response_format").is_some(),
                "{extra}: {answer}"
            );
        }
        let (status, answer) = applied(addr, &json!({ "messages": messages() }));
        assert_eq!(status, 200, "{answer}");
    }

    /// A `reasoning_budget` the seat cannot keep is a 400 naming the field: any on Inkling 2's
    /// template, whose thinking block no tracker reads, and 0 on Muse Spark's, which has no prompt
    /// that opens without a message to `self`. `-1` and no budget are the requests the model runs
    /// unrestricted. Mutants: `muse_off` dropped (0 is taken and closes a message the model must
    /// still open); `ToolFormat::Inkling` among the formats that budget reasoning.
    #[test]
    fn a_budget_no_tracker_can_spend_is_refused() {
        // PIN(2026-12-27): a budget of 5 on Muse Spark is a 200 where it was a 400: the tracker reads
        // the message to `self` (`span_tags`) and spends it
        // (`a_budget_ends_muse_sparks_message_to_self` counts the ids). With `span_tags` answering
        // `state.think` that test and `/props`' declaration are red.
        let muse = include_str!("../tests/fixtures/musespark-chat-template.jinja");
        let inkling = include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja");
        let cases: [(&str, &str, &[&str]); 2] = [
            (muse, "0", &["", "-1", "null", "1", "5"]),
            (inkling, "5", &["", "-1", "null"]),
        ];
        for (template, refused, taken) in cases {
            let (addr, _state, _ended) = super::testserve::spawn(
                Box::new(crate::MockEngine::new(4096)),
                templated(template),
            );
            let chat = |budget: &str| {
                let extra = match budget {
                    "" => String::new(),
                    n => format!(r#","reasoning_budget":{n}"#),
                };
                roundtrip(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &format!(
                        r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":2{extra}}}"#
                    ),
                )
            };
            let (status, body) = chat(refused);
            assert_eq!(status, 400, "{refused}: {body}");
            assert!(
                body.contains(&format!("reasoning_budget {refused} is not supported"))
                    && body.contains("\"param\":\"reasoning_budget\""),
                "{refused}: {body}"
            );
            for budget in taken {
                let (status, body) = chat(budget);
                assert_eq!(status, 200, "{budget}: {body}");
            }
        }
    }

    /// A `reasoning_budget` of N ends Muse Spark's opening message to `self` after N of its ids:
    /// the loop writes `<|eom|>` there and the model goes on, where with no budget the same model
    /// writes the message to its own end. The header the model opens the message with spends
    /// nothing, and a reply that opens with a message to the user has none to cap. The scripted
    /// engine does not read what the loop wrote, so its text past the end is the thought it still
    /// holds, content now; what a model writes there is not shown here. Mutants: `span_tags`
    /// answering `state.think` (the budget spends nothing and all 40 are reasoning);
    /// `MESSAGE_TO_SELF`'s close another tag.
    #[test]
    fn a_budget_ends_muse_sparks_message_to_self() {
        let thought = "x".repeat(40);
        let answer = "<|eom|><|start|>assistant to=user<|message|>Hello!";
        let thinks = format!(" to=self<|message|>{thought}{answer}");
        let plain = " to=user<|message|>Hello!".to_owned();
        let ask = |template: &str, script: &str, budget: i64| {
            let engine = crate::ScriptedEngine::new(8192, script);
            let (addr, _state, _ended) =
                super::testserve::spawn(Box::new(engine), templated(template));
            let body = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 400,
                "temperature": 0,
                "reasoning_budget": budget,
            });
            let (status, answer) =
                roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
            assert_eq!(status, 200, "{answer}");
            let m = serde_json::from_str::<Value>(&answer).expect("JSON")["choices"][0]["message"]
                .clone();
            let text = |k: &str| m[k].as_str().unwrap_or_default().to_owned();
            (text("reasoning_content"), text("content"))
        };
        for template in [
            include_str!("../tests/fixtures/musespark-chat-template.jinja"),
            include_str!("../tests/fixtures/glimmer-chat-template.jinja"),
        ] {
            assert_eq!(
                ask(template, &thinks, -1),
                (thought.clone(), "Hello!".to_owned())
            );
            for n in [1usize, 5, 39] {
                let (reasoning, content) = ask(template, &thinks, i64::try_from(n).expect("small"));
                assert_eq!(reasoning, "x".repeat(n), "a budget of {n}: {content}");
                assert_eq!(content, format!("{}<|eom|>Hello!", "x".repeat(40 - n)));
            }
            assert_eq!(
                ask(template, &thinks, 64),
                (thought.clone(), "Hello!".to_owned()),
                "a budget the message does not reach"
            );
            assert_eq!(
                ask(template, &plain, 1),
                (String::new(), "Hello!".to_owned())
            );
        }
    }

    /// `/v1/messages` with `thinking: {"type": "enabled", "budget_tokens": N}` on a template whose
    /// reasoning only its family's scan reads (Inkling 2, Muse Spark) is not refused as the chat
    /// path's `reasoning_budget` is: Anthropic clients send the field on every request. The cap
    /// is dropped and the server names it in one stderr line a request, after the id the answer
    /// carries; a budget of 0 is not dropped (no thinking where the model can, a named 400
    /// where it cannot), and a template whose budget a tracker keeps prints no such line.
    #[test]
    fn a_messages_budget_a_scanned_template_cannot_keep_is_dropped_and_named() {
        let inkling = include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja");
        let muse = include_str!("../tests/fixtures/musespark-chat-template.jinja");
        for (name, template, zero) in [("inkling", inkling, 200), ("muse", muse, 400)] {
            let (addr, state, _ended) = super::testserve::spawn(
                Box::new(crate::MockEngine::new(4096)),
                templated(template),
            );
            let ask = |budget: u32| {
                roundtrip(
                    addr,
                    "POST",
                    "/v1/messages",
                    &format!(
                        r#"{{"max_tokens":2,"messages":[{{"role":"user","content":"Hi"}}],
                            "thinking":{{"type":"enabled","budget_tokens":{budget}}}}}"#
                    ),
                )
            };
            let (status, body) = ask(2048);
            assert_eq!(status, 200, "{name}: {body}");
            let id = serde_json::from_str::<Value>(&body).expect("JSON")["id"]
                .as_str()
                .expect("an id")
                .to_owned();
            let lines: Vec<String> = state
                .shared
                .notes()
                .into_iter()
                .filter(|l| l.contains("budget_tokens"))
                .collect();
            assert_eq!(lines.len(), 1, "{name}: one line a request: {lines:#?}");
            assert!(
                lines[0].contains(&format!("request {id} /v1/messages: "))
                    && lines[0].contains("thinking.budget_tokens 2048 is not kept"),
                "{name}: {}",
                lines[0]
            );
            let (status, body) = ask(0);
            assert_eq!(status, zero, "{name}: {body}");
            if zero == 400 {
                assert!(
                    body.contains("reasoning_budget 0 is not supported"),
                    "{name}: {body}"
                );
            }
            assert_eq!(
                state
                    .shared
                    .notes()
                    .iter()
                    .filter(|l| l.contains("budget_tokens"))
                    .count(),
                1,
                "{name}: a budget of 0 is not dropped"
            );
        }
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let (status, body) = roundtrip(
            addr,
            "POST",
            "/v1/messages",
            r#"{"max_tokens":2,"messages":[{"role":"user","content":"Hi"}],
                "thinking":{"type":"enabled","budget_tokens":2048}}"#,
        );
        assert_eq!(status, 200, "{body}");
        assert!(
            !state
                .shared
                .notes()
                .iter()
                .any(|l| l.contains("budget_tokens")),
            "a template whose budget a tracker keeps drops nothing"
        );
    }

    /// An Inkling 2 reply block that opens like a tool call and names no function is content as
    /// the model wrote it, and the server says so in one stderr line a request, after the id the
    /// answer carries, on every route that parses the output: chat completions, `/v1/messages` and
    /// `/v1/responses`, streamed and not. A clean reply prints none, and neither does a request
    /// that reads no call (`tool_choice: "none"`), whose blocks of another kind are content by
    /// design. Mutant: a server that prints nothing for the block, or a line a route (or a stream)
    /// leaves out, fails its row.
    #[test]
    fn a_block_that_names_no_function_is_named_in_one_stderr_line() {
        let inkling = include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja");
        let prose = "<|message_model|>FILE: tallybook/budget.py\n```python\nTOTAL = 1\n```\n\
                     <|end_message|>";
        let clean = "<|message_model|><|content_text|>Done.<|end_message|>";
        let weather = json!({"type": "object", "properties": {"city": {"type": "string"}}});
        let bodies = [
            (
                "/v1/chat/completions",
                "chatcmpl-",
                json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [
                    {"type": "function", "function": {"name": "get_weather", "parameters": weather}}]}),
            ),
            (
                "/v1/messages",
                "msg_",
                json!({"max_tokens": 256, "messages": [{"role": "user", "content": "Hi"}], "tools": [
                    {"name": "get_weather", "description": "weather", "input_schema": weather}]}),
            ),
            (
                "/v1/responses",
                "resp_",
                json!({"input": "Hi", "tools": [
                    {"type": "function", "name": "get_weather", "parameters": weather}]}),
            ),
        ];
        let lines = |state: &super::State| -> Vec<String> {
            state
                .shared
                .notes()
                .into_iter()
                .filter(|l| l.contains("named no function"))
                .collect()
        };
        for (path, prefix, body) in bodies {
            for stream in [false, true] {
                let ask = |script: &str, extra: Value| {
                    let (addr, state, _ended) = super::testserve::spawn(
                        Box::new(crate::ScriptedEngine::new(4096, script)),
                        templated(inkling),
                    );
                    let mut body = body.clone();
                    body["stream"] = json!(stream);
                    if let Value::Object(extra) = extra {
                        body.as_object_mut().expect("a body").extend(extra);
                    }
                    let (status, answer) = roundtrip(addr, "POST", path, &body.to_string());
                    assert_eq!(status, 200, "{path} stream {stream}: {answer}");
                    assert!(
                        !answer.contains("names no function"),
                        "{path} stream {stream}: {answer}"
                    );
                    (state, answer)
                };
                let (state, answer) = ask(prose, json!({}));
                assert!(
                    answer.contains("FILE: tallybook/budget.py"),
                    "{path} stream {stream}: the block is in the answer: {answer}"
                );
                let id: String = answer
                    .split_once(prefix)
                    .map(|(_, rest)| {
                        rest.chars()
                            .take_while(char::is_ascii_alphanumeric)
                            .collect()
                    })
                    .unwrap_or_else(|| panic!("{path} stream {stream}: no {prefix} id: {answer}"));
                let named = lines(&state);
                assert_eq!(named.len(), 1, "{path} stream {stream}: {named:#?}");
                assert!(
                    named[0].starts_with(&format!(
                        "bloomery-serve: request {prefix}{id} {path}: 1 reply block(s) opened like a tool call"
                    )),
                    "{path} stream {stream}: {}",
                    named[0]
                );
                let (state, _) = ask(clean, json!({}));
                assert_eq!(
                    lines(&state),
                    Vec::<String>::new(),
                    "{path} stream {stream}: clean"
                );
            }
        }
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::ScriptedEngine::new(4096, prose)),
            templated(inkling),
        );
        let body = json!({"messages": [{"role": "user", "content": "Hi"}], "tool_choice": "none",
            "tools": [{"type": "function", "function": {"name": "get_weather",
                "parameters": {"type": "object", "properties": {}}}}]});
        let (status, answer) = roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 200, "{answer}");
        assert_eq!(
            lines(&state),
            Vec::<String>::new(),
            "a request that reads no call"
        );
    }

    /// The official V4.1 encoding's prompts: DeepSeek's own encoder renders
    /// them (the fixture's `expected` text, generated by the recipe's
    /// `DeepseekV41Encoding`), and the official template renders the same
    /// text for the same request.
    ///
    /// A case the chat API cannot express is named in the fixture as such,
    /// and the test holds that its text is one the official encoding writes
    /// and ours does not.
    #[test]
    fn the_official_v41_template_renders_the_recipe_prompts() {
        /// The first byte at which two prompts differ, and the line each
        /// holds there.
        fn difference(expected: &str, got: &str) -> String {
            let at = expected
                .char_indices()
                .zip(got.chars())
                .find(|((_, a), b)| a != b)
                .map_or_else(|| expected.len().min(got.len()), |((at, _), _)| at);
            fn line(text: &str, at: usize) -> &str {
                let start = text[..at].rfind('\n').map_or(0, |at| at + 1);
                let end = text[at..].find('\n').map_or(text.len(), |i| at + i);
                &text[start..end]
            }
            format!(
                "first difference at byte {at}\n  expected: {}\n  got:      {}",
                line(expected, at),
                line(got, at)
            )
        }
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../tests/fixtures/v41-official/cases.json"))
                .expect("the fixture is JSON");
        let mut config = templated(crate::v41::TEMPLATE);
        config.chat_preparation = Some(crate::v41::prepare);
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), config);
        let mut not_expressible = Vec::new();
        for case in &cases {
            let name = case["name"].as_str().expect("a case has a name");
            let official = case["expected"].as_str().expect("a case has its text");
            // PIN(2026-12-08): a request with a JSON `response_format` ends its prompt with the tail
            // the template writes for no thinking, where the official encoding ends with the open
            // span. Derivation: a JSON reply is written where a no-thinking answer is
            // (docs/serving.md 11.4), and this template's no-thinking generation prompt is `</think>`
            // where its default one is `<think>`; everything before that tail is the official text.
            // FAIL-first: a server that keeps the template's own generation prompt for the document
            // renders the official text and the two `response-format` cases are red.
            let expected = if case["request"].get("response_format").is_some() {
                let head = official
                    .strip_suffix("<think>")
                    .unwrap_or_else(|| panic!("{name}: the official text ends in the open span"));
                format!("{head}</think>")
            } else {
                official.to_owned()
            };
            let expected = expected.as_str();
            let (status, answer) = applied(addr, &case["request"]);
            assert_eq!(status, 200, "{name}: {answer}");
            let prompt = applied_prompt(&answer);
            if case["expressible"].as_bool().unwrap_or(true) {
                assert_eq!(
                    prompt,
                    expected,
                    "{name}: {}",
                    difference(expected, &prompt)
                );
            } else {
                assert_ne!(
                    prompt, expected,
                    "{name}: the case is not expressible, and renders the official text"
                );
                not_expressible.push(name);
            }
        }
        assert_eq!(not_expressible, ["prefix-continuation"]);
    }

    /// An assistant message sent back: a call tag its content or reasoning holds is text in the
    /// prompt, and the tags the template writes around its `tool_calls` are the only ones there. The
    /// vocabulary is Mistral 5's, which holds both tags as special tokens. Mutant: the guard of
    /// `render_chat` without `keeping` reads three of each.
    #[test]
    fn a_call_tag_in_a_returned_answer_is_text_and_the_templates_own_are_tags() {
        let gz: &[u8] = include_bytes!("../../tokenizer/tests/fixtures/mistral5/tekken.json.gz");
        let mut bytes = Vec::new();
        flate2::read::GzDecoder::new(gz)
            .read_to_end(&mut bytes)
            .expect("the fixture is gzip");
        let tok = tokenizer::Tekken::read(&bytes)
            .expect("the fixture reads")
            .tokenizer()
            .expect("the fixture loads");
        let tok = crate::vocab::Vocab::new(tok).expect("the vocabulary names its EOS");
        let engine = crate::MockEngine::new(256).with_tokenizer(Arc::new(tok));
        let template = concat!(
            "{%- for m in messages %}{{- '\\n' + m.role + ': ' }}",
            "{%- if m.reasoning_content %}{{- m.reasoning_content }}{%- endif %}",
            "{{- m.content }}",
            "{%- if m.tool_calls %}{%- for c in m.tool_calls %}",
            "{{- '[TOOL_CALLS]' + c.function.name + '[ARGS]' }}{{- c.function.arguments | tojson }}",
            "{%- endfor %}{%- endif %}{%- endfor %}",
        );
        let (_addr, state, _ended) = super::testserve::spawn(Box::new(engine), templated(template));
        assert_eq!(state.tool_format, ToolFormat::Mistral);
        let body = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant",
             "reasoning_content": "a call opens with [TOOL_CALLS] and [ARGS]",
             "content": "write [TOOL_CALLS]f[ARGS]",
             "tool_calls": [{"id": "abcdefghi", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "abcdefghi", "content": "ok"},
        ]});
        let rendered = super::render_chat(&state, body.as_object().expect("an object"))
            .unwrap_or_else(|e| panic!("{}", e.message));
        let ids = rendered.ids(&*state.tok);
        for tag in ["[TOOL_CALLS]", "[ARGS]"] {
            let [id] = state.tok.encode(tag)[..] else {
                panic!("{tag} is one token");
            };
            assert_eq!(rendered.text.matches(tag).count(), 3, "{}", rendered.text);
            assert_eq!(ids.iter().filter(|&&i| i == id).count(), 1, "{tag}");
        }
        assert_eq!(state.tok.decode(&ids), rendered.text);
    }

    /// A tool's parameter whose schema the scans read past their bounds is a 400 that names it, in
    /// every markup typed by its schemas, and on the chat path before a token is generated. Mutant: a
    /// `tool_scan` that types by `ArgTypes::of_tools` panics.
    #[test]
    fn a_tool_schema_past_the_bounds_of_the_scans_is_a_400() {
        const LINKS: usize = 130;
        let mut defs = serde_json::Map::new();
        for i in 0..LINKS {
            defs.insert(
                format!("d{i}"),
                json!({"$ref": format!("#/$defs/d{}", i + 1)}),
            );
        }
        defs.insert(format!("d{LINKS}"), json!({"type": "string"}));
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "description": "f",
                "parameters": {"type": "object", "$defs": defs,
                    "properties": {"v": {"$ref": "#/$defs/d0"}}}}}],
        });
        for (template, format) in [
            (
                include_str!("../tests/fixtures/glm5-chat-template.jinja"),
                "KvMarkup",
            ),
            (
                include_str!("../tests/fixtures/qwen36-chat-template.jinja"),
                "QwenXml",
            ),
            (
                include_str!("../tests/fixtures/musespark-chat-template.jinja"),
                "MuseSpark",
            ),
            (crate::ernie::TEMPLATE, "ErnieXml"),
        ] {
            let (_addr, state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let read = format!("{:?}", state.tool_format);
            assert!(read.starts_with(format), "{read}, not {format}");
            let Err(e) = super::tool_scan(&state, body.as_object().expect("an object")) else {
                panic!("{format}: served");
            };
            assert_eq!(e.code, 400, "{format}: {}", e.message);
            assert_eq!(e.param.as_deref(), Some("tools"), "{format}");
            for part in ["tools[0].f.parameters.properties.v: ", "levels of $ref"] {
                assert!(e.message.contains(part), "{format}: {}", e.message);
            }
        }
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(8192)),
            templated(include_str!("../tests/fixtures/glm5-chat-template.jinja")),
        );
        let (status, answer) = roundtrip(addr, "POST", "/v1/chat/completions", &body.to_string());
        assert_eq!(status, 400, "{answer}");
        assert!(answer.contains("levels of $ref"), "{answer}");
    }

    /// The V4.1 preparation refuses a malformed tool call by name: a
    /// `tool_calls` that is not an array and a call whose `function` is not
    /// an object. The client gets a 400 that names the field, on the render
    /// path and on the chat path alike.
    #[test]
    fn the_v41_preparation_refuses_a_malformed_tool_call_by_name() {
        let mut config = templated(crate::v41::TEMPLATE);
        config.chat_preparation = Some(crate::v41::prepare);
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), config);
        let cases = [
            (
                json!({"messages": [{"role": "assistant", "tool_calls": [{"function": 1}]}]}),
                "messages[0].tool_calls[0].function",
            ),
            (
                json!({"messages": [{"role": "assistant", "tool_calls": {"function": {}}}]}),
                "messages[0].tool_calls",
            ),
        ];
        for (body, named) in cases {
            for path in ["/apply-template", "/v1/chat/completions"] {
                let (status, answer) = roundtrip(addr, "POST", path, &body.to_string());
                assert_eq!(status, 400, "{path}: {answer}");
                assert!(answer.contains(named), "{path}: {answer}");
            }
        }
    }

    /// The official V4.1 template refuses a role it does not encode, by
    /// name: the client gets a 400 that names the role, not a prompt that
    /// silently drops the message.
    #[test]
    fn the_v41_template_refuses_a_role_it_cannot_encode() {
        let mut config = templated(crate::v41::TEMPLATE);
        config.chat_preparation = Some(crate::v41::prepare);
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), config);
        let body = json!({"messages": [{"role": "critic", "content": "Tighten it."}]});
        for path in ["/apply-template", "/v1/chat/completions"] {
            let (status, answer) = roundtrip(addr, "POST", path, &body.to_string());
            assert_eq!(status, 400, "{path}: {answer}");
            assert!(
                answer.contains("unsupported message role: critic"),
                "{path}: {answer}"
            );
        }
    }

    /// A server with no request preparation renders a request that carries a
    /// tool choice and a response format as it did before the official
    /// encoding: the two reach no template, so the response format is not
    /// written and no tool call is forced. The tools themselves reach the
    /// template, which every family's does.
    #[test]
    fn a_server_without_a_preparation_ignores_the_tool_choice_and_the_response_format() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(crate::v41::TEMPLATE),
        );
        let body = json!({
            "messages": [{ "role": "user", "content": "Hi" }],
            "tools": [{
                "type": "function",
                "function": { "name": "f", "parameters": { "type": "object" } },
            }],
            "tool_choice": "required",
            "response_format": { "type": "json_object" },
        });
        let (status, answer) = applied(addr, &body);
        assert_eq!(status, 200, "{answer}");
        let prompt = applied_prompt(&answer);
        assert!(
            prompt.contains("### Available Tool Schemas"),
            "the tools reach the template: {prompt}"
        );
        assert!(
            !prompt.contains("## Response Format:"),
            "the response format is not written: {prompt}"
        );
        assert!(
            !prompt.ends_with("\n\n<｜DSML｜ calls>\n"),
            "no tool call is forced: {prompt}"
        );
    }

    /// The official V4.1 template teaches the spaced DSML markup, the one a
    /// V4.1 model writes: the block is ` calls`, the call is ` invoke` and the
    /// parameter is ` parameter`.
    #[test]
    fn the_official_v41_template_teaches_the_spaced_dsml_markup() {
        let parsed = ChatTemplate::parse(crate::v41::TEMPLATE).expect("the template parses");
        assert_eq!(
            crate::dsml::ToolFormat::of_chat_template(&parsed),
            crate::dsml::ToolFormat::Dsml(crate::dsml::Spelling::Spaced)
        );
    }

    /// Any `reasoning_effort` but `"none"` asks for reasoning: on V4.1's
    /// template, which renders no thinking until `enable_thinking` is set,
    /// `low`, `medium` and `high` open the span as the kwargs `true` does, `max`
    /// adds the template's maximum-effort header, an explicit kwargs
    /// `enable_thinking` wins either way, and `"none"` is the template's
    /// default. A template that thinks by default (Qwen3's) renders as it did.
    #[test]
    fn reasoning_effort_asks_for_thinking_on_a_template_that_is_off_by_default() {
        let prompt = |template: &str, extra: Value| {
            let (addr, _state, _ended) =
                super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(template));
            let mut body = json!({ "messages": [{ "role": "user", "content": "Hi" }] });
            body.as_object_mut()
                .expect("an object")
                .extend(extra.as_object().expect("an object").clone());
            let (status, answer) = applied(addr, &body);
            assert_eq!(status, 200, "{answer}");
            applied_prompt(&answer)
        };
        let v41 = include_str!("../tests/fixtures/v41-chat-template.jinja");
        let off = prompt(v41, json!({}));
        let on = prompt(
            v41,
            json!({ "chat_template_kwargs": { "enable_thinking": true } }),
        );
        assert!(
            off.ends_with("<｜Assistant｜></think>"),
            "off by default: {off}"
        );
        assert!(
            on.ends_with("<｜Assistant｜><think>"),
            "the switch opens the span: {on}"
        );
        for effort in ["low", "medium", "high"] {
            let got = prompt(v41, json!({ "reasoning_effort": effort }));
            assert_eq!(got, on, "{effort} is thinking at the default effort");
        }
        let max = prompt(v41, json!({ "reasoning_effort": "max" }));
        assert!(max.ends_with("<｜Assistant｜><think>"), "max thinks: {max}");
        assert!(
            max.contains("Reasoning Effort: Absolute maximum"),
            "max reaches the template: {max}"
        );
        assert_eq!(prompt(v41, json!({ "reasoning_effort": "none" })), off);
        for effort in ["high", "max"] {
            let got = prompt(
                v41,
                json!({
                    "reasoning_effort": effort,
                    "chat_template_kwargs": { "enable_thinking": false },
                }),
            );
            assert_eq!(got, off, "{effort}: the explicit switch wins");
        }
        let qwen3 = include_str!("../tests/fixtures/qwen3-chat-template.jinja");
        assert_eq!(
            prompt(qwen3, json!({ "reasoning_effort": "high" })),
            prompt(qwen3, json!({})),
            "a template that thinks by default is asked for nothing"
        );
    }

    /// A `reasoning_effort` outside OpenAI's set is a 400 naming the field, the
    /// value and the accepted ones, on every route that carries it (chat,
    /// `/apply-template`, the Responses API's `reasoning.effort`); every
    /// accepted word renders.
    #[test]
    fn reasoning_effort_outside_openais_set_is_a_named_400() {
        let v41 = include_str!("../tests/fixtures/v41-chat-template.jinja");
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(64)), templated(v41));
        let accepted = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        for effort in accepted {
            let (status, answer) = applied(
                addr,
                &json!({ "messages": [{ "role": "user", "content": "Hi" }], "reasoning_effort": effort }),
            );
            assert_eq!(status, 200, "{effort}: {answer}");
        }
        for effort in ["banana", "", "HIGH", "extreme"] {
            let chat = json!({ "messages": [{ "role": "user", "content": "Hi" }], "reasoning_effort": effort });
            for path in ["/v1/chat/completions", "/apply-template"] {
                let (status, answer) = roundtrip(addr, "POST", path, &chat.to_string());
                assert_eq!(status, 400, "{path} {effort:?}: {answer}");
                let message =
                    serde_json::from_str::<Value>(&answer).expect("JSON")["error"]["message"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                assert!(
                    message.contains("\"reasoning_effort\"")
                        && message.contains(&format!("{effort:?}"))
                        && message.contains(&accepted.join(", ")),
                    "{path} {effort:?}: {message}"
                );
            }
            let (status, answer) = roundtrip(
                addr,
                "POST",
                "/v1/responses",
                &json!({ "input": "Hi", "reasoning": { "effort": effort } }).to_string(),
            );
            assert_eq!(status, 400, "responses {effort:?}: {answer}");
            let message = serde_json::from_str::<Value>(&answer).expect("JSON")["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            assert!(message.contains("\"reasoning.effort\""), "{message}");
        }
    }

    /// `reasoning_effort: "none"` on GLM-5's template, which has no thinking
    /// switch (its generation prompt always opens `<think>`) and an effort
    /// header that takes `low` or `high`, is sent as `"low"`, the template's
    /// lowest effort: it renders as `"low"` does, a kwargs `reasoning_effort`
    /// beside it is replaced, and another effort reaches the template as it
    /// came. A kwargs `enable_thinking: false` is the same request
    /// ([`enable_thinking_false_is_the_low_effort_on_glm5`]).
    #[test]
    fn reasoning_effort_none_is_the_low_effort_on_glm5() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(include_str!("../tests/fixtures/glm5-chat-template.jinja")),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let header = |effort: &str| {
            format!(
                "[gMASK]<sop><|system|>Reasoning Effort: {effort}<|user|>Hi<|assistant|><think>"
            )
        };
        let (status, low) = applied(
            addr,
            &json!({ "messages": messages(), "reasoning_effort": "low" }),
        );
        assert_eq!(status, 200, "{low}");
        assert_eq!(applied_prompt(&low), header("Low"));
        for body in [
            json!({ "messages": messages(), "reasoning_effort": "none" }),
            json!({
                "messages": messages(),
                "reasoning_effort": "none",
                "chat_template_kwargs": { "reasoning_effort": "high" },
            }),
        ] {
            let (status, none) = applied(addr, &body);
            assert_eq!(status, 200, "{none}");
            // PIN(2026-10-10): user decision — a template that cannot turn thinking off gets "none" as its lowest effort, "low".
            assert_eq!(none, low, "none is the template's lowest effort: {body}");
        }
        let (status, high) = applied(
            addr,
            &json!({ "messages": messages(), "reasoning_effort": "high" }),
        );
        assert_eq!(status, 200, "{high}");
        assert_eq!(applied_prompt(&high), header("High"));
    }

    /// `reasoning_effort: "none"` on Hy4-flash's template, which has no thinking
    /// switch, refuses an effort word it does not know and takes `no_think` as
    /// its own word for no thinking ([`ThinkingOff::OffWord`]), is sent as
    /// `no_think`: it renders as `no_think` does (the span closed), and apart
    /// from `low`; a kwargs `reasoning_effort` beside it is replaced; the word
    /// itself is taken on the chat path and the Responses API alike; another
    /// word is still the 400 naming the field. FAIL-first: a probe that never
    /// reads the template's own word sends `"none"` as `"low"`, and the first
    /// assertion is red.
    #[test]
    fn reasoning_effort_none_is_the_templates_own_off_word_on_hy4() {
        let template = include_str!("../tests/fixtures/hy4-chat-template.jinja");
        assert_eq!(
            probe_thinking_off(&ChatTemplate::parse(template).expect("a template"))
                .expect("the probe renders"),
            ThinkingOff::OffWord("no_think")
        );
        let (addr, _state, _ended) =
            super::testserve::spawn(Box::new(crate::MockEngine::new(4096)), templated(template));
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let render = |body: &Value| {
            let (status, answer) = applied(addr, body);
            assert_eq!(status, 200, "{body}: {answer}");
            applied_prompt(&answer)
        };
        let off = render(&json!({ "messages": messages(), "reasoning_effort": "no_think" }));
        let low = render(&json!({ "messages": messages(), "reasoning_effort": "low" }));
        assert!(
            off.contains("reasoning_effort:no_think"),
            "the off word reaches the template: {off}"
        );
        assert_ne!(off, low, "no_think is not the low effort");
        for body in [
            json!({ "messages": messages(), "reasoning_effort": "none" }),
            json!({
                "messages": messages(),
                "reasoning_effort": "none",
                "chat_template_kwargs": { "reasoning_effort": "high" },
            }),
        ] {
            assert_eq!(
                render(&body),
                off,
                "none is the template's own off word: {body}"
            );
        }
        let (status, answer) = applied(
            addr,
            &json!({ "messages": messages(), "reasoning_effort": "think_less" }),
        );
        assert_eq!(status, 400, "{answer}");
        let (status, answer) = roundtrip(
            addr,
            "POST",
            "/v1/responses",
            &json!({ "input": "Hi", "reasoning": { "effort": "no_think" } }).to_string(),
        );
        assert_eq!(status, 200, "responses no_think: {answer}");
    }

    /// A 400 that `/apply-template` answers for a request whose
    /// `chat_template_kwargs.enable_thinking` and `reasoning_effort` disagree:
    /// the message names both fields, and `param` the object that holds the
    /// switch.
    fn assert_thinking_conflict(addr: SocketAddr, body: &Value) {
        let (status, answer) = applied(addr, body);
        assert_eq!(status, 400, "{body}: {answer}");
        let error = serde_json::from_str::<Value>(&answer).expect("JSON")["error"].clone();
        let message = error["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("enable_thinking") && message.contains("reasoning_effort"),
            "the 400 names both fields: {message}"
        );
        assert_eq!(error["param"], "chat_template_kwargs", "{answer}");
    }

    /// `chat_template_kwargs: {"enable_thinking": false}`, the llama-server
    /// way to ask for no thinking, is `reasoning_effort: "none"` on Hy4-flash's
    /// template, which has no thinking switch: it renders as the template's own
    /// off word does, beside the template's own word or `"none"` it agrees, and
    /// it erases a kwargs `reasoning_effort`; `true` is the template's default.
    /// A request whose switch and effort disagree (`false` with an effort that
    /// is not an off word, `true` with one) is a 400 naming both fields, on the
    /// chat path and the Responses API alike. FAIL-first: with the switch
    /// ignored, the first loop is red (the render is the default, thinking on).
    #[test]
    fn enable_thinking_false_is_the_off_word_on_hy4() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(4096)),
            templated(include_str!("../tests/fixtures/hy4-chat-template.jinja")),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let render = |body: &Value| {
            let (status, answer) = applied(addr, body);
            assert_eq!(status, 200, "{body}: {answer}");
            applied_prompt(&answer)
        };
        let off = render(&json!({ "messages": messages(), "reasoning_effort": "none" }));
        let unset = render(&json!({ "messages": messages() }));
        assert_ne!(off, unset, "the off word changes the prompt");
        let kw = |on: bool| json!({ "enable_thinking": on });
        for body in [
            json!({ "messages": messages(), "chat_template_kwargs": kw(false) }),
            json!({
                "messages": messages(),
                "chat_template_kwargs": kw(false),
                "reasoning_effort": "none",
            }),
            json!({
                "messages": messages(),
                "chat_template_kwargs": kw(false),
                "reasoning_effort": "no_think",
            }),
            json!({
                "messages": messages(),
                "chat_template_kwargs": { "enable_thinking": false, "reasoning_effort": "high" },
            }),
        ] {
            assert_eq!(
                render(&body),
                off,
                "enable_thinking false is no thinking: {body}"
            );
        }
        assert_eq!(
            render(&json!({ "messages": messages(), "chat_template_kwargs": kw(true) })),
            unset,
            "true is the template's default"
        );
        assert_eq!(
            render(&json!({
                "messages": messages(),
                "chat_template_kwargs": kw(true),
                "reasoning_effort": "high",
            })),
            render(&json!({ "messages": messages(), "reasoning_effort": "high" })),
            "true beside an effort leaves the effort"
        );
        for (on, effort) in [
            (false, "high"),
            (false, "low"),
            (true, "none"),
            (true, "no_think"),
        ] {
            assert_thinking_conflict(
                addr,
                &json!({
                    "messages": messages(),
                    "chat_template_kwargs": kw(on),
                    "reasoning_effort": effort,
                }),
            );
        }
        let (status, answer) = roundtrip(
            addr,
            "POST",
            "/v1/responses",
            &json!({
                "input": "Hi",
                "chat_template_kwargs": kw(false),
                "reasoning": { "effort": "high" },
            })
            .to_string(),
        );
        assert_eq!(status, 400, "responses: {answer}");
        assert!(answer.contains("enable_thinking"), "{answer}");
        let (status, answer) = roundtrip(
            addr,
            "POST",
            "/v1/responses",
            &json!({ "input": "Hi", "chat_template_kwargs": kw(false) }).to_string(),
        );
        assert_eq!(status, 200, "responses: {answer}");
    }

    /// `chat_template_kwargs: {"enable_thinking": false}` is `reasoning_effort:
    /// "none"` on GLM-5's template too ([`ThinkingOff::LowEffort`]): it renders
    /// as `"low"` does, and `"none"` beside it agrees. A switch and an effort
    /// that disagree (`false` with `"high"` or `"low"`, `true` with `"none"`)
    /// are a 400 naming both fields; `true` is the template's default header.
    /// FAIL-first: with the switch ignored, the render is the default header
    /// and the first loop is red.
    #[test]
    fn enable_thinking_false_is_the_low_effort_on_glm5() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            templated(include_str!("../tests/fixtures/glm5-chat-template.jinja")),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let header = |effort: &str| {
            format!(
                "[gMASK]<sop><|system|>Reasoning Effort: {effort}<|user|>Hi<|assistant|><think>"
            )
        };
        let render = |body: &Value| {
            let (status, answer) = applied(addr, body);
            assert_eq!(status, 200, "{body}: {answer}");
            applied_prompt(&answer)
        };
        let kw = |on: bool| json!({ "enable_thinking": on });
        for body in [
            json!({ "messages": messages(), "chat_template_kwargs": kw(false) }),
            json!({
                "messages": messages(),
                "chat_template_kwargs": kw(false),
                "reasoning_effort": "none",
            }),
            json!({
                "messages": messages(),
                "chat_template_kwargs": { "enable_thinking": false, "reasoning_effort": "high" },
            }),
        ] {
            // PIN(2026-11-19): lead decision — a kwargs `enable_thinking: false` is the request for no thinking, "low" here; it left the header at "Max" before.
            assert_eq!(
                render(&body),
                header("Low"),
                "enable_thinking false is the lowest effort: {body}"
            );
        }
        assert_eq!(
            render(&json!({ "messages": messages(), "chat_template_kwargs": kw(true) })),
            header("Max"),
            "true is the template's default header"
        );
        for (on, effort) in [(false, "high"), (false, "low"), (true, "none")] {
            assert_thinking_conflict(
                addr,
                &json!({
                    "messages": messages(),
                    "chat_template_kwargs": kw(on),
                    "reasoning_effort": effort,
                }),
            );
        }
    }

    /// `chat_template_kwargs.enable_thinking` as a string is a 400 naming it,
    /// llama-server's refusal for a quoted bool; a bool reaches the template
    /// as today.
    #[test]
    fn a_string_enable_thinking_kwarg_is_refused_by_name() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let messages = || json!([{ "role": "user", "content": "Hi" }]);
        let (status, body) = applied(
            addr,
            &json!({
                "messages": messages(),
                "chat_template_kwargs": { "enable_thinking": "false" },
            }),
        );
        assert_eq!(status, 400, "{body}");
        assert!(
            body.contains("enable_thinking"),
            "the 400 names the field: {body}"
        );
        for on in [true, false] {
            let (status, body) = applied(
                addr,
                &json!({ "messages": messages(), "chat_template_kwargs": { "enable_thinking": on } }),
            );
            assert_eq!(status, 200, "{body}");
        }
    }

    /// With thinking off the whole output is `content`: the template closed
    /// the span in the prompt (`reasoning_effort: "none"`), so the output
    /// parser starts outside it and the think budget holds nothing. The same
    /// request without it opens the span, and the whole output is
    /// `reasoning_content`. The mock's output after the prompt's closed span
    /// is the newlines that end it, echoed, which Qwen3.8's markup drops from
    /// the start of the content as llama.cpp's parser does: no field takes them.
    #[test]
    fn thinking_off_puts_the_whole_output_in_content() {
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(4096)),
            templated(include_str!("../tests/fixtures/qwen38-chat-template.jinja")),
        );
        let message = |effort: &str| {
            let body = format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}],\
                 \"temperature\":0,\"max_tokens\":4,\"reasoning_budget\":2{effort}}}"
            );
            let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", &body);
            assert_eq!(status, 200, "{text}");
            serde_json::from_str::<Value>(&text).expect("JSON")["choices"][0]["message"].clone()
        };
        let on = message("");
        assert!(
            on["reasoning_content"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "thinking on: the output is reasoning: {on}"
        );
        assert_eq!(
            on["content"].as_str(),
            Some(""),
            "thinking on: no content: {on}"
        );
        let off = message(",\"reasoning_effort\":\"none\"");
        assert!(
            off.get("reasoning_content").is_none(),
            "thinking off: no reasoning: {off}"
        );
        assert_eq!(
            off["content"].as_str(),
            Some(""),
            "thinking off: the output is content, its opening newlines dropped: {off}"
        );
    }

    /// Solar-Open2's template on `engine`, served on `tags` when a seat names
    /// them ([`Server::with_think_tags`]) and on the default `<think>` tags
    /// otherwise.
    fn solar_template_server(
        engine: Box<dyn crate::Engine>,
        tags: Option<ThinkTags>,
    ) -> SocketAddr {
        let config = templated(include_str!("../tests/fixtures/solar-chat-template.jinja"));
        let mut server = Server::bind("127.0.0.1:0", engine, config).expect("bind");
        if let Some(tags) = tags {
            server = server.with_think_tags(tags);
        }
        server.spawn().expect("spawn")
    }

    /// The `message` of a chat answer to `body` on `addr`.
    fn chat_message(addr: SocketAddr, body: &str) -> Value {
        let (status, text) = roundtrip(addr, "POST", "/v1/chat/completions", body);
        assert_eq!(status, 200, "{text}");
        serde_json::from_str::<Value>(&text).expect("JSON")["choices"][0]["message"].clone()
    }

    /// The split reads the tags a seat names ([`Server::with_think_tags`]).
    /// Solar-Open2's template ends its generation prompt with `<|think:start|>`,
    /// so the output starts inside the span and `<|think:end|>` ends it. A
    /// server on the default `<think>` tags reads that prompt as one that leaves
    /// the span to the model, and the whole output is content. With
    /// `reasoning_effort: "low"` the prompt closes the span itself and nothing is
    /// split, on either tags.
    #[test]
    fn a_seat_names_the_think_tags_the_split_reads() {
        let message = |tags: Option<ThinkTags>, effort: &str| {
            let engine = crate::ScriptedEngine::new(4096, "Add.<|think:end|>Four.");
            let addr = solar_template_server(Box::new(engine), tags);
            chat_message(
                addr,
                &format!(
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":\"2+2?\"}}],\
                     \"temperature\":0,\"max_tokens\":64{effort}}}"
                ),
            )
        };
        let solar = message(Some(ThinkTags::SOLAR), "");
        assert_eq!(solar["reasoning_content"], "Add.", "{solar}");
        assert_eq!(solar["content"], "Four.", "{solar}");
        let default = message(None, "");
        assert!(default.get("reasoning_content").is_none(), "{default}");
        assert_eq!(default["content"], "Add.<|think:end|>Four.", "{default}");
        let off = message(Some(ThinkTags::SOLAR), ",\"reasoning_effort\":\"none\"");
        assert!(off.get("reasoning_content").is_none(), "{off}");
        assert_eq!(off["content"], "Add.<|think:end|>Four.", "{off}");
    }

    /// A server reads its vocabulary for the strings and values of its own format's calls as
    /// it starts: a request with tools builds no table and reads no state of one.
    /// Mutant: `Server::bind_listener` with no [`constrain::Vocab::read_for`].
    #[test]
    fn a_servers_start_reads_the_tables_its_calls_need() {
        let tools = json!([{"type": "function", "function": {"name": "find", "parameters": {
            "type": "object", "properties": {
                "path": {"type": "string"}, "limit": {"type": "integer"}, "any": {},
                "all": {"type": "array", "items": {"type": "string"}}}}}}]);
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools});
        let mut tagged = 0;
        for (name, template) in FIXTURE_TEMPLATES {
            let engine = Box::new(crate::MockEngine::new(64));
            let server = Server::bind("127.0.0.1:0", engine, templated(template)).expect("bind");
            let state = &server.state;
            let built = state.vocab.built();
            let plan = super::chat_plan(state, body.as_object().expect("a body"), None);
            let held = plan.is_ok_and(|plan| plan.p.constraint.is_some());
            assert_eq!(state.vocab.built(), built, "{name}");
            // The plain string's body is every server's.
            tagged += usize::from(held && built.0 > 1);
        }
        assert!(
            tagged > 4,
            "{tagged} templates whose calls have tags to keep clear of"
        );
    }

    /// Kimi K3's template (the checked-in header table's) on `engine`, served on the tags its
    /// description names: the think span and the response section.
    fn k3_server(engine: Box<dyn crate::Engine>) -> SocketAddr {
        const HEADER: &str = include_str!("../../model/tests/kimi_k3_hdr.kv.json");
        let header: Value = serde_json::from_str(HEADER).expect("the header table is JSON");
        let template = header["tokenizer.chat_template"]
            .as_str()
            .expect("the header table holds the chat template");
        let tags = ThinkTags {
            open: "<|open|>think<|sep|>",
            close: "<|close|>think<|sep|>",
            response: Some(crate::reasoning::ResponseTags {
                open: "<|open|>response<|sep|>",
                close: "<|close|>response<|sep|>",
            }),
        };
        let server = Server::bind("127.0.0.1:0", engine, templated(template))
            .expect("bind")
            .with_think_tags(tags);
        server.spawn().expect("spawn")
    }

    /// The reply Kimi K3 writes on a thinking prompt: the think text, the span's close, the
    /// response's open, the answer and the response's close.
    const K3_REPLY: &str = "Respond only.<|close|>think<|sep|><|open|>response<|sep|>서울입니다.<|close|>response<|sep|>";

    /// Kimi K3's reply splits at its sections: the think text is `reasoning_content`, the
    /// response's text is `content`, and none of the section markup is in either, in one answer
    /// and as stream deltas alike. With thinking off the template opens the response itself,
    /// so the reply has no reasoning and its close tag is still not content; `reasoning_format`
    /// `none` serves the raw text.
    #[test]
    fn kimi_k3_sections_split_into_reasoning_and_content() {
        let ask = |extra: &str, reply: &str| {
            let addr = k3_server(Box::new(crate::ScriptedEngine::new(4096, reply)));
            chat_message(
                addr,
                &format!(
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":\"수도?\"}}],\
                     \"temperature\":0,\"max_tokens\":200{extra}}}"
                ),
            )
        };
        let m = ask("", K3_REPLY);
        assert_eq!(m["reasoning_content"], "Respond only.", "{m}");
        assert_eq!(m["content"], "서울입니다.", "{m}");
        let off = ask(
            ",\"chat_template_kwargs\":{\"enable_thinking\":false}",
            "서울입니다.<|close|>response<|sep|>",
        );
        assert!(off.get("reasoning_content").is_none(), "{off}");
        assert_eq!(off["content"], "서울입니다.", "{off}");
        let raw = ask(",\"reasoning_format\":\"none\"", K3_REPLY);
        assert!(raw.get("reasoning_content").is_none(), "{raw}");
        assert_eq!(raw["content"], K3_REPLY, "{raw}");

        let addr = k3_server(Box::new(crate::ScriptedEngine::new(4096, K3_REPLY)));
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"수도?"}],"temperature":0,
                "max_tokens":200,"stream":true}"#,
        );
        assert_eq!(status, 200, "{text}");
        let (mut reasoning, mut content) = (String::new(), String::new());
        for line in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let d = &v["choices"][0]["delta"];
            reasoning.push_str(d["reasoning_content"].as_str().unwrap_or_default());
            content.push_str(d["content"].as_str().unwrap_or_default());
        }
        assert_eq!(reasoning, "Respond only.", "{text}");
        assert_eq!(content, "서울입니다.", "{text}");
    }

    /// A history turn with `reasoning_content` renders through K3's template as one think span
    /// and one response section, the server adding no span of its own; the generation prompt
    /// opens the think span, and with thinking off the response.
    #[test]
    fn kimi_k3_history_reasoning_renders_one_span() {
        let addr = k3_server(Box::new(crate::MockEngine::new(64)));
        let body = |extra: Value| {
            let mut b = json!({ "messages": [
                { "role": "user", "content": "수도?" },
                { "role": "assistant", "content": "서울.", "reasoning_content": "생각." },
                { "role": "user", "content": "인구?" },
            ]});
            b.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            b
        };
        let (status, answer) = applied(addr, &body(json!({})));
        assert_eq!(status, 200, "{answer}");
        let prompt = applied_prompt(&answer);
        assert_eq!(
            prompt.matches("<|open|>think<|sep|>").count(),
            2,
            "{prompt}"
        );
        assert!(
            prompt.contains(
                "<|open|>think<|sep|>생각.<|close|>think<|sep|><|open|>response<|sep|>서울.\
                 <|close|>response<|sep|>"
            ),
            "{prompt}"
        );
        assert!(prompt.ends_with("<|open|>think<|sep|>"), "{prompt}");
        let (status, answer) = applied(
            addr,
            &body(json!({ "chat_template_kwargs": { "enable_thinking": false } })),
        );
        assert_eq!(status, 200, "{answer}");
        let prompt = applied_prompt(&answer);
        assert!(prompt.ends_with("<|open|>response<|sep|>"), "{prompt}");
        assert_eq!(
            prompt.matches("<|open|>think<|sep|>").count(),
            0,
            "{prompt}"
        );
    }

    /// A structured-output request on a prompt that left the span open has it
    /// closed first, with the seat's close: on Solar-Open2's tags the
    /// generation opens with `<|think:end|>`, so the document is the content
    /// and nothing is reasoning. A close on the default tags would stay inside
    /// the seat's span and the document would be reasoning.
    #[test]
    fn a_seats_close_precedes_a_structured_output_program() {
        let addr = solar_template_server(
            Box::new(crate::MockEngine::new(4096)),
            Some(ThinkTags::SOLAR),
        );
        let m = chat_message(
            addr,
            r#"{"messages":[{"role":"user","content":"ok?"}],"max_tokens":64,
                "reasoning_loop":true, "response_format":{"type":"json_schema",
                "json_schema":{"name":"r","schema":{"type":"boolean"}}}}"#,
        );
        let content = m["content"].as_str().unwrap_or_default().trim();
        assert!(["true", "false"].contains(&content), "{m}");
        assert_eq!(
            m["reasoning_content"].as_str().unwrap_or_default(),
            "",
            "{m}"
        );
    }

    /// The think budget runs on the seat's tags. A script that never closes
    /// its span, `reasoning_budget` 4: the first four ids are the reasoning
    /// and `<|think:end|>` is forced after them — the scripted engine's
    /// script stands where it stood, its next ids the forced close holds none
    /// of, so the content resumes there. A script that closes the span
    /// itself inside a budget it does not spend: the tracker reads the seat's
    /// close, retires, and forces nothing.
    #[test]
    fn a_seats_tags_close_and_retire_the_reasoning_budget() {
        // Digits first: no id of the script spells a byte of the forced
        // close's own text, which the engine would otherwise take for the
        // script's next one.
        const SCRIPT: &str = "0123456789abcdefghijklmnopqrstuvwxyz";
        let budgeted = |script: &str, budget: usize| {
            let addr = solar_template_server(
                Box::new(crate::ScriptedEngine::new(4096, script)),
                Some(ThinkTags::SOLAR),
            );
            chat_message(
                addr,
                &format!(
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":\"q\"}}],\
                     \"temperature\":0,\"max_tokens\":64,\"reasoning_budget\":{budget}}}"
                ),
            )
        };
        let capped = budgeted(SCRIPT, 4);
        assert_eq!(capped["reasoning_content"], "0123", "{capped}");
        assert_eq!(capped["content"], SCRIPT[4..], "{capped}");
        let closed = format!("ab{}{}", ThinkTags::SOLAR.close, &SCRIPT[..24]);
        let natural = budgeted(&closed, 20);
        assert_eq!(natural["reasoning_content"], "ab", "{natural}");
        assert_eq!(natural["content"], SCRIPT[..24], "{natural}");
    }

    /// The loop guard (`reasoning_loop`) on every route that generates: a
    /// script that repeats `abc` in the span ends at its 259th id, the run of
    /// period 3 at 256, with the guard's reason; unguarded, or with thinking
    /// off (the prompt closed the span, so the cycle is content), it runs to
    /// its end. A guard that is not a boolean is a 400 naming it.
    #[test]
    fn the_loop_guard_ends_a_repeating_span_with_its_reason() {
        let script = "abc".repeat(200);
        let (addr, _state, _ended) = super::testserve::spawn(
            Box::new(crate::ScriptedEngine::new(4096, &script)),
            templated(include_str!("../tests/fixtures/qwen38-chat-template.jinja")),
        );
        let post = |path: &str, mut body: Value, guard: Value| {
            body["reasoning_loop"] = guard;
            let (status, text) = roundtrip(addr, "POST", path, &body.to_string());
            (status, serde_json::from_str::<Value>(&text).expect("JSON"))
        };
        let chat = |guard: bool, effort: &str| {
            let body = json!({"messages": [{"role": "user", "content": "q"}],
                "max_tokens": 1024, "reasoning_effort": effort});
            let (status, v) = post("/v1/chat/completions", body, json!(guard));
            assert_eq!(status, 200, "{v}");
            v["choices"][0].clone()
        };
        let looped = chat(true, "high");
        assert_eq!(looped["finish_reason"], "reasoning_loop", "{looped}");
        assert_eq!(looped["message"]["reasoning_content"], script[..259]);
        let free = chat(false, "high");
        assert_eq!(free["finish_reason"], "stop", "{free}");
        assert_eq!(free["message"]["reasoning_content"], script);
        let off = chat(true, "none");
        assert_eq!(off["finish_reason"], "stop", "{off}");
        assert_eq!(off["message"]["content"], script);
        let (_, r) = post(
            "/v1/responses",
            json!({"input": "q", "max_output_tokens": 1024}),
            json!(true),
        );
        assert_eq!(r["status"], "incomplete", "{r}");
        assert_eq!(r["incomplete_details"]["reason"], "reasoning_loop", "{r}");
        let (_, m) = post(
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": "q"}], "max_tokens": 1024}),
            json!(true),
        );
        assert_eq!(m["stop_reason"], "reasoning_loop", "{m}");
        let (_, c) = post(
            "/completion",
            json!({"prompt": "q<think>", "n_predict": 1024}),
            json!(true),
        );
        assert_eq!(c["stop_type"], "reasoning_loop", "{c}");
        assert_eq!(c["tokens_predicted"], 259, "{c}");
        let (status, e) = post(
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "q"}]}),
            json!(1),
        );
        assert_eq!(status, 400, "{e}");
        assert_eq!(e["error"]["param"], "reasoning_loop", "{e}");
    }

    /// The media part's refusals are the request's 400 with the error's own text, about the
    /// field that carried the media. An empty span is the model's 500, about no field. A
    /// numbered placeholder whose ids are not its image's position is the request's 400, with
    /// the other pairing faults.
    #[test]
    fn an_empty_span_is_500_and_a_wrong_image_number_is_400() {
        let empty = media_error(&MediaError::Expand(ExpandError::EmptySpan(0)), "messages");
        assert_eq!(
            (empty.code, empty.kind, empty.message.as_str()),
            (500, "server_error", "image 0 has an empty span")
        );
        assert_eq!(empty.param, None);
        let number = media_error(&MediaError::ImageNumber { index: 2 }, "messages");
        assert_eq!((number.code, number.kind), (400, "invalid_request_error"));
        assert_eq!(number.param.as_deref(), Some("messages"));
        assert_eq!(
            number.message,
            MediaError::ImageNumber { index: 2 }.to_string()
        );
        for e in [
            MediaError::Expand(ExpandError::PlaceholderCount {
                placeholders: 1,
                images: 0,
            }),
            MediaError::ImageLast,
        ] {
            let got = media_error(&e, "messages");
            assert_eq!((got.code, got.kind), (400, "invalid_request_error"));
            assert_eq!(got.message, e.to_string());
        }
    }

    /// The mock engine behind a media model (a model that numbers its images,
    /// [`crate::media::NumberedMedia`], or one that takes clips,
    /// [`crate::media::ClipMedia`]); only the render is asked of it.
    struct MediaEngine(crate::MockEngine, crate::media::SharedMediaModel);

    impl Engine for MediaEngine {
        fn tokenizer(&self) -> Arc<dyn crate::engine::Tokenizer> {
            self.0.tokenizer()
        }

        fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
            Some(Arc::clone(&self.1))
        }

        fn prefill(&mut self, ids: &[u32]) -> Result<(), crate::engine::EngineError> {
            self.0.prefill(ids)
        }

        fn next(
            &mut self,
            last: u32,
            logits_out: Option<&mut [f32]>,
        ) -> Result<u32, crate::engine::EngineError> {
            self.0.next(last, logits_out)
        }

        fn reset(&mut self) -> Result<(), crate::engine::EngineError> {
            self.0.reset()
        }

        fn ctx_max(&self) -> usize {
            self.0.ctx_max()
        }

        fn describe(&self) -> String {
            self.0.describe()
        }
    }

    /// One counter runs through the whole request: a model that numbers its images gets image 0 in
    /// the first user message and image 1 in the second, and the images are handed on in that
    /// order [FAIL-first: a count that restarts at each message renders both as 0].
    #[test]
    fn images_are_numbered_across_the_messages_of_a_request() {
        let (_addr, state, _ended) = super::testserve::spawn(
            Box::new(MediaEngine(
                crate::MockEngine::new(64),
                Arc::new(crate::media::NumberedMedia),
            )),
            super::testserve::mock_config(),
        );
        let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        let body = json!({"messages": [
            {"role": "user", "content": [image("data:a")]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "and"}, image("data:b")]},
        ]});
        let Value::Object(body) = body else {
            unreachable!("an object literal")
        };
        let rendered =
            super::render_chat(&state, &body).unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(
            rendered.text,
            "<user>\n<image_id>0</image_id><image><unk>\
             <assistant>\nok\
             <user>\nand\n<image_id>1</image_id><image><unk>\
             <assistant>\n"
        );
        let urls: Vec<&str> = rendered
            .media
            .iter()
            .filter_map(|m| match m {
                super::Medium::Image(url) => Some(url.as_str()),
                super::Medium::Video(_) => None,
            })
            .collect();
        assert_eq!(urls, ["data:a", "data:b"]);
    }

    /// A template that renders each part as a block of its own (Inkling 2's) over an engine whose
    /// image input is such blocks too (Inkling 2 Mini's own, `vision::arch::inkling2v::Media`):
    /// an image part and a text part reach the template as the list sent, it writes each its
    /// block and the image's from the part's type alone, and the media follow their parts' order;
    /// `/apply-template` answers the same render. [FAIL-first: a server that joins such a model's
    /// parts into one text writes the placeholder inside a text block.]
    #[test]
    fn a_blocks_model_hands_its_template_the_parts_as_sent() {
        use vision::arch::inkling2v::{Media, SizeRule, TokenLimits};
        use vision::preprocess::ChannelStats;

        let spawn = || {
            let media = Arc::new(Media::new(
                SizeRule::new(20, 2, TokenLimits::new(1, 4096).expect("limits")).expect("rule"),
                ChannelStats::HALF,
            ));
            super::testserve::spawn(
                Box::new(MediaEngine(crate::MockEngine::new(64), media)),
                templated(include_str!(
                    "../tests/fixtures/inkling2-mini-chat-template.jinja"
                )),
            )
        };
        let url = "data:image/png;base64,iVBORw0KGgo=";
        let ask = "Describe the image in one sentence and quote any text you see.";
        let Value::Object(body) = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": ask},
        ]}]}) else {
            unreachable!("an object literal")
        };
        let (_addr, state, _ended) = spawn();
        let rendered =
            super::render_chat(&state, &body).unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(
            rendered.text,
            format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
                 <|message_user|><|content_image|><|unused_200054|><|end_message|>\
                 <|message_user|><|content_text|>{ask}<|end_message|>"
            )
        );
        let urls: Vec<&str> = rendered
            .media
            .iter()
            .filter_map(|m| match m {
                super::Medium::Image(url) => Some(url.as_str()),
                super::Medium::Video(_) => None,
            })
            .collect();
        assert_eq!(urls, [url]);
        let (addr, _state, _ended) = spawn();
        let (status, answer) = roundtrip(
            addr,
            "POST",
            "/apply-template",
            &Value::Object(body).to_string(),
        );
        assert_eq!(status, 200, "{answer}");
        assert_eq!(applied_prompt(&answer), rendered.text);
    }

    /// A server over `engine` whose video is `video`: the address, state and end channel.
    fn spawn_video(
        engine: Box<dyn Engine>,
        video: crate::video::VideoSupport,
    ) -> (
        SocketAddr,
        Arc<super::State>,
        std::sync::mpsc::Receiver<End>,
    ) {
        let server = super::Server::bind("127.0.0.1:0", engine, super::testserve::mock_config())
            .expect("bind")
            .with_video(video);
        let addr = server.local_addr().expect("addr");
        let (state, ended) = server.start().expect("start");
        (addr, state, ended)
    }

    fn clip_engine(ctx: usize) -> Box<dyn Engine> {
        Box::new(MediaEngine(
            crate::MockEngine::new(ctx),
            Arc::new(crate::media::ClipMedia),
        ))
    }

    /// `/props` names `modalities.video` only when a decoder and a video rule are both there: a
    /// server whose ffmpeg is absent says false whatever its model takes, and so does a model
    /// with no rule or none at all, while `vision` keeps its own meaning.
    #[test]
    fn props_names_video_only_when_a_decoder_and_a_rule_are_both_there() {
        use crate::video::{MockClips, VideoSupport};
        let mock = MockClips::new();
        let numbered: Box<dyn Engine> = Box::new(MediaEngine(
            crate::MockEngine::new(64),
            Arc::new(crate::media::NumberedMedia),
        ));
        let cases: [(Box<dyn Engine>, VideoSupport, [bool; 2]); 4] = [
            (clip_engine(64), mock.support(1), [true, true]),
            (
                clip_engine(64),
                VideoSupport::absent("not found"),
                [true, false],
            ),
            (numbered, mock.support(1), [true, false]),
            (
                Box::new(crate::MockEngine::new(64)),
                mock.support(1),
                [false, false],
            ),
        ];
        for (engine, video, [vision, takes]) in cases {
            let (addr, _state, _ended) = spawn_video(engine, video);
            let (status, body) = super::testserve::roundtrip(addr, "GET", "/props", &[], "");
            assert_eq!(status, 200, "{body}");
            let props: Value = serde_json::from_str(&body).expect("JSON");
            assert_eq!(
                props["modalities"],
                json!({"vision": vision, "audio": false, "video": takes}),
                "{body}"
            );
        }
    }

    /// A load whose engine runs no prompt with an image ([`Engine::media_refusal`]) answers an
    /// image request 501 with the engine's own words, behind a swap engine too, says it takes no
    /// image, and goes on serving text. Mutants: a chat whose image reaches the engine (whose
    /// refusal ends the server, so the text after it is a 503), and a swap engine that leaves
    /// `media_refusal` to the trait's default.
    #[test]
    fn a_load_that_runs_no_image_prompt_says_so_and_serves_on() {
        struct Stepped(MediaEngine);
        impl Engine for Stepped {
            fn tokenizer(&self) -> Arc<dyn crate::engine::Tokenizer> {
                self.0.tokenizer()
            }
            fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
                self.0.media_model()
            }
            fn media_refusal(&self) -> Option<String> {
                Some("this load steps its prompt".to_owned())
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), crate::engine::EngineError> {
                self.0.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                logits_out: Option<&mut [f32]>,
            ) -> Result<u32, crate::engine::EngineError> {
                self.0.next(last, logits_out)
            }
            fn reset(&mut self) -> Result<(), crate::engine::EngineError> {
                self.0.reset()
            }
            fn ctx_max(&self) -> usize {
                self.0.ctx_max()
            }
            fn describe(&self) -> String {
                self.0.describe()
            }
        }
        let stepped = || {
            Box::new(Stepped(MediaEngine(
                crate::MockEngine::new(256),
                Arc::new(crate::media::ClipMedia),
            )))
        };
        let swapped = crate::SwapEngine::new(stepped(), 2, crate::Park::Ids).expect("one slot");
        let engines: [Box<dyn Engine>; 2] = [stepped(), Box::new(swapped)];
        for engine in engines {
            let (addr, _state, _ended) =
                super::testserve::spawn(engine, super::testserve::mock_config());
            let post = |body: &Value| {
                super::testserve::roundtrip(
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    &[],
                    &body.to_string(),
                )
            };
            let image = json!({"max_tokens": 2, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "what is it"},
            ]}]});
            let (status, body) = post(&image);
            assert_eq!(status, 501, "{body}");
            let said: Value = serde_json::from_str(&body).expect("JSON");
            assert_eq!(said["error"]["type"], "not_supported_error");
            assert_eq!(
                said["error"]["message"],
                "This server does not support an image in a prompt: this load steps its prompt"
            );
            let text = json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
            let (status, body) = post(&text);
            assert_eq!(status, 200, "{body}");
            let (_, body) = super::testserve::roundtrip(addr, "GET", "/props", &[], "");
            let props: Value = serde_json::from_str(&body).expect("JSON");
            assert_eq!(props["modalities"]["vision"], false, "{body}");
        }
    }

    /// A chat's clip is probed and planned under the context its request's text leaves, before
    /// the template renders: the group count follows the budget, the text holds a placeholder per
    /// group, and `/apply-template` returns that text without decoding a frame.
    #[test]
    fn a_chat_clip_is_planned_under_the_context_its_text_leaves() {
        use crate::video::{MockClips, PROMPT_FRAME_TOKENS};
        let mock = MockClips::new();
        let said = crate::MockEngine::new(8).tokenizer().encode("hi").len();
        assert!(
            said >= 2,
            "the text must cost context for the budget to show it"
        );
        let clip = json!({"type": "input_video", "input_video": {
            "data": crate::media::encode_base64(b"30 10/1 4x2"), "format": "mp4"
        }});
        let body = |ctx_text: &str| {
            let Value::Object(b) = json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": ctx_text}, clip.clone()
            ]}]}) else {
                unreachable!("an object literal")
            };
            b
        };
        // Room for the whole clip (three groups of two tokens), then for four tokens, then none.
        for (room, markers) in [(40, 3), (4, 2)] {
            let (_addr, state, _ended) = spawn_video(
                clip_engine(PROMPT_FRAME_TOKENS + said + room),
                mock.support(2),
            );
            let rendered =
                super::render_chat(&state, &body("hi")).unwrap_or_else(|e| panic!("{}", e.message));
            assert_eq!(rendered.text.matches("<vid>").count(), markers, "{room}");
            assert!(
                rendered.text.starts_with("<user>\nhi\n["),
                "{}",
                rendered.text
            );
        }
        let (_addr, state, _ended) =
            spawn_video(clip_engine(PROMPT_FRAME_TOKENS + said + 1), mock.support(2));
        let refused = super::render_chat(&state, &body("hi"))
            .err()
            .expect("no room");
        assert_eq!(refused.code, 400);
        assert!(
            refused.message.starts_with("video: "),
            "{}",
            refused.message
        );
        // `/apply-template` renders the placeholders and decodes nothing.
        let (addr, _state, _ended) = spawn_video(
            clip_engine(PROMPT_FRAME_TOKENS + said + 40),
            mock.support(2),
        );
        let request = Value::Object(body("hi")).to_string();
        let (status, text) =
            super::testserve::roundtrip(addr, "POST", "/apply-template", &[], &request);
        assert_eq!(status, 200, "{text}");
        let prompt: Value = serde_json::from_str(&text).expect("JSON");
        assert_eq!(
            prompt["prompt"],
            "<user>\nhi\n[<vid>,<vid>,<vid>]<assistant>\n"
        );
        assert!(mock.calls.lock().unwrap().is_empty());
    }

    /// Where ffmpeg is absent a chat clip is the request's 400 with the named remedy, whatever
    /// the model takes.
    #[test]
    fn a_chat_clip_without_ffmpeg_is_a_named_400() {
        let (_addr, state, _ended) = spawn_video(
            clip_engine(400),
            crate::video::VideoSupport::absent("ffmpeg: not found"),
        );
        let Value::Object(body) = json!({"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": "data:video/mp4;base64,AAAA"}
        ]}]}) else {
            unreachable!("an object literal")
        };
        let e = super::render_chat(&state, &body).err().expect("no decoder");
        assert_eq!(e.code, 400);
        assert_eq!(
            e.message,
            "video input needs ffmpeg and ffprobe on PATH (ffmpeg: not found); install ffmpeg, \
             or send the clip as decoded one-FPS image_url frames after a Video: text part"
        );
    }

    /// One stderr line a finished request, whatever endpoint it came
    /// through: the chat route and `/v1/messages` each print exactly one,
    /// naming the endpoint's own path.
    #[test]
    fn one_stderr_line_a_finished_request() {
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/v1/chat/completions", &[], chat);
        assert_eq!(status, 200, "{body}");
        let messages = r#"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/v1/messages", &[], messages);
        assert_eq!(status, 200, "{body}");
        let lines = state.shared.notes();
        let finish: Vec<&String> = lines.iter().filter(|l| l.contains("; stop ")).collect();
        assert_eq!(finish.len(), 2, "one line a request: {lines:#?}");
        assert!(
            finish[0].starts_with("bloomery-serve: request ")
                && finish[0].contains(" /v1/chat/completions: prompt "),
            "{}",
            finish[0]
        );
        assert!(
            finish[1].contains(" /v1/messages: prompt "),
            "{}",
            finish[1]
        );
    }

    /// The choices of one request are tasks of their own: each finish line
    /// names its choice's index after a task id no other choice shares, the
    /// id `/slots` and the live view tell one generation by.
    #[test]
    fn each_choice_has_its_own_task_id() {
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let ask = r#"{"prompt":"I believe the meaning of life is","max_tokens":3,"n":2}"#;
        let (status, body) = super::testserve::roundtrip(addr, "POST", "/v1/completions", &[], ask);
        assert_eq!(status, 200, "{body}");
        let lines = state.shared.notes();
        let mut tags: Vec<(String, String)> = lines
            .iter()
            .filter(|l| l.contains("; stop "))
            .map(|l| {
                let tag = l
                    .strip_prefix("bloomery-serve: request ")
                    .and_then(|r| r.split_whitespace().next())
                    .unwrap_or_else(|| panic!("no request tag: {l}"));
                let (id, choice) = tag
                    .split_once('.')
                    .unwrap_or_else(|| panic!("no choice index: {l}"));
                (choice.to_owned(), id.to_owned())
            })
            .collect();
        tags.sort();
        assert_eq!(tags.len(), 2, "one line a choice: {lines:#?}");
        assert_eq!(
            (tags[0].0.as_str(), tags[1].0.as_str()),
            ("0", "1"),
            "{lines:#?}"
        );
        assert_ne!(
            tags[0].1, tags[1].1,
            "each choice its own task id: {lines:#?}"
        );
    }

    /// The finish line's counts are the ones `/metrics` books for the
    /// request: its prompt and generated ids equal the counters' move over
    /// the request.
    #[test]
    fn the_stderr_line_counts_what_metrics_books() {
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let before = super::testserve::roundtrip(addr, "GET", "/metrics", &[], "").1;
        let ask = r#"{"prompt":"I believe the meaning of life is","max_tokens":4}"#;
        let (status, body) = super::testserve::roundtrip(addr, "POST", "/completion", &[], ask);
        assert_eq!(status, 200, "{body}");
        let after = super::testserve::roundtrip(addr, "GET", "/metrics", &[], "").1;
        let counter = |text: &str, name: &str| -> u64 {
            let row = format!("llamacpp:{name} ");
            text.lines()
                .find_map(|l| l.strip_prefix(row.as_str()))
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or_else(|| panic!("no {name} row in the metrics: {text}"))
        };
        let lines = state.shared.notes();
        let finish: Vec<&String> = lines.iter().filter(|l| l.contains("; stop ")).collect();
        assert_eq!(finish.len(), 1, "one line the request: {lines:#?}");
        let line = finish[0];
        let count = |word: &str| -> u64 {
            line.split_whitespace()
                .skip_while(|t| !t.starts_with(word))
                .nth(1)
                .and_then(|t| t.parse().ok())
                .unwrap_or_else(|| panic!("no {word} count in the line: {line}"))
        };
        assert_eq!(
            count("prompt"),
            counter(&after, "prompt_tokens_total") - counter(&before, "prompt_tokens_total"),
            "the line's prompt count is what /metrics added: {line}"
        );
        assert_eq!(
            count("generated"),
            counter(&after, "tokens_predicted_total") - counter(&before, "tokens_predicted_total"),
            "the line's generated count is what /metrics added: {line}"
        );
    }

    /// `/metrics` splits the decode rounds by width and the engine's waits
    /// by phase, and the draft's counts by depth [FAIL-first: no labelled
    /// row]: two sampled choices on two slots pass in rounds of two, a
    /// round's card wait is the engine's count of the passes in it, the
    /// prompts' PLE waits stay out of the rounds, the rounds and the prompt
    /// calls are every call and slot `n_decode_total` and
    /// `n_busy_slots_per_decode` count, and the counts by depth, under the
    /// drafter's kind, sum to the draft's totals. A slot action's wait shows
    /// in the next scrape with no generation between.
    #[test]
    fn metrics_split_rounds_by_width_waits_by_phase_and_drafts_by_depth() {
        use crate::engine::{Drafted, Sampler, Tokenizer, Waits};
        const CARD: Duration = Duration::from_millis(1);
        const PLE: Duration = Duration::from_millis(3);
        /// A drafting mock that counts [`CARD`] of card wait a generating
        /// call or a reset and [`PLE`] of PLE wait a prompt call.
        struct Waiting {
            inner: crate::DraftMock,
            waits: Waits,
        }
        impl Engine for Waiting {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                self.inner.tokenizer()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), super::EngineError> {
                self.waits.ple += PLE;
                self.inner.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                out: Option<&mut [f32]>,
            ) -> Result<u32, super::EngineError> {
                self.waits.card += CARD;
                self.inner.next(last, out)
            }
            fn advance(
                &mut self,
                last: u32,
                out: &mut Vec<u32>,
            ) -> Result<Drafted, super::EngineError> {
                self.waits.card += CARD;
                self.inner.advance(last, out)
            }
            fn advance_sampled(
                &mut self,
                last: u32,
                history: Vec<u32>,
                sampler: Sampler,
                best: Option<usize>,
                out: &mut Vec<u32>,
            ) -> (Result<Drafted, super::EngineError>, Vec<u32>, Sampler) {
                self.waits.card += CARD;
                self.inner
                    .advance_sampled(last, history, sampler, best, out)
            }
            fn advance_rows(&self) -> usize {
                self.inner.advance_rows()
            }
            fn drafts_sampled(&self) -> bool {
                self.inner.drafts_sampled()
            }
            fn slots(&self) -> usize {
                self.inner.slots()
            }
            fn select_slot(&mut self, slot: usize) -> Result<(), super::EngineError> {
                self.inner.select_slot(slot)
            }
            fn slot_drafts(&self) -> bool {
                self.inner.slot_drafts()
            }
            fn reset(&mut self) -> Result<(), super::EngineError> {
                self.waits.card += CARD;
                self.inner.reset()
            }
            fn ctx_max(&self) -> usize {
                self.inner.ctx_max()
            }
            fn describe(&self) -> String {
                self.inner.describe()
            }
            fn props_engine(&self) -> EngineProps {
                let mut props = self.inner.props_engine();
                props.draft.as_mut().expect("drafting mock").kind =
                    Some("draft\"v2\\path\nnext\\n".into());
                props
            }
            fn waits(&self) -> Waits {
                self.waits
            }
        }
        let engine = Waiting {
            inner: crate::DraftMock::new(256)
                .with_slots(2)
                .with_sampled_draft(3, 2, 3),
            waits: Waits::default(),
        };
        let mut config = super::testserve::mock_config();
        config.sampler = Some(crate::sampling::reference_factory());
        // Slot actions are served with a save folder; the erase writes none.
        config.slot_save_path = Some(std::env::temp_dir());
        let slots = SlotConfig {
            parallel: 2,
            ..SlotConfig::default()
        };
        let server =
            Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots).expect("bind");
        let addr = server.local_addr().expect("addr");
        let (_state, _ended) = server.start().expect("start");
        let ask = r#"{"prompt":"abcabcabc","max_tokens":12,"n":2,"temperature":0.8,"seed":5}"#;
        let (status, body) = super::testserve::roundtrip(addr, "POST", "/v1/completions", &[], ask);
        assert_eq!(status, 200, "{body}");
        let scrape = || super::testserve::roundtrip(addr, "GET", "/metrics", &[], "").1;
        let m = scrape();
        let rows = |name: &str| -> Vec<(String, f64)> {
            let head = format!("llamacpp:{name}{{");
            m.lines()
                .filter_map(|l| l.strip_prefix(head.as_str()))
                .map(|l| {
                    let (labels, value) = l.split_once("} ").expect("a labelled row");
                    (labels.to_owned(), value.parse().expect("a number"))
                })
                .collect()
        };
        let value = |m: &str, name: &str| -> f64 {
            let head = format!("llamacpp:{name} ");
            m.lines()
                .find_map(|l| l.strip_prefix(head.as_str()))
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("no {name} row: {m}"))
        };
        let plain = |name: &str| value(&m, name);
        let width = |labels: &str| -> f64 {
            labels
                .strip_prefix("width=\"")
                .and_then(|w| w.strip_suffix('"'))
                .and_then(|w| w.parse().ok())
                .unwrap_or_else(|| panic!("no width in {labels}"))
        };
        let rounds = rows("rounds_total");
        assert!(
            rounds.iter().any(|(l, n)| width(l) == 2.0 && *n > 0.0),
            "the two choices passed together: {m}"
        );
        let prompts = 2.0;
        let calls: f64 = rounds.iter().map(|(_, n)| n).sum();
        let carried: f64 = rounds.iter().map(|(l, n)| width(l) * n).sum();
        assert_eq!(calls + prompts, plain("n_decode_total"), "{m}");
        assert!(
            ((carried + prompts) / (calls + prompts) - plain("n_busy_slots_per_decode")).abs()
                < 1e-9,
            "{m}"
        );
        let card = CARD.as_secs_f64();
        let round_card = rows("round_card_wait_seconds_total");
        assert_eq!(
            round_card.len(),
            rounds.len(),
            "one card-wait row a width: {m}"
        );
        for ((l, n), (cl, waited)) in rounds.iter().zip(&round_card) {
            assert_eq!(l, cl, "{m}");
            assert!(
                (waited - width(l) * n * card).abs() < 1e-9,
                "a round of {l} waited a card call a slot: {m}"
            );
        }
        assert_eq!(
            rows("round_seconds_total").len(),
            rounds.len(),
            "one round-time row per width: {m}"
        );
        assert_eq!(
            rows("round_ple_wait_seconds_total").len(),
            rounds.len(),
            "one PLE-wait row per width: {m}"
        );
        assert!(
            rows("round_ple_wait_seconds_total")
                .iter()
                .all(|(_, w)| *w == 0.0),
            "no prompt ran inside a round: {m}"
        );
        assert!(
            (plain("ple_wait_seconds_total") - prompts * PLE.as_secs_f64()).abs() < 1e-9,
            "a prompt call's PLE wait: {m}"
        );
        let in_rounds: f64 = round_card.iter().map(|(_, w)| w).sum();
        assert!(plain("card_wait_seconds_total") >= in_rounds, "{m}");
        let proposed = rows("spec_decode_num_draft_tokens_by_depth_total");
        let accepted = rows("spec_decode_num_accepted_tokens_by_depth_total");
        let at = |d: usize| format!(r#"source="draft\"v2\\path\nnext\\n",depth="{d}""#);
        assert_eq!(
            proposed.iter().map(|(l, _)| l.clone()).collect::<Vec<_>>(),
            (1..=3).map(at).collect::<Vec<_>>(),
            "three depths under the drafter's kind: {m}"
        );
        assert_eq!(accepted.len(), proposed.len(), "{m}");
        for (d, ((label, p), (accepted_label, a))) in proposed.iter().zip(&accepted).enumerate() {
            assert_eq!(label, accepted_label, "{m}");
            assert!(a <= p, "depth {}: {m}", d + 1);
        }
        let sum = |rows: &[(String, f64)]| -> f64 { rows.iter().map(|(_, n)| n).sum() };
        assert_eq!(
            sum(&proposed),
            plain("spec_decode_num_draft_tokens_total"),
            "{m}"
        );
        assert_eq!(
            sum(&accepted),
            plain("spec_decode_num_accepted_tokens_total"),
            "{m}"
        );
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/slots/0?action=erase", &[], "");
        assert_eq!(status, 200, "{body}");
        let erased = scrape();
        assert!(
            (value(&erased, "card_wait_seconds_total") - plain("card_wait_seconds_total") - card)
                .abs()
                < 1e-9,
            "the erase's reset waited a card call: {erased}"
        );
    }

    /// A request the token limit ends says `length`: the line's stop cause
    /// is the generation's own.
    #[test]
    fn a_length_limited_request_says_length_in_its_stderr_line() {
        let (addr, state, _ended) = super::testserve::spawn(
            Box::new(crate::MockEngine::new(64)),
            super::testserve::mock_config(),
        );
        let chat = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        let (status, body) =
            super::testserve::roundtrip(addr, "POST", "/v1/chat/completions", &[], chat);
        assert_eq!(status, 200, "{body}");
        let lines = state.shared.notes();
        let finish = lines
            .iter()
            .find(|l| l.contains("; stop "))
            .expect("the finish line");
        assert!(
            finish.contains("stop length;"),
            "the limit names itself: {finish}"
        );
    }

    /// Qwen4's chat template probes as a switch with `"off"` as its own effort word for no
    /// thinking, renders compact `<think>...</think>` and `<|im_start|>tool\n` turns, accepts
    /// `"off"` alongside `"none"` (refusing `enable_thinking: true` + `reasoning_effort: "off"`),
    /// and parses compact `<think>...</think>` followed by text and a QwenXml tool call. The OpenAI
    /// words its list leaves out are its nearest ones: `"medium"` is `"high"`, its default, so the
    /// prompt is the one a request that names no effort renders; `"max"` is `"xhigh"` and
    /// `"minimal"` `"low"`. Mutants: `"medium"` missing from `EffortAliases::resolve` (the template
    /// raises); `"low"` tried before `"high"`.
    #[test]
    fn qwen4_chat_template_reasoning_effort_and_compact_think() {
        let source = r#"{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- if message.get('role') == 'tool' -%}
        {{- '<|im_start|>tool\n' + message.get('content') + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- '<|im_start|>' + message.get('role') + '\n' + message.get('content') + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}"#;
        let tmpl = ChatTemplate::parse(source).expect("qwen4 template parses");
        let how = probe_thinking_off(&tmpl).expect("probe renders");
        assert_eq!(
            how,
            ThinkingOff::Switch {
                opt_in: false,
                off_word: Some("off"),
            }
        );

        let render = |body: Value| -> Result<(String, bool), (u16, String)> {
            let b = body.as_object().unwrap();
            let mut vars = serde_json::Map::new();
            vars.insert(
                "messages".into(),
                json!([{"role": "user", "content": "hi"}]),
            );
            vars.insert("add_generation_prompt".into(), json!(true));
            let aliases = super::probe_effort_aliases(&tmpl);
            let off = super::thinking_vars(b, &mut vars, how, aliases)
                .map_err(|e| (e.code, e.message))?;
            let prompt = tmpl.render(&vars).expect("renders");
            Ok((prompt, off))
        };

        let (p_default, off) = render(json!({})).unwrap();
        assert!(!off);
        assert!(p_default.starts_with("<|im_start|>system\nReasoning effort is set to high."));
        assert!(p_default.ends_with("<|im_start|>assistant\n<think>"));

        let (p_xhigh, off) = render(json!({"reasoning_effort": "xhigh"})).unwrap();
        assert!(!off);
        assert!(p_xhigh.contains("Reasoning effort is set to xhigh."));

        for (word, sent) in [("medium", "high"), ("max", "xhigh"), ("minimal", "low")] {
            let got = render(json!({"reasoning_effort": word})).unwrap();
            let want = render(json!({"reasoning_effort": sent})).unwrap();
            assert_eq!(got, want, "{word} is not {sent}");
        }
        assert_eq!(
            render(json!({"reasoning_effort": "medium"})).unwrap().0,
            p_default
        );
        let aliases = super::probe_effort_aliases(&tmpl);
        assert_eq!(aliases.medium_as, Some("high"));
        assert!(
            aliases
                .note()
                .is_some_and(|n| n.contains("reasoning_effort \"medium\" is sent as \"high\"")),
            "{:?}",
            aliases.note()
        );

        let (p_off, off) = render(json!({"reasoning_effort": "off"})).unwrap();
        assert!(off);
        assert!(p_off.contains("Reasoning effort is set to off."));
        assert!(p_off.ends_with("<|im_start|>assistant\n<think></think>"));

        let (p_none, off) = render(json!({"reasoning_effort": "none"})).unwrap();
        assert!(off);
        assert_eq!(p_none, p_off);

        let (code, _) =
            render(json!({"enable_thinking": true, "reasoning_effort": "off"})).unwrap_err();
        assert_eq!(code, 400);

        // Compact `<think>...</think>` followed by content and a QwenXml tool call.
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"arg1": {"type": "integer"}}
                }
            }
        }]);
        let mut parser = crate::dsml::ChatParser::with_tags(
            &p_default,
            crate::reasoning::ReasoningFormat::Deepseek,
            Some(crate::dsml::Tools::QwenXml(
                crate::qwenxml::Framing::Lines,
                crate::qwenxml::ParamKinds::of_tools(Some(&tools)),
            )),
            ThinkTags::THINK,
        )
        .for_template(ToolFormat::QwenXml(crate::qwenxml::Framing::Lines));
        let output = "I'm\nthinking</think>Let me check.<tool_call>\n<function=lookup>\n<parameter=arg1>\n1\n</parameter>\n</function>\n</tool_call>";
        let _ = parser.push(output);
        let _ = parser.finish();
        let msg = parser.message();
        assert_eq!(msg.reasoning, "I'm\nthinking");
        assert_eq!(msg.content, "Let me check.");
        assert_eq!(msg.calls.len(), 1);
        assert_eq!(msg.calls[0].name, "lookup");
        assert_eq!(msg.calls[0].arguments, "{\"arg1\":1}");

        // Thinking off: `<think></think>` in prompt -> content only.
        let mut parser_off = crate::dsml::ChatParser::with_tags(
            &p_off,
            crate::reasoning::ReasoningFormat::Deepseek,
            None,
            ThinkTags::THINK,
        )
        .for_template(ToolFormat::QwenXml(crate::qwenxml::Framing::Lines));
        let _ = parser_off.push("Hello, world!");
        let _ = parser_off.finish();
        let msg_off = parser_off.message();
        assert_eq!(msg_off.reasoning, "");
        assert_eq!(msg_off.content, "Hello, world!");
    }

    #[test]
    fn effort_aliases_maps_max_and_minimal_on_glimmer_template() {
        let src = concat!(
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}",
            "{%- set map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}",
            "{%- if not (reasoning_effort is string and reasoning_effort in map) -%}",
            "{{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}",
            "{%- endif -%}",
            "Reasoning strength: {{ map[reasoning_effort] }}.",
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        );
        let tmpl = ChatTemplate::parse(src).expect("glimmer template parses");
        let how = super::probe_thinking_off(&tmpl).expect("thinking probe");
        assert_eq!(how, ThinkingOff::LowEffort);
        let aliases = super::probe_effort_aliases(&tmpl);
        assert_eq!(aliases.max_as, Some("xhigh"));
        assert_eq!(aliases.medium_as, None, "the table's own word stays itself");
        assert_eq!(aliases.minimal_as, Some("low"));
        for (req, want) in [
            ("none", "Reasoning strength: 8."),
            ("minimal", "Reasoning strength: 8."),
            ("low", "Reasoning strength: 8."),
            ("medium", "Reasoning strength: 32."),
            ("high", "Reasoning strength: 256."),
            ("xhigh", "Reasoning strength: 512."),
            ("max", "Reasoning strength: 512."),
        ] {
            let body = json!({"reasoning_effort": req});
            let mut vars = serde_json::Map::new();
            vars.insert(
                "messages".into(),
                json!([{"role": "user", "content": "hi"}]),
            );
            vars.insert("add_generation_prompt".into(), json!(true));
            super::thinking_vars(body.as_object().unwrap(), &mut vars, how, aliases)
                .unwrap_or_else(|e| panic!("{req}: {}", e.message));
            let rendered = tmpl.render(&vars).expect(req);
            assert!(rendered.starts_with(want), "{req}: got {rendered}");
        }
    }
}
