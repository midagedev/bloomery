//! The engine thread: the one place the engine is called. It takes the
//! requests the [`Board`] admits to slots, runs each one's prompt as its own
//! calls, and then steps every running request together: the plain steps of
//! several in one [`Engine::step_slots`] call, the drafted passes of several
//! in one [`Engine::advance_slots`] call (the steps first), a plain
//! [`Engine::next`] (or one drafted pass) when one runs. It runs the slot
//! actions the board reserved between those calls.
//!
//! On an engine that names a prompt quantum ([`Engine::prompt_quantum`]), a
//! prompt that takes a slot while another slot is generating, and has
//! more than one quantum left after what the cache kept, runs as calls cut on
//! the quantum's grid, at most one a round, each round's decode of the busy slots
//! between them: a long prompt does not stall the streams already answering. Its request
//! takes no decode round until its prompt ends. An engine that names its own
//! passes instead ([`Engine::prompt_passes`]) has such a prompt cut at their
//! ends, asked for before each part ([`Engine::prompt_part`]); when the
//! request ends between two parts, its slot goes back to what the engine
//! keeps of the ids fed ([`Slot::end_parts`]).
//!
//! A round runs one part, however many prompts are being read: the prompts in
//! parts, a fork's among them ([`Acted::more`]), take turns
//! ([`Worker::part`]), so a stream waits for one part between two of its
//! tokens and no prompt waits for more than one part of each other. While
//! one is in parts, a long prompt that takes a slot runs in parts too, though
//! no slot is generating: run in one go it would hold up the others to its
//! end. A prompt of one part or less runs whole at its start, and so does
//! every prompt when no other slot is generating or reading, or on an engine
//! that names neither cut.
//!
//! A request's events reach its HTTP thread over a channel of its own (the
//! choices of one request share theirs, each event tagged with its choice). Its
//! counters, its `/slots` view and its slot's release are booked before its
//! last event is sent, so the response a client reads finds the slot free
//! and the counters final. A client gone ends its request at the next event,
//! a stream's or a whole answer's alike: its HTTP thread's sink fails (a
//! stream's write or the shared transport-error check), the thread drops
//! its channel, the engine thread's send fails, and the slot is released.
//!
//! An engine whose slots take it in turns ([`Engine::turns`]) is run by the
//! rules of [`crate::swap`] instead: one request on the engine at a time, the
//! others' states parked, and the slot changing hands at step and turn
//! boundaries.
//!
//! With a cache time to live ([`crate::SlotConfig::cache_ttl`]) the thread's
//! idle wait is bounded by the next expiry instead of running until work
//! arrives: a prompt-cache state idle that long is dropped
//! ([`Slot::expire_cache`]), and so is the sequence a free slot holds, through
//! the reset the `erase` slot action runs ([`Idle`]). Without one the wait is
//! the plain wait and nothing here runs.
//!
//! An engine error is fatal: every request in the failed call gets the error,
//! every waiting one is refused, and the server ends ([`crate::api::End`]). A
//! panic on this thread ends the server the same way, by name.
//!
//! An orderly stop ([`Shared::begin_stop`]) is read before each action,
//! start, planned prompt call and decode round of a round (when the slots
//! take turns, at each round's top and before the running request's step):
//! the loop ends without calling the
//! engine again, and every request it holds or the board queues is answered
//! with the stop's cause before the loop's end, which the stop waits for
//! ([`Shared::wait_stop`]). A server that keeps its cache over a restart then
//! gathers it ([`Worker::keep_gather`]).

use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

use crate::admit::Lease;
use crate::api::{Answers, End, EngineFailure, Stop, Waited, client_gone, panic_text, relock};
use crate::engine::{
    Drafted, EngineError, Sampler, SamplerFactory, Saved, SlotPass, SlotRow, StateError, Waits,
};
use crate::genloop::forkjob::CacheAsk;
use crate::genloop::{
    CallError, Depth, Event, Gen, GenError, GenParams, IdleSlots, Need, Outcome, Pace, Prompt,
    SaveRefused, Slot, SlotFull, StopKind, Timings, cause_word, interleaves, ms_since,
};
use crate::live::{Ending, Finished, Ring};
use crate::media::{Held, MediaFeed};
use crate::promptcache::Listed;
use crate::sched::{Board, Refusal, Reserve, SlotView, Use};
use crate::swap::{Entry, NoRoom, Park, ParkTable, QUANTUM, Turn};

/// The server's counters, `/metrics`' totals.
#[derive(Default)]
pub(crate) struct Stats {
    /// Prompt tokens evaluated: the prompt less what the cache kept.
    pub n_prompt_total: u64,
    /// Prompt tokens the cache kept instead (every request's `cache_n`).
    pub n_prompt_cached_total: u64,
    pub t_prompt_ms_total: f64,
    /// The prompt cache's work before each prompt (every request's
    /// `cache_ms`).
    pub t_cache_ms_total: f64,
    pub n_predicted_total: u64,
    pub t_predicted_ms_total: f64,
    /// Engine calls: a prompt's, and each step of one slot or several.
    pub n_decode_total: u64,
    /// Requests whose client or event receiver left before their prompt started.
    pub n_cancelled_before_prompt_total: u64,
    /// Over every engine call, the slots it carried.
    pub n_busy_slots_total: u64,
    /// The longest a request's sequence grew (prompt and generation, `n_past`).
    pub n_tokens_max: u64,
    /// The ids the draft proposed, the ones kept, and the passes that verified
    /// a proposal.
    pub n_draft_total: u64,
    pub n_draft_accepted_total: u64,
    pub n_draft_passes_total: u64,
    /// The draft's counts by depth, depth `d` at index `d - 1`: their sums
    /// are `n_draft_total` and `n_draft_accepted_total`.
    pub draft_depths: Vec<Depth>,
    /// The decode rounds by width, width `w` (the slots a round stepped or
    /// passed) at index `w - 1`.
    pub rounds: Vec<Round>,
    /// The engine's waits since the server began serving, every call's
    /// (prompts, rounds, the cache's), as last read: at each round's end,
    /// each request's, each slot action's and each pass of the engine
    /// thread's loop ([`Worker::publish_waits`]).
    pub waits: Waits,
    /// Slots that take the engine in turns: the switches that moved a state
    /// (a snapshot parked, a parked state put back or handed back to its
    /// slot's request) and their wall time; a handed-back state's put back
    /// is its request's (`cache_ms`).
    pub n_swaps_total: u64,
    pub t_swap_ms_total: f64,
    /// Requests refused because the running request's state could not be
    /// parked.
    pub n_swap_refused_total: u64,
    /// Under [`Park::Ids`]: the positions fed again at a parked request's
    /// turn, and the wall time of those calls.
    pub n_reprefill_total: u64,
    pub t_reprefill_ms_total: f64,
    /// The parked states' bytes now, and the most they may hold (the
    /// [`Park::States`] budget; 0 under [`Park::Ids`], which parks no state).
    pub parked_bytes: u64,
    pub park_budget: u64,
    /// The cache time to live in seconds (0: never), what the two counters
    /// below count against.
    pub cache_ttl_s: f64,
    /// Prompt-cache states dropped for idling past the time to live.
    pub n_cache_expired_total: u64,
    /// States of finished requests the cache did not copy, because it
    /// restores all but a short tail of them (`BLOOMERY_CACHE_TAIL`).
    pub n_snapshots_skipped_total: u64,
    /// Slot sequences dropped for idling past it.
    pub n_seq_expired_total: u64,
    /// `POST /cache/release` requests served.
    pub n_cache_releases_total: u64,
    /// Prompt-cache states dropped by `POST /cache/release`.
    pub n_cache_released_states_total: u64,
    /// Host bytes freed from the prompt cache by `POST /cache/release`.
    pub n_cache_released_bytes_total: u64,
    /// Slot sequences erased by `POST /cache/release` (immediate and deferred).
    pub n_slot_released_total: u64,
    /// Slot positions erased by `POST /cache/release` (immediate and deferred).
    pub n_slot_positions_released_total: u64,
    /// What `GET /cache` shows and `/metrics`' cache gauges read, as the
    /// engine thread last published it ([`Worker::publish_cache`]).
    pub cache: CacheView,
}

/// The prompt cache and the slots' held sequences as `GET /cache` reads them:
/// published by the engine thread whenever either changes, so the route
/// answers without the engine, whatever call it is in. The instants are the
/// ones the ages count from, so an age read now is current even when the view
/// is not.
#[derive(Clone, Default)]
pub(crate) struct CacheView {
    /// `--cache-ram`: the host bytes the prompt cache may hold (0: it is off).
    pub limit_bytes: u64,
    /// The host bytes its states hold.
    pub used_bytes: u64,
    /// `--cache-ttl`; `None` drops nothing for its age.
    pub ttl: Option<Duration>,
    /// The prompt cache's states, least recently used first.
    pub entries: Vec<Listed>,
    /// Each slot's held sequence.
    pub slots: Vec<SlotHeld>,
    /// The device bytes the engine's resets have given back to the card's pool over its life
    /// ([`crate::Engine::gave_back_bytes`]), as of the last publish; `None` for an engine with no
    /// K/V give-back.
    pub gave_back: Option<u64>,
}

/// What a slot held when it was last free: its positions and since when no
/// request has used it. A slot that runs a request is read from the board.
#[derive(Clone, Copy, Default)]
pub(crate) struct SlotHeld {
    pub tokens: usize,
    pub idle_since: Option<Instant>,
}

impl Stats {
    /// The prompt throughput since start, tokens a second over the prompts'
    /// time: `/metrics`' `prompt_tokens_seconds`.
    pub(crate) fn prompt_rate(&self) -> f64 {
        rate(self.n_prompt_total, self.t_prompt_ms_total)
    }

    /// The generation throughput since start: `/metrics`'
    /// `predicted_tokens_seconds`.
    pub(crate) fn decode_rate(&self) -> f64 {
        rate(self.n_predicted_total, self.t_predicted_ms_total)
    }
}

/// The decode rounds of one width: how many, their wall time on the engine
/// thread (the engine's calls and the server's work between them), and the
/// engine's waits inside them.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Round {
    pub n: u64,
    pub ms: f64,
    pub waits: Waits,
}

/// `n` tokens over `ms` milliseconds as tokens a second; 0 before any. The
/// ratio of two counters, so reading it never changes it.
pub(crate) fn rate(n: u64, ms: f64) -> f64 {
    if n > 0 && ms > 0.0 {
        1e3 / ms * n as f64
    } else {
        0.0
    }
}

/// The seconds of generation between a request's stderr progress lines.
const NOTE_S: f64 = 30.0;

/// What the server's per-request stderr lines name a request by: its own
/// task id (what `/slots` shows as `id_task`; each choice has its own), the
/// path it was posted to, and its choice's index when the request asked for
/// more than one choice.
pub(crate) struct ReqName {
    pub id: u64,
    pub route: String,
    pub choice: usize,
    pub choices: usize,
}

/// A request handed to the engine thread.
pub(crate) struct Submit {
    pub p: GenParams,
    /// What `/slots` shows of it.
    pub prompt: Value,
    pub settings: Value,
    /// The prompt's images, in the order of their spans: each rides the
    /// prompt call that holds its span.
    pub media: Vec<MediaFeed>,
    /// The sampler the request draws with, `None` for a greedy one
    /// ([`crate::genloop::sampler_of`]).
    pub sampler: Option<Sampler>,
    pub events: Events,
    pub client: Arc<crate::api::Client>,
    /// What the server's stderr lines name the request by.
    pub name: ReqName,
    /// The named cache the request starts from (its `cache` field): after
    /// reuse the engine thread checks the cache's rows came back, and the
    /// request ends by name before any prompt call when they did not.
    pub cache: Option<CacheAsk>,
}

/// A request's side of its HTTP thread's channel. The choices of one request
/// share the channel, each message tagged with its choice.
pub(crate) struct Events {
    tx: mpsc::Sender<(usize, Msg)>,
    choice: usize,
    /// The request's key place, held while the engine has the job.
    lease: Option<Lease>,
}

impl Events {
    pub(crate) fn new(
        tx: mpsc::Sender<(usize, Msg)>,
        choice: usize,
        lease: Option<Lease>,
    ) -> Events {
        Events { tx, choice, lease }
    }

    /// Sends the job's last message, its place given back first.
    fn last(mut self, m: Msg) {
        drop(self.lease.take());
        let _ = self.send(m);
    }

    /// Fails, as a gone client, once the HTTP thread dropped its end.
    pub(crate) fn send(&self, m: Msg) -> io::Result<()> {
        self.tx.send((self.choice, m)).map_err(|_| client_gone())
    }
}

/// What the engine thread tells a request's HTTP thread.
pub(crate) enum Msg {
    /// The request took this slot; sent before any other message.
    Started(usize),
    Prompt(Timings),
    /// Text and where its special tokens start ([`Event::Text`]).
    Text(String, Vec<(usize, usize)>, Timings),
    /// The last message.
    Done(Result<Outcome, GenError>),
    /// The request took its slot but did not start: the state of the request
    /// on the engine could not be parked. Its one message after
    /// [`Msg::Started`]; the request may succeed later as it is.
    Refused(String),
}

/// What an action asks the engine thread to run.
pub(crate) enum ActionKind {
    /// A reserved slot or cache action closure.
    Run(Box<dyn FnOnce(&mut Slot) -> Acted + Send>),
    /// `POST /cache/release`: drops prompt-cache states and idle slot sequences
    /// owned by `key`, and marks any busy slot of `key` for deferred release.
    Release {
        key: String,
        tx: mpsc::Sender<Result<Value, EngineError>>,
    },
}

/// A slot action run on the engine thread: `kind` on the reserved slot
/// (selected first for one slot), whose `reply` is sent once the slots are
/// released, and the engine error it met, if any, which is fatal.
pub(crate) struct Action {
    pub kind: ActionKind,
    /// It drops its slot's state and reads none ([`Slot::erase`]): when the
    /// slots take turns and the engine holds another slot's state, it runs
    /// where its slot's state lies and the engine stays as it is.
    pub drops: bool,
}

impl Action {
    pub(crate) fn new(run: Box<dyn FnOnce(&mut Slot) -> Acted + Send>, drops: bool) -> Action {
        Action {
            kind: ActionKind::Run(run),
            drops,
        }
    }

    pub(crate) fn release(key: String, tx: mpsc::Sender<Result<Value, EngineError>>) -> Action {
        Action {
            kind: ActionKind::Release { key, tx },
            drops: false,
        }
    }
}

pub(crate) struct Acted {
    pub failure: Option<EngineError>,
    pub reply: Box<dyn FnOnce() + Send>,
    /// The action is not over: its next piece, run in a later round with the slot still reserved
    /// ([`Worker::resume`]), in turn with the other prompts in parts ([`Worker::part`]) and before that
    /// round's decode, so the busy slots decode between the pieces. Then `reply` is never sent: the last
    /// piece's `Acted` carries the answer. Only an action on one slot that drops no state
    /// ([`Action::drops`]) goes on in pieces; a fork's prompt is the one that does ([`Slot::fork`]).
    pub more: Option<Resume>,
}

/// The next piece of an action that goes on over rounds ([`Acted::more`]).
pub(crate) type Resume = Box<dyn FnOnce(&mut Slot) -> Acted + Send>;

/// An action whose pieces run a round each: the board's reservation `what` stays up until its last piece.
struct Resuming {
    what: Reserve,
    next: Resume,
    /// Its place among the prompts in parts ([`Worker::next_turn`]).
    turn: u64,
}

/// How far the engine thread is in its end: still in its loop, out of it (the halted requests' channels
/// closed, the engine not yet closed: the stop's keep runs here, [`crate::api::restartcache`]), or ended.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Loop {
    Running,
    Left,
    Ended,
}

/// What the HTTP threads and the engine thread share.
pub(crate) struct Shared {
    pub board: Mutex<Board<Submit, Action>>,
    /// Signalled when the board has a request or an action for the engine
    /// thread.
    pub work: Condvar,
    pub stats: Mutex<Stats>,
    /// The requests that ended, newest last: the live view's list
    /// ([`crate::live`]), kept where their counters are booked.
    pub done: Mutex<Ring>,
    /// The first failure that ended the server ([`Shared::record_fatal`]);
    /// the reason `/health` gives.
    pub fatal: Mutex<Option<String>>,
    /// The orderly stop's cause, once it began ([`Shared::begin_stop`]): the
    /// reason every request that needs the engine is refused with.
    pub stopping: Mutex<Option<String>>,
    /// The orderly stop's order to the engine thread: read between engine
    /// calls ([`Worker::run`], [`Worker::run_turns`]), it ends the thread.
    stop: AtomicBool,
    /// How far the engine thread is in its end ([`worker::serve`], on every path that
    /// ends its run: the stop's [`Worker::halt`], an engine failure, a caught
    /// panic): what the orderly stop waits for first ([`Shared::wait_stop`]).
    /// Past [`Loop::Ended`] the thread calls the engine no more and never drops it.
    loop_ended: Mutex<Loop>,
    /// What the stop keeps of the cache for the next start ([`crate::api::restartcache`]), set before the engine
    /// thread runs; none for a server with no cache folder or with the keep off.
    pub(crate) keep: std::sync::OnceLock<crate::api::restartcache::Plan>,
    /// The server's per-request lines, collected in the tests' place of
    /// stderr.
    #[cfg(test)]
    stderr_lines: Mutex<Vec<String>>,
    /// Wakes [`Shared::wait_loop_end`].
    loop_ended_c: Condvar,
    /// The answers the connections are writing ([`crate::api::keep_alive`]
    /// counts them): what the orderly stop waits for once the loop left, so
    /// the answers the halt ended reach their clients before the process
    /// exits.
    pub answers: Answers,
    /// Each slot's turn, for an engine whose slots take turns; `None` for any
    /// other.
    pub turns: Mutex<Option<Vec<Turn>>>,
    pub end: mpsc::Sender<End>,
    pub sampler: SamplerFactory,
    ids: AtomicU64,
}

impl Shared {
    pub(crate) fn new(
        board: Board<Submit, Action>,
        end: mpsc::Sender<End>,
        sampler: SamplerFactory,
    ) -> Shared {
        Shared {
            board: Mutex::new(board),
            work: Condvar::new(),
            stats: Mutex::new(Stats::default()),
            done: Mutex::new(Ring::default()),
            fatal: Mutex::new(None),
            stopping: Mutex::new(None),
            stop: AtomicBool::new(false),
            loop_ended: Mutex::new(Loop::Running),
            keep: std::sync::OnceLock::new(),
            loop_ended_c: Condvar::new(),
            answers: Answers::default(),
            turns: Mutex::new(None),
            end,
            sampler,
            ids: AtomicU64::new(0),
            #[cfg(test)]
            stderr_lines: Mutex::new(Vec::new()),
        }
    }

    /// One of the server's per-request stderr lines. The tests collect it
    /// instead: the engine thread's stderr is beyond a test's capture.
    pub(crate) fn note(&self, line: String) {
        #[cfg(test)]
        relock(&self.stderr_lines).push(line);
        #[cfg(not(test))]
        eprintln!("{line}");
    }

    /// The per-request lines, in the order they were printed.
    #[cfg(test)]
    pub(crate) fn notes(&self) -> Vec<String> {
        relock(&self.stderr_lines).clone()
    }

    /// Adopts `f` as the failure that ends the server unless one already
    /// was: the first is kept. `/health` and every later request see its
    /// error, and the waiting requests' and actions' channels close on it,
    /// so their HTTP threads answer with it. `Some(f)` when `f` was adopted,
    /// which [`Shared::end_on`] then sends once the requests that met it have
    /// their answers; `None` when an earlier failure was, whose own sender
    /// ends the server.
    #[must_use]
    pub(crate) fn record_fatal(&self, f: EngineFailure) -> Option<EngineFailure> {
        let mut fatal = relock(&self.fatal);
        if fatal.is_some() {
            return None;
        }
        *fatal = Some(f.error.clone());
        drop(relock(&self.board).kill(&f.error));
        Some(f)
    }

    /// Ends the server on the failure [`Shared::record_fatal`] adopted;
    /// nothing for one it did not.
    pub(crate) fn end_on(&self, adopted: Option<EngineFailure>) {
        if let Some(f) = adopted {
            let _ = self.end.send(End::Engine(f));
        }
    }

    pub(crate) fn next_id(&self) -> u64 {
        self.ids.fetch_add(1, Ordering::SeqCst)
    }

    /// Whether the engine thread was told to stop.
    pub(crate) fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// The engine thread left its loop ([`Worker::run`] and
    /// [`Worker::run_turns`] returned): what the orderly stop waits for ends
    /// here. Called on every path that ends the thread's run; the engine it
    /// holds is the process exit's ([`serve`]).
    pub(crate) fn end_loop(&self) {
        *relock(&self.loop_ended) = Loop::Ended;
        self.loop_ended_c.notify_all();
    }

    /// The engine thread's loop returned: the stop's halt closed every request's channel and the engine is
    /// still open, for the keep to read the slots ([`crate::api::restartcache`]).
    fn left_loop(&self) {
        let mut at = relock(&self.loop_ended);
        *at = (*at).max(Loop::Left);
        drop(at);
        self.loop_ended_c.notify_all();
    }

    /// Whether the engine thread ended within `bound`.
    pub(crate) fn wait_loop_end(&self, bound: Duration) -> bool {
        self.wait_loop(Loop::Ended, bound)
    }

    /// Whether the engine thread's loop returned within `bound` (its keep may still run).
    fn wait_loop_left(&self, bound: Duration) -> bool {
        self.wait_loop(Loop::Left, bound)
    }

    fn wait_loop(&self, at: Loop, bound: Duration) -> bool {
        let now = relock(&self.loop_ended);
        let (now, _) = self
            .loop_ended_c
            .wait_timeout_while(now, bound, |now| *now < at)
            .unwrap_or_else(|e| e.into_inner());
        *now >= at
    }

    /// The orderly stop's wait, inside one `bound`: the engine thread leaves
    /// its loop ([`Shared::wait_loop_end`]) — the halt closed every request's
    /// channel by then ([`Worker::halt`]) — and then every answer in flight
    /// is written, the halted requests' last events among them.
    ///
    /// A server that keeps its cache across a restart ([`crate::api::restartcache`]) has the save to wait for as well,
    /// inside a bound of its own that begins when the loop has left: the answers' wait begins after it.
    pub(crate) fn wait_stop(&self, bound: Duration) -> Waited {
        self.wait_stop_keeping(bound, crate::api::restartcache::SAVE_BOUND)
    }

    /// [`Shared::wait_stop`] with the save's own bound given: the stop that gives up on the keep, in either
    /// wait, tells it in the one `cache_kept` event before it returns ([`crate::api::restartcache::gave_up`]).
    pub(crate) fn wait_stop_keeping(&self, bound: Duration, save_bound: Duration) -> Waited {
        let mut until = Instant::now() + bound;
        if let Some(plan) = self.keep.get() {
            if !self.wait_loop_left(bound) {
                crate::api::restartcache::gave_up(
                    self,
                    plan,
                    "engine_busy",
                    "the engine was inside a call the stop could not wait out, so no slot's state was read",
                );
                return Waited::Loop;
            }
            let saving = Instant::now();
            if !self.wait_loop_end(save_bound) {
                crate::api::restartcache::gave_up(
                    self,
                    plan,
                    "save_timeout",
                    "the save was still running at its bound",
                );
                return Waited::Keep;
            }
            until += saving.elapsed();
        } else if !self.wait_loop_end(bound) {
            return Waited::Loop;
        }
        self.answers.wait(until)
    }

    /// Begins the server's orderly stop, the one owner `POST /shutdown` and
    /// the first signal go through: from here no request that needs the
    /// engine is admitted (it gets a 503 naming `cause`), and the engine
    /// thread ends between its engine calls. The first cause wins; `false`
    /// when a stop was already under way.
    pub(crate) fn begin_stop(&self, cause: &Stop) -> bool {
        {
            let mut gate = relock(&self.stopping);
            if gate.is_some() {
                return false;
            }
            *gate = Some(cause.to_string());
        }
        // The engine thread reads `stop` and then waits on `work` with the
        // board locked ([`Worker::run`], [`Worker::run_turns`]): stored and
        // notified under that lock, the stop lands before its read or finds
        // it waiting, never between the two.
        let _board = relock(&self.board);
        self.stop.store(true, Ordering::SeqCst);
        self.work.notify_one();
        true
    }
}

/// The engine thread failed; nothing more runs.
struct Dead;

struct Active {
    slot: usize,
    job: Gen,
    events: Events,
    /// What the server's stderr lines name the request by.
    name: ReqName,
    /// The whole [`NOTE_S`] intervals of generation its last progress line
    /// counted; the next line waits for one more.
    noted: usize,
    /// The engine call the request needs next, taken from its generation
    /// by a pump that ran ahead of the call ([`Worker::hold_need`]).
    need: Option<Need>,
    /// Under turns: when it last left the engine (the turns' clock).
    left: u64,
    /// Under turns: the admission it took its slot in.
    batch: u64,
}

/// A request that took a slot and waits for its prompt's turn.
struct Pending {
    slot: usize,
    held: Held,
    sub: Submit,
    /// The admission it took its slot in: requests of one admission start
    /// one after another at turn boundaries, a later one's at a step.
    batch: u64,
}

/// The engine thread's part of slots that take the engine in turns.
struct Turns {
    table: ParkTable,
    /// The slot whose state the engine holds: admission's choice among slots
    /// that share as much of a prompt.
    on: usize,
    /// The slot of the request on the engine, if one is.
    running: Option<usize>,
    /// The running request's generated tokens when its turn began.
    turn_from: usize,
    /// Requests that took slots and wait for their prompts, shortest first.
    pending: Vec<Pending>,
    /// Slot actions reserved while a request was live.
    deferred: Vec<(Reserve, Action)>,
    /// A turn's end could not park the running request: the next turns keep
    /// it on the engine until a request ends or starts, which changes what the
    /// table holds.
    stuck: bool,
    clock: u64,
    /// Admissions so far.
    batches: u64,
}

/// What a move of the engine to another slot did.
enum Switched {
    Done,
    /// The live request on the engine could not be parked: nothing moved.
    Refused(String),
    /// The target's live request lost its parked state, and ends with this:
    /// the engine holds nothing for it.
    Lost(GenError),
}

/// A request whose prompt runs in parts, at most one a round ([`Prompt`]).
struct Prompting {
    a: Active,
    plan: Prompt,
    /// Its place among the prompts in parts ([`Worker::next_turn`]).
    turn: u64,
}

struct Worker {
    slot: Slot,
    sh: Arc<Shared>,
    /// The requests running, in the order they took their slots.
    active: Vec<Active>,
    /// The requests whose prompts run in parts, in the order of their turns
    /// ([`Worker::part`]); none is in a decode round until its prompt ends.
    prompting: Vec<Prompting>,
    /// The actions that go on over rounds, in the order of their turns ([`Acted::more`]).
    resuming: Vec<Resuming>,
    /// The slots an orderly stop found between two parts of a call cut at the
    /// engine's passes ([`Worker::halt`]).
    mid_prompt: Vec<usize>,
    /// How the engine lets a prompt be cut ([`Pace::of`]); `None` when its
    /// slots take it in turns, where it holds one request's sequence at a
    /// time.
    yields: Option<Pace>,
    turns: Option<Turns>,
    /// The slots whose requests ended since the round's last seal
    /// ([`Worker::seal_ended`]).
    ended: Vec<usize>,
    /// The engine's waits when the thread began serving: `/metrics`' wait
    /// totals count from it.
    waits_from: Waits,
    /// The clock of the cache time to live over the slots' held sequences;
    /// `None` without one, when nothing here ever runs.
    idle: Option<Idle>,
    /// What `GET /cache` shows of the slots, read at each pass of the loop.
    seen: Seen,
    /// [`Slot::cache_changes`] when the view was last published.
    view_at: u64,
}

/// When each slot's held sequence began to idle: the cache time to live's
/// clock for what a free slot holds, read from the board at each pass of the
/// thread's loop ([`Idle::observe`]). A slot is idle while it is free and
/// holds positions; a request or an action that used it since the last
/// reading starts the clock again, however short it ran.
struct Idle {
    ttl: Duration,
    /// Per slot: the board's release count the clock was read at, and the
    /// time of that reading; `None` while the slot is busy or empty.
    since: Vec<Option<(u64, Instant)>>,
    /// Per slot: its sequence is past the time to live and could not be
    /// reserved to be dropped (a request waited, or a turn is running), so
    /// the request that takes the slot drops it first
    /// ([`Worker::drop_stale`]): nothing is served from a sequence past its
    /// time to live, as no cached state is. The value is the slot's release
    /// count at the deferral, which names the sequence that fell due: the
    /// flag lasts while the slot is not released, however the board shows it
    /// (a request admitted to it, waiting its turn, shows it running), and a
    /// release (a save, a restore, an erase, a clear) ends it.
    stale: Vec<Option<u64>>,
}

impl Idle {
    fn new(ttl: Duration, slots: usize) -> Idle {
        Idle {
            ttl,
            since: vec![None; slots],
            stale: vec![None; slots],
        }
    }

    /// Reads the slots at `now`: `read(i)` is whether slot `i` is free, the
    /// positions it holds and the board's count of its releases
    /// ([`crate::sched::SlotState::last_used`]). A free slot that holds
    /// positions starts its clock at its first reading, and again at any
    /// reading that finds it released since the one before.
    ///
    /// A reading that finds a slot released since the deferral takes the
    /// slot's stale flag ([`Idle::defer`]): what fell due is no longer what
    /// the slot holds, as after a save, a restore, an erase or a clear that
    /// ran on the slot. A reading that finds the slot busy takes nothing: a
    /// request admitted to a due slot that waits its turn is not a release,
    /// and the sequence is still the one that fell due.
    fn observe(&mut self, now: Instant, read: impl Fn(usize) -> (bool, usize, u64)) {
        for (i, since) in self.since.iter_mut().enumerate() {
            let (free, held, used) = read(i);
            *since = match (free && held > 0, *since) {
                (false, _) => None,
                (true, Some((u, t))) if u == used => Some((u, t)),
                (true, _) => Some((used, now)),
            };
            if self.stale[i].is_some_and(|at| at != used) {
                self.stale[i] = None;
            }
        }
    }

    /// The slots whose sequences have idled the time to live by `now`.
    fn due(&self, now: Instant) -> Vec<usize> {
        self.since
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_some_and(|(_, t)| now.saturating_duration_since(t) >= self.ttl))
            .map(|(i, _)| i)
            .collect()
    }

    /// When the first sequence is due; `None` while no slot holds one idle.
    fn next(&self) -> Option<Instant> {
        self.since
            .iter()
            .flatten()
            .filter_map(|&(_, t)| t.checked_add(self.ttl))
            .min()
    }

    /// `slot`'s drop was refused: its clock starts again at `now`, so `next`
    /// is not left in the past with the thread asking again at once.
    fn restart(&mut self, slot: usize, now: Instant) {
        if let Some((u, _)) = self.since[slot] {
            self.since[slot] = Some((u, now));
        }
    }

    /// `slot`'s sequence is past the time to live and is left to the request
    /// that takes the slot, which drops it first ([`Idle::take_stale`]). The
    /// clock is not restarted: the sequence is due, and is reserved as soon as
    /// nothing keeps its drop from running.
    fn defer(&mut self, slot: usize) {
        self.stale[slot] = self.since[slot].map(|(used, _)| used);
    }

    /// Whether `slot`'s sequence is past the time to live and its request is
    /// to drop it first; the sequence is then gone from the clock. Only while
    /// the slot holds positions (`held`) and has not been released since the
    /// deferral (`used`, the board's count of its releases now).
    fn take_stale(&mut self, slot: usize, held: usize, used: u64) -> bool {
        let stale = self.stale[slot].take() == Some(used) && held > 0;
        if stale {
            self.since[slot] = None;
        }
        stale
    }

    /// A release that served no request (its client left, or the engine
    /// could not take it): `slot`'s count went from `before` to `after`, and
    /// the flag it carried goes with the slot, since the sequence that fell
    /// due is still what the slot holds.
    fn carry(&mut self, slot: usize, before: u64, after: u64) {
        if self.stale[slot] == Some(before) {
            self.stale[slot] = Some(after);
        }
    }

    /// Whether `slot`'s sequence is flagged as the one that fell due, with
    /// the slot's release count at `used`.
    fn is_stale(&self, slot: usize, used: u64) -> bool {
        self.stale[slot] == Some(used)
    }

    /// `slot`'s drop was reserved: it holds nothing from here.
    fn dropped(&mut self, slot: usize) {
        self.since[slot] = None;
        self.stale[slot] = None;
    }
}

/// When each slot's held sequence began to idle, for what `GET /cache` shows
/// ([`CacheView::slots`]): [`Idle`]'s reading without the time to live behind
/// it, so a server with none shows idle times too. A slot no request runs is
/// read from the board at each pass of the thread's loop ([`Seen::observe`])
/// with the positions it holds and the board's release count; the clock is
/// read only at a reading that finds either changed.
struct Seen {
    /// Per slot: the positions it held, the release count and the time of the
    /// reading that found them; `None` while a request runs on it.
    since: Vec<Option<(usize, u64, Instant)>>,
    /// A reading changed since the view was last published.
    changed: bool,
}

impl Seen {
    fn new(slots: usize) -> Seen {
        Seen {
            since: vec![None; slots],
            changed: true,
        }
    }

    /// Reads the slots: `read(i)` is whether no request runs on slot `i`, the
    /// positions it holds and the board's count of its releases.
    fn observe(
        &mut self,
        mut clock: impl FnMut() -> Instant,
        read: impl Fn(usize) -> (bool, usize, u64),
    ) {
        let mut now = None;
        for (i, since) in self.since.iter_mut().enumerate() {
            let (rests, held, used) = read(i);
            let next = match (rests, *since) {
                (false, _) => None,
                (true, Some((h, u, t))) if h == held && u == used => Some((h, u, t)),
                (true, _) => Some((held, used, *now.get_or_insert_with(&mut clock))),
            };
            self.changed |= next != *since;
            *since = next;
        }
    }

    /// The slots as the view holds them.
    fn view(&self) -> Vec<SlotHeld> {
        self.since
            .iter()
            .map(|s| SlotHeld {
                tokens: s.map_or(0, |(h, _, _)| h),
                idle_since: s.filter(|&(h, _, _)| h > 0).map(|(_, _, t)| t),
            })
            .collect()
    }
}

/// `slot`'s held sequence of `n` positions dropped for idling `ttl`: counted
/// for `/metrics` and said on stderr.
fn note_seq_expired(sh: &Shared, slot: usize, n: usize, ttl: Duration) {
    relock(&sh.stats).n_seq_expired_total += 1;
    sh.note(format!(
        "bloomery-serve: slot {slot}: the {n} positions it held idled {} s, the cache time to \
         live: dropped",
        ttl.as_secs_f64()
    ));
}

/// `slot`'s held sequence dropped through [`Slot::erase`], the reset the
/// `erase` slot action runs, once the board has reserved the slot.
fn expire_action(sh: &Arc<Shared>, slot: usize, ttl: Duration) -> Action {
    let sh = Arc::clone(sh);
    Action::new(
        Box::new(move |s: &mut Slot| match s.erase() {
            Ok(n) => {
                note_seq_expired(&sh, slot, n, ttl);
                Acted {
                    failure: None,
                    reply: Box::new(|| {}),
                    more: None,
                }
            }
            Err(e) => Acted {
                failure: Some(e),
                reply: Box::new(|| {}),
                more: None,
            },
        }),
        true,
    )
}

/// The board's free slots, for a call the engine has no memory for
/// ([`Slot::idle`]).
struct BoardIdle(Arc<Shared>);

impl IdleSlots for BoardIdle {
    fn free(&self) -> Vec<usize> {
        relock(&self.0.board).longest_free()
    }

    fn take(&self, slot: usize) -> bool {
        relock(&self.0.board).take_free(slot)
    }

    fn give_back(&self, slot: usize, positions: usize) {
        relock(&self.0.board).put_free(slot, positions);
    }
}

/// [`Slot::idle`] of a server whose slots each keep a sequence of their own on
/// the engine.
fn idle_of(sh: &Arc<Shared>) -> Box<dyn IdleSlots> {
    Box::new(BoardIdle(Arc::clone(sh)))
}

/// What the server states before its engine thread runs, so a read right
/// after [`crate::Server::spawn`] finds it: the cache time to live, and the
/// cache view with the policy and no state yet.
pub(crate) fn announce(slot: &Slot, sh: &Shared) {
    let (limit_bytes, used_bytes, entries) = slot.cache_states();
    let ttl = slot.cache_ttl();
    let mut s = relock(&sh.stats);
    s.cache_ttl_s = ttl.map_or(0.0, |t| t.as_secs_f64());
    s.cache = CacheView {
        limit_bytes,
        used_bytes,
        ttl,
        entries,
        slots: vec![SlotHeld::default(); slot.slots()],
        gave_back: slot.engine.gave_back_bytes(),
    };
}

/// Runs the engine thread until the engine fails, the thread panics or the
/// server stops. The loop's end is the server's, and the process exit
/// reclaims the engine: the thread never drops it, nor the slots' states
/// the engine saved. Their Drop frees through the device driver, and a
/// driver call made while the exit tears the driver's libraries down can
/// corrupt the process's heap. What the Drop would tell other processes
/// the thread tells them itself, before the loop's end is published
/// ([`crate::Engine::close`]).
pub(crate) fn serve(mut slot: Slot, sh: Arc<Shared>) {
    let n = relock(&sh.board).slots().len();
    let turns = slot.engine.turns().map(|park| {
        *relock(&sh.turns) = Some(vec![Turn::Idle; n]);
        relock(&sh.stats).park_budget = match park {
            Park::States { budget } => budget,
            Park::Ids => 0,
        };
        Turns {
            table: ParkTable::new(park, n),
            on: 0,
            running: None,
            turn_from: 0,
            pending: Vec::new(),
            deferred: Vec::new(),
            stuck: false,
            clock: 0,
            batches: 0,
        }
    });
    let yields = if turns.is_some() {
        None
    } else {
        slot.engine_pace()
    };
    slot.idle = turns.is_none().then(|| idle_of(&sh));
    let waits_from = slot.engine.waits();
    let idle = slot.cache_ttl().map(|ttl| Idle::new(ttl, n));
    let view_at = slot.cache_changes();
    let mut w = Worker {
        slot,
        sh: Arc::clone(&sh),
        active: Vec::new(),
        prompting: Vec::new(),
        resuming: Vec::new(),
        mid_prompt: Vec::new(),
        yields,
        turns,
        ended: Vec::new(),
        waits_from,
        idle,
        seen: Seen::new(n),
        view_at,
    };
    let ran = panic::catch_unwind(AssertUnwindSafe(|| {
        if w.turns.is_some() {
            w.run_turns();
        } else {
            w.run();
        }
    }));
    let adopted = match ran {
        Ok(()) => None,
        Err(p) => sh.record_fatal(EngineFailure {
            engine: "unknown: its thread panicked".to_owned(),
            error: format!("the engine thread panicked: {}", panic_text(&*p)),
        }),
    };
    // The loop is out: the halted requests' channels are closed, the engine is open. An orderly stop keeps
    // the cache for the next start here, and nothing else does ([`crate::api::restartcache`]).
    sh.left_loop();
    if adopted.is_none()
        && sh.stopped()
        && let Some(plan) = sh.keep.get()
    {
        let budget = w.slot.cache_budget();
        crate::api::restartcache::keep(&sh, plan, budget, || w.keep_gather(budget));
    }
    // What the thread still holds is answered with what ended the loop, then
    // the engine closed: the processes serving part of the load told it
    // ended, the records of its last requests printed.
    w.close();
    if let Err(e) = w.slot.engine.close() {
        eprintln!("bloomery-serve: closing the engine: {e}");
    }
    // The stop's wait on the loop ends here: past this point the thread
    // calls the engine no more, and the engine and the slots' saved states
    // stay for the process exit.
    sh.end_loop();
    std::mem::forget(w);
    sh.end_on(adopted);
}

/// `a`'s call of `need` on its slot alone, the round's only call of it:
/// a select, then the step, the drafted pass or the sampled pass.
fn call_alone(slot: &mut Slot, a: &mut Active, need: Need) -> Result<(), CallError> {
    slot.select(a.slot)?;
    match need {
        Need::Step(t) => a.job.step(slot, t),
        Need::Advance(t) => slot.advance(t, a.job.kept_mut()).map(|d| a.job.advanced(d)),
        Need::Sampled(t) => a.job.advance_sampled(slot, t),
        Need::Fill => unreachable!("a round of fills alone makes no decode call"),
        Need::Done => unreachable!("a finished request left the running ones"),
    }
}

/// The sink a request's generation writes to: its channel.
fn sink_of(events: &Events) -> impl FnMut(Event<'_>) -> io::Result<()> + '_ {
    |ev| {
        let m = match ev {
            Event::Prompt(t) => Msg::Prompt(t.clone()),
            Event::Text(text, specials, t) => {
                Msg::Text(text.to_owned(), specials.to_vec(), t.clone())
            }
        };
        events.send(m)
    }
}

/// The tick a request's generation calls after every token: its slot's view,
/// and a progress line on the server's stderr once its generation passed
/// another [`NOTE_S`] seconds. The due check is the generation's own clock
/// against the lines printed: no lock, no allocation and no formatting but
/// the line's own.
fn tick_of<'a>(
    sh: &'a Shared,
    slot: usize,
    name: &'a ReqName,
    noted: &'a mut usize,
) -> impl FnMut(&Timings) + 'a {
    move |t| {
        if note_due(*noted, t) {
            *noted = intervals(t);
            sh.note(progress_line(name, t));
        }
        let mut b = relock(&sh.board);
        let v = b.view_mut(slot);
        v.n_decoded = t.predicted_n;
        v.n_past = t.n_past;
    }
}

/// Whether the generation crossed its next progress line: one every
/// [`NOTE_S`] seconds of generation, counted from the generation's start, so
/// a generation that stalls skips to the next multiple rather than printing
/// a run of lines when it resumes.
fn note_due(noted: usize, t: &Timings) -> bool {
    intervals(t) > noted
}

/// The whole [`NOTE_S`] intervals the generation has run.
fn intervals(t: &Timings) -> usize {
    (t.predicted_ms / (NOTE_S * 1e3)).floor() as usize
}

/// `n` ids over `ms` as a rate, one decimal; `-` over no time.
fn ids_rate(n: usize, ms: f64) -> String {
    if ms > 0.0 {
        format!("{:.1}", rate(n as u64, ms))
    } else {
        "-".to_owned()
    }
}

/// One phase of a request as its stderr lines print it: `<n> ids[ (<reused>
/// reused)] in <s> s, <rate> ids/s`, the seconds to two decimals.
fn phase(n: usize, ms: f64, reused: Option<usize>) -> String {
    let reuse = reused.map_or(String::new(), |c| format!(" ({c} reused)"));
    format!(
        "{n} ids{reuse} in {:.2} s, {} ids/s",
        ms / 1e3,
        ids_rate(n, ms)
    )
}

/// The request's own part of its stderr lines: `<id> <path>`, the choice's
/// index after the id for one choice of several.
pub(crate) fn req_tag(name: &ReqName) -> String {
    if name.choices > 1 {
        format!("{}.{} {}", name.id, name.choice, name.route)
    } else {
        format!("{} {}", name.id, name.route)
    }
}

/// The finish line, the one stderr line a request's end prints: its prompt
/// and generated phases, its stop cause, where its context stands, and, for
/// a request that followed a program (a forced or watched tool call, a JSON
/// reply), the arm it took and how many of a watched call's picks the program
/// overruled the model at ([`crate::genloop::Jump::overruled`]), and, where the output-language filter's answer carries
/// a broken sequence, `output_lang cut <n>` ([`Timings::script_cut`]).
fn finish_line(name: &ReqName, t: &Timings, cause: &str) -> String {
    let arm = match &t.jump {
        Some(j) if j.arm => "; constrained jump",
        Some(_) => "; constrained step",
        None => "",
    };
    let over = match t.jump.and_then(|j| j.overruled) {
        None | Some(0) => String::new(),
        Some(n) => format!(", {n} overruled"),
    };
    let cut = match t.script_cut {
        0 => String::new(),
        n => format!("; output_lang cut {n}"),
    };
    format!(
        "bloomery-serve: request {}: prompt {}; generated {}; stop {cause}; ctx {}/{}{arm}{over}{cut}",
        req_tag(name),
        phase(t.prompt_n, t.prompt_ms, Some(t.cache_n)),
        phase(t.predicted_n, t.predicted_ms, None),
        t.n_past,
        t.n_ctx
    )
}

/// The line a request whose sequence ended inside the think span prints after its finish line
/// (`Timings::think_open`): its slot, the ids it generated and the characters of reasoning the
/// span held. The reply holds reasoning only, and its finish reason is `stop`.
fn think_open_line(name: &ReqName, slot: usize, t: &Timings) -> String {
    format!(
        "bloomery-serve: request {}: slot {slot}: the sequence ended inside the think span, after \
         {} generated ids, {} characters of reasoning: no answer and no tool call (finish_reason \
         stop, timings think_open)",
        req_tag(name),
        t.predicted_n,
        t.think_chars
    )
}

/// The progress line, while one request generates past an interval.
fn progress_line(name: &ReqName, t: &Timings) -> String {
    format!(
        "bloomery-serve: request {}: generating, {}; ctx {}/{}",
        req_tag(name),
        phase(t.predicted_n, t.predicted_ms, None),
        t.n_past,
        t.n_ctx
    )
}

impl Worker {
    /// The rounds: the actions, the starts, one part of the prompts that run in
    /// parts ([`Worker::part`]) and one decode round. The stop is read before each of the round's
    /// actions, starts and planned calls and before its decode round, so the
    /// thread leaves within the one the stop arrives in (a start runs its
    /// prompt in one go unless it is planned); what the round had not run
    /// yet ends with the halt.
    fn run(&mut self) {
        'rounds: loop {
            if self.expire_idle().is_err() {
                return;
            }
            let (actions, admitted) = {
                let mut b = relock(&self.sh.board);
                loop {
                    Worker::reserve_stale(
                        &mut self.idle,
                        |i| self.slot.held_of(i).len(),
                        &self.sh,
                        &mut b,
                        Instant::now,
                        false,
                    );
                    Worker::watch(&mut self.seen, |i| self.slot.held_of(i).len(), &b);
                    let actions = b.take_actions();
                    let admitted = b.admit(|i| self.slot.held_of(i), None);
                    if !actions.is_empty()
                        || !admitted.is_empty()
                        || !self.active.is_empty()
                        || !self.prompting.is_empty()
                        || !self.resuming.is_empty()
                        || self.sh.stopped()
                    {
                        break (actions, admitted);
                    }
                    if self.view_stale() {
                        drop(b);
                        self.publish_cache();
                        b = relock(&self.sh.board);
                        continue;
                    }
                    let timed_out;
                    (b, timed_out) = self.park(b);
                    if timed_out {
                        continue 'rounds;
                    }
                }
            };
            for (what, a) in actions {
                if self.sh.stopped() {
                    return self.halt();
                }
                if self.act(what, a, false).is_err() {
                    return;
                }
            }
            for (slot, held, sub) in admitted {
                if self.sh.stopped() {
                    return self.halt();
                }
                if self.start(slot, &held, sub).is_err() {
                    return;
                }
                self.pump_ready();
            }
            if self.part().is_err() {
                return;
            }
            if self.sh.stopped() {
                return self.halt();
            }
            if self.step().is_err() {
                return;
            }
            self.pump_ready();
            if self.seal_ended().is_err() {
                return;
            }
            self.publish_waits();
        }
    }

    /// The idle wait on the board: until work arrives, or, with a cache time
    /// to live and something that can expire, until the first expiry too.
    /// Returns the guard again and whether the timer ran out. Without a time
    /// to live this is the plain wait, with no timer and no clock read, and
    /// `false`.
    fn park<'a>(
        &self,
        b: MutexGuard<'a, Board<Submit, Action>>,
    ) -> (MutexGuard<'a, Board<Submit, Action>>, bool) {
        let left = if self.idle.is_some() {
            self.expiry_after(Instant::now())
        } else {
            None
        };
        match left {
            None => (
                self.sh.work.wait(b).unwrap_or_else(|e| e.into_inner()),
                false,
            ),
            Some(left) => {
                let (b, t) = self
                    .sh
                    .work
                    .wait_timeout(b, left)
                    .unwrap_or_else(|e| e.into_inner());
                (b, t.timed_out())
            }
        }
    }

    /// How long from `now` until the first state or sequence the time to live
    /// drops: the prompt cache's next expiry or the first idle slot's,
    /// whichever is sooner, zero when it has passed. `None` with no time to
    /// live, or when nothing is cached and no free slot holds a sequence:
    /// there is nothing to wake for.
    fn expiry_after(&self, now: Instant) -> Option<Duration> {
        let idle = self.idle.as_ref()?;
        let next = [self.slot.next_cache_expiry(now), idle.next()]
            .into_iter()
            .flatten()
            .min()?;
        Some(next.saturating_duration_since(now))
    }

    /// The prompt-cache states idle for the time to live leave, and the
    /// `/metrics` count follows. Nothing, and no clock read, without a time
    /// to live; with one a pass costs the clock and a look at the cache, and
    /// the engine is called only when a state is due.
    fn expire_idle(&mut self) -> Result<(), Dead> {
        if self.idle.is_none() {
            return Ok(());
        }
        let now = Instant::now();
        if !self.slot.cache_due(now) {
            return Ok(());
        }
        if let Err(e) = self.slot.expire_cache(now) {
            let f = self.fail(&e);
            return Err(self.end(f));
        }
        self.publish_waits();
        Ok(())
    }

    /// Reserves each free slot whose held sequence has idled the cache time to
    /// live as an action that drops it ([`expire_action`]): the board gives it
    /// to the engine thread with the other actions, and the slot is held
    /// until it runs, so no request takes it between. Without a time to live
    /// nothing happens and `clock` is not read.
    ///
    /// A due slot that cannot be reserved now is left to the request that
    /// takes it, which drops the sequence before its prompt
    /// ([`Idle::defer`], [`Worker::drop_stale`]), so that no request is served
    /// from a sequence past the time to live, as none is from a cached state
    /// (`reuse` drops those first): a request waits (the board reserves
    /// no slot ahead of a waiter, and the waiter takes a free slot in the
    /// same pass), or `defer` is set because the slots take turns and one is
    /// running: the reservation would keep the slot from every request until
    /// the running one ends. Any other refusal (the engine failed) starts the
    /// slot's clock again.
    fn reserve_stale<R>(
        idle: &mut Option<Idle>,
        held: impl Fn(usize) -> usize,
        sh: &Arc<Shared>,
        b: &mut Board<R, Action>,
        clock: impl FnOnce() -> Instant,
        defer: bool,
    ) {
        let Some(idle) = idle else {
            return;
        };
        let now = clock();
        idle.observe(now, |i| {
            let s = &b.slots()[i];
            (s.state == Use::Free, held(i), s.last_used)
        });
        for i in idle.due(now) {
            if defer {
                idle.defer(i);
                continue;
            }
            match b.reserve(Reserve::One(i), expire_action(sh, i, idle.ttl)) {
                Ok(()) => idle.dropped(i),
                Err(Refusal::Busy) if b.slots()[i].state == Use::Free => idle.defer(i),
                Err(_) => idle.restart(i, now),
            }
        }
    }

    /// `slot`'s sequence dropped for its age before the request that took it
    /// starts, when the sequence was past the time to live and could not be
    /// reserved ([`Worker::reserve_stale`]). Counted and said as the
    /// reserved drop is. Nothing without a time to live or for a sequence
    /// still inside it.
    fn drop_stale(&mut self, slot: usize) -> Result<(), EngineError> {
        let Some(idle) = &mut self.idle else {
            return Ok(());
        };
        let used = relock(&self.sh.board).slots()[slot].last_used;
        if !idle.take_stale(slot, self.slot.held_of(slot).len(), used) {
            return Ok(());
        }
        let ttl = idle.ttl;
        let n = self.slot.drop_idle()?;
        note_seq_expired(&self.sh, slot, n, ttl);
        Ok(())
    }

    /// [`Worker::drop_stale`] for a request that took `slot` and ended before
    /// it ran: only a sequence that fell due, and only then is the engine
    /// called. An engine failure is fatal.
    fn drop_stale_unrun(&mut self, slot: usize) -> Result<(), Dead> {
        let used = relock(&self.sh.board).slots()[slot].last_used;
        if !self
            .idle
            .as_ref()
            .is_some_and(|idle| idle.is_stale(slot, used))
        {
            return Ok(());
        }
        match self.slot.select(slot).and_then(|()| self.drop_stale(slot)) {
            Ok(()) => Ok(()),
            Err(e) => {
                let f = self.fail(&e);
                Err(self.end(f))
            }
        }
    }

    /// Frees `slot` of a request that took it and did not run (its client
    /// left, or the engine could not park the request on it): the release
    /// moves the slot's count, and a due sequence's flag moves with it
    /// ([`Idle::carry`]), since nothing was served from the sequence.
    fn release_unrun(&mut self, slot: usize) {
        let mut b = relock(&self.sh.board);
        let before = b.slots()[slot].last_used;
        b.release(slot);
        let after = b.slots()[slot].last_used;
        drop(b);
        if let Some(idle) = &mut self.idle {
            idle.carry(slot, before, after);
        }
    }

    /// The slots whose requests ended this round hand their states to the
    /// prompt cache ([`Slot::seal`]): an engine that copies on a stream of
    /// its own begins each copy here, after the round's step and before any
    /// request is admitted to the slot, so the next request that cuts the
    /// slot finds its state saved, unless the tail rule skips it, which asks
    /// how many requests wait ([`Slot::set_queued`]). An engine failure is
    /// fatal.
    fn seal_ended(&mut self) -> Result<(), Dead> {
        for slot in std::mem::take(&mut self.ended) {
            if self.sh.stopped() {
                break;
            }
            if self.slot.tail_on() {
                self.slot.set_queued(relock(&self.sh.board).waiting());
            }
            if let Err(e) = self.slot.seal(slot) {
                let f = self.fail(&e);
                return Err(self.end(f));
            }
        }
        Ok(())
    }

    /// Records an engine failure ([`Shared::record_fatal`]): unless an
    /// earlier failure ended the server, `/health` and every later request
    /// see it, and what waits is refused with it.
    fn fail(&mut self, e: &EngineError) -> Option<EngineFailure> {
        self.sh.record_fatal(EngineFailure {
            engine: self.slot.engine.describe(),
            error: e.to_string(),
        })
    }

    /// Ends the server once the requests that met the failure have their
    /// answers.
    fn end(&self, adopted: Option<EngineFailure>) -> Dead {
        self.sh.end_on(adopted);
        Dead
    }

    /// The engine thread's orderly end, what [`Shared::begin_stop`] ordered,
    /// without touching the engine again. Every request and action the
    /// thread holds or the board queues has its channel closed here, before
    /// the loop's end ([`Shared::end_loop`]) the stop waits for: the queued
    /// ones, the running ones, those between their prompt's calls, and under
    /// turns the parked, the pending and the deferred actions. Each HTTP
    /// thread then answers with the stop's cause ([`crate::api::engine_gone`]),
    /// the queued requests' answer: a stream already open ends with its error
    /// event, any other request is the 503. The requests that ran have their
    /// counters booked, as an ended request's are; their slots stay as they
    /// stood, so `/health` and `/slots` show the server as the stop found it.
    /// Nothing failed: no engine error is recorded, and no end is sent — the
    /// stop's sender already did. A slot between two parts of a call cut at
    /// the engine's passes ([`Pace::Passes`]) is noted for the keep, which
    /// takes it back to what the engine keeps ahead of its snapshot
    /// ([`Worker::keep_gather`]); a server that keeps nothing leaves it so.
    fn halt(&mut self) {
        let cause = relock(&self.sh.stopping).clone().expect(
            "the stop's cause: Shared::begin_stop sets it before it stores the stop flag this \
             halt was read from",
        );
        drop(relock(&self.sh.board).kill(&cause));
        let held = self
            .active
            .iter()
            .chain(self.prompting.iter().map(|p| &p.a));
        for a in held {
            self.book(a, Ending::Stopped, None);
        }
        if let Some(Pace::Passes(_)) = self.yields {
            let actions = self.resuming.iter().filter_map(|r| match r.what {
                Reserve::One(i) => Some(i),
                Reserve::All | Reserve::Cache => None,
            });
            self.mid_prompt = (self.prompting.iter().map(|p| p.a.slot))
                .chain(actions)
                .collect();
        }
        self.close();
    }

    /// What the orderly stop keeps for the next start ([`crate::api::restartcache`]): every slot's state, the named
    /// caches, and the prompt cache's budget. The slots' copies are begun here and land in the writer
    /// ([`Saveable::copy`]); no request runs, so no slot is reserved. A slot the stop found between two parts
    /// of a prompt's call goes back to what the engine keeps before its copy ([`Worker::halt`]), so the file
    /// has what the slot held ahead of that call. Under turns the slot the engine
    /// holds is snapshotted and every other slot's parked state is shared as it is.
    fn keep_gather(&mut self, budget: u64) -> crate::api::restartcache::Gather {
        use crate::api::restartcache::why;
        let t = Instant::now();
        let mut g = crate::api::restartcache::Gather {
            slots: Vec::new(),
            left_out: Vec::new(),
            named: Vec::new(),
            unnamed: 0,
            budget,
            failed: None,
            gather_ms: 0.0,
        };
        for i in 0..self.slot.slots() {
            let got = match &self.turns {
                Some(turns) if turns.on != i => match turns.table.state_of(i) {
                    Some(state) => self
                        .slot
                        .parked_saveable(i, state)
                        .ok_or(SaveRefused::Empty(i)),
                    None if turns.table.ids_only(i) => {
                        Err(SaveRefused::Unsupported("a state parked as its ids alone"))
                    }
                    None => Err(SaveRefused::Empty(i)),
                },
                _ => (self.slot).keep_snapshot(i, self.mid_prompt.contains(&i)),
            };
            match got {
                Ok(it) => g.slots.push((i, it)),
                // Nothing held: nothing a file can keep.
                Err(SaveRefused::Empty(_)) => {}
                Err(SaveRefused::Fatal(e)) => {
                    g.failed = Some(e.to_string());
                    break;
                }
                Err(r) => g.left_out.push(format!("slot {i}: {}", why(&r))),
            }
        }
        if let Ok((named, unnamed)) = self.slot.cache_for_save(None) {
            (g.named, g.unnamed) = (named, unnamed);
        }
        g.gather_ms = ms_since(t);
        g
    }

    /// Drops every request and action the thread holds, which closes their
    /// channels: the running ones, those between their prompt's calls, and
    /// under turns the pending ones and the deferred actions. Each HTTP thread
    /// then answers with what ended the loop ([`crate::api::engine_gone`]).
    fn close(&mut self) {
        self.active.clear();
        self.prompting.clear();
        self.resuming.clear();
        if let Some(t) = &mut self.turns {
            t.pending.clear();
            t.deferred.clear();
        }
    }

    /// `off`: the action drops its slot's state while the engine holds
    /// another's ([`Action::drops`]); the slot is selected off the engine.
    fn act(&mut self, what: Reserve, a: Action, off: bool) -> Result<(), Dead> {
        let run = match a.kind {
            ActionKind::Run(run) => run,
            ActionKind::Release { key, tx } => return self.release_action(key, tx),
        };
        if let Reserve::One(i) = what
            && let Err(e) = if off {
                self.slot.select_off(i)
            } else {
                self.slot.select(i)
            }
        {
            let f = self.fail(&e);
            return Err(self.end(f));
        }
        self.slot.pace = self.pace();
        let acted = run(&mut self.slot);
        self.settle(what, acted)
    }

    /// `POST /cache/release` on the engine thread (`Reserve::Cache`): drops
    /// unpinned prompt-cache states claimed only by `key` ("claims + one
    /// trunk"), erases idle slots whose last writer carries `key` (taking the
    /// same `Slot::erase` reset path that `--kv-giveback reset` hooks), and
    /// marks any busy slot owned by `key` for deferred release when it frees.
    fn release_action(
        &mut self,
        key: String,
        tx: mpsc::Sender<Result<Value, EngineError>>,
    ) -> Result<(), Dead> {
        let dropped = match self.slot.release_prompt_cache(&key) {
            Ok(d) => d,
            Err(e) => {
                let f = self.fail(&e);
                let _ = tx.send(Err(e));
                return Err(self.end(f));
            }
        };
        let released_states = dropped.len();
        let freed_host_bytes: u64 = dropped.iter().map(|d| d.bytes).sum();
        let mut released_slots: usize = 0;
        let mut freed_positions: usize = 0;
        let mut pending: usize = 0;
        let gave_before = self.slot.engine.gave_back_bytes();

        let free: Vec<bool> = {
            let b = relock(&self.sh.board);
            b.slots().iter().map(|s| s.state == Use::Free).collect()
        };
        let mut erased_slots: Vec<usize> = Vec::new();
        for (i, &is_free) in free.iter().enumerate() {
            if self.slot.slot_key(i) != Some(key.as_str()) {
                continue;
            }
            if !is_free {
                self.slot.set_pending_release(i, key.clone());
                pending += 1;
                continue;
            }
            let erased = self.erase_released_slot(i);
            match erased {
                Ok(n) => {
                    if let Some(idle) = &mut self.idle {
                        idle.dropped(i);
                    }
                    erased_slots.push(i);
                    if n > 0 {
                        released_slots += 1;
                        freed_positions += n;
                    }
                }
                Err(e) => {
                    let f = self.fail(&e);
                    let _ = tx.send(Err(e));
                    return Err(self.end(f));
                }
            }
        }
        let gave_back = self
            .slot
            .engine
            .gave_back_bytes()
            .map(|after| after.saturating_sub(gave_before.unwrap_or(0)));
        {
            let mut b = relock(&self.sh.board);
            for i in erased_slots {
                self.show_held(&mut b, i);
            }
            Worker::watch(&mut self.seen, |i| self.slot.held_of(i).len(), &b);
        }
        {
            let mut s = relock(&self.sh.stats);
            s.n_cache_releases_total += 1;
            s.n_cache_released_states_total += released_states as u64;
            s.n_cache_released_bytes_total += freed_host_bytes;
            s.n_slot_released_total += released_slots as u64;
            s.n_slot_positions_released_total += freed_positions as u64;
        }
        self.publish_waits();
        let _ = tx.send(Ok(serde_json::json!({
            "released": {
                "states": released_states,
                "slots": released_slots,
            },
            "freed": {
                "host_bytes": freed_host_bytes,
                "slot_positions": freed_positions,
            },
            "gave_back": gave_back,
            "pending": pending,
        })));
        Ok(())
    }

    /// Erases slot `i` for a session cache release, preserving one unclaimed
    /// trunk in the prompt cache first if none covers its prefix yet. Under
    /// turns, a slot parked off the engine is cleared without calling
    /// `select_slot` over a running turn.
    fn erase_released_slot(&mut self, i: usize) -> Result<usize, EngineError> {
        if let Some(turns) = &mut self.turns
            && turns.on != i
        {
            if let Some(state) = turns.table.state_of(i) {
                self.slot.save_parked_trunk_if_needed(i, state);
            }
            turns.table.take(i);
            relock(&self.sh.stats).parked_bytes = turns.table.bytes();
            return Ok(self.slot.clear_parked(i));
        }
        self.slot
            .select(i)
            .and_then(|()| self.slot.save_trunk_if_needed(i))
            .and_then(|()| self.slot.erase())
    }

    /// What an action's run left: its engine failure (fatal, the answer sent first), its next piece
    /// ([`Acted::more`], kept for the next round with the slots still reserved), or its end, the slots
    /// released and the answer sent. Slots that take turns run no round between pieces: an action there
    /// runs on to its end.
    fn settle(&mut self, what: Reserve, mut acted: Acted) -> Result<(), Dead> {
        loop {
            self.publish_waits();
            if let Some(e) = acted.failure {
                let f = self.fail(&e);
                (acted.reply)();
                return Err(self.end(f));
            }
            let Some(next) = acted.more.take() else {
                break;
            };
            if self.turns.is_none() {
                if let Reserve::One(i) = what {
                    // `/slots` shows the positions the action holds as its pieces run.
                    self.show_held(&mut relock(&self.sh.board), i);
                }
                let turn = self.next_turn();
                self.resuming.push(Resuming { what, next, turn });
                return Ok(());
            }
            acted = next(&mut self.slot);
        }
        {
            let mut b = relock(&self.sh.board);
            match what {
                Reserve::One(i) => {
                    self.show_held(&mut b, i);
                    b.release(i);
                }
                Reserve::All => {
                    for i in 0..b.slots().len() {
                        self.show_held(&mut b, i);
                        b.release(i);
                    }
                }
                // It took no slot: nothing to give back.
                Reserve::Cache => {}
            }
            Worker::watch(&mut self.seen, |i| self.slot.held_of(i).len(), &b);
        }
        // The view is current before the answer: a client that reads
        // `GET /cache` after it finds what the action did.
        self.publish_cache();
        (acted.reply)();
        Ok(())
    }

    /// The next piece of the action whose turn is first ([`Acted::more`], [`Worker::part`]). A piece's end
    /// releases the action's slots and sends its answer, or gives its next piece the last turn
    /// ([`Worker::settle`]); an engine error is fatal.
    fn resume(&mut self) -> Result<(), Dead> {
        let Resuming { what, next, .. } = self.resuming.remove(0);
        if let Reserve::One(i) = what
            && let Err(e) = self.slot.select(i)
        {
            let f = self.fail(&e);
            return Err(self.end(f));
        }
        let acted = next(&mut self.slot);
        self.settle(what, acted)
    }

    /// A request that took `slot`: its prompt (`held`, with its images'
    /// feeds), run now, or planned as calls cut as the engine says that
    /// [`Worker::part`] runs in turn ([`Worker::interleaves`]). A
    /// request whose client left is cancelled before anything runs, here or,
    /// when the slots take turns, in [`Worker::begin`] before the engine
    /// moves. Returns whether it runs on (an error ended it otherwise).
    fn start(&mut self, slot: usize, held: &Held, sub: Submit) -> Result<bool, Dead> {
        if self.turns.is_none()
            && (sub.client.check().is_err() || sub.events.send(Msg::Started(slot)).is_err())
        {
            relock(&self.sh.stats).n_cancelled_before_prompt_total += 1;
            // The request never read what the slot holds, and its release
            // would start the sequence's clock again and end the flag a due
            // one carries: a sequence past the time to live goes now.
            self.drop_stale_unrun(slot)?;
            relock(&self.sh.board).release(slot);
            return Ok(false);
        }
        let Submit {
            p,
            prompt,
            settings,
            media,
            sampler,
            events,
            name,
            client: _,
            cache,
        } = sub;
        *relock(&self.sh.board).view_mut(slot) = SlotView {
            id_task: name.id,
            prompt,
            settings,
            n_predict: p.n_predict,
            ..SlotView::default()
        };
        // The turns change with the view: `/slots` never shows the request
        // running with the counts of the one before it on the slot.
        if self.turns.is_some() {
            self.show_turns();
        }
        let n = held.ids.len();
        let mut job = Gen::new(&self.slot, sampler, n, &p);
        let kept = match self.slot.select(slot).and_then(|()| self.drop_stale(slot)) {
            Ok(()) => job.open(&mut self.slot, held, &p).and_then(|k| {
                // The state this request leaves is not copied when it started
                // from a named cache and did not ask to keep its end.
                self.slot
                    .set_from_named(slot, cache.as_ref().is_some_and(|c| !c.keep));
                match &cache {
                    Some(ask) => self
                        .slot
                        .check_named(ask, &k, p.cache_prompt)
                        .map(|()| k)
                        .map_err(GenError::Named),
                    None => Ok(k),
                }
            }),
            Err(e) => Err(GenError::Engine(e)),
        };
        let r = match kept {
            Ok(kept) => match self.interleaves(n + job.lead_len(), kept.cache_n) {
                Some(pace) => job
                    .plan(
                        &mut self.slot,
                        held.ids.clone(),
                        media,
                        kept,
                        pace,
                        p.return_progress,
                    )
                    .map(Some),
                None => job
                    .prompt_whole(
                        &mut self.slot,
                        &held.ids,
                        &media,
                        kept,
                        &p,
                        &mut sink_of(&events),
                    )
                    .map(|()| None),
            },
            Err(e) => Err(e),
        };
        let a = Active {
            slot,
            job,
            events,
            name,
            noted: 0,
            need: None,
            left: 0,
            batch: 0,
        };
        match r {
            Ok(None) => {
                self.active.push(a);
                Ok(true)
            }
            Ok(Some(plan)) => {
                let turn = self.next_turn();
                self.prompting.push(Prompting { a, plan, turn });
                Ok(true)
            }
            Err(GenError::Engine(e)) => {
                let f = self.fail(&e);
                self.end_request(a, Err(GenError::Engine(e)));
                Err(self.end(f))
            }
            Err(e) => {
                self.end_request(a, Err(e));
                Ok(false)
            }
        }
    }

    /// How a prompt call of `n` ids (the prompt and the answer's lead the call
    /// carries) whose cache kept `cache_n` is cut to run in parts: the engine
    /// names a way, another slot is busy ([`Worker::pace`]), and the call
    /// (`cache_n..n-1`) holds more ids than one that runs in one go.
    fn interleaves(&self, n: usize, cache_n: usize) -> Option<Pace> {
        interleaves(self.pace(), n, cache_n)
    }

    /// How prompts are cut now: the engine's way while another slot is
    /// generating, or has a prompt in parts, whose next part a prompt in one
    /// go would hold up to its own end ([`Slot::pace`]).
    fn pace(&self) -> Option<Pace> {
        let reading = !self.prompting.is_empty() || !self.resuming.is_empty();
        self.yields.filter(|_| reading || !self.active.is_empty())
    }

    /// The place behind every prompt in parts, a request's and an action's
    /// alike: where a new one starts and where one goes after a part of it.
    fn next_turn(&self) -> u64 {
        let prompts = self.prompting.iter().map(|p| p.turn);
        let actions = self.resuming.iter().map(|r| r.turn);
        prompts.chain(actions).max().map_or(0, |last| last + 1)
    }

    /// The round's one part: of the prompts that run in parts, the requests'
    /// and the actions', the next part of the one whose turn is first, which
    /// then goes behind the others. It runs after the starts and before the
    /// decode round ([`Worker::step`]), so between any two parts, of one
    /// prompt or of two, the busy slots have a round, and a prompt waits for
    /// at most one part of each other between two of its own. A stop read
    /// before it leaves every part to the halt ([`Worker::run`]).
    fn part(&mut self) -> Result<(), Dead> {
        if self.sh.stopped() {
            return Ok(());
        }
        let prompt = self.prompting.first().map(|p| p.turn);
        let action = self.resuming.first().map(|r| r.turn);
        match (prompt, action) {
            (Some(p), a) if a.is_none_or(|a| p < a) => self.prompt_part(),
            (_, Some(_)) => self.resume(),
            _ => Ok(()),
        }
    }

    /// The next call of the request's prompt whose turn is first
    /// ([`Worker::part`]). A prompt whose last call ran joins the
    /// running requests; a request whose client left ends, its slot freed
    /// with what the engine keeps of the calls run ([`Slot::end_parts`]),
    /// or emptied where the engine had no memory for the next one
    /// ([`Worker::end_request`]); an engine error is fatal, as at a start.
    fn prompt_part(&mut self) -> Result<(), Dead> {
        let Prompting { a, plan, .. } = &mut self.prompting[0];
        let r = match self.slot.select(a.slot) {
            Ok(()) => a
                .job
                .prompt_call(&mut self.slot, plan, &mut sink_of(&a.events)),
            Err(e) => Err(GenError::Engine(e)),
        };
        let slot = a.slot;
        let mut p = self.prompting.remove(0);
        match r {
            Ok(more) => {
                // `/slots` shows the prompt's positions as its calls run.
                relock(&self.sh.board).view_mut(slot).n_past = self.slot.held_of(slot).len();
                if more {
                    p.turn = self.next_turn();
                    self.prompting.push(p);
                } else {
                    self.active.push(p.a);
                    self.pump_ready();
                }
            }
            Err(GenError::Engine(e)) => {
                let f = self.fail(&e);
                self.end_request(p.a, Err(GenError::Engine(e)));
                return Err(self.end(f));
            }
            Err(e) => {
                let back = match p.plan.in_parts() {
                    true => self.slot.end_parts(),
                    false => Ok(()),
                };
                self.end_request(p.a, Err(e));
                if let Err(e) = back {
                    let f = self.fail(&e);
                    return Err(self.end(f));
                }
                relock(&self.sh.board).view_mut(slot).n_past = self.slot.held_of(slot).len();
            }
        }
        Ok(())
    }

    /// Takes every running request's tokens to its next engine call, and makes
    /// that call: one slot's alone, or every slot's in one.
    fn step(&mut self) -> Result<(), Dead> {
        let mut needs = Vec::with_capacity(self.active.len());
        let mut k = 0;
        while k < self.active.len() {
            let Some(need) = self.take_need(k) else {
                continue;
            };
            match need {
                Need::Fill => {
                    // A call of its own, like a prompt's: cut on the
                    // quantum's grid beside other busy slots. The request
                    // steps next round.
                    let quantum = self.yields.and_then(Pace::grid);
                    let quantum = quantum.filter(|_| self.active.len() > 1);
                    let a = &mut self.active[k];
                    let called = (self.slot.select(a.slot).map_err(CallError::from))
                        .and_then(|()| a.job.fill(&mut self.slot, quantum));
                    if let Err(e) = called {
                        self.failed(e)?;
                        continue;
                    }
                    // `/slots` shows the run's positions as its calls run.
                    tick_of(&self.sh, a.slot, &a.name, &mut a.noted)(a.job.timings());
                    if !self.hold_need(k) {
                        continue;
                    }
                    needs.push(Need::Fill);
                    k += 1;
                }
                need => {
                    needs.push(need);
                    k += 1;
                }
            }
        }
        let width = needs.iter().filter(|n| !matches!(n, Need::Fill)).count();
        if width == 0 {
            return Ok(());
        }
        let (started, before) = (Instant::now(), self.slot.engine.waits());
        let (ran, called) = self.call_round(needs);
        if ran > 0 {
            self.book_round(ran, started, before);
        }
        called.or_else(|e| self.failed(e))
    }

    /// What a failed call of the running requests ends: the one request whose
    /// slot the engine had no memory for and no idle slot could give any to
    /// ([`Slot::room_from_idle`]; [`Worker::end_request`] empties the slot),
    /// the others going on with the calls they still hold ([`Active::need`]);
    /// or, on the engine's own failure, all of them and the server.
    fn failed(&mut self, e: CallError) -> Result<(), Dead> {
        let full = match e {
            CallError::Engine(e) => return Err(self.die(&e)),
            CallError::Full(full) => full,
        };
        let i = (self.index_of(full.slot)).expect("a call names a slot it ran, a request's");
        let a = self.active.remove(i);
        if let Some(t) = &mut self.turns
            && t.running == Some(a.slot)
        {
            t.running = None;
        }
        self.end_request(a, Err(full.into()));
        Ok(())
    }

    /// The engine calls of one decode round, `needs` the running requests'
    /// in `active`'s order (a fill's already run): one slot's alone, or
    /// every slot's in one call of each kind. An orderly stop read between
    /// the two calls ends the round with no error. Returns the rows its calls
    /// ran beside what ended it: a call the engine refused for one slot's
    /// memory ran none ([`CallError::Full`]), and its rows keep their needs
    /// ([`Active::need`]) for the next round.
    fn call_round(&mut self, mut needs: Vec<Need>) -> (usize, Result<(), CallError>) {
        // The rows of a call of `n`, whatever it returned but a refusal: a failed one still ran.
        let ran = |n: usize, called: &Result<(), CallError>| match called {
            Err(CallError::Full(_)) => 0,
            _ => n,
        };
        if let [a] = self.active.as_mut_slice() {
            let need = needs.pop().expect("one running request, one need");
            let called = call_alone(&mut self.slot, a, need);
            (ran(1, &called), called)
        } else {
            // One engine round, its rows split by what they need: the steps
            // of two slots or more in one call (one step is a select and a
            // `next`, as `step_slots`' doc requires), then the drafted passes
            // of two slots or more in one (one pass is a select and an
            // `advance`, as `advance_slots`' doc requires: the engine's pass
            // of one slot is the pass a request alone makes). Within each call
            // the rows keep `active`'s order. A sampled request's pass rides
            // the drafted call with its draw (`Gen::pass_row`), its ids the
            // ones its pass alone draws.
            let mut steps: Vec<SlotRow<'_>> = Vec::new();
            let mut step_at: Vec<usize> = Vec::new();
            let mut pass_at: Vec<usize> = Vec::new();
            for (i, (a, need)) in self.active.iter_mut().zip(&needs).enumerate() {
                match *need {
                    Need::Step(last) => {
                        step_at.push(i);
                        steps.push(SlotRow {
                            slot: a.slot,
                            last,
                            logits: a.job.logits_out(),
                            next: 0,
                        });
                    }
                    Need::Advance(last) => {
                        pass_at.push(a.slot);
                        a.need = Some(Need::Advance(last));
                    }
                    Need::Sampled(last) => {
                        pass_at.push(a.slot);
                        a.need = Some(Need::Sampled(last));
                    }
                    Need::Fill => {}
                    Need::Done => unreachable!("a finished request left the running ones"),
                }
            }
            let mut called = if steps.len() > 1 {
                self.slot.step_slots(&mut steps)
            } else if let [row] = steps.as_mut_slice() {
                (self.slot.select(row.slot).map_err(CallError::from))
                    .and_then(|()| self.slot.next(row.last, row.logits.as_deref_mut()))
                    .map(|g| row.next = g)
            } else {
                Ok(())
            };
            let mut rows = ran(steps.len(), &called);
            let answers: Vec<(u32, u32)> = steps.iter().map(|r| (r.last, r.next)).collect();
            drop(steps);
            if let Err(CallError::Full(_)) = called {
                for (i, (last, _)) in step_at.into_iter().zip(answers) {
                    self.active[i].need = Some(Need::Step(last));
                }
            } else if called.is_ok() {
                let mixed = !step_at.is_empty() && !pass_at.is_empty();
                for (i, (_, g)) in step_at.into_iter().zip(answers) {
                    self.active[i].job.stepped(g);
                }
                if mixed {
                    self.pump_ready();
                    if self.sh.stopped() {
                        return (rows, Ok(()));
                    }
                }
                // Pumping may end a request and move the remaining entries.
                let mut uncalled: Vec<(usize, Need)> = Vec::with_capacity(pass_at.len());
                let mut active = self.active.iter_mut().enumerate();
                for at in &pass_at {
                    let (i, a) = active
                        .find(|(_, a)| a.slot == *at)
                        .expect("uncalled passes survive pumping in their original order");
                    let need = a
                        .need
                        .take()
                        .expect("an original pass keeps its uncalled need");
                    uncalled.push((i, need));
                }
                let passing = uncalled.len();
                called = match passing {
                    0 => Ok(()),
                    1 => {
                        let (i, need) = uncalled.pop().expect("one uncalled pass");
                        call_alone(&mut self.slot, &mut self.active[i], need)
                    }
                    _ => {
                        let mut passes: Vec<SlotPass<'_>> = Vec::with_capacity(uncalled.len());
                        for (i, a) in self.active.iter_mut().enumerate() {
                            let Some((_, need)) = uncalled.iter().find(|(at, _)| *at == i) else {
                                continue;
                            };
                            let (Need::Advance(last) | Need::Sampled(last)) = *need else {
                                unreachable!("an uncalled pass is an advance or a sampled pass");
                            };
                            passes.push(a.job.pass_row(a.slot, last));
                        }
                        let called = self.slot.advance_slots(&mut passes);
                        let drafted: Vec<Drafted> = passes.iter().map(|r| r.drafted).collect();
                        drop(passes);
                        for ((i, need), d) in uncalled.into_iter().zip(drafted) {
                            let a = &mut self.active[i];
                            match &called {
                                Ok(()) => a.job.advanced(d),
                                Err(CallError::Full(_)) => {
                                    a.job.not_passed();
                                    a.need = Some(need);
                                }
                                Err(CallError::Engine(_)) => {}
                            }
                        }
                        called
                    }
                };
                rows += ran(passing, &called);
            }
            (rows, called)
        }
    }

    /// Books a decode round of `width` slots begun at `started`, when the
    /// engine's waits read `before`: an engine call and its slots, and the
    /// round's time and waits into its width's row. A round counts whatever
    /// its calls returned, as a failed one still ran.
    fn book_round(&self, width: usize, started: Instant, before: Waits) {
        let ms = ms_since(started);
        let waits = self.slot.engine.waits();
        let mut s = relock(&self.sh.stats);
        s.n_decode_total += 1;
        s.n_busy_slots_total += width as u64;
        if s.rounds.len() < width {
            s.rounds.resize(width, Round::default());
        }
        let row = &mut s.rounds[width - 1];
        row.n += 1;
        row.ms += ms;
        row.waits += waits.since(before);
        s.waits = waits.since(self.waits_from);
    }

    /// `/slots`'s view of slot `i` after an action: the positions it holds and, where the engine
    /// holds its sequence now, why the engine's draft is off for it. A slot the engine does not
    /// hold keeps what its last request or action left.
    fn show_held(&self, b: &mut Board<Submit, Action>, i: usize) {
        let held = self.slot.held_of(i).len();
        let v = b.view_mut(i);
        v.n_past = held;
        if self.slot.holds(i) {
            v.draft_why = self.slot.draft_off_of(i);
        }
    }

    /// `/metrics`' wait totals brought up to the engine's after engine work
    /// that no round or request end books (a slot action, a prompt call, a
    /// prompt cache save, a change of hands), so a scrape of an idle server
    /// reads them, and the prompt cache's count of the states it dropped for
    /// their age.
    fn publish_waits(&mut self) {
        let waits = self.slot.engine.waits().since(self.waits_from);
        {
            let mut s = relock(&self.sh.stats);
            s.waits = waits;
            s.n_cache_expired_total = self.slot.cache_expired();
            s.n_snapshots_skipped_total = self.slot.snapshots_skipped();
        }
        self.publish_cache();
    }

    /// Reads the slots no request runs on for the view, at a pass of the
    /// loop ([`Seen::observe`]); the board is already held there.
    fn watch<R>(seen: &mut Seen, held: impl Fn(usize) -> usize, b: &Board<R, Action>) {
        seen.observe(Instant::now, |i| {
            let s = &b.slots()[i];
            (s.state != Use::Running, held(i), s.last_used)
        });
    }

    /// Whether the prompt cache or a slot's sequence changed since the view
    /// was published.
    fn view_stale(&self) -> bool {
        self.seen.changed || self.slot.cache_changes() != self.view_at
    }

    /// The view `GET /cache` reads ([`CacheView`]), published when it has
    /// changed: a check of two counters otherwise, so a decode round pays
    /// nothing for it. The view is brought up before the thread waits for
    /// work and after every action.
    fn publish_cache(&mut self) {
        if !self.view_stale() {
            return;
        }
        let (limit_bytes, used_bytes, entries) = self.slot.cache_states();
        let view = CacheView {
            limit_bytes,
            used_bytes,
            ttl: self.slot.cache_ttl(),
            entries,
            slots: self.seen.view(),
            gave_back: self.slot.engine.gave_back_bytes(),
        };
        self.view_at = self.slot.cache_changes();
        self.seen.changed = false;
        relock(&self.sh.stats).cache = view;
    }

    /// An engine failure in a call every running request waits on: each gets
    /// the error, those between their prompt's calls too, and the server ends.
    fn die(&mut self, e: &EngineError) -> Dead {
        let f = self.fail(e);
        let mut ended = std::mem::take(&mut self.active);
        ended.extend(std::mem::take(&mut self.prompting).into_iter().map(|p| p.a));
        for a in ended {
            self.end_request(a, Err(GenError::Engine(EngineError(e.0.clone()))));
        }
        self.end(f)
    }

    /// Books an ending request's counters, `/metrics`' totals, from its
    /// timings, prints its stderr finish line from the same numbers, and
    /// keeps it with how it ended for the live view; calls no engine (it
    /// reads the engine's waits, the totals' latest) and touches no slot.
    /// The line and the totals cannot disagree: both come from the timings
    /// here, the one place a request's counts are booked.
    fn book(&self, a: &Active, ending: Ending, stop: Option<StopKind>) {
        let (name, t) = (&a.name, a.job.timings());
        let failed = matches!(ending, Ending::EngineError | Ending::Error);
        self.sh.note(finish_line(name, t, cause_word(stop, failed)));
        if t.think_open {
            self.sh.note(think_open_line(name, a.slot, t));
        }
        relock(&self.sh.done).push(Finished {
            seq: 0,
            at: SystemTime::now(),
            timings: t.clone(),
            ending,
        });
        let waits = self.slot.engine.waits();
        let mut s = relock(&self.sh.stats);
        let (pn, dn) = (t.prompt_n as u64, t.predicted_n as u64);
        s.n_prompt_total += pn;
        s.n_prompt_cached_total += t.cache_n as u64;
        s.n_tokens_max = s.n_tokens_max.max(t.n_past as u64);
        s.t_prompt_ms_total += t.prompt_ms;
        s.t_cache_ms_total += t.cache_ms;
        s.n_predicted_total += dn;
        s.t_predicted_ms_total += t.predicted_ms;
        // The prompt's engine call, whose logits give the first generated
        // token; the steps were booked as they ran.
        if pn > 0 {
            s.n_decode_total += 1;
            s.n_busy_slots_total += 1;
        }
        s.n_draft_total += t.draft_n as u64;
        s.n_draft_accepted_total += t.draft_n_accepted as u64;
        s.n_draft_passes_total += t.draft_passes as u64;
        let depths = a.job.draft_depths();
        if s.draft_depths.len() < depths.len() {
            s.draft_depths.resize(depths.len(), Depth::default());
        }
        for (total, &d) in s.draft_depths.iter_mut().zip(depths) {
            *total += d;
        }
        s.waits = waits.since(self.waits_from);
    }

    /// Books a request's counters and view, releases its slot, and sends its
    /// last message. A request the engine had no memory for
    /// ([`GenError::Full`]) has its slot emptied first: the memory its
    /// sequence holds is back before another slot asks for more and before
    /// its client reads the refusal.
    fn end_request(&mut self, a: Active, r: Result<Outcome, GenError>) {
        let t = a.job.timings();
        let ending = match &r {
            Ok(o) => Ending::Done(o.stop.finish_reason()),
            Err(GenError::Client(_)) => Ending::ClientClosed,
            Err(GenError::Engine(_)) => Ending::EngineError,
            Err(_) => Ending::Error,
        };
        let stop = r.as_ref().ok().map(|o| o.stop);
        self.book(&a, ending, stop);
        // If `POST /cache/release` marked this slot while it was busy running
        // a request for the same key, erase it now before releasing the slot
        // and sending the final event.
        let mut erased = false;
        let deferred_key = if !matches!(r, Err(GenError::Engine(_))) {
            self.slot
                .take_pending_release(a.slot)
                .filter(|k| self.slot.slot_key(a.slot) == Some(k.as_str()))
        } else {
            None
        };
        if let Some(key) = deferred_key {
            match self.erase_released_slot(a.slot) {
                Ok(n) => {
                    erased = true;
                    if let Some(idle) = &mut self.idle {
                        idle.dropped(a.slot);
                    }
                    if n > 0 {
                        let mut s = relock(&self.sh.stats);
                        s.n_slot_released_total += 1;
                        s.n_slot_positions_released_total += n as u64;
                    }
                    match self.slot.release_prompt_cache(&key) {
                        Ok(dropped) if !dropped.is_empty() => {
                            let bytes: u64 = dropped.iter().map(|d| d.bytes).sum();
                            let mut s = relock(&self.sh.stats);
                            s.n_cache_released_states_total += dropped.len() as u64;
                            s.n_cache_released_bytes_total += bytes;
                        }
                        Ok(_) => {}
                        Err(e) => {
                            let f = self.fail(&e);
                            self.end(f);
                        }
                    }
                }
                Err(e) => {
                    let f = self.fail(&e);
                    self.end(f);
                }
            }
        }
        if let Err(GenError::Full(f)) = &r {
            self.sh.note(format!(
                "bloomery-serve: request {}: slot {} has no memory to grow and is emptied, the \
                 other slots go on: {}",
                req_tag(&a.name),
                a.slot,
                f.why
            ));
            erased = true;
            match (self.slot.select(a.slot)).and_then(|()| self.slot.erase()) {
                Ok(_) => {
                    if let Some(idle) = &mut self.idle {
                        idle.dropped(a.slot);
                    }
                }
                Err(e) => {
                    let f = self.fail(&e);
                    self.end(f);
                }
            }
        }
        // An engine failure leaves no state to save; a deferred release or a
        // refused growth already erased the slot (a release preserving a
        // trunk if none existed).
        if !erased && self.turns.is_none() && !matches!(r, Err(GenError::Engine(_))) {
            self.ended.push(a.slot);
        }
        {
            let mut b = relock(&self.sh.board);
            let v = b.view_mut(a.slot);
            v.n_past = if erased { 0 } else { t.n_past };
            v.n_decoded = t.predicted_n;
            v.draft_why = if erased {
                self.slot.draft_off_of(a.slot)
            } else {
                t.draft_state
            };
            if let Ok(o) = &r {
                v.stopped_eos = o.stop == StopKind::Eos;
                v.stopped_word = o.stop == StopKind::Word;
                v.stopped_limit = o.stop == StopKind::Limit;
                v.stopping_word.clone_from(&o.stopping_word);
            }
            b.release(a.slot);
            Worker::watch(&mut self.seen, |i| self.slot.held_of(i).len(), &b);
        }
        // Booked with the slot's release, before the last message, so a
        // client that reads `GET /cache` after its answer finds the slot
        // holding what the request fed.
        self.publish_cache();
        if let Some(t) = &mut self.turns {
            t.stuck = false;
            self.show_turns();
        }
        a.events.last(Msg::Done(r));
    }
}

/// Slots that take the engine in turns ([`crate::swap`]).
impl Worker {
    fn t(&self) -> &Turns {
        self.turns
            .as_ref()
            .expect("the turns of an engine whose slots take turns")
    }

    fn t_mut(&mut self) -> &mut Turns {
        self.turns
            .as_mut()
            .expect("the turns of an engine whose slots take turns")
    }

    fn index_of(&self, slot: usize) -> Option<usize> {
        self.active.iter().position(|a| a.slot == slot)
    }

    fn run_turns(&mut self) {
        'rounds: loop {
            if self.expire_idle().is_err() {
                return;
            }
            let (actions, admitted) = {
                let mut b = relock(&self.sh.board);
                loop {
                    // An action waits for the engine to be free of requests
                    // (below), so a slot reserved to drop its sequence while
                    // a turn runs would be taken from every request until it
                    // ends: the slot is left free, and the request that takes
                    // it drops the sequence first.
                    let turn = !self.active.is_empty()
                        || !self.t().pending.is_empty()
                        || !self.t().deferred.is_empty();
                    Worker::reserve_stale(
                        &mut self.idle,
                        |i| self.slot.held_of(i).len(),
                        &self.sh,
                        &mut b,
                        Instant::now,
                        turn,
                    );
                    Worker::watch(&mut self.seen, |i| self.slot.held_of(i).len(), &b);
                    let actions = b.take_actions();
                    let admitted = b.admit(|i| self.slot.held_of(i), Some(self.t().on));
                    let t = self.t();
                    if !actions.is_empty()
                        || !admitted.is_empty()
                        || !self.active.is_empty()
                        || !t.pending.is_empty()
                        || !t.deferred.is_empty()
                        || self.sh.stopped()
                    {
                        break (actions, admitted);
                    }
                    if self.view_stale() {
                        drop(b);
                        self.publish_cache();
                        b = relock(&self.sh.board);
                        continue;
                    }
                    let timed_out;
                    (b, timed_out) = self.park(b);
                    if timed_out {
                        continue 'rounds;
                    }
                }
            };
            if self.sh.stopped() {
                return self.halt();
            }
            let t = self.t_mut();
            t.batches += u64::from(!admitted.is_empty());
            let batch = t.batches;
            let mut new: Vec<Pending> = admitted
                .into_iter()
                .map(|(slot, held, sub)| Pending {
                    slot,
                    held,
                    sub,
                    batch,
                })
                .collect();
            // Requests that took slots together: the shortest prompt first.
            new.sort_by_key(|p| p.held.ids.len());
            // An action on the cache alone takes no slot and waits for no request: it runs now, between this
            // round's turns, where a slot's action waits for the engine to be free of requests (below).
            let mut deferred = Vec::with_capacity(actions.len());
            for (what, a) in actions {
                if what != Reserve::Cache {
                    deferred.push((what, a));
                } else if self.act(what, a, false).is_err() {
                    return;
                }
            }
            let t = self.t_mut();
            t.deferred.extend(deferred);
            t.pending.extend(new);
            if self.active.is_empty() && self.t().pending.is_empty() {
                for (what, a) in std::mem::take(&mut self.t_mut().deferred) {
                    let off = match what {
                        Reserve::One(i) if a.drops && i != self.t().on => {
                            self.t_mut().table.take(i);
                            relock(&self.sh.stats).parked_bytes = self.t().table.bytes();
                            Ok(true)
                        }
                        Reserve::One(i) => self.switch(i, false).map(|_| false),
                        Reserve::All | Reserve::Cache => Ok(false),
                    };
                    let Ok(off) = off else { return };
                    if self.act(what, a, off).is_err() {
                        return;
                    }
                }
            }
            self.show_turns();
            if self.turn().is_err() {
                return;
            }
            self.publish_waits();
        }
    }

    /// One step boundary: the running request's tokens in hand go out, the
    /// engine changes hands where a rule says so, and the request on it takes
    /// one engine call — unless the stop was read after the change of hands,
    /// which leaves the call to the halt at the next round's top.
    fn turn(&mut self) -> Result<(), Dead> {
        if let Some(i) = self.t().running.and_then(|r| self.index_of(r)) {
            self.hold_need(i);
        }
        let running = self.t().running;
        let on = running.and_then(|r| self.index_of(r));
        let turn_done = on.is_some_and(|i| {
            self.active[i].job.timings().predicted_n >= self.t().turn_from + QUANTUM
        });
        // A request that came after the running one began preempts it at this
        // step while it runs alone; one of its own admission waits its turn.
        let preempts = self.t().pending.first().is_some_and(|p| {
            self.active.len() <= 1 && on.is_some_and(|i| p.batch > self.active[i].batch)
        });
        if !self.t().pending.is_empty() && (running.is_none() || turn_done || preempts) {
            self.begin()?;
        } else if running.is_none() || turn_done {
            match self.longest_waiting() {
                Some(to) if running.is_none() || !self.t().stuck => self.rotate(to)?,
                // Alone on the engine, or stuck on it: the next turn starts now.
                _ => {
                    let i = running.and_then(|r| self.index_of(r));
                    let n = i.map_or(0, |i| self.active[i].job.timings().predicted_n);
                    self.t_mut().turn_from = n;
                }
            }
        }
        self.show_turns();
        if self.sh.stopped() {
            return Ok(());
        }
        self.step_running()
    }

    /// The live request that left the engine longest ago, the running one
    /// aside.
    fn longest_waiting(&self) -> Option<usize> {
        let running = self.t().running;
        self.active
            .iter()
            .filter(|a| Some(a.slot) != running)
            .min_by_key(|a| a.left)
            .map(|a| a.slot)
    }

    /// The first pending request's prompt: unless its client left, the engine
    /// moves to its slot (a live request's state that cannot be parked refuses
    /// it by name), its prompt runs, and its turn begins. Nothing after the
    /// move cancels it: the move may hand the slot's parked state back, which
    /// only its prompt takes ([`Slot::reuse`]).
    fn begin(&mut self) -> Result<(), Dead> {
        let p = self.t_mut().pending.remove(0);
        if p.sub.client.check().is_err() || p.sub.events.send(Msg::Started(p.slot)).is_err() {
            relock(&self.sh.stats).n_cancelled_before_prompt_total += 1;
            self.release_unrun(p.slot);
            self.show_turns();
            return Ok(());
        }
        match self.switch(p.slot, true)? {
            Switched::Refused(why) => {
                relock(&self.sh.stats).n_swap_refused_total += 1;
                self.release_unrun(p.slot);
                self.show_turns();
                p.sub.events.last(Msg::Refused(why));
                return Ok(());
            }
            // A pending request has no parked state to lose.
            Switched::Lost(_) | Switched::Done => {}
        }
        let t = self.t_mut();
        t.running = Some(p.slot);
        t.turn_from = 0;
        t.stuck = false;
        if !self.start(p.slot, &p.held, p.sub)? {
            self.t_mut().running = None;
        } else if let Some(i) = self.index_of(p.slot) {
            self.active[i].batch = p.batch;
        }
        Ok(())
    }

    /// The engine to `to`'s live request for its turn. A running request
    /// whose state cannot be parked keeps the engine for another turn; a
    /// parked state that does not resume ends its request by name.
    fn rotate(&mut self, to: usize) -> Result<(), Dead> {
        match self.switch(to, false)? {
            Switched::Refused(_) => {
                let i = self.t().running.and_then(|r| self.index_of(r));
                let n = i.map_or(0, |i| self.active[i].job.timings().predicted_n);
                let t = self.t_mut();
                t.turn_from = n;
                t.stuck = true;
            }
            Switched::Lost(why) => {
                self.t_mut().running = None;
                if let Some(i) = self.index_of(to) {
                    let a = self.active.remove(i);
                    self.end_request(a, Err(why));
                }
            }
            Switched::Done => {
                let n = self
                    .index_of(to)
                    .map_or(0, |i| self.active[i].job.timings().predicted_n);
                let t = self.t_mut();
                t.running = Some(to);
                t.turn_from = n;
            }
        }
        Ok(())
    }

    /// Every running request's tokens in hand to its client, each keeping its
    /// next engine call ([`Worker::hold_need`]); a stop read between them
    /// leaves the rest.
    fn pump_ready(&mut self) {
        let mut i = 0;
        while i < self.active.len() && !self.sh.stopped() {
            if self.hold_need(i) {
                i += 1;
            }
        }
    }

    /// Request `i`'s next engine call ([`Worker::take_need`]) kept on it until
    /// that call runs, so the tokens it holds reach its client before the
    /// engine's next call; `false` when it ended (and is booked).
    fn hold_need(&mut self, i: usize) -> bool {
        let Some(need) = self.take_need(i) else {
            return false;
        };
        self.active[i].need = Some(need);
        true
    }

    /// Request `i`'s next engine call: the one it holds from an earlier pump,
    /// else the one its generation gives once the tokens it holds have gone
    /// to its client; `None` when it ended (and is booked).
    fn take_need(&mut self, i: usize) -> Option<Need> {
        if let Some(need) = self.active[i].need.take() {
            return Some(need);
        }
        let a = &mut self.active[i];
        let pumped = a.job.pump(
            &mut sink_of(&a.events),
            &mut tick_of(&self.sh, a.slot, &a.name, &mut a.noted),
        );
        let ended = match pumped {
            Ok(Need::Done) => {
                let mut a = self.active.remove(i);
                a.job.note_draft_state(self.slot.draft_off_of(a.slot));
                let r = a.job.finish(&mut sink_of(&a.events));
                Some((a, r))
            }
            Ok(need) => return Some(need),
            Err(e) => Some((self.active.remove(i), Err(e))),
        };
        if let Some((a, r)) = ended {
            if self
                .turns
                .as_ref()
                .is_some_and(|t| t.running == Some(a.slot))
            {
                self.t_mut().running = None;
            }
            self.end_request(a, r);
        }
        None
    }

    /// The running request's next engine call.
    fn step_running(&mut self) -> Result<(), Dead> {
        let Some(i) = self.t().running.and_then(|r| self.index_of(r)) else {
            return Ok(());
        };
        let Some(need) = self.take_need(i) else {
            return Ok(());
        };
        if matches!(need, Need::Fill) {
            let called = self.active[i].job.fill(&mut self.slot, None);
            return called.or_else(|e| self.failed(e));
        }
        let (started, before) = (Instant::now(), self.slot.engine.waits());
        let a = &mut self.active[i];
        let called = match need {
            Need::Step(t) => self
                .slot
                .next(t, a.job.logits_out())
                .map(|g| a.job.stepped(g)),
            Need::Advance(t) => self
                .slot
                .advance(t, a.job.kept_mut())
                .map(|d| a.job.advanced(d)),
            Need::Sampled(t) => a.job.advance_sampled(&mut self.slot, t),
            Need::Fill | Need::Done => unreachable!("a fill is run above, a finished request left"),
        };
        if !matches!(called, Err(CallError::Full(_))) {
            self.book_round(1, started, before);
        }
        called.or_else(|e| self.failed(e))
    }

    /// The slots whose parked idle states stay through a move to `to`: `to`,
    /// the pending requests' and the deferred actions'.
    fn kept_slots(&self, to: usize) -> Vec<usize> {
        let t = self.t();
        let mut keep = vec![to];
        keep.extend(t.pending.iter().map(|p| p.slot));
        keep.extend(t.deferred.iter().filter_map(|(what, _)| match what {
            Reserve::One(i) => Some(*i),
            Reserve::All | Reserve::Cache => None,
        }));
        keep
    }

    /// Moves the engine from the slot it holds to `to`: the state it leaves
    /// parked as [`crate::swap`] says, then `to`'s parked state put back, its
    /// ids fed again, or the engine emptied. With `prompt` (the request
    /// about to start on `to`), `to`'s idle parked state is handed back to
    /// the slot instead of put back: that request's prompt puts it back only
    /// if it keeps some of it, and hands it to the prompt cache without a
    /// copy where the cache's rule saves it ([`Slot::hand_back`]). A slot
    /// whose idle state leaves the table, or that is left with no room, holds
    /// nothing after, and its `/slots` view says so; the state goes into the
    /// prompt cache first ([`Slot::offer`]), the one that left as it is, the
    /// one left with no room as the snapshot its park took.
    fn switch(&mut self, to: usize, prompt: bool) -> Result<Switched, Dead> {
        let from = self.t().on;
        if from == to {
            return Ok(Switched::Done);
        }
        let t0 = Instant::now();
        let live_from = self.index_of(from).is_some();
        let live_to = self.index_of(to).is_some();
        let keep = self.kept_slots(to);
        let held = self.slot.held_of(from).len();
        let mut voids = Vec::new();
        // The states of the voids the prompt cache takes, and whether each is
        // a snapshot taken here.
        let mut offers: Vec<(usize, Arc<dyn Saved>, bool)> = Vec::new();
        let mut moved = false;
        if held > 0 {
            let refused = match self.t().table.park() {
                Park::Ids if live_from => {
                    self.t_mut().table.put(from, Entry::Ids);
                    moved = true;
                    None
                }
                Park::Ids => Some(String::new()),
                Park::States { .. } => match self.slot.engine.snapshot() {
                    Err(StateError::Engine(e)) => return Err(self.die(&e)),
                    Err(e) => Some(format!("the engine took no snapshot: {e}")),
                    Ok(state) if state.n_tokens() != held => Some(format!(
                        "its snapshot holds {} positions, the slot {held}",
                        state.n_tokens()
                    )),
                    Ok(state) => match self.t_mut().table.room(state.n_bytes(), &keep) {
                        Ok(gone) => {
                            for (j, s) in gone {
                                voids.push(j);
                                offers.push((j, s, false));
                            }
                            let entry = Entry::State {
                                state,
                                live: live_from,
                                at: 0,
                            };
                            self.t_mut().table.put(from, entry);
                            moved = true;
                            None
                        }
                        Err(NoRoom {
                            need,
                            pinned,
                            budget,
                        }) => {
                            if !live_from {
                                offers.push((from, state, true));
                            }
                            Some(format!(
                                "its {need} bytes beside the {pinned} parked for live requests \
                                 pass the park budget of {budget} bytes"
                            ))
                        }
                    },
                },
            };
            match refused {
                Some(why) if live_from => {
                    return Ok(Switched::Refused(format!(
                        "the request on slot {from} cannot be parked: {why}"
                    )));
                }
                Some(_) => voids.push(from),
                None => {}
            }
        }
        if let Some(i) = self.index_of(from) {
            let t = self.t_mut();
            t.clock += 1;
            self.active[i].left = self.t().clock;
        }
        for (j, state, copied) in offers {
            self.slot.offer(j, state, copied);
        }
        for &j in &voids {
            if let Err(e) = self
                .slot
                .select(j)
                .and_then(|()| self.slot.erase().map(|_| ()))
            {
                return Err(self.die(&e));
            }
        }
        if !voids.is_empty() {
            let mut b = relock(&self.sh.board);
            for &j in &voids {
                b.view_mut(j).n_past = 0;
            }
        }
        if let Err(e) = self.slot.select(to) {
            return Err(self.die(&e));
        }
        self.t_mut().on = to;
        let mut out = Switched::Done;
        let mut fed_ms = 0.0;
        match self.t_mut().table.take(to) {
            Some(Entry::State {
                state, live: false, ..
            }) if prompt => {
                moved = true;
                self.slot.hand_back(state);
            }
            Some(Entry::State { state, .. }) => {
                moved = true;
                match self.slot.engine.resume(&state) {
                    Ok(()) => {}
                    Err(StateError::Engine(e)) => return Err(self.die(&e)),
                    Err(e) => {
                        if let Err(e) = self.slot.erase() {
                            return Err(self.die(&e));
                        }
                        if live_to {
                            let why = format!("the parked state of slot {to} did not resume: {e}");
                            out = Switched::Lost(match e {
                                StateError::Full(_) => SlotFull {
                                    slot: to,
                                    why,
                                    unrun: false,
                                }
                                .into(),
                                _ => EngineError(why).into(),
                            });
                        }
                    }
                }
            }
            Some(Entry::Ids) => {
                moved = true;
                let held = self.slot.held_of(to).clone();
                let t1 = Instant::now();
                // Ids carry no image to feed a span again; the server refuses
                // an engine of images whose slots park ids when it binds.
                let fed = if held.media.is_empty() {
                    let engine = &mut self.slot.engine;
                    let fed = engine.reset().and_then(|()| engine.prefill(&held.ids));
                    fed.map_err(|e| self.slot.failed(e))
                } else {
                    Err(EngineError(format!(
                        "slot {to} holds {} image span(s); ids parking cannot feed them again",
                        held.media.len()
                    ))
                    .into())
                };
                match fed {
                    Ok(()) => {
                        fed_ms = ms_since(t1);
                        let mut s = relock(&self.sh.stats);
                        s.n_reprefill_total += held.ids.len() as u64;
                        s.t_reprefill_ms_total += fed_ms;
                    }
                    Err(CallError::Engine(e)) => return Err(self.die(&e)),
                    Err(CallError::Full(full)) => {
                        if let Err(e) = self.slot.erase() {
                            return Err(self.die(&e));
                        }
                        if live_to {
                            out = Switched::Lost(full.into());
                        }
                    }
                }
            }
            None => {
                assert!(
                    self.slot.held_of(to).is_empty(),
                    "slot {to} holds {} ids and no parked state",
                    self.slot.held_of(to).len()
                );
                if let Err(e) = self.slot.engine.reset() {
                    return Err(self.die(&e));
                }
            }
        }
        let mut s = relock(&self.sh.stats);
        if moved {
            s.n_swaps_total += 1;
            s.t_swap_ms_total += ms_since(t0) - fed_ms;
        }
        s.parked_bytes = self.t().table.bytes();
        Ok(out)
    }

    /// Each slot's turn, for `/slots`.
    fn show_turns(&self) {
        let t = self.t();
        let n = relock(&self.sh.board).slots().len();
        let turns = (0..n)
            .map(|slot| {
                if t.running == Some(slot) {
                    Turn::Running
                } else if self.index_of(slot).is_some() {
                    Turn::Parked
                } else if t.pending.iter().any(|p| p.slot == slot) {
                    Turn::Queued
                } else {
                    Turn::Idle
                }
            })
            .collect();
        *relock(&self.sh.turns) = Some(turns);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use super::{
        Acted, Action, Idle, ReqName, Seen, Shared, Worker, finish_line, progress_line, serve,
        think_open_line,
    };
    use crate::api::{End, EngineFailure, relock};
    use crate::engine::{Engine, EngineError, Waits};
    use crate::genloop::{Jump, Slot, StopKind, Timings, cause_word};
    use crate::sched::{Board, FifoPicker, Refusal, Reserve, Use};
    use crate::{MockEngine, Tokenizer, sampling};

    /// The first failure ends the server, once: a later one, from the
    /// engine thread or from a request's own thread, changes neither the
    /// reason `/health` and the board give nor the failure the server ends
    /// with.
    #[test]
    fn the_first_failure_is_the_one_that_ends_the_server() {
        let (end, ended) = mpsc::channel();
        let sh = Shared::new(
            Board::new(1, 4, Box::new(FifoPicker)),
            end,
            sampling::reference_factory(),
        );
        let failure = |error: &str| EngineFailure {
            engine: "mock".to_owned(),
            error: error.to_owned(),
        };
        let first = sh.record_fatal(failure("first"));
        assert!(sh.record_fatal(failure("second")).is_none());
        sh.end_on(first);
        assert_eq!(relock(&sh.fatal).as_deref(), Some("first"));
        let action = Action::new(
            Box::new(|_: &mut Slot| Acted {
                failure: None,
                reply: Box::new(|| {}),
                more: None,
            }),
            false,
        );
        assert_eq!(
            relock(&sh.board).reserve(Reserve::All, action).err(),
            Some(Refusal::Dead("first".to_owned()))
        );
        match ended.try_recv() {
            Ok(End::Engine(f)) => assert_eq!(f.error, "first"),
            _ => panic!("no engine end"),
        }
        assert!(ended.try_recv().is_err(), "the server ends once");
    }

    /// The halt reads the stop's cause, which [`Shared::begin_stop`] sets
    /// before it stores the stop flag: a stop flag with no cause is that
    /// order broken, and the engine thread ends on a panic naming it — a
    /// defect by name, never a halt under a cause made up for it.
    #[test]
    fn a_stop_with_no_cause_is_a_named_panic() {
        let sh = Arc::new(Shared::new(
            Board::new(1, 4, Box::new(FifoPicker)),
            mpsc::channel().0,
            sampling::reference_factory(),
        ));
        sh.stop.store(true, Ordering::SeqCst);
        // The engine loop on this thread: it reads the stop at once and halts.
        serve(
            Slot::with_slots(Box::new(MockEngine::new(64)), 1),
            Arc::clone(&sh),
        );
        assert!(sh.wait_loop_end(Duration::ZERO), "the engine loop ended");
        let fatal = relock(&sh.fatal).clone().unwrap_or_default();
        assert!(
            fatal.starts_with("the engine thread panicked: the stop's cause:"),
            "the panic names the broken order: {fatal:?}"
        );
    }

    /// One progress line every interval of generation, on the generation's
    /// own clock: the due check a token costs is one comparison, and a
    /// generation that stalls past several intervals prints one line at its
    /// next token, not a run of them.
    #[test]
    fn a_progress_stderr_line_every_interval_of_generation() {
        let sh = Shared::new(
            Board::new(1, 4, Box::new(FifoPicker)),
            mpsc::channel().0,
            sampling::reference_factory(),
        );
        let name = ReqName {
            id: 0,
            route: "/completion".to_owned(),
            choice: 0,
            choices: 1,
        };
        // One token through the generation's own tick: whether it printed a line.
        let tick = |noted: &mut usize, ms: f64| {
            let before = sh.notes().len();
            super::tick_of(&sh, 0, &name, noted)(&Timings {
                predicted_ms: ms,
                ..Timings::default()
            });
            sh.notes().len() - before == 1
        };
        let mut noted = 0;
        assert!(!tick(&mut noted, 0.0));
        assert!(!tick(&mut noted, 29_999.0));
        assert!(tick(&mut noted, 30_000.0));
        assert!(!tick(&mut noted, 30_001.0));
        assert!(!tick(&mut noted, 59_999.0));
        assert!(tick(&mut noted, 60_000.0));
        // A stall past two intervals: one line, and the next waits for the
        // next multiple.
        assert!(tick(&mut noted, 95_000.0));
        assert!(!tick(&mut noted, 95_001.0));
        assert!(!tick(&mut noted, 119_999.0));
        assert!(tick(&mut noted, 120_000.0));
        // A stall from the start: one line at 95 s, none at the tokens after.
        let mut noted = 0;
        assert!(tick(&mut noted, 95_000.0));
        assert!(!tick(&mut noted, 95_001.0));
        assert!(!tick(&mut noted, 95_002.0));
    }

    /// The two lines' shapes: a fixed field order, the seconds to two
    /// decimals, the rates to one, `-` over no time, and the choice's index
    /// only for one choice of several.
    #[test]
    fn the_two_stderr_lines() {
        let of_two = ReqName {
            id: 7,
            route: "/completion".to_owned(),
            choice: 1,
            choices: 2,
        };
        let t = Timings {
            prompt_n: 12,
            prompt_ms: 850.0,
            predicted_n: 40,
            predicted_ms: 3_900.0,
            n_ctx: 64,
            n_past: 52,
            cache_n: 3,
            ..Timings::default()
        };
        assert_eq!(
            progress_line(&of_two, &t),
            "bloomery-serve: request 7.1 /completion: generating, 40 ids in 3.90 s, 10.3 ids/s; \
             ctx 52/64"
        );
        assert_eq!(
            finish_line(&of_two, &t, "length"),
            "bloomery-serve: request 7.1 /completion: prompt 12 ids (3 reused) in 0.85 s, \
             14.1 ids/s; generated 40 ids in 3.90 s, 10.3 ids/s; stop length; ctx 52/64"
        );
        let of_one = ReqName {
            id: 8,
            route: "/v1/messages".to_owned(),
            choice: 0,
            choices: 1,
        };
        let none = Timings {
            n_ctx: 64,
            ..Timings::default()
        };
        // A request that reached no token: the rates read `-`, the counts
        // stay what it reached.
        assert_eq!(
            finish_line(&of_one, &none, "error"),
            "bloomery-serve: request 8 /v1/messages: prompt 0 ids (0 reused) in 0.00 s, - ids/s; \
             generated 0 ids in 0.00 s, - ids/s; stop error; ctx 0/64"
        );
        // A request that follows a program names the arm it took.
        for (arm, word) in [(true, "jump"), (false, "step")] {
            let held = Timings {
                jump: Some(Jump {
                    arm,
                    ..Jump::default()
                }),
                ..none.clone()
            };
            assert_eq!(
                finish_line(&of_one, &held, "eos"),
                format!(
                    "bloomery-serve: request 8 /v1/messages: prompt 0 ids (0 reused) in 0.00 s, \
                     - ids/s; generated 0 ids in 0.00 s, - ids/s; stop eos; ctx 0/64; \
                     constrained {word}"
                )
            );
        }
    }

    /// A watched call whose program let in another id than the model's likeliest says how often on its
    /// finish line; one it did not, and a program that does not count them, print the arm alone.
    #[test]
    fn the_finish_line_counts_the_overruled_picks() {
        let name = ReqName {
            id: 10,
            route: "/v1/chat/completions".to_owned(),
            choice: 0,
            choices: 1,
        };
        let line = |overruled| {
            let jump = Some(crate::genloop::Jump {
                arm: true,
                overruled,
                ..Default::default()
            });
            let t = Timings {
                n_ctx: 64,
                jump,
                ..Timings::default()
            };
            finish_line(&name, &t, "eos")
        };
        assert!(line(None).ends_with("; ctx 0/64; constrained jump"));
        assert_eq!(line(Some(0)), line(None));
        assert_eq!(line(Some(3)), format!("{}, 3 overruled", line(None)));
    }

    /// The line of a sequence that ended inside the think span names the request, its slot, the
    /// ids it generated and the characters of reasoning the span held.
    #[test]
    fn the_think_open_line_names_the_slot_and_the_counts() {
        let name = ReqName {
            id: 11,
            route: "/v1/chat/completions".to_owned(),
            choice: 0,
            choices: 1,
        };
        let t = Timings {
            predicted_n: 120,
            think_open: true,
            think_chars: 4_180,
            ..Timings::default()
        };
        assert_eq!(
            think_open_line(&name, 3, &t),
            "bloomery-serve: request 11 /v1/chat/completions: slot 3: the sequence ended inside \
             the think span, after 120 generated ids, 4180 characters of reasoning: no answer and \
             no tool call (finish_reason stop, timings think_open)"
        );
    }

    /// A request whose answer the output-language filter left with a broken
    /// sequence says so on its finish line, and a request that did not prints
    /// the line it always did.
    #[test]
    fn the_finish_line_names_a_cut_character() {
        let name = ReqName {
            id: 9,
            route: "/completion".to_owned(),
            choice: 0,
            choices: 1,
        };
        let clean = Timings {
            n_ctx: 64,
            ..Timings::default()
        };
        let cut = Timings {
            script_cut: 2,
            ..clean
        };
        let line = finish_line(&name, &cut, "length");
        assert_eq!(
            line,
            format!(
                "{}; output_lang cut 2",
                finish_line(&name, &clean, "length")
            )
        );
        assert!(!finish_line(&name, &clean, "length").contains("output_lang"));
    }

    /// The stop cause words: the generation's own stop, and the two ways a
    /// request ends without one.
    #[test]
    fn the_stderr_line_cause_words() {
        assert_eq!(cause_word(Some(StopKind::Eos), false), "eos");
        assert_eq!(cause_word(Some(StopKind::Word), false), "stop");
        assert_eq!(cause_word(Some(StopKind::Limit), false), "length");
        assert_eq!(cause_word(Some(StopKind::Loop), false), "reasoning_loop");
        assert_eq!(cause_word(None, false), "cancel");
        assert_eq!(cause_word(None, true), "error");
    }

    const TTL: Duration = Duration::from_secs(10);
    const NS: Duration = Duration::from_nanos(1);

    /// The mock engine counting its resets: what an expired sequence's drop
    /// must reach once.
    struct Resets {
        inner: MockEngine,
        resets: Arc<AtomicUsize>,
    }

    impl Engine for Resets {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.inner.next(last, out)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.resets.fetch_add(1, Ordering::SeqCst);
            self.inner.reset()
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    fn shared(slots: usize) -> Arc<Shared> {
        Arc::new(Shared::new(
            Board::new(slots, 4, Box::new(FifoPicker)),
            mpsc::channel().0,
            sampling::reference_factory(),
        ))
    }

    /// A slot's held sequence idles from the first reading that finds it free
    /// and holding positions; a later reading does not move it, but one that
    /// finds the slot released since (a request ran between the two, however
    /// short) starts it again, and a busy or empty slot has none. It is due
    /// exactly at the time to live. Mutants: `>` for `>=` in `due`, the
    /// release count ignored in `observe`, a busy slot keeping its clock.
    #[test]
    fn a_free_slot_that_holds_a_sequence_idles_from_its_first_reading() {
        let base = Instant::now();
        let at = |s: u64| base + Duration::from_secs(s);
        let mut idle = Idle::new(TTL, 3);
        assert_eq!(idle.next(), None, "no slot holds anything");
        // Slots 0 and 1 free with 5 positions (released once), slot 2 empty.
        let read = |i: usize| (true, if i == 2 { 0 } else { 5 }, 1);
        idle.observe(base, read);
        assert_eq!(idle.next(), Some(base + TTL));
        assert!(idle.due(base + TTL - NS).is_empty(), "a nanosecond early");
        assert_eq!(idle.due(base + TTL), [0, 1], "at the time to live");
        assert_eq!(idle.due(base + TTL + NS), [0, 1], "past it");
        idle.observe(at(4), read);
        assert_eq!(
            idle.due(base + TTL),
            [0, 1],
            "a later reading changes nothing"
        );
        // Slot 1 is busy at the next reading; slot 0 was released since the
        // last one and is free again.
        idle.observe(at(6), |i| match i {
            0 => (true, 5, 2),
            1 => (false, 5, 1),
            _ => (true, 0, 1),
        });
        assert!(
            idle.due(base + TTL).is_empty(),
            "slot 0's clock began again"
        );
        assert_eq!(idle.next(), Some(at(16)));
        assert_eq!(idle.due(at(16)), [0]);
        // Slot 1 comes free again, released once more: its clock starts there.
        idle.observe(at(7), |i| (true, if i == 2 { 0 } else { 5 }, 2));
        assert_eq!(idle.due(at(16)), [0], "slot 1 began at 7 s");
        assert_eq!(idle.due(at(17)), [0, 1]);
        // A refused drop begins the clock again; a taken one ends it.
        idle.restart(0, at(12));
        assert_eq!(idle.due(at(17)), [1]);
        idle.dropped(1);
        assert!(idle.due(at(17)).is_empty());
        assert_eq!(idle.next(), Some(at(22)));
    }

    /// The idle wait carries a timer only with a time to live and something
    /// that can expire: with none it is the plain wait (no timer, so no wake
    /// but work), however long a slot idles; with one it is exactly the time
    /// left, zero once passed. Mutants: the timer on without a time to live,
    /// the whole time to live in place of the time left.
    #[test]
    fn the_idle_wait_has_a_timer_only_when_something_can_expire() {
        let base = Instant::now();
        let worker = |ttl: Option<Duration>| Worker {
            slot: Slot::with_slots(Box::new(MockEngine::new(64)), 2).with_cache_ttl(ttl),
            sh: shared(2),
            active: Vec::new(),
            prompting: Vec::new(),
            resuming: Vec::new(),
            mid_prompt: Vec::new(),
            yields: None,
            turns: None,
            ended: Vec::new(),
            waits_from: Waits::default(),
            idle: ttl.map(|t| Idle::new(t, 2)),
            seen: Seen::new(2),
            view_at: 0,
        };
        let far = base + Duration::from_secs(86_400);
        let w = worker(None);
        assert!(w.idle.is_none(), "no time to live: no clock to read");
        assert_eq!(w.expiry_after(far), None, "no timer without a time to live");
        let mut w = worker(Some(TTL));
        assert_eq!(w.expiry_after(base), None, "nothing cached, nothing held");
        w.idle
            .as_mut()
            .expect("a clock")
            .observe(base, |i| (true, 3 * usize::from(i == 1), 1));
        assert_eq!(w.expiry_after(base), Some(TTL));
        assert_eq!(w.expiry_after(base + TTL - NS), Some(NS));
        assert_eq!(w.expiry_after(base + TTL), Some(Duration::ZERO));
        assert_eq!(w.expiry_after(far), Some(Duration::ZERO), "passed: now");
    }

    /// A slot whose sequence idled the time to live is reserved as an action
    /// that resets the engine once and says so: the board holds the slot until
    /// it runs, the count and the stderr line follow, and the slot is not
    /// reserved a second time. A board that refuses the reservation starts the
    /// clock again instead of leaving it due. Mutants: the action not erasing,
    /// the count not booked, a refused drop leaving `next` in the past.
    #[test]
    fn a_stale_slot_is_reserved_as_one_reset_and_reported() {
        let base = Instant::now();
        let resets = Arc::new(AtomicUsize::new(0));
        let mut slot = Slot::with_slots(
            Box::new(Resets {
                inner: MockEngine::new(64).with_slots(2),
                resets: Arc::clone(&resets),
            }),
            2,
        );
        let sh = shared(2);
        let mut board: Board<(), Action> = Board::new(2, 4, Box::new(FifoPicker));
        let mut idle = Some(Idle::new(TTL, 2));
        let held = |i: usize| 4 * usize::from(i == 0);
        let mut pass = |board: &mut Board<(), Action>, at: Instant| {
            Worker::reserve_stale(&mut idle, held, &sh, board, move || at, false);
        };
        pass(&mut board, base);
        assert!(board.take_actions().is_empty(), "not yet due");
        pass(&mut board, base + TTL - NS);
        assert!(board.take_actions().is_empty(), "a nanosecond early");
        pass(&mut board, base + TTL);
        assert_eq!(
            board.slots()[0].state,
            Use::Held,
            "held until the action runs"
        );
        assert_eq!(board.slots()[1].state, Use::Free, "an empty slot is left");
        let mut actions = board.take_actions();
        assert_eq!(actions.len(), 1);
        let (what, action) = actions.remove(0);
        assert_eq!(what, Reserve::One(0));
        assert!(action.drops, "it drops its slot's state and reads none");
        pass(&mut board, base + TTL + TTL);
        assert!(board.take_actions().is_empty(), "reserved once");
        assert_eq!(resets.load(Ordering::SeqCst), 0, "nothing ran yet");
        let acted = match action.kind {
            super::ActionKind::Run(run) => run(&mut slot),
            super::ActionKind::Release { .. } => panic!("expire action is Run"),
        };
        assert!(acted.failure.is_none());
        assert_eq!(resets.load(Ordering::SeqCst), 1, "the reset ran once");
        assert_eq!(relock(&sh.stats).n_seq_expired_total, 1);
        assert_eq!(
            sh.notes(),
            [
                "bloomery-serve: slot 0: the 0 positions it held idled 10 s, the cache time to \
              live: dropped"
            ]
        );
        // A refused reservation (the board is dead): the clock starts again.
        let mut idle = Some(Idle::new(TTL, 2));
        let mut board: Board<(), Action> = Board::new(2, 4, Box::new(FifoPicker));
        board.kill("down");
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base, false);
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base + TTL, false);
        let idle = idle.expect("a clock");
        assert_eq!(idle.due(base + TTL), Vec::<usize>::new());
        assert_eq!(
            idle.next(),
            Some(base + TTL + TTL),
            "asked again a period on"
        );
    }

    /// Without a time to live nothing is reserved and the clock is not read:
    /// the board is as it was whatever the slots hold.
    #[test]
    fn without_a_time_to_live_no_slot_is_reserved_and_no_clock_is_read() {
        let sh = shared(2);
        let mut board: Board<(), Action> = Board::new(2, 4, Box::new(FifoPicker));
        let mut idle: Option<Idle> = None;
        Worker::reserve_stale(
            &mut idle,
            |_| 9,
            &sh,
            &mut board,
            || panic!("the clock was read"),
            false,
        );
        assert!(board.take_actions().is_empty());
        assert_eq!(board.free(), 2);
    }
    /// A slot whose sequence is due and cannot be reserved is left to the
    /// request that takes it, which drops the sequence before its prompt:
    /// while a request waits (the board reserves nothing ahead of it, and the
    /// waiter takes a free slot in the same pass) and while a turn runs
    /// (`defer`, where a reservation would keep every request off the slot
    /// until the turn ends). Its clock is not restarted, so it is reserved at
    /// the first pass nothing keeps it from, and the flag ends with the drop.
    /// Mutants: the refusal restarting the clock as a dead board's does, the
    /// turn's reservation made, the flag left set by the reserved drop.
    #[test]
    fn a_due_slot_that_cannot_be_reserved_is_left_to_the_request_that_takes_it() {
        let base = Instant::now();
        let sh = shared(2);
        let held = |i: usize| 4 * usize::from(i == 0);
        // A request waits at the pass the sequence is due.
        let mut board: Board<(), Action> = Board::new(2, 4, Box::new(FifoPicker));
        let mut idle = Some(Idle::new(TTL, 2));
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base, false);
        board
            .enqueue(crate::media::Held::default(), ())
            .expect("the request queues");
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base + TTL, false);
        assert!(
            board.take_actions().is_empty(),
            "nothing reserved ahead of a waiter"
        );
        assert_eq!(board.slots()[0].state, Use::Free, "the waiter may take it");
        let clock = idle.as_mut().expect("a clock");
        assert_eq!(
            clock.due(base + TTL),
            [0],
            "still due: the clock did not restart"
        );
        assert_eq!(clock.next(), Some(base + TTL));
        assert!(
            clock.take_stale(0, 4, 0),
            "its request drops the sequence first"
        );
        assert!(!clock.take_stale(0, 4, 0), "once");
        assert!(
            clock.due(base + TTL).is_empty(),
            "the sequence left the clock with it"
        );
        // A turn runs and nothing waits: the slot stays free, flagged.
        let mut board: Board<(), Action> = Board::new(2, 4, Box::new(FifoPicker));
        let mut idle = Some(Idle::new(TTL, 2));
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base, true);
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base + TTL, true);
        assert!(
            board.take_actions().is_empty(),
            "no reservation during a turn"
        );
        assert_eq!(board.slots()[0].state, Use::Free, "the slot stays usable");
        assert_eq!(board.free(), 2);
        // The first pass with no turn reserves it, and the flag goes.
        Worker::reserve_stale(&mut idle, held, &sh, &mut board, || base + TTL, false);
        assert_eq!(
            board.take_actions().len(),
            1,
            "reserved once nothing keeps it"
        );
        assert_eq!(board.slots()[0].state, Use::Held);
        let clock = idle.as_mut().expect("a clock");
        assert!(!clock.take_stale(0, 4, 0), "a reserved drop leaves no flag");
        assert_eq!(clock.next(), None, "and no clock");
    }

    /// The view's clock of a slot no request runs on starts at the first
    /// reading that finds its positions or its release count changed, reads
    /// no clock at one that finds neither, and a slot that holds nothing has
    /// none. Mutants: the clock read at every reading, a release that does
    /// not start it again, an empty slot with an idle time.
    #[test]
    fn the_views_idle_clock_starts_at_a_change_and_reads_no_clock_otherwise() {
        let base = Instant::now();
        let at = |s: u64| base + Duration::from_secs(s);
        let mut seen = Seen::new(3);
        let mut reads = 0;
        // Slot 0 rests with 5 positions, released once; slot 1 runs a
        // request; slot 2 rests holding nothing.
        let read = |i: usize| match i {
            0 => (true, 5, 1),
            1 => (false, 7, 1),
            _ => (true, 0, 0),
        };
        seen.observe(
            || {
                reads += 1;
                at(1)
            },
            read,
        );
        assert_eq!(reads, 1, "one clock read for the whole reading");
        assert!(seen.changed);
        let held = seen.view();
        assert_eq!((held[0].tokens, held[0].idle_since), (5, Some(at(1))));
        assert_eq!(
            (held[1].tokens, held[1].idle_since),
            (0, None),
            "a running slot is the board's"
        );
        assert_eq!(
            (held[2].tokens, held[2].idle_since),
            (0, None),
            "an empty one idles from nothing"
        );
        seen.changed = false;
        seen.observe(|| panic!("the clock was read"), read);
        assert!(!seen.changed, "nothing changed");
        // Slot 0 ran a request since: released again, 9 positions.
        seen.observe(|| at(5), |i| if i == 0 { (true, 9, 2) } else { read(i) });
        assert!(seen.changed);
        let held = seen.view();
        assert_eq!((held[0].tokens, held[0].idle_since), (9, Some(at(5))));
    }

    /// What the server states before its thread runs: the time to live for
    /// `/metrics`, and the cache view with the policy (the budget, the time
    /// to live) and a place for each slot. Mutants: the time to live left to
    /// the thread, the budget left out.
    #[test]
    fn the_policy_is_stated_before_the_engine_thread_runs() {
        let sh = shared(2);
        let slot = Slot::with_slots(
            Box::new(MockEngine::new(64).with_slots(2).with_cache_ram(4096)),
            2,
        )
        .with_cache_ttl(Some(TTL));
        super::announce(&slot, &sh);
        let s = relock(&sh.stats);
        assert_eq!(s.cache_ttl_s, TTL.as_secs_f64());
        assert_eq!(s.cache.ttl, Some(TTL));
        assert_eq!(s.cache.limit_bytes, 4096);
        assert_eq!((s.cache.used_bytes, s.cache.entries.len()), (0, 0));
        assert_eq!(s.cache.slots.len(), 2);
    }

    /// The give-back total is stated before the thread runs as well: 0 for an engine with a give-back that has given
    /// nothing back, `None` for one with none. Mutant: the announced view's `gave_back` left `None`.
    #[test]
    fn the_give_back_total_is_stated_before_the_engine_thread_runs() {
        let sh = shared(1);
        let slot = Slot::new(Box::new(
            MockEngine::new(64).with_giveback(crate::MockGiveback::Off),
        ));
        super::announce(&slot, &sh);
        assert_eq!(relock(&sh.stats).cache.gave_back, Some(0));
        let slot = Slot::new(Box::new(MockEngine::new(64)));
        super::announce(&slot, &sh);
        assert_eq!(relock(&sh.stats).cache.gave_back, None);
    }

    /// A slot's drop that was left to the request that takes it
    /// ([`Idle::defer`]) is forgotten once the slot is no longer the sequence
    /// that fell due: it was released again (a save, a restore or a clear
    /// that ran on it) or erased. The request that takes it then keeps what
    /// the slot holds. A slot that reads busy keeps the flag: a request
    /// admitted to a due slot that waits its turn on an engine whose slots
    /// take turns is not a release (the slot's count did not move), and the
    /// sequence is still the one that fell due. A reading that moved nothing
    /// keeps it too, and a slot with no positions honours none. Mutants:
    /// `take_stale` honouring the flag whatever the count, a busy reading
    /// clearing the flag. (The row "a request runs on it" pinned that last
    /// meaning until 2026-12-07, a request admitted to the slot being read
    /// as a release: a turn-taking engine then served a sequence past its
    /// time to live; it is now the row "waits its turn", which keeps it. The
    /// worker's own steps are in `worker_stale_tests.rs`.)
    #[test]
    fn a_deferred_drop_is_forgotten_when_the_slot_ran_something_since() {
        let base = Instant::now();
        let held = |i: usize| (true, 5 * usize::from(i == 0), 1);
        for (what, after, keeps) in [
            ("restored, released again", (true, 5, 2), false),
            ("erased: holds nothing", (true, 0, 2), false),
            ("erased and refilled", (true, 7, 3), false),
            (
                "a request admitted to it waits its turn",
                (false, 5, 1),
                true,
            ),
            ("a reading that moved nothing", (true, 5, 1), true),
        ] {
            let mut idle = Idle::new(TTL, 2);
            idle.observe(base, held);
            assert_eq!(idle.due(base + TTL), [0], "{what}");
            idle.defer(0);
            idle.observe(base + TTL, |i| if i == 0 { after } else { held(i) });
            let (_, positions, used) = after;
            assert_eq!(
                idle.take_stale(0, positions, used),
                keeps,
                "{what}: the flag and the sequence disagree"
            );
        }
        // A flag with no positions behind it is nothing, and is taken once.
        let mut idle = Idle::new(TTL, 2);
        idle.observe(base, held);
        idle.defer(0);
        assert!(!idle.take_stale(0, 0, 1), "no positions");
        assert!(!idle.take_stale(0, 5, 1), "taken with the first ask");
        // A release between the deferral and the taker that no pass has read
        // yet: the count the taker sees is not the one the flag was set at.
        let mut idle = Idle::new(TTL, 2);
        idle.observe(base, held);
        idle.defer(0);
        assert!(
            !idle.take_stale(0, 5, 2),
            "released since, before a pass saw it"
        );
        // A flag set with no clock behind it is nothing.
        let mut idle = Idle::new(TTL, 2);
        idle.defer(1);
        assert!(!idle.take_stale(1, 5, 1));
        // A release that served no request carries the flag to its new
        // count; any other release does not.
        let mut idle = Idle::new(TTL, 2);
        idle.observe(base, held);
        idle.defer(0);
        idle.carry(0, 1, 2);
        idle.observe(base + TTL, |i| if i == 0 { (true, 5, 2) } else { held(i) });
        assert!(idle.take_stale(0, 5, 2), "carried to the new count");
        let mut idle = Idle::new(TTL, 2);
        idle.observe(base, held);
        idle.defer(0);
        idle.carry(0, 7, 8);
        assert!(idle.take_stale(0, 5, 1), "a release it was not set at");
    }

    /// A clear that erases every slot ([`Reserve::All`]) publishes what each
    /// slot holds afterwards, as the erase of one does: `/slots` and
    /// `/metrics` read the board's view, so a view left at the old count says
    /// a cleared slot holds positions. The same job at one and at two slots,
    /// where reserving only slot 0 would leave the other's. Mutants: the
    /// `All` arm not publishing; publishing only slot 0.
    #[test]
    fn a_clear_of_every_slot_publishes_what_each_holds() {
        for parallel in [1usize, 2] {
            let mut w = Worker {
                slot: Slot::with_slots(
                    Box::new(
                        MockEngine::new(64)
                            .with_slots(parallel)
                            .with_cache_ram(4096),
                    ),
                    parallel,
                ),
                sh: shared(parallel),
                active: Vec::new(),
                prompting: Vec::new(),
                resuming: Vec::new(),
                mid_prompt: Vec::new(),
                yields: None,
                turns: None,
                ended: Vec::new(),
                waits_from: Waits::default(),
                idle: None,
                seen: Seen::new(parallel),
                view_at: 0,
            };
            for i in 0..parallel {
                relock(&w.sh.board).view_mut(i).n_past = 4;
            }
            let (tx, rx) = mpsc::channel();
            let action = Action::new(
                Box::new(move |_: &mut Slot| Acted {
                    failure: None,
                    reply: Box::new(move || {
                        let _ = tx.send(());
                    }),
                    more: None,
                }),
                true,
            );
            relock(&w.sh.board)
                .reserve(Reserve::All, action)
                .expect("free");
            let (what, action) = relock(&w.sh.board).take_actions().remove(0);
            assert_eq!(what, Reserve::All);
            assert!(w.act(what, action, false).is_ok(), "the action ran");
            rx.recv().expect("the answer was sent");
            let b = relock(&w.sh.board);
            assert_eq!(
                (0..parallel)
                    .map(|i| b.slots()[i].view.n_past)
                    .collect::<Vec<_>>(),
                vec![0; parallel],
                "parallel {parallel}"
            );
            assert_eq!(b.n_past(), 0, "parallel {parallel}: the /metrics sum");
            assert_eq!(b.free(), parallel, "every slot is released");
        }
    }

    /// A step alone ([`Gen::step`]) defers the logits readback when
    /// `ignore_eos` is greedy and the engine supports deferred logits: non-EOS
    /// steps pass `None` to `Engine::next`, and only an EOS argmax triggers
    /// `Engine::last_logits`.
    /// Mutant: dropping the `deferred_logits_step` arm in `Gen::step`.
    #[test]
    fn a_step_alone_defers_logits_until_eos_argmax() {
        use crate::engine::SamplingParams;
        use crate::genloop::{Gen, GenParams, Need};
        use crate::media::Held;
        use crate::mock::MockTokenizer;
        use crate::reasoning::{ThinkEntry, ThinkTags};

        struct DeferredEngine {
            eos: u32,
            step: usize,
            eager_reads: Arc<AtomicUsize>,
            deferred_reads: Arc<AtomicUsize>,
        }

        impl Engine for DeferredEngine {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                Arc::new(MockTokenizer)
            }
            fn prefill(&mut self, _ids: &[u32]) -> Result<(), EngineError> {
                Ok(())
            }
            fn next(
                &mut self,
                _last: u32,
                logits_out: Option<&mut [f32]>,
            ) -> Result<u32, EngineError> {
                let g = if self.step == 2 { self.eos } else { 3 };
                self.step += 1;
                if let Some(out) = logits_out {
                    self.eager_reads.fetch_add(1, Ordering::Relaxed);
                    out.fill(-10.0);
                    out[g as usize] = 10.0;
                    out[4] = 5.0;
                }
                Ok(g)
            }
            fn supports_deferred_logits(&self) -> bool {
                true
            }
            fn last_logits(&mut self, out: &mut [f32]) -> Result<(), EngineError> {
                self.deferred_reads.fetch_add(1, Ordering::Relaxed);
                out.fill(-10.0);
                out[self.eos as usize] = 10.0;
                out[4] = 5.0;
                Ok(())
            }
            fn reset(&mut self) -> Result<(), EngineError> {
                self.step = 0;
                Ok(())
            }
            fn ctx_max(&self) -> usize {
                64
            }
            fn describe(&self) -> String {
                "deferred-worker-test".to_owned()
            }
        }

        let eager = Arc::new(AtomicUsize::new(0));
        let deferred = Arc::new(AtomicUsize::new(0));
        let eos = MockTokenizer.eos();
        let mut slot = Slot::new(Box::new(DeferredEngine {
            eos,
            step: 0,
            eager_reads: Arc::clone(&eager),
            deferred_reads: Arc::clone(&deferred),
        }));
        let p = GenParams {
            n_predict: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            stop: Vec::new(),
            ignore_eos: true,
            stream: false,
            timings_per_token: false,
            return_progress: false,
            include_usage: false,
            cache_prompt: false,
            cache_key: None,
            reasoning_budget: None,
            reasoning_loop: false,
            think_entry: ThinkEntry::Closed,
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let held = Held::from(vec![1, 2]);
        let mut job = Gen::new(&slot, None, held.ids.len(), &p);
        let kept = job.open(&mut slot, &held, &p).expect("open");
        job.prompt_whole(&mut slot, &held.ids, &[], kept, &p, &mut |_| Ok(()))
            .expect("prompt");
        let (tx, _rx) = mpsc::channel();
        let mut active = super::Active {
            slot: 0,
            job,
            events: super::Events::new(tx, 0, None),
            name: ReqName {
                id: 1,
                route: "/v1/completions".to_owned(),
                choice: 0,
                choices: 1,
            },
            noted: 0,
            need: None,
            left: 0,
            batch: 0,
        };
        loop {
            match active.job.pump(&mut |_| Ok(()), &mut |_| {}).expect("pump") {
                Need::Step(t) => active.job.step(&mut slot, t).expect("step"),
                Need::Done => break,
                _ => panic!("unexpected need in a deferred step's test"),
            }
        }
        let outcome = active.job.finish(&mut |_| Ok(())).expect("finish");
        assert_eq!(outcome.stop, StopKind::Limit);
        assert_eq!(outcome.tokens, vec![3, 3, 4, 3]);
        assert_eq!(eager.load(Ordering::Relaxed), 1);
        assert_eq!(deferred.load(Ordering::Relaxed), 1);
    }
}

/// The stale flag's tests: a sequence past its time to live is never served, on
/// a free slot's request, a turn-taking engine's pending one or a cancelled one.
#[cfg(test)]
#[path = "worker_stale_tests.rs"]
mod stale_tests;

/// The tests of the prompts that run in parts: their turns, and a stop between two parts.
#[cfg(test)]
#[path = "worker_part_tests.rs"]
mod part_tests;

/// The tests of a slot the engine has no memory for: its request alone ends.
#[cfg(test)]
#[path = "worker_full_tests.rs"]
pub(crate) mod full_tests;

/// The tests of a prompt that would read its cache from host memory: idle slots leave the device ahead of it.
#[cfg(test)]
#[path = "worker_hostread_tests.rs"]
mod hostread_tests;
