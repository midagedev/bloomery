//! The generation loop shared by `/completion` and `/v1/chat/completions`.
//!
//! `timings` are the server's wall clock around the engine calls, the way
//! llama-server reports them to bench clients. They are not admissible
//! measurements for this repository: those come only from the lease runners.
//! Like llama-server, the prompt phase ends when the first token's logits are
//! out, and the predicted phase runs from there to the end, so `predicted_ms`
//! spans `predicted_n - 1` decode steps. `cache_ms`, which llama-server does
//! not report, is the phase before the prompt's: the prompt cache's work on
//! the slot (its state saved, a cached state put back, the cut), and on the
//! idle slots emptied ahead of the prompt's calls ([`Slot::idle_first`]), which
//! `prompt_ms` does not count. Nor does it count, on a prompt the engine
//! thread runs a call a round ([`Prompt`]), the other slots' decode rounds
//! between its calls: `prompt_ms`, and so `prompt_per_second`, are the
//! prompt's own engine time alone.
//!
//! An engine that drafts ([`Engine::advance_rows`] past 1) takes every greedy
//! token after the first through [`Engine::advance`]: a pass keeps one token
//! or more, which the loop then takes one at a time as it takes a step's. A
//! pass that would run past the context is not run; the positions left take
//! one step each, so the ids end where a plain run's end. `timings` then carry
//! llama-server's `draft_n` and `draft_n_accepted`: the ids the passes proposed
//! and kept. A request that reads its rows ([`Pick::reads_rows`]: it draws,
//! asks for probabilities or follows a program) takes its passes through
//! [`Engine::advance_sampled`] on an engine that drafts sampled requests
//! ([`Engine::drafts_sampled`]), the pass lent the request's pick ([`Pick`])
//! as its sampler: each kept id is the pick a step would make from that
//! position's verified row, its value read from that row. A request that
//! draws samples, or changes its rows: its `logit_bias` added and, under
//! `ignore_eos`, the stop ids at -inf, then its sampler or the argmax
//! ([`biased`]). Beside another busy slot its pass is a row of the round's
//! [`Engine::advance_slots`] with its draw ([`Gen::pass_row`]), its ids the
//! ones its pass alone draws. On another drafting engine such a request
//! reads the logits row every token, which a pass does not give, so it
//! takes one [`Engine::next`] a token and carries no draft counts; its
//! `timings` say why instead ([`Timings::draft_off`]).
//!
//! A request that asks for probabilities ([`GenParams::logprobs`]) reads the
//! row of every token, a step's or a pass's: each row is read before the
//! loop changes it, and each taken id's value goes to the request's log with
//! the text it released ([`crate::api::logprobs`]). Its stream sends one
//! event a token, the text possibly empty, and the end of generation's own;
//! a request that asks for nothing meets one check of its fixed `None` where
//! a step asks for a row, one where it is read and one where a token's text
//! goes out.
//!
//! A request that follows a program ([`GenParams::constraint`]) takes each
//! token as the program's pick from its row, a step's or a pass's
//! ([`crate::constrain::Walk`]) — a forced id as it stands, otherwise the
//! largest logit among the ids the program allows there, or for a request that
//! samples or penalizes its sampler's draw with every other id masked out —
//! and once the program is spent the vocabulary's stop ids are the only ones
//! left. The request's `logit_bias` is added before the mask, so it reorders
//! allowed ids and lets in no other; a fixed id takes no bias. The row is
//! read only where the pick needs it, and only as far. A token the program
//! fixes (a forced id, the only child of a choice's node) asks the engine for
//! none. A greedy request whose row's argmax the program allows takes it with
//! no logit read. A pass's row it does not settle comes as its best
//! [`HELD_BEST`] logits, and the pick is made among those the program allows,
//! where they decide it ([`Walk::choose_listed`]): the id is the whole masked
//! row's in every case, and where the list cannot tell, the pass reads that same
//! row whole, for that one id, before it goes on
//! ([`SamplerDraw::reads_whole`]). A step's sampled pick asks the best of the row
//! it read first in the same way. Whole rows stay for a request that wants
//! probabilities, one whose `logit_bias` or script filter changes its rows, one
//! whose decisions are read as evidence, and one whose sampler reads the whole
//! row outside a program too ([`best_read`]). A pick the program cannot make
//! ends the request with a
//! named error ([`GenError::Constrained`]). A pass draws one id a kept row, so
//! the program moves through the kept ids alone and nothing is taken back. A
//! forced call's program held while the model reasons steps until the
//! model's own close hands it the answer: a pass could keep ids past the
//! close that the program did not pick.
//!
//! A watch (a `tool_choice: auto` request's program) waits in free text for
//! the model's own call opener. Its pick reads the free text it takes itself
//! ([`FreeText`]): the think span's close while its program is held, then the
//! opener. A free pick is the unwatched request's (its draw, or the argmax),
//! and while the walk waits, in its reasoning and its free text, the request
//! takes the unwatched request's calls and reads: the same passes, each row
//! read to the best logits its own draw reads or, for a greedy watch that
//! changes no row, not at all ([`Pick::takes_argmax`]); the same steps, their
//! rows unread, read once the argmax is known to move or launched ahead where
//! that request's are ([`Gen::step`]). From the opener to the call's close the
//! request reads its rows as any program's does, and a pass runs through the
//! opener, the call and its close: a row whose best leaves the program's pick
//! open is read whole, wherever the pass began. The model spells the text the
//! program fixes there ([`Walk::choose_fixed`]), so a call takes the passes or the
//! steps its ids take with nothing held, and none of its text is fed apart. A
//! step launched ahead of the opener was the opener's own: the call after it takes
//! that step and reads its row, and inside the call no step is launched ahead,
//! since the program may refuse the argmax it would feed. On an engine that
//! drafts greedy requests alone the greedy watch passes its free text
//! ([`Engine::drafts_watched`]) and steps its calls. Such a pass reads no row, so
//! it ends with the opener's id ([`Pick::ends_pass`]): what it ran past that id
//! is taken back as a rejected proposal is, and the next id is the program's,
//! from the next step. Where the opener's id also wrote text past the opener
//! that the program does not start with, the refusal is returned once that id is
//! taken, after its stop words: a stop word that matches the opener ends the
//! request as a stop word does.
//!
//! That is the step arm, and a watch's only one. The jump arm (on by default,
//! [`Slot::schema_jump`]) feeds the ids any other program fixes in the calls
//! that read the decisions' rows. The run that opens the answer, the lead, rides
//! the prompt's call ([`Gen::take_lead`]), so the step that closes the prompt's
//! call reads the first decision's row. Each run after a decision is fed as one
//! call ([`Need::Fill`]): the id just taken and the run, the call's last id
//! stepped with it ([`Engine::next_after`]), so its row is the next decision's; a
//! run the bounds cut (the request's budget,
//! the cache's positions) is fed without its last id, which the loop then
//! takes as the step arm does. The call is the engine thread's, run like a
//! prompt's call (cut on the quantum's grid, a call a round beside other busy
//! slots, the last call the `next_after`), never inside a step. Every id fed is an id of
//! the answer, so nothing is taken back. After the last decision nothing is
//! fed or stepped: the closing text and the stop are the tail, taken with no
//! call, the stop the vocabulary's end of sequence ([`Gen::end`]; a request
//! whose stops lack it feeds its closing text as a run and picks its stop
//! from the row). The answer is the step arm's but for that stop id, and the
//! prompt cache holds the answer up to its last decision. A request that
//! asks for probabilities reads every row, and a penalized one counts the
//! fixed ids in its history before each draw, so each takes the step arm.
//! A run shorter than [`MIN_FILL`] ids is taken as the step arm takes it: a
//! call of one id is no cheaper than the step it replaces. On a drafting
//! engine either arm's picks ride its passes where it would step. A watched
//! call's runs are a few ids each: feeding one takes a prompt call and a step,
//! which cost more than the steps or the passes that write it.
//!
//! A request runs as a [`Gen`], one engine call at a time, so the engine
//! thread can make one call of several slots' steps: each running request's
//! next step a row of one [`Engine::step_slots`], its next drafted pass a row
//! of one [`Engine::advance_slots`]. A drafting engine serves one slot unless
//! it keeps its draft's state per slot ([`Engine::slot_drafts`]). Its prompt
//! is one call, cut where the engine asks at its messages, or on an engine
//! that says where such a call may be cut ([`Pace`]) calls the engine thread
//! runs one a round ([`Prompt`]).

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::api::logprobs::{Ask, Collector, RowError};
use crate::api::relock;
use crate::constrain::{Constraint, Draw, StepError, Walk};
use crate::engine::{
    CacheNote, Decoder, Drafted, Engine, EngineError, HELD_BEST, Landed, Pending, RefusedGrowth,
    RoomAsk, Sampler, SamplerDraw, SamplerFactory, SamplerRefused, SamplingParams, SaveInFlight,
    Saved, SharedPrefix, SlotDraw, SlotPass, SlotRow, StateError, Tokenizer,
};
use crate::media::{Held, MediaFeed, MediaSpan, common_prefix, keep_whole_spans};
use crate::promptcache::{
    Drained, Dropped, Filed, Incoming, Listed, Lost, NamedMeta, Naming, Parent, Placed,
    PromptCache, Refused, Saveable, Taken, Which,
};
use crate::reasoning::{ThinkEntry, ThinkSplit, ThinkTags};
use crate::sampling;
use crate::script::{ActiveScript, ScriptGuard};
use crate::slotfile::{self, Counting, cache_name_key};
use crate::stop::{Pushed, StopScan};

/// The tail rule: when a finished request's state is not copied.
#[path = "cachetail.rs"]
pub(crate) mod cachetail;
#[cfg(test)]
#[path = "cachetail_tests.rs"]
mod cachetail_tests;
/// The fork of a named cache and the check of a request that starts from one,
/// on the engine thread; a child of this module so it runs the slot's own steps.
#[path = "forkjob.rs"]
pub(crate) mod forkjob;

/// Request knobs after parsing, llama-server defaults filled in.
#[derive(Clone, Debug)]
pub(crate) struct GenParams {
    /// `-1` is unbounded (up to the context).
    pub n_predict: i64,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub stream: bool,
    pub timings_per_token: bool,
    pub return_progress: bool,
    pub include_usage: bool,
    /// Keep the longest cached prefix of the prompt (llama-server's default `true`).
    pub cache_prompt: bool,
    /// Optional session cache key (`cache_key`): tags prompt-cache states and
    /// slot sequences this request leaves behind so `POST /cache/release` can
    /// drop them when the session ends. Changes no prompt token or output.
    pub cache_key: Option<String>,
    /// The think-span budget, in generated ids taken while the span is open:
    /// spending it force-feeds the span's close id, which the model's context
    /// then really carries (llama-server's `--reasoning-budget` per request).
    /// `Some` only where a span can open — a prompt that already closed it has
    /// no reasoning to cap and the budget is silently ignored, as llama-server
    /// ignores the flag when thinking is off.
    pub reasoning_budget: Option<usize>,
    /// The loop guard, the request's `reasoning_loop`: the generation ends
    /// ([`StopKind::Loop`]) once the open think span repeats a cycle
    /// ([`Repeats`]). `true` only where a span can open, as the budget.
    pub reasoning_loop: bool,
    /// Where the prompt left the think span, for the budget's tracker: the
    /// ids before a model-opened span spends nothing, and its close ids are
    /// not forced until the span opens.
    pub think_entry: ThinkEntry,
    /// The tags of the model's think span, the server's: the budget's tracker
    /// reads the span's close in them and forces `think.close` when it is spent.
    pub think: ThinkTags,
    /// The chat parser's splitter of the span ([`crate::dsml::ChatParser`]),
    /// which the budget and the loop guard read so the span ends for them
    /// where it ends for the answer (a Qwen3-Coder call ends it without
    /// `</think>`); `None` reads `think` from `think_entry`.
    pub think_split: Option<ThinkSplit>,
    /// The probabilities the request asked for and the log its generation
    /// writes them to; `None` asks for none. Only the routes that render them
    /// set it.
    pub logprobs: Option<Ask>,
    /// The program the output follows (structured output), `None` for free
    /// text. Every token is the request's pick among the ids the program
    /// allows: the largest logit when it decodes greedily, else its sampler's
    /// draw from the row with every other id masked out.
    pub constraint: Option<Constraint>,
    /// How far a `tool_choice: auto` request's calls fall short of being held to
    /// its tools' schemas, and why ([`crate::constrain::Asked`]): the request's
    /// own stderr line says it. `None` where they are held, and where the chat
    /// format has no call to watch for.
    pub unheld: Option<String>,
    /// OpenAI's `logit_bias`: each id's addition to its logit before every
    /// pick, by id, none zero; empty changes nothing.
    pub logit_bias: Vec<(u32, f32)>,
    /// Output-language script filter (`output_lang`), `None` when disabled.
    pub script: Option<ActiveScript>,
}

/// llama-server's `timings` object, as the server clocked it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Timings {
    /// Prompt tokens evaluated by this request: the prompt less what the
    /// cache kept (`cache_n`).
    pub prompt_n: usize,
    /// The prompt's own engine time: its calls and its last id's step, not
    /// the other slots' decode rounds between the calls of a prompt run a
    /// call a round ([`Prompt`]).
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub n_ctx: usize,
    pub n_past: usize,
    /// Prompt positions kept from the previous request instead of evaluated.
    pub cache_n: usize,
    /// The prompt cache's work before the prompt phase: the slot's state
    /// saved, a cached state put back, the cut, and the idle slots' states
    /// saved ahead of the prompt's calls (ours; llama-server has no such
    /// field).
    pub cache_ms: f64,
    /// The whole prompt, kept and evaluated (llama-server's `n_prompt_tokens`;
    /// not a `timings` field).
    pub n_prompt: usize,
    /// The ids the draft proposed and the ones the target kept, over every
    /// pass (llama-server's `draft_n`, `draft_n_accepted`).
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    /// Why a request a drafting engine would have drafted ran plain steps
    /// instead (ours; llama-server has no such field): the first of
    /// `ignore_eos`, `logit_bias`, `sampling`, `logprobs` and `constraint`
    /// that holds, on an engine that does not draft sampled requests
    /// ([`Engine::drafts_sampled`]). `None` for a request that took passes
    /// and on an engine that does not draft.
    pub draft_off: Option<&'static str>,
    /// Why the engine's draft was off for the sequence the request ended on
    /// ([`Engine::draft_off`]: a state put back with no draft side, a side of another
    /// kind or one saved with the draft off, or a call that left it behind), which no
    /// request but one that starts at position 0 repairs and a save carries on (ours;
    /// `None` when it drafts, and on an engine that has no such draft).
    pub draft_state: Option<&'static str>,
    /// The passes that verified a proposal (llama-server's
    /// `n_draft_verif_steps`; not a `timings` field).
    pub draft_passes: usize,
    /// What a request that follows a program asked of the engine after its
    /// prompt (ours; `None` for free text).
    pub jump: Option<Jump>,
    /// Sequences the answer carries broken under the output-language filter
    /// ([`ScriptGuard::cuts`]): bytes written as U+FFFD, an invalid run, a special id
    /// inside a character, or a generation that ended inside one. Booked once, where
    /// the generation finishes (ours; `0` without the filter).
    pub script_cut: usize,
    /// What became of a named cache the engine would not take back for this
    /// request, which then ran from a full prefill ([`NAMED_KEPT`],
    /// [`NAMED_DROPPED`]; ours; `None` when no named cache was refused).
    pub cache_refused: Option<&'static str>,
    /// Whether the model ended its sequence inside the think span of a request whose output the
    /// server splits into reasoning and answer (a request with tools in `tool_choice` auto,
    /// among them): the reply holds reasoning only, no answer and no call, and its finish reason
    /// is still `stop` (ours; `false` for every other request, and for a forced call, which ends
    /// with an error instead ([`GenError::Unclosed`])).
    pub think_open: bool,
    /// The characters of reasoning the span held when `think_open` was booked; `0` otherwise.
    /// The ids generated are `predicted_n`.
    pub think_chars: usize,
}

/// The engine calls and picks of a request that follows a program, after its
/// prompt: the prompt's own calls and the step of its last id are
/// `prompt_ms`'s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Jump {
    /// Whether the request took the jump arm.
    pub arm: bool,
    /// The runs fed as calls, and the ids in them.
    pub spans: usize,
    pub span_ids: usize,
    /// The ids picked among a choice's options, and inside free strings.
    pub decisions: usize,
    pub free_steps: usize,
    /// A watched call's [`Picks::overruled`](program::Picks::overruled), `None` of any other
    /// program.
    pub overruled: Option<usize>,
    /// The engine's [`Engine::next`], [`Engine::prefill`] and
    /// [`Engine::next_after`] calls.
    pub next_calls: usize,
    pub prefill_calls: usize,
    pub next_after_calls: usize,
    /// The fixed ids that open the answer, fed by the prompt's call
    /// ([`Gen::take_lead`]).
    pub lead: usize,
    /// The ids taken after the program's last pick with no engine call, the
    /// stop included ([`Gen::tail_id`]).
    pub tail: usize,
}

impl Timings {
    /// The JSON llama-server emits, and `cache_ms`. A zero count gives NaN
    /// per-token fields, which serialize as `null` exactly as nlohmann writes
    /// them. The draft's two counts are there once a pass proposed, as
    /// llama-server's are; `draft_off` is there when the request ran plain
    /// steps on a drafting engine, naming why; `draft` is `off` with `draft_why`
    /// when the engine's draft was off for the sequence the request ended on;
    /// `script_cut` is there when the
    /// output-language filter's answer carries a broken sequence; a request
    /// that follows a program adds `constrained`, its [`Jump`] counts;
    /// `cache_refused` is there when a named cache was not taken back for the
    /// request; `think_open` and `think_chars` are there when the model's sequence ended inside the
    /// think span ([`Timings::think_open`]).
    pub(crate) fn to_json(&self) -> Value {
        let (pn, dn) = (self.prompt_n as f64, self.predicted_n as f64);
        let mut v = json!({
            "prompt_n": self.prompt_n,
            "prompt_ms": self.prompt_ms,
            "prompt_per_token_ms": self.prompt_ms / pn,
            "prompt_per_second": 1e3 / self.prompt_ms * pn,
            "predicted_n": self.predicted_n,
            "predicted_ms": self.predicted_ms,
            "predicted_per_token_ms": self.predicted_ms / dn,
            "predicted_per_second": 1e3 / self.predicted_ms * dn,
            "n_ctx": self.n_ctx,
            "n_past": self.n_past,
            "cache_n": self.cache_n,
            "cache_ms": self.cache_ms,
        });
        if self.draft_n > 0 {
            v["draft_n"] = json!(self.draft_n);
            v["draft_n_accepted"] = json!(self.draft_n_accepted);
        }
        if let Some(why) = self.draft_off {
            v["draft_off"] = json!(why);
        }
        if let Some(why) = self.draft_state {
            v["draft"] = json!("off");
            v["draft_why"] = json!(why);
        }
        if self.script_cut > 0 {
            v["script_cut"] = json!(self.script_cut);
        }
        if let Some(why) = self.cache_refused {
            v["cache_refused"] = json!(why);
        }
        if self.think_open {
            v["think_open"] = json!(true);
            v["think_chars"] = json!(self.think_chars);
        }
        if let Some(j) = &self.jump {
            let mut c = json!({
                "arm": if j.arm { "jump" } else { "step" },
                "spans": j.spans,
                "span_ids": j.span_ids,
                "decisions": j.decisions,
                "free_steps": j.free_steps,
                "next_calls": j.next_calls,
                "prefill_calls": j.prefill_calls,
                "next_after_calls": j.next_after_calls,
                "lead": j.lead,
                "tail": j.tail,
            });
            if let Some(n) = j.overruled {
                c["overruled"] = json!(n);
            }
            v["constrained"] = c;
        }
        v
    }

    /// One pass's draft counts into the request's.
    fn book(&mut self, d: Drafted) {
        self.draft_n += d.proposed;
        self.draft_n_accepted += d.accepted;
        self.draft_passes += usize::from(d.proposed > 0);
    }
}

/// One draft depth's counts: the passes that proposed an id at that depth
/// (the `d`-th id of their draft), and those whose target kept it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Depth {
    pub proposed: u64,
    pub accepted: u64,
}

/// One pass's draft counts into `depths`, depth `d` at index `d - 1`: a pass
/// that proposed `p` ids and kept `a` of them (the first `a`, as a target
/// keeps a prefix) proposed at depths 1 to `p` and was accepted at depths 1
/// to `a`.
fn book_depths(depths: &mut Vec<Depth>, d: Drafted) {
    if depths.len() < d.proposed {
        depths.resize(d.proposed, Depth::default());
    }
    for (k, at) in depths[..d.proposed].iter_mut().enumerate() {
        at.proposed += 1;
        at.accepted += u64::from(k < d.accepted);
    }
}

impl std::ops::AddAssign for Depth {
    fn add_assign(&mut self, d: Depth) {
        self.proposed += d.proposed;
        self.accepted += d.accepted;
    }
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopKind {
    Eos,
    Word,
    Limit,
    /// The loop guard found the open think span repeating a cycle
    /// ([`GenParams::reasoning_loop`]).
    Loop,
}

impl StopKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            StopKind::Eos => "eos",
            StopKind::Word => "word",
            StopKind::Limit => "limit",
            StopKind::Loop => "reasoning_loop",
        }
    }

    /// OpenAI `finish_reason`, and `reasoning_loop` for the loop guard's stop.
    pub(crate) fn finish_reason(self) -> &'static str {
        match self {
            StopKind::Eos | StopKind::Word => "stop",
            StopKind::Limit => "length",
            StopKind::Loop => "reasoning_loop",
        }
    }
}

/// The server's stderr finish line's cause word: the generation's own stop
/// (`eos`, `stop` for a stop string, `length`, `reasoning_loop`), `cancel` for
/// a request its client or the server's stop cut short, `error` for one that
/// failed. The one mapping, beside [`StopKind::finish_reason`]; the endpoints
/// never derive their own.
pub(crate) fn cause_word(stop: Option<StopKind>, failed: bool) -> &'static str {
    match stop {
        Some(StopKind::Eos) => "eos",
        Some(StopKind::Word) => "stop",
        Some(StopKind::Limit) => "length",
        Some(StopKind::Loop) => "reasoning_loop",
        None if failed => "error",
        None => "cancel",
    }
}

/// A finished generation.
pub(crate) struct Outcome {
    pub content: String,
    /// The special tokens' texts in `content`: byte offset and byte
    /// length, ascending ([`Event::Text`]).
    pub specials: Vec<(usize, usize)>,
    /// Every generated id, the end-of-generation one included.
    pub tokens: Vec<u32>,
    pub stop: StopKind,
    pub stopping_word: String,
    pub truncated: bool,
    pub timings: Timings,
}

impl Outcome {
    /// Whether the token limit or a stop string, which is looked for in a
    /// call's text as in any other, ended the generation before the model did:
    /// a call open there is read as far as it got.
    pub(crate) fn cut(&self) -> bool {
        matches!(self.stop, StopKind::Limit | StopKind::Word)
    }
}

/// What the loop hands its sink.
pub(crate) enum Event<'a> {
    /// The prompt is evaluated (llama-server's `prompt_progress`, sent once, complete).
    Prompt(&'a Timings),
    /// Text safe to stream, and the special tokens' texts in it, ascending,
    /// each as its byte offset and byte length ([`Tokenizer::is_special`]):
    /// the output parsers read a marker only where one whole token wrote it.
    /// Empty between the calls of a prompt or of a run of fixed ids
    /// ([`Need::Fill`]) run a call a round ([`Prompt`]): the event a client
    /// gone fails on, as a token's text does, its timings the request's so
    /// far.
    Text(&'a str, &'a [(usize, usize)], &'a Timings),
}

/// A slot the engine had no memory for the next rows of, `why` in the engine's
/// words ([`Engine::refused_growth`]).
#[derive(Debug, thiserror::Error)]
#[error(
    "slot {slot} is out of memory for its cache: {why}; this request ended and its memory was given \
     back, the other requests go on; try again when they have ended, or start the server with a \
     smaller --ctx-size or --parallel"
)]
pub(crate) struct SlotFull {
    pub slot: usize,
    pub why: String,
    /// Nothing of the call ran ([`RefusedGrowth::unrun`]).
    pub unrun: bool,
}

/// Why an engine call of a generation answered nothing.
#[derive(Debug, thiserror::Error)]
pub(crate) enum CallError {
    /// The engine failed: fatal to the server.
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// The slot's own: nothing of another slot ran, and the slot is to be
    /// emptied ([`Slot::erase`]) before its next call.
    #[error(transparent)]
    Full(#[from] SlotFull),
}

impl From<CallError> for GenError {
    fn from(e: CallError) -> GenError {
        match e {
            CallError::Engine(e) => GenError::Engine(e),
            CallError::Full(f) => GenError::Full(f),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum GenError {
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// The engine had no memory for the request's next rows: the request ends
    /// and its slot is emptied; the server keeps serving the others.
    #[error(transparent)]
    Full(#[from] SlotFull),
    /// The sink failed: the client went away.
    #[error("client: {0}")]
    Client(#[from] io::Error),
    /// Under `ignore_eos` the sampler chose an end-of-generation id, whose
    /// logit the loop had set to -inf: a sampler defect, not the engine's.
    #[error("ignore_eos: the sampler chose end-of-generation id {0}, whose logit is -inf")]
    Banned(u32),
    /// The row a generated token was taken from has no distribution (a NaN,
    /// a +inf, no finite logit) for the probabilities the request asked for.
    /// It ends the request, wherever in the generation it is met.
    #[error("the probabilities of generated token {token}: {error}")]
    Logprobs { token: usize, error: RowError },
    /// The program of a constrained request allows no id at a step.
    #[error(transparent)]
    Constrained(#[from] StepError),
    /// The model of a forced tool call ended its generation inside the think
    /// span the call follows ([`Constraint::follows_reasoning`]): no call was
    /// made.
    #[error(
        "constrained output: the generation ended inside the think span, before the forced tool \
         call"
    )]
    Unclosed,
    /// A special token the streaming decoder did not release whole (a space a
    /// cleaning vocabulary holds), so the loop cannot place its span in the
    /// text. The request ends; the server keeps serving the others.
    #[error("special token {0} was not released whole by the streaming decoder")]
    SpecialPiece(u32),
    /// A request that named its cache (`cache`) could not start from it: it
    /// ran no prompt call, and the refusal is the request's answer by its
    /// name and status ([`forkjob::Refusal`]).
    #[error("{0}")]
    Named(forkjob::Refusal),
}

pub(crate) fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The logits buffer the engine fills, or `None` on a greedy request (empty buffer).
fn out(logits: &mut [f32]) -> Option<&mut [f32]> {
    (!logits.is_empty()).then_some(logits)
}

/// The last `n` ids of `held` a draw's penalties see, in order: an image
/// span's positions are left out, as llama-server skips the null ids a media
/// chunk holds.
fn prompt_tail(held: &Held, n: usize) -> Vec<u32> {
    let mut spans = held.media.iter().rev().peekable();
    let mut tail: Vec<u32> = Vec::new();
    for (at, &id) in held.ids.iter().enumerate().rev() {
        if tail.len() == n {
            break;
        }
        while spans.next_if(|s| s.at > at).is_some() {}
        if spans.peek().is_some_and(|s| at < s.end()) {
            continue;
        }
        tail.push(id);
    }
    tail.reverse();
    tail
}

/// What a request does to every row before its pick: `logit_bias`'s
/// additions ([`GenParams::logit_bias`]), then -inf at each banned id (the
/// stop ids under `ignore_eos`, as llama-server's `logit_bias_eog`).
#[derive(Clone, Debug, Default)]
struct Bias {
    add: Vec<(u32, f32)>,
    banned: Vec<u32>,
}

impl Bias {
    fn is_empty(&self) -> bool {
        self.add.is_empty() && self.banned.is_empty()
    }

    /// Whether the changed row's largest logit can be another id than the
    /// row's own argmax `g`: an addition that raises some id, or one that
    /// changes `g`. Lowering other ids keeps `g` first.
    fn moves(&self, g: u32) -> bool {
        self.banned.contains(&g) || self.add.iter().any(|&(id, b)| b > 0.0 || id == g)
    }

    /// `logits` changed into `row`. A greedy draw's copy reads -0 as +0, so
    /// its largest logit ties the two by id as the engine's argmax does; any
    /// other copy keeps the signs.
    fn apply(&self, logits: &[f32], greedy: bool, row: &mut Vec<f32>) {
        row.clear();
        if greedy {
            row.extend(logits.iter().map(|&l| if l == 0.0 { 0.0 } else { l }));
        } else {
            row.extend_from_slice(logits);
        }
        let at = |id: u32| usize::try_from(id).ok();
        for &(id, b) in &self.add {
            if let Some(l) = at(id).and_then(|i| row.get_mut(i)) {
                *l += b;
            }
        }
        for &id in &self.banned {
            if let Some(l) = at(id).and_then(|i| row.get_mut(i)) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
}

/// The draw of a request that changes its rows ([`Bias`]): `draw` on the
/// changed copy of each row, or for a greedy request the copy's largest
/// logit (first of equals). A step's row ([`Gen::answer`], where a greedy
/// request whose argmax the change keeps first takes it unread) and a pass's
/// verified row ([`Engine::advance_sampled`]) are drawn from alike, so a
/// drafted run takes the ids a plain run takes and a pass never keeps a
/// banned id: where the draft proposed another id than the draw, the draw's
/// id is kept and the pass stops there.
fn biased(mut draw: Option<Sampler>, bias: Bias) -> Sampler {
    let greedy = draw.is_none();
    let mut row: Vec<f32> = Vec::new();
    Box::new(move |logits: &[f32], history: &[u32]| {
        bias.apply(logits, greedy, &mut row);
        match &mut draw {
            Some(s) => s.sample(&row, history),
            None => sampling::argmax(&row),
        }
    })
}

/// What takes each generated id from its logits row ([`Pick::answer`]): the
/// request's draw (its sampler, or the argmax), its change to the rows, the
/// program it follows and the probabilities it asks for. A step asks it once,
/// for the row the step wrote ([`Gen::answer`]). A drafted pass is lent it as
/// the pass's sampler ([`Gen::lend`]), which asks it once a kept row, in
/// position order, for that position's verified row: the pass stops after the
/// first id that is not its draft's, so every id it draws is kept. The pass
/// takes the ids, and holds the values, the steps would take from those rows,
/// and the program moves through the kept ids alone: nothing is taken back.
#[derive(Default)]
struct Pick {
    sampler: Option<Sampler>,
    /// The request's change to its rows: its `logit_bias`, and the stop ids
    /// under `ignore_eos`.
    bias: Bias,
    /// Stateful output-language script filter (`output_lang`), `None` when disabled.
    script: Option<ScriptGuard>,
    /// Whether the request is greedy: one that changes its rows draws
    /// through [`biased`] only where the change can move the engine's argmax
    /// ([`Bias::moves`]).
    greedy: bool,
    /// What reads each row and holds the request's probabilities, `None` on
    /// a request that asks for none.
    probs: Option<Collector>,
    /// The request's position in its program, `None` for free text and
    /// while the program is held.
    walk: Option<Walk>,
    /// The program held while the model reasons in the span the prompt left
    /// open ([`Constraint::follows_reasoning`]), or one the model may open
    /// under a watch: it becomes the walk once the model's own close is
    /// taken, a forced call's by [`Gen::spend`], a watch's by its pick
    /// ([`Pick::read`]). A forced call's request steps until then: a pass
    /// could keep ids past the close that the program did not pick.
    held: Option<Walk>,
    /// What a watch's pick reads of the free text it takes, `None` on a
    /// request whose program does not wait for a call ([`FreeText`]).
    free: Option<FreeText>,
    /// The changed copy of the row a program or a watch's free text picks
    /// from, empty while the request changes no row.
    biased_row: Vec<f32>,
    /// The row a sampled request's walk draws from, the ids its program does
    /// not allow masked ([`Draw::Sampled`]), kept for its capacity.
    masked: Vec<f32>,
    /// The rows answered since the pick was last lent to a pass
    /// ([`Gen::lend_out`]): the place among the pass's rows a refusal names.
    answered: usize,
    /// Whether the pass the pick is lent to can read no row for a program's pick:
    /// a watch's free text on an engine that drafts greedy requests alone, whose
    /// pass ends with the call opener ([`Pick::ends_pass`]).
    partial: bool,
    /// Whether the pass the pick is lent to was asked for each row's best alone:
    /// a program's id its best does not decide is then drawn from no row but one
    /// handed as whole ([`Row::Whole`]).
    cut: bool,
    /// Whether the best of the row being answered left a program's pick open
    /// ([`Pick::held_best`]): the row, handed whole, is not asked for its best again.
    open: bool,
    /// Whether a program's pick may come from its row's argmax or its best list:
    /// a sampler the best of a row can decide ([`best_read`]), no `logit_bias`
    /// or script filter that changes the row, and no decision read as evidence.
    lists: bool,
    /// The logits of a row.
    n_vocab: usize,
    /// The best of a whole row ([`Pick::held_unmasked`]), kept for its capacity.
    best: Vec<sampler::Candidate>,
    /// The program's refusal of a pick, with its row's place among its
    /// pass's (`answered` then) and what it refuses. A step's, or a pass's at
    /// its first row, the next [`Gen::pump`] returns before it takes the
    /// token; one at a later row is returned once the pass's ids before it
    /// are taken ([`Gen::advanced`]). The refused pick and every id after it
    /// go untaken. A watch's refusal of the text a free id wrote
    /// ([`Pick::read`]) names the row after that id's: the id is taken, its
    /// stop words read, and the refusal follows it ([`Gen::answer`] holds a
    /// step's).
    refused: Option<(usize, StepError, Refuses)>,
}

/// Where the row [`Pick::answer`] reads comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// A step, which read every logit of it, or none where the pick needs none;
    /// the engine's argmax beside it.
    Step(u32),
    /// A pass, as the engine hands it: whole, or cut to its best where the pass
    /// was asked for those alone.
    Pass,
    /// A pass that read this row whole ([`SamplerDraw::sample_whole`]).
    Whole,
}

impl Row {
    /// The row's argmax where the engine named it.
    fn named(self) -> Option<u32> {
        match self {
            Row::Step(g) => Some(g),
            Row::Pass | Row::Whole => None,
        }
    }

    /// The argmax of `row`, this one. A pass's comes with none named: its
    /// stand-in takes the engine's rule, `-0` tied with `+0` by id and a NaN
    /// never.
    fn argmax(self, row: &[f32]) -> u32 {
        let read = || sampler::argmax((0..=u32::MAX).zip(row.iter().copied())).0;
        self.named().unwrap_or_else(read)
    }
}

/// What a [`Pick`]'s refusal refuses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Refuses {
    /// A pick the program does not allow: no id is taken for it, so a
    /// request that ends on the ids before it never asks for it.
    Row,
    /// The text an id the watch took wrote: the id is taken, and the request
    /// ending on it does not spare the refusal.
    Text,
}

/// What a watch's pick reads of the ids it takes as free text, each as it
/// takes it, inside a pass as on a step: their text, as the generation loop's
/// own decoder releases it, for the call opener ([`Walk::saw`]), and while
/// the program is held, the think span's split, for the model's own close
/// ([`Walk::fed`]). The loop reads a pass's ids only once the pass is over,
/// so the pick reads them itself: the row after the opener's is the
/// program's. The ids inside a call are the program's and are not read: the
/// decoder holds nothing once the opener is in (else that id is refused), so
/// it stands where the loop's does again when the call closes.
struct FreeText {
    dec: Box<dyn Decoder>,
    vocab: Arc<dyn Tokenizer>,
    /// The think span's split while the program is held, `None` once the
    /// model's own close handed the program over.
    split: Option<ThinkSplit>,
}

impl Pick {
    /// Whether the request reads its rows: it draws (it samples or changes
    /// its rows), asks for probabilities, follows a program, or runs an
    /// output-language script filter.
    fn reads_rows(&self) -> bool {
        self.sampler.is_some()
            || self.probs.is_some()
            || self.walk.is_some()
            || self.held.is_some()
            || self.script.is_some()
    }

    /// The id taken from `row` for the next generated token: `forced` when
    /// the think budget forces its close, else [`Pick::choose`]'s; the row is
    /// read for the probabilities first and the id's value held for its text.
    fn answer(&mut self, row: &[f32], history: &[u32], forced: Option<u32>, of: Row) -> u32 {
        if let Some(c) = self.probs.as_mut() {
            c.read(row);
        }
        let free = self.watches();
        let id = forced.unwrap_or_else(|| self.choose(row, history, of));
        if let Some(c) = self.probs.as_mut() {
            c.pick(id, row);
        }
        if let Some(s) = self.script.as_mut() {
            s.observe(id);
        }
        self.answered += 1;
        if free {
            self.heard(id);
        }
        id
    }

    /// Direct draw from compact best `(id, logit)` pairs when this request has
    /// no logprobs, script filter, bias or pending refusal, and its next id is a
    /// program's that the pairs decide ([`Pick::held_best`]) or no program's, of
    /// a sampler that supports [`SamplerDraw::sample_best`].
    fn answer_best(&mut self, best: &[(u32, f32)], history: &[u32]) -> Option<u32> {
        if self.follows() {
            return self.held_best(best, history);
        }
        let free = self.watches();
        if self.probs.is_some()
            || (!free && (self.walk.is_some() || self.held.is_some()))
            || self.script.is_some()
            || !self.bias.is_empty()
            || self.refused.is_some()
            || self.greedy
        {
            return None;
        }
        let id = self.sampler.as_mut()?.sample_best(best, history)?;
        self.answered += 1;
        if free {
            self.heard(id);
        }
        Some(id)
    }

    /// Whether the next id is a watch's free text and its row's argmax: a
    /// greedy request that changes no row and asks for no probabilities, its
    /// row unread as the unwatched request's is.
    fn takes_argmax(&mut self) -> bool {
        self.greedy
            && self.bias.is_empty()
            && self.probs.is_none()
            && self.script.is_none()
            && self.watches()
    }

    /// The free id `argmax` a pass took unread ([`Pick::takes_argmax`]).
    fn took(&mut self, argmax: u32) {
        self.answered += 1;
        self.heard(argmax);
    }

    /// Whether the next id is `argmax`, its row's, with no logit read, and then
    /// taken: free text ([`Pick::takes_argmax`]), or the pick of a program that
    /// allows it ([`Walk::choose_top`]) for a greedy request, and for any where the
    /// program fixes the text, whose pick is no draw ([`Walk::fixes`]).
    fn take_argmax(&mut self, argmax: u32) -> bool {
        if self.takes_argmax() {
            self.took(argmax);
            return true;
        }
        if !self.picks_from_best() {
            return false;
        }
        let walk = self.walk.as_mut().expect("a program that picks");
        if !self.greedy && !walk.fixes() {
            return false;
        }
        let Some(picked) = walk.choose_top(argmax) else {
            return false;
        };
        if let Err(e) = picked {
            self.refused = Some((self.answered, e, Refuses::Row));
        }
        self.answered += 1;
        true
    }

    /// Whether the next id is a program's: neither free text nor a held
    /// program's reasoning.
    fn follows(&mut self) -> bool {
        self.walk.as_mut().is_some_and(|w| !w.in_free_text())
    }

    /// Whether the next id is a program's that a pass may pick from its row's
    /// argmax or best alone.
    fn picks_from_best(&mut self) -> bool {
        self.lists
            && self.probs.is_none()
            && self.refused.is_none()
            && !self.partial
            && self.follows()
    }

    /// The program's pick from `best`, a pass's row's best `(id, logit)` pairs,
    /// `None` where they do not decide it: the pass then reads the row whole
    /// ([`Pick::reads_whole`]).
    fn held_best(&mut self, best: &[(u32, f32)], history: &[u32]) -> Option<u32> {
        if !self.picks_from_best() {
            return None;
        }
        let Some(picked) = self.held_listed(best, self.n_vocab, history) else {
            self.open = true;
            return None;
        };
        let id = picked.unwrap_or_else(|e| {
            self.refused = Some((self.answered, e, Refuses::Row));
            best.first().map_or(0, |&(id, _)| id)
        });
        self.answered += 1;
        Some(id)
    }

    /// [`Walk::choose_listed`] of `best`, the best of a row of `n`, by the
    /// request's draw.
    fn held_listed(
        &mut self,
        best: &[(u32, f32)],
        n: usize,
        history: &[u32],
    ) -> Option<Result<u32, StepError>> {
        let walk = self.walk.as_mut()?;
        let mut draw = match self.sampler.as_mut() {
            Some(sampler) => Draw::Sampled {
                sampler,
                history,
                masked: &mut self.masked,
            },
            None => Draw::Greedy,
        };
        walk.choose_listed(best, n, &mut draw)
    }

    /// Whether the pass must hand the next id's row whole: a program's id that
    /// the best the pass was asked for did not decide.
    fn reads_whole(&mut self) -> bool {
        self.cut && !self.partial && self.refused.is_none() && self.follows()
    }

    /// Whether the pass the pick is lent to ends with the id just taken: it reads
    /// no row, and the next id is the program's, or refused.
    fn ends_pass(&mut self) -> bool {
        self.partial && self.free.is_some() && !self.watches()
    }

    /// Whether the next id is free text a watch reads ([`Pick::read`]).
    fn watches(&mut self) -> bool {
        self.free.is_some() && self.refused.is_none() && self.in_free_text()
    }

    /// A watch's free id, just taken and counted, read ([`Pick::read`]); its
    /// refusal is held for the row after it.
    fn heard(&mut self, id: u32) {
        if let Err(e) = self.read(id) {
            self.refused = Some((self.answered, e, Refuses::Text));
        }
    }

    /// Whether the next id is free text: the program held, or a walk that
    /// waits for its call opener.
    fn in_free_text(&mut self) -> bool {
        self.held.is_some() || self.walk.as_mut().is_some_and(Walk::in_free_text)
    }

    /// A watch's free id `id`, just taken, read ([`FreeText`]): while the
    /// program is held, its text into the think span's split, and where the
    /// split ends the span, the program handed over and the text past the
    /// close fed to it; else its text watched for the opener. Once the
    /// opener is in, bytes the decoder still holds are text after it that
    /// no piece showed the program: the named error.
    fn read(&mut self, id: u32) -> Result<(), StepError> {
        let f = self.free.as_mut().expect("a watch reads its free text");
        let piece = f.dec.push(id);
        let text = piece.as_deref().unwrap_or("");
        let walk = match f.split.as_mut() {
            Some(split) => {
                // A special id its piece cannot place ends the request by
                // name where the loop takes it ([`special_at`]), before any
                // id after it.
                let special = special_at(&*f.vocab, id, piece.as_deref()).ok().flatten();
                let s = split.push(text, special.as_slice());
                if !s.closed && s.content.is_empty() {
                    return Ok(());
                }
                f.split = None;
                self.walk = self.walk.take().or_else(|| self.held.take());
                let walk = self.walk.as_mut().expect("a held program to hand over");
                walk.fed(&s.content, &s.specials)?;
                walk
            }
            None => {
                let walk = self.walk.as_mut().expect("a watch's walk");
                walk.saw(id, text)?;
                walk
            }
        };
        if walk.waiting() || f.dec.flush().is_empty() {
            return Ok(());
        }
        Err(walk.stuck("the call opener's id also wrote part of a character after it"))
    }

    /// The program's pick from as little of `row`, whole, as decides it: the row's
    /// argmax where the program allows it, unread at a step, which has it from the
    /// engine; for a sampled request the row's best, one scan of it in place of a
    /// masked copy. `None` where they do not decide it.
    fn held_unmasked(
        &mut self,
        row: &[f32],
        history: &[u32],
        of: Row,
    ) -> Option<Result<u32, StepError>> {
        let walk = self.walk.as_mut()?;
        // A step reads no row for an id the program fixes: this one may hold another's.
        if let Some(fixed) = walk.choose_fixed(|| of.argmax(row)) {
            return Some(fixed);
        }
        if !self.lists {
            return None;
        }
        if self.greedy {
            return walk.choose_top(of.argmax(row));
        }
        let mut listed = std::mem::take(&mut self.best);
        sampler::best_of(row, HELD_BEST, &mut listed);
        let pairs: Vec<(u32, f32)> = listed.iter().map(|c| (c.id, c.logit)).collect();
        self.best = listed;
        self.held_listed(&pairs, row.len(), history)
    }

    /// The program's pick from `row`, whole: from what of it decides the pick
    /// ([`Pick::held_unmasked`]), else among the ids the program allows of
    /// the biased copy, a sampled request drawing with every other id masked.
    fn held_pick(&mut self, row: &[f32], history: &[u32], of: Row) -> Result<u32, StepError> {
        if !std::mem::take(&mut self.open)
            && let Some(picked) = self.held_unmasked(row, history, of)
        {
            return picked;
        }
        let walk = self.walk.as_mut().expect("a program that picks");
        let script_active = self.script.as_ref().is_some_and(ScriptGuard::active);
        let steer = if self.bias.add.is_empty() && !script_active {
            row
        } else {
            self.bias.apply(row, false, &mut self.biased_row);
            if let Some(s) = self.script.as_mut() {
                s.apply(&mut self.biased_row);
            }
            &self.biased_row
        };
        // The pick is drawn from the steered row; a choice's evidence is read
        // from the engine's own `row`, which neither the bias nor the filter changed.
        match self.sampler.as_mut() {
            Some(sampler) => walk.choose_by(
                steer,
                row,
                &mut Draw::Sampled {
                    sampler,
                    history,
                    masked: &mut self.masked,
                },
            ),
            None => walk.choose_by(steer, row, &mut Draw::Greedy),
        }
    }

    /// The request's pick from `row`: its program's pick ([`Pick::held_pick`]),
    /// else its draw (a sampled one, or one that changes its rows: [`biased`]
    /// draws from a copy) or the engine's argmax, which a greedy request whose
    /// change cannot move it takes as the step gave it. Past a
    /// refusal the pick is the argmax, never taken. A program's pick asked of
    /// a pass that reads no row for it is refused by name: the
    /// pass went on past the id it ends with ([`Pick::ends_pass`]); and so is
    /// one asked of a row that may be cut to its best, whose missing ids the
    /// program may allow.
    fn choose(&mut self, row: &[f32], history: &[u32], of: Row) -> u32 {
        if self.refused.is_some() {
            return of.argmax(row);
        }
        if let Some(walk) = self.walk.as_mut()
            && !walk.in_free_text()
        {
            let picked = if self.partial {
                Err(walk.stuck("a drafted pass went on past the call opener it ends with"))
            } else if self.cut && of == Row::Pass {
                Err(walk.stuck("a drafted pass gave the program's pick no whole row"))
            } else {
                self.held_pick(row, history, of)
            };
            return picked.unwrap_or_else(|e| {
                self.refused = Some((self.answered, e, Refuses::Row));
                of.argmax(row)
            });
        }
        // Free text is one path: an unwatched request's, a held program's
        // reasoning and a waiting watch's. A program's or script-filtered
        // request keeps its bias out of its sampler ([`Gen::new`]), so its
        // free text draws from the copy made here by [`biased`]'s rule.
        let script_active = self.script.as_ref().is_some_and(ScriptGuard::active);
        let moves = of
            .named()
            .is_none_or(|g| self.bias.moves(g) || self.script.as_ref().is_some_and(|s| s.moves(g)));
        let program = self.walk.is_some() || self.held.is_some();
        let has_inline_bias = (program || self.script.is_some()) && !self.bias.is_empty();
        let biased = (has_inline_bias || script_active) && (!self.greedy || moves);
        let row = if biased {
            self.bias.apply(row, self.greedy, &mut self.biased_row);
            if let Some(s) = self.script.as_mut() {
                s.apply(&mut self.biased_row);
            }
            &self.biased_row
        } else {
            row
        };
        match self.sampler.as_mut() {
            Some(draw) if !self.greedy || moves => draw.sample(row, history),
            None if biased => sampling::argmax(row),
            _ => of.argmax(row),
        }
    }
}

/// Where special id `id`'s text is in `piece`, the text the streaming decoder
/// released for it: the piece ends with it, after any bytes the decoder held;
/// `None` for an id that is not special. A piece that does not carry the text
/// whole (a space a cleaning decoder holds) cannot place it, and the request
/// ends by name rather than lose the span.
fn special_at(
    vocab: &dyn Tokenizer,
    id: u32,
    piece: Option<&str>,
) -> Result<Option<(usize, usize)>, GenError> {
    if !vocab.is_special(id) {
        return Ok(None);
    }
    let text = vocab.decode(&[id]);
    let at = piece
        .and_then(|p| p.strip_suffix(text.as_str()))
        .map(str::len)
        .ok_or(GenError::SpecialPiece(id))?;
    Ok(Some((at, text.len())))
}

/// Which of a request's tokens after the first the engine's passes take when
/// the engine drafts ([`passes_of`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Passes {
    /// None: it steps.
    Never,
    /// A greedy watch's free text, on an engine that drafts greedy requests
    /// alone ([`Engine::drafts_watched`]): its calls step.
    FreeText,
    /// Every one: a request that reads no row greedily ([`Engine::advance`]),
    /// and one that reads its rows ([`Pick::reads_rows`]) on an engine that
    /// drafts sampled requests ([`Engine::advance_sampled`]), each kept id
    /// its pick from its verified row.
    Always,
}

/// The passes of a request whose `pick` has taken no id yet.
fn passes_of(pick: &mut Pick, engine: &dyn Engine) -> Passes {
    if !pick.reads_rows() || engine.drafts_sampled() {
        Passes::Always
    } else if pick.takes_argmax() && engine.drafts_watched() {
        Passes::FreeText
    } else {
        Passes::Never
    }
}

/// Why `p`'s request, which reads its rows, takes a drafting engine's steps
/// ([`Timings::draft_off`]): `greedy` is whether it draws with no sampler of
/// its own, `pick` what it reads.
fn plain_why(p: &GenParams, greedy: bool, pick: &Pick) -> &'static str {
    if p.ignore_eos {
        "ignore_eos"
    } else if !p.logit_bias.is_empty() {
        "logit_bias"
    } else if p.script.is_some() {
        "output_lang"
    } else if !greedy {
        "sampling"
    } else if pick.probs.is_some() {
        "logprobs"
    } else {
        "constraint"
    }
}

/// Why `POST /cache/clear` drops a state, as its [`CacheNote::Evict`] names it.
const CLEARED: &str = "cleared by POST /cache/clear";

/// Why `POST /cache/release` drops a state, as its [`CacheNote::Evict`] names it.
const RELEASED: &str = "released by POST /cache/release";

/// The engine and its slots: what each slot's cache holds — the ids, one per
/// position, and the image spans among them ([`Held`]) — and the host prompt
/// cache of states the slots held before ([`PromptCache`]), one for every
/// slot. Every method but [`Slot::select`], [`Slot::held_of`],
/// [`Slot::step_slots`] and [`Slot::advance_slots`] acts on the selected slot.
pub(crate) struct Slot {
    pub engine: Box<dyn Engine>,
    vocab: Arc<dyn Tokenizer>,
    /// Every id the selected slot has evaluated since its last reset, in
    /// order, and the image spans among them. The last generated id of a
    /// request is not in it, as it is never fed back, unless the engine
    /// stepped it ahead ([`Slot::next_ahead`]).
    held: Held,
    /// The other slots' held sequences; the selected slot's entry is empty.
    parked: Vec<Held>,
    /// The slot whose held sequence `held` is.
    cur: usize,
    /// The slot the engine has selected: `None` after a call of several.
    selected: Option<usize>,
    /// Each slot's last request prompt, in ids, the one it fed; 0 when not
    /// known (nothing fed since the slot emptied, or a prompt fed in part:
    /// [`Gen::prompt_call`]). A state the slot took back
    /// whole (a cached state, a slot file) counts as all prompt.
    prompts: Vec<usize>,
    /// The selected slot's state while the engine holds another: the parked
    /// state handed back for the request about to start there
    /// ([`Slot::hand_back`]), which that request's [`Slot::reuse`] consumes.
    away: Option<Arc<dyn Saved>>,
    /// The selected slot's state is not on the engine, which holds another
    /// slot's ([`Slot::select_off`]): [`Slot::erase`] drops its ids alone.
    off: bool,
    cache: PromptCache,
    /// Each slot's state copy while it may still run ([`Slot::seal`]): its
    /// rows are not cut, reset or replaced before it has landed, but by a
    /// request that keeps what the copy's front leaves to it ([`Saving`]).
    saving: Vec<Option<Saving>>,
    /// A seal's state until the next request consumes this slot. A weak
    /// reference leaves the cache free to return its staging.
    sealed: Vec<Option<Weak<dyn Saved>>>,
    /// Whether a request that follows a program takes the jump arm.
    jump: bool,
    /// Whether a prompt may be cut to run beside other slots' decode rounds
    /// ([`Slot::prompt_yield`]).
    prompt_yield: bool,
    /// What became of the named cache the engine would not take back for the
    /// request [`Slot::reuse`] runs ([`NAMED_KEPT`], [`NAMED_DROPPED`]).
    refused: Option<&'static str>,
    /// What the engine said of that refusal, for the answer of a request that
    /// named the cache ([`Slot::check_named`]).
    refused_why: Option<String>,
    /// The tail rule's bound in rows, 0 off ([`cachetail`]).
    tail: usize,
    /// Each slot's request ends and the arrivals that followed.
    gaps: Vec<cachetail::Gap>,
    /// The rate of the last copy, on the copy stream or on the request path.
    rate: cachetail::Rate,
    /// Per slot: its last request went on with the conversation the slot held
    /// (it carried the slot's last prompt whole), as the next one is predicted
    /// to.
    goes_on: Vec<bool>,
    /// What a row of prompt costs, as the last prompt calls ran.
    prompt: cachetail::PromptRate,
    /// The requests waiting for a slot when the request that ended last did,
    /// as the worker read the board ([`Slot::set_queued`]).
    queued: usize,
    /// The states the tail rule did not copy, over the slot's life.
    skipped: u64,
    /// Per slot: the state it holds was judged a skip, and counted, at its
    /// seal; the request that takes the slot next reads it ([`Slot::reuse`]),
    /// and a state judged again is not counted again.
    told: Vec<bool>,
    /// Each slot's last request started from a named cache and did not ask to
    /// keep its own end: its state is not copied ([`cachetail::skips`]).
    from_named: Vec<bool>,
    /// Each slot's last writer session key (`cache_key`), `None` for a keyless
    /// request, a file restore, a fork, or an empty slot.
    slot_keys: Vec<Option<String>>,
    /// Per slot: a `POST /cache/release` arrived while the slot was busy
    /// running a request with this `cache_key`; erased automatically when that
    /// request ends.
    pending_release: Vec<Option<String>>,
    /// Per slot: what its last request shared with it, and the ids its
    /// requests fed again for want of a cut ([`Slot::marked_cuts`]).
    shares: Vec<Shared>,
    /// The time the selected calls of a prompt that fed an image spent in the
    /// engine since it was last taken ([`Slot::take_media_ms`]).
    media_ms: f64,
    /// The clock the arrivals' gaps read: `Instant::now`, and a test's own.
    clock: fn() -> Instant,
    /// How a prompt run for a slot action is cut ([`interleaves`]): the engine's way, while another slot
    /// is generating or has a prompt running in parts, set by the engine thread before each action runs
    /// ([`crate::worker`]); `None` runs the prompt in one go, as a request's is when no other slot is busy.
    pub(crate) pace: Option<Pace>,
    /// Which slots nothing runs on, for a call the device has no memory for
    /// ([`Slot::room_from_idle`]); `None` where no slot has memory another
    /// could take (the slots take the engine in turns).
    pub(crate) idle: Option<Box<dyn IdleSlots>>,
}

/// A slot's state copy that may still run ([`Slot::seal`]).
#[derive(Clone)]
struct Saving {
    copy: Pending,
    /// The fewest positions a call must keep to run under what is left of the
    /// copy, once a request has waited for a front of it ([`Pending::front`]).
    left: Option<usize>,
    /// What requests waited for its fronts, in ms, which the copy's `Landed`
    /// note counts.
    waited_ms: f64,
}

impl Saving {
    fn new(copy: Pending) -> Saving {
        Saving {
            copy,
            left: None,
            waited_ms: 0.0,
        }
    }
}

/// The slots no request and no action uses, as the worker's board has them.
pub(crate) trait IdleSlots: Send {
    /// The free slots, the one a request or an action left longest ago first.
    fn free(&self) -> Vec<usize>;
    /// Keeps `slot` from every request and action until
    /// [`IdleSlots::give_back`]; false when it is not free any more.
    fn take(&self, slot: usize) -> bool;
    /// `slot`, which holds `positions` now, is free again.
    fn give_back(&self, slot: usize, positions: usize);
}

/// What idle slots give their memory up for ([`Slot::room_from_idle`]).
#[derive(Clone, Copy, Debug)]
enum Want {
    /// A call the engine refused memory ([`Slot::enough_of`]).
    Refused,
    /// A prompt that would read its cache from host memory ([`Slot::worth_of`]).
    HostReads,
}

/// The bytes a prompt must read less from host memory for each byte an idle conversation holds, for that
/// conversation to leave the device ahead of it ([`Slot::worth_of`]).
///
/// The conversation goes to the prompt cache now and comes back with its next request. On an RTX 5090,
/// 42,001 positions of Qwen4-35B-A3B (0.97 GB) come back in 0.4 s, and a prompt reads its host rows at 21.7
/// GB/s: with as long for the way out, 18 bytes read for each byte held. At 32 the prompt gains nearly twice
/// what the move costs, the way back counted, so two conversations that take turns move only on turns that
/// are the shorter for it, and a turn of a few hundred ids moves none.
const IDLE_BYTE: u64 = 32;

/// How many times over [`IDLE_BYTE`] counts for the part of a conversation the prompt cache does not keep: its next
/// request evaluates it again, 3.3 s for the positions that come back in 0.8 s both ways.
const LOST: u64 = 4;

/// Where a prompt call that runs a part a round is cut: what the engine says of its own calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pace {
    /// At the multiples of the engine's quantum, which leave every bit of the one call
    /// ([`Engine::prompt_quantum`]).
    Grid(NonZeroUsize),
    /// At the ends of the engine's own passes, asked before each part ([`Engine::prompt_part`]), in a call of
    /// more ids than this ([`Engine::prompt_passes`]).
    Passes(NonZeroUsize),
}

impl Pace {
    /// The engine's: its quantum where it names one, else its passes.
    pub(crate) fn of(engine: &dyn Engine) -> Option<Pace> {
        (engine.prompt_quantum().map(Pace::Grid))
            .or_else(|| engine.prompt_passes().map(Pace::Passes))
    }

    /// The quantum, of an engine that names one: what a run of fixed ids is cut on ([`Gen::fill`]).
    pub(crate) fn grid(self) -> Option<NonZeroUsize> {
        match self {
            Pace::Grid(q) => Some(q),
            Pace::Passes(_) => None,
        }
    }

    /// The most ids of a call that runs in one go.
    fn whole(self) -> usize {
        match self {
            Pace::Grid(n) | Pace::Passes(n) => n.get(),
        }
    }
}

/// How a prompt call of `n` ids (the prompt and the answer's lead the call carries), whose cache kept
/// `cache_n`, is cut to run in parts, at most one a round: by `pace` (the engine's, and only while another
/// slot is generating or has a prompt running in parts) when the call (`cache_n..n-1`) holds more ids than one
/// that runs in one go. The one rule of the requests' prompts ([`crate::worker`]) and of a fork's
/// ([`Slot::fork`]): they advance in the same units, taken in turn.
pub(crate) fn interleaves(pace: Option<Pace>, n: usize, cache_n: usize) -> Option<Pace> {
    pace.filter(|p| n.saturating_sub(1 + cache_n) > p.whole())
}

/// [`Timings::cache_refused`]: the engine could not take a named cache back
/// now (no room, an I/O error), so it stays cached and the request ran from a
/// full prefill.
pub(crate) const NAMED_KEPT: &str =
    "a named cache could not be taken back now: it is kept, and this request ran without it";

/// [`Timings::cache_refused`]: a named cache is lost for good (the engine
/// refused its state for good, or the copy that was to fill it failed), so the
/// cache is dropped and the request ran from a full prefill.
pub(crate) const NAMED_DROPPED: &str =
    "a named cache was lost for good: it is dropped, and this request ran without it";

/// Another slot's cache a request takes its prefix from ([`Slot::share_pick`]):
/// the slot, the ids the request shares with it and what the engine keeps
/// of them.
#[derive(Clone, Copy)]
struct Lend {
    from: usize,
    common: usize,
    kept: usize,
}

/// What a cache hit put back ([`Slot::load`]).
struct Loaded {
    positions: usize,
    bytes: u64,
    ms: f64,
    resumed: usize,
    waited_ms: f64,
}

/// Whether an engine's refusal to take a cached state back is final for that
/// state, which no later try changes, so it is dropped, a named cache too; any
/// other refusal keeps it. The kinds an engine answers a
/// `resume`/`resume_prefix` with (`StateError`; [`StateError::Engine`] is the
/// server's end and never reaches the caller of this):
///
/// | error | what it says | final |
/// |---|---|---|
/// | `Format` | refused by name: another model's state, a layout, a draft side or a count that does not fit, a corrupt state (the seats' `GpuError::State` and `Shape`); also a state whose draft store the card has no memory for (`Shape` as well), which a later try may pass but is final for the cache it names all the same | yes |
/// | `Full` | the device has no memory now for the state's positions | no |
/// | `NoRoom` | the staging pool has no room now | no |
/// | `Io` | a read failed | no |
/// | `Unsupported` | the engine takes no state back: it has no state of its own to lose by it | no |
fn refusal_is_final(why: &StateError) -> bool {
    matches!(why, StateError::Format(_))
}

impl Slot {
    /// A named cache's fate on this request's timings ([`Timings::cache_refused`]):
    /// the loss of one is not hidden by a kept one the same request met.
    fn name_fate(&mut self, tag: &'static str) {
        if tag == NAMED_DROPPED || self.refused.is_none() {
            self.refused = Some(tag);
        }
    }

    /// The engine with one slot.
    #[cfg(test)]
    pub(crate) fn new(engine: Box<dyn Engine>) -> Slot {
        Slot::with_slots(engine, 1)
    }

    /// The engine with `n` slots (at least 1, at most what it declares).
    pub(crate) fn with_slots(engine: Box<dyn Engine>, n: usize) -> Slot {
        Slot {
            vocab: engine.tokenizer(),
            cache: PromptCache::new(engine.cache_ram()),
            engine,
            held: Held::default(),
            parked: vec![Held::default(); n],
            cur: 0,
            selected: Some(0),
            prompts: vec![0; n],
            away: None,
            off: false,
            saving: vec![None; n],
            sealed: vec![None; n],
            jump: true,
            prompt_yield: true,
            refused: None,
            refused_why: None,
            tail: cachetail::from_env(),
            gaps: vec![cachetail::Gap::default(); n],
            rate: cachetail::Rate::default(),
            goes_on: vec![false; n],
            prompt: cachetail::PromptRate::default(),
            queued: 0,
            skipped: 0,
            told: vec![false; n],
            from_named: vec![false; n],
            slot_keys: vec![None; n],
            pending_release: vec![None; n],
            shares: vec![Shared::default(); n],
            media_ms: 0.0,
            clock: Instant::now,
            pace: None,
            idle: None,
        }
    }

    /// The slot whose tail rule has the bound `rows` in place of the lever's
    /// (`BLOOMERY_CACHE_TAIL`); 0 turns it off ([`cachetail`]).
    #[cfg(test)]
    pub(crate) fn with_cache_tail(mut self, rows: usize) -> Slot {
        self.tail = rows;
        self
    }

    /// The slot whose arrivals' gaps are read off `clock`: a test moves time
    /// without sleeping.
    #[cfg(test)]
    pub(crate) fn with_gap_clock(mut self, clock: fn() -> Instant) -> Slot {
        self.clock = clock;
        self
    }

    /// The slot whose prompt rate is `ms_per_row` (none: not yet measured)
    /// whatever its calls take: a test names what the rule reads.
    #[cfg(test)]
    pub(crate) fn with_prompt_rate(mut self, ms_per_row: Option<f64>) -> Slot {
        self.prompt = cachetail::PromptRate::pinned(ms_per_row);
        self
    }

    /// The states the tail rule did not copy, over the slot's life:
    /// `/metrics`' `prompt_cache_snapshots_skipped_total`.
    pub(crate) fn snapshots_skipped(&self) -> u64 {
        self.skipped
    }

    /// Whether the tail rule is on: the worker reads the board for it only
    /// then ([`Slot::set_queued`]).
    pub(crate) fn tail_on(&self) -> bool {
        self.tail > 0
    }

    /// The requests waiting for a slot as the next [`Slot::seal`] sees them:
    /// the worker reads the board before it seals the slots whose requests
    /// ended, and one that waits arrives the moment its slot's request ends.
    pub(crate) fn set_queued(&mut self, waiting: usize) {
        self.queued = waiting;
    }

    /// A prompt of `rows` rows took `ms` of the engine's time
    /// ([`cachetail::PromptRate`]).
    fn prompt_seen(&mut self, rows: usize, ms: f64) {
        self.prompt.observe(rows, ms);
    }

    /// Whether a request that follows a program takes the jump arm (the
    /// default) or the step arm alone (`BLOOMERY_SCHEMAJUMP=off`).
    pub(crate) fn schema_jump(mut self, on: bool) -> Slot {
        self.jump = on;
        self
    }

    /// Whether a prompt is cut to run beside other slots' decode rounds where
    /// the engine names a cut (the default), or always runs as one call
    /// (`BLOOMERY_PROMPT_YIELD=off`).
    pub(crate) fn prompt_yield(mut self, on: bool) -> Slot {
        self.prompt_yield = on;
        self
    }

    /// How the engine lets a prompt be cut ([`Pace::of`]); `None` on a server
    /// that runs every prompt as one call ([`Slot::prompt_yield`]).
    pub(crate) fn engine_pace(&self) -> Option<Pace> {
        if self.prompt_yield {
            Pace::of(&*self.engine)
        } else {
            None
        }
    }

    /// The slot whose prompt cache drops a state idle for `ttl`
    /// (`--cache-ttl`); `None`, or a zero duration, never drops one for its
    /// age. Set before the slot serves: the cache is rebuilt empty.
    pub(crate) fn with_cache_ttl(mut self, ttl: Option<Duration>) -> Slot {
        self.cache = PromptCache::new(self.engine.cache_ram()).with_ttl(ttl);
        self
    }

    /// How long a cached state may idle ([`Slot::with_cache_ttl`]).
    pub(crate) fn cache_ttl(&self) -> Option<Duration> {
        self.cache.ttl()
    }

    /// The cached states dropped for their age, over the slot's life.
    pub(crate) fn cache_expired(&self) -> u64 {
        self.cache.expired()
    }

    /// Whether [`Slot::expire_cache`] has a state to look at by `now`.
    pub(crate) fn cache_due(&self, now: Instant) -> bool {
        self.cache.due(now)
    }

    /// The first time [`Slot::expire_cache`] has a state to drop, as of
    /// `now`; `None` with no time to live or no state cached.
    pub(crate) fn next_cache_expiry(&self, now: Instant) -> Option<Instant> {
        self.cache.next_expiry(now)
    }

    /// Drops every cached state idle for the time to live by `now`, each
    /// noted; returns how many. The copies that have landed are settled first,
    /// since a state leaves only once its copy has. Nothing happens, and no
    /// engine call is made, without a time to live. An engine failure is the
    /// server's.
    pub(crate) fn expire_cache(&mut self, now: Instant) -> Result<usize, EngineError> {
        if self.cache.ttl().is_none() {
            return Ok(0);
        }
        self.refresh()?;
        Ok(self.drop_expired(now))
    }

    /// The count of changes to what [`Slot::cache_states`] lists
    /// ([`PromptCache::changes`]).
    pub(crate) fn cache_changes(&self) -> u64 {
        self.cache.changes()
    }

    /// The prompt cache's budget, the host bytes its states hold now and the
    /// states, least recently used first: what `GET /cache` shows, read
    /// without the engine.
    pub(crate) fn cache_states(&self) -> (u64, u64, Vec<Listed>) {
        (self.cache.budget(), self.cache.bytes(), self.cache.list())
    }

    /// The prompt cache's budget in bytes, 0 when it is off.
    pub(crate) fn cache_budget(&self) -> u64 {
        self.cache.budget()
    }

    /// The first of `ids` the prompt cache does not hold, in the order given:
    /// one pass over its states, not one per id.
    pub(crate) fn first_not_cached(&self, ids: &[u64]) -> Option<u64> {
        self.cache.first_missing(ids)
    }

    /// The ids of the named caches `names`, in the order given, or the first
    /// name no cache has: one pass over the states, not one per name.
    pub(crate) fn cache_ids_of<'n>(&self, names: &'n [String]) -> Result<Vec<u64>, &'n str> {
        self.cache.ids_of_names(names)
    }

    /// `state` of `held` into the prompt cache as a request's end would put
    /// it: a test's way to a cache with states in it.
    #[cfg(test)]
    pub(crate) fn seed_cache(&mut self, held: Held, state: Arc<dyn Saved>) {
        self.cache.insert(held, state, 0.0, true);
    }

    /// The id of the named cache `name`.
    #[cfg(test)]
    pub(crate) fn cache_id_of(&self, name: &str) -> Option<u64> {
        self.cache.id_of_name(name)
    }

    /// The prompt-cache states `which` selects leave, each noted, and are
    /// returned oldest first with the pinned ones the selection spared and the
    /// caches left with their parent gone. A state whose copy still runs is
    /// landed first (waited for, as a request that takes it back waits), so
    /// its staging is free when it drops; a copy that fails takes its state
    /// out of the cache on its own and is not among the returned. Nothing
    /// else is touched: the slots keep what they hold. An engine failure is
    /// the server's.
    pub(crate) fn clear_cache(&mut self, which: Which<'_>) -> Result<Drained, EngineError> {
        for p in self.cache.in_flight_of(which) {
            self.land(&p)?;
        }
        let gone = self.cache.drain(which);
        for d in &gone.dropped {
            self.engine.note(&CacheNote::Evict {
                positions: d.tokens,
                bytes: d.bytes,
                why: CLEARED,
            });
        }
        Ok(gone)
    }

    /// Drops unpinned prompt-cache states claimed only by `key` ("claims + one
    /// trunk"), landing any in-flight copy claimed by `key` first.
    pub(crate) fn release_prompt_cache(&mut self, key: &str) -> Result<Vec<Dropped>, EngineError> {
        for p in self.cache.in_flight_for_key(key) {
            self.land(&p)?;
        }
        let dropped = self.cache.release_key(key);
        for d in &dropped {
            self.engine.note(&CacheNote::Evict {
                positions: d.tokens,
                bytes: d.bytes,
                why: RELEASED,
            });
        }
        Ok(dropped)
    }

    /// The session `cache_key` that last wrote `slot`, if any.
    pub(crate) fn slot_key(&self, slot: usize) -> Option<&str> {
        self.slot_keys[slot].as_deref()
    }

    /// Marks `slot` for deferred release when its in-flight request for `key`
    /// ends.
    pub(crate) fn set_pending_release(&mut self, slot: usize, key: String) {
        self.pending_release[slot] = Some(key);
    }

    /// Takes any deferred release queued for `slot`.
    pub(crate) fn take_pending_release(&mut self, slot: usize) -> Option<String> {
        self.pending_release[slot].take()
    }

    /// Saves one unclaimed trunk snapshot of the selected `slot` when the
    /// prompt cache is enabled and no existing entry already covers its prefix,
    /// so releasing the first session on a non-async-snapshot engine still
    /// leaves a shared trunk in host RAM before the slot is erased.
    pub(crate) fn save_trunk_if_needed(&mut self, slot: usize) -> Result<(), EngineError> {
        if !self.cache.enabled() || self.held.ids.len() < 2 || self.cache.has_trunk_for(&self.held)
        {
            return Ok(());
        }
        self.settle(slot)?;
        if !self.snapshot_fits()? {
            return Ok(());
        }
        let t = Instant::now();
        match self.engine.snapshot() {
            Ok(state) => {
                self.rate.landed(state.n_bytes(), ms_since(t));
                self.keep_with_key(slot, state, true, None, t, None);
                Ok(())
            }
            Err(StateError::Engine(e)) => Err(e),
            Err(_) => Ok(()),
        }
    }

    /// Keeps one unclaimed trunk from `slot`'s already-parked state when no
    /// prompt-cache entry covers its prefix yet (turns mode).
    pub(crate) fn save_parked_trunk_if_needed(&mut self, slot: usize, state: &Arc<dyn Saved>) {
        let held = self.held_of(slot);
        if !self.cache.enabled() || held.ids.len() < 2 || self.cache.has_trunk_for(held) {
            return;
        }
        self.keep_with_key(slot, Arc::clone(state), false, None, Instant::now(), None);
    }

    /// Clears a parked slot's bookkeeping without touching the engine (used in
    /// turns mode when releasing an idle slot that is not currently loaded on
    /// the engine).
    pub(crate) fn clear_parked(&mut self, slot: usize) -> usize {
        let n = std::mem::take(self.held_mut(slot)).len();
        self.prompts[slot] = 0;
        self.slot_keys[slot] = None;
        self.pending_release[slot] = None;
        self.from_named[slot] = false;
        n
    }

    /// Keeps `state` of `held` as the named, pinned cache `naming` says
    /// ([`PromptCache::insert_named`]), noted as any save is; the entry's id,
    /// or why it is refused. `copied`: the state is a snapshot taken for it
    /// (`false` for a slot's own state taken as it is).
    pub(crate) fn keep_named(
        &mut self,
        held: Held,
        state: Arc<dyn Saved>,
        naming: Naming,
        ms: f64,
        copied: bool,
    ) -> Result<u64, Refused> {
        let placed = self.cache.insert_named(held, state, naming, ms, copied)?;
        self.noted(placed)
    }

    /// [`Slot::keep_named`] of a state whose copy still runs
    /// ([`Engine::snapshot_begin`]): the entry stays until the copy lands, as
    /// any state's does ([`Slot::refresh`]).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the engines' own copy stream's caller is a later round"
        )
    )]
    pub(crate) fn keep_named_pending(
        &mut self,
        held: Held,
        pending: Pending,
        naming: Naming,
        ms: f64,
    ) -> Result<u64, Refused> {
        let placed = self.cache.insert_named_pending(held, pending, naming, ms)?;
        self.noted(placed)
    }

    /// The notes of a named cache's placing, told to the engine; its id.
    fn noted(&self, placed: Placed) -> Result<u64, Refused> {
        for note in &placed.notes {
            self.engine.note(note);
        }
        Ok(placed.id.expect("a named state is kept or refused"))
    }

    /// [`PromptCache::expire`] at `now` with each drop noted, for a caller
    /// that has settled the landed copies; returns how many.
    fn drop_expired(&mut self, now: Instant) -> usize {
        let notes = self.cache.expire(now);
        for note in &notes {
            self.engine.note(note);
        }
        notes.len()
    }

    /// The slots the engine serves.
    pub(crate) fn slots(&self) -> usize {
        self.parked.len()
    }

    /// Makes `slot` the selected one, on the engine too when it changes.
    ///
    /// # Panics
    ///
    /// When another slot is selected while the selected one's handed-back
    /// state waits for its request ([`Slot::hand_back`]).
    pub(crate) fn select(&mut self, slot: usize) -> Result<(), EngineError> {
        assert!(
            self.away.is_none() || self.cur == slot,
            "slot {} was handed its parked state back and slot {slot} was selected before a \
             request took it",
            self.cur
        );
        self.off = false;
        if self.selected != Some(slot) {
            self.engine.select_slot(slot)?;
            self.selected = Some(slot);
        }
        if self.cur != slot {
            let parked = std::mem::take(&mut self.parked[slot]);
            self.parked[self.cur] = std::mem::replace(&mut self.held, parked);
            self.cur = slot;
        }
        Ok(())
    }

    /// [`Slot::select`] of a slot whose state the engine does not hold, for
    /// an action that drops it ([`Slot::erase`]); the next select ends it.
    pub(crate) fn select_off(&mut self, slot: usize) -> Result<(), EngineError> {
        self.select(slot)?;
        self.off = true;
        Ok(())
    }

    /// Why the engine's draft is off for `slot`'s sequence ([`Engine::draft_off`]), when the
    /// engine holds that sequence now (the slot is the selected one and its state is on the
    /// engine): `None` when the draft is on, and when the engine does not hold the sequence,
    /// which [`Slot::holds`] tells apart.
    pub(crate) fn draft_off_of(&self, slot: usize) -> Option<&'static str> {
        if self.holds(slot) {
            self.engine.draft_off()
        } else {
            None
        }
    }

    /// Whether the engine holds `slot`'s sequence now: it is the selected slot, and its state
    /// has not gone to the park table or the prompt cache.
    pub(crate) fn holds(&self, slot: usize) -> bool {
        !self.off && self.selected == Some(slot) && self.cur == slot && self.away.is_none()
    }

    /// What `slot`'s cache holds: its ids and their image spans.
    pub(crate) fn held_of(&self, slot: usize) -> &Held {
        if slot == self.cur {
            &self.held
        } else {
            &self.parked[slot]
        }
    }

    /// `state`, the selected slot's parked state of the ids it holds, handed
    /// back for the request about to start on it while the engine holds
    /// another: that request's [`Slot::reuse`] puts it into the prompt cache
    /// as it is where the rule saves it (no copy), and back into the engine
    /// only when the request keeps some of it.
    ///
    /// # Panics
    ///
    /// When `state` holds other than the slot's positions: the park table and
    /// the slot disagree.
    pub(crate) fn hand_back(&mut self, state: Arc<dyn Saved>) {
        assert_eq!(
            state.n_tokens(),
            self.held.len(),
            "slot {}'s parked state holds {} positions, the slot {}",
            self.cur,
            state.n_tokens(),
            self.held.len()
        );
        self.away = Some(state);
    }

    fn held_mut(&mut self, slot: usize) -> &mut Held {
        self.sealed[slot] = None;
        self.told[slot] = false;
        if slot == self.cur {
            &mut self.held
        } else {
            &mut self.parked[slot]
        }
    }

    /// What the failure `e` of a call that ran the slots `ran` is: that
    /// slot's, when the engine names one of them as out of memory
    /// ([`Engine::refused_growth`]), else the engine's. A slot the call did
    /// not run is no one's request to end: the engine's error.
    fn call_failed(&mut self, e: EngineError, ran: &[usize]) -> CallError {
        match self.engine.refused_growth() {
            Some(RefusedGrowth { slot, unrun }) if ran.contains(&slot) => SlotFull {
                slot,
                why: e.0,
                unrun,
            }
            .into(),
            Some(RefusedGrowth { slot, .. }) => EngineError(format!(
                "a call of slots {ran:?} was refused for the growth of slot {slot}: {}",
                e.0
            ))
            .into(),
            None => e.into(),
        }
    }

    /// `f`, an engine call that runs the slots `ran`, each for `rows` positions
    /// (a prompt's part: to the prompt's end). One the engine refused
    /// for a slot's memory before anything of it ran
    /// ([`RefusedGrowth::unrun`]) is made again each time idle slots gave their
    /// memory up for it ([`Slot::room_from_idle`]); where they cannot, a
    /// drafted `pass` is made again as a plain step where the engine has room
    /// for that ([`Engine::plain_passes`]). Every other failure, and a refusal
    /// nothing helps, is the call's. Each idle slot is emptied once and each slot
    /// of `ran` goes plain once, so the call is made at most once more for
    /// every slot, whatever the engine answers.
    fn call<T>(
        &mut self,
        ran: &[usize],
        rows: usize,
        pass: bool,
        mut f: impl FnMut(&mut dyn Engine) -> Result<T, EngineError>,
    ) -> Result<T, CallError> {
        let (mut emptied, mut plain) = (Vec::new(), Vec::new());
        loop {
            let e = match f(self.engine.as_mut()) {
                Ok(v) => return Ok(v),
                Err(e) => self.call_failed(e, ran),
            };
            let CallError::Full(SlotFull {
                slot, unrun: true, ..
            }) = e
            else {
                return Err(e);
            };
            let ask = RoomAsk {
                slot,
                rows,
                shares: false,
            };
            if self.room_from_idle(ask, Want::Refused, ran, &mut emptied)? {
                continue;
            }
            if !pass || plain.contains(&slot) || !self.engine.plain_passes(slot)? {
                return Err(e);
            }
            plain.push(slot);
        }
    }

    /// `put`, which puts a state of `rows` positions on the selected slot, those
    /// of slot `from` where it shares them, made again each time it is refused
    /// for memory ([`StateError::Full`]) and idle slots gave their own up
    /// ([`Slot::room_from_idle`]), each once. The slot is reset after each
    /// refusal: part of the state may be on it.
    fn put_state<T>(
        &mut self,
        rows: usize,
        from: Option<usize>,
        mut put: impl FnMut(&mut dyn Engine) -> Result<T, StateError>,
    ) -> Result<T, StateError> {
        let ask = RoomAsk {
            slot: self.cur,
            rows,
            shares: from.is_some(),
        };
        let ran = [self.cur, from.unwrap_or(self.cur)];
        let mut emptied = Vec::new();
        loop {
            let full = match put(self.rows()?) {
                Err(e @ StateError::Full(_)) => e,
                r => return r,
            };
            // Before the reset: what the put took counts towards its rows.
            let gave = self.room_from_idle(ask, Want::Refused, &ran, &mut emptied)?;
            self.rows()?.reset()?;
            if !gave {
                return Err(full);
            }
        }
    }

    /// Ahead of a prompt's calls on the selected slot, or of its next part's,
    /// `rows` rows to the prompt's end: slots nothing runs on give their memory
    /// up where the prompt would otherwise read its cache from host memory and
    /// that costs more than moving what they hold ([`Slot::worth_of`]). The call
    /// runs either way. A step, a pass or a run of fixed ids asks nothing: it
    /// reads a few rows, which no conversation is worth moving for. Before the
    /// engine is asked where the part ends ([`Engine::prompt_part`]), which is
    /// the last it is asked ahead of the call. `emptied` holds the slots emptied
    /// for the prompt, each once over all its parts: a part takes the pages of
    /// its own rows, so a conversation that comes back between two of them takes
    /// again what it gave, and would leave ahead of every part after a turn.
    /// Returns the ms it took, the prompt cache's and not the prompt's.
    fn idle_first(&mut self, rows: usize, emptied: &mut Vec<usize>) -> Result<f64, EngineError> {
        let t = Instant::now();
        let slot = self.cur;
        let ask = RoomAsk {
            slot,
            rows,
            shares: false,
        };
        self.room_from_idle(ask, Want::HostReads, &[slot], emptied)?;
        Ok(ms_since(t))
    }

    /// Device memory for `ask`, a call of the slots `ran`, for what `want` says:
    /// slots nothing runs on are emptied for it ([`Slot::empty_for`]), one that
    /// holds no sequence first, then the one left longest ago; for a refused call
    /// only where together they cover it, and no more of them than that takes
    /// ([`Slot::enough_of`]). `emptied` holds those this call emptied already,
    /// which are not asked again: what makes a call again after each true ends.
    /// True once one gave; false with every slot as it was. The selection is as
    /// before.
    fn room_from_idle(
        &mut self,
        ask: RoomAsk,
        want: Want,
        ran: &[usize],
        emptied: &mut Vec<usize>,
    ) -> Result<bool, EngineError> {
        let Some(idle) = self.idle.take() else {
            return Ok(false);
        };
        let gave = self.empty_enough(idle.as_ref(), (ask, want), ran, emptied);
        self.idle = Some(idle);
        gave
    }

    fn empty_enough(
        &mut self,
        idle: &dyn IdleSlots,
        (ask, want): (RoomAsk, Want),
        ran: &[usize],
        emptied: &mut Vec<usize>,
    ) -> Result<bool, EngineError> {
        let (cur, selected) = (self.cur, self.selected);
        let mut free = idle.free();
        free.retain(|s| !ran.contains(s) && !emptied.contains(s));
        free.sort_by_key(|&s| !self.held_of(s).is_empty());
        // One that an action took since is left out and the choice made again.
        let (chosen, saves) = loop {
            let (chosen, saves) = match want {
                Want::Refused => (self.enough_of(ask, free.clone())?, None),
                Want::HostReads => self.worth_of(ask, free.clone())?,
            };
            let Some(gone) = chosen.iter().position(|&s| !idle.take(s)) else {
                break (chosen, saves);
            };
            for &slot in &chosen[..gone] {
                idle.give_back(slot, self.held_of(slot).len());
            }
            free.retain(|&s| s != chosen[gone]);
        };
        let mut gave: Result<bool, EngineError> = Ok(false);
        for slot in chosen {
            emptied.push(slot);
            gave = gave.and_then(|gave| Ok(self.empty_for(slot, ask.slot, saves)? || gave));
            idle.give_back(slot, self.held_of(slot).len());
        }
        let gave = gave?;
        self.select(cur)?;
        self.selected = selected;
        Ok(gave)
    }

    /// The slots of `free` to empty for `ask`: none where all of them do not
    /// cover it ([`Engine::idle_covers`]), else those left after each one the
    /// others cover it without is taken out, the last of `free` first.
    fn enough_of(&mut self, ask: RoomAsk, mut free: Vec<usize>) -> Result<Vec<usize>, EngineError> {
        if free.is_empty() || !self.engine.idle_covers(ask, &free)? {
            return Ok(Vec::new());
        }
        for i in (0..free.len()).rev() {
            let slot = free.remove(i);
            if !self.engine.idle_covers(ask, &free)? {
                free.insert(i, slot);
            }
        }
        Ok(free)
    }

    /// The slots of `free` to empty ahead of the prompt call `ask`, and the
    /// bytes it reads less from host memory for them ([`Engine::host_reads`]):
    /// of none, the first, the first two of `free` and so on, the set whose reads
    /// and what moving it costs ([`IDLE_BYTE`], [`LOST`]) are together the least,
    /// less each one, the last first, without which they are no more. None where
    /// the call reads nothing there. The engine is asked at most twice for each
    /// slot and once more.
    fn worth_of(
        &mut self,
        ask: RoomAsk,
        mut free: Vec<usize>,
    ) -> Result<(Vec<usize>, Option<u64>), EngineError> {
        if free.is_empty() {
            return Ok((free, None));
        }
        let now = self.engine.host_reads(ask, &[])?.reads;
        // What the call costs beside each set, in bytes read, and what it reads;
        // and the bytes each slot's conversation holds.
        let (mut least, mut reads, mut n) = (now, now, 0);
        let mut held = Vec::new();
        for i in 1..=free.len() {
            if now == 0 {
                break;
            }
            let of = self.engine.host_reads(ask, &free[..i])?;
            held.push(of.held.saturating_sub(held.iter().sum()));
            let cost = of.reads.saturating_add(self.moving(&free[..i], &held));
            if cost < least {
                (least, reads, n) = (cost, of.reads, i);
            }
        }
        free.truncate(n);
        held.truncate(n);
        for i in (0..n).rev() {
            let (slot, bytes) = (free.remove(i), held.remove(i));
            let of = self.engine.host_reads(ask, &free)?;
            let cost = of.reads.saturating_add(self.moving(&free, &held));
            if cost <= least {
                (least, reads) = (cost, of.reads);
            } else {
                free.insert(i, slot);
                held.insert(i, bytes);
            }
        }
        Ok((free, Some(now.saturating_sub(reads))))
    }

    /// What moving the conversations of `slots`, `held` bytes each, costs, as
    /// bytes read ([`IDLE_BYTE`]). One the prompt cache has no room for beside
    /// those before it and the pinned states ([`PromptCache::admission`]) is
    /// lost whole ([`LOST`]), one it does not save past what it holds of it
    /// already ([`Slot::unsaved`]).
    fn moving(&self, slots: &[usize], held: &[u64]) -> u64 {
        let (mut kept, mut cost) = (0u64, 0u64);
        for (&slot, &bytes) in slots.iter().zip(held) {
            let all = kept.saturating_add(bytes);
            let lost = if self.cache.admission(0, all).is_some() {
                bytes
            } else {
                kept = all;
                let n = self.held_of(slot).len().max(1);
                bytes / n as u64 * self.unsaved(slot) as u64
            };
            let counts = bytes.saturating_add(lost.saturating_mul(LOST - 1));
            cost = cost.saturating_add(counts.saturating_mul(IDLE_BYTE));
        }
        cost
    }

    /// `slot`, on which nothing runs, emptied so that its device memory is
    /// slot `to`'s to take, which was refused memory (`saves` `None`) or whose
    /// prompt then reads `saves` bytes less from host memory: its sequence goes
    /// into the prompt cache as it does ahead of a request that replaces it
    /// ([`Slot::save_replaced`]), then the slot is reset, which gives back all it
    /// holds past the engine's reserve ([`Engine::yield_room`]). False when that
    /// is nothing: the slot keeps its sequence.
    pub(crate) fn empty_for(
        &mut self,
        slot: usize,
        to: usize,
        saves: Option<u64>,
    ) -> Result<bool, EngineError> {
        self.select(slot)?;
        let bytes = self.engine.yield_room()?;
        if bytes == 0 {
            return Ok(false);
        }
        let sealed = self.sealed[slot].take();
        let told = std::mem::take(&mut self.told[slot]);
        self.settle(slot)?;
        self.refresh()?;
        self.save_replaced(None, sealed.as_ref(), told)?;
        let positions = self.erase()?;
        self.engine.note(&CacheNote::Room {
            slot,
            positions,
            bytes,
            to,
            saves,
        });
        Ok(true)
    }

    /// The rows of a round's call that the engine refused for one slot's
    /// memory ([`CallError::Full`]) hold what they held before it: nothing of
    /// them ran.
    fn unran(&mut self, ran: &[usize], held: Vec<Held>, e: &CallError) {
        if matches!(e, CallError::Full(_)) {
            for (&slot, h) in ran.iter().zip(held) {
                *self.held_mut(slot) = h;
            }
        }
    }

    /// One step of several slots ([`Engine::step_slots`]) that books what
    /// each fed. While the call is in flight the rows' ids are empty, so a
    /// failed call leaves no claim about their caches; one refused for a
    /// slot's memory ran nothing and puts them back ([`CallError::Full`]), so
    /// the other rows can be sent again. A row the engine
    /// answers with no id of the vocabulary (its `next` left as it was) is the
    /// engine's error.
    pub(crate) fn step_slots(&mut self, rows: &mut [SlotRow<'_>]) -> Result<(), CallError> {
        let held: Vec<Held> = rows
            .iter()
            .map(|r| std::mem::take(self.held_mut(r.slot)))
            .collect();
        self.selected = None;
        for r in rows.iter_mut() {
            r.next = u32::MAX;
        }
        let ran: Vec<usize> = rows.iter().map(|r| r.slot).collect();
        if let Err(e) = self.call(&ran, 1, false, |engine| engine.step_slots(rows)) {
            self.unran(&ran, held, &e);
            return Err(e);
        }
        let n_vocab = self.vocab.n_vocab();
        if let Some(r) = rows.iter().find(|r| r.next as usize >= n_vocab) {
            return Err(EngineError(format!(
                "a step of {} slots answered slot {} with id {}, past the vocabulary's {n_vocab}",
                rows.len(),
                r.slot,
                r.next
            ))
            .into());
        }
        for (r, h) in rows.iter().zip(held) {
            let held = self.held_mut(r.slot);
            *held = h;
            held.ids.push(r.last);
        }
        Ok(())
    }

    /// One drafted pass of several slots ([`Engine::advance_slots`]) that
    /// books what each fed: `last` and every kept token but the last. While
    /// the call is in flight the rows' ids are empty, so a failed call leaves
    /// no claim about their caches; one refused for a slot's memory puts them
    /// back, as [`Slot::step_slots`] does. A row whose pass kept no token, more than
    /// the engine's rows, or other than one more than its draft's accepted
    /// ids, or a sampled row whose sampler did not come back, is the engine's
    /// error.
    pub(crate) fn advance_slots(&mut self, rows: &mut [SlotPass<'_>]) -> Result<(), CallError> {
        let held: Vec<Held> = rows
            .iter()
            .map(|r| std::mem::take(self.held_mut(r.slot)))
            .collect();
        self.selected = None;
        for r in rows.iter_mut() {
            r.out.clear();
        }
        let ran: Vec<usize> = rows.iter().map(|r| r.slot).collect();
        let window = self.engine.advance_rows();
        if let Err(e) = self.call(&ran, window, true, |engine| engine.advance_slots(rows)) {
            self.unran(&ran, held, &e);
            return Err(e);
        }
        let rows_n = self.engine.advance_rows();
        for r in rows.iter() {
            if r.draw.as_ref().is_some_and(|d| d.sampler.is_none()) {
                return Err(EngineError(format!(
                    "slot {}: a sampled pass kept the request's sampler",
                    r.slot
                ))
                .into());
            }
            if r.out.is_empty()
                || r.out.len() > rows_n
                || r.out.len() != r.drafted.accepted + 1
                || r.drafted.accepted > r.drafted.proposed
            {
                return Err(EngineError(format!(
                    "slot {}: a pass of at most {rows_n} rows kept {} tokens, its draft {} of {} \
                     proposed ids",
                    r.slot,
                    r.out.len(),
                    r.drafted.accepted,
                    r.drafted.proposed
                ))
                .into());
            }
        }
        for (r, h) in rows.iter().zip(held) {
            let held = self.held_mut(r.slot);
            *held = h;
            held.ids.push(r.last);
            held.ids.extend_from_slice(&r.out[..r.out.len() - 1]);
        }
        Ok(())
    }

    /// Brings the cache to the longest prefix of `req` it can keep, leaving at
    /// least the last id for `next`, and returns that length. `want` false
    /// (`cache_prompt: false`) always resets. While an engine call is in flight
    /// `held` is empty, so a failed call leaves no claim about the cache.
    ///
    /// The prefix is the longest the slot and the request share as sequences
    /// ([`common_prefix`]): the same ids and, inside the shared part, the same
    /// images, and it never ends inside an image span.
    ///
    /// With the prompt cache on: a cached state that keeps more of `req` than
    /// the slot replaces the slot's state; the slot's state goes into the
    /// cache first whenever it is replaced, or the request cuts it and does
    /// not carry the slot's last prompt whole. On a server of one slot the
    /// cut saves only when it keeps less than half of the slot, llama-server's
    /// rule (`f_keep < 0.5`); on one of several, the request sat on this slot
    /// for the prefix it shares where another slot may have been free, so any
    /// cut saves and the choice costs the slot's conversation nothing. The
    /// last-prompt condition is ours: a request that carries the last prompt
    /// whole drops only that prompt's reply, which a client that renders the
    /// reply again (a template that leaves the reasoning out) never sends
    /// back; the price is that a regenerated reply's old state is not kept. A
    /// prefix the engine keeps less of than the request shares is noted with
    /// the engine's reason.
    ///
    /// Another slot whose cache the engine can put more of `req` from than the
    /// slot keeps ([`Engine::share_keepable`]) replaces the slot's state the
    /// same way, its prefix taken on the device ([`Engine::share_prefix`]);
    /// a cached state wins only by keeping more. The slot's state is saved
    /// first as for a cached state, and the share is noted.
    ///
    /// A slot handed its parked state back ([`Slot::hand_back`]) holds it off
    /// the engine: the cache takes that state as it is where the rule saves
    /// it, and the engine takes it back only when the request keeps some of
    /// it. One the request keeps none of leaves the slot holding nothing, so
    /// no prefix it shared is noted.
    fn reuse(&mut self, req: &Held, want: bool, key: Option<&str>) -> Result<usize, EngineError> {
        self.refused = None;
        self.refused_why = None;
        self.gaps[self.cur].arrived((self.clock)());
        let away = self.away.take();
        let sealed = self.sealed[self.cur].take();
        let told = std::mem::take(&mut self.told[self.cur]);
        // The slot's own state copy lands before its rows are cut, reset or
        // replaced, or as much of it as reads what the request writes; the
        // copies of the other slots that have landed leave the cache free to
        // evict them.
        let stays = self.stays(req, want, away.as_ref());
        self.settle_to(self.cur, stays)?;
        self.refresh()?;
        // A state past its time to live is never served, whatever woke the
        // thread: the pick below reads only states still inside it.
        self.drop_expired(Instant::now());
        let (mut common, mut ask, mut k) = self.keep_of(req, want, away.as_ref());
        let lent = if want { self.share_pick(req, k) } else { None };
        // The pick is taken out before the slot's state is saved: making room
        // for that state may evict it, and the pick then lives on in `picked`.
        let picked = if want && self.cache.enabled() {
            self.cache
                .best(req, lent.map_or(k, |l| l.kept))
                .map(|p| (p.kept, self.cache.take_for(p, key)))
        } else {
            None
        };
        let last = self.prompts[self.cur];
        let continues = last > 0 && common >= last;
        self.goes_on[self.cur] = continues;
        let saves_cut = if self.parked.len() > 1 {
            k < self.held.len()
        } else {
            2 * k < self.held.len()
        };
        if picked.is_some() || lent.is_some() || (saves_cut && !continues) {
            self.save_replaced(away.as_ref(), sealed.as_ref(), told)?;
        }
        // Any prior state on this slot has now been saved under its old owner;
        // from here the slot belongs to the incoming request.
        self.slot_keys[self.cur] = key.map(str::to_owned);
        self.pending_release[self.cur] = None;
        if let Some((want_kept, taken)) = picked {
            let slot_kept = k;
            if let Some(l) = self.load(taken, want_kept)? {
                (common, ask, k) = self.keep_of(req, want, None);
                self.engine.note(&CacheNote::Load {
                    positions: l.positions,
                    common,
                    kept: k,
                    slot_kept,
                    bytes: l.bytes,
                    ms: l.ms,
                    resumed: l.resumed,
                    waited_ms: l.waited_ms,
                });
            } else {
                (common, ask, k) = (0, 0, 0);
            }
        } else if let Some(l) = lent {
            let slot_kept = k;
            if let Some((shared, ms)) = self.share(l.from, l.kept)? {
                (common, ask, k) = self.keep_of(req, want, None);
                self.engine.note(&CacheNote::Share {
                    from: l.from,
                    common: l.common,
                    kept: k,
                    slot_kept,
                    mapped_bytes: shared.mapped_bytes,
                    copied_bytes: shared.copied_bytes,
                    ms,
                });
            } else {
                (common, ask, k) = (0, 0, 0);
            }
        } else if let Some(state) = away
            && (k == 0 || !self.put_back(&state)?)
        {
            self.held = Held::default();
            (common, ask, k) = (0, 0, 0);
        }
        if k < ask {
            self.engine.note(&CacheNote::Reuse {
                common,
                ask,
                kept: k,
                held: self.held.len(),
                past: self.engine.keep_past(ask),
                reason: self.engine.keep_limit(ask),
            });
        }
        let held = std::mem::take(&mut self.held);
        if k == 0 {
            self.rows()?.reset()?;
        } else if k < held.len() {
            self.rows_past(k)?.cut(k)?;
        }
        self.held = held;
        self.held.truncate(k);
        self.shares[self.cur].common = common;
        Ok(k)
    }

    /// How many of the selected slot's first positions a request for `req`
    /// leaves as they are while the slot's copy runs: what it keeps of them,
    /// and 0 when its cache comes from elsewhere (a cached state, another
    /// slot, the state handed back in `away`) or no copy runs.
    fn stays(&self, req: &Held, want: bool, away: Option<&Arc<dyn Saved>>) -> usize {
        if self.saving[self.cur].is_none() || away.is_some() || !want {
            return 0;
        }
        let (_, _, k) = self.keep_of(req, want, None);
        let elsewhere = self.share_pick(req, k).is_some()
            || (self.cache.enabled() && self.cache.best(req, k).is_some());
        if elsewhere { 0 } else { k }
    }

    /// The other slot whose cache holds the most of `req` the engine can
    /// put on the selected slot ([`Engine::share_keepable`]), never ending
    /// inside an image span, if that keeps more than `floor`; of equals, the
    /// lowest slot.
    fn share_pick(&self, req: &Held, floor: usize) -> Option<Lend> {
        let last = req.len().checked_sub(1)?;
        let mut best: Option<Lend> = None;
        for (from, held) in self.parked.iter().enumerate() {
            let bar = best.map_or(floor, |b| b.kept);
            let common = common_prefix(held, req);
            if from == self.cur || common.min(last) <= bar {
                continue;
            }
            let kept = keep_whole_spans(req, common.min(last), |n| {
                self.engine.share_keepable(from, n)
            });
            if kept > bar {
                best = Some(Lend { from, common, kept });
            }
        }
        best
    }

    /// The first `n` positions slot `from` holds onto the selected slot
    /// ([`Engine::share_prefix`]), the slot then holding them as `from`
    /// does; returns what the engine took and the call's wall time in ms. A
    /// share the engine refuses resets the slot, which then holds nothing
    /// (`None`), noted; an engine failure is the request's error.
    fn share(&mut self, from: usize, n: usize) -> Result<Option<(SharedPrefix, f64)>, EngineError> {
        self.held = Held::default();
        let t = Instant::now();
        match self.put_state(n, Some(from), |engine| engine.share_prefix(from, n)) {
            Ok(shared) => {
                if shared.positions == 0 || shared.positions > n {
                    return Err(EngineError(format!(
                        "the engine took {} positions of a share of {n} from slot {from}",
                        shared.positions
                    )));
                }
                let mut held = self.parked[from].clone();
                held.truncate(shared.positions);
                self.prompts[self.cur] = held.ids.len();
                self.held = held;
                Ok(Some((shared, ms_since(t))))
            }
            Err(StateError::Engine(e)) => Err(e),
            Err(e) => {
                self.rows()?.reset()?;
                self.engine.note(&CacheNote::Skip {
                    positions: n,
                    why: format!("the engine refused to share slot {from}'s prefix: {e}"),
                });
                Ok(None)
            }
        }
    }

    /// The engine, for a call that cuts, resets or replaces the selected
    /// slot's rows. Refused by name ([`SaveInFlight`]) while that slot's state
    /// is still being copied: every caller waits for the copy first
    /// ([`Slot::settle`]), so this stands between a missed wait and a copy
    /// that reads rows another call has already rewritten.
    fn rows(&mut self) -> Result<&mut dyn Engine, EngineError> {
        self.rows_past(0)
    }

    /// [`Slot::rows`] for a call that leaves the slot's first `n` positions as
    /// they are: under a copy whose front has landed for them too.
    pub(crate) fn rows_past(&mut self, n: usize) -> Result<&mut dyn Engine, EngineError> {
        if !self.off
            && let Some(s) = &self.saving[self.cur]
            && !s.left.is_some_and(|from| n >= from)
        {
            return Err(SaveInFlight { slot: self.cur }.into());
        }
        self.sealed[self.cur] = None;
        self.told[self.cur] = false;
        Ok(self.engine.as_mut())
    }

    /// The positions `req` shares with the slot, the most of them a request
    /// may keep (all but its last), and what the engine keeps of those: what
    /// it would keep of `away`, the slot's state off the engine, when given,
    /// never ending inside an image span ([`keep_whole_spans`]).
    fn keep_of(
        &self,
        req: &Held,
        want: bool,
        away: Option<&Arc<dyn Saved>>,
    ) -> (usize, usize, usize) {
        let common = if want {
            common_prefix(&self.held, req)
        } else {
            0
        };
        let ask = common.min(req.len() - 1);
        let kept = keep_whole_spans(req, ask, |n| {
            away.map_or_else(|| self.engine.keepable(n), |s| s.keepable(n))
        });
        (common, ask, kept)
    }

    /// The selected slot's state into the prompt cache ahead of what replaces
    /// it on the slot ([`Slot::save_held`]): nothing for a cache that is off, a
    /// slot that holds nothing, or a state its seal put there (`sealed`).
    fn save_replaced(
        &mut self,
        away: Option<&Arc<dyn Saved>>,
        sealed: Option<&Weak<dyn Saved>>,
        told: bool,
    ) -> Result<(), EngineError> {
        if !self.cache.enabled()
            || self.held.is_empty()
            || sealed.is_some_and(|s| self.cache.contains(s, &self.held))
        {
            return Ok(());
        }
        self.save_held(away, told)
    }

    /// The slot's state into the prompt cache, unless a cached state already
    /// keeps all of it: `away`, the slot's state off the engine, as it is,
    /// else the engine's snapshot. A snapshot the engine refuses is noted and
    /// not kept; an engine failure is the request's error.
    ///
    /// A snapshot the request would wait for whole is the one the tail rule
    /// may skip ([`cachetail`]); `away` is kept as it is, a skip would avoid
    /// no copy. `told`: the state was judged a skip, and counted, at its seal.
    fn save_held(&mut self, away: Option<&Arc<dyn Saved>>, told: bool) -> Result<(), EngineError> {
        if self.cache.covers(&self.held) {
            return Ok(());
        }
        if away.is_none() && self.tail_skips(self.cur, "save_held", None, told)? {
            return Ok(());
        }
        if told {
            // The seal's verdict did not stand: the state is copied after all.
            self.skipped = self.skipped.saturating_sub(1);
        }
        if away.is_none() && !self.snapshot_fits()? {
            return Ok(());
        }
        let t = Instant::now();
        let (state, copied) = if let Some(s) = away {
            (Arc::clone(s), false)
        } else {
            match self.engine.snapshot() {
                Ok(s) => {
                    self.rate.landed(s.n_bytes(), ms_since(t));
                    (s, true)
                }
                Err(StateError::Engine(e)) => return Err(e),
                Err(e) => {
                    self.engine.note(&CacheNote::Skip {
                        positions: self.held.len(),
                        why: format!("the engine took no snapshot: {e}"),
                    });
                    return Ok(());
                }
            }
        };
        self.keep(self.cur, state, copied, None, t);
        Ok(())
    }

    /// `state`, `slot`'s state of what it holds, which the slots that take
    /// the engine in turns let go of, into the prompt cache as a save puts
    /// it there ([`Slot::reuse`]), unless a cached state already keeps all of
    /// it; the slot drops it after. `copied`: a snapshot was taken for it,
    /// not a parked state handed over as it is. The tail rule is not asked
    /// here: the copy is made, and a skip would only lose rows.
    pub(crate) fn offer(&mut self, slot: usize, state: Arc<dyn Saved>, copied: bool) {
        if self.cache.enabled() && !self.cache.covers(self.held_of(slot)) {
            if std::mem::take(&mut self.told[slot]) {
                // The seal's verdict did not stand: the state is kept after all.
                self.skipped = self.skipped.saturating_sub(1);
            }
            self.keep(slot, state, copied, None, Instant::now());
        }
    }

    /// What the state `slot` holds loses by not being copied, when the tail
    /// rule looks at it: the bound is on, the state is at least
    /// [`cachetail::FLOOR`] positions, and the cache holds a state that
    /// restores all of it but `rows` ([`PromptCache::lost_tail`]). Without
    /// such a state there is nothing to skip for, whatever the bound.
    fn tail_lost(&self, slot: usize) -> Option<Lost> {
        let held = self.held_of(slot);
        if !cachetail::applies(self.tail, held.len()) {
            return None;
        }
        let lost = self.cache.lost_tail(held);
        lost.cover_bytes().map(|_| lost)
    }

    /// The tail rule's question about the state `slot` holds, and what the
    /// cache loses of it ([`Slot::tail_lost`]); `None` where it is not asked or
    /// a term of the trade is unknown, and the state is copied. `gap_ms` is the
    /// arrival predicted after a copy that would run off the request path,
    /// `None` for a copy the request would wait for whole. The copy's size is
    /// the engine's snapshot, else the state that covers the rest, near enough;
    /// its time that size at the last copy's rate, which is [`cachetail::STALE`]
    /// skips old at most, or for a copy off the request path what the next
    /// request waits for of it ([`cachetail::Rate::wait_ms`]); the read of the
    /// rows lost is their number at the prompt rate.
    ///
    /// A slot whose request started from a named cache and did not ask to keep
    /// its end ([`Slot::set_from_named`]) is asked about on its origin alone
    /// ([`cachetail::Ask::from_named`]): no term of the trade is read, so the
    /// bound, the floor, the rates and the arrivals are not needed, only a
    /// cache state that restores the rest.
    fn tail_ask(
        &self,
        slot: usize,
        gap_ms: Option<f64>,
    ) -> Result<Option<(cachetail::Ask, Lost)>, EngineError> {
        if self.from_named[slot] {
            let held = self.held_of(slot);
            let lost = self.cache.lost_tail(held);
            if lost.cover_bytes().is_none() {
                return Ok(None);
            }
            let ask = cachetail::Ask {
                tail: self.tail,
                held: held.len(),
                rows: lost.rows,
                media: lost.media,
                wait: None,
                from_named: true,
            };
            return Ok(Some((ask, lost)));
        }
        let Some(ms_per_row) = self.prompt.ms_per_row() else {
            return Ok(None);
        };
        let Some(lost) = self.tail_lost(slot) else {
            return Ok(None);
        };
        let bytes = match self.engine.snapshot_size() {
            Ok(Some(bytes)) => Some(bytes),
            Ok(None) => lost.cover_bytes(),
            Err(StateError::Engine(e)) => return Err(e),
            Err(_) => None,
        };
        let wait_ms = |bytes| match gap_ms {
            Some(_) => self.rate.wait_ms(bytes, self.goes_on[slot]),
            None => self.rate.estimate_ms(bytes),
        };
        let Some(copy_est_ms) = bytes.and_then(wait_ms) else {
            return Ok(None);
        };
        let ask = cachetail::Ask {
            tail: self.tail,
            held: self.held_of(slot).len(),
            rows: lost.rows,
            media: lost.media,
            wait: Some(cachetail::Wait {
                gap_ms,
                copy_est_ms,
                reread_ms: lost.rows as f64 * ms_per_row,
            }),
            from_named: false,
        };
        Ok(Some((ask, lost)))
    }

    /// The rows of what `slot` holds that emptying it loses because its request
    /// started from a named cache and did not ask to keep its end: the state is
    /// not copied then ([`Slot::tail_ask`]), however many they are. 0 for any
    /// other: a state the trade skips costs less to read again than to copy.
    fn unsaved(&self, slot: usize) -> usize {
        let held = self.held_of(slot);
        if !self.from_named[slot] || self.cache.covers(held) {
            return 0;
        }
        let lost = self.cache.lost_tail(held);
        lost.cover_bytes().map_or(0, |_| lost.rows)
    }

    /// Whether the state `slot` holds is not copied under the tail rule, `at`
    /// being where it would be ([`Slot::tail_ask`]). A skip is
    /// [counted](Slot::tail_skipped) and noted once: `told`, the state was
    /// judged so already.
    fn tail_skips(
        &mut self,
        slot: usize,
        at: &'static str,
        gap_ms: Option<f64>,
        told: bool,
    ) -> Result<bool, EngineError> {
        let Some((ask, lost)) = self.tail_ask(slot, gap_ms)? else {
            return Ok(false);
        };
        if !cachetail::skips(&ask) {
            return Ok(false);
        }
        if !told {
            self.tail_skipped(slot, at, &lost, &ask);
        }
        Ok(true)
    }

    /// [`Slot::tail_skips`] for a copy that would run off the request path
    /// ([`Slot::seal`]): the next request is predicted `gap_ms` after the end
    /// (the slot's arrivals' median, 0 with a request queued), so it waits for
    /// what the copy has left. With no history of arrivals the state is copied
    /// as it always was, unless its request started from a named cache, which
    /// needs no arrival to be predicted ([`Slot::tail_ask`]).
    fn tail_skips_seal(&mut self, slot: usize) -> Result<bool, EngineError> {
        let gap_ms = self.gaps[slot].predicted_ms(self.queued);
        if gap_ms.is_none() && !self.from_named[slot] {
            return Ok(false);
        }
        self.tail_skips(slot, "seal", gap_ms, false)
    }

    /// A state of `slot` the tail rule did not copy: the state that covers
    /// the rest is made the most recent, its idle time begun again
    /// ([`PromptCache::touch`]), so a prefix a bulk job keeps in use never
    /// ages under the byte budget or `--cache-ttl` for want of a copy; the
    /// skip is counted, ages the copy rate, is marked for the slot's next
    /// request and noted, as the trade's skip or as a named cache's
    /// (`ask.from_named`).
    fn tail_skipped(&mut self, slot: usize, at: &'static str, lost: &Lost, ask: &cachetail::Ask) {
        let key = self.slot_keys[slot].as_deref();
        self.cache.touch_for(lost, Instant::now(), key);
        self.skipped += 1;
        self.rate.skipped();
        self.told[slot] = true;
        let positions = self.held_of(slot).len();
        let note = if ask.from_named {
            CacheNote::named_skip(positions, lost.rows, at)
        } else {
            let wait = ask.wait.expect("a state the trade skips has its wait");
            CacheNote::tail_skip(positions, lost.rows, self.tail, at, wait)
        };
        self.engine.note(&note);
    }

    /// `state` of what `slot` holds into the prompt cache, timed from `t`;
    /// `fallback` names the pool that had no room for it off the request path
    /// ([`CacheNote::Save`]). A state of other than those positions is noted
    /// and not kept.
    fn keep(
        &mut self,
        slot: usize,
        state: Arc<dyn Saved>,
        copied: bool,
        fallback: Option<&'static str>,
        t: Instant,
    ) {
        let key = self.slot_keys[slot].clone();
        self.keep_with_key(slot, state, copied, fallback, t, key.as_deref());
    }

    fn keep_with_key(
        &mut self,
        slot: usize,
        state: Arc<dyn Saved>,
        copied: bool,
        fallback: Option<&'static str>,
        t: Instant,
        key: Option<&str>,
    ) {
        let held = self.held_of(slot).clone();
        let positions = held.ids.len();
        if state.n_tokens() != positions {
            self.engine.note(&CacheNote::Skip {
                positions,
                why: format!(
                    "the state holds {} positions, slot {slot} holds {positions}",
                    state.n_tokens()
                ),
            });
            return;
        }
        let notes = match fallback {
            Some(fallback) => {
                self.cache
                    .insert_fallback_keyed(held, state, ms_since(t), fallback, key)
            }
            None => self
                .cache
                .insert_keyed(held, state, ms_since(t), copied, key),
        };
        for note in notes {
            self.engine.note(&note);
        }
    }

    /// The request on `slot` ended and the slot holds its state: an engine
    /// that copies on a stream of its own ([`Engine::snapshots_async`]) is
    /// asked for the state now ([`Engine::snapshot_begin`]), which goes into
    /// the cache as a copy still running, so the next request that cuts the
    /// slot finds it saved instead of taking a snapshot on its own path. The
    /// cost here is the call that begins the copy. A pool with no room for it
    /// ([`StateError::NoRoom`]) gives up its landed states, oldest first and
    /// never one whose copy still runs, and is asked again after each, since
    /// the room one state gives back may lie apart from the rest that is
    /// free; only when no landed state is left is the state snapshotted on
    /// this path, `fallback` in the `Save` naming the pool `full` or
    /// `fragmented`. A state that passes the whole pool gives up nothing.
    /// Nothing happens for an engine that copies on the request path, a cache
    /// that is off, a slot that holds nothing or a state a cached one already
    /// keeps all of, nor for a long state the cache restores all but a short
    /// tail of when the wait the copy would cost the next request is worth
    /// more than reading the tail again ([`cachetail`]; the state that covers
    /// the rest is made the most recent, and the skip is noted and counted).
    pub(crate) fn seal(&mut self, slot: usize) -> Result<(), EngineError> {
        if !self.cache.enabled() || !self.engine.snapshots_async() {
            return Ok(());
        }
        self.select(slot)?;
        self.gaps[slot].ended((self.clock)());
        self.refresh()?;
        if self.held.is_empty() || self.cache.covers(&self.held) || self.tail_skips_seal(slot)? {
            return Ok(());
        }
        self.settle_whole(slot)?;
        if !self.snapshot_fits()? {
            return Ok(());
        }
        let t = Instant::now();
        let mut begun = self.engine.snapshot_begin();
        while let Err(StateError::NoRoom { need, held, .. }) = &begun
            && need <= held
            && self.evict_for_room()
        {
            begun = self.engine.snapshot_begin();
        }
        match begun {
            Ok(p) => self.keep_pending(slot, p, ms_since(t)),
            Err(StateError::Engine(e)) => Err(e),
            Err(e) => self.keep_on_path(slot, &e),
        }
    }

    /// The oldest landed state leaves the cache for the engine's staging
    /// room, noted. False when every cached state's copy still runs, or the
    /// cache holds none.
    fn evict_for_room(&mut self) -> bool {
        match self.cache.evict_oldest_landed() {
            Some(note) => {
                self.engine.note(&note);
                true
            }
            None => false,
        }
    }

    fn snapshot_fits(&self) -> Result<bool, EngineError> {
        let note = match self.engine.snapshot_size() {
            Ok(Some(bytes)) => self.cache.admission(self.held.len(), bytes),
            Ok(None) => self.cache.pinned_full(self.held.len()),
            Err(StateError::Engine(e)) => return Err(e),
            Err(e) => Some(CacheNote::Skip {
                positions: self.held.len(),
                why: format!("the engine could not size its snapshot: {e}"),
            }),
        };
        if let Some(note) = note {
            self.engine.note(&note);
            return Ok(false);
        }
        Ok(true)
    }

    /// `slot`'s state taken on this path, the engine having begun no copy of
    /// it for `why`: [`StateError::NoRoom`] keeps it with the pool's state
    /// named, any other refusal is noted and keeps nothing.
    fn keep_on_path(&mut self, slot: usize, why: &StateError) -> Result<(), EngineError> {
        let Some(fallback) = why.fallback() else {
            self.engine.note(&CacheNote::Skip {
                positions: self.held.len(),
                why: format!("the engine took no snapshot: {why}"),
            });
            return Ok(());
        };
        let t = Instant::now();
        match self.engine.snapshot() {
            Ok(state) => {
                self.rate.landed(state.n_bytes(), ms_since(t));
                let sealed = Arc::downgrade(&state);
                self.keep(slot, state, true, Some(fallback), t);
                if self.cache.contains(&sealed, self.held_of(slot)) {
                    self.sealed[slot] = Some(sealed);
                }
                Ok(())
            }
            Err(StateError::Engine(e)) => Err(e),
            Err(e) => {
                self.engine.note(&CacheNote::Skip {
                    positions: self.held.len(),
                    why: format!("the engine took no snapshot: {e}"),
                });
                Ok(())
            }
        }
    }

    /// `pending`, `slot`'s state of what it holds with its copy running,
    /// into the cache; the slot's rows are held still until it lands. A state
    /// of other than the slot's positions, or one the cache refuses, waits
    /// for its copy and is dropped.
    fn keep_pending(&mut self, slot: usize, pending: Pending, ms: f64) -> Result<(), EngineError> {
        let held = self.held_of(slot).clone();
        let positions = held.ids.len();
        if pending.state().n_tokens() != positions {
            self.engine.note(&CacheNote::Skip {
                positions,
                why: format!(
                    "the state holds {} positions, slot {slot} holds {positions}",
                    pending.state().n_tokens()
                ),
            });
            return self.discard(&pending);
        }
        let key = self.slot_keys[slot].clone();
        let notes = self
            .cache
            .insert_pending_keyed(held, pending.clone(), ms, key.as_deref());
        let kept = matches!(notes.last(), Some(CacheNote::Save { .. }));
        for note in notes {
            self.engine.note(&note);
        }
        if kept {
            self.sealed[slot] = Some(Arc::downgrade(pending.state()));
            self.saving[slot] = Some(Saving::new(pending));
            Ok(())
        } else {
            self.discard(&pending)
        }
    }

    /// A copy nobody will read: waited for, so that the staging it fills is
    /// free when the state drops.
    fn discard(&mut self, pending: &Pending) -> Result<(), EngineError> {
        match self.engine.snapshot_wait(pending) {
            Ok(_)
            | Err(
                StateError::Format(_)
                | StateError::Full(_)
                | StateError::Io(_)
                | StateError::Unsupported(_)
                | StateError::NoRoom { .. },
            ) => Ok(()),
            Err(StateError::Engine(e)) => Err(e),
        }
    }

    /// Nothing of `slot`'s rows is read by its state copy any more: any call
    /// may cut, reset or replace them. Nothing when no copy runs.
    fn settle(&mut self, slot: usize) -> Result<(), EngineError> {
        self.settle_to(slot, 0)
    }

    /// `slot`'s state copy landed, all of it, waited for if it still runs: a
    /// slot has one at a time. What the request path waited is in the note.
    fn settle_whole(&mut self, slot: usize) -> Result<(), EngineError> {
        if let Some(copy) = self.saving[slot].as_ref().map(|s| s.copy.clone()) {
            self.land(&copy)?;
        }
        Ok(())
    }

    /// `slot`'s state copy as far as a call that leaves the slot's first `n`
    /// positions as they are needs it: a front, when the copy has one for
    /// them ([`Pending::front`]), else all of it. A copy whose front landed
    /// stays the slot's until all of it has: a later call that keeps less
    /// waits for more of it.
    fn settle_to(&mut self, slot: usize, n: usize) -> Result<(), EngineError> {
        let Some(s) = &self.saving[slot] else {
            return Ok(());
        };
        if s.left.is_some_and(|from| n >= from) {
            return Ok(());
        }
        let copy = s.copy.clone();
        if let Some((from, front)) = copy.front(n) {
            let t = Instant::now();
            let landed = match self.engine.snapshot_poll(&front) {
                Ok(None) => self.engine.snapshot_wait(&front).map(Some),
                r => r,
            };
            match landed {
                Ok(_) => {
                    if let Some(s) = self.saving[slot].as_mut() {
                        s.left = Some(from);
                        s.waited_ms += ms_since(t);
                    }
                    return Ok(());
                }
                Err(StateError::Engine(e)) => return Err(e),
                // The state's own failure, which the whole copy tells below.
                Err(_) => {}
            }
        }
        self.land(&copy)?;
        Ok(())
    }

    /// The copies that have landed, settled and noted, none waited for: the
    /// cached states', and a slot's whose state the cache does not hold (one a
    /// cache file was written from), which gives its staging back here.
    fn refresh(&mut self) -> Result<(), EngineError> {
        let mut running = self.cache.in_flight();
        for s in self.saving.iter().flatten() {
            if !running.iter().any(|p| p.is(&s.copy)) {
                running.push(s.copy.clone());
            }
        }
        for p in running {
            match self.engine.snapshot_poll(&p) {
                Ok(Some(landed)) => self.landed(&p, landed, 0.0),
                Ok(None) => {}
                Err(StateError::Engine(e)) => return Err(e),
                Err(e) => self.lose(&p, &e),
            }
        }
        Ok(())
    }

    /// `p`'s copy landed: waited for when it still runs. Returns the ms the
    /// request path waited, or `None` when the copy failed in a way that is
    /// the state's alone (it leaves the cache; an engine failure is the
    /// request's error).
    fn land(&mut self, p: &Pending) -> Result<Option<f64>, EngineError> {
        let t = Instant::now();
        let (landed, waited_ms) = match self.engine.snapshot_poll(p) {
            Ok(Some(landed)) => (landed, 0.0),
            Ok(None) => match self.engine.snapshot_wait(p) {
                Ok(landed) => (landed, ms_since(t)),
                Err(StateError::Engine(e)) => return Err(e),
                Err(e) => {
                    self.lose(p, &e);
                    return Ok(None);
                }
            },
            Err(StateError::Engine(e)) => return Err(e),
            Err(e) => {
                self.lose(p, &e);
                return Ok(None);
            }
        };
        self.landed(p, landed, waited_ms);
        Ok(Some(waited_ms))
    }

    /// `p` runs no more: the slot it was the copy of has none. Returns the ms
    /// requests waited for its fronts.
    fn unsave(&mut self, p: &Pending) -> f64 {
        let mut waited_ms = 0.0;
        for s in &mut self.saving {
            if let Some(q) = s.take_if(|q| q.copy.is(p)) {
                waited_ms += q.waited_ms;
            }
        }
        waited_ms
    }

    /// `p`'s copy landed with `landed`, the request path having waited
    /// `waited_ms` for it here, to which what requests waited for its fronts
    /// is added: its entry may leave the cache from here on.
    fn landed(&mut self, p: &Pending, landed: Landed, waited_ms: f64) {
        let waited_ms = waited_ms + self.unsave(p);
        self.rate.landed_beside(p.state().n_bytes(), &landed);
        if self.cache.settle(p) {
            self.engine.note(&CacheNote::Landed {
                positions: p.state().n_tokens(),
                bytes: p.state().n_bytes(),
                calls: landed.calls,
                copy_ms: landed.copy_ms,
                alloc_ms: landed.alloc_ms,
                waited_ms,
                slot_ms: landed.slot_ms,
            });
        }
    }

    /// `p`'s copy failed for a reason that is the state's alone: the state
    /// leaves the cache and is noted.
    fn lose(&mut self, p: &Pending, why: &StateError) {
        self.unsave(p);
        let pinned = self.cache.pinned_holding(p.state());
        self.cache.settle(p);
        self.cache.remove(p.state());
        let named = pinned.map_or(String::new(), |(id, name)| {
            self.name_fate(NAMED_DROPPED);
            self.refused_why = Some(format!("the copy of its state failed: {why}"));
            format!(" (the named cache {name:?}, p{id}, is gone with it)")
        });
        self.engine.note(&CacheNote::Skip {
            positions: p.state().n_tokens(),
            why: format!("the copy of the state failed{named}: {why}"),
        });
    }

    /// The first `n` positions of a cached state into the engine, the slot
    /// then holding them; returns what went back: the state's positions and
    /// bytes, the positions the engine put back, the wall time of the resume
    /// and what the request path waited for the state's copy to land first.
    /// After a state the engine refuses ([`Slot::refuse_state`]) the engine is
    /// reset and the slot holds nothing (`None`); an engine failure is the
    /// request's error.
    fn load(&mut self, taken: Taken, n: usize) -> Result<Option<Loaded>, EngineError> {
        let Taken {
            mut held,
            state,
            pending,
            pinned,
        } = taken;
        self.held = Held::default();
        let t = Instant::now();
        let waited_ms = match &pending {
            Some(p) => match self.land(p)? {
                Some(ms) => ms,
                None => return self.refuse_load(&state, pinned),
            },
            None => 0.0,
        };
        match self.put_state(n, None, |engine| engine.resume_prefix(&state, n)) {
            Ok(resumed) => {
                let positions = held.ids.len();
                if resumed > positions {
                    return Err(EngineError(format!(
                        "the engine put back {resumed} positions of a state of {positions}"
                    )));
                }
                held.truncate(resumed);
                let got = Loaded {
                    positions,
                    bytes: state.n_bytes(),
                    ms: ms_since(t),
                    resumed,
                    waited_ms,
                };
                self.prompts[self.cur] = held.ids.len();
                self.held = held;
                Ok(Some(got))
            }
            Err(StateError::Engine(e)) => Err(e),
            Err(e) => {
                let positions = held.ids.len();
                self.refuse_state(&state, pinned, positions, &e, "the state");
                self.rows()?.reset()?;
                Ok(None)
            }
        }
    }

    /// A cached state `state` the engine refused to take back, for `why`: it
    /// leaves the cache only for a refusal that is final for it
    /// ([`refusal_is_final`]), so that a transient one never costs a
    /// conversation its state. Either way it is noted and this request runs
    /// from a full prefill, not asking for it again. A named cache (`pinned`:
    /// its id and name) is named in the note and in the request's timings
    /// ([`Timings::cache_refused`]). `what` is what the note calls the state.
    fn refuse_state(
        &mut self,
        state: &Arc<dyn Saved>,
        pinned: Option<(u64, String)>,
        positions: usize,
        why: &StateError,
        what: &str,
    ) {
        let gone = refusal_is_final(why);
        if gone {
            self.cache.remove(state);
        }
        let Some((id, name)) = pinned else {
            self.engine.note(&CacheNote::Skip {
                positions,
                why: format!("the engine refused to take {what} back: {why}"),
            });
            return;
        };
        let (word, tag) = if gone {
            ("refused it for good: it is dropped", NAMED_DROPPED)
        } else {
            ("could not take it back now: it stays cached", NAMED_KEPT)
        };
        self.name_fate(tag);
        self.refused_why = Some(why.to_string());
        self.engine.note(&CacheNote::Skip {
            positions,
            why: format!(
                "the engine refused to take {what}, the named cache {name:?} (p{id}), back: \
                 {why}; the engine {word} and this request runs without it"
            ),
        });
    }

    /// A cached state that cannot be taken back because its copy failed: its
    /// bytes never landed and it left the cache with the copy
    /// ([`Slot::lose`], which wrote the one note and names a named cache); the
    /// engine is reset and the slot holds nothing.
    fn refuse_load(
        &mut self,
        state: &Arc<dyn Saved>,
        pinned: Option<(u64, String)>,
    ) -> Result<Option<Loaded>, EngineError> {
        self.cache.remove(state);
        if pinned.is_some() {
            self.name_fate(NAMED_DROPPED);
            self.refused_why
                .get_or_insert_with(|| "the copy of its state failed".to_owned());
        }
        self.rows()?.reset()?;
        Ok(None)
    }

    /// The slot's own handed-back `state` into the engine; true once it is
    /// there. After a state the engine refuses ([`Slot::refuse_state`]) the
    /// engine is reset and the slot holds nothing (false); an engine failure is
    /// the request's error.
    fn put_back(&mut self, state: &Arc<dyn Saved>) -> Result<bool, EngineError> {
        let held = std::mem::take(&mut self.held);
        match self.engine.resume(state) {
            Ok(()) => {
                self.held = held;
                Ok(true)
            }
            Err(StateError::Engine(e)) => Err(e),
            Err(e) => {
                let pinned = self.cache.pinned_holding(state);
                self.refuse_state(state, pinned, held.len(), &e, "the slot's parked state");
                self.engine.reset()?;
                Ok(false)
            }
        }
    }

    /// The marks of the prompt call `ids[from..to]`, the messages the prompt
    /// opens ([`Tokenizer::user_start`]): its first and its last three inside the
    /// range ([`message_starts`]), and the start and end of each image span of `media` inside it
    /// ([`image_bounds`]); and where the engine cuts the call into calls
    /// ([`Engine::prefill_splits`]) among those of them that are worth a call
    /// ([`worth_a_cut`]). An answer not among those in order is the engine's
    /// error.
    ///
    /// Called once a request, after [`Slot::reuse`] brought the slot to
    /// `from`: the last message start the request shares with what the slot
    /// held and could not keep adds its ids to the slot's count of ids fed
    /// again, which a request that shares none ends.
    fn marked_cuts(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        from: usize,
        to: usize,
    ) -> Result<Marks, EngineError> {
        let starts = message_starts(&ids[..to], &self.vocab.user_start(), from);
        let bounds: Vec<usize> = image_bounds(media, from, to).collect();
        let shared = &mut self.shares[self.cur];
        shared.again = last_shared(&starts, shared.common).map_or(0, |u| shared.again + (u - from));
        let asked = worth_a_cut(from, &starts, &bounds, self.engine.least_run(), *shared);
        let mut marks = [starts, bounds].concat();
        marks.sort_unstable();
        marks.dedup();
        let cuts = if asked.is_empty() {
            Vec::new()
        } else {
            self.engine.prefill_splits(from, to, &asked)
        };
        if !cuts.iter().all(|u| asked.contains(u)) || !cuts.windows(2).all(|w| w[0] < w[1]) {
            return Err(EngineError(format!(
                "the engine cut the prompt call {from}..{to} at {cuts:?}, not among its marks \
                 {asked:?} in order"
            )));
        }
        Ok(Marks { marks, cuts })
    }

    /// The note of a prompt call `first..end` the engine cut at its marks
    /// `at`; none when it cut nowhere.
    fn note_split(&self, first: usize, end: usize, at: Vec<usize>) {
        if !at.is_empty() {
            self.engine.note(&CacheNote::Split { first, end, at });
        }
    }

    /// [`Slot::call_failed`] of a call on the selected slot alone. The slot's
    /// ids stay gone, whichever it is: part of the call may have run.
    pub(crate) fn failed(&mut self, e: EngineError) -> CallError {
        self.call_failed(e, &[self.cur])
    }

    /// [`Engine::prefill_marked`] of the prompt's positions
    /// `at..at + ids.len()` ([`call_parts`] of them: `media` the prompt's
    /// feeds, `marks` the prompt call's) that books what it fed. `end` is
    /// where the prompt ends, in this call or past it, which the engine is
    /// told first ([`Engine::prompt_ends`]).
    fn prefill_range(
        &mut self,
        ids: &[u32],
        (at, end): (usize, usize),
        media: &[MediaFeed],
        marks: &[usize],
    ) -> Result<(), CallError> {
        let (feeds, inside) = call_parts(at, at + ids.len(), media, marks)?;
        let held = std::mem::take(&mut self.held);
        let t = (!feeds.is_empty()).then(Instant::now);
        self.call(&[self.cur], end - at, false, |engine| {
            engine.prompt_ends(end)?;
            engine.prefill_marked(ids, &feeds, &inside)
        })?;
        self.media_ms += t.map_or(0.0, ms_since);
        self.held = held;
        self.book(ids, at, &feeds);
        Ok(())
    }

    /// The end of the next part, from `at`, of the prompt call of positions
    /// `call` ([`Engine::prompt_part`], told those of the prompt's `marks`
    /// that fall in the call). A call that holds an image of `media` has one
    /// part. An answer that is not past `at` and in the call is the engine's
    /// error.
    fn part_end(
        &mut self,
        call: Range<usize>,
        at: usize,
        media: &[MediaFeed],
        marks: &[usize],
    ) -> Result<usize, EngineError> {
        let holds = |s: MediaSpan| call.start < s.end() && s.at < call.end;
        if media.iter().map(MediaFeed::span).any(holds) {
            return Ok(call.end);
        }
        let inside: Vec<usize> = (marks.iter().copied())
            .filter(|&u| call.start < u && u <= call.end)
            .collect();
        let end = self.engine.prompt_part(call.clone(), at, &inside)?;
        if end <= at || end > call.end {
            return Err(EngineError(format!(
                "the engine ends the part from {at} of the prompt call {}..{} at {end}",
                call.start, call.end
            )));
        }
        Ok(end)
    }

    /// The selected slot after a prompt that ended between two parts of a
    /// call cut at the engine's passes ([`Pace::Passes`]): back to what the
    /// engine keeps of the ids fed ([`Engine::prompt_part`] says why that may
    /// be fewer), ahead of anything that saves or continues the sequence.
    pub(crate) fn end_parts(&mut self) -> Result<(), EngineError> {
        let kept = self.engine.keepable(self.held.len());
        self.settle_to(self.cur, kept)?;
        self.cut_to(kept)
    }

    /// `ids` fed at the prompt's positions `at..` with `feeds` (their spans
    /// at the call's own positions), booked as held.
    fn book(&mut self, ids: &[u32], at: usize, feeds: &[MediaFeed]) {
        self.held.ids.extend_from_slice(ids);
        self.held.media.extend(feeds.iter().map(|f| MediaSpan {
            at: at + f.at,
            ..f.span()
        }));
    }

    /// `next` that books what it fed.
    pub(crate) fn next(
        &mut self,
        last: u32,
        mut logits: Option<&mut [f32]>,
    ) -> Result<u32, CallError> {
        let held = std::mem::take(&mut self.held);
        let g = self.call(&[self.cur], 1, false, |engine| {
            engine.next(last, logits.as_deref_mut())
        })?;
        self.held = held;
        self.held.push(last);
        Ok(g)
    }

    pub(crate) fn supports_deferred_logits(&self) -> bool {
        self.engine.supports_deferred_logits()
    }

    pub(crate) fn last_logits(&mut self, logits: &mut [f32]) -> Result<(), EngineError> {
        self.engine.last_logits(logits)
    }

    /// [`Engine::next_ahead`] that books what the engine fed: `last` unless
    /// the call before fed it ahead, and the answer when the engine launched
    /// its step. What the slot holds is then what the engine holds, whatever
    /// the next call is. The answer, and whether its step was launched.
    pub(crate) fn next_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, bool), CallError> {
        let held = std::mem::take(&mut self.held);
        let r = self.call(&[self.cur], 1, false, |engine| {
            engine.next_ahead(last, ahead)
        });
        self.held = held;
        let (g, a) = r?;
        if !a.took {
            self.held.push(last);
        }
        if a.launched {
            self.held.push(g);
        }
        Ok((g, a.launched))
    }

    /// [`Engine::next_after`] that books what it fed: `ids`, at least one.
    pub(crate) fn next_after(
        &mut self,
        ids: &[u32],
        mut logits: Option<&mut [f32]>,
    ) -> Result<u32, CallError> {
        let held = std::mem::take(&mut self.held);
        let g = self.call(&[self.cur], ids.len(), false, |engine| {
            engine.next_after(ids, logits.as_deref_mut())
        })?;
        self.held = held;
        self.held.ids.extend_from_slice(ids);
        Ok(g)
    }

    /// The prompt call's last call `ids` at the prompt's positions `at..`
    /// (`media`, the prompt's feeds; `marks`, the prompt call's) and the step
    /// of its last id as one [`Engine::prefill_next`], the engine told that the
    /// prompt ends there ([`Engine::prompt_ends`]), every id booked
    /// ([`Slot::book`]). A prompt call takes the checkpoints of its marks, so
    /// it is never an answer run's [`Engine::next_after`].
    fn close_call(
        &mut self,
        (ids, at, media, marks): Call<'_>,
        mut logits: Option<&mut [f32]>,
    ) -> Result<u32, CallError> {
        let run = ids.len().checked_sub(1).expect("the prompt's last id");
        let (feeds, inside) = call_parts(at, at + run, media, marks)?;
        let held = std::mem::take(&mut self.held);
        let t = (!feeds.is_empty()).then(Instant::now);
        let g = self.call(&[self.cur], ids.len(), false, |engine| {
            engine.prompt_ends(at + ids.len())?;
            engine.prefill_next(ids, &feeds, &inside, logits.as_deref_mut())
        })?;
        self.media_ms += t.map_or(0.0, ms_since);
        self.held = held;
        self.book(ids, at, &feeds);
        Ok(g)
    }

    /// `advance` that books what it fed: `last` and every kept token but the
    /// last. `out` is cleared first. A pass that kept no token, more than the
    /// engine's rows, or other than one more than its draft's accepted ids is
    /// the engine's error.
    pub(crate) fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, CallError> {
        let held = std::mem::take(&mut self.held);
        out.clear();
        let window = self.engine.advance_rows();
        let d = self.call(&[self.cur], window, true, |engine| {
            engine.advance(last, out)
        })?;
        self.check_pass(out, d)?;
        self.held = held;
        self.held.push(last);
        self.held.ids.extend_from_slice(&out[..out.len() - 1]);
        Ok(d)
    }

    /// [`Engine::advance_sampled`] that books what it fed and checks what it
    /// kept as [`Slot::advance`] does. The engine is lent a copy of
    /// `history` in `lent` (kept for its capacity), which must come back
    /// equal to it, else the engine's error; `sampler` comes back whatever
    /// the outcome.
    pub(crate) fn advance_sampled(
        &mut self,
        last: u32,
        history: &[u32],
        lent: &mut Vec<u32>,
        sampler: Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, CallError>, Sampler) {
        let held = std::mem::take(&mut self.held);
        out.clear();
        lent.clear();
        lent.extend_from_slice(history);
        // Out of the slot for a call alone: each hands both back.
        let (mut back, mut held_sampler) = (std::mem::take(lent), Some(sampler));
        let window = self.engine.advance_rows();
        let d = self.call(&[self.cur], window, true, |engine| {
            let sampler = held_sampler.take().expect("the call before handed it back");
            let (d, history, sampler) =
                engine.advance_sampled(last, std::mem::take(&mut back), sampler, best, out);
            (back, held_sampler) = (history, Some(sampler));
            d
        });
        let sampler = held_sampler.expect("the call handed it back");
        let d = d.and_then(|d| {
            self.check_pass(out, d)?;
            if back != history {
                return Err(EngineError(format!(
                    "a sampled pass was lent a history of {} ids and handed back another of {}",
                    history.len(),
                    back.len()
                ))
                .into());
            }
            Ok(d)
        });
        *lent = back;
        if d.is_ok() {
            self.held = held;
            self.held.push(last);
            self.held.ids.extend_from_slice(&out[..out.len() - 1]);
        }
        (d, sampler)
    }

    /// A pass that kept no token, more than the engine's rows, or other than
    /// one more than its draft's accepted ids is the engine's error.
    fn check_pass(&self, out: &[u32], d: Drafted) -> Result<(), EngineError> {
        let rows = self.engine.advance_rows();
        if out.is_empty()
            || out.len() > rows
            || out.len() != d.accepted + 1
            || d.accepted > d.proposed
        {
            return Err(EngineError(format!(
                "a pass of at most {rows} rows kept {} tokens, its draft {} of {} proposed ids",
                out.len(),
                d.accepted,
                d.proposed
            )));
        }
        Ok(())
    }

    /// Writes the slot to `path` ([`slotfile`]'s layout): the file is made beside it under a temporary
    /// name (`os::open_private`: mode 0600, exclusive, no link followed), synced, renamed over `path` only
    /// once complete, and the folder synced, so a failed or interrupted save leaves any earlier file at
    /// `path` as it was and no half file under a slot name. A link or a non-file at `path` is refused by
    /// name before anything is written: the rename would replace it, and a slot file is never written
    /// through one. The cache is unchanged. Returns the positions saved and the file's bytes.
    pub(crate) fn save(&self, path: &Path) -> Result<(usize, u64), StateError> {
        self.save_with(path, os::sync_dir)
    }

    /// [`Slot::save`] with the folder's sync as `dir_sync`: a folder that refuses it (a file system with no
    /// directory fsync) leaves the save done, as it was before the folder was synced at all; the sync is
    /// advice for a crash right after the rename.
    fn save_with(
        &self,
        path: &Path,
        dir_sync: fn(&Path) -> Result<(), os::OsError>,
    ) -> Result<(usize, u64), StateError> {
        // A slot that holds nothing has no sequence to write: refused here, before a file is opened and
        // before the engine is asked, so no engine's byte form is the one place that knows a position 0
        // has no state (a form that answered it as its own fault ended the server on a request's doing).
        if self.held.is_empty() {
            return Err(StateError::Format(nothing_to_save(self.cur)));
        }
        refuse_link(path)?;
        let (partial, file) = open_partial(|| partial_path(path))?;
        let r = self.save_to(file).and_then(|bytes| {
            refuse_link(path)?;
            std::fs::rename(&partial, path)?;
            if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                let _ = dir_sync(dir);
            }
            Ok(bytes)
        });
        if r.is_err() {
            // The save's error is the answer; a partial file left behind is
            // named as one and never read.
            let _ = std::fs::remove_file(&partial);
        }
        r.map(|bytes| (self.held.len(), bytes))
    }

    fn save_to(&self, file: File) -> Result<u64, StateError> {
        let mut w = Counting::new(BufWriter::new(file));
        slotfile::write_header(&mut w, self.vocab.n_vocab(), &self.held)?;
        let head = w.bytes;
        let saved = self.engine.save_state(&mut w)?;
        if saved.n_tokens != self.held.len() || saved.n_bytes != w.bytes - head {
            return Err(StateError::Format(format!(
                "the engine saved {} positions in {} bytes; the slot holds {} positions and {} \
                 bytes reached the file",
                saved.n_tokens,
                saved.n_bytes,
                self.held.len(),
                w.bytes - head
            )));
        }
        w.flush()?;
        let file = w
            .inner
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?;
        file.sync_all()?;
        Ok(w.bytes)
    }

    /// Replaces the cache with the slot saved in `path`. A file refused before
    /// the engine reads its part (unreadable, another tag, version or
    /// vocabulary, a count past the context, an id past the vocabulary, a
    /// span outside the ids) and an engine that does not restore leave the
    /// cache as it was. An engine that reads saved states ([`Engine::reads_saved`])
    /// has the file's engine part read to memory and checked first
    /// ([`Engine::read_saved`]: the target's header and length, the draft's
    /// side), so a part it refuses leaves the cache as it was too. Where the
    /// engine is streamed from the file, or has taken a checked state and
    /// fails putting it back, any failure resets it and the slot holds
    /// nothing. Returns the positions restored and the file's bytes.
    pub(crate) fn restore(&mut self, path: &Path) -> Result<(usize, u64), StateError> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut r = Counting::new(BufReader::new(file));
        let stored = slotfile::read_header(&mut r, self.vocab.n_vocab(), self.engine.ctx_max())?;
        let head = r.bytes;
        self.settle(self.cur).map_err(StateError::Engine)?;
        if self.rows().map_err(StateError::Engine)?.reads_saved() {
            return self.restore_checked(r, size.saturating_sub(head), stored);
        }
        let held = std::mem::take(&mut self.held);
        let restored = match self
            .rows()
            .map_err(StateError::Engine)?
            .restore_state(&mut r)
        {
            Ok(s) => s,
            Err(StateError::Unsupported(what)) => {
                self.held = held;
                return Err(StateError::Unsupported(what));
            }
            Err(e @ StateError::Engine(_)) => return Err(e),
            Err(e) => {
                self.prompts[self.cur] = 0;
                self.slot_keys[self.cur] = None;
                self.pending_release[self.cur] = None;
                self.rows()?.reset()?;
                return Err(e);
            }
        };
        let read = r.bytes - head;
        let trailing = r.read(&mut [0u8; 1]);
        let mismatch = match trailing {
            Err(e) => Some(format!("reading past the engine's state: {e}")),
            Ok(n) if n > 0 => Some(format!(
                "the engine read {read} bytes and the file runs on past them"
            )),
            Ok(_) if restored.n_tokens != stored.len() || restored.n_bytes != read => {
                Some(format!(
                    "the engine restored {} positions from {} bytes; the file holds {} positions and \
                 the engine read {read} bytes",
                    restored.n_tokens,
                    restored.n_bytes,
                    stored.len()
                ))
            }
            Ok(_) => None,
        };
        if let Some(m) = mismatch {
            self.prompts[self.cur] = 0;
            self.slot_keys[self.cur] = None;
            self.pending_release[self.cur] = None;
            self.rows()?.reset()?;
            return Err(StateError::Format(m));
        }
        let n = stored.len();
        self.held = stored;
        self.prompts[self.cur] = n;
        self.slot_keys[self.cur] = None;
        self.pending_release[self.cur] = None;
        Ok((n, r.bytes))
    }

    /// [`Slot::restore`] for an engine that reads saved states: the `size` bytes left in `r` are
    /// read to host memory and held against the engine ([`Engine::read_saved`], which touches
    /// nothing of it), and only a state that passed is put back. A file the engine refuses, or
    /// that cannot be read to its end, leaves the cache as it was.
    fn restore_checked(
        &mut self,
        mut r: Counting<BufReader<File>>,
        size: u64,
        stored: Held,
    ) -> Result<(usize, u64), StateError> {
        let mut state = Vec::new();
        state
            .try_reserve_exact(usize::try_from(size).unwrap_or(usize::MAX))
            .map_err(|_| {
                StateError::Io(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("no host memory for a state file of {size} bytes"),
                ))
            })?;
        r.read_to_end(&mut state)?;
        let saved = self
            .rows()
            .map_err(StateError::Engine)?
            .read_saved(state, stored.len())?;
        self.held = Held::default();
        match self.put_state(stored.len(), None, |engine| engine.resume(&saved)) {
            Ok(()) => {}
            Err(e @ StateError::Engine(_)) => return Err(e),
            Err(e) => {
                self.prompts[self.cur] = 0;
                self.slot_keys[self.cur] = None;
                self.pending_release[self.cur] = None;
                self.rows()?.reset()?;
                return Err(e);
            }
        }
        let n = stored.len();
        self.held = stored;
        self.prompts[self.cur] = n;
        self.slot_keys[self.cur] = None;
        self.pending_release[self.cur] = None;
        Ok((n, r.bytes))
    }

    /// The selected slot's held sequence dropped for its age at the start of
    /// the request that took the slot: `erase`, except that a state the slot
    /// was handed back ([`Slot::hand_back`]) goes with the ids and the engine,
    /// which holds another slot's rows, is left as it is. Returns how many
    /// positions the slot held.
    pub(crate) fn drop_idle(&mut self) -> Result<usize, EngineError> {
        if self.away.take().is_none() {
            return self.erase();
        }
        let held = std::mem::take(&mut self.held);
        self.prompts[self.cur] = 0;
        self.slot_keys[self.cur] = None;
        self.pending_release[self.cur] = None;
        self.from_named[self.cur] = false;
        Ok(held.len())
    }

    /// Drops the whole cache and the ids it held; returns how many it held.
    pub(crate) fn erase(&mut self) -> Result<usize, EngineError> {
        if !self.off {
            self.settle(self.cur)?;
        }
        let held = std::mem::take(&mut self.held);
        self.prompts[self.cur] = 0;
        self.slot_keys[self.cur] = None;
        self.pending_release[self.cur] = None;
        self.from_named[self.cur] = false;
        if !self.off {
            self.rows()?.reset()?;
        }
        Ok(held.len())
    }
}

/// What a save of a slot that holds nothing is refused with, in the same words on `POST /slots/N?action=save`
/// ([`Slot::save`]) and `POST /cache/save` of a slot ([`SaveRefused::Empty`]).
pub(crate) fn nothing_to_save(slot: usize) -> String {
    format!("slot {slot} holds nothing: there is no prompt to save")
}

/// Why a cache file's save could not take what it was asked to ([`Slot::cache_for_save`],
/// [`Slot::snapshot_for_save`]); the engine's failure is [`SaveRefused::Fatal`]. [`SaveRefused::State`] holds
/// the request's refusals ([`StateError::Format`]: a sequence that has no byte form) and the file's own
/// failures; only [`SaveRefused::Fatal`] ends the server.
pub(crate) enum SaveRefused {
    /// No cache is named so.
    NoName(String),
    /// The slot holds nothing.
    Empty(usize),
    /// The slot's state is parked in the cache, not on the engine.
    Parked(usize),
    /// The engine takes no state of its own for a file.
    Unsupported(&'static str),
    /// The engine refused or failed the snapshot, the request's.
    State(StateError),
    Fatal(EngineError),
}

/// Why a cache file's load was refused by the engine thread ([`Slot::cache_load`]); each variant
/// left the cache as it was.
pub(crate) enum LoadRefused {
    /// The prompt cache is off (`--cache-ram 0`).
    Off,
    /// A name is taken and the load did not ask to replace it.
    Exists {
        name: String,
        id: u64,
    },
    /// The entry's bytes are no state of this engine ([`Engine::read_saved`]): the engine's own
    /// identity check, a refusal of the request's.
    Engine {
        name: String,
        why: StateError,
    },
    /// The pinned states and these would pass the budget.
    OverBudget {
        pinned: u64,
        bytes: u64,
        budget: u64,
    },
    /// The room is held by copies that still run.
    Busy,
    /// The named caches' conversations would pass what they may keep together
    /// ([`forkjob::MESSAGES_TOTAL_BYTES`]): the same bound a fork keeps.
    MessagesTooLarge {
        kept: usize,
        loading: usize,
    },
    Fatal(EngineError),
}

impl Slot {
    /// The named states `POST /cache/save` writes: those of `names`, or every named one, shared and
    /// never copied, each with its copy's flight when the copy still runs (the connection's thread waits
    /// for it, [`Saveable::copy`]: no copy is waited for on this thread). Returns them with the count of
    /// unnamed states left out. The cache is unchanged, and no card is called.
    pub(crate) fn cache_for_save(
        &mut self,
        names: Option<&[String]>,
    ) -> Result<(Vec<Saveable>, usize), SaveRefused> {
        self.cache
            .saveables(names)
            .map_err(|n| SaveRefused::NoName(n.to_owned()))
    }

    /// The selected slot's held sequence as a host state, for `POST /cache/save` to write: the copy is
    /// begun on the engine's own copy stream ([`Engine::snapshot_begin`], the lane a request's end uses:
    /// this thread pays the call that begins it, not the card's copy), and the connection's thread waits
    /// for it to land ([`Saveable::copy`]). The slot is registered as saving, so a request that takes it
    /// next lands the copy before it cuts, resets or replaces the rows the copy still reads
    /// ([`Slot::settle`]). A staging pool with no room, or an engine that has no such lane, takes the
    /// snapshot on this thread, as before. The slot is unchanged. The caller holds the slot
    /// (`Reserve::One`) and has it selected.
    pub(crate) fn snapshot_for_save(&mut self, slot: usize) -> Result<Saveable, SaveRefused> {
        if self.off || self.away.is_some() {
            return Err(SaveRefused::Parked(slot));
        }
        self.settle_whole(self.cur).map_err(SaveRefused::Fatal)?;
        if self.held.is_empty() {
            return Err(SaveRefused::Empty(slot));
        }
        let pending = match self.engine.snapshot_begin() {
            Ok(p) => p,
            Err(StateError::NoRoom { .. }) => match self.engine.snapshot() {
                Ok(s) => Pending::landed(s),
                Err(e) => return Err(Self::save_refusal(e)),
            },
            Err(e) => return Err(Self::save_refusal(e)),
        };
        if pending.state().n_tokens() != self.held.len() {
            let why = format!(
                "the engine's snapshot holds {} positions; the slot holds {}",
                pending.state().n_tokens(),
                self.held.len()
            );
            self.discard(&pending).map_err(SaveRefused::Fatal)?;
            return Err(SaveRefused::State(StateError::Format(why)));
        }
        self.saving[slot] = Some(Saving::new(pending.clone()));
        Ok(Saveable {
            slot: Some(slot),
            id: None,
            name: None,
            held: self.held.clone(),
            state: Arc::clone(pending.state()),
            parent: None,
            meta: None,
            copy: Some(pending),
        })
    }

    /// [`Slot::snapshot_for_save`] of `slot` for the stop's keep ([`crate::api::restartcache`]): the slot is selected
    /// first, as the route's reservation does, and a slot whose parked state was handed back for a request
    /// that never took it is refused as parked (selecting another slot over it would panic). `mid_prompt`: the
    /// stop found the slot between two parts of a prompt's call, where an engine may hold nothing a snapshot
    /// reads, so the slot goes back to what the engine keeps first ([`Slot::end_parts`]). The stop is the
    /// one caller: no request runs and none will, so no slot is reserved.
    pub(crate) fn keep_snapshot(
        &mut self,
        slot: usize,
        mid_prompt: bool,
    ) -> Result<Saveable, SaveRefused> {
        if self.away.is_some() && self.cur != slot {
            return Err(SaveRefused::Parked(slot));
        }
        self.select(slot).map_err(SaveRefused::Fatal)?;
        if mid_prompt {
            self.end_parts().map_err(SaveRefused::Fatal)?;
        }
        self.snapshot_for_save(slot)
    }

    /// `slot`'s state parked off the engine as a [`Saveable`] of the ids it holds, for the stop's keep of
    /// an engine whose slots take turns ([`crate::swap`]); `None` for a slot parked as ids alone or holding
    /// nothing, and for a state that does not hold the slot's positions.
    pub(crate) fn parked_saveable(&self, slot: usize, state: &Arc<dyn Saved>) -> Option<Saveable> {
        let held = self.held_of(slot);
        (!held.ids.is_empty() && state.n_tokens() == held.ids.len()).then(|| Saveable {
            slot: Some(slot),
            id: None,
            name: None,
            held: held.clone(),
            state: Arc::clone(state),
            parent: None,
            meta: None,
            copy: None,
        })
    }

    fn save_refusal(e: StateError) -> SaveRefused {
        match e {
            StateError::Unsupported(what) => SaveRefused::Unsupported(what),
            StateError::Engine(e) => SaveRefused::Fatal(e),
            e => SaveRefused::State(e),
        }
    }

    /// The states a cache file kept, put into the prompt cache as named, pinned caches, all or none.
    /// In order, with the cache untouched until the last step: the names are free (or `overwrite`),
    /// the engine takes each entry's bytes ([`Engine::read_saved`], which checks its own identity
    /// inside them), the pinned states and these fit the budget (nothing is evicted for them: a pinned
    /// state never leaves for another), the copies still running land; then each is inserted, and one
    /// that cannot be takes the ones before it out again. A state enters whole or not at all.
    pub(crate) fn cache_load(
        &mut self,
        incoming: Vec<Incoming>,
        overwrite: bool,
    ) -> Result<FileLoad, LoadRefused> {
        if !self.cache.enabled() {
            return Err(LoadRefused::Off);
        }
        if !overwrite {
            for i in &incoming {
                if let Some(id) = self.cache.id_named(&i.name) {
                    return Err(LoadRefused::Exists {
                        name: i.name.clone(),
                        id,
                    });
                }
            }
        }
        // The conversations the entries bring count against the bound a fork keeps, beside those of the
        // caches that stay (a name this load replaces leaves its own out).
        let loading: usize = incoming
            .iter()
            .filter_map(|i| i.meta.as_ref())
            .map(|m| m.messages_bytes)
            .sum();
        let keys: std::collections::HashSet<String> =
            incoming.iter().map(|i| cache_name_key(&i.name)).collect();
        let kept = self.cache.messages_bytes_but(&keys);
        if kept + loading > forkjob::MESSAGES_TOTAL_BYTES {
            return Err(LoadRefused::MessagesTooLarge { kept, loading });
        }
        let mut taken = Vec::with_capacity(incoming.len());
        for i in incoming {
            let n = i.held.ids.len();
            match self.engine.read_saved(i.bytes, n) {
                Ok(state) => taken.push(LoadTaken {
                    name: i.name,
                    held: i.held,
                    state,
                    parent: i.parent,
                    parent_digest: i.parent_digest,
                    digest: i.digest,
                    meta: i.meta,
                }),
                Err(StateError::Engine(e)) => return Err(LoadRefused::Fatal(e)),
                Err(why) => return Err(LoadRefused::Engine { name: i.name, why }),
            }
        }
        let pinned = self.cache.pinned_bytes_but(&keys);
        let bytes: u64 = taken.iter().map(|t| t.state.n_bytes()).sum();
        if pinned + bytes > self.cache.budget() {
            return Err(LoadRefused::OverBudget {
                pinned,
                bytes,
                budget: self.cache.budget(),
            });
        }
        for p in self.cache.in_flight() {
            self.land(&p).map_err(LoadRefused::Fatal)?;
        }
        let mut placed: Vec<Filed> = Vec::with_capacity(taken.len());
        let mut evicted: Vec<Evicted> = Vec::new();
        // The children whose parent is a file entry: linked once every entry of the load is in, so that a
        // file that lists a child before its parent links as one that does not.
        let mut links: Vec<(u64, String, String)> = Vec::new();
        for LoadTaken {
            name,
            held,
            state,
            parent,
            parent_digest,
            digest,
            meta,
        } in taken
        {
            let (tokens, bytes) = (held.ids.len(), state.n_bytes());
            let parent_name = parent.as_ref().map(|p| p.name.clone());
            let prefixes = crate::promptcache::keeps_prefixes(&*state, tokens, |n| n);
            let naming = Naming {
                name: name.clone(),
                parent,
                overwrite,
            };
            match self.cache.insert_named(held, state, naming, 0.0, false) {
                Ok(p) => {
                    for note in &p.notes {
                        self.engine.note(note);
                        if let CacheNote::Evict {
                            positions,
                            bytes,
                            why,
                        } = note
                        {
                            evicted.push(Evicted {
                                tokens: *positions,
                                bytes: *bytes,
                                why,
                            });
                        }
                    }
                    let id = p.id.expect("a named state is kept or refused");
                    self.cache.file_in(id, digest);
                    if let Some(meta) = meta {
                        self.cache.annotate(id, meta);
                    }
                    if let Some(parent) = parent_name.clone()
                        && !parent_digest.is_empty()
                    {
                        links.push((id, parent, parent_digest));
                    }
                    placed.push(Filed {
                        id,
                        name,
                        tokens,
                        bytes,
                        prefixes,
                        // Not linked until the load's links are made, below; a parent the file gives no
                        // digest for cannot be.
                        parent: parent_name.clone().map(|n| (n, false)),
                    });
                }
                Err(r) => {
                    // The ones before it leave again: all or none.
                    let ids: Vec<u64> = placed.iter().map(|l| l.id).collect();
                    let _ = self.cache.drain(Which::Ids(&ids));
                    return Err(match r {
                        Refused::Exists { id } => LoadRefused::Exists { name, id },
                        Refused::OverBudget {
                            pinned,
                            bytes,
                            budget,
                        } => LoadRefused::OverBudget {
                            pinned,
                            bytes,
                            budget,
                        },
                        Refused::BadName(_) | Refused::Busy => LoadRefused::Busy,
                    });
                }
            }
        }
        for (child, parent, digest) in links {
            let linked = self.cache.link_filed_parent(child, &parent, &digest);
            if let Some(f) = placed.iter_mut().find(|f| f.id == child) {
                f.parent = Some((parent, linked));
            }
        }
        Ok(FileLoad { placed, evicted })
    }
}

/// An entry of a load whose state the engine has taken ([`Slot::cache_load`]).
struct LoadTaken {
    name: String,
    held: Held,
    state: Arc<dyn Saved>,
    parent: Option<Parent>,
    parent_digest: String,
    digest: String,
    meta: Option<NamedMeta>,
}

/// What a cache file's load did on the engine thread ([`Slot::cache_load`]).
pub(crate) struct FileLoad {
    /// The states put into the cache, in the file's order.
    pub placed: Vec<Filed>,
    /// The unpinned states (and the caches of a name replaced) that left to make room for them.
    pub evicted: Vec<Evicted>,
}

/// A state that left the cache for a load's.
pub(crate) struct Evicted {
    pub tokens: usize,
    pub bytes: u64,
    pub why: &'static str,
}

/// The marks of a prompt call ([`Slot::marked_cuts`]): its message starts and
/// its images' ends, ascending, and the engine's cuts among them.
struct Marks {
    marks: Vec<usize>,
    cuts: Vec<usize>,
}

/// A call of a prompt: its ids, the position of the first, the prompt's
/// feeds and the prompt call's marks.
type Call<'a> = (&'a [u32], usize, &'a [MediaFeed], &'a [usize]);

/// How many of a prompt call's last message starts [`message_starts`] hands
/// back beside the first. A ChatML prompt ends on the generation header, which
/// is a message start too (`<|im_start|>assistant`) and a position no engine
/// cuts at, a few ids from the end; three reach past it to the two messages a
/// conversation resumes from: the last turn's (a tool result, the user's
/// question) and the one before it (the assistant's call). The header is not
/// told apart from the ids here, and each seat's own run rule (a cut keeps a
/// run of ids either side: `prompt_cuts`, `splits`) drops it. A marker only the
/// user's messages open (`<｜User｜>`, `<|message_user|>`) hands back the last
/// three of those, one more than the rule needs.
const LAST_STARTS: usize = 3;

/// The positions in `from + 1 .. ids.len()` where `marker` starts: the first
/// of them and the last [`LAST_STARTS`], ascending (all of them when they are
/// that few). An empty marker marks nothing.
#[must_use]
pub fn message_starts(ids: &[u32], marker: &[u32], from: usize) -> Vec<usize> {
    if marker.is_empty() {
        return Vec::new();
    }
    let at: Vec<usize> = (from + 1..ids.len())
        .filter(|&u| ids[u..].starts_with(marker))
        .collect();
    let mut marks: Vec<usize> = at
        .first()
        .into_iter()
        .chain(&at[at.len().saturating_sub(LAST_STARTS)..])
        .copied()
        .collect();
    marks.dedup();
    marks
}

/// The start and the end of each image span of `media` strictly inside
/// `from..to`: the positions a later request is cut back to when it shares
/// the text before an image and not the image (another image at the same
/// place), or the image and not what follows it (the same image under another
/// question), so the engine is told them as marks ([`Slot::marked_cuts`]). An
/// engine that keeps only its checkpoints keeps the text or the image there,
/// and one that cuts its calls there runs each image as a call of its own and
/// the text after it as the call that reuses it does.
fn image_bounds(media: &[MediaFeed], from: usize, to: usize) -> impl Iterator<Item = usize> + '_ {
    media
        .iter()
        .flat_map(|f| [f.span().at, f.span().end()])
        .filter(move |&e| from < e && e < to)
}

/// What a slot's requests shared with it and fed again ([`Slot::marked_cuts`]).
#[derive(Clone, Copy, Debug, Default)]
struct Shared {
    /// The positions the last request shared with what the slot held, kept or
    /// not.
    common: usize,
    /// The ids up to a message start both hold that the requests in a row
    /// that shared one fed again, for no state stood there.
    again: usize,
}

/// The last of `starts` among the first `common` positions, those a request
/// shares with the one before it.
fn last_shared(starts: &[usize], common: usize) -> Option<usize> {
    starts.iter().copied().rfind(|&u| u <= common)
}

/// The marks of a prompt call from `from` the engine is asked to cut at
/// ([`Engine::prefill_splits`]), ascending: both ends of every image
/// (`bounds`), and a message start (`starts`) whose run from the mark before
/// it that is asked for, or from the call's start, holds at least `least` ids
/// ([`Engine::least_run`]).
///
/// A cut costs the prompt one call more, and saves a later request that
/// shares the text up to it and no more the run's ids: below `least` one such
/// request saves less than the cut cost. The last start the request shares
/// with the one before it is asked for all the same once the ids fed again for
/// want of a state there (`shared`, this request's with them) reach `least`:
/// however many requests in a row share a short head, they pay for about one
/// cut in ids and one cut, and a head no other request opens with pays for
/// none.
///
/// An image's bounds are asked for whatever they keep: a request that keeps
/// the image does not encode it again, and each image runs as a call of its
/// own whichever request feeds it.
fn worth_a_cut(
    from: usize,
    starts: &[usize],
    bounds: &[usize],
    least: usize,
    shared: Shared,
) -> Vec<usize> {
    let mut marks = [starts, bounds].concat();
    marks.sort_unstable();
    marks.dedup();
    let again = last_shared(starts, shared.common).filter(|_| shared.again >= least);
    let mut last = from;
    marks.retain(|&u| {
        let asked = u - last >= least || Some(u) == again || bounds.contains(&u);
        if asked {
            last = u;
        }
        asked
    });
    marks
}

/// Where a save to `path` is written before it is renamed there: a name no
/// slot file can take (a slot file name has no `..`; a `:` would be a stream
/// name on NTFS), and no other save's —
/// the process id and a count of the process's saves, so two servers of one
/// process saving into one directory never write one file.
fn partial_path(path: &Path) -> PathBuf {
    static SAVES: AtomicU64 = AtomicU64::new(0);
    let n = SAVES.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(
        ".bloomery-slot-{}-{n}..partial",
        std::process::id()
    ))
}

/// How many names a save tries when the partial's name is taken (a stale partial of an earlier process
/// with this id, as in a container where every server is process 1).
const PARTIAL_TRIES: u32 = 16;

/// The partial file of a save to `path`, made private and exclusive under the first of the names
/// `next_name` gives that is free: a name taken is a stale partial of an earlier process, left alone for
/// the sweep ([`crate::cachefile::sweep_partials`]) to remove.
fn open_partial(mut next_name: impl FnMut() -> PathBuf) -> Result<(PathBuf, File), StateError> {
    let mut tries = 0;
    loop {
        let partial = next_name();
        match os::open_private(&partial, true) {
            Ok(file) => return Ok((partial, file)),
            Err(os::OsError::Io(e))
                if e.kind() == io::ErrorKind::AlreadyExists && tries < PARTIAL_TRIES =>
            {
                tries += 1;
            }
            Err(e) => return Err(StateError::Io(io::Error::from(e))),
        }
    }
}

/// `path` must not name a symbolic link or anything but a regular file: a slot file is replaced by a
/// rename, which would drop a link someone put there for the file to be written through or to hide.
fn refuse_link(path: &Path) -> Result<(), StateError> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => Err(StateError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is a symbolic link; a slot is never saved through one",
                path.display()
            ),
        ))),
        Ok(m) if !m.is_file() => Err(StateError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", path.display()),
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// What a prompt's opening kept ([`Gen::open`]): the positions the cache
/// keeps of it, where its prompt call starts, and the wall time of the cache's
/// work (`cache_ms`), to which that ahead of its calls is added.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    pub cache_n: usize,
    cache_ms: f64,
    /// A named cache the engine would not take back for the request
    /// ([`Timings::cache_refused`]).
    refused: Option<&'static str>,
}

/// A prompt the engine thread runs a call a round, between the other busy
/// slots' decode rounds ([`Pace`], [`Gen::plan`]): its prompt call cut where
/// the engine asks at its messages ([`Slot::marked_cuts`]), and each of those
/// calls cut again. On a quantum's grid ([`quantum_end`]) the cuts follow
/// from the prompt and what the cache kept, whatever the load, and each is
/// one the quantum makes bit-neutral, so the request's bits are those of the
/// prompt run in one go. At the engine's own passes the engine names each cut
/// when the part before it has run ([`Slot::part_end`]), and the request's
/// bits are as [`Engine::prompt_passes`] says.
pub(crate) struct Prompt {
    ids: Vec<u32>,
    /// The prompt's images, each riding the call that holds its span: the
    /// quantum does not cut inside a span.
    media: Vec<MediaFeed>,
    kept: Kept,
    /// The prompt call's message starts, each call handed those that fall in
    /// it ([`Engine::prefill_marked`]).
    marks: Vec<usize>,
    /// The engine's cuts at the messages, which the prompt call's note names
    /// as an uninterrupted call's does: another cut keeps nothing more.
    cuts: Vec<usize>,
    pace: Pace,
    /// Where the calls run so far ended; what the cache kept before the first.
    at: usize,
    progress: bool,
    /// The idle slots emptied ahead of a call of it ([`Slot::idle_first`]).
    emptied: Vec<usize>,
}

impl Prompt {
    /// The end of the next call: at most the next of the engine's cuts at the
    /// messages, or the prompt call's end, `n - 1`.
    fn next_end(&self, slot: &mut Slot) -> Result<usize, EngineError> {
        let last = |u: &&usize| **u <= self.at;
        let from = (self.cuts.iter().rfind(last)).map_or(self.kept.cache_n, |&u| u);
        let end = (self.cuts.iter().find(|&&u| u > self.at)).map_or(self.ids.len() - 1, |&u| u);
        match self.pace {
            Pace::Grid(q) => Ok(quantum_end(self.at, end, &self.media, q.get())),
            Pace::Passes(_) => slot.part_end(from..end, self.at, &self.media, &self.marks),
        }
    }

    /// Whether the slot may stand between two parts of a call, whose request
    /// ends with [`Slot::end_parts`].
    pub(crate) fn in_parts(&self) -> bool {
        matches!(self.pace, Pace::Passes(_))
    }
}

/// The part `at..end` of a prompt call as the engine takes it: the feeds of
/// the image spans it holds (of `media`, the prompt's feeds), at its own
/// positions, and the prompt call's `marks` that fall in it, past `at` and up
/// to its end. A part that would cut a span is the server's error: the cache
/// and the prompt's last position never lie inside one.
fn call_parts(
    at: usize,
    end: usize,
    media: &[MediaFeed],
    marks: &[usize],
) -> Result<(Vec<MediaFeed>, Vec<usize>), EngineError> {
    let mut feeds = Vec::new();
    for f in media {
        let s = f.span();
        if s.end() <= at || s.at >= end {
            continue;
        }
        if s.at < at || s.end() > end {
            return Err(EngineError(format!(
                "the prompt call {at}..{end} cuts the image span {}..{}",
                s.at,
                s.end()
            )));
        }
        feeds.push(MediaFeed {
            at: s.at - at,
            ..f.clone()
        });
    }
    let inside = (marks.iter().copied())
        .filter(|&u| at < u && u <= end)
        .collect();
    Ok((feeds, inside))
}

/// The end of the next call of a run of positions `at..end` fed on the grid
/// of a quantum `q` ([`Engine::prompt_quantum`]): the first multiple of `q`
/// past `at` that lies before `end` and inside no image span of `media`, when
/// more than `q` positions are left; `end` otherwise. The grid is the
/// positions', so every cut falls on the same positions whatever the call
/// started at, and a span never crosses calls.
fn quantum_end(at: usize, end: usize, media: &[MediaFeed], q: usize) -> usize {
    if end - at <= q {
        return end;
    }
    let inside = |u: usize| {
        media
            .iter()
            .map(MediaFeed::span)
            .any(|s| s.at < u && u < s.end())
    };
    (at / q + 1..)
        .map(|j| j * q)
        .take_while(|&u| u < end)
        .find(|&u| !inside(u))
        .unwrap_or(end)
}

/// What a generation needs next ([`Gen::pump`]).
pub(crate) enum Need {
    /// One step from this id: [`Engine::next`], or a row of
    /// [`Engine::step_slots`], whose answer goes to [`Gen::stepped`].
    Step(u32),
    /// One drafted pass from this id ([`Engine::advance`] into
    /// [`Gen::kept_mut`]), whose count goes to [`Gen::advanced`].
    Advance(u32),
    /// One drafted pass of a request that samples from this id:
    /// [`Gen::advance_sampled`] when its slot is the round's only busy one,
    /// beside another a row of [`Engine::advance_slots`] ([`Gen::pass_row`]).
    Sampled(u32),
    /// A run of ids the program fixes, fed as a call of [`Engine::prefill`]
    /// ([`Gen::fill`]): the engine thread runs it like a prompt's call, and
    /// the request's [`Need::Step`] follows. It is never part of a step.
    Fill,
    /// Nothing more: [`Gen::finish`] ends it.
    Done,
}

/// The fewest ids a run is fed as a call: below it the steps cost the same,
/// and a seat may route one id to its step path.
pub(crate) const MIN_FILL: usize = 2;

/// A run of fixed ids being fed ([`Need::Fill`]).
struct Span {
    /// The ids the calls feed: the id just taken, then the run but its last
    /// id, which the step that follows feeds.
    feed: Vec<u32>,
    fed: usize,
    /// The run: the ids the loop takes next.
    run: Vec<u32>,
    /// Whether the span's last call steps the run's last id too
    /// ([`Engine::next_after`]): `feed` then holds the whole run after the id
    /// just taken.
    close: bool,
}

/// The longest cycle the loop guard looks for, in ids.
const LOOP_PERIOD_MAX: usize = 1024;

/// The fewest ids in a row a loop repeats: each of the span's last ids equals
/// the id one period before it, over this many ids and one whole period.
const LOOP_RUN_MIN: usize = 256;

/// The loop guard's state over the open think span: for each period `p` from
/// 1 to [`LOOP_PERIOD_MAX`], how many of the span's last ids in a row equal
/// the id `p` before them. A run that reaches [`LOOP_RUN_MIN`] and `p` is a
/// loop: the span ends in two whole copies of a `p`-id cycle at least, and
/// [`LOOP_RUN_MIN`] ids or more repeat. One taken id costs a compare a period.
struct Repeats {
    /// Where the span's ids start among the generated ids.
    from: usize,
    /// The run of period `p` at `p - 1`.
    runs: Vec<usize>,
}

impl Repeats {
    fn new() -> Repeats {
        Repeats {
            from: 0,
            runs: vec![0; LOOP_PERIOD_MAX],
        }
    }

    /// Whether the span's ids `span`, after its last id is taken, end in a
    /// loop.
    fn looped(&mut self, span: &[u32]) -> bool {
        let Some((&last, before)) = span.split_last() else {
            return false;
        };
        for (p, run) in (1..=before.len()).zip(self.runs.iter_mut()) {
            if before[before.len() - p] != last {
                *run = 0;
                continue;
            }
            *run += 1;
            if *run >= LOOP_RUN_MIN.max(p) {
                return true;
            }
        }
        false
    }
}

/// The think span's state in [`Gen`], on a request with a budget or the loop
/// guard: the budget left while the span is open, the span's close detection
/// over the generated text (the output's own split is api-side; this instance
/// only decides when the span closes), the ids of the close, `at` naming the
/// next of them the loop force-feeds — `close.len()` while the budget holds —
/// and the loop guard's [`Repeats`].
struct Think {
    /// Budget left, `usize::MAX` without one; the id whose text opens a
    /// model-opened span and the id whose text closes the span do not spend.
    left: usize,
    split: ThinkSplit,
    close: Vec<u32>,
    at: usize,
    /// The loop guard, `None` on a request that did not ask for it.
    repeats: Option<Repeats>,
}

impl Think {
    /// A budget of `left` generated ids (`None`: no budget) over the span
    /// `split` reads, `close` the ids of its close tag, and the loop guard
    /// when `guard`; at 0 the close is forced from the first taken id inside
    /// the span, which for a model-opened span is the first after its start
    /// tag.
    fn new(split: ThinkSplit, left: Option<usize>, close: Vec<u32>, guard: bool) -> Think {
        let n = close.len();
        let left = left.unwrap_or(usize::MAX);
        Think {
            left,
            split,
            close,
            at: if left == 0 { 0 } else { n },
            repeats: guard.then(Repeats::new),
        }
    }

    /// Whether a close id is queued to force: the budget spent with the span
    /// open — a span the model may still open forces nothing.
    fn forcing(&self) -> bool {
        self.split.in_span() && self.at < self.close.len()
    }

    /// The next close id to force.
    fn next_forced(&mut self) -> Option<u32> {
        self.forcing().then(|| {
            let id = self.close[self.at];
            self.at += 1;
            id
        })
    }
}

/// One request's generation on its slot, run a call at a time so the engine
/// thread can step several slots' generations in one engine call. `ids` is
/// non-empty and shorter than the context. [`Gen::timings`] are filled even
/// when the sink failed midway (the caller's counters still see the work
/// done). A request that reads no row ([`Pick::reads_rows`]) never asks the
/// engine for its logits; one that does takes them from its steps' rows or
/// its passes' verified rows ([`passes_of`]). `tick` sees the timings
/// after every generated token.
pub(crate) struct Gen {
    n: usize,
    ctx_max: usize,
    /// What takes each generated id from its row, the request's own.
    pick: Pick,
    /// Where the pick is while a pass holds it, and an empty one between
    /// passes ([`Gen::lend`]); and the sampler a pass is lent, whose every
    /// draw asks the pick there.
    lent: Arc<Mutex<Pick>>,
    draw: Option<Sampler>,
    /// Whether a pass of several slots holds the pick, from its row's making
    /// ([`Gen::pass_row`]) to the round's count ([`Gen::advanced`]).
    lending: bool,
    /// The most of a row's best logits the request's own draw reads
    /// ([`best_read`]), which a pass asks for where its first id is that
    /// draw's ([`Gen::pass_best`]).
    best: Option<usize>,
    stops: Vec<u32>,
    /// The engine's logits row, or empty on a request that reads none.
    logits: Vec<f32>,
    tim: Timings,
    /// The draft's counts by depth ([`book_depths`]): their sums are the
    /// timings' `draft_n` and `draft_n_accepted`. Kept apart from the
    /// timings, which every event copies.
    depths: Vec<Depth>,
    t1: Instant,
    budget: usize,
    scan: StopScan,
    dec: Box<dyn Decoder>,
    /// The vocabulary, for which generated ids are special.
    vocab: Arc<dyn Tokenizer>,
    /// Where a special id's text is in the scan's text, ascending: byte
    /// offset and byte length.
    specials: Vec<(usize, usize)>,
    generated: Vec<u32>,
    /// The ids a draw sees, in order: the prompt's tail (its last
    /// `history_window` ids, as much of the prompt as there is), then the
    /// latest generated ids, trimmed to keep at most `2 * history_window`
    /// elements so long generations never copy an unbounded history into passes.
    history: Vec<u32>,
    /// The longest suffix of `history` any active sampler stage can read.
    history_window: usize,
    stop: StopKind,
    stopping_word: String,
    truncated: bool,
    /// A pass's rows; 1 steps.
    rows: usize,
    /// Whether a pass starts only in a watch's free text
    /// ([`Passes::FreeText`]).
    free_only: bool,
    /// Whether the last step also launched the step of the id it answered
    /// ([`Slot::next_ahead`]): the engine holds that id, and no call feeds it
    /// again.
    fed_ahead: bool,
    /// The engine's declaration ([`Engine::steps_answer_tail`]): a pass starts
    /// only while the request's own budget holds its `rows`.
    tail_steps: bool,
    /// The last pass's kept tokens, and how many of them the loop has taken.
    kept: Vec<u32>,
    taken: usize,
    /// The program's refusal of a pass's row past its first, returned once
    /// the ids before it, all `kept` holds, are taken and the loop asks for
    /// that pick: a stop or a token limit among them leaves it unread.
    refused_after: Option<StepError>,
    /// A watch's refusal of the text an id it took wrote, returned once that
    /// id is taken, a token limit that ends the request on it included; one
    /// drafted behind ids still to be taken waits for them, and a stop among
    /// them drops it.
    refused_text: Option<StepError>,
    /// The copy of the history a sampled pass lends the engine
    /// ([`Slot::advance_sampled`]), kept for its capacity.
    lent_history: Vec<u32>,
    /// The token the loop takes next; `None` once there is none.
    tok: Option<u32>,
    /// The think-span budget and loop guard, `None` on a request with neither
    /// (or whose prompt closed the span) and once the span closed.
    think: Option<Think>,
    /// The chat parser's splitter of the span as it stood before any output, for the one read
    /// at the end of a sequence that the model ended ([`Gen::span_open_chars`]); `None` on a
    /// request whose output is not split.
    think_probe: Option<ThinkSplit>,
    /// Whether the request takes the jump arm: it follows a program that waits
    /// for no call of the model's own, asks for no probabilities, has no think
    /// budget and no penalty, and the server has the arm on.
    jump: bool,
    /// The run being fed, `None` between runs.
    span: Option<Span>,
    /// The answer's lead the prompt call carried ([`Gen::take_lead`]).
    lead: Vec<u32>,
    /// The stop id a jump-arm answer ends with once the program is spent
    /// and nothing it fixes is left ([`Gen::tail_id`]): the vocabulary's end
    /// of sequence, `None` when its stops do not hold it (the stop is then
    /// picked from a row).
    end: Option<u32>,
    /// Whether the answer is in its tail: every id left is the program's or
    /// [`Gen::end`], taken without an engine call.
    tail: bool,
}

/// The most of a row's best logits a request of `p` picks its pass's ids
/// from ([`Engine::advance_sampled`]'s `best`): its sampler's
/// ([`SamplingParams::best_read`]) or a greedy request's argmax, plus each
/// id its `bias` lowers, which can make room among the best for the next.
/// `None`, the whole row, for a request that asks for probabilities or whose
/// program's decisions are read as evidence, and for a bias that raises an id,
/// which can come from anywhere in the row. It is the draw's in free text; a
/// program's pick reads [`Gen::pass_best`].
fn best_read(p: &GenParams, bias: &Bias, greedy: bool) -> Option<usize> {
    let raises = bias.add.iter().any(|&(_, b)| b > 0.0);
    let evidence = p.constraint.as_ref().is_some_and(Constraint::reads_rows);
    if p.logprobs.is_some() || evidence || p.script.is_some() || raises {
        return None;
    }
    let k = if greedy { 1 } else { p.sampling.best_read()? };
    Some(k + bias.add.len() + bias.banned.len())
}

/// The sampler a request of `p` draws with, `None` for a greedy one, or the
/// factory's refusal of its parameters. A penalized request at temperature 0
/// takes the sampler's argmax after the penalties, as llama-server's chain
/// does; only an unpenalized one is greedy.
pub(crate) fn sampler_of(
    factory: &SamplerFactory,
    p: &GenParams,
) -> Result<Option<Sampler>, SamplerRefused> {
    p.sampling.draws().then(|| factory(&p.sampling)).transpose()
}

impl Gen {
    /// A generation of `p` for a prompt of `n` ids on `slot`'s engine, drawing
    /// with `sampler` ([`sampler_of`]); nothing runs yet.
    pub(crate) fn new(slot: &Slot, sampler: Option<Sampler>, n: usize, p: &GenParams) -> Gen {
        let stops = slot.vocab.stops();
        let end = Some(slot.vocab.eos()).filter(|e| stops.contains(e));
        let bias = Bias {
            add: p.logit_bias.clone(),
            banned: if p.ignore_eos {
                stops.clone()
            } else {
                Vec::new()
            },
        };
        let greedy = sampler.is_none();
        let best = best_read(p, &bias, greedy);
        // A program or script filter picks from its own biased copy of the row ([`Pick::choose`]).
        let sampler = if bias.is_empty() || p.constraint.is_some() || p.script.is_some() {
            sampler
        } else {
            Some(biased(sampler, bias.clone()))
        };
        let open = p.think_entry == ThinkEntry::Open;
        let (walk, held) = match &p.constraint {
            // A forced call and a watched one both wait for the model's own
            // close of a span the prompt left open; a watched call waits for
            // a span the model may still open too, an opener inside its own
            // span reasoning as the parser reads it.
            Some(c)
                if c.follows_reasoning()
                    && (open || (p.think_entry == ThinkEntry::MayOpen && c.waits_for_call())) =>
            {
                (None, Some(Walk::new(c, false)))
            }
            c => (c.as_ref().map(|c| Walk::new(c, open)), None),
        };
        // The span's split the loop's think tracker reads, and a watch's pick
        // while its program is held: both end the span at one id.
        let split = || {
            p.think_split.clone().unwrap_or_else(|| {
                ThinkSplit::for_entry_with(p.think_entry, p.think).reading_specials(&*slot.vocab)
            })
        };
        let free = p
            .constraint
            .as_ref()
            .filter(|c| c.waits_for_call())
            .map(|_| FreeText {
                dec: slot.vocab.decoder(),
                vocab: Arc::clone(&slot.vocab),
                split: held.is_some().then(split),
            });
        let script = p.script.as_ref().map(|active| {
            ScriptGuard::new(
                active,
                Arc::clone(&slot.vocab),
                p.think_entry,
                p.think,
                p.think_split.clone(),
            )
        });
        let mut pick = Pick {
            sampler,
            bias,
            script,
            greedy,
            probs: p.logprobs.as_ref().map(Ask::collector),
            walk,
            held,
            free,
            biased_row: Vec::new(),
            masked: Vec::new(),
            answered: 0,
            partial: false,
            cut: false,
            open: false,
            lists: best.is_some() && p.logit_bias.is_empty(),
            n_vocab: slot.vocab.n_vocab(),
            best: Vec::new(),
            refused: None,
        };
        // A greedy request that changes no row reads the logits only for the
        // probabilities it asked for, or to pick among the ids its program
        // allows.
        let reads = pick.reads_rows();
        // A forced call's program is handed over by the loop's think tracker
        // ([`Gen::spend`]); a watch's own pick reads its span's close.
        let holds = pick.held.as_ref().is_some_and(|w| !w.waiting());
        let logits = vec![0.0f32; if reads { slot.vocab.n_vocab() } else { 0 }];
        let engine_rows = slot.engine.advance_rows();
        let passes = passes_of(&mut pick, slot.engine.as_ref());
        let steps = passes == Passes::Never;
        let rows = if steps { 1 } else { engine_rows };
        let draft_off = (engine_rows > 1 && steps).then(|| plain_why(p, greedy, &pick));
        struct LentPick(Arc<Mutex<Pick>>);
        impl SamplerDraw for LentPick {
            fn sample(&mut self, row: &[f32], history: &[u32]) -> u32 {
                relock(&self.0).answer(row, history, None, Row::Pass)
            }
            fn sample_whole(&mut self, row: &[f32], history: &[u32]) -> u32 {
                relock(&self.0).answer(row, history, None, Row::Whole)
            }
            fn reads_whole(&mut self) -> bool {
                relock(&self.0).reads_whole()
            }
            fn sample_best(&mut self, best: &[(u32, f32)], history: &[u32]) -> Option<u32> {
                relock(&self.0).answer_best(best, history)
            }
            fn takes_argmax(&self) -> bool {
                relock(&self.0).takes_argmax()
            }
            fn took(&mut self, argmax: u32) {
                relock(&self.0).took(argmax);
            }
            fn take_argmax(&mut self, argmax: u32) -> bool {
                relock(&self.0).take_argmax(argmax)
            }
            fn ends_pass(&mut self) -> bool {
                relock(&self.0).ends_pass()
            }
        }
        let lent = Arc::new(Mutex::new(Pick::default()));
        let draw: Sampler = Box::new(LentPick(Arc::clone(&lent)));
        Gen {
            n,
            ctx_max: slot.engine.ctx_max(),
            pick,
            lent,
            draw: Some(draw),
            lending: false,
            best,
            stops,
            logits,
            tim: Timings {
                draft_off,
                ..Timings::default()
            },
            depths: Vec::new(),
            t1: Instant::now(),
            budget: usize::try_from(p.n_predict).unwrap_or(usize::MAX),
            scan: StopScan::new(p.stop.clone()),
            dec: slot.vocab.decoder(),
            vocab: Arc::clone(&slot.vocab),
            specials: Vec::new(),
            generated: Vec::new(),
            history: Vec::new(),
            history_window: p.sampling.history_window(),
            stop: StopKind::Limit,
            stopping_word: String::new(),
            truncated: false,
            rows,
            free_only: passes == Passes::FreeText,
            fed_ahead: false,
            tail_steps: slot.engine.steps_answer_tail(),
            kept: Vec::with_capacity(rows),
            taken: 0,
            refused_after: None,
            refused_text: None,
            lent_history: Vec::new(),
            tok: None,
            think_probe: p.think_split.clone(),
            think: (p.reasoning_budget.is_some() || p.reasoning_loop || holds).then(|| {
                Think::new(
                    split(),
                    p.reasoning_budget,
                    slot.vocab.encode(p.think.close),
                    p.reasoning_loop,
                )
            }),
            // A think budget's forced close would compete with a run for the
            // ids after it, and a penalized draw reads the ids a run feeds
            // after it, so a request with either steps. So does a watched one,
            // whose call takes the engine calls it takes with nothing held.
            jump: slot.jump
                && p.constraint.as_ref().is_some_and(|c| !c.waits_for_call())
                && p.logprobs.is_none()
                && p.reasoning_budget.is_none()
                && !p.sampling.reads_history(),
            span: None,
            lead: Vec::new(),
            end,
            tail: false,
        }
    }

    /// The timings so far.
    pub(crate) fn timings(&self) -> &Timings {
        &self.tim
    }

    /// Books why the engine's draft is off for the sequence this request ends on
    /// ([`Slot::draft_off_of`]), for the timings the answer carries.
    pub(crate) fn note_draft_state(&mut self, why: Option<&'static str>) {
        self.tim.draft_state = why;
    }

    /// The draft's counts by depth so far, depth `d` at index `d - 1`.
    pub(crate) fn draft_depths(&self) -> &[Depth] {
        &self.depths
    }

    /// The buffer a pass's kept tokens go to.
    pub(crate) fn kept_mut(&mut self) -> &mut Vec<u32> {
        &mut self.kept
    }

    /// The logits buffer a step writes, or `None` on a greedy request and on
    /// a step whose token the program fixes, unless probabilities were asked.
    /// Nor does a greedy request that changes no row while its program is
    /// held, or while its watch waits in free text: its reasoning and its
    /// free text take the engine's argmax.
    pub(crate) fn logits_out(&mut self) -> Option<&mut [f32]> {
        let k = &mut self.pick;
        let script_active = k.script.as_ref().is_some_and(ScriptGuard::active);
        let unread = k.walk.as_mut().is_some_and(Walk::fixes)
            || (k.in_free_text() && k.greedy && k.bias.is_empty() && !script_active)
            || (k.greedy
                && k.sampler.is_none()
                && k.bias.is_empty()
                && k.walk.is_none()
                && k.held.is_none()
                && !script_active);
        if unread && k.probs.is_none() {
            return None;
        }
        out(&mut self.logits)
    }

    /// Whether this request's [`Need::Step`] can skip reading the full logits
    /// row unless the returned argmax `g` is moved by `bias` or `script`, or is
    /// no pick of its program ([`Gen::needs_logits_for`]): a greedy request with
    /// no logprobs whose next id is its program's ([`Pick::picks_from_best`]), or
    /// no program's (it follows none, or its watch waits) and whose
    /// `logit_bias` has no positive additions (e.g. `ignore_eos`, negative
    /// `logit_bias`, or greedy `output_lang`).
    fn deferred_logits_step(&mut self, supported: bool) -> bool {
        if !supported {
            return false;
        }
        let k = &mut self.pick;
        if k.greedy && k.picks_from_best() {
            return true;
        }
        k.greedy
            && k.probs.is_none()
            && ((k.walk.is_none() && k.held.is_none()) || k.watches())
            && k.refused.is_none()
            && k.bias.add.iter().all(|&(_, b)| b <= 0.0)
            && (!k.bias.is_empty() || k.script.as_ref().is_some_and(ScriptGuard::active))
    }

    /// Whether [`Gen::answer`] needs the full logits row to decide the token
    /// for engine argmax `g` when [`Gen::deferred_logits_step`] skipped reading
    /// it up front.
    fn needs_logits_for(&mut self, g: u32) -> bool {
        if self.think.as_ref().is_some_and(Think::forcing) {
            return false;
        }
        let k = &mut self.pick;
        if k.follows() {
            return !k.walk.as_mut().is_some_and(|w| w.settled_by(g));
        }
        k.bias.moves(g) || k.script.as_ref().is_some_and(|s| s.moves(g))
    }

    /// How this request's [`Need::Step`] goes to the engine: `None` as an
    /// [`Engine::next`]; `Some(ahead)` as an [`Engine::next_ahead`] for a
    /// greedy request that reads no row (a watch in its free text among
    /// them), changes none, forces no id and passes none, so the call that
    /// follows is the answer's step unless the request stops there; `ahead`
    /// while it would feed the answer, the budget and the cache holding one
    /// id past it.
    fn step_ahead(&mut self) -> Option<bool> {
        let k = &mut self.pick;
        let unread = !k.reads_rows() || k.takes_argmax();
        if !unread || !k.bias.is_empty() || self.think.is_some() || self.rows > 1 {
            return None;
        }
        let len = self.generated.len();
        Some(len + 1 < self.budget && self.n + len < self.ctx_max)
    }

    /// A [`Need::Step`] of `t` on the selected slot, the round's only call of
    /// it, and its answer taken: the answer's own step launched before the
    /// answer is read back where the engine serves this one slot
    /// ([`Gen::step_ahead`]; slots that take the engine in turns step
    /// plainly, a turn may end between two steps), its row read only once
    /// the argmax is known to move ([`Gen::deferred_logits_step`]), or a
    /// plain step. A watch's answer is launched ahead only on an engine that
    /// reads a step's row after it ran ([`Engine::last_logits`]): where the
    /// answer is its call opener, that launched step's row is the program's
    /// first, and this call takes the step, feeding nothing, and reads it.
    pub(crate) fn step(&mut self, slot: &mut Slot, t: u32) -> Result<(), CallError> {
        let late = slot.supports_deferred_logits();
        let fed = std::mem::take(&mut self.fed_ahead);
        let g = if let Some(ahead) = self.step_ahead() {
            let ahead = ahead && slot.slots() == 1 && (late || !self.pick.reads_rows());
            let (g, launched) = slot.next_ahead(t, ahead)?;
            self.fed_ahead = launched;
            g
        } else if fed {
            let (g, _) = slot.next_ahead(t, false)?;
            if let Some(row) = self.logits_out() {
                slot.last_logits(row)?;
            }
            g
        } else if self.deferred_logits_step(late) {
            let g = slot.next(t, None)?;
            if self.needs_logits_for(g) {
                slot.last_logits(&mut self.logits)?;
            }
            g
        } else {
            slot.next(t, self.logits_out())?
        };
        self.stepped(g);
        Ok(())
    }

    /// The id the loop takes for an engine answer `g`: the next forced close id
    /// while one is queued (the engine's answer is discarded — the loop never
    /// commits it, so nothing desyncs), else the request's pick from the row
    /// ([`Pick::choose`]). A request that asks for probabilities reads the
    /// row as the engine wrote it. A watch's refusal of the text the id
    /// wrote is returned once the id is taken ([`Gen::pump`]).
    fn answer(&mut self, g: u32) -> u32 {
        let forced = self.think.as_mut().and_then(Think::next_forced);
        let id = self
            .pick
            .answer(&self.logits, &self.history, forced, Row::Step(g));
        self.count_picks();
        if let Some((_, e, _)) = self.pick.refused.take_if(|(_, _, of)| *of == Refuses::Text) {
            self.refused_text = Some(e);
        }
        id
    }

    /// The program's pick counts into the jump arm's timings.
    fn count_picks(&mut self) {
        if let (Some(j), Some(walk)) = (self.tim.jump.as_mut(), self.pick.walk.as_ref()) {
            let picks = walk.picks();
            j.decisions = picks.decisions;
            j.free_steps = picks.free;
            j.overruled = walk.by_text().then_some(picks.overruled);
        }
    }

    /// Whether a close id is queued to force: the budget spent with the span
    /// still open.
    fn forcing(&self) -> bool {
        self.think.as_ref().is_some_and(Think::forcing)
    }

    /// The think budget left, `usize::MAX` with none: a pass keeps at most
    /// `rows` tokens and each spends, so it starts only while they all fit.
    fn think_left(&self) -> usize {
        self.think.as_ref().map_or(usize::MAX, |t| t.left)
    }

    /// The special ids' texts in `text`, the scan's text it last sent, as
    /// offsets into it with their lengths.
    fn sending(&self, text: &str) -> Vec<(usize, usize)> {
        let to = self.scan.sent();
        let from = to - text.len();
        let range = &self.specials[self.specials.partition_point(|&(at, _)| at < from)..];
        range
            .iter()
            .take_while(|&&(at, _)| at < to)
            .map(|&(at, len)| (at - from, len))
            .collect()
    }

    /// One taken id against the think budget and the loop guard: its text
    /// first — a piece that closes the span retires the tracker, the closing
    /// id spending nothing, and starts a held program; a piece that opens a
    /// model-opened span spends nothing either and starts the guard's span
    /// after it — then, only for a span already open, the count, which arms
    /// the forced close at zero, and the guard. Whether the guard found a
    /// loop, or the refusal of a close whose piece also wrote text past it
    /// that the held program did not pick.
    fn spend(
        &mut self,
        piece: Option<&str>,
        special: Option<(usize, usize)>,
        stop: Option<&str>,
    ) -> Result<bool, StepError> {
        let Some(t) = self.think.as_mut() else {
            return Ok(false);
        };
        if let Some(text) = piece {
            let s = t.split.push(text, special.as_slice());
            // The splitter sees even the stop scan's unsent prefix. At
            // handoff no unchosen text may remain there or in the decoder;
            // a matched stop discards the decoder tail instead of sending it.
            if self.pick.held.is_some()
                && (!s
                    .content
                    .trim_matches(crate::reasoning::is_space)
                    .is_empty()
                    || (s.closed && stop.is_none() && !self.dec.flush().is_empty()))
            {
                return Err(StepError::NoAllowed {
                    taken: self.generated.len(),
                    why: "the think span's close also wrote text outside the forced call's program"
                        .to_owned(),
                });
            }
            if s.closed || !s.content.is_empty() {
                self.think = None;
                let k = &mut self.pick;
                k.walk = k.walk.take().or_else(|| k.held.take());
                return Ok(false);
            }
            if s.opened {
                if let Some(r) = t.repeats.as_mut() {
                    r.from = self.generated.len();
                }
                return Ok(false);
            }
        }
        if !t.split.in_span() {
            return Ok(false);
        }
        if t.left > 0 {
            t.left -= 1;
            if t.left == 0 {
                t.at = 0;
            }
        }
        Ok(t.repeats.as_mut().is_some_and(|r| {
            let from = r.from;
            r.looped(&self.generated[from..])
        }))
    }

    /// The prompt on the selected slot: what the cache keeps of it (`held`),
    /// the rest fed — its images with it ([`Engine::prefill_media`]) — and
    /// the first token's logits read.
    #[cfg(test)]
    pub(crate) fn prompt(
        &mut self,
        slot: &mut Slot,
        held: &Held,
        media: &[MediaFeed],
        p: &GenParams,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    ) -> Result<(), GenError> {
        let kept = self.open(slot, held, p)?;
        self.prompt_whole(slot, &held.ids, media, kept, p, sink)
    }

    /// The prompt's opening on the selected slot: the engine told the reply
    /// the request may make, the cache brought to the longest prefix of
    /// `held` it keeps, a request that draws seeds its sampler's history
    /// with the prompt's tail, and on the jump arm the answer's lead taken
    /// from the walk ([`Gen::take_lead`]). No id of the prompt is fed yet.
    pub(crate) fn open(
        &mut self,
        slot: &mut Slot,
        held: &Held,
        p: &GenParams,
    ) -> Result<Kept, GenError> {
        // The history the draws read opens on the prompt's tail, the whole
        // prompt's last `history_window` ids (the penalties' window, or DRY's
        // if longer) — the cached part included, as llama-server feeds
        // `prompt.tokens` whole into the sampler.
        if self.pick.sampler.is_some() {
            self.history = prompt_tail(held, p.sampling.history_window());
        }
        // A request that passes has its first token from the prompt's step:
        // the passes make at most the rest.
        let passes = passes_of(&mut self.pick, slot.engine.as_ref()) != Passes::Never;
        slot.engine.will_reply(match usize::try_from(p.n_predict) {
            Ok(n) if passes => Some(n.saturating_sub(1)),
            Err(_) if passes => None,
            _ => Some(0),
        });
        self.take_lead();
        let t = Instant::now();
        let cache_n = slot.reuse(held, p.cache_prompt, p.cache_key.as_deref())?;
        Ok(Kept {
            cache_n,
            cache_ms: ms_since(t),
            refused: slot.refused.take(),
        })
    }

    /// The prompt after its opening in one go: `ids[cache_n..n-1]` fed as one
    /// call, cut where the engine asks at its messages, and the last id
    /// stepped. On the jump arm the call carries the answer's lead
    /// ([`Gen::take_lead`]).
    pub(crate) fn prompt_whole(
        &mut self,
        slot: &mut Slot,
        ids: &[u32],
        media: &[MediaFeed],
        mut kept: Kept,
        p: &GenParams,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    ) -> Result<(), GenError> {
        let rows = ids.len() + self.lead.len() - kept.cache_n;
        kept.cache_ms += slot.idle_first(rows, &mut Vec::new())?;
        let t0 = Instant::now();
        let ids = if self.lead.is_empty() {
            Cow::Borrowed(ids)
        } else {
            Cow::Owned([ids, &self.lead].concat())
        };
        let to = ids.len() - 1;
        let Marks { marks, cuts } = slot.marked_cuts(&ids, media, kept.cache_n, to)?;
        let mut first = kept.cache_n;
        for &u in &cuts {
            slot.prefill_range(&ids[first..u], (first, ids.len()), media, &marks)?;
            first = u;
        }
        slot.note_split(kept.cache_n, to, cuts);
        self.close(
            slot,
            (&ids[first..], first, media, &marks),
            kept,
            t0,
            p.return_progress,
            sink,
        )
    }

    /// The fixed ids that open the answer, which the jump arm's prompt call
    /// carries: the walk's run from its start, at most the ids the request
    /// may generate but one and the positions the cache holds past the
    /// prompt (the step arm feeds the run's `i`-th id at position `n + i`
    /// while it has generated `i + 1 < n_predict` ids and `n + i + 1 <=
    /// ctx_max`), and only when the program goes on past it: the close's
    /// step of its last id gives the row the next pick reads. Empty
    /// otherwise. The lead is held in [`Gen::lead`]; the walk stands past it.
    fn take_lead(&mut self) {
        self.lead.clear();
        if !self.jump {
            return;
        }
        let room = self
            .budget
            .saturating_sub(1)
            .min(self.ctx_max.saturating_sub(self.n));
        let Some(walk) = self.pick.walk.as_mut() else {
            return;
        };
        let mut ahead = walk.ahead();
        let Ok(run) = ahead.forced_run(room) else {
            return;
        };
        if run.is_empty() || ahead.spent() {
            return;
        }
        *walk = ahead;
        if let Some(s) = self.pick.script.as_mut() {
            for &id in &run {
                s.observe(id);
            }
        }
        self.lead = run;
    }

    /// How many ids of the answer's lead the prompt call carries
    /// ([`Gen::take_lead`], taken at [`Gen::open`]).
    pub(crate) fn lead_len(&self) -> usize {
        self.lead.len()
    }

    /// The prompt after its opening as calls the engine thread runs one a
    /// round ([`Gen::prompt_call`]), its prompt call cut where the engine asks
    /// at its messages and each of those calls by `pace` ([`Prompt`]). No call
    /// runs here; from here the timings carry the prompt so far. On the jump
    /// arm the calls carry the answer's lead ([`Gen::take_lead`]), as
    /// [`Gen::prompt_whole`]'s do.
    pub(crate) fn plan(
        &mut self,
        slot: &mut Slot,
        mut ids: Vec<u32>,
        media: Vec<MediaFeed>,
        kept: Kept,
        pace: Pace,
        progress: bool,
    ) -> Result<Prompt, GenError> {
        let t = Instant::now();
        ids.extend_from_slice(&self.lead);
        let to = ids.len() - 1;
        let Marks { marks, cuts } = slot.marked_cuts(&ids, &media, kept.cache_n, to)?;
        self.tim = Timings {
            prompt_ms: ms_since(t),
            draft_off: self.tim.draft_off,
            n_ctx: self.ctx_max,
            n_past: kept.cache_n,
            cache_n: kept.cache_n,
            cache_ms: kept.cache_ms,
            cache_refused: kept.refused,
            n_prompt: self.n,
            ..Timings::default()
        };
        Ok(Prompt {
            ids,
            media,
            kept,
            marks,
            cuts,
            pace,
            at: kept.cache_n,
            progress,
            emptied: Vec::new(),
        })
    }

    /// The next call of `p` on the selected slot; true while calls remain.
    /// Every call but the first follows an empty text event, which fails as a
    /// token's text does once the client is gone, so a request whose client
    /// left ends between its calls. The last call notes the engine's cuts at
    /// the messages, as the prompt run in one go does, and steps the prompt's
    /// last id ([`Gen::close`]).
    pub(crate) fn prompt_call(
        &mut self,
        slot: &mut Slot,
        p: &mut Prompt,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    ) -> Result<bool, GenError> {
        let from = p.at;
        if from > p.kept.cache_n {
            sink(Event::Text("", &[], &self.tim))?;
        }
        p.kept.cache_ms += slot.idle_first(p.ids.len() - from, &mut p.emptied)?;
        self.tim.cache_ms = p.kept.cache_ms;
        let t = Instant::now();
        let to = p.next_end(slot)?;
        p.at = to;
        if to < p.ids.len() - 1 {
            // Until the last call the slot holds part of this prompt, and the
            // length of the one before says nothing of what it holds, however
            // the request ends from here.
            slot.prompts[slot.cur] = 0;
            slot.prefill_range(&p.ids[from..to], (from, p.ids.len()), &p.media, &p.marks)?;
            self.tim.prompt_ms += ms_since(t);
            self.tim.prompt_n = to.min(self.n) - p.kept.cache_n;
            self.tim.n_past = to;
            return Ok(true);
        }
        slot.note_split(p.kept.cache_n, to, std::mem::take(&mut p.cuts));
        self.close(
            slot,
            (&p.ids[from..], from, &p.media, &p.marks),
            p.kept,
            t,
            p.progress,
            sink,
        )?;
        Ok(false)
    }

    /// The prompt's end: its last call `call` (the ids, their first position,
    /// the prompt's feeds and the prompt call's marks) fed with the step of
    /// its last id ([`Slot::close_call`]), and the first token's logits read, its
    /// timings, its event and the first token in hand: the lead the call
    /// carried ([`Gen::take_lead`]) then the pick from that row, in hand as a
    /// pass's tokens are. Its engine time is what the timings hold of it
    /// (nothing for a prompt run in one go) and the time since `t`.
    fn close(
        &mut self,
        slot: &mut Slot,
        call: Call<'_>,
        kept: Kept,
        t: Instant,
        progress: bool,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    ) -> Result<(), GenError> {
        let n = self.n;
        let greedy = slot.close_call(call, self.logits_out())?;
        slot.prompts[slot.cur] = n;
        self.tim = Timings {
            prompt_n: n - kept.cache_n,
            prompt_ms: self.tim.prompt_ms + ms_since(t),
            draft_off: self.tim.draft_off,
            n_ctx: self.ctx_max,
            n_past: slot.held.len(),
            cache_n: kept.cache_n,
            cache_ms: kept.cache_ms,
            cache_refused: kept.refused,
            n_prompt: n,
            jump: (self.pick.walk.is_some() || self.pick.held.is_some()).then(|| Jump {
                arm: self.jump,
                lead: self.lead.len(),
                ..Jump::default()
            }),
            ..Timings::default()
        };
        slot.prompt_seen(self.tim.prompt_n, self.tim.prompt_ms);
        self.t1 = Instant::now();
        if progress {
            sink(Event::Prompt(&self.tim))?;
        }
        if self.budget > 0 {
            let first = self.answer(greedy);
            if self.lead.is_empty() {
                self.tok = Some(first);
            } else {
                self.kept.clone_from(&self.lead);
                self.kept.push(first);
                self.tok = Some(self.kept[0]);
                self.taken = 1;
            }
        }
        Ok(())
    }

    /// Takes the tokens in hand, one at a time, until the generation stops or
    /// needs the engine.
    pub(crate) fn pump(
        &mut self,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
        tick: &mut dyn FnMut(&Timings),
    ) -> Result<Need, GenError> {
        if let Some((_, e, _)) = self.pick.refused.take() {
            return Err(e.into());
        }
        if let Some(span) = &self.span {
            // A run fed in calls of a quantum asks the sink between them, as
            // a prompt's calls do: a client that went away ends the
            // generation, not the run.
            if span.fed > 0 {
                sink(Event::Text("", &[], &self.tim))?;
            }
            return Ok(Need::Fill);
        }
        while let Some(tok) = self.tok.take() {
            if self.pick.bias.banned.contains(&tok) {
                return Err(GenError::Banned(tok));
            }
            self.generated.push(tok);
            if self.pick.sampler.is_some() && self.history_window > 0 {
                self.history.push(tok);
                if self.history.len() >= self.history_window.saturating_mul(2) {
                    let drop_n = self.history.len() - self.history_window;
                    self.history.drain(..drop_n);
                }
            }
            self.tim.predicted_n = self.generated.len();
            self.tim.predicted_ms = ms_since(self.t1);
            tick(&self.tim);
            if self.stops.contains(&tok) {
                // A forced call still held ends the span unnamed; a watched
                // one ends its reasoning as an unconstrained reply's span
                // does, the answer its own.
                if self.pick.held.as_ref().is_some_and(|w| !w.waiting()) {
                    return Err(GenError::Unclosed);
                }
                self.stop = StopKind::Eos;
                // The model's own end with the span still open: the reply is reasoning alone and
                // its finish reason `stop`, so the timings and the server's log say so.
                if let Some(chars) = self.span_open_chars() {
                    self.tim.think_open = true;
                    self.tim.think_chars = chars;
                }
                break;
            }
            let piece = self.dec.push(tok);
            let special = special_at(&*self.vocab, tok, piece.as_deref())?;
            if let Some((at, len)) = special {
                self.specials.push((self.scan.text().len() + at, len));
            }
            let before = self.scan.text().len();
            let pushed = match &piece {
                Some(piece) => self.scan.push(piece),
                None => Pushed {
                    send: String::new(),
                    stopped: None,
                },
            };
            // The think budget and the loop guard read the token's text
            // before it goes out, as far as a stop word keeps it, so a close
            // the held program refuses sends nothing past it, and a stop word
            // ends the generation before a loop does.
            let kept = self.scan.text().len().saturating_sub(before);
            let looped = self.spend(
                piece.as_deref().map(|p| &p[..kept]),
                special.filter(|&(at, len)| at + len <= kept),
                pushed.stopped.as_deref(),
            )? && pushed.stopped.is_none();
            // The token's text out. A request that asks for probabilities
            // sends an event a token, its value written first, the text
            // possibly empty; any other sends text alone, when there is some.
            if let Some(c) = self.pick.probs.as_mut() {
                let token = self.generated.len() - 1;
                c.take(tok, &pushed.send)
                    .map_err(|error| GenError::Logprobs { token, error })?;
            }
            if self.pick.probs.is_some() || !pushed.send.is_empty() {
                let specials = self.sending(&pushed.send);
                sink(Event::Text(&pushed.send, &specials, &self.tim))?;
            }
            if let Some(w) = pushed.stopped {
                self.stop = StopKind::Word;
                self.stopping_word = w;
                break;
            }
            if looped {
                self.stop = StopKind::Loop;
                break;
            }
            // A watch's refusal of the text this id wrote is returned once
            // the id is taken, a token limit that ends the request on it
            // included; one drafted behind ids still to be taken waits for them.
            if self.taken >= self.kept.len()
                && let Some(e) = self.refused_text.take()
            {
                return Err(e.into());
            }
            if self.generated.len() >= self.budget {
                break;
            }
            // While a close id is queued, every taken id is stepped into the
            // engine, whose context then carries the close text: a pass cannot
            // run (one starts only while the budget holds `rows`, below, and
            // keeps at most `rows`, so the budget spends at the earliest with
            // the pass's last kept token taken — none remains for the fast
            // path below to drop), and the context bound stops the forced ids
            // like any token.
            if self.forcing() {
                let (n, len) = (self.n, self.generated.len());
                if n + len > self.ctx_max {
                    self.truncated = true;
                    break;
                }
                return Ok(Need::Step(tok));
            }
            // The last pass evaluated this token already.
            if let Some(&t) = self.kept.get(self.taken) {
                self.taken += 1;
                self.tok = Some(t);
                continue;
            }
            // The program's refusal of the pick after the ids a pass kept is
            // asked for here only: a stop word or a token limit on them ends
            // the request first.
            if let Some(e) = self.refused_after.take() {
                return Err(e.into());
            }
            let (n, len) = (self.n, self.generated.len());
            // Feeding `tok` takes position n + len - 1; the cache holds ctx_max.
            if n + len > self.ctx_max {
                self.truncated = true;
                break;
            }
            // Where the step arm feeds `tok`, the jump arm's tail feeds
            // nothing: no row is read after the program's last pick.
            if let Some(next) = self.tail_id()? {
                self.tok = Some(next);
                continue;
            }
            if self.plan_span(tok) {
                return Ok(Need::Fill);
            }
            // A pass takes `rows` positions from there, and every token it
            // keeps spends the think budget: it starts only while the budget
            // holds them all, so no kept token spends past the cap. On an
            // engine that steps its answer's tail ([`Engine::steps_answer_tail`])
            // it starts only while the request's own budget holds them all
            // too, so no pass keeps a row past the answer's last id: the
            // sequence the answer leaves is the one its steps leave (its last
            // id never fed), however far the draft reached, and a request
            // that continues it answers the same bits whether the answer was
            // drafted or not; the ids left take one step each. A forced
            // call's held program steps until it takes over; a watch's pick
            // reads the span's close inside a pass. An engine that drafts
            // greedy requests alone passes a watch's free text and steps its
            // calls.
            if self.rows > 1
                && self.think_left() >= self.rows
                && (!self.tail_steps || self.budget.saturating_sub(len) >= self.rows)
                && n + len + self.rows - 1 <= self.ctx_max
                && self.pick.held.as_ref().is_none_or(Walk::waiting)
                && (!self.free_only || self.pick.takes_argmax())
            {
                return Ok(if self.pick.reads_rows() {
                    Need::Sampled(tok)
                } else {
                    Need::Advance(tok)
                });
            }
            return Ok(Need::Step(tok));
        }
        Ok(Need::Done)
    }

    /// The engine's answer `g` to a [`Need::Step`].
    pub(crate) fn stepped(&mut self, g: u32) {
        self.tim.n_past = self.n + self.generated.len();
        if let Some(j) = self.tim.jump.as_mut() {
            j.next_calls += 1;
        }
        self.tok = Some(self.answer(g));
    }

    /// The characters of reasoning the text so far holds when the think span is still open at
    /// its end, as the chat parser reads it ([`Gen::think_probe`], the same splitter fed the
    /// same text and special tokens); `None` when the request's output is not split or the span
    /// is closed, or never opened. One pass over the text, read once, where the model ended the
    /// sequence.
    fn span_open_chars(&self) -> Option<usize> {
        let split = self.think_probe.clone()?;
        span_open_chars_of(split, self.scan.text(), &self.specials)
    }

    /// The next id of a jump-arm answer whose every id left is the
    /// program's: the walk's fixed id, or [`Gen::end`] once the program is
    /// spent. The tail starts where no pick is left ahead (the walk fixes
    /// every id to the program's end) and the vocabulary names its stop;
    /// `None` before it, on the step arm and for free text. Every id of the
    /// tail is taken where the step arm would step the one before it, with
    /// the same bounds, so the answer is the step arm's but for the stop id:
    /// the step arm picks it from a row, the tail names it. A fixed id the
    /// walk refuses is the request's error, as a pick's is.
    fn tail_id(&mut self) -> Result<Option<u32>, StepError> {
        let (true, Some(end), Some(walk)) = (self.jump, self.end, self.pick.walk.as_mut()) else {
            return Ok(None);
        };
        if !self.tail {
            // A walk with no id fixed ahead that is not spent stands at a
            // pick or inside a free string: it has no run to look along.
            if !walk.fixes() && !walk.spent() {
                return Ok(None);
            }
            let mut ahead = walk.ahead();
            if !ahead.forced_run(usize::MAX).is_ok_and(|_| ahead.spent()) {
                return Ok(None);
            }
            self.tail = true;
        }
        let id = if walk.fixes() { walk.choose(&[])? } else { end };
        if let Some(j) = self.tim.jump.as_mut() {
            j.tail += 1;
        }
        Ok(Some(id))
    }

    /// Whether the ids the program fixes after `tok`, just taken, are fed as
    /// a call: [`MIN_FILL`] of them at least, and no more than the ids the
    /// request may still generate and the positions the cache has left. The
    /// run's ids are then taken from the walk and held in [`Gen::span`]. When
    /// the step arm would step the run's last id too (the request may
    /// generate past the run and the cache holds its position), the span's
    /// last call steps it: one [`Engine::next_after`] whose row is the next
    /// pick's.
    fn plan_span(&mut self, tok: u32) -> bool {
        if !self.jump {
            return false;
        }
        let Some(walk) = self.pick.walk.as_mut() else {
            return false;
        };
        if !walk.fixes() {
            return false;
        }
        let (n, len) = (self.n, self.generated.len());
        // The run's last id is fed by the step that follows, which must find
        // its position: the call's ids take positions n + len - 1 on.
        let room = (self.budget - len).min(self.ctx_max + 1 - n - len);
        let mut ahead = walk.ahead();
        let Ok(run) = ahead.forced_run(room) else {
            return false;
        };
        if run.len() < MIN_FILL {
            return false;
        }
        *walk = ahead;
        if let Some(s) = self.pick.script.as_mut() {
            for &id in &run {
                s.observe(id);
            }
        }
        let after = len + run.len();
        let close = after < self.budget && n + after <= self.ctx_max;
        let mut feed = Vec::with_capacity(run.len() + 1);
        feed.push(tok);
        feed.extend_from_slice(&run[..run.len() - usize::from(!close)]);
        if let Some(j) = self.tim.jump.as_mut() {
            j.spans += 1;
            j.span_ids += feed.len();
        }
        self.span = Some(Span {
            feed,
            fed: 0,
            run,
            close,
        });
        true
    }

    /// One call of the run being fed ([`Need::Fill`]): its ids, or those up
    /// to the next cut on the grid of `quantum` ([`quantum_end`], from the
    /// slot's position) when other slots are busy, fed as one
    /// [`Engine::prefill`] that books them, or as the [`Engine::next_after`]
    /// that steps the run's last id when it is the span's last call and the
    /// span closes ([`Gen::plan_span`]); the request's `n_past` is the slot's
    /// positions after each call. The call that ends the run puts the run in
    /// hand as a pass's tokens are: the loop takes them one at a time, then
    /// the pick from the closing row, or else the run's last id is the one
    /// the next [`Need::Step`] feeds.
    ///
    /// # Panics
    ///
    /// When no run is being fed: [`Gen::pump`] asks for this call only then.
    pub(crate) fn fill(
        &mut self,
        slot: &mut Slot,
        quantum: Option<NonZeroUsize>,
    ) -> Result<(), CallError> {
        let mut span = self.span.take().expect("a run being fed");
        let end = quantum.map_or(span.feed.len(), |q| {
            let at = slot.held.len();
            span.fed + quantum_end(at, at + span.feed.len() - span.fed, &[], q.get()) - at
        });
        let closing = span.close && end == span.feed.len();
        let ids = &span.feed[span.fed..end];
        let greedy = if closing {
            Some(slot.next_after(ids, self.logits_out())?)
        } else {
            let at = slot.held.len();
            let rest = span.feed.len() - span.fed;
            slot.prefill_range(ids, (at, at + rest), &[], &[])?;
            None
        };
        span.fed = end;
        self.tim.n_past = slot.held.len();
        if let Some(j) = self.tim.jump.as_mut() {
            if closing {
                j.next_after_calls += 1;
            } else {
                j.prefill_calls += 1;
            }
        }
        if end < span.feed.len() {
            self.span = Some(span);
            return Ok(());
        }
        self.kept = span.run;
        if let Some(g) = greedy {
            let picked = self.answer(g);
            self.kept.push(picked);
        }
        self.tok = Some(self.kept[0]);
        self.taken = 1;
        Ok(())
    }

    /// What a [`Need::Advance`] drafted; its tokens are in [`Gen::kept_mut`].
    /// The force is never armed here by [`Gen::pump`]'s pass gate: a pass
    /// starts only while the budget holds `rows` and keeps at most `rows`, so
    /// its first kept token is always there for the taking. A pass of several
    /// slots that held the pick ([`Gen::pass_row`]) gives it back here.
    pub(crate) fn advanced(&mut self, d: Drafted) {
        if std::mem::take(&mut self.lending) {
            self.take_back();
        }
        self.tim.book(d);
        book_depths(&mut self.depths, d);
        self.tim.n_past = self.n + self.generated.len() + self.kept.len() - 1;
        if let Some((at, e, of)) = self.pick.refused.take_if(|(at, _, _)| *at > 0) {
            self.kept.truncate(at);
            match of {
                Refuses::Row => self.refused_after = Some(e),
                Refuses::Text => self.refused_text = Some(e),
            }
        }
        self.tok = Some(self.kept[0]);
        self.taken = 1;
    }

    /// The row of a round that ran nothing ([`CallError::Full`]) comes back
    /// as it was before [`Gen::pass_row`]: the pick it held is the request's
    /// again, and the next round lends it anew.
    pub(crate) fn not_passed(&mut self) {
        if std::mem::take(&mut self.lending) {
            self.take_back();
        }
    }

    /// The most of a row's best logits the pick reads in the pass that
    /// starts now ([`Engine::advance_sampled`]'s `best`): the request's own
    /// draw's ([`Gen::best`]) in free text, a program's pick past the call opener
    /// asking for its row whole where those do not decide it
    /// ([`Pick::reads_whole`]). A pass that starts inside a program
    /// reads [`HELD_BEST`], and can go on past its close into free text, whose
    /// draw must find its own best among them: a request that reads more in free
    /// text, or whose program picks from no list, has whole rows there.
    fn pass_best(&mut self) -> Option<usize> {
        if !self.pick.follows() {
            return self.best;
        }
        let fits = self.pick.lists && self.best.is_some_and(|best| best <= HELD_BEST);
        fits.then_some(HELD_BEST)
    }

    /// The request's pick lent to a pass ([`Gen::lend`]) that reads at most
    /// `best` of each row's best logits, its count of rows answered from
    /// zero.
    fn lend_out(&mut self, best: Option<usize>) {
        self.pick.answered = 0;
        self.pick.cut = best.is_some();
        self.pick.partial = self.free_only;
        self.lend();
    }

    /// The request's pick into [`Gen::lent`], where every draw of the pass's
    /// sampler ([`Gen::draw`]) asks it, one draw a kept row.
    fn lend(&mut self) {
        std::mem::swap(&mut self.pick, &mut relock(&self.lent));
    }

    /// The pick back from [`Gen::lent`] once its pass is over, with what the
    /// pass's draws moved: the sampler's state, the program, the values held.
    fn take_back(&mut self) {
        self.lend();
        self.pick.partial = false;
        self.pick.cut = false;
        self.pick.open = false;
        self.count_picks();
    }

    /// A [`Need::Sampled`] pass from `last` on the selected slot
    /// ([`Slot::advance_sampled`]): the request's pick goes to the engine as
    /// the pass's sampler and comes back ([`Gen::lend`]), so the next step or
    /// pass picks on from where this one stopped, and the engine is lent the
    /// history a step's draw is given ([`Gen::answer`]): the prompt's tail
    /// then the generated ids. Its tokens are then in hand as an
    /// [`Engine::advance`] pass's, the loop adding each to the generated ids
    /// as it takes it.
    pub(crate) fn advance_sampled(&mut self, slot: &mut Slot, last: u32) -> Result<(), CallError> {
        let draw = self
            .draw
            .take()
            .expect("a request's pass sampler is back between passes");
        let best = self.pass_best();
        self.lend_out(best);
        let (d, draw) = slot.advance_sampled(
            last,
            &self.history,
            &mut self.lent_history,
            draw,
            best,
            &mut self.kept,
        );
        self.take_back();
        self.draw = Some(draw);
        self.advanced(d?);
        Ok(())
    }

    /// The row of a [`Need::Advance`] or a [`Need::Sampled`] pass from `last`
    /// in a round of several slots ([`Slot::advance_slots`]): the kept ids
    /// its `out`, and on a request that reads its rows its draw, the history
    /// and the sampler [`Gen::advance_sampled`] hands its pass, the pick lent
    /// until [`Gen::advanced`] takes the round's count.
    pub(crate) fn pass_row(&mut self, slot: usize, last: u32) -> SlotPass<'_> {
        let draw = if self.pick.reads_rows() {
            let best = self.pass_best();
            self.lend_out(best);
            self.lending = true;
            Some(SlotDraw {
                history: &self.history,
                sampler: &mut self.draw,
                best,
            })
        } else {
            None
        };
        SlotPass {
            slot,
            last,
            out: &mut self.kept,
            drafted: Drafted::default(),
            draw,
        }
    }

    /// The text still held, and the outcome. On a request that asks for
    /// probabilities, a generation that ended on an end-of-generation id
    /// writes that id's value here, with the held text as what it released,
    /// and sends it in an event of its own.
    pub(crate) fn finish(
        &mut self,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    ) -> Result<Outcome, GenError> {
        let mut rest = String::new();
        if self.stop != StopKind::Word {
            let tail = self.dec.end();
            let pushed = self.scan.push(&tail);
            rest = pushed.send;
            if let Some(w) = pushed.stopped {
                self.stop = StopKind::Word;
                self.stopping_word = w;
            } else {
                rest.push_str(&self.scan.finish());
            }
        }
        // `pump` takes the end-of-generation id without its text out: the one
        // generated id that can still lack its value here.
        let valued = match self.pick.probs.as_mut() {
            Some(c) => match self.generated.get(c.taken()) {
                Some(&eog) => {
                    let token = c.taken();
                    c.take(eog, &rest)
                        .map_err(|error| GenError::Logprobs { token, error })?;
                    true
                }
                None => false,
            },
            None => false,
        };
        if valued || !rest.is_empty() {
            let specials = self.sending(&rest);
            sink(Event::Text(&rest, &specials, &self.tim))?;
        }
        self.tim.predicted_ms = ms_since(self.t1);
        if let Some(s) = self.pick.script.as_ref() {
            self.tim.script_cut = s.cuts() + usize::from(s.mid_char());
        }
        let content = self.scan.text().to_owned();
        self.specials.retain(|&(at, _)| at < content.len());
        Ok(Outcome {
            content,
            specials: std::mem::take(&mut self.specials),
            tokens: std::mem::take(&mut self.generated),
            stop: self.stop,
            stopping_word: std::mem::take(&mut self.stopping_word),
            truncated: self.truncated,
            timings: self.tim.clone(),
        })
    }

    /// The whole generation on `slot` alone, its calls one at a time; a run
    /// of fixed ids is fed in calls cut on the quantum's grid, or whole.
    #[cfg(test)]
    #[allow(
        clippy::too_many_arguments,
        reason = "test driver: the arguments of the prompt and pump calls it chains"
    )]
    fn run(
        &mut self,
        slot: &mut Slot,
        held: &Held,
        media: &[MediaFeed],
        p: &GenParams,
        quantum: Option<NonZeroUsize>,
        sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
        tick: &mut dyn FnMut(&Timings),
    ) -> Result<Outcome, GenError> {
        self.prompt(slot, held, media, p, sink)?;
        loop {
            match self.pump(sink, tick)? {
                Need::Done => return self.finish(sink),
                Need::Step(t) => self.step(slot, t)?,
                Need::Advance(t) => {
                    let d = slot.advance(t, &mut self.kept)?;
                    self.advanced(d);
                }
                Need::Sampled(t) => self.advance_sampled(slot, t)?,
                Need::Fill => self.fill(slot, quantum)?,
            }
        }
    }
}

/// Runs one request on the slot alone ([`Gen`]); `timings_out` gets its
/// timings whether it ends or fails.
#[cfg(test)]
pub(crate) fn generate(
    slot: &mut Slot,
    factory: &SamplerFactory,
    ids: &[u32],
    p: &GenParams,
    sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    tick: &mut dyn FnMut(&Timings),
    timings_out: &mut Timings,
) -> Result<Outcome, GenError> {
    let (r, timings) = generate_in_quanta(slot, factory, ids, p, None, sink, tick);
    *timings_out = timings;
    r
}

/// [`generate`] with a run of fixed ids fed in calls cut on the quantum's
/// grid ([`quantum_end`]), as the worker feeds one beside other busy slots;
/// the timings come with the result.
#[cfg(test)]
pub(crate) fn generate_in_quanta(
    slot: &mut Slot,
    factory: &SamplerFactory,
    ids: &[u32],
    p: &GenParams,
    quantum: Option<NonZeroUsize>,
    sink: &mut dyn FnMut(Event<'_>) -> io::Result<()>,
    tick: &mut dyn FnMut(&Timings),
) -> (Result<Outcome, GenError>, Timings) {
    let sampler = sampler_of(factory, p).expect("the test's factory takes the request");
    let mut g = Gen::new(slot, sampler, ids.len(), p);
    let r = g.run(slot, &Held::from(ids.to_vec()), &[], p, quantum, sink, tick);
    (r, g.timings().clone())
}

/// The characters of reasoning `text` holds when the think span `split` reads is still open at its
/// end, as the chat parser reads it, and `None` when the span is closed or never opened. A tail the
/// splitter holds back for a close tag the text ended in the middle of (`</thi`) is reasoning, as
/// the reply's own `reasoning_content` carries it (an open span keeps it as reasoning,
/// [`ThinkSplit::finish`]), so it is counted: the span's state is read before the stream's end
/// releases the tail.
fn span_open_chars_of(
    mut split: ThinkSplit,
    text: &str,
    specials: &[(usize, usize)],
) -> Option<usize> {
    let mut reasoning = split.push(text, specials).reasoning;
    if !split.in_span() {
        return None;
    }
    reasoning.push_str(&split.finish().reasoning);
    Some(reasoning.chars().count())
}

#[cfg(test)]
mod tests {
    use super::{Depth, book_depths, open_partial, partial_path, prompt_tail};
    use crate::engine::{Drafted, StateError};
    use crate::media::{Held, ImageKey, MediaSpan};
    use crate::slotfile;
    use std::io;
    use std::path::{Path, PathBuf};

    /// A pass's draft counts land at their depths, a kept prefix's: three
    /// proposed and one kept, then two proposed and both kept, then a pass
    /// that proposed none, leave depths 1 to 3 at proposed 2, 2, 1 and kept
    /// 2, 1, 0.
    #[test]
    fn a_pass_books_its_draft_at_each_depth() {
        let mut depths = Vec::new();
        for (proposed, accepted) in [(3, 1), (2, 2), (0, 0)] {
            book_depths(&mut depths, Drafted { proposed, accepted });
        }
        let at = |proposed, accepted| Depth { proposed, accepted };
        assert_eq!(depths, vec![at(2, 2), at(2, 1), at(1, 0)]);
    }

    /// The penalties' prompt tail leaves an image span's positions out and
    /// keeps the last `n` of the rest, in order.
    #[test]
    fn prompt_tail_leaves_image_spans_out() {
        let span = |at, len| MediaSpan {
            at,
            len,
            key: ImageKey([0; 32]),
        };
        let held = Held {
            ids: vec![1, 2, 9, 9, 9, 3, 4, 9, 9, 5],
            media: vec![span(2, 3), span(7, 2)],
        };
        assert_eq!(prompt_tail(&held, 64), vec![1, 2, 3, 4, 5]);
        assert_eq!(prompt_tail(&held, 3), vec![3, 4, 5]);
        assert_eq!(prompt_tail(&held, 0), Vec::<u32>::new());
        let plain = Held::from(vec![7, 8, 9]);
        assert_eq!(prompt_tail(&plain, 2), vec![8, 9]);
    }

    /// A slot save keeps its old contract: a folder that refuses to sync is not a failed save (the file is
    /// there, whole), and a partial name that is taken (a stale one of an earlier process with this id) is
    /// left alone and the next name is used, 16 times, then the error names it. Mutants: the sync's error
    /// returned; the retry dropped; the stale partial removed or written through.
    #[test]
    fn a_slot_save_is_not_failed_by_a_folder_that_will_not_sync_and_retries_a_taken_partial() {
        use super::Slot;
        use crate::MockEngine;
        let dir = std::env::temp_dir().join(format!("bloomery-slot-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the folder");
        let mut slot = Slot::with_slots(Box::new(MockEngine::new(64)), 1);
        slot.prefill_range(&[1, 2, 3, 4], (0, 4), &[], &[])
            .expect("a prompt");
        let path = dir.join("kv.bin");
        let refuse = |_: &Path| Err(os::OsError::Io(io::Error::from(io::ErrorKind::Unsupported)));
        let (n, bytes) = slot.save_with(&path, refuse).expect("not a failed save");
        assert_eq!(n, 4);
        assert_eq!(std::fs::metadata(&path).expect("the file").len(), bytes);

        // The first two partial names are taken by stale files: the third is used, the stale ones stay.
        let names: Vec<PathBuf> = (0..3).map(|i| dir.join(format!("p{i}.partial"))).collect();
        for stale in &names[..2] {
            std::fs::write(stale, b"stale").expect("a stale partial");
        }
        let mut next = names.iter().cloned();
        let (got, file) = open_partial(|| next.next().expect("a name")).expect("the third name");
        drop(file);
        assert_eq!(got, names[2]);
        for stale in &names[..2] {
            assert_eq!(std::fs::read(stale).expect("kept"), b"stale");
        }
        // Past the tries the error is the refusal of the name.
        let taken = dir.join("taken.partial");
        std::fs::write(&taken, b"stale").expect("a stale partial");
        let e = open_partial(|| taken.clone()).expect_err("every name taken");
        assert!(
            matches!(&e, StateError::Io(e) if e.kind() == io::ErrorKind::AlreadyExists),
            "{e}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Two saves to one path write two partial files, neither of which a
    /// slot file can be named.
    #[test]
    fn partial_paths_are_distinct_per_save() {
        let path = Path::new("/slots/a.bin");
        let (a, b) = (partial_path(path), partial_path(path));
        assert_ne!(a, b, "two saves share the partial file {}", a.display());
        for p in [&a, &b] {
            assert_eq!(p.parent(), path.parent());
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .expect("a UTF-8 name");
            assert!(
                !slotfile::valid_filename(name),
                "{name} is a valid slot name"
            );
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use std::any::Any;
    use std::ops::Range;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use std::sync::atomic::Ordering::SeqCst;

    use super::{
        GenParams, NAMED_DROPPED, NAMED_KEPT, Outcome, Shared, Slot, Timings, generate, worth_a_cut,
    };
    use crate::api::logprobs::Ask;
    use crate::engine::{
        CacheNote, Decoder, Engine, EngineError, Flight, Landed, Pending, SamplingParams,
        SaveInFlight, Saved, SharedPrefix, StateError, Tokenizer,
    };
    use crate::media::{Held, MediaFeed};
    use crate::mock::{MockEngine, MockTokenizer, SaveStats};
    use crate::promptcache::Naming;
    use crate::reasoning::{ThinkEntry, ThinkTags};
    use crate::sampling;

    /// The mock vocabulary, whose `<｜User｜>` (id 2) opens a message.
    struct MarkTok(MockTokenizer);

    impl Tokenizer for MarkTok {
        fn encode(&self, text: &str) -> Vec<u32> {
            self.0.encode(text)
        }
        fn guard<'a>(&self, text: &'a str, mark: &str) -> std::borrow::Cow<'a, str> {
            self.0.guard(text, mark)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            self.0.encode_marked(text, mark)
        }
        fn decode(&self, ids: &[u32]) -> String {
            self.0.decode(ids)
        }
        fn decoder(&self) -> Box<dyn Decoder> {
            self.0.decoder()
        }
        fn bos(&self) -> Option<u32> {
            self.0.bos()
        }
        fn eos(&self) -> u32 {
            self.0.eos()
        }
        fn add_bos(&self) -> bool {
            self.0.add_bos()
        }
        fn n_vocab(&self) -> usize {
            self.0.n_vocab()
        }
        fn user_start(&self) -> Vec<u32> {
            vec![2]
        }
    }

    /// What a [`Probe`] saw: its notes, the length of every prefill call,
    /// the marks every prompt call's part was handed, and the states it took
    /// and took back.
    #[derive(Default)]
    struct Log {
        notes: Vec<CacheNote>,
        calls: Vec<usize>,
        marks: Vec<Vec<usize>>,
        /// What each request told [`Engine::will_reply`].
        replies: Vec<Option<usize>>,
        snapshots: usize,
        resumes: usize,
        /// The refusal every state handed back meets, set by a test when
        /// it wants one (in place of [`Probe::refuse`], which is [`StateError::Format`]).
        refusal: Option<fn() -> StateError>,
        /// Whether the engine answers [`Engine::snapshot_size`] (4 bytes a position).
        sizes: bool,
        /// Whether the copies [`Engine::snapshot_begin`] starts fail.
        copies_fail: bool,
        /// Whether they run when polled and fail when waited for: the copy that
        /// fails while a request that reached for its state waits for it.
        copies_fail_late: bool,
    }

    /// A copy that fails: what a named state made by [`Engine::snapshot_begin`]
    /// waits on when the engine's copy stream failed.
    struct CopyFails {
        /// Still running when polled: it fails only for one that waits.
        late: bool,
    }

    impl Flight for CopyFails {
        fn poll(&self) -> Result<Option<Landed>, StateError> {
            if self.late {
                return Ok(None);
            }
            Err(StateError::Io(std::io::Error::other(
                "probe: the copy failed",
            )))
        }
        fn wait(&self) -> Result<Landed, StateError> {
            Err(StateError::Io(std::io::Error::other(
                "probe: the copy failed",
            )))
        }
    }

    /// The mock engine under a cut rule like V4.1's CED hole: a position
    /// strictly inside a prompt call is not kept, and a cut there falls to the
    /// call's start. It caches its states (`budget` bytes) and, with `split`,
    /// cuts a prompt call at every mark it is offered; with `marked`, it
    /// keeps the marks a call is handed as positions inside that one call.
    struct Probe {
        inner: MockEngine,
        tok: Arc<MarkTok>,
        ctx: Vec<u32>,
        calls: Vec<Range<usize>>,
        budget: u64,
        split: bool,
        /// Cut one position past each mark instead: a defective engine.
        off_mark: bool,
        /// Keep the marks [`Engine::prefill_marked`] hands it.
        marked: bool,
        /// [`Engine::least_run`].
        least: usize,
        /// Refuse every state it is handed back.
        refuse: bool,
        /// How long each snapshot sleeps.
        snapshot_takes: Duration,
        log: Arc<Mutex<Log>>,
    }

    fn rule(n: usize, calls: &[Range<usize>]) -> (usize, Option<String>) {
        let mut k = n;
        let mut why = None;
        while let Some(c) = calls.iter().find(|c| c.start < k && k < c.end) {
            why = Some(format!("position {k} lies inside prompt call {c:?}"));
            k = c.start;
        }
        (k, why)
    }

    struct ProbeSaved {
        ctx: Vec<u32>,
        calls: Vec<Range<usize>>,
    }

    impl Saved for ProbeSaved {
        fn n_tokens(&self) -> usize {
            self.ctx.len()
        }
        fn n_bytes(&self) -> u64 {
            4 * self.ctx.len() as u64
        }
        fn keepable(&self, n: usize) -> usize {
            rule(n.min(self.ctx.len()), &self.calls).0
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl Probe {
        fn new(budget: u64, split: bool, log: &Arc<Mutex<Log>>) -> Probe {
            Probe {
                inner: MockEngine::new(4096),
                tok: Arc::new(MarkTok(MockTokenizer)),
                ctx: Vec::new(),
                calls: Vec::new(),
                budget,
                split,
                off_mark: false,
                marked: false,
                least: 0,
                refuse: false,
                snapshot_takes: Duration::ZERO,
                log: Arc::clone(log),
            }
        }

        fn slot(budget: u64, split: bool) -> (Slot, Arc<Mutex<Log>>) {
            let log = Arc::new(Mutex::new(Log::default()));
            (Slot::new(Box::new(Probe::new(budget, split, &log))), log)
        }
    }

    impl Engine for Probe {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.tok.clone()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.inner.prefill(ids)?;
            let at = self.ctx.len();
            self.calls.push(at..at + ids.len());
            self.ctx.extend_from_slice(ids);
            self.log.lock().expect("the log").calls.push(ids.len());
            Ok(())
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            let g = self.inner.next(last, out)?;
            self.ctx.push(last);
            Ok(g)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.ctx.clear();
            self.calls.clear();
            self.inner.reset()
        }
        fn will_reply(&mut self, tokens: Option<usize>) {
            self.log.lock().expect("the log").replies.push(tokens);
        }
        fn keepable(&self, n: usize) -> usize {
            rule(n.min(self.ctx.len()), &self.calls).0
        }
        fn keep_limit(&self, n: usize) -> Option<String> {
            rule(n.min(self.ctx.len()), &self.calls).1
        }
        fn keep_past(&self, n: usize) -> Option<usize> {
            Some(self.ctx.len() - self.keepable(n))
        }
        fn cut(&mut self, n: usize) -> Result<(), EngineError> {
            if self.keepable(n) != n {
                return Err(EngineError(format!("probe: {n} is not a kept point")));
            }
            self.inner.cut(n)?;
            self.ctx.truncate(n);
            self.calls.retain_mut(|c| {
                c.end = c.end.min(n);
                c.start < c.end
            });
            Ok(())
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
        fn cache_ram(&self) -> u64 {
            self.budget
        }
        fn snapshots_async(&self) -> bool {
            true
        }

        fn snapshot_begin(&self) -> Result<Pending, StateError> {
            let state = self.snapshot()?;
            let (fails, late) = {
                let log = self.log.lock().expect("the log");
                (
                    log.copies_fail || log.copies_fail_late,
                    log.copies_fail_late,
                )
            };
            if fails {
                return Ok(Pending::new(state, Arc::new(CopyFails { late })));
            }
            Ok(Pending::landed(state))
        }

        fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
            let sizes = self.log.lock().expect("the log").sizes;
            Ok(sizes.then(|| 4 * self.ctx.len() as u64))
        }

        fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
            std::thread::sleep(self.snapshot_takes);
            self.log.lock().expect("the log").snapshots += 1;
            Ok(Arc::new(ProbeSaved {
                ctx: self.ctx.clone(),
                calls: self.calls.clone(),
            }))
        }
        fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
            self.log.lock().expect("the log").resumes += 1;
            let s = state
                .as_any()
                .downcast_ref::<ProbeSaved>()
                .ok_or_else(|| StateError::Format("not a probe state".to_owned()))?;
            if self.refuse {
                return Err(StateError::Format("probe: refused".to_owned()));
            }
            if let Some(refusal) = self.log.lock().expect("the log").refusal {
                return Err(refusal());
            }
            self.inner.reset()?;
            self.inner.prefill(&s.ctx)?;
            self.ctx.clone_from(&s.ctx);
            self.calls.clone_from(&s.calls);
            Ok(())
        }
        fn least_run(&self) -> usize {
            self.least
        }
        fn prefill_splits(&self, _first: usize, _end: usize, marks: &[usize]) -> Vec<usize> {
            match (self.split, self.off_mark) {
                (true, false) => marks.to_vec(),
                (true, true) => marks.iter().map(|u| u + 1).collect(),
                (false, _) => Vec::new(),
            }
        }
        fn prefill_marked(
            &mut self,
            ids: &[u32],
            media: &[MediaFeed],
            marks: &[usize],
        ) -> Result<(), EngineError> {
            self.log.lock().expect("the log").marks.push(marks.to_vec());
            if !self.marked {
                return if media.is_empty() {
                    self.prefill(ids)
                } else {
                    self.prefill_media(ids, media)
                };
            }
            self.prefill(ids)?;
            let call = self.calls.pop().expect("the call just fed");
            assert!(
                marks.iter().all(|&u| call.start < u && u <= call.end),
                "probe: marks {marks:?} outside the call {call:?}"
            );
            let mut start = call.start;
            for &u in marks.iter().filter(|&&u| u < call.end) {
                self.calls.push(start..u);
                start = u;
            }
            self.calls.push(start..call.end);
            Ok(())
        }
        fn note(&self, note: &CacheNote) {
            self.log.lock().expect("the log").notes.push(note.clone());
        }
    }

    /// One greedy request of at most 8 tokens: what the cache kept, and
    /// what came out.
    fn run(slot: &mut Slot, ids: &[u32]) -> (usize, Vec<u32>) {
        let o = outcome(slot, ids);
        (o.timings.cache_n, o.tokens)
    }

    /// [`run`]'s request, its whole outcome.
    fn outcome(slot: &mut Slot, ids: &[u32]) -> Outcome {
        let p = GenParams {
            n_predict: 8,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let factory = sampling::reference_factory();
        let mut tim = Timings::default();
        generate(
            slot,
            &factory,
            ids,
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("a generation")
    }

    fn enc(text: &str) -> Vec<u32> {
        MockTokenizer.encode(text)
    }

    /// A second conversation between two turns of the first costs the first
    /// nothing: its state goes to the cache and comes back, and the turn
    /// keeps all it held and generates what a fresh prefill does.
    #[test]
    fn an_interleaved_conversation_keeps_the_first_ones_prefix() {
        let (mut slot, log) = Probe::slot(1 << 20, false);
        let a1 = enc("<｜User｜>the cat sat on the mat and the ");
        let (_, t1) = run(&mut slot, &a1);
        run(&mut slot, &enc("<｜User｜>xyz uvw xyz "));
        let mut a2 = a1.clone();
        a2.extend(&t1);
        a2.extend(enc("<｜User｜>and then the "));
        let (kept, t2) = run(&mut slot, &a2);
        assert_eq!(
            kept,
            a1.len() + t1.len() - 1,
            "{:?}",
            log.lock().expect("log").notes
        );
        let (fresh, _) = Probe::slot(0, false);
        let mut fresh = fresh;
        assert_eq!(run(&mut fresh, &a2).1, t2, "the restored turn's ids");
        let notes = &log.lock().expect("log").notes;
        assert!(
            notes
                .iter()
                .any(|n| matches!(n, CacheNote::Load { positions, .. }
                if *positions == a1.len() + t1.len() - 1)),
            "{notes:?}"
        );
    }

    /// A cached state past the cache's time to live is not served, whatever
    /// woke the thread: the request that would have been handed it finds it
    /// dropped (noted, with the reason) and prefills the prompt again. The
    /// same script with no time to live is the test above. Mutant: the drop
    /// before the pick left out of `reuse`.
    #[test]
    fn a_state_past_its_time_to_live_is_not_served() {
        let (slot, log) = Probe::slot(1 << 20, false);
        let mut slot = slot.with_cache_ttl(Some(Duration::from_nanos(1)));
        assert_eq!(slot.cache_ttl(), Some(Duration::from_nanos(1)));
        let a1 = enc("<｜User｜>the cat sat on the mat and the ");
        let (_, t1) = run(&mut slot, &a1);
        run(&mut slot, &enc("<｜User｜>xyz uvw xyz "));
        let mut a2 = a1.clone();
        a2.extend(&t1);
        a2.extend(enc("<｜User｜>and then the "));
        let (kept, _) = run(&mut slot, &a2);
        let notes = &log.lock().expect("log").notes;
        assert_eq!(kept, 0, "the first conversation's state expired: {notes:?}");
        assert!(
            notes
                .iter()
                .any(|n| matches!(n, CacheNote::Evict { why, .. }
                if *why == crate::promptcache::EXPIRED)),
            "{notes:?}"
        );
        assert!(
            !notes.iter().any(|n| matches!(n, CacheNote::Load { .. })),
            "{notes:?}"
        );
        assert!(slot.cache_expired() >= 1);
    }

    /// A prefix the engine keeps less of than the request shares is noted,
    /// with the engine's reason and how far past the kept prefix its stores
    /// stand (`Engine::keep_past`): the note carries what the engine says, asked
    /// before the cut. Mutant: the note built with no `past`.
    #[test]
    fn a_prefix_the_engine_drops_is_noted_with_its_reason() {
        let (mut slot, log) = Probe::slot(0, false);
        let a = enc("<｜User｜>the cat sat on the mat and the ");
        run(&mut slot, &a);
        let mut b = a[..20].to_vec();
        b.extend(enc("dog ran"));
        let (kept, _) = run(&mut slot, &b);
        assert_eq!(kept, 0);
        let notes = &log.lock().expect("log").notes;
        assert!(
            notes.iter().any(
                |n| matches!(n, CacheNote::Reuse { common: 20, ask: 20, kept: 0,
                reason: Some(r), .. } if r.contains("inside prompt call"))
            ),
            "{notes:?}"
        );
        let held_past = notes.iter().find_map(|n| match n {
            CacheNote::Reuse {
                kept, held, past, ..
            } => Some((held - kept, *past)),
            _ => None,
        });
        assert_eq!(
            held_past.map(|(want, got)| got == Some(want)),
            Some(true),
            "{notes:?}"
        );
    }

    /// A prompt call is cut at its first and last message starts where the
    /// engine asks, and the cut position is then kept by a request that
    /// shares the prompt up to it — with the same ids a fresh prefill gives.
    #[test]
    fn a_prompt_call_is_cut_at_its_messages() {
        let (mut slot, log) = Probe::slot(0, true);
        let system = enc("be brief and kind. ");
        let mut a = system.clone();
        a.extend(enc(
            "<｜User｜>the cat sat<｜Assistant｜>on the mat<｜User｜>and the ",
        ));
        run(&mut slot, &a);
        let u1 = system.len();
        let u2 = a.len() - enc("<｜User｜>and the ").len();
        assert_eq!(
            log.lock().expect("log").calls[..3],
            [u1, u2 - u1, a.len() - 1 - u2],
            "the prompt call's pieces"
        );
        assert_eq!(
            log.lock().expect("log").marks[..3],
            [vec![u1], vec![u2], vec![]],
            "each piece is handed the marks in it: its end"
        );
        let mut b = system;
        b.extend(enc("<｜User｜>a dog ran and the "));
        let (kept, tb) = run(&mut slot, &b);
        assert_eq!(kept, u1, "the system prompt, where the second call starts");
        let (mut fresh, _) = Probe::slot(0, false);
        assert_eq!(run(&mut fresh, &b).1, tb);
    }

    /// A [`Probe`] that cuts where it is asked and names `least` ids as the
    /// fewest a cut at a message start keeps.
    fn least_slot(least: usize) -> (Slot, Arc<Mutex<Log>>) {
        let log = Arc::new(Mutex::new(Log::default()));
        let probe = Probe {
            least,
            ..Probe::new(0, true, &log)
        };
        (Slot::new(Box::new(probe)), log)
    }

    /// The first prompt call of each request `slot` ran: the log's calls
    /// drained, all but the steps.
    fn prompt_calls(log: &Mutex<Log>) -> Vec<usize> {
        let mut log = log.lock().expect("log");
        let calls = std::mem::take(&mut log.calls);
        calls.into_iter().filter(|&n| n > 1).collect()
    }

    /// A head of fewer ids than the engine's least run is not cut: the prompt
    /// runs as one call, a request that shares the head alone keeps nothing
    /// and feeds it again in its own call, and its ids are a fresh slot's. A
    /// head of just the least run is cut and kept. Mutants: every mark asked
    /// for (the short head runs as two calls); the bound one higher (the long
    /// head is not cut).
    #[test]
    fn a_head_shorter_than_the_least_run_is_not_cut() {
        let system = enc("be brief and kind. ");
        let h = system.len();
        let ask = |text: &str| [system.clone(), enc("<｜User｜>"), enc(text)].concat();
        let (a, b) = (ask("the cat sat on the mat"), ask("a dog ran and the "));
        for (least, cut) in [(h + 1, false), (h, true)] {
            let (mut slot, log) = least_slot(least);
            run(&mut slot, &a);
            let want = if cut {
                vec![h, a.len() - 1 - h]
            } else {
                vec![a.len() - 1]
            };
            assert_eq!(prompt_calls(&log), want, "least {least}: the first prompt");
            let (kept, tb) = run(&mut slot, &b);
            assert_eq!(kept, if cut { h } else { 0 }, "least {least}");
            assert_eq!(prompt_calls(&log), [b.len() - 1 - kept], "least {least}");
            let (mut fresh, _) = Probe::slot(0, false);
            assert_eq!(run(&mut fresh, &b).1, tb, "least {least}");
        }
    }

    /// Requests in a row that share a short head feed it again until the ids
    /// fed again reach the least run; the prompt that reaches it is cut there
    /// and every request after keeps the head. One that shares no message
    /// start between them begins the count again. Mutants: the count not
    /// kept from request to request (never cut); not ended by the request
    /// that shares none (cut two requests early after it).
    #[test]
    fn a_short_head_is_cut_once_its_ids_were_fed_again_as_often_as_a_cut_costs() {
        let head = |text: &str| [enc(text), enc("<｜User｜>")].concat();
        let (system, other) = (head("be brief and kind. "), head("say it in verse: "));
        let h = system.len() - 1;
        let ask = |head: &[u32], text: &str| [head, &enc(text)].concat();
        let (mut slot, log) = least_slot(3 * h);
        let mut kept = |p: &[u32]| {
            let (kept, _) = run(&mut slot, p);
            (kept, prompt_calls(&log).len())
        };
        assert_eq!(kept(&ask(&system, "a cat ")), (0, 1));
        assert_eq!(kept(&ask(&system, "dogs ran ")), (0, 1), "{h} fed again");
        assert_eq!(kept(&ask(&system, "one bird ")), (0, 1), "twice that");
        assert_eq!(kept(&ask(&other, "one bird ")), (0, 1), "another head");
        assert_eq!(
            kept(&ask(&system, "the fish ")),
            (0, 1),
            "the count is at 0"
        );
        assert_eq!(kept(&ask(&system, "a mouse ")), (0, 1));
        assert_eq!(kept(&ask(&system, "my horse ")), (0, 1));
        assert_eq!(kept(&ask(&system, "his cow ")), (0, 2), "three times: cut");
        assert_eq!(
            kept(&ask(&system, "no sheep ")),
            (h, 1),
            "kept from here on"
        );
        assert_eq!(kept(&ask(&system, "every goat ")), (h, 1));
    }

    /// The marks worth a call: a message start a least run past the mark asked
    /// for before it, both ends of an image whatever they keep, and the last
    /// start the request before shared once its ids were fed again that often.
    /// Mutants: an image's ends held to the least run (the cut that keeps the
    /// image is gone); the run measured from the call's start alone (each
    /// start past the first long one is cut at); every shared start asked for.
    #[test]
    fn the_marks_worth_a_call_are_long_runs_and_image_ends() {
        let none = Shared::default();
        let asked = |starts: &[usize], bounds: &[usize], least, shared| {
            worth_a_cut(100, starts, bounds, least, shared)
        };
        assert_eq!(asked(&[113, 140, 700], &[], 0, none), [113, 140, 700]);
        assert_eq!(asked(&[113, 140, 700], &[], 400, none), [700]);
        assert_eq!(asked(&[500, 560, 900, 960], &[], 400, none), [500, 900]);
        assert_eq!(asked(&[113, 420], &[120, 400], 400, none), [120, 400]);
        assert_eq!(asked(&[113, 850], &[120, 400], 400, none), [120, 400, 850]);
        let shared = |common, again| Shared { common, again };
        assert_eq!(asked(&[113, 140, 300], &[], 400, shared(143, 400)), [140]);
        assert_eq!(asked(&[113, 140, 300], &[], 400, shared(143, 399)), [0; 0]);
        assert_eq!(asked(&[113, 140], &[], 400, shared(112, 400)), [0; 0]);
    }

    /// An engine that cuts nowhere and keeps the marks it is handed gets the
    /// prompt call as one call with its first and last message starts, and a
    /// request that shares the prompt up to the first keeps it — with the
    /// same ids a fresh prefill gives.
    #[test]
    fn a_marked_engine_takes_one_call_with_its_marks() {
        let log = Arc::new(Mutex::new(Log::default()));
        let probe = Probe {
            marked: true,
            ..Probe::new(0, false, &log)
        };
        let mut slot = Slot::new(Box::new(probe));
        let system = enc("be brief and kind. ");
        let mut a = system.clone();
        a.extend(enc(
            "<｜User｜>the cat sat<｜Assistant｜>on the mat<｜User｜>and the ",
        ));
        run(&mut slot, &a);
        let u1 = system.len();
        let u2 = a.len() - enc("<｜User｜>and the ").len();
        {
            let log = log.lock().expect("log");
            assert_eq!(log.calls[..1], [a.len() - 1], "one prompt call");
            assert_eq!(log.marks[0], [u1, u2], "the call's marks");
        }
        let mut b = system;
        b.extend(enc("<｜User｜>a dog ran and the "));
        let (kept, tb) = run(&mut slot, &b);
        assert_eq!(kept, u1, "the system prompt, a mark inside the first call");
        let (mut fresh, _) = Probe::slot(0, false);
        assert_eq!(run(&mut fresh, &b).1, tb);
    }

    /// An engine that cuts a prompt call anywhere but at the marks it was
    /// offered fails the request by name; nothing is fed.
    #[test]
    fn a_cut_off_the_marks_is_a_named_error() {
        let log = Arc::new(Mutex::new(Log::default()));
        let probe = Probe {
            off_mark: true,
            ..Probe::new(0, true, &log)
        };
        let mut slot = Slot::new(Box::new(probe));
        let a = enc("be brief and kind. <｜User｜>the cat sat on the mat and the ");
        let p = GenParams {
            n_predict: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let mut tim = Timings::default();
        let r = generate(
            &mut slot,
            &sampling::reference_factory(),
            &a,
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        );
        let e = r.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("not among its marks"), "{e}");
        assert!(log.lock().expect("log").calls.is_empty());
    }

    /// A full cache: saving the slot's state before the pick is taken back
    /// evicts the oldest state, and the pick is still the one taken back.
    #[test]
    fn the_pick_survives_the_save_that_makes_room() {
        let a1 = enc("<｜User｜>the cat sat on the mat and the ");
        let b = enc("<｜User｜>xyz uvw xyz ");
        let c = enc("<｜User｜>abc def abc def abc ");
        let (mut probe_slot, _) = Probe::slot(1 << 20, false);
        let (_, t1) = run(&mut probe_slot, &a1);
        let held_a = a1.len() + t1.len() - 1;
        let (_, tb) = run(&mut probe_slot, &b);
        let (_, tc) = run(&mut probe_slot, &c);
        let held_c = c.len() + tc.len() - 1;
        let held_b = b.len() + tb.len() - 1;
        assert!(held_b <= held_a, "the fixture needs b no longer than a");
        // Room for a's state and c's, not for b's beside them.
        let budget = 4 * (held_a + held_c) as u64;
        let (mut slot, log) = Probe::slot(budget, false);
        run(&mut slot, &a1);
        run(&mut slot, &b);
        run(&mut slot, &c);
        let mut a2 = a1.clone();
        a2.extend(&t1);
        a2.extend(enc("<｜User｜>and then the "));
        let (kept, t2) = run(&mut slot, &a2);
        assert_eq!(kept, held_a, "{:?}", log.lock().expect("log").notes);
        let (mut fresh, _) = Probe::slot(0, false);
        assert_eq!(run(&mut fresh, &a2).1, t2);
    }

    /// A state the engine refuses to take back leaves the cache, is noted,
    /// and the request runs from a reset with a fresh prefill's ids.
    #[test]
    fn a_refused_state_leaves_the_cache() {
        let log = Arc::new(Mutex::new(Log::default()));
        let probe = Probe {
            refuse: true,
            ..Probe::new(1 << 20, false, &log)
        };
        let mut slot = Slot::new(Box::new(probe));
        let a1 = enc("<｜User｜>the cat sat on the mat and the ");
        let (_, t1) = run(&mut slot, &a1);
        run(&mut slot, &enc("<｜User｜>xyz uvw xyz "));
        let mut a2 = a1.clone();
        a2.extend(&t1);
        a2.extend(enc("<｜User｜>and then the "));
        let (kept, t2) = run(&mut slot, &a2);
        assert_eq!(kept, 0);
        let (mut fresh, _) = Probe::slot(0, false);
        assert_eq!(run(&mut fresh, &a2).1, t2);
        let notes = log.lock().expect("log").notes.clone();
        let refused = |n: &CacheNote| matches!(n, CacheNote::Skip { why, .. } if why.contains("refused to take the state back"));
        assert_eq!(notes.iter().filter(|n| refused(n)).count(), 1, "{notes:?}");
        assert!(
            !slot.cache.covers(&Held::from(a1.clone())),
            "the refused state is still cached"
        );
    }

    /// The named cache `name` of `ids`, made as a client's route makes one:
    /// the engine's state of them, pinned.
    fn name_it(slot: &mut Slot, name: &str, ids: &[u32]) -> u64 {
        slot.engine.reset().expect("reset");
        slot.engine.prefill(ids).expect("prefill");
        let state = slot.engine.snapshot().expect("snapshot");
        let naming = Naming {
            name: name.to_owned(),
            parent: None,
            overwrite: false,
        };
        slot.keep_named(Held::from(ids.to_vec()), state, naming, 0.0, true)
            .unwrap_or_else(|r| panic!("{r}"))
    }

    /// What the cache holds of named caches: `(id, name)`.
    fn named_held(slot: &Slot) -> Vec<(u64, String)> {
        slot.cache_states()
            .2
            .into_iter()
            .filter(|e| e.pinned)
            .map(|e| (e.id, e.name.expect("a pinned state has a name")))
            .collect()
    }

    /// An engine that refuses to take a cached state back only for now (no
    /// room, a failed read) leaves it cached, the request running from a full
    /// prefill; a refusal that is final for that state (its identity, layout or bytes: [`StateError::Format`]) drops
    /// it. A named cache is the user's: both are said by its name in the note
    /// and in the request's timings, an unnamed state's in the note alone.
    /// Mutants: a state, pinned or not, removed on any refusal; a final
    /// refusal that keeps it; the timings not saying; the note not naming it.
    #[test]
    fn a_cached_state_leaves_only_on_a_refusal_that_is_final() {
        type Kind = fn() -> StateError;
        let no_room: Kind = || StateError::NoRoom {
            need: 8,
            held: 16,
            lent: 16,
        };
        let io: Kind = || StateError::Io(std::io::Error::other("probe: read failed"));
        let unsupported: Kind = || StateError::Unsupported("a restore");
        let format: Kind = || StateError::Format("probe: another model's state".to_owned());
        let full: Kind = || StateError::Full("probe: no page for its rows".to_owned());
        let named_ids = enc("<｜User｜>the cat sat on the mat and the ");
        let mut ask = named_ids.clone();
        ask.extend(enc("<｜User｜>and then the "));
        let (mut fresh, _) = Probe::slot(0, false);
        let want = run(&mut fresh, &ask).1;

        for (kind, what, stays) in [
            (no_room, "no room", true),
            (full, "no device memory", true),
            (io, "a failed read", true),
            (unsupported, "an engine that takes none back", true),
            (format, "a state that is not its own", false),
        ] {
            for pinned in [true, false] {
                let log = Arc::new(Mutex::new(Log::default()));
                let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
                if pinned {
                    name_it(&mut slot, "keep", &named_ids);
                } else {
                    slot.engine.reset().expect("reset");
                    slot.engine.prefill(&named_ids).expect("prefill");
                    let state = slot.engine.snapshot().expect("snapshot");
                    slot.seed_cache(Held::from(named_ids.clone()), state);
                }
                log.lock().expect("log").refusal = Some(kind);
                let o = outcome(&mut slot, &ask);
                let case = format!("{what}, pinned {pinned}");
                assert_eq!(o.timings.cache_n, 0, "{case}");
                assert_eq!(o.tokens, want, "{case}: a full prefill's ids");
                let notes = log.lock().expect("log").notes.clone();
                let refused: Vec<&String> = notes
                    .iter()
                    .filter_map(|n| match n {
                        CacheNote::Skip { why, .. } if why.contains("refused to take") => Some(why),
                        _ => None,
                    })
                    .collect();
                assert_eq!(refused.len(), 1, "{case}: {notes:?}");
                let held = named_held(&slot);
                if !pinned {
                    assert_eq!(o.timings.cache_refused, None, "{case}");
                    assert!(held.is_empty(), "{case}");
                    let cached = slot.cache_states().2;
                    let cached = cached.iter().any(|e| e.tokens == named_ids.len());
                    assert_eq!(cached, stays, "{case}: the unnamed state is cached");
                    assert!(
                        !refused[0].contains("named cache"),
                        "{case}: {}",
                        refused[0]
                    );
                    continue;
                }
                assert!(
                    refused[0].contains("\"keep\"") && refused[0].contains("p0"),
                    "{case}: the note names the cache: {}",
                    refused[0]
                );
                if stays {
                    assert_eq!(held, [(0, "keep".to_owned())], "{case}");
                    assert_eq!(o.timings.cache_refused, Some(NAMED_KEPT), "{case}");
                    assert!(
                        refused[0].contains("stays cached"),
                        "{case}: {}",
                        refused[0]
                    );
                } else {
                    assert!(held.is_empty(), "{case}: still cached");
                    assert_eq!(o.timings.cache_refused, Some(NAMED_DROPPED), "{case}");
                    assert!(refused[0].contains("dropped"), "{case}: {}", refused[0]);
                }
                let j = o.timings.to_json();
                assert_eq!(
                    j["cache_refused"],
                    o.timings.cache_refused.expect("set"),
                    "{case}: {j}"
                );
            }
        }
        // A request that reuses nothing refused says nothing of it.
        let (mut slot, _) = Probe::slot(1 << 20, false);
        let o = outcome(&mut slot, &ask);
        assert_eq!(o.timings.cache_refused, None);
        assert!(o.timings.to_json().get("cache_refused").is_none());
    }

    /// A named cache whose copy failed is gone, as any state is, but not
    /// silently: the note says the named cache went with it, and the request
    /// that reached for it says so in its timings, running from a full
    /// prefill. An unnamed state in the same spot leaves with a note that
    /// names no cache and says nothing in the timings. Mutants: the note not
    /// naming the cache; the timings silent.
    #[test]
    fn a_named_cache_whose_copy_failed_is_gone_by_name() {
        let named_ids = enc("<｜User｜>the cat sat on the mat and the ");
        let mut ask = named_ids.clone();
        ask.extend(enc("<｜User｜>and then the "));
        for pinned in [true, false] {
            let log = Arc::new(Mutex::new(Log::default()));
            let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
            slot.engine.reset().expect("reset");
            slot.engine.prefill(&named_ids).expect("prefill");
            log.lock().expect("log").copies_fail = true;
            let pending = slot.engine.snapshot_begin().expect("begin");
            let held = Held::from(named_ids.clone());
            if pinned {
                let naming = Naming {
                    name: "keep".to_owned(),
                    parent: None,
                    overwrite: false,
                };
                slot.keep_named_pending(held, pending, naming, 0.0)
                    .unwrap_or_else(|r| panic!("{r}"));
            } else {
                slot.cache.insert_pending(held, pending, 0.0);
            }
            let o = outcome(&mut slot, &ask);
            let case = format!("pinned {pinned}");
            assert_eq!(o.timings.cache_n, 0, "{case}");
            assert!(slot.cache_states().2.is_empty(), "{case}: still cached");
            let notes = log.lock().expect("log").notes.clone();
            let said: Vec<&String> = notes
                .iter()
                .filter_map(|n| match n {
                    CacheNote::Skip { why, .. } if why.contains("the copy of the state failed") => {
                        Some(why)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(said.len(), 1, "{case}: {notes:?}");
            if pinned {
                assert!(
                    said[0].contains("\"keep\"") && said[0].contains("p0"),
                    "{case}: {}",
                    said[0]
                );
                assert_eq!(o.timings.cache_refused, Some(NAMED_DROPPED), "{case}");
            } else {
                assert!(!said[0].contains("named cache"), "{case}: {}", said[0]);
                assert_eq!(o.timings.cache_refused, None, "{case}");
            }
        }
    }

    /// A copy that fails while the request that reached for its state waits for it (the engine's copy
    /// stream failed after the cache's last poll) is one note, the one that names the cache, not that
    /// one and a second that says the engine refused the state; the request runs from a full prefill,
    /// the slot holds nothing of it, and a named cache's loss is in the timings. Mutant: the second
    /// `Skip` note back in `refuse_load`.
    #[test]
    fn a_copy_that_fails_under_a_waiting_request_is_one_note() {
        let named_ids = enc("<｜User｜>the cat sat on the mat and the ");
        let mut ask = named_ids.clone();
        ask.extend(enc("<｜User｜>and then the "));
        for pinned in [true, false] {
            let log = Arc::new(Mutex::new(Log::default()));
            let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
            slot.engine.reset().expect("reset");
            slot.engine.prefill(&named_ids).expect("prefill");
            log.lock().expect("log").copies_fail_late = true;
            let pending = slot.engine.snapshot_begin().expect("begin");
            let held = Held::from(named_ids.clone());
            if pinned {
                let naming = Naming {
                    name: "keep".to_owned(),
                    parent: None,
                    overwrite: false,
                };
                slot.keep_named_pending(held, pending, naming, 0.0)
                    .unwrap_or_else(|r| panic!("{r}"));
            } else {
                slot.cache.insert_pending(held, pending, 0.0);
            }
            let o = outcome(&mut slot, &ask);
            let case = format!("pinned {pinned}");
            assert_eq!(o.timings.cache_n, 0, "{case}");
            assert!(slot.cache_states().2.is_empty(), "{case}: still cached");
            let notes = log.lock().expect("log").notes.clone();
            let skips: Vec<&String> = notes
                .iter()
                .filter_map(|n| match n {
                    CacheNote::Skip { why, .. } => Some(why),
                    _ => None,
                })
                .collect();
            assert_eq!(
                skips.len(),
                1,
                "{case}: one failed copy, one note: {notes:?}"
            );
            assert!(
                skips[0].contains("the copy of the state failed"),
                "{case}: {}",
                skips[0]
            );
            assert_eq!(
                skips[0].contains("\"keep\""),
                pinned,
                "{case}: {}",
                skips[0]
            );
            let said = if pinned { Some(NAMED_DROPPED) } else { None };
            assert_eq!(o.timings.cache_refused, said, "{case}");
        }
    }

    /// A request that meets a named cache lost for good and another kept for
    /// now says the loss: the kept one does not hide it in the timings.
    /// Mutant: the last fate told wins.
    #[test]
    fn a_lost_named_cache_is_not_hidden_by_a_kept_one() {
        let named_ids = enc("<｜User｜>the cat sat on the mat and the ");
        let lost_ids = enc("<｜User｜>xyz uvw xyz ");
        let mut ask = named_ids.clone();
        ask.extend(enc("<｜User｜>and then the "));
        let log = Arc::new(Mutex::new(Log::default()));
        let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
        name_it(&mut slot, "keep", &named_ids);
        slot.engine.reset().expect("reset");
        slot.engine.prefill(&lost_ids).expect("prefill");
        log.lock().expect("log").copies_fail = true;
        let pending = slot.engine.snapshot_begin().expect("begin");
        let naming = Naming {
            name: "lost".to_owned(),
            parent: None,
            overwrite: false,
        };
        slot.keep_named_pending(Held::from(lost_ids), pending, naming, 0.0)
            .unwrap_or_else(|r| panic!("{r}"));
        log.lock().expect("log").refusal = Some(|| StateError::NoRoom {
            need: 8,
            held: 16,
            lent: 16,
        });
        let o = outcome(&mut slot, &ask);
        assert_eq!(o.timings.cache_n, 0);
        assert_eq!(named_held(&slot), [(0, "keep".to_owned())]);
        assert_eq!(o.timings.cache_refused, Some(NAMED_DROPPED));
    }

    /// The state a slot handed back to the engine is a named cache's too
    /// when the slot's parked state was made one: the same rule as for a
    /// state taken from the cache (a refusal that may pass keeps it, a final
    /// one drops it, a named one by name). Mutant: the parked state's refusal
    /// not looking for its name.
    #[test]
    fn a_parked_state_refused_follows_the_rule_of_the_cache_that_holds_it() {
        type Kind = fn() -> StateError;
        let no_room: Kind = || StateError::NoRoom {
            need: 8,
            held: 16,
            lent: 16,
        };
        let format: Kind = || StateError::Format("probe: another model's state".to_owned());
        let ids = enc("<｜User｜>the cat sat on the mat and the ");
        for (kind, stays) in [(no_room, true), (format, false)] {
            for pinned in [true, false] {
                let log = Arc::new(Mutex::new(Log::default()));
                let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
                slot.engine.reset().expect("reset");
                slot.engine.prefill(&ids).expect("prefill");
                let state = slot.engine.snapshot().expect("snapshot");
                let held = Held::from(ids.clone());
                if pinned {
                    let naming = Naming {
                        name: "keep".to_owned(),
                        parent: None,
                        overwrite: false,
                    };
                    slot.keep_named(held, Arc::clone(&state), naming, 0.0, true)
                        .unwrap_or_else(|r| panic!("{r}"));
                } else {
                    slot.seed_cache(held, Arc::clone(&state));
                }
                log.lock().expect("log").refusal = Some(kind);
                assert!(!slot.put_back(&state).expect("a refusal is not fatal"));
                let case = format!("pinned {pinned}, stays {stays}");
                let kept = !slot.cache_states().2.is_empty();
                assert_eq!(kept, stays, "{case}");
                let notes = log.lock().expect("log").notes.clone();
                let said: Vec<&String> = notes
                    .iter()
                    .filter_map(|n| match n {
                        CacheNote::Skip { why, .. } if why.contains("parked state") => Some(why),
                        _ => None,
                    })
                    .collect();
                assert_eq!(said.len(), 1, "{case}: {notes:?}");
                assert_eq!(said[0].contains("\"keep\""), pinned, "{case}: {}", said[0]);
                let fate = match (pinned, stays) {
                    (false, _) => None,
                    (true, true) => Some(NAMED_KEPT),
                    (true, false) => Some(NAMED_DROPPED),
                };
                assert_eq!(slot.refused, fate, "{case}");
            }
        }
    }

    /// The pinned states count in what a snapshot may cost before it is
    /// taken: a request that ends beside pinned states filling the budget
    /// makes no copy of its state, with an engine that sizes its snapshot
    /// (the bytes beside the pinned ones pass the budget) and with one that
    /// does not (the pinned states fill it, so no state of any size fits);
    /// with room left it copies, which tells the two apart. Mutants:
    /// `admission` and `pinned_full` not counting the pinned bytes.
    #[test]
    fn pinned_states_filling_the_budget_cost_a_request_no_copy() {
        let named_ids = enc("<｜User｜>the cat sat on the mat and the ");
        let one = enc("<｜User｜>xyz uvw xyz ");
        let two = enc("<｜User｜>a different thing altogether ");
        let full = 4 * named_ids.len() as u64;
        for (sizes, pins_fill) in [(true, true), (false, true), (true, false), (false, false)] {
            let budget = if pins_fill { full } else { full * 4 };
            let log = Arc::new(Mutex::new(Log::default()));
            log.lock().expect("log").sizes = sizes;
            let mut slot = Slot::new(Box::new(Probe::new(budget, false, &log)));
            name_it(&mut slot, "keep", &named_ids);
            let before = log.lock().expect("log").snapshots;
            assert_eq!(before, 1, "the naming's own copy");
            run(&mut slot, &one);
            run(&mut slot, &two);
            let copies = log.lock().expect("log").snapshots - before;
            let case = format!("sizes {sizes}, pins fill the budget {pins_fill}");
            if pins_fill {
                assert_eq!(copies, 0, "{case}: a copy that place would skip");
                let notes = log.lock().expect("log").notes.clone();
                assert!(
                    notes.iter().any(|n| matches!(
                        n,
                        CacheNote::Skip { why, .. } if why.contains("pinned")
                    )),
                    "{case}: the skip names the pinned states: {notes:?}"
                );
                assert_eq!(slot.cache_states().2.len(), 1, "{case}");
            } else {
                assert_eq!(copies, 1, "{case}: the first request's state is copied");
            }
        }
    }

    /// Each request tells the engine its reply before the cache is reused:
    /// a greedy one the tokens after its first (the passes make at most
    /// those), one that takes no pass — it bans the end of generation —
    /// none.
    #[test]
    fn a_request_tells_the_engine_its_reply_before_the_reuse() {
        let (mut slot, log) = Probe::slot(0, false);
        let ids = enc("<｜User｜>the cat sat on the mat and the ");
        run(&mut slot, &ids);
        let p = GenParams {
            n_predict: 8,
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
            cache_prompt: true,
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
        let factory = sampling::reference_factory();
        let mut tim = Timings::default();
        generate(
            &mut slot,
            &factory,
            &ids,
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("a generation");
        assert_eq!(log.lock().expect("log").replies, [Some(7), Some(0)]);
    }

    /// A greedy request that asks for probabilities takes no pass (each of
    /// its rows is a step's), so it tells the engine none of its reply comes
    /// from one.
    #[test]
    fn an_asking_request_tells_the_engine_it_takes_no_pass() {
        let (mut slot, log) = Probe::slot(0, false);
        let p = GenParams {
            n_predict: 8,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: Some(Ask::new(2, MockTokenizer.n_vocab())),
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let mut tim = Timings::default();
        generate(
            &mut slot,
            &sampling::reference_factory(),
            &enc("<｜User｜>the cat sat on the mat and the "),
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("a generation");
        assert_eq!(log.lock().expect("log").replies, [Some(0)]);
    }

    /// One request ([`run`]) and what it cost the engine in states: the
    /// snapshots taken and the states taken back.
    fn costed(slot: &mut Slot, log: &Mutex<Log>, ids: &[u32]) -> ((usize, usize), usize, Vec<u32>) {
        let count = || {
            let l = log.lock().expect("log");
            (l.snapshots, l.resumes)
        };
        let before = count();
        let (kept, tokens) = run(slot, ids);
        let after = count();
        ((after.0 - before.0, after.1 - before.1), kept, tokens)
    }

    /// The slot's state goes into the cache when another conversation takes
    /// the slot or a cached state replaces it, and never for a request that
    /// carries the slot's last prompt whole. Each row's (snapshots, resumes):
    /// (i) a first turn, (ii) its next turn, which keeps all of it, (iii)
    /// another conversation, (iv) the first one back from the cache, (v-a) a
    /// short turn of a third, (v-b) its next turn with the reply rendered
    /// again — the reply's first id not the slot's — which keeps less than
    /// half the slot, where llama-server's half rule saves.
    #[test]
    fn a_switch_pays_one_snapshot_and_a_continuation_none() {
        let (mut slot, log) = Probe::slot(1 << 20, false);
        let a1 = enc("<｜User｜>the cat sat on the mat and the ");
        let (i, _, t1) = costed(&mut slot, &log, &a1);
        let mut a2 = a1.clone();
        a2.extend(&t1);
        a2.extend(enc("<｜User｜>and then the "));
        let (ii, _, t2) = costed(&mut slot, &log, &a2);
        let (iii, _, _) = costed(&mut slot, &log, &enc("<｜User｜>xyz uvw xyz "));
        let mut a3 = a2.clone();
        a3.extend(&t2);
        a3.extend(enc("<｜User｜>and so the "));
        let (iv, _, _) = costed(&mut slot, &log, &a3);
        let c1 = enc("aba");
        let (va, _, tc1) = costed(&mut slot, &log, &c1);
        let mut c2 = c1.clone();
        c2.extend(enc("<think></think>ba<｜User｜>ab"));
        assert_ne!(
            Some(&c2[c1.len()]),
            tc1.first(),
            "the fixture: (v-b) parts from the reply at its first id"
        );
        let (vb, kept, _) = costed(&mut slot, &log, &c2);
        let held = c1.len() + tc1.len() - 1;
        assert!(
            2 * kept < held,
            "the fixture: (v-b) keeps {kept} of the {held} positions the slot held, at least half"
        );
        assert_eq!(
            [i, ii, iii, iv, va, vb],
            [(0, 0), (0, 0), (1, 0), (1, 1), (1, 0), (0, 0)],
            "{:?}",
            log.lock().expect("log").notes
        );
    }

    /// The prompt cache's work is the request's `cache_ms`, before its
    /// `prompt_ms`: a request that saves the slot's state reports at least
    /// the time the probe's snapshot sleeps, in its `timings` too.
    #[test]
    fn a_save_is_timed_in_cache_ms() {
        const TAKES: Duration = Duration::from_millis(20);
        let log = Arc::new(Mutex::new(Log::default()));
        let probe = Probe {
            snapshot_takes: TAKES,
            ..Probe::new(1 << 20, false, &log)
        };
        let mut slot = Slot::new(Box::new(probe));
        outcome(&mut slot, &enc("<｜User｜>the cat sat on the mat and the "));
        let t = outcome(&mut slot, &enc("xyz uvw xyz ")).timings;
        assert_eq!(log.lock().expect("log").snapshots, 1, "the second saves");
        assert!(
            t.cache_ms >= TAKES.as_secs_f64() * 1e3,
            "cache_ms {} under the snapshot's {TAKES:?}",
            t.cache_ms
        );
        assert_eq!(t.to_json()["cache_ms"].as_f64(), Some(t.cache_ms));
    }

    /// The mock under [`MockEngine::with_async_snapshots`] in a slot of
    /// `slots` slots, its states copied in `copy` (their room taken from a
    /// pool of `cells` cells of [`CELL`] bytes when given), and a probe of
    /// the notes the server printed.
    fn async_slot(
        slots: usize,
        copy: Duration,
        cells: Option<usize>,
    ) -> (Slot, Arc<SaveStats>, Arc<Mutex<Vec<CacheNote>>>) {
        let (mock, stats) = MockEngine::new(4096)
            .with_slots(slots)
            .with_cache_ram(1 << 20)
            .with_async_snapshots(copy);
        let mock = match cells {
            Some(cells) => mock.with_staging(CELL, cells),
            None => mock,
        };
        let notes = Arc::new(Mutex::new(Vec::new()));
        let engine = Noted {
            inner: mock,
            notes: Arc::clone(&notes),
        };
        (Slot::with_slots(Box::new(engine), slots), stats, notes)
    }

    /// [`async_slot`] of one slot whose copies read a state's last `tail`
    /// positions first, a wait for that part taking `front`.
    fn fronted_slot(
        copy: Duration,
        front: Duration,
        tail: usize,
    ) -> (Slot, Arc<SaveStats>, Arc<Mutex<Vec<CacheNote>>>) {
        let (mock, stats) = MockEngine::new(4096)
            .with_cache_ram(1 << 20)
            .with_async_snapshots(copy);
        let notes = Arc::new(Mutex::new(Vec::new()));
        let engine = Noted {
            inner: mock.with_front(front, tail),
            notes: Arc::clone(&notes),
        };
        (Slot::with_slots(Box::new(engine), 1), stats, notes)
    }

    /// [`fronted_slot`] whose copies have read the slot whole after `rows`.
    fn staged_slot(
        [copy, rows, front]: [Duration; 3],
        tail: usize,
    ) -> (Slot, Arc<SaveStats>, Arc<Mutex<Vec<CacheNote>>>) {
        let (mock, stats) = MockEngine::new(4096)
            .with_cache_ram(1 << 20)
            .with_async_snapshots(copy);
        let notes = Arc::new(Mutex::new(Vec::new()));
        let engine = Noted {
            inner: mock.with_front(front, tail).with_rows_first(rows),
            notes: Arc::clone(&notes),
        };
        (Slot::with_slots(Box::new(engine), 1), stats, notes)
    }

    /// The next turn of the conversation `turn` that `reply` answered.
    fn next_turn(turn: &[u32], reply: &[u32], more: &str) -> Vec<u32> {
        let mut ids = turn.to_vec();
        ids.extend(reply);
        ids.extend(enc(more));
        ids
    }

    /// A conversation that goes on while its state is still being copied waits
    /// for the copy's front alone, then runs under the rest: no call rewrote
    /// what the copy was reading, the state is copied once at each end, and
    /// the wait is in the copy's note once it has landed.
    #[test]
    fn a_conversation_that_goes_on_waits_for_the_front_of_its_copy_alone() {
        let copy = Duration::from_millis(400);
        let front = Duration::from_millis(20);
        let (mut slot, stats, notes) = fronted_slot(copy, front, 2);
        let first = enc("<｜User｜>the cat sat on the mat and the ");
        let a = served(&mut slot, 0, &first);
        slot.select(0).expect("a select");
        let b = outcome(&mut slot, &next_turn(&first, &a.tokens, "<｜User｜>then "));
        assert_eq!(stats.hazards.load(SeqCst), 0, "a write under the front");
        assert_eq!(stats.sync_snapshots.load(SeqCst), 0);
        assert_eq!(stats.begun.load(SeqCst), 1, "the state is copied once");
        let waited = b.timings.cache_ms;
        assert!(
            waited >= front.as_secs_f64() * 1e3 && waited < copy.as_secs_f64() * 1e3 / 2.0,
            "cache_ms {waited}: the front takes 20 ms, the whole copy 400 ms"
        );
        assert!(b.timings.cache_n > first.len(), "the turn is kept");
        assert!(
            !(notes.lock().expect("notes").iter()).any(|n| matches!(n, CacheNote::Landed { .. })),
            "the whole copy still runs"
        );
        stats.land_copies();
        slot.seal(0).expect("a seal");
        assert_eq!(stats.begun.load(SeqCst), 2);
        let n = notes.lock().expect("notes");
        let landed: Vec<f64> = (n.iter())
            .filter_map(|n| match n {
                CacheNote::Landed { waited_ms, .. } => Some(*waited_ms),
                _ => None,
            })
            .collect();
        assert!(
            matches!(landed[..], [ms] if ms >= front.as_secs_f64() * 1e3 && ms <= waited),
            "the front's wait is the copy's note's: {landed:?}, cache_ms {waited}"
        );
    }

    /// A request that keeps less than the copy's front leaves to it waits for
    /// all of the copy, and so does the one after a request that went on
    /// under the rest.
    #[test]
    fn a_request_that_keeps_less_than_the_front_leaves_waits_for_the_whole_copy() {
        let copy = Duration::from_millis(60);
        let front = Duration::from_millis(5);
        let shares = "<｜User｜>the cat sat on the mat and the ";
        let whole = |t: &Timings| t.cache_ms >= copy.as_secs_f64() * 1e3;
        // Cut to the shared words, which the front does not hold.
        let (mut slot, stats, _) = fronted_slot(copy, front, 2);
        served(&mut slot, 0, &enc(shares));
        let t = served(&mut slot, 0, &enc("<｜User｜>the cat so a ")).timings;
        assert!(t.cache_n > 0, "a cut, not a reset");
        assert!(whole(&t), "cache_ms {} of a deep cut", t.cache_ms);
        assert_eq!(stats.hazards.load(SeqCst), 0, "a cut under a copy");
        // On under the rest first, then another conversation before it landed.
        let (mut slot, stats, _) = fronted_slot(copy, front, 2);
        let first = enc(shares);
        let a = served(&mut slot, 0, &first);
        slot.select(0).expect("a select");
        outcome(&mut slot, &next_turn(&first, &a.tokens, "<｜User｜>then "));
        assert_eq!(slot.rows().err().expect("refused").0, IN_FLIGHT.to_string());
        let t = outcome(&mut slot, &enc("xyz uvw xyz ")).timings;
        assert!(whole(&t), "cache_ms {} of a new conversation", t.cache_ms);
        assert_eq!(stats.hazards.load(SeqCst), 0, "a reset under a copy");
    }

    /// Another conversation on a slot whose state is still being copied waits
    /// until the copy has read the slot, not for what the copy reads of the
    /// host after it; one that goes on waits for the front, and another one
    /// after that for what is left of the slot. The next copy of the slot
    /// begins once this one has landed, and its note has every wait for it.
    #[test]
    fn another_conversation_waits_until_the_copy_has_read_the_slot() {
        let ms = Duration::from_millis;
        let times = [ms(400), ms(40), ms(5)];
        let first = enc("<｜User｜>the cat sat on the mat and the ");
        let other = enc("xyz uvw xyz ");
        let landed = |notes: &Mutex<Vec<CacheNote>>| -> Vec<f64> {
            let notes = notes.lock().expect("notes");
            let waits = notes.iter().filter_map(|n| match n {
                CacheNote::Landed { waited_ms, .. } => Some(*waited_ms),
                _ => None,
            });
            waits.collect()
        };
        // Another conversation at once.
        let (mut slot, stats, notes) = staged_slot(times, 2);
        served(&mut slot, 0, &first);
        slot.select(0).expect("a select");
        let new = outcome(&mut slot, &other).timings;
        assert_eq!(new.cache_n, 0, "another conversation");
        assert!(
            new.cache_ms >= 40.0 && new.cache_ms < 200.0,
            "cache_ms {}: the slot is read in 40 ms, the whole copy takes 400 ms",
            new.cache_ms
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a reset under a copy");
        assert_eq!(stats.sync_snapshots.load(SeqCst), 0);
        assert!(landed(&notes).is_empty(), "the whole copy still runs");
        slot.seal(0).expect("a seal");
        let waits = landed(&notes);
        assert!(
            matches!(waits[..], [w] if w >= 440.0),
            "the next copy waits for this one, whose note has both waits: {waits:?}"
        );
        // What a request waits for prices the next save, not the whole copy.
        let of_copy = |n: &CacheNote| match n {
            CacheNote::Landed { bytes, .. } => Some(*bytes),
            _ => None,
        };
        let bytes = notes.lock().expect("notes").iter().find_map(of_copy);
        let bytes = bytes.expect("a landed note");
        let near = |ms: Option<f64>, want: f64| ms.is_some_and(|ms| (ms - want).abs() < 1e-6);
        let (off, on) = (
            slot.rate.wait_ms(bytes, false),
            slot.rate.wait_ms(bytes, true),
        );
        let path = slot.rate.estimate_ms(bytes);
        assert!(
            near(off, 40.0) && near(on, 5.0) && near(path, 400.0),
            "a state as large keeps another conversation {off:?} ms, a turn that goes on {on:?} \
             and a request that copies it {path:?}"
        );
        assert_eq!(stats.begun.load(SeqCst), 2);
        // One that goes on, then another before the slot is read.
        let (mut slot, stats, notes) = staged_slot(times, 2);
        let a = served(&mut slot, 0, &first);
        slot.select(0).expect("a select");
        let on = outcome(&mut slot, &next_turn(&first, &a.tokens, "<｜User｜>then ")).timings;
        assert_eq!(slot.rows().err().expect("refused").0, IN_FLIGHT.to_string());
        let t = std::time::Instant::now();
        slot.settle(0).expect("the slot is read");
        let read_ms = super::ms_since(t);
        slot.rows().expect("the slot is free");
        assert!(
            on.cache_ms >= 5.0 && on.cache_ms < 40.0,
            "cache_ms {} of the turn that goes on",
            on.cache_ms
        );
        assert!(
            (40.0..200.0).contains(&read_ms),
            "{read_ms} ms until any call may take the slot"
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a write under a copy");
        assert!(landed(&notes).is_empty(), "the whole copy still runs");
    }

    /// A request that shares only the start of the conversation whose copy
    /// runs cuts the slot once the copy has read it; one that takes the copied
    /// state back waits for all of the copy, which is what it reads.
    #[test]
    fn a_cut_waits_for_the_slot_to_be_read_and_a_return_for_the_whole_copy() {
        let ms = Duration::from_millis;
        let shares = "<｜User｜>the cat sat on the mat and the ";
        let (mut slot, stats, notes) = staged_slot([ms(400), ms(40), ms(5)], 2);
        served(&mut slot, 0, &enc(shares));
        slot.select(0).expect("a select");
        let cut = outcome(&mut slot, &enc("<｜User｜>the cat so a ")).timings;
        assert!(cut.cache_n > 0, "a cut, not a reset");
        assert!(
            (40.0..200.0).contains(&cut.cache_ms),
            "cache_ms {} of a cut: the slot is read in 40 ms",
            cut.cache_ms
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a cut under a copy");
        let back = outcome(&mut slot, &enc(&format!("{shares}dog "))).timings;
        assert!(back.cache_n > cut.cache_n, "the state is taken back");
        let of_load = |n: &CacheNote| match n {
            CacheNote::Load { waited_ms, .. } => Some(*waited_ms),
            _ => None,
        };
        let waited = notes.lock().expect("notes").iter().find_map(of_load);
        assert!(
            waited.is_some_and(|ms| ms >= 400.0),
            "{waited:?} ms waited for the state, which is whole in 400 ms"
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a state read under its copy");
    }

    /// The copy of a state the cache does not hold, which a cache file was
    /// written from, leaves the slot once it has landed: the next turn finds it
    /// so and waits for nothing, and its staging is free.
    #[test]
    fn a_copy_the_cache_does_not_hold_gives_its_staging_back_once_it_landed() {
        let ms = Duration::from_millis;
        let (mut slot, stats, _) = fronted_slot(ms(400), ms(5), 2);
        let mut turn = enc("<｜User｜>the cat sat on the mat and the ");
        let mut next = |slot: &mut Slot| {
            slot.select(0).expect("a select");
            let o = outcome(slot, &turn);
            turn = next_turn(&turn, &o.tokens, "<｜User｜>then ");
            o.timings
        };
        next(&mut slot);
        let saved = slot.snapshot_for_save(0).ok().expect("a state");
        let state = Arc::downgrade(&saved.state);
        drop(saved);
        next(&mut slot);
        assert!(state.upgrade().is_some(), "its copy still runs");
        stats.land_copies();
        let t = next(&mut slot);
        assert!(t.cache_ms < 400.0, "cache_ms {}", t.cache_ms);
        assert!(state.upgrade().is_none(), "a landed copy nobody reads");
        assert_eq!(stats.hazards.load(SeqCst), 0);
    }

    /// A request that keeps enough of the slot to run under its copy's front,
    /// but that a cached state serves better, replaces the slot: it waits for
    /// all of the copy.
    #[test]
    fn a_request_a_cached_state_serves_better_waits_for_the_whole_copy() {
        let copy = Duration::from_millis(60);
        // The replies and the user's words after the first turn are the tail.
        let (mut slot, stats, notes) = fronted_slot(copy, Duration::from_millis(5), 24);
        let first = enc("<｜User｜>the cat sat on the mat and the dog sat on the mat and the cat ");
        let a = served(&mut slot, 0, &first);
        let long = next_turn(&first, &a.tokens, "<｜User｜>then ");
        let b = served(&mut slot, 0, &long);
        stats.land_copies();
        served(&mut slot, 0, &next_turn(&first, &a.tokens, "<｜User｜>so "));
        let back = next_turn(&long, &b.tokens, "<｜User｜>and ");
        let kept = slot.keep_of(&Held::from(back.clone()), true, None).2;
        let running = slot.saving[0].as_ref().expect("a running copy");
        assert!(
            running.copy.front(kept).is_some_and(|(from, _)| from > 0),
            "the {kept} positions the request shares with the slot reach the front"
        );
        slot.select(0).expect("a select");
        let t = outcome(&mut slot, &back).timings;
        assert!(
            t.cache_n > kept,
            "the cached state's {} positions",
            t.cache_n
        );
        assert!(t.cache_ms >= 60.0, "cache_ms {}", t.cache_ms);
        assert!(
            (notes.lock().expect("notes").iter()).any(|n| matches!(n, CacheNote::Load { .. })),
            "the state was put back"
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a state put over a copy");
    }

    const IN_FLIGHT: SaveInFlight = SaveInFlight { slot: 0 };

    /// The mock, its notes kept.
    struct Noted {
        inner: MockEngine,
        notes: Arc<Mutex<Vec<CacheNote>>>,
    }

    impl Engine for Noted {
        fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
            self.inner.snapshot_size()
        }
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
            self.inner.describe()
        }
        fn cache_ram(&self) -> u64 {
            self.inner.cache_ram()
        }
        fn slots(&self) -> usize {
            self.inner.slots()
        }
        fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.inner.select_slot(slot)
        }
        fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
            self.inner.snapshot()
        }
        fn snapshots_async(&self) -> bool {
            self.inner.snapshots_async()
        }
        fn snapshot_begin(&self) -> Result<crate::engine::Pending, StateError> {
            self.inner.snapshot_begin()
        }
        fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
            self.inner.resume(state)
        }
        fn resume_prefix(&mut self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
            self.inner.resume_prefix(state, n)
        }
        fn share_keepable(&self, from: usize, n: usize) -> usize {
            self.inner.share_keepable(from, n)
        }
        fn share_prefix(&mut self, from: usize, n: usize) -> Result<SharedPrefix, StateError> {
            self.inner.share_prefix(from, n)
        }
        fn note(&self, note: &CacheNote) {
            self.notes.lock().expect("the notes").push(note.clone());
        }
    }

    /// One request on `slot` of `s`, then its end as the worker books it.
    fn served(s: &mut Slot, slot: usize, ids: &[u32]) -> Outcome {
        s.select(slot).expect("a select");
        let o = outcome(s, ids);
        s.seal(slot).expect("a seal");
        o
    }

    const COPY: Duration = Duration::from_millis(60);

    /// A request's end begins the copy of its slot's state; the next
    /// conversation on that slot, arriving after the copy landed, cuts the
    /// slot with no snapshot on its path: none taken, its `cache_ms` well
    /// under the copy's time and no wait noted.
    #[test]
    fn a_conversation_switch_pays_no_snapshot_on_the_request_path() {
        let (mut slot, stats, notes) = async_slot(1, COPY, None);
        served(
            &mut slot,
            0,
            &enc("<｜User｜>the cat sat on the mat and the "),
        );
        stats.land_copies();
        let t = served(&mut slot, 0, &enc("xyz uvw xyz ")).timings;
        assert_eq!(
            stats.sync_snapshots.load(SeqCst),
            0,
            "the request path took a snapshot"
        );
        assert_eq!(stats.begun.load(SeqCst), 2, "a copy begun at each end");
        assert!(
            t.cache_ms < COPY.as_secs_f64() * 1e3 / 4.0,
            "cache_ms {} of a request that waits for nothing",
            t.cache_ms
        );
        let n = notes.lock().expect("notes");
        let waited: Vec<f64> = n
            .iter()
            .filter_map(|n| match n {
                CacheNote::Landed { waited_ms, .. } => Some(*waited_ms),
                _ => None,
            })
            .collect();
        assert_eq!(waited, [0.0], "the first copy landed unwaited: {n:?}");
    }

    /// A request that arrives while its slot's copy still runs waits for it
    /// before the slot's rows are cut: the wait is in `cache_ms` and in the
    /// `Landed` note, and no call ever rewrote rows the copy read.
    #[test]
    fn a_request_waits_for_its_slots_copy_before_it_cuts_the_rows() {
        let (mut slot, stats, notes) = async_slot(1, COPY, None);
        served(
            &mut slot,
            0,
            &enc("<｜User｜>the cat sat on the mat and the "),
        );
        let t = served(&mut slot, 0, &enc("xyz uvw xyz ")).timings;
        assert_eq!(stats.hazards.load(SeqCst), 0, "a cut under a copy");
        assert_eq!(stats.sync_snapshots.load(SeqCst), 0);
        assert!(
            t.cache_ms > COPY.as_secs_f64() * 1e3 / 4.0,
            "cache_ms {} of a request that had a copy to wait for",
            t.cache_ms
        );
        let n = notes.lock().expect("notes");
        assert!(
            n.iter()
                .any(|n| matches!(n, CacheNote::Landed { waited_ms, .. } if *waited_ms > 0.0)),
            "no wait noted: {n:?}"
        );
    }

    /// A cut, a reset or a resume of rows a copy still reads is
    /// [`SaveInFlight`], by name, and nothing is rewritten.
    #[test]
    fn a_rewrite_under_a_running_copy_is_save_in_flight() {
        let (mut slot, stats, _) = async_slot(1, COPY, None);
        served(
            &mut slot,
            0,
            &enc("<｜User｜>the cat sat on the mat and the "),
        );
        let err = slot.rows().err().expect("refused while the copy runs");
        assert_eq!(err.0, SaveInFlight { slot: 0 }.to_string());
        assert_eq!(stats.hazards.load(SeqCst), 0);
        slot.settle(0).expect("the wait");
        assert!(slot.rows().is_ok(), "once the copy has landed");
    }

    /// A request that shares a prefix with what another slot holds takes it
    /// from that slot ([`Engine::share_prefix`]) instead of evaluating it:
    /// its `cache_n` is the prefix, one share is noted, and its tokens are a
    /// fresh slot's; the other slot keeps its conversation, whose next turn
    /// keeps all it held; a cached state that keeps more wins over the share.
    #[test]
    fn a_request_takes_the_prefix_another_slot_holds() {
        let notes = Arc::new(Mutex::new(Vec::new()));
        let engine = Noted {
            inner: MockEngine::new(4096)
                .with_slots(2)
                .with_cache_ram(1 << 20)
                .with_shares(),
            notes: Arc::clone(&notes),
        };
        let mut slot = Slot::with_slots(Box::new(engine), 2);
        let system = "<｜User｜>the cat sat on the mat and the dog sat on the log ";
        let a = enc(&format!("{system}and the "));
        let b = enc(&format!("{system}so a "));
        let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        slot.select(0).expect("a select");
        let ra = outcome(&mut slot, &a);
        slot.select(1).expect("a select");
        let rb = outcome(&mut slot, &b);
        assert_eq!(rb.timings.cache_n, common, "the shared prefix kept");
        let shares: Vec<CacheNote> = (notes.lock().expect("notes").iter())
            .filter(|n| matches!(n, CacheNote::Share { .. }))
            .cloned()
            .collect();
        assert!(
            matches!(
                shares[..],
                [CacheNote::Share { from: 0, kept, slot_kept: 0, .. }] if kept == common
            ),
            "{shares:?}"
        );
        let mut fresh = Slot::new(Box::new(MockEngine::new(4096)));
        assert_eq!(
            rb.tokens,
            outcome(&mut fresh, &b).tokens,
            "a fresh slot's reply"
        );
        let mut a2 = a.clone();
        a2.extend(&ra.tokens);
        a2.extend(enc("<｜User｜>then "));
        slot.select(0).expect("a select");
        let ra2 = outcome(&mut slot, &a2);
        assert_eq!(
            ra2.timings.cache_n,
            a.len() + ra.tokens.len() - 1,
            "slot 0 keeps its turn"
        );
        slot.select(1).expect("a select");
        outcome(&mut slot, &enc("<｜User｜>xyz uvw xyz "));
        let mut b2 = b.clone();
        b2.extend(&rb.tokens);
        b2.extend(enc("<｜User｜>so "));
        let cached = outcome(&mut slot, &b2).timings.cache_n;
        assert_eq!(
            cached,
            b.len() + rb.tokens.len() - 1,
            "the cached state of slot 1's turn keeps more than slot 0's prefix"
        );
        let n = notes.lock().expect("notes");
        assert_eq!(
            n.iter()
                .filter(|n| matches!(n, CacheNote::Share { .. }))
                .count(),
            1,
            "{n:?}"
        );
        assert!(
            n.iter().any(|n| matches!(n, CacheNote::Load { .. })),
            "{n:?}"
        );
        drop(n);
        // Slot 1 moves to another prompt, its turn cached: that state keeps
        // the system prompt of slot 0's next turn, less than slot 0 holds.
        outcome(&mut slot, &enc("<｜User｜>one two three "));
        let mut a3 = a2.clone();
        a3.extend(&ra2.tokens);
        a3.extend(enc("<｜User｜>and "));
        let took = outcome(&mut slot, &a3).timings.cache_n;
        assert_eq!(
            took,
            a2.len() + ra2.tokens.len() - 1,
            "the share keeps more than the cached state"
        );
        let n = notes.lock().expect("notes");
        let last = n
            .iter()
            .rev()
            .find(|n| matches!(n, CacheNote::Share { .. } | CacheNote::Load { .. }));
        assert!(
            matches!(last, Some(CacheNote::Share { from: 0, kept, .. }) if *kept == took),
            "{n:?}"
        );
    }

    /// A pooled mock's cell: a state of the short prompts below fills one,
    /// and [`LONG`]'s two.
    const CELL: u64 = 512;

    const SHORT: [&str; 3] = [
        "<｜User｜>the cat sat on the mat and the ",
        "<｜User｜>xyz uvw xyz uvw xyz ",
        "<｜User｜>one two three four five six ",
    ];

    const LONG: &str = "<｜User｜>the quick brown fox jumps over the lazy dog and the quick brown \
        fox jumps over the lazy dog again and again until the dog gets up and chases the fox over \
        the hill and ";

    /// The save notes the server printed, in order: `(copied, off_path,
    /// fallback)`.
    fn saves(notes: &[CacheNote]) -> Vec<(bool, bool, Option<&'static str>)> {
        notes
            .iter()
            .filter_map(|n| match n {
                CacheNote::Save {
                    copied,
                    off_path,
                    fallback,
                    ..
                } => Some((*copied, *off_path, *fallback)),
                _ => None,
            })
            .collect()
    }

    /// Why each state the server evicted left, in order.
    fn evicted(notes: &[CacheNote]) -> Vec<&'static str> {
        notes
            .iter()
            .filter_map(|n| match n {
                CacheNote::Evict { why, .. } => Some(*why),
                _ => None,
            })
            .collect()
    }

    const NO_ROOM: &str = "the engine's staging pool had no room";

    /// A pool with no room for a state's copy gives up its oldest landed
    /// state, and no other once the copy fits: the copy is begun, no
    /// snapshot is taken on the request path, and the save names no
    /// fallback.
    #[test]
    fn a_full_pool_gives_up_its_oldest_landed_state_and_the_copy_is_begun() {
        let (mut slot, stats, notes) = async_slot(1, Duration::ZERO, Some(2));
        for p in SHORT {
            served(&mut slot, 0, &enc(p));
        }
        assert_eq!(
            stats.no_room.load(SeqCst),
            1,
            "the third copy found no room"
        );
        assert_eq!(stats.begun.load(SeqCst), 3, "a copy begun at each end");
        assert_eq!(
            stats.sync_snapshots.load(SeqCst),
            0,
            "the request path took a snapshot"
        );
        let n = notes.lock().expect("notes");
        assert_eq!(saves(&n), [(true, true, None); 3], "{n:?}");
        assert_eq!(evicted(&n), [NO_ROOM], "{n:?}");
    }

    /// When the room the oldest state gave back lies apart from the rest
    /// that is free, the next oldest leaves too, until the copy fits: it is
    /// begun, and no snapshot is taken on the request path. (The long state
    /// needs two cells next to each other; one of four is free, then two
    /// apart once the oldest left, then three, two of them together.)
    #[test]
    fn a_fragmented_pool_gives_up_landed_states_until_the_copy_fits() {
        let (mut slot, stats, notes) = async_slot(1, Duration::ZERO, Some(4));
        for p in SHORT {
            served(&mut slot, 0, &enc(p));
        }
        served(&mut slot, 0, &enc(LONG));
        assert_eq!(stats.no_room.load(SeqCst), 2, "full, then in pieces");
        assert_eq!(
            stats.begun.load(SeqCst),
            4,
            "the long state's copy was begun"
        );
        assert_eq!(
            stats.sync_snapshots.load(SeqCst),
            0,
            "the request path took a snapshot"
        );
        let n = notes.lock().expect("notes");
        assert_eq!(saves(&n), [(true, true, None); 4], "{n:?}");
        assert_eq!(
            evicted(&n),
            [NO_ROOM; 2],
            "two states left for the room: {n:?}"
        );
    }

    /// When no landed state is left to give up and the pool's free room is
    /// still in pieces, around a state whose copy still runs, the state is
    /// snapshotted on the request path and the `Save` names the pool
    /// `fragmented`. (Of three cells, slot 0's landed state holds the first
    /// and slot 1's running copy the second; the long state needs two next
    /// to each other.)
    #[test]
    fn a_pool_still_without_room_after_the_eviction_falls_back_named() {
        let (mut slot, stats, notes) = async_slot(2, COPY, Some(3));
        served(&mut slot, 0, &enc(SHORT[0]));
        slot.settle(0).expect("the first copy lands");
        served(&mut slot, 1, &enc(SHORT[1]));
        served(&mut slot, 0, &enc(LONG));
        assert_eq!(stats.no_room.load(SeqCst), 2, "full, then in pieces");
        assert_eq!(
            stats.sync_snapshots.load(SeqCst),
            1,
            "the long state's snapshot, on the request path"
        );
        assert_eq!(stats.hazards.load(SeqCst), 0, "a cut under a copy");
        let n = notes.lock().expect("notes");
        assert_eq!(
            saves(&n),
            [
                (true, true, None),
                (true, true, None),
                (true, false, Some("fragmented")),
            ],
            "{n:?}"
        );
        assert_eq!(
            evicted(&n),
            [NO_ROOM],
            "only the landed state left, never the running copy's: {n:?}"
        );
    }

    /// A state that passes the whole pool is snapshotted on the request path
    /// as `full` at once: no state leaves for room that cannot be made.
    #[test]
    fn a_state_over_the_whole_pool_evicts_nothing() {
        let (mut slot, stats, notes) = async_slot(1, Duration::ZERO, Some(1));
        served(&mut slot, 0, &enc(SHORT[0]));
        served(&mut slot, 0, &enc(LONG));
        assert_eq!(stats.sync_snapshots.load(SeqCst), 1);
        let n = notes.lock().expect("notes");
        assert_eq!(
            saves(&n),
            [(true, true, None), (true, false, Some("full"))],
            "{n:?}"
        );
        assert!(evicted(&n).is_empty(), "a state left for nothing: {n:?}");
    }

    #[test]
    fn a_sealed_sparse_state_is_not_copied_again_on_a_switch() {
        let log = Arc::new(Mutex::new(Log::default()));
        let mut slot = Slot::new(Box::new(Probe::new(1 << 20, false, &log)));
        outcome(&mut slot, &[10; 20]);
        slot.seal(0).expect("a sealed state");
        outcome(&mut slot, &[11; 20]);
        assert_eq!(log.lock().expect("the log").snapshots, 1);
    }

    #[test]
    fn an_over_budget_state_is_never_copied_for_seal_or_switch() {
        let (mock, stats) = MockEngine::new(4096)
            .with_cache_ram(CELL)
            .with_async_snapshots(Duration::ZERO);
        let notes = Arc::new(Mutex::new(Vec::new()));
        let mut slot = Slot::new(Box::new(Noted {
            inner: mock.with_staging(CELL, 1),
            notes: Arc::clone(&notes),
        }));
        served(&mut slot, 0, &enc(LONG));
        served(&mut slot, 0, &enc(SHORT[0]));
        assert_eq!(
            stats.sync_snapshots.load(SeqCst),
            0,
            "a switch or fallback copied an oversized state"
        );
        assert_eq!(
            stats.no_room.load(SeqCst),
            0,
            "an oversized state reached staging"
        );
        assert_eq!(
            stats.begun.load(SeqCst),
            1,
            "only the small state is copied"
        );
        assert!(
            notes
                .lock()
                .expect("notes")
                .iter()
                .any(|n| matches!(n, CacheNote::Skip { why, .. } if why.contains("budget")))
        );
    }

    #[test]
    fn snapshot_admission_uses_array_bytes_at_the_exact_budget() {
        for fits in [false, true] {
            let (mut slot, stats, _) = async_slot(1, Duration::ZERO, Some(2));
            outcome(&mut slot, &enc(SHORT[0]));
            let bytes = slot
                .engine
                .snapshot_size()
                .expect("a size")
                .expect("known bytes");
            slot.cache = crate::promptcache::PromptCache::new(bytes - u64::from(!fits));
            slot.seal(0).expect("a seal");
            assert_eq!(stats.begun.load(SeqCst), usize::from(fits));
            assert_eq!(stats.sync_snapshots.load(SeqCst), 0);
        }
    }

    /// A cache hit puts back the prefix the request keeps and nothing past
    /// it: the positions the engine took back are the kept ones, not the
    /// state's, and no state goes back whole.
    #[test]
    fn a_cache_hit_puts_back_only_the_prefix_it_keeps() {
        let (mut slot, stats, notes) = async_slot(1, COPY, None);
        let a1 = enc("<｜User｜>the cat sat on the mat and the dog sat on the log and the ");
        let o1 = served(&mut slot, 0, &a1);
        served(&mut slot, 0, &enc("xyz uvw xyz uvw xyz "));
        // A request that shares only the first 20 ids of the first.
        let mut a3 = a1[..20].to_vec();
        a3.extend(enc("qq rr ss "));
        let o3 = served(&mut slot, 0, &a3);
        assert_eq!(o3.timings.cache_n, 20, "{:?}", notes.lock().expect("notes"));
        assert_eq!(stats.resumed.load(SeqCst), 20, "positions put back");
        assert_eq!(stats.whole_resumes.load(SeqCst), 0);
        let held = a1.len() + o1.tokens.len() - 1;
        assert!(
            held > 20,
            "the fixture: the state holds more than the prefix"
        );
        let n = notes.lock().expect("notes");
        let load = n.iter().find_map(|n| match n {
            CacheNote::Load {
                positions, resumed, ..
            } => Some((*positions, *resumed)),
            _ => None,
        });
        assert_eq!(load, Some((held, 20)), "{n:?}");
    }
}

/// A prompt that carries an image, through [`Gen`] on the mock that takes
/// images: what the cache keeps of it and what the engine is fed. The mock's
/// context holds a span as its key's letters and the prompt `q\n` image `\n`
/// generates from the span, so a reply names the image the cache holds.
#[cfg(test)]
mod media_tests {
    use std::sync::{Arc, Mutex};

    use vision::{GridPlan, Patches};

    use super::{Gen, GenParams, Slot, quantum_end, sampler_of};
    use crate::engine::{Engine, EngineError, SamplingParams, Tokenizer};
    use crate::media::{Held, ImageKey, MediaFeed, MediaSpan, Prepared, Prompt};
    use crate::mock::{IMAGE_ID, MediaCall, MediaTokenizer, MockEngine};
    use crate::reasoning::{ThinkEntry, ThinkTags};
    use crate::sampling;

    /// `before`, an image of `len` positions and key `[key; 32]`, `after`.
    fn prompt(before: &str, len: usize, key: u8, after: &str) -> Prompt {
        let mut ids = MediaTokenizer.encode(before);
        let at = ids.len();
        ids.extend(std::iter::repeat_n(IMAGE_ID, len));
        ids.extend(MediaTokenizer.encode(after));
        let plan = GridPlan {
            n_llm_h: 1,
            n_llm_w: len,
            best_h: 1,
            best_w: len,
        };
        let feed = MediaFeed {
            at,
            key: ImageKey([key; 32]),
            prepared: Arc::new(Prepared::of_grid(
                len,
                Patches {
                    plan,
                    n_vit_h: 0,
                    n_vit_w: 0,
                    patch_len: 0,
                    bf16: Vec::new(),
                },
            )),
        };
        Prompt {
            held: Held {
                ids,
                media: vec![feed.span()],
            },
            feeds: vec![feed],
        }
    }

    /// One greedy request of four tokens: what the cache kept, and the tokens.
    fn run(slot: &mut Slot, p: &Prompt) -> Result<(usize, Vec<u32>), String> {
        let params = GenParams {
            n_predict: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let factory = sampling::reference_factory();
        let sampler = sampler_of(&factory, &params).expect("the reference refuses none");
        let mut g = Gen::new(slot, sampler, p.held.len(), &params);
        let o = g
            .run(
                slot,
                &p.held,
                &p.feeds,
                &params,
                None,
                &mut |_| Ok(()),
                &mut |_| {},
            )
            .map_err(|e| format!("{e:?}"))?;
        Ok((o.timings.cache_n, o.tokens))
    }

    /// The media mock on a slot of its own, and its log of image calls.
    fn media_slot() -> (Slot, Arc<Mutex<Vec<MediaCall>>>) {
        let (mock, log) = MockEngine::new(4096).with_media();
        (Slot::new(Box::new(mock)), log)
    }

    /// What `p` generates on a fresh slot.
    fn fresh(p: &Prompt) -> Vec<u32> {
        run(&mut media_slot().0, p).expect("a fresh generation").1
    }

    fn calls(log: &Mutex<Vec<MediaCall>>) -> Vec<MediaCall> {
        std::mem::take(&mut *log.lock().expect("the media log"))
    }

    /// A second chat whose image is another of the same size keeps nothing of
    /// the first's span: the ids are equal (every span position carries the
    /// image token), the image is not, so the reuse stops at the span's start
    /// and the span is fed again, and the reply is the one a fresh slot gives,
    /// not the first image's.
    #[test]
    fn another_image_of_one_size_stops_the_reuse_at_the_span() {
        let (mut slot, log) = media_slot();
        let a = prompt("q\n", 3, 1, "\n");
        let b = prompt("q\n", 3, 2, "\n");
        assert_eq!(a.held.ids, b.held.ids, "one size: the same ids");
        let (kept, from_a) = run(&mut slot, &a).expect("a");
        assert_eq!(kept, 0);
        assert_eq!(
            calls(&log),
            [MediaCall {
                ids: a.held.ids[..5].to_vec(),
                spans: a.held.media.clone(),
            }]
        );
        let (kept, from_b) = run(&mut slot, &b).expect("b");
        assert_eq!(kept, 2, "the span's start");
        assert_eq!(
            calls(&log),
            [MediaCall {
                ids: vec![IMAGE_ID; 3],
                spans: vec![MediaSpan {
                    at: 0,
                    len: 3,
                    key: ImageKey([2; 32]),
                }],
            }],
            "the span fed again at the call's own positions"
        );
        assert_eq!(from_b, fresh(&b), "the reply of b alone");
        assert_ne!(from_b, from_a, "the replies name their images");
    }

    /// The quantum's grid does not cut inside an image span
    /// ([`quantum_end`]): the multiples 4 and 8 inside the span over
    /// positions 2 to 10 are passed over, so the span rides one call, and the
    /// call ends on the next multiple, 12. A multiple at a span's start or
    /// end is not inside it: the span over 4 to 11 rides the call from 4 to
    /// 12.
    #[test]
    fn the_quantum_passes_over_the_multiples_inside_a_span() {
        let ends = |to: usize, feeds: &[MediaFeed]| {
            let next = |&at: &usize| (at < to).then(|| quantum_end(at, to, feeds, 4));
            let ends: Vec<usize> = std::iter::successors(Some(0), next).skip(1).collect();
            ends
        };
        let p = prompt("ab", 9, 1, "cdefgh");
        let to = p.held.ids.len() - 1;
        assert_eq!((p.feeds[0].at, to), (2, 16), "the prompt's layout");
        assert_eq!(ends(to, &p.feeds), [12, 16]);
        let p = prompt("abcd", 8, 1, "efghij");
        let to = p.held.ids.len() - 1;
        assert_eq!((p.feeds[0].at, to), (4, 17), "the prompt's layout");
        assert_eq!(ends(to, &p.feeds), [4, 12, 16, 17]);
    }

    /// The same image again keeps the span whole: the reuse passes its end,
    /// no image is fed, and the reply is a fresh slot's.
    #[test]
    fn the_same_image_keeps_the_span() {
        let (mut slot, log) = media_slot();
        let a = prompt("q\n", 3, 1, "\n");
        run(&mut slot, &a).expect("a");
        calls(&log);
        let again = prompt("q\n", 3, 1, "\nq\n");
        let (kept, got) = run(&mut slot, &again).expect("again");
        assert_eq!(kept, 6, "all a shares with it: past the span 2..5");
        assert_eq!(calls(&log), [], "a span kept whole is not fed again");
        assert_eq!(got, fresh(&again));
    }

    /// The media mock as a body that keeps only its checkpoints: one at the
    /// end of each prompt call (the positions it stood at after each), and
    /// every held position; it cuts a prompt call at every mark it is
    /// offered, as a seat whose cut keeps a ubatch walk on both sides does.
    struct Points {
        inner: MockEngine,
        pos: usize,
        points: Vec<usize>,
        /// [`Engine::least_run`].
        least: usize,
    }

    impl Points {
        fn call_end(&mut self, n: usize) {
            self.pos += n;
            self.points.push(self.pos);
        }
    }

    impl Engine for Points {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
            self.inner.media_model()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.call_end(ids.len());
            self.inner.prefill(ids)
        }
        fn prefill_media(&mut self, ids: &[u32], m: &[MediaFeed]) -> Result<(), EngineError> {
            self.call_end(ids.len());
            self.inner.prefill_media(ids, m)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.pos += 1;
            self.inner.next(last, out)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            (self.pos, self.points) = (0, Vec::new());
            self.inner.reset()
        }
        fn keepable(&self, n: usize) -> usize {
            if n >= self.pos {
                return self.pos;
            }
            self.points
                .iter()
                .copied()
                .filter(|&p| p <= n)
                .max()
                .unwrap_or(0)
        }
        fn cut(&mut self, n: usize) -> Result<(), EngineError> {
            self.pos = n;
            self.points.retain(|&p| p <= n);
            self.inner.cut(n)
        }
        fn least_run(&self) -> usize {
            self.least
        }
        fn prefill_splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
            marks
                .iter()
                .copied()
                .filter(|&u| first < u && u < end)
                .collect()
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    /// An image's start and end are marks of the prompt call
    /// ([`image_bounds`]): a body that keeps only its checkpoints and cuts at
    /// its marks takes one at each, so the same image under another question
    /// is kept whole and not fed again, another image at the same place keeps
    /// the text before it and feeds only its own, and each reply is a fresh
    /// slot's. The image is fed as a call of its own; the text around it is
    /// text calls. An engine whose least run is longer than the text and the
    /// image cuts at both all the same. Mutants: `marked_cuts` without the image
    /// ends keeps 0 for the same image and feeds it again; without the starts,
    /// another image keeps 0; an image's ends held to the least run, both.
    #[test]
    fn an_image_start_and_end_are_marks_that_keep_the_text_and_the_image() {
        for least in [0, 1000] {
            image_ends_are_kept(least);
        }
    }

    /// The clauses above of an engine whose least run is `least`.
    fn image_ends_are_kept(least: usize) {
        let (mock, log) = MockEngine::new(4096).with_media();
        let engine = Points {
            inner: mock,
            pos: 0,
            points: Vec::new(),
            least,
        };
        let mut slot = Slot::new(Box::new(engine));
        let image = |held: &Held, key: u8| MediaCall {
            ids: held.ids[2..5].to_vec(),
            spans: vec![MediaSpan {
                at: 0,
                len: 3,
                key: ImageKey([key; 32]),
            }],
        };
        let a = prompt("q\n", 3, 1, "\nwhat is it\n");
        run(&mut slot, &a).expect("a");
        assert_eq!(
            calls(&log),
            [image(&a.held, 1)],
            "the image's call runs from the span's start to its end"
        );
        let other = prompt("q\n", 3, 1, "\nhow many colours\n");
        let (kept, got) = run(&mut slot, &other).expect("the same image, another question");
        assert_eq!(kept, 5, "the checkpoint at the image's end");
        assert_eq!(calls(&log), [], "an image kept whole is not fed again");
        assert_eq!(got, fresh(&other));
        let b = prompt("q\n", 3, 2, "\nwhat is it\n");
        let (kept, got) = run(&mut slot, &b).expect("another image at the same place");
        assert_eq!(
            kept, 2,
            "the checkpoint at the image's start: the text before it"
        );
        assert_eq!(
            calls(&log),
            [image(&b.held, 2)],
            "only the other image is fed"
        );
        assert_eq!(got, fresh(&b));
    }

    /// The media mock that keeps only multiples of four positions.
    struct Fours(MockEngine);

    impl Engine for Fours {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.0.tokenizer()
        }
        fn media_model(&self) -> Option<crate::media::SharedMediaModel> {
            self.0.media_model()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.0.prefill(ids)
        }
        fn prefill_media(&mut self, ids: &[u32], m: &[MediaFeed]) -> Result<(), EngineError> {
            self.0.prefill_media(ids, m)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.0.next(last, out)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.0.reset()
        }
        fn keepable(&self, n: usize) -> usize {
            self.0.keepable(n) / 4 * 4
        }
        fn cut(&mut self, n: usize) -> Result<(), EngineError> {
            self.0.cut(n)
        }
        fn ctx_max(&self) -> usize {
            self.0.ctx_max()
        }
        fn describe(&self) -> String {
            self.0.describe()
        }
    }

    /// An engine whose keep would end inside a span keeps none of the span:
    /// the keep goes back to the span's start and the engine is asked again,
    /// so the span is fed whole and the reply is a fresh slot's.
    #[test]
    fn a_keep_inside_a_span_goes_back_to_its_start() {
        let (mock, log) = MockEngine::new(4096).with_media();
        let mut slot = Slot::new(Box::new(Fours(mock)));
        let a = prompt("abcde", 5, 1, "\n");
        run(&mut slot, &a).expect("a");
        calls(&log);
        let again = prompt("abcde", 5, 1, "\nq\n");
        let (kept, got) = run(&mut slot, &again).expect("a keep inside the span");
        assert_eq!(
            kept, 4,
            "11 shared, 8 lies inside 5..10, then 5 rounds to 4"
        );
        assert_eq!(
            calls(&log),
            [MediaCall {
                ids: again.held.ids[4..again.held.len() - 1].to_vec(),
                spans: vec![MediaSpan {
                    at: 1,
                    len: 5,
                    key: ImageKey([1; 32]),
                }],
            }]
        );
        assert_eq!(got, fresh(&again));
    }
}

#[cfg(test)]
mod slot_tests {
    use std::sync::Arc;

    use super::Slot;
    use crate::engine::{Engine, EngineError, SlotRow, Tokenizer};
    use crate::media::Held;
    use crate::mock::MockEngine;

    /// The two-slot mock whose steps of several slots answer nothing.
    struct Mute(MockEngine);

    impl Engine for Mute {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.0.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.0.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.0.next(last, out)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.0.reset()
        }
        fn ctx_max(&self) -> usize {
            self.0.ctx_max()
        }
        fn describe(&self) -> String {
            self.0.describe()
        }
        fn slots(&self) -> usize {
            self.0.slots()
        }
        fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.0.select_slot(slot)
        }
        fn step_slots(&mut self, _rows: &mut [SlotRow<'_>]) -> Result<(), EngineError> {
            Ok(())
        }
    }

    fn rows() -> Vec<SlotRow<'static>> {
        (0..2)
            .map(|slot| SlotRow {
                slot,
                last: 10,
                logits: None,
                next: 0,
            })
            .collect()
    }

    /// A step of several slots books each row's id on its own slot, and a
    /// row the engine leaves unanswered is a named error, never id 0.
    #[test]
    fn a_step_of_several_slots_books_each_and_names_a_row_left_unanswered() {
        let mut slot = Slot::with_slots(Box::new(MockEngine::new(64).with_slots(2)), 2);
        let mut r = rows();
        slot.step_slots(&mut r).expect("the mock answers");
        let want = Held::from(vec![10]);
        assert_eq!((slot.held_of(0), slot.held_of(1)), (&want, &want));
        let mut mute = Slot::with_slots(Box::new(Mute(MockEngine::new(64).with_slots(2))), 2);
        let e = mute
            .step_slots(&mut rows())
            .expect_err("a row left unanswered");
        assert!(
            e.to_string().contains("answered slot 0 with id 4294967295"),
            "{e}"
        );
    }
}

#[cfg(test)]
mod think_tests {
    use std::sync::{Arc, Mutex};

    use super::{GenParams, LOOP_RUN_MIN, Outcome, Repeats, Slot, StopKind, Timings, generate};
    use crate::engine::{Drafted, Engine, EngineError, SamplingParams, Tokenizer};
    use crate::media::MediaFeed;
    use crate::mock::{DraftMock, MockEngine, MockTokenizer};
    use crate::reasoning::{ThinkEntry, ThinkTags};
    use crate::sampling;

    /// An engine behind a log of every id fed to it: `prefill`'s, every
    /// step's `last`, and a pass's `last` and kept tokens but its last.
    struct Fed<E> {
        inner: E,
        fed: Arc<Mutex<Vec<u32>>>,
    }

    impl<E: Engine> Engine for Fed<E> {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.fed.lock().expect("fed").extend_from_slice(ids);
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.fed.lock().expect("fed").push(last);
            self.inner.next(last, out)
        }
        fn prefill_next(
            &mut self,
            ids: &[u32],
            media: &[MediaFeed],
            marks: &[usize],
            out: Option<&mut [f32]>,
        ) -> Result<u32, EngineError> {
            self.fed.lock().expect("fed").extend_from_slice(ids);
            self.inner.prefill_next(ids, media, marks, out)
        }
        fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
            let d = self.inner.advance(last, out)?;
            let mut fed = self.fed.lock().expect("fed");
            fed.push(last);
            fed.extend(&out[..out.len() - 1]);
            Ok(d)
        }
        fn advance_rows(&self) -> usize {
            self.inner.advance_rows()
        }
        fn steps_answer_tail(&self) -> bool {
            self.inner.steps_answer_tail()
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.inner.reset()
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    /// One greedy generation of at most 8 tokens of `prompt` with `budget`,
    /// and every id the engine was fed. A prompt holding `<think>` twice makes
    /// the mock echo `a`, `<think>`, `a`, `<think>` forever after the span
    /// opens, so only the forced close ever closes the span; one holding
    /// `<think></think>` makes it close the span itself on its first token.
    fn run_on<E: Engine + 'static>(
        inner: E,
        prompt: &str,
        budget: Option<usize>,
    ) -> (Vec<u32>, Outcome) {
        run_with(inner, prompt, |p| p.reasoning_budget = budget)
    }

    /// [`run_on`] with the request's parameters as `set` leaves them.
    fn run_with<E: Engine + 'static>(
        inner: E,
        prompt: &str,
        set: impl FnOnce(&mut GenParams),
    ) -> (Vec<u32>, Outcome) {
        let fed = Arc::new(Mutex::new(Vec::new()));
        let mut slot = Slot::new(Box::new(Fed {
            inner,
            fed: Arc::clone(&fed),
        }));
        let ids = MockTokenizer.encode(prompt);
        let mut p = GenParams {
            n_predict: 8,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think_entry: ThinkEntry::of_prompt(prompt),
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        set(&mut p);
        let mut tim = Timings::default();
        let o = generate(
            &mut slot,
            &sampling::reference_factory(),
            &ids,
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("a generation");
        let fed = std::mem::take(&mut *fed.lock().expect("fed"));
        (fed, o)
    }

    fn run(prompt: &str, budget: Option<usize>) -> (Vec<u32>, Outcome) {
        run_on(MockEngine::new(4096), prompt, budget)
    }

    /// A mock that books every [`Engine::prefill_next`] it takes, then runs
    /// it as the default does.
    struct Closes {
        inner: MockEngine,
        calls: Arc<Mutex<Vec<Vec<u32>>>>,
    }

    impl Engine for Closes {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.inner.next(last, out)
        }
        fn prefill_next(
            &mut self,
            ids: &[u32],
            media: &[MediaFeed],
            marks: &[usize],
            out: Option<&mut [f32]>,
        ) -> Result<u32, EngineError> {
            self.calls.lock().expect("calls").push(ids.to_vec());
            self.inner.prefill_next(ids, media, marks, out)
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.inner.reset()
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    /// A prompt's last call and the step of its last id reach the engine as
    /// one `prefill_next` carrying the whole prompt, the step of no other id
    /// among them, and the answer is the two calls'.
    #[test]
    fn a_prompt_closes_in_one_call_with_its_last_id() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let closes = Closes {
            inner: MockEngine::new(4096),
            calls: Arc::clone(&calls),
        };
        let prompt = "qaqa";
        let (fed, o) = run_on(closes, prompt, None);
        let (fed_two, two) = run(prompt, None);
        let calls = std::mem::take(&mut *calls.lock().expect("calls"));
        assert_eq!(calls, vec![MockTokenizer.encode(prompt)]);
        assert_eq!(o.tokens, two.tokens);
        assert_eq!(fed, fed_two);
    }

    /// The mock ids these tests spell: `q`, `a`, the span's open and close.
    const Q: u32 = 6 + 113;
    const A: u32 = 6 + 97;
    const CLOSE: u32 = 5;

    /// A budget of 3 spends on the third generated id and the next id the
    /// engine is fed is the close id, which is taken, counted and fed itself.
    #[test]
    fn the_budget_spends_into_the_forced_close() {
        assert_eq!(MockTokenizer.encode("</think>"), vec![CLOSE]);
        let (fed, o) = run("q<think>aa<think>", Some(3));
        // `a`, `<think>`, `a` spent, the close forced, the eos the model
        // answers after it.
        assert_eq!(o.tokens, vec![A, 4, A, CLOSE, MockTokenizer.eos()]);
        assert_eq!(o.timings.predicted_n, 5, "the close counts like any token");
        assert_eq!(o.stop, StopKind::Eos);
        // The prompt's four prefill ids and its last, the three spent ids,
        // then the close.
        assert_eq!(fed, vec![Q, 4, A, A, 4, A, 4, A, CLOSE]);
    }

    /// A budget of 0 forces the close before any model token: the first taken
    /// id is the close id, and the engine is fed nothing the model answered.
    #[test]
    fn a_budget_of_zero_closes_before_any_model_token() {
        let (fed, o) = run("q<think>aa<think>", Some(0));
        assert_eq!(o.tokens, vec![CLOSE, MockTokenizer.eos()]);
        assert_eq!(fed, vec![Q, 4, A, A, 4, CLOSE]);
    }

    /// A close the model makes itself retires the tracker: the fed ids and
    /// the tokens are a no-budget run's exactly.
    #[test]
    fn a_natural_close_retires_the_tracker() {
        let prompt = "z<think></think>abab<think>";
        let (fed, with) = run(prompt, Some(4));
        let (fed_free, without) = run(prompt, None);
        assert_eq!(with.tokens, without.tokens);
        assert_eq!(fed, fed_free);
        assert!(
            with.tokens.len() > 4,
            "the budget is smaller than the run, or it pins nothing"
        );
    }

    /// A drafting engine stops passing near the limit: a pass of 2 rows needs
    /// the budget to hold 2, so with 4 the loop steps once at 1 left and the
    /// force fires at exactly 4 taken ids. The pass the span's close itself
    /// opens afterwards is the normal flow resumed, its eos ending the run.
    #[test]
    fn a_pass_waits_for_the_budget_to_hold_its_rows() {
        let (fed, o) = run_on(DraftMock::new(4096), "q<think>aa<think>", Some(4));
        assert_eq!(o.tokens, vec![A, 4, A, 4, CLOSE, MockTokenizer.eos()]);
        // The prompt's four prefill ids and its last, the pass's `a` and
        // `<think>`, then the gated step's `a` (a second pass here would feed
        // `a` and `<think>` again), the armed step's `<think>`, the close, and
        // the eos the pass the retired span opens kept.
        assert_eq!(
            fed,
            vec![Q, 4, A, A, 4, A, 4, A, 4, CLOSE, MockTokenizer.eos()]
        );
    }

    /// A draft that keeps a whole pass of `rows` ids, then one fewer on each
    /// pass after it down to one and round again: every count of ids a pass
    /// keeps, at the width of a Qwen3.8 MTP pass (4), which [`DraftMock`]'s
    /// two rows do not reach. Its ids are the plain mock's, whatever the
    /// pass keeps.
    struct Wide {
        inner: MockEngine,
        rows: usize,
        passes: usize,
        steps_tail: bool,
    }

    impl Engine for Wide {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.inner.next(last, out)
        }
        fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
            let keep = self.rows - self.passes % self.rows;
            self.passes += 1;
            let mut id = last;
            for _ in 0..keep {
                id = self.inner.next(id, None)?;
                out.push(id);
            }
            Ok(Drafted {
                proposed: self.rows - 1,
                accepted: keep - 1,
            })
        }
        fn advance_rows(&self) -> usize {
            self.rows
        }
        fn steps_answer_tail(&self) -> bool {
            self.steps_tail
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.passes = 0;
            self.inner.reset()
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    /// The budgets `1..=most` at which `drafted`'s run of `abcabcabc` was fed
    /// other than the plain mock's run, each with how many ids more it was
    /// fed; every run's tokens are the plain run's.
    fn fed_past_the_answer<E: Engine + 'static>(
        drafted: impl Fn() -> E,
        most: usize,
    ) -> Vec<(usize, i64)> {
        let mut worse = Vec::new();
        for n in 1..=most {
            let set = |p: &mut GenParams| p.n_predict = n as i64;
            let (fed_plain, plain) = run_with(MockEngine::new(4096), "abcabcabc", set);
            let (fed_draft, draft) = run_with(drafted(), "abcabcabc", set);
            assert_eq!(draft.tokens, plain.tokens, "n_predict {n}: the tokens");
            if fed_draft != fed_plain {
                worse.push((n, fed_draft.len() as i64 - fed_plain.len() as i64));
            }
        }
        worse
    }

    /// An engine that declares [`Engine::steps_answer_tail`] is fed, for an
    /// answer its budget ends, exactly what the plain mock's steps feed: no
    /// pass keeps a row past the answer's last id, at every budget from 1 to
    /// 14 on two rows (the passes' keep cycling accepted and refused) and
    /// from 1 to 20 on four rows, every count of ids a pass keeps. Mutant:
    /// the pump ignoring the declaration (a pass wherever the budget holds
    /// one id) feeds one id more at the budgets 2, 4, 7, 9, 12 and 14 on two
    /// rows.
    #[test]
    fn a_declared_tail_leaves_the_sequence_its_steps_leave() {
        let two = fed_past_the_answer(|| DraftMock::new(4096).stepping_answer_tail(), 14);
        assert_eq!(
            two,
            [],
            "two rows: (budget, ids fed more) of the budgets that differ"
        );
        let four = fed_past_the_answer(
            || Wide {
                inner: MockEngine::new(4096),
                rows: 4,
                passes: 0,
                steps_tail: true,
            },
            20,
        );
        assert_eq!(
            four,
            [],
            "four rows: (budget, ids fed more) of the budgets that differ"
        );
    }

    /// An engine that does not declare it passes wherever its budget holds
    /// one id, the last pass keeping rows past the answer's end: on two rows
    /// the drafted run is fed one id more at the budgets 2, 4, 7, 9, 12 and 14
    /// of 1 to 14, and on four rows (the mock's passes keeping 4, 3, 2, 1 ids
    /// in turn) by one to three ids at the twelve budgets listed of 1 to 20.
    /// The default cannot flip to stepping the tail without this test going
    /// red.
    #[test]
    fn an_engine_without_the_declaration_passes_to_the_end_of_its_budget() {
        let two = fed_past_the_answer(|| DraftMock::new(4096), 14);
        assert_eq!(two, [(2, 1), (4, 1), (7, 1), (9, 1), (12, 1), (14, 1)]);
        let four = fed_past_the_answer(
            || Wide {
                inner: MockEngine::new(4096),
                rows: 4,
                passes: 0,
                steps_tail: false,
            },
            20,
        );
        assert_eq!(
            four,
            [
                (2, 3),
                (3, 2),
                (4, 1),
                (6, 2),
                (7, 1),
                (9, 1),
                (12, 3),
                (13, 2),
                (14, 1),
                (16, 2),
                (17, 1),
                (19, 1)
            ]
        );
    }

    /// KNOWN GAP, pinned as it is: an answer ended by a stop string leaves
    /// the rows of its window past the stop. The draft's window `[ca]`
    /// verified the ids after the stop word's, `held` took them with `last`
    /// (`Slot::advance`) and nothing cuts them, so on an engine that declares
    /// [`Engine::steps_answer_tail`] too the engine is fed one id more than
    /// the plain run's steps feed (`a`, the id past the stop word), declared
    /// or not. The same holds for an answer ended by a loop guard, an error or
    /// a closed connection. A continued request then reads that row by the
    /// other arm. Closing it means committing a window's rows only after the
    /// answer has taken them (consume-then-commit, `Gen::advanced`); then this
    /// test asserts no id more and loses its name's "still".
    #[test]
    fn a_stop_string_still_leaves_the_window_rows_past_the_answer() {
        let set = |p: &mut GenParams| {
            p.n_predict = 64;
            p.stop = vec!["ca".to_owned()];
        };
        let (fed_plain, plain) = run_with(MockEngine::new(4096), "abcabcabc", set);
        let (fed_draft, draft) = run_with(
            DraftMock::new(4096).stepping_answer_tail(),
            "abcabcabc",
            set,
        );
        assert_eq!(draft.tokens, plain.tokens, "the answer's tokens");
        assert_eq!(draft.stop, StopKind::Word);
        assert_eq!(fed_plain.len(), 12);
        assert_eq!(fed_draft.len(), 13, "one row past the stop word's answer");
        assert_eq!(fed_draft[..12], fed_plain[..]);
        assert_eq!(fed_draft[12], A, "the id past the stop word");
    }

    /// The mock ids the model-opened cases spell: `x` and `y`. A prompt
    /// `x<think>yx` ends in plain text, and the mock's first answer is the
    /// `<think>` its earlier occurrence taught (the prompt's `x` follows with
    /// it): the model opens the span itself.
    const X: u32 = 6 + 120;
    const Y: u32 = 6 + 121;

    /// A span the model opens itself: the opening id spends nothing, no close
    /// id is forced before it, and the budget counts the ids after it until
    /// the forced close retires the tracker.
    #[test]
    fn a_model_opened_span_spends_from_its_open_tag() {
        let (fed, o) = run("x<think>yx", Some(2));
        assert_eq!(o.tokens, vec![4, Y, X, CLOSE, MockTokenizer.eos()]);
        assert_eq!(fed, vec![X, 4, Y, X, 4, Y, X, CLOSE]);
    }

    /// A budget of 0 over a model-opened span forces the close from the first
    /// id inside it — the model's opening `<think>` passes, as the start tag
    /// is where the sampler begins, and the second taken id is the close.
    #[test]
    fn a_budget_of_zero_forces_after_the_model_opens() {
        let (fed, o) = run("x<think>yx", Some(0));
        assert_eq!(o.tokens, vec![4, CLOSE, MockTokenizer.eos()]);
        assert_eq!(fed, vec![X, 4, Y, X, 4, CLOSE]);
    }

    /// The loop guard over a span of at most 1024 ids, on `inner`.
    fn guarded<E: Engine + 'static>(inner: E, prompt: &str, on: bool) -> Outcome {
        run_with(inner, prompt, |p| {
            p.n_predict = 1024;
            p.reasoning_loop = on;
        })
        .1
    }

    /// The guard ends a span that repeats `a`, `<think>`: the run of period 2
    /// reaches [`LOOP_RUN_MIN`] at the 258th id, which ends the generation
    /// with its text out, on a drafting engine too, whose pass's ids past it
    /// are dropped. Unguarded, the span runs to the limit. A span the model
    /// opens is read after its start tag: `y`, `x`, `<think>` repeat from the
    /// second id, so its loop ends one id later than a read from the first.
    #[test]
    fn the_loop_guard_ends_a_span_that_repeats_a_cycle() {
        let prompt = "q<think>aa<think>";
        for o in [
            guarded(MockEngine::new(4096), prompt, true),
            guarded(DraftMock::new(4096), prompt, true),
        ] {
            assert_eq!((o.stop, o.tokens.len()), (StopKind::Loop, LOOP_RUN_MIN + 2));
            assert_eq!(o.content, "a<think>".repeat(LOOP_RUN_MIN / 2 + 1));
        }
        let free = guarded(MockEngine::new(4096), prompt, false);
        assert_eq!((free.stop, free.tokens.len()), (StopKind::Limit, 1024));
        let opened = guarded(MockEngine::new(4096), "x<think>yx", true);
        assert_eq!(&opened.tokens[..4], [4, Y, X, 4]);
        assert_eq!(
            (opened.stop, opened.tokens.len()),
            (StopKind::Loop, 1 + LOOP_RUN_MIN + 3)
        );
    }

    /// A cycle after the span closed is the answer's: the model closes the
    /// span on its first id, then repeats `a`, `b`, `<think>`, `</think>` to
    /// the limit.
    #[test]
    fn the_loop_guard_leaves_the_answer_alone() {
        let o = guarded(MockEngine::new(4096), "z<think></think>abab<think>", true);
        assert_eq!(o.tokens[0], CLOSE);
        assert_eq!((o.stop, o.tokens.len()), (StopKind::Limit, 1024));
    }

    /// A cycle longer than [`LOOP_RUN_MIN`] is a loop once two whole copies
    /// stand: 300 distinct ids twice end in a loop at the 600th id, not
    /// before. One id repeated is a loop at [`LOOP_RUN_MIN`] + 1 ids; repeats
    /// that are not in a row are none.
    #[test]
    fn a_loop_holds_two_copies_of_its_cycle() {
        let first = |ids: &[u32]| {
            let mut r = Repeats::new();
            (1..=ids.len()).find(|&n| r.looped(&ids[..n]))
        };
        let long: Vec<u32> = (0..300).chain(0..300).chain(0..300).collect();
        assert_eq!(first(&long), Some(600));
        assert_eq!(first(&[7; 400]), Some(LOOP_RUN_MIN + 1));
        assert_eq!(first(&long[..599]), None);
        let at_limit: Vec<u32> = (0..1024).chain(0..1024).collect();
        assert_eq!(first(&at_limit), Some(2048));
        let past_limit: Vec<u32> = (0..1025).chain(0..1025).collect();
        assert_eq!(first(&past_limit), None);
        let sparse: Vec<u32> = (0..300).flat_map(|k| [3 * k, 3 * k, 3 * k + 1]).collect();
        assert_eq!(
            first(&sparse),
            None,
            "300 repeats of period 1, never 2 in a row"
        );
    }
}

#[cfg(test)]
mod sampled_tests {
    use std::sync::{Arc, Mutex};

    use super::{Bias, GenError, GenParams, Outcome, Slot, Timings, biased, generate};
    use crate::engine::{Drafted, Engine, EngineError, Sampler, SamplingParams, Tokenizer};
    use crate::mock::{DraftMock, MockEngine, MockTokenizer};
    use crate::reasoning::{ThinkEntry, ThinkTags};
    use crate::sampling;

    fn ban(ids: &[u32]) -> Bias {
        Bias {
            add: Vec::new(),
            banned: ids.to_vec(),
        }
    }

    /// A request with a repeat penalty over the last `repeat_last_n` ids.
    fn penalized(repeat_last_n: usize) -> GenParams {
        GenParams {
            n_predict: 40,
            sampling: SamplingParams {
                temperature: 0.8,
                repeat_penalty: 1.1,
                repeat_last_n,
                seed: 7,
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
        }
    }

    #[test]
    fn a_greedy_banning_draw_ties_signed_zeros_by_id() {
        let mut draw = biased(None, ban(&[2]));
        for row in [[-0.0, 0.0, -1.0], [0.0, -0.0, -1.0]] {
            assert_eq!(draw.sample(&row, &[]), 0);
        }
        let mut draw = biased(None, ban(&[0]));
        assert_eq!(draw.sample(&[1.0, -0.0, 0.0], &[]), 1);
    }

    /// A draw's copy keeps the row's zero signs, adds each bias and puts a
    /// banned id at -inf whatever its bias.
    #[test]
    fn a_sampled_biased_draw_keeps_the_rows_zero_signs() {
        let sampler: Sampler = Box::new(|row: &[f32], history: &[u32]| {
            assert_eq!(row[0].to_bits(), (-0.0f32).to_bits());
            assert_eq!(row[1].to_bits(), 0.0f32.to_bits());
            assert_eq!(row[2], f32::NEG_INFINITY);
            assert_eq!(row[3], 1.5);
            assert_eq!(history, [4, 5]);
            sampling::argmax(row)
        });
        let bias = Bias {
            add: vec![(2, 5.0), (3, 2.5)],
            banned: vec![2],
        };
        let mut draw = biased(Some(sampler), bias);
        assert_eq!(draw.sample(&[-0.0, 0.0, -1.0, -1.0], &[4, 5]), 3);
    }

    /// [`DraftMock`] that logs what each request tells [`Engine::will_reply`].
    struct Replies {
        inner: DraftMock,
        replies: Arc<Mutex<Vec<Option<usize>>>>,
    }

    impl Engine for Replies {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.inner.next(last, out)
        }
        fn advance_rows(&self) -> usize {
            self.inner.advance_rows()
        }
        fn advance_sampled(
            &mut self,
            last: u32,
            history: Vec<u32>,
            sampler: Sampler,
            best: Option<usize>,
            out: &mut Vec<u32>,
        ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
            self.inner
                .advance_sampled(last, history, sampler, best, out)
        }
        fn drafts_sampled(&self) -> bool {
            self.inner.drafts_sampled()
        }
        fn will_reply(&mut self, tokens: Option<usize>) {
            self.replies.lock().expect("the replies").push(tokens);
        }
        fn reset(&mut self) -> Result<(), EngineError> {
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
            self.inner.describe()
        }
    }

    /// On an engine that drafts sampled requests, a sampled request tells it
    /// the tokens after its first, as a greedy one does (the passes make at
    /// most those), and so does the same request banning the end of
    /// generation, which draws in those passes too.
    #[test]
    fn a_sampled_request_tells_a_drafting_engine_its_passes() {
        let replies = Arc::new(Mutex::new(Vec::new()));
        let mut slot = Slot::new(Box::new(Replies {
            inner: DraftMock::new(4096),
            replies: Arc::clone(&replies),
        }));
        let ids = MockTokenizer.encode("abacadaeabacada");
        for ignore_eos in [false, true] {
            let p = GenParams {
                n_predict: 8,
                sampling: SamplingParams {
                    temperature: 0.8,
                    seed: 3,
                    ..SamplingParams::default()
                },
                stop: Vec::new(),
                ignore_eos,
                stream: false,
                timings_per_token: false,
                return_progress: false,
                include_usage: false,
                cache_prompt: true,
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
            let mut tim = Timings::default();
            generate(
                &mut slot,
                &sampling::reference_factory(),
                &ids,
                &p,
                &mut |_| Ok(()),
                &mut |_| {},
                &mut tim,
            )
            .expect("a generation");
        }
        assert_eq!(*replies.lock().expect("the replies"), [Some(7), Some(7)]);
    }

    /// On a drafting engine that declines sampled requests, a request that
    /// reads its rows runs plain steps and its `timings` name why
    /// (`draft_off`, the first of ignore_eos, logit_bias and sampling that
    /// holds, no draft counts); a greedy request drafts and carries the counts
    /// instead; an engine that drafts sampled requests takes the ignore_eos
    /// request in passes, and an engine that does not draft names nothing.
    #[test]
    fn a_request_a_drafting_engine_steps_says_why_in_its_timings() {
        let ids = MockTokenizer.encode("abacadaeabacada");
        let run = |engine: Box<dyn Engine>, ignore_eos: bool, temperature: f32| {
            let mut slot = Slot::new(engine);
            let p = GenParams {
                n_predict: 8,
                sampling: SamplingParams {
                    temperature,
                    seed: 3,
                    ..SamplingParams::default()
                },
                stop: Vec::new(),
                ignore_eos,
                stream: false,
                timings_per_token: false,
                return_progress: false,
                include_usage: false,
                cache_prompt: true,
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
            let mut tim = Timings::default();
            generate(
                &mut slot,
                &sampling::reference_factory(),
                &ids,
                &p,
                &mut |_| Ok(()),
                &mut |_| {},
                &mut tim,
            )
            .expect("a generation");
            tim
        };
        let declining = || Box::new(DraftMock::new(4096).without_sampled()) as Box<dyn Engine>;
        for (ignore_eos, temperature, why) in [(true, 0.0, "ignore_eos"), (false, 0.8, "sampling")]
        {
            let tim = run(declining(), ignore_eos, temperature);
            assert_eq!(tim.draft_off, Some(why), "{ignore_eos} {temperature}");
            assert_eq!(tim.draft_n, 0, "plain steps propose nothing");
            let v = tim.to_json();
            assert_eq!(v["draft_off"], why, "{v}");
            assert!(v.get("draft_n").is_none(), "{v}");
        }
        let greedy = run(declining(), false, 0.0);
        assert_eq!(greedy.draft_off, None);
        assert!(greedy.draft_n > 0, "a greedy request drafts");
        assert!(greedy.to_json().get("draft_off").is_none());
        let sampled = run(Box::new(DraftMock::new(4096)), true, 0.0);
        assert_eq!(sampled.draft_off, None, "an engine that drafts it passes");
        assert!(sampled.draft_n > 0);
        let plain = run(Box::new(MockEngine::new(4096)), true, 0.0);
        assert_eq!(plain.draft_off, None, "an engine with no draft names none");
    }

    /// A llama-bpe vocabulary as the server loads one (`tokenizer::Tokenizer::from_keys`
    /// through [`crate::vocab::Vocab`], whose decoder and special mapping the loop reads):
    /// the four CONTROL tokens below, then the byte-level alphabet minus the `'` the
    /// apostrophe special already spells, a vocabulary holding a text once. `foo ` and `'`
    /// are the spellings whose pieces the space cleaner does not release whole: `foo `
    /// releases `foo` and holds its space, and `'` after a held space is held whole
    /// (` ' ` starts with ` '`), where `<|start_header_id|>` no pattern starts.
    fn llama_bpe_vocab() -> Arc<dyn Tokenizer> {
        use gguf::Value;

        const SPECIALS: [&str; 4] = ["<|end_of_text|>", "<|start_header_id|>", "foo ", "'"];
        let bytes = tokenizer::byte_to_cpt_table().map(|c| char::from_u32(c).unwrap());
        let tokens: Vec<Value> = SPECIALS
            .iter()
            .map(|s| Value::String((*s).to_owned()))
            .chain(
                bytes
                    .iter()
                    .filter(|c| !SPECIALS.contains(&c.to_string().as_str()))
                    .map(|c| Value::String(c.to_string())),
            )
            .collect();
        let types: Vec<Value> = std::iter::repeat_n(Value::I32(3), SPECIALS.len())
            .chain(std::iter::repeat_n(
                Value::I32(1),
                tokens.len() - SPECIALS.len(),
            ))
            .collect();
        let vocab = tokenizer::Tokenizer::from_keys(&[
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            (
                "tokenizer.ggml.pre".into(),
                Value::String("llama-bpe".into()),
            ),
            ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Array(types)),
            ("tokenizer.ggml.merges".into(), Value::Array(vec![])),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(0)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
        ])
        .unwrap();
        Arc::new(crate::vocab::Vocab::new(vocab).unwrap())
    }

    /// One generation over [`llama_bpe_vocab`]: the prompt `prompt`, then the scripted ids
    /// `script`, its streamed text and special spans collected beside the outcome.
    fn llama_bpe_run(
        vocab: &Arc<dyn Tokenizer>,
        script: Vec<u32>,
        prompt: &str,
        n_predict: i64,
    ) -> (Result<Outcome, GenError>, String, Vec<(usize, usize)>) {
        let mut slot = Slot::new(Box::new(
            crate::mock::ScriptedEngine::from_ids(4096, script).with_tokenizer(Arc::clone(vocab)),
        ));
        let p = GenParams {
            n_predict,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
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
            think: ThinkTags::THINK,
            think_split: None,
            logprobs: None,
            constraint: None,
            unheld: None,
            logit_bias: Vec::new(),
            script: None,
        };
        let mut text = String::new();
        let mut specials = Vec::new();
        let mut tim = Timings::default();
        let r = generate(
            &mut slot,
            &sampling::reference_factory(),
            &vocab.encode(prompt),
            &p,
            &mut |ev| {
                if let super::Event::Text(t, s, _) = ev {
                    text.push_str(t);
                    specials.extend_from_slice(s);
                }
                Ok(())
            },
            &mut |_| {},
            &mut tim,
        );
        (r, text, specials)
    }

    /// The characters of reasoning an open span holds are those of the reply's own
    /// `reasoning_content`: the span's whole text, a held tail for a close tag the sequence ended
    /// in the middle of (`</thi`) included, since the splitter keeps it as reasoning when the
    /// stream ends. A span the text closed, and one it never opened, report none. Mutant:
    /// counting only what the push released (the held `</thi` is lost) is red on the first case.
    #[test]
    fn an_open_spans_characters_include_a_partial_close_tag_held_back() {
        use crate::reasoning::{ThinkEntry, ThinkSplit, ThinkTags};
        let open = || ThinkSplit::for_entry_with(ThinkEntry::Open, ThinkTags::THINK);
        let whole = |text: &str| {
            let mut split = open();
            let mut reasoning = split.push(text, &[]).reasoning;
            reasoning.push_str(&split.finish().reasoning);
            reasoning
        };
        for text in [
            "Need the time. Let me think",
            "Need the time. Let me think</thi",
            "Need the time. Let me think</",
            "Need the time. Let me think</think",
        ] {
            assert_eq!(
                super::span_open_chars_of(open(), text, &[]),
                Some(whole(text).chars().count()),
                "{text:?}"
            );
        }
        let partial = "Need the time.</thi";
        let pushed = open().push(partial, &[]).reasoning.chars().count();
        assert!(
            pushed < partial.chars().count(),
            "the splitter holds the partial close tag back: {pushed} of {}",
            partial.chars().count()
        );
        assert_eq!(
            super::span_open_chars_of(open(), partial, &[]),
            Some(partial.chars().count())
        );
        assert_eq!(
            super::span_open_chars_of(open(), "done</think>The answer.", &[]),
            None,
            "a closed span reports none"
        );
        let never = ThinkSplit::for_entry_with(ThinkEntry::Closed, ThinkTags::THINK);
        assert_eq!(super::span_open_chars_of(never, "no span here", &[]), None);
    }

    /// `think_open` and `think_chars` are in the timings JSON of a request whose sequence ended
    /// inside the think span, and only of that one.
    #[test]
    fn timings_name_an_open_span_only_where_there_is_one() {
        let clean = Timings::default().to_json();
        assert!(clean.get("think_open").is_none() && clean.get("think_chars").is_none());
        let open = Timings {
            think_open: true,
            think_chars: 37,
            ..Timings::default()
        }
        .to_json();
        assert_eq!(open["think_open"], true);
        assert_eq!(open["think_chars"], 37);
    }

    /// `script_cut` is in the timings JSON of a request whose answer the output-language
    /// filter left with a broken sequence, and only of that one.
    #[test]
    fn timings_name_a_cut_character_only_where_there_is_one() {
        assert!(Timings::default().to_json().get("script_cut").is_none());
        let cut = Timings {
            script_cut: 3,
            ..Timings::default()
        };
        assert_eq!(cut.to_json()["script_cut"], 3);
    }

    /// A llama-bpe special id pushed from an empty decoder keeps its whole text in its
    /// piece, so the loop's special mapping finds the text at the piece's end:
    /// `<|start_header_id|>` is 19 bytes none of the cleaner's patterns starts.
    #[test]
    fn a_llama_bpe_special_pushed_from_an_empty_decoder_does_not_panic() {
        let vocab = llama_bpe_vocab();
        let (r, text, specials) = llama_bpe_run(&vocab, vec![1], "x", 1);
        let outcome = r.expect("a generation");
        assert_eq!(text, "<|start_header_id|>");
        assert_eq!(outcome.specials, [(0, 19)]);
        assert_eq!(specials, [(0, 19)]);
    }

    /// A special whose piece the cleaner cuts short ends the request by name:
    /// `foo ` streams `foo` while its whole decoded text keeps the space, so no
    /// place in the piece holds the text.
    ///
    /// FAIL-first: the span mapping expected the special's whole decoded text
    /// at its piece's end and panicked on `foo `.
    #[test]
    fn a_special_the_cleaner_cuts_short_ends_the_request() {
        let vocab = llama_bpe_vocab();
        let (r, ..) = llama_bpe_run(&vocab, vec![2], "x", 1);
        assert!(
            matches!(&r, Err(GenError::SpecialPiece(2))),
            "foo: {:?}",
            r.err()
        );
    }

    /// A special the cleaner holds whole, so no piece carries it at all, ends the
    /// request by name too: a lone `'` after a space makes ` ' `, whose prefix
    /// ` '` the cleaner holds for the piece that completes it, which never comes.
    ///
    /// FAIL-first: without its piece the special's span was lost silently.
    #[test]
    fn a_special_the_cleaner_holds_whole_ends_the_request() {
        let vocab = llama_bpe_vocab();
        let space = *vocab.encode(" ").first().expect("the space is a token");
        let (r, ..) = llama_bpe_run(&vocab, vec![space, 3], "x", 2);
        assert!(
            matches!(&r, Err(GenError::SpecialPiece(3))),
            "apostrophe: {:?}",
            r.err()
        );
    }

    #[test]
    fn gen_history_is_bounded_and_lent_pick_supports_best_pairs() {
        let mut slot = Slot::new(Box::new(MockEngine::new(4096)));
        let prompt = MockTokenizer.encode("abacadaeabacadaeabacada");
        let seen_lens: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen_lens);
        let inner = sampling::sampler_factory();
        let factory: crate::engine::SamplerFactory = Arc::new(move |p: &SamplingParams| {
            let mut s = inner(p)?;
            let log = Arc::clone(&log);
            Ok(Box::new(move |row: &[f32], history: &[u32]| {
                log.lock().expect("seen_lens lock").push(history.len());
                s.sample(row, history)
            }))
        });

        let base = penalized;

        let mut tim = Timings::default();
        generate(
            &mut slot,
            &factory,
            &prompt,
            &base(8),
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("bounded-window generation");
        let lens = std::mem::take(&mut *seen_lens.lock().expect("seen_lens lock"));
        assert!(lens.len() >= 30, "expected >= 30 draws, got {}", lens.len());
        assert!(
            lens.iter().all(|&n| (8..16).contains(&n)),
            "history must stay within [window, 2 * window): {lens:?}"
        );

        generate(
            &mut slot,
            &factory,
            &prompt,
            &base(0),
            &mut |_| Ok(()),
            &mut |_| {},
            &mut tim,
        )
        .expect("zero-window generation");
        let lens0 = std::mem::take(&mut *seen_lens.lock().expect("seen_lens lock"));
        assert!(
            lens0.iter().all(|&n| n == 0),
            "history_window=0 must never accumulate tokens: {lens0:?}"
        );

        // Plain ChainSampler through Gen::draw supports direct best-pairs sampling,
        // while logprobs/bias requests return None and fall back to the full row.
        let chain = sampling::sampler_factory();
        let mut p = base(8);
        p.ignore_eos = false;
        let s = super::sampler_of(&chain, &p).expect("valid sampler");
        let mut g = super::Gen::new(&slot, s, prompt.len(), &p);
        g.lend_out(g.best);
        let best_id = g
            .draw
            .as_mut()
            .expect("pass sampler")
            .sample_best(&[(3, 9.0), (1, 2.0)], &[]);
        g.take_back();
        assert!(
            best_id.is_some(),
            "plain ChainSampler must support direct best-pairs sampling"
        );

        p.logprobs = Some(crate::api::logprobs::Ask::new(2, MockTokenizer.n_vocab()));
        let s = super::sampler_of(&chain, &p).expect("valid sampler");
        let mut g_lp = super::Gen::new(&slot, s, prompt.len(), &p);
        g_lp.lend_out(g_lp.best);
        let lp_id = g_lp
            .draw
            .as_mut()
            .expect("pass sampler")
            .sample_best(&[(3, 9.0), (1, 2.0)], &[]);
        g_lp.take_back();
        assert!(
            lp_id.is_none(),
            "logprobs request must decline best-pairs and read the full row"
        );

        let mut p_bias = base(8);
        p_bias.ignore_eos = false;
        p_bias.logit_bias = vec![(3, -5.0)];
        let s = super::sampler_of(&chain, &p_bias).expect("valid sampler");
        let mut g_bias = super::Gen::new(&slot, s, prompt.len(), &p_bias);
        g_bias.lend_out(g_bias.best);
        let bias_id = g_bias
            .draw
            .as_mut()
            .expect("pass sampler")
            .sample_best(&[(3, 9.0), (1, 2.0)], &[]);
        g_bias.take_back();
        assert!(
            bias_id.is_none(),
            "logit_bias request must decline best-pairs and read the full row"
        );

        let mut p_con = base(8);
        p_con.ignore_eos = false;
        let c_vocab = Arc::new(crate::constrain::Vocab::read(&MockTokenizer));
        let req_body = serde_json::json!({"response_format": {"type": "json_object"}});
        p_con.constraint = crate::constrain::request(
            req_body.as_object().expect("json object"),
            &crate::constrain::Ask {
                tok: &MockTokenizer,
                vocab: &c_vocab,
                format: crate::dsml::ToolFormat::Hermes,
                think: ThinkTags::THINK,
            },
        )
        .expect("valid json_object constraint")
        .constraint;
        assert!(
            p_con.constraint.is_some(),
            "json_object builds a constraint"
        );
        let s = super::sampler_of(&chain, &p_con).expect("valid sampler");
        let mut g_con = super::Gen::new(&slot, s, prompt.len(), &p_con);
        let best = g_con.pass_best();
        assert_eq!(best, Some(super::HELD_BEST));
        g_con.lend_out(best);
        let con_id = g_con
            .draw
            .as_mut()
            .expect("pass sampler")
            .sample_best(&[(3, 9.0), (1, 2.0)], &[]);
        g_con.take_back();
        assert_eq!(
            con_id,
            MockTokenizer.encode("{").first().copied(),
            "a program's pick is its own, whatever the best pairs hold"
        );
    }

    /// A program's pick from a pass that was asked for each row's best: a row whose
    /// best holds an allowed id is picked from it, greedy where that is the argmax
    /// from no logit; one whose best holds none is asked for whole, the id then the
    /// whole masked row's; and a row handed as if it were whole, which may be cut to
    /// its best, is refused by name, not picked from. Free text and a request with no
    /// program ask for no row whole.
    /// Mutants: `Pick::choose` without the refusal of a cut row (an id of what the cut
    /// left); `Pick::reads_whole` always true, or false.
    #[test]
    fn a_programs_pick_asks_for_the_row_its_best_does_not_decide() {
        use crate::engine::HELD_BEST;
        let id = |text: &str| MockTokenizer.encode(text)[0];
        let vocab = Arc::new(crate::constrain::Vocab::read(&MockTokenizer));
        let body = serde_json::json!({"response_format": {"type": "json_schema",
            "json_schema": {"name": "n", "schema": {"type": "integer"}}}});
        let held = crate::constrain::request(
            body.as_object().expect("json object"),
            &crate::constrain::Ask {
                tok: &MockTokenizer,
                vocab: &vocab,
                format: crate::dsml::ToolFormat::Hermes,
                think: ThinkTags::THINK,
            },
        )
        .expect("a schema of the subset")
        .constraint;
        let slot = Slot::new(Box::new(MockEngine::new(4096)));
        let mut row = vec![-9.0f32; MockTokenizer.n_vocab()];
        for (text, logit) in [("a", 9.0), ("b", 8.0), ("c", 7.0), ("4", 3.0), ("5", 1.0)] {
            row[id(text) as usize] = logit;
        }
        let listed = [(id("a"), 9.0), (id("4"), 3.0)];
        let forbidden = [(id("a"), 9.0), (id("b"), 8.0)];
        let mut cut = vec![f32::NEG_INFINITY; row.len()];
        for (id, logit) in forbidden {
            cut[id as usize] = logit;
        }
        for temperature in [0.0, 0.8] {
            let mut p = penalized(0);
            p.ignore_eos = false;
            p.sampling.temperature = temperature;
            p.sampling.top_k = 1;
            let new = |constraint: Option<crate::constrain::Constraint>| {
                let mut p = p.clone();
                p.constraint = constraint;
                let sampler = super::sampler_of(&sampling::sampler_factory(), &p);
                let mut g = super::Gen::new(&slot, sampler.expect("valid sampler"), 1, &p);
                let best = g.pass_best();
                g.lend_out(best);
                (g, best)
            };
            let (mut g, best) = new(held.clone());
            assert_eq!(best, Some(HELD_BEST));
            let draw = g.draw.as_mut().expect("pass sampler");
            assert!(!draw.take_argmax(id("a")), "a letter is no number's");
            assert_eq!(draw.sample_best(&listed, &[]), Some(id("4")));
            assert_eq!(draw.take_argmax(id("5")), temperature == 0.0);
            assert_eq!(draw.sample_best(&forbidden, &[]), None);
            assert!(draw.reads_whole());
            assert_eq!(draw.sample_whole(&row, &[]), id("4"));
            g.take_back();
            assert!(g.pick.refused.is_none(), "{temperature}");

            let (mut g, _) = new(held.clone());
            let draw = g.draw.as_mut().expect("pass sampler");
            assert_eq!(draw.sample_best(&forbidden, &[]), None);
            draw.sample(&cut, &[]);
            assert!(!draw.reads_whole(), "a refused pass reads no more");
            g.take_back();
            let (at, e, _) = g.pick.refused.as_ref().expect("the cut row is refused");
            assert_eq!(*at, 0);
            assert!(e.to_string().contains("no whole row"), "{e}");

            let (mut g, _) = new(None);
            let draw = g.draw.as_mut().expect("pass sampler");
            assert!(!draw.reads_whole(), "no program");
            assert_eq!(draw.sample(&cut, &[]), id("a"));
        }
    }

    #[test]
    fn greedy_ignore_eos_defers_logits_until_eos_argmax() {
        use std::sync::atomic::{AtomicUsize, Ordering};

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
                "deferred-test".to_owned()
            }
        }

        let eager = Arc::new(AtomicUsize::new(0));
        let deferred = Arc::new(AtomicUsize::new(0));
        let eos = MockTokenizer.eos();
        let engine = DeferredEngine {
            eos,
            step: 0,
            eager_reads: Arc::clone(&eager),
            deferred_reads: Arc::clone(&deferred),
        };
        let mut slot = Slot::new(Box::new(engine));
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
        let mut timings = Timings::default();
        let outcome = generate(
            &mut slot,
            &sampling::sampler_factory(),
            &[1, 2],
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut timings,
        )
        .expect("generation succeeds");
        assert_eq!(outcome.stop, super::StopKind::Limit);
        assert_eq!(outcome.tokens, vec![3, 3, 4, 3]);
        // Only the prefill close step (`prefill_next`) reads eagerly; the 3
        // decode steps defer logits and only step 2 (EOS argmax) calls last_logits.
        assert_eq!(eager.load(Ordering::Relaxed), 1);
        assert_eq!(deferred.load(Ordering::Relaxed), 1);
    }
}

#[cfg(test)]
mod message_start_tests {
    use serde_json::Value;

    use super::{LAST_STARTS, message_starts};
    use crate::mock::{agent_messages, render_messages as render, word_ids};
    use jinja::ChatTemplate;

    /// A prompt's first message start and its last [`LAST_STARTS`], ascending, with what the
    /// range `from + 1 ..` leaves out: the scan reads positions past `from` only, and a prompt of
    /// fewer starts than that hands back all of them once. Mutant: `LAST_STARTS` of 1 (the first
    /// and the last start only).
    #[test]
    fn the_first_start_and_the_last_three_are_handed_back() {
        let marker = [7, 8];
        let mut ids = vec![1_u32; 60];
        for at in [0, 5, 12, 20, 33, 47] {
            ids[at..at + 2].copy_from_slice(&marker);
        }
        assert_eq!(message_starts(&ids, &marker, 0), [5, 20, 33, 47]);
        assert_eq!(
            message_starts(&ids, &marker, 5),
            [12, 20, 33, 47],
            "past `from`"
        );
        assert_eq!(
            message_starts(&ids, &marker, 20),
            [33, 47],
            "no more than there are"
        );
        assert_eq!(message_starts(&ids, &marker, 33), [47]);
        assert_eq!(message_starts(&ids, &marker, 47), Vec::<usize>::new());
        assert_eq!(
            message_starts(&ids, &[], 0),
            Vec::<usize>::new(),
            "no marker, no mark"
        );
        assert_eq!(LAST_STARTS, 3);
    }

    /// What a chat template opens a message with, and which roles open with it.
    struct Family {
        name: &'static str,
        template: &'static str,
        marker: &'static str,
        /// The role of a tool message in a request for this template.
        tool_role: &'static str,
        /// The roles whose message starts with the marker.
        opens: &'static [&'static str],
        /// Whether the generation prompt starts with the marker too.
        header: bool,
    }

    const FAMILIES: [Family; 4] = [
        Family {
            name: "nemotron cascade (<think> header, tool role `tool`)",
            template: include_str!("../tests/fixtures/nemotron-cascade-chat-template.jinja"),
            marker: "<|im_start|>",
            tool_role: "tool",
            opens: &["system", "user", "assistant", "tool"],
            header: true,
        },
        Family {
            name: "qwen3.8 (ChatML)",
            template: include_str!("../tests/fixtures/qwen38-chat-template.jinja"),
            marker: "<|im_start|>",
            tool_role: "tool",
            opens: &["system", "user", "assistant", "tool"],
            header: true,
        },
        Family {
            name: "v4.1 (`<｜User｜>` opens the user and the tool message)",
            template: include_str!("../tests/fixtures/v41-chat-template.jinja"),
            marker: "<｜User｜>",
            tool_role: "tool",
            opens: &["user", "tool"],
            header: false,
        },
        Family {
            name: "inkling 2 (`<|message_user|>` opens the user message alone)",
            template: include_str!("../tests/fixtures/inkling2-mini-chat-template.jinja"),
            marker: "<|message_user|>",
            tool_role: "tool",
            opens: &["user"],
            header: false,
        },
    ];

    /// A conversation's prompt ids, the position each of its messages starts at (the ids of the
    /// messages before it, read off the rendering of those alone), and where the generation
    /// prompt starts.
    struct Prompt {
        ids: Vec<u32>,
        starts: Vec<usize>,
        header: usize,
    }

    fn prompt(template: &ChatTemplate, messages: &[Value]) -> Prompt {
        let full = render(template, messages, true);
        let starts = (0..messages.len())
            .map(|k| {
                if k == 0 {
                    return 0;
                }
                let before = render(template, &messages[..k], false);
                assert!(
                    full.starts_with(&before),
                    "message {k}: the rendering is no prefix"
                );
                word_ids(&before).len()
            })
            .collect();
        Prompt {
            ids: word_ids(&full),
            starts,
            header: word_ids(&render(template, messages, false)).len(),
        }
    }

    fn positions(ids: &[u32], marker: &[u32]) -> Vec<usize> {
        (0..ids.len())
            .filter(|&u| ids[u..].starts_with(marker))
            .collect()
    }

    /// The marks a prompt call `from..` takes by the rule: its first start past `from` and
    /// the last three.
    fn rule(starts: &[usize], from: usize) -> Vec<usize> {
        let at: Vec<usize> = starts.iter().copied().filter(|&u| u > from).collect();
        let mut marks: Vec<usize> = at
            .first()
            .into_iter()
            .chain(&at[at.len().saturating_sub(3)..])
            .copied()
            .collect();
        marks.dedup();
        marks
    }

    /// An agent's prompt of two tool rounds, rendered by each family's chat template: the marks
    /// a cold prompt call gets are its first message start and the last three starts — for a
    /// ChatML prompt the last two messages (the assistant's call, the tool's result) and the
    /// generation header the prompt ends on, which no engine cuts at — and the call a next turn
    /// resumes from the end of this prompt gets the new tool message and the header. Mutant:
    /// `LAST_STARTS` of 1, where a ChatML prompt's marks are its first start and its header alone.
    #[test]
    fn an_agent_prompts_marks_are_read_off_its_rendered_template() {
        for f in &FAMILIES {
            let template = ChatTemplate::parse(f.template).expect("the template parses");
            let marker = word_ids(f.marker);
            assert_eq!(marker.len(), 1, "{}: one id", f.name);
            let messages = agent_messages(2, f.tool_role);
            let at = prompt(&template, &messages);
            let mut opens: Vec<usize> = (1..messages.len())
                .filter(|&k| {
                    f.opens
                        .contains(&messages[k]["role"].as_str().expect("a role"))
                })
                .map(|k| at.starts[k])
                .collect();
            if f.header {
                opens.push(at.header);
            }
            let opening_system = usize::from(f.opens.contains(&"system"));
            assert_eq!(
                positions(&at.ids, &marker).len(),
                opens.len() + opening_system,
                "{}: the template writes the marker where its messages start and nowhere else",
                f.name
            );
            let cold = message_starts(&at.ids, &marker, 0);
            assert_eq!(cold, rule(&opens, 0), "{}: a cold prompt call", f.name);
            if f.header {
                // system, user, assistant, tool, assistant, tool, header
                assert_eq!(
                    cold,
                    [at.starts[1], at.starts[4], at.starts[5], at.header],
                    "{}",
                    f.name
                );
            }

            // The turn after this one's first round: the prompt of the first round ends where the
            // call resumes, one position short of it (the server steps the last id).
            let first_round = prompt(&template, &messages[..4]);
            let from = first_round.ids.len() - 1;
            let resumed = message_starts(&at.ids, &marker, from);
            assert_eq!(resumed, rule(&opens, from), "{}: the resumed call", f.name);
            if f.header {
                assert_eq!(resumed, [at.starts[5], at.header], "{}", f.name);
            }
        }
    }
}
