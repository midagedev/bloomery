//! The serve gate's clauses: the one owner of what a seat of a body on one card
//! is held to — it plans the two slots a body with resident
//! sequences serves ([`plan_names_the_slots`]), it loads
//! the file at the context it was asked for, it answers a chat turn with its
//! reasoning split at the model's own tags and its turn ending at the model's
//! own end token, and a request keeps the prefix it shares with the slot the
//! server holds ([`PREFIX`], `live_slot_keeps_the_prefix`: what holds and its
//! FAIL-first are that clause's doc).
//!
//! A seat gives the clauses its own facts ([`Clauses`]): the model word, the
//! records its server prints, the load and the listening record, the
//! architecture word its load record names, the file's layers, the tags of its
//! think span (none for a seat that serves plain text), the token that closes
//! its turn (none for a seat whose model never does), the context the server
//! is asked for and what its body's cut keeps
//! of a shared prefix ([`Cut`]); and what its chat request asks beside the
//! turn ([`Ask`]).
//!
//! A seat that keeps a saved prompt cache (its server prints a `cache` line with a budget) is also
//! held to what the cache is for: a conversation another one interrupted returns from the cache
//! ([`saved_state_returns`]); a seat with none skips that clause by name. A seat whose states are
//! copied off the request path is held to it by its server's log ([`saves_leave_the_request_path`]).
//!
//! Every seat is held to its plan's card bytes at the most context it serves
//! ([`card_bytes_hold_at_max_ctx`], the arm `serve_client` owns).
//!
//! A seat that serves a second slot is held to what its slots do together
//! ([`slots_together_as_alone`]): two requests in flight at once answer the ids each answers
//! alone, and the ids one slot answers in turn. [`second_slot_is_served`] is the three slot
//! clauses in one call ([`SecondSlot`]). A seat whose pass of several slots rounds otherwise than a
//! step is held to near ties instead ([`slots_together_keep_their_own`]).

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bloomery_gpu_gates::bind::Pass;
use bloomery_gpu_gates::record;
use bloomery_gpu_gates::serve_client::{
    MAX_CTX, MaxCtx, PREFIX_TEXT, SeatGate, Served, card_bytes_hold_at_max_ctx, check,
    completion_raw, completion_unended, curl, greedy, ids_of, json_of, plan_run, repeated_ids,
    server_log, slot_action, slot_erased, tokenized,
};
use bloomery_gpu_gates::tier::{self, Tag};
use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path};
use serde_json::json;

/// What a serve gate's seat gives the shared clauses.
pub struct Clauses {
    /// The gate's own name, as the `PASSED` line names it.
    pub gate: &'static str,
    /// The seat's model word (`--model`).
    pub model: &'static str,
    /// The records the seat's server prints.
    pub kinds: &'static [&'static record::Kind],
    /// The load record of the seat.
    pub load: &'static record::Kind,
    /// The listening record of the seat.
    pub listening: &'static record::Kind,
    /// The architecture word the load record names.
    pub arch: &'static str,
    /// The layers of the file the seat serves.
    pub layers: u64,
    /// The tags of the model's think span, as its vocabulary spells them; for a model with no
    /// span (Muse Spark's reasoning is a message to `self`), the two markers of its protocol
    /// the server must take out of the message. `None` for a model whose description names no
    /// tags and whose seat serves its reasoning inline as plain text: the message then has no
    /// tag to leak. A model whose reply has sections (Kimi K3) names the markup between them.
    pub think: Option<[&'static str; 2]>,
    /// The token that closes the model's turn, as its vocabulary spells it; `None` for a seat
    /// whose model never ends a turn inside the tokens a request asks for (a cut of the
    /// model's layers), whose [`ENDED`] clause is left by name to a model that does.
    pub turn_end: Option<&'static str>,
    /// The context the server is asked for.
    pub ctx: u64,
    /// What the seat's cut (`app::Keep`) keeps of a prefix a request shares with the slot:
    /// every held position, or the body's own smaller rule ([`Cut`]).
    pub cut: Cut,
}

/// What a seat's cut does with a prefix a request shares with the slot, as
/// the prefix clause reads it: the seat states its body's own rule
/// (`app::Keep for Body`).
pub enum Cut {
    /// Every held position: any shared prefix, shorter than what the slot
    /// holds or not, is kept whole.
    EveryPosition,
    /// The body's rule keeps a shared prefix shorter than what the slot holds
    /// only where the sequence stands — at the nearest checkpoint at or below
    /// it, and from an empty model where none is held — so a shorter shared
    /// prefix is kept only as a whole continuation of what the slot holds.
    WhereItStands,
    /// The body keeps a shared prefix shorter than what the slot holds only at a checkpoint a
    /// prompt call took (its start and its end), so a request that extends the last prompt keeps
    /// the call's end (the prompt but its last id, which the server steps), and answers as the
    /// same request on an empty slot does. The first request's reply is `CHECKPOINT_REPLY`
    /// tokens, long enough that the positions the cut takes back wrap every ring of the state (a
    /// window of 128 positions, a compressor's block of 128), and the requests after it ask
    /// `CHECKPOINT_AFTER`: a restore that leaves one ring out answers differently.
    Checkpoint,
    /// [`Cut::Checkpoint`]'s cut, on a body whose prompt pass is its steps' arithmetic only
    /// within a band past a few rows (Mistral 5: `gate_mistral5_real`'s `GDP_STATE_REL`):
    /// the request on an empty slot feeds as one pass the positions the live slot decoded as
    /// steps, so its ids part from the live slot's at the first near-tie. The clause keeps every
    /// count of [`Cut::Checkpoint`] and prints the same-answer reading as information; the
    /// seat's gate judges where the answers part in a clause of its own.
    CheckpointBand,
}

/// The tokens the chat request asks for at most, and the reasoning tokens the
/// budget lets the model spend before the server writes the close.
// PIN(2026-10-21): 64 → 512. MiniMax-M3's greedy answer to `TURN` ends its turn at
// 143 tokens (16 of reasoning, the rest content), past 64, so the turn-end clause
// read a cut answer (`finish_reason "length"`); 512 holds it 3.5×, and Solar-Open2
// stops under 64 either way. The clause still asks `stop` and no turn end in the
// message: red at 64, green at 512 on the same binary.
const MAX_TOKENS: u64 = 512;
const BUDGET: u64 = 16;

/// What the chat request asks beside the turn, and what its answer must hold: the reasoning
/// budget a think-span model's request carries, the effort a model with that knob is held to,
/// and whether the answer must carry reasoning.
#[derive(Clone, Copy)]
pub struct Ask {
    /// `reasoning_budget`: the reasoning tokens the server lets the model spend before it writes
    /// the span's close; `None` for a model with no span to close.
    pub budget: Option<u64>,
    /// `reasoning_effort`, where the template reads one.
    pub effort: Option<&'static str>,
    /// Whether [`CHAT`] requires reasoning in the message: false for a model that may answer a
    /// low-effort turn with none, whose reasoning is then read from the printed answer.
    pub reasons: bool,
}

impl Ask {
    /// A think-span model's request: the budget closes the span, the effort is the template's
    /// default and the message holds reasoning.
    pub const THINK_SPAN: Ask = Ask {
        budget: Some(BUDGET),
        effort: None,
        reasons: true,
    };
}

/// Polls of a second that bound the wait for a server to listen: a cold load
/// of the whole host set.
const LISTEN_POLLS: usize = 1000;

/// The chat turn the file answers.
const TURN: &str = "Name three primary colours.";

/// The saved-state clause's prompts: the texts the two conversations repeat to their lengths in
/// ids (the first, the one that is saved and returns; the second, the one that takes the slot
/// between), what A's second return appends, and the tokens each request makes.
const SAVED_A: &str = "The quick brown fox jumps over the lazy dog near the river bank.";
const SAVED_B: &str = "Colourless green ideas sleep furiously beside a silent grey sea.";
const SAVED_TAIL: &str = " Now answer in one short sentence.";
const SAVED_A_IDS: usize = 1024;
const SAVED_B_IDS: usize = 256;
const SAVED_N: usize = 16;
/// The tokens of the request that opens A by its head (A less its last id): one, which is never
/// fed back, so the slot holds the head's rows alone.
const SAVED_HEAD_N: usize = 1;

const SAVED: &str = "saved_state_returns";
const CHAT: &str = "chat_splits_the_reasoning_at_the_models_tags";
const ENDED: &str = "chat_ends_at_the_turn_end";
const ANSWERED: &str = "chat_answers_a_turn";
const PREFIX: &str = "live_slot_keeps_the_prefix";
const REPLY: &str = "live_slot_resumes_at_the_reply";

/// The tokens each request of the prefix clause asks for at most.
const PREFIX_TOKENS: u64 = 8;

/// The tokens the first request of [`Cut::Checkpoint`]'s prefix clause asks for: past the 128
/// positions a window ring and a compressor's block hold, so the positions a cut takes back
/// overwrite every row of both.
pub const CHECKPOINT_REPLY: u64 = 144;

/// The tokens the requests that follow it ask for at most: more than the 128 positions a window
/// ring and a compressor's block hold, so the positions after the restored one pass the next
/// block's end and read the compressed row the restored residues built, and a state a restore
/// got wrong shows in the ids.
const CHECKPOINT_AFTER: u64 = 160;

/// The question the prefix clause's first prompt asks after [`PREFIX_TEXT`].
const Q1: &str = "Which page did the clerk open first?";

/// The question the second prompt asks after the first's answer.
const Q2: &str = "And what did the oldest page record?";

/// The question the third prompt asks after [`PREFIX_TEXT`]: it differs from
/// [`Q1`] in its first word, so the two prompts' ids share the fixed text and
/// part inside it.
const Q3: &str = "What page did the clerk open first?";

/// The seat of `c`, the one server the clauses drive.
fn seat(c: &Clauses) -> SeatGate {
    SeatGate {
        model: c.model,
        kinds: c.kinds,
    }
}

/// The gate's own directory, the `--dir` flag every serve gate takes.
pub fn dir_of(c: &Clauses) -> Result<std::path::PathBuf, GateError> {
    seat(c).dir(&format!("usage: {} --dir <dir>", c.gate))
}

/// The gate's end: the `PASSED` line, or the failed clauses' own error.
pub fn finish(c: &Clauses, ok: bool) -> Result<(), GateError> {
    finished(
        c,
        ok,
        "serves two slots that answer as each does alone",
        "answers a chat turn with its reasoning split at the model's tags",
    )
}

/// [`finish`] for a seat whose body holds one sequence: no two-slot clause runs for it. Its line claims
/// no reasoning split, which is file-bound: a run on a cut prints that clause as skipped.
pub fn finish_one_slot(c: &Clauses, ok: bool) -> Result<(), GateError> {
    finished(c, ok, "serves one slot", "answers a chat turn")
}

/// [`finish`]'s line: `slots` and `chat` are its words for the slots the seat serves and for what the
/// chat turn held.
fn finished(c: &Clauses, ok: bool, slots: &str, chat: &str) -> Result<(), GateError> {
    if !ok {
        return Err(checks_failed());
    }
    println!(
        "PASSED: {} the seat {slots}, loads at the context it was asked for, {chat}, and keeps the \
         prefix a request shares with the slot by its cut's rule (live_slot_keeps_the_prefix)",
        c.gate
    );
    Ok(())
}

/// The `pass=` word of a `parallel` line, `None` for a line that is none.
fn pass_word_of(line: &str) -> Option<&str> {
    line.strip_prefix("parallel rule=slots ")?
        .rsplit_once(" pass=")
        .map(|(_, word)| word)
}

/// `plan_names_the_slots`: `--ctx` 2·[`Clauses::ctx`] `--parallel 2 --plan` exits 0 and its
/// stderr carries the `parallel` line of two slots a slot's [`Clauses::ctx`] wide whose `pass=` is
/// the word `pass` the seat's body declares (`turns`: a round of several is a select and a step
/// each; `one`: the busy rows are one pass of the body), and `--ctx` [`Clauses::ctx`] `--plan`
/// carries the one slot's (`pass=one`: a load of one slot runs no round of several,
/// [`Pass::of`]). The one owner of what every seat that serves a second slot is held to; the seat
/// that holds one sequence (`--model host`) refuses `--parallel 2` in its own gate. The plan line
/// prints the word and no width: how many slots one pass takes is the body's own (`SlotRows`) and
/// is held by [`slots_together_as_alone`]'s round counts. FAIL-first: a seat that serves several
/// slots in one pass while its gate declares `turns` (or the reverse) prints another word and the
/// clause is red naming both words; one that divides the context between its slots prints another
/// `slot_ctx` and the clause is red.
pub fn plan_names_the_slots(c: &Clauses, dir: &Path, pass: Pass) -> Result<bool, GateError> {
    plans_two_slots(&SecondSlot::of(c, &ref_model_path()?, pass), dir)
}

/// [`plan_names_the_slots`] of the seat `c` names.
fn plans_two_slots(c: &SecondSlot, dir: &Path) -> Result<bool, GateError> {
    let mut ok = true;
    let (file, pass) = (c.file, c.pass);
    let seat = SeatGate {
        model: c.model,
        kinds: c.kinds,
    };
    let total = (2 * c.ctx).to_string();
    let (status, _, text_two) = seat.plan(
        dir,
        "plan-two-slots",
        file,
        &["--ctx", &total, "--parallel", "2"],
    )?;
    let two_prefix = format!(
        "parallel rule=slots slots=2 slot_ctx={} total={total} ",
        c.ctx
    );
    let two_line = text_two.lines().find(|l| l.starts_with(&two_prefix));
    let two = status.success() && two_line.and_then(pass_word_of) == Some(pass.word());
    let ctx = c.ctx.to_string();
    let (status, _, text_one) = seat.plan(dir, "plan-one-slot", file, &["--ctx", &ctx])?;
    let one_prefix = format!(
        "parallel rule=slots slots=1 slot_ctx={} total={} ",
        c.ctx, c.ctx
    );
    let one_line = text_one.lines().find(|l| l.starts_with(&one_prefix));
    let one = status.success() && one_line.and_then(pass_word_of) == Some(Pass::One.word());
    println!(
        "ctx {total} --parallel 2: two slots, the seat declares pass={} and the line says {:?} \
         {two}; ctx {ctx}: one slot, pass=one, the line says {:?} {one}",
        pass.word(),
        two_line.and_then(pass_word_of),
        one_line.and_then(pass_word_of),
    );
    if !(two && one) {
        println!("plan-two-slots stderr:\n{text_two}\nplan-one-slot stderr:\n{text_one}");
    }
    check(&mut ok, "plan_names_the_slots", two && one);
    Ok(ok)
}

/// A server of two slots over the file at `--ctx` 2·[`Clauses::ctx`] in `<dir>/two-slots`,
/// `more` adding the seat's own environment and arguments (it is given that directory): its
/// address, the handle and its stderr log.
pub fn two_slot_server(
    c: &Clauses,
    dir: &Path,
    more: impl FnOnce(&Path, &mut std::process::Command, &mut Vec<String>) -> Result<(), GateError>,
) -> Result<(Served, String, std::path::PathBuf), GateError> {
    let d = dir.join("two-slots");
    std::fs::create_dir_all(&d)?;
    let file = ref_model_path()?;
    let (mut cmd, mut all) = seat(c).command(&file)?;
    let total = (2 * c.ctx).to_string();
    for a in ["--port", "0", "--ctx", &total, "--parallel", "2"] {
        all.push(a.to_owned());
    }
    more(&d, &mut cmd, &mut all)?;
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let mut s = Served::spawn_cmd(cmd, &all, &d)?;
    let err_log = d.join("server.err");
    let addr = s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
    Ok((s, addr, err_log))
}

/// The slot a `/completion` answer ran on.
pub fn slot_of(v: &serde_json::Value) -> Result<u64, GateError> {
    Ok(v["id_slot"]
        .as_u64()
        .ok_or("a /completion answer without id_slot")?)
}

/// `two_slots_load`: the `load` and `listening` records of the server [`two_slot_server`]
/// started (its stderr log `err_log`) name two slots and a slot's [`Clauses::ctx`].
pub fn two_slots_load(c: &Clauses, err_log: &Path) -> Result<bool, GateError> {
    loads_two_slots((c.kinds, c.load, c.listening), c.ctx, err_log)
}

/// [`two_slots_load`] of a seat whose server prints `kinds`, its load record `load` and its
/// listening record `listening`, at a slot's context `ctx`.
fn loads_two_slots(
    (kinds, load, listening): (
        &'static [&'static record::Kind],
        &record::Kind,
        &record::Kind,
    ),
    ctx: u64,
    err_log: &Path,
) -> Result<bool, GateError> {
    let mut ok = true;
    let log = server_log(err_log, kinds)?;
    let (load, listen) = (log.one(load)?, log.one(listening)?);
    let held = load.u64("slots")? == 2
        && load.u64("ctx")? == ctx
        && listen.u64("slots")? == 2
        && listen.u64("ctx")? == ctx;
    println!(
        "two slots: load {:?}; listening {:?} {held}",
        load.line(),
        listen.line()
    );
    check(&mut ok, "two_slots_load", held);
    Ok(ok)
}

/// What a seat gives [`second_slot_is_served`]: the facts of it the three slot clauses read, for
/// a gate with no [`Clauses`] of its own.
pub struct SecondSlot<'a> {
    /// The gate's own name, as the lines name it.
    pub gate: &'static str,
    /// The seat's model word (`--model`).
    pub model: &'static str,
    /// The records the seat's server prints.
    pub kinds: &'static [&'static record::Kind],
    /// The load record of the seat.
    pub load: &'static record::Kind,
    /// The listening record of the seat.
    pub listening: &'static record::Kind,
    /// The file the seat serves.
    pub file: &'a Path,
    /// The context of one slot.
    pub ctx: u64,
    /// What the seat's body declares ([`Slots::pass`]).
    pub pass: Pass,
}

impl<'a> SecondSlot<'a> {
    /// The seat of `c` on `file`, whose body declares `pass`.
    #[must_use]
    pub fn of(c: &Clauses, file: &'a Path, pass: Pass) -> SecondSlot<'a> {
        SecondSlot {
            gate: c.gate,
            model: c.model,
            kinds: c.kinds,
            load: c.load,
            listening: c.listening,
            file,
            ctx: c.ctx,
            pass,
        }
    }

    /// The seat's servers for the clauses of two slots.
    pub fn slots(&'a self) -> Slots<'a> {
        Slots {
            gate: self.gate,
            command: Box::new(|| {
                SeatGate {
                    model: self.model,
                    kinds: self.kinds,
                }
                .command(self.file)
            }),
            slot_ctx: self.ctx,
            erase: true,
            pass: self.pass,
            twist: Twist::default(),
            past_eos: false,
        }
    }
}

/// The slot clauses of a seat whose body holds resident sequences: [`plan_names_the_slots`],
/// [`slots_together_as_alone`], and [`two_slots_load`] read from the log of that clause's
/// two-slot server, so the file is loaded no extra time. FAIL-first (round slotgate, 2026-12-22):
/// a `swap_seq` that leaves the recurrent state (or, for a body with none, the K/V planes) where
/// it stands parts the ids of `slots_together_as_alone`.
pub fn second_slot_is_served(c: &SecondSlot, dir: &Path) -> Result<bool, GateError> {
    let mut ok = plans_two_slots(c, dir)?;
    let slots = c.slots();
    ok &= slots_together_as_alone(&slots, dir)?;
    let err_log = dir.join("slots-together").join("two").join("server.err");
    match loads_two_slots((c.kinds, c.load, c.listening), c.ctx, &err_log) {
        Ok(held) => ok &= held,
        Err(e) => {
            println!(
                "two slots: the two-slot server's log {}: {e}",
                err_log.display()
            );
            check(&mut ok, "two_slots_load", false);
        }
    }
    Ok(ok)
}

/// The clauses on one server: `load_and_listen` and the chat; the server is
/// stopped at the end.
pub fn served(c: &Clauses, dir: &Path) -> Result<bool, GateError> {
    served_with(c, dir, Ask::THINK_SPAN)
}

/// [`served`] with the chat request `ask` says.
pub fn served_with(c: &Clauses, dir: &Path, ask: Ask) -> Result<bool, GateError> {
    served_with_more(
        c,
        dir,
        ask,
        (true, &[]),
        &mut |_: &dyn Fn(&str) -> String, _: &Path| Ok(true),
    )
}

/// Each of `levers` on `cmd`, set to its value, or removed from the environment where `None`, so a
/// value in the gate's own environment cannot stand in for unset.
fn set_levers(cmd: &mut Command, levers: &[(&str, Option<&str>)]) {
    for &(lever, value) in levers {
        match value {
            Some(v) => cmd.env(lever, v),
            None => cmd.env_remove(lever),
        };
    }
}

/// A seat's own clauses on the running server: a request by its path, and the run's folder.
type More<'a> = &'a mut dyn FnMut(&dyn Fn(&str) -> String, &Path) -> Result<bool, GateError>;

/// [`served_with`], and the seat's own clauses `more` on the same server after the shared ones,
/// before it stops: `more` gets the server's URL maker and the server's directory, and returns
/// whether its clauses held. `records_residency` says whether the seat resolves a residency word
/// and prints its `residency lever` record (every seat but one whose body keeps every expert where
/// the plan put it): true, the record is required; false, the experts stay put as under `off` and
/// the log holding a record is a failure, so a seat that starts to resolve a word is noticed.
/// `levers` are set on both servers (the clauses' and the max-context one) to their value, or
/// removed from their environment where `None`: a seat whose exact-ids holds need a lever's arm,
/// `BLOOMERY_RESIDENCY=off` where its unset runs the machine, names it at the call.
pub fn served_with_more(
    c: &Clauses,
    dir: &Path,
    ask: Ask,
    (records_residency, levers): (bool, &[(&str, Option<&str>)]),
    more: More<'_>,
) -> Result<bool, GateError> {
    let mut ok = true;
    let d = dir.join("serve");
    std::fs::create_dir_all(&d)?;
    let file = ref_model_path()?;
    let (mut cmd, mut all) = seat(c).command(&file)?;
    set_levers(&mut cmd, levers);
    all.extend(
        ["--port", "0", "--ctx", &c.ctx.to_string()]
            .iter()
            .map(|a| (*a).to_owned()),
    );
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let mut s = Served::spawn_cmd(cmd, &all, &d)?;
    let err_log = d.join("server.err");
    let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
        Ok(addr) => addr,
        Err(e) => {
            println!("the server never listened: {e}");
            check(&mut ok, "load_and_listen", false);
            return Ok(ok);
        }
    };
    let records = server_log(&err_log, c.kinds)?;
    let load = records.one(c.load)?;
    let listen = records.one(c.listening)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let (health, _) = curl(&url("/health"), None, false)?;
    let loaded = load.word("arch")? == c.arch
        && load.u64("slots")? == 1
        && load.u64("layers")? == c.layers
        && load.u64("ctx")? == c.ctx;
    let listening = listen.u64("slots")? == 1 && listen.u64("ctx")? == c.ctx;
    let in_order = load.at() < listen.at();
    println!(
        "serve at {addr}: load {:?}; listening {:?}; load names {}, one slot, {} layers and ctx \
         {} {loaded}; listening names one slot and ctx {} {listening}; load before listening \
         {in_order}; /health {health}",
        load.line(),
        listen.line(),
        c.arch,
        c.layers,
        c.ctx,
        c.ctx
    );
    check(
        &mut ok,
        "load_and_listen",
        loaded && listening && in_order && health == 200,
    );
    // The turn is answered on any file; its reasoning and its end read what the model writes, which
    // a cut of the model's layers does not write, so those two are the real file's.
    let (answered, split, ended) = match chat(c, ask, &url, &d) {
        Ok(verdicts) => verdicts,
        Err(e) => {
            println!("{CHAT}: {e}");
            (false, false, false)
        }
    };
    check(&mut ok, ANSWERED, answered);
    if tier::run_clause(CHAT, Tag::FileBound)? {
        check(&mut ok, CHAT, split);
    }
    if tier::run_clause(ENDED, Tag::FileBound)? {
        match c.turn_end {
            Some(_) => check(&mut ok, ENDED, ended),
            None => println!(
                "skip {ENDED}: the {model} seat's model never ends a turn inside the tokens a \
                 request asks for, so the clause is left to a model that does",
                model = c.model
            ),
        }
    }
    if tier::run_clause(PREFIX, Tag::SelfConsistency)? {
        let lever = if records_residency {
            records
                .one(&record::RESIDENCY_LEVER)?
                .word("residency")?
                .to_owned()
        } else {
            if records.first(&record::RESIDENCY_LEVER)?.is_some() {
                return Err(format!(
                    "the {} seat is declared to resolve no residency, and its log holds a                      `residency lever` record",
                    c.model
                )
                .into());
            }
            "off".to_owned()
        };
        check(
            &mut ok,
            PREFIX,
            live_slot_keeps_the_prefix(c, &url, &d, &lever)?,
        );
    }
    // The other cuts' second prompt of the clause above goes on from the reply already.
    if matches!(c.cut, Cut::Checkpoint) && tier::run_clause(REPLY, Tag::SelfConsistency)? {
        check(&mut ok, REPLY, live_slot_resumes_at_the_reply(c, &url, &d)?);
    }
    ok &= saved_state_returns(&SavedSeat::of(c), &err_log, &url, &d)?;
    ok &= more(&url, &d)?;
    println!("server stopped: {}", s.stop()?);
    ok &= card_bytes_hold_at_max_ctx(
        MAX_CTX,
        &MaxCtx {
            dir: &dir.join("max-ctx"),
            kinds: c.kinds,
            listening: c.listening,
        },
        || {
            let (mut cmd, mut all) = seat(c).command(&ref_model_path()?)?;
            set_levers(&mut cmd, levers);
            all.extend(["--port", "0"].iter().map(|a| (*a).to_owned()));
            Ok((cmd, all))
        },
    )?;
    Ok(ok)
}

/// The budget a server's `cache` line prints (`cache ram=<bytes> …`), `None` for a server that
/// prints none: a seat with no saved prompt cache.
fn cache_ram_of(err_log: &Path) -> Result<Option<u64>, GateError> {
    let text =
        std::fs::read_to_string(err_log).map_err(|e| format!("read {}: {e}", err_log.display()))?;
    let Some(line) = text.lines().find(|l| l.starts_with("cache ram=")) else {
        return Ok(None);
    };
    let ram = line["cache ram=".len()..]
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| format!("the cache line {line:?} names no budget"))?;
    Ok(Some(ram))
}

/// What [`saved_state_returns`] asks of a seat.
struct SavedSeat {
    model: &'static str,
    kinds: &'static [&'static record::Kind],
    /// The seat's cut is [`Cut::CheckpointBand`].
    band: bool,
    /// The body moves no expert, so two runs answer the same ids whatever the residency record says.
    experts_stay: bool,
}

impl SavedSeat {
    fn of(c: &Clauses) -> SavedSeat {
        SavedSeat {
            model: c.model,
            kinds: c.kinds,
            band: matches!(c.cut, Cut::CheckpointBand),
            experts_stay: false,
        }
    }
}

/// `saves_leave_the_request_path`, from the stderr log of a server whose requests took each other's
/// slot: its states were copied beside the requests that followed (`cache save … off_path=true`, one at
/// least), none on a request's path but by a `fallback` the line names, and a copy landed.
///
/// FAIL-first: a seat whose `snapshots_async` says no prints `off_path=false fallback=none` at every
/// slot taken.
pub fn saves_leave_the_request_path(err_log: &Path) -> Result<bool, GateError> {
    let text =
        std::fs::read_to_string(err_log).map_err(|e| format!("read {}: {e}", err_log.display()))?;
    let of = |what: &str| {
        text.lines()
            .filter(|l| l.contains(what))
            .collect::<Vec<_>>()
    };
    let saves = of("cache save positions=");
    let landed = of("cache landed positions=");
    let (beside, on_path): (Vec<&str>, Vec<&str>) =
        saves.iter().partition(|l| l.contains(" off_path=true"));
    let unnamed: Vec<&&str> = on_path
        .iter()
        .filter(|l| l.ends_with("fallback=none"))
        .collect();
    println!(
        "saves: {} beside the requests, {} on their path ({} with no fallback named: {unnamed:?}), {} \
         landed; the last landing {:?}",
        beside.len(),
        on_path.len(),
        unnamed.len(),
        landed.len(),
        landed.last()
    );
    let mut ok = true;
    check(
        &mut ok,
        "saves_leave_the_request_path",
        !beside.is_empty() && unnamed.is_empty() && !landed.is_empty(),
    );
    Ok(ok)
}

/// [`saved_state_returns`] and [`saves_leave_the_request_path`] on a server of one slot of a seat with no
/// serve gate of its own, whose body moves no expert.
pub fn one_slot_saves_beside_its_requests(s: &SecondSlot, dir: &Path) -> Result<bool, GateError> {
    let d = dir.join("saved");
    std::fs::create_dir_all(&d)?;
    let (mut served, addr, err_log) = slots_server(&s.slots(), &d, "one", 1, false)?;
    let url = |p: &str| format!("http://{addr}{p}");
    let seat = SavedSeat {
        model: s.model,
        kinds: s.kinds,
        band: false,
        experts_stay: true,
    };
    let mut ok = saved_state_returns(&seat, &err_log, &url, &d)?;
    ok &= saves_leave_the_request_path(&err_log)?;
    println!("server stopped: {}", served.stop()?);
    Ok(ok)
}

/// `saved_state_returns` on the server of `served_with` (its stderr `err_log`): conversation A of
/// [`SAVED_A_IDS`] ids, an unrelated conversation B that takes the slot, and A's return from the
/// saved state. A seat that prints no `cache` line, or a budget of 0, skips the clause by name.
///
/// The first half: A's head (its ids less the last) is answered, then A itself continues the live
/// slot by that one id and is answered ([`SAVED_N`] tokens: the truth); B takes the slot; A
/// returns. The return keeps every position but the one id every request feeds
/// (`timings.cache_n` at least A's ids less one: restored from the saved state, not fed again;
/// for [`Cut::CheckpointBand`], one more less: below)
/// and, with the residency off (the server's `residency lever` record; any other word skips this
/// half by name, the experts the two runs find on the card may differ) or on a body that moves no
/// expert, answers the truth's ids.
/// The two runs are the same arithmetic on the same rows by construction: the head's rows (the
/// rows saved) and then one pass of one id, so the ids are equal on every seat. They are not
/// compared with an uncached run: the same prompt in other passes, or its answer's stepped rows
/// in a prompt pass, differ by rounding that the Muse Spark batch does not hide.
///
/// The second half: B takes the slot again and A returns extended by its reply and a tail;
/// `cache_n` at least A's ids, every position the saved state holds of A's answer.
///
/// PIN(2026-12-18, round chonk-seatcache; [`Cut::CheckpointBand`]): the least positions A's return
/// keeps is A's ids less two, not less one. [derived] The head is A less its last id; a
/// checkpointed body feeds a prompt as one call to one id short, which takes its checkpoint at
/// its end, then steps the last id (`Body::prompt_kept`), so the head's one carried point is
/// A's ids less two, and the truth request feeds one id, a step with no call and no checkpoint:
/// the state saved after it carries that point alone, and a return to A less one position can only
/// put the point back and feed the last two ids. [measured, mistral5 on the RTX 5090, the run of
/// that day] A of 1,024 ids returned keeping 1,022. A seat whose prompt call ends on the last id
/// keeps one more and is not this kind. FAIL-first: a return that keeps nothing of the state
/// (`cache_n` 0) or fewer than that point is red here as before.
///
/// FAIL-first: a resume that puts back one position leaves `cache_n` at 1, and the clause is red on
/// it; one that stands at the positions asked over the rows of one is red on the ids (the
/// MiniMax-M3 fixture cut answers one id whatever the rows: its ids half is the real tier's). A
/// snapshot that returns the refusal it replaced is not this clause's: the engine fails and the
/// server stops.
fn saved_state_returns(
    c: &SavedSeat,
    err_log: &Path,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
) -> Result<bool, GateError> {
    let mut ok = true;
    match cache_ram_of(err_log)? {
        None => {
            println!("skip {SAVED}: the {} seat prints no cache line", c.model);
            return Ok(ok);
        }
        Some(0) => {
            println!("skip {SAVED}: the {} seat's cache budget is 0", c.model);
            return Ok(ok);
        }
        Some(_) => {}
    }
    let a = repeated_ids(url, SAVED_A, SAVED_A_IDS)?;
    let b = repeated_ids(url, SAVED_B, SAVED_B_IDS)?;
    let tail = tokenized(url, SAVED_TAIL)?;
    if tail.is_empty() || a[0] == b[0] {
        return Err(format!(
            "the saved-state prompts: A starts {:?} and B {:?}, the tail holds {} ids; B must \
             start where A does not",
            a[0],
            b[0],
            tail.len()
        )
        .into());
    }
    let fed = a.len() as u64 - 1;
    greedy(
        url,
        a[..a.len() - 1].to_vec(),
        SAVED_HEAD_N,
        dir,
        "saved_head",
        true,
    )?;
    let (truth, _) = greedy(url, a.clone(), SAVED_N, dir, "saved_a", true)?;
    if truth.tokens.is_empty() || truth.cache_n != fed {
        return Err(format!(
            "the saved-state setup: A after its head kept {} ids of {fed} and answered {} \
             tokens",
            truth.cache_n,
            truth.tokens.len()
        )
        .into());
    }
    greedy(url, b.clone(), SAVED_N, dir, "saved_b", true)?;
    let (back, _) = greedy(url, a.clone(), SAVED_N, dir, "saved_a_back", true)?;
    let word = server_log(err_log, c.kinds)?
        .first(&record::RESIDENCY_LEVER)?
        .map(|l| l.word("residency").map(str::to_owned))
        .transpose()?;
    let same = if c.experts_stay || word.as_deref() == Some("off") {
        println!(
            "saved: the return's ids {:?}, the truth's {:?}",
            back.tokens, truth.tokens
        );
        back.tokens == truth.tokens
    } else {
        println!(
            "skip {SAVED} answers the truth's ids: the residency lever is {word:?}, not \"off\""
        );
        true
    };
    greedy(url, b, SAVED_N, dir, "saved_b_again", true)?;
    let mut extended = a;
    extended.extend_from_slice(&truth.tokens);
    extended.extend_from_slice(&tail);
    let (longer, _) = greedy(url, extended, SAVED_N, dir, "saved_a_extended", true)?;
    let least = fed - u64::from(c.band);
    println!(
        "saved: A {} ids, B {} ids took the slot; A returned kept {} (wants at least {least}) and \
         answers the truth's ids {same}; after B again, A extended kept {} (wants at least {})",
        fed + 1,
        SAVED_B_IDS,
        back.cache_n,
        longer.cache_n,
        fed + 1
    );
    check(
        &mut ok,
        SAVED,
        back.cache_n >= least && same && longer.cache_n > fed,
    );
    Ok(ok)
}

/// [`ANSWERED`], [`CHAT`] and [`ENDED`], from one request: the turn is counted, carries no think
/// tag and stops by its end or its length; its message holds reasoning and content; it finishes
/// at the turn end.
fn chat(
    c: &Clauses,
    ask: Ask,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
) -> Result<(bool, bool, bool), GateError> {
    let mut body = json!({
        "messages": [{ "role": "user", "content": TURN }],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": false,
    });
    if let Some(budget) = ask.budget {
        body["reasoning_budget"] = json!(budget);
    }
    if let Some(effort) = ask.effort {
        body["reasoning_effort"] = json!(effort);
    }
    let (status, text) = curl(&url("/v1/chat/completions"), Some(&body), false)?;
    std::fs::write(dir.join("chat.json"), &text)?;
    let answer = json_of("/v1/chat/completions", status, &text)?;
    let message = &answer["choices"][0]["message"];
    let reasoning = message["reasoning_content"].as_str().unwrap_or("");
    let content = message["content"].as_str().unwrap_or("");
    let leaked = c
        .think
        .iter()
        .flatten()
        .any(|tag| reasoning.contains(tag) || content.contains(tag));
    let usage = &answer["usage"];
    let counted = usage["prompt_tokens"].as_u64().is_some_and(|n| n > 0)
        && usage["completion_tokens"]
            .as_u64()
            .is_some_and(|n| (1..=MAX_TOKENS).contains(&n));
    let finish = answer["choices"][0]["finish_reason"].as_str().unwrap_or("");
    let end_in_message = |end: &str| content.contains(end) || reasoning.contains(end);
    let ended = c
        .turn_end
        .is_some_and(|end| finish == "stop" && !end_in_message(end));
    println!(
        "chat: usage {usage}; finish_reason {finish:?}; reasoning {} chars, content {} chars; a \
         think tag in the message {leaked}; the turn end in the message {}; reasoning \
         {reasoning:?}; content {content:?}",
        reasoning.trim().len(),
        content.trim().len(),
        c.turn_end.is_some_and(end_in_message)
    );
    let stopped = matches!(finish, "stop" | "length");
    Ok((
        counted && !leaked && stopped,
        counted
            && (!ask.reasons || !reasoning.trim().is_empty())
            && !content.trim().is_empty()
            && !leaked,
        ended,
    ))
}

/// One greedy `/completion` of the prefix clause: the timings' `cache_n` and
/// the sum of it and `prompt_n`, the answer's text and ids, its body in
/// `<dir>/<name>.json`.
struct Asked {
    cache_n: u64,
    whole: u64,
    content: String,
    tokens: Vec<u32>,
}

/// [`Asked`] of one request: `ids` at `tokens` tokens at most, temperature 0,
/// the prompt cache `cache` asks the server to keep the prefix the prompt
/// shares with the slot.
fn asked(
    url: &dyn Fn(&str) -> String,
    dir: &Path,
    name: &str,
    (ids, tokens): (&[u32], u64),
    cache: bool,
) -> Result<Asked, GateError> {
    answer_of(
        dir,
        name,
        completion_raw(url, ids, usize::try_from(tokens)?, cache)?,
    )
}

/// The answer `(status, body)` of the request `name`, its body kept in `dir`.
fn answer_of(dir: &Path, name: &str, (st, text): (u16, String)) -> Result<Asked, GateError> {
    std::fs::write(dir.join(format!("{name}.json")), &text)?;
    let v = json_of("/completion", st, &text)?;
    let timings = &v["timings"];
    let count = |k: &str| {
        timings[k]
            .as_u64()
            .ok_or_else(|| format!("{name}: the answer's timings carry no {k}"))
    };
    let (prompt_n, cache_n) = (count("prompt_n")?, count("cache_n")?);
    Ok(Asked {
        cache_n,
        whole: prompt_n + cache_n,
        content: v["content"]
            .as_str()
            .ok_or_else(|| format!("{name}: the answer carries no content text"))?
            .to_owned(),
        tokens: ids_of(&v["tokens"])?,
    })
}

/// The length of the longest common prefix of `a` and `b`.
fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// [`REPLY`], `live_slot_resumes_at_the_reply`, of a body that keeps a checkpoint
/// ([`Cut::Checkpoint`]): a second prompt that is the first, the ids its reply took and [`Q2`] goes
/// on from where the slot stands. It keeps the first prompt and its reply but the last id, which no
/// step has fed, to the id, counts every id it carried, and answers all it was asked. The positions
/// it goes on from were written by the reply's steps, and the cache-off run's by a prompt pass,
/// whose arithmetic is the steps' within a band only: the ids the two answers share are printed and
/// not held. The answer is held to no fewer than half the distinct ids of the cache-off run's: a
/// state read as zeros or NaN writes one id over and over.
/// FAIL-first: a keep query that never lets a sequence stand (a cut to the held position goes to
/// the checkpoint below it) keeps the first prompt's call alone, and the count is red; the other
/// clause, whose second prompt leaves the reply at its first id, stays green on it.
fn live_slot_resumes_at_the_reply(
    c: &Clauses,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
) -> Result<bool, GateError> {
    let mut ids = tokenized(url, &format!("{PREFIX_TEXT} {Q1}"))?;
    let reply = usize::try_from(CHECKPOINT_REPLY)?;
    let first = answer_of(
        dir,
        "reply_first",
        completion_unended(url, &ids, reply, true)?,
    )?;
    ids.extend_from_slice(&first.tokens);
    let stands = ids.len() as u64 - 1;
    ids.extend(tokenized(url, &format!(" {Q2}"))?);
    let after = usize::try_from(CHECKPOINT_AFTER)?;
    if ids.len() as u64 + CHECKPOINT_AFTER >= c.ctx {
        return Err(format!(
            "the reply clause's second prompt holds {} ids and asks {after} more, past the {} \
             positions the server serves",
            ids.len(),
            c.ctx
        )
        .into());
    }
    let ask = |name: &str, cache: bool| {
        answer_of(dir, name, completion_unended(url, &ids, after, cache)?)
    };
    let live = ask("reply_extended", true)?;
    let fresh = ask("reply_extended_fresh", false)?;
    let distinct = |a: &Asked| {
        a.tokens
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    let (kept, counted) = (live.cache_n == stands, live.whole == ids.len() as u64);
    let whole = first.tokens.len() == reply && live.tokens.len() == after;
    let sane = 2 * distinct(&live) >= distinct(&fresh);
    println!(
        "reply extended: {} ids; kept {} (want {stands}), counted {counted}, {} tokens, {} distinct \
         (the cache-off run's {}); the two answers share their first {} ids",
        ids.len(),
        live.cache_n,
        live.tokens.len(),
        distinct(&live),
        distinct(&fresh),
        common(&live.tokens, &fresh.tokens)
    );
    Ok(kept && counted && whole && sane && fresh.cache_n == 0)
}

/// [`PREFIX`], `live_slot_keeps_the_prefix`: the slot the chat clauses left
/// standing reuses the prefix a later request shares with it. The prompts are
/// posted as the ids `/tokenize` reads at `add_special` false, and a prompt of
/// ids alone takes no special token (only a prompt's first text element gets
/// the vocabulary's specials), so `timings.prompt_n + timings.cache_n` counts
/// exactly the ids the request carried. The first prompt — [`PREFIX_TEXT`] and
/// [`Q1`] — is answered with the cache on and its whole prompt count recorded
/// as `n1`; the second — the first's text, its answer and [`Q2`] — keeps at
/// least `n1` ids and its two timings count its whole prompt; the third —
/// [`PREFIX_TEXT`] and [`Q3`], which differs from [`Q1`] in its first word —
/// keeps exactly the ids the two prompts' tokenizations share, and the same
/// prompt answered with the cache off keeps no position and writes the same
/// text. The holds past the
/// first prompt's counting are a seat whose cut keeps every held position's
/// ([`Cut::EveryPosition`]): a body that keeps a shared prefix only where its
/// state stands ([`Cut::WhereItStands`]) re-feeds a shorter shared prompt from
/// an empty model by its own rule, so for it the second prompt's counting hold
/// alone runs and the third and fourth are skipped by name. The same-answer
/// hold runs only where the server's `residency lever` record says `off`
/// (`lever`): on a server the machine serves, the placement follows the
/// history of requests, and one line names the record and skips the hold.
/// A body that keeps a checkpoint ([`Cut::Checkpoint`]) runs a second shape of
/// the clause: the first request asks [`CHECKPOINT_REPLY`] tokens, so the
/// positions the cut takes back wrap every ring of the state, the second
/// prompt extends the first, leaves its reply at the first id and keeps its
/// call's end (the prompt but its last id, which the server steps), and the
/// same second prompt on the cache-off run answers the same ids. Asked again at
/// once, it keeps every id but its last and answers the same ids; the shorter
/// third prompt
/// is asked after it, keeps no more than it shares (no checkpoint stands at
/// or below the shared prefix, so the model starts over) and answers the ids
/// of its cache-off run.
/// FAIL-first: a seat whose keep query grants nothing (`Seat::keep` answering
/// 0) keeps none of the shared prefix, the second and third holds are red and
/// the clause is red; a server that reuses the slot for the cache-off request
/// too (`cache_prompt` ignored) keeps positions in the reference, and the
/// same-answer hold is red.
fn live_slot_keeps_the_prefix(
    c: &Clauses,
    url: &dyn Fn(&str) -> String,
    dir: &Path,
    lever: &str,
) -> Result<bool, GateError> {
    let checkpointed = matches!(c.cut, Cut::Checkpoint | Cut::CheckpointBand);
    let (reply, after) = if checkpointed {
        (CHECKPOINT_REPLY, CHECKPOINT_AFTER)
    } else {
        (PREFIX_TOKENS, PREFIX_TOKENS)
    };
    let p1 = format!("{PREFIX_TEXT} {Q1}");
    let ids1 = tokenized(url, &p1)?;
    if u64::try_from(ids1.len()).unwrap_or(u64::MAX) + reply >= c.ctx / 2 {
        return Err(format!(
            "the prefix clause's first prompt holds {} ids and asks {reply} more, past \
             half of the {} positions the server serves",
            ids1.len(),
            c.ctx
        )
        .into());
    }
    // A checkpoint's clause needs the whole reply; an end id in it would leave the rings unwrapped.
    let first = if checkpointed {
        let n = usize::try_from(reply)?;
        answer_of(
            dir,
            "prefix_first",
            completion_unended(url, &ids1, n, true)?,
        )?
    } else {
        asked(url, dir, "prefix_first", (&ids1, reply), true)?
    };
    let n1 = first.whole;
    println!(
        "prefix first: {} ids, kept {}, {} tokens; the answer {} chars",
        ids1.len(),
        first.cache_n,
        first.tokens.len(),
        first.content.trim().len()
    );
    // A cut that takes back fewer positions than a ring holds restores nothing of it: the reply
    // must have wrapped the window and the compressor's block (`Cut::Checkpoint`).
    let wrapped = !checkpointed || first.tokens.len() >= 128;
    if !wrapped {
        println!(
            "prefix first: the reply is {} tokens, short of the 128 that wrap a window ring and \
             a compressor's block: the restore below would be held to nothing",
            first.tokens.len()
        );
    }
    let answer = first.content.trim().to_owned();
    let p2 = if answer.is_empty() {
        format!("{PREFIX_TEXT} {Q1} {Q2}")
    } else {
        format!("{PREFIX_TEXT} {Q1} {answer} {Q2}")
    };
    let mut ids2 = tokenized(url, &p2)?;
    // The same-answer hold below reads the checkpoint at the first prompt's end. Where the answer's
    // text tokenizes back into the ids the reply took, the second prompt would resume at the reply's
    // end instead, on rows the decode steps wrote and the cache-off run's pass does not: another
    // arithmetic (2026-12-25: six of six such answers part on the build before the change that met
    // it). So the second prompt leaves the reply at its first id; the prompt that goes on from the
    // reply's end is [`live_slot_resumes_at_the_reply`]'s.
    if matches!(c.cut, Cut::Checkpoint) {
        while ids2.len() > ids1.len() + 1 && ids2.get(ids1.len()) == first.tokens.first() {
            ids2.remove(ids1.len());
        }
    }
    let ids2 = ids2;
    if matches!(
        c.cut,
        Cut::EveryPosition | Cut::Checkpoint | Cut::CheckpointBand
    ) && common(&ids1, &ids2) < n1 as usize
    {
        return Err(format!(
            "the first answer's text re-tokenizes into a seam inside the first prompt: the \
             second prompt shares {} of the first's {n1} ids, and the clause needs a question \
             whose ids the answer's text does not merge",
            common(&ids1, &ids2)
        )
        .into());
    }
    let second = asked(url, dir, "prefix_extended", (&ids2, after), true)?;
    let counted = second.whole == ids2.len() as u64;
    // The same prompt again: every id but the last is kept, and the last one alone gives the row it
    // gave as the call's last.
    let repeated = if matches!(c.cut, Cut::Checkpoint) {
        let again = asked(url, dir, "prefix_repeated", (&ids2, after), true)?;
        let (kept, same) = (
            again.cache_n + 1 == ids2.len() as u64,
            again.tokens == second.tokens,
        );
        println!(
            "prefix repeated: kept {} of {} (want all but the last: {kept}); the same ids as the \
             first time: {same}{}",
            again.cache_n,
            ids2.len(),
            if lever == "off" {
                ""
            } else {
                " (not held: the residency lever is on)"
            }
        );
        kept && (same || lever != "off")
    } else {
        true
    };
    // The server runs a prompt's last id as a step of its own, or in the call with the call's end
    // mark before it (`Engine::prefill_next`): a checkpoint stands one id short of the prompt.
    let least = if checkpointed {
        n1.saturating_sub(1)
    } else {
        n1
    };
    let kept = second.cache_n >= least;
    println!(
        "prefix extended: {} ids; kept {} (at least {least} of the first prompt's {n1}: {}), \
         counted {}",
        ids2.len(),
        second.cache_n,
        if kept { "holds" } else { "FAIL" },
        counted
    );
    let mut holds = counted && wrapped && repeated && (matches!(c.cut, Cut::WhereItStands) || kept);
    match c.cut {
        Cut::EveryPosition => {
            let p3 = format!("{PREFIX_TEXT} {Q3}");
            let ids3 = tokenized(url, &p3)?;
            let share = common(&ids1, &ids3);
            let third = asked(url, dir, "prefix_shorter", (&ids3, after), true)?;
            let exact = third.cache_n == share as u64;
            println!(
                "prefix shorter: {} ids share {} with the first prompt and kept {} (want {}); \
                 {} tokens",
                ids3.len(),
                share,
                third.cache_n,
                share,
                third.tokens.len()
            );
            holds &= exact;
            if lever == "off" {
                let fresh = asked(url, dir, "prefix_shorter_fresh", (&ids3, after), false)?;
                let same = fresh.cache_n == 0 && fresh.content == third.content;
                println!(
                    "prefix same answer: the cache-off run kept {} (want 0) and wrote the same \
                     text {}",
                    fresh.cache_n,
                    fresh.content == third.content
                );
                holds &= same;
            } else {
                println!(
                    "prefix same answer: skipped, the server's residency lever record is \
                     {lever:?}, not off"
                );
            }
        }
        Cut::Checkpoint | Cut::CheckpointBand => {
            // A prompt that shares less than any checkpoint holds starts the model over, and the
            // checkpoints above the cut go with it.
            let p3 = format!("{PREFIX_TEXT} {Q3}");
            let ids3 = tokenized(url, &p3)?;
            let share = common(&ids1, &ids3);
            let third = asked(url, dir, "prefix_shorter", (&ids3, after), true)?;
            let within = third.cache_n <= share as u64;
            let answered = !second.tokens.is_empty() && !third.tokens.is_empty();
            println!(
                "prefix shorter: {} ids share {} with the first prompt and kept {} (at most {}); \
                 {} tokens",
                ids3.len(),
                share,
                third.cache_n,
                share,
                third.tokens.len()
            );
            holds &= within && answered;
            // The extended request restored a checkpoint and fed the rest; the same request on an
            // empty slot feeds every id. Both are one arithmetic on the same rows, so the ids are
            // equal where the residency leaves the experts where the plan put them.
            if lever == "off" {
                let fresh = asked(url, dir, "prefix_extended_fresh", (&ids2, after), false)?;
                let fresh3 = asked(url, dir, "prefix_shorter_fresh", (&ids3, after), false)?;
                let same = fresh.cache_n == 0
                    && fresh.tokens == second.tokens
                    && fresh3.cache_n == 0
                    && fresh3.tokens == third.tokens;
                println!(
                    "prefix same answer: the cache-off runs kept {} and {} (want 0) and wrote \
                     the same ids: {} (extended, {} ids) and {} (shorter, {} ids)",
                    fresh.cache_n,
                    fresh3.cache_n,
                    fresh.tokens == second.tokens,
                    second.tokens.len(),
                    fresh3.tokens == third.tokens,
                    third.tokens.len()
                );
                if matches!(c.cut, Cut::CheckpointBand) {
                    println!(
                        "prefix same answer (information): the body's pass is its steps' \
                         arithmetic within a band only (Cut::CheckpointBand); the cache-off \
                         runs kept {} and {} (want 0); the seat's gate judges the answers",
                        fresh.cache_n, fresh3.cache_n
                    );
                    holds &= fresh.cache_n == 0 && fresh3.cache_n == 0;
                } else {
                    holds &= same;
                }
            } else {
                println!(
                    "prefix same answer: skipped, the server's residency lever record is \
                     {lever:?}, not off"
                );
            }
        }
        Cut::WhereItStands => {
            println!(
                "prefix shorter and same answer: skipped, the seat's cut keeps a shared prefix \
                 only where the sequence stands, so a shorter one re-feeds from an empty model"
            );
        }
    }
    Ok(holds)
}

/// The clause that holds a seat's slots to each other, one owner for every seat that serves a
/// second slot.
pub const TOGETHER: &str = "slots_together_as_alone";

/// The two prompts of the clause's pair: they share no first word, so two slots running them hold
/// two different sequences.
const TOGETHER_P: [&str; 2] = [
    "The three primary colours are",
    "Write one sentence about why the sea is salty, then list three ocean animals:",
];

/// The tokens each request of the pair makes at most.
const TOGETHER_N: u64 = 64;

/// The twist pair's requests: a schema request (the enum an intent takes, the one decision its
/// answer holds) and a plain prompt under the output-language filter, long enough that the
/// schema request, which makes a few engine calls, ends inside it.
const TWIST_ASK: &str = "Classify this support message. Message: \"I was charged twice for my \
    order and I want my money back now!\" Give its intent as JSON:";
const TWIST_LANG_N: u64 = 192;
const TWIST_INTENTS: [&str; 4] = ["cancel", "other", "refund", "tracking"];

/// A seat's server for the clause: its binary with the seat's environment, and its arguments.
pub type SeatCommand<'a> = Box<dyn Fn() -> Result<(Command, Vec<String>), GateError> + 'a>;

/// What a seat gives [`slots_together_as_alone`]: its server, the context of one slot, and the
/// shape its body declares for a round of several slots.
pub struct Slots<'a> {
    /// The gate's own name, as the lines name it.
    pub gate: &'static str,
    /// The seat's server: its binary and the environment the seat's gate sets on it, and the
    /// arguments that name the file and the placement. The clause adds `--port 0`, `--ctx`,
    /// `--parallel` and, where [`Slots::erase`], `--slot-save-path` (the slot actions' directory), and
    /// `BLOOMERY_RESIDENCY=off` where the load is placed.
    pub command: SeatCommand<'a>,
    /// The context of one slot.
    pub slot_ctx: u64,
    /// Whether the seat's server takes `--slot-save-path`, so that the slot action `erase` is the
    /// reset before a request that repeats an earlier one. A seat without it (the qwen3 seat)
    /// gets a fresh server of two slots for each such request.
    pub erase: bool,
    /// What the seat's body declares: `parallel`'s `pass=` word at two slots ([`Pass`]).
    pub pass: Pass,
    /// The twist pair's requests the server does not take, each with its reason.
    pub twist: Twist,
    /// Whether the plain requests of the clause go on past an end-of-text id (`ignore_eos`): for a file
    /// that ends one of them at once, so that two answers never run together.
    pub past_eos: bool,
}

/// The requests of the clause's twist pair a seat cannot run through the common server, each a
/// reason the clause prints: `None` runs it.
#[derive(Clone, Copy, Default)]
pub struct Twist {
    /// The schema request (`response_format`, the schema jump).
    pub jump: Option<&'static str>,
    /// The output-language request (`output_lang`, the script filter).
    pub lang: Option<&'static str>,
}

impl<'a> Slots<'a> {
    /// One plain greedy request of the clause.
    fn plain(&self, prompt: &str, n: u64) -> serde_json::Value {
        let mut body = plain_body(prompt, n);
        if self.past_eos {
            body["ignore_eos"] = json!(true);
        }
        body
    }

    /// The seat of `c`: `bloomery-serve --model <c.model> -m <the profile's file>`.
    pub fn of(c: &'a Clauses, pass: Pass) -> Slots<'a> {
        Slots {
            gate: c.gate,
            command: Box::new(move || -> Result<(Command, Vec<String>), GateError> {
                seat(c).command(&ref_model_path()?)
            }),
            slot_ctx: c.ctx,
            erase: true,
            pass,
            twist: Twist::default(),
            past_eos: false,
        }
    }
}

/// What a `--plan` run of the seat at one slot count prints that the clause compares: where the
/// experts sit (`plan`'s place and counts; none for a whole-card load of a seat that prints no
/// plan) and the `parallel` line.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Planned {
    place: Option<String>,
    card_experts: Option<String>,
    host_experts: Option<String>,
    n_l: Option<String>,
}

impl Planned {
    /// The `key=value` facts of the first `plan` line.
    fn of(lines: &[String]) -> Planned {
        let line = lines.iter().find(|l| l.starts_with("plan "));
        let word = |key: &str| {
            let k = format!(" {key}=");
            line.and_then(|l| l.split_once(&k))
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .map(str::to_owned)
        };
        Planned {
            place: word("place"),
            card_experts: word("card_experts"),
            host_experts: word("host_experts"),
            n_l: word("n_l"),
        }
    }

    /// Whether the plan puts experts on the host: the load is placed, and the residency machine
    /// moves experts between the tiers by the history of requests.
    fn placed(&self) -> bool {
        self.host_experts
            .as_deref()
            .and_then(|n| n.parse::<u64>().ok())
            .is_some_and(|n| n > 0)
    }
}

/// One request's answer.
struct Ran {
    ids: Vec<u32>,
    content: String,
    slot: Option<u64>,
    /// `timings.constrained`, `Null` for a request that follows no program.
    constrained: serde_json::Value,
    start: Instant,
    end: Instant,
}

/// `body` to `/completion` on `addr`, its answer in `<dir>/<name>.json`.
fn ran(addr: &str, dir: &Path, name: &str, body: &serde_json::Value) -> Result<Ran, GateError> {
    let start = Instant::now();
    let (st, text) = curl(&format!("http://{addr}/completion"), Some(body), false)?;
    let end = Instant::now();
    std::fs::write(dir.join(format!("{name}.json")), &text)?;
    let v = json_of("/completion", st, &text)?;
    Ok(Ran {
        ids: ids_of(&v["tokens"])?,
        content: v["content"].as_str().unwrap_or("").to_owned(),
        slot: v["id_slot"].as_u64(),
        constrained: v["timings"]["constrained"].clone(),
        start,
        end,
    })
}

/// A greedy request of `prompt`: [`TOGETHER_N`] tokens, no prompt cache, its ids returned.
fn plain_body(prompt: &str, n: u64) -> serde_json::Value {
    json!({
        "prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": false,
        "return_tokens": true,
    })
}

/// The first position where `a` and `b` part, `None` where they are the same ids.
fn first_apart(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())))
}

/// Whether `got` answers `want`'s ids, one line naming the first position they part at, and both
/// runs' ids, where they do not.
fn same_ids(what: &str, got: &[u32], want: &[u32]) -> bool {
    match first_apart(got, want) {
        None if !got.is_empty() => true,
        None => {
            println!("{what}: no ids answered");
            false
        }
        Some(at) => {
            println!(
                "{what}: the ids part at position {at} ({} against {} ids): {got:?} against \
                 {want:?}",
                got.len(),
                want.len()
            );
            false
        }
    }
}

/// How many of the slots `/slots` lists are busy.
fn busy_slots(text: &str) -> u64 {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|v| {
            v.as_array().map(|slots| {
                slots
                    .iter()
                    .filter(|s| s["is_processing"].as_bool() == Some(true))
                    .count() as u64
            })
        })
        .unwrap_or(0)
}

/// `/metrics`' `rounds_total` of the width `width`: the decode rounds that stepped or passed that
/// many slots (0 where none ran).
fn rounds_of_width(addr: &str, width: u64) -> Result<f64, GateError> {
    let (st, body) = curl(&format!("http://{addr}/metrics"), None, false)?;
    if st != 200 {
        return Err(format!("/metrics: HTTP {st}: {body}").into());
    }
    let key = format!("llamacpp:rounds_total{{width=\"{width}\"}} ");
    match body.lines().find_map(|l| l.strip_prefix(&key)) {
        None => Ok(0.0),
        Some(v) => v
            .trim()
            .parse()
            .map_err(|e| format!("/metrics: {key}{v:?}: {e}").into()),
    }
}

/// Two requests in flight on `addr`: their answers, the most slots `/slots` showed busy while
/// they ran, the decode rounds of width two the server booked meanwhile and, where the pair was
/// staggered, whether the long request was seen decoding before the short one was posted.
struct Pair {
    ran: [Ran; 2],
    peak: u64,
    rounds2: f64,
    long_decoding: bool,
}

impl Pair {
    /// Whether the two were in the engine together: a round of two slots ran, or `/slots` showed
    /// both busy.
    fn overlapped(&self) -> bool {
        self.peak >= 2 || self.rounds2 > 0.0
    }

    /// Whether the short request (the first) ran wholly inside the long one's decode (the second,
    /// seen decoding before the short was posted, answered after it): the evidence for a pair of
    /// which one makes no decode round of its own.
    fn inside(&self) -> bool {
        self.long_decoding
            && self.ran[0].start > self.ran[1].start
            && self.ran[0].end < self.ran[1].end
    }
}

/// Whether `/slots`' `text` shows a slot that has decoded a token of its request.
fn decoding(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|v| {
            v.as_array().map(|slots| {
                slots.iter().any(|s| {
                    s["is_processing"].as_bool() == Some(true)
                        && s["next_token"]["n_decoded"]
                            .as_u64()
                            .is_some_and(|n| n >= 1)
                })
            })
        })
        .unwrap_or(false)
}

/// [`Pair`] of `first` and `second`, each `(name, body)`: both posted at once, or (`stagger`)
/// `second` posted first and `first` once `/slots` shows it decoding (the short request beside a
/// long one).
fn flight(
    addr: &str,
    dir: &Path,
    first: (&str, &serde_json::Value),
    second: (&str, &serde_json::Value),
    stagger: bool,
) -> Result<Pair, GateError> {
    let before = rounds_of_width(addr, 2)?;
    let stop = AtomicBool::new(false);
    let (a, b, peak, long_decoding) = std::thread::scope(|sc| {
        let watch = sc.spawn(|| {
            let mut peak = 0;
            while !stop.load(Ordering::Relaxed) {
                if let Ok((200, text)) = curl(&format!("http://{addr}/slots"), None, false) {
                    peak = peak.max(busy_slots(&text));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            peak
        });
        let b = sc.spawn(|| ran(addr, dir, second.0, second.1).map_err(|e| e.to_string()));
        let mut seen = !stagger;
        for _ in 0..if stagger { 1000 } else { 0 } {
            if matches!(curl(&format!("http://{addr}/slots"), None, false), Ok((200, t)) if decoding(&t))
            {
                seen = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let a = sc.spawn(|| ran(addr, dir, first.0, first.1).map_err(|e| e.to_string()));
        let (a, b) = (a.join(), b.join());
        stop.store(true, Ordering::Relaxed);
        (a, b, watch.join(), seen)
    });
    let peak = peak.map_err(|_| "the /slots watcher panicked")?;
    let a = a.map_err(|_| format!("{}: the request's thread panicked", first.0))??;
    let b = b.map_err(|_| format!("{}: the request's thread panicked", second.0))??;
    let rounds2 = rounds_of_width(addr, 2)? - before;
    Ok(Pair {
        ran: [a, b],
        peak,
        rounds2,
        long_decoding,
    })
}

/// [`flight`] of two requests posted at once.
fn together(
    addr: &str,
    dir: &Path,
    first: (&str, &serde_json::Value),
    second: (&str, &serde_json::Value),
) -> Result<Pair, GateError> {
    flight(addr, dir, first, second, false)
}

/// A server of the seat at `slots` slots into `<dir>/<name>`, `--slot-save-path
/// <dir>/<name>/save` (the slot actions, `erase` the reset between runs, need a directory), and
/// `BLOOMERY_RESIDENCY=off` where `residency_off`: its address, the handle and its stderr log.
fn slots_server(
    s: &Slots,
    dir: &Path,
    name: &str,
    slots: u64,
    residency_off: bool,
) -> Result<(Served, String, std::path::PathBuf), GateError> {
    let d = dir.join(name);
    let save = d.join("save");
    std::fs::create_dir_all(&save)?;
    let (mut cmd, mut all) = (s.command)()?;
    if residency_off {
        cmd.env(bloomery_levers::RESIDENCY, "off");
    }
    let total = (slots * s.slot_ctx).to_string();
    let save = save
        .to_str()
        .ok_or("the gate's directory is not UTF-8")?
        .to_owned();
    for a in [
        "--port",
        "0",
        "--ctx",
        &total,
        "--parallel",
        &slots.to_string(),
    ] {
        all.push(a.to_owned());
    }
    if s.erase {
        all.extend(["--slot-save-path".to_owned(), save]);
    }
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let mut served = Served::spawn_cmd(cmd, &all, &d)?;
    let err_log = d.join("server.err");
    let addr = served.address(&err_log, LISTEN_POLLS, Duration::from_secs(1))?;
    Ok((served, addr, err_log))
}

/// The clause's server of two slots and the reset a run that follows other traffic on it takes.
struct Two<'a> {
    s: &'a Slots<'a>,
    dir: &'a Path,
    residency_off: bool,
    served: Served,
    addr: String,
    restarts: u32,
}

impl Two<'_> {
    /// The address of the server in the state of its load: both slots erased where the seat takes
    /// the slot actions, else a fresh server of two slots (the old one stopped).
    fn fresh(&mut self) -> Result<String, GateError> {
        if self.s.erase {
            reset(&self.addr, 2, self.s.slot_ctx)?;
        } else {
            self.restarts += 1;
            self.served.stop()?;
            let name = format!("two-restart-{}", self.restarts);
            let (served, addr, _) = slots_server(self.s, self.dir, &name, 2, self.residency_off)?;
            self.served = served;
            self.addr = addr;
        }
        Ok(self.addr.clone())
    }
}

/// Both slots of the server on `addr` erased: the reset a request that repeats an earlier one on
/// the same server follows, so the repeat runs from an empty sequence.
fn reset(addr: &str, slots: u64, slot_ctx: u64) -> Result<(), GateError> {
    let url = |p: &str| format!("http://{addr}{p}");
    for slot in 0..slots {
        let (st, v) = slot_action(&url, slot, "erase", &json!({}))?;
        if st != 200 {
            return Err(format!("slot {slot} erase: HTTP {st}").into());
        }
        slot_erased(&v, slot, slot_ctx)?;
    }
    Ok(())
}

/// `slots_together_as_alone`: a seat's two slots decode what each decodes alone. On the profile's
/// file (the fixture under the fixture tier):
///
/// 1. A server of two slots takes two different greedy requests ([`TOGETHER_P`], [`TOGETHER_N`]
///    tokens, no prompt cache) posted at once; the two were in the engine together (`/slots`
///    showed both busy, or `/metrics` booked a decode round of width two) — a pair that never
///    overlapped is a failure of the clause by name, not a pass.
/// 2. On that server each is sent alone, after both slots are erased; the ids equal step 1's
///    (together == alone, one server).
/// 3. A fresh server of one slot answers both in turn; the ids equal step 1's (two slots == one
///    slot). Where the plan changes with the slot count (a placed load: another count of card
///    experts or another placement), the step is skipped by name with both plans' facts printed,
///    and the servers run with `BLOOMERY_RESIDENCY=off` so the placement's history cannot differ
///    between runs on one server.
/// 4. The twist pair on the step 1 server: a schema request ([`Twist::jump`]: `response_format`
///    with an enum, the schema jump, whose answer takes the jump arm and no decode step) beside a
///    plain request under `output_lang: "ko"` (the script filter, whose request needs the logits
///    row); each answers the same together as alone, after a reset.
/// 5. The `parallel` lines of the plans at one and two slots name the pass the seat declares
///    ([`plan_names_the_slots`]'s rule, held here for a seat that has no shared plan clause).
///
/// A request is never compared with its own repeat on one server after other traffic without the
/// reset between: a seat whose repeat differs from its first run is a finding the clause prints
/// with both runs' ids and the first position they part at, not a pair the clause reshapes.
/// FAIL-first (the round's `gap046clause` log): a seat's `swap_seq` that moves nothing parts step
/// 2 or 3; the pair posted one after the other fails the overlap; a pass word the seat's body does
/// not print fails the plan lines; a jump request answered by decode steps (`BLOOMERY_SCHEMAJUMP=off`)
/// fails the twist's arm.
pub fn slots_together_as_alone(s: &Slots, dir: &Path) -> Result<bool, GateError> {
    let mut ok = true;
    if !tier::run_clause(TOGETHER, Tag::SelfConsistency)? {
        return Ok(ok);
    }
    let began = Instant::now();
    let d = dir.join("slots-together");
    std::fs::create_dir_all(&d)?;

    // The plans at one and two slots: the pass word, and where the experts sit.
    let mut plans = Vec::new();
    for slots in [1u64, 2] {
        let name = format!("plan-{slots}");
        let pd = d.join(&name);
        std::fs::create_dir_all(&pd)?;
        let (cmd, mut all) = (s.command)()?;
        all.extend([
            "--ctx".to_owned(),
            (slots * s.slot_ctx).to_string(),
            "--parallel".to_owned(),
            slots.to_string(),
        ]);
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let (status, lines) = plan_run(cmd, &all, &pd.join("server.err"))?;
        if !status.success() {
            println!("{name}: --plan {status}:\n{}", lines.join("\n"));
            check(&mut ok, TOGETHER, false);
            return Ok(ok);
        }
        plans.push((lines.clone(), Planned::of(&lines)));
    }
    let word = |lines: &[String], slots: u64| {
        let prefix = format!(
            "parallel rule=slots slots={slots} slot_ctx={} total={} ",
            s.slot_ctx,
            slots * s.slot_ctx
        );
        lines
            .iter()
            .find(|l| l.starts_with(&prefix))
            .and_then(|l| pass_word_of(l))
            .map(str::to_owned)
    };
    let (one_word, two_word) = (word(&plans[0].0, 1), word(&plans[1].0, 2));
    let words =
        one_word.as_deref() == Some(Pass::One.word()) && two_word.as_deref() == Some(s.pass.word());
    println!(
        "slots: plan lines: one slot pass={one_word:?} (want one), two slots pass={two_word:?} \
         (the seat declares {})",
        s.pass.word()
    );
    check(&mut ok, "slots_together_as_alone_plan_lines", words);
    let (one_plan, two_plan) = (&plans[0].1, &plans[1].1);
    let apart = one_plan != two_plan;
    let residency_off = apart || two_plan.placed() || one_plan.placed();

    // Steps 1 and 2 and the twist, on a server of two slots.
    let (served, addr, _) = match slots_server(s, &d, "two", 2, residency_off) {
        Ok(v) => v,
        Err(e) => {
            println!("slots: the two-slot server never listened: {e}");
            check(&mut ok, TOGETHER, false);
            return Ok(ok);
        }
    };
    let mut two = Two {
        s,
        dir: &d,
        residency_off,
        served,
        addr,
        restarts: 0,
    };
    let together_ids = match two_slot_steps(s, &d, &mut two, &mut ok) {
        Ok(ids) => ids,
        Err(e) => {
            println!("slots: a request of the two-slot server failed: {e}");
            check(&mut ok, "slots_together_as_alone_requests", false);
            check(&mut ok, TOGETHER, false);
            return Ok(ok);
        }
    };
    println!("two-slot server stopped: {}", two.served.stop()?);

    // Step 3, on a fresh server of one slot.
    if apart {
        println!(
            "skip slots_together_as_alone_one_slot: the plan changes with the slot count: one \
             slot {one_plan:?}, two slots {two_plan:?}; the two-slot server ran with \
             BLOOMERY_RESIDENCY=off so the placement's history cannot part its runs"
        );
    } else {
        let (mut one, addr, _) = match slots_server(s, &d, "one", 1, residency_off) {
            Ok(v) => v,
            Err(e) => {
                println!("slots: the one-slot server never listened: {e}");
                check(&mut ok, TOGETHER, false);
                return Ok(ok);
            }
        };
        let od = d.join("one");
        let mut turns = 0;
        for (i, body) in pair_bodies(s).iter().enumerate() {
            let r = match ran(&addr, &od, &format!("turn_{i}"), body) {
                Ok(r) => r,
                Err(e) => {
                    println!("slots: a request of the one-slot server failed: {e}");
                    check(&mut ok, "slots_together_as_alone_requests", false);
                    check(&mut ok, TOGETHER, false);
                    return Ok(ok);
                }
            };
            turns += usize::from(same_ids(
                &format!("request {i}: one slot against two slots together"),
                &r.ids,
                &together_ids[i],
            ));
        }
        println!("slots: two slots==one slot {turns}/2 (a fresh server of one slot, in turn)");
        check(&mut ok, "slots_together_as_alone_one_slot", turns == 2);
        println!("one-slot server stopped: {}", one.stop()?);
    }
    println!(
        "slots: added wall {:.1} s [side reading, no lease]",
        began.elapsed().as_secs_f64()
    );
    let clean = ok;
    check(&mut ok, TOGETHER, clean);
    Ok(ok)
}

/// Steps 1 and 2 and the twist pair (4) on the two-slot server `two` (`d` the clause's directory):
/// the ids the pair answered together. A request the server fails (the engine refuses a step, the
/// server errors) is an `Err` the caller names.
fn two_slot_steps(
    s: &Slots,
    d: &Path,
    two: &mut Two,
    ok: &mut bool,
) -> Result<[Vec<u32>; 2], GateError> {
    let td = d.join("two");
    let pair_bodies = pair_bodies(s);
    let addr = two.addr.clone();
    let first = together(
        &addr,
        &td,
        ("together_a", &pair_bodies[0]),
        ("together_b", &pair_bodies[1]),
    )?;
    let overlapped = first.overlapped();
    println!(
        "slots: together overlapped {overlapped} (peak busy slots {}, decode rounds of width 2 \
         +{}); on slots {:?} and {:?}; {} and {} ids",
        first.peak,
        first.rounds2,
        first.ran[0].slot,
        first.ran[1].slot,
        first.ran[0].ids.len(),
        first.ran[1].ids.len()
    );
    check(ok, "slots_together_as_alone_overlap", overlapped);
    let mut alone = Vec::new();
    for (i, body) in pair_bodies.iter().enumerate() {
        let addr = two.fresh()?;
        alone.push(ran(&addr, &td, &format!("alone_{i}"), body)?);
    }
    let same_alone = (0..2)
        .map(|i| {
            same_ids(
                &format!("request {i}: alone against together"),
                &alone[i].ids,
                &first.ran[i].ids,
            )
        })
        .filter(|&same| same)
        .count();
    println!(
        "slots: together==alone {same_alone}/2 (each alone {})",
        if s.erase {
            "on the same server after both slots were erased"
        } else {
            "on a fresh server of two slots: the seat takes no slot actions"
        }
    );
    check(ok, "slots_together_as_alone_alone", same_alone == 2);

    // The twist pair, on the same server.
    *ok &= twist_pair(s, two, &td)?;
    Ok([first.ran[0].ids.clone(), first.ran[1].ids.clone()])
}

/// The request pairs of [`slots_together_keep_their_own`]: [`TOGETHER_P`]'s and two more, since a wrong store can still name
/// a near tie on one pair.
const OWN_P: [[&str; 2]; 3] = [
    TOGETHER_P,
    [
        "To boil an egg, first",
        "The capital of France is Paris, and the capital of Japan is",
    ],
    [
        "fn main() { let mut total = 0; for i in 0..10 {",
        "Once upon a time there was a small fox who lived near a river and",
    ],
];

/// How far under the id its answer alone takes, in nats, the id a chat takes beside another may lie where the two part. Over
/// 20 chats of 48 corpus ids each on the Glimmer fixture the farthest lay 0.129 under on an RTX 5090 and 0.130 on a GB10
/// [measured 2026-12-28]; the band is twice that. How many ids the two share says nothing: a sound chat parted after one.
const OWN_NATS: f64 = 0.26;

/// The candidates the answer alone names at each position.
const OWN_PROBS: u64 = 10;

/// The fewest decode rounds of both slots a pair makes, of the 63 two answers of [`TOGETHER_N`] ids can share.
const OWN_ROUNDS: f64 = 32.0;

/// The clause of [`slots_together_keep_their_own`].
const OWN: &str = "slots_together_own";

/// How far `id` lies under the id answered at position `at` of an answer's `completion_probabilities`, in nats; `None` where
/// it is no candidate there. The best candidate is not the measure: the candidates are read before `ignore_eos` takes the end
/// token out, so it can be one no answer may take.
fn under_the_answered(
    probs: &serde_json::Value,
    at: usize,
    id: u32,
) -> Result<Option<f64>, GateError> {
    let there = &probs[at];
    let answered = there["logprob"]
        .as_f64()
        .ok_or_else(|| format!("no logprob at position {at} of the answer alone: {there}"))?;
    let top = there["top_logprobs"]
        .as_array()
        .filter(|t| !t.is_empty())
        .ok_or_else(|| format!("no candidates at position {at} of the answer alone"))?;
    for c in top {
        if c["id"].as_u64() == Some(u64::from(id)) {
            let own = c["logprob"]
                .as_f64()
                .ok_or_else(|| format!("position {at}: a candidate without a logprob: {c}"))?;
            return Ok(Some(answered - own));
        }
    }
    Ok(None)
}

/// `slots_together_own`: on a seat whose pass of several slots rounds otherwise than a step, so that a chat's ids can part
/// from its ids alone (Muse Glimmer's under `BLOOMERY_SLOT_ROWS` unset, removed from the server's environment here), a server
/// of two slots answers each of two overlapping requests as its own: the first id that parts from the answer alone on that
/// server lies within [`OWN_NATS`] of the id answered there, a near tie the rounding turned. Each pair makes [`OWN_ROUNDS`]
/// rounds of both slots or more, every answer is whole, and the load line names `rows` as the arm that ran.
/// [`slots_together_as_alone`] holds the ids whole where the rows are the step's.
pub fn slots_together_keep_their_own(
    s: &Slots,
    dir: &Path,
    lever: &str,
    rows: &str,
) -> Result<bool, GateError> {
    let mut ok = true;
    if !tier::run_clause(OWN, Tag::SelfConsistency)? {
        return Ok(ok);
    }
    let d = dir.join("slots-own");
    std::fs::create_dir_all(&d)?;
    let unset = Slots {
        gate: s.gate,
        command: Box::new(|| {
            let (mut cmd, args) = (s.command)()?;
            set_levers(&mut cmd, &[(lever, None)]);
            Ok((cmd, args))
        }),
        slot_ctx: s.slot_ctx,
        erase: s.erase,
        pass: s.pass,
        twist: s.twist,
        past_eos: s.past_eos,
    };
    let (served, addr, err_log) = slots_server(&unset, &d, "two", 2, false)?;
    let mut two = Two {
        s: &unset,
        dir: &d,
        residency_off: false,
        served,
        addr,
        restarts: 0,
    };
    let log = std::fs::read_to_string(&err_log)?;
    let named = log
        .lines()
        .filter(|l| l.starts_with("load "))
        .any(|l| l.split(' ').any(|w| w == rows));
    let (mut own, mut together_enough) = (0, 0);
    for (k, prompts) in OWN_P.iter().enumerate() {
        let bodies = prompts.map(|p| {
            let mut body = plain_body(p, TOGETHER_N);
            body["ignore_eos"] = json!(true);
            body
        });
        let addr = two.fresh()?;
        let names = [format!("own_{k}_a"), format!("own_{k}_b")];
        let pair = together(
            &addr,
            &d,
            (names[0].as_str(), &bodies[0]),
            (names[1].as_str(), &bodies[1]),
        )?;
        println!("slots: pair {k}: {} rounds of both slots", pair.rounds2);
        together_enough += usize::from(pair.rounds2 >= OWN_ROUNDS);
        for (i, (beside, mut body)) in pair.ran.iter().zip(bodies).enumerate() {
            body["n_probs"] = json!(OWN_PROBS);
            let addr = two.fresh()?;
            let name = format!("own_{k}_alone_{i}");
            let alone = ran(&addr, &d, &name, &body)?;
            for (what, ids) in [("beside another", &beside.ids), ("alone", &alone.ids)] {
                if ids.len() as u64 != TOGETHER_N {
                    return Err(format!(
                        "pair {k} request {i} answered {} ids {what}, not {TOGETHER_N}",
                        ids.len()
                    )
                    .into());
                }
            }
            let answer: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(d.join(format!("{name}.json")))?)?;
            let kept = match first_apart(&beside.ids, &alone.ids) {
                None => {
                    println!("slots: pair {k} request {i}: the {TOGETHER_N} ids alone");
                    true
                }
                Some(at) => {
                    let probs = &answer["completion_probabilities"];
                    let under = under_the_answered(probs, at, beside.ids[at])?;
                    println!(
                        "slots: pair {k} request {i}: parts from its answer alone at {at}, its id there {}",
                        under.map_or_else(
                            || format!("none of the {OWN_PROBS} best"),
                            |u| format!("{u:.4} nats under the one alone"),
                        )
                    );
                    under.is_some_and(|u| u <= OWN_NATS)
                }
            };
            own += usize::from(kept);
        }
    }
    println!("two-slot server stopped: {}", two.served.stop()?);
    let pairs = OWN_P.len();
    println!(
        "slots: own {own}/{}, pairs of {OWN_ROUNDS} rounds together or more {together_enough}/{pairs}, the load line names {rows}: {named}",
        2 * pairs
    );
    check(
        &mut ok,
        OWN,
        own == 2 * pairs && together_enough == pairs && named,
    );
    Ok(ok)
}

/// The two greedy requests of steps 1 to 3.
fn pair_bodies(s: &Slots) -> [serde_json::Value; 2] {
    TOGETHER_P.map(|p| s.plain(p, TOGETHER_N))
}

/// The twist pair (step 4 of [`slots_together_as_alone`]) on the two-slot server `two`.
fn twist_pair(s: &Slots, two: &mut Two, dir: &Path) -> Result<bool, GateError> {
    let mut ok = true;
    let jump_body = json!({
        "prompt": TWIST_ASK, "n_predict": TOGETHER_N, "temperature": 0, "cache_prompt": false,
        "return_tokens": true,
        "response_format": { "type": "json_schema", "json_schema": { "name": "intent", "schema": {
            "type": "object",
            "properties": { "intent": { "type": "string", "enum": TWIST_INTENTS } },
            "required": ["intent"],
            "additionalProperties": false,
        } } },
    });
    let mut lang_body = s.plain(TOGETHER_P[1], TWIST_LANG_N);
    lang_body["output_lang"] = json!("ko");
    // A request the seat cannot run through the common server is replaced by a plain one, so the
    // pair still runs; the reason is printed.
    let (a_body, a_what) = match s.twist.jump {
        None => (jump_body, "schema jump"),
        Some(why) => {
            println!("slots: twist: the schema request is skipped: {why}");
            (s.plain(TOGETHER_P[0], TOGETHER_N), "plain")
        }
    };
    let (b_body, b_what) = match s.twist.lang {
        None => (lang_body, "output_lang ko"),
        Some(why) => {
            println!("slots: twist: the output-language request is skipped: {why}");
            (s.plain(TOGETHER_P[1], TWIST_LANG_N), "plain")
        }
    };
    // The long request first, the short one posted once the long one decodes: the short one's
    // few engine calls (the schema request makes no decode round of its own) run inside it.
    let addr = two.fresh()?;
    let pair = flight(&addr, dir, ("twist_a", &a_body), ("twist_b", &b_body), true)?;
    println!(
        "slots: twist {a_what} + {b_what}: the first ran inside the second's decode {} (the \
         second seen decoding first {}; peak busy slots {}, decode rounds of width 2 +{}); on \
         slots {:?} and {:?}",
        pair.inside(),
        pair.long_decoding,
        pair.peak,
        pair.rounds2,
        pair.ran[0].slot,
        pair.ran[1].slot
    );
    check(
        &mut ok,
        "slots_together_as_alone_twist_overlap",
        pair.inside(),
    );
    let mut alone = Vec::new();
    for (i, body) in [&a_body, &b_body].into_iter().enumerate() {
        let addr = two.fresh()?;
        alone.push(ran(&addr, dir, &format!("twist_alone_{i}"), body)?);
    }
    // The schema request: its answer is one of the enum, taken on the jump arm with no decode
    // step, together and alone.
    if s.twist.jump.is_none() {
        let mut jump = true;
        for (what, r) in [("together", &pair.ran[0]), ("alone", &alone[0])] {
            let c = &r.constrained;
            let intent = serde_json::from_str::<serde_json::Value>(&r.content)
                .ok()
                .and_then(|v| v["intent"].as_str().map(str::to_owned));
            let count = |k: &str| c[k].as_u64().unwrap_or(u64::MAX);
            let took = c["arm"] == "jump"
                && count("next_calls") == 0
                && count("lead") > 0
                && intent
                    .as_deref()
                    .is_some_and(|i| TWIST_INTENTS.contains(&i));
            println!(
                "slots: twist schema request {what}: answer {:?} intent {intent:?}; constrained {c}: \
                 jump arm with no decode step {took}",
                r.content
            );
            jump &= took;
        }
        let kept = |k: &str| pair.ran[0].constrained[k] == alone[0].constrained[k];
        let counts = [
            "spans",
            "span_ids",
            "decisions",
            "free_steps",
            "lead",
            "tail",
        ]
        .iter()
        .all(|k| kept(k));
        println!(
            "slots: twist schema request: the program's counts equal together and alone {counts}"
        );
        check(
            &mut ok,
            "slots_together_as_alone_twist_jump_arm",
            jump && counts,
        );
    }
    let same = (0..2)
        .map(|i| {
            same_ids(
                &format!("twist request {i}: alone against together"),
                &alone[i].ids,
                &pair.ran[i].ids,
            )
        })
        .filter(|&same| same)
        .count();
    println!("slots: twist together==alone {same}/2");
    check(&mut ok, "slots_together_as_alone_twist_alone", same == 2);
    Ok(ok)
}
