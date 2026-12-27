//! The start of a server as the agent that runs it reads it, beside the human lines on stderr.
//!
//! A `--plan --json` run ends with one JSON line on stdout, `bloomery.plan/1`: the placement, the
//! context and the slots the plan chose, the weight bytes it leaves on the host and pages from the
//! NVMe tier, and the host need. The seats print their plan through common printers
//! ([`crate::generate::PlaceWhy::record`], [`crate::generate::choose_ctx_of`],
//! [`crate::need::staged`]), and each notes here what it printed ([`note_place`], [`note_ctx`],
//! [`note_need`]); no seat holds a branch for the line. [`plan_exit`] is the one end of a `--plan`
//! run: every seat calls it where it used to exit 0.
//!
//! A refusal is a [`Refusal`] — an exit code of `serve::exit` beside its message and the argument
//! lists that fix it — or an error the chain of which names one ([`exit_serve`] reads the types of
//! the crates the start path calls). An error no type names keeps the unnamed status 1, so nothing
//! changes class by accident.
//!
//! The listener a start binds before the fetch ([`bind_early`]) is handed to the seat's server
//! at its bind ([`take_early`]). Its `/health` answer follows the load's own count
//! ([`follow_load`]), and a seat that knows where its plan puts the weights says so once
//! ([`note_tiers`]): the `plan` event and the plan line carry the tiers.
//!
//! Every second of a start from [`bind_early`] on has a name: the start and its seat say where a
//! stage begins ([`stage`]), the stage runs to where the next one begins, and the server's bind
//! ([`take_early`]) prints them with their sum on one line. A seat that names none is one stage,
//! `seat` ([`note_seat`]). What a stage spends inside the model's load is the `load phases` record's.
//!
//! A start by name that asks one row, held whole by the cache, runs no plan child: its pick is
//! deferred ([`defer_pick`]) and the seat's own plan is the plan. The seat says where that plan is
//! made ([`plan_made`], on the line a `--plan` run ends at with [`plan_exit`]), the `pick` event
//! follows with the plan's figures, and a refusal the run meets from where a plan child goes
//! ([`plan_begins`]) to there ends the start as the pick of a plan child would have. An error from
//! anywhere else keeps its own class, and the pick is dropped ([`drop_pick`]); a server about to be
//! made with the pick still waiting is a named error ([`plan_was_made`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

/// The stages of this start, each with where it began, in order.
static STAGES: Mutex<Vec<(&'static str, Instant)>> = Mutex::new(Vec::new());

/// From here on this start is in the stage `name`, until the next one is named or its server binds.
/// A stage named again goes on where it stopped: its times are summed.
pub fn stage(name: &'static str) {
    STAGES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((name, Instant::now()));
}

/// The line a start whose server binds at `end` says of its `stages`; `None` for one that named none.
#[cfg(any(test, feature = "deepseek41", feature = "clef"))]
fn stages_line(stages: &[(&'static str, Instant)], end: Instant) -> Option<String> {
    let (_, first) = stages.first()?;
    let ends = stages.iter().skip(1).map(|&(_, at)| at).chain([end]);
    let mut sums: Vec<(&'static str, f64)> = Vec::new();
    for (&(name, from), to) in stages.iter().zip(ends) {
        let took = to.saturating_duration_since(from).as_secs_f64();
        match sums.iter_mut().find(|(held, _)| *held == name) {
            Some((_, sum)) => *sum += took,
            None => sums.push((name, took)),
        }
    }
    let sums: Vec<String> = sums
        .iter()
        .map(|(name, took)| format!("{name}_s={took:.2}"))
        .collect();
    Some(format!(
        "start stages total_s={:.2} {}",
        end.saturating_duration_since(*first).as_secs_f64(),
        sums.join(" ")
    ))
}

/// Prints [`stages_line`] at the server's bind, once: the stages are taken.
#[cfg(any(feature = "deepseek41", feature = "clef"))]
fn stages_end() {
    let stages = std::mem::take(&mut *STAGES.lock().unwrap_or_else(PoisonError::into_inner));
    if let Some(line) = stages_line(&stages, Instant::now()) {
        eprintln!("{line}");
    }
}

/// The context a plan chose.
#[derive(Clone, Debug)]
pub(crate) struct CtxNote {
    slot_ctx: u64,
    slots: u64,
    rule: &'static str,
    limit: u64,
}

/// What the plan needs: the host's bytes, each card's, the routed-expert bytes the host keeps
/// (resident or paged) and of them the bytes paged from the NVMe tier.
#[derive(Clone, Debug)]
struct NeedNote {
    bytes: u64,
    cards: Vec<(String, u64)>,
    host_bytes: u64,
    paged: u64,
}

/// What the plan printed, as the seats noted it.
struct Report {
    per_slot: bool,
    seat: Option<&'static str>,
    place: Option<(String, String)>,
    ctx: Option<CtxNote>,
    need: Option<NeedNote>,
}

static REPORT: Mutex<Report> = Mutex::new(Report {
    per_slot: false,
    seat: None,
    place: None,
    ctx: None,
    need: None,
});

/// Whether this run was asked for `--plan --json`.
static PLAN_JSON: AtomicBool = AtomicBool::new(false);

/// What a run does when its plan is staged: the load is next.
static LOADING: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

fn report() -> MutexGuard<'static, Report> {
    REPORT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Names the seat this run serves, which the plan line carries; its stage of the start begins.
pub fn note_seat(word: &'static str) {
    stage("seat");
    report().seat = Some(word);
}

/// Keeps the effective context flag's units for refusals after the slot parser has read it.
pub fn note_slot_ctx(per_slot: bool) {
    report().per_slot = per_slot;
}

/// Whether the effective context flag [`note_slot_ctx`] kept is `--slot-ctx`.
#[must_use]
pub fn slot_ctx_noted() -> bool {
    report().per_slot
}

/// The placement the run takes and why, as the `place unset` record prints them.
pub fn note_place(place: &str, why: &str) {
    report().place = Some((place.to_owned(), why.to_owned()));
}

/// The context a slot serves, the slots, the rule that set it and the model's limit, as the `ctx`
/// line prints them.
pub fn note_ctx(slot_ctx: u64, slots: u64, rule: &'static str, limit: u64) {
    report().ctx = Some(CtxNote {
        slot_ctx,
        slots,
        rule,
        limit,
    });
}

/// The context [`note_ctx`] kept last, for a probe that notes its own and gives the note back
/// ([`restore_ctx`]).
pub(crate) fn noted_ctx() -> Option<CtxNote> {
    report().ctx.clone()
}

/// Puts back the context note [`noted_ctx`] read.
pub(crate) fn restore_ctx(note: Option<CtxNote>) {
    report().ctx = note;
}

/// The plan's need: `bytes` of host, each card's bytes, the routed-expert bytes the host keeps
/// (`host_bytes`, the NVMe tier's `paged` among them). The load is next, so the hook that
/// [`on_loading`] installed runs.
pub fn note_need(bytes: u64, cards: &[(String, u64)], host_bytes: u64, paged: u64) {
    report().need = Some(NeedNote {
        bytes,
        cards: cards.to_vec(),
        host_bytes,
        paged,
    });
    if let Some(hook) = LOADING.get() {
        hook();
    }
}

/// Installs what runs when a plan is staged for its load (once; a second call is ignored): the
/// start moves its `/health` answer from planning to loading.
pub fn on_loading(hook: impl Fn() + Send + Sync + 'static) {
    let _ = LOADING.set(Box::new(hook));
}

/// Asks that a `--plan` run end with its `bloomery.plan/1` line ([`plan_exit`]).
pub fn set_plan_json(on: bool) {
    PLAN_JSON.store(on, Ordering::SeqCst);
}

/// Whether the run was asked for `--plan --json`.
#[must_use]
pub fn plan_json_asked() -> bool {
    PLAN_JSON.load(Ordering::SeqCst)
}

/// The placement word the plan noted, for the `ready` event.
#[must_use]
pub fn noted_place() -> Option<String> {
    report().place.as_ref().map(|(place, _)| place.clone())
}

#[cfg(any(feature = "deepseek41", feature = "clef"))]
pub use agent::{
    PendingPick, Refusal, announce_plan, bind_early, check_template, class_of, defer_pick,
    driver_found, drop_pick, ended, exit_serve, follow_load, note_tiers, noted_tiers,
    pick_deferred, plan_begins, plan_exit, plan_line, plan_made, plan_made_with, plan_was_made,
    refusal_json, take_early,
};

/// The agent-facing half, which the server crate's types and JSON need.
#[cfg(any(feature = "deepseek41", feature = "clef"))]
mod agent {
    use std::error::Error;
    use std::ffi::OsString;
    use std::fmt;
    use std::io::{self, Write};
    use std::path::Path;
    use std::process::ExitCode;
    use std::sync::{Mutex, PoisonError};

    use model::placement::PlacementError;
    use model::placement::ctx::PastLimit;
    use model::placement::ctx_ask::Short;
    use model::placement::load_progress::{Count, Step, Tally};
    use model::placement::need_hook::{self, HookError};
    use model::placement::workstation::HostShort;
    use serde_json::{Value, json};
    use serve::event::{self, Event, Tier};
    use serve::exit::{self, Code};
    use serve::listener::Progress;
    use serve::preflight::Driver;
    use serve::{Listener, ServeError};

    use super::{CtxNote, NeedNote, Report, plan_json_asked, report};
    use crate::GateError;
    use crate::generate::{CtxDoesNotFit, FloorShort};

    /// The schema a plan line names.
    const PLAN_SCHEMA: &str = "bloomery.plan/1";

    /// A refusal a start names: the code that ends the process, what was refused and why, and the
    /// argument lists that fix it, each one runnable as it stands.
    #[derive(Debug)]
    pub struct Refusal {
        pub code: Code,
        pub message: String,
        pub next: Vec<Vec<String>>,
        /// The bytes the plan took, the room it had and the largest context that holds there,
        /// where the refusal is a lack of room.
        pub short: Option<event::Short>,
    }

    impl Refusal {
        /// A refusal of class `code` saying `message`.
        pub fn new(code: Code, message: impl Into<String>) -> Refusal {
            Refusal {
                code,
                message: message.into(),
                next: Vec::new(),
                short: None,
            }
        }

        /// The refusal saying the bytes the plan took, the room it had and the largest context
        /// that holds there.
        #[must_use]
        pub fn lacking(mut self, short: event::Short) -> Refusal {
            self.short = Some(short);
            self
        }

        /// The refusal with one more argument list that fixes it.
        #[must_use]
        pub fn offering(mut self, argv: &[&str]) -> Refusal {
            self.next
                .push(argv.iter().map(|a| (*a).to_owned()).collect());
            self
        }
    }

    impl fmt::Display for Refusal {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.message)
        }
    }

    impl Error for Refusal {}

    /// Checks the template a start names (`--chat-template-file`) before anything is fetched: a file
    /// that cannot be read is [`Code::NoModel`], as on the Mac server.
    pub fn check_template(file: &serve::vocab::TemplateFile) -> Result<(), Refusal> {
        file.check().map_err(|e| Refusal::new(Code::NoModel, e))
    }

    /// The tiers the plan placed, as the seat noted them ([`note_tiers`]).
    static TIERS: Mutex<Option<Vec<Tier>>> = Mutex::new(None);

    /// Where the plan puts the weights, tier by tier, as the seat read it from its plan: the
    /// plan line carries them as `tiers`. A seat that notes none leaves the key out, never a
    /// guessed split.
    pub fn note_tiers(tiers: &[Tier]) {
        *TIERS.lock().unwrap_or_else(PoisonError::into_inner) = Some(tiers.to_vec());
    }

    /// The tiers [`note_tiers`] kept.
    #[must_use]
    pub fn noted_tiers() -> Option<Vec<Tier>> {
        TIERS.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Says the `plan` event: `place` and the tiers a seat noted ([`note_tiers`]), once, between
    /// `bound` and `ready`. A seat that noted no tiers says nothing.
    pub fn announce_plan(place: &str) {
        if let Some(tiers) = noted_tiers() {
            event::emit(&Event::Plan {
                place,
                tiers: &tiers,
            });
        }
    }

    /// What a deferred pick does with the plan line of the plan the seat made; the error is a
    /// line that is no plan.
    pub type Made = Box<dyn FnOnce(&Value) -> Result<(), String> + Send>;

    /// What a deferred pick ends the start with when the seat's plan ended in a refusal: given the
    /// code word and the bytes it asked of the room it had (and the largest context that holds in
    /// it), as a plan child's refusal line (`refusal_json`) would have said them.
    pub type Refused = Box<dyn FnOnce(&str, Option<event::Short>) -> ExitCode + Send>;

    /// A pick made with no plan: the row is chosen, and its figures are the seat's own plan's.
    pub struct PendingPick {
        /// Says the `pick` event with the plan line.
        pub made: Made,
        /// Ends the start as the pick's refusal.
        pub refused: Refused,
    }

    /// A pick that waits, and whether the start has come to the seat's plan: a start ends as the
    /// pick's refusal only from there.
    struct Waiting {
        pick: PendingPick,
        planning: bool,
    }

    /// Where a pick waits for the seat's plan.
    type Slot = Mutex<Option<Waiting>>;

    static PENDING: Slot = Mutex::new(None);

    fn take_from(slot: &Slot) -> Option<Waiting> {
        slot.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    #[cfg(test)]
    fn pending() -> Option<PendingPick> {
        take_from(&PENDING).map(|w| w.pick)
    }

    /// The end of a start whose pick waits for the plan, when `slot` holds one: the pick's refusal
    /// for the plan's `code` word and the bytes it asked, if the start came to the plan
    /// ([`plan_begins`]). A pick that was waiting while the start was somewhere a plan child never
    /// went (the fetch of the files, a decision head) is dropped, and the end is the caller's.
    fn end_pending(slot: &Slot, code: &str, short: Option<event::Short>) -> Option<ExitCode> {
        let waiting = take_from(slot)?;
        waiting
            .planning
            .then(|| (waiting.pick.refused)(code, short))
    }

    /// Defers the pick of a start by name to the seat's plan ([`plan_made`]). A second call
    /// replaces the first.
    pub fn defer_pick(pick: PendingPick) {
        *PENDING.lock().unwrap_or_else(PoisonError::into_inner) = Some(Waiting {
            pick,
            planning: false,
        });
    }

    /// The start comes to where a plan child goes: from here the errors of the run up to the seat's
    /// plan ([`plan_made`]) are the errors that child would have ended in, and end the start as the
    /// pick's refusal. What came before (the fetch of the files a pick asks nothing of, the
    /// model's path) ends the start as it would without a pick. Does nothing with no pick waiting.
    pub fn plan_begins() {
        if let Some(waiting) = PENDING
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            waiting.planning = true;
        }
    }

    /// Gives up the pick that waits for the seat's plan, for a start that ends somewhere no plan
    /// is made: its refusal is its own.
    pub fn drop_pick() {
        drop(take_from(&PENDING));
    }

    /// Whether a pick still waits for the seat's plan ([`defer_pick`]): a seat that makes no plan
    /// ([`plan_made`]) must not be started with one waiting.
    pub fn pick_deferred() -> bool {
        PENDING
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    /// Where a seat's plan is made, on the line a `--plan` run ends at ([`plan_exit`]): says the
    /// deferred pick ([`defer_pick`]) with the plan the seat noted. Without a deferred pick it does
    /// nothing. A seat whose notes make no plan line (no context or no placement) is refused as
    /// `unsupported`, as [`plan_exit`] refuses it, and the deferred pick stays for the refusal's
    /// end ([`exit_serve`]).
    pub fn plan_made() -> Result<(), GateError> {
        plan_made_with(|| Ok(()))
    }

    /// [`plan_made`] for a seat whose plan notes are not all made where its `--plan` run ends: with
    /// a pick waiting, `stage` makes the notes the plan line reads first (the seat's open makes
    /// them later, after the line is read). With no pick it runs nothing.
    pub fn plan_made_with(stage: impl FnOnce() -> Result<(), GateError>) -> Result<(), GateError> {
        made_in(&PENDING, stage, plan_line)
    }

    /// The seat's server is about to be made: a pick that still waits means the seat never made
    /// its plan ([`plan_made`]), and its `pick` event would never be said. Ends the start by name
    /// as `unsupported` (the pick is dropped, so its own refusal does not stand in).
    pub fn plan_was_made() -> Result<(), GateError> {
        if take_from(&PENDING).is_none() {
            return Ok(());
        }
        Err(Box::new(Refusal::new(
            Code::Unsupported,
            "this seat made no plan for the pick of a start by name to wait for (it never said \
             where its plan is made, `start::plan_made`); start it with -m PATH",
        )))
    }

    /// [`plan_made`] on `slot`: the notes `stage` makes and the plan line asked of `line` only when
    /// `slot` holds a pick.
    fn made_in(
        slot: &Slot,
        stage: impl FnOnce() -> Result<(), GateError>,
        line: impl FnOnce() -> Result<Value, String>,
    ) -> Result<(), GateError> {
        if slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none()
        {
            return Ok(());
        }
        stage()?;
        let line = line()
            .map_err(|why| -> GateError { Box::new(Refusal::new(Code::Unsupported, why)) })?;
        match take_from(slot) {
            Some(Waiting { pick, .. }) => (pick.made)(&line)
                .map_err(|why| -> GateError { Box::new(Refusal::new(Code::Refused, why)) }),
            None => Ok(()),
        }
    }

    /// Makes `progress`'s load answer the loader's own count: every change of `tally` (bytes
    /// placed, bytes the loads that began will place, the step) is said to `/health` as it
    /// happens.
    pub fn follow_load(progress: Progress, tally: &Tally) {
        tally.on_change(move |Count { done, total, step }| {
            progress.load(done, total, step.map(Step::name));
        });
    }

    /// The plan the notes hold, as the `bloomery.plan/1` line says it ([`line_of`]), with the
    /// tiers a seat noted.
    pub fn plan_line() -> Result<Value, String> {
        plan_line_with(&report(), noted_tiers().as_deref())
    }

    /// [`line_of`] of `report`, with `tiers` where a seat noted them.
    fn plan_line_with(report: &Report, tiers: Option<&[Tier]>) -> Result<Value, String> {
        let mut line = line_of(report)?;
        if let Some(tiers) = tiers {
            line["tiers"] = event::tiers_json(tiers);
        }
        Ok(line)
    }

    /// `report` as the `bloomery.plan/1` line, or what the seat did not print: a seat whose plan
    /// names no context or no placement cannot answer `--plan --json`, and says so instead of a
    /// guessed figure.
    fn line_of(report: &Report) -> Result<Value, String> {
        let CtxNote {
            slot_ctx,
            slots,
            rule,
            limit,
        } = report
            .ctx
            .clone()
            .ok_or("the seat's plan printed no context line, so it has no --plan --json answer")?;
        let (place, why) = report.place.clone().ok_or(
            "the seat's plan printed no placement record, so it has no --plan --json answer",
        )?;
        // A plan that stages no need record puts no routed expert on the host.
        let need = report.need.clone();
        let (host_bytes, paged) = need.as_ref().map_or((0, 0), |n| (n.host_bytes, n.paged));
        Ok(json!({
            "schema": PLAN_SCHEMA,
            "seat": report.seat,
            "place": place,
            "place_why": why,
            "ctx": slot_ctx,
            "ctx_rule": rule,
            "slots": slots,
            "limit": limit,
            "host_bytes": host_bytes,
            "paged": paged,
            "need": need.map(|NeedNote { bytes, cards, .. }| json!({"bytes": bytes, "cards": cards})),
        }))
    }

    /// The `bloomery.plan/1` line of a plan the run refused: the code, the words and, where the
    /// refusal is a lack of room, the bytes the plan took of the memory it was short in, that
    /// memory's room and the largest context that holds there (`null` where it names none).
    #[must_use]
    pub fn refusal_json(code: Code, message: &str, short: Option<event::Short>) -> Value {
        json!({
            "schema": PLAN_SCHEMA,
            "refused": {
                "code": code.name(),
                "message": message,
                "need": short.map(|s| s.need),
                "room": short.map(|s| s.room),
                "ctx_fits": short.and_then(|s| s.ctx_fits),
            },
        })
    }

    /// Ends a `--plan` run where the seat's plan is printed. With `--json` it prints the plan
    /// line first; a seat that cannot answer it ends as a refusal, status and all.
    pub fn plan_exit() -> ! {
        if plan_json_asked() {
            match plan_line() {
                Ok(line) => {
                    println!("{line}");
                    let _ = io::stdout().flush();
                }
                Err(why) => {
                    let refusal: GateError = Box::new(Refusal::new(Code::Unsupported, why));
                    let _ = exit_serve(
                        &program_of(std::env::args_os().next()),
                        Err(refusal),
                        Code::Refused,
                        |_| Vec::new(),
                    );
                    std::process::exit(i32::from(Code::Unsupported.status()));
                }
            }
        }
        std::process::exit(0);
    }

    /// The name a process runs under, from its first argument: `bloomery-serve` or a stand-alone
    /// seat's binary, which prefixes the refusals it prints. A process with no first argument is
    /// `bloomery-serve`.
    fn program_of(arg0: Option<OsString>) -> String {
        arg0.as_deref()
            .map(Path::new)
            .and_then(Path::file_name)
            .map_or_else(
                || "bloomery-serve".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            )
    }

    /// The class an error of the start path names: the first error of its chain that names one;
    /// `None` for a chain no type names.
    pub fn class_of(e: &GateError) -> Option<Code> {
        classify(e.as_ref()).map(|(code, _, _)| code)
    }

    /// What an error says of its class: the code, the argument lists that fix it and, where it is
    /// a lack of room, the bytes it asked, the room it had and the largest context that holds.
    type Named = (Code, Vec<Vec<String>>, Option<event::Short>);

    /// `short` as the event says it, with `ctx_fits` the largest context that holds in its room.
    fn said(short: Short, ctx_fits: Option<u64>) -> event::Short {
        event::Short {
            need: short.need,
            room: short.room,
            ctx_fits,
        }
    }

    /// The class an error of the start path names, and the argument lists it offers: the first
    /// error of the chain that names one; `None` for a chain no type names.
    fn classify(e: &(dyn Error + 'static)) -> Option<Named> {
        let per_slot = report().per_slot;
        let mut link: Option<&(dyn Error + 'static)> = Some(e);
        while let Some(err) = link {
            if let Some(found) = named_by(err, per_slot) {
                return Some(found);
            }
            link = err.source();
        }
        None
    }

    /// What `err` itself says of its class: a [`Refusal`], or one of the types the start path
    /// calls.
    fn named_by(err: &(dyn Error + 'static), per_slot: bool) -> Option<Named> {
        let ctx_next = |ctx: u64| {
            let flag = if per_slot { "--slot-ctx" } else { "--ctx-size" };
            vec![vec![flag.to_owned(), ctx.to_string()]]
        };
        if let Some(r) = err.downcast_ref::<Refusal>() {
            return Some((r.code, r.next.clone(), r.short));
        }
        #[cfg(feature = "hf")]
        {
            if let Some(h) = err.downcast_ref::<hf::HfError>() {
                return Some((hf_code(h), Vec::new(), None));
            }
        }
        if let Some(p) = err.downcast_ref::<PlacementError>() {
            return Some((
                placement_code(p),
                Vec::new(),
                memory_short(p).map(|s| said(s, None)),
            ));
        }
        if let Some(f) = err.downcast_ref::<FloorShort>() {
            return Some((Code::NoFit, Vec::new(), Some(said(f.short, None))));
        }
        if let Some(c) = err.downcast_ref::<CtxDoesNotFit>() {
            let largest = if per_slot {
                c.largest_slot
            } else {
                c.largest_total
            };
            let next = largest.map(ctx_next).unwrap_or_default();
            return Some((Code::NoFit, next, Some(said(c.short, largest))));
        }
        if let Some(h) = err.downcast_ref::<HostShort>() {
            return Some((
                Code::NoFit,
                Vec::new(),
                Some(event::Short {
                    need: h.need.bytes(),
                    room: h.available,
                    ctx_fits: None,
                }),
            ));
        }
        if let Some(p) = err.downcast_ref::<PastLimit>() {
            return Some((Code::Usage, ctx_next(p.limit), None));
        }
        if err.downcast_ref::<bloomery_levers::LeverError>().is_some() {
            return Some((Code::Lever, Vec::new(), None));
        }
        if let Some(s) = err.downcast_ref::<ServeError>() {
            let code = Code::of(s);
            let next = if code == Code::PortInUse {
                vec![vec!["--port".to_owned(), "0".to_owned()]]
            } else {
                Vec::new()
            };
            return Some((code, next, None));
        }
        if matches!(
            err.downcast_ref::<HookError>(),
            Some(HookError::Refused { .. })
        ) {
            return Some((Code::Retry, Vec::new(), None));
        }
        None
    }

    /// The class of a hub refusal. A denied or missing repo is told by the text `hf::fetch` gives
    /// the status it read.
    #[cfg(feature = "hf")]
    fn hf_code(e: &hf::HfError) -> Code {
        use hf::HfError;
        match e {
            HfError::Repo(_)
            | HfError::Source(_)
            | HfError::CheckpointQuant { .. }
            | HfError::HubOffline(_)
            | HfError::NoCache => Code::Usage,
            HfError::CheckpointUnsupported { .. } => Code::Unsupported,
            HfError::NoGguf { .. }
            | HfError::NoQuant { .. }
            | HfError::NoMatch { .. }
            | HfError::TwoMatches { .. }
            | HfError::NoFile { .. }
            | HfError::IncompleteSet { .. } => Code::NoModel,
            HfError::Network { .. } | HfError::Offline { .. } => Code::Network,
            HfError::Unavailable { .. } => Code::Retry,
            HfError::Curl { why, .. } if why.contains(hf::fetch::DENIED_HINT) => Code::Denied,
            HfError::Curl { why, .. } if why.contains(hf::fetch::NOT_THERE_HINT) => Code::NoModel,
            HfError::Curl { .. }
            | HfError::Listing { .. }
            | HfError::Path { .. }
            | HfError::TwoDrafts { .. }
            | HfError::Size { .. }
            | HfError::Hash { .. }
            | HfError::Range { .. }
            | HfError::Io { .. } => Code::Refused,
        }
    }

    /// The memory a placement refusal says the plan does not fit, with the bytes it asked: a
    /// card's, the host's floor, or the host's K/V pages past its room, each the one reading its
    /// own method gives. A refusal that reaches the start path unread by a context search (a
    /// set context a seat did not ask the slots' share of, a family that does not search) is
    /// that memory's class all the same.
    fn memory_short(e: &PlacementError) -> Option<Short> {
        e.card_short()
            .or_else(|| e.host_floor_short())
            .or_else(|| e.kv_host_short())
    }

    /// The class of a placement refusal: a memory the plan does not fit is [`Code::NoFit`], a
    /// program the seats do not run [`Code::Unsupported`], the rest the unnamed refusal.
    fn placement_code(e: &PlacementError) -> Code {
        if memory_short(e).is_some()
            || matches!(
                e,
                PlacementError::TierBatchCard { .. }
                    | PlacementError::TierBatchHost { .. }
                    | PlacementError::ResidencyOverHost(_)
            )
        {
            Code::NoFit
        } else if matches!(e, PlacementError::Unimplemented(_)) {
            Code::Unsupported
        } else {
            Code::Refused
        }
    }

    /// What the driver answers a start: its library's load as cuda-bindings loads it (`dyn_load`:
    /// `libcuda.so.1`, then `libcuda.so`, and its `cuDriverGetVersion` refused as too old below the
    /// CUDA major the build's toolkit is), read through that crate's own `cuda_driver_load_error`.
    pub fn driver_found() -> Driver {
        use cuda_core::sys;
        match sys::cuda_driver_load_error() {
            None => Driver::Loaded,
            Some(sys::DynLoadError::RuntimeTooOld {
                runtime_version, ..
            }) => i32::try_from(*runtime_version).map_or_else(
                |_| Driver::Missing(format!("a runtime version {runtime_version}")),
                Driver::Version,
            ),
            Some(e) => Driver::Missing(e.to_string()),
        }
    }

    /// The process's exit for a seat's end, the decide seat's and the generative seats' alike: the
    /// engine ending the run is the class `engine`; any other end is a refusal no type names, the
    /// class `refused` (an error that names its class keeps it).
    pub fn ended(name: &str, r: Result<ServeError, GateError>) -> ExitCode {
        match r {
            Ok(ServeError::Engine(f)) => {
                eprintln!("{name}: {f}");
                // A plan child that ended so gave no plan line: the pick's `probe` refusal.
                if let Some(end) = end_pending(&PENDING, "probe", None) {
                    return end;
                }
                exit::refused(Code::Engine, &f.to_string(), &[])
            }
            Ok(e) => exit_serve(name, Err(e.into()), Code::Refused, |_| Vec::new()),
            Err(e) => exit_serve(name, Err(e), Code::Refused, |_| Vec::new()),
        }
    }

    /// Ends a start that failed with `r`: the stderr lines every exit prints
    /// ([`crate::print_refusal`]), the plan's refusal line under `--plan --json`, the `error`
    /// event, and the status of the error's class. An error no type names takes the class
    /// `unnamed` (the start's phase: the arguments' check is a usage refusal, the driver's a
    /// missing device). `more` adds argument lists to the ones the error carries, for the class it
    /// ends with (the start's own knowledge: a smaller variant).
    pub fn exit_serve(
        name: &str,
        r: Result<(), GateError>,
        unnamed: Code,
        more: impl FnOnce(Code) -> Vec<Vec<String>>,
    ) -> ExitCode {
        let Err(e) = r else {
            return ExitCode::SUCCESS;
        };
        let held_back = need_hook::refusal();
        let (found, mut next, short) = classify(e.as_ref()).unwrap_or((unnamed, Vec::new(), None));
        let code = if held_back.is_some() {
            Code::Retry
        } else {
            found
        };
        // A start whose pick waited for the seat's plan ends where a plan child would have: the
        // refusal is the pick's, as the child's refusal line gave it.
        if let Some(end) = end_pending(&PENDING, code.name(), short) {
            return end;
        }
        crate::print_refusal(name, &e, held_back.as_deref());
        next.extend(more(code));
        if code == Code::Usage && next.is_empty() {
            next.push(vec!["--help".to_owned()]);
        }
        let message = e.to_string();
        if plan_json_asked() {
            println!("{}", refusal_json(code, &message, short));
        }
        let argv: Vec<Vec<&str>> = next
            .iter()
            .map(|list| list.iter().map(String::as_str).collect())
            .collect();
        let lists: Vec<&[&str]> = argv.iter().map(Vec::as_slice).collect();
        exit::refused_short(code, &message, &lists, short)
    }

    /// The listener a start bound before its fetch, until the seat's server takes it.
    struct Early {
        host: String,
        port: u16,
        listener: Listener,
    }

    static EARLY: Mutex<Option<Early>> = Mutex::new(None);

    /// Binds `host:port` before the model is fetched: the listener answers 503 `loading` from
    /// here, and the `bound` event says where. A taken port is the error. The handle moves the
    /// answer's phase and its download's bytes. From the event on, a `POST /shutdown` held to
    /// `keys` ends the start.
    pub fn bind_early(
        host: &str,
        port: u16,
        keys: serve::flag::ApiKeys,
    ) -> io::Result<serve::listener::Progress> {
        super::stage("fetch");
        let listener = Listener::early((host, port))?;
        let progress = listener.progress();
        progress.take_shutdown(keys);
        event::emit(&Event::Bound {
            url: &event::url(listener.local_addr()),
        });
        *EARLY.lock().unwrap_or_else(PoisonError::into_inner) = Some(Early {
            host: host.to_owned(),
            port,
            listener,
        });
        Ok(progress)
    }

    /// The listener [`bind_early`] bound, for the seat whose server binds `host:port`: `None`
    /// when no start bound one. A seat that asks another address than the one bound is refused
    /// by name. The start ends here, and its stages are said ([`super::stage`]).
    pub fn take_early(host: &str, port: u16) -> io::Result<Option<Listener>> {
        super::stages_end();
        let taken = EARLY.lock().unwrap_or_else(PoisonError::into_inner).take();
        match taken {
            None => Ok(None),
            Some(early) if early.host == host && early.port == port => Ok(Some(early.listener)),
            Some(early) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the start listens on {}:{} and the seat binds {host}:{port}",
                    early.host, early.port
                ),
            )),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::Report;
        use super::*;
        use serve::EngineFailure;

        fn start_with(code: Code) -> Refusal {
            Refusal::new(code, "m")
        }

        /// An error that wraps another and names nothing itself.
        #[derive(Debug)]
        struct Wrapped(Refusal);

        impl fmt::Display for Wrapped {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the seat's own words")
            }
        }

        impl Error for Wrapped {
            fn source(&self) -> Option<&(dyn Error + 'static)> {
                Some(&self.0)
            }
        }

        /// A refusal names its own code whatever wraps it, and the first error of a chain that
        /// names one decides: an unnamed error on top of a named one is the named one's class;
        /// a chain no type names has no class of its own.
        #[test]
        fn a_refusal_in_the_chain_names_the_class() {
            let named = start_with(Code::NoFit).offering(&["--model", "m:q"]);
            let (code, next, _) = classify(&named).expect("a refusal names its class");
            assert_eq!(code, Code::NoFit);
            assert_eq!(next, vec![vec!["--model".to_owned(), "m:q".to_owned()]]);
            let wrapped = Wrapped(start_with(Code::DiskShort));
            let (code, ..) = classify(&wrapped).expect("the chain names a class");
            assert_eq!(code, Code::DiskShort);
            let unnamed: GateError = "the seat said no".into();
            assert!(classify(unnamed.as_ref()).is_none());
        }

        /// A context refusal offers the retry in the units of the flag the run noted:
        /// `--slot-ctx` takes one slot's largest share, `--ctx-size` the total over the slots,
        /// for both a capacity refusal and the model's limit.
        #[test]
        fn context_retry_names_the_flag_and_its_units() {
            use model::placement::ctx_ask::{Probe, Short, Side};
            let _note = super::super::slot_note_tests();
            for (total, slots, per_slot, flag, expected) in [
                (16_384, 1, true, "--slot-ctx", 8192),
                (131_072, 1, true, "--slot-ctx", 65_536),
                (65_536, 4, false, "--ctx-size", 32_768),
                (65_536, 4, true, "--slot-ctx", 8192),
            ] {
                let e = crate::generate::choose_ctx_of(
                    65_536,
                    (Some(total), slots),
                    (None, None),
                    |ctx| -> Result<Probe<()>, GateError> {
                        Ok(if ctx <= 8192 {
                            Probe::Holds(())
                        } else {
                            Probe::Short(Short {
                                on: Side::Card,
                                need: ctx,
                                room: 8192,
                            })
                        })
                    },
                )
                .err()
                .expect("capacity or model limit refusal");
                super::super::note_slot_ctx(per_slot);
                let (_, next, _) = classify(e.as_ref()).expect("a named refusal");
                assert_eq!(
                    next,
                    vec![vec![flag.to_owned(), expected.to_string()]],
                    "{total} over {slots}"
                );
            }
        }

        fn report_of(ctx: bool, place: bool, need: bool) -> Report {
            Report {
                per_slot: false,
                seat: Some("glm"),
                place: place.then(|| ("a".to_owned(), "one card".to_owned())),
                ctx: ctx.then_some(CtxNote {
                    slot_ctx: 8192,
                    slots: 2,
                    rule: "fitted",
                    limit: 32768,
                }),
                need: need.then(|| NeedNote {
                    bytes: 9,
                    cards: vec![("A6000".to_owned(), 5)],
                    host_bytes: 7,
                    paged: 3,
                }),
            }
        }

        /// A plan that noted no context or no placement is no answer: the line is an error naming
        /// what is missing, not a guessed figure; a plan with no need record leaves no expert on
        /// the host; a staged one says its host bytes, paged bytes and need.
        #[test]
        fn a_plan_line_is_what_the_seat_noted() {
            let e = line_of(&report_of(false, true, true)).expect_err("no context");
            assert!(e.contains("no context"), "{e}");
            let e = line_of(&report_of(true, false, true)).expect_err("no placement");
            assert!(e.contains("no placement"), "{e}");
            let held = line_of(&report_of(true, true, true)).expect("a plan");
            assert_eq!(held["schema"], PLAN_SCHEMA);
            assert_eq!(held["seat"], "glm");
            assert_eq!(
                (held["ctx"].as_u64(), held["slots"].as_u64()),
                (Some(8192), Some(2))
            );
            assert_eq!(held["host_bytes"], 7);
            assert_eq!(held["paged"], 3);
            assert_eq!(held["need"]["bytes"], 9);
            assert_eq!(held["need"]["cards"][0][0], "A6000");
            let whole = line_of(&report_of(true, true, false)).expect("a whole-card plan");
            assert_eq!(
                (whole["host_bytes"].as_u64(), whole["paged"].as_u64()),
                (Some(0), Some(0))
            );
            assert!(whole["need"].is_null());
        }

        /// A plan line carries `tiers` where a seat noted them, each tier's stated fields and no
        /// others, and none where it noted none; what a seat noted is what is read back.
        #[test]
        fn a_plan_line_carries_the_tiers_a_seat_noted() {
            let bare = plan_line_with(&report_of(true, true, true), None).expect("a plan");
            assert!(bare.get("tiers").is_none(), "{bare}");
            let tiers = [
                Tier {
                    tier: "card",
                    device: Some("GPU0".to_owned()),
                    bytes: Some(12),
                    kv: Some(5),
                    experts: None,
                },
                Tier {
                    tier: "host",
                    device: None,
                    bytes: Some(7),
                    kv: None,
                    experts: Some(3),
                },
            ];
            let held = plan_line_with(&report_of(true, true, true), Some(&tiers)).expect("a plan");
            assert_eq!(
                held["tiers"],
                json!([
                    {"tier": "card", "device": "GPU0", "bytes": 12, "kv": 5},
                    {"tier": "host", "bytes": 7, "experts": 3},
                ])
            );
            let _note = super::super::slot_note_tests();
            let before = noted_tiers();
            {
                let _restore = KeepTiers(before.clone());
                note_tiers(&tiers);
                assert_eq!(noted_tiers().as_deref(), Some(&tiers[..]));
            }
            assert_eq!(
                noted_tiers(),
                before,
                "the test leaves the noted tiers as it found them"
            );
        }

        /// Puts the tiers that were noted back when it goes out of scope: the note is
        /// process-wide, and a test that sets it must not leave it for another.
        struct KeepTiers(Option<Vec<Tier>>);

        impl Drop for KeepTiers {
            fn drop(&mut self) {
                *TIERS.lock().unwrap_or_else(PoisonError::into_inner) = self.0.take();
            }
        }

        /// One HTTP/1.0 `GET /health` of the early listener at `addr`: its JSON body.
        fn health(addr: std::net::SocketAddr) -> Value {
            use std::io::Read;
            let mut s = std::net::TcpStream::connect(addr).expect("connect");
            s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .expect("a read timeout");
            write!(s, "GET /health HTTP/1.0\r\nHost: {addr}\r\n\r\n").expect("write");
            let mut raw = String::new();
            s.read_to_string(&mut raw).expect("an answer");
            let (_, body) = raw.split_once("\r\n\r\n").expect("a head");
            serde_json::from_str(body).unwrap_or_else(|e| panic!("{body:?}: {e}"))
        }

        /// `/health` in the load phase says what the loader counted and nothing else: a scripted
        /// loader places a piece at a time, and after each the answer is that count, never
        /// behind it, never past the total, ending at the total on the last step before
        /// `ready`; the step follows the loader's.
        #[test]
        fn health_follows_the_loaders_own_count() {
            use std::sync::mpsc;
            let listener = Listener::early("127.0.0.1:0").expect("bind");
            let addr = listener.local_addr();
            let progress = listener.progress();
            let tally = Tally::new();
            follow_load(progress.clone(), &tally);
            // The download's figures are not the load's: the move to `load` clears them.
            progress.bytes(900, 900);
            progress.phase(serve::listener::Phase::Load);
            // The loader does one thing at a time, each as it is told, and says when it is done.
            let (go, run) = mpsc::channel::<Result<u64, Step>>();
            let (said, heard) = mpsc::channel::<()>();
            let tally = &tally;
            let loader = std::thread::scope(|scope| {
                scope.spawn(move || {
                    tally.expect(300);
                    said.send(()).expect("said");
                    while let Ok(move_) = run.recv() {
                        match move_ {
                            Ok(piece) => tally.placed(piece),
                            Err(step) => tally.step(step),
                        }
                        said.send(()).expect("said");
                    }
                });
                let mut seen = Vec::new();
                let mut read = |heard: &mpsc::Receiver<()>| {
                    heard.recv().expect("the loader said");
                    let v = health(addr);
                    seen.push((
                        v["bytes_done"].as_u64().expect("bytes_done"),
                        v["bytes_total"].as_u64().expect("bytes_total"),
                        v["step"].as_str().map(str::to_owned),
                        v["status"].as_str().map(str::to_owned),
                    ));
                };
                read(&heard);
                for piece in [100, 100, 100] {
                    go.send(Ok(piece)).expect("go");
                    read(&heard);
                }
                for step in [Step::Kv, Step::Graphs] {
                    go.send(Err(step)).expect("go");
                    read(&heard);
                }
                drop(go);
                seen
            });
            let weights = |done| {
                (
                    done,
                    300,
                    Some("weights".to_owned()),
                    Some("loading".to_owned()),
                )
            };
            assert_eq!(
                loader,
                [
                    weights(0),
                    weights(100),
                    weights(200),
                    weights(300),
                    (300, 300, Some("kv".to_owned()), Some("loading".to_owned())),
                    (
                        300,
                        300,
                        Some("graphs".to_owned()),
                        Some("loading".to_owned())
                    ),
                ]
            );
        }

        /// The refusals a seat prints are prefixed by the name its binary runs under.
        #[test]
        fn a_refusal_is_prefixed_by_the_binary_it_runs_under() {
            let ran = |path: &str| program_of(Some(OsString::from(path)));
            assert_eq!(
                ran("/opt/bloomery/bloomery-serve-ds41"),
                "bloomery-serve-ds41"
            );
            assert_eq!(ran("bloomery-serve-qwen38"), "bloomery-serve-qwen38");
            assert_eq!(program_of(None), "bloomery-serve");
        }

        /// A hub refusal's class is told by what `hf::fetch` says of the status it read: a 401 or a
        /// 403 is denied, a 404 is no model, any other curl failure the unnamed refusal.
        #[cfg(feature = "hf")]
        #[test]
        fn a_hub_status_is_denied_or_missing_by_what_fetch_says() {
            let curl = |said: &str| hf::HfError::Curl {
                what: "listing".to_owned(),
                why: format!("exit 22: {said}"),
            };
            assert_eq!(hf_code(&curl(hf::fetch::DENIED_HINT)), Code::Denied);
            assert_eq!(hf_code(&curl(hf::fetch::NOT_THERE_HINT)), Code::NoModel);
            assert_eq!(
                hf_code(&curl("curl: (22) returned error: 500")),
                Code::Refused
            );
        }

        /// The refusal line carries the code's name, the bytes asked, the room they were asked of
        /// and the largest context that holds there, or null for each the refusal does not say.
        /// A plan child's line is what the pick reads the figures of a row from
        /// ([`hf::catalog::read_plan`]).
        #[test]
        fn a_refusal_line_names_its_code_need_room_and_ctx() {
            let said = event::Short {
                need: 7,
                room: 4,
                ctx_fits: Some(2048),
            };
            let v = refusal_json(Code::NoFit, "too big", Some(said));
            assert_eq!(v["schema"], PLAN_SCHEMA);
            assert_eq!(v["refused"]["code"], "no-fit");
            assert_eq!(
                (
                    &v["refused"]["need"],
                    &v["refused"]["room"],
                    &v["refused"]["ctx_fits"]
                ),
                (&json!(7), &json!(4), &json!(2048))
            );
            let bare = refusal_json(Code::Usage, "m", None);
            for key in ["need", "room", "ctx_fits"] {
                assert!(bare["refused"][key].is_null(), "{key}");
            }
            let read = hf::catalog::read_plan(&v.to_string())
                .expect("a plan line")
                .expect_err("a refusal");
            assert_eq!(
                (read.need_bytes, read.room_bytes, read.ctx_fits),
                (Some(7), Some(4), Some(2048))
            );
        }

        /// A set context the machine cannot hold names the largest that it can, in the unit of the
        /// flag `next` offers, beside the bytes it asked and the room it had; a floor the machine
        /// cannot hold names none. Mutant: a `ctx_fits` one step off the planner's largest.
        #[test]
        fn a_context_refusal_names_the_largest_context_that_holds() {
            use model::placement::ctx_ask::Side;
            let short = Short {
                on: Side::Card,
                need: 30,
                room: 20,
            };
            let refusal = |largest_total, largest_slot| -> GateError {
                Box::new(CtxDoesNotFit::new(
                    largest_total,
                    largest_slot,
                    short,
                    "the set context does not fit".to_owned(),
                ))
            };
            let (code, next, named) =
                classify(refusal(Some(8192), Some(4096)).as_ref()).expect("a named refusal");
            assert_eq!(code, Code::NoFit);
            let per_slot = report().per_slot;
            let largest = if per_slot { 4096 } else { 8192 };
            assert_eq!(
                named,
                Some(event::Short {
                    need: 30,
                    room: 20,
                    ctx_fits: Some(largest)
                })
            );
            assert_eq!(next.len(), 1);
            assert_eq!(next[0][1], largest.to_string());
            let (_, next, named) = classify(refusal(None, None).as_ref()).expect("a named refusal");
            assert_eq!(
                named.map(|s| (s.need, s.room, s.ctx_fits)),
                Some((30, 20, None))
            );
            assert!(next.is_empty());
        }

        /// A drafted plan that stands keeps its own context note, which the plain plan's probe
        /// overwrote; a yield keeps the plain plan's.
        #[test]
        fn the_plan_line_names_the_context_the_draft_choice_serves() {
            use crate::generate::{DraftYield, draft_yield};
            use model::arch::hybrid::PlaceError;

            let _note = super::super::slot_note_tests();
            let chosen = |without: usize| {
                super::super::note_ctx(4096, 1, "fitted", 16_384);
                let chosen = draft_yield::<PlaceError, _, _>(
                    true,
                    Ok(4096_usize),
                    |&c| Some(c),
                    || {
                        super::super::note_ctx(without as u64, 1, "fitted", 16_384);
                        Ok((without, without, 7))
                    },
                )
                .expect("a choice");
                let kept = matches!(chosen, DraftYield::Keep(_));
                (kept, report().ctx.as_ref().map(|c| c.slot_ctx))
            };
            assert_eq!(chosen(8191), (true, Some(4096)));
            assert_eq!(chosen(8192), (false, Some(8192)));
        }

        /// A plan refusal named with the reserves beside the plan keeps its class, its cause and
        /// the bytes it asked for: the draft's host experts past the room are no fit asking the
        /// draft's bytes, and the message the plan line and the error event carry names the
        /// reserve and the refusal both.
        #[test]
        fn a_reserve_named_refusal_keeps_its_class_and_cause() {
            let cause = PlacementError::DraftHostRoom { room: 8, draft: 9 };
            let text = cause.to_string();
            let e = crate::beside::refusal(
                crate::beside::Beside {
                    image: Some(7),
                    embedding: None,
                },
                cause,
            );
            let (code, _, short) = classify(e.as_ref()).expect("a named refusal");
            assert_eq!((code, short.map(|s| s.need)), (Code::NoFit, Some(9)));
            let line = refusal_json(code, &e.to_string(), short);
            let message = line["refused"]["message"].as_str().expect("a message");
            assert!(message.contains("image encoder's 7 B"), "{message}");
            assert!(message.contains(&text), "{message}");
        }

        /// A placement refusal a family's error carries keeps its class and the bytes it asked
        /// for: a host room under the NVMe tier floor is no fit, asking the floor, whichever
        /// shared plan, the nodes' plan or the load refused it. Each architecture's own planner
        /// error carries it as its source the same way (`model::arch`'s
        /// `a_family_placement_refusal_is_its_errors_source`).
        #[test]
        fn a_family_placement_refusal_keeps_its_class_and_need() {
            use model::arch::{draft, hybrid, place_hybrid};
            let floor = || PlacementError::HostRoomFloor {
                room: 1,
                floor: 2,
                base: 0,
                layer: 0,
                need: 2,
                arena: None,
            };
            let families: [GateError; 5] = [
                Box::new(hybrid::PlaceError::from(floor())),
                Box::new(place_hybrid::PlaceError::from(floor())),
                Box::new(draft::DraftUsableError::from(floor())),
                Box::new(model::placement::nodes::NodesError::from(floor())),
                Box::new(model::ModelError::Placement(floor())),
            ];
            for e in families {
                let named =
                    classify(e.as_ref()).map(|(code, _, short)| (code, short.map(|s| s.need)));
                assert_eq!(named, Some((Code::NoFit, Some(2))), "{e:?}");
                assert_eq!(e.to_string(), floor().to_string(), "{e:?}");
            }
        }

        /// A host-side refusal names the bytes it asked for: an arena past what the room leaves
        /// over the NVMe tier's floor, an arena under its least, the K/V pages past the room
        /// (`BLOOMERY_KV_HOST`) and a load's host need where each card has memory of its own.
        /// FAIL-first: the pages' refusal is the unnamed class (status 1) with no bytes.
        #[test]
        fn a_host_refusal_names_the_bytes_it_asked() {
            use model::placement::ArenaFloor;
            use model::placement::workstation::{HostNeed, HostRead};
            let least = ArenaFloor::new(8, 1, 0, 3).expect("a floor");
            let need = HostNeed {
                experts: 4,
                tables: 0,
                shadows: 0,
                reserves: 1,
                extra: 0,
                read_ahead: 0,
                arena: 0,
                cards: 0,
                os: 0,
                card_budget: false,
            };
            let host = HostShort {
                need,
                available: 2,
                read: Box::new(HostRead::MemAvailable),
                floor: None,
            };
            let refusals: [(GateError, u64); 4] = [
                (
                    Box::new(PlacementError::NvTierArena {
                        arena: 6,
                        room: 9,
                        floor: 5,
                    }),
                    6,
                ),
                (
                    Box::new(PlacementError::NvTierArenaUnder { arena: 1, least }),
                    least.bytes,
                ),
                (
                    Box::new(PlacementError::KvHostOverHost {
                        lever: bloomery_levers::KvHost::Spill,
                        bytes: 7,
                        headroom: 3,
                    }),
                    7,
                ),
                (Box::new(host), 5),
            ];
            for (e, asked) in refusals {
                let named =
                    classify(e.as_ref()).map(|(code, _, short)| (code, short.map(|s| s.need)));
                assert_eq!(named, Some((Code::NoFit, Some(asked))), "{e}");
            }
        }

        /// What a deferred pick was told: the plan line it was made with, or the refusal it ended
        /// the start with.
        #[derive(Debug, Default, PartialEq)]
        struct Told {
            made: Option<Value>,
            refused: Option<(String, Option<event::Short>)>,
        }

        fn pick_into(told: &std::sync::Arc<Mutex<Told>>) -> PendingPick {
            let (on_made, on_refused) = (told.clone(), told.clone());
            PendingPick {
                made: Box::new(move |line| {
                    on_made.lock().expect("told").made = Some(line.clone());
                    Ok(())
                }),
                refused: Box::new(move |code, short| {
                    on_refused.lock().expect("told").refused = Some((code.to_owned(), short));
                    ExitCode::from(80)
                }),
            }
        }

        /// A slot that holds a pick waiting for the plan, the start at the plan when `planning`.
        fn waiting(told: &std::sync::Arc<Mutex<Told>>, planning: bool) -> Slot {
            Mutex::new(Some(Waiting {
                pick: pick_into(told),
                planning,
            }))
        }

        fn nothing() -> Result<(), GateError> {
            Ok(())
        }

        /// `code` as the status a process ends with, to compare what [`exit_serve`] returned.
        fn ended_as(end: ExitCode, code: Code) -> bool {
            format!("{end:?}") == format!("{:?}", ExitCode::from(code.status()))
        }

        /// The seat's plan says the deferred pick once, with the plan line it made; a start with no
        /// deferred pick (a path, a dry run, a plan child) neither asks for the line nor changes.
        #[test]
        fn a_deferred_pick_is_said_once_with_the_plan_the_seat_made() {
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let slot = waiting(&told, true);
            let line = json!({"schema": PLAN_SCHEMA, "place": "a", "ctx": 4096});
            made_in(&slot, nothing, || Ok(line.clone())).expect("said");
            assert_eq!(told.lock().expect("told").made.as_ref(), Some(&line));
            assert!(take_from(&slot).is_none(), "said once");
            let bare = Mutex::new(None);
            made_in(
                &bare,
                || -> Result<(), GateError> { panic!("no pick stages nothing") },
                || -> Result<Value, String> { panic!("no pick asks no line") },
            )
            .expect("nothing to say");
        }

        /// A seat that makes some of its plan's notes only after its `--plan` run would have ended
        /// ([`plan_made_with`]) makes them before the line is read, and only for a waiting pick:
        /// the line a pick says is the line the plan child printed.
        #[test]
        fn the_notes_a_seat_makes_late_are_made_before_the_plan_line_is_read() {
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let steps = Mutex::new(Vec::new());
            let slot = waiting(&told, true);
            made_in(
                &slot,
                || {
                    steps.lock().expect("steps").push("stage");
                    Ok(())
                },
                || {
                    steps.lock().expect("steps").push("line");
                    Ok(json!({"schema": PLAN_SCHEMA}))
                },
            )
            .expect("said");
            assert_eq!(*steps.lock().expect("steps"), ["stage", "line"]);
            // A refusal of the staging is the plan's: the pick stays for the start's end.
            let slot = waiting(&told, true);
            let refused = made_in(
                &slot,
                || Err(Box::new(Refusal::new(Code::NoFit, "no room")) as GateError),
                || -> Result<Value, String> { panic!("no line after a refused stage") },
            )
            .expect_err("refused");
            assert_eq!(class_of(&refused), Some(Code::NoFit));
            assert!(take_from(&slot).is_some(), "the pick waits for the end");
        }

        /// A seat whose notes make no plan line ends the start as `unsupported`, the class a plan
        /// child's answer-less plan has; the pick stays for that end.
        #[test]
        fn a_plan_with_no_line_is_unsupported_and_leaves_the_pick_for_its_end() {
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let slot = waiting(&told, true);
            let e =
                made_in(&slot, nothing, || Err("no context line".to_owned())).expect_err("no line");
            assert_eq!(class_of(&e), Some(Code::Unsupported));
            assert_eq!(told.lock().expect("told").made, None);
            end_pending(&slot, class_of(&e).expect("class").name(), None).expect("kept");
            assert_eq!(
                told.lock().expect("told").refused,
                Some(("unsupported".to_owned(), None))
            );
        }

        /// A start that ends at the plan ends as the pick's refusal, with the plan's code word and
        /// the bytes it asked, once; with no deferred pick the end is the caller's.
        #[test]
        fn a_start_ending_in_its_plan_ends_in_the_picks_refusal() {
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let slot = waiting(&told, true);
            let short = event::Short {
                need: 5,
                room: 3,
                ctx_fits: Some(1024),
            };
            assert!(end_pending(&slot, "no-fit", Some(short)).is_some());
            assert_eq!(
                told.lock().expect("told").refused,
                Some(("no-fit".to_owned(), Some(short)))
            );
            assert!(end_pending(&slot, "no-fit", Some(short)).is_none(), "once");
        }

        /// A start that ends before it comes to the plan has an end of its own: the pick is dropped
        /// and says nothing, whatever the class of the end.
        #[test]
        fn a_start_ending_before_its_plan_leaves_the_end_to_its_caller() {
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let slot = waiting(&told, false);
            assert!(end_pending(&slot, "network", None).is_none());
            assert_eq!(*told.lock().expect("told"), Told::default());
            assert!(take_from(&slot).is_none(), "dropped");
        }

        /// The tests that hold the process's own pick ([`PENDING`]) take this turn.
        static OWN_PICK: Mutex<()> = Mutex::new(());

        /// A pick waits for the seat's plan from [`defer_pick`] until the plan is made or the start
        /// ends, and says so ([`pick_deferred`]); a start that gives it up ([`drop_pick`]) has none.
        #[test]
        fn a_deferred_pick_is_known_until_it_is_taken() {
            let _turn = OWN_PICK.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(!pick_deferred());
            defer_pick(pick_into(&std::sync::Arc::new(Mutex::new(Told::default()))));
            assert!(pick_deferred());
            assert!(pending().is_some());
            assert!(!pick_deferred());
            defer_pick(pick_into(&std::sync::Arc::new(Mutex::new(Told::default()))));
            drop_pick();
            assert!(!pick_deferred());
        }

        /// A seat's named refusal ([`exit_serve`]) on the way to its plan ends the start as the
        /// pick's refusal, with the class the refusal names.
        #[test]
        fn a_named_refusal_on_the_way_to_the_plan_is_the_picks_refusal() {
            let _turn = OWN_PICK.lock().unwrap_or_else(PoisonError::into_inner);
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            defer_pick(pick_into(&told));
            plan_begins();
            let refusal: GateError = Box::new(Refusal::new(Code::Usage, "ctx past the limit"));
            let _ = exit_serve("bloomery-serve", Err(refusal), Code::Refused, |_| {
                Vec::new()
            });
            assert_eq!(
                told.lock().expect("told").refused,
                Some(("usage".to_owned(), None))
            );
            assert!(pending().is_none(), "the pick was taken");
        }

        /// An error that is not the plan's keeps its own class, exit and message while a pick
        /// waits: the fetch of a file beside the one picked fails on the network, a file is
        /// unreadable, an argument the start checks before the plan is refused. None of them is
        /// the pick's refusal, so none is turned into one (`no-fit`, the class most of a plan's
        /// refusals end in).
        #[test]
        fn an_error_before_the_plan_keeps_its_own_class() {
            let _turn = OWN_PICK.lock().unwrap_or_else(PoisonError::into_inner);
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            let unreadable: GateError =
                Box::new(io::Error::new(io::ErrorKind::PermissionDenied, "denied"));
            let usage: GateError = Box::new(Refusal::new(Code::Usage, "--parallel 0"));
            let network = || -> GateError {
                #[cfg(feature = "hf")]
                {
                    Box::new(hf::HfError::Network {
                        what: "https://hub/x".to_owned(),
                        why: "unreachable".to_owned(),
                    })
                }
                #[cfg(not(feature = "hf"))]
                {
                    Box::new(Refusal::new(Code::Network, "unreachable"))
                }
            };
            for (e, class) in [
                (network(), Code::Network),
                (unreadable, Code::Refused),
                (usage, Code::Usage),
            ] {
                defer_pick(pick_into(&told));
                let end = exit_serve("bloomery-serve", Err(e), Code::Refused, |_| Vec::new());
                assert!(ended_as(end, class), "the class {class}");
                assert_eq!(*told.lock().expect("told"), Told::default(), "{class}");
                assert!(!pick_deferred(), "the pick is dropped by the end: {class}");
            }
        }

        /// The engine ending the run ([`ended`]) on the way to the plan ends the start as the
        /// pick's `probe` refusal, the one a plan child that gave no plan line has.
        #[test]
        fn the_engine_ending_on_the_way_to_the_plan_is_the_picks_probe_refusal() {
            let _turn = OWN_PICK.lock().unwrap_or_else(PoisonError::into_inner);
            let told = std::sync::Arc::new(Mutex::new(Told::default()));
            defer_pick(pick_into(&told));
            plan_begins();
            let failure = EngineFailure {
                engine: "e".to_owned(),
                error: "gone".to_owned(),
            };
            let _ = ended("bloomery-serve", Ok(ServeError::Engine(failure)));
            assert_eq!(
                told.lock().expect("told").refused,
                Some(("probe".to_owned(), None))
            );
            assert!(pending().is_none(), "the pick was taken");
        }

        /// A seat whose server is about to be made with the pick still waiting made no plan: a
        /// named `unsupported` error, not a start with no `pick` event; with no pick nothing.
        #[test]
        fn a_server_made_with_a_pick_waiting_is_a_named_error() {
            let _turn = OWN_PICK.lock().unwrap_or_else(PoisonError::into_inner);
            plan_was_made().expect("no pick, nothing waits");
            defer_pick(pick_into(&std::sync::Arc::new(Mutex::new(Told::default()))));
            plan_begins();
            let e = plan_was_made().expect_err("the seat made no plan");
            assert_eq!(class_of(&e), Some(Code::Unsupported));
            assert!(e.to_string().contains("start::plan_made"), "{e}");
            assert!(!pick_deferred(), "the pick is dropped with the error");
        }

        /// The text of the function that holds a seat's first `plan_made`, up to it and without
        /// its `plan_only` blocks.
        fn before_plan_made(text: &str) -> Option<String> {
            let at = text.find("start::plan_made")?;
            let mut from = 0;
            let mut line_at = 0;
            for line in text[..at].split_inclusive('\n') {
                let item = line.trim_start();
                let item = item.strip_prefix("pub").map_or(item, |rest| {
                    let rest = rest.trim_start();
                    // (`pub(crate)`, `pub(super)`: the visibility's own parentheses.)
                    rest.strip_prefix('(')
                        .and_then(|inner| inner.split_once(')'))
                        .map_or(rest, |(_, after)| after.trim_start())
                });
                if item.starts_with("fn ") || item.starts_with("async fn ") {
                    from = line_at;
                }
                line_at += line.len();
            }
            let mut before = text[from..at].to_owned();
            // A `--plan` run's own block makes notes the real run makes at its own place, which is
            // what a deferred pick would miss.
            while let Some(open) = before.find("if a.plan_only {") {
                let mut depth = 0usize;
                let mut end = open;
                for (i, c) in before[open..].char_indices() {
                    match c {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = open + i + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                before.replace_range(open..end, "");
            }
            Some(before)
        }

        /// Every seat that ends a `--plan` run where its plan is printed makes the plan of a
        /// deferred pick right after (a seat that did not would start with no `pick` event), and
        /// the notes that plan line reads are made before it, in the same function and outside the
        /// `--plan` branch: the need is staged by `need::print`/`need::staged`/`note_need` ahead of
        /// it, or by the closure of `plan_made_with`. A seat that staged its need only inside its
        /// `--plan` branch, or in a function the plan's end does not pass, would say a pick with no
        /// host bytes and no paged bytes where its plan child said both.
        #[test]
        fn every_seat_that_ends_a_plan_run_makes_the_plan_of_a_deferred_pick() {
            let seats =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/shared/serve_seats");
            let mut ends = 0;
            for entry in std::fs::read_dir(&seats).expect("the seats' folder") {
                let path = entry.expect("a seat file").path();
                if path.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).expect("a seat's source");
                let (exits, made) = (
                    text.matches("start::plan_exit()").count(),
                    text.matches("start::plan_made()?").count()
                        + text.matches("start::plan_made_with(").count(),
                );
                assert_eq!(exits, made, "{}", path.display());
                ends += exits;
                if made == 0 {
                    continue;
                }
                let before = before_plan_made(&text).expect("the plan's end");
                // (`print_plan(` is the V4.1 seat's own, which prints the need with the plan.)
                let stages = ["need::print(", "need::staged(", "note_need(", "print_plan("]
                    .iter()
                    .any(|call| before.contains(call))
                    || text.contains("start::plan_made_with(");
                assert!(
                    stages,
                    "{}: no need is staged before the plan is made outside the --plan branch",
                    path.display()
                );
            }
            assert!(ends >= 9, "the seats' plan ends were not found: {ends}");
        }

        /// A seat that binds another address than the start bound is refused by name, and the
        /// listener that was bound is the one handed over, holding a `POST /shutdown` to the start's
        /// keys. Mutant: `take_shutdown` left out of `bind_early` (503).
        #[test]
        fn the_early_listener_goes_to_the_seat_that_binds_its_address() {
            assert!(take_early("127.0.0.1", 1).expect("none bound").is_none());
            bind_early("127.0.0.1", 0, serve::flag::ApiKeys::default()).expect("bind");
            let Err(e) = take_early("127.0.0.1", 9) else {
                panic!("another port is refused");
            };
            assert!(e.to_string().contains("127.0.0.1:0"), "{e}");
            let mut keys = serve::flag::ApiKeys::default();
            keys.add("--api-key", "sk-one").expect("a key");
            bind_early("127.0.0.1", 0, keys).expect("bind");
            let l = take_early("127.0.0.1", 0).expect("same").expect("bound");
            assert_ne!(l.local_addr().port(), 0, "the real port");
            let mut asked = std::net::TcpStream::connect(l.local_addr()).expect("connect");
            asked
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .expect("a read timeout");
            std::io::Write::write_all(
                &mut asked,
                b"POST /shutdown HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
            )
            .expect("write");
            let answer = std::io::read_to_string(&mut asked).expect("an answer");
            assert!(answer.contains(" 401 "), "{answer}");
            assert!(take_early("127.0.0.1", 0).expect("taken").is_none());
        }
    }
}

/// Serializes the tests that write or read the [`note_slot_ctx`] note, which is process-wide.
#[cfg(test)]
pub(crate) fn slot_note_tests() -> MutexGuard<'static, ()> {
    static TESTS: Mutex<()> = Mutex::new(());
    TESTS.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod stage_tests {
    use super::stages_line;
    use std::time::{Duration, Instant};

    /// A start's stages take all of its time: each runs to where the next begins and the last to the
    /// bind, one named twice is summed where it first stood, and the sum is the total. A start that
    /// named none says nothing. Mutant: the last stage left out (`ends` without `end`), whose seconds
    /// then have no name.
    #[test]
    fn every_second_of_a_start_has_a_name() {
        let t = Instant::now();
        let at = |ms: u64| t + Duration::from_millis(ms);
        let stages = [
            ("read", at(0)),
            ("plan", at(500)),
            ("lane", at(1500)),
            ("plan", at(1750)),
            ("open", at(2000)),
        ];
        assert_eq!(
            stages_line(&stages, at(12_000)).as_deref(),
            Some("start stages total_s=12.00 read_s=0.50 plan_s=1.25 lane_s=0.25 open_s=10.00")
        );
        assert_eq!(stages_line(&[], at(1)), None);
    }
}
