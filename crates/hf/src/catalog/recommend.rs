//! `bloomery.recommend/2`: what both seats say beyond the pick, with one owner here.
//!
//! Memory and disk are two verdicts. The memory verdict is the plan's: the pick is judged by the
//! room now, and the machine's pick by the room the machine has with nothing else holding it (a
//! Mac's working-set ceiling; each card's total memory and the host's total RAM). Each says
//! `need`, `room` and `short`, three figures that are each a count or `null` on their own and are
//! never computed to agree: `need` is what the plan takes in all, `room` the one reading the
//! judge compared with (none where the plan spans several memories), and `short` how far the
//! variant is from starting now (0 when it starts now). A variant that holds the machine and not
//! the room now is rejected as `plan:no-fit-now`, and `plan:no-fit` means it does not hold even
//! the empty machine.
//!
//! The disk verdict is the models volume's ([`disk_short`]): the bytes it lacks for what a pick
//! still has to write, `disk_short` on the pick and on the machine's pick. It never changes the
//! memory verdict, and a start takes what can start ([`prefer_disk`]): a better variant the
//! volume cannot take gives way to one it can, and says so in `rejected`; where none fits the
//! volume the pick is the best by memory, shown with no `start`, and a start refuses it
//! ([`disk_refusal`]).
//!
//! What both seats compute is here: the schema and the two words, the figures ([`Judged`]), the
//! rejection word ([`plan_word`]), the document and its JSON entry ([`document`], [`entry`],
//! [`with_verdicts`], [`machine_fields`]), the disk rule of a dry run and a start
//! ([`dry_run_start`], [`disk_refusal`]), the lines a person reads ([`model_text`]) and the
//! invariants a document keeps ([`check_entry`]). The CUDA seat's decision is [`decide`]; the
//! Mac's, with its one pool and no tiers, is its own pick (`crates/metal/src/agent/pick.rs`) over
//! the same words.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::{
    Avail, CatalogRef, Machine, Outcome, Picked, Plan, Reason, Refusal, Row, Tier, pick,
    plan_fields, rank,
};

/// The schema `--recommend --json` names.
pub const SCHEMA: &str = "bloomery.recommend/2";

/// The plan refusal word for a variant that does not fit even the empty machine.
pub const NO_FIT: &str = "no-fit";

/// The plan refusal word for a variant that fits the machine and not the room now.
pub const NO_FIT_NOW: &str = "no-fit-now";

/// The figures a pick says of its plan: each a count or `None` on its own, and none computed to
/// make the others agree. A machine with several memories (a CUDA seat's cards and host) has no
/// one room for a plan that spans them, so `need` less `room` is not `short` there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Judged {
    /// The bytes the plan takes in all (weights, context and what the plan reserves), where the
    /// plan stated them.
    pub need: Option<u64>,
    /// The reading the judge compared with, where it compared one number with one room.
    pub room: Option<u64>,
    /// How far the variant is from starting now: 0 where it starts now, the refusing memory's
    /// shortage where the start refuses for memory, `None` where the refusal stated no bytes.
    pub short: Option<u64>,
}

impl Judged {
    /// A plan the judge compared with one room, the Mac's unified memory: `short` is what `need`
    /// is past `room`.
    #[must_use]
    pub fn against(need: u64, room: u64) -> Judged {
        Judged {
            need: Some(need),
            room: Some(room),
            short: Some(need.saturating_sub(room)),
        }
    }

    /// A plan that starts now where the seat names no one room (a CUDA seat's plan spans its
    /// cards and the host): `need` as the plan stated it, no `room`, and `short` 0.
    #[must_use]
    pub fn starts_now(need: Option<u64>) -> Judged {
        Judged {
            need,
            room: None,
            short: Some(0),
        }
    }

    /// A plan that does not start now, refused in the room now for `refused_need` bytes of the
    /// memory that was short, of which `room` was there: `short` is that memory's shortage, the
    /// one a start's refusal states, and `None` where the refusal stated no bytes. `need` is the
    /// plan's own.
    #[must_use]
    pub fn refused(need: Option<u64>, refused_need: Option<u64>, room: Option<u64>) -> Judged {
        Judged {
            need,
            room,
            short: refused_need
                .zip(room)
                .map(|(refused, room)| refused.saturating_sub(room)),
        }
    }
}

/// What a plan said of a variant on the empty machine, for its rejection word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnMachine<'a> {
    /// The plan holds there.
    Holds,
    /// The plan refuses there, with this code.
    Refused(&'a str),
}

/// The word of a variant the plan refused in the room now with `now`, read against what it said of
/// the empty machine: a lack of room that the empty machine does not have is [`NO_FIT_NOW`]; every
/// other refusal (a header that cannot be read, a shape the seat does not run, a flag it refuses)
/// does not depend on the room and keeps its word, as does a lack of room the machine has too.
#[must_use]
pub fn plan_word(now: &str, machine: OnMachine<'_>) -> String {
    if now != NO_FIT {
        return now.to_owned();
    }
    match machine {
        OnMachine::Holds => NO_FIT_NOW.to_owned(),
        OnMachine::Refused(code) => code.to_owned(),
    }
}

/// `fields` of a pick or a machine pick with its verdicts last: `need`, `room` and `short` of
/// the memory verdict, each `null` where the plan or its refusal stated none, and `disk_short`,
/// `null` where the models volume takes what is to be written or the file is already there.
#[must_use]
pub fn with_verdicts(
    mut fields: Map<String, Value>,
    judged: Judged,
    disk_short: Option<u64>,
) -> Map<String, Value> {
    fields.insert("need".to_owned(), json!(judged.need));
    fields.insert("room".to_owned(), json!(judged.room));
    fields.insert("short".to_owned(), json!(judged.short));
    fields.insert("disk_short".to_owned(), json!(disk_short));
    fields
}

/// The bytes the models volume lacks when it has `free` bytes and a fetch of `download_bytes`
/// has `held` of them on the volume already ([`crate::fetch::held_bytes`]): the fetch writes the
/// rest. `None` where the volume holds that, and so where nothing is left to write.
#[must_use]
pub fn disk_short(download_bytes: u64, held: u64, free: u64) -> Option<u64> {
    download_bytes
        .saturating_sub(held)
        .checked_sub(free)
        .filter(|short| *short > 0)
}

/// The position among `disks` (each candidate's [`disk_short`], best first by the seat's own
/// order) that a start takes: the first the volume can take, else the first. The candidates before
/// it are the better ones the volume cannot take, which are left out for the disk; with no
/// candidate the volume can take, none is left out and the best by memory is the pick, which a
/// start refuses. `None` for no candidate.
#[must_use]
pub fn prefer_disk(disks: &[Option<u64>]) -> Option<usize> {
    (!disks.is_empty()).then(|| disks.iter().position(Option::is_none).unwrap_or(0))
}

/// The `disk` object of the document: the models volume and the bytes free on it. The volume is
/// the models directory a start fills; one that does not exist yet is the directory that will be
/// made, whose free bytes are its nearest existing ancestor's.
#[must_use]
pub fn disk(volume: &Path, free: u64) -> Value {
    json!({"free": free, "volume": volume.display().to_string()})
}

/// The document `--recommend --json` and `--dry-run --json` print: the `machine` object, the
/// `disk` object, each model's entry in the catalog's order, and `start` (the argument list a dry
/// run's start would run) when there is one.
#[must_use]
pub fn document(
    machine: Value,
    disk: Value,
    entries: &[Value],
    start: Option<Vec<String>>,
) -> Value {
    let mut doc = json!({
        "schema": SCHEMA,
        "machine": machine,
        "disk": disk,
        "models": entries,
    });
    if let Some(argv) = start {
        doc["start"] = json!(argv);
    }
    doc
}

/// The `start` of a dry run's document: the arguments of the start (`argv`), only for a pick the
/// models volume can take. A pick it cannot take is shown without one, and a dry run ends
/// [`disk_refusal`] as the start would.
#[must_use]
pub fn dry_run_start(
    disk_short: Option<u64>,
    argv: impl FnOnce() -> Vec<String>,
) -> Option<Vec<String>> {
    disk_short.is_none().then(argv)
}

/// What a start says when the pick `variant` of `target` is one the models volume `volume` cannot
/// take: `short` is the bytes it lacks and `free` the bytes it has, so the fetch has `free +
/// short` left to write. `None` where the volume takes it. A dry run ends in the same words as
/// the start does, exit 82 (`disk-short`); no flag moves the models directory, so the refusal
/// offers no argument list and says the bytes to free and the volume.
#[must_use]
pub fn disk_refusal(
    target: &str,
    variant: &str,
    disk_short: Option<u64>,
    free: u64,
    volume: &Path,
) -> Option<String> {
    let short = disk_short?;
    Some(format!(
        "{target}: {variant} has {} bytes left to write; the models volume {} has {free} bytes \
         free, {short} bytes short. Free {short} bytes there, or set BLOOMERY_CACHE to a larger \
         drive",
        free.saturating_add(short),
        volume.display(),
    ))
}

/// One variant left out of an entry: its one word, and for `disk-short` the bytes the volume
/// lacks for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejection<'a> {
    pub variant: &'a str,
    pub why: String,
    pub disk_short: Option<u64>,
}

/// One model's entry of the document: its name and seat, the pick, the machine's pick and every
/// other candidate with its one word (a `disk-short` one says its `disk_short` bytes beside).
#[must_use]
pub fn entry(
    name: &str,
    seat: &str,
    pick: Option<Map<String, Value>>,
    machine_pick: Option<Map<String, Value>>,
    rejected: &[Rejection<'_>],
) -> Value {
    json!({
        "name": name,
        "seat": seat,
        "pick": pick.map(Value::Object),
        "machine_pick": machine_pick.map(Value::Object),
        "rejected": rejected
            .iter()
            .map(|r| {
                let mut one = Map::new();
                one.insert("variant".to_owned(), json!(r.variant));
                one.insert("why".to_owned(), json!(r.why));
                if let Some(short) = r.disk_short {
                    one.insert("disk_short".to_owned(), json!(short));
                }
                Value::Object(one)
            })
            .collect::<Vec<_>>(),
    })
}

/// The row that holds the machine, as the keys of the contract's `machine_pick` object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachinePicked {
    pub row: &'static Row,
    /// The plan on the machine with nothing else holding the room.
    pub plan: Plan,
    /// Bytes still to fetch; 0 when the cache holds a verified set.
    pub download_bytes: u64,
    /// The plan's figures against the room now, each `None` where the plan or its refusal in the
    /// room now stated none, which the entry says as `null`, never as a guessed figure.
    pub judged: Judged,
    /// The bytes the models volume lacks for what is left to write ([`disk_short`]).
    pub disk_short: Option<u64>,
}

/// `machine_pick` as the keys of the contract's object.
#[must_use]
pub fn machine_fields(machine: &MachinePicked) -> Map<String, Value> {
    with_verdicts(
        plan_fields(machine.row, &machine.plan, machine.download_bytes),
        machine.judged,
        machine.disk_short,
    )
}

/// One model's lines for a person: the pick (or that nothing fits now), what fits the machine and
/// not the room now with the bytes it is short, then each rejected variant with its word. A file
/// the models volume cannot take says the bytes it lacks. Built from the entry the document holds,
/// so the text and the JSON say one thing.
#[must_use]
pub fn model_text(entry: &Value) -> String {
    let name = entry["name"].as_str().unwrap_or_default();
    let (pick, machine) = (&entry["pick"], &entry["machine_pick"]);
    let said = |v: &Value, key: &str| v[key].as_str().unwrap_or_default().to_owned();
    let disk = |v: &Value| match v["disk_short"].as_u64() {
        Some(short) => format!(", the models volume is {short} bytes short for the download"),
        None => String::new(),
    };
    let mut text = if !pick.is_null() {
        format!(
            "{name}: {} ({}), place {}, ctx {}, {} bytes to download{}",
            said(pick, "variant"),
            said(pick, "source"),
            said(pick, "place"),
            pick["ctx"],
            pick["download"],
            disk(pick),
        )
    } else if machine.is_null() {
        format!("{name}: nothing fits")
    } else {
        format!("{name}: nothing fits now")
    };
    // The machine's pick is told where it is not the variant that runs now: the same variant says
    // nothing more, and a `short` of 0 is a variant that starts now.
    let beyond = !machine.is_null()
        && !(pick["variant"] == machine["variant"] && !pick.is_null())
        && machine["short"].as_u64() != Some(0);
    if beyond {
        let need = machine["need"].as_u64().map_or_else(
            || "an unknown number of bytes".to_owned(),
            |n| format!("{n} bytes"),
        );
        let short = machine["short"].as_u64().map_or_else(
            || "short of the room now by an unknown number of bytes".to_owned(),
            |s| format!("{s} bytes short of the room now"),
        );
        text.push_str(&format!(
            "\n  fits this machine, not now: {} ({}), place {}, ctx {}, needs {need}, {short}{}",
            said(machine, "variant"),
            said(machine, "source"),
            said(machine, "place"),
            machine["ctx"],
            disk(machine),
        ));
    }
    for rejected in entry["rejected"].as_array().into_iter().flatten() {
        text.push_str(&format!(
            "\n  {}: {}{}",
            rejected["variant"].as_str().unwrap_or_default(),
            rejected["why"].as_str().unwrap_or_default(),
            disk(rejected),
        ));
    }
    text
}

/// The bytes of `key` in `pick` (a `pick` or a `machine_pick`): `None` where it is `null`; a key
/// that is absent, or neither bytes nor `null`, is an error naming it.
fn byte_field(name: &str, which: &str, pick: &Value, key: &str) -> Result<Option<u64>, String> {
    match pick.get(key) {
        Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{name}: the {which}'s {key} is neither bytes nor null")),
        None => Err(format!("{name}: the {which} has no {key}")),
    }
}

/// What a pick keeps of its figures: `need`, `room` and `short` are each a count or `null` on
/// their own (a figure that was not stated is never 0, and none is made to agree with the others),
/// `disk_short` is `null` or a positive count, and `null` for a cached file. The pick's `short`
/// is returned.
fn check_figures(name: &str, which: &str, pick: &Value) -> Result<Option<u64>, String> {
    byte_field(name, which, pick, "need")?;
    byte_field(name, which, pick, "room")?;
    let short = byte_field(name, which, pick, "short")?;
    let disk = byte_field(name, which, pick, "disk_short")?;
    if disk == Some(0) {
        return Err(format!("{name}: the {which}'s disk_short is 0, not null"));
    }
    if disk.is_some() && pick["cached"] == true {
        return Err(format!("{name}: the {which} is cached and lacks disk"));
    }
    Ok(short)
}

/// What a document's entry keeps, checked on the document itself: `order` is the model's variants
/// best first. A pick implies a machine pick that is the same variant or a better one; every
/// figure is a count or `null` and the pick of the room now starts now, so its `short` is 0; a
/// `short` of 0 is a variant that starts now, so only a model with a pick says it; the same
/// variant says the same `disk_short` in both picks; a variant left out for the disk
/// (`disk-short`) says the bytes the volume lacks for it, and no other word does.
///
/// # Errors
/// The first thing the entry breaks, in words.
pub fn check_entry(entry: &Value, order: &[&str]) -> Result<(), String> {
    let name = entry["name"].as_str().unwrap_or_default();
    let place = |v: &Value| {
        let variant = v["variant"].as_str().unwrap_or_default();
        order
            .iter()
            .position(|o| *o == variant)
            .ok_or_else(|| format!("{name}: {variant} is no variant of the model"))
    };
    let (pick, machine) = (&entry["pick"], &entry["machine_pick"]);
    if !pick.is_null() {
        if machine.is_null() {
            return Err(format!("{name}: a pick and no machine pick"));
        }
        let (held, best) = (place(pick)?, place(machine)?);
        if best > held {
            return Err(format!(
                "{name}: the machine pick {} is a smaller model than the pick {}",
                machine["variant"], pick["variant"]
            ));
        }
        if let short @ (None | Some(1..)) = check_figures(name, "pick", pick)? {
            return Err(format!(
                "{name}: the pick's short is {short:?}, and a pick starts now with a short of 0"
            ));
        }
        if best == held && pick["disk_short"] != machine["disk_short"] {
            return Err(format!(
                "{name}: one variant, two disk_short: {} and {}",
                pick["disk_short"], machine["disk_short"]
            ));
        }
    }
    if !machine.is_null() {
        place(machine)?;
        if check_figures(name, "machine pick", machine)? == Some(0) && pick.is_null() {
            return Err(format!(
                "{name}: a machine pick that starts now and no pick"
            ));
        }
    }
    for rejected in entry["rejected"].as_array().into_iter().flatten() {
        let (why, bytes) = (rejected["why"].as_str(), rejected.get("disk_short"));
        match (why == Some("disk-short"), bytes) {
            (true, Some(bytes)) if bytes.as_u64().is_some_and(|b| b > 0) => {}
            (true, _) => {
                return Err(format!(
                    "{name}: {} is left out as disk-short with no count of bytes",
                    rejected["variant"]
                ));
            }
            (false, Some(_)) => {
                return Err(format!(
                    "{name}: {} says disk_short and its word is not disk-short",
                    rejected["variant"]
                ));
            }
            (false, None) => {}
        }
    }
    Ok(())
}

/// The key a plan is ranked by on `machine`: the fastest tier first, then the catalog's rank (the
/// format order, then the larger file).
fn key(row: &Row, plan: &Plan, machine: &Machine) -> (Tier, usize, Reverse<u64>) {
    (
        plan.tier(),
        rank(machine.class, row),
        Reverse(row.bytes.unwrap_or(0)),
    )
}

/// The pick of `target` in the room now (`now`) and on the machine with nothing else holding the
/// room (`empty`): [`pick`] twice, the second over the room the machine has, and the one word of
/// each row refused in the room now read against the second. The second asks only the rows ranked
/// at or above the pick, so the machine's pick is never a smaller model than the pick: a smaller
/// file that would run at a faster place on the empty machine does not replace the file that
/// holds now.
///
/// A row that holds now at the cards' tier is not planned again: no room can make it faster, so
/// its plan on the machine is the plan now; nor is a row the seat refused for a reason that is no
/// lack of room (`unsupported`, a header that could not be read). Every row refused for lack of room now is asked of the
/// empty machine, so `plan:no-fit` is never said of a row that was not. The machine's pick is the
/// same variant as the pick or a better-ranked one; a plan that breaks that (the room made a slower
/// place of a row that was faster in less) falls back to the pick, which holds the machine too.
pub fn decide(
    target: &CatalogRef,
    machine: &Machine,
    avail: &mut dyn FnMut(&'static Row) -> Avail,
    now: &mut dyn FnMut(&'static Row) -> Result<Plan, Refusal>,
    empty: &mut dyn FnMut(&'static Row) -> Result<Plan, Refusal>,
) -> Outcome {
    let mut asked_now: BTreeMap<&'static str, Result<Plan, Refusal>> = BTreeMap::new();
    let mut outcome = {
        let mut probe = |row: &'static Row| {
            let answer = now(row);
            asked_now.insert(row.variant, answer.clone());
            answer
        };
        pick(target, machine, &mut *avail, &mut probe)
    };
    let mut asked_empty: BTreeMap<&'static str, Result<Plan, Refusal>> = BTreeMap::new();
    // The rows in the order `pick` asks them, and the place of the pick in it.
    let mut order: Vec<&'static Row> = target
        .model
        .rows
        .iter()
        .filter(|row| target.variant.is_none_or(|variant| row.variant == variant))
        .collect();
    order.sort_by_key(|row| (rank(machine.class, row), Reverse(row.bytes.unwrap_or(0))));
    let held_at = outcome
        .picked
        .as_ref()
        .and_then(|p| order.iter().position(|row| row.variant == p.row.variant));
    let winner = {
        let mut ranked = |row: &'static Row| {
            let below = held_at
                .zip(order.iter().position(|r| r.variant == row.variant))
                .is_some_and(|(held, at)| at > held);
            if below { Avail::NotInRepo } else { avail(row) }
        };
        let mut probe = |row: &'static Row| -> Result<Plan, Refusal> {
            match asked_now.get(row.variant) {
                // No room makes it faster than the cards' tier, and no room changes a refusal that
                // is not a lack of room (`unsupported`, a header that cannot be read).
                Some(Ok(plan)) if plan.tier() == Tier::Cards => return Ok(plan.clone()),
                Some(Err(refusal)) if refusal.code != NO_FIT => return Err(refusal.clone()),
                _ => {}
            }
            asked_empty
                .entry(row.variant)
                .or_insert_with(|| empty(row))
                .clone()
        };
        pick(target, machine, &mut ranked, &mut probe).picked
    };
    for rejected in &mut outcome.rejected {
        let Reason::Plan {
            code,
            need_bytes,
            room_bytes,
            ctx_fits,
        } = &rejected.why
        else {
            continue;
        };
        if code != NO_FIT {
            continue;
        }
        let row = rejected.row;
        let verdict = asked_empty.entry(row.variant).or_insert_with(|| empty(row));
        let word = plan_word(
            code,
            match verdict {
                Ok(_) => OnMachine::Holds,
                Err(refusal) => OnMachine::Refused(&refusal.code),
            },
        );
        rejected.why = Reason::Plan {
            code: word,
            need_bytes: *need_bytes,
            room_bytes: *room_bytes,
            ctx_fits: *ctx_fits,
        };
    }
    let from_pick = |p: &Picked| MachinePicked {
        row: p.row,
        plan: p.plan.clone(),
        download_bytes: p.download_bytes,
        judged: Judged::starts_now(p.plan.need_bytes),
        disk_short: p.disk_short,
    };
    outcome.machine_picked = match (&outcome.picked, winner) {
        (Some(held), Some(best))
            if key(best.row, &best.plan, machine) > key(held.row, &held.plan, machine) =>
        {
            Some(from_pick(held))
        }
        (_, Some(best)) => {
            // What the room now said of the row: it holds (it starts now), or it refused, and the
            // memory it was short in is that refusal's, with the room it had.
            let judged = match asked_now
                .entry(best.row.variant)
                .or_insert_with(|| now(best.row))
            {
                Ok(_) => Judged::starts_now(best.plan.need_bytes),
                Err(refusal) => {
                    Judged::refused(best.plan.need_bytes, refusal.need_bytes, refusal.room_bytes)
                }
            };
            Some(MachinePicked {
                row: best.row,
                judged,
                disk_short: best.disk_short,
                plan: best.plan,
                download_bytes: best.download_bytes,
            })
        }
        (Some(held), None) => Some(from_pick(held)),
        (None, None) => None,
    };
    outcome
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeSet;

    use bloomery_placement::placement::devices::CardClass;

    use super::super::{Fit, find, models};
    use super::*;

    const GIB: u64 = 1 << 30;

    /// What a machine has: the memory of its cards (free now and total) and the host's.
    #[derive(Clone, Copy)]
    struct Memory {
        card_free: u64,
        card_total: u64,
        host_free: u64,
        host_total: u64,
    }

    impl Memory {
        fn empty(self) -> Memory {
            Memory {
                card_free: self.card_total,
                host_free: self.host_total,
                ..self
            }
        }
    }

    /// The plan of `row` (its weights, 10 GiB where the catalog states no size, and 1 GiB of
    /// context and scratch beside them: the fixture's own figures) in `room`: the cards hold it
    /// whole, else the host holds the rest, else the plan is `no-fit` naming what it asked and the
    /// room it had.
    fn plan_in(row: &Row, room: Memory) -> Result<Plan, Refusal> {
        let need = row.bytes.unwrap_or(10 * GIB) + GIB;
        let ask = |host: u64| -> Result<Plan, Refusal> {
            Ok(Plan {
                place: "a".to_owned(),
                ctx: 4096,
                slots: 1,
                host_bytes: host,
                paged_bytes: 0,
                tiers: None,
                fit: Fit::Planned,
                need_bytes: Some(need),
            })
        };
        if need <= room.card_free {
            ask(0)
        } else if need <= room.card_free + room.host_free {
            ask(need - room.card_free)
        } else {
            Err(Refusal {
                code: NO_FIT.to_owned(),
                need_bytes: Some(need),
                room_bytes: Some(room.card_free + room.host_free),
                ctx_fits: None,
            })
        }
    }

    /// The pick of `name` on `memory`, the plans asked in the room now and on the empty machine,
    /// and how many of each were asked. Every row is in the cache whole.
    fn run(name: &str, memory: Memory) -> (Outcome, (usize, usize)) {
        run_on(name, memory, 1 << 50, 0)
    }

    /// [`run`] on a volume with `cache_free` bytes free where every row has `download` bytes
    /// still to fetch.
    fn run_on(
        name: &str,
        memory: Memory,
        cache_free: u64,
        download: u64,
    ) -> (Outcome, (usize, usize)) {
        run_with(name, memory, cache_free, &|_| Avail::Present {
            download_bytes: download,
            held: 0,
        })
    }

    /// [`run`] on a volume with `cache_free` bytes free, each row's listing and cache as `avail`
    /// says.
    fn run_with(
        name: &str,
        memory: Memory,
        cache_free: u64,
        avail: &dyn Fn(&'static Row) -> Avail,
    ) -> (Outcome, (usize, usize)) {
        let target = CatalogRef::parse(name).expect("a catalog model");
        let machine = Machine {
            class: CardClass::Ampere,
            card_bytes: memory.card_total,
            cache_free_bytes: cache_free,
        };
        let (now, empty) = (Cell::new(0), Cell::new(0));
        let outcome = decide(
            &target,
            &machine,
            &mut |row| avail(row),
            &mut |row| {
                now.set(now.get() + 1);
                plan_in(row, memory)
            },
            &mut |row| {
                empty.set(empty.get() + 1);
                plan_in(row, memory.empty())
            },
        );
        (outcome, (now.get(), empty.get()))
    }

    /// The words of the rows the plan refused.
    fn planned_words(outcome: &Outcome) -> Vec<String> {
        outcome
            .rejected
            .iter()
            .map(|r| r.why.to_string())
            .filter(|w| w.starts_with("plan:"))
            .collect()
    }

    fn rejected(outcome: &Outcome) -> Vec<String> {
        outcome
            .rejected
            .iter()
            .map(|r| format!("{}: {}", r.row.variant, r.why))
            .collect()
    }

    /// A 32 GiB card whose tenant holds all but 4 GiB of it (free much less than total), and a
    /// host with room to spare: a model that fits the whole card and not the 4 GiB left is the
    /// machine's pick at the cards' tier, with the bytes short of the card's room now, while the
    /// pick is the same file held on the host, slower. A model too large for card and host both
    /// is `plan:no-fit` and has no machine pick. Mutant: the machine's room read as the room now.
    #[test]
    fn a_tenant_on_the_card_splits_the_pick_from_the_machines_pick() {
        let tenant = Memory {
            card_free: 4 * GIB,
            card_total: 32 * GIB,
            host_free: 200 * GIB,
            host_total: 250 * GIB,
        };
        let (outcome, _) = run("qwen3-30b-a3b-instruct-2507", tenant);
        let held = outcome.picked.as_ref().expect("held on the host now");
        assert_eq!(held.plan.tier(), Tier::Host);
        let machine = outcome.machine_picked.as_ref().expect("fits the machine");
        assert_eq!(machine.plan.tier(), Tier::Cards, "{machine:?}");
        assert_eq!(machine.row.variant, held.row.variant);
        let need = machine.plan.need_bytes.expect("a need");
        // The row holds now (on the host, slower), so it starts now: short 0. Its plan spans the
        // cards and the host, so no one reading is the room, and none is made up.
        assert_eq!(machine.judged, Judged::starts_now(Some(need)));
        assert_eq!(machine.judged.room, None);
        // A model larger than the card and the host's room together is refused now; the host's
        // total memory would hold it, so it fits the machine and not the room now, short by the
        // refusal's own figures.
        let squeezed = Memory {
            host_free: 8 * GIB,
            ..tenant
        };
        let (outcome, _) = run("qwen3-30b-a3b-instruct-2507", squeezed);
        assert!(outcome.picked.is_none(), "{outcome:?}");
        assert_eq!(
            planned_words(&outcome),
            ["plan:no-fit-now"],
            "{:?}",
            rejected(&outcome)
        );
        let machine = outcome.machine_picked.as_ref().expect("fits the machine");
        let judged = machine.judged;
        let need = machine.plan.need_bytes.expect("a need");
        assert_eq!(judged.need, Some(need));
        assert_eq!(judged.room, Some((4 + 8) * GIB), "{judged:?}");
        assert_eq!(judged.short, Some(need - (4 + 8) * GIB), "{judged:?}");
        // Too large for the machine itself: no machine pick, and the word is `plan:no-fit`.
        let (outcome, _) = run(
            "qwen3-30b-a3b-instruct-2507",
            Memory {
                card_total: 2 * GIB,
                card_free: GIB,
                host_free: GIB,
                host_total: 2 * GIB,
            },
        );
        assert!(outcome.picked.is_none() && outcome.machine_picked.is_none());
        assert_eq!(planned_words(&outcome), ["plan:no-fit"]);
    }

    /// Two cards together hold a model that neither holds alone, and a tenant on one of them
    /// changes nothing about what the machine holds: the machine's pick reads the total of both
    /// cards (`Machine::card_bytes`), the pick the room now. Mutant: `-now` said of every refusal.
    #[test]
    fn two_cards_are_judged_by_their_total() {
        let both = Memory {
            card_free: 10 * GIB,
            card_total: 48 * GIB,
            host_free: GIB,
            host_total: 250 * GIB,
        };
        let (outcome, _) = run("qwen3-30b-a3b-instruct-2507", both);
        assert!(outcome.picked.is_none(), "{:?}", rejected(&outcome));
        let machine = outcome.machine_picked.as_ref().expect("fits the machine");
        assert_eq!(machine.plan.tier(), Tier::Cards);
        assert!(machine.judged.short.is_some_and(|short| short > 0));
        assert_eq!(planned_words(&outcome), ["plan:no-fit-now"]);
        // The same machine with nothing else on it: the machine's pick is the pick, 0 short.
        let free = Memory {
            card_free: both.card_total,
            host_free: both.host_total,
            ..both
        };
        let (outcome, _) = run("qwen3-30b-a3b-instruct-2507", free);
        let held = outcome.picked.as_ref().expect("held");
        let machine = outcome.machine_picked.as_ref().expect("fits");
        assert_eq!(held.row.variant, machine.row.variant);
        assert_eq!(machine.judged.short, Some(0));
    }

    /// Where everything fits now, the machine's pick is the pick for every model and `short` is 0;
    /// a row that holds at the cards' tier now is not planned again on the machine.
    #[test]
    fn where_everything_fits_the_machines_pick_is_the_pick() {
        let roomy = Memory {
            card_free: 400 * GIB,
            card_total: 400 * GIB,
            host_free: 800 * GIB,
            host_total: 800 * GIB,
        };
        for model in models() {
            let (outcome, (_, empty)) = run(model.name, roomy);
            let Some(held) = outcome.picked.as_ref() else {
                // A model whose every row a start by name leaves out holds nothing, nowhere.
                assert!(outcome.machine_picked.is_none(), "{}", model.name);
                continue;
            };
            let machine = outcome
                .machine_picked
                .as_ref()
                .unwrap_or_else(|| panic!("{} fits", model.name));
            assert_eq!(held.row.variant, machine.row.variant, "{}", model.name);
            assert_eq!(machine.judged.short, Some(0), "{}", model.name);
            assert_eq!(
                empty, 0,
                "{}: a row held at the cards is planned once",
                model.name
            );
        }
    }

    /// The machine's pick is never a smaller model than the pick, and every document entry keeps
    /// its figures, over every model of the catalog and a grid of rooms now and machines.
    #[test]
    fn the_machines_pick_is_never_smaller_than_the_pick() {
        let sizes = [2, 8, 24, 48, 96, 200, 400];
        for model in models() {
            let mut order: Vec<&Row> = model.rows.iter().collect();
            order.sort_by_key(|row| (rank(CardClass::Ampere, row), Reverse(row.bytes)));
            let order: Vec<&str> = order.iter().map(|row| row.variant).collect();
            for card_total in sizes {
                for card_free in sizes.iter().filter(|&&f| f <= card_total) {
                    for host_total in sizes {
                        for host_free in sizes.iter().filter(|&&f| f <= host_total) {
                            let memory = Memory {
                                card_free: card_free * GIB,
                                card_total: card_total * GIB,
                                host_free: host_free * GIB,
                                host_total: host_total * GIB,
                            };
                            let (outcome, _) = run(model.name, memory);
                            check_entry(&super::super::model_json(model, &outcome), &order)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "card {card_free}/{card_total} host {host_free}/{host_total}: {e}"
                                    )
                                });
                        }
                    }
                }
            }
        }
    }

    /// A machine that holds a model's rows in no room at all has no machine pick, and a plan that
    /// is worse on the machine than in the room now (a non-monotone plan) falls back to the pick
    /// instead of saying a worse model. Mutant: the fallback dropped.
    #[test]
    fn a_plan_worse_on_the_machine_falls_back_to_the_pick() {
        let target = CatalogRef::parse("qwen3-30b-a3b-instruct-2507").expect("a model");
        let machine = Machine {
            class: CardClass::Ampere,
            card_bytes: 100 * GIB,
            cache_free_bytes: 1 << 50,
        };
        let held = |tier_host: bool| {
            Ok(Plan {
                place: "a".to_owned(),
                ctx: 4096,
                slots: 1,
                host_bytes: u64::from(tier_host),
                paged_bytes: 0,
                tiers: None,
                fit: Fit::Planned,
                need_bytes: Some(10),
            })
        };
        let outcome = decide(
            &target,
            &machine,
            &mut |_| Avail::Present {
                download_bytes: 0,
                held: 0,
            },
            &mut |_| held(true),
            &mut |_| {
                Err(Refusal {
                    code: "probe".to_owned(),
                    need_bytes: None,
                    room_bytes: None,
                    ctx_fits: None,
                })
            },
        );
        let picked = outcome.picked.as_ref().expect("held now");
        let machine = outcome.machine_picked.as_ref().expect("the pick again");
        assert_eq!(picked.row.variant, machine.row.variant);
        assert_eq!(machine.plan, picked.plan);
    }

    /// The bytes a volume lacks: what the fetch still writes past what is free, where a part
    /// already on the volume is not written again; nothing to fetch, or a volume that holds it,
    /// lacks none. Mutant: the held bytes not taken off (a `.part` counted whole), or the download
    /// read as the lack (no free bytes taken off).
    #[test]
    fn a_volume_lacks_what_is_to_fetch_past_what_is_free() {
        assert_eq!(disk_short(0, 0, 0), None);
        assert_eq!(disk_short(0, 0, 7), None);
        assert_eq!(disk_short(5, 0, 5), None);
        assert_eq!(disk_short(6, 0, 5), Some(1));
        assert_eq!(
            disk_short(36_000_000_000, 0, 32_398_139_392),
            Some(3_601_860_608)
        );
        assert_eq!(disk_short(u64::MAX, 0, 0), Some(u64::MAX));
        // A part of 38 of a file's 40 bytes is on the volume: the fetch writes 2, and 5 free bytes
        // take them.
        assert_eq!(disk_short(40, 38, 5), None);
        assert_eq!(disk_short(40, 38, 1), Some(1));
        assert_eq!(disk_short(40, 0, 5), Some(35));
        // Everything held, nothing to write; a held count past the download is no credit.
        assert_eq!(disk_short(40, 40, 0), None);
        assert_eq!(disk_short(40, 99, 0), None);
    }

    /// A start takes the first candidate the volume can take, else the first: the better ones it
    /// cannot take sit before it, and with none that fits none is left out for the disk.
    #[test]
    fn a_start_takes_the_first_candidate_the_volume_can_take() {
        assert_eq!(prefer_disk(&[]), None);
        assert_eq!(prefer_disk(&[None, Some(3)]), Some(0));
        assert_eq!(prefer_disk(&[Some(3), None, None]), Some(1));
        assert_eq!(prefer_disk(&[Some(3), Some(9)]), Some(0));
    }

    /// A model that fits the memory and lacks disk keeps its memory verdict: both picks are filled
    /// as if the file were there, each says the bytes the volume lacks, and no row is rejected for
    /// the disk. Mutant: a row past the volume's room refused again.
    #[test]
    fn a_model_that_fits_memory_and_lacks_disk_keeps_both_picks() {
        let model = "qwen3-30b-a3b-instruct-2507";
        let roomy = Memory {
            card_free: 400 * GIB,
            card_total: 400 * GIB,
            host_free: 800 * GIB,
            host_total: 800 * GIB,
        };
        let order = |model: &str| -> Vec<&'static str> {
            let model = find(model).expect("model");
            let mut rows: Vec<&Row> = model.rows.iter().collect();
            rows.sort_by_key(|row| (rank(CardClass::Ampere, row), Reverse(row.bytes)));
            rows.iter().map(|row| row.variant).collect()
        };
        // Starts now: the pick and the machine's pick are one file, 12 GiB short on the volume.
        let (outcome, _) = run_on(model, roomy, 5 * GIB, 17 * GIB);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        for which in ["pick", "machine_pick"] {
            assert_eq!(entry[which]["disk_short"], 12 * GIB, "{which}: {entry}");
            assert_eq!(entry[which]["download"], 17 * GIB, "{which}");
        }
        assert_eq!(entry["pick"]["short"], 0);
        assert!(
            rejected(&outcome).iter().all(|r| !r.contains("disk")),
            "{:?}",
            rejected(&outcome)
        );
        check_entry(&entry, &order(model)).expect("the entry keeps its figures");
        // Fits the machine, not now (a tenant holds the cards and the host): no pick, a machine
        // pick that says both shortages, and no `disk-short` word.
        let tenant = Memory {
            card_free: 4 * GIB,
            host_free: 8 * GIB,
            ..roomy
        };
        let (outcome, _) = run_on(model, tenant, 5 * GIB, 17 * GIB);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        assert!(entry["pick"].is_null(), "{entry}");
        assert_eq!(entry["machine_pick"]["disk_short"], 12 * GIB, "{entry}");
        assert!(
            entry["machine_pick"]["short"]
                .as_u64()
                .is_some_and(|s| s > 0)
        );
        assert_eq!(planned_words(&outcome), ["plan:no-fit-now"]);
        assert!(!rejected(&outcome).iter().any(|r| r.contains("disk")));
        check_entry(&entry, &order(model)).expect("the entry keeps its figures");
    }

    /// The model's rows the pick asks, best first, and what a pick of each says on a machine whose
    /// cards hold them all: the variant order of [`rank`].
    fn automatic_order(model: &str) -> Vec<&'static str> {
        let mut rows: Vec<&Row> = find(model)
            .expect("model")
            .rows
            .iter()
            .filter(|row| row.format.automatic() && row.status.is_verified())
            .collect();
        rows.sort_by_key(|row| (rank(CardClass::Ampere, row), Reverse(row.bytes)));
        rows.iter().map(|row| row.variant).collect()
    }

    /// A start takes what can start. A better-ranked variant that fits the memory and not the
    /// volume gives way to another that fits both: the pick and the machine's pick are the one that
    /// fits both, and the skipped variant is rejected as `disk-short` with the bytes it lacks. A
    /// variant the volume takes, whole or because a part of it is already there, is never skipped.
    /// Mutant: the disk preference dropped (the pick is the better variant, with `disk_short`), or
    /// the word said without the bytes.
    #[test]
    fn a_start_takes_the_variant_that_fits_both_memory_and_disk() {
        let model = "qwen3.8-flash-next";
        let roomy = Memory {
            card_free: 400 * GIB,
            card_total: 400 * GIB,
            host_free: 800 * GIB,
            host_total: 800 * GIB,
        };
        let order = automatic_order(model);
        assert!(order.len() >= 2, "{order:?}");
        let (best, next) = (order[0], order[1]);
        let download = |row: &Row| {
            if row.variant == best {
                30 * GIB
            } else {
                5 * GIB
            }
        };
        let free = 10 * GIB;
        let avail = |row: &'static Row| Avail::Present {
            download_bytes: download(row),
            held: 0,
        };
        let (outcome, _) = run_with(model, roomy, free, &avail);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        for which in ["pick", "machine_pick"] {
            assert_eq!(entry[which]["variant"], next, "{which}: {entry}");
            assert!(entry[which]["disk_short"].is_null(), "{which}: {entry}");
        }
        let skipped = entry["rejected"]
            .as_array()
            .expect("a list")
            .iter()
            .find(|r| r["variant"] == best)
            .unwrap_or_else(|| panic!("{best} is rejected: {entry}"));
        assert_eq!(skipped["why"], "disk-short", "{entry}");
        assert_eq!(skipped["disk_short"], 20 * GIB, "{entry}");
        let all: Vec<&str> = order.clone();
        check_entry(&entry, &all).expect("the entry keeps its figures");
        // The better variant's file is in part on the volume (28 of its 30 GiB): it is written
        // 2 GiB more, which 10 free GiB take, and it is the pick again with nothing skipped.
        let part = |row: &'static Row| Avail::Present {
            download_bytes: download(row),
            held: if row.variant == best { 28 * GIB } else { 0 },
        };
        let (outcome, _) = run_with(model, roomy, free, &part);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        assert_eq!(entry["pick"]["variant"], best, "{entry}");
        assert!(entry["pick"]["disk_short"].is_null(), "{entry}");
        assert!(
            !entry.to_string().contains("disk-short"),
            "nothing is left out for the disk: {entry}"
        );
        // The room now is held by a tenant: no pick, and the machine's pick follows the same rule.
        let tenant = Memory {
            card_free: 4 * GIB,
            host_free: 8 * GIB,
            ..roomy
        };
        let (outcome, _) = run_with(model, tenant, free, &avail);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        assert!(entry["pick"].is_null(), "{entry}");
        assert_eq!(entry["machine_pick"]["variant"], next, "{entry}");
        assert!(entry["machine_pick"]["disk_short"].is_null(), "{entry}");
    }

    /// No variant fits the volume: the pick and the machine's pick are the best by memory with
    /// their `disk_short`, and no variant is left out for the disk. Mutant: a variant skipped for
    /// the disk where none can be taken.
    #[test]
    fn where_no_variant_fits_the_volume_the_best_by_memory_is_picked_with_its_lack() {
        let model = "qwen3.8-flash-next";
        let roomy = Memory {
            card_free: 400 * GIB,
            card_total: 400 * GIB,
            host_free: 800 * GIB,
            host_total: 800 * GIB,
        };
        let order = automatic_order(model);
        let (outcome, _) = run_on(model, roomy, 10 * GIB, 30 * GIB);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        for which in ["pick", "machine_pick"] {
            assert_eq!(entry[which]["variant"], order[0], "{which}: {entry}");
            assert_eq!(entry[which]["disk_short"], 20 * GIB, "{which}: {entry}");
        }
        assert!(!entry.to_string().contains("disk-short"), "{entry}");
        check_entry(&entry, &order).expect("the entry keeps its figures");
    }

    /// A model that fits neither the memory nor the disk is rejected for its memory and claims no
    /// disk shortage: the disk is no one's verdict where no pick holds the file. Mutant: the
    /// disk word said for a row the plan refused.
    #[test]
    fn a_model_that_fits_neither_is_rejected_for_memory_alone() {
        let model = "qwen3-30b-a3b-instruct-2507";
        let small = Memory {
            card_free: GIB,
            card_total: 2 * GIB,
            host_free: GIB,
            host_total: 2 * GIB,
        };
        let (outcome, _) = run_on(model, small, 5 * GIB, 17 * GIB);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        assert!(
            entry["pick"].is_null() && entry["machine_pick"].is_null(),
            "{entry}"
        );
        assert_eq!(planned_words(&outcome), ["plan:no-fit"]);
        assert!(!entry.to_string().contains("disk"), "{entry}");
    }

    /// A file already in the cache lacks no disk, whatever the volume has free.
    #[test]
    fn a_cached_file_lacks_no_disk() {
        let model = "qwen3-30b-a3b-instruct-2507";
        let roomy = Memory {
            card_free: 400 * GIB,
            card_total: 400 * GIB,
            host_free: 800 * GIB,
            host_total: 800 * GIB,
        };
        let (outcome, _) = run_on(model, roomy, 0, 0);
        let entry = super::super::model_json(find(model).expect("model"), &outcome);
        for which in ["pick", "machine_pick"] {
            assert_eq!(entry[which]["cached"], true, "{which}");
            assert!(entry[which]["disk_short"].is_null(), "{which}: {entry}");
        }
    }

    /// A plan or a refusal that states no bytes gives a figure that is `null` on its own, never a
    /// 0 and never a guess: a refusal with no bytes keeps the plan's `need` and leaves `room` and
    /// `short` null; a plan with no `need` leaves `need` and `room` null. Mutant: a missing figure
    /// read as 0, or the need dropped with the refusal's bytes.
    #[test]
    fn a_refusal_with_no_bytes_gives_nulls_in_both_picks() {
        let target = CatalogRef::parse("qwen3-30b-a3b-instruct-2507").expect("a model");
        let machine = Machine {
            class: CardClass::Ampere,
            card_bytes: 100 * GIB,
            cache_free_bytes: 1 << 50,
        };
        let held = |need_bytes| {
            Ok(Plan {
                place: "a".to_owned(),
                ctx: 4096,
                slots: 1,
                host_bytes: 0,
                paged_bytes: 0,
                tiers: None,
                fit: Fit::Planned,
                need_bytes,
            })
        };
        let bare = |code: &str| {
            Err(Refusal {
                code: code.to_owned(),
                need_bytes: None,
                room_bytes: None,
                ctx_fits: None,
            })
        };
        let order: Vec<&str> = {
            let mut rows: Vec<&Row> = target.model.rows.iter().collect();
            rows.sort_by_key(|row| (rank(CardClass::Ampere, row), Reverse(row.bytes)));
            rows.iter().map(|row| row.variant).collect()
        };
        let nulls = |entry: &Value, which: &str, keys: &[&str]| {
            for key in keys {
                assert!(entry[which][*key].is_null(), "{which}.{key}: {entry}");
            }
        };
        // The room now refused with no bytes, the empty machine holds it: the plan's need is kept,
        // and no room and no short are made up.
        let outcome = decide(
            &target,
            &machine,
            &mut |_| Avail::Present {
                download_bytes: 0,
                held: 0,
            },
            &mut |_| bare(NO_FIT),
            &mut |_| held(Some(20 * GIB)),
        );
        let entry = super::super::model_json(target.model, &outcome);
        assert!(entry["pick"].is_null(), "{entry}");
        nulls(&entry, "machine_pick", &["room", "short"]);
        assert_eq!(entry["machine_pick"]["need"], 20 * GIB, "{entry}");
        check_entry(&entry, &order).expect("nulls are figures that were not stated");
        // A plan that states no need: the pick's need and room are null, its short is 0; the
        // machine's pick, held the same way, says the same.
        let outcome = decide(
            &target,
            &machine,
            &mut |_| Avail::Present {
                download_bytes: 0,
                held: 0,
            },
            &mut |_| held(None),
            &mut |_| held(None),
        );
        let entry = super::super::model_json(target.model, &outcome);
        for which in ["pick", "machine_pick"] {
            nulls(&entry, which, &["need", "room"]);
            assert_eq!(entry[which]["short"], 0, "{which}: {entry}");
        }
        check_entry(&entry, &order).expect("nulls are figures that were not stated");
    }

    /// A CUDA seat's refusal is one memory's figures (its need, its room, its shortage) while the
    /// plan the empty machine makes takes more in all: the machine's pick keeps that plan's `need`,
    /// takes `room` and `short` from the refusal and makes no figure agree with another, so the
    /// document's `short` is the start refusal's. Mutant: `need` or `room` made up from the other
    /// two (`room` = `need` less `short`, or `need` = the refusal's).
    #[test]
    fn a_refusal_of_one_memory_is_kept_beside_the_plans_total_need() {
        let target = CatalogRef::parse("qwen3-30b-a3b-instruct-2507").expect("a model");
        let machine = Machine {
            class: CardClass::Ampere,
            card_bytes: 100 * GIB,
            cache_free_bytes: 1 << 50,
        };
        let plan = Plan {
            place: "a".to_owned(),
            ctx: 4096,
            slots: 1,
            host_bytes: 50 * GIB,
            paged_bytes: 0,
            tiers: None,
            fit: Fit::Planned,
            need_bytes: Some(80 * GIB),
        };
        // The card's floor is 30 GiB and 24 GiB of it is free: 6 short, in a plan that takes 80.
        let refusal = Refusal {
            code: NO_FIT.to_owned(),
            need_bytes: Some(30 * GIB),
            room_bytes: Some(24 * GIB),
            ctx_fits: None,
        };
        let outcome = decide(
            &target,
            &machine,
            &mut |_| Avail::Present {
                download_bytes: 0,
                held: 0,
            },
            &mut |_| Err(refusal.clone()),
            &mut |_| Ok(plan.clone()),
        );
        let entry = super::super::model_json(target.model, &outcome);
        assert!(entry["pick"].is_null(), "{entry}");
        let machine_pick = &entry["machine_pick"];
        assert_eq!(machine_pick["need"], 80 * GIB, "{entry}");
        assert_eq!(machine_pick["room"], 24 * GIB, "{entry}");
        assert_eq!(machine_pick["short"], 6 * GIB, "{entry}");
        assert_eq!(
            outcome.nearest_refusal(),
            Some(super::super::Lacking {
                need: 30 * GIB,
                room: 24 * GIB,
                ctx_fits: None,
            }),
            "the start refusal's figures are the document's short and room"
        );
        assert_eq!(planned_words(&outcome), ["plan:no-fit-now"]);
        let order = ["Q4_K_M", "Q8_0"];
        check_entry(&entry, &order).expect("figures that do not agree are no defect");
    }

    /// A pick the models volume cannot take is shown without `start` and a start refuses it with
    /// the bytes to free and the volume, in the words both seats share. Mutant: the `start` kept
    /// for a pick that lacks disk, or the refusal's bytes or volume left out of its words.
    #[test]
    fn a_pick_the_volume_cannot_take_has_no_start_and_a_refusal_with_its_bytes() {
        let argv = || vec!["--model".to_owned(), "m".to_owned()];
        assert_eq!(dry_run_start(None, argv), Some(argv()));
        assert_eq!(dry_run_start(Some(3), argv), None);
        let volume = Path::new("/models");
        assert_eq!(disk_refusal("m", "Q4", None, 10, volume), None);
        let said = disk_refusal("m", "Q4", Some(3), 10, volume).expect("a refusal");
        assert!(said.contains("13 bytes left to write"), "{said}");
        assert!(said.contains("/models has 10 bytes free"), "{said}");
        assert!(said.contains("3 bytes short"), "{said}");
    }

    /// The document carries the models volume beside the machine, and `start` only where a dry run
    /// has one. Mutant: the `disk` key left out.
    #[test]
    fn the_document_carries_the_models_volume() {
        let keys = |doc: &Value| -> BTreeSet<String> {
            doc.as_object()
                .expect("an object")
                .keys()
                .cloned()
                .collect()
        };
        let want = |keys: &[&str]| {
            keys.iter()
                .map(|k| (*k).to_owned())
                .collect::<BTreeSet<_>>()
        };
        let doc = document(
            json!({"class": "apple"}),
            disk(Path::new("/m/hf"), 32_398_139_392),
            &[json!({"name": "m"})],
            None,
        );
        assert_eq!(keys(&doc), want(&["schema", "machine", "disk", "models"]));
        assert_eq!(doc["schema"], "bloomery.recommend/2");
        assert_eq!(
            doc["disk"],
            json!({"free": 32_398_139_392_u64, "volume": "/m/hf"})
        );
        let started = document(
            json!({}),
            disk(Path::new("/m"), 1),
            &[],
            Some(vec!["--model".to_owned()]),
        );
        assert_eq!(
            keys(&started),
            want(&["schema", "machine", "disk", "models", "start"])
        );
        assert_eq!(started["start"], json!(["--model"]));
    }

    /// An entry that breaks what a document keeps is refused by name: a figure that is not a count,
    /// a `short` that is not `need` less `room`, figures that are some bytes and some null, a pick
    /// short of its room, a `disk_short` of 0 or on a cached file, a machine pick that starts now
    /// with no pick.
    #[test]
    fn an_entry_that_breaks_the_invariants_is_refused() {
        let order = ["a", "b"];
        let pick = |extra: Value| {
            let mut pick = json!({
                "variant": "a", "cached": false, "need": 30, "room": 40, "short": 0, "disk_short": null,
            });
            for (key, value) in extra.as_object().expect("an object") {
                pick[key] = value.clone();
            }
            pick
        };
        let entry =
            |p: Value, m: Value| json!({"name": "m", "pick": p, "machine_pick": m, "rejected": []});
        let ok = entry(pick(json!({})), pick(json!({})));
        check_entry(&ok, &order).expect("a clean entry");
        // The three figures are independent: a room that is not need less short, a room that was
        // not read beside a need that was, and a short that was not stated on the machine's pick.
        let apart = entry(
            pick(json!({"room": null})),
            pick(json!({"need": 80, "room": 74, "short": 6})),
        );
        check_entry(&apart, &order).expect("the figures need not agree");
        let bare = entry(pick(json!({})), pick(json!({"room": null, "short": null})));
        check_entry(&bare, &order).expect("a figure not stated is null on its own");
        let skipped = json!({
            "name": "m", "pick": pick(json!({"variant": "b"})), "machine_pick": pick(json!({"variant": "b"})),
            "rejected": [{"variant": "a", "why": "disk-short", "disk_short": 5}],
        });
        check_entry(&skipped, &order).expect("a variant left out for the disk says its bytes");
        for (what, bad, want) in [
            (
                "a figure that is not a count",
                entry(pick(json!({"need": "big"})), pick(json!({}))),
                "neither bytes nor null",
            ),
            (
                "a figure that is absent",
                entry(
                    pick(json!({})),
                    json!({"variant": "a", "need": null, "room": null, "short": null}),
                ),
                "no disk_short",
            ),
            (
                "a pick that does not start now",
                entry(
                    pick(json!({"room": 10, "short": 20})),
                    pick(json!({"room": 10, "short": 20})),
                ),
                "starts now with a short of 0",
            ),
            (
                "a pick whose short was not stated",
                entry(pick(json!({"short": null})), pick(json!({"short": null}))),
                "starts now with a short of 0",
            ),
            (
                "a variant left out for the disk with no bytes",
                json!({
                    "name": "m", "pick": Value::Null, "machine_pick": Value::Null,
                    "rejected": [{"variant": "a", "why": "disk-short"}],
                }),
                "disk-short with no count",
            ),
            (
                "bytes of disk beside another word",
                json!({
                    "name": "m", "pick": Value::Null, "machine_pick": Value::Null,
                    "rejected": [{"variant": "a", "why": "ranked-below", "disk_short": 5}],
                }),
                "its word is not disk-short",
            ),
            (
                "a disk_short of 0",
                entry(
                    pick(json!({"disk_short": 0})),
                    pick(json!({"disk_short": 0})),
                ),
                "is 0, not null",
            ),
            (
                "a cached file that lacks disk",
                entry(
                    pick(json!({"cached": true, "disk_short": 9})),
                    pick(json!({"cached": true, "disk_short": 9})),
                ),
                "cached and lacks disk",
            ),
            (
                "one variant, two disk_short",
                entry(
                    pick(json!({"disk_short": 9})),
                    pick(json!({"disk_short": 8})),
                ),
                "two disk_short",
            ),
            (
                "a machine pick that starts now and no pick",
                entry(Value::Null, pick(json!({}))),
                "starts now and no pick",
            ),
        ] {
            let error = check_entry(&bad, &order).expect_err(what);
            assert!(error.contains(want), "{what}: {error}");
        }
    }

    /// The word of a refusal: a lack of room the empty machine does not have is `-now`; any other
    /// word, and a lack of room the machine has too, stay as the plan said them.
    #[test]
    fn the_word_follows_what_the_empty_machine_says() {
        assert_eq!(plan_word("no-fit", OnMachine::Holds), "no-fit-now");
        assert_eq!(plan_word("no-fit", OnMachine::Refused("no-fit")), "no-fit");
        assert_eq!(plan_word("usage", OnMachine::Holds), "usage");
        assert_eq!(plan_word("header", OnMachine::Refused("no-fit")), "header");
    }

    /// The lines a person reads say what fits the machine and not now, with the bytes short, and
    /// nothing extra where the pick is the machine's pick; a file the volume cannot take says the
    /// bytes it lacks, and a shortfall that is not known says so.
    #[test]
    fn the_text_says_what_fits_the_machine_and_not_now() {
        let plan = Plan {
            place: "a".to_owned(),
            ctx: 4096,
            slots: 1,
            host_bytes: 0,
            paged_bytes: 0,
            tiers: None,
            fit: Fit::Planned,
            need_bytes: Some(30),
        };
        let model = find("qwen3-30b-a3b-instruct-2507").expect("model");
        let row = &model.rows[0];
        let mine = |judged: Judged, disk_short: Option<u64>| MachinePicked {
            row,
            plan: plan.clone(),
            download_bytes: 7,
            judged,
            disk_short,
        };
        let text = |outcome: &Outcome| model_text(&super::super::model_json(model, outcome));
        let none = Outcome {
            picked: None,
            machine_picked: Some(mine(Judged::against(30, 12), None)),
            rejected: Vec::new(),
        };
        let said = text(&none);
        assert!(said.contains("nothing fits now"), "{said}");
        assert!(said.contains("fits this machine, not now"), "{said}");
        assert!(said.contains("18 bytes short of the room now"), "{said}");
        assert!(!said.contains("models volume"), "{said}");
        let fits = Outcome {
            machine_picked: Some(mine(Judged::starts_now(Some(30)), None)),
            ..none.clone()
        };
        assert!(!text(&fits).contains("fits this machine, not now"));
        // The volume's lack is told beside the machine's pick.
        let lacking = Outcome {
            machine_picked: Some(mine(Judged::against(30, 12), Some(5))),
            ..none.clone()
        };
        let said = text(&lacking);
        assert!(
            said.contains("the models volume is 5 bytes short for the download"),
            "{said}"
        );
        // A refusal with no bytes still says the model fits the machine, and that the shortfall is
        // not known.
        let unknown = Outcome {
            machine_picked: Some(mine(Judged::default(), None)),
            ..none
        };
        let said = text(&unknown);
        assert!(said.contains("fits this machine, not now"), "{said}");
        assert!(said.contains("by an unknown number of bytes"), "{said}");
        assert!(said.contains("needs an unknown number of bytes"), "{said}");
    }
}
