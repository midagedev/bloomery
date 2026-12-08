//! `bloomery.recommend/2`: what both seats say beyond the pick, with one owner here.
//!
//! The pick is judged by the room now. The machine's pick is judged by the room the machine has
//! with nothing else holding it (a Mac's working-set ceiling; each card's total memory and the
//! host's total RAM), and says by how many bytes it is short of the room now: `need`, `room` and
//! `short`, where `short` is `need` less `room` and 0 means the variant starts now. A variant that
//! holds the machine and not the room now is rejected as `plan:no-fit-now`, and `plan:no-fit` means
//! it does not hold even the empty machine.
//!
//! What both seats compute is here: the schema and the two words, the figures ([`Judged`]), the
//! rejection word ([`plan_word`]), the JSON entry ([`entry`], [`with_need`], [`machine_fields`]),
//! the lines a person reads ([`model_text`]) and the invariants a document keeps
//! ([`check_entry`]). The CUDA seat's decision is [`decide`]; the Mac's, with its one pool and no
//! tiers, is its own pick (`crates/metal/src/agent/pick.rs`) over the same words.

use std::cmp::Reverse;
use std::collections::BTreeMap;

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

/// A plan's bytes against the room it was held to. `short` is what is left of `need` past `room`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Judged {
    /// The bytes the plan takes of the room (weights, context and what the plan reserves).
    pub need: u64,
    /// The room it was compared with.
    pub room: u64,
}

impl Judged {
    /// `need` less `room`; 0 when the room holds it.
    #[must_use]
    pub fn short(&self) -> u64 {
        self.need.saturating_sub(self.room)
    }

    /// `need` bytes of which `short` the room lacks: the room is what holds, `need - short`.
    #[must_use]
    pub fn lacking(need: u64, short: u64) -> Judged {
        Judged {
            need,
            room: need.saturating_sub(short),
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

/// `fields` of a pick with the plan's `need` last: the bytes, or `null` where the plan states none.
#[must_use]
pub fn with_need(mut fields: Map<String, Value>, need: Option<u64>) -> Map<String, Value> {
    fields.insert("need".to_owned(), json!(need));
    fields
}

/// `fields` of a variant that holds the machine, with `need`, `room` and `short` last.
#[must_use]
pub fn with_judged(mut fields: Map<String, Value>, judged: Option<Judged>) -> Map<String, Value> {
    fields.insert("need".to_owned(), json!(judged.map(|j| j.need)));
    fields.insert("room".to_owned(), json!(judged.map(|j| j.room)));
    fields.insert("short".to_owned(), json!(judged.map(|j| j.short())));
    fields
}

/// One model's entry of the document: its name and seat, the pick, the machine's pick and every
/// other candidate with its one word.
#[must_use]
pub fn entry(
    name: &str,
    seat: &str,
    pick: Option<Map<String, Value>>,
    machine_pick: Option<Map<String, Value>>,
    rejected: &[(&str, String)],
) -> Value {
    json!({
        "name": name,
        "seat": seat,
        "pick": pick.map(Value::Object),
        "machine_pick": machine_pick.map(Value::Object),
        "rejected": rejected
            .iter()
            .map(|(variant, why)| json!({"variant": variant, "why": why}))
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
    /// The plan's bytes against the room now; `None` where the plan or its refusal in the room now
    /// stated none, which the entry says as `null`, never as a guessed figure.
    pub judged: Option<Judged>,
}

/// `machine_pick` as the keys of the contract's object.
#[must_use]
pub fn machine_fields(machine: &MachinePicked) -> Map<String, Value> {
    with_judged(
        plan_fields(machine.row, &machine.plan, machine.download_bytes),
        machine.judged,
    )
}

/// One model's lines for a person: the pick (or that nothing fits now), what fits the machine and
/// not the room now with the bytes it is short, then each rejected variant with its word. Built
/// from the entry the document holds, so the text and the JSON say one thing.
#[must_use]
pub fn model_text(entry: &Value) -> String {
    let name = entry["name"].as_str().unwrap_or_default();
    let (pick, machine) = (&entry["pick"], &entry["machine_pick"]);
    let said = |v: &Value, key: &str| v[key].as_str().unwrap_or_default().to_owned();
    let mut text = if !pick.is_null() {
        format!(
            "{name}: {} ({}), place {}, ctx {}, {} bytes to download",
            said(pick, "variant"),
            said(pick, "source"),
            said(pick, "place"),
            pick["ctx"],
            pick["download"],
        )
    } else if machine.is_null() {
        format!("{name}: nothing fits")
    } else {
        format!("{name}: nothing fits now")
    };
    if let (false, Some(short)) = (machine.is_null(), machine["short"].as_u64())
        && short > 0
    {
        text.push_str(&format!(
            "\n  fits this machine, not now: {} ({}), place {}, ctx {}, needs {} bytes, {} bytes \
             short of the room now",
            said(machine, "variant"),
            said(machine, "source"),
            said(machine, "place"),
            machine["ctx"],
            machine["need"],
            short,
        ));
    }
    for rejected in entry["rejected"].as_array().into_iter().flatten() {
        text.push_str(&format!(
            "\n  {}: {}",
            rejected["variant"].as_str().unwrap_or_default(),
            rejected["why"].as_str().unwrap_or_default()
        ));
    }
    text
}

/// What a document's entry keeps, checked on the document itself: `order` is the model's variants
/// best first. A pick implies a machine pick that is the same variant or a better one; a machine
/// pick's `short` is `need` less `room`, never negative; a `short` of 0 is a variant that starts
/// now, so a variant with a pick of its own rank or better is the only one that says it.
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
        if pick["need"].is_null() == pick["need"].as_u64().is_some() {
            return Err(format!("{name}: the pick's need is neither bytes nor null"));
        }
    }
    if !machine.is_null() {
        place(machine)?;
        if let (Some(need), Some(room), Some(short)) = (
            machine["need"].as_u64(),
            machine["room"].as_u64(),
            machine["short"].as_u64(),
        ) && short != need.saturating_sub(room)
        {
            return Err(format!(
                "{name}: short {short} is not need {need} less room {room}"
            ));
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

/// What `short` says of a row the plan refused in the room now: the bytes it was short by, where
/// the refusal gave both figures.
fn deficit(refusal: &Refusal) -> Option<u64> {
    match (refusal.need_bytes, refusal.room_bytes) {
        (Some(need), Some(room)) => Some(need.saturating_sub(room)),
        _ => None,
    }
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
        judged: p.plan.need_bytes.map(|need| Judged { need, room: need }),
    };
    outcome.machine_picked = match (&outcome.picked, winner) {
        (Some(held), Some(best))
            if key(best.row, &best.plan, machine) > key(held.row, &held.plan, machine) =>
        {
            Some(from_pick(held))
        }
        (_, Some(best)) => {
            let short = match asked_now
                .entry(best.row.variant)
                .or_insert_with(|| now(best.row))
            {
                Ok(_) => Some(0),
                Err(refusal) => deficit(refusal),
            };
            Some(MachinePicked {
                row: best.row,
                judged: best
                    .plan
                    .need_bytes
                    .zip(short)
                    .map(|(need, short)| Judged::lacking(need, short)),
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
    /// and how many of each were asked.
    fn run(name: &str, memory: Memory) -> (Outcome, (usize, usize)) {
        let target = CatalogRef::parse(name).expect("a catalog model");
        let machine = Machine {
            class: CardClass::Ampere,
            card_bytes: memory.card_total,
            cache_free_bytes: 1 << 50,
        };
        let (now, empty) = (Cell::new(0), Cell::new(0));
        let outcome = decide(
            &target,
            &machine,
            &mut |_| Avail::Present { download_bytes: 0 },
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
        // The row holds now (on the host, slower), so it starts now: short 0, room all of need.
        assert_eq!(machine.judged, Some(Judged { need, room: need }));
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
        let judged = machine.judged.expect("the refusal gave both figures");
        let need = machine.plan.need_bytes.expect("a need");
        assert_eq!(judged.need, need);
        assert_eq!(judged.short(), need - (4 + 8) * GIB, "{judged:?}");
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
        assert!(machine.judged.expect("figures").short() > 0);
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
        assert_eq!(machine.judged.expect("figures").short(), 0);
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
            assert_eq!(
                machine.judged.expect("figures").short(),
                0,
                "{}",
                model.name
            );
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
            &mut |_| Avail::Present { download_bytes: 0 },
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

    /// The word of a refusal: a lack of room the empty machine does not have is `-now`; any other
    /// word, and a lack of room the machine has too, stay as the plan said them.
    #[test]
    fn the_word_follows_what_the_empty_machine_says() {
        assert_eq!(plan_word("no-fit", OnMachine::Holds), "no-fit-now");
        assert_eq!(plan_word("no-fit", OnMachine::Refused("no-fit")), "no-fit");
        assert_eq!(plan_word("usage", OnMachine::Holds), "usage");
        assert_eq!(plan_word("header", OnMachine::Refused("no-fit")), "header");
        assert!(find("qwen3.6-35b-a3b").is_ok());
    }

    /// The lines a person reads say what fits the machine and not now, with the bytes short, and
    /// nothing extra where the pick is the machine's pick.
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
        let row = &find("qwen3-30b-a3b-instruct-2507").expect("model").rows[0];
        let mine = |judged: Judged| MachinePicked {
            row,
            plan: plan.clone(),
            download_bytes: 7,
            judged: Some(judged),
        };
        let none = Outcome {
            picked: None,
            machine_picked: Some(mine(Judged { need: 30, room: 12 })),
            rejected: Vec::new(),
        };
        let text = model_text(&super::super::model_json(
            find("qwen3-30b-a3b-instruct-2507").expect("model"),
            &none,
        ));
        assert!(text.contains("nothing fits now"), "{text}");
        assert!(text.contains("fits this machine, not now"), "{text}");
        assert!(text.contains("18 bytes short of the room now"), "{text}");
        let fits = Outcome {
            machine_picked: Some(mine(Judged { need: 30, room: 30 })),
            ..none
        };
        let text = model_text(&super::super::model_json(
            find("qwen3-30b-a3b-instruct-2507").expect("model"),
            &fits,
        ));
        assert!(!text.contains("fits this machine, not now"), "{text}");
    }
}
