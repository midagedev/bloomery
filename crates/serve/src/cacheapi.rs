//! `GET /cache` and `POST /cache/clear`, bloomery's own: what the server keeps
//! of past requests, and the way to drop it by name.
//!
//! What it keeps is of two kinds, each with an id: a slot's held sequence
//! (`s<i>`, on the card) and a state in the host prompt cache (`p<n>`). The
//! list reads the view the engine thread publishes
//! ([`crate::worker::CacheView`]) and the board, never the engine, so it
//! answers while a generation runs or the engine is blocked in a call; it
//! carries counts, sizes and times, never a prompt's ids or text. The clear
//! runs on the engine thread as a slot action, reserved as the other actions
//! are (a slot that runs a request is a 503 at once), and always names what it
//! clears: a body with no selector clears nothing.
//!
//! A named cache is a pinned prompt-cache state ([`crate::promptcache`]): the
//! list shows its name, its parent and whether the parent is still there, and
//! the clear drops it only when it is selected by name or id, or with
//! `{"all":true,"pinned":true}`; `{"kind":"prompt"}` and `{"all":true}` leave
//! the pinned states and say how many.
//!
//! The same code serves every seat: the slots and the prompt cache are the
//! serve crate's, so a seat attaches nothing for either route.

use std::io;
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::{
    ApiError, State, body, engine_error, invalid, not_found, on_engine, relock, send_error,
    send_json,
};
use crate::engine::EngineError;
use crate::genloop::{Slot, ms_since};
use crate::http::Request;
use crate::promptcache::{Drained, Which, valid_name};
use crate::sched::{Reserve, Use};
use crate::worker::CacheView;

/// Seconds as `GET /cache` states them: to the millisecond.
fn secs(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e3).round() / 1e3
}

/// `GET /cache`: the slots' held sequences and the prompt cache's states, the
/// prompt cache's host bytes against `--cache-ram`, and the time to live in
/// force (`--cache-ttl`, `null` for none). `age_s` is the time the entry has
/// idled, a slot's since its last request and a state's since it was saved or
/// last taken back, and `ttl_left_s` what remains of the time to live
/// (`null` with none, for a slot that holds nothing and for a pinned state,
/// which never expires). A state in a named cache lists its `name`, its
/// `parent`'s name and whether that parent is `parent_alive`, and `pinned`; of
/// its `bytes`, `shared_bytes` is what it shares with its parent and
/// `own_bytes` the rest, both `null` where no engine says (a host state is a
/// flat copy and none reports sharing yet), never 0.
pub(super) fn get(state: &State) -> Value {
    let slots: Vec<(Use, usize)> = relock(&state.shared.board)
        .slots()
        .iter()
        .map(|s| (s.state, s.view.n_past))
        .collect();
    let view = relock(&state.shared.stats).cache.clone();
    render(&view, &slots, Instant::now())
}

/// The listing of `view` and the board's `slots` (each one's use and the
/// positions a running request has made) as of `now`.
fn render(view: &CacheView, slots: &[(Use, usize)], now: Instant) -> Value {
    let left = |idle: Duration| view.ttl.map(|ttl| secs(ttl.saturating_sub(idle)));
    let mut entries = Vec::new();
    for (i, &(used, n_past)) in slots.iter().enumerate() {
        let held = view.slots.get(i).copied().unwrap_or_default();
        let idle = held
            .idle_since
            .map(|t| now.saturating_duration_since(t))
            .filter(|_| used != Use::Running);
        let (word, tokens) = match used {
            Use::Free => ("idle", held.tokens),
            Use::Running => ("running", n_past),
            Use::Held => ("held", held.tokens),
        };
        entries.push(json!({
            "id": format!("s{i}"),
            "kind": "slot",
            "slot": i,
            "tokens": tokens,
            "bytes": Value::Null,
            "state": word,
            "age_s": idle.map(secs),
            "ttl_left_s": idle.and_then(left),
        }));
    }
    for e in &view.entries {
        let idle = now.saturating_duration_since(e.used);
        entries.push(json!({
            "id": format!("p{}", e.id),
            "kind": "prompt",
            "tokens": e.tokens,
            "bytes": e.bytes,
            "name": e.name,
            "parent": e.parent.as_ref().map(|p| &p.name),
            "parent_alive": e.parent_alive,
            "pinned": e.pinned,
            "shared_bytes": e.shared_bytes,
            "own_bytes": e.shared_bytes.map(|s| e.bytes.saturating_sub(s)),
            "age_s": secs(idle),
            "ttl_left_s": if e.pinned { None } else { left(idle) },
        }));
    }
    let pinned_bytes: u64 = view
        .entries
        .iter()
        .filter(|e| e.pinned)
        .map(|e| e.bytes)
        .sum();
    json!({
        "object": "cache",
        "ram": {
            "limit_bytes": view.limit_bytes,
            "used_bytes": view.used_bytes,
            "pinned_bytes": pinned_bytes,
        },
        "ttl_s": view.ttl.map(secs),
        "entries": entries,
    })
}

/// What a clear names.
#[derive(Debug, PartialEq, Eq)]
enum Selector {
    /// Every unpinned prompt-cache state and every slot's sequence; with
    /// `pinned`, the pinned states too.
    All { pinned: bool },
    /// Every unpinned prompt-cache state.
    Prompt,
    /// One slot's sequence.
    Slot(usize),
    /// The named states (by id or by name, pinned or not) and sequences.
    Ids {
        prompts: Vec<u64>,
        names: Vec<String>,
        slots: Vec<usize>,
    },
}

const NAME_ONE: &str = "name what to clear: {\"all\":true}, {\"kind\":\"prompt\"}, \
    {\"kind\":\"slot\",\"slot\":N}, {\"ids\":[\"p1\",\"s0\"]} or {\"names\":[\"base\"]}; a body \
    with none of them clears nothing";

/// The selector `req`'s body names, or the 400 that says what it lacks: one
/// of `all` (true), `kind` (`prompt`, or `slot` with its `slot`) or `ids`
/// (`p<n>` for a prompt-cache state, `s<i>` for a slot) with `names` (named
/// caches), and nothing else. A pinned state (a named cache) leaves only by
/// being named in `ids` or `names`, or by `{"all":true,"pinned":true}`: `all`
/// and `kind` `prompt` alone leave it.
fn selector(req: &Request, slots: usize) -> Result<Selector, ApiError> {
    if req.body.iter().all(u8::is_ascii_whitespace) {
        return Err(invalid(NAME_ONE).at("all"));
    }
    let b = body(req)?;
    if let Some(k) = b.keys().find(|k| {
        !matches!(
            k.as_str(),
            "all" | "kind" | "slot" | "ids" | "names" | "pinned"
        )
    }) {
        return Err(invalid(format!("unknown field '{k}'; {NAME_ONE}")).at(k));
    }
    let given = |k: &str| b.get(k).filter(|v| !v.is_null());
    let all = match given("all") {
        None => false,
        Some(Value::Bool(true)) => true,
        Some(_) => {
            return Err(invalid(
                "'all' must be true to clear everything; to clear less, leave it out",
            )
            .at("all"));
        }
    };
    let (kind, ids, names) = (given("kind"), given("ids"), given("names"));
    let listed = ids.is_some() || names.is_some();
    match usize::from(all) + usize::from(kind.is_some()) + usize::from(listed) {
        0 => return Err(invalid(NAME_ONE).at("all")),
        1 => {}
        _ => {
            return Err(
                invalid("name one selector: all, kind or ids with names, not several").at("all"),
            );
        }
    }
    let pinned = match given("pinned") {
        None => false,
        Some(Value::Bool(p)) if all => *p,
        Some(_) => {
            return Err(invalid(
                "'pinned' is a boolean beside 'all' alone, {\"all\":true,\"pinned\":true}: a \
                 pinned cache is cleared by its name or id, or by that",
            )
            .at("pinned"));
        }
    };
    if all {
        return Ok(Selector::All { pinned });
    }
    if let Some(kind) = kind {
        return match kind.as_str() {
            Some("prompt") if given("slot").is_none() => Ok(Selector::Prompt),
            Some("prompt") => Err(invalid("'slot' belongs to kind \"slot\"").at("slot")),
            Some("slot") => slot_of(&b, slots).map(Selector::Slot),
            _ => Err(invalid("'kind' must be \"prompt\" or \"slot\"").at("kind")),
        };
    }
    if given("slot").is_some() {
        return Err(invalid("'slot' belongs to kind \"slot\"").at("slot"));
    }
    let (prompts, held) = match ids {
        Some(ids) => ids_of(ids, slots)?,
        None => (Vec::new(), Vec::new()),
    };
    let names = match names {
        Some(names) => names_of(names)?,
        None => Vec::new(),
    };
    Ok(Selector::Ids {
        prompts,
        names,
        slots: held,
    })
}

/// `names` as the caches it names, each once.
fn names_of(v: &Value) -> Result<Vec<String>, ApiError> {
    let bad = |what: String| invalid(what).at("names");
    let Some(list) = v.as_array().filter(|a| !a.is_empty()) else {
        return Err(bad(
            "'names' must be a list naming at least one cache, as GET /cache lists them".to_owned(),
        ));
    };
    let mut names: Vec<String> = Vec::new();
    for n in list {
        let Some(name) = n.as_str() else {
            return Err(bad(format!("{n}: a name is a string")));
        };
        valid_name(name).map_err(|why| bad(format!("{name:?}: {why}")))?;
        if !names.iter().any(|k| k == name) {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

/// The `slot` of a `{"kind":"slot"}` body, one of the server's slots.
fn slot_of(b: &Map<String, Value>, slots: usize) -> Result<usize, ApiError> {
    let v = b
        .get("slot")
        .filter(|v| !v.is_null())
        .ok_or_else(|| invalid("kind \"slot\" needs 'slot', the slot's number").at("slot"))?;
    match v.as_u64().map(usize::try_from) {
        Some(Ok(i)) if i < slots => Ok(i),
        Some(_) => Err(invalid(format!(
            "Invalid slot ID {v}: the server runs slots 0 to {}",
            slots - 1
        ))
        .at("slot")),
        None => Err(invalid(format!("'slot' must be a slot number, not {v}")).at("slot")),
    }
}

/// `ids` as the prompt-cache states and the slots it names, each once.
fn ids_of(v: &Value, slots: usize) -> Result<(Vec<u64>, Vec<usize>), ApiError> {
    let bad = |what: String| invalid(what).at("ids");
    let Some(list) = v.as_array().filter(|a| !a.is_empty()) else {
        return Err(bad(
            "'ids' must be a list naming at least one entry, \"p<n>\" or \"s<i>\" as \
             GET /cache lists them"
                .to_owned(),
        ));
    };
    let (mut prompts, mut held) = (Vec::new(), Vec::new());
    for id in list {
        let text = id.as_str().unwrap_or_default();
        let number = text
            .get(1..)
            .filter(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            .and_then(|n| n.parse::<u64>().ok());
        match (text.as_bytes().first(), number) {
            (Some(b'p'), Some(n)) if !prompts.contains(&n) => prompts.push(n),
            (Some(b's'), Some(n)) => {
                let i = usize::try_from(n)
                    .ok()
                    .filter(|&i| i < slots)
                    .ok_or_else(|| {
                        bad(format!(
                            "{text}: the server runs slots s0 to s{}",
                            slots - 1
                        ))
                    })?;
                if !held.contains(&i) {
                    held.push(i);
                }
            }
            (Some(b'p'), Some(_)) => {}
            _ => {
                return Err(bad(format!(
                    "{id}: an id is \"p<n>\" (a prompt-cache state) or \"s<i>\" (a slot), \
                     as GET /cache lists them"
                )));
            }
        }
    }
    Ok((prompts, held))
}

/// `POST /cache/clear`: drops what the body names and answers with what went
/// and the host bytes it gave back; see [`selector`] for the body. A slot, or
/// any slot when the prompt cache is named, that runs a request is a 503 at
/// once, as for `/slots`' actions. `gave_back`, the K/V room a sequence's end
/// returns to the pool, is `null`, not 0, until a server returns it
/// (`--kv-giveback reset`).
pub(super) fn clear(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = selector(req, state.parallel).and_then(|sel| reserve(state, sel));
    match r {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

/// `sel` run on the engine thread once the board reserves what it clears: one
/// slot for a lone sequence (as `/slots` erases it), every slot otherwise,
/// since the prompt cache pairs with no slot and a copy still running lands
/// while no request does.
fn reserve(state: &State, sel: Selector) -> Result<Value, ApiError> {
    let lone = match &sel {
        Selector::Slot(i) => Some(*i),
        Selector::Ids {
            prompts,
            names,
            slots,
        } if prompts.is_empty() && names.is_empty() && slots.len() == 1 => Some(slots[0]),
        _ => None,
    };
    let (what, who) = match lone {
        Some(i) => (Reserve::One(i), format!("slot {i}")),
        None if state.parallel == 1 => (Reserve::All, "slot 0".to_owned()),
        None => (Reserve::All, "a slot".to_owned()),
    };
    on_engine(state, what, &who, lone.is_some(), move |slot| {
        job(slot, sel, lone)
    })
}

/// What a clear takes of the prompt cache.
enum Prompts {
    /// None: only slots.
    No,
    Unpinned,
    Everything,
    /// These states, by id.
    Ids(Vec<u64>),
}

/// The clear on the engine thread. Every id and name given is checked before
/// anything goes, so a clear that names a state no longer there drops nothing;
/// the prompt cache's states go first (a copy still running is landed), then
/// the slots' sequences. `lone`: the slot the engine thread selected, the only
/// one the clear touches.
fn job(
    slot: &mut Slot,
    sel: Selector,
    lone: Option<usize>,
) -> (Result<Value, ApiError>, Option<EngineError>) {
    let t0 = Instant::now();
    let (prompts, slots): (Prompts, Vec<usize>) = match sel {
        Selector::All { pinned: false } => (Prompts::Unpinned, (0..slot.slots()).collect()),
        Selector::All { pinned: true } => (Prompts::Everything, (0..slot.slots()).collect()),
        Selector::Prompt => (Prompts::Unpinned, Vec::new()),
        Selector::Slot(i) => (Prompts::No, vec![i]),
        Selector::Ids {
            mut prompts,
            names,
            slots,
        } => {
            for name in &names {
                match slot.cache_id_of(name) {
                    Some(id) if !prompts.contains(&id) => prompts.push(id),
                    Some(_) => {}
                    None => {
                        return (
                            Err(not_found(format!(
                                "no cache is named {name:?}: it was never made or has been \
                                 cleared since; nothing was cleared. GET /cache lists what is held"
                            ))
                            .at("names")),
                            None,
                        );
                    }
                }
            }
            let prompts = if prompts.is_empty() {
                Prompts::No
            } else {
                Prompts::Ids(prompts)
            };
            (prompts, slots)
        }
    };
    if let Prompts::Ids(ids) = &prompts
        && let Some(gone) = ids.iter().find(|&&id| !slot.has_cached(id))
    {
        return (
            Err(not_found(format!(
                "p{gone} is not in the prompt cache: it was never there or has left since \
                 (evicted, expired or cleared); nothing was cleared. GET /cache lists what is held"
            ))
            .at("ids")),
            None,
        );
    }
    if lone.is_none() && !slots.is_empty() && slot.engine.turns().is_some() {
        return (
            Err(ApiError {
                retry_after: false,
                param: None,
                code: 501,
                kind: "not_supported_error",
                message: "this engine's slots take turns, so one call clears no more than one \
                    slot: clear each with {\"kind\":\"slot\",\"slot\":N} and the prompt cache \
                    with {\"kind\":\"prompt\"}"
                    .to_owned(),
            }),
            None,
        );
    }
    let drained = match &prompts {
        Prompts::No => Ok(Drained::default()),
        Prompts::Unpinned => slot.clear_cache(Which::Unpinned),
        Prompts::Everything => slot.clear_cache(Which::Everything),
        Prompts::Ids(ids) => slot.clear_cache(Which::Ids(ids)),
    };
    let drained = match drained {
        Ok(d) => d,
        Err(e) => return (Err(engine_error(&e)), Some(e)),
    };
    let mut erased = Vec::new();
    for &i in &slots {
        // The engine thread selected the lone slot as its action's rules
        // say (off the engine when the slots take turns).
        let done = if lone.is_some() {
            slot.erase()
        } else {
            slot.select(i).and_then(|()| slot.erase())
        };
        match done {
            Ok(n) => erased.push((i, n)),
            Err(e) => return (Err(engine_error(&e)), Some(e)),
        }
    }
    let mut cleared: Vec<Value> = drained
        .dropped
        .iter()
        .map(|d| {
            json!({
                "id": format!("p{}", d.id),
                "kind": "prompt",
                "name": d.name,
                "pinned": d.pinned,
                "tokens": d.tokens,
                "bytes": d.bytes,
            })
        })
        .collect();
    cleared.extend(erased.iter().filter(|&&(_, n)| n > 0).map(|&(i, n)| {
        json!({
            "id": format!("s{i}"),
            "kind": "slot",
            "slot": i,
            "tokens": n,
            "bytes": Value::Null,
        })
    }));
    let host_bytes: u64 = drained.dropped.iter().map(|d| d.bytes).sum();
    let positions: usize = erased.iter().map(|&(_, n)| n).sum();
    (
        Ok(json!({
            "cleared": cleared,
            "freed": { "host_bytes": host_bytes, "slot_positions": positions },
            "left_pinned": drained.spared_pinned,
            "orphaned": drained.orphaned,
            "gave_back": Value::Null,
            "timings": { "clear_ms": ms_since(t0) },
        })),
        None,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::{Value, json};

    use super::{Selector, job, render};
    use crate::MockEngine;
    use crate::cachepolicy::GIVEBACK_WIRED;
    use crate::engine::Saved;
    use crate::genloop::Slot;
    use crate::media::Held;
    use crate::promptcache::{Naming, Parent};
    use crate::sched::Use;
    use crate::worker::{CacheView, SlotHeld};

    /// `gave_back` is `null` because no seat returns K/V pages to a pool: [`super::job`] states no
    /// figure for it. The day a seat does (`GIVEBACK_WIRED` true), the test build stops here until
    /// the clear reads the pages the seat gave back, so the answer never keeps stating `null` for a
    /// figure it has.
    #[test]
    fn gave_back_is_null_until_a_seat_gives_pages_back() {
        const {
            assert!(
                !GIVEBACK_WIRED,
                "a seat gives K/V pages back: POST /cache/clear's `gave_back` must carry them (cacheapi::job)"
            );
        }
    }

    fn slot() -> Slot {
        Slot::with_slots(Box::new(MockEngine::new(64).with_cache_ram(1 << 20)), 1)
    }

    /// The mock's state of `ids`, as a snapshot of an engine that holds them.
    fn saved(slot: &mut Slot, ids: &[u32]) -> (Held, Arc<dyn Saved>) {
        slot.engine.reset().expect("reset");
        slot.engine.prefill(ids).expect("prefill");
        (
            Held::from(ids.to_vec()),
            slot.engine.snapshot().expect("snapshot"),
        )
    }

    fn named(slot: &mut Slot, name: &str, parent: Option<&str>, ids: &[u32]) -> u64 {
        let (held, state) = saved(slot, ids);
        let parent = parent.map(|p| Parent {
            name: p.to_owned(),
            id: slot.cache_id_of(p),
        });
        let naming = Naming {
            name: name.to_owned(),
            parent,
            overwrite: false,
        };
        slot.keep_named(held, state, naming, 0.0, true)
            .unwrap_or_else(|r| panic!("{r}"))
    }

    /// [`named`] by the way a state whose copy runs is kept ([`Slot::keep_named_pending`]).
    fn named_in_flight(slot: &mut Slot, name: &str, ids: &[u32]) -> u64 {
        slot.engine.reset().expect("reset");
        slot.engine.prefill(ids).expect("prefill");
        let pending = slot.engine.snapshot_begin().expect("begin");
        let naming = Naming {
            name: name.to_owned(),
            parent: None,
            overwrite: false,
        };
        slot.keep_named_pending(Held::from(ids.to_vec()), pending, naming, 0.0)
            .unwrap_or_else(|r| panic!("{r}"))
    }

    fn unnamed(slot: &mut Slot, ids: &[u32]) {
        let (held, state) = saved(slot, ids);
        slot.seed_cache(held, state);
    }

    /// A cache of four states: the unpinned `p0` and `p3`, and the named `base` (`p1`) and its
    /// extension `child` (`p2`), which the extension did not replace.
    fn four() -> Slot {
        let mut slot = slot();
        unnamed(&mut slot, &[1, 2, 3, 4]);
        named(&mut slot, "base", None, &[10, 11, 12]);
        named(&mut slot, "child", Some("base"), &[10, 11, 12, 13]);
        unnamed(&mut slot, &[20, 21]);
        slot
    }

    fn run(slot: &mut Slot, sel: Selector) -> Value {
        match job(slot, sel, None) {
            (Ok(v), None) => v,
            (Err(e), _) => panic!("{} {}", e.code, e.message),
            (_, Some(f)) => panic!("{f}"),
        }
    }

    fn cleared(v: &Value) -> Vec<&str> {
        v["cleared"]
            .as_array()
            .expect("cleared")
            .iter()
            .map(|e| e["id"].as_str().expect("id"))
            .collect()
    }

    /// What a clear leaves of the pinned states: `{"kind":"prompt"}` and `{"all":true}` drop the
    /// unpinned states and say how many pinned ones they left, `names` and `ids` drop a pinned
    /// state named (its child staying, and named as orphaned), `{"all":true,"pinned":true}` drops
    /// everything, and a name that is not there is a 404 that dropped nothing. Mutants: the pinned
    /// states cleared by `kind` or `all`, the spared count dropped, the orphans not named, an
    /// unknown name passed over.
    #[test]
    fn a_clear_leaves_the_pinned_caches_unless_they_are_named() {
        let mut slot = four();
        let v = run(&mut slot, Selector::Prompt);
        assert_eq!(cleared(&v), ["p0", "p3"], "{v}");
        assert_eq!(v["cleared"][0]["pinned"], false);
        assert_eq!(v["cleared"][0]["name"], Value::Null);
        assert_eq!(
            (&v["left_pinned"], &v["orphaned"]),
            (&json!(2), &json!([])),
            "{v}"
        );
        let held: Vec<_> = slot.cache_states().2.iter().map(|e| e.id).collect();
        assert_eq!(held, [1, 2]);

        let v = run(&mut slot, Selector::All { pinned: false });
        assert_eq!(cleared(&v), Vec::<&str>::new(), "{v}");
        assert_eq!(v["left_pinned"], 2, "{v}");
        assert_eq!(slot.cache_states().2.len(), 2);

        // Unknown name, with a known one beside it: a 404, nothing dropped.
        let (r, f) = job(
            &mut slot,
            Selector::Ids {
                prompts: Vec::new(),
                names: vec!["base".to_owned(), "nope".to_owned()],
                slots: Vec::new(),
            },
            None,
        );
        let e = r.expect_err("no cache of that name");
        assert_eq!(
            (e.code, e.param, f.is_none()),
            (404, Some("names".to_owned()), true),
            "{}",
            e.message
        );
        assert!(e.message.contains("\"nope\""), "{}", e.message);
        assert_eq!(
            slot.cache_states().2.len(),
            2,
            "base was dropped by the clear that named nope"
        );

        // By name: the parent goes, the child stays and is named.
        let v = run(
            &mut slot,
            Selector::Ids {
                prompts: Vec::new(),
                names: vec!["base".to_owned()],
                slots: Vec::new(),
            },
        );
        assert_eq!(cleared(&v), ["p1"], "{v}");
        assert_eq!(
            (&v["cleared"][0]["name"], &v["cleared"][0]["pinned"]),
            (&json!("base"), &json!(true))
        );
        assert_eq!(
            (&v["left_pinned"], &v["orphaned"]),
            (&json!(0), &json!(["child"])),
            "{v}"
        );
        let rest = slot.cache_states().2;
        assert_eq!(rest.len(), 1);
        assert_eq!(
            (rest[0].name.as_deref(), rest[0].parent_alive),
            (Some("child"), Some(false))
        );

        // By id, a pinned one: the same.
        let v = run(
            &mut slot,
            Selector::Ids {
                prompts: vec![2],
                names: Vec::new(),
                slots: Vec::new(),
            },
        );
        assert_eq!(cleared(&v), ["p2"], "{v}");
        assert_eq!(slot.cache_states().2.len(), 0);

        // Everything, pinned too.
        let mut slot = four();
        let v = run(&mut slot, Selector::All { pinned: true });
        assert_eq!(cleared(&v), ["p0", "p1", "p2", "p3"], "{v}");
        assert_eq!(
            (&v["left_pinned"], slot.cache_states().2.len()),
            (&json!(0), 0)
        );
        assert_eq!(
            v["freed"]["host_bytes"],
            4 * 16 + 4 * (4 + 3 + 4 + 2),
            "{v}"
        );
    }

    fn parsed(body: &str) -> Result<Selector, super::ApiError> {
        let req = crate::http::Request {
            body: body.as_bytes().to_vec(),
            ..crate::api::closing()
        };
        super::selector(&req, 2)
    }

    /// What a body selects: `pinned` rides with `all` alone and is a boolean, a name is a valid
    /// name, `names` joins `ids` in one selector and never `all` or `kind`, and each is listed
    /// once. Mutants: `pinned` ignored on `all`, `pinned` accepted beside `kind`, `names` not
    /// counted as a selector, a name not checked.
    #[test]
    fn a_body_selects_by_all_pinned_kind_ids_and_names() {
        let sel = |b: &str| parsed(b).unwrap_or_else(|e| panic!("{b}: {}", e.message));
        assert!(matches!(
            sel(r#"{"all":true}"#),
            Selector::All { pinned: false }
        ));
        assert!(matches!(
            sel(r#"{"all":true,"pinned":false}"#),
            Selector::All { pinned: false }
        ));
        assert!(matches!(
            sel(r#"{"all":true,"pinned":true}"#),
            Selector::All { pinned: true }
        ));
        assert!(matches!(sel(r#"{"kind":"prompt"}"#), Selector::Prompt));
        let Selector::Ids {
            prompts,
            names,
            slots,
        } = sel(r#"{"ids":["p2","s1","p2"],"names":["base","x y","base"]}"#)
        else {
            panic!("ids and names make one selector");
        };
        assert_eq!(
            (prompts, names, slots),
            (vec![2], vec!["base".to_owned(), "x y".to_owned()], vec![1])
        );
        let Selector::Ids {
            prompts,
            names,
            slots,
        } = sel(r#"{"names":["base"]}"#)
        else {
            panic!("names alone are a selector");
        };
        assert_eq!(
            (prompts, names, slots),
            (vec![], vec!["base".to_owned()], vec![])
        );
        for (body, part, param) in [
            (r#"{"pinned":true}"#, "name what to clear", "all"),
            (
                r#"{"kind":"prompt","pinned":true}"#,
                "boolean beside 'all'",
                "pinned",
            ),
            (
                r#"{"ids":["p1"],"pinned":true}"#,
                "boolean beside 'all'",
                "pinned",
            ),
            (
                r#"{"names":["a"],"pinned":true}"#,
                "boolean beside 'all'",
                "pinned",
            ),
            (
                r#"{"all":true,"pinned":1}"#,
                "boolean beside 'all'",
                "pinned",
            ),
            (r#"{"all":true,"names":["a"]}"#, "not several", "all"),
            (r#"{"kind":"prompt","names":["a"]}"#, "not several", "all"),
            (r#"{"names":[]}"#, "at least one", "names"),
            (r#"{"names":[1]}"#, "a name is a string", "names"),
            (r#"{"names":["p4"]}"#, "spelled as an id", "names"),
            (r#"{"names":[" a"]}"#, "space", "names"),
        ] {
            let e = parsed(body)
                .err()
                .unwrap_or_else(|| panic!("{body} selected something"));
            assert_eq!(
                (e.code, e.param.as_deref()),
                (400, Some(param)),
                "{body}: {}",
                e.message
            );
            assert!(e.message.contains(part), "{body}: {}", e.message);
        }
    }

    /// A named cache made from a state whose copy still runs is pinned and listed like the
    /// others; a clear by its name lands the copy first and then drops it, so it is never left
    /// half-cleared. Mutant: the clear not landing the copies of the states it names.
    #[test]
    fn a_named_cache_whose_copy_runs_is_pinned_and_cleared_by_name() {
        let mut slot = slot();
        let id = named_in_flight(&mut slot, "late", &[7, 8, 9]);
        let listed = slot.cache_states().2;
        assert_eq!(
            listed
                .iter()
                .map(|e| (e.id, e.name.as_deref(), e.pinned))
                .collect::<Vec<_>>(),
            [(id, Some("late"), true)]
        );
        let v = run(&mut slot, Selector::Prompt);
        assert_eq!(
            (cleared(&v), &v["left_pinned"]),
            (Vec::<&str>::new(), &json!(1)),
            "{v}"
        );
        let v = run(
            &mut slot,
            Selector::Ids {
                prompts: Vec::new(),
                names: vec!["late".to_owned()],
                slots: Vec::new(),
            },
        );
        assert_eq!(cleared(&v), [format!("p{id}")], "{v}");
        assert!(slot.cache_states().2.is_empty());
    }

    /// What the listing says of a named cache: its name, its parent and whether it is still
    /// there, `pinned`, no time to live left, and bytes shared with the parent `null` where no
    /// engine says (so `own_bytes` is too), never 0; the pinned bytes beside the used ones.
    /// Mutants: `shared_bytes` 0, a pinned state with a time left, the pinned bytes unsummed.
    #[test]
    fn the_listing_shows_names_parents_and_pins_and_no_invented_bytes() {
        let mut slot = four();
        let (limit_bytes, used_bytes, entries) = slot.cache_states();
        let view = CacheView {
            limit_bytes,
            used_bytes,
            ttl: Some(Duration::from_secs(600)),
            entries,
            slots: vec![SlotHeld::default()],
        };
        let v = render(&view, &[(Use::Free, 0)], Instant::now());
        let by = |id: &str| {
            v["entries"]
                .as_array()
                .expect("entries")
                .iter()
                .find(|e| e["id"] == id)
                .unwrap_or_else(|| panic!("no {id}: {v}"))
        };
        let (plain, base, child) = (by("p0"), by("p1"), by("p2"));
        assert_eq!(
            (&plain["name"], &plain["pinned"], &plain["parent"]),
            (&Value::Null, &json!(false), &Value::Null)
        );
        assert!(
            plain["ttl_left_s"].as_f64().is_some_and(|l| l > 0.0),
            "{plain}"
        );
        assert_eq!(
            (&base["name"], &base["pinned"], &base["parent"]),
            (&json!("base"), &json!(true), &Value::Null)
        );
        assert_eq!(
            base["parent_alive"],
            Value::Null,
            "a root has no parent to be alive"
        );
        assert_eq!(
            (&child["name"], &child["parent"], &child["parent_alive"]),
            (&json!("child"), &json!("base"), &json!(true))
        );
        for e in [plain, base, child] {
            assert!(
                e["shared_bytes"].is_null() && e["own_bytes"].is_null(),
                "null, not 0: {e}"
            );
        }
        assert!(
            base["ttl_left_s"].is_null() && child["ttl_left_s"].is_null(),
            "a pin never expires: {v}"
        );
        let pinned: u64 = [base, child]
            .iter()
            .map(|e| e["bytes"].as_u64().expect("bytes"))
            .sum();
        assert_eq!(v["ram"]["pinned_bytes"], pinned, "{v}");
        assert_eq!(v["ram"]["used_bytes"], 4 * 16 + 4 * (4 + 3 + 4 + 2), "{v}");
        // The parent gone: the child says so.
        run(
            &mut slot,
            Selector::Ids {
                prompts: Vec::new(),
                names: vec!["base".to_owned()],
                slots: Vec::new(),
            },
        );
        let view = CacheView {
            entries: slot.cache_states().2,
            ..view
        };
        let v = render(&view, &[(Use::Free, 0)], Instant::now());
        let child = v["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .find(|e| e["name"] == "child")
            .expect("child");
        assert_eq!(
            (&child["parent"], &child["parent_alive"]),
            (&json!("base"), &json!(false)),
            "{child}"
        );
    }
}
