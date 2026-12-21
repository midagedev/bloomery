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
//! list shows its name, its parent and whether the parent is still there (a
//! cache a fork made ([`super::fork`]) also its children, its label and the
//! size of the conversation it keeps, never the conversation), and
//! the clear drops it only when it is selected by name or id, or with
//! `{"all":true,"pinned":true}`; `{"kind":"prompt"}` and `{"all":true}` leave
//! the pinned states and say how many.
//!
//! The tokenizer keeps one more thing of past requests: the text of each long
//! stretch a request sent, with its ids (its fragment memo), so that a
//! conversation sent again is not encoded again. It is no state with an id, so
//! `GET /cache` lists it as `fragment_memo` (its bytes against its limit, its
//! entries and what it has served; `null` where the vocabulary keeps none),
//! `{"all":true}` drops it and `freed.fragment_memo_bytes` says how much, and a
//! server whose prompt cache is off (`--cache-ram 0`) starts with it off.
//!
//! The same code serves every seat: the slots and the prompt cache are the
//! serve crate's, so a seat attaches nothing for either route.

use std::collections::HashSet;
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::{
    ApiError, State, body, engine_error, invalid, not_found, on_engine, relock, send_error,
    send_json, validate_cache_key, wrong_type,
};
use crate::engine::EngineError;
use crate::genloop::{Slot, ms_since};
use crate::http::Request;
use crate::promptcache::{Drained, Which};
use crate::sched::{Reserve, Use};
use crate::slotfile::valid_cache_name;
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
    let mut listing = render(&view, &slots, Instant::now());
    listing["fragment_memo"] = state.tok.memo_stats().map_or(Value::Null, |m| {
        json!({
            "limit_bytes": m.limit_bytes,
            "used_bytes": m.held_bytes,
            "entries": m.entries,
            "hits": m.hits,
            "hit_bytes": m.hit_bytes,
            "misses": m.misses,
        })
    });
    listing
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
        let mut entry = json!({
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
        });
        if let Some(meta) = &e.meta {
            // What a fork kept beside the state: the tree's sizes, never the
            // conversation or the ids.
            entry["label"] = json!(meta.label);
            entry["appended_tokens"] = json!(meta.appended);
            entry["message_count"] = json!(meta.messages.as_ref().map(|m| m.len()));
            entry["messages_bytes"] = json!(meta.messages_bytes);
            entry["children"] = json!(
                view.entries
                    .iter()
                    .filter(|c| c.parent.as_ref().and_then(|p| p.id) == Some(e.id))
                    .filter_map(|c| c.name.as_deref())
                    .collect::<Vec<_>>()
            );
        }
        entries.push(entry);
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
        "gave_back": view.gave_back,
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

/// The most ids, or the most names, one clear lists: a list is read, checked
/// and looked up on the engine thread while every slot is held, so its length
/// is bounded.
const LIST_MAX: usize = 4096;

/// `v`'s elements, when it is a non-empty list of at most [`LIST_MAX`].
fn listed<'a>(v: &'a Value, field: &'static str, what: &str) -> Result<&'a [Value], ApiError> {
    let list = v.as_array().filter(|a| !a.is_empty()).ok_or_else(|| {
        invalid(format!(
            "'{field}' must be a list naming at least one {what}, as GET /cache lists them"
        ))
        .at(field)
    })?;
    if list.len() > LIST_MAX {
        return Err(invalid(format!(
            "'{field}' lists {} entries, past the {LIST_MAX} one clear takes: clear in parts, \
             or name all of them with {{\"all\":true}}",
            list.len()
        ))
        .at(field));
    }
    Ok(list)
}

/// `names` as the caches it names, each once.
fn names_of(v: &Value) -> Result<Vec<String>, ApiError> {
    let bad = |what: String| invalid(what).at("names");
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for n in listed(v, "names", "cache")? {
        let Some(name) = n.as_str() else {
            return Err(bad(format!("{n}: a name is a string")));
        };
        valid_cache_name(name).map_err(|why| bad(format!("{name:?}: {why}")))?;
        if seen.insert(name) {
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

/// How an id spells its number after its letter.
enum Spelled {
    /// Digits and no leading zero: the one spelling `GET /cache` lists.
    Number(u64),
    /// A leading zero (`p007`): the number is not spelled as it is listed.
    Padded,
}

/// The number `id` spells after its letter, or `None` when what follows is no
/// number a `u64` holds.
fn number_of(id: &str) -> Option<Spelled> {
    let digits = id.get(1..).filter(|d| !d.is_empty())?;
    if !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n = digits.parse::<u64>().ok()?;
    Some(if digits.len() > 1 && digits.starts_with('0') {
        Spelled::Padded
    } else {
        Spelled::Number(n)
    })
}

/// `ids` as the prompt-cache states and the slots it names, each once.
fn ids_of(v: &Value, slots: usize) -> Result<(Vec<u64>, Vec<usize>), ApiError> {
    let bad = |what: String| invalid(what).at("ids");
    let (mut prompts, mut held) = (Vec::new(), Vec::new());
    let (mut seen_prompts, mut seen_held): (HashSet<u64>, HashSet<usize>) =
        (HashSet::new(), HashSet::new());
    for id in listed(v, "ids", "entry")? {
        let text = id.as_str().unwrap_or_default();
        let letter = text.as_bytes().first().copied();
        let number = match (letter, number_of(text)) {
            (Some(b'p' | b's'), Some(Spelled::Number(n))) => n,
            (Some(b'p' | b's'), Some(Spelled::Padded)) => {
                return Err(bad(format!(
                    "{text}: an id is spelled as GET /cache lists it, with no leading zero (p7, \
                     not p007)"
                )));
            }
            _ => {
                return Err(bad(format!(
                    "{id}: an id is \"p<n>\" (a prompt-cache state) or \"s<i>\" (a slot), \
                     as GET /cache lists them"
                )));
            }
        };
        if letter == Some(b'p') {
            if seen_prompts.insert(number) {
                prompts.push(number);
            }
            continue;
        }
        let i = usize::try_from(number)
            .ok()
            .filter(|&i| i < slots)
            .ok_or_else(|| {
                bad(format!(
                    "{text}: the server runs slots s0 to s{}",
                    slots - 1
                ))
            })?;
        if seen_held.insert(i) {
            held.push(i);
        }
    }
    Ok((prompts, held))
}

/// `POST /cache/release`: drops prompt-cache states claimed only by
/// `cache_key` (preserving one shared-prefix trunk when no other entry covers
/// it) and erases idle slots whose last writer carried `cache_key` (taking the
/// same reset path that `--kv-giveback reset` hooks). Busy slots owned by the
/// key are marked for deferred release and counted in `pending`; the route
/// never blocks on them and never returns 503 for them. Idempotent: an unknown
/// or already-released key returns 200 with zeros.
///
/// Gates: `inference` scope when API keys are set; cross-origin refusal
/// (`cross_origin_write`) when no API key is set; no loopback-only restriction.
pub(super) fn release(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = super::cross_origin_gate(!state.api_keys.is_empty(), req)
        .and_then(|()| release_key_body(req))
        .and_then(|key| super::release_on_engine(state, key));
    match r {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

/// Parses `{"cache_key": "<token>"}`, refusing unknown fields, missing/null
/// `cache_key`, wrong types, or tokens outside 1..=128 bytes of
/// `[A-Za-z0-9_-]` with a 400 naming the offending field.
fn release_key_body(req: &Request) -> Result<String, ApiError> {
    if req.body.iter().all(u8::is_ascii_whitespace) {
        return Err(invalid("cache_key is required").at("cache_key"));
    }
    let b = body(req)?;
    if let Some(k) = b.keys().find(|k| k.as_str() != "cache_key") {
        return Err(invalid(format!(
            "unknown field '{k}'; POST /cache/release takes only {{\"cache_key\":\"<token>\"}}"
        ))
        .at(k));
    }
    match b.get("cache_key") {
        None | Some(Value::Null) => Err(invalid("cache_key is required").at("cache_key")),
        Some(Value::String(s)) => {
            validate_cache_key(s)?;
            Ok(s.clone())
        }
        Some(other) => Err(wrong_type("cache_key", "a string", other)),
    }
}

/// `POST /cache/clear`: drops what the body names and answers with what went
/// and the host bytes it gave back; see [`selector`] for the body. A clear of
/// one slot that runs a request is a 503 at once, as for `/slots`' actions; a
/// clear that needs every slot (the prompt cache, `all`, several slots) waits
/// for them to fall idle with no request admitted meanwhile, and is a 503 that
/// says what still ran past [`super::RESERVE_WAIT`]. `gave_back` is the device bytes the clear's
/// resets gave back to the card's pool (`--kv-giveback reset`: the card experts a long sequence
/// demoted for its K/V pages, restored when it ends), read through the engine's own total
/// ([`crate::Engine::gave_back_bytes`]) before and after the slots are erased. It is `null`, not
/// 0, where the seat has no give-back, and 0 where it has one and the flag is off or the reset
/// owed nothing.
pub(super) fn clear(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    match clear_from(state, req, w.peer_addr()) {
        Ok(v) => send_json(w, req, 200, &v),
        Err(e) => send_error(w, req, &e),
    }
}

/// [`clear`]'s answer for a request from `peer`: the gates of the routes that
/// change the cache first ([`super::cache_write_gates`]: against a web page,
/// then against another machine; the same ones, from the same function, as
/// the cache files' save, load and delete), then the body.
fn clear_from(
    state: &State,
    req: &Request,
    peer: io::Result<SocketAddr>,
) -> Result<Value, ApiError> {
    super::cache_write_gates(!state.api_keys.is_empty(), req, peer)?;
    selector(req, state.parallel).and_then(|sel| reserve(state, sel))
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
    let what = lone.map_or(Reserve::All, Reserve::One);
    let everything = matches!(sel, Selector::All { .. });
    let mut done = on_engine(state, what, lone.is_some(), move |slot| {
        job(slot, sel, lone)
    })?;
    // The tokenizer's memo of text is not a state with an id: it goes with `all`, once the clear
    // has run, so that a clear that fails leaves it.
    done["freed"]["fragment_memo_bytes"] = match state.tok.memo_stats() {
        None => Value::Null,
        Some(_) if everything => json!(state.tok.memo_clear()),
        Some(_) => json!(0),
    };
    Ok(done)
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
            match slot.cache_ids_of(&names) {
                Ok(found) => {
                    let mut seen: HashSet<u64> = prompts.iter().copied().collect();
                    prompts.extend(found.into_iter().filter(|&id| seen.insert(id)));
                }
                Err(name) => {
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
            let prompts = if prompts.is_empty() {
                Prompts::No
            } else {
                Prompts::Ids(prompts)
            };
            (prompts, slots)
        }
    };
    if let Prompts::Ids(ids) = &prompts
        && let Some(gone) = slot.first_not_cached(ids)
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
    let gave_before = slot.engine.gave_back_bytes();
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
    // The engine's total after the resets less its total before them: what these resets gave
    // back, never the engine's life total.
    let gave_back = slot
        .engine
        .gave_back_bytes()
        .map(|after| after.saturating_sub(gave_before.unwrap_or(0)));
    let host_bytes: u64 = drained.dropped.iter().map(|d| d.bytes).sum();
    let positions: usize = erased.iter().map(|&(_, n)| n).sum();
    (
        Ok(json!({
            "cleared": cleared,
            "freed": { "host_bytes": host_bytes, "slot_positions": positions },
            "left_pinned": drained.spared_pinned,
            "orphaned": drained.orphaned,
            "gave_back": gave_back,
            "timings": { "clear_ms": ms_since(t0) },
        })),
        None,
    )
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use serde_json::{Value, json};

    use super::{Selector, job, render};
    use crate::api::testserve::{mock_config, roundtrip};
    use crate::api::{End, Server, SlotConfig, State};
    use crate::engine::Saved;
    use crate::flag::ApiKeys;
    use crate::genloop::Slot;
    use crate::media::Held;
    use crate::promptcache::{Naming, Parent};
    use crate::sched::Use;
    use crate::worker::{CacheView, SlotHeld};
    use crate::{MockEngine, MockGiveback};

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
        fill_four(&mut slot);
        slot
    }

    /// [`four`]'s states put into `slot`.
    pub(super) fn fill_four(slot: &mut Slot) {
        unnamed(slot, &[1, 2, 3, 4]);
        named(slot, "base", None, &[10, 11, 12]);
        named(slot, "child", Some("base"), &[10, 11, 12, 13]);
        unnamed(slot, &[20, 21]);
        slot.engine.reset().expect("reset");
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

    /// A one-slot slot over a mock engine with `give` for its give-back, holding six positions
    /// (past a floor of four).
    fn slot_holding_six(give: Option<MockGiveback>) -> Slot {
        let engine = MockEngine::new(64).with_cache_ram(1 << 20);
        let engine = match give {
            Some(g) => engine.with_giveback(g),
            None => engine,
        };
        let mut slot = Slot::with_slots(Box::new(engine), 1);
        slot.engine.prefill(&[1, 2, 3, 4, 5, 6]).expect("prefill");
        slot
    }

    const RESET: MockGiveback = MockGiveback::Reset {
        floor: 4,
        bytes: 4096,
    };

    /// `gave_back` of a clear is what the clear's own reset gave back: a seat with no give-back
    /// says `null` (not 0); one with it off says 0 after a sequence past the floor; one with it
    /// on says the bytes of that reset, and a second clear of what is now empty says 0, not the
    /// engine's life total, and a sequence that never passed the floor owed nothing and says 0.
    /// Mutants: `null` always; the life total (`after` with no `before` taken off, which the
    /// second clear reads as 4,096); the figure read before the erase (0 on the first clear);
    /// the flag-off engine reporting `None`.
    #[test]
    fn a_clear_reports_the_bytes_its_reset_gave_back_and_null_where_there_is_no_give_back() {
        let gave = |slot: &mut Slot| run(slot, Selector::Slot(0))["gave_back"].clone();
        assert_eq!(gave(&mut slot_holding_six(None)), Value::Null);
        assert_eq!(
            gave(&mut slot_holding_six(Some(MockGiveback::Off))),
            json!(0)
        );
        let mut slot = slot_holding_six(Some(RESET));
        assert_eq!(gave(&mut slot), json!(4096));
        assert_eq!(gave(&mut slot), json!(0), "the clear of an empty slot");
        slot.engine.prefill(&[1, 2, 3, 4, 5, 6]).expect("prefill");
        assert_eq!(
            gave(&mut slot),
            json!(4096),
            "a second long sequence, its own"
        );
        slot.engine.prefill(&[1, 2, 3]).expect("prefill");
        assert_eq!(
            gave(&mut slot),
            json!(0),
            "three positions are under the floor"
        );
    }

    /// A clear that resets nothing (the prompt cache's, no slot named) reports 0 on a seat that
    /// has a give-back and `null` on one that has none: the clear of the prompt cache changed no
    /// sequence. Mutant: the figure read as the engine's total.
    #[test]
    fn a_clear_of_the_prompt_cache_alone_gave_nothing_back() {
        let mut slot = slot_holding_six(Some(RESET));
        slot.engine
            .reset()
            .expect("a reset before the clear: the engine's total is 4,096");
        let v = run(&mut slot, Selector::Prompt);
        assert_eq!(v["gave_back"], json!(0), "{v}");
        let v = run(&mut slot_holding_six(None), Selector::Prompt);
        assert_eq!(v["gave_back"], Value::Null, "{v}");
    }

    /// Over HTTP: after a request that passes the mock's floor, `POST /cache/clear` of the slot
    /// answers the bytes its reset gave back, and the same clear again 0; a server whose engine
    /// has no give-back answers `null` and one with it off 0. Mutants: the figure not reaching
    /// the answer (`null`), the life total.
    #[test]
    fn over_http_a_clear_answers_the_bytes_the_give_back_returned() {
        let ask = r#"{"prompt":"ab ab ab ab ab","n_predict":3}"#;
        for (give, first, again) in [
            (Some(RESET), json!(4096), json!(0)),
            (Some(MockGiveback::Off), json!(0), json!(0)),
            (None, Value::Null, Value::Null),
        ] {
            let engine = MockEngine::new(64).with_cache_ram(1 << 20);
            let engine = match give {
                Some(g) => engine.with_giveback(g),
                None => engine,
            };
            let server = Server::bind_with(
                "127.0.0.1:0",
                Box::new(engine),
                mock_config(),
                SlotConfig::default(),
            )
            .expect("bind");
            let addr = server.local_addr().expect("addr");
            let (_state, _end) = server.start().expect("start");
            let case = format!("{give:?}");
            let (status, body) = roundtrip(addr, "POST", "/completion", &[], ask);
            assert_eq!(status, 200, "{case}: {body}");
            let (status, v) = post_clear(addr, r#"{"kind":"slot","slot":0}"#);
            assert_eq!(status, 200, "{case}: {v}");
            assert_eq!(v["gave_back"], first, "{case}: {v}");
            let (_, v) = post_clear(addr, r#"{"kind":"slot","slot":0}"#);
            assert_eq!(v["gave_back"], again, "{case}: the second clear: {v}");
        }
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
            gave_back: None,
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

    /// A mock server of `parallel` slots whose prompt cache `seed` filled
    /// before it started: the way a test puts a named cache in a server whose
    /// route that makes them does not exist yet.
    fn serve(
        parallel: usize,
        keys: ApiKeys,
        seed: impl FnOnce(&mut Slot),
    ) -> (SocketAddr, Arc<State>, mpsc::Receiver<End>) {
        let engine = MockEngine::new(64)
            .with_slots(parallel)
            .with_cache_ram(1 << 20);
        let mut config = mock_config();
        config.api_keys = keys;
        let slots = SlotConfig {
            parallel,
            ..SlotConfig::default()
        };
        let mut server =
            Server::bind_with("127.0.0.1:0", Box::new(engine), config, slots).expect("bind");
        seed(&mut server.slot);
        let addr = server.local_addr().expect("addr");
        let (state, ended) = server.start().expect("start");
        (addr, state, ended)
    }

    fn post_clear(addr: SocketAddr, body: &str) -> (u16, Value) {
        let (status, text) = roundtrip(addr, "POST", "/cache/clear", &[], body);
        (
            status,
            serde_json::from_str(&text).unwrap_or(Value::String(text)),
        )
    }

    /// The ids `GET /cache` lists, prompt-cache states only, with their pins.
    fn listing(addr: SocketAddr) -> Vec<(String, bool)> {
        let (status, text) = roundtrip(addr, "GET", "/cache", &[], "");
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).expect("json");
        v["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter(|e| e["kind"] == "prompt")
            .map(|e| {
                (
                    e["id"].as_str().expect("id").to_owned(),
                    e["pinned"].as_bool().expect("pinned"),
                )
            })
            .collect()
    }

    /// Over HTTP, with named caches in the server, at one slot and at two:
    /// `{"kind":"prompt"}` and `{"all":true}` leave the pinned caches and
    /// count them, `{"names":[…]}` drops one and names its child orphaned,
    /// `{"all":true,"pinned":true}` drops the rest, and an unknown name is a
    /// 404 that dropped nothing. The route reserves every slot for the
    /// all-clears, which at two slots only `Reserve::All` does. Mutants:
    /// `left_pinned` or `orphaned` left empty; `Reserve::All` as `One(0)`; the
    /// name lookup passing over an unknown name.
    #[test]
    fn over_http_a_clear_reaches_the_pinned_caches_at_one_and_two_slots() {
        for parallel in [1usize, 2] {
            let (addr, _state, _end) = serve(parallel, ApiKeys::default(), fill_four);
            let case = format!("parallel {parallel}");
            let ids = |addr| -> Vec<String> { listing(addr).into_iter().map(|e| e.0).collect() };
            assert_eq!(ids(addr), ["p0", "p1", "p2", "p3"], "{case}");
            assert_eq!(
                listing(addr).iter().map(|e| e.1).collect::<Vec<_>>(),
                [false, true, true, false],
                "{case}"
            );

            let (status, v) = post_clear(addr, r#"{"kind":"prompt"}"#);
            assert_eq!(status, 200, "{case}: {v}");
            assert_eq!(cleared(&v), ["p0", "p3"], "{case}: {v}");
            assert_eq!((&v["left_pinned"], &v["orphaned"]), (&json!(2), &json!([])));
            let (_, v) = post_clear(addr, r#"{"all":true}"#);
            assert_eq!(cleared(&v), Vec::<&str>::new(), "{case}: {v}");
            assert_eq!(v["left_pinned"], 2, "{case}: {v}");
            assert_eq!(ids(addr), ["p1", "p2"], "{case}");

            let (status, v) = post_clear(addr, r#"{"names":["base","nope"]}"#);
            assert_eq!(status, 404, "{case}: {v}");
            assert_eq!(v["error"]["param"], "names", "{case}: {v}");
            assert_eq!(ids(addr), ["p1", "p2"], "{case}: nothing was cleared");

            let (status, v) = post_clear(addr, r#"{"names":["base"]}"#);
            assert_eq!(status, 200, "{case}: {v}");
            assert_eq!(cleared(&v), ["p1"], "{case}: {v}");
            assert_eq!(
                (&v["left_pinned"], &v["orphaned"]),
                (&json!(0), &json!(["child"])),
                "{case}: {v}"
            );
            let (_, v) = post_clear(addr, r#"{"all":true,"pinned":true}"#);
            assert_eq!(cleared(&v), ["p2"], "{case}: {v}");
            assert!(ids(addr).is_empty(), "{case}");
        }
    }

    fn metric(addr: SocketAddr, name: &str) -> f64 {
        let (status, text) = roundtrip(addr, "GET", "/metrics", &[], "");
        assert_eq!(status, 200, "{text}");
        text.lines()
            .find_map(|l| l.strip_prefix(&format!("llamacpp:{name} ")))
            .unwrap_or_else(|| panic!("no {name} in {text}"))
            .trim()
            .parse()
            .expect("a number")
    }

    fn slot_positions(addr: SocketAddr) -> Vec<u64> {
        let (status, text) = roundtrip(addr, "GET", "/slots", &[], "");
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).expect("json");
        v.as_array()
            .expect("slots")
            .iter()
            .map(|s| s["n_past"].as_u64().expect("n_past"))
            .collect()
    }

    /// After `{"all":true}` every slot says it holds nothing, on `GET /slots`
    /// and on `GET /metrics` (`kv_cache_tokens`, the usage ratio), at one
    /// slot and at two: the slots the clear erased are published as the
    /// erase of one slot is. Two different prompts fill both slots of the
    /// two-slot server. Mutants: the all-slots arm not publishing; only slot 0
    /// erased or published.
    #[test]
    fn a_clear_of_everything_leaves_slots_and_metrics_at_zero() {
        for parallel in [1usize, 2] {
            let (addr, _state, _end) = serve(parallel, ApiKeys::default(), |_| {});
            let case = format!("parallel {parallel}");
            for prompt in ["ab ab ab ab ab", "xyz xyz xyz xyz"] {
                let ask = format!(r#"{{"prompt":"{prompt}","n_predict":3}}"#);
                let (status, body) = roundtrip(addr, "POST", "/completion", &[], &ask);
                assert_eq!(status, 200, "{case}: {body}");
            }
            let before = slot_positions(addr);
            assert_eq!(before.len(), parallel, "{case}");
            assert!(
                before.iter().all(|&n| n > 0),
                "{case}: every slot holds its request's positions: {before:?}"
            );
            let sum: u64 = before.iter().sum();
            assert_eq!(metric(addr, "kv_cache_tokens"), sum as f64, "{case}");
            assert!(metric(addr, "kv_cache_usage_ratio") > 0.0, "{case}");

            let (status, v) = post_clear(addr, r#"{"all":true}"#);
            assert_eq!(status, 200, "{case}: {v}");
            assert_eq!(slot_positions(addr), vec![0; parallel], "{case}: /slots");
            assert_eq!(metric(addr, "kv_cache_tokens"), 0.0, "{case}: /metrics");
            assert_eq!(metric(addr, "kv_cache_usage_ratio"), 0.0, "{case}");
        }
    }

    /// With no API key the clear answers a loopback peer alone, as
    /// `/shutdown` does, and refuses any other with the same 403 before it
    /// reads the body or touches the cache; with keys the peer does not
    /// matter. Mutants: the gate not run; the gate run for a keyed server;
    /// the body read first.
    #[test]
    fn a_clear_without_a_key_is_looped_back_only() {
        let lan =
            || -> std::io::Result<SocketAddr> { Ok(SocketAddr::from(([192, 168, 1, 5], 40000))) };
        let near =
            || -> std::io::Result<SocketAddr> { Ok(SocketAddr::from(([127, 0, 0, 1], 40000))) };
        let req = |body: &str| crate::http::Request {
            body: body.as_bytes().to_vec(),
            ..crate::api::closing()
        };
        let (addr, state, _end) = serve(1, ApiKeys::default(), fill_four);
        let e = super::clear_from(&state, &req(r#"{"all":true,"pinned":true}"#), lan())
            .expect_err("a LAN peer");
        assert_eq!(
            (e.code, e.kind, e.message.as_str()),
            (
                403,
                "permission_error",
                "changing the cache is accepted only from this machine (a loopback peer) while \
                 the server has no API key (--api-key)"
            )
        );
        assert_eq!(listing(addr).len(), 4, "nothing was cleared");
        let e = super::clear_from(
            &state,
            &req("not json"),
            Ok(SocketAddr::from(([10, 0, 0, 2], 1))),
        )
        .expect_err("refused before the body is read");
        assert_eq!(e.code, 403, "{}", e.message);
        let v = super::clear_from(&state, &req(r#"{"kind":"prompt"}"#), near())
            .unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(cleared(&v), ["p0", "p3"], "{v}");

        let mut keys = ApiKeys::default();
        keys.add("--api-key", "sk-test").expect("a key");
        let (addr, state, _end) = serve(1, keys, fill_four);
        let v = super::clear_from(&state, &req(r#"{"kind":"prompt"}"#), lan())
            .unwrap_or_else(|e| panic!("a key is the gate, not the peer: {}", e.message));
        assert_eq!(cleared(&v), ["p0", "p3"], "{v}");
        let (status, _) = post_clear(addr, r#"{"kind":"prompt"}"#);
        assert_eq!(status, 401, "no key: the key check refuses first");
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/cache/clear",
            &[("Authorization", "Bearer sk-test")],
            r#"{"all":true,"pinned":true}"#,
        );
        assert_eq!(status, 200, "{text}");
    }

    /// A list is capped at 4,096 ids or names (a 400 naming the cap, the
    /// list's field and its length), the cap itself passes, an id is spelled
    /// as `GET /cache` lists it (`p7`, never `p007` or `p07`, a 400 saying
    /// so), and a repeated entry counts once. Mutants: the cap off by one or
    /// gone for names or for ids; a padded id read as its number.
    #[test]
    fn a_list_has_a_cap_and_an_id_one_spelling() {
        let list = |field: &str, n: usize, item: fn(usize) -> String| {
            let body = format!(
                r#"{{"{field}":[{}]}}"#,
                (0..n).map(item).collect::<Vec<_>>().join(",")
            );
            parsed(&body)
        };
        let id = |i: usize| format!(r#""p{i}""#);
        let name = |i: usize| format!(r#""n{i}""#);
        for (field, item) in [("ids", id as fn(usize) -> String), ("names", name)] {
            let Selector::Ids { prompts, names, .. } =
                list(field, 4096, item).unwrap_or_else(|e| panic!("{field}: {}", e.message))
            else {
                panic!("a selector");
            };
            assert_eq!(prompts.len() + names.len(), 4096, "{field}");
            let e = list(field, 4097, item).expect_err("one past the cap");
            assert_eq!((e.code, e.param.as_deref()), (400, Some(field)), "{field}");
            assert!(
                e.message.contains("4097") && e.message.contains("4096"),
                "{field}: {}",
                e.message
            );
        }
        let Selector::Ids { prompts, .. } =
            parsed(r#"{"ids":["p7","p7","p9"]}"#).unwrap_or_else(|e| panic!("{}", e.message))
        else {
            panic!("a selector");
        };
        assert_eq!(prompts, [7, 9]);
        for padded in ["p007", "p00", "p01", "s01"] {
            let e = parsed(&format!(r#"{{"ids":["{padded}"]}}"#))
                .err()
                .unwrap_or_else(|| panic!("{padded} was accepted"));
            assert_eq!((e.code, e.param.as_deref()), (400, Some("ids")), "{padded}");
            assert!(
                e.message.contains("leading zero"),
                "{padded}: {}",
                e.message
            );
        }
        for ok in ["p0", "p7", "s0", "s1"] {
            assert!(parsed(&format!(r#"{{"ids":["{ok}"]}}"#)).is_ok(), "{ok}");
        }
        for bad in [
            "P7",
            "p",
            "p-1",
            "p1.5",
            "q3",
            " p3",
            "p99999999999999999999999",
        ] {
            let e = parsed(&format!(r#"{{"ids":["{bad}"]}}"#))
                .err()
                .unwrap_or_else(|| panic!("{bad} was accepted"));
            assert_eq!(e.code, 400, "{bad}");
        }
    }

    /// A clear that names states that are not there says which, the first in
    /// the order the body gave, as a 404 on `ids` or `names`, and drops
    /// nothing, the ones that are there included. Mutants: the lookup naming
    /// the last missing id or name, or the first of the cache's order.
    #[test]
    fn a_clear_names_the_first_id_and_name_that_is_not_there() {
        let mut slot = four();
        let ask = |slot: &mut Slot, prompts: Vec<u64>, names: Vec<&str>| {
            let (r, f) = job(
                slot,
                Selector::Ids {
                    prompts,
                    names: names.into_iter().map(str::to_owned).collect(),
                    slots: Vec::new(),
                },
                None,
            );
            assert!(f.is_none());
            r.expect_err("something named is not there")
        };
        let e = ask(&mut slot, vec![1, 77, 3, 88], vec![]);
        assert_eq!((e.code, e.param.as_deref()), (404, Some("ids")));
        assert!(
            e.message.starts_with("p77 is not in the prompt cache"),
            "{}",
            e.message
        );
        let e = ask(&mut slot, vec![], vec!["child", "nope1", "base", "nope2"]);
        assert_eq!((e.code, e.param.as_deref()), (404, Some("names")));
        assert!(e.message.contains("\"nope1\""), "{}", e.message);
        assert_eq!(slot.cache_states().2.len(), 4, "nothing was cleared");
    }
}

/// The bound on the wait of an action on every slot.
#[cfg(test)]
#[path = "cacheapi_wait_tests.rs"]
mod wait_tests;

/// The routes that change state against a web page's `Origin`.
#[cfg(test)]
#[path = "cacheapi_origin_tests.rs"]
mod origin_tests;

/// The running give-back total `GET /cache` carries.
#[cfg(test)]
#[path = "cacheapi_giveback_tests.rs"]
mod giveback_tests;

/// The tokenizer's memo of text, in `GET /cache` and in an `all` clear.
#[cfg(test)]
#[path = "cacheapi_memo_tests.rs"]
mod memo_tests;

/// Session cache release (`cache_key` and `POST /cache/release`).
#[cfg(test)]
#[path = "cacheapi_release_tests.rs"]
mod release_tests;
