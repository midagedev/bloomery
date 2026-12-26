//! `POST /cache/fork` and the `cache` field of the chat routes, bloomery's own:
//! a named cache made from a prompt once, and requests that start from it by
//! name.
//!
//! A bulk job sends one long prefix (instructions, examples, even example
//! images) and many short items over it. The prefix is run once and kept
//! under a name ([`post`]); each item then names it (`"cache": "name"`,
//! [`resolve`]) and pays for its own rows alone. A fork can start from another
//! cache, so base, base with examples, and base with examples and the task are
//! three forks; appending is a fork with more text. Nothing edits a cache.
//!
//! The work is split as every route's is. This file runs on the HTTP threads:
//! the body, the checks that need no engine (a name, a parent, the rendered
//! ids against the parent's, the bounds), the wait for a slot, and the answer.
//! The engine thread's half is [`crate::genloop::forkjob`]: the fork on one
//! reserved slot, and the check that a request that named its cache found its
//! rows after reuse, which ends the request by name before any prompt call
//! when it did not. An explicit `cache` is never a silent full prefill.
//!
//! What a fork keeps beside its state is [`NamedMeta`]: the ids it holds and
//! the conversation that made them, which a request by name reads from the
//! view the engine thread publishes ([`crate::worker::CacheView`]), never
//! from the engine. `GET /cache` lists the tree and the sizes and never the
//! messages or the ids.

use std::io;
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::{
    ApiError, Client, JSON, RETRY_AFTER_SECS, State, Step, body, cache_write_gates, chat_input,
    default_params, engine_error, error_body, invalid, on_engine_steps, path, relock,
};
use crate::engine::Sampler;
use crate::genloop::forkjob::{
    CacheAsk, ForkFail, ForkFrom, ForkJob, Forked, Forking, MESSAGES_MAX_BYTES, Refusal, too_long,
};
use crate::genloop::{self, GenParams, Slot};
use crate::http::{self, Request};
use crate::media::{Held, Prompt, common_prefix};
use crate::promptcache::NamedMeta;
use crate::sched::{RESERVE_WAIT, Reserve};
use crate::slotfile::{cache_name_key, valid_cache_name};

/// How long a fork waits for a free slot before the 503 that names it
/// (`cache_busy`): the bound an action on every slot waits ([`RESERVE_WAIT`]),
/// since a request that runs holds its slot for as long as it generates.
pub(super) const FORK_WAIT: Duration = RESERVE_WAIT;

/// The pause between two tries of a fork for a free slot.
const POLL: Duration = Duration::from_millis(20);

/// The longest label a fork carries, in bytes.
const LABEL_MAX: usize = 256;

/// The fields a fork's body may carry.
const FIELDS: [&str; 7] = [
    "name",
    "from",
    "append",
    "label",
    "overwrite",
    "tools",
    "chat_template_kwargs",
];

// ---------------------------------------------------------------- errors

/// An answer's error: [`ApiError`] and the fields of the error object that
/// say more than its message (`first_diff_pos`, `entry_tokens`). `ApiError`
/// itself has no place for them and many literals, so a cache's errors that
/// carry numbers are written here.
pub(super) struct CacheError {
    pub(super) api: ApiError,
    pub(super) extra: Vec<(&'static str, Value)>,
}

impl From<ApiError> for CacheError {
    fn from(api: ApiError) -> CacheError {
        CacheError {
            api,
            extra: Vec::new(),
        }
    }
}

impl CacheError {
    fn new(code: u16, kind: &'static str, message: impl Into<String>) -> CacheError {
        ApiError {
            retry_after: false,
            param: None,
            code,
            kind,
            message: message.into(),
        }
        .into()
    }

    fn retry(mut self) -> CacheError {
        self.api.retry_after = true;
        self
    }

    fn at(mut self, param: &str) -> CacheError {
        self.api = self.api.at(param);
        self
    }

    fn with(mut self, key: &'static str, v: impl Into<Value>) -> CacheError {
        self.extra.push((key, v.into()));
        self
    }

    /// The error object, `{"error": {...}}`.
    fn body(&self) -> Value {
        let mut v = self.api.body();
        for (k, x) in &self.extra {
            v["error"][*k] = x.clone();
        }
        v
    }
}

impl From<Refusal> for CacheError {
    fn from(r: Refusal) -> CacheError {
        let extra = r.extra.clone();
        CacheError {
            api: named_refusal(r),
            extra,
        }
    }
}

/// The engine thread's refusal as an answer.
pub(super) fn named_refusal(r: Refusal) -> ApiError {
    // The field the refusal is about: the fork's `name`, a request's `cache`, nothing for the
    // refusals of the server's state (a full cache, a busy board, a slot with no prompt).
    let param = match r.code {
        "cache_name_invalid" | "cache_exists" => Some("name"),
        "cache_too_long" => Some("append"),
        "cache_lost" | "cache_unavailable" | "cache_not_found" | "cache_miss" => Some("cache"),
        _ => None,
    };
    ApiError {
        retry_after: r.retry_after,
        param: param.map(str::to_owned),
        code: r.status,
        kind: r.code,
        message: r.message,
    }
}

/// An error answer: the error object and the `Retry-After` of a retriable one.
pub(super) fn send(w: &mut TcpStream, req: &Request, e: &CacheError) -> io::Result<bool> {
    write(w, req, e, e.body())
}

/// [`send`] in Anthropic's envelope, whose error object has no `param`, as the
/// route's own errors have none.
pub(super) fn send_anthropic(w: &mut TcpStream, req: &Request, e: &CacheError) -> io::Result<bool> {
    let mut object = error_body(e.api.code, e.api.kind, &e.api.message)["error"].clone();
    for (k, x) in &e.extra {
        object[*k] = x.clone();
    }
    write(w, req, e, json!({ "type": "error", "error": object }))
}

fn write(w: &mut TcpStream, req: &Request, e: &CacheError, v: Value) -> io::Result<bool> {
    let retry = [("Retry-After", RETRY_AFTER_SECS.to_owned())];
    let headers: &[(&str, String)] = if e.api.retry_after { &retry } else { &[] };
    http::respond(w, req, e.api.code, JSON, headers, v.to_string().as_bytes())?;
    Ok(true)
}

// ---------------------------------------------------------------- the view

/// The refusal of a server that holds no prompt cache (a seat without one, or
/// `--cache-ram 0`): a 501 in the words of the flag's own refusal
/// ([`crate::cachepolicy`]), before any engine work. The seat's name is the
/// model's alias.
fn cache_is_on(state: &State) -> Result<(), CacheError> {
    if relock(&state.shared.stats).cache.limit_bytes > 0 {
        return Ok(());
    }
    Err(CacheError::new(
        501,
        "cache_unsupported",
        format!(
            "this server holds no prompt cache: the {} seat runs no prompt_cache \
             (docs/support.tsv: prompt_cache missing), or --cache-ram is 0",
            state.alias
        ),
    ))
}

/// A named cache as the published view lists it.
struct Found {
    id: u64,
    tokens: usize,
    meta: Option<Arc<NamedMeta>>,
}

/// The cache named `name` in the view the engine thread publishes, or a 404
/// that says what is there: a name that differs in letter case only, and where
/// the list is.
fn lookup(state: &State, name: &str, param: &str) -> Result<Found, CacheError> {
    let stats = relock(&state.shared.stats);
    let named = |e: &&crate::promptcache::Listed| e.name.as_deref() == Some(name);
    if let Some(e) = stats.cache.entries.iter().find(named) {
        return Ok(Found {
            id: e.id,
            tokens: e.tokens,
            meta: e.meta.clone(),
        });
    }
    let key = cache_name_key(name);
    let close = stats
        .cache
        .entries
        .iter()
        .filter_map(|e| e.name.as_deref())
        .find(|n| cache_name_key(n) == key);
    let hint = close.map_or(String::new(), |n| format!(" (a cache named {n:?} is held)"));
    Err(CacheError::new(
        404,
        "cache_not_found",
        format!(
            "no cache is named {name:?}{hint}: it was never made or has been cleared since; \
             GET /cache lists what is held"
        ),
    )
    .at(param))
}

// ---------------------------------------------------------------- POST /cache/fork

/// The body of a fork.
struct ForkBody {
    name: String,
    from: Src,
    append: Append,
    label: Option<String>,
    overwrite: bool,
    render: Map<String, Value>,
}

/// Where the fork's parent is, as the body says.
enum Src {
    Nothing,
    Name(String),
    Slot(usize),
}

/// What the fork appends.
enum Append {
    Nothing,
    Messages(Vec<Value>),
    Prompt(String),
}

const SHAPE: &str = "a fork's body is {\"name\": str, \"from\": str | {\"slot\": i} | null, \
    \"append\": {\"messages\": [...]} | {\"prompt\": str}, \"label\": str, \"overwrite\": bool}";

fn bad(message: impl Into<String>, param: &str) -> CacheError {
    CacheError::from(invalid(message).at(param))
}

fn parse(state: &State, req: &Request) -> Result<ForkBody, CacheError> {
    let b = body(req)?;
    if let Some(k) = b.keys().find(|k| !FIELDS.contains(&k.as_str())) {
        return Err(bad(format!("unknown field '{k}'; {SHAPE}"), k));
    }
    let given = |k: &str| b.get(k).filter(|v| !v.is_null());
    let name = match given("name") {
        Some(Value::String(n)) => n.clone(),
        Some(v) => {
            return Err(bad(format!("'name' must be a string, not {v}"), "name"));
        }
        None => return Err(bad(format!("'name' is required; {SHAPE}"), "name")),
    };
    valid_cache_name(&name).map_err(|why| {
        CacheError::new(
            400,
            "cache_name_invalid",
            format!("cache_name_invalid: {name:?}: {why}"),
        )
        .at("name")
    })?;
    let from = match given("from") {
        None => Src::Nothing,
        Some(Value::String(n)) => {
            valid_cache_name(n).map_err(|why| {
                CacheError::new(
                    400,
                    "cache_name_invalid",
                    format!("cache_name_invalid: {n:?}: {why}"),
                )
                .at("from")
            })?;
            Src::Name(n.clone())
        }
        Some(Value::Object(o)) if o.len() == 1 && o.contains_key("slot") => {
            match o["slot"].as_u64().map(usize::try_from) {
                Some(Ok(i)) if i < state.parallel => Src::Slot(i),
                _ => {
                    return Err(bad(
                        format!(
                            "'from.slot' must be a slot number, 0 to {}, not {}",
                            state.parallel - 1,
                            o["slot"]
                        ),
                        "from",
                    ));
                }
            }
        }
        Some(v) => {
            return Err(bad(
                format!("'from' must be a cache's name or {{\"slot\": i}}, not {v}"),
                "from",
            ));
        }
    };
    let append = match given("append") {
        None => Append::Nothing,
        Some(Value::Object(o)) if o.len() == 1 => match (o.get("messages"), o.get("prompt")) {
            (Some(Value::Array(ms)), _) if !ms.is_empty() => Append::Messages(ms.clone()),
            (_, Some(Value::String(p))) if !p.is_empty() => Append::Prompt(p.clone()),
            _ => {
                return Err(bad(
                    "'append' must be {\"messages\": [..., at least one]} or {\"prompt\": a \
                     non-empty string}",
                    "append",
                ));
            }
        },
        Some(v) => {
            return Err(bad(
                format!("'append' must be an object with 'messages' or 'prompt', not {v}"),
                "append",
            ));
        }
    };
    let label = match given("label") {
        None => None,
        Some(Value::String(l)) if l.len() <= LABEL_MAX => Some(l.clone()),
        Some(Value::String(l)) => {
            return Err(bad(
                format!(
                    "'label' is {} bytes, past the {LABEL_MAX} it may be",
                    l.len()
                ),
                "label",
            ));
        }
        Some(v) => return Err(bad(format!("'label' must be a string, not {v}"), "label")),
    };
    let overwrite = match given("overwrite") {
        None => false,
        Some(Value::Bool(o)) => *o,
        Some(v) => {
            return Err(bad(
                format!("'overwrite' must be a boolean, not {v}"),
                "overwrite",
            ));
        }
    };
    let mut render = Map::new();
    for key in ["tools", "chat_template_kwargs"] {
        if let Some(v) = given(key) {
            render.insert(key.to_owned(), v.clone());
        }
    }
    Ok(ForkBody {
        name,
        from,
        append,
        label,
        overwrite,
        render,
    })
}

/// `POST /cache/fork`: see the module's text and [`plan`]. The answer is the
/// cache made.
pub(super) fn post(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let client = Client::of(os::try_clone(w)?, req);
    match fork_from(state, req, w.peer_addr(), client) {
        Ok(v) => super::send_json(w, req, 200, &v),
        Err(e) => send(w, req, &e),
    }
}

/// [`post`]'s answer for a request from `peer`: the gates of the routes that
/// change the cache first ([`cache_write_gates`]: the one function every writing cache route runs,
/// against a web page, then against another machine), then the body.
pub(super) fn fork_from(
    state: &State,
    req: &Request,
    peer: io::Result<SocketAddr>,
    client: Arc<Client>,
) -> Result<Value, CacheError> {
    cache_write_gates(!state.api_keys.is_empty(), req, peer)?;
    let parsed = parse(state, req)?;
    cache_is_on(state)?;
    let job = plan(state, parsed, client)?;
    reserve(state, job)
}

/// The fork's prompt, rendered and checked against what is known without the
/// engine: the parent is a cache that is there, the rendered ids start with
/// the parent's, the whole fits the context, and the conversation fits the
/// bound the caches keep it in.
fn plan(state: &State, b: ForkBody, client: Arc<Client>) -> Result<ForkJob, CacheError> {
    let parent = match &b.from {
        Src::Name(n) => Some(lookup(state, n, "from")?),
        _ => None,
    };
    if let (Src::Name(_), Append::Nothing) = (&b.from, &b.append) {
        return Err(bad(
            "a fork from a named cache needs something to append: with nothing it would be the \
             same state under another name",
            "append",
        ));
    }
    if let (Src::Nothing, Append::Nothing) = (&b.from, &b.append) {
        return Err(bad(
            "a fork needs a parent ('from') or something to append ('append')",
            "from",
        ));
    }
    let mut p: GenParams = default_params(state);
    p.n_predict = 0;
    p.stream = false;
    p.cache_prompt = true;
    // Nothing is generated: the prompt runs greedy, with no draw to seed.
    p.sampling.temperature = 0.0;
    let ctx_max = state.info.ctx_max;
    let named = |what: &str| -> CacheError {
        CacheError::new(
            409,
            "cache_no_messages",
            format!(
                "the parent keeps no messages (it was made from {what}), so messages cannot \
                 follow it: append a prompt, or send the whole conversation to a request with \
                 {{\"cache\": {{\"name\": ..., \"require\": true}}}}"
            ),
        )
        .at("append")
    };
    // The ids of an appended prompt, held to the seat's rule as a raw prompt's are.
    let appended = |text: &str| -> Result<Vec<u32>, ApiError> {
        let ids = state.tok.encode(text);
        state.hold_to_rule(&ids, "append")?;
        Ok(ids)
    };
    let (held, feeds, from, messages, render) = match (&b.from, b.append) {
        (Src::Slot(_), Append::Messages(_)) => return Err(named("a slot's sequence")),
        (Src::Slot(slot), Append::Prompt(text)) => {
            let tail = appended(&text)?;
            (
                Held::default(),
                Vec::new(),
                ForkFrom::Slot { slot: *slot, tail },
                None,
                None,
            )
        }
        (Src::Slot(slot), Append::Nothing) => (
            Held::default(),
            Vec::new(),
            ForkFrom::Slot {
                slot: *slot,
                tail: Vec::new(),
            },
            None,
            None,
        ),
        (_, Append::Prompt(text)) => {
            let ids = match &parent {
                Some(f) => {
                    let Some(meta) = &f.meta else {
                        return Err(named("a source that kept no ids"));
                    };
                    let mut held = meta.held.clone();
                    held.ids.extend(appended(&text)?);
                    held
                }
                None => {
                    let mut ids = Vec::new();
                    ids.extend(state.tok.bos_to_prepend().map_err(|e| engine_error(&e))?);
                    ids.extend(appended(&text)?);
                    Held::from(ids)
                }
            };
            let from = from_of(&b.from, parent.as_ref());
            (ids, Vec::new(), from, None, None)
        }
        (_, Append::Messages(ms)) => {
            let (mut all, inherited) = match &parent {
                Some(f) => {
                    let Some(meta) = &f.meta else {
                        return Err(named("a source that kept no messages"));
                    };
                    let Some(base) = &meta.messages else {
                        return Err(named("a prompt"));
                    };
                    (base.to_vec(), meta.render.clone())
                }
                None => (Vec::new(), None),
            };
            all.extend(ms);
            let mut render = inherited.map_or_else(Map::new, |r| r.as_ref().clone());
            render.extend(b.render.clone());
            let bytes = serde_json::to_string(&all).map_or(usize::MAX, |s| s.len());
            if bytes > MESSAGES_MAX_BYTES {
                return Err(CacheError::new(
                    413,
                    "cache_messages_too_large",
                    format!(
                        "the conversation is {bytes} bytes of JSON, past the {MESSAGES_MAX_BYTES} \
                         one cache keeps; send smaller images or fewer messages"
                    ),
                )
                .with("bytes", bytes)
                .with("limit_bytes", MESSAGES_MAX_BYTES));
            }
            let mut chat = render.clone();
            chat.insert("messages".to_owned(), Value::Array(all.clone()));
            chat.insert("add_generation_prompt".to_owned(), Value::Bool(false));
            let (_, prompt) = chat_input(state, &chat)?;
            let Prompt { held, feeds } = prompt;
            stable_under_a_follower(state, &chat, &held)?;
            let from = from_of(&b.from, parent.as_ref());
            (
                held,
                feeds,
                from,
                Some(Arc::from(all)),
                (!render.is_empty()).then(|| Arc::new(render)),
            )
        }
        (_, Append::Nothing) => unreachable!("refused above: nothing to fork"),
    };
    if let (Some(f), ForkFrom::Named { tokens, .. }) = (&parent, &from) {
        if let Some(meta) = &f.meta
            && !held.starts_with(&meta.held)
        {
            return Err(prefix_mismatch(&meta.held, &held, *tokens, "fork"));
        }
        if held.len() <= *tokens {
            return Err(bad(
                format!(
                    "what is appended renders to no position past the parent's {tokens}: it \
                     must add at least one"
                ),
                "append",
            ));
        }
    }
    // A slot parent's own prompt end is read on the engine thread, which holds the whole to the context
    // ([`Slot::fork`]): here only the tail it appends is known, and it must fit alone.
    let tokens = if let ForkFrom::Slot { tail, .. } = &from {
        tail.len()
    } else {
        held.len()
    };
    if tokens >= ctx_max {
        let parent_tokens = match &from {
            ForkFrom::Named { tokens, .. } => *tokens,
            _ => 0,
        };
        return Err(too_long(tokens, ctx_max, parent_tokens).into());
    }
    let messages_bytes = messages
        .as_ref()
        .map_or(0, |m| serde_json::to_string(&**m).map_or(0, |s| s.len()));
    Ok(ForkJob {
        name: b.name,
        overwrite: b.overwrite,
        label: b.label,
        from,
        held,
        feeds,
        p,
        messages,
        messages_bytes,
        render,
        client,
    })
}

/// A conversation's render must be a prefix of the render of the same
/// conversation with a user message after it: a cache is only used by requests
/// that add messages, so a template that writes the end differently once
/// another message follows (a last assistant turn whose reasoning block is
/// written only while it is the last) makes a cache no item can start from,
/// and a fork says so now, not at the first item. A template that cannot
/// render the probe (one that wants the roles to alternate) is not judged: the
/// item's own render would fail the same way.
fn stable_under_a_follower(
    state: &State,
    chat: &Map<String, Value>,
    held: &Held,
) -> Result<(), CacheError> {
    let mut probe = chat.clone();
    let Some(Value::Array(ms)) = probe.get_mut("messages") else {
        return Ok(());
    };
    ms.push(json!({"role": "user", "content": "x"}));
    probe.insert("add_generation_prompt".to_owned(), Value::Bool(true));
    let Ok((_, after)) = chat_input(state, &probe) else {
        return Ok(());
    };
    if after.held.starts_with(held) {
        return Ok(());
    }
    let at = common_prefix(held, &after.held);
    Err(CacheError::new(
        409,
        "cache_prefix_unstable",
        format!(
            "the chat template writes this conversation's end differently once a message follows \
             it: the {} positions of the fork and the ones of the same conversation with a user \
             message after it first differ at position {at}, so no request could start from the \
             fork; end the conversation with a user message (the examples inside one user \
             message, or the last assistant turn left out); nothing ran",
            held.len()
        ),
    )
    .with("first_diff_pos", at)
    .with("tokens", held.len())
    .at("append"))
}

/// The parent of a fork as the engine thread checks it.
fn from_of(from: &Src, parent: Option<&Found>) -> ForkFrom {
    match (from, parent) {
        (Src::Name(n), Some(f)) => ForkFrom::Named {
            name: n.clone(),
            id: f.id,
            tokens: f.tokens,
        },
        _ => ForkFrom::Nothing,
    }
}

/// The answer to a prompt that does not start with the cache's ids: the first
/// position they differ at, and how many the cache holds.
fn prefix_mismatch(entry: &Held, rendered: &Held, tokens: usize, what: &str) -> CacheError {
    let at = common_prefix(entry, rendered);
    CacheError::new(
        409,
        "cache_prefix_mismatch",
        format!(
            "the {what} renders ids that do not start with the cache's {tokens}: they first \
             differ at position {at}; the template or the tokenizer wrote the cache's text \
             differently once more followed it (a cache whose last message is an assistant turn, \
             or a different `tools`, `chat_template_kwargs` or system prompt, does); nothing \
             ran"
        ),
    )
    .with("first_diff_pos", at)
    .with("entry_tokens", tokens)
}

// ---------------------------------------------------------------- waiting for a slot

/// Runs the fork on a free slot, waiting for one. The reservation is
/// [`Reserve::One`] of the slot, and why: a fork runs a prompt on a slot (it
/// restores or shares the parent, prefills the appended ids, snapshots), so it
/// needs one slot and holds that one alone while the others keep serving. It
/// is not [`Reserve::All`], which `POST /cache/clear` takes (a clear touches
/// every slot's sequence, so it waits in the board for all of them to fall idle
/// and holds admission back meanwhile), nor [`Reserve::Cache`], which the cache
/// file routes take (their step touches the prompt cache alone and no slot). A
/// one-slot reservation answers busy at once, so the fork polls the board
/// every [`POLL`] for up to [`FORK_WAIT`] (30 s) and takes the first slot that
/// frees; past it, a 503 `cache_busy` that says what held the slots. A fork
/// from a slot's sequence waits for that slot alone. The board admits no
/// action while a request waits for a slot, so a fork behind a saturated queue
/// may wait the whole bound.
fn reserve(state: &State, job: ForkJob) -> Result<Value, CacheError> {
    let job = Arc::new(job);
    let slots: Vec<usize> = match &job.from {
        ForkFrom::Slot { slot, .. } => vec![*slot],
        _ => (0..state.parallel).collect(),
    };
    let deadline = Instant::now() + FORK_WAIT;
    loop {
        let mut last = None;
        for &i in &slots {
            let sampler = genloop::sampler_of(&state.shared.sampler, &job.p)
                .map_err(|e| invalid(format!("the sampler refuses the fork's parameters: {e}")))?;
            let run = {
                let job = Arc::clone(&job);
                move |slot: &mut Slot| run(slot, &job, sampler)
            };
            match on_engine_steps(state, Duration::ZERO, Reserve::One(i), false, run) {
                Err(e) if is_busy(&e.api) => last = Some(e.api),
                other => return other,
            }
        }
        if Instant::now() >= deadline {
            let why = last.map_or_else(String::new, |e| e.message);
            return Err(CacheError::new(
                503,
                "cache_busy",
                format!(
                    "no slot was free for the fork within {} s, and nothing ran: {why}",
                    FORK_WAIT.as_secs()
                ),
            )
            .retry());
        }
        std::thread::sleep(POLL);
    }
}

/// The board's busy answer, which a fork retries: a request or an action holds
/// the slot, or requests wait for one. Any other refusal ends the fork.
fn is_busy(e: &ApiError) -> bool {
    e.code == 503 && e.kind == "unavailable_error" && e.retry_after
}

/// The fork on the engine thread, as an action's first piece: made, or going on as the calls of its prompt
/// ([`step_of`]).
fn run(slot: &mut Slot, job: &Arc<ForkJob>, sampler: Option<Sampler>) -> Step<CacheError> {
    step_of(slot.fork(job, sampler), job)
}

/// A piece of the fork as the action's step: its answer when it is made or refused, its next piece when
/// its prompt goes on a call a round ([`Slot::fork_call`]), the engine's failure beside the answer it is.
fn step_of(piece: Result<Forking, ForkFail>, job: &Arc<ForkJob>) -> Step<CacheError> {
    match piece {
        Ok(Forking::Done(f)) => Step::Done(Ok(answer(job, &f)), None),
        Ok(Forking::More(run)) => {
            let job = Arc::clone(run.job());
            Step::More(Box::new(move |slot: &mut Slot| {
                step_of(slot.fork_call(run), &job)
            }))
        }
        Err(ForkFail::Refused(r)) => Step::Done(Err(r.into()), None),
        Err(ForkFail::Engine(e)) => Step::Done(Err(engine_error(&e).into()), Some(e)),
    }
}

/// The cache a fork made, as its answer says it.
fn answer(job: &ForkJob, f: &Forked) -> Value {
    let parent = match &job.from {
        ForkFrom::Named { name, .. } => Some(name.as_str()),
        _ => None,
    };
    let ms = |v: f64| (v * 1e3).round() / 1e3;
    json!({
        "name": job.name,
        "id": format!("p{}", f.id),
        "parent": parent,
        "label": job.label,
        "tokens": f.tokens,
        "appended_tokens": f.appended,
        "bytes": f.bytes,
        "pinned": true,
        "timings": {
            "restore_ms": ms(f.restore_ms),
            "encode_ms": ms(f.encode_ms),
            "prefill_ms": ms(f.prefill_ms),
            "snapshot_ms": ms(f.snapshot_ms),
        },
    })
}

// ---------------------------------------------------------------- the `cache` field

/// What the `cache` field of a request names, read from its body.
pub(super) struct Resolved {
    /// What the engine thread checks after reuse.
    pub ask: CacheAsk,
    /// What the cache holds, when a fork made it.
    meta: Option<Arc<NamedMeta>>,
    /// `{"name", "require": true}`: the request is the whole conversation.
    whole: bool,
}

/// The routes whose requests take no `cache`: the ones that generate and have
/// no named-cache path ([`route_refusal`]).
pub(super) const UNSUPPORTED_ROUTES: [&str; 5] = [
    "/completion",
    "/completions",
    path::COMPLETIONS,
    path::RESPONSES,
    "/responses",
];

/// The refusal of a `cache` field sent to a route that does not take it, a
/// 400 `cache_unsupported_route` naming the route: such a request would run
/// from a full prefill and say nothing, which an explicit cache never does.
/// Any other request passes. The key is read from the parsed body, never from
/// the text: a key can be spelled with an escape (`"c\u0061che"`), which a
/// search for the word does not see.
pub(super) fn route_refusal(route: &str, req: &Request) -> Result<(), ApiError> {
    if !UNSUPPORTED_ROUTES.contains(&route) {
        return Ok(());
    }
    // A body that is no JSON object is the route's own error to name.
    let Ok(Value::Object(b)) = serde_json::from_slice::<Value>(&req.body) else {
        return Ok(());
    };
    if b.get("cache").is_none_or(Value::is_null) {
        return Ok(());
    }
    Err(ApiError {
        retry_after: false,
        param: Some("cache".to_owned()),
        code: 400,
        kind: "cache_unsupported_route",
        message: format!(
            "POST {route} does not start a request from a named cache: send it to POST \
             /v1/chat/completions or POST /v1/messages"
        ),
    })
}

/// The refusal of a `system` that comes with a `cache` on the Anthropic route (`cache_system_unsupported`, a
/// 400): the route puts `system` first among the messages, and the named cache already holds the system prompt
/// its conversation was made with, so the request's own would follow the cache's messages and never match its
/// ids. Say it by name, not as the 409 mismatch it would end in. Neither given, or one alone, passes.
pub(super) fn refuse_system(
    system: Option<&Value>,
    cache: Option<&Value>,
) -> Result<(), CacheError> {
    if system.is_none() || cache.is_none() {
        return Ok(());
    }
    Err(CacheError::new(
        400,
        "cache_system_unsupported",
        "a request that names a cache takes no 'system': the named cache already holds the system prompt \
         its conversation was made with; fork the cache with the system message among its messages and \
         send the request without 'system'",
    )
    .at("system"))
}

/// The `cache` field of a chat request, read before the request is planned:
/// `"name"` (the request's messages are the item, which follows the cache's
/// conversation) or `{"name", "require": true, "keep": true}`. The cache must
/// be there (404 `cache_not_found`); a request that is the item alone is the
/// cache's messages and its own, and needs a cache that kept messages. `chat`
/// is the OpenAI chat body the request runs as (the Anthropic route's, once
/// converted); `field` the value of `cache`.
pub(super) fn resolve(
    state: &State,
    field: Option<&Value>,
    chat: &mut Map<String, Value>,
) -> Result<Option<Resolved>, CacheError> {
    let field = match field {
        None | Some(Value::Null) => return Ok(None),
        Some(f) => f,
    };
    let (name, require, keep) = match field {
        Value::String(n) => (n.as_str(), false, false),
        Value::Object(o) => {
            if let Some(k) = o
                .keys()
                .find(|k| !matches!(k.as_str(), "name" | "require" | "keep"))
            {
                return Err(bad(
                    format!(
                        "unknown field 'cache.{k}'; the cache field is a name or {SHAPE_CACHE}"
                    ),
                    "cache",
                ));
            }
            let flag = |k: &str| match o.get(k) {
                None | Some(Value::Null) => Ok(false),
                Some(Value::Bool(b)) => Ok(*b),
                Some(v) => Err(bad(
                    format!("'cache.{k}' must be a boolean, not {v}"),
                    "cache",
                )),
            };
            let Some(Value::String(n)) = o.get("name") else {
                return Err(bad(
                    format!(
                        "'cache.name' is required and a string; the cache field is a name or {SHAPE_CACHE}"
                    ),
                    "cache",
                ));
            };
            (n.as_str(), flag("require")?, flag("keep")?)
        }
        v => {
            return Err(bad(
                format!("'cache' must be a name or {SHAPE_CACHE}, not {v}"),
                "cache",
            ));
        }
    };
    valid_cache_name(name).map_err(|why| {
        CacheError::new(
            400,
            "cache_name_invalid",
            format!("cache_name_invalid: {name:?}: {why}"),
        )
        .at("cache")
    })?;
    cache_is_on(state)?;
    let found = lookup(state, name, "cache")?;
    if !require {
        let Some(base) = found.meta.as_ref().and_then(|m| m.messages.as_ref()) else {
            return Err(CacheError::new(
                409,
                "cache_no_messages",
                format!(
                    "the cache {name:?} keeps no messages (it was made from a slot's sequence or \
                     a prompt), so a request cannot be the item alone: send the whole \
                     conversation with {{\"cache\": {{\"name\": {name:?}, \"require\": true}}}}"
                ),
            )
            .at("cache"));
        };
        let item = match chat.remove("messages") {
            Some(Value::Array(item)) => item,
            Some(v) => {
                return Err(bad(
                    format!("'messages' must be an array, not {v}"),
                    "messages",
                ));
            }
            None => return Err(bad("'messages' is required", "messages")),
        };
        let mut all = base.to_vec();
        all.extend(item);
        chat.insert("messages".to_owned(), Value::Array(all));
    }
    Ok(Some(Resolved {
        ask: CacheAsk {
            name: name.to_owned(),
            id: found.id,
            tokens: found.tokens,
            keep,
        },
        meta: found.meta,
        whole: require,
    }))
}

const SHAPE_CACHE: &str = "{\"name\": str, \"require\": bool, \"keep\": bool}";

/// The prompt of a request that named its cache, checked against the cache's
/// ids before the request takes a slot: it must start with them, else a 409
/// that carries the first position it differs at and how many the cache holds,
/// so a template or tokenizer difference never becomes a full prefill of a
/// long prefix. `cache_prefix_mismatch` for the item-only form (the server
/// rendered the conversation), `cache_miss` for the whole conversation.
pub(super) fn check_prefix(r: Option<&Resolved>, input: &Prompt) -> Result<(), CacheError> {
    let Some(r) = r else { return Ok(()) };
    let Some(meta) = &r.meta else { return Ok(()) };
    if input.held.starts_with(&meta.held) {
        return Ok(());
    }
    let mut e = prefix_mismatch(&meta.held, &input.held, meta.held.len(), "request");
    if r.whole {
        e.api.kind = "cache_miss";
        e.api.message = format!(
            "the request's prompt does not start with the cache {:?}'s {} positions: they first \
             differ at position {}; nothing ran",
            r.ask.name,
            meta.held.len(),
            common_prefix(&meta.held, &input.held)
        );
    }
    Err(e.at("cache"))
}

impl Resolved {
    /// What the engine thread is asked, to hand to the request's client.
    pub(super) fn ask(&self) -> CacheAsk {
        self.ask.clone()
    }
}
