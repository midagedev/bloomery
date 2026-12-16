//! `POST /cache/save`, `POST /cache/load`, `GET /cache/files` and `POST /cache/files/delete`, bloomery's own: named
//! caches to a file under `--slot-save-path` and back, so a long prefilled prompt (instructions, examples, images)
//! is an asset that survives a restart. The file is the container of [`crate::cachefile`]; this module is what the
//! server does with it. No seat attaches anything for the routes but the state's bytes
//! ([`crate::Saved::write_state`], [`crate::Engine::read_saved`]); `docs/support.tsv` column `cache_file` says
//! which do.
//!
//! **Gates.** Every route that writes (save, load, delete) takes the gates `POST /cache/clear` takes, in their
//! one order, from their one function ([`super::cache_write_gates`]): a request from a web page (a foreign
//! `Origin`) is a 403 `cross_origin_write`, a request from another machine with no API key a 403, and with keys
//! the key's scope (`admin`) decides. The preflight of the same routes is refused as the clear's is
//! ([`super::writes_state`]).
//!
//! **Save.** The states are gathered on the engine thread (a named cache's host state is shared, not copied; a
//! slot's copy is begun on the engine's own copy stream, [`crate::Engine::snapshot_begin`]: that thread pays
//! the call that begins it), then written on the connection's own thread, which first waits for each copy to
//! land ([`crate::promptcache::Saveable::copy`]): the engine is free again before the first byte goes to the
//! drive. The bytes go through [`crate::Saved::write_state`] into the container's writer, which holds one 4 MiB
//! chunk. So a save of cache entries holds no copy of any state (peak: the chunk, the writer's buffer and the
//! manifest, under 40 MiB beyond the cache's own bytes), and a save of a slot holds one snapshot (the entry's
//! bytes) for the length of the write. The file is made under a partial name, synced, renamed and the folder
//! synced ([`crate::cachefile::CacheWriter::finish`]): a crash leaves the old file or the new one, never part
//! of a `*.bcache`; the partial a crash leaves is swept at the first route use after the server starts
//! ([`sweep_once`]).
//!
//! **Load.** The file is opened and its identity compared with the server's before a byte of any entry is read;
//! the entries are read whole into host memory on the connection's thread in one pass that checks every
//! chunk's crc32 as it goes (so requests keep running, and no byte reaches the engine before every entry of the
//! request is read and checked); then one step on the engine thread asks the engine to check and take each
//! entry's bytes ([`crate::Engine::read_saved`]) and puts every entry into the prompt cache, all or none. An
//! entry appears whole or not at all. What was read and not inserted is a buffer that is dropped: a half-read
//! entry never reached the cache, the engine or a card, so there is nothing to undo.
//!
//! **What a step holds.** A save of a slot reserves that one slot ([`Reserve::One`]): the slot must be idle and
//! no request may wait for it, else a 503 at once that says what holds it, as the `/slots` actions answer. A
//! save of named caches and a load's insert reserve no slot ([`Reserve::Cache`]): they read and change the prompt
//! cache alone, which no running request holds across a step (a request reads or takes a cached state inside
//! its own step, on the engine thread that runs these), and they take no card's time but a load's copies still
//! running, which are landed first (a clear's own rule). So they never wait for a request and hold none back:
//! no request is refused or delayed by a save or a load but for the engine thread's own time, which is
//! `timings.engine_ms`. A clear that needs every slot waits for them as it always did ([`super::RESERVE_WAIT`],
//! then a 503 naming what ran); it meets a load only on the engine thread, in the order the board reserved
//! them, so it finds the loaded entries whole or not there.
//!
//! **Locks.** One lock per file (its lowercase name: two names that differ in letter case are one file on
//! macOS and Windows), held for the whole of a save, a load or a delete of that file: two saves of one name run
//! one after the other (the second finds the first's file, and `overwrite` decides), a load never reads a file a
//! save is replacing, and a delete never removes one that is being read. The locks are taken in one order only:
//! the file's, then the board's (through [`on_engine`]); the engine thread never takes a file's lock.

use std::collections::{HashMap, HashSet};
use std::io::{self, Read};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::{ApiError, State, body, on_engine, relock, send_json};
use crate::cachefile::{
    self, Build, CacheError, CacheRoot, Contents, EntryKind, EntrySpec, ForkRecord, Identity,
    Listing, Messages, Parent, SaveOptions,
};
use crate::engine::{EngineError, StateError};
use crate::genloop::{FileLoad, LoadRefused, SaveRefused, Slot, ms_since, nothing_to_save};
use crate::http::Request;
use crate::media::Held;
use crate::promptcache::{Incoming, NamedMeta, Saveable};
use crate::sched::Reserve;
use crate::slotfile::{cache_name_key, valid_cache_name};
use crate::{target_engine, target_seq};

/// The files one `GET /cache/files` answer may carry at the most; a request for more is held to it.
const FILES_LIMIT_MAX: usize = 4096;
/// The files a listing carries when it says no limit.
const FILES_LIMIT_DEFAULT: usize = 100;

// ------------------------------------------------------------------ refusals

/// A refusal of a cache file route: the HTTP status, the name a client reads it by (`error.code`), what
/// it is about, and the fields that name its cause. `error.code` is the status, as everywhere in this server,
/// and `error.type` the name a client reads the refusal by (`cache_not_found`, `cache_corrupt`, ...).
pub(super) struct Refusal {
    status: u16,
    pub(super) name: &'static str,
    pub(super) message: String,
    /// More of `error`'s keys: the two identities of a mismatch, the bytes of a budget.
    fields: Map<String, Value>,
    retry_after: bool,
}

impl Refusal {
    fn new(status: u16, name: &'static str, message: impl Into<String>) -> Self {
        Refusal {
            status,
            name,
            message: message.into(),
            fields: Map::new(),
            retry_after: false,
        }
    }

    fn with(mut self, key: &str, v: Value) -> Self {
        self.fields.insert(key.to_owned(), v);
        self
    }

    fn body(&self) -> Value {
        let mut e = Map::new();
        e.insert("code".to_owned(), json!(self.status));
        e.insert("type".to_owned(), json!(self.name));
        e.insert("message".to_owned(), json!(self.message));
        for (k, v) in &self.fields {
            e.insert(k.clone(), v.clone());
        }
        json!({ "error": Value::Object(e) })
    }

    /// An error of the shared request steps (a body that is no JSON, a server that is stopping, a board that
    /// would not reserve a slot) as this route's, in its own words and kind: the board's 503 is the clear's
    /// (`unavailable_error`, naming what holds the slot).
    fn from_api(e: ApiError) -> Self {
        let mut r = Refusal::new(e.code, e.kind, e.message);
        r.retry_after = e.retry_after;
        if let Some(p) = e.param {
            r.fields.insert("param".to_owned(), json!(p));
        }
        r
    }

    fn invalid(message: impl Into<String>, param: &str) -> Self {
        Refusal::new(400, "invalid_request_error", message).with("param", json!(param))
    }

    /// A container's refusal as the route's: the code is the container's own ([`CacheError::code`]).
    pub(super) fn cache(e: &CacheError) -> Self {
        let status = match e {
            CacheError::InvalidName { .. }
            | CacheError::EntryNameInvalid { .. }
            | CacheError::EntryNameDuplicate { .. }
            | CacheError::MessagesInvalid { .. }
            | CacheError::PathEscape { .. } => 400,
            CacheError::NotFound { .. } => 404,
            CacheError::Exists { .. }
            | CacheError::OverCtx { .. }
            | CacheError::IdentityMismatch { .. } => 409,
            CacheError::MessagesTooLarge { .. } => 413,
            CacheError::Version { .. }
            | CacheError::Corrupt { .. }
            | CacheError::ParentCycle { .. }
            | CacheError::ManifestTooLarge { .. }
            | CacheError::ManifestTooMany { .. } => 422,
            CacheError::DiskFull { .. } => 507,
            CacheError::Io { .. } => 500,
        };
        if matches!(e, CacheError::Io { .. }) {
            // The operator's log has the whole path; the answer has the file's own name only.
            eprintln!("bloomery-serve: cache files: {e}");
        }
        let mut r = Refusal::new(status, e.code(), e.shown());
        if let CacheError::IdentityMismatch { differs } = e {
            r.fields.insert(
                "differs".to_owned(),
                json!(
                    differs
                        .iter()
                        .map(|d| json!({"field": d.field, "file": d.file, "server": d.server}))
                        .collect::<Vec<_>>()
                ),
            );
            r.fields.insert("layer".to_owned(), json!("container"));
        }
        r
    }
}

fn answer(
    w: &mut TcpStream,
    req: &Request,
    r: Result<Value, Refusal>,
    ok: u16,
) -> io::Result<bool> {
    match r {
        Ok(v) => send_json(w, req, ok, &v),
        Err(e) => {
            let retry = [("Retry-After", super::RETRY_AFTER_SECS.to_owned())];
            let headers: &[(&str, String)] = if e.retry_after { &retry } else { &[] };
            crate::http::respond(
                w,
                req,
                e.status,
                super::JSON,
                headers,
                e.body().to_string().as_bytes(),
            )?;
            Ok(true)
        }
    }
}

// --------------------------------------------------------------------- locks

/// One file's lock: a flag and the threads waiting on it.
struct FileLock {
    held: Mutex<bool>,
    freed: Condvar,
}

/// A file's lock held; released when dropped.
pub(super) struct Held_(Arc<FileLock>);

impl Drop for Held_ {
    fn drop(&mut self) {
        *relock(&self.0.held) = false;
        self.0.freed.notify_one();
    }
}

fn locks() -> &'static Mutex<HashMap<PathBuf, Arc<FileLock>>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<FileLock>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The lock of the file at `path` (its resolved path, lowercased: two servers of one process in one folder
/// share it, and `Work` and `work` are one file on macOS and Windows), taken: waits for the holder. Locks nobody holds or waits for are dropped from the table as new ones are
/// asked for.
pub(super) fn lock_file(path: &Path) -> Held_ {
    let path = PathBuf::from(path.to_string_lossy().to_lowercase());
    let lock = {
        let mut table = relock(locks());
        table.retain(|_, l| Arc::strong_count(l) > 1);
        Arc::clone(table.entry(path).or_insert_with(|| {
            Arc::new(FileLock {
                held: Mutex::new(false),
                freed: Condvar::new(),
            })
        }))
    };
    let mut held = relock(&lock.held);
    while *held {
        held = lock
            .freed
            .wait(held)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    *held = true;
    drop(held);
    Held_(lock)
}

// ------------------------------------------------------------------- shared

/// The gates of the routes that change the cache, the ones `POST /cache/clear` takes in the order it takes
/// them ([`super::cache_write_gates`]).
fn write_gate(state: &State, req: &Request, peer: io::Result<SocketAddr>) -> Result<(), Refusal> {
    super::cache_write_gates(!state.api_keys.is_empty(), req, peer).map_err(Refusal::from_api)
}

/// The cache folder (`--slot-save-path`), resolved; a server with none refuses by name.
pub(super) fn root(state: &State) -> Result<CacheRoot, Refusal> {
    let Some(dir) = &state.slot_save_path else {
        return Err(Refusal::new(
            501,
            "cache_dir_not_set",
            state.no_slot_dir("cache files", "slot save directory (the cache folder)"),
        ));
    };
    let root = CacheRoot::new(dir).map_err(|e| Refusal::cache(&e))?;
    sweep_once(&root);
    Ok(root)
}

/// The leftover partial files of a crashed save or slot save, removed at the first route use of a folder after
/// the server starts (a process does it once per folder). A partial whose process is alive stays, this
/// server's own saves in progress among them ([`cachefile::sweep_partials`] asks the system by the pid in the
/// partial's name). The one lock held across the sweep is the folders' sweep lock: two first uses of a folder
/// sweep it once, one after the other. A sweep that fails is told on stderr and tried again at the next use.
fn sweep_once(root: &CacheRoot) {
    static SWEPT: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let mut swept = relock(SWEPT.get_or_init(|| Mutex::new(HashSet::new())));
    if swept.contains(root.dir()) {
        return;
    }
    match root.sweep_partials() {
        Ok(sweep) => {
            if !sweep.removed.is_empty() {
                eprintln!(
                    "bloomery-serve: cache files: removed {} leftover partial file(s) of a stopped save: {}",
                    sweep.removed.len(),
                    sweep.removed.join(", ")
                );
            }
            swept.insert(root.dir().to_path_buf());
        }
        Err(e) => eprintln!("bloomery-serve: cache files: cannot sweep the folder: {e}"),
    }
}

/// The file name a request's `file` names: the entry names' rule ([`valid_cache_name`]: no invisible,
/// bidirectional or combining character, no id spelling, no device name) and the file rule ([`cachefile::file_name_of`]: one
/// plain path component, no `.bcache` of its own).
fn file_name_of(file: &str) -> Result<String, Refusal> {
    let file_name = cachefile::file_name_of(file).map_err(|e| Refusal::cache(&e))?;
    valid_cache_name(file).map_err(|why| {
        Refusal::new(
            400,
            "cache_invalid_name",
            format!("cache name {file:?} is refused: {}", why.text()),
        )
        .with("param", json!("file"))
    })?;
    Ok(file_name)
}

/// The file of the folder that differs from `file_name` only in letter case, if one is there: one file on
/// macOS and Windows, two on Linux, so a save refuses to make the second.
fn case_twin(dir: &Path, file_name: &str) -> Option<String> {
    let lower = file_name.to_lowercase();
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .find(|n| n != file_name && n.to_lowercase() == lower)
}

/// What this server's cache files belong to; an engine with no cache file attached refuses by name.
pub(super) fn identity(state: &State) -> Result<Identity, Refusal> {
    state.cache_identity.clone().ok_or_else(|| {
        Refusal::new(
            501,
            "cache_unsupported",
            format!(
                "this engine ({}) has no cache file attached: it writes no state bytes a file can \
                 hold. docs/support.tsv, column cache_file, says which seats do",
                state.alias
            ),
        )
    })
}

fn identity_json(i: &Identity) -> Value {
    json!({
        "family": i.family,
        "arch": i.arch,
        "quant": i.quant,
        "n_vocab": i.n_vocab,
        "digest": i.digest,
        "ctx": i.ctx,
        "state_format": i.state_format,
        "encoder": i.encoder.as_ref().map(|e| json!({
            "mmproj": e.mmproj_digest,
            "image_min_tokens": e.image_min_tokens,
            "image_max_tokens": e.image_max_tokens,
        })),
    })
}

fn text<'a>(b: &'a Map<String, Value>, key: &str) -> Result<&'a str, Refusal> {
    match b.get(key) {
        Some(Value::String(s)) => Ok(s),
        Some(_) => Err(Refusal::invalid(format!("'{key}' must be a string"), key)),
        None => Err(Refusal::invalid(format!("'{key}' is required"), key)),
    }
}

fn flag(b: &Map<String, Value>, key: &str) -> Result<bool, Refusal> {
    match b.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(v)) => Ok(*v),
        Some(_) => Err(Refusal::invalid(
            format!("'{key}' must be true or false"),
            key,
        )),
    }
}

/// The answer a job leaves for its caller, with the engine thread's own time in ms.
type Stash<T> = Arc<Mutex<Option<(Result<T, Refusal>, f64)>>>;

/// `job` on the engine thread once the board reserves `what`: one slot for a slot's own state; none for the
/// prompt cache ([`Reserve::Cache`]), which pairs with no slot. A slot the board will not give is a 503 that
/// says what holds it. Returns the job's answer and the engine thread's own time in it, in ms.
fn on_board<T: Send + 'static>(
    state: &State,
    what: Reserve,
    job: impl FnOnce(&mut Slot) -> (Result<T, Refusal>, Option<EngineError>) + Send + 'static,
) -> Result<(T, f64), Refusal> {
    let stash: Stash<T> = Arc::new(Mutex::new(None));
    let out = Arc::clone(&stash);
    on_engine(state, what, false, move |slot| {
        let t = Instant::now();
        let (answer, failure) = job(slot);
        *relock(&out) = Some((answer, ms_since(t)));
        (Ok(Value::Null), failure)
    })
    .map_err(Refusal::from_api)?;
    let (answer, ms) = relock(&stash).take().ok_or_else(|| {
        Refusal::new(
            500,
            "cache_failed",
            "the engine thread ran the step and left no answer",
        )
    })?;
    answer.map(|v| (v, ms))
}

// ---------------------------------------------------------------------- save

/// What `POST /cache/save` writes: named caches, or one slot's held sequence under a name.
enum Pick {
    Names(Vec<String>),
    Slot { slot: usize, name: String },
    All,
}

fn pick_of(b: &Map<String, Value>, slots: usize) -> Result<Pick, Refusal> {
    let given = ["names", "slot", "all"]
        .iter()
        .filter(|k| b.get(**k).is_some_and(|v| !v.is_null()))
        .count();
    if given != 1 || (b.get("all").is_some() && !flag(b, "all")?) {
        return Err(Refusal::invalid(
            "name what to save: exactly one of {\"names\":[..]}, {\"slot\":N,\"name\":\"..\"} or \
             {\"all\":true}",
            "names",
        ));
    }
    if flag(b, "all")? {
        return Ok(Pick::All);
    }
    if let Some(v) = b.get("slot").filter(|v| !v.is_null()) {
        let i = v
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .filter(|&i| i < slots)
            .ok_or_else(|| {
                Refusal::invalid(
                    format!("'slot' must be a slot of this server: 0 to {}", slots - 1),
                    "slot",
                )
            })?;
        let name = text(b, "name")?;
        valid_cache_name(name).map_err(|why| {
            Refusal::cache(&CacheError::EntryNameInvalid {
                name: name.chars().take(80).collect(),
                reason: why.text().to_owned(),
            })
            .with("param", json!("name"))
        })?;
        return Ok(Pick::Slot {
            slot: i,
            name: name.to_owned(),
        });
    }
    let names = b
        .get("names")
        .and_then(Value::as_array)
        .ok_or_else(|| Refusal::invalid("'names' must be an array of cache names", "names"))?;
    if names.is_empty() || names.len() > 4096 {
        return Err(Refusal::invalid(
            "'names' holds 1 to 4096 cache names",
            "names",
        ));
    }
    names_of(names).map(Pick::Names)
}

/// The names a request lists: strings, none twice (two names that differ only in letter case are one name,
/// as the cache keeps them), else a 400 `cache_name_duplicate`.
fn names_of(names: &[Value]) -> Result<Vec<String>, Refusal> {
    let names = names
        .iter()
        .map(|n| {
            n.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Refusal::invalid("'names' holds strings", "names"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut seen = HashSet::new();
    for n in &names {
        if !seen.insert(cache_name_key(n)) {
            return Err(Refusal::cache(&CacheError::EntryNameDuplicate {
                name: n.chars().take(80).collect(),
            })
            .with("param", json!("names")));
        }
    }
    Ok(names)
}

/// What the engine thread hands the writer.
pub(super) struct Gathered {
    pub(super) items: Vec<Saveable>,
    /// States with no name, which a file does not keep.
    pub(super) unnamed: usize,
}

fn save_refusal(r: SaveRefused) -> (Refusal, Option<EngineError>) {
    match r {
        SaveRefused::NoName(n) => (
            Refusal::new(
                404,
                "cache_not_found",
                format!(
                    "no cache is named {n:?}: it was never made or has been cleared since; nothing \
                     was saved. GET /cache lists what is held"
                ),
            )
            .with("param", json!("names")),
            None,
        ),
        SaveRefused::Empty(i) => (
            Refusal::new(409, "cache_empty", nothing_to_save(i)).with("param", json!("slot")),
            None,
        ),
        SaveRefused::Parked(i) => (
            Refusal::new(
                409,
                "cache_slot_parked",
                format!(
                    "slot {i}'s state is parked off the engine right now: save it after a request \
                     has used the slot, or save a cache by name"
                ),
            ),
            None,
        ),
        SaveRefused::Unsupported(what) => (
            Refusal::new(
                501,
                "cache_unsupported",
                format!("this engine does not support {what}"),
            ),
            None,
        ),
        // The target's own refusal of this sequence (it holds an image, which no byte form carries) is the
        // request's, as `/slots` answers it; a failure of the file or the pool is the server's, kept up.
        SaveRefused::State(StateError::Format(why)) => (
            Refusal::new(
                409,
                "cache_unsavable",
                format!("this slot's sequence cannot be saved: {why}"),
            ),
            None,
        ),
        SaveRefused::State(e) => (Refusal::new(500, "cache_failed", e.to_string()), None),
        SaveRefused::Fatal(e) => (Refusal::new(500, "cache_failed", e.to_string()), Some(e)),
    }
}

/// `POST /cache/save` `{"file":"work","names":[..]|"slot":N,"name":".."|"all":true,"overwrite":false}`.
pub(super) fn save(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = save_from(state, req, w.peer_addr());
    answer(w, req, r, 200)
}

fn save_from(state: &State, req: &Request, peer: io::Result<SocketAddr>) -> Result<Value, Refusal> {
    write_gate(state, req, peer)?;
    let b = body(req).map_err(Refusal::from_api)?;
    let file = text(&b, "file")?.to_owned();
    let overwrite = flag(&b, "overwrite")?;
    let pick = pick_of(&b, state.parallel)?;
    let root = root(state)?;
    let identity = identity(state)?;
    let file_name = file_name_of(&file)?;
    let _lock = lock_file(&root.dir().join(&file_name));
    // Refused before the gather asks the engine for anything: the name is taken, or one that differs from
    // it in letter case is. The writer decides again, whole, at the rename.
    if let Some(twin) = case_twin(root.dir(), &file_name) {
        return Err(Refusal::new(
            409,
            "cache_exists",
            format!(
                "the folder has {twin:?}, which differs from {file_name:?} only in letter case: one \
                 file on macOS and Windows; save under another name or delete it first"
            ),
        )
        .with("param", json!("file")));
    }
    if !overwrite && std::fs::symlink_metadata(root.dir().join(&file_name)).is_ok() {
        return Err(Refusal::cache(&CacheError::Exists { file_name }));
    }

    let t0 = Instant::now();
    let (names, slot) = match &pick {
        Pick::Names(n) => (Some(n.clone()), None),
        Pick::All => (None, None),
        Pick::Slot { slot, name } => (Some(vec![name.clone()]), Some(*slot)),
    };
    let (gathered, engine_ms): (Gathered, f64) = match &pick {
        Pick::Slot { slot, name } => {
            let name = name.clone();
            let one = *slot;
            on_board(state, Reserve::One(one), move |s| {
                match s.snapshot_for_save(one) {
                    Ok(mut it) => {
                        it.name = Some(name);
                        (
                            Ok(Gathered {
                                items: vec![it],
                                unnamed: 0,
                            }),
                            None,
                        )
                    }
                    Err(r) => {
                        let (r, fatal) = save_refusal(r);
                        (Err(r), fatal)
                    }
                }
            })?
        }
        _ => on_board(state, Reserve::Cache, move |s| {
            match s.cache_for_save(names.as_deref()) {
                Ok((items, unnamed)) => (Ok(Gathered { items, unnamed }), None),
                Err(r) => {
                    let (r, fatal) = save_refusal(r);
                    (Err(r), fatal)
                }
            }
        })?,
    };
    let _ = slot;
    let gather_ms = ms_since(t0);
    if gathered.items.is_empty() {
        return Err(Refusal::new(
            409,
            "cache_empty",
            format!(
                "there is no named cache to save ({} unnamed state(s) are not kept in a file: \
                 name them first)",
                gathered.unnamed
            ),
        ));
    }
    write_file(
        &root,
        &file,
        identity,
        gathered,
        overwrite,
        (gather_ms, engine_ms),
    )
}

/// The file, written on this thread from the shared host states.
pub(super) fn write_file(
    root: &CacheRoot,
    file: &str,
    identity: Identity,
    gathered: Gathered,
    overwrite: bool,
    (gather_ms, engine_ms): (f64, f64),
) -> Result<Value, Refusal> {
    // Every copy lands before the file is begun: a state that cannot be read leaves no partial behind.
    let t_copy = Instant::now();
    for it in &gathered.items {
        if let Some(p) = &it.copy {
            p.flight()
                .wait()
                .map_err(|e| state_refusal(&e, "wait for the state's copy"))?;
        }
    }
    let copy_wait_ms = ms_since(t_copy);
    let estimate: u64 = gathered
        .items
        .iter()
        .map(|i| i.state.n_bytes() + 4 * i.held.ids.len() as u64 + 4096)
        .sum::<u64>()
        + 65_536;
    let mut opts = SaveOptions::new(estimate);
    opts.overwrite = overwrite;
    let t1 = Instant::now();
    let build = Build {
        version: crate::VERSION.to_owned(),
        git: crate::COMMIT.to_owned(),
    };
    let mut writer = root
        .create(file, &opts, identity, build)
        .map_err(|e| Refusal::cache(&e))?;
    // A child names its parent by the parent's digest in this file, so the parent is written first.
    let items = parents_first(gathered.items);
    let mut digests: HashMap<u64, String> = HashMap::new();
    for it in &items {
        let mut spec = EntrySpec::new(match it.slot {
            Some(i) => EntryKind::Slot(i as u64),
            None => EntryKind::Prompt,
        });
        spec.name = it.name.clone();
        spec.pinned = true;
        // A parent that is not in this file has no digest here: the child keeps its name and loads with the
        // parent gone (`parent_alive: false`).
        spec.parent = it.parent.as_ref().map(|p| Parent {
            name: p.name.clone(),
            digest: p
                .id
                .and_then(|id| digests.get(&id))
                .cloned()
                .unwrap_or_default(),
        });
        if let Some(m) = &it.meta {
            (spec.messages, spec.fork) = fork_part(m)?;
        }
        let mut ew = writer
            .begin_entry(spec, &it.held)
            .map_err(|e| Refusal::cache(&e))?;
        let head = ew.written();
        let wrote = it
            .state
            .write_state(&mut ew)
            .map_err(|e| state_refusal(&e, "write the state"))?;
        if ew.written() - head != wrote {
            return Err(Refusal::new(
                500,
                "cache_failed",
                format!(
                    "the engine reported {wrote} bytes of state and {} reached the file; nothing \
                     was saved",
                    ew.written() - head
                ),
            ));
        }
        writer = ew.finish().map_err(|e| Refusal::cache(&e))?;
        if let (Some(id), Some(digest)) = (it.id, writer.last_digest()) {
            digests.insert(id, digest.to_owned());
        }
    }
    let write_ms = ms_since(t1);
    let t2 = Instant::now();
    let saved = writer.finish().map_err(|e| Refusal::cache(&e))?;
    let fsync_ms = ms_since(t2);
    let entries: Vec<Value> = saved
        .manifest
        .entries
        .iter()
        .map(|e| {
            json!({
                "name": e.name,
                "tokens": e.tokens,
                "bytes": e.len,
                "kind": match e.kind { EntryKind::Slot(_) => "slot", EntryKind::Prompt => "prompt" },
            })
        })
        .collect();
    Ok(json!({
        "file": file,
        "file_name": saved.file_name,
        "entries": entries,
        "bytes": saved.bytes,
        "dir_synced": saved.dir_synced,
        "unnamed_left_out": gathered.unnamed,
        "timings": {
            "gather_ms": gather_ms,
            "engine_ms": engine_ms,
            "copy_wait_ms": copy_wait_ms,
            "write_ms": write_ms,
            "fsync_ms": fsync_ms,
        },
    }))
}

/// The items with each parent before its children, the order given kept otherwise: a file's child names its
/// parent by the parent's digest, which exists once the parent is written. A parent that is not among the
/// items (or whose entry is not the one the child was made from) changes nothing.
fn parents_first(items: Vec<Saveable>) -> Vec<Saveable> {
    let at: HashMap<u64, usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| it.id.map(|id| (id, i)))
        .collect();
    let mut order = Vec::with_capacity(items.len());
    let mut placed = vec![false; items.len()];
    for start in 0..items.len() {
        let mut chain = Vec::new();
        let mut i = start;
        while !placed[i] {
            // Marked as it is taken, so a loop of parents (there is none) could not run for ever.
            placed[i] = true;
            chain.push(i);
            match items[i]
                .parent
                .as_ref()
                .and_then(|p| p.id)
                .and_then(|id| at.get(&id))
            {
                Some(&parent) => i = parent,
                None => break,
            }
        }
        order.extend(chain.into_iter().rev());
    }
    let mut slots: Vec<Option<Saveable>> = items.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|i| slots[i].take().expect("each item is placed once"))
        .collect()
}

/// What a fork kept beside a named cache's state, as the file holds it: the conversation (a JSON array, the
/// text the cache counts its bound by) and the record. A cache that no fork made has neither.
fn fork_part(m: &NamedMeta) -> Result<(Option<Messages>, Option<ForkRecord>), Refusal> {
    let broken = |what: &str, e: serde_json::Error| {
        Refusal::new(
            500,
            "cache_failed",
            format!("cannot write the {what} of a named cache: {e}"),
        )
    };
    let messages = match &m.messages {
        Some(v) => {
            let text = serde_json::to_string(&v[..]).map_err(|e| broken("conversation", e))?;
            Some(Messages::from_json(&text).map_err(|e| Refusal::cache(&e))?)
        }
        None => None,
    };
    let render = match &m.render {
        Some(r) => Some(serde_json::to_string(&**r).map_err(|e| broken("render fields", e))?),
        None => None,
    };
    let record = ForkRecord {
        label: m.label.clone(),
        appended: m.appended as u64,
        render,
    };
    Ok((messages, Some(record)))
}

/// A file entry a fork made, back as the cache's own record of it; the words of the `Err` say what is wrong
/// with the entry (a file that parses and holds no conversation the cache can use).
fn named_meta(
    held: &Held,
    messages: Option<&Messages>,
    f: &ForkRecord,
) -> Result<NamedMeta, String> {
    let (messages, messages_bytes) = match messages {
        Some(m) => {
            let Value::Array(v) = m
                .to_value()
                .map_err(|e| format!("its messages do not parse: {e}"))?
            else {
                return Err("its messages are not a list".to_owned());
            };
            (Some(Arc::<[Value]>::from(v)), m.as_str().len())
        }
        None => (None, 0),
    };
    let render = match &f.render {
        Some(t) => match serde_json::from_str::<Value>(t) {
            Ok(Value::Object(o)) => Some(Arc::new(o)),
            _ => return Err("its render fields are not a JSON object".to_owned()),
        },
        None => None,
    };
    let appended = usize::try_from(f.appended)
        .map_err(|_| format!("its appended count {} passes usize", f.appended))?;
    Ok(NamedMeta {
        held: held.clone(),
        messages,
        messages_bytes,
        label: f.label.clone(),
        appended,
        render,
    })
}

/// An engine's refusal of a state call as the route's.
fn state_refusal(e: &StateError, what: &str) -> Refusal {
    match e {
        StateError::Unsupported(w) => Refusal::new(
            501,
            "cache_unsupported",
            format!("this engine does not support {w}: cannot {what}"),
        ),
        other => Refusal::new(500, "cache_failed", format!("cannot {what}: {other}")),
    }
}

// ---------------------------------------------------------------------- load

/// `POST /cache/load` `{"file":"work","names":[..]?,"overwrite":false}`.
pub(super) fn load(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = load_from(state, req, w.peer_addr());
    answer(w, req, r, 200)
}

fn load_from(state: &State, req: &Request, peer: io::Result<SocketAddr>) -> Result<Value, Refusal> {
    write_gate(state, req, peer)?;
    let b = body(req).map_err(Refusal::from_api)?;
    let file = text(&b, "file")?.to_owned();
    let overwrite = flag(&b, "overwrite")?;
    if b.contains_key("verify") {
        // There is one pass and it checks everything: a field that promised less would be a lie, and one
        // that is ignored is a silent failure.
        return Err(Refusal::invalid(
            "'verify' is not a field of this route: a load reads every entry whole in one pass that \
             checks each chunk's crc32 as it goes, before any byte reaches the engine",
            "verify",
        ));
    }
    let picked: Option<Vec<String>> = match b.get("names") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) if !a.is_empty() => Some(names_of(a)?),
        Some(_) => {
            return Err(Refusal::invalid(
                "'names' is a non-empty array of cache names",
                "names",
            ));
        }
    };
    load_file(state, &file, picked.as_deref(), overwrite)
}

/// What a load does once the request is read: the file `file` of the cache folder, its entries (`picked`
/// by name, or all) put into the cache. The route's own steps, which the restart's restore runs as they are
/// ([`super::restartcache`]).
#[allow(clippy::too_many_lines)]
pub(super) fn load_file(
    state: &State,
    file: &str,
    picked: Option<&[String]>,
    overwrite: bool,
) -> Result<Value, Refusal> {
    let root = root(state)?;
    let server = identity(state)?;
    let file_name = file_name_of(file)?;
    let _lock = lock_file(&root.dir().join(&file_name));

    // 1. The file, its identity, its entries: the manifest only, no byte of any entry yet.
    let mut cf = root.open(&file_name).map_err(|e| Refusal::cache(&e))?;
    let listing = cf.listing().clone();
    let Contents::Container(manifest) = &listing.contents else {
        return Err(Refusal::new(
            422,
            "cache_not_a_container",
            format!(
                "{file_name} is an old slot file (what /slots saved), not a cache file: restore it \
                 with POST /slots/N?action=restore"
            ),
        ));
    };
    if let Err(e) = listing.check_identity(&server) {
        let mut r = Refusal::cache(&e);
        if let CacheError::IdentityMismatch { differs } = &e
            && let Some(d) = differs.iter().find(|d| d.field == "ctx")
        {
            r.message.push_str(&ctx_remedy(d, server.ctx_grows));
        }
        return Err(r
            .with("file", identity_json(&manifest.identity))
            .with("server", identity_json(&server)));
    }
    let picks: Vec<usize> = match picked {
        None => (0..manifest.entries.len()).collect(),
        Some(names) => names
            .iter()
            .map(|n| {
                manifest
                    .entries
                    .iter()
                    .position(|e| e.name.as_deref() == Some(n.as_str()))
                    .ok_or_else(|| {
                        Refusal::new(
                            404,
                            "cache_not_found",
                            format!("the file {file_name:?} has no entry named {n:?}"),
                        )
                        .with("param", json!("names"))
                    })
            })
            .collect::<Result<_, _>>()?,
    };
    let skipped: Vec<Value> = manifest
        .entries
        .iter()
        .enumerate()
        .filter(|(i, _)| !picks.contains(i))
        .map(|(_, e)| json!({"name": e.name, "reason": "not picked by names"}))
        .collect();
    if let Some(i) = picks.iter().find(|&&i| manifest.entries[i].name.is_none()) {
        return Err(Refusal::new(
            422,
            "cache_entry_unnamed",
            format!("entry {i} of {file_name:?} has no name: a loaded cache is named"),
        ));
    }
    for &i in &picks {
        manifest.entries[i]
            .check_ctx(server.ctx)
            .map_err(|e| Refusal::cache(&e))?;
    }
    // 2. The cache's room and names, from what the engine thread published: an early refusal before a
    // gigabyte is read. The state's bytes are what each entry's header leaves after its ids (the cache
    // charges a state its own bytes, and a file's entry holds its ids and spans as well). The engine
    // thread decides again, with the cache in hand.
    let ctx_max = usize::try_from(server.ctx).unwrap_or(usize::MAX);
    let mut need = 0u64;
    for &i in &picks {
        let mut r = cf.entry(i).map_err(|e| Refusal::cache(&e))?;
        r.read_held(ctx_max).map_err(|e| Refusal::cache(&e))?;
        need += r.remaining();
    }
    {
        let view = relock(&state.shared.stats).cache.clone();
        if view.limit_bytes == 0 {
            return Err(Refusal::new(
                409,
                "cache_off",
                "the prompt cache is off (--cache-ram 0), so a loaded cache has nowhere to live",
            ));
        }
        // Names are compared as the cache keeps them, letter case folded ([`cache_name_key`]): a load of
        // `base` is a load over `Base`.
        let loading: HashSet<String> = picks
            .iter()
            .filter_map(|&i| manifest.entries[i].name.as_deref())
            .map(cache_name_key)
            .collect();
        let replaces = |e: &&crate::promptcache::Listed| {
            e.name
                .as_deref()
                .is_some_and(|n| loading.contains(&cache_name_key(n)))
        };
        if !overwrite && let Some(e) = view.entries.iter().find(replaces) {
            return Err(taken(e.name.as_deref().unwrap_or_default(), e.id));
        }
        let pinned: u64 = view
            .entries
            .iter()
            .filter(|e| e.pinned && !replaces(e))
            .map(|e| e.bytes)
            .sum();
        if pinned + need > view.limit_bytes {
            return Err(over_budget(pinned, need, view.limit_bytes));
        }
    }
    // 3. Every picked entry read whole into host memory in one pass, each chunk held to its crc32 as it is
    // read: nothing of the engine is touched, and a failure anywhere drops the buffers read so far.
    let t_read = Instant::now();
    let mut incoming = Vec::with_capacity(picks.len());
    let mut has_messages = 0usize;
    for &i in &picks {
        let e = &manifest.entries[i];
        let fork = manifest.fork_of(i);
        // The conversation of an entry a fork made is kept (the `cache` field renders from it); one that
        // no fork made has none the cache can use, and the answer counts it.
        has_messages += usize::from(e.messages.is_some() && fork.is_none());
        let (parent, parent_digest) = match &e.parent {
            Some(p) => (
                Some(crate::promptcache::Parent {
                    name: p.name.clone(),
                    id: None,
                }),
                p.digest.clone(),
            ),
            None => (None, String::new()),
        };
        let name = e.name.clone().unwrap_or_default();
        let mut r = cf.entry(i).map_err(|e| Refusal::cache(&e))?;
        let held: Held = r.read_held(ctx_max).map_err(|e| Refusal::cache(&e))?;
        let meta = fork
            .map(|f| named_meta(&held, e.messages.as_ref(), f))
            .transpose()
            .map_err(|why| {
                Refusal::new(
                    422,
                    "cache_corrupt",
                    format!("entry {i} of {file_name:?}: {why}"),
                )
            })?;
        let n = r.remaining();
        let mut bytes = Vec::with_capacity(usize::try_from(n).unwrap_or(0));
        (&mut r).take(n).read_to_end(&mut bytes).map_err(|e| {
            Refusal::cache(&CacheError::from_io(
                "read",
                std::path::Path::new(&file_name),
                e,
            ))
        })?;
        if bytes.len() as u64 != n {
            return Err(Refusal::new(
                422,
                "cache_corrupt",
                format!(
                    "entry {i} of {file_name:?} ended after {} of {n} bytes",
                    bytes.len()
                ),
            ));
        }
        incoming.push(Incoming {
            name,
            held,
            bytes,
            digest: e.digest.clone(),
            parent,
            parent_digest,
            meta,
        });
    }
    let read_ms = ms_since(t_read);
    // 4. The engine thread, holding no slot: take each entry's bytes, check the room, insert all.
    let t_insert = Instant::now();
    let slot = Arc::new(Mutex::new(Some(incoming)));
    let placed = on_board(state, Reserve::Cache, move |s| {
        let Some(incoming) = relock(&slot).take() else {
            return (
                Err(Refusal::new(
                    500,
                    "cache_failed",
                    "the load's engine step was already taken",
                )),
                None,
            );
        };
        match s.cache_load(incoming, overwrite) {
            Ok(p) => (Ok(p), None),
            Err(r) => {
                let (r, fatal) = load_refusal(r);
                (Err(r), fatal)
            }
        }
    });
    let (FileLoad { placed, evicted }, engine_ms) = placed.map_err(|r| {
        if r.name == "cache_identity_mismatch" {
            r.with("file", identity_json(&manifest.identity))
                .with("server", identity_json(&server))
        } else {
            r
        }
    })?;
    let insert_ms = ms_since(t_insert);
    Ok(json!({
        "file": file,
        "loaded": placed.iter().map(|p| json!({
            "name": p.name, "id": format!("p{}", p.id), "tokens": p.tokens, "bytes": p.bytes,
            "prefix_reuse": p.prefixes,
            "parent": p.parent.as_ref().map(|(n, _)| n),
            "parent_alive": p.parent.as_ref().map(|(_, alive)| *alive),
        })).collect::<Vec<_>>(),
        "skipped": skipped,
        "evicted": evicted.iter().map(|e| json!({
            "tokens": e.tokens, "bytes": e.bytes, "why": e.why,
        })).collect::<Vec<_>>(),
        "messages_dropped": has_messages,
        "timings": { "read_ms": read_ms, "insert_ms": insert_ms, "engine_ms": engine_ms },
    }))
}

fn taken(name: &str, id: u64) -> Refusal {
    Refusal::new(
        409,
        "cache_exists",
        format!(
            "a cache named {name:?} is in the cache already (p{id}); to replace it, say so \
             (overwrite) or clear it first. Nothing was loaded"
        ),
    )
    .with("name", json!(name))
}

fn over_budget(pinned: u64, bytes: u64, budget: u64) -> Refusal {
    // 413 on every route: the fork's answer ([`crate::genloop::forkjob::Refusal::of`]) says the same.
    Refusal::new(
        413,
        "cache_over_budget",
        format!(
            "{bytes} bytes beside the {pinned} bytes already pinned pass the cache's budget of \
             {budget}; nothing was evicted and nothing was loaded, and a pinned cache never leaves \
             for another: clear one by name, load fewer entries (names) or raise --cache-ram"
        ),
    )
    .with("needed_bytes", json!(bytes))
    .with("pinned_bytes", json!(pinned))
    .with("limit_bytes", json!(budget))
}

fn load_refusal(r: LoadRefused) -> (Refusal, Option<EngineError>) {
    match r {
        LoadRefused::Off => (
            Refusal::new(
                409,
                "cache_off",
                "the prompt cache is off (--cache-ram 0), so a loaded cache has nowhere to live",
            ),
            None,
        ),
        LoadRefused::Exists { name, id } => (taken(&name, id), None),
        LoadRefused::OverBudget {
            pinned,
            bytes,
            budget,
        } => (over_budget(pinned, bytes, budget), None),
        LoadRefused::MessagesTooLarge { kept, loading } => (
            Refusal::new(
                413,
                "cache_messages_too_large",
                format!(
                    "the named caches keep {kept} bytes of messages and this file's {loading} pass \
                     the {} they may keep together; nothing was loaded; clear one by name",
                    crate::genloop::forkjob::MESSAGES_TOTAL_BYTES
                ),
            ),
            None,
        ),
        LoadRefused::Busy => (
            Refusal::new(
                500,
                "cache_failed",
                "the room the load needs is held by a state whose copy still runs, though every copy \
                 was landed first; nothing was loaded",
            ),
            None,
        ),
        LoadRefused::Engine { name, why } => match &why {
            StateError::Unsupported(_) => (state_refusal(&why, "read the state"), None),
            _ => {
                // The engine's own words name the model file's path and the card of both identities: they
                // go to the operator's log, and the answer has none of the server's paths.
                eprintln!("bloomery-serve: cache files: the engine refused entry {name:?}: {why}");
                (
                    Refusal::new(
                        409,
                        "cache_identity_mismatch",
                        format!(
                            "the engine does not take entry {name:?}: its own check of the state's header \
                             refused it (another model file, card, build, layout or context than the one \
                             that wrote the file); the server's log has the engine's words"
                        ),
                    )
                    .with("layer", json!("engine"))
                    .with("differs", json!([]))
                    .with("entry", json!(name)),
                    None,
                )
            }
        },
        LoadRefused::Fatal(e) => (Refusal::new(500, "cache_failed", e.to_string()), Some(e)),
    }
}

// --------------------------------------------------------------------- files

/// `GET /cache/files?after=NAME&limit=N`: the folder's cache files by page, each with its entries' names, tokens and
/// bytes and whether this server can load it (`loadable`, and the fields that say no); never ids or messages.
pub(super) fn files(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = files_of(state, req);
    answer(w, req, r, 200)
}

fn files_of(state: &State, req: &Request) -> Result<Value, Refusal> {
    let limit = match req.query_value("limit") {
        None | Some("") => FILES_LIMIT_DEFAULT,
        Some(l) => l
            .parse::<usize>()
            .ok()
            .filter(|&n| (1..=FILES_LIMIT_MAX).contains(&n))
            .ok_or_else(|| {
                Refusal::invalid(
                    format!("'limit' is a number from 1 to {FILES_LIMIT_MAX}"),
                    "limit",
                )
            })?,
    };
    let after = req.query_value("after").filter(|a| !a.is_empty());
    let root = root(state)?;
    let server = state.cache_identity.clone();
    let page = root.list_after(after).map_err(|e| Refusal::cache(&e))?;
    let cut = page.files.len() > limit;
    let shown: Vec<Value> = page
        .files
        .iter()
        .take(limit)
        .map(|f| file_json(f, root.dir(), server.as_ref()))
        .collect();
    let next = if cut {
        page.files.get(limit - 1).map(|f| f.file_name.clone())
    } else {
        page.next.clone()
    };
    Ok(json!({
        "object": "cache_files",
        "files": shown,
        "next": next,
        "unread": page.unread,
    }))
}

/// What the draft side at the end of the entry `e` of the file `path` is: `none` for an entry
/// with no side, the kind's name (`mtp`, `lookup`) for one with a side, `unreadable` where the
/// entry's last bytes cannot be read or frame no side that fits it. The entry's bytes are not
/// read past its trailer and the side's first byte.
fn draft_side_of(file: &mut Option<std::fs::File>, e: &cachefile::Entry) -> String {
    let Some(file) = file else {
        return "unreadable".to_owned();
    };
    match target_seq::side_kind_in(file, e.off, e.len) {
        Ok(None) => "none".to_owned(),
        Ok(Some(kind)) => target_engine::side_kind_name(kind),
        Err(_) => "unreadable".to_owned(),
    }
}

fn file_json(f: &cachefile::Listed, dir: &Path, server: Option<&Identity>) -> Value {
    let name = f
        .file_name
        .strip_suffix(cachefile::SUFFIX)
        .unwrap_or(&f.file_name);
    let mut v = json!({ "file": name, "file_name": f.file_name, "modified_unix": f.modified_unix });
    let l: &Listing = match &f.listing {
        Ok(l) => l,
        Err(e) => {
            v["loadable"] = json!(false);
            v["error"] = json!({"code": e.code(), "message": e.shown()});
            return v;
        }
    };
    v["bytes"] = json!(l.file_len);
    v["checksummed"] = json!(l.verified());
    let mut open = std::fs::File::open(dir.join(&f.file_name)).ok();
    v["entries"] = match &l.contents {
        Contents::Container(m) => json!(
            m.entries
                .iter()
                .map(|e| json!({
                    "name": e.name, "tokens": e.tokens, "bytes": e.len,
                    "kind": match e.kind { EntryKind::Slot(_) => "slot", EntryKind::Prompt => "prompt" },
                    "pinned": e.pinned,
                    "draft_side": draft_side_of(&mut open, e),
                }))
                .collect::<Vec<_>>()
        ),
        Contents::Bare(b) => json!([{"name": Value::Null, "tokens": b.tokens, "bytes": l.file_len}]),
    };
    match (&l.contents, server) {
        (Contents::Bare(_), _) => {
            v["loadable"] = json!(false);
            v["reason"] = json!("an old slot file: restore it with POST /slots/N?action=restore");
        }
        (_, None) => {
            v["loadable"] = json!(false);
            v["reason"] = json!("this engine has no cache file attached");
        }
        (_, Some(server)) => match l.check_identity(server) {
            Ok(()) => v["loadable"] = json!(true),
            Err(CacheError::IdentityMismatch { differs }) => {
                v["loadable"] = json!(false);
                v["reason"] =
                    json!("another model, vocabulary, state format, context or image encoder");
                v["mismatch"] = json!(
                    differs
                        .iter()
                        .map(|d| json!({"field": d.field, "file": d.file, "server": d.server}))
                        .collect::<Vec<_>>()
                );
            }
            Err(e) => {
                v["loadable"] = json!(false);
                v["reason"] = json!(e.shown());
            }
        },
    }
    v
}

/// `POST /cache/files/delete` `{"file":"work"}`: the file `work.bcache` of the folder, no other file.
pub(super) fn delete(state: &State, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let r = delete_from(state, req, w.peer_addr());
    answer(w, req, r, 200)
}

fn delete_from(
    state: &State,
    req: &Request,
    peer: io::Result<SocketAddr>,
) -> Result<Value, Refusal> {
    write_gate(state, req, peer)?;
    let b = body(req).map_err(Refusal::from_api)?;
    let file = text(&b, "file")?.to_owned();
    let root = root(state)?;
    let file_name = file_name_of(&file)?;
    let _lock = lock_file(&root.dir().join(&file_name));
    root.remove(&file_name).map_err(|e| Refusal::cache(&e))?;
    Ok(json!({ "file": file, "file_name": file_name, "deleted": true }))
}

/// What follows a refusal that names `ctx` among its differences: the file's context and the
/// server's, and the way out. A server started with no `--ctx-size` fits its context to the free
/// memory of the start, so the same command can open two contexts on two days; the flag fixes it.
/// `grows` is [`cachefile::Identity::ctx_grows`] of the server: its engine opens a state saved at a
/// smaller context, so only a larger file's is refused.
fn ctx_remedy(d: &cachefile::Diff, grows: bool) -> String {
    let opens = if grows {
        "a context at least as large as the one it was saved in"
    } else {
        "a context of the size it was saved in"
    };
    let or_more = if grows { " or more" } else { "" };
    format!(
        ". A saved state opens only in {opens} (the engine checks it inside the state): the file \
         holds {} positions of context and this server's slots hold {}. Start the server with \
         --ctx-size {}{or_more} (a server given none fits its context to what is free at the \
         start, so it can differ from one start to the next), or save again",
        d.file, d.server, d.file
    )
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;

    use super::{delete_from, load_from, save_from};
    use crate::MockEngine;
    use crate::api::testserve::mock_config;
    use crate::api::{Server, SlotConfig, State};
    use crate::cachefile::Diff;
    use crate::flag::ApiKeys;
    use crate::http::Request;

    fn state(keys: ApiKeys) -> Arc<State> {
        let mut config = mock_config();
        config.api_keys = keys;
        let server = Server::bind_with(
            "127.0.0.1:0",
            Box::new(MockEngine::new(64).with_cache_ram(1 << 20)),
            config,
            SlotConfig::default(),
        )
        .expect("bind");
        server.start().expect("start").0
    }

    /// The refusal of a file saved at another context names both contexts and the flag that gives
    /// the file's. Mutant: the values left out of the sentence.
    #[test]
    fn the_context_refusal_names_both_contexts_and_the_flag() {
        let d = Diff {
            field: "ctx",
            file: "4096".to_owned(),
            server: "2048".to_owned(),
        };
        let m = super::ctx_remedy(&d, false);
        assert!(m.contains("holds 4096 positions of context"), "{m}");
        assert!(m.contains("slots hold 2048"), "{m}");
        assert!(m.contains("--ctx-size 4096 ("), "{m}");
        assert!(m.contains("the size it was saved in"), "{m}");
        let m = super::ctx_remedy(&d, true);
        assert!(m.contains("--ctx-size 4096 or more ("), "{m}");
        assert!(m.contains("at least as large"), "{m}");
    }

    /// A server with no cache folder answers its cache file routes 501 `cache_dir_not_set` in the words
    /// its caller gave it: the flag that starts a folder where the caller takes one, that it has none
    /// where it takes none, and its reason where it can have none (`with_no_slot_files`, which wins over
    /// the flag), so a start that refuses the flag is never told to use it. Mutant: the reason ignored.
    #[test]
    fn the_501_of_a_server_with_no_folder_says_why_it_has_none_or_the_flag_to_start_one() {
        let bind = || {
            Server::bind_with(
                "127.0.0.1:0",
                Box::new(MockEngine::new(64)),
                mock_config(),
                SlotConfig::default(),
            )
            .expect("bind")
        };
        let said = |server: Server| {
            let state = server.start().expect("start").0;
            let Err(e) = super::root(&state) else {
                panic!("a server with no folder refuses");
            };
            assert_eq!((e.status, e.name), (501, "cache_dir_not_set"));
            e.message
        };
        let flag = crate::flag::Starts {
            side_model: &[],
            slot_save: Some("--slot-save-path"),
        };
        assert!(said(bind()).contains("it has no slot save directory"));
        assert!(said(bind().with_starts(flag)).contains("Start it with `--slot-save-path`"));
        let why = "its sessions keep no saved sequence state yet";
        let m = said(bind().with_starts(flag).with_no_slot_files(why));
        assert_eq!(
            m,
            format!("This server does not support cache files: {why}")
        );
    }

    fn req(origin: Option<&str>) -> Request {
        let mut r = Request {
            body: br#"{"file":"x","all":true}"#.to_vec(),
            ..crate::api::closing()
        };
        if let Some(o) = origin {
            r.headers.push(("Origin".to_owned(), o.to_owned()));
        }
        r
    }

    fn lan() -> std::io::Result<SocketAddr> {
        Ok(SocketAddr::from(([192, 168, 1, 5], 40000)))
    }

    fn near() -> std::io::Result<SocketAddr> {
        Ok(SocketAddr::from(([127, 0, 0, 1], 40000)))
    }

    /// The three routes that write refuse as `POST /cache/clear` does, before their body is read or the
    /// folder is looked at: from a peer that is no loopback with no API key a 403 `permission_error` with the
    /// clear's own words, from a web page (a foreign `Origin`, near or not) a 403 `cross_origin_write`; with a
    /// key the peer and the origin do not matter (the key's scope is the gate, the request check's). The
    /// server here has no cache folder: a gate that let the request through would answer
    /// `cache_dir_not_set` (501) instead. Mutants: any one of the three without `write_gate`; `write_gate`
    /// without the origin step or without the peer step.
    #[test]
    fn the_writing_routes_refuse_a_lan_peer_and_a_web_page_as_the_clear_does() {
        type Route = fn(
            &State,
            &Request,
            std::io::Result<SocketAddr>,
        ) -> Result<serde_json::Value, super::Refusal>;
        let routes: [(&str, Route); 3] = [
            ("save", save_from),
            ("load", load_from),
            ("delete", delete_from),
        ];
        let open = state(ApiKeys::default());
        for (name, route) in routes {
            let e = route(&open, &req(None), lan()).expect_err(name);
            assert_eq!((e.status, e.name), (403, "permission_error"), "{name}");
            assert!(
                e.message.contains("only from this machine"),
                "{name}: {}",
                e.message
            );
            let e = route(&open, &req(Some("http://evil.example")), near()).expect_err(name);
            assert_eq!((e.status, e.name), (403, "cross_origin_write"), "{name}");
            let e = route(&open, &req(None), near()).expect_err(name);
            assert_eq!(
                (e.status, e.name),
                (501, "cache_dir_not_set"),
                "{name}: the gate passed it"
            );
        }
        let mut keys = ApiKeys::default();
        keys.add("--api-key", "sk-test").expect("a key");
        let keyed = state(keys);
        for (name, route) in routes {
            let e = route(&keyed, &req(Some("http://evil.example")), lan()).expect_err(name);
            assert_eq!(
                (e.status, e.name),
                (501, "cache_dir_not_set"),
                "{name}: a keyed server's gate is the key"
            );
        }
    }
    /// A state of no bytes, for the items a test orders.
    struct Nil;

    impl crate::engine::Saved for Nil {
        fn n_tokens(&self) -> usize {
            0
        }
        fn n_bytes(&self) -> u64 {
            0
        }
        fn keepable(&self, n: usize) -> usize {
            n
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn item(id: u64, name: &str, parent: Option<u64>) -> crate::promptcache::Saveable {
        crate::promptcache::Saveable {
            slot: None,
            id: Some(id),
            name: Some(name.to_owned()),
            held: crate::media::Held::default(),
            state: Arc::new(Nil),
            parent: parent.map(|id| crate::promptcache::Parent {
                name: "parent".to_owned(),
                id: Some(id),
            }),
            meta: None,
            copy: None,
        }
    }

    /// A child names its parent by the parent's digest in the file, so the parent is written first: in a
    /// set that lists a grandchild, a child and the root in the cache's order (least recently used first),
    /// each goes after its parent; an item whose parent is not among them (or has none) keeps its place
    /// among the rest, and the order given is kept where no parent link says otherwise. Mutants: the order
    /// as given (the grandchild first); a sort by name.
    #[test]
    fn a_save_writes_each_parent_before_its_children() {
        let names = |v: Vec<crate::promptcache::Saveable>| -> Vec<String> {
            v.into_iter().filter_map(|i| i.name).collect()
        };
        let set = vec![
            item(30, "grandchild", Some(20)),
            item(5, "other", None),
            item(20, "child", Some(10)),
            item(10, "root", None),
            item(40, "orphan", Some(99)),
        ];
        assert_eq!(
            names(super::parents_first(set)),
            ["root", "child", "grandchild", "other", "orphan"]
        );
        let sorted = vec![
            item(1, "a", None),
            item(2, "b", Some(1)),
            item(3, "c", None),
        ];
        assert_eq!(
            names(super::parents_first(sorted)),
            ["a", "b", "c"],
            "an order that already puts parents first is kept"
        );
    }

    /// A conversation past the container's cap for one entry is a 413 `cache_messages_too_large`, the
    /// status and the code a fork answers the 64 MiB bound with: one status for one code, which
    /// `docs/serving.md` lists once.
    #[test]
    fn the_containers_messages_bound_answers_as_the_forks_does() {
        let e = super::Refusal::cache(&crate::cachefile::CacheError::MessagesTooLarge {
            entry: 0,
            bytes: 5 << 20,
            max: 4 << 20,
        });
        assert_eq!((e.status, e.name), (413, "cache_messages_too_large"));
    }
}
