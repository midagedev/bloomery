//! The prefilled state kept across a restart, by itself: with a cache folder (`--slot-save-path`) the server
//! writes what it holds to one file of its model's name ([`stem_of`]) when it stops in order, and reads it back
//! before it says `ready`. A long agent session that sat at 150,000 tokens of context is served from the
//! state it left, not read again.
//!
//! **The name.** `restart-` and the first hex digits of the model's digest, so that two models over one folder keep
//! two files. A server before this named every model's file `restart.bcache` ([`LEGACY`]): a start reads that file
//! where the model's own is not there and it holds this model's state, and the stop that writes the model's own file
//! removes it then. A `restart.bcache` of another model is never read as this one's and never removed.
//!
//! **The stop.** The first `SIGINT` or `SIGTERM` (or `POST /shutdown`) halts the running requests as it always
//! did, and then, on the engine thread and before the engine is closed ([`crate::worker::serve`]), the state of
//! every slot that holds one is gathered (the slot's copy begun on the engine's copy stream, as `POST
//! /cache/save` begins it) and written beside every named cache, through [`super::cachestore::write_file`],
//! the route's own writer: a partial name, a sync, a rename, so a stop that is cut short leaves the file of the
//! stop before it. Entries that came from a slot are named `restart-slot-<i>`. A cache the last start restored
//! under such a name is dropped when a slot's state extends it (the slot's ids begin with the cache's: the slot
//! is the same conversation, later), and kept beside the slot's state otherwise, under a name of its own when
//! the slot takes its name (`restart-before-slot-<i>`); every other named cache is written as it is. What is
//! written is what fits `--cache-ram`, the way the next start charges it: a state that does not is left out
//! and the line names it. Unnamed prompt-cache states are not kept: a file holds named entries. Nothing held
//! leaves the file of the stop before as it is, and the line says so. A stop that follows an engine failure
//! keeps nothing (the state may be wrong), and says so. A stop that cannot keep (the engine was inside a call
//! the stop could not wait out, or the save outran its bound) says so in its stop line and in a `cache_kept`
//! event with `ok` false, and leaves the file of the stop before it: a correct cache, an older one, which the
//! next start's line dates.
//!
//! **The start.** Before the listener serves (a client waits on `ready`, which comes after) the file is read by
//! the route's own steps ([`super::cachestore::load_file`]): the identity first, then every entry read whole and
//! checked, then one step on the engine thread, all or none. The entries come back as named, pinned caches, so
//! the request that continues the conversation reports them as `cache_n`. A file that does not match (another
//! model, another context, another card), a cache that has no room for it, or a seat with no cache file is one
//! stderr line and one `cache_restored` event naming the reason, and the server starts with an empty cache: a
//! file is never a reason to refuse a start, and never skipped without a line.
//!
//! **Off.** The server library keeps on by default wherever a folder is set ([`super::Server::with_cache_keep`]
//! turns it off); a seat's flag does (`--no-keep-cache`).

use std::collections::HashSet;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Map, Value, json};

use super::State;
use super::cachestore::{self, Gathered, Refusal};
use crate::cachefile::{self, CacheRoot, Contents, Identity};
use crate::event::{self, Event};
use crate::genloop::{SaveRefused, ms_since};
use crate::promptcache::Saveable;
use crate::slotfile::cache_name_key;
use crate::worker::Shared;

#[cfg(test)]
use std::sync::Mutex;

/// The name every model's file had, without the container's suffix: `restart.bcache` ([module doc](self)).
pub(crate) const LEGACY: &str = "restart";

/// The hex digits of the model's digest a kept file's name carries.
const NAME_DIGITS: usize = 12;

/// The file a server of the model `digest` keeps, without the container's suffix. Reserved for the keep:
/// `POST /cache/save` can write the name too, and the next stop replaces it.
fn stem_of(digest: &str) -> String {
    let hex = digest.rsplit(':').next().unwrap_or(digest);
    let short: String = hex
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(NAME_DIGITS)
        .collect();
    format!("{LEGACY}-{short}")
}

/// The model digest the cache file `file_name` of the folder was made with; `None` where it cannot be read as a
/// cache file of a manifest.
fn made_by(root: &CacheRoot, file_name: &str) -> Option<String> {
    match &root.open(file_name).ok()?.listing().contents {
        Contents::Container(m) => Some(m.identity.digest.clone()),
        Contents::Bare(_) => None,
    }
}

/// The longest the stop waits for the save, after the engine thread's loop has left, before the process exits
/// with the save cut short.
///
/// PIN(2026-12-16): 60 s. A stop is asked by a person or a supervisor that sends `SIGKILL` after its own bound
/// (systemd waits 90 s by default, a container runtime 10 s, launchd 20 s), and a second interrupt skips the save
/// at once. The bytes to write are the states' bytes, which this engine's seats measure in single gigabytes at
/// a 150,000-token context; an NVMe drive takes them in seconds and a SATA disk in about 30 s. A cut-short save
/// leaves the file of the stop before it (the writer renames only a whole file) and a partial name the next
/// start sweeps. Derived from those sizes and rates, not measured on a seat.
pub(crate) const SAVE_BOUND: Duration = Duration::from_secs(60);

/// What the keep needs of the server, decided once when it starts ([`Plan::of`]).
pub(crate) struct Plan {
    root: CacheRoot,
    /// What the file is of: this server's identity, or why the engine has none to give.
    identity: Result<Identity, String>,
    /// The file's name without the suffix ([`stem_of`] the identity's model digest); [`LEGACY`] where there is no
    /// identity, which reads and writes nothing.
    stem: String,
    /// Whether the stop's one `cache_kept` answer was given ([`Plan::tell`]): by the save, or by the wait that
    /// gave up on it.
    told: AtomicBool,
    /// The fields of what was told, for the tests, which read no stdout.
    #[cfg(test)]
    pub(crate) said: Mutex<Option<Map<String, Value>>>,
}

impl Plan {
    /// The plan of the server `state`: `None` where the server has no cache folder (nothing is asked) or the
    /// keep is off or the folder cannot be resolved (one line says which). A server whose engine writes no
    /// state bytes a file can hold has a plan that says so at the start and at the stop. The folder is resolved
    /// as the routes resolve it ([`cachestore::root`]), so a partial a killed save left is swept here, at the
    /// start, whether or not a file is there to read.
    pub(super) fn of(state: &State, on: bool) -> Option<Plan> {
        state.slot_save_path.as_ref()?;
        let note = |line: &str| {
            state
                .shared
                .note(format!("bloomery-serve: cache keep: {line}"))
        };
        if !on {
            note("off: nothing is saved at the stop and no file is read at the start");
            return None;
        }
        let root = match cachestore::root(state) {
            Ok(r) => r,
            Err(e) => {
                note(&format!(
                    "off: the cache folder cannot be used: {}",
                    e.message
                ));
                return None;
            }
        };
        let identity = state.cache_identity.clone().ok_or_else(|| {
            format!(
                "this engine ({}) has no cache file attached: it writes no state bytes a file can \
                 hold (docs/support.tsv, column cache_file, says which seats do)",
                state.alias
            )
        });
        let stem = identity
            .as_ref()
            .map_or_else(|_| LEGACY.to_owned(), |i| stem_of(&i.digest));
        Some(Plan {
            root,
            identity,
            stem,
            told: AtomicBool::new(false),
            #[cfg(test)]
            said: Mutex::new(None),
        })
    }

    /// The kept file's name, with the suffix.
    pub(crate) fn file_name(&self) -> String {
        format!("{}{}", self.stem, cachefile::SUFFIX)
    }

    /// Gives the stop's `cache_kept` line (where it has one) and event, the first time only: the save and the
    /// wait that gave up on it can both come to tell, and a reader gets one answer. `false` when it was given.
    fn tell(&self, sh: &Shared, line: Option<String>, fields: Map<String, Value>) -> bool {
        if self.told.swap(true, Ordering::SeqCst) {
            return false;
        }
        if let Some(line) = line {
            sh.note(format!("bloomery-serve: cache keep: {line}"));
        }
        #[cfg(test)]
        {
            *crate::api::relock(&self.said) = Some(fields.clone());
        }
        event::emit(&Event::CacheKept(&fields));
        true
    }

    /// The stop that keeps nothing, with the reason: the file of the stop before is left as it is.
    fn not_kept(&self, sh: &Shared, why: &str, code: &str) {
        let name = self.file_name();
        self.tell(
            sh,
            Some(format!("nothing kept: {why}; {name} is left as it is")),
            refused(&name, code, why),
        );
    }
}

/// The stop's wait ran out before the keep ended (the engine thread still inside the call the stop arrived in,
/// or the save past its bound): the one `cache_kept` event says `ok` false with the reason. The stop line says it
/// in words ([`crate::api::stop_line`]); a save that ends after this finds the answer given and says nothing.
pub(crate) fn gave_up(sh: &Shared, plan: &Plan, code: &str, why: &str) {
    plan.tell(sh, None, refused(&plan.file_name(), code, why));
}

/// Bytes as the lines say them: MiB with one decimal, GiB from a GiB up.
fn size(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let mib = bytes as f64 / f64::from(1u32 << 20);
    if mib >= 1024.0 {
        format!("{:.1} GiB", mib / 1024.0)
    } else {
        format!("{mib:.1} MiB")
    }
}

/// How long ago, as the lines say it: seconds under two minutes, then minutes, hours with their minutes, days.
fn ago(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..120 => format!("{s} s"),
        120..7200 => format!("{} min", s / 60),
        7200..172_800 => format!("{} h {} min", s / 3600, s % 3600 / 60),
        _ => format!("{} days", s / 86_400),
    }
}

/// The keys of an event's line: `ok` and the name of the file it is of.
fn fields(name: &str, ok: bool) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("ok".to_owned(), json!(ok));
    m.insert("file".to_owned(), json!(name));
    m
}

/// A not-ok line and event of the file `name`: `code` names the refusal (`cache_identity_mismatch`, ...), `why`
/// says it.
fn refused(name: &str, code: &str, why: &str) -> Map<String, Value> {
    let mut m = fields(name, false);
    m.insert("code".to_owned(), json!(code));
    m.insert("why".to_owned(), json!(why));
    m
}

/// The entries of a route's answer (`loaded` of a load, `entries` of a save) as the count, the tokens and the
/// bytes of the states.
fn totals(entries: &[Value]) -> (usize, u64, u64) {
    let sum = |key: &str| entries.iter().filter_map(|e| e[key].as_u64()).sum::<u64>();
    (entries.len(), sum("tokens"), sum("bytes"))
}

// --------------------------------------------------------------------- start

/// What looking for the file found: its metadata, `None` where there is no such file, the error where the
/// look itself failed (a folder that cannot be read says nothing of a file being absent).
fn present(stat: io::Result<std::fs::Metadata>) -> io::Result<Option<std::fs::Metadata>> {
    match stat {
        Ok(m) => Ok(Some(m)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The file a start reads: its name without the suffix, the name with it, and its metadata.
type Kept = (String, String, std::fs::Metadata);

/// The file the last stop left this server: the model's own, else the one of the old name where it is not another
/// model's (a file that cannot be read is loaded and refused in the load's own words). `Ok(None)` where there is
/// neither, with the old name's file when it is another model's; the name and the error where a look failed.
fn last_kept(
    plan: &Plan,
    digest: &str,
) -> Result<Result<Kept, Option<String>>, (String, io::Error)> {
    let look = |stem: &str| {
        let name = format!("{stem}{}", cachefile::SUFFIX);
        match present(std::fs::symlink_metadata(plan.root.dir().join(&name))) {
            Ok(m) => Ok(m.map(|m| (stem.to_owned(), name, m))),
            Err(e) => Err((name, e)),
        }
    };
    if let Some(own) = look(&plan.stem)? {
        return Ok(Ok(own));
    }
    Ok(match look(LEGACY)? {
        Some((_, name, _)) if made_by(&plan.root, &name).is_some_and(|d| d != digest) => {
            Err(Some(name))
        }
        Some(legacy) => Ok(legacy),
        None => Err(None),
    })
}

/// The cache file the last stop kept, put into the cache before the server says `ready`: one line and one
/// `cache_restored` event say what came of it, and how long ago the file was written (a stop that could not save
/// leaves the one before it). Never an error: the server starts with whatever the file gave and an empty cache
/// otherwise.
pub(super) fn restore(state: &State, plan: &Plan) {
    let t = Instant::now();
    let own = plan.file_name();
    let note = |line: String| {
        state
            .shared
            .note(format!("bloomery-serve: cache keep: {line}"))
    };
    let identity = match &plan.identity {
        Ok(i) => i,
        Err(why) => {
            note(format!("not restored: {why}"));
            event::emit(&Event::CacheRestored(&refused(
                &own,
                "cache_unsupported",
                why,
            )));
            return;
        }
    };
    let (stem, name, meta) = match last_kept(plan, &identity.digest) {
        Ok(Ok(found)) => found,
        Ok(Err(other)) => {
            let other = other.map_or_else(String::new, |o| {
                format!("{o} is another model's and is left as it is; ")
            });
            note(format!(
                "on: {other}no {own} in the cache folder yet; the stop writes it and the next start reads it"
            ));
            let mut m = fields(&own, true);
            m.insert("found".to_owned(), json!(false));
            event::emit(&Event::CacheRestored(&m));
            return;
        }
        Err((name, e)) => {
            let why = format!("cannot look for {name} in the cache folder: {e}");
            note(format!("not restored, the cache starts empty: {why}"));
            event::emit(&Event::CacheRestored(&refused(
                &name,
                "cache_unreadable",
                &why,
            )));
            return;
        }
    };
    let age = meta
        .modified()
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok());
    match cachestore::load_file(state, &stem, None, false) {
        Ok(v) => {
            let loaded = v["loaded"].as_array().map_or(&[][..], Vec::as_slice);
            let (n, tokens, bytes) = totals(loaded);
            let ms = ms_since(t);
            let written = age.map_or_else(String::new, |a| format!(", written {} ago", ago(a)));
            note(format!(
                "restored {n} entr{} ({tokens} tokens, {}) from {name}{written} in {ms:.0} ms",
                if n == 1 { "y" } else { "ies" },
                size(bytes)
            ));
            let mut m = fields(&name, true);
            m.insert("found".to_owned(), json!(true));
            m.insert("entries".to_owned(), json!(n));
            m.insert("tokens".to_owned(), json!(tokens));
            m.insert("bytes".to_owned(), json!(bytes));
            if let Some(a) = age {
                m.insert("age_s".to_owned(), json!(a.as_secs()));
            }
            m.insert("ms".to_owned(), json!(ms));
            event::emit(&Event::CacheRestored(&m));
        }
        Err(r) => not_restored(state, &name, &r),
    }
}

/// The line and event of a file that was not put back: the route's refusal, in its own words and code.
fn not_restored(state: &State, name: &str, r: &Refusal) {
    state.shared.note(format!(
        "bloomery-serve: cache keep: {name} not restored, the cache starts empty: {} ({})",
        r.message, r.name
    ));
    event::emit(&Event::CacheRestored(&refused(name, r.name, &r.message)));
}

// ---------------------------------------------------------------------- stop

/// What the engine thread gathered at the stop, for [`save`].
pub(crate) struct Gather {
    /// The slots' sequences, with their slot numbers.
    pub slots: Vec<(usize, Saveable)>,
    /// Why a slot's state was left out (a sequence with no byte form, a state parked as ids alone).
    pub left_out: Vec<String>,
    /// The named caches.
    pub named: Vec<Saveable>,
    /// The prompt-cache states with no name, which a file does not keep.
    pub unnamed: usize,
    /// The prompt cache's budget in bytes: 0 when the cache is off.
    pub budget: u64,
    /// The engine's failure while gathering, which ends the keep.
    pub failed: Option<String>,
    /// The time the engine thread spent gathering.
    pub gather_ms: f64,
}

/// The name an entry from slot `i` has in the file.
fn slot_name(i: usize) -> String {
    format!("restart-slot-{i}")
}

/// Whether `name` is one the keep gives its own entries: `restart-slot-<i>`, or `restart-before-slot-<i>` (with
/// a count after it where there are several). A cache the user names is never one of them, so the keep never
/// drops or renames it.
fn is_kept_name(name: &str) -> bool {
    let key = cache_name_key(name);
    key.strip_prefix("restart-slot-")
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        || key.starts_with("restart-before-slot-")
}

/// What [`assemble`] made of the slots and the caches: the items of the file in the order they are kept when
/// the budget cannot hold them all, and what became of the keep's own entries the last start restored.
struct Assembled {
    items: Vec<Saveable>,
    /// A restored entry a slot's state extends, which the slot's replaces: its name and tokens.
    replaced: Vec<String>,
    /// A restored entry no slot extends, kept beside the slot's state under a name of its own because the slot
    /// takes its name: the old name, the new one, the tokens.
    renamed: Vec<String>,
}

/// The items of a file. Each slot's sequence goes under its own name first. A cache the keep itself gave a name
/// at the last stop and the last start restored (`restart-slot-<i>`, `restart-before-slot-<i>`) is dropped when
/// any slot's ids extend it (the slot is that conversation, later: the slot's state is the newer and holds all
/// of it), and kept when no slot does, under a name of its own where its name is a slot's now
/// (`restart-before-slot-<i>`, a count after it for a second). The caches the user named are written as they
/// are. The order is the one kept first when the budget is short: the slots, the user's caches, the older
/// entries of the keep.
fn assemble(slots: Vec<(usize, Saveable)>, named: Vec<Saveable>) -> Assembled {
    let mut items = Vec::with_capacity(slots.len() + named.len());
    let mut slot_keys = HashSet::new();
    for (i, mut it) in slots {
        let name = slot_name(i);
        slot_keys.insert(cache_name_key(&name));
        it.name = Some(name);
        items.push(it);
    }
    let slots = items.len();
    let mut replaced = Vec::new();
    let mut theirs = Vec::new();
    let mut own = Vec::new();
    for it in named {
        let name = it.name.clone().unwrap_or_default();
        if !is_kept_name(&name) {
            theirs.push(it);
        } else if items[..slots].iter().any(|s| s.held.starts_with(&it.held)) {
            replaced.push(format!("{name} ({} tokens)", it.held.len()));
        } else {
            own.push(it);
        }
    }
    let key_of = |it: &Saveable| cache_name_key(it.name.as_deref().unwrap_or_default());
    let mut used: HashSet<String> = slot_keys.clone();
    used.extend(theirs.iter().map(key_of));
    let (clash, plain): (Vec<_>, Vec<_>) = own
        .into_iter()
        .partition(|it| slot_keys.contains(&key_of(it)));
    used.extend(plain.iter().map(key_of));
    items.extend(theirs);
    items.extend(plain);
    let mut renamed = Vec::new();
    for mut it in clash {
        let from = it.name.take().unwrap_or_default();
        let slot = cache_name_key(&from)
            .strip_prefix("restart-slot-")
            .unwrap_or("0")
            .to_owned();
        let mut to = format!("restart-before-slot-{slot}");
        let mut count = 2;
        while used.contains(&cache_name_key(&to)) {
            to = format!("restart-before-slot-{slot}-{count}");
            count += 1;
        }
        used.insert(cache_name_key(&to));
        renamed.push(format!("{from} -> {to} ({} tokens)", it.held.len()));
        it.name = Some(to);
        items.push(it);
    }
    Assembled {
        items,
        replaced,
        renamed,
    }
}

/// The items that fit `budget` bytes in the order given, each state charged its own bytes
/// (`Saved::n_bytes`) as the next start's load charges it, and what was left out, in words. A left-out slot's
/// copy still runs on the engine's copy stream and lands here, before the engine closes.
fn fit(items: Vec<Saveable>, budget: u64) -> (Vec<Saveable>, Vec<String>) {
    let mut used = 0u64;
    let mut kept = Vec::with_capacity(items.len());
    let mut left = Vec::new();
    for it in items {
        let bytes = it.state.n_bytes();
        if used.saturating_add(bytes) <= budget {
            used += bytes;
            kept.push(it);
            continue;
        }
        if let Some(p) = &it.copy {
            let _ = p.flight().wait();
        }
        let beside = if used == 0 {
            String::new()
        } else {
            format!(" beside the {} kept before it", size(used))
        };
        left.push(format!(
            "{} ({} tokens, {}) does not fit --cache-ram {}{beside}",
            it.name.as_deref().unwrap_or("an entry"),
            it.held.len(),
            size(bytes),
            size(budget)
        ));
    }
    (kept, left)
}

/// Why the engine would not give a slot's state, in words.
pub(crate) fn why(r: &SaveRefused) -> String {
    match r {
        SaveRefused::NoName(n) => format!("no cache is named {n:?}"),
        SaveRefused::Empty(_) => "it holds nothing".to_owned(),
        SaveRefused::Parked(_) => "its state is parked off the engine".to_owned(),
        SaveRefused::Unsupported(what) => format!("the engine does not support {what}"),
        SaveRefused::State(e) => e.to_string(),
        SaveRefused::Fatal(e) => e.to_string(),
    }
}

/// The keep of the stop, on the engine thread after the loop left and before the engine closes; the stop waits for
/// it for [`SAVE_BOUND`]. What can be known without the engine is checked first, so that a server that keeps
/// nothing (a seat with no cache file, a cache budget of 0) begins no copy of any slot: the engine's copies are
/// begun by `gather` only for a save that will run. `gather` and the save are one guarded call: a panic in either
/// is the line and the event of a stop that kept nothing, and the engine thread goes on to close the engine and
/// end, so that the stop's wait ends by the thread and not by its bound.
pub(crate) fn keep(sh: &Shared, plan: &Plan, budget: u64, gather: impl FnOnce() -> Gather) {
    if plan.told.load(Ordering::SeqCst) {
        // The stop gave up on the keep while the loop was in its last call ([`gave_up`]): the process is ending.
        return;
    }
    let identity = match &plan.identity {
        Ok(i) => i.clone(),
        Err(why) => return plan.not_kept(sh, why, "cache_unsupported"),
    };
    if budget == 0 {
        return plan.not_kept(
            sh,
            "the prompt cache is off (--cache-ram 0), so a restart has nowhere to put the state",
            "cache_off",
        );
    }
    let kept = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let g = gather();
        save(sh, plan, identity, g);
    }));
    if let Err(p) = kept {
        let why = crate::api::panic_text(&*p);
        plan.tell(
            sh,
            Some(format!("not saved: the keep panicked: {why}")),
            refused(&plan.file_name(), "panicked", &why),
        );
    }
}

/// The save of the stop: the gathered states written to the file, then one line and one `cache_kept` event.
fn save(sh: &Shared, plan: &Plan, identity: Identity, g: Gather) {
    let name = plan.file_name();
    if let Some(why) = &g.failed {
        return plan.not_kept(sh, &format!("the engine failed: {why}"), "engine_failed");
    }
    let mut left = g.left_out;
    let Assembled {
        items,
        replaced,
        renamed,
    } = assemble(g.slots, g.named);
    if items.is_empty() {
        let tail = if g.unnamed > 0 {
            format!(" ({} unnamed state(s) are not kept in a file)", g.unnamed)
        } else {
            String::new()
        };
        let left = if left.is_empty() {
            String::new()
        } else {
            format!("; left out: {}", left.join("; "))
        };
        return plan.not_kept(
            sh,
            &format!("no slot holds a state a file can keep and no cache is named{tail}{left}"),
            "cache_empty",
        );
    }
    let (items, over) = fit(items, g.budget);
    left.extend(over);
    if items.is_empty() {
        return plan.not_kept(
            sh,
            &format!(
                "no state fits --cache-ram {}; left out: {}",
                size(g.budget),
                left.join("; ")
            ),
            "cache_over_budget",
        );
    }
    let t = Instant::now();
    let _lock = cachestore::lock_file(&plan.root.dir().join(&name));
    let gathered = Gathered {
        items,
        unnamed: g.unnamed,
    };
    let digest = identity.digest.clone();
    match cachestore::write_file(
        &plan.root,
        &plan.stem,
        identity,
        gathered,
        true,
        (g.gather_ms, g.gather_ms),
    ) {
        Ok(v) => {
            let entries = v["entries"].as_array().map_or(&[][..], Vec::as_slice);
            let (n, tokens, bytes) = totals(entries);
            let ms = g.gather_ms + ms_since(t);
            let mut line = format!(
                "kept {n} entr{} ({tokens} tokens, {}) in {name} in {ms:.0} ms",
                if n == 1 { "y" } else { "ies" },
                size(bytes)
            );
            if !replaced.is_empty() {
                line.push_str(&format!(
                    "; replaced by the slot's later state: {}",
                    replaced.join(", ")
                ));
            }
            if !renamed.is_empty() {
                line.push_str(&format!(
                    "; kept from the stop before under a new name: {}",
                    renamed.join(", ")
                ));
            }
            if !left.is_empty() {
                line.push_str(&format!("; left out: {}", left.join("; ")));
            }
            let removed = remove_legacy(plan, &digest);
            if let Some(said) = &removed {
                line.push_str(said);
            }
            let mut m = fields(&name, true);
            m.insert("entries".to_owned(), json!(n));
            m.insert("tokens".to_owned(), json!(tokens));
            m.insert("bytes".to_owned(), json!(bytes));
            m.insert("file_bytes".to_owned(), v["bytes"].clone());
            m.insert("ms".to_owned(), json!(ms));
            if !replaced.is_empty() {
                m.insert("replaced".to_owned(), json!(replaced));
            }
            if !renamed.is_empty() {
                m.insert("renamed".to_owned(), json!(renamed));
            }
            if !left.is_empty() {
                m.insert("left_out".to_owned(), json!(left));
            }
            plan.tell(sh, Some(line), m);
        }
        Err(r) => {
            plan.tell(
                sh,
                Some(format!(
                    "not saved: {} ({}); {name} of the stop before is kept",
                    r.message, r.name
                )),
                refused(&name, r.name, &r.message),
            );
        }
    }
}

/// The file of the old name, removed once the model's own holds the state, where it is this model's; what the stop's
/// line says of it, `None` where there is no such file of this model.
fn remove_legacy(plan: &Plan, digest: &str) -> Option<String> {
    let name = format!("{LEGACY}{}", cachefile::SUFFIX);
    let _lock = cachestore::lock_file(&plan.root.dir().join(&name));
    if made_by(&plan.root, &name).is_none_or(|d| d != digest) {
        return None;
    }
    Some(match plan.root.remove(&name) {
        Ok(()) => format!("; removed {name}, this model's file under its old name"),
        Err(e) => format!("; {name}, this model's file under its old name, stays: {e}"),
    })
}

#[cfg(test)]
#[path = "restartcache_tests.rs"]
mod keep_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A state's size reads as MiB below a GiB and GiB with one decimal from it.
    #[test]
    fn sizes_read_in_mib_and_gib() {
        assert_eq!(size(0), "0.0 MiB");
        assert_eq!(size(3 << 19), "1.5 MiB");
        assert_eq!(size(1 << 30), "1.0 GiB");
        assert_eq!(size(5 << 29), "2.5 GiB");
    }

    /// The file's name is the reserved word, then the model digest's first digits, then the container's suffix.
    #[test]
    fn the_file_carries_the_models_digest() {
        let digest = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert_eq!(stem_of(digest), "restart-0123456789ab");
        assert_eq!(
            cachefile::file_name_of(&stem_of(digest)).unwrap(),
            "restart-0123456789ab.bcache"
        );
        assert_eq!(slot_name(3), "restart-slot-3");
    }
}
