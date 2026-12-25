//! The pick of a start by name: the catalog row of a model that holds on this machine
//! ([`hf::catalog::pick`]), asked what only the machine can say.
//!
//! A row's files come from its repo's listing at the row's pinned revision (one listing a repo and
//! revision), less what the cache holds. A row is planned by the server's own `--plan` on the
//! row's header, in a child process of this binary that runs under the user's flags and
//! environment and answers with one JSON line ([`hf::catalog::read_plan`]): a verified cached set
//! is planned from its first shard, any other from a header-only copy of it under the cache's
//! `headers` directory, which costs the header's bytes and not the download. The rows are taken
//! in rank order and a row that cannot beat the plan in hand is neither listed nor read
//! ([`hf::catalog::pick`]). The models of a `--recommend` are picked side by side, each model's own
//! rows in rank order (a row's answer decides whether the next is asked), and at most
//! [`Pool::children`] plan children run at once, the models that wait served in catalog order. Each
//! child is handed the census and the host room the pick's own process read once ([`Pool`]), so a child opens
//! no context and no sibling's context is counted in the card's free bytes. At most
//! [`CALLS_AT_ONCE`] hub calls (listings, header ranges) run at once.
//!
//! A row listed at a commit is read from the listing the pick kept at the commit when the ask takes
//! kept listings ([`Ask::kept_listings`]). A listing the network refuses leaves the cache to
//! stand in, as `--hf` does; any other failure of a listing ends the pick by name. A row whose
//! header cannot be read or whose child gives no answer is rejected as `plan:header` or
//! `plan:probe`, with the cause on stderr; a row the seat plans only from its whole files
//! ([`catalog::plans_from_header`]) whose set the cache does not hold is `needs-download`, and no
//! header is read for it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, PoisonError, mpsc};

use hf::catalog::{
    self, Avail, CatalogRef, Kind, Machine, Model, Outcome, Plan, Refusal, Row, recommend,
};
use hf::fetch::{Client, NOT_THERE_HINT, verified_entries};
use hf::{Entry, HfError};

use crate::GateError;

/// What a pick is asked.
pub struct Ask<'a> {
    /// The model, and the variant the start named, if any.
    pub target: &'a CatalogRef,
    /// The card class and the cache's room.
    pub machine: &'a Machine,
    /// The user's flags, which every probe's `--plan` runs under (the model flags are out).
    pub flags: &'a [String],
    /// `--revision`: every row is read at it instead of its pinned commit.
    pub revision: Option<&'a str>,
    /// Whether a listing the pick kept at a commit stands for the hub's: a pick that only reports
    /// (`--recommend`, `--dry-run`) takes it, a start that downloads lists live.
    pub kept_listings: bool,
}

/// How a pick of several models runs, and what its children are handed.
pub struct Pool<'a> {
    /// The plan children that run at once; 1 runs them one after another.
    pub children: usize,
    /// The census text each child reads instead of opening a context ([`crate::gpu_census::GIVEN`]),
    /// asked for as a child is started, so a pick may still be reading it while the hub is asked;
    /// `None` leaves each child to read its own.
    pub census: Option<&'a (dyn Fn() -> Result<String, String> + Sync)>,
    /// The host's room in bytes each child plans with (`BLOOMERY_HOST_ROOM`) instead of reading
    /// `/proc/meminfo` itself: the siblings' own memory is not counted in it. `None` leaves each
    /// child to read its own.
    pub host_room: Option<u64>,
    /// The machine with nothing else holding its room, which the pick asks again of each row the
    /// room now refuses for lack of room ([`recommend::decide`]): the document says which models
    /// fit the machine and not now. `None` asks no machine and prints `machine_pick` null
    /// (a start by name that serves, which has no use for it).
    pub machine: Option<MachineRoom<'a>>,
}

/// What a plan child is handed to plan the machine with nothing else holding it.
pub struct MachineRoom<'a> {
    /// The census text of the cards whole ([`crate::gpu_census::empty_given_text`]).
    pub census: &'a (dyn Fn() -> Result<String, String> + Sync),
    /// The host's capacity in bytes ([`model::placement::workstation::host_capacity_read`]).
    pub host_room: u64,
}

/// The room a plan is asked in: the room now, or the machine's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Room {
    Now,
    Machine,
}

/// The plan children a `--recommend` runs at once on a machine of `cores` physical cores when
/// `BLOOMERY_PICK_JOBS` is unset: a quarter of them, at least 1 and at most 8. A child is one
/// core of work, and the children slow each other (shared caches and the memory bus under the
/// page faults of a 90 MB binary) well before the cores are all busy.
#[must_use]
pub fn default_children(cores: usize) -> usize {
    (cores / 4).clamp(1, 8)
}

/// The most hub calls (a listing, a header range) a pick has in flight at once: a stream of the
/// header reads moves about a thirtieth of what the link carries, and the link's rate stops
/// growing past about this many.
pub const CALLS_AT_ONCE: usize = 24;

/// A count of places taken in order of priority: the waiter with the least priority number goes
/// first, so the models of a pick that wait for a child are served in catalog order.
struct Slots {
    max: usize,
    state: Mutex<SlotState>,
    changed: Condvar,
}

#[derive(Default)]
struct SlotState {
    busy: usize,
    waiting: BTreeSet<(usize, u64)>,
    tickets: u64,
}

/// A place of [`Slots`], given back when dropped.
struct Place<'a>(&'a Slots);

impl Slots {
    fn new(max: usize) -> Slots {
        Slots {
            max: max.max(1),
            state: Mutex::new(SlotState::default()),
            changed: Condvar::new(),
        }
    }

    /// A place, waiting until one is free and no waiter of a lesser priority number is.
    fn take(&self, priority: usize) -> Place<'_> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let me = (priority, state.tickets);
        state.tickets += 1;
        state.waiting.insert(me);
        while state.busy >= self.max || state.waiting.first() != Some(&me) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.waiting.remove(&me);
        state.busy += 1;
        drop(state);
        self.changed.notify_all();
        Place(self)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .busy -= 1;
        self.0.changed.notify_all();
    }
}

/// A row the seat plans only from its whole files, whose set the cache does not hold.
#[derive(Debug)]
struct NeedsDownload;

impl std::fmt::Display for NeedsDownload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the seat plans this row only from its whole files, and the cache lacks them")
    }
}

impl std::error::Error for NeedsDownload {}

/// One repo at one revision, as the pick reads it.
struct Repo {
    /// The listing; `None` where the hub could not be reached and the cache stands in.
    listed: Option<Vec<Entry>>,
    /// The cache's verified files.
    cached: Vec<Entry>,
}

impl Repo {
    /// The cached checkpoint index, only when it matches the revision being planned.
    fn index(&self, row: &Row, root: &Path) -> Result<Option<PathBuf>, HfError> {
        let entries = self.listed.as_deref().unwrap_or(&self.cached);
        if row.kind != Kind::Folder {
            return Ok(None);
        }
        hf::checkpoint_index(entries)
            .filter(|index| catalog::is_cached(index, &self.cached))
            .map(|index| hf::cache_path(root, row.repo, &index.path))
            .transpose()
    }

    /// What the listing (or the cache standing in for it) and the cache say of `row`'s files.
    fn avail(&self, row: &Row, root: &Path) -> Result<Avail, HfError> {
        let index = self.index(row, root)?;
        match &self.listed {
            Some(entries) => {
                catalog::availability(row, entries, &self.cached, index.as_deref(), &|file| {
                    hf::fetch::held_bytes(root, row.repo, file)
                })
            }
            None => Ok(catalog::availability_offline(
                row,
                &self.cached,
                index.as_deref(),
            )),
        }
    }
}

/// What the pick has read of the hub and the cache.
struct Reader<'a> {
    client: &'a Client,
    /// The models' folder: the verified files and the whole sets.
    root: &'a Path,
    /// The pick's metadata: the listings it keeps and the header-only copies.
    meta: &'a Path,
    revision: Option<&'a str>,
    /// Whether a kept listing stands for the hub's ([`Ask::kept_listings`]).
    kept: bool,
    model: &'static Model,
    /// The children's places, taken in this model's priority number.
    slots: &'a Slots,
    priority: usize,
    /// What each child is handed ([`Pool`]).
    pool: &'a Pool<'a>,
    /// Set once a model's pick has failed: the others stop asking.
    stop: &'a AtomicBool,
    repos: BTreeMap<(String, String), Repo>,
    /// The file or folder each row was planned from, by repo and variant: a row asked in two rooms
    /// reads its header from the hub once.
    headers: BTreeMap<(String, String), PathBuf>,
    /// The first failure of a read that has no row to blame; it ends the pick.
    failure: Option<GateError>,
}

impl Reader<'_> {
    /// The revision `row` is read at.
    fn revision_of(&self, row: &Row) -> String {
        self.revision.unwrap_or(row.revision).to_owned()
    }

    /// `row`'s repo at its revision, listed once.
    fn repo(&mut self, row: &Row) -> Result<&Repo, HfError> {
        let key = (row.repo.to_owned(), self.revision_of(row));
        if !self.repos.contains_key(&key) {
            let cached = verified_entries(self.root, row.repo)?;
            let listed = if self.client.offline {
                None
            } else {
                match self
                    .client
                    .listing_kept(row.repo, &key.1, self.meta, self.kept)
                {
                    Ok(entries) => Some(entries),
                    Err(HfError::Network { why, .. } | HfError::Unavailable { why, .. }) => {
                        eprintln!(
                            "bloomery-serve: pick: {}: no listing ({why}); the cache stands in",
                            row.repo
                        );
                        None
                    }
                    // A repo or revision the hub does not have lists no file: its rows are not in the repo.
                    Err(HfError::Curl { why, .. }) if why.contains(NOT_THERE_HINT) => {
                        eprintln!(
                            "bloomery-serve: pick: {} at {}: the hub has no such repo or revision",
                            row.repo, key.1
                        );
                        Some(Vec::new())
                    }
                    Err(e) => return Err(e),
                }
            };
            self.repos.insert(key.clone(), Repo { listed, cached });
        }
        Ok(&self.repos[&key])
    }

    /// What the listing and the cache hold of `row`.
    fn avail(&mut self, row: &Row) -> Result<Avail, HfError> {
        let root = self.root;
        self.repo(row)?.avail(row, root)
    }

    /// The file or folder the seat plans `row` from ([`Reader::read_header`]), read once.
    fn header(&mut self, row: &Row) -> Result<PathBuf, GateError> {
        let key = (row.repo.to_owned(), row.variant.to_owned());
        if let Some(path) = self.headers.get(&key) {
            return Ok(path.clone());
        }
        let path = self.read_header(row)?;
        self.headers.insert(key, path.clone());
        Ok(path)
    }

    /// The file or folder the seat plans `row` from: the cache's own when it holds the whole set,
    /// else a header-only copy.
    fn read_header(&mut self, row: &Row) -> Result<PathBuf, GateError> {
        let (client, root, meta) = (self.client, self.root, self.meta);
        let revision = self.revision_of(row);
        let repo = self.repo(row)?;
        // Where no listing could be read the verified files are all there is.
        let entries: &[Entry] = repo.listed.as_deref().unwrap_or(&repo.cached);
        let index = repo.index(row, root)?;
        let files = catalog::row_files(row, entries, index.as_deref())?
            .ok_or_else(|| format!("{}: the listing lacks {}", row.repo, row.variant))?;
        if files
            .iter()
            .all(|file| catalog::is_cached(file, &repo.cached))
        {
            return match row.kind {
                Kind::Gguf => {
                    let first = files
                        .first()
                        .ok_or_else(|| format!("{}: the set has no file", row.repo))?;
                    Ok(hf::cache_path(root, row.repo, &first.path)?)
                }
                Kind::Folder => Ok(root.join(row.repo)),
            };
        }
        if repo.listed.is_none() {
            return Err(
                format!("{}: no listing, and the cache holds no whole set", row.repo).into(),
            );
        }
        if !catalog::plans_from_header(self.model, row) {
            return Err(NeedsDownload.into());
        }
        sparse(client, root, meta, row, &revision, &files)
    }

    /// The seat's plan of `row` in `room`, as a rejection or a plan.
    fn probe(
        &mut self,
        row: &'static Row,
        exe: &Path,
        flags: &[String],
        room: Room,
    ) -> Result<Plan, Refusal> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(Refusal::of_code("probe"));
        }
        eprintln!(
            "bloomery-serve: pick: planning {}:{}{}",
            row.repo,
            row.variant,
            if room == Room::Machine {
                " on the machine, nothing else holding it"
            } else {
                ""
            }
        );
        let header = match self.header(row) {
            Ok(path) => path,
            Err(e) if e.downcast_ref::<NeedsDownload>().is_some() => {
                eprintln!("bloomery-serve: pick: {}:{}: {e}", row.repo, row.variant);
                return Err(Refusal::of_code(catalog::NEEDS_DOWNLOAD));
            }
            Err(e) => {
                eprintln!("bloomery-serve: pick: {}:{}: {e}", row.repo, row.variant);
                return Err(Refusal::of_code("header"));
            }
        };
        let asked = std::time::Instant::now();
        let place = self.slots.take(self.priority);
        let waited = asked.elapsed();
        let plan = match (room, &self.pool.machine) {
            (Room::Machine, Some(machine)) => run_plan(
                exe,
                &header,
                flags,
                Some(machine.census),
                Some(machine.host_room),
            ),
            (Room::Machine, None) => Err(Refusal::of_code("probe")),
            (Room::Now, _) => run_plan(exe, &header, flags, self.pool.census, self.pool.host_room),
        };
        drop(place);
        eprintln!(
            "bloomery-serve: pick: {}:{}: waited {:.2} s for a place, planned in {:.2} s",
            row.repo,
            row.variant,
            waited.as_secs_f64(),
            (asked.elapsed() - waited).as_secs_f64()
        );
        plan
    }
}

/// `files` of `row` as a header-only copy under the cache, and the path the seat opens it by.
#[cfg(feature = "checkpoint")]
fn sparse(
    client: &Client,
    _root: &Path,
    meta: &Path,
    row: &Row,
    revision: &str,
    files: &[Entry],
) -> Result<PathBuf, GateError> {
    use model_hf::remote;
    let dir = remote::headers_dir(meta, row.repo, revision);
    match row.kind {
        Kind::Gguf => {
            let paths = remote::sparse_set(
                client,
                row.repo,
                revision,
                files,
                &dir,
                &mut |_: &Entry, _: &remote::HeaderStat| {},
            )?;
            paths
                .into_iter()
                .next()
                .ok_or_else(|| format!("{}: the set has no file", row.repo).into())
        }
        Kind::Folder => Ok(remote::sparse_checkpoint(
            client,
            row.repo,
            revision,
            files,
            &dir,
            &mut |_: &Entry| {},
        )?),
    }
}

/// A build without the checkpoint feature reads no remote header.
#[cfg(not(feature = "checkpoint"))]
fn sparse(
    _client: &Client,
    _root: &Path,
    _meta: &Path,
    row: &Row,
    _revision: &str,
    _files: &[Entry],
) -> Result<PathBuf, GateError> {
    Err(format!(
        "{}: not in the cache, and this build reads no remote header (it has no checkpoint \
         feature); start it with --hf {}",
        row.repo,
        row.hf()
    )
    .into())
}

/// The last non-empty line of a child's stderr.
fn last_line(stderr: &[u8]) -> String {
    String::from_utf8_lossy(stderr)
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("it printed nothing")
        .to_owned()
}

/// `exe -m header <flags> --plan --json`, and its answer: the plan or its refusal; a child that
/// cannot be run or gives no plan line is the refusal `probe`, with the cause on stderr.
fn run_plan(
    exe: &Path,
    header: &Path,
    flags: &[String],
    census: Option<&(dyn Fn() -> Result<String, String> + Sync)>,
    host_room: Option<u64>,
) -> Result<Plan, Refusal> {
    let failed = |why: String| {
        eprintln!("bloomery-serve: pick: {why}");
        Refusal::of_code("probe")
    };
    let mut child = Command::new(exe);
    child
        .arg("-m")
        .arg(header)
        .args(flags)
        .args(["--plan", "--json"])
        .env_remove("BLOOMERY_REF_MODEL")
        // The pick's own lever: a child that reads it would note it as not applied.
        .env_remove(bloomery_levers::PICK_JOBS);
    match census {
        Some(census) => child.env(crate::gpu_census::GIVEN, census().map_err(failed)?),
        None => child.env_remove(crate::gpu_census::GIVEN),
    };
    if let Some(room) = host_room {
        child.env(bloomery_levers::HOST_ROOM, room.to_string());
    }
    let out = os::output(&mut child).map_err(|e| failed(format!("{}: {e}", exe.display())))?;
    match catalog::read_plan(&String::from_utf8_lossy(&out.stdout)) {
        Ok(answer) => answer,
        Err(why) => Err(failed(format!(
            "the plan of {} ended {} with no answer ({why}): {}",
            header.display(),
            out.status,
            last_line(&out.stderr)
        ))),
    }
}

/// Why a pick found no row, for the class of refusal it ends in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// No row of the model is in its repo.
    NotInRepo,
    /// No listing could be read and the cache holds none of the rows.
    Offline,
    /// The seat's plan refuses the rows that are there, or they are held only slower than
    /// nothing: the model does not fit as asked.
    NoFit,
    /// The seat's plan refused every considered row for one reason that is a class of its own
    /// (`unsupported`, `usage` or `lever`, as the plan's refusal names it): the start ends in that
    /// class, not as a fit refusal.
    PlanRefused(String),
    /// Every row of the model is one a start by name never takes on its own (an explicit-only
    /// format, a row nobody has verified), so none was asked about the machine: it fits or not,
    /// nobody knows. A start that names a variant takes it.
    NamedOnly,
}

/// The class of an outcome with no picked row: the one reason every rejection of a considered row
/// shares when they share one, else [`Why::NoFit`]. A row the pick filtered by policy (an
/// explicit-only format, an unverified row) was never a candidate, so it does not decide the class;
/// a model with no other row is [`Why::NamedOnly`], not a fit refusal.
#[must_use]
pub fn why_none(outcome: &Outcome) -> Why {
    use catalog::Reason;
    let considered: Vec<&Reason> = outcome
        .rejected
        .iter()
        .map(|r| &r.why)
        .filter(|why| !matches!(why, Reason::ExplicitOnly | Reason::Unverified))
        .collect();
    if considered.is_empty() && !outcome.rejected.is_empty() {
        return Why::NamedOnly;
    }
    let all =
        |want: fn(&Reason) -> bool| !considered.is_empty() && considered.iter().all(|r| want(r));
    if all(|why| matches!(why, Reason::NotInRepo)) {
        Why::NotInRepo
    } else if all(|why| matches!(why, Reason::OfflineUncached)) {
        Why::Offline
    } else if let Some(code) = shared_class(&considered) {
        Why::PlanRefused(code)
    } else {
        Why::NoFit
    }
}

/// The plan refusal code every one of `whys` carries, when it is one of the classes a start can
/// end in besides a fit refusal.
fn shared_class(whys: &[&catalog::Reason]) -> Option<String> {
    let mut codes = whys.iter().map(|why| match why {
        catalog::Reason::Plan { code, .. } => Some(code.as_str()),
        _ => None,
    });
    let first = codes.next()??;
    (["unsupported", "usage", "lever"].contains(&first) && codes.all(|code| code == Some(first)))
        .then(|| first.to_owned())
}

/// What every pick of a process reads once: the hub client, the models' folder, the metadata's
/// and the server's own path.
#[derive(Clone)]
struct Env {
    client: Client,
    root: PathBuf,
    meta: PathBuf,
    exe: PathBuf,
}

impl Env {
    fn open() -> Result<Env, GateError> {
        let root = super::cache_root()?;
        let meta = hf::process_meta_root(&root);
        let client = Client::new(root.clone())?;
        let exe = std::env::current_exe().map_err(|e| format!("the server's own path: {e}"))?;
        Ok(Env {
            client,
            root,
            meta,
            exe,
        })
    }
}

/// The pick of `ask` on `env`: its rows in rank order, each plan child waiting for a place of
/// `slots` in `priority`'s turn.
fn choose_in(
    ask: &Ask<'_>,
    env: &Env,
    slots: &Slots,
    priority: usize,
    pool: &Pool<'_>,
    stop: &AtomicBool,
) -> Result<Outcome, GateError> {
    let reader = RefCell::new(Reader {
        client: &env.client,
        root: &env.root,
        meta: &env.meta,
        revision: ask.revision,
        kept: ask.kept_listings,
        model: ask.target.model,
        slots,
        priority,
        pool,
        stop,
        repos: BTreeMap::new(),
        headers: BTreeMap::new(),
        failure: None,
    });
    let mut avail = |row: &'static Row| -> Avail {
        let mut read = reader.borrow_mut();
        if stop.load(Ordering::Relaxed) {
            return Avail::NotInRepo;
        }
        match read.avail(row) {
            Ok(avail) => avail,
            Err(e) => {
                if read.failure.is_none() {
                    read.failure = Some(e.into());
                }
                Avail::NotInRepo
            }
        }
    };
    let mut probe = |row: &'static Row| -> Result<Plan, Refusal> {
        reader
            .borrow_mut()
            .probe(row, &env.exe, ask.flags, Room::Now)
    };
    let outcome = if pool.machine.is_some() {
        let mut on_machine = |row: &'static Row| -> Result<Plan, Refusal> {
            reader
                .borrow_mut()
                .probe(row, &env.exe, ask.flags, Room::Machine)
        };
        recommend::decide(
            ask.target,
            ask.machine,
            &mut avail,
            &mut probe,
            &mut on_machine,
        )
    } else {
        catalog::pick(ask.target, ask.machine, &mut avail, &mut probe)
    };
    match reader.into_inner().failure {
        Some(e) => Err(e),
        None => Ok(outcome),
    }
}

/// The row a start by name takes with no plan: the one row of `target` the pick asks
/// ([`catalog::sole`]) whose whole set the cache holds, as the listing kept at its commit says
/// (`revision` replaces the row's, as in [`Ask::revision`]). It reads the cache and that listing
/// and nothing else: it asks the hub nothing, opens no card, runs no child. `None` where there is
/// no sole row, no kept listing (a floating revision keeps none), or the set is not whole in the
/// cache; the pick of [`choose`] answers those starts. Under `HF_HUB_OFFLINE` the cache's verified
/// files stand in for the listing, as they do in [`choose`].
pub fn cached_sole(
    target: &CatalogRef,
    revision: Option<&str>,
) -> Result<Option<catalog::Sole>, GateError> {
    let Some(sole) = catalog::sole(target) else {
        return Ok(None);
    };
    cached_in(&Env::open()?, sole, revision)
}

/// [`cached_sole`] of `sole` on `env`.
fn cached_in(
    env: &Env,
    sole: catalog::Sole,
    revision: Option<&str>,
) -> Result<Option<catalog::Sole>, GateError> {
    let row = sole.row;
    let cached = verified_entries(&env.root, row.repo)?;
    let listed = if env.client.offline {
        None
    } else {
        let rev = revision.unwrap_or(row.revision);
        match hf::fetch::kept_listing(&env.meta, row.repo, rev) {
            Some(entries) => Some(entries),
            None => return Ok(None),
        }
    };
    let held = Repo { listed, cached }.avail(row, &env.root)?;
    Ok(matches!(
        held,
        Avail::Present {
            download_bytes: 0,
            ..
        }
    )
    .then_some(sole))
}

/// The pick of `ask`: the row that holds, and every other row with its reason
/// ([`hf::catalog::pick`]). A listing that fails for a reason other than the network ends it
/// by name.
pub fn choose(ask: &Ask<'_>, pool: &Pool<'_>) -> Result<Outcome, GateError> {
    let env = Env::open()?;
    let slots = Slots::new(pool.children);
    choose_in(ask, &env, &slots, 0, pool, &AtomicBool::new(false))
}

/// The pick of each of `asks` side by side ([`Pool`]): `started` runs once, before the first hub
/// request and the first child, and `decided(i, answer)` as each ask's pick ends, in the order
/// they end, on the calling thread. Every ask is decided exactly once. A pick that fails ends the
/// others early, and the answers that follow it carry no row: the caller keeps the first `Err`.
pub fn choose_each(
    asks: &[Ask<'_>],
    pool: &Pool<'_>,
    started: impl FnOnce(),
    decided: &mut dyn FnMut(usize, Result<Outcome, String>),
) {
    each_in(Env::open(), asks, pool, started, decided);
}

/// [`choose_each`] on `env`, which did or did not open: an environment that did not is the answer
/// of every ask.
fn each_in(
    env: Result<Env, GateError>,
    asks: &[Ask<'_>],
    pool: &Pool<'_>,
    started: impl FnOnce(),
    decided: &mut dyn FnMut(usize, Result<Outcome, String>),
) {
    started();
    let env = match env {
        Ok(env) => env,
        Err(e) => {
            let why = e.to_string();
            for i in 0..asks.len() {
                decided(i, Err(why.clone()));
            }
            return;
        }
    };
    hf::fetch::limit_calls(CALLS_AT_ONCE);
    let slots = Slots::new(pool.children);
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        for (i, ask) in asks.iter().enumerate() {
            let tx = tx.clone();
            let (env, slots, stop) = (&env, &slots, &stop);
            scope.spawn(move || {
                let answer = choose_in(ask, env, slots, i, pool, stop).map_err(|e| e.to_string());
                // The receiver is gone only when the caller's `decided` panicked.
                let _ = tx.send((i, answer));
            });
        }
        drop(tx);
        for (i, answer) in rx {
            if answer.is_err() {
                stop.store(true, Ordering::Relaxed);
            }
            decided(i, answer);
        }
    });
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bloomery-pick-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    /// An executable shell script `body` named `name` in `dir`. A child process writes it: a file
    /// this process holds open to write is inherited by whatever another test forks meanwhile, and
    /// running it then is `Text file busy`.
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let written = Command::new("sh")
            .args([
                "-c",
                r#"printf '#!/bin/sh\n%s\n' "$2" > "$1" && chmod 755 "$1""#,
            ])
            .arg("sh")
            .args([path.as_os_str(), body.as_ref()])
            .status()
            .expect("sh");
        assert!(written.success(), "script {}: {written}", path.display());
        path
    }

    /// The probe's child is the server itself run as `-m <header> <flags> --plan --json`: its
    /// plan line is read whatever record lines share the output, its refusal is the row's
    /// rejection with the bytes it asked, and a child that prints no plan line, or does not run,
    /// is the rejection `probe`.
    #[test]
    fn a_plan_is_asked_of_a_child_run_on_the_rows_header() {
        let d = scratch("child");
        let plan = r#"{"schema":"bloomery.plan/1","seat":"glm","place":"a","place_why":"w","ctx":4096,"ctx_rule":"target","slots":1,"limit":8192,"host_bytes":0,"paged":0,"need":null}"#;
        let ok = script(
            &d,
            "ok",
            &format!(
                "echo 'plan a card=A6000'\necho '{plan}'\n# $1 $2 are -m and the header\necho \"$@\" >&2"
            ),
        );
        let got = run_plan(
            &ok,
            Path::new("/h/m.gguf"),
            &["--ctx-size".to_owned(), "99".to_owned()],
            None,
            None,
        );
        assert_eq!(
            got,
            Ok(Plan {
                place: "a".to_owned(),
                ctx: 4096,
                slots: 1,
                host_bytes: 0,
                paged_bytes: 0,
                tiers: None,
                fit: catalog::Fit::Planned,
                need_bytes: None,
            })
        );
        let refused = script(
            &d,
            "refused",
            r#"echo '{"schema":"bloomery.plan/1","refused":{"code":"no-fit","message":"m","need":5,"room":3,"ctx_fits":2048}}'; exit 80"#,
        );
        assert_eq!(
            run_plan(&refused, Path::new("/h/m.gguf"), &[], None, None),
            Err(Refusal {
                code: "no-fit".to_owned(),
                need_bytes: Some(5),
                room_bytes: Some(3),
                ctx_fits: Some(2048),
            })
        );
        let silent = script(&d, "silent", "echo boom >&2; exit 3");
        let got = run_plan(&silent, Path::new("/h/m.gguf"), &[], None, None).expect_err("no line");
        assert_eq!((got.code.as_str(), got.need_bytes), ("probe", None));
        let missing = run_plan(&d.join("absent"), Path::new("/h/m.gguf"), &[], None, None)
            .expect_err("absent");
        assert_eq!(missing.code, "probe");
        // The child is told the header and the user's flags, then the plan flags.
        let args = script(&d, "args", r#"echo "$@" > "$0.args"; exit 1"#);
        let _ = run_plan(
            &args,
            Path::new("/h/m.gguf"),
            &["--parallel".to_owned(), "2".to_owned()],
            None,
            None,
        );
        assert_eq!(
            std::fs::read_to_string(d.join("args.args"))
                .expect("args")
                .trim(),
            "-m /h/m.gguf --parallel 2 --plan --json"
        );
        std::fs::remove_dir_all(d).expect("clean");
    }

    /// A pick with no row ends in the class its rejections share: every row missing from the
    /// repo, every row uncached offline, else a fit refusal.
    #[test]
    fn a_pick_with_no_row_ends_in_the_class_its_rejections_share() {
        use catalog::{Reason, Rejected};
        let model = catalog::find("qwen3.8-flash-next").expect("model");
        let rejected = |whys: Vec<Reason>| Outcome {
            picked: None,
            machine_picked: None,
            rejected: whys
                .into_iter()
                .zip(model.rows)
                .map(|(why, row)| Rejected { row, why })
                .collect(),
        };
        let plan = |code: &str| Reason::Plan {
            code: code.to_owned(),
            need_bytes: Some(1),
            room_bytes: None,
            ctx_fits: None,
        };
        assert_eq!(why_none(&rejected(vec![])), Why::NoFit);
        assert_eq!(
            why_none(&rejected(vec![Reason::NotInRepo, Reason::NotInRepo])),
            Why::NotInRepo
        );
        assert_eq!(
            why_none(&rejected(vec![
                Reason::OfflineUncached,
                Reason::OfflineUncached
            ])),
            Why::Offline
        );
        assert_eq!(
            why_none(&rejected(vec![Reason::NotInRepo, plan("no-fit")])),
            Why::NoFit,
            "a mixed set of reasons is a fit refusal"
        );
        assert_eq!(why_none(&rejected(vec![plan("no-fit")])), Why::NoFit);
        assert_eq!(
            why_none(&rejected(vec![plan("unsupported"), plan("unsupported")])),
            Why::PlanRefused("unsupported".to_owned()),
            "rows the seat refuses as unsupported end as that class"
        );
        assert_eq!(
            why_none(&rejected(vec![plan("unsupported"), plan("no-fit")])),
            Why::NoFit,
            "a mixed set of refusals is a fit refusal"
        );
        assert_eq!(
            why_none(&rejected(vec![plan("refused"), plan("refused")])),
            Why::NoFit,
            "an unnamed refusal is no class of its own"
        );
        assert_eq!(
            why_none(&rejected(vec![
                Reason::OfflineUncached,
                Reason::ExplicitOnly,
                Reason::Unverified
            ])),
            Why::Offline,
            "a row the pick never took does not decide the class"
        );
        assert_eq!(
            why_none(&rejected(vec![Reason::ExplicitOnly, Reason::Unverified])),
            Why::NamedOnly,
            "rows none of which was a candidate were not asked, so they did not fail to fit"
        );
    }

    /// A row whose whole set the cache holds is planned from the cache's first shard, with no
    /// request to the hub; the bytes still to fetch are 0 and a row the listing lacks is
    /// not in the repo.
    #[test]
    fn a_cached_set_is_planned_from_the_cache() {
        let d = scratch("cached");
        let row = catalog::find("qwen3")
            .expect("model")
            .row("Q4_K_M")
            .expect("row");
        let file = "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf";
        let digest = "ab".repeat(32);
        let at = d.join(row.repo).join(file);
        std::fs::create_dir_all(at.parent().expect("parent")).expect("repo dir");
        std::fs::write(&at, b"0123456789").expect("model");
        std::fs::write(d.join(row.repo).join(format!("{file}.verified")), &digest).expect("marker");
        let listed = vec![Entry {
            path: file.to_owned(),
            size: 10,
            check: hf::Check::Sha256,
            digest,
        }];
        let client = Client {
            base: "http://hub.invalid".to_owned(),
            token: None,
            root: d.clone(),
            curl: "curl-is-never-run".into(),
            offline: false,
            revision: "main".to_owned(),
        };
        let slots = Slots::new(1);
        let stop = AtomicBool::new(false);
        let pool = NONE;
        let mut reader = Reader {
            client: &client,
            root: &d,
            meta: &d,
            revision: None,
            kept: false,
            model: catalog::find("qwen3").expect("model"),
            slots: &slots,
            priority: 0,
            pool: &pool,
            stop: &stop,
            repos: BTreeMap::new(),
            headers: BTreeMap::new(),
            failure: None,
        };
        reader.repos.insert(
            (row.repo.to_owned(), row.revision.to_owned()),
            Repo {
                listed: Some(listed),
                cached: verified_entries(&d, row.repo).expect("verified"),
            },
        );
        assert_eq!(
            reader.avail(row).expect("avail"),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
        assert_eq!(reader.header(row).expect("header"), at);
        let q8 = catalog::find("qwen3")
            .expect("model")
            .row("Q8_0")
            .expect("row");
        assert_eq!(reader.avail(q8).expect("avail"), Avail::NotInRepo);
        std::fs::remove_dir_all(d).expect("clean");
    }

    /// A scripted hub: a `curl` that counts its calls (`hub.calls`) and answers a listing of a
    /// repo from `listing/<owner>_<name>.json` (a repo with no such file is a 404), and a plan
    /// child that notes its start and its end (`child.log`) and the census it was handed
    /// and the host room (`child.census`), waits until the children the run overlaps are all
    /// started (`overlap`, a count the test writes: a rendezvous, not a sleep a loaded machine
    /// outruns), sleeps, then answers by the header's repo: a refusal for a repo of an
    /// odd-numbered model (`refuse`, a path fragment a line), a plan for every other. The answer
    /// is a function of the catalog's order and nothing else: a checksum of the header's whole
    /// path decided it before and put the process id (the scratch directory's name) into the
    /// parity, so one process in sixteen had every model's first row refused and no plan to
    /// compare (2026-12-06, round planfix: 7 of 100 runs red, 6.25 % of ids by derivation).
    struct Scripted {
        dir: PathBuf,
        env: Env,
        models: Vec<&'static Model>,
    }

    /// The catalog's first `n` models whose rows are all GGUF sets.
    fn gguf_models(n: usize) -> Vec<&'static Model> {
        catalog::models()
            .iter()
            .filter(|m| m.rows.iter().all(|r| r.kind == Kind::Gguf))
            .take(n)
            .collect()
    }

    impl Scripted {
        fn new(name: &str, n: usize) -> Scripted {
            let dir = scratch(name);
            let models = gguf_models(n);
            assert_eq!(models.len(), n, "the catalog has {n} all-GGUF models");
            let (root, meta) = (dir.join("cache"), dir.join("meta"));
            std::fs::create_dir_all(dir.join("listing")).expect("listing dir");
            for model in &models {
                for row in model.rows {
                    Scripted::cache_row(&dir, &root, row);
                }
            }
            // The child refuses the repos of the odd-numbered models and plans the rest: both
            // answers are there whatever the process id. A repo two models share would be asked
            // to answer both ways.
            let repos = |parity: usize| -> Vec<String> {
                let mut repos: Vec<String> = models
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % 2 == parity)
                    .flat_map(|(_, m)| m.rows.iter().map(|r| format!("/{}/", r.repo)))
                    .collect();
                repos.sort();
                repos.dedup();
                repos
            };
            let (refused, planned) = (repos(1), repos(0));
            assert!(
                !refused.is_empty() && refused.iter().all(|r| !planned.contains(r)),
                "the odd-numbered models' repos {refused:?} are none of the even-numbered ones' \
                 {planned:?}"
            );
            std::fs::write(dir.join("refuse"), format!("{}\n", refused.join("\n")))
                .expect("refuse list");
            let hub = script(
                &dir,
                "hub",
                r#"d=$(dirname "$0")
echo "$@" >> "$d/hub.calls"
while [ $# -gt 0 ]; do
  case "$1" in
    --dump-header) : > "$2" ;;
    http*) url=$1 ;;
  esac
  shift
done
repo=$(echo "$url" | sed -n 's#.*/api/models/\([^/]*\)/\([^/]*\)/tree/.*#\1_\2#p')
if [ -f "$d/listing/$repo.json" ]; then cat "$d/listing/$repo.json"; else echo "curl: (22) The requested URL returned error: 404" >&2; exit 22; fi"#,
            );
            let child = script(
                &dir,
                "child",
                r#"d=$(dirname "$0")
echo s >> "$d/child.log"
echo "$BLOOMERY_PICK_CENSUS $BLOOMERY_HOST_ROOM" >> "$d/child.census"
want=$(cat "$d/overlap" 2>/dev/null || echo 1)
waited=0
while [ "$(grep -c '^s$' "$d/child.log")" -lt "$want" ] && [ "$waited" -lt 3000 ]; do
  sleep 0.01
  waited=$((waited + 1))
done
sleep 0.15
echo e >> "$d/child.log"
if printf %s "$2" | grep -qF -f "$d/refuse"; then
  echo '{"schema":"bloomery.plan/1","refused":{"code":"no-fit","message":"m","need":5}}'; exit 80
else
  echo '{"schema":"bloomery.plan/1","seat":"glm","place":"a","place_why":"w","ctx":4096,"ctx_rule":"target","slots":1,"limit":8192,"host_bytes":0,"paged":0,"need":null}'
fi"#,
            );
            let client = Client {
                base: "http://hub.invalid".to_owned(),
                token: None,
                root: root.clone(),
                curl: hub.into_os_string(),
                offline: false,
                revision: "main".to_owned(),
            };
            let env = Env {
                client,
                root,
                meta,
                exe: child,
            };
            Scripted { dir, env, models }
        }

        /// The row's one file, cached and verified, and listed by the hub.
        fn cache_row(dir: &Path, root: &Path, row: &Row) {
            let file = format!("m-{}.gguf", row.variant);
            let digest = "ab".repeat(32);
            let at = root.join(row.repo).join(&file);
            std::fs::create_dir_all(at.parent().expect("parent")).expect("repo dir");
            std::fs::write(&at, b"0123456789").expect("model");
            std::fs::write(
                root.join(row.repo).join(format!("{file}.verified")),
                &digest,
            )
            .expect("marker");
            let list = dir
                .join("listing")
                .join(format!("{}.json", row.repo.replace('/', "_")));
            let mut files: Vec<String> = std::fs::read_to_string(&list)
                .ok()
                .and_then(|t| {
                    t.strip_prefix('[')
                        .and_then(|t| t.strip_suffix(']'))
                        .map(str::to_owned)
                })
                .into_iter()
                .filter(|t| !t.is_empty())
                .collect();
            files.push(format!(
                r#"{{"type":"file","path":"{file}","size":10,"lfs":{{"oid":"{digest}","size":10}}}}"#
            ));
            std::fs::write(list, format!("[{}]", files.join(","))).expect("listing");
        }

        fn calls(&self, file: &str) -> usize {
            std::fs::read_to_string(self.dir.join(file))
                .map(|t| t.lines().count())
                .unwrap_or(0)
        }

        /// The most children that ran at once, from the child's start and end lines.
        fn most_at_once(&self) -> usize {
            let log = std::fs::read_to_string(self.dir.join("child.log")).unwrap_or_default();
            let (mut now, mut most) = (0usize, 0usize);
            for line in log.lines() {
                if line == "s" {
                    now += 1;
                    most = most.max(now);
                } else {
                    now -= 1;
                }
            }
            most
        }

        fn asks<'a>(
            &self,
            targets: &'a [CatalogRef],
            machine: &'a catalog::Machine,
            kept: bool,
        ) -> Vec<Ask<'a>> {
            targets
                .iter()
                .map(|target| Ask {
                    target,
                    machine,
                    flags: &[],
                    revision: None,
                    kept_listings: kept,
                })
                .collect()
        }

        fn targets(&self) -> Vec<CatalogRef> {
            self.models
                .iter()
                .map(|model| CatalogRef {
                    model,
                    variant: None,
                })
                .collect()
        }
    }

    /// A pool that hands its children nothing.
    const NONE: Pool<'static> = Pool {
        children: 1,
        census: None,
        host_room: None,
        machine: None,
    };

    fn big_machine() -> catalog::Machine {
        catalog::Machine {
            class: model::placement::devices::CardClass::Ampere,
            card_bytes: 1 << 40,
            cache_free_bytes: 1 << 50,
        }
    }

    /// Several models picked side by side decide what each decides alone: the same outcome
    /// whatever the number of children, every ask decided once, the children overlapped to
    /// that number and no more, each handed the census; and a pick that only reports reads a
    /// listing the hub gave once from the pick's own file, the hub asked nothing.
    #[test]
    fn models_picked_side_by_side_decide_what_one_at_a_time_decides() {
        let hub = Scripted::new("side-by-side", 4);
        let targets = hub.targets();
        let machine = big_machine();
        let run = |children: usize, kept: bool| {
            let asks = hub.asks(&targets, &machine, kept);
            let mut got: Vec<Option<Outcome>> = vec![None; asks.len()];
            let pool = Pool {
                children,
                census: Some(&|| Ok("[]".to_owned())),
                host_room: Some(12345),
                machine: None,
            };
            std::fs::remove_file(hub.dir.join("child.log")).ok();
            // The children rendezvous: each waits for the others the pool lets overlap.
            std::fs::write(
                hub.dir.join("overlap"),
                children.min(asks.len()).to_string(),
            )
            .expect("overlap");
            each_in(
                Ok(hub.env.clone()),
                &asks,
                &pool,
                || {},
                &mut |i, answer| {
                    assert!(got[i].is_none(), "ask {i} is decided once");
                    got[i] = Some(answer.expect("a pick"));
                },
            );
            got.into_iter()
                .map(|o| o.expect("every ask is decided"))
                .collect::<Vec<_>>()
        };
        let one = run(1, false);
        assert_eq!(hub.most_at_once(), 1, "one child at a time");
        let listed = hub.calls("hub.calls");
        assert_eq!(listed, 4, "a listing a repo, kept for the next pick");
        assert!(
            one.iter().any(|o| o.picked.is_some()) && one.iter().any(|o| !o.rejected.is_empty()),
            "the script gives plans and refusals alike: {one:?}"
        );
        let three = run(3, true);
        assert_eq!(three, one, "the same picks at three children as at one");
        // The children wait for one another, so the overlap is the pool's number exactly: three
        // of the four asks, never the fourth beside them.
        assert_eq!(
            hub.most_at_once(),
            3,
            "children overlapped to the pool of three"
        );
        assert_eq!(
            hub.calls("hub.calls"),
            listed,
            "kept listings ask the hub nothing"
        );
        let census = std::fs::read_to_string(hub.dir.join("child.census")).expect("census");
        assert!(census.lines().all(|l| l == "[] 12345"), "{census}");
        std::fs::remove_dir_all(&hub.dir).expect("clean");
    }

    /// A pick given the machine's room asks each row the room now refuses once more, in a child
    /// handed the machine's census and the host's capacity, and no other row: the rows that hold
    /// now at the cards' tier are not asked again. The refused rows are the odd-numbered models'
    /// (the script refuses them in every room), so each says `plan:no-fit` and has no machine
    /// pick. Mutant: a machine ask handed the room now's census, or one that asks every row twice.
    #[test]
    fn the_machine_is_asked_only_the_rows_the_room_now_refused() {
        let hub = Scripted::new("machine-room", 4);
        let targets = hub.targets();
        let machine = big_machine();
        let asks = hub.asks(&targets, &machine, false);
        let pool = Pool {
            children: 1,
            census: Some(&|| Ok("[now]".to_owned())),
            host_room: Some(111),
            machine: Some(MachineRoom {
                census: &|| Ok("[machine]".to_owned()),
                host_room: 777,
            }),
        };
        let mut got: Vec<Option<Outcome>> = vec![None; asks.len()];
        each_in(
            Ok(hub.env.clone()),
            &asks,
            &pool,
            || {},
            &mut |i, answer| got[i] = Some(answer.expect("a pick")),
        );
        let census = std::fs::read_to_string(hub.dir.join("child.census")).expect("census");
        let on_machine = census.lines().filter(|l| *l == "[machine] 777").count();
        let now = census.lines().filter(|l| *l == "[now] 111").count();
        assert_eq!(on_machine + now, census.lines().count(), "{census}");
        let refused_rows: usize = got
            .iter()
            .flatten()
            .map(|o| {
                o.rejected
                    .iter()
                    .filter(|r| matches!(&r.why, catalog::Reason::Plan { code, .. } if code == "no-fit"))
                    .count()
            })
            .sum();
        assert!(
            refused_rows > 0,
            "the script refuses the odd-numbered models"
        );
        assert_eq!(
            on_machine, refused_rows,
            "each refused row asked once of the machine"
        );
        for outcome in got.iter().flatten() {
            match &outcome.picked {
                Some(held) => {
                    let wide = outcome.machine_picked.as_ref().expect("a machine pick");
                    assert_eq!(wide.row.variant, held.row.variant);
                }
                None => assert!(outcome.machine_picked.is_none()),
            }
        }
        std::fs::remove_dir_all(&hub.dir).expect("clean");
    }

    /// The first thing a `--recommend` does is `started`, before the hub is asked anything, and
    /// the hub is asked afterwards.
    #[test]
    fn the_start_is_told_before_the_first_hub_request() {
        let hub = Scripted::new("started-first", 2);
        let targets = hub.targets();
        let machine = big_machine();
        let asks = hub.asks(&targets, &machine, false);
        let mut at_start = None;
        each_in(
            Ok(hub.env.clone()),
            &asks,
            &Pool {
                children: 2,
                census: None,
                host_room: None,
                machine: None,
            },
            || at_start = Some((hub.calls("hub.calls"), hub.calls("child.log"))),
            &mut |_, answer| {
                answer.expect("a pick");
            },
        );
        assert_eq!(
            at_start,
            Some((0, 0)),
            "no request and no child before `started`"
        );
        assert!(hub.calls("hub.calls") > 0 && hub.calls("child.log") > 0);
        std::fs::remove_dir_all(&hub.dir).expect("clean");
    }

    /// A model whose listing fails ends its pick with the failure, named, and every ask is still
    /// decided once; an environment that does not open is every ask's answer.
    #[test]
    fn a_failed_pick_is_named_and_every_ask_is_still_decided_once() {
        let hub = Scripted::new("failed", 3);
        let victim = hub.models[1].rows[0].repo;
        std::fs::write(
            hub.dir
                .join("listing")
                .join(format!("{}.json", victim.replace('/', "_"))),
            "not a listing",
        )
        .expect("break one listing");
        let targets = hub.targets();
        let machine = big_machine();
        let asks = hub.asks(&targets, &machine, false);
        let mut answers: Vec<Option<Result<Outcome, String>>> = vec![None; asks.len()];
        each_in(
            Ok(hub.env.clone()),
            &asks,
            &Pool {
                children: 2,
                census: None,
                host_room: None,
                machine: None,
            },
            || {},
            &mut |i, answer| {
                assert!(answers[i].is_none(), "ask {i} is decided once");
                answers[i] = Some(answer);
            },
        );
        let answers: Vec<_> = answers.into_iter().map(|a| a.expect("decided")).collect();
        let why = answers[1]
            .as_ref()
            .expect_err("the broken listing fails its pick");
        assert!(why.contains(victim), "{why}");
        let mut none = 0;
        each_in(
            Err("no cache".into()),
            &asks,
            &Pool {
                children: 1,
                census: None,
                host_room: None,
                machine: None,
            },
            || {},
            &mut |_, answer| {
                assert_eq!(answer.expect_err("no env"), "no cache");
                none += 1;
            },
        );
        assert_eq!(none, asks.len());
        std::fs::remove_dir_all(&hub.dir).expect("clean");
    }

    /// Places go to the waiter of the least priority number, whatever the order they came in, one
    /// at a time at one place.
    #[test]
    fn a_place_goes_to_the_least_priority_number_that_waits() {
        let slots = Slots::new(1);
        let order = Mutex::new(Vec::new());
        let held = slots.take(9);
        std::thread::scope(|scope| {
            for priority in [5, 2, 7, 3] {
                let (slots, order) = (&slots, &order);
                scope.spawn(move || {
                    let _place = slots.take(priority);
                    order.lock().expect("order").push(priority);
                });
            }
            while slots.state.lock().expect("state").waiting.len() < 4 {
                std::thread::yield_now();
            }
            drop(held);
        });
        assert_eq!(*order.lock().expect("order"), [2, 3, 5, 7]);
        let two = Slots::new(2);
        let (a, b) = (two.take(0), two.take(1));
        assert_eq!(two.state.lock().expect("state").busy, 2);
        drop((a, b));
        assert_eq!(two.state.lock().expect("state").busy, 0);
    }

    /// The children a pick runs at once are a quarter of the physical cores, 1 to 8.
    #[test]
    fn the_default_children_are_a_quarter_of_the_cores_from_one_to_eight() {
        let got: Vec<usize> = [1, 2, 3, 4, 8, 16, 20, 32, 64, 128]
            .into_iter()
            .map(default_children)
            .collect();
        assert_eq!(got, [1, 1, 1, 1, 2, 4, 5, 8, 8, 8]);
    }

    /// A row the seat plans only from its whole files, whose set the cache lacks, is the row's
    /// own word `needs-download` with no header read; a dense model's folder, which plans from
    /// its header, is still read, so a failed read of it stays `header`.
    #[test]
    fn a_folder_the_seat_plans_only_whole_is_needs_download_and_reads_no_header() {
        let d = scratch("needs-download");
        let listed = |model: &str| {
            let _ = model;
            [
                "model.safetensors.index.json",
                "config.json",
                "model-00001-of-00001.safetensors",
            ]
            .map(|path| Entry {
                path: path.to_owned(),
                size: 10,
                check: hf::Check::Sha256,
                digest: "ab".repeat(32),
            })
            .to_vec()
        };
        let client = Client {
            base: "http://hub.invalid".to_owned(),
            token: None,
            root: d.clone(),
            curl: d.join("curl-is-never-run").into_os_string(),
            offline: false,
            revision: "main".to_owned(),
        };
        let slots = Slots::new(1);
        let stop = AtomicBool::new(false);
        let pool = NONE;
        let code = |name: &str, variant: &str| {
            let model = catalog::find(name).expect("model");
            let row = model.row(variant).expect("row");
            let mut reader = Reader {
                client: &client,
                root: &d,
                meta: &d,
                revision: None,
                kept: false,
                model,
                slots: &slots,
                priority: 0,
                pool: &pool,
                stop: &stop,
                repos: BTreeMap::new(),
                headers: BTreeMap::new(),
                failure: None,
            };
            reader.repos.insert(
                (row.repo.to_owned(), row.revision.to_owned()),
                Repo {
                    listed: Some(listed(name)),
                    cached: Vec::new(),
                },
            );
            reader
                .probe(row, Path::new("/never-run"), &[], Room::Now)
                .expect_err("no plan")
                .code
        };
        assert_eq!(code("qwen3.8-flash-next", "nvfp4"), catalog::NEEDS_DOWNLOAD);
        assert_eq!(code("qwen3.8-27b", "nvfp4"), "header");
        std::fs::remove_dir_all(d).expect("clean");
    }
}

/// The tests of [`cached_sole`], which run no script and so run where the plan child's do not.
/// The client's curl is never run, so a hub request would fail them.
#[cfg(test)]
mod sole_tests {
    use super::*;

    const FILE: &str = "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf";

    /// A cache of the `Q4_K_M` row of `qwen3` with its file but no marker and no kept listing.
    struct Held {
        dir: PathBuf,
        env: Env,
        row: &'static catalog::Row,
        kept: PathBuf,
        marker: PathBuf,
        digest: String,
    }

    impl Held {
        fn new(name: &str) -> Held {
            let dir = std::env::temp_dir()
                .join(format!("bloomery-pick-sole-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("scratch");
            let row = catalog::find("qwen3")
                .expect("model")
                .row("Q4_K_M")
                .expect("row");
            let marker = dir.join(row.repo).join(format!("{FILE}.verified"));
            std::fs::create_dir_all(marker.parent().expect("parent")).expect("repo dir");
            std::fs::write(dir.join(row.repo).join(FILE), b"0123456789").expect("model");
            let kept = hf::fetch::kept_listing_path(&dir.join("meta"), row.repo, row.revision);
            std::fs::create_dir_all(kept.parent().expect("parent")).expect("kept dir");
            let env = Env {
                client: Client {
                    base: "http://hub.invalid".to_owned(),
                    token: None,
                    root: dir.clone(),
                    curl: "curl-is-never-run".into(),
                    offline: false,
                    revision: "main".to_owned(),
                },
                root: dir.clone(),
                meta: dir.join("meta"),
                exe: PathBuf::new(),
            };
            Held {
                dir,
                env,
                row,
                kept,
                marker,
                digest: "ab".repeat(32),
            }
        }

        /// The kept listing of the row's commit: the one file, of its size and digest.
        fn keep(&self) {
            let listing = format!(
                r#"{{"files":[{{"path":"{FILE}","size":10,"check":"sha256","digest":"{}"}}]}}"#,
                self.digest
            );
            std::fs::write(&self.kept, listing).expect("kept listing");
        }

        /// The marker of the file, holding `digest`.
        fn mark(&self, digest: &str) {
            std::fs::write(&self.marker, digest).expect("marker");
        }

        /// The cached-sole answer for the `Q4_K_M` target of `qwen3` on `env`, at `revision`.
        fn take(&self, env: &Env, revision: Option<&str>) -> Option<catalog::Sole> {
            let named = CatalogRef {
                model: catalog::find("qwen3").expect("model"),
                variant: Some("Q4_K_M"),
            };
            let sole = catalog::sole(&named).expect("a sole row");
            cached_in(env, sole, revision).expect("the cache reads")
        }
    }

    impl Drop for Held {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// The row a start takes with no plan child: the sole row of the target, its whole set in the
    /// cache (each file's marker holding the listing's digest) and the listing kept at its commit.
    /// Anything short of that leaves the pick to the full path.
    #[test]
    fn a_sole_row_cached_whole_by_its_kept_listing_needs_no_plan_child() {
        let h = Held::new("whole");
        assert!(h.take(&h.env, None).is_none(), "no kept listing");
        h.keep();
        assert!(h.take(&h.env, None).is_none(), "the set is not verified");
        h.mark(&"cd".repeat(32));
        assert!(
            h.take(&h.env, None).is_none(),
            "a marker of another content"
        );
        h.mark(&h.digest);
        let got = h.take(&h.env, None).expect("whole in the cache");
        assert_eq!(
            (got.row.repo, got.row.variant),
            (h.row.repo, "Q4_K_M"),
            "the sole row"
        );
    }

    /// A consolidated folder's index is found by its own name, and only once the cache holds it.
    #[test]
    fn a_consolidated_folder_is_planned_by_its_own_index() {
        let model = catalog::find("mistral-5-nano").expect("model");
        let row = model.row("mxfp4").expect("row");
        let listed = [
            "consolidated-00001-of-00001.safetensors",
            "consolidated.safetensors.index.json",
            "params.json",
        ]
        .map(|path| Entry {
            path: path.to_owned(),
            size: 10,
            check: hf::Check::Sha256,
            digest: "ab".repeat(32),
        })
        .to_vec();
        let index = |cached: Vec<Entry>| {
            let repo = Repo {
                listed: Some(listed.clone()),
                cached,
            };
            repo.index(row, Path::new("/c")).expect("the index")
        };
        assert_eq!(
            index(listed.clone()),
            Some(Path::new("/c").join(row.repo).join(&listed[1].path))
        );
        assert_eq!(index(Vec::new()), None);
    }

    /// A listing of a floating revision is never kept, so a start at one is the full path's.
    #[test]
    fn a_floating_revision_leaves_the_pick_to_the_full_path() {
        let h = Held::new("floating");
        h.keep();
        h.mark(&h.digest);
        // Even a file under the floating name is not read: only a commit's listing never changes.
        let floating = hf::fetch::kept_listing_path(&h.env.meta, h.row.repo, "main");
        std::fs::copy(&h.kept, floating).expect("a listing under a branch's name");
        assert!(h.take(&h.env, Some("main")).is_none());
        assert!(h.take(&h.env, Some(h.row.revision)).is_some());
    }

    /// Offline the cache's verified files stand in for the listing, as they do in the full path,
    /// and no kept listing is read.
    #[test]
    fn offline_the_verified_cache_stands_in_for_the_kept_listing() {
        let h = Held::new("offline");
        h.mark(&h.digest);
        let mut offline = h.env.clone();
        offline.client.offline = true;
        assert!(h.take(&h.env, None).is_none(), "online: no kept listing");
        assert!(
            h.take(&offline, None).is_some(),
            "offline: the cache decides"
        );
        std::fs::remove_file(&h.marker).expect("marker gone");
        assert!(h.take(&offline, None).is_none(), "offline: not verified");
    }
}
