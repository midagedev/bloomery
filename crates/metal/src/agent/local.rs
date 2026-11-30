//! The world a start runs in on this Mac: the Metal census, the host's memory, the hub's listing
//! and the cache. [`Local`] answers what [`World`] asks of them; the session's open, which only
//! the binary holds, is the closure it is given.
//!
//! A row's files come from its repo's listing at the repo's `main` branch (one listing a repo),
//! less what the cache holds. A listing the network refuses leaves the cache to stand in, as
//! `--hf` does; any other failure of a listing ends the pick by name.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bloomery_device::Census;
use hf::catalog::{self, Kind};
use hf::fetch::{Client, Event as FetchEvent, NOT_THERE_HINT, verified_entries};
use hf::source::Source;
use hf::{Entry, HfError};
use serve::Server;
use serve::exit::Code;
use serve::listener::Listener;

use super::drive::World;
use super::fit::{self, CTX_DEFAULT, Fits, Unfit};
use super::flags::Args;
use super::pick::{self, Listed, Machine, Plan, PlanRefusal, REVISION, Row};
use super::refuse::{self, NAME, Refusal};
use crate::census::MetalCensus;
use crate::model_arg::{self, Model, ResolveError};
use crate::plan::HostMemory;

/// A checkpoint folder's index file, the name its manifest is read by.
const INDEX: &str = "model.safetensors.index.json";

/// One repo as the pick reads it.
struct Repo {
    /// The listing; `None` where the hub could not be reached and the cache stands in.
    listed: Option<Vec<Entry>>,
    /// The cache's verified files.
    cached: Vec<Entry>,
}

/// What the pick has read of the hub and the cache.
struct Hub {
    client: Client,
    root: PathBuf,
    repos: BTreeMap<&'static str, Repo>,
}

impl Hub {
    /// The cache's client at `$BLOOMERY_CACHE`, else `~/.cache/bloomery/hf`; offline under
    /// `$HF_HUB_OFFLINE`.
    fn new() -> Result<Hub, Refusal> {
        let root = hf::cache_root(std::env::var_os("BLOOMERY_CACHE"), std::env::var_os("HOME"))
            .map_err(|e| refuse::hf_refusal(&e))?;
        let client = Client::new(root.clone()).map_err(|e| refuse::hf_refusal(&e))?;
        Ok(Hub {
            client,
            root,
            repos: BTreeMap::new(),
        })
    }

    /// `repo`'s listing and its cached files, read once.
    fn repo(&mut self, repo: &'static str) -> Result<&Repo, HfError> {
        if !self.repos.contains_key(repo) {
            let cached = verified_entries(&self.root, repo)?;
            let listed = if self.client.offline {
                None
            } else {
                match self.client.listing_at(repo, REVISION) {
                    Ok(entries) => Some(entries),
                    Err(HfError::Network { why, .. } | HfError::Unavailable { why, .. }) => {
                        eprintln!("{NAME}: pick: {repo}: no listing ({why}); the cache stands in");
                        None
                    }
                    // A repo the hub does not have lists no file: its rows are not in the repo.
                    Err(HfError::Curl { why, .. }) if why.contains(NOT_THERE_HINT) => {
                        eprintln!("{NAME}: pick: {repo}: the hub has no such repo");
                        Some(Vec::new())
                    }
                    Err(e) => return Err(e),
                }
            };
            self.repos.insert(repo, Repo { listed, cached });
        }
        Ok(&self.repos[repo])
    }

    /// The files of `row` in `entries`: the GGUF set its quant tag names, or the checkpoint's
    /// candidates (every listed shard and top-level config), an upper bound. `None` when the
    /// listing lacks the set.
    fn files(row: &Row, entries: &[Entry]) -> Result<Option<Vec<Entry>>, HfError> {
        match row.kind {
            Kind::Gguf => {
                let sets = hf::gguf_sets(row.repo, entries)?;
                match hf::pick(row.repo, &sets, Some(row.variant)) {
                    Ok(set) => Ok(Some(set.files.clone())),
                    Err(HfError::NoGguf { .. } | HfError::NoMatch { .. }) => Ok(None),
                    Err(e) => Err(e),
                }
            }
            Kind::Folder => Ok(hf::checkpoint_files(entries)),
        }
    }

    /// What the listing and the cache hold of `row`. Where no listing could be read the verified
    /// files are all there is: a row whose set they hold whole is present with nothing to fetch,
    /// and every other row is [`Listed::OfflineUncached`].
    fn listed(&mut self, row: &'static Row) -> Result<Listed, HfError> {
        let repo = self.repo(row.repo)?;
        let sizes = |files: &[Entry]| {
            let set_bytes: u64 = files.iter().map(|file| file.size).sum();
            let download_bytes: u64 = files
                .iter()
                .filter(|file| !catalog::is_cached(file, &repo.cached))
                .map(|file| file.size)
                .sum();
            Listed::Present {
                set_bytes,
                download_bytes,
            }
        };
        match &repo.listed {
            Some(entries) => Ok(match Self::files(row, entries)? {
                Some(files) => sizes(&files),
                None => Listed::NotInRepo,
            }),
            None => Ok(match Self::files(row, &repo.cached) {
                Ok(Some(files)) => sizes(&files),
                Ok(None) | Err(_) => Listed::OfflineUncached,
            }),
        }
    }

    /// The path the open reads `row` from when the cache holds the whole set: a GGUF's first
    /// shard, or the checkpoint's folder. `None` when something of the set is not cached.
    fn cached_header(&mut self, row: &'static Row) -> Result<Option<PathBuf>, HfError> {
        let root = self.root.clone();
        let repo = self.repo(row.repo)?;
        let entries = repo.listed.as_deref().unwrap_or(&repo.cached);
        let Some(files) = Self::files(row, entries)? else {
            return Ok(None);
        };
        if !files
            .iter()
            .all(|file| catalog::is_cached(file, &repo.cached))
        {
            return Ok(None);
        }
        match row.kind {
            Kind::Gguf => {
                let first = files
                    .first()
                    .ok_or_else(|| HfError::Source(format!("{}: the set has no file", row.repo)))?;
                hf::cache_path(&root, row.repo, &first.path).map(Some)
            }
            Kind::Folder => {
                if repo.cached.iter().any(|e| e.path == INDEX) {
                    Ok(Some(root.join(row.repo)))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

/// This Mac, as a start sees it. `open` is the session's open: the binary's, since the session
/// and its drafts are its own.
pub struct Local<O> {
    hub: Option<Hub>,
    open: O,
}

impl<O> Local<O>
where
    O: FnMut(Args, &Model, Listener) -> Result<Server, Refusal>,
{
    /// The world of a start whose server `open` makes.
    pub fn new(open: O) -> Local<O> {
        Local { hub: None, open }
    }

    fn hub(&mut self) -> Result<&mut Hub, Refusal> {
        if self.hub.is_none() {
            self.hub = Some(Hub::new()?);
        }
        self.hub
            .as_mut()
            .ok_or_else(|| Refusal::new(Code::Refused, "the hub's cache is not open"))
    }
}

impl<O> World for Local<O>
where
    O: FnMut(Args, &Model, Listener) -> Result<Server, Refusal>,
{
    fn machine(&mut self) -> Result<Machine, Refusal> {
        let no_device = |why: String| Refusal::new(Code::NoDevice, why);
        let cards = MetalCensus::census().map_err(|e| no_device(e.to_string()))?;
        if cards.is_empty() {
            return Err(no_device("this machine has no Metal device".to_owned()));
        }
        let host_room = HostMemory::probe().map_err(no_device)?.available();
        let root = self.hub()?.root.clone();
        let cache_free = catalog::cache_free_bytes(&root).map_err(|e| refuse::hf_refusal(&e))?;
        Ok(Machine {
            cards,
            host_room,
            cache_root: root,
            cache_free,
        })
    }

    fn listed(&mut self, row: &'static Row) -> Result<Listed, Refusal> {
        self.hub()?.listed(row).map_err(|e| refuse::hf_refusal(&e))
    }

    fn plan(&mut self, row: &'static Row, set_bytes: u64, free: u64) -> Result<Plan, PlanRefusal> {
        let header = match self.hub().map(|hub| hub.cached_header(row)) {
            Ok(Ok(header)) => header,
            Ok(Err(e)) => {
                eprintln!("{NAME}: pick: {}:{}: {e}", row.repo, row.variant);
                None
            }
            Err(refusal) => {
                eprintln!("{NAME}: pick: {}:{}: {refusal}", row.repo, row.variant);
                None
            }
        };
        let Some(path) = header else {
            return pick::estimate(set_bytes, free);
        };
        match fit::of_path(&path, None, CTX_DEFAULT, free) {
            Ok(Some(fits)) => Ok(Plan {
                ctx: u64::try_from(fits.ctx).ok(),
                fit: catalog::Fit::Planned,
            }),
            Ok(None) => pick::estimate(set_bytes, free),
            Err(Unfit::NoFit { need, .. }) => Err(PlanRefusal {
                code: "no-fit".to_owned(),
                need_bytes: need,
            }),
            Err(Unfit::Unsupported(why)) => {
                eprintln!("{NAME}: pick: {}:{}: {why}", row.repo, row.variant);
                Err(PlanRefusal {
                    code: "unsupported".to_owned(),
                    need_bytes: None,
                })
            }
        }
    }

    fn resolve(
        &mut self,
        source: &Source,
        events: &mut dyn FnMut(&FetchEvent<'_>),
    ) -> Result<Model, Refusal> {
        model_arg::resolve_with(source, events).map_err(|e| match &e {
            ResolveError::Hf { error, .. } => Refusal::new(refuse::hf_code(error), e.to_string()),
            ResolveError::Other(_) => Refusal::new(Code::Refused, e.to_string()),
        })
    }

    fn fits(&mut self, path: &Path, ctx: Option<usize>, free: u64) -> Result<Option<Fits>, Unfit> {
        fit::of_path(path, ctx, CTX_DEFAULT, free)
    }

    fn open(&mut self, args: Args, model: &Model, listener: Listener) -> Result<Server, Refusal> {
        (self.open)(args, model, listener)
    }
}
